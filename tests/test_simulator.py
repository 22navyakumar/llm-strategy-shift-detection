import unittest
from collections import deque

from llmsched.hardware import LLAMA2_7B, derive_costs
from llmsched.metrics import jain_index, percentile, summarize
from llmsched.policies import DRF, FCFS, POLICIES, StaticPriority, WeightedFair
from llmsched.simulator import ClusterState, GPUSpec, simulate
from llmsched.workload import Request, TenantSpec, Scenario, generate_trace


def tenant(name, **kw):
    base = dict(rate=1.0, prompt_mean=200, output_mean=50, max_output=128,
                slo_latency=10.0)
    return TenantSpec(name=name, **{**base, **kw})


def req(rid, name, arrival, prompt=100, output=10, max_output=16):
    return Request(rid, name, arrival, prompt, output, max_output)


class WorkloadTests(unittest.TestCase):
    def test_trace_is_deterministic_and_tenant_streams_are_independent(self):
        a = Scenario((tenant("x"), tenant("y")), horizon=100, drain_limit=300)
        b = Scenario((tenant("x"), tenant("y", rate=3.0)), horizon=100, drain_limit=300)
        sig = lambda tr, n: [(r.arrival, r.prompt_tokens) for r in tr if r.tenant == n]
        self.assertEqual(sig(generate_trace(a, 7), "x"), sig(generate_trace(a, 7), "x"))
        # Changing tenant y must not perturb tenant x's requests.
        self.assertEqual(sig(generate_trace(a, 7), "x"), sig(generate_trace(b, 7), "x"))

    def test_burst_preserves_mean_rate(self):
        sc = Scenario((tenant("x", rate=2.0, burst={"mean_on": 5, "mean_off": 15}),),
                      horizon=20_000, drain_limit=0)
        n = len(generate_trace(sc, 1))
        self.assertAlmostEqual(n / 20_000, 2.0, delta=0.15)

    def test_lengths_respect_caps(self):
        sc = Scenario((tenant("x", max_output=64, max_prompt=300),), horizon=500,
                      drain_limit=0)
        for r in generate_trace(sc, 3):
            self.assertTrue(1 <= r.output_tokens <= 64 and 1 <= r.prompt_tokens <= 300)


class SimulatorTests(unittest.TestCase):
    def scenario(self, *tenants, gpu=None):
        return Scenario(tuple(tenants), horizon=60, drain_limit=10_000, gpu=gpu or {})

    def test_all_requests_finish_and_kv_respects_capacity(self):
        sc = self.scenario(tenant("x", rate=3), tenant("y", rate=1, prompt_mean=1000),
                           gpu={"kv_capacity_tokens": 20_000, "max_batch": 8})
        for name, cls in POLICIES.items():
            trace = generate_trace(sc, 11)
            result = simulate(trace, sc, cls())
            self.assertTrue(all(r.finished_at is not None for r in trace), name)
            self.assertLessEqual(result.peak_kv, 20_000, name)
            for r in trace:
                self.assertEqual(r.generated, r.output_tokens)
                self.assertLessEqual(r.arrival, r.admitted_at)
                self.assertLess(r.admitted_at, r.first_token_at)
                self.assertLessEqual(r.first_token_at, r.finished_at)

    def test_single_request_timing_matches_cost_model(self):
        gpu = GPUSpec()
        sc = self.scenario(tenant("x"))
        r = req(0, "x", 1.0, prompt=100, output=3, max_output=16)
        simulate([r], sc, FCFS())
        # Prefill over 100 prompt tokens, then two decodes with 101 and 102
        # resident KV tokens.
        first = gpu.iteration_time(0, 100, 100)
        decodes = gpu.iteration_time(1, 0, 101) + gpu.iteration_time(1, 0, 102)
        self.assertAlmostEqual(r.first_token_at, 1.0 + first)
        self.assertAlmostEqual(r.finished_at, 1.0 + first + decodes)

    def test_roofline_switches_from_memory_to_compute_bound(self):
        gpu = GPUSpec()
        self.assertAlmostEqual(gpu.iteration_time(1, 0, 0), gpu.weights_read_s)
        self.assertAlmostEqual(gpu.iteration_time(0, 4096, 0),
                               4096 * gpu.per_token_compute_s)
        self.assertGreater(4096 * gpu.per_token_compute_s, gpu.weights_read_s)

    def test_gpu_config_accepts_roofline_and_overrides(self):
        gpu = GPUSpec.from_config({"roofline": {"memory_util": 0.5}, "max_batch": 8})
        self.assertEqual(gpu.max_batch, 8)
        self.assertLess(gpu.kv_capacity_tokens, GPUSpec().kv_capacity_tokens)

    def test_oversized_request_is_rejected_not_deadlocked(self):
        sc = self.scenario(tenant("x"), gpu={"kv_capacity_tokens": 100})
        big, small = req(0, "x", 0.0, prompt=200), req(1, "x", 0.1, prompt=10, max_output=10)
        simulate([big, small], sc, FCFS())
        self.assertTrue(big.rejected)
        self.assertIsNotNone(small.finished_at)

    def test_priority_serves_high_class_first_under_contention(self):
        sc = self.scenario(tenant("lo", priority=0), tenant("hi", priority=5),
                           gpu={"max_batch": 1})
        lo, hi = req(0, "lo", 0.0), req(1, "hi", 0.0001)
        blocker = req(2, "lo", -1.0, output=50)  # keeps the single slot busy
        simulate([blocker, lo, hi], sc, StaticPriority())
        self.assertLess(hi.admitted_at, lo.admitted_at)
        simulate_fcfs = [req(2, "lo", -1.0, output=50), req(0, "lo", 0.0), req(1, "hi", 0.0001)]
        simulate(simulate_fcfs, sc, FCFS())
        self.assertLess(simulate_fcfs[1].admitted_at, simulate_fcfs[2].admitted_at)


class PolicyTests(unittest.TestCase):
    def state(self, *tenants, **gpu):
        return ClusterState(GPUSpec(**gpu), tenants)

    def test_wfq_equalizes_weighted_service_between_saturated_tenants(self):
        sc = Scenario((tenant("a", weight=1.0), tenant("b", weight=3.0)),
                      horizon=1, drain_limit=10_000, gpu={"max_batch": 4})
        trace = [req(i, n, 0.0, prompt=50, output=20, max_output=20)
                 for i, n in enumerate(["a", "b"] * 200)]
        simulate(trace, sc, WeightedFair())
        cutoff = sorted(r.finished_at for r in trace)[200]  # both still backlogged
        done = {n: sum(r.finished_at <= cutoff for r in trace if r.tenant == n)
                for n in ("a", "b")}
        self.assertAlmostEqual(done["b"] / done["a"], 3.0, delta=0.4)

    def test_wfq_idle_tenant_cannot_bank_credit(self):
        st = self.state(tenant("a"), tenant("b"))
        p = WeightedFair()
        p.reset(st)
        p.counter.update(a=500.0, b=0.0)
        queues = {"a": deque([req(0, "a", 0)]), "b": deque([req(1, "b", 0)])}
        p.on_arrival(queues["b"][0], queues, st)
        self.assertEqual(p.counter["b"], 500.0)

    def test_drf_picks_lowest_weighted_dominant_share(self):
        st = self.state(tenant("a"), tenant("b", weight=2.0),
                        max_batch=10, kv_capacity_tokens=1000)
        st.running_by_tenant.update(a=1, b=1)       # compute shares 0.1, 0.1
        st.kv_by_tenant.update(a=300, b=500)        # memory shares 0.3, 0.5
        queues = {"a": deque([req(0, "a", 0)]), "b": deque([req(1, "b", 0)])}
        # Dominant shares: a = 0.3, b = 0.5 / 2 = 0.25.
        self.assertEqual(DRF().pick(["a", "b"], queues, st), "b")


class HardwareTests(unittest.TestCase):
    def test_llama2_7b_on_a100_matches_hand_calculation(self):
        self.assertEqual(LLAMA2_7B.kv_bytes_per_token, 524_288)   # 0.5 MiB / token
        costs = derive_costs()
        # (0.9 * 80 GB - 13.48 GB of weights) / 0.5 MiB per token.
        self.assertEqual(costs["kv_capacity_tokens"], 111_618)
        self.assertAlmostEqual(costs["weights_read_s"], 13.48e9 / (0.8 * 2.039e12))

    def test_model_that_does_not_fit_is_rejected(self):
        with self.assertRaises(ValueError):
            derive_costs(memory_util=0.1)


class MetricTests(unittest.TestCase):
    def test_jain_and_percentile(self):
        self.assertAlmostEqual(jain_index([1, 1, 1]), 1.0)
        self.assertAlmostEqual(jain_index([1, 0, 0]), 1 / 3)
        self.assertIsNone(jain_index([]))
        self.assertEqual(percentile([5, 1, 3, 2, 4], 50), 3)
        self.assertEqual(percentile(list(range(1, 101)), 99), 99)

    def test_unfinished_requests_count_as_violations(self):
        sc = Scenario((tenant("x", slo_latency=1.0),), horizon=1, drain_limit=0.5)
        trace = [req(0, "x", 0.0, output=10_000, max_output=10_000)]
        s = summarize(simulate(trace, sc, FCFS()), sc)
        self.assertEqual(s["unfinished"], 1)
        self.assertEqual(s["slo_violation_rate"], 1.0)
        # Tokens emitted before the cutoff still count as service.
        served = s["tenants"]["x"]["output_tokens_in_horizon"]
        self.assertGreater(served, 0)
        self.assertAlmostEqual(s["tenants"]["x"]["served_fraction"], served / 10_000)


if __name__ == "__main__":
    unittest.main()
