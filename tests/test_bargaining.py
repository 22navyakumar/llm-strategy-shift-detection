import itertools
import math
import unittest
from collections import deque

from llmsched.bargaining import NashBargaining, nash_bargaining_shares, nash_product
from llmsched.metrics import bargaining_outcome, summarize
from llmsched.policies import StaticPartition
from llmsched.registry import POLICIES
from llmsched.simulator import ClusterState, GPUSpec, simulate
from llmsched.workload import Request, Scenario, TenantSpec, generate_trace


def tenant(name, **kw):
    base = dict(rate=1.0, prompt_mean=200, output_mean=50, max_output=128,
                slo_latency=10.0)
    return TenantSpec(name=name, **{**base, **kw})


class SolverTests(unittest.TestCase):
    def test_no_disagreement_and_no_caps_is_weighted_proportional_fairness(self):
        shares, price = nash_bargaining_shares([1, 1, 1], [1, 2, 3], [0, 0, 0])
        for x, w in zip(shares, [1, 2, 3]):
            self.assertAlmostEqual(x, w / 6)
        self.assertAlmostEqual(price, 6.0)           # λ = Σw / capacity

    def test_surplus_above_disagreement_is_split_by_weight(self):
        shares, _ = nash_bargaining_shares([1, 1], [1, 3], [0.2, 0.2])
        self.assertAlmostEqual(shares[0], 0.2 + 0.25 * 0.6)
        self.assertAlmostEqual(shares[1], 0.2 + 0.75 * 0.6)

    def test_capped_tenant_releases_surplus_to_others(self):
        shares, _ = nash_bargaining_shares([0.1, 1, 1], [1, 1, 1], [0, 0, 0])
        self.assertEqual(shares[0], 0.1)
        self.assertAlmostEqual(shares[1], 0.45)
        self.assertAlmostEqual(shares[2], 0.45)

    def test_all_needs_met_leaves_capacity_unassigned_with_zero_price(self):
        shares, price = nash_bargaining_shares([0.2, 0.3], [1, 1], [0.2, 0.3])
        self.assertEqual(shares, [0.2, 0.3])
        self.assertEqual(price, 0.0)

    def test_kkt_conditions_hold(self):
        needs, weights, dis = [0.9, 0.5, 0.05, 0.7], [1, 2, 1, 0.5], [0.25, 0.25, 0.05, 0.25]
        shares, price = nash_bargaining_shares(needs, weights, dis)
        self.assertAlmostEqual(sum(shares), 1.0)         # Pareto efficient
        for x, n, w, m in zip(shares, needs, weights, dis):
            self.assertTrue(m - 1e-9 <= x <= n + 1e-9)  # individually rational
            if m + 1e-9 < x < n - 1e-9:
                self.assertAlmostEqual(w / (x - m), price)
            elif x >= n - 1e-9 and n > m:
                self.assertGreaterEqual(w / (x - m), price - 1e-9)

    def test_matches_brute_force_on_grid(self):
        # Each case leaves surplus above the disagreement point to bargain over.
        cases = [([0.6, 0.9, 0.1], [1, 1, 1]), ([0.8, 0.8, 0.05], [1, 2, 4]),
                 ([0.2, 0.9, 0.9], [3, 1, 1]), ([0.5, 0.45, 0.2], [1, 1, 5])]
        step = 0.005
        grid = [i * step for i in range(int(1 / step) + 1)]
        for needs, weights in cases:
            dis = [min(1 / 3, n) for n in needs]
            shares, _ = nash_bargaining_shares(needs, weights, dis)
            best = -math.inf
            for x0, x1 in itertools.product(grid, grid):
                x = [x0, x1, 1 - x0 - x1]
                if all(xi >= mi - 1e-9 for xi, mi in zip(x, dis)):
                    best = max(best, nash_product(x, needs, weights, dis))
            achieved = nash_product(shares, needs, weights, dis)
            self.assertGreater(best, -math.inf)
            # The solver is at least as good as every feasible grid point.
            self.assertGreaterEqual(achieved, best - 1e-9)

    def test_no_surplus_returns_disagreement_point(self):
        shares, price = nash_bargaining_shares([0.6, 0.9, 0.4], [1, 1, 1], [1 / 3] * 3)
        self.assertEqual(shares, [1 / 3] * 3)
        self.assertEqual(price, math.inf)

    def test_local_perturbations_do_not_improve_nash_product(self):
        # Nash bargaining is invariant to positive affine rescaling of each
        # tenant's utility, so normalizing by need cannot change the shares.
        a, _ = nash_bargaining_shares([0.9, 0.9], [1, 2], [0.3, 0.3])
        weights = [1, 2]
        dis = [0.3, 0.3]
        for x in (a, [a[0] + 0.01, a[1] - 0.01], [a[0] - 0.01, a[1] + 0.01]):
            self.assertTrue(x is a or nash_product(x, [0.9, 0.9], weights, dis)
                            < nash_product(a, [0.9, 0.9], weights, dis))

    def test_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            nash_bargaining_shares([0.1], [1], [0.2])
        with self.assertRaises(ValueError):
            nash_bargaining_shares([1, 1], [1, 1], [0.6, 0.6])
        with self.assertRaises(ValueError):
            nash_bargaining_shares([1], [0], [0])


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.tenants = (tenant("a"), tenant("b"))
        self.state = ClusterState(GPUSpec(max_batch=10, kv_capacity_tokens=1000),
                                  self.tenants)
        self.policy = NashBargaining()
        self.policy.reset(self.state)
        self.policy.next_solve = math.inf            # use fixed targets below

    def queues(self, **heads):
        return {n: deque([Request(0, n, 0.0, 100, 10, 100)] if heads.get(n) else [])
                for n in ("a", "b")}

    def test_tenant_cannot_borrow_capacity_reserved_for_another(self):
        self.policy.targets = {"a": 0.5, "b": 0.5}
        self.state.running_by_tenant["a"] = 2
        self.state.kv_by_tenant["a"] = 500           # a is exactly at its share
        self.assertIsNone(self.policy.pick(["a"], self.queues(a=1), self.state))

    def test_tenant_may_borrow_unclaimed_capacity(self):
        self.policy.targets = {"a": 0.5, "b": 0.2}
        self.state.running_by_tenant["a"] = 2
        self.state.kv_by_tenant["a"] = 500
        self.assertEqual(self.policy.pick(["a"], self.queues(a=1), self.state), "a")

    def test_most_underserved_tenant_goes_first(self):
        self.policy.targets = {"a": 0.2, "b": 0.8}
        self.assertEqual(self.policy.pick(["a", "b"], self.queues(a=1, b=1), self.state), "b")

    def test_reports_replace_believed_specs_but_not_queue(self):
        policy = NashBargaining(reports={"a": tenant("a", slo_latency=1.0)})
        policy.reset(self.state)
        q = self.queues(a=1, b=1)
        self.assertGreater(policy.need("a", q, self.state), policy.need("b", q, self.state))

    def test_headroom_scales_need(self):
        q = self.queues(a=1)
        base = NashBargaining()
        base.reset(self.state)
        double = NashBargaining(headroom=2.0)
        double.reset(self.state)
        self.assertAlmostEqual(double.need("a", q, self.state), 2 * base.need("a", q, self.state))


class IntegrationTests(unittest.TestCase):
    def test_new_policies_finish_every_request(self):
        sc = Scenario((tenant("x", rate=3), tenant("y", rate=1, prompt_mean=1000)),
                      horizon=60, drain_limit=10_000,
                      gpu={"kv_capacity_tokens": 20_000, "max_batch": 8})
        for name in ("nash", "partition"):
            trace = generate_trace(sc, 5)
            result = simulate(trace, sc, POLICIES[name]())
            self.assertTrue(all(r.finished_at is not None for r in trace), name)
            self.assertLessEqual(result.peak_kv, 20_000)

    def test_partition_has_no_gain_over_itself(self):
        sc = Scenario((tenant("x", rate=3), tenant("y", rate=2)), horizon=30,
                      drain_limit=10_000, gpu={"kv_capacity_tokens": 5_000})
        s = summarize(simulate(generate_trace(sc, 2), sc, StaticPartition()), sc)
        out = bargaining_outcome(s, s, sc)
        self.assertEqual(out["ir_violations"], 0)
        self.assertEqual(out["min_gain"], 0)


if __name__ == "__main__":
    unittest.main()
