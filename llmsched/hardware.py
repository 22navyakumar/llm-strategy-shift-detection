"""Roofline derivation of the simulator's GPU cost constants.

The defaults model Llama-2-7B in FP16 on one NVIDIA A100-SXM4-80GB:

- Model (Touvron et al., 2023): 6.74e9 parameters, 32 layers, hidden size
  4096, multi-head attention (no grouped-query attention).
- GPU (NVIDIA A100 datasheet): 2,039 GB/s HBM bandwidth, 312 TFLOPS dense
  FP16/BF16 tensor throughput, 80 GB memory.
- KV cache per token = 2 (K and V) x layers x hidden x 2 bytes, the accounting
  used by PagedAttention (Kwon et al., SOSP 2023); vLLM reserves 90% of GPU
  memory by default (`gpu_memory_utilization=0.9`).

Achieved bandwidth and FLOP utilization are assumptions (80% and 50%) and are
the first parameters to vary in a sensitivity check. An iteration costs the
larger of its memory time (read all weights once, plus every resident KV
token) and its compute time (2 x params FLOPs per processed token); this is the
standard roofline bound and ignores kernel-launch and scheduling overheads.
"""
from dataclasses import dataclass

BYTES_FP16 = 2


@dataclass(frozen=True)
class ModelProfile:
    params: float
    layers: int
    hidden: int

    @property
    def weight_bytes(self):
        return self.params * BYTES_FP16

    @property
    def kv_bytes_per_token(self):
        return 2 * self.layers * self.hidden * BYTES_FP16


@dataclass(frozen=True)
class HardwareProfile:
    memory_bytes: float
    bandwidth_bytes_s: float
    peak_flops: float


LLAMA2_7B = ModelProfile(params=6.74e9, layers=32, hidden=4096)
A100_80GB = HardwareProfile(memory_bytes=80e9, bandwidth_bytes_s=2.039e12,
                            peak_flops=312e12)


def derive_costs(model=LLAMA2_7B, gpu=A100_80GB, bandwidth_util=0.8, flops_util=0.5,
                 memory_util=0.9):
    """Return the GPUSpec cost fields implied by the roofline model."""
    bandwidth = gpu.bandwidth_bytes_s * bandwidth_util
    kv_bytes = gpu.memory_bytes * memory_util - model.weight_bytes
    if kv_bytes <= 0:
        raise ValueError("Model weights do not fit in usable GPU memory")
    return {
        "kv_capacity_tokens": int(kv_bytes // model.kv_bytes_per_token),
        "weights_read_s": model.weight_bytes / bandwidth,
        "per_kv_token_s": model.kv_bytes_per_token / bandwidth,
        "per_token_compute_s": 2 * model.params / (gpu.peak_flops * flops_util),
    }
