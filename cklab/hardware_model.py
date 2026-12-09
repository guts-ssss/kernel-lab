"""Hardware reference cost model & Blackwell B200/B300 prior lessons.

Provides:
  1. Reference throughput profiles (B300 / B200 / H200 / H100 / generic CUDA)
     for pre-implementation and post-measurement roofline/regime classification
     (low-latency vs high-throughput, achieved HBM bandwidth & efficiency).
  2. Curated SM100/Blackwell `hardware_lesson` seed cards that can be loaded
     into TrajectoryPlaybook and retrieved on demand when relevant tags match.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class HardwareProfile:
    name: str
    arch: str
    sm_count: int
    sm_clock_ghz: float
    hbm_read_tb_s: float
    hbm_write_tb_s: float
    hbm_combined_tb_s: float
    l1_knee_kb_per_sm: float
    stg_bytes_per_cycle_per_sm: float
    mufu_ex2_relative_to_b200: float
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Provisional microbenchmark reference anchors (B200/B300 figures informed by
# SGLang performance-cuda.md; always validate critical decisions by measurement).
HARDWARE_PROFILES: dict[str, HardwareProfile] = {
    "b300": HardwareProfile(
        name="NVIDIA B300 (SM103)",
        arch="sm_103",
        sm_count=148,
        sm_clock_ghz=1.96,
        hbm_read_tb_s=7.05,
        hbm_write_tb_s=6.30,
        hbm_combined_tb_s=7.60,
        l1_knee_kb_per_sm=36.0,
        stg_bytes_per_cycle_per_sm=32.0,
        mufu_ex2_relative_to_b200=2.0,
        notes="Matches B200 reference rates except MUFU.EX2 runs at ~2x rate.",
    ),
    "b200": HardwareProfile(
        name="NVIDIA B200 (SM100)",
        arch="sm_100",
        sm_count=148,
        sm_clock_ghz=1.96,
        hbm_read_tb_s=7.05,
        hbm_write_tb_s=6.30,
        hbm_combined_tb_s=7.60,
        l1_knee_kb_per_sm=36.0,
        stg_bytes_per_cycle_per_sm=32.0,
        mufu_ex2_relative_to_b200=1.0,
        notes="148 SMs, ~32 KB bytes-in-flight/SM reaches ~90% HBM read peak.",
    ),
    "h200": HardwareProfile(
        name="NVIDIA H200 (SM90)",
        arch="sm_90",
        sm_count=132,
        sm_clock_ghz=1.83,
        hbm_read_tb_s=4.50,
        hbm_write_tb_s=4.10,
        hbm_combined_tb_s=4.80,
        l1_knee_kb_per_sm=48.0,
        stg_bytes_per_cycle_per_sm=32.0,
        mufu_ex2_relative_to_b200=1.0,
        notes="Packed bf16x2/f16x2 FMA at 2x B200 rate; STS.128 reaches 128 B/cycle.",
    ),
    "h100": HardwareProfile(
        name="NVIDIA H100 (SM90)",
        arch="sm_90",
        sm_count=132,
        sm_clock_ghz=1.83,
        hbm_read_tb_s=3.10,
        hbm_write_tb_s=2.85,
        hbm_combined_tb_s=3.35,
        l1_knee_kb_per_sm=48.0,
        stg_bytes_per_cycle_per_sm=32.0,
        mufu_ex2_relative_to_b200=1.0,
        notes="Hopper SXM5 baseline profile.",
    ),
}


def resolve_hardware_profile(hardware_hint: str) -> HardwareProfile:
    h = (hardware_hint or "").lower()
    if "b300" in h or "103" in h:
        return HARDWARE_PROFILES["b300"]
    if "b200" in h or "100" in h or "blackwell" in h:
        return HARDWARE_PROFILES["b200"]
    if "h200" in h:
        return HARDWARE_PROFILES["h200"]
    if "h100" in h or "90" in h:
        return HARDWARE_PROFILES["h100"]
    return HARDWARE_PROFILES["b300"]


def tensor_bytes(obj: Any) -> int:
    """Recursively sum byte footprint of tensors in an input or output container."""
    total = 0
    if hasattr(obj, "numel") and hasattr(obj, "element_size"):
        return int(obj.numel()) * int(obj.element_size())
    if isinstance(obj, (tuple, list)):
        for x in obj:
            total += tensor_bytes(x)
    elif isinstance(obj, dict):
        for v in obj.values():
            total += tensor_bytes(v)
    return total


def estimate_workload_roofline(
    bytes_read: int,
    bytes_written: int,
    measured_ms: float | None,
    hardware_hint: str,
    estimated_ctas: int | None = None,
) -> dict[str, Any]:
    """Classify a workload as low-latency vs high-throughput and estimate HBM roofline gap."""
    prof = resolve_hardware_profile(hardware_hint)
    total_bytes = max(0, int(bytes_read) + int(bytes_written))
    # Theoretical minimum transfer time assuming one-pass ideal fusion over HBM
    t_read_ms = (bytes_read / (prof.hbm_read_tb_s * 1e12)) * 1e3 if prof.hbm_read_tb_s > 0 else 0.0
    t_write_ms = (bytes_written / (prof.hbm_write_tb_s * 1e12)) * 1e3 if prof.hbm_write_tb_s > 0 else 0.0
    t_comb_ms = (total_bytes / (prof.hbm_combined_tb_s * 1e12)) * 1e3 if prof.hbm_combined_tb_s > 0 else 0.0
    # Single-pass memory lower bound (max of directional & combined limits, plus ~3us launch floor)
    hbm_floor_ms = max(t_read_ms, t_write_ms, t_comb_ms)
    min_bound_ms = max(hbm_floor_ms, 0.003)

    # Regime heuristic: small transfer (< 16 MB) or <= 2 waves of SMs => low-latency dominated
    if estimated_ctas is not None and estimated_ctas <= prof.sm_count * 2:
        regime = "low_latency"
    elif total_bytes < 16 * 1024 * 1024:
        regime = "low_latency"
    else:
        regime = "high_throughput"

    achieved_tb_s = None
    hbm_util_pct = None
    gap_to_floor = None
    headroom_hint = "unknown"
    if measured_ms is not None and measured_ms > 0:
        achieved_tb_s = (total_bytes / (measured_ms * 1e-3)) / 1e12
        hbm_util_pct = min(999.0, (hbm_floor_ms / measured_ms) * 100.0) if hbm_floor_ms > 0 else None
        gap_to_floor = measured_ms / min_bound_ms
        if regime == "low_latency":
            headroom_hint = (
                "near_launch_or_latency_floor"
                if measured_ms <= 0.035
                else "latency_chain_or_underfilled_sms"
            )
        elif hbm_util_pct is not None:
            if hbm_util_pct >= 80.0:
                headroom_hint = "near_hbm_roofline"
            elif hbm_util_pct >= 50.0:
                headroom_hint = "moderate_hbm_headroom"
            else:
                headroom_hint = "large_headroom_check_spills_or_fusion"

    return {
        "profile": prof.arch,
        "regime": regime,
        "bytes_read": int(bytes_read),
        "bytes_written": int(bytes_written),
        "total_bytes": total_bytes,
        "hbm_floor_ms": round(hbm_floor_ms, 6),
        "min_bound_ms": round(min_bound_ms, 6),
        "achieved_tb_s": round(achieved_tb_s, 3) if achieved_tb_s is not None else None,
        "hbm_util_pct": round(hbm_util_pct, 1) if hbm_util_pct is not None else None,
        "gap_to_floor": round(gap_to_floor, 2) if gap_to_floor is not None else None,
        "headroom_hint": headroom_hint,
    }


def build_blackwell_hardware_seed_cards() -> list[dict[str, Any]]:
    """Curated, retrieval-gated Blackwell B200/B300 hardware_lesson cards.

    Kept out of prompts unless retrieved by matching hardware/bottleneck/mechanism tags.
    """
    return [
        {
            "card_id": "card_hw_b300_reg_spill_smem",
            "card_type": "hardware_lesson",
            "title": "Keep memory-bound kernels near <=64 regs/thread and check both spills and shared memory",
            "source_run_id": "seed_blackwell_ref_v1",
            "source_task_id": "__hardware_seed_blackwell__",
            "source_trial_id": "seed_001",
            "operator_family": "general_gpu_kernel",
            "hardware_target": "b300_sm103",
            "dtype": "bf16",
            "bottleneck_tags": ["memory_bound", "occupancy", "register_pressure", "multi_op_fusion"],
            "mechanism_tags": ["triton_jit", "cuda_inline_or_cpp", "explicit_warp_stage_cfg"],
            "bottleneck_signature": "Memory-bound fused kernel with wide tile or high live register count showing slow throughput despite single-pass fusion",
            "actionable_pattern": (
                "Inspect compiled n_regs, n_spills, and shared_bytes after compilation. "
                "For memory-bound kernels, keep register usage near <=64 regs/thread to preserve occupancy, "
                "prefer recomputing cheap intermediates over spilling, and note that CUDA 13 smem-spilling "
                "shifts spills into shared_bytes rather than local stack bytes."
            ),
            "code_snippet": "# Prefer smaller BLOCK_N / lower live-tensor lifetime or 2-pass over register spills.\n# Aim for n_spills == 0 and check shared_bytes alongside n_regs.",
            "pitfalls": "Dynamic indexing into a small register array or wide live FP32 buffers triggers local/smem spills and drops occupancy sharply.",
            "evidence": {
                "source": "Blackwell SM100/SM103 microarchitecture reference",
                "robust_verdict": "REFERENCE",
            },
            "speedup_vs_parent": 1.15,
            "speedup_vs_baseline": 1.50,
        },
        {
            "card_id": "card_hw_b300_mufu_ex2_rate",
            "card_type": "hardware_lesson",
            "title": "B300 MUFU.EX2 runs at 2x B200 rate; MUFU ops share one 1/16-FMA pipe",
            "source_run_id": "seed_blackwell_ref_v1",
            "source_task_id": "__hardware_seed_blackwell__",
            "source_trial_id": "seed_002",
            "operator_family": "fused_reduction_softmax",
            "hardware_target": "b300_sm103",
            "dtype": "bf16",
            "bottleneck_tags": ["mufu_bound", "row_reduction", "multi_op_fusion", "memory_bound"],
            "mechanism_tags": ["fast_math_activation", "single_pass_fusion", "triton_jit"],
            "bottleneck_signature": "Softmax, SiLU, GeGLU, or normalization kernels issuing exp/rsqrt/tanh/rcp per element on B200/B300",
            "actionable_pattern": (
                "On B200/B300, MUFU (ex2, rcp, rsqrt, tanh) shares one pipe at ~1/16 FMA rate, "
                "and B300 uniquely doubles MUFU.EX2 throughput over B200. Replace expensive div/exp chains "
                "with base-2 exp2 (log2(e) scaling) or reciprocal multiply where accuracy gates allow, "
                "and avoid redundant transcendental calls inside inner loops."
            ),
            "code_snippet": "# Softmax / activation tip on B300:\n# exp(x) == exp2(x * 1.4426950408889634); hoist inv_sum = 1.0 / sum outside element loop.",
            "pitfalls": "Approximate fast-math activations must still pass the independent FP64 golden magnitude and directional-drift dual gate.",
            "evidence": {
                "source": "Blackwell B200/B300 microbenchmark reference",
                "robust_verdict": "REFERENCE",
            },
            "speedup_vs_parent": 1.10,
            "speedup_vs_baseline": 1.40,
        },
        {
            "card_id": "card_hw_b300_l1_knee_and_stg_sector",
            "card_type": "hardware_lesson",
            "title": "Respect the 32B STG write sector and L1 knee (~32-40 KB LDG in flight per SM)",
            "source_run_id": "seed_blackwell_ref_v1",
            "source_task_id": "__hardware_seed_blackwell__",
            "source_trial_id": "seed_003",
            "operator_family": "fused_norm_gated_mlp",
            "hardware_target": "b300_sm103",
            "dtype": "bf16",
            "bottleneck_tags": ["memory_bound", "dual_output", "non_pow2_hidden", "multi_op_fusion"],
            "mechanism_tags": ["vectorized_block_load", "single_pass_fusion", "triton_jit"],
            "bottleneck_signature": "High-throughput fused kernels with heavy reads/writes or large shared-memory carveouts on B200/B300",
            "actionable_pattern": (
                "Write full contiguous 32-byte sectors (partial sector writes lose 30-63% HBM write bandwidth; "
                "STG drains at 32 B/cycle/SM). Keep ~32 KB bytes-in-flight/SM for ~90% HBM read peak, "
                "but avoid exceeding L1 capacity with contiguous LDG.128 requests under large smem carveouts "
                "(the L1 knee stalls LDS/STS/SHFL by global-memory latency)."
            ),
            "code_snippet": "# Ensure contiguous coalesced row writes (32B aligned sectors) and avoid strided scatter stores.\n# Validate alignment against actual row_stride, not just row length N.",
            "pitfalls": "Strided or padded non-contiguous inputs can break vector alignment even when N is a power of 2; always validate strides.",
            "evidence": {
                "source": "Blackwell B200/B300 microbenchmark reference",
                "robust_verdict": "REFERENCE",
            },
            "speedup_vs_parent": 1.12,
            "speedup_vs_baseline": 1.45,
        },
        {
            "card_id": "card_hw_sm100_tcgen05_tma_cluster_pdl",
            "card_type": "hardware_lesson",
            "title": "SM100/SM103 CUDA constraints: tcgen05 TMEM permit, setmaxnreg launch_bounds, cluster<=2, late PDL",
            "source_run_id": "seed_blackwell_ref_v1",
            "source_task_id": "__hardware_seed_blackwell__",
            "source_trial_id": "seed_004",
            "operator_family": "tensorcore_gemm_attention",
            "hardware_target": "b300_sm103",
            "dtype": "bf16",
            "bottleneck_tags": ["tensorcore", "tma", "cluster", "pdl", "warp_specialization"],
            "mechanism_tags": ["cuda_inline_or_cpp", "tl_dot_tensorcore"],
            "bottleneck_signature": "Hand-written Blackwell CUDA/CuTe kernels using tcgen05, TMEM, TMA, setmaxnreg, clusters, or PDL",
            "actionable_pattern": (
                "Enforce five SM100/SM103 invariants: (1) any tcgen05 instruction (even in a dead branch) caps occupancy to 1 CTA/SM "
                "until tcgen05.relinquish_alloc_permit; (2) setmaxnreg requires two-arg __launch_bounds__(threads, min_blocks) or ptxas drops it; "
                "(3) keep thread-block cluster size <= 2 on B200/B300 (larger clusters strand uneven-GPC SMs); "
                "(4) guard single-thread ops with elect_one_lane, not threadIdx.x == 0; "
                "(5) call PDLTriggerSecondary() late right before final stores, and start consumer mbarrier parity=0 vs producer parity=1."
            ),
            "code_snippet": "// __global__ __launch_bounds__(THREADS, MIN_BLOCKS) required for setmaxnreg\n// Cluster size <= 2 on B200/B300; mbarrier consumer parity=0, producer parity=1.",
            "pitfalls": "Wrong mbarrier initial parity hangs on round 2; early PDL trigger packs the next kernel onto few free SMs and regresses latency.",
            "evidence": {
                "source": "Blackwell SM100/SM103 PTX & SASS engineering guide",
                "robust_verdict": "REFERENCE",
            },
            "speedup_vs_parent": 1.20,
            "speedup_vs_baseline": 2.00,
        },
    ]
