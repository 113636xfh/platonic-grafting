"""Topology-aware auto-tuner and launch configurator for multi-GPU Strata VJP training.

Built on the verified Volta (`sm_70`) 64K / 1,100+ tok/s Strata VJP configuration
(`VJP_dtrata/configs/strata-e5-qwen4-vjp-64k-2gpu.json`) and generalized cleanly
across 1, 2, 3, and 4+ GPU topologies:

- Balanced fwd + partial-bwd layer splitting (`resolve_layer_split`)
- Large-chunk pipeline saturation (`target_tokens = 16K / 32K / 64K`, `pipe_chunk = 2048..4096`)
  so MoE expert batch sizes stay above the Volta `i8h` FP16 Tensor Core threshold (`avg >= 160`)
  while keeping 2/3/4-GPU pipeline bubbles low
- Proper VRAM reservation (`--vram-reserve-mib`, `STRATA_VJP_VRAM_RESERVE_MIB`) so
  `STRATA_VJP_VRAM_CKPT` keeps layer boundary checkpoints resident in VRAM instead of spilling
  every layer over PCIe
- Full Volta WMMA / Q8 / GDN / PA_V70_FAST acceleration flags enabled by default
"""

from __future__ import annotations

import math
import os
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple


@dataclass
class VjpTuneConfig:
    gpus: List[int]
    n_layers: int = 40
    min_tap_layer: int = 0
    profile: str = "32k"  # "8k" | "16k" | "32k" | "64k"
    layer_split: str = ""
    split_devices: str = ""
    pipe_chunk: int = 4096
    target_tokens: int = 32768
    max_batch_samples: int = 512
    max_context: int = 65536
    prefill_chunk: int = 512
    prefill_pipe: int = 700
    kv_resident: int = 4096
    vram_reserve_mib: int = 3840
    vram_reserve_later_mib: int = 3328
    vjp_vram_reserve_mib: int = 1280
    ple_io: str = "mmap"
    ple_row_cache: int = 16777216
    resident_cpu_experts: bool = False
    estimated_bubble_pct: float = 0.0
    env_overrides: Dict[str, str] = field(default_factory=dict)

    @property
    def n_gpus(self) -> int:
        return len(self.gpus)

    def summary(self) -> str:
        exp_mode = "resident-cpu" if self.resident_cpu_experts else "mmap"
        return (
            f"[tuner] gpus={','.join(map(str, self.gpus))} (P={self.n_gpus}) "
            f"profile={self.profile} split='{self.layer_split or 'none'}' "
            f"target_T={self.target_tokens} pipe_chunk={self.pipe_chunk} "
            f"est_bubble={self.estimated_bubble_pct:.1f}% "
            f"max_ctx={self.max_context} vram_res={self.vram_reserve_mib}/{self.vram_reserve_later_mib}MiB "
            f"experts={exp_mode} WMMA+GR_V70+PA_V70_FAST=1"
        )


def _available_ram_gib() -> Optional[float]:
    """Read MemAvailable in GiB on Linux; returns None on non-Linux hosts."""
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    kb = int(line.split()[1])
                    return kb / (1024.0 * 1024.0)
    except OSError:
        return None
    return None


def resolve_layer_split(
    n_layers: int,
    n_gpus: int,
    min_tap_layer: int = 0,
    fwd_weight: float = 1.0,
    bwd_weight: float = 1.55,
    embed_cost: float = 0.6,
    head_cost: float = 2.2,
    stage_speed_weights: Optional[Sequence[float]] = None,
) -> List[int]:
    """Compute balanced pipeline stage split points for VJP (fwd + partial bwd)."""
    if n_gpus <= 1:
        return []
    if n_gpus > n_layers:
        raise ValueError(f"n_gpus={n_gpus} exceeds n_layers={n_layers}")

    costs = []
    for l in range(n_layers):
        c = fwd_weight + (bwd_weight if l >= min_tap_layer else 0.0)
        if l == 0:
            c += embed_cost
        if l == n_layers - 1:
            c += head_cost
        costs.append(c)

    if stage_speed_weights is not None:
        if len(stage_speed_weights) != n_gpus:
            raise ValueError("stage_speed_weights length must match n_gpus")
        w_sum = sum(stage_speed_weights)
        fracs = [w / w_sum for w in stage_speed_weights]
    else:
        fracs = [1.0 / n_gpus] * n_gpus

    total_cost = sum(costs)
    cum_targets = []
    acc = 0.0
    for f in fracs[:-1]:
        acc += f * total_cost
        cum_targets.append(acc)

    splits: List[int] = []
    running = 0.0
    prev = 0
    for s_idx, target in enumerate(cum_targets):
        remaining_stages = n_gpus - 1 - s_idx
        best_l = prev + 1
        best_diff = float("inf")
        cur = running
        for l in range(prev, n_layers - remaining_stages):
            cur += costs[l]
            cut = l + 1
            diff = abs(cur - target)
            if diff < best_diff:
                best_diff = diff
                best_l = cut
        splits.append(best_l)
        running = sum(costs[:best_l])
        prev = best_l
    return splits


def build_vjp_tune_config(
    gpus: Sequence[int] | str,
    n_layers: int = 40,
    min_tap_layer: int = 0,
    profile: str = "32k",
    layer_split_override: Optional[str] = None,
    pipe_chunk_override: Optional[int] = None,
    target_tokens_override: Optional[int] = None,
    resident_cpu_experts: str = "auto",  # "auto" | "on" | "off"
    stage_speed_weights: Optional[Sequence[float]] = None,
) -> VjpTuneConfig:
    """Build an optimal Volta Strata VJP runtime config for any 1/2/3/4+ GPU topology.

    Profiles:
      - `8k`  : fast debug / low-RAM (`target_T=8192`, `pipe_chunk=2048`)
      - `16k` : high-speed short-epoch (`target_T=16384`, `pipe_chunk=2048` on 3-4 GPU / `4096` on 2 GPU)
      - `32k` : recommended sweet spot (`target_T=32768`, `pipe_chunk=4096`, hits Volta i8h Tensor Cores + low bubble)
      - `64k` : max throughput (`target_T=65536`, `pipe_chunk=4096`, ~5% bubble)
    """
    if isinstance(gpus, str):
        gpu_list = [int(x.strip()) for x in gpus.split(",") if x.strip()]
    else:
        gpu_list = [int(x) for x in gpus]
    if not gpu_list:
        raise ValueError("At least one GPU index must be provided")

    n_gpus = len(gpu_list)
    profile = profile.lower()
    if profile not in ("8k", "16k", "32k", "64k"):
        raise ValueError(f"Unknown profile '{profile}'; expected 8k|16k|32k|64k")

    # 1. Balanced layer split
    if layer_split_override:
        layer_split = layer_split_override.strip()
    else:
        splits = resolve_layer_split(
            n_layers=n_layers,
            n_gpus=n_gpus,
            min_tap_layer=min_tap_layer,
            stage_speed_weights=stage_speed_weights,
        )
        layer_split = ",".join(str(x) for x in splits)
    split_devices = ",".join(str(i) for i in range(1, n_gpus))

    # 2. Token budget & pipeline chunk size
    # Key Volta insight: `pipe_chunk` must stay >= 2048 (ideally 4096) so MoE routed
    # tokens per expert exceed `kI8hMinAvg=160` and run on Volta FP16 Tensor Cores (`i8h_volta`).
    # Meanwhile `target_tokens` = 16K..64K gives M = 8..16 chunks -> <15-20% bubble even on 3-4 GPUs.
    profile_tokens = {"8k": 8192, "16k": 16384, "32k": 32768, "64k": 65536}[profile]
    target_tokens = int(target_tokens_override) if target_tokens_override else profile_tokens

    if pipe_chunk_override:
        pipe_chunk = max(512, ((int(pipe_chunk_override) + 63) // 64) * 64)
    else:
        if n_gpus == 1:
            pipe_chunk = 4096
        elif target_tokens >= 32768:
            # 32K / 4096 = 8 chunks (2G: 11%, 3G: 20%, 4G: 27%); on 4G use 2048 (16 chunks: 16%)
            pipe_chunk = 2048 if (n_gpus >= 4 and target_tokens == 32768) else 4096
        elif target_tokens >= 16384:
            pipe_chunk = 2048 if n_gpus >= 3 else 4096
        else:
            pipe_chunk = 1024 if n_gpus >= 3 else 2048

    n_chunks = max(1, math.ceil(target_tokens / pipe_chunk))
    bubble_pct = 0.0 if n_gpus == 1 else 100.0 * (n_gpus - 1) / (n_chunks + n_gpus - 1)
    max_context = max(65536 if target_tokens >= 32768 else 32768, ((target_tokens + 4095) // 4096) * 4096)

    # 3. VRAM reservation so STRATA_VJP_VRAM_CKPT keeps layer boundaries on-GPU
    # Matches verified `strata-e5-qwen4-vjp-64k-2gpu.json` (3840 / 3328 MiB)
    vram_res = 3840 if n_gpus >= 2 else 2560
    vram_res_later = 3328
    vjp_vram_res = 1280

    # 4. Expert residency (keep off by default at 32K/64K when RAM < 45 GiB because
    # 32K INT8 ckpts take ~10 GiB + 22 GiB experts; auto enables when RAM >= 48 GiB)
    if resident_cpu_experts == "on":
        use_resident = True
    elif resident_cpu_experts == "off":
        use_resident = False
    else:
        avail_gib = _available_ram_gib()
        need_gib = 45.0 if target_tokens >= 32768 else 35.0
        use_resident = bool(avail_gib is not None and avail_gib >= need_gib)

    # 5. Full verified Volta (`sm_70`) + Strata 64K VJP acceleration flags
    env_overrides = {
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CUDA_VISIBLE_DEVICES": ",".join(str(g) for g in gpu_list),
        "STRATA_NO_ARENA_THP": "1",
        # Volta Tensor Core & fused prefill kernels
        "STRATA_Q8_INPLACE": "1",
        "STRATA_PF_WMMA": "1",
        "STRATA_PF_WMMA2": "1",
        "STRATA_PF_FUSED": "1",
        "STRATA_PF_W16_CACHE_MIB": "1024",
        "STRATA_PF_W16_RESERVE_MIB": "1024",
        "STRATA_GR_V70": "1",
        "STRATA_GDN_REC_WARP": "2",
        "STRATA_Q8_V70": "1",
        "STRATA_PA_V70_FAST": "1",
        "STRATA_BATCH_GDN_GROUPS": "1",
        # Multi-GPU handoff & lookup pipelining
        "STRATA_PEER_HEAD_SPLIT": "1",
        "STRATA_SPLIT_CHUNK16K": "1",
        "STRATA_PIPED_LOOKUP": "1",
        "STRATA_SPEC_COST": "1",
        "STRATA_ADAPT_NOWAIT": "1",
        "STRATA_HANDOFF_PIPE": "4",
        "STRATA_PIPE_ADAPT_EVERY": "auto",
        "STRATA_SPLIT_CPU_SHARE": "0",
        "STRATA_FUSE_DECODE": "1",
        # VJP checkpointing & route reuse
        "STRATA_VJP_REUSE_ROUTES": "1",
        "STRATA_VJP_VRAM_CKPT": "1",
        "STRATA_VJP_VRAM_RESERVE_MIB": str(vjp_vram_res),
        "STRATA_VJP_CKPT_INT8": "1",
        "STRATA_VJP_PIPELINE": "1" if n_gpus >= 2 else "0",
        "STRATA_VJP_PIPE_CHUNK": str(pipe_chunk),
    }

    return VjpTuneConfig(
        gpus=gpu_list,
        n_layers=n_layers,
        min_tap_layer=min_tap_layer,
        profile=profile,
        layer_split=layer_split,
        split_devices=split_devices,
        pipe_chunk=pipe_chunk,
        target_tokens=target_tokens,
        max_batch_samples=max(256, target_tokens // 48),
        max_context=max_context,
        prefill_chunk=512,
        prefill_pipe=700,
        kv_resident=4096,
        vram_reserve_mib=vram_res,
        vram_reserve_later_mib=vram_res_later,
        vjp_vram_reserve_mib=vjp_vram_res,
        ple_io="mmap",
        ple_row_cache=16777216,
        resident_cpu_experts=use_resident,
        estimated_bubble_pct=bubble_pct,
        env_overrides=env_overrides,
    )


def build_strata_args(
    cfg: VjpTuneConfig,
    pack_dir: str = "/strata/data/qwen4-35b-xl/pack-trunk40",
    native_gguf: str = "/strata/data/qwen4-35b-xl/qwen4-35b-a3b-trunk40.gguf",
    ple_gguf: str = "/strata/data/qwen4-35b-xl/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
    expert_profile: str = "/strata/data/qwen4-35b-xl/expert-profile.bin",
    cuda_lib_dir: str = "/usr/local/cuda-12.9/lib64",
) -> Tuple[List[str], Dict[str, str]]:
    """Build `(strata_cli_args, env)` from a `VjpTuneConfig`."""
    args = [
        "--pack", pack_dir,
        "--native", native_gguf,
        "--native-dense-gguf", native_gguf,
        "--ple-gguf", ple_gguf,
        "--expert-profile", expert_profile,
        "--expert-cache", "auto",
        "--mmap-experts",
    ]
    if cfg.resident_cpu_experts:
        args.append("--resident-cpu-experts")
    if cfg.n_gpus >= 2:
        args += [
            "--layer-split", cfg.layer_split,
            "--split-device", cfg.split_devices,
        ]
    args += [
        "--prefill", str(cfg.prefill_chunk),
        "--max-context", str(cfg.max_context),
        "--kv", "int8",
        "--kv-resident", str(cfg.kv_resident),
        "--vram-reserve-mib", str(cfg.vram_reserve_mib),
        "--vram-reserve-later-mib", str(cfg.vram_reserve_later_mib),
        "--ple-io", cfg.ple_io,
        "--ple-row-cache", str(cfg.ple_row_cache),
        "--prefill-pipe", str(cfg.prefill_pipe),
        "--spec", "2",
        "--conversation-cache-mib", "0",
    ]

    env = os.environ.copy()
    if cuda_lib_dir:
        env["LD_LIBRARY_PATH"] = f"{cuda_lib_dir}:{env.get('LD_LIBRARY_PATH', '')}"
    env.update(cfg.env_overrides)
    return args, env


def build_token_batches(
    rows: Sequence,
    target_tokens: int,
    max_samples: int = 512,
    shuffle: bool = True,
    seed: Optional[int] = None,
) -> List[List]:
    """Pack variable-length examples into near-constant 16K/32K/64K token-budget batches."""
    items = list(rows)
    rng = random.Random(seed) if seed is not None else random
    if shuffle:
        rng.shuffle(items)

    batches: List[List] = []
    cur: List = []
    cur_t = 0
    for r in items:
        r_len = len(r[0])
        if cur and (cur_t + r_len > target_tokens or len(cur) >= max_samples):
            batches.append(cur)
            cur = []
            cur_t = 0
        cur.append(r)
        cur_t += r_len
    if cur:
        batches.append(cur)
    return batches


if __name__ == "__main__":
    for g in ("0,1", "0,1,2", "0,1,2,3"):
        for prof in ("16k", "32k", "64k"):
            c = build_vjp_tune_config(g, n_layers=40, min_tap_layer=6, profile=prof)
            print(c.summary())
