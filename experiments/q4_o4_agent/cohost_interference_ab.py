"""Controlled 4-condition co-hosting interference benchmark on E5:
  GPU 0: live :8100 daily inference server (UNMODIFIED)
  GPUs 1 & 2: /mnt/ssd2/vjp-opt-1217/host/candidate running 64K VJP fwd+bwd

Compares 4 CPU/pool isolation configs on the EXACT same 64K VJP workload:
  C1_shared_cpu0     : default STRATA_HOST_CORE=first (both host threads on CPU 0)
  C2_host_last_only  : STRATA_HOST_CORE=last + STAGE=19,39 (NO STRATA_POOL_CORES -> worker 0 still on CPU 0!)
  C3_astra_pool_1_18 : STRATA_HOST_CORE=last + STAGE=19,39 + STRATA_POOL_CORES=1..18 (CPU 0 clear, pools shared)
  C4_disjoint_10_18  : STRATA_HOST_CORE=last + STAGE=19,39 + STRATA_POOL_CORES=10..18 (CPU 0 clear, half-disjoint pools)

Measures BOTH warm (99% expert cache hit) and cold (~85% hit) :8100 decode tok/s,
VJP 64K tps, thread CPU0 collision count, vmstat reclaim/swap deltas, and PCIe MB/s.
"""

from __future__ import annotations

import glob
import json
import os
import statistics
import subprocess as sp
import sys
import tempfile
import threading
import time
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, "/mnt/ssd2/vjp-opt-1217")
from vjp_tuner import build_strata_args, build_vjp_tune_config

EXE = "/mnt/ssd2/vjp-opt-1217/host/candidate"
OUT_JSON = Path("/mnt/ssd2/vjp-opt-1217/bench/cohost_ab_4cond.json")

WARM_PROMPT = "Write the positive integers from 1 to 500 in ascending order, separated by a single space. Do not explain."
COLD_PROMPTS = [
    "List 6 key differences between Linux epoll edge-triggered and level-triggered modes in concise bullet points.",
    "Summarize how PCIe Gen3 x16 lane width, TLP overhead, and root complex arbitration affect GPU-to-host DMA.",
    "Explain why single-socket 4-channel DDR4 memory bandwidth becomes a shared bottleneck across multiple PCIe GPUs.",
    "Contrast copy-on-write page faults, kswapd background reclaim, and direct reclaim stalls in Linux virtual memory.",
]


def read_vmstat():
    keys = ("pswpin", "pswpout", "pgmajfault", "pgsteal_direct", "pgsteal_kswapd")
    out = {}
    for line in open("/proc/vmstat"):
        k = line.split()[0]
        if k in keys:
            out[k] = int(line.split()[1])
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            out["mem_avail_mib"] = int(line.split()[1]) // 1024
            break
    return out


def thread_cpu0_count(pid: int) -> dict:
    affs = Counter()
    for tdir in glob.glob(f"/proc/{pid}/task/*"):
        try:
            for l in open(f"{tdir}/status"):
                if l.startswith("Cpus_allowed_list:"):
                    affs[l.split(":", 1)[1].strip()] += 1
                    break
        except OSError:
            pass
    return {"cpu0_pinned": affs.get("0", 0), "top_affs": dict(affs.most_common(6))}


def probe_8100(prompt: str, max_tokens: int = 80) -> dict:
    body = {
        "model": "qwen4-35b-a3b-ud-q4_k_xl",
        "messages": [{"role": "user", "content": prompt}],
        "stream": True, "temperature": 0, "max_tokens": max_tokens, "reasoning_effort": "off",
    }
    req = urllib.request.Request(
        "http://127.0.0.1:8100/v1/chat/completions",
        data=json.dumps(body).encode(), headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    ev = []
    with urllib.request.urlopen(req, timeout=90) as f:
        for line in f:
            if not line.startswith(b"data:") or b"[DONE]" in line:
                continue
            for ch in json.loads(line[5:]).get("choices", []):
                if ch.get("delta", {}).get("content"):
                    ev.append(time.time())
    t1 = time.time()
    rate = (len(ev) - 1) / max(1e-6, ev[-1] - ev[0]) if len(ev) >= 2 else 0.0
    ttft = (ev[0] - t0) if ev else (t1 - t0)
    return {"toks": len(ev), "ttft_s": round(ttft, 3), "tok_s": round(rate, 1), "wall_s": round(t1 - t0, 2)}


def receive(p, kind: str) -> dict:
    for line in p.stdout:
        if line.startswith(kind):
            return dict(t.split("=", 1) for t in line.split()[1:] if "=" in t)
        if line.startswith("ERR"):
            raise RuntimeError(line.strip())
    raise RuntimeError(f"EOF waiting for {kind}")


def run_vjp_step(p, tmpdir: Path, T: int = 32768):
    rng = np.random.default_rng(42)
    tokens = rng.integers(64, 20000, T, dtype=np.int32)
    pos = np.arange(4096, 4096 + 48, dtype=np.int32)
    data = rng.normal(0, 0.04, (len(pos), 8192)).astype(np.float32)
    read = np.arange(T - 512, T, dtype=np.int32)
    top = rng.normal(0, 0.0001, (len(read), 2048)).astype(np.float32)
    for name, arr in [
        ("tokens", tokens), ("cu_seqlens", np.array([0, T], np.int32)), ("readout", read),
        ("pos", pos), ("data", data), ("zero", np.zeros((len(pos), 2048), np.float32)), ("top", top),
    ]:
        arr.tofile(tmpdir / f"{name}.bin")

    (tmpdir / "req.txt").write_text(
        f"T {T}\noutput_kind hidden\nkeep_ckpt 1\nmax_layer -1\n"
        f"out_shm_path {tmpdir}/out.bin\nn_cu_seqlens 2\nn_readout {len(read)}\n"
        f"n_inject 1\n0 {len(pos)} {tmpdir}/pos.bin {tmpdir}/zero.bin\n"
        f"n_inject_hc_replace 1\n2 {len(pos)} {tmpdir}/pos.bin {tmpdir}/data.bin\n"
    )
    t0 = time.time()
    print(f"GRAD_FWD {tmpdir}", file=p.stdin, flush=True)
    f_res = receive(p, "GRAD_OK")
    ckpt_id = f_res["ckpt_id"]
    (tmpdir / "req.txt").write_text(
        f"ckpt_id {ckpt_id}\nT {T}\noutput_kind hidden\nrelease_ckpt 1\n"
        f"n_readout {len(read)}\ntop_grad_shm_path {tmpdir}/top.bin\n"
        f"n_taps_hc 1\n2 {len(pos)} {tmpdir}/pos.bin {tmpdir}/grad.bin\n"
    )
    print(f"GRAD_BWD {tmpdir}", file=p.stdin, flush=True)
    b_res = receive(p, "GRAD_OK")
    dt = time.time() - t0
    return {"T": T, "wall_s": round(dt, 2), "tps": round(T / dt, 1), "fwd_ms": f_res.get("fwd_ms"), "bwd_ms": b_res.get("bwd_ms")}


def run_condition(name: str, extra_env: dict, cold_prompt: str) -> dict:
    cfg = build_vjp_tune_config("1,2", profile="32k", resident_cpu_experts="off")
    cfg.max_context = 32768
    cfg.layer_split = "20"
    cfg.vram_reserve_mib, cfg.vram_reserve_later_mib = 4800, 4500
    args, env = build_strata_args(cfg)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = "1,2"
    env.update(STRATA_VJP_INPUT_FLOOR="2", STRATA_VJP_FFN_CHUNK="2048")
    # Clear any inherited cohost vars before setting condition vars
    for k in ("STRATA_HOST_CORE", "STRATA_POOL_CORES", "STRATA_VJP_STAGE_CPUS"):
        env.pop(k, None)
    env.update(extra_env)

    print(f"\n=== Running {name}: {extra_env} ===", flush=True)
    vm0 = read_vmstat()
    vjp_stats = []
    stop_vjp = threading.Event()
    dmon_rx = []

    p = sp.Popen([EXE, "--serve", *args], env=env, stdin=sp.PIPE, stdout=sp.PIPE, stderr=sp.DEVNULL, text=True, bufsize=1)
    try:
        receive(p, "READY")
        aff = thread_cpu0_count(p.pid)
        print(f"  VJP pid={p.pid} aff={aff}", flush=True)

        def _vjp_loop():
            with tempfile.TemporaryDirectory(dir="/dev/shm") as tmp:
                tp = Path(tmp)
                while not stop_vjp.is_set():
                    try:
                        vjp_stats.append(run_vjp_step(p, tp, T=32768))
                    except Exception as e:
                        print(f"  [vjp err] {e}", flush=True)
                        break

        def _dmon_loop():
            dp = sp.Popen(["nvidia-smi", "dmon", "-s", "t", "-d", "1", "-i", "0,1,2"], stdout=sp.PIPE, text=True)
            try:
                for l in dp.stdout:
                    if stop_vjp.is_set():
                        break
                    parts = l.split()
                    if len(parts) >= 3 and parts[0] in ("0", "1", "2"):
                        try:
                            dmon_rx.append((int(parts[0]), int(parts[1]), int(parts[2])))
                        except ValueError:
                            pass
            finally:
                dp.terminate()

        th_vjp = threading.Thread(target=_vjp_loop, daemon=True)
        th_dmon = threading.Thread(target=_dmon_loop, daemon=True)
        th_vjp.start()
        th_dmon.start()

        # Wait 4s so VJP is actively mid-forward/backward on GPUs 1 & 2
        time.sleep(4.0)
        warm_runs = [probe_8100(WARM_PROMPT) for _ in range(4)]
        cold_runs = [probe_8100(cold_prompt) for _ in range(2)]

        stop_vjp.set()
        th_vjp.join(timeout=90)
        th_dmon.join(timeout=5)
    finally:
        try:
            p.stdin.close()
            p.wait(timeout=15)
        except Exception:
            p.kill()

    vm1 = read_vmstat()
    vm_delta = {k: vm1[k] - vm0[k] for k in vm0 if k != "mem_avail_mib"}
    vm_delta["mem_avail_mib_end"] = vm1["mem_avail_mib"]
    g12_rx = [rx for g, rx, tx in dmon_rx if g in (1, 2)]
    g12_tx = [tx for g, rx, tx in dmon_rx if g in (1, 2)]
    res = {
        "name": name,
        "env": extra_env,
        "aff": aff,
        "warm_med_tok_s": round(statistics.median(r["tok_s"] for r in warm_runs), 1),
        "warm_runs": warm_runs,
        "cold_med_tok_s": round(statistics.median(r["tok_s"] for r in cold_runs), 1),
        "cold_runs": cold_runs,
        "vjp_steps": vjp_stats,
        "vm_delta": vm_delta,
        "gpu12_rx_max_mbs": max(g12_rx) if g12_rx else 0,
        "gpu12_tx_max_mbs": max(g12_tx) if g12_tx else 0,
    }
    print(
        f"  RESULT {name}: warm_med={res['warm_med_tok_s']} tok/s | cold_med={res['cold_med_tok_s']} tok/s | "
        f"cpu0_pinned={aff['cpu0_pinned']} | vjp_tps={[s['tps'] for s in vjp_stats]} | vm_delta={vm_delta}",
        flush=True,
    )
    return res


def main():
    # Idle baseline first
    idle_warm = [probe_8100(WARM_PROMPT) for _ in range(3)]
    idle_cold = [probe_8100(COLD_PROMPTS[0]) for _ in range(1)]
    results = {
        "idle": {
            "warm_med_tok_s": round(statistics.median(r["tok_s"] for r in idle_warm), 1),
            "warm_runs": idle_warm,
            "cold_runs": idle_cold,
        },
        "conditions": [],
    }
    print(f"IDLE baseline: warm_med={results['idle']['warm_med_tok_s']} tok/s | cold={idle_cold[0]['tok_s']} tok/s", flush=True)

    conds = [
        ("C1_shared_cpu0", {"STRATA_HOST_CORE": "first"}, COLD_PROMPTS[0]),
        ("C2_host_last_only", {"STRATA_HOST_CORE": "last", "STRATA_VJP_STAGE_CPUS": "19,39"}, COLD_PROMPTS[1]),
        ("C3_astra_pool_1_18", {
            "STRATA_HOST_CORE": "last",
            "STRATA_VJP_STAGE_CPUS": "19,39",
            "STRATA_POOL_CORES": ",".join(map(str, range(1, 19))),
        }, COLD_PROMPTS[2]),
        ("C4_disjoint_10_18", {
            "STRATA_HOST_CORE": "last",
            "STRATA_VJP_STAGE_CPUS": "19,39",
            "STRATA_POOL_CORES": ",".join(map(str, range(10, 19))),
        }, COLD_PROMPTS[3]),
    ]
    for name, extra_env, cp in conds:
        results["conditions"].append(run_condition(name, extra_env, cp))
        time.sleep(3.0)

    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved full 4-condition benchmark -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
