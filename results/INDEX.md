# Experiment Record Index

This repository publishes on **two separate tracks**:

| Track | What it is | Where |
|---|---|---|
| **Research** | The mechanism, the measured results, the run records, the scoring code, the failure register. No binaries, no weights. | this repository (`docs/`, `results/`, `experiments/`, root scripts) |
| **Runtime & weights** | The trained adapters, the native `WAV → SVE3` encoder (source + binaries + GGUF packages), and the engine capability needed to run them. A practical engineering artifact. | [`RUNTIME.md`](../RUNTIME.md) — asset manifest, checksums, how to run, licence gate |

Weights never go into the git tree; they go to GitHub Releases or the runtime bundle. Raw experiment payload (audio, caches, engine logs) stays local and is regenerable.

---

## Record map

| # | Line | Dates | Question it answers | Headline result | Published record | Scripts | Local-only payload |
|---|---|---|---|---|---|---|---|
| A | Dense-host graft | 2026-12-03 → 12-05 | Can one orthogonal map + `1,179` examples give an audio-blind host an audio capability? | `27B 1/3` Stiefel: `58.0%` CORE-631, **`70.3%` MMAU** (`+10.3` over the full 36-layer donor) | [`README.md` §Core Results](../README.md), [`docs/TECHNICAL_REPORT.md` §7.1](../docs/TECHNICAL_REPORT.md), `results/eval_27b_*.json` | `bridge.py`, `graft_models.py`, `train_split_graft.py`, `infer_graft.py` | `weights/*.pt` (→ Release [`v0.1.0`](https://github.com/113636xfh/platonic-grafting/releases/tag/v0.1.0)) |
| B | Sparse-MoE host, `CORE-631` | 2026-12-06 | Do the dense-host rules survive on a `512`-expert, four-stream hyper-connection host in NF4? | Depth stops helping; **one seam is not enough**: four-boundary ladder `46.3%` / `56.9%` MMAU | [`results/q4/CORE631.md`](q4/CORE631.md), `results/q4/eval_q4_*.json` | `q4_multi.py`, `q4_procrustes.py`, `q4_train.py`, `q4_eval_core.py`, `graft_qwen4.py`, `hyperconn_bridge.py`, `ple_disk_table.py`, `q4_nf4_experts.py` | `results/q4/*.pt` (`2.2 GB`, → Release [`v0.2.0`](https://github.com/113636xfh/platonic-grafting/releases/tag/v0.2.0), md5 in [`weights/README.md`](../weights/README.md)) |
| C | Small-donor + pure JEPA | 2026-12-07 → 12-08 | How small can the seam be, and can it be trained with **zero audio labels**? | `42.2 MB` `TemporalGroupOrth`: `bench_600` `45.5%` (`+2.8` vs in-run blind), `MMAU` `59.5%` (`+5.5`). **Pure JEPA beats SFT, replicated twice** | [`results/q4_aut/EXPERIMENT_LOG.md`](q4_aut/EXPERIMENT_LOG.md) + 9 `eval_bench600_*.json`, [TECHNICAL_REPORT §5, §7.3](../docs/TECHNICAL_REPORT.md) | `temporal_group_bridge.py`, `experiments/q4_aut_legacy/` | `sweep_*.json`, `free_gen_probe_*.json` (regenerate with `eval_aut_benchmarks.py` / `free_gen_probe.py`) |
| D | Text-side seam diagnostics | 2026-12-15 | What does the seam actually do to text representations, measured without audio? | Control battery: fit vs null vs own-span, orthogonality with/without bias, polar decomposition, injection-scale sweeps, novel-span holdouts | No published table yet (numbers live in the payload logs) | `experiments/q4_text_diagnostic/` | `results/q4_text/` (`3.7 GB` `.npz`, `SHA256SUMS` in the directory) |
| E | Audio-Agent adapters `v2 → v3-sft → v4-lora64` | 2026-12-14 → 12-16 | Can a `0.5M`–`30M` seam drive free generation **and** native tool calling on a frozen `35B`? | `L2-ARCTIC` WER `7.4%`, `SmartInteract` `48/50`, `BFCL` `50/50`, `AdvBench` `97/100`, `MMSU` `56.0%`, `MMAU` Speech `60.0%` | [`README.md` §Latest Breakthrough](../README.md), [STATUS §1.1](../STATUS.md). Dated internal logs stay local: `EXPERIMENT_LOG_20261215.md`, `EXPERIMENT_LOG_20261216.md`, `REVIEW_20261216.md`, `retest/REPORT.md` | `experiments/q4_o4_agent/` (`o4_agent_*.py`, `o4_v3_*.py`, `o4_v4_*.py`, `audit_dec16.py`) | `results/q4_o4_agent/*.npz` (adapters and bundles), dataset manifests, live-eval reports |
| F | Paired multi-voice suite, native runtime, speed, no-tool misfire | 2026-12-17 → 12-19 | Can the adapter be ported out of PyTorch, made fast, and behave sanely when no tools exist? | Breeze `149/152` (`98.0%`), encoder `3.79 s → 95 ms` (`39.8×`), end-to-end `643 ms`, misfire `4/16 → 0/16` | **[`results/q4_o4_agent/AUDIO_AGENT_20261219.md`](q4_o4_agent/AUDIO_AGENT_20261219.md)** | `experiments/q4_o4_agent/paired_1217/`, `native/o4/` | `breeze_1217/`, `paired_1217/`, `role_pairs_1217/`, `native_1219/`, `speed_1219/`, `chat_rl_1219/`, `export_1218/`, `export_1219/`, `deploy_1218/` (audio, SVE3, engine logs) |
| G | Engine-side capability work | 2026-12-08 → 12-19 | What does a host engine need to provide for grafting and native audio? | Four-stream write loci, `SVE3` embedding-file injection, a replace write of the whole `hc × n_embd` bundle at layer 2 | The **accepting code** is published: [`native/o4/integration/engine_accept_code.md`](../native/o4/integration/engine_accept_code.md). The engine itself (source or binary) is not part of this release | — | engine logs, host configs, `configs/`, `start_strata_e5_2gpu.sh` |

---

## Rules we keep when adding a record

1. **A published record is machine-independent.** No host names, local absolute paths, ports, LAN addresses or session ids. It carries: `n`, the scorer used, temperature, the checkpoint SHA-256, the caveats, and any regression that went the wrong way.
2. **One published record per milestone, not per run.** Dated internal working logs may stay local, but they must be listed in the table above so a reader knows they exist and how to regenerate them.
3. **Raw payload never enters git.** Audio, checkpoints, caches, SVE3 files, engine logs, deployment configs. The record names the directory and gives the command that rebuilds it.
4. **Numbers in [`STATUS.md`](../STATUS.md) must trace to a record file here.** If a number cannot be traced, it is removed from `STATUS.md`.
5. **Comparability note required.** `CORE-631` (unconstrained generation, blind `0.0%`) and `bench_600` (constrained argmax, blind `42.7–45.2%`) are never compared in absolute terms.

## What is deliberately out of git, and how to get it back

| Payload | Why | Regenerate |
|---|---|---|
| Synthesized audio + beds (`breeze_1217`, `paired_1217`, `role_pairs_1217`) | Derived from ESD, FSD50K, L2-ARCTIC, SpeechFC — licence-encumbered, large | `experiments/q4_o4_agent/paired_1217/breeze_sources.py` → `breeze_run.py` → `breeze_mix.py` → `breeze_pack.py` |
| Adapter checkpoints and bundles (`*.npz`) | Binary weights; published on the runtime track | retrain with `experiments/q4_o4_agent/o4_v4_lora_sft.py` / `paired_1217/stage2_timbre_sft_grpo.py` |
| Native packages (`weights/o4_1219/`, `13 GB`) | Binary weights; runtime track, see [`RUNTIME.md`](../RUNTIME.md) | `native/o4/export_audio_encoder5.py` (full export) or `recover_1219c.py` + `pack.py` (rebuild from a fused bundle), then `verify.py` |
| Training caches (`*.pt`, `cache*.pt`, `Br2_resume_*.npz`) | Large, intermediate | rerun the trainer |
| Engine/server logs, deployment configs, launcher | Describe our private host layout | n/a — recreate for your own machine |
| Raw sweeps and free-generation probes | Regenerable, noisy | `experiments/q4_aut_legacy/eval_aut_benchmarks.py`, `free_gen_probe.py` |
