# Platonic Grafting

**Minimal, runnable implementation of Split-Stream Cross-Architecture Capability Grafting** — transplanting auditory understanding from **`Qwen2.5-Omni-3B`** (Self-Attention) onto completely frozen, audio-blind **`Qwen3.5-2B`** and **`Qwen3.8-27B`** (hybrid Gated DeltaNet + Full Attention) via a single orthogonal/Stiefel geometric bridge (`0` host weights modified, `0%` text forgetting).

> **Full Research Writeup & Visual Explanations**: [Can We Plug Capabilities Between Frozen LLMs? Grafting Hearing onto Text Models](https://113636xfh.github.io/technical%20summary/platonic-grafting-capabilities-between-frozen-llms/)

![Architecture Overview](assets/fig_overview.gif)

---

## Core Results (Zero-Overlap Unseen Benchmarks)

| Model (Frozen Host + Donor Slice) | `MMAU` (`195` CORE) | `MMSU` (`188`, 47 Tasks) | Spoken `OBQA` (`200`) | `ASR` (`30`) | `Emotion` (`18`) |
|---|---|---|---|---|---|
| Blind `Qwen3.5-2B` / `Qwen3.8-27B` | `0.0%` | `0.0%` / `0.5%` | `0.0%` | `0.0%` | `0.0%` |
| **Native `Qwen2.5-Omni-3B`** (Full 36L Donor) | `60.0%` *(520: `63.8%`)* | `59.6%` | **`62.5%`** | **`86.7%`** | `44.4%` |
| **Grafted `2B` `1/6` (`TokenDynRot`, included)** | `57.9%` *(520: **`65.2%`**)* | `51.6%` *(470: `51.3%`)* | `25.0%` | `76.7%` | `66.7%` |
| **Grafted `27B` `1/5` (Stiefel, `7` Donor L)** | `63.6%` | **`60.1%`** *(Reason `71.7%`)* | `24.0%` | `70.0%` | **`88.9%`** |
| **Grafted `27B` `1/3` (Stiefel, `12` Donor L)** | **`70.3%`** *(`+10.3%`)* | `58.5%` *(Percep `53.1%`)* | **`41.0%`** | `80.0%` | `72.2%` |

---

## Files

- `bridge.py` — `OrthogonalBridge` ($SO(d)$ & Stiefel $V_{d_{in}}(\mathbb{R}^{d_{out}})$), `TokenDynOrthBridge` (rank-64 Lie gate), and closed-form SVD Procrustes initializer.
- `graft_models.py` — Minimal Split-Stream forward utilities (`extract_donor_audio`, RoPE-gapped `run_host_prefix`, and `run_host_posterior`).
- `train_split_graft.py` — End-to-end trainer (Procrustes pure-text fit → donor feature cache → frozen host SFT on the bridge alone).
- `infer_graft.py` — Single-clip greedy inference demo.
- `weights/q35_2b_1_6_tokendyn_O06_Q04.pt` — Best `Qwen3.5-2B` checkpoint (`49 MB`, `65.2%` unseen `MMAU`, hosted in [Release `v0.1.0`](https://github.com/113636xfh/platonic-grafting/releases/tag/v0.1.0)).
- `weights/q38_27b_1_3_O12_Q21_ep1.pt` — Best `Qwen3.8-27B` Stiefel `1/3` checkpoint (`220.1 MB`, `71.1%` `MMAU ev45` / `70.3%` unseen `MMAU` CORE setup, hosted in [Release `v0.1.0`](https://github.com/113636xfh/platonic-grafting/releases/tag/v0.1.0)).

---

## Quickstart

### 1. Install
```bash
pip install -r requirements.txt
```

### 2. Download Pretrained Checkpoints & Run Inference (`Qwen3.5-2B` or `Qwen3.8-27B`)
Download either pretrained checkpoint from [Release `v0.1.0`](https://github.com/113636xfh/platonic-grafting/releases/tag/v0.1.0) into `weights/`:
```bash
# 2B (6 donor layers, TokenDynRot)
curl -L -o weights/q35_2b_1_6_tokendyn_O06_Q04.pt \
  https://github.com/113636xfh/platonic-grafting/releases/download/v0.1.0/q35_2b_1_6_tokendyn_O06_Q04.pt

python infer_graft.py \
  --ckpt weights/q35_2b_1_6_tokendyn_O06_Q04.pt \
  --audio path/to/clip.wav \
  --question "What sound is heard in this audio?"

# 27B (12 donor layers, Stiefel 2048->5120, loads 4-bit NF4 on 1x 24 GB GPU)
curl -L -o weights/q38_27b_1_3_O12_Q21_ep1.pt \
  https://github.com/113636xfh/platonic-grafting/releases/download/v0.1.0/q38_27b_1_3_O12_Q21_ep1.pt

python infer_graft.py \
  --ckpt weights/q38_27b_1_3_O12_Q21_ep1.pt \
  --audio path/to/clip.wav \
  --question "What sound is heard in this audio?"
```
*(Loads `Qwen/Qwen2.5-Omni-3B` and `Qwen/Qwen3.5-2B` or `Qwen/Qwen3.8-27B` from HuggingFace by default; pass `--donor_id` / `--host_id` for local model folders.)*

### 3. Train a Split-Stream Bridge (`2B` or `27B`)
Prepare train/eval JSONL files matching `example_data/sample_manifest.jsonl`:
```jsonl
{"audio_path": "/path/to/audio.wav", "question": "...", "answer": "..."}
```
Run **`Qwen3.5-2B` (`1/6`, `TokenDynRot`)**:
```bash
python train_split_graft.py \
  --host 2b --depth 1/6 --dynrot --epochs 1 \
  --train_jsonl train.jsonl --eval_jsonl eval.jsonl \
  --out weights/q35_2b_custom.pt
```
Run **`Qwen3.8-27B` (`1/3` Stiefel, 4-bit NF4 on 1× 24 GB GPU)**:
```bash
python train_split_graft.py \
  --host 27b --depth 1/3 --epochs 1 \
  --train_jsonl train.jsonl --eval_jsonl eval.jsonl \
  --out weights/q38_27b_1_3_custom.pt
```

---

## Weights & License

- Detailed motivation, diagnostics, and full benchmark analysis are on the blog: [113636xfh.github.io](https://113636xfh.github.io/technical%20summary/platonic-grafting-capabilities-between-frozen-llms/).
- Binary bridge checkpoints (`49 MB` for `2B`, `220.1 MB` for `27B`) are hosted cleanly in [GitHub Releases `v0.1.0`](https://github.com/113636xfh/platonic-grafting/releases/tag/v0.1.0) rather than raw git history (see [`weights/README.md`](weights/README.md)).
- Released under the [MIT License](LICENSE).
