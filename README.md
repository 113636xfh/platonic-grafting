# Platonic Grafting: Plugging Capabilities Between Frozen LLMs

> **Can we transplant a working capability from one frozen neural network into another with minimal training—instead of retraining monolithic models from scratch for every new skill?**

Using **multimodal auditory understanding** as our stress test, **Platonic Grafting** transplants the early **`1/6`–`1/3`** layers of a frozen audio Self-Attention model (**`Qwen2.5-Omni-3B`**, `d=2048`, vocab `151,936`) onto completely frozen, audio-blind **Gated DeltaNet** text LLMs (**`Qwen3.5-2B`** `d=2048` and **`Qwen3.8-27B`** `64L, d=5120`, vocab `248,320`) using **one orthogonal / Stiefel matrix** ($y = s(x-\mu_x)Q+\mu_y$, $Q^\top Q=I$) and **`1,179` training examples**.

- **0% host weight updates & 0% text forgetting** — both backbones remain completely frozen.
- **Beats the monolithic donor (`+10.3%`)** — grafted **`Qwen3.8-27B` (`1/3`, `12` donor layers)** reaches **`70.3%`** on strictly zero-overlap `MMAU` CORE (vs. **`60.0%`** native `36L` `Qwen2.5-Omni-3B`), and **`60.1%`** on 47-task `MMSU` with only `7` donor layers.

![Architecture Overview — Modular Split-Stream Grafting](assets/fig_overview.gif)

**Full Research Writeup & Visual Diagnostics** (242-pair heatmap, `pos=0` attention sink analysis, Ridge vs. Orthogonal ablation, and modular outlook):  
[**Can We Plug Capabilities Between Frozen LLMs? Grafting Hearing onto Text Models**](https://113636xfh.github.io/technical%20summary/platonic-grafting-capabilities-between-frozen-llms/)

---

## Core Design: Split-Stream Surgical Grafting

Naive cross-model stitching fails on L0 embeddings (`AuT` frames sit `85°–88°` off text vocab anchors), ill-conditioned Ridge projections (weights explode `410.1%`, `<0.4%` invertibility), and incompatible `pos=0` sinks (`4,241` in `Omni` vs. `10.8–23.3` in DeltaNet) / fractured `<think>` tags.

**Split-Stream Grafting** decouples text and donor modalities in parallel lanes ($\text{Audio}[:k] \to \text{Bridge} \parallel \text{Text}[:m] \to \text{Host}[m:]$):
1. **Mid-layer Audio Lane (`O06..O12`)**: Only audio frames traverse the frozen donor's early layers (`1/6`–`1/3`), pass through **one trainable orthogonal/Stiefel bridge** ($Q^\top Q=I$), and splice into causal RoPE positions inside the host.
2. **Untouched Native Text Lane**: System prompts, `pos=0` attention sinks, `<think>\n\n</think>\n\n`, and generated tokens flow exclusively through the frozen host's own early layers—guaranteeing **0% text degradation**.
3. **Causal Ordering (`Audio → Question`)**: Placing bridged audio tokens before the text question allows every question and option token to attend back to acoustic representations across all remaining frozen host layers.

---

## Core Results (Strictly Zero-Overlap Benchmarks)

Evaluated on our **zero-overlap `631`-item CORE suite** (`195` unseen `MMAU` + `188` 47-task `MMSU` + `200` `VoiceBench OBQA` + `30` `ASR` + `18` `Emotion`):

| Model (Frozen Host + Donor Slice) | `MMAU` (`195` Unseen) | `MMSU` (`188`, 47 Tasks) | Spoken `OBQA` (`200`) | `ASR` (`30`) | `Emotion` (`18`) |
|---|---|---|---|---|---|
| Blind `Qwen3.5-2B` / `Qwen3.8-27B` | `0.0%` | `0.0%` / `0.5%` | `0.0%` | `0.0%` | `0.0%` |
| **Native `Qwen2.5-Omni-3B`** (Full 36L Donor) | `60.0%` *(520: `63.8%`)* | `59.6%` | **`62.5%`** | **`86.7%`** | `44.4%` |
| **Grafted `2B` `1/6` (`TokenDynRot`)** | `57.9%` *(520: **`65.2%`**)* | `51.6%` *(470: `51.3%`)* | `25.0%` | `76.7%` | `66.7%` |
| **Grafted `27B` `1/6` (`TokenDynRot`, `6` Donor L)** | `62.6%` | `59.0%` *(Reason `65.2%`)* | `31.0%` | `80.0%` | `77.8%` |
| **Grafted `27B` `1/5` (Stiefel, `7` Donor L)** | `63.6%` | **`60.1%`** *(Reason `71.7%`)* | `24.0%` | `70.0%` | **`88.9%`** |
| **Grafted `27B` `1/5` (`TokenDynRot`, `7` Donor L)** | `60.0%` *(Music `63.1%`)* | `45.7%` | `32.0%` | `66.7%` | `83.3%` |
| **Grafted `27B` `1/4` (Stiefel, `9` Donor L)** | `61.5%` | `51.6%` | `39.5%` | **`83.3%`** | **`88.9%`** |
| **Grafted `27B` `1/3` (Stiefel, `12` Donor L)** | **`70.3%`** *(`+10.3%`)* | `58.5%` *(Percep **`53.1%`**)* | **`41.0%`** | `80.0%` | `72.2%` |
| **Grafted `27B` `1/3` (`TokenDynRot`, `12` Donor L)** | `69.2%` *(Music **`75.4%`**)* | `47.3%` | `36.5%` | `76.7%` | `83.3%` |

At matched depth, the token-dynamic bridge and the static Stiefel bridge are **within noise on aggregate `MMAU` at `1/3`** (`69.2%` vs. `70.3%`) but **not on its internals**: the dynamic bridge lifts the acoustic-attribute slices (`Music` `75.4%` vs. `70.8%`, `Emotion` `83.3%` vs. `72.2%`) while giving back `Sound` (`63.1%` vs. `69.2%`) and `MMSU` (`47.3%` vs. `58.5%`) — it redistributes what the seam preserves rather than lifting everything. At `1/5` the trade is not even neutral: the dynamic gate *loses* `MMAU` (`60.0%` vs. `63.6%`) and `MMSU` (`45.7%` vs. `60.1%`), the same over-parameterisation signature seen on `2B`, where ~100k extra gate weights overfit `1,179` examples by epoch 2. We therefore report per-slice numbers rather than a single aggregate when comparing bridge families, and treat `TokenDynRot` as a depth-`1/3`-only variant in this series.

---

## Repository Contents

- `bridge.py` — `OrthogonalBridge` ($SO(d)$ & Stiefel $V_{d_{in}}(\mathbb{R}^{d_{out}})$), `TokenDynOrthBridge` (rank-64 Lie gate), and closed-form SVD Procrustes initializer.
- `graft_models.py` — Minimal Split-Stream forward utilities (`extract_donor_audio`, RoPE-gapped `run_host_prefix`, and `run_host_posterior`).
- `train_split_graft.py` — End-to-end trainer (Procrustes pure-text fit → donor feature cache → frozen host SFT on the bridge alone).
- `infer_graft.py` — Single-clip greedy inference demo.
- [`weights/`](weights/README.md) — Instructions & links for downloading our pretrained `2B` (`48.9 MB`) and `27B` (`220.1 MB`) bridge checkpoints from [Release `v0.1.0`](https://github.com/113636xfh/platonic-grafting/releases/tag/v0.1.0).

---

## Quickstart

### 1. Install
```bash
pip install -r requirements.txt
```

### 2. Download Pretrained Checkpoints & Run Inference (`Qwen3.5-2B` or `Qwen3.8-27B`)
Download either pretrained checkpoint from [GitHub Release `v0.1.0`](https://github.com/113636xfh/platonic-grafting/releases/tag/v0.1.0) into `weights/`:
```bash
# 2B (6 donor layers, TokenDynRot, 48.9 MB)
curl -L -o weights/q35_2b_1_6_tokendyn_O06_Q04.pt \
  https://github.com/113636xfh/platonic-grafting/releases/download/v0.1.0/q35_2b_1_6_tokendyn_O06_Q04.pt

python infer_graft.py \
  --ckpt weights/q35_2b_1_6_tokendyn_O06_Q04.pt \
  --audio path/to/clip.wav \
  --question "What sound is heard in this audio?"

# 27B (12 donor layers, Stiefel 2048->5120, loads 4-bit NF4 on 1x 24 GB GPU, 220.1 MB)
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

## Acknowledgements & License

Inspired by **The Platonic Representation Hypothesis** (Huh et al., 2024), **Plato's Key** (Cheng et al., Stanford Hazy Research, 2026), and Jackie (`@latakian_`, Dec 2026). Full experimental analysis and discussion: [113636xfh.github.io](https://113636xfh.github.io/technical%20summary/platonic-grafting-capabilities-between-frozen-llms/).

Released under the [MIT License](LICENSE).
