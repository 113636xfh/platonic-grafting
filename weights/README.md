# Pretrained Bridge Checkpoints

> **Two tracks, two hosts.** Checkpoints for the *research* mechanism (the grafts below) are served from GitHub Releases of this repository. The **runtime** track — the native `WAV → SVE3` audio encoder's GGUF weight package and the voice-agent adapter checkpoint — goes to **HuggingFace**, described and manifested in [`RUNTIME.md`](../RUNTIME.md). Both tracks carry the licence set in [`legal/`](../legal/NOTICE), because every checkpoint here is derived from a Qwen Research License donor.
>
> **Licence note on weights.** Every checkpoint here was fitted against `Qwen/Qwen2.5-Omni-3B`, which is released under the **Qwen Research License Agreement** (non-commercial use, derivative distribution requires the agreement + change notices + a Qwen attribution `NOTICE`). The code in this repository is MIT; the weights are not. Ship the notice files with any weight download, and never bundle the host LLM or derived training audio.

Binary `.pt` bridge checkpoints are hosted in [GitHub Release `v0.1.0`](https://github.com/113636xfh/platonic-grafting/releases/tag/v0.1.0) rather than checked directly into the Git tree.

The runtime track's **source** is tagged as [GitHub Release `v0.3.0`](https://github.com/113636xfh/platonic-grafting/releases/tag/v0.3.0): the native encoder, the `SVE3` contract, the engine-side accepting code and patch, the reader/driver/acceptance test. That release carries **no assets** — no weights, no binaries; use the source archives GitHub generates, or clone at the tag.

## Download
```bash
# Best Qwen3.5-2B 1/6 checkpoint (48.9 MB)
curl -L -o weights/q35_2b_1_6_tokendyn_O06_Q04.pt \
  https://github.com/113636xfh/platonic-grafting/releases/download/v0.1.0/q35_2b_1_6_tokendyn_O06_Q04.pt

# Best Qwen3.8-27B 1/3 checkpoint (220.1 MB)
curl -L -o weights/q38_27b_1_3_O12_Q21_ep1.pt \
  https://github.com/113636xfh/platonic-grafting/releases/download/v0.1.0/q38_27b_1_3_O12_Q21_ep1.pt
```

## Included Best `Qwen3.5-2B` Bridge Checkpoint
- **`q35_2b_1_6_tokendyn_O06_Q04.pt`** (`49 MB`, `TokenDynOrthBridge`, `Qwen2.5-Omni-3B L06 → Qwen3.5-2B L04`, `1/6` depth, Epoch 1):
  - **Best overall `2B` checkpoint** on strictly zero-overlap evaluation:
    - `MMAU test_mini` (`520` unseen): **`65.2%`** (`339/520` vs. native 36L `Qwen2.5-Omni-3B` `63.8%`)
    - `MMSU` (`470` stratified, 47 tasks): **`51.3%`** (`241/470`)
    - `Clean ASR` (`30`): **`76.7%`** (`23/30`)
    - `Clean Emotion` (`18`): **`66.7%`** (`12/18`)
    - `MMAU ev45` balanced val: **`64.4%`** (`29/45`), learned inter-frame angle `53.13°/step`

## Included Best `Qwen3.8-27B` Bridge Checkpoint
- **`q38_27b_1_3_O12_Q21_ep1.pt`** (`220.1 MB` / `230,748,243 B`, `OrthogonalBridge` / Stiefel $V_{2048}(\mathbb{R}^{5120})$, `Qwen2.5-Omni-3B L12 → Qwen3.8-27B L21`, `1/3` depth, Epoch 1):
  - Verified checkpoint load (`bridge.py:load_bridge(..., strict=True)`, `row_orth_err = 1.21e-06`, `s = 0.5939 → 0.6035`, `||ΔQ||_F / ||Q||_F = 21.94%`, `cos = 0.976594`):
    - Held-out balanced `ev45` validation: `Eval CE = 0.2647`, `Acc = 93.46%`, `MMAU ev45 = 71.1%` (`32/45`: Music `12/15`, Sound `9/15`, Speech `11/15`)
    - Note: `Q_pre`, `Q_post`, `mx_pre`, `my_pre`, `s_pre`, `s_post`, and trainable `state` are all included in this `.pt` bundle (so raw `state` + `Q_pre` allow direct drift analysis as well as inference).

To retrain from scratch (`~32–35 min` on `1× 24 GB` L4 GPU):

```bash
python train_split_graft.py \
  --host 27b \
  --depth 1/3 \
  --train_jsonl path/to/train.jsonl \
  --eval_jsonl path/to/eval.jsonl \
  --text_jsonl path/to/pure_text_anchors.jsonl \
  --epochs 1 \
  --out weights/q38_27b_1_3_O12_Q21_ep1.pt
```

---

## Sparse MoE Host Checkpoints (`Qwen4-35B-A3B`)

The grafts onto the sparse MoE host live in [GitHub Release `v0.2.0`](https://github.com/113636xfh/platonic-grafting/releases/tag/v0.2.0) and are evaluated in [`results/q4/CORE631.md`](../results/q4/CORE631.md).

```bash
# 1/4 single bridge, donor L09 -> host L10 (335 MB)
curl -L -o weights/q4_q10_ep1.pt \
  https://github.com/113636xfh/platonic-grafting/releases/download/v0.2.0/q4_q10_ep1.pt

# 1/3 single bridge, donor L12 -> host L13 (335 MB)
curl -L -o weights/q4_q13_ep1.pt \
  https://github.com/113636xfh/platonic-grafting/releases/download/v0.2.0/q4_q13_ep1.pt

# four-boundary ladder: 4 bridges + learned mix scalars (1.34 GB)
curl -L -o weights/q4_q6_q8_q10_q13_bridges.pt \
  https://github.com/113636xfh/platonic-grafting/releases/download/v0.2.0/q4_q6_q8_q10_q13_bridges.pt
```

| file | bytes | md5 | graft | CORE-631 `Overall` |
|---|---|---|---|---|
| `q4_q10_ep1.pt` | `335,588,474` | `da446a339319b887e49b9c936f58a599` | `O09 -> Q10`, `1/4`, static | `44.5%` |
| `q4_q13_ep1.pt` | `335,588,474` | `02c1376cf0f989a9415e014ec48341eb` | `O12 -> Q13`, `1/3`, static | `43.3%` |
| `q4_q6_q8_q10_q13_bridges.pt` | `1,342,349,935` | `d4d8f17fff813cf707de091e18f4c394` | `Q6/Q8/Q10/Q13` ladder + mix scalars (`0.5060` / `0.5109` / `0.5164`) | **`46.3%`** |

These load through `q4_multi.py` / `q4_eval_core.py`, **not** `infer_graft.py`: the graft writes into the host's four-stream hyper-connection bundle, and the host itself needs NF4 weights plus its PLE table served from NVMe (one `40 GB` GPU, `~96 GB` RAM). The ladder initialiser (`q4_four_procrustes.pt`) is not published as an asset — regenerate it with `q4_procrustes.py`.

---

## Voice-Agent Adapters and Native Runtime (second track)

The `O4` audio adapters and the native encoder package are **not** research assets — they are the runnable artifact. They are published on **HuggingFace** (`TBD/platonic-grafting-o4`; the page that goes there is [`HF_MODEL_CARD.md`](../HF_MODEL_CARD.md)), while the encoder source and the engine-side accepting code stay in this repository. Manifest, checksums and licence gate: [`RUNTIME.md`](../RUNTIME.md).

| Asset | Size | Where | What it is |
|---|---:|---|---|
| `o4_native-f16.gguf` | `1.96 GB` | HuggingFace | Audio tower + 4 Thinker layers + bridge + soft tokens, LoRA merged, `552` tensors |
| `o4_native-q8_0.gguf` | `1.08 GB` | HuggingFace | Same graph quantised; worst single-row cosine `0.910`, prefer F16 |
| `pilot_32.npz` | `95.9 MB` | HuggingFace | The adapter the F16 package was built from (`step 32`) |
| `SHA256SUMS`, `verification.json` | `171 B`, `2.0 KB` | HuggingFace | Checksums and numerical acceptance data, so a user can prove their copy is the one we measured |
| `legal/QWEN-LICENSE.txt`, `legal/NOTICE`, `legal/QWEN-DERIVATIVE-CHANGES.md` | — | both | Mirrored next to the weights: the agreement, the required attribution, and the list of what we changed in the donor package |
| `strata-audio` / `strata-audio.exe` | `291 KB` / `3.38 MB` | not published | Prebuilt encoder. Build from [`native/o4/`](../native/o4/README.md) instead; we do not undertake to support binaries for every platform |
