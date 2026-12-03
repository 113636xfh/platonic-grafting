# Pretrained Bridge Checkpoints

Binary `.pt` bridge checkpoints are hosted in [GitHub Release `v0.1.0`](https://github.com/113636xfh/platonic-grafting/releases/tag/v0.1.0) rather than checked directly into the Git tree.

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
