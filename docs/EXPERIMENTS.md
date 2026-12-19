# Bridge experiments and training recipes

[Project overview](../README.md) · [Run records](../results/INDEX.md) · [Evaluation limits](../STATUS.md)

CORE-631 uses free generation. Compare bench_600 only against its own audio-blind baseline because it restricts the answer to one of four choices.

## Dense hosts (`CORE-631`)

`195` unseen `MMAU` + `188` 47-task `MMSU` + `200` `VoiceBench OBQA` + `30` `ASR` + `18` `Emotion`:

| Model (Frozen Host + Donor Slice) | `Overall` (`631`) | `MMAU` (`195`) | `MMSU` (`188`) | Spoken `OBQA` (`200`) | `ASR` (`30`) | `Emotion` (`18`) |
|---|---|---|---|---|---|---|
| Blind `Qwen3.5-2B` / `Qwen3.8-27B` | `0.0%` | `0.0%` | `0.0%` / `0.5%` | `0.0%` | `0.0%` | `0.0%` |
| **Native `Qwen2.5-Omni-3B`** (full 36L donor) | `61.5%` | `60.0%` *(520: `63.8%`)* | `59.6%` | **`62.5%`** | **`86.7%`** | `44.4%` |
| **Grafted `2B` `1/6` (`TokenDynRot`)** | `46.7%` | `57.9%` *(520: **`65.2%`**)* | `51.6%` | `25.0%` | `76.7%` | `66.7%` |
| **Grafted `27B` `1/6` (`TokenDynRot`, `6` donor L)** | `52.8%` | `62.6%` | `59.0%` | `31.0%` | `80.0%` | `77.8%` |
| **Grafted `27B` `1/5` (Stiefel, `7` donor L)** | `51.0%` | `63.6%` | **`60.1%`** | `24.0%` | `70.0%` | **`88.9%`** |
| **Grafted `27B` `1/4` (Stiefel, `9` donor L)** | `53.4%` | `61.5%` | `51.6%` | `39.5%` | `83.3%` | **`88.9%`** |
| **Grafted `27B` `1/3` (Stiefel, `12` donor L)** | **`58.0%`** | **`70.3%`** *(`+10.3%`)* | `58.5%` | **`41.0%`** | `80.0%` | `72.2%` |
| **Grafted `27B` `1/3` (`TokenDynRot`, `12` donor L)** | `53.1%` | `69.2%` *(Music **`75.4%`**)* | `47.3%` | `36.5%` | `76.7%` | `83.3%` |
| *Sparse MoE host — static bridges, NF4 host* | | | | | | |
| **Grafted `Qwen4-35B-A3B` `1/4` (Stiefel, `9` donor L)** | `44.5%` | `50.3%` | `50.5%` | `27.0%` | `73.3%` | `66.7%` |
| **Grafted `Qwen4-35B-A3B` `1/3` (Stiefel, `12` donor L)** | `43.3%` | `51.3%` | `49.5%` | `24.0%` | `66.7%` | `66.7%` |
| **Grafted `Qwen4-35B-A3B` four-boundary ladder (`Q6`/`Q8`/`Q10`/`Q13`)** | **`46.3%`** | `56.9%` | `51.1%` | `26.5%` | `66.7%` | `66.7%` |

Highlights, with the caveat that these are single runs on a `631`-item suite (standard error ≈ `2` points):

- **The transplant beats the monolithic donor.** Grafted `27B 1/3` reaches **`70.3%` MMAU** against `60.0%` for the full `36`-layer `Qwen2.5-Omni-3B`, on strictly zero-overlap data.
- **A sparse MoE host is a different regime, and two dense-host rules stop transferring.** Depth stops helping (`1/4` vs `1/3` differ inside one run's error), and one seam is not enough: writing four hyper-connection boundaries at once reaches `46.3%` / `56.9%` MMAU, with the gain landing where single boundaries were weakest (`MMAU Speech +13.9`).
- **Bridge families redistribute rather than lift.** At `1/3` the token-dynamic bridge matches static Stiefel on aggregate `MMAU` (`69.2%` vs `70.3%`) but trades `Music 75.4%`/`Emotion 83.3%` against `Sound 63.1%`/`MMSU 47.3%`. At `1/5` it is strictly worse — ~100k extra gate weights overfit `1,179` examples by epoch 2.

---

## Small donor + pure JEPA on the sparse-MoE host (`bench_600`, `Δ` vs in-run blind)

`TemporalGroupOrth 2L d=512` (`8.95M`, `42.2 MB`, **32× smaller** than the bridges above), `Q6` four-stream replace + `Q8/Q10/Q13` add with a trainable 4-way write gate, pure-JEPA objective at host `L36 (−4)`, donor slice `O08`:

| Configuration | Bridge | Donor LLM L | `bench_600` Overall (`Δ`) | `MMAU` (`Δ`) | `MMSU` (`Δ`) |
| :-- | :--: | :--: | :--: | :--: | :--: |
| **`O08` TGO 2L + Q6-replace + trainable gate @`0.5x`** | `42.2 MB` | `8` | **`45.5%` (`+2.8%`)** | **`59.5%` (`+5.5%`)** | `49.5%` (`+3.0%`) |
| `O04` same recipe @`0.75x` | `42.2 MB` | `4` | `45.0%` (`+1.0%`) | `60.5%` (`+5.0%`) | `47.0%` (`−1.0%`) |
| `AuT 0L` TGO 2L JEPA @`0.75x` | `42.2 MB` | **`0`** | `44.3%` (`+0.8%`) | `58.5%` (`+6.0%`) | `47.0%` (`−3.5%`) |
| `O04` zero-audio Procrustes only @`0.75x` | `42.2 MB` | `4` | `44.3%` (`+0.1%`) | `55.0%` (`−1.5%`) | `50.0%` (`+1.5%`) |

Two findings here are load-bearing: **pure JEPA strictly beats next-token SFT, replicated twice** (one gentle SFT epoch on an already well-aligned seam dropped `bench_600` from `44.2%` to `39.2%`), and **constrained multiple-choice scoring hid a real bug** that only free-run generation exposed (additive `Q6` write leaving `L0..L5` placeholder residue). Details: [docs/TECHNICAL_REPORT.md](TECHNICAL_REPORT.md) §5–§6.

---

## How the training recipe evolved

The write mechanism never changed; the objective, the donor slice and the seam size did, several times:

| Stage | Donor slice | Trainable seam | Objective / data | Why it changed |
|---|---|---:|---|---|
| Dense-host grafts | `1/6`–`1/3` of `Qwen2.5-Omni-3B` (`6`–`12` layers) | `10–270 M` orthogonal / Stiefel / Lie-gated | supervised next-token on `1,179` caption examples, after a pure-text Procrustes init | establish that one rotation transfers |
| Small-donor line | `O08` (`8` layers) | **`8.95M` / `42.2 MB`** | **pure JEPA, zero audio labels**, against the host's own hidden states | a `4×` bigger bridge overfit; JEPA beat SFT, replicated twice |
| Voice-agent line | **`O4`**: audio tower + first 4 Thinker layers | `0.51M` (18 boundary soft tokens + Rank-32 delta + depthwise Conv1d), then `30.4M` (adds `LoRA r=64` over all 29 donor linears) | balanced SFT over a `6,665`-row agent manifest (`49.5%` ZH / `43.0%` EN, ~75% real human recordings), TTS + noise + paired-speaker design | free generation and native `<tool_call>` needed boundary tokens and a bridge delta, not a bigger rotation |
| 2026-12-17 → 19 | same `O4` | same seam | paired multi-voice corpus (`504` admitted tasks), then export into one fused GGUF | speaker/noise diversity without new text tasks; and to run without PyTorch |

What stays true through all of it: **the host is never trained.**

## Run a dense bridge

From the repository root, download a [dense checkpoint](../weights/README.md) into `weights/`. The example uses the 27B host. Provide local model folders with `--donor_id` and `--host_id` if you already have the models.

```bash
python -m pip install -r requirements.txt
python infer_graft.py --ckpt weights/q38_27b_1_3_O12_Q21_ep1.pt --audio clip.wav --question "What sound is heard in this audio?"
```

## Reproduce the training runs

**Training a split-stream bridge** — prepare train/eval JSONL matching `example_data/sample_manifest.jsonl` (`{"audio_path": ..., "question": ..., "answer": ...}`), then:

```bash
python train_split_graft.py --host 27b --depth 1/3 --epochs 1 \
  --train_jsonl train.jsonl --eval_jsonl eval.jsonl --out weights/q38_27b_1_3_custom.pt
```

**Sparse-MoE host (`Qwen4-35B-A3B`)** — stage order is in [docs/TECHNICAL_REPORT.md](TECHNICAL_REPORT.md) §8.2 (donor extraction → text-only Procrustes init → pure-JEPA seam training → `CORE-631` / `bench_600` / free-generation scoring); §8.4 lists the measurement discipline needed to reproduce our numbers (in-run blind baseline, left-padded generation, logged injection scale `s`, three-way scoring). The voice-agent drivers are under [`experiments/q4_o4_agent/`](../experiments/q4_o4_agent/); they address their data through the repo-relative layout in [`experiments/PATHS.md`](../experiments/PATHS.md).
