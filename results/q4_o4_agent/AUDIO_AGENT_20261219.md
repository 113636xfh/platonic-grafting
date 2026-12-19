# Run Record — Breeze Paired Voice Suite, Native `O4` Encoder, Speed, No-Tool Misfire (2026-12-17 → 2026-12-19)

Published run record for the audio-agent line. English, machine-independent: no local absolute paths, no host names, no ports. Raw payloads (synthesized audio, engine logs, training caches, weight directories) are kept out of git — see §6.

Frozen host throughout: `Qwen4-35B-A3B` (`512` experts, `~3B` active, four-stream hyper-connections), **0 host parameters modified**. Donor: `Qwen2.5-Omni-3B` `O4` = audio tower + first 4 Thinker layers, `Q8_0`. **No tool call proposed by the model was ever executed in any measurement below** — calls were parsed and scored only.

| Stage | What changed | Adapter artifact |
|---|---|---|
| 2026-12-17 | Paired multi-voice corpus synthesized; no training | — |
| 2026-12-17 | 32 training steps on the paired corpus | `pilot_32.npz`, SHA-256 `ace57feba4997178288ab72af87ecb5241d8b214cc19cfc113c22cfc6b788c53` |
| 2026-12-19 | Adapter unchanged, PyTorch inference → standalone C++/CUDA encoder | same `pilot_32.npz` |
| 2026-12-19 | Encoder kernel rewrite, weights untouched | Linux binary SHA-256 `8b0603e07ab1109e62e6181b8fea01820e63865330a05d9b63e8d72ceb349697` |
| 2026-12-19 | Inference-time cue policy, weights untouched | `audio.chat_cue` config key |

---

## 1. The Breeze Paired Multi-Voice Suite (2026-12-17)

Purpose: raise speaker and noise diversity **without** adding text tasks, and make every result attributable to one adapter change.

**Construction.** `Breeze-TTS-2` (`Q8_0`) re-voiced the `role_pairs` scripts: 360 clips, `288` distinct scripts, `26.3` minutes, `16` reference speakers used (`18` clips each), references taken from the ESD `train` split, background beds sampled from FSD50K `dev` `train`-labelled recordings (`118` noise sources), mixed at `10/14/18/22 dB` by overall RMS, peak-normalised after mixing and re-measured from the written WAV. Each clip carries four tasks (command execution, note-only, digit extraction, table lookup by a text mapping file); paired groups share voice, noise source, offset and SNR and differ only in the trailing digit.

**Automatic admission** (two passes of the same recogniser under two prompts, no reference given to it): `148` clips passed, `63` pairs (`504` tasks) accepted, `81` pairs (`648` tasks) routed to manual review. **Admission rate is a synthesis-quality gate, not a model score.**

**Limits that we will not paper over.** Voiceprint identity was never verified, so "20 timbres" is a reference count, not a proven perceptual one. The Chinese acceptance references are both labelled male; no gender/accent sweep. PCM-exact comparison does not exclude near-duplicates or prior exposure of the source voices or beds. A review-pair is not a negative example.

The evaluation suite used by [STATUS.md](../../STATUS.md) is `38` distinct recordings (`19` pairs) × 4 tasks = **152 items**.

## 2. 32-Step Adapter Training

Paired comparison on the same 152 items, same scorer, temperature 0:

| | before | after |
|---|---:|---:|
| Tasks correct | `128/152` | **`148/152`** |
| Tool routing correct | `151/152` | **`152/152`** |
| Correct arguments | `136` | **`148`** |

`21` items went fail → pass, `1` item went pass → fail (`br_s1531_extract`: target `127`, previously answered `2127`, now `217`). Exact McNemar `p ≈ 1.1e-5`. Sub-scores after training: execution `37/38`, note-only `36/38`, extraction `37/38`, lookup `38/38`, spoken self-correction `20/24`.

## 3. Native `O4` Encoder: `WAV → SVE3` in One C++/CUDA Process (2026-12-19)

No PyTorch, no `transformers`, no tokenizer, no ggml. Source and build instructions: [`native/o4/README.md`](../../native/o4/README.md).

Package (`552` tensors): `mel.filters` (`0.1 MB`), audio tower `a.*` (`480` tensors, `1.27 GB`), tower→text projection `mm.a.fc` (`5.2 MB`, LoRA merged), first 4 host-side Thinker layers (`48` tensors, `0.62 GB`), `o4.template_embd` (`78 KB`, replaces the full `151936 × 2048` vocabulary), and the trained bridge `o4.*` (`34.4 MB`: `W_base/b_base/a/b`, depthwise conv, gate, soft tokens, boundary IDs). LoRA (`r=64`, `α=64`, 29 pairs) is merged at export. Bridge and soft tokens stay FP32. F16 package `1.93 GB`, Q8_0 `1.05 GB`.

Four export defects found and closed on the way (each one silently corrupted a previous package): missing per-layer biases in the audio tower (`96` tensors in one variant), a transposed `ne`/byte-order convention, an illegal Q8_0 layout for `a.conv1d.*` (block size 32 does not divide the fastest dim; conv weights are now always F16), and carrying the whole vocabulary embedding for the sake of `19` rows. The exporter now audits tensor-name coverage against the source package (`COVERAGE MISSING`) and `check_package.py` gates quantisation-block alignment, `32`-byte tensor alignment, tensor counts and template row counts.

**Numerical acceptance** ([`native/o4/verify.py`](../../native/o4/verify.py), [`native/o4/recover_1219c.py`](../../native/o4/recover_1219c.py)):

| Comparison | Whole-clip cosine |
|---|---:|
| F16 vs PyTorch FP32 reference | `0.999983` |
| Q8_0 vs PyTorch FP32 reference | `0.999156` (worst single row `0.910` → prefer F16) |
| F16 CPU vs F16 CUDA | `>0.99999999` |

All `7` soft tokens (`5` left, `2` right) are elementwise identical to the training checkpoint. `ag_003` came out byte-identical between the standalone CUDA F16 run and the PyTorch-side embedding.

**End-to-end regression, 200 items** (Breeze `152` + legacy audio `40` + text-only `8`), same scorer and input token counts:

| Suite | After training (PyTorch) | Native F16 subprocess | Byte-identical output |
|---|---:|---:|---:|
| Breeze | `148/152` | `148/152` | `151/152` |
| Legacy open-ended audio | `10/40` | `7/40` | `19/40` |
| Text-only | `5/8` | `5/8` | `7/8` |

Tool routing on the legacy set moved `21/32 → 23/32` while strict-argument passes moved `8/32 → 5/32`; three previously-passing items changed (directory `/mnt/hdd2 → /mnt/nvme2`-class argument drift, one search split into two with a changed target, `restart → status`). Legacy refusal stayed `0/4` in **both** versions. We do **not** claim full equivalence between the two runtimes; single runs, no repeated sampling.

## 4. Encoder Speed (2026-12-19)

Same weights, same host engine, only the encoder process replaced.

| Measurement | Before | After | Factor |
|---|---:|---:|---:|
| `6.62 s` clip, V100 F16 | `3785 ms` | **`95 ms`** | `39.8×` |
| `7.70 s` clip, V100 F16 | `4633 ms` | **`108 ms`** | `42.9×` |
| `6.62 s` clip, CPU 8 threads | `12360 ms` | **`3850 ms`** | `3.2×` |
| Full 35B voice request, median of 6 | `4794 ms` | **`643 ms`** | `7.45×` |

Across all `77` real recordings: median `100 ms`, P95 `181 ms`. Encoder process RSS `5.8 GiB → 2.1 GiB` (CUDA still caches unrolled FP32 matrices).

How: conv, attention, norms, projections, pooling and the bridge all stay on device; workspaces grow on demand and are reused; log-mel only transforms frames that actually touch signal (of `30000` frames under `300 s` padding, only `772` differ from the clamped floor — a `39×` front-end win); CPU path uses `6×16` blocked matmul with AVX2/FMA/F16C and parallel attention. No requantisation, no layer removal, no audio-sequence shortening. A periodic Hann window (not symmetric) turned out to be load-bearing: the wrong window shifts every sample of the 400-point window and perturbs mel by `~1e-2`.

Same 200 items re-run after the rewrite: Breeze `148 → 149/152`, legacy audio `7 → 11/40`, text `5/8` (output identical for `8/8` text rows). Recorded, **not** claimed as a capability gain — scoring order and scheduling affect generation, and there is no repeated sampling. New-vs-old audio rows: whole-clip cosine ≥ `0.9999999958`, worst single row ≥ `0.99999876`.

## 5. "No Tool Declared" Misfire, and Two Reinforcement Experiments (2026-12-19)

Observed failure: for a plain spoken question with no tools declared, the model produced a `web_search` call and left the answer bubble empty.

Two **separate** experiments, different instances, so only within-experiment before/after pairs are comparable:

| Experiment | Held-out misfire |
|---|---:|
| Soft-token gain search (`4` steps × `3` Gaussian exploration pairs, `128` generations, independent sampler) | `5/16` before, `5/16` after → **rejected, weights not adopted** |
| Contextual-cue bandit (`4` actions, `4` steps, `48` generations, reward penalising empty content / tool tags / invented actions / verbosity) | `4/16` default → **`0/16`** with the selected cue |

What is deployed: only when the current user turn is pure audio, carries no non-empty text, no image and no available tools, append the cue *"请用自然语言直接回答上面的语音问题。"* History turns are untouched. Deleting the `audio.chat_cue` key and restarting reverts it. Tool-bearing requests are byte-for-byte unchanged in input length, and a declared `web_search` still produces a valid call (`5/5` regression). `16/16` single-turn and `3/3` streamed multi-turn bare-audio requests came back with non-empty answers and no tool tags.

Caveats, deliberately kept: the "held-out" items had already been observed failing, so this is not a blind test; the audio is synthesized (the original recording of the reported failure was not replayed); keyword matching is not fact-checking; the 200-item suite was not re-run. **This is behavioural guidance in front of the seam, not a fix inside it.**

---

## 6. Provenance and What Stays Out of Git

Scripts for this line: [`experiments/q4_o4_agent/paired_1217/`](../../experiments/) (synthesis, mixing, admission, evaluation), [`native/o4/`](../../native/o4/) (export, pack, verify, worker). The scripts contain hard-coded paths for **our** data layout; edit them to your own layout.

Kept local, not published: the synthesized audio and its beds (derived from ESD, FSD50K, L2-ARCTIC and SpeechFC corpora — licence-encumbered), engine and server logs, training caches and checkpoints (`pilot_32.npz` and bundles), the `8.7 GB` native weight directory, and per-run raw JSONL. Published here: this record, the numbers, the hashes, the scripts and the scoring code. Re-generating the audio requires the source corpora; re-running the evaluation requires a running host engine.
