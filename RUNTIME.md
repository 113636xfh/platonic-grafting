# Runtime & Weights — The Second Publication Track

This repository answers *why the seam works*. This file describes a different artifact, published separately: **the trained weights and the thing that runs them.** It is an engineering deliverable, not a research claim, and it is packaged so that someone can run the voice input path without a PyTorch training environment.

Record index and the research track: [`results/INDEX.md`](results/INDEX.md). Measured numbers and their limits: [`STATUS.md`](STATUS.md).

Two supported usages: **(a)** standalone — `WAV` in, `SVE3` embedding file out, no Python, no engine; **(b)** attached — a resident subprocess feeding an engine that implements the layer-2 four-stream replace contract, whose accepting code we publish in [`native/o4/integration/`](native/o4/integration/SVE3_CONTRACT.md). Only the encoder, the weights and that accepting code ship.

---

## 1. What the runtime bundle contains

| Component | Form | Notes |
|---|---|---|
| Native audio encoder | C++ single file + CUDA header + CMake, plus prebuilt Linux (CUDA 12, sm_70) and Windows (AVX2/FMA/F16C, OpenMP) binaries | Source lives in this repository under [`native/o4/`](native/o4/README.md) |
| `O4` weight package | One GGUF, `552` tensors: `mel` front end, 32-layer audio tower, tower→text projection, first 4 Thinker layers, template rows, bridge + soft tokens. LoRA (`r=64`, 29 pairs) already merged | F16 recommended; Q8_0 saves disk but its worst single-row cosine is `0.910` |
| Two drivers | `worker.py` (in `native/o4/`) and `native_audio_subprocess.py` (in `native/o4/integration/`), Python standard library only | `encode(wav) → (path, n_rows)`; the child speaks line-JSON over stdin/stdout, validated output before the engine sees it |
| Adapter checkpoints | `pilot_32.npz` (the adapter the package was built from), plus the earlier `v3-sft` / `v4-lora64` bundles | For re-exporting a package at a different adapter step |
| **Host-side accepting code** | `sve3.py` reader/validator, `native_audio_subprocess.py` driver, `engine_accept_code.md` (the accepting hunks our engine runs + an eight-step port checklist), `test_accept.py` acceptance test | Published in [`native/o4/integration/`](native/o4/integration/SVE3_CONTRACT.md). **The engine itself is not published** — neither source nor binary. Its only public requirement is the `SVE3` contract: replace the `hc × n_embd` bundle at layer `inject_layer` |

**The host LLM is never bundled.** The user supplies their own `Qwen4-35B-A3B` engine build and weights.

## 2. Asset manifest (what we ship, with checksums)

From `weights/o4_1219/release/verification.json` and `SHA256SUMS`:

| Asset | Bytes | SHA-256 |
|---|---:|:--|
| `o4_native-f16.gguf` | `1,964,855,488` | `6d24a6f7156ef03e3177dab75df52f2cbb5ae62e34a51b2befda93ecf9747e1b` |
| `o4_native-q8_0.gguf` | `1,081,304,256` | `cc5957ec85191c62aec7c0dd8b3934dfcc0fec8bf95940de71ec793ca517d560` |
| `strata-audio` (Linux, CUDA 12, sm_70, 2026-12-19 speed build) | `291,040` | `8b0603e07ab1109e62e6181b8fea01820e63865330a05d9b63e8d72ceb349697` |
| `strata-audio.exe` (Windows x64, AVX2/FMA/F16C, OpenMP) | `3,380,425` | `8fa3d250ddfbd3554434da0d4f1423a886af915ac5ee8c02cbfefa42573b2388` |
| `strata_audio.cpp` / `gpu.cuh` / `CMakeLists.txt` | `51,012` / `13,515` / `1,295` | `0e1748f9…` / `aa0619f9…` / `535cc0c6…` |
| `worker.py` | `3,198` | `8394eb08993e007db132160e530b7fc1595bd0facd6161650b0bc9bc14846bc5` |
| `pilot_32.npz` (adapter the F16 package was built from) | `95,898,306` | `ace57feba4997178288ab72af87ecb5241d8b214cc19cfc113c22cfc6b788c53` |

Numerical acceptance carried with the package (`verification.json`): F16 vs PyTorch FP32 whole-clip cosine `0.9999826` (min row `0.99667`), Q8_0 `0.9991561` (min row `0.90982`), CUDA vs CPU `0.99999999985` (F16) / `0.99999999999` (Q8_0). All 7 soft tokens are elementwise identical to the checkpoint.

## 3. Running it

```bash
# one shot
./strata-audio --model o4_native-f16.gguf --backend gpu --device 3 --wav clip.wav --out clip.sve3 --json
./strata-audio --model o4_native-f16.gguf --backend cpu --threads 6 --wav clip.wav --out clip.sve3 --json

# resident process (no per-request weight reload)
./strata-audio --model o4_native-f16.gguf --backend gpu --device 3 --serve
```

Input: 16 kHz PCM16 WAV, `30 ms`–`300 s`, multichannel averaged. Output: an `SVE3` embedding file — `5` little-endian int32 magic/geometry fields (`T+7` rows, layer `2`, flags `3`, `8192` columns) followed by contiguous float32 rows. The first `5` and last `2` rows are the trained boundary soft tokens; the engine replaces its layer-2 four-stream state with these rows. Do **not** re-add boundary or soft tokens on the engine side.

Measured on a V100: `95 ms` median for a `6.62 s` clip, median `100 ms` / P95 `181 ms` across `77` recordings, process RSS `2.1 GiB`. CPU (AVX2/FMA, 8 threads): `3.85 s` for the same clip. Q8_0 still caches FP32-unrolled matrices on GPU, budget about `4 GB` VRAM plus activations; the first request after start pays weight unrolling and upload.

Rebuilding a package from a source model, or from a fused adapter bundle: [`native/o4/README.md`](native/o4/README.md) §重建和验收, then `python verify.py` must pass before anything is called a release.

## 4. Licence gate — read before uploading anything

This track ships **weights derived from `Qwen/Qwen2.5-Omni-3B`**, and that model is not Apache-2.0. It is under the **Qwen Research License Agreement**: use, reproduction, distribution and derivative works are granted **for non-commercial purposes only**, and redistribution of a derivative requires that we

1. ship a copy of that agreement alongside the derivative,
2. mark modified files with prominent notices of what we changed, and
3. keep an attribution notice in a `NOTICE` text file: `Qwen is licensed under the Qwen RESEARCH LICENSE AGREEMENT, Copyright (c) Alibaba Cloud. All Rights Reserved.`

Consequences for how this track is published:

| Item | Licence position |
|---|---|
| Encoder source (`strata_audio.cpp`, `gpu.cuh`, `worker.py`, CMake) and our bridge code | Ours, MIT — unaffected |
| `o4_native-*.gguf` packages | Contain the donor's audio tower + 4 Thinker layers with our LoRA merged and our bridge appended → derivative of Qwen Materials: **non-commercial**, must carry the agreement, the change notices and the NOTICE file |
| Adapter checkpoints (`*.npz`) | Our parameters, but the LoRA was fitted against the donor and initialised from both models → treat under the same notice set to be safe |
| The bridge checkpoints already in Releases `v0.1.0` / `v0.2.0` | Same consideration — they were fitted from donor and host features; add the same notice files and a licence note in `weights/README.md` |
| Host LLM weights (`Qwen4-35B-A3B`) | **Never bundled.** Users download their own copy under their own terms |
| Training audio derived from ESD / FSD50K / L2-ARCTIC / SpeechFC | **Never bundled.** Only scripts + manifests ship |

The research repository stays MIT. The weights track is effectively **non-commercial** as long as the donor is Qwen2.5-Omni-3B; if a permissively licensed donor is swapped in later, the package licence changes with it. This is worth stating in the release text, not burying.

## 5. Publication checklist for this track

1. Create the runtime repository (or release stream) separate from the research repository, and link both ways: research → this file, runtime → `STATUS.md` for the honest limits.
2. Upload the manifest assets as release **assets** (not into git), publish `SHA256SUMS`, and state the encoder build flags (`-DO4_CUDA=ON -DO4_AVX2=ON`, `CMAKE_CUDA_ARCHITECTURES=70`).
3. Add `LICENSE` (MIT, code) + `NOTICE` (Qwen attribution) + a copy of the Qwen Research License, and the change notice describing what we modified in the donor package.
4. Ship `verification.json` and a `verify.py` run log so a user can prove their copy matches ours.
5. Engine integration ships as **code, not as an engine**: [`native/o4/integration/`](native/o4/integration/SVE3_CONTRACT.md) carries the record contract, the reader/validator, the resident driver, the accepting hunks our engine runs, and a port checklist. Neither the engine's source nor its binary is part of this release; a user either implements the eight-step checklist in their own engine or runs the encoder standalone and feeds records to whatever they have.
6. Re-check `pilot_32.npz` provenance in the release text: which adapter step, which evaluation it was selected on, and the fact that its suite is `38` recordings — so nobody reads `98.0%` as a general capability number.
