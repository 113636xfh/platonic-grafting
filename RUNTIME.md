# O4 audio runtime and weights

The [O4 pre-preview](https://huggingface.co/lilillk233/qwen4-35b-a3b-audio-encoder-prepreview) includes two GGUF packages with the adapter merged. The [v0.3.0 source release](https://github.com/113636xfh/platonic-grafting/releases/tag/v0.3.0) contains the encoder and integration code. See [F16 benchmark results](results/q4_o4_agent/RELEASE_EVAL.md) and the [model card](HF_MODEL_CARD.md).

Record index and the research track: [`results/INDEX.md`](results/INDEX.md). Measured numbers and their limits: [`STATUS.md`](STATUS.md).

Two supported usages: **(a)** standalone — `WAV` in, `SVE3` embedding file out, no Python, no engine; **(b)** attached — a resident subprocess feeding an engine that implements the layer-2 four-stream replace contract, whose accepting code we publish in [`native/o4/integration/`](native/o4/integration/SVE3_CONTRACT.md). The complete host engine is excluded.

---

## 1. What the runtime bundle contains

| Component | Form | Notes |
|---|---|---|
| Native audio encoder | C++ single file + CUDA header + CMake, with local reference builds for Linux (CUDA 12, sm_70) and Windows (AVX2/FMA/F16C, OpenMP) binaries | Source lives in this repository under [`native/o4/`](native/o4/README.md) |
| `O4` weight package | One GGUF, `552` tensors: `mel` front end, 32-layer audio tower, tower→text projection, first 4 Thinker layers, template rows, bridge + soft tokens. LoRA (`r=64`, 29 pairs) already merged | F16 recommended; Q8_0 saves disk but its worst single-row cosine is `0.910` |
| Two drivers | `worker.py` (in `native/o4/`) and `native_audio_subprocess.py` (in `native/o4/integration/`), Python standard library only | `encode(wav) → (path, n_rows)`; the child speaks line-JSON over stdin/stdout, validated output before the engine sees it |
| **Host-side accepting code** | `sve3.py` reader/validator, `native_audio_subprocess.py` driver, `engine_accept_code.md` (the accepting hunks our engine runs + an eight-step port checklist), `sve3_accept.patch` (applies cleanly to a stock upstream engine tree), `test_accept.py` acceptance test | Published in [`native/o4/integration/`](native/o4/integration/SVE3_CONTRACT.md). **The engine we run is not published** — neither source nor binary. Its only public requirement is the `SVE3` contract: replace the `hc × n_embd` bundle at layer `inject_layer` |

**The host LLM is never bundled.** The user supplies their own `Qwen4-35B-A3B` engine build and weights.

**One folder per upload.** Everything that belongs to a single publication — the page body, the
file manifest, and a fresh copy of the files as they stand on the server — sits under
`weights/o4_1219/upload_20261219/`, so the uploaded set and the date are unambiguous.

**Where each piece lives:** source, build, drivers and the accepting code are on **GitHub** (this
repository); the weight packages go to **HuggingFace**, with the license files mirrored next to
them at <https://huggingface.co/lilillk233/qwen4-35b-a3b-audio-encoder-prepreview>. The page body is archived byte for byte at [`weights/o4_1219/upload_20261219/README.md`](weights/o4_1219/upload_20261219/README.md).

## 2. Reference files and checksums

From `weights/o4_1219/release/verification.json` and `SHA256SUMS`. **The weight packages live on
HuggingFace**; GitHub keeps source, build files and accepting code only.

| Asset | Bytes | SHA-256 |
|---|---:|:--|
| `o4_native-f16.gguf` | `1,964,855,488` | `6d24a6f7156ef03e3177dab75df52f2cbb5ae62e34a51b2befda93ecf9747e1b` |
| `o4_native-q8_0.gguf` | `1,081,304,256` | `cc5957ec85191c62aec7c0dd8b3934dfcc0fec8bf95940de71ec793ca517d560` |
| `strata-audio` (Linux, CUDA 12, sm_70, 2026-12-19 speed build) | `291,040` | `8b0603e07ab1109e62e6181b8fea01820e63865330a05d9b63e8d72ceb349697` |
| `strata-audio.exe` (Windows x64, AVX2/FMA/F16C, OpenMP) | `3,380,425` | `8fa3d250ddfbd3554434da0d4f1423a886af915ac5ee8c02cbfefa42573b2388` |
| `strata_audio.cpp` / `gpu.cuh` / `CMakeLists.txt` | `51,012` / `13,515` / `1,295` | `0e1748f9…` / `aa0619f9…` / `535cc0c6…` |
| `worker.py` | `3,198` | `8394eb08993e007db132160e530b7fc1595bd0facd6161650b0bc9bc14846bc5` |
| `SHA256SUMS` (the two GGUF packages) | `171` | — |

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

Acceptance, run on 2026-12-19 on the machine that built the packages, against the release directory whose files match §2 byte for byte (`o4_native-f16.gguf` `1,964,855,488`, `strata-audio` `291,040`) with two real recordings from the Agent suite: **`10/10` checks pass in `37 s`** — `7` format-level, then geometry against live encodes, boundary rows identical across two different clips while the rows between them are not, one clip encoded twice bit-identical, and CPU vs CUDA agreeing to `>= 0.9999999`. One encoder process per backend, reused across checks; the CUDA leg needs a GPU with ~`4 GB` free, and a CPU-only machine with under ~`4 GB` free RAM cannot hold the F16 package at all.

A package is produced by exporting the trained weights into one GGUF: [`native/o4/README.md`](native/o4/README.md) §重建和验收; `python verify.py` must pass before anything is called a release.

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
| Our trained parameters | Fitted against the donor and initialised from both models, so they would fall under the same notice set. They are published only inside the GGUF packages above |
| The bridge checkpoints already in Releases `v0.1.0` / `v0.2.0` | Same consideration — they were fitted from donor and host features. Either move them to the HuggingFace repo next to the licence files, or keep them on GitHub Releases with the three `legal/` files linked from the release text |
| Host LLM weights (`Qwen4-35B-A3B`) | **Never bundled.** Users download their own copy under their own terms |
| Training audio derived from ESD / FSD50K / L2-ARCTIC / SpeechFC | **Never bundled.** Only scripts + manifests ship |

The research repository stays MIT. The weights track is effectively **non-commercial** as long as the donor is Qwen2.5-Omni-3B; if a permissively licensed donor is swapped in later, the package licence changes with it. This is stated in the HuggingFace card itself, not only here — see `HF_MODEL_CARD.md` § "License and attribution".

## 5. Integration and validation

The [integration directory](native/o4/integration/SVE3_CONTRACT.md) includes the reader, validator, resident driver and reference patch. The patch passed `git apply --check` against upstream commit `209be8e612f9`. It still needs compilation and serving integration. The host engine is excluded.

To check a download, compare the package hash with the manifest above. Build the encoder from v0.3.0, encode your own WAV, and validate the resulting file with [sve3.validate](native/o4/integration/sve3.py). The repository’s [acceptance test](native/o4/integration/test_accept.py) also checks row layout and reproducibility when supplied a runtime directory and two WAV files.
