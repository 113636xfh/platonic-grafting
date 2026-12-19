# O4 audio runtime and weights

**Release status** · [v0.3.0](https://github.com/113636xfh/platonic-grafting/releases/tag/v0.3.0) contains source only. The GGUF packages and the adapter are staged for Hugging Face, to be published as <https://huggingface.co/lilillk233/qwen4-35b-a3b-audio-encoder-prepreview>. The manifest below describes the local reference build, which is byte-for-byte what was uploaded. The [model card](HF_MODEL_CARD.md) is the source of the Hugging Face page.

Record index and the research track: [`results/INDEX.md`](results/INDEX.md). Measured numbers and their limits: [`STATUS.md`](STATUS.md).

Two supported usages: **(a)** standalone — `WAV` in, `SVE3` embedding file out, no Python, no engine; **(b)** attached — a resident subprocess feeding an engine that implements the layer-2 four-stream replace contract, whose accepting code we publish in [`native/o4/integration/`](native/o4/integration/SVE3_CONTRACT.md). The complete host engine is excluded.

---

## 1. What the runtime bundle contains

| Component | Form | Notes |
|---|---|---|
| Native audio encoder | C++ single file + CUDA header + CMake, with local reference builds for Linux (CUDA 12, sm_70) and Windows (AVX2/FMA/F16C, OpenMP) binaries | Source lives in this repository under [`native/o4/`](native/o4/README.md) |
| `O4` weight package | One GGUF, `552` tensors: `mel` front end, 32-layer audio tower, tower→text projection, first 4 Thinker layers, template rows, bridge + soft tokens. LoRA (`r=64`, 29 pairs) already merged | F16 recommended; Q8_0 saves disk but its worst single-row cosine is `0.910` |
| Two drivers | `worker.py` (in `native/o4/`) and `native_audio_subprocess.py` (in `native/o4/integration/`), Python standard library only | `encode(wav) → (path, n_rows)`; the child speaks line-JSON over stdin/stdout, validated output before the engine sees it |
| Adapter checkpoints | `pilot_32.npz` (the adapter the package was built from), plus the earlier `v3-sft` / `v4-lora64` bundles | For re-exporting a package at a different adapter step |
| **Host-side accepting code** | `sve3.py` reader/validator, `native_audio_subprocess.py` driver, `engine_accept_code.md` (the accepting hunks our engine runs + an eight-step port checklist), `sve3_accept.patch` (applies cleanly to a stock upstream engine tree), `test_accept.py` acceptance test | Published in [`native/o4/integration/`](native/o4/integration/SVE3_CONTRACT.md). **The engine we run is not published** — neither source nor binary. Its only public requirement is the `SVE3` contract: replace the `hc × n_embd` bundle at layer `inject_layer` |

**The host LLM is never bundled.** The user supplies their own `Qwen4-35B-A3B` engine build and weights.

**Where each piece lives:** source, build, drivers and the accepting code are on **GitHub** (this
repository); the weight packages go to **HuggingFace**, with the license files mirrored next to
them at <https://huggingface.co/lilillk233/qwen4-35b-a3b-audio-encoder-prepreview>. [`HF_MODEL_CARD.md`](HF_MODEL_CARD.md) is the source of that page.

## 2. Reference files and checksums

From `weights/o4_1219/release/verification.json` and `SHA256SUMS`. **Upload destination for the
two GGUF packages, `pilot_32.npz` and the two small data files is HuggingFace** (card:
[`HF_MODEL_CARD.md`](HF_MODEL_CARD.md)); GitHub keeps source and accepting code only.

| Asset | Bytes | SHA-256 |
|---|---:|:--|
| `o4_native-f16.gguf` | `1,964,855,488` | `6d24a6f7156ef03e3177dab75df52f2cbb5ae62e34a51b2befda93ecf9747e1b` |
| `o4_native-q8_0.gguf` | `1,081,304,256` | `cc5957ec85191c62aec7c0dd8b3934dfcc0fec8bf95940de71ec793ca517d560` |
| `strata-audio` (Linux, CUDA 12, sm_70, 2026-12-19 speed build) | `291,040` | `8b0603e07ab1109e62e6181b8fea01820e63865330a05d9b63e8d72ceb349697` |
| `strata-audio.exe` (Windows x64, AVX2/FMA/F16C, OpenMP) | `3,380,425` | `8fa3d250ddfbd3554434da0d4f1423a886af915ac5ee8c02cbfefa42573b2388` |
| `strata_audio.cpp` / `gpu.cuh` / `CMakeLists.txt` | `51,012` / `13,515` / `1,295` | `0e1748f9…` / `aa0619f9…` / `535cc0c6…` |
| `worker.py` | `3,198` | `8394eb08993e007db132160e530b7fc1595bd0facd6161650b0bc9bc14846bc5` |
| `pilot_32.npz` (adapter the F16 package was built from) | `95,898,306` | `ace57feba4997178288ab72af87ecb5241d8b214cc19cfc113c22cfc6b788c53` |
| `SHA256SUMS` (the two GGUF packages) | `171` | — |
| `SHA256SUMS.npz` (the adapter) | `79` | — |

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
| The bridge checkpoints already in Releases `v0.1.0` / `v0.2.0` | Same consideration — they were fitted from donor and host features. Either move them to the HuggingFace repo next to the licence files, or keep them on GitHub Releases with the three `legal/` files linked from the release text |
| Host LLM weights (`Qwen4-35B-A3B`) | **Never bundled.** Users download their own copy under their own terms |
| Training audio derived from ESD / FSD50K / L2-ARCTIC / SpeechFC | **Never bundled.** Only scripts + manifests ship |

The research repository stays MIT. The weights track is effectively **non-commercial** as long as the donor is Qwen2.5-Omni-3B; if a permissively licensed donor is swapped in later, the package licence changes with it. This is stated in the HuggingFace card itself, not only here — see `HF_MODEL_CARD.md` § "License and attribution".

## 5. Publication checklist for this track

1. Create the Hugging Face model repository and enable large-file storage. — **done**:
   <https://huggingface.co/lilillk233/qwen4-35b-a3b-audio-encoder-prepreview>.
2. Upload the weights: `o4_native-f16.gguf`, `o4_native-q8_0.gguf`, `pilot_32.npz`, `SHA256SUMS`,
   `SHA256SUMS.npz`, `verification.json`. Nothing runnable goes there — no source, no binaries.
3. Use [`HF_MODEL_CARD.md`](HF_MODEL_CARD.md) as the repo `README.md`: it already carries the Qwen
   Research License front matter, the checksums, the measured results with their `n`, and the
   limitations. Confirm the base model is
   `Qwen/Qwen2.5-Omni-3B`.
4. Mirror the licence set into that repo so the weights page is self-contained:
   [`legal/QWEN-LICENSE.txt`](legal/QWEN-LICENSE.txt) (verbatim agreement),
   [`legal/NOTICE`](legal/NOTICE) (the attribution §3 c demands),
   [`legal/QWEN-DERIVATIVE-CHANGES.md`](legal/QWEN-DERIVATIVE-CHANGES.md) (what we changed in the
   donor weights, §3 b). The repository's own `LICENSE` stays MIT and covers code only.
5. After verification, add the public model URL to the README, this manifest, the weights guide and the v0.3.0 release notes.
6. Engine integration ships as **code, not as an engine**:
   [`native/o4/integration/`](native/o4/integration/SVE3_CONTRACT.md) carries the contract, the
   reader/validator, the resident driver, the accepting hunks we run, the port checklist, and
   `sve3_accept.patch` — `112` lines **written against upstream `main` `209be8e612f9` as a
   standalone addition** (not lifted from our fork, so it exposes no other engine feature),
   `git apply --check`-clean on two fresh worktrees of that commit, with every symbol it calls
   present in that tree. It has **not** been compile-tested there, and it excludes the serving-layer
   plumbing. Neither the engine's source nor its binary is part of this release.
7. Re-check `pilot_32.npz` provenance in the card text: which adapter step, which evaluation it was
   selected on, and that its suite is `38` recordings — so nobody reads `98.0%` as a general
   capability number.
8. After upload, download the published files on a machine that never built them and pass
   `native/o4/verify.py` and `native/o4/integration/test_accept.py`. Until that passes, the
   packages are not certified as usable by third parties.
