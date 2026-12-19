# `SVE3` — the record a host engine must accept

The runtime bundle produces one artifact: an `SVE3` embedding record. Everything on the engine side is a **reader + one replacement write**. This directory contains the format contract, a reference reader/validator, the resident-process driver, the acceptance test, and the engine-side accepting code we actually run.

```
WAV ──[strata-audio: audio tower + 4 Thinker layers + bridge + soft tokens]──► .sve3 ──[host engine]──► tokens
                                     (this repository)                            (this directory)
```

## 1. Record layout

```
offset 0    5 × int32 little-endian header
              [0] 0x33455653          'SVE3'
              [1] n_rows              audio_tokens + 7
              [2] inject_layer        1..7 (we use 2)
              [3] flags               bit0 = 1-D RoPE positions (must be set)
                                     bit1 = zero the layer-0 embedding row for these positions
              [4] width               hc × n_embd  (8192 on the Qwen4-35B-A3B host: hc=4, n_embd=2048)
offset 20   n_rows × width float32 rows, C order, contiguous
```

`n_rows` is not an arbitrary count: the first `5` and the last `2` rows are the **trained boundary soft tokens** carried inside the weight package. A file therefore describes `n_rows − 7` audio frames. The prompt must contain exactly `n_rows` audio placeholder tokens at one contiguous place, and the prompt must not end inside the segment.

## 2. What the engine must do with it

| Step | Requirement |
|---|---|
| Read | Parse the header, reject unknown magic, reject `width != hc × n_embd`, reject `inject_layer ∉ 1..7`, reject a cleared bit0, reject non-finite rows |
| Place | Put `n_rows` placeholder tokens contiguously; give them 1-D linear RoPE positions `p … p+n_rows−1` |
| Layer 0 | If flags bit1 is set, those positions must contribute a **zero** embedding row (the segment carries no token meaning) |
| Layer `inject_layer` | For each of those positions, **replace** the entire `hc × n_embd` residual bundle with the corresponding record row. Not an addition, not a per-stream partial write |
| Everything else | Untouched. Text, system prompt, position-0 attention sink, thinking tags and generation all stay on the host's own path |

The write is a replacement of a whole four-stream bundle at one layer, which is what makes the seam host-agnostic: no host weight changes, no vocab or tokenizer coupling, no chat-template coupling.

## 3. Files here

| File | What it is |
|---|---|
| [`sve3.py`](sve3.py) | Self-contained reader, validator and writer for the record (numpy only). Use it to check any producer's output, ours included |
| [`native_audio_subprocess.py`](native_audio_subprocess.py) | Resident `strata-audio --serve` driver: `encode(wav_path) → n_rows`, one process per instance, restart on transport error |
| [`engine_accept_code.md`](engine_accept_code.md) | The engine-side accepting code we run: the reader branch, the placement/replacement wiring, and a checklist for implementing the same thing in another engine |
| [`sve3_accept.patch`](sve3_accept.patch) | The same thing as an applicable patch: `112` added lines across the three files, **written against upstream `main` `209be8e612f9` rather than lifted from our engine fork**, so it carries none of the unrelated features our fork contains. Verified with `git apply --check` on two separate fresh worktrees of that commit, and every engine symbol it calls (`m.up_ring`, `core::PinnedRing::direct`, `m.R`, `m.cs`, `normed`, `fnv1a`, `req_img_keys`, `stages`, `st->sp`, `g.hc`) exists in that tree; brace and paren balance of each patched file matches the pristine file. **Not compile-tested** (no CUDA toolchain where it was written), and it excludes the serving-layer plumbing that maps `input_audio` onto placeholder slots. §2 stays the requirement; the patch is the shortcut |
| [`test_accept.py`](test_accept.py) | Acceptance test: spawn the encoder, encode two clips, validate the records, check soft-token row count, determinism and cross-backend equality |

## 4. Engine configuration we use (interface level)

The engine keys below are what the driver expects; the names may differ in another engine, the semantics must not:

| Key | Meaning |
|---|---|
| `audio.exe` | Path to the `strata-audio` binary |
| `audio.encoder` | Path to the `o4_native-*.gguf` package (no `audio.adapter` — LoRA is already merged) |
| `audio.device` | `cpu` or a CUDA device index |
| `audio.threads` | OpenMP threads for the CPU backend |
| `audio.timeout_s` | Start-up and single-encode timeout (default `300`) |
| `audio.chat_cue` | Optional text appended only when the current user turn is pure audio, has no text, no image and no available tools (see the no-tool misfire record) |

Server-side invariants: `_mode = sve3_o4`, `no_default_prompt = true`, `audio_native_tokens = false`, exactly `n_rows` placeholder tokens in the audio slot, and the record handed to the engine's existing embedding-file entry point. Do not re-wrap audio boundaries or re-add soft tokens.

## 5. Measured acceptance (2026-12-19 build)

- Encoder process start: one `ready` handshake line; first request pays weight unrolling and upload.
- Encode of a `6.62 s` clip: `95 ms` median on a V100 (F16), `100 ms` median / `181 ms` P95 across `77` recordings, `3.85 s` on an AVX2/FMA CPU with 8 threads.
- Record parity against the PyTorch FP32 reference: whole-clip cosine `0.9999826` (F16) / `0.9991561` (Q8_0); CUDA vs CPU `0.99999999985`.
- A transport error terminates the child process; the parent must rebuild it before the next request. Output files are validated (`magic`, `n_rows`, byte size `20 + n_rows × width × 4`) before the engine sees them.
