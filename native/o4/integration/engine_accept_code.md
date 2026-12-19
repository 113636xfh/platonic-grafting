# Engine-side accepting code (the part of the host that receives `SVE3`)

The engine itself is not part of this release. What **is** published is the accepting code — the code a host engine needs in order to consume an `SVE3` record — because it is small, self-contained, and the only host-side requirement of the whole runtime. Our engine is a fork of the MIT-licensed Strata engine; these hunks are our own additions and carry the same MIT terms as this repository.

If your tree is close to upstream, start from [`sve3_accept.patch`](sve3_accept.patch): `112` added lines over the three files below, **written against upstream `main` `209be8e612f9` as a standalone addition** — not a filtered dump of our fork's diff, so it carries no audio-LoRA, no DeepStack readout, no gradient-training hooks. Verified by `git apply --check` on two separate fresh worktrees of that commit, and by checking that every engine symbol it calls already exists there. It has **not** been compile-tested on such a build, and it contains none of the serving-layer plumbing (routing `input_audio` into placeholder slots, request validation, cache keys). Read §5 first; the patch is a head start, §5 is the requirement.

Four pieces, in pipeline order.

## 1. A per-layer replacement table on the prefill session

```cpp
// engine/include/strata/prefill/prefill.hpp
/// Per-layer full four-stream bundle replacement (SVE3): for each layer 1..7, an array of
/// prompt-position pointers (hc*n_embd floats each) or null. Non-null rows overwrite the
/// residual bundle rows at that layer before the layer computes. Index 0 is unused.
std::array<const float* const*, 8> hc_replace_rows{};
```

One table per layer, `nullptr` at every position that is not part of a grafted segment. This is the entire host-side data structure — no tokenizer, vocabulary or chat-template coupling.

## 2. The record reader (embeddings-file branch)

```cpp
} else if (hdr[0] == 0x33455653) {   // SVE3: full-HC replacement at inject_layer (flags: bit0=1D RoPE, bit1=L0 zero)
    const int64_t inj_l = hdr[2], fl = hdr[3], full_w = g.n_embd * g.hc;
    if (hdr[4] != (int32_t) full_w || inj_l < 1 || inj_l > 7 || (fl & 1) == 0) {
        ve = "bad SVE3 record (expected layer 1..7, 1D RoPE flag, and width hc*n_embd=" +
             std::to_string((long long) full_w) + ")";
        break;
    }
    const size_t off = img_rows.size(), cnt = (size_t) hdr[1] * (size_t) hdr[4];
    img_rows.resize(off + cnt);
    if (std::fread(img_rows.data() + off, sizeof(float), cnt, f) != cnt) { ve = "short SVE3 embeddings file"; break; }
    imgs.push_back({hdr[1], hdr[1], 1, 1, fl, hdr[4], inj_l, off});
}
```

Width is checked against **this host's** `hc × n_embd`, so a record built for another geometry is rejected rather than silently rescaled. A file may hold several records (one per audio item); they are consumed in prompt order.

## 3. Placement: positions, layer-0 zeroing, and the table fill

```cpp
const bool linear_1d = (im.flags & 1) != 0;
for (int64_t j = 0; j < im.n && ve.empty(); ++j) {
    if (linear_1d) put(i + j, p + j, p + j, p + j);   // 1-D RoPE: the segment advances positions like plain text
    ...
    if (im.hc_layer >= 1) {
        row_ptr[(size_t) (i + j)] = (im.flags & 2) ? zero_embd_row.data() : nullptr;   // layer 0 contributes nothing
        hc_rep_row_ptr[(size_t) im.hc_layer][(size_t) (i + j)] =
            img_rows.data() + im.off + (size_t) j * (size_t) im.width;
        hc_rep_has_layer[(size_t) im.hc_layer] = true;
    }
    ...
}
...
sp.hc_replace_rows[li] = (geni && hc_rep_has_layer[li]) ? hc_rep_row_ptr[li].data() : nullptr;
```

Surrounding validation the engine also performs, and a port needs to keep:

- the prompt must contain exactly `im.n` media-pad tokens where the record expects them — a mismatch is an error, not a truncation;
- the prompt must not **end** inside an audio segment;
- positions advance `im.n` for a 1-D segment, so RoPE distances between audio and text stay natural;
- the conversation cache key mixes grid/layers/flags and (when the server supplies keys) a caller-provided item key, so two different recordings never collide on a cached entry.

## 4. The replacement itself

```cpp
if (l > 0 && l < 8 && hc_replace_rows[(size_t) l] != nullptr) {
    const float* const* hr = hc_replace_rows[(size_t) l];
    const int64_t row_bytes = D * 4, run_max = std::max<int64_t>(1, (4 << 20) / row_bytes);   // D = hc * n_embd
    for (int64_t t = 0; t < T;) {
        if (!hr[p0 + t]) { ++t; continue; }
        int64_t t1 = t + 1;
        while (t1 < T && t1 - t < run_max && hr[p0 + t1]) ++t1;    // contiguous run of replaced positions
        ... // staged upload of (t1-t) * row_bytes into m.R + t * D, or direct copies
        normed = false;                                            // the layer must re-normalize afterwards
        t = t1;
    }
}
```

`m.R` is the chunk's residual buffer holding `hc` streams per position, so writing `D = hc × n_embd` floats per position **overwrites all four streams at once** — that is the "replace", as opposed to the additive write used elsewhere in the graft work. `normed = false` forces the layer's normalization to run over the new rows. Runs are uploaded in pinned-memory batches (up to 4 MB each) rather than per row.

## 5. Port checklist

1. Add a per-layer position→row table for layers 1..7 (index 0 unused).
2. Read the header; **reject** width ≠ `hc × n_embd`, `inject_layer ∉ 1..7`, cleared 1-D-RoPE bit, non-finite rows.
3. Require a contiguous run of placeholder tokens equal to `n_rows`, and forbid a prompt that ends inside the run.
4. Give those positions linear 1-D RoPE positions.
5. If flags bit1 is set, contribute a zero embedding row at layer 0 for them.
6. At `inject_layer`, overwrite the whole `hc × n_embd` bundle for those positions before the layer computes, and invalidate any cached "already normalized" state.
7. Never touch the text lane: system prompt, position-0 sink, thinking tags, generation.
8. Cache per recording content or a caller-supplied item key, so different audio never reuses a cached injection.

Not needed for this path: the audio-LoRA hunks in `prefill.cpp` (`attn_qkv` / `attn_gate` / `ssm_out` / `attn_k/v/q` / `attn_output` hooks). Those belong to the earlier PyTorch-side adapter path, where the donor's projection LoRA was applied inside the host. In the native runtime the LoRA is already merged into the GGUF package, so the host applies no audio-specific operator at all.
