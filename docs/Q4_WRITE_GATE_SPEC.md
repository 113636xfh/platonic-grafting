# Qwen4 write-side gating — experiment spec (not yet run)

> **Provenance**: copied from branch `pending/compute` (commit `c951200`) so the design record is readable on `main`. The identifiers it names (`resolve_sublayer`, `target_width`, the `WriteGate` write loci) live on that branch and are **not on `main` yet** — read this as a design record, not an API reference. Compute-availability notes from the original have been dropped.

Status: designed, and the mechanism is implemented and CPU-tested; the GPU runs are pending
because no GPU compute was available as of 2026-12-05.

Scope note: the standing decision "Qwen4 uses static bridges" binds the **bridge
rotation** (no TokenDyn-style dynamic rotation, so comparisons against the 27B static
rows stay clean). **Write-side gating is a separate knob and is allowed.**

## Why

The three completed grafts (`results/q4/CORE631.md`) put the Qwen4 host 6.5-7 points
behind the 27B grafts, and the loss is concentrated in fine-acoustic slices while
MMSU reasoning is at parity. Two measurements from the completed runs point at the
write step rather than at the donor:

- the Procrustes fit lands on a scale of about **0.10** of the host's own stream
  magnitude, i.e. the injection is amplitude-starved;
- the ladder's learned mixture coefficients moved only from 0.5 to 0.506-0.516 in 590
  steps, i.e. **scalar gates barely train under this data budget** - any gate design
  must fix that or the experiment will mis-read "inert parameterization" as "no effect".

Mechanism, from the host's own structure: between decoder layers the state is a bundle
of `hc_count = 4` streams (4 x 2048 = 8192). Each sub-layer reads it through
`Qwen4MoeTextGatedResidual` (per-stream low-rank sigmoid mixing, `hc_lowrank = 256`)
and writes back a new bundle with per-stream write gates and a stream-to-stream mix.
Our graft currently does a single fixed-magnitude additive write into the whole bundle
at the entry of layer QL: `bundle[audio_rows] += bridge(omni)`. The host's gates then
decide how much of that direction is ever read.

## Stage W - graft locus: W1 / W2 / W3 (decided before any gating work)

The simplest change is not to add our own gates but to hand the signal to the host's
gates by moving where we write.

| locus | write | who decides which stream and how much | side effects |
| --- | --- | --- | --- |
| W1 (what we ran) | bundle at the layer entry: `bundle[rows] += B(omni)` | us - one joint 2048 -> 8192 bridge picks a direction in each of the 4 streams | read gates and MoE routing at that layer are perturbed by a foreign direction |
| **W2** | the FFN/expert output of that layer: `f[rows] += s * B(omni)` | **the host's own write gate `w_c` and stream mix `M`** - the signal travels the output channel the host was trained to distribute | read gates and routing of that layer are untouched; only downstream layers are affected |
| W3 | the working vector: `x_in[rows] += B(omni)` | the layer itself computes on the acoustic features | changes that layer's expert selection, i.e. the very damage we suspect |

Why W2 is more than an aesthetic choice:

- **16x smaller bridge**: target is one 2048-vector instead of an 8192 bundle, so 4.2 M
  parameters instead of 67 M. With 1179 examples this is a strong anti-overfitting change
  and it shrinks Procrustes variance.
- **It replaces E1/E2**: per-stream write gates and stream mixing are supplied by the host
  in a pattern it was trained on; we only keep a scalar loudness `s` (and the per-token
  loudness of E3 on top).
- **It bypasses same-layer routing damage**, consistent with the MoE hypothesis.

Two things to verify before spending training time:

1. **Re-fit the alignment against the new target.** Procrustes' Y becomes the layer's FFN
   output instead of the entry bundle. Pre-check, no training: capture targets, re-fit, and
   report held-out cos/R2 per boundary (the bundle target gave 0.76-0.81 / 0.26-0.32). If
   FFN outputs are much harder to predict linearly, W2 starts from a worse socket.
2. **Confirm the hook site in the modelling code**: the addition must land on the tensor the
   write gate `w_c` consumes (FFN/expert-block output, or pre-mix inside the gated residual).
   Print the module tree once at load. The hook must also fire only on prefill audio rows,
   since decode steps hit the same FFN modules.

Locus is the only variable: keep the boundary set (6/8/10/13), donor cuts, 1179-example
pack, 1 epoch and the evaluation path identical to the completed runs so W1/W2/W3 compare
directly against Q10/Q13/four.

## Stage 0 - measure the host's gates (no training)

Hook the graft layer's read and record, for ~64 items: text tokens, audio rows without
injection, and audio rows with the trained four-bridge injection.

Report per stream c:

- `a_c` (read gate) distribution, and the share of `||x_in||` contributed by each stream;
- `spread = max_c a_c / min_c a_c`;
- `||injection|| / ||bundle||` at the graft point (the number behind scale 0.10).

Cost: 2-3 forward passes, minutes, ~0.3 compute units.
Decision rule: `spread >= 2` -> the win is in *which stream* the write targets (Stage 1);
`spread < 2` -> the win is in *when/how loud* the write happens (Stage 3).

May be runnable on our own multi-GPU box without cloud credits - precondition to verify first:
bitsandbytes 4-bit forward on Volta, the ~11 GiB NF4 payload split across 4 x 16 GB, and
enough RAM/NVMe for the 38 GiB PLE table.

## Stage 1 - E1: static per-stream write gate (+ the cheap E1-lite)

`y_c = g_c * bridge(f)_c`, with `g_c = exp(u_c)`, `u_c` initialised to 0 (identity, so a
run starts exactly at the already-measured behaviour), clamped to `[0.2, 5]`.
Parameters: 4 per boundary (variant E1d: a 2048-wide diagonal per stream, 8192 params).

- **E1-lite (do this first)**: load the trained four-bridge weights, freeze the bridges,
  train only the 12 existing mixture scalars plus the 4 new stream gains, 60 steps
  (~7 min), then evaluate. This isolates one question: *was the trained bundle written
  with the wrong per-stream magnitude split?*
- **E1 full**: same gate trained from scratch alongside the bridge, 1 epoch.

Gate learning rate: separate optimizer group, `20x` the bridge LR (this is the fix for
the "alpha barely moved" observation). Log every 25 steps.
Note: if W2 is adopted, E1/E2 become redundant - the host already performs the stream
split and the stream mix.

## Stage 2 - E2: static 4x4 stream-mixing matrix

One shared 2048 -> 2048 isometry, then `y_c = sum_j M_cj * v` (M initialised to identity).
Expressiveness is not higher than the joint Stiefel; the point is the inductive bias and
parameter economy (16 + one smaller bridge), i.e. an overfitting control against E1.

## Stage 3 - E3: content-dependent write gate from donor features

`s_t = sigmoid(w2 . relu(W1 f_t) + b)` with `W1: 2048 -> 64`, `w2: 64 -> 1`,
`b` initialised to +0.5 (mean gate ~0.62: open by default, never born closed).
Write becomes `bundle[rows] += s_t * (g_c * bridge(f_t))`. 0.13 M parameters per boundary.

Anti-collapse guards, all of which must be logged:

- mean and std of `s_t` over the batch every 25 steps;
- abort-and-report if `mean(s) < 0.15` by step 100 - that is evidence the host prefers to
  mute the audio path, which is a result, not a bug;
- keep the bridge itself on the Stiefel manifold (kappa = 1); gates live outside it.

## Stage 4 - E4: bundle-conditioned gate (faithful hyper-connection analogue)

Gate input is the host bundle at the graft entry: `8192 -> 256 -> 4` per-stream content
gates (~2.1 M parameters). Only scheduled if E1 or E3 shows moving gates and a score gain.

## Protocol invariants (so numbers stay comparable)

NF4 host with the PLE table on disk; the same 1179-example pack, 1 epoch, batch 2 probed
as before; identical Procrustes initialisation; CORE-631 evaluation with left-padded
batches and both invariance checks (cached vs uncached, batched vs single); report
per-bench and per-slice, never only the overall number.

## Pre-registered decision rules

- E1 counts as a real win only if overall CORE-631 improves by >= 1.5 points **and** at
  least one `g_c` moved by a factor >= 1.5 from 1.0. Score gain with inert gates =
  noise, not mechanism.
- E3 counts as content-selective only if `std(s_t) >= 0.1` across tokens; otherwise it
  degenerated into a global rescale and should be reported as such.
- E2 is judged against E1 on slice profile, not just score: if a 16-parameter mixture
  matches the 67 M joint bridge, the bridge is over-parameterised for 1179 examples.
- W2 counts as a win only if it beats the W1 four-boundary ladder (46.3%) on the same
  protocol; a tie with a 4.2 M bridge is still a result (16x fewer trainable parameters
  for the same audio competence), and the slice profile decides whether the gain sits in
  the acoustic slices the routing hypothesis predicts.

## Compute budget (wall clock on one 40 GB A100)

| step | wall clock | relative cost |
| --- | --- | --- |
| Stage W pre-check: capture FFN-output targets, re-fit, report cos/R2 | ~10 min | 0.2 |
| Stage 0 measurement | ~10 min (incl. model load) | 0.3 |
| E1-lite gate-only fine-tune + eval | ~20 min | 0.4 |
| W2 train + eval | ~90 min | 1.5 |
| W3 train + eval | ~90 min | 1.5 |
| E1 full train + eval | ~85 min | 1.4 |
| E2 train + eval | ~85 min | 1.4 |
| E3 train + eval | ~90 min | 1.5 |
| E4 train + eval | ~95 min | 1.6 |

Recommended minimum campaign when compute returns: **Stage W pre-check + Stage 0 + W2 =
~2 hours of one 40 GB A100**. It tests the same hypothesis without adding any new learned gate,
and the pre-check tells us up front whether the new socket is good enough.

## Implementation touch-points

Implemented and CPU-tested on 2026-12-05 (`tests/test_write_gates.py`, no GPU needed); only
the GPU runs are outstanding.

- `hyperconn_bridge.py`: `WriteGate` with modes `stream | mix4 | content | bundle`, applied
  outside the Stiefel isometry. It starts at the identity, clamps the stream gain to
  `[0.2, 5]`, exposes `stats()` for logging, and a guard that the bridge's kappa = 1 is
  untouched.
- `q4_multi.py`: `Graft(..., locus='bundle'|'ffn_out'|'x_in', gates=..., sublayer=...)` plus
  `resolve_sublayer()`. The sub-layer loci also support feature capture, which is what the
  Stage W pre-check needs. Verified on a toy layer `out = hs + g*f(hs)` that the write is
  scaled by `1+g*w` (bundle), `g` (ffn_out) and `g*w` (x_in), with text rows untouched.
- `q4_procrustes.py --locus`: fits against the tensor the graft actually writes into, and
  records `locus`/`target_width` in the initializer file; `q4_train.py` refuses an initializer
  fitted for a different locus.
- `q4_train.py`: `--locus`, `--sublayer`, `--gate <modes...>`, `--gate-lr-mult` (default 20x),
  `--gate-rank`, `--gate-bias`. Gates live in their own optimizer group, the first backward
  asserts every gate receives a non-zero gradient (an inert gate fails loudly instead of
  silently producing a null result), gate statistics go into the step log, and gate state plus
  spec go into the checkpoint, the resume fingerprint and the final artifact.
- `q4_eval_core.py`: rebuilds bridges, gates and locus from the artifact, so evaluation always
  matches the trained configuration.

Still to do on the VM (cannot be checked offline): the real decoder layer's sub-layer name for
`--sublayer`. Print the module tree once at load; `resolve_sublayer` guesses the usual names and
fails with the actual child names listed.
