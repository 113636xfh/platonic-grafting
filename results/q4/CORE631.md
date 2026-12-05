# CORE-631 results — Qwen4-35B-A3B grafts

Same 631-item evaluation pack, same scorer and prompt format as the 27B runs.
Bridges train for one epoch on the shared 1179-example pack. The Qwen4 host runs in
NF4; donor features are cached from the frozen Qwen2.5-Omni-3B donor. All Qwen4 bridges
are static (no dynamic gate).

Evaluation notes that matter for reading these numbers:

- Generation batches are left-padded. Right-padded batches resumed short examples from a
  pad position and produced empty answers; those runs are archived as `*.rightpad-bak`
  and are not referenced anywhere below.
- Each evaluation run re-checks two things before scoring: cached vs uncached decoding,
  and batched vs single-example decoding (answers must be token-identical). Both checks
  passed for every reported run.

| graft | depth | overall | mmau | mmsu | voicebench | asr | emotion |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 27B O06->Q10 (TokenDyn) | 1/6 | 52.8% | 62.6 | 59.0 | 31.0 | 80.0 | 77.8 |
| 27B O07->Q13 (TokenDyn) | 1/5 | 47.9% | 60.0 | 45.7 | 32.0 | 66.7 | 83.3 |
| 27B O12->Q21 (TokenDyn) | 1/3 | 53.1% | 69.2 | 47.3 | 36.5 | 76.7 | 83.3 |
| Q4 O09->Q10 (static) | 1/4 | 44.5% | 50.3 | 50.5 | 27.0 | 73.3 | 66.7 |
| Q4 O12->Q13 (static) | 1/3 | 43.3% | 51.3 | 49.5 | 24.0 | 66.7 | 66.7 |
| **Q4 four-boundary ladder** | Q6/Q8/Q10/Q13 | **46.3%** | **56.9** | **51.1** | 26.5 | 66.7 | 66.7 |

## Slice detail (Qwen4 grafts)

| slice | Q10 (1/4) | Q13 (1/3) | four-bridge |
| --- | --- | --- | --- |
| mmau_sound | 47.7 | 60.0 | 53.9 |
| mmau_speech | 41.5 | 40.0 | **55.4** |
| mmau_music | 61.5 | 53.9 | **61.5** |
| mmsu_perception | 36.5 | 38.5 | 38.5 |
| mmsu_reasoning | 65.2 | 60.9 | 64.1 |
| vb_openbookqa | 27.0 | 24.0 | 26.5 |
| asr | 73.3 | 66.7 | 66.7 |
| emotion | 66.7 | 66.7 | 66.7 |

## Reading

- **Depth alone does not help on this host.** 1/4 and 1/3 single bridges differ by 1.2
  points on 631 items, inside the ~2-point standard error of a single run. The donor into
  27B pattern (deepest boundary best) did not repeat.
- **The four-boundary ladder is the best Qwen4 configuration**, and its gain is
  concentrated where the single boundaries were weakest rather than spread evenly:
  MMAU +6.6 over Q10, with MMAU speech +13.9 over Q10 and +15.4 over Q13, while MMAU
  music returns to Q10's level. In other words the ladder recovers complementary slice
  strengths instead of adding a uniform boost.
- **The overall margin should still be read cautiously**: 46.3 vs 44.5 is 11 items out of
  631, which a single run could produce by chance. The subsystem-level MMAU gain is the
  more informative signal.
- **Qwen4 remains behind the 27B grafts** (46.3 vs 52.8-53.1). Two variables are still
  confounded there: these Qwen4 bridges are static while the 27B reference rows carry the
  dynamic gate, and the Qwen4 host runs in NF4.
- Mixing coefficients of the ladder (sigmoid scalars initialised at 0.5) ended at
  Q8 0.5060, Q10 0.5109, Q13 0.5164: monotonically favouring deeper injection, but only
  ~1% away from the uniform start. Within one epoch the boundaries stay nearly
  interchangeable in magnitude; the benefit comes from having four injection points, not
  from a strongly asymmetric mixture.

## Scope of this comparison

The Qwen4 side compares static bridges only; a dynamic-gate (TokenDyn) variant on this
host was considered and deliberately dropped, so the 27B rows are not a controlled
gate comparison. The remaining unsplit variable against the 27B rows is host precision:
the Qwen4 MoE only fits 40 GB in NF4, while the 27B reference rows were not NF4.

## Artifacts

| file | bytes | md5 |
| --- | --- | --- |
| `q4_q10_ep1.pt` | 335,588,474 | `da446a339319b887e49b9c936f58a599` |
| `q4_q13_ep1.pt` | 335,588,474 | `02c1376cf0f989a9415e014ec48341eb` |
| `q4_q6_q8_q10_q13_bridges.pt` | 1,342,349,935 | `d4d8f17fff813cf707de091e18f4c394` |
| `q4_four_procrustes.pt` | 268,604,485 | `a2a46959be76284867b31c36a324506a` |

`q4_q6_q8_q10_q13_bridges.pt` holds the four bridge state dicts plus `mix_logits` and
`mix_current_weights` (4 x 268 MB + 4 x 67 MB, fp32). `eval_q4_{q10,q13,four}_core631.json`
are the run summaries, `eval_q4_q10_core631.json.jsonl` the per-item journal. The four
checkpoints are published as assets of
[Release `v0.2.0`](https://github.com/113636xfh/platonic-grafting/releases/tag/v0.2.0) and
carry the checksums above. `q4_four_procrustes.pt` is the ladder initialiser: regenerate it
with `q4_procrustes.py` rather than downloading it.

Every Qwen4 run above used one 40 GB A100. The host is loaded in NF4, and its PLE table
(38.15 GiB in BF16) is served from NVMe through an mmap'd on-disk table instead of being
resident in memory: reproducing these runs needs that table on disk, not 40 GB of extra
RAM. Everything needed to reproduce the numbers is in the table above.

The next step on this host is on the write side of the graft — which host signal the bridge
writes into, and through what gate. That variant is designed but not measured, so it is not
reported here.
