# CORE-631 results — Qwen4-35B-A3B grafts

Same 631-item evaluation pack, same scorer and prompt format as the 27B runs.
Bridges train for one epoch on the shared 1179-example pack. The Qwen4 host runs in
NF4; donor features are cached from the frozen Qwen2.5-Omni-3B donor.

Evaluation notes that matter for reading these numbers:

- Generation batches are left-padded. Right-padded batches resumed short examples from a
  pad position and produced empty answers; those runs are archived as `*.rightpad-bak`
  and are not referenced anywhere below.
- Each evaluation run re-checks two things before scoring: cached vs uncached decoding,
  and batched vs single-example decoding (answers must be token-identical).

| graft | depth | overall | mmau | mmsu | voicebench | asr | emotion |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 27B O06->Q10 (TokenDyn) | 1/6 | 52.8% | 62.6 | 59.0 | 31.0 | 80.0 | 77.8 |
| 27B O07->Q13 (TokenDyn) | 1/5 | 47.9% | 60.0 | 45.7 | 32.0 | 66.7 | 83.3 |
| 27B O12->Q21 (TokenDyn) | 1/3 | 53.1% | 69.2 | 47.3 | 36.5 | 76.7 | 83.3 |
| Q4 O09->Q10 (static) | 1/4 | **44.5%** | 50.3 | 50.5 | 27.0 | 73.3 | 66.7 |
| Q4 O12->Q13 (static) | 1/3 | **43.3%** | 51.3 | 49.5 | 24.0 | 66.7 | 66.7 |

Depth 1/4 vs 1/3 on the Qwen4 host is a wash: 8 items out of 631, against a per-run
standard error of about 2 points. The donor-into-27B pattern (deepest boundary best)
did not repeat here, which is why the four-boundary ladder is the decisive test rather
than a deeper single boundary.

Slice detail for Q4 O09->Q10: mmau_music 61.5%, mmau_sound 47.7%, mmau_speech 41.5%,
mmsu_perception 36.5%, mmsu_reasoning 65.2%, vb_openbookqa 27.0%, asr 73.3%, emotion 66.7%.
Slice detail for Q4 O12->Q13: mmau_sound 60.0%, mmau_speech 40.0%, mmau_music 53.9%,
mmsu_perception 38.5%, mmsu_reasoning 60.9%, vb_openbookqa 24.0%, asr 66.7%, emotion 66.7%.
The two depths trade slices rather than one dominating: Q13 gains on MMAU sound
(+12.3 points) and MMSU perception, Q10 gains on MMAU music (-7.7), ASR and VoiceBench.

Pending: the four-bridge ladder O06/O07/O09/O12 -> Q6/Q8/Q10/Q13 with learnable
per-boundary mixing. The Q6/Q8 Procrustes initialisation is already on the VM as
`q4_four_procrustes.pt`; the mixing scalars start at 0.5 and move only slowly during
training (0.503-0.505 after 120 of 590 steps), so the ladder currently behaves like an
almost uniform mixture of the four boundaries.
