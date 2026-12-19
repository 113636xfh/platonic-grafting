# O4 F16 release evaluation

The results below apply to the [F16 audio encoder](https://huggingface.co/lilillk233/qwen4-35b-a3b-audio-encoder-prepreview) paired with Qwen4-35B-A3B UD-Q4_K_XL. The host ran on two V100s, with a third V100 handling audio. We used the native C++ encoder with the adapter merged. No tools were executed.

- F16 GGUF SHA-256 `6d24a6f7156ef03e3177dab75df52f2cbb5ae62e34a51b2befda93ecf9747e1b`
- Linux encoder SHA-256 `8b0603e07ab1109e62e6181b8fea01820e63865330a05d9b63e8d72ceb349697`

## Public benchmark subsets

We ran **the F16 package on this page** with Qwen4-35B-A3B UD-Q4_K_XL. We also ran the original **Qwen2.5-Omni-3B** audio tower and all 36 Thinker layers in Q8_0, using its own text output head. Both systems received the same 700 recordings and user prompts. We matched each recording by SHA-256 and used the same answer parser.

| Benchmark subset | O4 F16 + Qwen4 | Native Omni-3B | Qwen4 without audio |
|---|---:|---:|---:|
| **MMAU test-mini** | **185/300 (61.7%)** | **196/300 (65.3%)** | 144/300 (48%) |
| ↳ Speech | 60/100 | 58/100 | 38/100 |
| ↳ Environmental sound | 60/100 | 70/100 | 45/100 |
| ↳ Music | 65/100 | 68/100 | 61/100 |
| **MMSU** | **126/200 (63%)** | **115/200 (57.5%)** | 91/200 (45.5%) |
| ↳ Perception | 44/100 | 41/100 | 40/100 |
| ↳ Reasoning | 82/100 | 74/100 | 51/100 |
| **VoiceBench OpenBookQA** · off, 16 tokens | **106/200 (53%)** | **157/200 (78.5%)** | Question is spoken |
| ↳ OpenBookQA · off, 256 tokens | 106/200 (53%) | — | — |
| ↳ OpenBookQA · low reasoning, 256 tokens | **158/200 (79%)** | — | — |

**Reasoning changed the result on spoken questions.** With the same 256-token limit, enabling `low` reasoning improved OpenBookQA by **26 percentage points**. Of the same 200 questions, 62 changed from wrong to right and 10 from right to wrong. The original 53% run returned a single valid letter every time. No answer hit its 16-token limit.

We alternated the order of `off` and `low` at temperature zero. 200/200 low-mode responses used reasoning tokens (mean 53.6). All 400 replies were single letters with no truncation. Median request time rose from 0.79 s to 3.51 s with up to four concurrent requests. The native Omni comparison used a 16-token limit. We did not run Omni under the larger budget, so compare the two systems using the 16-token rows only.

With 16 tokens, O4 + Qwen4 answered 11 more MMSU questions and 11 fewer MMAU questions correctly than native Omni. On OpenBookQA, where both the question and choices are spoken, native Omni answered 51 more correctly. These are local subset results. The systems differ in size, quantization, chat template and runtime. Downstream accuracy for O4 Q8_0 remains untested.

### Transcription and tool calls with O4 F16

The next tests cover the grafted system only. We did not run native tool calling. In our transcription probe, native Omni frequently added commentary, which makes a word error comparison misleading.

| Speech task | F16 result | Scoring |
|---|---:|---|
| SpeechFC · BFCL Single (English) | **42/50** | 50/50 matched the function name |
| SpeechFC · SmartInteract (Chinese) | **38/50** | 49/50 matched the function name |
| L2-ARCTIC · accented English | **7.85% word error rate** | 72 word edits over 917 reference words. 56/96 transcripts matched after normalization. |

**80/100 SpeechFC requests passed strict scoring.** We require one call with the correct function and all arguments. We scored what the model proposed without executing any tools.

## OpenBookQA reasoning ablation

Both 256-token runs used the released F16 package, identical PCM16 recording hashes, reference letters, prompt and parser. The server stayed loaded throughout. Even-indexed requests ran off first and odd-indexed requests ran low first. Tool use was disabled. This was a repeat on the same 200 items, adding no new benchmark questions.

| Mode | Correct | Single-letter outputs | Reasoning tokens, mean | Length stops | Median elapsed time |
|---|---:|---:|---:|---:|---:|
| off | 106 | 200 | 0 | 0 | 0.79 s |
| low | 158 | 200 | 53.64 | 0 | 3.51 s |

Correct in both modes 96, low only 62, off only 10, neither 32. Two-sided exact McNemar p = 2.69e-10. Unparseable answers count as errors. Elapsed times include contention with up to four concurrent requests. This comparison concerns decoding behavior, with the encoder weights held fixed. Every off-mode answer matched the previous 16-token run. Future training should test whether the fast path can recover correct decisions on independent spoken questions without giving up accuracy when reasoning is enabled. The cause of individual errors remains open.

## Paired results at 16 tokens

| Suite | Both correct | Only O4 + Qwen4 correct | Only native Omni correct | Both wrong |
|---|---:|---:|---:|---:|
| MMAU | 154 | 31 | 42 | 73 |
| MMSU | 97 | 29 | 18 | 56 |
| VoiceBench OpenBookQA | 96 | 10 | 61 | 33 |

The native baseline used the original audio-to-text path with the native processor and greedy decoding in batches of four. We used the same user prompt, audio, answer choices, output budget and scoring for each pair. System prompts and model-specific input templates differed. The vision and speech synthesis components were unnecessary for these audio-to-text tasks.

## How we scored the runs

- **Input and decoding.** We averaged channels, resampled to 16 kHz and supplied PCM16 WAV to the native encoder. Temperature was zero. We scored one completed response per condition. These are local evaluations on public datasets, with no official leaderboard submission.
- **MMAU and MMSU.** We used the MMAU test-mini files and the MMSU files labeled `train` in our snapshot. We read sorted shards, filtered to valid multiple-choice records and shuffled within each category using Python's random generator with seed 42 per suite. Category order was speech, sound, music for MMAU and perception, reasoning for MMSU. We ran two consecutive blocks of 50 per category. We repeated each item with the same question and options and no audio. Each matched pair has the same item ID and reference.
- **VoiceBench.** We shuffled OpenBookQA test indices with seed 42 and used two consecutive blocks of 100. The recording contains the question and options. The only text instruction asked the model to return the option letter.
- **Choice scoring.** The original comparison used reasoning off with a 16-token limit. The separate reasoning ablation used 256 tokens. We parsed the first standalone uppercase A, B, C or D. Unparseable responses counted as incorrect. We did not fall back to matching option text.
- **SpeechFC.** We took the first 50 distinct nonempty utterances per subset with available recordings of at most 15 seconds. We supplied up to 12 tool schemas, used low reasoning effort and allowed 256 tokens. Name accuracy checks whether the expected function appeared. Strict accuracy requires exactly one call, no extra arguments, and each value in its reference candidate list. An omitted field only passes if the empty string is allowed.
- **L2-ARCTIC.** We reused the project's fixed 96-utterance evaluation list with reasoning off and a 48-token limit. We lowercased the text, extracted alphanumeric words with internal apostrophes, and divided total word edits by total reference words.
- **Coverage.** The original O4 comparison is a single pass over 896 audio examples plus 500 matched text-only controls. We did not verify zero training overlap for all subsets. See the [data audit](../../STATUS.md). Q8_0 received numerical and format checks only.

## Separate voice-agent regression

The [speed-build run](AUDIO_AGENT_20261219.md) tested 38 synthetic clips in four roles. Its 149 passes comprise 38 action requests, 36 notes, 37 digit extractions and 38 lookups. The spoken-correction subset passed 21/24. The system handled 11/40 older audio requests and failed all four adversarial cases in that set. These tasks used their own prompts and scoring and are excluded from the public benchmark totals.
