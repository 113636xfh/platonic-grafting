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
| **VoiceBench OpenBookQA** | **106/200 (53%)** | **157/200 (78.5%)** | Question is spoken |

O4 + Qwen4 answered **11 more** MMSU questions correctly and **11 fewer** on MMAU. The largest gap was on VoiceBench OpenBookQA, where the question and choices are spoken. Native Omni answered **51 more** correctly. On MMAU and MMSU the models could also read the questions and choices.

These are local, single-run results on public subsets. Both systems generated answers freely with a 16-token limit. They differ in language model size, quantization, chat template and runtime. The comparison measures the two systems as a whole. We have not measured downstream accuracy for Q8_0 O4.

### Transcription and tool calls with O4 F16

The next tests cover the grafted system only. We did not run native tool calling. In our transcription probe, native Omni frequently added commentary, which makes a word error comparison misleading.

| Speech task | F16 result | Scoring |
|---|---:|---|
| SpeechFC · BFCL Single (English) | **42/50** | 50/50 matched the function name |
| SpeechFC · SmartInteract (Chinese) | **38/50** | 49/50 matched the function name |
| L2-ARCTIC · accented English | **7.85% word error rate** | 72 word edits over 917 reference words. 56/96 transcripts matched after normalization. |

**80/100 SpeechFC requests passed strict scoring.** We require one call with the correct function and all arguments. We scored what the model proposed without executing any tools.

## Paired results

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
- **Choice scoring.** Reasoning was off with a 16-token limit. We parsed the first standalone uppercase A, B, C or D. Unparseable responses counted as incorrect. We did not fall back to matching option text.
- **SpeechFC.** We took the first 50 distinct nonempty utterances per subset with available recordings of at most 15 seconds. We supplied up to 12 tool schemas, used low reasoning effort and allowed 256 tokens. Name accuracy checks whether the expected function appeared. Strict accuracy requires exactly one call, no extra arguments, and each value in its reference candidate list. An omitted field only passes if the empty string is allowed.
- **L2-ARCTIC.** We reused the project's fixed 96-utterance evaluation list with reasoning off and a 48-token limit. We lowercased the text, extracted alphanumeric words with internal apostrophes, and divided total word edits by total reference words.
- **Coverage.** For O4 this is a single pass over 896 audio examples plus 500 matched text-only controls. We did not verify zero training overlap for all subsets. See the [data audit](../../STATUS.md). Q8_0 received numerical and format checks only.

## Separate voice-agent regression

The [speed-build run](AUDIO_AGENT_20261219.md) tested 38 synthetic clips in four roles. Its 149 passes comprise 38 action requests, 36 notes, 37 digit extractions and 38 lookups. The spoken-correction subset passed 21/24. The system handled 11/40 older audio requests and failed all four adversarial cases in that set. These tasks used their own prompts and scoring and are excluded from the public benchmark totals.
