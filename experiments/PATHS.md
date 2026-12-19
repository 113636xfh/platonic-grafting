# Where the run scripts expect their data

Every script under `experiments/` addresses its working data with a path
relative to the **repository root**, so the tree carries no host name, user
name, drive letter, LAN address, or mount point. Launch a driver from the
repository root:

```
cd <repository root>
python experiments/q4_o4_agent/o4_agent_fast_eval.py …
```

| Path in the scripts | What it holds |
| --- | --- |
| `payload/` | root of the working area for a run series (not tracked) |
| `payload/work` | scratch tree for a text-side or bridge run series |
| `payload/pilot` | audio pilot payload: recordings, paired dataset, adapter checkpoints, eval summaries |
| `payload/bench` | benchmark test sets (MMSU / MMAU / VoiceBench and friends) |
| `payload/tts` | TTS voices and synthesis cache used to build paired corpora |
| `payload/out` | extracted donor states and bridge checkpoints |
| `strata` | engine executable, expected on `PATH` |
| `strata/Strata/terminal` | engine checkout, for the few drivers that import its serve layer |
| `~/.cache/huggingface` | donor weights |

Three conventions worth knowing before re-running anything:

- The payload tree is **not** in the repository — audio, paired datasets, caches
  and run logs are far too large for git. `payload/` is ignored wholesale;
  `results/INDEX.md` says which script regenerates which artefact and where the
  published record for it is.
- Some drivers `chdir` into `payload/work` and then read their inputs by
  relative name. That is how the original runs worked; the paths are kept as
  they were used rather than rewritten per-file.
- `/mnt/ssd2/…`, `/mnt/hdd2/…` and `/tmp/…` appear inside the *synthetic* prompt
  vocabularies of the data-synthesis scripts (they are filler strings for
  generated instruction pairs, not locations those scripts read), and two
  helpers take their input location from the environment: `CODEX_SESS_ROOT`
  (session traces) and `PG_TRAIN_LOG` (training log for the loss dashboard).
