# Path convention in the published run scripts

Every script under `experiments/` that was used for a recorded run refers to its
working directories through one neutral layout. No host name, user name, drive
letter, or LAN address appears anywhere in the published tree; internal mount
points and per-machine cache directories were replaced by the paths below.

| Path in the scripts | What it holds |
| --- | --- |
| `/srv/pg` | root of the working area for a run series |
| `/srv/pg/work` | scratch tree for a text-side or bridge run series |
| `/srv/pg/pilot` | audio pilot payload: recordings, paired dataset, adapter checkpoints, eval summaries |
| `/srv/pg/bench` | benchmark test sets (MMSU / MMAU / VoiceBench and friends) |
| `/srv/pg/tts` | TTS voices and synthesis cache used to build paired corpora |
| `/srv/pg/out` | extracted donor states and bridge checkpoints |
| `/srv/pg/site-packages` | the environment used at run time — kept only in comments, use your own |
| `/srv/strata` | engine checkout root |
| `/srv/strata/bin/strata` | engine executable |
| `~/.cache/huggingface` | donor weights |
| `/mnt/ssd2/…`, `/mnt/hdd2/…` | bridge and encoder caches; these are illustrative only |

Two Windows-side helpers read their input location from the environment instead
of a fixed path:

- `CODEX_SESS_ROOT` — session log root for the trace extractor
  (`extract_codex_long_trajs.py`);
- `PG_TRAIN_LOG` — training log followed by the loss dashboard
  (`live_loss_dashboard.py`).

The payload directories are not tracked (see `.gitignore`): audio, paired
datasets, caches, and run logs are far too large for the repository.
`results/INDEX.md` lists, for each experiment line, which script regenerates
which artefact and where its published record is.
