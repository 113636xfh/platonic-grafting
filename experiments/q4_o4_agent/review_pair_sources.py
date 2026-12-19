import json
import wave
from pathlib import Path

root = Path(
    "/mnt/hdd2/Small-audio_encoder/downloads/audio_agent_bench/FunAudioLLM__SpeechFCEval"
)
pairs = json.load(open("o4_agent_pilot/v3_data/v3_dpo_500_pairs.json"))
ids = {x["id"] for x in pairs}
for sub, lo in [
    ("SpeechFC_SmartInteract", 250),
    ("SpeechFC_BFCL_Single", 130),
    ("SpeechFC_ACEBench_Single", 0),
]:
    seen = set()
    for line in open(root / sub / "metadata.jsonl"):
        t = json.loads(line)
        s = t["utterance"].strip()
        p = root / sub / t["file_name"]
        if not s or s in seen or not p.exists():
            continue
        with wave.open(str(p)) as f:
            if f.getnframes() / f.getframerate() > 15:
                continue
        seen.add(s)
        key = f"dpo_sf_{sub}_{len(seen)-1-lo:03d}"
        if key in ids:
            print(
                json.dumps(dict(id=key, path=str(p), gt=t["ground_truth"], utt=s)),
                flush=True,
            )
