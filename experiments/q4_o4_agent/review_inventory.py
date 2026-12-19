import json
import hashlib
import glob
import os
import soundfile as sf
import numpy as np
from pathlib import Path

os.chdir("/home/xfh/o4_agent_pilot")


def read(p):
    return json.load(open(p))


def emit(**kw):
    print(json.dumps(kw, ensure_ascii=False), flush=True)


paths = set()
for name in [
    "v4_data/v4_all_items.json",
    "v5_data/v5_fresh_disf_slurp.json",
    "v5_data/v5_fsd50k_2000.json",
]:
    paths.update(x["wav_path"] for x in read(name))
for x in read("/mnt/ssd2/r9_full/clean_full_items.json"):
    p = x.get("wav_path")
    if p and (p in paths or x["split"] != "train"):
        emit(kind="r9", path=p, split=x["split"], id=x["id"])
        paths.add(p)
for x in read("o4_agent_v4_lora64_live_eval_report.json")["l2_asr"]:
    sp, fn = x["id"].split("_arctic_")
    p = "/mnt/ssd2/r8_work/l2_parsed/" + sp.split("_")[-1] + "/arctic_" + fn + ".wav"
    emit(kind="eval", path=p)
    paths.add(p)
for f in glob.glob(
    "/mnt/hdd2/Small-audio_encoder/downloads/audio_agent_bench/FunAudioLLM__SpeechFCEval/*/metadata.jsonl"
):
    for line in open(f):
        t = json.loads(line)
        p = str(Path(f).parent / t["file_name"])
        if p in paths:
            emit(kind="sf", path=p, gt=t["ground_truth"], utt=t["utterance"])
for p in sorted(paths):
    try:
        x, s = sf.read(p, dtype="float32", always_2d=True)
        emit(
            kind="audio",
            path=p,
            h=hashlib.sha256(str((s, x.shape)).encode() + x.tobytes()).hexdigest(),
            sec=len(x) / s,
            peak=float(np.abs(x).max()),
            rms=float(np.sqrt(np.mean(x * x))),
            subtype=sf.info(p).subtype,
        )
    except Exception as e:
        emit(kind="audio", path=p, error=str(e))
