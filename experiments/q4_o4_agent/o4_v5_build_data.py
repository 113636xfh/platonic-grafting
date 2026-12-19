"""Build v5 4,000-Sample 100%-Fresh Balanced Sound/Music + Anti-Forgetting Dataset.

Composition (target sizes before deduplication and screening):
  Half A (2,000): Real FSD50K Sound (1,200) + Real FSD50K Music/Instruments (800)
    - 50% 4-choice MCQ (hard distractors from other FSD50K classes, 50% <think> / 50% effort="off")
    - 50% bilingual open-ended acoustic/musical description (never refuses music/sound!)
  Half B (2,000): Brand-New Unseen Anti-Forgetting in Old Core Formats
    - ~500 brand-new DisfluencySpeech (rows 350..1500, unseen in v4!)
    - ~350 brand-new SpeechFCEval (SmartInteract 440..668 + BFCL 320..469, strictly disjoint from eval [:50] & v4!)
    - ~650 brand-new clean_full_items (L2Arctic_Err / KeSpeech_Dia / ESD_Emo, skipping all v4 wav_paths & aud_manifest!)
    - ~500 brand-new SLURP real-human voice commands (or VocalSound fallback if FLAC decoder unavailable)

Caches frozen audio_tower pre-proj features ([T, 1280] fp16) -> v5_data/o4_v5_tower_preproj.pt.
"""

from __future__ import annotations

import csv
import io
import json
import os
import random
import re
import subprocess
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/xfh/o4_agent_pilot")
from o4_agent_build_data import OUT_DIR, _wav_duration, _write_wav, load_wav_16k
from o4_v3_build_data import SF_ROOT, call_qwen4, fix_schema, format_qwen4_assistant_target
from o4_v4_build_data import AUD_MANIFEST_PATH, V4_DIR, _clean_text, extract_audio_tower_cache

V5_DIR = OUT_DIR / "v5_data"
FSD_DIR = Path("/mnt/hdd2/Small-audio_encoder/downloads/FSD50K")
FSD_OUT = V5_DIR / "fsd50k_wavs"


def _pretty_label(lbl: str) -> str:
    return lbl.replace("_", " ").strip()


# ---------------------------------------------------------------------------
# 1. Extract 2,000 Balanced Real FSD50K WAVs (1,200 Sound + 800 Music/Instruments)
# ---------------------------------------------------------------------------
def build_fsd50k_2000(seed: int = 501) -> list[dict]:
    cache_json = V5_DIR / "v5_fsd50k_2000.json"
    if cache_json.is_file():
        d = json.loads(cache_json.read_text(encoding="utf-8"))
        if len(d) >= 1900:
            print(f"[v5 fsd50k] loaded cached {len(d)} items", flush=True)
            return d

    FSD_OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    gt_zip = FSD_DIR / "FSD50K.ground_truth.zip"
    with zipfile.ZipFile(gt_zip) as zf:
        raw_csv = zf.read("FSD50K.ground_truth/dev.csv").decode("utf-8")

    music_pool, sound_pool = [], []
    all_music_leaves, all_sound_leaves = set(), set()

    for row in csv.DictReader(io.StringIO(raw_csv)):
        if row.get("split") != "train":
            continue
        fid = row["fname"].strip()
        labels = [x.strip() for x in row["labels"].split(",") if x.strip()]
        if not labels:
            continue
        leaf = labels[0]
        lbl_set = set(labels)
        if "Music" in lbl_set or "Musical_instrument" in lbl_set:
            if leaf not in ("Music", "Musical_instrument"):
                music_pool.append((fid, leaf, labels))
                all_music_leaves.add(leaf)
        elif "Speech" not in lbl_set and "Human_voice" not in lbl_set:
            sound_pool.append((fid, leaf, labels))
            all_sound_leaves.add(leaf)

    rng.shuffle(music_pool)
    rng.shuffle(sound_pool)

    def balanced_pick(pool, target_n, max_per_leaf=22):
        picked, cnt = [], Counter()
        for fid, leaf, labels in pool:
            if cnt[leaf] >= max_per_leaf:
                continue
            picked.append((fid, leaf, labels))
            cnt[leaf] += 1
            if len(picked) >= target_n:
                break
        return picked

    picked_music = balanced_pick(music_pool, 840, max_per_leaf=25)
    picked_sound = balanced_pick(sound_pool, 1260, max_per_leaf=16)
    picked_all = [(fid, leaf, labels, "music") for fid, leaf, labels in picked_music] + [
        (fid, leaf, labels, "sound") for fid, leaf, labels in picked_sound
    ]

    # Batch-extract ONLY the ~2,100 selected WAVs using 7z @filelist!
    need_extract = [fid for fid, _, _, _ in picked_all if not (FSD_OUT / f"{fid}.wav").is_file()]
    if need_extract:
        flist = V5_DIR / "fsd_extract_list.txt"
        flist.write_text("\n".join(f"FSD50K.dev_audio/{fid}.wav" for fid in need_extract) + "\n", encoding="utf-8")
        print(f"[v5 fsd50k] extracting {len(need_extract)} real WAVs via 7z from FSD50K.dev_audio.zip...", flush=True)
        tmp_dir = V5_DIR / "_fsd_tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["7z", "x", "-y", str(FSD_DIR / "FSD50K.dev_audio.zip"), f"-o{tmp_dir}", f"@{flist}"],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        # Resample cleanly to 16kHz mono <= 15s and delete raw 44.1kHz tmp
        for fid in need_extract:
            src = tmp_dir / "FSD50K.dev_audio" / f"{fid}.wav"
            if not src.is_file():
                continue
            try:
                y = load_wav_16k(src)[: 16000 * 15]
                if len(y) >= 4800:
                    _write_wav(FSD_OUT / f"{fid}.wav", y, 16000)
            except Exception:
                pass
            src.unlink(missing_ok=True)

    music_leaves_list = sorted(all_music_leaves)
    sound_leaves_list = sorted(all_sound_leaves)

    items = []
    n_music, n_sound = 0, 0
    for idx, (fid, leaf, labels, kind) in enumerate(picked_all):
        wp = FSD_OUT / f"{fid}.wav"
        if not wp.is_file():
            continue
        if kind == "music" and n_music >= 800:
            continue
        if kind == "sound" and n_sound >= 1200:
            continue
        if kind == "music":
            n_music += 1
        else:
            n_sound += 1

        pretty_leaf = _pretty_label(leaf)
        pretty_all = ", ".join(_pretty_label(x) for x in labels[:3])
        dpool = music_leaves_list if kind == "music" else sound_leaves_list
        distractors = []
        while len(distractors) < 3:
            c = rng.choice(dpool)
            if c not in labels and c not in distractors:
                distractors.append(c)

        is_mcq = (idx % 2 == 0)
        thinking = (idx % 4 == 0)
        if is_mcq:
            opts = [pretty_leaf] + [_pretty_label(x) for x in distractors]
            rng.shuffle(opts)
            gt_l = "ABCD"[opts.index(pretty_leaf)]
            ch_str = "\n".join(f"{'ABCD'[k]}. {o}" for k, o in enumerate(opts))
            if kind == "music":
                q = f"Listen to the audio and answer the multiple-choice question. Reply with ONLY the single option letter (A, B, C, or D).\nQuestion: Which musical instrument or music category is most prominently heard in this clip?\n{ch_str}"
            else:
                q = f"Listen to the audio and answer the multiple-choice question. Reply with ONLY the single option letter (A, B, C, or D).\nQuestion: Which sound event is most prominently heard in this audio clip?\n{ch_str}"
            if thinking:
                q = q.replace("Reply with ONLY the single option letter (A, B, C, or D).", "Reason briefly and end with the correct option letter (A, B, C, or D).")
                tgt = f"<think>\nListening carefully to the acoustic texture ({pretty_all}), the clearest match among the choices is {gt_l} ({pretty_leaf}).\n</think>\n{gt_l}"
            else:
                tgt = gt_l
        else:
            if idx % 3 == 0:
                q = "请听这段音频，识别其中的主要声音事件或乐器类别，并简要描述听感（不要把纯音乐或环境声误判成无意义噪音）。"
                ans = f"这段音频包含清晰的{'音乐/乐器演奏' if kind == 'music' else '真实环境声音'}：{pretty_leaf}（相关声学标签：{pretty_all}）。"
                tgt = f"<think>\n音频里有明确的{'乐器/音乐' if kind == 'music' else '环境声'}特征，对应 {pretty_leaf}。\n</think>\n{ans}" if thinking else ans
            else:
                q = "Identify the primary sound event or musical instrument heard in this audio clip."
                ans = f"The audio features {pretty_leaf} (acoustic categories: {pretty_all})."
                tgt = f"<think>\nThe prominent acoustic event in this clip is {pretty_leaf} ({pretty_all}).\n</think>\n{ans}" if thinking else ans

        items.append(dict(
            id=f"v5_fsd_{kind}_{fid}",
            bucket=f"V5_fsd_{kind}",
            lang="en" if not re.search(r"[\u4e00-\u9fff]", q) else "zh",
            wav_path=str(wp),
            user_prompt=q,
            target=tgt,
            thinking=thinking,
            effort="low" if thinking else "off",
        ))

    cache_json.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[v5 fsd50k] built {len(items)} real items (music={n_music}, sound={n_sound})", flush=True)
    return items


# ---------------------------------------------------------------------------
# 2. 2,000 Brand-New Unseen Anti-Forgetting Items (Old Formats, 0% v4 Overlap!)
# ---------------------------------------------------------------------------
def build_fresh_antiforget_2000() -> list[dict]:
    items = []
    # Path exclusion is insufficient for re-extracted audio. Check decoded PCM too.
    v4_used = {x.get("wav_path", "") for x in json.load(open(V4_DIR / "v4_all_items.json", encoding="utf-8"))}
    test_m = np.load(AUD_MANIFEST_PATH)
    test_ids = set(test_m["ids"])
    test_clean = {_clean_text(t) for t in test_m["txt"]}
    test_files = {x.split("_arctic_")[-1] for x in test_ids if "_arctic_" in x}

    # 2a. Unpack 500 brand-new DisfluencySpeech (rows 350..1500) + 500 brand-new SLURP (via av/soundfile)
    helper = V5_DIR / "_unpack_fresh_real.py"
    fresh_json = V5_DIR / "v5_fresh_disf_slurp.json"
    if not fresh_json.is_file():
        helper.write_text(
            """import io, json, pathlib, random, wave, numpy as np, pyarrow.parquet as pq
out_dir = pathlib.Path("/home/xfh/o4_agent_pilot/v5_data/fresh_real_wavs")
out_dir.mkdir(parents=True, exist_ok=True)
rng = random.Random(20261226)
items = []

def decode_any(raw_bytes):
    if raw_bytes[:4] == b"RIFF":
        with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
            sr, ch, sw = wf.getframerate(), wf.getnchannels(), wf.getsampwidth()
            frames = wf.readframes(wf.getnframes())
        if sw != 2 or not frames: return None
        y = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
        if ch > 1: y = y.reshape(-1, ch).mean(axis=1)
        return y, sr
    try:
        import soundfile as sf
        data, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=True)
        return data.mean(axis=1), sr
    except Exception:
        pass
    try:
        import av
        with av.open(io.BytesIO(raw_bytes)) as cont:
            st = cont.streams.audio[0]
            res = av.audio.resampler.AudioResampler(format="flt", layout="mono", rate=16000)
            chunks = [rf.to_ndarray().reshape(-1) for f in cont.decode(st) for rf in res.resample(f)]
            chunks.extend(rf.to_ndarray().reshape(-1) for rf in res.resample(None))
            if chunks: return np.concatenate(chunks).astype(np.float32), 16000
    except Exception:
        pass
    return None

def save16(raw_bytes, dst):
    dec = decode_any(raw_bytes)
    if not dec: return False
    y, sr = dec
    if sr != 16000:
        n16 = max(1, int(round(len(y) * 16000.0 / sr)))
        y = np.interp(np.linspace(0, len(y)-1, n16), np.arange(len(y)), y).astype(np.float32)
    y = np.clip(y[:16000*22], -0.95, 0.95)
    if len(y) < 3200: return False
    pcm = (y * 32767.0).astype("<i2")
    with wave.open(str(dst), "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(16000); wf.writeframes(pcm.tobytes())
    return True

# 1. 600 brand-new DisfluencySpeech (strictly from rows 400..1500, unseen in v4!)
dp = pathlib.Path("/mnt/hdd2/Small-audio_encoder/downloads/real_human_speech/disfluency_train-00000-of-00003.parquet")
if dp.is_file():
    t = pq.read_table(dp)
    idxs = list(range(400, len(t)))
    rng.shuffle(idxs)
    cnt = 0
    for i in idxs:
        ta = str(t["transcript_a"][i].as_py() or "").strip()
        tc = str(t["transcript_c"][i].as_py() or "").strip()
        if len(ta.split()) < 6 or not tc: continue
        raw = t["audio"][i].as_py().get("bytes")
        dst = out_dir / f"disf_v5_{cnt:03d}.wav"
        if not raw or not save16(raw, dst): continue
        if cnt % 2 == 0:
            q, ans = "Transcribe the exact spoken words verbatim, including hesitations or repetitions.", ta
        else:
            q, ans = "Listen to this spontaneous speech with hesitations and state the speaker's clean intended meaning.", tc
        items.append(dict(id=f"v5_disf_{cnt:03d}", bucket="V5_fresh_disfluency", lang="en", wav_path=str(dst), user_prompt=q, target=ans, thinking=False, effort="off"))
        cnt += 1
        if cnt >= 600: break

# 2. Up to 500 brand-new SLURP voice commands
sp = pathlib.Path("/mnt/hdd2/Small-audio_encoder/downloads/real_human_speech/slurp_train-00000-of-00006.parquet")
if sp.is_file():
    t = pq.read_table(sp)
    idxs = list(range(len(t)))
    rng.shuffle(idxs)
    seen, cnt = set(), 0
    for i in idxs:
        tr = str(t["transcript"][i].as_py() or "").strip()
        intent = str(t["intent"][i].as_py() or "").strip()
        cam = str(t["cam"][i].as_py() or "").strip()
        if len(tr.split()) < 4 or tr.lower() in seen or not intent: continue
        raw = t["audio"][i].as_py().get("bytes")
        dst = out_dir / f"slurp_v5_{cnt:03d}.wav"
        if not raw or not save16(raw, dst): continue
        seen.add(tr.lower())
        q = "Listen to this real voice command, transcribe it, and identify the user intent and structured call."
        ans = f"Transcript: {tr}\\nIntent: {intent}\\nCall: {cam}"
        items.append(dict(id=f"v5_slurp_{cnt:03d}", bucket="V5_fresh_slurp", lang="en", wav_path=str(dst), user_prompt=q, target=ans, thinking=False, effort="off"))
        cnt += 1
        if cnt >= 500: break

pathlib.Path("/home/xfh/o4_agent_pilot/v5_data/v5_fresh_disf_slurp.json").write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"[v5 fresh real] unpacked {len(items)} items (disf+slurp)")
""",
            encoding="utf-8",
        )
        subprocess.run(["/home/xfh/.venv/bin/python3", str(helper)], check=True)
    # A different filename can point to the identical source clip.
    import hashlib
    import wave
    def sample_digest(path):
        with wave.open(str(path), "rb") as f:
            fmt = (f.getnchannels(), f.getsampwidth(), f.getframerate())
            return fmt, hashlib.sha256(f.readframes(f.getnframes())).digest()
    old_real = {sample_digest(w) for w in v4_used if "/real_human_wavs/" in w}
    for item in json.loads(fresh_json.read_text(encoding="utf-8")):
        digest = sample_digest(item["wav_path"])
        if digest not in old_real:
            old_real.add(digest)
            items.append(item)

    # 2b. ~350 brand-new SpeechFCEval (SmartInteract 440..668 + BFCL_Single 320..469, strictly unseen in v4 & eval!)
    sf_cache = V5_DIR / "v5_fresh_speechfc.json"
    if sf_cache.is_file():
        items.extend(json.loads(sf_cache.read_text(encoding="utf-8")))
    else:
        sf_new = []
        sys_prompt = "You are a helpful voice assistant with tools. Call the appropriate function based on the user's spoken request, or reply directly / ask for clarification if no tool should be called."
        for sub, lo, hi, lang in [
            ("SpeechFC_SmartInteract", 440, 668, "zh"),
            ("SpeechFC_BFCL_Single", 320, 469, "en"),
        ]:
            sd = SF_ROOT / sub
            rows = [json.loads(l) for l in (sd / "metadata.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            seen_utt, deduped = set(), []
            for r in rows:
                utt = (r.get("utterance") or "").strip()
                wp = sd / r["file_name"]
                if not utt or utt in seen_utt or not wp.is_file():
                    continue
                if _wav_duration(wp) <= 15.0:
                    seen_utt.add(utt)
                    deduped.append((r, wp))
            pool = deduped[lo:hi]
            print(f"[v5 fresh SpeechFC] {sub}: {len(pool)} unseen items (idx {lo}..{hi})", flush=True)
            for idx, (r, wp) in enumerate(pool):
                if str(wp) in v4_used:
                    continue
                ftools = fix_schema(json.loads(r["function"]))[:12]
                try:
                    msg = call_qwen4(
                        [
                            {"role": "system", "content": sys_prompt},
                            {"role": "user", "content": f"User spoken transcript: \"{r['utterance']}\"\n(Tool hint: {r['ground_truth']})\nRespond naturally with concise reasoning and tool call if appropriate. Never mention 'hint' or 'transcript'."},
                        ],
                        tools=ftools, effort="low", max_tokens=280, temperature=0.1,
                    )
                    has_rc = bool((msg.get("reasoning_content") or "").strip())
                    tgt = format_qwen4_assistant_target(msg, include_think=has_rc)
                    tgt = re.sub(r"(Tool hint|Reference expected|Ground truth)[^.\n]*[.\n]?", "", tgt, flags=re.I).strip()
                    if tgt.split("</think>")[-1].strip():
                        sf_new.append(dict(
                            id=f"v5_sf_{sub}_{idx:03d}", bucket=f"V5_fresh_{sub}", lang=lang,
                            wav_path=str(wp), sys_prompt=sys_prompt, tools=ftools,
                            user_prompt="", target=tgt, thinking=has_rc, effort="low" if has_rc else "off",
                        ))
                except Exception:
                    continue
        sf_cache.write_text(json.dumps(sf_new, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[v5 fresh SpeechFC] built {len(sf_new)} brand-new items", flush=True)
        items.extend(sf_new)

    # 2c. Brand-new unseen clean_full_items (skipping EVERY wav_path used in v4 & eval!)
    ssd_items = json.load(open("/mnt/ssd2/r9_full/clean_full_items.json", encoding="utf-8"))
    rng = random.Random(20261227)
    unseen_ssd = []
    for x in ssd_items:
        if x.get("split") != "train":
            continue
        wp = x.get("wav_path") or ""
        if not wp or wp in v4_used or not os.path.isfile(wp):
            continue
        tr = (x.get("transcript") or "").strip()
        ans = (x.get("direct_answer") or "").strip()
        if not tr and not ans:
            continue
        if x.get("id") in test_ids or ("_arctic_" in wp and wp.split("_arctic_")[-1].replace(".wav", "") in test_files):
            continue
        if tr and _clean_text(tr) in test_clean:
            continue
        unseen_ssd.append(x)
    rng.shuffle(unseen_ssd)
    need_ssd = max(0, 2000 - len(items))
    for j, x in enumerate(unseen_ssd[:need_ssd]):
        ds = x.get("ds", "")
        tr = (x.get("transcript") or "").strip()
        ans = (x.get("direct_answer") or "").strip()
        q = (x.get("prompt") or "").strip()
        if ds in ("L2Arctic_Err", "L2_ASR", "L2_Long2S"):
            lang, q, tgt = "en", "Transcribe the exact spoken words in this audio verbatim.", (tr or ans)
        elif ds in ("KeSpeech_ASR", "KeSpeech_Long2S"):
            lang, q, tgt = "zh", "请逐字精确转写这段语音内容。", (tr or ans)
        else:
            lang = "en" if ds == "CREMA_Emo" else "zh"
            tgt = ans or tr
            if lang == "zh" and not re.search(r"[\u4e00-\u9fff]", q):
                q = "请判断说话人的情绪或方言口音，并转写原话内容。"
            elif lang == "en" and re.search(r"[\u4e00-\u9fff]", q):
                q = "What emotion does the speaker express, and what did they say?"
        if tgt and len(tgt) <= 400:
            items.append(dict(
                id=f"v5_ssd_{ds}_{j:04d}", bucket=f"V5_fresh_{ds}", lang=lang,
                wav_path=x["wav_path"], user_prompt=q, target=tgt, thinking=False, effort="off",
            ))

    print(f"[v5 antiforget] TOTAL brand-new unseen items={len(items)}", flush=True)
    return items[:2000]


def main():
    V5_DIR.mkdir(parents=True, exist_ok=True)
    print("=== [1/3] Building 2,000 Real FSD50K Sound (1,200) + Music (800) ===", flush=True)
    fsd_items = build_fsd50k_2000()

    print("=== [2/3] Building 2,000 Brand-New Unseen Anti-Forgetting Items ===", flush=True)
    af_items = build_fresh_antiforget_2000()

    all_items = fsd_items + af_items
    (V5_DIR / "v5_all_items.json").write_text(json.dumps(all_items, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[v5] TOTAL={len(all_items)} items breakdown={json.dumps(dict(Counter(x['bucket'] for x in all_items)), indent=2)}", flush=True)

    print("=== [3/3] Caching Frozen audio_tower Pre-Proj Features ([T, 1280] fp16) ===", flush=True)
    extract_audio_tower_cache(all_items, V5_DIR / "o4_v5_tower_preproj.pt")
    print("=== v5 DATA BUILD COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
