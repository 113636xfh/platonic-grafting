"""Package & Hard-Audit the Complete 100%-Fresh v5.1 Dataset + 64K Long-Codex Voice Cache.

DOES NOT START TRAINING — stops cleanly after packaging, auditing, and caching O4 features
so an independent reviewer can inspect every manifest, PCM hash, and bucket before training.
"""

from __future__ import annotations

import glob
import hashlib
import io
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
sys.path.append("/home/xfh/.venv/lib/python3.12/site-packages")
import pyarrow.parquet as pq
import soundfile as sf
from scipy.signal import resample_poly

sys.path.insert(0, "/home/xfh/o4_agent_pilot")
from o4_agent_build_data import OUT_DIR, _write_wav
from o4_v4_build_data import extract_audio_tower_cache
from o4_v5_build_combined import pcm_f32_sha256, validate_sft_target

V51_DIR = OUT_DIR / "v51_data"
MUSIC_WAV_DIR = V51_DIR / "music_wavs"
MUSIC_DL_DIR = Path("/mnt/hdd2/Small-audio_encoder/downloads/music_understanding")

# Case-sensitive! External Audio-Reasoner-CoTA tags are UPPERCASE; Qwen4 native tag is lowercase <think>.
EXT_TAG_RE = re.compile(r"</?(?:THINK|PLANNING|CAPTION|REASONING|SUMMARY|RESPONSE)>")


def norm_16k_sha256(y_16k: np.ndarray) -> str:
    y = np.ascontiguousarray(y_16k.reshape(-1), dtype=np.float32)
    h = hashlib.sha256()
    h.update(f"16000:{len(y)}:".encode())
    h.update(y.tobytes())
    return h.hexdigest()


def build_mmau_and_v4_bans() -> tuple[set[str], set[str], set[str]]:
    """Index float32 PCM hashes of ALL v4 items AND ALL 1,000 MMAU test-mini clips."""
    v4_paths, v4_pcms, mmau_pcms = set(), set(), set()
    v4_p = OUT_DIR / "v4_data/v4_all_items.json"
    if v4_p.is_file():
        for x in json.loads(v4_p.read_text(encoding="utf-8")):
            wp = x.get("wav_path", "")
            if wp:
                v4_paths.add(wp)
                if Path(wp).is_file():
                    try:
                        v4_pcms.add(pcm_f32_sha256(wp))
                    except Exception:
                        pass
    # Index ALL MMAU test-mini clips (normalized to 16k mono float32)
    for sp in sorted(glob.glob("/home/xfh/audio_benchmarks/MMAU/data/test_mini-*.parquet")):
        col = pq.read_table(sp, columns=["audio"], use_threads=False)["audio"]
        for i in range(len(col)):
            raw = col[i].as_py().get("bytes")
            if not raw:
                continue
            try:
                y, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
                y = y.mean(axis=1)
                if sr != 16000:
                    g = math.gcd(sr, 16000)
                    y = resample_poly(y, 16000 // g, sr // g).astype(np.float32)
                mmau_pcms.add(norm_16k_sha256(y))
            except Exception:
                continue
    print(f"[v51 audit] indexed bans: v4_paths={len(v4_paths)} v4_pcms={len(v4_pcms)} mmau_pcms={len(mmau_pcms)}", flush=True)
    return v4_paths, v4_pcms, mmau_pcms


def unpack_musicbench(mmau_pcms: set[str], target_n: int = 800) -> list[dict]:
    """Unpack 800 clean MusicBench fine-grained music QA items (resampled 24k -> 16k exact pitch/BPM!)."""
    MUSIC_WAV_DIR.mkdir(parents=True, exist_ok=True)
    pf = pq.ParquetFile(MUSIC_DL_DIR / "musicbench_choice_part1.parquet")
    rng = random.Random(20261219)
    items = []
    seen_pcm = set()
    skipped_mmau = 0
    skipped_parse = 0

    for rg in range(pf.num_row_groups):
        if len(items) >= target_n:
            break
        t = pf.read_row_group(rg, columns=["audio", "user", "assistant"])
        idxs = list(range(len(t)))
        rng.shuffle(idxs)
        for i in idxs:
            if len(items) >= target_n:
                break
            u_raw = (t["user"][i].as_py() or "").strip()
            a_raw = (t["assistant"][i].as_py() or "").strip()
            # Extract ONLY clean <RESPONSE>...</RESPONSE> body (strip ALL external <THINK>/<PLANNING> tags!)
            m_resp = re.search(r"<RESPONSE>(.*?)</RESPONSE>", a_raw, re.S | re.I)
            if not m_resp:
                skipped_parse += 1
                continue
            resp = EXT_TAG_RE.sub("", m_resp.group(1)).strip()
            m_ans = re.search(r"The answer is\s*([A-D])\b", resp, re.I)
            if not m_ans:
                skipped_parse += 1
                continue
            letter = m_ans.group(1).upper()
            q = re.sub(r"^<audio>\s*", "", u_raw).strip()
            if not q or len(resp) > 700 or EXT_TAG_RE.search(q) or EXT_TAG_RE.search(resp):
                skipped_parse += 1
                continue

            arr = np.asarray(t["audio"][i].as_py(), dtype=np.float32)
            if arr.size < 16000 or not np.isfinite(arr).all():
                continue
            # Resample 24,000 Hz -> 16,000 Hz (exact ratio 2/3, preserving true pitch, chords & BPM!)
            y16 = resample_poly(arr, 2, 3).astype(np.float32)
            ph = norm_16k_sha256(y16)
            if ph in mmau_pcms or ph in seen_pcm:
                skipped_mmau += int(ph in mmau_pcms)
                continue
            seen_pcm.add(ph)

            uid = f"v51_mb_{len(items):04d}"
            wp = MUSIC_WAV_DIR / f"{uid}.wav"
            _write_wav(wp, y16, 16000)

            # 50% single-letter direct MCQ (matches MMAU prompt style), 50% clean explanation
            if len(items) % 2 == 0:
                prompt = f"Listen to the music and answer the multiple-choice question. Reply with ONLY the single option letter (A, B, C, or D).\n{q}"
                tgt = letter
                bkt = "V51_musicbench_mcq_letter"
            else:
                prompt = f"Listen to the music and answer the question concisely with brief musical reasoning.\n{q}"
                tgt = resp
                bkt = "V51_musicbench_mcq_explain"

            items.append(dict(
                id=uid, bucket=bkt, lang="en", wav_path=str(wp),
                user_prompt=prompt, target=tgt, thinking=False, effort="off",
            ))
    print(f"[v51 musicbench] unpacked {len(items)} items (skipped_mmau={skipped_mmau}, skipped_parse={skipped_parse})", flush=True)
    return items


def unpack_musiccaps(mmau_pcms: set[str], seen_music_pcms: set[str], target_n: int = 300) -> list[dict]:
    """Unpack train-only MusicCaps human musician descriptions (is_audioset_eval == False, 48k -> 16k)."""
    MUSIC_WAV_DIR.mkdir(parents=True, exist_ok=True)
    pf = pq.ParquetFile(MUSIC_DL_DIR / "musiccaps_part_0.parquet")
    prompts = [
        "Describe this music clip in detail, including genre, instrumentation, tempo, and mood.",
        "Listen to this musical excerpt and summarize its style, instruments, rhythm, and overall atmosphere.",
    ]
    items = []
    skipped_eval = 0
    for rg in range(pf.num_row_groups):
        if len(items) >= target_n:
            break
        t = pf.read_row_group(rg, columns=["audio", "caption", "is_audioset_eval"])
        for i in range(len(t)):
            if len(items) >= target_n:
                break
            ev_val = t["is_audioset_eval"][i].as_py()
            if (ev_val is True) or (isinstance(ev_val, str) and ev_val.strip().lower() == "true"):
                skipped_eval += 1
                continue
            cap = (t["caption"][i].as_py() or "").strip()
            if len(cap) < 25 or len(cap) > 700 or EXT_TAG_RE.search(cap):
                continue
            raw = t["audio"][i].as_py().get("bytes")
            if not raw:
                continue
            try:
                y, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
                y = y.mean(axis=1)
                if sr != 16000:
                    g = math.gcd(sr, 16000)
                    y = resample_poly(y, 16000 // g, sr // g).astype(np.float32)
            except Exception:
                continue
            if y.size < 16000 or not np.isfinite(y).all():
                continue
            ph = norm_16k_sha256(y)
            if ph in mmau_pcms or ph in seen_music_pcms:
                continue
            seen_music_pcms.add(ph)

            uid = f"v51_mc_{len(items):04d}"
            wp = MUSIC_WAV_DIR / f"{uid}.wav"
            _write_wav(wp, y, 16000)
            items.append(dict(
                id=uid, bucket="V51_musiccaps_desc", lang="en", wav_path=str(wp),
                user_prompt=prompts[len(items) % len(prompts)], target=cap,
                thinking=False, effort="off",
            ))
    print(f"[v51 musiccaps] unpacked {len(items)} train-only items (skipped_audioset_eval={skipped_eval})", flush=True)
    return items


def main():
    V51_DIR.mkdir(parents=True, exist_ok=True)
    v4_paths, v4_pcms, mmau_pcms = build_mmau_and_v4_bans()

    # 1. Unpack genuine fine-grained MusicBench (800) + train-only MusicCaps (~250)
    mb_items = unpack_musicbench(mmau_pcms, target_n=800)
    mb_pcms = {pcm_f32_sha256(x["wav_path"]) for x in mb_items}
    mc_items = unpack_musiccaps(mmau_pcms, mb_pcms, target_n=300)

    # 2. Load Astra-screened v5 base WITHOUT FSD50K Music! (Keep 800 FSD50K Sound + 500 SLURP + 478 Disfluency)
    v5_base = json.loads((OUT_DIR / "v5_data/v5_screened.json").read_text(encoding="utf-8"))
    rng = random.Random(20261219)
    fsd_sound = [x for x in v5_base if x["bucket"] == "V5_fsd_sound"]
    rng.shuffle(fsd_sound)
    fsd_sound = fsd_sound[:800]
    slurp_disf = [x for x in v5_base if x["bucket"] in ("V5_fresh_slurp", "V5_fresh_disfluency")]

    # 3. Load 743 strictly verified Slot-Binding + 237 fresh SpeechFC + 387 fresh Non-Music Extras (L2/Dia/Emo/Safety/Disambig/Noise)
    slot_items = json.loads((OUT_DIR / "v5_data/v5_slot_binding_items.json").read_text(encoding="utf-8"))
    sf_items = json.loads((OUT_DIR / "v5_data/v5_fresh_speechfc_strict.json").read_text(encoding="utf-8"))
    extra_items = json.loads((V51_DIR / "v51_fresh_nonmusic_extras.json").read_text(encoding="utf-8"))

    raw_all = mb_items + mc_items + fsd_sound + slurp_disf + slot_items + sf_items + extra_items

    # 4. Hard Pre-Train Audit Gate (zero v4 PCM overlap, zero MMAU overlap, zero malformed targets, zero external tags!)
    final_items = []
    seen_exact_pair = set()  # (pcm_sha, user_prompt, has_tools) allows intentional command+disambig pair while blocking duplicates!
    unique_pcms = set()
    rejected = Counter()
    for x in raw_all:
        wp = x.get("wav_path", "")
        if not wp or not Path(wp).is_file():
            rejected["missing_wav"] += 1
            continue
        if wp in v4_paths:
            rejected["v4_path_overlap"] += 1
            continue
        tgt = (x.get("target") or "").strip()
        if EXT_TAG_RE.search(tgt) or EXT_TAG_RE.search(x.get("user_prompt", "")):
            rejected["external_tag_leak"] += 1
            continue
        err = validate_sft_target(tgt, bool(x.get("thinking", False)))
        if err:
            rejected[err] += 1
            continue
        ph = pcm_f32_sha256(wp)
        if ph in v4_pcms:
            rejected["v4_pcm_overlap"] += 1
            continue
        if ph in mmau_pcms:
            rejected["mmau_pcm_overlap"] += 1
            continue
        pair_key = (ph, (x.get("user_prompt") or "").strip(), bool(x.get("tools")))
        if pair_key in seen_exact_pair:
            rejected["dup_pcm_task"] += 1
            continue
        seen_exact_pair.add(pair_key)
        unique_pcms.add(ph)
        final_items.append(x)

    audit = {
        "total_final": len(final_items),
        "unique_pcms": len(unique_pcms),
        "v4_pcm_overlap": rejected.get("v4_pcm_overlap", 0),
        "mmau_pcm_overlap": rejected.get("mmau_pcm_overlap", 0),
        "rejected": dict(rejected),
        "buckets": dict(Counter(x["bucket"] for x in final_items)),
        "thinking": dict(Counter(str(bool(x.get("thinking", False))) for x in final_items)),
        "has_tools": dict(Counter(str(bool(x.get("tools"))) for x in final_items)),
        "lang": dict(Counter(x.get("lang", "unknown") for x in final_items)),
    }

    (V51_DIR / "v51_all_items.json").write_text(json.dumps(final_items, ensure_ascii=False, indent=2), encoding="utf-8")
    (V51_DIR / "v51_audit_report.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== V5.1 COMPLETE AUDIT REPORT ===", flush=True)
    print(json.dumps(audit, indent=2, ensure_ascii=False), flush=True)

    # 5. Extract O4 audio_tower pre-proj cache for ALL v5.1 items + all 60 55K-58K Codex voice WAVs!
    long_trajs = json.loads((V51_DIR / "v51_long_codex_trajs_with_wavs.json").read_text(encoding="utf-8"))
    long_wav_items = [
        {"wav_path": ev["wav_path"]}
        for tr in long_trajs
        for ev in tr["events"]
        if ev["role"] == "user" and ev.get("is_voice") and ev.get("wav_path")
    ]
    print(f"[v51 cache] extracting O4 tower features for {len(final_items)} Stage-A items + {len(long_wav_items)} 64K-Codex voice clips...", flush=True)
    extract_audio_tower_cache(final_items + long_wav_items, V51_DIR / "o4_v51_tower_preproj.pt")
    print("[v51 package] COMPLETE! Stopping cleanly for external audit (NO training started).", flush=True)


if __name__ == "__main__":
    main()
