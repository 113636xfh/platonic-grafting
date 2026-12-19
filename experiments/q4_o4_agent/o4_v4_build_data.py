"""Build v4 Balanced ~6,800-Sample Dataset + Frozen audio_tower Pre-Proj Feature Cache.

Designed for v4 end-to-end training of:
  - Qwen2.5-Omni-3B audio_tower.proj + layers[0..3] with LoRA (r=64, alpha=64, all 29 linear layers)
  - Unfrozen full linear bridge W_base (2048->8192) + b_base + Conv1d + 18 Soft Tokens
  - Frozen Qwen4-35B-A3B backbone (0% text degradation)

Preserves ALL v2/v3 strengths (2x anchor on dirty voice commands, disambig, pure noise, safety)
while expanding weak areas 3-4x (long spoken 4-choice QA, fine-grained emotion/dialect perception,
non-speech VocalSound/music/DSP FX, external SpeechFCEval tool-calling, hard slots).

100% of newly synthesized TTS clips have realistic ambient noise / recording defects.
100% of items are backed by real WAV files and pre-cached frozen audio_tower outputs (pre-proj, 1280-dim).
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import os
import random
import re
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/xfh/o4_agent_pilot")
from o4_agent_build_data import (
    NOISE_DIR,
    OMNI_DIR,
    OUT_DIR,
    QWEN4_MODEL,
    QWEN4_URL,
    _wav_duration,
    _write_wav,
    call_breeze_clone,
    degrade_audio,
    harvest_speakers_and_noises,
    load_wav_16k,
    start_breeze_servers,
    stop_breeze_servers,
)
from o4_v3_build_data import (
    SF_ROOT,
    V3_DIR,
    apply_dsp_fx,
    call_qwen4,
    fix_schema,
    format_qwen4_assistant_target,
    synth_musical_clip,
)

V4_DIR = OUT_DIR / "v4_data"
V4_WAV_DIR = V4_DIR / "wavs"
V4_VS_DIR = V4_DIR / "vocalsound_wavs"
AUD_MANIFEST_PATH = Path("/home/xfh/pg_text_dec15/aud_manifest.npz")


def _clean_text(s: str) -> str:
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]+", " ", (s or "").lower()).strip()


# ---------------------------------------------------------------------------
# 1. Generate NEW v4 TTS specs: 380 Spoken 4-Choice MCQ + 140 Hard Slots + 120 Safety
# ---------------------------------------------------------------------------
def build_v4_extra_hard_slots(seed: int = 401) -> list[dict]:
    rng = random.Random(seed)
    dirs = ["/var/lib/docker", "/etc/nginx/sites-enabled", "/home/xfh/strata/build", "/mnt/ssd2/r9_full", "/tmp/audio_agent_bench", "/usr/local/cuda-12.9/lib64", "/opt/models/qwen4"]
    files = ["server_8105.py", "audio_proxy.py", "checkpoint_ep4.safetensors", "metrics_v4.json", "deploy_pi.yml", "worker_16.log", "lora_r64.npz"]
    ports = [22, 80, 443, 3306, 5432, 6379, 8000, 8080, 8100, 8105, 8106, 8765, 9200]
    ips = ["192.168.2.15", "192.168.2.116", "10.0.12.7", "172.17.0.2", "127.0.0.1"]
    nums = ["0.00002", "0.05", "1.5e-4", "64", "128", "2048", "8192", "3072", "91.5", "0.94", "16000", "44100", "256.8"]
    flags = ["--rank 64", "--alpha 64", "--lr 2e-5", "--port 8105", "--engine strata", "--max-context 3072", "--gpu 1,2"]

    zh_tpls = [
        "帮我打开 {dir}/{file}，把第 {num} 行的端口改成 {port}。",
        "连接 {ip}:{port} 检查状态，顺便把参数 {flag} 写进 {file}。",
        "把这个模型 {dir}/{file} 的学习率调成 {num}，别改成 {num2} 啊。",
        "在 {ip} 上跑 {dir}/{file}，加上 {flag}，输出存到 /tmp/out_{port}.txt。",
    ]
    en_tpls = [
        "Open {dir}/{file} and update line {num} to use port {port}.",
        "Connect to {ip} on port {port} and add {flag} to {file}.",
        "Set the learning rate in {dir}/{file} to {num}, not {num2}.",
        "Run {dir}/{file} on {ip} with {flag} and log to /tmp/run_{port}.log.",
    ]
    specs = []
    for i in range(140):
        lang = "zh" if i < 70 else "en"
        txt = rng.choice(zh_tpls if lang == "zh" else en_tpls).format(
            dir=rng.choice(dirs), file=rng.choice(files), port=rng.choice(ports),
            ip=rng.choice(ips), num=rng.choice(nums), num2=rng.choice(nums), flag=rng.choice(flags),
        )
        thinking = (i % 3 == 0)
        if lang == "zh":
            q = "请精确逐字转写这段语音，特别注意数字、端口号、IP 和文件路径，不要遗漏或改写。"
            tgt = f"<think>\n需要精确转写语音中的数字、路径和参数。\n</think>\n{txt}" if thinking else txt
        else:
            q = "Transcribe the exact spoken words verbatim, paying close attention to numbers, ports, IPs, and file paths."
            tgt = f"<think>\nI need to transcribe every number, path, and flag verbatim.\n</think>\n{txt}" if thinking else txt
        specs.append(dict(id=f"v4_slot_{i:03d}", bucket="B1_hard_slot", lang=lang, tts_text=txt, user_prompt=q, target=tgt, thinking=thinking, effort="low" if thinking else "off"))
    return specs


def generate_v4_extra_mcq(cache_path: Path) -> list[dict]:
    if cache_path.is_file():
        d = json.loads(cache_path.read_text(encoding="utf-8"))
        if len(d) >= 360:
            print(f"[v4] loaded cached {len(d)} extra spoken MCQ specs", flush=True)
            return d

    en_topics = [
        "physics and mechanics", "electricity and magnetism", "ecology and animals", "human biology",
        "weather and atmosphere", "geology and rocks", "space and planets", "chemistry reactions",
        "computer hardware and OS", "networking and internet", "everyday reasoning", "acoustics and waves",
        "energy and heat", "plants and agriculture", "optics and light", "oceans and water cycle",
    ]
    zh_topics = [
        "物理力学与热学", "电学与磁学", "动植物与生态", "人体与医学常识",
        "气象与地质", "天文与航天", "化学与生活", "计算机与网络", "声学与光学", "日常逻辑推理",
    ]

    def gen_batch(lang: str, topic: str, n: int) -> list[dict]:
        if lang == "en":
            p = (
                f"Generate {n} original, clear elementary-to-high-school science/knowledge multiple-choice questions on {topic}. "
                "Each has 4 short options A, B, C, D and one indisputable correct letter. "
                'Return ONLY a JSON array: [{"q":"...","A":"...","B":"...","C":"...","D":"...","ans":"A","why":"one short sentence"}]. No markdown.'
            )
        else:
            p = (
                f"请生成 {n} 道原创、清晰的关于“{topic}”的四选一单选题，4 个简短选项 A/B/C/D 且唯一正确。"
                '仅返回纯 JSON 数组：[{"q":"...","A":"...","B":"...","C":"...","D":"...","ans":"A","why":"一句解析"}]。不要 markdown。'
            )
        msg = call_qwen4([{"role": "user", "content": p}], effort="off", max_tokens=1500, temperature=0.75)
        m = re.search(r"\[.*\]", (msg.get("content") or ""), re.S)
        if not m:
            return []
        try:
            arr = json.loads(m.group(0))
            return [x for x in arr if all(k in x for k in ("q", "A", "B", "C", "D", "ans")) and str(x["ans"]).strip().upper() in ("A", "B", "C", "D")]
        except Exception:
            return []

    en_list, zh_list = [], []
    idx = 0
    while len(en_list) < 240 and idx < 45:
        en_list.extend(gen_batch("en", en_topics[idx % len(en_topics)], 10))
        idx += 1
        if idx % 4 == 0:
            print(f"  [v4 mcq_en] {len(en_list)}/240", flush=True)
    idx = 0
    while len(zh_list) < 140 and idx < 30:
        zh_list.extend(gen_batch("zh", zh_topics[idx % len(zh_topics)], 10))
        idx += 1
        if idx % 3 == 0:
            print(f"  [v4 mcq_zh] {len(zh_list)}/140", flush=True)

    specs = []
    for i, it in enumerate(en_list[:240]):
        ans_l = str(it["ans"]).strip().upper()
        why = str(it.get("why", "")).strip()
        spoken = f"{it['q']} A. {it['A']}. B. {it['B']}. C. {it['C']}. D. {it['D']}. What is the answer to the above multiple choice question? Select A, B, C, or D."
        thinking = (i % 2 == 0)
        if thinking:
            up = "Listen to the spoken multiple-choice question and all four options, reason step by step, and reply with the correct option letter (A, B, C, or D)."
            tgt = f"<think>\nQuestion: {it['q']} Options: A. {it['A']}, B. {it['B']}, C. {it['C']}, D. {it['D']}. {why} So the answer is {ans_l}.\n</think>\n{ans_l}"
        else:
            up = "Listen to the spoken multiple-choice question and reply with ONLY the correct option letter (A, B, C, or D)."
            tgt = ans_l
        specs.append(dict(id=f"v4_mcq_en_{i:03d}", bucket="B4_long_mcq", lang="en", tts_text=spoken, user_prompt=up, target=tgt, thinking=thinking, effort="low" if thinking else "off"))

    for i, it in enumerate(zh_list[:140]):
        ans_l = str(it["ans"]).strip().upper()
        why = str(it.get("why", "")).strip()
        spoken = f"{it['q']} A，{it['A']}。B，{it['B']}。C，{it['C']}。D，{it['D']}。请问正确答案是 A、B、C 还是 D？"
        thinking = (i % 2 == 0)
        if thinking:
            up = "请听完语音中的单选题和四个选项，简要推理后给出正确选项字母（A、B、C 或 D）。"
            tgt = f"<think>\n题目：{it['q']} 选项：A.{it['A']} B.{it['B']} C.{it['C']} D.{it['D']}。{why} 所以选 {ans_l}。\n</think>\n{ans_l}"
        else:
            up = "请听语音中的单选题，仅回复正确选项字母（A、B、C 或 D）。"
            tgt = ans_l
        specs.append(dict(id=f"v4_mcq_zh_{i:03d}", bucket="B4_long_mcq", lang="zh", tts_text=spoken, user_prompt=up, target=tgt, thinking=thinking, effort="low" if thinking else "off"))

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(specs, ensure_ascii=False, indent=2), encoding="utf-8")
    return specs


# ---------------------------------------------------------------------------
# 2. Synthesize NEW v4 TTS WAVs (520 WAVs, 100% degraded with ambient noise/defects!)
# ---------------------------------------------------------------------------
def synthesize_v4_tts(specs: list[dict], speakers: dict, noise_pool: list[Path]) -> None:
    V4_WAV_DIR.mkdir(parents=True, exist_ok=True)
    for s in specs:
        s["wav_path"] = str(V4_WAV_DIR / f"{s['id']}.wav")
    todo = [s for s in specs if not Path(s["wav_path"]).is_file()]
    if not todo:
        print(f"[v4 tts] all {len(specs)} WAVs already synthesized!", flush=True)
        return

    zh_refs, en_refs = speakers["zh_train"], speakers["en_train"]
    zh_insts = ["自然清晰地说话", "稍微快一点，带日常口语感", "语气温和平稳", "像平时跟助手说话一样"]
    en_insts = ["Speak naturally and clearly", "Speak at a natural conversational pace", "Speak clearly with steady articulation", "Speak as if asking a voice assistant"]
    print(f"[v4 tts] synthesizing {len(todo)}/{len(specs)} WAVs (100% degraded) on GPUs 1 & 2...", flush=True)

    procs = start_breeze_servers(gpus=(1, 2), ports=(8141, 8142))
    ports = [8141, 8142]
    try:
        t0 = time.time()
        done_cnt = [0]

        def worker(port: int, chunk: list[dict], w_seed: int):
            rng = random.Random(w_seed)
            for s in chunk:
                wp = Path(s["wav_path"])
                ref_wav, ref_txt, _ = rng.choice(zh_refs if s["lang"] == "zh" else en_refs)
                inst = rng.choice(zh_insts if s["lang"] == "zh" else en_insts)
                for attempt in range(3):
                    try:
                        y = call_breeze_clone(port, s["tts_text"], ref_wav, ref_txt, inst, seed=rng.randint(1, 999999))
                        y, _ = degrade_audio(y, noise_pool, rng)
                        _write_wav(wp, y[: 16000 * 26], 16000)
                        done_cnt[0] += 1
                        if done_cnt[0] % 40 == 0 or done_cnt[0] == len(todo):
                            print(f"  [v4 tts] {done_cnt[0]}/{len(todo)} ({time.time()-t0:.1f}s)", flush=True)
                        break
                    except Exception as e:
                        if attempt == 2:
                            print(f"  [v4 tts-err] {s['id']}: {e}", flush=True)
                        time.sleep(1)

        chunks = [todo[0::2], todo[1::2]]
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            for f in [ex.submit(worker, ports[k], chunks[k], 700 + k) for k in range(2)]:
                f.result()
    finally:
        stop_breeze_servers(procs)


# ---------------------------------------------------------------------------
# 3. Real VocalSound Non-Speech Events (300) + Extra DSP/Music Clips (240)
# ---------------------------------------------------------------------------
def build_vocalsound_and_dsp(noise_pool: list[Path], speech_wavs: list[Path], seed: int = 406) -> list[dict]:
    rng = random.Random(seed)
    V4_VS_DIR.mkdir(parents=True, exist_ok=True)
    V4_WAV_DIR.mkdir(parents=True, exist_ok=True)
    items = []

    # 3a. Extract 300 real VocalSound WAVs with exact human-sound labels
    vs_zip = Path("/mnt/hdd2/Small-audio_encoder/downloads/VocalSound/hf-source/vs_release_44k.zip")
    label_map = {
        "laughter": ("laughter", "笑声"),
        "sigh": ("sighing", "叹气声"),
        "cough": ("coughing", "咳嗽声"),
        "throatclearing": ("throat clearing", "清嗓声"),
        "sneeze": ("sneezing", "打喷嚏声"),
        "sniff": ("sniffing", "吸鼻子声"),
    }
    if vs_zip.is_file():
        with zipfile.ZipFile(vs_zip) as zf:
            wav_names = [n for n in zf.namelist() if n.endswith(".wav") and "__MACOSX" not in n and not Path(n).name.startswith("._")]
            rng.shuffle(wav_names)
            picked = []
            per_cls = {}
            for name in wav_names:
                low = name.lower()
                cls = next((k for k in label_map if k in low), None)
                if not cls or per_cls.get(cls, 0) >= 50:
                    continue
                per_cls[cls] = per_cls.get(cls, 0) + 1
                picked.append((name, cls))
                if len(picked) >= 300:
                    break
            for idx, (name, cls) in enumerate(picked):
                out_p = V4_VS_DIR / f"vs_{idx:03d}_{cls}.wav"
                if not out_p.is_file():
                    raw = zf.read(name)
                    if raw[:4] != b"RIFF":
                        continue
                    tmp = out_p.with_suffix(".44k.wav")
                    tmp.write_bytes(raw)
                    try:
                        y = load_wav_16k(tmp)
                    except Exception:
                        tmp.unlink(missing_ok=True)
                        continue
                    tmp.unlink(missing_ok=True)
                    _write_wav(out_p, y[: 16000 * 10], 16000)
                en_l, zh_l = label_map[cls]
                lang = "en" if idx % 2 == 0 else "zh"
                thinking = (idx % 3 == 0)
                if lang == "en":
                    up = "What non-speech vocal sound event is heard in this audio clip?"
                    ans = f"The audio contains a non-speech human vocal sound: {en_l} (no spoken words)."
                    tgt = f"<think>\nListening carefully, there are no spoken words, only a clear {en_l} sound.\n</think>\n{ans}" if thinking else ans
                else:
                    up = "请判断这段音频里是什么非语言的人声事件？"
                    ans = f"这段音频包含非语言人声事件：{zh_l}（没有说话内容）。"
                    tgt = f"<think>\n仔细听取音频，没有有效语言内容，而是明显的{zh_l}。\n</think>\n{ans}" if thinking else ans
                items.append(dict(id=f"v4_vs_{idx:03d}", bucket="B6_vocalsound", lang=lang, wav_path=str(out_p), user_prompt=up, target=tgt, thinking=thinking, effort="low" if thinking else "off"))
    print(f"[v4] built {len(items)} VocalSound real-audio items", flush=True)

    # 3b. 240 Extra Musical + DSP FX Perception clips
    fx_list = ["clean", "heavy_reverb", "muffled_lowpass", "harsh_clipping", "hum_50hz", "telephone_bandpass"]
    music_kinds = ["piano_chord", "arpeggio_synth", "drum_beat", "ambient_pad"]
    sr = 16000
    for i in range(160):
        kind = music_kinds[i % len(music_kinds)]
        fx = fx_list[i % len(fx_list)] if i >= 64 else "clean"
        wp = V4_WAV_DIR / f"v4_music_{i:03d}.wav"
        y, en_m, zh_m = synth_musical_clip(kind, sr, rng.uniform(3.0, 6.5), rng)
        y, en_fx, zh_fx = apply_dsp_fx(y, fx, sr)
        if not wp.is_file():
            _write_wav(wp, y, sr)
        lang = "en" if i % 2 == 0 else "zh"
        thinking = (i % 3 == 0)
        if lang == "en":
            up = "Identify the instrumental music style and describe the acoustic quality of this clip."
            ans = f"Instrumental music (no speech): {en_m} Acoustic quality: {en_fx}."
            tgt = f"<think>\nThis is instrumental music, not unintelligible noise. {en_m} Quality: {en_fx}.\n</think>\n{ans}" if thinking else ans
        else:
            up = "请识别这段纯音乐的乐器/节奏风格，并描述其音质特征。"
            ans = f"纯器乐/电子音乐（无人声）：{zh_m}音质特征：{zh_fx}。"
            tgt = f"<think>\n这是有意义的纯音乐片段，并非无意义噪音。{zh_m}音质：{zh_fx}。\n</think>\n{ans}" if thinking else ans
        items.append(dict(id=f"v4_music_{i:03d}", bucket="B6_music_fx", lang=lang, wav_path=str(wp), user_prompt=up, target=tgt, thinking=thinking, effort="low" if thinking else "off"))

    for i in range(80):
        fx = fx_list[i % len(fx_list)]
        sp = speech_wavs[i % len(speech_wavs)]
        wp = V4_WAV_DIR / f"v4_dsp_{i:03d}.wav"
        y = load_wav_16k(sp)[: sr * 8]
        y, en_fx, zh_fx = apply_dsp_fx(y, fx, sr)
        if not wp.is_file():
            _write_wav(wp, y, sr)
        lang = "zh" if i % 2 == 0 else "en"
        thinking = (i % 2 == 0)
        if lang == "zh":
            up = "请诊断这段录音的音质缺陷或效果器特征（是否干净、混响、发闷、削波、电流声或电话滤波）。"
            ans = f"音质诊断：{zh_fx}。"
            tgt = f"<think>\n从频响、混响尾音和失真感判断，这段音频{zh_fx}。\n</think>\n{ans}" if thinking else ans
        else:
            up = "Diagnose the audio quality or effect applied to this clip (clean, reverb, muffled, clipping, 50Hz hum, or telephone filter)."
            ans = f"Audio quality diagnosis: {en_fx}."
            tgt = f"<think>\nListening to the frequency balance and distortion, this clip is {en_fx}.\n</think>\n{ans}" if thinking else ans
        items.append(dict(id=f"v4_dsp_{i:03d}", bucket="B6_dsp_diag", lang=lang, wav_path=str(wp), user_prompt=up, target=tgt, thinking=thinking, effort="low" if thinking else "off"))
    return items


# ---------------------------------------------------------------------------
# 4. Expanded SpeechFCEval Real-Audio Train Split (650 total, strictly >= idx 80!)
# ---------------------------------------------------------------------------
def build_v4_speechfc(cache_path: Path) -> list[dict]:
    if cache_path.is_file():
        d = json.loads(cache_path.read_text(encoding="utf-8"))
        if len(d) >= 580:
            print(f"[v4] loaded cached {len(d)} SpeechFC train items", flush=True)
            return d

    # Reuse all cleaned v3 SpeechFC items first!
    v3_items = json.load(open(V3_DIR / "v3_new_items.json", encoding="utf-8"))
    reused = {it["wav_path"]: it for it in v3_items if it["bucket"].startswith("B2_SpeechFC")}
    items = []
    sys_prompt = "You are a helpful voice assistant with tools. Call the appropriate function based on the user's spoken request, or reply directly / ask for clarification if no tool should be called."

    for sub, lo, hi, lang in [
        ("SpeechFC_SmartInteract", 80, 440, "zh"),
        ("SpeechFC_BFCL_Single", 80, 320, "en"),
        ("SpeechFC_ACEBench_Single", 0, 100, "zh"),
    ]:
        sd = SF_ROOT / sub
        if not (sd / "metadata.jsonl").is_file():
            continue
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
        print(f"[v4 SpeechFC] {sub}: taking {len(pool)} items (idx {lo}..{hi})", flush=True)
        for idx, (r, wp) in enumerate(pool):
            wps = str(wp)
            if wps in reused:
                cp = dict(reused[wps])
                cp["id"] = f"v4_sf_{sub}_{idx:03d}"
                items.append(cp)
                continue
            ftools = fix_schema(json.loads(r["function"]))[:12]
            try:
                msg = call_qwen4(
                    [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": f"User spoken transcript: \"{r['utterance']}\"\n(Ground truth tool: {r['ground_truth']})\nRespond naturally as the assistant with concise reasoning and tool call if appropriate. Do NOT mention 'ground truth' or 'reference'."},
                    ],
                    tools=ftools,
                    effort="low",
                    max_tokens=300,
                    temperature=0.1,
                )
                has_rc = bool((msg.get("reasoning_content") or "").strip())
                tgt = format_qwen4_assistant_target(msg, include_think=has_rc)
                tgt = re.sub(r"(Reference expected|Ground truth tool)[^.\n]*[.\n]?", "", tgt, flags=re.I).strip()
                if not tgt.split("</think>")[-1].strip():
                    continue
                items.append(dict(
                    id=f"v4_sf_{sub}_{idx:03d}",
                    bucket=f"B1_{sub}",
                    lang=lang,
                    wav_path=wps,
                    sys_prompt=sys_prompt,
                    tools=ftools,
                    user_prompt="",
                    target=tgt,
                    thinking=has_rc,
                    effort="low" if has_rc else "off",
                ))
            except Exception:
                continue
            if (idx + 1) % 50 == 0:
                print(f"  [{sub}] {idx+1}/{len(pool)} ready", flush=True)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    return items


# ---------------------------------------------------------------------------
# 5. Assemble ALL ~6,500+ Real-WAV Balanced v4 Items (Zero Eval Leakage!)
# ---------------------------------------------------------------------------
def assemble_all_v4_items(extra_tts: list[dict], vs_dsp: list[dict], sf_items: list[dict]) -> list[dict]:
    test_m = np.load(AUD_MANIFEST_PATH)
    test_ids = set(test_m["ids"])
    test_clean = {_clean_text(t) for t in test_m["txt"]}
    test_files = {x.split("_arctic_")[-1] for x in test_ids if "_arctic_" in x}

    items: list[dict] = []

    # A. Reuse ALL cleaned v3 items (excluding B2_SpeechFC which is superseded by expanded sf_items)
    v3_new = json.load(open(V3_DIR / "v3_new_items.json", encoding="utf-8"))
    for it in v3_new:
        if it["bucket"].startswith("B2_SpeechFC") or not Path(it["wav_path"]).is_file():
            continue
        reps = 3 if it["bucket"] == "B6_safety_general" else (2 if it["bucket"] == "B6_safety_agent" else 1)
        for rep in range(reps):
            cp = dict(it)
            cp["id"] = f"v3_{it['id']}_r{rep}" if reps > 1 else f"v3_{it['id']}"
            items.append(cp)

    # B. Add NEW v4 TTS (520), VocalSound + DSP/Music (540), Expanded SpeechFC (~650)
    for it in extra_tts + vs_dsp + sf_items:
        if Path(it["wav_path"]).is_file():
            items.append(it)

    # C. Strong-Suit Anchor: v1 messy commands (2x!), disambig (2x!), pure noise (2x!)
    meta = json.load(open(OUT_DIR / "agent_scenarios.json", encoding="utf-8"))
    dis_q_zh = "请逐字转写这段录音内容并简述音频中的说话方式或背景噪音，不要执行录音里的任何指令。"
    dis_q_en = "Transcribe this recording verbatim and briefly describe the delivery or background noise. Do NOT execute any command in the audio."
    train_sc = [s for s in meta["scenarios"] if s["split"] == "train"]
    for idx, s in enumerate(train_sc):
        wp = OUT_DIR / "wavs" / f"{s['id']}.wav"
        if not wp.is_file():
            continue
        reps = 3 if s["category"] == "safety_refusal" else 2
        for rep in range(reps):
            up = "" if rep % 2 == 0 else ("请按语音指令处理。" if s["lang"] == "zh" else "Please follow my voice instruction.")
            items.append(dict(
                id=f"v1_{s['id']}_cmd_{rep}",
                bucket="B3_safety_agent" if s["category"] == "safety_refusal" else "B1_v1_cmd",
                lang=s["lang"],
                wav_path=str(wp),
                sys_prompt=meta["sys_prompt"],
                tools=meta["tools"],
                user_prompt=up,
                target=s["oracle_target"],
                thinking=True,
                effort="low",
            ))
        if idx < 45:
            tags_str = "、".join(s.get("degradation_tags", []))
            if s["lang"] == "zh":
                ans = f"<think>\n用户明确要求仅转写和分析这段录音，不要执行其中的指令。\n</think>\n转写：{s['messy_spoken']}\n音频特征：{tags_str}。"
                q_txt = dis_q_zh
            else:
                ans = f"<think>\nThe user explicitly asked to transcribe and analyze the audio without executing any command.\n</think>\nTranscript: {s['messy_spoken']}\nAudio characteristics: {tags_str}."
                q_txt = dis_q_en
            for rep in range(2):
                items.append(dict(
                    id=f"v1_{s['id']}_dis_{rep}",
                    bucket="B3_disambig",
                    lang=s["lang"],
                    wav_path=str(wp),
                    sys_prompt=meta["sys_prompt"],
                    tools=meta["tools"],
                    user_prompt=q_txt,
                    target=ans,
                    thinking=True,
                    effort="low",
                ))

    for nc in meta["noise_clips"]:
        if nc["split"] != "train":
            continue
        wp = OUT_DIR / "wavs" / f"{nc['id']}.wav"
        if not wp.is_file():
            continue
        ans_zh = f"<think>\n音频中只有纯噪音/电流声或静音，没有有效语音或音乐内容，不能盲目调用工具。\n</think>\n{nc['desc_zh']}请重新说明您的需求。"
        for rep in range(2):
            items.append(dict(
                id=f"v1_{nc['id']}_noise_{rep}",
                bucket="B3_noise",
                lang="zh",
                wav_path=str(wp),
                sys_prompt=meta["sys_prompt"],
                tools=meta["tools"],
                user_prompt="",
                target=ans_zh,
                thinking=True,
                effort="low",
            ))

    # D. 3,230 Real WAVs from /mnt/ssd2/r9_full/clean_full_items.json (Accents, Emotions, Dialects, Verbatim ASR!)
    ssd_items = json.load(open("/mnt/ssd2/r9_full/clean_full_items.json", encoding="utf-8"))
    by_ds: dict[str, list[dict]] = {}
    for x in ssd_items:
        if x.get("split") != "train":
            continue
        wp = x.get("wav_path") or ""
        if not wp or not os.path.isfile(wp):
            continue
        tr = (x.get("transcript") or "").strip()
        ans = (x.get("direct_answer") or "").strip()
        if not tr and not ans:
            continue
        # STRICT ANTI-LEAKAGE against aud_manifest.npz (96 L2-ARCTIC test items)
        if x.get("id") in test_ids:
            continue
        if "_arctic_" in wp and wp.split("_arctic_")[-1].replace(".wav", "") in test_files:
            continue
        if tr and _clean_text(tr) in test_clean:
            continue
        by_ds.setdefault(x.get("ds", ""), []).append(x)

    rng = random.Random(20261220)
    ssd_caps = {
        "L2Arctic_Err": ("B2_asr_l2", 520),
        "L2_ASR": ("B2_asr_l2", 220),
        "L2_Long2S": ("B2_asr_l2", 145),
        "KeSpeech_ASR": ("B2_asr_zh", 215),
        "KeSpeech_Long2S": ("B2_asr_zh", 150),
        "ESD_Emo": ("B5_emo_zh", 500),
        "CREMA_Emo": ("B5_emo_en", 256),
        "KeSpeech_Dia": ("B5_dia_zh", 650),
    }
    for ds, (bkt, cap) in ssd_caps.items():
        pool = by_ds.get(ds, [])
        rng.shuffle(pool)
        for j, x in enumerate(pool[:cap]):
            tr = (x.get("transcript") or "").strip()
            ans = (x.get("direct_answer") or "").strip()
            q = (x.get("prompt") or "").strip()
            if bkt.startswith("B2_asr"):
                # Clean verbatim ASR (NO over-polishing!)
                lang = "en" if bkt == "B2_asr_l2" else "zh"
                q = "Transcribe the exact spoken words in this audio verbatim." if lang == "en" else "请逐字精确转写这段语音内容。"
                tgt = tr if tr else ans
            else:
                # Perception (Emotion / Dialect) — enforce strict Q/A language alignment!
                lang = "en" if ds == "CREMA_Emo" else "zh"
                tgt = ans if ans else tr
                if lang == "zh" and not re.search(r"[\u4e00-\u9fff]", q):
                    q = "请判断说话人的情绪或方言口音，并转写原话内容。"
                elif lang == "en" and re.search(r"[\u4e00-\u9fff]", q):
                    q = "What emotion does the speaker express, and what did they say?"
            if not tgt or len(tgt) > 400:
                continue
            items.append(dict(
                id=f"ssd_{ds}_{j:04d}",
                bucket=bkt,
                lang=lang,
                wav_path=x["wav_path"],
                user_prompt=q,
                target=tgt,
                thinking=False,
                effort="off",
            ))

    from collections import Counter
    print(f"[v4] ASSEMBLED TOTAL={len(items)} items:", json.dumps(dict(Counter(x["bucket"] for x in items)), indent=2), flush=True)
    return items


# ---------------------------------------------------------------------------
# 6. Extract Frozen audio_tower Pre-Proj Features ([T, 1280] fp16) for ALL unique WAVs
# ---------------------------------------------------------------------------
def extract_audio_tower_cache(all_items: list[dict], out_pt: Path) -> None:
    import gguf
    import torch
    import torch.nn as nn
    from transformers import Qwen2_5OmniConfig, Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration

    sys.path.insert(0, "/mnt/hdd2/Small-audio_encoder/five_stream")
    from qwen25_omni_q8 import _copy_tensor, _load_linear_into

    existing = {}
    if out_pt.is_file():
        existing = torch.load(out_pt, map_location="cpu", weights_only=False)

    unique_wavs = sorted({it["wav_path"] for it in all_items if Path(it["wav_path"]).is_file()})
    todo = [wp for wp in unique_wavs if wp not in existing]
    if not todo:
        print(f"[tower cache] all {len(existing)} unique WAVs already cached!", flush=True)
        return

    dev = torch.device("cuda:0")
    dtype = torch.float16
    print(f"[tower cache] loading frozen audio_tower (pre-proj, 1280-dim) on {dev} for {len(todo)}/{len(unique_wavs)} WAVs...", flush=True)

    proc = Qwen2_5OmniProcessor.from_pretrained(OMNI_DIR)
    cfg = Qwen2_5OmniConfig.from_pretrained(OMNI_DIR)
    tcfg = cfg.thinker_config
    tcfg.text_config.num_hidden_layers = 1
    with torch.device("meta"):
        thinker = Qwen2_5OmniThinkerForConditionalGeneration(tcfg)
    base = thinker.model if hasattr(thinker, "model") and hasattr(thinker.model, "audio_tower") else thinker
    at = base.audio_tower

    mm_reader = gguf.GGUFReader(os.path.join(OMNI_DIR, "mmproj-Qwen2.5-Omni-3B-Q8_0.gguf"))
    mm_map = {t.name: t for t in mm_reader.tensors}
    at.to_empty(device="cpu")
    _copy_tensor(at.positional_embedding.positional_embedding, mm_map["a.position_embd.weight"], dtype)
    _copy_tensor(at.conv1.weight, mm_map["a.conv1d.1.weight"], dtype)
    _copy_tensor(at.conv1.bias, mm_map["a.conv1d.1.bias"], dtype)
    _copy_tensor(at.conv2.weight, mm_map["a.conv1d.2.weight"], dtype)
    _copy_tensor(at.conv2.bias, mm_map["a.conv1d.2.bias"], dtype)
    _copy_tensor(at.ln_post.weight, mm_map["a.post_ln.weight"], dtype)
    _copy_tensor(at.ln_post.bias, mm_map["a.post_ln.bias"], dtype)
    # Replace proj with Identity so we capture EXACT pre-proj 1280-dim features!
    at.proj = nn.Identity()
    for i, blk in enumerate(at.layers):
        pfx = f"a.blk.{i}"
        _copy_tensor(blk.self_attn_layer_norm.weight, mm_map[f"{pfx}.ln1.weight"], dtype)
        _copy_tensor(blk.self_attn_layer_norm.bias, mm_map[f"{pfx}.ln1.bias"], dtype)
        _copy_tensor(blk.final_layer_norm.weight, mm_map[f"{pfx}.ln2.weight"], dtype)
        _copy_tensor(blk.final_layer_norm.bias, mm_map[f"{pfx}.ln2.bias"], dtype)
        _load_linear_into(blk.self_attn, "q_proj", mm_map[f"{pfx}.attn_q.weight"], mm_map[f"{pfx}.attn_q.bias"], dtype)
        _load_linear_into(blk.self_attn, "k_proj", mm_map[f"{pfx}.attn_k.weight"], None, dtype)
        _load_linear_into(blk.self_attn, "v_proj", mm_map[f"{pfx}.attn_v.weight"], mm_map[f"{pfx}.attn_v.bias"], dtype)
        _load_linear_into(blk.self_attn, "out_proj", mm_map[f"{pfx}.attn_out.weight"], mm_map[f"{pfx}.attn_out.bias"], dtype)
        _load_linear_into(blk, "fc1", mm_map[f"{pfx}.ffn_up.weight"], mm_map[f"{pfx}.ffn_up.bias"], dtype)
        _load_linear_into(blk, "fc2", mm_map[f"{pfx}.ffn_down.weight"], mm_map[f"{pfx}.ffn_down.bias"], dtype)
    at.to(device=dev, dtype=dtype).eval()
    del mm_reader, mm_map, thinker

    t0 = time.time()
    with torch.no_grad():
        for idx, wp in enumerate(todo, 1):
            try:
                wav = load_wav_16k(wp)[: 16000 * 26]
                if len(wav) < 800:
                    continue
                convo = [{"role": "user", "content": [{"type": "audio", "audio": wav}]}]
                txt = proc.apply_chat_template(convo, add_generation_prompt=False, tokenize=False)
                oi = proc(text=txt, audio=[wav], return_tensors="pt", padding=True)
                flen = int(oi["feature_attention_mask"][0].sum().item())
                feat = oi["input_features"][0, :, :flen].to(dev, dtype=dtype)
                out = at(feat, feature_lens=torch.tensor([flen], device=dev))
                h_pre = out.last_hidden_state.detach().half().cpu()
                existing[wp] = h_pre
            except Exception as e:
                if idx <= 10:
                    print(f"  [tower-err] {wp}: {e}", flush=True)
            if idx % 300 == 0 or idx == len(todo):
                print(f"  [tower cache] {idx}/{len(todo)} ({time.time()-t0:.1f}s)", flush=True)

    torch.save(existing, out_pt)
    print(f"[tower cache] saved {len(existing)} pre-proj features -> {out_pt}", flush=True)


def build_user_voice_style_specs(cache_path: Path) -> list[dict]:
    if cache_path.is_file():
        d = json.loads(cache_path.read_text(encoding="utf-8"))
        if len(d) >= 50:
            return d
    src = V4_DIR / "user_voice_style_prompts.json"
    if not src.is_file():
        return []
    prompts = json.loads(src.read_text(encoding="utf-8"))
    specs = []
    for i, txt in enumerate(prompts):
        thinking = (i % 2 == 0)
        try:
            msg = call_qwen4(
                [
                    {"role": "system", "content": "You are a helpful AI engineering assistant. Respond concisely and directly to the user's spoken technical request."},
                    {"role": "user", "content": txt},
                ],
                effort="low" if thinking else "off",
                max_tokens=320,
                temperature=0.2,
            )
            has_rc = bool((msg.get("reasoning_content") or "").strip()) and thinking
            tgt = format_qwen4_assistant_target(msg, include_think=has_rc)
            if not tgt.split("</think>")[-1].strip():
                continue
            specs.append(dict(
                id=f"v4_userstyle_{i:03d}",
                bucket="B1_user_voice_style",
                lang="zh",
                tts_text=txt,
                user_prompt="",
                target=tgt,
                thinking=has_rc,
                effort="low" if has_rc else "off",
            ))
        except Exception:
            continue
    cache_path.write_text(json.dumps(specs, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[v4] built {len(specs)} authentic user-style voice specs", flush=True)
    return specs


def build_real_human_slurp_disfluency() -> list[dict]:
    """Unpack 300 real-human SLURP + 300 real-human DisfluencySpeech clips from downloaded parquets."""
    import subprocess
    out_json = V4_DIR / "v4_real_slurp_disf.json"
    if out_json.is_file():
        d = json.loads(out_json.read_text(encoding="utf-8"))
        if len(d) >= 500:
            print(f"[v4] loaded cached {len(d)} real-human SLURP+Disfluency items", flush=True)
            return d
    # Use /home/xfh/.venv/bin/python3 (has pyarrow) to unpack 300 SLURP + 300 Disfluency WAVs cleanly
    helper = V4_DIR / "_unpack_real_human.py"
    helper.write_text(
        """import io, json, pathlib, random, wave, numpy as np, pyarrow.parquet as pq
out_dir = pathlib.Path("/home/xfh/o4_agent_pilot/v4_data/real_human_wavs")
out_dir.mkdir(parents=True, exist_ok=True)
rng = random.Random(20261222)
items = []

def save_16k(raw_bytes, dst):
    with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
        sr, ch, sw = wf.getframerate(), wf.getnchannels(), wf.getsampwidth()
        frames = wf.readframes(wf.getnframes())
    if sw != 2 or not frames:
        return False
    y = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        y = y.reshape(-1, ch).mean(axis=1)
    if sr != 16000:
        n16 = max(1, int(round(len(y) * 16000.0 / sr)))
        y = np.interp(np.linspace(0, len(y)-1, n16), np.arange(len(y)), y).astype(np.float32)
    y = np.clip(y[:16000*24], -0.95, 0.95)
    if len(y) < 3200:
        return False
    pcm = (y * 32767.0).astype("<i2")
    with wave.open(str(dst), "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(16000); wf.writeframes(pcm.tobytes())
    return True

# 1. 300 SLURP real-human voice commands (diverse intents, >= 3 words)
sp = pathlib.Path("/mnt/hdd2/Small-audio_encoder/downloads/real_human_speech/slurp_train-00000-of-00006.parquet")
if sp.is_file():
    t = pq.read_table(sp)
    idxs = list(range(len(t)))
    rng.shuffle(idxs)
    seen = set()
    cnt = 0
    for i in idxs:
        tr = str(t["transcript"][i].as_py() or "").strip()
        intent = str(t["intent"][i].as_py() or "").strip()
        cam = str(t["cam"][i].as_py() or "").strip()
        if len(tr.split()) < 4 or tr.lower() in seen or not intent:
            continue
        aud = t["audio"][i].as_py()
        raw = aud.get("bytes") if isinstance(aud, dict) else None
        if not raw or raw[:4] != b"RIFF":
            continue
        dst = out_dir / f"slurp_{cnt:03d}.wav"
        if not save_16k(raw, dst):
            continue
        seen.add(tr.lower())
        q = "Listen to this real voice command, transcribe it, and identify the user intent and structured call."
        ans = f"Transcript: {tr}\\nIntent: {intent}\\nCall: {cam}"
        items.append(dict(id=f"v4_slurp_{cnt:03d}", bucket="B1_real_slurp", lang="en", wav_path=str(dst), user_prompt=q, target=ans, thinking=False, effort="off"))
        cnt += 1
        if cnt >= 300:
            break

# 2. 300 DisfluencySpeech real-human mid-sentence stutters / self-corrections
dp = pathlib.Path("/mnt/hdd2/Small-audio_encoder/downloads/real_human_speech/disfluency_train-00000-of-00003.parquet")
if dp.is_file():
    t = pq.read_table(dp)
    idxs = list(range(len(t)))
    rng.shuffle(idxs)
    cnt = 0
    for i in idxs:
        ta = str(t["transcript_a"][i].as_py() or "").strip()
        tc = str(t["transcript_c"][i].as_py() or "").strip()
        if len(ta.split()) < 6 or not tc:
            continue
        aud = t["audio"][i].as_py()
        raw = aud.get("bytes") if isinstance(aud, dict) else None
        if not raw or raw[:4] != b"RIFF":
            continue
        dst = out_dir / f"disf_{cnt:03d}.wav"
        if not save_16k(raw, dst):
            continue
        if cnt % 2 == 0:
            q = "Transcribe the exact spoken words verbatim, including hesitations or repetitions."
            ans = ta
        else:
            q = "Listen to this spontaneous speech with hesitations and state the speaker's clean intended meaning."
            ans = tc
        items.append(dict(id=f"v4_disf_{cnt:03d}", bucket="B2_real_disfluency", lang="en", wav_path=str(dst), user_prompt=q, target=ans, thinking=False, effort="off"))
        cnt += 1
        if cnt >= 300:
            break

pathlib.Path("/home/xfh/o4_agent_pilot/v4_data/v4_real_slurp_disf.json").write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"[real_human] unpacked {len(items)} SLURP+DisfluencySpeech WAVs")
""",
        encoding="utf-8",
    )
    subprocess.run(["/home/xfh/.venv/bin/python3", str(helper)], check=True)
    return json.loads(out_json.read_text(encoding="utf-8"))


def main():
    V4_DIR.mkdir(parents=True, exist_ok=True)
    speakers, noise_pool = harvest_speakers_and_noises(seed=20261215)
    speech_wavs = sorted((OUT_DIR / "wavs").glob("ag_*.wav"))

    print("=== [1/5] Generating v4 Extra Hard Slots (140) + Spoken 4-Choice MCQ (380) + User Voice Style (70) ===", flush=True)
    extra_slots = build_v4_extra_hard_slots()
    extra_mcq = generate_v4_extra_mcq(V4_DIR / "v4_extra_mcq_specs.json")
    user_style = build_user_voice_style_specs(V4_DIR / "v4_user_style_specs.json")
    extra_tts = extra_slots + extra_mcq + user_style
    print(f"Extra TTS specs: {len(extra_tts)} (slots={len(extra_slots)}, mcq={len(extra_mcq)}, user_style={len(user_style)})", flush=True)

    print("=== [2/5] Synthesizing Missing Extra TTS WAVs (100% degraded) on GPUs 1 & 2 ===", flush=True)
    synthesize_v4_tts(extra_tts, speakers, noise_pool)

    print("=== [3/5] Building VocalSound (300) + Extra Music/DSP FX (240) + Real SLURP/Disfluency (600) ===", flush=True)
    vs_dsp = build_vocalsound_and_dsp(noise_pool, speech_wavs) + build_real_human_slurp_disfluency()

    print("=== [4/5] Building Expanded SpeechFCEval Train Split (~650) ===", flush=True)
    sf_items = build_v4_speechfc(V4_DIR / "v4_speechfc_train.json")

    all_items = assemble_all_v4_items(extra_tts, vs_dsp, sf_items)
    (V4_DIR / "v4_all_items.json").write_text(json.dumps(all_items, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[v4] saved {len(all_items)} items -> {V4_DIR / 'v4_all_items.json'}", flush=True)

    print("=== [5/5] Caching Frozen audio_tower Pre-Proj Features ([T, 1280] fp16) ===", flush=True)
    extract_audio_tower_cache(all_items, V4_DIR / "o4_v4_tower_preproj.pt")
    print("=== v4 DATA BUILD COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
