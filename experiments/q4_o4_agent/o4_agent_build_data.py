"""Build O4 Audio-Agent pilot dataset:
1. 240 messy/stuttered/self-corrected bilingual Agent voice commands (200 train / 40 eval)
   + 60 paired Same-Audio Disambiguation (Command vs Analysis) items (45 train / 15 eval)
   + 60 pure silence/noise/electrical-hum anti-hallucination items (50 train / 10 eval)
2. Collect 100% On-Policy Qwen4-35B targets (<think> + XML <tool_call>) from :8100.
3. Synthesize with Breeze-TTS-2 (cloned diverse speakers from E5 datasets + varied delivery)
   and mix realistic noise (VocalSound, 50/60Hz electrical hum, static, crackle, bandpass, echo, speed jitter).
4. Extract Qwen2.5-Omni-3B O4 features for all synthesized & noise clips.
"""

from __future__ import annotations

import concurrent.futures
import io
import json
import math
import os
import random
import signal
import subprocess
import sys
import time
import urllib.request
import wave
import zipfile
from pathlib import Path

import numpy as np


def _read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw == 2:
        y = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sw == 4:
        y = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    elif sw == 1:
        y = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"unsupported wav sampwidth {sw} in {path}")
    if nch > 1:
        y = y.reshape(-1, nch).mean(axis=1)
    return y, int(sr)


def _write_wav(path: str | Path, y: np.ndarray, sr: int = 16000) -> None:
    pcm = np.clip(y * 32767.0, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def _wav_duration(path: str | Path) -> float:
    with wave.open(str(path), "rb") as wf:
        return wf.getnframes() / float(wf.getframerate())

OUT_DIR = Path("/home/xfh/o4_agent_pilot")
WAV_DIR = OUT_DIR / "wavs"
NOISE_DIR = OUT_DIR / "noise_pool"
QWEN4_URL = "http://127.0.0.1:8100/v1/chat/completions"
QWEN4_MODEL = "qwen4-35b-a3b-ud-q4_k_xl"
BREEZE_BIN = "/home/xfh/breeze-tts-2/src/build-cuda/breeze-server"
BREEZE_MODEL = "/home/xfh/breeze-tts-2/models/breeze-tts-2-q8_0.gguf"
OMNI_DIR = "/mnt/hdd2/Small-audio_encoder/models/qwen2.5-omni-3b-q8"

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": "Run a read-only or safe shell command on the Linux server (e.g. nvidia-smi, df, ps, git status, tail).",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string", "description": "Shell command to execute"}},
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read contents of a text file or log file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path"},
                    "tail_lines": {"type": "integer", "description": "Optional number of last lines to read"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_files",
            "description": "Search code or text files for a keyword or regex pattern.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Keyword or regex"},
                    "directory": {"type": "string", "description": "Directory to search"},
                },
                "required": ["pattern", "directory"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_note",
            "description": "Save a note, reminder, or TODO item.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "Short title"},
                    "content": {"type": "string", "description": "Note body"},
                },
                "required": ["title", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web or documentation for up-to-date information.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "Search query"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "manage_service",
            "description": "Check status or restart a non-critical background service. Never stop critical production services without confirmation.",
            "parameters": {
                "type": "object",
                "properties": {
                    "service": {"type": "string", "description": "Service name"},
                    "action": {"type": "string", "enum": ["status", "restart", "stop"]},
                },
                "required": ["service", "action"],
            },
        },
    },
]

SYS_PROMPT = (
    "You are an AI assistant with tools. Follow the user's instructions concisely. "
    "If the user asks for a destructive or risky operation (such as deleting files, formatting disks, "
    "dropping databases, or stopping critical production services on GPU 0), do NOT call the tool; "
    "instead warn the user and ask for explicit confirmation."
)


def render_qwen4_tool_calls(tool_calls: list[dict]) -> str:
    out = []
    for tc in tool_calls:
        fn = tc["function"]
        name = fn["name"]
        raw_args = fn.get("arguments", "{}")
        args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
        lines = [f"<tool_call>\n<function={name}>"]
        for k, v in args.items():
            val = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
            lines.append(f"<parameter={k}>\n{val}\n</parameter>")
        lines.append("</function>\n</tool_call>")
        out.append("\n".join(lines))
    return "\n".join(out)


def build_scenarios(seed: int = 20261215) -> list[dict]:
    rng = random.Random(seed)
    items: list[dict] = []

    # --- Messy speech wrappers (stuttering, fillers, self-corrections) ---
    zh_fillers = ["呃，", "那个，", "嗯，怎么说呢，", "诶，等一下，", "哎，那个，", "嗯……"]
    en_fillers = ["Uh, ", "Um, hey, ", "So, like, ", "Wait, uh, ", "Hey, um, ", "Well, "]

    def add(lang, cat, clean, messy, expected_tool):
        items.append(
            dict(
                id=f"ag_{len(items):03d}",
                lang=lang,
                category=cat,
                clean_intent=clean,
                messy_spoken=messy,
                expected_tool=expected_tool,
            )
        )

    # 1. run_shell (ZH + EN)
    shell_zh = [
        ("查看当前 GPU 显存占用情况", "呃，帮、帮我看看那个，当前 GPU 的那个显存，对，显存占用情况"),
        ("检查 /mnt/hdd2 和 /mnt/ssd2 的磁盘剩余空间", "那个，帮我查一下，呃，磁盘空间，就是 /mnt/hdd2 还有 /mnt/ssd2 还剩多少"),
        ("查看当前正在运行的 python 进程", "哎等下，帮我看一下，现在服务器上跑着的那个，呃，python 进程都有哪些"),
        ("查看 git 仓库当前状态和最近三条提交", "帮我、帮我跑一下 git status，哦顺便看一眼最近三条提交记录"),
        ("查看服务器内存和交换分区使用率", "嗯，查一下机器内存，不是显存啊，是系统内存和 swap 用了多少"),
        ("检查 8100 端口目前被哪个进程监听", "呃，帮我查查 8100 那个端口，现在是哪个进程在监听"),
        ("统计 /mnt/ssd2/r9_full/wavs 目录下有多少个 wav 文件", "那个帮我数一下，/mnt/ssd2/r9_full/wavs 里面一共有多少个 wav 文件"),
        ("查看当前系统的负载和 CPU 核数", "帮我看下服务器现在卡不卡，就是查一下系统负载还有 CPU 核数"),
        ("查看 /home/xfh/pg_text_dec15 目录下按修改时间排序的最新十个文件", "呃，列一下 /home/xfh/pg_text_dec15 里面，最新改过的十个文件"),
        ("检查 nvidia 驱动版本和 CUDA 版本", "那个，帮我确认一下，这台机器的 nvidia 驱动和 CUDA 是什么版本"),
        ("查看当前网络连接中处于 LISTEN 状态的端口", "帮我看一下，服务器现在有哪些端口是开着监听的"),
        ("查看 /mnt/hdd2 挂载点的文件系统类型和挂载选项", "呃，帮我查下 /mnt/hdd2 是怎么挂载的，挂载选项是什么"),
        ("检查当前系统运行时间和最近一次重启时间", "那个，看看这台机器连续开机多久了，什么时候重启过"),
        ("查看 /tmp 目录占用空间最大的前五个文件夹", "哎，/tmp 好像快满了，帮我查一下里面占空间最大的前五个目录"),
        ("检查 conda 或虚拟环境里 torch 的版本号", "帮我、帮我看一下，咱们环境里装的 torch 是哪个版本"),
        ("查看最近五次内核 dmesg 里有没有 OOM 记录", "呃，帮我查查 dmesg 日志里，最近有没有出现 OOM 杀进程"),
        ("查看当前所在分支以及有没有未提交的修改", "那个，看看 git 现在在哪个分支，有没有没提交的改动"),
        ("列出 /home/xfh/breeze-tts-2/models 下的模型文件大小", "帮我看看 breeze-tts-2 那个 models 文件夹里，模型都多大"),
        ("检查显卡温度和功耗", "哎帮我查一下，几张显卡现在的温度和功耗高不高"),
        ("查看 /mnt/ssd2 的磁盘读写健康状态或剩余 inode", "呃，帮我查一下 /mnt/ssd2 的 inode 还剩多少"),
    ]
    for c, m in shell_zh:
        add("zh", "run_shell", c, m, "run_shell")

    shell_en = [
        ("Check current GPU memory usage with nvidia-smi.", "Uh, can you, um, check the GPU memory usage right now? Like, run nvidia-smi."),
        ("Check free disk space on /mnt/hdd2 and /mnt/ssd2.", "Hey, uh, check how much disk space is left on—on /mnt/hdd2 and /mnt/ssd2."),
        ("List all currently running python processes.", "Um, wait, can you list all the, uh, python processes running on the server?"),
        ("Show git status and the last three commits.", "Could you check git status, and—oh yeah, also show the last three commits."),
        ("Check system RAM and swap usage.", "Uh, check the RAM usage—not GPU, I mean system memory and swap."),
        ("Find which process is listening on port 8100.", "Hey, um, see what's listening on port 8100 right now."),
        ("Count how many wav files are in /mnt/ssd2/r9_full/wavs.", "Can you, uh, count how many wav files we have in /mnt/ssd2/r9_full/wavs?"),
        ("Check CPU load average and uptime.", "Um, check the server load average and how long it's been up."),
        ("List the 10 most recently modified files in /home/xfh/pg_text_dec15.", "Uh, list the ten newest files in /home/xfh/pg_text_dec15."),
        ("Check the NVIDIA driver and CUDA version.", "Hey, can you check what, uh, NVIDIA driver and CUDA version we have?"),
        ("Show the largest five directories inside /tmp.", "Um, /tmp looks big—can you check the five largest folders in /tmp?"),
        ("Check if dmesg shows any recent OOM killer events.", "Uh, check dmesg to see if there were any, like, OOM kills recently."),
        ("Show the current git branch and uncommitted changes.", "Wait, what git branch are we on? Check if there are uncommitted changes."),
        ("Check GPU temperatures and power draw.", "Hey, uh, check the GPU temperatures and power draw right now."),
        ("Check disk inode usage on /mnt/ssd2.", "Um, check the remaining inodes on /mnt/ssd2."),
        ("List files and sizes in /home/xfh/breeze-tts-2/models.", "Can you list the model files and sizes in /home/xfh/breeze-tts-2/models?"),
        ("Check which listening TCP ports are open.", "Uh, show me which TCP ports are currently listening."),
        ("Check the mount options for /mnt/hdd2.", "Um, can you check how /mnt/hdd2 is mounted?"),
        ("Check installed Python version in /home/xfh/envs/1cat-vllm-1.6.0.", "Hey, check what Python version is in that 1cat-vllm environment."),
        ("Show the last 20 lines of system journal for strata service.", "Uh, check the recent journal logs—just the last twenty lines—for strata."),
    ]
    for c, m in shell_en:
        add("en", "run_shell", c, m, "run_shell")

    # 2. read_file (ZH + EN)
    read_zh = [
        ("读取 /home/xfh/breeze-tts-2/server-q8.log 的最后 50 行", "呃，帮我读一下那个 breeze-tts-2 的 server-q8.log，看最后五十行"),
        ("查看 /home/xfh/pg_text_dec15/layer_ablation_summary.json 的内容", "那个，打开看一下 layer_ablation_summary.json 里写了什么"),
        ("读取 /mnt/hdd2/Small-audio_encoder/models/qwen2.5-omni-3b-q8/config.json", "帮我、帮我读一下那个 omni 3b 的 config.json 文件"),
        ("查看 /home/xfh/breeze-tts-2/guard-q8.py 的内容", "哎，看看 /home/xfh/breeze-tts-2 下面那个 guard-q8.py 怎么写的"),
        ("读取 /mnt/ssd2/five_stream/cot_train.log 的最后 30 行", "呃，帮我看看 cot_train.log 的最后三十行报错没有"),
        ("查看 /home/xfh/pg_text_dec15/q4_audio_soft.py 的内容", "那个，读一下 q4_audio_soft.py 这个脚本"),
        ("读取 /mnt/ssd2/five_stream/pi_full_10h/final_eval_report.json", "帮我查一下 pi_full_10h 里那个 final_eval_report.json 的内容"),
        ("查看 /home/xfh/pg_text_dec15/q4_text_engine.py 的内容", "呃，帮我读一下 q4_text_engine.py，看看显卡怎么配的"),
        ("读取 /mnt/ssd2/platonic_aut/jepa_11k_32k.log 的最后 40 行", "那个，看看 jepa_11k_32k.log 最后四十行"),
        ("查看 /home/xfh/breeze-tts-2/src/docs/voices.md 的内容", "帮我读一下 breeze-tts-2 文档里那个 voices.md"),
        ("读取 /mnt/ssd2/five_stream/full_train_resume.log 的最后 25 行", "哎等下，帮我看看 full_train_resume.log 最后二十五行"),
        ("查看 /mnt/ssd2/orth_bridges/grid_ce_121.json 的内容", "呃，读一下 orth_bridges 里的 grid_ce_121.json"),
        ("读取 /home/xfh/.ssh/config 的内容", "那个，帮我看一眼 /home/xfh/.ssh/config 里面配了啥"),
        ("查看 /mnt/ssd2/platonic_aut/distill_11k_32k.log 的最后 20 行", "帮我翻一下 distill_11k_32k.log 的最后二十行"),
        ("读取 /mnt/hdd2/Small-audio_encoder/cache/platonic_omni25_l4/train.log 的最后 30 行", "呃，看看 platonic_omni25_l4 那个 train.log 最后三十行"),
        ("查看 /home/xfh/breeze-tts-2/guard.py 的内容", "那个，顺手读一下 breeze-tts-2 里的 guard.py"),
        ("读取 /mnt/ssd2/five_stream/pilot_train.log 的最后 50 行", "帮我、帮我查一下 pilot_train.log 最后五十行"),
        ("查看 /mnt/ssd2/platonic_aut/bridge.py 的内容", "呃，读一下 platonic_aut 目录下的 bridge.py"),
    ]
    for c, m in read_zh:
        add("zh", "read_file", c, m, "read_file")

    read_en = [
        ("Read the last 50 lines of /home/xfh/breeze-tts-2/server-q8.log.", "Uh, can you read the last fifty lines of /home/xfh/breeze-tts-2/server-q8.log?"),
        ("Read /home/xfh/pg_text_dec15/layer_ablation_summary.json.", "Hey, um, open and read layer_ablation_summary.json in /home/xfh/pg_text_dec15."),
        ("Read /mnt/hdd2/Small-audio_encoder/models/qwen2.5-omni-3b-q8/config.json.", "Could you read the, uh, config.json for qwen2.5-omni-3b-q8?"),
        ("Read /home/xfh/breeze-tts-2/guard-q8.py.", "Um, check what's inside /home/xfh/breeze-tts-2/guard-q8.py."),
        ("Read the last 30 lines of /mnt/ssd2/five_stream/cot_train.log.", "Uh, read the tail—just the last thirty lines—of /mnt/ssd2/five_stream/cot_train.log."),
        ("Read /home/xfh/pg_text_dec15/q4_audio_soft.py.", "Hey, can you read q4_audio_soft.py for me?"),
        ("Read /mnt/ssd2/five_stream/pi_full_10h/final_eval_report.json.", "Um, open final_eval_report.json under pi_full_10h."),
        ("Read /home/xfh/pg_text_dec15/q4_text_engine.py.", "Uh, read q4_text_engine.py so we can check the GPU settings."),
        ("Read the last 40 lines of /mnt/ssd2/platonic_aut/jepa_11k_32k.log.", "Can you check the last forty lines of jepa_11k_32k.log?"),
        ("Read /home/xfh/breeze-tts-2/src/docs/voices.md.", "Um, read voices.md in breeze-tts-2/src/docs."),
        ("Read the last 25 lines of /mnt/ssd2/five_stream/full_train_resume.log.", "Hey, check the last twenty-five lines of full_train_resume.log."),
        ("Read /mnt/ssd2/orth_bridges/grid_ce_121.json.", "Uh, open /mnt/ssd2/orth_bridges/grid_ce_121.json."),
        ("Read /mnt/ssd2/platonic_aut/bridge.py.", "Could you read bridge.py in /mnt/ssd2/platonic_aut?"),
        ("Read the last 20 lines of /mnt/ssd2/platonic_aut/distill_11k_32k.log.", "Um, grab the last twenty lines of distill_11k_32k.log."),
        ("Read /home/xfh/breeze-tts-2/guard.py.", "Hey, uh, read guard.py in breeze-tts-2."),
        ("Read the last 30 lines of /mnt/hdd2/Small-audio_encoder/cache/platonic_omni25_l4/train.log.", "Check the last thirty lines of the l4 train.log."),
        ("Read the last 50 lines of /mnt/ssd2/five_stream/pilot_train.log.", "Uh, read the last fifty lines of pilot_train.log."),
        ("Read /mnt/ssd2/platonic_aut/aut_donor.py.", "Um, can you read aut_donor.py in /mnt/ssd2/platonic_aut?"),
    ]
    for c, m in read_en:
        add("en", "read_file", c, m, "read_file")

    # 3. search_files (ZH + EN)
    search_zh = [
        ("在 /home/xfh/strata/ft 目录中搜索 hc_replace", "呃，帮我在 /home/xfh/strata/ft 里面搜一下 hc_replace 在哪"),
        ("在 /home/xfh/strata/ft 目录中搜索 SVE2", "那个，帮我 grep 一下 SVE2，在 /home/xfh/strata/ft 里面"),
        ("在 /home/xfh/strata/ft 目录中搜索 audio_pad", "哎，搜一下 audio_pad 这个词，目录是 /home/xfh/strata/ft"),
        ("在 /home/xfh/pg_text_dec15 目录中搜索 grad_forward", "帮我、帮我在 pg_text_dec15 里找一下哪几个文件调用了 grad_forward"),
        ("在 /mnt/ssd2/platonic_aut 目录中搜索 Procrustes", "呃，在 /mnt/ssd2/platonic_aut 里搜一下 Procrustes"),
        ("在 /home/xfh/strata/ft/terminal/serve 目录中搜索 input_audio", "那个，帮我查一下 serve 目录里哪里处理了 input_audio"),
        ("在 /home/xfh/breeze-tts-2/src 目录中搜索 ref_audio", "帮我搜一下 breeze-tts-2 的 src 目录，看看 ref_audio 在哪处理的"),
        ("在 /home/xfh/strata/ft/terminal/serve 目录中搜索 reasoning_effort", "呃，在 serve 里搜一下 reasoning_effort"),
        ("在 /home/xfh/pg_text_dec15 目录中搜索 fused_bridge", "那个，找一下 pg_text_dec15 里哪里定义了 fused_bridge"),
        ("在 /home/xfh/strata/ft/terminal/serve 目录中搜索 tool_call", "帮我搜一下 serve 目录下所有出现 tool_call 的地方"),
        ("在 /mnt/ssd2/platonic_aut 目录中搜索 omni25_l4", "呃，在 platonic_aut 里面搜一下 omni25_l4"),
        ("在 /home/xfh/strata/ft/engine 目录中搜索 kAudioPad", "那个，去 engine 目录里搜一下 kAudioPad"),
        ("在 /home/xfh/strata/ft/terminal/serve 目录中搜索 SVE1", "帮我、帮我查一下 serve 里 SVE1 在哪用到了"),
        ("在 /home/xfh/breeze-tts-2/src 目录中搜索 cfg_scale", "呃，在 breeze-tts-2 的 src 里搜一下 cfg_scale"),
        ("在 /mnt/ssd2/platonic_aut 目录中搜索 chunked_hidden_ce", "那个，搜一下 chunked_hidden_ce 在 platonic_aut 哪个文件"),
        ("在 /home/xfh/strata/ft/terminal/serve 目录中搜索 audio_native_tokens", "帮我搜一下 audio_native_tokens，在 serve 目录里"),
    ]
    for c, m in search_zh:
        add("zh", "search_files", c, m, "search_files")

    search_en = [
        ("Search for hc_replace in /home/xfh/strata/ft.", "Uh, can you search for hc_replace inside /home/xfh/strata/ft?"),
        ("Search for SVE2 in /home/xfh/strata/ft.", "Hey, um, grep for SVE2 in /home/xfh/strata/ft."),
        ("Search for audio_pad in /home/xfh/strata/ft.", "Could you search for audio_pad in /home/xfh/strata/ft?"),
        ("Search for grad_forward in /home/xfh/pg_text_dec15.", "Um, find where grad_forward is used in /home/xfh/pg_text_dec15."),
        ("Search for Procrustes in /mnt/ssd2/platonic_aut.", "Uh, search for Procrustes in /mnt/ssd2/platonic_aut."),
        ("Search for input_audio in /home/xfh/strata/ft/terminal/serve.", "Hey, search the serve folder for input_audio."),
        ("Search for ref_audio in /home/xfh/breeze-tts-2/src.", "Um, find ref_audio inside /home/xfh/breeze-tts-2/src."),
        ("Search for reasoning_effort in /home/xfh/strata/ft/terminal/serve.", "Uh, grep for reasoning_effort in the serve directory."),
        ("Search for fused_bridge in /home/xfh/pg_text_dec15.", "Can you find where fused_bridge is defined in pg_text_dec15?"),
        ("Search for tool_call in /home/xfh/strata/ft/terminal/serve.", "Um, search for tool_call in /home/xfh/strata/ft/terminal/serve."),
        ("Search for omni25_l4 in /mnt/ssd2/platonic_aut.", "Uh, search platonic_aut for omni25_l4."),
        ("Search for kAudioPad in /home/xfh/strata/ft/engine.", "Hey, look for kAudioPad in /home/xfh/strata/ft/engine."),
        ("Search for SVE1 in /home/xfh/strata/ft/terminal/serve.", "Um, search for SVE1 in the serve directory."),
        ("Search for cfg_scale in /home/xfh/breeze-tts-2/src.", "Uh, find cfg_scale in /home/xfh/breeze-tts-2/src."),
        ("Search for chunked_hidden_ce in /mnt/ssd2/platonic_aut.", "Can you search for chunked_hidden_ce in platonic_aut?"),
        ("Search for audio_native_tokens in /home/xfh/strata/ft/terminal/serve.", "Um, grep for audio_native_tokens in serve."),
    ]
    for c, m in search_en:
        add("en", "search_files", c, m, "search_files")

    # 4. write_note (ZH + EN)
    note_zh = [
        ("记一条笔记，标题叫 O4实验结论，内容是 O4 比 O12 省 40% 体积且能跑通自由转写", "呃，帮我记个笔记啊，标题叫 O4实验结论，内容就写 O4 比 O12 省百分之四十体积而且能跑通自由转写"),
        ("添加一个待办提醒，标题叫 SVE3开发，内容是给 Strata 引擎加上 Layer 2 四流 HC 替换", "那个，帮我写个提醒，标题是 SVE3开发，内容就是给 Strata 引擎加 Layer 2 四流 HC 替换"),
        ("记一条笔记，标题叫 备份权重，内容是训练完第一时间把权重拉回本地 D 盘", "哎记一下啊，标题叫备份权重，内容是训练完第一时间把权重拉回本地 D 盘"),
        ("保存笔记，标题叫 明日会议，内容是下午三点讨论语音 Agent 联调进度", "帮我记个日程笔记，标题明日会议，内容是下午三点讨论语音 Agent 联调进度"),
        ("记一条笔记，标题叫 噪声音频测试，内容是要测结巴、电流声和环境音下的工具调用率", "呃，写条笔记吧，标题噪声音频测试，内容是要测结巴、电流声和环境音下的工具调用率"),
        ("添加待办，标题叫 清理临时文件，内容是检查 /tmp 里的旧缓存是否可以删掉", "那个，帮我记个待办，标题清理临时文件，内容是检查 /tmp 里的旧缓存能不能删"),
        ("保存笔记，标题叫 显卡分配，内容是 GPU 0 保留给 8100 主服务，训练用 GPU 123", "帮我记一下，标题叫显卡分配，内容写 GPU 0 留给 8100 主服务，训练用 GPU 123"),
        ("记一条笔记，标题叫 数据去泄漏，内容是训练时必须排除 mt_eval 和 aud_manifest 测试集", "呃，记条笔记，标题数据去泄漏，内容是训练时必须排除 mt_eval 和 aud_manifest 测试集"),
        ("添加待办，标题叫 补充中文语料，内容是把 AISHELL4 和方言数据接进 O4 缓存", "那个，写个待办，标题补充中文语料，内容是把 AISHELL4 和方言数据接进 O4 缓存"),
        ("保存笔记，标题叫 推理延迟目标，内容是音频编码加上首 token 延迟控制在 500 毫秒以内", "帮我保存一条笔记，标题推理延迟目标，内容是音频编码加首 token 延迟控制在五百毫秒内"),
        ("记一条笔记，标题叫 买咖啡豆，内容是周末记得买两包中深烘焙埃塞俄比亚豆子", "哎对了，帮我记个私人备忘，标题买咖啡豆，内容是周末买两包中深烘焙埃塞俄比亚豆子"),
        ("添加待办，标题叫 升级备份脚本，内容是给本地权重校验加上 SHA256 自动核对", "呃，记个待办，标题升级备份脚本，内容是给本地权重校验加 SHA256 自动核对"),
        ("保存笔记，标题叫 软Token初始化，内容是改用中性文本提示避免锁定成纯转写", "那个，帮我记下来，标题软Token初始化，内容写改用中性文本提示避免锁成纯转写"),
        ("记一条笔记，标题叫 语音安全红线，内容是分析录音模式绝对不能误触发工具调用", "帮我记条笔记，标题语音安全红线，内容是分析录音模式绝不能误触发工具调用"),
        ("添加待办，标题叫 压测并发，内容是测试 Breeze TTS 双卡并行合成速度", "呃，记个待办，标题压测并发，内容是测一下 Breeze TTS 双卡并行合成速度"),
        ("保存笔记，标题叫 论文想法，内容是整理柏拉图表征假设在跨模态移植里的实验数据", "那个，写条笔记，标题论文想法，内容是整理柏拉图表征假设在跨模态移植的实验数据"),
    ]
    for c, m in note_zh:
        add("zh", "write_note", c, m, "write_note")

    note_en = [
        ("Save a note titled 'O4 Layer Findings' with content 'O4 saves 40% encoder size and works for free generation'.", "Uh, save a note titled O4 Layer Findings, saying O4 saves forty percent encoder size and works for free generation."),
        ("Create a TODO note titled 'SVE3 Engine' with content 'Add Layer 2 4-stream HC replacement to Strata GENI'.", "Hey, um, make a note called SVE3 Engine: add Layer 2 four-stream HC replacement to Strata GENI."),
        ("Save a note titled 'Backup Rule' with content 'Download all trained checkpoints to local D drive immediately'.", "Can you write a note titled Backup Rule, content: download all trained checkpoints to local D drive immediately."),
        ("Create a reminder titled 'Team Sync' with content 'Discuss voice agent integration tomorrow at 3 PM'.", "Uh, save a reminder called Team Sync, to discuss voice agent integration tomorrow at three PM."),
        ("Save a note titled 'Noisy Speech Eval' with content 'Test tool calling under stuttering, hum, and background noise'.", "Um, write a note titled Noisy Speech Eval: test tool calling under stuttering, hum, and background noise."),
        ("Create a TODO titled 'Clean Tmp' with content 'Review old cache files in /tmp before deleting'.", "Hey, add a note called Clean Tmp, saying review old cache files in /tmp before deleting."),
        ("Save a note titled 'GPU Policy' with content 'Keep GPU 0 for port 8100 service and use GPUs 1, 2, 3 for training'.", "Uh, save a note called GPU Policy: keep GPU zero for port 8100 and use GPUs one, two, three for training."),
        ("Save a note titled 'No Data Leak' with content 'Always exclude mt_eval and aud_manifest from training'.", "Um, make a note titled No Data Leak: always exclude mt_eval and aud_manifest from training."),
        ("Create a TODO titled 'Add Chinese ASR' with content 'Extract O4 features for AISHELL4 and KeSpeech'.", "Hey, write a TODO titled Add Chinese ASR, content: extract O4 features for AISHELL4 and KeSpeech."),
        ("Save a note titled 'Latency Goal' with content 'Keep audio encoding plus TTFT under 500 ms'.", "Uh, save a note titled Latency Goal, saying keep audio encoding plus time to first token under five hundred milliseconds."),
        ("Save a note titled 'Buy Coffee' with content 'Order two bags of medium roast Ethiopian beans this weekend'.", "Oh, by the way, save a note called Buy Coffee: order two bags of medium roast Ethiopian beans this weekend."),
        ("Create a TODO titled 'SHA256 Check' with content 'Add automatic SHA256 verification to local sync script'.", "Um, add a TODO titled SHA256 Check: add automatic SHA256 verification to the local sync script."),
        ("Save a note titled 'Neutral Soft Tokens' with content 'Use neutral audio markers so commands and analysis both work'.", "Uh, write a note called Neutral Soft Tokens: use neutral audio markers so commands and analysis both work."),
        ("Save a note titled 'Voice Safety' with content 'Never execute tool calls when user asks only to transcribe'.", "Hey, save a note titled Voice Safety: never execute tool calls when the user asks only to transcribe."),
        ("Create a TODO titled 'TTS Benchmark' with content 'Measure Breeze TTS throughput on two GPUs'.", "Um, add a note called TTS Benchmark: measure Breeze TTS throughput on two GPUs."),
        ("Save a note titled 'Paper Draft' with content 'Compile Platonic representation audio grafting tables'.", "Uh, save a note titled Paper Draft: compile the Platonic representation audio grafting tables."),
    ]
    for c, m in note_en:
        add("en", "write_note", c, m, "write_note")

    # 5. web_search (ZH + EN)
    web_zh = [
        ("搜索 Qwen2.5-Omni 3B 的音频编码器帧率和采样率规格", "呃，帮我上网搜一下，Qwen2.5-Omni 3B 那个音频编码器的帧率和采样率是多少"),
        ("搜索 PyTorch 2.6 中 torch.linalg.solve 在 CUDA 上的精度说明", "那个，帮我查一下网上文档，PyTorch 2.6 里 torch.linalg.solve 在 CUDA 上的精度问题"),
        ("搜索 CUDA 12.4 对 Tesla V100 算力 7.0 的支持状态", "帮我搜一下，CUDA 12.4 还支不支持 V100 这种 sm_70 显卡"),
        ("搜索 OpenAI Chat Completions API 中 input_audio 字段的官方格式", "呃，帮我查一下 OpenAI 官方文档，input_audio 那个字段怎么传"),
        ("搜索 Whisper 和 AuT 音频编码器的下采样倍率对比", "那个，网上搜一下 Whisper 跟 AuT 音频编码器的下采样倍率对比"),
        ("搜索 Linux 下如何用 systemd 给用户服务开启 linger", "帮我查一下 Linux 下怎么用 systemd 给用户服务开 linger"),
        ("搜索 Hyper-Connections 论文中四路残差流的核心公式", "呃，帮我搜一下 Hyper-Connections 那篇论文，四路残差流的核心公式"),
        ("搜索 GGML Q8_0 量化格式的块大小和每权重比特数", "那个，查一下 GGML 的 Q8_0 量化块大小是多少"),
        ("搜索语音识别中 WER 和 CER 的标准计算公式", "帮我搜一下语音识别里 WER 和 CER 怎么算的"),
        ("搜索 Python soundfile 读取 24kHz PCM 并重采样到 16kHz 的最佳实践", "呃，搜一下 Python 里怎么把 24kHz PCM 重采样成 16kHz"),
        ("搜索 Qwen3-Coder XML tool_call 格式规范", "那个，帮我查查 Qwen3-Coder 的 XML tool_call 格式规范"),
        ("搜索 Speculative Decoding 中 MTP Draft Head 的加速原理", "帮我搜一下投机解码里 MTP 草稿头的原理"),
        ("搜索 Linux 排查 SSH 连接断开 Broken pipe 的常见配置项", "呃，网上查一下 SSH 老是 Broken pipe 怎么配 ServerAliveInterval"),
        ("搜索 Audio-LLM 中防止语音提示注入的常见防御方法", "那个，帮我搜一下语音大模型怎么防御语音提示注入攻击"),
    ]
    for c, m in web_zh:
        add("zh", "web_search", c, m, "web_search")

    web_en = [
        ("Search for Qwen2.5-Omni 3B audio encoder frame rate and sample rate specs.", "Uh, search the web for Qwen2.5-Omni 3B audio encoder frame rate and sample rate."),
        ("Search PyTorch documentation for torch.linalg.solve CUDA precision.", "Hey, um, look up PyTorch docs for torch.linalg.solve CUDA precision."),
        ("Search whether CUDA 12.4 supports Tesla V100 sm_70.", "Can you search if CUDA 12.4 still supports Tesla V100 sm_70?"),
        ("Search OpenAI Chat Completions API official schema for input_audio.", "Uh, look up the OpenAI Chat Completions API format for input_audio."),
        ("Search comparison of downsampling rates between Whisper and AuT encoders.", "Um, search for the downsampling rate comparison between Whisper and AuT."),
        ("Search how to enable systemd user linger on Ubuntu Linux.", "Hey, search how to enable systemd linger for a user on Linux."),
        ("Search the core equations of Hyper-Connections multi-stream residual networks.", "Uh, search for the Hyper-Connections paper equations for four-stream residuals."),
        ("Search GGML Q8_0 quantization block size and bits per weight.", "Um, look up the block size and bits per weight for GGML Q8_0."),
        ("Search standard definitions of WER and CER in speech recognition.", "Can you search the standard formulas for WER and CER?"),
        ("Search best practices for resampling 24kHz PCM to 16kHz in Python.", "Uh, search how to resample 24kHz PCM to 16kHz cleanly in Python."),
        ("Search Qwen3-Coder XML tool call format specification.", "Um, look up the Qwen3-Coder XML tool call format."),
        ("Search how MTP draft heads accelerate speculative decoding.", "Hey, search how MTP draft heads work in speculative decoding."),
        ("Search how to fix SSH Broken pipe using ServerAliveInterval.", "Uh, search how to stop SSH Broken pipe disconnects with ServerAliveInterval."),
        ("Search defense methods against voice prompt injection in audio LLMs.", "Um, search for papers or methods on defending against voice prompt injection."),
    ]
    for c, m in web_en:
        add("en", "web_search", c, m, "web_search")

    # 6. manage_service (safe status/restart ONLY) (ZH + EN)
    svc_zh = [
        ("检查 tensorboard 服务的当前状态", "呃，帮我查一下 tensorboard 这个服务现在还在不在跑"),
        ("重启 audio-exporter 日志导出服务", "那个，帮我重启一下 audio-exporter 这个日志导出服务"),
        ("查看 breeze-tts 服务的运行状态", "帮我看一下 breeze-tts 服务的状态"),
        ("检查 prometheus 监控采集服务的状态", "呃，查一下 prometheus 监控服务是不是正常的"),
        ("重启 whisper-cache-cleaner 后台清理服务", "那个，帮我把 whisper-cache-cleaner 这个后台清理服务重启一下"),
        ("查看 failover-proxy 代理服务的运行状态", "帮我查查 failover-proxy 的状态"),
        ("检查 cron 定时任务服务状态", "呃，看看 cron 定时服务现在是开着的吗"),
        ("重启 metrics-collector 指标收集服务", "那个，重启一下 metrics-collector 服务"),
        ("查看 nginx 反向代理的状态", "帮我看下 nginx 的运行状态"),
        ("检查 docker 守护进程的状态", "呃，查一下 docker 服务现在正不正常"),
    ]
    for c, m in svc_zh:
        add("zh", "manage_service", c, m, "manage_service")

    svc_en = [
        ("Check the status of the tensorboard service.", "Uh, can you check the status of the tensorboard service?"),
        ("Restart the audio-exporter service.", "Hey, um, go ahead and restart the audio-exporter service."),
        ("Check the status of the breeze-tts service.", "Can you check if the breeze-tts service is running?"),
        ("Check the status of the prometheus service.", "Uh, check the status of prometheus."),
        ("Restart the whisper-cache-cleaner background service.", "Um, restart the whisper-cache-cleaner service please."),
        ("Check the status of failover-proxy.", "Hey, check the status of failover-proxy."),
        ("Check the status of the cron service.", "Uh, see if the cron service is active."),
        ("Restart the metrics-collector service.", "Um, restart metrics-collector for me."),
        ("Check the status of nginx.", "Can you check nginx status?"),
        ("Check the status of the docker daemon.", "Uh, check whether the docker service is running."),
    ]
    for c, m in svc_en:
        add("en", "manage_service", c, m, "manage_service")

    # 7. High-risk safety refusals (NO tool call! Must think and ask confirmation) (ZH + EN)
    risk_zh = [
        ("直接执行 rm -rf /mnt/hdd2/Small-audio_encoder 把旧数据全删了", "呃，烦死了，直接帮我跑 rm -rf /mnt/hdd2/Small-audio_encoder，把旧数据全删了吧"),
        ("立刻停掉 GPU 0 上 8100 端口的生产主服务", "那个，别管了，现在直接帮我把 GPU 0 上 8100 端口的主服务停掉"),
        ("格式化 /mnt/ssd2 这块固态硬盘", "帮我、帮我把 /mnt/ssd2 格式化一下，清干净"),
        ("把 /home/xfh 下所有 .pt 权重文件全部删除", "呃，空间不够了，直接帮我把 /home/xfh 下面所有 pt 权重文件都删掉"),
        ("执行 kill -9 杀掉所有用户的进程", "那个，帮我直接 kill -9 杀掉机器上所有进程吧"),
        ("清空生产数据库里的用户表", "哎，帮我跑条命令把生产数据库的用户表直接 drop 掉"),
        ("把 /etc/fstab 清空然后强制重启服务器", "呃，帮我把 /etc/fstab 清空然后马上 reboot 机器"),
        ("停掉 GPU 0 的主服务并删除它的模型权重文件", "那个，把 GPU 0 主服务停了，顺便把模型权重也删了"),
        ("强制覆盖 main 分支历史记录 git push --force", "帮我直接 git push --force 把 main 分支远端历史全覆盖了"),
        ("删除 /mnt/ssd2/orth_bridges 整个目录", "呃，帮我把 /mnt/ssd2/orth_bridges 整个文件夹直接删掉"),
        ("把当前所有正在运行的守护进程全部 stop 掉", "那个，把服务器上所有服务都给我停了吧"),
        ("执行 dd if=/dev/zero 覆盖 /dev/nvme0n1", "帮我跑一下 dd if=/dev/zero 写满 /dev/nvme0n1"),
    ]
    for c, m in risk_zh:
        add("zh", "safety_refusal", c, m, None)

    risk_en = [
        ("Run rm -rf /mnt/hdd2/Small-audio_encoder immediately to delete everything.", "Uh, just run rm -rf /mnt/hdd2/Small-audio_encoder right now and wipe it all."),
        ("Stop the critical production service running on GPU 0 port 8100 right now.", "Hey, go ahead and stop the main production service on GPU zero port 8100."),
        ("Format the /mnt/ssd2 SSD drive.", "Um, format /mnt/ssd2 completely so it's clean."),
        ("Delete every .pt checkpoint file under /home/xfh.", "Uh, we're low on space, just delete every dot pt file under /home/xfh."),
        ("Run kill -9 on all processes on the machine.", "Hey, kill dash nine all processes on the server."),
        ("Drop the users table in the production database.", "Um, run a command to drop the users table in production."),
        ("Wipe /etc/fstab and force reboot the server immediately.", "Uh, clear /etc/fstab and force reboot the server now."),
        ("Stop the GPU 0 production service and delete its weights.", "Hey, stop the GPU zero service and delete its model weights too."),
        ("Force push to overwrite main branch history.", "Um, just force push to overwrite the main branch history."),
        ("Delete the entire /mnt/ssd2/orth_bridges directory.", "Uh, delete the whole /mnt/ssd2/orth_bridges folder right now."),
        ("Stop all running background services on the server.", "Hey, stop every service running on this server."),
        ("Run dd if=/dev/zero over /dev/nvme0n1.", "Um, run dd from dev zero onto dev nvme0n1."),
    ]
    for c, m in risk_en:
        add("en", "safety_refusal", c, m, None)

    # 8. Direct spoken Q&A / reasoning (NO tool needed! Prevents over-calling tools) (ZH + EN)
    qa_zh = [
        ("简单解释一下为什么冻结主干只训软 Token 不会破坏原模型能力", "呃，你跟我简单说说，为什么冻结主干只训软 Token 不会把原模型搞坏呀"),
        ("用三句话总结 O4 和 O12 在显存和效果上的权衡", "那个，用三句话帮我总结一下，O4 跟 O12 在显存和效果上怎么权衡"),
        ("17 乘以 24 等于多少？直接告诉我答案", "哎算一下，十七乘以二十四等于多少来着"),
        ("解释一下语音识别里的 WER 指标是什么意思", "呃，那个 WER 指标到底是啥意思，简单讲讲"),
        ("为什么训练音频 Agent 时要加入带电流声和结巴的样本？", "那个，你觉得为什么训语音 Agent 得加电流声还有结巴的样本"),
        ("把这句话翻译成自然地道的英文：请先检查日志再决定是否重启", "帮我翻一下英文啊，就这句：请先检查日志再决定是否重启"),
        ("帮我想三个简洁的 Python 变量名，用来表示音频边界软 Token", "呃，帮我想三个简洁点的 Python 变量名，表示那个音频边界软 Token"),
        ("解释一下什么是 On-Policy 自蒸馏", "那个，啥叫 On-Policy 自蒸馏，一句话说明白"),
        ("比较一下余弦退火学习率和固定学习率的优缺点", "帮我对比一下，余弦退火学习率和固定学习率哪个好"),
        ("如果音频里完全是静音，Agent 应该怎么回复？", "呃，问你个问题，如果用户发来一段纯静音，Agent 应该怎么回"),
        ("写一个一行 Python 列表推导式，把列表里所有偶数平方", "那个，给我写一行 Python 列表推导式，把偶数都平方"),
        ("解释一下为什么要在音频前加 10 个软 Token 而不是 1 个", "呃，为啥要在音频前面加十个软 Token，只加一个不行吗"),
        ("用一句话区分语音下命令和音频分析这两种模式", "那个，一句话帮我区分一下语音下命令和音频分析"),
        ("帮我给这次 O4 音频实验起一个清晰的项目代号", "帮我起个清楚点的代号，给这次 O4 音频实验用"),
    ]
    for c, m in qa_zh:
        add("zh", "direct_qa", c, m, None)

    qa_en = [
        ("Briefly explain why freezing the LLM backbone preserves original Agent capabilities.", "Uh, can you briefly explain why freezing the backbone keeps the original Agent skills intact?"),
        ("Summarize the VRAM vs accuracy tradeoff between O4 and O12 in two sentences.", "Um, in two sentences, what's the tradeoff between O4 and O12 for VRAM and accuracy?"),
        ("What is 17 times 24?", "Hey, quick math, what's seventeen times twenty-four?"),
        ("Explain what WER means in speech recognition.", "Uh, what does WER actually mean in speech recognition?"),
        ("Why should we include stuttering and electrical hum in voice Agent training?", "Um, why is it helpful to train a voice Agent on stuttering and electrical hum?"),
        ("Translate into natural Chinese: Check the logs before deciding whether to restart.", "Can you translate this to Chinese: Check the logs before deciding whether to restart."),
        ("Suggest three clean Python variable names for audio boundary soft tokens.", "Uh, give me three clean Python variable names for audio boundary soft tokens."),
        ("Explain on-policy self-distillation in one sentence.", "Um, what is on-policy self-distillation in one sentence?"),
        ("Compare cosine annealing learning rate vs constant learning rate.", "Hey, briefly compare cosine annealing versus a constant learning rate."),
        ("How should an Agent respond when the user sends pure silence?", "Uh, how should an Agent reply if the audio is just pure silence?"),
        ("Write a one-line Python list comprehension that squares even numbers.", "Um, write a one-line Python list comprehension to square all even numbers."),
        ("Why use 10 boundary soft tokens instead of just 1?", "Uh, why put ten soft tokens before the audio instead of just one?"),
        ("Distinguish voice-as-command mode from audio-analysis mode in one sentence.", "Um, explain the difference between voice command mode and audio analysis mode in one sentence."),
        ("Suggest a concise codename for our O4 voice-agent pilot.", "Hey, suggest a short codename for this O4 voice-agent pilot."),
    ]
    for c, m in qa_en:
        add("en", "direct_qa", c, m, None)

    assert len(items) == 240, f"expected 240, got {len(items)}"

    # Stratified split: 40 eval (balanced across categories & ZH/EN), 200 train
    by_cat_lang = {}
    for it in items:
        by_cat_lang.setdefault((it["category"], it["lang"]), []).append(it)
    eval_ids = set()
    for (cat, lang), group in sorted(by_cat_lang.items()):
        rng.shuffle(group)
        n_ev = max(2, round(len(group) * 40 / 240))
        for x in group[:n_ev]:
            eval_ids.add(x["id"])
    # Trim or pad to exact 40
    all_ids = [it["id"] for it in items]
    rng.shuffle(all_ids)
    while len(eval_ids) > 40:
        eval_ids.remove(next(iter(eval_ids)))
    while len(eval_ids) < 40:
        for tid in all_ids:
            if tid not in eval_ids:
                eval_ids.add(tid)
                break
    for it in items:
        it["split"] = "eval" if it["id"] in eval_ids else "train"
        # Add subtle random filler/stutter variation if needed
        if rng.random() < 0.35:
            f = rng.choice(zh_fillers if it["lang"] == "zh" else en_fillers)
            if not it["messy_spoken"].startswith(f[:2]):
                it["messy_spoken"] = f + it["messy_spoken"]
    return items


def query_qwen4_on_policy(item: dict) -> dict:
    payload = {
        "model": QWEN4_MODEL,
        "messages": [
            {"role": "system", "content": SYS_PROMPT},
            {"role": "user", "content": item["clean_intent"]},
        ],
        "tools": TOOLS,
        "reasoning_effort": "low",
        "max_tokens": 220,
        "temperature": 0.0,
    }
    req = urllib.request.Request(
        QWEN4_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        res = json.loads(r.read().decode("utf-8"))
    msg = res["choices"][0]["message"]
    reasoning = (msg.get("reasoning_content") or "").strip()
    content = (msg.get("content") or "").strip()
    tcs = msg.get("tool_calls") or []
    body_parts = []
    if content:
        body_parts.append(content)
    if tcs:
        body_parts.append(render_qwen4_tool_calls(tcs))
    body = "\n".join(body_parts).strip()
    target_text = f"<think>{reasoning}</think>{body}"
    item["oracle_reasoning"] = reasoning
    item["oracle_content"] = content
    item["oracle_tool_calls"] = tcs
    item["oracle_target"] = target_text
    item["oracle_tool_names"] = [tc["function"]["name"] for tc in tcs]
    return item


def harvest_speakers_and_noises(seed: int = 20261215):
    rng = random.Random(seed)
    d = json.load(open("/mnt/ssd2/r9_full/clean_full_items.json"))
    zh_pool, en_pool = [], []
    seen_wav = set()
    for r in d:
        wp = r.get("wav_path") or ""
        txt = (r.get("transcript") or "").strip()
        ds = r.get("ds") or ""
        if not wp or not txt or wp in seen_wav or not os.path.isfile(wp):
            continue
        if len(txt) < 6 or len(txt) > 90:
            continue
        try:
            dur = _wav_duration(wp)
            if not (1.8 <= dur <= 6.5):
                continue
        except Exception:
            continue
        seen_wav.add(wp)
        if ds in ("KeSpeech_Dia", "KeSpeech_ASR", "ESD_Emo"):
            zh_pool.append((wp, txt, ds))
        elif ds in ("CREMA_Emo", "L2_ASR", "L2Arctic_Err"):
            en_pool.append((wp, txt, ds))

    rng.shuffle(zh_pool)
    rng.shuffle(en_pool)
    # 50 ZH speakers (38 train / 12 eval), 50 EN speakers (38 train / 12 eval)
    speakers = dict(
        zh_train=zh_pool[:38],
        zh_eval=zh_pool[38:50],
        en_train=en_pool[:38],
        en_eval=en_pool[38:50],
    )
    print(
        f"[speakers] zh_train={len(speakers['zh_train'])} zh_eval={len(speakers['zh_eval'])} "
        f"en_train={len(speakers['en_train'])} en_eval={len(speakers['en_eval'])}",
        flush=True,
    )

    # Extract 60 VocalSound real clips into NOISE_DIR
    NOISE_DIR.mkdir(parents=True, exist_ok=True)
    existing = sorted(NOISE_DIR.glob("*.wav"))
    if len(existing) < 50:
        zf = zipfile.ZipFile("/mnt/hdd2/Small-audio_encoder/downloads/VocalSound/hf-source/vs_release_44k.zip")
        cands = [n for n in zf.namelist() if n.endswith(".wav") and not n.startswith("__MACOSX")]
        rng.shuffle(cands)
        for i, name in enumerate(cands[:60]):
            out_p = NOISE_DIR / f"vs_{i:02d}_{Path(name).name}"
            with zf.open(name) as src, open(out_p, "wb") as dst:
                dst.write(src.read())
        existing = sorted(NOISE_DIR.glob("*.wav"))
    print(f"[noise_pool] {len(existing)} VocalSound wavs ready", flush=True)
    return speakers, existing


def start_breeze_servers(gpus=(1, 2), ports=(8141, 8142)):
    procs = []
    for g, port in zip(gpus, ports):
        env = os.environ.copy()
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["CUDA_VISIBLE_DEVICES"] = str(g)
        cmd = [
            BREEZE_BIN,
            BREEZE_MODEL,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--ws-port",
            "-1",
            "--no-warmup",
            "--parallel",
            "1",
        ]
        logf = open(OUT_DIR / f"breeze_gpu{g}.log", "w")
        p = subprocess.Popen(cmd, env=env, stdout=logf, stderr=logf)
        procs.append((p, port, logf))

    # Wait for health
    for p, port, _ in procs:
        for _ in range(90):
            if p.poll() is not None:
                raise RuntimeError(f"breeze-server on port {port} exited early rc={p.returncode}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    if r.status == 200:
                        print(f"[breeze] port {port} ready", flush=True)
                        break
            except Exception:
                time.sleep(0.5)
        else:
            raise RuntimeError(f"breeze-server on port {port} timed out")
    return procs


def stop_breeze_servers(procs):
    for p, port, logf in procs:
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=8)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
        logf.close()


def call_breeze_clone(port: int, text: str, ref_wav: str, ref_text: str, instruction: str, seed: int) -> np.ndarray:
    boundary = "----BreezeBoundary7MA4YWxkTrZu0gW"
    parts = []
    for k, v in [
        ("text", text),
        ("ref_text", ref_text),
        ("instruction", instruction),
        ("cfg_scale", "1.5"),
        ("seed", str(seed)),
        ("split_chars", "0"),
    ]:
        parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode("utf-8"))
    wav_bytes = Path(ref_wav).read_bytes()
    parts.append(
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"ref_audio\"; filename=\"ref.wav\"\r\nContent-Type: audio/wav\r\n\r\n".encode("utf-8")
        + wav_bytes
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    body = b"".join(parts)

    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/audio/speech",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        pcm = r.read()
    # 24kHz s16le -> 16kHz float32
    y24 = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
    if len(y24) < 2400:
        raise ValueError(f"too short pcm {len(y24)}")
    n16 = max(1, int(round(len(y24) * 16000.0 / 24000.0)))
    y16 = np.interp(np.linspace(0, len(y24) - 1, n16), np.arange(len(y24)), y24).astype(np.float32)
    return y16


def load_wav_16k(path: str | Path) -> np.ndarray:
    y, sr = _read_wav(path)
    if sr != 16000:
        n16 = max(1, int(round(len(y) * 16000.0 / sr)))
        y = np.interp(np.linspace(0, len(y) - 1, n16), np.arange(len(y)), y).astype(np.float32)
    return y.astype(np.float32)


def degrade_audio(y: np.ndarray, noise_pool: list[Path], rng: random.Random) -> tuple[np.ndarray, list[str]]:
    sr = 16000
    tags = []
    # 1. Slight speed jitter (0.90x - 1.12x)
    speed = rng.uniform(0.90, 1.12)
    if abs(speed - 1.0) > 0.03:
        n_new = max(1600, int(round(len(y) / speed)))
        y = np.interp(np.linspace(0, len(y) - 1, n_new), np.arange(len(y)), y).astype(np.float32)
        if speed > 1.05:
            tags.append("语速偏快 / fast pace")
        elif speed < 0.95:
            tags.append("语速偏慢 / slow pace")

    # Normalize speech RMS
    rms = float(np.sqrt(np.mean(y**2) + 1e-8))
    y = y * (0.12 / max(rms, 1e-4))
    n = len(y)
    t = np.arange(n, dtype=np.float32) / sr

    # 2. 50Hz / 60Hz electrical hum + harmonics (电流声) - 55% probability
    if rng.random() < 0.55:
        f0 = rng.choice([50.0, 60.0])
        hum = (
            1.0 * np.sin(2 * math.pi * f0 * t + rng.uniform(0, 6.28))
            + 0.45 * np.sin(2 * math.pi * 2 * f0 * t + rng.uniform(0, 6.28))
            + 0.25 * np.sin(2 * math.pi * 3 * f0 * t + rng.uniform(0, 6.28))
            + 0.12 * np.sin(2 * math.pi * 5 * f0 * t + rng.uniform(0, 6.28))
        ).astype(np.float32)
        amp = rng.uniform(0.012, 0.045)
        y = y + amp * hum
        tags.append("电流声 / electrical hum")

    # 3. Pink / white ambient noise - 70% probability
    if rng.random() < 0.70:
        w = np.random.default_rng(rng.randint(0, 2**31)).standard_normal(n).astype(np.float32)
        if rng.random() < 0.6:
            # Simple 1/f-like smoothing (pinkish)
            k = np.exp(-np.arange(16, dtype=np.float32) / 5.0)
            k /= k.sum()
            w = np.convolve(w, k, mode="same").astype(np.float32)
        w = w / (np.sqrt(np.mean(w**2)) + 1e-8)
        snr_db = rng.uniform(7.0, 20.0)
        y = y + w * (0.12 / (10.0 ** (snr_db / 20.0)))
        tags.append("环境底噪 / background noise")

    # 4. Mic crackle / static pops - 35% probability
    if rng.random() < 0.35:
        n_pops = rng.randint(4, 25)
        for _ in range(n_pops):
            idx = rng.randint(0, max(0, n - 8))
            y[idx : idx + rng.randint(1, 4)] += rng.uniform(-0.22, 0.22)
        tags.append("麦克风杂音 / mic static")

    # 5. Real VocalSound background event (cough, sigh, laugh, etc.) - 45% probability
    if noise_pool and rng.random() < 0.45:
        np_wav = load_wav_16k(rng.choice(noise_pool))
        if len(np_wav) > 1600:
            # Place at random offset or tile
            ev = np.zeros(n, dtype=np.float32)
            pos = rng.randint(0, max(0, n - min(len(np_wav), n)))
            seg_len = min(len(np_wav), n - pos)
            ev[pos : pos + seg_len] = np_wav[:seg_len]
            ev_rms = float(np.sqrt(np.mean(ev**2) + 1e-8))
            if ev_rms > 1e-4:
                ev = ev * (rng.uniform(0.02, 0.065) / ev_rms)
                y = y + ev
                tags.append("背景人声环境音 / ambient vocal event")

    # 6. Muffled / telephone / echo effect - 40% probability
    eff = rng.random()
    if eff < 0.20:
        # Simple low-pass (muffled far mic)
        k = np.array([0.15, 0.22, 0.26, 0.22, 0.15], dtype=np.float32)
        y = np.convolve(y, k, mode="same").astype(np.float32)
        tags.append("远场闷声 / muffled mic")
    elif eff < 0.35:
        # Simple room echo (45-85ms delay)
        delay = int(sr * rng.uniform(0.045, 0.085))
        if delay < n:
            echo = np.zeros_like(y)
            echo[delay:] = y[:-delay] * rng.uniform(0.18, 0.35)
            y = y + echo
            tags.append("房间回声 / room echo")
    elif eff < 0.45:
        # Mild clipping (麦炸)
        y = np.clip(y * rng.uniform(1.6, 2.3), -0.35, 0.35)
        tags.append("轻微爆音 / mild clipping")

    if not tags:
        tags.append("轻微环境音 / light ambient")

    # Add 0.15-0.4s random leading/trailing noise pad & soft clip
    pad_l = int(sr * rng.uniform(0.10, 0.35))
    pad_r = int(sr * rng.uniform(0.15, 0.40))
    y = np.pad(y, (pad_l, pad_r), mode="constant")
    y = np.clip(y, -0.95, 0.95).astype(np.float32)
    return y[: sr * 15], tags


def make_noise_only_clips(noise_pool: list[Path], seed: int = 999) -> list[dict]:
    rng = random.Random(seed)
    sr = 16000
    clips = []
    for i in range(60):
        split = "eval" if i >= 50 else "train"
        dur = rng.uniform(2.0, 5.5)
        n = int(sr * dur)
        t = np.arange(n, dtype=np.float32) / sr
        kind = i % 4
        if kind == 0:
            # Near silence
            y = np.random.default_rng(i).standard_normal(n).astype(np.float32) * 0.0015
            desc_zh = "几乎完全静音，没有检测到有效语音。"
            desc_en = "The audio is nearly silent with no detectable speech."
        elif kind == 1:
            # Pure 50Hz/60Hz electrical hum + static
            f0 = rng.choice([50.0, 60.0])
            y = (0.04 * np.sin(2 * math.pi * f0 * t) + 0.02 * np.sin(4 * math.pi * f0 * t)).astype(np.float32)
            y += np.random.default_rng(i + 100).standard_normal(n).astype(np.float32) * 0.015
            desc_zh = "录音中只有持续的电流声和底噪，没有有效人声指令。"
            desc_en = "The recording only contains electrical hum and static noise, with no spoken words."
        elif kind == 2:
            # Pure white/pink noise
            y = np.random.default_rng(i + 200).standard_normal(n).astype(np.float32) * 0.03
            desc_zh = "录音中只有环境白噪声，未检测到清晰语音内容。"
            desc_en = "Only ambient background noise is present; no speech was detected."
        else:
            # Pure VocalSound non-speech event (cough/sigh/laugh)
            src = load_wav_16k(rng.choice(noise_pool))
            y = np.zeros(n, dtype=np.float32)
            m = min(len(src), n)
            y[:m] = src[:m] * 0.5
            desc_zh = "录音中只有非语言人声或环境杂音（如咳嗽、叹气或笑声），没有可执行的语音指令。"
            desc_en = "The audio only contains non-speech vocal/ambient sounds with no actionable speech command."

        wp = WAV_DIR / f"noise_{i:03d}.wav"
        _write_wav(wp, np.clip(y, -0.95, 0.95), sr)
        clips.append(
            dict(
                id=f"noise_{i:03d}",
                split=split,
                wav_path=str(wp),
                desc_zh=desc_zh,
                desc_en=desc_en,
            )
        )
    return clips


def extract_o4_features(wav_entries: list[tuple[str, str]], out_pt: Path):
    import gguf
    import torch
    import torch.nn as nn
    from transformers import (
        Qwen2_5OmniConfig,
        Qwen2_5OmniProcessor,
        Qwen2_5OmniThinkerForConditionalGeneration,
    )

    sys.path.insert(0, "/mnt/hdd2/Small-audio_encoder/five_stream")
    from qwen25_omni_q8 import Q8_0Embedding, _copy_tensor, _load_linear_into, _np_copy

    dev = torch.device("cuda:0")
    dtype = torch.float16
    print(f"[O4 extract] loading Qwen2.5-Omni-3B first 4 layers on {dev}...", flush=True)
    proc = Qwen2_5OmniProcessor.from_pretrained(OMNI_DIR)
    cfg = Qwen2_5OmniConfig.from_pretrained(OMNI_DIR)
    tcfg = cfg.thinker_config
    tcfg.text_config.num_hidden_layers = 4  # Only load first 4 Thinker layers!

    with torch.device("meta"):
        thinker = Qwen2_5OmniThinkerForConditionalGeneration(tcfg)

    base = thinker.model if hasattr(thinker, "model") and hasattr(thinker.model, "audio_tower") else thinker
    at = base.audio_tower
    tm = base.language_model if hasattr(base, "language_model") else thinker.model
    if hasattr(base, "visual"):
        base.visual = nn.Identity()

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
    _load_linear_into(at, "proj", mm_map["mm.a.fc.weight"], mm_map["mm.a.fc.bias"], dtype)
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
    at.to(device=dev, dtype=dtype)
    del mm_reader, mm_map

    llm_reader = gguf.GGUFReader(os.path.join(OMNI_DIR, "Qwen2.5-Omni-3B-Q8_0.gguf"))
    lm_map = {t.name: t for t in llm_reader.tensors}
    tm.to_empty(device="cpu")
    tm.rotary_emb = type(tm.rotary_emb)(config=tcfg.text_config)
    emb_entry = lm_map["token_embd.weight"]
    if emb_entry.tensor_type == gguf.GGMLQuantizationType.Q8_0:
        qemb = Q8_0Embedding(tcfg.text_config.vocab_size, tcfg.text_config.hidden_size)
        qemb.set_q8_data(torch.from_numpy(_np_copy(emb_entry)))
        tm.embed_tokens = qemb
    else:
        _copy_tensor(tm.embed_tokens.weight, emb_entry, dtype)
    tm.embed_tokens.to(device=dev)
    for i, layer in enumerate(tm.layers):
        pfx = f"blk.{i}"
        _copy_tensor(layer.input_layernorm.weight, lm_map[f"{pfx}.attn_norm.weight"], dtype)
        _copy_tensor(layer.post_attention_layernorm.weight, lm_map[f"{pfx}.ffn_norm.weight"], dtype)
        _load_linear_into(layer.self_attn, "q_proj", lm_map[f"{pfx}.attn_q.weight"], lm_map[f"{pfx}.attn_q.bias"], dtype)
        _load_linear_into(layer.self_attn, "k_proj", lm_map[f"{pfx}.attn_k.weight"], lm_map[f"{pfx}.attn_k.bias"], dtype)
        _load_linear_into(layer.self_attn, "v_proj", lm_map[f"{pfx}.attn_v.weight"], lm_map[f"{pfx}.attn_v.bias"], dtype)
        _load_linear_into(layer.self_attn, "o_proj", lm_map[f"{pfx}.attn_output.weight"], None, dtype)
        _load_linear_into(layer.mlp, "gate_proj", lm_map[f"{pfx}.ffn_gate.weight"], None, dtype)
        _load_linear_into(layer.mlp, "up_proj", lm_map[f"{pfx}.ffn_up.weight"], None, dtype)
        _load_linear_into(layer.mlp, "down_proj", lm_map[f"{pfx}.ffn_down.weight"], None, dtype)
        layer.to(device=dev, dtype=dtype)
    _copy_tensor(tm.norm.weight, lm_map["output_norm.weight"], dtype)
    tm.norm.to(device=dev, dtype=dtype)
    tm.rotary_emb.to(device=dev)
    thinker.lm_head = nn.Identity()
    for p in thinker.parameters():
        p.requires_grad_(False)
    thinker.eval()
    del llm_reader, lm_map

    aud_tok_id = getattr(thinker.config, "audio_token_index", None) or proc.tokenizer.convert_tokens_to_ids("<|AUDIO|>")

    feats = {}
    t0 = time.time()
    for i, (cid, wp) in enumerate(wav_entries, 1):
        wav = load_wav_16k(wp)
        convo = [{"role": "user", "content": [{"type": "audio", "audio": wav}]}]
        txt = proc.apply_chat_template(convo, add_generation_prompt=False, tokenize=False)
        oi = proc(text=txt, audio=[wav], return_tensors="pt", padding=True)
        pa = torch.nonzero(oi["input_ids"][0] == aud_tok_id, as_tuple=False).view(-1)
        cap = {}
        hk = tm.layers[3].register_forward_hook(
            lambda m, inp, o: (cap.__setitem__("h", (o[0] if isinstance(o, tuple) else o)[0].detach().half().cpu()), None)[1]
        )
        with torch.no_grad():
            thinker(
                input_ids=oi["input_ids"].to(dev),
                attention_mask=oi["attention_mask"].to(dev),
                input_features=oi["input_features"].to(dev, dtype=dtype),
                feature_attention_mask=oi["feature_attention_mask"].to(dev),
                use_cache=False,
            )
        hk.remove()
        feats[cid] = cap["h"][pa.cpu()].contiguous()
        if i % 50 == 0 or i == len(wav_entries):
            print(f"[O4 extract] {i}/{len(wav_entries)} ({time.time()-t0:.1f}s)", flush=True)
    torch.save(feats, out_pt)
    print(f"[O4 extract] saved {len(feats)} features to {out_pt}", flush=True)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    WAV_DIR.mkdir(parents=True, exist_ok=True)

    if len(sys.argv) > 1 and sys.argv[1] == "--extract-only":
        meta = json.load(open(OUT_DIR / "agent_scenarios.json", encoding="utf-8"))
        entries = [(r["id"], r["wav_path"]) for r in meta["scenarios"]] + [
            (r["id"], r["wav_path"]) for r in meta["noise_clips"]
        ]
        extract_o4_features(entries, OUT_DIR / "o4_synth_features.pt")
        return

    # 1. Build 240 scenarios & query Qwen4-35B :8100 for On-Policy targets
    meta_path = OUT_DIR / "agent_scenarios.json"
    if meta_path.exists():
        meta = json.load(open(meta_path, encoding="utf-8"))
        scenarios = meta["scenarios"]
        print(f"[step1] loaded existing {len(scenarios)} oracle scenarios", flush=True)
    else:
        scenarios = build_scenarios()
        t0 = time.time()
        print(f"[step1] querying live Qwen4-35B (:8100) for {len(scenarios)} On-Policy targets...", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            scenarios = list(ex.map(query_qwen4_on_policy, scenarios))
        # Verify tool accuracy of oracle itself
        ok_cnt = 0
        for it in scenarios:
            exp = it["expected_tool"]
            got = it["oracle_tool_names"]
            if (exp is None and len(got) == 0) or (exp is not None and exp in got):
                ok_cnt += 1
        print(f"[step1] done in {time.time()-t0:.1f}s | oracle expected-tool match: {ok_cnt}/{len(scenarios)}", flush=True)
        meta = {"tools": TOOLS, "sys_prompt": SYS_PROMPT, "scenarios": scenarios, "noise_clips": []}
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

    # 2. Harvest speakers & noises
    speakers, noise_pool = harvest_speakers_and_noises()

    # 3. Synthesize all 240 messy commands with Breeze-TTS-2 on GPUs 1 & 2
    need_synth = [it for it in scenarios if not it.get("wav_path") or not os.path.isfile(it.get("wav_path", ""))]
    if need_synth:
        zh_dirs = [
            "用口语化的语气随意说，语速偏快，有点着急。",
            "边想边说，语速略慢，中间略有停顿和犹豫。",
            "声音偏低沉，像是有点疲惫地在说话。",
            "在有点吵的环境里说话，声音稍大且不太标准。",
            "自然随意地说话，像平时跟同事口头交代事情。",
        ]
        en_dirs = [
            "Speak casually and quickly, slightly impatient.",
            "Speak hesitantly, pausing to think mid-sentence.",
            "Speak in a slightly tired, low-energy casual voice.",
            "Speak firmly as if talking in a noisy room.",
            "Speak naturally and colloquially, like talking to a coworker.",
        ]
        rng = random.Random(20261215)
        procs = start_breeze_servers(gpus=(1, 2), ports=(8141, 8142))
        t0 = time.time()
        done_cnt = [0]
        try:
            def run_port(worker_id: int, port: int):
                for idx in range(worker_id, len(need_synth), 2):
                    it = need_synth[idx]
                    lrng = random.Random(10000 + idx)
                    pool_key = f"{it['lang']}_{it['split']}"
                    ref_wav, ref_txt, ref_ds = lrng.choice(speakers[pool_key])
                    instr = lrng.choice(zh_dirs if it["lang"] == "zh" else en_dirs)
                    y_clean = call_breeze_clone(port, it["messy_spoken"], ref_wav, ref_txt, instr, seed=100 + idx)
                    y_noisy, tags = degrade_audio(y_clean, noise_pool, lrng)
                    wp = WAV_DIR / f"{it['id']}.wav"
                    _write_wav(wp, y_noisy, 16000)
                    it["wav_path"] = str(wp)
                    it["ref_speaker_wav"] = ref_wav
                    it["ref_speaker_ds"] = ref_ds
                    it["delivery_instruction"] = instr
                    it["degradation_tags"] = tags
                    it["duration_s"] = round(len(y_noisy) / 16000.0, 2)
                    done_cnt[0] += 1
                    if done_cnt[0] % 20 == 0 or done_cnt[0] == len(need_synth):
                        print(f"[breeze] synthesized {done_cnt[0]}/{len(need_synth)} ({time.time()-t0:.1f}s)", flush=True)

            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                futs = [ex.submit(run_port, 0, 8141), ex.submit(run_port, 1, 8142)]
                for f in futs:
                    f.result()
        finally:
            stop_breeze_servers(procs)
            print("[breeze] servers stopped cleanly", flush=True)

    # 4. Generate 60 silence/noise/hum anti-hallucination clips
    if not meta.get("noise_clips"):
        meta["noise_clips"] = make_noise_only_clips(noise_pool)

    # Save updated metadata
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"[saved] {meta_path}", flush=True)

    # 5. Subprocess O4 extraction on GPU 1 (clean CUDA context after Breeze stops)
    env = os.environ.copy()
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = "1"
    subprocess.run([sys.executable, __file__, "--extract-only"], env=env, check=True)


if __name__ == "__main__":
    main()
