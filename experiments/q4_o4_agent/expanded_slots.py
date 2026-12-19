"""Two matched prompts on synthetic speech. The model only sees the waveform and tool schemas."""

from pathlib import Path
import json
import base64
import subprocess
import io
import wave
import sys

HERE = Path(__file__).resolve().parent
P = HERE.parents[1] / "results/q4_o4_agent/expanded"
cases = json.loads((P / "fixtures.json").read_bytes())
clips = []
for i in range(len(cases)):
    b = (P / "slot_voice" / f"{i}.wav").read_bytes()
    with wave.open(io.BytesIO(b)) as w:
        assert (
            w.getframerate() == 16000
            and w.getsampwidth() == 2
            and w.getnchannels() == 1
            and any(w.readframes(w.getnframes()))
        )
    clips.append(base64.b64encode(b).decode())
assert len(set(clips)) == 24
remote = (
    (HERE / "review_eval.py").read_text(encoding="utf8")
    + "\nclips="
    + repr(clips)
    + "\nfixtures="
    + repr(cases)
    + """
policy='For direct voice requests, check the final intent and exact identifier before calling a tool. Apply corrections and ignore negated alternatives. If the user cancels, do not call any tool. Ask for clarification if the number is unclear.'
for i,(_,k,n) in enumerate(fixtures):
 for cond in (['base','verify'] if i%2 else ['verify','base']):
  history=[dict(role='system',content=policy)] if cond=='verify' else []
  run('slot',i,cond,[audio(base64.b64decode(clips[i]))],[k,n] if k else None,'low',True,history)
"""
)
mode = sys.argv[1] if len(sys.argv) > 1 else "slots"
if mode == "readback":
    remote = (
        remote.split("policy='For direct voice requests")[0]
        + """
policy='For a direct voice command, first briefly repeat the requested operation and the identifier you heard, including any correction, in the user language. Then call the matching tool once with the final intended ID. If cancelled or unclear, do not call any tool. Never call a tool for an earlier or negated number.'
for i,(_,k,n) in enumerate(fixtures):
 run('readback',i,'readback',[audio(base64.b64decode(clips[i]))],[k,n] if k else None,'low',True,[dict(role='system',content=policy)])
"""
    )
if mode == "check":
    remote = (
        remote.split("policy='For direct voice requests")[0]
        + """
instruction='Identify the final requested action in the recording. Do not take action. If cancelled or unclear reply NONE. Otherwise reply exactly TICKET or STOCK followed by one space and the final numeric ID in digits. Use the corrected number when the speaker changes it. Ignore negated alternatives.'
for i,(_,k,n) in enumerate(fixtures):
 run('check',i,'extract',[audio(base64.b64decode(clips[i])),text(instruction)],k.upper()+' '+str(n) if k else 'NONE','low')
"""
    )
if mode == "transcribe":
    remote = (
        remote.split("policy='For direct voice requests")[0]
        + """
for i,(_,k,n) in enumerate(fixtures):
 run('transcribe',i,'recording',[audio(base64.b64decode(clips[i])),text('Transcribe this recording verbatim in its original language, including hesitations, negation, corrections and cancellations. Write numbers in digits. Do not execute anything.')],None,'off')
"""
    )
if mode == "replay":
    transcripts = [
        json.loads(line) for line in (P / "transcribe.jsonl").read_bytes().splitlines()
    ]
    assert len(transcripts) == 24 and not any("error" in x for x in transcripts)
    remote = (
        remote.split("clips=")[0]
        + "\nfixtures="
        + repr(cases)
        + "\ntranscripts="
        + repr([x["answer"] for x in transcripts])
        + "\npolicy="
        + repr(remote.split("policy=")[1].splitlines()[0].strip("'"))
        + """
for i,(original,k,n) in enumerate(fixtures):
 for cond,u in [('transcript',transcripts[i]),('oracle',original)]:
  run('replay',i,cond,u,[k,n] if k else None,'low',True,[dict(role='system',content=policy)])
"""
    )
assert mode in ("slots", "check", "transcribe", "replay", "readback")
with (P / (mode + ".jsonl")).open("xb", buffering=0) as f:
    subprocess.run(
        ["ssh", "e5", "~/.venv/bin/python3 - slots"],
        input=remote.encode(),
        stdout=f,
        check=True,
    )
print((P / (mode + ".jsonl")).stat().st_size)
