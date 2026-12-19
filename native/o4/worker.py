"""Single persistent O4 subprocess. Only the optional Strata decoder needs NumPy."""
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import threading
import uuid
import wave


class O4Worker:
    _mode = "sve3_o4"
    no_default_prompt = True

    def __init__(self, model, output_dir, backend="auto", device=0, threads=6,
                 executable=None, decode=None):
        model = Path(model).resolve()
        binary = executable or model.with_name("strata-audio.exe" if os.name == "nt" else "strata-audio")
        self.directory = Path(output_dir).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.decode = decode
        self.lock = threading.Lock()
        self.process = subprocess.Popen(
            [str(binary), "--model", str(model), "--backend", backend, "--device", str(device),
             "--threads", str(threads), "--serve"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8",
            cwd=self.directory, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if self.process.stdout.readline().strip() != "ready":
            self.close()
            raise RuntimeError("O4 worker failed to load")

    def encode(self, source, keep=()):
        with self.lock, tempfile.TemporaryDirectory(dir=self.directory) as temp:
            wav = Path(temp) / "in.wav"
            if self.decode:
                pcm = self.decode(source)
                with wave.open(str(wav), "wb") as writer:
                    writer.setparams((1, 2, 16000, 0, "NONE", ""))
                    writer.writeframes((pcm*32768).round().clip(-32768,32767).astype("<i2").tobytes())
            elif isinstance(source, bytes):
                wav.write_bytes(source)
            else:
                wav.write_bytes(Path(source).read_bytes())
            out = self.directory / (uuid.uuid4().hex + ".sve3")
            p = self.process
            p.stdin.write(f"{wav.relative_to(self.directory)}\t{out.name}\n")
            p.stdin.flush()
            line = p.stdout.readline()
            if not line:
                raise RuntimeError(f"O4 worker stopped with code {p.wait()}")
            self.last = json.loads(line)
            n = self.last["sve3_rows"]
            with out.open("rb") as f:
                if (struct.unpack("<4s4i",f.read(20)) != (b"SVE3",n,2,3,8192)
                        or out.stat().st_size != 20+n*8192*4 or n != self.last["audio_tokens"]+7):
                    raise ValueError("Invalid SVE3 output")
            return out,n

    def close(self):
        with self.lock:
            p = self.process
            p.stdin.close()
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
            p.stdout.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def strata_decode(source):
    from serve.audio_encoder import AudioEncoder, decode_audio_bytes
    raw = source if isinstance(source,bytes) else AudioEncoder.load(source)
    return decode_audio_bytes(raw, target_sr=16000)
