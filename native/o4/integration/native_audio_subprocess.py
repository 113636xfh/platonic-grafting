"""Resident `strata-audio --serve` driver: WAV in, validated SVE3 record out.

One child process per instance, reused across requests. Requests are serialized by the
parent; the child is single-threaded with respect to the pipe. Any transport error
terminates the child, and the next request starts a fresh one.

    from native_audio_subprocess import O4Serve
    with O4Serve("strata-audio", "o4_native-f16.gguf", workdir="tmp", backend="gpu", device="3") as enc:
        path, n_rows = enc.encode("clip.wav")     # clip.wav: 16 kHz PCM16 mono WAV

The engine that consumes the record must implement SVE3_CONTRACT.md §2.
"""

from __future__ import annotations

import array
import json
import os
import queue
import subprocess
import threading
import wave
from pathlib import Path

from sve3 import HEADER_BYTES, SVE3Error, validate

MIN_SAMPLES = 480          # 30 ms at 16 kHz
MAX_SAMPLES = 4_800_000    # 300 s at 16 kHz


def write_pcm16_wav(path, samples, sample_rate: int = 16000) -> int:
    """Write mono PCM16 WAV from float (-1..1) or int samples. Returns the sample count."""
    if isinstance(samples, (bytes, bytearray, memoryview)):
        pcm = bytes(samples)
    else:
        ints = array.array("h", (max(-32768, min(32767, int(round(float(s) * 32768)))) for s in samples))
        pcm = ints.tobytes()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out), "wb") as w:
        w.setparams((1, 2, int(sample_rate), 0, "NONE", ""))
        w.writeframes(pcm)
    return len(pcm) // 2


class O4Serve:
    """A persistent encoder subprocess. Owns its temp directory and its child's lifetime."""

    def __init__(self, exe, model, workdir, *, backend: str = "cpu", device: str = "0",
                 threads: int = 6, timeout_s: float = 300.0, expect_width: int | None = None):
        self.exe = Path(exe).resolve()
        self.model = Path(model).resolve()
        self.dir = Path(workdir)
        self.dir.mkdir(parents=True, exist_ok=True)
        if backend not in ("cpu", "gpu"):
            raise ValueError("backend must be 'cpu' or 'gpu'")
        self.backend = backend
        self.device = str(device)
        self.threads = int(threads)
        self.timeout = float(timeout_s)
        self.expect_width = expect_width          # pass hc * n_embd to pin the host geometry
        self.proc = None
        self.replies: queue.Queue | None = None
        # encode() takes this and then calls start(), which takes it again: a plain Lock
        # would deadlock silently on the first request, so it has to be re-entrant.
        self.lock = threading.RLock()

    # ---------- lifecycle ----------

    def __enter__(self) -> "O4Serve":
        self.start()
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self) -> None:
        with self.lock:
            if self.alive():
                return
            self.proc = subprocess.Popen(
                [str(self.exe), "--model", str(self.model), "--backend", self.backend,
                 "--device", self.device, "--threads", str(self.threads), "--serve"],
                cwd=str(self.dir), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                text=True, encoding="utf-8",
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            self.replies = queue.Queue()
            threading.Thread(target=self._pump, args=(self.proc.stdout, self.replies),
                             daemon=True).start()
            self._expect_ready()

    def _pump(self, pipe, sink: "queue.Queue") -> None:
        # `sink` is passed in, not read off self: _stop() clears self.replies, and a pump
        # thread still draining the closed pipe would then crash in the background.
        with pipe:
            for line in pipe:
                sink.put(line.strip())
        sink.put(None)

    def _read(self) -> str:
        try:
            line = self.replies.get(timeout=self.timeout)
        except queue.Empty:
            raise RuntimeError(f"strata-audio timed out after {self.timeout}s") from None
        if line is None:
            raise RuntimeError("strata-audio exited unexpectedly (read its stderr)")
        return line

    def _expect_ready(self) -> None:
        try:
            if self._read() != "ready":
                raise RuntimeError("unexpected strata-audio handshake")
        except BaseException:
            self._stop()
            raise

    def _stop(self) -> None:
        p, self.proc = self.proc, None
        self.replies = None
        if p is None:
            return
        try:
            p.stdin.close()
        except (BrokenPipeError, OSError):
            pass
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()

    def close(self) -> None:
        with self.lock:
            self._stop()

    # ---------- one encode ----------

    def encode(self, wav_path, out_path=None, *, keep_output: bool = True) -> tuple[Path, int]:
        """Encode one 16 kHz PCM16 mono WAV. Returns (record path, n_rows)."""
        src = Path(wav_path)
        if not src.is_file():
            raise FileNotFoundError(str(src))
        with wave.open(str(src), "rb") as w:
            if w.getnchannels() != 1 or w.getsampwidth() != 2 or w.getframerate() != 16000:
                raise ValueError("input WAV must be 16 kHz mono PCM16")
            n = w.getnframes()
        if not MIN_SAMPLES <= n <= MAX_SAMPLES:
            raise ValueError(f"audio must be between 30 ms and 300 s, got {n} samples")

        target = Path(out_path).resolve() if out_path is not None else (self.dir / (src.stem + ".sve3")).resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        self.start()                                # outside the request lock
        # The child runs with cwd=self.dir, so it takes and writes names relative to it.
        child_out = self.dir / target.name
        staged = None
        try:
            rel_in = src.resolve().relative_to(self.dir.resolve())
        except ValueError:
            staged = self.dir / f"{src.stem}-{os.getpid()}.wav"
            staged.write_bytes(src.read_bytes())
            rel_in = staged.name

        with self.lock:
            try:
                self.proc.stdin.write(f"{rel_in}\t{child_out.name}\n")
                self.proc.stdin.flush()
                meta = json.loads(self._read())
                n_rows = int(meta["sve3_rows"])
                if n_rows != int(meta["audio_tokens"]) + 7:
                    raise SVE3Error(f"sve3_rows={n_rows} != audio_tokens+7")
                head = validate(child_out, expect_rows=n_rows, expect_width=self.expect_width)
                if head["inject_layer"] != 2:
                    raise SVE3Error(f"unexpected inject_layer={head['inject_layer']}")
                if child_out != target:
                    import shutil
                    shutil.copy2(child_out, target)
                    child_out.unlink(missing_ok=True)
                return target, n_rows
            except BaseException:
                self._stop()                      # a failed request voids the child
                if not keep_output:
                    child_out.unlink(missing_ok=True)
                    target.unlink(missing_ok=True)
                raise
            finally:
                if staged is not None:
                    staged.unlink(missing_ok=True)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="encode one WAV into an SVE3 record")
    ap.add_argument("--exe", default="strata-audio")
    ap.add_argument("--model", required=True)
    ap.add_argument("--wav", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--backend", default="cpu", choices=["cpu", "gpu"])
    ap.add_argument("--device", default="0")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--width", type=int, default=None, help="hc * n_embd of the target host")
    a = ap.parse_args()

    with O4Serve(a.exe, a.model, workdir=".", backend=a.backend, device=a.device,
                 threads=a.threads, expect_width=a.width) as enc:
        path, rows = enc.encode(a.wav, a.out)
    print(json.dumps(validate(path, expect_rows=rows), indent=1))
