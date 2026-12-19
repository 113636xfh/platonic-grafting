"""Acceptance test for the runtime bundle.

    python test_accept.py                                   # format-level checks only
    O4_RELEASE_DIR=/path/to/release O4_TEST_WAVS=a.wav,b.wav python test_accept.py

Format-level checks need nothing but numpy. Encoder checks are skipped unless a release
directory (containing `strata-audio` and `o4_native-f16.gguf`) and at least two WAVs are
provided. What they pin:

  * record geometry: n_rows = audio_tokens + 7, width = hc * n_embd, size = 20 + n*w*4
  * the first 5 and last 2 rows are clip-independent (they are the trained soft tokens)
  * the same input encoded twice gives identical rows
  * CPU and CUDA agree to >= 0.9999999 for one clip (F16)
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sve3 import (SVE3Error, SVE3_MAGIC, boundary_rows, read_header, read_rows,
                  whole_clip_cosine, write_sve3, validate)  # noqa: E402

WIDTH, N_ROWS = 8192, 167          # hc*n_embd and audio_tokens+7 of a sample record


def _rows(seed: int = 0, n: int = N_ROWS, width: int = WIDTH) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, width), dtype=np.float32)


class TestRecordFormat(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="sve3-test-"))
        self.addCleanup(shutil.rmtree, self.dir, True)

    def test_round_trip(self):
        rows = _rows()
        path = self.dir / "a.sve3"
        self.assertEqual(write_sve3(path, rows, inject_layer=2), N_ROWS)
        head = validate(path, expect_rows=N_ROWS, expect_width=WIDTH, expect_layer=2)
        self.assertTrue(head["l0_zero"])
        self.assertEqual(head["audio_tokens"], N_ROWS - 7)
        self.assertEqual(os.path.getsize(path), 20 + N_ROWS * WIDTH * 4)
        np.testing.assert_array_equal(read_rows(path), rows)

    def test_bad_inject_layer_rejected(self):
        for bad in (0, 8):
            with self.assertRaises(SVE3Error):
                write_sve3(self.dir / "bad.sve3", _rows(), inject_layer=bad)

    def test_non_finite_rejected(self):
        rows = _rows()
        rows[3, 7] = np.nan
        with self.assertRaises(SVE3Error):
            write_sve3(self.dir / "nan.sve3", rows)

    def test_truncated_body_rejected(self):
        path = self.dir / "cut.sve3"
        write_sve3(path, _rows())
        size = os.path.getsize(path)
        with open(path, "r+b") as f:
            f.truncate(size - 4096)
        with self.assertRaises(SVE3Error):
            validate(path, expect_width=WIDTH)

    def test_wrong_magic_rejected(self):
        path = self.dir / "magic.sve3"
        write_sve3(path, _rows())
        with open(path, "r+b") as f:
            f.seek(0)
            f.write(b"SVE2")
        with self.assertRaises(SVE3Error):
            read_header(path)
        self.assertEqual(SVE3_MAGIC, 0x33455653)

    def test_wrong_width_rejected(self):
        path = self.dir / "wide.sve3"
        write_sve3(path, _rows(width=2048))
        with self.assertRaises(SVE3Error):
            validate(path, expect_width=WIDTH)

    def test_boundary_rows_are_the_soft_tokens(self):
        left, right = boundary_rows(_rows())
        self.assertEqual(left.shape, (5, WIDTH))
        self.assertEqual(right.shape, (2, WIDTH))


class TestEncoder(unittest.TestCase):
    """End-to-end against a built encoder. Skipped without O4_RELEASE_DIR."""

    @classmethod
    def setUpClass(cls):
        rel = os.environ.get("O4_RELEASE_DIR")
        if not rel:
            raise unittest.SkipTest("set O4_RELEASE_DIR to a directory with strata-audio and the F16 GGUF")
        root = Path(rel)
        names = ("strata-audio.exe", "strata-audio") if os.name == "nt" else ("strata-audio", "strata-audio.exe")
        exe = next((root / n for n in names if (root / n).exists()), None)
        if exe is None or not (root / "o4_native-f16.gguf").is_file():
            raise unittest.SkipTest(f"{rel} needs strata-audio(.exe) and o4_native-f16.gguf")
        cls.exe, cls.model = str(exe), str(root / "o4_native-f16.gguf")
        wavs = [w.strip() for w in (os.environ.get("O4_TEST_WAVS") or "").split(",") if w.strip()]
        cls.wavs = [Path(w) for w in wavs if Path(w).is_file()]
        if len(cls.wavs) < 2:
            raise unittest.SkipTest("O4_TEST_WAVS needs two readable 16 kHz PCM16 WAVs")

    def _encode(self, wav, backend, device="0"):
        from native_audio_subprocess import O4Serve
        work = Path(tempfile.mkdtemp(prefix="sve3-enc-"))
        self.addCleanup(shutil.rmtree, work, True)
        with O4Serve(self.exe, self.model, work, backend=backend, device=device) as enc:
            out, n = enc.encode(wav)
            return out, n, read_rows(out, header=read_header(out))

    def test_geometry_and_boundary(self):
        outs = [self._encode(w, "cpu") for w in self.wavs[:2]]
        for path, n, rows in outs:
            head = validate(path, expect_rows=n)
            self.assertEqual(head["inject_layer"], 2)
            self.assertEqual(n, head["audio_tokens"] + 7)
        left = [boundary_rows(r)[0] for _, _, r in outs]
        right = [boundary_rows(r)[1] for _, _, r in outs]
        np.testing.assert_allclose(left[0], left[1], rtol=1e-6, atol=1e-6)   # clip-independent soft tokens
        np.testing.assert_allclose(right[0], right[1], rtol=1e-6, atol=1e-6)

    def test_deterministic(self):
        _, _, a = self._encode(self.wavs[0], "cpu")
        _, _, b = self._encode(self.wavs[0], "cpu")
        np.testing.assert_array_equal(a, b)

    @unittest.skipUnless(os.environ.get("O4_CUDA_DEVICE"), "set O4_CUDA_DEVICE to also test the CUDA backend")
    def test_cpu_cuda_agreement(self):
        _, _, cpu = self._encode(self.wavs[0], "cpu")
        _, _, gpu = self._encode(self.wavs[0], "gpu", os.environ["O4_CUDA_DEVICE"])
        self.assertGreaterEqual(whole_clip_cosine(cpu, gpu), 0.9999999)


if __name__ == "__main__":
    unittest.main(verbosity=2)
