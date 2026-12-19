"""Portable Q2 soft wrap for cached Omni-3B L12 audio states; no tokenizer or model needed."""

from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent / "results/q4_text/audio"
BUNDLE = ROOT / "soft/omni12_q4q2_soft_joint.npz"


def export():
    with (
        np.load(ROOT / "aud_omni12_q4q2_rank64.npz") as base,
        np.load(ROOT / "soft/soft_joint.npz") as extra,
    ):
        assert len(extra["left"]) + len(extra["right"]) == len(extra["soft"])
        np.savez(BUNDLE, **base, **extra)
        with np.load(BUNDLE) as saved:
            for part in (base, extra):
                for k in part:
                    assert np.array_equal(saved[k], part[k])
    return BUNDLE


def wrap_omni12(h, params):
    """Map one [frames, 2048] array to [10 + frames + 8, 8192] in Q2 stream order."""
    x = np.asarray(h, dtype=np.float32)
    if x.ndim != 2 or x.shape[-1] != 2048:
        raise ValueError("Expected [frames, 2048] Omni L12 audio features")
    z = x @ params["W"] + params["bias"] + (x @ params["a"]) @ params["b"]
    soft = params["soft"]
    n = len(params["left"])
    return np.concatenate([soft[:n], z, soft[n:]])


if __name__ == "__main__":
    path = export()
    with np.load(path) as params:
        x = np.random.default_rng(42).standard_normal((5, 2048)).astype(np.float32)
        z = wrap_omni12(x, params)
        assert z.shape == (23, 8192) and np.isfinite(z).all()
        np.testing.assert_array_equal(z[:10], params["soft"][:10])
        np.testing.assert_array_equal(z[-8:], params["soft"][10:])
    print(path, path.stat().st_size)
