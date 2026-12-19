"""Compare joint and per-stream Procrustes under natural routing."""

from pathlib import Path
import numpy as np
import time
from q4_text_scale_eval import evaluate, tensor


def load_orth(path):
    with np.load(path) as p:
        Q, mx, my, s = [tensor(p[key]) for key in ("Q", "mx", "my", "s")]
    assert s.numel() in (1, 4)
    scale = s.repeat_interleave(8192 // s.numel())

    def apply(x):
        return ((x - mx) @ Q) * scale + my

    return apply


def models():
    for layer in (2, 6):
        for kind in ("strict", "joint", "streams", "strict_streams"):
            name = f"orth_{kind}_q{layer}"
            path = Path(name + ".npz")
            for _ in range(120):
                if path.exists() and path.stat().st_size > 67108864:
                    break
                time.sleep(1)
            yield "scores_" + name, layer, load_orth(path)


if __name__ == "__main__":
    evaluate(models())
