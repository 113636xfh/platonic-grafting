"""Ground-truth text positive control for speech readout."""

import torch, numpy as np
from q4_text_donor import load_text_prefix, donor, enc, save
from q4_audio_direct import pre, choose

rows = choose()
assert list(np.load("aud_manifest.npz")["ids"]) == [r[0] for r in rows]
seq = [enc("<|im_start|>user\n", donor) + enc(t, donor) for _, t, _ in rows]
n = len(enc("<|im_start|>user\n", donor))
lens = [len(t) - n for t in seq]
ids = torch.tensor(
    [t + [0] * (max(map(len, seq)) - len(t)) for t in seq], device="cuda"
)
model = load_text_prefix()
with torch.no_grad():
    x = model(input_ids=ids, use_cache=False).last_hidden_state[:, n:]
save("aud_control.npz", x=x.cpu().numpy(), lens=lens)
