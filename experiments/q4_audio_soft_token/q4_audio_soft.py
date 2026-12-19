"""Qwen4 Q2 boundary soft prompts, then matched-budget soft vs soft+LoRA ASR SFT."""

import random, re, time, numpy as np, torch
from q4_audio_direct import (
    load,
    root,
    enc,
    pre,
    pad,
    suffix,
    host,
    start,
    load_lm_head,
    DEFAULT_LM_HEAD_ST,
    save,
    tensor,
    fused_bridge,
)
from q4_audio_prefix import PROMPT
from q4_aut_vjp_train import chunked_hidden_ce_kl_and_grad

N = 5
STEPS = 16
END = host.token_to_id("<|im_end|>")
S = suffix(PROMPT)
LEFT = enc("You can hear the following speech.\n<Audio>")
RIGHT = enc("</Audio>\nEnd of speech.")


def clean(t):
    return re.sub("[^a-z]", "", t.lower())


def dataset():
    test = np.load("aud_manifest.npz")
    exclude = {clean(x) for x in test["txt"]}
    files = {x.split("_arctic_")[-1] for x in test["ids"]}
    data = load(root / "omni25_l12_train_11k.pt")
    rng = random.Random(223)
    rng.shuffle(data)
    items = []
    for t in data:
        if not t["group"].startswith("l2_") or "Transcript: " not in t["a"]:
            continue
        text = t["a"].split("Transcript: ")[-1].strip()
        if clean(text) in exclude or t["id"].split("_arctic_")[-1] in files:
            continue
        if not (5 <= len(text.split()) <= 12 and 55 <= len(t["h_aut"]) <= 120):
            continue
        exclude.add(clean(text))
        items.append((t["id"], text, t["h_aut"]))
        if len(items) == STEPS * 2 * N:
            break
    assert len(items) == STEPS * 2 * N, len(items)
    return items


def init(cl):
    ids = np.array(pre + LEFT + RIGHT)
    _, _, _, t = cl.grad_forward(
        ids,
        np.array([0, len(ids)]),
        np.array([len(ids) - 1]),
        [],
        forward_taps=[(2, np.arange(len(pre), len(ids)), True)],
        keep_ckpt=False,
        max_layer=2,
    )
    print("init", len(LEFT), len(RIGHT), t[0].std())
    return tensor(t[0])


class Wrap(torch.nn.Module):
    def __init__(self, state):
        super().__init__()
        self.base = fused_bridge()
        self.soft = torch.nn.Parameter(state.clone())
        self.a = torch.nn.Parameter(
            torch.randn(2048, 16, device="cuda") / 2048**0.5, requires_grad=False
        )
        self.b = torch.nn.Parameter(
            torch.zeros(16, 8192, device="cuda"), requires_grad=False
        )

    def forward(self, h, blank=False, plain=False):
        x = tensor(h)
        z = self.base(x)
        if plain:
            return torch.zeros_like(z) if blank else z
        z = z + (x @ self.a) @ self.b
        if blank:
            z = torch.zeros_like(z)
        return torch.cat([self.soft[: len(LEFT)], z, self.soft[len(LEFT) :]])

    def snapshot(self, tag):
        save(
            f"soft_{tag}.npz",
            **{k: v.detach().cpu().numpy() for k, v in self.named_parameters()},
            left=LEFT,
            right=RIGHT,
        )


def pack(rows, model, blank=False, plain=False):
    toks, cu, pos, vals, read, targets = [], [0], [], [], [], []
    for key, text, h in rows:
        z = model(h, blank, plain)
        pos.extend(range(len(toks) + len(pre), len(toks) + len(pre) + len(z)))
        vals.append(z)
        toks.extend(pre + [pad] * len(z) + S)
        ids = enc(text)
        read.extend(range(len(toks) - 1, len(toks) + len(ids)))
        targets.extend(ids + [END])
        toks.extend(ids)
        cu.append(len(toks))
    assert len(toks) <= 2048
    return (
        np.array(toks),
        np.array(cu),
        np.array(pos),
        torch.cat(vals),
        np.array(read),
        np.array(targets),
    )


def phase(cl, head, model, rows, tag, lr, adapt=False):
    pars = [dict(params=[model.soft], lr=lr)]
    if adapt:
        model.a.requires_grad_(True)
        model.b.requires_grad_(True)
        pars.append(dict(params=[model.a, model.b], lr=0.00018))
    opt = torch.optim.AdamW(pars, weight_decay=0)
    t0 = time.monotonic()
    for i in range(0, len(rows), N):
        opt.zero_grad(set_to_none=True)
        toks, cu, p, z, read, targets = pack(rows[i : i + N], model)
        ckpt, h, ms, _ = cl.grad_forward(
            toks,
            cu,
            read,
            [],
            l0_zero_pos=p,
            hc_replace_injections=[(2, p, z.detach().cpu().numpy())],
            keep_ckpt=True,
        )
        ce, _, _, top = chunked_hidden_ce_kl_and_grad(h, targets, head, "cuda")
        grads, bms = cl.grad_backward(
            ckpt, len(toks), read, top, [(2, p)], full_hc_taps=True
        )
        z.backward(tensor(grads[0]))
        g = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=True
        )
        assert g > 0
        opt.step()
        print(
            tag,
            i // N + 1,
            len(toks),
            "loss",
            round(ce, 4),
            "gn",
            round(float(g), 4),
            "rms",
            round(model.soft.detach().square().mean().sqrt().item(), 5),
            "time",
            round(time.monotonic() - t0, 1),
        )
        if i // N + 1 == STEPS // 2:
            model.snapshot(tag + "_mid")
    model.snapshot(tag)


def train():
    torch.manual_seed(223)
    rows = dataset()
    save(
        "soft_train.npz",
        ids=[r[0] for r in rows],
        text=[r[1] for r in rows],
        length=[len(r[2]) for r in rows],
    )
    head = load_lm_head(DEFAULT_LM_HEAD_ST, "cuda")
    cl = start()
    try:
        model = Wrap(init(cl))
        model.snapshot("init")
        phase(cl, head, model, rows[: N * STEPS], "warm", 0.003)
        common = {k: v.clone() for k, v in model.state_dict().items()}
        phase(cl, head, model, rows[N * STEPS :], "only", 0.0015)
        model.load_state_dict(common)
        phase(cl, head, model, rows[N * STEPS :], "joint", 0.0015, True)
    finally:
        cl.close()


if __name__ == "__main__":
    train()
