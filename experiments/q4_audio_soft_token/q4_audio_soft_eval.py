"""No answer prefix: paired transcription with frozen host and uncompressed audio."""

import torch, numpy as np
from q4_audio_direct import (
    choose,
    start,
    fwd,
    pre,
    host,
    tensor,
    load_lm_head,
    DEFAULT_LM_HEAD_ST,
)
from q4_audio_soft import Wrap, pack, S, clean, LEFT, RIGHT
from q4_audio_prefix import batches, dump, SUBSET, LIMIT


def load_wrap(tag):
    p = np.load("soft_" + tag + ".npz")
    assert p["left"].tolist() == LEFT and p["right"].tolist() == RIGHT
    model = Wrap(tensor(p["soft"]))
    model.load_state_dict({k: tensor(p[k]) for k in ["soft", "a", "b"]})
    return model.eval()


def cases():
    rows = choose()
    train = np.load("soft_train.npz")
    assert not set(map(clean, train["text"])) & {clean(r[1]) for r in rows}
    assert not {t.split("_arctic_")[-1] for t in train["ids"]} & {
        r[0].split("_arctic_")[-1] for r in rows
    }
    wrong = {}
    for i in range(0, 96, 4):
        a, b, c, d = sorted(range(i, i + 4), key=lambda j: len(rows[j][2]))
        wrong.update({a: b, b: a, c: d, d: c})
    return rows, wrong


def generate(cl, head, model, tag, rows, wrong):
    stop = {host.token_to_id(x) for x in ("<|im_end|>", "<|endoftext|>")}
    tests = []
    for i in SUBSET:
        for mode in ("matched", "wrong", "blank"):
            j = wrong[i] if mode == "wrong" else i
            z = model(rows[j][2], blank=mode == "blank")
            tests.append(
                (
                    dict(
                        i=i,
                        id=rows[i][0],
                        text=rows[i][1],
                        mode=mode,
                        gen=[],
                        ended=False,
                        source=rows[j][0] if mode != "blank" else "",
                    ),
                    z,
                )
            )
    for step in range(LIMIT):
        active = [t for t in tests if not t[0]["ended"]]
        if not active:
            break
        for batch in batches(active, lambda t: len(pre) + len(S) + step + len(t[1])):
            h = fwd(cl, [(z, S + r["gen"]) for r, z in batch])
            pred = (h.half() @ head.T).argmax(-1).tolist()
            for (r, z), tok in zip(batch, pred):
                if tok in stop:
                    r["ended"] = True
                else:
                    r["gen"].append(tok)
        if step % 5 == 4:
            print(tag, step + 1, len(active))
    for r, z in tests:
        r["output"] = host.decode(r["gen"], skip_special_tokens=False)
        if r["mode"] == "matched":
            print(tag, r["i"], r["text"], "=>", r["output"][:100])
    dump("soft_free_" + tag + ".npz", [r for r, z in tests])


def score(cl, head, model, tag, rows):
    rec = []
    for b in batches(rows, lambda r: len(r[2]) + 80):
        toks, cu, p, z, read, targets = pack(b, model)
        _, h, _, _ = cl.grad_forward(
            toks,
            cu,
            read,
            [],
            l0_zero_pos=p,
            hc_replace_injections=[(2, p, z.cpu().numpy())],
            keep_ckpt=False,
        )
        logits = (tensor(h).half() @ head.T).float()
        assert torch.isfinite(logits).all()
        pred = logits.argmax(-1).tolist()
        nll = torch.nn.functional.cross_entropy(
            logits, torch.tensor(targets, device="cuda"), reduction="none"
        ).tolist()
        j = 0
        for i, (key, text, _) in enumerate(b):
            end = j + int(((read >= cu[i]) & (read < cu[i + 1])).sum())
            rec.append(
                dict(
                    id=key,
                    text=text,
                    ids=targets[j:end].tolist(),
                    pred=pred[j:end],
                    nll=nll[j:end],
                )
            )
            j = end
        assert j == len(targets)
    print(
        tag,
        "first",
        sum(r["ids"][0] == r["pred"][0] for r in rec),
        "exact",
        sum(r["ids"][:-1] == r["pred"][:-1] for r in rec),
        "NLL",
        np.mean([v for r in rec for v in r["nll"][:-1]]),
    )
    dump("soft_score_" + tag + ".npz", rec)


@torch.no_grad()
def run():
    rows, wrong = cases()
    head = load_lm_head(DEFAULT_LM_HEAD_ST, "cuda")
    cl = start()
    try:
        for tag in ("only", "joint", "init"):
            model = load_wrap(tag)
            score(cl, head, model, tag, rows)
            if tag != "init":
                generate(cl, head, model, tag, rows, wrong)
    finally:
        cl.close()


if __name__ == "__main__":
    run()
