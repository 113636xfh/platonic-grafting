"""Prefix-completion test on frozen Omni L12 -> Qwen4 Q2. No candidate answers."""

from q4_audio_direct import (
    choose,
    host,
    enc,
    pre,
    pad,
    suffix,
    start,
    fwd,
    save,
    tensor,
    torch,
    np,
    load_lm_head,
    DEFAULT_LM_HEAD_ST,
    fused_bridge,
)
import time
import json

PROMPT = "Transcribe the speech verbatim. Output only the transcript."
MODES = ("matched", "wrong", "blank")
SUBSET = range(0, 96, 8)
LIMIT = 16


def cuts(ids):
    return [0, 1, 2, len(ids) // 2]


def prepare():
    rows = choose()
    assert [t[0] for t in rows] == list(np.load("aud_manifest.npz")["ids"])
    bridge = fused_bridge()
    z = [bridge(r[2]) for r in rows]
    wrong = {}
    for i in range(0, 96, 4):
        a, b, c, d = sorted(range(i, i + 4), key=lambda j: len(z[j]))
        wrong.update({a: b, b: a, c: d, d: c})
    cases = []
    for i, (key, gt, h) in enumerate(rows):
        tok = enc(gt)
        assert host.decode(tok) == gt and len(tok) >= 5
        for mode, feat in zip(MODES, (z[i], z[wrong[i]], torch.zeros_like(z[i]))):
            cases.append(
                (
                    dict(
                        i=i,
                        id=key,
                        mode=mode,
                        source=rows[wrong[i]][0]
                        if mode == "wrong"
                        else (key if mode == "matched" else ""),
                        frames=len(feat),
                        text=gt,
                        ids=tok,
                    ),
                    feat,
                )
            )
    return cases


def batches(items, length):
    batch = []
    size = 0
    for item in items:
        n = length(item)
        if size + n > 2048:
            yield batch
            batch = []
            size = 0
        batch.append(item)
        size += n
    if batch:
        yield batch


def dump(name, records):
    save(name, records=np.array([json.dumps(r, ensure_ascii=False) for r in records]))


def causal(cl, head, cases):
    # Score each position from its left context in one causal forward. The first
    # mismatch marks the end of the exact greedy run for that prefix.
    s = suffix(PROMPT)
    for mode in MODES:
        scores = []
        group = [c for c in cases if c[0]["mode"] == mode]
        for batch in batches(
            group, lambda c: len(pre) + len(c[1]) + len(s) + len(c[0]["ids"]) - 1
        ):
            toks, cu, pos, vals, read, targets = [], [0], [], [], [], []
            for rec, h in batch:
                pos.extend(range(len(toks) + len(pre), len(toks) + len(pre) + len(h)))
                vals.append(h)
                toks.extend(pre + [pad] * len(h) + s)
                ids = rec["ids"]
                read.extend(range(len(toks) - 1, len(toks) - 1 + len(ids)))
                targets.extend(ids)
                toks.extend(ids[:-1])
                cu.append(len(toks))
            p = np.array(pos)
            _, y, _, _ = cl.grad_forward(
                np.array(toks),
                np.array(cu),
                np.array(read),
                [],
                l0_zero_pos=p,
                hc_replace_injections=[(2, p, torch.cat(vals).cpu().numpy())],
                keep_ckpt=False,
            )
            logits = (tensor(y).half() @ head.T).float()
            assert torch.isfinite(logits).all()
            pred = logits.argmax(1).tolist()
            nll = torch.nn.functional.cross_entropy(
                logits, torch.tensor(targets, device="cuda"), reduction="none"
            ).tolist()
            j = 0
            for rec, h in batch:
                end = j + len(rec["ids"])
                scores.append(dict(**rec, pred=pred[j:end], nll=nll[j:end]))
                j = end
            del logits
        dump(f"prefix_{mode}.npz", scores)
        for k in range(4):
            exact = first = three = 0
            for r in scores:
                j = cuts(r["ids"])[k]
                a, b = r["ids"][j:], r["pred"][j:]
                first += a[0] == b[0]
                three += a[:3] == b[:3]
                exact += a == b
            print(mode, k, first, three, exact, flush=True)


def greedy(cl, head, cases):
    stops = {host.token_to_id(t) for t in ("<|im_end|>", "<|endoftext|>")}
    s = suffix(PROMPT)
    for k in [1, 2, 0, 3]:
        tests = []
        for rec, h in cases:
            if rec["i"] not in SUBSET:
                continue
            n = cuts(rec["ids"])[k]
            tests.append(
                (
                    dict(
                        **rec,
                        cut=n,
                        prefix=host.decode(rec["ids"][:n]),
                        rest=host.decode(rec["ids"][n:]),
                        gen=[],
                        ended=False,
                    ),
                    h,
                )
            )
        for step in range(LIMIT):
            active = [c for c in tests if not c[0]["ended"]]
            if not active:
                break
            for batch in batches(
                active, lambda c: len(pre) + len(c[1]) + len(s) + c[0]["cut"] + step
            ):
                hs = fwd(
                    cl, [(h, s + r["ids"][: r["cut"]] + r["gen"]) for r, h in batch]
                )
                pred = (hs.half() @ head.T).argmax(1).tolist()
                for (r, h), token in zip(batch, pred):
                    if token in stops:
                        r["ended"] = True
                    else:
                        r["gen"].append(token)
        for r, h in tests:
            r["output"] = host.decode(r["gen"], skip_special_tokens=False)
        dump(f"greedy_{k}.npz", [r for r, h in tests])
        print(
            "greedy",
            k,
            "ended",
            sum(r["ended"] for r, h in tests),
            "example",
            tests[0][0]["output"][:85],
            flush=True,
        )


if __name__ == "__main__":
    cases = prepare()
    head = load_lm_head(DEFAULT_LM_HEAD_ST, "cuda")
    cl = start()
    try:
        causal(cl, head, cases)
        greedy(cl, head, cases)
    finally:
        cl.close()
