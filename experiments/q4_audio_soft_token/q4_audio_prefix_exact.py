"""Actual prefix-only greedy decoding until first disagreement, with no future tokens."""

from q4_audio_prefix import (
    prepare,
    start,
    fwd,
    pre,
    suffix,
    PROMPT,
    batches,
    cuts,
    dump,
    load_lm_head,
    DEFAULT_LM_HEAD_ST,
    torch,
    host,
)


def run():
    cases = prepare()
    s = suffix(PROMPT)
    head = load_lm_head(DEFAULT_LM_HEAD_ST, "cuda")
    cl = start()
    try:
        for k in (2, 1, 0, 3):
            tests = []
            for rec, h in cases:
                n = cuts(rec["ids"])[k]
                tests.append(
                    (
                        dict(
                            **rec,
                            cut=n,
                            prefix=host.decode(rec["ids"][:n]),
                            rest=host.decode(rec["ids"][n:]),
                            gen=[],
                            hits=0,
                        ),
                        h,
                    )
                )
            active = tests
            while active:
                keep = []
                for batch in batches(
                    active,
                    lambda c: len(pre)
                    + len(c[1])
                    + len(s)
                    + c[0]["cut"]
                    + len(c[0]["gen"]),
                ):
                    hs = fwd(
                        cl, [(h, s + r["ids"][: r["cut"]] + r["gen"]) for r, h in batch]
                    )
                    logits = (hs.half() @ head.T).float()
                    assert torch.isfinite(logits).all()
                    pred = logits.argmax(1).tolist()
                    for (r, h), t in zip(batch, pred):
                        i = r["cut"] + len(r["gen"])
                        r["gen"].append(t)
                        if t == r["ids"][i]:
                            r["hits"] += 1
                            if i + 1 < len(r["ids"]):
                                keep.append((r, h))
                active = keep
            for r, h in tests:
                r["output"] = host.decode(r["gen"], skip_special_tokens=False)
            dump(f"exact_{k}.npz", [r for r, h in tests])
            for j in range(3):
                group = [r for r, h in tests[j::3]]
                print(
                    k,
                    group[0]["mode"],
                    [sum(r["hits"] >= n for r in group) for n in (1, 2, 3)],
                    sum(r["hits"] == len(r["ids"]) - r["cut"] for r in group),
                )
    finally:
        cl.close()


if __name__ == "__main__":
    run()
