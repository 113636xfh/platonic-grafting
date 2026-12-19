"""Full greedy readout. No reference tokens are passed to the decoder."""

from q4_audio_soft_eval import (
    cases,
    load_wrap,
    torch,
    host,
    pre,
    S,
    start,
    load_lm_head,
    DEFAULT_LM_HEAD_ST,
    fwd,
    batches,
    dump,
)


@torch.no_grad()
def run():
    rows, wrong = cases()
    head = load_lm_head(DEFAULT_LM_HEAD_ST, "cuda")
    cl = start()
    stop = {host.token_to_id(t) for t in ("<|im_end|>", "<|endoftext|>")}
    try:
        for tag in ["only", "joint"]:
            m = load_wrap(tag)
            tests = [
                (dict(i=i, id=key, text=gt, gen=[], ended=False, wrong=wrong[i]), m(h))
                for i, (key, gt, h) in enumerate(rows)
            ]
            for t in range(24):
                active = [pair for pair in tests if not pair[0]["ended"]]
                if not active:
                    break
                for batch in batches(
                    active, lambda x: len(x[1]) + len(pre) + len(S) + t
                ):
                    hs = fwd(cl, [(z, S + r["gen"]) for r, z in batch])
                    logits = hs.half() @ head.T
                    assert torch.isfinite(logits).all()
                    for (r, _), tok in zip(batch, logits.argmax(1).tolist()):
                        if tok in stop:
                            r["ended"] = True
                        else:
                            r["gen"].append(tok)
                print(tag, t + 1, "active", len(active))
            for r, z in tests:
                r["output"] = host.decode(r["gen"], skip_special_tokens=False)
            dump("soft_full_" + tag + ".npz", [r for r, z in tests])
            print(
                tag,
                "exact",
                sum(r["text"] == r["output"] for r, z in tests),
                "ended",
                sum(r["ended"] for r, z in tests),
            )
            del tests, active
    finally:
        cl.close()


if __name__ == "__main__":
    run()
