"""Audio-only spoken multiple-choice questions. Qwen4-35B-A3B Q2, no text candidates."""

from q4_audio_direct import *


def run():
    rows = [r for r in load(root / "bench_600_omni25_l12.pt") if r["bench"] == "OBQA"]
    assert len(rows) == 200 and not any(t["choices"] for t in rows)
    print(
        "questions",
        set(t["question"] for t in rows),
        "frames",
        sum(len(r["h_aut"]) for r in rows),
    )
    apply = bridge()
    gold = np.array(["ABCD".index(t["ans_letter"]) for t in rows])
    head = load_lm_head(DEFAULT_LM_HEAD_ST, "cuda")
    letters = [enc(c)[0] for c in "ABCD"]
    cl = start()
    try:
        for kind in ["pre", "zero", "raw"]:
            batches = []
            batch = []
            size = 0
            for i, t in enumerate(rows):
                suf = suffix(
                    t["question"]
                    + "\nAnswer with only the single letter A, B, C, or D."
                )
                n = len(t["h_aut"]) + len(suf) + len(pre)
                if size + n > 2048:
                    batches.append(batch)
                    batch = []
                    size = 0
                batch.append((t["h_aut"], suf))
                size += n
            batches.append(batch)
            print(kind, len(batches), "batches")
            hs = []
            for j, b in enumerate(batches):
                hs.append(fwd(cl, [(apply(h, kind), s) for h, s in b]))
                if j % 15 == 14:
                    print(kind, j + 1)
            h = torch.cat(hs)
            full = (h.half() @ head.T).float()
            assert torch.isfinite(full).all()
            logits = full[:, letters].cpu().numpy()
            best = full.argmax(1).cpu().numpy()
            pred = logits.argmax(1)
            print(
                kind,
                "correct",
                int((pred == gold).sum()),
                "pred",
                np.bincount(pred, minlength=4),
                "gold",
                np.bincount(gold, minlength=4),
                "free_letter",
                int(np.isin(best, letters).sum()),
            )
            save(
                f"aud_obqa_{kind}.npz",
                ids=np.array([t["id"] for t in rows]),
                gold=gold,
                pred=pred,
                logits=logits,
                best=best,
                h=h.cpu().numpy(),
                lens=[len(t["h_aut"]) for t in rows],
            )
    finally:
        cl.close()


if __name__ == "__main__":
    run()
