"""Greedy no-option transcription, same frozen bridge and ordinary Qwen4 head."""

from q4_audio_direct import *


def run():
    rows = choose()
    control = np.load("aud_control.npz")
    apply = bridge()
    tests = []
    for i in [0, 32, 48, 64]:
        key, gt, h = rows[i]
        for k in ("raw", "pre", "post", "text"):
            x = control["x"][i, : control["lens"][i]] if k == "text" else h
            tests.append(
                (
                    key,
                    k,
                    gt,
                    apply(x, k),
                    suffix(
                        "Transcribe the speech verbatim. Output only the transcript."
                        if k != "text"
                        else "Repeat the text above verbatim. Output only the text."
                    ),
                )
            )
    zh = next(t for t in load(root / "omni25_l12_eval.pt") if t["id"] == "EV_A_00015")
    for k in ("raw", "pre", "post"):
        tests.append(
            (
                zh["id"],
                k,
                zh["a"],
                apply(zh["h_aut"], k),
                suffix("请逐字转写这段语音，只输出原文。"),
            )
        )
    head = load_lm_head(DEFAULT_LM_HEAD_ST, "cuda")
    cl = start()
    try:
        generated = [[] for _ in tests]
        active = list(range(len(tests)))
        stop = {host.token_to_id(t) for t in ("<|im_end|>", "<|endoftext|>")}
        for step in range(24):
            batch = []
            size = 0
            hs = []
            for i in active:
                _, _, _, z, s = tests[i]
                n = len(pre) + len(z) + len(s) + step
                if n + size > 2030:
                    hs.append(fwd(cl, batch))
                    batch = []
                    size = 0
                batch.append((z, s + generated[i]))
                size += n
            hs.append(fwd(cl, batch))
            next_ids = (torch.cat(hs).half() @ head.T).argmax(1).tolist()
            keep = []
            for i, t in zip(active, next_ids):
                if t not in stop:
                    generated[i].append(t)
                    keep.append(i)
            active = keep
            if not active:
                break
            if step % 5 == 4:
                print(step + 1, len(active))
        lines = []
        for (key, k, gt, _, _), ids in zip(tests, generated):
            lines.append(
                [key, k, gt, host.decode(ids, skip_special_tokens=False), str(len(ids))]
            )
            print(*lines[-1])
        save("aud_gen.npz", lines=np.array(lines))
    finally:
        cl.close()


if __name__ == "__main__":
    run()
