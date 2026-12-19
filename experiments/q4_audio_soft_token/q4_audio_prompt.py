"""Greedy no-option transcription, same frozen bridge and ordinary Qwen4 head."""

from q4_audio_direct import *


def run():
    rows = choose()
    apply = bridge()
    tests = []
    for i in [0, 16, 32, 48, 64, 80]:
        key, gt, h = rows[i]
        for k in ("raw", "pre", "half", "quarter", "blank"):
            feat = h
            if k in ("half", "quarter"):
                stride = 2 if k == "half" else 4
                feat = torch.stack([v.float().mean(0) for v in h.split(stride)])
            z = apply(
                feat, {"blank": "zero", "half": "pre", "quarter": "pre"}.get(k, k)
            )
            prompt = suffix(
                "The above is a noisy phonetic rendering of one English sentence. Recover the original sentence. Remove repeated syllables. Output only that sentence."
            ) + enc("Transcript:")
            tests.append((key, k, gt, z, prompt))
    head = load_lm_head(DEFAULT_LM_HEAD_ST, "cuda")
    cl = start()
    try:
        generated = [[] for _ in tests]
        active = list(range(len(tests)))
        stop = {host.token_to_id(t) for t in ("<|im_end|>", "<|endoftext|>")}
        for step in range(18):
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
        save("aud_prompt.npz", lines=np.array(lines))
    finally:
        cl.close()


if __name__ == "__main__":
    run()
