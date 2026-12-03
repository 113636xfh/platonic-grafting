"""Minimal single-example inference demo for Split-Stream grafted audio LLMs."""

import argparse
import gc
import torch

from bridge import load_bridge
from graft_models import (
    DONOR_DEFAULT_ID,
    extract_donor_audio,
    load_frozen_donor,
    load_frozen_host,
    load_wav_16k,
    run_host_posterior,
    run_host_prefix,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True, help="Path to local WAV/FLAC audio clip")
    ap.add_argument("--question", required=True, help="Question / instruction about the audio")
    ap.add_argument("--ckpt", default="weights/q35_2b_1_6_tokendyn_O06_Q04.pt")
    ap.add_argument("--donor_id", default=DONOR_DEFAULT_ID)
    ap.add_argument("--host_id", default=None)
    ap.add_argument("--max_sec", type=float, default=9.6)
    ap.add_argument("--max_new_tokens", type=int, default=64)
    args = ap.parse_args()

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    br, ck = load_bridge(args.ckpt, device="cpu")
    ol, ql = int(ck["ol"]), int(ck["ql"])
    d_out = next(p for p in br.parameters() if p.ndim == 2).shape[0]
    host_key = ck.get("host", "27b" if d_out >= 4096 else "2b")

    # 1. Extract early audio slice from frozen donor (only ol layers), then release donor.
    wav = load_wav_16k(args.audio, max_sec=args.max_sec)
    omni, omni_proc = load_frozen_donor(args.donor_id, dev)
    h_aud = extract_donor_audio(omni, omni_proc, wav, ol, dev)
    assert h_aud is not None, "Failed to tokenize/extract audio frames"
    del omni, omni_proc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2. Load frozen host LLM + trained bridge matrix, splice at ql, decode greedily.
    model, proc, compute_dtype = load_frozen_host(host_key, args.host_id, dev)
    lm, qtok = model.model.language_model, proc.tokenizer
    br = br.to(dev)
    q_im_end = qtok.convert_tokens_to_ids("<|im_end|>")

    pre_ids = qtok("<|im_start|>user\n", add_special_tokens=False).input_ids
    suf_ids = qtok(f"\n{args.question}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False).input_ids
    gap_n, gap_l = len(pre_ids), int(h_aud.shape[0])

    with torch.no_grad():
        ha_m = br(h_aud.to(dev)).to(compute_dtype)
        cur_ids = list(pre_ids) + list(suf_ids)
        gen = []
        for _ in range(args.max_new_tokens):
            hq = run_host_prefix(lm, cur_ids, ql, dev, gap_n, gap_l)
            h_mix = torch.cat([hq[:gap_n], ha_m, hq[gap_n:]], dim=0).unsqueeze(0)
            nxt = int(run_host_posterior(model, lm, h_mix, ql)[0, -1].argmax().item())
            if nxt == q_im_end:
                break
            gen.append(nxt)
            cur_ids.append(nxt)

    print("\n[Prediction]:", qtok.decode(gen, skip_special_tokens=True).strip())


if __name__ == "__main__":
    main()
