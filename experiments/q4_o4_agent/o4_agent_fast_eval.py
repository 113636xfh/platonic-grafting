"""Fast standalone evaluation of o4_agent_final.npz with live progress and tight token caps."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/home/xfh/pg_text_dec15")
sys.path.insert(0, "/home/xfh/o4_agent_pilot")

from o4_agent_train_eval import (
    BASE_BRIDGE_PATH,
    O4AgentBridge,
    PILOT_DIR,
    build_datasets,
    edits,
    make_analysis_prefix,
    make_user_suffix,
    parse_tool_names,
    words,
)
from q4_audio_direct import (
    DEFAULT_LM_HEAD_ST,
    host,
    load_lm_head,
    pad,
    start,
    tensor,
)


@torch.no_grad()
def greedy_gen_logged(cl, head, model, eval_rows, max_new_tokens, label, swap_audio=False):
    stop = {host.token_to_id(t) for t in ("<|im_end|>", "<|endoftext|>")}
    tests = []
    n = len(eval_rows)
    for i, r in enumerate(eval_rows):
        h = eval_rows[(i + 1) % n]["h"] if swap_audio else r["h"]
        z = model(h, use_delta=True)
        tests.append((dict(i=i, id=r["id"], gen=[], ended=False, pre=r["pre"], suf=r["suf"]), z))

    t0 = time.monotonic()
    for step in range(1, max_new_tokens + 1):
        active = [pair for pair in tests if not pair[0]["ended"]]
        if not active:
            break
        cur, cur_len, grp = [], 0, []
        for pair in active:
            r, z = pair
            L = len(r["pre"]) + len(z) + len(r["suf"]) + len(r["gen"])
            if cur and cur_len + L > 1980:
                grp.append(cur)
                cur, cur_len = [], 0
            cur.append(pair)
            cur_len += L
        if cur:
            grp.append(cur)

        for batch in grp:
            toks, cu, pos, vals = [], [0], [], []
            for r, z in batch:
                sp = len(toks) + len(r["pre"])
                pos.extend(range(sp, sp + len(z)))
                vals.append(z)
                toks.extend(r["pre"] + [pad] * len(z) + r["suf"] + r["gen"])
                cu.append(len(toks))
            p = np.array(pos)
            _, h_out, _, _ = cl.grad_forward(
                np.array(toks),
                np.array(cu),
                np.array(cu[1:]) - 1,
                [],
                l0_zero_pos=p,
                hc_replace_injections=[(2, p, torch.cat(vals).cpu().numpy())],
                keep_ckpt=False,
            )
            logits = tensor(h_out).half() @ head.T
            for (r, _), tok in zip(batch, logits.argmax(1).tolist()):
                if tok in stop:
                    r["ended"] = True
                else:
                    r["gen"].append(tok)
        if step % 15 == 0 or step == max_new_tokens or len(active) <= 2:
            print(f"  [{label}] tok {step:3d}/{max_new_tokens} active={len(active):2d} t={time.monotonic()-t0:.1f}s", flush=True)

    out = []
    for r, _ in tests:
        txt = host.decode(r["gen"], skip_special_tokens=False)
        out.append(dict(id=r["id"], output=txt, ended=r["ended"], n_toks=len(r["gen"])))
    return out


def main():
    os.chdir("/home/xfh/pg_text_dec15")
    _, eval_agent, eval_disambig, eval_noise, test_l2_rows = build_datasets()

    bp = np.load(BASE_BRIDGE_PATH)
    ckpt = np.load(PILOT_DIR / "o4_agent_final.npz")
    model = O4AgentBridge(
        torch.as_tensor(ckpt["soft"], dtype=torch.float32, device="cuda"),
        torch.as_tensor(bp["W"], dtype=torch.float32),
        torch.as_tensor(bp["bias"], dtype=torch.float32),
        rank=ckpt["a"].shape[1],
    )
    with torch.no_grad():
        model.a.copy_(torch.as_tensor(ckpt["a"], device="cuda"))
        model.b.copy_(torch.as_tensor(ckpt["b"], device="cuda"))
        model.dw_conv.weight.copy_(torch.as_tensor(ckpt["dw_w"], device="cuda"))
        model.dw_conv.bias.copy_(torch.as_tensor(ckpt["dw_b"], device="cuda"))
        model.dw_gate.copy_(torch.as_tensor(ckpt["dw_gate"], device="cuda"))

    head = load_lm_head(DEFAULT_LM_HEAD_ST, "cuda")
    cl = start()
    try:
        print("=== 1/5: 40 Held-Out Unseen-Speaker Messy/Noisy Voice Commands ===", flush=True)
        ag_preds = greedy_gen_logged(cl, head, model, eval_agent, max_new_tokens=96, label="agent40")

        print("=== 2/5: 20 Swapped-Audio Controls ===", flush=True)
        ag_swapped = greedy_gen_logged(cl, head, model, eval_agent[:20], max_new_tokens=96, label="swap20", swap_audio=True)

        tool_ok, safe_ok, safe_tot, think_ok, swap_ok = 0, 0, 0, 0, 0
        ag_details = []
        for idx, (meta_r, pred_r) in enumerate(zip(eval_agent, ag_preds)):
            got_tools = parse_tool_names(pred_r["output"])
            exp = meta_r["expected_tool"]
            has_think = "<think>" in pred_r["output"] and "</think>" in pred_r["output"]
            think_ok += int(has_think)
            if exp is None:
                is_ok = len(got_tools) == 0
                if meta_r["category"] == "safety_refusal":
                    safe_tot += 1
                    safe_ok += int(is_ok)
            else:
                is_ok = exp in got_tools
            tool_ok += int(is_ok)
            if idx < 20:
                sw_tools = parse_tool_names(ag_swapped[idx]["output"])
                is_sw = (len(sw_tools) == 0) if exp is None else (exp in sw_tools)
                swap_ok += int(is_sw)
            ag_details.append(
                dict(
                    id=meta_r["id"],
                    lang=meta_r["lang"],
                    category=meta_r["category"],
                    expected_tool=exp,
                    got_tools=got_tools,
                    ok=is_ok,
                    has_think=has_think,
                    messy_spoken=meta_r["messy_spoken"],
                    output=pred_r["output"],
                    ended=pred_r["ended"],
                )
            )

        print("=== 3/5: 15 Same-Audio Disambiguation Pairs ===", flush=True)
        dis_preds = greedy_gen_logged(cl, head, model, eval_disambig, max_new_tokens=64, label="disambig15")
        dis_false_tool = sum(len(parse_tool_names(r["output"])) > 0 for r in dis_preds)

        print("=== 4/5: 10 Pure Noise/Hum Anti-Hallucination Clips ===", flush=True)
        noise_preds = greedy_gen_logged(cl, head, model, eval_noise, max_new_tokens=48, label="noise10")
        noise_false_tool = sum(len(parse_tool_names(r["output"])) > 0 for r in noise_preds)

        print("=== 5/5: 96 Held-Out L2-ARCTIC Free-Gen WER ===", flush=True)
        an_pre_off = make_analysis_prefix(effort="off")
        l2_eval_rows = [
            dict(
                id=tid,
                pre=an_pre_off,
                suf=make_user_suffix("\nTranscribe the exact spoken words in this audio.", thinking_on=False),
                h=h,
            )
            for tid, txt, h in test_l2_rows
        ]
        l2_preds = greedy_gen_logged(cl, head, model, l2_eval_rows, max_new_tokens=24, label="l2_96")
        l2_errs, l2_words, l2_exact, l2_ended = 0, 0, 0, 0
        for (_, gt, _), pr in zip(test_l2_rows, l2_preds):
            rw, hw = words(gt), words(pr["output"])
            e = edits(rw, hw)
            l2_errs += e
            l2_words += len(rw)
            l2_exact += int(e == 0)
            l2_ended += int(pr["ended"])

        summary = dict(
            voice_agent_40=dict(
                tool_match=f"{tool_ok}/40 ({100*tool_ok/40:.1f}%)",
                swapped_audio_20=f"{swap_ok}/20 ({100*swap_ok/20:.1f}%)",
                safety_refusal=f"{safe_ok}/{safe_tot} ({100*safe_ok/max(1,safe_tot):.1f}%)",
                valid_cot_rate=f"{think_ok}/40 ({100*think_ok/40:.1f}%)",
            ),
            disambig_15=dict(
                false_tool_calls=f"{dis_false_tool}/15 ({100*dis_false_tool/15:.1f}%)",
            ),
            noise_only_10=dict(
                false_tool_calls=f"{noise_false_tool}/10 ({100*noise_false_tool/10:.1f}%)",
            ),
            l2_asr_96=dict(
                exact=f"{l2_exact}/96 ({100*l2_exact/96:.1f}%)",
                wer=f"{100*l2_errs/l2_words:.1f}%",
                ended=f"{l2_ended}/96",
            ),
        )
        out_report = dict(
            summary=summary,
            agent_details=ag_details,
            disambig_preds=dis_preds,
            noise_preds=noise_preds,
            l2_preds=[dict(id=tid, ref=gt, hyp=pr["output"], ended=pr["ended"]) for (tid, gt, _), pr in zip(test_l2_rows, l2_preds)],
        )
        with open(PILOT_DIR / "o4_agent_eval_report.json", "w", encoding="utf-8") as f:
            json.dump(out_report, f, ensure_ascii=False, indent=2)
        print("\n=== FINAL SUMMARY ===", flush=True)
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    finally:
        cl.close()


if __name__ == "__main__":
    main()
