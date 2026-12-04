"""Capture Qwen4 text anchors and fit independent Q10/Q13 bridge initializers."""
import argparse
from pathlib import Path

import torch
from transformers import AutoTokenizer

from bridge import fit_procrustes_init
from ple_disk_table import DiskNGramEmbedding
from q4_multi import BOUNDARIES, PACK_KEY, get_layers, load_host, load_packs, text_model


class PrefixCaptured(Exception):
    pass


def aligned_rows(donor_offsets, host_offsets):
    host = {tuple(span): i for i, span in enumerate(host_offsets)
            if 4 <= i < len(host_offsets) - 1 and span[1] > span[0]}
    return [(i, host[tuple(span)]) for i, span in enumerate(donor_offsets)
            if 4 <= i < len(donor_offsets) - 1 and tuple(span) in host]


def build_jobs(tokenizer, packs, bounds):
    anchors = [packs[key]['pt'] for _, key, _ in bounds]
    assert all(len(pack) == 141 for pack in anchors), 'Unexpected text anchor count'
    jobs = []
    for i, pair in enumerate(zip(*anchors, strict=True)):
        prompt = pair[0]['prompt']
        if any(item['prompt'] != prompt or item['o_off'] != pair[0]['o_off'] for item in pair[1:]):
            raise ValueError(f'Donor anchors disagree at {i}')
        enc = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
        matches = aligned_rows(pair[0]['o_off'], enc.offset_mapping)
        if len(matches) < 8:
            continue
        oi, qi = zip(*matches)
        for (_, key, _), item in zip(bounds, pair):
            if tuple(item[PACK_KEY[key]].shape) != (len(item['o_off']), 2048):
                raise ValueError(f'Unexpected donor feature shape at {key}/{i}')
        jobs.append((i, pair, enc.input_ids, list(oi), list(qi)))
    if not jobs or not any(job[0] % 5 == 0 for job in jobs) or not any(job[0] % 5 for job in jobs):
        raise ValueError('Missing aligned fit or held-out anchors')
    print(f'[align] {len(jobs)}/141 usable prompts; {sum(len(job[3]) for job in jobs)} token pairs', flush=True)
    return jobs


def fit_bounds(model, tokenizer, packs, bounds, out: Path):
    """Capture host bundles at `bounds` and write one Procrustes initializer per boundary."""
    jobs = build_jobs(tokenizer, packs, bounds)
    captured = {}
    pairs = {q: {True: [], False: []} for q, _, _ in bounds}

    def capture(q):
        def hook(module, args, kwargs):
            hs = kwargs['hidden_states'] if 'hidden_states' in kwargs else args[0]
            captured[q] = hs.detach()
            if q == bounds[-1][0]:
                raise PrefixCaptured
        return hook

    handles = [get_layers(model)[q].register_forward_pre_hook(capture(q), with_kwargs=True)
               for q, _, _ in bounds]
    try:
        with torch.inference_mode():
            for count, (i, pair, ids, oi, qi) in enumerate(jobs, 1):
                captured.clear()
                ids = torch.tensor([ids], dtype=torch.long, device='cuda')
                try:
                    text_model(model)(input_ids=ids, use_cache=False)
                except PrefixCaptured:
                    pass
                if set(captured) != set(pairs):
                    raise RuntimeError(f'Missing host boundary on prompt {i}: {sorted(captured)}')
                for (q, key, _), item in zip(bounds, pair):
                    y = captured[q][0, qi].reshape(len(qi), -1).float().cpu()
                    if y.shape[-1] != 8192 or not torch.isfinite(y).all():
                        raise RuntimeError(f'Invalid captured Q{q} bundle on prompt {i}')
                    pairs[q][i % 5 == 0].append((item[PACK_KEY[key]][oi].float(), y))
                if count == 1 or count % 10 == 0 or count == len(jobs):
                    print(f'[capture] {count}/{len(jobs)}', flush=True)
    finally:
        for handle in handles:
            handle.remove()
    del captured
    torch.cuda.empty_cache()

    result = {}
    for q, _, _ in bounds:
        tr, te = pairs[q][False], pairs[q][True]
        xtr, ytr = [torch.cat(a) for a in zip(*tr)]
        xte, yte = [torch.cat(a) for a in zip(*te)]
        Q, scale, mx, my, cos, r2 = fit_procrustes_init(xtr.cuda(), ytr.cuda(), xte.cuda(), yte.cuda())
        err = float((Q @ Q.T - torch.eye(Q.size(0))).abs().max())
        if not all(torch.isfinite(t).all() for t in (Q, mx, my)) or not torch.isfinite(torch.tensor([scale, cos, r2, err])).all() or scale <= 0 or err > 1e-4:
            raise RuntimeError(f'Invalid Q{q} Procrustes initializer')
        result[q] = dict(q_init=Q, s_init=scale, mx_init=mx, my_init=my,
                         heldout_cos=cos, heldout_r2=r2, iso_err=err,
                         fit_tokens=len(xtr), heldout_tokens=len(xte))
        print(f'[fit] Q{q} scale={scale:.4g} heldout_cos={cos:.4f} R2={r2:.4f} iso={err:.2e}', flush=True)
    if out:
        temp = out.with_suffix('.tmp')
        torch.save(dict(boundaries=bounds, source_prompts=141, aligned_prompts=len(jobs), bridges=result), temp)
        temp.replace(out)
        print(f'Q4_PROCRUSTES_OK {out}', flush=True)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='/content/q4')
    ap.add_argument('--packs', default='/content')
    ap.add_argument('--ple-table', default='/content/q4_ple_bf16.bin')
    ap.add_argument('--out', type=Path, default=Path('/content/q4_q10_q13_procrustes.pt'))
    ap.add_argument('--bounds', type=int, nargs='+', choices=[6, 8, 10, 13], default=[10, 13])
    args = ap.parse_args()
    bounds = [b for b in BOUNDARIES if b[0] in args.bounds]
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    packs = load_packs(args.packs, bounds)

    model = load_host(args.model)
    DiskNGramEmbedding(args.ple_table).install(model)
    fit_bounds(model, tokenizer, packs, bounds, args.out)
    del model
    torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
