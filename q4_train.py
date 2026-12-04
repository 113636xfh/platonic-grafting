"""Run Q10 and Q13 independently, or the separate four-boundary joint experiment."""
import argparse
import math
from pathlib import Path
import random
import time

import torch
from transformers import AutoTokenizer

from hyperconn_bridge import HyperConnStiefelBridge
from ple_disk_table import DiskNGramEmbedding
from q4_multi import BOUNDARIES, Graft, load_host, load_packs, text_model

MODES = {'singles': [(10,), (13,)], 'four': [(6, 8, 10, 13)]}


def prepare(tokenizer, packs, bounds, max_len):
    pre = tokenizer.encode('<|im_start|>user\n', add_special_tokens=False)
    stop = tokenizer.convert_tokens_to_ids('<|im_end|>')
    if stop is None or tokenizer.convert_ids_to_tokens(stop) != '<|im_end|>':
        raise ValueError('Missing Qwen end-of-turn token')
    ordered = [packs[key]['tr'] for _, key, _ in bounds]
    rows = []
    for items in zip(*ordered, strict=True):
        item = items[0]
        fields = tuple(item[k] for k in ('slice', 'id', 'q', 'a'))
        n = len(item['h_aud'])
        for other in items:
            if tuple(other[k] for k in ('slice', 'id', 'q', 'a')) != fields or other['h_aud'].shape != (n, 2048):
                raise ValueError(f'Donor packs do not agree for {fields[:2]}')
        if not n or not item['a'].strip():
            continue
        suffix = tokenizer.encode(f"\n{item['q']}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                                  add_special_tokens=False)
        target = tokenizer.encode(item['a'].strip(), add_special_tokens=False) + [stop]
        prefix = pre + [stop] * n + suffix
        if len(prefix) + len(target) <= max_len:
            rows.append((prefix, target, len(pre), n,
                         {key: it['h_aud'] for (_, key, _), it in zip(bounds, items)}))
    if not rows:
        raise ValueError('No usable training examples')
    return rows


def collate(rows, pad_id, device='cuda'):
    """Right-pad examples; concatenate audio features in the mask's row-major order."""
    width = max(len(prefix) + len(target) for prefix, target, *_ in rows)
    ids = torch.full((len(rows), width), pad_id, dtype=torch.long)
    labels = torch.full_like(ids, -100)
    attention = torch.zeros_like(ids)
    mask = torch.zeros_like(ids, dtype=torch.bool)
    keys = tuple(rows[0][4])
    for i, (prefix, target, start, n, _) in enumerate(rows):
        end = len(prefix) + len(target)
        ids[i, :end] = torch.tensor(prefix + target)
        labels[i, len(prefix):end] = torch.tensor(target)
        attention[i, :end] = 1
        mask[i, start:start+n] = True
    feats = {key: torch.cat([row[4][key] for row in rows], dim=0) for key in keys}
    return ids.to(device), labels.to(device), attention.to(device), mask.to(device), feats


def supervised_loss(model, ids, labels, attention):
    # HF causal LM shifts labels by one and ignores -100. Select precisely those
    # predecessor hidden states before applying the frozen 248k-wide LM head.
    batch, pos = torch.where(labels[:, 1:] != -100)
    if not batch.numel():
        raise ValueError('Batch has no supervised targets')
    hidden = text_model(model)(input_ids=ids, attention_mask=attention, use_cache=False,
                               output_router_logits=False).last_hidden_state
    return torch.nn.functional.cross_entropy(model.lm_head(hidden[batch, pos]).float(), labels[batch, pos + 1])


def fit(model, bounds, init, rows, cfg, output, args):
    sites = [q for q, _, _ in bounds]
    bridges = torch.nn.ModuleList([
        HyperConnStiefelBridge(2048, cfg.hc_count, cfg.hidden_size, device='cuda',
                               **{k: init[q][k] for k in ('q_init', 's_init', 'mx_init', 'my_init')})
        for q in sites
    ])
    for q, b in zip(sites, bridges):
        err = b.isometry_error()
        if not math.isfinite(err) or err > 1e-4:
            raise RuntimeError(f'Q{q} initializer failed isometry check: {err}')
    mix_logits = (torch.nn.Parameter(torch.zeros(len(sites) - 1, device='cuda'))
                  if len(sites) > 1 else None)
    params = list(bridges.parameters()) + ([] if mix_logits is None else [mix_logits])
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    graft = Graft(model, [(q, key) for q, key, _ in bounds], bridges, mix_logits=mix_logits)

    def mix_report():
        if mix_logits is None:
            return {}
        return dict(zip(sites[1:], mix_logits.detach().sigmoid().cpu().tolist(), strict=True))
    indices = list(range(len(rows)))
    random.Random(args.seed).shuffle(indices)
    if args.check_only:
        indices = indices[:args.batch_size * args.bench_steps]
    batches = [indices[i:i + args.batch_size] for i in range(0, len(indices), args.batch_size)]
    progress = output.with_name(output.stem + '_progress.pt')
    start_at = 0
    if not args.check_only and progress.exists():
        saved = torch.load(progress, map_location='cpu', weights_only=True)
        if (saved['boundaries'], saved['seed'], saved['batch_size'], saved['examples'], saved['max_len'], saved['lr']) != (
            bounds, args.seed, args.batch_size, len(indices), args.max_len, args.lr
        ):
            raise ValueError(f'Resume configuration differs from {progress}')
        bridges.load_state_dict(saved['bridges'])
        if mix_logits is not None:
            with torch.no_grad():
                mix_logits.copy_(saved['mix_logits'])
        opt.load_state_dict(saved['optimizer'])
        start_at = saved['step']
        print(f'[resume] Q{sites} {start_at}/{len(batches)}', flush=True)
    t0 = time.monotonic()
    timed_samples = 0
    timed_seconds = 0.0
    print(f'[run] Q{sites}, {len(indices)} examples, batch_size={args.batch_size}, '
          f'check_only={args.check_only}', flush=True)
    if mix_logits is not None:
        print(f'[mix] initial current-bridge weights: {mix_report()}', flush=True)
    try:
        for step, batch in enumerate(batches[start_at:], start_at + 1):
            if args.check_only:
                torch.cuda.synchronize()
            step_start = time.monotonic()
            ids, labels, attention, mask, feats = collate([rows[idx] for idx in batch], args.pad_id)
            graft.state = (mask, feats)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = supervised_loss(model, ids, labels, attention)
            value = loss.detach().item()
            if not math.isfinite(value):
                raise RuntimeError(f'Non-finite loss at step {step}')
            loss.backward()
            if step == 1:
                leaves = [b.bridge.q_mod.parametrizations.weight.original for b in bridges]
                norms = [p.grad.norm().item() if p.grad is not None else 0.0 for p in leaves]
                if not all(math.isfinite(x) and x > 0 for x in norms):
                    raise RuntimeError(f'Invalid bridge gradients at Q{sites}: {norms}')
                print(f'[backward] Q{sites} grads={norms}', flush=True)
                if mix_logits is not None:
                    mix_grad = mix_logits.grad
                    if mix_grad is None or not torch.isfinite(mix_grad).all():
                        raise RuntimeError('Invalid mix coefficient gradients')
                    print(f'[mix] first gradient: {mix_grad.detach().cpu().tolist()}', flush=True)
            opt.step()
            if not args.check_only and (step == 1 or step % 25 == 0):
                temp = progress.with_suffix('.tmp')
                torch.save(dict(boundaries=bounds, seed=args.seed, batch_size=args.batch_size,
                                examples=len(indices), max_len=args.max_len, lr=args.lr, step=step,
                                bridges=bridges.state_dict(), optimizer=opt.state_dict(),
                                mix_logits=None if mix_logits is None else mix_logits.detach().cpu()), temp)
                temp.replace(progress)
                print(f'[checkpoint] {progress} step={step}', flush=True)
            if args.check_only:
                torch.cuda.synchronize()
                duration = time.monotonic() - step_start
                if step > 1 or args.bench_steps == 1:
                    timed_samples += len(batch)
                    timed_seconds += duration
                print(f'[bench-step] batch={len(batch)} seq_width={ids.shape[1]} sec={duration:.3f}', flush=True)
            if step <= 2 or step % 5 == 0 or step == len(batches):
                print(f'[step] Q{sites} {step}/{len(batches)} CE={value:.4f} '
                      f'elapsed={time.monotonic()-t0:.1f}s peak={torch.cuda.max_memory_allocated()/2**30:.2f}GiB', flush=True)
                if mix_logits is not None:
                    print(f'[mix] step={step} current-bridge weights: {mix_report()}', flush=True)
    finally:
        graft.remove()
    if args.check_only:
        if timed_samples < 1:
            raise RuntimeError('Benchmark has no timed samples')
        rate = timed_seconds / timed_samples
        print(f'[bench] Q{sites} batch={args.batch_size} samples={timed_samples} '
              f'sec_per_sample={rate:.3f} '
              f'peak={torch.cuda.max_memory_allocated()/2**30:.2f}GiB', flush=True)
        return rate
    else:
        temp = output.with_suffix('.tmp')
        artifact = dict(boundaries=bounds, state=[b.state_dict() for b in bridges],
                        d_in=2048, hc=cfg.hc_count, d_stream=cfg.hidden_size,
                        examples=len(indices), batch_size=args.batch_size, seed=args.seed)
        if mix_logits is not None:
            artifact.update(mix_logits=mix_logits.detach().cpu(), mix_current_weights=mix_report())
        torch.save(artifact, temp)
        temp.replace(output)
        progress.unlink(missing_ok=True)
        print(f'[saved] {output}', flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=MODES, required=True)
    p.add_argument('--init', type=Path, required=True)
    p.add_argument('--check-only', action='store_true')
    p.add_argument('--batch-size', type=int, default=1)
    p.add_argument('--bench-steps', type=int, default=3)
    p.add_argument('--bench-batches', type=int, nargs='+')
    p.add_argument('--auto-batches', type=int, nargs='+', help='Probe sizes on each run, then train with fastest passing size')
    p.add_argument('--root', type=Path, default=Path('/content'))
    p.add_argument('--max-len', type=int, default=512)
    p.add_argument('--lr', type=float, default=4e-4)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    if args.batch_size < 1 or args.bench_steps < 1:
        p.error('batch size and benchmark steps must be positive')
    if args.bench_batches and (not args.check_only or min(args.bench_batches) < 1):
        p.error('--bench-batches requires --check-only and positive sizes')
    if args.auto_batches and (args.check_only or min(args.auto_batches) < 1):
        p.error('--auto-batches requires training mode and positive sizes')
    init = torch.load(args.init, map_location='cpu', weights_only=True)['bridges']
    requested = MODES[args.mode]
    if not set().union(*requested).issubset(init):
        raise ValueError('Missing verified Procrustes initializer for requested boundaries')
    model_dir = str(args.root / 'q4')
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    args.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    union = [b for b in BOUNDARIES if any(b[0] in group for group in requested)]
    packs = load_packs(str(args.root), union)
    plans = []
    for sites in requested:
        bounds = [b for b in union if b[0] in sites]
        output = args.root / f"q4_{'_'.join('q'+str(q) for q in sites)}_ep1.pt"
        if not args.check_only and output.exists():
            raise FileExistsError(output)
        plans.append((bounds, prepare(tokenizer, packs, bounds, args.max_len), output))
    model = load_host(model_dir)
    DiskNGramEmbedding(str(args.root / 'q4_ple_bf16.bin')).install(model)
    cfg = getattr(model.config, 'text_config', model.config)
    if args.bench_batches:
        bounds, rows, output = plans[0]
        for size in args.bench_batches:
            args.batch_size = size
            torch.cuda.reset_peak_memory_stats()
            fit(model, bounds, init, rows, cfg, output, args)
    else:
        for bounds, rows, output in plans:
            if args.auto_batches:
                progress = output.with_name(output.stem + '_progress.pt')
                if progress.exists():
                    args.batch_size = torch.load(progress, map_location='cpu', weights_only=True)['batch_size']
                else:
                    rates = []
                    args.check_only = True
                    for size in args.auto_batches:
                        args.batch_size = size
                        torch.cuda.reset_peak_memory_stats()
                        oom = False
                        try:
                            rate = fit(model, bounds, init, rows, cfg, output, args)
                            rates.append((rate, size))
                        except torch.OutOfMemoryError as exc:
                            print(f'[probe-oom] batch={size}: {exc}', flush=True)
                            oom = True
                        torch.cuda.empty_cache()
                        if oom and rates:
                            break
                    args.check_only = False
                    if not rates:
                        raise RuntimeError('No batch size completed the preflight')
                    rate, args.batch_size = min(rates)
                    print(f'[selected] batch={args.batch_size} sec_per_sample={rate:.3f}', flush=True)
            fit(model, bounds, init, rows, cfg, output, args)
    print('Q4_TRAIN_RUNS_OK', flush=True)


if __name__ == '__main__':
    main()
