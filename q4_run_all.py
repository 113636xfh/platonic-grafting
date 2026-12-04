"""One GPU session, three experiments, results in delivery order.

Q10 single bridge -> CORE-631 eval
Q13 single bridge -> CORE-631 eval
Q6/Q8/Q10/Q13 four-bridge joint (Procrustes for Q6/Q8 fitted here) -> CORE-631 eval

Every stage is skipped if its artifact already exists, and each evaluation journals per-item
predictions so an interrupted run resumes where it stopped.
"""
import argparse
import traceback
from pathlib import Path

import torch
from transformers import AutoTokenizer

import q4_procrustes as P
import q4_train as T
from ple_disk_table import DiskNGramEmbedding
from q4_eval_core import CoreEval
from q4_multi import BOUNDARIES, load_host, load_packs

ROOT = Path('/content')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, default=ROOT)
    ap.add_argument('--train-batch', type=int, default=2)
    ap.add_argument('--eval-batch', type=int, default=10)
    ap.add_argument('--max-len', type=int, default=512)
    ap.add_argument('--lr', type=float, default=4e-4)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    root, root_str = args.root, str(args.root)
    model = load_host(f'{root_str}/q4')
    DiskNGramEmbedding(f'{root_str}/q4_ple_bf16.bin').install(model)
    tokenizer = AutoTokenizer.from_pretrained(f'{root_str}/q4', local_files_only=True)
    cfg = getattr(model.config, 'text_config', model.config)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    packs = load_packs(root_str, BOUNDARIES)
    init2 = torch.load(root / 'q4_q10_q13_procrustes.pt', map_location='cpu', weights_only=True)['bridges']
    train_args = argparse.Namespace(batch_size=args.train_batch, bench_steps=3, check_only=False,
                                    max_len=args.max_len, lr=args.lr, seed=args.seed, pad_id=pad_id)
    evaluator = CoreEval(model, tokenizer)
    failures = []

    def train(sites, init, label):
        out = root / f"q4_{'_'.join('q' + str(q) for q in sites)}_ep1.pt"
        if out.exists():
            print(f'[skip] trained artifact exists: {out}', flush=True)
            return out
        bounds = [b for b in BOUNDARIES if b[0] in sites]
        rows = T.prepare(tokenizer, packs, bounds, args.max_len)
        T.fit(model, bounds, init, rows, cfg, out, train_args)
        torch.cuda.empty_cache()
        return out

    def evaluate(ckpt, tag, out):
        if Path(out).exists():
            print(f'[skip] evaluation exists: {out}', flush=True)
            return
        if ckpt is None or not Path(ckpt).exists():
            print(f'[skip] no checkpoint for {tag}: {ckpt}', flush=True)
            return
        try:
            evaluator.run(Path(ckpt), root / 'core_eval_pack.pt', Path(out), args.eval_batch, tag)
        finally:
            # an evaluation that dies part-way must still detach its graft hooks, otherwise its
            # stale audio mask corrupts every later stage running in this process
            evaluator.close()
            torch.cuda.empty_cache()

    def stage(name, fn):
        print(f'\n===== {name} =====', flush=True)
        try:
            return fn()
        except Exception as exc:
            failures.append((name, repr(exc)))
            print(f'[stage-failed] {name}: {exc}', flush=True)
            traceback.print_exc()
            torch.cuda.empty_cache()
            return None

    def four_init():
        merged_path = root / 'q4_four_procrustes.pt'
        if merged_path.exists():
            print(f'[skip] four-bridge initializer exists: {merged_path}', flush=True)
            return torch.load(merged_path, map_location='cpu', weights_only=True)['bridges']
        bounds68 = [b for b in BOUNDARIES if b[0] in (6, 8)]
        fresh = P.fit_bounds(model, tokenizer, packs, bounds68, None)
        fresh = {q: {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in d.items()} for q, d in fresh.items()}
        bridges = {**fresh, **{q: init2[q] for q in (10, 13)}}
        temp = merged_path.with_suffix('.tmp')
        torch.save(dict(boundaries=[list(b) for b in BOUNDARIES], source_prompts=141,
                        note='Q6/Q8 fitted here; Q10/Q13 reuse the verified single-boundary fits',
                        bridges=bridges), temp)
        temp.replace(merged_path)
        print(f'Q4_PROCRUSTES_OK {merged_path}', flush=True)
        return bridges

    q10 = stage('train-q10', lambda: train((10,), {10: init2[10]}, 'q10'))
    stage('eval-q10', lambda: evaluate(q10, 'Q4 1/4 O09->Q10 Ep1', root / 'eval_q4_q10_core631.json'))
    q13 = stage('train-q13', lambda: train((13,), {13: init2[13]}, 'q13'))
    stage('eval-q13', lambda: evaluate(q13, 'Q4 1/3 O12->Q13 Ep1', root / 'eval_q4_q13_core631.json'))
    init4 = stage('procrustes-q6-q8', four_init)
    q4 = stage('train-four', lambda: train((6, 8, 10, 13), init4, 'four'))
    stage('eval-four', lambda: evaluate(q4, 'Q4 four O06/O07/O09/O12 Ep1', root / 'eval_q4_four_core631.json'))

    print('[failures]', failures, flush=True)
    print('Q4_DELIVERY_PASS_DONE', flush=True)


if __name__ == '__main__':
    main()
