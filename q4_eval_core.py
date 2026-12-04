"""CORE-631 greedy evaluation of a trained Qwen4 graft (NF4 host + disk PLE table).

Protocol matches the 27B graft evaluations: chat-wrapped question, donor audio bundle spliced in
at the graft boundary, greedy decoding, letter/answer parsing with the same scorer.

The graft writes its bundle during the *prefill* only; a one-shot pre-hook on the embedding
module clears the graft state before the first cached decode step, so generated tokens travel
through the host without further injection (they are not audio rows). `check_generate` verifies
on real items that the cached decoding path agrees with a plain full forward, which is what
training used; if it disagrees, decoding runs with the cache disabled.
"""
import argparse
import json
import re
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from hyperconn_bridge import HyperConnStiefelBridge
from ple_disk_table import DiskNGramEmbedding
from q4_multi import BOUNDARIES, Graft, get_embed, load_host, text_model

CUT_KEY = {6: 'h6', 8: 'h7', 10: 'h9', 13: 'h12'}


# --------------------------------------------------------------------------- scoring
def score_pred(it, pred):
    sl = it['slice']
    if 'ans_letter' in it:
        let = it['ans_letter']
        p = pred.strip()
        m_par = re.search(r'\(([A-D])\)', p[:16])
        if m_par:
            return int(m_par.group(1) == let)
        m_dot = re.match(r'^\s*([A-D])[\)\.\:\s]', p)
        if m_dot:
            return int(m_dot.group(1) == let)
        m_wd = re.search(r'(?:option|answer)\s*(?:is|:)?\s*\(?([A-D])\b', p, re.I)
        if m_wd:
            return int(m_wd.group(1).upper() == let)
        if len(p) == 1 and p.upper() in 'ABCD':
            return int(p.upper() == let)
        if it.get('ans_text') and len(it['ans_text']) > 2 and it['ans_text'].lower() in p.lower():
            return 1
        return 0
    if sl == 'asr':
        gt = it['a'].strip().lower()
        p = pred.strip().lower()
        return int(gt == p or (len(gt) > 4 and gt[:6] in p))
    gt_emo = it['a'].split('\n')[0].replace('情绪：', '').strip()
    return int(gt_emo in pred)


def summarize(tag, records):
    by_b, by_s = {}, {}
    for r in records:
        for key, field in ((by_b, 'bench'), (by_s, 'slice')):
            key.setdefault(r[field], [0, 0])
            key[r[field]][0] += r['hit']
            key[r[field]][1] += 1
    b_str = ' | '.join(f'{k}:{v[0]}/{v[1]}({v[0]/v[1]*100:.1f}%)' for k, v in sorted(by_b.items()))
    s_str = ' '.join(f'{k}={v[0]}/{v[1]}({v[0]/v[1]*100:.1f}%)' for k, v in sorted(by_s.items()))
    ok = sum(r['hit'] for r in records)
    print(f'[{tag:30s} | CORE] {b_str}', flush=True)
    print(f'    total={ok}/{len(records)} ({ok/len(records)*100:.1f}%) slices: {s_str}', flush=True)
    return {
        'tag': tag,
        'overall': {'ok': ok, 'tot': len(records), 'pct': round(ok / len(records) * 100, 2)},
        'by_bench': {k: {'ok': v[0], 'tot': v[1], 'pct': round(v[0] / v[1] * 100, 2)} for k, v in by_b.items()},
        'by_slice': {k: {'ok': v[0], 'tot': v[1], 'pct': round(v[0] / v[1] * 100, 2)} for k, v in by_s.items()},
    }


# --------------------------------------------------------------------------- evaluator
class CoreEval:
    def __init__(self, model, tokenizer, max_len=1024):
        self.model, self.tok, self.tm = model, tokenizer, text_model(model)
        cfg = getattr(model.config, 'text_config', model.config)
        self.hc, self.d_stream = int(cfg.hc_count), int(cfg.hidden_size)
        self.pad_id = tokenizer.pad_token_id
        if self.pad_id is None:
            self.pad_id = tokenizer.eos_token_id
        self.pre = tokenizer.encode('<|im_start|>user\n', add_special_tokens=False)
        self.stop = tokenizer.convert_tokens_to_ids('<|im_end|>')
        if self.stop is None or tokenizer.convert_ids_to_tokens(self.stop) != '<|im_end|>':
            raise ValueError('Missing Qwen end-of-turn token')
        self.max_len = max_len
        self.bounds = None

    def load(self, ckpt: Path):
        art = torch.load(ckpt, map_location='cpu', weights_only=True)
        self.bounds = [tuple(b) for b in art['boundaries']]
        sites = [q for q, _, _ in self.bounds]
        bridges = torch.nn.ModuleList([
            HyperConnStiefelBridge(2048, self.hc, self.d_stream, device='cuda') for _ in sites])
        for bridge, state in zip(bridges, art['state']):
            bridge.load_state_dict(state)
            err = bridge.isometry_error()
            if not torch.isfinite(torch.tensor(err)) or err > 1e-4:
                raise RuntimeError(f'Q{sites} bridge failed isometry check: {err}')
        mix = None
        if art.get('mix_logits') is not None:
            mix = torch.nn.Parameter(art['mix_logits'].cuda(), requires_grad=False)
        self.art_mix = art.get('mix_current_weights')
        self.graft = Graft(self.model, [(q, key) for q, key, _ in self.bounds], bridges, mix_logits=mix)
        self.sites, self.bridges = sites, bridges
        print(f'[graft] {Path(ckpt).name} boundaries Q{sites} mix={self.art_mix}', flush=True)
        return art

    def close(self):
        if getattr(self, 'graft', None) is not None:
            self.graft.remove()
            self.graft = None
        self.bridges = None
        self.bounds = None
        torch.cuda.empty_cache()

    def prepare(self, core):
        items = []
        for it in core:
            feats = {key: it[CUT_KEY[q]] for q, key, _ in self.bounds}
            n = next(iter(feats.values())).shape[0]
            if any(f.shape[1] != 2048 or f.shape[0] != n for f in feats.values()):
                raise ValueError(f'Donor rows disagree for {it["id"]}')
            suffix = self.tok.encode(f"\n{it['q']}<|im_end|>\n<|im_start|>assistant\n"
                                     f"<think>\n\n</think>\n\n", add_special_tokens=False)
            room = self.max_len - 24 - len(self.pre) - n
            if room < 8:
                raise ValueError(f'{it["id"]}: {n} audio rows leave no room for the question')
            if len(suffix) > room:
                print(f'[truncate] {it["id"]} question {len(suffix)} -> {room} tokens', flush=True)
                suffix = suffix[:room]
            items.append({'item': it, 'ids': self.pre + [self.stop] * n + suffix, 'n': n,
                          'feats': feats, 'max_new': 7 if 'ans_letter' in it else 20})
        return items

    # -- batching and decoding -------------------------------------------------
    def _pack(self, batch):
        """Left-pad: generation continues from the final column, so a right-padded row would
        resume from a pad token instead of the example's own last token."""
        widths = [len(x['ids']) for x in batch]
        width = max(widths)
        ids = torch.full((len(batch), width), self.pad_id, dtype=torch.long, device='cuda')
        att = torch.zeros((len(batch), width), dtype=torch.long, device='cuda')
        rows = torch.zeros((len(batch), width), dtype=torch.bool, device='cuda')
        for i, x in enumerate(batch):
            off = width - widths[i]
            ids[i, off:off + widths[i]] = torch.tensor(x['ids'], device='cuda')
            att[i, off:] = 1
            rows[i, off + len(self.pre):off + len(self.pre) + x['n']] = True
        feats = {k: torch.cat([x['feats'][k] for x in batch], 0).cuda() for k in batch[0]['feats']}
        return ids, att, rows, widths, feats

    def _prefill_once(self):
        """Clear the graft after the prefill forward, before any cached decode step."""
        state = {'calls': 0, 'handle': None}

        def pre(module, args, kwargs):
            state['calls'] += 1
            if state['calls'] == 2:
                self.graft.state = None

        state['handle'] = get_embed(self.model).register_forward_pre_hook(pre, with_kwargs=True)
        return state

    def decode(self, batch, use_cache=True):
        ids, att, rows, widths, feats = self._pack(batch)
        self.graft.state = (rows, feats)
        guard = self._prefill_once()
        try:
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                out = self.model.generate(input_ids=ids, attention_mask=att, do_sample=False,
                                          max_new_tokens=max(x['max_new'] for x in batch),
                                          use_cache=use_cache, output_router_logits=False,
                                          pad_token_id=self.pad_id, eos_token_id=self.stop,
                                          return_dict_in_generate=False)
        finally:
            guard['handle'].remove()
            self.graft.state = None
        width = ids.shape[1]  # generated tokens always start after the padded prompt
        return [out[i, width:].tolist() for i in range(len(batch))]

    def cut(self, x, toks):
        """Apply the same per-item stopping rules the 27B evaluation used."""
        keep = []
        for t in toks:
            if t == self.stop or t == self.pad_id or len(keep) >= x['max_new']:
                break
            keep.append(t)
            if 'ans_letter' in x['item'] and ')' in self.tok.decode(keep, skip_special_tokens=True):
                break
        return keep

    @torch.no_grad()
    def check_generate(self, items):
        """Cached decoding must produce the same answer string as re-running the full forward.

        Comparing only the first token would prove nothing: that token comes out of the prefill
        in both paths. The whole short answer does exercise the cached decode steps (including
        the PLE n-gram path, which only ever sees the new token once a cache is in use).
        """
        report = []
        for x in items[:2]:
            slow = self.cut(x, self.decode([x], use_cache=False)[0])
            fast = self.cut(x, self.decode([x], use_cache=True)[0])
            report.append({'uncached': self.tok.decode(slow, skip_special_tokens=True)[:28],
                           'cached': self.tok.decode(fast, skip_special_tokens=True)[:28],
                           'same': slow == fast})
        print(f'[gen-check] {report}', flush=True)
        return all(r['same'] for r in report)

    @torch.no_grad()
    def check_batch(self, items):
        """Batched decoding must not change an answer relative to decoding alone."""
        solo = []
        for x in items:
            solo.append(self.cut(x, self.decode([x])[0]))
        together = [self.cut(x, toks) for x, toks in zip(items, self.decode(items))]
        report = []
        for x, a, b in zip(items, solo, together):
            sa, sb = self.tok.decode(a, skip_special_tokens=True)[:24], self.tok.decode(b, skip_special_tokens=True)[:24]
            report.append({'alone': sa, 'batched': sb, 'same': a == b})
        print(f'[batch-check] {report}', flush=True)
        return all(r['same'] for r in report)

    # -- full evaluation -------------------------------------------------------
    def run(self, ckpt, core_path, out_json, batch_size=4, tag=None):
        tag = tag or Path(ckpt).stem
        if self.bounds is None:
            self.load(ckpt)
        core = torch.load(core_path, map_location='cpu', weights_only=False)
        items = self.prepare(core)
        journal = Path(str(out_json) + '.jsonl')
        done = {}
        if journal.exists():
            for line in journal.read_text(encoding='utf-8').splitlines():
                rec = json.loads(line)
                done[rec['id']] = rec
            print(f'[resume] {len(done)}/{len(items)} records already in {journal}', flush=True)
        todo = [x for x in items if x['item']['id'] not in done]
        use_cache = self.check_generate(todo[:2] or items[:2])
        self.check_batch(todo[:4])
        print(f'[gen] {len(todo)} items, batch={batch_size}, cached={use_cache}', flush=True)
        ordered = sorted(todo, key=lambda x: len(x['ids']))
        t0 = time.time()
        with journal.open('a', encoding='utf-8') as fh:
            for start in range(0, len(ordered), batch_size):
                batch = ordered[start:start + batch_size]
                gen = self.decode(batch, use_cache)
                for x, toks in zip(batch, gen):
                    it = x['item']
                    pred = self.tok.decode(self.cut(x, toks), skip_special_tokens=True).strip()
                    rec = {'id': it['id'], 'bench': it['bench'], 'slice': it['slice'],
                           'gt': it['a'], 'pred': pred, 'hit': score_pred(it, pred),
                           'audio_rows': x['n'], 'width': len(x['ids'])}
                    done[it['id']] = rec
                    fh.write(json.dumps(rec, ensure_ascii=False) + '\n')
                    if start == 0:
                        print(f'    [{tag[:18]} {it["bench"]:14s}] GT={it["a"][:32]!r} => {pred[:44]!r}', flush=True)
                fh.flush()
                if (start // batch_size + 1) % 10 == 0:
                    ok = sum(r['hit'] for r in done.values())
                    print(f'  {tag}: {len(done)}/{len(items)} acc={ok/len(done)*100:.1f}% '
                          f'({time.time()-t0:.0f}s) vram={torch.cuda.max_memory_allocated()/2**30:.2f}GiB', flush=True)
        records = [done[x['item']['id']] for x in items]
        summary = summarize(tag, records)
        summary.update(boundaries=[[q, k, c] for q, k, c in self.bounds], mix=self.art_mix,
                       checkpoint=str(ckpt), batch_size=batch_size, cached=use_cache,
                       evaluated=len(records), core_items=len(core))
        temp = Path(str(out_json) + '.tmp')
        temp.write_text(json.dumps({'summary': summary, 'records': records}, ensure_ascii=False, indent=1),
                        encoding='utf-8')
        temp.replace(out_json)
        print(f'[saved] {out_json}', flush=True)
        return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', type=Path, required=True)
    ap.add_argument('--core', type=Path, default=Path('/content/core_eval_pack.pt'))
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--root', type=Path, default=Path('/content'))
    ap.add_argument('--batch-size', type=int, default=4)
    ap.add_argument('--max-len', type=int, default=1024)
    ap.add_argument('--tag')
    args = ap.parse_args()
    model_dir = str(args.root / 'q4')
    model = load_host(model_dir)
    DiskNGramEmbedding(str(args.root / 'q4_ple_bf16.bin')).install(model)
    ev = CoreEval(model, AutoTokenizer.from_pretrained(model_dir, local_files_only=True), args.max_len)
    ev.run(args.ckpt, args.core, args.out, args.batch_size, args.tag)
    ev.close()
    print('Q4_CORE_EVAL_OK', flush=True)


if __name__ == '__main__':
    main()
