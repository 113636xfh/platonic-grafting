"""CORE-631 evaluation pass over every trained Qwen4 graft artifact, one model load."""
import traceback
from pathlib import Path

import torch
from transformers import AutoTokenizer

from ple_disk_table import DiskNGramEmbedding
from q4_eval_core import CoreEval
from q4_multi import load_host

ROOT = Path('/content')
PLAN = [((10,), 'Q4 1/4 O09->Q10 Ep1', 'eval_q4_q10_core631.json'),
        ((13,), 'Q4 1/3 O12->Q13 Ep1', 'eval_q4_q13_core631.json'),
        ((6, 8, 10, 13), 'Q4 four O06/O07/O09/O12 Ep1', 'eval_q4_four_core631.json')]


def main():
    model = load_host(str(ROOT / 'q4'))
    DiskNGramEmbedding(str(ROOT / 'q4_ple_bf16.bin')).install(model)
    ev = CoreEval(model, AutoTokenizer.from_pretrained(str(ROOT / 'q4'), local_files_only=True))
    failures = []
    for sites, tag, out in PLAN:
        ckpt = ROOT / f"q4_{'_'.join('q' + str(q) for q in sites)}_ep1.pt"
        target = ROOT / out
        if target.exists():
            print(f'[skip] evaluation exists: {target}', flush=True)
            continue
        if not ckpt.exists():
            print(f'[skip] no checkpoint {ckpt}', flush=True)
            continue
        print(f'\n===== eval {tag} =====', flush=True)
        for size in (6, 4, 2, 1):
            try:
                ev.run(ckpt, ROOT / 'core_eval_pack.pt', target, size, tag)
                ev.close()
                break
            except torch.OutOfMemoryError as exc:
                print(f'[eval-oom] batch={size}: retrying smaller', flush=True)
                ev.close()
                failures.append((tag, f'oom@{size}'))
            except Exception as exc:
                failures.append((tag, repr(exc)))
                print(f'[eval-failed] {tag}: {exc}', flush=True)
                traceback.print_exc()
                ev.close()
                break
    print('[failures]', failures, flush=True)
    print('Q4_EVAL_PASS_DONE', flush=True)


if __name__ == '__main__':
    main()
