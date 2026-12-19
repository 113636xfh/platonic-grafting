"""Read-only audit of local reports, E5 manifests and Pi DSH fixtures."""

import collections
import hashlib
import re
import json
from pathlib import Path
import subprocess
import textwrap

ROOT = Path(__file__).resolve().parents[2] / "results/q4_o4_agent"


def read(p):
    return json.loads((ROOT / p).read_text(encoding="utf-8"))


def remote(host, code):
    code = textwrap.dedent(code)
    return json.loads(
        subprocess.check_output(
            ["ssh", "-o", "ConnectTimeout=5", host, "python3 -"], input=code.encode()
        )
    )


def main():
    COMMON = """
    import os,json,hashlib
    def digest(p):
        return hashlib.sha256(open(p,'rb').read()).hexdigest()
    """
    pi = remote(
        "pi",
        COMMON
        + """
    os.chdir('/tmp/audio_agent_bench/pack_200/wavs')
    print(json.dumps({p:digest(p) for p in os.listdir() if p.endswith('.wav')}))
    """,
    )
    e5 = remote(
        "e5",
        COMMON
        + """
    os.chdir('/home/xfh/o4_agent_pilot')
    d=json.load(open('v4_data/v4_all_items.json'))
    w={t['wav_path'] for t in d}
    hashes={digest(p) for p in w if p.startswith('/home/xfh/o4_agent_pilot/')}
    fresh=json.load(open('v5_data/v5_fresh_disf_slurp.json'))
    r9=json.load(open('/mnt/ssd2/r9_full/clean_full_items.json'))
    sf={}
    for sub in ['SpeechFC_SmartInteract','SpeechFC_BFCL_Single']:
        root='/mnt/hdd2/Small-audio_encoder/downloads/audio_agent_bench/FunAudioLLM__SpeechFCEval/'+sub
        for l in open(root+'/metadata.jsonl'):
            t=json.loads(l)
            gt=t['ground_truth']
            tools=t['function']
            sf.setdefault(sub,{}).setdefault(t['utterance'].strip(),[json.loads(gt) if isinstance(gt,str) else gt,len(json.loads(tools) if isinstance(tools,str) else tools),root+'/'+t['file_name'] in w])
    print(json.dumps(dict(hashes=list(hashes),v4=digest('v4_data/v4_all_items.json'),sf=sf,
        fresh=[t['bucket'] for t in fresh if digest(t['wav_path']) in hashes],
        eval=[t['ds'] for t in r9 if t.get('wav_path') in w and t['split']=='eval'])))
    """,
    )

    assert (
        e5["v4"]
        == hashlib.sha256((ROOT / "v4_all_items.json").read_bytes()).hexdigest()
    )
    d = read("v4_all_items.json")
    w = {t["wav_path"] for t in d}
    count = collections.Counter
    out = dict(
        v4_rows=len(d),
        paths=len(w),
        r9_eval=count(e5["eval"]),
        v5_reused_wav=count(e5["fresh"]),
        no_visible_target=[
            t["id"] for t in d if not t["target"].split("</think>")[-1].strip()
        ],
    )
    h = set(e5["hashes"])
    for p in ["dsh_200_results.jsonl", "dsh_complex_12_results.jsonl"]:
        rows = list(
            map(json.loads, (ROOT / p).read_text(encoding="utf-8").splitlines())
        )
        out[p] = dict(
            ok=sum(t["ok"] for t in rows),
            rc_zero=sum(t["rc"] == 0 for t in rows),
            timeout=sum(t["rc"] == -1 for t in rows),
            same_wav=count(
                t["kind"] for t in rows if t.get("wav") and pi[t["wav"]] in h
            ),
        )
    for version in ("v2", "v3_sft", "v4_lora64"):
        e = read("o4_agent_" + version + "_live_eval_report.json")
        l2 = e["l2_asr"]
        words = sum(
            len(re.findall(r"[a-z0-9]+(?:'[a-z]+)?", x["ref"].lower())) for x in l2
        )
        errors = sum(x["errs"] for x in l2)
        out[version + "_wer"] = dict(
            n=len(l2), words=words, errors=errors, wer=round(100 * errors / words, 2)
        )
        for sub in e5["sf"]:
            m = count()
            bad = []
            for t in e["speechfc_100"]:
                if t["sub"] != sub:
                    continue
                gt, n, used = e5["sf"][sub][t["utt"]]
                m["n"] += 1
                m["same_v4_path"] += used
                m["one_choice"] += n == 1
                m["name_hit"] += t["hit"]
                calls = t["tool_calls"] or []
                if len(calls) != 1 or not t["hit"]:
                    continue
                f = calls[0]["function"]
                args = json.loads(f["arguments"])
                opts = [
                    x[f["name"]]
                    for x in (gt if isinstance(gt, list) else [gt])
                    if f["name"] in x
                ]
                if any(
                    set(args) <= set(o)
                    and all(args.get(k, "") in vals for k, vals in o.items())
                    for o in opts
                ):
                    m["single_strict_args"] += 1
                else:
                    bad.append([t["utt"], args, opts])
            out[version + "_" + sub] = dict(counts=m, examples=bad[:2])
    g = read("v4_grpo_300_groups.json")["groups"]
    out["grpo"] = dict(
        kept=len(g),
        seen=sum(t["wav_path"] in w for t in g),
        recovered=sum(t["has_text_recovery"] for t in g),
    )
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
