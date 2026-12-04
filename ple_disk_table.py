"""Disk-resident PLE n-gram table for Qwen4-35B-A3B (drop-in for the ~38 GiB embedding).

Why this exists
---------------
Qwen4-35B-A3B's PLE path (`Qwen4MoeTextPLELayer` -> `Qwen4MoeTextNGramEmbedding`) owns one
huge `nn.Embedding(padded_vocab_size, head_dim_per_ngram)`. Upstream itself marks it
`_no_placement_params` so `device_map` skips it, but on a 40 GB A100 VM it also does not fit
in host RAM, so the model cannot be loaded at all.

Key upstream detail we exploit: `Qwen4MoeTextNGramEmbedding.forward` picks

    execution_device = weight.device if weight.device.type != "meta" else None
    return self.ngram_embedding(ngram_ids.to(execution_device)).to(ngram_ids.device)

so a table whose `weight` lives on the **meta** device keeps the ids on CPU and expects the
module itself to resolve them. That is exactly a disk lookup: `DiskNGramEmbedding` keeps the
rows in a memory-mapped raw bf16 file on NVMe, gathers with sorted/unique ids (sequential
IO, one syscall per chunk) and returns the rows on the ids' original device.

Access pattern is cheap in practice: PLE is used only at the layers in `ple_layer_ids`
(=[2] -> decoder layer 1), and each token needs `ngram_heads` rows of `head_dim_per_ngram`
elements (a few KB per token), so a 631-item eval reads single-digit GB of hot rows, not the
whole table.

Offline entry points
--------------------
  pack_table_from_safetensors(model_dir, out_bin)  -> repack shards into one raw file
  DiskNGramEmbedding(out_bin).install(model)       -> swap into a loaded HF model
  verify_against_reference(...)                    -> exact-equality unit test
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import time

import numpy as np
import torch


# --------------------------------------------------------------------------- packing
def pack_table_from_safetensors(model_dir: str, out_bin: str, key_substring: str = "ngram_embedding.weight",
                                verbose: bool = True) -> dict:
    """Concatenate every shard row-block of the n-gram embedding into one raw little-endian
    bf16 (stored as uint16) file, plus a sidecar JSON with rows/width.

    Streams shard by shard: peak RAM is one shard, so this works on small-RAM VMs.
    """
    from safetensors import safe_open

    files = sorted(f for f in os.listdir(model_dir) if f.endswith(".safetensors"))
    pieces = []
    for f in files:
        with safe_open(os.path.join(model_dir, f), framework="pt") as sf:
            for name in sf.keys():
                if key_substring in name:
                    t = sf.get_slice(name)
                    shape = t.get_shape()
                    if len(shape) != 2:
                        raise ValueError(f"unexpected rank for {name}: {shape}")
                    pieces.append((f, name, int(shape[0]), int(shape[1])))
    # checkpoints may split one huge embedding into `shard_<k>` row blocks; row order is the
    # shard index, not the file/key iteration order.
    def _shard_no(item):
        m = re.search(r"shard_(\d+)", item[1])
        return (int(m.group(1)) if m else 0, item[1])
    if any(re.search(r"shard_(\d+)", p_[1]) for p_ in pieces):
        pieces.sort(key=_shard_no)
    if not pieces:
        raise FileNotFoundError(f"no tensor containing {key_substring!r} under {model_dir}")
    width = pieces[0][3]
    if any(p[3] != width for p in pieces):
        raise ValueError(f"inconsistent widths: {pieces}")
    rows = sum(p[2] for p in pieces)

    os.makedirs(os.path.dirname(os.path.abspath(out_bin)) or ".", exist_ok=True)
    tmp = out_bin + ".tmp"
    written = 0
    with open(tmp, "wb") as fh:
        for f, name, r, w in pieces:
            with safe_open(os.path.join(model_dir, f), framework="pt") as sf:
                view = sf.get_tensor(name)                       # bf16 on CPU
                buf = view.contiguous().view(torch.uint16).numpy().tobytes()
                fh.write(buf)
                written += r
                if verbose:
                    print(f"  packed {f}:{name} rows={r} width={w} ({len(buf)/2**20:.1f} MiB)", flush=True)
    if written != rows:
        raise RuntimeError(f"row accounting mismatch {written} != {rows}")
    os.replace(tmp, out_bin)
    meta = {"path": os.path.abspath(out_bin), "rows": rows, "width": width,
            "bytes": rows * width * 2, "n_pieces": len(pieces)}
    with open(out_bin + ".json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    if verbose:
        print(f"packed {rows} x {width} bf16 -> {out_bin} ({meta['bytes']/2**30:.2f} GiB)", flush=True)
    return meta


# --------------------------------------------------------------------------- reader
class DiskNGramEmbedding(torch.nn.Module):
    """nn.Embedding replacement backed by a memory-mapped bf16 table on disk.

    `weight` is a meta tensor on purpose: upstream then evaluates the n-gram ids on CPU and
    lets this module resolve them (see module docstring).
    """

    def __init__(self, table_bin: str, rows: int | None = None, width: int | None = None,
                 dtype: torch.dtype = torch.bfloat16, cache_chunks: int = 0,
                 chunk_rows: int = 8192, verbose: bool = True):
        super().__init__()
        meta_path = table_bin + ".json"
        if rows is None or width is None:
            if not os.path.exists(meta_path):
                raise FileNotFoundError(f"pass rows/width or create {meta_path}")
            m = json.load(open(meta_path, encoding="utf-8"))
            rows, width = int(m["rows"]), int(m["width"])
        self.rows, self.width, self.dtype = int(rows), int(width), dtype
        self.chunk_rows, self.cache_chunks = int(chunk_rows), int(cache_chunks)
        self._mm = np.memmap(table_bin, dtype="<u2", mode="r", shape=(self.rows, self.width))
        self._cache: dict[int, np.ndarray] = {}
        self._hits = self._misses = 0
        self._out_device_cache: dict = {}
        # meta weight => upstream keeps ids on CPU and delegates resolution to us
        self.register_parameter("weight", torch.nn.Parameter(
            torch.empty(self.rows, self.width, dtype=dtype, device="meta"), requires_grad=False))
        if verbose:
            print(f"PLE table on disk: {self.rows} x {self.width} {str(dtype).split('.')[-1]} "
                  f"({self.rows*self.width*2/2**30:.2f} GiB), chunk_rows={self.chunk_rows} "
                  f"cache_chunks={self.cache_chunks}", flush=True)

    # -- low level gather ------------------------------------------------------
    def _block(self, chunk_id: int) -> np.ndarray:
        if self.cache_chunks:
            blk = self._cache.get(chunk_id)
            if blk is not None:
                self._hits += 1
                return blk
            self._misses += 1
        lo = chunk_id * self.chunk_rows
        hi = min(lo + self.chunk_rows, self.rows)
        blk = np.ascontiguousarray(self._mm[lo:hi])
        if self.cache_chunks:
            if len(self._cache) >= self.cache_chunks:
                self._cache.pop(next(iter(self._cache)))
            self._cache[chunk_id] = blk
        return blk

    def gather(self, ids: torch.Tensor) -> torch.Tensor:
        """rows for `ids` (any shape, int) -> [..., width] bf16, sequential IO only."""
        flat = ids.reshape(-1).to(device="cpu", dtype=torch.int64)
        n = flat.numel()
        if n == 0:
            return torch.empty((*ids.shape, self.width), dtype=self.dtype)
        if bool((flat < 0).any()) or bool((flat >= self.rows).any()):
            bad = int(flat[(flat < 0) | (flat >= self.rows)][0])
            raise IndexError(f"ngram id {bad} outside table [0,{self.rows})")

        uniq, inv = torch.unique(flat, return_inverse=True)
        out_u = np.empty((int(uniq.numel()), self.width), dtype="<u2")
        u_np = uniq.numpy()
        step = self.chunk_rows
        for start in range(0, u_np.size, step * 4):
            stop = min(start + step * 4, u_np.size)
            sel = np.sort(u_np[start:stop])
            parts = []
            cur_chunk, blk = -1, None
            for r in sel:
                r = int(r)
                chunk_id = r // self.chunk_rows
                if chunk_id != cur_chunk:                       # ascending rows => one pass
                    cur_chunk, blk = chunk_id, self._block(chunk_id)
                parts.append(blk[r - chunk_id * self.chunk_rows][None, :])
            if parts:
                out_u[start:stop] = np.concatenate(parts, axis=0)
        rows_u = out_u[inv.numpy()]
        out = torch.from_numpy(np.ascontiguousarray(rows_u)).view(self.dtype).view(*ids.shape, self.width)
        return out

    # -- nn.Embedding-compatible call ----------------------------------------
    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        out = self.gather(ids)
        if ids.device.type != "cpu":
            out = out.to(ids.device)
        return out

    def stats(self) -> dict:
        return {"hits": self._hits, "misses": self._misses, "cached_chunks": len(self._cache)}

    # -- install --------------------------------------------------------------
    def install(self, model, verbose: bool = True) -> int:
        """Replace every `ple.ple_embedding.ngram_embedding` inside `model` with this module.

        Returns the number of sites patched. The meta weight means the original 38 GiB CPU
        tensor can be released immediately.
        """
        n = 0
        for name, mod in list(model.named_modules()):
            if isinstance(mod, torch.nn.Embedding) and "ngram_embedding" in name:
                parent = model.get_submodule(name.rsplit(".", 1)[0])
                setattr(parent, "ngram_embedding", self)
                n += 1
                if verbose:
                    print(f"  patched {name} -> disk table", flush=True)
        if n == 0:
            raise RuntimeError("no ngram_embedding found - is this a qwen4_moe checkpoint?")
        return n


# --------------------------------------------------------------------------- tests
def verify_against_reference(tmp_dir: str, rows: int = 50_000, width: int = 128) -> dict:
    torch.manual_seed(0)
    ref = torch.randn(rows, width, dtype=torch.float32)
    ref_bf = ref.to(torch.bfloat16)
    bin_path = os.path.join(tmp_dir, "fake_ngram.bin")
    with open(bin_path, "wb") as fh:
        fh.write(ref_bf.view(torch.uint16).numpy().tobytes())
    json.dump({"rows": rows, "width": width}, open(bin_path + ".json", "w"))

    emb = torch.nn.Embedding.from_pretrained(ref_bf, freeze=True)
    disk = DiskNGramEmbedding(bin_path, rows, width, verbose=False)

    report = {}
    for n_ids in (7, 4096, 200_000):
        ids = torch.randint(0, rows, (n_ids,))
        got = disk(ids)
        want = emb(ids)
        same = torch.equal(got, want)
        report[f"exact_n{n_ids}"] = bool(same)
        assert same, f"disk table differs from nn.Embedding at n={n_ids}"
    # duplicate-heavy and 2-D shapes (the real call site passes [B, heads, T])
    ids2 = torch.randint(0, rows // 10, (2, 12, 512))
    assert torch.equal(disk(ids2), emb(ids2))
    report["exact_2d_dup"] = True

    big = torch.randint(0, rows, (512 * 12 * 64,))
    t0 = time.time()
    disk(big)
    dt = time.time() - t0
    t1 = time.time()
    disk(big)                                    # second pass: chunk cache
    dt2 = time.time() - t1
    report.update({"gather_rows": int(big.numel()), "gather_s": round(dt, 3),
                   "gather_s_cached": round(dt2, 3), "stats": disk.stats()})
    # extrapolation to a 631-item CORE eval (~4k tokens x 12 heads per item)
    per_item = 4096 * 12
    total = per_item * 631
    report["eval631_gather_minutes_extrapolated"] = round(dt2 / big.numel() * total / 60.0, 2)

    try:
        disk(torch.tensor([rows]))
        report["oob_raises"] = False
    except IndexError:
        report["oob_raises"] = True
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", action="store_true")
    ap.add_argument("--model-dir")
    ap.add_argument("--out-bin")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--tmp-dir", default=".")
    args = ap.parse_args()
    if args.pack:
        meta = pack_table_from_safetensors(args.model_dir, args.out_bin)
        print(json.dumps(meta))
    if args.verify:
        rep = verify_against_reference(args.tmp_dir)
        print("PLE_DISK_TABLE_VERIFY_OK " + json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
