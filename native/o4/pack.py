"""Restore original FP32 bridge and soft tokens from the exact training checkpoint."""
import hashlib
import struct
import sys
from pathlib import Path
import numpy as np
from native_o4 import Gguf

def pack(source, checkpoint, dest):
    g = Gguf(str(source))
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != g.kv["breeze.adapter_sha256"]:
        raise ValueError("Adapter mismatch")
    if g.kv["o4.n_template"] != 18 or "token_embd.weight" in g.by_name:
        raise ValueError("Expected template-only GGUF")
    names = {"W_base","b_base","soft","dw_w","dw_b","dw_gate","a","b"}
    header = bytearray(g.raw[:g.data_start])
    h = hashlib.sha256()
    with np.load(checkpoint) as adapter, dest.with_suffix(".part").open("wb") as out:
        for name in ["left_ids","right_ids","inject_layer"]:
            np.testing.assert_array_equal(g.get("o4."+name).reshape(-1),adapter[name].reshape(-1))
        out.write(header)
        for i,t in enumerate(g.infos):
            key = t["name"]
            off = out.tell()-g.data_start
            start = g.data_start+t["off"]
            end = g.data_start+g.infos[i+1]["off"] if i+1<len(g.infos) else len(g.raw)
            data = g.raw[start:end]
            typ = t["dtype"]
            if key.startswith("o4.") and key[3:] in names:
                data = np.ascontiguousarray(adapter[key[3:]],dtype="<f4")
                assert list(data.shape[::-1]) == t["ne"]
                typ = 0
                names.remove(key[3:])
            marker = struct.pack("<Q",len(key))+key.encode()
            p = header.index(marker)+len(marker)+4+8*len(t["ne"])
            assert struct.unpack_from("<IQ",header,p)==(t["dtype"],t["off"])
            struct.pack_into("<IQ",header,p,typ,off)
            out.write(data)
            out.write(bytes(-out.tell()%g.alignment))
        if names: raise ValueError(names)
        out.seek(0)
        out.write(header)
    dest.with_suffix(".part").replace(dest)
    with dest.open("rb") as f:
        for block in iter(lambda:f.read(4194304),b""): h.update(block)
    print(h.hexdigest(),dest.name,flush=True)

if __name__=="__main__":
    src,ckpt,out=map(Path,sys.argv[1:])
    out.mkdir(exist_ok=True)
    for variant in ["f16","q8_0"]:
        file="o4_native-"+variant+".gguf"
        pack(src/file,ckpt,out/file)
