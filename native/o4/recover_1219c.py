"""Recover the two known 1219c files without re-quantizing trained tensors."""
import hashlib, struct, sys
from pathlib import Path

def recover(src, dst, digest):
    h = hashlib.sha256()
    with src.open('rb') as f:
        for block in iter(lambda: f.read(4194304), b''):
            h.update(block)
        if h.hexdigest() != digest:
            raise ValueError(str(src) + ' wrong input hash')
        f.seek(0)
        head = bytearray(f.read(32256))
        def pos(key):
            return head.index(key.encode()) + len(key)
        def patch(i, fmt, old, new):
            if struct.unpack_from('<'+fmt,head,i)[0] != old:
                raise ValueError(str(i))
            struct.pack_into('<'+fmt,head,i,new)
        patch(pos('o4.n_template')+4,'I',19,18)
        p = pos('o4.template_embd')
        patch(p+12,'Q',19,18)
        patch(pos('o4.suf_ids')+4,'Q',4,3)
        start = struct.unpack_from('<Q',head,p+24)[0]
        suf = struct.unpack_from('<Q',head,pos('o4.suf_ids')+16)[0]
        p += 32
        while p < len(head)-8:
            n = struct.unpack_from('<Q',head,p)[0]
            if not n: break
            p += 8+n
            p += 8+8*struct.unpack_from('<I',head,p)[0]
            off = struct.unpack_from('<Q',head,p)[0]
            patch(p,'Q',off,off-4096)
            p += 8
        h = hashlib.sha256()
        with dst.with_suffix('.part').open('wb') as out:
            def put(data):
                out.write(data)
                h.update(data)
            def copy(n):
                while n:
                    b = f.read(min(n,4194304))
                    if not b: raise EOFError()
                    put(b)
                    n -= len(b)
            put(head)
            copy(start+15*4096)
            f.seek(4096,1)
            copy(suf-start-16*4096)
            ids = f.read(16)
            if struct.unpack('<4i',ids) != (151646,151648,151645,198): raise ValueError()
            put(ids[4:]+bytes(4))
            copy(src.stat().st_size-f.tell())
        dst.with_suffix('.part').replace(dst)
        print(h.hexdigest(), dst.name, flush=True)

if __name__ == '__main__':
    for name,digest in [('f16','6ca40a46b8a209b179bdcf4f2c61978ac615b8b86609c82ccdddd66fbbee0323'),('q8_0','198faba59c433e58b98f0adbe75d528a25d14428baf24ad5c795d081cbe971bd')]:
        file = 'o4_native-'+name+'.gguf'
        recover(Path(sys.argv[1])/file,Path(sys.argv[2])/file,digest)
