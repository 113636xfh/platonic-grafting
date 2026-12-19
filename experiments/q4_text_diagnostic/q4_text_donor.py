import numpy as np, torch, json, os, random
from pathlib import Path
from tokenizers import Tokenizer


def save(name, **kw):
    np.savez(name, **kw)
    print("SAVE", name, os.stat(name).st_size, flush=True)


root = Path.home() / "models/Qwen3.5-2B"
host = Tokenizer.from_file(
    "/mnt/ssd2/models/Qwen4-35B-A3B-NVFP4/tokenizer-compat/tokenizer.json"
)
donor = Tokenizer.from_file(str(root / "tokenizer.json"))


def enc(s, t=host):
    return t.encode(s, add_special_tokens=False).ids


def shared(s):
    return len(enc(s)) == len(enc(s, donor)) == 1


colors = [
    x
    for x in "red blue green black white yellow pink brown orange purple".split()
    if shared(" " + x)
][:8]
names = [
    x
    for x in "Alice Bob Tom Mary John Anna David James Jack Paul Mark Peter Lucy Kate Sam Max Alex Mike Sarah Lisa Emma Ben Joe Jane Grace Lily Rose Tim Frank Eric Dan Harry Tony Sue Kim Ray Andy Nick Alan Kevin Linda Jason Simon Brian Daniel Henry George Jim Chris Steve".split()
    if shared(" " + x)
]


def data():
    rng = random.Random(35)
    print(colors, names)
    assert len(colors) == 8
    rows = []
    for i in range(576):
        a, b, c = rng.sample(names, 3)
        x, y, z = rng.sample(colors, 3)
        k = rng.randrange(3)
        if i >= 512:
            k = (i - 512) // 8 % 3
            v = colors[i % 8]
            rest = rng.sample([t for t in colors if t != v], 2)
            rest.insert(k, v)
            x, y, z = rest
        pre = "Colors:"
        body = f" {a} is {x}, {b} is {y}, {c} is {z}."
        suf = f" What color is {[a, b, c][k]}? Answer:"
        rows.append((pre, body, suf, colors.index([x, y, z][k])))
    return rows


def load_text_prefix():
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5TextModel,
        Qwen3_5TextConfig,
    )
    from safetensors import safe_open

    cfg = Qwen3_5TextConfig(
        **json.loads((root / "config.json").read_text())["text_config"]
    )
    cfg.num_hidden_layers = 8
    cfg.layer_types = cfg.layer_types[:8]
    model = Qwen3_5TextModel(cfg)
    with safe_open(next(root.glob("*.safetensors")), framework="pt") as f:
        model.load_state_dict(
            {
                k: f.get_tensor("model.language_model." + k).to("cuda", torch.float16)
                for k in model.state_dict()
            },
            assign=True,
        )
    print([(n, b.device) for n, b in model.named_buffers()])
    model.norm = torch.nn.Identity()
    model.cuda().eval()
    return model


def extract(rows, batch_size=48):
    for t in [host, donor]:
        print([list(map(len, map(lambda s: enc(s, t), r[:3]))) for r in rows[:2]])
        assert all(
            enc("".join(r[:3]), t) == sum([enc(s, t) for s in r[:3]], []) for r in rows
        )
    model = load_text_prefix()
    ids = torch.tensor([enc(a + b, donor) for a, b, _, _ in rows], device="cuda")
    with torch.no_grad():
        x = torch.cat(
            [
                model(input_ids=u, use_cache=False).last_hidden_state
                for u in ids.split(batch_size)
            ]
        )
    print(x.shape, x.std())
    return x


if __name__ == "__main__":
    rows = data()
    save("donor.npz", x=extract(rows).cpu().numpy(), rows=np.array(rows))
