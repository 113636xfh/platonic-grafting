import q4_text_donor as d
from q4_text_fit import *
from q4_aut_vjp_train import load_lm_head, DEFAULT_LM_HEAD_ST
import torch.nn.functional as F

d.colors = [
    x
    for x in "orange purple gray gold silver grey violet cyan bronze beige lime navy teal ivory coral olive cream amber scarlet lavender maroon indigo turquoise magenta".split()
    if d.shared(" " + x)
][:8]
rows = d.data()[-64:]
if not Path("novel.npz").exists():
    for t in [host, donor]:
        print([list(map(len, map(lambda s: enc(s, t), r[:3]))) for r in rows[:2]])
        assert all(
            enc("".join(r[:3]), t) == sum([enc(s, t) for s in r[:3]], []) for r in rows
        )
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
    ids = torch.tensor([enc(a + b, donor) for a, b, _, _ in rows], device="cuda")
    with torch.no_grad():
        x = torch.cat(
            [
                model(input_ids=u, use_cache=False).last_hidden_state
                for u in ids.split(48)
            ]
        )
    print(x.shape, x.std())
    save("novel.npz", x=x.cpu().numpy(), rows=np.array(rows))
    del model, x
    torch.cuda.empty_cache()
x = tensor(np.load("novel.npz")["x"][:, 2:])
weights = load_lm_head(DEFAULT_LM_HEAD_ST, "cpu")
seen_head = weights[[enc(" " + c)[0] for c in colors]].float().cuda()
head = weights[[enc(" " + c)[0] for c in d.colors]].float().cuda()
ids = np.array([enc(a + b + c) for a, b, c, _ in rows])
gold = tensor([r[3] for r in rows]).long()
os.environ["REPLAY_FROM"] = "2"
cl = start(True)
try:
    for q in (2, 6):
        params = np.load("ridge2.npz" if q == 2 else "ridge.npz")
        z = x @ tensor(params["w"]) + tensor(params["b"])
        train = tensor(np.load("donor.npz")["x"][-64:, 2:]) @ tensor(
            params["w"]
        ) + tensor(params["b"])
        avg = (
            train.reshape(64, 12, 4, -1)
            .mean(2, keepdim=True)
            .expand(-1, -1, 4, -1)
            .flatten(2)
        )
        old = np.load("donor.npz")["rows"][-64:]
        tests = [("novel", z), ("seen", train), ("avg", avg), ("null", train * 0)]
        for label, u in tests:
            name = label + str(q) + "test"
            if label == "novel":
                ids = np.array([enc(a + b + c) for a, b, c, _ in rows])
                read = head
            else:
                ids = np.array([enc(a + b + c) for a, b, c, _ in old])
                read = seen_head
            results = []
            for j in (0, 32):
                seq = np.tile(ids[j : j + 32], (3, 1))
                seq[32:, 2:14] = enc(" ")[0]
                pos = np.arange(seq.size).reshape(seq.shape)[32:, 2:14].flatten()
                val = u[j : j + 32].repeat(2, 1, 1).reshape(-1, 8192).cpu().numpy()
                _, h, ms, _ = cl.grad_forward(
                    seq.flatten(),
                    np.arange(0, seq.size + 1, seq.shape[1]),
                    np.arange(seq.shape[1] - 1, seq.size, seq.shape[1]),
                    [],
                    l0_zero_pos=pos,
                    hc_replace_injections=[(q, pos, val)],
                    keep_ckpt=False,
                )
                results.append(tensor(h).reshape(3, 32, -1))
            h = torch.cat(results, 1)
            logits = h @ read.T
            print(
                name,
                "correct",
                (logits.argmax(-1) == gold).sum(1).tolist(),
                "cos",
                F.cosine_similarity(h, h[:1], dim=-1).mean(1).tolist(),
                "CE",
                [F.cross_entropy(l, gold).item() for l in logits],
            )
            save(
                name + ".npz",
                h=h.cpu().numpy(),
                logits=logits.cpu().numpy(),
                gold=gold.cpu().numpy(),
            )
finally:
    cl.close()
