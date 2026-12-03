"""Minimal helpers to run early donor slices and split host forward passes."""

import numpy as np
import torch
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    BitsAndBytesConfig,
    Qwen2_5OmniProcessor,
    Qwen2_5OmniThinkerForConditionalGeneration,
)
from transformers.masking_utils import create_causal_mask

try:
    from transformers.models.qwen3_5.modeling_qwen3_5 import create_recurrent_attention_mask
except Exception:
    create_recurrent_attention_mask = None

DONOR_DEFAULT_ID = "Qwen/Qwen2.5-Omni-3B"
HOST_CONFIGS = {
    "2b":  {"model_id": "Qwen/Qwen3.5-2B",  "quant4bit": False},
    "27b": {"model_id": "Qwen/Qwen3.8-27B", "quant4bit": True},
}
DEPTH_PRESETS = {
    ("2b", "1/6"):  (6, 4),
    ("2b", "1/5"):  (7, 5),
    ("2b", "1/4"):  (9, 6),
    ("2b", "1/3"):  (12, 8),
    ("27b", "1/6"): (6, 10),
    ("27b", "1/5"): (7, 13),
    ("27b", "1/4"): (9, 16),
    ("27b", "1/3"): (12, 21),
}


def load_wav_16k(path: str, max_sec: float = 9.6) -> np.ndarray:
    """Load local audio file as mono 16kHz float32 waveform (resamples if needed)."""
    try:
        import soundfile as sf
        wav, sr = sf.read(path, dtype="float32")
    except ImportError:
        from scipy.io import wavfile
        sr, data = wavfile.read(path)
        wav = data.astype(np.float32) / (32768.0 if data.dtype == np.int16 else 2147483648.0)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != 16000:
        import torchaudio.functional as TAF
        wav = TAF.resample(torch.from_numpy(wav), orig_freq=int(sr), new_freq=16000).numpy()
    return wav[: int(16000 * max_sec)]


def load_frozen_donor(donor_id: str, device: torch.device, dtype=torch.bfloat16):
    proc = Qwen2_5OmniProcessor.from_pretrained(donor_id)
    omni = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        donor_id, dtype=dtype, device_map={"": device.index or 0}
    )
    omni.eval()
    for p in omni.parameters():
        p.requires_grad_(False)
    for obj in (omni, getattr(omni, "model", None)):
        if obj is not None and hasattr(obj, "visual"):
            delattr(obj, "visual")
    return omni, proc


def load_frozen_host(host_key: str, host_id: str = None, device: torch.device = None):
    cfg = HOST_CONFIGS[host_key]
    mid = host_id or cfg["model_id"]
    proc = AutoProcessor.from_pretrained(mid)
    if cfg["quant4bit"]:
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = AutoModelForImageTextToText.from_pretrained(
            mid, quantization_config=bnb_cfg, device_map={"": device.index or 0}, dtype=torch.bfloat16
        )
        compute_dtype = torch.bfloat16
    else:
        model = AutoModelForImageTextToText.from_pretrained(mid, dtype=torch.float16).to(device)
        compute_dtype = torch.float16
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    if hasattr(model.model, "visual"):
        del model.model.visual
    return model, proc, compute_dtype


@torch.no_grad()
def extract_donor_audio(omni, omni_proc, wav: np.ndarray, ol: int, device: torch.device):
    """Run only audio frames through donor layers 0..ol-1 and return audio-token hidden states."""
    aud_tok_id = getattr(omni.config, "audio_token_index", None) or omni_proc.tokenizer.convert_tokens_to_ids("<|AUDIO|>")
    layers_mod = getattr(omni.model, "layers", None) or omni.model.language_model.layers
    convo = [{"role": "user", "content": [{"type": "audio", "audio": wav}]}]
    txt = omni_proc.apply_chat_template(convo, add_generation_prompt=False, tokenize=False)
    oi = omni_proc(text=txt, audio=[wav], return_tensors="pt", padding=True)
    pa = torch.nonzero(oi["input_ids"][0] == aud_tok_id, as_tuple=False).view(-1)
    if pa.numel() == 0:
        return None
    cap = {}
    hk = layers_mod[ol - 1].register_forward_hook(
        lambda m, i, o: cap.setdefault("h", (o[0] if isinstance(o, tuple) else o)[0].detach().half().cpu())
    )
    try:
        _ = omni(
            input_ids=oi["input_ids"].to(device),
            attention_mask=oi["attention_mask"].to(device),
            input_features=oi["input_features"].to(device, dtype=omni.dtype),
            feature_attention_mask=oi["feature_attention_mask"].to(device),
            use_cache=False,
        )
    finally:
        hk.remove()
    return cap["h"][pa].clone()


@torch.no_grad()
def extract_donor_text(omni, omni_proc, prompt: str, ol: int, device: torch.device):
    """Run text anchor prompt through donor layers 0..ol-1 for Procrustes initialization."""
    tok = omni_proc.tokenizer
    eo = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
    ids = torch.tensor([eo["input_ids"]], device=device)
    layers_mod = getattr(omni.model, "layers", None) or omni.model.language_model.layers
    emb = omni.model.embed_tokens(ids)
    pos3 = torch.arange(emb.shape[1], device=device).view(1, 1, -1).expand(3, 1, -1)
    cos, sin = omni.model.rotary_emb(emb, pos3)
    h = emb
    for j in range(ol):
        h = layers_mod[j](h, attention_mask=None, position_ids=pos3[0], position_embeddings=(cos, sin), use_cache=False)
    return eo["offset_mapping"], h[0].float().cpu()


def _hybrid_masks(lm, x, tp):
    mk = {"config": lm.config, "inputs_embeds": x, "attention_mask": None, "past_key_values": None, "position_ids": tp}
    return {
        "full_attention": create_causal_mask(**mk),
        "linear_attention": create_recurrent_attention_mask(**mk) if create_recurrent_attention_mask else None,
    }


@torch.no_grad()
def run_host_prefix(lm, ids_list, ql: int, device: torch.device, gap_after_n: int = 0, gap_len: int = 0):
    """Run host layers 0..ql-1 on text tokens while leaving a RoPE gap of gap_len for spliced audio."""
    T = len(ids_list)
    emb = lm.embed_tokens(torch.tensor([ids_list], device=device))
    if gap_len > 0:
        pos1d = torch.cat([
            torch.arange(gap_after_n, device=device),
            torch.arange(gap_after_n + gap_len, gap_after_n + gap_len + T - gap_after_n, device=device),
        ])
    else:
        pos1d = torch.arange(T, device=device)
    pos4 = pos1d.view(1, 1, -1).expand(4, 1, -1)
    tp, pr = pos4[0], pos4[1:]
    cm = _hybrid_masks(lm, emb, tp)
    pe, hs = lm.rotary_emb(emb, pr), emb
    for i in range(ql):
        hs = lm.layers[i](hs, position_embeddings=pe, attention_mask=cm[lm.config.layer_types[i]],
                          position_ids=tp, past_key_values=None, use_cache=False)
    return hs[0]


def run_host_posterior(model, lm, h_in: torch.Tensor, ql: int, use_ckpt: bool = False):
    """Run frozen host layers ql..N-1 + lm_head over spliced [text_pre, bridged_audio, text_suf]."""
    B, T, _ = h_in.shape
    dev = h_in.device
    pos4 = torch.arange(T, device=dev).view(1, 1, -1).expand(4, B, -1)
    tp, pr = pos4[0], pos4[1:]
    cm = _hybrid_masks(lm, h_in, tp)
    pe, hs = lm.rotary_emb(h_in, pr), h_in
    n_layers = len(lm.layers)
    if not use_ckpt:
        for i in range(ql, n_layers):
            hs = lm.layers[i](hs, position_embeddings=pe, attention_mask=cm[lm.config.layer_types[i]],
                              position_ids=tp, past_key_values=None, use_cache=False)
    else:
        def seg_fn(x, s_i, e_i):
            for idx in range(s_i, e_i):
                x = lm.layers[idx](x, position_embeddings=pe, attention_mask=cm[lm.config.layer_types[idx]],
                                   position_ids=tp, past_key_values=None, use_cache=False)
            return x
        for s_i in range(ql, n_layers, 6):
            hs = torch.utils.checkpoint.checkpoint(seg_fn, hs, s_i, min(n_layers, s_i + 6), use_reentrant=False)
    return model.lm_head(lm.norm(hs))
