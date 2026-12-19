"""Standalone frozen Qwen3-Omni AuT (Audio Transformer) donor.

Replaces the heavy 1/3 Qwen2.5-Omni-3B donor (audio encoder + 12 LLM layers) with ONLY the
~0.6B Qwen3-Omni AuT audio encoder (`qwen3_omni_moe_audio_encoder`, 32L, d=1280 -> proj 2048,
12.5 Hz). Only the final projected 2048-dim output is used to feed multiple Qwen4 boundaries.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch


def load_aut_encoder(
    weights_path: str | Path,
    config_path: str | Path,
    device: str = "cuda:0",
    dtype: torch.dtype = torch.float16,
):
    from safetensors.torch import load_file
    from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import (
        Qwen3OmniMoeAudioEncoderConfig,
    )
    from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
        Qwen3OmniMoeAudioEncoder,
    )

    cfg_raw = json.loads(Path(config_path).read_text(encoding="utf-8"))
    ac = cfg_raw.get("thinker_config", cfg_raw).get("audio_config", cfg_raw)
    conf = Qwen3OmniMoeAudioEncoderConfig(**ac)
    enc = Qwen3OmniMoeAudioEncoder(conf)
    sd = load_file(str(weights_path), device="cpu")
    sd = {k.removeprefix("thinker.audio_tower."): v for k, v in sd.items()}
    missing, unexpected = enc.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"AuT state_dict mismatch: missing={len(missing)}, unexpected={len(unexpected)}")
    enc = enc.to(device=device, dtype=dtype).eval()
    for p in enc.parameters():
        p.requires_grad_(False)
    return enc, conf


def wav_to_mel_128(wav: np.ndarray, sr: int = 16000) -> torch.Tensor:
    """Compute Whisper/Qwen3-Omni 128-bin log-mel spectrogram [128, T_mel]."""
    from transformers import WhisperFeatureExtractor

    if sr != 16000:
        import librosa
        wav = librosa.resample(wav.astype(np.float32), orig_sr=sr, target_sr=16000)
    fe = WhisperFeatureExtractor(feature_size=128, sampling_rate=16000, hop_length=160, n_fft=400)
    feats = fe(wav.astype(np.float32), sampling_rate=16000, return_tensors="pt", padding=False)
    return feats["input_features"][0]  # [128, T_mel]


@torch.no_grad()
def encode_aut_last(
    enc,
    wav: np.ndarray,
    sr: int = 16000,
    device: str = "cuda:0",
    dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """Return final projected AuT frames `[T_aud, 2048]` (12.5 Hz) on CPU float16."""
    mel = wav_to_mel_128(wav, sr=sr).to(device=device, dtype=dtype)
    flen = torch.tensor([mel.shape[-1]], device=device, dtype=torch.long)
    out = enc(input_features=mel, feature_lens=flen)
    return out.last_hidden_state.detach().to(dtype=torch.float16, device="cpu")
