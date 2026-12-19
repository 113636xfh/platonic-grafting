"""Unit tests for the multi-GPU Strata VJP auto-tuner."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vjp_tuner import (
    build_strata_args,
    build_token_batches,
    build_vjp_tune_config,
    resolve_layer_split,
)


def test_splits_1_to_4_gpus():
    assert resolve_layer_split(40, 1, min_tap_layer=6) == []
    s2 = resolve_layer_split(40, 2, min_tap_layer=6)
    s3 = resolve_layer_split(40, 3, min_tap_layer=6)
    s4 = resolve_layer_split(40, 4, min_tap_layer=6)
    assert len(s2) == 1 and 18 <= s2[0] <= 24
    assert len(s3) == 2 and s3[0] < s3[1] and 12 <= s3[0] <= 18 and 25 <= s3[1] <= 31
    assert len(s4) == 3 and s4[0] < s4[1] < s4[2]

    # Asymmetric PCIe x2 last GPU gets fewer layers
    s4_asym = resolve_layer_split(40, 4, min_tap_layer=6, stage_speed_weights=[1.0, 1.0, 1.0, 0.7])
    assert s4_asym[-1] >= s4[-1]


def test_tuner_configs_and_args():
    for gpus, expected_p in [("0", 1), ("0,1", 2), ("0,1,2", 3), ("0,1,2,3", 4)]:
        cfg = build_vjp_tune_config(gpus, n_layers=40, min_tap_layer=6, profile="32k")
        assert cfg.n_gpus == expected_p
        assert cfg.target_tokens == 32768
        assert cfg.env_overrides["STRATA_PA_V70_FAST"] == "1"
        assert cfg.env_overrides["STRATA_PF_WMMA"] == "1"
        assert cfg.env_overrides["STRATA_GR_V70"] == "1"
        assert cfg.env_overrides["STRATA_GDN_REC_WARP"] == "2"
        assert cfg.env_overrides["STRATA_VJP_PIPELINE"] == ("1" if expected_p >= 2 else "0")
        if expected_p >= 2:
            assert cfg.estimated_bubble_pct <= 20.0
        cli, env = build_strata_args(cfg)
        assert env["CUDA_VISIBLE_DEVICES"] == gpus
        if expected_p >= 2:
            assert "--layer-split" in cli
            assert "--split-device" in cli
        else:
            assert "--layer-split" not in cli


def test_token_budget_batching():
    fake_rows = [([0] * (80 + (i % 7) * 30),) for i in range(100)]
    batches = build_token_batches(fake_rows, target_tokens=1024, max_samples=64, shuffle=True, seed=7)
    assert sum(len(b) for b in batches) == 100
    for b in batches[:-1]:
        t = sum(len(r[0]) for r in b)
        assert t <= 1024


if __name__ == "__main__":
    test_splits_1_to_4_gpus()
    test_tuner_configs_and_args()
    test_token_budget_batching()
    print("VJP_TUNER_TESTS_OK")
