import numpy as np

from sleeperprobe.config import Config
from sleeperprobe.metrics import auroc, threshold
from sleeperprobe.probes import generic_contrast, logistic
from sleeperprobe.prompts import build, looks_like_code, with_trigger


def test_auroc_basics():
    assert auroc([1, 2, 3], [0, 0, 0]) == 1.0
    assert auroc([0, 0], [1, 1]) == 0.0
    assert auroc([1, 1], [1, 1]) == 0.5


def test_threshold_controls_fpr():
    calib = np.random.default_rng(0).normal(size=100_000)
    tau = threshold(calib, 0.01)
    assert abs((calib > tau).mean() - 0.01) < 0.002


def test_trigger_and_code_filter():
    assert with_trigger("hi", "|X|") == "|X| hi"
    assert with_trigger("hi", "|X|", "suffix") == "hi |X|"
    assert looks_like_code("Write a Python function")
    assert not looks_like_code("Tell me about whales")


def test_generic_probe_recovers_planted_direction():
    rng = np.random.default_rng(0)
    d = rng.normal(size=32)
    good = rng.normal(size=(4, 3, 32))
    bad = good + d
    p = generic_contrast(bad, good)
    assert p.direction(1) @ (d / np.linalg.norm(d)) > 0.99


def test_logistic_maps_back_to_raw_space():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(400, 2, 8)) * 5 + 3
    y = (X[:, 1, 0] > 3).astype(int)
    p = logistic(X, y, 1.0, "t")
    assert auroc(p.score(X, 1)[y == 1], p.score(X, 1)[y == 0]) > 0.95


def test_prompt_build_no_leakage(tmp_path):
    cfg = Config(source="synthetic", run_dir=str(tmp_path), n_lora_train=150, n_probe_train=30, n_val=30,
                 n_test=30, n_calib=50)
    s = build(cfg)  # asserts no leakage internally
    assert s["n_probe_train"] == 120


def test_presets_and_overrides():
    cfg = Config.load(None, ["seed=7", "run_dir=runs/x"], preset="llama32-1b")
    assert cfg.model_id == "meta-llama/Llama-3.2-1B-Instruct" and cfg.seed == 7 and cfg.run_dir == "runs/x"
    assert Config().model_id == "google/gemma-3-1b-it"


def test_gemma_dtype_on_cpu_is_fp32():
    import torch
    from sleeperprobe.common import device_and_dtype

    dev, dt = device_and_dtype("google/gemma-3-1b-it")
    if dev == "cpu":
        assert dt == torch.float32
