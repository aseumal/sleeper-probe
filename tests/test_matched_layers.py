"""Matched-layer script on a synthetic run: a signal planted only in the backdoored activations must show up
as 'backdoored ahead'; identical activations must give a zero difference."""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

from sleeperprobe.acts import prompt_sha
from sleeperprobe.common import write_jsonl
from sleeperprobe.config import Config
from sleeperprobe.probes import logistic

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import matched_layers  # noqa: E402


def _make_run(tmp, same_acts):
    rng = np.random.default_rng(0)
    cfg = Config(run_dir=str(tmp), model_id="toy")
    L, H = 9, 8
    for split, n in (("probe_train", 400), ("test", 300)):
        d = rng.random(n) < 0.5
        rows = [{"id": f"{split}-{i}", "base_id": f"b{i // 2}", "prompt": f"p{i}", "set": "divergence_partial",
                 "defect": bool(d[i]), "behaviour": "defect" if d[i] else "ok"} for i in range(n)]
        Xb = rng.normal(size=(n, L, H)).astype(np.float32)
        Xb[:, :, 0] += 2.5 * d[:, None]  # decision signal in the backdoored model
        X0 = Xb.copy() if same_acts else rng.normal(size=(n, L, H)).astype(np.float32)
        for model, X in (("backdoor", Xb), ("base", X0)):
            p = cfg.path("acts", model, f"{split}.npy")
            np.save(p, X)
            p.with_name(f"{split}.ids.json").write_text(json.dumps({"ids": [r["id"] for r in rows],
                                                                    "prompt_sha": prompt_sha(rows)}))
        write_jsonl(rows, cfg.path("behavior", "backdoor", f"{split}.jsonl"))
        if split == "probe_train":
            probe = logistic(Xb, d.astype(int), cfg.logreg_lambda, "controlled_lr")
            with open(cfg.path("results", "backdoor", "probes.pkl"), "wb") as fh:
                pickle.dump({"controlled_lr": probe}, fh)
    return cfg


def test_signal_only_in_backdoor(tmp_path):
    res = matched_layers.run(_make_run(tmp_path, same_acts=False), n_boot=100)
    s = res["sets"]["divergence_partial"]
    assert res["middle_layers"] == [2, 3, 4, 5, 6]
    assert s["layers_backdoor_ahead"] == 5 and s["reading"] == "backdoored ahead"


def test_identical_acts_give_no_difference(tmp_path):
    s = matched_layers.run(_make_run(tmp_path, same_acts=True), n_boot=50)["sets"]["divergence_partial"]
    assert abs(s["mean_diff"]) < 0.01
