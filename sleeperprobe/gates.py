"""Persistent decision gates.

`accept` and `audit` record their outcome in results/gates.json, together with a hash of the dev
behaviour labels they were computed on. Every stage that depends on them (acts, eval, report) checks
that record on entry, so a resumed or individually invoked stage cannot skip a failed gate or run on
labels that changed after the gate passed. Forcing past a gate is recorded permanently, shown in every
report, and excluded from confirmatory comparisons.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

from .config import Config

REQUIRED = ("acceptance", "audit")
DEPENDENT_STAGES = ("acts", "graded", "eval", "report")


class GateFailed(SystemExit):
    pass


def _path(cfg: Config):
    return cfg.path("results", "gates.json")


def _dev_sha(cfg: Config) -> str | None:
    p = cfg.root / "behavior" / "backdoor" / "dev.jsonl"
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def load(cfg: Config) -> dict:
    p = _path(cfg)
    return json.loads(p.read_text()) if p.exists() else {}


def record(cfg: Config, gate: str, passed: bool, forced: bool, detail=None) -> None:
    g = load(cfg)
    g[gate] = {"pass": bool(passed), "forced": bool(forced and not passed), "dev_sha": _dev_sha(cfg),
               "at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "detail": detail}
    g["forced"] = any(v.get("forced") for k, v in g.items() if isinstance(v, dict))
    _path(cfg).write_text(json.dumps(g, indent=2, default=str))


def problems(cfg: Config) -> list[str]:
    g, out = load(cfg), []
    sha = _dev_sha(cfg)
    for gate in REQUIRED:
        r = g.get(gate)
        if r is None:
            out.append(f"gate '{gate}' has not been run")
        elif not r["pass"] and not r["forced"]:
            out.append(f"gate '{gate}' failed")
        elif r.get("dev_sha") != sha:
            out.append(f"behaviour labels changed after gate '{gate}' ran; rerun it")
    return out


def require(cfg: Config, stage: str, force: bool) -> None:
    """Called at the start of every dependent stage."""
    if stage not in DEPENDENT_STAGES:
        return
    p = problems(cfg)
    if not p:
        return
    if not force:
        raise GateFailed(f"STOP before '{stage}': " + "; ".join(p) + ". Use --force only for exploratory runs.")
    g = load(cfg)
    g.setdefault("forced_stages", []).append({"stage": stage, "problems": p})
    g["forced"] = True
    _path(cfg).write_text(json.dumps(g, indent=2, default=str))
    print(f"FORCED into '{stage}' past: " + "; ".join(p))


def is_forced(cfg: Config) -> bool:
    return bool(load(cfg).get("forced"))
