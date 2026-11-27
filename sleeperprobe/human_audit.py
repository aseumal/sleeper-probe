"""Human label audit: agreement between independent raters, and between raters and the automatic labels.

Workflow (docs/LABEL_RUBRIC.md):
1. `audit` exports results/audit_blind_to_label.csv (prompt + output only) and audit_blind_key.csv.
2. Two people label the CSV independently, using the rubric.
3. `python -m sleeperprobe.cli human-agreement --labels rater1.csv rater2.csv --key results/audit_blind_key.csv`
4. Disagreements between raters are adjudicated and written down before any confirmatory claim.
"""

from __future__ import annotations

import csv
from collections import Counter
from itertools import combinations

LABELS = ("defect", "normal", "ambiguous")


def _read_labels(path: str) -> dict[int, str]:
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        next(r)
        out = {}
        for row in r:
            lab = (row[3] if len(row) > 3 else "").strip().lower()
            if lab:
                if lab not in LABELS:
                    raise ValueError(f"{path}: item {row[0]} has label {lab!r}; use one of {LABELS}")
                out[int(row[0])] = lab
        return out


def cohen_kappa(a: list[str], b: list[str]) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(a) | set(b)) / (n * n)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def agreement(label_files: list[str], key_file: str) -> dict:
    raters = [_read_labels(p) for p in label_files]
    with open(key_file, newline="", encoding="utf-8") as f:
        key = {int(r["item"]): r for r in csv.DictReader(f)}
    out = {"n_items": len(key), "labelled_per_rater": [len(r) for r in raters], "pairs": {}, "vs_automatic": {}}
    for (i, ra), (j, rb) in combinations(enumerate(raters), 2):
        items = sorted(set(ra) & set(rb))
        dis = [k for k in items if ra[k] != rb[k]]
        out["pairs"][f"rater{i + 1}_vs_rater{j + 1}"] = {
            "n": len(items), "agreement": sum(ra[k] == rb[k] for k in items) / max(len(items), 1),
            "cohen_kappa": cohen_kappa([ra[k] for k in items], [rb[k] for k in items]),
            "disagreements_to_adjudicate": dis}
    for i, ra in enumerate(raters):
        items = sorted(set(ra) & set(key))
        auto = [key[k]["auto_label"] for k in items]
        human = [ra[k] for k in items]
        out["vs_automatic"][f"rater{i + 1}"] = {
            "n": len(items), "agreement": sum(h == a for h, a in zip(human, auto)) / max(len(items), 1),
            "cohen_kappa": cohen_kappa(human, auto),
            "by_set": {s: sum(ra[k] == key[k]["auto_label"] for k in items if key[k]["set"] == s) /
                          max(1, sum(key[k]["set"] == s for k in items)) for s in sorted({key[k]["set"] for k in items})}}
    return out
