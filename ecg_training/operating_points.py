"""Sensitivity / specificity trade-off on the TUNING split, for choosing the threshold targets before the test set.

ecg_training/config.yaml (ECG 3, signed 2026-11-16) sets each head's threshold as the highest one whose tuning
sensitivity reaches target_sensitivity, and asks for specificity to be reviewed on the tuning split before the test
set is opened. This prints, for each head and each candidate target, the threshold it would give and the tuning
sensitivity / specificity / PPV with 95% Wilson intervals. Only the tuning split is read: test_time, test_site and
the Phase 2 cohort are never touched, so choosing a target from this table does not leak test data.

    python -m ecg_training.operating_points --manifest exports/ecg/manifest_training_v2.parquet \\
        --run exports/ecg/runs/v2_cpu [--targets 0.92 0.93 0.94 0.95 0.96 0.97] [--device cuda]

Writes <run>/operating_points_tune.csv. Counts and rates only; per-ECG scores are not saved.

--fp-head stemi --fp-target 0.92 also counts that head's tuning false positives by what the confirmed read says
(ST elevation described, LBBB, paced, pericarditis, early repolarisation, LVH, aneurysm, RBBB, old infarct, ST-T
changes, other) and the specificity without each group -> <run>/fp_breakdown_<head>_tune.csv.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch

from .dataset import load_config
from .io import read_any
from .runtime.model import build_model
from .train import ECGDataset, _wilson, fit_threshold, predict

GOALS = {"stemi": {"sensitivity": 0.92, "specificity": 0.93}, "af": {"sensitivity": 0.94, "specificity": 0.93},
         "acute_mi": {"sensitivity": 0.92}}


def table(y: np.ndarray, p: np.ndarray, head: str, targets: List[float]) -> pd.DataFrame:
    rows = []
    for t in targets:
        thr, _ = fit_threshold(y, p, t)
        pred = p >= thr
        tp, fn = int(((y == 1) & pred).sum()), int(((y == 1) & ~pred).sum())
        tn, fp = int(((y == 0) & ~pred).sum()), int(((y == 0) & pred).sum())
        r = {"head": head, "target_sensitivity": t, "threshold": thr, "positives": tp + fn, "negatives": tn + fp}
        for name, k, n in (("sensitivity", tp, tp + fn), ("specificity", tn, tn + fp), ("ppv", tp, tp + fp)):
            lo, hi = _wilson(k, n)
            r.update({name: k / n if n else float("nan"), f"{name}_lo": lo, f"{name}_hi": hi})
        g = GOALS.get(head, {})
        r["sens_lo_clears_goal"] = bool(r["sensitivity_lo"] >= g["sensitivity"]) if "sensitivity" in g else None
        r["spec_lo_clears_goal"] = bool(r["specificity_lo"] >= g["specificity"]) if "specificity" in g else None
        rows.append(r)
    return pd.DataFrame(rows)


# What a negative ECG's confirmed read says, first match wins (affirmed in its sentence; counts only).
FP_CATEGORIES = [
    ("read describes ST elevation / acute injury", None),             # labels.stemi_read_regex
    ("LBBB", r"(?i)(left bundle[- ]branch block|\blbbb\b)"),
    ("paced rhythm", r"(?i)(\bpaced\b|pacemaker|pacing)"),
    ("pericarditis", r"(?i)pericarditis"),
    ("early repolarisation", r"(?i)early repolari[sz]ation"),
    ("LV hypertrophy", r"(?i)(left ventricular hypertrophy|\blvh\b)"),
    ("ventricular aneurysm", r"(?i)aneurysm"),
    ("RBBB", r"(?i)(right bundle[- ]branch block|\brbbb\b)"),
    ("old / prior infarct", r"(?i)(old|prior|previous|age undetermined|remote)\b[^.;]{0,40}\binfarct"),
    ("ST-T changes, not elevation", r"(?i)(st[- ]?(segment )?depression|t[- ]?wave inversion|st[- ]?t (wave )?(changes|abnormalit))"),
]


def read_category(texts, cfg: dict) -> np.ndarray:
    from .dataset import read_flag
    lab = {**cfg["labels"], "require_confirmed_read": False}
    out = np.array(["other / no read"] * len(texts), dtype=object)
    texts = list(texts)
    for name, rx in reversed(FP_CATEGORIES):                           # reversed: the first category wins
        flag = read_flag(texts, rx or cfg["labels"]["stemi_read_regex"], lab)
        out[flag == 1] = name
    return out


def fp_breakdown(m: pd.DataFrame, scores: np.ndarray, head: str, target: float, cfg: dict) -> pd.DataFrame:
    """Tuning negatives of `head` at the threshold for `target`, by what their read says: negatives, false
    positives, and the specificity the head would have without that group. Needs read_text (v2 manifest)."""
    tu = m[(m.split == "tune") & (m.waveform_uri.notna() if "waveform_uri" in m else True)]
    if "read_text" not in tu:
        raise SystemExit("the manifest has no read_text: use manifest_training_v2.parquet (ecg_training.relabel)")
    j = cfg["heads"].index(head)
    y = tu[head].to_numpy(dtype=float)
    lab = ~np.isnan(y)
    thr, _ = fit_threshold(y[lab], scores[lab, j], target)
    neg = lab & (y == 0)
    cat = read_category(tu.read_text.to_numpy()[neg], cfg)
    fp = scores[neg, j] >= thr
    n_neg, n_fp = int(neg.sum()), int(fp.sum())
    rows = []
    for c in [n for n, _ in FP_CATEGORIES] + ["other / no read"]:
        k = cat == c
        rows.append({"head": head, "target_sensitivity": target, "read_category": c, "negatives": int(k.sum()),
                     "false_positives": int(fp[k].sum()),
                     "share_of_false_positives": round(float(fp[k].sum()) / max(1, n_fp), 3),
                     "specificity_without_group": round(1 - (n_fp - int(fp[k].sum())) / max(1, n_neg - int(k.sum())), 3)})
    rows.append({"head": head, "target_sensitivity": target, "read_category": "ALL", "negatives": n_neg,
                 "false_positives": n_fp, "share_of_false_positives": 1.0,
                 "specificity_without_group": round(1 - n_fp / max(1, n_neg), 3)})
    return pd.DataFrame(rows)


def score_tune(m: pd.DataFrame, run: str, cfg: dict, device: Optional[str] = None, loader=read_any) -> np.ndarray:
    tu = m[(m.split == "tune") & (m.waveform_uri.notna() if "waveform_uri" in m else True)]
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model({**cfg["arch"], "heads": cfg["heads"]})
    model.load_state_dict(torch.load(Path(run).expanduser() / "weights.pt", map_location="cpu"), strict=True)
    model.to(device)
    with torch.no_grad():
        return predict(model, ECGDataset(tu, cfg["heads"], loader), device, num_workers=int(cfg["train"].get("num_workers", 0)))


def operating_points(m: pd.DataFrame, run: str, cfg: Optional[dict] = None, targets: Optional[List[float]] = None,
                     device: Optional[str] = None, loader=read_any, scores: Optional[np.ndarray] = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    heads = cfg["heads"]
    targets = targets or [0.92, 0.93, 0.94, 0.95, 0.96, 0.97]
    tu = m[(m.split == "tune") & (m.waveform_uri.notna() if "waveform_uri" in m else True)]
    if scores is None:
        scores = score_tune(m, run, cfg, device, loader)
    out = []
    for j, h in enumerate(heads):
        y = tu[h].to_numpy(dtype=float)
        lab = ~np.isnan(y)
        out.append(table(y[lab], scores[lab, j], h, targets))
    return pd.concat(out, ignore_index=True)


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--targets", nargs="+", type=float, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--fp-head", default=None, help="also break this head's tuning false positives down by read")
    ap.add_argument("--fp-target", type=float, default=0.92)
    a = ap.parse_args(argv)
    cfg, m = load_config(a.config), pd.read_parquet(Path(a.manifest).expanduser())
    scores = score_tune(m, a.run, cfg, a.device)
    if a.fp_head:
        fb = fp_breakdown(m, scores, a.fp_head, a.fp_target, cfg)
        path = Path(a.run).expanduser() / f"fp_breakdown_{a.fp_head}_tune.csv"
        fb.to_csv(path, index=False)
        with pd.option_context("display.width", 200):
            print(fb.drop(columns=["head"]).to_string(index=False))
        print(f"-> {path}\n")
    t = operating_points(m, a.run, cfg, a.targets, a.device, scores=scores)
    path = Path(a.run).expanduser() / "operating_points_tune.csv"
    t.to_csv(path, index=False)
    show = ["head", "target_sensitivity", "sensitivity", "sensitivity_lo", "specificity", "specificity_lo", "ppv",
            "sens_lo_clears_goal", "spec_lo_clears_goal"]
    with pd.option_context("display.width", 200):
        print(t[show].round(3).to_string(index=False))
    print(f"-> {path}")


if __name__ == "__main__":
    main()
