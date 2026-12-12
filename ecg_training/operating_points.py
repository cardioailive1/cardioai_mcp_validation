"""Sensitivity / specificity trade-off on the TUNING split, for choosing the threshold targets before the test set.

ecg_training/config.yaml (ECG 3, signed 2026-11-16) sets each head's threshold as the highest one whose tuning
sensitivity reaches target_sensitivity, and asks for specificity to be reviewed on the tuning split before the test
set is opened. This prints, for each head and each candidate target, the threshold it would give and the tuning
sensitivity / specificity / PPV with 95% Wilson intervals. Only the tuning split is read: test_time, test_site and
the Phase 2 cohort are never touched, so choosing a target from this table does not leak test data.

    python -m ecg_training.operating_points --manifest exports/ecg/manifest_training_v2.parquet \\
        --run exports/ecg/runs/v2_cpu [--targets 0.92 0.93 0.94 0.95 0.96 0.97] [--device cuda]

Writes <run>/operating_points_tune.csv. Counts and rates only; per-ECG scores are not saved.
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


def operating_points(m: pd.DataFrame, run: str, cfg: Optional[dict] = None, targets: Optional[List[float]] = None,
                     device: Optional[str] = None, loader=read_any, scores: Optional[np.ndarray] = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    heads = cfg["heads"]
    targets = targets or [0.92, 0.93, 0.94, 0.95, 0.96, 0.97]
    tu = m[(m.split == "tune") & (m.waveform_uri.notna() if "waveform_uri" in m else True)]
    if scores is None:
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model = build_model({**cfg["arch"], "heads": heads})
        model.load_state_dict(torch.load(Path(run).expanduser() / "weights.pt", map_location="cpu"), strict=True)
        model.to(device)
        with torch.no_grad():
            scores = predict(model, ECGDataset(tu, heads, loader), device, num_workers=int(cfg["train"].get("num_workers", 0)))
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
    a = ap.parse_args(argv)
    t = operating_points(pd.read_parquet(Path(a.manifest).expanduser()), a.run, load_config(a.config), a.targets, a.device)
    path = Path(a.run).expanduser() / "operating_points_tune.csv"
    t.to_csv(path, index=False)
    show = ["head", "target_sensitivity", "sensitivity", "sensitivity_lo", "specificity", "specificity_lo", "ppv",
            "sens_lo_clears_goal", "spec_lo_clears_goal"]
    with pd.option_context("display.width", 200):
        print(t[show].round(3).to_string(index=False))
    print(f"-> {path}")


if __name__ == "__main__":
    main()
