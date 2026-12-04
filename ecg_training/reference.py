"""Phase 2 ECG reference for STEMI and acute MI under the ECG 5 read rule (signed 2026-12-04), by the SAME code as
the training labels (ecg_training.dataset.read_flag, cardioai_mcp/report_context.py).

The cohort SQL (config/cohorts/ecg.yaml) gives ref_stemi / ref_acute_mi from diagnosis codes alone. This turns a
code-positive ECG into:
    1    when that ECG's confirmed read describes it (stemi_read_regex / acute_mi_read_regex, affirmed in its sentence)
    NaN  otherwise: left out of that endpoint (scored rows drop NaN), never counted as a negative
Negatives (no STEMI / no MI code) stay 0. scripts/evaluate_cohorts.py applies it to the ECG cohort before scoring,
so the locked snapshot's codes and read text give the same reference every time.
"""
from __future__ import annotations

import hashlib
import json
from typing import Optional

import numpy as np
import pandas as pd

from .dataset import load_config, read_flag

RULE_KEYS = ("mi_requires_read", "stemi_read_regex", "acute_mi_read_regex")


def rules_version(cfg: dict) -> str:
    return hashlib.sha256(json.dumps({k: cfg["labels"].get(k) for k in RULE_KEYS}, sort_keys=True).encode()).hexdigest()[:12]


def apply_reference(analytic: pd.DataFrame, cfg: Optional[dict] = None, text_col: str = "ecg_read") -> pd.DataFrame:
    cfg = cfg or load_config()
    lab = {**cfg["labels"], "require_confirmed_read": False}      # ecg_read is the confirmed over-read statement
    d = analytic.copy()
    if not cfg["labels"].get("mi_requires_read"):
        return d
    if text_col not in d:
        raise SystemExit(f"ECG reference: column {text_col} missing from the analytic table; the read rule cannot be applied")
    st = read_flag(d[text_col], lab["stemi_read_regex"], lab)
    isch = read_flag(d[text_col], lab["acute_mi_read_regex"], lab)
    for ref, flag in (("ref_stemi", st), ("ref_acute_mi", isch)):
        if ref in d:
            v = pd.to_numeric(d[ref], errors="coerce").astype(float)
            d[ref] = np.where(v == 1, np.where(flag == 1, 1.0, np.nan), v)
    d["ref_rules_version"] = rules_version(cfg)
    return d


def summary(before: pd.DataFrame, after: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for ref in ("ref_stemi", "ref_acute_mi"):
        if ref in after:
            b = pd.to_numeric(before[ref], errors="coerce")
            rows.append({"reference": ref, "code_positive": int((b == 1).sum()), "kept": int((after[ref] == 1).sum()),
                         "left_out": int(((b == 1) & after[ref].isna()).sum()), "negatives": int((after[ref] == 0).sum())})
    return pd.DataFrame(rows)
