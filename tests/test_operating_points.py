"""Threshold-target trade-off on the tuning split only (ecg_training.operating_points)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
pytest.importorskip("torch")

from ecg_training.dataset import load_config  # noqa: E402
from ecg_training.operating_points import operating_points, table  # noqa: E402


def test_table_monotone_and_goal_flags():
    rng = np.random.default_rng(0)
    y = np.r_[np.ones(400), np.zeros(4000)]
    p = np.r_[rng.normal(2.5, 1, 400), rng.normal(0, 1, 4000)]
    t = table(y, p, "stemi", [0.92, 0.94, 0.96])
    assert (t.sensitivity >= t.target_sensitivity - 1e-9).all()
    assert t.specificity.is_monotonic_decreasing and t.threshold.is_monotonic_decreasing
    assert t.sens_lo_clears_goal.dtype == bool and t.spec_lo_clears_goal.notna().all()
    assert table(y, p, "acute_mi", [0.92]).spec_lo_clears_goal.isna().all()   # acute MI has no specificity goal


def test_only_tuning_rows_are_scored():
    cfg = load_config()
    heads = cfg["heads"]
    n = 60
    m = pd.DataFrame({"ecg_id": range(n), "person_id": range(n), "waveform_uri": "x",
                      "split": ["tune"] * 30 + ["test_time"] * 15 + ["test_site"] * 15,
                      **{h: [1.0, 0.0] * 30 for h in heads}})
    scores = np.tile(np.linspace(0, 1, 30)[:, None], (1, len(heads)))   # exactly the 30 tuning rows
    t = operating_points(m, "unused", cfg, [0.9], scores=scores)
    assert set(t["head"]) == set(heads) and (t.positives + t.negatives == 30).all()
