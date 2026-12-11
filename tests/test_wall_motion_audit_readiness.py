"""Synthetic-only checks; no Mayo reports, records or labels."""
from dataclasses import dataclass
import pandas as pd
import pytest

from echo_wm_training.wall_motion_audit_readiness import audit_pool_screen


@dataclass
class FakeAudit:
    private_summary: pd.DataFrame
    status: str = "RULE_BASED_READERS_ONLY_NOT_CLINICAL_REFERENCE"


def _audit():
    names = ("wma_any", "terr_lad", "terr_rca", "terr_lcx", "global_hypokinesis")
    return FakeAudit(pd.DataFrame([{
        "endpoint": n,
        "agree_positive": 30,
        "agree_negative": 50,
        "disagree": 5,
        "parser_only": 5,
        "auditor_only": 5,
        "auditor_uncertain": 5,
        "both_unlabeled": 0,
        "parser_labeled": 90,
        "auditor_labeled": 90,
        "both_labeled": 85,
        "both_agreed": 80,
    } for n in names]))


def test_unadjudicated_audit_pool_screen():
    result = audit_pool_screen(_audit(), cohort_n=100, threshold=11)
    assert len(result) == 5
    assert result.two_reader_positive_ge_threshold.all()
    assert result.two_reader_negative_ge_threshold.all()
    assert result.both_readers_labeled_ge_threshold.all()
    assert result.review_disagreement_or_uncertainty_ge_threshold.all()
    assert result.clinical_reference.eq("NOT_ADJUDICATED").all()
    assert not {"person_id", "index_date", "report_text", "count"} & set(result)


def test_under_threshold_and_no_mutation():
    a = _audit()
    original = a.private_summary.copy(deep=True)
    a.private_summary.loc[0, "agree_positive"] = 10
    a.private_summary.loc[0, "agree_negative"] = 70
    changed = a.private_summary.copy(deep=True)
    result = audit_pool_screen(a, cohort_n=100)
    assert not bool(result.iloc[0].two_reader_positive_ge_threshold)
    assert bool(result.iloc[0].two_reader_negative_ge_threshold)
    pd.testing.assert_frame_equal(a.private_summary, changed)
    assert not changed.equals(original)


def test_bad_input_fails_closed():
    a = _audit()
    a.private_summary.loc[0, "both_labeled"] = 90
    with pytest.raises(ValueError, match="Both-labeled"):
        audit_pool_screen(a, cohort_n=100)
    a = _audit()
    a.private_summary = a.private_summary.drop(columns="agree_positive")
    with pytest.raises(ValueError, match="Incomplete"):
        audit_pool_screen(a, cohort_n=100)
    a = _audit()
    a.status = "CLINICALLY_APPROVED"
    with pytest.raises(ValueError, match="unadjudicated"):
        audit_pool_screen(a, cohort_n=100)
    with pytest.raises(ValueError, match="threshold"):
        audit_pool_screen(_audit(), cohort_n=100, threshold=10)
