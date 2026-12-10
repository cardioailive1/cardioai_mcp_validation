"""Synthetic tests: Echo 5e draft never self-authorizes exceptions or writes."""
from types import SimpleNamespace

import pandas as pd
import pytest

from cardioai_mcp.config import load_cohort
from echo_wm_training.section5_exception_inventory import (
    prepare_section5_exception_inventory,
    inventory_status_only,
    run_section5_exception_inventory,
)


def _frames(n=3):
    cohort = load_cohort("echo")
    data = {
        "person_id": list(range(100, 100 + n)),
        "index_date": ["2025-10-01"] * n,
    }
    for e in cohort.deck_elements:
        if e.required:
            data[e.name] = [1] * n
    a = pd.DataFrame(data)
    b = a.copy(deep=True)
    a["bmi"] = [None] * n
    b.loc[0, "bmi"] = None
    b.loc[0, "wall_motion"] = None
    b.loc[0, "image_quality"] = None
    return a, b


def test_creates_only_below_target_draft_with_unknown_causes():
    a, b = _frames()
    draft = prepare_section5_exception_inventory(
        a, b, expected_n=3
    ).set_index("element")
    assert {"bmi", "wall_motion", "image_quality"} <= set(draft.index)
    assert draft.loc["bmi", "original_pct"] == 0
    assert draft.loc["bmi", "provisional_pct"] == 66.67
    assert draft.loc["bmi", "target_pct"] == 90
    assert draft.loc["wall_motion", "draft_gate"] == (
        "NOT_ELIGIBLE_REFERENCE_OR_INPUT"
    )
    assert draft.loc["image_quality", "draft_gate"] == (
        "NEEDS_CLINICAL_GATE_REVIEW"
    )
    assert draft.loc["bmi", "gap_origin"] == "UNVERIFIED_SOURCE_VS_EXTRACTION"
    assert draft["element_signed"].eq(False).all()
    assert draft["complete_case_endpoint_check"].eq(
        "NOT_RUN_SCORING_BLOCKED"
    ).all()
    assert "person_id" not in draft.columns
    assert "index_date" not in draft.columns


def test_same_patient_days_required_not_just_equal_size():
    a, b = _frames()
    b.loc[0, "person_id"] = 999
    with pytest.raises(ValueError, match="identities differ"):
        prepare_section5_exception_inventory(a, b, expected_n=3)


def test_missing_required_column_rejected():
    a, b = _frames()
    b = b.drop(columns=["bmi"])
    with pytest.raises(ValueError, match="missing required cohort fields"):
        prepare_section5_exception_inventory(a, b, expected_n=3)


def test_duplicate_cohort_keys_rejected():
    a, b = _frames()
    b.loc[1, "person_id"] = b.loc[0, "person_id"]
    with pytest.raises(ValueError, match="Invalid duplicate"):
        prepare_section5_exception_inventory(a, b, expected_n=3)


def test_status_only_omits_completeness_values():
    a, b = _frames()
    draft = prepare_section5_exception_inventory(a, b, expected_n=3)
    statuses = inventory_status_only(draft)
    assert set(statuses.columns) == {"element", "draft_gate", "gap_origin"}
    assert statuses.element.tolist() == draft.element.tolist()


def test_runner_reads_named_tables_and_never_writes():
    a, b = _frames()

    class ReadOnlyEngine:
        def __init__(self):
            self.reads = []

        def read_table(self, name):
            self.reads.append(name)
            return {
                "echo_analytic": a,
                "echo_analytic_phase2_eims_epic_provisional_v1": b,
            }[name]

    eng = ReadOnlyEngine()
    result = run_section5_exception_inventory(
        eng, {"study_id": "CA-AGENTS-VAL-PHASE2"}, expected_n=3
    )
    assert not result.empty
    assert eng.reads == [
        "echo_analytic", "echo_analytic_phase2_eims_epic_provisional_v1"
    ]


def test_existing_exceptions_not_treated_as_unsigned_draft():
    a, b = _frames()
    cohort = load_cohort("echo")
    cohort.raw["completeness_exceptions"] = [{
        "element": "bmi", "signed_by": "Reviewer", "date": "2026-12-09",
        "reason": "approved reason", "source_limitation": "verified origin",
    }]
    with pytest.raises(ValueError, match="Existing signed exceptions"):
        prepare_section5_exception_inventory(
            a, b, cohort=cohort, expected_n=3
        )
