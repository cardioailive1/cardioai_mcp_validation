"""Synthetic-only regression tests for the Mayo Echo V2 read-only preview."""
from copy import deepcopy
from types import SimpleNamespace

import pandas as pd
import pytest

from annotation.select import load_tasks
from echo_wm_training.dataset import load_config
from echo_wm_training.echo_sectioned_report_rules import (
    LABELS, propose_sectioned_report,
)
from echo_wm_training.echo_sectioned_v2_readonly_preview import (
    _evaluate_rows, _read_v2_rows, run_readonly_echo_sectioned_v2_preview,
)
from echo_wm_training.echo_sectioned_audit_candidate import (
    prepare_synthetic_sectioned_echo_candidate,
)
from tests.test_echo_sectioned_audit_candidate import _pool


def _source(size=12):
    return pd.DataFrame({
        "person_id": [f"SIM_PERSON_{i}" for i in range(size)],
        "index_date": [pd.Timestamp("2026-11-01")] * size,
        "fpk": [f"SIM_FPK_{i}" for i in range(size)],
        "source_id": ["47918"] * size,
        "echo_report": ["Normal regional wall motion. LVEF 55%."] * size,
        "source_note": ["Normal regional wall motion. LVEF 55%."] * size,
        "impressions": (
            ["Basal inferior wall hypokinesis.", "LVEF 40%."]
            + ["LVEF 55%."] * (size - 2)
        ),
        "cohort_use": ["EXPLORATORY_REPORT_AUDIT_ONLY"] * size,
        "clinical_reference_status": ["UNVERIFIED"] * size,
        "dicom_match_status": ["NOT_VERIFIED"] * size,
        "sampling_seed": [20261211] * size,
    })


def _configs():
    c = deepcopy(load_tasks()["label_audit"])
    c["echo"]["random"] = 5
    c["echo"]["min_positive"] = 1
    c["echo"]["hard"] = 1
    c["echo"]["missing"] = 1
    return c, load_config()


def test_section_rules_identical_for_synthetic_candidate_and_readonly_v2():
    fixture = _pool()
    contract = prepare_synthetic_sectioned_echo_candidate(fixture)
    mode = load_config()["labels"]["unmentioned_normal"]
    for ix, r in fixture.iterrows():
        item = propose_sectioned_report(
            r.echo_report, r.echo_impressions,
            unmentioned_normal=mode,
        )
        assert contract.manifest.loc[ix, "report_text"] == item.report_text
        assert (
            bool(contract.manifest.loc[ix, "source_section_review_required"])
            == item.source_section_review_required
        )
        for k in LABELS:
            v = contract.manifest.loc[ix, k]
            expected = item.proposed_labels[k]
            assert (pd.isna(v) and pd.isna(expected)) or v == expected


@pytest.mark.parametrize("missing", [None, float("nan"), pd.NA])
def test_missing_impressions_are_consistent_with_absent_section(missing):
    mode = load_config()["labels"]["unmentioned_normal"]
    note = "No wall motion statement. LVEF 45%."
    baseline = propose_sectioned_report(
        note, None, unmentioned_normal=mode,
    )
    actual = propose_sectioned_report(
        note, missing, unmentioned_normal=mode,
    )
    assert actual.report_text == baseline.report_text
    assert actual.screen_flags == baseline.screen_flags
    assert actual.source_section_review_required == baseline.source_section_review_required
    assert "[ECHO_IMPRESSIONS]" not in actual.report_text
    for label in LABELS:
        a = actual.proposed_labels[label]
        b = baseline.proposed_labels[label]
        assert (pd.isna(a) and pd.isna(b)) or a == b


@pytest.mark.parametrize("bad", [55, 55.0, ["LVEF 55%."], {"text": "LVEF 55%."}])
def test_nontext_impressions_are_still_rejected(bad):
    with pytest.raises(ValueError, match="ECHO_IMPRESSIONS must be text or absent"):
        propose_sectioned_report(
            "LVEF 45%.", bad, unmentioned_normal=True,
        )


def test_v2_returns_only_thresholded_flags_and_quota_booleans():
    c, model = _configs()
    out = _evaluate_rows(
        _source(), expected_n=12, small=11, config=c, model_cfg=model,
    )
    assert out.status == "PREVIEW_ONLY_NOT_AUTHORIZED_FOR_ADJUDICATION"
    assert out.source_pool_unchanged and not out.output_tables_created
    assert out.evidence_flags["reconciled_all_saved_source_records"]
    assert out.evidence_flags["same_unique_patient_days"]
    assert not out.evidence_flags["clinical_audit_authorized"]
    assert set(out.quota_flags) == set(c["echo"]["labels"])
    assert all(type(v) is bool for v in out.evidence_flags.values())
    assert all(
        type(v) is bool for row in out.quota_flags.values() for v in row.values()
    )
    assert "SIM_PERSON" not in repr(out) and "hypokinesis" not in repr(out)


@pytest.mark.parametrize("changed", [
    "lost_row", "duplicate_person", "duplicate_fpk", "missing_source",
    "changed_note", "approved", "wrong_seed", "unknown_source",
])
def test_v2_fails_closed_if_saved_source_identity_or_provenance_changes(changed):
    rows = _source()
    if changed == "lost_row":
        rows = rows.iloc[:-1]
    elif changed == "duplicate_person":
        rows.loc[1, "person_id"] = rows.loc[0, "person_id"]
    elif changed == "duplicate_fpk":
        rows.loc[1, "fpk"] = rows.loc[0, "fpk"]
    elif changed == "missing_source":
        rows.loc[1, "source_note"] = None
    elif changed == "changed_note":
        rows.loc[1, "source_note"] = "Modified report"
    elif changed == "approved":
        rows.loc[1, "clinical_reference_status"] = "VERIFIED"
    elif changed == "wrong_seed":
        rows.loc[1, "sampling_seed"] = 1
    elif changed == "unknown_source":
        rows.loc[1, "source_id"] = "another_source"
    c, model = _configs()
    with pytest.raises(ValueError):
        _evaluate_rows(
            rows, expected_n=12, small=11, config=c, model_cfg=model,
        )


def test_disclosure_threshold_is_never_relaxed_below_11():
    c, model = _configs()
    with pytest.raises(ValueError, match="disclosure threshold"):
        _evaluate_rows(
            _source(), expected_n=12, small=2, config=c, model_cfg=model,
        )


def test_mayo_sql_reads_only_source_table_and_uses_double_key():
    class FakeClient:
        sql = ""
        def query(self, sql, location):
            self.sql = sql
            return SimpleNamespace(to_dataframe=lambda: pd.DataFrame())

    class FakeEngine:
        dialect = "bigquery"
        location = "US"
        schemas = {"modality": "mayo_project.echo"}

        def __init__(self):
            self.client = FakeClient()

        def work_name(self, name):
            return f"mayo_project.work.{name}"

        def render(self, sql, extra):
            return sql

        def write_table_new(self, *args, **kwargs):
            raise AssertionError("Read-only preview may not persist a table")

    eng = FakeEngine()
    _read_v2_rows(eng, {"study_id": "CA-AGENTS-VAL-PHASE2"})
    sql = eng.client.sql
    assert "SELECT p.*, t.ECHO_NOTE" in sql
    assert "t.ECHO_IMPRESSIONS" in sql
    assert "p.fpk = CAST(t.ECHO_TEST_FPK AS STRING)" in sql
    assert "p.source_id = CAST(t.ROW_SOURCE_ID AS STRING)" in sql
    assert "echo_wm_report_pool_20261211_v1" in sql
    assert "CREATE " not in sql.upper() and "INSERT " not in sql.upper()


def test_public_runner_enforces_mayo_study_before_any_read(monkeypatch):
    def forbidden(*a, **k):
        raise AssertionError("Should not query after invalid study")

    monkeypatch.setattr(
        "echo_wm_training.echo_sectioned_v2_readonly_preview._read_v2_rows",
        forbidden,
    )
    with pytest.raises(ValueError, match="Mayo BigQuery"):
        run_readonly_echo_sectioned_v2_preview(
            SimpleNamespace(dialect="bigquery"),
            {"study_id": "OTHER"},
        )
