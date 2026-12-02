"""Synthetic-only tests: echo baseline and candidate versions are never overwritten."""
from types import SimpleNamespace

import pandas as pd
import pytest
from google.api_core.exceptions import NotFound

from echo_wm_training.versioned_candidate_cohort import (
    names_for_revision, prepare_versioned_pair, run_versioned_candidate_cohort,
)


def _frames():
    baseline = pd.DataFrame([
        {"person_id": 1, "index_date": "2021-01-01",
         "lv_end_diastolic_volume": None, "lv_end_systolic_volume": None,
         "lvef_expert": 60., "site": "A"},
        {"person_id": 2, "index_date": "2021-02-01",
         "lv_end_diastolic_volume": 103., "lv_end_systolic_volume": 45.,
         "lvef_expert": 45., "site": "B"},
        {"person_id": 3, "index_date": "2021-03-01",
         "lv_end_diastolic_volume": None, "lv_end_systolic_volume": None,
         "lvef_expert": 58., "site": "B"},
    ])
    proposed = baseline.copy()
    proposed.loc[0, "lv_end_diastolic_volume"] = 110.
    proposed.loc[0, "lv_end_systolic_volume"] = 35.
    proposed.loc[2, "lv_end_systolic_volume"] = 60.
    proposed["lv_end_diastolic_volume_preview"] = 110.
    proposed["lv_end_systolic_volume_preview"] = 35.
    return baseline, proposed


def test_names_are_new_versioned_and_never_locked_names():
    assert names_for_revision("20261202") == (
        "echo_analytic_baseline_20261202",
        "echo_analytic_eims_candidate_20261202",
    )
    assert names_for_revision("20261202_v2")[1].endswith("20261202_v2")
    for bad in ("echo_analytic", "20261202;DROP", "20261202-v2", "", "../x"):
        with pytest.raises(ValueError):
            names_for_revision(bad)


def test_candidate_is_same_schema_and_patient_days_as_original():
    before, stage = _frames()
    saved, candidate = prepare_versioned_pair(before, stage, expected_n=3)
    assert saved.columns.tolist() == candidate.columns.tolist()
    assert "lv_end_diastolic_volume_preview" not in candidate
    assert before.equals(saved.assign(index_date=before.index_date))
    assert candidate.loc[0, "lv_end_diastolic_volume"] == 110.
    assert candidate.loc[1, "lv_end_diastolic_volume"] == 103.
    assert candidate.loc[1, "lv_end_systolic_volume"] == 45.
    assert candidate.loc[2, "lv_end_systolic_volume"] == 60.


def test_candidate_refuses_reindexing_edits_and_loss_of_existing_values():
    base, stage = _frames()
    bad = stage.copy()
    bad.loc[0, "person_id"] = 4
    with pytest.raises(AssertionError):
        prepare_versioned_pair(base, bad, expected_n=3)
    bad = stage.copy()
    bad.loc[0, "site"] = "WRONG"
    with pytest.raises(AssertionError):
        prepare_versioned_pair(base, bad, expected_n=3)
    bad = stage.copy()
    bad.loc[1, "lv_end_systolic_volume"] = 32.
    with pytest.raises(ValueError, match="remain unchanged"):
        prepare_versioned_pair(base, bad, expected_n=3)
    bad = pd.concat([stage, stage.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="original cohort size"):
        prepare_versioned_pair(base, bad, expected_n=3)


class FakeClient:
    def __init__(self, existing=None):
        self.existing = set(existing or [])
        self.requests = []

    def get_table(self, name):
        self.requests.append(name)
        if name in self.existing:
            return {"full_table_id": name}
        raise NotFound("Not found")


class FakeEngine:
    dialect = "bigquery"

    def __init__(self, base, existing=None):
        self._base = base
        self.client = FakeClient(existing)
        self.location = "US"

    def read_table(self, name):
        assert name == "echo_analytic"
        return self._base.copy()

    def render(self, sql):
        return sql

    def work_name(self, name):
        return "sample_project.work." + name

    @staticmethod
    def _api_name(full):
        return full


def _stub_preflight(_eng, _study):
    return _frames()[1], pd.DataFrame({"element": ["x"]}), (
        pd.DataFrame({"exam_policy": ["held"], "patient_days": ["suppressed"]})
    ), pd.DataFrame({"check": ["signoff"], "status": ["PENDING"]})


def _set_stubs(monkeypatch):
    import echo_wm_training.versioned_candidate_cohort as module
    monkeypatch.setattr(module, "run_phase2_stage2_preflight", _stub_preflight)
    monkeypatch.setattr(
        module, "load_cohort",
        lambda key: SimpleNamespace(raw={"target_n": 3})
    )
    return module


def test_default_dry_run_never_writes(monkeypatch):
    _set_stubs(monkeypatch)
    eng = FakeEngine(_frames()[0])
    plan, completeness, _exam, _readiness = run_versioned_candidate_cohort(
        eng, {"study_id": "CA-AGENTS-VAL-PHASE2"},
    )
    assert set(plan.status) == {"DRY_RUN"}
    assert completeness.element.tolist() == ["x"]
    assert eng.client.requests == []


def test_create_only_persists_two_new_tables_preserving_baseline(monkeypatch):
    module = _set_stubs(monkeypatch)
    stored = {}

    def spy(_eng, frame, name):
        assert name not in stored
        stored[name] = frame.copy()
        return name

    monkeypatch.setattr(module, "_new_only_bigquery_table", spy)
    base = _frames()[0]
    eng = FakeEngine(base)
    plan, _, _, _ = run_versioned_candidate_cohort(
        eng, {"study_id": "CA-AGENTS-VAL-PHASE2"},
        revision="20261202", persist=True,
    )
    assert set(plan.status) == {"CREATED_NEW_VERSION"}
    assert set(stored) == {
        "echo_analytic_baseline_20261202",
        "echo_analytic_eims_candidate_20261202",
    }
    old, new = stored.values()
    assert pd.isna(old.loc[0, "lv_end_diastolic_volume"])
    assert new.loc[0, "lv_end_diastolic_volume"] == 110.
    assert old.loc[1, "lv_end_systolic_volume"] == 45.
    assert new.loc[1, "lv_end_systolic_volume"] == 45.


def test_existing_new_name_is_a_hard_stop_before_any_snapshot(monkeypatch):
    module = _set_stubs(monkeypatch)
    monkeypatch.setattr(module, "_new_only_bigquery_table",
                        lambda *_args: pytest.fail("Must not write"))
    existing = {"sample_project.work.echo_analytic_eims_candidate_20261202"}
    eng = FakeEngine(_frames()[0], existing)
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        run_versioned_candidate_cohort(
            eng, {"study_id": "CA-AGENTS-VAL-PHASE2"}, persist=True
        )


def test_rejects_other_study_and_backend_before_any_reads():
    eng = FakeEngine(_frames()[0])
    with pytest.raises(ValueError, match="Unexpected study"):
        run_versioned_candidate_cohort(eng, {"study_id": "WRONG"})
    eng.dialect = "spark"
    with pytest.raises(ValueError, match="Mayo BigQuery"):
        run_versioned_candidate_cohort(
            eng, {"study_id": "CA-AGENTS-VAL-PHASE2"}
        )
