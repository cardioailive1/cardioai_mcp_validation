"""Synthetic-only safety tests for a versioned EIMS echo cohort."""
import pandas as pd
import pytest

from echo_wm_training.phase2_versioned_cohort import (
    DEFAULT_VERSION, EchoPhase2ClinicalApproval, prepare_versioned_echo_cohort,
    preview_versioned_echo_cohort, save_versioned_echo_cohort,
)


def _fixtures():
    base = pd.DataFrame([
        {"person_id": 1, "index_date": "2022-01-03", "lvef_expert": 55.,
         "age": 45, "gender": "Female", "lv_end_diastolic_volume": None,
         "lv_end_systolic_volume": None},
        {"person_id": 2, "index_date": "2022-01-03", "lvef_expert": 65.,
         "age": 55, "gender": "Male", "lv_end_diastolic_volume": None,
         "lv_end_systolic_volume": None},
        {"person_id": 3, "index_date": "2022-01-03", "lvef_expert": 30.,
         "age": 65, "gender": "Female", "lv_end_diastolic_volume": 99.,
         "lv_end_systolic_volume": None},
        {"person_id": 4, "index_date": "2022-01-03", "lvef_expert": 42.,
         "age": 77, "gender": "Male", "lv_end_diastolic_volume": None,
         "lv_end_systolic_volume": None},
    ])
    candidate_rows = []
    for person_id, status, edv, esv in [
        (1, "single_eims_only_candidate", 101., 40.),
        (2, "single_eims_other_source_review", 121., 50.),
        (3, "single_eims_only_candidate", 115., None),
        (4, "no_eims_tte", None, None),
    ]:
        row = {"person_id": person_id, "index_date": "2022-01-03",
               "exam_status": status}
        for name, value in (("lv_end_diastolic_volume", edv),
                            ("lv_end_systolic_volume", esv)):
            row[name] = value
            row[name + "_status"] = (
                "biplane_candidate" if value is not None else "no_explicit_ml")
            row[name + "_method_tier"] = "biplane" if value is not None else None
            row[name + "_requires_exam_review"] = (
                status == "single_eims_other_source_review")
        candidate_rows.append(row)
    return base, pd.DataFrame(candidate_rows)


STUDY = {"study_id": "CA-AGENTS-VAL-PHASE2", "small_cell": 11}


class MemoryEngine:
    def __init__(self, baseline):
        self.tables = {"echo_analytic": baseline.copy(deep=True)}
        self.writes = 0

    def read_table(self, name):
        return self.tables[name].copy(deep=True)

    def table_exists(self, name):
        return name in self.tables

    def work_name(self, name):
        return name

    def write_table(self, *_args):
        raise AssertionError("Unsafe overwrite method must not be used")

    def write_table_new(self, frame, name):
        if name in self.tables:
            raise FileExistsError(name)
        self.writes += 1
        self.tables[name] = frame.copy(deep=True)
        return name


def test_version_fills_only_missing_volumes_and_preserves_saved_rows():
    base, candidates = _fixtures()
    before = base.copy(deep=True)
    result = prepare_versioned_echo_cohort(base, candidates, expected_n=4)
    pd.testing.assert_frame_equal(before, base)
    v = result.version.set_index("person_id")
    assert len(v) == 4
    assert list(result.version.columns) == list(base.columns)
    assert v.loc[1, "lv_end_diastolic_volume"] == 101.
    assert v.loc[1, "lv_end_systolic_volume"] == 40.
    assert pd.isna(v.loc[2, "lv_end_diastolic_volume"])
    assert pd.isna(v.loc[2, "lv_end_systolic_volume"])
    assert v.loc[3, "lv_end_diastolic_volume"] == 99.  # saved wins
    assert pd.isna(v.loc[3, "lv_end_systolic_volume"])
    assert v.loc[1, "lvef_expert"] == 55.
    assert "lv_end_diastolic_volume_preview" not in result.version.columns
    assert len(result.private_completeness) == 27
    assert sum(result.private_completeness.required) == 19
    assert result.safe_exam_policy.patient_days.tolist() == ["suppressed"] * 2
    assert result.safe_completeness.loc[
        result.safe_completeness.element.eq("lv_end_systolic_volume"), "status"
    ].iloc[0] == "SUPPRESSED"


def test_version_rejects_changed_cardinality_or_readiness():
    base, candidates = _fixtures()
    with pytest.raises(ValueError, match="cardinality"):
        prepare_versioned_echo_cohort(base, candidates, expected_n=1500)
    base.loc[0, "lvef_expert"] = None
    with pytest.raises(ValueError, match="readiness"):
        prepare_versioned_echo_cohort(base, candidates, expected_n=4)


def test_end_to_end_preview_does_not_write(monkeypatch):
    base, candidates = _fixtures()
    engine = MemoryEngine(base)
    import echo_wm_training.phase2_versioned_cohort as module
    monkeypatch.setattr(module, "run_eims_first_extraction_preview",
                        lambda _eng, _study: (candidates, None))
    result = preview_versioned_echo_cohort(engine, STUDY, expected_n=4)
    assert len(result.version) == 4
    assert engine.writes == 0
    assert list(engine.tables) == ["echo_analytic"]


def test_save_refuses_missing_approval_invalid_name_and_existing_target(tmp_path):
    base, candidates = _fixtures()
    preview = prepare_versioned_echo_cohort(base, candidates, expected_n=4)
    engine = MemoryEngine(base)
    with pytest.raises(PermissionError, match="signed clinical"):
        save_versioned_echo_cohort(engine, STUDY, preview)
    with pytest.raises(ValueError, match="versioned"):
        save_versioned_echo_cohort(engine, STUDY, preview, target="echo_analytic")
    record = tmp_path / "signed_decision.pdf"
    record.write_text("synthetic sign-off fixture", encoding="utf-8")
    approval = EchoPhase2ClinicalApproval(
        signed_record=str(record), approved_by="Synthetic Reviewer",
        single_eims_only_policy_approved=True, method_hierarchy_approved=True,
        model_specific_exceptions_approved=True,
    )
    engine.tables[DEFAULT_VERSION] = base.copy()
    with pytest.raises(FileExistsError, match="already exists"):
        save_versioned_echo_cohort(engine, STUDY, preview, approval=approval)
    assert engine.writes == 0


def test_save_is_create_only_with_external_approval_and_checks_source(tmp_path):
    base, candidates = _fixtures()
    preview = prepare_versioned_echo_cohort(base, candidates, expected_n=4)
    engine = MemoryEngine(base)
    record = tmp_path / "signed_decision.pdf"
    record.write_text("synthetic sign-off fixture", encoding="utf-8")
    approval = EchoPhase2ClinicalApproval(
        signed_record=str(record), approved_by="Synthetic Reviewer",
        single_eims_only_policy_approved=True, method_hierarchy_approved=True,
        model_specific_exceptions_approved=True,
    )
    invalid = EchoPhase2ClinicalApproval(
        signed_record=str(record), approved_by="Synthetic Reviewer",
        single_eims_only_policy_approved=False, method_hierarchy_approved=True,
        model_specific_exceptions_approved=True,
    )
    with pytest.raises(PermissionError, match="Signed EIMS policy"):
        save_versioned_echo_cohort(engine, STUDY, preview, approval=invalid)
    changed = MemoryEngine(base)
    changed.tables["echo_analytic"].loc[0, "age"] = 99
    with pytest.raises(ValueError, match="changed"):
        save_versioned_echo_cohort(changed, STUDY, preview, approval=approval)
    saved = save_versioned_echo_cohort(engine, STUDY, preview, approval=approval)
    assert saved == DEFAULT_VERSION
    assert engine.writes == 1
    pd.testing.assert_frame_equal(engine.tables["echo_analytic"], base)
    with pytest.raises(FileExistsError):
        save_versioned_echo_cohort(engine, STUDY, preview, approval=approval)


def test_readback_order_is_not_assumed(tmp_path):
    base, candidates = _fixtures()
    preview = prepare_versioned_echo_cohort(base, candidates, expected_n=4)
    record = tmp_path / "signed_decision.pdf"
    record.write_text("synthetic sign-off fixture", encoding="utf-8")
    approval = EchoPhase2ClinicalApproval(
        signed_record=str(record), approved_by="Synthetic Reviewer",
        single_eims_only_policy_approved=True, method_hierarchy_approved=True,
        model_specific_exceptions_approved=True,
    )

    class OutOfOrderReadback(MemoryEngine):
        def read_table(self, name):
            frame = super().read_table(name)
            return frame.iloc[::-1].reset_index(drop=True)

    engine = OutOfOrderReadback(base)
    assert save_versioned_echo_cohort(engine, STUDY, preview, approval=approval) \
        == DEFAULT_VERSION


def test_save_refuses_mutated_private_preview(tmp_path):
    base, candidates = _fixtures()
    preview = prepare_versioned_echo_cohort(base, candidates, expected_n=4)
    preview.version.loc[0, "lv_end_diastolic_volume"] = 999.
    record = tmp_path / "signed_decision.pdf"
    record.write_text("synthetic sign-off fixture", encoding="utf-8")
    approval = EchoPhase2ClinicalApproval(
        signed_record=str(record), approved_by="Synthetic Reviewer",
        single_eims_only_policy_approved=True, method_hierarchy_approved=True,
        model_specific_exceptions_approved=True,
    )
    engine = MemoryEngine(base)
    with pytest.raises(ValueError, match="changed"):
        save_versioned_echo_cohort(engine, STUDY, preview, approval=approval)
    assert engine.writes == 0
