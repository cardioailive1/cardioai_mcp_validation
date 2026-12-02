"""Synthetic only: pre-signature echo Phase 2 preparation must not write data."""
import pandas as pd
import pytest

from cardioai_mcp.config import load_cohort
from echo_wm_training.cohort_extraction_preview import compare_echo_completeness
from echo_wm_training.phase2_stage2_preflight import (
    prepare_phase2_eims_overlay, suppress_phase2_exam_policy,
    phase2_nonimage_readiness, run_phase2_stage2_preflight,
)


def _fixtures():
    baseline = pd.DataFrame([
        {"person_id": 1, "index_date": "2022-01-03",
         "lvef_expert": 55., "age": 45, "gender": "Female",
         "lv_end_diastolic_volume": None, "lv_end_systolic_volume": None},
        {"person_id": 2, "index_date": "2022-01-03",
         "lvef_expert": 65., "age": 55, "gender": "Male",
         "lv_end_diastolic_volume": None, "lv_end_systolic_volume": None},
        {"person_id": 3, "index_date": "2022-01-03",
         "lvef_expert": 30., "age": 65, "gender": "Female",
         "lv_end_diastolic_volume": 99., "lv_end_systolic_volume": None},
        {"person_id": 4, "index_date": "2022-01-03",
         "lvef_expert": 42., "age": 77, "gender": "Male",
         "lv_end_diastolic_volume": None, "lv_end_systolic_volume": None},
    ])
    candidates = []
    for pid, exam, edv, esv in [
        (1, "single_eims_only_candidate", 101., 40.),
        (2, "single_eims_other_source_review", 121., 50.),
        (3, "single_eims_only_candidate", 115., None),
        (4, "no_eims_tte", None, None),
    ]:
        row = {"person_id": pid, "index_date": "2022-01-03",
               "exam_status": exam}
        for metric, value in (("lv_end_diastolic_volume", edv),
                              ("lv_end_systolic_volume", esv)):
            row[metric] = value
            row[metric + "_status"] = (
                "biplane_candidate" if value is not None else "no_explicit_ml")
            row[metric + "_method_tier"] = (
                "biplane" if value is not None else None)
            row[metric + "_requires_exam_review"] = (
                exam == "single_eims_other_source_review")
        candidates.append(row)
    return baseline, pd.DataFrame(candidates)


def test_conservative_overlay_does_not_promote_same_day_other_source():
    base, candidates = _fixtures()
    allowed, summary = prepare_phase2_eims_overlay(base, candidates)
    values = allowed.set_index("person_id")
    assert values.loc[1, "lv_end_diastolic_volume"] == 101.
    assert values.loc[1, "lv_end_systolic_volume"] == 40.
    assert pd.isna(values.loc[2, "lv_end_diastolic_volume"])
    assert pd.isna(values.loc[2, "lv_end_systolic_volume"])
    assert values.loc[3, "lv_end_diastolic_volume"] == 115.
    assert pd.isna(values.loc[4, "lv_end_diastolic_volume"])
    assert summary.patient_days.tolist() == [2, 2]
    assert pd.isna(base.loc[0, "lv_end_diastolic_volume"])


def test_overlay_preserves_saved_value_even_when_candidate_differs():
    base, cand = _fixtures()
    overlay, _ = prepare_phase2_eims_overlay(base, cand)
    report, in_memory = compare_echo_completeness(
        load_cohort("echo"), base, overlay,
    )
    by_pid = in_memory.set_index("person_id")
    assert by_pid.loc[1, "lv_end_diastolic_volume"] == 101.
    assert pd.isna(by_pid.loc[2, "lv_end_diastolic_volume"])
    assert by_pid.loc[3, "lv_end_diastolic_volume"] == 99.
    assert by_pid.loc[1, "lv_end_systolic_volume"] == 40.
    assert report.loc[report.element.eq("lv_end_systolic_volume"),
                      "after"].iloc[0] == .25


def test_overlay_rejects_status_inconsistency_and_ambiguity():
    base, cand = _fixtures()
    bad = cand.copy()
    bad.loc[0, "exam_status"] = "provisional_acc_ord_pair"
    with pytest.raises(ValueError, match="Unrecognized"):
        prepare_phase2_eims_overlay(base, bad)

    bad = cand.copy()
    bad.loc[0, "lv_end_diastolic_volume_requires_exam_review"] = True
    with pytest.raises(ValueError, match="review flag"):
        prepare_phase2_eims_overlay(base, bad)

    bad = cand.copy()
    bad.loc[3, "lv_end_diastolic_volume"] = 99.
    bad.loc[3, "lv_end_diastolic_volume_status"] = "biplane_candidate"
    bad.loc[3, "lv_end_diastolic_volume_method_tier"] = "biplane"
    with pytest.raises(ValueError, match="ambiguous/non-EIMS"):
        prepare_phase2_eims_overlay(base, bad)

    bad = cand.copy()
    bad.loc[0, "lv_end_diastolic_volume_status"] = "no_explicit_ml"
    with pytest.raises(ValueError, match="valid method"):
        prepare_phase2_eims_overlay(base, bad)


def test_overlay_requires_exact_one_to_one_baseline_keys():
    base, cand = _fixtures()
    with pytest.raises(ValueError, match="unique matching"):
        prepare_phase2_eims_overlay(
            pd.concat([base, base.iloc[[0]]], ignore_index=True), cand)
    swapped = cand.copy()
    swapped.loc[0, "person_id"] = 5
    with pytest.raises(ValueError, match="not aligned"):
        prepare_phase2_eims_overlay(base, swapped)


def test_statuses_do_not_claim_images_signatures_or_wma():
    base, _ = _fixtures()
    status = phase2_nonimage_readiness(base, expected_n=4)
    by_check = status.set_index("check").status
    assert by_check["saved_cohort_cardinality"] == "CHECK_OK"
    assert by_check["expert_lvef_numeric_source"] == "CHECK_OK"
    assert by_check["adult_age"] == "CHECK_OK"
    assert by_check["sex_recorded"] == "CHECK_OK"
    assert by_check["signed_model_specific_exceptions_and_EIMS_policy"] == \
        "AWAIT_SIGNED_CLINICAL_DECISION"
    assert by_check["cohort_rebuild_and_validation_scoring"] == \
        "NOT_AUTHORIZED_BY_PREFLIGHT"
    missing = base.copy()
    missing.loc[0, "lvef_expert"] = None
    assert phase2_nonimage_readiness(missing, expected_n=4).set_index(
        "check").loc["expert_lvef_numeric_source", "status"] == "REVIEW_IN_MCP"


def test_exam_policy_disclosure_guard():
    summary = pd.DataFrame([
        {"exam_policy": "selected", "patient_days": 2},
        {"exam_policy": "held", "patient_days": 18},
    ])
    result = suppress_phase2_exam_policy(summary, small_cell=11)
    assert (result.patient_days == "suppressed").all()
    assert suppress_phase2_exam_policy(summary, small_cell=2).patient_days.tolist() \
        == ["2", "18"]


def test_runner_is_read_only_and_keeps_private_analysis_unprinted(monkeypatch):
    import echo_wm_training.phase2_stage2_preflight as m

    base, cand = _fixtures()

    class ReadOnly:
        def read_table(self, table):
            assert table == "echo_analytic"
            return base.copy()

        def write_table(self, *_args, **_kwargs):
            raise AssertionError("Preflight must never persist cohort")

        def save_view(self, *_args, **_kwargs):
            raise AssertionError("Preflight must never save a view")

    def previews(eng, study):
        return cand, None

    monkeypatch.setattr(m, "run_eims_first_extraction_preview", previews)
    private, safe, exam, checklist = run_phase2_stage2_preflight(
        ReadOnly(), {"study_id": "CA-AGENTS-VAL-PHASE2", "small_cell": 11},
    )
    assert len(private) == 4
    assert (exam.patient_days == "suppressed").all()
    assert safe.loc[safe.element.eq("lv_end_systolic_volume"),
                    "status"].iloc[0] == "SUPPRESSED"
    assert "NOT_AUTHORIZED_BY_PREFLIGHT" in set(checklist.status)
