"""Synthetic-only tests: EIMS diagnostic contains no patient-level output or writes."""
import pandas as pd
import pytest

from echo_wm_training.phase2_eims_diagnostics import diagnose_phase2_eims_overlay
from echo_wm_training.phase2_versioned_cohort import (
    prepare_versioned_echo_cohort, preview_versioned_echo_cohort,
)


def _input():
    rows = [
        # person, exam status, saved LVEDV, saved LVESV, raw LVEDV, raw LVESV
        (1, "single_eims_only_candidate", None, None, 100., 42.),
        (2, "single_eims_other_source_review", None, None, 101., 43.),
        (3, "single_eims_other_source_review", 88., None, 102., 44.),
        (4, "single_eims_only_candidate", 90., None, 103., None),
        (5, "no_eims_tte", None, None, None, None),
        (6, "single_eims_only_candidate", None, None, None, None),
    ]
    baseline = []
    candidates = []
    for pid, status, saved_edv, saved_esv, edv, esv in rows:
        baseline.append({
            "person_id": pid, "index_date": "2022-01-03",
            "lv_end_diastolic_volume": saved_edv,
            "lv_end_systolic_volume": saved_esv,
            "lvef_expert": 55., "age": 50, "gender": "Female",
        })
        row = {
            "person_id": pid, "index_date": "2022-01-03",
            "exam_status": status,
        }
        for metric, val in (
            ("lv_end_diastolic_volume", edv),
            ("lv_end_systolic_volume", esv),
        ):
            row[metric] = val
            row[metric + "_status"] = (
                "biplane_candidate" if val is not None else "no_explicit_ml"
            )
            row[metric + "_method_tier"] = "biplane" if val is not None else None
            row[metric + "_requires_exam_review"] = (
                status == "single_eims_other_source_review"
            )
        candidates.append(row)
    return pd.DataFrame(baseline), pd.DataFrame(candidates)


def test_funnel_partitions_each_metric_and_tracks_actual_fills():
    baseline, candidates = _input()
    result = diagnose_phase2_eims_overlay(baseline, candidates, small_cell=11)
    rows = result.private_funnel.set_index("metric")
    edv = rows.loc["lv_end_diastolic_volume"]
    esv = rows.loc["lv_end_systolic_volume"]
    assert edv.cohort_days == 6
    assert edv.numeric_candidate_any_source == 4
    assert edv.no_numeric_candidate == 2
    assert edv.other_source_review_missing == 1
    assert edv.other_source_review_saved == 1
    assert edv.eligible_candidate_saved == 1
    assert edv.new_fills == 1
    assert edv.saved_present_before == 2
    assert edv.present_after_provisional_overlay == 3
    assert edv.remaining_missing_after == 3
    assert esv.no_numeric_candidate == 3
    assert esv.other_source_review_missing == 2
    assert esv.other_source_review_saved == 0
    assert esv.eligible_candidate_saved == 0
    assert esv.new_fills == 1
    assert esv.saved_present_before == 0
    assert esv.present_after_provisional_overlay == 1
    assert result.private_exam_status.patient_days.sum() == 6
    assert set(result.private_method_status.columns) == {
        "metric", "candidate_status", "patient_days",
    }


def test_safe_summary_suppresses_complementary_counts_as_one_group():
    baseline, candidates = _input()
    result = diagnose_phase2_eims_overlay(baseline, candidates, small_cell=3)
    safe = result.safe_funnel
    assert (safe.status == "SUPPRESSED").all()
    assert (safe.drop(columns=["metric", "status"]) == "suppressed").all().all()
    assert "person_id" not in safe.columns
    assert "index_date" not in safe.columns
    assert "echo_test_fpk" not in safe.columns


def test_safe_summary_can_show_only_wholly_disclosable_partitions():
    baseline, candidates = _input()
    result = diagnose_phase2_eims_overlay(baseline, candidates, small_cell=1)
    safe = result.safe_funnel.set_index("metric")
    assert safe.loc["lv_end_diastolic_volume", "new_fills"] == 1
    assert safe.loc["lv_end_diastolic_volume", "no_numeric_candidate"] == 2
    assert (safe.status == "DISCLOSURE_REVIEW").all()


def test_diagnostics_are_independent_of_candidate_row_order_and_do_not_mutate():
    baseline, candidates = _input()
    old_base, old_candidates = baseline.copy(deep=True), candidates.copy(deep=True)
    a = diagnose_phase2_eims_overlay(baseline, candidates, small_cell=4)
    reversed_candidates = candidates.iloc[::-1].reset_index(drop=True)
    b = diagnose_phase2_eims_overlay(baseline, reversed_candidates, small_cell=4)
    pd.testing.assert_frame_equal(a.private_funnel, b.private_funnel)
    pd.testing.assert_frame_equal(old_base, baseline)
    pd.testing.assert_frame_equal(old_candidates, candidates)


def test_bad_source_keys_or_review_flags_fail_closed():
    baseline, candidates = _input()
    candidates.loc[0, "person_id"] = 77
    with pytest.raises(ValueError, match="not aligned"):
        diagnose_phase2_eims_overlay(baseline, candidates)
    baseline, candidates = _input()
    candidates.loc[1, "lv_end_diastolic_volume_requires_exam_review"] = False
    with pytest.raises(ValueError, match="review flag"):
        diagnose_phase2_eims_overlay(baseline, candidates)


def test_diagnostic_is_attached_to_versioned_preview():
    baseline, candidates = _input()
    result = prepare_versioned_echo_cohort(
        baseline, candidates, expected_n=6, small_cell=11,
    )
    assert (result.eims_diagnostics.safe_funnel.status == "SUPPRESSED").all()
    assert result.eims_diagnostics.private_funnel.loc[
        0, "new_fills",
    ] == 1


def test_end_to_end_diagnostic_is_read_only(monkeypatch):
    baseline, candidates = _input()

    class ReadOnlyEngine:
        def read_table(self, name):
            assert name == "echo_analytic"
            return baseline.copy(deep=True)

        def write_table(self, *_args, **_kwargs):
            raise AssertionError("EIMS diagnostic must never write")

        def write_table_new(self, *_args, **_kwargs):
            raise AssertionError("EIMS diagnostic must never create a cohort")

        def save_view(self, *_args, **_kwargs):
            raise AssertionError("EIMS diagnostic must never save a view")

    import echo_wm_training.phase2_versioned_cohort as module
    monkeypatch.setattr(module, "run_eims_first_extraction_preview",
                        lambda _engine, _study: (candidates, None))
    study = {"study_id": "CA-AGENTS-VAL-PHASE2", "small_cell": 11}
    preview = preview_versioned_echo_cohort(ReadOnlyEngine(), study, expected_n=6)
    assert len(preview.eims_diagnostics.private_funnel) == 2
