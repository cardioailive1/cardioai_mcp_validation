"""Synthetic safety tests for the unsigned Mayo clinical-decision packet."""
from types import SimpleNamespace

import pandas as pd
import pytest

from echo_wm_training.eims_mayo_review_packet import (
    prepare_mayo_echo_review_packet, run_mayo_echo_review_packet,
)


def _crosswalk():
    date = "2022-01-03"
    specs = [
        (1, "single_eims_other_source_review",
         "PROVISIONAL_ADJUDICATION_CANDIDATE", None, 100., None, 42.),
        (2, "single_eims_other_source_review",
         "TIMESTAMP_NOT_MINUTE_TRUNCATION", 120., 130., None, 49.),
        (3, "single_eims_only_candidate", "NOT_CROSS_SOURCE_REVIEW",
         None, 101., None, 44.),
    ]
    records = []
    for pid, exam_status, review_status, saved_edv, staged_edv, saved_esv, staged_esv in specs:
        records.append({
            "person_id": pid, "index_date": date,
            "exam_status": exam_status, "review_status": review_status,
            "eims_echo_test_fpk": f"E{pid}",
            "eims_fpk": f"E{pid}" if pid != 3 else None,
            "other_fpk": f"P{pid}" if pid != 3 else None,
            "other_source_id": "47918" if pid != 3 else None,
            "eims_datetime": f"{date} 10:00:49" if pid != 3 else None,
            "other_datetime": f"{date} 10:00:00" if pid != 3 else None,
            "eims_test_description": "TTE" if pid != 3 else None,
            "other_test_description": "Echo" if pid != 3 else None,
            "pair_scope": "unique" if pid != 3 else "none",
            "lv_end_diastolic_volume_saved": saved_edv,
            "lv_end_diastolic_volume_staged": staged_edv,
            "lv_end_systolic_volume_saved": saved_esv,
            "lv_end_systolic_volume_staged": staged_esv,
        })
    impact = pd.DataFrame([
        {
            "metric": "lv_end_diastolic_volume", "cohort_days": 3,
            "saved_present": 1, "conservative_new_fills": 1,
            "additional_candidate_fills": 1, "conservative_after": 2,
            "provisional_after": 3,
        },
        {
            "metric": "lv_end_systolic_volume", "cohort_days": 3,
            "saved_present": 0, "conservative_new_fills": 1,
            "additional_candidate_fills": 1, "conservative_after": 1,
            "provisional_after": 2,
        },
    ])
    elements = ["lv_end_diastolic_volume", "lv_end_systolic_volume"] + [
        f"other_element_{i}" for i in range(25)
    ]
    safe = pd.DataFrame([
        {"element": element, "status": "SUPPRESSED"}
        for element in elements
    ])
    binary = pd.DataFrame([
        {"disposition": name, "patient_days": "suppressed", "status": "SUPPRESSED"}
        for name in ("provisional_adjudication_candidate", "not_provisionally_matched")
    ])
    return SimpleNamespace(
        private_review=pd.DataFrame(records),
        private_volume_impact=impact,
        safe_candidate_summary=binary,
        safe_completeness=safe,
    )


def test_review_queue_contains_cases_but_no_clinical_values_or_assumed_approval():
    source = _crosswalk()
    packet = prepare_mayo_echo_review_packet(source)
    queue = packet.private_adjudication_queue.set_index("person_id")
    assert set(queue.index) == {1, 2}
    assert queue.loc[1, "screening_disposition"] == "PROVISIONAL_ADJUDICATION_CANDIDATE"
    assert queue.loc[2, "screening_disposition"] == "TIMESTAMP_NOT_MINUTE_TRUNCATION"
    assert bool(queue.loc[1, "lv_end_diastolic_volume_would_fill_missing"])
    assert not bool(queue.loc[2, "lv_end_diastolic_volume_would_fill_missing"])
    assert bool(queue.loc[2, "lv_end_systolic_volume_would_fill_missing"])
    assert not {"lv_end_diastolic_volume_saved",
                "lv_end_diastolic_volume_staged",
                "lv_end_systolic_volume_saved",
                "lv_end_systolic_volume_staged"} & set(queue)
    for col in ("clinical_disposition", "accepted_exam_fpk",
                "dicom_study_uid_verified", "clinical_reviewer",
                "review_date", "adjudication_rationale"):
        assert queue[col].isna().all()


def test_decision_brief_is_unsigned_and_contains_no_patient_level_values():
    source = _crosswalk()
    packet = prepare_mayo_echo_review_packet(source)
    brief = packet.decision_brief_draft
    assert "NOT APPROVED" in brief
    assert "StudyInstanceUID" in brief
    assert "Repeat acquisition" in brief or "repeated acquisition" in brief
    assert "PENDING" in brief
    assert "person_id" not in brief
    assert "2022-01-03" not in brief
    assert "47918" in brief or "Epic" in brief
    assert packet.release_status == "NOT_CLEARED_FOR_EXTERNAL_DISTRIBUTION"


def test_private_summaries_do_not_get_copied_into_draft():
    packet = prepare_mayo_echo_review_packet(_crosswalk())
    assert packet.private_volume_impact.additional_candidate_fills.tolist() == [1, 1]
    assert packet.private_dispositions.patient_days.sum() == 3
    assert packet.safe_candidate_summary.status.eq("SUPPRESSED").all()
    assert "additional_candidate_fills" not in packet.decision_brief_draft
    assert packet.safe_completeness.status.eq("SUPPRESSED").all()


def test_packet_does_not_mutate_crosswalk():
    source = _crosswalk()
    originals = [
        source.private_review.copy(deep=True),
        source.private_volume_impact.copy(deep=True),
        source.safe_candidate_summary.copy(deep=True),
        source.safe_completeness.copy(deep=True),
    ]
    prepare_mayo_echo_review_packet(source)
    for original, actual in zip(
        originals, (source.private_review, source.private_volume_impact,
                    source.safe_candidate_summary, source.safe_completeness)
    ):
        pd.testing.assert_frame_equal(original, actual)


def test_misaligned_or_duplicate_cohort_rows_fail_closed():
    source = _crosswalk()
    source.private_review.loc[1, "person_id"] = 1
    with pytest.raises(ValueError, match="identity"):
        prepare_mayo_echo_review_packet(source)
    source = _crosswalk()
    source.private_volume_impact.loc[0, "cohort_days"] = 100
    with pytest.raises(ValueError, match="denominator"):
        prepare_mayo_echo_review_packet(source)


def test_bad_impact_equation_or_unscreened_public_table_fail_closed():
    source = _crosswalk()
    source.private_volume_impact.loc[0, "provisional_after"] = 2
    with pytest.raises(ValueError, match="impact"):
        prepare_mayo_echo_review_packet(source)
    source = _crosswalk()
    source.safe_candidate_summary.loc[0, "status"] = "PASS"
    with pytest.raises(ValueError, match="screened"):
        prepare_mayo_echo_review_packet(source)
    source = _crosswalk()
    source.safe_completeness = source.safe_completeness.iloc[:-1]
    with pytest.raises(ValueError, match="screened"):
        prepare_mayo_echo_review_packet(source)


def test_suppressed_tables_cannot_leak_visible_values():
    source = _crosswalk()
    source.safe_candidate_summary.loc[0, "patient_days"] = "3"
    with pytest.raises(ValueError, match="Suppressed candidate"):
        prepare_mayo_echo_review_packet(source)

    source = _crosswalk()
    source.safe_completeness["after_pct"] = None
    source.safe_completeness.loc[0, "after_pct"] = 60.2
    with pytest.raises(ValueError, match="Suppressed completeness"):
        prepare_mayo_echo_review_packet(source)


def test_missing_review_status_is_rejected():
    source = _crosswalk()
    source.private_review.loc[0, "review_status"] = None
    with pytest.raises(ValueError, match="screened"):
        prepare_mayo_echo_review_packet(source)


def test_runner_delegates_only_to_existing_read_only_crosswalk(monkeypatch):
    import echo_wm_training.eims_mayo_review_packet as module
    source = _crosswalk()
    received = []
    engine = object()
    study = {"study_id": "CA-AGENTS-VAL-PHASE2"}
    def fake_crosswalk(eng, cfg):
        received.append((eng, cfg))
        return source
    monkeypatch.setattr(module, "run_provisional_echo_crosswalk", fake_crosswalk)
    packet = run_mayo_echo_review_packet(engine, study)
    assert received == [(engine, study)]
    assert len(packet.private_adjudication_queue) == 2
