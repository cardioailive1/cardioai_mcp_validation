"""Synthetic-only tests: signed EIMS cross-source timestamp consistency."""
from types import SimpleNamespace

import pandas as pd
import pytest

from echo_wm_training.eims_timestamp_consistency import (
    diagnose_eims_timestamp_consistency, run_eims_timestamp_consistency,
)


def _sample():
    specs = [
        # pid, EIMS time, other time, other source, competing
        (1, "10:00:00", "10:00:00", "47918", False),
        (2, "10:00:00", "10:00:40", "47918", False),
        (3, "10:00:45", "10:00:00", "47918", False),
        (4, "10:00:45", "10:07:00", "47918", False),
        (5, "10:00:00", None, "47918", False),
        (6, "10:00:00", "10:00:30", "47918", True),
        (7, "10:00:00.500000", "10:00:01.250000", None, False),
        (8, "10:05:00", "09:40:00", "47918", False),
    ]
    date = "2022-01-03"
    pairs, days = [], []
    for pid, first, second, source, competing in specs:
        pairs.append({
            "person_id": pid, "index_date": date,
            "eims_fpk": "E" + str(pid), "other_fpk": "P" + str(pid),
            "other_source_id": source,
            "eims_datetime": date + " " + first,
            "other_datetime": None if second is None else date + " " + second,
            "eims_test_description": " Transthoracic  Echo " if pid == 1 else "TTE",
            "other_test_description": "transthoracic echo" if pid == 1 else (
                None if pid == 5 else "TTE DIFFERENT"
            ),
            "eims_accession": "E" + str(pid),
            "other_accession": "P" + str(pid),
            "eims_order": "OE" + str(pid),
            "other_order": "OP" + str(pid),
            "competing_records": competing,
        })
        days.append({
            "person_id": pid, "index_date": date,
            "lv_end_diastolic_volume_withheld_missing": pid in (1, 2, 3, 6, 7),
            "lv_end_systolic_volume_withheld_missing": pid in (1, 3, 4),
        })
    sequences = pd.DataFrame([
        {"person_id": 9, "index_date": date, "source_id": "12315",
         "first_fpk": "A", "second_fpk": "B",
         "gap_seconds": 900, "time_bin": "within_30_minutes"},
        {"person_id": 10, "index_date": date, "source_id": "47918",
         "first_fpk": "C", "second_fpk": "D",
         "gap_seconds": 0, "time_bin": "same_timestamp"},
    ])
    return SimpleNamespace(
        private_pairs=pd.DataFrame(pairs),
        private_days=pd.DataFrame(days),
        private_same_source_sequences=sequences,
    )


def test_signed_offsets_preserve_direction_and_exclude_competing_pairs():
    timing = _sample()
    result = diagnose_eims_timestamp_consistency(timing, small_cell=1)
    frame = result.private_pairs.set_index("person_id")
    assert 6 not in frame.index
    assert frame.loc[1, "signed_other_minus_eims_seconds"] == 0
    assert frame.loc[2, "signed_other_minus_eims_seconds"] == 40
    assert frame.loc[3, "signed_other_minus_eims_seconds"] == -45
    assert frame.loc[4, "signed_other_minus_eims_seconds"] == 375
    assert pd.isna(frame.loc[5, "signed_other_minus_eims_seconds"])
    assert frame.loc[7, "signed_other_minus_eims_seconds"] == .75
    assert frame.loc[8, "signed_other_minus_eims_seconds"] == -1500
    assert frame.loc[2, "orientation"] == "other_later_within_60s"
    assert frame.loc[3, "orientation"] == "other_earlier_within_60s"
    assert frame.loc[8, "orientation"] == "other_earlier_over_5m"
    assert result.private_signed_offsets.patient_days.sum() == 7


def test_minute_boundary_patterns_are_not_assumed_clock_rounding():
    output = diagnose_eims_timestamp_consistency(_sample(), small_cell=1)
    frame = output.private_pairs.set_index("person_id")
    assert frame.loc[1, "minute_boundary_pattern"] == "both_on_minute"
    assert frame.loc[2, "minute_boundary_pattern"] == "eims_on_minute_only"
    assert frame.loc[3, "minute_boundary_pattern"] == "other_on_minute_only"
    assert frame.loc[7, "minute_boundary_pattern"] == "neither_on_minute"
    assert frame.loc[5, "minute_boundary_pattern"] == "timestamp_missing"
    assert output.private_minute_boundaries.patient_days.sum() == 7


def test_normalized_descriptions_and_unmatched_source_identifiers():
    result = diagnose_eims_timestamp_consistency(_sample(), small_cell=1)
    records = result.private_pairs.set_index("person_id")
    assert records.loc[1, "description_agreement"] == "same_normalized_description"
    assert records.loc[2, "description_agreement"] == "different_descriptions"
    assert records.loc[5, "description_agreement"] == "description_missing"
    assert records.loc[1, "accession_relation"] == "different_populated"
    assert records.loc[1, "order_relation"] == "different_populated"
    assert result.private_descriptions.patient_days.sum() == 7
    assert result.private_source_provenance.patient_days.sum() == 7
    assert "unknown" in result.private_source_provenance.other_source_id.tolist()


def test_same_source_repeat_sequences_keep_record_transition_denominator():
    result = diagnose_eims_timestamp_consistency(_sample(), small_cell=1)
    assert len(result.private_repeat_sequences) == 2
    assert result.private_repeat_gaps.record_transitions.sum() == 2
    assert result.private_repeat_gaps.loc[
        result.private_repeat_gaps.time_bin.eq("same_timestamp"),
        "record_transitions",
    ].iloc[0] == 1
    assert "patient_days" not in result.private_repeat_gaps


def test_withheld_volume_breakdown_is_aligned_only_to_unique_pairs():
    result = diagnose_eims_timestamp_consistency(_sample(), small_cell=1)
    edv = result.private_volume_by_orientation.loc[
        result.private_volume_by_orientation.metric.eq("lv_end_diastolic_volume")
    ]
    esv = result.private_volume_by_orientation.loc[
        result.private_volume_by_orientation.metric.eq("lv_end_systolic_volume")
    ]
    assert edv.patient_days.sum() == 4  # competing case 6 excluded
    assert esv.patient_days.sum() == 3


def test_suppression_and_cumulative_review_gate():
    timing = _sample()
    result = diagnose_eims_timestamp_consistency(timing, small_cell=11)
    assert (result.safe_proximity.patient_days == "suppressed").all()
    assert (result.safe_proximity.status == "SUPPRESSED").all()
    disclosed = diagnose_eims_timestamp_consistency(timing, small_cell=1)
    assert set(disclosed.safe_proximity.patient_days) == {"4", "3"}
    assert (disclosed.safe_proximity.status == "DISCLOSURE_REVIEW_REQUIRED").all()
    assert not {"person_id", "eims_fpk", "index_date"} & set(disclosed.safe_proximity)


def test_duplicates_conflicting_rows_and_missing_volume_flags_fail_closed():
    timing = _sample()
    timing.private_pairs = pd.concat(
        [timing.private_pairs, timing.private_pairs.iloc[[0]]], ignore_index=True,
    )
    with pytest.raises(ValueError, match="not unique"):
        diagnose_eims_timestamp_consistency(timing)
    timing = _sample()
    timing.private_days = timing.private_days.drop(
        columns=["lv_end_systolic_volume_withheld_missing"]
    )
    with pytest.raises(ValueError, match="withheld-volume"):
        diagnose_eims_timestamp_consistency(timing)


def test_diagnostic_does_not_mutate_source_frames_or_reorder_counts():
    timing = _sample()
    before = (timing.private_pairs.copy(deep=True),
              timing.private_days.copy(deep=True),
              timing.private_same_source_sequences.copy(deep=True))
    first = diagnose_eims_timestamp_consistency(timing, small_cell=1)
    pd.testing.assert_frame_equal(timing.private_pairs, before[0])
    pd.testing.assert_frame_equal(timing.private_days, before[1])
    pd.testing.assert_frame_equal(timing.private_same_source_sequences, before[2])
    shuffled = SimpleNamespace(
        private_pairs=before[0].iloc[::-1].reset_index(drop=True),
        private_days=before[1].iloc[::-1].reset_index(drop=True),
        private_same_source_sequences=before[2].iloc[::-1].reset_index(drop=True),
    )
    second = diagnose_eims_timestamp_consistency(shuffled, small_cell=1)
    pd.testing.assert_frame_equal(first.private_signed_offsets, second.private_signed_offsets)
    pd.testing.assert_frame_equal(first.private_descriptions, second.private_descriptions)


def test_runner_only_calls_existing_read_only_timing_diagnostic(monkeypatch):
    import echo_wm_training.eims_timestamp_consistency as module
    timing = _sample()
    fake_engine = object()
    study = {"small_cell": 11}
    observed = []
    def stub(engine, cfg, *, small_cell):
        observed.append((engine, cfg, small_cell))
        return timing
    monkeypatch.setattr(module, "run_eims_timing_encounter_diagnostic", stub)
    result = run_eims_timestamp_consistency(fake_engine, study)
    assert observed == [(fake_engine, study, 11)]
    assert len(result.private_pairs) == 7
