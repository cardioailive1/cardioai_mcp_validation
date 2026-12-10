"""Synthetic-only schema mapping tests; signed clinical rules are not duplicated."""
import pandas as pd
import pytest

from echo_wm_training.section5_source_adapter import (
    adapt_source_records_for_signed_exam_match,
)


def _rows():
    cols = [
        "person_id", "index_date", "echo_test_fpk", "exam_datetime",
        "test_description", "test_row_source_id", "accession_number",
    ]
    return pd.DataFrame([
        [42, "2022-05-12", "EP1", "2022-05-12 12:35:00",
         "Transthoracic echo", "47918", "ABC"],
        [42, "2022-05-12", "EI1", "2022-05-12 12:35:24",
         "TTE complete", "12315", "XYZ"],
        [43, "2022-05-13", "EP2", "2022-05-13 10:01:00",
         "TTE", "47918", "DEF"],
        [43, "2022-05-13", "EI2", "2022-05-13 10:01:47",
         "TTE", "12315", "GHI"],
        [44, "2022-05-14", "EP3", "2022-05-14 13:00:00",
         "TTE", "47918", "JKL"],
        [44, "2022-05-14", "EI3", "2022-05-14 13:00:02",
         "TTE", "12315", "MNO"],
        [44, "2022-05-14", "OT3", "2022-05-14 13:10:00",
         "TTE", "99999", "PQR"],
    ], columns=cols)


def test_renames_only_and_preserves_raw_exam_type_without_matching():
    src = _rows()
    epic, eims = adapt_source_records_for_signed_exam_match(src)
    assert epic.columns.tolist() == [
        "patient_id", "record_id", "exam_date", "exam_type", "performed_ts"
    ]
    assert eims.columns.tolist() == [
        "patient_id", "record_id", "exam_date", "exam_type", "eims_ts"
    ]
    assert epic.patient_id.tolist() == [42, 43]
    assert eims.record_id.tolist() == ["EI1", "EI2"]
    assert epic.exam_type.iloc[0] == "Transthoracic echo"
    assert eims.exam_type.iloc[0] == "TTE complete"
    assert epic.performed_ts.iloc[0] == pd.Timestamp("2022-05-12 12:35:00")
    assert not {"lvef", "status", "matched"} & set(epic.columns)
    assert not {"lvef", "status", "matched"} & set(eims.columns)
    assert "exam_datetime" in src.columns  # caller's raw record frame unchanged


def test_competing_same_day_other_source_withholds_both_feeds():
    epic, eims = adapt_source_records_for_signed_exam_match(_rows())
    assert 44 not in epic.patient_id.tolist()
    assert 44 not in eims.patient_id.tolist()


def test_duplicate_source_record_rejected():
    src = _rows()
    src = pd.concat([src, src.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="Repeated source test identity"):
        adapt_source_records_for_signed_exam_match(src)


def test_bad_performed_date_rejected():
    src = _rows()
    src.loc[0, "exam_datetime"] = "2022-05-15 12:35:00"
    with pytest.raises(ValueError, match="disagrees with index_date"):
        adapt_source_records_for_signed_exam_match(src)


def test_missing_source_provenance_rejected():
    src = _rows()
    src.loc[0, "test_row_source_id"] = None
    with pytest.raises(ValueError, match="Missing source test identity"):
        adapt_source_records_for_signed_exam_match(src)
