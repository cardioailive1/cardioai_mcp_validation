"""Synthetic tests for read-only Echo timing, encounter and repeat diagnostics."""
import pandas as pd
import pytest

from cardioai_mcp.config import load_study
from echo_wm_training.eims_timing_encounter_diagnostic import (
    diagnose_eims_timing_encounters, discover_echo_encounter_field,
    eims_timing_encounter_rows_sql, run_eims_timing_encounter_diagnostic,
)


def _data():
    base, cand, tests = [], [], []
    date = "2022-01-03"
    def person(pid, status, fpk=None, edv=None, esv=None):
        base.append({
            "person_id": pid, "index_date": date,
            "lv_end_diastolic_volume": None,
            "lv_end_systolic_volume": None,
        })
        row = {
            "person_id": pid, "index_date": date,
            "exam_status": status, "eims_echo_test_fpk": fpk,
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
        cand.append(row)
    def test(pid, fpk, source, time, enc=None, acc=None, order=None):
        tests.append({
            "person_id": pid, "index_date": date, "echo_test_fpk": fpk,
            "test_row_source_id": source,
            "exam_datetime": None if time is None else f"{date} {time}",
            "encounter_number": enc, "accession_number": acc,
            "order_proc_id": order,
            "test_description": "Transthoracic echocardiogram",
        })

    person(1, "single_eims_other_source_review", "E1", 101., 40.)
    test(1, "E1", "12315", "10:00:00", "EN1", "EIMS-A", "EIMS-O")
    test(1, "P1", "47918", "10:01:20", "EN1", "EPIC-A", "EPIC-O")

    person(2, "multiple_eims_tests_review")
    test(2, "E2A", "12315", "09:00:00", "EN2")
    test(2, "E2B", "12315", "09:25:00", "EN2")
    test(2, "P2", "47918", "09:01:00", "EN2")

    person(3, "no_eims_tte")
    test(3, "P3A", "47918", "08:00:00", "EN3")
    test(3, "P3B", "47918", "08:20:00", "EN3")

    person(4, "single_eims_other_source_review", "E4", 105., 42.)
    test(4, "E4", "12315", "10:00:00")
    test(4, "O4A", "90001", "10:00:00")
    test(4, "O4B", "90002", "10:00:00")

    person(5, "single_eims_only_candidate", "E5", 100., 40.)
    test(5, "E5", "12315", "11:00:00")

    person(6, "no_conventional_tte")

    person(7, "single_eims_other_source_review", "E7", 100., 40.)
    test(7, "E7", "12315", "08:00:00", "EN7-A")
    test(7, "P7", "47918", "11:00:00", "EN7-B")

    person(8, "single_eims_other_source_review", "E8", 100., 40.)
    test(8, "E8", "12315", None)
    test(8, "P8", "47918", "13:00:00")

    person(9, "no_eims_tte")
    test(9, "U9", None, "09:00:00")

    return pd.DataFrame(base), pd.DataFrame(cand), pd.DataFrame(tests)


def test_timing_encounter_and_repeats_are_not_exam_matches():
    base, stage, tests = _data()
    result = diagnose_eims_timing_encounters(
        base, stage, tests, encounter_field_status="PRESENT_SEMANTICS_UNVERIFIED",
        small_cell=1,
    )
    days = result.private_days.set_index("person_id")
    assert len(days) == 9
    assert days.loc[1, "time_bin"] == "within_5_minutes"
    assert days.loc[1, "encounter_relation"] == "same_encounter_value"
    assert days.loc[7, "time_bin"] == "over_2_hours"
    assert days.loc[7, "encounter_relation"] == "different_encounter_values"
    assert days.loc[8, "time_bin"] == "timestamp_missing"
    assert days.loc[4, "time_bin"] == "competing_records"
    assert days.loc[5, "time_bin"] == "not_applicable"
    assert days.loc[2, "repeat_eims"]
    assert days.loc[3, "repeat_other_source"]
    assert not days.loc[4, "repeat_other_source"]  # distinct other sources!
    assert days.loc[9, "repeat_status"] == "source_unknown"
    assert len(result.private_same_source_sequences) == 2
    assert result.private_timing.patient_days.sum() == 9
    assert result.private_encounters.patient_days.sum() == 9
    assert result.private_repeats.patient_days.sum() == 9


def test_source_identifiers_do_not_automatically_exclude_same_encounter():
    base, stage, tests = _data()
    result = diagnose_eims_timing_encounters(
        base, stage, tests, encounter_field_status="PRESENT_SEMANTICS_UNVERIFIED",
        small_cell=1,
    )
    pair = result.private_pairs.loc[result.private_pairs.person_id.eq(1)].iloc[0]
    assert pair.eims_accession != pair.other_accession
    assert pair.eims_order != pair.other_order
    assert pair.encounter_relation == "same_encounter_value"
    assert pair.gap_seconds == 80
    assert not bool(pair.competing_records)
    assert result.private_days.loc[
        result.private_days.person_id.eq(1),
        "lv_end_diastolic_volume_withheld_missing",
    ].iloc[0]  # Still withheld; no changes to overlay


def test_source_repeat_is_record_level_not_independent_other_source_types():
    base, stage, tests = _data()
    result = diagnose_eims_timing_encounters(
        base, stage, tests, encounter_field_status="PRESENT_SEMANTICS_UNVERIFIED",
        small_cell=1,
    )
    sequence = result.private_same_source_sequences.set_index("person_id")
    assert sequence.loc[2, "source_id"] == "12315"
    assert sequence.loc[2, "gap_seconds"] == 1500
    assert sequence.loc[3, "source_id"] == "47918"
    assert sequence.loc[3, "gap_seconds"] == 1200
    assert result.private_pairs.loc[
        result.private_pairs.person_id.eq(2), "competing_records",
    ].all()


def test_absent_encounter_field_is_not_guessed_or_interpreted():
    base, stage, tests = _data()
    tests["encounter_number"] = None
    result = diagnose_eims_timing_encounters(
        base, stage, tests, encounter_field_status="ENCOUNTER_NOT_IN_ECHO_TEST",
        small_cell=1,
    )
    assert result.private_days.set_index("person_id").loc[
        1, "encounter_relation",
    ] == "field_unavailable"
    bad = tests.copy()
    bad.loc[0, "encounter_number"] = "UNVERIFIED"
    with pytest.raises(ValueError, match="metadata verification"):
        diagnose_eims_timing_encounters(base, stage, bad)


def test_reject_changed_topology_and_conflicting_fpk_provenance():
    base, stage, tests = _data()
    invalid = stage.copy()
    invalid.loc[0, "eims_echo_test_fpk"] = "WRONG"
    with pytest.raises(ValueError, match="FPK mismatch"):
        diagnose_eims_timing_encounters(
            base, invalid, tests, encounter_field_status="PRESENT_SEMANTICS_UNVERIFIED",
        )
    extra = tests.iloc[[0]].copy()
    extra["test_row_source_id"] = "47918"
    with pytest.raises(ValueError, match="Contradictory"):
        diagnose_eims_timing_encounters(
            base, stage, pd.concat([tests, extra], ignore_index=True),
            encounter_field_status="PRESENT_SEMANTICS_UNVERIFIED",
        )


def test_row_order_duplicates_do_not_affect_diagnostic():
    base, stage, tests = _data()
    first = diagnose_eims_timing_encounters(
        base, stage, tests, encounter_field_status="PRESENT_SEMANTICS_UNVERIFIED",
        small_cell=1,
    )
    reordered = pd.concat([tests.iloc[::-1], tests.iloc[[0]]], ignore_index=True)
    second = diagnose_eims_timing_encounters(
        base.iloc[::-1], stage.iloc[::-1], reordered,
        encounter_field_status="PRESENT_SEMANTICS_UNVERIFIED", small_cell=1,
    )
    pd.testing.assert_frame_equal(
        first.private_timing, second.private_timing,
    )
    pd.testing.assert_frame_equal(
        first.private_encounters, second.private_encounters,
    )


def test_public_outputs_jointly_suppress_small_cells():
    base, stage, tests = _data()
    result = diagnose_eims_timing_encounters(
        base, stage, tests, encounter_field_status="PRESENT_SEMANTICS_UNVERIFIED",
        small_cell=11,
    )
    for table in (result.safe_timing, result.safe_encounters, result.safe_repeats):
        assert set(table.patient_days) == {"suppressed"}
        assert table.status.eq("SUPPRESSED").all()
        assert "person_id" not in table
        assert "echo_test_fpk" not in table


def test_schema_probe_and_sql_only_use_confirmed_encounter_column():
    study = load_study()
    class Field:
        def __init__(self, name):
            self.name = name
    class Client:
        def __init__(self, names):
            self.names = names
        def get_table(self, _name):
            return type("T", (), {"schema": [Field(n) for n in self.names]})()
    class Engine:
        client = Client(["ECHO_TEST_FPK", "ENCOUNTER_NUMBER"])
        def render(self, sql):
            return sql
    col, status = discover_echo_encounter_field(Engine(), study)
    assert col == "ENCOUNTER_NUMBER"
    assert status == "PRESENT_SEMANTICS_UNVERIFIED"
    sql = eims_timing_encounter_rows_sql(
        study["modality"], start="2022-01-01", end="2022-12-31",
        encounter_column=col,
    )
    assert "t.ENCOUNTER_NUMBER" in sql
    Engine.client = Client(["ECHO_TEST_FPK"])
    col, status = discover_echo_encounter_field(Engine(), study)
    assert col is None
    assert status == "ENCOUNTER_NOT_IN_ECHO_TEST"
    sql = eims_timing_encounter_rows_sql(
        study["modality"], start="2022-01-01", end="2022-12-31",
    )
    assert "CAST(NULL AS STRING) AS encounter_number" in sql
    assert "test_description" in sql
    assert "ROW_SOURCE_ID" in sql
    with pytest.raises(ValueError, match="Untrusted"):
        eims_timing_encounter_rows_sql(
            study["modality"], start="2022-01-01", end="2022-12-31",
            encounter_column="ENCOUNTER_NUMBER;DROP",
        )


def test_runner_does_not_write_or_authorize_promotion(monkeypatch):
    import echo_wm_training.eims_timing_encounter_diagnostic as module
    base, stage, tests = _data()
    study = load_study()
    class Fake:
        def render(self, sql):
            return sql
        def read_table(self, name):
            assert name == "echo_analytic"
            return base.copy(deep=True)
        def query(self, sql):
            assert "ROW_SOURCE_ID" in sql
            return tests.copy(deep=True)
        def write_table(self, *_a, **_k):
            raise AssertionError("No writes")
        def write_table_new(self, *_a, **_k):
            raise AssertionError("No writes")
        def save_view(self, *_a, **_k):
            raise AssertionError("No writes")
    monkeypatch.setattr(
        module, "discover_echo_encounter_field",
        lambda _eng, _study: ("ENCOUNTER_NUMBER", "PRESENT_SEMANTICS_UNVERIFIED"),
    )
    monkeypatch.setattr(
        module, "run_eims_first_extraction_preview",
        lambda _eng, _study: (stage.copy(deep=True), None),
    )
    result = run_eims_timing_encounter_diagnostic(Fake(), study)
    assert result.private_days.shape[0] == len(base)
    assert result.encounter_field_status == "PRESENT_SEMANTICS_UNVERIFIED"
