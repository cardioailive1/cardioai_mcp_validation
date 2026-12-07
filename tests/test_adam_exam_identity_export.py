"""Synthetic restricted-export tests; never contain Mayo patient records."""
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from echo_wm_training import adam_exam_identity_export as ex


def _fixtures():
    day = "2021-04-12"
    queue = pd.DataFrame([{
        "person_id": 1, "index_date": day,
        "eims_echo_test_fpk": "E1", "other_echo_test_fpk": "P1",
        "other_source_id": "47918", "source_pair_scope": "unique",
        "screening_disposition": "PROVISIONAL_ADJUDICATION_CANDIDATE",
        "eims_recorded_datetime": "2021-04-12 09:12:41",
        "other_recorded_datetime": "2021-04-12 09:12:00",
        "eims_test_description": "TTE", "other_test_description": "TTE",
        **{field: None for field in ex._DECISIONS},
        "report_text": "never export this incidental text",
        "wma_any": 1,
    }])
    days = pd.DataFrame([
        {
            "person_id": pid, "index_date": day,
            "exam_status": status, "total_test_records": 2,
            "eims_test_records": eims, "other_test_records": 2-eims,
            "repeat_eims": eims > 1, "repeat_other_source": False,
            "repeat_status": "multiple_records_same_source" if eims > 1
                             else "no_source_repeat",
            "pair_scope": "unique" if eims == 1 else "none",
            "time_bin": "within_60_seconds" if eims == 1 else "not_applicable",
            "time_gap_seconds": 41 if eims == 1 else None,
            "encounter_relation": "different_encounter_values" if eims == 1
                                  else "not_applicable",
            "lv_end_diastolic_volume_withheld_missing": True,
        } for pid, status, eims in [
            (1, "single_eims_other_source_review", 1),
            (2, "multiple_eims_tests_review", 2),
        ]
    ])
    tests = pd.DataFrame([
        [1, day, "E1", "2021-04-12 09:12:41", "AX", "OX",
         "TTE", "12315", "E-10"],
        [1, day, "P1", "2021-04-12 09:12:00", "AY", "OY",
         "TTE", "47918", "P-10"],
        [2, day, "E2A", "2021-04-12 10:00:00", "AZ", "OZ",
         "TTE", "12315", "E-20"],
        [2, day, "E2B", "2021-04-12 10:09:00", "AW", "OW",
         "TTE", "12315", "E-20"],
    ], columns=ex._TESTS)
    pair = pd.DataFrame([{
        "person_id": 1, "index_date": day,
        "eims_fpk": "E1", "other_fpk": "P1", "other_source_id": "47918",
        "eims_datetime": "2021-04-12 09:12:41",
        "other_datetime": "2021-04-12 09:12:00",
        "gap_seconds": 41, "time_bin": "within_60_seconds",
        "eims_encounter": "E-10", "other_encounter": "P-10",
        "encounter_relation": "different_encounter_values",
        "eims_accession": "AX", "other_accession": "AY",
        "eims_order": "OX", "other_order": "OY",
        "eims_test_description": "TTE", "other_test_description": "TTE",
        "same_description": True, "competing_records": False,
    }])
    repeats = pd.DataFrame([{
        "person_id": 2, "index_date": day, "source_id": "12315",
        "first_fpk": "E2A", "second_fpk": "E2B",
        "first_datetime": "2021-04-12 10:00:00",
        "second_datetime": "2021-04-12 10:09:00",
        "gap_seconds": 540, "time_bin": "within_30_minutes",
        "encounter_relation": "same_encounter_value",
    }])
    packet = SimpleNamespace(
        release_status="NOT_CLEARED_FOR_EXTERNAL_DISTRIBUTION",
        private_adjudication_queue=queue,
    )
    diagnostic = SimpleNamespace(
        private_days=days, private_pairs=pair,
        private_same_source_sequences=repeats,
        encounter_field_status="PRESENT_SEMANTICS_UNVERIFIED",
    )
    return packet, diagnostic, tests


def test_export_frames_contain_identifiers_not_audit_data():
    packet, diagnostic, tests = _fixtures()
    frames = ex.prepare_adam_exam_identity_frames(packet, diagnostic, tests)
    assert set(frames) == {
        "01_review_queue.parquet", "02_source_test_records.parquet",
        "03_cross_source_pairs.parquet",
        "04_same_source_sequences.parquet", "05_day_topology.parquet",
    }
    assert len(frames["02_source_test_records.parquet"]) == 4
    assert len(frames["04_same_source_sequences.parquet"]) == 1
    assert frames["03_cross_source_pairs.parquet"].minute_rule_status.tolist() == [
        "MINUTE_TRUNCATION_MATCH"
    ]
    for frame in frames.values():
        assert not ({"report_text", "wma_any", "clinical_disposition",
                     "lv_end_diastolic_volume_withheld_missing"} & set(frame))


def test_create_only_private_folder_and_manifest(tmp_path):
    packet, diagnostic, tests = _fixtures()
    assert ex.write_adam_exam_identity_package(
        packet, diagnostic, tests, shared_root=tmp_path,
    ) == "MCP_RESTRICTED_ADAM_EXAM_REVIEW_PACKAGE_CREATED"
    dest = tmp_path / "echo_phase2_exam_identity_review_v1"
    assert dest.is_dir()
    assert (dest / "README.md").is_file()
    manifest = json.loads((dest / "provenance_manifest.json").read_text())
    assert manifest["timestamp_strategy"] == "PENDING_MAYO_CONFIRMATION"
    assert manifest["model_scoring_authorized"] is False
    assert len(manifest["sha256"]) == 6
    assert (dest.stat().st_mode & 0o077) == 0
    with pytest.raises(FileExistsError):
        ex.write_adam_exam_identity_package(
            packet, diagnostic, tests, shared_root=tmp_path,
        )


def test_rejects_populated_clinical_decision_fields():
    packet, diagnostic, tests = _fixtures()
    packet.private_adjudication_queue.loc[0, "clinical_reviewer"] = "Dr X"
    with pytest.raises(ValueError, match="clinical decisions"):
        ex.prepare_adam_exam_identity_frames(packet, diagnostic, tests)


def test_refuses_missing_source_test_row():
    packet, diagnostic, tests = _fixtures()
    with pytest.raises(ValueError, match="Source test counts"):
        ex.prepare_adam_exam_identity_frames(packet, diagnostic, tests.iloc[:-1])


def test_rejects_repository_export(tmp_path, monkeypatch):
    packet, diagnostic, tests = _fixtures()
    monkeypatch.setattr(ex, "__file__", str(tmp_path / "module.py"))
    with pytest.raises(ValueError, match="Refusing to export restricted records into Git"):
        ex.write_adam_exam_identity_package(
            packet, diagnostic, tests, shared_root=tmp_path,
        )
