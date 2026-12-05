"""Synthetic, no-PHI checks of the saved Echo audit checkpoint.

All patient identifiers and report texts here are invented test fixtures.
"""
import json

import pandas as pd
import pytest

pytest.importorskip("pyarrow")

from echo_wm_training.labels import parse_report
from echo_wm_training.phase2_nonimage_checkpoint import (
    inspect_phase2_nonimage_checkpoint,
    run_phase2_nonimage_checkpoint,
)

_FIELDS = (
    "wma_any", "terr_lad", "terr_rca", "terr_lcx",
    "global_hypokinesis", "report_lvef",
)


def _fixture(tmp_path):
    candidate = pd.DataFrame({
        "person_id": [11001, 11002, 11003],
        "index_date": pd.to_datetime([
            "2026-01-01", "2026-01-02", "2026-01-03"
        ]),
        "echo_report": [
            "No regional wall motion abnormalities. LVEF 68%.",
            "Hypokinesis of basal inferior wall. LVEF 45%.",
            "Echo performed with poor acoustic windows.",
        ],
    })
    ids = ["PD-0000", "PD-0001", "PD-0002"]
    manifest = pd.DataFrame({
        "study_id": ids,
        "report_text": candidate["echo_report"],
    })
    parsed = pd.DataFrame([
        parse_report(t, unmentioned_normal=False)
        for t in manifest["report_text"]
    ])
    for field in _FIELDS:
        manifest[field] = pd.to_numeric(parsed[field], errors="coerce")
    mapping = candidate[["person_id", "index_date"]].copy()
    mapping.insert(0, "study_id", ids)
    preview = pd.DataFrame({
        "audit_id": ["A00001", "A00002"],
        "study_id": ids[:2],
        "text": candidate["echo_report"][:2].tolist(),
        "auto_mode": ["triage", "triage"],
    })
    for field in _FIELDS:
        preview[f"auto_{field}"] = manifest[field][:2].to_numpy()
    manifest.to_parquet(tmp_path / "manifest.parquet", index=False)
    mapping.to_parquet(tmp_path / "patient_day_mapping.parquet", index=False)
    preview.to_csv(tmp_path / "audit_preview.csv", index=False)
    (tmp_path / "metadata.json").write_text(json.dumps({
        "source_cohort": "echo_analytic_phase2_eims_epic_provisional_v1",
        "audit_stage": "PREPARATION_ONLY",
        "clinical_approval": "PENDING",
        "exam_matching": "UNVERIFIED",
        "scoring_authorized": False,
    }))
    return candidate, manifest, preview


def test_reconciles_saved_snapshot_and_keeps_nonimage_gates_closed(tmp_path):
    candidate, _, _ = _fixture(tmp_path)
    # BigQuery is allowed to return the same patient-days in another order.
    result = inspect_phase2_nonimage_checkpoint(
        candidate.iloc[::-1].reset_index(drop=True),
        tmp_path, expected_n=3, small_cell=1,
    ).set_index("check")["status"]
    assert result["saved_audit_snapshot_alignment"] == "CHECK_OK"
    assert result["current_parser_vs_snapshot"] == "CHECK_OK"
    assert result["audit_sample"] == "PREPARED_NOT_CLINICALLY_ADJUDICATED"
    assert result["wall_motion_power"] == (
        "NOT_ESTIMABLE_UNTIL_VERIFIED_REFERENCES"
    )
    assert result["clinical_scoring"] == "NOT_AUTHORIZED"
    assert not result.astype(str).str.contains("1100|basal inferior").any()


def test_rejects_report_changed_in_provisional_cohort(tmp_path):
    candidate, _, _ = _fixture(tmp_path)
    candidate.loc[1, "echo_report"] = "A different report."
    with pytest.raises(ValueError, match="report text differs"):
        inspect_phase2_nonimage_checkpoint(
            candidate, tmp_path, expected_n=3, small_cell=1
        )


def test_rejects_unapproved_snapshot_claiming_scoring_authorized(tmp_path):
    candidate, _, _ = _fixture(tmp_path)
    p = tmp_path / "metadata.json"
    content = json.loads(p.read_text())
    content["scoring_authorized"] = True
    p.write_text(json.dumps(content))
    with pytest.raises(ValueError, match="approval status"):
        inspect_phase2_nonimage_checkpoint(
            candidate, tmp_path, expected_n=3, small_cell=1
        )


def test_rejects_snapshot_with_wrong_patient_day_identity(tmp_path):
    candidate, _, _ = _fixture(tmp_path)
    mapping_path = tmp_path / "patient_day_mapping.parquet"
    mapping = pd.read_parquet(mapping_path)
    mapping.loc[0, "person_id"] = 99999
    mapping.to_parquet(mapping_path, index=False)
    with pytest.raises(ValueError, match="mapping does not match"):
        inspect_phase2_nonimage_checkpoint(
            candidate, tmp_path, expected_n=3, small_cell=1
        )


def test_flags_stale_parser_labels_without_claiming_clinical_truth(tmp_path):
    candidate, manifest, preview = _fixture(tmp_path)
    manifest.loc[0, "wma_any"] = 1.0
    preview.loc[0, "auto_wma_any"] = 1.0
    manifest.to_parquet(tmp_path / "manifest.parquet", index=False)
    preview.to_csv(tmp_path / "audit_preview.csv", index=False)
    result = inspect_phase2_nonimage_checkpoint(
        candidate, tmp_path, expected_n=3, small_cell=1
    ).set_index("check")["status"]
    assert result["current_parser_vs_snapshot"] == "STALE_REBUILD_PREP"


def test_runner_does_not_write_bigquery(tmp_path):
    candidate, _, _ = _fixture(tmp_path)

    class FakeEngine:
        def __init__(self):
            self.read = []

        def read_table(self, name):
            self.read.append(name)
            return candidate

        def write_table(self, *args, **kwargs):
            raise AssertionError("Must never write to BigQuery")

    engine = FakeEngine()
    # The production default must not accept the three-row synthetic fixture.
    with pytest.raises(ValueError, match="cardinality or schema"):
        run_phase2_nonimage_checkpoint(
            engine,
            {"study_id": "CA-AGENTS-VAL-PHASE2", "small_cell": 1},
            audit_dir=tmp_path,
        )
    # Only tests explicitly opt into a smaller, entirely synthetic cohort.
    result = run_phase2_nonimage_checkpoint(
        engine,
        {"study_id": "CA-AGENTS-VAL-PHASE2", "small_cell": 1},
        audit_dir=tmp_path,
        expected_n=3,
    )
    assert result.iloc[-1]["status"] == "NOT_AUTHORIZED"
    assert engine.read == [
        "echo_analytic_phase2_eims_epic_provisional_v1",
        "echo_analytic_phase2_eims_epic_provisional_v1",
    ]
