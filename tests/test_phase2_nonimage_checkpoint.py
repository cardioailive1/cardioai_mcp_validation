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


def test_records_verification_revision_without_claiming_snapshot_creation(
    tmp_path, monkeypatch,
):
    candidate, _, _ = _fixture(tmp_path)
    from echo_wm_training import phase2_audit_provenance as p

    monkeypatch.setattr(
        p, "_repo_state",
        lambda _: ("a" * 40, "validation/echo-wm-mcp"),
    )
    checks = inspect_phase2_nonimage_checkpoint(
        candidate, tmp_path, expected_n=3, small_cell=1
    )
    originals = {
        name: (tmp_path / name).read_bytes()
        for name in (
            "manifest.parquet", "audit_preview.csv",
            "patient_day_mapping.parquet", "metadata.json",
        )
    }
    status = p.record_verified_snapshot_provenance(
        tmp_path, checks, repo_dir=tmp_path
    )
    assert status == "VERIFICATION_REVISION_RECORDED_NOT_CREATION"
    sidecar = tmp_path / p.PROVENANCE_FILE
    record = json.loads(sidecar.read_text())
    assert record["verification_code_commit"] == "a" * 40
    assert record["creation_code_commit"] is None
    assert record["scoring_authorized"] is False
    assert set(record["sha256"]) == set(originals)
    assert all((tmp_path / name).read_bytes() == data for name, data in originals.items())

    second = p.record_verified_snapshot_provenance(
        tmp_path, checks, repo_dir=tmp_path
    )
    assert second == status
    after = inspect_phase2_nonimage_checkpoint(
        candidate, tmp_path, expected_n=3, small_cell=1
    ).set_index("check")["status"]
    assert after["audit_code_revision"] == status


def test_provenance_rejects_changed_data_after_recording(tmp_path, monkeypatch):
    candidate, _, _ = _fixture(tmp_path)
    from echo_wm_training import phase2_audit_provenance as p

    monkeypatch.setattr(
        p, "_repo_state",
        lambda _: ("a" * 40, "validation/echo-wm-mcp"),
    )
    checks = inspect_phase2_nonimage_checkpoint(
        candidate, tmp_path, expected_n=3, small_cell=1
    )
    p.record_verified_snapshot_provenance(
        tmp_path, checks, repo_dir=tmp_path
    )
    metadata_file = tmp_path / "metadata.json"
    metadata_file.write_text(metadata_file.read_text() + "\n")
    with pytest.raises(ValueError, match="saved verification hashes"):
        inspect_phase2_nonimage_checkpoint(
            candidate, tmp_path, expected_n=3, small_cell=1
        )


def test_provenance_refuses_stale_parser_snapshot(tmp_path, monkeypatch):
    candidate, manifest, preview = _fixture(tmp_path)
    from echo_wm_training import phase2_audit_provenance as p

    manifest.loc[0, "wma_any"] = 1.0
    preview.loc[0, "auto_wma_any"] = 1.0
    manifest.to_parquet(tmp_path / "manifest.parquet", index=False)
    preview.to_csv(tmp_path / "audit_preview.csv", index=False)
    checks = inspect_phase2_nonimage_checkpoint(
        candidate, tmp_path, expected_n=3, small_cell=1
    )
    monkeypatch.setattr(
        p, "_repo_state",
        lambda _: ("a" * 40, "validation/echo-wm-mcp"),
    )
    with pytest.raises(ValueError, match="did not pass"):
        p.record_verified_snapshot_provenance(
            tmp_path, checks, repo_dir=tmp_path
        )
    assert not (tmp_path / p.PROVENANCE_FILE).exists()


@pytest.mark.parametrize("git_branch", [
    "validation/echo-wm-mcp",
    "echo-wm-mcp",
])
def test_provenance_records_actual_accepted_fork_or_source_branch(
    tmp_path, monkeypatch, git_branch,
):
    candidate, _, _ = _fixture(tmp_path)
    from echo_wm_training import phase2_audit_provenance as p

    def fake_git(args, **kwargs):
        command = tuple(args[3:])
        if command == ("rev-parse", "HEAD"):
            return "b" * 40 + "\n"
        if command == ("symbolic-ref", "--short", "HEAD"):
            return git_branch + "\n"
        if command == ("status", "--porcelain", "--untracked-files=no"):
            return ""
        raise AssertionError(f"Unexpected git command: {command!r}")

    monkeypatch.setattr(p.subprocess, "check_output", fake_git)
    checks = inspect_phase2_nonimage_checkpoint(
        candidate, tmp_path, expected_n=3, small_cell=1
    )
    assert p.record_verified_snapshot_provenance(
        tmp_path, checks, repo_dir=tmp_path
    ) == "VERIFICATION_REVISION_RECORDED_NOT_CREATION"
    saved = json.loads((tmp_path / p.PROVENANCE_FILE).read_text())
    assert saved["git_branch"] == git_branch
    assert saved["verification_code_commit"] == "b" * 40
    assert saved["creation_code_commit"] is None
    assert p.inspect_snapshot_provenance(tmp_path) == (
        "VERIFICATION_REVISION_RECORDED_NOT_CREATION"
    )


@pytest.mark.parametrize("branch_name, tracked_changes", [
    ("main", False),
    ("feature/not-the-validation-branch", False),
    ("echo-wm-mcp", True),
])
def test_provenance_rejects_unapproved_branch_or_dirty_tracked_worktree(
    tmp_path, monkeypatch, branch_name, tracked_changes,
):
    candidate, _, _ = _fixture(tmp_path)
    from echo_wm_training import phase2_audit_provenance as p

    def fake_git(args, **kwargs):
        command = tuple(args[3:])
        if command == ("rev-parse", "HEAD"):
            return "c" * 40
        if command == ("symbolic-ref", "--short", "HEAD"):
            return branch_name
        if command == ("status", "--porcelain", "--untracked-files=no"):
            return " M annotation/tasks.yaml" if tracked_changes else ""
        raise AssertionError(f"Unexpected git command: {command!r}")

    monkeypatch.setattr(p.subprocess, "check_output", fake_git)
    checks = inspect_phase2_nonimage_checkpoint(
        candidate, tmp_path, expected_n=3, small_cell=1
    )
    with pytest.raises(ValueError, match="(checked-out|uncommitted)"):
        p.record_verified_snapshot_provenance(
            tmp_path, checks, repo_dir=tmp_path
        )
    assert not (tmp_path / p.PROVENANCE_FILE).exists()
