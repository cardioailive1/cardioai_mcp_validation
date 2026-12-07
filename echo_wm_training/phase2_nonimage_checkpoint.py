"""Read-only Phase 2 non-image checkpoint for the saved PRIVATE MCP audit prep.

Reconciles the existing provisional BigQuery patient-day cohort with the
private local audit snapshot, without exporting identifiers, report text,
or outcome counts. This is an engineering integrity check ONLY.

It does NOT verify physical echo examination identity, review image data,
adjudicate clinical references, estimate statistical power, write BigQuery
tables, generate blinded reader sheets, or authorize model scoring.
The four local snapshot files contain restricted clinical data and must
remain in an approved Mayo MCP-private directory.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .labels import parse_report
from .phase2_audit_provenance import inspect_snapshot_provenance
from .wall_motion_reference_feasibility import inspect_wall_motion_reference_feasibility

_COHORT = "echo_analytic_phase2_eims_epic_provisional_v1"
_STUDY = "CA-AGENTS-VAL-PHASE2"
_KEYS = ["person_id", "index_date"]
_FIELDS = (
    "wma_any", "terr_lad", "terr_rca", "terr_lcx",
    "global_hypokinesis", "report_lvef",
)
_FILES = (
    "manifest.parquet", "audit_preview.csv",
    "patient_day_mapping.parquet", "metadata.json",
)


def _identity(frame: pd.DataFrame, *, name: str) -> pd.DataFrame:
    if not set(_KEYS).issubset(frame):
        raise ValueError(f"{name}: missing patient-day keys")
    keys = frame[_KEYS].copy()
    keys["index_date"] = pd.to_datetime(
        keys["index_date"], errors="raise"
    ).dt.date
    if keys.isna().any().any() or keys.duplicated(_KEYS).any():
        raise ValueError(f"{name}: missing or duplicate patient-day keys")
    return keys


def _numeric_equal(first: pd.Series, second: pd.Series) -> bool:
    a = pd.to_numeric(first, errors="coerce").to_numpy(dtype=float)
    b = pd.to_numeric(second, errors="coerce").to_numpy(dtype=float)
    return bool(np.all(np.isclose(a, b, equal_nan=True, atol=1e-8, rtol=0)))


def inspect_phase2_nonimage_checkpoint(
    candidate: pd.DataFrame,
    audit_dir: str | Path,
    *,
    expected_n: int = 1500,
    small_cell: int = 11,
) -> pd.DataFrame:
    """Validate private persisted audit preparation against the saved cohort.

    Only non-count status codes are returned. The input and intermediate
    patient-level data must stay inside Mayo MCP. Mismatches fail closed.
    """
    folder = Path(audit_dir)
    missing = [name for name in _FILES if not (folder / name).is_file()]
    if missing:
        raise FileNotFoundError("Audit preparation snapshot is incomplete")

    metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    if not isinstance(metadata, dict) or not (
        metadata.get("source_cohort") == _COHORT
        and metadata.get("audit_stage") == "PREPARATION_ONLY"
        and metadata.get("clinical_approval") == "PENDING"
        and metadata.get("exam_matching") == "UNVERIFIED"
        and metadata.get("scoring_authorized") is False
    ):
        raise ValueError("Unexpected source or approval status in audit snapshot")

    if len(candidate) != expected_n or "echo_report" not in candidate:
        raise ValueError("Unexpected provisional cohort cardinality or schema")
    candidate_keys = _identity(candidate, name="provisional cohort")

    manifest = pd.read_parquet(folder / "manifest.parquet")
    mapping = pd.read_parquet(folder / "patient_day_mapping.parquet")
    preview = pd.read_csv(
        folder / "audit_preview.csv",
        dtype={"audit_id": str, "study_id": str},
        keep_default_na=False,
    )
    if len(manifest) != expected_n or len(mapping) != expected_n:
        raise ValueError("Audit snapshot does not cover full provisional cohort")
    if not {"study_id", "report_text", *_FIELDS}.issubset(manifest):
        raise ValueError("Manifest missing audit identifiers, reports or labels")
    if not {"study_id", *_KEYS}.issubset(mapping):
        raise ValueError("Patient-day mapping schema is incomplete")
    if not {"audit_id", "study_id", "text", "auto_mode"}.issubset(preview):
        raise ValueError("Audit sampling preview schema is incomplete")

    for name, frame in (("manifest", manifest), ("mapping", mapping)):
        if frame["study_id"].isna().any() or (
            frame["study_id"].astype(str).str.strip().eq("")
        ).any() or frame["study_id"].duplicated().any():
            raise ValueError(f"{name}: invalid audit IDs")
    if not 0 < len(preview) <= expected_n:
        raise ValueError("No usable audit preview")
    if preview["audit_id"].isna().any() or preview["audit_id"].duplicated().any():
        raise ValueError("Audit preview IDs are not unique")
    if preview["study_id"].isna().any() or preview["study_id"].duplicated().any():
        raise ValueError("Audit preview refers to duplicate patient-days")
    if not preview["auto_mode"].eq("triage").all():
        raise ValueError("Expected unadjudicated Tier-0 triage preview")

    mapping_keys = _identity(mapping, name="snapshot mapping")
    left = mapping[["study_id"]].copy()
    left[_KEYS] = mapping_keys[_KEYS]
    left = left.merge(
        manifest[["study_id", "report_text", *_FIELDS]],
        on="study_id", how="outer", validate="one_to_one", indicator=True,
    )
    if len(left) != expected_n or not left["_merge"].eq("both").all():
        raise ValueError("Manifest and patient-day mapping do not align")
    left = left.drop(columns="_merge")

    current = candidate_keys.copy()
    current["echo_report"] = candidate["echo_report"].fillna("").to_numpy()
    check = left.merge(
        current, on=_KEYS, how="outer", validate="one_to_one", indicator=True,
    )
    if len(check) != expected_n or not check["_merge"].eq("both").all():
        raise ValueError("Audit mapping does not match current provisional cohort")
    if not check["report_text"].fillna("").equals(
        check["echo_report"].fillna("")
    ):
        raise ValueError("Saved report text differs from current provisional cohort")

    subset = preview.merge(
        manifest[["study_id", "report_text", *_FIELDS]],
        on="study_id", how="left", validate="one_to_one", indicator=True,
    )
    if not subset["_merge"].eq("both").all() or not subset["text"].equals(
        subset["report_text"]
    ):
        raise ValueError("Sampled reports do not match saved manifest")
    for label in _FIELDS:
        col = f"auto_{label}"
        if col not in preview or not _numeric_equal(
            subset[col], subset[label]
        ):
            raise ValueError("Audit preview auto-labels disagree with manifest")

    # Detect changes to parsing rules since the snapshot was created.
    # A stale snapshot must be regenerated before any authorized human audit.
    rerun = pd.DataFrame([
        parse_report(t, unmentioned_normal=False)
        for t in manifest["report_text"].fillna("")
    ])
    current_labels_match = all(
        _numeric_equal(manifest[label], rerun[label])
        for label in _FIELDS
    )

    # Inventory only: no clinical acceptance or examination matching.
    inspect_wall_motion_reference_feasibility(
        candidate, expected_n=expected_n, small_cell=small_cell
    )

    statuses = [
        ("provisional_patient_day_integrity", "CHECK_OK"),
        ("saved_audit_snapshot_alignment", "CHECK_OK"),
        ("current_parser_vs_snapshot", (
            "CHECK_OK" if current_labels_match else "STALE_REBUILD_PREP"
        )),
        ("audit_sample", "PREPARED_NOT_CLINICALLY_ADJUDICATED"),
        ("audit_code_revision", inspect_snapshot_provenance(folder)),
        ("clinical_rule_signoff", "AWAIT_TAMANNA_APPROVAL"),
        ("eims_epic_exam_identity", "AWAIT_MAYO_SOURCE_CONFIRMATION"),
        ("eims_fpk_to_dicom_identity", "AWAIT_IMAGE_DELIVERY_AND_LINKAGE"),
        ("wall_motion_reference", "AWAIT_EXAM_MATCHED_CLINICAL_ADJUDICATION"),
        ("wall_motion_power", "NOT_ESTIMABLE_UNTIL_VERIFIED_REFERENCES"),
        ("clinical_scoring", "NOT_AUTHORIZED"),
    ]
    return pd.DataFrame(statuses, columns=["check", "status"])


def run_phase2_nonimage_checkpoint(
    eng,
    study: dict,
    *,
    audit_dir: str | Path,
    expected_n: int = 1500,
) -> pd.DataFrame:
    """Read the named provisional BigQuery table + existing MCP-private files.

    Default enforces the real 1,500-row cohort. Override expected_n only
    for synthetic, offline tests with deliberately smaller fixtures.
    """
    if study.get("study_id") != _STUDY:
        raise ValueError("Unexpected study ID")
    candidate = eng.read_table(_COHORT)
    return inspect_phase2_nonimage_checkpoint(
        candidate,
        audit_dir,
        expected_n=expected_n,
        small_cell=int(study.get("small_cell", 11)),
    )
