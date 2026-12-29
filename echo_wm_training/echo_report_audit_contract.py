"""SYNTHETIC-ONLY adapter: Echo source report pool -> existing label audit contract.

No Mayo data access, no writes, no real sampling, no clinical acceptance.
Actual saved-report-pool integration needs a separate reviewed, authorized
Mayo-only function. Intentionally refuse all non-synthetic source IDs.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re

import pandas as pd

from annotation.select import load_tasks
from .dataset import load_config
from .labels import parse_report

_REQUIRED = (
    "person_id", "index_date", "echo_test_fpk", "row_source_id",
    "echo_report", "cohort_use", "clinical_reference_status",
    "dicom_match_status", "fixture_provenance",
)
_STUDY = "CA-AGENTS-VAL-PHASE2"
_SYNTHETIC = "SYNTHETIC_NO_REAL_PATIENT_DATA"
_SOURCE_RE = re.compile(r"SIM_FPK_[A-Za-z0-9_]+\Z")
_PERSON_RE = re.compile(r"SIM_PERSON_[A-Za-z0-9_]+\Z")
_LABELS = ("wma_any", "terr_lad", "terr_rca", "terr_lcx",
           "global_hypokinesis", "report_lvef")


@dataclass(repr=False)
class SyntheticEchoAuditContract:
    """Never print private lineage or report text as a summary."""
    manifest: pd.DataFrame = field(repr=False)
    private_lineage: pd.DataFrame = field(repr=False)
    status: str = "SYNTHETIC_CONTRACT_ONLY_NOT_AUTHORIZED"


def prepare_synthetic_echo_audit_contract(
    pool: pd.DataFrame, *,
    study_id: str = _STUDY,
    expected_n: int | None = None,
) -> SyntheticEchoAuditContract:
    """Validate source-contract compatibility using *only* synthetic fixtures.

    This is NOT a back door to create a real clinical adjudication manifest.
    No function in this module accepts an authorization override, engine,
    database table, file path, or persistence target.
    """
    if study_id != _STUDY:
        raise ValueError("Unexpected Echo study")
    if not isinstance(pool, pd.DataFrame) or pool.empty:
        raise ValueError("A nonempty synthetic DataFrame is required")
    if pool.columns.duplicated().any() or not set(_REQUIRED).issubset(pool):
        raise ValueError("Synthetic source fixture lacks required provenance fields")
    if expected_n is not None and (
        type(expected_n) is not int or expected_n <= 0 or len(pool) != expected_n
    ):
        raise ValueError("Unexpected synthetic source cardinality")
    for col in _REQUIRED:
        if pool[col].isna().any():
            raise ValueError("Synthetic fixture contains missing source/provenance fields")
    if not pool["fixture_provenance"].eq(_SYNTHETIC).all():
        raise PermissionError("Refusing non-synthetic source reports")
    if not pool["person_id"].astype(str).map(
        lambda v: bool(_PERSON_RE.fullmatch(v))
    ).all():
        raise PermissionError("Patient identifier is not synthetic")
    if not pool["echo_test_fpk"].astype(str).map(
        lambda v: bool(_SOURCE_RE.fullmatch(v))
    ).all():
        raise PermissionError("Examination identifier is not synthetic")
    if not pool["row_source_id"].astype(str).isin(("12315", "47918")).all():
        raise ValueError("Unexpected Echo source identifier")
    for col, expected in (
        ("cohort_use", "EXPLORATORY_REPORT_AUDIT_ONLY"),
        ("clinical_reference_status", "UNVERIFIED"),
        ("dicom_match_status", "NOT_VERIFIED"),
    ):
        if not pool[col].eq(expected).all():
            raise ValueError("Synthetic fixture changed unverified evidence gates")
    ids = pool[["person_id", "echo_test_fpk"]].astype(str)
    if ids.person_id.duplicated().any() or ids.echo_test_fpk.duplicated().any():
        raise ValueError("Synthetic report pool has duplicate patient or source record")
    dates = pd.to_datetime(pool.index_date, errors="raise")
    if dates.isna().any() or not (dates.dt.normalize() == dates).all():
        raise ValueError("Missing or invalid synthetic index date")
    if not pool.echo_report.map(
        lambda v: isinstance(v, str) and bool(v.strip())
    ).all():
        raise ValueError("Synthetic reports must be nonblank text")

    tasks = load_tasks()["label_audit"]["echo"]
    if (tasks["id"], tasks["text"]) != ("study_id", "report_text"):
        raise ValueError("Unexpected label audit manifest contract")
    if tuple(tasks["labels"]) + tuple(tasks["values"]) != _LABELS:
        raise ValueError("Echo audit endpoints changed")
    mode = load_config()["labels"]["unmentioned_normal"]
    if type(mode) is not bool:
        raise ValueError("Echo parser mode must be explicit")
    # No clinical label, physical study identity or final-report verification
    # is inferred. Labels are the *automated guesses* to be independently
    # reviewed after a separate authorization process.
    ordered = pool.sort_values(
        ["person_id", "index_date", "echo_test_fpk"], kind="stable",
    ).reset_index(drop=True)
    parsed = [
        parse_report(t, unmentioned_normal=mode)
        for t in ordered.echo_report
    ]
    manifest = pd.DataFrame({
        "study_id": [f"SIM_REPORT_{i:06d}" for i in range(1, len(ordered)+1)],
        "report_text": ordered.echo_report.to_list(),
    })
    for label in _LABELS:
        manifest[label] = [p[label] for p in parsed]
    lineage = ordered[[
        "person_id", "index_date", "echo_test_fpk", "row_source_id",
    ]].copy()
    lineage.insert(0, "study_id", manifest.study_id)
    lineage["source_scope"] = "SYNTHETIC_SOURCE_RECORD_NOT_DICOM"
    return SyntheticEchoAuditContract(
        manifest=manifest,
        private_lineage=lineage,
    )
