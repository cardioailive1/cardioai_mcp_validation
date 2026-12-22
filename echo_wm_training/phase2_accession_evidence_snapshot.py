"""Create-only Mayo-only evidence snapshot for UNVERIFIED accession hypothesis.

Preserves restricted source pair identifiers/time evidence alongside a
separately versioned provisional Echo analytic table. Never calls clinical
exam_match(index_study), never asserts Adam confirmed source behavior,
never creates a validated reference, reviewer assignment or model score.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd

from .eims_provisional_crosswalk import _CANDIDATE, _same_nonempty_accession
from .phase2_provisional_crosswalk_cohort import (
    ProvisionalEchoCohortPreview, _UNAPPROVED, _STUDY,
)
from .phase2_versioned_cohort import _key_ordered

_TARGET = re.compile(r"echo_phase2_accession_evidence_[0-9]{8}_v[1-9][0-9]*\Z")
_SOURCE = (
    "person_id", "index_date", "review_status", "pair_scope",
    "eims_test_records", "other_test_records", "total_test_records",
    "eims_fpk", "other_fpk", "eims_accession", "other_accession",
    "eims_datetime", "other_datetime", "other_source_id",
    "eims_test_description", "other_test_description", "competing_records",
)
_MARKERS = {
    "source_examination_identity_status": "UNVERIFIED_ACCESSION_TIME_HYPOTHESIS",
    "epic_eims_timestamp_semantics": "AWAITING_ADAM_CONFIRMATION",
    "accession_namespace_status": "AWAITING_ADAM_CONFIRMATION",
    "record_level_lvef_agreement": "NOT_VERIFIED",
    "final_signed_report": "NOT_VERIFIED",
    "exam_to_dicom_identity": "NOT_VERIFIED",
    "clinical_adjudication": "NOT_STARTED",
    "model_scoring_permission": "PROHIBITED",
    "purpose": "MAYO_RESTRICTED_ENGINEERING_EVIDENCE_ONLY",
}


@dataclass(repr=False)
class SourceEvidencePreview:
    """Mayo-private evidence, including patient IDs and source accessions."""
    private_evidence: pd.DataFrame = field(repr=False)
    status: str = "UNAPPROVED_SOURCE_EVIDENCE"


def prepare_source_evidence_snapshot(
    preview: ProvisionalEchoCohortPreview,
    *, expected_n: int = 1500,
) -> SourceEvidencePreview:
    if preview.status != _UNAPPROVED:
        raise ValueError("Clinical status cannot be inferred from snapshot")
    review = preview.source_review.copy(deep=True)
    if not set(_SOURCE).issubset(review):
        raise ValueError("Accession-gated source evidence is incomplete")
    if len(review) != expected_n or len(preview.baseline) != expected_n:
        raise ValueError("Unexpected cohort or evidence size")
    _key_ordered(review)
    if not _key_ordered(review)[["person_id", "index_date"]].equals(
        _key_ordered(preview.baseline)[["person_id", "index_date"]]
    ):
        raise ValueError("Source evidence no longer matches the saved cohort")
    if not preview.version[["person_id", "index_date"]].equals(
        preview.baseline[["person_id", "index_date"]]
    ):
        raise ValueError("Source evidence preview cohort keys changed")
    selected = review.loc[review.review_status.eq(_CANDIDATE)]
    for row in selected.itertuples(index=False):
        if not _same_nonempty_accession(row.eims_accession, row.other_accession):
            raise ValueError("Provisional matched candidate lacks equal accession")
        if str(row.other_source_id).strip() != "47918":
            raise ValueError("Candidate is not Epic")
        if row.pair_scope != "unique" or pd.isna(row.competing_records) or bool(row.competing_records):
            raise ValueError("Competing/ambiguous candidate")
        if (row.eims_test_records != 1 or row.other_test_records != 1
                or row.total_test_records != 2):
            raise ValueError("Non one-to-one test topology")
        a = pd.to_datetime(row.eims_datetime, errors="coerce")
        b = pd.to_datetime(row.other_datetime, errors="coerce")
        if pd.isna(a) or pd.isna(b) or a.floor("min") != b:
            raise ValueError("Candidate violates minute-truncation screen")
    private = review.loc[:, list(_SOURCE)].copy(deep=True)
    for name, val in _MARKERS.items():
        private[name] = val
    private["cohort_approval_status"] = _UNAPPROVED
    return SourceEvidencePreview(private_evidence=private)


def save_source_evidence_snapshot(
    eng, study: dict, evidence: SourceEvidencePreview, *,
    target: str = "echo_phase2_accession_evidence_20261222_v1",
    acknowledge_unverified: bool = False,
) -> str:
    """Create-only restricted Mayo table, no writes to previous cohorts."""
    if study.get("study_id") != _STUDY:
        raise ValueError("Wrong study ID")
    if not _TARGET.fullmatch(target):
        raise ValueError("Invalid versioned evidence target name")
    if not acknowledge_unverified:
        raise PermissionError("Explicit acknowledgement of unverified source hypothesis required")
    if evidence.status != "UNAPPROVED_SOURCE_EVIDENCE":
        raise ValueError("Invalid evidence status")
    private = evidence.private_evidence
    if private.empty or not set(_SOURCE).issubset(private):
        raise ValueError("Missing source evidence")
    if private[["person_id", "index_date"]].isna().any().any():
        raise ValueError("Missing source identity")
    if private.duplicated(["person_id", "index_date"]).any():
        raise ValueError("Duplicate source patient-day")
    if any((name not in private or not private[name].eq(val).all())
           for name, val in _MARKERS.items()):
        raise ValueError("Clinical gating/provenance changed")
    if not private.cohort_approval_status.eq(_UNAPPROVED).all():
        raise ValueError("Clinical approval status cannot be asserted")
    if eng.table_exists(eng.work_name(target)):
        raise FileExistsError("Evidence snapshot exists; no overwrites")
    name = eng.write_table_new(private.copy(deep=True), target)
    # A BigQuery WRITE_EMPTY load may succeed even if readback verification
    # raises. The table MUST be retained and verified read-only, not retried.
    verify_existing_source_evidence_snapshot(eng, evidence, target=target)
    return name


def _assert_readback_matches(preview: pd.DataFrame, saved: pd.DataFrame) -> None:
    """Compare values strictly, allowing only known Arrow null-boolean casting.

    BigQuery BooleanDtype reads missing values as pd.NA, while a mixed
    pandas source column uses np.nan. They are semantically identical NULL
    values, but assert_frame_equal(check_dtype=False) still rejects them.
    Do not blanket-stringify or fill missing values, since doing so could
    conceal real source-ID, timestamp or clinical gating differences.
    """
    if list(preview.columns) != list(saved.columns) or len(preview) != len(saved):
        raise ValueError("Saved evidence schema or row count differs from preview")
    left, right = _key_ordered(preview), _key_ordered(saved)
    for frame in (left, right):
        if "competing_records" not in frame:
            raise ValueError("Missing source evidence field competing_records")
        # An actual False is not equivalent to NULL; pandas BooleanDtype
        # preserves that distinction and normalizes NaN versus pd.NA.
        frame["competing_records"] = frame["competing_records"].astype("boolean")
    try:
        pd.testing.assert_frame_equal(
            left, right, check_dtype=False, check_like=True,
        )
    except (AssertionError, TypeError, ValueError):
        raise ValueError("Saved evidence differs from preview after null normalization") from None


def verify_existing_source_evidence_snapshot(
    eng, evidence: SourceEvidencePreview, *,
    target: str = "echo_phase2_accession_evidence_20261222_v1",
) -> str:
    """Read-only verification/recovery for an ALREADY CREATED Mayo evidence table.

    Returns only a status string. Never rewrites, drops or exports records.
    """
    if not _TARGET.fullmatch(target):
        raise ValueError("Invalid versioned evidence target name")
    if evidence.status != "UNAPPROVED_SOURCE_EVIDENCE":
        raise ValueError("Evidence must remain unapproved")
    if not eng.table_exists(eng.work_name(target)):
        raise FileNotFoundError("Versioned evidence table does not exist")
    saved = eng.read_table(target)
    _assert_readback_matches(evidence.private_evidence, saved)
    for col, expected in _MARKERS.items():
        if col not in saved or not saved[col].eq(expected).all():
            raise ValueError("Persisted evidence provenance/clinical gates differ")
    if ("cohort_approval_status" not in saved or
            not saved["cohort_approval_status"].eq(_UNAPPROVED).all()):
        raise ValueError("Persisted evidence wrongly asserts approval")
    return "SAVED_SOURCE_EVIDENCE_VERIFIED_UNAPPROVED"
