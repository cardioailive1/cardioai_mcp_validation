"""Mayo-only, create-only source evidence for the V3 accession fallback hypothesis.

This is a DEVELOPMENT SNAPSHOT, not an approved clinical exam crosswalk.
It keeps patient/examination identifiers inside Mayo; the upstream V1/V2
cohorts, DICOM identity, and clinical sign-off remain unchanged.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd

from .eims_provisional_crosswalk import (
    _CANDIDATE, _FALLBACK_CANDIDATE, _REASON,
    _accession_fallback_decision, _compatible_type,
)
from .phase2_accession_evidence_snapshot import (
    _SOURCE, _assert_readback_matches,
)
from .phase2_provisional_crosswalk_cohort import (
    ProvisionalEchoCohortPreview, _STUDY, _UNAPPROVED,
)
from .phase2_versioned_cohort import (
    _key_ordered, _verify_original_unchanged, _verify_version,
)

_TARGET = re.compile(
    r"echo_phase2_accession_fallback_evidence_[0-9]{8}_v[1-9][0-9]*\Z"
)
_MODEL = "V3_EIMS_MISSING_ACCESSION_CONDITIONAL_FALLBACK"
_MARKERS = {
    "hypothesis_version": _MODEL,
    "source_examination_identity_status": "UNVERIFIED_ENGINEERING_HYPOTHESIS",
    "timestamp_semantics": "AWAITING_ADAM_CONFIRMATION",
    "accession_namespace": "AWAITING_ADAM_CONFIRMATION",
    "record_level_lvef_agreement": "NOT_VERIFIED",
    "final_signed_report": "NOT_VERIFIED",
    "exam_to_dicom_identity": "NOT_VERIFIED",
    "clinical_adjudication": "NOT_STARTED",
    "model_scoring_permission": "PROHIBITED",
    "cohort_approval_status": _UNAPPROVED,
    "purpose": "MAYO_RESTRICTED_V3_FALLBACK_EVIDENCE_ONLY",
}


@dataclass(repr=False)
class V3FallbackEvidencePreview:
    """Private Mayo-only source evidence. Do not print, export or email."""
    private_evidence: pd.DataFrame = field(repr=False)
    status: str = "V3_FALLBACK_UNAPPROVED_SOURCE_EVIDENCE"


def _normalize_accession(value) -> str | None:
    if pd.isna(value):
        return None
    value = str(value).strip().upper()
    return value or None


def prepare_v3_fallback_evidence_snapshot(
    preview: ProvisionalEchoCohortPreview, *,
    expected_n: int = 1500,
) -> V3FallbackEvidencePreview:
    """Independent fail-closed check of V3's accepted accession fallback rows.

    Refuses to serialize a strict V2 preview in place of V3 evidence.
    The checks establish *engineering* eligibility only, never clinical truth.
    """
    if preview.status != _UNAPPROVED:
        raise ValueError("Clinical status cannot be asserted for V3")
    _verify_version(preview.baseline, preview.version)
    review = preview.source_review.copy(deep=True)
    if len(preview.baseline) != expected_n or len(review) != expected_n:
        raise ValueError("Unexpected V3 source evidence size")
    if not set(_SOURCE).issubset(review):
        raise ValueError("Missing V3 source-evidence columns")
    base_keys = _key_ordered(preview.baseline)[["person_id", "index_date"]]
    evidence_keys = _key_ordered(review)[["person_id", "index_date"]]
    if not base_keys.equals(evidence_keys):
        raise ValueError("V3 source evidence has different patient-day keys")
    if not review.review_status.isin(_REASON).all():
        raise ValueError("V3 source evidence has unknown disposition codes")
    fallback = review.review_status.eq(_FALLBACK_CANDIDATE)
    if not fallback.any():
        raise ValueError("No V3 fallback candidates; cannot prove V3 hypothesis")

    accepted = review.loc[review.review_status.isin(
        (_CANDIDATE, _FALLBACK_CANDIDATE)
    )]
    epic_accessions = []
    for row in accepted.itertuples(index=False):
        if row.pair_scope != "unique":
            raise ValueError("V3 accepted ambiguous exam scope")
        if (
            row.eims_test_records != 1 or row.other_test_records != 1
            or row.total_test_records != 2
        ):
            raise ValueError("V3 accepted non one-to-one source pair")
        if pd.isna(row.competing_records) or bool(row.competing_records):
            raise ValueError("V3 accepted competing/unknown exam status")
        if str(row.other_source_id).strip() != "47918":
            raise ValueError("V3 accepted non-Epic source")
        if pd.isna(row.eims_fpk) or pd.isna(row.other_fpk):
            raise ValueError("V3 accepted pair without both source exam IDs")
        if _compatible_type(
            row.eims_test_description, row.other_test_description,
        ) != "TYPE_SCREEN_PASSED_NOT_CLINICALLY_CONFIRMED":
            raise ValueError("V3 accepted an incompatible/non-TTE exam")
        eims_time = pd.to_datetime(row.eims_datetime, errors="coerce")
        epic_time = pd.to_datetime(row.other_datetime, errors="coerce")
        if (
            pd.isna(eims_time) or pd.isna(epic_time)
            or eims_time.floor("min") != epic_time
        ):
            raise ValueError("V3 accepted a timestamp mismatch")
        decision = _accession_fallback_decision(
            row.eims_accession, row.other_accession,
        )
        if decision != row.review_status:
            raise ValueError("V3 accession decision disagrees with source values")
        epic_accessions.append(_normalize_accession(row.other_accession))
    if any(value is None for value in epic_accessions):
        raise ValueError("Accepted V3 exam lacks Epic accession")
    if pd.Index(epic_accessions).duplicated(keep=False).any():
        raise ValueError("V3 accession reused among accepted candidates")

    private = review.loc[:, list(_SOURCE)].copy(deep=True)
    for col, val in _MARKERS.items():
        private[col] = val
    return V3FallbackEvidencePreview(private_evidence=private)


def verify_v3_against_saved_cohorts(
    eng, preview: ProvisionalEchoCohortPreview,
) -> str:
    """Read-only comparison to original, V1 and V2, never an approval."""
    baseline = eng.read_table("echo_analytic")
    _verify_original_unchanged(preview.baseline, baseline)
    _verify_version(baseline, preview.version)
    cohorts = {
        "original": _key_ordered(baseline),
        "v1": _key_ordered(eng.read_table(
            "echo_analytic_phase2_eims_epic_provisional_v1"
        )),
        "v2": _key_ordered(eng.read_table(
            "echo_analytic_phase2_eims_epic_provisional_v2"
        )),
        "v3": _key_ordered(preview.version),
    }
    keys = ["person_id", "index_date"]
    reason = _key_ordered(preview.source_review)["review_status"]
    for name in ("v1", "v2", "v3"):
        _verify_version(baseline, cohorts[name])
        if not cohorts["original"][keys].equals(cohorts[name][keys]):
            raise ValueError("V3 comparison changed patient-day keys")
    for field in ("lv_end_diastolic_volume", "lv_end_systolic_volume"):
        original, v1, v2, v3 = (cohorts[k][field] for k in (
            "original", "v1", "v2", "v3"
        ))
        if (v3.notna() & v1.isna()).any():
            raise ValueError("V3 introduced a volume absent from V1")
        protected = original.notna()
        if not v3[protected].eq(original[protected]).fillna(False).all():
            raise ValueError("V3 replaced an original volume")
        shared = v3.notna() & v1.notna()
        if not v3[shared].eq(v1[shared]).fillna(False).all():
            raise ValueError("V3 changed a shared V1 volume")
        missing_v2 = v2.notna() & v3.isna()
        if not reason[missing_v2].eq("ACCESSION_REUSED_WITHIN_COHORT").all():
            raise ValueError("V3 lost V2 values without accession collision")
    return "V3_COHORT_COMPARISON_CHECK_OK_UNAPPROVED"


def verify_existing_v3_fallback_evidence_snapshot(
    eng, evidence: V3FallbackEvidencePreview, *,
    target: str = "echo_phase2_accession_fallback_evidence_20261224_v1",
) -> str:
    """Read-only recovery if a successful BigQuery load fails readback."""
    if not _TARGET.fullmatch(target):
        raise ValueError("Invalid V3 evidence name")
    if evidence.status != "V3_FALLBACK_UNAPPROVED_SOURCE_EVIDENCE":
        raise ValueError("Not an unapproved V3 evidence preview")
    if not eng.table_exists(eng.work_name(target)):
        raise FileNotFoundError("V3 evidence snapshot does not exist")
    stored = eng.read_table(target)
    _assert_readback_matches(evidence.private_evidence, stored)
    if any(
        col not in stored or not stored[col].eq(expected).all()
        for col, expected in _MARKERS.items()
    ):
        raise ValueError("Persisted V3 evidence changed provenance or clinical gates")
    return "SAVED_V3_FALLBACK_EVIDENCE_VERIFIED_UNAPPROVED"


def save_v3_fallback_evidence_snapshot(
    eng, study: dict, evidence: V3FallbackEvidencePreview, *,
    target: str = "echo_phase2_accession_fallback_evidence_20261224_v1",
    acknowledge_unverified: bool = False,
) -> str:
    """Create-only V3 evidence; no overwrites or clinical promotion."""
    if study.get("study_id") != _STUDY:
        raise ValueError("Wrong study ID")
    if not _TARGET.fullmatch(target):
        raise ValueError("Invalid V3 evidence name")
    if not acknowledge_unverified:
        raise PermissionError("V3 requires explicit unverified evidence acknowledgement")
    if evidence.status != "V3_FALLBACK_UNAPPROVED_SOURCE_EVIDENCE":
        raise ValueError("V3 source evidence is not unapproved")
    private = evidence.private_evidence
    if private.empty or not set(_SOURCE).issubset(private):
        raise ValueError("Missing V3 source evidence")
    _key_ordered(private)  # Fails on missing/duplicate identities.
    if any(
        col not in private or not private[col].eq(expected).all()
        for col, expected in _MARKERS.items()
    ):
        raise ValueError("V3 clinical/provenance gates changed")
    if not private.review_status.eq(_FALLBACK_CANDIDATE).any():
        raise ValueError("No V3 fallback evidence")
    if not private.review_status.isin(_REASON).all():
        raise ValueError("Unexpected V3 review disposition")
    if eng.table_exists(eng.work_name(target)):
        raise FileExistsError("V3 evidence already exists; never overwrite")
    # WRITE_EMPTY; a successful load followed by a readback error means
    # this table EXISTS. Recover by read-only verifier; DO NOT retry write.
    result = eng.write_table_new(private.copy(deep=True), target)
    verify_existing_v3_fallback_evidence_snapshot(eng, evidence, target=target)
    return result
