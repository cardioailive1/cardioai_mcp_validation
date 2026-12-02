"""Read-only Mayo Echo clinical review packet with an unsigned decision brief.

Private rows and exact counts stay in MCP. No writes, no signed decisions,
no clinical examination matches, no cohort change, no scoring.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .cohort_extraction_preview import _KEYS, _VOLUME_NAMES
from .eims_provisional_crosswalk import (
    ProvisionalEchoCrosswalk, run_provisional_echo_crosswalk,
)
from .phase2_stage2_preflight import _REVIEW_EXAM


_BRIEF = """# Echo Phase 2 — Mayo examination-identity decision brief

Status: DRAFT FOR REVIEW — NOT APPROVED.
Study: CA-AGENTS-VAL-PHASE2
Scope: Existing saved Echo cohort; EIMS and Epic conventional TTE records.

## Decision requested

Determine whether provisional one-EIMS/one-Epic patient-day candidates
represent the same physical examination, repeated acquisition in one
assessment, separate examinations, or unresolved identity. Confirm the
evidence hierarchy, clinical adjudication, source-selection policy,
method hierarchy, and conditions for a future versioned cohort.

## Evidence, pending Mayo disclosure review

- EIMS source test FPK and explicit-mL LVEDV/LVESV method-tier candidates.
- Epic source test FPK, performed datetime and test description.
- Conservative same-day-source exclusions and test-record multiplicity.
- Recorded timestamp hypothesis: Epic performed datetime often equals
  the EIMS performed datetime floored to the minute. This is NOT proof
  of physical examination identity or a confirmed transformation.
- Separate baseline, conservative-overlay and provisional-crosswalk
  completeness scenarios; no values written to the original cohort.
- Detailed exclusions, patient-day source records, exact volume impact
  and clinical review cases are restricted to the Mayo MCP workspace.
- No cohort counts or patient-level data are cleared for release here.

## Mayo clinical/source-system decisions requested

1. Confirm whether source performed datetimes represent the same
   workflow event, or an administrative/ingestion timestamp.
2. Confirm source-specific accession, order and ENCOUNTER_NUMBER
   namespaces; identify any authoritative EIMS-to-Epic exam crosswalk.
3. Distinguish repeated acquisitions during an assessment from separate
   examinations and duplicated source documentation. Identify the
   authoritative accepted measurement if an acquisition was repeated.
4. Confirm an ECHO_TEST_FPK-to-DICOM StudyInstanceUID mapping, acquisition
   timestamps and evidence for clinical review of each proposed pair.
5. Determine TTE scope equivalence (including limited, focused,
   incomplete, rejected and repeated studies). Text agreement alone
   is not evidence of procedure equivalence.
6. Confirm LVEDV/LVESV units and biplane, 3D, single-plane selection
   order, as well as model-specific exceptions and reference criteria.
7. State the signature, evidence and remaining image/clinical reference
   prerequisites for any new cohort version or validation scoring.

## Required adjudication outcome for each private case

- Confirmed same physical examination, with accepted DICOM study
  and documented clinical evidence.
- Repeat acquisition in one assessment; clinician identifies accepted
  imaging/measurement and any rejected acquisition.
- Confirmed separate examinations; remain unmerged.
- Unresolved identity; remain withheld.

Record disposition, accepted study, reviewer, decision date, and evidence
inside MCP only. The provisional candidate label is NOT a signed decision.

## Decision and governance

Clinical identity policy: PENDING
Source timestamp semantics: PENDING
EIMS-to-DICOM mapping: PENDING
Volume method hierarchy and exceptions: PENDING
Image delivery and wall-motion reference adjudication: PENDING

Keep the saved cohort, 27 deck elements (19 required), original targets,
conservative EIMS selection policy and all existing versioned cohorts
unchanged. No validation scoring or reference lock is authorized.
All numerical summaries require primary, complementary and cumulative
Mayo disclosure review before external distribution.
"""


@dataclass(repr=False)
class MayoEchoReviewPacket:
    """Private queue, exact counts and safe-shaped reports remain in MCP."""

    decision_brief_draft: str
    private_adjudication_queue: pd.DataFrame = field(repr=False)
    private_dispositions: pd.DataFrame = field(repr=False)
    private_volume_impact: pd.DataFrame = field(repr=False)
    safe_candidate_summary: pd.DataFrame = field(repr=False)
    safe_completeness: pd.DataFrame = field(repr=False)
    release_status: str = "NOT_CLEARED_FOR_EXTERNAL_DISTRIBUTION"


def prepare_mayo_echo_review_packet(
    crosswalk: ProvisionalEchoCrosswalk,
) -> MayoEchoReviewPacket:
    """Assemble restricted case queue and unsigned no-PHI review brief.

    A private row covers each same-day EIMS + other-source review case.
    No numeric clinical values are copied into the reviewer queue;
    all clinical approval and disposition cells remain empty.
    """
    raw = crosswalk.private_review.copy(deep=True)
    required = set(_KEYS + [
        "exam_status", "review_status", "eims_echo_test_fpk",
        "eims_fpk", "other_fpk", "other_source_id",
        "eims_datetime", "other_datetime",
        "eims_test_description", "other_test_description",
        "pair_scope",
    ])
    for metric in _VOLUME_NAMES:
        required.update((metric + "_saved", metric + "_staged"))
    if not required.issubset(raw):
        raise ValueError("Missing private crosswalk review evidence")
    if raw.empty or raw[_KEYS].isna().any().any() or raw.duplicated(_KEYS).any():
        raise ValueError("Invalid saved patient-day identity")
    size = len(raw)
    impact = crosswalk.private_volume_impact.copy(deep=True)
    if len(impact) != len(_VOLUME_NAMES) or set(impact.metric) != set(_VOLUME_NAMES):
        raise ValueError("Missing both volume impact results")
    if not impact.cohort_days.eq(size).all():
        raise ValueError("Volume impact denominator differs from cohort")
    for r in impact.itertuples(index=False):
        if (
            r.saved_present < 0 or r.conservative_new_fills < 0
            or r.additional_candidate_fills < 0
            or r.conservative_after != r.saved_present + r.conservative_new_fills
            or r.provisional_after != r.conservative_after + r.additional_candidate_fills
            or r.provisional_after > size
        ):
            raise ValueError("Inconsistent crosswalk volume impact")
    safe_candidates = crosswalk.safe_candidate_summary.copy(deep=True)
    safe_completeness = crosswalk.safe_completeness.copy(deep=True)
    if (
        not {"disposition", "patient_days", "status"}.issubset(safe_candidates)
        or not {"element", "status"}.issubset(safe_completeness)
        or len(safe_completeness) != 27
        or not set(_VOLUME_NAMES).issubset(safe_completeness.element)
        or raw.review_status.isna().any()
        or not safe_candidates.status.isin([
            "SUPPRESSED", "DISCLOSURE_REVIEW_REQUIRED",
        ]).all()
        or not safe_completeness.status.isin([
            "SUPPRESSED", "BELOW TARGET", "PASS",
        ]).all()
    ):
        raise ValueError("Missing locally screened review summaries")
    suppressed_candidates = safe_candidates.status.eq("SUPPRESSED")
    if not safe_candidates.loc[
        suppressed_candidates, "patient_days"
    ].eq("suppressed").all():
        raise ValueError("Suppressed candidate counts were exposed")
    suppressed_completeness = safe_completeness.status.eq("SUPPRESSED")
    visible_columns = [
        name for name in ("before_pct", "after_pct", "change_pp",
                          "after_gap_to_target_pp")
        if name in safe_completeness
    ]
    if visible_columns and safe_completeness.loc[
        suppressed_completeness, visible_columns
    ].notna().any().any():
        raise ValueError("Suppressed completeness values were exposed")
    cases = raw.loc[raw.exam_status.eq(_REVIEW_EXAM)].copy()
    rows = []
    for r in cases.to_dict("records"):
        if r["review_status"] == "NOT_CROSS_SOURCE_REVIEW":
            raise ValueError("Cross-source case has incorrect review status")
        row = {
            "person_id": r["person_id"],
            "index_date": r["index_date"],
            "eims_echo_test_fpk": r["eims_echo_test_fpk"],
            "other_echo_test_fpk": r["other_fpk"],
            "other_source_id": r["other_source_id"],
            "source_pair_scope": r["pair_scope"],
            "screening_disposition": r["review_status"],
            "eims_recorded_datetime": r["eims_datetime"],
            "other_recorded_datetime": r["other_datetime"],
            "eims_test_description": r["eims_test_description"],
            "other_test_description": r["other_test_description"],
        }
        for metric in _VOLUME_NAMES:
            row[metric + "_would_fill_missing"] = bool(
                pd.isna(r[metric + "_saved"])
                and pd.notna(r[metric + "_staged"])
            )
        row.update({
            "clinical_disposition": None,
            "accepted_exam_fpk": None,
            "dicom_study_uid_verified": None,
            "clinical_reviewer": None,
            "review_date": None,
            "adjudication_rationale": None,
        })
        rows.append(row)
    queue_columns = [
        *_KEYS, "eims_echo_test_fpk", "other_echo_test_fpk",
        "other_source_id", "source_pair_scope", "screening_disposition",
        "eims_recorded_datetime", "other_recorded_datetime",
        "eims_test_description", "other_test_description",
        *[m + "_would_fill_missing" for m in _VOLUME_NAMES],
        "clinical_disposition", "accepted_exam_fpk",
        "dicom_study_uid_verified", "clinical_reviewer",
        "review_date", "adjudication_rationale",
    ]
    queue = pd.DataFrame(rows, columns=queue_columns)
    if len(queue) != len(cases) or queue.duplicated(_KEYS).any():
        raise ValueError("Review queue lost or duplicated patient days")
    counts = raw.review_status.value_counts()
    dispositions = pd.DataFrame([
        {"screening_disposition": name, "patient_days": int(n)}
        for name, n in sorted(counts.items())
    ])
    if int(dispositions.patient_days.sum()) != size:
        raise ValueError("Review dispositions do not reconcile")
    return MayoEchoReviewPacket(
        decision_brief_draft=_BRIEF,
        private_adjudication_queue=queue,
        private_dispositions=dispositions,
        private_volume_impact=impact,
        safe_candidate_summary=safe_candidates,
        safe_completeness=safe_completeness,
    )


def run_mayo_echo_review_packet(eng, study: dict) -> MayoEchoReviewPacket:
    """Call existing read-only provisional crosswalk once. No writes."""
    return prepare_mayo_echo_review_packet(
        run_provisional_echo_crosswalk(eng, study)
    )
