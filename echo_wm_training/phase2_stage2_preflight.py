"""Clinical-signoff-gated echo Phase 2 Step 2 preparation; NO writes.

Prepare a conservative in-memory copy of the EXISTING saved cohort using
the staged EIMS-first volume candidates. This is NOT production extraction,
a reference standard, an authorization to rebuild, or readiness to score.

Only a *single EIMS TTE with no other same-day source TTE* is tentatively
eligible in this pre-approval scenario. One EIMS test plus Epic/another
source requires clinical exam review and is withheld. Do not use "unique
EIMS FPK" alone to equate the source test to the future DICOM study.
Prior observed cohort values are never silently replaced.

Return privacy-gated aggregates to the user; keep the private DataFrame
with person_id/index_date/clinical results in the Mayo Cloud PC. Review
complementary and cumulative disclosure before sharing aggregates.
"""
from __future__ import annotations

import pandas as pd

from cardioai_mcp.config import load_cohort
from .cohort_extraction_preview import (
    _KEYS, _VOLUME_NAMES, compare_echo_completeness,
    suppress_completeness_comparison,
)
from .eims_first_extractor import run_eims_first_extraction_preview


_SAFE_EXAM = "single_eims_only_candidate"
_REVIEW_EXAM = "single_eims_other_source_review"
_OTHER_EXAMS = {
    "no_conventional_tte",
    "no_eims_tte",
    "multiple_eims_tests_review",
}


def prepare_phase2_eims_overlay(
    baseline: pd.DataFrame, candidates: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return PRIVATE (overlay candidates, exam statuses); does not write.

    The output is one candidate row per existing person/index-day.
    Same-day source conflicts and unknown exam statuses fail closed.
    """
    required = set(_KEYS + ["exam_status"])
    for metric in _VOLUME_NAMES:
        required.update({
            metric, metric + "_status", metric + "_method_tier",
            metric + "_requires_exam_review"
        })
    if not required.issubset(candidates):
        raise ValueError("Missing EIMS candidate review/status columns")
    if not set(_KEYS + list(_VOLUME_NAMES)).issubset(baseline):
        raise ValueError("Missing saved cohort keys or baseline volume columns")

    c = baseline[_KEYS].copy()
    c.index_date = pd.to_datetime(c.index_date).dt.date
    p = candidates[list(_KEYS) + sorted(required - set(_KEYS))].copy()
    p.index_date = pd.to_datetime(p.index_date).dt.date
    if (c[_KEYS].isna().any().any() or p[_KEYS].isna().any().any()
            or c.duplicated(_KEYS).any() or p.duplicated(_KEYS).any()
            or len(c) != len(p)):
        raise ValueError("Cohort and candidates must have unique matching keys")
    # Exact key equality, not merely equal row counts.
    match = c.merge(p[_KEYS], how="outer", on=_KEYS, indicator=True)
    if not match["_merge"].eq("both").all():
        raise ValueError("Candidates are not aligned to the saved cohort")

    known = {_SAFE_EXAM, _REVIEW_EXAM} | _OTHER_EXAMS
    if p.exam_status.isna().any() or not p.exam_status.isin(known).all():
        raise ValueError("Unrecognized EIMS examination status")
    selected = p.exam_status.eq(_SAFE_EXAM)
    held_other = p.exam_status.eq(_REVIEW_EXAM)
    for metric in _VOLUME_NAMES:
        value = pd.to_numeric(p[metric], errors="coerce")
        raw_present = p[metric].notna()
        if (raw_present & value.isna()).any():
            raise ValueError("Nonnumeric EIMS candidate volume")
        flagged = p[metric + "_requires_exam_review"]
        if flagged.isna().any() or not flagged.isin([True, False]).all():
            raise ValueError("Missing/invalid exam-review flag")
        if ((flagged.astype(bool) != held_other)).any():
            raise ValueError("Exam review flag inconsistent with source status")
        # A numeric candidate must have a recognized method-tier status.
        status = p[metric + "_status"].fillna("")
        method = p[metric + "_method_tier"]
        inconsistent = raw_present & (
            ~status.str.endswith("_candidate")
            | method.isna()
        )
        if inconsistent.any():
            raise ValueError("Candidate volume lacks a valid method status")
        if (raw_present & ~p.exam_status.isin([_SAFE_EXAM, _REVIEW_EXAM])).any():
            raise ValueError("Candidate on ambiguous/non-EIMS source examination")
        # This intentionally eliminates the value from *unapproved* days.
        # Reconsider only after the signed same-day-source selection rule.
        p[metric] = value.where(selected)
    counts = [
        {"exam_policy": "single_eims_only_provisional",
         "patient_days": int(selected.sum())},
        {"exam_policy": "other_source_or_ambiguous_withheld",
         "patient_days": int((~selected).sum())},
    ]
    return p[_KEYS + list(_VOLUME_NAMES)], pd.DataFrame(counts)


def suppress_phase2_exam_policy(
    statuses: pd.DataFrame, *, small_cell: int = 11
) -> pd.DataFrame:
    if small_cell < 1 or len(statuses) != 2:
        raise ValueError("Invalid examination policy summary")
    nums = statuses["patient_days"].tolist()
    if any(not isinstance(n, int) or n < 0 for n in nums):
        raise ValueError("Invalid examination policy counts")
    out = statuses.copy()
    if any(0 < n < small_cell for n in nums):
        out["patient_days"] = "suppressed"
    else:
        out["patient_days"] = out["patient_days"].astype(str)
    return out


def phase2_nonimage_readiness(
    analytic: pd.DataFrame, *, expected_n: int = 1500
) -> pd.DataFrame:
    """Conservative status-only preflight, not a signed validation gate.

    Avoid publishing small or complementary missing-reference counts.
    Source and model-image identity are deliberately NOT claimed.
    """
    required = {"person_id", "index_date", "lvef_expert", "age", "gender"}
    if not required.issubset(analytic):
        raise ValueError("Missing fields required by the EF validation preflight")
    if expected_n < 1:
        raise ValueError("Expected cohort size must be positive")
    keys = analytic[["person_id", "index_date"]].copy()
    keys.index_date = pd.to_datetime(keys.index_date).dt.date
    unique = (not keys.isna().any().any() and not keys.duplicated().any())
    expected = len(analytic) == expected_n

    lvef = pd.to_numeric(analytic.lvef_expert, errors="coerce")
    lvef_valid = lvef.notna().all() and lvef.between(1, 100).all()
    age_valid = (pd.to_numeric(analytic.age, errors="coerce")
                 .ge(18).all())
    gender_valid = analytic.gender.notna().all()
    def status(value):
        return "CHECK_OK" if value else "REVIEW_IN_MCP"
    return pd.DataFrame([
        {"check": "saved_cohort_cardinality", "status": status(unique and expected)},
        {"check": "expert_lvef_numeric_source", "status": status(lvef_valid)},
        {"check": "adult_age", "status": status(age_valid)},
        {"check": "sex_recorded", "status": status(gender_valid)},
        {"check": "signed_model_specific_exceptions_and_EIMS_policy",
         "status": "AWAIT_SIGNED_CLINICAL_DECISION"},
        {"check": "EIMS_FPK_to_DICOM_exam_crosswalk",
         "status": "AWAIT_MAYO_IMAGE_DELIVERY_AND_VERIFICATION"},
        {"check": "wall_motion_reference_and_power",
         "status": "AWAIT_CLINICAL_REFERENCE_ADJUDICATION"},
        {"check": "cohort_rebuild_and_validation_scoring",
         "status": "NOT_AUTHORIZED_BY_PREFLIGHT"},
    ])


def run_phase2_stage2_preflight(eng, study: dict):
    """Return (PRIVATE in-memory analytic what-if, safe completeness,
    safe exam-policy summary, conservative non-image checklist).

    Reads saved echo_analytic and Mayo FACT/DIM sources ONLY. No write,
    save_view, dataset creation, changes to cohort config, or scoring.
    """
    if study.get("study_id") != "CA-AGENTS-VAL-PHASE2":
        raise ValueError("Unexpected study_id")
    analytic = eng.read_table("echo_analytic")
    private, _old_preview = run_eims_first_extraction_preview(eng, study)
    overlay, exam_policy = prepare_phase2_eims_overlay(analytic, private)
    report, private_whatif = compare_echo_completeness(
        load_cohort("echo"), analytic, overlay
    )
    small_cell = int(study.get("small_cell", 11))
    return (
        private_whatif,
        suppress_completeness_comparison(
            report, cohort_size=len(analytic), small_cell=small_cell
        ),
        suppress_phase2_exam_policy(exam_policy, small_cell=small_cell),
        phase2_nonimage_readiness(analytic),
    )
