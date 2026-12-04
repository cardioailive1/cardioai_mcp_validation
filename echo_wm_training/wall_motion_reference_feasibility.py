"""Echo wall-motion reference availability on the saved provisional cohort.

This is a READ-ONLY, UNADJUDICATED inventory, NOT an examination-match
or a validation power assessment. In particular a non-null reference
in echo_analytic_phase2_eims_epic_provisional_v1 does not prove that
it belongs to the exact EIMS/Epic physical study or delivered DICOM.
The future verified reference denominator must be based on Mayo-signed
exam-identity linkage and image availability.

Private counts stay in MCP. Safe-shaped counts require cumulative
Mayo disclosure review before sharing outside the authorized workspace.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .cohort_extraction_preview import _KEYS

_STUDY = "CA-AGENTS-VAL-PHASE2"
_TARGET = "echo_analytic_phase2_eims_epic_provisional_v1"
_CATEGORICAL_REFS = (
    ("wma", "ref_wma"),
    ("lad_territory", "ref_terr_lad"),
    ("rca_territory", "ref_terr_rca"),
    ("lcx_territory", "ref_terr_lcx"),
    ("global_hypokinesis", "ref_global_hypokinesis"),
)
_NUMERIC_REFS = (("wmsi", "ref_wmsi"),)


@dataclass(repr=False)
class WallMotionReferenceFeasibility:
    """Private inventory can disclose rare outcome counts; keep in Mayo MCP."""

    private_reference_counts: pd.DataFrame = field(repr=False)
    safe_reference_counts: pd.DataFrame = field(repr=False)
    exam_match_status: str = "NOT_VERIFIED_EIMS_FPK_TO_DICOM_STUDY_IDENTITY"
    power_status: str = "NOT_ESTIMABLE_WITHOUT_VERIFIED_EXAM_MATCH_AND_CLASS_COUNTS"
    cohort_name: str = _TARGET


def _category(value):
    if pd.isna(value):
        return None
    # Normal/abnormal strings are the Echo cohort endpoint's reference labels.
    label = str(value).strip().casefold()
    return label if label in ("normal", "abnormal") else None


def _safe_counts(private: pd.DataFrame, *, n: int, threshold: int) -> pd.DataFrame:
    """Suppress all outcomes for any metric with small positive/complement.

    This handles within-metric primary/complementary suppression only;
    prior report combinations need separate cumulative disclosure approval.
    """
    rows = []
    for row in private.itertuples(index=False):
        categories = [row.n_usable, row.n_missing]
        if pd.notna(row.n_normal):
            categories.extend((row.n_normal, row.n_abnormal))
        suppress = n < threshold or any(
            (0 < count < threshold) or (0 < n - count < threshold)
            for count in categories
        )
        # For numeric WMSI the normal/abnormal fields are None.
        safe = {
            "endpoint_reference": row.endpoint_reference,
            "n_with_usable_reference": (
                "suppressed" if suppress else str(row.n_usable)
            ),
            "n_normal": (
                "suppressed" if suppress else
                (str(int(row.n_normal)) if pd.notna(row.n_normal) else "not_applicable")
            ),
            "n_abnormal": (
                "suppressed" if suppress else
                (str(int(row.n_abnormal)) if pd.notna(row.n_abnormal) else "not_applicable")
            ),
            "status": "SUPPRESSED" if suppress else "DISCLOSURE_REVIEW_REQUIRED",
            "exam_match_status": "UNVERIFIED",
        }
        rows.append(safe)
    return pd.DataFrame(rows)


def inspect_wall_motion_reference_feasibility(
    analytic: pd.DataFrame, *, expected_n: int = 1500,
    small_cell: int = 11,
) -> WallMotionReferenceFeasibility:
    """Inventory saved candidate labels, with NO assumption of exam matching."""
    if expected_n < 1 or small_cell < 1 or len(analytic) != expected_n:
        raise ValueError("Unexpected cohort cardinality")
    if not set(_KEYS).issubset(analytic):
        raise ValueError("Missing saved patient/index-date identifiers")
    keys = analytic[_KEYS].copy()
    keys["index_date"] = pd.to_datetime(keys["index_date"], errors="raise").dt.date
    if keys.isna().any().any() or keys.duplicated(_KEYS).any():
        raise ValueError("Missing or duplicate patient-day identity")
    refs = [field for _, field in _CATEGORICAL_REFS + _NUMERIC_REFS]
    # Treat absent reference columns as missing rather than fabricating values.
    source = analytic.reindex(columns=refs)
    counts = []
    masks = []
    for name, column in _CATEGORICAL_REFS:
        normalized = source[column].map(_category)
        usable = normalized.notna()
        masks.append(usable)
        counts.append({
            "endpoint_reference": name,
            "n_usable": int(usable.sum()),
            "n_normal": int(normalized.eq("normal").sum()),
            "n_abnormal": int(normalized.eq("abnormal").sum()),
            "n_missing": int((~usable).sum()),
        })
    for name, column in _NUMERIC_REFS:
        value = pd.to_numeric(source[column], errors="coerce")
        # WMSI from AHA segment scores is conventionally >= 1.0 and <= 4.0.
        usable = value.between(1.0, 4.0, inclusive="both")
        counts.append({
            "endpoint_reference": name, "n_usable": int(usable.sum()),
            "n_normal": None, "n_abnormal": None,
            "n_missing": int((~usable).sum()),
        })
    all_five = pd.concat(masks, axis=1).all(axis=1)
    counts.append({
        "endpoint_reference": "all_five_categorical_refs",
        "n_usable": int(all_five.sum()),
        "n_normal": None, "n_abnormal": None,
        "n_missing": int((~all_five).sum()),
    })
    private = pd.DataFrame(counts)
    if not (private.n_usable + private.n_missing).eq(expected_n).all():
        raise ValueError("Wall-motion references do not reconcile to cohort")
    for row in private.itertuples(index=False):
        if pd.notna(row.n_normal) and row.n_normal + row.n_abnormal != row.n_usable:
            raise ValueError("Wall-motion class totals fail reconciliation")
    return WallMotionReferenceFeasibility(
        private_reference_counts=private,
        safe_reference_counts=_safe_counts(private, n=expected_n,
                                           threshold=small_cell),
    )


def run_wall_motion_reference_feasibility(
    eng, study: dict, *, target: str = _TARGET,
) -> WallMotionReferenceFeasibility:
    """Read only the existing separate provisional table, never write."""
    if study.get("study_id") != _STUDY or target != _TARGET:
        raise ValueError("Expected named provisional Echo candidate cohort")
    analytic = eng.read_table(target)
    return inspect_wall_motion_reference_feasibility(
        analytic, expected_n=1500, small_cell=int(study.get("small_cell", 11))
    )
