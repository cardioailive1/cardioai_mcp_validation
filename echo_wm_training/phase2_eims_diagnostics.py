"""Read-only diagnosis of the conservative EIMS LV-volume overlay.

All exact counts are private MCP workspace diagnostics, including counts
below the study's minimum cell size. Only the conservatively suppressed
summary may be considered for sharing, after cumulative disclosure review.
No cohort data are written, no policy exceptions are authorized, and no
patient identifiers or measurement values appear in the aggregate tables.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .cohort_extraction_preview import _KEYS, _VOLUME_NAMES
from .phase2_stage2_preflight import (
    _OTHER_EXAMS, _REVIEW_EXAM, _SAFE_EXAM, prepare_phase2_eims_overlay,
)


_CATEGORIES = (
    "no_numeric_candidate",
    "other_source_review_missing",
    "other_source_review_saved",
    "eligible_candidate_saved",
    "new_fills",
)
_ALL_EXAMS = (_SAFE_EXAM, _REVIEW_EXAM, *sorted(_OTHER_EXAMS))


@dataclass(repr=False)
class EimsOverlayDiagnostics:
    """Exact aggregate tables remain PRIVATE inside the Mayo Cloud PC."""

    private_funnel: pd.DataFrame = field(repr=False)
    private_exam_status: pd.DataFrame = field(repr=False)
    private_method_status: pd.DataFrame = field(repr=False)
    safe_funnel: pd.DataFrame = field(repr=False)


def _aligned_frames(
    baseline: pd.DataFrame, candidates: pd.DataFrame, allowed: pd.DataFrame,
) -> pd.DataFrame:
    """Align everything by the full saved patient/index-day key, never by row order."""
    saved = baseline[_KEYS + list(_VOLUME_NAMES)].copy()
    raw_columns = _KEYS + ["exam_status"]
    for metric in _VOLUME_NAMES:
        raw_columns.extend((metric, metric + "_status"))
    raw = candidates[raw_columns].copy()
    selected = allowed[_KEYS + list(_VOLUME_NAMES)].copy()
    for frame in (saved, raw, selected):
        frame["index_date"] = pd.to_datetime(frame["index_date"]).dt.date
    combined = saved.merge(
        raw, on=_KEYS, how="left", suffixes=("_saved", "_raw"),
        indicator=True, validate="one_to_one",
    )
    if not combined["_merge"].eq("both").all() or len(combined) != len(saved):
        raise ValueError("EIMS diagnostics require exact cohort/candidate alignment")
    combined = combined.drop(columns="_merge")
    combined = combined.merge(
        selected.rename(columns={m: m + "_allowed" for m in _VOLUME_NAMES}),
        on=_KEYS, how="left", validate="one_to_one",
    )
    if len(combined) != len(saved):
        raise ValueError("EIMS diagnostics changed cohort cardinality")
    return combined


def diagnose_phase2_eims_overlay(
    baseline: pd.DataFrame, candidates: pd.DataFrame, *,
    small_cell: int = 11,
) -> EimsOverlayDiagnostics:
    """Summarize candidate availability, policy exclusions and true new fills.

    Reuse the validated conservative overlay to reject inconsistent exam
    statuses, flags, source keys or numeric values. Categories partition
    each metric's cohort patient-days exactly once.
    """
    if small_cell < 1 or len(baseline) < 1:
        raise ValueError("Invalid cohort size or small-cell threshold")
    allowed, _ = prepare_phase2_eims_overlay(baseline, candidates)
    frame = _aligned_frames(baseline, candidates, allowed)
    n = len(frame)
    safe_exam = frame["exam_status"].eq(_SAFE_EXAM)
    review_exam = frame["exam_status"].eq(_REVIEW_EXAM)

    funnels = []
    safe_rows = []
    method_rows = []
    for metric in _VOLUME_NAMES:
        existing = frame[metric + "_saved"].notna()
        raw_present = frame[metric + "_raw"].notna()
        new = raw_present & safe_exam & ~existing
        categories = {
            "no_numeric_candidate": ~raw_present,
            "other_source_review_missing": raw_present & review_exam & ~existing,
            "other_source_review_saved": raw_present & review_exam & existing,
            "eligible_candidate_saved": raw_present & safe_exam & existing,
            "new_fills": new,
        }
        category_count = {name: int(mask.sum()) for name, mask in categories.items()}
        if sum(category_count.values()) != n:
            raise ValueError("EIMS diagnostic categories do not partition the cohort")
        allowed_present = frame[metric + "_allowed"].notna()
        if not allowed_present.equals(raw_present & safe_exam):
            raise ValueError("EIMS diagnostic differs from the permitted overlay")

        before = int(existing.sum())
        added = category_count["new_fills"]
        after = before + added
        funnels.append({
            "metric": metric,
            "cohort_days": n,
            "saved_present_before": before,
            "saved_missing_before": n - before,
            "numeric_candidate_any_source": int(raw_present.sum()),
            "eligible_numeric_candidate": int((raw_present & safe_exam).sum()),
            "withheld_other_source_numeric_candidate": int(
                (raw_present & review_exam).sum()
            ),
            **category_count,
            "would_fill_missing": added,
            "present_after_provisional_overlay": after,
            "remaining_missing_after": n - after,
            "completeness_gain_pp": round(100.0 * added / n, 2),
        })
        # A public funnel is emitted only when *all* disjoint component
        # counts pass primary and complementary suppression. Publishing one
        # large component must never reveal an underlying small difference.
        releasable = all(
            (count == 0 or count >= small_cell)
            and (n - count == 0 or n - count >= small_cell)
            for count in category_count.values()
        )
        safe_rows.append({
            "metric": metric,
            **{
                name: category_count[name] if releasable else "suppressed"
                for name in _CATEGORIES
            },
            "status": "DISCLOSURE_REVIEW" if releasable else "SUPPRESSED",
        })
        status_counts = candidates[metric + "_status"].fillna(
            "<missing_status>"
        ).astype(str).value_counts()
        for status, count in status_counts.items():
            method_rows.append({
                "metric": metric, "candidate_status": status,
                "patient_days": int(count),
            })

    exams = frame.exam_status.value_counts()
    private_exams = pd.DataFrame([
        {"exam_status": status, "patient_days": int(exams.get(status, 0))}
        for status in _ALL_EXAMS
    ])
    return EimsOverlayDiagnostics(
        private_funnel=pd.DataFrame(funnels),
        private_exam_status=private_exams,
        private_method_status=pd.DataFrame(method_rows),
        safe_funnel=pd.DataFrame(safe_rows),
    )
