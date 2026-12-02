"""Read-only analysis of signed cross-source TTE time offsets and recording patterns.

Works from the existing EimsTimingEncounterDiagnostics: NO new BigQuery
query, NO saved cohort changes, NO test matching or clinical adjudication.
A shared date/minute/description does not establish one physical exam.
Patient-level and exact-count frames stay inside Mayo MCP.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .cohort_extraction_preview import _KEYS, _VOLUME_NAMES
from .eims_timing_encounter_diagnostic import (
    EimsTimingEncounterDiagnostics, run_eims_timing_encounter_diagnostic,
)

_ORIENTATION = (
    "same_timestamp",
    "other_later_within_60s", "other_earlier_within_60s",
    "other_later_61s_to_5m", "other_earlier_61s_to_5m",
    "other_later_over_5m", "other_earlier_over_5m",
    "timestamp_missing",
)
_PRECISION = (
    "both_on_minute", "eims_on_minute_only",
    "other_on_minute_only", "neither_on_minute", "timestamp_missing",
)
_DESCRIPTION = ("same_normalized_description", "different_descriptions",
                "description_missing")
_IDENTIFIER = ("same_populated", "different_populated", "not_comparable")
_PROXIMITY = ("within_60s_including_identical", "over_60s_or_missing")


@dataclass(repr=False)
class EimsTimestampConsistency:
    """Never print private frames or unsuppressed counts outside Mayo MCP."""

    private_pairs: pd.DataFrame = field(repr=False)
    private_signed_offsets: pd.DataFrame = field(repr=False)
    private_minute_boundaries: pd.DataFrame = field(repr=False)
    private_descriptions: pd.DataFrame = field(repr=False)
    private_accessions: pd.DataFrame = field(repr=False)
    private_orders: pd.DataFrame = field(repr=False)
    private_source_provenance: pd.DataFrame = field(repr=False)
    private_repeat_sequences: pd.DataFrame = field(repr=False)
    private_repeat_gaps: pd.DataFrame = field(repr=False)
    private_volume_by_orientation: pd.DataFrame = field(repr=False)
    safe_proximity: pd.DataFrame = field(repr=False)


def _text(value) -> str | None:
    if pd.isna(value):
        return None
    result = " ".join(str(value).split()).casefold()
    return result or None


def _id(value) -> str | None:
    return None if pd.isna(value) else str(value).strip() or None


def _id(value) -> str | None:
    return None if pd.isna(value) else str(value).strip() or None


def _identifier_relation(a, b) -> str:
    one, two = _id(a), _id(b)
    if one is None or two is None:
        return "not_comparable"
    return "same_populated" if one == two else "different_populated"


def _offset(a, b):
    """other source - EIMS; sign conveys *recorded* ordering only."""
    first = pd.to_datetime(a, errors="coerce")
    second = pd.to_datetime(b, errors="coerce")
    if pd.isna(first) or pd.isna(second):
        return None, None, None
    if (first.tzinfo is None) != (second.tzinfo is None):
        raise ValueError("Incompatible timestamp timezone semantics")
    return float((second - first).total_seconds()), first, second


def _orientation(seconds: float | None) -> str:
    if seconds is None:
        return "timestamp_missing"
    if seconds == 0:
        return "same_timestamp"
    direction = "other_later" if seconds > 0 else "other_earlier"
    amount = abs(seconds)
    if amount <= 60:
        return direction + "_within_60s"
    if amount <= 300:
        return direction + "_61s_to_5m"
    return direction + "_over_5m"


def _precision(a, b) -> str:
    if a is None or b is None:
        return "timestamp_missing"
    first = a.second == 0 and a.microsecond == 0 and a.nanosecond == 0
    second = b.second == 0 and b.microsecond == 0 and b.nanosecond == 0
    if first and second:
        return "both_on_minute"
    if first:
        return "eims_on_minute_only"
    if second:
        return "other_on_minute_only"
    return "neither_on_minute"


def _description(a, b) -> str:
    first, second = _text(a), _text(b)
    if first is None or second is None:
        return "description_missing"
    return ("same_normalized_description" if first == second
            else "different_descriptions")


def _tally(frame: pd.DataFrame, column: str, labels: tuple[str, ...]) -> pd.DataFrame:
    counts = frame[column].value_counts(dropna=False) if not frame.empty else pd.Series(dtype=int)
    result = pd.DataFrame([
        {column: label, "patient_days": int(counts.get(label, 0))}
        for label in labels
    ])
    if int(result.patient_days.sum()) != len(frame):
        raise ValueError("Timestamp diagnostic partition failed reconciliation")
    return result


def _safe_proximity(frame: pd.DataFrame, *, small_cell: int) -> pd.DataFrame:
    """Binary complement with primary+complementary suppression.

    This is one *candidate* aggregate for cumulative disclosure review,
    not a way to reconstruct any small groups from previous reports.
    """
    if small_cell < 1:
        raise ValueError("small_cell must be positive")
    n = len(frame)
    close = int(frame.orientation.isin(
        ("same_timestamp", "other_later_within_60s", "other_earlier_within_60s")
    ).sum())
    far = n - close
    safe = n > 0 and all(k == 0 or k >= small_cell for k in (close, far))
    return pd.DataFrame([
        {"time_group": name,
         "patient_days": str(value) if safe else "suppressed",
         "status": ("DISCLOSURE_REVIEW_REQUIRED" if safe else "SUPPRESSED")}
        for name, value in zip(_PROXIMITY, (close, far))
    ])


def diagnose_eims_timestamp_consistency(
    timing: EimsTimingEncounterDiagnostics, *, small_cell: int = 11,
) -> EimsTimestampConsistency:
    """Compare single cross-source pairs only; retain other rows for review."""
    pairs = timing.private_pairs.copy(deep=True)
    required = set(_KEYS + [
        "eims_fpk", "other_fpk", "other_source_id", "eims_datetime",
        "other_datetime", "eims_test_description", "other_test_description",
        "eims_accession", "other_accession", "eims_order", "other_order",
        "competing_records",
    ])
    if pairs.empty:
        pairs = pd.DataFrame(columns=sorted(required))
    if not required.issubset(pairs):
        raise ValueError("Timing diagnostic does not expose expected pair fields")
    if pairs.competing_records.isna().any():
        raise ValueError("Missing competing-record disposition")
    singles = pairs.loc[pairs.competing_records.eq(False)].copy()
    if singles.duplicated(_KEYS).any():
        raise ValueError("One-to-one cross-source comparison is not unique by patient/day")
    rows = []
    for pair in singles.to_dict("records"):
        gap, first, other = _offset(pair["eims_datetime"], pair["other_datetime"])
        result = dict(pair)
        result.update({
            "signed_other_minus_eims_seconds": gap,
            "orientation": _orientation(gap),
            "minute_boundary_pattern": _precision(first, other),
            "description_agreement": _description(
                pair["eims_test_description"], pair["other_test_description"]
            ),
            "accession_relation": _identifier_relation(
                pair["eims_accession"], pair["other_accession"]
            ),
            "order_relation": _identifier_relation(
                pair["eims_order"], pair["other_order"]
            ),
        })
        rows.append(result)
    detailed = pd.DataFrame(rows, columns=list(singles.columns) + [
        "signed_other_minus_eims_seconds", "orientation",
        "minute_boundary_pattern", "description_agreement",
        "accession_relation", "order_relation",
    ])
    repeats = timing.private_same_source_sequences.copy(deep=True)
    if repeats.empty:
        repeats = pd.DataFrame(columns=_KEYS + [
            "source_id", "first_fpk", "second_fpk",
            "gap_seconds", "time_bin", "encounter_relation",
        ])
    needed_repeat = set(_KEYS + ["source_id", "first_fpk", "second_fpk",
                                 "gap_seconds", "time_bin"])
    if not needed_repeat.issubset(repeats):
        raise ValueError("Missing same-source repeat evidence")
    # Sequence rows are record-to-record transitions, NOT unique patient days.
    repeat_summary = pd.DataFrame([
        {"time_bin": label, "record_transitions": int(
            repeats.time_bin.value_counts().get(label, 0)
        )}
        for label in ("same_timestamp", "within_60_seconds", "within_5_minutes",
                      "within_30_minutes", "within_2_hours", "over_2_hours",
                      "timestamp_missing")
    ])
    impact = timing.private_days.copy(deep=True)
    if not set(_KEYS).issubset(impact) or impact.duplicated(_KEYS).any():
        raise ValueError("Invalid saved cohort identity for volume impact")
    columns = _KEYS + [m + "_withheld_missing" for m in _VOLUME_NAMES]
    if not set(columns).issubset(impact):
        raise ValueError("Missing staged withheld-volume flags")
    aligned = detailed.merge(
        impact[columns], on=_KEYS, how="left", validate="one_to_one",
        indicator=True,
    )
    if not aligned["_merge"].eq("both").all():
        raise ValueError("Unaligned timestamp-to-volume impact")
    volume = []
    for metric in _VOLUME_NAMES:
        flags = aligned[metric + "_withheld_missing"]
        if flags.isna().any():
            raise ValueError("Missing withheld volume indicator")
        counts = aligned.loc[flags.eq(True)].orientation.value_counts()
        volume.extend({
            "metric": metric, "orientation": category,
            "patient_days": int(counts.get(category, 0))
        } for category in _ORIENTATION)
    # Normalize missing provenance first so the unknown group reconciles.
    source_frame = detailed[["other_source_id"]].copy()
    source_frame["other_source_id"] = source_frame.other_source_id.map(
        lambda value: _id(value) or "unknown"
    )
    private_source = _tally(
        source_frame, "other_source_id",
        tuple(sorted(source_frame.other_source_id.unique())),
    ) if not detailed.empty else pd.DataFrame(
        columns=["other_source_id", "patient_days"]
    )
    return EimsTimestampConsistency(
        private_pairs=detailed,
        private_signed_offsets=_tally(detailed, "orientation", _ORIENTATION),
        private_minute_boundaries=_tally(detailed, "minute_boundary_pattern", _PRECISION),
        private_descriptions=_tally(detailed, "description_agreement", _DESCRIPTION),
        private_accessions=_tally(detailed, "accession_relation", _IDENTIFIER),
        private_orders=_tally(detailed, "order_relation", _IDENTIFIER),
        private_source_provenance=private_source,
        private_repeat_sequences=repeats,
        private_repeat_gaps=repeat_summary,
        private_volume_by_orientation=pd.DataFrame(volume),
        safe_proximity=_safe_proximity(detailed, small_cell=small_cell),
    )


def run_eims_timestamp_consistency(
    eng, study: dict, *, small_cell: int | None = None,
) -> EimsTimestampConsistency:
    """Run existing read-only TTE source extract; no writes or new SQL joins."""
    threshold = int(study.get("small_cell", 11)) if small_cell is None else small_cell
    timing = run_eims_timing_encounter_diagnostic(eng, study, small_cell=threshold)
    return diagnose_eims_timestamp_consistency(timing, small_cell=threshold)
