"""Read-only source-column adapter for the signed Echo section-5 exam matching.

This module ONLY renames existing Mayo EIMS/Epic source columns to the
explicit input contract in PR #133's `echo_wm_training.exam_match`.
It MUST NOT duplicate match_exams/index_study or infer clinical identity.
No BigQuery writes, data files, counts, clinical matches or scoring.

Source: Adam's restricted 02_source_test_records.parquet. Actual data stays
inside approved MCP; callers must not print or export returned DataFrames.
"""
from __future__ import annotations

import pandas as pd

_EPIC = "47918"
_EIMS = "12315"
_KEYS = ["person_id", "index_date"]
_SOURCE_REQUIRED = {
    "person_id", "index_date", "echo_test_fpk", "exam_datetime",
    "test_description", "test_row_source_id",
}
_COMMON_RENAME = {
    "person_id": "patient_id",
    "echo_test_fpk": "record_id",
    "index_date": "exam_date",
    "test_description": "exam_type",
}
_SIGNED_EPIC = [
    "patient_id", "record_id", "exam_date", "exam_type", "performed_ts",
]
_SIGNED_EIMS = [
    "patient_id", "record_id", "exam_date", "exam_type", "eims_ts",
]


def adapt_source_records_for_signed_exam_match(
    source_records: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create ONLY the two in-memory tables expected by PR #133.

    Safeguards:
    - Retain original test descriptions (no invented TTE classifications).
    - Refuse missing/contradictory record identities, dates and timestamps.
    - Withhold any patient-day with a third source rather than silently
      letting the two-source matcher treat an ambiguous day as unique.
    - Do NOT provide LVEF. It requires separately verified exam-level source
      values. Neither this adapter nor the exported evidence contains them.
    - Never assert timestamp approval, clinical review or scoring permission.
    """
    if not _SOURCE_REQUIRED.issubset(source_records):
        raise ValueError("Missing required Mayo source-test column names")
    if source_records.empty:
        raise ValueError("Source-test evidence is empty")
    src = source_records.copy(deep=True)
    # Source IDs are database provenance strings, not exam or clinical IDs.
    src["test_row_source_id"] = src["test_row_source_id"].astype("string").str.strip()
    if src[list(_SOURCE_REQUIRED)].isna().any().any():
        raise ValueError("Missing source test identity, date or timestamp")
    if src.duplicated(
        ["person_id", "index_date", "test_row_source_id", "echo_test_fpk"]
    ).any():
        raise ValueError("Repeated source test identity in evidence")
    src["index_date"] = pd.to_datetime(src["index_date"], errors="raise").dt.date
    src["exam_datetime"] = pd.to_datetime(src["exam_datetime"], errors="raise")
    if src["index_date"].isna().any() or src["exam_datetime"].isna().any():
        raise ValueError("Invalid exam date or timestamp")
    if not src["exam_datetime"].dt.date.eq(src["index_date"]).all():
        raise ValueError("Source performed date disagrees with index_date")
    # A third same-day TTE source makes the day ambiguous. Exclude from BOTH
    # feeds (not just the extra row) and leave it in the private evidence
    # package for human review. This is an input safety rule, NOT matching.
    other = src.loc[
        ~src["test_row_source_id"].isin([_EPIC, _EIMS]),
        _KEYS,
    ].drop_duplicates()
    if not other.empty:
        conflict = src[_KEYS].merge(
            other.assign(_conflict=True), on=_KEYS, how="left",
            validate="many_to_one",
        )
        # Left-only rows have NA; matched conflicting days have True.
        # Avoid bitwise ~ on object/nullable arrays: it yields -1/-2
        # integers instead of a positional boolean mask.
        keep = conflict["_conflict"].isna().to_numpy(dtype=bool)
        src = src.loc[keep].copy()

    def mapped(source_id: str, time_field: str, expected: list[str]):
        frame = src.loc[src["test_row_source_id"].eq(source_id)].copy()
        if frame.empty:
            return pd.DataFrame(columns=expected)
        frame = frame.rename(columns={**_COMMON_RENAME, "exam_datetime": time_field})
        return frame[expected].reset_index(drop=True)

    return (
        mapped(_EPIC, "performed_ts", _SIGNED_EPIC),
        mapped(_EIMS, "eims_ts", _SIGNED_EIMS),
    )
