"""Read-only, schema-only comparison of Adam's export with signed Echo 5a.

The *clinical matching implementation* lives in PR #133:
cardioailive1/cardioai_mcp_validation/echo_wm_training/exam_match.py.
Do not replicate matching rules here. This module only describes which
source column names must be renamed before using that approved code.

No parquet record batches are read; no patient data, row counts, or samples
are printed. No files, BigQuery tables, or cohort versions are written.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from .adam_exam_identity_export import _PAIRS, _TESTS

_PAIR_FILE = "03_cross_source_pairs.parquet"
_SOURCE_FILE = "02_source_test_records.parquet"
_PAIR_COLUMNS = [*_PAIRS, "minute_rule_status"]

# Contract at the top of the SIGNED exam_match.py (PR #133, Dec 9, 2026):
# epic: patient_id, record_id, exam_date, exam_type, performed_ts, [lvef]
# eims: patient_id, record_id, exam_date, exam_type, eims_ts, [lvef]
# A renaming plan only; this code neither runs nor re-implements match_exams.
_MAPPINGS = {
    "epic": {
        "patient_id": "person_id",
        "record_id": "echo_test_fpk",
        "exam_date": "index_date",
        "exam_type": "test_description",
        "performed_ts": "exam_datetime",
        "lvef": None,
    },
    "eims": {
        "patient_id": "person_id",
        "record_id": "echo_test_fpk",
        "exam_date": "index_date",
        "exam_type": "test_description",
        "eims_ts": "exam_datetime",
        "lvef": None,
    },
}
# Additional reference-data requirements for signed index_study():
_INDEX_REQUIRED = (
    "patient_id", "report_id", "exam_date", "signed_ts",
    "exam_type", "complete", "image_quality",
)
_INDEX_OPTIONAL = ("contrast", "amends_report_id")


def _schema_columns(folder: Path, filename: str) -> list[str]:
    path = folder / filename
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected an existing regular Parquet file: {filename}")
    names = pq.read_schema(path).names  # reads footer/schema, NOT patient rows
    if len(names) != len(set(names)):
        raise ValueError(f"Duplicate schema column names in {filename}")
    return names


def inspect_adam_section5_schema(review_dir: str | Path) -> pd.DataFrame:
    """Status rows about column names ONLY, never patient data or counts."""
    folder = Path(review_dir)
    pairs = _schema_columns(folder, _PAIR_FILE)
    source = _schema_columns(folder, _SOURCE_FILE)
    required = set(_PAIR_COLUMNS)
    if not required.issubset(pairs):
        raise ValueError("03_cross_source_pairs.parquet is missing export columns")
    if not set(_TESTS).issubset(source):
        raise ValueError("02_source_test_records.parquet is missing export columns")

    result = []
    for kind, mapping in _MAPPINGS.items():
        for dest, orig in mapping.items():
            result.append({
                "input": kind, "exam_match_column": dest,
                "export_column": orig or "(not exported)",
                "status": (
                    "AVAILABLE_RENAME_REQUIRED" if orig in source
                    else "OPTIONAL_LVEF_NOT_EXPORTED"
                ),
            })
    for name in _INDEX_REQUIRED:
        result.append({
            "input": "index_study", "exam_match_column": name,
            "export_column": "(not exported)",
            "status": "REQUIRES_SIGNED_REPORT_SOURCE_AND_QUALITY",
        })
    for name in _INDEX_OPTIONAL:
        result.append({
            "input": "index_study", "exam_match_column": name,
            "export_column": "(not exported)",
            "status": "OPTIONAL_NEEDS_VERIFIED_SOURCE",
        })
    return pd.DataFrame(result)


def pair_column_names(review_dir: str | Path) -> tuple[str, ...]:
    """Return ONLY 03 Parquet schema column names, no row access."""
    return tuple(_schema_columns(Path(review_dir), _PAIR_FILE))


def print_section5_schema_check(review_dir: str | Path) -> None:
    """Safe to copy as column-only output; do NOT print any record values."""
    cols = pair_column_names(review_dir)
    print("03_cross_source_pairs.parquet columns only:")
    for col in cols:
        print(f"  {col}")
    print("\nSigned exam_match.py column contract versus export:")
    print(inspect_adam_section5_schema(review_dir).to_string(index=False))
    print("\nNotes:")
    print("  Source field test_row_source_id identifies Epic vs EIMS; it is NOT an exam_match input.")
    print("  LVEF is absent in this export. Do not infer an LVEF agreement pass.")
    print("  Signed-report fields required by index_study are absent from this export.")
    print("  Do not set timestamp_rule_confirmed=True until Adam confirms it.")
    print("  No source data have been renamed, written or clinically matched.")
