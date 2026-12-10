"""Schema-only checks against signed Echo section-5 contract, synthetic files."""
from pathlib import Path

import pandas as pd
import pytest

from echo_wm_training import adam_section5_schema_check as check


def _fixture(tmp_path: Path):
    # Zero-row synthetic files are enough: this check must inspect ONLY schema.
    pd.DataFrame(columns=check._PAIR_COLUMNS).to_parquet(
        tmp_path / "03_cross_source_pairs.parquet", index=False
    )
    pd.DataFrame(columns=check._TESTS).to_parquet(
        tmp_path / "02_source_test_records.parquet", index=False
    )


def test_column_only_check_reports_renames_and_missing_lvef(tmp_path, monkeypatch):
    _fixture(tmp_path)

    def no_rows(*args, **kwargs):
        raise AssertionError("Must never load a patient row")

    monkeypatch.setattr(pd, "read_parquet", no_rows)
    names = check.pair_column_names(tmp_path)
    assert names == tuple(check._PAIR_COLUMNS)
    result = check.inspect_adam_section5_schema(tmp_path)
    epic = result.set_index(["input", "exam_match_column"])
    assert epic.loc[("epic", "performed_ts"), "export_column"] == "exam_datetime"
    assert epic.loc[("eims", "eims_ts"), "export_column"] == "exam_datetime"
    assert epic.loc[("epic", "patient_id"), "export_column"] == "person_id"
    assert epic.loc[("eims", "record_id"), "export_column"] == "echo_test_fpk"
    assert epic.loc[("epic", "lvef"), "status"] == "OPTIONAL_LVEF_NOT_EXPORTED"
    assert epic.loc[("index_study", "signed_ts"), "status"] == (
        "REQUIRES_SIGNED_REPORT_SOURCE_AND_QUALITY"
    )


def test_missing_required_export_column_fails_closed(tmp_path):
    _fixture(tmp_path)
    path = tmp_path / "03_cross_source_pairs.parquet"
    pd.DataFrame(columns=check._PAIR_COLUMNS[:-1]).to_parquet(path, index=False)
    with pytest.raises(ValueError, match="missing export columns"):
        check.inspect_adam_section5_schema(tmp_path)


def test_missing_source_columns_fails_closed(tmp_path):
    _fixture(tmp_path)
    path = tmp_path / "02_source_test_records.parquet"
    pd.DataFrame(columns=check._TESTS[:-1]).to_parquet(path, index=False)
    with pytest.raises(ValueError, match="missing export columns"):
        check.inspect_adam_section5_schema(tmp_path)


def test_refuses_symlink_parquet(tmp_path):
    _fixture(tmp_path)
    original = tmp_path / "03_cross_source_pairs.parquet"
    alias = tmp_path / "copy.parquet"
    alias.symlink_to(original)
    with pytest.raises(ValueError, match="regular Parquet"):
        check._schema_columns(tmp_path, alias.name)
