"""Synthetic-only tests of EIMS source wall-motion discovery (not reference adjudication)."""
import pandas as pd
import pytest

from cardioai_mcp.config import load_study
from echo_wm_training.eims_structured_wm_audit import (
    structured_wm_source_sql,
    structured_wm_type_metadata_sql,
    protect_structured_wm_counts,
)


def _row(**changes):
    row = dict(
        cohort_days=1500,
        no_eims_tte=40,
        multiple_eims_ttes=30,
        one_eims_with_segment_candidate=520,
        one_eims_with_non_index_candidate=140,
        one_eims_numeric_wmsi_only=300,
        one_eims_no_named_candidate=470,
    )
    row.update(changes)
    return pd.DataFrame([row])


def test_metadata_query_exposes_only_nonpatient_result_dictionary():
    sql = structured_wm_type_metadata_sql(load_study()["modality"])
    assert "DIM_ECHO_TEST_RESULT_TYPE" in sql
    assert "SELECT DISTINCT" in sql
    assert "result_name" in sql and "result_description" in sql
    assert "REGEXP_CONTAINS" in sql
    assert "FACT_ECHO_RESULTS" not in sql
    assert "echo_analytic" not in sql
    assert "ECHO_RESULT_VALUE" not in sql
    for write in ("CREATE TABLE", "UPDATE ", "DELETE ", "INSERT ", "MERGE "):
        assert write not in sql.upper()


def test_result_query_requires_same_fpk_and_eims_test_and_result_provenance():
    sql = structured_wm_source_sql(
        load_study()["modality"],
        start="2012-01-01", end="2023-12-31",
    )
    assert "WITH cohort AS" in " ".join(sql.split())
    assert "source_tests AS" in sql
    assert "FROM source_tests s" in sql
    assert "FROM cohort c" in sql
    assert "FACT_ECHO_TEST" in sql
    assert "FACT_ECHO_RESULTS" in sql
    assert "DIM_ECHO_TEST_RESULT_TYPE" in sql
    assert "CAST(et.ECHO_TEST_FPK AS STRING) = s.echo_test_fpk" in sql
    assert "CAST(x.ECHO_TEST_FPK AS STRING) = e.echo_test_fpk" in sql
    assert "CAST(et.ROW_SOURCE_ID AS STRING)" in sql
    assert "CAST(x.ROW_SOURCE_ID AS STRING)" in sql
    assert "'12315'" in sql
    assert "WHERE n.n_eims_tests = 1" in sql
    assert "COUNT(DISTINCT e.echo_test_fpk)" in sql
    assert "AS one_eims_numeric_wmsi_only" in sql
    assert "one_eims_with_segment_candidate" in sql
    assert "one_eims_no_named_candidate" in sql
    assert "LEFT JOIN flags f" in sql
    assert "SELECT COUNT(*) AS cohort_days" in sql
    assert "RLIKE" not in sql
    assert "SELECT *" not in sql
    for write in ("CREATE TABLE", "UPDATE ", "DELETE ", "INSERT ", "MERGE "):
        assert write not in sql.upper()


def test_safe_aggregate_synthetic_full_partition():
    out = protect_structured_wm_counts(_row())
    assert set(out.columns) == {"measure", "patient_days"}
    by_name = out.set_index("measure").patient_days
    assert by_name["cohort_days"] == "1500"
    assert by_name["one_eims_with_segment_candidate"] == "520"
    assert by_name["one_eims_no_named_candidate"] == "470"


def test_small_group_suppresses_everything_to_prevent_subtraction():
    # Move a 5-person group to a larger mutually exclusive group,
    # while keeping the total unchanged.
    for sample in (
        _row(no_eims_tte=5, one_eims_no_named_candidate=505),
        _row(one_eims_numeric_wmsi_only=6,
             one_eims_with_segment_candidate=814),
        _row(multiple_eims_ttes=0, one_eims_no_named_candidate=500),
    ):
        result = protect_structured_wm_counts(sample)
        if sample.iloc[0].multiple_eims_ttes == 0:
            assert result.set_index("measure").patient_days[
                "multiple_eims_ttes"
            ] == "0"
        else:
            assert (result.patient_days == "suppressed").all()


def test_fail_closed_when_group_counts_do_not_partition():
    with pytest.raises(ValueError, match="partition"):
        protect_structured_wm_counts(_row(no_eims_tte=41))
    with pytest.raises(ValueError, match="Invalid"):
        protect_structured_wm_counts(_row(no_eims_tte=-1))
    with pytest.raises(ValueError, match="Expected"):
        protect_structured_wm_counts(_row().drop(columns="cohort_days"))
    with pytest.raises(ValueError, match="small_cell"):
        protect_structured_wm_counts(_row(), small_cell=0)
    with pytest.raises(ValueError, match="window"):
        structured_wm_source_sql(load_study()["modality"],
                                 start="2024-01-01", end="2023-12-31")
