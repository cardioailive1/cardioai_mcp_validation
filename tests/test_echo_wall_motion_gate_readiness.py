"""Synthetic-only tests; no Mayo clinical records or identifiers."""
import pandas as pd
import pytest

from echo_wm_training.wall_motion_gate_readiness import (
    FIELDS, saved_reference_sql, source_reference_sql, safe_counts,
)


def _saved(**kw):
    row = {
        "cohort_days": 200,
        "saved_ref_wma": 150,
        "saved_wma_normal": 90,
        "saved_wma_abnormal": 60,
        "saved_ref_terr_lad": 130,
        "saved_ref_terr_rca": 130,
        "saved_ref_terr_lcx": 120,
        "saved_ref_global_hypokinesis": 150,
        "saved_ref_wmsi": 135,
    }
    row.update(kw)
    return pd.DataFrame([row])


def _source(**kw):
    row = {
        "cohort_days": 200, "source_no_record": 30,
        "source_single_record": 140, "source_multiple_or_duplicate": 30,
        "source_candidate_ref_wma": 100,
        "source_candidate_ref_terr_lad": 96,
        "source_candidate_ref_terr_rca": 98,
        "source_candidate_ref_terr_lcx": 95,
        "source_candidate_ref_global_hypokinesis": 100,
        "source_candidate_ref_wmsi": 95,
        "source_candidate_all_flags": 80,
    }
    row.update(kw)
    return pd.DataFrame([row])


def test_saved_sql_is_aggregate_only_and_uses_saved_reference_fields():
    sql = saved_reference_sql(start="2012-01-01", end="2023-12-31")
    assert "FROM {{work}}.echo_analytic" in sql
    assert "COUNT(*) AS cohort_days" in sql
    for field in FIELDS:
        assert "AS saved_" + field in sql
    assert "ref_wma" in sql
    assert "REGEXP_EXTRACT" not in sql
    assert "CREATE " not in sql
    assert "SELECT *" not in sql


def test_source_sql_is_only_potential_report_availability_not_fpk_linkage():
    sql = source_reference_sql(start="2012-01-01", end="2023-12-31")
    assert "FROM {{work}}.echo_analytic" in sql
    assert "LEFT JOIN {{work}}.echo_wm_reference r" in sql
    assert "DATE(r.study_datetime) = c.index_date" in sql
    assert "wm_described" in sql and "wm_uncertain" in sql
    assert "source_rows = 1" in sql
    assert "source_multiple_or_duplicate" in sql
    assert "source_candidate_all_flags" in sql
    assert "ECHO_TEST_FPK" not in sql  # same-day is NOT exact exam identity
    assert "SELECT *" not in sql
    assert "CREATE TABLE" not in sql
    assert "INSERT " not in sql
    assert "UPDATE " not in sql


def test_safe_saved_and_source_aggregate_counts():
    saved = safe_counts(_saved(), kind="saved").set_index("measure")
    source = safe_counts(_source(), kind="source").set_index("measure")
    assert saved.loc["saved_ref_wma", "patient_days"] == "150"
    assert saved.loc["saved_wma_abnormal", "patient_days"] == "60"
    assert source.loc["source_no_record", "patient_days"] == "30"
    assert source.loc["source_candidate_all_flags", "patient_days"] == "80"


def test_primary_or_complementary_small_cell_suppresses_every_field():
    for raw, kind in (
        (_saved(saved_ref_wma=95, saved_wma_abnormal=5), "saved"),
        (_saved(saved_ref_terr_lad=195), "saved"),
        (_source(source_no_record=4, source_single_record=166), "source"),
        (_source(source_candidate_ref_wma=136), "source"),
    ):
        result = safe_counts(raw, kind=kind)
        assert (result.patient_days == "suppressed").all()


def test_corrupt_or_inconsistent_aggregates_are_rejected():
    with pytest.raises(ValueError, match="Inconsistent"):
        safe_counts(_saved(saved_wma_normal=91), kind="saved")
    with pytest.raises(ValueError, match="do not sum"):
        safe_counts(_source(source_no_record=25), kind="source")
    with pytest.raises(ValueError, match="exceeds"):
        safe_counts(_source(source_candidate_ref_wma=145), kind="source")
    with pytest.raises(ValueError, match="All-flags"):
        safe_counts(_source(source_candidate_all_flags=99), kind="source")
    with pytest.raises(ValueError, match="Expected"):
        safe_counts(_source().drop(columns=["source_single_record"]), kind="source")
    with pytest.raises(ValueError, match="reversed"):
        source_reference_sql(start="2024-01-01", end="2023-12-31")
    with pytest.raises(ValueError, match="Invalid"):
        safe_counts(_saved(), kind="saved", small_cell=0)
