"""Synthetic-only tests for the read-only Phase 2 report source funnel."""
import pandas as pd
import pytest

from echo_wm_training.phase2_report_gap_funnel import (
    _CATEGORIES, report_gap_funnel_sql,
    run_report_gap_funnel, summarize_report_gap_funnel,
)


def _counts(*counts):
    return pd.DataFrame({
        "source_route": _CATEGORIES[:len(counts)],
        "patient_days": counts,
    })


def test_complete_partition_and_status_without_record_level_content():
    r = summarize_report_gap_funnel(
        _counts(12, 15, 13, 0, 0, 0, 0), expected_n=40, small_cell=11,
    )
    assert r.private_counts.patient_days.sum() == 40
    assert r.safe_counts.status.eq("CUMULATIVE_DISCLOSURE_REVIEW_REQUIRED").all()
    assert set(r.safe_counts.columns) == {"source_route", "patient_days", "status"}
    assert not {"person_id", "index_date", "report_text", "echo_test_fpk"} & set(
        r.safe_counts.columns
    )


def test_suppresses_every_category_if_a_cell_is_small():
    r = summarize_report_gap_funnel(
        _counts(37, 3), expected_n=40, small_cell=11,
    )
    assert r.safe_counts.patient_days.eq("suppressed").all()
    assert r.private_counts.patient_days.sum() == 40


def test_fails_closed_on_inconsistent_partition_and_unknown_category():
    with pytest.raises(ValueError, match="partition"):
        summarize_report_gap_funnel(_counts(3, 3), expected_n=40)
    with pytest.raises(ValueError, match="Unknown"):
        summarize_report_gap_funnel(pd.DataFrame([
            {"source_route": "not_a_real_route", "patient_days": 40},
        ]), expected_n=40)


def test_rejects_duplicate_category():
    rows = _counts(39, 1)
    rows.loc[1, "source_route"] = rows.loc[0, "source_route"]
    with pytest.raises(ValueError, match="Duplicate"):
        summarize_report_gap_funnel(rows, expected_n=40)


def test_generated_sql_has_source_review_guardrails(monkeypatch):
    import echo_wm_training.phase2_report_gap_funnel as mod
    monkeypatch.setattr(mod, "_cfg", lambda _: {
        "echo_test_columns": {"test_key": "ECHO_TEST_FPK"},
    })
    monkeypatch.setattr(mod, "_cohort_tte_cte", lambda *a, **k:
                        "cohort AS (SELECT 1), source_tests AS (SELECT 1)")
    monkeypatch.setattr(mod, "_t", lambda *_: "safe.FACT_ECHO_TEST")
    sql = report_gap_funnel_sql(
        {}, start="2021-01-01", end="2021-12-31",
    )
    assert "COUNT(DISTINCT s.echo_test_fpk)" in sql
    assert "ROW_SOURCE_ID" in sql
    assert "missing_eims_with_other_tte_note_candidate" in sql
    assert "missing_omop_date_only_note_candidate" in sql
    assert sql.strip().endswith("GROUP BY source_route")
    with pytest.raises(ValueError, match="Invalid Echo study date window"):
        report_gap_funnel_sql(
            {}, start="2021-12-31", end="2021-01-01",
        )


def test_query_runner_reads_only_and_suppresses_small_cells(monkeypatch):
    import echo_wm_training.phase2_report_gap_funnel as mod

    monkeypatch.setattr(mod, "_cfg", lambda _: {
        "echo_test_columns": {"test_key": "ECHO_TEST_FPK"},
    })
    monkeypatch.setattr(mod, "_cohort_tte_cte", lambda *a, **k:
                        "cohort AS (SELECT 1), source_tests AS (SELECT 1)")
    monkeypatch.setattr(mod, "_t", lambda *_: "safe.FACT_ECHO_TEST")

    class QueryResult:
        def to_dataframe(self):
            return _counts(37, 3)

    class Client:
        def query(self, sql, location):
            self.sql = sql
            self.location = location
            return QueryResult()

    class Engine:
        location = "US"
        client = Client()

        def render(self, sql, binds):
            assert binds == {}
            return sql

    e = Engine()
    r = run_report_gap_funnel(
        e, {
            "study_id": "CA-AGENTS-VAL-PHASE2",
            "modality": {}, "index_start": "2021-01-01",
            "index_end": "2021-12-31",
            "small_cell": 11,
        }, expected_n=40,
    )
    assert r.safe_counts.patient_days.eq("suppressed").all()
    assert "COUNT(*) AS patient_days" in e.client.sql
    assert "ROW_SOURCE_ID" in e.client.sql
    assert "GROUP BY source_route" in e.client.sql
    assert "SELECT source_route, COUNT(*) AS patient_days" in e.client.sql
