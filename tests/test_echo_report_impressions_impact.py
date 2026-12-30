"""Synthetic-only Echo note/impressions comparison; no Mayo records."""
from types import SimpleNamespace

import pandas as pd
import pytest

from echo_wm_training import echo_report_impressions_impact as impact


def test_impressions_supply_missing_wall_motion():
    a = impact.compare_echo_sections(
        "LVEF 55%.",
        "Hypokinesis of the basal inferior wall.",
        unmentioned_normal=True,
    )
    assert a["impressions_only_wm_interpretation"]
    assert a["any_wm_head_change"]
    assert a["review_required"]
    assert not a["different_lvef_across_sections"]


def test_impressions_supply_missing_lvef_and_trigger_review():
    a = impact.compare_echo_sections(
        "Normal regional wall motion.",
        "LVEF 35-40%.",
        unmentioned_normal=True,
    )
    assert a["impressions_only_lvef"]
    assert a["any_lvef_fill"]
    assert a["review_required"]
    assert not a["any_wm_head_change"]


def test_conflicting_lvef_cannot_be_silently_hidden_by_first_value():
    a = impact.compare_echo_sections(
        "LVEF 60%. Normal regional wall motion.",
        "LVEF 40%.",
        unmentioned_normal=True,
    )
    assert a["different_lvef_across_sections"]
    assert a["review_required"]


def test_conflicting_wall_motion_and_new_contradiction_require_review():
    a = impact.compare_echo_sections(
        "Normal regional wall motion. LVEF 55%.",
        "Basal inferior wall hypokinesis.",
        unmentioned_normal=True,
    )
    assert a["different_wm_heads_across_sections"]
    assert a["new_uncertainty_or_contradiction"]
    assert a["review_required"]


def test_no_impressions_and_prior_only_information_do_not_create_current_labels():
    a = impact.compare_echo_sections(
        "Normal regional wall motion. LVEF 55%.",
        None,
        unmentioned_normal=True,
    )
    assert not any(a.values())
    prior = impact.compare_echo_sections(
        "LVEF 55%.",
        "Previous echo showed inferior akinesis.",
        unmentioned_normal=True,
    )
    assert not prior["impressions_with_wm_interpretation"]
    assert not prior["any_wm_head_change"]


@pytest.mark.parametrize("note,impressions", [
    ("", "LVEF 40%."),
    ("   ", None),
])
def test_invalid_source_note_fails_closed(note, impressions):
    with pytest.raises(ValueError, match="Missing source narrative"):
        impact.compare_echo_sections(
            note, impressions, unmentioned_normal=True,
        )


def _synthetic_rows(size=5000):
    return pd.DataFrame({
        "fpk": [f"SIM_FPK_{i}" for i in range(size)],
        "source_id": ["47918"] * size,
        "echo_report": ["Normal regional wall motion. LVEF 55%."] * size,
        "source_note": ["Normal regional wall motion. LVEF 55%."] * size,
        "impressions": ["LVEF 55%."] * size,
    })


def test_readonly_run_returns_only_threshold_flags_and_no_raw_report(monkeypatch):
    rows = _synthetic_rows()
    monkeypatch.setattr(impact, "_read_source_rows", lambda *_: rows)
    monkeypatch.setattr(
        impact, "load_config", lambda: {"labels": {"unmentioned_normal": True}},
    )
    # One synthetic impact summary for every report, avoiding 15,000
    # repeated expensive parser invocations in this test.
    monkeypatch.setattr(
        impact, "compare_echo_sections",
        lambda *_args, **_kwargs: {
            key: key == "impressions_present" for key in impact._FLAGS
        },
    )
    result = impact.run_readonly_echo_impressions_impact(
        SimpleNamespace(dialect="bigquery"),
        {"study_id": "CA-AGENTS-VAL-PHASE2", "small_cell": 11},
    )
    assert result.safe_flags["impressions_present"]
    assert not result.safe_flags["any_wm_head_change"]
    assert result.status == "EXPLORATORY_PARSER_IMPACT_NOT_CLINICAL_ADJUDICATION"
    assert result.output_tables_created is False
    assert "fpk" not in repr(result) and "Normal regional wall" not in repr(result)


@pytest.mark.parametrize("mutation", ["duplicate", "missing_source", "narrative_drift", "wrong_source", "lost_row"])
def test_readonly_run_rejects_nonreconciled_source_data(monkeypatch, mutation):
    rows = _synthetic_rows()
    if mutation == "duplicate":
        rows.loc[1, "fpk"] = rows.loc[0, "fpk"]
    elif mutation == "missing_source":
        rows.loc[1, "source_note"] = None
    elif mutation == "narrative_drift":
        rows.loc[1, "source_note"] = "Source changed."
    elif mutation == "wrong_source":
        rows.loc[1, "source_id"] = "99999"
    elif mutation == "lost_row":
        rows = rows.iloc[:-1]
    monkeypatch.setattr(impact, "_read_source_rows", lambda *_: rows)
    with pytest.raises(ValueError):
        impact.run_readonly_echo_impressions_impact(
            SimpleNamespace(dialect="bigquery"),
            {"study_id": "CA-AGENTS-VAL-PHASE2"},
        )


def test_source_sql_is_mayo_readonly_and_joins_on_both_keys():
    class FakeClient:
        def __init__(self):
            self.sql = None

        def query(self, sql, location=None):
            self.sql = sql
            return SimpleNamespace(to_dataframe=lambda: pd.DataFrame())

    class FakeEngine:
        dialect = "bigquery"
        schemas = {"modality": "mayo_dataset.echo"}
        location = "US"

        def __init__(self):
            self.client = FakeClient()

        def work_name(self, name):
            return f"mayo_dataset.work.{name}"

        def render(self, sql, extra):
            return sql

        def write_table_new(self, *args, **kwargs):
            raise AssertionError("No writes permitted")

    eng = FakeEngine()
    impact._read_source_rows(
        eng, {"study_id": "CA-AGENTS-VAL-PHASE2"},
    )
    query = eng.client.sql
    assert "LEFT JOIN" in query
    assert "FACT_ECHO_TEST" in query
    assert "t.ECHO_IMPRESSIONS" in query
    assert "p.source_id = CAST(t.ROW_SOURCE_ID AS STRING)" in query
    assert "p.fpk = CAST(t.ECHO_TEST_FPK AS STRING)" in query
    assert "INSERT " not in query.upper() and "CREATE " not in query.upper()
