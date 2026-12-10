"""Read-only Mayo Echo Phase 2 report-source investigation.

Partition saved patient/index-days by currently extracted report and possible
source report route. No report text, patient ID, test ID or source timestamps
are returned by the SQL; the data is NOT joined into the cohort.

All source candidates are only SCREENING hypotheses. In particular, a
unique EIMS FPK on the patient-day is not proof of the selected exam,
and an OMOP note matched on date is not an exam-matched report.
Signed PR #133 and Adam's timestamp approval govern any future promotion.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import pandas as pd

from .cohort_source_discovery import _cohort_tte_cte
from .cohort_source_followup import _NOTE_TITLE
from .eims_volume_eligibility import _EIMS
from .mcp_echo import _cfg, _t


_CATEGORIES = (
    "current_report_present",
    "missing_unique_eims_only_note_candidate",
    "missing_eims_with_other_tte_note_candidate",
    "missing_multiple_eims_note_candidate",
    "missing_other_source_note_candidate",
    "missing_omop_date_only_note_candidate",
    "missing_no_candidate_report_text",
)


@dataclass(repr=False)
class ReportGapFunnel:
    """Exact aggregates remain private inside Mayo MCP."""
    private_counts: pd.DataFrame = field(repr=False)
    safe_counts: pd.DataFrame = field(repr=False)


def report_gap_funnel_sql(modality_cfg: dict, *,
                          start: str, end: str) -> str:
    if date.fromisoformat(start) > date.fromisoformat(end):
        raise ValueError("Invalid Echo study date window")
    cfg = _cfg(modality_cfg)
    ec = cfg["echo_test_columns"]
    source_cte = _cohort_tte_cte(modality_cfg, start=start, end=end)
    # Only metadata and *existence* booleans are used; the query must not
    # project text, source IDs, person IDs or FPKs outside BigQuery.
    return f"""
WITH {source_cte},
source_days AS (
  SELECT s.person_id, s.index_date,
         COUNT(DISTINCT s.echo_test_fpk) AS tte_tests,
         COUNT(DISTINCT IF(
           TRIM(CAST(t.ROW_SOURCE_ID AS STRING)) = '{_EIMS}',
           s.echo_test_fpk, NULL)) AS eims_tests,
         LOGICAL_OR(
           TRIM(CAST(t.ROW_SOURCE_ID AS STRING)) = '{_EIMS}'
           AND s.has_echo_note) AS eims_note,
         LOGICAL_OR(s.has_echo_note) AS any_source_note
  FROM source_tests s
  JOIN {_t(cfg, "echo_test_table")} t
    ON CAST(t.{ec['test_key']} AS STRING) = s.echo_test_fpk
  GROUP BY 1, 2
),
omop_days AS (
  SELECT c.person_id, c.index_date,
         COUNTIF(LENGTH(TRIM(COALESCE(
           CAST(n.note_text AS STRING), ''))) > 0) > 0 AS omop_note
  FROM cohort c
  JOIN {{{{cdm}}}}.note n
    ON n.person_id = c.person_id
   AND DATE(n.note_date)
       BETWEEN c.index_date AND DATE_ADD(c.index_date, INTERVAL 1 DAY)
  WHERE REGEXP_CONTAINS(
      LOWER(COALESCE(CAST(n.note_title AS STRING), '')),
      r'{_NOTE_TITLE}')
  GROUP BY 1, 2
),
screening_days AS (
  SELECT CASE
    WHEN c.current_report_present
      THEN 'current_report_present'
    WHEN COALESCE(s.eims_tests, 0) = 1
      AND COALESCE(s.tte_tests, 0) = 1
      AND COALESCE(s.eims_note, FALSE)
      THEN 'missing_unique_eims_only_note_candidate'
    WHEN COALESCE(s.eims_tests, 0) = 1
      AND COALESCE(s.tte_tests, 0) > 1
      AND COALESCE(s.eims_note, FALSE)
      THEN 'missing_eims_with_other_tte_note_candidate'
    WHEN COALESCE(s.eims_tests, 0) > 1
      AND COALESCE(s.eims_note, FALSE)
      THEN 'missing_multiple_eims_note_candidate'
    WHEN COALESCE(s.any_source_note, FALSE)
      THEN 'missing_other_source_note_candidate'
    WHEN COALESCE(o.omop_note, FALSE)
      THEN 'missing_omop_date_only_note_candidate'
    ELSE 'missing_no_candidate_report_text'
  END AS source_route
  FROM cohort c
  LEFT JOIN source_days s USING (person_id, index_date)
  LEFT JOIN omop_days o USING (person_id, index_date)
)
SELECT source_route, COUNT(*) AS patient_days
FROM screening_days
GROUP BY source_route
"""


def summarize_report_gap_funnel(raw: pd.DataFrame, *,
                                expected_n: int = 1500,
                                small_cell: int = 11) -> ReportGapFunnel:
    """Validate exclusive partition and suppress disclosive categories.

    When any positive category is below the cell limit, all counts are
    suppressed; downstream users must additionally review cumulative
    disclosure with previously released Echo aggregates.
    """
    required = {"source_route", "patient_days"}
    if not required.issubset(raw):
        raise ValueError("Report source funnel missing expected aggregate columns")
    if expected_n < 1 or small_cell < 1:
        raise ValueError("Invalid study size or suppression threshold")
    if raw.source_route.isna().any() or raw.source_route.duplicated().any():
        raise ValueError("Duplicate or missing source route")
    if set(raw.source_route) - set(_CATEGORIES):
        raise ValueError("Unknown report source route")
    counts = dict(zip(raw.source_route, raw.patient_days))
    if any(type(v) is bool or not str(v).isdigit() for v in counts.values()):
        raise ValueError("Invalid report-route count")
    counts = {name: int(counts.get(name, 0)) for name in _CATEGORIES}
    if sum(counts.values()) != expected_n:
        raise ValueError("Report source routes fail cohort partition")
    if any(v < 0 or v > expected_n for v in counts.values()):
        raise ValueError("Invalid aggregate patient-day count")
    hide = any(0 < x < small_cell for x in counts.values())
    private = pd.DataFrame([
        {"source_route": name, "patient_days": counts[name]}
        for name in _CATEGORIES
    ])
    safe = pd.DataFrame([
        {"source_route": name,
         "patient_days": "suppressed" if hide else str(counts[name]),
         "status": "SUPPRESSED_CUMULATIVE_REVIEW_REQUIRED" if hide
                   else "CUMULATIVE_DISCLOSURE_REVIEW_REQUIRED"}
        for name in _CATEGORIES
    ])
    return ReportGapFunnel(private_counts=private, safe_counts=safe)


def run_report_gap_funnel(eng, study: dict, *,
                          expected_n: int = 1500) -> ReportGapFunnel:
    """Read-only native BigQuery aggregate, with no identifier/text egress."""
    if study.get("study_id") != "CA-AGENTS-VAL-PHASE2":
        raise ValueError("Unexpected study for report-gap diagnostic")
    sql = report_gap_funnel_sql(
        study["modality"],
        start=str(study["index_start"]),
        end=str(study["index_end"]),
    )
    raw = eng.client.query(
        eng.render(sql, {}), location=eng.location
    ).to_dataframe()
    return summarize_report_gap_funnel(
        raw, expected_n=expected_n, small_cell=int(study.get("small_cell", 11)),
    )
