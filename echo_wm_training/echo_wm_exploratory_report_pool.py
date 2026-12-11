"""Mayo-only, exploratory 5k-patient Echo *report audit pool* (not validation).

There is NO approved EIMS/Epic/DICOM matching or clinical label reference.
Candidate source TTE records with competing same-day TTE records are withheld.
All private rows, report text and source exam keys remain inside Mayo MCP.
No original/provisional/locked cohort is changed; BigQuery writes are explicit,
create-only (WRITE_EMPTY) and use a dedicated table name.

Caution: source TTE type classification and patient mapping are source screens,
not a substitute for Sampson's signed examination/final-report criteria.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
import re

import pandas as pd

from .mcp_echo import _cfg, _macro, _t
from .wall_motion_audit_quota_screen import screen_report_audit_quotas

_STUDY = "CA-AGENTS-VAL-PHASE2"
_DEFAULT_N = 5000
_DEFAULT_SEED = 20261211
_TARGET = re.compile(r"echo_wm_report_pool_[0-9]{8}_v[1-9][0-9]*\Z")
_PROHIBITED = {"echo_analytic", "echo_analytic_locked", "echo_analytic_phase2_eims_epic_provisional_v1"}
_COLS = ("person_id", "index_date", "echo_test_fpk", "row_source_id", "echo_report")


@dataclass(repr=False)
class ExploratoryReportPoolPreview:
    """Private report rows and source IDs must never leave Mayo MCP."""
    private_sample: pd.DataFrame = field(repr=False)
    quota_screen: pd.DataFrame = field(repr=False)
    status: str = "UNVERIFIED_REPORT_AUDIT_POOL_NOT_VALIDATION"
    seed: int = _DEFAULT_SEED
    target_n: int = _DEFAULT_N


def _args(study: dict, *, target_n: int, seed: int):
    if study.get("study_id") != _STUDY:
        raise ValueError("Unexpected study")
    if not isinstance(target_n, int) or type(target_n) is bool or not 300 <= target_n <= 20000:
        raise ValueError("Unexpected exploratory sample size")
    if not isinstance(seed, int) or type(seed) is bool or not 0 <= seed < 2**31:
        raise ValueError("Invalid deterministic seed")
    start = str(study["index_start"])
    end = str(study["index_end"])
    if date.fromisoformat(start) > date.fromisoformat(end):
        raise ValueError("Invalid study date window")
    c = _cfg(study["modality"])
    if not c.get("person_map") or not c.get("test_type"):
        raise ValueError("Missing Mayo Echo patient or test-type mappings")
    return c, start, end


def _candidate_ctes(study: dict, *, target_n: int = _DEFAULT_N, seed: int = _DEFAULT_SEED) -> str:
    """Native BigQuery CTEs. Source records remain private inside SQL."""
    c, start, end = _args(study, target_n=target_n, seed=seed)
    e, d, pm, tt = (c["echo_test_columns"], c["dim_patient"],
                    c["person_map"], c["test_type"])
    merged_flag = d.get("merged_flag")
    active_predicate = (
        f"AND COALESCE(CAST(d.{merged_flag} AS STRING), 'N') = 'N'"
        if merged_flag else ""
    )
    # This is the current repository's broad TTE source-screening vocabulary,
    # NOT a clinician-signed test-type whitelist or a verified physical exam.
    return f"""
source_rows AS (
  SELECT DISTINCT
    p.{pm['person_id_column']} AS person_id,
    DATE(t.{e['datetime']}) AS index_date,
    CAST(t.{e['test_key']} AS STRING) AS echo_test_fpk,
    CAST(t.{e['patient_dk']} AS STRING) AS patient_dk,
    CAST(t.ROW_SOURCE_ID AS STRING) AS row_source_id,
    CAST(t.{e['note']} AS STRING) AS echo_report
  FROM {_t(c, 'echo_test_table')} t
  JOIN {_macro(d['table'])} d
    ON CAST(d.{d['patient_dk']} AS STRING) = CAST(t.{e['patient_dk']} AS STRING)
    {active_predicate}
  JOIN {_macro(pm['table'])} p
    ON CAST(p.{pm['clinic_number_column']} AS STRING) = CAST(d.{d['clinic_number']} AS STRING)
  JOIN {_macro(tt['table'])} tt
    ON tt.{tt['key']} = t.{e['performed_test_dk']}
  WHERE DATE(t.{e['datetime']}) BETWEEN DATE('{start}') AND DATE('{end}')
    AND t.{e['test_key']} IS NOT NULL
    AND p.{pm['person_id_column']} IS NOT NULL
    AND p.year_of_birth IS NOT NULL
    AND p.year_of_birth != 1800
    AND EXTRACT(YEAR FROM DATE(t.{e['datetime']})) - p.year_of_birth >= 18
    AND REGEXP_CONTAINS(
      LOWER(CAST(tt.{tt['description']} AS STRING)),
      r'tte|transthoracic|echocardiogram'
    )
    AND NOT REGEXP_CONTAINS(
      LOWER(CAST(tt.{tt['description']} AS STRING)),
      r'tee|transesophageal|stress|strain|outside|review|fetal'
    )
    AND NOT EXISTS (
      SELECT 1 FROM {{{{work}}}}.echo_analytic v
      WHERE CAST(v.person_id AS STRING) = CAST(p.{pm['person_id_column']} AS STRING)
    )
),
source_identity AS (
  SELECT echo_test_fpk, COUNT(DISTINCT CAST(person_id AS STRING)) AS mapped_people
  FROM source_rows
  GROUP BY echo_test_fpk
),
only_source_day AS (
  SELECT person_id, index_date
  FROM source_rows
  GROUP BY person_id, index_date
  HAVING COUNT(DISTINCT echo_test_fpk) = 1
     AND COUNT(DISTINCT patient_dk) = 1
     AND COUNT(DISTINCT row_source_id) = 1
     AND COUNTIF(row_source_id IS NULL) = 0
     AND COUNT(DISTINCT COALESCE(echo_report, '')) = 1
),
unique_report_day AS (
  SELECT s.person_id, s.index_date, s.echo_test_fpk,
         s.row_source_id, s.echo_report
  FROM source_rows s
  JOIN source_identity i USING (echo_test_fpk)
  JOIN only_source_day d USING (person_id, index_date)
  WHERE i.mapped_people = 1
    AND s.row_source_id IN ('12315', '47918')
    AND LENGTH(TRIM(COALESCE(s.echo_report, ''))) > 0
),
one_day_per_person AS (
  SELECT * EXCEPT (seq)
  FROM (
    SELECT s.*, ROW_NUMBER() OVER (
      PARTITION BY person_id
      ORDER BY index_date, echo_test_fpk
    ) AS seq
    FROM unique_report_day s
  )
  WHERE seq = 1
)
"""


def eligibility_sql(study: dict, *, target_n: int = _DEFAULT_N, seed: int = _DEFAULT_SEED) -> str:
    """Metadata-only boolean outcome; no counts, IDs or report text egress."""
    cte = _candidate_ctes(study, target_n=target_n, seed=seed)
    return f"""WITH {cte}
SELECT
  COUNT(*) >= {target_n} AS target_supported,
  COUNT(*) >= 300 AS random_300_possible
FROM one_day_per_person
"""


def selection_sql(study: dict, *, target_n: int = _DEFAULT_N, seed: int = _DEFAULT_SEED) -> str:
    """PRIVATE report rows. Call only within authorized Mayo MCP session."""
    cte = _candidate_ctes(study, target_n=target_n, seed=seed)
    return f"""WITH {cte}
SELECT person_id, index_date, echo_test_fpk, row_source_id, echo_report
FROM one_day_per_person
ORDER BY FARM_FINGERPRINT(CONCAT(CAST(person_id AS STRING), '|{seed}')),
         CAST(person_id AS STRING)
LIMIT {target_n}
"""


def _query(eng, sql: str) -> pd.DataFrame:
    if getattr(eng, "dialect", None) != "bigquery":
        raise ValueError("Source-wide discovery must run inside Mayo BigQuery")
    return eng.client.query(eng.render(sql, {}), location=eng.location).to_dataframe()


def preview_source_eligibility(eng, study: dict, *, target_n: int = _DEFAULT_N,
                               seed: int = _DEFAULT_SEED) -> pd.DataFrame:
    """Read-only, no source report rows returned; disclose booleans cautiously."""
    result = _query(eng, eligibility_sql(study, target_n=target_n, seed=seed))
    if len(result) != 1 or set(result.columns) != {"target_supported", "random_300_possible"}:
        raise ValueError("Unexpected source eligibility result")
    return result


def _validate_sample(frame: pd.DataFrame, *, target_n: int) -> None:
    if len(frame) != target_n or frame.columns.duplicated().any() or not set(_COLS).issubset(frame):
        raise ValueError("Exploratory report sample incomplete or malformed")
    if frame[list(_COLS)].isna().any().any():
        raise ValueError("Sample has missing report/exam identity")
    dates = pd.to_datetime(frame.index_date, errors="raise").dt.date
    if frame.person_id.duplicated().any() or pd.DataFrame({"person_id": frame.person_id,
                       "index_date": dates}).duplicated().any() or frame.echo_test_fpk.duplicated().any():
        raise ValueError("Sample is not patient/exam-disjoint")
    if not frame.row_source_id.astype(str).isin(("12315", "47918")).all():
        raise ValueError("Unexpected source system in Echo report pool")
    if not frame.echo_report.map(lambda x: isinstance(x, str) and bool(x.strip())).all():
        raise ValueError("Unexpected source report text")


def preview_exploratory_report_pool(eng, study: dict, *, target_n: int = _DEFAULT_N,
                                    seed: int = _DEFAULT_SEED) -> ExploratoryReportPoolPreview:
    """Only pull private source text when the metadata screen supports target N."""
    eligibility = preview_source_eligibility(eng, study, target_n=target_n, seed=seed)
    if not bool(eligibility.iloc[0].target_supported):
        raise ValueError("Insufficient unique adult TTE source reports for target; no sample created")
    frame = _query(eng, selection_sql(study, target_n=target_n, seed=seed))
    _validate_sample(frame, target_n=target_n)
    quota = screen_report_audit_quotas(frame, expected_n=target_n)
    return ExploratoryReportPoolPreview(
        private_sample=frame.copy(deep=True), quota_screen=quota,
        target_n=target_n, seed=seed,
    )


def save_exploratory_report_pool(eng, study: dict, preview: ExploratoryReportPoolPreview, *,
                                 target: str = 'echo_wm_report_pool_20261211_v1',
                                 acknowledge_unverified: bool = False) -> str:
    """Explicit create-only save of private MCP audit pool, never an accepted cohort.

    Source is freshly reselected and compared before saving, so stale previews
    or changed report text cannot silently be persisted. No scoring/labels.
    """
    if not acknowledge_unverified:
        raise PermissionError("Must explicitly acknowledge unverified exploratory source reports")
    if not isinstance(preview, ExploratoryReportPoolPreview) or preview.status != "UNVERIFIED_REPORT_AUDIT_POOL_NOT_VALIDATION":
        raise ValueError("Wrong or approved preview supplied")
    if not _TARGET.fullmatch(target) or target in _PROHIBITED:
        raise ValueError("Unsafe exploratory-only versioned target name")
    _args(study, target_n=preview.target_n, seed=preview.seed)
    _validate_sample(preview.private_sample, target_n=preview.target_n)
    status = preview.quota_screen
    gate_columns = ("random_300_target_feasible", "parser_positive_topup_feasible",
                    "hard_case_topup_feasible")
    if len(status) != 5 or not set(gate_columns).issubset(status) or not status[list(gate_columns)].all().all():
        raise ValueError("Audit candidate quotas incomplete; exploratory write withheld")
    if getattr(eng, "dialect", None) != "bigquery":
        raise ValueError("Mayo BigQuery required")
    if eng.table_exists(eng.work_name(target)):
        raise FileExistsError("Version already exists; refusing overwrite")
    refreshed = _query(eng, selection_sql(study, target_n=preview.target_n, seed=preview.seed))
    _validate_sample(refreshed, target_n=preview.target_n)
    try:
        pd.testing.assert_frame_equal(
            refreshed.reset_index(drop=True),
            preview.private_sample.reset_index(drop=True),
            check_dtype=False,
        )
    except AssertionError as exc:
        raise ValueError("Source changed since preview; rerun discovery") from exc
    # Prevent a caller from forging quota-screen True flags after preview.
    refreshed_quota = screen_report_audit_quotas(refreshed, expected_n=preview.target_n)
    if not refreshed_quota[list(gate_columns)].all().all():
        raise ValueError("Audit quota gate no longer holds")
    if not refreshed_quota.equals(status):
        raise ValueError("Quota screening changed since preview")
    to_save = refreshed.copy(deep=True)
    to_save["cohort_use"] = "EXPLORATORY_REPORT_AUDIT_ONLY"
    to_save["clinical_reference_status"] = "UNVERIFIED"
    to_save["dicom_match_status"] = "NOT_VERIFIED"
    to_save["sampling_seed"] = preview.seed
    name = eng.write_table_new(to_save, target)
    # No auto-promote to validation tables, no label generation or matching.
    return name
