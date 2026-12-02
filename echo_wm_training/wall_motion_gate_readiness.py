"""Read-only Mayo wall-motion reference readiness audit.

Saved ref_* fields and report-derived echo_wm_reference candidates are
counted separately. A same-day link does NOT establish EIMS test-FPK,
DICOM study, or clinical adjudication. No clinical data are written or
returned; review aggregate cross-release privacy before external sharing.
"""
from __future__ import annotations

from datetime import date
import pandas as pd

FIELDS = ("ref_wma", "ref_terr_lad", "ref_terr_rca", "ref_terr_lcx",
          "ref_global_hypokinesis", "ref_wmsi")
SOURCE_COLUMNS = {"ref_wma": "ref_wall_motion",
                  "ref_terr_lad": "terr_lad", "ref_terr_rca": "terr_rca",
                  "ref_terr_lcx": "terr_lcx",
                  "ref_global_hypokinesis": "global_hypokinesis",
                  "ref_wmsi": "wmsi"}
REQUIRED_SOURCE_COLUMNS = {
    "person_id", "study_uid", "study_datetime", "wm_described",
    "wm_uncertain", *SOURCE_COLUMNS.values(),
}


def _date_window(start, end):
    if date.fromisoformat(start) > date.fromisoformat(end):
        raise ValueError("Index date window reversed")


def _valid_expr(field, alias=""):
    prefix = alias + "." if alias else ""
    col = SOURCE_COLUMNS[field] if alias else field
    val = prefix + col
    if field == "ref_wma":
        return f"LOWER(TRIM(CAST({val} AS STRING))) IN ('normal', 'abnormal')"
    if field == "ref_wmsi":
        return f"SAFE_CAST({val} AS FLOAT64) BETWEEN 1 AND 4"
    return f"SAFE_CAST({val} AS FLOAT64) IN (0, 1)"


def saved_reference_sql(*, start, end):
    _date_window(start, end)
    cols = ["COUNT(*) AS cohort_days"]
    cols += [f"COUNTIF({_valid_expr(field)}) AS saved_{field}"
             for field in FIELDS]
    cols += [
        "COUNTIF(LOWER(TRIM(CAST(ref_wma AS STRING))) = 'normal') AS saved_wma_normal",
        "COUNTIF(LOWER(TRIM(CAST(ref_wma AS STRING))) = 'abnormal') AS saved_wma_abnormal",
    ]
    return f"""
SELECT {', '.join(cols)}
FROM {{{{work}}}}.echo_analytic
WHERE DATE(index_date) BETWEEN DATE('{start}') AND DATE('{end}')
"""


def source_reference_sql(*, start, end):
    """Unverified report-derived candidates, not clinical reference labels."""
    _date_window(start, end)
    flags = [f"""LOGICAL_OR(COALESCE(r.wm_described, FALSE)
                   AND NOT COALESCE(r.wm_uncertain, TRUE)
                   AND ({_valid_expr(field, 'r')})) AS has_{field}"""
             for field in FIELDS]
    measures = [
        "COUNT(*) AS cohort_days",
        "COUNTIF(source_rows = 0) AS source_no_record",
        "COUNTIF(source_rows = 1) AS source_single_record",
        "COUNTIF(source_rows > 1) AS source_multiple_or_duplicate",
    ]
    measures += [f"""COUNTIF(source_rows = 1 AND has_{field})
                     AS source_candidate_{field}""" for field in FIELDS]
    all_flags = " AND ".join(f"has_{field}" for field in FIELDS if field != "ref_wmsi")
    measures.append(
        f"COUNTIF(source_rows = 1 AND {all_flags}) AS source_candidate_all_flags"
    )
    return f"""
WITH cohort AS (
  SELECT DISTINCT person_id, DATE(index_date) AS index_date
  FROM {{{{work}}}}.echo_analytic
  WHERE DATE(index_date) BETWEEN DATE('{start}') AND DATE('{end}')
),
per_day AS (
  SELECT c.person_id, c.index_date,
         COUNTIF(r.study_uid IS NOT NULL
                 AND TRIM(CAST(r.study_uid AS STRING)) != '') AS source_rows,
         {', '.join(flags)}
  FROM cohort c
  LEFT JOIN {{{{work}}}}.echo_wm_reference r
    ON r.person_id = c.person_id
   AND DATE(r.study_datetime) = c.index_date
  GROUP BY 1, 2
)
SELECT {', '.join(measures)} FROM per_day
"""


def safe_counts(raw, *, kind, small_cell=11):
    """Jointly suppress rare primary/complementary cells and subgroups."""
    if kind not in ("saved", "source") or small_cell < 1:
        raise ValueError("Invalid reference audit parameters")
    keys = ["cohort_days"] + (
        [f"saved_{f}" for f in FIELDS] + ["saved_wma_normal", "saved_wma_abnormal"]
        if kind == "saved" else
        ["source_no_record", "source_single_record",
         "source_multiple_or_duplicate"] +
        [f"source_candidate_{f}" for f in FIELDS] +
        ["source_candidate_all_flags"]
    )
    if len(raw) != 1 or not set(keys).issubset(raw):
        raise ValueError("Expected one complete aggregate row")
    if any(pd.isna(raw.iloc[0][k]) for k in keys):
        raise ValueError("Null aggregate value")
    v = {k: int(raw.iloc[0][k]) for k in keys}
    n = v["cohort_days"]
    if n <= 0 or any(c < 0 or c > n for c in v.values()):
        raise ValueError("Invalid cohort or count")
    partitions = [(c, n-c) for c in v.values()]
    if kind == "saved":
        a, b = v["saved_wma_normal"], v["saved_wma_abnormal"]
        if a + b != v["saved_ref_wma"]:
            raise ValueError("Inconsistent saved WMA reference labels")
        partitions.append((a, b, n-a-b))
    else:
        no, yes, amb = [v["source_" + s] for s in
                        ("no_record", "single_record",
                         "multiple_or_duplicate")]
        if no + yes + amb != n:
            raise ValueError("Source record categories do not sum to cohort")
        partitions.append((no, yes, amb))
        for k in keys:
            if k.startswith("source_candidate_"):
                if v[k] > yes:
                    raise ValueError("Candidate exceeds unique source records")
                partitions.append((v[k], yes - v[k]))
        if v["source_candidate_all_flags"] > min(
            v[f"source_candidate_{f}"] for f in FIELDS if f != "ref_wmsi"
        ):
            raise ValueError("All-flags count exceeds one component")
    protected = any(0 < c < small_cell
                    for row in partitions for c in row)
    return pd.DataFrame([
        {"measure": k, "patient_days": "suppressed" if protected else str(v[k])}
        for k in keys
    ])


def run_wall_motion_gate_readiness(eng, study):
    """Return saved aggregates, source status, report-derived candidates."""
    from google.api_core.exceptions import Forbidden, NotFound

    start, end = str(study["index_start"]), str(study["index_end"])
    small_cell = int(study.get("small_cell", 11))
    def query(sql):
        return eng.client.query(
            eng.render(sql, {}), location=eng.location
        ).to_dataframe()

    saved = safe_counts(query(saved_reference_sql(start=start, end=end)),
                        kind="saved", small_cell=small_cell)
    # Metadata lookup only; do not fetch study-level source rows.
    table = eng.render(eng.work_name("echo_wm_reference"), {}).replace(chr(96), "")
    def status(name, missing=""):
        return pd.DataFrame([{
            "source_status": name, "schema_issue": missing,
            "clinical_adjudication": "NOT_VERIFIED",
            "source_to_eims_exam_identity": "NOT_VERIFIED",
            "reference_to_dicom_identity": "NOT_VERIFIED",
        }])
    try:
        meta = eng.client.get_table(table)
    except NotFound:
        return saved, status("TABLE_NOT_FOUND"), pd.DataFrame()
    except Forbidden:
        return saved, status("TABLE_NOT_ACCESSIBLE"), pd.DataFrame()
    missing = sorted(REQUIRED_SOURCE_COLUMNS -
                     {f.name for f in meta.schema})
    if missing:
        return saved, status("SCHEMA_INCOMPLETE", ", ".join(missing)), pd.DataFrame()
    source = safe_counts(query(source_reference_sql(start=start, end=end)),
                         kind="source", small_cell=small_cell)
    return saved, status("REPORT_DERIVED_CANDIDATES_ONLY"), source
