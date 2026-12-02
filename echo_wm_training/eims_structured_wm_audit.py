"""Read-only structured wall-motion source audit anchored to existing echo cohort.

FACT_ECHO_TEST.ECHO_TEST_FPK is the *source result-to-exam* join.
Both FACT_ECHO_TEST and FACT_ECHO_RESULTS ROW_SOURCE_ID must be EIMS
(12315). We exclude patient-days with >1 EIMS TTE; a same-day Epic
study or ambiguous DICOM mapping is STILL not resolved. Existing
cohort and ref_* are never rebuilt/populated by this source audit.

The discovery query returns only result-type metadata (names and
descriptions), without row counts, identities or source values.
The aggregate query returns cohort-scoped candidate presence, NOT
validated normal/abnormal, territory, global-hypokinesis or WMSI
references; clinically approved reading/adjudication is still needed.

Only a protected, nonpatient-level summary is returned. Review
cumulative disclosure with other releases before external sharing.
"""
from __future__ import annotations

from datetime import date
import pandas as pd

from .cohort_source_discovery import _cohort_tte_cte
from .eims_volume_eligibility import _EIMS
from .mcp_echo import _cfg, _macro, _t

# Broad *discovery* patterns. Segments/regions do not prove WMA severity,
# a specific coronary territory or a clinical label. Validate by source type.
_TYPE_PATTERN = (
    r"wall.{0,12}motion|(?:^|[^a-z])wmsi(?:[^a-z]|$)|"
    r"lv_wms_index|hypokin|akines|dyskines|"
    r"regional.{0,15}(motion|function)|"
    r"(?:myocardial|lv|left ventricular).{0,18}segment"
)
_WMSI_PATTERN = r"(?:^|[^a-z])wmsi(?:[^a-z]|$)|lv_wms_index|wall.{0,8}motion.{0,8}(score|index)"
_SEGMENT_PATTERN = (
    r"segment|septal|apical|inferoseptal|anteroseptal|"
    r"anterolateral|inferolateral|hypokin|akines|dyskines"
)


def _window(start: str, end: str) -> None:
    if date.fromisoformat(start) > date.fromisoformat(end):
        raise ValueError("Invalid index date window")


def structured_wm_type_metadata_sql(modality_cfg: dict) -> str:
    """Nonpatient DIM metadata only, not a list of study results."""
    c = _cfg(modality_cfg)
    ty = c["results"]["result_type"]
    return f"""
SELECT DISTINCT
       CAST(ty.{ty['name']} AS STRING) AS result_name,
       CAST(ty.{ty['description']} AS STRING) AS result_description
FROM {_macro(ty['table'])} ty
WHERE REGEXP_CONTAINS(
  LOWER(CONCAT(COALESCE(CAST(ty.{ty['name']} AS STRING), ''),
               ' ', COALESCE(CAST(ty.{ty['description']} AS STRING), ''))),
  r'{_TYPE_PATTERN}')
ORDER BY result_name, result_description
LIMIT 250
"""


def structured_wm_source_sql(
    modality_cfg: dict, *, start: str, end: str,
) -> str:
    """Native BigQuery SQL. Exactly one aggregate row leaves BigQuery."""
    _window(start, end)
    c = _cfg(modality_cfg)
    t = c["echo_test_columns"]
    r = c["results"]
    rc, ty = r["columns"], r["result_type"]
    source = _cohort_tte_cte(modality_cfg, start=start, end=end)
    return f"""
WITH {source},
eims_tests AS (
  SELECT s.person_id, s.index_date, s.echo_test_fpk
  FROM source_tests s
  JOIN {_t(c, 'echo_test_table')} et
    ON CAST(et.{t['test_key']} AS STRING) = s.echo_test_fpk
  WHERE TRIM(CAST(et.ROW_SOURCE_ID AS STRING)) = '{_EIMS}'
  GROUP BY 1,2,3
),
counts AS (
  SELECT c.person_id, c.index_date,
         COUNT(DISTINCT e.echo_test_fpk) AS n_eims_tests
  FROM cohort c
  LEFT JOIN eims_tests e USING (person_id, index_date)
  GROUP BY 1,2
),
unique_eims AS (
  SELECT e.person_id, e.index_date, e.echo_test_fpk
  FROM eims_tests e
  JOIN counts n USING (person_id, index_date)
  WHERE n.n_eims_tests = 1
),
result_rows AS (
  SELECT e.person_id, e.index_date,
         LOWER(CONCAT(
            COALESCE(CAST(ty.{ty['name']} AS STRING), ''),
            ' ', COALESCE(CAST(ty.{ty['description']} AS STRING), '')
         )) AS result_label,
         TRIM(COALESCE(CAST(x.{rc['value']} AS STRING), '')) AS result_value
  FROM unique_eims e
  JOIN {_macro(r['table'])} x
    ON CAST(x.{rc['test_key']} AS STRING) = e.echo_test_fpk
   AND TRIM(CAST(x.ROW_SOURCE_ID AS STRING)) = '{_EIMS}'
  JOIN {_macro(ty['table'])} ty
    ON ty.{ty['key']} = x.{rc['result_type_key']}
),
candidate_rows AS (
  SELECT person_id, index_date, result_label,
         REGEXP_CONTAINS(result_label, r'{_TYPE_PATTERN}') AS wm_named,
         REGEXP_CONTAINS(result_label, r'{_WMSI_PATTERN}') AS wmsi_named,
         REGEXP_CONTAINS(result_label, r'{_SEGMENT_PATTERN}') AS segment_named,
         LENGTH(result_value) > 0 AS populated,
         SAFE_CAST(result_value AS FLOAT64) AS numeric_value
  FROM result_rows
),
flags AS (
  SELECT person_id, index_date,
         COUNTIF(wm_named AND populated) > 0 AS has_any_wm_value,
         COUNTIF(wmsi_named AND numeric_value IS NOT NULL) > 0
            AS has_numeric_wmsi,
         COUNTIF(wmsi_named
             AND NOT REGEXP_CONTAINS(result_label, r'peak.stress|last.stage|str_res')
             AND numeric_value BETWEEN 1 AND 4) > 0
            AS has_rest_generic_numeric_wmsi,
         COUNTIF(wm_named AND segment_named AND populated) > 0
            AS has_segment_named_value,
         COUNTIF(wm_named AND NOT wmsi_named AND populated) > 0
            AS has_non_index_wm_value
  FROM candidate_rows
  GROUP BY 1,2
),
categories AS (
  SELECT c.person_id, c.index_date,
         COALESCE(f.has_rest_generic_numeric_wmsi, FALSE)
           AS has_rest_generic_numeric_wmsi,
         CASE
           WHEN n.n_eims_tests = 0 THEN 'no_eims_tte'
           WHEN n.n_eims_tests > 1 THEN 'multiple_eims_ttes'
           WHEN COALESCE(f.has_segment_named_value, FALSE)
             THEN 'one_eims_with_segment_candidate'
           WHEN COALESCE(f.has_non_index_wm_value, FALSE)
             THEN 'one_eims_with_non_index_candidate'
           WHEN COALESCE(f.has_numeric_wmsi, FALSE)
             THEN 'one_eims_numeric_wmsi_only'
           ELSE 'one_eims_no_named_candidate'
         END AS category
  FROM cohort c
  JOIN counts n USING (person_id, index_date)
  LEFT JOIN flags f USING (person_id, index_date)
)
SELECT COUNT(*) AS cohort_days,
       COUNTIF(category NOT IN ('no_eims_tte', 'multiple_eims_ttes'))
           AS unique_eims_test_days,
       COUNTIF(category NOT IN ('no_eims_tte', 'multiple_eims_ttes')
               AND has_rest_generic_numeric_wmsi)
           AS unique_eims_rest_generic_numeric_wmsi,
       COUNTIF(category = 'no_eims_tte') AS no_eims_tte,
       COUNTIF(category = 'multiple_eims_ttes') AS multiple_eims_ttes,
       COUNTIF(category = 'one_eims_with_segment_candidate')
          AS one_eims_with_segment_candidate,
       COUNTIF(category = 'one_eims_with_non_index_candidate')
          AS one_eims_with_non_index_candidate,
       COUNTIF(category = 'one_eims_numeric_wmsi_only')
          AS one_eims_numeric_wmsi_only,
       COUNTIF(category = 'one_eims_no_named_candidate')
          AS one_eims_no_named_candidate
FROM categories
"""


_CATEGORIES = (
    "no_eims_tte", "multiple_eims_ttes",
    "one_eims_with_segment_candidate", "one_eims_with_non_index_candidate",
    "one_eims_numeric_wmsi_only", "one_eims_no_named_candidate",
)


def protect_structured_wm_counts(
    raw: pd.DataFrame, *, small_cell: int = 11
) -> pd.DataFrame:
    """Jointly suppress the full mutually exclusive patient-day partition."""
    required = ("cohort_days", *_CATEGORIES)
    if small_cell < 1:
        raise ValueError("small_cell must be positive")
    if len(raw) != 1 or not set(required).issubset(raw):
        raise ValueError("Expected one structured WMA aggregate")
    values = {key: int(raw.iloc[0][key]) for key in required}
    if any(pd.isna(raw.iloc[0][key]) for key in required):
        raise ValueError("Invalid null aggregate")
    n = values["cohort_days"]
    if n < 1 or any(values[k] < 0 for k in required):
        raise ValueError("Invalid structured WMA counts")
    if sum(values[k] for k in _CATEGORIES) != n:
        raise ValueError("Structured WMA categories do not partition cohort")
    suppress = any(0 < values[k] < small_cell for k in _CATEGORIES)
    return pd.DataFrame([
        {"measure": key,
         "patient_days": "suppressed" if suppress else str(values[key])}
        for key in required
    ])



def protect_structured_wm_compact_counts(
    raw: pd.DataFrame, *, small_cell: int = 11
) -> pd.DataFrame:
    """Broad, complementary-suppressed rest/generic numeric WMSI coverage.

    The detailed mutually exclusive source categories can contain tiny
    cells and are intentionally NOT released in this compact view.
    A generic/rest WMSI is source feasibility, NOT an adjudicated
    normal/abnormal label or a territory reference.
    """
    if small_cell < 1:
        raise ValueError("small_cell must be positive")
    # Check the underlying full partition for internal consistency;
    # do not publish those protected detailed categories.
    protect_structured_wm_counts(raw, small_cell=small_cell)
    keys = ("cohort_days", "unique_eims_test_days",
            "unique_eims_rest_generic_numeric_wmsi")
    if len(raw) != 1 or not set(keys).issubset(raw):
        raise ValueError("Expected one complete compact WMSI aggregate")
    row = raw.iloc[0]
    if any(pd.isna(row[k]) for k in keys):
        raise ValueError("Null compact WMSI count")
    n, eligible, wmsi = (int(row[k]) for k in keys)
    no = int(row["no_eims_tte"]) + int(row["multiple_eims_ttes"])
    if not (0 <= wmsi <= eligible <= n) or eligible + no != n:
        raise ValueError("Inconsistent compact WMSI categories")
    partitions = (
        (eligible, n - eligible),
        (wmsi, eligible - wmsi),
        (wmsi, n - wmsi),
    )
    hide = any(0 < c < small_cell for p in partitions for c in p)
    counts = {
        "cohort_days": n,
        "unique_eims_with_rest_or_generic_numeric_wmsi": wmsi,
        "without_qualifying_unique_eims_wmsi": n - wmsi,
    }
    return pd.DataFrame([
        {"measure": k, "patient_days": "suppressed" if hide else str(v)}
        for k, v in counts.items()
    ])


def run_eims_structured_wm_audit(
    eng, study: dict, *, report_style: str = "detailed"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (nonpatient source type metadata, protected coverage)."""
    cfg = study["modality"]
    start, end = str(study["index_start"]), str(study["index_end"])
    def query(sql: str) -> pd.DataFrame:
        return eng.client.query(
            eng.render(sql, {}), location=eng.location
        ).to_dataframe()

    # Metadata describes dictionary *possibilities*; it does not
    # establish that a named result is present on this cohort.
    metadata = query(structured_wm_type_metadata_sql(cfg))
    if report_style not in ("detailed", "compact"):
        raise ValueError("report_style must be detailed or compact")
    protect = (
        protect_structured_wm_compact_counts if report_style == "compact"
        else protect_structured_wm_counts
    )
    coverage = protect(
        query(structured_wm_source_sql(cfg, start=start, end=end)),
        small_cell=int(study.get("small_cell", 11))
    )
    return metadata, coverage
