"""Echo report-only NOTE+IMPRESSIONS V2 *read-only* preview (NOT a cohort).

Uses the frozen 5,000-row exploratory report source pool, preserving every
source-record key, patient-day, and ECHO_NOTE exactly. Enrichment is in memory
inside the approved Mayo runtime; the only returned fields are aggregate
Booleans meeting source disclosure thresholds. No BigQuery writes, report
case exports, reviewer assignment, or clinical reference/model scoring.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re

import pandas as pd

from annotation.label_audit import _hard_mask
from annotation.select import load_tasks
from .dataset import load_config
from .echo_sectioned_report_rules import HEADS, propose_sectioned_report
from .wall_motion_audit_quota_screen import screen_report_audit_quotas

_STUDY = "CA-AGENTS-VAL-PHASE2"
_POOL = "echo_wm_report_pool_20261211_v1"
_DATASET = re.compile(r"[A-Za-z0-9_-]+\.[A-Za-z0-9_]+\Z")
_KEYS = ("person_id", "index_date", "fpk", "source_id")
_COLS = (*_KEYS, "echo_report", "source_note", "impressions",
         "cohort_use", "clinical_reference_status", "dicom_match_status",
         "sampling_seed")
_SOURCE_IDS = frozenset(("12315", "47918"))


@dataclass(repr=False)
class EchoSectionedV2ReadOnlyPreview:
    """No source text, PHI, patient IDs, or small-cell counts in result."""
    scope: str = "EXPLORATORY_5000_SOURCE_REPORTS_ONLY"
    status: str = "PREVIEW_ONLY_NOT_AUTHORIZED_FOR_ADJUDICATION"
    source_reconciliation: str = "EXACT_ONE_TO_ONE_OR_FAIL_CLOSED"
    source_pool_unchanged: bool = True
    output_tables_created: bool = False
    evidence_flags: dict[str, bool] = field(repr=False, default_factory=dict)
    quota_flags: dict[str, dict[str, bool]] = field(repr=False, default_factory=dict)


def _read_v2_rows(eng, study: dict) -> pd.DataFrame:
    """Private Mayo query. No patient-record output is returned by the API."""
    if study.get("study_id") != _STUDY or getattr(eng, "dialect", None) != "bigquery":
        raise ValueError("Mayo BigQuery study required")
    ds = eng.schemas["modality"].replace(chr(96), "")
    if not _DATASET.fullmatch(ds):
        raise ValueError("Unexpected modality dataset")
    quote = chr(96)
    sql = f"""
WITH pool AS (
  SELECT person_id, index_date,
         CAST(echo_test_fpk AS STRING) AS fpk,
         CAST(row_source_id AS STRING) AS source_id,
         echo_report, cohort_use, clinical_reference_status,
         dicom_match_status, sampling_seed
  FROM {eng.work_name(_POOL)}
)
SELECT p.*, t.ECHO_NOTE AS source_note,
       t.ECHO_IMPRESSIONS AS impressions
FROM pool p
LEFT JOIN {quote}{ds}.FACT_ECHO_TEST{quote} t
  ON p.fpk = CAST(t.ECHO_TEST_FPK AS STRING)
 AND p.source_id = CAST(t.ROW_SOURCE_ID AS STRING)
"""
    return eng.client.query(
        eng.render(sql, {}), location=eng.location,
    ).to_dataframe()


def _validate_reconciled_rows(rows: pd.DataFrame, expected_n: int) -> None:
    if not isinstance(rows, pd.DataFrame) or rows.columns.duplicated().any():
        raise ValueError("Malformed report source")
    if len(rows) != expected_n or not set(_COLS).issubset(rows):
        raise ValueError("Saved report pool has changed cardinality/schema")
    if rows[list(_KEYS)].isna().any().any() or rows[list(_KEYS)].duplicated().any():
        raise ValueError("Missing or duplicate source/patient-day identity")
    if rows.person_id.duplicated().any() or rows.fpk.duplicated().any():
        raise ValueError("Source records no longer one-to-one")
    if not rows.source_id.astype(str).isin(_SOURCE_IDS).all():
        raise ValueError("Unexpected source")
    dates = pd.to_datetime(rows.index_date, errors="raise")
    if dates.isna().any():
        raise ValueError("Missing index date")
    status_cols = (
        "cohort_use", "clinical_reference_status",
        "dicom_match_status", "sampling_seed",
    )
    if rows[list(status_cols)].isna().any().any():
        raise ValueError("Missing explicit exploratory provenance")
    if not (rows.cohort_use.eq("EXPLORATORY_REPORT_AUDIT_ONLY")
            & rows.clinical_reference_status.eq("UNVERIFIED")
            & rows.dicom_match_status.eq("NOT_VERIFIED")).all():
        raise ValueError("Saved source no longer has exploratory-only provenance")
    if not (pd.to_numeric(rows.sampling_seed, errors="coerce") == 20261211).all():
        raise ValueError("Unexpected saved source sampling seed")
    if rows.source_note.isna().any() or rows.echo_report.isna().any():
        raise ValueError("Missing source ECHO_NOTE")
    if not rows.echo_report.map(
        lambda v: isinstance(v, str) and bool(v.strip())
    ).all():
        raise ValueError("Saved report not nonblank text")
    if not rows.source_note.eq(rows.echo_report).all():
        raise ValueError("Source narrative drift; do not construct V2 preview")
    if not rows.impressions.map(
        lambda v: pd.isna(v) or isinstance(v, str)
    ).all():
        raise ValueError("Invalid source impressions value")


def _evaluate_rows(rows: pd.DataFrame, *, expected_n: int, small: int,
                   config: dict, model_cfg: dict) -> EchoSectionedV2ReadOnlyPreview:
    """Pure in-memory status comparison, usable in synthetic unit tests."""
    _validate_reconciled_rows(rows, expected_n)
    if type(small) is not int or small < 11 or small > expected_n:
        raise ValueError("Invalid source disclosure threshold")
    if type(model_cfg["labels"]["unmentioned_normal"]) is not bool:
        raise ValueError("Echo parser mode must be frozen")
    if set(config["echo"]["labels"]) != set(HEADS):
        raise ValueError("Unexpected report-label endpoints")
    echo = config["echo"]
    min_positive, hard_n, random_n, missing_n = (
        int(echo[k]) for k in ("min_positive", "hard", "random", "missing")
    )
    if any(x <= 0 for x in (min_positive, hard_n, random_n, missing_n)):
        raise ValueError("Invalid audit targets")

    original = screen_report_audit_quotas(
        rows[["person_id", "index_date", "echo_report"]],
        expected_n=expected_n, tasks_cfg=config, model_cfg=model_cfg,
    ).set_index("endpoint")

    texts, proposed, flagged = [], [], []
    mode = model_cfg["labels"]["unmentioned_normal"]
    for note, imp in zip(rows.echo_report, rows.impressions):
        item = propose_sectioned_report(
            note, None if pd.isna(imp) else imp,
            unmentioned_normal=mode,
        )
        texts.append(item.report_text)
        proposed.append(item.proposed_labels)
        flagged.append(item.source_section_review_required)
    labels = pd.DataFrame(proposed)
    source = pd.Series(texts, dtype="string")
    kw = re.compile(echo["values"]["report_lvef"]["keywords"], re.I)
    missing_lvef_n = sum(
        bool(kw.search(t)) and pd.isna(p["report_lvef"])
        for t, p in zip(texts, proposed)
    )

    q: dict[str, dict[str, bool]] = {}
    for endpoint in HEADS:
        positive = int(labels[endpoint].eq(1).sum())
        negative = int(labels[endpoint].eq(0).sum())
        hard = int(_hard_mask(
            source, echo["labels"][endpoint]["keywords"], config["hedge"],
        ).sum())
        o = original.loc[endpoint]
        q[endpoint] = {
            "original_random_300_possible": bool(o["random_300_target_feasible"]),
            "v2_random_300_possible": bool(expected_n >= random_n),
            "original_positive_topup_possible": bool(o["parser_positive_topup_feasible"]),
            "v2_masked_positive_topup_possible": bool(positive >= min_positive),
            "original_hard_topup_possible": bool(o["hard_case_topup_feasible"]),
            "v2_hard_topup_possible": bool(hard >= hard_n),
            "v2_masked_negative_at_least_threshold": bool(negative >= small),
        }
    return EchoSectionedV2ReadOnlyPreview(
        evidence_flags={
            "reconciled_all_saved_source_records": True,
            "same_unique_patient_days": True,
            "section_review_population_at_least_threshold": bool(
                sum(flagged) >= small
            ),
            "v2_missing_lvef_topup_feasible": bool(missing_lvef_n >= missing_n),
            "all_v2_masked_positive_topups_feasible": all(
                item["v2_masked_positive_topup_possible"] for item in q.values()
            ),
            "all_v2_hard_topups_feasible": all(
                item["v2_hard_topup_possible"] for item in q.values()
            ),
            "source_reports_clinically_signed": False,
            "approved_physical_exam_identity": False,
            "clinical_audit_authorized": False,
        },
        quota_flags=q,
    )


def run_readonly_echo_sectioned_v2_preview(
    eng, study: dict,
) -> EchoSectionedV2ReadOnlyPreview:
    """Read-only screening of frozen V1 source pool, never saves any V2."""
    if study.get("study_id") != _STUDY or getattr(eng, "dialect", None) != "bigquery":
        raise ValueError("Mayo BigQuery study required")
    expected_n = 5000
    small = max(11, int(study.get("small_cell", 11)))
    if small > expected_n:
        raise ValueError("Disclosure threshold exceeds source cohort size")
    rows = _read_v2_rows(eng, study)
    return _evaluate_rows(
        rows, expected_n=expected_n, small=small,
        config=load_tasks()["label_audit"], model_cfg=load_config(),
    )
