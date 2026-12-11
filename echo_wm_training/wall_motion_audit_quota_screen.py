"""Read-only, pre-authorization Echo report audit QUOTA screening.

Unlike the rule-reader crosscheck (strict unmentioned_normal=False), this
screen uses the configured wall-motion model parser setting. It does not
construct an audit manifest, assign cases to readers, write any records,
match exams to DICOM, or provide accepted clinical references.

It screens only the existing saved *provisional patient-day report pool*,
not an independently verified exam/DICOM audit pool or a larger training
manifest. All result flags are cohort-derived and remain subject to Mayo's
cumulative disclosure review before external distribution.
"""
from __future__ import annotations

import pandas as pd

from annotation.label_audit import _hard_mask
from annotation.select import load_tasks
from .dataset import load_config
from .labels import parse_report

_ENDPOINTS = ("wma_any", "terr_lad", "terr_rca", "terr_lcx", "global_hypokinesis")
_TARGET = "echo_analytic_phase2_eims_epic_provisional_v1"


def screen_report_audit_quotas(
    analytic: pd.DataFrame,
    *,
    expected_n: int = 1500,
    tasks_cfg: dict | None = None,
    model_cfg: dict | None = None,
) -> pd.DataFrame:
    """Status-only candidate-pool screen against annotation/tasks.yaml quotas.

    False means the current saved *patient-day* pool lacks enough candidates
    for that particular planned top-up; it does not prove Mayo lacks reports
    elsewhere. True means only source feasibility, NOT audit authorization.
    """
    if expected_n <= 0 or len(analytic) != expected_n:
        raise ValueError("Unexpected saved cohort cardinality")
    required = {"person_id", "index_date", "echo_report"}
    if not required.issubset(analytic) or analytic.columns.duplicated().any():
        raise ValueError("Missing or duplicated saved cohort fields")
    keys = analytic[["person_id", "index_date"]].copy()
    keys["index_date"] = pd.to_datetime(keys.index_date, errors="raise").dt.date
    if keys.isna().any().any() or keys.duplicated().any():
        raise ValueError("Missing or duplicate patient-day keys")
    non_null = analytic["echo_report"].dropna()
    if not non_null.map(lambda x: isinstance(x, str)).all():
        raise ValueError("Non-text report content")

    config = tasks_cfg if tasks_cfg is not None else load_tasks()["label_audit"]
    echo = config["echo"]
    mcfg = model_cfg if model_cfg is not None else load_config()
    unmentioned_normal = mcfg["labels"]["unmentioned_normal"]
    if type(unmentioned_normal) is not bool:
        raise ValueError("Explicit model parser mode is required")
    if set(echo["labels"]) != set(_ENDPOINTS):
        raise ValueError("Unexpected Echo audit endpoint specification")
    random_n, min_positive, hard_n = (
        int(echo[k]) for k in ("random", "min_positive", "hard")
    )
    if min(random_n, min_positive, hard_n) <= 0:
        raise ValueError("Invalid Echo audit quota")
    text = analytic.echo_report.fillna("")
    eligible = text.str.strip().ne("")
    source = text[eligible]
    parsed = [parse_report(t, unmentioned_normal=unmentioned_normal) for t in source]
    rows = []
    for endpoint in _ENDPOINTS:
        positives = sum(p.get(endpoint) == 1 for p in parsed)
        negatives = sum(p.get(endpoint) == 0 for p in parsed)
        hard_mask = _hard_mask(source, echo["labels"][endpoint]["keywords"], config["hedge"])
        rows.append({
            "endpoint": endpoint,
            "random_300_target_feasible": bool(len(source) >= random_n),
            "parser_positive_topup_feasible": bool(positives >= min_positive),
            "parser_negative_at_least_11": bool(negatives >= 11),
            "hard_case_topup_feasible": bool(int(hard_mask.sum()) >= hard_n),
            "parser_unmentioned_normal": unmentioned_normal,
            "screen_scope": "SAVED_PROVISIONAL_PATIENT_DAY_REPORTS_ONLY",
            "clinical_reference": "NOT_ADJUDICATED",
            "exam_to_dicom_identity": "NOT_VERIFIED",
            "audit_authorization": "PENDING_CLINICAL_REVIEW",
        })
    return pd.DataFrame(rows)


def run_report_audit_quota_screen(eng, study: dict) -> pd.DataFrame:
    """Read only the previously saved engineering cohort. Never persist."""
    if study.get("study_id") != "CA-AGENTS-VAL-PHASE2":
        raise ValueError("Unexpected Echo study")
    return screen_report_audit_quotas(eng.read_table(_TARGET))
