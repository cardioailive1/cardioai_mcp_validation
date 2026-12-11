"""Read-only, UNADJUDICATED wall-motion audit-pool screening.

Consumes the existing private per-endpoint summary from the two rule-based
readers. It performs no case selection, clinical adjudication, writes, patient
record export, or model scoring. Two-reader agreement is NOT clinical truth.
Threshold statuses are still cohort-derived disclosures and must be reviewed
under Mayo's cumulative disclosure rules before leaving the MCP workspace.
"""
from __future__ import annotations

import pandas as pd

_ENDPOINTS = (
    "wma_any", "terr_lad", "terr_rca", "terr_lcx", "global_hypokinesis",
)
_CATEGORIES = (
    "agree_positive", "agree_negative", "disagree", "parser_only",
    "auditor_only", "auditor_uncertain", "both_unlabeled",
)
_TOTALS = ("parser_labeled", "auditor_labeled", "both_labeled", "both_agreed")


def audit_pool_screen(audit, *, cohort_n: int = 1500, threshold: int = 11) -> pd.DataFrame:
    """Return PRIVATE internal threshold flags for all five categorical endpoints.

    Positive and negative mean both automated readers agreed; these
    are merely report-label candidates, not accepted clinical references.
    Human-review cases include parser-only, auditor-only, uncertain and
    directly conflicting reader outputs. Do not export the returned frame
    without Mayo disclosure review or use it to authorize the blinded audit.
    """
    if cohort_n < 1 or threshold < 11:
        raise ValueError("Invalid cohort or disclosure threshold")
    if getattr(audit, "status", None) != "RULE_BASED_READERS_ONLY_NOT_CLINICAL_REFERENCE":
        raise ValueError("Expected the unadjudicated rule-based audit")
    raw = audit.private_summary
    required = {"endpoint", *_CATEGORIES, *_TOTALS}
    if not isinstance(raw, pd.DataFrame) or not required.issubset(raw.columns):
        raise ValueError("Incomplete private audit summary")
    if len(raw) != len(_ENDPOINTS) or set(raw.endpoint) != set(_ENDPOINTS) or raw.endpoint.duplicated().any():
        raise ValueError("Unexpected or duplicate categorical endpoints")
    if raw[list(_CATEGORIES + _TOTALS)].isna().any().any():
        raise ValueError("Null private audit counts")

    records = []
    for r in raw.itertuples(index=False):
        vals = {col: getattr(r, col) for col in _CATEGORIES + _TOTALS}
        if any(not isinstance(v, (int, float)) or int(v) != v or not 0 <= v <= cohort_n
               for v in vals.values()):
            raise ValueError("Invalid private audit counts")
        if sum(vals[col] for col in _CATEGORIES) != cohort_n:
            raise ValueError("Audit categories do not reconcile to cohort")
        if vals["both_agreed"] != vals["agree_positive"] + vals["agree_negative"]:
            raise ValueError("Both-agreed total inconsistent")
        if vals["both_labeled"] != vals["both_agreed"] + vals["disagree"]:
            raise ValueError("Both-labeled total inconsistent")
        if not 0 <= vals["both_labeled"] <= min(vals["parser_labeled"], vals["auditor_labeled"]):
            raise ValueError("Audit reader totals inconsistent")
        review = sum(vals[col] for col in (
            "disagree", "parser_only", "auditor_only", "auditor_uncertain"
        ))
        records.append({
            "endpoint": r.endpoint,
            "two_reader_positive_ge_threshold": bool(vals["agree_positive"] >= threshold),
            "two_reader_negative_ge_threshold": bool(vals["agree_negative"] >= threshold),
            "both_readers_labeled_ge_threshold": bool(vals["both_labeled"] >= threshold),
            "review_disagreement_or_uncertainty_ge_threshold": bool(review >= threshold),
            "clinical_reference": "NOT_ADJUDICATED",
            "exam_to_dicom_identity": "NOT_VERIFIED",
            "audit_authorization": "PENDING_CLINICAL_REVIEW",
        })
    return pd.DataFrame(records).set_index("endpoint").loc[list(_ENDPOINTS)].reset_index()
