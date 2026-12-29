"""Synthetic-only Echo blinded-review allocation diagnostics (no patient data).

The current label-audit sampler double-reads 20% of HUMAN-READ rows.
That is not necessarily 20% of all sampled reports in --auto triage.
This module does not change reviewer assignments or approve a protocol.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from annotation.select import load_tasks


@dataclass(repr=False)
class SyntheticEchoReaderAllocationReview:
    """Private per-case inspection is deliberately not retained."""
    status: str = "ENGINEERING_ONLY_CLINICAL_DENOMINATOR_NOT_SIGNED"
    findings: dict[str, object] = field(repr=False, default_factory=dict)


def inspect_synthetic_echo_reader_allocation(key: pd.DataFrame) -> SyntheticEchoReaderAllocationReview:
    """Inspect only synthetic keys; emit booleans/denominator labels, not counts.

    This refuses real rows even when callers provide a fabricated audit_id.
    Do not use as a Mayo clinical review preflight.
    """
    needed = {
        "audit_id", "study_id", "auto_mode", "auto_settled",
        "auditor_1", "auditor_2", "ds_verify", "mandatory_human_review",
    }
    if not isinstance(key, pd.DataFrame) or key.empty or not needed.issubset(key):
        raise ValueError("Invalid synthetic Echo audit key")
    if key.columns.duplicated().any():
        raise ValueError("Duplicate Echo audit key columns")
    if not key.study_id.astype(str).str.fullmatch(r"SIM_REPORT_[0-9]{6}").all():
        raise PermissionError("Only synthetic report audit IDs are supported")
    if key.audit_id.isna().any() or key.audit_id.duplicated().any():
        raise ValueError("Missing or duplicate audit IDs")
    for col in ("auto_settled", "ds_verify", "mandatory_human_review"):
        if not key[col].map(lambda x: isinstance(x, bool)).all():
            raise ValueError("Expected in-memory Boolean audit flags")
    if not key.auto_mode.isin(("triage", "assist")).all():
        raise ValueError("Unexpected automatic-audit mode")
    a1 = key.auditor_1.fillna("").astype(str)
    a2 = key.auditor_2.fillna("").astype(str)
    has1, has2 = a1.ne(""), a2.ne("")
    if (has2 & ~has1).any() or (has2 & a1.eq(a2)).any():
        raise ValueError("Invalid blinded second-reader assignment")
    if (key.mandatory_human_review & (key.auto_settled | ~has1)).any():
        raise ValueError("Uncertain/contradictory source reports were auto-settled")
    if (key.ds_verify & (~key.auto_settled | ~has1)).any():
        raise ValueError("Automatic-settlement verification allocation is inconsistent")
    if ((~key.auto_settled) & ~has1).any():
        raise ValueError("Unsettled audit row lacks a blinded human reader")

    cfg = load_tasks()["label_audit"]
    declared = float(cfg["second_auditor_fraction"])
    if declared != 0.20:
        raise ValueError("Unexpected configured second-reader fraction")
    n_selected, n_human, n_second = len(key), int(has1.sum()), int(has2.sum())
    n_expected = int(round(declared * n_human))
    if n_second != n_expected:
        raise ValueError("Second-reader count differs from configured human-read denominator")
    if key.auto_mode.eq("assist").all() and n_human != n_selected:
        raise ValueError("Assist audit must assign all selected reports to people")

    # Avoid patient/small-cell counts and actual identifiers in outputs.
    return SyntheticEchoReaderAllocationReview(findings={
        "sampler_allocation_consistent": True,
        "mandatory_human_review_respected": True,
        "second_reader_fraction": declared,
        "second_reader_denominator": "HUMAN_READ_REPORTS_NOT_ALL_SAMPLED_REPORTS",
        "all_selected_reports_human_read": n_human == n_selected,
        "cardiologist_blinded_spreadsheet_available": True,
        "browser_notebook_proposed_value_display_is_blinded": False,
        "clinical_scope_signed": False,
        "clinical_audit_authorized": False,
    })
