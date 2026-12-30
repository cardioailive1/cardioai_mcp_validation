"""Synthetic-only, section-aware Echo report audit candidate builder.

This is NOT a live Mayo candidate-pool builder and provides no clinical
authorization override. No database access, files, review assignments,
model scoring or physical examination matching.

Treat NOTE and IMPRESSIONS as two clinical evidence sections. Where they
differ, preserve the source text for future *authorized* human readers
and prevent a definite automatic label from being accepted as truth.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .dataset import load_config
from .echo_report_audit_contract import prepare_synthetic_echo_audit_contract
from .echo_sectioned_report_rules import (
    LABELS as _LABELS,
    propose_sectioned_report,
    sectioned_text,
)


@dataclass(repr=False)
class SyntheticSectionedEchoCandidate:
    """Synthetic output; no real patient- or report-level disclosure."""
    manifest: pd.DataFrame = field(repr=False)
    private_lineage: pd.DataFrame = field(repr=False)
    status: str = "SYNTHETIC_SECTIONED_REPORT_ONLY_NOT_AUTHORIZED"


def _combined_text(note: str, impressions: str | None) -> str:
    """Explicit boundaries for reviewers, not a final clinical report."""
    return sectioned_text(note, impressions)


def prepare_synthetic_sectioned_echo_candidate(
    pool: pd.DataFrame, *,
    expected_n: int | None = None,
) -> SyntheticSectionedEchoCandidate:
    """Require verified *synthetic* provenance before processing text."""
    if not isinstance(pool, pd.DataFrame) or "echo_impressions" not in pool:
        raise ValueError("Synthetic source fixture must include echo_impressions")
    # Base adapter validates synthetic-only source IDs, allowed source systems,
    # unverified clinical gates, nonmissing notes and uniqueness. It refuses
    # genuine Mayo patient/source record identifiers.
    base = prepare_synthetic_echo_audit_contract(pool, expected_n=expected_n)
    ordered = pool.sort_values(
        ["person_id", "index_date", "echo_test_fpk"], kind="stable"
    ).reset_index(drop=True)
    mode = load_config()["labels"]["unmentioned_normal"]
    if type(mode) is not bool:
        raise ValueError("Echo parser policy must be frozen")

    manifest = base.manifest.copy()
    manifest["source_section_review_required"] = False
    manifest["source_section_lvef_disagreement"] = False
    for i, row in enumerate(ordered.itertuples(index=False)):
        note, imp = row.echo_report, row.echo_impressions
        if not (imp is None or pd.isna(imp) or isinstance(imp, str)):
            raise ValueError("Impressions should be text or missing")
        if imp is None or pd.isna(imp):
            imp = None
        proposal = propose_sectioned_report(
            note, imp, unmentioned_normal=mode
        )
        manifest.at[i, "report_text"] = proposal.report_text
        manifest.at[i, "source_section_review_required"] = bool(
            proposal.source_section_review_required
        )
        manifest.at[i, "source_section_lvef_disagreement"] = bool(
            proposal.screen_flags["different_lvef_across_sections"]
        )
        for k in _LABELS:
            manifest.at[i, k] = proposal.proposed_labels[k]

    if not manifest["source_section_review_required"].map(
        lambda v: isinstance(v, (bool, np.bool_))
    ).all():
        raise ValueError("Invalid section-review flag")
    if not manifest.study_id.is_unique or not len(manifest) == len(base.manifest):
        raise ValueError("Synthetic candidate report identity changed")
    return SyntheticSectionedEchoCandidate(
        manifest=manifest,
        private_lineage=base.private_lineage.copy(),
    )
