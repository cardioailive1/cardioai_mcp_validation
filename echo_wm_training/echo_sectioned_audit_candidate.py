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
from .echo_report_impressions_impact import compare_echo_sections
from .labels import parse_report

_HEADS = ("wma_any", "terr_lad", "terr_rca", "terr_lcx",
          "global_hypokinesis")
_LABELS = (*_HEADS, "report_lvef")


@dataclass(repr=False)
class SyntheticSectionedEchoCandidate:
    """Synthetic output; no real patient- or report-level disclosure."""
    manifest: pd.DataFrame = field(repr=False)
    private_lineage: pd.DataFrame = field(repr=False)
    status: str = "SYNTHETIC_SECTIONED_REPORT_ONLY_NOT_AUTHORIZED"


def _combined_text(note: str, impressions: str | None) -> str:
    """Explicit boundaries for reviewers, not a final clinical report."""
    imp = (impressions or "").strip()
    if not imp:
        return "[ECHO_NOTE]\n" + note
    return "[ECHO_NOTE]\n" + note + "\n\n[ECHO_IMPRESSIONS]\n" + imp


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
    for i, row in enumerate(ordered.itertuples(index=False)):
        note, imp = row.echo_report, row.echo_impressions
        if not (imp is None or pd.isna(imp) or isinstance(imp, str)):
            raise ValueError("Impressions should be text or missing")
        if imp is None or pd.isna(imp):
            imp = None
        evidence = compare_echo_sections(
            note, imp, unmentioned_normal=mode
        )
        text = _combined_text(note, imp)
        parsed = parse_report(text, unmentioned_normal=mode)
        note_labels = parse_report(note, unmentioned_normal=mode)
        imp_labels = parse_report(imp, unmentioned_normal=mode)

        manifest.at[i, "report_text"] = text
        manifest.at[i, "source_section_review_required"] = bool(evidence["review_required"])
        for k in _LABELS:
            manifest.at[i, k] = parsed[k]

        # Cross-section disagreement is NOT a trustworthy clinical value.
        # An unchanged 1/1 is not a conflict; a 0/1 or 1/0 must be masked.
        for k in _HEADS:
            a, b = note_labels[k], imp_labels[k]
            if not pd.isna(a) and not pd.isna(b) and a != b:
                manifest.at[i, k] = np.nan

        # Global contradiction or uncertainty can implicate more than one
        # segment; the report-only screen cannot select a true territory.
        if parsed["wm_uncertain"] or parsed["wm_contradictory"]:
            for k in _HEADS:
                manifest.at[i, k] = np.nan
            manifest.at[i, "source_section_review_required"] = True

        # The one-section-first EF parser can appear definite even when
        # two valid sections contain inconsistent numeric values.
        if evidence["different_lvef_across_sections"]:
            manifest.at[i, "report_lvef"] = np.nan
            manifest.at[i, "source_section_review_required"] = True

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
