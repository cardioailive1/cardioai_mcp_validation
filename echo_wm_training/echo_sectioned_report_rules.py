"""Shared *provisional* NOTE+IMPRESSIONS parsing rules for Echo report-only QA.

Pure Python, no source access, persistence, audit assignments or clinical
validation. The same logic is used by synthetic-only manifest tests and
restricted Mayo read-only report previews. Outputs are NOT clinical truth.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import math
from typing import Any

import pandas as pd

from .echo_report_impressions_impact import compare_echo_sections
from .labels import parse_report

HEADS = ("wma_any", "terr_lad", "terr_rca", "terr_lcx", "global_hypokinesis")
LABELS = (*HEADS, "report_lvef")


@dataclass(repr=False)
class SectionedProposal:
    """Never print source text or tentative per-report classifications."""
    report_text: str = field(repr=False)
    proposed_labels: dict[str, object] = field(repr=False)
    screen_flags: dict[str, bool] = field(repr=False)
    source_section_review_required: bool = False


def _optional_impressions(impressions: object) -> str | None:
    """Normalize missing scalar values from pandas/BigQuery to None.

    Do not coerce nonmissing integers or other objects to strings: these
    must still fail source validation instead of becoming report text.
    """
    if impressions is None:
        return None
    if isinstance(impressions, str):
        return impressions
    if pd.api.types.is_scalar(impressions) and bool(pd.isna(impressions)):
        return None
    raise ValueError("ECHO_IMPRESSIONS must be text or absent")


def sectioned_text(note: str, impressions: str | None) -> str:
    if not isinstance(note, str) or not note.strip():
        raise ValueError("Saved ECHO_NOTE must be nonblank")
    imp = (_optional_impressions(impressions) or "").strip()
    return "[ECHO_NOTE]\n" + note + (
        "\n\n[ECHO_IMPRESSIONS]\n" + imp if imp else ""
    )


def propose_sectioned_report(
    note: str, impressions: str | None, *,
    unmentioned_normal: bool,
) -> SectionedProposal:
    """Conservative automated candidates requiring clinical adjudication.

    Never silently select the first numeric LVEF on a section conflict,
    accept a normal+abnormal wall-motion contradiction, or convert an
    uncertain interpretation to a definite clinical reference.
    """
    if type(unmentioned_normal) is not bool:
        raise ValueError("Explicit frozen Echo parser mode required")
    # Pandas can represent an absent ECHO_IMPRESSIONS as float NaN or
    # pd.NA; use one normalized value in text, impact flags and parser.
    normalized_impressions = _optional_impressions(impressions)
    text = sectioned_text(note, normalized_impressions)
    flags = compare_echo_sections(
        note, normalized_impressions, unmentioned_normal=unmentioned_normal,
    )
    n = parse_report(note, unmentioned_normal=unmentioned_normal)
    i = parse_report(normalized_impressions, unmentioned_normal=unmentioned_normal)
    c = parse_report(text, unmentioned_normal=unmentioned_normal)
    proposed = {label: c[label] for label in LABELS}

    # Compare each section's *expressed* interpretation for each head.
    # This flags an apparent discrepancy even when it represents genuinely
    # complementary information; only a clinical reader can resolve it.
    for label in HEADS:
        a, b = n[label], i[label]
        if not pd.isna(a) and not pd.isna(b) and a != b:
            proposed[label] = math.nan

    # Signed Section 5d uncertainty/contradiction handling.
    if c["wm_contradictory"] or c["wm_uncertain"]:
        for label in HEADS:
            proposed[label] = math.nan

    if flags["different_lvef_across_sections"]:
        proposed["report_lvef"] = math.nan

    review = bool(
        flags["review_required"] or c["wm_contradictory"] or c["wm_uncertain"]
    )
    return SectionedProposal(
        report_text=text,
        proposed_labels=proposed,
        screen_flags=flags,
        source_section_review_required=review,
    )
