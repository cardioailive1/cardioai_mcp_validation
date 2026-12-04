"""Independent echo report auto-audit vs strict wall-motion parser, read-only.

Both readers are RULE-BASED text algorithms:
  - echo_wm_training.labels.parse_report(unmentioned_normal=False)
  - annotation.auto_audit.AutoAuditor("echo")
Agreement is consistency only, NOT accuracy, clinical reference truth,
exam/DICOM matching, model scoring, or validation power.

No write/network operations. Patient-level discrepancies and report text
stay in the authorized Mayo MCP workspace. Suppressed counts remain
subject to *cumulative* disclosure review when combined with prior tables.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import pandas as pd

from annotation.auto_audit import AutoAuditor
from .labels import parse_report

_KEYS = ["person_id", "index_date"]
_FIELDS = (
    "wma_any", "terr_lad", "terr_rca", "terr_lcx", "global_hypokinesis",
)
_CATEGORIES = (
    "agree_positive", "agree_negative", "disagree",
    "parser_only", "auditor_only", "auditor_uncertain",
    "both_unlabeled",
)


@dataclass(repr=False)
class EchoAutoLabelCrosscheck:
    """All unsuppressed counts and case rows are PRIVATE Mayo MCP data."""

    private_summary: pd.DataFrame = field(repr=False)
    private_disagreement_queue: pd.DataFrame = field(repr=False)
    safe_summary: pd.DataFrame = field(repr=False)
    status: str = "RULE_BASED_READERS_ONLY_NOT_CLINICAL_REFERENCE"
    exam_match_status: str = "NOT_VERIFIED_EIMS_FPK_TO_DICOM_STUDY_IDENTITY"
    wmsi_status: str = "NOT_COVERED_BY_INDEPENDENT_AUTO_AUDITOR"


def _binary(value) -> int | None:
    if pd.isna(value):
        return None
    try:
        number = float(value)
    except (ValueError, TypeError):
        return None
    return int(number) if number in (0.0, 1.0) else None


def _independent_label(value) -> str:
    if value == "U":
        return "uncertain"
    if value == "NM" or value is None or pd.isna(value):
        return "not_mentioned"
    v = _binary(value)
    if v is None:
        raise ValueError("Unknown independent audit label")
    return "positive" if v == 1 else "negative"


def _category(parser, auditor: str) -> str:
    if auditor == "uncertain":
        return "auditor_uncertain"
    if parser is None:
        return "auditor_only" if auditor in ("positive", "negative") else "both_unlabeled"
    if auditor == "not_mentioned":
        return "parser_only"
    return ("agree_positive" if parser == 1 else "agree_negative") if (
        (parser == 1 and auditor == "positive")
        or (parser == 0 and auditor == "negative")
    ) else "disagree"


def _safe_counts(raw: pd.DataFrame, *, cohort_n: int, small_cell: int) -> pd.DataFrame:
    if cohort_n < 1 or small_cell < 1:
        raise ValueError("Invalid disclosure denominator")
    result = []
    keys = (
        *_CATEGORIES, "parser_labeled", "auditor_labeled",
        "both_labeled", "both_agreed",
    )
    for row in raw.to_dict("records"):
        if sum(int(row[k]) for k in _CATEGORIES) != cohort_n:
            raise ValueError("Crosscheck statuses do not reconcile")
        checks = [int(row[k]) for k in keys]
        suppressed = cohort_n < small_cell or any(
            0 < x < small_cell or 0 < cohort_n - x < small_cell
            for x in checks
        )
        record = {"endpoint": row["endpoint"]}
        for k in ("parser_labeled", "auditor_labeled", "both_agreed",
                  "disagree", "parser_only", "auditor_only",
                  "auditor_uncertain"):
            record[k] = "suppressed" if suppressed else str(int(row[k]))
        record["status"] = (
            "SUPPRESSED" if suppressed else "DISCLOSURE_REVIEW_REQUIRED"
        )
        record["exam_match_status"] = "UNVERIFIED"
        result.append(record)
    return pd.DataFrame(result)


def compare_echo_auto_labels(
    analytic: pd.DataFrame, *, expected_n: int = 1500,
    small_cell: int = 11,
) -> EchoAutoLabelCrosscheck:
    """Analyze current cohort's report text in memory; no writes or model use."""
    if expected_n < 1 or len(analytic) != expected_n:
        raise ValueError("Unexpected Echo candidate cohort cardinality")
    if not set(_KEYS + ["echo_report"]).issubset(analytic):
        raise ValueError("Missing cohort person/index-day or report text")
    if analytic.columns.duplicated().any():
        raise ValueError("Duplicate cohort columns")
    ids = analytic[_KEYS].copy()
    ids["index_date"] = pd.to_datetime(
        ids["index_date"], errors="raise"
    ).dt.date
    if ids.isna().any().any() or ids.duplicated(_KEYS).any():
        raise ValueError("Missing or duplicate cohort patient-day keys")
    texts = analytic["echo_report"].fillna("")
    if not texts.map(lambda value: isinstance(value, str)).all():
        raise ValueError("Invalid echo report text type")
    auditor = AutoAuditor("echo")
    main = [parse_report(t, unmentioned_normal=False) for t in texts]
    independent = [auditor.read(t) for t in texts]
    tally = {label: {key: 0 for key in _CATEGORIES} for label in _FIELDS}
    review = []
    for i, (reader, second) in enumerate(zip(main, independent)):
        for field in _FIELDS:
            a = _binary(reader[field])
            b = _independent_label(second[field])
            cls = _category(a, b)
            tally[field][cls] += 1
            if cls in ("disagree", "parser_only", "auditor_only",
                       "auditor_uncertain"):
                review.append({
                    "person_id": ids.iloc[i]["person_id"],
                    "index_date": ids.iloc[i]["index_date"],
                    "endpoint": field,
                    "parser_strict_label": a,
                    "independent_auditor_label": b,
                    "review_reason": cls,
                    "clinical_decision": None,
                    "reviewer": None,
                    "adjudication_rationale": None,
                })
    summary = []
    for field in _FIELDS:
        counts = tally[field]
        yes = counts["agree_positive"] + counts["agree_negative"]
        both = yes + counts["disagree"]
        parser = both + counts["parser_only"] + (
            # auditor U may coexist with parser present; do not infer from
            # coarse disjoint status. Calculate independently below.
            0
        )
        source_parser = sum(
            _binary(row[field]) is not None for row in main
        )
        source_auditor = sum(
            _independent_label(row[field]) in ("positive", "negative")
            for row in independent
        )
        summary.append({
            "endpoint": field,
            **counts,
            "parser_labeled": source_parser,
            "auditor_labeled": source_auditor,
            "both_labeled": both,
            "both_agreed": yes,
        })
    raw = pd.DataFrame(summary)
    # Cross-check absolute totals against the row-level logic.
    for row in raw.to_dict("records"):
        if row["parser_labeled"] < row["both_labeled"]:
            raise ValueError("Parser overlap exceeds its labeled population")
        if row["auditor_labeled"] != (
            row["both_labeled"] + row["auditor_only"]
        ):
            raise ValueError("Auditor overlap fails reconciliation")
    return EchoAutoLabelCrosscheck(
        private_summary=raw,
        private_disagreement_queue=pd.DataFrame(
            review, columns=[
                *_KEYS, "endpoint", "parser_strict_label",
                "independent_auditor_label", "review_reason",
                "clinical_decision", "reviewer", "adjudication_rationale",
            ],
        ),
        safe_summary=_safe_counts(raw, cohort_n=expected_n,
                                  small_cell=small_cell),
    )


def run_echo_auto_label_crosscheck(
    eng, study: dict, *,
    target: str = "echo_analytic_phase2_eims_epic_provisional_v1",
) -> EchoAutoLabelCrosscheck:
    """Read just the frozen engineering candidate cohort, never save labels."""
    if study.get("study_id") != "CA-AGENTS-VAL-PHASE2":
        raise ValueError("Unexpected study")
    if target != "echo_analytic_phase2_eims_epic_provisional_v1":
        raise ValueError("Cannot run against a scored or unapproved target name")
    return compare_echo_auto_labels(
        eng.read_table(target),
        expected_n=1500, small_cell=int(study.get("small_cell", 11)),
    )
