"""Read-only EIMS-versus-other-source TTE examination-identity investigation.

A shared accession/order plus close timestamps is a candidate for clinical
review, NEVER proof of one examination. Missing, conflicting or competing
identifiers are withheld. Neither this module nor its caller changes the
conservative LV-volume overlay or writes a cohort table.

PRIVATE day-level, pair-level and exact-count frames must stay inside MCP.
Even public-shaped aggregates require cumulative disclosure review before
release; this module only applies a conservative small-cell screen.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .cohort_extraction_preview import _KEYS, _VOLUME_NAMES
from .eims_first_extractor import run_eims_first_extraction_preview
from .eims_volume_eligibility import _EIMS, _clean_source
from .exam_resolution import tte_record_rows_sql
from .mcp_echo import _cfg, _t
from .phase2_stage2_preflight import _REVIEW_EXAM, prepare_phase2_eims_overlay

_EPIC = "47918"  # Mayo verified source ID; all other non-EIMS IDs remain "other".
_CLASSIFICATIONS = (
    "shared_identifier_close_time_candidate",
    "shared_identifier_time_review",
    "conflicting_identifiers",
    "distinct_identifier_evidence",
    "insufficient_identity_evidence",
    "multiple_other_source_tests",
    "unknown_other_source",
)
_STUDY_ID = "CA-AGENTS-VAL-PHASE2"
_TEST_COLUMNS = (
    "person_id", "index_date", "echo_test_fpk", "exam_datetime",
    "accession_number", "order_proc_id", "test_row_source_id",
)


@dataclass(repr=False)
class EimsExamIdentityDiagnostics:
    """Do not print the object: even its aggregate counts may be sensitive."""

    private_cases: pd.DataFrame = field(repr=False)
    private_pairs: pd.DataFrame = field(repr=False)
    private_exam_summary: pd.DataFrame = field(repr=False)
    private_volume_impact: pd.DataFrame = field(repr=False)
    safe_exam_summary: pd.DataFrame = field(repr=False)
    safe_volume_impact: pd.DataFrame = field(repr=False)


def eims_other_source_identity_rows_sql(
    modality_cfg: dict, *, start: str, end: str,
) -> str:
    """Cohort-scoped conventional-TTE tests with original source provenance.

    Accession/order and exam datetime come from FACT_ECHO_TEST via the
    established TTE query; test FPK is the sole join to ROW_SOURCE_ID.
    No patient/date join is used to link examinations to each other.
    """
    c = _cfg(modality_cfg)
    e = c["echo_test_columns"]
    return f"""
WITH tte AS ({tte_record_rows_sql(modality_cfg, start=start, end=end)})
SELECT DISTINCT tte.person_id, tte.index_date, tte.echo_test_fpk,
       tte.exam_datetime, tte.accession_number, tte.order_proc_id,
       CAST(t.ROW_SOURCE_ID AS STRING) AS test_row_source_id
FROM tte
JOIN {_t(c, 'echo_test_table')} t
  ON CAST(t.{e['test_key']} AS STRING) = tte.echo_test_fpk
"""


def _clean_id(value) -> str | None:
    if pd.isna(value):
        return None
    name = str(value).strip()
    return name or None


def _normalize_day(frame: pd.DataFrame) -> None:
    frame["index_date"] = pd.to_datetime(
        frame["index_date"], errors="raise"
    ).dt.date


def _prepare_tests(
    baseline: pd.DataFrame, tests: pd.DataFrame,
) -> dict[tuple, pd.DataFrame]:
    if not set(_TEST_COLUMNS).issubset(tests):
        raise ValueError("Missing TTE identity or source-provenance columns")
    keys = baseline[_KEYS].copy()
    _normalize_day(keys)
    if keys[_KEYS].isna().any().any() or keys.duplicated(_KEYS).any():
        raise ValueError("Saved cohort identity keys are invalid")
    t = tests[list(_TEST_COLUMNS)].copy()
    _normalize_day(t)
    for name in ("echo_test_fpk", "accession_number", "order_proc_id"):
        t[name] = t[name].map(_clean_id)
    t["test_row_source_id"] = t.test_row_source_id.map(_clean_source)
    t["exam_datetime"] = pd.to_datetime(
        t["exam_datetime"], errors="coerce",
    )
    if t[list(_KEYS) + ["echo_test_fpk"]].isna().any().any():
        raise ValueError("Source tests have missing patient/day/FPK keys")
    # A test identifier must not carry conflicting source or exam metadata.
    # Identical duplicate query rows are harmless, contradictory rows are not.
    t = t.drop_duplicates()
    if t.duplicated(list(_KEYS) + ["echo_test_fpk"]).any():
        raise ValueError("Conflicting metadata for an ECHO_TEST_FPK")
    t = t.merge(keys, on=_KEYS, how="inner", validate="many_to_one")
    return {key: group for key, group in t.groupby(_KEYS, dropna=False)}


def _pair_evidence(eims: pd.Series, other: pd.Series, max_seconds: int) -> dict:
    acc_a, acc_b = eims["accession_number"], other["accession_number"]
    ord_a, ord_b = eims["order_proc_id"], other["order_proc_id"]
    # Pandas may turn missing identifiers into NaN/pd.NA after mapping
    # and DataFrame construction. Neither is the same as Python None:
    # NaN != NaN must not become evidence of different examinations.
    have_acc = pd.notna(acc_a) and pd.notna(acc_b)
    have_ord = pd.notna(ord_a) and pd.notna(ord_b)
    shared_acc = bool(have_acc and acc_a == acc_b)
    shared_ord = bool(have_ord and ord_a == ord_b)
    different_acc = bool(have_acc and acc_a != acc_b)
    different_ord = bool(have_ord and ord_a != ord_b)
    when_a, when_b = eims["exam_datetime"], other["exam_datetime"]
    delta = (
        abs((when_a - when_b).total_seconds())
        if pd.notna(when_a) and pd.notna(when_b)
        else None
    )
    if (shared_acc or shared_ord) and (different_acc or different_ord):
        status = "conflicting_identifiers"
    elif shared_acc or shared_ord:
        status = (
            "shared_identifier_close_time_candidate"
            if delta is not None and delta <= max_seconds
            else "shared_identifier_time_review"
        )
    elif different_acc or different_ord:
        status = "distinct_identifier_evidence"
    else:
        status = "insufficient_identity_evidence"
    return {
        "comparison": status,
        "shared_accession": bool(shared_acc),
        "shared_order": bool(shared_ord),
        "different_accession": bool(different_acc),
        "different_order": bool(different_ord),
        "timestamp_distance_seconds": delta,
    }


def _suppress_comparison(
    exam: pd.DataFrame, volume: pd.DataFrame, *,
    denominator: int, small_cell: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply joint partition suppression across exams and *both* volume metrics.

    No detailed category is released if any part/complement is small.
    All-or-nothing suppression also guards against subtracting the visible
    metric totals from the visible exam totals in a single report.
    """
    counts = exam.patient_days.tolist() + volume.patient_days.tolist()
    suppress = any(
        (0 < count < small_cell)
        or (0 < denominator - count < small_cell)
        for count in counts
    )
    safe_exam = exam.copy()
    safe_volume = volume.copy()
    for frame in (safe_exam, safe_volume):
        frame["patient_days"] = (
            "suppressed" if suppress
            else frame["patient_days"].astype(str)
        )
        frame["status"] = (
            "SUPPRESSED" if suppress else "DISCLOSURE_REVIEW_REQUIRED"
        )
    return safe_exam, safe_volume


def diagnose_eims_exam_identity(
    baseline: pd.DataFrame,
    candidates: pd.DataFrame,
    test_rows: pd.DataFrame,
    *,
    small_cell: int = 11,
    max_seconds: int = 60,
) -> EimsExamIdentityDiagnostics:
    """Classify conflicting source-test days; do not approve any candidate.

    Only a *single* EIMS FPK and other conventional-TTE source record on
    the saved index day is considered. Cases with multiple other records
    remain ambiguous regardless of any matching identifier.
    """
    if small_cell < 1 or max_seconds < 0 or len(baseline) < 1:
        raise ValueError("Invalid diagnostic denominator or thresholds")
    # Reuse production preflight's fail-closed source, value and key checks.
    prepare_phase2_eims_overlay(baseline, candidates)
    needed = set(_KEYS + ["exam_status", "eims_echo_test_fpk"] + list(_VOLUME_NAMES))
    if not needed.issubset(candidates):
        raise ValueError("Missing staged EIMS test identity or volume columns")
    saved = baseline[_KEYS + list(_VOLUME_NAMES)].copy()
    stage = candidates[list(needed)].copy()
    _normalize_day(saved)
    _normalize_day(stage)
    day = saved.merge(
        stage, on=_KEYS, how="left",
        suffixes=("_saved", "_candidate"),
        indicator=True, validate="one_to_one",
    )
    if len(day) != len(saved) or not day["_merge"].eq("both").all():
        raise ValueError("Staged EIMS identity is not aligned to the cohort")
    tests = _prepare_tests(baseline, test_rows)

    cases = []
    pairs = []
    for record in day.loc[day.exam_status.eq(_REVIEW_EXAM)].to_dict("records"):
        key = (record["person_id"], record["index_date"])
        tests_on_day = tests.get(key)
        if tests_on_day is None:
            raise ValueError("Missing source TTE records on a staged review day")
        eims = tests_on_day.loc[tests_on_day.test_row_source_id.eq(_EIMS)]
        others = tests_on_day.loc[~tests_on_day.test_row_source_id.eq(_EIMS)]
        if len(eims) != 1 or others.empty:
            raise ValueError("TTE source topology differs from staged EIMS candidates")
        e = eims.iloc[0]
        if _clean_id(record["eims_echo_test_fpk"]) != e["echo_test_fpk"]:
            raise ValueError("Staged EIMS FPK differs from the source TTE")
        if len(others) > 1:
            classification = "multiple_other_source_tests"
        elif others.test_row_source_id.isna().any():
            classification = "unknown_other_source"
        else:
            classification = _pair_evidence(e, others.iloc[0], max_seconds)[
                "comparison"
            ]
        for _, other in others.iterrows():
            evidence = _pair_evidence(e, other, max_seconds)
            pairs.append({
                **dict(zip(_KEYS, key)),
                "eims_echo_test_fpk": e["echo_test_fpk"],
                "other_echo_test_fpk": other["echo_test_fpk"],
                "eims_test_row_source_id": e["test_row_source_id"],
                "other_test_row_source_id": other["test_row_source_id"],
                "other_source_type": (
                    "Epic" if other["test_row_source_id"] == _EPIC
                    else "other_known_source" if other["test_row_source_id"] is not None
                    else "unknown"
                ),
                "eims_accession_number": e["accession_number"],
                "other_accession_number": other["accession_number"],
                "eims_order_proc_id": e["order_proc_id"],
                "other_order_proc_id": other["order_proc_id"],
                "eims_exam_datetime": e["exam_datetime"],
                "other_exam_datetime": other["exam_datetime"],
                "day_classification": classification,
                **evidence,
            })
        item = {**dict(zip(_KEYS, key)), "classification": classification,
                "other_test_count": len(others)}
        for metric in _VOLUME_NAMES:
            item[metric + "_withheld_missing"] = bool(
                pd.notna(record[metric + "_candidate"])
                and pd.isna(record[metric + "_saved"])
            )
        cases.append(item)

    case_columns = _KEYS + ["classification", "other_test_count"] + [
        metric + "_withheld_missing" for metric in _VOLUME_NAMES
    ]
    private_cases = pd.DataFrame(cases, columns=case_columns)
    private_pairs = pd.DataFrame(pairs, columns=[
        *_KEYS, "eims_echo_test_fpk", "other_echo_test_fpk",
        "eims_test_row_source_id", "other_test_row_source_id",
        "other_source_type", "eims_accession_number",
        "other_accession_number", "eims_order_proc_id",
        "other_order_proc_id", "eims_exam_datetime",
        "other_exam_datetime", "day_classification", "comparison",
        "shared_accession", "shared_order", "different_accession",
        "different_order", "timestamp_distance_seconds",
    ])
    review_n = len(private_cases)
    exam_counts = private_cases.classification.value_counts()
    private_exam = pd.DataFrame([
        {"classification": label, "patient_days": int(exam_counts.get(label, 0))}
        for label in _CLASSIFICATIONS
    ])
    if int(private_exam.patient_days.sum()) != review_n:
        raise ValueError("Source identity classifications do not reconcile")
    volume = []
    for metric in _VOLUME_NAMES:
        impacted = private_cases.loc[
            private_cases[metric + "_withheld_missing"]
        ].classification.value_counts()
        for label in _CLASSIFICATIONS:
            volume.append({
                "metric": metric,
                "classification": label,
                "patient_days": int(impacted.get(label, 0)),
            })
        if int(impacted.sum()) > review_n:
            raise ValueError("Source identity volume impact exceeds review days")
    private_volume = pd.DataFrame(volume)
    safe_exam, safe_volume = _suppress_comparison(
        private_exam, private_volume,
        denominator=review_n, small_cell=small_cell,
    )
    return EimsExamIdentityDiagnostics(
        private_cases=private_cases,
        private_pairs=private_pairs,
        private_exam_summary=private_exam,
        private_volume_impact=private_volume,
        safe_exam_summary=safe_exam,
        safe_volume_impact=safe_volume,
    )


def run_eims_exam_identity_diagnostic(
    eng, study: dict, *, small_cell: int | None = None,
    max_seconds: int = 60,
) -> EimsExamIdentityDiagnostics:
    """MCP-only, read-only query runner. No BigQuery writes or source matching."""
    if study.get("study_id") != _STUDY_ID:
        raise ValueError("Unexpected study ID")
    baseline = eng.read_table("echo_analytic")
    staged, _ = run_eims_first_extraction_preview(eng, study)
    rows = eng.query(eims_other_source_identity_rows_sql(
        study["modality"],
        start=str(study["index_start"]),
        end=str(study["index_end"]),
    ))
    return diagnose_eims_exam_identity(
        baseline, staged, rows,
        small_cell=(
            int(study.get("small_cell", 11))
            if small_cell is None else small_cell
        ),
        max_seconds=max_seconds,
    )
