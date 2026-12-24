"""Read-only, UNAPPROVED EIMS-to-Epic conventional-TTE crosswalk candidates.

The observed Epic = floor(EIMS datetime to minute) relationship is a
testable *timestamp hypothesis*, not clinical evidence of identical studies.
Only one-to-one same-patient/index-day conventional-TTE records can become
PROVISIONAL_ADJUDICATION_CANDIDATE. Other same-day sources, repeats,
incompatible/unknown exam types and timestamp exceptions remain withheld.

All identifiers, candidate measurements and exact counts are PRIVATE MCP data.
No BigQuery writes, persisted crosswalk, DICOM claims, cohort rebuild or
changes to the existing conservative selection policy occur here.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd

from cardioai_mcp.config import load_cohort
from .cohort_extraction_preview import (
    _KEYS, _VOLUME_NAMES, compare_echo_completeness,
    suppress_completeness_comparison,
)
from .eims_first_extractor import run_eims_first_extraction_preview
from .eims_timing_encounter_diagnostic import (
    EimsTimingEncounterDiagnostics, diagnose_eims_timing_encounters,
    discover_echo_encounter_field, eims_timing_encounter_rows_sql,
)
from .exam_resolution import _TTE_INCLUDE, _TTE_EXCLUDE
from .phase2_stage2_preflight import (
    _REVIEW_EXAM, prepare_phase2_eims_overlay,
)

_EPIC = "47918"
_STUDY = "CA-AGENTS-VAL-PHASE2"
_CANDIDATE = "PROVISIONAL_ADJUDICATION_CANDIDATE"
_FALLBACK_CANDIDATE = "PROVISIONAL_EIMS_ACCESSION_MISSING_CANDIDATE"
_REASON = (
    _CANDIDATE,
    _FALLBACK_CANDIDATE,
    "NOT_CROSS_SOURCE_REVIEW",
    "COMPETING_OR_MULTIPLE_TTES",
    "SOURCE_PAIR_MISSING",
    "NOT_EPIC_SOURCE",
    "EXAM_TYPE_UNVERIFIED",
    "INCOMPATIBLE_EXAM_SCOPE",
    "TIMESTAMP_MISSING",
    "TIMESTAMP_NOT_MINUTE_TRUNCATION",
    "ACCESSION_MISSING_OR_DIFFERENT",
    "ACCESSION_CONFLICT",
    "EPIC_ACCESSION_MISSING",
    "ACCESSION_REUSED_WITHIN_COHORT",
)


@dataclass(repr=False)
class ProvisionalEchoCrosswalk:
    """Private per-patient data must remain inside Mayo MCP."""

    private_review: pd.DataFrame = field(repr=False)
    private_candidate_pairs: pd.DataFrame = field(repr=False)
    private_overlay: pd.DataFrame = field(repr=False)
    private_volume_impact: pd.DataFrame = field(repr=False)
    private_completeness: pd.DataFrame = field(repr=False)
    safe_candidate_summary: pd.DataFrame = field(repr=False)
    safe_completeness: pd.DataFrame = field(repr=False)


def _normalize(frame: pd.DataFrame) -> pd.DataFrame:
    if not set(_KEYS).issubset(frame):
        raise ValueError("Missing patient/index-day identity")
    out = frame.copy(deep=True)
    out["index_date"] = pd.to_datetime(out.index_date, errors="raise").dt.date
    if out[_KEYS].isna().any().any() or out.duplicated(_KEYS).any():
        raise ValueError("Missing or duplicate cohort identity")
    return out


def _tte_scope(description) -> str | None:
    """Coarse *screening* only; lexical descriptors are not clinical equivalence."""
    if pd.isna(description):
        return None
    text = " ".join(str(description).split())
    if not text or not _TTE_INCLUDE.search(text) or _TTE_EXCLUDE.search(text):
        return None
    if re.search(r"\b(limited|focused)\b", text, flags=re.I):
        return "limited"
    return "conventional_unspecified_or_complete"


def _compatible_type(eims_description, epic_description) -> str:
    first, second = _tte_scope(eims_description), _tte_scope(epic_description)
    if first is None or second is None:
        return "EXAM_TYPE_UNVERIFIED"
    # Avoid treating full/unspecified and limited/focused studies as equivalent.
    if first != second:
        return "INCOMPATIBLE_EXAM_SCOPE"
    return "TYPE_SCREEN_PASSED_NOT_CLINICALLY_CONFIRMED"


def _same_nonempty_accession(first, second) -> bool:
    """Conservative equality screen, NOT a Mayo-verified accession crosswalk."""
    if pd.isna(first) or pd.isna(second):
        return False
    a, b = str(first).strip().upper(), str(second).strip().upper()
    return bool(a and b and a == b)


def _accession_fallback_decision(eims_value, epic_value) -> str:
    """An engineering screen, NOT verified exam identity.

    Only a missing EIMS accession with a populated Epic accession is
    eligible for fallback. Two populated but different accessions are
    withheld; missing Epic never qualifies.
    """
    def normalized(value):
        if pd.isna(value):
            return None
        value = str(value).strip().upper()
        return value or None

    eims, epic = normalized(eims_value), normalized(epic_value)
    if epic is None:
        return "EPIC_ACCESSION_MISSING"
    if eims is None:
        return _FALLBACK_CANDIDATE
    return _CANDIDATE if eims == epic else "ACCESSION_CONFLICT"


def _truncate_match(eims_value, epic_value) -> str:
    first = pd.to_datetime(eims_value, errors="coerce")
    second = pd.to_datetime(epic_value, errors="coerce")
    if pd.isna(first) or pd.isna(second):
        return "TIMESTAMP_MISSING"
    if (first.tzinfo is None) != (second.tzinfo is None):
        return "TIMESTAMP_NOT_MINUTE_TRUNCATION"
    if first.floor("min") == second:
        return "MINUTE_TRUNCATION_MATCH"
    return "TIMESTAMP_NOT_MINUTE_TRUNCATION"


def _safe_binary(n: int, selected: int, small_cell: int) -> pd.DataFrame:
    if n < 1 or not (0 <= selected <= n) or small_cell < 1:
        raise ValueError("Invalid candidate summary denominator")
    withheld = n - selected
    safe = n >= small_cell and all(
        k == 0 or k >= small_cell for k in (selected, withheld)
    )
    return pd.DataFrame([
        {"disposition": "provisional_adjudication_candidate", "patient_days": (
            str(selected) if safe else "suppressed"
        ), "status": "DISCLOSURE_REVIEW_REQUIRED" if safe else "SUPPRESSED"},
        {"disposition": "not_provisionally_matched", "patient_days": (
            str(withheld) if safe else "suppressed"
        ), "status": "DISCLOSURE_REVIEW_REQUIRED" if safe else "SUPPRESSED"},
    ])


def prepare_provisional_echo_crosswalk(
    baseline: pd.DataFrame, staged: pd.DataFrame,
    timing: EimsTimingEncounterDiagnostics, *,
    small_cell: int = 11,
    require_shared_accession: bool = False,
    allow_missing_eims_accession_fallback: bool = False,
) -> ProvisionalEchoCrosswalk:
    """Evaluate identity candidates and WHAT-IF LV completeness; never persist.

    Optionally require both source accessions to match, strictly as an
    unconfirmed engineering assumption. Original behavior stays the default.

    All patient-day screening uses the original conservative staged policy.
    Potential new EIMS volume values are proposed only for missing baseline
    values on provisionally linked EIMS/Epic records.
    """
    if allow_missing_eims_accession_fallback and not require_shared_accession:
        raise ValueError("Accession fallback requires explicit accession mode")
    saved = _normalize(baseline)
    prepared = _normalize(staged)
    days = _normalize(timing.private_days)
    expected_staged = set(_KEYS + ["exam_status", "eims_echo_test_fpk"] + list(_VOLUME_NAMES))
    expected_days = set(_KEYS + [
        "pair_scope", "eims_test_records", "other_test_records", "total_test_records"
    ])
    if not expected_staged.issubset(prepared) or not expected_days.issubset(days):
        raise ValueError("Missing staged or source topology fields")
    if not len(saved) or small_cell < 1:
        raise ValueError("Empty cohort or invalid threshold")
    if len(prepared) != len(saved) or len(days) != len(saved):
        raise ValueError("Staged/topology cardinality differs from saved cohort")
    conservative, _ = prepare_phase2_eims_overlay(saved, prepared)
    pairs = timing.private_pairs.copy(deep=True)
    pair_cols = _KEYS + [
        "eims_fpk", "other_fpk", "other_source_id",
        "eims_datetime", "other_datetime", "eims_test_description",
        "other_test_description", "competing_records",
    ]
    if require_shared_accession:
        pair_cols += ["eims_accession", "other_accession"]
    if pairs.empty:
        pairs = pd.DataFrame(columns=pair_cols)
    if not set(pair_cols).issubset(pairs):
        raise ValueError("Missing source test pair evidence")
    unique_pairs = pairs.loc[pairs.competing_records.eq(False)].copy()
    if pairs.competing_records.isna().any():
        raise ValueError("Missing competing-record flag")
    if unique_pairs.duplicated(_KEYS).any():
        raise ValueError("Ambiguous source pair identity")
    if not unique_pairs.empty:
        unique_pairs["index_date"] = pd.to_datetime(
            unique_pairs.index_date, errors="raise"
        ).dt.date
        if unique_pairs[_KEYS + ["eims_fpk", "other_fpk"]].isna().any().any():
            raise ValueError("Missing source FPK identity")
        if unique_pairs.eims_fpk.eq(unique_pairs.other_fpk).any():
            raise ValueError("Same FPK cannot identify two source tests")
        matched = unique_pairs[_KEYS].merge(
            saved[_KEYS], on=_KEYS, how="left", indicator=True,
            validate="one_to_one",
        )
        if not matched["_merge"].eq("both").all():
            raise ValueError("Source pairs outside saved cohort")
    # Join explicitly by BOTH patient and index day. Never use date alone.
    frame = saved[_KEYS + list(_VOLUME_NAMES)].merge(
        prepared[_KEYS + [
            "exam_status", "eims_echo_test_fpk", *_VOLUME_NAMES
        ]], on=_KEYS, suffixes=("_saved", "_staged"),
        how="left", validate="one_to_one", indicator=True,
    )
    if len(frame) != len(saved) or not frame["_merge"].eq("both").all():
        raise ValueError("Staged candidate keys differ from baseline")
    frame = frame.drop(columns="_merge")
    frame = frame.merge(
        days[_KEYS + ["pair_scope", "eims_test_records", "other_test_records",
                      "total_test_records"]], on=_KEYS, how="left", indicator=True, validate="one_to_one",
    )
    if not frame["_merge"].eq("both").all():
        raise ValueError("TTE topology keys differ from baseline")
    frame = frame.drop(columns="_merge")
    frame = frame.merge(
        unique_pairs[pair_cols], on=_KEYS, how="left", validate="one_to_one",
        indicator=True,
    )
    frame = frame.rename(columns={"_merge": "pair_merge"})
    statuses = []
    for row in frame.to_dict("records"):
        if row["exam_status"] != _REVIEW_EXAM:
            decision = "NOT_CROSS_SOURCE_REVIEW"
        elif (row["pair_scope"] != "unique"
              or row["eims_test_records"] != 1
              or row["other_test_records"] != 1
              or row["total_test_records"] != 2):
            decision = "COMPETING_OR_MULTIPLE_TTES"
        elif row["pair_merge"] != "both":
            decision = "SOURCE_PAIR_MISSING"
        elif str(row["eims_fpk"]).strip() != str(row["eims_echo_test_fpk"]).strip():
            raise ValueError("Staged EIMS test FPK contradicts source pair")
        elif str(row["other_source_id"]).strip() != _EPIC:
            decision = "NOT_EPIC_SOURCE"
        else:
            type_screen = _compatible_type(
                row["eims_test_description"], row["other_test_description"],
            )
            if type_screen != "TYPE_SCREEN_PASSED_NOT_CLINICALLY_CONFIRMED":
                decision = type_screen
            else:
                relationship = _truncate_match(row["eims_datetime"], row["other_datetime"])
                if relationship != "MINUTE_TRUNCATION_MATCH":
                    decision = relationship
                elif require_shared_accession:
                    if allow_missing_eims_accession_fallback:
                        decision = _accession_fallback_decision(
                            row["eims_accession"], row["other_accession"],
                        )
                    else:
                        decision = (
                            _CANDIDATE if _same_nonempty_accession(
                                row["eims_accession"], row["other_accession"],
                            ) else "ACCESSION_MISSING_OR_DIFFERENT"
                        )
                else:
                    decision = _CANDIDATE
        statuses.append(decision)
    frame["review_status"] = statuses
    if require_shared_accession:
        # Local cohort check only. Global source-system uniqueness still
        # requires Adam/Mayo. Ambiguous accessions cannot become candidates.
        mask = frame.review_status.isin(
            (_CANDIDATE, _FALLBACK_CANDIDATE)
        )
        # In fallback mode EIMS may have no accession. Epic's populated
        # accession is therefore the unique key for ALL accepted candidates.
        key_col = (
            "other_accession" if allow_missing_eims_accession_fallback
            else "eims_accession"
        )
        normalized = (
            frame.loc[mask, key_col].astype("string")
            .str.strip().str.upper()
        )
        repeated = normalized.duplicated(keep=False)
        if repeated.any():
            frame.loc[normalized.index[repeated], "review_status"] = (
                "ACCESSION_REUSED_WITHIN_COHORT"
            )
    if not frame.review_status.isin(_REASON).all():
        raise ValueError("Unexpected candidate-screen outcome")
    selected = frame.review_status.isin((_CANDIDATE, _FALLBACK_CANDIDATE))
    proposed = conservative.copy(deep=True)
    conservative_keyed = _normalize(conservative).set_index(_KEYS)
    stage_keyed = prepared.set_index(_KEYS)
    saved_keyed = saved.set_index(_KEYS)
    select_keys = pd.MultiIndex.from_frame(frame.loc[selected, _KEYS])
    for metric in _VOLUME_NAMES:
        # Keep saved observations untouched; only stage new values when missing.
        missing_keys = select_keys.intersection(
            saved_keyed.index[saved_keyed[metric].isna()]
        )
        proposed_index = pd.MultiIndex.from_frame(_normalize(proposed)[_KEYS])
        mask = proposed_index.isin(missing_keys)
        if mask.any():
            proposed.loc[mask, metric] = stage_keyed.loc[
                proposed_index[mask], metric
            ].to_numpy()
    cohort_cfg = load_cohort("echo")
    conservative_report, _ = compare_echo_completeness(
        cohort_cfg, saved, conservative,
    )
    preview_report, _ = compare_echo_completeness(
        cohort_cfg, saved, proposed,
    )
    # Only LV volumes can differ from the existing conservative scenario.
    for name in conservative_report.element:
        if name not in _VOLUME_NAMES:
            before = conservative_report.loc[conservative_report.element.eq(name), "after"].iloc[0]
            after = preview_report.loc[preview_report.element.eq(name), "after"].iloc[0]
            if before != after:
                raise ValueError("Provisional crosswalk changed non-volume completeness")
    private_impact = []
    proposed_keyed = _normalize(proposed).set_index(_KEYS)
    n = len(saved)
    for metric in _VOLUME_NAMES:
        missing = saved_keyed[metric].isna()
        already_present = int((~missing).sum())
        conservative_new = int(
            (missing & conservative_keyed[metric].notna()).sum()
        )
        potential_new = int(
            (missing & proposed_keyed[metric].notna()).sum()
        ) - conservative_new
        if potential_new < 0 or potential_new > n:
            raise ValueError("Provisional what-if lost existing clinical volumes")
        private_impact.append({
            "metric": metric,
            "cohort_days": n,
            "saved_present": already_present,
            "conservative_new_fills": conservative_new,
            "additional_candidate_fills": potential_new,
            "conservative_after": already_present + conservative_new,
            "provisional_after": already_present + conservative_new + potential_new,
        })
    candidate_pairs = frame.loc[selected, _KEYS + [
        "eims_fpk", "other_fpk", "eims_datetime", "other_datetime",
        "eims_test_description", "other_test_description",
    ]].copy()
    safe_completeness = suppress_completeness_comparison(
        preview_report, cohort_size=n, small_cell=small_cell,
    )
    # Cumulative/differential disclosure: if this new scenario improves
    # over the PREVIOUS conservative scenario by a small cell, suppress
    # the entire affected metric even when the baseline-to-provisional
    # change by itself passes its local threshold.
    for impact in private_impact:
        delta = impact["additional_candidate_fills"]
        if 0 < delta < small_cell:
            mask = safe_completeness.element.eq(impact["metric"])
            for column in ("before_pct", "after_pct", "change_pp",
                           "after_gap_to_target_pp"):
                safe_completeness.loc[mask, column] = float("nan")
            safe_completeness.loc[mask, "status"] = "SUPPRESSED"
    return ProvisionalEchoCrosswalk(
        private_review=frame,
        private_candidate_pairs=candidate_pairs,
        private_overlay=proposed,
        private_volume_impact=pd.DataFrame(private_impact),
        private_completeness=preview_report,
        safe_candidate_summary=_safe_binary(n, int(selected.sum()), small_cell),
        safe_completeness=safe_completeness,
    )


def run_provisional_echo_crosswalk(
    eng, study: dict, *, require_shared_accession: bool = False,
    allow_missing_eims_accession_fallback: bool = False,
) -> ProvisionalEchoCrosswalk:
    """Mayo read-only runner: single staged extraction, no cohort writes."""
    if study.get("study_id") != _STUDY:
        raise ValueError("Unexpected study ID")
    saved = eng.read_table("echo_analytic")
    staged, _ = run_eims_first_extraction_preview(eng, study)
    encounter_column, metadata_status = discover_echo_encounter_field(eng, study)
    source_tests = eng.query(eims_timing_encounter_rows_sql(
        study["modality"],
        start=str(study["index_start"]), end=str(study["index_end"]),
        encounter_column=encounter_column,
    ))
    timing = diagnose_eims_timing_encounters(
        saved, staged, source_tests, encounter_field_status=metadata_status,
        small_cell=int(study.get("small_cell", 11)),
    )
    return prepare_provisional_echo_crosswalk(
        saved, staged, timing, small_cell=int(study.get("small_cell", 11)),
        require_shared_accession=require_shared_accession,
        allow_missing_eims_accession_fallback=allow_missing_eims_accession_fallback,
    )
