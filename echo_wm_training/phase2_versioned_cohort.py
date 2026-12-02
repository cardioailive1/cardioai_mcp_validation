"""Create-only, clinical-signoff-gated Echo Phase 2 EIMS cohort version.

The default path is an in-memory WHAT-IF based on the saved echo_analytic
cohort. Only LVEDV/LVESV missing values may be supplemented, and the
preflight's same-day-source exclusions are retained. No scores, imaging
crosswalk, or validation lock are inferred. Patient-level data stay in MCP.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from cardioai_mcp.config import load_cohort
from .cohort_extraction_preview import (
    _KEYS, _VOLUME_NAMES, compare_echo_completeness,
    suppress_completeness_comparison,
)
from .eims_first_extractor import run_eims_first_extraction_preview
from .phase2_eims_diagnostics import (
    EimsOverlayDiagnostics, diagnose_phase2_eims_overlay,
)
from .phase2_stage2_preflight import (
    phase2_nonimage_readiness, prepare_phase2_eims_overlay,
    suppress_phase2_exam_policy,
)

_STUDY_ID = "CA-AGENTS-VAL-PHASE2"
_TARGET_NAME = re.compile(r"echo_analytic_phase2_eims_v[1-9][0-9]*\Z")
DEFAULT_VERSION = "echo_analytic_phase2_eims_v1"


@dataclass(repr=False)
class EchoPhase2VersionPreview:
    """PRIVATE frames must not be printed, logged, or exported from MCP."""

    baseline: pd.DataFrame = field(repr=False)
    version: pd.DataFrame = field(repr=False)
    private_completeness: pd.DataFrame = field(repr=False)
    allowed_overlay: pd.DataFrame = field(repr=False)
    safe_completeness: pd.DataFrame
    safe_exam_policy: pd.DataFrame
    readiness: pd.DataFrame
    eims_diagnostics: EimsOverlayDiagnostics = field(repr=False)


@dataclass(frozen=True)
class EchoPhase2ClinicalApproval:
    """Evidence of *external* signed clinical approval; not produced by preflight.

    signed_record must point to an actual sign-off kept inside the MCP
    workspace. The caller must verify its contents and signature; checking
    that a file exists does not authenticate a clinical signature.
    """

    signed_record: str
    approved_by: str
    single_eims_only_policy_approved: bool
    method_hierarchy_approved: bool
    model_specific_exceptions_approved: bool


def _same_keys_in_order(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    if len(a) != len(b):
        return False
    ka, kb = a[_KEYS].copy(), b[_KEYS].copy()
    ka["index_date"] = pd.to_datetime(ka.index_date).dt.date
    kb["index_date"] = pd.to_datetime(kb.index_date).dt.date
    return ka.reset_index(drop=True).equals(kb.reset_index(drop=True))


def _key_ordered(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize date types and order rows for warehouse readback comparisons."""
    out = frame.copy(deep=True)
    out["index_date"] = pd.to_datetime(out["index_date"]).dt.date
    if out[_KEYS].isna().any().any() or out.duplicated(_KEYS).any():
        raise ValueError("Cohort keys must be nonnull and unique")
    return out.sort_values(_KEYS, kind="mergesort").reset_index(drop=True)


def _verify_version(baseline: pd.DataFrame, version: pd.DataFrame) -> None:
    """Fail closed if keys, columns, or any non-empty saved value changed."""
    if len(version) != len(baseline) or list(version.columns) != list(baseline.columns):
        raise ValueError("Version changed saved cohort size or schema")
    old, new = _key_ordered(baseline), _key_ordered(version)
    if not old[_KEYS].equals(new[_KEYS]):
        raise ValueError("Version changed saved cohort identity")
    other = [name for name in baseline if name not in _VOLUME_NAMES]
    try:
        pd.testing.assert_frame_equal(old[other], new[other], check_dtype=False)
    except AssertionError:
        raise ValueError("Version changed non-volume clinical data") from None
    for name in _VOLUME_NAMES:
        previous, updated = old[name], new[name]
        if (previous.notna() & updated.isna()).any():
            raise ValueError("Version removed an existing volume")
        try:
            pd.testing.assert_series_equal(
                previous.loc[previous.notna()], updated.loc[previous.notna()],
                check_dtype=False, check_names=False,
            )
        except AssertionError:
            raise ValueError("Version replaced an existing volume") from None


def _verify_original_unchanged(saved: pd.DataFrame, latest: pd.DataFrame) -> None:
    if list(saved.columns) != list(latest.columns):
        raise ValueError("Baseline schema changed after preparing the version")
    try:
        pd.testing.assert_frame_equal(
            _key_ordered(saved), _key_ordered(latest), check_dtype=False,
        )
    except AssertionError:
        raise ValueError("Cohort contents changed since the preview") from None


def prepare_versioned_echo_cohort(
    baseline: pd.DataFrame,
    candidates: pd.DataFrame,
    *,
    expected_n: int = 1500,
    small_cell: int = 11,
) -> EchoPhase2VersionPreview:
    """Build an in-memory cohort version and disclosure-gated reports only."""
    original = baseline.copy(deep=True)
    if (expected_n < 1 or len(baseline) != expected_n
            or baseline.columns.duplicated().any()):
        raise ValueError("Unexpected saved Echo cohort cardinality or schema")
    readiness = phase2_nonimage_readiness(baseline, expected_n=expected_n)
    if not readiness.iloc[:4].status.eq("CHECK_OK").all():
        raise ValueError("Non-image cohort readiness checks failed")

    allowed, exam_counts = prepare_phase2_eims_overlay(baseline, candidates)
    diagnostics = diagnose_phase2_eims_overlay(
        baseline, candidates, small_cell=small_cell,
    )
    report, expanded = compare_echo_completeness(load_cohort("echo"), baseline, allowed)
    if not _same_keys_in_order(baseline, expanded):
        raise ValueError("Overlay reordered or changed the cohort identity")
    # The shared comparison appends *_preview columns. They are diagnostics,
    # NOT part of the persisted analytic table.
    version = expanded.loc[:, list(baseline.columns)].copy()
    version["index_date"] = baseline["index_date"].to_numpy(copy=True)
    _verify_version(baseline, version)
    try:
        pd.testing.assert_frame_equal(original, baseline)
    except AssertionError:
        raise ValueError("Preparation mutated the original cohort") from None
    if len(report) != 27 or int(report.required.sum()) != 19:
        raise ValueError("Echo deck completeness contract changed")

    safe = suppress_completeness_comparison(
        report, cohort_size=expected_n, small_cell=small_cell,
    )
    safe_exams = suppress_phase2_exam_policy(exam_counts, small_cell=small_cell)
    return EchoPhase2VersionPreview(
        baseline=original, version=version,
        private_completeness=report, allowed_overlay=allowed.copy(deep=True),
        safe_completeness=safe,
        safe_exam_policy=safe_exams,
        readiness=readiness,
        eims_diagnostics=diagnostics,
    )


def preview_versioned_echo_cohort(eng, study: dict, *, expected_n: int = 1500):
    """MCP read-only end-to-end preparation, never a cohort write or score."""
    if study.get("study_id") != _STUDY_ID:
        raise ValueError("Unexpected study_id")
    baseline = eng.read_table("echo_analytic")
    candidates, _ = run_eims_first_extraction_preview(eng, study)
    return prepare_versioned_echo_cohort(
        baseline, candidates, expected_n=expected_n,
        small_cell=int(study.get("small_cell", 11)),
    )


def _check_approval(approval: EchoPhase2ClinicalApproval | None) -> None:
    if approval is None:
        raise PermissionError("A signed clinical decision is required before writing a cohort")
    if not (approval.approved_by.strip() and approval.signed_record.strip()
            and approval.single_eims_only_policy_approved
            and approval.method_hierarchy_approved
            and approval.model_specific_exceptions_approved):
        raise PermissionError("Signed EIMS policy, method order, and model exceptions required")
    if not Path(approval.signed_record).is_file():
        raise PermissionError("Signed clinical approval record is not present in MCP")


def save_versioned_echo_cohort(
    eng,
    study: dict,
    preview: EchoPhase2VersionPreview,
    *,
    approval: EchoPhase2ClinicalApproval | None = None,
    target: str = DEFAULT_VERSION,
) -> str:
    """Create a NEW named table only, after independently recorded sign-off.

    The engine's ordinary write_table() overwrites! We require its atomic
    create-only method instead. Never call this from a preflight runner.
    """
    if study.get("study_id") != _STUDY_ID:
        raise ValueError("Unexpected study_id")
    if not _TARGET_NAME.fullmatch(target):
        raise ValueError("Target must be a versioned Echo Phase 2 EIMS table")
    _check_approval(approval)
    latest = eng.read_table("echo_analytic")
    _verify_original_unchanged(preview.baseline, latest)
    _verify_version(latest, preview.version)
    # Check the proposed values still match the previously vetted overlay.
    # This catches accidental edits to the private preview before persistence.
    _, expected = compare_echo_completeness(
        load_cohort("echo"), latest, preview.allowed_overlay,
    )
    expected = expected.loc[:, list(latest.columns)].copy()
    expected["index_date"] = latest["index_date"].to_numpy(copy=True)
    _verify_original_unchanged(expected, preview.version)
    full = eng.work_name(target)
    if eng.table_exists(full):
        raise FileExistsError("Versioned Echo cohort target already exists")
    # write_table_new must fail if someone else creates it concurrently.
    saved = eng.write_table_new(preview.version.copy(deep=True), target)
    _verify_version(latest, eng.read_table(target))
    return saved
