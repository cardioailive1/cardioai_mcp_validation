"""Create-only, explicitly UNAPPROVED Echo Phase 2 staging cohort.

This is a development artifact for comparing the saved cohort against the
provisional EIMS-Epic cross-source overlay. It does NOT authorize clinical
identity, release of PHI, validation scoring, a locked reference, or a change
to the signed-approval-gated clinical cohort versioning workflow.

The original echo_analytic table is never overwritten. Never call write_table
or save_view here: those can overwrite existing BigQuery tables.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd

from cardioai_mcp.config import load_cohort
from .cohort_extraction_preview import (
    _KEYS, _VOLUME_NAMES, compare_echo_completeness,
)
from .eims_provisional_crosswalk import (
    ProvisionalEchoCrosswalk, run_provisional_echo_crosswalk,
)
from .phase2_stage2_preflight import phase2_nonimage_readiness
from .phase2_versioned_cohort import (
    _same_keys_in_order, _verify_version, _verify_original_unchanged,
)

_STUDY = "CA-AGENTS-VAL-PHASE2"
_STAGING_NAME = re.compile(
    r"echo_analytic_phase2_eims_epic_provisional_v[1-9][0-9]*\Z"
)
DEFAULT_STAGING_NAME = "echo_analytic_phase2_eims_epic_provisional_v1"
_UNAPPROVED = "PROVISIONAL_NOT_CLINICALLY_ADJUDICATED"


@dataclass(repr=False)
class ProvisionalEchoCohortPreview:
    """Contains private patient-level Mayo data. Do NOT print or export."""

    baseline: pd.DataFrame = field(repr=False)
    version: pd.DataFrame = field(repr=False)
    overlay: pd.DataFrame = field(repr=False)
    private_completeness: pd.DataFrame = field(repr=False)
    private_volume_impact: pd.DataFrame = field(repr=False)
    safe_candidate_summary: pd.DataFrame = field(repr=False)
    safe_completeness: pd.DataFrame = field(repr=False)
    readiness: pd.DataFrame = field(repr=False)
    source_review: pd.DataFrame = field(repr=False)
    status: str = _UNAPPROVED


def _require_identical_patient_days(
    saved: pd.DataFrame, overlay: pd.DataFrame,
) -> None:
    """Compare exact patient/date keys independent of row order/pandas dtype.

    Unlike DataFrame.equals(), a one-to-one merge tolerates equivalent
    nullable/integer numeric key dtypes from BigQuery and pandas. Do not
    stringify patient identifiers or perform fuzzy date/id matching.
    """
    saved_keys = saved[_KEYS].copy()
    overlay_keys = overlay[_KEYS].copy()
    for keys in (saved_keys, overlay_keys):
        keys["index_date"] = pd.to_datetime(
            keys["index_date"], errors="raise"
        ).dt.date
        if keys.isna().any().any() or keys.duplicated(_KEYS).any():
            raise ValueError("Staging overlay has missing/duplicate patient-day keys")
    if len(saved_keys) != len(overlay_keys):
        raise ValueError("Staging overlay changed saved patient-day cardinality")
    try:
        matches = saved_keys.merge(
            overlay_keys, on=_KEYS, how="outer", indicator=True,
            validate="one_to_one",
        )
    except (ValueError, TypeError) as exc:
        raise ValueError(
            "Staging overlay patient-day identities cannot be compared safely"
        ) from exc
    if len(matches) != len(saved_keys) or not matches["_merge"].eq("both").all():
        raise ValueError("Staging overlay changed saved patient-day identities")


def _make_preview(
    baseline: pd.DataFrame, crosswalk: ProvisionalEchoCrosswalk, *,
    expected_n: int, small_cell: int,
) -> ProvisionalEchoCohortPreview:
    """Use the existing provisional overlay; only fill missing LV volumes."""
    if len(baseline) != expected_n or expected_n < 1 or small_cell < 1:
        raise ValueError("Unexpected saved cohort cardinality")
    if baseline.columns.duplicated().any():
        raise ValueError("Saved cohort has duplicate columns")
    readiness = phase2_nonimage_readiness(baseline, expected_n=expected_n)
    if not readiness.iloc[:4].status.eq("CHECK_OK").all():
        raise ValueError("Saved non-image cohort readiness checks failed")
    overlay = crosswalk.private_overlay.copy(deep=True)
    if not set(_KEYS + list(_VOLUME_NAMES)).issubset(overlay):
        raise ValueError("Missing provisional LV overlay columns")
    # One-to-one saved keys, not a patient-day date-only or outer join.
    base_keys = baseline[_KEYS].copy()
    overlay_keys = overlay[_KEYS].copy()
    for keys in (base_keys, overlay_keys):
        keys["index_date"] = pd.to_datetime(keys["index_date"]).dt.date
        if keys[_KEYS].isna().any().any() or keys.duplicated(_KEYS).any():
            raise ValueError("Missing or duplicate patient-day keys")
    if len(overlay) != len(baseline):
        raise ValueError("Overlay cardinality differs from saved cohort")
    joined = base_keys.merge(
        overlay_keys, on=_KEYS, how="outer", indicator=True,
        validate="one_to_one",
    )
    if not joined["_merge"].eq("both").all():
        raise ValueError("Overlay keys differ from the saved cohort")

    private, expanded = compare_echo_completeness(
        load_cohort("echo"), baseline, overlay,
    )
    if not _same_keys_in_order(baseline, expanded):
        raise ValueError("Preview changed patient-day identity or order")
    if len(private) != 27 or int(private.required.sum()) != 19:
        raise ValueError("Echo deck completeness contract changed")
    version = expanded.loc[:, list(baseline.columns)].copy()
    version["index_date"] = baseline["index_date"].to_numpy(copy=True)
    _verify_version(baseline, version)
    crosswalk_report = crosswalk.private_completeness
    if not {"element", "after"}.issubset(crosswalk_report):
        raise ValueError("Crosswalk report missing elements or after metric")
    compared = private[["element", "after"]].merge(
        crosswalk_report[["element", "after"]],
        how="outer", on="element", suffixes=("_cohort", "_crosswalk"),
        indicator=True, validate="one_to_one",
    )
    if (
        len(compared) != 27
        or not compared["_merge"].eq("both").all()
        or not compared.after_cohort.equals(compared.after_crosswalk)
    ):
        raise ValueError("Cohort preview diverges from crosswalk what-if")
    return ProvisionalEchoCohortPreview(
        baseline=baseline.copy(deep=True),
        version=version,
        overlay=overlay,
        private_completeness=private,
        private_volume_impact=crosswalk.private_volume_impact.copy(deep=True),
        safe_candidate_summary=crosswalk.safe_candidate_summary.copy(deep=True),
        safe_completeness=crosswalk.safe_completeness.copy(deep=True),
        readiness=readiness,
        source_review=crosswalk.private_review.copy(deep=True),
    )


def preview_provisional_echo_cohort(
    eng, study: dict, *, expected_n: int = 1500,
    require_shared_accession: bool = False,
    allow_missing_eims_accession_fallback: bool = False,
) -> ProvisionalEchoCohortPreview:
    """Read-only provisional cohort constructor, never creates BigQuery tables."""
    if study.get("study_id") != _STUDY:
        raise ValueError("Unexpected study ID")
    saved = eng.read_table("echo_analytic")
    crosswalk = run_provisional_echo_crosswalk(
        eng, study, require_shared_accession=require_shared_accession,
        allow_missing_eims_accession_fallback=allow_missing_eims_accession_fallback,
    )
    return _make_preview(
        saved, crosswalk, expected_n=expected_n,
        small_cell=int(study.get("small_cell", 11)),
    )


def save_provisional_echo_cohort(
    eng, study: dict, preview: ProvisionalEchoCohortPreview, *,
    target: str = DEFAULT_STAGING_NAME,
    acknowledge_unapproved: bool = False,
) -> str:
    """Create an isolated nonvalidated staging cohort ONLY with explicit opt-in.

    This is NOT the signed clinical save workflow. It may not be used as the
    validated or locked reference cohort, and must not be described as an
    approved medical-data crosswalk. No signed signoff is forged.
    """
    if study.get("study_id") != _STUDY:
        raise ValueError("Unexpected study ID")
    if not _STAGING_NAME.fullmatch(target):
        raise ValueError("Target must have the explicit provisional version name")
    if not acknowledge_unapproved:
        raise PermissionError(
            "An unapproved *staging* cohort requires acknowledge_unapproved=True"
        )
    if preview.status != _UNAPPROVED:
        raise ValueError("Only unapproved provisional preview can be staged")
    latest = eng.read_table("echo_analytic")
    _verify_original_unchanged(preview.baseline, latest)
    _verify_version(latest, preview.version)
    _require_identical_patient_days(latest, preview.overlay)
    _, expanded = compare_echo_completeness(
        load_cohort("echo"), latest, preview.overlay,
    )
    expected = expanded.loc[:, list(latest.columns)].copy()
    expected["index_date"] = latest["index_date"].to_numpy(copy=True)
    _verify_original_unchanged(expected, preview.version)
    full = eng.work_name(target)
    if eng.table_exists(full):
        raise FileExistsError("Provisional version already exists; never overwrite")
    # Atomic BigQuery WRITE_EMPTY; explicitly NOT WRITE_TRUNCATE.
    name = eng.write_table_new(preview.version.copy(deep=True), target)
    _verify_version(latest, eng.read_table(target))
    # Reverify the source, too, in case of concurrent changes during write.
    _verify_original_unchanged(latest, eng.read_table("echo_analytic"))
    return name
