"""Create-only, versioned echo cohort snapshots inside the Mayo work dataset.

This is an exploratory CANDIDATE snapshot, not a clinical sign-off,
new patient sample, production CohortBuilder migration, approved reference
standard or re-lock. It starts from the SAME saved echo_analytic rows,
and only fills previously missing LVEDV/LVESV in conservative single-EIMS
source-test cases. All other columns and pre-existing values are preserved.

NEVER export patient-level DataFrames/tables outside Mayo. Only the
existing disclosure-gated preflight aggregates may be shared, subject
to cumulative disclosure review.
"""
from __future__ import annotations

import re
from typing import Any

import pandas as pd

from cardioai_mcp.config import load_cohort
from .cohort_extraction_preview import _KEYS, _VOLUME_NAMES
from .phase2_stage2_preflight import run_phase2_stage2_preflight

_TAG = re.compile(r"^[0-9]{8}(?:_[a-z0-9]{1,16})?$")
_BANNED = frozenset({"echo_analytic", "echo_analytic_locked"})
_VOLUME = tuple(_VOLUME_NAMES)


def names_for_revision(revision: str) -> tuple[str, str]:
    """Names are strictly work-dataset identifiers; never interpolate SQL."""
    if not isinstance(revision, str) or not _TAG.fullmatch(revision):
        raise ValueError("Use a YYYYMMDD revision (optional _shortsuffix)")
    baseline = f"echo_analytic_baseline_{revision}"
    candidate = f"echo_analytic_eims_candidate_{revision}"
    if baseline in _BANNED or candidate in _BANNED:
        raise ValueError("Cannot target an existing validation table")
    return baseline, candidate


def prepare_versioned_pair(
    baseline: pd.DataFrame,
    whatif: pd.DataFrame,
    *,
    expected_n: int = 1500,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return PRIVATE unchanged baseline plus a schema-identical candidate.

    Fail closed if the in-memory scenario changes patient/index selection,
    any nonvolume value, or overwrites a previously populated volume.
    """
    required = set(_KEYS + list(_VOLUME))
    if not required.issubset(baseline.columns) or not required.issubset(whatif.columns):
        raise ValueError("Missing baseline or candidate key/volume columns")
    if len(baseline) != expected_n or len(whatif) != expected_n:
        raise ValueError("Candidate must keep the original cohort size")
    original = baseline.copy()
    candidate = whatif.loc[:, list(original.columns)].copy()
    for frame in (original, candidate):
        frame["index_date"] = pd.to_datetime(frame["index_date"], errors="raise").dt.date
        if frame[_KEYS].isna().any().any() or frame.duplicated(_KEYS).any():
            raise ValueError("Cohort person/index-day keys are not unique")

    a = original.sort_values(_KEYS).reset_index(drop=True)
    b = candidate.sort_values(_KEYS).reset_index(drop=True)
    pd.testing.assert_frame_equal(
        a[_KEYS], b[_KEYS], check_dtype=False,
        check_exact=True, obj="Cohort index-day identity",
    )
    nonvolume = [c for c in original.columns if c not in _VOLUME]
    pd.testing.assert_frame_equal(
        a[nonvolume], b[nonvolume], check_dtype=False,
        check_exact=True, obj="Unchanged nonvolume cohort fields",
    )
    for name in _VOLUME:
        # Only previously missing fields may be filled.
        existing = a[name].notna()
        if not a.loc[existing, name].reset_index(drop=True).equals(
            b.loc[existing, name].reset_index(drop=True)
        ):
            raise ValueError(f"Existing {name} values must remain unchanged")
        if (existing & b[name].isna()).any():
            raise ValueError(f"Existing {name} must not become missing")
        new = pd.to_numeric(b[name], errors="coerce")
        if (b[name].notna() & new.isna()).any():
            raise ValueError(f"Candidate {name} must be numeric")
    return original, candidate


def _new_only_bigquery_table(engine: Any, frame: pd.DataFrame, name: str) -> str:
    """Atomic WRITE_EMPTY load; NEVER invoke engine.write_table (TRUNCATE)."""
    from google.api_core.exceptions import NotFound
    from google.cloud import bigquery

    if name in _BANNED or not re.fullmatch(r"[a-z][a-z0-9_]*", name):
        raise ValueError("Unsafe destination table")
    full = engine.render(engine.work_name(name))
    api_name = engine._api_name(full)
    try:
        engine.client.get_table(api_name)
    except NotFound:
        pass
    else:
        raise FileExistsError(f"Preserved snapshot already exists: {name}")

    cfg = bigquery.LoadJobConfig(
        write_disposition=bigquery.WriteDisposition.WRITE_EMPTY,
        create_disposition=bigquery.CreateDisposition.CREATE_IF_NEEDED,
    )
    engine.client.load_table_from_dataframe(
        frame, api_name, job_config=cfg, location=engine.location
    ).result()
    return full


def run_versioned_candidate_cohort(
    eng,
    study: dict,
    *,
    revision: str = "20261202",
    persist: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return safe (snapshot plan, completeness, exam policy, readiness).

    persist=False: computes PRIVATE frames in RAM and writes nothing.
    persist=True: writes TWO new work-dataset tables with WRITE_EMPTY;
      never changes echo_analytic, echo_analytic_locked, cohort config,
      thresholds, image links, predictions, or any existing snapshot.

    This build does not assert clinical method/identity approval.
    A before/after comparison is for engineering review only.
    """
    if study.get("study_id") != "CA-AGENTS-VAL-PHASE2":
        raise ValueError("Unexpected study; refusing snapshot")
    if getattr(eng, "dialect", None) != "bigquery":
        raise ValueError("Versioned clinical snapshots require Mayo BigQuery")
    baseline_name, candidate_name = names_for_revision(revision)
    # The preflight is an already staged READ-ONLY EIMS candidate audit.
    whatif, safe_completeness, safe_exam, readiness = (
        run_phase2_stage2_preflight(eng, study)
    )
    baseline = eng.read_table("echo_analytic")
    expected_n = int(load_cohort("echo").raw["target_n"])
    original, candidate = prepare_versioned_pair(
        baseline, whatif, expected_n=expected_n,
    )

    plans = pd.DataFrame([
        {"role": "baseline", "table": eng.work_name(baseline_name),
         "status": "CREATE_ONLY" if persist else "DRY_RUN"},
        {"role": "eims_candidate", "table": eng.work_name(candidate_name),
         "status": "CREATE_ONLY" if persist else "DRY_RUN"},
    ])
    if persist:
        # Both names must be absent BEFORE any load begins. The load's
        # WRITE_EMPTY disposition also rejects a nonempty concurrent target.
        from google.api_core.exceptions import NotFound
        for name in (baseline_name, candidate_name):
            full = eng._api_name(eng.render(eng.work_name(name)))
            try:
                eng.client.get_table(full)
            except NotFound:
                continue
            raise FileExistsError(f"Refusing to overwrite existing table: {name}")
        # Baseline is written first. If candidate load fails, the
        # immutable baseline remains and no table is rolled back or replaced.
        _new_only_bigquery_table(eng, original, baseline_name)
        _new_only_bigquery_table(eng, candidate, candidate_name)
        plans["status"] = "CREATED_NEW_VERSION"

    return plans, safe_completeness, safe_exam, readiness
