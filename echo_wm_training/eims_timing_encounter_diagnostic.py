"""Read-only EIMS timing/encounter investigation; no examination matching.

One source-system test FPK is one recorded TTE, not necessarily one physical
acquisition. Shared dates, encounters, and nearby recorded timestamps cannot
establish exam identity. Patient-level and small-cell data remain in Mayo MCP.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
import pandas as pd

from .cohort_extraction_preview import _KEYS, _VOLUME_NAMES
from .eims_first_extractor import run_eims_first_extraction_preview
from .eims_volume_eligibility import _EIMS, _clean_source
from .exam_resolution import tte_record_rows_sql
from .mcp_echo import _cfg, _t
from .phase2_stage2_preflight import prepare_phase2_eims_overlay, _REVIEW_EXAM

_STUDY = "CA-AGENTS-VAL-PHASE2"
_ENCOUNTER = "ENCOUNTER_NUMBER"  # May not be present in Mayo's echo test view.
_VALID_COLUMN = re.compile("^[A-Z][A-Z0-9_]*$")
_BINS = ("same_timestamp", "within_60_seconds", "within_5_minutes",
         "within_30_minutes", "within_2_hours", "over_2_hours",
         "timestamp_missing", "competing_records", "not_applicable")
_ENCOUNTER_BINS = ("same_encounter_value", "different_encounter_values",
                   "encounter_value_missing", "field_unavailable",
                   "competing_records", "not_applicable")
_REPEAT_BINS = ("multiple_records_same_source", "source_unknown", "no_source_repeat")
_COLS = _KEYS + ["echo_test_fpk", "exam_datetime", "accession_number",
                 "order_proc_id", "test_description", "test_row_source_id",
                 "encounter_number"]


@dataclass(repr=False)
class EimsTimingEncounterDiagnostics:
    encounter_field_status: str
    private_days: pd.DataFrame = field(repr=False)
    private_pairs: pd.DataFrame = field(repr=False)
    private_same_source_sequences: pd.DataFrame = field(repr=False)
    private_timing: pd.DataFrame = field(repr=False)
    private_encounters: pd.DataFrame = field(repr=False)
    private_repeats: pd.DataFrame = field(repr=False)
    private_volume_by_time: pd.DataFrame = field(repr=False)
    safe_timing: pd.DataFrame = field(repr=False)
    safe_encounters: pd.DataFrame = field(repr=False)
    safe_repeats: pd.DataFrame = field(repr=False)


def discover_echo_encounter_field(eng, study: dict) -> tuple[str | None, str]:
    """Inspect the actual FACT_ECHO_TEST view schema, not guessed column names."""
    try:
        cfg = _cfg(study["modality"])
        table = eng.render(_t(cfg, "echo_test_table")).replace(chr(96), "")
        names = {field.name.upper() for field in eng.client.get_table(table).schema}
    except Exception:  # Schema metadata may not be accessible in MCP.
        return None, "METADATA_UNAVAILABLE"
    if _ENCOUNTER in names:
        return _ENCOUNTER, "PRESENT_SEMANTICS_UNVERIFIED"
    return None, "ENCOUNTER_NOT_IN_ECHO_TEST"


def eims_timing_encounter_rows_sql(
    modality_cfg: dict, *, start: str, end: str,
    encounter_column: str | None = None,
) -> str:
    """Reuse the conventional-TTE filter; add optional verified encounter."""
    cfg = _cfg(modality_cfg)
    if encounter_column is not None and not _VALID_COLUMN.fullmatch(encounter_column):
        raise ValueError("Untrusted encounter column identifier")
    encounter = (
        "CAST(NULL AS STRING)" if encounter_column is None
        else f"CAST(t.{encounter_column} AS STRING)"
    )
    key = cfg["echo_test_columns"]["test_key"]
    return f"""
WITH tte AS ({tte_record_rows_sql(modality_cfg, start=start, end=end)})
SELECT DISTINCT tte.person_id, tte.index_date, tte.echo_test_fpk,
       tte.exam_datetime, tte.accession_number, tte.order_proc_id,
       tte.test_description, CAST(t.ROW_SOURCE_ID AS STRING) AS test_row_source_id,
       {encounter} AS encounter_number
FROM tte
JOIN {_t(cfg, 'echo_test_table')} t
  ON CAST(t.{key} AS STRING) = tte.echo_test_fpk
"""


def _clean(value) -> str | None:
    return None if pd.isna(value) else str(value).strip() or None


def _seconds(a, b) -> float | None:
    return None if pd.isna(a) or pd.isna(b) else abs((a - b).total_seconds())


def _time_bucket(n: float | None) -> str:
    if n is None:
        return "timestamp_missing"
    for limit, label in ((0, "same_timestamp"), (60, "within_60_seconds"),
                         (300, "within_5_minutes"), (1800, "within_30_minutes"),
                         (7200, "within_2_hours")):
        if n <= limit:
            return label
    return "over_2_hours"


def _encounter_relation(a, b, available: bool) -> str:
    if not available:
        return "field_unavailable"
    first, other = _clean(a), _clean(b)
    if first is None or other is None:
        return "encounter_value_missing"
    return "same_encounter_value" if first == other else "different_encounter_values"


def _prepare_tests(baseline: pd.DataFrame, rows: pd.DataFrame) -> dict:
    if not set(_COLS).issubset(rows):
        raise ValueError("Missing TTE timing/encounter columns")
    keys = baseline[_KEYS].copy()
    keys.index_date = pd.to_datetime(keys.index_date).dt.date
    if keys.isna().any().any() or keys.duplicated(_KEYS).any():
        raise ValueError("Invalid saved patient/index-day keys")
    records = rows[_COLS].copy()
    records.index_date = pd.to_datetime(records.index_date).dt.date
    for name in ("echo_test_fpk", "accession_number", "order_proc_id",
                 "test_description", "encounter_number"):
        records[name] = records[name].map(_clean)
    records.test_row_source_id = records.test_row_source_id.map(_clean_source)
    records.exam_datetime = pd.to_datetime(records.exam_datetime, errors="coerce")
    if records[_KEYS + ["echo_test_fpk"]].isna().any().any():
        raise ValueError("Missing test FPK or patient-day")
    records = records.drop_duplicates()
    if records.duplicated(_KEYS + ["echo_test_fpk"]).any():
        raise ValueError("Contradictory source metadata for test FPK")
    records = records.merge(keys, on=_KEYS, how="inner", validate="many_to_one")
    return {key: group for key, group in records.groupby(_KEYS, dropna=False)}


def _safe_partitions(tables: tuple[pd.DataFrame, ...], n: int, threshold: int):
    if n < 1 or threshold < 1:
        raise ValueError("Invalid privacy threshold")
    counts = [int(k) for frame in tables for k in frame.patient_days]
    suppress = any(0 < k < threshold or 0 < n - k < threshold for k in counts)
    result = []
    for frame in tables:
        out = frame.copy()
        out["patient_days"] = "suppressed" if suppress else out.patient_days.astype(str)
        out["status"] = "SUPPRESSED" if suppress else "DISCLOSURE_REVIEW_REQUIRED"
        result.append(out)
    return tuple(result)


def diagnose_eims_timing_encounters(
    baseline: pd.DataFrame, candidates: pd.DataFrame, rows: pd.DataFrame, *,
    encounter_field_status: str = "METADATA_UNAVAILABLE", small_cell: int = 11,
) -> EimsTimingEncounterDiagnostics:
    """Retain separate test records, including repeated source-system TTEs."""
    if small_cell < 1 or not len(baseline):
        raise ValueError("Invalid cohort size or threshold")
    prepare_phase2_eims_overlay(baseline, candidates)
    needed = set(_KEYS + ["exam_status", "eims_echo_test_fpk"] + list(_VOLUME_NAMES))
    if not needed.issubset(candidates):
        raise ValueError("Missing staged EIMS candidate fields")
    b = baseline[_KEYS + list(_VOLUME_NAMES)].copy()
    c = candidates[list(needed)].copy()
    for frame in (b, c):
        frame.index_date = pd.to_datetime(frame.index_date).dt.date
    frame = b.merge(c, on=_KEYS, suffixes=("_saved", "_candidate"),
                    indicator=True, validate="one_to_one", how="left")
    if len(frame) != len(b) or not frame["_merge"].eq("both").all():
        raise ValueError("Staged identity does not match the cohort")
    by_day = _prepare_tests(baseline, rows)
    field_available = encounter_field_status == "PRESENT_SEMANTICS_UNVERIFIED"
    if not field_available and rows.encounter_number.notna().any():
        raise ValueError("Encounter values lack source metadata verification")
    private_days, pairs, sequences = [], [], []
    for r in frame.to_dict("records"):
        key = (r["person_id"], r["index_date"])
        tests = by_day.get(key, pd.DataFrame(columns=_COLS))
        eims = tests.loc[tests.test_row_source_id.eq(_EIMS)]
        other = tests.loc[~tests.test_row_source_id.eq(_EIMS)]
        status = r["exam_status"]
        valid = {
            "no_conventional_tte": len(tests) == 0,
            "no_eims_tte": len(tests) > 0 and len(eims) == 0,
            "multiple_eims_tests_review": len(eims) > 1,
            "single_eims_only_candidate": len(eims) == len(tests) == 1,
            "single_eims_other_source_review": len(eims) == 1 and len(other) > 0,
        }
        if not valid.get(status, False):
            raise ValueError("Staged EIMS topology disagrees with source tests")
        if len(eims) == 1 and _clean(r["eims_echo_test_fpk"]) != eims.iloc[0].echo_test_fpk:
            raise ValueError("Staged EIMS FPK mismatch")
        if not len(eims) and _clean(r["eims_echo_test_fpk"]) is not None:
            raise ValueError("Staged EIMS FPK lacks corresponding source record")
        # Group by exact source ID; do not combine distinct non-EIMS systems.
        repeated = []
        for source_id, sub in tests[tests.test_row_source_id.notna()].groupby("test_row_source_id"):
            if len(sub) < 2:
                continue
            repeated.append(str(source_id))
            ordered = sub.sort_values(["exam_datetime", "echo_test_fpk"])
            for i in range(1, len(ordered)):
                prev, curr = ordered.iloc[i - 1], ordered.iloc[i]
                gap = _seconds(prev.exam_datetime, curr.exam_datetime)
                sequences.append({
                    **dict(zip(_KEYS, key)), "source_id": source_id,
                    "first_fpk": prev.echo_test_fpk, "second_fpk": curr.echo_test_fpk,
                    "first_datetime": prev.exam_datetime,
                    "second_datetime": curr.exam_datetime,
                    "gap_seconds": gap, "time_bin": _time_bucket(gap),
                    "encounter_relation": _encounter_relation(
                        prev.encounter_number, curr.encounter_number,
                        field_available,
                    ),
                })
        repeat_status = (
            "source_unknown" if tests.test_row_source_id.isna().any()
            else "multiple_records_same_source" if repeated
            else "no_source_repeat"
        )
        if len(eims) and len(other):
            scope = "unique" if len(eims) == len(other) == 1 else "competing"
        else:
            scope = "none"
        if scope == "unique":
            one, two = eims.iloc[0], other.iloc[0]
            gap = _seconds(one.exam_datetime, two.exam_datetime)
            time_class = _time_bucket(gap)
            encounter_class = _encounter_relation(
                one.encounter_number, two.encounter_number, field_available,
            )
        else:
            gap = None
            time_class = "competing_records" if scope == "competing" else "not_applicable"
            encounter_class = time_class
        for _, one in eims.iterrows():
            for _, two in other.iterrows():
                gap_pair = _seconds(one.exam_datetime, two.exam_datetime)
                pairs.append({
                    **dict(zip(_KEYS, key)),
                    "eims_fpk": one.echo_test_fpk, "other_fpk": two.echo_test_fpk,
                    "other_source_id": two.test_row_source_id,
                    "eims_datetime": one.exam_datetime, "other_datetime": two.exam_datetime,
                    "gap_seconds": gap_pair, "time_bin": _time_bucket(gap_pair),
                    "eims_encounter": one.encounter_number,
                    "other_encounter": two.encounter_number,
                    "encounter_relation": _encounter_relation(
                        one.encounter_number, two.encounter_number, field_available,
                    ),
                    "eims_accession": one.accession_number,
                    "other_accession": two.accession_number,
                    "eims_order": one.order_proc_id, "other_order": two.order_proc_id,
                    "eims_test_description": one.test_description,
                    "other_test_description": two.test_description,
                    "same_description": bool(
                        one.test_description and two.test_description
                        and one.test_description.casefold() == two.test_description.casefold()
                    ),
                    "competing_records": scope != "unique",
                })
        summary = {
            **dict(zip(_KEYS, key)), "exam_status": status,
            "total_test_records": len(tests), "eims_test_records": len(eims),
            "other_test_records": len(other),
            "repeat_eims": _EIMS in repeated,
            "repeat_other_source": any(s != _EIMS for s in repeated),
            "repeat_status": repeat_status, "pair_scope": scope,
            "time_bin": time_class, "time_gap_seconds": gap,
            "encounter_relation": encounter_class,
        }
        for metric in _VOLUME_NAMES:
            summary[metric + "_withheld_missing"] = bool(
                status == _REVIEW_EXAM and pd.notna(r[metric + "_candidate"])
                and pd.isna(r[metric + "_saved"])
            )
        private_days.append(summary)
    day_frame = pd.DataFrame(private_days)
    if len(day_frame) != len(baseline) or day_frame.duplicated(_KEYS).any():
        raise ValueError("Cohort cardinality changed")
    def tally(field, names):
        values = day_frame[field].value_counts()
        result = pd.DataFrame([
            {field: name, "patient_days": int(values.get(name, 0))}
            for name in names
        ])
        if int(result.patient_days.sum()) != len(day_frame):
            raise ValueError("Diagnostic categories do not partition saved cohort")
        return result
    time = tally("time_bin", _BINS)
    encounter = tally("encounter_relation", _ENCOUNTER_BINS)
    repeats = tally("repeat_status", _REPEAT_BINS)
    safe_time, safe_encounter, safe_repeats = _safe_partitions(
        (time, encounter, repeats), len(day_frame), small_cell,
    )
    volume = []
    for metric in _VOLUME_NAMES:
        counted = day_frame.loc[
            day_frame[metric + "_withheld_missing"]
        ].time_bin.value_counts()
        for name in _BINS:
            volume.append({"metric": metric, "time_bin": name,
                           "patient_days": int(counted.get(name, 0))})
    return EimsTimingEncounterDiagnostics(
        encounter_field_status=encounter_field_status,
        private_days=day_frame, private_pairs=pd.DataFrame(pairs),
        private_same_source_sequences=pd.DataFrame(sequences),
        private_timing=time, private_encounters=encounter,
        private_repeats=repeats, private_volume_by_time=pd.DataFrame(volume),
        safe_timing=safe_time, safe_encounters=safe_encounter,
        safe_repeats=safe_repeats,
    )


def run_eims_timing_encounter_diagnostic(eng, study: dict, *,
                                         small_cell: int | None = None):
    """MCP-only read-only runner. Never calls write_table or save_view."""
    if study.get("study_id") != _STUDY:
        raise ValueError("Unexpected study ID")
    column, field_status = discover_echo_encounter_field(eng, study)
    baseline = eng.read_table("echo_analytic")
    candidates, _ = run_eims_first_extraction_preview(eng, study)
    rows = eng.query(eims_timing_encounter_rows_sql(
        study["modality"], start=str(study["index_start"]),
        end=str(study["index_end"]), encounter_column=column,
    ))
    return diagnose_eims_timing_encounters(
        baseline, candidates, rows, encounter_field_status=field_status,
        small_cell=int(study.get("small_cell", 11)) if small_cell is None else small_cell,
    )
