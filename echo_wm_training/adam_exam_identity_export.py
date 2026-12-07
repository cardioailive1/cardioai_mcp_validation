"""Create-only, restricted Mayo MCP evidence export for Adam's EIMS/Epic review.

No BigQuery writes, patient text/label export, clinical exam identity claims,
reference promotion, or model scoring. The destination must be an existing,
approved Mayo shared directory with authorized reviewer access.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil

import pandas as pd

from .cohort_extraction_preview import _KEYS
from .eims_first_extractor import run_eims_first_extraction_preview
from .eims_mayo_review_packet import prepare_mayo_echo_review_packet
from .eims_provisional_crosswalk import (
    _truncate_match, prepare_provisional_echo_crosswalk,
)
from .eims_timing_encounter_diagnostic import (
    diagnose_eims_timing_encounters, discover_echo_encounter_field,
    eims_timing_encounter_rows_sql,
)

_STUDY = "CA-AGENTS-VAL-PHASE2"
_FOLDER = "echo_phase2_exam_identity_review_v1"
_SCOPES = {"single_eims_other_source_review", "multiple_eims_tests_review"}
_QUEUE = [*_KEYS, "eims_echo_test_fpk", "other_echo_test_fpk",
          "other_source_id", "source_pair_scope", "screening_disposition",
          "eims_recorded_datetime", "other_recorded_datetime",
          "eims_test_description", "other_test_description"]
_TESTS = [*_KEYS, "echo_test_fpk", "exam_datetime", "accession_number",
          "order_proc_id", "test_description", "test_row_source_id",
          "encounter_number"]
_DAYS = [*_KEYS, "exam_status", "total_test_records",
         "eims_test_records", "other_test_records", "repeat_eims",
         "repeat_other_source", "repeat_status", "pair_scope",
         "time_bin", "time_gap_seconds", "encounter_relation"]
_PAIRS = [*_KEYS, "eims_fpk", "other_fpk", "other_source_id",
          "eims_datetime", "other_datetime", "gap_seconds", "time_bin",
          "eims_encounter", "other_encounter", "encounter_relation",
          "eims_accession", "other_accession", "eims_order", "other_order",
          "eims_test_description", "other_test_description",
          "same_description", "competing_records"]
_REPEATS = [*_KEYS, "source_id", "first_fpk", "second_fpk",
            "first_datetime", "second_datetime", "gap_seconds",
            "time_bin", "encounter_relation"]
_DECISIONS = ["clinical_disposition", "accepted_exam_fpk",
              "dicom_study_uid_verified", "clinical_reviewer",
              "review_date", "adjudication_rationale"]

_README = """# Mayo MCP — Echo Phase 2: Adam's Epic/EIMS timestamp review

RESTRICTED TO AUTHORIZED MAYO MCP REVIEWERS. NOT CLEARED FOR EXTERNAL
DISTRIBUTION OR MODEL SCORING. These are engineering screening candidates,
not verified physical exam matches or clinical reference records.

## Proposed rule, NOT YET APPROVED
- Same patient and saved index date.
- Exactly one conventional EIMS TTE (ROW_SOURCE_ID 12315) and one conventional
  Epic TTE (ROW_SOURCE_ID 47918), with no competing same-day TTE source.
- TTE descriptions pass a lexical screen and have compatible scope; a
  limited/focused study is not assumed to be the full study.
- Epic recorded ECHO_PERFORMED_DTM exactly equals EIMS recorded
  ECHO_PERFORMED_DTM floored to the minute (not rounded).
- Missing metadata, timestamp exceptions and multiple source records remain
  withheld. A rule pass is only PROVISIONAL_ADJUDICATION_CANDIDATE.

## Files and uses
01_review_queue.parquet: EIMS/other-source screening cases and statuses,
with source FPKs and performed timestamps; no clinical decision cells.
02_source_test_records.parquet: source TTE rows (FPK, source ID, performed
timestamp, accession, order, optional encounter, description).
03_cross_source_pairs.parquet: candidate AND competing EIMS/other-source
pairs, two-source identifier evidence and minute_rule_status.
04_same_source_sequences.parquet: sequences of multiple same-source TTE
records, where present.
05_day_topology.parquet: source record multiplicity and screening categories.
provenance_manifest.json: private file digests and metadata.
There are no echo reports, auto wall-motion labels or numeric LV volumes.

## Questions for Adam
1. What are the authoritative source meanings of EIMS/Epic performed times?
   Is minute truncation a documented transfer/ETL rule, with known timezone
   and DST behavior, or only an empirical correlation?
2. Are accession, ORDER_PROC_ID and ENCOUNTER_NUMBER source-local? What
   authoritative crosswalk/keys, if any, identify the SAME source exam?
3. What cases make the rule misleading: time collision, repeated acquisition,
   limited vs full TTE, same-day repeats, missing/changed source records?
4. Is there an approved ECHO_TEST_FPK to DICOM StudyInstanceUID linkage?
   What is the status/scope of the pending Echo DICOM delivery?

Return a verified/corrected/unknown determination with source evidence and
exceptions. Clinical review by Dr. Tamanna is a separate next gate.
Do NOT move or copy the wall-motion audit folder; it is not needed here.
"""


def _normalize_keys(frame):
    frame = frame.copy()
    if not set(_KEYS).issubset(frame):
        raise ValueError("Missing patient-day evidence keys")
    frame["index_date"] = pd.to_datetime(
        frame["index_date"], errors="raise"
    ).dt.date
    if frame[_KEYS].isna().any().any():
        raise ValueError("Missing patient-day identity")
    return frame


def _selected_rows(source, day_keys, columns):
    if source.empty:
        return pd.DataFrame(columns=columns)
    if not set(columns).issubset(source):
        raise ValueError("Missing required source evidence columns")
    source = _normalize_keys(source[columns])
    return source.merge(day_keys[_KEYS], on=_KEYS, how="inner",
                        validate="many_to_one")[columns]


def prepare_adam_exam_identity_frames(packet, diagnostic, source_records):
    """Return whitelisted case-level frames; never logs or prints identifiers."""
    if packet.release_status != "NOT_CLEARED_FOR_EXTERNAL_DISTRIBUTION":
        raise ValueError("Unexpected release status")
    queue = _normalize_keys(packet.private_adjudication_queue)
    days = _normalize_keys(diagnostic.private_days)
    if (queue.empty or not set(_QUEUE + _DECISIONS).issubset(queue)
            or queue.duplicated(_KEYS).any()
            or queue.screening_disposition.isna().any()
            or not queue[_DECISIONS].isna().all().all()):
        raise ValueError("Review queue invalid or clinical decisions already assigned")
    if not set(_DAYS).issubset(days) or days.duplicated(_KEYS).any():
        raise ValueError("Source topology unavailable or ambiguous")
    relevant = days.loc[days.exam_status.isin(_SCOPES), _DAYS]
    if relevant.empty:
        raise ValueError("No cross-source or repeated EIMS cases")
    reconciled = queue[_KEYS].merge(
        relevant[_KEYS], on=_KEYS, how="left",
        validate="one_to_one", indicator=True,
    )
    if not reconciled["_merge"].eq("both").all():
        raise ValueError("Queue and source diagnostics disagree on patient-day keys")
    tests = _selected_rows(source_records, relevant, _TESTS)
    if tests.empty or tests.duplicated(_KEYS + ["echo_test_fpk"]).any():
        raise ValueError("Missing or repeated individual source records")
    actual = tests.groupby(_KEYS, dropna=False).size().rename("actual")
    verified = relevant.merge(actual.reset_index(), on=_KEYS,
                              validate="one_to_one", how="left")
    if not verified.actual.eq(verified.total_test_records).all():
        raise ValueError("Source test counts disagree with original diagnostics")
    pairs = _selected_rows(diagnostic.private_pairs, relevant, _PAIRS)
    pairs["minute_rule_status"] = [
        _truncate_match(a, b) for a, b in
        zip(pairs.eims_datetime, pairs.other_datetime)
    ]
    repeats = _selected_rows(
        diagnostic.private_same_source_sequences, relevant, _REPEATS,
    )
    return {
        "01_review_queue.parquet": queue[_QUEUE],
        "02_source_test_records.parquet": tests,
        "03_cross_source_pairs.parquet": pairs,
        "04_same_source_sequences.parquet": repeats,
        "05_day_topology.parquet": relevant,
    }


def write_adam_exam_identity_package(
    packet, diagnostic, source_records, *, shared_root: str | Path,
) -> str:
    """Create only under a PRE-APPROVED existing Mayo shared directory.

    Default private file/dir permissions are deliberately restrictive;
    authorized reviewer access must be set by Mayo-approved ACL controls.
    """
    root = Path(shared_root)
    if not root.is_absolute() or not root.is_dir():
        raise ValueError("Supply an existing absolute, approved MCP shared root")
    code_root = Path(__file__).resolve().parents[1]
    if root.resolve().is_relative_to(code_root):
        raise ValueError("Refusing to export restricted records into Git")
    frames = prepare_adam_exam_identity_frames(
        packet, diagnostic, source_records,
    )
    dest = root / _FOLDER
    dest.mkdir(mode=0o700, exist_ok=False)
    try:
        old_umask = os.umask(0o077)
        try:
            for name, frame in frames.items():
                frame.to_parquet(dest / name, index=False)
                (dest / name).chmod(0o600)
            (dest / "README.md").write_text(_README, encoding="utf-8")
            (dest / "README.md").chmod(0o600)
            info = {
                "kind": "EIMS_EPIC_EXAM_IDENTITY_TECHNICAL_REVIEW",
                "study_id": _STUDY,
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "release_status": "NOT_CLEARED_FOR_EXTERNAL_DISTRIBUTION",
                "timestamp_strategy": "PENDING_MAYO_CONFIRMATION",
                "clinical_matching": "UNVERIFIED",
                "encounter_field_status": diagnostic.encounter_field_status,
                "clinical_reference_approved": False,
                "model_scoring_authorized": False,
                "sha256": {
                    name: hashlib.sha256((dest / name).read_bytes()).hexdigest()
                    for name in [*frames, "README.md"]
                },
            }
            (dest / "provenance_manifest.json").write_text(
                json.dumps(info, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            (dest / "provenance_manifest.json").chmod(0o600)
        finally:
            os.umask(old_umask)
    except BaseException:
        shutil.rmtree(dest)  # Only the new folder created by this invocation
        raise
    return "MCP_RESTRICTED_ADAM_EXAM_REVIEW_PACKAGE_CREATED"


def run_adam_exam_identity_export(eng, study: dict, *,
                                  shared_root: str | Path) -> str:
    """Read the original saved cohort and source TTEs once; no BQ writes."""
    if study.get("study_id") != _STUDY:
        raise ValueError("Unexpected study ID")
    original = eng.read_table("echo_analytic")
    staged, _ = run_eims_first_extraction_preview(eng, study)
    encounter_col, field_status = discover_echo_encounter_field(eng, study)
    source = eng.query(eims_timing_encounter_rows_sql(
        study["modality"], start=str(study["index_start"]),
        end=str(study["index_end"]), encounter_column=encounter_col,
    ))
    diagnostic = diagnose_eims_timing_encounters(
        original, staged, source, encounter_field_status=field_status,
        small_cell=int(study.get("small_cell", 11)),
    )
    crosswalk = prepare_provisional_echo_crosswalk(
        original, staged, diagnostic, small_cell=int(study.get("small_cell", 11)),
    )
    packet = prepare_mayo_echo_review_packet(crosswalk)
    return write_adam_exam_identity_package(
        packet, diagnostic, source, shared_root=shared_root,
    )
