# Echo Phase 2 V3 — create-only provisional preservation (2026-12-24)

## Engineering findings (Mayo IPython 2026-12-24)

- All four V3 integrity checks for each of LVEDV and LVESV returned True.
- All four scenarios share exactly the same 1,500 baseline patient-days.
- LVESV completeness: original 0%, V1 60.20%, V2 31.67%,
  conditional-accession V3 60.20%.
- LVEDV comparison was suppressed and should stay suppressed.
- V3 was an in-memory/read-only preview, **not** a newly saved table.
- Preflight is still blocked for model scoring: no image-to-exam crosswalk,
  signed model-specific exception approval, or adjudicated wall-motion reference.

This makes V3 worth preserving as an **unapproved engineering variant**.
It does not mean Adam has confirmed the accession identifier/timestamp rule
or that the records qualify as clinical reference exams.

## New create-only artifacts (if tests and checks pass)

- \`echo_analytic_phase2_eims_epic_provisional_v3\`
- \`echo_phase2_accession_fallback_evidence_20261224_v1\`

The new evidence snapshot stores restricted patient-day identity, source FPK,
accession values (including missing EIMS accession), timestamps, source
descriptions, topology and review/exclusion dispositions, plus hardcoded
unverified/clinical hold markers. Only the second table keeps these
source identifiers; no PHI is printed or exported.

The strict V2 evidence serializer MUST NOT be reused for V3: it assumes
both accessions are present and equal.

## Tests in Mayo terminal (after syncing GitHub branch)

    python -m pytest -q \
      tests/test_eims_provisional_crosswalk.py \
      tests/test_echo_phase2_provisional_crosswalk_cohort.py \
      tests/test_echo_phase2_v3_fallback_evidence_snapshot.py \
      tests/test_echo_phase2_accession_evidence_snapshot.py

**Stop on any failure.** The new tests are synthetic, and have not been
executed against the Mayo environment by the author of these changes.

## Mayo IPython: initialize and prepare (read-only)

    from cardioai_mcp.config import load_study
    from cardioai_mcp.engine import make_engine
    from echo_wm_training.phase2_provisional_crosswalk_cohort import (
        preview_provisional_echo_cohort, save_provisional_echo_cohort,
    )
    from echo_wm_training.phase2_v3_fallback_evidence_snapshot import (
        prepare_v3_fallback_evidence_snapshot,
        verify_v3_against_saved_cohorts,
        save_v3_fallback_evidence_snapshot,
        verify_existing_v3_fallback_evidence_snapshot,
    )

    study = load_study()
    eng = make_engine("bigquery", study)
    assert study["study_id"] == "CA-AGENTS-VAL-PHASE2"

    cohort_target = "echo_analytic_phase2_eims_epic_provisional_v3"
    evidence_target = "echo_phase2_accession_fallback_evidence_20261224_v1"

    v3 = preview_provisional_echo_cohort(
        eng, study, expected_n=1500,
        require_shared_accession=True,
        allow_missing_eims_accession_fallback=True,
    )
    print("V3 STATUS:", v3.status)
    print("COMPARISON:", verify_v3_against_saved_cohorts(eng, v3))
    ev3 = prepare_v3_fallback_evidence_snapshot(v3, expected_n=1500)
    print("V3 EVIDENCE STATUS:", ev3.status)

    cohort_exists = eng.table_exists(eng.work_name(cohort_target))
    evidence_exists = eng.table_exists(eng.work_name(evidence_target))
    print("V3 COHORT ALREADY EXISTS:", cohort_exists)
    print("V3 EVIDENCE ALREADY EXISTS:", evidence_exists)

**Stop if either target already exists; never overwrite or rerun a successful
write.** If both exist, only run the recovery verifier below and compare the
existing saved V3 with the in-memory preview. If exactly one exists,
review the other and the existing table before deciding what to do.

## Create-only saves — explicitly separate, no transaction across both

Only execute when preview integrity, evidence preparation and all tests pass,
and **both new table names are absent**.

    if cohort_exists or evidence_exists:
        raise FileExistsError("Do not overwrite or retry V3 artifacts")

    cohort_name = save_provisional_echo_cohort(
        eng, study, v3,
        target=cohort_target,
        acknowledge_unapproved=True,
    )
    print("V3 COHORT CREATED:", cohort_name)

    evidence_name = save_v3_fallback_evidence_snapshot(
        eng, study, ev3,
        target=evidence_target,
        acknowledge_unverified=True,
    )
    print("V3 EVIDENCE CREATED:", evidence_name)

The standard provisional save is create-only. The V3-specific evidence
save independently validates the accepted source pairs, requires a
nonempty fallback category, protects clinical provenance, creates once
(WRITE_EMPTY), and verifies readback including Arrow null booleans.

The writes are **not atomic as a group**. If a post-write verification fails,
a table may already exist and must be investigated in place. Never delete
or overwrite it to "fix" a comparison failure.

## Read-only verification of saved tables

    from echo_wm_training.phase2_versioned_cohort import (
        _verify_version, _verify_original_unchanged,
    )

    original = eng.read_table("echo_analytic")
    saved_v3 = eng.read_table(cohort_target)
    _verify_original_unchanged(v3.baseline, original)
    _verify_version(original, saved_v3)
    print("V3 ORIGINAL/SCHEMA/VALUES: CHECK_OK")

    print(verify_existing_v3_fallback_evidence_snapshot(
        eng, ev3, target=evidence_target,
    ))
    print("V3 EVIDENCE STATUS:", ev3.status)
    print("MODEL SCORING: PROHIBITED")

If a comparison still fails, inspect differences **inside Mayo only**,
without patient identifiers, accession values or individual clinical
measurements in screenshots, email or assistant chat.

## Governance / next decision

- V3 is a preserved sensitivity candidate, not the selected clinical cohort.
- Await Adam's accession/timestamp and report-identity semantics and Mayo
  image delivery, verified EIMS FPK-to-DICOM linkage, independent clinical
  reference review and Sampson's specific policy approval.
- Record-level LVEF agreement within one EF point where both present,
  blinded adjudication and 50-pair review remain prerequisites.
- Do not substitute accession absence for clinical exam identity,
  declare target completeness achieved, or run model scoring.
