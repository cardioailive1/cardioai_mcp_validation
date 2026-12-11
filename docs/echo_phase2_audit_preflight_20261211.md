# Echo Phase 2 — blinded audit PREPARATION, not execution

**2026-12-11 | Mayo MCP only | No clinical authorization implied**

The independent 5,000-person, versioned Echo source report pool
`echo_wm_report_pool_20261211_v1` was created and passed seven
patient/source/provenance integrity checks. Its five automatic categorical
label quota screens passed. It is **not** an accepted physical TTE/DICOM,
final-signed report, or unbiased model-validation cohort.

This module prepares only the audit *contract* and read-only preflight
evidence. It does NOT materialize any study-level clinical review manifest,
copy patient-level records, assign reviewers, generate spreadsheets, execute
the automatic auditor, adjudicate cases, or unlock model scoring.

## Current audit protocol

Source of truth: `annotation/tasks.yaml` → `label_audit.echo`,
`annotation/LABEL_AUDIT.md`, and `annotation/label_audit.py`.

- 300 random reports, 100 automatic-positive top-ups **per** WMA/LAD/RCA/LCx/
  global hypokinesis endpoint, 25 hedged/negative hard examples per endpoint.
- Also **25 reports for the numeric report_lvef field** where the LVEF
  keyword is present but parsing produced no value. Previous five-endpoint
  quota screens did not check this sixth quota.
- Required tier 0 automatic reader, then tier 1 blinded data scientist
  review (20% double read), and tier 2 cardiologist adjudication of
  disagreements/U plus 10% blinded spot-check, subject to sign-off.
- The existing label-audit code expects `study_id`, `report_text`, five
  automatic label columns and `report_lvef`. The saved source table has
  `echo_test_fpk` and `echo_report`, **not a verified physical
  study_id**. Do not equate those without formal exam/report approval.

## Run synthetic tests

    python -m pytest -q tests/test_echo_wall_motion_audit_preflight.py

## Run read-only preflight in Mayo MCP

    from echo_wm_training.echo_wall_motion_audit_preflight import (
        run_echo_audit_preflight, verify_protocol,
    )

    print(verify_protocol())

    check = run_echo_audit_preflight(eng, study)

    print(check.state)
    print(check.integrity_flags.to_string(index=False))
    print(check.separation_flags.to_string(index=False))
    print(check.separation_flags.attrs["additional_holdout_inventory"])
    print(check.quota_flags[
        ["endpoint", "random_300_target_feasible",
         "parser_positive_topup_feasible", "hard_case_topup_feasible",
         "lvef_missing_25_feasible"]
    ].to_string(index=False))

This checks the saved cohort and **known** original and provisional Phase 2
tables for patient overlap. If `additional_holdout_inventory` is
`NOT_DECLARED_NOT_VERIFIED`, no full training/holdout separation can be
claimed. The five endpoint quota checks are re-run on the saved version.
All counts and report text are held in the MCP environment, and only
threshold booleans appear in this output. Even booleans are subject to
cumulative disclosure review before external distribution.

## Additional reserved populations

To check **known** training/holdout/clinical reference tables already in
the *same Mayo work schema*, supply their exact, existing table names.
Each must have a `person_id` field. The module rejects missing tables
rather than pretending a clean comparison.

    check = run_echo_audit_preflight(
        eng, study,
        extra_reserved_tables=(
            "YOUR_EXISTING_TRAINING_PERSON_TABLE",
            "YOUR_EXISTING_ADDITIONAL_HOLDOUT_TABLE",
        ),
    )

Replace the examples with actual names. Do NOT execute until those table
names are verified; do not create placeholder tables. A clean result proves
separation only from these explicitly listed tables, not an unknown
inventory or external system. Any overlap blocks report loading and
requires a **new, separately versioned** selection with the approved
exclusion rule—never edit the saved 5k pool in place.

## Future artifact structure (schema names ONLY, no clinical rows)

In MCP:

    print(check.review_schema)

The eventual private key would retain source/provenance and distinguish
source FPK from clinically verified `study_id`; it must never be shown
to blinded auditors. The reader sheet columns match the existing audit
implementation: `audit_id`, `text`, five categorical labels,
`report_lvef`, and `note`. The existing template contains a rules tab.
The authorized cardiologist sheet follows the same label/value entries;
the implementation has separate approve/reject adjudication workflow.

No report-level clinical disposition or reviewer assignment was generated.

## Stop conditions / handoffs

- Adam / Mayo source data: accession semantics, EIMS/Epic timing,
  final signed Echo note and revisions, and exam→DICOM identity.
- Dr. Tamanna: clinical case eligibility, source and rule approval,
  audit authorization/reviewers, contradictions and `U` adjudication.
- Sampson: signed rule changes (if any), kept validation thresholds,
  formal reference acceptance.
- Additional training/holdout inventories: source owners must identify
  *all* relevant populations before any split-isolation certification.
- If the 25-case LVEF missing-value quota is false, report it as a
  **remaining protocol sampling gap**, not a reason to lower the threshold
  or re-label reports.
- Do not run `python -m annotation.label_audit sample echo` on this pool:
  the existing CLI *will* create blinded sheets/reader assignments and its
  automatic-audit key, which is beyond the current authorization.

No writes to the original/provisional/locked validation cohorts, no
clinical reviewer sheets, and no model scoring are permitted by preflight.
