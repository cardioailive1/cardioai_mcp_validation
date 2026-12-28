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

This checks the saved report pool and **known** original and **V1, V2,
V3** provisional Phase 2 tables for patient overlap. The V2 and V3
datasets are now automatically `ECHO_PROTECTED` and cannot be demoted
as cross-project/informational, even though they remain unapproved
engineering candidates. If `additional_holdout_inventory` is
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

Replace the examples with actual names. Do NOT execute until those
table names are verified; do not create placeholder tables. This legacy
`extra_reserved_tables` interface **always means protected Echo holdout**:
any overlap blocks report loading and must be reconciled under an approved
Echo exclusion rule before proceeding. Never edit the saved 5k pool in place.

## Explicit cross-project classification (2026-12-11)

Following the separate work-schema inventory, HCM, MRI and Nidhi
populations were identified as other model projects. Patient overlap with
these datasets is **recorded**, not automatically counted as an Echo
training/evaluation leakage violation. This policy applies only to
**preparation** of an independent Echo report-label audit; it does not
authorize any training, tuning, shared representation learning or
testing using the candidate pool. Cross-project owners still retain their
own split and evaluation protections.

`additional_table_roles` accepts exact work-table names and one of:

- `ECHO_PROTECTED`: overlap is a hard block, regardless of source name.
- `CROSS_PROJECT_INFORMATIONAL`: overlap is documented but does
  **not** block preparation; cross-project data-use boundaries and owner
  approval are still unverified.
- `ECHO_DERIVED_INFORMATIONAL`: non-blocking overlap with an Echo
  measurement table known from the repository's source builder. For safety
  this role is **only permitted for `echo_lvef`**, whose columns match
  `echo_wm_training.mcp_echo.lvef_table` and which is consumed by
  `config/cohorts/echo.yaml`. The saved table itself lacks build
  provenance and this role does NOT certify clinical reference validity.
- `UNKNOWN_PURPOSE`: blocks further report loading until purpose is
  documented; never inferred from a table name.

Neither the original `echo_analytic` nor the `_v1`, `_v2` or `_v3`
provisional Echo Phase 2 cohorts may be demoted by this argument. These
four cohorts are always protected from independent report-audit overlap.
The old `extra_reserved_tables` argument continues to mean
`ECHO_PROTECTED`, and the same table cannot appear in both arguments.

Explicit cross-project example, *only for the other-model datasets the
team has identified*:

    from echo_wm_training.echo_wall_motion_audit_preflight import (
        run_echo_audit_preflight,
    )

    model_roles = {
        "hcman_cohort": "CROSS_PROJECT_INFORMATIONAL",
        "hcman_ecg_people": "CROSS_PROJECT_INFORMATIONAL",
        "hcman_locked_splits": "CROSS_PROJECT_INFORMATIONAL",
        "hcman_review_people": "CROSS_PROJECT_INFORMATIONAL",
        "mri_analytic": "CROSS_PROJECT_INFORMATIONAL",
        "mri_analytic_locked": "CROSS_PROJECT_INFORMATIONAL",
        "mri_reference": "CROSS_PROJECT_INFORMATIONAL",
        "nidhi_cohort_ids": "CROSS_PROJECT_INFORMATIONAL",
        "echo_lvef": "ECHO_DERIVED_INFORMATIONAL",
    }

    classified = run_echo_audit_preflight(
        eng, study, additional_table_roles=model_roles,
    )
    print(classified.state)
    print(classified.separation_flags[
        ["work_table", "no_patient_overlap", "role", "enforcement"]
    ].to_string(index=False))
    print(classified.separation_flags.attrs["additional_holdout_inventory"])
    print(classified.separation_flags.attrs["all_training_holdouts_verified"])

The repository investigation established the intended lineage of
`echo_lvef`: `echo_wm_training.mcp_echo.build_lvef_table` builds LVEF
measurements from `FACT_ECHO_RESULTS` and `config/cohorts/echo.yaml`
uses this work table to supply expert LVEF candidates. Its observed schema
matches the builder's output. This is sufficient to classify the work-table
**purpose** as Echo-derived and informational for audit-pool overlap, but
not sufficient to certify that the current table was populated by a specific
code revision. It remains inappropriate to automatically apply the derived
role to arbitrary tables.

With the declared model tables and Echo-derived `echo_lvef`, the expected
state—if the prior source integrity and quotas remain good—is
`PREPARATION_ONLY_INFORMATIONAL_OVERLAPS_DOCUMENTED`. This is **not**
clinical authorization and does not prove training/holdout inventories are
complete. The workflow still does not change the saved cohort, assign
reviewers, create clinical worklists or score models.

A clean role-classified preflight **does not certify** full training/
holdout isolation, source-exam identity, final-signature status, DICOM
matching, human audit authorization or independent clinical references.
All outputs remain restricted to Mayo MCP pending cumulative disclosure
review.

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

## 2026-12-28 — audit launch authorization packet

Before generating any blinded reports, reader allocations or adjudication
artifacts, use the decision packet at
`docs/echo_phase2_report_label_adjudication_authorization_20261228.md`.
It requests Dr. Tamanna's source eligibility and report-only scope decision,
Sampson's prerequisite rule-sheet sign-offs and protocol acceptance, explicit
holdout inventory and clinical launch authorization. The preflight now
protects original/V1/V2/V3 by default. A passed quota or
`PREPARATION_ONLY` state never substitutes for authorizing signatures.
