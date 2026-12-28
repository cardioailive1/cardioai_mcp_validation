# Echo report-label audit — holdout inventory reconciliation

**Prepared:** 2026-12-28
**Clinical authorization:** PENDING
**Review status:** METADATA DISCOVERY ONLY — NOT TRAINING SPLIT CERTIFICATION

## Why this check exists

The updated source-report audit preflight passed pool integrity and sampling
screens, and confirmed no patient overlap with the original Phase 2 Echo
cohort and V1, V2 and V3. Nevertheless it correctly returned
\`ALL TRAINING HOLDOUTS VERIFIED: False\`.

The work schema may also contain Echo-derived datasets, additional Echo
training/evaluation/locked splits, or other projects' cohorts. The names
alone do not establish ownership; cross-project overlap does not
automatically bar Echo *report-only QA*, but it does not clear the
project's own train/validation/test separation either.

The new schema-only tool identifies tables needing explicit owner review
without downloading or querying any patient information.

## 1. Run synthetic tests in Mayo (after syncing fork)

    python -m pytest -q \
      tests/test_echo_audit_holdout_inventory.py \
      tests/test_echo_wall_motion_audit_preflight.py

Stop on failures. This code has been committed but not run in Mayo by its author.

## 2. Fresh Mayo IPython read-only inventory

    from cardioai_mcp.config import load_study
    from cardioai_mcp.engine import make_engine
    from echo_wm_training.echo_audit_holdout_inventory import (
        discover_echo_audit_holdouts, safe_inventory_summary,
    )

    study = load_study()
    eng = make_engine("bigquery", study)
    assert study["study_id"] == "CA-AGENTS-VAL-PHASE2"

    # Roles previously verified as informational in preflight.
    # They are owner-reviewable, NOT proof of full holdout independence.
    known_roles = {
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

    inv = discover_echo_audit_holdouts(
        eng, study, additional_table_roles=known_roles,
    )
    print("HOLDOUT METADATA INVENTORY:", safe_inventory_summary(inv))

    # Keep table names in Mayo; no row-level data are read.
    needs = inv.tables.loc[inv.tables.required_action.isin((
        "CLASSIFY_WITH_DATA_OWNER",
        "BLOCK_UNTIL_OWNER_CLASSIFICATION",
        "REVIEW_PATIENT_LINEAGE_IF_APPLICABLE",
    ))]
    print("\nTABLES NEEDING OWNER REVIEW (MAYO ONLY):")
    print(needs[[
        "table_name", "has_person_id", "has_alternate_patient_key",
        "role", "required_action",
    ]].to_string(index=False))

The tool uses \`list_tables\` and \`get_table\` only. It does NOT
query, export, compare, sample, delete or write patient data.

## 3. Classification rules — no guesses from names

- Fixed original/V1/V2/V3: \`ECHO_PROTECTED\`; cannot be demoted.
- Source report pool: \`SOURCE_POOL\`, not an accepted reference.
- Undeclared work table with \`person_id\`: owner must classify it as
  protected Echo holdout, other project informational, Echo derived,
  or unresolved/unknown; unknown blocks the preflight until classified.
- No \`person_id\` but \`patient_dk\`/other source patient key: cannot
  verify person-level isolation using the existing SQL join. Flag for
  lineage review; never silently count as safe.
- Work-dataset metadata does not cover external datasets, notebook-only
  source manifests, future tables, or other teams' held-out lists.
- \`ECHO_DERIVED_INFORMATIONAL\` is restricted to independently checked
  known derivatives such as \`echo_lvef\`, not an arbitrary table named
  \`echo_*\`.
- Cross-project \`CROSS_PROJECT_INFORMATIONAL\` is permitted as metadata
  only with supporting owner provenance; not blanket permission for
  report audit/reviewer distribution or proof of split cleanliness.
- Any new Echo protected \`person_id\` table must be passed into
  \`run_echo_audit_preflight\` using \`extra_reserved_tables=(...)\`
  (or an explicit protected role). If it overlaps the report pool,
  the audit preflight must block.

## 4. Owner decisions required

For each unresolved or out-of-work-dataset population, ask the Mayo
data/project owner to document:

1. Table name or restricted source manifest identifier; purpose/model;
   dataset location; patient ID namespace; provenance owner.
2. TRAIN / VALIDATION / TEST / LOCKED HOLDOUT / DERIVED / QA role and
   intended *clinical reference* versus training-only uses.
3. Whether a patient-level crosswalk to the Echo report pool's
   \`person_id\` exists and is permitted for an overlap test.
4. Exact split freeze/version/checksum and owner-signed statement
   that the known Echo training/validation/test inventories are complete.
5. Whether overlap with another team is acceptable for **report-only
   parser QA**, or should be withheld for model evaluation independence.
6. Any future/hidden/externally stored populations not visible to
   BigQuery \`cardioai_work\`.

Keep owner and signed decisions in Mayo and register newly protected
Echo datasets before re-running the audit preflight.

## 5. Stop condition and permissible next work

The discovery result **must remain**
\`all_training_holdouts_verified=False\` until a separate, signed
all-source owner attestation is available. Do not change the code to
set this Boolean automatically merely because a BigQuery dataset lists
no unresolved tables.

The existing preflight may remain
\`PREPARATION_ONLY_INFORMATIONAL_OVERLAPS_DOCUMENTED\`; this is expected.

While owners review the inventory, synthetic-only blinded reviewer
contract/validation tests may be prepared, but no real report sampling,
automated clinical Tier 0 execution, reviewer assignment or clinical
reference/model scoring can begin until Dr. Tamanna/Sampson authorize
the specific report audit and its data-use conditions.


## 2026-12-28 follow-up: two saved provenance snapshots and owner review

The first work-dataset scan surfaced two additional \`person_id\` tables
belonging to our Phase 2 provenance and accession hypothesis checks:

- \`echo_phase2_accession_evidence_20261222_v1\`
- \`echo_phase2_accession_fallback_evidence_20261224_v1\`

Both were created by this repo's create-only evidence snapshot workflows.
Neither is an additional model training, validation, or clinical-reference
cohort. A separate exact-name role
\`ECHO_SOURCE_EVIDENCE_INFORMATIONAL\` now permits them to be **explicitly**
classified as source-review artifacts. Metadata checks require the specific
expected patient-day, source-exam, accession, review-disposition and
unverified clinical/score marker fields. Unknown names and incomplete
schemas are rejected; no clinical approval or complete holdout certification
is implied. Patient overlap with the report audit is informational for
these evidence artifacts, but the original/V1/V2/V3 cohorts remain
strictly protected.

In the same Mayo IPython session, extend the previously supplied
\`known_roles\` dictionary before running the metadata discovery:

    known_roles.update({
        "echo_phase2_accession_evidence_20261222_v1":
            "ECHO_SOURCE_EVIDENCE_INFORMATIONAL",
        "echo_phase2_accession_fallback_evidence_20261224_v1":
            "ECHO_SOURCE_EVIDENCE_INFORMATIONAL",
    })

    inventory = discover_echo_audit_holdouts(
        eng, study, additional_table_roles=known_roles,
    )
    print(safe_inventory_summary(inventory))
    print(inventory.tables.loc[
        inventory.tables.required_action.isin((
            "CLASSIFY_WITH_DATA_OWNER",
            "BLOCK_UNTIL_OWNER_CLASSIFICATION",
            "REVIEW_PATIENT_LINEAGE_IF_APPLICABLE",
        )),
        ["table_name", "has_person_id", "has_alternate_patient_key",
         "role", "required_action"],
    ].to_string(index=False))

The remaining schema-only discoveries are not automatically Echo holdouts.
The current scan found, among others:

- \`deidentification_testing\` with an alternate patient key: request
  the provenance/QA owner and whether any identifier lineage is relevant.
- \`nidhi_cohort_ecg_wave\` with an alternate patient key:
  likely related to another model, but classify only with owner confirmation.
- \`sample_patients\` (alternate patient key) and \`sample_patients_df\`:
  require ownership and use-case confirmation before treating them as
  out of scope.
- \`hcman_icd_concepts\`, \`hcman_loinc\`,
  \`hcman_loinc_map\`: likely vocabulary/lookup utilities; verify no
  patient-identifiable split or population source is held in them.

To include the two newly classified evidence snapshots in a follow-up
**read-only** preflight, use the same \`known_roles\` mapping:

    audit = run_echo_audit_preflight(
        eng, study, additional_table_roles=known_roles,
    )
    print(audit.state)
    print(audit.separation_flags.loc[
        audit.separation_flags.role.eq(
            "ECHO_SOURCE_EVIDENCE_INFORMATIONAL"
        ),
        ["work_table", "role", "enforcement"],
    ].to_string(index=False))

The inventory state remains incomplete when alternate patient keys or
unclassified schema-only tables require lineage review. It does not
manufacture the old all-holdouts-verified flag as True.

Tests:

    python -m pytest -q \
      tests/test_echo_audit_holdout_inventory.py \
      tests/test_echo_wall_motion_audit_preflight.py

No new cohort, review case, assignment, saved table, or clinical label is
created in this stage. Clinical authorization remains pending.
