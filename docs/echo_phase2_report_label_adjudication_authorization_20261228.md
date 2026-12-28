# Echo Phase 2 — report-label adjudication launch decision packet

**Prepared:** 2026-12-28
**Scope:** Mayo MCP, report-only **independent audit of parser/auditor labels**
**Status:** REQUEST FOR CLINICAL AUTHORIZATION — **NOT APPROVED**
**Owner:** Echo wall-motion validation engineering
**Source of truth:** \`annotation/LABEL_AUDIT.md\`, \`annotation/tasks.yaml\`,
\`echo_wm_training/echo_wall_motion_audit_preflight.py\`, and Sampson's
signed Section 5 rules (source PR #133).

## 1. Request being submitted

Authorize or decline **preparation/execution of the blinded human
report-label audit** on an independent source report sample, separate from
the clinical model-validation cohort and separate from image/DICOM scoring.

The user has independently preserved V1/V2/V3 engineering cohort variants
and accession evidence; none is an approved clinical reference or model
scoring cohort. The report-only audit is designed to check whether the
wall-motion parser's 17-segment / territory flags and the independent rule
auditor faithfully interpret narrative echo reports.

**No reviewer assignments, blinded case sheets, tier-0 automatic audit
run, accepted clinical labels, DICOM scoring, or model scoring are
authorized by the engineering preflight.** This document itself does not
grant authorization.

## 2. Evidence prepared (not clinical acceptance)

- Separate source pool: \`echo_wm_report_pool_20261211_v1\`;
  **5,000 unique patients and source echo FPKs**, provisionally
  selected with full report text, source provenance and distinct patient
  identity. The pool remains marked
  \`EXPLORATORY_REPORT_AUDIT_ONLY\`,
  \`clinical_reference_status=UNVERIFIED\`,
  \`dicom_match_status=NOT_VERIFIED\`.
- Report quota screens: reported feasible for all five WMA endpoints,
  random 300 reports, 100 parser-positives and 25 hard/hedged per endpoint,
  and 25 missing-numeric-LVEF cases. These are **sampling feasibility**
  screens, not independent clinical references or audit results.
- Code records no proof that \`echo_test_fpk\` is a verified physical
  \`study_id\`, that the saved text is the final signed report, or
  that reports are equivalent across Epic/EIMS. Those limits must be
  resolved or explicitly restricted to **source-report interpretation QA**.
- Preflight now checks the original cohort and **V1, V2, V3** as
  \`ECHO_PROTECTED\`. Cross-project HCM/MRI/Nidhi overlaps may be
  documented as informational for *preparation* only, not deemed a
  complete separation or cleared for downstream training/scoring.
- The previously recorded preflight state was
  \`PREPARATION_ONLY_INFORMATIONAL_OVERLAPS_DOCUMENTED\`.
  Rerun the updated code below; do not assume it remains valid.

## 3. Decisions requested — record signer, date, and explicit response

### Clinical report population and scope — Dr. Tamanna

1. Can we authorize an audit of **narrative source reports only** now,
   while image delivery and EIMS→DICOM study matching are outstanding?
   Is this restricted to parser/reader QA rather than promotion to a
   *Phase 2 clinical reference*?
2. Are both EIMS/Epic report sources admissible in this audit? If not,
   identify permitted source system(s), time period(s), examination
   type(s), signed-status requirements and revision handling. We cannot
   presume \`ECHO_NOTE\` is final-signed or equate the source FPK to a
   clinical study ID.
3. Confirm conventional adult TTE selection, no competing same-day
   TTE, report provenance, amend/revision/duplicate handling,
   and whether uncertain/missing report signature means exclusion,
   withholding, or QA-only inclusion.
4. Confirm report-only label rules: \`wma_any\`, LAD/RCA/LCx territory,
   global hypokinesis, numeric report LVEF, AHA wall assignment,
   \`U\`/contradiction masking, and explicit treatment of silence.
5. Name permitted blinded DS readers and cardiologist adjudicator;
   confirm how sign-off/decisions remain in the restricted Mayo workspace.

### Clinical governance and launch approval — Sampson (and Dr. Tamanna)

6. Verify **rule sheet items 1–4 are signed** or explicitly identify the
   outstanding items. Section 5 approval does not itself satisfy those
   prerequisites. Confirm this report-only audit may start, under what
   clinical scope, and whether it will be used solely for QA or later
   considered for reference promotion after separate validation.
7. Confirm the protocol is unchanged: 300 random, 100 positive per
   WMA endpoint, 25 hard examples per endpoint, 25 numeric-LVEF
   missing-value examples, 20% DS double read, and 10% blinded
   cardiologist spot-check (after Tier-0 automatic audit).
8. Require authorizing signatures/dates **before** generating case
   worklists, sheets or scoring. Define the next review gate after
   adjudication, including discrepancies / clinical exclusions.

### Independence, privacy, and source integrity — Mayo/source owners

9. Declare any additional Echo training/validation/locked holdouts
   beyond the original+V1+V2+V3. Echo-protected overlap blocks; unrelated
   cross-project data are informational only with owners' permission.
   Explicitly state whether the final population inventory is complete.
10. Verify the chosen report source is allowed for blinded human reading
    in Mayo and that readers have authorized access; keep source keys,
    text, and any individual review results *within Mayo*.
11. Confirm whether the missing DICOM/exam identity and final-signature
    evidence **block clinical reference adjudication**, or permit a
    separately labelled *report-only QA audit* with no model-scoring or
    reference promotion.

## 4. Signed decisions to record in the approved shared Mayo folder

| Decision | Required approver | Status |
|---|---|---|
| Report-only audit scope and source eligibility | Dr. Tamanna | PENDING |
| Final-report / revision handling for audit | Dr. Tamanna + source owner | PENDING |
| Echo report rule sheet items 1–4 | Sampson / authorized clinical lead | NOT VERIFIED |
| Blinded reviewer identities, roles, and access | Clinical lead + Mayo | PENDING |
| Dataset independence / protected inventory | Study/data owners | INCOMPLETE |
| Permission to materialize sampled cases and assign readers | Clinical lead | NOT GRANTED |
| Permission to promote results to Phase 2 reference | Clinical lead | NOT GRANTED |
| Permission for any model scoring | Clinical lead | NOT GRANTED |

For each approved item include approver, date, exact protocol/source
revision, accepted limitations, and signed decision link. Engineering
staff cannot assume approval from silence or a successful feasibility check.

## 5. Read-only preflight in Mayo (after code sync and tests)

In terminal:

    python -m pytest -q \
      tests/test_echo_wall_motion_audit_preflight.py \
      tests/test_wall_motion_audit_quota_screen.py

In initialized Mayo IPython:

    from echo_wm_training.echo_wall_motion_audit_preflight import (
        run_echo_audit_preflight, verify_protocol,
    )

    print("PROTOCOL:", verify_protocol())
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
    # Use these only for verified existing and correctly classified
    # work tables. Missing tables or unknown purposes must block.
    audit = run_echo_audit_preflight(
        eng, study, additional_table_roles=model_roles,
    )
    print("PREFLIGHT:", audit.state)
    print("INTEGRITY:")
    print(audit.integrity_flags.to_string(index=False))
    print("PROTECTED VERSIONS:")
    print(audit.separation_flags.loc[
        audit.separation_flags.role.eq("ECHO_PROTECTED"),
        ["work_table", "no_patient_overlap", "role", "enforcement"],
    ].to_string(index=False))
    print("HOLDOUT INVENTORY:",
          audit.separation_flags.attrs["additional_holdout_inventory"])
    print("ALL HOLDOUTS VERIFIED:",
          audit.separation_flags.attrs["all_training_holdouts_verified"])
    print("QUOTA SCREEN:")
    print(audit.quota_flags[[
        "endpoint", "random_300_target_feasible",
        "parser_positive_topup_feasible",
        "hard_case_topup_feasible",
        "lvef_missing_25_feasible",
    ]].to_string(index=False))

No PHI should be printed by this snippet. These aggregate booleans
remain subject to Mayo's cumulative-disclosure review. **Do not**
copy patient-level rows, report text, source FPKs, clinical numbers,
or private audit candidate lists into GitHub/chat.

If the preflight state begins \`BLOCKED\`, stop and resolve. A
\`PREPARATION_ONLY\` state means *preparation only*, not clinical
permission to sample. \`all_training_holdouts_verified=False\`
remains a separate governance blocker for any claim of full split
independence.

## 6. Approved workflow after (and only after) signed authorization

1. Source owner/Dr. Tamanna authorize a verified report-only audit
   eligibility rule and provenance scheme; create only a *new* versioned
   internal selection when formally cleared. Never silently reuse an
   unverified source FPK as \`study_id\`.
2. Implement a clinical-authorized, private Mayo-only adapter from
   verified source report eligibility to the \`annotation.label_audit\`
   input contract, preserving private source keys and blinded audit IDs.
   Keep the authorization reference in the run manifest, separate from
   reader case sheets.
3. Execute Tier 0 independent automated auditor, then Tier 1
   blinded DS review with 20% second-reader allocation. The reviewer
   must not see automatic labels or identifiable source keys.
4. Tier 2 cardiologist reviews disagreement / uncertain reports and a
   blinded 10% spot-check; preserve the signed decision record and
   adjudication revision/feedback trail inside Mayo.
5. Assess predefined PPV/NPV, Wilson lower bounds, DS kappa,
   cardiologist agreement, LVEF numeric tolerance and missed values;
   route failing labels/rules through clinical approval before revising.
6. **Separate gate** for accepting report-only audit evidence as
   clinical reference; hold DICOM identity, 50-pair matching review,
   source signature, and model scoring gates until independently met.

## 7. Explicit stop conditions

Until decisions above are signed, **do not run**
\`python -m annotation.label_audit sample echo\` or any sampling command
that writes blinded sheets, reviewer assignments, keys or model-scoring
artifacts. The existing audit preflight intentionally does none of these.

The **next action** is to send this packet to Dr. Tamanna and Sampson
for decisions on eligibility, audit scope, authorizations and reviewers,
then rerun Mayo's read-only preflight with V2/V3 protections.
