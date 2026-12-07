# Echo Phase 2 — Mayo source and clinical review handoff

**Prepared:** December 7, 2026  
**Study:** CA-AGENTS-VAL-PHASE2  
**State:** ENGINEERING REVIEW PACKAGE PREPARED — NO CLINICAL ADJUDICATION OR MODEL SCORING AUTHORIZED  
**Audience:** Adam / Mayo data stewardship; Dr. Tamanna / clinical reference lead; Sampson / governance

This document is a **non-PHI decision request**, not a declaration of exam
identity, sign-off, model readiness or authorization. The underlying restricted
patient-day review queue stays inside Mayo MCP; no case-level identifiers,
source report text, small-cell counts, or provisional DICOM mappings are
included here. Consult
[the decision brief](echo_phase2_mayo_clinical_review_brief.md) and
[Echo label-audit rules](../annotation/LABEL_AUDIT.md)
for the detailed policy proposals. No aggregate is cleared for external
distribution merely because the local code suppressed small cells.

## Verified engineering state (nonclinical)

- Original `echo_analytic` and separately saved engineering-only
  `echo_analytic_phase2_eims_epic_provisional_v1` remain distinct;
  neither is a clinically locked reference or model-scoring input.
- The saved private audit preparation and the provisional cohort passed the
  source-size, patient-day, report-text and parser-label alignment checkpoint.
- All five wall-motion categorical endpoints had no **direct** disagreements
  between two rule-based text readers where both produced a label.
  This **does not** establish clinical accuracy or examination linkage;
  one-sided labels and unmentioned reports still need independent review.
- A private provenance sidecar now records a **verification** code revision and
  source-file digests. The snapshot's code revision at initial creation remains
  **unknown** and must never be fabricated.
- The restricted examination-identity queue exists, every row has a
  `screening_disposition`, and all six clinical decision fields were
  confirmed blank. Screening candidates are **not** confirmed matching exams.

For a create-only, restricted source-examination evidence package and the exact\nMayo MCP export commands, see\n[Adam examination-identity export instructions](echo_phase2_adam_export.md).\nThe existing label-audit preparation must remain separate and untouched.\n\n## Adam / source-system and image-data stewardship

**Requested decision:** How can one prove the identity of a *physical*
conventional TTE across EIMS, Epic, and delivered DICOM? Return either an
authoritative evidence hierarchy or an explicit statement of current limits.

| Question requiring source evidence | Requested recorded answer |
|---|---|
| Are EIMS and Epic `ECHO_PERFORMED_DTM` acquisition times, documentation times, or ETL-derived times? | Definition and origin in each system, source owner, evidence |
| Is the observed Epic = minute-truncated EIMS relationship a verified transformation? | Yes / no / unknown; implementation evidence if yes |
| Do accession, `ORDER_PROC_ID`, and `ENCOUNTER_NUMBER` share a namespace? | Source-specific identifier scope, join keys, collision/missingness caveats |
| Is there an authoritative EIMS/Epic encounter, order or exam crosswalk? | Verified key hierarchy and exceptions; or explicit absence |
| How does `ECHO_TEST_FPK` link to DICOM `StudyInstanceUID`, series and acquisition timestamps? | Approved mapping owner, QA evidence, handling of multiple or absent studies |
| Is the Echo DICOM delivery ready, and what de-identification approval applies? | Confirm approved scope, dataset/access instructions, remaining dependencies |

**Evidence handling:** Adjudication candidates, timestamps, IDs, and source
excerpts are reviewed **inside Mayo MCP only**, using
`packet.private_adjudication_queue`; this document must not be populated with
such details. A timestamp match alone is insufficient to merge records.

## Dr. Tamanna / clinical reference decisions

**Requested decision:** Approve or amend the Echo report/reference rules and
source selection policy, with a signed decision record; no default acceptance
is implied by engineering reader agreement.

| Clinical decision | Requested recorded answer |
|---|---|
| Same exam vs repeated acquisition vs separate TTE vs unresolved | Clinical disposition criteria, acceptable evidence, treatment of rejected/incomplete repeats |
| Limited/focused vs complete conventional TTE | Allowed comparison scope and exclusions |
| Accepted EIMS LVEDV/LVESV measurement | Units, biplane → 3D → single-plane hierarchy (approve/amend), tie/conflict handling and reference provenance |
| Report-derived WMA and normal wall motion | Approve/amend `wma_any`, LAD/RCA/LCx territories, global hypokinesis, explicit versus inferred normal, and hedge/contradiction rules |
| Territorial/segment mapping | Sign AHA mapping, septal ambiguity handling, and A3C apical-slot policy |
| Label-audit governance | Approved blinded reading procedure, reviewers, `U` adjudication and thresholds before formal review |
| Model-specific exceptions | Per-element/endpoint decision, target, source limitation, reviewer, date, signature; unresolved items stay pending |

**Clinical outcome per private review case:** one of
`CONFIRMED_SAME_PHYSICAL_EXAM`, `REPEAT_ACQUISITION`,
`CONFIRMED_SEPARATE_EXAMS`, or `UNRESOLVED` (illustrative review
vocabulary, **not implemented enum values**). Record accepted exam and
DICOM ID **only when verified**, reviewer, date, supporting evidence and
rationale in the authorized clinical review system. Do not auto-fill or
promote the current blank decision cells.

## Sampson / governance and sequencing

1. Accept the **engineering handoff** as prepared, without treating the
   provisional cohort as clinically approved.
2. Assign/confirm Adam and Dr. Tamanna as decision owners, including the
   appropriate restricted MCP review process and clinical reviewers.
3. Preserve the original completeness targets, the saved cohort and
   model-specific exception gates until signed decisions are recorded.
4. After source/DICOM identity confirmation and reference adjudication,
   determine whether a new **separately named** clinically approved cohort
   is authorized; the existing create-only conservative builder does not
   automatically implement the provisional cross-source policy.
5. Only after accepted exam-matched normal and abnormal WMA references
   exist, calculate endpoint-specific sensitivity/specificity denominators
   and design an appropriate power assessment. The existing generic Echo
   sample-size script is not the wall-motion power calculation.
6. No model scoring, reference lock, signed clinical truth, or release of
   restricted counts is authorized by this packet.

## Suggested concise handoff message (no restricted data)

Subject: Echo Phase 2 — engineering review packet ready; source and clinical decisions requested

The Echo Phase 2 EIMS/Epic engineering comparison and private review packet
have passed their structural and audit-snapshot integrity checks. The
restricted queue includes provisional screening cases and exceptions, with
clinical dispositions deliberately unassigned. The two rule-based wall-motion
report readers now have no direct conflicts on overlapping labels, but
neither examination matching nor clinical reference validity is established.

Adam: please confirm EIMS/Epic performed-time semantics, identifier
namespaces, authoritative crosswalk options, FPK-to-DICOM linkage and
de-identification/image availability. Dr. Tamanna: please approve/amend
the Echo wall-motion rule sheet, same-study/repeat-acquisition policy,
LV volume hierarchy and exception register. Sampson: please confirm the
decision owners and the authorized review/sign-off sequence.

The private case queue remains inside Mayo MCP; this note contains no
case-level data. The original and provisional cohorts are unchanged and
validation scoring remains blocked pending the decisions above.

## Decision log template (populate only from verified approvals)

| Gate | Owner | Evidence/document reference | Decision/date | Status |
|---|---|---|---|---|
| Source timestamp semantics and identifier crosswalk | Adam / Mayo data stewards | Pending | Pending | **Open** |
| FPK-to-DICOM study linkage and image/de-ID scope | Mayo imaging/data stewards | Pending | Pending | **Open** |
| Clinically accepted exam/repeat policy | Dr. Tamanna | Pending | Pending | **Open** |
| Echo report-label rules and blinded-audit authorization | Dr. Tamanna | Pending | Pending | **Open** |
| EIMS volume hierarchy and model-specific exceptions | Dr. Tamanna | Pending | Pending | **Open** |
| Reference-cohort promotion authorization | Sampson / authorized signatories | Pending | Pending | **Not authorized** |
| Validation power and scoring | Study governance after signed references | Pending | Pending | **Blocked** |

## Restricted engineer follow-up

In the existing authorized MCP session, use the already generated
`packet.private_adjudication_queue`; do not upload or display its case rows
outside Mayo. Preserve a distinction between screening dispositions and
clinician-approved ones. The earlier queue verification confirmed:
`not queue.empty`, all `screening_disposition` non-null, and all six
clinical decision fields null. No further parser tuning is justified solely
by agreement, and no additional candidate table needs to be built now.
