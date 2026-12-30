# Echo Phase 2 — section-aware report-only candidate and adjudication gates

**Prepared:** December 30, 2026
**Status:** ENGINEERING/SYNTHETIC PREPARATION ONLY. NO CLINICAL AUTHORIZATION.

## Mayo evidence

The 5,000 source Echo records were compared read-only and reconciled
**exactly one-to-one** with their saved ECHO_NOTE text. All eleven
thresholded (`>= max(11, small_cell)`) parser-impact flags returned
TRUE, including:

- Impressions present, sometimes alone supplying wall-motion interpretations.
- Impressions sometimes alone supplying LVEF.
- Adding impressions changes one or more of the five proposed WMA head labels.
- The separate sections sometimes have different proposed wall-motion
  categorical labels or reported LVEF values.
- The combined text sometimes adds uncertainty/contradiction.
- There is a subset that needs explicit report-section review.

These are **thresholded support flags, not counts, not clinical
truth, and not prevalence estimates**. Label disagreement may reflect
legitimate complementary narrative, not contradiction or error.
The first model parser value from concatenation is NOT an accepted
clinical reference.

## Engineering changes (fork validation/echo-wm-mcp)

1. `echo_wm_training/echo_sectioned_audit_candidate.py` creates
   a **synthetic-only, in-memory report-only candidate** from
   `echo_report` plus `echo_impressions`. It first invokes the
   existing strict synthetic provenance/identity adapter and refuses
   real patient identifiers, source FPKs, and approved clinical claims.
   It preserves explicit `[ECHO_NOTE]` and `[ECHO_IMPRESSIONS]`
   section headings within the candidate's `report_text`; no real
   report pool is created or altered.
2. Each synthetic candidate preserves the same opaque synthetic
   report IDs and a separately held private source-record lineage.
   It adds `source_section_review_required` for new interpretations,
   missing-LVEF fills, differences, uncertainty or contradictions.
   Where both source sections make contradictory categorical assertions
   for the *same head*, the proposed output is masked. Conflicting
   LVEF values are likewise masked. If the combined parser flags
   uncertainty/contradiction, the five WMA head outputs are masked.
   **No rule selects which section is clinically authoritative.**
3. `annotation/label_audit.py` propagates the optional Boolean
   `source_section_review_required` column from a candidate
   manifest into its internal audit key and ORs it into
   `mandatory_human_review`. Thus tier-0 consensus cannot silently
   settle a discordant case, and the existing `resolve` gate demands
   cardiologist adjudication even when a DS assigns a definite value.
   The unchanged, original note-only manifest continues to work.
4. `tests/test_echo_sectioned_audit_candidate.py` checks
   synthetic identity/provenance, section preservation, new
   territory discovery, EF disagreement, wall-motion contradictions,
   human triage and cardiologist escalation. User must run this test
   in Mayo after synchronization; no CI verified as of this commit.

## Recommended Mayo regression

    python -m pytest -q -rs \
      tests/test_echo_sectioned_audit_candidate.py \
      tests/test_echo_report_impressions_impact.py \
      tests/test_echo_report_audit_contract.py \
      tests/test_label_audit.py \
      tests/test_echo_audit_reader_allocation_check.py

No real Mayo reports are sampled or exported by these tests.

## Clinical decisions before a new real source pool or adjudication

- Is **narrative + impressions** the approved, complete report text for
  the audit? How should Epic and EIMS source variants be considered?
  The original source pool remains frozen and excludes reports with
  blank ECHO_NOTE even if ECHO_IMPRESSIONS is populated.
- If narrative and impression have opposing statements, is there a
  documented precedence rule, or must the clinical reader review both?
  The synthetic adapter uses **conservative masking and mandatory
  cardiologist escalation**, not a clinical hierarchy.
- What constitutes the *final signed* report and amendment when only
  FACT_ECHO_TEST sections and available Epic/EIMS statuses are exposed?
  Adam/IT verified mapping semantics but not a record-level
  signoff/revision indicator.
- Confirm that the 20% second-reader requirement means percentage of
  human-reviewed cases (current implementation) versus *entire*
  selected sample, and whether the proposed-value notebook UI is
  permitted (it is NOT strictly blinded).
- Confirm report-only audit purpose, independent pool, allowable
  readers, restricted output storage, and QA vs model-reference use.

## Explicitly deferred

No original/V1/V2/V3 cohort modifications, no images, no
EIMS/EPIC physical exam match approval, no new persisted report pool,
no clinical reviewer assignments, no adjudicated references, and no
image-model training/scoring.

## Maya regression test fixture compatibility note (2026-12-30)

User-run Mayo suite: **49 passed, 1 failed, 1 skipped**. The skip is the optional MRI `nibabel` import. The failure is in `test_wrong_type_of_impressions_is_rejected`, which tried to assign the invalid integer `55` to a string/Arrow-typed fixture column. Pandas rejected the assignment **before** entering the application validation logic. The test fixture now casts only the impressions column to `object` before inserting the deliberately invalid value, so the candidate builder's own type check can be asserted. Production candidate code was not changed. **Rerun the suite in Mayo to verify; not yet independently executed.**
