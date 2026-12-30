# Echo Phase 2 — source-mapping update from Adam and IT
**Date recorded:** 2026-12-30
**Status:** TECHNICAL INFORMATION RECEIVED; CLINICAL RULE REAPPROVAL PENDING
**Source:** Adam's IT-team follow-up (summarized, not a signed clinical protocol).
**Patient details:** None. This document must not include any patient IDs, reports, accession numbers or unsuppressed counts.

## New evidence and implications

1. **Accession origins:** Accession identifiers originate in Epic and usually
   travel to EIMS. Normal workflow expects the same examination accession
   on both records. Typos, manual interventions and workflow exceptions
   exist. Use normalized nonempty matching accessions as a strong
   *candidate* identity feature, not unconditional proof of equivalence.
   Missing EIMS accessions (V3 fallback) and conflicting accessions are
   distinct review strata. Do not infer that every non-match is a separate
   examination or automatically treat missing accession as a match.
2. **Timestamp provenance:** Epic controls some workflow timestamps and
   communicates them to EIMS. EIMS separately records its report
   finalization time; Adam did not establish that finalization time is
   represented in the extract. IT did **not** confirm the signed
   "Epic performed time = minute-truncated EIMS time" mechanism. A
   coincidentally observed minute relationship cannot be promoted to an
   authoritative physical-exam crosswalk. Do **NOT** set
   `match_exams(timestamp_rule_confirmed=True)` on this response.
   This needs a revised Section 5a identity criterion reviewed/signed by
   Sampson before changing implementation or choosing a final cohort.
3. **Structured measurement provenance:** Epic receives an incomplete,
   selected subset (approximately 20-25 clinical discrete values) from
   EIMS. For detailed LVEDV/LVESV, methods and units, EIMS remains
   the likely more complete source. Preserve same-exam method pairing,
   physical bounds and independently verified EF consistency. Do not
   copy measurements across unresolved examination identities.
4. **Report content:** `FACT_ECHO_TEST.ECHO_NOTE` is mapped from EIMS
   narrative and `ECHO_IMPRESSIONS` from the interpretation/impressions
   section. A full clinical reading may need BOTH components; they may
   contain nonidentical or complementary information. This is **not**
   proof of per-row final-signature/revision or addendum status. Treat
   both sections as evidence from the **same verified source row**, not
   automatically as two exam records. Preserve section boundaries and
   route contradictory current-study statements to uncertain/clinical
   review under signed Section 5d.
5. **DICOM:** Operational accession equality should identify the DICOM
   study, but Adam confirmed that link is not currently available or
   reliable in the Mayo extract and IT is investigating the fix.
   Image matching, view validation, and model scoring remain on hold.

## Immediate impact on existing work

- **Original, V1, V2, V3:** Preserve every saved version and
  create-only evidence snapshot unchanged. They are engineering sensitivity
  candidates only. V3's LV volume completeness is a *coverage observation*,
  not a count of clinically verified physical examinations. The minute
  truncation candidate screen and accession fallback require a revised
  clinical acceptance rule; **do not promote any existing version**.
- **Signed rule implementation:** `echo_wm_training/exam_match.py`
  represents Sampson's December 9 Section 5a rule. Do not silently
  rewrite it in place or invoke `timestamp_rule_confirmed=True`.
  Proposed accession-first identity rule needs clinical re-signoff,
  source-specific time field mapping and 50-pair blinded review with
  the signed statistical thresholds. Where LVEF is absent or unverified,
  do not treat an unperformed EF agreement check as a passed test.
- **5,000 report pool:** `echo_wm_report_pool_20261211_v1`
  was generated from the configured `ECHO_NOTE` field only.
  It should remain frozen, exploratory and unapproved. A report-label
  audit based on only the note may miss clinically relevant findings
  in `ECHO_IMPRESSIONS`. Do not generate final reviewer sheets based
  solely on this text without the clinical lead approving the scope.
- **Audit code:** `annotation/LABEL_AUDIT.md`, `annotation.tasks.yaml`
  and our synthetic audit adapter currently assume one `report_text`
  field. Combining the two source sections requires a new tested text
  preparation contract and clinical handling for conflicts, prior-study
  language and numeric disagreements. Automated parser-to-auditor
  agreement is not clinical adjudication.
- **Authorization:** Our request to Sampson/Dr. Tamanna is already
  submitted. Their permission must explicitly cover what report content
  is eligible (narrative only vs narrative+impressions), allowable source
  records, signed report/append-only semantics, reviewer blinding and
  the use of result labels. Holdout inventory certification remains
  separate. Waiting for images does not block a separately approved
  report-only interpretation-QA audit.

## Minimal safe next engineering actions

1. **Metadata first:** Confirm `ECHO_IMPRESSIONS` is present and its
   type in the study's actual `FACT_ECHO_TEST` BigQuery schema; also
   verify `ECHO_TEST_FPK`, `ROW_SOURCE_ID`, `ECHO_NOTE` key fields.
   Query only schema metadata (no report text).
2. **Read-only impact screen:** Within Mayo, correlate saved 5,000
   source FPKs to `FACT_ECHO_TEST` with the source ID; verify unique
   source rows, both text-section availability, and where impressions
   would add clinical wall-motion/LVEF content. Return only approved
   disclosure-safe aggregates; do not dump text, source IDs or patient
   rows. Do not silently concatenate into the old saved table.
3. **Synthetic case testing:** Compare narrative-only vs sectioned
   narrative+impressions with examples of complementary territory
   findings, explicit contradictions, numeric EF discrepancies,
   previous-exam statements and missing one section. Route any
   uncertainty/conflict to a human rather than auto-settle.
4. **After clinical decision:** Prepare a NEW versioned **report-only**
   pool/manifest retaining the original for comparison. Rerun
   independence/integrity/sampling quotas and preview impact before
   assigning blinded cases. Approval-gate any real clinical audit.
5. **Separate Section 5a revision:** Propose accession-first evidence
   checks and explicitly document exceptional paths; obtain the
   clinical lead's signed update and required 50-pair review before
   accepting examination equivalence or volume crosswalk values.

## Guardrails
- No change to saved cohorts, parser policy, thresholds or accepted labels.
- No clinical report sampling, reviewer assignment or scoring without
  signed authorization.
- No DICOM assertions until the Mayo data relationship is fixed and
  independently verified.
- Source report contents, identifiers and small-cell data remain within
  Mayo's authorized workspace.
