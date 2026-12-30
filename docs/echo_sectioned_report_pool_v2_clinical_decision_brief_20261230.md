# Decision brief — Echo Phase 2 report-label audit: NOTE + IMPRESSIONS

**Prepared:** December 30, 2026
**For:** Sampson and Dr. Tamanna (clinical review)
**Author:** Echo Phase 2 engineering
**Decision requested:** Whether to authorize a separately versioned report-only interpretation-QA source and subsequent blinded adjudication, **not** image-model evaluation.

## Why the source representation should be revised

Adam's discussion with IT established that contemporary Echo report content can be split between `FACT_ECHO_TEST.ECHO_NOTE` (clinical narrative) and `ECHO_IMPRESSIONS` (interpretation/impressions). Those sections can contain distinct, complementary findings. Epic receives only a selected set of EIMS measurements, and Mayo's current DICOM accession linkage is not yet verified. The physical-exam matching timestamp interpretation from the earlier signed protocol was **not confirmed** by IT.

The existing independent engineering report pool
`echo_wm_report_pool_20261211_v1` contains 5,000 reports derived from
`ECHO_NOTE` only. No approved case-level clinical references were created.

## Engineering evidence now available

A read-only, Mayo-only source reconciliation and two comparisons have been executed. The latest proposed V2 preview:

- Reconciled **all 5,000 saved patient/source-report records** one-to-one to the same `FACT_ECHO_TEST` source key and unchanged narrative text.
- Kept the **same unique patient-day keys** and preserved the original report pool without any BigQuery writes.
- Found source-section review candidates at or above the approved small-cell disclosure threshold.
- Verified that, after conservative masking of contradictory or uncertain candidate labels, **all five endpoints** (`wma_any`, LAD, RCA, LCX, global hypokinesis) retain feasible random sampling, parser-positive top-ups and hard-case top-ups; negative-screening support remained above threshold.
- Verified feasibility of the missing-LVEF report top-up even with sectioned input.
- Confirmed on an earlier thresholded screen that adding impressions changes at least some *proposed* wall-motion labels and supplies LVEF values absent from some narratives; some sections yield different interpretations or numeric LVEF values.

All reported feasibility indicators are **Boolean only** and do not disclose patient-level records, individual text or counts below threshold. They are engineering feasibility evidence, **not accepted labels, prevalence estimates, independent holdout certification or final-signature verification**. Disagreement between sections is not necessarily a clinical contradiction; it may be complementary information.

## Requested decisions (each requires an explicit response)

1. **Report content:** For the report-only QA audit, should the source text include *both* `ECHO_NOTE` and `ECHO_IMPRESSIONS`, preserved as separate labeled sections? Should impressions-only records not present in V1 be eligible for a subsequent independent screening pass?
2. **Eligible source/finality:** Which Epic/EIMS source records and status fields are admissible as the final signed report? How should amended reports or ambiguous revisions be identified? Adam confirmed the mapping of report sections, **not** final-signature/amendment semantics.
3. **Conflicting statements:** Should the clinical adjudicator inspect both sections when categorical or EF labels conflict, with the automated candidate masked until review? Is any precedence rule clinically defensible? Engineering currently uses *no section precedence*.
4. **Audit scope:** Is a **report-only label QA** sample permissible while the EIMS-FPK-to-DICOM linkage and clinical physical-exam identity remain unresolved? The proposal neither produces image-linked ground truth nor authorizes model training/scoring.
5. **Reader workflow:** Confirm strict prediction-blinded cardiologist review (current Excel path supports this); the existing browser approve/reject view displays proposed values. Confirm whether 20% second-read means 20% of all selected reports or 20% of reports allocated to human readers (the current code uses the latter).
6. **Population / split independence:** Who is authorized to attest that this 5,000-report exploratory population is independent of *all* relevant locked training, validation, test and external holdout populations? A preserved person-day pool is insufficient by itself to certify that.
7. **Section 5a separately:** Should the Epic/EIMS matching policy be reopened as an accession-first, exception-aware proposal instead of the signed but unverified minute-truncation interpretation? This would require separately approved identity criteria and the prescribed clinical 50-pair verification.

## Proposed guarded sequence

**Before authorization:** Keep `echo_wm_report_pool_20261211_v1` and all original/V1/V2/V3 analytic cohorts unchanged. Complete engineering-only, synthetic testing and read-only source-impact diagnostics.

**After explicit clinical sign-off of the report-only scope and source eligibility:** Develop and inspect a *new* create-only versioned report source. Preserve narrative and impressions separately, source provenance, reviewer masking, and original V1 for comparison. Re-check eligibility and all holdouts; preview read-only before an explicitly authorized write.

**After review protocol approval:** Select the authorized blind-review sample and audit readers. All uncertain/discordant label proposals require human review and cardiologist escalation as specified. Keep the reference-label and image-model scoring gates separate.

**Deferred:** DICOM study linkage, image adjudication, clinically accepted examination equivalence, full imaging model validation/scoring, and final cohort promotion.

## Request

Please record approval, conditions, or rejection for each decision above before the report-only clinical audit is launched. Engineering V2 source feasibility is established, but **clinical authorization is still pending**.
