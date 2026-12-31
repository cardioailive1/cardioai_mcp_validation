# Decision brief — Echo Phase 2 report-label audit: NOTE + IMPRESSIONS

**Prepared:** December 30, 2026
**For:** Sampson and Dr. Tamanna (clinical review)
**Author:** Echo Phase 2 engineering
**Decision requested:** Whether to authorize a separately versioned report-only interpretation-QA source and subsequent blinded adjudication, **not** image-model evaluation.

## Executive decision summary — engineering verification complete

**Mayo regression:** **71 passed, 1 skipped, 0 failed** after the missing-impressions normalization fix. The skip is an optional MRI outline test requiring `nibabel`, not an Echo report-label audit dependency. **This verifies synthetic engineering behavior, not clinical source eligibility or authorization.**

**Mayo read-only source preview:** all 5,000 saved source records reconciled exactly; original patient-days and source pool preserved; random-300, masked-positive, hard-case, masked-negative and missing-LVEF top-up feasibility signals met their configured engineering screens. Clinical final signature, physical-examination equivalence, independence from all external holdouts, and permission for reviewer assignments are **not yet verified/approved**.

**Recommendation for a *conditional report-only QA decision*:** Approve `ECHO_NOTE` + `ECHO_IMPRESSIONS` as separately labeled candidate evidence for an independent **report-text interpretation audit**, with disagreements masked for clinical review. This is **not** a request to approve any model scores, DICOM identity, or clinically accepted labels.

**Stage A (decision now):** Confirm the permitted report content, scope and reader protocol. The proposed report-only V2 is a *new version of the independent audit source*, not the analytical cohort V2; preserve all existing objects.

**Stage B (separate release):** Once source-system final-report eligibility, full holdout independence, named reviewers and restricted storage are attested, explicitly authorize create-only V2 source materialization and then sampled-case assignment. Do not infer Stage B approval from Stage A or from 71 passing tests.

**Requested response format:** `APPROVE`, `APPROVE WITH CONDITIONS`, or `DO NOT APPROVE` for each domain below, with signer, date, scope and conditions:

| Decision domain | Proposed path | Signer / authority | Status |
|---|---|---|---|
| Report sections + QA-only scope | Use both ECHO_NOTE and ECHO_IMPRESSIONS, preserving section boundaries; no image-linked claims | Dr. Tamanna / Sampson | **PENDING** |
| Disputed categorical/LVEF results | Mask automated conflicts, require blinded clinical resolution; no precedence assumed | Dr. Tamanna | **PENDING** |
| Reviewer methodology | Use prediction-blinded Excel by default; define DS second-reader denominator and 10% cardiologist spot-check | Sampson / Dr. Tamanna | **PENDING** |
| Final signed/amended report eligibility | Identify permitted Epic/EIMS statuses, amendment and duplicate handling | Mayo source owner + clinical lead | **PENDING** |
| Full training/validation/test/holdout separation | Explicitly attest all relevant holdouts and ownership before real sampling | Mayo study/data owners | **PENDING** |
| Create-only source V2 and human case launch | Distinct approvals after the above gates, protected storage and reader access | Authorized clinical/study lead | **NOT AUTHORIZED** |
| Accession-based clinical exam and DICOM identity | Separate Section 5a revision and 50-pair verification after Mayo image mapping correction | Sampson + clinical reviewers + IT | **DEFERRED** |

## Why the source representation should be revised

Adam's discussion with IT established that contemporary Echo report content can be split between `FACT_ECHO_TEST.ECHO_NOTE` (clinical narrative) and `ECHO_IMPRESSIONS` (interpretation/impressions). Those sections can contain distinct, complementary findings. Epic receives only a selected set of EIMS measurements, and Mayo's current DICOM accession linkage is not yet verified. The physical-exam matching timestamp interpretation from the earlier signed protocol was **not confirmed** by IT.

The existing independent engineering report pool
`echo_wm_report_pool_20261211_v1` contains 5,000 reports derived from
`ECHO_NOTE` only. No approved case-level clinical references were created. The prior narrative-only source pool and analytical original/V1–V3 remain unchanged.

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
