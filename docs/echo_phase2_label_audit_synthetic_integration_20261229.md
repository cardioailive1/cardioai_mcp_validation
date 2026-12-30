# Echo Phase 2 — synthetic label-audit integration checkpoint
**Date:** 2026-12-29
**Status:** SYNTHETIC MAYO TESTS REPORTED PASSING (46 PASS, 1 OPTIONAL MRI SKIP), CLINICAL AUDIT NOT AUTHORIZED

## Completed in the validation fork

1. **New synthetic-only audit contract adapter:**
   \`echo_wm_training/echo_report_audit_contract.py\`.
   - Accepts an in-memory synthetic DataFrame with the saved exploratory
     source-report pool's field names and explicit synthetic-only markers.
   - Refuses normal patient identifiers, normal source FPKs, changed
     provenance status, duplicate person/source-record IDs, missing source
     text and unexpected study identity. Does not accept an engine or a
     clinical authorization override; does no BigQuery read or write.
   - Produces the existing \`annotation.label_audit\` manifest fields:
     \`study_id\` (opaque **synthetic report ID**, not DICOM study identity),
     \`report_text\`, the five wall-motion/territory/global binary
     parser results, and \`report_lvef\`.
   - Keeps the private synthetic source-ID crosswalk separate from the
     manifest. For live cases, a **separate, signed-authorized Mayo-only**
     adapter is required after report eligibility is accepted.
2. **Align Echo LVEF numeric-range handling:**
   \`annotation/auto_audit.py\` now reads \`LVEF 35-40%\` as midpoint
   \`37.5\`, per the Echo-specific rule sheet and existing Echo parser.
   MRI numeric range handling stays \`U\`. Conflicting Echo numbers
   remain \`U\`, not automatically averaged.
3. **Mandatory human handling for Echo uncertainty/contradiction:**
   \`annotation/label_audit.py\` marks parser-hedged or contradictory
   selected Echo source texts as \`mandatory_human_review\`.
   In \`--auto triage\`, no such report can be automatically settled
   merely because the two rule-based readers agree. This is separate
   from the Tier 2 clinical decision, which remains human-only.
4. **Rule sheet clarification:** \`annotation/LABEL_AUDIT.md\` and
   \`annotation.label_audit.rule_text\` now consistently distinguish
   Echo midpoint LVEF from MRI range \`U\`.
5. **Synthetic regression tests:**
   \`tests/test_echo_report_audit_contract.py\`. Covers source identity,
   provenance, cardinality, missing/duplicate records, label contracts,
   range handling, mandatory human review, and a synthetic Tier 0 ->
   blinded Excel -> Tier 2 review-page staging path.

## Mayo verification (source branch synced first)

    python -m pytest -q \
      tests/test_echo_report_audit_contract.py \
      tests/test_label_audit.py \
      tests/test_echo_wall_motion_audit_preflight.py \
      tests/test_wall_motion_audit_quota_screen.py

Test scripts use fake reports and temporary files only. **Do not** use a
real data manifest with \`python -m annotation.label_audit sample echo\`
or produce actual case sheets until the clinical leads explicitly
authorize the specific source, use case, readers and audit workflow.

## Still open — clinical or engineering approval

- **Report eligibility:** final signature/revision, admissible Epic/EIMS
  sources, interpretation of the source FPK vs a real examination and
  accepted report-only QA scope; pending Dr. Tamanna/Sampson.
- **Cardiologist blinding:** existing browser/Jupyter \`approve_reject\`
  page reveals proposed values, sometimes algorithm labels, and other
  readings. It is not strictly prediction-blinded. The blank-value
  \`adjudication_1.xlsx\` remains the currently safer option;
  confirm with clinical lead if a strict-blinded notebook UI is needed.
- **Second-reader denominator:** implementation uses 20% of *human-read*
  cases in triage, not automatically 20% of every selected audit case.
  Confirm the signed intended fraction before clinical assignments.
- **Automated passes:** source/report interpretation QA can compute PPV,
  NPV, Wilson CIs, agreement and audit FAIL/PASS only after human
  decisions; do not imply binary WMA audit validates all 17 severity
  segment scores, WMSI or physical DICOM-linked model predictions.
- **Holdouts/owner sign-off:** Echo original+V1–V3 protected; complete
  training/external holdout inventory still pending independent owners.
- **Privacy:** keep report text, source IDs, private lineage, review
  sheets and individual judgments inside the approved Mayo workspace.

## Gate
No model training/scoring, accepted clinical reference, real sampling
or reviewer assignment is enabled by these changes. Once tests pass,
the next engineering step is a **proposed, approval-gated Mayo-only live
adapter** plus reviewed authorization inputs, not cohort rebuilding.


## 2026-12-29 scoring safeguard addendum

A selected Echo report with parser-confirmed uncertainty or contradiction
must go to **the cardiologist**, not merely to a blinded data scientist:
\`annotation.label_audit.resolve\` now forces \`needs cardiologist\` for
all five wall-motion/territory/global categorical labels, even if a
data scientist enters a definite 0/1. It fails closed if a flagged case
was erroneously auto-settled. The scoring CSV reader converts the
\`mandatory_human_review\` marker back into a Boolean and rejects
pre-change Echo audit keys that lack the marker.

The synthetic tests explicitly exercise these safeguards and the
Jupyter-compatible review-page generation. No GitHub Actions workflow
or combined status was reported for the fork commit; the Mayo tests
below are **not yet executed**. A successful synthetic review-page
test is not clinical authorization or proof of actual patient data
eligibility.


## 2026-12-29 follow-up — tests and second-reader denominator

**User-reported Mayo test result:** The original synthetic-audit and
preflight test batch completed with **39 passed, 1 skipped**. The skipped
test name/reason is not yet established; run \`pytest -q -rs\` to inspect
it. Do not interpret one skip as a failure or as a passed test.

Additional **synthetic-only** check introduced after that test run:
\`echo_wm_training/echo_audit_reader_allocation_check.py\`, with
\`tests/test_echo_audit_reader_allocation_check.py\`. It validates:
- The selected and human-read populations are distinct in \`--auto triage\`.
- The existing sampler double-reads **20% of human-read reports**
  (rounded), not automatically 20% of the whole selected audit sample.
- \`--auto assist\` sends the whole sample to the human readers.
- An uncertain/contradictory Echo report cannot be silently settled,
  assigned no human reader, or evade the cardiologist gate.
- Second readers cannot be the same reader as the first.
- The Excel \`adjudication_1.xlsx\` route supports prediction-blinded
  clinical reading. The existing HTML/Notebook **approve-reject** route
  exposes suggested values, and is NOT strictly prediction-blinded.
- No patient identifiers or reviewer assignments are persisted by the
  synthetic allocation inspection.

Next Mayo test run after syncing current fork:

    python -m pytest -q -rs \
      tests/test_echo_audit_reader_allocation_check.py \
      tests/test_echo_report_audit_contract.py \
      tests/test_label_audit.py \
      tests/test_echo_wall_motion_audit_preflight.py \
      tests/test_wall_motion_audit_quota_screen.py

**No change** has been made to second-reader allocation policy: the
required denominator and whether the clinical lead approves the
value-revealing notebook interface remain clinical-review questions.
The new inspector is engineering-only and fails closed for non-synthetic
source identifiers. The clinical authorization and real audit launch
gates remain closed.


## 2026-12-29 latest Mayo test execution

User ran the expanded report-label audit and reader-allocation regression batch
in Mayo and reported **46 passed, 1 skipped**. The skipped test is
\`tests/test_label_audit.py::test_outline_qc_and_grading\`, whose optional
MRI image/outline dependencies include \`nibabel\` (pytest.importorskip at
line 182), plus \`torch\` and \`pydicom\`. This test is **not**
Echo report-text adjudication or the blinded review workflow.

No new \`nibabel\` installation is necessary to complete Echo
report-label QA. Only install optional MRI dependencies when running
the MRI outline evaluation and when supported in the Mayo environment.

**Engineering outcome:** Synthetic Echo source-pool manifest mapping,
independent auditor, score staging, reviewer allocation and mandatory
clinical escalation tests passed in the user-run batch. This is not
permission to use actual Mayo reports: final-report eligibility, approved
patient split inventory, clinician approval and notebook blinding choices
remain separate sign-off gates.
