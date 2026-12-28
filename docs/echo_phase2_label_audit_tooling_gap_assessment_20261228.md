# Echo report-label audit — existing tooling vs Phase 2 pool
**Assessment:** 2026-12-28
**Status:** ENGINEERING COMPATIBILITY REVIEW ONLY; CLINICAL AUTHORIZATION PENDING
**Files inspected:** `annotation/LABEL_AUDIT.md`, `annotation/tasks.yaml`,
`annotation/label_audit.py`, `annotation/auto_audit.py`,
`annotation/notebook_review.py`, `annotation/review_page.py`,
`echo_wm_training/labels.py`, `echo_wm_training/config.yaml`,
`echo_wm_training/wall_motion_audit_quota_screen.py`,
`echo_wm_training/echo_wm_exploratory_report_pool.py`,
`echo_wm_training/echo_wall_motion_audit_preflight.py`, and
`tests/test_label_audit.py`.

## Overall verdict
**Reuse**, not replacement. The repository already implements almost the
entire **report-only label QA** workflow. The 5,000-row source-report pool is
a feasible source candidate but **not** a ready-to-use, clinically approved
`label_audit sample echo` manifest. It must not be treated as the
DICOM-linked Phase 2 validation cohort.

## Interface comparison
| Current independent source pool | Existing audit requires | Decision |
|---|---|---|
| `echo_test_fpk` (source test record ID) | `study_id` unique ID | Use a clearly **source-record**-scoped opaque audit ID after identity and permitted-use review. Do not claim verified DICOM study identity. |
| `echo_report` | `report_text` | Map only in restricted Mayo workspace after report eligibility authorization. |
| `person_id`, `index_date`, `row_source_id` | Audit CLI does not require these | Retain in **private provenance only**; don't expose to blinded reviewer sheets. |
| Source text with no precomputed labels | `wma_any,terr_lad,terr_rca,terr_lcx,global_hypokinesis,report_lvef` | Generate with `labels.parse_report` using the configured `labels.unmentioned_normal=True`; never use accepted clinical references as the input. |
| `clinical_reference_status=UNVERIFIED`, `dicom_match_status=NOT_VERIFIED` | CLI cannot enforce source signoff itself | Create an external, fail-closed clinical-authorization and source-eligibility gate before invoking `sample`. |
| 5,000 distinct sampled reports and patient identities; protected V0/V1/V2/V3 overlap checks pass | `sample` silently drops duplicate `study_id` and blank text; it does not validate source provenance, sample population or independence | Validate cardinality, uniqueness, source origin, full text, final-report and external holdout decisions **before** manifest conversion. |
| Quota screen True for all five WMA endpoints, plus numeric-missing | Runtime sample: 300 random, 100 automatic-positive per label, 25 hard/label, 25 missing numeric, unique reports | Quota preflight demonstrates possibility, not final unique stratum denominators or clinical permission. Recheck post-selection. |

## Audit workflow already implemented
1. **Tier 0:** `annotation.label_audit sample echo --auto triage|assist`
runs independent `AutoAuditor("echo")`, records code-vs-auditor comparison
and produces evidence hints, all in Mayo. The auditor and parser are
**both rule-based**; their agreement is **not clinical truth**.
2. **Tier 1:** `sheet_ds1.xlsx`, `sheet_ds2.xlsx`, with `rules` tabs, are
blinded to the automatic labels. Triage sends disagreements/uncertainties/
hard cases plus a blinded 25% of auto-settled cases to people. The second
reader covers 20% of **human-read** rows in code, not necessarily 20% of
**all selected** reports; confirm the clinical lead's intended denominator.
3. **Tier 2:** `score echo` creates `adjudication_1.xlsx` (blank entry
sheet) and, with `approve_reject` enabled, `adjudication_1.html`;
`annotation.notebook_review.review(html_path)` is an `ipywidgets`
frontend to the same HTML payload and saves signed decisions.
It reuses the existing artifact schema; it is **not** another clinical
validation application.
4. **Metrics:** `score` reports PPV and NPV with Wilson CI lower
bounds, DS1-vs-DS2 kappa, agreement with cardiologist spot checks,
numeric stated-value matching/misses, tier-0 verification,
planted-error detection, pending decisions and error rows. Existing
pass requirements: PPV/NPV >=.95 with 95% CI lower >=.90; DS kappa >=.80;
DS vs cardiologist >=.90; numeric accuracy within 0.5 >=.98;
numeric missed fraction <=.05; tier-0 blind verify >=.98,
auto vs cardio spot >=.90, and planted-error rejection >=.80.
Do **not** interpret these enriched-sample PPV/NPV statistics as
image model sensitivity/specificity.

## Issues to resolve before real cases
- **Eligibility and consent:** The source pool was chosen by a broad
  TTE regex, not clinician-signed source list or a guaranteed final
  authenticated report with accepted revision semantics. Sampson and
  Dr. Tamanna were sent the authorization packet. No case sheets,
  clinical Tier-0 run or source-manifest write until permission.
- **Opaque ID scope:** `echo_test_fpk` is not a validated physical exam
  or DICOM study ID. Must explicitly distinguish source-text QA from
  examination-level validation, and preserve the FPK-to-audit-ID
  crosswalk privately.
- **Critical numeric mismatch:** `LABEL_AUDIT.md` echo rule and
  `rule_text("echo")` say LVEF **range midpoint**; the shared generic
  rule text says all ranges are U, and `AutoAuditor._value` returns U
  for an LVEF range. `parse_report` uses the **midpoint**. Decide one
  Echo-specific canonical policy, correct the automated auditor/instructions,
  and regression-test before triage. Do not silently downgrade this as
  acceptable disagreement.
- **Blinding risk:** The XLSX cardiologist adjudication sheet is an
  **unfilled** reading form; in contrast, the HTML and notebook
  approve/reject workflow use `_proposed`, which may show the
  **automatic label** and an additional list of alternative readings.
  The protocol also calls for blinded clinical adjudication. Clinical
  lead must explicitly approve value-revealing approve/reject mode, or
  require blinded value-entry in notebook/browser. Do not describe
  existing approve/reject UI as strictly prediction-blinded.
- **Reader allocation:** Code second-reads `20% * human-read`; the
  launch packet may mean `20% * all sampled`. Confirm denominator.
  Also verify the actual source report can be accessed by approved
  readers; no Mayo PHI export or external sheets.
- **Different parser policies in diagnostics:** The old
  `wall_motion_auto_label_crosscheck.py` uses
  `unmentioned_normal=False`, whereas the model/configured quota
  screen uses `True`. The actual audit must use the **model's
  frozen config**, record parser/version and explicitly present
  differences as a sensitivity analysis, not silently mix modes.
- **Metric coverage:** `annotation.tasks.yaml` audits the five binary
  WMA/territory/global flags plus `report_lvef`. It does **not**
  independently adjudicate all **17 segment severity scores**,
  numeric `wmsi`/`wmsi_stated`, EF method selection, DICOM clip view
  labels or any model predictions. These need separate clinical protocols
  if intended for training reference/Phase 2 WMSI scoring.
- **Incomplete human/audit checks:** `score` checks label cells
  are filled, but if numeric-value denominators are absent it can
  currently skip the numeric pass threshold. Verify nonempty
  evaluable numeric denominators and minimum audit allocation. Verify
  positive and negative denominators for each binary endpoint at runtime.
- **Holdouts:** Original/V1/V2/V3 disjoint from report pool passed;
  other patient-keyed tables and external training/holdout inventory
  remain to be owner-attested. This does not prevent an explicitly
  restricted report-only QA if signed but prevents unconditional
  independence claims.
- **Clinical/reference separation:** Signed Section 5d requires
  uncertain and contradictory wall-motion statements to be masked
  and adjudicated, not auto-relabelled. `EIMS_FPK -> DICOM` matching,
  source system time identity and actual imaging delivery are
  still pending; neither reviewer output nor parser/auditor agreement
  may become automatically accepted Phase 2 model reference.

## Safest implementation
1. **Now, synthetic-only:** Test an adapter accepting precisely the
   source-pool schema and producing only
   `study_id,report_text,wma_any,terr_lad,terr_rca,terr_lcx,
   global_hypokinesis,report_lvef`. Ensure no live source reads,
   persistent files, reviewer assignments, clinical scoring or
   patient identifier output; test ambiguous/contradictory and range
   cases, unique IDs, Unicode, missing text and source provenance.
2. **Now, pre-authorized engineering fixes:** Align LVEF midpoint
   rule/independent auditor; decide reviewer blinding denominator;
   add missing-denominator protections and explicit post-sample
   strata verification. Keep changes in fork with tests.
3. **After signed report-only scope/source/use authorization:**
   Load the existing 5k pool inside Mayo, re-run eligibility/holdout
   preflight, record code and config hash, create a **separate
   restricted audit manifest**, invoke the existing
   `annotation.label_audit sample echo` interface with `--auto`
   mode approved by the clinical lead. Do not overwrite any cohort.
4. **When reviewers are authorized:** Run the workbook or
   explicitly-approved browser/notebook workflow with true reader
   blinding, adjudicate every disagreement/U and 10% blinded spot
   check, complete sign-offs, and run `score echo`. Validate
   all statistical gates; a FAIL calls for a rule fix and *new seeded
   sample*, not re-use of the same evaluation cases.
5. **Later, separate authorization:** Assess admissibility of the
   adjudicated report-only QA against the Phase 2 reference
   selection requirements, before any cohort promotion or
   image-model scoring.

**No clinical cases have been sampled/adjudicated and no accepted labels
or model predictions are created by this assessment.**
