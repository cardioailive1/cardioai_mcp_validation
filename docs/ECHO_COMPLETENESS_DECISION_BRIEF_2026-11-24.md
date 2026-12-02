# Echo wall-motion validation — completeness decision brief

**As of:** 2026-11-24
**Purpose:** Sampson / clinical-advisor readiness decision before the next
validation or training step. This is a **decision request**, not a request to
silently loosen data-quality criteria or rebuild the locked cohort.

## Decision requested

The saved 1,500-patient external-validation cohort is clinically
purpose-specific. Should we **proceed to the next gated step with an
explicitly documented, model-specific completeness exception**, or are
there fields that must be remedied before progression?

Please identify which requirements are **hard gates** for this particular
echo/wall-motion model (especially clinical reference labels, matching
the source echo exam to imaging, and expert LVEF), which are contextual
covariates/metadata, and which can be documented as limitations. The
existing requirements remain unchanged pending explicit approval.

The cohort configuration currently defines:
- **27 elements**: 19 required, 8 optional.
- An **overall required-element data-completeness validation endpoint of
  95%** (`config/cohorts/echo.yaml` `endpoints.secondary`,
  `id: data_completeness`).
- **Element-specific expected completeness**, not universally 95%:
  90% for LVEDV and LVESV, 85% for LA diameter, 95% for
  height/weight/wall motion/image quality, and 90% for clinical
  indication.
- The index cohort and its excluded training subjects are a held-out
  validation reference: changes to `echo_analytic`, locked records or
  target requirements require a documented authorization and
  reproducible before/after audit.

## Findings established on the saved cohort

| Element or screen | Current / candidate result | Existing individual target | Interpretation |
|---|---:|---:|---|
| Overall baseline mean completeness across required fields | **71.3%** | Overall required-element endpoint: **95%** | Original completeness report, not recomputed after staging EIMS volumes |
| Expert LVEF | **100%** | 98% | Existing source extraction passed |
| LVEDV EIMS explicit-mL candidates | **964/1,500 (64.3%)** | 90% | Source candidate availability only; full before/after completeness was **suppressed** |
| LVESV EIMS preview | **955/1,500 (63.67%)** | 90% | Read-only before/after changed from 0% to 63.67%, confirming EIMS feasibility count |
| LA diameter in saved baseline | **0%** | 85% | Mayo source search found only ~39 numeric patient/index-days under recognized LA-dimension names; LA volume/index is **not** a drop-in replacement without clinical approval |
| Wall motion field | **12.8%** | 95% | Existing report-derived cohort element, distinct from `ref_wma` clinical wall-motion reference |
| Image quality | **18.8%** | 95% | Report-derived completeness remains poor |
| Clinical indication | **45.67%** | 90% | Report-derived completeness remains poor |
| Height | **93.87%** | 95% | Approximately 17 additional valid patient-days needed for target |
| Weight | **93.60%** | 95% | 21 additional valid patient-days needed for target |

**Important distinctions:** There are 1,404/1,500 (93.6%)
patient/index-days with exactly **one EIMS source test FPK**, but this
is **examination-identity feasibility, not volume completeness**.
Some of those days may also have an Epic TTE. The separately
reported 964/955 EIMS measurement candidates are what matter for
volume completeness. Do not infer the suppressed LVEDV before/after
count from the candidate figures or other releases.

The configured 90% LV volume target is 1,350/1,500. Under current
recognized EIMS result names and provisional method rules, even
resolving all 96 days without one EIMS source test would not reach
that threshold. This does **not** establish absence of all other
potentially valid Mayo volume results.

## Implementation and extraction strategy

**Implemented on `validation/echo-wm-mcp`, NOT promoted into the
production `echo_analytic` extraction:**

- `echo_wm_training/eims_first_extractor.py` stages EIMS
  `FACT_ECHO_RESULTS` LVEDV/LVESV values.
- EIMS source `ROW_SOURCE_ID=12315` is verified on both test and
  result; the measurement must belong to the **same**
  `ECHO_TEST_FPK`, be within the existing numeric range, and have
  **explicit mL** unit metadata.
- One EIMS source examination per index-day is required. Multiple EIMS
  tests are withheld. Any additional same-day Epic/source exam is
  flagged for clinical examination-selection review.
- The biplane > 3D > single-plane preference is a **provisional
  sensitivity scenario**, **not an approved clinical preference**.
  Conflicting preferred-tier values are withheld rather than averaged
  or silently replaced.
- The original 27-element completeness report was re-evaluated in
  memory. LVESV increased to 63.67%; LVEDV results were appropriately
  disclosure-suppressed; all other fields were unchanged.
- No clinical source data, saved cohort, reference values, locked
  validation population, or thresholds were modified.
- Synthetic regression tests are present. The read-only Mayo cohort
  preview completed; a specific test-suite pass for the latest
  EIMS-first integration has **not** been confirmed in this record.

**Height/weight follow-up is complete for the tested Epic sources:**
For 2019–2023 (600 original patient/index-days), baseline missing
height/weight counts were 41 and 38. Both an exact
`FACT_ECHO_TEST.ENCOUNTER_NUMBER` =
`FACT_FLOWSHEETS.ENCOUNTER_NBR` check and a separate-encounter
direct-measurement search within the ORIGINAL height [-1095,+30]
and weight [-90,+30] date windows found **zero additional numeric
candidates among baseline-missing rows**. The current OMOP extraction
should remain. This does not prove the source data is absent from
every system.

A separate EIMS-exam-keyed `ECHO_NOTE` availability/keyword-cue audit
is committed as `echo_wm_training/eims_note_gap_audit.py`, but
**has not yet been run in MCP**, and keyword cues are **not**
validated clinical wall-motion/quality/indication labels.
Do not claim that this report extraction problem has been solved.

## Model-specific questions for Sampson and clinical advisor

1. **What are the next-stage prerequisites?** Does moving to the next
   phase depend on the global 95% endpoint, each configured
   per-element target, or confirmed availability of a *smaller set*
   of clinically essential validation/reference labels?
2. **Which labels/fields are indispensable?** Please distinguish
   expert LVEF; the independently derived `ref_wma`, territory
   references and WMSI; patient covariates; and report-derived
   wall_motion/image_quality/clinical_indication. The 12.8%
   `wall_motion` cohort field must **not** be misread as an
   evaluation of independent `ref_wma` availability.
3. **Is an explicit exception acceptable?** If so, specify the
   *exact* element(s), a justified threshold or waiver,
   affected endpoint(s), scope/dates, a waiver owner, and required
   limitations/sensitivity analysis. Do **not** globally change
   95% or silently demote required fields.
4. **Clinical selection sign-off:** Is EIMS accepted as the
   preferred source for the relevant index echocardiogram?
   Which LV volume method should be preferred; what happens with
   same-day Epic+EIMS echo exams and conflicting methods? Is LA
   diameter required, or can another clinically appropriate LA
   feature be separately approved with revised endpoint definition?
5. **Guardrails:** Confirm the validation cohort remains
   excluded from wall-motion model training and that clinical
   references and model outputs are matched to the same exam.
   Decide whether the next action is to authorize a controlled
   cohort integration/rebuild, continue label-specific source
   work, or proceed with a documented limitation.

## Files and repeatability

- Main study definition and targets:
  `config/cohorts/echo.yaml` and `config/study.yaml`
- EIMS staged extraction and synthetic tests:
  `echo_wm_training/eims_first_extractor.py`;
  `tests/test_echo_eims_first_extractor.py`
- EIMS source eligibility and source-system provenance:
  `echo_wm_training/eims_volume_eligibility.py`;
  `echo_wm_training/source_system_bridge.py`
- Read-only gap audits:
  `echo_wm_training/epic_flowsheet_feasibility.py`,
  `echo_wm_training/flowsheet_nearby_vitals.py`,
  `echo_wm_training/eims_note_gap_audit.py`
- Detailed query/reproduction steps: `RUNBOOK_ECHO_WM.md`
- Prior Mayo consultation and clinical questions:
  `docs/ECHO_EF_CLINICAL_REVIEW.md`

Clinical data and patient-level candidate frames remain in the Mayo
Cloud PC. Only separately reviewed, disclosure-safe aggregates may
be shared outside Mayo; avoid combining suppressed reports in a way
that reveals protected small cells.

**Status:** Code staged; Mayo read-only feasibility runs completed;
decision and clinical sign-off **pending**. No configuration thresholds
or production cohort mutation authorized yet.


## Sampson review received 2026-12-02 — clinical gate decision, not signature

Sampson agrees **in principle** to proceed with explicit, clinically
signed **model-specific exceptions**. The overall 95% completeness
figure is a **secondary endpoint, not a hard gate on the EF primary
analysis**. Do not lower the global requirement or silently change
individual required/optional flags before documented sign-off.

**Hard gates before validation scoring:**
- Expert LVEF (100%) and age/sex (100%): current evidence passes;
  EF reference must still correspond to the images actually scored.
- Exact clinical examination identity: reference and model DICOM
  images must represent the same examination. The single-EIMS-source-test
  constraint is an interim safeguard; multiple EIMS and competing
  Epic/EIMS same-day exams must be counted/excluded and governed
  by the signed clinical selection rule.
- **ref_wma, ref_terr_lad, ref_terr_rca, ref_terr_lcx and
  ref_global_hypokinesis** must have *validated*, matched reference
  labels and adequate positive/negative sample sizes for their
  sensitivity and specificity endpoints; WMSI is also scored.
  This is **different from** the report-derived 12.8%
  wall_motion element.
- The 1,500-patient validation cohort remains excluded from
  wall-motion training; reference, source test and DICOM exam identity
  must be confirmed per exam.

**Supporting / proposed exceptions, pending signed clinical approval:**
- EIMS LVEDV/LVESV (~64% candidates) are descriptive for the EF
  primary endpoints; chamber-size kappa may be reported on its
  evaluable volume+BSA subset only.
- Height/weight/BMI: document observed completeness and limits;
  keep date windows unchanged.
- Image quality and clinical indication: propose moving to optional
  covariates/subgroups, assessed where present.
- LA diameter: propose optional or a clinically authorized
  LA volume-index replacement under a revised definition.
- Report-derived wall_motion: propose retiring its required
  status or sourcing consistently from validated ref_wma.

**Approved pathway after clinical signature:**
1. Complete aggregate wall-motion clinical-reference availability and
   exact-exam identity review; assess evaluable positive/negative
   denominators and power. If references are insufficient, plan
   physician readings instead of treating a missing endpoint
   reference as an allowable exception.
2. Sign off on EIMS index-exam selection, biplane > 3D >
   single-plane (or approved alternative), conflicting-tier
   withholding, and handling of same-day Epic + EIMS exams.
3. Only then authorize controlled EIMS source integration,
   documented before/after completeness audit, re-lock cohort,
   and perform validation scoring.

### Newly identified reference readiness blockers in repository

- config/modality_tables.yaml currently contains
  **echo_wm.enabled: false**. Hence the standard CohortBuilder
  extractor currently yields NULL for ref_* fields instead of
  using echo_wm_reference, whether or not the underlying table
  has ever been built. A null saved reference therefore
  cannot establish source scarcity.
- echo_wm_training.mcp_echo.reference_table builds
  **report-parser-derived candidates** containing person_id,
  study_uid, study_datetime and labels. It does **not** include
  FACT_ECHO_TEST.ECHO_TEST_FPK; a same-day join is **not**
  verified same-examination linkage or clinical adjudication.
- scripts/sample_size_report.py presently includes EF
  correlation/MAE/category agreement and chamber-size endpoints
  for echo, **not wall-motion sensitivity/specificity endpoints**.
  These have phase1: null, so valid power estimates need
  measured per-endpoint positive/negative denominators and
  clinically defensible true-performance assumptions before
  they can be computed.

A new **read-only** diagnostic,
echo_wm_training/wall_motion_gate_readiness.py, separately counts
(1) reference values already present on the saved analytic
cohort, and (2) *if it exists*, uniquely dated,
unhedged source report-derived candidates in echo_wm_reference.
It checks source-table metadata first. All source counts are
explicitly NOT validated reference availability, and the
status always says exact EIMS/DICOM identity and clinical
adjudication are NOT_VERIFIED. Missing or inaccessible source
tables are reported as such, not as zero clinical references.

**Run only in Mayo Cloud PC; do not export patient rows:**

\`\`\`bash
git pull --ff-only
python -m pytest -q tests/test_echo_wall_motion_gate_readiness.py
\`\`\`

Fresh IPython:

\`\`\`python
from cardioai_mcp.config import load_study
from cardioai_mcp.engine import make_engine
from echo_wm_training.wall_motion_gate_readiness import (
    run_wall_motion_gate_readiness,
)

study = load_study()
eng = make_engine("bigquery", study)
saved_refs, source_state, source_candidates = run_wall_motion_gate_readiness(
    eng, study
)
print("CURRENT SAVED REFERENCE COVERAGE")
print(saved_refs.to_string(index=False))
print("REPORT-DERIVED SOURCE STATUS (NOT CLINICAL VALIDATION)")
print(source_state.to_string(index=False))
if not source_candidates.empty:
    print("UNVERIFIED SOURCE REPORT REFERENCE CANDIDATES")
    print(source_candidates.to_string(index=False))
\`\`\`

The script and synthetic tests have **not** been run on Mayo
data yet. Do not turn on the reference modality, rebuild
the cohort, reinterpret missing reference values as zero,
or claim any wall-motion endpoint is statistically powered
until the actual clinical labels and same-exam DICOM linkage
have been verified and the approval is signed.


## 2026-12-02 executed wall-motion gate audit (MCP Cloud PC)

The user ran `run_wall_motion_gate_readiness` against the
saved 1,500 patient/index-day cohort. Display-safe outputs:

| Read-only check | Outcome |
| --- | --- |
| `cohort_days` | 1,500 |
| Saved `ref_wma` | 0 |
| Saved `ref_terr_lad`, `ref_terr_rca`, `ref_terr_lcx` | 0 each |
| Saved `ref_global_hypokinesis`, `ref_wmsi` | 0 each |
| Saved normal and abnormal `ref_wma` | 0 each |
| Expected `{work}.echo_wm_reference` | `TABLE_NOT_FOUND` |
| EIMS-to-source and reference-to-DICOM identity; clinical adjudication | `NOT_VERIFIED` |

**Interpretation:** The Phase 2 echo analytic has no populated wall-motion
reference labels, and the separate report-parser reference table does not
exist. These facts *do not establish that Mayo lacks clinical WMA
information*. The optional `echo_wm` modality is currently disabled, so
the standard builder falls back to null `ref_*` fields. No change to
clinical data or cohort tables was performed.

**Correct next, read-only step:** Run the existing
`echo_wm_training.eims_note_gap_audit.run_eims_note_gap_audit(eng, study)`
to quantify same-EIMS-exam `ECHO_NOTE` availability and narrative cues
without exposing report text. This tests *candidate source feasibility*
only, **not clinically accepted ref_wma, territory labels, or exam-to-image
identity**. Even if cues are abundant, they cannot be promoted to
independent clinical references without the signed reference/annotation
protocol, required adjudication, and validated match to the model's DICOM
examination. If EIMS notes are sparse, evaluate whether a clinically
approved, independently read sample of the actual echo images is
necessary.

The `scripts/sample_size_report.py` echo plan cannot establish WMA
power: all wall-motion endpoint `phase1` assumptions are null and the
report omits wall-motion endpoint denominators. After clinically validated
per-exam WMA reference availability is known, obtain separately the
evaluable abnormal/normal denominators for WMA and each LAD/RCA/LCx/global
endpoint (not just total patient-days), then re-estimate power with
clinical sign-off. Do not score wall motion before the gate passes.


### Clarification and non-mutating follow-up (2026-12-02)

The current 1,500 index-day \`echo_analytic\` was **deliberately not
rebuilt after the successful EIMS LV volume feasibility work**.
Its unpopulated \`ref_*\` fields are also expected with
\`echo_wm.enabled: false\`. The absence of the work-table
\`echo_wm_reference\` is a missing build artifact, not evidence that
Mayo has no corresponding source measurements. **Do not present
the current saved \`ref_*\` nulls as a failure of source coverage**.

The next investigation is intentionally **upstream of the cohort
builder**, yet remains limited to *the existing held-out cohort's
index dates* for meaningful feasibility counts:

1. \`echo_wm_training/eims_note_gap_audit.py\` checks whether
   \`FACT_ECHO_TEST.ECHO_NOTE\` is populated on exactly one EIMS
   source test and whether its text has broad WMA/quality/indication
   cues; no note text is exported.
2. New \`echo_wm_training/eims_structured_wm_audit.py\`
   checks \`FACT_ECHO_RESULTS\` on that test's **exact FPK**,
   with EIMS \`ROW_SOURCE_ID=12315\` on BOTH fact tables,
   using the DIM result-type names to identify possible
   numeric WMSI, nonindex wall-motion, and segmental
   results. It returns dictionary metadata (names and descriptions,
   without patient counts or values) and a single, mutually exclusive,
   suppression-guarded source-coverage partition.
3. Both are evidence of *potential source availability only*.
   No existing DICOM accession/study correspondence is certified
   merely by using \`ECHO_TEST_FPK\`, and no report parser output
   is presumed clinically independent or adjudicated.
4. These two queries and synthetic tests are committed for MCP execution
   with instructions in \`RUNBOOK_ECHO_WM.md\`, but source-level
   audit results **are not yet available**. Cohort columns, thresholds,
   EIMS source-integration status and locks remain unchanged.

If these source audits find plausible WMA information, the next
gate is clinical review of which actual label types are sufficient
for the WMA, territory and global-hypokinesis endpoints and how
they are linked to model DICOM exams, with positive/negative
denominators for power planning. If source reports and structured
results do not yield clinically acceptable references, an approved
cardiologist-reading workflow will be necessary. Clinical sign-off
remains pending.


### Source audit results and disclosure-safe next iteration (2026-12-02)

The first EIMS same-test source audit executed against the locked
1,500-index-day cohort. Both the ECHO_NOTE source-availability report
and the six-bin structured WMA report were **entirely suppressed**
under cumulative/primary small-cell precautions, so they cannot
yet quantify candidate coverage. No hidden count should be
interpreted as zero.

The nonpatient result-type dictionary query yielded eight names:
three systolic regional wall-motion **timing** results (not regional
WMA grades); \`LV_WMS_index_2D\`,
\`LV_WMS_index_at_last_stage_2D_STR_RES\`,
\`MC CV WALL MOTION SCORE INDEX\`,
\`MC CV WMSI AT PEAK STRESS\`, and
\`MC CV WMSI AT REST\`. These offer possible WMSI source
features; they do not demonstrate territory,
global-hypokinesis, or clinically independently adjudicated
binary WMA labels.

**Privacy-preserving next check** (read-only, newly staged):
both EIMS source audit functions now accept
\`report_style="compact"\`. The note audit emits only
the count of index-days with an eligible single-EIMS-FPK
\`ECHO_NOTE\` versus its complement. The structured audit
emits only index-days with plausible generic/at-rest **numeric**
WMSI (range 1–4, excluding peak/last-stage stress results)
attached to a unique EIMS FPK versus its complement.
The code internally validates the detailed partitions
but will not disclose them. Primary/complementary small cells
still suppress the entire compact view. Newly staged
synthetic tests and run instructions are in
\`RUNBOOK_ECHO_WM.md\`. No new source results or test passes
are claimed until the user executes them in MCP.

Even a high source WMSI rate does not close the
\`ref_wma\`/territory/global-hypokinesis hard gate:
we still require a signed clinical reference definition,
adjudication protocol, exact mapping to the DICOM
examination, class-specific evaluable counts and power
assessment. The source audit has not altered cohort
construction, reference tables, requirements or validation
cohort lock.


### Executed compact EIMS WMSI source audit (2026-12-02)

The Mayo Cloud PC BigQuery query was corrected to propagate
\`result_label\` into \`candidate_rows\`; it then successfully
returned the following suppression-reviewed broad aggregate:

- Saved cohort index-days: **1,500**
- Index-days with exactly one EIMS source-test FPK and an explicit
  numeric (1–4) **rest/generic** WMSI result: **341 / 1,500
  (22.73%)**
- Other index-days without a qualifying uniquely linked
  rest/generic WMSI result under this query: **1,159 / 1,500
  (77.27%)**

These are **source-level feasibility categories**, not populated
\`echo_analytic.ref_wma\`, not a physician-adjudicated abnormal WMA
reference, and not a confirmed DICOM matching rate. They do not
establish absence of WMA data among the 1,159 non-qualifying days.
The earlier DIM dictionary search surfaced eight WMA-related
result-type names, principally WMSI and regional wall-motion
*timing*, not verified segmental clinical labels. WMSI alone
does not yield validated LAD/RCA/LCx territory labels.

**Next upstream check:** run the compact
\`run_eims_note_gap_audit(eng, study, report_style="compact")\` to
measure narrative report availability from the unique EIMS
source examination. Report text or keyword presence is not
a clinical reference; later clinical approval and exact image
identity matching remain mandatory. Do not modify or rebuild
the saved \`echo_analytic\` yet.


### Executed compact EIMS ECHO_NOTE source audit (2026-12-02)

The Mayo Cloud PC compact audit \`run_eims_note_gap_audit(...,
report_style="compact")\` successfully returned:

- Saved cohort: **1,500** index-days
- Exactly-one-EIMS-source-test FPK with populated
  \`FACT_ECHO_TEST.ECHO_NOTE\`: **180/1,500 (12.00%)**
- Other days without a qualifying uniquely linked EIMS source
  note: **1,320/1,500 (88.00%)**

Together with the previously executed same-cohort resting/generic
structured EIMS WMSI source audit (**341/1,500, 22.73%**),
the union of these two **potential source channels** is bounded
between 341 and 521 index-days (22.73–34.73%). The
actual overlap has **not** been measured and the lower/upper
bounds are arithmetic, not observed combined coverage.

**Scope restrictions:** This is not total echo-note availability
across all Mayo source systems. In particular, Epic or other
source notes on the same date must not be silently assigned
to an EIMS examination; Mayo has confirmed that separate
echo exams can occur on one day. These reports are not
clinically adjudicated reference labels and WMSI is not
equivalent to territory/global-hypokinesis labels.

**Decision implication:** Do not infer wall-motion endpoint
feasibility or power from the two candidate source counts.
Provide these documented findings to clinical lead Sampson
and seek a definitive reference-reading/mapping plan:
confirm any additional authoritative and exam-linked
narrative/structured source, adjudication protocol, matching
to model DICOM studies, acceptable target sample sizes by
normal/abnormal and regional class, and whether additional
cardiologist reading is required. This is upstream investigation
only. \`echo_analytic\`, cohort builder, acceptance targets,
locked cohort and validation scoring remain unchanged.


### 2026-12-02 nonimage Step 2 preparation while echo DICOM delivery is pending

The study team expects additional Mayo image data for the echo models;
a mismatch between available structured source records and
image-derived references is **a hypothesis, not yet an established
cause**. The saved analytic cohort still has NOT been rebuilt,
and its existing \`ref_*\` nulls are not source-coverage evidence.

To avoid blocking unrelated validation engineering, a separate,
read-only \`echo_wm_training/phase2_stage2_preflight.py\`
has been staged on the fork. Its sole purpose is to prepare
a strict **in-memory EIMS-first cohort volume what-if** and
a nonimage readiness checklist. It:
- requires an EIMS-only, single-FPK source exam (for now);
  withholds same-day Epic+EIMS and other ambiguous exams;
- keeps pre-existing cohort LV volumes untouched, even if an
  EIMS candidate disagrees;
- checks saved index-day cardinality, numeric expert EF,
  adult age and sex as status-only checks;
- compares original 27-element completeness without writing
  a cohort table or changing requirements;
- marks signed model-specific EIMS selection/exception policy,
  matching to actual DICOM studies, adjudicated WMA/territory
  references and scoring authorization as explicitly **PENDING**.

An echo-specific execution guide with the synthetic test
command and fresh Cloud PC IPython snippet is committed as
\`docs/ECHO_PHASE2_STAGE2_PREPARATION.md\`. These newly
committed tests and code have **not** been run against Mayo
yet; do not claim an approved or completed rebuild, a signed
clinical exception, or a scored endpoint. Post-delivery
exam matching and clinical sign-off remain hard gates.
