# Echo Phase 2: versioned EIMS cohort (MCP only)

This workflow prepares a separately versioned Echo Phase 2 cohort from the **existing saved** `echo_analytic` table. It does not rerun sampling, replace the original table, modify the 27-element deck, or start validation scoring. The signed clinical policy is a prerequisite for writing the new table.

## Read-only preview

Run the following **inside the Mayo Cloud PC** after pulling `validation/echo-wm-mcp`:

```python
from cardioai_mcp.config import load_study
from cardioai_mcp.engine import make_engine
from echo_wm_training.phase2_versioned_cohort import preview_versioned_echo_cohort

study = load_study()
eng = make_engine("bigquery", study)
preview = preview_versioned_echo_cohort(eng, study)

# Disclosure-suppressed aggregates only. Check cumulative disclosure
# requirements before sharing beyond the MCP workspace.
print(preview.safe_completeness.to_string(index=False))
print(preview.safe_exam_policy.to_string(index=False))
print(preview.readiness.to_string(index=False))
```

The preview validates the 1,500-row cohort identity and the non-image readiness checks. It uses the already tested conservative selection: only a single EIMS source TTE with no other same-day source TTE is eligible. Candidates requiring exam review and multiple EIMS tests remain withheld. Only missing LVEDV/LVESV values may be filled; **saved nonnull measurements always win**.

The resulting `preview.version`, `preview.baseline`, `preview.allowed_overlay`, and `preview.private_completeness` contain patient-level or detailed confidential information. Never print, export, commit, or share them outside MCP. Only disclosure-controlled aggregates are suitable for review under MCP policy.

## EIMS candidate/exclusion diagnostic (read-only)

The completeness preview can show `SUPPRESSED` for both LVEDV/LVESV when only a few candidate fills are permitted. **Suppressed does not mean zero improvement.** The preview now includes a diagnostic separating all EIMS numeric candidates from the conservative same-day-source exclusion and from previously saved values.

After re-running the **read-only preview above**, inside MCP:

```python
diagnostics = preview.eims_diagnostics

# Suitable for consideration outside MCP only after privacy review.
print(diagnostics.safe_funnel.to_string(index=False))
```

The safe funnel includes one row each for LVEDV and LVESV, with five **mutually exclusive** patient-day categories:

- `no_numeric_candidate`: no staged explicit-mL EIMS numeric candidate.
- `other_source_review_missing`: a numeric EIMS candidate was withheld because another same-day source TTE exists, and the saved value is missing.
- `other_source_review_saved`: same source conflict, but a saved value exists.
- `eligible_candidate_saved`: single-EIMS-only numeric candidate, but a previously saved measurement takes precedence.
- `new_fills`: single-EIMS-only candidate would fill a missing saved value.

The categories sum to the original cohort size separately for each metric. If **any** category or its complement falls below the configured small-cell threshold, **all** categories in that metric's safe row are suppressed. `DISCLOSURE_REVIEW` indicates that each displayed individual and complementary count passes this local screen; it does **not** replace MCP's cumulative disclosure review.

For an **MCP-only internal investigation**, the additional exact-count aggregates are available:

```python
# PRIVATE: do not screenshot, paste into chat, send outside MCP,
# or save these diagnostic tables to shared reports.
private_funnel = diagnostics.private_funnel
private_exam_status = diagnostics.private_exam_status
private_method_status = diagnostics.private_method_status

# Inspect these ONLY within the approved private MCP workspace.
# private_funnel covers raw availability, policy exclusions,
# preserved measurements, actual fills and remaining missingness.
# private_exam_status separates the five examination dispositions.
# private_method_status distinguishes no explicit mL, method conflicts,
# and other method-screening statuses.
```

The private aggregates can show whether a missing improvement is mainly caused by **no numeric candidate**, **same-day source conflicts**, or **previously saved measurements**. These exact counts can include small cells; do not share the private frames or derived small differences. In particular, do not publish exact totals, unsuppressed percentages, or a combination of separately masked subtotals.

This step never writes to BigQuery or authorizes an alternative source selection policy. Clinical approval, EIMS FPK-to-DICOM crosswalk, reference adjudication, and any validation scoring remain separate prerequisites.

## EIMS-to-other-source examination identity investigation (read-only)

When `Withheld by source policy` dominates missing LV volume candidates, investigate whether the EIMS source TTE and another conventional TTE are separate physical examinations or two representations of one examination. **Do not treat patient/index date or a close timestamp alone as examination identity.**

After updating `validation/echo-wm-mcp`, run inside MCP:

```python
from cardioai_mcp.config import load_study
from cardioai_mcp.engine import make_engine
from echo_wm_training.eims_exam_identity_diagnostic import (
    run_eims_exam_identity_diagnostic,
)

study = load_study()
eng = make_engine("bigquery", study)
identity = run_eims_exam_identity_diagnostic(eng, study)

# Broad, three-group output (recommended).
# Still requires cumulative MCP disclosure review.
print(identity.safe_clinical_exam_summary.to_string(index=False))
print(identity.safe_clinical_volume_impact.to_string(index=False))

# Seven-category output remains available but is often fully suppressed:
# identity.safe_exam_summary
# identity.safe_volume_impact
```

This runner reads the saved cohort, reuses the EIMS-first staged candidates, and retrieves the original `FACT_ECHO_TEST` conventional-TTE `ECHO_TEST_FPK`, `ACCESSION_NUMBER`, `ORDER_PROC_ID`, `ECHO_PERFORMED_DTM`, and `ROW_SOURCE_ID`. The source join uses test FPK, not patient and date as an examination crosswalk.

The mutually exclusive **one-per-patient-day** identity classes are:

- `shared_identifier_close_time_candidate`: shared exact accession or order, no populated identifier contradictions, and recorded timestamps within 60 seconds. This is **provisional**, not proof of one exam.
- `shared_identifier_time_review`: shared exact accession or order but a missing or more distant timestamp. Clinical review required.
- `conflicting_identifiers`: some identifiers match but another populated identifier differs. Withheld.
- `distinct_identifier_evidence`: populated accession and/or order identifiers differ without a match. Suggests separate examinations, not definitive proof.
- `insufficient_identity_evidence`: no usable agreeing or disagreeing identifier evidence, even if timestamps are close.
- `multiple_other_source_tests`: more than one other-source TTE on that day; matching one does not resolve the competing records.
- `unknown_other_source`: missing source provenance for the comparison record.

The volume-impact summary splits **existing missing saved LVEDV/LVESV with numeric staged candidates withheld by the current policy** across these same classifications. These are *potential review opportunities*, **not approved recoverable measurements**. No values are promoted or written by this diagnostic.

### Three-group clinical evidence summary

The recommended read-only output rolls up the seven statuses into **three mutually exclusive patient-day groups**:

| Clinical group | Included source-status classifications | Interpretation |
|---|---|---|
| `potential_same_examination` | `shared_identifier_close_time_candidate`, `shared_identifier_time_review` | Shared accession/order with no populated identifier contradiction, still unverified |
| `evidence_of_separate_examinations` | `conflicting_identifiers`, `distinct_identifier_evidence` | Contrary identifier evidence, not definitive proof of two actual studies |
| `unresolved_examination_identity` | `insufficient_identity_evidence`, `multiple_other_source_tests`, `unknown_other_source` | Missing or competing evidence; continue withholding |

The three `private_clinical_exam_summary` groups partition *only the same-day EIMS-plus-other-source review days*, not the entire 1,500-patient Echo cohort. The `private_clinical_volume_impact` counts describe only staged numeric LVEDV/LVESV candidates that would fill **currently missing** saved values but are withheld by policy. Those counts are not an estimate of automatically recoverable results.

The outward-facing `safe_clinical_exam_summary` suppresses all three clinical-group counts if **any group or its complement** is below the configured `small_cell` threshold. `safe_clinical_volume_impact` has a stricter, separate release screen: the examination groups must be safe, and both metrics' affected and unaffected counts within **every** group must be disclosure-safe; tiny differences between the metric totals also suppress the entire volume table. This means the examination groups can sometimes be shown even while the volume-impact table remains suppressed.

If suppressed, **do not** print, reconstruct, round-trip, or externally share exact counts using the private tables. `DISCLOSURE_REVIEW_REQUIRED` is a reminder that a local small-cell screen passed, **not approval to disclose**. Previously released tables must be considered together under MCP's cumulative-disclosure policy. There is no cohort write, policy change, reference lock or automatic examination matching.



Within the restricted MCP workspace, the private tables are accessible for authorized review without exporting them:

```python
# PRIVATE: patient identifiers, test FPKs, accession/order IDs, timestamps,
# source identifiers and sensitive exact counts. Keep inside MCP.
private_cases = identity.private_cases
private_pairs = identity.private_pairs
private_exam_counts = identity.private_exam_summary
private_volume_counts = identity.private_volume_impact
private_clinical_exam = identity.private_clinical_exam_summary
private_clinical_volume = identity.private_clinical_volume_impact
```

Do **not** print, paste, screenshot, commit, or export these private objects outside MCP. `private_pairs` supplies the EIMS/other-source comparison fields and time distance needed for a structured clinical or source-data review. Any confirmed identity must be independently adjudicated and documented, including examination type, conflicting/duplicate identifiers, and the eventual EIMS-to-DICOM study match.

The original seven-category safe tables retain their stricter joint all-or-nothing suppression. The broader three-group tables have the separate group and impact screens described above. All outputs still require MCP cumulative-disclosure review before leaving the workspace; do not bypass a suppression screen by displaying private counts.

Tests:

```bash
python -m pytest -q tests/test_eims_exam_identity_diagnostic.py
```

The diagnostic performs **no writes**, does **not** change the existing single-EIMS-only overlay policy, and does **not** authorize rebuilding, locking, or scoring an Echo cohort.

## Examination timing, encounter identity, and possible repeat TTE records

The read-only timing diagnostic investigates the possibility that one assessment generates multiple TTE records (for example, an initial low-quality acquisition followed by another attempt). **Different records do not prove separate physical examinations**, and matching encounter numbers or timestamps do **not** prove identical examinations.

After pulling the updated `validation/echo-wm-mcp` branch, run inside the Mayo Cloud PC:

```python
from cardioai_mcp.config import load_study
from cardioai_mcp.engine import make_engine
from echo_wm_training.eims_timing_encounter_diagnostic import (
    run_eims_timing_encounter_diagnostic,
)

study = load_study()
eng = make_engine("bigquery", study)
timing = run_eims_timing_encounter_diagnostic(eng, study)

# Nonpatient metadata status, safe to inspect.
print("Encounter field:", timing.encounter_field_status)

# Disclosure-screened counts; require cumulative Mayo disclosure approval
# before sharing outside the restricted workspace.
print(timing.safe_timing.to_string(index=False))
print(timing.safe_encounters.to_string(index=False))
print(timing.safe_repeats.to_string(index=False))
```

The query uses the existing cohort-scoped conventional TTE selection, retains all `ECHO_TEST_FPK` records, and reads `ECHO_PERFORMED_DTM`, accession/order identifiers, `ROW_SOURCE_ID`, and `DIM_ECHO_TEST` description. It checks BigQuery table/view schema metadata for `FACT_ECHO_TEST.ENCOUNTER_NUMBER` **before** referencing that column. If missing or metadata cannot be inspected, SQL returns a null placeholder and the status explains why encounter matching was unavailable. This is **not** a search for an encounter mapping in other source tables; any alternate mapping must be independently discovered and verified.

The same patient/index-day may contain more than one EIMS and/or other-source TTE record. Only a day with **exactly one EIMS record and one other-source record** receives a single cross-source time bucket and encounter comparison. Competing cross-source test FPKs are kept separate, not matched to the nearest study. Multiple records from a **single exact `ROW_SOURCE_ID`** are separately identified, with consecutive recorded-time gaps. Different non-EIMS source IDs are not treated as the same source.

Time buckets distinguish identical recorded timestamps, 1–60 seconds, up to 5 minutes, 30 minutes, 2 hours, more than 2 hours, and missing timestamps. A shared encounter number is **encounter evidence**, not exam identity; source systems may use noncomparable encounter IDs. `ECHO_PERFORMED_DTM` may also reflect administrative rather than acquisition time, so verify semantics with Mayo before making clinical interpretations.

Sensitive internal details, including patient/index-day identifiers, test FPKs, raw accessions, source-specific encounter numbers, timestamps, and unsuppressed counts, are only available to an authorized reviewer **inside MCP**:

```python
# PRIVATE: never print, screenshot, export, or share these outside MCP
day_details = timing.private_days
cross_source_pairs = timing.private_pairs
same_source_sequences = timing.private_same_source_sequences
time_counts = timing.private_timing
encounter_counts = timing.private_encounters
repeat_counts = timing.private_repeats
missing_volume_opportunities = timing.private_volume_by_time
```

The safe summaries use joint all-or-nothing small-cell and complementary suppression across the same cohort; all counts may still be suppressed. Their existence does not authorize bypassing Mayo's **cumulative** disclosure review.

These are **record-level investigation tools**, not an exam crosswalk, proof of a repeat acquisition, approval to use EIMS measurements, a DICOM image link, a clinical quality adjudication, or permission to rebuild/score the cohort. Keep the conservative source policy unchanged until those decisions are signed.

Run synthetic regression coverage:

```bash
python -m pytest -q tests/test_eims_timing_encounter_diagnostic.py
```

## Signed timestamp and source consistency review (read-only)

This focused follow-on uses the *existing* timing/encounter diagnostic, including its private EIMS-versus-other-source pairs. No new SQL join or cohort table write is introduced. The motivating observation is a high proportion of one-to-one TTE records with close performed timestamps despite different cross-source identifiers. This is **not evidence sufficient to confirm a shared physical examination**; the fields may be administrative or rounded.

After pulling `validation/echo-wm-mcp`, run inside Mayo MCP:

```python
from cardioai_mcp.config import load_study
from cardioai_mcp.engine import make_engine
from echo_wm_training.eims_timestamp_consistency import (
    run_eims_timestamp_consistency,
)

study = load_study()
eng = make_engine("bigquery", study)
consistency = run_eims_timestamp_consistency(eng, study)

# This simple binary aggregate passes a local primary/complementary
# small-cell screen only; cumulative Mayo disclosure approval is still required.
print(consistency.safe_proximity.to_string(index=False))
```

To avoid another BigQuery extraction when `timing` is still available in your Python session:

```python
from echo_wm_training.eims_timestamp_consistency import (
    diagnose_eims_timestamp_consistency,
)
consistency = diagnose_eims_timestamp_consistency(
    timing, small_cell=int(study.get("small_cell", 11))
)
```

Keep the following *private*, exact-count and row-level information **inside the Mayo workspace** for an authorized investigator; do not print or screenshot it into ChatGPT:

```python
cross_source_rows = consistency.private_pairs
signed_offset_counts = consistency.private_signed_offsets
minute_boundary_counts = consistency.private_minute_boundaries
description_agreement_counts = consistency.private_descriptions
accession_relation_counts = consistency.private_accessions
order_relation_counts = consistency.private_orders
source_provenance_counts = consistency.private_source_provenance
same_source_record_sequences = consistency.private_repeat_sequences
same_source_transition_counts = consistency.private_repeat_gaps
withheld_volume_by_offset = consistency.private_volume_by_orientation
```

**Interpretation:** `signed_other_minus_eims_seconds` is (other-source performed datetime − EIMS performed datetime). Positive means the other-source record is *later*; negative means it is *earlier*. The counts distinguish identical timestamps, offsets within ±60 seconds, 61 seconds–5 minutes, longer offsets and missing timestamps. `minute_boundary_pattern` records whether each timestamp falls exactly on a minute boundary; it **does not establish** that a system rounds or truncates timestamps. `description_agreement` uses case-insensitive whitespace-normalized text equality, not clinical procedure equivalence. Accession and order equality/difference are reported but are not assumed to share cross-system namespaces.

Cross-source signed-offset categories include **only patient-days with one EIMS record and exactly one other-source record**; days with competing records remain excluded from these summaries and are preserved in the upstream private timing result. Same-source `private_repeat_gaps` counts **consecutive record transitions**, not patient-days or verified repeat acquisitions. Neither the timestamp offset nor matching descriptions can resolve whether this represents duplicate documentation, a repeat acquisition, or separate examinations.

The `safe_proximity` binary summary reports one-to-one records within 60 seconds (including identical times) versus all others, with primary and complementary suppression. This local screen is **not authorization to release the counts** or combine them with earlier reports. For detailed clinical review, keep the data in MCP and ask Mayo to confirm the source timestamp meaning and source-to-examination crosswalk. The conservative overlay, validation thresholds, saved cohort, and imaging gates remain unchanged.

Regression tests:

```bash
python -m pytest -q tests/test_eims_timestamp_consistency.py
```

## Provisional EIMS–Epic examination crosswalk: read-only what-if

This is an **unapproved adjudication candidate list**, not a clinically confirmed examination crosswalk. The previously observed Epic-to-EIMS minute-truncation pattern is a *hypothesis to test*, not permission to merge exams or measurements. Existing conservative source-selection logic remains unchanged.

Inside the Mayo Cloud PC, after pulling the current `validation/echo-wm-mcp` branch:

```python
from cardioai_mcp.config import load_study
from cardioai_mcp.engine import make_engine
from echo_wm_training.eims_provisional_crosswalk import (
    run_provisional_echo_crosswalk,
)

study = load_study()
eng = make_engine("bigquery", study)
crosswalk = run_provisional_echo_crosswalk(eng, study)

# Locally suppressed candidate counts and 27-field WHAT-IF comparison.
# DISCLOSURE_REVIEW_REQUIRED still needs cumulative Mayo approval.
print(crosswalk.safe_candidate_summary.to_string(index=False))
print(crosswalk.safe_completeness.to_string(index=False))
```

If the earlier `timing` object and private staged candidates are already loaded, the pure in-memory API avoids another BigQuery extraction:

```python
from echo_wm_training.eims_provisional_crosswalk import (
    prepare_provisional_echo_crosswalk,
)
# Here `baseline` is the saved echo_analytic DataFrame, and `staged`
# is the result of run_eims_first_extraction_preview(eng, study)[0].
# Both are PRIVATE and must remain inside MCP.
crosswalk = prepare_provisional_echo_crosswalk(
    baseline, staged, timing, small_cell=int(study.get("small_cell", 11)),
)
```

**Eligibility is deliberately narrow:** a saved patient/index-day must have one EIMS and one other-source conventional TTE, and the other source must be verified Epic `ROW_SOURCE_ID=47918`. No competing conventional TTEs or multiple EIMS tests are allowed. The source FPK must equal the EIMS staged FPK. Both test descriptions must satisfy the existing conventional-TTE inclusion/exclusion filter; limited/focused studies cannot be crosswalked to full/unspecified exams. Finally, the Epic performed timestamp must equal the EIMS performed timestamp floored to the minute, exactly. Any missing, mismatched or competing evidence is withheld.

Text-screened conventional TTE compatibility is **not** clinical equivalence; different systems can label different scopes similarly. No timestamp equality proves an imaging study identity. These cases are labeled `PROVISIONAL_ADJUDICATION_CANDIDATE` and must be reconciled against Mayo's image/DICOM study mapping and clinical review before any change to policy.

Within authorized MCP review, the following are **PRIVATE** and must not be printed, exported, copied into chat, or included in externally shared artifacts:

```python
screening_reasons = crosswalk.private_review
candidate_pair_crosswalk = crosswalk.private_candidate_pairs
provisional_volume_overlay = crosswalk.private_overlay
exact_incremental_volume_impact = crosswalk.private_volume_impact
exact_completeness = crosswalk.private_completeness
```

`private_review` retains one row per saved patient/index-day and includes screened-but-withheld reasons. This is where to examine timestamp exceptions and competing records internally. `private_volume_impact` distinguishes already-saved values, conservative EIMS-only fills, and **additional hypothetical fills from matched candidates**. `private_overlay` is an in-memory what-if; never pass it to a table-writing method or validation scoring.

The public-shaped binary candidate summary and completeness comparison use primary/complementary suppression. LVEDV/LVESV are additionally suppressed when the *incremental difference compared with the previous conservative scenario* is a small cell, even if the baseline-to-provisional gain would pass screening alone. All outputs remain subject to **cumulative disclosure review**; the earlier reports must not be combined to reconstruct suppressed values.

Run synthetic regression tests:

```bash
python -m pytest -q tests/test_eims_provisional_crosswalk.py
```

**No cohort table is created or modified**, including `echo_analytic`, any versioned cohort, or the validation reference. Signed clinical decisions and EIMS-to-DICOM image identity remain gating requirements.

## Mayo clinical review decision packet (in-memory, not released)

The Mayo-facing unsigned review brief is at
`docs/echo_phase2_mayo_clinical_review_brief.md`. It contains the
decision request, the timestamp identity hypothesis and caveats,
the requested clinical/source data confirmations, and sign-off gates.
Patient-level evidence and unapproved numeric summaries are **not**
embedded in that repository document.

Inside the restricted Mayo MCP session, reuse an existing `crosswalk`
from `run_provisional_echo_crosswalk` to avoid another BigQuery extract:

```python
from echo_wm_training.eims_mayo_review_packet import (
    prepare_mayo_echo_review_packet,
)

packet = prepare_mayo_echo_review_packet(crosswalk)
print(packet.release_status)
```

Or, from a fresh session:

```python
from cardioai_mcp.config import load_study
from cardioai_mcp.engine import make_engine
from echo_wm_training.eims_mayo_review_packet import (
    run_mayo_echo_review_packet,
)

study = load_study()
eng = make_engine("bigquery", study)
packet = run_mayo_echo_review_packet(eng, study)
print(packet.release_status)
```

`packet.decision_brief_draft` is a **static, unsigned draft** with no
patient-level values or extracted counts. `packet.private_adjudication_queue`
contains patient/index-day and source FPK evidence, TTE descriptions, recorded
times, screen dispositions and **booleans** for missing-value opportunities.
All clinical dispositions, reviewer, accepted study, date and rationale
fields start blank. The queue is intended for **authorized review inside MCP**;
do not print, screenshot, commit or export it to an uncontrolled destination.
`packet.private_dispositions` and `packet.private_volume_impact` contain
exact small-cell-sensitive internal counts. `packet.safe_candidate_summary`
and `packet.safe_completeness` are copied from the locally disclosure-screened
what-if report, but are **not approved for outside release** and require
primary, complementary and cumulative Mayo disclosure review.

Do not use the conservative versioned cohort save API to write the
provisional cross-source overlay. It is not covered by that approval gate.

```bash
python -m pytest -q tests/test_eims_mayo_review_packet.py
```

## Opt-in provisional EIMS–Epic cohort (unapproved staging only)

To progress Step 1 development before a signed Mayo clinical decision,
the provisional crosswalk may be materialized as a **separate, explicitly
unapproved staging table** for internal comparisons. This is **not** the
clinically approved versioned Echo cohort and must **not** be used for model
scoring, reference locking, final study output, or external distribution.

The original `echo_analytic` remains unchanged. The approved version
workflow (`save_versioned_echo_cohort`) retains its signed-record
requirement; it does **not** accept the provisional crosswalk.

After pulling `validation/echo-wm-mcp`, run these tests in MCP:

```bash
python -m pytest -q tests/test_echo_phase2_provisional_crosswalk_cohort.py \
  tests/test_eims_provisional_crosswalk.py \
  tests/test_echo_phase2_versioned_cohort.py
```

**Step A: Read-only preview** (first; inspect status and safe-shaped
aggregates but do not share values outside MCP without cumulative
disclosure approval):

```python
from cardioai_mcp.config import load_study
from cardioai_mcp.engine import make_engine
from echo_wm_training.phase2_provisional_crosswalk_cohort import (
    preview_provisional_echo_cohort,
    save_provisional_echo_cohort,
)

study = load_study()
eng = make_engine("bigquery", study)
draft = preview_provisional_echo_cohort(eng, study, expected_n=1500)

print(draft.status)  # PROVISIONAL_NOT_CLINICALLY_ADJUDICATED
print(draft.readiness.to_string(index=False))
print(draft.safe_candidate_summary.to_string(index=False))
print(draft.safe_completeness.loc[
    draft.safe_completeness.element.isin([
        "lv_end_diastolic_volume", "lv_end_systolic_volume"
    ])
].to_string(index=False))
```

**Step B: Create a separate provisional table** only when the test suite
and preview passed. This is an explicit user opt-in to a nonvalidated
development artifact, *not* an assertion of signed clinical approval:

```python
target = "echo_analytic_phase2_eims_epic_provisional_v1"
saved_target = save_provisional_echo_cohort(
    eng, study, draft, target=target, acknowledge_unapproved=True,
)
print("Created provisional staging cohort:", saved_target)
```

Do not call the save function with `acknowledge_unapproved=True` until
you are authorized to create internal staging data in the Mayo workspace.
The engine uses create-only `write_table_new` (`WRITE_EMPTY` for BigQuery),
checks that the target does not already exist, compares the saved baseline
with the preview, rejects changes to non-volume fields or existing values,
verifies readback, and rechecks the source after writing. It refuses to
overwrite any existing version. If v1 already exists, investigate before
choosing a new number rather than changing/replacing that table.

**Development state:** Building this provisional table is not equivalent
to completing clinical Step 1 or reaching a validation-ready cohort. Mayo
must still approve source-to-examination identity, repeated-acquisition
selection, method precedence, DICOM linkage, model-specific exceptions
and disclosure before the policy can be used as a signed clinical version.
Once those decisions are made, implement the approved rules in the
separate signed version workflow and compare against the preserved original.

## Wall-motion reference feasibility: Sampson's next priority (read only)

Per Sampson's December 4, 2026 direction, **stop further completeness-extraction tuning**
and assess wall-motion reference availability and power. This is NOT a scoring
authorization. The provisional versioned cohort may be used for an engineering
availability comparison, but not as a signed reference or locked scoring input.

**Important distinction:** `ref_wma`, `ref_terr_lad`, `ref_terr_rca`,
`ref_terr_lcx`, `ref_global_hypokinesis`, and `ref_wmsi` being populated
on `echo_analytic_phase2_eims_epic_provisional_v1` does NOT demonstrate that
those references correspond to the exact EIMS/Epic physical exam or to a
delivered DICOM StudyInstanceUID. The old required `wall_motion`
completeness field is not a substitute for the `ref_wma` endpoint reference.

Run inside the authorized Mayo MCP session:

```python
from cardioai_mcp.config import load_study
from cardioai_mcp.engine import make_engine
from echo_wm_training.wall_motion_reference_feasibility import (
    run_wall_motion_reference_feasibility,
)

study = load_study()
eng = make_engine("bigquery", study)
wm = run_wall_motion_reference_feasibility(eng, study)

print(wm.exam_match_status)
print(wm.power_status)
print(wm.safe_reference_counts.to_string(index=False))
```

This reads only the already-created candidate cohort. `private_reference_counts`
contains **unreleased exact** positive/negative/missing reference counts
and stays inside MCP; do not print, export or screenshot that frame into
ChatGPT. `safe_reference_counts` applies primary and within-metric
complementary small-cell checks, but still requires cumulative disclosure
review before distributing counts. Absent reference columns are considered
missing rather than treated as negative labels. A completeness-only count
is an **upper bound** on eligible references, not the exam-matched usable N.

Existing `scripts/sample_size_report.py` cannot assess wall-motion power:
its Echo denominator mapping includes only EF correlation, EF MAE, EF
agreement and chamber size; all 11 configured wall-motion extension
endpoints have `phase1: null`, so they are omitted. Do NOT report its
generic Echo power values as wall-motion power. After Mayo provides
authoritative EIMS/EPIC FPK-to-DICOM mapping and Dr. Tamanna adjudicates
endpoint labels, count *verified exam-matched* abnormal and normal
references per endpoint. The power assessment must then use those separate
positive/negative denominators and a documented plausible true
sensitivity/specificity assumption; the number with any reference alone
is insufficient. WMSI MAE additionally requires its error distribution
assumption, not merely sample size.

```bash
python -m pytest -q tests/test_wall_motion_reference_feasibility.py
```

Next governance step: add all required-element gaps to Dr. Tamanna's
model-specific exception register with the observed value, affected
endpoint, limitation statement, owner and sign-off. Clinical reference
and source-system questions are distinct: Adam owns EIMS/Epic timestamp
semantics, identifier namespaces, DICOM crosswalk and de-ID authorization
confirmation; Dr. Tamanna owns clinical exam/repeat policy, volume
method selection, model exceptions and the echo sign-off sheet.

## Independent automatic echo report-label comparison (read only)

After the first strict parsing feasibility check, compare it against the
existing, **independent rule-based** `annotation.auto_audit.AutoAuditor("echo")`.
This auditor uses a distinct vocabulary/negation engine from the training
parser and is the protocol's Tier-0 second reading, not a clinical model or
truth set. It does NOT return WMSI. The code runs on the **saved candidate
cohort report text** only, without any DICOM images, scoring, reference
locking or BigQuery writes.

```bash
git pull
python -m pytest -q tests/test_wall_motion_auto_label_crosscheck.py
```

In the Mayo MCP IPython session with `eng` and `study` already initialized:

```python
from echo_wm_training.wall_motion_auto_label_crosscheck import (
    run_echo_auto_label_crosscheck,
)

auto_check = run_echo_auto_label_crosscheck(eng, study)
print(auto_check.status)
print(auto_check.exam_match_status)
print(auto_check.wmsi_status)
print(auto_check.safe_summary.to_string(index=False))
```

All raw report text, `auto_check.private_summary` and
`auto_check.private_disagreement_queue` stay in the authorized Mayo MCP
workspace. Never print, export, screenshot or share private case labels,
patient/day identifiers or exact counts outside MCP. The queue has blank
review fields and contains **only** disagreement, single-reader-only and
uncertain cases. It intentionally omits the source text to limit copying
of clinical content; authorized reviewers should consult the original
source only within MCP. `auto_check.safe_summary` applies joint
primary/complementary suppression within each endpoint but still
requires **cumulative disclosure review** before any external report.

Compare per-endpoint label coverage and agreement on *mutually labeled*
cases, not just agreement across the full cohort (most reports may be
unlabeled). Independent-reader agreement is **not clinical accuracy**;
it is insufficient to approve exams, positive/negative class
denominators or wall-motion power. Continue with the formal
`annotation.label_audit sample echo` human-audit process (including
blinded verification and cardiologist adjudication) only after the
reference/sign-off criteria and reviewer workflow are authorized by
Dr. Tamanna. For automatic **image-view** labels, the separate
`echo_wm_training/view_sources.py` workflow requires the incoming DICOM
data and is not part of this report-only check.

## December 4 synthetic fixes: auto-label disagreement investigation

Restricted manual review of the five direct Echo auto-label disagreements
showed two **engineering** label-rule defects, plus encoded newline tokens
(`%0a`) within source report text. The cases involved (a) a bare
"regional wall motion" phrase within an otherwise normal-wall-motion
description incorrectly marked positive by the independent auditor,
and (b) basal septal hypokinesis with an encoded break before "septum"
incorrectly expanding the parser's abnormality to every basal segment,
including the unrelated LCx territory.

The nonclinical patches:

- Normalize **only** encoded CR/LF markers at the common source-text
  boundary. Word-wrapped anatomy remains adjacent; numeric/table rows
  retain separators. Do not blanket URL-decode report text.
- Restrict full-level segment expansion to explicit "segments"
  wording, preserving the established apical aneurysm rule.
- Do not treat the mere mention of "regional wall motion" as a
  positive abnormality in the independent auditor; require an
  abnormality/reduced/impaired qualifier or a true severity term.
- The later restricted disagreement review identified an additional
  **standalone template heading** ("Regional wall motion abnormalities.")
  with no asserted finding. The independent auditor now ignores that
  exact heading shape (regional/segmental, singular/plural, optional
  terminal punctuation) as affirmative evidence. Explicit positive
  clinical statements and separate negated findings retain their meaning.
  This is an engineering rule correction, not clinical adjudication.
  The rule has synthetic regression tests; the MCP comparison still needs
  rerunning to determine whether the remaining direct disagreement clears.

These are **pending test and data rerun**, not clinical acceptance of
the changed labels. They do not modify the original or provisional
BigQuery cohorts and do not authorize populating `ref_*`, DICOM
matching, model scoring, or clinical reference locks.

Inside Mayo MCP:

```bash
git pull
python -m pytest -q \
  tests/test_echo_report_encoded_break_regressions.py \
  tests/test_echo_wm.py \
  tests/test_wall_motion_auto_label_crosscheck.py \
  tests/test_label_audit.py
```

Restart IPython after `git pull` (both parser and audit configuration
were updated), then run the read-only comparison again:

```python
from cardioai_mcp.config import load_study
from cardioai_mcp.engine import make_engine
from echo_wm_training.wall_motion_auto_label_crosscheck import (
    run_echo_auto_label_crosscheck,
)
study = load_study()
eng = make_engine("bigquery", study)
auto_check = run_echo_auto_label_crosscheck(eng, study)
print(auto_check.status)
print(auto_check.safe_summary.to_string(index=False))
```

Only disclosure-screened aggregates may be shown for review; cumulative
Mayo disclosure approval is still required to distribute them.
Patient identifiers, report excerpts, private disagreement queues and
case-specific counts remain exclusively within MCP. Verify that
disagreements on normal wall motion and the encoded septal anatomy
are resolved; investigate any other disagreements before updating a
clinical label policy. A blinded independent human audit remains
necessary even if the two automatic algorithms now agree.

## Required review before any write

1. Obtain and verify an independently signed clinical decision approving the exact conservative same-day-source exam policy, the EIMS method hierarchy, and model-specific exceptions. Keep the approval document in MCP. The preflight does **not** itself authorize a rebuild.
2. Review the safe 27-element before/after completeness report (including the 19 required elements), the disclosed examination policy counts, and the readiness statuses.
3. Confirm the source saved cohort has not been altered since preview, and choose a version name that is not already present.

Only **after** those decisions have actually been signed and independently checked, use the API below (substitute real signatory and signed file):

```python
from echo_wm_training.phase2_versioned_cohort import (
    EchoPhase2ClinicalApproval, save_versioned_echo_cohort,
)

approval = EchoPhase2ClinicalApproval(
    signed_record="/actual/MCP/path/to/signed_clinical_policy.pdf",
    approved_by="<actual clinical signatory>",
    single_eims_only_policy_approved=True,
    method_hierarchy_approved=True,
    model_specific_exceptions_approved=True,
)
saved_name = save_versioned_echo_cohort(
    eng, study, preview, approval=approval,
    target="echo_analytic_phase2_eims_v1",
)
print("Created version:", saved_name)
```

The booleans above are **attestations**, not a replacement for clinical review. The code checks that the referenced file exists but cannot authenticate the signature or interpret it. Do not set them to true before approval.

The save path rechecks the original cohort against the preview, compares the version with the allowed overlay, refuses any existing target name, uses the engine's create-only writer, then reads back and verifies the new cohort by patient/index-day (independent of BigQuery row order). It cannot overwrite `echo_analytic` or an existing version by calling the ordinary truncating writer. Use `echo_analytic_phase2_eims_v2` for a later explicitly approved iteration.

## Validation remains separate

The version is **not** an adjudicated or locked reference standard. EIMS-to-DICOM study identity, model-image delivery, wall-motion reference adjudication, and any validation scoring remain subject to their own required approvals and checks. In particular, do not reroute agent evaluation to the version or rename it `echo_analytic_locked` as part of this workflow.

## Tests

```bash
python -m pytest -q tests/test_echo_phase2_stage2_preflight.py tests/test_echo_phase2_versioned_cohort.py tests/test_echo_phase2_eims_diagnostics.py tests/test_eims_exam_identity_diagnostic.py tests/test_eims_timing_encounter_diagnostic.py tests/test_eims_timestamp_consistency.py tests/test_eims_provisional_crosswalk.py tests/test_eims_mayo_review_packet.py tests/test_echo_phase2_provisional_crosswalk_cohort.py
```

These synthetic tests cover source conflicts, preservation of all existing data, small-cell suppression, expected cohort size, create-only behavior, stale-source rejection, and failure without approval.


## December 4 — saved audit snapshot / non-image continuation checkpoint

The restricted Mayo MCP audit-preparation snapshot is **not** a reference set
and is not an approved clinical audit. Use the read-only engineering integrity
check below to verify that its patient-day mapping, report texts, sample and
stored strict-parser labels still correspond to the existing separately saved
provisional BigQuery cohort. This check makes no new reference assignments,
performs no model scoring, and does not write or change either cohort.

Run inside authorized Mayo MCP after pulling the latest
`validation/echo-wm-mcp` code. Supply the **already approved private** local
snapshot directory (the same `out` used when storing the audit preparation).
The file paths and clinical contents must not be copied outside MCP.

```python
from cardioai_mcp.config import load_study
from cardioai_mcp.engine import make_engine
from echo_wm_training.phase2_nonimage_checkpoint import (
    run_phase2_nonimage_checkpoint,
)

study = load_study()
eng = make_engine("bigquery", study)
# out = Path(r"C:/your-approved-MCP-private-dir/echo_phase2_audit_prep_v1")
checks = run_phase2_nonimage_checkpoint(eng, study, audit_dir=out)
print(checks.to_string(index=False))
```

Files expected in `out`: `manifest.parquet`, `audit_preview.csv`,
`patient_day_mapping.parquet`, and `metadata.json`. They contain
restricted report or identity data. The helper checks the snapshot metadata,
patient-day mapping, original report text, sample label integrity, current
parser compatibility and existing reference inventory. It only returns
non-count status codes, not patient identifiers, source snippets or class
counts. Any source mismatch **raises**, rather than silently aligning by
BigQuery row position. `STALE_REBUILD_PREP` means the snapshot's labels
must be rebuilt under current rules before authorized review.

Expected outstanding governance gates are Mayo confirmation of EIMS/Epic
source/exam semantics, ECHO_TEST_FPK-to-DICOM StudyInstanceUID linkage, Echo
reference-rule approval by Dr. Tamanna, report-derived label adjudication,
and subsequent exam-matched normal/abnormal power assessment. The existing
snapshot does not record the exact git revision; preserve that in the formal
approved audit provenance when it begins. **No human clinical audit or
scoring is authorized by passing this engineering checkpoint.**

Synthetic tests (run in the repository's existing Python environment):

```bash
python -m pytest -q tests/test_phase2_nonimage_checkpoint.py
```


## December 7 — preserve audit snapshot code provenance (create-only)

The initial private audit snapshot did not store the exact code commit used
at creation. **Do not retroactively claim that the present commit was the
creation commit.** After re-running the read-only integrity checkpoint with
the latest code, preserve the current *verification* revision and SHA-256
hashes of the existing four private files as a create-only, mode-0600
`engineering_checkpoint_provenance.json` sidecar in the **same approved Mayo
MCP-private directory**:

```python
from echo_wm_training.phase2_nonimage_checkpoint import (
    run_phase2_nonimage_checkpoint,
)
from echo_wm_training.phase2_audit_provenance import (
    record_verified_snapshot_provenance,
)

checks = run_phase2_nonimage_checkpoint(eng, study, audit_dir=out)
print(checks.to_string(index=False))
print(record_verified_snapshot_provenance(out, checks))
# Recheck: audit_code_revision should now say
# VERIFICATION_REVISION_RECORDED_NOT_CREATION
print(run_phase2_nonimage_checkpoint(eng, study, audit_dir=out).to_string(index=False))
```

This explicitly refuses a failed or stale parser checkpoint, a dirty tracked
Git worktree, a detached/unrelated branch, or edits to the saved audit files
after provenance is recorded. The fork branch is
`validation/echo-wm-mcp`, while the source repository checked out in Mayo
MCP uses `echo-wm-mcp`. **Both exact branch names are supported**; the
sidecar records the branch actually checked out with its real 40-character
commit SHA. Do not switch to the fork's branch just to satisfy provenance. It never modifies the prior four snapshot
files, never overwrites an existing sidecar, and never creates clinical
reference labels. The code commit is a verification revision **only**;
creation revision remains unknown. The hash digests and private path are
restricted MCP material; share only the resulting status with the team.

## December 7 — next pending Mayo examination-identity decisions

The existing read-only packet builder has not changed. Within the protected
MCP session, *if a fresh packet is needed*, run:

```python
from echo_wm_training.eims_mayo_review_packet import run_mayo_echo_review_packet

packet = run_mayo_echo_review_packet(eng, study)
print(packet.release_status)
# Inspect packet.private_adjudication_queue and packet.private_dispositions
# INSIDE Mayo MCP ONLY; do not export or paste case-level details into chat.
```

The packet is an **engineering screening worklist**, not clinician-reviewed
matches. Its `screening_disposition` includes provisional candidates and
exceptions; `clinical_disposition`, accepted exam and sign-off fields
are intentionally empty. It records no accepted DICOM linkage.

**Adam / source-data stewardship:** confirm recorded-date semantics and
whether the EIMS→Epic minute-truncation relationship is provenance or mere
observed correlation; determine accession, order and encounter namespaces;
identify a trustworthy FPK→DICOM StudyInstanceUID mapping; confirm data/image
access and de-identification authorization.

**Dr. Tamanna / clinical review:** sign the Echo report-label rule sheet,
including handling of explicit normal versus implied normal segments, AHA
coronary territories, global hypokinesis and repeat TTEs; define handling of
true duplicate documentation versus a repeated acquisition; approve or reject
EIMS LVEDV/LVESV methods and source precedence; adjudicate ambiguous
examination candidates; sign any model-specific completeness exceptions.

**Sampson / governance:** retain the provisional engineering-only version;
record steward and clinical decisions before considering reference promotion,
power analysis or scoring. Until verified exam identity and clinically
reviewed references exist, power is NOT ESTIMABLE and scoring is NOT AUTHORIZED.

Do not share private review queues, report text, case-level evidence, hashes,
small/suppressed counts, or raw tables outside MCP. Even locally screened
aggregates require cumulative disclosure clearance before release.

Tests:

```bash
python -m pytest -q tests/test_phase2_nonimage_checkpoint.py tests/test_eims_mayo_review_packet.py
```
