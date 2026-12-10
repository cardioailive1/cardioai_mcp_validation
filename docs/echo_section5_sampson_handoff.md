# Echo Phase 2 — implementing Sampson's signed section 5 (December 9, 2026)

**Status:** clinical policy signed in source-repository PR #133; technical source
timestamp confirmation pending Adam; specific examination matches, 50-pair
clinical review, image linkage and clinical score remain **unapproved**.
**Keep the original saved cohort untouched.** Do not turn a provisional
engineering cohort into a clinical reference.

## Source of truth — use PR #133 exactly

Source repository:
`cardioailive1/cardioai_mcp_validation`, PR
[133](https://github.com/cardioailive1/cardioai_mcp_validation/pull/133)
was **merged into `main`**, not into the Mayo working branch
`echo-wm-mcp`. The approved implementation includes
`echo_wm_training/exam_match.py`, the existing `mcp_echo` volume logic,
`labels.parse_report`, `config/cohorts/echo.yaml`, and
`scripts/evaluate_cohorts.py`.

**Do not re-implement any clinical rules in the experimental fork.**
First apply the *exact signed commit* to the source `echo-wm-mcp`
branch (only from a clean worktree, reviewed for conflicts):

```bash
git status --short
git branch --show-current  # must be echo-wm-mcp
git fetch origin main
git cherry-pick -x 736b2825e069665f07cf7d588d5c1fd82514661f
python -m pytest -q tests/test_echo_section5.py
```

The cherry-pick may conflict with existing Echo code. If it does, stop,
review the conflicts and preserve the signed version of the rules before
completing the cherry-pick; do not blindly merge all of `main` or discard
local modifications. Promote the reviewed code using the repository's
normal PR/merge procedure. Verify `exam_match.py` exists on your active
working branch before running the source-schema integration.

## Sampson request 1: columns ONLY of 03_cross_source_pairs.parquet

The fork's create-only restricted exporter defines these fields:

```text
person_id
index_date
eims_fpk
other_fpk
other_source_id
eims_datetime
other_datetime
gap_seconds
time_bin
eims_encounter
other_encounter
encounter_relation
eims_accession
other_accession
eims_order
other_order
eims_test_description
other_test_description
same_description
competing_records
minute_rule_status
```

Verify the **actual existing file** in the restricted Mayo shared folder
without loading any case rows:

```python
from pathlib import Path
from echo_wm_training.adam_section5_schema_check import (
    pair_column_names, print_section5_schema_check,
)

review_dir = Path("/ACTUAL/APPROVED/MCP/SHARED/echo_phase2_exam_identity_review_v1")
print("\n".join(pair_column_names(review_dir)))
print_section5_schema_check(review_dir)  # column names and mapping only
```

No row values, patient IDs, exact case counts, data samples, or Parquet
attachments should leave the authorized workspace. Share only the list of
column names (and a vetted, disclosure-cleared summary if required).

Synthetic regression tests:

```bash
python -m pytest -q tests/test_adam_section5_schema_check.py
```

## Sampson request 2: compare source table fields with exam_match.py

Signed column contract:

```text
epic: patient_id, record_id, exam_date, exam_type, performed_ts, [lvef]
eims: patient_id, record_id, exam_date, exam_type, eims_ts, [lvef]
exams: patient_id, report_id, exam_date, signed_ts, exam_type,
       complete, image_quality, [contrast], [amends_report_id]
```

`02_source_test_records.parquet` is the **record-level source**, and
`03_cross_source_pairs.parquet` is pair evidence, not a direct substitute
for both input tables.

| Signed exam_match field | Exported source-test field | Notes |
|---|---|---|
| `patient_id` | `person_id` | Rename on both source subsets |
| `record_id` | `echo_test_fpk` | Rename on both subsets |
| `exam_date` | `index_date` | Rename on both |
| `exam_type` | `test_description` | Rename on both; actual signed `exam_kind` decides scope |
| Epic `performed_ts` | `exam_datetime` | Rename for Epic records |
| EIMS `eims_ts` | `exam_datetime` | Rename for EIMS records |
| Epic/EIMS `lvef` | **Not exported** | Obtain verified exam-level LVEF from each source when present. Do NOT silently treat missing export columns as proof of LVEF agreement. |
| `test_row_source_id` | `test_row_source_id` | Used **only** to select EIMS (12315) versus Epic (47918); not a signed input column. |
| `report_id`, `signed_ts`, `complete`, `image_quality`, etc. | **Not exported** | Needs authoritative signed-report/quality source before `index_study()`. |

Do not write renamed patient-level tables to Git or email. Do not run the
matching function as *confirmed*: leave
`timestamp_rule_confirmed=False` until Adam validates the relationship.
Competing or third-source same-day TTEs must remain restricted/withheld;
don't filter away the evidence just to produce one-to-one matches.
Do not conduct the 50-pair review until technical confirmation and the
approved source-level matching pipeline are ready.

## In-memory input rename adapter — no clinical matching

The source evidence schema comparison completed in Mayo MCP. All expected
Parquet fields were present. The required renaming is now implemented as a
**column adapter only** in
`echo_wm_training/section5_source_adapter.py` (fork validation branch).

After merging and passing tests, use inside approved MCP only:

```python
import pandas as pd
from echo_wm_training.section5_source_adapter import (
    adapt_source_records_for_signed_exam_match,
)

source_tests = pd.read_parquet(review_dir / "02_source_test_records.parquet")
epic_input, eims_input = adapt_source_records_for_signed_exam_match(source_tests)
print("Column mapping prepared: Epic", epic_input.columns.tolist())
print("Column mapping prepared: EIMS", eims_input.columns.tolist())
```

The adapter copies source column names to the signed input contract,
preserves original `test_description` text, and withholds patient-days
with any third-source test record from **both** candidate feeds. It does
not calculate match status, LVEF agreement or accepted clinical truth;
the original restricted Parquet package remains unchanged.

**Do not call signed `exam_match.match_exams` with these tables as if they
satisfy all validation conditions**: neither exported table includes
source-specific `lvef`, so the signed implementation would otherwise
skip its 1-EF-point agreement gate where both systems carry LVEF.
First obtain and join individually sourced, exam-level LVEF values
(with verified FPK, source ID, patient and date) inside MCP. Also confirm
all actual TTE descriptions are recognized by the signed
`exam_match.exam_kind` predicate; don't rewrite or guess exam type.
No signed-report metadata exists here for the separate `index_study`
contract. Await Adam's confirmed timestamp semantics, then run the
approved matching logic with `timestamp_rule_confirmed=True` only after
the confirmation is formally recorded. The subsequent 50-pair clinical
review remains independent and required.

```bash
python -m pytest -q tests/test_section5_source_adapter.py
```

## Sampson request 3: below-target elements and source limitations

Generate a **restricted internal draft** from the two actual, separately
saved cohorts in Mayo MCP using
`echo_wm_training/section5_exception_inventory.py`. The helper verifies
1,500 distinct identical patient-day keys, checks every required element,
and compares its original and provisional completeness with the
**unchanged element-specific target**. It does not compute clinical
endpoint scores, certify source limitation or sign exceptions.

```bash
python -m pytest -q tests/test_section5_exception_inventory.py
```

Within a fresh authenticated Mayo MCP IPython session with `eng` and
`study` already initialized:

```python
from echo_wm_training.section5_exception_inventory import (
    run_section5_exception_inventory, inventory_status_only,
)

draft = run_section5_exception_inventory(eng, study)

# Outside-MCP-safe SHAPE only: no patient numbers or percentages.
print(inventory_status_only(draft).to_string(index=False))

# Inspect the actual target and completeness values ONLY inside MCP.
print(draft[[
    "element", "target_pct", "original_pct", "provisional_pct",
    "shortfall_pp", "draft_gate", "gap_origin", "required_evidence",
]].to_string(index=False))
```

All output percentages and inferred marginal counts remain subject to Mayo
disclosure policy and **cumulative** review before being shared in email
or ChatGPT. Do not print patient-level data from either cohort. If Sampson
needs the source reasons/evidence with the values, prepare a restricted
copy of the draft in the approved MCP shared folder, with an explicit
reviewer approval/access check.

Every `gap_origin` begins as `UNVERIFIED_SOURCE_VS_EXTRACTION`, and
`required_evidence` is a recommended investigation, not a factual reason.
Establish causes individually using actual source queries and source-system
steward confirmation. Some previously investigated gaps (e.g., LA diameter,
volumes, indication, image quality) may be genuine source limitations, but
prior provisional results alone do **not** prove that extraction
joins/identifiers and parser behavior are exhausted.

Only a required, non-prohibited element with a **verified** source-system
gap and the signed complete-case sensitivity condition could be considered
for an exception. `lvef_expert` and `wall_motion` are hard exclusions;
the images remain a hard gate; `image_quality` is not auto-qualified and
needs explicit clinical review. Do not relax targets or put unsigned
entries into `config/cohorts/echo.yaml`. Sampson must sign each exception
separately, and the approved complete-case check in
`scripts/evaluate_cohorts.py` is still a prerequisite for any future
acceptance. **No model scoring is authorized at this stage.**


## December 10 — evidence routing after eight required-element gaps identified

The read-only inventory has been executed successfully in Mayo MCP. It
identified **eight required elements below their configured targets**:
`height`, `weight`, `wall_motion`, `lv_end_diastolic_volume`,
`lv_end_systolic_volume`, `la_diameter`, `clinical_indication`,
and `image_quality`. The private output with exact completeness values
remains inside MCP; **do not paste these percentages into the repo or
relabel unknown causes as source limitations**.

Existing prior evidence helps direct the next read-only investigations:

| Fields | Existing sources / runner | Unresolved determination |
|---|---|---|
| `height`, `weight` | `flowsheet_nearby_vitals.run_nearby_direct_vital_feasibility`; prior subset of Epic flowsheets found no numeric fills among baseline-missing cases | Original tested source coverage is limited in time/scope; does not prove no alternative Mayo sources or extraction issue |
| `lv_end_diastolic_volume`, `lv_end_systolic_volume` | `eims_volume_eligibility.run_eims_volume_eligibility(report_style="compact")`; `cohort_source_followup.run_echo_source_followup` | Source candidate vs. method-pair, units, same-test FPK, cross-source exam identity and signed 5c eligibility |
| `la_diameter` | `cohort_source_followup.run_echo_source_followup` returns numeric result-name availability and LA units | Source sparsity vs. name/unit mapping; LA volume/index cannot silently replace diameter |
| `wall_motion`, `image_quality`, `clinical_indication` | `eims_note_gap_audit.run_eims_note_gap_audit(report_style="compact")` and `cohort_source_followup.run_echo_source_followup` note overlap | Raw EIMS cue availability vs. extracted report linkage, signed parser semantics and report-template differences. Cues are NOT verified clinical labels |

Within the protected MCP IPython session, with `eng` and `study`
initialized:

```python
from echo_wm_training.eims_note_gap_audit import run_eims_note_gap_audit
from echo_wm_training.cohort_source_followup import run_echo_source_followup
from echo_wm_training.eims_volume_eligibility import run_eims_volume_eligibility
from echo_wm_training.flowsheet_nearby_vitals import (
    run_nearby_direct_vital_feasibility,
)

note_gaps = run_eims_note_gap_audit(eng, study, report_style="compact")
numeric_coverage, la_units, note_overlap = run_echo_source_followup(eng, study)
volume_topology, volume_coverage = run_eims_volume_eligibility(
    eng, study, report_style="compact",
)
vital_coverage = run_nearby_direct_vital_feasibility(eng, study)

# Review all results within Mayo MCP; display no record-level values.
# Some outputs are disclosure-suppressed, but aggregation does not itself
# grant permission to share them outside the restricted workspace.
```

Record a **per-element evidence note** inside the approved MCP shared
review area, only after source review. Use one of these preliminary
determinations, without interpreting them as signed exception decisions:

- `SOURCE_LIMITATION_VERIFIED` — specific verified source coverage limitation,
  with query/reference, provenance and negative extraction checks.
- `EXTRACTION_OR_MAPPING_GAP` — a source field or report is present but a
  join, parser, unit or policy condition prevents extraction.
- `EXAM_IDENTITY_OR_SIGNED_METHOD_PENDING` — source measurements may exist
  but cannot be accepted before Adam's examination-identity confirmation
  and the signed 5a/5c method-pair checks.
- `INSUFFICIENT_EVIDENCE` — neither source limitation nor builder gap
  has yet been established.

For `wall_motion`, **do not request a 5e exception**, even if report-
derived cohort completeness is low. The independently audited `ref_wma`
and territory references are separate unresolved clinical requirements.
Likewise, images cannot be excepted. Image quality is metadata, not a
substitute for usable image availability; any exception request still
requires explicit eligibility and all signed 5e conditions.

Only after these investigations and appropriate MCP disclosure clearance
should Sampson receive the exact observed value, configured target,
confirmed cause and supporting evidence for each requested exception.
No silent changes to the saved cohorts, clinical references, config targets,
or acceptance rules.

## December 10 — report source funnel after the EIMS overlay reconciliation

The conservative EIMS volume funnel reconciled all cohort patient-days
and all new fills. Its disclosure-gated categories were suppressed, so
their values are not released and column existence must not be confused
with positive withheld-case counts. No volume exceptions are signed.

The next engineering screen is **report presence and source topology**,
not joining report text into the cohort. The separate read-only module
`echo_wm_training/phase2_report_gap_funnel.py` performs one native
BigQuery query returning **only aggregate source-route counts**, then
reconciles all 1,500 saved patient-days and suppresses *all* category
counts when any positive cell is below the configured small-cell limit.

The diagnostic partitions index-days, in priority order, into:

- Current extracted report already present.
- Missing current report; single EIMS TTE source test and no competing
  conventional TTE, with an EIMS note.
- Missing report; EIMS note with another same-day conventional TTE.
- Missing report; EIMS note with multiple same-day EIMS source tests.
- Missing report; another source has a possible TTE note.
- Missing report; only a date-based OMOP candidate note.
- Missing report; no candidate text in these screened sources.

**These are only evidence categories.** A sole source EIMS test is not
a verified *physical* exam match, and a date-matched OMOP note is
not an admissible exam-linked report. None of these categories may be
used to rebuild the cohort, populate reference labels, or bypass the
signed 5a matching/50-pair gates.

Run in protected MCP after merging the fork branch and passing tests:

```bash
python -m pytest -q tests/test_phase2_report_gap_funnel.py
```

```python
from echo_wm_training.phase2_report_gap_funnel import (
    run_report_gap_funnel,
)

report_funnel = run_report_gap_funnel(eng, study)
print(report_funnel.safe_counts.to_string(index=False))
# report_funnel.private_counts stays inside MCP; NEVER paste private
# unsuppressed counts or any patient-level evidence into GitHub/chat.
```

If a status is `SUPPRESSED_CUMULATIVE_REVIEW_REQUIRED`, that is
expected disclosure protection, not an extraction failure. Even an
unsuppressed output requires review alongside *previously reported*
Mayo Echo aggregates before release. The next decision is whether
there is a *source-accessible, reliably index-exam-linked* report
requiring an extraction fix. That question remains conditional on
Adam's source-timestamp confirmation, Sampson's signed matching
rules and Dr. Tamanna's exam review.

## Decision gates

1. Adam verifies whether Epic's performed time is EIMS time truncated to
   the minute, and supplies any exceptions/authoritative crosswalk.
2. Only then use signed `exam_match.match_exams` and prepare 50 randomly
   drawn matched pairs for independent clinical review. Sampson requires
   >=95% clinically confirmed with the lower 95% bound >=90%.
3. Sign Echo rule-sheet items 1–4 *before* starting the blinded report-label
   audit in `annotation/LABEL_AUDIT.md`.
4. Record per-element exceptions only after source-cause review and
   individual signature; preserve original cohort and current thresholds.
5. No reference lock or model scoring before the clinical review and
   applicable source/DICOM prerequisites are completed.
