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

Generate a **restricted internal draft** from the actual saved provisional
engineering cohort in Mayo MCP, not a guessed inventory:

```python
import pandas as pd
from cardioai_mcp.config import load_cohort
from cardioai_mcp.qc import completeness

candidate = eng.read_table("echo_analytic_phase2_eims_epic_provisional_v1")
qc = completeness(load_cohort("echo"), candidate)
gaps = qc.loc[
    qc["required"].astype(bool)
    & (qc["observed"] + 1e-9 < qc["expected"]),
    ["element", "expected", "observed"],
].copy()
gaps["target_pct"] = (gaps["expected"] * 100).round(2)
gaps["observed_pct"] = (gaps["observed"] * 100).round(2)
gaps["source_limitation_reason"] = "TO_VERIFY_WITH_MAYO_SOURCE"
gaps["cohort_builder_gap_excluded"] = "NOT_YET_ESTABLISHED"
gaps["clinical_exception_signed"] = False
gaps = gaps[
    ["element", "target_pct", "observed_pct",
     "source_limitation_reason", "cohort_builder_gap_excluded",
     "clinical_exception_signed"]
]
# Inspect and fill evidence-based reasons *inside Mayo MCP*, not in chat.
```

Identify the cause of each gap from source evidence (e.g., data never
collected upstream vs. an extraction join / parsing gap), and avoid
asserting that a gap is source-limited until verified. Include even
**non-exception-eligible** fields in the inventory: LVEF, wall motion,
images (where represented), and any other prohibited items must **not**
be proposed as exceptions. Keep thresholds unchanged.

Do not externally circulate these values without Mayo's appropriate
cumulative disclosure review. Once the reason/eligibility fields are
verified and cleared, request **individual written exceptions** from
Sampson; do not put unsigned entries into
`config/cohorts/echo.yaml`. With approved signed exceptions, the
source `scripts/evaluate_cohorts.py` complete-case check must still hold
before clinical acceptance. **This is NOT permission to score now.**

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
