# Versioned echo candidate cohort — preserve and compare

**Status: CANDIDATE / NOT CLINICALLY SIGNED** (2026-12-02).

This workflow deliberately keeps the *same original patient/index-day
selection* and compares a candidate extraction against the saved
1,500-row \`{{work}}.echo_analytic\`. It does **not** resample the
patient population and does not call \`CohortBuilder.build()\`.
Re-running the cohort sampler would destroy the one-to-one before/
after basis unless selection, eligibility and sampling were locked.

## Tables created — new names only

With \`revision="20261202"\`, a persisted run creates:

| Role | New table in \`{{work}}\` |
| ---- | ------------------------- |
| Frozen copy of the existing baseline | \`echo_analytic_baseline_20261202\` |
| Provisional EIMS-first scenario | \`echo_analytic_eims_candidate_20261202\` |

The source \`echo_analytic\`, any
\`echo_analytic_locked\` and existing versioned tables **remain
unchanged**. Snapshot writes use BigQuery \`WRITE_EMPTY\`
and refuse to overwrite pre-existing destination tables.
If a name is taken, select a distinct explicit revision such as
\`20261202_v2\`, rather than replacing it.

The versioned pair has the **identical column schema** and original
1,500 person/index-days. It is based on the already implemented
\`phase2_stage2_preflight\`, not a fully revised production
cohort-builder path:

- Only previously missing LVEDV and LVESV are eligible for EIMS fills.
- Source provenance is EIMS \`ROW_SOURCE_ID=12315\` with test and
  result FPK equality and explicitly documented mL, under the
  **provisional** biplane > 3D > single-plane priority and
  preferred-tier conflict hold.
- Same-day other-source echo tests, multiple EIMS exams and other
  ambiguous source identities are withheld until reviewed. The
  scenario is more conservative than the earlier 964/955
  *potential* candidate coverage.
- Previously nonnull LV volumes and all other baseline columns,
  including existing LVEF, height, weight, BMI, demographic and
  report-derived fields, are preserved. Neither old \`ref_*\`
  fields nor image links are backfilled.
- Clinical target exceptions, method priority, same-day Epic/EIMS
  identity rules, missing DICOM delivery, wall-motion reference
  adjudication and power requirements are **NOT** approved by
  saving this candidate. It must never be used as a signed reference
  or as the scoring input.

## Before running: preconditions

Use the Mayo Cloud PC. The data are restricted to the MCP work
dataset, not personal or external storage. Confirm that the existing
\`echo_analytic\` contains the intended 1,500 index-day rows, no
unexpected duplicate keys and that the two proposed destination
names are unused. The code checks those conditions and fails
closed. The image delivery is not needed for this volume-only
engineering comparison.

**Important:** neither the code nor its synthetic tests had been
run against real Mayo data at the time of this commit. Run tests
and the dry-run first; persist only after those checks succeed.
Do not send row-level results or unsuppressed small cells outside
the authorized Mayo workspace. Interpret outputs jointly with
prior reports to avoid cumulative disclosure.

## 1. Merge and run regression tests

On the corporate \`echo-wm-mcp\` branch, after reviewing/merging the
GitHub fork's \`validation/echo-wm-mcp\` commits:

\`\`\`bash
git pull --ff-only
python -m pytest -q \
  tests/test_echo_eims_first_extractor.py \
  tests/test_echo_phase2_stage2_preflight.py \
  tests/test_echo_versioned_candidate_cohort.py
\`\`\`

## 2. Preview WITHOUT creating tables

Fresh IPython in Mayo Cloud PC:

\`\`\`python
from cardioai_mcp.config import load_study
from cardioai_mcp.engine import make_engine
from echo_wm_training.versioned_candidate_cohort import (
    run_versioned_candidate_cohort,
)

study = load_study()
eng = make_engine("bigquery", study)

plan, completeness, exam_policy, readiness = (
    run_versioned_candidate_cohort(
        eng, study, revision="20261202", persist=False
    )
)
print("\nSNAPSHOT DESTINATIONS (NO TABLES CREATED)")
print(plan.to_string(index=False))
print("\nBEFORE/AFTER 27-ELEMENT COMPLETENESS")
print(completeness.to_string(index=False))
print("\nCONSERVATIVE EXAM SELECTION")
print(exam_policy.to_string(index=False))
print("\nNONIMAGE READINESS")
print(readiness.to_string(index=False))
\`\`\`

Review the aggregate differences and the exam-policy holds. No
patient-level DataFrame is returned from the versioned runner;
private intermediate clinical data stay inside Mayo's Python
process and are never printed or written to an external file.

## 3. Create the two versioned tables (only when the dry-run is acceptable)

In the same Cloud PC IPython session:

\`\`\`python
created, completeness, exam_policy, readiness = (
    run_versioned_candidate_cohort(
        eng, study, revision="20261202", persist=True
    )
)
print("\nCREATED CANDIDATE COMPARISON PAIR")
print(created.to_string(index=False))
\`\`\`

The function reruns the in-memory EIMS extraction and checks
the baseline/candidate schema, identical cohort keys, unchanged
nonvolume fields and preservation of all populated baseline
volume values before writing. It will **not overwrite** an
existing snapshot. Do not rerun with the same revision after
successful creation: it intentionally raises \`FileExistsError\`.

If the baseline snapshot is written but the candidate load
fails, the baseline copy is kept and **no overwrite/rollback
is attempted**. Diagnose the failure and use a *new* revision
for the complete pair. Both destinations belong to the MCP
work dataset; no CSV or external upload is generated.

## 4. Compare and approve before progressing

The saved pair can subsequently be analyzed using the exact
same baseline keys and columns. The \`completeness\` output from
the run is already a 27-element before/after audit with
primary/complementary small-cell suppression; use it for
an initial private review, then obtain any necessary Mayo
disclosure approval before sharing.

Before this candidate can become an **approved** cohort:
obtain Sampson's signed EIMS source, volume-method and same-day
identity rules, plus model-specific completeness exceptions;
implement those decisions in the actual cohort builder;
rerun controlled source/reference and completeness audits;
and **only then** create a separately named approved locked
snapshot, after the appropriate clinical and image-identity
checks. No automatic promotion of these candidate tables
occurs. Keep image-dependent wall-motion/inference scoring
gated until Mayo DICOM delivery and exact exam matching.
