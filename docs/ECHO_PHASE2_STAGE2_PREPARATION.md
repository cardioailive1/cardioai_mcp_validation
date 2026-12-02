# Echo validation — prepare next stage while DICOM delivery is pending

**Status: PREPARATION ONLY (2026-12-02).** Sampson's clinical
sign-off and Mayo's de-identified echo image delivery are outstanding.
The global VALIDATION_RUNBOOK.md "Step 2" means *MCP schema mapping*;
this page addresses the *echo-specific next validation stage* after
initial cohort feasibility, not a reinterpretation of that runbook.

## Why continue before images arrive?

The saved 1,500-patient \`echo_analytic\` cohort exists but was
**deliberately not rebuilt** after the EIMS volume discovery. Its
existing reference and completeness fields represent the old
extractor, not the potential future EIMS/DICOM mapping.

- Expert LVEF and the demographic fields have previously shown complete
  coverage, but must still be independently mapped to the actual
  same-exam model images before scoring.
- EIMS first-source measured LV volume candidates have a tested
  extraction *scenario*, with distinct test FPKs, provenance
  \`ROW_SOURCE_ID=12315\`, explicit mL units, and a provisional
  biplane > 3D > single-plane hierarchy.
- Mayo image delivery and exact EIMS-to-DICOM crosswalk are still
  pending. The 180/1,500 EIMS ECHO_NOTE and 341/1,500 source WMSI
  *candidate* counts are NOT a conclusion about future images or
  clinically adjudicated wall-motion reference availability.

## Work allowed now (no database changes)

1. Read-only in-memory **strict EIMS selection what-if**:
   \`echo_wm_training.phase2_stage2_preflight\` uses the already
   staged EIMS extractor, but **withholds all same-day Epic/other-source
   EIMS candidate values**, and any ambiguous EIMS test exam. A
   candidate passes through only from an EIMS-only single-FPK day,
   as an engineering preview. Prior populated OMOP volume values
   remain untouched, even if they differ from the source candidate.
   This is deliberately more conservative than the earlier 964/955
   EIMS potential counts.
2. Compare **all 27 original deck elements before/after in memory**
   with primary/complementary small-cell suppression. Patient-level
   keys, FPKs, volumes, and private merged cohort NEVER leave Mayo.
3. Produce a **status-only** checklist for saved cohort cardinality,
   expert LVEF, adult age and sex, and **explicitly pending**:
   clinically signed exceptions/EIMS policy, exam-to-image linkage,
   wall-motion adjudicated references and endpoint power.
4. Validate the synthetic-only regression tests. No
   \`echo_analytic\` update, \`echo_analytic_locked\` replacement,
   or cohort SQL change is performed.

### Execution in the Mayo Cloud PC

Merge the staged branch changes into the corporate \`echo-wm-mcp\`
branch and run \`git pull --ff-only\` in the Cloud PC first.

\`\`\`bash
python -m pytest -q \
  tests/test_echo_eims_first_extractor.py \
  tests/test_echo_phase2_stage2_preflight.py
\`\`\`

Fresh IPython:

\`\`\`python
from cardioai_mcp.config import load_study
from cardioai_mcp.engine import make_engine
from echo_wm_training.phase2_stage2_preflight import (
    run_phase2_stage2_preflight,
)

study = load_study()
eng = make_engine("bigquery", study)

# The first return value contains private patient-level information:
# NEVER print, save or export it.
private_whatif, safe_completeness, safe_exam_policy, readiness = (
    run_phase2_stage2_preflight(eng, study)
)

print("\nORIGINAL 27-ELEMENT WHAT-IF (NOT A REBUILD)")
print(safe_completeness.to_string(index=False))

print("\nCONSERVATIVE EIMS EXAM POLICY")
print(safe_exam_policy.to_string(index=False))

print("\nECHO NEXT-STAGE NONIMAGE READINESS")
print(readiness.to_string(index=False))
\`\`\`

The code's read-only properties do NOT make clinical data eligible
for external disclosure; follow Mayo's disclosure review, including
small-cell differences across previously released reports. Test and
BigQuery execution have not been verified yet for this new code.

## Gated operations after external dependencies resolve

**Clinical sign-off is required BEFORE applying these changes:**
- Exact model-specific required/optional element changes and
  documented completeness exceptions; overall 95% stays a
  reported secondary endpoint unless authorized otherwise.
- EIMS preferred index-echo source and the authorized method
  hierarchy; same-day Epic + EIMS handling; preferred-tier
  disagreements.
- Any approved chamber-size reference definition, or an explicit
  evaluable-subset limitation.

**Image delivery and exam matching must occur BEFORE scoring:**
- Confirm \`ECHO_TEST_FPK\` / \`ROW_SOURCE_ID\` / accession or
  other Mayo-validated identifier maps to the **exact DICOM study**.
  Same patient + date is not sufficient; two echo exams can
  occur on one day.
- Verify the locked expert EF reference and all wall-motion labels
  correspond to the images actually passed to the model.
- Obtain clinically accepted \`ref_wma\`, LAD/RCA/LCx,
  global-hypokinesis and WMSI references. Measure evaluable
  normal/abnormal denominators for endpoint-specific power.
  Additional cardiologist reading may be necessary if those
  references are not available.

**Only after approval:** Wire the agreed EIMS extraction and
clinically agreed report/reference changes into the actual
cohort builder. Perform a **controlled** before/after rebuild
and audit; re-lock the reference standard; register the
model hash and image manifest; then execute EF and wall-motion
validation scoring on correctly matched exams. Do not silently
score a partial unmatched subset as though it represented
the full held-out cohort.

## Source of truth

- \`VALIDATION_RUNBOOK.md\`: global Phase 2 methodology and
  workflow steps 1–8.
- \`RUNBOOK_ECHO_WM.md\`: echo wall-motion preparation, image
  manifest, training exclusion and validation endpoint requirements.
- \`docs/ECHO_COMPLETENESS_DECISION_BRIEF_2026-11-24.md\`: Sampson's
  gate/exception reply, source feasibility and pending signatures.
- \`config/cohorts/echo.yaml\`: currently unchanged completeness,
  source mappings, references and endpoint definitions.
