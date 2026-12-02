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
python -m pytest -q tests/test_echo_phase2_stage2_preflight.py tests/test_echo_phase2_versioned_cohort.py tests/test_echo_phase2_eims_diagnostics.py
```

These synthetic tests cover source conflicts, preservation of all existing data, small-cell suppression, expected cohort size, create-only behavior, stale-source rejection, and failure without approval.
