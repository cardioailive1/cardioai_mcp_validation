# Echo wall-motion: exploratory report audit pool

**Status:** Engineering-only source-wide eligibility and deterministic report sampling.
**Scope:** Mayo MCP only. Not a clinically accepted Phase 2 validation cohort.

The versioned Echo cohort tools preserve the same 1,500 patient-days. This
workflow screens a separate **5,000-patient** report pool, outside the original
saved Echo validation patients, because the provisional report sample did
not meet the blinded audit quotas of 300 random reports, 100 positives per
endpoint and 25 hard cases per endpoint.

## Source screening and limitations

- Adults by procedure date and recorded birth year. Conventional TTE
  descriptions only, restricted to EIMS/Epic FACT_ECHO_TEST ECHO_NOTE.
- Excludes source-days with competing TTE FPKs, conflicting report text,
  source IDs or patient keys, and FPKs mapped to multiple OMOP persons.
- Chooses one earliest eligible day per patient; deterministic hash sampling.
- Excludes every person in the saved echo_analytic validation cohort.
  Confirm any additional separately held-out populations before use.
- The broad source test-type screen is not an independently confirmed physical
  examination, signed-report or DICOM match. It does not reproduce the external
  validation deck's EF strata, other clinical exclusions or 27 elements.
- All record-level data remains private in Mayo MCP. Even boolean outputs
  require cumulative disclosure review before release.

## Test the module before querying Mayo BigQuery

    python -m pytest -q tests/test_echo_wm_exploratory_report_pool.py tests/test_wall_motion_audit_quota_screen.py

## Step 1 — read-only eligibility (does not retrieve report text)

    from echo_wm_training.echo_wm_exploratory_report_pool import (
        preview_source_eligibility,
    )
    eligibility = preview_source_eligibility(
        eng, study, target_n=5000, seed=20261211,
    )
    print(eligibility.to_string(index=False))

If target_supported is false, stop. No sampling table is created.

## Step 2 — read-only private sample and quotas (only if step 1 passed)

    from echo_wm_training.echo_wm_exploratory_report_pool import (
        preview_exploratory_report_pool,
    )
    preview = preview_exploratory_report_pool(
        eng, study, target_n=5000, seed=20261211,
    )
    print(preview.status)
    print(preview.quota_screen[[
        "endpoint",
        "random_300_target_feasible",
        "parser_positive_topup_feasible",
        "hard_case_topup_feasible",
        "audit_authorization",
    ]].to_string(index=False))

No table is created at this step. Never print, screenshot, commit or export
preview.private_sample, which contains patient IDs, exam FPKs and report text.
This screening uses the current model parser rather than clinically accepted
labels; no clinical or statistical-power conclusion follows.

## Step 3 — optional create-only restricted exploratory copy

Only with authorization to persist inside Mayo MCP, and only after all five
per-endpoint quota conditions passed:

    from echo_wm_training.echo_wm_exploratory_report_pool import (
        save_exploratory_report_pool,
    )
    name = save_exploratory_report_pool(
        eng, study, preview,
        target="echo_wm_report_pool_20261211_v1",
        acknowledge_unverified=True,
    )
    print("Created exploratory table:", name)

The save path refuses existing targets, changed source rows, failing quotas
or missing explicit acknowledgment, and uses WRITE_EMPTY. The original
echo_analytic, locked cohort, provisional comparison, frozen audit snapshot,
signed thresholds and model scoring are never changed.

Clinical audit, reference promotion and model scoring remain gated by
Sampson's signed Section 5 rules, Adam's source/exam/DICOM confirmation,
and the appropriate clinical reviewer approval. A successful exploratory
pool is not a clinically accepted reference or an unbiased validation set.
