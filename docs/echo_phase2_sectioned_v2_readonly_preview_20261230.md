# Echo Phase 2 — read-only section-aware V2 report-pool preview

**Prepared:** 2026-12-30
**Status:** CODE COMMITTED, MAYO TESTS NOT YET EXECUTED FOR THIS CHANGE
**Scope:** Engineering preparation only; no real adjudication, clinical reference, DICOM matching or model scoring.

## Why a separate preview is warranted

Adam/IT confirmed that a complete modern Echo report may have clinical
narrative in `FACT_ECHO_TEST.ECHO_NOTE` **and** complementary
impressions in `FACT_ECHO_TEST.ECHO_IMPRESSIONS`. The frozen independent
5,000-report pool `echo_wm_report_pool_20261211_v1` has narrative only.
The user ran a Mayo source-row reconciliation, then eleven thresholded
parser-impact screens. All showed support (each TRUE means >=11
qualified cases, not a count or adjudicated prevalence), including
added wall motion and LVEF labels, cross-section disagreement,
and newly uncertain/contradictory findings.

## New implementation

- `echo_wm_training/echo_sectioned_report_rules.py` is the shared,
  pure section-awareness and conservative-masking contract used by
  synthetic manifest construction **and** the real-source read-only preview.
  It preserves section headings and never chooses an authoritative
  value when NOTE and IMPRESSIONS conflict. That is a clinical decision.
- `echo_wm_training/echo_sectioned_v2_readonly_preview.py` reads
  only the saved 5,000 report-pool rows and the matching
  `FACT_ECHO_TEST` ECHO_NOTE/ECHO_IMPRESSIONS **inside Mayo**.
  Matching uses `ECHO_TEST_FPK` **and** `ROW_SOURCE_ID`.
  It fails closed unless all 5,000 records have identical saved/source
  notes, unique source IDs/patients, supported source systems, the
  original sampling seed and `UNVERIFIED` provenance statuses.
  It never writes tables, produces a case manifest or contacts reviewers.
- Returns *only* thresholded Boolean review signals and per-endpoint
  Boolean sampling feasibility (original narrative vs **masked** V2
  positives, hard-case topups and negative screening), including
  whether missing-LVEF topups remain feasible. Never displays raw
  reports, identifiers or unsuppressed case counts.
- Existing `annotation/label_audit.py` now retains two independent
  markers on the synthetic candidate: section review required and
  **cross-section LVEF disagreement**. It disallows automatic
  settlement of section-review cases and forces conflicting LVEF to
  **cardiologist adjudication**, even if a DS leaves the EF blank.
  The flags persist as Booleans across key.csv -> score.

The original V1 report pool and V0–V3 Echo *analytical* cohorts remain
completely unchanged. V2 in this document means a **potential future
version of the independent report-only audit pool**, not a new
validated clinical or imaging cohort.

## Mayo verification after branch synchronization

Run the synthetic regression batch:

    python -m pytest -q -rs \
      tests/test_echo_sectioned_v2_readonly_preview.py \
      tests/test_echo_sectioned_audit_candidate.py \
      tests/test_echo_report_impressions_impact.py \
      tests/test_echo_report_audit_contract.py \
      tests/test_label_audit.py \
      tests/test_echo_audit_reader_allocation_check.py

After tests pass, within the authorized Mayo IPython runtime:

    from cardioai_mcp.config import load_study
    from cardioai_mcp.engine import make_engine
    from echo_wm_training.echo_sectioned_v2_readonly_preview import (
        run_readonly_echo_sectioned_v2_preview,
    )

    study = load_study()
    eng = make_engine("bigquery", study)
    assert study["study_id"] == "CA-AGENTS-VAL-PHASE2"

    preview = run_readonly_echo_sectioned_v2_preview(eng, study)
    print("STATUS:", preview.status)
    print("RECONCILIATION:", preview.source_reconciliation)
    for k, flag in preview.evidence_flags.items():
        print(k, flag)
    for endpoint, flags in preview.quota_flags.items():
        print(endpoint, flags)
    print("SOURCE REPORT POOL: UNCHANGED")
    print("BIGQUERY WRITES: NONE")
    print("CLINICAL ADJUDICATION: PENDING AUTHORIZATION")

**Interpretation:** A TRUE means the corresponding threshold or
engineering predicate was met; FALSE never proves zero candidates.
A TRUE for all quota checks is still an **engineering feasibility
screen**, not a proof of clinical selection or independence.

## Outstanding gates before any persisted report-pool V2

1. Clinical final-report eligibility/signature and amendment semantics.
2. Source authority/allowable scope for NOTE+IMPRESSIONS (including
   studies with impressions only outside the original 5,000 pool).
3. Sampson/Dr. Tamanna report-only adjudication approval, cardiologist
   blinding mode, second-reader denominator, and full independent
   holdout attestation.
4. The saved 5,000 sample was selected through source TTE screening;
   a broader clinically signed source population may require a new
   independently selected cohort (not merely enriching the same 5,000).
5. The IT team's DICOM accession mapping correction remains pending.
   No imaging model training/evaluation is enabled.

There is **no create-only V2 write function** in this change. A
separate, signed-authorized save path must be developed and reviewed
if the clinical team approves the report-only source.
