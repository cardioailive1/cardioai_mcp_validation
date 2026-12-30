# Echo Phase 2 — Note + Impressions impact screening

**Date:** 2026-12-30
**Scope:** Mayo-restricted engineering screen only; no clinical audit or model scoring.

## Confirmed by Mayo source metadata and user-run screens

`FACT_ECHO_TEST` contains `ECHO_TEST_FPK`, `ROW_SOURCE_ID`,
`ACCESSION_NUMBER`, `ECHO_PERFORMED_DTM`, `ECHO_NOTE`,
and `ECHO_IMPRESSIONS`. The frozen 5,000-report
`echo_wm_report_pool_20261211_v1` joins to matching source records.
The initial read-only thresholded checks showed:

- Expected saved pool size: TRUE.
- Missing source rows, duplicate source rows and narrative drift each:
  below the disclosure threshold; **not** proof of exact zero.
- Impressions present in Epic records; EIMS impressions below threshold.
- Textual wall-motion cues found in impressions only: TRUE.
- Textual LVEF cues found in impressions only: TRUE.
- Wall-motion cues in both sections: TRUE.

These are keyword screens, not clinical label acceptance.
Adam's IT clarification states that both sections may contain
complementary information. The original source-report pool used only
the narrative and remains frozen.

## New read-only label-impact module

`echo_wm_training/echo_report_impressions_impact.py` performs
exact source-record reconciliation (all 5,000 FPK/source pairs,
no duplicates or missing records and **exact** saved narrative
equality) before running the frozen parser over:

1. ECHO_NOTE alone (current saved input).
2. ECHO_IMPRESSIONS alone.
3. Section-separated ECHO_NOTE + ECHO_IMPRESSIONS.

It flags new/broader wall-motion findings, LVEF fills,
cross-section LVEF differences, cross-section wall-motion label
differences, and newly uncertain/contradictory interpretations.
**No cases are adjudicated.** If both sections report different
LVEF, the tool flags the discrepancy even when the concatenated
parser would choose the first value; it does not accept that
first value as truth. Any affected cases require separate clinical
review after authorization.

Only Boolean thresholded flags (>= max(11, study.small_cell))
are returned; all raw report text and source identifiers remain in
the Mayo engine's local runtime. FALSE means below threshold,
**not zero**.

## After syncing to Mayo

    python -m pytest -q -rs       tests/test_echo_report_impressions_impact.py       tests/test_echo_report_audit_contract.py       tests/test_label_audit.py

Then in an existing Mayo IPython session with `eng`, `study`
initialized:

    from echo_wm_training.echo_report_impressions_impact import (
        run_readonly_echo_impressions_impact,
    )

    impact = run_readonly_echo_impressions_impact(eng, study)
    print("STATUS:", impact.status)
    print("SOURCE RECONCILIATION:", impact.source_reconciliation)
    print("THRESHOLDED LABEL-IMPACT FLAGS:")
    for name, supported in impact.safe_flags.items():
        print(f"{name}: {supported}")
    print("ORIGINAL SAVED POOL:", "UNCHANGED")
    print("CLINICAL LABELS:", "NOT ADJUDICATED")
    print("BIGQUERY WRITES:", "NONE")

If the exact reconciliation fails, stop; a <11 mismatch that was
invisible in earlier threshold screens may still exist. Investigate
inside Mayo; never drop mismatched rows silently or overwrite V1.

## Further steps

- If the screen confirms actual label changes, prepare **separate
  versioned candidate report sources** with explicit section provenance
  and retained original note, preserving the 5k pool.
- Determine whether eligible source records with **impressions but
  no ECHO_NOTE** fall outside the original sample; never infer their
  number from the 5k readout.
- Clinical leadership must decide source eligibility, revision/final
  report semantics, audit reader blinding and treatment of
  cross-section conflicts before any real case sampling.
- Keep report-only QA independent from the unverified accession
  and EIMS-to-DICOM study mapping. No cohort promotion or model scoring.
