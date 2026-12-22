# Echo Phase 2 — time-sensitive provisional accession preservation (2026-12-22)

**Decision:** preserve a separately versioned engineering *hypothesis* cohort now
while awaiting Adam's source-system response. Do not assert that Adam verified
accession uniqueness, Epic/EIMS performed-time derivation, clinical exam
equivalence, final signed-report semantics, DICOM image identity, or any
clinically approved wall-motion reference.

## Existing Mayo datasets (unchanged)

- \`echo_analytic\` — original 1,500-patient-day baseline.
- \`echo_analytic_phase2_eims_epic_provisional_v1\` — existing unapproved
  volume overlay, kept for comparison.
- \`echo_wm_report_pool_20261211_v1\` — independent 5,000-patient exploratory
  source report audit pool, previously integrity- and quota-screened.
- Do not promote these to signed/model-scored validation datasets.

## New create-only snapshots (proposed, not executed by GitHub changes)

- \`echo_analytic_phase2_eims_epic_provisional_v2\`
- \`echo_phase2_accession_evidence_20261222_v1\`

V2 starts from the original 1,500-day keys, not the existing V1 table.
It conservatively retains existing filled cohort values and may fill only
missing LVEDV/LVESV from the existing EIMS-first extraction. Cross-source
EIMS/Epic candidates require the original one-to-one patient/date scope,
compatible TTE descriptions, no third-source or repeat TTE, exact Epic
timestamp = EIMS floor-to-minute AND nonblank matching normalized
\`ACCESSION_NUMBER\` values. This is the **observed engineering hypothesis**,
not clinical identity. The earlier single-EIMS-only conservative population
remains unchanged and unverified. No unverified DICOM or final report
crosswalk is asserted.

The evidence snapshot retains restricted patient/day, raw EIMS/Epic source
FPKs, accessions, exam timestamps, source description, and
\`review_status\`/withholding reasons for later reconciliation. Every row
has explicit UNVERIFIED/PENDING markers; scoring is PROHIBITED. Sensitive
rows stay in Mayo MCP.

## Tests — first

    python -m pytest -q \
      tests/test_eims_provisional_crosswalk.py \
      tests/test_echo_phase2_provisional_crosswalk_cohort.py \
      tests/test_echo_phase2_accession_evidence_snapshot.py

**Stop on any failure.** Ensure all three changed modules and all tests
have been synchronized to the Mayo working branch.

## Read-only preview — in Mayo IPython

    from echo_wm_training.phase2_provisional_crosswalk_cohort import (
        preview_provisional_echo_cohort,
    )
    from echo_wm_training.phase2_accession_evidence_snapshot import (
        prepare_source_evidence_snapshot,
    )

    v2 = preview_provisional_echo_cohort(
        eng, study, expected_n=1500, require_shared_accession=True,
    )
    ev = prepare_source_evidence_snapshot(v2, expected_n=1500)

    print("V2 PREVIEW STATUS:", v2.status)
    print("EVIDENCE PREVIEW STATUS:", ev.status)
    print("READINESS:", v2.readiness.status.tolist())
    print("CANDIDATE SUMMARY:")
    print(v2.safe_candidate_summary.to_string(index=False))
    print("COMPLETENESS SCREEN:")
    print(v2.safe_completeness[
        ["element", "status"]
    ].to_string(index=False))

Do not print \`v2\`, \`ev\`, \`v2.version\`, \`v2.overlay\`,
\`v2.source_review\`, \`ev.private_evidence\` or their private identifiers.
Check all suppressed/aggregated outputs against Mayo cumulative disclosure
rules before sharing them outside the MCP workspace. Do not infer matching
LVEF from missing source columns.

## Optional create-only save — only if synthetic tests AND preview pass

    from echo_wm_training.phase2_provisional_crosswalk_cohort import (
        save_provisional_echo_cohort,
    )
    from echo_wm_training.phase2_accession_evidence_snapshot import (
        save_source_evidence_snapshot,
    )

    cohort_name = save_provisional_echo_cohort(
        eng, study, v2,
        target="echo_analytic_phase2_eims_epic_provisional_v2",
        acknowledge_unapproved=True,
    )
    evidence_name = save_source_evidence_snapshot(
        eng, study, ev,
        target="echo_phase2_accession_evidence_20261222_v1",
        acknowledge_unverified=True,
    )
    print("CREATED PROVISIONAL COHORT:", cohort_name)
    print("CREATED RESTRICTED EVIDENCE:", evidence_name)

Both saves use \`write_table_new\`/WRITE_EMPTY (no overwrite) and
verify persisted data on readback. The two writes are **not transactional
as a pair**; if the first succeeds and the second fails, keep the first
immutable, inspect the failure and use a **new evidence version** if
necessary. Never delete or overwrite to force them to match.

## Recover a successful create followed by nullable-boolean readback error

The BigQuery WRITE_EMPTY operation completes **before** the source-evidence
readback assertion. If a load succeeded but an assertion reported
`Saved evidence differs from preview`, do **not** rerun either save,
drop the evidence table, or create a replacement version. An Arrow-backed
BigQuery BooleanDtype may return nullable boolean `<NA>` for source
`np.nan`; pandas does not consider these equal in a mixed `object`
column even with `check_dtype=False`.

Commit `a1d2abdc` added `verify_existing_source_evidence_snapshot()`
and normalizes only `competing_records` to nullable BooleanDtype.
Actual `False` versus missing, real accession/FPK/timestamp differences,
and changed clinical gates still fail. Once synced, in **the same MCP
IPython session** with `eng`, `v2`, `evidence` still present:

    import importlib
    import echo_wm_training.phase2_accession_evidence_snapshot as snapshot_mod
    importlib.reload(snapshot_mod)

    cohort_target = "echo_analytic_phase2_eims_epic_provisional_v2"
    evidence_target = "echo_phase2_accession_evidence_20261222_v1"

    print("COHORT_EXISTS:", eng.table_exists(eng.work_name(cohort_target)))
    print("EVIDENCE_EXISTS:", eng.table_exists(eng.work_name(evidence_target)))

    if eng.table_exists(eng.work_name(evidence_target)):
        print(snapshot_mod.verify_existing_source_evidence_snapshot(
            eng, evidence, target=evidence_target,
        ))

After a success, use the already described post-save checks; don't
write again. If it still fails, **stop** and examine differences locally
in Mayo, without publishing patient-level or source values. Do not call
a false/null discrepancy equivalent, and do not bypass verification.

## Immediate post-save read-only checks

    original = eng.read_table("echo_analytic")
    saved_v2 = eng.read_table("echo_analytic_phase2_eims_epic_provisional_v2")
    saved_ev = eng.read_table("echo_phase2_accession_evidence_20261222_v1")
    from echo_wm_training.phase2_versioned_cohort import (
        _verify_version, _verify_original_unchanged,
    )

    _verify_original_unchanged(v2.baseline, original)
    _verify_version(original, saved_v2)
    print("COHORT KEYS AND NON-VOLUME FIELDS: CHECK_OK")
    print("REVIEW STATUS:", ev.status)
    print("SAVED EVIDENCE ROWS MATCH PREVIEW:", len(saved_ev) == len(ev.private_evidence))

The evidence save already performs exact readback comparison. The final
row-count boolean is an additional non-disclosive check, not a substitute.

## Still blocked after preservation

- No clinical truth/ref promotion, no final signed-report assertion.
- No exam-to-DICOM match or image model scoring.
- Adam still needs to confirm accession namespace/uniqueness, timestamp
  transformation, source result coverage, and final report version.
- Sampson's signed Section 5 rules (same patient/day TTE scope, record-level
  LVEF agreement within 1 point where available, 50-pair clinical review,
  full clinical adjudication) stay unchanged.
- If Adam contradicts the hypothesis, **rebuild a new candidate version**
  from frozen source evidence under the corrected rule; do not silently
  repurpose the saved V2 or call it approved.

This preserves candidate data *now* while being explicit about what still
has not been verified by Mayo or clinicians.
