# Echo Phase 2 V3: conditional missing-EIMS-accession hypothesis (2026-12-22)

## Motivation and limitations

The earlier V1/V2 source-value comparison passed four integrity checks. LVESV
coverage was 60.20% in V1 and 31.67% in accession-strict V2. The differential
check found that the lost values reflected accession exclusions; the
source-specific gap screen found EIMS-only missing accessions at least the Mayo
small-cell threshold, with the other reported categories below threshold.
For those EIMS-only missing-accession records, the existing source topology,
TTE description, minute timestamp, Epic row-source and non-competition checks
all returned True.

These observations justify an **engineering sensitivity preview**, NOT a
clinically approved exam match. Adam has not confirmed the timestamp behavior
or accession semantics. We do not yet have signed-report/DICOM linkage or
record-level LVEF agreement for the underlying examination candidates.

## Explicit opt-in rules

\`preview_provisional_echo_cohort(...,
    require_shared_accession=True,
    allow_missing_eims_accession_fallback=True)\`

Existing one-to-one, same-person/day, conventional TTE scope, absence of
competing studies, known Epic source, and exact minute-truncation rules
must pass. After that:

- Both accession values populated and normalized-identical:
  \`PROVISIONAL_ADJUDICATION_CANDIDATE\`.
- EIMS accession missing and Epic accession populated:
  \`PROVISIONAL_EIMS_ACCESSION_MISSING_CANDIDATE\`.
- Both populated but different: \`ACCESSION_CONFLICT\` (withheld).
- Epic accession missing, including both missing:
  \`EPIC_ACCESSION_MISSING\` (withheld).
- Reuse of any populated Epic accession among otherwise accepted candidates
  causes *all* candidate rows sharing it to be withheld:
  \`ACCESSION_REUSED_WITHIN_COHORT\`.

No global accession uniqueness, clinical same-study decision, signed report
or DICOM identity is inferred. The conservative EIMS-only fill path is retained.
This is an unapproved sensitivity analysis; original, V1, V2 and the independent
report pool are not changed or rewritten.

## Run synthetic tests in the Mayo terminal

    python -m pytest -q \
      tests/test_eims_provisional_crosswalk.py \
      tests/test_echo_phase2_provisional_crosswalk_cohort.py

The previous evidence snapshot saver assumes all chosen candidates have
nonblank matching EIMS/Epic accessions. **Do not reuse it to save V3
evidence**, and do not create a V3 table at this stage.

## Mayo IPython: read-only preview using initialized eng, study

    from echo_wm_training.phase2_provisional_crosswalk_cohort import (
        preview_provisional_echo_cohort,
    )
    from echo_wm_training.phase2_versioned_cohort import (
        _key_ordered, _verify_version,
    )
    import pandas as pd

    v3_preview = preview_provisional_echo_cohort(
        eng, study,
        expected_n=1500,
        require_shared_accession=True,
        allow_missing_eims_accession_fallback=True,
    )

    originals = {
        "original": _key_ordered(eng.read_table("echo_analytic")),
        "v1": _key_ordered(eng.read_table(
            "echo_analytic_phase2_eims_epic_provisional_v1"
        )),
        "v2": _key_ordered(eng.read_table(
            "echo_analytic_phase2_eims_epic_provisional_v2"
        )),
        "v3_preview": _key_ordered(v3_preview.version),
    }
    base = originals["original"]
    for name in ("v1", "v2", "v3_preview"):
        _verify_version(base, originals[name])
        assert base[["person_id", "index_date"]].equals(
            originals[name][["person_id", "index_date"]]
        )

    assert v3_preview.status == "PROVISIONAL_NOT_CLINICALLY_ADJUDICATED"
    small = max(11, int(study.get("small_cell", 11)))
    fields = ("lv_end_diastolic_volume", "lv_end_systolic_volume")
    reasons = _key_ordered(v3_preview.source_review)["review_status"]

    def volume_checks(field):
        src = {key: df[field] for key, df in originals.items()}
        def is_same(x, y):
            both = x.notna() & y.notna()
            return bool(x[both].eq(y[both]).fillna(False).all())
        gained_over_v1 = src["v3_preview"].notna() & src["v1"].isna()
        v2_lost = src["v2"].notna() & src["v3_preview"].isna()
        return {
            "field": field,
            "no_new_values_beyond_v1": not gained_over_v1.any(),
            "original_values_preserved": bool(
                src["v3_preview"][src["original"].notna()]
                .eq(src["original"][src["original"].notna()])
                .fillna(False).all()
            ),
            "shared_v1_values_unchanged": is_same(
                src["v1"], src["v3_preview"]
            ),
            "v2_only_losses_due_to_collision": bool(
                reasons[v2_lost].eq("ACCESSION_REUSED_WITHIN_COHORT").all()
            ),
        }

    print("V3 UNAPPROVED READ-ONLY PREVIEW:", v3_preview.status)
    print(pd.DataFrame([volume_checks(f) for f in fields]).to_string(index=False))

    # Comparisons to previously disclosed V1/V2 must suppress small
    # pairwise differentials as well as small present/absent counts.
    def safe_coverage(field):
        counts = [
            int(originals[k][field].notna().sum())
            for k in ("original", "v1", "v2", "v3_preview")
        ]
        n = len(base)
        if not all(
            (c == 0 or c >= small) and
            (n-c == 0 or n-c >= small)
            for c in counts
        ) or any(
            0 < abs(a-b) < small
            for i, a in enumerate(counts)
            for b in counts[i+1:]
        ):
            return "SUPPRESSED_CUMULATIVE_REVIEW_REQUIRED"
        return {
            label: round(100 * count / n, 2)
            for label, count in zip(
                ("original", "v1", "v2", "v3_preview"), counts
            )
        }

    for field in fields:
        print(field, safe_coverage(field))
    print("CLINICAL EXAM IDENTITY: NOT VERIFIED")
    print("RECORD-LEVEL LVEF AGREEMENT: NOT VERIFIED")
    print("MODEL SCORING: PROHIBITED")
    print("NO TABLES CREATED")

Any unexpected failed invariant, missing field, duplicate identity,
or unexpected substantial difference requires inspection *within Mayo*
before considering a new versioned save. The displayed coverage values
are screening-only and remain subject to cumulative disclosure review.
