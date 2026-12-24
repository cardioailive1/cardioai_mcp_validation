"""Synthetic-only provisional EIMS/Epic crosswalk and no-write impact tests."""
from types import SimpleNamespace

import pandas as pd
import pytest

from echo_wm_training.eims_provisional_crosswalk import (
    _CANDIDATE, prepare_provisional_echo_crosswalk, run_provisional_echo_crosswalk,
)


def _inputs():
    """One record per saved patient/index-day, with mixed reasons for withholding."""
    day = "2022-01-03"
    cases = [
        # pid, stage status, saved EDV, saved ESV, candidate EDV, ESV,
        # scope, source, EIMS/other exam clocks, EIMS/other descriptions
        (1, "single_eims_other_source_review", None, None, 101., 40.,
         "unique", "47918", "10:00:45", "10:00:00", "TTE", "Echocardiogram"),
        (2, "single_eims_other_source_review", 88., None, 105., 41.,
         "unique", "47918", "10:00:14", "10:00:00", "TTE", "Transthoracic echo"),
        (3, "single_eims_other_source_review", None, None, 102., 40.,
         "unique", "47918", "10:00:45", "10:01:00", "TTE", "Transthoracic echo"),
        (4, "single_eims_other_source_review", None, None, 103., 42.,
         "competing", "47918", "10:00:45", "10:00:00", "TTE", "TTE"),
        (5, "single_eims_other_source_review", None, None, 104., 43.,
         "unique", "90001", "10:00:45", "10:00:00", "TTE", "TTE"),
        (6, "single_eims_other_source_review", None, None, 105., 44.,
         "unique", "47918", "10:00:45", "10:00:00", "TTE limited", "TTE complete"),
        (7, "single_eims_other_source_review", None, None, 106., 45.,
         "unique", "47918", None, "10:00:00", "TTE", "TTE"),
        (8, "single_eims_only_candidate", None, None, 107., 46.,
         "none", None, "10:00:45", None, "TTE", None),
        (9, "no_eims_tte", None, None, None, None,
         "none", None, None, None, None, None),
        (10, "single_eims_other_source_review", None, None, 110., None,
         "unique", "47918", "10:00:00", "10:00:00", "TTE", "TTE"),
        (11, "single_eims_other_source_review", None, None, 110., 44.,
         "unique", "47918", "10:00:45", "10:00:00", "TEE", "TTE"),
    ]
    baseline, staged, private_days, private_pairs = [], [], [], []
    for (pid, status, save_edv, save_esv, v_edv, v_esv,
         scope, source, eims_time, epic_time, desc_eims, desc_other) in cases:
        baseline.append({
            "person_id": pid, "index_date": day, "age": 50,
            "gender": "Female", "lvef_expert": 52.,
            "lv_end_diastolic_volume": save_edv,
            "lv_end_systolic_volume": save_esv,
        })
        candidate = {
            "person_id": pid, "index_date": day, "exam_status": status,
            "eims_echo_test_fpk": None if pid == 9 else f"E{pid}",
        }
        for metric, val in (
            ("lv_end_diastolic_volume", v_edv),
            ("lv_end_systolic_volume", v_esv),
        ):
            candidate[metric] = val
            candidate[metric + "_status"] = (
                "biplane_candidate" if val is not None else "no_explicit_ml"
            )
            candidate[metric + "_method_tier"] = (
                "biplane" if val is not None else None
            )
            candidate[metric + "_requires_exam_review"] = (
                status == "single_eims_other_source_review"
            )
        staged.append(candidate)
        count = 2 if scope == "unique" else 3 if scope == "competing" else (
            1 if pid in (8, 9) else 0
        )
        private_days.append({
            "person_id": pid, "index_date": day,
            "pair_scope": scope,
            "eims_test_records": 1 if status != "no_eims_tte" else 0,
            "other_test_records": (
                1 if scope == "unique" else 2 if scope == "competing"
                else 1 if pid == 9 else 0
            ),
            "total_test_records": count,
        })
        if scope in ("unique", "competing"):
            private_pairs.append({
                "person_id": pid, "index_date": day,
                "eims_fpk": f"E{pid}", "other_fpk": f"P{pid}",
                "other_source_id": source,
                "eims_datetime": (
                    f"{day} {eims_time}" if eims_time else None
                ),
                "other_datetime": (
                    f"{day} {epic_time}" if epic_time else None
                ),
                "eims_test_description": desc_eims,
                "other_test_description": desc_other,
                "competing_records": scope == "competing",
            })
    timing = SimpleNamespace(
        private_days=pd.DataFrame(private_days),
        private_pairs=pd.DataFrame(private_pairs),
    )
    return pd.DataFrame(baseline), pd.DataFrame(staged), timing


def test_provisional_pairs_are_unique_epic_tte_and_exact_minute_matches():
    base, staged, timing = _inputs()
    result = prepare_provisional_echo_crosswalk(
        base, staged, timing, small_cell=1,
    )
    status = result.private_review.set_index("person_id").review_status
    assert status.loc[1] == _CANDIDATE
    assert status.loc[2] == _CANDIDATE
    assert status.loc[10] == _CANDIDATE
    assert status.loc[3] == "TIMESTAMP_NOT_MINUTE_TRUNCATION"
    assert status.loc[4] == "COMPETING_OR_MULTIPLE_TTES"
    assert status.loc[5] == "NOT_EPIC_SOURCE"
    assert status.loc[6] == "INCOMPATIBLE_EXAM_SCOPE"
    assert status.loc[7] == "TIMESTAMP_MISSING"
    assert status.loc[8] == "NOT_CROSS_SOURCE_REVIEW"
    assert status.loc[9] == "NOT_CROSS_SOURCE_REVIEW"
    assert status.loc[11] == "EXAM_TYPE_UNVERIFIED"
    assert result.private_candidate_pairs.person_id.tolist() == [1, 2, 10]


def test_provisional_impact_is_incremental_to_conservative_and_saved_wins():
    base, staged, timing = _inputs()
    original = base.copy(deep=True)
    result = prepare_provisional_echo_crosswalk(
        base, staged, timing, small_cell=1,
    )
    pd.testing.assert_frame_equal(original, base)
    proposed = result.private_overlay.set_index("person_id")
    assert proposed.loc[1, "lv_end_diastolic_volume"] == 101.
    assert proposed.loc[1, "lv_end_systolic_volume"] == 40.
    assert pd.isna(proposed.loc[2, "lv_end_diastolic_volume"])
    assert proposed.loc[2, "lv_end_systolic_volume"] == 41.
    assert proposed.loc[8, "lv_end_diastolic_volume"] == 107.
    assert proposed.loc[10, "lv_end_diastolic_volume"] == 110.
    assert pd.isna(proposed.loc[10, "lv_end_systolic_volume"])
    impact = result.private_volume_impact.set_index("metric")
    assert impact.loc["lv_end_diastolic_volume", "saved_present"] == 1
    assert impact.loc["lv_end_diastolic_volume", "conservative_new_fills"] == 1
    assert impact.loc["lv_end_diastolic_volume", "additional_candidate_fills"] == 2
    assert impact.loc["lv_end_systolic_volume", "conservative_new_fills"] == 1
    assert impact.loc["lv_end_systolic_volume", "additional_candidate_fills"] == 2
    assert len(result.private_completeness) == 27
    assert int(result.private_completeness.required.sum()) == 19


def test_conservative_original_overlay_and_saved_values_not_replaced():
    base, staged, timing = _inputs()
    saved_before = base.copy(deep=True)
    staged_before = staged.copy(deep=True)
    timing_before = timing.private_days.copy(deep=True)
    result = prepare_provisional_echo_crosswalk(base, staged, timing)
    pd.testing.assert_frame_equal(base, saved_before)
    pd.testing.assert_frame_equal(staged, staged_before)
    pd.testing.assert_frame_equal(timing.private_days, timing_before)
    assert pd.isna(result.private_overlay.set_index("person_id").loc[
        4, "lv_end_diastolic_volume"
    ])
    assert (result.safe_candidate_summary.patient_days == "suppressed").all()
    assert result.private_review.person_id.nunique() == len(base)


def test_unique_fpk_mismatch_and_duplicate_pair_fail_closed():
    base, staged, timing = _inputs()
    wrong = staged.copy()
    wrong.loc[0, "eims_echo_test_fpk"] = "INCORRECT"
    with pytest.raises(ValueError, match="FPK"):
        prepare_provisional_echo_crosswalk(base, wrong, timing)
    base, staged, timing = _inputs()
    timing.private_pairs = pd.concat([
        timing.private_pairs, timing.private_pairs.iloc[[0]]
    ], ignore_index=True)
    with pytest.raises(ValueError, match="Ambiguous"):
        prepare_provisional_echo_crosswalk(base, staged, timing)


def test_missing_topology_or_unaligned_days_fail_closed():
    base, staged, timing = _inputs()
    timing.private_days = timing.private_days.iloc[:-1].copy()
    with pytest.raises(ValueError, match="topology|cardinality"):
        prepare_provisional_echo_crosswalk(base, staged, timing)
    base, staged, timing = _inputs()
    timing.private_days.loc[0, "total_test_records"] = 3
    result = prepare_provisional_echo_crosswalk(base, staged, timing)
    assert result.private_review.set_index("person_id").loc[
        1, "review_status"
    ] == "COMPETING_OR_MULTIPLE_TTES"


def test_type_scope_and_timestamp_hypothesis_are_not_automatic_identity():
    base, staged, timing = _inputs()
    pair = timing.private_pairs
    pair.loc[pair.person_id.eq(1), "other_test_description"] = "TTE limited"
    result = prepare_provisional_echo_crosswalk(base, staged, timing)
    assert result.private_review.set_index("person_id").loc[
        1, "review_status"
    ] == "INCOMPATIBLE_EXAM_SCOPE"
    assert "matched_exam" not in result.private_review.columns
    assert "approved" not in result.private_review.columns


def test_only_locally_screened_public_aggregates_require_disclosure_review():
    base, staged, timing = _inputs()
    result = prepare_provisional_echo_crosswalk(base, staged, timing, small_cell=1)
    assert result.safe_candidate_summary.patient_days.tolist() == ["3", "8"]
    assert set(result.safe_candidate_summary.status) == {
        "DISCLOSURE_REVIEW_REQUIRED",
    }
    assert "person_id" not in result.safe_candidate_summary
    assert "eims_fpk" not in result.safe_candidate_summary
    for label in ("lv_end_diastolic_volume", "lv_end_systolic_volume"):
        subset = result.safe_completeness.loc[
            result.safe_completeness.element.eq(label)
        ]
        assert len(subset) == 1


def test_small_incremental_gain_is_suppressed_against_previous_scenario(monkeypatch):
    import echo_wm_training.eims_provisional_crosswalk as module
    base, staged, timing = _inputs()

    # Simulate baseline-vs-provisional values independently passing their
    # local suppression test. A small crosswalk-only difference must
    # still be masked to prevent reconstruction from previous reports.
    original_suppress = module.suppress_completeness_comparison
    def permissive(_report, *, cohort_size, small_cell):
        assert cohort_size == len(base)
        return pd.DataFrame([
            {
                "element": name, "before_pct": 20.0, "after_pct": 40.0,
                "change_pp": 20.0, "after_gap_to_target_pp": -50.0,
                "status": "BELOW TARGET",
            }
            for name in ("lv_end_diastolic_volume", "lv_end_systolic_volume")
        ])
    monkeypatch.setattr(module, "suppress_completeness_comparison", permissive)
    result = prepare_provisional_echo_crosswalk(base, staged, timing, small_cell=11)
    assert (result.safe_completeness.status == "SUPPRESSED").all()
    assert result.safe_completeness.after_pct.isna().all()
    assert result.safe_completeness.change_pp.isna().all()
    monkeypatch.setattr(module, "suppress_completeness_comparison", original_suppress)


def test_runner_reuses_staged_extract_and_does_not_write(monkeypatch):
    import echo_wm_training.eims_provisional_crosswalk as module
    base, staged, timing = _inputs()
    study = {"study_id": "CA-AGENTS-VAL-PHASE2", "small_cell": 11,
             "index_start": "2022-01-01", "index_end": "2022-12-31",
             "modality": {}}
    counts = {"extract": 0, "source": 0}
    class ReadOnlyEngine:
        def read_table(self, name):
            assert name == "echo_analytic"
            return base.copy()
        def query(self, sql):
            counts["source"] += 1
            return pd.DataFrame()
        def write_table(self, *_args, **_kw):
            raise AssertionError("No write")
        def write_table_new(self, *_args, **_kw):
            raise AssertionError("No write")
        def save_view(self, *_args, **_kw):
            raise AssertionError("No write")

    def stage(_engine, _study):
        counts["extract"] += 1
        return staged.copy(), None

    monkeypatch.setattr(module, "run_eims_first_extraction_preview", stage)
    monkeypatch.setattr(
        module, "discover_echo_encounter_field",
        lambda _engine, _study: (None, "METADATA_UNAVAILABLE"),
    )
    monkeypatch.setattr(
        module, "eims_timing_encounter_rows_sql",
        lambda *_args, **_kwargs: "SELECT ROW_SOURCE_ID",
    )
    monkeypatch.setattr(
        module, "diagnose_eims_timing_encounters",
        lambda *_args, **_kwargs: timing,
    )
    result = run_provisional_echo_crosswalk(ReadOnlyEngine(), study)
    assert len(result.private_candidate_pairs) == 3
    assert counts == {"extract": 1, "source": 1}



def test_accession_gated_scenario_is_stricter_and_stays_unapproved():
    base, staged, timing = _inputs()
    p = timing.private_pairs
    p["eims_accession"] = "ACC-" + p.person_id.astype(str)
    p["other_accession"] = p["eims_accession"]
    # Matching accession with a different ID must be withheld, regardless
    # of the exact minute relationship.
    p.loc[p.person_id.eq(2), "other_accession"] = "OTHER-ACC"
    p.loc[p.person_id.eq(10), "other_accession"] = None
    restricted = prepare_provisional_echo_crosswalk(
        base, staged, timing, small_cell=1, require_shared_accession=True,
    )
    status = restricted.private_review.set_index("person_id").review_status
    assert status.loc[1] == _CANDIDATE
    assert status.loc[2] == "ACCESSION_MISSING_OR_DIFFERENT"
    assert status.loc[10] == "ACCESSION_MISSING_OR_DIFFERENT"
    assert status.loc[3] == "TIMESTAMP_NOT_MINUTE_TRUNCATION"
    assert status.loc[4] == "COMPETING_OR_MULTIPLE_TTES"
    assert restricted.private_candidate_pairs.person_id.tolist() == [1]
    # Existing single-EIMS-only candidate remains; it is NOT called
    # a verified Epic/EIMS pair.
    proposed = restricted.private_overlay.set_index("person_id")
    assert proposed.loc[1, "lv_end_diastolic_volume"] == 101.
    assert pd.isna(proposed.loc[2, "lv_end_systolic_volume"])
    assert pd.isna(proposed.loc[10, "lv_end_diastolic_volume"])
    assert proposed.loc[8, "lv_end_diastolic_volume"] == 107.
    assert "matched_exam" not in restricted.private_review
    assert "clinical_approved" not in restricted.private_review


def test_accession_gated_scenario_fails_closed_without_source_columns():
    base, staged, timing = _inputs()
    with pytest.raises(ValueError, match="pair evidence"):
        prepare_provisional_echo_crosswalk(
            base, staged, timing, require_shared_accession=True,
        )



def test_shared_accession_reused_across_candidate_patients_is_withheld():
    base, staged, timing = _inputs()
    p = timing.private_pairs
    p["eims_accession"] = "ACC-" + p.person_id.astype(str)
    p["other_accession"] = p.eims_accession
    # Cases 1 and 2 would otherwise pass all screens. Both are withheld
    # when their accession is duplicated across the candidate population.
    p.loc[p.person_id.eq(2), ["eims_accession", "other_accession"]] = "ACC-1"
    screened = prepare_provisional_echo_crosswalk(
        base, staged, timing, small_cell=1, require_shared_accession=True,
    )
    decisions = screened.private_review.set_index("person_id").review_status
    assert decisions.loc[1] == "ACCESSION_REUSED_WITHIN_COHORT"
    assert decisions.loc[2] == "ACCESSION_REUSED_WITHIN_COHORT"
    assert decisions.loc[10] == _CANDIDATE
    assert screened.private_candidate_pairs.person_id.tolist() == [10]



def test_missing_eims_accession_fallback_requires_explicit_dual_opt_in():
    base, staged, timing = _inputs()
    with pytest.raises(ValueError, match="explicit accession mode"):
        prepare_provisional_echo_crosswalk(
            base, staged, timing,
            allow_missing_eims_accession_fallback=True,
        )


def test_conditional_accession_fallback_accepts_only_missing_eims(monkeypatch):
    from echo_wm_training.eims_provisional_crosswalk import _FALLBACK_CANDIDATE

    base, staged, timing = _inputs()
    p = timing.private_pairs
    p["eims_accession"] = "ACC-" + p.person_id.astype(str)
    p["other_accession"] = p.eims_accession.copy()
    # One valid exact match, one missing EIMS with populated Epic accession.
    p.loc[p.person_id.eq(2), "eims_accession"] = None
    # Different identifiers, including when one is empty, are held.
    p.loc[p.person_id.eq(10), "other_accession"] = "NOT-MATCH"
    p.loc[p.person_id.eq(5), "eims_accession"] = None
    p.loc[p.person_id.eq(7), "eims_accession"] = None

    strict = prepare_provisional_echo_crosswalk(
        base, staged, timing, small_cell=11,
        require_shared_accession=True,
    )
    fallback = prepare_provisional_echo_crosswalk(
        base, staged, timing, small_cell=11,
        require_shared_accession=True,
        allow_missing_eims_accession_fallback=True,
    )
    decisions = fallback.private_review.set_index("person_id").review_status
    assert decisions.loc[1] == _CANDIDATE
    assert decisions.loc[2] == _FALLBACK_CANDIDATE
    assert decisions.loc[10] == "ACCESSION_CONFLICT"
    # Screening remains stronger than the absence of an accession.
    assert decisions.loc[5] == "NOT_EPIC_SOURCE"
    assert decisions.loc[7] == "TIMESTAMP_MISSING"
    assert fallback.private_candidate_pairs.person_id.tolist() == [1, 2]

    vals = fallback.private_overlay.set_index("person_id")
    # The overlay holds new fills only. Existing LVEDV=88 remains in
    # the saved baseline and must be restored by cohort expansion, not
    # copied into the staging overlay.
    assert pd.isna(vals.loc[2, "lv_end_diastolic_volume"])
    assert base.set_index("person_id").loc[2, "lv_end_diastolic_volume"] == 88.
    assert vals.loc[2, "lv_end_systolic_volume"] == 41.
    assert pd.isna(vals.loc[10, "lv_end_diastolic_volume"])
    assert pd.isna(
        strict.private_overlay.set_index("person_id").loc[
            2, "lv_end_systolic_volume"
        ]
    )
    assert set(fallback.private_review.review_status).isdisjoint(
        {"matched_exam", "clinical_approved"}
    )


def test_conditional_fallback_excludes_missing_epic_and_both_missing():
    base, staged, timing = _inputs()
    p = timing.private_pairs
    p["eims_accession"] = "ACC-" + p.person_id.astype(str)
    p["other_accession"] = p.eims_accession.copy()
    p.loc[p.person_id.eq(1), "other_accession"] = None
    p.loc[p.person_id.eq(2), ["eims_accession", "other_accession"]] = None
    selected = prepare_provisional_echo_crosswalk(
        base, staged, timing, small_cell=11,
        require_shared_accession=True,
        allow_missing_eims_accession_fallback=True,
    )
    statuses = selected.private_review.set_index("person_id").review_status
    assert statuses.loc[1] == "EPIC_ACCESSION_MISSING"
    assert statuses.loc[2] == "EPIC_ACCESSION_MISSING"
    assert selected.private_candidate_pairs.person_id.tolist() == [10]


def test_conditional_fallback_reused_epic_accession_withheld():
    base, staged, timing = _inputs()
    p = timing.private_pairs
    p["eims_accession"] = "ACC-" + p.person_id.astype(str)
    p["other_accession"] = p.eims_accession.copy()
    # Exact accession candidate + missing-EIMS candidate share Epic accession.
    p.loc[p.person_id.eq(2), "eims_accession"] = None
    p.loc[p.person_id.eq(2), "other_accession"] = "ACC-1"
    selected = prepare_provisional_echo_crosswalk(
        base, staged, timing, small_cell=11,
        require_shared_accession=True,
        allow_missing_eims_accession_fallback=True,
    )
    statuses = selected.private_review.set_index("person_id").review_status
    assert statuses.loc[1] == "ACCESSION_REUSED_WITHIN_COHORT"
    assert statuses.loc[2] == "ACCESSION_REUSED_WITHIN_COHORT"
    assert selected.private_candidate_pairs.person_id.tolist() == [10]
