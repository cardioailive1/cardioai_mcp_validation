"""Synthetic-only inventory of unverified Echo wall-motion reference availability."""
import pandas as pd
import pytest

from echo_wm_training.wall_motion_reference_feasibility import (
    inspect_wall_motion_reference_feasibility,
    run_wall_motion_reference_feasibility,
)


def _sample(n=100):
    rows = []
    for i in range(n):
        rows.append({
            "person_id": i + 1, "index_date": "2022-01-02",
            "ref_wma": "abnormal" if i < 20 else "normal" if i < 90 else None,
            "ref_terr_lad": "abnormal" if i < 15 else "normal" if i < 91 else None,
            "ref_terr_rca": "abnormal" if i < 15 else "normal" if i < 92 else None,
            "ref_terr_lcx": "abnormal" if i < 15 else "normal" if i < 93 else None,
            "ref_global_hypokinesis": (
                "abnormal" if i < 12 else "normal" if i < 94 else None
            ),
            "ref_wmsi": 1.5 if i < 90 else None,
        })
    return pd.DataFrame(rows)


def test_counts_usable_reference_and_binary_class_denominators_not_exam_matches():
    report = inspect_wall_motion_reference_feasibility(
        _sample(), expected_n=100, small_cell=11,
    )
    private = report.private_reference_counts.set_index("endpoint_reference")
    assert private.loc["wma", "n_usable"] == 90
    assert private.loc["wma", "n_abnormal"] == 20
    assert private.loc["wma", "n_normal"] == 70
    assert private.loc["all_five_categorical_refs", "n_usable"] == 90
    assert private.loc["global_hypokinesis", "n_usable"] == 94
    assert private.loc["wmsi", "n_usable"] == 90
    assert report.exam_match_status.startswith("NOT_VERIFIED")
    assert report.power_status.startswith("NOT_ESTIMABLE")


def test_private_small_class_and_complement_suppressed_in_safe_view():
    report = inspect_wall_motion_reference_feasibility(
        _sample(), expected_n=100, small_cell=11,
    )
    safe = report.safe_reference_counts.set_index("endpoint_reference")
    # WMA: 10 missing, small complement -> suppress counts altogether.
    assert safe.loc["wma", "status"] == "SUPPRESSED"
    assert safe.loc["wma", "n_with_usable_reference"] == "suppressed"
    # LAD: 9 missing -> similarly suppressed.
    assert safe.loc["lad_territory", "status"] == "SUPPRESSED"
    assert safe["exam_match_status"].eq("UNVERIFIED").all()


def test_absent_references_are_missing_not_zero_or_normal():
    base = _sample().drop(columns=[
        "ref_wma", "ref_terr_lad", "ref_terr_rca",
        "ref_terr_lcx", "ref_global_hypokinesis", "ref_wmsi",
    ])
    report = inspect_wall_motion_reference_feasibility(
        base, expected_n=100, small_cell=11,
    )
    assert report.private_reference_counts.n_usable.eq(0).all()
    assert report.private_reference_counts.n_missing.eq(100).all()
    assert report.power_status == "NOT_ESTIMABLE_WITHOUT_VERIFIED_EXAM_MATCH_AND_CLASS_COUNTS"


def test_invalid_class_is_unknown_not_assumed_normal():
    base = _sample()
    base.loc[0, "ref_wma"] = "indeterminate"
    result = inspect_wall_motion_reference_feasibility(
        base, expected_n=100, small_cell=11,
    )
    wma = result.private_reference_counts.set_index("endpoint_reference").loc["wma"]
    assert wma.n_usable == 89
    assert wma.n_normal == 70
    assert wma.n_abnormal == 19


def test_no_mutation_and_duplicate_person_days_rejected():
    frame = _sample()
    original = frame.copy(deep=True)
    inspect_wall_motion_reference_feasibility(
        frame, expected_n=100, small_cell=11,
    )
    pd.testing.assert_frame_equal(frame, original)
    frame.loc[1, "person_id"] = frame.loc[0, "person_id"]
    with pytest.raises(ValueError, match="duplicate"):
        inspect_wall_motion_reference_feasibility(
            frame, expected_n=100,
        )


def test_source_cohort_cardinality_check():
    with pytest.raises(ValueError, match="cardinality"):
        inspect_wall_motion_reference_feasibility(
            _sample(), expected_n=1500,
        )


def test_runner_reads_only_provisional_table(monkeypatch):
    sample = _sample(1500)
    calls = []
    class Engine:
        def read_table(self, name):
            calls.append(name)
            return sample.copy(deep=True)
        def write_table(self, *_args, **_kwargs):
            raise AssertionError("No writes allowed")
    study = {"study_id": "CA-AGENTS-VAL-PHASE2", "small_cell": 11}
    report = run_wall_motion_reference_feasibility(Engine(), study)
    assert calls == ["echo_analytic_phase2_eims_epic_provisional_v1"]
    assert report.exam_match_status.startswith("NOT_VERIFIED")
    with pytest.raises(ValueError, match="Expected named"):
        run_wall_motion_reference_feasibility(
            Engine(), study, target="echo_analytic_locked",
        )
