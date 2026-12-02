"""Synthetic, no-write EIMS-vs-other-source examination identity tests."""
import pandas as pd
import pytest

from cardioai_mcp.config import load_study
from echo_wm_training.eims_exam_identity_diagnostic import (
    _screen_clinical_identity_groups, diagnose_eims_exam_identity,
    eims_other_source_identity_rows_sql, run_eims_exam_identity_diagnostic,
)


def _fixtures():
    # Seven EIMS-plus-other-source review days, one EIMS-only day.
    # row: pid, EIMS accession/order, source accession/order, source time
    specs = [
        (1, "A1", "O1", "A1", "O1", "10:00:30", "47918"),
        (2, "A2", "O2", "DIFFERENT", "O2", "10:00:20", "47918"),
        (3, "A3", "O3", "B3", "P3", "10:00:15", "47918"),
        (4, "A4", "O4", "A4", "O4", "12:10:00", "47918"),
        (5, None, None, None, None, "10:00:10", "47918"),
        (6, "A6", "O6", "A6", "O6", "10:00:10", "47918"),
        (7, "A7", "O7", "A7", "O7", "10:00:10", None),
    ]
    baseline, stage, ttes = [], [], []
    day = "2022-01-03"
    for pid, acc_e, ord_e, acc_o, ord_o, time_o, other_source in specs:
        saved_edv = 95. if pid == 3 else None
        baseline.append({
            "person_id": pid, "index_date": day,
            "lv_end_diastolic_volume": saved_edv,
            "lv_end_systolic_volume": None,
        })
        row = {
            "person_id": pid, "index_date": day,
            "eims_echo_test_fpk": f"E{pid}",
            "exam_status": "single_eims_other_source_review",
        }
        for metric, value in (
            ("lv_end_diastolic_volume", float(100 + pid)),
            ("lv_end_systolic_volume", float(40 + pid)),
        ):
            row[metric] = value
            row[metric + "_status"] = "biplane_candidate"
            row[metric + "_method_tier"] = "biplane"
            row[metric + "_requires_exam_review"] = True
        stage.append(row)
        ttes.extend([
            {
                "person_id": pid, "index_date": day, "echo_test_fpk": f"E{pid}",
                "exam_datetime": f"{day} 10:00:00",
                "accession_number": acc_e, "order_proc_id": ord_e,
                "test_row_source_id": "12315",
            },
            {
                "person_id": pid, "index_date": day, "echo_test_fpk": f"O{pid}",
                "exam_datetime": f"{day} {time_o}",
                "accession_number": acc_o, "order_proc_id": ord_o,
                "test_row_source_id": other_source,
            },
        ])
    # Case 6: even a plausible shared identifier is ambiguous with
    # an additional distinct conventional TTE.
    ttes.append({
        "person_id": 6, "index_date": day, "echo_test_fpk": "X6",
        "exam_datetime": f"{day} 11:00:00",
        "accession_number": "X6", "order_proc_id": "Z6",
        "test_row_source_id": "47918",
    })
    baseline.append({
        "person_id": 8, "index_date": day,
        "lv_end_diastolic_volume": None, "lv_end_systolic_volume": None,
    })
    row = {"person_id": 8, "index_date": day,
           "eims_echo_test_fpk": "E8",
           "exam_status": "single_eims_only_candidate"}
    for metric in ("lv_end_diastolic_volume", "lv_end_systolic_volume"):
        row[metric] = 80.
        row[metric + "_status"] = "biplane_candidate"
        row[metric + "_method_tier"] = "biplane"
        row[metric + "_requires_exam_review"] = False
    stage.append(row)
    ttes.append({
        "person_id": 8, "index_date": day, "echo_test_fpk": "E8",
        "exam_datetime": f"{day} 10:00:00",
        "accession_number": "A8", "order_proc_id": "O8",
        "test_row_source_id": "12315",
    })
    return pd.DataFrame(baseline), pd.DataFrame(stage), pd.DataFrame(ttes)


def test_eims_cross_source_identity_requires_strong_uncrossed_evidence():
    base, candidates, ttes = _fixtures()
    result = diagnose_eims_exam_identity(base, candidates, ttes, small_cell=1)
    cases = result.private_cases.set_index("person_id")
    assert len(cases) == 7  # the EIMS-only day is not classified
    expected = {
        1: "shared_identifier_close_time_candidate",
        2: "conflicting_identifiers",
        3: "distinct_identifier_evidence",
        4: "shared_identifier_time_review",
        5: "insufficient_identity_evidence",
        6: "multiple_other_source_tests",
        7: "unknown_other_source",
    }
    assert cases.classification.to_dict() == expected
    assert len(result.private_pairs) == 8
    one = result.private_pairs.loc[
        result.private_pairs.person_id.eq(1)
    ].iloc[0]
    assert bool(one.shared_accession)
    assert bool(one.shared_order)
    assert one.timestamp_distance_seconds == 30
    assert one.other_source_type == "Epic"
    assert bool(cases.loc[1, "lv_end_diastolic_volume_withheld_missing"])
    assert not bool(cases.loc[3, "lv_end_diastolic_volume_withheld_missing"])
    assert result.private_exam_summary.patient_days.sum() == 7
    assert result.private_volume_impact.loc[
        result.private_volume_impact.metric.eq("lv_end_diastolic_volume"),
        "patient_days",
    ].sum() == 6
    assert result.private_volume_impact.loc[
        result.private_volume_impact.metric.eq("lv_end_systolic_volume"),
        "patient_days",
    ].sum() == 7


def test_three_clinical_groups_reconcile_to_detailed_statuses_and_impacts():
    base, candidates, ttes = _fixtures()
    result = diagnose_eims_exam_identity(base, candidates, ttes, small_cell=1)
    exam = result.private_clinical_exam_summary.set_index("clinical_group")
    assert exam.patient_days.to_dict() == {
        "potential_same_examination": 2,
        "evidence_of_separate_examinations": 2,
        "unresolved_examination_identity": 3,
    }
    impact = result.private_clinical_volume_impact.pivot(
        index="clinical_group", columns="metric", values="patient_days"
    )
    assert impact.loc["potential_same_examination",
                      "lv_end_diastolic_volume"] == 2
    assert impact.loc["evidence_of_separate_examinations",
                      "lv_end_diastolic_volume"] == 1
    assert impact.loc["unresolved_examination_identity",
                      "lv_end_diastolic_volume"] == 3
    assert impact["lv_end_diastolic_volume"].sum() == 6
    assert impact["lv_end_systolic_volume"].sum() == 7
    assert result.safe_clinical_exam_summary.status.eq(
        "DISCLOSURE_REVIEW_REQUIRED"
    ).all()


def _group_case_frame(group_sizes=(30, 30, 30), volumes=(15, 15)):
    classifications = (
        "shared_identifier_close_time_candidate",
        "conflicting_identifiers",
        "insufficient_identity_evidence",
    )
    cases = []
    for classification, size in zip(classifications, group_sizes):
        for i in range(size):
            cases.append({
                "classification": classification,
                "lv_end_diastolic_volume_withheld_missing": i < volumes[0],
                "lv_end_systolic_volume_withheld_missing": i < volumes[1],
            })
    return pd.DataFrame(cases)


def test_three_group_release_works_when_counts_and_complements_are_safe():
    cases = _group_case_frame()
    _, _, safe_exam, safe_volume = _screen_clinical_identity_groups(
        cases, small_cell=11,
    )
    assert safe_exam.patient_days.tolist() == ["30", "30", "30"]
    assert safe_exam.status.eq("DISCLOSURE_REVIEW_REQUIRED").all()
    assert safe_volume.patient_days.tolist() == ["15"] * 6
    assert safe_volume.status.eq("DISCLOSURE_REVIEW_REQUIRED").all()


def test_small_volume_subgroups_do_not_hide_safe_examination_groups():
    cases = _group_case_frame(volumes=(29, 30))
    _, _, safe_exam, safe_volume = _screen_clinical_identity_groups(
        cases, small_cell=11,
    )
    assert safe_exam.patient_days.tolist() == ["30", "30", "30"]
    assert safe_exam.status.eq("DISCLOSURE_REVIEW_REQUIRED").all()
    assert set(safe_volume.patient_days) == {"suppressed"}
    assert safe_volume.status.eq("SUPPRESSED").all()


def test_small_metric_difference_triggers_conservative_impact_suppression():
    cases = _group_case_frame(volumes=(15, 16))
    _, _, safe_exam, safe_volume = _screen_clinical_identity_groups(
        cases, small_cell=11,
    )
    assert safe_exam.status.eq("DISCLOSURE_REVIEW_REQUIRED").all()
    assert safe_volume.status.eq("SUPPRESSED").all()


def test_small_exam_group_suppresses_all_three_clinical_counts():
    cases = _group_case_frame(group_sizes=(5, 30, 30), volumes=(2, 2))
    _, _, safe_exam, safe_volume = _screen_clinical_identity_groups(
        cases, small_cell=11,
    )
    assert set(safe_exam.patient_days) == {"suppressed"}
    assert set(safe_volume.patient_days) == {"suppressed"}


def test_zero_group_and_invalid_group_mapping():
    cases = _group_case_frame(group_sizes=(0, 30, 30), volumes=(15, 15))
    _, _, exam, impact = _screen_clinical_identity_groups(
        cases, small_cell=11,
    )
    assert exam.patient_days.iloc[0] == "0"
    assert impact.status.eq("DISCLOSURE_REVIEW_REQUIRED").all()
    cases.loc[0, "classification"] = "UNRECOGNIZED"
    with pytest.raises(ValueError, match="Unrecognized"):
        _screen_clinical_identity_groups(cases, small_cell=11)


def test_identity_requires_actual_identifier_not_near_timestamp():
    base, candidates, ttes = _fixtures()
    # Timestamp 15s apart with different ACC and ORD must not be an
    # identity match, regardless of temporal proximity.
    result = diagnose_eims_exam_identity(base, candidates, ttes, small_cell=1)
    row = result.private_cases.set_index("person_id").loc[3]
    assert row.classification == "distinct_identifier_evidence"


@pytest.mark.parametrize("missing_id", [None, pd.NA, float("nan"), ""])
def test_both_missing_identifiers_are_not_distinct_evidence(missing_id):
    base, candidates, ttes = _fixtures()
    # The pair's timestamps differ by just 10 seconds; no identifier
    # evidence exists, regardless of how pandas represents nulls.
    mask = ttes.person_id.eq(5)
    ttes.loc[mask, "accession_number"] = missing_id
    ttes.loc[mask, "order_proc_id"] = missing_id
    result = diagnose_eims_exam_identity(
        base, candidates, ttes, small_cell=1,
    )
    classification = result.private_cases.set_index("person_id").loc[
        5, "classification"
    ]
    assert classification == "insufficient_identity_evidence"
    pair = result.private_pairs.loc[
        result.private_pairs.person_id.eq(5)
    ].iloc[0]
    assert not bool(pair.shared_accession)
    assert not bool(pair.shared_order)
    assert not bool(pair.different_accession)
    assert not bool(pair.different_order)


def test_one_sided_missing_identifiers_are_not_distinct_evidence():
    base, candidates, ttes = _fixtures()
    # One side has identifying data; the other does not. This does not
    # prove either a match or a difference.
    mask = ttes.person_id.eq(5)
    ttes.loc[mask & ttes.echo_test_fpk.eq("E5"), "accession_number"] = "A5"
    ttes.loc[mask & ttes.echo_test_fpk.eq("E5"), "order_proc_id"] = "O5"
    result = diagnose_eims_exam_identity(
        base, candidates, ttes, small_cell=1,
    )
    pair = result.private_pairs.loc[
        result.private_pairs.person_id.eq(5)
    ].iloc[0]
    assert pair.comparison == "insufficient_identity_evidence"
    assert not bool(pair.different_accession)
    assert not bool(pair.different_order)


def test_duplicate_exact_rows_are_ignored_and_order_independent():
    base, candidates, ttes = _fixtures()
    first = diagnose_eims_exam_identity(base, candidates, ttes, small_cell=1)
    shuffled = pd.concat([ttes.iloc[::-1], ttes.iloc[[0]]], ignore_index=True)
    second = diagnose_eims_exam_identity(
        base.iloc[::-1], candidates.iloc[::-1], shuffled, small_cell=1,
    )
    one = first.private_cases.set_index("person_id").sort_index()
    two = second.private_cases.set_index("person_id").sort_index()
    pd.testing.assert_frame_equal(one, two)


def test_conflicting_test_provenance_and_staged_fpk_fail_closed():
    base, candidates, ttes = _fixtures()
    bad = ttes.copy()
    row = bad.iloc[[0]].copy()
    row["test_row_source_id"] = "47918"
    bad = pd.concat([bad, row], ignore_index=True)
    with pytest.raises(ValueError, match="Conflicting metadata"):
        diagnose_eims_exam_identity(base, candidates, bad)
    bad_stage = candidates.copy()
    bad_stage.loc[0, "eims_echo_test_fpk"] = "WRONG"
    with pytest.raises(ValueError, match="Staged EIMS FPK"):
        diagnose_eims_exam_identity(base, bad_stage, ttes)


def test_multiple_other_tests_never_claim_unique_match():
    base, candidates, ttes = _fixtures()
    result = diagnose_eims_exam_identity(base, candidates, ttes)
    classification = result.private_cases.set_index("person_id").loc[
        6, "classification"
    ]
    assert classification == "multiple_other_source_tests"


def test_disclosure_control_jointly_suppresses_small_volume_categories():
    base, candidates, ttes = _fixtures()
    result = diagnose_eims_exam_identity(base, candidates, ttes, small_cell=3)
    for frame in (result.safe_exam_summary, result.safe_volume_impact):
        assert set(frame.patient_days) == {"suppressed"}
        assert (frame.status == "SUPPRESSED").all()
        assert "person_id" not in frame
        assert "echo_test_fpk" not in frame
    open_result = diagnose_eims_exam_identity(
        base, candidates, ttes, small_cell=1,
    )
    assert (open_result.safe_exam_summary.status
            == "DISCLOSURE_REVIEW_REQUIRED").all()


def test_cohort_identity_and_numeric_values_never_mutated():
    base, candidates, ttes = _fixtures()
    before_b, before_c, before_t = (
        base.copy(deep=True), candidates.copy(deep=True), ttes.copy(deep=True),
    )
    diagnose_eims_exam_identity(base, candidates, ttes)
    pd.testing.assert_frame_equal(base, before_b)
    pd.testing.assert_frame_equal(candidates, before_c)
    pd.testing.assert_frame_equal(ttes, before_t)


def test_scoped_query_uses_test_fpk_and_original_tte_fields():
    study = load_study()
    sql = eims_other_source_identity_rows_sql(
        study["modality"], start="2022-01-01", end="2022-12-31",
    )
    assert "WITH tte AS" in sql
    assert "ORDER_PROC_ID" in sql
    assert "ACCESSION_NUMBER" in sql
    assert "ECHO_PERFORMED_DTM" in sql
    assert "ROW_SOURCE_ID" in sql
    assert "echo_test_fpk" in sql
    assert "JOIN" in sql


def test_runner_is_read_only_and_uses_staged_candidates(monkeypatch):
    import echo_wm_training.eims_exam_identity_diagnostic as module

    base, candidates, tests = _fixtures()
    study = load_study()

    class ReadOnlyEngine:
        def read_table(self, table):
            assert table == "echo_analytic"
            return base.copy()

        def query(self, sql):
            assert "ROW_SOURCE_ID" in sql
            return tests.copy()

        def write_table(self, *_a, **_kw):
            raise AssertionError("identity diagnostic must not write")

        def save_view(self, *_a, **_kw):
            raise AssertionError("identity diagnostic must not persist views")

        def write_table_new(self, *_a, **_kw):
            raise AssertionError("identity diagnostic must not create a cohort")

    monkeypatch.setattr(
        module, "run_eims_first_extraction_preview",
        lambda _engine, _study: (candidates.copy(), None),
    )
    result = run_eims_exam_identity_diagnostic(ReadOnlyEngine(), study)
    assert result.private_exam_summary.patient_days.sum() == 7
    assert (result.safe_exam_summary.status == "SUPPRESSED").all()
    assert len(result.private_clinical_exam_summary) == 3
    assert len(result.safe_clinical_volume_impact) == 6
