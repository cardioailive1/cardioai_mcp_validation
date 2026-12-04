"""Synthetic audit comparison only, no real reports or release of private labels."""
import pandas as pd
import pytest

from echo_wm_training.wall_motion_auto_label_crosscheck import (
    compare_echo_auto_labels, run_echo_auto_label_crosscheck, _safe_counts,
)


def _cohort():
    texts = (
        ["Normal regional wall motion."] * 80
        + ["Inferior wall hypokinesis is present."] * 10
        + ["Possible inferior hypokinesis cannot be excluded."] * 5
        + ["Report mentions chamber size only."] * 5
    )
    return pd.DataFrame({
        "person_id": list(range(1, 101)),
        "index_date": ["2022-01-03"] * 100,
        "echo_report": texts,
        "ref_wma": [None] * 100,
    })


def test_independent_second_reader_compares_all_five_echo_labels():
    frame = _cohort()
    output = compare_echo_auto_labels(frame, expected_n=100, small_cell=11)
    assert set(output.private_summary.endpoint) == {
        "wma_any", "terr_lad", "terr_rca", "terr_lcx",
        "global_hypokinesis",
    }
    assert (output.private_summary[
        ["agree_positive", "agree_negative", "disagree", "parser_only",
         "auditor_only", "auditor_uncertain", "both_unlabeled"]
    ].sum(axis=1) == 100).all()
    assert output.status == "RULE_BASED_READERS_ONLY_NOT_CLINICAL_REFERENCE"
    assert output.exam_match_status.startswith("NOT_VERIFIED")
    assert output.wmsi_status == "NOT_COVERED_BY_INDEPENDENT_AUTO_AUDITOR"
    assert output.private_summary.both_agreed.le(
        output.private_summary.both_labeled
    ).all()
    assert output.private_summary.both_labeled.le(
        output.private_summary.auditor_labeled
    ).all()


def test_disagreement_queue_private_no_assumed_clinical_decisions():
    output = compare_echo_auto_labels(_cohort(), expected_n=100)
    queue = output.private_disagreement_queue
    assert set(queue.columns) == {
        "person_id", "index_date", "endpoint", "parser_strict_label",
        "independent_auditor_label", "review_reason",
        "clinical_decision", "reviewer", "adjudication_rationale",
    }
    assert not {"echo_report", "report_text", "study_uid"} & set(queue)
    assert queue["clinical_decision"].isna().all()
    assert queue["reviewer"].isna().all()
    assert queue.review_reason.isin([
        "disagree", "parser_only", "auditor_only", "auditor_uncertain"
    ]).all()


def test_private_counts_not_released_when_small_complements_exist():
    frame = pd.DataFrame([{
        "endpoint": "wma_any",
        "agree_positive": 10,
        "agree_negative": 89,
        "disagree": 1,
        "parser_only": 0,
        "auditor_only": 0,
        "auditor_uncertain": 0,
        "both_unlabeled": 0,
        "parser_labeled": 100,
        "auditor_labeled": 100,
        "both_labeled": 100,
        "both_agreed": 99,
    }])
    safe = _safe_counts(frame, cohort_n=100, small_cell=11)
    assert safe.loc[0, "status"] == "SUPPRESSED"
    for k in ("both_agreed", "disagree", "parser_labeled",
              "auditor_labeled", "parser_only"):
        assert safe.loc[0, k] == "suppressed"


def test_all_unchallenged_counts_require_disclosure_review():
    frame = pd.DataFrame([{
        "endpoint": "wma_any",
        "agree_positive": 50,
        "agree_negative": 50,
        "disagree": 0,
        "parser_only": 0,
        "auditor_only": 0,
        "auditor_uncertain": 0,
        "both_unlabeled": 0,
        "parser_labeled": 100,
        "auditor_labeled": 100,
        "both_labeled": 100,
        "both_agreed": 100,
    }])
    safe = _safe_counts(frame, cohort_n=100, small_cell=11)
    assert safe.loc[0, "status"] == "DISCLOSURE_REVIEW_REQUIRED"
    assert safe.loc[0, "both_agreed"] == "100"
    assert safe.loc[0, "disagree"] == "0"


def test_no_source_mutation_and_duplicate_or_missing_keys_fail_closed():
    frame = _cohort()
    before = frame.copy(deep=True)
    compare_echo_auto_labels(frame, expected_n=100)
    pd.testing.assert_frame_equal(frame, before)
    frame.loc[1, "person_id"] = frame.loc[0, "person_id"]
    with pytest.raises(ValueError, match="duplicate"):
        compare_echo_auto_labels(frame, expected_n=100)
    frame = _cohort()
    frame.loc[0, "index_date"] = None
    with pytest.raises(ValueError, match="patient-day"):
        compare_echo_auto_labels(frame, expected_n=100)


def test_no_report_column_or_incorrect_cohort_size_rejected():
    with pytest.raises(ValueError, match="report"):
        compare_echo_auto_labels(
            _cohort().drop(columns="echo_report"),
            expected_n=100,
        )
    with pytest.raises(ValueError, match="cardinality"):
        compare_echo_auto_labels(_cohort(), expected_n=1500)


def test_runner_reads_only_named_provisional_cohort():
    cohort = _cohort()
    cohort = pd.concat([cohort] * 15, ignore_index=True)
    cohort["person_id"] = range(1, 1501)
    calls = []
    class ReadOnly:
        def read_table(self, name):
            calls.append(name)
            return cohort.copy(deep=True)
        def write_table(self, *_args, **_kwargs):
            raise AssertionError("No write allowed")
        def write_table_new(self, *_args, **_kwargs):
            raise AssertionError("No write allowed")
    study = {"study_id": "CA-AGENTS-VAL-PHASE2", "small_cell": 11}
    result = run_echo_auto_label_crosscheck(ReadOnly(), study)
    assert len(result.private_summary) == 5
    assert calls == ["echo_analytic_phase2_eims_epic_provisional_v1"]
    with pytest.raises(ValueError, match="Cannot run"):
        run_echo_auto_label_crosscheck(
            ReadOnly(), study, target="echo_analytic_locked",
        )
