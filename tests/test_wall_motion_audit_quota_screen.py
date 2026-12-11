"""Synthetic-only report audit quota screen tests: no Mayo data."""
import pandas as pd
import pytest

from echo_wm_training.wall_motion_audit_quota_screen import (
    screen_report_audit_quotas,
    run_report_audit_quota_screen,
)


def _sample(n=330):
    texts = (
        ["Global hypokinesis is present."] * 120
        + ["Normal regional wall motion."] * 180
        + ["Possible global hypokinesis cannot be excluded."] * 30
    )
    return pd.DataFrame({
        "person_id": list(range(1, n + 1)),
        "index_date": ["2022-04-11"] * n,
        "echo_report": (texts * ((n // len(texts)) + 1))[:n],
    })


def test_screen_does_not_produce_cases_or_clinical_truth():
    analytic = _sample()
    before = analytic.copy(deep=True)
    screen = screen_report_audit_quotas(analytic, expected_n=330)
    assert len(screen) == 5
    assert screen.random_300_target_feasible.all()
    assert screen.parser_positive_topup_feasible.all()
    assert screen.parser_unmentioned_normal.all()
    assert screen.audit_authorization.eq("PENDING_CLINICAL_REVIEW").all()
    assert not {"person_id", "index_date", "echo_report", "report_text"} & set(screen)
    pd.testing.assert_frame_equal(analytic, before)


def test_inadequate_pool_is_reported_without_writing():
    analytic = _sample(30)
    result = screen_report_audit_quotas(analytic, expected_n=30)
    assert not result.random_300_target_feasible.any()
    assert not result.parser_positive_topup_feasible.any()


def test_fail_closed_on_invalid_input():
    frame = _sample(30)
    frame.loc[1, "person_id"] = frame.loc[0, "person_id"]
    with pytest.raises(ValueError, match="duplicate"):
        screen_report_audit_quotas(frame, expected_n=30)
    frame = _sample(30)
    # Pandas may infer string[pyarrow]; allow the deliberately invalid scalar
    # to reach our validation function rather than failing on assignment.
    frame["echo_report"] = frame["echo_report"].astype(object)
    frame.loc[0, "echo_report"] = 100
    with pytest.raises(ValueError, match="Non-text"):
        screen_report_audit_quotas(frame, expected_n=30)
    with pytest.raises(ValueError, match="cardinality"):
        screen_report_audit_quotas(_sample(30), expected_n=1500)


def test_runner_reads_only_named_provisional_table():
    calls = []
    frame = _sample(1500)
    class ReadOnly:
        def read_table(self, name):
            calls.append(name)
            return frame.copy(deep=True)
        def write_table(self, *args, **kwargs):
            raise AssertionError("No database writes")
    output = run_report_audit_quota_screen(
        ReadOnly(), {"study_id": "CA-AGENTS-VAL-PHASE2"}
    )
    assert len(output) == 5
    assert calls == ["echo_analytic_phase2_eims_epic_provisional_v1"]
    with pytest.raises(ValueError, match="Unexpected Echo study"):
        run_report_audit_quota_screen(ReadOnly(), {"study_id": "wrong"})
