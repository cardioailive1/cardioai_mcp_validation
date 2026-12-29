"""Synthetic only: no Mayo identifiers, source text, sheets or database writes."""
import pandas as pd
import pytest

from annotation.label_audit import sample
from echo_wm_training.echo_audit_reader_allocation_check import (
    inspect_synthetic_echo_reader_allocation,
)
from echo_wm_training.echo_report_audit_contract import (
    prepare_synthetic_echo_audit_contract,
)
from tests.test_echo_report_audit_contract import _pool


def _key(mode):
    manifest = prepare_synthetic_echo_audit_contract(_pool()).manifest
    return sample(manifest, "echo", ["ds1", "ds2"], auto=mode)


@pytest.mark.parametrize("mode", ["triage", "assist"])
def test_reader_allocation_discloses_denominator_without_case_counts(mode):
    out = inspect_synthetic_echo_reader_allocation(_key(mode))
    assert out.status == "ENGINEERING_ONLY_CLINICAL_DENOMINATOR_NOT_SIGNED"
    assert out.findings["sampler_allocation_consistent"]
    assert out.findings["mandatory_human_review_respected"]
    assert out.findings["second_reader_fraction"] == 0.20
    assert out.findings["second_reader_denominator"] == (
        "HUMAN_READ_REPORTS_NOT_ALL_SAMPLED_REPORTS"
    )
    assert not out.findings["browser_notebook_proposed_value_display_is_blinded"]
    assert out.findings["cardiologist_blinded_spreadsheet_available"]
    assert not out.findings["clinical_audit_authorized"]
    assert not any("count" in name or "patient" in name
                   for name in out.findings)


def test_all_assist_reports_are_human_read():
    assert inspect_synthetic_echo_reader_allocation(
        _key("assist")
    ).findings["all_selected_reports_human_read"]


def test_missing_human_reader_for_uncertain_report_fails_closed():
    key = _key("triage")
    ix = key.index[key.mandatory_human_review][0]
    key.loc[ix, "auditor_1"] = ""
    with pytest.raises(ValueError, match="auto-settled"):
        inspect_synthetic_echo_reader_allocation(key)


def test_duplicate_or_unblinded_second_reader_is_rejected():
    key = _key("assist")
    ix = key.index[0]
    key.loc[ix, "auditor_2"] = key.loc[ix, "auditor_1"]
    with pytest.raises(ValueError, match="Invalid blinded second-reader"):
        inspect_synthetic_echo_reader_allocation(key)


def test_unknown_real_case_identifiers_never_accepted():
    key = _key("triage")
    key.loc[key.index[0], "study_id"] = "mayo-physical-study-123"
    with pytest.raises(PermissionError, match="Only synthetic"):
        inspect_synthetic_echo_reader_allocation(key)


def test_second_reader_allocation_mismatch_is_detected():
    key = _key("assist")
    key["auditor_2"] = ""
    with pytest.raises(ValueError, match="Second-reader count"):
        inspect_synthetic_echo_reader_allocation(key)
