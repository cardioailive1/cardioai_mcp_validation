"""Synthetic Echo report audit integration. Never touches real Mayo records."""
import math

import pandas as pd
import pytest

from annotation.auto_audit import AutoAuditor
from annotation.label_audit import sample, rule_text
from echo_wm_training.echo_report_audit_contract import (
    prepare_synthetic_echo_audit_contract,
)
from echo_wm_training.labels import parse_report


def _pool(texts=None):
    texts = texts or [
        "Normal regional wall motion. LVEF 60%.",
        "Basal inferior wall hypokinesis. LVEF 45%.",
        "Global hypokinesis. LVEF 35-40%.",
        "Possible apical akinesis cannot be excluded. LVEF 55%.",
        "Normal wall motion. Basal inferior wall hypokinesis. LVEF 50%.",
        "No wall motion described; image quality limited. LVEF 62%.",
    ]
    return pd.DataFrame({
        "person_id": [f"SIM_PERSON_{i:02}" for i in range(len(texts))],
        "index_date": ["2026-11-01"] * len(texts),
        "echo_test_fpk": [f"SIM_FPK_{i:02}" for i in range(len(texts))],
        "row_source_id": ["47918", "12315"] * ((len(texts)+1)//2),
        "echo_report": texts,
        "cohort_use": ["EXPLORATORY_REPORT_AUDIT_ONLY"] * len(texts),
        "clinical_reference_status": ["UNVERIFIED"] * len(texts),
        "dicom_match_status": ["NOT_VERIFIED"] * len(texts),
        "fixture_provenance": ["SYNTHETIC_NO_REAL_PATIENT_DATA"] * len(texts),
    }).iloc[:len(texts)]


def test_synthetic_contract_maps_only_audit_fields_and_keeps_lineage_private():
    p = _pool()
    out = prepare_synthetic_echo_audit_contract(p, expected_n=len(p))
    assert out.status == "SYNTHETIC_CONTRACT_ONLY_NOT_AUTHORIZED"
    m = out.manifest
    assert list(m.columns) == [
        "study_id", "report_text", "wma_any", "terr_lad", "terr_rca",
        "terr_lcx", "global_hypokinesis", "report_lvef",
    ]
    assert m.study_id.str.startswith("SIM_REPORT_").all()
    assert not any(c in m for c in ("person_id", "echo_test_fpk", "row_source_id"))
    assert out.private_lineage.study_id.equals(m.study_id)
    assert set(out.private_lineage.source_scope) == {
        "SYNTHETIC_SOURCE_RECORD_NOT_DICOM",
    }
    norm = m.set_index("report_text")
    assert norm.loc["Normal regional wall motion. LVEF 60%.", "wma_any"] == 0
    assert norm.loc["Basal inferior wall hypokinesis. LVEF 45%.", "terr_rca"] == 1
    assert norm.loc["Global hypokinesis. LVEF 35-40%.", "report_lvef"] == 37.5


def test_bad_source_identity_or_provenance_refused_even_if_fixture_is_marked():
    p = _pool()
    p.loc[0, "person_id"] = "301985"
    with pytest.raises(PermissionError, match="not synthetic"):
        prepare_synthetic_echo_audit_contract(p)
    p = _pool()
    p.loc[0, "echo_test_fpk"] = "1234567890"
    with pytest.raises(PermissionError, match="not synthetic"):
        prepare_synthetic_echo_audit_contract(p)
    p = _pool()
    p.loc[0, "fixture_provenance"] = "UNVERIFIED"
    with pytest.raises(PermissionError, match="non-synthetic"):
        prepare_synthetic_echo_audit_contract(p)
    p = _pool()
    p.loc[0, "clinical_reference_status"] = "APPROVED"
    with pytest.raises(ValueError, match="unverified evidence"):
        prepare_synthetic_echo_audit_contract(p)


def test_duplicate_and_missing_reports_refused_without_dropping_cases():
    p = _pool()
    p.loc[1, "echo_test_fpk"] = p.loc[0, "echo_test_fpk"]
    with pytest.raises(ValueError, match="duplicate"):
        prepare_synthetic_echo_audit_contract(p)
    p = _pool()
    p.loc[0, "echo_report"] = " "
    with pytest.raises(ValueError, match="nonblank"):
        prepare_synthetic_echo_audit_contract(p)
    p = _pool()
    with pytest.raises(ValueError, match="cardinality"):
        prepare_synthetic_echo_audit_contract(p, expected_n=5000)
    with pytest.raises(ValueError, match="Unexpected Echo study"):
        prepare_synthetic_echo_audit_contract(p, study_id="OTHER")


def test_echo_lvef_range_midpoint_is_consistent_across_parser_and_auditor():
    text = "Global hypokinesis. LVEF 35-40%."
    assert parse_report(text)["report_lvef"] == 37.5
    assert AutoAuditor("echo").read(text)["report_lvef"] == 37.5
    assert AutoAuditor("echo").read("LVEF 40 to 50%.")["report_lvef"] == 45.0
    assert AutoAuditor("mri").read("LVEF 35-40%.")["report_lvef"] == "U"
    assert AutoAuditor("echo").read("LVEF 35-40%. LVEF 60%.")["report_lvef"] == "U"
    nums = dict(rule_text("echo"))["Numbers"]
    assert "midpoint" in nums


def test_echo_triage_cannot_auto_settle_hedged_or_contradictory_synthetic_reports():
    pool = _pool()
    contract = prepare_synthetic_echo_audit_contract(pool)
    key = sample(contract.manifest, "echo", ["ds1", "ds2"], auto="triage")
    assert len(key) == len(pool)  # no silent duplicate/empty filtering
    assert key.study_id.is_unique
    by_text = key.set_index("text")
    for t in (
        "Possible apical akinesis cannot be excluded. LVEF 55%.",
        "Normal wall motion. Basal inferior wall hypokinesis. LVEF 50%.",
    ):
        assert bool(by_text.loc[t, "mandatory_human_review"])
        assert not bool(by_text.loc[t, "auto_settled"])
        assert by_text.loc[t, "auditor_1"] in ("ds1", "ds2")
    assert "auto_wma_any" in key and "aa_wma_any" in key
    assert "auto_report_lvef" in key and "aa_report_lvef" in key
    assist = sample(contract.manifest, "echo", ["ds1", "ds2"], auto="assist")
    assert assist.study_id.tolist() == key.study_id.tolist()
    assert (~assist.auto_settled).all()
    assert (assist.auditor_1 != "").all()
