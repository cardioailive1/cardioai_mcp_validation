"""Synthetic-only sectioned Echo report QA tests; no Mayo data access."""
import math

import numpy as np
import pandas as pd
import pytest

from annotation.label_audit import sample, resolve
from echo_wm_training.echo_sectioned_audit_candidate import (
    prepare_synthetic_sectioned_echo_candidate,
)


def _pool():
    notes = [
        "LVEF 55%.",  # missing wall-motion interpretation in ECHO_NOTE
        "Basal inferior wall hypokinesis. LVEF 50%.",
        "Normal regional wall motion. LVEF 60%.",
        "Normal regional wall motion. LVEF 60%.",
        "No wall motion statement. LVEF 45%.",
        "Basal inferior wall hypokinesis. LVEF 55%.",
    ]
    impressions = [
        "Basal inferior wall hypokinesis.",
        "Basal anterior wall hypokinesis.",
        "Basal inferior wall hypokinesis.",
        "LVEF 40%.",
        None,
        "Basal inferior wall hypokinesis. LVEF 55%.",
    ]
    n = len(notes)
    return pd.DataFrame({
        "person_id": [f"SIM_PERSON_{i}" for i in range(n)],
        "index_date": ["2026-11-01"] * n,
        "echo_test_fpk": [f"SIM_FPK_{i}" for i in range(n)],
        "row_source_id": ["47918"] * n,
        "echo_report": notes,
        "echo_impressions": impressions,
        "cohort_use": ["EXPLORATORY_REPORT_AUDIT_ONLY"] * n,
        "clinical_reference_status": ["UNVERIFIED"] * n,
        "dicom_match_status": ["NOT_VERIFIED"] * n,
        "fixture_provenance": ["SYNTHETIC_NO_REAL_PATIENT_DATA"] * n,
    })


def test_sectioned_contract_preserves_both_evidence_sections_and_private_lineage():
    source = _pool()
    out = prepare_synthetic_sectioned_echo_candidate(source, expected_n=len(source))
    assert out.status == "SYNTHETIC_SECTIONED_REPORT_ONLY_NOT_AUTHORIZED"
    assert out.manifest.study_id.is_unique
    assert len(out.manifest) == len(source)
    assert "person_id" not in out.manifest
    assert "echo_test_fpk" not in out.manifest
    assert "source_id" not in out.manifest
    assert "echo_test_fpk" in out.private_lineage
    assert "[ECHO_NOTE]" in out.manifest.loc[0, "report_text"]
    assert "[ECHO_IMPRESSIONS]" in out.manifest.loc[0, "report_text"]
    assert "[ECHO_IMPRESSIONS]" not in out.manifest.loc[4, "report_text"]


def test_complementary_wall_motion_adds_proposed_label_but_requires_human():
    out = prepare_synthetic_sectioned_echo_candidate(_pool())
    row = out.manifest.iloc[0]
    assert row["source_section_review_required"]
    assert row["terr_rca"] == 1
    assert row["wma_any"] == 1


def test_disagreeing_territories_and_current_study_contradiction_are_masked():
    out = prepare_synthetic_sectioned_echo_candidate(_pool())
    # Both sections describe an abnormality, but in different territories;
    # do not assume an auto-union yields an accepted reference.
    r = out.manifest.iloc[1]
    assert r["source_section_review_required"]
    assert math.isnan(r["terr_rca"]) and math.isnan(r["terr_lad"])
    # Normal wall motion plus an unqualified abnormal finding is masked.
    r = out.manifest.iloc[2]
    assert r["source_section_review_required"]
    assert math.isnan(r["wma_any"])
    assert math.isnan(r["terr_rca"])


def test_cross_section_lvef_disagreement_masks_value():
    out = prepare_synthetic_sectioned_echo_candidate(_pool())
    r = out.manifest.iloc[3]
    assert r["source_section_review_required"]
    assert math.isnan(r["report_lvef"])


def test_identical_section_wm_evidence_can_remain_a_candidate_not_reference():
    out = prepare_synthetic_sectioned_echo_candidate(_pool())
    r = out.manifest.iloc[5]
    assert not r["source_section_review_required"]
    assert r["terr_rca"] == 1
    assert r["report_lvef"] == 55


def test_existing_audit_triage_honors_external_section_review_flag():
    manifest = prepare_synthetic_sectioned_echo_candidate(_pool()).manifest
    key = sample(manifest, "echo", ["ds1", "ds2"], auto="triage")
    flags = manifest.set_index("study_id")["source_section_review_required"]
    for _, r in key.iterrows():
        if flags.loc[r["study_id"]]:
            assert r["source_section_review_required"]
            assert r["mandatory_human_review"]
            assert not r["auto_settled"]
            assert r["auditor_1"] in ("ds1", "ds2")


def test_live_or_unverified_source_fails_closed():
    pool = _pool()
    pool.loc[0, "person_id"] = "real_patient_123"
    with pytest.raises(PermissionError):
        prepare_synthetic_sectioned_echo_candidate(pool)
    pool = _pool()
    pool.loc[1, "clinical_reference_status"] = "VERIFIED"
    with pytest.raises(ValueError):
        prepare_synthetic_sectioned_echo_candidate(pool)


def test_wrong_type_of_impressions_is_rejected():
    pool = _pool()
    # pandas StringDtype/Arrow string columns reject integer assignments
    # before the adapter can validate them. Cast only this test fixture
    # to object so the guard actually receives the deliberately bad 55.
    pool["echo_impressions"] = pool["echo_impressions"].astype(object)
    pool.at[0, "echo_impressions"] = 55
    with pytest.raises(ValueError, match="text or missing"):
        prepare_synthetic_sectioned_echo_candidate(pool)


def test_adjudication_mandatory_marker_has_no_label_reference_authority():
    manifest = prepare_synthetic_sectioned_echo_candidate(_pool()).manifest
    assert not manifest.get("clinical_reference_status", pd.Series(dtype=str)).eq("VERIFIED").any()
    assert not manifest.get("dicom_match_status", pd.Series(dtype=str)).eq("VERIFIED").any()
    assert "clinical_authorization" not in manifest.columns



def test_source_section_review_flag_requires_cardiologist_even_without_parser_hedge():
    """A complementary new wall-motion finding must not auto-approve."""
    manifest = prepare_synthetic_sectioned_echo_candidate(_pool()).manifest
    key = sample(manifest, "echo", ["ds1", "ds2"], auto="triage")
    source_id = manifest.loc[0, "study_id"]
    selected = key.loc[key.study_id.eq(source_id)].iloc[0]
    assert selected["mandatory_human_review"]
    assert not selected["auto_settled"]
    # The sectioned parser can be fully definite, yet this report still
    # needs cardiologist review because impressions add a new territory.
    labels = ["wma_any", "terr_lad", "terr_rca", "terr_lcx",
              "global_hypokinesis"]
    values = ["report_lvef"]
    sheets = {}
    for name in ("ds1", "ds2"):
        ids = key.loc[
            key.auditor_1.eq(name) | key.auditor_2.eq(name),
            "audit_id",
        ].tolist()
        sheets[name] = pd.DataFrame(
            {k: [55.0 if k == "report_lvef" else 0.0
                 for _ in ids] for k in labels + values},
            index=pd.Index(ids, name="audit_id"),
        )
    out = resolve(key, sheets, {}, labels, values, tol=0.5)
    affected = out.loc[
        out.audit_id.eq(selected["audit_id"]) &
        out.column.isin(labels)
    ]
    assert len(affected) == 5
    assert affected.status.eq("needs cardiologist").all()



def test_section_lvef_disagreement_requires_cardiologist_even_if_ds_leaves_blank():
    manifest = prepare_synthetic_sectioned_echo_candidate(_pool()).manifest
    row = manifest.iloc[3]
    assert row["source_section_lvef_disagreement"]
    assert pd.isna(row["report_lvef"])
    key = sample(manifest, "echo", ["ds1", "ds2"], auto="triage")
    chosen = key.loc[key.study_id.eq(row["study_id"])].iloc[0]
    assert bool(chosen["mandatory_human_review"])
    assert bool(chosen["source_section_lvef_disagreement"])
    assert not bool(chosen["auto_settled"])
    cols = ["wma_any", "terr_lad", "terr_rca", "terr_lcx",
            "global_hypokinesis", "report_lvef"]
    sheets = {}
    for name in ("ds1", "ds2"):
        ids = key.loc[
            key.auditor_1.eq(name) | key.auditor_2.eq(name),
            "audit_id",
        ].tolist()
        sheets[name] = pd.DataFrame(
            {
                col: [None if col == "report_lvef" else 0.0
                      for _ in ids] for col in cols
            },
            index=pd.Index(ids, name="audit_id"),
        )
    results = resolve(key, sheets, {}, cols[:-1], cols[-1:], tol=0.5)
    ef = results.loc[
        results.audit_id.eq(chosen["audit_id"]) &
        results.column.eq("report_lvef")
    ].iloc[0]
    assert ef.status == "needs cardiologist"
    assert "echo source LVEF section conflict" in ef.reasons
