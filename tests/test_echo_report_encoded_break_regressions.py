"""Synthetic regressions for real-world echo report transport and negation bugs.

No clinical report text or patient identifiers are included. Both readers
remain UNADJUDICATED; these tests check only clearly stated text rules.
"""
import math

from annotation.auto_audit import AutoAuditor
from cardioai_mcp.report_text_normalization import normalize_echo_report_breaks
from echo_wm_training.labels import parse_report


def test_encoded_linebreak_transport_preserves_cross_line_anatomy():
    raw = "Hypokinesis of the basal ventricular%0aseptum.%0a2. LVEF 39%."
    normalized = normalize_echo_report_breaks(raw)
    assert "ventricular septum" in normalized
    assert "septum.\n2." in normalized
    assert "%0a" not in normalized
    assert normalize_echo_report_breaks(normalized) == normalized
    assert normalize_echo_report_breaks("ejection fraction 50%") == (
        "ejection fraction 50%"
    )


def test_strict_parser_classifies_basal_septum_not_entire_basal_level():
    text = "Moderate LV enlargement. Hypokinesis of the basal ventricular%0aseptum."
    parsed = parse_report(text, unmentioned_normal=False)
    assert parsed["wm_described"]
    assert parsed["wma_any"] == 1.0
    assert parsed["terr_lad"] == 1.0
    assert parsed["terr_rca"] == 1.0
    assert math.isnan(parsed["terr_lcx"])
    assert parsed["seg_2"] == 1.0
    assert parsed["seg_3"] == 1.0
    for n in (1, 4, 5, 6):
        assert math.isnan(parsed[f"seg_{n}"])


def test_unqualified_level_must_not_turn_entire_level_abnormal():
    # "Basal" alone names a level, not 6 explicitly abnormal segments.
    parsed = parse_report("Basal hypokinesis.", unmentioned_normal=False)
    assert not parsed["wm_described"]
    assert math.isnan(parsed["wma_any"])
    assert math.isnan(parsed["terr_lcx"])
    # Explicit segment grouping and explicit apical aneurysm keep working.
    apical = parse_report("Apical segments are akinetic.")
    assert all(apical[f"seg_{n}"] == 2.0 for n in (13, 14, 15, 16, 17))
    aneurysm = parse_report("Large apical aneurysm.")
    assert aneurysm["seg_17"] == 3.0


def test_independent_auditor_does_not_make_normal_wall_motion_abnormal():
    auditor = AutoAuditor("echo")
    text = (
        "Normal left ventricular chamber size, wall thickness and "
        "regional wall motion. No regional wall motion abnormalities.%0a3."
    )
    assert auditor.read(text)["wma_any"] == 0.0
    assert parse_report(text)["wma_any"] == 0.0
    assert auditor.read("Regional wall motion.")["wma_any"] == "NM"
    assert auditor.read("Abnormal regional wall motion.")["wma_any"] == 1.0


def test_independent_auditor_sees_encoded_basal_septum_anatomy():
    auditor = AutoAuditor("echo")
    result = auditor.read(
        "Hypokinesis of the basal ventricular%0aseptum."
    )
    assert result["wma_any"] == 1.0
    assert result["terr_lad"] == 1.0
    assert result["terr_rca"] == 1.0
    assert result["terr_lcx"] == 0.0


def test_standalone_regional_wma_heading_is_not_positive_evidence():
    auditor = AutoAuditor("echo")
    # Synthetic analog of the report structure identified inside Mayo MCP.
    report = (
        "Regional wall motion abnormalities.%0a"
        "No regional wall motion abnormalities.%0a"
        "Left ventricular ejection fraction 68%."
    )
    result = auditor.read(report)
    assert result["wma_any"] == 0.0
    assert result["terr_lad"] == 0.0
    assert result["terr_rca"] == 0.0
    assert result["terr_lcx"] == 0.0
    evidence = auditor.evidence(report)
    assert "No regional wall motion abnormalities." in evidence
    assert "Regional wall motion abnormalities.\n" not in evidence


def test_standalone_heading_alone_is_unlabeled_not_abnormal():
    auditor = AutoAuditor("echo")
    assert auditor.read("Regional wall motion abnormalities.")["wma_any"] == "NM"
    assert auditor.read("Segmental wall motion abnormality:")["wma_any"] == "NM"
    assert auditor.evidence("Regional wall motion abnormalities.") == ""


def test_affirmative_wma_findings_remain_positive_despite_heading():
    auditor = AutoAuditor("echo")
    report = (
        "Regional wall motion abnormalities.%0a"
        "Hypokinesis of the basal inferior wall."
    )
    labels = auditor.read(report)
    assert labels["wma_any"] == 1.0
    assert labels["terr_rca"] == 1.0
    assert auditor.read(
        "Regional wall motion abnormalities are present."
    )["wma_any"] == 1.0
