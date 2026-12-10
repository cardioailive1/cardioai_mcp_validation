"""Regressions for signed Echo Section 5d's qualified-normal rule.

An explicitly abnormal apex must survive a sentence of the form
'normal wall motion except for ...'. An unqualified normal alongside
abnormal motion remains contradictory and masked (signed 5d).
"""
import math

import pytest

from echo_wm_training.labels import parse_report


@pytest.mark.parametrize("text,apex_score", [
    ("Normal wall motion except for apical akinesis.", 2.0),
    ("Normal wall motion except for apical hypokinesis.", 1.0),
    ("Normal wall motion except for apical dyskinesis.", 3.0),
    ("Normal wall motion except for apical aneurysm.", 3.0),
])
def test_qualified_normal_with_apical_abnormality_keeps_abnormal_apex(
    text, apex_score,
):
    r = parse_report(text)
    assert r["wm_contradictory"] is False
    assert r["wma_any"] == 1.0
    assert r["seg_17"] == apex_score


@pytest.mark.parametrize("text", [
    "Apical 4-chamber view. Normal wall motion.",
    "Apical thrombus seen. Normal wall motion.",
    "Normal wall motion. Apical 4-chamber view.",
])
def test_nonsegment_apical_mentions_do_not_create_abnormality(text):
    r = parse_report(text)
    assert r["wm_contradictory"] is False
    assert r["wma_any"] == 0.0
    assert r["seg_17"] == 0.0


def test_unqualified_normal_and_apical_akinesis_are_masked():
    r = parse_report("Normal wall motion. Apical akinesis.")
    assert r["wm_contradictory"] is True
    assert math.isnan(r["wma_any"])


def test_apical_inferior_akinesis_does_not_expand_to_apex():
    r = parse_report("Normal wall motion except for apical inferior akinesis.")
    assert r["wm_contradictory"] is False
    assert r["wma_any"] == 1.0
    assert r["seg_15"] == 2.0
    assert r["seg_17"] == 0.0
