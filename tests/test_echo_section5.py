"""Echo sign-off section 5 (signed 2026-12-09): exam identity and index study (5a-5b), LV volumes (5c),
contradictory reports (5d), completeness exceptions and the complete-case check (5e)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from echo_wm_training import exam_match as X  # noqa: E402
from echo_wm_training.labels import parse_report  # noqa: E402
from echo_wm_training.mcp_echo import volume_table  # noqa: E402


@pytest.mark.parametrize("text,contra,wma", [
    ("Normal wall motion. Inferior hypokinesis. LVEF 50%.", True, None),
    ("No regional wall motion abnormalities. Global hypokinesis.", True, None),
    ("The inferior wall contracts normally. Inferior akinesis.", True, None),
    ("No other regional wall motion abnormalities. Inferior hypokinesis.", False, 1.0),
    ("Hypokinesis of the inferior wall. Otherwise normal wall motion.", False, 1.0),
    ("Normal wall motion except for apical akinesis.", False, 1.0),
    ("Previously seen inferior hypokinesis has resolved. Normal wall motion.", False, 0.0),
    ("Normal wall motion.", False, 0.0),
])
def test_contradictory_reports_are_masked_whole(text, contra, wma):
    r = parse_report(text)
    assert r["wm_contradictory"] is contra
    if contra:
        assert r["wm_described"] and all(np.isnan(r[k]) for k in ("wma_any", "terr_lad", "terr_rca", "terr_lcx", "wmsi"))
    else:
        assert r["wma_any"] == wma
    if "LVEF 50%" in text:
        assert r["report_lvef"] == 50.0                       # the LVEF is still read


RES = {"edv_regex": r"(?i)(\bedv\b|end[- ]?diastolic volume)", "esv_regex": r"(?i)(\besv\b|end[- ]?systolic volume)",
       "volume_range": [10, 500],
       "volume_method_priority": [{"method": "biplane", "regex": "(?i)biplane"}, {"method": "3d", "regex": r"(?i)\b3d\b"},
                                  {"method": "single_plane", "regex": "(?i)a4c"}]}


def _vol(rows):
    return pd.DataFrame([{"person_id": p, "clinic_number": str(p), "lvef_date": "2024-01-01", "result_label": l,
                          "result_value": v} for p, l, v in rows])


def test_volumes_same_method_priority_and_plausibility():
    t = volume_table(_vol([
        (1, "LV EDV biplane", "120"), (1, "LV ESV biplane", "60"), (1, "LV EDV 3D", "130"), (1, "LV ESV 3D", "65"),
        (2, "LV EDV biplane", "120"), (2, "LV ESV 3D", "60"), (2, "LV EDV 3D", "125"),      # biplane lacks ESV -> 3D pair
        (8, "LV EDV biplane", "120"),                                                        # no pair at all
        (3, "LV EDV biplane", "110"), (3, "LV ESV biplane", "50"), (3, "LV ESV biplane", "54"),  # median of a method
        (4, "LV EDV biplane", "90"), (4, "LV ESV biplane", "95"),                            # ESV >= EDV
        (5, "LV EDV 3D", "620"), (5, "LV ESV 3D", "300"),                                    # outside 10-500
        (6, "LV EDV visual estimate", "120"), (6, "LV ESV visual estimate", "50"),           # visual: never used
        (7, "LV EDV a4c", "100"), (7, "LV ESV a4c", "40"), (7, "LV ESV biplane", "45"),       # single-plane pair wins
    ]), RES).set_index("person_id")
    assert (t.loc[1, "volume_method"], t.loc[1, "lv_edv"], t.loc[1, "lv_esv"]) == ("biplane", 120.0, 60.0)
    assert (t.loc[2, "volume_method"], t.loc[2, "lv_edv"], t.loc[2, "lv_esv"]) == ("3d", 125.0, 60.0)
    assert t.loc[8, "left_out"] == "no method with both EDV and ESV"
    assert t.loc[3, "lv_esv"] == 52.0
    assert t.loc[4, "left_out"] == "ESV >= EDV" and t.loc[5, "left_out"].startswith("outside")
    assert 6 not in t.index
    assert t.loc[7, "volume_method"] == "single_plane"


def _epic_eims():
    epic = pd.DataFrame({"patient_id": [1, 2, 3, 3, 4, 5], "record_id": ["e1", "e2", "e3a", "e3b", "e4", "e5"],
                         "exam_date": ["2024-01-01"] * 6, "exam_type": ["TTE", "TTE", "TTE", "TTE", "TEE", "TTE"],
                         "performed_ts": ["2024-01-01 09:14", "2024-01-01 10:00", "2024-01-01 11:00",
                                          "2024-01-01 15:00", "2024-01-01 08:00", "2024-01-01 12:30"],
                         "lvef": [55, 40, 50, 50, None, 60]})
    eims = pd.DataFrame({"patient_id": [1, 2, 3, 4, 5], "record_id": ["m1", "m2", "m3", "m4", "m5"],
                         "exam_date": ["2024-01-01"] * 5, "exam_type": ["Transthoracic echo"] * 5,
                         "eims_ts": ["2024-01-01 09:14:42", "2024-01-01 10:01:05", "2024-01-01 11:00:10",
                                     "2024-01-01 08:00:00", "2024-01-01 12:30:59"],
                         "lvef": [55, 40, 50, None, 45]})
    return epic, eims


def test_match_rules_and_mayo_confirmation_gate():
    epic, eims = _epic_eims()
    st = X.match_exams(epic, eims).set_index("record_id_epic").status
    assert st["e1"] == "awaiting_timestamp_confirmation"            # nothing matches before Mayo confirms
    st = X.match_exams(epic, eims, timestamp_rule_confirmed=True).set_index("record_id_epic").status
    assert st["e1"] == "matched"
    assert st["e2"] == "timestamp_differs"                           # 10:00 vs 10:01
    assert st["e3a"] == "competing_day" and st["e3b"] == "timestamp_differs"  # a second Epic TTE that day: never auto-matched
    assert st["e4"] == "type_incompatible"                           # TEE vs TTE
    assert st["e5"] == "lvef_disagrees"                              # 60 vs 45
    s = X.summary(pairs=X.match_exams(epic, eims, timestamp_rule_confirmed=True))
    assert set(s.columns) == {"table", "status", "n"}


def test_index_study_order():
    ex = pd.DataFrame([
        # patient 1: first complete study poor quality, repeated the same day -> the repeat
        (1, "r1", "2024-01-01", "2024-01-01 09:00", "TTE", True, "limited", False, None),
        (1, "r2", "2024-01-01", "2024-01-01 14:00", "TTE", True, "adequate", False, None),
        # patient 2: only a limited study -> flagged
        (2, "r3", "2024-01-02", "2024-01-02 09:00", "TTE limited", False, "adequate", False, None),
        # patient 3: stress echo only -> no index
        (3, "r4", "2024-01-03", "2024-01-03 09:00", "Stress echo", True, "adequate", False, None),
        # patient 4: contrast TTE kept and flagged; its addendum replaces it
        (4, "r5", "2024-01-04", "2024-01-04 09:00", "TTE", True, "adequate", True, None),
        (4, "r6", "2024-01-04", "2024-01-04 16:00", "TTE", True, "adequate", True, "r5"),
    ], columns=["patient_id", "report_id", "exam_date", "signed_ts", "exam_type", "complete", "image_quality",
                "contrast", "amends_report_id"])
    ex["exam_type"] = ex.exam_type.str.replace("TTE limited", "TTE")
    i = X.index_study(ex).set_index("patient_id")
    assert (i.loc[1, "report_id"], i.loc[1, "index_rule"]) == ("r2", "repeat_after_poor_quality")
    assert i.loc[2, "limited_index"] and i.loc[2, "index_rule"] == "limited_study"
    assert 3 not in i.index
    assert i.loc[4, "report_id"] == "r6" and i.loc[4, "contrast"]


def test_exception_register_rules_and_complete_case_check():
    from cardioai_mcp.config import load_cohort, validate_cohort
    from cardioai_mcp.evaluate import complete_case_check
    from cardioai_mcp.qc import completeness
    c = load_cohort("echo")
    assert c.raw["completeness_exceptions"] == [] and complete_case_check(c, pd.DataFrame(), pd.DataFrame()) is None
    ok = {"element": "bmi", "observed": 0.84, "reason": "height not recorded at echo", "source_limitation": "Epic vitals",
          "signed_by": "Sampson Kontomah", "date": "2026-12-09"}
    for bad, msg in (({**ok, "element": "lvef_expert"}, "never"), ({**ok, "element": "wall_motion"}, "never"),
                     ({**ok, "element": "bnp"}, "not a required"), ({**ok, "signed_by": ""}, "lacks")):
        c.raw["completeness_exceptions"] = [bad]
        with pytest.raises(ValueError, match=msg):
            validate_cohort(c)
    c.raw["completeness_exceptions"] = [ok]
    validate_cohort(c)
    a = pd.DataFrame({e.name: [1.0] * 10 for e in c.deck_elements})
    a.loc[:2, "bmi"] = np.nan
    comp = completeness(c, a).set_index("element")
    assert comp.loc["bmi", "flag"] == "SIGNED EXCEPTION" and comp.loc["bmi", "exception"].startswith("Sampson")
    main = pd.DataFrame({"tier": ["primary"], "endpoint": ["ef_mae"], "estimate": [4.0], "ci_low": [3.5],
                         "ci_high": [4.5], "success": [True]})
    import cardioai_mcp.evaluate as E
    real = E.evaluate
    try:
        E.evaluate = lambda *a_, **k: main.assign(estimate=[4.2], n=[7])           # complete-case result
        r = complete_case_check(c, a, main)
        assert r.attrs["excepted"] == ["bmi"] and r.holds.all() and r.complete_case_n.iloc[0] == 7
        E.evaluate = lambda *a_, **k: main.assign(estimate=[5.2], success=[False], n=[7])
        r = complete_case_check(c, a, main)
        assert not r.holds.any() and not r.same_pass_fail.iloc[0] and not r.within_main_ci.iloc[0]
    finally:
        E.evaluate = real
