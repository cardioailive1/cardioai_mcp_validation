"""Echo examination identity (signed by the clinical lead, 2026-12-09, echo wall-motion sign-off section 5a-5b).

A reference implementation of the signed rules, for the provisional Epic + EIMS echo cohort. It reads two tables
that the cohort pipeline prepares (record level: they stay in the workspace) and returns record-level decisions
plus counts only.

5a. An Epic record and an EIMS record are the SAME examination only when all five hold:
      1. same patient;
      2. same date;
      3. compatible exam type (TTE with TTE);
      4. Epic performed time == EIMS time truncated to the minute. Mayo (Adam) must confirm this relationship:
         until `timestamp_rule_confirmed=True` nothing is returned as matched;
      5. one-to-one: neither record has a second candidate that day.
    Where both carry LVEF, they must agree (`lvef_tol` EF points). Days with competing candidates are never matched
    automatically (status "competing_day": clinical review or left out). The matches are accepted only after the
    50-pair clinical review (>= 95% confirmed, lower 95% bound >= 90%).

5b. One examination = one finally signed report (an addendum replaces the original, it is not a new exam). One
    index study per patient: (1) a complete TTE rated adequate; (2) if the first complete study was repeated for
    poor image quality, the repeat (it is the complete adequate one); (3) only if none is complete, a limited or
    focused study, flagged `limited_index` and analysed as a subgroup. TEE and stress studies are never index
    studies. Contrast TTEs stay in, flagged.

Column contract
    epic: patient_id, record_id, exam_date, exam_type, performed_ts, [lvef]
    eims: patient_id, record_id, exam_date, exam_type, eims_ts, [lvef]
    exams (for index_study): patient_id, report_id, exam_date, signed_ts, exam_type, complete (bool),
          image_quality ("adequate" | "limited"), [contrast (bool)], [amends_report_id]
"""
from __future__ import annotations

import re
from typing import Optional

import pandas as pd

TTE = re.compile(r"(?i)\b(tte|transthoracic)\b")
NOT_INDEX = re.compile(r"(?i)\b(tee|trans-?esophageal|stress|dobutamine|exercise)\b")


def exam_kind(t) -> str:
    t = "" if t is None or (isinstance(t, float) and pd.isna(t)) else str(t)
    if NOT_INDEX.search(t):
        return "tee_or_stress"
    return "tte" if TTE.search(t) else "other"


def match_exams(epic: pd.DataFrame, eims: pd.DataFrame, timestamp_rule_confirmed: bool = False,
                lvef_tol: float = 1.0) -> pd.DataFrame:
    """Every same-patient, same-date candidate pair with its status:
    matched | competing_day | lvef_disagrees | timestamp_differs | type_incompatible.
    'matched' needs timestamp_rule_confirmed=True (Mayo's confirmation); before that the would-be matches are
    'awaiting_timestamp_confirmation'."""
    a = epic.assign(exam_date=pd.to_datetime(epic.exam_date).dt.date, kind=epic.exam_type.map(exam_kind),
                    ts=pd.to_datetime(epic.performed_ts))
    b = eims.assign(exam_date=pd.to_datetime(eims.exam_date).dt.date, kind=eims.exam_type.map(exam_kind),
                    ts=pd.to_datetime(eims.eims_ts).dt.floor("min"))
    p = a.merge(b, on=["patient_id", "exam_date"], suffixes=("_epic", "_eims"))
    if p.empty:
        return pd.DataFrame(columns=["patient_id", "exam_date", "record_id_epic", "record_id_eims", "status"])
    p["type_ok"] = (p.kind_epic == "tte") & (p.kind_eims == "tte")
    p["ts_ok"] = p.ts_epic == p.ts_eims
    cand = p[p.type_ok]                           # any same-day TTE on the other side is a competing candidate
    n_epic = cand.groupby("record_id_epic").size()
    n_eims = cand.groupby("record_id_eims").size()
    p["one_to_one"] = (p.record_id_epic.map(n_epic).fillna(0) == 1) & (p.record_id_eims.map(n_eims).fillna(0) == 1)
    if "lvef_epic" in p and "lvef_eims" in p:
        both = p.lvef_epic.notna() & p.lvef_eims.notna()
        p["lvef_ok"] = ~both | ((pd.to_numeric(p.lvef_epic, errors="coerce")
                                 - pd.to_numeric(p.lvef_eims, errors="coerce")).abs() <= lvef_tol)
    else:
        p["lvef_ok"] = True

    def status(r) -> str:
        if not r.type_ok:
            return "type_incompatible"
        if not r.ts_ok:
            return "timestamp_differs"
        if not r.one_to_one:
            return "competing_day"
        if not r.lvef_ok:
            return "lvef_disagrees"
        return "matched" if timestamp_rule_confirmed else "awaiting_timestamp_confirmation"
    p["status"] = p.apply(status, axis=1)
    keep = ["patient_id", "exam_date", "record_id_epic", "record_id_eims", "ts_epic", "ts_eims", "status"]
    return p[[c for c in keep if c in p]].reset_index(drop=True)


def index_study(exams: pd.DataFrame) -> pd.DataFrame:
    """One index study per patient (5b). Returns patient_id, report_id, exam_date, index_rule, limited_index,
    contrast; patients with no eligible TTE are absent."""
    d = exams.copy()
    if "amends_report_id" in d:                   # an addendum / amended report replaces the one it amends
        d = d[~d.report_id.isin(d.amends_report_id.dropna())]
    d = d[d.exam_type.map(exam_kind) == "tte"]
    d["signed_ts"] = pd.to_datetime(d.signed_ts)
    d["complete"] = d.complete.astype(bool)
    d["adequate"] = d.image_quality.astype(str).str.lower().eq("adequate")
    d["contrast"] = d.contrast.astype(bool) if "contrast" in d else False
    out = []
    for pid, g in d.sort_values("signed_ts").groupby("patient_id", sort=False):
        good = g[g.complete & g.adequate]
        if len(good):
            r, rule = good.iloc[0], "complete_adequate"
            first_complete = g[g.complete].iloc[0]
            if first_complete.report_id != r.report_id and first_complete.exam_date == r.exam_date:
                rule = "repeat_after_poor_quality"
        elif g.complete.any():
            r, rule = g[g.complete].iloc[0], "complete_limited_quality"
        else:
            r, rule = g.iloc[0], "limited_study"
        out.append({"patient_id": pid, "report_id": r.report_id, "exam_date": r.exam_date, "index_rule": rule,
                    "limited_index": rule == "limited_study", "contrast": bool(r.contrast)})
    return pd.DataFrame(out, columns=["patient_id", "report_id", "exam_date", "index_rule", "limited_index", "contrast"])


def summary(pairs: Optional[pd.DataFrame] = None, index: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Counts only (safe to share)."""
    rows = []
    if pairs is not None:
        rows += [{"table": "pairs", "status": k, "n": int(v)} for k, v in pairs.status.value_counts().items()]
    if index is not None:
        rows += [{"table": "index", "status": k, "n": int(v)} for k, v in index.index_rule.value_counts().items()]
        rows.append({"table": "index", "status": "contrast", "n": int(index.contrast.sum())})
    return pd.DataFrame(rows)
