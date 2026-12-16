"""STEMI label check (ECG 5 sample): read-silent STEMI-labelled ECGs + read-described controls, plotted 12-leads,
reviewed approve / reject in the notebook, scored as the share where STEMI is visible on the ECG."""
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
pytest.importorskip("matplotlib")
pytest.importorskip("scipy")

from annotation import stemi_read_review as S  # noqa: E402

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
SILENT = ["Sinus rhythm. Inferior Q waves, age undetermined.", "Sinus tachycardia. Nonspecific T wave abnormality.",
          "Normal ECG. No ST elevation.", "Atrial fibrillation with rapid ventricular response."]
SAYS = ["Sinus rhythm. ST elevation in V1-V4, consider acute anterior injury.", "Acute inferior STEMI.",
        "Anterolateral ST-segment elevation."]


def _ecg(path, seed):
    rnd = np.random.default_rng(seed)
    t = np.arange(5000) / 500
    beat = np.exp(-((t % 0.8) - 0.3) ** 2 / 0.0004)                      # a QRS-like spike every 0.8 s
    sig = (beat[None, :] * rnd.uniform(0.5, 1.5, (8, 1)) + 0.02 * rnd.normal(size=(8, 5000))) * 1000  # uV
    buf = io.BytesIO()
    np.savez(buf, signal=sig, fs=500.0, leads=np.array(["I", "II", "V1", "V2", "V3", "V4", "V5", "V6"]), units="uV")
    Path(path).write_bytes(buf.getvalue())
    return str(path)


def _manifest(tmp, n_people=120):
    rows, k = [], 0
    for p in range(n_people):
        for j in range(2):                                               # two ECGs per patient
            stemi = 1 if p < 100 else 0
            says = p % 4 == 0
            text = SAYS[p % 3] if says else SILENT[p % 4]
            uri = _ecg(tmp / f"e{k}.npz", k) if stemi else None
            rows.append({"ecg_id": f"E{k}", "person_id": p, "stemi": stemi, "read_text": text, "waveform_uri": uri,
                         "split": "train" if p < 110 else "tune"})
            k += 1
    return pd.DataFrame(rows)


def test_read_pattern_respects_negation():
    got = S.read_describes_st(SILENT + SAYS + [None])
    assert got.tolist() == [False] * 4 + [True] * 3 + [False]


def test_draw_one_per_patient_seeded(tmp_path):
    m = _manifest(tmp_path)
    a, b = S.draw(m), S.draw(m)
    assert a.ecg_id.tolist() == b.ecg_id.tolist() and a.person_id.is_unique
    assert (a.group == "read_silent").sum() == 50 and (a.group == "control_read_describes").sum() == 10
    assert (a.stemi == 1).all() and (a.split == "train").all()
    assert not a.read_says[a.group == "read_silent"].any() and a.read_says[a.group != "read_silent"].all()
    assert S.draw(m, {**S.DEFAULTS, "seed": 7}).ecg_id.tolist() != a.ecg_id.tolist()


def test_build_plots_and_page_then_score(tmp_path):
    m = _manifest(tmp_path)
    out = tmp_path / "rev"
    meta = S.build(m, str(out), {**S.DEFAULTS, "n": 12, "n_controls": 4})
    assert meta["ecgs"] == 16 and meta["not_plotted"] == 0
    html = (out / "stemi_read_review.html").read_text()
    from annotation.notebook_review import ReviewState, load_page
    data = load_page(str(out / "stemi_read_review.html"))
    assert all((out / r["image"]).read_bytes()[:4] == b"\x89PNG" for r in data["rows"])
    assert "read_silent" not in html and "control" not in html          # nothing tells the reviewer the group
    key = pd.read_csv(out / "key.csv")
    grp = dict(zip(key.review_id, key.group))
    st = ReviewState(data, out / "review_decisions.json")
    for r in data["rows"]:
        st.i = [x["review_id"] for x in st.rows].index(r["review_id"])
        if grp[r["review_id"]] == "read_silent" and int(r["review_id"][1:]) % 3:
            st.decide("reject", "post-reperfusion, no ST elevation")
        else:
            st.decide("approve")
    assert st.sign("Tamanna Nahar", "2026-12-05", "approve") == []
    res = S.score(str(out))
    t = res["results"].set_index("group")
    silent = t.loc[t.index.str.startswith("read does NOT")].iloc[0]
    assert silent.ecgs == 12 and 0 < silent.approved < 12 and res["missing_decisions"] == 0
    assert t.loc[t.index.str.startswith("control")].iloc[0].share == 1.0
    assert res["sign_off"]["cardiologist"] == "Tamanna Nahar"
    notes = pd.read_csv(out / "review_notes.csv")
    assert (notes.note == "post-reperfusion, no ST elevation").sum() == 12 - silent.approved
    assert json.loads((out / "summary.json").read_text())["missing_decisions"] == 0


def test_unreadable_tracing_is_left_out(tmp_path):
    m = _manifest(tmp_path)
    bad = m.loc[m.stemi == 1, "waveform_uri"].iloc[0]
    Path(bad).write_bytes(b"not an npz")
    meta = S.build(m, str(tmp_path / "rev"))
    key = pd.read_csv(tmp_path / "rev" / "key.csv")
    assert meta["ecgs"] + meta["not_plotted"] == len(key)


def test_cli_merges_reads_from_another_file(tmp_path):
    m = _manifest(tmp_path)
    m.drop(columns="read_text").to_parquet(tmp_path / "man.parquet")
    m[["ecg_id", "read_text"]].rename(columns={"read_text": "diagnosis_statement"}).to_parquet(tmp_path / "reads.parquet")
    S.main(["sheet", "--manifest", str(tmp_path / "man.parquet"), "--reads", str(tmp_path / "reads.parquet"),
            "--text-col", "diagnosis_statement", "--out", str(tmp_path / "rev"), "--n", "5", "--n-controls", "2"])
    assert len(pd.read_csv(tmp_path / "rev" / "key.csv")) == 7


def test_negatives_mode_ecg6(tmp_path):
    """Not-STEMI ECGs whose read describes ST elevation, + read-silent negative controls; scored by group."""
    rows = []
    for p in range(80):
        says = p % 2 == 0
        rows.append({"ecg_id": f"N{p}", "person_id": p, "stemi": 0, "split": "train",
                     "read_text": SAYS[p % 3] if says else SILENT[p % 4], "waveform_uri": _ecg(tmp_path / f"n{p}.npz", p)})
    m = pd.DataFrame(rows)
    s = S.draw(m, {**S.DEFAULTS, "mode": "negatives", "n": 20, "n_controls": 5})
    assert (s.group == "neg_read_describes").sum() == 20 and s[s.group == "neg_read_describes"].read_says.all()
    assert (s.group == "control_neg_read_silent").sum() == 5 and not s[s.group != "neg_read_describes"].read_says.any()
    out = tmp_path / "neg"
    S.build(m, str(out), {**S.DEFAULTS, "mode": "negatives", "n": 6, "n_controls": 2})
    from annotation.notebook_review import ReviewState, load_page
    data = load_page(str(out / "stemi_read_review.html"))
    assert all(r["values"][0][1] == "no" for r in data["rows"]) and data["protocol"] == "ECG 6 sample"
    st = ReviewState(data, out / "review_decisions.json")
    for i, _ in enumerate(st.rows):
        st.i = i
        st.decide("reject", "pericarditis")
    st.sign("Sampson Kontomah", "2026-12-16", "approve")
    t = S.score(str(out))["results"]
    assert t.group.str.startswith("not-STEMI label, read describes").any() and (t.approved == 0).all()
