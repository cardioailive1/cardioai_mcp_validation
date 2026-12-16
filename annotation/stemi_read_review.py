"""STEMI label check: is a code-labelled STEMI visible on the ECG when the confirmed read does not describe it?

Finding (tuning split, run v1_cpu, 2026-12-04): about 6 in 10 STEMI-labelled ECGs have a confirmed over-read that
does not describe ST elevation / acute MI / injury. The model scores those at AUROC ~0.84-0.89 and the read-described
ones at ~0.95-0.96. Before the clinical lead decides an ECG-level STEMI definition (proposal ECG 5), the cardiologist
looks at a sample of the read-silent ECGs: is STEMI visible on this tracing (the read wording was missed), or not?

  1. sheet : n ECGs (default 50) labelled STEMI whose read does NOT describe it (one per patient, training split, fixed
             seed) + n_controls (default 10) whose read DOES describe it. Each gets a 12-lead plot (25 mm/s, 10 mm/mV,
             diagnostic filtering 0.05-40 Hz, not the model's 0.67 Hz high-pass that flattens ST segments) and its read.
  2. the cardiologist, in the VS Code notebook:
         from annotation.notebook_review import review
         review("~/cardioai_exports/stemi_read_review/stemi_read_review.html")
     Approve = STEMI is visible on this ECG / the read supports it. Reject = not a STEMI on this ECG, with a note
     (e.g. "post-reperfusion, no ST elevation", "LBBB", "normal ECG"). Then sign.
  3. score : share of read-silent ECGs where STEMI is visible (95% Wilson interval), controls approved, notes table.
     A low share supports masking code-only STEMI ECGs; a high share means the read pattern must be widened instead.

    python -m annotation.stemi_read_review sheet --manifest <training manifest> --reads <parquet with ecg_id + text column> \\
        --text-col diagnosis_statement --out ~/cardioai_exports/stemi_read_review
    python -m annotation.stemi_read_review score --dir ~/cardioai_exports/stemi_read_review

Everything stays in MCP: plots and reads are patient data.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from .review_page import file_id, read_decisions, write_page

# a confirmed read that describes an acute ST-elevation / injury pattern (negation handled by report_context)
ST_READ = re.compile(r"(?i)(st[- ]?(segment )?elevation|acute (myocardial )?infarct\w*|acute mi\b|\bstemi\b|"
                     r"injury current|\binjury\b)")
DEFAULTS = {"n": 50, "n_controls": 10, "seed": 20261204, "split": "train", "mode": "positives"}
# mode "negatives" (ECG 6 sample, 2026-12-16): ECGs labelled NOT STEMI whose confirmed read DOES describe ST
# elevation / acute injury (main group), + negatives whose read does not (controls). Missing STEMI code -> masked;
# a STEMI mimic (pericarditis, LV aneurysm, early repolarisation, LVH, ...) -> stays a negative.
GROUPS = {"positives": (("read_silent", "read does NOT describe it: STEMI visible on the ECG"),
                        ("control_read_describes", "control, read describes it: STEMI visible on the ECG")),
          "negatives": (("neg_read_describes", "not-STEMI label, read describes ST elevation: STEMI visible on the ECG"),
                        ("control_neg_read_silent", "control, not-STEMI label, read silent: STEMI visible on the ECG"))}


def read_describes_st(texts) -> np.ndarray:
    from cardioai_mcp.report_context import Context
    ctx = Context({})
    return np.array([ctx.label(str(t) if isinstance(t, str) else "", ST_READ) == 1 for t in texts], dtype=bool)


def draw(m: pd.DataFrame, cfg: dict = DEFAULTS) -> pd.DataFrame:
    """The sample, one ECG per patient, shuffled. positives: read-silent STEMI-labelled ECGs + read-described
    controls. negatives: not-STEMI ECGs whose read describes ST elevation + read-silent controls."""
    neg = cfg.get("mode", "positives") == "negatives"
    d = m.copy()
    d["stemi"] = pd.to_numeric(d["stemi"], errors="coerce").astype(float)
    d = d[(d.stemi == (0 if neg else 1)) & d.waveform_uri.notna() & d.read_text.notna()]
    if cfg.get("split") and "split" in d:
        d = d[d.split == cfg["split"]]
    d = d.assign(read_says=read_describes_st(d.read_text))
    seed = int(cfg["seed"])
    main_pool, ctrl_pool = (d[d.read_says], d[~d.read_says]) if neg else (d[~d.read_says], d[d.read_says])
    main = main_pool.sample(frac=1.0, random_state=seed).drop_duplicates("person_id").head(int(cfg["n"]))
    ctrl = ctrl_pool[~ctrl_pool.person_id.isin(main.person_id)].sample(frac=1.0, random_state=seed + 1) \
        .drop_duplicates("person_id").head(int(cfg["n_controls"]))
    (g_main, _), (g_ctrl, _) = GROUPS[cfg.get("mode", "positives")]
    s = pd.concat([main.assign(group=g_main), ctrl.assign(group=g_ctrl)])
    s = s.sample(frac=1.0, random_state=seed + 2).reset_index(drop=True)
    s["review_id"] = [f"S{i + 1:03d}" for i in range(len(s))]
    return s


def ecg_display(sig, fs, leads, units) -> np.ndarray:
    """12 x 5000 mV for viewing: diagnostic filtering (0.05-40 Hz), not the model's 0.67 Hz high-pass."""
    from scipy.signal import butter, sosfiltfilt

    from ecg_training.runtime.preprocess import FS, resample, standard_leads, to_millivolts, window
    x = np.asarray(sig, dtype=float)
    if x.ndim == 2 and leads is not None and x.shape[0] != len(leads) and x.shape[1] == len(leads):
        x = x.T
    x = resample(to_millivolts(standard_leads(x, leads), units), fs)
    x = sosfiltfilt(butter(1, 0.05, btype="highpass", fs=FS, output="sos"), x, axis=1)
    x = sosfiltfilt(butter(4, 40.0, btype="lowpass", fs=FS, output="sos"), x, axis=1)
    return window(x)


def plot_12lead(x: np.ndarray, path: Path, title: str = "") -> None:
    """Standard layout: 3 x 4 leads (2.5 s each) + lead II rhythm strip, on ECG paper (25 mm/s, 10 mm/mV)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ecg_training.runtime.preprocess import FS, LEADS
    seg = int(2.5 * FS)
    layout = [["I", "aVR", "V1", "V4"], ["II", "aVL", "V2", "V5"], ["III", "aVF", "V3", "V6"]]
    fig, ax = plt.subplots(figsize=(13, 7.5), dpi=110)
    rows_mv = [6.0, 3.0, 0.0, -3.5]                                   # baselines (mV) of the 3 rows + rhythm strip
    for xs in np.arange(0, 10.001, 0.04):
        ax.axvline(xs, color="#f4c7c3", lw=0.6 if abs(xs / 0.2 - round(xs / 0.2)) < 1e-6 else 0.2, zorder=0)
    for ys in np.arange(-5.5, 8.001, 0.1):
        ax.axhline(ys, color="#f4c7c3", lw=0.6 if abs(ys / 0.5 - round(ys / 0.5)) < 1e-6 else 0.2, zorder=0)
    for r, names in enumerate(layout):
        for c, name in enumerate(names):
            k = LEADS.index(name)
            t = np.arange(seg) / FS + c * 2.5
            ax.plot(t, x[k, c * seg:(c + 1) * seg] + rows_mv[r], color="black", lw=0.8)
            ax.text(c * 2.5 + 0.05, rows_mv[r] + 0.9, name, fontsize=10, weight="bold")
    t = np.arange(x.shape[1]) / FS
    ax.plot(t, x[LEADS.index("II")] + rows_mv[3], color="black", lw=0.8)
    ax.text(0.05, rows_mv[3] + 0.9, "II", fontsize=10, weight="bold")
    ax.set_xlim(0, 10)
    ax.set_ylim(-5.5, 8)
    ax.set_aspect(0.2 / 0.5)                                          # 25 mm/s and 10 mm/mV: 0.2 s = 0.5 mV on paper
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title + "   25 mm/s, 10 mm/mV, 0.05-40 Hz", fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def build(m: pd.DataFrame, out: str, cfg: dict = DEFAULTS, loader: Optional[Callable] = None) -> Dict:
    from ecg_training.io import read_any
    loader = loader or read_any
    s = draw(m, cfg)
    neg = cfg.get("mode", "positives") == "negatives"
    d = Path(out).expanduser()
    d.mkdir(parents=True, exist_ok=True)
    rows, keep = [], []
    for _, r in s.iterrows():
        img = f"ecg_{r.review_id}.png"
        try:
            plot_12lead(ecg_display(*loader(r.waveform_uri)), d / img, r.review_id)
        except Exception as e:                                        # unreadable tracing: left out, counted
            keep.append({"review_id": r.review_id, "plotted": False, "error": type(e).__name__})
            continue
        keep.append({"review_id": r.review_id, "plotted": True, "error": ""})
        rows.append({"review_id": r.review_id, "report": f"Confirmed read:\n{str(r.read_text).strip()}", "evidence": [],
                     "values": [["STEMI label (diagnosis code + troponin)", "no" if neg else "yes"]], "check": "",
                     "image": img})
    plotted = pd.DataFrame(keep)
    key = s[["review_id", "ecg_id", "person_id", "group"]].merge(plotted, on="review_id")
    key.to_csv(d / "key.csv", index=False)
    write_page(d / "stemi_read_review.html", "STEMI label check: is STEMI visible on this ECG?",
               "ECG 6 sample" if neg else "ECG 5 sample",
               file_id(d / "key.csv"), rows,
               help_text="Approve when a STEMI (acute ST elevation / injury) is visible on this ECG, or the read "
                         "supports it in other words. Reject when it is not a STEMI on this tracing, and say why "
                         "(e.g. post-reperfusion, pericarditis, LV aneurysm, early repolarisation, LVH, LBBB, normal "
                         "ECG). Your answers are saved as you go.")
    meta = {**cfg, "ecgs": int(len(rows)), "groups": key[key.plotted].group.value_counts().to_dict(),
            "not_plotted": int((~key.plotted).sum())}
    (d / "review_meta.json").write_text(json.dumps(meta, indent=1))
    return meta


def _wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p, d = k / n, 1 + z * z / n
    c, h = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def score(d: str, decisions: Optional[str] = None) -> Dict:
    d = Path(d).expanduser()
    key = pd.read_csv(d / "key.csv")
    key = key[key.plotted.astype(str).str.lower() == "true"]
    rec = read_decisions(Path(decisions) if decisions else d / "review_decisions.json", file_id(d / "key.csv"))
    dec = rec["decisions"]
    key["decision"] = key.review_id.map(lambda r: dec.get(r, {}).get("decision", ""))
    key["note"] = key.review_id.map(lambda r: dec.get(r, {}).get("note", ""))
    missing = int((~key.decision.isin(["approve", "reject"])).sum())
    rows = []
    groups = GROUPS["negatives"] if key.group.isin([g for g, _ in GROUPS["negatives"]]).any() else GROUPS["positives"]
    for g, label in groups:
        k = key[key.group == g]
        a = int((k.decision == "approve").sum())
        lo, hi = _wilson(a, len(k))
        rows.append({"group": label, "ecgs": len(k), "approved": a, "share": round(a / max(1, len(k)), 3),
                     "ci95": f"{lo:.2f}-{hi:.2f}" if len(k) else ""})
    res = pd.DataFrame(rows)
    res.to_csv(d / "review_results.csv", index=False)
    key[["review_id", "group", "decision", "note"]].to_csv(d / "review_notes.csv", index=False)
    out = {"results": res, "missing_decisions": missing, "sign_off": rec["signoff"]}
    (d / "summary.json").write_text(json.dumps({"results": rows, "missing_decisions": missing,
                                                 "sign_off": rec["signoff"]}, indent=1))
    return out


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sheet")
    s.add_argument("--manifest", required=True)
    s.add_argument("--reads", default=None, help="parquet / csv / xlsx with ecg_id and the read text, if the manifest has none")
    s.add_argument("--text-col", default="read_text")
    s.add_argument("--out", required=True)
    s.add_argument("--n", type=int, default=DEFAULTS["n"])
    s.add_argument("--n-controls", type=int, default=DEFAULTS["n_controls"])
    s.add_argument("--split", default=DEFAULTS["split"])
    s.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    s.add_argument("--negatives", action="store_true",
                   help="ECG 6: not-STEMI ECGs whose read describes ST elevation (+ read-silent controls)")
    sc = sub.add_parser("score")
    sc.add_argument("--dir", required=True)
    sc.add_argument("--decisions", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "sheet":
        m = pd.read_parquet(Path(a.manifest).expanduser())
        if a.reads:
            p = Path(a.reads).expanduser()
            rd = (pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_excel(p) if p.suffix == ".xlsx" else pd.read_csv(p))
            rd = rd[["ecg_id", a.text_col]].rename(columns={a.text_col: "read_text"})
            rd["ecg_id"] = rd.ecg_id.astype(str)
            m = m.drop(columns=[c for c in ("read_text",) if c in m]).assign(ecg_id=m.ecg_id.astype(str)) \
                .merge(rd.drop_duplicates("ecg_id"), on="ecg_id", how="left")
        elif a.text_col != "read_text":
            m = m.rename(columns={a.text_col: "read_text"})
        meta = build(m, a.out, {**DEFAULTS, "n": a.n, "n_controls": a.n_controls, "split": a.split, "seed": a.seed,
                                "mode": "negatives" if a.negatives else "positives"})
        print(f"{meta['ecgs']} ECGs {meta['groups']} (not plotted: {meta['not_plotted']})")
        print(f'  review in the notebook: review("{Path(a.out).expanduser() / "stemi_read_review.html"}")')
    else:
        r = score(a.dir, a.decisions)
        print(r["results"].to_string(index=False))
        if r["missing_decisions"]:
            print(f"\n{r['missing_decisions']} ECGs without a decision")


if __name__ == "__main__":
    main()
