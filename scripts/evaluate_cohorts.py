"""Score one or more agents against their pre-specified endpoints (run inside the MCP workspace).

    python scripts/evaluate_cohorts.py --cohorts risk            # one agent
    python scripts/evaluate_cohorts.py --cohorts cad risk --boot 5000

Reads (from the Spark catalog, work schema first):
    {cohort}_analytic_locked     locked snapshot (runbook step 7c); falls back to {cohort}_analytic
    {cohort}_predictions         written by the agent (contract: `predictions` in the cohort YAML)
    longitudinal_predictions_patient, longitudinal_series   (longitudinal only)
Writes aggregate-only exports: exports/{cohort}_endpoints.csv
"""
from __future__ import annotations

import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cardioai_mcp.config import load_cohort, load_study  # noqa: E402
from cardioai_mcp.evaluate import evaluate  # noqa: E402
from cardioai_mcp.qc import export  # noqa: E402


def check_contract(c, preds, patient_level: bool = False) -> None:
    spec = c.predictions.get("patient_level" if patient_level else "columns", {})
    missing = [col for col in spec if col not in preds.columns]
    if "person_id" not in preds.columns:
        missing.insert(0, "person_id")
    if missing:
        raise SystemExit(f"{c.key}: predictions table is missing columns {missing} (see `predictions` in config/cohorts/{c.key}.yaml)")


def main():
    from cardioai_mcp.engine import make_engine

    ap = argparse.ArgumentParser()
    ap.add_argument("--cohorts", nargs="+", required=True)
    ap.add_argument("--boot", type=int, default=5000, help="bootstrap resamples (protocol: 5000 for the final analysis)")
    ap.add_argument("--cluster-by-site", action="store_true")
    ap.add_argument("--engine", choices=["bigquery", "spark"], default="bigquery")
    a = ap.parse_args()
    study = load_study()
    eng = make_engine(a.engine, study)
    work = study["schemas"]["work"]

    def table(name):
        try:
            return eng.read_table(name)
        except KeyError:
            raise SystemExit(f"table {name} not found in {work}")

    for key in a.cohorts:
        c = load_cohort(key)
        try:  # the locked snapshot from runbook step 7c takes precedence
            analytic = table(f"{key}_analytic_locked")
        except SystemExit:
            print(f"WARNING: {key}_analytic_locked not found - scoring the unlocked {key}_analytic")
            analytic = table(f"{key}_analytic")
        if key == "ecg":  # ECG 5 (signed 2026-12-04): code-positive STEMI / acute MI need the read to describe it
            from ecg_training.reference import apply_reference, summary
            before, analytic = analytic, apply_reference(analytic)
            print(summary(before, analytic).to_string(index=False))
        if key == "mri":
            found = pd.to_numeric(analytic.get("py_ref_found", pd.Series(dtype=float)), errors="coerce")
            if not (found == 1).any():
                print("WARNING: the MRI reference comes from the older SQL rules, not the training label code: build "
                      "mri_reference (mri_training/reference.py), enable mri_ref, rebuild and re-lock the cohort")
        series = daily = None
        if key == "longitudinal":
            daily = table(c.predictions["table"])
            check_contract(c, daily)
            preds = table("longitudinal_predictions_patient")
            check_contract(c, preds, patient_level=True)
            series = table("longitudinal_series")
        else:
            preds = table(c.predictions["table"])
            check_contract(c, preds)
        res = evaluate(c, analytic, preds, series=series, daily=daily, n_boot=a.boot, cluster_by_site=a.cluster_by_site)
        path = export(c, "endpoints", res, study.get("export_dir", "exports"))
        prim = res[res.tier == "primary"]
        verdict = "PASS" if prim.success.fillna(False).all() else "NOT MET"
        print(f"\n=== {c.title} (plan {res.plan.iloc[0]}): primary endpoints {verdict}")
        print(prim[["endpoint", "estimate", "ci_low", "ci_high", "success_threshold", "success"]].round(3).to_string(index=False))
        print(f"-> {path}")
        from cardioai_mcp.evaluate import complete_case_check
        cc = complete_case_check(c, analytic, res, preds, n_boot=a.boot, cluster_by_site=a.cluster_by_site)
        if cc is not None:  # signed completeness exceptions (echo 5e): they hold only if this passes
            p2 = export(c, "complete_case_check", cc, study.get("export_dir", "exports"))
            ok = bool(cc.holds.all())
            print(f"complete-case check for exceptions {cc.attrs['excepted']}: {'HOLDS' if ok else 'FAILS - exceptions do not hold'}")
            print(cc[["endpoint", "main_estimate", "complete_case_estimate", "same_pass_fail", "within_main_ci"]]
                  .round(3).to_string(index=False))
            print(f"-> {p2}")


if __name__ == "__main__":
    main()
