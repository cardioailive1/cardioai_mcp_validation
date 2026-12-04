"""Apply the ECG 5 read rule (signed 2026-12-04) to an existing training manifest, without rebuilding it.

The v1 manifest already carries the signed code + troponin labels (ECG 1-2) and the AF rule. ECG 5 only masks
positives: acute_mi / stemi = 1 stay 1 when THIS ECG's confirmed read describes it, else become NaN (left out of
that head's loss). Negatives are unchanged. The read text comes from the manifest or from a second file.

    python -m ecg_training.relabel \\
        --manifest exports/ecg/manifest_training_v1.parquet \\
        --reads exports/ecg/intermediate/ecg_candidates_with_sites.parquet --text-col diagnosis_statement \\
        --out exports/ecg/manifest_training_v2.parquet

Prints counts only (per split: positives kept, positives masked). The v2 manifest keeps read_text, so the label
audit can recompute the rule. Everything stays in the workspace.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import List, Optional

import pandas as pd

from .dataset import apply_read_rule, load_config

HEADS = ("acute_mi", "stemi")


def _read(p: Path) -> pd.DataFrame:
    return pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_excel(p) if p.suffix == ".xlsx" else pd.read_csv(p)


def relabel(m: pd.DataFrame, cfg: dict, reads: Optional[pd.DataFrame] = None, text_col: str = "read_text",
            confirmed_col: Optional[str] = None) -> pd.DataFrame:
    d = m.copy()
    d["ecg_id"] = d.ecg_id.astype(str)
    if reads is not None:
        cols = ["ecg_id", text_col] + ([confirmed_col] if confirmed_col and confirmed_col in reads else [])
        r = reads[cols].copy()
        r["ecg_id"] = r.ecg_id.astype(str)
        r = r.rename(columns={text_col: "read_text", **({confirmed_col: "confirmed"} if confirmed_col else {})})
        d = d.drop(columns=[c for c in r.columns if c != "ecg_id" and c in d]).merge(
            r.drop_duplicates("ecg_id"), on="ecg_id", how="left")
    elif text_col != "read_text":
        d = d.rename(columns={text_col: "read_text"})
    if "read_text" not in d:
        raise SystemExit("no read text: pass --reads with the file that holds it (and --text-col)")
    lab = cfg["labels"]
    if "confirmed" not in d:
        # v1 AF labels already required a confirmed read; the reads file here holds the confirmed statement
        lab = {**lab, "require_confirmed_read": False}
    before = d[list(HEADS)].copy()
    apply_read_rule(d, lab)
    d.attrs["before"] = before
    d.attrs["rules"] = hashlib.sha256(json.dumps({k: cfg["labels"].get(k) for k in
                                                  ("mi_requires_read", "stemi_read_regex", "acute_mi_read_regex")},
                                                 sort_keys=True).encode()).hexdigest()[:12]
    return d


def counts(d: pd.DataFrame) -> pd.DataFrame:
    before = d.attrs["before"]
    rows = []
    split = d["split"] if "split" in d else pd.Series("all", index=d.index)
    for h in HEADS:
        for s in sorted(split.dropna().unique()):
            k = split == s
            was = before.loc[k, h] == 1
            rows.append({"label": h, "split": s, "positives_before": int(was.sum()),
                         "kept": int((d.loc[k, h] == 1).sum()), "masked_now": int((was & d.loc[k, h].isna()).sum()),
                         "negatives": int((d.loc[k, h] == 0).sum())})
    return pd.DataFrame(rows)


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--reads", default=None)
    ap.add_argument("--text-col", default="read_text")
    ap.add_argument("--confirmed-col", default=None, help="column in --reads holding the confirmed flag, if any")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    m = pd.read_parquet(Path(a.manifest).expanduser())
    reads = _read(Path(a.reads).expanduser()) if a.reads else None
    d = relabel(m, load_config(), reads, a.text_col, a.confirmed_col)
    c, rules = counts(d), d.attrs["rules"]
    out = Path(a.out).expanduser()
    # the input's columns + read_text (and confirmed): the label audit recomputes the read rule from them
    d = d[[col for col in list(m.columns) + ["read_text", "confirmed"] if col in d]].copy()
    d = d.loc[:, ~d.columns.duplicated()]
    d["ecg_id"] = d.ecg_id.astype(m.ecg_id.dtype)
    d["read_rule"] = rules
    d.attrs = {}
    d.to_parquet(out, index=False)
    c.to_csv(out.with_name(out.stem + "_relabel_counts.csv"), index=False)
    print(c.to_string(index=False))
    print(f"-> {out} (ECG 5 read rule, rules hash {rules})")


if __name__ == "__main__":
    main()
