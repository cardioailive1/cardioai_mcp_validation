"""Read-only Mayo Echo NOTE vs NOTE+IMPRESSIONS parser impact.

The module performs a strictly read-only comparison in the Mayo workspace.
Only thresholded, aggregate Booleans are returned; report text, source IDs,
clinical labels and unapproved examination identities never leave Mayo.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
import pandas as pd

from .dataset import load_config
from .labels import parse_report

_STUDY = "CA-AGENTS-VAL-PHASE2"
_POOL = "echo_wm_report_pool_20261211_v1"
_HEADS = ("wma_any", "terr_lad", "terr_rca", "terr_lcx", "global_hypokinesis")
_SOURCE_IDS = frozenset({"47918", "12315"})
_DATASET = re.compile(r"[A-Za-z0-9_-]+\.[A-Za-z0-9_]+\Z")
_FLAGS = (
    "impressions_present",
    "impressions_with_wm_interpretation",
    "impressions_only_wm_interpretation",
    "impressions_with_lvef",
    "impressions_only_lvef",
    "any_wm_head_change",
    "any_lvef_fill",
    "different_lvef_across_sections",
    "different_wm_heads_across_sections",
    "new_uncertainty_or_contradiction",
    "review_required",
)


@dataclass(repr=False)
class EchoImpressionsImpact:
    """Contains only aggregate statuses, never raw report content."""
    safe_flags: dict[str, bool] = field(repr=False)
    status: str = "EXPLORATORY_PARSER_IMPACT_NOT_CLINICAL_ADJUDICATION"
    source_reconciliation: str = "EXACT_ONE_TO_ONE_UNCHANGED_NOTE"
    original_pool_unchanged: bool = True
    output_tables_created: bool = False


def _different(a, b) -> bool:
    if pd.isna(a) and pd.isna(b):
        return False
    if pd.isna(a) or pd.isna(b):
        return True
    return bool(a != b)


def compare_echo_sections(note: str, impressions: str | None, *,
                          unmentioned_normal: bool) -> dict[str, bool]:
    """Pure candidate-label comparison. Not a clinical interpretation.

    Flags mismatches even if a concatenated parser silently selects the
    first LVEF value. Section conflicts must always be reviewed by a human.
    """
    if not isinstance(note, str) or not note.strip():
        raise ValueError("Missing source narrative")
    if impressions is not None and not isinstance(impressions, str):
        raise ValueError("Impressions should be text or missing")
    if type(unmentioned_normal) is not bool:
        raise ValueError("Explicit frozen parser policy required")
    imp = (impressions or "").strip()
    narrative = parse_report(note, unmentioned_normal=unmentioned_normal)
    impression = parse_report(imp, unmentioned_normal=unmentioned_normal)
    combined = parse_report(
        note if not imp else note + "\n\n" + imp,
        unmentioned_normal=unmentioned_normal,
    )
    n_ef, i_ef = narrative["report_lvef"], impression["report_lvef"]
    n_has, i_has = not pd.isna(n_ef), not pd.isna(i_ef)
    value_disagreement = bool(n_has and i_has and n_ef != i_ef)
    head_disagreement = any(
        not pd.isna(narrative[h]) and not pd.isna(impression[h])
        and narrative[h] != impression[h]
        for h in _HEADS
    )
    head_changed = any(_different(narrative[h], combined[h]) for h in _HEADS)
    newly_uncertain = (
        bool(combined["wm_contradictory"] or combined["wm_uncertain"])
        and not bool(narrative["wm_contradictory"] or narrative["wm_uncertain"])
    )
    flags = {
        "impressions_present": bool(imp),
        "impressions_with_wm_interpretation": bool(impression["wm_described"]),
        "impressions_only_wm_interpretation": bool(
            impression["wm_described"] and not narrative["wm_described"]
        ),
        "impressions_with_lvef": i_has,
        "impressions_only_lvef": i_has and not n_has,
        "any_wm_head_change": head_changed,
        "any_lvef_fill": bool(
            i_has and not n_has and not pd.isna(combined["report_lvef"])
        ),
        "different_lvef_across_sections": value_disagreement,
        "different_wm_heads_across_sections": head_disagreement,
        "new_uncertainty_or_contradiction": newly_uncertain,
    }
    flags["review_required"] = bool(
        head_changed or value_disagreement or head_disagreement
        or newly_uncertain or flags["any_lvef_fill"]
        or combined["wm_contradictory"] or combined["wm_uncertain"]
    )
    return flags


def _read_source_rows(eng, study: dict) -> pd.DataFrame:
    if study.get("study_id") != _STUDY or getattr(eng, "dialect", None) != "bigquery":
        raise ValueError("Mayo BigQuery environment required")
    ds = eng.schemas["modality"].replace(chr(96), "")
    if not _DATASET.fullmatch(ds):
        raise ValueError("Unexpected Echo dataset identifier")
    quote = chr(96)
    sql = f"""
WITH pool AS (
  SELECT CAST(echo_test_fpk AS STRING) AS fpk,
         CAST(row_source_id AS STRING) AS source_id,
         echo_report
  FROM {eng.work_name(_POOL)}
)
SELECT p.fpk, p.source_id, p.echo_report,
       t.ECHO_NOTE AS source_note,
       t.ECHO_IMPRESSIONS AS impressions
FROM pool p
LEFT JOIN {quote}{ds}.FACT_ECHO_TEST{quote} t
  ON p.fpk = CAST(t.ECHO_TEST_FPK AS STRING)
 AND p.source_id = CAST(t.ROW_SOURCE_ID AS STRING)
"""
    # Restricted Mayo memory only; never print or export this DataFrame.
    return eng.client.query(
        eng.render(sql, {}), location=eng.location
    ).to_dataframe()


def run_readonly_echo_impressions_impact(
    eng, study: dict, *, expected_n: int = 5000,
) -> EchoImpressionsImpact:
    """Fail closed for even one mismatched source row before comparing labels."""
    if type(expected_n) is not int or expected_n != 5000:
        raise ValueError("Only the frozen 5000-source-report pool is supported")
    if study.get("study_id") != _STUDY or getattr(eng, "dialect", None) != "bigquery":
        raise ValueError("Mayo BigQuery environment required")
    rows = _read_source_rows(eng, study)
    if len(rows) != expected_n:
        raise ValueError("Source rows do not reconcile one-to-one; review within Mayo")
    if rows[["fpk", "source_id"]].isna().any().any():
        raise ValueError("Missing source record key; review within Mayo")
    if rows[["fpk", "source_id"]].duplicated().any():
        raise ValueError("Duplicate source record keys; review within Mayo")
    if not rows.source_id.astype(str).isin(_SOURCE_IDS).all():
        raise ValueError("Unexpected source system; review within Mayo")
    if rows.source_note.isna().any() or rows.echo_report.isna().any():
        raise ValueError("Source note absent; review within Mayo")
    if not (rows.source_note == rows.echo_report).all():
        raise ValueError("Saved report text drift; review within Mayo")

    mode = load_config()["labels"]["unmentioned_normal"]
    if type(mode) is not bool:
        raise ValueError("Invalid frozen parser policy")
    small = max(11, int(study.get("small_cell", 11)))
    if small > expected_n:
        raise ValueError("Disclosure threshold exceeds sample size")
    counts = dict.fromkeys(_FLAGS, 0)
    for note, impressions in zip(rows.echo_report, rows.impressions):
        if pd.isna(impressions):
            impressions = None
        flags = compare_echo_sections(
            note, impressions, unmentioned_normal=mode,
        )
        for k in _FLAGS:
            counts[k] += int(flags[k])
    return EchoImpressionsImpact(
        safe_flags={k: bool(counts[k] >= small) for k in _FLAGS}
    )
