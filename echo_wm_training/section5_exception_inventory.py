"""Read-only draft of signed Echo section 5e completeness exception requests.

This is NOT the clinical exception register: it does not determine that a
gap is source-limited, sign an exception, estimate clinical endpoints, or
run model validation. It compares the original saved cohort to the separate
engineering-only provisional cohort using configured element targets.

Patient-day input and all percentages remain private inside Mayo MCP.
No BigQuery writes, no patient-level exports and no automatic disclosures.
"""
from __future__ import annotations

import pandas as pd

from cardioai_mcp.config import load_cohort
from cardioai_mcp.qc import completeness

_KEYS = ("person_id", "index_date")
_STUDY_COHORT = "echo"
_ORIGINAL = "echo_analytic"
_PROVISIONAL = "echo_analytic_phase2_eims_epic_provisional_v1"

# These are requests for evidence, not statements that a source limitation
# has been established. Do not fill in a clinical rationale automatically.
_EVIDENCE = {
    "bmi": "Verify source BMI/height/weight coverage, SNOMED joins, units, date window and derivation.",
    "height": "Verify available source heights, SNOMED mappings, units, index-day window and join exclusions.",
    "weight": "Verify available source weights, SNOMED mappings, units, index-day window and join exclusions.",
    "lv_end_diastolic_volume": "Compare FACT_ECHO_RESULTS EDV availability to same-test FPK, EDV/ESV method pairs, units, exclusions and unverified cross-source links.",
    "lv_end_systolic_volume": "Compare FACT_ECHO_RESULTS ESV availability to same-test FPK, EDV/ESV method pairs, units, exclusions and unverified cross-source links.",
    "la_diameter": "Check recognized LA diameter result names and dimensions; LA volume/index is not an approved substitute.",
    "wall_motion": "Check original cohort report extraction/regex versus signed parser; never substitute provisional text labels for adjudicated reference.",
    "image_quality": "Compare source image-quality fields and report wording with extraction, null fallback and missing DICOM evidence.",
    "clinical_indication": "Check report indication sections and visit fallback, then identify source absence versus parsing limitations.",
    "lvef_expert": "Source expert LVEF and clinical reference identity are required; no completeness exception.",
}
_DEFAULT_EVIDENCE = "Check source field availability, vocabulary/concept mapping, index-day window, filters and joins."


def _normalize(frame: pd.DataFrame, *, expected_n: int) -> pd.DataFrame:
    if not set(_KEYS).issubset(frame):
        raise ValueError("Cohort is missing patient-day identity columns")
    if len(frame) != expected_n or expected_n < 1:
        raise ValueError("Unexpected saved cohort cardinality")
    out = frame.copy(deep=False)
    keys = out[list(_KEYS)].copy()
    keys["index_date"] = pd.to_datetime(
        keys["index_date"], errors="raise"
    ).dt.date
    if keys.isna().any().any() or keys.duplicated().any():
        raise ValueError("Invalid duplicate or null patient/index-day identity")
    return keys


def prepare_section5_exception_inventory(
    original: pd.DataFrame,
    provisional: pd.DataFrame,
    *,
    cohort=None,
    expected_n: int = 1500,
) -> pd.DataFrame:
    """Make an INTERNAL draft showing all required elements below target.

    Every reason is explicitly unknown; no flags or heuristics can assert
    a source-system limitation or clinical approval. This returns only
    aggregated element-level values, never patient identifiers.
    """
    if cohort is None:
        cohort = load_cohort(_STUDY_COHORT)
    if cohort.key != _STUDY_COHORT:
        raise ValueError("Expected the configured Echo cohort")
    a = _normalize(original, expected_n=expected_n)
    b = _normalize(provisional, expected_n=expected_n)
    merged = a.merge(b, on=list(_KEYS), how="outer",
                     indicator=True, validate="one_to_one")
    if len(merged) != expected_n or not merged["_merge"].eq("both").all():
        raise ValueError("Original and provisional patient-day identities differ")

    required = [e for e in cohort.deck_elements if e.required]
    required_names = {e.name for e in required}
    for name, frame in ((_ORIGINAL, original), (_PROVISIONAL, provisional)):
        absent = required_names - set(frame.columns)
        if absent:
            raise ValueError(f"{name} missing required cohort fields: {sorted(absent)}")
    # Avoid a misleading draft on a config that was already signed/modified.
    if cohort.raw.get("completeness_exceptions"):
        raise ValueError("Existing signed exceptions require a separate review")

    old = completeness(cohort, original).set_index("element")
    new = completeness(cohort, provisional).set_index("element")
    blocked = set(cohort.raw.get("exception_never") or [])
    rows = []
    for e in required:
        before, after, target = (
            float(old.loc[e.name, "observed"]),
            float(new.loc[e.name, "observed"]),
            float(e.expected_completeness),
        )
        if after + 1e-9 >= target:
            continue
        gate = (
            "NOT_ELIGIBLE_REFERENCE_OR_INPUT"
            if e.role == "reference" or e.name in blocked
            else "NEEDS_CLINICAL_GATE_REVIEW"
            if e.name == "image_quality"
            else "POSSIBLE_ONLY_IF_ALL_SIGNED_5E_CONDITIONS_PASS"
        )
        rows.append({
            "element": e.name,
            "domain": e.domain,
            "source_type": e.src.get("type", "unknown"),
            "target_pct": round(100 * target, 2),
            "original_pct": round(100 * before, 2),
            "provisional_pct": round(100 * after, 2),
            "change_pp": round(100 * (after - before), 2),
            "shortfall_pp": round(100 * (target - after), 2),
            "draft_gate": gate,
            "gap_origin": "UNVERIFIED_SOURCE_VS_EXTRACTION",
            "required_evidence": _EVIDENCE.get(e.name, _DEFAULT_EVIDENCE),
            "source_evidence_reference": "NOT_RECORDED",
            "complete_case_endpoint_check": "NOT_RUN_SCORING_BLOCKED",
            "element_signed": False,
        })
    fields = [
        "element", "domain", "source_type", "target_pct", "original_pct",
        "provisional_pct", "change_pp", "shortfall_pp", "draft_gate",
        "gap_origin", "required_evidence", "source_evidence_reference",
        "complete_case_endpoint_check", "element_signed",
    ]
    return pd.DataFrame(rows, columns=fields)


def run_section5_exception_inventory(eng, study: dict, *,
                                     expected_n: int = 1500) -> pd.DataFrame:
    """Read both existing named tables, returning a restricted draft only."""
    if study.get("study_id") != "CA-AGENTS-VAL-PHASE2":
        raise ValueError("Wrong study configuration")
    original = eng.read_table(_ORIGINAL)
    provisional = eng.read_table(_PROVISIONAL)
    return prepare_section5_exception_inventory(
        original, provisional, expected_n=expected_n,
    )


def inventory_status_only(draft: pd.DataFrame) -> pd.DataFrame:
    """Column-name and workflow status only; no cohort percentages or counts."""
    required = {"element", "draft_gate", "gap_origin", "element_signed"}
    if not required.issubset(draft):
        raise ValueError("Unexpected exception draft schema")
    if draft["element"].duplicated().any():
        raise ValueError("Duplicate element in draft")
    return draft[["element", "draft_gate", "gap_origin"]].copy()
