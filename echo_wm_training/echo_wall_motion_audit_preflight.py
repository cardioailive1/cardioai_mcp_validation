"""Read-only PRE-AUTHORIZATION Echo wall-motion report audit preflight.

Reads the separately versioned, unverified 5k Mayo source report pool.
Does not create a review manifest, assignments, blinded sheets, clinical
labels, BigQuery tables, or patient-level exports. Only statuses leave MCP
after local cumulative-disclosure review.

Clinical reference/exam-to-DICOM/final report gates remain unverified.
Cross-project overlaps are informational only when explicitly classified.
Unknown-purpose datasets remain blocking. No output certifies complete split
isolation beyond explicitly screened populations.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd

from annotation.select import load_tasks
from .dataset import load_config
from .labels import parse_report
from .wall_motion_audit_quota_screen import screen_report_audit_quotas

_POOL = "echo_wm_report_pool_20261211_v1"
# Every existing Echo validation cohort is protected from report-audit
# sampling overlap. Do not infer that versioned provisional cohorts are
# approved references merely because they are present in Mayo.
_KNOWN_RESERVED = (
    "echo_analytic",
    "echo_analytic_phase2_eims_epic_provisional_v1",
    "echo_analytic_phase2_eims_epic_provisional_v2",
    "echo_analytic_phase2_eims_epic_provisional_v3",
)
_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*\Z")
_ENDPOINTS = ("wma_any", "terr_lad", "terr_rca", "terr_lcx", "global_hypokinesis")
_ROLE_ECHO_PROTECTED = "ECHO_PROTECTED"
_ROLE_CROSS_PROJECT = "CROSS_PROJECT_INFORMATIONAL"
_ROLE_ECHO_DERIVED = "ECHO_DERIVED_INFORMATIONAL"
_ROLE_ECHO_EVIDENCE = "ECHO_SOURCE_EVIDENCE_INFORMATIONAL"
_ROLE_UNKNOWN = "UNKNOWN_PURPOSE"
# Scope-derived classification to a source table verified in this repo's
# Echo LVEF builder and config. Do not permit general Echo holdout demotion.
_KNOWN_ECHO_DERIVED = frozenset({"echo_lvef"})
# Two CREATE-ONLY patient-day evidence snapshots produced by the
# dedicated Phase 2 workflows. These are NOT training/holdout populations.
# Require exact names and schema; do not generalize to arbitrary Echo tables.
_KNOWN_ECHO_EVIDENCE: dict[str, frozenset[str]] = {
    "echo_phase2_accession_evidence_20261222_v1": frozenset({
        "person_id", "index_date", "review_status", "eims_fpk", "other_fpk",
        "eims_accession", "other_accession", "model_scoring_permission",
        "purpose", "clinical_adjudication", "source_examination_identity_status",
        "cohort_approval_status",
    }),
    "echo_phase2_accession_fallback_evidence_20261224_v1": frozenset({
        "person_id", "index_date", "review_status", "eims_fpk", "other_fpk",
        "eims_accession", "other_accession", "model_scoring_permission",
        "purpose", "clinical_adjudication", "hypothesis_version",
        "cohort_approval_status",
    }),
}
_ALLOWED_ROLES = {
    _ROLE_ECHO_PROTECTED, _ROLE_CROSS_PROJECT, _ROLE_ECHO_DERIVED,
    _ROLE_ECHO_EVIDENCE, _ROLE_UNKNOWN,
}


@dataclass(repr=False)
class EchoAuditPreflight:
    """Contains ONLY status outputs, not source identifiers or clinical text."""
    integrity_flags: pd.DataFrame = field(repr=False)
    separation_flags: pd.DataFrame = field(repr=False)
    quota_flags: pd.DataFrame = field(repr=False)
    review_schema: dict = field(repr=False)
    state: str = "PREPARATION_ONLY_NOT_AUTHORIZED"


def review_schema_contract(tasks: dict | None = None) -> dict:
    """Column NAMES ONLY for eventual authorized clinical audit artifacts.

    Mirrors annotation.label_audit's reader sheets; intentionally creates
    no patient-level key, report manifest, reader assignment or Excel file.
    """
    cfg = (tasks if tasks is not None else load_tasks()["label_audit"])["echo"]
    labels = tuple(cfg["labels"])
    values = tuple(cfg["values"])
    if labels != _ENDPOINTS or values != ("report_lvef",):
        raise ValueError("Unexpected clinical audit endpoint/value configuration")
    if cfg["id"] != "study_id" or cfg["text"] != "report_text":
        raise ValueError("Audit expects study_id/report_text; source FPK is not a verified study ID")
    return {
        "future_private_source_key": (
            "audit_id", "study_id", "person_id", "source_echo_test_fpk",
            "source_row_source_id", "source_index_date",
            "exam_identity_status", "final_signed_report_status",
            "dicom_match_status", "source_provenance",
        ),
        "future_blinded_auditor_sheet": (
            "audit_id", "text", *labels, *values, "note",
        ),
        "future_cardiologist_adjudication_sheet": (
            "audit_id", "text", *labels, *values, "note",
        ),
        "allowed_categorical_entries": ("1", "0", "U", "NM"),
        "workflow": ("tier0_auto_audit_required", "tier1_blinded_ds",
                     "tier2_cardiologist_disagreements_U_spot_check"),
    }


def verify_protocol(tasks: dict | None = None) -> dict:
    """Check exact label-audit sampling gates; no report data required."""
    cfg = tasks if tasks is not None else load_tasks()["label_audit"]
    echo = cfg["echo"]
    review_schema_contract(cfg)
    if not (int(echo["random"]) == 300 and int(echo["min_positive"]) == 100
            and int(echo["hard"]) == 25 and int(echo["missing"]) == 25):
        raise ValueError("Echo audit quota configuration changed")
    if not (float(cfg["second_auditor_fraction"]) == .20
            and float(cfg["cardiologist_spot_check_fraction"]) == .10):
        raise ValueError("Human review fractions changed")
    if not (cfg["auto_audit"]["verify_fraction"] == .25
            and cfg["adjudication"]["mode"] == "approve_reject"):
        raise ValueError("Automatic audit or adjudication policy changed")
    return {
        "random_reports": 300,
        "positive_per_endpoint": 100,
        "hard_per_endpoint": 25,
        "missing_lvef": 25,
        "tier0_required": True,
        "second_reader_fraction": .20,
        "cardiologist_spot_check_fraction": .10,
        "clinical_authorization": "PENDING",
    }


def _validate_extra(extra_reserved_tables) -> tuple[str, ...]:
    if extra_reserved_tables is None:
        return ()
    if isinstance(extra_reserved_tables, (str, bytes)):
        raise ValueError("Pass a sequence of explicit reserved work-table names")
    names = tuple(extra_reserved_tables)
    if len(names) != len(set(names)):
        raise ValueError("Duplicate reserved table")
    for name in names:
        if not isinstance(name, str) or not _NAME.fullmatch(name):
            raise ValueError("Reserved table must be an unqualified safe work-table name")
        if name == _POOL or name in _KNOWN_RESERVED:
            raise ValueError("Reserved table is source pool or already built-in")
    return names


def _validate_table_roles(additional_table_roles, reserved) -> dict[str, str]:
    """Explicit metadata classification; NEVER infer policy from table name.

    Known Echo cohorts cannot be reclassified. Legacy extra_reserved_tables
    stay strict ECHO_PROTECTED, and roles may not overlap those declarations.
    """
    if additional_table_roles is None:
        return {}
    if not isinstance(additional_table_roles, dict):
        raise ValueError("Additional table roles must be a mapping")
    roles = {}
    for name, role in additional_table_roles.items():
        if not isinstance(name, str) or not _NAME.fullmatch(name):
            raise ValueError("Unsafe additional table name")
        if name == _POOL or name in _KNOWN_RESERVED:
            raise ValueError("Protected/source tables cannot be reclassified")
        if name in reserved:
            raise ValueError("Table declared both reserved and classified")
        if not isinstance(role, str) or role not in _ALLOWED_ROLES:
            raise ValueError("Unrecognized additional table role")
        if role == _ROLE_ECHO_DERIVED and name not in _KNOWN_ECHO_DERIVED:
            raise ValueError("Echo-derived classification is not verified for this table")
        if role == _ROLE_ECHO_EVIDENCE and name not in _KNOWN_ECHO_EVIDENCE:
            raise ValueError("Echo evidence classification is not verified for this table")
        roles[name] = role
    return roles


def _verify_evidence_metadata(eng, table_name: str) -> None:
    """Fail closed unless an explicitly named snapshot matches its code-derived schema.

    This checks only BigQuery metadata, not the clinical truth of source rows.
    """
    required = _KNOWN_ECHO_EVIDENCE.get(table_name)
    if required is None:
        raise ValueError("Unrecognized Echo evidence table")
    full = eng.work_name(table_name).replace(chr(96), "")
    meta = eng.client.get_table(full)
    columns = {c.name.lower() for c in meta.schema}
    if not required.issubset(columns):
        raise ValueError("Echo evidence table schema does not match known snapshot")


def integrity_sql() -> str:
    """Never exports patient identifiers or counts."""
    return f"""
SELECT
  COUNT(*) = 5000 AS correct_size,
  COUNT(DISTINCT CAST(person_id AS STRING)) = 5000 AS distinct_people,
  COUNT(DISTINCT CAST(echo_test_fpk AS STRING)) = 5000 AS distinct_source_fpks,
  COUNTIF(
    person_id IS NULL OR index_date IS NULL OR echo_test_fpk IS NULL
    OR row_source_id IS NULL OR echo_report IS NULL
    OR LENGTH(TRIM(echo_report)) = 0
  ) = 0 AS required_fields_populated,
  COUNTIF(CAST(row_source_id AS STRING) NOT IN ('12315', '47918')) = 0
    AS expected_source_provenance,
  COUNTIF(
    COALESCE(cohort_use, '') != 'EXPLORATORY_REPORT_AUDIT_ONLY'
    OR COALESCE(clinical_reference_status, '') != 'UNVERIFIED'
    OR COALESCE(dicom_match_status, '') != 'NOT_VERIFIED'
    OR COALESCE(sampling_seed, -1) != 20261211
  ) = 0 AS unverified_status_retained
FROM {{{{work}}}}.{_POOL}
"""


def overlap_sql(table_name: str) -> str:
    """Read-only patient-level separation for a declared *work* table."""
    if not isinstance(table_name, str) or not _NAME.fullmatch(table_name) or table_name == _POOL:
        raise ValueError("Unsafe reserved table")
    return f"""
SELECT NOT EXISTS (
  SELECT 1
  FROM {{{{work}}}}.{_POOL} p
  JOIN {{{{work}}}}.{table_name} h
    ON CAST(p.person_id AS STRING) = CAST(h.person_id AS STRING)
) AS no_patient_overlap
"""


def _query_one(eng, sql: str) -> pd.DataFrame:
    if getattr(eng, "dialect", None) != "bigquery":
        raise ValueError("Mayo BigQuery required")
    result = eng.client.query(eng.render(sql, {}), location=eng.location).to_dataframe()
    if len(result) != 1:
        raise ValueError("Unexpected preflight result shape")
    if result.isna().any().any():
        raise ValueError("Null preflight result")
    return result


def lvef_missing_quota_screen(
    saved: pd.DataFrame, *, tasks: dict | None = None, model_config: dict | None = None,
) -> bool:
    """PRIVATE aggregate eligibility for the audit's missing-value stratum.

    Finds LVEF keywords where configured model parser returns no number.
    This is not an assertion of source clinical truth or a completed audit.
    """
    cfg = tasks if tasks is not None else load_tasks()["label_audit"]
    verify_protocol(cfg)
    mcfg = model_config if model_config is not None else load_config()
    if type(mcfg["labels"]["unmentioned_normal"]) is not bool:
        raise ValueError("Unknown Echo parser mode")
    if len(saved) != 5000 or not {"person_id", "index_date", "echo_test_fpk", "echo_report"}.issubset(saved):
        raise ValueError("Unexpected private saved pool")
    if saved.person_id.isna().any() or saved.person_id.duplicated().any():
        raise ValueError("Nonunique or missing patient identities")
    if saved.echo_test_fpk.isna().any() or saved.echo_test_fpk.duplicated().any():
        raise ValueError("Nonunique or missing source FPKs")
    texts = saved.echo_report
    if texts.isna().any() or not texts.map(lambda v: isinstance(v, str) and bool(v.strip())).all():
        raise ValueError("Missing source report text")
    keywords = re.compile(cfg["echo"]["values"]["report_lvef"]["keywords"], re.I)
    missing = 0
    for t in texts:
        if keywords.search(t) and pd.isna(parse_report(
            t, unmentioned_normal=mcfg["labels"]["unmentioned_normal"],
        )["report_lvef"]):
            missing += 1
    return bool(missing >= int(cfg["echo"]["missing"]))


def run_echo_audit_preflight(
    eng, study: dict, *,
    extra_reserved_tables: tuple[str, ...] | None = None,
    additional_table_roles: dict[str, str] | None = None,
) -> EchoAuditPreflight:
    """No writes and no reviewer/case assignment. Keep outputs inside Mayo."""
    if study.get("study_id") != "CA-AGENTS-VAL-PHASE2":
        raise ValueError("Unexpected study")
    verify_protocol()
    extras = _validate_extra(extra_reserved_tables)
    roles = _validate_table_roles(additional_table_roles, extras)

    if not eng.table_exists(eng.work_name(_POOL)):
        raise ValueError("Saved exploratory report pool not found")
    flags = _query_one(eng, integrity_sql())
    integrity = pd.DataFrame([{"check": c, "passed": bool(flags.iloc[0][c])}
                              for c in flags.columns])

    sep = []
    all_roles = {
        **{name: _ROLE_ECHO_PROTECTED for name in _KNOWN_RESERVED},
        **{name: _ROLE_ECHO_PROTECTED for name in extras},
        **roles,
    }
    for name, role in all_roles.items():
        if not eng.table_exists(eng.work_name(name)):
            raise ValueError(f"Declared work table does not exist: {name}")
        if role == _ROLE_ECHO_EVIDENCE:
            _verify_evidence_metadata(eng, name)
        result = _query_one(eng, overlap_sql(name))
        scope = (
            "KNOWN_PHASE2" if name in _KNOWN_RESERVED else
            "EXPLICIT_ADDITIONAL" if name in extras else
            "EXPLICIT_CROSS_PROJECT" if role == _ROLE_CROSS_PROJECT else
            "EXPLICIT_ECHO_DERIVED" if role == _ROLE_ECHO_DERIVED else
            "EXPLICIT_ECHO_SOURCE_EVIDENCE" if role == _ROLE_ECHO_EVIDENCE else
            "EXPLICIT_UNKNOWN" if role == _ROLE_UNKNOWN else
            "EXPLICIT_ECHO_PROTECTED"
        )
        sep.append({
            "work_table": name,
            "no_patient_overlap": bool(result.iloc[0].no_patient_overlap),
            "scope": scope,
            "role": role,
            "enforcement": (
                "BLOCK_IF_OVERLAP" if role == _ROLE_ECHO_PROTECTED else
                "INFORMATIONAL_ONLY" if role in (
                    _ROLE_CROSS_PROJECT, _ROLE_ECHO_DERIVED,
                    _ROLE_ECHO_EVIDENCE,
                ) else
                "BLOCK_UNTIL_CLASSIFIED"
            ),
        })
    separation = pd.DataFrame(sep)
    # The known tables + explicitly classified tables do not exhaust all
    # possible external training/holdout inventories.
    separation.attrs["additional_holdout_inventory"] = (
        "EXPLICIT_TABLES_ONLY_NOT_EXHAUSTIVE"
        if extras or roles else "NOT_DECLARED_NOT_VERIFIED"
    )
    separation.attrs["all_training_holdouts_verified"] = False

    # Fail closed on known/explicit Echo protected overlap and any unknown
    # classification, but do not block merely for documented cross-project
    # overlap. Do not fetch report text on blocked paths.
    protected = separation.role.eq(_ROLE_ECHO_PROTECTED)
    unknown = separation.role.eq(_ROLE_UNKNOWN)
    if not integrity.passed.all() or not separation.loc[protected, "no_patient_overlap"].all():
        blocking_state = "BLOCKED_INTEGRITY_OR_HOLDOUT_OVERLAP"
    elif unknown.any():
        blocking_state = "BLOCKED_UNCLASSIFIED_DATASET"
    else:
        blocking_state = None
    if blocking_state is not None:
        return EchoAuditPreflight(
            integrity, separation,
            pd.DataFrame(columns=("endpoint", "random_300_target_feasible",
                                  "parser_positive_topup_feasible",
                                  "hard_case_topup_feasible", "lvef_missing_25_feasible")),
            review_schema_contract(),
            state=blocking_state,
        )

    saved = eng.read_table(_POOL)  # Mayo-only; report text is never printed/exported
    quota = screen_report_audit_quotas(saved, expected_n=5000)
    quota["lvef_missing_25_feasible"] = lvef_missing_quota_screen(saved)
    quota_columns = (
        "random_300_target_feasible", "parser_positive_topup_feasible",
        "hard_case_topup_feasible", "lvef_missing_25_feasible",
    )
    if not quota[list(quota_columns)].all().all():
        status = "BLOCKED_SAMPLING_QUOTA"
    elif not extras and not roles:
        status = "PREPARATION_ONLY_ADDITIONAL_HOLDOUTS_UNVERIFIED"
    elif separation.role.isin((_ROLE_CROSS_PROJECT, _ROLE_ECHO_DERIVED,
                                   _ROLE_ECHO_EVIDENCE)).any():
        status = "PREPARATION_ONLY_INFORMATIONAL_OVERLAPS_DOCUMENTED"
    else:
        status = "PREPARATION_ONLY_NOT_AUTHORIZED"
    return EchoAuditPreflight(
        integrity, separation, quota, review_schema_contract(),
        state=status,
    )
