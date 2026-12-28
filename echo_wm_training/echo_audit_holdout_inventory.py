"""Metadata-only discovery of Mayo work-dataset holdouts for the Echo audit.

This module NEVER executes patient-level SQL, reads report text, persists data,
marks any external team's population as approved, or authorizes adjudication.
The work-dataset inventory is not a substitute for an owner-attested list
of all Echo training/validation/test populations across other datasets.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .echo_wall_motion_audit_preflight import (
    _KNOWN_RESERVED,
    _KNOWN_ECHO_EVIDENCE,
    _NAME,
    _POOL,
    _ROLE_ECHO_PROTECTED,
    _ROLE_ECHO_EVIDENCE,
    _ROLE_UNKNOWN,
    _validate_extra,
    _validate_table_roles,
)

_REQUIRED_STUDY = "CA-AGENTS-VAL-PHASE2"


@dataclass(repr=False)
class EchoHoldoutInventory:
    """Schema metadata only; table IDs still stay in the Mayo workspace."""

    tables: pd.DataFrame = field(repr=False)
    status: str = "OWNER_ATTESTATION_PENDING"
    all_training_holdouts_verified: bool = False
    scan_scope: str = "WORK_DATASET_ONLY_NOT_ALL_MAYO_PROJECTS"


def _work_dataset(eng) -> str:
    """Get an explicit BigQuery project.dataset; no SQL interpolation."""
    work = getattr(eng, "schemas", {}).get("work")
    if not isinstance(work, str):
        raise ValueError("Mayo work dataset not configured")
    clean = work.replace("\x60", "")
    parts = clean.split(".")
    if len(parts) != 2 or not all(
        re_part and all(c.isalnum() or c in "_-" for c in re_part)
        for re_part in parts
    ):
        raise ValueError("Unexpected BigQuery work dataset identifier")
    return clean


def discover_echo_audit_holdouts(
    eng, study: dict, *,
    extra_reserved_tables: tuple[str, ...] | None = None,
    additional_table_roles: dict[str, str] | None = None,
) -> EchoHoldoutInventory:
    """Review all visible work tables by schema, WITHOUT querying their rows.

    Classification is never guessed from a table name. The only builtin
    protected records are those explicitly declared by the Echo preflight.
    Any undisclosed person_id table remains unresolved; tables with other
    patient keys also remain outside verified independence.
    """
    if study.get("study_id") != _REQUIRED_STUDY:
        raise ValueError("Wrong Mayo study")
    if getattr(eng, "dialect", None) != "bigquery":
        raise ValueError("Mayo BigQuery required")
    extras = _validate_extra(extra_reserved_tables)
    roles = _validate_table_roles(additional_table_roles, extras)
    ds = _work_dataset(eng)

    items = list(eng.client.list_tables(ds))
    names = [item.table_id for item in items]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate table in metadata listing")
    if any(not isinstance(name, str) or not _NAME.fullmatch(name)
           for name in names):
        raise ValueError("Unexpected work table name in metadata listing")
    declared = set(_KNOWN_RESERVED) | set(extras) | set(roles) | {_POOL}
    missing = declared - set(names)
    if missing:
        # Missing declarations must fail closed: cannot certify isolation.
        raise ValueError(
            "A declared/protected work table is missing from the metadata inventory"
        )
    rows = []
    for item in sorted(items, key=lambda x: x.table_id):
        meta = eng.client.get_table(item.reference)
        columns = {col.name.lower() for col in meta.schema}
        name = item.table_id
        # Source evidence is intentionally not a training/holdout cohort.
        # Require exact code-generated schema if explicitly marked as
        # restricted Echo provenance; otherwise leave it unclassified.
        if roles.get(name) == _ROLE_ECHO_EVIDENCE:
            required = _KNOWN_ECHO_EVIDENCE[name]
            if not required.issubset(columns):
                raise ValueError("Echo evidence table schema does not match known snapshot")
        has_person = "person_id" in columns
        if name == _POOL:
            role, action = "SOURCE_POOL", "EXPLORATORY_NOT_REFERENCE"
        elif name in _KNOWN_RESERVED or name in extras:
            role, action = _ROLE_ECHO_PROTECTED, "PROTECTED_PREFLIGHT_REQUIRED"
        elif name in roles:
            role = roles[name]
            action = (
                "BLOCK_UNTIL_OWNER_CLASSIFICATION"
                if role == _ROLE_UNKNOWN
                else "DECLARED_PREFLIGHT_REQUIRED"
            )
        elif has_person:
            role, action = "UNDECLARED", "CLASSIFY_WITH_DATA_OWNER"
        else:
            role, action = "UNCLASSIFIED_SCHEMA", "REVIEW_PATIENT_LINEAGE_IF_APPLICABLE"
        if (name in declared and not has_person):
            # The patient-key overlap SQL cannot protect a declared
            # population without person_id.
            raise ValueError("Declared/protected table lacks person_id")
        rows.append({
            "table_name": name,
            "table_type": str(getattr(item, "table_type", "UNKNOWN")),
            "has_person_id": has_person,
            "has_split": "split" in columns,
            "has_study_id": "study_id" in columns,
            "has_alternate_patient_key": bool(
                columns.intersection({
                    "patient_dk", "patient_id", "person_source_value",
                    "patient_clinic_number", "clinic_number",
                })
            ),
            "role": role,
            "required_action": action,
        })
    result = pd.DataFrame(rows, columns=[
        "table_name", "table_type", "has_person_id", "has_split",
        "has_study_id", "has_alternate_patient_key", "role", "required_action",
    ])
    if (result.required_action == "CLASSIFY_WITH_DATA_OWNER").any():
        state = "UNDECLARED_PERSON_ID_TABLES_REQUIRE_OWNER_REVIEW"
    elif (result.required_action == "BLOCK_UNTIL_OWNER_CLASSIFICATION").any():
        state = "UNKNOWN_DECLARED_TABLES_REQUIRE_OWNER_REVIEW"
    elif result.has_alternate_patient_key.any():
        state = "ALTERNATE_PATIENT_KEYS_REQUIRE_LINEAGE_REVIEW"
    elif result.role.eq("UNCLASSIFIED_SCHEMA").any():
        state = "SCHEMA_ONLY_TABLES_REQUIRE_LINEAGE_REVIEW"
    else:
        state = "WORK_DATASET_CLASSIFIED_EXTERNAL_ATTESTATION_PENDING"
    return EchoHoldoutInventory(tables=result, status=state)


def safe_inventory_summary(inventory: EchoHoldoutInventory) -> dict[str, bool | str]:
    """No table names/row counts. All counts remain within Mayo."""
    if not isinstance(inventory, EchoHoldoutInventory):
        raise ValueError("Expected metadata-only inventory")
    t = inventory.tables
    return {
        "status": inventory.status,
        "work_dataset_metadata_scanned": True,
        "undeclared_person_id_tables_present": bool(t.required_action.eq(
            "CLASSIFY_WITH_DATA_OWNER"
        ).any()),
        "declared_unknown_purpose_tables_present": bool(t.required_action.eq(
            "BLOCK_UNTIL_OWNER_CLASSIFICATION"
        ).any()),
        "alternate_patient_key_tables_present": bool(
            t.has_alternate_patient_key.any()
        ),
        "schema_only_tables_need_lineage_review": bool(
            t.role.eq("UNCLASSIFIED_SCHEMA").any()
        ),
        "all_training_holdouts_verified": False,
        "clinical_audit_authorized": False,
    }
