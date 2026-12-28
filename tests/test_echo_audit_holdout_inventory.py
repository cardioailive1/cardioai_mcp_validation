"""Synthetic metadata-only tests: no Mayo data, no patient queries/writes."""
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from echo_wm_training import echo_wall_motion_audit_preflight as audit
from echo_wm_training.echo_audit_holdout_inventory import (
    discover_echo_audit_holdouts, safe_inventory_summary,
)

STUDY = {"study_id": "CA-AGENTS-VAL-PHASE2"}


@dataclass
class _Column:
    name: str


class _Client:
    def __init__(self, table_columns):
        self.cols = table_columns
        self.calls = []

    def list_tables(self, dataset):
        self.calls.append(("list_tables", dataset))
        return [
            SimpleNamespace(table_id=n, reference=n, table_type="TABLE")
            for n in self.cols
        ]

    def get_table(self, ref):
        self.calls.append(("get_table", ref))
        return SimpleNamespace(schema=[_Column(c) for c in self.cols[ref]])

    def query(self, *_args, **_kwargs):
        raise AssertionError("Metadata discovery must never query patient data")

    def load_table_from_dataframe(self, *_args, **_kwargs):
        raise AssertionError("Metadata discovery must never write a table")


class _Engine:
    dialect = "bigquery"

    def __init__(self, additional=None, work="\x60mayo-project\x60.cardioai_work"):
        self.schemas = {"work": work}
        tables = {
            name: ["person_id", "index_date"]
            for name in (audit._POOL, *audit._KNOWN_RESERVED)
        }
        tables.update(additional or {})
        self.client = _Client(tables)

    def read_table(self, *_args, **_kwargs):
        raise AssertionError("Must not load report text or patient-level records")

    def query(self, *_args, **_kwargs):
        raise AssertionError("Must not query patient-level records")

    def write_table(self, *_args, **_kwargs):
        raise AssertionError("Must not persist inventory")

    def write_table_new(self, *_args, **_kwargs):
        raise AssertionError("Must not persist inventory")


def test_metadata_only_inventory_detects_undeclared_tables_and_protects_v3():
    eng = _Engine({
        "other_team_cohort": ["person_id", "split"],
        "legacy_keyed": ["patient_dk", "event_date"],
        "unrelated_metadata": ["id"],
        "hcman_locked_splits": ["person_id", "split"],
        "echo_lvef": ["person_id", "lvef"],
    })
    inventory = discover_echo_audit_holdouts(
        eng, STUDY,
        additional_table_roles={
            "hcman_locked_splits": "CROSS_PROJECT_INFORMATIONAL",
            "echo_lvef": "ECHO_DERIVED_INFORMATIONAL",
        },
    )
    assert inventory.status == "UNDECLARED_PERSON_ID_TABLES_REQUIRE_OWNER_REVIEW"
    t = inventory.tables.set_index("table_name")
    assert t.loc["other_team_cohort", "required_action"] == "CLASSIFY_WITH_DATA_OWNER"
    assert t.loc["legacy_keyed", "has_alternate_patient_key"]
    assert t.loc["legacy_keyed", "required_action"] == "REVIEW_PATIENT_LINEAGE_IF_APPLICABLE"
    assert t.loc["echo_analytic_phase2_eims_epic_provisional_v3", "role"] == "ECHO_PROTECTED"
    assert t.loc["hcman_locked_splits", "role"] == "CROSS_PROJECT_INFORMATIONAL"
    assert t.loc["echo_lvef", "role"] == "ECHO_DERIVED_INFORMATIONAL"
    summary = safe_inventory_summary(inventory)
    assert summary["undeclared_person_id_tables_present"]
    assert summary["alternate_patient_key_tables_present"]
    assert not summary["all_training_holdouts_verified"]
    assert not summary["clinical_audit_authorized"]
    assert eng.client.calls[0] == ("list_tables", "mayo-project.cardioai_work")
    assert all(action in {"list_tables", "get_table"} for action, _ in eng.client.calls)


def test_metadata_only_inventory_does_not_infer_clearance_from_all_known_tables():
    eng = _Engine()
    inventory = discover_echo_audit_holdouts(eng, STUDY)
    assert inventory.status == "WORK_DATASET_CLASSIFIED_EXTERNAL_ATTESTATION_PENDING"
    assert not inventory.all_training_holdouts_verified
    assert not safe_inventory_summary(inventory)["all_training_holdouts_verified"]


def test_missing_protected_table_fails_closed():
    eng = _Engine()
    del eng.client.cols["echo_analytic_phase2_eims_epic_provisional_v2"]
    with pytest.raises(ValueError, match="missing from the metadata inventory"):
        discover_echo_audit_holdouts(eng, STUDY)


def test_unknown_classification_never_becomes_informational_without_owner():
    eng = _Engine({"another_population": ["person_id"]})
    result = discover_echo_audit_holdouts(
        eng, STUDY, additional_table_roles={"another_population": "UNKNOWN_PURPOSE"},
    )
    assert result.status == "UNKNOWN_DECLARED_TABLES_REQUIRE_OWNER_REVIEW"
    row = result.tables.set_index("table_name").loc["another_population"]
    assert row.required_action == "BLOCK_UNTIL_OWNER_CLASSIFICATION"
    with pytest.raises(ValueError, match="cannot be reclassified"):
        discover_echo_audit_holdouts(
            eng, STUDY, additional_table_roles={
                "echo_analytic_phase2_eims_epic_provisional_v3":
                    "CROSS_PROJECT_INFORMATIONAL",
            },
        )


def test_no_person_id_on_declared_table_fails_closed():
    eng = _Engine({"other_holdout": ["patient_dk"]})
    with pytest.raises(ValueError, match="lacks person_id"):
        discover_echo_audit_holdouts(
            eng, STUDY, extra_reserved_tables=("other_holdout",),
        )


def test_metadata_schema_listing_permissions_and_identifiers_fail_closed():
    eng = _Engine()
    with pytest.raises(ValueError, match="Wrong Mayo study"):
        discover_echo_audit_holdouts(eng, {"study_id": "OTHER"})
    eng.schemas["work"] = "bad schema;DROP"
    with pytest.raises(ValueError, match="work dataset identifier"):
        discover_echo_audit_holdouts(eng, STUDY)
    eng = _Engine({"BAD-NAME": ["person_id"]})
    with pytest.raises(ValueError, match="Unexpected work table name"):
        discover_echo_audit_holdouts(eng, STUDY)



def test_known_v2_v3_evidence_snapshots_can_be_explicitly_classified():
    expected = audit._KNOWN_ECHO_EVIDENCE
    eng = _Engine({
        name: sorted(fields) for name, fields in expected.items()
    })
    inventory = discover_echo_audit_holdouts(
        eng, STUDY,
        additional_table_roles={
            name: "ECHO_SOURCE_EVIDENCE_INFORMATIONAL"
            for name in expected
        },
    )
    t = inventory.tables.set_index("table_name")
    for name in expected:
        assert t.loc[name, "role"] == "ECHO_SOURCE_EVIDENCE_INFORMATIONAL"
        assert t.loc[name, "required_action"] == "DECLARED_PREFLIGHT_REQUIRED"
    assert inventory.status == "WORK_DATASET_CLASSIFIED_EXTERNAL_ATTESTATION_PENDING"
    assert safe_inventory_summary(inventory)["all_training_holdouts_verified"] is False


def test_evidence_role_fails_closed_for_any_missing_schema_marker():
    expected = audit._KNOWN_ECHO_EVIDENCE
    name = next(iter(expected))
    cols = sorted(expected[name] - {"purpose"})
    eng = _Engine({name: cols})
    with pytest.raises(ValueError, match="schema does not match"):
        discover_echo_audit_holdouts(
            eng, STUDY,
            additional_table_roles={
                name: "ECHO_SOURCE_EVIDENCE_INFORMATIONAL"
            },
        )
    with pytest.raises(ValueError, match="not verified"):
        discover_echo_audit_holdouts(
            _Engine({"arbitrary_evidence": cols}), STUDY,
            additional_table_roles={
                "arbitrary_evidence": "ECHO_SOURCE_EVIDENCE_INFORMATIONAL"
            },
        )


def test_known_evidence_remains_unclassified_without_explicit_role():
    expected = audit._KNOWN_ECHO_EVIDENCE
    eng = _Engine({name: sorted(fields) for name, fields in expected.items()})
    inventory = discover_echo_audit_holdouts(eng, STUDY)
    assert inventory.status == "UNDECLARED_PERSON_ID_TABLES_REQUIRE_OWNER_REVIEW"
    t = inventory.tables.set_index("table_name")
    assert all(t.loc[name, "role"] == "UNDECLARED" for name in expected)



def test_alternate_patient_key_requires_lineage_review_not_clearance():
    eng = _Engine({"sample_patients": ["patient_dk"]})
    inventory = discover_echo_audit_holdouts(eng, STUDY)
    assert inventory.status == "ALTERNATE_PATIENT_KEYS_REQUIRE_LINEAGE_REVIEW"
    assert not inventory.all_training_holdouts_verified
    assert safe_inventory_summary(inventory)["alternate_patient_key_tables_present"]


def test_schema_only_table_requires_owner_lineage_review():
    eng = _Engine({"sample_patients_df": ["id"]})
    inventory = discover_echo_audit_holdouts(eng, STUDY)
    assert inventory.status == "SCHEMA_ONLY_TABLES_REQUIRE_LINEAGE_REVIEW"
    assert safe_inventory_summary(inventory)["schema_only_tables_need_lineage_review"]
