"""Synthetic-only tests for the Echo source-report audit preflight."""
import pandas as pd
import pytest
from types import SimpleNamespace

from echo_wm_training import echo_wall_motion_audit_preflight as m


def _saved(n=5000):
    return pd.DataFrame({
        "person_id": range(n),
        "index_date": ["2022-07-01"] * n,
        "echo_test_fpk": [f"test-{i}" for i in range(n)],
        "row_source_id": ["12315"] * n,
        "echo_report": ["Normal wall motion. LVEF 52%."] * n,
    })


class _Result:
    def __init__(self, frame):
        self.frame = frame

    def to_dataframe(self):
        return self.frame.copy(deep=True)


class _Client:
    def __init__(self, owner):
        self.owner = owner

    def get_table(self, full):
        name = full.removeprefix("private.")
        columns = self.owner.columns.get(name, ())
        return SimpleNamespace(schema=[SimpleNamespace(name=c) for c in columns])

    def query(self, sql, location=None):
        self.owner.queries.append(sql)
        if "AS correct_size" in sql:
            return _Result(pd.DataFrame([{
                "correct_size": self.owner.integrity_ok,
                "distinct_people": True,
                "distinct_source_fpks": True,
                "required_fields_populated": True,
                "expected_source_provenance": True,
                "unverified_status_retained": True,
            }]))
        if "AS no_patient_overlap" in sql:
            source = sql.split("JOIN private.")[1].split()[0]
            return _Result(pd.DataFrame([{
                "no_patient_overlap": self.owner.overlap.get(source, True)
            }]))
        raise AssertionError("Only read-only integrity and overlap checks allowed")


class _Engine:
    dialect = "bigquery"
    location = "US"

    def __init__(self, extra=()):
        self.known = {
            m._POOL, *m._KNOWN_RESERVED, *extra,
        }
        self.queries = []
        self.overlap = {}
        self.columns = {}
        self.integrity_ok = True
        self.reads = 0
        self.writes = 0
        self.client = _Client(self)

    def work_name(self, name):
        return f"private.{name}"

    def table_exists(self, name):
        return name.removeprefix("private.") in self.known

    def render(self, sql, extra):
        return sql.replace("{{work}}", "private")

    def read_table(self, name):
        assert name == m._POOL
        self.reads += 1
        return _saved()

    def write_table(self, *_args, **_kwargs):
        self.writes += 1
        raise AssertionError("No writes allowed")

    def write_table_new(self, *_args, **_kwargs):
        self.writes += 1
        raise AssertionError("No writes allowed")


def _quota():
    return pd.DataFrame([{
        "endpoint": x,
        "random_300_target_feasible": True,
        "parser_positive_topup_feasible": True,
        "hard_case_topup_feasible": True,
    } for x in m._ENDPOINTS])


def test_contract_matches_real_protocol_without_generating_worklists():
    p = m.verify_protocol()
    assert (p["random_reports"], p["positive_per_endpoint"],
            p["hard_per_endpoint"], p["missing_lvef"]) == (300, 100, 25, 25)
    schema = m.review_schema_contract()
    assert schema["future_blinded_auditor_sheet"] == (
        "audit_id", "text", *m._ENDPOINTS, "report_lvef", "note"
    )
    assert "person_id" in schema["future_private_source_key"]
    assert "person_id" not in schema["future_blinded_auditor_sheet"]
    assert "auto_wma_any" not in schema["future_blinded_auditor_sheet"]


def test_sql_only_uses_saved_work_tables():
    assert "echo_wm_report_pool_20261211_v1" in m.integrity_sql()
    assert "AS distinct_people" in m.integrity_sql()
    assert "{{work}}.echo_analytic" in m.overlap_sql("echo_analytic")
    with pytest.raises(ValueError, match="Unsafe"):
        m.overlap_sql("echo_analytic;DROP TABLE x")
    with pytest.raises(ValueError, match="sequence"):
        m._validate_extra("train_rows")
    with pytest.raises(ValueError, match="Duplicate"):
        m._validate_extra(("train_rows", "train_rows"))
    with pytest.raises(ValueError, match="Unsafe|source pool"):
        m._validate_extra(("echo_wm_report_pool_20261211_v1",))


def test_preflight_read_only_and_no_implicit_training_claim(monkeypatch):
    monkeypatch.setattr(m, "screen_report_audit_quotas", lambda frame, expected_n: _quota())
    monkeypatch.setattr(m, "lvef_missing_quota_screen", lambda frame: False)
    eng = _Engine()
    result = m.run_echo_audit_preflight(eng, {"study_id": "CA-AGENTS-VAL-PHASE2"})
    assert result.integrity_flags.passed.all()
    assert result.separation_flags.no_patient_overlap.all()
    assert result.separation_flags.attrs["additional_holdout_inventory"] == "NOT_DECLARED_NOT_VERIFIED"
    assert result.quota_flags.lvef_missing_25_feasible.eq(False).all()
    assert result.state == "BLOCKED_SAMPLING_QUOTA"
    assert eng.reads == 1
    assert eng.writes == 0
    assert len(eng.queries) == 1 + len(m._KNOWN_RESERVED)
    assert not any("echo_report" in sql and "SELECT echo_report" in sql for sql in eng.queries)


def test_declared_extra_holdout_overlap_blocks_report_fetch(monkeypatch):
    monkeypatch.setattr(m, "screen_report_audit_quotas", lambda *_args, **_kwargs:
                        (_ for _ in ()).throw(AssertionError("Do not parse reports")))
    eng = _Engine(("training_holdout",))
    eng.overlap["training_holdout"] = False
    result = m.run_echo_audit_preflight(
        eng, {"study_id": "CA-AGENTS-VAL-PHASE2"},
        extra_reserved_tables=("training_holdout",),
    )
    assert result.state == "BLOCKED_INTEGRITY_OR_HOLDOUT_OVERLAP"
    assert not bool(result.separation_flags.iloc[-1].no_patient_overlap)
    assert result.separation_flags.attrs["additional_holdout_inventory"] == "EXPLICIT_TABLES_ONLY_NOT_EXHAUSTIVE"
    assert eng.reads == 0 and eng.writes == 0


def test_fail_closed_if_missing_declared_table():
    eng = _Engine()
    with pytest.raises(ValueError, match="does not exist"):
        m.run_echo_audit_preflight(
            eng, {"study_id": "CA-AGENTS-VAL-PHASE2"},
            extra_reserved_tables=("must_exist",),
        )
    assert eng.reads == 0


def test_lvef_missing_quota_strict_boundary(monkeypatch):
    frame = _saved()
    frame.loc[:24, "echo_report"] = "LVEF missing"
    monkeypatch.setattr(m, "parse_report",
                        lambda t, unmentioned_normal: {
                            "report_lvef": float("nan") if t == "LVEF missing" else 52.0
                        })
    cfg = {"labels": {"unmentioned_normal": True}}
    assert m.lvef_missing_quota_screen(frame, model_config=cfg)
    frame.loc[24, "echo_report"] = "LVEF 52%"
    assert not m.lvef_missing_quota_screen(frame, model_config=cfg)
    frame.loc[24, "person_id"] = frame.loc[23, "person_id"]
    with pytest.raises(ValueError, match="Nonunique"):
        m.lvef_missing_quota_screen(frame, model_config=cfg)



def test_cross_project_overlap_informational_only(monkeypatch):
    monkeypatch.setattr(m, "screen_report_audit_quotas", lambda *_args, **_kw: _quota())
    monkeypatch.setattr(m, "lvef_missing_quota_screen", lambda *_args, **_kw: True)
    eng = _Engine(("hcman_locked_splits", "mri_analytic_locked", "nidhi_cohort_ids"))
    for name in ("hcman_locked_splits", "mri_analytic_locked", "nidhi_cohort_ids"):
        eng.overlap[name] = False
    result = m.run_echo_audit_preflight(
        eng, {"study_id": "CA-AGENTS-VAL-PHASE2"},
        additional_table_roles={
            "hcman_locked_splits": "CROSS_PROJECT_INFORMATIONAL",
            "mri_analytic_locked": "CROSS_PROJECT_INFORMATIONAL",
            "nidhi_cohort_ids": "CROSS_PROJECT_INFORMATIONAL",
        },
    )
    assert result.state == "PREPARATION_ONLY_INFORMATIONAL_OVERLAPS_DOCUMENTED"
    assert eng.reads == 1 and eng.writes == 0
    assert result.separation_flags.attrs["all_training_holdouts_verified"] is False
    info = result.separation_flags.loc[
        result.separation_flags.role.eq("CROSS_PROJECT_INFORMATIONAL")
    ]
    assert len(info) == 3
    assert (~info.no_patient_overlap).all()
    assert info.enforcement.eq("INFORMATIONAL_ONLY").all()
    assert result.separation_flags.loc[
        result.separation_flags.role.eq("ECHO_PROTECTED"), "no_patient_overlap"
    ].all()


def test_unknown_purpose_blocks_even_when_cross_project_overlaps(monkeypatch):
    monkeypatch.setattr(m, "screen_report_audit_quotas", lambda *_a, **_kw:
                        (_ for _ in ()).throw(AssertionError("Do not load reports")))
    eng = _Engine(("hcman_cohort", "echo_lvef"))
    eng.overlap.update({"hcman_cohort": False, "echo_lvef": False})
    result = m.run_echo_audit_preflight(
        eng, {"study_id": "CA-AGENTS-VAL-PHASE2"},
        additional_table_roles={
            "hcman_cohort": "CROSS_PROJECT_INFORMATIONAL",
            "echo_lvef": "UNKNOWN_PURPOSE",
        },
    )
    assert result.state == "BLOCKED_UNCLASSIFIED_DATASET"
    assert eng.reads == 0 and eng.writes == 0
    assert result.separation_flags.loc[
        result.separation_flags.work_table.eq("echo_lvef"), "enforcement"
    ].iloc[0] == "BLOCK_UNTIL_CLASSIFIED"


def test_explicit_echo_protected_overlap_still_blocks(monkeypatch):
    monkeypatch.setattr(m, "screen_report_audit_quotas", lambda *_args, **_kw:
                        (_ for _ in ()).throw(AssertionError("Do not load reports")))
    eng = _Engine(("another_echo_holdout", "mri_reference"))
    eng.overlap.update({"another_echo_holdout": False, "mri_reference": False})
    result = m.run_echo_audit_preflight(
        eng, {"study_id": "CA-AGENTS-VAL-PHASE2"},
        additional_table_roles={
            "another_echo_holdout": "ECHO_PROTECTED",
            "mri_reference": "CROSS_PROJECT_INFORMATIONAL",
        },
    )
    assert result.state == "BLOCKED_INTEGRITY_OR_HOLDOUT_OVERLAP"
    assert eng.reads == 0 and eng.writes == 0


def test_known_echo_cannot_be_demoted_and_roles_fail_closed():
    with pytest.raises(ValueError, match="cannot be reclassified"):
        m._validate_table_roles(
            {"echo_analytic": "CROSS_PROJECT_INFORMATIONAL"}, ()
        )
    with pytest.raises(ValueError, match="both reserved"):
        m._validate_table_roles(
            {"holdout_a": "CROSS_PROJECT_INFORMATIONAL"}, ("holdout_a",)
        )
    with pytest.raises(ValueError, match="Unrecognized"):
        m._validate_table_roles(
            {"other_dataset": "informational"}, ()
        )
    with pytest.raises(ValueError, match="must be a mapping"):
        m._validate_table_roles(("mri_reference",), ())
    with pytest.raises(ValueError, match="Unsafe"):
        m._validate_table_roles(
            {"mri_reference; DROP TABLE x": "UNKNOWN_PURPOSE"}, ()
        )


def test_legacy_extra_reserved_stays_protected(monkeypatch):
    monkeypatch.setattr(m, "screen_report_audit_quotas", lambda *_a, **_kw:
                        (_ for _ in ()).throw(AssertionError("Do not load reports")))
    eng = _Engine(("training_holdout",))
    eng.overlap["training_holdout"] = False
    result = m.run_echo_audit_preflight(
        eng, {"study_id": "CA-AGENTS-VAL-PHASE2"},
        extra_reserved_tables=("training_holdout",),
    )
    row = result.separation_flags.iloc[-1]
    assert row.role == "ECHO_PROTECTED"
    assert row.enforcement == "BLOCK_IF_OVERLAP"
    assert result.state == "BLOCKED_INTEGRITY_OR_HOLDOUT_OVERLAP"
    assert eng.reads == 0


def test_echo_lvef_derived_information_only(monkeypatch):
    monkeypatch.setattr(m, "screen_report_audit_quotas", lambda *_args, **_kw: _quota())
    monkeypatch.setattr(m, "lvef_missing_quota_screen", lambda *_args, **_kw: True)
    eng = _Engine(("echo_lvef", "hcman_locked_splits"))
    eng.overlap.update({"echo_lvef": False, "hcman_locked_splits": False})
    preflight = m.run_echo_audit_preflight(
        eng, {"study_id": "CA-AGENTS-VAL-PHASE2"},
        additional_table_roles={
            "echo_lvef": "ECHO_DERIVED_INFORMATIONAL",
            "hcman_locked_splits": "CROSS_PROJECT_INFORMATIONAL",
        },
    )
    assert preflight.state == "PREPARATION_ONLY_INFORMATIONAL_OVERLAPS_DOCUMENTED"
    assert eng.reads == 1 and eng.writes == 0
    item = preflight.separation_flags.set_index("work_table").loc["echo_lvef"]
    assert not item.no_patient_overlap
    assert item.role == "ECHO_DERIVED_INFORMATIONAL"
    assert item.scope == "EXPLICIT_ECHO_DERIVED"
    assert item.enforcement == "INFORMATIONAL_ONLY"
    assert preflight.separation_flags.attrs["all_training_holdouts_verified"] is False


def test_derived_role_cannot_demote_unverified_echo_table():
    with pytest.raises(ValueError, match="not verified"):
        m._validate_table_roles(
            {"some_other_echo_holdout": "ECHO_DERIVED_INFORMATIONAL"}, (),
        )
    with pytest.raises(ValueError, match="cannot be reclassified"):
        m._validate_table_roles(
            {"echo_analytic": "ECHO_DERIVED_INFORMATIONAL"}, (),
        )


def test_v2_v3_default_to_protected_and_overlap_blocks_before_loading_text(monkeypatch):
    """Saving new engineering cohorts must not weaken label-audit isolation."""
    monkeypatch.setattr(
        m, "screen_report_audit_quotas",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            AssertionError("Must not load source reports after Echo cohort overlap")
        ),
    )
    eng = _Engine()
    eng.overlap["echo_analytic_phase2_eims_epic_provisional_v3"] = False

    preflight = m.run_echo_audit_preflight(
        eng, {"study_id": "CA-AGENTS-VAL-PHASE2"}
    )
    assert preflight.state == "BLOCKED_INTEGRITY_OR_HOLDOUT_OVERLAP"
    assert eng.reads == 0 and eng.writes == 0
    protected = preflight.separation_flags.set_index("work_table")
    for version in ("v1", "v2", "v3"):
        row = protected.loc[
            f"echo_analytic_phase2_eims_epic_provisional_{version}"
        ]
        assert row.role == "ECHO_PROTECTED"
        assert row.enforcement == "BLOCK_IF_OVERLAP"

    for version in ("v2", "v3"):
        with pytest.raises(ValueError, match="cannot be reclassified"):
            m._validate_table_roles(
                {
                    f"echo_analytic_phase2_eims_epic_provisional_{version}":
                        "CROSS_PROJECT_INFORMATIONAL"
                },
                (),
            )



def test_known_v2_v3_evidence_tables_are_informational_not_holdouts(monkeypatch):
    monkeypatch.setattr(m, "screen_report_audit_quotas", lambda *_a, **_kw: _quota())
    monkeypatch.setattr(m, "lvef_missing_quota_screen", lambda *_a, **_kw: True)
    declared = m._KNOWN_ECHO_EVIDENCE
    eng = _Engine(declared.keys())
    eng.columns.update({
        name: sorted(cols) for name, cols in declared.items()
    })
    for name in declared:
        eng.overlap[name] = False  # Deliberate overlap with original cohort is OK.
    result = m.run_echo_audit_preflight(
        eng, {"study_id": "CA-AGENTS-VAL-PHASE2"},
        additional_table_roles={
            name: "ECHO_SOURCE_EVIDENCE_INFORMATIONAL"
            for name in declared
        },
    )
    assert result.state == "PREPARATION_ONLY_INFORMATIONAL_OVERLAPS_DOCUMENTED"
    assert result.separation_flags.attrs["all_training_holdouts_verified"] is False
    rows = result.separation_flags.set_index("work_table")
    for name in declared:
        r = rows.loc[name]
        assert not r.no_patient_overlap
        assert r.enforcement == "INFORMATIONAL_ONLY"
        assert r.scope == "EXPLICIT_ECHO_SOURCE_EVIDENCE"
    assert eng.writes == 0


def test_v3_evidence_role_schema_failure_blocks_before_report_loading(monkeypatch):
    monkeypatch.setattr(m, "screen_report_audit_quotas", lambda *_a, **_kw:
                        (_ for _ in ()).throw(AssertionError("Do not read source reports")))
    name = "echo_phase2_accession_fallback_evidence_20261224_v1"
    eng = _Engine((name,))
    eng.columns[name] = sorted(m._KNOWN_ECHO_EVIDENCE[name] - {"purpose"})
    with pytest.raises(ValueError, match="schema does not match"):
        m.run_echo_audit_preflight(
            eng, {"study_id": "CA-AGENTS-VAL-PHASE2"},
            additional_table_roles={name: "ECHO_SOURCE_EVIDENCE_INFORMATIONAL"},
        )
    assert eng.reads == 0 and eng.writes == 0

    with pytest.raises(ValueError, match="not verified"):
        m._validate_table_roles(
            {"arbitrary_echo_evidence": "ECHO_SOURCE_EVIDENCE_INFORMATIONAL"}, ()
        )
