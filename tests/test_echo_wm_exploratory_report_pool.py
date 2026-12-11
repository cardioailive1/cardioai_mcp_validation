"""Synthetic-only exploratory Echo report audit pool safety tests."""
import pandas as pd
import pytest

from echo_wm_training import echo_wm_exploratory_report_pool as m


STUDY = {
    "study_id": "CA-AGENTS-VAL-PHASE2", "index_start": "2021-01-01",
    "index_end": "2024-12-31",
    "modality": {"echo": {"mcp": {
        "echo_test_table": "FACT_ECHO_TEST", "schema": "{modality}",
        "echo_test_columns": {"datetime": "ECHO_PERFORMED_DTM", "test_key": "ECHO_TEST_FPK",
                              "patient_dk": "PATIENT_DK", "note": "ECHO_NOTE",
                              "performed_test_dk": "ECHO_PERFORMED_TEST_DK"},
        "dim_patient": {"table": "{modality}.DIM_PATIENT", "patient_dk": "PATIENT_DK",
                        "clinic_number": "PATIENT_CLINIC_NUMBER", "merged_flag": "PATIENT_MERGED_FLAG"},
        "person_map": {"table": "{cdm}.person", "person_id_column": "person_id",
                       "clinic_number_column": "person_source_value"},
        "test_type": {"table": "{modality}.DIM_ECHO_TEST", "key": "ECHO_TEST_DK",
                      "description": "ECHO_TEST_DESCRIPTION"},
    }}},
}


def _sample(n=300):
    return pd.DataFrame({
        "person_id": range(n), "index_date": ["2022-11-02"] * n,
        "echo_test_fpk": [f"f{i}" for i in range(n)],
        "row_source_id": ["12315"] * n,
        "echo_report": ["Normal wall motion."] * n,
    })


def _quota(all_good=True):
    return pd.DataFrame([{
        "endpoint": x, "random_300_target_feasible": all_good,
        "parser_positive_topup_feasible": all_good,
        "hard_case_topup_feasible": all_good,
    } for x in ("wma_any", "terr_lad", "terr_rca", "terr_lcx", "global_hypokinesis")])


class Query:
    def __init__(self, frame):
        self.frame = frame

    def to_dataframe(self):
        return self.frame.copy(deep=True)


class Client:
    def __init__(self, sample, supported=True):
        self.sample = sample
        self.supported = supported
        self.calls = []

    def query(self, sql, location=None):
        self.calls.append(sql)
        if "AS target_supported" in sql:
            return Query(pd.DataFrame([{"target_supported": self.supported,
                                        "random_300_possible": self.supported}]))
        return Query(self.sample)


class Engine:
    dialect = "bigquery"
    location = "US"

    def __init__(self, sample, supported=True):
        self.client = Client(sample, supported)
        self.tables = {}
        self.writes = 0

    def render(self, sql, extra):
        return sql.replace("{{modality}}", "mayo").replace("{{cdm}}", "omop").replace("{{work}}", "private")

    def work_name(self, name):
        return "private." + name

    def table_exists(self, name):
        return name in self.tables

    def write_table(self, *_args, **_kwargs):
        raise AssertionError("Unsafe overwrite")

    def write_table_new(self, df, target):
        if self.table_exists(self.work_name(target)):
            raise FileExistsError(target)
        self.writes += 1
        self.tables[self.work_name(target)] = df.copy(deep=True)
        return self.work_name(target)


def test_query_is_source_wide_excludes_validation_people_and_competing_exams():
    sql = m.selection_sql(STUDY)
    assert "NOT EXISTS" in sql and "{{work}}.echo_analytic" in sql
    assert "COUNT(DISTINCT echo_test_fpk) = 1" in sql
    assert "COUNT(DISTINCT patient_dk) = 1" in sql
    assert "COUNT(DISTINCT COALESCE(echo_report, '')) = 1" in sql
    assert "PARTITION BY person_id" in sql
    assert "ROW_SOURCE_ID" in sql
    assert "WRITE_TRUNCATE" not in sql and "CREATE TABLE" not in sql
    assert "LIMIT 5000" in sql
    assert "FARM_FINGERPRINT" in sql


def test_read_only_eligibility_does_not_pull_private_rows():
    eng = Engine(_sample())
    result = m.preview_source_eligibility(eng, STUDY)
    assert bool(result.iloc[0].target_supported)
    assert eng.writes == 0
    assert len(eng.client.calls) == 1
    assert "echo_report\nFROM one_day_per_person" not in eng.client.calls[0]


def test_no_report_fetch_when_insufficient():
    eng = Engine(_sample(), supported=False)
    with pytest.raises(ValueError, match="Insufficient"):
        m.preview_exploratory_report_pool(eng, STUDY, target_n=300)
    assert len(eng.client.calls) == 1
    assert eng.writes == 0


def test_preview_synthetic_and_create_only(monkeypatch):
    monkeypatch.setattr(m, "screen_report_audit_quotas", lambda frame, expected_n: _quota())
    eng = Engine(_sample())
    p = m.preview_exploratory_report_pool(eng, STUDY, target_n=300)
    assert len(p.private_sample) == 300
    assert eng.writes == 0
    with pytest.raises(PermissionError):
        m.save_exploratory_report_pool(eng, STUDY, p)
    with pytest.raises(ValueError, match="Unsafe"):
        m.save_exploratory_report_pool(eng, STUDY, p, target="echo_analytic", acknowledge_unverified=True)
    name = m.save_exploratory_report_pool(eng, STUDY, p, acknowledge_unverified=True)
    assert name.endswith("echo_wm_report_pool_20261211_v1")
    assert eng.writes == 1
    assert eng.tables[name].clinical_reference_status.eq("UNVERIFIED").all()
    with pytest.raises(FileExistsError):
        m.save_exploratory_report_pool(eng, STUDY, p, acknowledge_unverified=True)


def test_refuse_write_when_quota_or_source_changes(monkeypatch):
    monkeypatch.setattr(m, "screen_report_audit_quotas", lambda frame, expected_n: _quota(False))
    eng = Engine(_sample())
    p = m.preview_exploratory_report_pool(eng, STUDY, target_n=300)
    with pytest.raises(ValueError, match="quotas"):
        m.save_exploratory_report_pool(eng, STUDY, p, acknowledge_unverified=True)
    assert eng.writes == 0
    monkeypatch.setattr(m, "screen_report_audit_quotas", lambda frame, expected_n: _quota(True))
    p = m.preview_exploratory_report_pool(eng, STUDY, target_n=300)
    eng.client.sample.loc[0, "echo_report"] = "Changed source report."
    with pytest.raises(ValueError, match="Source changed"):
        m.save_exploratory_report_pool(eng, STUDY, p, acknowledge_unverified=True)
    assert eng.writes == 0


def test_reject_bad_sample_and_study():
    frame = _sample()
    frame.loc[0, "person_id"] = frame.loc[1, "person_id"]
    with pytest.raises(ValueError, match="patient/exam-disjoint"):
        m._validate_sample(frame, target_n=300)
    with pytest.raises(ValueError, match="Unexpected study"):
        m.eligibility_sql({**STUDY, "study_id": "wrong"})
