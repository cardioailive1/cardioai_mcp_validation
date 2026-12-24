"""Synthetic, isolated staging cohort tests. No live Mayo data or writes."""
import pandas as pd
import pytest

from echo_wm_training.eims_provisional_crosswalk import (
    prepare_provisional_echo_crosswalk,
)
from echo_wm_training.phase2_provisional_crosswalk_cohort import (
    DEFAULT_STAGING_NAME, _make_preview,
    preview_provisional_echo_cohort, save_provisional_echo_cohort,
)
from tests.test_eims_provisional_crosswalk import _inputs


STUDY = {"study_id": "CA-AGENTS-VAL-PHASE2", "small_cell": 11}


class MemoryEngine:
    def __init__(self, baseline):
        self.tables = {"echo_analytic": baseline.copy(deep=True)}
        self.write_count = 0
        self.overwrite_count = 0

    def read_table(self, name):
        return self.tables[name].copy(deep=True)

    def work_name(self, name):
        return name

    def table_exists(self, name):
        return name in self.tables

    def write_table_new(self, frame, name):
        if name in self.tables:
            raise FileExistsError(name)
        self.write_count += 1
        self.tables[name] = frame.copy(deep=True)
        return name

    def write_table(self, *_a, **_kw):
        self.overwrite_count += 1
        raise AssertionError("Unsafe overwrite method cannot be used")

    def save_view(self, *_a, **_kw):
        raise AssertionError("save_view overwrites existing tables")


def _preview():
    base, stage, timing = _inputs()
    crosswalk = prepare_provisional_echo_crosswalk(
        base, stage, timing, small_cell=11,
    )
    return base, _make_preview(
        base, crosswalk, expected_n=len(base), small_cell=11,
    )


def test_preview_is_full_saved_schema_preserving_only_missing_volume_fills():
    base, preview = _preview()
    assert preview.status == "PROVISIONAL_NOT_CLINICALLY_ADJUDICATED"
    assert len(preview.version) == len(base)
    assert list(preview.version.columns) == list(base.columns)
    assert preview.version.index_date.equals(base.index_date)
    assert preview.version.person_id.equals(base.person_id)
    assert len(preview.private_completeness) == 27
    assert int(preview.private_completeness.required.sum()) == 19
    new = preview.version.set_index("person_id")
    assert new.loc[1, "lv_end_diastolic_volume"] == 101.
    assert new.loc[1, "lv_end_systolic_volume"] == 40.
    assert new.loc[2, "lv_end_diastolic_volume"] == 88.
    assert new.loc[2, "lv_end_systolic_volume"] == 41.
    assert pd.isna(new.loc[3, "lv_end_diastolic_volume"])
    assert pd.isna(new.loc[4, "lv_end_diastolic_volume"])
    assert new.loc[8, "lv_end_diastolic_volume"] == 107.
    assert new.loc[10, "lv_end_diastolic_volume"] == 110.
    pd.testing.assert_frame_equal(base, _inputs()[0])


def test_read_only_preview_does_not_write(monkeypatch):
    base, _ = _preview()
    engine = MemoryEngine(base)
    crosswalk = prepare_provisional_echo_crosswalk(
        *_inputs()[:2], _inputs()[2], small_cell=11,
    )
    import echo_wm_training.phase2_provisional_crosswalk_cohort as module
    monkeypatch.setattr(module, "run_provisional_echo_crosswalk",
                        lambda eng, study, **_kwargs: crosswalk)
    preview = preview_provisional_echo_cohort(
        engine, STUDY, expected_n=len(base),
    )
    assert len(preview.version) == len(base)
    assert engine.write_count == engine.overwrite_count == 0
    assert list(engine.tables) == ["echo_analytic"]


def test_create_requires_explicit_unapproved_acknowledgment():
    base, preview = _preview()
    engine = MemoryEngine(base)
    with pytest.raises(PermissionError, match="acknowledge_unapproved"):
        save_provisional_echo_cohort(engine, STUDY, preview)
    assert engine.write_count == 0
    assert list(engine.tables) == ["echo_analytic"]


def test_invalid_name_and_existing_version_fail_closed():
    base, preview = _preview()
    engine = MemoryEngine(base)
    for name in (
        "echo_analytic", "echo_analytic_phase2_eims_v1",
        "echo_analytic_phase2_eims_epic_provisional_v0",
        "echo_analytic_locked", "other_dataset.table",
    ):
        with pytest.raises(ValueError, match="provisional"):
            save_provisional_echo_cohort(
                engine, STUDY, preview,
                target=name, acknowledge_unapproved=True,
            )
    engine.tables[DEFAULT_STAGING_NAME] = base.copy(deep=True)
    with pytest.raises(FileExistsError, match="already exists"):
        save_provisional_echo_cohort(
            engine, STUDY, preview, acknowledge_unapproved=True,
        )
    assert engine.write_count == 0


def test_provisional_create_and_readback_preserves_original():
    base, preview = _preview()
    engine = MemoryEngine(base)
    name = save_provisional_echo_cohort(
        engine, STUDY, preview, acknowledge_unapproved=True,
    )
    assert name == DEFAULT_STAGING_NAME
    assert engine.write_count == 1
    assert engine.overwrite_count == 0
    pd.testing.assert_frame_equal(base, engine.tables["echo_analytic"])
    assert len(engine.tables[DEFAULT_STAGING_NAME]) == len(base)
    with pytest.raises(FileExistsError):
        save_provisional_echo_cohort(
            engine, STUDY, preview, acknowledge_unapproved=True,
        )


def test_stale_saved_cohort_and_mutated_preview_rejected():
    base, preview = _preview()
    changed = MemoryEngine(base)
    changed.tables["echo_analytic"].loc[0, "age"] = 90
    with pytest.raises(ValueError, match="changed"):
        save_provisional_echo_cohort(
            changed, STUDY, preview, acknowledge_unapproved=True,
        )
    assert changed.write_count == 0
    engine = MemoryEngine(base)
    preview.version.loc[0, "lv_end_diastolic_volume"] = 999.
    with pytest.raises(ValueError, match="changed|replaced"):
        save_provisional_echo_cohort(
            engine, STUDY, preview, acknowledge_unapproved=True,
        )
    assert engine.write_count == 0


def test_readback_row_order_not_assumed():
    base, preview = _preview()

    class ReorderedEngine(MemoryEngine):
        def read_table(self, name):
            return super().read_table(name).iloc[::-1].reset_index(drop=True)

    engine = ReorderedEngine(base)
    assert save_provisional_echo_cohort(
        engine, STUDY, preview, acknowledge_unapproved=True,
        target="echo_analytic_phase2_eims_epic_provisional_v2",
    ).endswith("_v2")


def test_equivalent_numeric_patient_id_dtypes_do_not_block_staging():
    # BigQuery and the staged overlay may use differing integer/nullable/
    # numeric pandas dtypes for identical patient identifiers. Exact
    # one-to-one identity must still pass without string/fuzzy matching.
    base, preview = _preview()
    preview.overlay["person_id"] = preview.overlay["person_id"].astype("float64")
    engine = MemoryEngine(base)
    saved = save_provisional_echo_cohort(
        engine, STUDY, preview, acknowledge_unapproved=True,
    )
    assert saved == DEFAULT_STAGING_NAME
    assert engine.write_count == 1
    pd.testing.assert_frame_equal(engine.tables["echo_analytic"], base)


def test_changed_or_duplicate_overlay_patient_keys_rejected_before_write():
    base, preview = _preview()
    preview.overlay.loc[0, "person_id"] = 999999
    engine = MemoryEngine(base)
    with pytest.raises(ValueError, match="patient-day identities"):
        save_provisional_echo_cohort(
            engine, STUDY, preview, acknowledge_unapproved=True,
        )
    assert engine.write_count == 0

    base, preview = _preview()
    preview.overlay.loc[1, "person_id"] = preview.overlay.loc[0, "person_id"]
    engine = MemoryEngine(base)
    with pytest.raises(ValueError, match="duplicate patient-day"):
        save_provisional_echo_cohort(
            engine, STUDY, preview, acknowledge_unapproved=True,
        )
    assert engine.write_count == 0


def test_multiple_duplicate_saved_keys_and_different_sizes_rejected():
    base, _ = _preview()
    cbase, stage, timing = _inputs()
    crosswalk = prepare_provisional_echo_crosswalk(
        cbase, stage, timing, small_cell=11,
    )
    with pytest.raises(ValueError, match="cardinality"):
        _make_preview(base, crosswalk, expected_n=1500, small_cell=11)
    duplicate = base.copy()
    duplicate.loc[1, "person_id"] = duplicate.loc[0, "person_id"]
    with pytest.raises(ValueError, match="duplicate|identity|keys|readiness"):
        _make_preview(duplicate, crosswalk, expected_n=len(base), small_cell=11)



def test_accession_gated_v2_is_staged_only_by_explicit_opt_in():
    from echo_wm_training.phase2_provisional_crosswalk_cohort import _make_preview
    base, staged, timing = _inputs()
    p = timing.private_pairs
    p["eims_accession"] = "ACC-" + p.person_id.astype(str)
    p["other_accession"] = p.eims_accession
    p.loc[p.person_id.eq(2), "other_accession"] = "DIFFERENT"
    p.loc[p.person_id.eq(10), "other_accession"] = None
    crosswalk = prepare_provisional_echo_crosswalk(
        base, staged, timing, small_cell=1, require_shared_accession=True,
    )
    preview = _make_preview(
        base, crosswalk, expected_n=len(base), small_cell=11,
    )
    out = preview.version.set_index("person_id")
    assert out.loc[1, "lv_end_diastolic_volume"] == 101.0
    assert pd.isna(out.loc[2, "lv_end_systolic_volume"])
    assert pd.isna(out.loc[10, "lv_end_diastolic_volume"])
    # Existing saved values and conservative EIMS-only candidates untouched.
    assert out.loc[2, "lv_end_diastolic_volume"] == 88.0
    assert out.loc[8, "lv_end_diastolic_volume"] == 107.0
    engine = MemoryEngine(base)
    with pytest.raises(PermissionError):
        save_provisional_echo_cohort(
            engine, STUDY, preview,
            target="echo_analytic_phase2_eims_epic_provisional_v2",
        )
    name = save_provisional_echo_cohort(
        engine, STUDY, preview,
        target="echo_analytic_phase2_eims_epic_provisional_v2",
        acknowledge_unapproved=True,
    )
    assert name.endswith("_v2")
    assert engine.write_count == 1 and engine.overwrite_count == 0
    assert "echo_analytic" in engine.tables
    pd.testing.assert_frame_equal(base, engine.tables["echo_analytic"])



def test_v3_read_only_preview_propagates_conditional_fallback(monkeypatch):
    import echo_wm_training.phase2_provisional_crosswalk_cohort as module
    from echo_wm_training.eims_provisional_crosswalk import _FALLBACK_CANDIDATE

    base, staged, timing = _inputs()
    p = timing.private_pairs
    p["eims_accession"] = "ACC-" + p.person_id.astype(str)
    p["other_accession"] = p.eims_accession.copy()
    p.loc[p.person_id.eq(2), "eims_accession"] = None
    p.loc[p.person_id.eq(10), "other_accession"] = "CONFLICTING"

    def stub_runner(_eng, _study, *, require_shared_accession,
                    allow_missing_eims_accession_fallback):
        assert require_shared_accession
        assert allow_missing_eims_accession_fallback
        return prepare_provisional_echo_crosswalk(
            base, staged, timing, small_cell=11,
            require_shared_accession=require_shared_accession,
            allow_missing_eims_accession_fallback=allow_missing_eims_accession_fallback,
        )

    monkeypatch.setattr(module, "run_provisional_echo_crosswalk", stub_runner)
    eng = MemoryEngine(base)
    preview = preview_provisional_echo_cohort(
        eng, STUDY, expected_n=len(base),
        require_shared_accession=True,
        allow_missing_eims_accession_fallback=True,
    )
    assert preview.status == "PROVISIONAL_NOT_CLINICALLY_ADJUDICATED"
    assert preview.source_review.set_index("person_id").loc[
        2, "review_status"
    ] == _FALLBACK_CANDIDATE
    assert preview.version.set_index("person_id").loc[
        2, "lv_end_systolic_volume"
    ] == 41.
    assert preview.source_review.set_index("person_id").loc[
        10, "review_status"
    ] == "ACCESSION_CONFLICT"
    assert pd.isna(preview.version.set_index("person_id").loc[
        10, "lv_end_diastolic_volume"
    ])
    assert eng.write_count == 0 and eng.overwrite_count == 0
    assert set(eng.tables) == {"echo_analytic"}
