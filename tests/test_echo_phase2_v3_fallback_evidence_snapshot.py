"""Synthetic-only tests for versioned V3 fallback evidence. No Mayo data."""
import pandas as pd
import pytest

from echo_wm_training.eims_provisional_crosswalk import (
    _CANDIDATE, _FALLBACK_CANDIDATE, prepare_provisional_echo_crosswalk,
)
from echo_wm_training.phase2_provisional_crosswalk_cohort import (
    _make_preview, save_provisional_echo_cohort,
)
from echo_wm_training.phase2_v3_fallback_evidence_snapshot import (
    _MARKERS, prepare_v3_fallback_evidence_snapshot,
    save_v3_fallback_evidence_snapshot,
    verify_existing_v3_fallback_evidence_snapshot,
    verify_v3_against_saved_cohorts,
)
from tests.test_eims_provisional_crosswalk import _inputs
from tests.test_echo_phase2_provisional_crosswalk_cohort import (
    MemoryEngine, STUDY,
)


def _setup():
    base, staged, timing = _inputs()
    pairs = timing.private_pairs
    pairs["eims_accession"] = "ACC-" + pairs.person_id.astype(str)
    pairs["other_accession"] = pairs.eims_accession.copy()
    pairs.loc[pairs.person_id.eq(2), "eims_accession"] = None
    pairs.loc[pairs.person_id.eq(10), "other_accession"] = "DIFFERENT"
    cw = prepare_provisional_echo_crosswalk(
        base, staged, timing, small_cell=11,
        require_shared_accession=True,
        allow_missing_eims_accession_fallback=True,
    )
    preview = _make_preview(base, cw, expected_n=len(base), small_cell=11)
    return base, preview


def _all_versions(engine, base, preview):
    # The V1 and V2 mock tables are intentionally identical to V3 where
    # source volume values are shared. This verifies the read-only
    # V1/V2 consistency gate without claiming clinical source identity.
    engine.tables["echo_analytic_phase2_eims_epic_provisional_v1"] = (
        preview.version.copy(deep=True)
    )
    v2 = preview.version.copy(deep=True)
    v2.loc[v2.person_id.eq(2), "lv_end_systolic_volume"] = pd.NA
    engine.tables["echo_analytic_phase2_eims_epic_provisional_v2"] = v2


def test_v3_preparation_retains_fallback_and_prohibits_clinical_promotion():
    base, preview = _setup()
    evidence = prepare_v3_fallback_evidence_snapshot(
        preview, expected_n=len(base),
    )
    saved = evidence.private_evidence
    statuses = saved.set_index("person_id").review_status
    assert statuses.loc[1] == _CANDIDATE
    assert statuses.loc[2] == _FALLBACK_CANDIDATE
    assert statuses.loc[10] == "ACCESSION_CONFLICT"
    assert len(saved) == len(base)
    assert all(saved[name].eq(value).all()
               for name, value in _MARKERS.items())
    assert saved["model_scoring_permission"].eq("PROHIBITED").all()


def test_v3_evidence_cannot_be_generated_from_strict_v2():
    base, staged, timing = _inputs()
    pairs = timing.private_pairs
    pairs["eims_accession"] = "ACC-" + pairs.person_id.astype(str)
    pairs["other_accession"] = pairs.eims_accession
    strict = prepare_provisional_echo_crosswalk(
        base, staged, timing, small_cell=11, require_shared_accession=True,
    )
    strict_preview = _make_preview(
        base, strict, expected_n=len(base), small_cell=11,
    )
    with pytest.raises(ValueError, match="No V3 fallback"):
        prepare_v3_fallback_evidence_snapshot(
            strict_preview, expected_n=len(base),
        )


def test_v3_evidence_fails_on_fallback_conflict_and_timestamp_mismatch():
    base, preview = _setup()
    source = preview.source_review
    idx = source.index[source.person_id.eq(2)][0]
    source.loc[idx, "eims_accession"] = "WRONG"
    with pytest.raises(ValueError, match="accession decision"):
        prepare_v3_fallback_evidence_snapshot(preview, expected_n=len(base))
    source.loc[idx, "eims_accession"] = None
    source.loc[idx, "eims_datetime"] = "2026-12-01 15:01:10"
    with pytest.raises(ValueError, match="timestamp mismatch"):
        prepare_v3_fallback_evidence_snapshot(preview, expected_n=len(base))


def test_v3_snapshots_are_create_only_and_readback_recoverable():
    base, preview = _setup()
    evidence = prepare_v3_fallback_evidence_snapshot(
        preview, expected_n=len(base),
    )

    class ArrowNullableEngine(MemoryEngine):
        def read_table(self, name):
            frame = super().read_table(name)
            if name.startswith("echo_phase2_accession_fallback_evidence_"):
                frame["competing_records"] = frame["competing_records"].astype(
                    "boolean"
                )
            return frame

    engine = ArrowNullableEngine(base)
    with pytest.raises(PermissionError, match="acknowledgement"):
        save_v3_fallback_evidence_snapshot(engine, STUDY, evidence)
    assert engine.write_count == 0
    result = save_v3_fallback_evidence_snapshot(
        engine, STUDY, evidence, acknowledge_unverified=True,
    )
    assert result == "echo_phase2_accession_fallback_evidence_20261224_v1"
    assert verify_existing_v3_fallback_evidence_snapshot(
        engine, evidence,
    ) == "SAVED_V3_FALLBACK_EVIDENCE_VERIFIED_UNAPPROVED"
    assert engine.write_count == 1 and engine.overwrite_count == 0
    pd.testing.assert_frame_equal(base, engine.tables["echo_analytic"])
    with pytest.raises(FileExistsError):
        save_v3_fallback_evidence_snapshot(
            engine, STUDY, evidence, acknowledge_unverified=True,
        )


def test_v3_read_only_comparison_uses_all_three_saved_versions():
    base, preview = _setup()
    engine = MemoryEngine(base)
    _all_versions(engine, base, preview)
    assert verify_v3_against_saved_cohorts(engine, preview) == (
        "V3_COHORT_COMPARISON_CHECK_OK_UNAPPROVED"
    )
    assert engine.write_count == 0 and engine.overwrite_count == 0
    bad = engine.tables["echo_analytic_phase2_eims_epic_provisional_v1"]
    bad.loc[bad.person_id.eq(2), "lv_end_systolic_volume"] = pd.NA
    with pytest.raises(ValueError, match="absent from V1"):
        verify_v3_against_saved_cohorts(engine, preview)


def test_v3_persistence_keeps_other_cohorts_unchanged():
    base, preview = _setup()
    engine = MemoryEngine(base)
    _all_versions(engine, base, preview)
    saved_original = engine.read_table("echo_analytic")
    saved_v1 = engine.read_table("echo_analytic_phase2_eims_epic_provisional_v1")
    saved_v2 = engine.read_table("echo_analytic_phase2_eims_epic_provisional_v2")
    verify_v3_against_saved_cohorts(engine, preview)
    target = save_provisional_echo_cohort(
        engine, STUDY, preview,
        target="echo_analytic_phase2_eims_epic_provisional_v3",
        acknowledge_unapproved=True,
    )
    assert target.endswith("_v3")
    pd.testing.assert_frame_equal(saved_original, engine.read_table("echo_analytic"))
    pd.testing.assert_frame_equal(saved_v1, engine.read_table(
        "echo_analytic_phase2_eims_epic_provisional_v1"
    ))
    pd.testing.assert_frame_equal(saved_v2, engine.read_table(
        "echo_analytic_phase2_eims_epic_provisional_v2"
    ))
