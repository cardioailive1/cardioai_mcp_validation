"""Synthetic-only create-only source evidence snapshot tests."""
import pandas as pd
import pytest

from echo_wm_training.eims_provisional_crosswalk import (
    prepare_provisional_echo_crosswalk,
)
from echo_wm_training.phase2_provisional_crosswalk_cohort import _make_preview
from echo_wm_training.phase2_accession_evidence_snapshot import (
    _MARKERS, _assert_readback_matches, prepare_source_evidence_snapshot,
    save_source_evidence_snapshot, verify_existing_source_evidence_snapshot,
)
from tests.test_echo_phase2_provisional_crosswalk_cohort import MemoryEngine, STUDY
from tests.test_eims_provisional_crosswalk import _inputs


def _prepared():
    base, staged, timing = _inputs()
    p = timing.private_pairs
    p["eims_accession"] = "ACC-" + p.person_id.astype(str)
    p["other_accession"] = p.eims_accession.copy()
    p.loc[p.person_id.eq(2), "other_accession"] = "DIFFERENT"
    cw = prepare_provisional_echo_crosswalk(
        base, staged, timing, small_cell=1, require_shared_accession=True,
    )
    preview = _make_preview(base, cw, expected_n=len(base), small_cell=11)
    evidence = prepare_source_evidence_snapshot(preview, expected_n=len(base))
    return base, preview, evidence


def test_source_evidence_is_immutable_versioned_unverified_and_private():
    base, preview, ev = _prepared()
    table = ev.private_evidence
    assert len(table) == len(base)
    assert list(table.person_id) == list(base.person_id)
    assert table.review_status.eq("PROVISIONAL_ADJUDICATION_CANDIDATE").any()
    for name, value in _MARKERS.items():
        assert table[name].eq(value).all()
    assert "model_scoring_permission" in table.columns
    assert "clinical_adjudication" in table.columns
    engine = MemoryEngine(base)
    with pytest.raises(PermissionError):
        save_source_evidence_snapshot(engine, STUDY, ev)
    assert engine.write_count == 0
    target = save_source_evidence_snapshot(
        engine, STUDY, ev, acknowledge_unverified=True,
    )
    assert target == "echo_phase2_accession_evidence_20261222_v1"
    assert engine.write_count == 1 and engine.overwrite_count == 0
    pd.testing.assert_frame_equal(base, engine.read_table("echo_analytic"))
    with pytest.raises(FileExistsError):
        save_source_evidence_snapshot(
            engine, STUDY, ev, acknowledge_unverified=True,
        )


def test_no_assumed_matching_if_accession_candidate_modified():
    _, preview, _ = _prepared()
    idx = preview.source_review.index[
        preview.source_review.review_status.eq("PROVISIONAL_ADJUDICATION_CANDIDATE")
    ][0]
    preview.source_review.loc[idx, "other_accession"] = "INVALID"
    with pytest.raises(ValueError, match="equal accession"):
        prepare_source_evidence_snapshot(preview, expected_n=len(preview.baseline))


def test_evidence_refuses_clinical_status_forgery():
    base, _, ev = _prepared()
    ev.private_evidence.loc[0, "model_scoring_permission"] = "ALLOWED"
    engine = MemoryEngine(base)
    with pytest.raises(ValueError, match="Clinical gating"):
        save_source_evidence_snapshot(
            engine, STUDY, ev, acknowledge_unverified=True,
        )
    assert engine.write_count == 0


def test_source_evidence_not_created_from_legacy_nonaccession_preview():
    base, staged, timing = _inputs()
    crosswalk = prepare_provisional_echo_crosswalk(
        base, staged, timing,
    )
    preview = _make_preview(
        base, crosswalk, expected_n=len(base), small_cell=11,
    )
    with pytest.raises(ValueError, match="Accession-gated"):
        prepare_source_evidence_snapshot(preview, expected_n=len(base))


def test_no_write_to_unapproved_nonversioned_location():
    base, _, ev = _prepared()
    engine = MemoryEngine(base)
    for target in ("echo_analytic", "echo_analytic_locked", "foo.x",
                   "echo_phase2_accession_evidence_20261222_v0"):
        with pytest.raises(ValueError, match="Invalid versioned"):
            save_source_evidence_snapshot(
                engine, STUDY, ev, target=target,
                acknowledge_unverified=True,
            )
    assert engine.write_count == 0



def test_bigquery_null_boolean_roundtrip_and_recovery_is_read_only():
    base, _, ev = _prepared()
    original = ev.private_evidence.copy(deep=True)
    # Simulate a BigQuery -> pandas Arrow BooleanDtype readback. Some
    # source rows have np.nan, which becomes pd.NA on return from BigQuery.
    actual = original.copy(deep=True)
    actual["competing_records"] = actual["competing_records"].astype("boolean")
    assert pd.isna(original["competing_records"]).any()
    assert actual["competing_records"].isna().any()
    _assert_readback_matches(original, actual)

    class BigQueryLikeEngine(MemoryEngine):
        def read_table(self, name):
            frame = super().read_table(name)
            if name.startswith("echo_phase2_accession_evidence_"):
                frame["competing_records"] = frame["competing_records"].astype(
                    "boolean"
                )
            return frame

    eng = BigQueryLikeEngine(base)
    target = save_source_evidence_snapshot(
        eng, STUDY, ev, acknowledge_unverified=True,
    )
    assert target.endswith("_v1")
    assert verify_existing_source_evidence_snapshot(eng, ev) == (
        "SAVED_SOURCE_EVIDENCE_VERIFIED_UNAPPROVED"
    )
    assert eng.write_count == 1 and eng.overwrite_count == 0
    pd.testing.assert_frame_equal(base, eng.tables["echo_analytic"])


def test_boolean_null_must_not_be_misread_as_false():
    _, _, ev = _prepared()
    original = ev.private_evidence.copy(deep=True)
    saved = original.copy(deep=True)
    saved["competing_records"] = saved["competing_records"].astype("boolean")
    pos = saved.index[saved["competing_records"].isna()][0]
    saved.loc[pos, "competing_records"] = False
    with pytest.raises(ValueError, match="differs from preview"):
        _assert_readback_matches(original, saved)


def test_readback_rejects_source_id_or_gate_mutations():
    base, _, ev = _prepared()
    original = ev.private_evidence.copy(deep=True)
    for field, new_val in (
        ("eims_accession", "WRONG-ACCESSION"),
        ("model_scoring_permission", "ALLOWED"),
    ):
        saved = original.copy(deep=True)
        saved["competing_records"] = saved["competing_records"].astype("boolean")
        saved.loc[0, field] = new_val
        with pytest.raises(ValueError, match="differs from preview"):
            _assert_readback_matches(original, saved)

    eng = MemoryEngine(base)
    with pytest.raises(FileNotFoundError):
        verify_existing_source_evidence_snapshot(eng, ev)
    assert eng.write_count == 0
