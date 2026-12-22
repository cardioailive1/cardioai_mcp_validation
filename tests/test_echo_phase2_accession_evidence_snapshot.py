"""Synthetic-only create-only source evidence snapshot tests."""
import pandas as pd
import pytest

from echo_wm_training.eims_provisional_crosswalk import (
    prepare_provisional_echo_crosswalk,
)
from echo_wm_training.phase2_provisional_crosswalk_cohort import _make_preview
from echo_wm_training.phase2_accession_evidence_snapshot import (
    _MARKERS, prepare_source_evidence_snapshot, save_source_evidence_snapshot,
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
