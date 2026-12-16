"""ECG model (MobileNetV3-1D): preprocessing, readers, labels/splits, export safety, and training.

Needs torch (see requirements-ecg.txt); skipped cleanly when it is not installed.
"""
import base64
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
torch = pytest.importorskip("torch")

import synthetic_ecg as S  # noqa: E402
from ecg_training import runtime  # noqa: E402
from ecg_training.dataset import assign_splits, check_disjoint, load_config, make_labels  # noqa: E402
from ecg_training.io import read_muse_xml  # noqa: E402
from ecg_training.runtime.model import MobileNetV3ECG, build_model, load_model, n_params  # noqa: E402
from ecg_training.runtime.preprocess import ECGInputError, N_SAMPLES, preprocess  # noqa: E402
from ecg_training.train import fit_threshold, train  # noqa: E402


def corr(a, b):
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


# --------------------------------------------------------------------------- preprocessing
def test_output_contract_and_sample_rate_invariance():
    x500 = preprocess(S.ecg("stemi", fs=500, seed=5), 500, S.LEADS)
    assert x500.shape == (12, N_SAMPLES) and x500.dtype == np.float32
    for fs in (250, 1000):
        assert corr(x500, preprocess(S.ecg("stemi", fs=fs, seed=5), fs, S.LEADS)) > 0.97


def test_eight_lead_storage_derives_limb_leads_exactly():
    sig = S.ecg("normal", seed=2)
    keep = [0, 1, 6, 7, 8, 9, 10, 11]                     # GE MUSE stores I, II, V1-V6
    x8 = preprocess(sig[keep], 500, [S.LEADS[i] for i in keep])
    assert np.allclose(x8, preprocess(sig, 500, S.LEADS), atol=1e-5)


def test_units_and_lead_order_and_refusals():
    sig = S.ecg("af", seed=3)
    ref = preprocess(sig, 500, S.LEADS)
    assert np.allclose(preprocess(sig * 1000, 500, S.LEADS, units="uV"), ref, atol=1e-5)
    perm = np.random.default_rng(0).permutation(12)
    assert np.allclose(preprocess(sig[perm], 500, [S.LEADS[i] for i in perm]), ref, atol=1e-5)
    assert np.allclose(preprocess(sig.T, 500, S.LEADS), ref, atol=1e-5)          # (N, 12) accepted
    for bad, kw in ((sig * 1000, {}), (sig[:, :4000], {}), (sig[:6], {"leads": S.LEADS[6:]})):
        with pytest.raises(ECGInputError):
            preprocess(bad, 500, kw.get("leads", S.LEADS))


def test_st_elevation_survives_filtering():
    """The 0.67 Hz zero-phase high-pass must not erase ST elevation (STEMI depends on it)."""
    st, norm = preprocess(S.ecg("stemi", seed=11), 500, S.LEADS), preprocess(S.ecg("normal", seed=11), 500, S.LEADS)
    assert st.std() > 0 and abs(st.mean() - norm.mean()) < 0.2       # no gross baseline drift added


def test_runtime_fingerprint_covers_preprocessing_and_model(tmp_path):
    for f in ("model.py", "preprocess.py"):
        (tmp_path / f).write_bytes((Path(runtime.__file__).parent / f).read_bytes())
    assert runtime.fingerprint(tmp_path) == runtime.fingerprint()
    (tmp_path / "preprocess.py").write_text((tmp_path / "preprocess.py").read_text().replace("HP_HZ, LP_HZ = 0.67", "HP_HZ, LP_HZ = 0.5"))
    assert runtime.fingerprint(tmp_path) != runtime.fingerprint()


# --------------------------------------------------------------------------- readers
def test_muse_xml_reader():
    sig = S.ecg("normal", seed=4)
    keep = [0, 1, 6, 7, 8, 9, 10, 11]
    leads = "".join(
        f"<LeadData><LeadID>{S.LEADS[i]}</LeadID><LeadAmplitudeUnitsPerBit>4.88</LeadAmplitudeUnitsPerBit>"
        f"<LeadAmplitudeUnits>MICROVOLTS</LeadAmplitudeUnits><WaveFormData>"
        f"{base64.b64encode(np.round(sig[i] * 1000 / 4.88).astype('<i2').tobytes()).decode()}</WaveFormData></LeadData>"
        for i in keep)
    xml = f"<RestingECG><Waveform><WaveformType>Median</WaveformType></Waveform><Waveform><WaveformType>Rhythm</WaveformType><SampleBase>500</SampleBase>{leads}</Waveform></RestingECG>"
    s, fs, names, units = read_muse_xml(xml.encode())
    assert fs == 500 and names == [S.LEADS[i] for i in keep] and units == "uV"
    assert corr(preprocess(s, fs, names, units), preprocess(sig, 500, S.LEADS)) > 0.999


# --------------------------------------------------------------------------- labels and splits
def evidence(n=400, seed=0):
    rnd = np.random.default_rng(seed)
    pid = rnd.integers(0, 150, n)
    return pd.DataFrame({
        "person_id": pid, "ecg_id": [f"e{i}" for i in range(n)], "waveform_uri": [f"u{i}" for i in range(n)],
        "ecg_date": pd.to_datetime("2016-01-01") + pd.to_timedelta(rnd.integers(0, 3000, n), "D"),
        "site": pid % 9, "confirmed": 1, "age": 30 + pid % 50,
        "read_text": rnd.choice(["Sinus rhythm.", "Atrial fibrillation with RVR.", "No evidence of atrial fibrillation.",
                                 "History of atrial flutter. Sinus rhythm.", None], n),
        "mi_dx": rnd.integers(0, 2, n), "stemi_dx": rnd.integers(0, 2, n), "nstemi_dx": rnd.integers(0, 2, n),
        "trop_pos": rnd.integers(0, 2, n), "mi_any_near": rnd.integers(0, 2, n)})


def test_label_rules():
    cfg = load_config()
    d = make_labels(evidence(), cfg)
    af = dict(zip(d.read_text, d.af))
    assert af["Atrial fibrillation with RVR."] == 1 and af["Sinus rhythm."] == 0
    assert af["No evidence of atrial fibrillation."] == 0 and af["History of atrial flutter. Sinus rhythm."] == 0
    assert d.loc[d.read_text.isna(), "af"].isna().all()
    pos = (d.mi_dx == 1) & (d.trop_pos == 1)
    assert (d.loc[~pos & (d.mi_any_near == 0), "acute_mi"] == 0).all()
    assert d.loc[~pos & (d.mi_any_near == 1), "acute_mi"].isna().all()               # ambiguous -> masked
    assert d.loc[pos, "acute_mi"].isna().all()       # ECG 5: none of these reads describes acute change -> masked
    off = make_labels(evidence(), {**cfg, "labels": {**cfg["labels"], "mi_requires_read": False}})
    assert (off.loc[pos, "acute_mi"] == 1).all() and (off.loc[off.stemi == 1, "acute_mi"] == 1).all()


MI_READS = {"Sinus rhythm. ST elevation in V1-V4, acute anterior injury.": (1, 1),
            "Acute inferior STEMI.": (1, 1),
            "Sinus rhythm. ST depression in V4-V6.": (1, None),              # acute MI yes, STEMI masked
            "Sinus rhythm. No ST elevation.": (None, None),                    # silent / negated -> masked
            "Sinus rhythm. Q waves, old inferior infarct.": (None, None),
            "Possible acute injury.": (None, None),                            # hedged -> masked
            None: (None, None)}


def test_ecg5_read_rule_masks_positives_and_keeps_negatives():
    cfg = load_config()
    assert cfg["labels"]["mi_requires_read"] is True
    reads = list(MI_READS)
    n = len(reads)
    ev = pd.DataFrame({"person_id": range(2 * n), "ecg_id": [f"e{i}" for i in range(2 * n)],
                       "ecg_date": pd.Timestamp("2018-05-01"), "confirmed": 1, "read_text": reads * 2,
                       "mi_dx": [1] * n + [0] * n, "trop_pos": [1] * n + [0] * n, "stemi_dx": [1] * n + [0] * n,
                       "nstemi_dx": 0, "mi_any_near": [1] * n + [0] * n})
    d = make_labels(ev, cfg)
    for i, r in enumerate(reads):
        mi, st = MI_READS[r]
        got = d.iloc[i]
        assert (got.acute_mi == 1) if mi else np.isnan(got.acute_mi), r
        assert (got.stemi == 1) if st else np.isnan(got.stemi), r
    assert (d.iloc[n:][["acute_mi", "stemi"]] == 0).all().all()       # no MI at all: negative whatever the read says
    unconf = make_labels(ev.assign(confirmed=0), cfg)
    assert unconf.iloc[:n].acute_mi.isna().all()                      # no confirmed read: cannot confirm -> masked


def test_relabel_v1_manifest_and_counts(tmp_path):
    from ecg_training import relabel as RL
    reads = [r for r in MI_READS if r]
    m = pd.DataFrame({"ecg_id": range(len(reads) + 2), "person_id": range(len(reads) + 2), "split": "train",
                      "acute_mi": [1.0] * len(reads) + [0.0, np.nan], "stemi": [1.0] * len(reads) + [0.0, np.nan],
                      "af": 0.0, "waveform_uri": "x"})
    rd = pd.DataFrame({"ecg_id": [str(i) for i in range(len(reads))], "diagnosis_statement": reads})
    m.to_parquet(tmp_path / "v1.parquet")
    rd.to_parquet(tmp_path / "reads.parquet")
    RL.main(["--manifest", str(tmp_path / "v1.parquet"), "--reads", str(tmp_path / "reads.parquet"),
             "--text-col", "diagnosis_statement", "--out", str(tmp_path / "v2.parquet")])
    v2 = pd.read_parquet(tmp_path / "v2.parquet")
    assert v2.ecg_id.dtype == m.ecg_id.dtype and v2.read_rule.nunique() == 1
    assert (v2.acute_mi == 1).sum() == 3 and (v2.stemi == 1).sum() == 2
    assert v2.acute_mi.iloc[-2] == 0 and np.isnan(v2.acute_mi.iloc[-1])
    c = pd.read_csv(tmp_path / "v2_relabel_counts.csv").set_index("label")
    assert c.loc["stemi", "positives_before"] == 6 and c.loc["stemi", "kept"] == 2 and c.loc["stemi", "masked_now"] == 4


def test_phase2_reference_uses_the_same_rule():
    from ecg_training.reference import apply_reference, summary
    reads = list(MI_READS)
    a = pd.DataFrame({"person_id": range(len(reads) + 1), "ecg_read": reads + ["Acute anterior STEMI."],
                      "ref_stemi": [1] * len(reads) + [0], "ref_acute_mi": [1] * len(reads) + [0]})
    r = apply_reference(a)
    for i, t in enumerate(reads):
        mi, st = MI_READS[t]
        assert (r.ref_acute_mi[i] == 1) if mi else np.isnan(r.ref_acute_mi[i]), t
        assert (r.ref_stemi[i] == 1) if st else np.isnan(r.ref_stemi[i]), t
    assert r.ref_stemi.iloc[-1] == 0 and r.ref_acute_mi.iloc[-1] == 0   # no code: negative stays negative
    s = summary(a, r).set_index("reference")
    assert s.loc["ref_stemi", "kept"] == 2 and s.loc["ref_stemi", "left_out"] == len(reads) - 2


def test_splits_patient_disjoint_time_ordered_and_exclusions():
    cfg = load_config()
    cfg["splits"]["heldout_site_fraction"] = 0.25
    d = make_labels(evidence(1200, seed=1), cfg)
    excluded = set(d.person_id.unique()[:10])
    m = assign_splits(d, cfg, exclude_persons=excluded)
    assert all(v == 0 for v in check_disjoint(m).values())
    tune_start, test_start = pd.Timestamp(cfg["splits"]["tune_start"]), pd.Timestamp(cfg["splits"]["test_start"])
    assert (m[m.split == "train"].ecg_date < tune_start).all()
    assert m[m.split == "tune"].ecg_date.between(tune_start, test_start, inclusive="left").all()
    assert (m[m.split == "test_time"].ecg_date >= test_start).all()
    assert not set(m[m.split.isin(["train", "tune"])].person_id) & excluded
    assert m[m.split.isin(["train", "tune"])].groupby("person_id").size().max() <= cfg["splits"]["max_ecgs_per_patient"]


def test_min_age_drops_children_from_every_split():
    cfg = load_config()
    assert cfg["splits"]["min_age"] == 18
    cfg["splits"]["heldout_site_fraction"] = 0.0
    d = pd.DataFrame({"person_id": [1, 1, 2, 3, 4], "ecg_id": ["a", "b", "c", "d", "e"], "site": 1,
                      "ecg_date": ["2015-01-01", "2020-06-01", "2022-01-01", "2016-01-01", "2016-01-01"],
                      "age": [17, 18, 12, None, 40]})
    m = assign_splits(d, cfg)
    # patient 1's split is set by the first ADULT ECG (2020 -> tune); the child-only patient 2 and the
    # missing-age ECG are gone from every split, including test
    assert dict(zip(m.ecg_id, m.split)) == {"b": "tune", "e": "train"}
    assert m.attrs["n_under_min_age"] == 3
    del cfg["splits"]["min_age"]
    assert len(assign_splits(d, cfg)) == 4                          # off: only the time windows apply (a, b split apart)
    with pytest.raises(ValueError):
        assign_splits(d.drop(columns="age"), load_config())


def test_label_sql_runs_on_omop():
    from synthetic_omop import build
    from cardioai_mcp.config import load_study
    from cardioai_mcp.engine import DuckDBEngine
    from ecg_training.dataset import build_manifest
    st = load_study()
    st["schemas"].update(cdm="main", vocab="main", modality="main", work="main")
    con = build(2500)
    con.execute("ALTER TABLE measurement ADD COLUMN range_high DOUBLE")
    con.execute("""CREATE TABLE ecg_index AS
        SELECT ROW_NUMBER() OVER () AS ecg_id, po.person_id, CAST(po.person_id AS VARCHAR) AS clinic_number,
               CAST(po.procedure_date AS TIMESTAMP) AS acquisition_datetime,
               'synthetic/' || CAST(po.person_id AS VARCHAR) || '.npz' AS waveform_path, 500 AS sample_rate, 12 AS lead_count,
               (SELECT MAX(n.note_text) FROM note n WHERE n.person_id = po.person_id AND n.note_date = po.procedure_date
                  AND n.note_title ILIKE '%ecg%') AS diagnosis_statement, 1 AS confirmed_flag
        FROM procedure_occurrence po
        WHERE po.procedure_source_concept_id IN (SELECT concept_id FROM concept WHERE concept_code IN ('93000','93005','93010'))
           OR po.procedure_concept_id IN (SELECT concept_id FROM concept WHERE concept_code IN ('93000','93005','93010'))""")
    eng = DuckDBEngine(con, st)
    from cardioai_mcp.concepts import resolve_concept_sets
    resolve_concept_sets(eng, st["concept_sets"], only={"troponin"})
    con.execute("""UPDATE measurement SET range_high = 14 WHERE measurement_concept_id IN (SELECT concept_id FROM cs_members)
                   OR measurement_source_concept_id IN (SELECT concept_id FROM cs_members)""")
    cfg = load_config()
    cfg["splits"]["heldout_site_fraction"] = 0.2
    m = build_manifest(eng, st, cfg, st["modality"])
    assert len(m) > 1000 and set(m.split) >= {"train", "test_site"}
    assert (m.af == 1).sum() > 50 and (m.acute_mi == 1).sum() > 20 and (m.stemi == 1).sum() > 20


# --------------------------------------------------------------------------- export safety
def test_strict_loading_refuses_wrapped_or_mismatched_checkpoints(tmp_path):
    m = MobileNetV3ECG(width=0.25)
    arch = {"width": 0.25}
    torch.save(m.state_dict(), tmp_path / "ok.pt")
    torch.save({"epoch": 3, "model": m.state_dict()}, tmp_path / "wrapped.pt")
    torch.save(MobileNetV3ECG(width=0.5).state_dict(), tmp_path / "other.pt")
    loaded = load_model(str(tmp_path / "ok.pt"), arch)
    x = torch.randn(2, 12, 5000)
    with torch.no_grad():
        assert torch.allclose(loaded(x), m.eval()(x), atol=1e-5)
    with pytest.raises(TypeError):
        load_model(str(tmp_path / "wrapped.pt"), arch)
    with pytest.raises(RuntimeError):
        load_model(str(tmp_path / "other.pt"), arch)
    assert n_params(MobileNetV3ECG()) < 1.2e6                  # small MobileNetV3 (export-approved family)


def test_threshold_rule_meets_target_on_tuning():
    rng = np.random.default_rng(0)
    y = np.r_[np.ones(200), np.zeros(800)]
    p = np.r_[rng.beta(5, 2, 200), rng.beta(2, 5, 800)]
    t, _ = fit_threshold(y, p, 0.96)
    assert (p[y == 1] >= t).mean() >= 0.96
    assert fit_threshold(np.r_[np.ones(3), np.zeros(10)], np.linspace(0, 1, 13), 0.9)[0] == 0.5   # too few positives


# --------------------------------------------------------------------------- training end to end
def test_training_learns_and_writes_a_lockable_bundle(tmp_path):
    cache, rows = {}, []
    for split, n, seed in (("train", 320, 1), ("tune", 120, 2), ("test_time", 120, 3)):
        for i, (sig, fs, lab, kind) in enumerate(S.dataset(n, seed=seed)):
            uri = f"{split}/{i}"
            cache[uri] = sig
            rows.append(dict(ecg_id=uri, person_id=seed * 10000 + i, waveform_uri=uri, split=split, ecg_date="2019-06-01",
                             acute_mi=float(lab[0]), stemi=float(lab[1]), af=float(lab[2])))
    m = pd.DataFrame(rows)
    cfg = load_config()
    cfg["arch"]["width"] = 0.25
    cfg["train"].update(epochs=6, batch_size=32, num_workers=0, patience=6, swa={"epochs": 2, "lr": 2e-4})
    assert cfg["train"]["selection"] == {"metric": "spec_at_sens", "head": "stemi", "sensitivity": 0.94}
    card = train(m, cfg, str(tmp_path), loader=lambda u: (cache[u], 500.0, S.LEADS, "mV"), device="cpu", log=lambda s: None)
    test = pd.DataFrame(card["metrics"]["test_time"]).set_index("head")
    assert test.loc["af", "auroc"] > 0.9 and test.loc["stemi", "auroc"] > 0.9 and test.loc["acute_mi", "auroc"] > 0.85
    for f in ("weights.pt", "thresholds.json", "model_card.json"):
        assert (tmp_path / f).exists()
    assert card["runtime_fingerprint"] == runtime.fingerprint()
    assert json.loads((tmp_path / "thresholds.json").read_text()) == card["thresholds"]
    reloaded = load_model(str(tmp_path / "weights.pt"), {**cfg["arch"], "heads": cfg["heads"]})
    assert n_params(reloaded) == card["parameters"]
    wa = card["weight_averaging"]                                   # averaged or not, still one plain state_dict
    assert wa["epochs"] == 2 and isinstance(wa["used"], bool) and "averaged_stemi_spec_at_0.94" in wa
    assert all("stemi_spec_at_0.94" in h for h in card["history"])


def test_selection_score_modes():
    from ecg_training.train import selection_score, spec_at_sens
    rng = np.random.default_rng(1)
    heads = ["acute_mi", "stemi", "af"]
    y = np.r_[np.ones(50), np.zeros(450)]
    tu = pd.DataFrame({h: y for h in heads})
    p = np.c_[rng.random(500), np.r_[rng.normal(2, 1, 50), rng.normal(0, 1, 450)], rng.random(500)]
    s_auc, _ = selection_score(tu, p, heads, {"metric": "mean_auroc"})
    s_sp, info = selection_score(tu, p, heads, {"metric": "spec_at_sens", "head": "stemi", "sensitivity": 0.94})
    assert 0.4 < s_auc < 0.8 and abs(s_sp - info["stemi_spec_at_0.94"]) < 2e-3
    assert info["stemi_spec_at_0.94"] == spec_at_sens(y, p[:, 1], 0.94)


# --------------------------------------------------------------------------- serving container
def _bundle(tmp_path, cfg):
    """A bundle in the format train() writes (weights.pt, thresholds.json, model_card.json)."""
    m = MobileNetV3ECG(width=0.25).eval()
    torch.save(m.state_dict(), tmp_path / "weights.pt")
    import hashlib
    (tmp_path / "thresholds.json").write_text(json.dumps({"acute_mi": 0.5, "stemi": 0.5, "af": 0.5}))
    (tmp_path / "model_card.json").write_text(json.dumps({
        "model_name": "cardioai-ecg-mobilenetv3", "heads": ["acute_mi", "stemi", "af"], "arch": {"width": 0.25},
        "runtime_fingerprint": runtime.fingerprint(),
        "weights_sha256": hashlib.sha256((tmp_path / "weights.pt").read_bytes()).hexdigest()}))
    return m


def test_serving_container_matches_training_and_refuses_mismatches(tmp_path):
    from ecg_training.serve.predictor import BundleError, ECGPredictor
    cfg = load_config()
    m = _bundle(tmp_path, cfg)
    pred = ECGPredictor(tmp_path, device="cpu")
    sig = S.ecg("af", fs=250, seed=9)
    out = pred.predict([{"signal": sig.tolist(), "fs": 250, "leads": S.LEADS, "units": "mV"},
                        {"signal": (sig * 1000).tolist(), "fs": 250, "leads": S.LEADS},          # uV sent as mV -> refused
                        {"fs": 500}])
    with torch.no_grad():
        expect = torch.sigmoid(m(torch.from_numpy(preprocess(sig, 250, S.LEADS))[None]))[0].numpy()
    assert np.allclose([out[0]["probabilities"][h] for h in ("acute_mi", "stemi", "af")], expect, atol=1e-5)
    assert out[0]["runtime_fingerprint"] == runtime.fingerprint() and len(out[0]["weights_sha256"]) == 64
    assert out[1]["error_type"] == "input" and out[2]["error_type"] == "input"
    # tampered weights or a different runtime -> the container refuses to start
    card = json.loads((tmp_path / "model_card.json").read_text())
    (tmp_path / "model_card.json").write_text(json.dumps({**card, "runtime_fingerprint": "0" * 64}))
    with pytest.raises(BundleError, match="runtime"):
        ECGPredictor(tmp_path, device="cpu")
    (tmp_path / "model_card.json").write_text(json.dumps({**card, "weights_sha256": "0" * 64}))
    with pytest.raises(BundleError, match="weights"):
        ECGPredictor(tmp_path, device="cpu")


def test_serving_http_contract(tmp_path):
    pytest.importorskip("flask")
    from ecg_training.serve.predictor import ECGPredictor, create_app
    _bundle(tmp_path, load_config())
    client = create_app(ECGPredictor(tmp_path, device="cpu")).test_client()
    assert client.get("/health").json["runtime_fingerprint"] == runtime.fingerprint()
    r = client.post("/predict", json={"instances": [{"signal": S.ecg("normal").tolist(), "fs": 500, "leads": S.LEADS}]})
    p = r.json["predictions"][0]
    assert r.status_code == 200 and set(p["probabilities"]) == {"acute_mi", "stemi", "af"} and set(p["flags"]) == set(p["probabilities"])
    assert client.post("/predict", json={}).status_code == 400


if os.environ.get("CARDIOAI_APP_REPO"):  # cross-repo: the app must pin exactly this runtime
    def test_app_lock_pins_this_runtime():
        import yaml
        reg = yaml.safe_load((Path(os.environ["CARDIOAI_APP_REPO"]) / "app" / "validated_agents" / "registry.yaml").read_text())
        assert reg["agents"]["ecg"]["output_adapter"]["runtime_fingerprint"] == runtime.fingerprint()


def test_mcp_per_lead_waveforms_end_to_end(tmp_path):
    """MCP layout (2026-10-21 email, 2026-11-03 ECG deck): FACT_ECG (one row per interpretation snippet) + DIM_PATIENT
    + person map -> ecg_index, one row per ECG; FACT_ECG_WAVEFORM one row per lead with PATIENT_CLINIC_NUMBER,
    URL-encoded Base64 int16 x 4.88 uV, WAVEFORM_TYPE 'rhythm', EKG_TYPE 'resting', ECGSAMPLEBASE; matched on clinic
    number + time."""
    import copy
    import urllib.parse
    import duckdb
    from cardioai_mcp.config import load_study
    from cardioai_mcp.engine import DuckDBEngine
    from ecg_training.extract_waveforms import extract_waveforms
    from ecg_training.io import read_any
    from ecg_training.mcp_waveforms import build_ecg_index, decode_lead
    st = load_study()
    st["schemas"].update(cdm="main", vocab="main", modality="main", work="main")
    mod = copy.deepcopy(st["modality"])
    assert mod["ecg"]["person_map"]["table"] == "{cdm}.person"      # MCP 2026-10-28: person_source_value = clinic number
    con = duckdb.connect()
    con.execute("CREATE TABLE DIM_PATIENT (PATIENT_DK BIGINT, PATIENT_CLINIC_NUMBER VARCHAR, PATIENT_MERGED_FLAG VARCHAR)")
    # clinic number C1 has two record-system keys (10, 11): its ECGs and waveforms may sit under either
    con.execute("INSERT INTO DIM_PATIENT VALUES (10, 'C1', 'N'), (11, 'C1', 'Y'), (20, 'C2', 'N')")
    con.execute("CREATE TABLE person (person_id BIGINT, person_source_value VARCHAR)")
    con.execute("INSERT INTO person VALUES (1, 'C1'), (2, 'C2')")
    con.execute("""CREATE TABLE FACT_ECG (ECG_FPK BIGINT, PATIENT_DK BIGINT, ECG_DTM TIMESTAMP, ECG_INTERPRET_SEQ_NBR INT,
                   ECG_INTERPRET_TEXT VARCHAR, ECG_INTERPRET_FULL_TEXT VARCHAR, ECG_INTERPRET_EXTENSION_TEXT VARCHAR)""")
    # ECG 100 has three snippet rows (one ECG); 101's extension text carries the cardiologist's comment
    full = "Atrial fibrillation with rapid ventricular response. Abnormal ECG."
    con.execute(f"""INSERT INTO FACT_ECG VALUES
                   (100, 10, TIMESTAMP '2019-03-01 08:00:00', 1, 'Atrial fibrillation', '{full}', NULL),
                   (102, 10, TIMESTAMP '2019-03-01 08:00:00', 2, 'with rapid ventricular response', '{full}', NULL),
                   (103, 10, TIMESTAMP '2019-03-01 08:00:00', 3, 'Abnormal ECG', '{full}', NULL),
                   (101, 11, TIMESTAMP '2019-05-01 09:30:00', 1, 'Sinus rhythm', 'Sinus rhythm. Normal ECG.', 'Compared with prior: atrial flutter resolved.'),
                   (200, 20, TIMESTAMP '2020-01-02 10:00:00', 1, 'Sinus rhythm', 'Sinus rhythm.', NULL),
                   (201, 20, TIMESTAMP '2020-02-02 10:00:00', 1, 'Sinus rhythm', 'Sinus rhythm.', NULL),
                   (202, 20, TIMESTAMP '2020-03-03 10:00:00', 1, 'Sinus rhythm', 'Sinus rhythm.', NULL),
                   (203, 20, TIMESTAMP '2020-04-04 10:00:00', 1, 'Sinus rhythm', 'Sinus rhythm.', NULL)""")
    con.execute("ALTER TABLE FACT_ECG ADD COLUMN HEART_RATE INTEGER")
    con.execute("UPDATE FACT_ECG SET HEART_RATE = 72")
    # as in the workspace views (2026-11-11): string ids, PATIENT_CLINIC_NUMBER on both tables, no PATIENT_DK
    con.execute("""CREATE TABLE FACT_ECG_WAVEFORM (ECG_WAVEFORM_FPK VARCHAR, PATIENT_CLINIC_NUMBER VARCHAR,
                   ACQUISITION_TS TIMESTAMP, LEAD_ID VARCHAR, WAVEFORM_TYPE VARCHAR, WAVEFORM VARCHAR, EKG_TYPE VARCHAR)""")
    # two resting-measurement rows for one acquisition must not duplicate the lead rows
    con.execute("CREATE TABLE FACT_ECG_WAVEFORM_RESTING_MEASUREMENT (PATIENT_CLINIC_NUMBER VARCHAR, ACQUISITION_TS TIMESTAMP, ECGSAMPLEBASE INTEGER)")
    leads = ["I", "II", "V1", "V2", "V3", "V4", "V5", "V6"]

    def enc(x):
        return urllib.parse.quote(base64.b64encode(np.round(x / 4.88).astype("<i2").tobytes()).decode())
    rows, k = [], 0
    # extra: 'dup' = V1 twice, both full recordings (complete waveforms: the first is used);
    #        'split' = V1 in two halves (partial rows: skipped by default, joined in ECG_WAVEFORM_FPK order with concat)
    for cn, dk, ts, fs, extra in (("C1", 11, "2019-03-01 08:00:00", 500, None), ("C1", 10, "2019-05-01 09:30:00", 250, None),
                                  ("C2", 20, "2020-01-02 10:00:00", 500, "dup"), ("C2", 20, "2020-04-04 10:00:00", 500, "split")):
        t = np.arange(fs * 10) / fs
        for j, ld in enumerate(leads):
            x = 800 * np.sin(2 * np.pi * 1.1 * t + j)
            pieces = [x, x * 0.5] if (extra == "dup" and ld == "V1") else (
                [x[: fs * 4], x[fs * 4:]] if (extra == "split" and ld == "V1") else [x])
            for piece in (pieces[::-1] if extra == "split" else pieces):    # stored out of order: FPK gives the order
                k += 1
                fpk = k if extra != "split" else (1000 - k if ld == "V1" else k)
                # %0A (an encoded line break) inside the Base64 text, as in MCP's storage
                rows.append((fpk, cn, dk, ts, ld, "rhythm", enc(piece).replace("AA", "A%0AA", 1), "resting"))
            k += 1
            rows.append((k, cn, dk, ts, ld, "median", enc(np.zeros(600)), "resting"))
            k += 1
            rows.append((k, cn, dk, ts, ld, "rhythm", enc(np.zeros(fs * 10)), "exercise"))      # not a resting ECG: ignored
        for _ in range(2):
            con.execute(f"INSERT INTO FACT_ECG_WAVEFORM_RESTING_MEASUREMENT VALUES ('{cn}', TIMESTAMP '{ts}', {fs})")
    rows = [(str(r[0]), r[1]) + r[3:] for r in rows]                 # drop the DK; ids as strings
    con.executemany("INSERT INTO FACT_ECG_WAVEFORM VALUES (?, ?, CAST(? AS TIMESTAMP), ?, ?, ?, ?)", rows)
    eng = DuckDBEngine(con, st)
    idx = build_ecg_index(eng, mod)
    assert sorted(idx.ecg_id) == ["100", "101", "200", "201", "202", "203"] and dict(zip(idx.ecg_id, idx.person_id))["101"] == 1
    assert set(idx[mod["ecg"]["columns"]["vent_rate"]].astype(int)) == {72}   # FACT_ECG.HEART_RATE (Tommy, 2026-11-05)
    reads = dict(zip(idx.ecg_id, idx.diagnosis_statement))
    assert reads["100"].startswith("Atrial fibrillation") and "atrial flutter resolved" in reads["101"]
    assert set(idx.confirmed_flag.astype(int)) == {1}                # only signed reads reach the platform (deck)
    m = idx.rename(columns={"acquisition_datetime": "ecg_dtm"})
    out = extract_waveforms(eng, m, mod, str(tmp_path), batch_size=1)
    got = dict(zip(out.ecg_id, out.waveform_uri))
    err = dict(zip(out.ecg_id, out.waveform_error))
    # ECGs and waveforms are linked through the clinic number (FACT_ECG has PATIENT_DK, the waveforms the clinic number)
    sig, fs, names, units = read_any(got["100"])
    assert fs == 500 and names == leads and sig.shape == (8, 5000) and units == "uV" and abs(sig.max() - 800) < 10
    assert read_any(got["101"])[1] == 250
    notes = dict(zip(out.ecg_id, out.waveform_note))
    assert err["200"] is None and "V1: 2 complete rhythm rows (different), first used" in notes["200"]
    assert abs(read_any(got["200"])[0][2].max() - 800) < 10           # the first V1 row, not the half-amplitude one
    assert "no Rhythm rows" in err["201"] and "2 partial rhythm rows for lead V1" in err["203"]
    mod["ecg"]["partial_rows"] = "concat"
    out2 = extract_waveforms(eng, m[m.ecg_id == "203"], mod, str(tmp_path / "concat"), batch_size=1)
    sig203, fs203, _, _ = read_any(out2.waveform_uri.iloc[0])
    ref = 800 * np.sin(2 * np.pi * 1.1 * np.arange(5000) / 500 + 2)
    assert fs203 == 500 and np.abs(sig203[2] - ref).max() < 10         # V1 rebuilt in FPK order
    assert "joined in ECG_WAVEFORM_FPK order" in out2.waveform_note.iloc[0]
    assert abs(decode_lead("AQA%3D")[0] - 4.88) < 1e-9              # URL-encoded '=' padding


def test_clinic_number_used_directly_when_tables_carry_it():
    """MCP OMOP ETL guide: PATIENT_DK is deprecated in some MCP tables; a configured clinic_number skips DIM_PATIENT."""
    import copy
    from cardioai_mcp.config import load_study
    from ecg_training.mcp_waveforms import ecg_index_sql, waveform_rows_sql
    mod = copy.deepcopy(load_study()["modality"])
    assert "DIM_PATIENT" in ecg_index_sql(mod) and "person_source_value" in ecg_index_sql(mod)
    mod["ecg"]["fact_ecg"]["columns"]["clinic_number"] = "PATIENT_CLINIC_NUMBER"
    mod["ecg"]["waveform_columns"]["clinic_number"] = "PATIENT_CLINIC_NUMBER"
    mod["ecg"]["sample_rate"]["clinic_number"] = "PATIENT_CLINIC_NUMBER"
    for sql in (ecg_index_sql(mod), waveform_rows_sql(mod, ["C1"])):
        assert "DIM_PATIENT" not in sql and "PATIENT_CLINIC_NUMBER" in sql
    assert "r.k = w.PATIENT_CLINIC_NUMBER AND r.ts = w.ACQUISITION_TS" in waveform_rows_sql(mod, ["C1"])
    # with only PATIENT_DK on both sides (Tommy's description) the join uses it
    del mod["ecg"]["sample_rate"]["clinic_number"]
    mod["ecg"]["sample_rate"]["patient_dk"] = mod["ecg"]["waveform_columns"]["patient_dk"] = "PATIENT_DK"
    assert "r.k = w.PATIENT_DK AND r.ts = w.ACQUISITION_TS" in waveform_rows_sql(mod, ["C1"])
    del mod["ecg"]["sample_rate"]["patient_dk"]                       # no shared key: rate inferred from the samples
    assert "LEFT JOIN" not in waveform_rows_sql(mod, ["C1"])


def test_string_row_ids_order_numerically():
    """ECG_WAVEFORM_FPK is a STRING in the workspace views: partial rows '9' and '10' join as 9 then 10, not '10' < '9'."""
    import base64
    from ecg_training.mcp_waveforms import _lead_signal
    enc = lambda x: base64.b64encode(np.asarray(x, dtype="<i2").tobytes()).decode()  # noqa: E731
    rows = pd.DataFrame({"waveform": [enc(np.full(2000, 2)), enc(np.full(500, 1))], "row_id": ["10", "9"]})
    sig, note = _lead_signal("V1", rows, {2500}, {"units_per_bit": 1.0}, "concat")
    assert sig[0] == 1 and sig[-1] == 2 and "joined" in note


def test_signed_label_rules_type2_mi_tni_and_icd9_stemi():
    """Clinical lead sign-off, 2026-11-16 (ECG 1 and 2): a type 2 MI code does not make acute_mi = 1 (masked, not 0);
    the TnT fallback limits never judge a TnI row without its own range_high; an ICD-9-era acute MI is masked for STEMI."""
    import duckdb
    from cardioai_mcp.config import load_study
    from cardioai_mcp.engine import DuckDBEngine
    from ecg_training.dataset import evidence_sql
    st = load_study()
    st["schemas"].update(cdm="main", vocab="main", modality="main", work="main")
    con = duckdb.connect()
    # concept ids: 1 acute MI (ICD-10 I21.0 source / SNOMED), 2 type 2 MI source (I21.A1), 10 TnT, 20 TnI
    con.execute("""CREATE TABLE cs_members AS SELECT * FROM (VALUES
        ('mi_acute', 1), ('mi_acute', 2), ('mi_any', 1), ('mi_any', 2), ('mi_type2', 2), ('stemi', 1),
        ('troponin', 10), ('troponin', 20), ('troponin_t', 10)) v(set_name, concept_id)""")
    con.execute("CREATE TABLE person AS SELECT * FROM (VALUES (1, 8507, 1960, 5), (2, 8507, 1960, 5), (3, 8507, 1960, 5), "
                "(4, 8507, 1960, 5)) v(person_id, gender_concept_id, year_of_birth, care_site_id)")
    # person 1: type 2 MI + high TnT; 2: STEMI code + TnI 30 ng/L without range_high; 3: STEMI + TnT 80 in 2014;
    # 4: STEMI + TnT 80 in 2022 (control)
    con.execute("""CREATE TABLE condition_occurrence AS SELECT * FROM (VALUES
        (1, 1, 2, DATE '2022-01-01'), (2, 1, 1, DATE '2022-01-01'), (3, 1, 1, DATE '2014-01-01'), (4, 1, 1, DATE '2022-01-01'))
        v(person_id, condition_concept_id, condition_source_concept_id, condition_start_date)""")
    con.execute("""CREATE TABLE measurement AS SELECT * FROM (VALUES
        (1, 10, 10, DATE '2022-01-01', 80.0, 'ng/L', CAST(NULL AS DOUBLE)), (2, 20, 20, DATE '2022-01-01', 30.0, 'ng/L', NULL),
        (3, 10, 10, DATE '2014-01-01', 80.0, 'ng/L', NULL), (4, 10, 10, DATE '2022-01-01', 80.0, 'ng/L', NULL))
        v(person_id, measurement_concept_id, measurement_source_concept_id, measurement_date, value_as_number,
          unit_source_value, range_high)""")
    con.execute("""CREATE TABLE ecg_index AS SELECT * FROM (VALUES
        (1, 1, TIMESTAMP '2022-01-01 10:00'), (2, 2, TIMESTAMP '2022-01-01 10:00'), (3, 3, TIMESTAMP '2014-01-01 10:00'),
        (4, 4, TIMESTAMP '2022-01-01 10:00')) v(ecg_id, person_id, acquisition_datetime)""")
    con.execute("ALTER TABLE ecg_index ADD COLUMN clinic_number VARCHAR")
    con.execute("ALTER TABLE ecg_index ADD COLUMN diagnosis_statement VARCHAR")
    con.execute("ALTER TABLE ecg_index ADD COLUMN confirmed_flag INTEGER")
    # every read confirms acute ST elevation, so the ECG 5 read rule (2026-12-04) keeps the code + troponin result
    con.execute("UPDATE ecg_index SET diagnosis_statement = 'Acute anterior STEMI.', confirmed_flag = 1")
    st["index_start"] = "2010-01-01"
    eng = DuckDBEngine(con, st)
    cfg = load_config()
    ev = eng.query(evidence_sql(eng, st, cfg, st["modality"])).sort_values("person_id").reset_index(drop=True)
    assert ev.mi_dx.tolist() == [0, 1, 1, 1]                      # type 2 MI code does not count
    assert ev.trop_pos.tolist() == [1, 0, 1, 1]                   # TnI with no range_high is not judged by the TnT limit
    d = make_labels(ev, cfg)
    assert np.isnan(d.acute_mi[0])                                # type 2 MI: masked, never a negative (mi_any)
    assert np.isnan(d.acute_mi[1])                                # STEMI code, TnI not judged -> masked
    assert d.acute_mi[2] == 1 and np.isnan(d.stemi[2])            # 2014 (ICD-9 era): acute MI kept, STEMI masked
    assert d.acute_mi[3] == 1 and d.stemi[3] == 1


def test_label_audit_recompute_follows_the_signed_troponin_rules():
    from annotation.label_audit import recompute_troponin
    cfg = load_config()
    e = pd.DataFrame({"ecg_id": ["1", "2"], "ecg_date": ["2014-01-01", "2022-01-01"], "mi_dx": [1, 1], "stemi_dx": [1, 1],
                      "nstemi_dx": [0, 0], "mi_any_near": [1, 1], "trop_pos": [1, 0], "acute_mi": [1.0, np.nan],
                      "stemi": [np.nan, np.nan]})
    rows = pd.DataFrame({"ecg_id": ["1", "2"], "ecg_date": ["2014-01-01", "2022-01-01"], "gender_concept_id": [8507, 8507],
                         "measurement_date": ["2014-01-01", "2022-01-01"], "value_as_number": [80.0, 30.0],
                         "unit_source_value": ["ng/L", "ng/L"], "range_high": [np.nan, np.nan], "is_tnt": [1, 0]})
    r = recompute_troponin(e, rows, cfg).set_index("ecg_id")
    assert r.trop_pos_recomputed.tolist() == [1, 0]
    assert r[["trop_pos_match", "acute_mi_match", "stemi_match"]].all().all()


def test_label_audit_recompute_applies_the_ecg5_read_rule():
    """A v2 manifest (read rule applied) must still match the audit's recompute: the audit applies the same rule."""
    from annotation.label_audit import recompute_troponin
    cfg = load_config()
    e = pd.DataFrame({"ecg_id": ["1", "2"], "ecg_date": ["2022-01-01", "2022-01-01"], "mi_dx": [1, 1], "stemi_dx": [1, 1],
                      "nstemi_dx": [0, 0], "mi_any_near": [1, 1], "trop_pos": [1, 1], "confirmed": [1, 1],
                      "read_text": ["Acute anterior STEMI.", "Sinus rhythm. Normal ECG."],
                      "acute_mi": [1.0, np.nan], "stemi": [1.0, np.nan]})
    rows = pd.DataFrame({"ecg_id": ["1", "2"], "ecg_date": ["2022-01-01"] * 2, "gender_concept_id": [8507, 8507],
                         "measurement_date": ["2022-01-01"] * 2, "value_as_number": [80.0, 80.0],
                         "unit_source_value": ["ng/L", "ng/L"], "range_high": [np.nan, np.nan], "is_tnt": [1, 1]})
    r = recompute_troponin(e, rows, cfg).set_index("ecg_id")
    assert r[["trop_pos_match", "acute_mi_match", "stemi_match"]].all().all()
    assert np.isnan(r.stemi_recomputed["2"]) and r.stemi_recomputed["1"] == 1
