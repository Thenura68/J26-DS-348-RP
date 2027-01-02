"""C1 → C3 integration: real_data.py, stdp_fit_store, extract_features and the real smoke pipeline.

All tests except the last run on small FAKE exports written to ``tmp_path`` with C1's own
``save_recording_spikes`` (exactly C1's .npz format), plus fake manifest.json, folds.json and
spikes_manifest.json. No real data and no network. The last test reads the real exports and is
skipped when they are not on this machine.
"""

import copy
import inspect
import json
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from snn_depression.c1_encoding.handover import (
    PREPROCESSED_DIR,
    SPIKE_DIR,
    RecordingSpikes,
    save_recording_spikes,
)
from snn_depression.c3_adapter import (
    HeldOutSubject,
    RealSpikeData,
    SpikeWindowStore,
    STDPFallbackBackbone,
    extract_features,
    run_real_smoke,
    select_smoke_subjects,
)
from snn_depression.c3_adapter.training import compute_features
from snn_depression.common.contracts import FEATURE_DIM, ContractError

T, C = 20, 8
# id: (severity_target, group, n_windows, n_calibration_windows)
SUBJECTS = {
    "s0": (0, "HC", 6, 2),
    "s1": (0, "HC", 7, 2),
    "s2": (1, "MDD", 6, 2),
    "s3": (1, "MDD", 5, 2),
    "s4": (2, "MDD", 6, 2),
    "s5": (2, "MDD", 7, 3),
}
FOLDS = [
    (1, 1, ["s0", "s2", "s4"], ["s1", "s3", "s5"]),
    (1, 2, ["s1", "s3", "s5"], ["s0", "s2", "s4"]),
]


def _write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj), encoding="utf-8")


def _edit_json(path: Path, edit) -> None:
    obj = json.loads(path.read_text(encoding="utf-8"))
    edit(obj)
    _write_json(path, obj)


def _save(spike_dir: Path, subject_id: str, spikes: torch.Tensor, n_cal: int) -> None:
    recording = RecordingSpikes(subject_id, spikes, n_cal, 2.0, "step_forward")
    save_recording_spikes(recording, spike_dir)


def write_fake_exports(root: Path) -> SimpleNamespace:
    """Fake C1 exports + manifests in C1's layout under ``root``; returns dirs and the spikes."""
    spike_dir = root / "outputs" / "c1" / "spikes"
    pre_dir = root / "data" / "interim" / "modma_preprocessed"
    spike_dir.mkdir(parents=True)
    pre_dir.mkdir(parents=True)
    g = torch.Generator().manual_seed(0)
    spikes = {}
    for sid, (_, _, n, n_cal) in SUBJECTS.items():
        x = (torch.rand(n, T, C, generator=g) < 0.15).float()
        x[:, 0] = 0  # step 0 is always silent in C1's encoder
        _save(spike_dir, sid, x, n_cal)
        spikes[sid] = x
    _write_json(pre_dir / "manifest.json", {"subjects": [
        {"subject_id": sid, "group": grp, "severity_target": lab, "n_windows": n,
         "n_calibration_windows": n_cal, "n_evaluation_windows": n - n_cal}
        for sid, (lab, grp, n, n_cal) in SUBJECTS.items()
    ]})
    _write_json(spike_dir / "spikes_manifest.json", {"encoder": "step_forward", "subjects": [
        {"subject_id": sid, "group": grp, "severity_target": lab, "file": f"{sid}.npz",
         "shape": [n, T, C], "n_calibration_windows": n_cal, "n_evaluation_windows": n - n_cal,
         "k": 2.0, "encoder": "step_forward"}
        for sid, (lab, grp, n, n_cal) in SUBJECTS.items()
    ]})
    _write_json(pre_dir / "folds.json", {"strategy": "stratified_subject_kfold", "folds": [
        {"repeat": r, "fold": f, "train_subject_ids": tr, "test_subject_ids": te}
        for r, f, tr, te in FOLDS
    ]})
    return SimpleNamespace(spike_dir=spike_dir, pre_dir=pre_dir, spikes=spikes)


@pytest.fixture
def fake(tmp_path):
    return write_fake_exports(tmp_path)


def open_data(fake) -> RealSpikeData:
    return RealSpikeData(fake.spike_dir, fake.pre_dir)


@pytest.fixture
def smoke_cfg(toy_config):
    cfg = copy.deepcopy(toy_config)
    cfg["real_data"]["feature_batch_size"] = 4
    cfg["real_data"]["smoke_test"].update(batch_size=4)
    return cfg


# --- metadata, labels, folds ----------------------------------------------------------------------
def test_labels_and_metadata_come_from_the_manifest(fake):
    data = open_data(fake)
    assert data.subject_ids == tuple(sorted(SUBJECTS))
    assert data.class_counts == {0: 2, 1: 2, 2: 2}
    assert (data.n_steps, data.n_channels, data.encoder) == (T, C, "step_forward")
    assert data.n_windows("s5") == 7 and data.n_calibration_windows("s5") == 3
    # Training labels of fold 1 = manifest severity_target of its training subjects only.
    assert data.fold(1, 1).training_labels() == {"s0": 0, "s2": 1, "s4": 2}


def test_label_or_boundary_mismatch_between_manifests_raises(fake):
    _edit_json(fake.spike_dir / "spikes_manifest.json",
               lambda m: m["subjects"][1].update(severity_target=2))
    with pytest.raises(ValueError, match="severity_target"):
        open_data(fake)


def test_folds_are_read_from_file_and_train_test_are_disjoint(fake):
    data = open_data(fake)
    assert [(f.repeat, f.fold) for f in data.folds()] == [(1, 1), (1, 2)]
    fold = data.fold(1, 1)
    assert fold.train_subject_ids == ("s0", "s2", "s4")
    assert fold.test_subject_ids == ("s1", "s3", "s5")
    assert not set(fold.train_subject_ids) & set(fold.test_subject_ids)
    with pytest.raises(KeyError):
        data.fold(2, 1)


def test_a_fold_with_a_subject_in_train_and_test_raises(fake):
    _edit_json(fake.pre_dir / "folds.json",
               lambda m: m["folds"][0]["test_subject_ids"].append("s0"))
    with pytest.raises(ValueError, match="both train and test"):
        open_data(fake)


# --- loading and the calibration / evaluation boundary --------------------------------------------
def test_load_gives_contract_spikes_and_the_exact_calibration_boundary(fake):
    data = open_data(fake)
    rec = data.load("s5")
    original = fake.spikes["s5"]
    assert rec.spikes.shape == (7, T, C) and rec.spikes.dtype == torch.float32
    assert bool(((rec.spikes == 0) | (rec.spikes == 1)).all())
    assert rec.n_calibration_windows == 3
    assert torch.equal(rec.calibration, original[:3])  # first 20%: windows [:n]
    assert torch.equal(rec.evaluation, original[3:])  # last 80%: windows [n:]

    held = data.fold(1, 1).held_out("s5")
    assert torch.equal(held.calibration, original[:3])
    assert torch.equal(held.evaluation, original[3:])


# --- leakage impossible by construction -----------------------------------------------------------
def test_nothing_used_for_training_can_return_a_test_subject_or_its_label(fake):
    fold = open_data(fake).fold(1, 1)
    with pytest.raises(ValueError, match="not training subjects"):
        fold.training_labels(["s1"])
    with pytest.raises(ValueError, match="not training subjects"):
        fold.training_spikes(["s0", "s1"])
    with pytest.raises(ValueError, match="not a test subject"):
        fold.held_out("s0")
    # A held-out subject and a store carry spikes only, never a label.
    assert {f.name for f in fields(HeldOutSubject)} == {"subject_id", "calibration", "evaluation"}
    held = fold.held_out("s5")
    store = fold.training_spikes(["s0", "s2"])
    for obj in (held, store):
        assert not [a for a in dir(obj) if "label" in a.lower() or "target" in a.lower()]


# --- the uint8 store (decision a) -----------------------------------------------------------------
def test_store_is_uint8_and_returns_the_original_float32_windows(fake):
    store = open_data(fake).fold(1, 1).training_spikes(["s0", "s2"])
    expected = torch.cat([fake.spikes["s0"], fake.spikes["s2"]])
    assert (store.n_windows, store.n_steps, store.n_channels) == (12, T, C)
    assert store.nbytes == 12 * T * C  # one byte per value: 4× smaller than float32
    batch = store.batch(slice(None))
    assert batch.dtype == torch.float32 and torch.equal(batch, expected)
    assert torch.equal(store.batch(torch.tensor([7, 0])), expected[[7, 0]])
    assert store.window_subject_ids == ("s0",) * 6 + ("s2",) * 6
    assert store.subjects == ("s0", "s2")


def test_store_rejects_bad_input():
    with pytest.raises(ValueError, match="uint8"):
        SpikeWindowStore(torch.zeros(2, 3, 4), ["a", "a"])
    with pytest.raises(ValueError, match="0 or 1"):
        SpikeWindowStore(torch.full((2, 3, 4), 2, dtype=torch.uint8), ["a", "a"])
    with pytest.raises(ValueError, match="subject ids"):
        SpikeWindowStore(torch.zeros(2, 3, 4, dtype=torch.uint8), ["a"])


def test_stdp_fit_store_gives_bit_identical_weights_thresholds_and_history_to_stdp_fit():
    g = torch.Generator().manual_seed(1)
    x = (torch.rand(11, 15, C, generator=g) < 0.2).float()
    store = SpikeWindowStore.from_tensors([("a", x[:5]), ("b", x[5:])])
    by_tensor = STDPFallbackBackbone(C, seed=3).stdp_fit(x, epochs=2, batch_size=4)
    by_store = STDPFallbackBackbone(C, seed=3).stdp_fit_store(store, epochs=2, batch_size=4)
    # 11 windows with batch 4: the last batch is smaller, as in a real fold.
    assert torch.equal(by_store.weight, by_tensor.weight)
    assert torch.equal(by_store.threshold, by_tensor.threshold)
    assert by_store.fit_history == by_tensor.fit_history
    assert not torch.equal(by_store.weight, STDPFallbackBackbone(C, seed=3).weight)  # it learned


def test_stdp_fit_store_has_no_labels_argument_and_follows_the_fit_rules():
    assert list(inspect.signature(STDPFallbackBackbone.stdp_fit_store).parameters) == [
        "self", "store", "epochs", "batch_size"
    ]
    store = SpikeWindowStore.from_tensors([("a", torch.zeros(3, 5, C))])
    with pytest.raises(RuntimeError, match="frozen"):
        STDPFallbackBackbone(C).freeze().stdp_fit_store(store)
    with pytest.raises(ContractError, match="channels"):
        STDPFallbackBackbone(C + 1).stdp_fit_store(store)


# --- feature extraction (decision b) --------------------------------------------------------------
def test_extract_features_is_uint8_for_spikes_and_float32_otherwise(make_backbone):
    g = torch.Generator().manual_seed(2)
    x = (torch.rand(9, 12, C, generator=g) < 0.2).float()
    fallback = STDPFallbackBackbone(C, seed=0).stdp_fit(x, epochs=1, batch_size=4).freeze()
    reference = compute_features(fallback, x, 4)
    compact = extract_features(fallback, x, 4)
    assert compact.dtype == torch.uint8 and compact.shape == (9, 12, FEATURE_DIM)
    assert torch.equal(compact.float(), reference)  # lossless
    from_store = extract_features(fallback, SpikeWindowStore.from_tensors([("a", x)]), 4)
    assert torch.equal(from_store, compact)

    dummy = make_backbone(C).freeze()  # sigmoid features in (0, 1): not binary
    dense = extract_features(dummy, x, 4)
    assert dense.dtype == torch.float32 and torch.equal(dense, compute_features(dummy, x, 4))


# --- the smoke pipeline ---------------------------------------------------------------------------
def test_smoke_rule_picks_by_fold_membership_and_class_only(fake, smoke_cfg):
    data = open_data(fake)
    smoke = smoke_cfg["real_data"]["smoke_test"]
    fold, fit_ids, held = select_smoke_subjects(data, smoke)
    assert (fold.repeat, fold.fold) == (1, 1)
    assert fit_ids == ["s0", "s2"] and held == "s5"
    _, _, held_hc = select_smoke_subjects(data, {**smoke, "held_out_class": 0})
    assert held_hc == "s1"


def test_smoke_pipeline_fits_the_backbone_only_on_the_training_subjects(
    fake, smoke_cfg, monkeypatch
):
    seen = []
    original = STDPFallbackBackbone.stdp_fit_store

    def spy(self, store, epochs=1, batch_size=32):
        seen.append(store.window_subject_ids)
        return original(self, store, epochs=epochs, batch_size=batch_size)

    monkeypatch.setattr(STDPFallbackBackbone, "stdp_fit_store", spy)
    run_real_smoke(smoke_cfg, open_data(fake), diagnostic=True)
    assert len(seen) == 2  # default fit + the pre-set diagnostic fit
    for window_ids in seen:
        assert set(window_ids) == {"s0", "s2"} and len(window_ids) == 12
        assert "s5" not in window_ids  # the held-out test subject never reaches the fit


def test_smoke_pipeline_on_fake_exports_returns_every_part(fake, smoke_cfg):
    before = copy.deepcopy(smoke_cfg)
    s = run_real_smoke(smoke_cfg, open_data(fake), diagnostic=True)
    assert smoke_cfg == before  # the diagnostic never changes the config
    assert s["rule"]["fit_subjects"] == ["s0", "s2"] and s["rule"]["held_out_subject"] == "s5"
    assert [x["subject_id"] for x in s["subjects"]] == ["s0", "s2", "s5"]
    assert all(x["binary"] and x["dtype"] == "float32" for x in s["subjects"])
    shapes = {name: part["shape"] for name, part in s["features"].items()}
    assert shapes == {
        "seen": [12, T, FEATURE_DIM],
        "held_out_calibration": [3, T, FEATURE_DIM],
        "held_out_evaluation": [4, T, FEATURE_DIM],
    }
    for part in s["features"].values():
        assert part["dtype"] == "uint8"
        assert set(part["checks"]) == {"silent_fraction", "duplicate_fraction", "rate_max"}
        assert isinstance(part["pass"], bool)
    assert s["adapter"]["calibration"]["spike_counts_shape"] == [3, 3]
    assert s["adapter"]["evaluation"]["spike_counts_shape"] == [4, 3]
    # Default fit uses the config's weight_mean; only the diagnostic uses the fixed weight sum.
    weight_mean = smoke_cfg["fallback_backbone"]["stdp"]["weight_mean"]
    assert s["fit"]["weight_mean"] == weight_mean
    assert s["fit"]["weight_sum"] == pytest.approx(weight_mean * C)
    assert s["diagnostic"]["fit"]["weight_sum"] == pytest.approx(4.8)
    assert len(s["fit"]["fit_history"]) == smoke_cfg["real_data"]["smoke_test"]["stdp_epochs"]
    assert [step["step"][0] for step in s["steps"]] == ["1", "2", "3", "5", "d"]
    json.dumps(s, allow_nan=True)  # the script saves it as JSON

    no_diag = run_real_smoke(smoke_cfg, open_data(fake), diagnostic=False)
    assert no_diag["diagnostic"] is None


# --- clear errors ---------------------------------------------------------------------------------
@pytest.mark.parametrize("missing", ["manifest.json", "folds.json", "spikes_manifest.json"])
def test_missing_manifest_files_say_which_file_to_get_from_c1(fake, missing):
    folder = fake.spike_dir if missing == "spikes_manifest.json" else fake.pre_dir
    (folder / missing).unlink()
    with pytest.raises(FileNotFoundError, match=rf"{missing}.*C1"):
        open_data(fake)


def test_missing_export_and_unknown_subject_raise(fake):
    (fake.spike_dir / "s3.npz").unlink()
    data = open_data(fake)
    with pytest.raises(FileNotFoundError, match="s3"):
        data.load("s3")
    with pytest.raises(KeyError, match="nope"):
        data.load("nope")


@pytest.mark.parametrize("shape", [(5, T, C - 2), (5, T - 2, C)], ids=["channels", "steps"])
def test_a_subject_with_different_channels_or_steps_raises(fake, shape):
    _save(fake.spike_dir, "s3", torch.zeros(shape), 2)  # manifest still declares [5, T, C]
    with pytest.raises(ValueError, match="s3"):
        open_data(fake).load("s3")


def test_subjects_declared_with_different_shapes_raise(fake):
    _edit_json(fake.spike_dir / "spikes_manifest.json",
               lambda m: m["subjects"][3].update(shape=[5, T, C - 2]))
    with pytest.raises(ValueError, match="different"):
        open_data(fake)


def test_a_calibration_boundary_that_differs_from_the_manifest_raises(fake):
    _save(fake.spike_dir, "s3", fake.spikes["s3"], 3)  # manifest says 2
    with pytest.raises(ValueError, match="boundary"):
        open_data(fake).load("s3")


# --- the real exports (skipped when absent) -------------------------------------------------------
REAL_FILES = (
    SPIKE_DIR / "spikes_manifest.json",
    PREPROCESSED_DIR / "manifest.json",
    PREPROCESSED_DIR / "folds.json",
)


@pytest.mark.skipif(not all(p.is_file() for p in REAL_FILES), reason="C1's real exports not here")
def test_real_exports_load_and_the_smoke_rule_picks_the_agreed_subjects(toy_config):
    data = RealSpikeData()
    assert len(data.subject_ids) == 53
    assert data.class_counts == {0: 29, 1: 16, 2: 8}
    assert (data.n_steps, data.n_channels) == (500, 256)
    assert len(data.folds()) == 25
    rec = data.load(data.subject_ids[0])
    assert rec.spikes.shape[1:] == (500, 256) and rec.n_calibration_windows > 0
    _, fit_ids, held = select_smoke_subjects(data, toy_config["real_data"]["smoke_test"])
    assert fit_ids == ["02020008", "02010005"] and held == "02010002"  # decision (c)
