"""Milestone 3 — STDPFallbackBackbone: contract, unsupervised fit, determinism, freezing, feature
health, fit-on-training-subjects-only pipeline, and the adapter on top of it.

Health limits agreed for Milestone 3: silent neurons ≤ 5%, no neuron firing on more than 50% of
steps, near-duplicate neurons ≤ 10%, at least 90% of neurons varying between windows, and an
adapter trained on the fallback's features reaching test accuracy ≥ 0.40 (chance 0.333).
"""

import copy
import inspect
from types import SimpleNamespace

import pytest
import torch

from snn_depression.c3_adapter import (
    PersonalSNNAdapter,
    STDPFallbackBackbone,
    ToyBackbone,
    build_backbone,
    feature_health,
    linear_probe,
    make_toy_split,
    run_toy_experiment,
    subject_probe,
    train_adapter,
)
from snn_depression.c3_adapter.experiment import BACKBONES
from snn_depression.common.contracts import (
    FEATURE_DIM,
    ContractError,
    check_adapter_output,
    check_features,
)
from snn_depression.common.seed import set_seed
from snn_depression.evaluation.profiling import count_parameters

N_CH = 24  # synthetic spike channels in toy_config

SILENT_MAX = 0.05
RATE_MAX = 0.5
DUPLICATE_MAX = 0.10
VARYING_MIN = 0.90
ACCURACY_MIN = 0.40


@pytest.fixture(scope="module")
def split(toy_config):
    """(train, test) synthetic datasets, split by subject, data seed from the config."""
    return make_toy_split(toy_config, toy_config["synthetic"]["seed"])


@pytest.fixture(scope="module")
def fitted(toy_config, split):
    """A fallback backbone fitted (1 epoch) on the TRAINING windows; not frozen. Do not mutate:
    tests that freeze it work on a deep copy."""
    train, _ = split
    fit = toy_config["fallback_backbone"]["fit"]
    backbone = STDPFallbackBackbone.from_config(toy_config, N_CH, seed=0)
    initial = {k: v.clone() for k, v in backbone.state_dict().items()}
    backbone.stdp_fit(train.spikes, epochs=fit["epochs"], batch_size=fit["batch_size"])
    return SimpleNamespace(
        backbone=backbone, initial=initial, train_features=backbone(train.spikes)
    )


# --- contract: shapes, dtype, binary, bad inputs ---------------------------------------------


@pytest.mark.parametrize("batch, n_steps", [(1, 1), (3, 17), (4, 60)])
def test_output_shape_dtype_and_binary_for_any_batch_and_length(batch, n_steps):
    backbone = STDPFallbackBackbone(N_CH)
    features = backbone((torch.rand(batch, n_steps, N_CH) < 0.2).float())  # forward checks contract
    assert features.shape == (batch, n_steps, FEATURE_DIM)
    assert features.dtype == torch.float32
    assert ((features == 0) | (features == 1)).all()
    check_features(features)


def test_at_most_k_neurons_spike_per_step(fitted, toy_config):
    k = toy_config["fallback_backbone"]["inhibition"]["k_winners"]
    per_step = fitted.train_features.sum(dim=2)
    assert per_step.max() <= k
    assert per_step.mean() > 0.5 * k  # the k-WTA is the binding limit, not an empty layer


@pytest.mark.parametrize(
    "bad",
    [
        torch.zeros(2, 10, N_CH + 1),  # wrong channel count
        torch.full((2, 10, N_CH), 0.5),  # not binary
        torch.zeros(2, 0, N_CH),  # T = 0
    ],
    ids=["channels", "non_binary", "empty_time"],
)
def test_bad_input_raises_contract_error(bad):
    with pytest.raises(ContractError):
        STDPFallbackBackbone(N_CH)(bad)


@pytest.mark.parametrize(
    "kwargs",
    [{"out_features": 128}, {"k_winners": 0}, {"threshold_min": 0.0}, {"weight_mean": 2.0}],
)
def test_constructor_rejects_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        STDPFallbackBackbone(N_CH, **kwargs)


# --- unsupervised fit ------------------------------------------------------------------------


def test_stdp_fit_has_no_labels_argument():
    # The signature itself guarantees that no label can ever reach the STDP rule.
    assert list(inspect.signature(STDPFallbackBackbone.stdp_fit).parameters) == [
        "self", "spikes", "epochs", "batch_size"
    ]


def test_stdp_fit_changes_weights_and_keeps_them_bounded_and_normalised(fitted, toy_config):
    stdp = toy_config["fallback_backbone"]["stdp"]
    w = fitted.backbone.weight
    assert not torch.equal(w, fitted.initial["weight"]), "STDP did not change the weights"
    assert (w >= 0).all() and (w <= stdp["w_max"]).all()
    target = stdp["weight_mean"] * N_CH
    sums = w.sum(dim=1)
    assert (sums <= target * (1 + 1e-5)).all()
    # Rows without a weight at the upper bound are exactly normalised (see _normalise_weights).
    free = (w < stdp["w_max"]).all(dim=1)
    assert free.float().mean() > 0.5
    assert torch.allclose(sums[free], torch.full_like(sums[free], target), rtol=1e-5)


def test_thresholds_adapt_and_stay_above_the_floor(fitted):
    v_th = fitted.backbone.threshold
    assert not torch.equal(v_th, fitted.initial["threshold"]), "intrinsic plasticity did nothing"
    assert (v_th >= fitted.backbone.threshold_min).all()


def test_fit_history_has_one_entry_per_epoch(fitted, toy_config):
    history = fitted.backbone.fit_history
    assert [h["epoch"] for h in history] == list(
        range(1, toy_config["fallback_backbone"]["fit"]["epochs"] + 1)
    )
    assert all(h["weight_change"] > 0 for h in history)


def test_same_seed_gives_identical_weights_and_features_different_seed_does_not(split):
    spikes = split[0].spikes[:64]

    def fit(seed: int) -> STDPFallbackBackbone:
        return STDPFallbackBackbone(N_CH, seed=seed).stdp_fit(spikes, epochs=1)

    a, b, c = fit(3), fit(3), fit(4)
    assert torch.equal(a.weight, b.weight) and torch.equal(a.threshold, b.threshold)
    assert torch.equal(a(spikes), b(spikes))
    assert not torch.equal(a.weight, c.weight)
    assert not torch.equal(a(spikes), c(spikes))


# --- frozen after fitting --------------------------------------------------------------------


def test_after_fit_and_freeze_nothing_trains_and_extract_changes_nothing(fitted, split):
    backbone = copy.deepcopy(fitted.backbone).freeze()
    assert count_parameters(backbone, trainable_only=True) == 0
    before = {k: v.clone() for k, v in backbone.state_dict().items()}
    test_spikes = split[1].spikes
    first, second = backbone(test_spikes), backbone(test_spikes)
    assert torch.equal(first, second), "extract() is not deterministic"
    for k, v in backbone.state_dict().items():
        assert torch.equal(v, before[k]), f"extract() changed {k}"


def test_stdp_fit_refuses_to_run_after_freeze(fitted, split):
    backbone = copy.deepcopy(fitted.backbone).freeze()
    with pytest.raises(RuntimeError):
        backbone.stdp_fit(split[0].spikes[:8])


def test_learned_values_count_as_backbone_parameters():
    # 24 × 256 weights + 256 thresholds: counted honestly in the trainable ratio.
    assert count_parameters(STDPFallbackBackbone(N_CH)) == N_CH * FEATURE_DIM + FEATURE_DIM


# --- feature health (agreed limits) ----------------------------------------------------------


def test_firing_is_healthy_on_the_fit_data(fitted):
    health = feature_health(fitted.train_features)
    assert health["silent_fraction"] <= SILENT_MAX
    assert health["rate_max"] <= RATE_MAX


def test_features_differ_between_windows_and_between_neurons(fitted):
    health = feature_health(fitted.train_features)
    assert health["varying_fraction"] >= VARYING_MIN
    assert health["duplicate_fraction"] <= DUPLICATE_MAX


def test_feature_health_detects_silent_saturated_constant_and_duplicate_neurons():
    torch.manual_seed(0)
    varying = (torch.rand(20, 10) < 0.3).float()
    features = torch.stack(
        [torch.zeros(20, 10), torch.ones(20, 10), varying, varying.clone()], dim=2
    )  # [N=20, T=10, D=4]: silent, always on, varying, exact copy of the varying one
    health = feature_health(features)
    assert health["silent_fraction"] == pytest.approx(0.25)
    assert health["rate_max"] == pytest.approx(1.0)
    assert health["varying_fraction"] == pytest.approx(0.5)
    assert health["duplicate_fraction"] == pytest.approx(0.5)


def _planted(signal: torch.Tensor, n_features: int) -> torch.Tensor:
    """Noise spikes [N, 20, n_features]; feature signal[i] fires on every step of window i."""
    features = (torch.rand(len(signal), 20, n_features) < 0.1).float()
    features[torch.arange(len(signal)), :, signal] = 1.0
    return features


def test_linear_probe_reads_a_planted_class_signal_across_subjects():
    torch.manual_seed(0)
    subject_ids = torch.arange(6).repeat_interleave(6)
    labels = subject_ids % 3  # subjects 0–2 train, 3–5 test, one subject per class in each
    features = _planted(labels, n_features=8)
    train, test = subject_ids < 3, subject_ids >= 3
    probe = linear_probe(features[train], labels[train], features[test], labels[test])
    assert probe["accuracy"] == 1.0 and probe["train_accuracy"] == 1.0


def test_subject_probe_reads_a_planted_subject_signal_and_reports_chance():
    torch.manual_seed(0)
    subject_ids = torch.arange(6).repeat_interleave(6)
    probe = subject_probe(_planted(subject_ids, n_features=8), subject_ids)
    assert probe["accuracy"] == 1.0
    assert probe["chance"] == pytest.approx(1 / 6) and probe["n_subjects"] == 6


# --- pipeline: fitted on training subjects only, then frozen ---------------------------------


def test_pipeline_fits_the_backbone_only_on_training_subjects(toy_config, split, monkeypatch):
    seen = []
    original = STDPFallbackBackbone.stdp_fit

    def spy(self, spikes, *args, **kwargs):
        seen.append(spikes.clone())
        return original(self, spikes, *args, **kwargs)

    monkeypatch.setattr(STDPFallbackBackbone, "stdp_fit", spy)
    cfg = copy.deepcopy(toy_config)
    cfg["training"]["epochs"] = 1
    result = run_toy_experiment(cfg, "fallback", health=False)

    train, test = split
    assert len(seen) == 1
    assert torch.equal(seen[0], train.spikes)  # exactly the training windows, nothing else
    assert torch.equal(result["train"].subject_ids, train.subject_ids)
    assert not set(train.subject_ids.tolist()) & set(test.subject_ids.tolist())


@pytest.mark.parametrize("kind", BACKBONES)
def test_build_backbone_returns_a_frozen_backbone(toy_config, split, kind):
    backbone, info = build_backbone(kind, toy_config, split[0].spikes[:32], seed=0)
    assert not backbone.training
    assert count_parameters(backbone, trainable_only=True) == 0
    assert info["fit_seconds"] >= 0
    assert len(info["fit_history"]) == (1 if kind == "fallback" else 0)


def test_build_backbone_rejects_unknown_kind(toy_config, split):
    with pytest.raises(ValueError):
        build_backbone("c2", toy_config, split[0].spikes[:8], seed=0)


def test_run_toy_experiment_reproduces_the_milestone_2_steps(toy_config, split):
    """The shared pipeline (toy backbone) gives exactly what the Milestone 2 steps give."""
    cfg = copy.deepcopy(toy_config)
    cfg["training"]["epochs"] = 2
    result = run_toy_experiment(cfg, "toy", health=False)

    train, test = split
    syn = cfg["synthetic"]
    backbone = ToyBackbone(syn["n_channels"], seed=syn["seed"], **cfg["toy_backbone"])
    set_seed(cfg["training"]["seed"])
    adapter = PersonalSNNAdapter.from_config(cfg)
    history = train_adapter(backbone, adapter, train, test, cfg["training"])
    assert result["history"]["loss"] == history["loss"]
    assert result["history"]["test"] == history["test"]


# --- the adapter on top ----------------------------------------------------------------------


def test_same_adapter_class_runs_unchanged_on_both_backbones(toy_config, split):
    spikes = split[0].spikes[:8]
    for backbone in (ToyBackbone(N_CH, seed=0), STDPFallbackBackbone(N_CH, seed=0)):
        adapter = PersonalSNNAdapter.from_config(toy_config)
        counts, record = adapter(backbone.freeze()(spikes))
        check_adapter_output(counts, record)
        pred, silent = adapter.predict(backbone(spikes))
        assert pred.shape == silent.shape == (8,)


def test_adapter_trained_on_fallback_features_beats_chance(toy_config):
    result = run_toy_experiment(toy_config, "fallback", health=False)
    final = result["history"]["test"][-1]
    assert result["history"]["chance"] == pytest.approx(1 / 3)
    # Held-out SUBJECTS; backbone fitted without labels on the training subjects only.
    assert final["accuracy"] >= ACCURACY_MIN
