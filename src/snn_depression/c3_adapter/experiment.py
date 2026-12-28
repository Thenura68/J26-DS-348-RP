"""The synthetic toy pipeline as one function, shared by the scripts and the tests (Milestones 2–3).

    synthetic spikes → subject-wise split → backbone (toy: fixed random; fallback: STDP-fitted on
    the TRAINING subjects only) → freeze → feature health → PersonalSNNAdapter → train_adapter

Keeping this in one place means ``scripts/c3_toy_train.py``, ``scripts/c3_compare_backbones.py`` and
the tests all run exactly the same steps, so a comparison between backbones changes only the
backbone. Synthetic data only: nothing here says anything about real EEG.
"""

from __future__ import annotations

import time

from torch import Tensor

from ..common.contracts import FeatureBackbone
from ..common.seed import set_seed
from .adapter import PersonalSNNAdapter
from .fallback_backbone import STDPFallbackBackbone
from .feature_health import feature_health, linear_probe, subject_probe
from .synthetic import (
    SyntheticDataset,
    ToyBackbone,
    make_synthetic_dataset,
    subject_train_test_split,
)
from .training import compute_features, train_adapter

BACKBONES = ("toy", "fallback")
_FEATURE_BATCH = 256  # windows per backbone call when computing features (no gradients)


def make_toy_split(cfg: dict, data_seed: int) -> tuple[SyntheticDataset, SyntheticDataset]:
    """Synthetic data from ``cfg["synthetic"]`` → (train, test), split by SUBJECT (stratified)."""
    syn = cfg["synthetic"]
    data = make_synthetic_dataset(syn, seed=data_seed)
    train_idx, test_idx = subject_train_test_split(
        data.subject_ids, data.labels, syn["test_subjects_per_class"], seed=data_seed
    )
    return data.subset(train_idx), data.subset(test_idx)


def build_backbone(
    kind: str, cfg: dict, train_spikes: Tensor, seed: int
) -> tuple[FeatureBackbone, dict]:
    """Build a FROZEN backbone. train_spikes [N_train, T, C_spk] → (backbone, fit_info).

    This function is given the training windows' spikes and nothing else, so the STDP backbone
    can only ever be fitted on training subjects. STDP uses no labels, but fitting on test
    subjects would still let the features adapt to them (leakage), so they are kept out by
    construction. ``seed`` seeds the backbone's own generator (the data seed in the scripts,
    as for ToyBackbone in Milestone 2).

    fit_info: fit_seconds (0 for the toy backbone, which is never trained) and fit_history
    (per-epoch STDP summary; empty for the toy backbone).
    """
    n_channels = train_spikes.shape[2]
    if kind == "toy":
        backbone: FeatureBackbone = ToyBackbone(n_channels, seed=seed, **cfg["toy_backbone"])
        fit_info = {"fit_seconds": 0.0, "fit_history": []}
    elif kind == "fallback":
        fb = cfg["fallback_backbone"]
        backbone = STDPFallbackBackbone.from_config(cfg, n_channels, seed=seed)
        start = time.perf_counter()
        backbone.stdp_fit(
            train_spikes, epochs=fb["fit"]["epochs"], batch_size=fb["fit"]["batch_size"]
        )
        fit_info = {
            "fit_seconds": time.perf_counter() - start,
            "fit_history": list(backbone.fit_history),
        }
    else:
        raise ValueError(f"unknown backbone {kind!r}; choose from {BACKBONES}")
    backbone.freeze()  # requires_grad=False + eval mode; stdp_fit now refuses to run
    return backbone, fit_info


def run_toy_experiment(
    cfg: dict,
    backbone: str = "toy",
    data_seed: int | None = None,
    train_seed: int | None = None,
    health: bool = True,
) -> dict:
    """Run the whole toy pipeline once. Defaults (toy, seeds from the config) = the Milestone 2 run.

    cfg: ``load_config("c3_adapter")`` (training.epochs etc. may be overridden in a copy).
    data_seed: which synthetic subjects exist, which are held out, and the backbone's weights.
    train_seed: the adapter's initial weights and batch order.

    Returns a dict with: backbone (frozen module), adapter (trained), history (from
    ``train_adapter``), train / test datasets, data_seed, train_seed, backbone_kind,
    fit_seconds, fit_history, train_seconds and, if ``health``: health_train, health_test
    (``feature_health``), probe (linear probe on the features), probe_input (on the raw spikes),
    subject_probe and subject_probe_input (``subject_probe`` on the training windows).
    """
    data_seed = cfg["synthetic"]["seed"] if data_seed is None else data_seed
    train_seed = cfg["training"]["seed"] if train_seed is None else train_seed
    train, test = make_toy_split(cfg, data_seed)
    frozen, fit_info = build_backbone(backbone, cfg, train.spikes, seed=data_seed)

    result = {
        "backbone_kind": backbone,
        "data_seed": data_seed,
        "train_seed": train_seed,
        "train": train,
        "test": test,
        "backbone": frozen,
        **fit_info,
    }
    if health:
        # Uses no global RNG, so it does not change the adapter's initial weights below.
        train_x = compute_features(frozen, train.spikes, _FEATURE_BATCH)
        test_x = compute_features(frozen, test.spikes, _FEATURE_BATCH)
        result["health_train"] = feature_health(train_x)
        result["health_test"] = feature_health(test_x)
        result["probe"] = linear_probe(train_x, train.labels, test_x, test.labels)
        result["probe_input"] = linear_probe(train.spikes, train.labels, test.spikes, test.labels)
        # The "features describe the subject" risk, measured on training subjects only.
        result["subject_probe"] = subject_probe(train_x, train.subject_ids)
        result["subject_probe_input"] = subject_probe(train.spikes, train.subject_ids)

    # Same order as the Milestone 2 script: seed, then build the adapter, then train.
    set_seed(train_seed)
    adapter = PersonalSNNAdapter.from_config(cfg)
    start = time.perf_counter()
    result["history"] = train_adapter(
        frozen, adapter, train, test, cfg["training"], seed=train_seed
    )
    result["train_seconds"] = time.perf_counter() - start
    result["adapter"] = adapter
    return result
