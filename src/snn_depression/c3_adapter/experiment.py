"""Pipelines shared by the scripts and the tests.

Synthetic toy pipeline (Milestones 2–3, ``run_toy_experiment``):
    synthetic spikes → subject-wise split → backbone (toy: fixed random; fallback: STDP-fitted on
    the TRAINING subjects only) → freeze → feature health → PersonalSNNAdapter → train_adapter
Keeping this in one place means ``scripts/c3_toy_train.py``, ``scripts/c3_compare_backbones.py`` and
the tests all run exactly the same steps, so a comparison between backbones changes only the
backbone. Synthetic data only: nothing here says anything about real EEG.

Real-data smoke test (C1 → C3 integration, ``run_real_smoke``): C1's exported MODMA spikes →
fallback backbone fitted on 2 TRAINING subjects of a real fold → frozen → features + health for a
held-out TEST subject → an UNTRAINED adapter (shape check only). No labels are used for anything,
no adapter is trained, and no accuracy is computed: this only proves the pieces connect.
"""

from __future__ import annotations

import copy
import platform
import sys
import time
from datetime import datetime, timezone

import torch
from torch import Tensor

from ..common.contracts import (
    FEATURE_DIM,
    FeatureBackbone,
    check_adapter_output,
    check_features,
)
from ..common.seed import set_seed
from .adapter import PersonalSNNAdapter
from .fallback_backbone import STDPFallbackBackbone
from .feature_health import feature_health, linear_probe, subject_probe
from .real_data import RealSpikeData, SpikeWindowStore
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


# ------------------------------------------------------------------------------------------------
# Real data (C1 → C3 integration): smoke test on C1's exported MODMA spikes
# ------------------------------------------------------------------------------------------------
# Milestone 3 numbers on the synthetic default data (data seed 0; M3 report §6 and §9.2), printed
# next to the real-data numbers so the size of the change is visible.
M3_SYNTHETIC_REFERENCE = {
    "input_channels": 24,
    "input_spikes_per_step": 2.78,  # active input channels per step, training windows
    "backbone_spikes_per_step": 16.0,  # k-WTA cap, binding on almost every step
    "threshold_range_after_epoch_1": [0.87, 1.24],
    "threshold_range_after_epoch_3": [0.77, 1.44],
    "rate_range_after_epoch_3": [0.056, 0.071],  # per-neuron spikes per step, training windows
}


def peak_rss_mb() -> float:
    """Peak resident memory of this process so far, in MB (macOS reports bytes, Linux KiB)."""
    try:
        import resource
    except ImportError:  # Windows
        return float("nan")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 1e6 if sys.platform == "darwin" else peak * 1024 / 1e6


def _batches(spikes: Tensor | SpikeWindowStore, batch_size: int):
    """Float32 spike batches [b, T, C] from a tensor or a uint8 store, in window order."""
    is_store = isinstance(spikes, SpikeWindowStore)
    n_windows = spikes.n_windows if is_store else spikes.shape[0]
    for start in range(0, n_windows, batch_size):
        stop = min(start + batch_size, n_windows)
        yield spikes.batch(slice(start, stop)) if is_store else spikes[start:stop]


@torch.no_grad()
def extract_features(
    backbone: FeatureBackbone, spikes: Tensor | SpikeWindowStore, batch_size: int
) -> Tensor:
    """Run a frozen backbone batch by batch: spikes [N, T, C_spk] → features [N, T', 256].

    Decision (b) of the C1→C3 integration: only one batch is ever float32. If every feature value
    is 0 or 1 (the fallback backbone emits spikes), the result is kept as uint8, which is lossless
    and 4× smaller; otherwise (e.g. C2 rates or membranes) it stays float32. Each batch goes
    through ``backbone(...)``, so the contract is checked on the way in and out. Convert a batch
    with ``.float()`` before giving it to the adapter.
    """
    parts, binary = [], True
    for batch in _batches(spikes, batch_size):
        features = backbone(batch)
        if binary and bool(((features == 0) | (features == 1)).all()):
            parts.append(features.to(torch.uint8))
        else:
            binary = False
            parts.append(features)
    if not parts:
        raise ValueError("no windows to extract features from")
    if binary:
        return torch.cat(parts)
    return torch.cat([p.to(torch.float32) for p in parts])  # uint8 → float32 is exact


def fit_fallback_on_store(
    cfg: dict,
    store: SpikeWindowStore,
    *,
    epochs: int,
    batch_size: int,
    seed: int,
    weight_mean: float | None = None,
) -> tuple[STDPFallbackBackbone, dict]:
    """Fit the fallback backbone on a store of TRAINING windows (``stdp_fit_store``), then freeze.

    ``weight_mean`` overrides ``fallback_backbone.stdp.weight_mean`` for this fit only (the
    pre-set diagnostic of decision d); ``cfg`` itself is never changed.
    """
    if weight_mean is not None:
        cfg = copy.deepcopy(cfg)
        cfg["fallback_backbone"]["stdp"]["weight_mean"] = float(weight_mean)
    backbone = STDPFallbackBackbone.from_config(cfg, store.n_channels, seed=seed)
    start = time.perf_counter()
    backbone.stdp_fit_store(store, epochs=epochs, batch_size=batch_size)
    fit_seconds = time.perf_counter() - start
    backbone.freeze()
    return backbone, {
        "fit_seconds": fit_seconds,
        "fit_history": list(backbone.fit_history),
        "weight_mean": float(cfg["fallback_backbone"]["stdp"]["weight_mean"]),
        "weight_sum": float(backbone.weight_sum),
        "threshold_range": [float(backbone.threshold.min()), float(backbone.threshold.max())],
        "n_windows": store.n_windows,
        "subjects": list(store.subjects),
    }


def select_smoke_subjects(data: RealSpikeData, smoke: dict):
    """Decision (c): fixed rule using only folds.json and the manifest, never any result.

    In fold (repeat, fold): the first sorted-ID TRAINING subject of each class in ``fit_classes``
    (the backbone is fitted on these), and the first sorted-ID TEST subject of ``held_out_class``.
    Returns (fold, fit_subject_ids, held_out_subject_id).
    """
    fold = data.fold(smoke["repeat"], smoke["fold"])
    fit_ids = []
    for label in smoke["fit_classes"]:
        pool = data.subjects_of_class(label, among=fold.train_subject_ids)
        if not pool:
            raise ValueError(f"{fold.name}: no training subject of class {label}")
        fit_ids.append(pool[0])
    pool = data.subjects_of_class(smoke["held_out_class"], among=fold.test_subject_ids)
    if not pool:
        raise ValueError(f"{fold.name}: no test subject of class {smoke['held_out_class']}")
    return fold, fit_ids, pool[0]


def check_health(health: dict, limits: dict) -> dict:
    """PASS/FAIL of the agreed feature-health limits (decision d: reported, never auto-tuned)."""
    checks = {
        "silent_fraction": (health["silent_fraction"], limits["silent_max"]),
        "duplicate_fraction": (health["duplicate_fraction"], limits["duplicate_max"]),
        "rate_max": (health["rate_max"], limits["rate_max"]),
    }
    result = {
        name: {"value": value, "limit": limit, "pass": bool(value <= limit)}
        for name, (value, limit) in checks.items()
    }
    return {"checks": result, "pass": all(c["pass"] for c in result.values())}


@torch.no_grad()
def mean_input_current(backbone: STDPFallbackBackbone, spikes: Tensor, batch_size: int) -> float:
    """Mean input current I = W x per neuron and step on these windows (compare with V_th)."""
    total, count = 0.0, 0
    for batch in _batches(spikes, batch_size):
        current = batch @ backbone.weight.T
        total += float(current.double().sum())
        count += current.numel()
    return total / count


@torch.no_grad()
def run_untrained_adapter(adapter: PersonalSNNAdapter, features: Tensor, batch_size: int) -> dict:
    """Shape check only: features [N, T', 256] → spike_counts [N, 3] (no labels, no accuracy)."""
    adapter.eval()
    counts = []
    for start in range(0, features.shape[0], batch_size):
        spike_counts, spike_record = adapter(features[start : start + batch_size].float())
        check_adapter_output(spike_counts, spike_record)
        counts.append(spike_counts)
    counts = torch.cat(counts)
    check_adapter_output(counts, counts.new_zeros(counts.shape[0], 1, counts.shape[1]))
    return {
        "spike_counts_shape": list(counts.shape),
        "silent_windows": int((counts.sum(dim=1) == 0).sum()),
        "mean_output_spikes_per_window": float(counts.sum(dim=1).mean()),
    }


def _features_report(
    features: Tensor, n_windows: int, n_steps: int, limits: dict, seconds: float
) -> dict:
    expected = (n_windows, n_steps, FEATURE_DIM)  # T' = T for the fallback backbone
    if tuple(features.shape) != expected:
        raise ValueError(f"features {tuple(features.shape)}, expected {expected}")
    check_features(features[:1].float())
    health = feature_health(features)
    return {
        "shape": list(features.shape),
        "dtype": str(features.dtype).replace("torch.", ""),
        "extract_seconds": seconds,
        "health": health,
        **check_health(health, limits),
    }


def _fit_and_measure(cfg, store, held, smoke, batch_size, weight_mean=None) -> tuple:
    """Fit on the store, then features + health for seen and held-out windows."""
    limits = smoke["health_limits"]
    backbone, fit = fit_fallback_on_store(
        cfg, store, epochs=smoke["stdp_epochs"], batch_size=smoke["batch_size"],
        seed=smoke["seed"], weight_mean=weight_mean,
    )
    features, reports = {}, {}
    for name, spikes in (
        ("seen", store),
        ("held_out_calibration", held.calibration),
        ("held_out_evaluation", held.evaluation),
    ):
        n_windows = spikes.n_windows if isinstance(spikes, SpikeWindowStore) else spikes.shape[0]
        start = time.perf_counter()
        features[name] = extract_features(backbone, spikes, batch_size)
        reports[name] = _features_report(
            features[name], n_windows, store.n_steps, limits, time.perf_counter() - start
        )
    current = {
        "held_out_evaluation": mean_input_current(backbone, held.evaluation, batch_size),
        "threshold_mean": float(backbone.threshold.mean()),
    }
    return backbone, fit, features, reports, current


def run_real_smoke(cfg: dict, data: RealSpikeData, diagnostic: bool = True, log=None) -> dict:
    """The C1 → C3 smoke test on real exports. Returns a JSON-ready summary dict.

    1. pick 3 subjects, one per class, by the fixed rule (``select_smoke_subjects``);
    2. load and check each one (shape, float32, 0/1, calibration boundary, encoder);
    3. fit the fallback backbone on the 2 TRAINING subjects (``stdp_epochs``), then freeze it;
    4. features for the held-out TEST subject's calibration and evaluation windows (and for the fit
       subjects' own windows, "seen"): shape [N, T, 256] and ``feature_health`` with PASS/FAIL;
    5. an UNTRAINED ``PersonalSNNAdapter`` on the held-out features: spike_counts [N, 3]
       (``check_adapter_output``); no labels, no training, no accuracy;
    6. time and peak memory of every step.
    With ``diagnostic`` and ``real_data.smoke_test.diagnostic_weight_sum`` set, steps 3–4 are
    repeated once with each neuron's weights summing to that value (decision d). That run is
    labelled a diagnostic; the default backbone and the config are not changed by it.
    ``log``: optional callable for progress messages (the script passes ``print``).
    """
    say = log or (lambda *_: None)
    real, smoke = cfg["real_data"], cfg["real_data"]["smoke_test"]
    batch_size = real["feature_batch_size"]
    steps: list[dict] = []

    def record(name: str, start: float) -> None:
        steps.append({
            "step": name,
            "seconds": time.perf_counter() - start,
            "peak_rss_mb": peak_rss_mb(),
        })

    # 1. subjects by the fixed rule
    start = time.perf_counter()
    fold, fit_ids, held_id = select_smoke_subjects(data, smoke)
    roles = {s: f"fit (training subject, class {c})" for s, c in zip(fit_ids, smoke["fit_classes"])}
    roles[held_id] = f"held out (test subject, class {smoke['held_out_class']})"
    record("1 select subjects", start)
    say(f"[1] {fold.name}: fit on {fit_ids}, held out {held_id}")

    # 2. load and check each subject, one at a time
    start = time.perf_counter()
    subjects = []
    for subject_id in fit_ids + [held_id]:
        t0 = time.perf_counter()
        recording = data.load(subject_id)  # raises if shape, boundary, encoder or 0/1 is wrong
        x = recording.spikes
        subjects.append({
            "subject_id": subject_id,
            "role": roles[subject_id],
            "shape": list(x.shape),
            "dtype": str(x.dtype).replace("torch.", ""),
            "binary": bool(((x == 0) | (x == 1)).all()),
            "n_calibration_windows": recording.n_calibration_windows,
            "n_evaluation_windows": x.shape[0] - recording.n_calibration_windows,
            "encoder": recording.encoder,
            "k": recording.k,
            "input_density": float(x.mean()),
            "input_spikes_per_step": float(x.sum(dim=2).mean()),
            "load_seconds": time.perf_counter() - t0,
        })
        del recording, x
    record("2 load + check", start)
    say(f"[2] loaded and checked {len(subjects)} subjects")

    # 3 + 4. fit on the training subjects only, then features and health
    start = time.perf_counter()
    store = fold.training_spikes(fit_ids)  # training subjects only (raises for a test id)
    held = fold.held_out(held_id)  # test subject: spikes only, no label
    backbone, fit, features, reports, current = _fit_and_measure(
        cfg, store, held, smoke, batch_size
    )
    record("3+4 STDP fit + freeze + features + health", start)
    say(f"[3] fitted on {store.n_windows} windows in {fit['fit_seconds']:.1f} s")

    # 5. untrained adapter on the held-out features (shape check only)
    start = time.perf_counter()
    set_seed(cfg["training"]["seed"])
    adapter = PersonalSNNAdapter.from_config(cfg)
    adapter_report = {
        part: run_untrained_adapter(adapter, features[f"held_out_{part}"], batch_size)
        for part in ("calibration", "evaluation")
    }
    record("5 untrained adapter", start)
    say("[5] adapter output shapes checked")
    del features

    # decision (d): one pre-set diagnostic fit with a fixed weight sum
    diagnostic_report = None
    weight_sum = smoke.get("diagnostic_weight_sum")
    if diagnostic and weight_sum is not None:
        start = time.perf_counter()
        _, d_fit, d_features, d_reports, d_current = _fit_and_measure(
            cfg, store, held, smoke, batch_size, weight_mean=float(weight_sum) / store.n_channels
        )
        del d_features
        diagnostic_report = {
            "label": "DIAGNOSTIC ONLY: not the default backbone, config unchanged",
            "weight_sum": float(weight_sum),
            "fit": d_fit,
            "features": d_reports,
            "mean_input_current": d_current,
        }
        record("diagnostic fit + features + health", start)
        say(f"[d] diagnostic fit (weight sum {weight_sum}) done")

    return {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "platform": platform.platform(),
        },
        "data": {
            "n_subjects": len(data.subject_ids),
            "class_counts": {str(k): v for k, v in data.class_counts.items()},
            "n_steps": data.n_steps,
            "n_channels": data.n_channels,
            "encoder": data.encoder,
            "fold_strategy": data.fold_strategy,
            "n_folds": len(data.folds()),
        },
        "rule": {
            "repeat": fold.repeat,
            "fold": fold.fold,
            "fit_classes": list(smoke["fit_classes"]),
            "held_out_class": smoke["held_out_class"],
            "fit_subjects": fit_ids,
            "held_out_subject": held_id,
        },
        "subjects": subjects,
        "fit": fit,
        "features": reports,
        "mean_input_current": current,
        "adapter": adapter_report,
        "diagnostic": diagnostic_report,
        "health_limits": dict(smoke["health_limits"]),
        "fallback_backbone_config": copy.deepcopy(cfg["fallback_backbone"]),
        "steps": steps,
        "reference_m3_synthetic": M3_SYNTHETIC_REFERENCE,
    }
