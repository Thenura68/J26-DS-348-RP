from __future__ import annotations

import gc
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from torch import Tensor

from snn_depression.c1_encoding.calibration import ThresholdSettings, compute_threshold_profile
from snn_depression.c1_encoding.encoder import AdaptiveThresholdEncoder
from snn_depression.c2_global_snn.backbone import GlobalSNNBackbone
import snn_depression.data.modma as modma_data
from snn_depression.common.contracts import check_spike_train
from snn_depression.common.labels import subject_targets
from snn_depression.common.paths import DATA_ROOT, component_output_dir
from snn_depression.data.modma import list_subjects as list_modma_subjects
from snn_depression.data.modma import load_subject as load_modma_subject
from snn_depression.data.mumtaz import build_mumtaz_dataset
from snn_depression.data.preprocessing import (
    bandpass_filter,
    calibration_artifact_limit,
    make_windows,
    rereference,
    within_artifact_limit,
)
from snn_depression.data.splits import stratified_subject_kfold
from snn_depression.data.tdbrain import build_tdbrain_dataset

ABLATION_MODES: tuple[str, ...] = (
    "reservoir_lif",
    "reservoir_alif",
    "reservoir_alif_stdp",
    "full_engine",
)


@dataclass
class TrainingConfig:
    """Hyperparameters for 2-class Component 2 SNN training."""

    reservoir_size: int = 128
    ablation_mode: str = "full_engine"
    loss_type: str = "mse_rate"
    correct_rate: float = 0.75
    incorrect_rate: float = 0.15
    stdp_pretrain_epochs: int = 2
    max_epochs: int = 15
    batch_size: int = 16
    lr: float = 1.0e-3
    weight_decay: float = 1.0e-3
    grad_clip: float = 1.0
    class_weighted: bool = True
    rate_reg_weight: float = 0.01
    use_scheduler: bool = True
    early_stopping_patience: int = 0
    n_splits: int = 5
    seed: int = 42
    spectral_radius: float = 0.95
    dt_ms: float = 4.0
    gamma: float = 10.0
    v_th_init: float = 0.5
    dropout: float = 0.30
    beta_ad_min: float = 0.10
    spike_dropout: float = 0.10

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> TrainingConfig:
        """Build TrainingConfig from merged common + c2_global_snn YAML config."""
        b_cfg = config.get("backbone", {})
        t_cfg = config.get("training", {})

        ablation_mode = b_cfg.get("ablation_mode")
        if not ablation_mode:
            neuron = str(b_cfg.get("neuron", "alif")).lower()
            use_ip = (
                b_cfg.get("intrinsic_plasticity", {}).get("enabled", True)
                if isinstance(b_cfg.get("intrinsic_plasticity"), dict)
                else bool(b_cfg.get("intrinsic_plasticity", True))
            )
            use_stdp = (
                b_cfg.get("stdp", {}).get("enabled", True)
                if isinstance(b_cfg.get("stdp"), dict)
                else bool(b_cfg.get("stdp", True))
            )
            if neuron == "lif":
                ablation_mode = "reservoir_lif"
            elif use_stdp and use_ip:
                ablation_mode = "full_engine"
            elif use_stdp:
                ablation_mode = "reservoir_alif_stdp"
            else:
                ablation_mode = "reservoir_alif"

        return cls(
            reservoir_size=int(b_cfg.get("reservoir_size") or 128),
            ablation_mode=str(ablation_mode),
            loss_type=str(t_cfg.get("loss", "mse_rate")),
            correct_rate=float(t_cfg.get("correct_rate", 0.75)),
            incorrect_rate=float(t_cfg.get("incorrect_rate", 0.15)),
            stdp_pretrain_epochs=int(t_cfg.get("stdp_pretrain_epochs", 2)),
            max_epochs=int(t_cfg.get("max_epochs") or 15),
            batch_size=int(t_cfg.get("batch_size") or 16),
            lr=float(t_cfg.get("lr") or 1.0e-3),
            weight_decay=float(t_cfg.get("weight_decay", 1.0e-3)),
            grad_clip=float(t_cfg.get("grad_clip", 1.0)),
            class_weighted=bool(t_cfg.get("class_weighted", True)),
            rate_reg_weight=float(t_cfg.get("rate_reg_weight", 0.01)),
            use_scheduler=bool(t_cfg.get("use_scheduler", True)),
            early_stopping_patience=int(t_cfg.get("early_stopping_patience", 0)),
            n_splits=int(t_cfg.get("n_splits", 5)),
            seed=int(t_cfg.get("seed", config.get("project", {}).get("seed", 42))),
            spectral_radius=float(b_cfg.get("spectral_radius", 0.95)),
            dt_ms=float(b_cfg.get("dt_ms", 4.0)),
            gamma=float(b_cfg.get("gamma", 10.0)),
            v_th_init=float(b_cfg.get("v_th_init", 0.5)),
            dropout=float(b_cfg.get("dropout", 0.30)),
            beta_ad_min=float(b_cfg.get("beta_ad_min", 0.10)),
            spike_dropout=float(t_cfg.get("spike_dropout", 0.10)),
        )


def set_seed(seed: int) -> None:
    """Set Python, NumPy, and PyTorch seeds deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device: str | torch.device | None = None) -> torch.device:
    """Resolve 'auto', None, or explicit torch device string."""
    if isinstance(device, torch.device):
        return device
    if device is None or str(device).lower() == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def compute_class_weights(targets: Tensor, n_classes: int = 2) -> Tensor:
    """Compute balanced inverse-frequency weights normalized to mean 1.0."""
    counts = torch.bincount(targets.long().cpu(), minlength=n_classes).float().clamp(min=1.0)
    weights = counts.sum() / (float(n_classes) * counts)
    return weights / weights.mean().clamp(min=1e-6)


def snn_classification_loss(
    logits: Tensor,
    out_spikes: Tensor,
    targets: Tensor,
    *,
    loss_type: str = "mse_rate",
    correct_rate: float = 0.75,
    incorrect_rate: float = 0.15,
    class_weights: Tensor | None = None,
    res_spikes: Tensor | None = None,
    dt_ms: float = 4.0,
    rate_reg_weight: float = 0.0,
    target_hz_min: float = 10.0,
    target_hz_max: float = 35.0,
) -> Tensor:
    """Compute SNN classification loss for binary targets with optional rate regularization.

    'mse_rate' optimizes output spike rates toward calibrated target rates,
    preventing readout saturation (e.g., 250/250 vs 0/250 spikes) that occurs
    with unscaled CrossEntropyLoss on raw spike counts.
    """
    mode = loss_type.lower()
    if mode == "ce_count":
        cls_loss = F.cross_entropy(logits, targets, weight=class_weights)
    elif mode == "mse_rate":
        n_steps = max(1, int(out_spikes.shape[1]))
        spike_counts = out_spikes.sum(dim=1)
        # Preserve subthreshold membrane drive without 1/n_steps attenuation so
        # silent readout neurons still receive strong wake-up gradients at large T.
        subthreshold_drive = logits - spike_counts
        pred_rates = (spike_counts / float(n_steps)) + subthreshold_drive
        target_rates = torch.full_like(pred_rates, float(incorrect_rate))
        target_rates.scatter_(1, targets.unsqueeze(1), float(correct_rate))
        per_elem = F.mse_loss(pred_rates, target_rates, reduction="none")
        if class_weights is not None:
            sample_w = class_weights[targets].unsqueeze(1)
            cls_loss = (per_elem * sample_w).mean()
        else:
            cls_loss = per_elem.mean()
    else:
        raise ValueError(f"Unknown SNN loss_type {loss_type!r}; expected 'mse_rate' or 'ce_count'")

    if rate_reg_weight > 0.0 and res_spikes is not None:
        step_sec = max(1e-6, float(dt_ms) / 1000.0)
        rate_hz = res_spikes.mean(dim=(0, 1)) / step_sec
        reg = F.relu(target_hz_min - rate_hz).pow(2).mean() + F.relu(rate_hz - target_hz_max).pow(2).mean()
        cls_loss = cls_loss + float(rate_reg_weight) * 1.0e-3 * reg

    return cls_loss


def pretrain_stdp_unsupervised(
    backbone: GlobalSNNBackbone,
    x_train: Tensor,
    *,
    epochs: int = 1,
    batch_size: int = 16,
    device: torch.device | None = None,
) -> dict[str, float]:
    """Phase 1: Unsupervised local STDP reservoir warmup (no labels)."""
    if backbone.stdp_layer is None or epochs <= 0:
        return {}

    dev = device or next(backbone.parameters()).device
    backbone.train()
    n_samples = len(x_train)

    for _ in range(epochs):
        perm = torch.randperm(n_samples)
        for start in range(0, n_samples, batch_size):
            idx = perm[start : start + batch_size]
            bx = x_train[idx].to(dev).float()
            backbone.fit_stdp(bx)
            backbone.constrain_parameters()

    w = backbone.stdp_layer.weight.detach()
    w_rec = backbone.w_rec.detach()
    return {
        "stdp_weight_mean": float(w.mean().item()),
        "stdp_weight_std": float(w.std().item()),
        "w_rec_std": float(w_rec.std().item()),
    }


def build_optimizer(backbone: GlobalSNNBackbone, cfg: TrainingConfig) -> torch.optim.Optimizer:
    """Create AdamW with decoupled weight decay on readout projections only.

    Applying coupled L2 decay in Adam across neuron parameters and sparse
    reservoir input/recurrent weights shrinks them on every batch when spikes
    are sparse, collapsing reservoir firing rates over long datasets.
    """
    decay_names = {"feature_proj.weight", "classifier.weight"}
    decay_params = []
    no_decay_params = []
    for name, param in backbone.named_parameters():
        if not param.requires_grad:
            continue
        if name in decay_names:
            decay_params.append(param)
        else:
            no_decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": cfg.weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW([g for g in param_groups if g["params"]], lr=cfg.lr)


def train_one_epoch(
    backbone: GlobalSNNBackbone,
    optimizer: torch.optim.Optimizer,
    x_train: Tensor,
    y_train: Tensor,
    cfg: TrainingConfig,
    device: torch.device,
    *,
    class_weights: Tensor | None = None,
) -> dict[str, float]:
    """Phase 2: Run one supervised SuperSpike BPTT epoch + Homeostatic IP."""
    backbone.train()
    n_samples = len(x_train)
    perm = torch.randperm(n_samples)

    total_loss = 0.0
    total_correct = 0
    total_seen = 0
    sparsity_sum = 0.0
    rate_hz_sum = 0.0
    ip_batches = 0
    w_dev = class_weights.to(device) if class_weights is not None else None

    for start in range(0, n_samples, cfg.batch_size):
        idx = perm[start : start + cfg.batch_size]
        bx = x_train[idx].to(device).float()
        if cfg.spike_dropout > 0.0:
            bx = bx * (torch.rand_like(bx) > cfg.spike_dropout).to(bx.dtype)
        by = y_train[idx].to(device)

        optimizer.zero_grad()
        logits, preds, aux = backbone.forward_classify(bx)
        loss = snn_classification_loss(
            logits,
            aux["out_spikes"],
            by,
            loss_type=cfg.loss_type,
            correct_rate=cfg.correct_rate,
            incorrect_rate=cfg.incorrect_rate,
            class_weights=w_dev,
            res_spikes=aux["res_spikes"],
            dt_ms=backbone.dt_ms,
            rate_reg_weight=cfg.rate_reg_weight,
            target_hz_min=backbone.ip.target_hz_min,
            target_hz_max=backbone.ip.target_hz_max,
        )
        loss.backward()

        if cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(backbone.parameters(), cfg.grad_clip)

        optimizer.step()
        backbone.constrain_parameters()

        window_sec = bx.shape[1] * (backbone.dt_ms / 1000.0)
        if backbone.use_ip:
            ip_stats = backbone.apply_intrinsic_plasticity(aux["res_spikes"], window_sec)
            if "mean_rate_hz" in ip_stats:
                rate_hz_sum += ip_stats["mean_rate_hz"]
                ip_batches += 1
        else:
            mean_hz = float(aux["res_spikes"].sum().item() / max(1e-6, bx.shape[0] * window_sec * backbone.reservoir_size))
            rate_hz_sum += mean_hz
            ip_batches += 1

        bs = bx.shape[0]
        total_loss += float(loss.item()) * bs
        total_correct += int((preds == by).sum().item())
        total_seen += bs
        sparsity_sum += float(aux["spike_sparsity"]) * bs

    return {
        "train_loss": total_loss / max(1, total_seen),
        "train_acc": total_correct / max(1, total_seen),
        "train_sparsity": sparsity_sum / max(1, total_seen),
        "train_rate_hz": rate_hz_sum / max(1, ip_batches),
    }


def _aggregate_subject_metrics(
    subject_ids: Sequence[str],
    y_true: np.ndarray,
    probs: np.ndarray,
) -> dict[str, float]:
    """Aggregate window-level probabilities per subject for subject-level accuracy/F1."""
    subj_probs: dict[str, list[np.ndarray]] = {}
    subj_true: dict[str, int] = {}
    for sid, yt, pr in zip(subject_ids, y_true, probs, strict=True):
        subj_probs.setdefault(sid, []).append(pr)
        subj_true[sid] = int(yt)

    ordered = sorted(subj_true)
    s_true = np.array([subj_true[s] for s in ordered], dtype=np.int64)
    s_pred = np.array([int(np.mean(subj_probs[s], axis=0).argmax()) for s in ordered], dtype=np.int64)

    return {
        "subject_acc": float(accuracy_score(s_true, s_pred)),
        "subject_f1": float(f1_score(s_true, s_pred, labels=[0, 1], average="macro", zero_division=0)),
        "n_subjects": len(ordered),
    }


@torch.no_grad()
def evaluate_backbone(
    backbone: GlobalSNNBackbone,
    x_eval: Tensor,
    y_eval: Tensor,
    *,
    batch_size: int = 16,
    subject_ids: Sequence[str] | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Evaluate GlobalSNNBackbone on 2-class (HC vs MDD) spike windows."""
    dev = device or next(backbone.parameters()).device
    backbone.eval()

    preds_list: list[np.ndarray] = []
    probs_list: list[np.ndarray] = []
    conf_sum = 0.0
    sparsity_sum = 0.0
    synops_total = 0
    silent_count = 0
    rate_hz_sum = 0.0
    total_seen = 0

    for start in range(0, len(x_eval), batch_size):
        bx = x_eval[start : start + batch_size].to(dev).float()
        _, preds, aux = backbone.forward_classify(bx)
        bs = bx.shape[0]
        window_sec = bx.shape[1] * (backbone.dt_ms / 1000.0)

        preds_list.append(preds.cpu().numpy())
        probs_list.append(aux["rate_probs"].cpu().numpy())
        conf_sum += float(aux["confidence_pct"].sum().item())
        sparsity_sum += float(aux["spike_sparsity"]) * bs
        synops_total += int(aux["total_synops"])
        silent_count += int((aux["out_counts"].sum(dim=1) == 0).sum().item())
        rate_hz_sum += float(aux["res_spikes"].sum().item() / max(1e-6, window_sec * backbone.reservoir_size))
        total_seen += bs

    y_pred = np.concatenate(preds_list) if preds_list else np.empty((0,), dtype=np.int64)
    probs = np.concatenate(probs_list) if probs_list else np.empty((0, 2), dtype=np.float32)
    y_true = y_eval.cpu().numpy()

    acc = float(accuracy_score(y_true, y_pred)) if len(y_true) else 0.0
    macro_f1 = float(f1_score(y_true, y_pred, labels=[0, 1], average="macro", zero_division=0)) if len(y_true) else 0.0
    sensitivity = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)) if len(y_true) else 0.0
    specificity = float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)) if len(y_true) else 0.0
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist() if len(y_true) else [[0, 0], [0, 0]]

    metrics: dict[str, Any] = {
        "acc": acc,
        "f1": macro_f1,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "cm": cm,
        "sparsity": sparsity_sum / max(1, total_seen),
        "synops": synops_total / max(1, total_seen),
        "mean_rate_hz": rate_hz_sum / max(1, total_seen),
        "mean_confidence_pct": conf_sum / max(1, total_seen),
        "silent_readout_fraction": silent_count / max(1, total_seen),
        "n_windows": total_seen,
    }

    if subject_ids is not None and len(subject_ids) == len(y_true) and len(y_true) > 0:
        metrics.update(_aggregate_subject_metrics(subject_ids, y_true, probs))

    return metrics


@torch.no_grad()
def profile_edge_efficiency(
    backbone: GlobalSNNBackbone,
    sample_window: Tensor,
    *,
    n_runs: int = 5,
    synops_per_window: float | None = None,
) -> dict[str, float]:
    """Measure single-window CPU latency and theoretical AC vs MAC energy savings."""
    cpu_model = backbone.to(torch.device("cpu")).eval()
    x = sample_window[:1].to(torch.device("cpu")).float()
    n_steps = int(x.shape[1])

    # Warmup
    _, _, aux = cpu_model.forward_classify(x)
    actual_synops = float(synops_per_window if synops_per_window is not None else aux["synops_per_window"])

    t0 = time.perf_counter()
    for _ in range(max(1, n_runs)):
        cpu_model.forward_classify(x)
    latency_ms = ((time.perf_counter() - t0) / float(max(1, n_runs))) * 1000.0

    # Equivalent dense RNN/CNN MAC operations over the same dimensions
    n_in = cpu_model.n_input_channels
    n_res = cpu_model.reservoir_size
    dense_macs = float(n_steps * (n_in * n_res + n_res * n_res))
    # 45nm CMOS energy model: E_MAC = 4.6 pJ, E_AC = 0.9 pJ (Horowitz 2014)
    dense_energy_pj = dense_macs * 4.6
    snn_energy_pj = max(1.0, actual_synops) * 0.9
    energy_savings = dense_energy_pj / snn_energy_pj

    return {
        "latency_ms": float(latency_ms),
        "dense_macs": dense_macs,
        "energy_savings_vs_ann": float(energy_savings),
    }


def make_synthetic_binary_dataset(
    *,
    n_subjects_per_class: int = 10,
    windows_per_subject: int = 8,
    n_steps: int = 50,
    n_channels: int = 38,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate a reproducible synthetic 2-class spike dataset for fast SNN testing."""
    rng = torch.Generator().manual_seed(seed)
    subjects: list[str] = []
    labels: dict[str, int] = {}
    cal_spikes: dict[str, Tensor] = {}
    eval_spikes: dict[str, Tensor] = {}
    all_spikes: dict[str, Tensor] = {}

    half_ch = n_channels // 2
    for cls in (0, 1):
        prefix = "HC" if cls == 0 else "MDD"
        for idx in range(1, n_subjects_per_class + 1):
            sid = f"{prefix}_SYN{idx:02d}"
            subjects.append(sid)
            labels[sid] = cls

            probs = torch.full((windows_per_subject, n_steps, n_channels), 0.10)
            if cls == 1:
                # Simulate slower burst modulation in anterior subset of channels
                probs[:, ::4, :half_ch] = 0.28
            else:
                probs[:, 1::4, half_ch:] = 0.24

            spikes = torch.bernoulli(probs, generator=rng).to(torch.float32)
            n_cal = max(1, windows_per_subject // 4)
            cal_spikes[sid] = spikes[:n_cal]
            eval_spikes[sid] = spikes[n_cal:]
            all_spikes[sid] = spikes

    return {
        "subjects": sorted(subjects),
        "labels": labels,
        "cal_spikes": cal_spikes,
        "eval_spikes": eval_spikes,
        "all_spikes": all_spikes,
        "spike_channels": n_channels,
        "condition": "synthetic",
    }


def _resolve_modma_root(data_dir: Path | None = None) -> Path:
    """Locate the single 128-ch resting MODMA folder without tripping over ERP/3-ch workbooks."""
    bases = [p for p in (data_dir, DATA_ROOT) if p is not None]
    for base in bases:
        candidates = (
            base / "raw" / "modma",
            base / "EEG_128channels_resting_lanzhou_2015" / "EEG_128channels_resting_lanzhou_2015",
            base / "EEG_128channels_resting_lanzhou_2015",
            base / "MODMA" / "EEG_128channels_resting_lanzhou_2015" / "EEG_128channels_resting_lanzhou_2015",
            base / "MODMA" / "EEG_128channels_resting_lanzhou_2015",
            base / "MODMA",
            base,
        )
        for cand in candidates:
            if not cand.is_dir():
                continue
            workbooks = [
                p
                for p in cand.rglob("*.xlsx")
                if "subjects_information" in p.name.casefold()
                and "128" in p.name.casefold()
                and "erp" not in p.name.casefold()
            ]
            if len(workbooks) == 1:
                return workbooks[0].parent
    return data_dir or DATA_ROOT


def _build_modma_binary_dataset(
    *,
    data_dir: Path | None = None,
    k: float = 1.0,
    window_sec: float = 2.0,
    calibration_fraction: float = 0.2,
    max_subjects: int | None = None,
) -> dict[str, Any]:
    """Preprocess and encode MODMA 128-ch EEG into dual-binary spikes with 2-class (HC/MDD) labels."""
    modma_root = _resolve_modma_root(data_dir)
    prev_data_root = modma_data.DATA_ROOT
    modma_data.DATA_ROOT = modma_root
    try:
        subject_ids = list_modma_subjects()
        if max_subjects is not None:
            subject_ids = subject_ids[:max_subjects]

        settings = ThresholdSettings(
            include_mean=True,
            minimum_threshold=1.0e-6,
            minimum_signal_std=1.0e-8,
            minimum_derivative_std=1.0e-8,
        )

        labels: dict[str, int] = {}
        cal_spikes_dict: dict[str, Tensor] = {}
        eval_spikes_dict: dict[str, Tensor] = {}
        all_spikes_dict: dict[str, Tensor] = {}
        channel_names: list[str] = []

        for idx_s, sid in enumerate(subject_ids, start=1):
            rec = load_modma_subject(sid)
            # Drop Cz reference row (row 129) and apply Common Average Reference (CAR)
            eeg_128 = rereference(rec.eeg[:128, :], method="average")
            ch_names = rec.channel_names[:128]
            channel_names = ch_names

            filtered = bandpass_filter(eeg_128, fs=rec.fs, low=0.5, high=45.0, order=4)
            n_samples = filtered.shape[1]
            split_sample = int(round(n_samples * calibration_fraction))
            cal_data = filtered[:, :split_sample]
            eval_data = filtered[:, split_sample:]

            mean = cal_data.mean(axis=-1, keepdims=True)
            std = np.where(cal_data.std(axis=-1, keepdims=True) < 1e-8, 1.0, cal_data.std(axis=-1, keepdims=True))
            cal_win = make_windows((cal_data - mean) / std, fs=rec.fs, window_sec=window_sec)
            eval_win = make_windows((eval_data - mean) / std, fs=rec.fs, window_sec=window_sec)

            limit = calibration_artifact_limit(cal_win, 10.0)
            cal_keep = within_artifact_limit(cal_win, limit)
            eval_keep = within_artifact_limit(eval_win, limit)
            if not cal_keep.any():
                cal_keep[:] = True
            if not eval_keep.any():
                eval_keep[:] = True

            cal_kept = np.asarray(cal_win[cal_keep], dtype=np.float32)
            eval_kept = np.asarray(eval_win[eval_keep], dtype=np.float32)
            cal_sec = cal_kept.shape[0] * (cal_kept.shape[2] / rec.fs)
            profile = compute_threshold_profile(
                cal_kept,
                ch_names,
                subject_id=sid,
                k=k,
                settings=settings,
                calibration_seconds=cal_sec,
                unit="zscore",
            )
            encoder = AdaptiveThresholdEncoder.from_profile(profile, polarity_mode="dual_binary")
            cal_spk = encoder.encode(torch.from_numpy(cal_kept).float())
            eval_spk = encoder.encode(torch.from_numpy(eval_kept).float())
            check_spike_train(cal_spk)
            check_spike_train(eval_spk)

            # Store 256-channel MODMA spikes as uint8 sharing one storage per subject
            # (~1.0 GB instead of ~8.1 GB float32) and cast to float32 per batch.
            n_cal = cal_spk.shape[0]
            all_spk = torch.cat((cal_spk, eval_spk), dim=0).to(torch.uint8)
            diag_target, _ = subject_targets(rec.group, int(rec.phq9 or 0))
            labels[sid] = diag_target
            cal_spikes_dict[sid] = all_spk[:n_cal]
            eval_spikes_dict[sid] = all_spk[n_cal:]
            all_spikes_dict[sid] = all_spk
            del rec, eeg_128, filtered, cal_data, eval_data, cal_win, eval_win, cal_kept, eval_kept, cal_spk, eval_spk
            if idx_s % 8 == 0:
                gc.collect()
    finally:
        modma_data.DATA_ROOT = prev_data_root

    return {
        "subjects": sorted(labels.keys()),
        "labels": labels,
        "cal_spikes": cal_spikes_dict,
        "eval_spikes": eval_spikes_dict,
        "all_spikes": all_spikes_dict,
        "channel_names": tuple(channel_names),
        "spike_channels": 2 * len(channel_names),
        "condition": "resting",
    }


def _save_cache_safely(dataset: Mapping[str, Any], cache_file: Path) -> None:
    """Persist encoded spike dataset unless target cache directory is read-only."""
    try:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dataset, cache_file)
    except OSError as exc:
        print(f"[C2] Skipping cache write to {cache_file} ({exc})")


def load_binary_spike_dataset(
    dataset_name: str,
    *,
    data_dir: Path | None = None,
    cache_dir: Path | None = None,
    k: float = 1.0,
    window_sec: float = 2.0,
    max_subjects: int | None = None,
    cache: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Load cached or raw binary (HC vs MDD) spike dataset by name."""
    name = dataset_name.strip().lower()
    if name == "synthetic":
        return make_synthetic_binary_dataset(seed=seed)

    interim_dir = cache_dir if cache_dir is not None else ((data_dir / "interim") if data_dir is not None else (DATA_ROOT / "interim"))

    cache_names = {
        "mumtaz": f"mumtaz_encoded_EC_k{k}.pt",
        "tdbrain": f"tdbrain_encoded_restEC_k{k}.pt",
        "modma": f"modma_encoded_k{k}.pt",
    }
    if name not in cache_names:
        raise ValueError(f"Unsupported dataset {dataset_name!r}; expected mumtaz, tdbrain, modma, or synthetic")

    cache_file = interim_dir / cache_names[name]
    if max_subjects is None and cache_file.exists():
        return torch.load(cache_file, map_location="cpu", weights_only=False)

    if name == "mumtaz":
        ds = build_mumtaz_dataset(data_dir=data_dir, condition="EC", k=k, window_sec=window_sec)
    elif name == "tdbrain":
        ds = build_tdbrain_dataset(
            data_dir=data_dir, condition="restEC", k=k, window_sec=window_sec, max_subjects=max_subjects
        )
    else:
        ds = _build_modma_binary_dataset(data_dir=data_dir, k=k, window_sec=window_sec, max_subjects=max_subjects)

    if cache and max_subjects is None:
        _save_cache_safely(ds, cache_file)
    gc.collect()
    return ds


def _flatten_subject_windows(
    subject_list: Sequence[str],
    spikes_map: Mapping[str, Tensor],
    labels_map: Mapping[str, int],
) -> tuple[Tensor, Tensor, list[str]]:
    """Concatenate windows across subjects while preserving per-window subject IDs."""
    xs: list[Tensor] = []
    ys: list[int] = []
    window_subjects: list[str] = []
    for sid in subject_list:
        spk = spikes_map[sid]
        xs.append(spk)
        lbl = int(labels_map[sid])
        ys.extend([lbl] * len(spk))
        window_subjects.extend([sid] * len(spk))
    return torch.cat(xs, dim=0), torch.tensor(ys, dtype=torch.long), window_subjects


def _atomic_torch_save(obj: Any, path: Path) -> None:
    """Write checkpoint atomically so disconnects never corrupt existing state."""
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp_path)
    tmp_path.replace(path)


def run_kfold_experiment(
    dataset: Mapping[str, Any],
    cfg: TrainingConfig,
    *,
    dataset_name: str = "custom",
    output_dir: Path | None = None,
    resume: bool = True,
    folds_to_run: Sequence[int] | None = None,
    device: str | torch.device | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run subject-wise stratified K-fold SNN training with per-epoch & per-fold resume."""
    set_seed(cfg.seed)
    dev = resolve_device(device)

    out_root = output_dir or component_output_dir("c2")
    ckpt_dir = out_root / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    selected_folds = {int(f) for f in folds_to_run} if folds_to_run is not None else None

    subjects: list[str] = list(dataset["subjects"])
    labels_map: dict[str, int] = dataset["labels"]
    all_spikes: dict[str, Tensor] = dataset["all_spikes"]
    eval_spikes: dict[str, Tensor] = dataset.get("eval_spikes", all_spikes)
    n_channels = int(dataset.get("spike_channels") or next(iter(all_spikes.values())).shape[-1])

    folds = stratified_subject_kfold(
        subjects,
        [labels_map[s] for s in subjects],
        n_splits=cfg.n_splits,
        n_repeats=1,
        seed=cfg.seed,
    )

    fold_results: list[dict[str, Any]] = []
    best_overall_f1 = -1.0
    best_overall_state: dict[str, Tensor] | None = None

    for fold_info in folds:
        f_idx = int(fold_info["fold"])
        comp_file = ckpt_dir / f"{dataset_name}_{cfg.ablation_mode}_fold_{f_idx}_completed.pt"
        resume_file = ckpt_dir / f"{dataset_name}_{cfg.ablation_mode}_fold_{f_idx}_resume.pt"

        if resume and comp_file.exists():
            saved = torch.load(comp_file, map_location="cpu", weights_only=False)
            fold_results.append(saved["metrics"])
            if verbose:
                m = saved["metrics"]
                print(
                    f"[Fold {f_idx}/{cfg.n_splits}] Resumed completed -> "
                    f"Acc: {m['acc']*100:.2f}% | F1: {m['f1']:.3f}"
                )
            if saved["metrics"]["f1"] > best_overall_f1:
                best_overall_f1 = saved["metrics"]["f1"]
                best_overall_state = saved["model_state_dict"]
            continue

        if selected_folds is not None and f_idx not in selected_folds:
            if verbose:
                print(f"[Fold {f_idx}/{cfg.n_splits}] Deferred (selected folds={sorted(selected_folds)})")
            continue

        if verbose:
            print(f"\n[Fold {f_idx}/{cfg.n_splits}] Mode={cfg.ablation_mode} | Device={dev}")

        x_train, y_train, _ = _flatten_subject_windows(fold_info["train_subject_ids"], all_spikes, labels_map)
        x_test, y_test, test_w_subjs = _flatten_subject_windows(
            fold_info["test_subject_ids"], eval_spikes, labels_map
        )

        backbone = GlobalSNNBackbone(
            n_input_channels=n_channels,
            reservoir_size=cfg.reservoir_size,
            ablation_mode=cfg.ablation_mode,
            spectral_radius=cfg.spectral_radius,
            dt_ms=cfg.dt_ms,
            n_classes=2,
            gamma=cfg.gamma,
            v_th_init=cfg.v_th_init,
            dropout=cfg.dropout,
            beta_ad_min=cfg.beta_ad_min,
        ).to(dev)

        class_weights = compute_class_weights(y_train, n_classes=2) if cfg.class_weighted else None
        optimizer = build_optimizer(backbone, cfg)
        scheduler = (
            torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, cfg.max_epochs))
            if cfg.use_scheduler
            else None
        )

        start_epoch = 1
        stdp_stats: dict[str, float] = {}
        history: list[dict[str, float]] = []
        best_fold_f1 = -1.0
        best_fold_state: dict[str, Tensor] | None = None
        best_fold_metrics: dict[str, Any] = {}
        stale_epochs = 0

        if resume and resume_file.exists():
            ep_ckpt = torch.load(resume_file, map_location="cpu", weights_only=False)
            backbone.load_state_dict({k: v.to(dev) for k, v in ep_ckpt["model_state_dict"].items()})
            optimizer.load_state_dict(ep_ckpt["optimizer_state_dict"])
            if scheduler is not None and ep_ckpt.get("scheduler_state_dict") is not None:
                scheduler.load_state_dict(ep_ckpt["scheduler_state_dict"])
            start_epoch = int(ep_ckpt.get("epoch", 0)) + 1
            stdp_stats = dict(ep_ckpt.get("stdp_stats", {}))
            history = list(ep_ckpt.get("history", []))
            best_fold_f1 = float(ep_ckpt.get("best_fold_f1", -1.0))
            best_fold_state = ep_ckpt.get("best_fold_state")
            best_fold_metrics = dict(ep_ckpt.get("best_fold_metrics", {}))
            if best_fold_metrics:
                best_fold_metrics["history"] = history
            stale_epochs = int(ep_ckpt.get("stale_epochs", 0))
            if verbose:
                print(
                    f"  Resuming Fold {f_idx} from Epoch {start_epoch}/{cfg.max_epochs} "
                    f"(saved best F1={best_fold_f1:.3f})"
                )
        else:
            # Phase 1: Unsupervised STDP pre-training
            stdp_stats = pretrain_stdp_unsupervised(
                backbone,
                x_train,
                epochs=cfg.stdp_pretrain_epochs,
                batch_size=cfg.batch_size,
                device=dev,
            )

        for epoch in range(start_epoch, cfg.max_epochs + 1):
            train_stats = train_one_epoch(
                backbone, optimizer, x_train, y_train, cfg, dev, class_weights=class_weights
            )
            if scheduler is not None:
                scheduler.step()
            val_metrics = evaluate_backbone(
                backbone,
                x_test,
                y_test,
                batch_size=cfg.batch_size,
                subject_ids=test_w_subjs,
                device=dev,
            )
            history.append(
                {
                    "epoch": epoch,
                    **train_stats,
                    "val_acc": val_metrics["acc"],
                    "val_f1": val_metrics["f1"],
                    "val_sparsity": val_metrics["sparsity"],
                    "val_rate_hz": val_metrics["mean_rate_hz"],
                    "val_subject_acc": val_metrics.get("subject_acc", val_metrics["acc"]),
                }
            )
            if verbose:
                print(
                    f"  Epoch {epoch:2d}/{cfg.max_epochs} | Loss: {train_stats['train_loss']:.4f} | "
                    f"Val Acc: {val_metrics['acc']*100:.2f}% | Val F1: {val_metrics['f1']:.3f} | "
                    f"Rate: {val_metrics['mean_rate_hz']:.1f} Hz | Sparsity: {val_metrics['sparsity']*100:.1f}%"
                )
            if val_metrics["f1"] > best_fold_f1 or best_fold_state is None:
                best_fold_f1 = val_metrics["f1"]
                best_fold_state = {k: v.detach().cpu().clone() for k, v in backbone.state_dict().items()}
                best_fold_metrics = {**val_metrics, "best_epoch": epoch, **stdp_stats, "history": history}
                stale_epochs = 0
            else:
                stale_epochs += 1

            _atomic_torch_save(
                {
                    "fold": f_idx,
                    "epoch": epoch,
                    "model_state_dict": {k: v.detach().cpu() for k, v in backbone.state_dict().items()},
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
                    "stdp_stats": stdp_stats,
                    "history": history,
                    "best_fold_f1": best_fold_f1,
                    "best_fold_state": best_fold_state,
                    "best_fold_metrics": best_fold_metrics,
                    "stale_epochs": stale_epochs,
                },
                resume_file,
            )

            if cfg.early_stopping_patience > 0 and stale_epochs >= cfg.early_stopping_patience:
                if verbose:
                    print(f"  Early stopping at epoch {epoch} (best F1={best_fold_f1:.3f})")
                break

        if best_fold_state is not None:
            backbone.load_state_dict({k: v.to(dev) for k, v in best_fold_state.items()})
            edge_stats = profile_edge_efficiency(
                backbone,
                x_test[:1],
                n_runs=3,
                synops_per_window=best_fold_metrics.get("synops"),
            )
            best_fold_metrics.update(edge_stats)
            backbone.to(dev)

        fold_metrics = best_fold_metrics
        fold_metrics["fold"] = f_idx
        fold_results.append(fold_metrics)

        if best_fold_state is not None:
            _atomic_torch_save(
                {"fold": f_idx, "model_state_dict": best_fold_state, "metrics": fold_metrics},
                comp_file,
            )
            if resume_file.exists():
                resume_file.unlink()
            if best_fold_f1 > best_overall_f1:
                best_overall_f1 = best_fold_f1
                best_overall_state = best_fold_state

        del x_train, y_train, x_test, y_test, backbone, optimizer, scheduler
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    summary_keys = (
        "acc",
        "f1",
        "sensitivity",
        "specificity",
        "sparsity",
        "synops",
        "mean_rate_hz",
        "subject_acc",
        "subject_f1",
        "latency_ms",
        "energy_savings_vs_ann",
    )
    aggregate: dict[str, dict[str, float]] = {}
    for key in summary_keys:
        vals = [float(f[key]) for f in fold_results if key in f and math.isfinite(f[key])]
        if vals:
            aggregate[key] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
            }

    best_ckpt_path = ckpt_dir / f"global_backbone_{dataset_name}_{cfg.ablation_mode}_best.pt"
    if best_overall_state is not None:
        _atomic_torch_save(
            {
                "dataset": dataset_name,
                "ablation_mode": cfg.ablation_mode,
                "n_input_channels": n_channels,
                "reservoir_size": cfg.reservoir_size,
                "n_classes": 2,
                "config": asdict(cfg),
                "aggregate": aggregate,
                "model_state_dict": best_overall_state,
            },
            best_ckpt_path,
        )

    is_complete = len(fold_results) == cfg.n_splits
    report = {
        "dataset": dataset_name,
        "ablation_mode": cfg.ablation_mode,
        "n_input_channels": n_channels,
        "n_subjects": len(subjects),
        "n_classes": 2,
        "completed_folds": [int(f["fold"]) for f in fold_results],
        "is_complete": is_complete,
        "config": asdict(cfg),
        "aggregate": aggregate,
        "folds": fold_results,
        "best_checkpoint": str(best_ckpt_path),
    }

    report_name = (
        f"metrics_{dataset_name}_{cfg.ablation_mode}.json"
        if is_complete
        else f"metrics_{dataset_name}_{cfg.ablation_mode}_partial.json"
    )
    report_path = out_root / report_name
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    if is_complete:
        partial_path = out_root / f"metrics_{dataset_name}_{cfg.ablation_mode}_partial.json"
        if partial_path.exists():
            partial_path.unlink()
    elif verbose:
        print(
            f"[C2] Saved partial progress ({len(fold_results)}/{cfg.n_splits} folds) -> {report_path}. "
            "Run remaining folds later to finalize the full metrics JSON."
        )

    return report
