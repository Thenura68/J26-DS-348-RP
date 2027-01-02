"""Component 3 — Personalized SNN Adapter Classification Layer + Fallback Backbone.
Owner: Jayarathna P.D.T.M (IT23241596).

Core:     PersonalSNNAdapter   features [B, T', 256] → severity spike counts [B, 3]
Fallback: STDPFallbackBackbone spikes [B, T, C_spk] → features [B, T', 256]
          (same FeatureBackbone contract as C2, so the adapter runs without C2)
Real data: RealSpikeData / Fold / SpikeWindowStore over C1's spike exports (C1 → C3 integration)
"""

from .adapter import PersonalSNNAdapter, decide
from .experiment import (
    build_backbone,
    extract_features,
    fit_fallback_on_store,
    make_toy_split,
    run_real_smoke,
    run_toy_experiment,
    select_smoke_subjects,
)
from .fallback_backbone import STDPFallbackBackbone
from .feature_health import feature_health, linear_probe, subject_probe
from .real_data import Fold, HeldOutSubject, RealSpikeData, SpikeWindowStore
from .synthetic import (
    SyntheticDataset,
    ToyBackbone,
    make_synthetic_dataset,
    subject_train_test_split,
)
from .training import build_optimizer, evaluate, make_loss, train_adapter

__all__ = [
    "Fold",
    "HeldOutSubject",
    "PersonalSNNAdapter",
    "RealSpikeData",
    "STDPFallbackBackbone",
    "SpikeWindowStore",
    "SyntheticDataset",
    "ToyBackbone",
    "build_backbone",
    "build_optimizer",
    "decide",
    "evaluate",
    "extract_features",
    "feature_health",
    "fit_fallback_on_store",
    "linear_probe",
    "make_loss",
    "make_synthetic_dataset",
    "make_toy_split",
    "run_real_smoke",
    "run_toy_experiment",
    "select_smoke_subjects",
    "subject_probe",
    "subject_train_test_split",
    "train_adapter",
]
