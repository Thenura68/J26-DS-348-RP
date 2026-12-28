"""Feature health checks for backbone features (Milestone 3).

Lesson from Milestone 2: the adapter could not learn from a backbone whose features were dense,
nearly constant values (~0.5): the variation between windows was about 10× smaller than the fixed
differences between neurons, and half the hidden neurons never fired. So before training the
adapter on any backbone we measure whether its features are "healthy":

- not silent:     most neurons fire somewhere in the data;
- not saturated:  no neuron fires on (almost) every step;
- not flat:       a neuron's activity changes from window to window;
- not duplicated: neurons do not all carry the same signal;
- informative:    a simple linear model can read the class from them (linear probe).

``feature_health`` never looks at labels. ``linear_probe`` uses labels ONLY to measure how much
class information the features carry; it is an evaluation tool and is never called by
``stdp_fit``. Works for any [N, T, D] tensor, so the raw input spikes, the toy backbone and the
fallback backbone are all measured the same way.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable

import numpy as np
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch import Tensor

from ..evaluation.metrics import classification_metrics

DUPLICATE_CORR = 0.95  # two neurons whose per-window rates correlate above this are near-duplicates


@torch.no_grad()
def feature_health(features: Tensor, duplicate_corr: float = DUPLICATE_CORR) -> dict:
    """features [N, T', D] (N windows) → dict of plain numbers. No labels involved.

    rate            per neuron: mean value per time step over all windows (spikes: firing rate)
    silent_fraction neurons with rate 0 on these windows
    rate_mean/min/max   over neurons
    spikes_per_step mean number of active features per step (≤ k for the k-WTA backbone)
    varying_fraction    neurons whose per-window rate is not the same in every window
    window_variation    mean over neurons of the between-window std of the rate
    neuron_offset       std over neurons of the mean rate (fixed differences between neurons)
    variation_ratio     window_variation / neuron_offset — the M2 diagnosis: the failed first toy
                        backbone had window variation ~10× smaller than the neuron offsets
    duplicate_fraction  varying neurons whose per-window rates correlate > ``duplicate_corr`` with
                        at least one other neuron
    corr_max            the highest correlation between any two neurons (how close to a duplicate)
    """
    if features.ndim != 3 or features.shape[0] < 2 or features.shape[1] < 1:
        raise ValueError(f"need features [N ≥ 2, T' ≥ 1, D], got {tuple(features.shape)}")
    window_rate = features.double().mean(dim=1)  # [N, D]
    rate = window_rate.mean(dim=0)  # [D]
    spread = window_rate.std(dim=0, unbiased=False)  # [D]
    varying = spread > 0

    # Pearson correlation between the per-window rates of the varying neurons.
    z = (window_rate[:, varying] - window_rate[:, varying].mean(dim=0)) / spread[varying]
    corr = z.T @ z / window_rate.shape[0]  # [D_var, D_var]
    corr.fill_diagonal_(0.0)
    has_duplicate = (corr > duplicate_corr).any(dim=1)

    neuron_offset = float(rate.std(unbiased=False))
    window_variation = float(spread.mean())
    return {
        "n_windows": int(features.shape[0]),
        "n_features": int(features.shape[2]),
        "silent_fraction": float((rate == 0).double().mean()),
        "rate_mean": float(rate.mean()),
        "rate_min": float(rate.min()),
        "rate_max": float(rate.max()),
        "spikes_per_step": float(features.double().sum(dim=2).mean()),
        "varying_fraction": float(varying.double().mean()),
        "window_variation": window_variation,
        "neuron_offset": neuron_offset,
        "variation_ratio": window_variation / neuron_offset if neuron_offset > 0 else float("inf"),
        "duplicate_fraction": float(has_duplicate.sum()) / features.shape[2],
        "corr_max": float(corr.max()) if corr.numel() else float("nan"),
    }


def linear_probe(
    train_features: Tensor, train_labels: Tensor, test_features: Tensor, test_labels: Tensor
) -> dict:
    """How much class information is linearly readable from the features? (evaluation only)

    Each window becomes one vector: its feature sum over time [N, D] (spike counts for spikes).
    Standardised with TRAINING statistics, then a multinomial logistic regression (scikit-learn,
    lbfgs, deterministic) is fitted on the training windows and scored on the test windows. With
    the subject-wise split the test windows come from unseen subjects, so this is the same kind of
    generalisation the adapter needs. A probe is a yardstick, not the model: it shows whether a
    weak adapter result is the backbone's fault (no information) or the adapter's (cannot use it).

    Returns: train_accuracy, accuracy, macro_f1, confusion_matrix, n (test set).
    """
    x_train = train_features.double().sum(dim=1).numpy()
    x_test = test_features.double().sum(dim=1).numpy()
    y_train = np.asarray(train_labels)
    predict = _fit_probe(x_train, y_train)
    metrics = classification_metrics(np.asarray(test_labels), predict(x_test))
    metrics["train_accuracy"] = float((predict(x_train) == y_train).mean())
    return metrics


def _fit_probe(x: np.ndarray, y: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    """Standardise with the fit rows' statistics, fit logistic regression → predict function."""
    scaler = StandardScaler().fit(x)
    clf = LogisticRegression(max_iter=5000)
    with warnings.catch_warnings():
        # A not fully converged probe is still a valid (slightly conservative) yardstick.
        warnings.simplefilter("ignore", ConvergenceWarning)
        clf.fit(scaler.transform(x), y)
    return lambda z: clf.predict(scaler.transform(z))


def subject_probe(features: Tensor, subject_ids: Tensor) -> dict:
    """Can a linear model tell WHICH SUBJECT a window comes from? (evaluation only, no class labels)

    Unsupervised STDP learns the strongest patterns in its input. In the synthetic data every
    subject has its own channel gains, so the features may describe the subject more than the
    class; that is the risk this measures. Within every subject the windows are split
    chronologically (first half → fit, second half → score), so each subject is seen in both parts.
    Compare ``accuracy`` with ``chance`` (1 / number of subjects) and with the class probe: high
    subject accuracy alone is not bad (the input itself carries it), but if the backbone carries
    much more subject than class information, the adapter has to work harder to generalise.

    features [N, T', D], subject_ids [N] (windows of a subject in recording order, as stored by
    ``make_synthetic_dataset``) → accuracy, chance, n_subjects.
    """
    ids = np.asarray(subject_ids)
    counts = features.double().sum(dim=1).numpy()
    fit_rows, score_rows = [], []
    for s in np.unique(ids):
        rows = np.flatnonzero(ids == s)  # already chronological
        half = len(rows) // 2
        if half == 0:
            raise ValueError(f"subject {s} has fewer than 2 windows")
        fit_rows.extend(rows[:half])
        score_rows.extend(rows[half:])
    pred = _fit_probe(counts[fit_rows], ids[fit_rows])(counts[score_rows])
    n_subjects = len(np.unique(ids))
    return {
        "accuracy": float((pred == ids[score_rows]).mean()),
        "chance": 1.0 / n_subjects,
        "n_subjects": n_subjects,
    }
