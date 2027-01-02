"""Fallback STDP + SNN feature backbone (Milestone 3).

Why it exists: the panel asked C3 to "get rid of dependency" on Component 2. This is C3's own
unsupervised spiking feature extractor. It implements the same ``FeatureBackbone`` contract as C2's
``GlobalSNNBackbone`` ([B, T, C_spk] spikes → [B, T', 256] float32 features), so
``PersonalSNNAdapter`` runs on it with no code change. It is NOT a runtime switch: the backbone is
chosen once when the pipeline is built (``backbone_source`` in configs/c3_adapter.yaml).

Structure (sizes from configs/c3_adapter.yaml → fallback_backbone):
    spikes [B, T, C_spk]
      → W  (256 × C_spk, every weight in [0, w_max])  → input current I[t] = W x[t]
      → 256 excitatory LIF neurons, per-neuron threshold V_th
      → hard k-winners-take-all: at most k = 16 neurons spike per time step
      → output spikes [B, T, 256] in {0, 1}   (T' = T)

LIF update per step (subtract reset, as in ToyBackbone and the adapter):
    U[t] = β · U[t-1] + I[t]
    S[t] = kWTA(U[t] − V_th)          the k largest positive margins spike, the rest stay silent
    U[t] ← U[t] − S[t] · V_th
U is a state, reset to zero for every window (no memory between windows, batches or subjects).

Learning (``stdp_fit``): unsupervised, NO labels anywhere, all under ``torch.no_grad()``.
    pre trace   x̄[t] = λ_pre  · x̄[t-1] + x[t]
    post trace  ȳ[t] = λ_post · ȳ[t-1] + S[t]
    ΔW = a_plus · S[t]ᵀ x̄[t]  −  a_minus · ȳ[t]ᵀ x[t]      (averaged over the windows of a batch)
         ^ LTP: when a neuron spikes,      ^ LTD: when an input spikes, depress the synapses of
           potentiate its recently active    neurons that fired recently (post-before-pre)
           inputs (pre-before-post)
    then W is clipped to [0, w_max] and each neuron's weights are rescaled to a fixed sum.
    After every batch, intrinsic plasticity moves each V_th towards the target firing rate.
After fitting, call ``freeze()`` (inherited). ``extract()`` has no learning path at all: it never
changes the weights or thresholds, and the same spikes always give the same features.

Units (M3 decision e): one time step = ``dt_ms`` = 4 ms = one EEG sample at 250 Hz (as in C2).
Time constants are given in ms and turned into per-step decay factors exp(−dt / τ).
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from ..common.contracts import FEATURE_DIM, ContractError, FeatureBackbone, check_spike_train


class STDPFallbackBackbone(FeatureBackbone):
    """Unsupervised STDP + LIF feature backbone: spikes [B, T, C_spk] → spikes [B, T, 256].

    Learned values (both ``nn.Parameter`` with ``requires_grad=False``: they are learned by STDP and
    intrinsic plasticity, never by gradients, and ``count_parameters`` counts them honestly):
      ``weight``    [256, C_spk]  input weights, each in [0, w_max], each row summing to
                                  weight_mean · C_spk (see ``_normalise_weights``)
      ``threshold`` [256]         per-neuron V_th, ≥ threshold_min
    Everything else (β, trace decays, k, rates) is a hyper-parameter from the config.
    """

    def __init__(
        self,
        n_input_channels: int,
        out_features: int = FEATURE_DIM,
        *,
        dt_ms: float = 4.0,
        tau_mem_ms: float = 40.0,
        tau_pre_ms: float = 20.0,
        tau_post_ms: float = 20.0,
        a_plus: float = 0.01,
        a_minus: float = 0.012,
        w_max: float = 1.0,
        weight_mean: float = 0.2,
        k_winners: int = 16,
        target_rate: float | None = None,
        ip_rate: float = 1.0,
        threshold_init: float = 1.0,
        threshold_min: float = 0.1,
        seed: int = 0,
    ):
        super().__init__()
        # The interface contract fixes the output size; failing here is clearer than a
        # ContractError on the first forward pass (same rule as PersonalSNNAdapter).
        if out_features != FEATURE_DIM:
            raise ValueError(
                f"out_features must be {FEATURE_DIM} (interface contract), got {out_features}"
            )
        if n_input_channels < 1:
            raise ValueError(f"n_input_channels must be ≥ 1, got {n_input_channels}")
        if not 1 <= k_winners <= out_features:
            raise ValueError(f"k_winners must be in [1, {out_features}], got {k_winners}")
        if min(dt_ms, tau_mem_ms, tau_pre_ms, tau_post_ms) <= 0:
            raise ValueError("dt_ms and all time constants must be > 0")
        if not 0.0 < weight_mean <= w_max:
            raise ValueError(f"weight_mean must be in (0, w_max={w_max}], got {weight_mean}")
        if not 0.0 < threshold_min <= threshold_init:
            raise ValueError(
                f"threshold_min must be in (0, threshold_init={threshold_init}], "
                f"got {threshold_min}"
            )
        target_rate = k_winners / out_features if target_rate is None else target_rate
        if not 0.0 < target_rate < 1.0:
            raise ValueError(f"target_rate must be in (0, 1), got {target_rate}")

        self.n_input_channels = n_input_channels
        self.out_features = out_features
        self.k_winners = k_winners
        self.seed = seed
        # Decay per step from the time constants (decision e). With dt 4 ms: β = 0.905 (τ 40 ms),
        # trace decay 0.819 (τ 20 ms, i.e. about 5 steps).
        self.beta = math.exp(-dt_ms / tau_mem_ms)
        self.decay_pre = math.exp(-dt_ms / tau_pre_ms)
        self.decay_post = math.exp(-dt_ms / tau_post_ms)
        self.a_plus = a_plus
        self.a_minus = a_minus
        self.w_max = w_max
        # L1 normalisation target: every neuron gets the same total input weight, so no neuron can
        # win the k-WTA just by having bigger weights overall; it wins by matching the input
        # pattern.
        # Scaling with C_spk keeps the mean drive per input channel the same for any montage.
        self.weight_sum = weight_mean * n_input_channels
        self.target_rate = target_rate
        self.ip_rate = ip_rate
        self.threshold_min = threshold_min

        self.weight = nn.Parameter(torch.empty(out_features, n_input_channels), requires_grad=False)
        self.threshold = nn.Parameter(
            torch.full((out_features,), float(threshold_init)), requires_grad=False
        )
        # Own generator, like ToyBackbone: the weights depend only on ``seed``, never on (or
        # disturbing) the global RNG that seeds the adapter.
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            self.weight.copy_(w_max * torch.rand(out_features, n_input_channels, generator=g))
            self._normalise_weights()

        self.fitted = False
        self.fit_history: list[dict] = []

    @classmethod
    def from_config(
        cls, config: dict, n_input_channels: int, seed: int | None = None
    ) -> "STDPFallbackBackbone":
        """Build from ``load_config("c3_adapter")`` (``fallback_backbone`` section).

        ``seed`` overrides ``fallback_backbone.seed`` (the scripts pass the data seed, as they do
        for ToyBackbone, so both backbones are seeded the same way in the comparison).
        """
        fb = config["fallback_backbone"]
        stdp, neuron = fb["stdp"], fb["neuron"]
        return cls(
            n_input_channels,
            out_features=fb["out_features"],
            dt_ms=neuron["dt_ms"],
            tau_mem_ms=neuron["tau_mem_ms"],
            tau_pre_ms=stdp["tau_pre_ms"],
            tau_post_ms=stdp["tau_post_ms"],
            a_plus=stdp["a_plus"],
            a_minus=stdp["a_minus"],
            w_max=stdp["w_max"],
            weight_mean=stdp["weight_mean"],
            k_winners=fb["inhibition"]["k_winners"],
            target_rate=fb["homeostasis"]["target_rate"],
            ip_rate=fb["homeostasis"]["ip_rate"],
            threshold_init=neuron["threshold_init"],
            threshold_min=neuron["threshold_min"],
            seed=fb["seed"] if seed is None else seed,
        )

    # -----------------------------------------------------------------------------------------
    # Unsupervised fitting
    # -----------------------------------------------------------------------------------------
    @torch.no_grad()
    def stdp_fit(
        self, spikes: Tensor, epochs: int = 1, batch_size: int = 32
    ) -> "STDPFallbackBackbone":
        """Unsupervised STDP on spike trains [N, T, C_spk]. Deliberately has NO labels argument.

        Give it the TRAINING subjects' windows only (``experiment.build_backbone`` does this). Even
        though STDP never sees a label, fitting on test subjects would let the features adapt to
        them, which is a form of leakage.

        Per epoch: shuffle the windows (own generator, so the order depends only on ``seed``), then
        for each batch run the LIF + k-WTA dynamics with STDP on, followed by one intrinsic-
        plasticity step on the thresholds. Appends one summary dict per epoch to ``fit_history``.
        Returns ``self``.
        """
        check_spike_train(spikes, n_channels=self.n_input_channels)
        self._check_can_fit(epochs, batch_size)
        n_windows, n_steps, _ = spikes.shape
        return self._fit_loop(n_windows, n_steps, lambda idx: spikes[idx], epochs, batch_size)

    @torch.no_grad()
    def stdp_fit_store(
        self, store, epochs: int = 1, batch_size: int = 32
    ) -> "STDPFallbackBackbone":
        """``stdp_fit`` on a compact window store (C1→C3 decision a). Deliberately NO labels.

        ``store`` is a ``real_data.SpikeWindowStore``: windows kept as uint8 [N, T, C_spk] (4×
        smaller than float32; one fold's training subjects are ≈ 0.8 GB instead of ≈ 3.1 GB) and
        turned into float32 one batch at a time by ``store.batch(idx)``. Everything else is the
        same loop as ``stdp_fit`` (same shuffle generator, same batches, same updates), so on the
        same windows both give bit-identical weights, thresholds and ``fit_history`` (tested).
        The store's spikes were checked against the contract when each subject was loaded.
        """
        if store.n_channels != self.n_input_channels:
            raise ContractError(
                f"spike_train: backbone built for {self.n_input_channels} channels, "
                f"store has {store.n_channels}"
            )
        if store.n_windows < 1 or store.n_steps < 1:
            raise ValueError(f"empty store: {store.n_windows} windows of {store.n_steps} steps")
        self._check_can_fit(epochs, batch_size)
        return self._fit_loop(store.n_windows, store.n_steps, store.batch, epochs, batch_size)

    def _check_can_fit(self, epochs: int, batch_size: int) -> None:
        if not self.training:
            # freeze() puts the module in eval mode. Refusing here makes "fit, then freeze" the
            # only possible order, so frozen weights can never be changed by accident.
            raise RuntimeError(
                "stdp_fit called on a frozen (eval-mode) backbone; fit before freeze()"
            )
        if epochs < 1 or batch_size < 1:
            raise ValueError("epochs and batch_size must be ≥ 1")

    def _fit_loop(
        self, n_windows: int, n_steps: int, get_batch, epochs: int, batch_size: int
    ) -> "STDPFallbackBackbone":
        """The STDP epochs shared by ``stdp_fit`` and ``stdp_fit_store``.

        ``get_batch(idx)`` returns the float32 spikes [len(idx), T, C_spk] of the windows ``idx``;
        it is the only thing that differs between a tensor and a store, so both fits are identical.
        """
        shuffle_gen = torch.Generator().manual_seed(self.seed)
        for epoch in range(1, epochs + 1):
            weight_before = self.weight.detach().clone()
            spike_total = torch.zeros(self.out_features)
            order = torch.randperm(n_windows, generator=shuffle_gen)
            for start in range(0, n_windows, batch_size):
                out = self._simulate(get_batch(order[start : start + batch_size]), learn=True)
                self._intrinsic_plasticity(out.mean(dim=(0, 1)))
                spike_total += out.sum(dim=(0, 1))

            rate = spike_total / (n_windows * n_steps)
            self.fit_history.append({
                "epoch": epoch,
                # Relative change of W over the epoch: shows whether STDP has settled.
                "weight_change": float((self.weight - weight_before).norm() / weight_before.norm()),
                "silent_fraction": float((rate == 0).float().mean()),
                "rate_max": float(rate.max()),
                "threshold_min": float(self.threshold.min()),
                "threshold_max": float(self.threshold.max()),
            })
        self.fitted = True
        return self

    def _intrinsic_plasticity(self, rate: Tensor) -> None:
        """Move each V_th towards the target rate (M3 decision c). rate [256] = spikes per step.

        Firing above target → V_th rises (fires less); below → V_th falls (fires more). This is
        what stops a neuron from dying (never winning the k-WTA) or dominating (winning every step).
        The floor keeps V_th > 0 for the same reason as in the adapter: V_th ≤ 0 would make a
        neuron fire on every step and carry no information.
        """
        self.threshold.add_(self.ip_rate * (rate - self.target_rate))
        self.threshold.clamp_(min=self.threshold_min)

    def _normalise_weights(self) -> None:
        """Hard bounds [0, w_max], then rescale every row (neuron) to sum to ``weight_sum``.

        Additive STDP alone is unstable: weights drift to the bounds and the most active neuron's
        weights keep growing. Fixing each neuron's total turns LTP on some inputs into a relative
        loss on the others (competition between synapses), so every neuron ends up preferring a
        subset of channels. The final clip only binds if a row is so concentrated that one weight
        would exceed w_max; that row then sums to slightly less than ``weight_sum``.
        """
        w = self.weight
        w.clamp_(0.0, self.w_max)
        w.mul_(self.weight_sum / w.sum(dim=1, keepdim=True).clamp_min(1e-12))
        w.clamp_(max=self.w_max)

    # -----------------------------------------------------------------------------------------
    # Feature extraction
    # -----------------------------------------------------------------------------------------
    @torch.no_grad()
    def extract(self, spikes: Tensor) -> Tensor:
        """spikes [B, T, C_spk] → binary output spikes [B, T, 256] float32 (M3 decision d).

        Deterministic, and never changes any weight or threshold (no learning path). Binary spikes
        keep the backbone event-driven and make it a like-for-like swap for ToyBackbone; the
        adapter's own LIF layer integrates them over time.
        """
        return self._simulate(spikes, learn=False)

    def _simulate(self, spikes: Tensor, learn: bool) -> Tensor:
        """Run the LIF + k-WTA layer over time; with ``learn=True`` also apply STDP every step.

        spikes [B, T, C_spk] → output spikes [B, T, 256]. One loop shared by ``stdp_fit`` and
        ``extract``, so the features the adapter sees come from exactly the learned dynamics.
        """
        batch, n_steps, n_channels = spikes.shape
        if n_channels != self.n_input_channels:
            raise ContractError(
                f"spike_train: backbone built for {self.n_input_channels} channels, "
                f"got {n_channels}"
            )
        if n_steps == 0:
            raise ContractError("spike_train: need at least one time step (T ≥ 1)")

        x = spikes.transpose(0, 1)  # time-first [T, B, C] inside the module; boundaries batch-first
        if not learn:
            # Weights are fixed: the input current for all steps is one matmul (as in the adapter).
            current = x @ self.weight.T  # [T, B, 256]
        else:
            pre_trace = spikes.new_zeros(batch, n_channels)
            post_trace = spikes.new_zeros(batch, self.out_features)
        mem = spikes.new_zeros(batch, self.out_features)

        out = []
        for t in range(n_steps):
            # During learning W changes every step, so the current must use the latest W.
            mem = self.beta * mem + (x[t] @ self.weight.T if learn else current[t])
            spk = self._k_winners(mem - self.threshold)
            mem = mem - spk * self.threshold  # subtract reset
            if learn:
                pre_trace = self.decay_pre * pre_trace + x[t]
                post_trace = self.decay_post * post_trace + spk
                # LTP when the neuron spikes (pre-before-post), LTD when an input spikes
                # (post-before-pre). Averaging over the batch makes a_plus / a_minus mean the
                # same for any batch size, as if each window had been presented on its own.
                delta = self.a_plus * spk.T @ pre_trace - self.a_minus * post_trace.T @ x[t]
                self.weight.add_(delta / batch)
                self._normalise_weights()
            out.append(spk)
        return torch.stack(out, dim=1)  # back to batch-first [B, T, 256]

    def _k_winners(self, margin: Tensor) -> Tensor:
        """Hard k-winners-take-all (M3 decision a). margin [B, 256] = U − V_th → spikes [B, 256].

        Only neurons above threshold (margin > 0) can spike, and of those only the k with the
        largest margin do. Because only spiking neurons get LTP, two neurons cannot keep learning
        the same pattern: the one that matches better wins and the other must find another pattern.
        A stable sort makes ties go to the lowest index, so the rule is deterministic (same
        convention as ``decide`` in adapter.py).
        """
        top, idx = torch.sort(margin, dim=1, descending=True, stable=True)
        top, idx = top[:, : self.k_winners], idx[:, : self.k_winners]
        return torch.zeros_like(margin).scatter_(1, idx, (top > 0).to(margin.dtype))
