from __future__ import annotations

import math
from typing import Any, Mapping

import torch
import torch.nn as nn
from torch import Tensor

from snn_depression.c2_global_snn.neurons import (
    ALIFNeuron,
    HomeostaticIntrinsicPlasticity,
    LIFNeuron,
    superspike,
)
from snn_depression.c2_global_snn.stdp import STDPLayer
from snn_depression.common.contracts import FEATURE_DIM, FeatureBackbone, check_features, check_spike_train


class GlobalSNNBackbone(FeatureBackbone):
    def __init__(
        self,
        n_input_channels: int,
        reservoir_size: int = 256,
        neuron_type: str = "alif",  
        use_ip: bool = True,
        use_stdp: bool = True,
        spectral_radius: float = 0.95,
        dt_ms: float = 4.0,  
        n_classes: int = 2,
        gamma: float = 10.0,
        v_th_init: float = 0.5,
        dropout: float = 0.30,
        beta_ad_min: float = 0.10,
        ablation_mode: str | None = None,
    ):
        super().__init__()
        self.n_input_channels = int(n_input_channels)
        self.reservoir_size = int(reservoir_size)
        self.neuron_type = str(neuron_type).lower()
        self.use_ip = bool(use_ip)
        self.use_stdp = bool(use_stdp)
        self.n_classes = int(n_classes)
        self.dt_ms = float(dt_ms)
        self.gamma = float(gamma)
        self.v_th_init = float(v_th_init)
        self.dropout = float(dropout)
        self.beta_ad_min = float(beta_ad_min)
        self.spectral_radius = float(spectral_radius)

        # Apply ablation settings
        if ablation_mode is not None:
            self._apply_ablation_mode(ablation_mode)

        # Input Projection Layer 
        self.input_proj = nn.Linear(self.n_input_channels, self.reservoir_size)

        # Recurrent Reservoir Weights W_rec [reservoir_size, reservoir_size]
        rec_weights = torch.empty(self.reservoir_size, self.reservoir_size).normal_(0.0, 1.0 / math.sqrt(self.reservoir_size))
        rec_weights.fill_diagonal_(0.0)
        self.w_rec = nn.Parameter(rec_weights)
        self._rescale_recurrent_weights(exact=True)

        # Reservoir Neurons 
        if self.neuron_type == "alif":
            self.reservoir_neuron = ALIFNeuron(
                size=self.reservoir_size,
                beta_init=0.9,
                v_th_init=self.v_th_init,
                tau_ad_ms=500.0,
                dt_ms=self.dt_ms,
                beta_ad_init=0.5,
                gamma=self.gamma,
            )
        else:
            self.reservoir_neuron = LIFNeuron(
                size=self.reservoir_size,
                beta_init=0.9,
                v_th_init=self.v_th_init,
                gamma=self.gamma,
            )

        # Homeostatic Intrinsic Plasticity 
        self.ip = HomeostaticIntrinsicPlasticity(
            target_hz_min=10.0,
            target_hz_max=35.0,
            eta_ip=0.005,
        )

        # Unsupervised STDP Layer 
        if self.use_stdp:
            self.stdp_layer = STDPLayer(
                in_features=self.reservoir_size,
                out_features=self.reservoir_size,
                dt_ms=self.dt_ms,
            )
        else:
            self.stdp_layer = None

        # Feature Readout Projection -> FEATURE_DIM (256) for Adaptation layer
        self.feature_proj = nn.Linear(self.reservoir_size, FEATURE_DIM)
        self.feature_dropout = nn.Dropout(p=self.dropout)

        # Supervised Readout Classification Head 
        self.classifier = nn.Linear(FEATURE_DIM, self.n_classes)
        self.readout_lif = LIFNeuron(
            size=self.n_classes,
            beta_init=0.9,
            v_th_init=1.0,
            learn_beta=True,
            learn_threshold=True,
            gamma=self.gamma,
        )

    def _apply_ablation_mode(self, mode: str) -> None:
        mode = mode.lower()
        if mode == "reservoir_lif":
            self.neuron_type = "lif"
            self.use_stdp = False
            self.use_ip = False
        elif mode == "reservoir_alif":
            self.neuron_type = "alif"
            self.use_stdp = False
            self.use_ip = False
        elif mode == "reservoir_alif_stdp":
            self.neuron_type = "alif"
            self.use_stdp = True
            self.use_ip = False
        elif mode == "full_engine":
            self.neuron_type = "alif"
            self.use_stdp = True
            self.use_ip = True
        else:
            raise ValueError(f"Unknown ablation mode: {mode}")

    @classmethod
    def from_config(cls, config: Mapping[str, Any], n_input_channels: int) -> GlobalSNNBackbone:
        # Instantiate backbone from configs
        b_cfg = config.get("backbone", {})
        ip_cfg = b_cfg.get("intrinsic_plasticity", True)
        stdp_cfg = b_cfg.get("stdp", True)
        backbone = cls(
            n_input_channels=n_input_channels,
            reservoir_size=int(b_cfg.get("reservoir_size") or 128),
            neuron_type=b_cfg.get("neuron", "alif"),
            use_ip=ip_cfg.get("enabled", True) if isinstance(ip_cfg, dict) else bool(ip_cfg),
            use_stdp=stdp_cfg.get("enabled", True) if isinstance(stdp_cfg, dict) else bool(stdp_cfg),
            spectral_radius=float(b_cfg.get("spectral_radius", 0.95)),
            dt_ms=float(b_cfg.get("dt_ms", 4.0)),
            n_classes=int(b_cfg.get("n_classes", 2)),
            gamma=float(b_cfg.get("gamma", 10.0)),
            v_th_init=float(b_cfg.get("v_th_init", 0.5)),
            dropout=float(b_cfg.get("dropout", 0.30)),
            beta_ad_min=float(b_cfg.get("beta_ad_min", 0.10)),
            ablation_mode=b_cfg.get("ablation_mode"),
        )
        if isinstance(ip_cfg, dict):
            backbone.ip = HomeostaticIntrinsicPlasticity(
                target_hz_min=float(ip_cfg.get("target_hz_min", 10.0)),
                target_hz_max=float(ip_cfg.get("target_hz_max", 35.0)),
                eta_ip=float(ip_cfg.get("eta_ip", 0.005)),
            )
        if isinstance(stdp_cfg, dict) and backbone.stdp_layer is not None:
            backbone.stdp_layer = STDPLayer(
                in_features=backbone.reservoir_size,
                out_features=backbone.reservoir_size,
                tau_pre_ms=float(stdp_cfg.get("tau_pre_ms", 20.0)),
                tau_post_ms=float(stdp_cfg.get("tau_post_ms", 20.0)),
                dt_ms=backbone.dt_ms,
                a_plus=float(stdp_cfg.get("a_plus", 0.01)),
                a_minus=float(stdp_cfg.get("a_minus", 0.012)),
                lr_stdp=float(stdp_cfg.get("lr_stdp", 0.005)),
                lateral_inhibition=float(stdp_cfg.get("lateral_inhibition", 0.5)),
            )
        return backbone

    def extract(self, spikes: Tensor) -> Tensor:
        check_spike_train(spikes)
        features, _ = self._simulate_reservoir(spikes)
        check_features(features)
        return features

    def _simulate_reservoir(self, spikes: Tensor) -> tuple[Tensor, dict[str, Any]]:
        # Simulate the recurrent reservoir across all time steps
        batch_size, n_steps, _ = spikes.shape
        device = spikes.device

        # Initialize reservoir states
        if isinstance(self.reservoir_neuron, ALIFNeuron):
            res_state = self.reservoir_neuron.init_state(batch_size, device)
            u_res = res_state[0]
        else:
            res_state = self.reservoir_neuron.init_state(batch_size, device)
            u_res = res_state

        s_res_prev = torch.zeros(batch_size, self.reservoir_size, device=device)
        stdp_traces = self.stdp_layer.init_traces(batch_size, device) if self.stdp_layer is not None else None

        res_spikes_list = []
        res_mems_list = []
        stdp_spikes_list = []

        feedforward_curr = self.input_proj(spikes)
        total_synops = 0

        for t in range(n_steps):
            i_in = feedforward_curr[:, t, :]
            i_rec = torch.matmul(s_res_prev, self.w_rec.t())
            current = i_in + i_rec

            spikes_in_count = spikes[:, t, :].sum().item()
            spikes_rec_count = s_res_prev.sum().item()
            total_synops += int(spikes_in_count * self.reservoir_size + spikes_rec_count * self.reservoir_size)

            if isinstance(self.reservoir_neuron, ALIFNeuron):
                s_res, res_state, _ = self.reservoir_neuron.step(current, res_state)
                u_res = res_state[0]
            else:
                s_res, res_state = self.reservoir_neuron.step(current, res_state)
                u_res = res_state

            s_res_prev = s_res
            res_spikes_list.append(s_res)
            res_mems_list.append(u_res)

            if self.stdp_layer is not None:
                s_stdp, stdp_traces = self.stdp_layer.step(s_res, stdp_traces, learn=False)
                stdp_spikes_list.append(s_stdp)

        res_spikes_tensor = torch.stack(res_spikes_list, dim=1)
        res_mems_tensor = torch.stack(res_mems_list, dim=1)

        if self.stdp_layer is not None:
            stdp_spikes_tensor = torch.stack(stdp_spikes_list, dim=1)
            feature_in = 0.5 * res_spikes_tensor + 0.5 * stdp_spikes_tensor
        else:
            feature_in = res_spikes_tensor

        features = self.feature_proj(feature_in)

        total_elements = batch_size * n_steps * self.reservoir_size
        total_spikes_fired = res_spikes_tensor.sum().item()
        sparsity = 1.0 - (total_spikes_fired / float(total_elements)) if total_elements > 0 else 0.0
        window_dur_sec = max(1e-6, n_steps * (self.dt_ms / 1000.0))
        res_rate_hz = total_spikes_fired / max(1e-6, batch_size * window_dur_sec * self.reservoir_size)

        aux_traces = {
            "res_spikes": res_spikes_tensor,
            "res_mems": res_mems_tensor,
            "total_synops": total_synops,
            "synops_per_window": total_synops / float(batch_size) if batch_size > 0 else 0,
            "spike_sparsity": sparsity,
            "sparsity": sparsity,
            "res_rate_hz": res_rate_hz,
            "total_spikes": total_spikes_fired,
        }

        return features, aux_traces

    def forward_classify(self, spikes: Tensor) -> tuple[Tensor, Tensor, dict[str, Any]]:
        # End-to-end forward pass through backbone + SuperSpike classification readout
        features, aux_traces = self._simulate_reservoir(spikes)
        batch_size, n_steps, _ = features.shape
        device = features.device

        readout_u = self.readout_lif.init_state(batch_size, device)
        readout_spikes = []
        readout_mems = []

        class_currents = self.classifier(self.feature_dropout(features))

        for t in range(n_steps):
            s_out, readout_u = self.readout_lif.step(class_currents[:, t, :], readout_u)
            readout_spikes.append(s_out)
            readout_mems.append(readout_u)

        out_spikes_tensor = torch.stack(readout_spikes, dim=1)
        out_mems_tensor = torch.stack(readout_mems, dim=1)

        spike_counts = out_spikes_tensor.sum(dim=1)
        max_mems = out_mems_tensor.amax(dim=1)

        is_top = spike_counts == spike_counts.amax(dim=1, keepdim=True)
        preds = max_mems.masked_fill(~is_top, float("-inf")).argmax(dim=1)

        norm_counts = spike_counts + 0.1 * max_mems.clamp(min=0.0)

        # Calibrated SNN firing rate confidence with temperature scaling (tau=0.5):
        # Prevents mathematical 100% saturation even when competitor neuron fires 0 spikes.
        T_steps = float(n_steps) if n_steps > 0 else 1.0
        firing_rates = spike_counts / T_steps
        evidence = firing_rates + 0.1 * max_mems.clamp(min=0.0, max=1.0)
        rate_probs = torch.softmax(evidence / 0.5, dim=-1)
        confidence_pct = (rate_probs.amax(dim=-1) * 100.0)

        aux_traces["confidence_pct"] = confidence_pct
        aux_traces["rate_probs"] = rate_probs
        aux_traces["out_spikes"] = out_spikes_tensor
        aux_traces["out_counts"] = spike_counts

        return norm_counts, preds, aux_traces

    def extract_with_traces(self, spikes: Tensor) -> dict[str, Any]:
        # Detailed extraction for analysis
        features, aux_traces = self._simulate_reservoir(spikes)
        return {
            "features": features,
            "res_spikes": aux_traces["res_spikes"],
            "res_mems": aux_traces["res_mems"],
            "weights": {
                "w_in": self.input_proj.weight.detach(),
                "w_rec": self.w_rec.detach(),
                "w_feat": self.feature_proj.weight.detach(),
                "w_classifier": self.classifier.weight.detach(),
            },
            "aux": aux_traces,
        }

    def constrain_parameters(self) -> None:
        if isinstance(self.reservoir_neuron, ALIFNeuron):
            self.reservoir_neuron.clamp_parameters(v_th_min=0.1, beta_ad_min=self.beta_ad_min)
        elif isinstance(self.reservoir_neuron, LIFNeuron):
            self.reservoir_neuron.clamp_parameters(v_th_min=0.1)
        self.readout_lif.clamp_parameters(v_th_min=0.1)
        if self.stdp_layer is not None:
            self.stdp_layer.normalize_weights()

    @torch.no_grad()
    def apply_intrinsic_plasticity(self, res_spikes: Tensor, window_duration_sec: float) -> dict[str, float]:
        # Apply homeostatic IP update to balance firing rates 
        if self.use_ip:
            return self.ip.update(self.reservoir_neuron, res_spikes, window_duration_sec)
        return {}

    @torch.no_grad()
    def _rescale_recurrent_weights(self, exact: bool = False) -> None:
        """Keep recurrent weights zero-diagonal and bounded to target spectral radius."""
        self.w_rec.data.fill_diagonal_(0.0)
        try:
            eigs = torch.linalg.eigvals(self.w_rec.data)
            max_eig = torch.abs(eigs).max().item()
            if max_eig > 0 and (exact or max_eig > self.spectral_radius):
                self.w_rec.data.mul_(self.spectral_radius / max_eig)
        except Exception:
            pass

    @torch.no_grad()
    def fit_stdp(
        self,
        spikes: Tensor,
        *,
        update_recurrent: bool = True,
        rec_lr: float = 0.002,
    ) -> None:
        """Unsupervised pair-STDP update on both recurrent reservoir and STDP layer."""
        if self.stdp_layer is None:
            return
        batch_size, n_steps, _ = spikes.shape
        device = spikes.device
        res_state = self.reservoir_neuron.init_state(batch_size, device)
        s_res_prev = torch.zeros(batch_size, self.reservoir_size, device=device)
        rec_trace = torch.zeros(batch_size, self.reservoir_size, device=device)
        feedforward = self.input_proj(spikes)
        stdp_traces = self.stdp_layer.init_traces(batch_size, device)

        dw_rec_accum = torch.zeros_like(self.w_rec.data) if update_recurrent else None
        alpha_rec = self.stdp_layer.alpha_pre
        a_plus = self.stdp_layer.a_plus
        a_minus = self.stdp_layer.a_minus
        res_spikes_list: list[Tensor] = []

        for t in range(n_steps):
            i_in = feedforward[:, t, :]
            i_rec = torch.matmul(s_res_prev, self.w_rec.t())
            if isinstance(self.reservoir_neuron, ALIFNeuron):
                s_res, res_state, _ = self.reservoir_neuron.step(i_in + i_rec, res_state)
            else:
                s_res, res_state = self.reservoir_neuron.step(i_in + i_rec, res_state)

            if self.use_ip and self.training:
                res_spikes_list.append(s_res)

            if update_recurrent and self.training and dw_rec_accum is not None:
                rec_trace = alpha_rec * rec_trace + s_res_prev
                ltp = torch.matmul(s_res.t(), rec_trace)
                ltd = torch.matmul(rec_trace.t(), s_res_prev)
                dw_rec_accum.add_((a_plus * ltp - a_minus * ltd) / float(max(1, batch_size)))

            s_res_prev = s_res
            _, stdp_traces = self.stdp_layer.step(s_res, stdp_traces, learn=True)

        if update_recurrent and self.training and dw_rec_accum is not None:
            self.w_rec.data.add_(rec_lr * (dw_rec_accum / float(max(1, n_steps))))
            self.w_rec.data.clamp_(-1.0, 1.0)
            self._rescale_recurrent_weights()

        if self.use_ip and self.training and res_spikes_list:
            window_sec = n_steps * (self.dt_ms / 1000.0)
            self.apply_intrinsic_plasticity(torch.stack(res_spikes_list, dim=1), window_sec)
