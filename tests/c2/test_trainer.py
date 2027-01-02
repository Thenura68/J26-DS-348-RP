from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from snn_depression.c2_global_snn.backbone import GlobalSNNBackbone
from snn_depression.c2_global_snn.trainer import (
    TrainingConfig,
    _resolve_modma_root,
    build_optimizer,
    compute_class_weights,
    load_binary_spike_dataset,
    pretrain_stdp_unsupervised,
    run_kfold_experiment,
    snn_classification_loss,
)
from snn_depression.common.config import load_config
from snn_depression.common.contracts import FEATURE_DIM, check_features


def test_c2_config_builds_backbone_and_training_config():
    raw = load_config("c2_global_snn")
    t_cfg = TrainingConfig.from_config(raw)
    backbone = GlobalSNNBackbone.from_config(raw, n_input_channels=38)

    assert t_cfg.reservoir_size == 128
    assert t_cfg.ablation_mode == "full_engine"
    assert t_cfg.loss_type == "mse_rate"
    assert t_cfg.class_weighted is True
    assert t_cfg.rate_reg_weight == pytest.approx(0.01)
    assert t_cfg.v_th_init == pytest.approx(0.5)
    assert t_cfg.dropout == pytest.approx(0.30)
    assert t_cfg.beta_ad_min == pytest.approx(0.10)
    assert t_cfg.spike_dropout == pytest.approx(0.10)
    assert t_cfg.weight_decay == pytest.approx(1.0e-3)
    assert t_cfg.stdp_pretrain_epochs == 2
    assert backbone.reservoir_size == 128
    assert backbone.neuron_type == "alif"
    assert backbone.use_ip is True
    assert backbone.use_stdp is True
    assert backbone.n_classes == 2


def test_snn_classification_loss_modes():
    logits = torch.tensor([[12.0, 2.0], [1.0, 14.0]], requires_grad=True)
    out_spikes = torch.zeros(2, 20, 2)
    res_spikes = torch.zeros(2, 20, 8)
    targets = torch.tensor([0, 1], dtype=torch.long)
    cw = compute_class_weights(torch.tensor([0, 0, 0, 1]))
    assert cw[1] > cw[0]

    loss_mse = snn_classification_loss(
        logits,
        out_spikes,
        targets,
        loss_type="mse_rate",
        class_weights=cw,
        res_spikes=res_spikes,
        rate_reg_weight=0.05,
    )
    loss_ce = snn_classification_loss(logits, out_spikes, targets, loss_type="ce_count", class_weights=cw)

    assert loss_mse.ndim == 0 and torch.isfinite(loss_mse)
    assert loss_ce.ndim == 0 and torch.isfinite(loss_ce)
    loss_mse.backward()
    assert logits.grad is not None

    with pytest.raises(ValueError, match="Unknown SNN loss_type"):
        snn_classification_loss(logits, out_spikes, targets, loss_type="invalid")


def test_build_optimizer_decouples_reservoir_from_weight_decay():
    backbone = GlobalSNNBackbone(n_input_channels=16, reservoir_size=16, ablation_mode="full_engine")
    cfg = TrainingConfig(lr=1e-3, weight_decay=1e-3)
    opt = build_optimizer(backbone, cfg)

    assert isinstance(opt, torch.optim.AdamW)
    assert len(opt.param_groups) == 2
    decay_ids = {id(p) for p in opt.param_groups[0]["params"]}
    no_decay_ids = {id(p) for p in opt.param_groups[1]["params"]}
    assert opt.param_groups[0]["weight_decay"] == pytest.approx(1e-3)
    assert opt.param_groups[1]["weight_decay"] == pytest.approx(0.0)
    assert id(backbone.feature_proj.weight) in decay_ids
    assert id(backbone.classifier.weight) in decay_ids
    assert id(backbone.input_proj.weight) in no_decay_ids
    assert id(backbone.w_rec) in no_decay_ids
    assert id(backbone.reservoir_neuron.v_th) in no_decay_ids


def test_stdp_unsupervised_pretraining_updates_weights():
    backbone = GlobalSNNBackbone(n_input_channels=16, reservoir_size=16, ablation_mode="full_engine")
    assert backbone.stdp_layer is not None
    w_before = backbone.stdp_layer.weight.clone()

    x = (torch.rand(6, 25, 16) > 0.7).float()
    stats = pretrain_stdp_unsupervised(backbone, x, epochs=1, batch_size=3)

    w_after = backbone.stdp_layer.weight
    assert "stdp_weight_mean" in stats
    assert not torch.equal(w_before, w_after)
    assert (w_after >= 0.0).all()


def test_kfold_experiment_trains_saves_strict_checkpoint_and_resumes(tmp_path: Path):
    dataset = load_binary_spike_dataset("synthetic", seed=7)
    cfg = TrainingConfig(
        reservoir_size=32,
        ablation_mode="full_engine",
        loss_type="mse_rate",
        stdp_pretrain_epochs=1,
        max_epochs=2,
        batch_size=8,
        lr=2e-3,
        n_splits=2,
        seed=7,
    )

    report = run_kfold_experiment(
        dataset,
        cfg,
        dataset_name="synthetic",
        output_dir=tmp_path,
        resume=False,
        device="cpu",
    )

    assert len(report["folds"]) == 2
    assert 0.0 <= report["aggregate"]["acc"]["mean"] <= 1.0


def test_epoch_level_resume_and_partial_fold_execution(tmp_path: Path):
    dataset = load_binary_spike_dataset("synthetic", seed=17)
    cfg_ep1 = TrainingConfig(
        reservoir_size=16,
        ablation_mode="full_engine",
        stdp_pretrain_epochs=1,
        max_epochs=1,
        batch_size=8,
        n_splits=2,
        seed=17,
    )
    # Run Fold 1 for 1 epoch, then turn its completed checkpoint into a mid-fold resume checkpoint
    partial_1 = run_kfold_experiment(
        dataset,
        cfg_ep1,
        dataset_name="syn_resume",
        output_dir=tmp_path,
        resume=False,
        folds_to_run=[1],
        device="cpu",
        verbose=False,
    )
    assert partial_1["is_complete"] is False
    assert partial_1["completed_folds"] == [1]
    assert (tmp_path / "metrics_syn_resume_full_engine_partial.json").exists()
    assert not (tmp_path / "metrics_syn_resume_full_engine.json").exists()

    # Simulate interruption after Epoch 1 of Fold 2 by creating a resume checkpoint
    ckpt_dir = tmp_path / "checkpoints"
    comp_fold1 = torch.load(ckpt_dir / "syn_resume_full_engine_fold_1_completed.pt", map_location="cpu", weights_only=False)
    bb_tmp = GlobalSNNBackbone(n_input_channels=38, reservoir_size=16, ablation_mode="full_engine")
    opt_tmp = build_optimizer(bb_tmp, cfg_ep1)
    torch.save(
        {
            "fold": 2,
            "epoch": 1,
            "model_state_dict": comp_fold1["model_state_dict"],
            "optimizer_state_dict": opt_tmp.state_dict(),
            "scheduler_state_dict": None,
            "stdp_stats": {},
            "history": comp_fold1["metrics"]["history"],
            "best_fold_f1": comp_fold1["metrics"]["f1"],
            "best_fold_state": comp_fold1["model_state_dict"],
            "best_fold_metrics": comp_fold1["metrics"],
            "stale_epochs": 0,
        },
        ckpt_dir / "syn_resume_full_engine_fold_2_resume.pt",
    )

    cfg_ep2 = TrainingConfig(
        reservoir_size=16,
        ablation_mode="full_engine",
        stdp_pretrain_epochs=1,
        max_epochs=2,
        batch_size=8,
        n_splits=2,
        seed=17,
    )
    final_rep = run_kfold_experiment(
        dataset,
        cfg_ep2,
        dataset_name="syn_resume",
        output_dir=tmp_path,
        resume=True,
        folds_to_run=[2],
        device="cpu",
        verbose=False,
    )
    assert final_rep["is_complete"] is True
    assert final_rep["completed_folds"] == [1, 2]
    assert len(final_rep["folds"][1]["history"]) == 2
    assert not (ckpt_dir / "syn_resume_full_engine_fold_2_resume.pt").exists()
    assert not (tmp_path / "metrics_syn_resume_full_engine_partial.json").exists()
    assert (tmp_path / "metrics_syn_resume_full_engine.json").exists()
    assert 0.0 <= report["aggregate"]["f1"]["mean"] <= 1.0
    assert 0.0 <= report["aggregate"]["subject_acc"]["mean"] <= 1.0
    assert report["aggregate"]["latency_ms"]["mean"] > 0.0
    assert report["aggregate"]["energy_savings_vs_ann"]["mean"] > 0.0
    assert len(report["folds"][0]["cm"]) == 2

    metrics_json = tmp_path / "metrics_synthetic_full_engine.json"
    assert metrics_json.exists()
    loaded_json = json.loads(metrics_json.read_text(encoding="utf-8"))
    assert loaded_json["n_classes"] == 2

    ckpt_path = Path(report["best_checkpoint"])
    assert ckpt_path.exists()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    reloaded = GlobalSNNBackbone(
        n_input_channels=ckpt["n_input_channels"],
        reservoir_size=ckpt["reservoir_size"],
        ablation_mode=ckpt["ablation_mode"],
        n_classes=2,
    )
    # Must load cleanly without strict=False
    reloaded.load_state_dict(ckpt["model_state_dict"], strict=True)

    sample = next(iter(dataset["eval_spikes"].values()))[:2]
    features = reloaded(sample)
    check_features(features)
    assert features.shape == (2, sample.shape[1], FEATURE_DIM)

    # Resuming should reload completed folds immediately
    resumed = run_kfold_experiment(
        dataset,
        cfg,
        dataset_name="synthetic",
        output_dir=tmp_path,
        resume=True,
        device="cpu",
    )
    assert resumed["aggregate"] == report["aggregate"]


def test_load_dataset_uses_custom_cache_dir(tmp_path: Path):
    dummy = load_binary_spike_dataset("synthetic", seed=11)
    cache_file = tmp_path / "mumtaz_encoded_EC_k1.0.pt"
    torch.save(dummy, cache_file)

    loaded = load_binary_spike_dataset("mumtaz", cache_dir=tmp_path, seed=11)
    assert loaded["subjects"] == dummy["subjects"]
    assert loaded["spike_channels"] == dummy["spike_channels"]


def test_resolve_modma_root_ignores_erp_and_3ch_workbooks(tmp_path: Path):
    rest_128 = tmp_path / "MODMA" / "EEG_128channels_resting_lanzhou_2015" / "EEG_128channels_resting_lanzhou_2015"
    rest_3 = tmp_path / "MODMA" / "EEG_3channels_resting_lanzhou_2015" / "EEG_3channels_resting_lanzhou_2015"
    erp_128 = tmp_path / "MODMA" / "EEG_128channels_ERP_lanzhou_2015" / "EEG_128channels_ERP_lanzhou_2015"
    for d in (rest_128, rest_3, erp_128):
        d.mkdir(parents=True, exist_ok=True)
    (rest_128 / "subjects_information_EEG_128channels_resting_lanzhou_2015.xlsx").touch()
    (rest_3 / "subjects_information_EEG_3channels_resting_lanzhou_2015.xlsx").touch()
    (erp_128 / "subjects_information_EEG_128channels_ERP_lanzhou_2015.xlsx").touch()

    assert _resolve_modma_root(tmp_path) == rest_128


def test_kfold_experiment_accepts_uint8_spike_storage(tmp_path: Path):
    dataset = load_binary_spike_dataset("synthetic", seed=13)
    for k in ("cal_spikes", "eval_spikes", "all_spikes"):
        dataset[k] = {sid: tensor.to(torch.uint8) for sid, tensor in dataset[k].items()}

    cfg = TrainingConfig(
        reservoir_size=16,
        ablation_mode="full_engine",
        stdp_pretrain_epochs=1,
        max_epochs=1,
        batch_size=8,
        n_splits=2,
        seed=13,
    )
    report = run_kfold_experiment(
        dataset,
        cfg,
        dataset_name="modma_uint8_test",
        output_dir=tmp_path,
        resume=False,
        device="cpu",
        verbose=False,
    )
    assert len(report["folds"]) == 2
    assert 0.0 <= report["aggregate"]["acc"]["mean"] <= 1.0


def test_epoch_level_resume_and_partial_fold_execution(tmp_path: Path):
    dataset = load_binary_spike_dataset("synthetic", seed=17)
    cfg_ep1 = TrainingConfig(
        reservoir_size=16,
        ablation_mode="full_engine",
        stdp_pretrain_epochs=1,
        max_epochs=1,
        batch_size=8,
        n_splits=2,
        seed=17,
    )
    # Run Fold 1 for 1 epoch, then turn its completed checkpoint into a mid-fold resume checkpoint
    partial_1 = run_kfold_experiment(
        dataset,
        cfg_ep1,
        dataset_name="syn_resume",
        output_dir=tmp_path,
        resume=False,
        folds_to_run=[1],
        device="cpu",
        verbose=False,
    )
    assert partial_1["is_complete"] is False
    assert partial_1["completed_folds"] == [1]
    assert (tmp_path / "metrics_syn_resume_full_engine_partial.json").exists()
    assert not (tmp_path / "metrics_syn_resume_full_engine.json").exists()

    # Simulate interruption after Epoch 1 of Fold 2 by creating a resume checkpoint
    ckpt_dir = tmp_path / "checkpoints"
    comp_fold1 = torch.load(ckpt_dir / "syn_resume_full_engine_fold_1_completed.pt", map_location="cpu", weights_only=False)
    bb_tmp = GlobalSNNBackbone(n_input_channels=38, reservoir_size=16, ablation_mode="full_engine")
    opt_tmp = build_optimizer(bb_tmp, cfg_ep1)
    torch.save(
        {
            "fold": 2,
            "epoch": 1,
            "model_state_dict": comp_fold1["model_state_dict"],
            "optimizer_state_dict": opt_tmp.state_dict(),
            "scheduler_state_dict": None,
            "stdp_stats": {},
            "history": comp_fold1["metrics"]["history"],
            "best_fold_f1": comp_fold1["metrics"]["f1"],
            "best_fold_state": comp_fold1["model_state_dict"],
            "best_fold_metrics": comp_fold1["metrics"],
            "stale_epochs": 0,
        },
        ckpt_dir / "syn_resume_full_engine_fold_2_resume.pt",
    )

    cfg_ep2 = TrainingConfig(
        reservoir_size=16,
        ablation_mode="full_engine",
        stdp_pretrain_epochs=1,
        max_epochs=2,
        batch_size=8,
        n_splits=2,
        seed=17,
    )
    final_rep = run_kfold_experiment(
        dataset,
        cfg_ep2,
        dataset_name="syn_resume",
        output_dir=tmp_path,
        resume=True,
        folds_to_run=[2],
        device="cpu",
        verbose=False,
    )
    assert final_rep["is_complete"] is True
    assert final_rep["completed_folds"] == [1, 2]
    assert len(final_rep["folds"][1]["history"]) == 2
    assert not (ckpt_dir / "syn_resume_full_engine_fold_2_resume.pt").exists()
    assert not (tmp_path / "metrics_syn_resume_full_engine_partial.json").exists()
    assert (tmp_path / "metrics_syn_resume_full_engine.json").exists()
