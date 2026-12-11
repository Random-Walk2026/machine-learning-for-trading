import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest
import torch

from case_studies.utils.deep_model_state import restore_deep_model
from case_studies.utils.tabular_dl import (
    TabMModel,
    _predict_in_chunks,
    run_tabm_cv,
)


def test_run_tabm_cv_returns_fold_metrics_after_training(tmp_path):
    timestamps = pd.date_range("2020-01-01", periods=15, freq="D")
    dataset = pd.DataFrame(
        {
            "timestamp": np.repeat(timestamps, 10),
            "symbol": np.tile([f"S{i}" for i in range(10)], 15),
            "feature": np.linspace(-1.0, 1.0, 150),
            "target": np.sin(np.arange(150) / 10),
        }
    )
    splits = [
        {
            "fold": 0,
            "train_start": timestamps[0],
            "train_end": timestamps[9],
            "val_start": timestamps[10],
            "val_end": timestamps[-1],
        }
    ]
    configs = [
        {
            "config_name": "tabm_test",
            "params": {"hidden_dim": 4, "n_members": 2, "dropout": 0.0},
            "n_epochs": 1,
            "batch_size": 32,
            "checkpoint_interval": 1,
        }
    ]

    checkpoint_root = tmp_path / "checkpoints"
    result = run_tabm_cv(
        dataset,
        splits,
        configs=configs,
        n_features=1,
        feature_names=["feature"],
        label_col="target",
        date_col="timestamp",
        device="cpu",
        save_dir=tmp_path,
        checkpoint_root=checkpoint_root,
    )

    assert result["best_config_name"] == "tabm_test"
    assert result["fold_metrics"].height == 1
    assert result["fold_metrics"]["n_entities"].to_list() == [10]

    checkpoint = checkpoint_root / "tabm_test" / "fold_00" / "epoch_0001.pt"
    restored, preprocessing, metadata = restore_deep_model(
        checkpoint,
        lambda architecture, kwargs: TabMModel(**kwargs) if architecture == "tabm" else None,
    )
    validation = dataset[dataset["timestamp"] >= timestamps[10]].sort_values(
        ["timestamp", "symbol"]
    )
    # 这里使用 float64，因为流水线以该精度进行缩放。如果在缩放前转换为 float32，
    # 输入就会产生 ~1e-8 的扰动。这样一来，比较中的容差衡量的就是网络对扰动的敏感程度，
    # 而无法检验检查点能否复现其已发布的预测。
    raw = validation[["feature"]].to_numpy(dtype=np.float64)
    imputed = np.where(np.isnan(raw), preprocessing["imputer_statistics"], raw)
    transformed = (imputed - preprocessing["scaler_mean"]) / preprocessing["scaler_scale"]
    actual = _predict_in_chunks(restored, transformed, torch.device("cpu"))
    expected = (
        result["all_predictions"]
        .filter(
            (result["all_predictions"]["config"] == "tabm_test")
            & (result["all_predictions"]["epoch"] == 1)
        )
        .sort("timestamp", "symbol")["y_score"]
        .to_numpy()
    )

    # 这里允许 float32 舍入误差，不要求逐位一致。恢复后的模型与训练时的模型
    # 对在 float32 精度下相同的输入执行相同的 float32 前向传播，得到相同的预测。
    # 对于 0.1 量级的输出，三个适配器层累积的差异为 ~3e-08
    # （测于 2026-10-15）。如果用错检查点、训练轮次或预处理方法，
    # 这些输出就会偏移 1e-2 或更多。
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)
    assert metadata["checkpoint_value"] == 1


def test_save_dir_none_selects_through_the_decision_time_path():
    # 中文说明
    # 即使不做增量保存，仍按各决策时点的 IC 均值选择训练轮次。
    #
    # 过去，只要 `cfg_all_preds` 为空，`run_tabm_cv` 就会退回到对各折 IC 求均值的做法。
    # 当时认为 `save_dir=None` 会导致这种情况。这样一来，
    # 决策时点数量不同的折也会获得相同的权重，因此使用 `save_dir=None` 运行时，
    # 报告的最佳轮次可能与已登记的最佳轮次不同。这里特意让两折的决策时点数相差悬殊，
    # 一折有 3 个，另一折有 30 个，使两种算法得出不同结果。
    # 报告的 IC 必须是按决策时点求得的均值。
    """Without incremental saves the epoch is still chosen on mean IC per decision time.

    `run_tabm_cv` used to fall back to the mean of the per-fold ICs whenever
    `cfg_all_preds` was empty, which `save_dir=None` was believed to produce. Folds with
    unequal numbers of decision times then carried equal weight, so a `save_dir=None` run
    could report a different best epoch than the registered one. The folds here are
    deliberately lopsided - 3 decision times against 30 - so the two readings differ, and
    the reported IC has to be the decision-time one.
    """
    n_days, n_symbols = 120, 20
    timestamps = pd.date_range("2020-01-01", periods=n_days, freq="D")
    rng = np.random.default_rng(7)
    dataset = pd.DataFrame(
        {
            "timestamp": np.repeat(timestamps, n_symbols),
            "symbol": np.tile([f"S{i}" for i in range(n_symbols)], n_days),
            "feature": rng.normal(size=n_days * n_symbols),
        }
    )
    dataset["target"] = dataset["feature"] * 0.3 + rng.normal(scale=0.5, size=len(dataset))
    splits = [
        {
            "fold": 0,
            "train_start": timestamps[0],
            "train_end": timestamps[39],
            "val_start": timestamps[40],
            "val_end": timestamps[42],
        },
        {
            "fold": 1,
            "train_start": timestamps[0],
            "train_end": timestamps[79],
            "val_start": timestamps[80],
            "val_end": timestamps[109],
        },
    ]
    configs = [
        {
            "config_name": "tabm_test",
            "params": {"hidden_dim": 4, "n_members": 2, "dropout": 0.0},
            "n_epochs": 2,
            "batch_size": 32,
            "checkpoint_interval": 1,
        }
    ]

    result = run_tabm_cv(
        dataset,
        splits,
        configs=configs,
        n_features=1,
        feature_names=["feature"],
        label_col="target",
        date_col="timestamp",
        device="cpu",
        save_dir=None,
    )

    # 预测结果保留在内存中，因此可以执行按决策时点评分的代码路径。
    assert result["all_predictions"].height == 2 * (3 + 30) * n_symbols

    fold_ics = result["fold_metrics"].sort("fold_id")["ic_mean"].to_list()
    assert len(fold_ics) == 2
    reported = result["best_ic"]
    pooled = (3 * fold_ics[0] + 30 * fold_ics[1]) / 33
    assert reported == pytest.approx(pooled, abs=5e-3)
    assert reported != pytest.approx(float(np.mean(fold_ics)), abs=5e-3)


def test_a_config_with_fold_ics_and_no_predictions_refuses_rather_than_averaging(monkeypatch):
    # 中文说明
    # 回退逻辑虽已移除，仍可能遇到原先触发它的一种情况：预测结果写出后未能读回。
    #
    # 过去，`run_tabm_cv` 遇到这种情况时，会根据各折 IC 的均值构建 `checkpoint_metrics`。
    # 这样，覆盖三天的折与覆盖三十天的折权重相同，报告的最佳轮次
    # 也就与注册表中的不同。仅凭各折 IC 无法计算检查点指标，
    # 因此现在遇到这种情况就停止运行。
    """The reachable remnant of the removed fallback: flushed predictions that never came back.

    `run_tabm_cv` used to build `checkpoint_metrics` from the mean of the per-fold ICs there,
    which weights a three-day fold like a thirty-day one and reports a different best epoch
    than the registry's. There is no checkpoint metric to compute from fold ICs, so the run
    stops instead.
    """
    import case_studies.utils.tabular_dl as tabular_dl

    # 增量预测的写入和读回都经过这一个函数。
    # 让它返回空结果，即可模拟某项配置写出预测后没有可读文件的情况。
    monkeypatch.setattr(
        tabular_dl, "_load_incremental_preds_for_config", lambda incr_dir, key: pl.DataFrame()
    )

    n_days, n_symbols = 120, 20
    timestamps = pd.date_range("2020-01-01", periods=n_days, freq="D")
    rng = np.random.default_rng(3)
    dataset = pd.DataFrame(
        {
            "timestamp": np.repeat(timestamps, n_symbols),
            "symbol": np.tile([f"S{i}" for i in range(n_symbols)], n_days),
            "feature": rng.normal(size=n_days * n_symbols),
        }
    )
    dataset["target"] = dataset["feature"] * 0.3 + rng.normal(scale=0.5, size=len(dataset))
    splits = [
        {
            "fold": 0,
            "train_start": timestamps[0],
            "train_end": timestamps[79],
            "val_start": timestamps[80],
            "val_end": timestamps[109],
        }
    ]
    configs = [
        {
            "config_name": "tabm_test",
            "params": {"hidden_dim": 4, "n_members": 2, "dropout": 0.0},
            "n_epochs": 2,
            "batch_size": 32,
            "checkpoint_interval": 1,
        }
    ]

    with pytest.raises(RuntimeError, match="no predictions to score"):
        run_tabm_cv(
            dataset,
            splits,
            configs=configs,
            n_features=1,
            feature_names=["feature"],
            label_col="target",
            date_col="timestamp",
            device="cpu",
            save_dir=Path(tempfile.mkdtemp()),
        )
