# 中文说明
# 用按日期组织的横截面数据构建监督式自编码器。
"""Supervised autoencoder on dated cross-sections."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from case_studies.utils.latent_factors.common import TaskType
from case_studies.utils.latent_factors.library_bridge import run_sae_fold_with_library

# 若修改本模块会改变拟合出的 SAE 结果，就递增此版本号。`adapter._source_identity` 将它纳入每次 sae 训练的标识。该函数显式声明行为版本，其说明解释了为何不直接对源文件的字节计算哈希。


def run_sae_fold(
    chars_train: np.ndarray,
    returns_train: np.ndarray,
    chars_val: np.ndarray,
    returns_val: np.ndarray,
    n_factors: int,
    *,
    factor_returns_train: np.ndarray | None = None,
    n_epochs: int = 50,
    checkpoint_interval: int | None = 5,
    checkpoint_epochs: list[int] | None = None,
    lr: float = 1e-4,
    bottleneck_dim: int = 96,
    aux_hidden_dim: int = 96,
    main_hidden_units: list[int] | None = None,
    hidden_units: list[int] | None = None,
    dropout_rates: list[float] | None = None,
    noise_std: float = 0.035,
    alpha: float = 1.0,
    aux_weight: float = 1.0,
    batch_size: int = 10_000,
    task_type: TaskType = "regression",
    seed: int = 42,
    device: str = "cpu",
    log_fn=print,
    artifact_dir: Path | None = None,
) -> tuple[dict[int, np.ndarray], dict[str, Any]]:
    # 中文说明
    # 训练 SAE，并输出指定检查点网格上各个检查点的预测。
    #
    # 这里显式声明 ``batch_size``，沿用同类函数 ``run_cae_fold`` 的默认值。过去这个运行程序没有传入该参数，而库中 ``SAEConfig.batch_size`` 的默认值为 ``None``，训练循环会把整个训练窗口作为一个批次。对于日频股票面板，单个批次大约有 25 万行，会耗尽一张 24 GB 显卡的显存。当初并没有出于梯度估计的考虑作出这个选择，两个同类模型的参数中，唯独它一直无人传入。如果案例研究需要其他值，可以在 ``modeling.latent_factors.model_kwargs.sae`` 中声明。这个值会和其他模型参数一样传入拟合流程，一并参与训练标识的哈希计算。
    """Train the SAE and emit predictions on the requested checkpoint grid.

    ``batch_size`` is declared here rather than left to the library, and it is the same
    default its sibling ``run_cae_fold`` carries. Omitting it is what this runner used to do,
    and ``SAEConfig.batch_size`` defaults to ``None``, which the training loop reads as one
    batch holding the entire training window - roughly a quarter of a million rows on a
    daily equity panel, which exhausts a 24 GB card. That was never a decision about gradient
    estimation; it was the one parameter of the pair that nobody passed. A case study that
    wants a different value declares it under ``modeling.latent_factors.model_kwargs.sae``,
    where it reaches the fit through the same route as every other model argument and is
    hashed into the training identity along with them.
    """
    # `n_factors` 是运行程序 API 约定的一部分，以便与 PCA、IPCA、CAE 和 SDF 保持接口一致。SAE 自身没有 n_factors 参数，实际控制这一维度的是 `bottleneck_dim`。
    del log_fn, n_factors
    return run_sae_fold_with_library(
        chars_train,
        returns_train,
        chars_val,
        returns_val,
        factor_returns_train=factor_returns_train,
        n_epochs=n_epochs,
        checkpoint_interval=checkpoint_interval,
        checkpoint_epochs=checkpoint_epochs,
        lr=lr,
        bottleneck_dim=bottleneck_dim,
        aux_hidden_dim=aux_hidden_dim,
        main_hidden_units=main_hidden_units,
        hidden_units=hidden_units,
        dropout_rates=dropout_rates,
        noise_std=noise_std,
        alpha=alpha,
        aux_weight=aux_weight,
        batch_size=batch_size,
        task_type=task_type,
        seed=seed,
        device=device,
        artifact_dir=artifact_dir,
    )
