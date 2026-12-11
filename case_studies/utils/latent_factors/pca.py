# 中文说明
# 用收益率面板做主成分分析（PCA）的基准模型，适用于实体标识跨期稳定的数据集。
"""Return-panel PCA baseline for persistent-ID datasets."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from case_studies.utils.latent_factors.library_bridge import run_pca_fold_with_library

# 若修改本模块会改变拟合出的 PCA 结果，就递增此版本号。`adapter._source_identity` 将它纳入每次 pca 训练的标识。该函数显式声明行为版本，其说明解释了为何不直接对源文件的字节计算哈希。


def run_pca_fold(
    chars_train: np.ndarray,
    returns_train: np.ndarray,
    chars_val: np.ndarray,
    returns_val: np.ndarray,
    n_factors: int,
    *,
    artifact_dir: Path | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    # 中文说明
    # 在训练期收益率面板上拟合 PCA，输出预期收益率预测。
    """Fit PCA on the training return panel and emit expected-return forecasts."""
    del chars_train, chars_val
    return run_pca_fold_with_library(
        returns_train,
        returns_val,
        n_factors=n_factors,
        artifact_dir=artifact_dir,
    )
