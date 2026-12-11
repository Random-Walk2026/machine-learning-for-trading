# 中文说明
# 对按日期组织的横截面数据进行工具变量主成分分析（IPCA）。
"""Instrumented PCA on dated cross-sections."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from ml4t.models.configs import IPCAConfig

from case_studies.utils.latent_factors.library_bridge import run_ipca_fold_with_library

# 若修改本模块会改变拟合出的 IPCA 结果，就递增此版本号。`adapter._source_identity` 将它纳入每次 ipca 训练的标识。该函数显式声明行为版本，其说明解释了为何不直接对源文件的字节计算哈希。


def run_ipca_fold(
    chars_train: np.ndarray,
    returns_train: np.ndarray,
    chars_val: np.ndarray,
    returns_val: np.ndarray,
    n_factors: int,
    *,
    max_iter: int = IPCAConfig().max_iter,
    tol: float = 1e-6,
    factor_ridge: float = 1e-6,
    gamma_ridge: float = 1e-6,
    artifact_dir: Path | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    # 中文说明
    # 在各日期观测资产不尽相同的非平衡横截面上拟合 IPCA，再用训练期估计的因子溢价进行预测。
    """Fit IPCA on unbalanced dated cross-sections and forecast with train premiums."""
    return run_ipca_fold_with_library(
        chars_train,
        returns_train,
        chars_val,
        returns_val,
        n_factors=n_factors,
        max_iter=max_iter,
        tol=tol,
        factor_ridge=factor_ridge,
        gamma_ridge=gamma_ridge,
        artifact_dir=artifact_dir,
    )
