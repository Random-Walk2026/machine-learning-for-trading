# 中文说明
# 对根据训练数据计算的超参数进行舍入。
#
# 派生超参数（例如由设计矩阵算出的 Lasso 的 alpha，或由标签标准差算出的 Huber 的 delta）的末几位会因浮点运算路径不同而带有噪声。
# 这种噪声对拟合结果毫无影响，却会让注册表把同一次训练识别为两次不同的训练。
# 在相同配置下，polars 和 pandas 处理交叉验证折的两条路径分别得到 ``0.004286799774493045`` 和 ``0.004286799774493049``，
# 于是注册表为同一个声明的模型记录了两行。
#
# 舍入既在记录该值之前完成，*也*在将其传给估计器之前完成，因此训练标识始终对应实际拟合的模型。
"""Rounding for hyperparameters computed from the training data.

A derived hyperparameter - Lasso's alpha from the design matrix, Huber's delta from the label
standard deviation - carries floating-point path noise in its last digits. The noise is no
difference at all to the fit and two different training identities to the registry: the polars and
pandas fold paths produced ``0.004286799774493045`` and ``0.004286799774493049`` for the same
configuration, and the registry recorded two rows for one declared model.

Rounding happens before the value is recorded *and* before it is passed to the estimator, so the
identity always describes the model that was actually fitted.
"""

from __future__ import annotations

import math
from typing import Any

__all__ = ["DERIVED_PARAM_SIGNIFICANT_DIGITS", "quantize_derived"]

# 舍入粒度远小于拟合结果能分辨的最小差异，又远大于噪声幅度。
DERIVED_PARAM_SIGNIFICANT_DIGITS = 12


def quantize_derived(value: Any) -> Any:
    # 中文说明
    # 对由数据推导出的浮点数进行舍入，只保留有意义的数位。
    """Round a data-derived float to the digits that carry information."""
    if not isinstance(value, float) or value == 0.0 or not math.isfinite(value):
        return value
    magnitude = math.floor(math.log10(abs(value)))
    return round(value, DERIVED_PARAM_SIGNIFICANT_DIGITS - 1 - magnitude)
