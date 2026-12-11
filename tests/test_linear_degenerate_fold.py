# 中文说明
# 线性模型在一个折上允许产生哪些预测，以及什么情况会使运行停止。
#
# 遍历预设的惩罚强度网格，本就要探查超出有效范围的取值。在强惩罚的一端，
# 所有系数都会被压缩为零，模型对每一行都预测同一个截距值。这正是网格要探查、
# 评分层要记录的一种结果：如果某一折的预测没有
# 横截面差异，就无法算出 IC。将 ``n_folds_ic`` 与 ``n_folds`` 并列显示，便能看出这种
# 情况（``case_studies/utils/registry/metrics.py``）。
#
# 此前，二元标签 ``fwd_dir_8h`` 的一种配置在第 0 折出现退化，
# 程序却在该折中止拟合，导致该标签的 28 种配置都没有得到结果。非有限预测值则不同：
# 它意味着数值计算失败，没有可记录的结果，因此仍会使运行停止。
"""What a linear fold is allowed to predict, and what stops the run.

A declared penalty grid exists to be swept past the point where it works. At the strong end a
penalty zeroes every coefficient and the model predicts its intercept on every row, which is a
result the grid is meant to produce and the scoring layer is built to record: a fold with no
cross-sectional variation yields no IC, and ``n_folds_ic`` beside ``n_folds`` is what makes that
visible (``case_studies/utils/registry/metrics.py``).

Aborting the fit on that fold instead cost 28 configurations of the binary label
``fwd_dir_8h`` when one of them went degenerate on fold 0. Non-finite predictions are a different
thing - a numerical failure with nothing to record - and still stop the run.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from case_studies.utils.linear import _fold_predictions


class _Constant:
    # 中文说明
    # 所有系数都已被压缩为零的回归模型。
    """A regression model whose coefficients have all been shrunk away."""

    def __init__(self, value: float = 0.25) -> None:
        self.value = value

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(len(X), self.value, dtype=np.float64)


class _NonFinite:
    def predict(self, X: np.ndarray) -> np.ndarray:
        out = np.linspace(0.0, 1.0, len(X))
        out[0] = np.nan
        return out


class _ConstantProba:
    # 中文说明
    # 对每一行都给出同一组类别概率的分类器。
    """A classifier that assigns every row the same class probabilities."""

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.tile(np.array([0.6, 0.4]), (len(X), 1))


@pytest.fixture
def fold() -> dict[str, np.ndarray | int]:
    return {"fold": 0, "X_val": np.arange(24, dtype=np.float64).reshape(8, 3)}


def _context(task_type: str = "regression", class_values: tuple[int, ...] = (0, 1)):
    return SimpleNamespace(task_type=task_type, class_values=class_values)


def test_constant_regression_predictions_are_returned(fold):
    # 中文说明
    # 遍历惩罚强度时，在强惩罚端出现退化是一种结果，不算失败。
    """The degenerate end of a penalty sweep is a result, not a failure."""
    predictions = _fold_predictions(_Constant(), fold, _context())

    assert predictions.shape == (8,)
    assert np.all(predictions == 0.25)
    assert float(np.std(predictions)) == 0.0


def test_constant_classification_predictions_are_returned(fold):
    # 中文说明
    # 经过概率重映射后，这一点依然成立，而 fwd_dir_8h 此前正是在这一步失败的。
    """The same holds through the probability remap, which is where fwd_dir_8h failed."""
    predictions = _fold_predictions(_ConstantProba(), fold, _context("classification"))

    assert predictions.shape == (8,)
    assert float(np.std(predictions)) == 0.0
    # P(class=1) * 1 + P(class=0) * 0
    assert np.allclose(predictions, 0.4)


def test_non_finite_predictions_still_raise(fold):
    # 中文说明
    # 一旦出现 NaN，后续步骤就没有可记录的结果，因此运行会停止。
    """A NaN has nothing to record downstream, so it stops the run."""
    with pytest.raises(ValueError, match="non-finite"):
        _fold_predictions(_NonFinite(), fold, _context())


def test_varying_predictions_are_unchanged(fold):
    # 中文说明
    # 常规流程保持不变：相同的输入得到相同的输出。
    """The ordinary path is untouched: identical inputs, identical outputs."""

    class _Linear:
        def predict(self, X: np.ndarray) -> np.ndarray:
            return X[:, 0] * 2.0

    predictions = _fold_predictions(_Linear(), fold, _context())

    assert np.allclose(predictions, fold["X_val"][:, 0] * 2.0)
