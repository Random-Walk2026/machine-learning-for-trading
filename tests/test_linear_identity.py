# 中文说明
# 线性模型运行器的声明版本，以及它应当容纳的浮点噪声。
#
# 每个线性模型的训练标识都使用 ``LINEAR_RUNNER_VERSION``，取代
# ``linear.py`` 的 SHA-256 摘要。用摘要并不可行，改一条注释就会使所有已登记的线性模型结果失效。
# 而声明的版本是否可信，取决于如何验证它，这正是本文件的作用。
"""The linear runner's declared version, and the float noise it is meant to absorb.

``LINEAR_RUNNER_VERSION`` sits in every linear training identity in place of a SHA-256 of
``linear.py``. The digest was unworkable - it made a comment invalidate every registered linear
result - but a declared version is only worth what checks it, which is this file.
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import Lasso, Ridge

from case_studies.utils.folds import clear_memo, prepare_raw_folds, standardized_fold
from case_studies.utils.linear import (
    DERIVED_PARAM_SIGNIFICANT_DIGITS,
    LINEAR_RUNNER_VERSION,
    _quantize_derived,
    _source_identity,
)
from utils.modeling import resolve_linear_params

from .test_folds import SPLITS, _dataset

PINNED_VERSION = 1
# 保存三个系数本身，而不是它们的字节摘要。对
# `coef_.tobytes()` 计算 SHA-256 时，连最后一个比特也要完全匹配，而使用不同的 LAPACK
# 求解岭回归时，最后一个比特可能不同。本文件中的测试在本地通过，却在
# CI 运行器上因第 13 位有效数字的噪声而失败，这恰好就是模块文档字符串所说的
# 应当容纳的噪声。对标量，`derived_params` 已能区分噪声和实际变化。
# 对数组，三个浮点数和明确给出的容差也能做到这一点。
# 运行器一旦发生实质性变化，系数的变动幅度会比
# 1e-9 大几个数量级。
PINNED_RIDGE_COEFFICIENTS = (
    0.00038760841870323333,
    -0.00026657319533138007,
    -0.0001506637077594966,
)
PINNED_LASSO_ALPHA = 0.000197181801558


@pytest.fixture(autouse=True)
def _clean_memo():
    clear_memo()
    yield
    clear_memo()


@pytest.fixture
def fold():
    return standardized_fold(prepare_raw_folds(_dataset(), SPLITS, use_cache=False)[0])


class TestQuantizingADerivedParameter:
    # 中文说明
    # 本测试针对这样一个缺陷：两条路径计算同一个 alpha，结果的最后两位数字却不同，
    # 导致训练标识发生变化，拟合结果却毫无变化。
    """The defect this exists for: two paths computed the same alpha and disagreed in the last
    two digits, which moved the training identity while changing nothing about the fit."""

    def test_the_two_values_that_forked_an_identity_now_agree(self) -> None:
        assert _quantize_derived(0.004286799774493045) == _quantize_derived(0.004286799774493049)

    def test_a_difference_the_fit_would_notice_survives(self) -> None:
        assert _quantize_derived(0.004286) != _quantize_derived(0.004287)

    @pytest.mark.parametrize("magnitude", [1e-9, 1e-3, 1.0, 1e3, 1e9])
    def test_the_resolution_is_relative_not_absolute(self, magnitude: float) -> None:
        # 中文说明
        # 按每折退化阈值的一定比例计算 alpha 时，不同案例所得的值可相差几个数量级，
        # 因此按固定小数位数舍入会把较小的 alpha 直接舍入为零。
        """A fraction of a fold's degeneracy threshold spans orders of magnitude across case
        studies, so rounding to a fixed number of decimals would erase small alphas entirely."""
        value = 1.234567890123456 * magnitude
        quantized = _quantize_derived(value)

        assert quantized != 0.0
        assert abs(quantized - value) / value < 10.0 ** -(DERIVED_PARAM_SIGNIFICANT_DIGITS - 1)

    def test_values_that_are_not_derived_floats_pass_through(self) -> None:
        assert _quantize_derived(0.0) == 0.0
        assert _quantize_derived(42) == 42
        assert _quantize_derived("auto") == "auto"
        assert _quantize_derived(None) is None

    def test_a_non_finite_value_is_not_rounded(self) -> None:
        assert np.isnan(_quantize_derived(float("nan")))
        assert np.isinf(_quantize_derived(float("inf")))


class TestWhatEntersTheIdentity:
    def test_the_identity_declares_versions_rather_than_source_digests(self) -> None:
        # 中文说明
        # 这里若出现长度为 64 的十六进制字符串，就说明又用上了源码哈希方案。
        """A 64-character hex string here means the source-hashing scheme came back."""
        identity = _source_identity()

        assert identity["linear_runner"] == LINEAR_RUNNER_VERSION
        assert not any(isinstance(value, str) and len(value) == 64 for value in identity.values())

    def test_it_covers_both_the_runner_and_the_shared_preparation(self) -> None:
        # 中文说明
        # 数据准备在本模块之外完成，却决定了每次拟合使用的数组。
        """Preparation lives outside this module but decides the arrays every fit sees."""
        assert {"linear_runner", "fold_preparation", "preprocessing"} <= set(_source_identity())


class TestTheDeclaredVersion:
    # 中文说明
    # 如果下面两个基准值中的任意一个发生变化，线性模型运行器产生的结果就与当前版本下
    # 每条登记记录所声明的结果不符。请在同一次提交中递增 ``LINEAR_RUNNER_VERSION``
    # 并更新基准值。
    """If either pin below moves, the linear runner produces different results than every row
    registered under the current version claims. Bump ``LINEAR_RUNNER_VERSION`` and update the
    pins in the same commit."""

    def test_the_declared_version_matches_what_this_file_pins(self) -> None:
        assert LINEAR_RUNNER_VERSION == PINNED_VERSION

    def test_a_fixed_alpha_fit_reproduces_its_pinned_coefficients(self, fold) -> None:
        model = Ridge(alpha=1.0, random_state=42).fit(fold["X_train"], fold["y_train"])

        np.testing.assert_allclose(
            model.coef_,
            PINNED_RIDGE_COEFFICIENTS,
            rtol=1e-9,
            err_msg=(
                "the linear runner now fits different coefficients; bump "
                "LINEAR_RUNNER_VERSION in case_studies/utils/linear.py and update this pin "
                "in the same commit"
            ),
        )

    def test_a_derived_alpha_reproduces_its_pinned_value(self, fold) -> None:
        config = {"model_class": "Lasso", "params": {"alpha_frac": 0.5}}
        resolved = resolve_linear_params(config, fold["X_train"], fold["y_train"])

        assert _quantize_derived(resolved["alpha"]) == PINNED_LASSO_ALPHA

    def test_the_quantized_alpha_is_what_the_estimator_is_given(self, fold) -> None:
        # 中文说明
        # 记录的标识必须对应实际拟合的模型，不能指向参数仅仅相近的模型。
        """The recorded identity has to describe the model that was fitted, not a neighbour."""
        config = {"model_class": "Lasso", "params": {"alpha_frac": 0.5}}
        resolved = resolve_linear_params(config, fold["X_train"], fold["y_train"])
        quantized = _quantize_derived(resolved["alpha"])

        model = Lasso(alpha=quantized).fit(fold["X_train"], fold["y_train"])

        assert model.get_params()["alpha"] == quantized
