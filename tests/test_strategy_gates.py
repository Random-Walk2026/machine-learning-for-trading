# 中文说明
# 针对主流程中发布否决条件辅助函数的回归测试，这些函数位于
# ``case_studies.utils.strategy_analysis``。
#
# 这些条件决定每个案例研究能否发布。相关函数
# 接受 ``float | None``，但传入的值来自注册库。
# 如果无法计算配对自助法结果（即
# ``backtest_paired_metrics`` 中没有相应记录），传入的值是 ``NaN`` 而非 ``None``。
# 由于与 ``NaN`` 的各项比较均为 ``False``，若不先检查 ``NaN``，
# 函数就会悄然返回 ``pass`` / ``straddles_zero``，而非 ``no_data``，
# 从而错误放行缺乏留出集证据的策略。``_missing`` 检查
# 对 ``NaN`` 和 ``None`` 一视同仁，这些测试锁定了这一行为。
"""Regression tests for the spine kill-gate helpers in
``case_studies.utils.strategy_analysis``.

These gates decide publication go/no-go for each case study. The functions
accept ``float | None`` but the values reaching them come from the registry,
where a paired bootstrap that could not be computed (no row in
``backtest_paired_metrics``) surfaces as ``NaN`` rather than ``None``. Because
every comparison against ``NaN`` is ``False``, an unguarded ``NaN`` silently
falls through to ``pass`` / ``straddles_zero`` instead of ``no_data`` — a
false green light on a strategy with no holdout evidence. The ``_missing``
guard treats ``NaN`` exactly like ``None``; these tests pin that behavior.
"""

import math

import pytest

from case_studies.utils import strategy_analysis as sa

NAN = math.nan


class TestCIStatus:
    @pytest.mark.parametrize("lo,hi", [(None, 1.0), (1.0, None), (None, None)])
    def test_none_bounds_are_no_data(self, lo, hi):
        assert sa.ci_status(lo, hi) == "no_data"

    @pytest.mark.parametrize("lo,hi", [(NAN, 1.0), (1.0, NAN), (NAN, NAN)])
    def test_nan_bounds_are_no_data(self, lo, hi):
        # 回归测试：过去未检查 NaN 时，函数会返回 "straddles_zero"。
        assert sa.ci_status(lo, hi) == "no_data"

    def test_excludes_zero_positive(self):
        assert sa.ci_status(0.5, 1.5) == "excludes_zero_strong"

    def test_excludes_zero_negative(self):
        assert sa.ci_status(-1.5, -0.5) == "excludes_zero_strong"

    def test_straddles_zero(self):
        assert sa.ci_status(-0.5, 0.5) == "straddles_zero"


class TestGate1:
    def test_none_is_no_data(self):
        assert sa.gate1_validation_sharpe_geq_zero(None) == "no_data"

    def test_nan_is_no_data(self):
        # 回归测试：过去未检查 NaN 时，函数会返回 "fail"。
        assert sa.gate1_validation_sharpe_geq_zero(NAN) == "no_data"

    def test_nonnegative_passes(self):
        assert sa.gate1_validation_sharpe_geq_zero(0.0) == "pass"
        assert sa.gate1_validation_sharpe_geq_zero(0.1) == "pass"

    def test_negative_fails(self):
        assert sa.gate1_validation_sharpe_geq_zero(-0.1) == "fail"


class TestGate2:
    def test_no_data_status_is_no_data(self):
        assert sa.gate2_holdout_diff_not_excludes_zero_negatively("no_data", 0.5) == "no_data"

    def test_none_diff_is_no_data(self):
        assert (
            sa.gate2_holdout_diff_not_excludes_zero_negatively("straddles_zero", None) == "no_data"
        )

    @pytest.mark.parametrize("status", ["straddles_zero", "excludes_zero_strong"])
    def test_nan_diff_is_no_data(self, status):
        # 回归测试：过去未检查值为 NaN 的差值时，函数会返回 "pass"，
        # 错误放行从未计算过留出集配对指标的策略。
        assert sa.gate2_holdout_diff_not_excludes_zero_negatively(status, NAN) == "no_data"

    def test_strong_negative_fails(self):
        assert (
            sa.gate2_holdout_diff_not_excludes_zero_negatively("excludes_zero_strong", -0.5)
            == "fail"
        )

    def test_strong_positive_passes(self):
        assert (
            sa.gate2_holdout_diff_not_excludes_zero_negatively("excludes_zero_strong", 0.5)
            == "pass"
        )

    def test_straddles_zero_passes(self):
        assert sa.gate2_holdout_diff_not_excludes_zero_negatively("straddles_zero", -0.5) == "pass"


def test_gate_passes_maps_no_data_to_none():
    # no_data 必须序列化为 None，绝不能被强制转换为 True。
    assert sa.gate_passes("pass") is True
    assert sa.gate_passes("fail") is False
    assert sa.gate_passes("no_data") is None
