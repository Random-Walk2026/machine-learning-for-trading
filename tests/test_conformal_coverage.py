# 中文说明
# 笔记本输出的覆盖率是针对哪个估计器测得的。
#
# 这个数值描述的是 `conformal_weighted` 用来确定头寸大小的估计器 `walk_forward_widths`。它按标的分别校准，样本不足时回退到合并样本，使用 `t - h` 时已知的全部数据校准，并按 `interpolation="higher"` 取分位数。以往，这个数值描述的是另一个估计器，其规则在四个方面都不同：对所有标的合并计算一个分位数，在最早的折上确定后便固定不变，不设隔离期，并采用精确的次序统计量。下面的每项测试都能区分这两个估计器。
"""What the coverage figure a notebook prints is measured on.

The figure describes the estimator `conformal_weighted` sizes positions with -
`walk_forward_widths`, per symbol with a pooled fallback, calibrated on everything known at
`t - h`, quantile at `interpolation="higher"`. It used to describe a second estimator built to
different rules in all four respects: one pooled quantile over every symbol, fixed on the
earliest fold, no embargo, exact order statistic. Each test below separates the two.
"""

from __future__ import annotations

import polars as pl
import pytest

from case_studies.utils.conformal import (
    walk_forward_conformal_coverage,
    walk_forward_widths,
)


def _panel(residuals: dict[str, list[float]]) -> pl.DataFrame:
    # 中文说明
    # 每个（日期，标的）组合占一行，`y_true - y_score` 与 `residuals` 指定的残差完全一致。
    #
    # 每个标的的步数相同，因此对每个标的而言，按日排列的时间网格就是行索引，隔离 h 步就是往前推 h 天。`y_score` 逐步增大，使实际结果具有一定的离散程度，便于以此为基准报告区间宽度。`fold_id` 将时间靠后的半段标为 0，因此按折编号判断先后顺序，就会把这个面板的前后两半看反。
    """One row per (day, symbol), with `y_true - y_score` exactly as `residuals` says.

    Every symbol supplies the same number of steps, so the day grid is the row index and an
    embargo of h steps is h days back. `y_score` ramps so the outcomes have a spread for the
    width to be reported against, and `fold_id` labels the later half 0: a reader that takes
    fold ids for chronological order gets this panel backwards.
    """
    lengths = {len(values) for values in residuals.values()}
    assert len(lengths) == 1, "every symbol supplies the same number of steps"
    steps = lengths.pop()
    days = [f"2020-{1 + step // 28:02d}-{1 + step % 28:02d}" for step in range(steps)]
    scores = [float(step) / steps for step in range(steps)]
    return pl.DataFrame(
        {
            "timestamp": [day for day in days for _ in residuals],
            "symbol": [symbol for _ in days for symbol in residuals],
            "y_true": [
                scores[step] + residuals[symbol][step]
                for step in range(steps)
                for symbol in residuals
            ],
            "y_score": [scores[step] for step in range(steps) for _ in residuals],
            "fold_id": [1 if step < steps // 2 else 0 for step in range(steps) for _ in residuals],
        }
    )


def _widths(panel: pl.DataFrame, **kwargs) -> pl.DataFrame:
    prepared = panel.with_columns(abs_resid=(pl.col("y_true") - pl.col("y_score")).abs())
    return walk_forward_widths(prepared, id_col="symbol", context="test", **kwargs)


# 一个标的波动平缓，另一个标的的区间宽度大一个数量级。是否合并样本会影响投资组合：`compute_conformal_weights` 在每个时间戳分别对多头和空头的 1/width 做归一化，因此只有标的*之间*的宽度差异会保留下来，而合并计算分位数恰好消除了这一维度的差异。
TWO_SCALES = {"CALM": [0.1] * 80, "WILD": [10.0] * 80}


def test_a_symbol_is_sized_on_its_own_residuals_once_it_has_enough_of_them() -> None:
    widths = _widths(_panel(TWO_SCALES), alpha=0.2, min_calibration_n=30, embargo_steps=1)
    own = widths.filter(pl.col("calibration_scope") == "symbol")

    by_symbol = {
        symbol: values for symbol, values in own.group_by("symbol").agg(pl.col("width")).iter_rows()
    }
    assert by_symbol["CALM"] == pytest.approx([0.2] * len(by_symbol["CALM"]))
    assert by_symbol["WILD"] == pytest.approx([20.0] * len(by_symbol["WILD"]))


def test_the_pooled_quantile_is_the_fallback_and_not_the_rule() -> None:
    # 中文说明
    # 合并两个标的计算的宽度始终为 20.0。只有在 CALM 自身的残差尚未达到 30 个时，这才是 CALM 应取的宽度。旧算法自始至终都为 CALM 报告 20.0，而按标的单独估计时，CALM 绝不会得到这个数值。
    """A pooled width over both symbols is 20.0 everywhere, which is CALM's answer only until
    CALM has 30 residuals of its own. Reporting 20.0 for CALM throughout is the reading this
    replaced, and it is the one number a per-symbol estimator never produces for CALM.
    """
    widths = _widths(_panel(TWO_SCALES), alpha=0.2, min_calibration_n=30, embargo_steps=1)
    calm = widths.filter(pl.col("symbol") == "CALM")

    pooled_widths = calm.filter(pl.col("calibration_scope") == "pooled")["width"].to_list()
    assert pooled_widths == pytest.approx([20.0] * len(pooled_widths))
    assert calm.filter(pl.col("calibration_scope") == "symbol").height > 0

    # 把预热所需的样本数提高到任何单个标的都达不到的水平，每次决策就都会回退到合并样本。这正是回退机制的用途：配置头寸时不会漏掉任何标的。
    pooled_only = _widths(_panel(TWO_SCALES), alpha=0.2, min_calibration_n=100, embargo_steps=1)
    assert pooled_only["calibration_scope"].unique().to_list() == ["pooled"]
    pooled = pooled_only["width"].to_list()
    assert pooled == pytest.approx([20.0] * len(pooled))


def test_a_residual_the_decision_could_not_have_known_does_not_calibrate_it() -> None:
    # 中文说明
    # 隔离期等于标签的预测期限，而旧估计器没有设置隔离期。
    #
    # 所有较大的残差都出现在面板的最后四步。隔离期为一步时，这些残差会参与最后几次决策的校准；隔离期为二十步时，它们不参与任何决策的校准，因此两种设置得到的宽度必然不同。
    """The embargo is the label horizon, and the estimator this replaced had none.

    Every large residual sits in the last four steps of the panel. At an embargo of one step
    they reach the final decisions; at twenty they reach none, and the widths must differ.
    """
    residuals = [0.1] * 76 + [9.0] * 4
    panel = _panel({"AAA": list(residuals), "BBB": list(residuals)})

    near = walk_forward_conformal_coverage(panel, embargo_steps=1, levels=(0.90,))[0]
    far = walk_forward_conformal_coverage(panel, embargo_steps=20, levels=(0.90,))[0]

    assert near["mean_interval_width_frac_std"] > far["mean_interval_width_frac_std"]
    # 隔离期越长，完全无法校准的决策也越多。
    assert far["n_uncalibrated"] > near["n_uncalibrated"]
    assert far["n_test"] < near["n_test"]


def test_the_width_is_twice_a_residual_the_calibration_set_attains() -> None:
    # 中文说明
    # 确定头寸大小时采用 `interpolation="higher"`，因此不会出现插值算出的分位数。
    #
    # 一半残差为 0.1，另一半为 5.0，因此每个宽度要么是 0.2，要么是 10.0，绝不会取两者之间的值，而线性插值计算分位数会产生这样的中间值。
    """`interpolation="higher"` is the sizing rule, so no interpolated quantile appears.

    Half the residuals are 0.1 and half are 5.0, so every width is 0.2 or 10.0 - never
    something between them, which a linear-interpolation quantile would produce.
    """
    residuals = [0.1] * 40 + [5.0] * 40
    widths = _widths(_panel({"AAA": residuals}), alpha=0.2, min_calibration_n=30, embargo_steps=1)

    distinct = sorted({round(width, 9) for width in widths["width"].to_list()})
    assert distinct == pytest.approx([0.2, 10.0])


def test_every_decision_is_either_measured_or_reported_as_uncalibrated() -> None:
    # 中文说明
    # 报告覆盖率时，既要说明统计了哪些决策，也要说明有多少决策未纳入统计。
    #
    # 在预热阶段，最早的决策没有可用于校准的残差。把它们计为未覆盖会低估覆盖率，计为已覆盖则会高估覆盖率，因此两类都不计入：将它们从 `n_test` 中排除，单独报告。
    """A coverage figure describes what it covers and says how much it does not.

    The warm-up leaves the earliest decisions with no eligible residual. Counting them as
    missed would understate coverage and counting them as covered would overstate it, so they
    are neither: they are excluded from `n_test` and reported separately.
    """
    panel = _panel(TWO_SCALES)
    row = walk_forward_conformal_coverage(panel, embargo_steps=1, levels=(0.80,))[0]

    assert row["n_test"] + row["n_uncalibrated"] == panel.height
    assert row["n_uncalibrated"] > 0


def test_a_panel_with_no_entity_column_is_refused() -> None:
    # 中文说明
    # 按标的校准需要知道每条记录属于哪个标的；旧实现的缺陷正是在缺少这一信息时悄然改用合并样本。现在会拒绝缺少标的列的数据产物，不再合并计算覆盖率。
    """Per-symbol calibration needs to know the symbol, and pooling silently instead is the
    defect this replaced. An artifact without one is refused rather than measured pooled.
    """
    panel = _panel({"AAA": [0.1] * 80}).drop("symbol")
    with pytest.raises(ValueError, match="no canonical entity column"):
        walk_forward_conformal_coverage(panel, embargo_steps=1, levels=(0.80,))


def test_a_lag_below_one_step_is_refused() -> None:
    # 中文说明
    # 覆盖率衡量的是确定头寸大小的估计器，因此沿用该估计器的最小滞后步数。
    #
    # 如果用某次决策自身的残差来校准决定其头寸大小的区间宽度，报告的覆盖率就会是任何配置器都无法达到的，因此 `compute_conformal_widths` 拒绝生成这样的宽度。这里出于同样的原因拒绝零步滞后，并非因为预测期限表不允许零值。表中 `us_firm_characteristics` 的值就是零，`sizing_conformal_lag` 会将它转换为决策实际需要的一步滞后。
    """The figure measures the sizing estimator, so it takes that estimator's floor.

    A width calibrated on the residual of the decision it sizes would report coverage that no
    allocator could achieve, and `compute_conformal_widths` refuses to produce one. Zero is
    refused here for the same reason and not because the horizon table says zero is impossible -
    it says zero for `us_firm_characteristics`, and `sizing_conformal_lag` is what turns that
    into the one step a decision actually needs.
    """
    for lag in (-1, 0):
        with pytest.raises(ValueError, match="the decision it sizes"):
            walk_forward_conformal_coverage(_panel(TWO_SCALES), embargo_steps=lag)
