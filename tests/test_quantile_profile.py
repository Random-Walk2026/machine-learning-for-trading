# 中文说明
# 测试 case_studies/utils/feature_engineering.py 中计算分位组剖面的共享辅助函数。
#
# 测试验证以下行为：
# - 分两步求均值：先在每个决策时点内对资产求均值，再对各决策时点求均值。这样，有报价的资产较多的时点就不会比资产较少的时点权重更高。
#   九个 stage-05 笔记本中有五个曾把所有行合在一起求一次均值。这种做法不会报错，仍会得出剖面，只是权重取决于横截面大小，而非各时点等权。
# - 在每个决策时点内划分分位组。这样，即使某一期整个面板的特征值都偏高，最高分位组也不会被该期的资产占满。
# - 如果某个决策时点的横截面规模低于下限，或不同特征值的个数少于分位组数，就舍弃该时点，不强行拆分并列值。
# - 在超额收益模式下，先从每个标签值中减去所属决策时点的标签均值，再划分分位组。
#
# 八个 stage-05 笔记本调用了这个函数，因此这里一旦出现回归，八个渲染页面就会同时受到影响。
"""Tests for the shared quantile-profile helper in case_studies/utils/feature_engineering.py.

Pins:
- the two averages are taken in order - across assets inside one decision time, then across
  decision times - so a decision time quoting many assets does not outweigh one quoting few.
  Pooling every row into a single average instead was the construction in five of the nine
  stage-05 notebooks, and it is silent: the profile still comes out, weighted by cross-section
  size rather than by time.
- quantiles are assigned inside each decision time, so a period when the whole panel sat high
  does not fill the top quantile with that period's assets.
- a decision time below the cross-section floor, or carrying fewer distinct feature values than
  quantiles, is dropped rather than split on ties.
- the excess-return mode takes the label relative to its own decision time's average before the
  quantiles are formed.

Eight stage-05 notebooks call this, so a regression here is a regression in eight rendered
pages at once.
"""

from __future__ import annotations

from datetime import date, timedelta

import polars as pl
import pytest

from case_studies.utils.feature_engineering import quantile_profile


def _panel(rows: list[tuple[date, str, float, float]]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=["timestamp", "symbol", "feature", "label"], orient="row")


def _two_sessions_of_different_widths() -> pl.DataFrame:
    # 中文说明
    # 一个交易日的横截面较宽，特征有效；另一个交易日的横截面较窄，特征的作用方向反转。
    #
    # 横截面较宽的交易日有 50 项资产，较窄的交易日有 5 项资产，两日分位组剖面的变化幅度相等、方向相反。按行加权，结果由横截面较宽的交易日主导；按交易日加权，两者恰好抵消。
    """One wide session where the feature works, one narrow session where it reverses.

    The wide session carries 50 assets and the narrow one 5, and their profiles are equal
    and opposite. Weighted by row the wide session decides the answer; weighted by session
    the two cancel exactly.
    """
    wide, narrow = date(2020, 1, 2), date(2020, 1, 3)
    rows = []
    for i in range(50):
        rows.append((wide, f"W{i}", float(i), float(i) / 50.0))
    for i in range(5):
        rows.append((narrow, f"N{i}", float(i), -float(i) / 5.0))
    return _panel(rows)


def test_sessions_are_weighted_equally_not_by_cross_section() -> None:
    frame = _two_sessions_of_different_widths()
    profile = quantile_profile(frame, "feature", "label", date_col="timestamp")
    assert profile is not None

    pooled = (
        frame.with_columns(
            ((pl.col("feature").rank().over("timestamp") - 1) / pl.len().over("timestamp") * 5)
            .floor()
            .clip(0, 4)
            .alias("quantile")
        )
        .group_by("quantile")
        .agg(pl.col("label").mean())
        .sort("quantile")["label"]
        .to_list()
    )

    # 这两个交易日的数据特意设为彼此抵消：从最低到最高分位组，横截面较宽的交易日上升 0.8，较窄的交易日下降 0.8。因此，对两个交易日等权的诊断结果显示，该特征的分位组剖面没有任何可利用的形态。
    assert profile.spread == pytest.approx(0.0, abs=1e-9)
    # 把所有行合在一起后，含 50 项资产的交易日权重是含 5 项资产的交易日的十倍，因此反转几乎看不出来，同一特征呈现出清晰的阶梯状上升形态。
    assert pooled[-1] - pooled[0] == pytest.approx(0.6545, abs=1e-3)


def test_quantiles_are_cut_inside_each_decision_time() -> None:
    # 中文说明
    # 交易日之间的整体水平变化不应决定资产落入哪个分位组。
    #
    # 第二个交易日的所有特征值都高于第一个交易日。若在合并样本上分组，第二个交易日的所有资产都会落入靠前的高分位组；若在各交易日内分组，则每个交易日的资产都会分布在全部五个分位组中。
    """A level shift between sessions must not decide which quantile an asset lands in.

    Session two sits entirely above session one. Cut over the pooled sample, every
    session-two asset lands in the top quantiles; cut within the session, each session
    fills all five.
    """
    rows = []
    for offset, base in ((0, 0.0), (1, 100.0)):
        when = date(2020, 1, 2) + timedelta(days=offset)
        for i in range(10):
            rows.append((when, f"S{i}", base + float(i), float(i)))
    frame = _panel(rows)

    profile = quantile_profile(frame, "feature", "label", date_col="timestamp")
    assert profile is not None
    assert profile.periods_used == 2
    # 两个交易日的资产排序相同，因此分位组剖面直接反映了标签值的阶梯形态：分位组 k 包含排名为 2k 和 2k+1 的资产，各组均值依次为 0.5、2.5、4.5、6.5、8.5。
    assert profile.means == pytest.approx([0.5, 2.5, 4.5, 6.5, 8.5])
    assert profile.monotonicity == pytest.approx(1.0)


def test_thin_and_tied_decision_times_are_dropped() -> None:
    # 中文说明
    # 若横截面规模低于下限，或不同取值的个数少于分位组数，就不分组。
    """Below the floor, or with fewer distinct values than quantiles, there is no split."""
    wide = date(2020, 1, 2)
    thin = date(2020, 1, 3)
    tied = date(2020, 1, 6)
    rows = [(wide, f"W{i}", float(i), float(i)) for i in range(10)]
    rows += [(thin, f"T{i}", float(i), float(i)) for i in range(3)]
    rows += [(tied, f"C{i}", 1.0 if i % 2 else 0.0, float(i)) for i in range(10)]
    frame = _panel(rows)

    profile = quantile_profile(frame, "feature", "label", date_col="timestamp")
    assert profile is not None
    assert profile.periods_available == 3
    assert profile.periods_used == 1


def test_a_feature_with_no_usable_decision_time_has_no_profile() -> None:
    rows = [(date(2020, 1, 2), f"A{i}", 1.0, float(i)) for i in range(10)]
    assert quantile_profile(_panel(rows), "feature", "label", date_col="timestamp") is None


def test_min_cross_section_is_a_floor_over_the_quantile_count() -> None:
    rows = [(date(2020, 1, 2), f"A{i}", float(i), float(i)) for i in range(10)]
    frame = _panel(rows)
    assert quantile_profile(frame, "feature", "label", date_col="timestamp") is not None
    assert (
        quantile_profile(frame, "feature", "label", date_col="timestamp", min_cross_section=20)
        is None
    )


def test_excess_mode_removes_the_decision_time_average() -> None:
    # 中文说明
    # 每个分位组的收益都包含当期的共同漂移，能从分组中获取的只有收益差。
    """Every quantile earns the period's drift; only the difference is collectable."""
    rows = []
    for offset, drift in ((0, 0.0), (1, 10.0)):
        when = date(2020, 1, 2) + timedelta(days=offset)
        for i in range(10):
            rows.append((when, f"S{i}", float(i), drift + float(i)))
    frame = _panel(rows)

    raw = quantile_profile(frame, "feature", "label", date_col="timestamp")
    excess = quantile_profile(
        frame, "feature", "label", date_col="timestamp", demean_within_date=True
    )
    assert raw is not None and excess is not None
    # 漂移使各分位组的均值都提高了 5.0，最高组与最低组的均值差保持不变。
    assert raw.means == pytest.approx([5.5, 7.5, 9.5, 11.5, 13.5])
    assert excess.means == pytest.approx([-4.0, -2.0, 0.0, 2.0, 4.0])
    assert excess.spread == pytest.approx(raw.spread)
