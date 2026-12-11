# 中文说明
# 安慰剂基准的标的范围不得取决于传入数据框的列顺序。
#
# `run_placebo_benchmark` 使用 `rng.choice(n_symbols, ...)` 抽取的是列的位置，因此随机投资组合持有哪些标的，原先取决于 `daily_returns_wide` 的列顺序。调用方使用 `pivot` 构建该数据框时，各标的按首次出现的顺序排列。这个顺序取决于读入的 parquet 文件，而非代码。因此，如果按不同的行顺序重新生成上游产物，即使使用相同的随机种子，用来与策略比较的基准分布也会悄然改变，而固定的种子却让人以为分布也已固定。
"""The placebo universe must not depend on the column order of the frame it was handed.

`run_placebo_benchmark` draws COLUMN POSITIONS with `rng.choice(n_symbols, ...)`, so which
symbols a random book holds was decided by the order of `daily_returns_wide`. A caller
building that frame with `pivot` gets first-appearance order, which is a property of the
parquet it read rather than of any code - so regenerating an upstream artifact in a
different row order silently changed the distribution the strategy is compared against,
at the same seed, with the seed making it look pinned.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from case_studies.utils.factor_attribution import run_placebo_benchmark


def _universe(seed: int = 0, n_symbols: int = 12, n_days: int = 300):
    dates = pd.bdate_range("2020-01-01", periods=n_days)
    rng = np.random.default_rng(seed)
    symbols = [f"S{i:02d}" for i in range(n_symbols)]
    # 给各标的设定不同的平均收益率，使持有不同标的集合的投资组合具有不同的收益率：如果各列完全相同，测试就无法区分这两种列顺序。
    rets = pd.DataFrame(
        rng.standard_normal((n_days, n_symbols)) * 0.01 + np.linspace(-0.002, 0.002, n_symbols),
        index=dates,
        columns=symbols,
    )
    factors = pd.DataFrame(
        rng.standard_normal((n_days, 6)) * 0.005,
        index=dates,
        columns=["mkt_rf", "smb", "hml", "rmw", "cma", "mom"],
    )
    factors["rf"] = 0.0
    return rets, factors


def test_a_shuffled_column_order_gives_the_same_placebo_distribution() -> None:
    rets, factors = _universe()
    shuffled = rets[list(reversed(rets.columns))]

    a = run_placebo_benchmark(rets, factors, n_sims=40, top_k=3, seed=42)
    b = run_placebo_benchmark(shuffled, factors, n_sims=40, top_k=3, seed=42)

    assert a["alpha_ann_mean"] == pytest.approx(b["alpha_ann_mean"])
    assert a["alpha_ann_std"] == pytest.approx(b["alpha_ann_std"])
    assert a["r_squared_mean"] == pytest.approx(b["r_squared_mean"])


def test_the_sorted_order_is_the_one_that_is_kept() -> None:
    # 中文说明
    # 目前的两个调用方传入的列都已排序，因此修复不能改变它们的计算结果。
    #
    # 重新排序后必须得到这两个调用方原有的顺序，不能另选第三种标准顺序。否则，整套材料中的每个安慰剂基准数值都会因修复一个原本未影响它们的缺陷而改变。
    """Both current callers pass sorted columns, so the fix must not move their numbers.

    Reordering has to converge on the order those callers already had, not on some third
    canonical form - otherwise every placebo figure in the corpus moves for a defect that
    was not reaching them.
    """
    rets, factors = _universe()
    assert list(rets.columns) == sorted(rets.columns)

    a = run_placebo_benchmark(rets, factors, n_sims=40, top_k=3, seed=42)
    b = run_placebo_benchmark(
        rets[list(reversed(rets.columns))], factors, n_sims=40, top_k=3, seed=42
    )

    assert a["alpha_ann_mean"] == pytest.approx(b["alpha_ann_mean"])


def test_a_dropped_all_nan_column_does_not_shift_the_rest() -> None:
    # 中文说明
    # `dropna(axis=1, how='all')` 在排序前执行，因此全为空值的标的不能挤占其他标的位置：它会从标的范围中移除，不会改用相邻标的的名称。
    """`dropna(axis=1, how='all')` runs before the sort, so an empty symbol must not
    displace the others - it is removed from the universe, not renamed into a neighbour."""
    rets, factors = _universe()
    with_hole = rets.copy()
    with_hole["S05"] = np.nan

    a = run_placebo_benchmark(with_hole, factors, n_sims=40, top_k=3, seed=42)
    b = run_placebo_benchmark(
        with_hole[list(reversed(with_hole.columns))], factors, n_sims=40, top_k=3, seed=42
    )

    assert a["alpha_ann_mean"] == pytest.approx(b["alpha_ann_mean"])
