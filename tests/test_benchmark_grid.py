# 中文说明
# 提交到仓库的基准序列必须采用与其指标年化频率一致的时间网格。
#
# nasdaq100_microstructure 基准按 15 分钟网格构建，年化时却采用了
# ``periods_per_year: 252``，导致正确的年化指标应为报告值的 ``sqrt(6537/252)`` = 5.1x。由于
# 回测器在计算任何指标之前都会先将数据聚合到日频，
# ``18_strategy_analysis`` 中的每项比较都按同一倍数夸大了策略的相对表现。三个标签各自对应的文件
# 还存储了同一条序列：``fwd_ret_5m.parquet`` 和 ``fwd_ret_15m.parquet`` 中的数据帧
# 逐字节相同，因此 5 分钟策略用的却是 15 分钟基准。
#
# 请使用 ``scripts/build_benchmark.py`` 重新生成这些文件，不要直接编辑。
"""The committed benchmark must live on the grid its metrics are annualized for.

The nasdaq100_microstructure benchmark was built on a 15-minute grid and annualized at
``periods_per_year: 252``, which understated it by ``sqrt(6537/252)`` = 5.1x. Because the
backtester aggregates to daily before it measures anything, every comparison in
``18_strategy_analysis`` flattered the strategy by that factor. The three per-label files
were also the same series: ``fwd_ret_5m.parquet`` and ``fwd_ret_15m.parquet`` were
byte-identical frames, so a 5-minute strategy was measured against a 15-minute benchmark.

Regenerate with ``scripts/build_benchmark.py`` rather than editing these files.
"""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import pytest

REPO = Path(__file__).resolve().parents[1]
BENCHMARKS = sorted((REPO / "case_studies").glob("*/benchmark/*.json"))


def _ids(paths):
    return [f"{p.parents[1].name}/{p.stem}" for p in paths]


@pytest.mark.parametrize("meta_path", BENCHMARKS, ids=_ids(BENCHMARKS))
def test_benchmark_is_one_row_per_session(meta_path: Path) -> None:
    # 中文说明
    # 按日频年化需要日频序列，每个日历日期一行。
    """A daily annualization needs a daily series: one row per calendar date."""
    frame = pl.read_parquet(meta_path.with_suffix(".parquet"))
    ts = frame["timestamp"]
    # 不同时间戳的数量等于行数说明不了什么，因为每根日内 K 线都有
    # 唯一的时间戳。需要验证的是每个日历日期只有一行。
    dates = ts if ts.dtype == pl.Date else ts.dt.date()
    assert dates.n_unique() == frame.height, (
        f"{meta_path.parent.parent.name}/{meta_path.stem}: {frame.height} rows over "
        f"{dates.n_unique()} distinct dates, so this is an intraday series. Its metrics "
        f"are annualized at periods_per_year, which the backtester applies to a daily "
        f"grid - the two are not comparable. Rebuild with scripts/build_benchmark.py."
    )


@pytest.mark.parametrize("meta_path", BENCHMARKS, ids=_ids(BENCHMARKS))
def test_benchmark_metrics_describe_their_own_parquet(meta_path: Path) -> None:
    # 中文说明
    # ``n_periods`` 必须等于文件中的实际行数。
    """``n_periods`` must count the rows actually in the file."""
    meta = json.loads(meta_path.read_text())
    frame = pl.read_parquet(meta_path.with_suffix(".parquet"))
    overall = meta.get("by_period", {}).get("overall")
    if overall is None or overall.get("n_periods") is None:
        pytest.skip("no stratified overall block")
    assert overall["n_periods"] == frame.height, (
        f"{meta_path.stem}: JSON says {overall['n_periods']} periods, parquet has "
        f"{frame.height} rows."
    )


def test_labels_of_one_case_study_do_not_share_a_benchmark_series() -> None:
    # 中文说明
    # 两个标签在日频网格上的数据可以一致，但不能靠共用同一个日内数据帧来达到这种一致。
    #
    # 提交到仓库的 nasdaq 文件之所以完全相同，是因为三个文件存的都是同一条 15 分钟
    # 序列，并非各标签的数据确实重合。日频数据帧完全相同没有问题。
    # 有问题的是，数据帧完全相同，各自的 JSON 却声明预测期限不同，而且采用的还是
    # 非日频网格。第一个测试已经排除了这种网格。此处检验的条件更宽松：
    # 提交到仓库的每对数据文件与元数据文件至少在期数上要一致。
    """Two labels may agree on a daily grid, but not by holding the same intraday frame.

    The committed nasdaq files were identical because all three were the same 15-minute
    series, not because the labels genuinely coincide. Identical daily frames are fine;
    what is not fine is identical frames whose own JSONs claim different horizons AND a
    non-daily grid, which the first test already rejects. This pins the weaker property
    that every committed pair is at least consistent about its period count.
    """
    by_cs: dict[str, list[Path]] = {}
    for p in BENCHMARKS:
        by_cs.setdefault(p.parents[1].name, []).append(p)
    for cs, paths in by_cs.items():
        heights = {p.stem: pl.read_parquet(p.with_suffix(".parquet")).height for p in paths}
        metas = {p.stem: json.loads(p.read_text()) for p in paths}
        for stem, h in heights.items():
            declared = metas[stem].get("by_period", {}).get("overall", {}).get("n_periods")
            assert declared in (None, h), f"{cs}/{stem}: {declared} declared against {h} rows"


# --------------------------------------------------------------------------------------
# 拆股处理。NASDAQ-100 分钟数据档案保存的是未复权的 `last_trade_price`，因此
# 相邻收盘价算出的收益率会包含公司行动的影响：AAPL 在 2020-08-28 收于 499.23，
# 在 2020-08-31 收于 129.04，TSLA 则在三天后按 5:1 拆股。两次拆股都发生在
# 验证窗口内，直接按原始价格计算，当日收益率分别为 -74% 和 -80%。
# --------------------------------------------------------------------------------------

import sys

sys.path.insert(0, str(REPO / "scripts"))


def _one_symbol(dates, closes, *, factor=None):
    return pl.DataFrame(
        {
            "symbol": ["X"] * len(dates),
            "date": dates,
            "close": closes,
            "adj_close": closes if factor is None else [c * f for c, f in zip(closes, factor)],
            "adj_factor": [None] * len(dates) if factor is None else factor,
        }
    )


def test_a_four_for_one_split_is_not_a_loss_when_a_factor_covers_it() -> None:
    # 中文说明
    # `close * adj_factor` 在拆股前后必须保持连续。
    """`close * adj_factor` must be continuous through the split."""
    import datetime as dt

    from build_benchmark import _equal_weight_daily

    dates = [dt.date(2020, 8, 27), dt.date(2020, 8, 28), dt.date(2020, 8, 31)]
    # 投资价值保持不变，随后按 4:1 拆股：未复权价格降至原来的四分之一，复权因子增至原来的四倍。
    frame = _one_symbol(dates, [500.0, 500.0, 125.0], factor=[8.0, 8.0, 32.0])
    ew = _equal_weight_daily(frame)
    assert ew.height == 2
    assert ew["ew_return"].abs().max() < 1e-9, (
        f"an unchanged investment value produced a return of {ew['ew_return'].to_list()}"
    )


def test_a_split_in_an_unadjusted_symbol_leaves_the_cross_section() -> None:
    # 中文说明
    # 没有可用的复权因子时，应剔除拆股当日的数据，不将其计入收益。
    """With no factor available, the split session is dropped rather than counted."""
    import datetime as dt

    from build_benchmark import _equal_weight_daily

    dates = [dt.date(2020, 8, 27), dt.date(2020, 8, 28), dt.date(2020, 8, 31)]
    frame = _one_symbol(dates, [500.0, 500.0, 125.0])
    ew = _equal_weight_daily(frame)
    assert ew.height == 1, f"expected the split session to be dropped, got {ew.to_dicts()}"
    assert abs(ew["ew_return"][0]) < 1e-9


def test_a_genuine_crash_is_not_mistaken_for_a_split() -> None:
    # 中文说明
    # 当日收益率为 -40% 属于价格波动，并非公司行动，必须将该交易日保留在面板数据中。
    """A -40% session is a move, not a corporate action, and must stay in the panel."""
    import datetime as dt

    from build_benchmark import _equal_weight_daily

    dates = [dt.date(2020, 3, 11), dt.date(2020, 3, 12)]
    frame = _one_symbol(dates, [100.0, 60.0])
    ew = _equal_weight_daily(frame)
    assert ew.height == 1, "a genuine -40% session was dropped as a split"
    assert ew["ew_return"][0] == pytest.approx(-0.4)


def test_a_factor_coverage_boundary_produces_no_return() -> None:
    # 中文说明
    # 复权价格与未复权价格的尺度不同，绝不能相除。
    #
    # 如果逐行回退到未复权收盘价，那么当某个标的的复权因子开始有值、
    # 不再有值或中途缺失时，就会把复权价格和未复权价格相除。即使收盘价
    # 一直为 100，若复权因子为 [8, null, 8]，算出的收益率也会先是 -87.5%，再是 +700%。
    # 排查剩余拆股情形的筛选也发现不了这一问题，因为未复权价格之比恰好为 1。
    """Adjusted and raw prices are different scales and must never divide one another.

    Falling back to the raw close per row means a symbol whose factor coverage starts,
    ends, or has a hole divides an adjusted price by an unadjusted one. Unchanged closes
    of 100 with factors [8, null, 8] would read as -87.5% then +700%, and the residual
    split screen cannot catch it because the raw ratio is exactly 1.
    """
    import datetime as dt

    from build_benchmark import _equal_weight_daily

    dates = [dt.date(2020, 1, 2), dt.date(2020, 1, 3), dt.date(2020, 1, 6)]
    frame = pl.DataFrame(
        {
            "symbol": ["X", "X", "X"],
            "date": dates,
            "close": [100.0, 100.0, 100.0],
            "adj_close": [800.0, 100.0, 800.0],
            "adj_factor": [8.0, None, 8.0],
        }
    )
    ew = _equal_weight_daily(frame)
    assert ew.height == 0, (
        "both pairs straddle a factor-coverage boundary and neither can be priced; got "
        f"{ew.to_dicts()}"
    )
