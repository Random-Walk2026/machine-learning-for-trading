# 中文说明
# 股票期权回测面板使用与标签相同的价格序列为头寸估值。
#
# `load_sp500_daily_bars` 给出实际成交的收盘价，并单独保存累计价格调整因子。
# 因此，直接用该收盘价构建面板，会把每次拆股、
# 合股和现金分红都计入损益。`02_labels` 在每个 `sec_id` 内用
# `close * adj_factor` 构建所有标签，导致标签和回测
# 使用两个不同的价格序列计算收益率。
#
# 其中三个测试断言的是生产数据摘录的**绝对**数量特征：重叠窗口
# 超过 50,000 行，股票代码重新分配 15 次，2019 年的面板超过 100,000
# 行。`ml4t/third-edition-test-data` 随附的精简数据足以让
# `load_sp500_daily_bars` 成功运行，却远达不到上述数量，因此
# 不会触发 `DataNotFoundError` 检查，这些测试在本地会因数据量不足而失败。在 CI 中，
# 由于完全没有授权行情数据，这些测试会被跳过：没人看的地方亮绿灯，
# 大家都看的地方却亮红灯。这些测试带有 `@pytest.mark.production_extract` 标记，CI 会将其排除，
# 本地则用真实数据验证。数据存在性检查仍需保留：它判断数据是否存在，
# 标记则区分测试是否要求生产数据摘录。检出的工作副本如果没有授权行情数据，
# 仍需要前一项检查。本文件中的其他测试断言的是对任何数据摘录都成立的关系，
# CI 作业可以用这些测试把关。
"""The equity-option backtest panel marks positions on the series the labels use.

`load_sp500_daily_bars` prints the close as it traded and carries the cumulative
price factor separately, so a panel built on the printed close books every split,
reverse split and cash dividend as P&L. `02_labels` builds every label from
`close * adj_factor` inside a `sec_id`, which left the label and the backtest
measuring returns on two different price series.

Three of these tests assert an **absolute** property of the production extract - a shared
window wider than 50,000 rows, 15 ticker reassignments, a 2019 panel wider than 100,000
rows. `ml4t/third-edition-test-data` ships a reduced extract that is large enough for
`load_sp500_daily_bars` to succeed and far too small to satisfy those counts, so the
`DataNotFoundError` guard never fires and they fail locally on size. In CI they skip,
because there are no licensed bars there at all: green where nobody looks and red where
everybody does. They carry `@pytest.mark.production_extract`, which CI deselects, and are
verified locally against the real data. The guard stays: it answers whether the data is
present, the marker answers whether it is the production extract, and a checkout with no
licensed bars still needs the first. The other tests in this file assert relations that
hold on any extract, and those are the ones a CI job can gate.
"""

from __future__ import annotations

import polars as pl
import pytest

from case_studies.utils.backtest_loaders import load_backtest_prices
from case_studies.utils.sp500_price_lineage import adjustment_scale, continuous_adjusted_panel
from data import load_sp500_daily_bars
from data.exceptions import DataNotFoundError

CASE_STUDY = "sp500_equity_option_analytics"


def _bars(rows: list[tuple[str, int, str, float, float, int]]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "symbol": [r[0] for r in rows],
            "sec_id": [r[1] for r in rows],
            "timestamp": [pl.Series([r[2]]).str.to_date().item() for r in rows],
            "close": [r[3] for r in rows],
            "adj_factor": [r[4] for r in rows],
            "volume": [float(r[5]) for r in rows],
        }
    )


def _adjusted(bars: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 对数据框做复权，前提是它确实包含其中每个股票代码的完整历史。
    """Adjust a frame that IS the complete history for the tickers it holds."""
    return continuous_adjusted_panel(bars, scale=adjustment_scale(bars))


def _returns(frame: pl.DataFrame, symbol: str) -> list[float]:
    series = frame.filter(pl.col("symbol") == symbol).sort("timestamp")["close"]
    return (series / series.shift(1) - 1).drop_nulls().to_list()


def test_a_subdivision_is_not_a_price_move():
    # AAPL 于 2020-08-31 进行 1 拆 4，实际收盘价下跌：499.23 -> 129.04，
    # 而 adj_factor 同步变为原来的 4x，因此复权后的涨跌幅为 +3.4%。
    panel = _adjusted(
        _bars(
            [
                ("AAPL", 33449, "2020-08-28", 499.23, 8.100549, 44_260_263),
                ("AAPL", 33449, "2020-08-31", 129.04, 32.402197, 210_249_674),
            ]
        )
    )
    (change,) = _returns(panel, "AAPL")
    assert change == pytest.approx(0.03383, abs=1e-4)


def test_a_reverse_split_is_not_a_price_move():
    # GE 于 2021-08-02 进行 8 合 1，实际收盘价上涨：12.96 -> 100.60。
    panel = _adjusted(
        _bars(
            [
                ("GE", 33645, "2021-07-30", 12.96, 8.0, 80_000_000),
                ("GE", 33645, "2021-08-02", 100.60, 1.0, 10_000_000),
            ]
        )
    )
    (change,) = _returns(panel, "GE")
    assert change == pytest.approx(-0.02970, abs=1e-4)


def test_a_ticker_reassignment_contributes_no_return():
    # 新证券的调整因子从 1.0 重新开始，因此如果只将价格乘以因子而不拼接序列，
    # 就会在股票代码转给新证券时制造一次虚假的价格跳变。
    panel = _adjusted(
        _bars(
            [
                ("XRX", 44733, "2019-07-30", 30.00, 1.853437, 1_000_000),
                ("XRX", 44733, "2019-07-31", 31.00, 1.853437, 1_000_000),
                ("XRX", 5888027, "2019-08-01", 31.64, 1.0, 1_000_000),
                ("XRX", 5888027, "2019-08-02", 32.00, 1.0, 1_000_000),
            ]
        )
    )
    first, boundary, second = _returns(panel, "XRX")
    assert first == pytest.approx(1 / 30, abs=1e-9)
    assert boundary == pytest.approx(0.0, abs=1e-12)
    assert second == pytest.approx(32.00 / 31.64 - 1, abs=1e-9)


def test_each_security_keeps_its_own_returns_across_a_reassignment():
    # 拼接会按比例缩放整段价格，但不得改变段内的任何收益率。
    rows = [
        ("IR", 5122670, "2020-02-28", 129.04, 1.578133, 1_000_000),
        ("IR", 5122670, "2020-03-02", 130.00, 1.578133, 1_000_000),
        ("IR", 6285863, "2020-03-03", 32.80, 1.0, 1_000_000),
        ("IR", 6285863, "2020-03-04", 33.00, 1.0, 1_000_000),
    ]
    panel = _adjusted(_bars(rows))
    within = _returns(panel, "IR")
    assert within[0] == pytest.approx(130.00 / 129.04 - 1, abs=1e-9)
    assert within[2] == pytest.approx(33.00 / 32.80 - 1, abs=1e-9)


def test_dollar_volume_survives_the_adjustment():
    rows = [
        ("AAPL", 33449, "2020-08-28", 499.23, 8.100549, 44_260_263),
        ("AAPL", 33449, "2020-08-31", 129.04, 32.402197, 210_249_674),
    ]
    panel = _adjusted(_bars(rows)).sort("timestamp")
    dollars = (panel["close"] * panel["volume"]).to_list()
    assert dollars == [
        pytest.approx(499.23 * 44_260_263),
        pytest.approx(129.04 * 210_249_674),
    ]


def test_the_anchor_is_the_close_that_printed():
    # 该序列以最新价格为基准做前复权，并非指数：每个股票代码的最后一行保留
    # 当时的市场报价，因此按整股确定持仓数量时用的是市场实际显示的价格。
    rows = [
        ("AAPL", 33449, "2020-08-28", 499.23, 8.100549, 44_260_263),
        ("AAPL", 33449, "2020-08-31", 129.04, 32.402197, 210_249_674),
    ]
    panel = _adjusted(_bars(rows)).sort("timestamp")
    assert panel["close"].to_list()[-1] == pytest.approx(129.04)
    # ……前一交易日的复权价则是 499.23 乘以两个调整因子的比值，
    # 该比值反映了 1 拆 4 以及同期应计的股息。
    assert panel["close"].to_list()[0] == pytest.approx(499.23 * 8.100549 / 32.402197, abs=1e-12)
    assert panel["close"].to_list()[0] == pytest.approx(499.23 / 4.0, rel=1e-4)


def test_a_restarting_factor_without_a_lineage_column_is_refused():
    with pytest.raises(ValueError, match="missing columns"):
        _adjusted(_bars([("AAPL", 33449, "2020-08-31", 129.04, 32.402197, 1)]).drop("sec_id"))


def test_a_scale_that_does_not_cover_the_panel_is_refused():
    # 这项检查防范的是用范围较窄的数据框计算缩放系数，再将其应用于范围较广的面板。
    # 先前的结果正是因此依赖于所选窗口。
    bars = _bars(
        [
            ("GE", 33645, "2021-07-30", 12.96, 8.0, 80_000_000),
            ("GE", 33645, "2021-08-02", 100.60, 1.0, 10_000_000),
        ]
    )
    partial = adjustment_scale(bars.head(1))
    with pytest.raises(ValueError, match="complete bar history"):
        continuous_adjusted_panel(bars, scale=partial)


def test_a_null_close_at_a_segment_boundary_is_refused():
    # 中文说明
    # 计算拼接比例时需要读取前一段的最后一个收盘价，该值可能为空。
    #
    # 如果沿用首段空值的填充方式，就会漏掉这次拼接，
    # 使后续每一段都带有错误的偏移，而这个错误只会在损益中显现。缩放系数根据
    # 完整历史计算，因此遇到这种情况必须明确报错，不能让错误悄然发生。
    """The splice ratio reads the previous segment's last close, which may be null.

    Filling that null the way a first segment's is filled would drop the splice and
    carry a wrong offset into every later segment, visible only as P&L. The scale is
    resolved over the whole history, so this must fail loudly rather than quietly.
    """
    bars = _bars(
        [
            ("XRX", 44733, "2019-07-30", 30.00, 1.853437, 1_000_000),
            ("XRX", 44733, "2019-07-31", 31.00, 1.853437, 1_000_000),
            ("XRX", 5888027, "2019-08-01", 31.64, 1.0, 1_000_000),
        ]
    ).with_columns(
        pl.when(pl.col("timestamp") == pl.date(2019, 7, 31))
        .then(None)
        .otherwise(pl.col("close"))
        .alias("close")
    )
    with pytest.raises(ValueError, match="cannot splice"):
        adjustment_scale(bars)


def test_a_null_close_that_ends_a_ticker_is_not_refused():
    # 中文说明
    # 随附数据摘录中的 10 个实例都属于这种情况，必须仍能正常处理。
    #
    # 对 `daily_bars.parquet` 的统计表明，10 个区段存在空收盘价，每个空值都位于
    # 某个已退市股票代码的最后一行，该代码只有一个 `sec_id`，没有一个空值位于
    # 区段交接处。它们后面都没有区段需要拼接，因此不得触发上述检查。
    """The 10 in the shipped extract are all of this shape and must keep working.

    Measured on `daily_bars.parquet`: 10 segments carry a null close, every one the
    terminal row of a delisted ticker that has a single `sec_id`, and none at a
    segment boundary. Nothing splices onto them, so the guard above must not fire.
    """
    bars = _bars(
        [
            ("WFM", 40001, "2017-08-25", 41.00, 1.0, 1_000_000),
            ("WFM", 40001, "2017-08-28", 30.89, 1.0, 1_000_000),
        ]
    ).with_columns(
        pl.when(pl.col("timestamp") == pl.date(2017, 8, 28))
        .then(None)
        .otherwise(pl.col("close"))
        .alias("close")
    )
    scale = adjustment_scale(bars)
    assert scale.height == 2
    assert scale["price_scale"].null_count() == 0


def test_two_windows_of_one_series_agree_about_the_dates_they_share():
    # 中文说明
    # 这项回归测试防止缩放系数再次以传入的数据框为锚点。
    #
    # 留出集处理流程将分别加载的验证集和留出集拼接起来，为基于滚动波动率的
    # 配置器提供预热期。如果以每个*窗口*的最后一行为锚点，
    # 两部分的价格尺度就会不同，拼接处也会出现
    # 虚假的收益率。GE 的例子尤其明显：它的 8 合 1 发生在
    # 留出集所在年份，因此两个窗口的价格尺度会相差 8 倍。
    """The regression guard for a scale anchored on the frame it was handed.

    The holdout path concatenates a validation load and a holdout load to give the
    rolling-volatility allocators their burn-in. If the anchor is the last row of
    each *window*, the two halves are on different scales and the seam carries a
    fabricated return. GE is the case that makes it unmissable: its 1-for-8 falls
    inside the holdout year, so the two windows would disagree by a factor of 8.
    """
    history = _bars(
        [
            ("GE", 33645, "2020-11-30", 10.00, 8.0, 1_000_000),
            ("GE", 33645, "2020-12-31", 11.00, 8.0, 1_000_000),
            ("GE", 33645, "2021-06-30", 12.96, 8.0, 1_000_000),
            ("GE", 33645, "2021-08-02", 100.60, 1.0, 1_000_000),
            ("GE", 33645, "2021-12-31", 104.00, 1.0, 1_000_000),
        ]
    )
    scale = adjustment_scale(history)
    validation = continuous_adjusted_panel(
        history.filter(pl.col("timestamp") <= pl.date(2020, 12, 31)), scale=scale
    )
    holdout = continuous_adjusted_panel(
        history.filter(pl.col("timestamp") >= pl.date(2020, 12, 31)), scale=scale
    )
    shared = validation.join(holdout, on=["symbol", "timestamp"], suffix="_holdout")
    assert shared.height == 1
    assert shared["close"][0] == pytest.approx(shared["close_holdout"][0], abs=1e-12)

    # 还要检查拼接处本身：将两部分拼接后，必须复现完整序列给出的收益率，
    # 不能出现 8x 的价格跳变。
    seam = pl.concat([validation, holdout]).unique(subset=["symbol", "timestamp"]).sort("timestamp")
    whole = continuous_adjusted_panel(history, scale=scale).sort("timestamp")
    assert seam["close"].to_list() == pytest.approx(whole["close"].to_list(), abs=1e-12)
    assert max(abs(r) for r in _returns(seam, "GE")) < 0.20


@pytest.mark.production_extract
def test_two_real_loads_agree_about_the_dates_they_share():
    # 中文说明
    # 通过 `load_backtest_prices` 对留出集流程实际使用的窗口执行同一项检查。
    #
    # 案例研究的留出集笔记本将分别加载的验证集和
    # 留出集拼接起来，因此这两个数据框必须能连续衔接。GE
    # 于 2021-08-02 进行的 8 合 1 就在留出集窗口内。
    """The same guard through `load_backtest_prices`, on the windows holdout actually uses.

    A case study's holdout notebook concatenates a validation load and a
    holdout load, so these are the two frames whose seam has to hold. GE's
    1-for-8 on 2021-08-02 sits inside the holdout window.
    """
    try:
        load_sp500_daily_bars(symbols=["GE"])
    except DataNotFoundError:
        pytest.skip("Licensed S&P 500 data is unavailable")

    validation = load_backtest_prices(CASE_STUDY, start_date="2019-01-01", end_date="2020-12-31")
    holdout = load_backtest_prices(CASE_STUDY, start_date="2020-06-01", end_date="2021-12-31")
    shared = validation.join(holdout, on=["symbol", "timestamp"], suffix="_holdout")
    assert shared.height > 50_000
    drift = (shared["close"] - shared["close_holdout"]).abs().max()
    assert drift == pytest.approx(0.0, abs=1e-9)

    seam = (
        pl.concat([validation, holdout])
        .unique(subset=["symbol", "timestamp"])
        .sort("symbol", "timestamp")
        .with_columns((pl.col("close") / pl.col("close").shift(1).over("symbol") - 1).alias("r"))
        .drop_nulls("r")
    )
    assert seam.filter(pl.col("r").abs() > 0.60).is_empty()


@pytest.mark.production_extract
def test_the_real_panel_carries_no_corporate_action_as_a_price_move():
    # 中文说明
    # 通过回测实际调用的加载器读取随附的 2017-2021 年数据摘录。
    """The shipped 2017-2021 extract, through the loader the backtest calls."""
    try:
        load_sp500_daily_bars(symbols=["AAPL"])
    except DataNotFoundError:
        pytest.skip("Licensed S&P 500 data is unavailable")

    panel = load_backtest_prices(CASE_STUDY, start_date="2017-01-01", end_date="2021-12-31")
    assert {"open", "high", "low", "close", "volume"} <= set(panel.columns)
    assert not {"adj_factor", "sec_id", "adjustment_reason"} & set(panel.columns)

    moves = (
        panel.sort("symbol", "timestamp")
        .with_columns((pl.col("close") / pl.col("close").shift(1).over("symbol") - 1).alias("r"))
        .drop_nulls("r")
    )
    # 按实际收盘价计算，有 92 个交易日仅因公司行动，价格变动幅度就超过了 30%。
    # 复权后保留下来的是市场本身的波动，调整产生的变动已被消除：数据摘录中最大的
    # 单日价格变动也是真实的市场波动。
    extreme = moves.filter(pl.col("r").abs() > 0.60)
    assert extreme.height == 0, extreme.sort(pl.col("r").abs(), descending=True).head(10)

    # 15 次股票代码重新分配对应的收益率均为零，拼接不会在这些位置引入价格跳变。
    boundaries = (
        load_sp500_daily_bars(start_date="2017-01-01", end_date="2021-12-31")
        .sort("symbol", "timestamp")
        .with_columns(
            (pl.col("sec_id") != pl.col("sec_id").shift(1).over("symbol")).alias("boundary")
        )
        .filter(pl.col("boundary").fill_null(False))
        .select("symbol", "timestamp")
    )
    assert boundaries.height == 15
    crossed = moves.join(
        boundaries.with_columns(pl.col("timestamp").cast(moves.schema["timestamp"])),
        on=["symbol", "timestamp"],
    )
    assert crossed.height == 15
    assert crossed["r"].abs().max() == pytest.approx(0.0, abs=1e-12)


def test_the_real_panel_keeps_prices_at_the_level_positions_are_sized_against():
    # 中文说明
    # `execution.share_type` 为 `integer`，因此价格水平会实际影响持仓股数。
    """`execution.share_type` is `integer`, so the level is not cosmetic."""
    try:
        bars = load_sp500_daily_bars(start_date="2017-01-01", end_date="2021-12-31")
    except DataNotFoundError:
        pytest.skip("Licensed S&P 500 data is unavailable")

    panel = load_backtest_prices(CASE_STUDY, start_date="2017-01-01", end_date="2021-12-31")
    last_printed = (
        bars.sort("timestamp").group_by("symbol").last().select("symbol", "close").sort("symbol")
    )
    last_panel = (
        panel.sort("timestamp").group_by("symbol").last().select("symbol", "close").sort("symbol")
    )
    joined = last_printed.join(last_panel, on="symbol", suffix="_panel")
    assert joined.height == last_printed.height
    drift = (joined["close_panel"] - joined["close"]).abs().max()
    assert drift == pytest.approx(0.0, abs=1e-9)


@pytest.mark.production_extract
def test_the_real_panel_matches_the_price_basis_the_labels_use():
    # 中文说明
    # `02_labels` 在每个 `sec_id` 内用 `close * adj_factor` 构建所有标签。
    """`02_labels` builds every label from `close * adj_factor` within a `sec_id`."""
    try:
        bars = load_sp500_daily_bars(start_date="2019-01-01", end_date="2019-12-31")
    except DataNotFoundError:
        pytest.skip("Licensed S&P 500 data is unavailable")

    panel = load_backtest_prices(CASE_STUDY, start_date="2019-01-01", end_date="2019-12-31")
    label_basis = (
        bars.sort("symbol", "timestamp")
        .with_columns((pl.col("close") * pl.col("adj_factor")).alias("p"))
        .with_columns((pl.col("p").log().diff().over("symbol", "sec_id")).alias("label_r"))
        .drop_nulls("label_r")
        .select("symbol", "timestamp", "label_r")
    )
    backtest_basis = (
        panel.sort("symbol", "timestamp")
        .with_columns(pl.col("close").log().diff().over("symbol").alias("backtest_r"))
        .drop_nulls("backtest_r")
        .with_columns(pl.col("timestamp").dt.date())
        .select("symbol", "timestamp", "backtest_r")
    )
    joined = label_basis.join(backtest_basis, on=["symbol", "timestamp"], how="inner")
    assert joined.height > 100_000
    disagreement = joined.filter((pl.col("label_r") - pl.col("backtest_r")).abs() > 1e-10)
    assert disagreement.is_empty(), disagreement.head(10)
