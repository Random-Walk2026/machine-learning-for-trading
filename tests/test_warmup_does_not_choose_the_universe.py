# 中文说明
# 前置的预热期为本次运行的交易标的池补充历史数据，不参与选择标的。
#
# 调用方声明 ``warmup_periods`` 时，``load_backtest_prices_for`` 会将 ``start_date`` 向前推，使按滚动波动率分配资金的配置器能看到首次调仓前的历史数据。``max_symbols`` 保留记录行数最多的标的。如果先扩展面板的时间范围，再在扩展后的面板上筛选，就会由预热期决定*哪些*股票代码得以保留：一只在窗口开始前已有报价、但在窗口内报价稀少的股票，会排在仅在窗口内有报价的股票之前。
#
# 这样，同一流程的两个阶段筛选出的标的数量相同，集合却不同。``sp500_equity_option_analytics/14_backtest`` 根据标准窗口声明交易标的池，并将其摘要写入 ``backtest_hash``。``16_risk_management`` 加载同一标签时加入配置器的预热期，再用自己的面板核对这项声明。2026-09-09，检查报告“声明了 21 个股票代码（摘要 029b8ccd0047），面板包含 21 个（摘要 99ec40e8286d）”，并中止了运行。这正是检查该起的作用，否则这个投资组合就会登记在另一个投资组合的标识下。
#
# 只有缩减标的池的运行才会遇到这种情况。生产运行传入 ``max_symbols=0``。
"""A warmup prefix adds history to the universe a run trades; it does not pick it.

``load_backtest_prices_for`` walks ``start_date`` back when the caller declares
``warmup_periods``, so a rolling-vol allocator sees history before the first rebalance.
``max_symbols`` keeps the entities with the most rows. Applying the second to the panel
the first widened lets the warmup decide *which* symbols survive: a name quoted before
the window but thin inside it outranks one quoted only inside it.

Two stages of one chain then reduce to the same count and a different set.
``sp500_equity_option_analytics/14_backtest`` declares its universe off the canonical
window and writes the digest into ``backtest_hash``; ``16_risk_management`` loads the
same label with an allocator warmup and checks the declaration against its own panel.
On 2026-09-09 that read "Declared 21 symbols (digest 029b8ccd0047), panel holds 21
(digest 99ec40e8286d)" and stopped the run, which is the check doing its job - the
portfolio would otherwise have registered under an identity describing a different one.

Only a reduced run can reach this. Production passes ``max_symbols=0``.
"""

from __future__ import annotations

import pytest

CASE_STUDY = "sp500_equity_option_analytics"
LABEL = "fwd_dir_10d"
MAX_SYMBOLS = 21
WARMUP_PERIODS = 126


@pytest.fixture
def panels():
    pl = pytest.importorskip("polars")
    from case_studies.utils.backtest_loaders import load_backtest_prices_for

    try:
        windowed = load_backtest_prices_for(
            CASE_STUDY, LABEL, split="validation", max_symbols=MAX_SYMBOLS
        )
        warmed = load_backtest_prices_for(
            CASE_STUDY,
            LABEL,
            split="validation",
            warmup_periods=WARMUP_PERIODS,
            max_symbols=MAX_SYMBOLS,
        )
        unreduced = load_backtest_prices_for(CASE_STUDY, LABEL, split="validation")
        warmed_unreduced = load_backtest_prices_for(
            CASE_STUDY, LABEL, split="validation", warmup_periods=WARMUP_PERIODS
        )
    except (FileNotFoundError, KeyError) as exc:
        pytest.skip(f"no {CASE_STUDY} price panel on this checkout: {exc}")
    del pl
    return windowed, warmed, unreduced, warmed_unreduced


def test_the_reduction_actually_bites_on_this_panel(panels) -> None:
    # 中文说明
    # 否则，即使面板中的所有股票代码都被保留，下面的测试也会通过。
    """Otherwise the test below passes on a panel where every symbol survives."""
    windowed, _, unreduced, _ = panels

    assert windowed["symbol"].n_unique() == MAX_SYMBOLS
    assert unreduced["symbol"].n_unique() > MAX_SYMBOLS, (
        "the panel is no wider than the cap, so nothing is being chosen and a set "
        "mismatch could not arise either way"
    )


def test_the_warmup_read_trades_the_universe_the_windowed_read_declares(panels) -> None:
    from case_studies.utils.backtest_presets import traded_universe_declaration

    windowed, warmed, _, _ = panels

    assert (
        traded_universe_declaration(warmed)["digest"]
        == traded_universe_declaration(windowed)["digest"]
    )


def test_the_cap_does_not_shorten_the_warmup(panels) -> None:
    # 中文说明
    # 缩小标的池不能抵消预热的作用。
    #
    # 这里以*经过预热且未缩减标的池*的读取结果为基准，而非仅限于窗口的读取结果。预热能回溯多远，取决于面板保留了多少窗口前的历史数据。持续集成测试的夹具没有这类历史数据：它的首个交易日就是窗口的首个交易日。因此，即使代码没有缺陷，严格不等式 `warmed.min() < windowed.min()` 在这里也不成立，作业会仅仅因为夹具的数据范围而失败。比较两次都经过预热的读取结果，才能检验标的数量上限真正可能造成的问题：缩减标的池是否也缩短了历史数据的覆盖范围。
    """The narrowing must not undo what the warmup is for.

    Stated against the *unreduced warmed* read rather than against the windowed one. How far
    back a warmup reaches depends on how much history the panel holds before the window, and
    the CI fixture holds none - its first session is the window's first session, so a strict
    `warmed.min() < windowed.min()` is false there through no defect and the job fails on the
    shape of the fixture. Comparing the two warmed reads asks the question the cap can
    actually get wrong: whether reducing the universe also reduced the history.
    """
    windowed, warmed, _, warmed_unreduced = panels

    assert warmed["timestamp"].min() == warmed_unreduced["timestamp"].min()
    assert warmed["timestamp"].min() <= windowed["timestamp"].min()
    assert warmed["timestamp"].max() == windowed["timestamp"].max()


def test_the_warmup_reaches_back_where_the_panel_has_history(panels) -> None:
    # 中文说明
    # 这是检查的另一半，只有确实存在可回溯的历史数据时才成立。
    #
    # 如果面板的首个交易日就是窗口的首个交易日，就跳过检查，不放宽断言。跳过提示会说明检查的是哪个面板，以免把未执行的断言误认为已经通过。
    """The other half, and it only holds where there is history to reach.

    Skipped rather than weakened on a panel whose first session is the window's first
    session, and the skip says which panel it measured so an absent assertion is never read
    as a passing one.
    """
    windowed, warmed, _, warmed_unreduced = panels

    if warmed_unreduced["timestamp"].min() >= windowed["timestamp"].min():
        pytest.skip(
            f"{CASE_STUDY} holds no session before {windowed['timestamp'].min()}, so a "
            f"{WARMUP_PERIODS}-period warmup has nothing to reach back to"
        )
    assert warmed["timestamp"].min() < windowed["timestamp"].min()
