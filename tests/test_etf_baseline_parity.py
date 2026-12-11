# 中文说明
# 第 16 章的 ETF 基准辅助模块必须复现推导该基准的笔记本所得的结果。
#
# 有了 `16_strategy_simulation/_etf_baseline.py`，经济诊断笔记本就能评估 `01_backtest_first_principles` 构建的同一策略，无须重新定义策略。只有模拟出的账户结果相同，这个模块才有用。2026-08-20 之前并非如此：模块按收盘价成交，而非按下一交易日的开盘价成交，允许现金余额为负，而且只有在目标权重变动超过百分之一时才调仓。结果，它算出的夏普比率与笔记本相差 0.09，尽管其文档字符串声称两者的数值一致。
#
# 本测试根据输入重新推导笔记本的模拟结果，并断言辅助模块的结果与之相符，以免这项说明再次失实。
"""The chapter-16 ETF baseline helper must reproduce the notebook that derives it.

`16_strategy_simulation/_etf_baseline.py` exists so the economic-diagnostic notebooks can
score the same strategy `01_backtest_first_principles` builds without restating it. That is
only useful if it produces the same account, and before 2026-08-20 it did not: it filled at
the close rather than the next open, let cash go negative, and rebalanced only when the
target moved by more than one percent, which left it 0.09 of Sharpe away from the notebook
whose numbers its docstring claimed to match.

This test re-derives the notebook's simulation from its own inputs and asserts the helper
agrees, so the claim cannot go stale again.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
CHAPTER = REPO_ROOT / "16_strategy_simulation"
sys.path.insert(0, str(CHAPTER))

pytestmark = pytest.mark.skipif(
    not (CHAPTER / "_etf_baseline.py").exists(), reason="chapter 16 not shipped in this checkout"
)


def _reference_equity(panel, weights, fees: float) -> np.ndarray:
    # 中文说明
    # 按 `01_backtest_first_principles` 的写法，用 NumPy 实现模拟器。
    """The simulator as `01_backtest_first_principles` writes it, in NumPy."""
    opens = panel.opens.to_numpy()
    closes = panel.prices.to_numpy()
    targets = weights.to_numpy()

    from _etf_baseline import INITIAL_CASH, fill_dates

    schedule = panel.prices.index.isin(fill_dates(panel.prices.index))
    holdings = np.zeros(closes.shape[1])
    cash = INITIAL_CASH
    equity = np.zeros(len(closes))

    for i in range(len(closes)):
        if schedule[i]:
            open_values = holdings * opens[i]
            target_values = targets[i] * (cash + open_values.sum())
            sells = np.maximum(open_values - target_values, 0.0)
            holdings -= sells / opens[i]
            cash += sells.sum() * (1 - fees)
            requested = np.maximum(target_values - holdings * opens[i], 0.0)
            required = requested.sum() * (1 + fees)
            scale = min(1.0, cash / required) if required > 0 else 0.0
            buys = requested * scale
            holdings += buys / opens[i]
            cash -= buys.sum() * (1 + fees)
        assert cash >= -1e-8, f"cash went negative at bar {i}"
        cash = max(cash, 0.0)
        equity[i] = cash + float(holdings @ closes[i])
    return equity


@pytest.fixture(scope="module")
def baseline():
    from _etf_baseline import load_panel, momentum_weights

    panel = load_panel()
    return panel, momentum_weights(panel)


@pytest.mark.parametrize("fees", [0.0, 0.0005, 0.01])
def test_helper_matches_the_notebook_simulator(baseline, fees):
    from _etf_baseline import simulate

    panel, weights = baseline
    np.testing.assert_allclose(
        simulate(panel, weights, fees=fees).equity.to_numpy(),
        _reference_equity(panel, weights, fees),
        rtol=0,
        atol=1e-8,
    )


def test_weights_are_executable_and_fully_invested(baseline):
    _, weights = baseline
    assert not weights.isna().any().any()
    np.testing.assert_allclose(weights.sum(axis=1).to_numpy(), 1.0, rtol=0, atol=1e-12)


def test_the_account_never_borrows(baseline):
    from _etf_baseline import simulate

    panel, weights = baseline
    result = simulate(panel, weights, fees=0.01)
    assert result.equity.min() > 0
    assert (result.holdings_value.sum(axis=1) <= result.equity + 1e-6).all()


def test_metrics_use_the_library_convention_not_a_growth_rate(baseline):
    # 中文说明
    # 夏普比率的分子必须是各期收益率的算术平均值，不能用增长率。
    #
    # 辅助模块过去计算的是 `cagr / vol`，而 `01_backtest_first_principles` 明确提醒不要作这种替换：算术平均值高于几何平均值，差值约为方差的一半。因此，对任何有波动的序列，这两种算法的结果都有明显差异，只有以算术平均值为分子算出的才是夏普比率。
    """Sharpe must put the mean periodic return in the numerator, not the growth rate.

    The helper used to compute `cagr / vol`, which is the substitution
    `01_backtest_first_principles` explicitly warns against: the arithmetic mean exceeds the
    geometric one by roughly half the variance, so the two differ by a material amount on
    any volatile series and only the first is a Sharpe ratio.
    """
    from _etf_baseline import metrics, simulate
    from ml4t.diagnostic.metrics import sharpe_ratio

    panel, weights = baseline
    result = simulate(panel, weights)
    reported = metrics(result)

    assert np.isclose(
        reported["sharpe"], sharpe_ratio(result.returns.to_numpy(), periods_per_year=252)
    )
    assert not np.isclose(reported["sharpe"], reported["cagr"] / reported["vol"], atol=1e-3)


def test_the_return_series_covers_every_session(baseline):
    # 中文说明
    # 每个交易日都要有一个收益率，包括首个交易日，而仅靠 `pct_change` 无法算出首日收益率。
    """One return per session, including the first, which `pct_change` alone cannot produce."""
    from _etf_baseline import simulate

    panel, weights = baseline
    result = simulate(panel, weights)
    assert len(result.returns) == len(panel.prices)
    assert result.returns.notna().all()


def test_the_helper_still_reproduces_the_numbers_notebook_01_published(baseline) -> None:
    # 中文说明
    # 用 `01_backtest_first_principles` 实际展示的数值校验辅助模块。
    #
    # 上面的测试使用辅助模块自身的 `panel`、`momentum_weights` 和 `fill_dates` 重新推导模拟过程，因此只能证明模拟循环转写正确：如果修改 `momentum_weights` 或 `load_panel`，比较双方的结果会一同改变，断言仍会通过。`14_cost_sensitivity` 告诉读者，其基准行“复现了 01_backtest_first_principles 的结果，精确到美分，这正是 tests/test_etf_baseline_parity.py 所断言的内容”。然而直到现在，这句话所指的测试都没有验证这一点。
    #
    # 这里的数值来自笔记本 01 自身输出的绩效摘要。如果输入变化使辅助模块的结果偏离已公布的账户结果，测试就会失败，笔记本中的说法一旦失实就会被发现。
    """Pin the helper to the figures `01_backtest_first_principles` actually shows.

    The test above re-derives the simulator from the helper's own `panel`,
    `momentum_weights` and `fill_dates`, so it proves the loop is transcribed
    correctly and nothing more: change `momentum_weights` or `load_panel` and both
    sides move together while the assertion still passes. `14_cost_sensitivity`
    tells the reader its baseline row "reproduces 01_backtest_first_principles to
    the cent, which is what tests/test_etf_baseline_parity.py asserts", and until
    now that sentence pointed at a test which asserted no such thing.

    These are the numbers notebook 01's own performance summary prints. If a change
    to the inputs moves the helper away from the published account, this fails and
    the notebook's claim is caught rather than quietly becoming false.
    """
    from _etf_baseline import DEFAULT_FEES, metrics, simulate

    panel, weights = baseline
    m = metrics(simulate(panel, weights, fees=DEFAULT_FEES))

    assert m["sharpe"] == pytest.approx(0.743, abs=5e-4)
    assert m["total_return"] == pytest.approx(1.9675, abs=5e-5)
