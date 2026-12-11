import ast
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
from ml4t.engineer.features.cross_asset import beta_to_market

NOTEBOOK = (
    Path(__file__).resolve().parents[1]
    / "08_financial_features/03_structural_cross_instrument_features.py"
)
ROWS = 300


def _beta_frame(ca_returns: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 在 `ca_returns` 上执行笔记本自身用来连接市场数据和计算滚动贝塔的语句。
    """Execute the notebook's own market-join and rolling-beta statements on `ca_returns`."""
    module = ast.parse(NOTEBOOK.read_text(encoding="utf-8"))
    nodes = {}
    for node in module.body:
        name = getattr(node.targets[0], "id", None) if isinstance(node, ast.Assign) else None
        if name in {"spy_ret", "ca_with_market", "beta_df"}:
            nodes.setdefault(name, node)
    nodes = [nodes["spy_ret"], nodes["ca_with_market"], nodes["beta_df"]]
    ns = {"pl": pl, "beta_to_market": beta_to_market, "ca_returns": ca_returns}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(NOTEBOOK), "exec"), ns)
    return ns["beta_df"]


def _panel() -> pl.DataFrame:
    # 中文说明
    # 先放入 SPY 的数据，再接上一只收益率恰好为 SPY 两倍的 ETF。
    """SPY, and an ETF whose return is exactly twice SPY's, stacked one after the other."""
    market = np.random.default_rng(0).normal(0, 0.01, ROWS)
    days = [date(2020, 1, 1) + timedelta(days=i) for i in range(ROWS)]
    return pl.concat(
        [
            pl.DataFrame({"symbol": "SPY", "timestamp": days, "ret": market}),
            pl.DataFrame({"symbol": "XLK", "timestamp": days, "ret": 2 * market}),
        ]
    )


def test_each_etf_beta_uses_only_its_own_returns():
    # 中文说明
    # 即使一个 ETF 的数据紧接着另一个 ETF 存放，它的滚动窗口也不能读入前一个 ETF 的数据行。
    #
    # 若在堆叠后的整个面板上直接计算，XLK 最初几个窗口会混入 SPY 的收益率（贝塔为 1）和自身收益率（贝塔为 2），算出介于两者之间的数值。只在 XLK 的序列内滚动时，所有算出的贝塔都为 2。
    """An ETF stacked after another must not have windows that read the other's rows.

    Computed over the stacked panel, XLK's first windows mix SPY's returns (beta 1) with its
    own (beta 2) and report values between the two. Within XLK alone every reported beta is 2.
    """
    xlk = _beta_frame(_panel()).filter(pl.col("symbol") == "XLK").sort("timestamp")
    reported = xlk["beta_63d"].drop_nulls().to_numpy()
    assert reported.size > 0
    np.testing.assert_allclose(reported, 2.0, rtol=1e-9)


def test_beta_is_reported_only_from_a_full_window():
    # 中文说明
    # 名为 beta_63d 的列不能包含用不足 63 个交易时段的数据估计的贝塔值。
    """A column named beta_63d must not carry a beta estimated from fewer than 63 sessions."""
    xlk = _beta_frame(_panel()).filter(pl.col("symbol") == "XLK").sort("timestamp")
    first = xlk["beta_63d"].is_not_null().arg_max()
    assert first == 62
