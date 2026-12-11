# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: tags,-all
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# <a id="etf-momentum-the-same-strategy-run-two-ways"></a>
#
# # ETF 动量：用两种方式回测同一策略
#
# **Docker 镜像**: `ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
# 同一条轮动规则产生同一组月度目标权重，两种方法分别用这些权重生成策略的业绩记录。第一种方法将滞后权重矩阵与收益率矩阵逐元素相乘，这是用 pandas 或向量化库编写研究代码时常用的起点。第二种方法将同样的目标权重交给 `ml4t-backtest`，由它逐根 K 线处理数据、提交订单、按成交价执行订单，并记录持仓份额和现金余额。
#
# 两次回测使用相同的投资标的、信号和日期，每交易一美元的总成本也相同。因此，期末财富的任何差距都来自执行协议：何时按目标调仓、以什么价格成交，以及账户是否必须按整数份额交易并备足现金。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 生成一组月度目标权重，用它驱动两种不同的模拟，从而排除信号本身造成结果差异的可能。
# - 衡量两种模拟的期末财富相差多少，并用同一套代码计算和比较两者的汇总统计量。
# - 列出两者仍有差异的假设，包括执行目标的时点、成交价格、成本的计收方式，以及是否跟踪份额和现金。对照代码逐项核实，不能仅凭库名判断。
# - 说明两条日收益率序列高度相关，能对产生它们的两次回测说明什么，又不能说明什么。
#
# <a id="book-reference"></a>
#
# ## 对应书中章节
# 第 16 章第 16.3 节（现代回测工作台）。
#
# <a id="prerequisites"></a>
#
# ## 预备知识
#
# - `01_backtest_first_principles`，从零构建本例使用的 ETF 动量策略回测协议。
# - `03_single_asset_vectorbt` 和 `04_single_asset_ml4t_backtest`，以单一资产为例介绍这两种实现方式。

# %% [markdown]
# <a id="two-ways-to-apply-one-target-schedule"></a>
#
# ## 执行同一份目标权重计划的两种方式
#
# | | 数组运算 | 顺序引擎 |
# |---|---|---|
# | 计算什么 | 将滞后的目标权重与各资产的收益率相乘，再对所有资产求和 | 逐根 K 线处理订单和成交，更新持仓份额与现金余额 |
# | 在哪里有速度优势 | 遍历参数网格时，因为一次矩阵运算就能覆盖整个历史区间 | 没有特别突出的场景，每次运行都要遍历每一根 K 线 |
# | 必须明确指定什么 | 无须显式指定。时点、成交价和成本都隐含在运算中 | 各项都要明确。配置中必须指定执行模式、佣金和滑点率 |
# | 无法表达什么 | 任何取决于账户自身状态的情形，例如触发止损、订单执行失败或现金耗尽 | - |
#
# 这里有意采用最简单的数组算法：将滞后权重与收益率相乘。VectorBT 等向量化投资组合库也能模拟下一根 K 线成交和逐笔交易成本，采用这些设置后，两种方法的结果会接近得多。本笔记本单独考察的是这种算法本身，无意衡量任何特定库的能力上限。

# %% [markdown]
# <a id="setup"></a>
#
# ## 准备工作

# %%
# 中文说明
# 检验 ETF 动量策略回测协议的一致性：比较数组实现与顺序实现。
"""ETF momentum protocol parity - compare array and sequential implementations."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
from ml4t.backtest import (
    BacktestConfig,
    DataFeed,
    Engine,
    ExecutionMode,
    Strategy,
)
from ml4t.diagnostic.evaluation import PortfolioAnalysis

from data import load_etfs, load_macro
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
# 生产环境默认值：Papermill 会在此单元格之后注入覆盖值
START_DATE = "2010-01-01"
END_DATE = "2024-01-01"
LOOKBACK_PERIOD = 126
TOP_N = 3
REGIME_THRESHOLD = 0.005
INITIAL_CASH = 100_000
ENGINE_COMMISSION = 0.0005
ENGINE_SLIPPAGE = 0.0005

# %% [markdown]
# <a id="1-what-each-setting-decides"></a>
#
# ## 1. 各项设置决定什么
#
# 两次回测的投资标的、回看期、持仓数量和市场状态判定阈值均相同，因此排名过程不会导致两者的结果出现差异。
#
# 两者每交易一美元的成本也相同。顺序引擎将成本分为两部分：佣金按名义成交金额的一定比例收取，滑点按滑点率计入成交价。该库在报告总交易成本时将两者相加，因此数组实现也按两者之和一次计费。统一总费率后，只有执行协议可能导致结果不同：何时按目标调仓、以什么价格成交，以及是否必须遵守整数份额和现金余额约束。
#
# 这组 ETF 由人工选定，标的固定不变。宏观历史数据取自今天可见的数据快照，并非各期实际公布值的记录。因此，下列数字只描述本样本的表现，不能用来估计这条规则在实盘中能获得多少收益。

# %%
ETF_SYMBOLS = ["SPY", "QQQ", "IWM", "EFA", "EEM", "AGG", "TLT", "GLD", "VNQ", "DBC"]
ARRAY_TURNOVER_COST = ENGINE_COMMISSION + ENGINE_SLIPPAGE

# 显示文字：两次回测共用的策略
print("Strategy, shared by both runs")
# 显示文字：投资范围：`{len(ETF_SYMBOLS)}` 只在美国上市的 ETF
print(f"  Universe: {len(ETF_SYMBOLS)} US-listed ETFs")
# 显示文字：回看窗口：`{LOOKBACK_PERIOD}` 个交易日
print(f"  Lookback window: {LOOKBACK_PERIOD} sessions")
# 显示文字：风险偏好月份的持仓数量：`{TOP_N}`，等权配置
print(f"  Positions held in a risk-on month: {TOP_N}, equally weighted")
# 显示文字：10Y-2Y 利差超过以下阈值时进入风险偏好状态：`{REGIME_THRESHOLD:.2%}`
print(f"  Risk-on while the 10Y-2Y spread exceeds: {REGIME_THRESHOLD:.2%}")
# 显示文字：样本期：`{START_DATE}` 至 `{END_DATE}`
print(f"  Sample: {START_DATE} through {END_DATE}")
# 显示文字：每交易一美元的成本，两次回测相同
print("Cost per dollar traded, matched between the two runs")
# 显示文字：顺序引擎：`{ENGINE_COMMISSION * 10000:.0f}` 个基点的佣金
print(f"  Sequential engine: {ENGINE_COMMISSION * 10_000:.0f} bps commission")
# 显示文字：+ `{ENGINE_SLIPPAGE * 10000:.0f}` 个基点的滑点
print(f"                   + {ENGINE_SLIPPAGE * 10_000:.0f} bps slippage")
# 显示文字：数组运算：   按换手金额收取 `{ARRAY_TURNOVER_COST * 10000:.0f}` 个基点
print(f"  Array arithmetic:   {ARRAY_TURNOVER_COST * 10_000:.0f} bps on turnover")

# %% [markdown]
# <a id="2-load-the-data-both-runs-share"></a>
#
# ## 2. 加载两次回测共用的数据

# %%
etf_pl = load_etfs()
etf_pl = etf_pl.with_columns(pl.col("timestamp").dt.date().alias("timestamp"))
etf_pl = etf_pl.filter(
    (pl.col("symbol").is_in(ETF_SYMBOLS))
    & (pl.col("timestamp") >= pl.lit(START_DATE).str.to_date())
    & (pl.col("timestamp") <= pl.lit(END_DATE).str.to_date())
)
assert etf_pl.n_unique(["symbol", "timestamp"]) == len(etf_pl)
required_columns = ["timestamp", "symbol", "open", "high", "low", "close", "volume"]
assert set(required_columns) <= set(etf_pl.columns)
assert etf_pl.select(pl.all_horizontal(pl.col(required_columns).is_not_null()).all()).item()
assert etf_pl.select((pl.col("close") > 0).all()).item()
assert etf_pl.select((pl.col("volume") >= 0).all()).item()

# %% [markdown]
# 在将数据交给数组实现所用的 pandas 之前，通过透视将标准长格式面板转为宽表。向前填充只沿用当时已经可用的观测值。

# %%
close_prices_pl = etf_pl.pivot(on="symbol", index="timestamp", values="close").sort("timestamp")
close_prices = close_prices_pl.to_pandas()
close_prices.set_index("timestamp", inplace=True)

available_symbols = [s for s in ETF_SYMBOLS if s in close_prices.columns]
assert available_symbols == ETF_SYMBOLS, (
    f"missing from the panel: {set(ETF_SYMBOLS) - set(available_symbols)}"
)
close_prices = close_prices[ETF_SYMBOLS].ffill()
assert not close_prices.isna().any().any()

# 显示文字：面板：`{len(close_prices):,}` 个交易日 x `{len(ETF_SYMBOLS)}` 只 ETF
print(f"Panel: {len(close_prices):,} sessions x {len(ETF_SYMBOLS)} ETFs")
# 显示文字：首个交易日：`{close_prices.index.min():%Y-%m-%d}`
print(f"First session: {close_prices.index.min():%Y-%m-%d}")
# 显示文字：最后一个交易日：  `{close_prices.index.max():%Y-%m-%d}`
print(f"Last session:  {close_prices.index.max():%Y-%m-%d}")

# %%
macro_df = load_macro()
assert macro_df.n_unique("timestamp") == len(macro_df)

yield_curve = (
    macro_df.select("timestamp", (pl.col("YIELD_CURVE_SLOPE") / 100).alias("slope"))
    .drop_nulls()
    .to_pandas()
    .set_index("timestamp")
)
yield_curve_aligned = yield_curve.reindex(close_prices.index, method="ffill")
assert not yield_curve_aligned["slope"].isna().any()
regime = (yield_curve_aligned["slope"] > REGIME_THRESHOLD).astype(int)

# 显示文字：可用的收益率曲线观测数：`{len(yield_curve):,}`
print(f"Yield-curve observations available: {len(yield_curve):,}")
# 显示文字：ETF 交易日中处于风险偏好状态的比例：`{regime.mean():.1%}`
print(f"Risk-on share of ETF sessions: {regime.mean():.1%}")

# %% [markdown]
# <a id="3-build-one-set-of-target-weights"></a>
#
# ## 3. 构建一组目标权重
#
# 从这里到本节结束，两种模拟共用全部步骤。本节生成的权重矩阵是两种模拟获得的同一份输入，因此结果上的任何差异都只能来自各自使用这份输入的方式。

# %%
daily_returns = close_prices.pct_change()
cumulative_return = close_prices.pct_change(LOOKBACK_PERIOD)
realized_vol = daily_returns.rolling(LOOKBACK_PERIOD).std() * np.sqrt(252)
momentum_score = cumulative_return / realized_vol
momentum_rank = momentum_score.rank(axis=1, ascending=False)

# %%
weights = pd.DataFrame(np.nan, index=close_prices.index, columns=ETF_SYMBOLS)
month = close_prices.index.to_period("M")
rebalance_dates = pd.DatetimeIndex(close_prices.index.to_series().groupby(month).last())

first_valid_momentum = momentum_rank.dropna(how="all").index[0]
first_day = close_prices.index[0]
weights.loc[first_day, :] = 0.0
weights.loc[first_day, "AGG"] = 0.60
weights.loc[first_day, "TLT"] = 0.40

for date in rebalance_dates:
    weights.loc[date, :] = 0.0
    if date < first_valid_momentum or date not in momentum_rank.index:
        weights.loc[date, "AGG"] = 0.60
        weights.loc[date, "TLT"] = 0.40
        continue

    if regime.loc[date] == 1:
        ranks = momentum_rank.loc[date]
        top_n_etfs = ranks[ranks <= TOP_N].index.tolist()
        weight = 1.0 / len(top_n_etfs) if len(top_n_etfs) > 0 else 0
        for etf in top_n_etfs:
            weights.loc[date, etf] = weight
    else:
        weights.loc[date, "AGG"] = 0.60
        weights.loc[date, "TLT"] = 0.40

weights = weights.ffill()
assert not weights.isna().any().any()
np.testing.assert_allclose(weights.sum(axis=1).to_numpy(), 1.0, rtol=0, atol=1e-12)

# %% [markdown]
# <a id="4-run-it-as-arithmetic"></a>
#
# ## 4. 用数组运算模拟策略
#
# 整个模拟只需三步。将权重矩阵滞后一行，使每个交易日采用前一日收盘时生成的权重。将其与日收益率矩阵逐元素相乘，再对所有资产求和，得到组合当天的收益率。最后扣除与目标权重变动幅度成正比的成本。
#
# 这一算法始终没有模拟账户。它不记录份额、现金或成交，而是假定组合始终处于目标权重，并获得目标资产从前一日收盘到当日收盘的收益。这样计算收益与实际买入资产是两回事。

# %%
shifted_weights_vbt = weights.shift(1).fillna(0)
returns_vbt = close_prices.pct_change().fillna(0)
portfolio_returns_vbt = (shifted_weights_vbt * returns_vbt).sum(axis=1)

# 在 t 时点选定的目标权重，从 t+1 收益区间开始执行。
target_turnover = weights.diff().fillna(weights).abs().sum(axis=1)
executed_turnover = target_turnover.shift(1).fillna(0)
cost_drag = executed_turnover * ARRAY_TURNOVER_COST

portfolio_returns_vbt_net = portfolio_returns_vbt - cost_drag
equity_vbt = INITIAL_CASH * (1 + portfolio_returns_vbt_net).cumprod()

# 显示文字：数组运算的期末净值：$`{equity_vbt.iloc[-1]:,.0f}`
print(f"Array arithmetic, ending equity: ${equity_vbt.iloc[-1]:,.0f}")
# 显示文字：样本期内计费的累计换手金额：组合价值的 `{executed_turnover.sum():.1f}` 倍
print(f"Turnover charged over the sample: {executed_turnover.sum():.1f}x portfolio value")

# %% [markdown]
# <a id="5-run-it-as-an-account"></a>
#
# ## 5. 用账户模拟策略
#
# 引擎逐根 K 线遍历历史价格，每根 K 线都调用一次策略对象。这里的策略只读取收到的目标权重，并要求经纪商将账户调至这些权重。权重由引擎的上下文数据表传入，这张表就是第 3 节构建的矩阵。生成订单、确定头寸大小和模拟成交都由引擎负责。`ExecutionMode.NEXT_BAR` 指定在当前 K 线上提交的订单按下一根 K 线的开盘价成交。


# %%
class WeightRebalanceStrategy(Strategy):
    # 中文说明
    # 按上下文中预先计算的目标权重调仓。
    #
    # 调用 broker.rebalance_to_weights()，由引擎在内部确定头寸大小、生成订单并模拟成交。
    """Rebalance to precomputed target weights from context.

    Uses broker.rebalance_to_weights() - the Engine handles position
    sizing, order generation, and fill simulation internally.
    """

    def __init__(self, assets):
        self.assets = assets

    def on_data(self, timestamp, data, context, broker):
        target_weights = {}
        for asset in self.assets:
            w = context.get(f"w_{asset}", 0.0)
            if w is not None and not np.isnan(w):
                target_weights[asset] = w
        broker.rebalance_to_weights(target_weights)


# %%
# 为 ml4t-backtest 引擎准备数据（价格数据须为长格式）
etf_long = etf_pl.select(
    [
        "timestamp",
        "symbol",
        "open",
        "high",
        "low",
        "close",
        "volume",
    ]
)

# 用各时间戳对应的目标权重构建 context_df
weight_records = []
for date in weights.index:
    row = {"timestamp": pd.Timestamp(date)}
    for sym in ETF_SYMBOLS:
        w = weights.loc[date, sym]
        row[f"w_{sym}"] = float(w) if not np.isnan(w) else 0.0
    weight_records.append(row)

context_df = pl.DataFrame(weight_records).with_columns(pl.col("timestamp").cast(pl.Datetime("us")))
# 将上下文数据的时间戳与价格数据的时间戳对齐
etf_long = etf_long.with_columns(pl.col("timestamp").cast(pl.Datetime("us")))

# %% [markdown]
# 下面运行顺序模拟。它给出两项计数，分别回答不同的问题。`num_fills` 统计成交笔数。`trades` 列表记录的是另一类事件：引擎在平仓、头寸反向或减仓时追加交易记录，并在最后一个交易日将每个仍未平仓的头寸按市价计值后记入列表。因此，开仓和加仓操作本身都不会出现在列表中。

# %%
feed = DataFeed(prices_df=etf_long, context_df=context_df)
strategy = WeightRebalanceStrategy(assets=ETF_SYMBOLS)

config = BacktestConfig(
    initial_cash=INITIAL_CASH,
    execution_mode=ExecutionMode.NEXT_BAR,
    commission_rate=ENGINE_COMMISSION,
    slippage_rate=ENGINE_SLIPPAGE,
    calendar="NYSE",
)
engine = Engine(feed=feed, strategy=strategy, config=config)

results_ml4t = engine.run()

ec_ml4t = results_ml4t["equity"]
equity_ml4t = pd.Series(
    ec_ml4t.values, index=[t.date() if hasattr(t, "timestamp") else t for t in ec_ml4t.timestamps]
)
portfolio_returns_ml4t = equity_ml4t.pct_change().dropna()

# 显示文字：顺序模拟账户的期末净值：$`{equity_ml4t.iloc[-1]:,.0f}`
print(f"Sequential account, ending equity: ${equity_ml4t.iloc[-1]:,.0f}")
print(f"Fills: {results_ml4t['num_fills']:,}")
# 显示文字：已平仓、已减仓或仍未平仓的头寸数：`{len(results_ml4t['trades']):,}`
print(f"Closed, reduced or still-open positions: {len(results_ml4t['trades']):,}")

# %% [markdown]
# 在计算任何比较统计量之前，先按日期对齐两条收益率序列。这样就能排除日期集合不同对框架比较的影响。

# %%
array_returns = portfolio_returns_vbt_net.copy()
engine_returns = portfolio_returns_ml4t.copy()
array_returns.index = pd.to_datetime(array_returns.index)
engine_returns.index = pd.to_datetime(engine_returns.index)
comparison_returns = pd.concat(
    {"array_based": array_returns, "ml4t_backtest": engine_returns}, axis=1, join="inner"
).dropna()
assert comparison_returns.index.is_unique
assert not comparison_returns.isna().any().any()

# %% [markdown]
# <a id="6-compare-the-two-with-one-metric-implementation"></a>
#
# ## 6. 用同一套指标计算方法比较两次回测
#
# 两条收益率序列都交给相同的 `PortfolioAnalysis` 对象处理，因此两边的夏普比率、索提诺比率和回撤都由完全相同的代码计算。这比看起来更重要：两个回测库对同一组收益率报出不同的夏普比率，这种情况很常见，却完全不能说明策略有何差异，因为差别来自年化方法或无风险利率口径。比较引擎，应当比较它们生成的收益率序列，而不能只看各自的报告。

# %%
vbt_analysis = PortfolioAnalysis(
    returns=comparison_returns["array_based"].to_numpy(), periods_per_year=252
)
ml4t_analysis = PortfolioAnalysis(
    returns=comparison_returns["ml4t_backtest"].to_numpy(), periods_per_year=252
)

vbt_stats = vbt_analysis.compute_summary_stats()
ml4t_stats = ml4t_analysis.compute_summary_stats()

metrics_labels = [
    "Total Return (%)",
    "CAGR (%)",
    "Volatility (%)",
    "Sharpe",
    "Sortino",
    "Max Drawdown (%)",
]
metric_scales = [100, 100, 100, 1, 1, 100]
vbt_vals = [
    vbt_stats.total_return,
    vbt_stats.annual_return,
    vbt_stats.annual_volatility,
    vbt_stats.sharpe_ratio,
    vbt_stats.sortino_ratio,
    vbt_stats.max_drawdown,
]
ml4t_vals = [
    ml4t_stats.total_return,
    ml4t_stats.annual_return,
    ml4t_stats.annual_volatility,
    ml4t_stats.sharpe_ratio,
    ml4t_stats.sortino_ratio,
    ml4t_stats.max_drawdown,
]

# %% [markdown]
# 表中两组结果均使用共同日期的收益率，并以同一套代码计算指标。两者在交易执行和交易摩擦方面的假设仍有意保留差异。

# %%
parity_df = pl.DataFrame(
    {
        "metric": metrics_labels,
        "array_based": [float(v) * scale for v, scale in zip(vbt_vals, metric_scales, strict=True)],
        "ml4t_backtest": [
            float(value) * scale for value, scale in zip(ml4t_vals, metric_scales, strict=True)
        ],
        "array_minus_engine": [
            (float(vbt) - float(engine)) * scale
            for vbt, engine, scale in zip(vbt_vals, ml4t_vals, metric_scales, strict=True)
        ],
    }
)
parity_df

# %%
vbt_total = vbt_stats.total_return
ml4t_total = ml4t_stats.total_return
rel_diff = abs(vbt_total - ml4t_total) / max(abs(vbt_total), 0.0001)
ending_gap = float(equity_vbt.iloc[-1] - equity_ml4t.iloc[-1])
correlation = comparison_returns.corr().iloc[0, 1]

# 显示文字：参与比较的共同交易日收益率观测数：`{len(comparison_returns):,}`
print(f"Common daily returns compared: {len(comparison_returns):,}")
# 显示文字：两条收益率序列的相关系数：`{correlation:.4f}`
print(f"Correlation between the two return series: {correlation:.4f}")
# 显示文字：总收益率的相对差异：`{rel_diff:.1%}`
print(f"Total return, relative difference: {rel_diff:.1%}")
# 显示文字：期末净值差（数组运算减顺序模拟）：$`{ending_gap:,.0f}`
print(f"Ending equity, array minus sequential: ${ending_gap:,.0f}")

# %% [markdown]
# 从这四个数字中可以依次读出两点。
#
# 相关系数反映的是逐日表现。两条序列对应同一组标的，目标持仓也几乎相同，因此相关系数接近一。这说明两次回测对于哪些日子表现好、好到什么程度，给出了大体一致的结果。相关系数却不能说明收益水平：即使每天的收益率都相差一个很小的固定值，相关系数也反映不出来，但这一差距会通过复利不断累积，决定最终的财富差距。
#
# 真正重要的是总收益率的相对差异，它体现了微小的日收益率差距经过十四年复利累积的结果。两次回测每交易一美元的成本相同，因此剩下的差异来自执行协议：一种假定组合已经持有目标资产，直接获得相邻收盘价之间的收益，另一种则必须在下次开盘时用手头的现金按整数份额买入。`07_engine_divergence_anatomy` 将逐项拆解这些因素。在这里，它们共同起作用，无法区分各自的贡献。

# %% [markdown]
# <a id="7-what-the-gap-looks-like-over-time"></a>
#
# ## 7. 差距如何随时间变化
#
# 第一张图用同一坐标轴绘制两条净值曲线。第二张图绘制两者之差。两条线看起来完全重合，要看清它们之间缓慢扩大的差距，只能把差值画出来。

# %%
fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=equity_vbt.index,
        y=equity_vbt,
        name="Array arithmetic",
        line=dict(color=COLORS["blue"], width=2),
    )
)

fig.add_trace(
    go.Scatter(
        x=equity_ml4t.index,
        y=equity_ml4t,
        name="Sequential engine",
        line=dict(color=COLORS["neutral"], width=2, dash="dash"),
    )
)

# 显示文字：日期
# 显示文字：投资组合净值（美元）
fig.update_layout(
    title=(
        "Two simulations of one strategy, matched on cost per dollar traded"
        "<br><sup>US-listed ETF basket; monthly rebalance; equity in USD, "
        "starting from the same cash</sup>"
    ),
    xaxis_title="Date",
    yaxis_title="Portfolio equity (USD)",
    height=500,
    legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
)
# 显示文字：折线图展示同一策略在两种模拟方式下的组合净值，以美元计。深蓝色实线代表数组运算，灰色虚线代表顺序引擎，两条曲线从相同的初始资金出发，共用同一坐标轴。两者使用相同的权重和价格，差别在于前者在整个面板上以向量化运算应用权重，后者则按时间顺序逐个交易日处理。共用坐标轴可以看出方法差异对净值水平的影响。
show_plotly_with_alt(
    fig,
    (
        "Line chart of portfolio equity in US dollars for one strategy under two simulators, "
        "the array-arithmetic run in solid navy and the sequential-engine run in dashed grey, "
        "both from the same starting capital on one axis. The two consume the same weights "
        "and the same prices; what differs is that one applies the weights as vectorized "
        "arithmetic over the whole panel and the other steps through sessions in order. Drawn "
        "on a shared axis to show what that difference in method does to the level."
    ),
)

# %%
# 净值差随时间的变化（对齐索引类型）
eq_vbt_dt = equity_vbt.copy()
eq_ml4t_dt = equity_ml4t.copy()
eq_vbt_dt.index = pd.to_datetime(eq_vbt_dt.index)
eq_ml4t_dt.index = pd.to_datetime(eq_ml4t_dt.index)
shared_eq = eq_vbt_dt.index.intersection(eq_ml4t_dt.index)
diff_series = eq_vbt_dt.loc[shared_eq] - eq_ml4t_dt.loc[shared_eq]

fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=diff_series.index,
        y=diff_series,
        name="Array minus sequential",
        line=dict(color=COLORS["copper"], width=2),
    )
)

fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"])

# 显示文字：日期
# 显示文字：净值差：数组运算减顺序模拟（美元）
fig.update_layout(
    title=(
        "Array equity minus sequential equity, over the sample"
        "<br><sup>Array equity minus sequential equity, in USD; positive means the "
        "arithmetic is ahead</sup>"
    ),
    xaxis_title="Date",
    yaxis_title="Array minus sequential equity (USD)",
    height=400,
)
_nonzero_diff = diff_series[diff_series.abs() > 0]
_sign_changes = int(((_nonzero_diff > 0) != (_nonzero_diff > 0).shift(1)).iloc[1:].sum())
# 显示文字：折线图按日期绘制数组运算净值减去顺序模拟净值的差额，以美元计，零值处用虚线标出。曲线在虚线上方表示数组运算的净值较高，在虚线下方表示顺序引擎的净值较高。这里只画差值，因为这样能分辨出在上图中小于曲线线宽的变化。
show_plotly_with_alt(
    fig,
    (
        "Line chart of array equity minus sequential equity in US dollars against date, with "
        "a dashed line at zero. Above the line the arithmetic run is ahead and below it the "
        "engine is. Drawn as a difference rather than as two curves because a difference "
        "resolves changes that are smaller than the line width on the panel above."
    ),
)

# %% [markdown]
# <a id="8-what-is-still-different-between-the-two-runs"></a>
#
# ## 8. 两次回测还有哪些差异
#
# 两次回测每交易一美元的成本相同。仍有五处不同，每一处都是人为选定的建模假设，并非库的固有特性。
#
# | | 数组运算 | 顺序引擎 |
# |---|---|---|
# | 调仓需要付出什么成本 | 每个交易日都免费恢复目标权重，只有权重矩阵发生变化时才按换手计费 | 每次调整持仓都要实际下单：`on_data` 在每个交易日调用 `rebalance_to_weights`，由此产生的每笔交易都承担佣金和滑点 |
# | 何时执行目标权重 | 立即生效，作为计算下一个收盘到收盘区间收益率的权重 | 在当前 K 线下单，在下一根 K 线成交 |
# | 以什么价格成交 | 隐含采用收盘价，因为收益率按相邻两个收盘价计算 | 以下一根 K 线的开盘价为基础，按滑点率向不利于订单的方向调整 |
# | 按什么计费 | 按目标权重的变化计费，无论交易实际上能否执行 | 按实际成交的名义金额计费 |
# | 账户持有什么 | 权重，可以取任意实数 | 用现有现金买入的整数份额 |
#
# 第一行的差异影响最大，也最不容易察觉。简单地说成“引擎会交易，数组实现不会交易”是错的。`(weights.shift(1) * returns).sum(axis=1)` 在首日之后的每个交易日都重新应用完整的目标权重，而 `weights.shift(1).fillna(0)` 使数组账户在首日空仓。因此，数组实现实际上也每天恢复目标权重：价格变动使隐含的持仓权重偏离目标，公式算到下一行就将它们调回。差别在于如何计费。`cost_drag` 由 `weights.diff()` 算出，同样滞后一个交易日。因此，数组实现只对下方输出的 78 次目标权重变动计费，每次都在新目标生效并开始产生收益的交易日扣费。
#
# 引擎无法这样处理。恢复目标权重就要发送订单，下方的计数显示了同样的调仓在引擎中要付出的代价：在 3,522 次调仓尝试中，有 2,911 次实际向市场发出了订单，共产生 6,518 笔成交，每笔都承担佣金和滑点。两种模型都每天调仓，但只有一种为日常恢复目标权重付费。这就是第一行差异所产生的成本。
#
# 最后一行也容易被忽略，原因却不同。账户必须在有限的现金余额内按整数份额买入，因此无法始终精确达到目标权重。残余偏差也不以零为中心，因为只有向下取整才能始终满足现金约束。由此产生的权重偏离，随后就要付出第一行所列的成本来纠正。
#
# 这五项因素在这里共同起作用，本笔记本没有拆分它们的影响。`07_engine_divergence_anatomy` 每次只改变一项，分别衡量其影响。

# %%
# 用 fillna(weights) 将初始配置也计入换手，与第 5 节中 executed_turnover 的处理方式一致。
_weight_change_dates = int((weights.diff().fillna(weights).abs().sum(axis=1) > 0).sum())
# 显示文字：面板中的交易日数：                  `{len(close_prices):,}`
print(f"Sessions in the panel:                  {len(close_prices):,}")
# 显示文字：权重矩阵发生变化的交易日数：        `{_weight_change_dates:,}`
print(f"Dates the weight matrix changes:        {_weight_change_dates:,}")
# 显示文字：引擎尝试调仓的次数：        `{len(close_prices):,}`
print(f"Rebalances the engine attempted:        {len(close_prices):,}")
# 显示文字：其中产生交易的次数：   `{results_ml4t['num_rebalance_events']:,}`
print(f"Of those, ones that produced a trade:   {results_ml4t['num_rebalance_events']:,}")
print(f"Fills:                                  {results_ml4t['num_fills']:,}")
# 显示文字：数组运算计费的累计换手金额：     组合价值的 `{executed_turnover.sum():.1f}` 倍
print(f"Turnover charged on the array side:     {executed_turnover.sum():.1f}x portfolio value")

# %% [markdown]
# <a id="9-which-one-to-reach-for"></a>
#
# ## 9. 如何选择实现方式
#
# | 要回答的问题 | 优先采用 | 原因 |
# |---|---|---|
# | 这条规则在参数网格上的表现如何？ | 数组运算 | 一次矩阵运算就能覆盖整个历史区间，一百组参数也只需做一百次低成本运算 |
# | 这里究竟有没有信号？ | 数组运算 | 初筛只需排名准确，无须精确模拟成交 |
# | 这条规则实际执行下来会赚多少？ | 顺序引擎 | 要从一条收益率序列得到可执行策略的业绩记录，就要考虑成交、现金和持仓份额 |
# | 订单未成交或触发止损时会怎样？ | 顺序引擎 | 数组实现无法表达依赖账户自身状态的决策 |
# | 两种实现的结果是否一致？ | 写清各自的假设后，两者均可 | 结果是否一致取决于协议，与选用哪个库无关 |
#
# 顺序很重要：先确定交易协议，再选择最便于明确表述和核查该协议的实现方式。如果先选库，再从库的实际行为反推协议，就会在无意中引入第 8 节所列的假设。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **同一策略的两次回测即使使用相同的信号、投资标的和成本费率，期末财富也可能不同。** 差距来自执行协议，其中每个环节都需要作出选择：在哪根 K 线上下单、以什么价格成交、头寸可以细分到什么程度，以及是否受现金约束。
# 2. **日收益率序列的相关系数几乎无法用于检验回测结果是否一致。** 日收益率之间微小而持续的差异会通过复利累积成巨大的财富差距，同时相关系数仍可接近一。应当比较净值水平，并跟踪它们随时间的变化。
# 3. **直接比较收益率序列，不要只比较报告。** 各库采用的年化方法和无风险利率口径不同，会影响夏普比率和回撤等统计结果。因此，即使两个引擎生成相同的收益率序列，报告的统计量也可能不同。应使用同一套指标代码处理两条序列。
# 4. **两种方式都不是标准答案。** 数组运算并非顺序引擎的近似，引擎也不一定正确。值得信赖的是准确实现了预期测试协议的那一种。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 两次回测共用同一组固定标的，其中十只基金均由人工挑选，且都存续至今，因此两次回测都存在选择偏差和幸存者偏差。
# - 此处测得的差距是四项差异共同作用的结果。本笔记本没有将其中任何一部分归因于某一项差异。
# - 顺序引擎按固定比例将滑点计入成交价，该比例不随订单规模或当时的市场成交量变化。第 18 章将改用同时考虑这两个因素的成本模型。
#
# **下一步：** `07_engine_divergence_anatomy` 每次只改变一项执行假设，分别衡量其影响。第 16.3 节深入讨论速度与模拟精度之间的权衡。
