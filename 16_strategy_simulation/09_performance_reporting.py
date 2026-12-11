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
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# <a id="reporting-a-backtest-so-somebody-else-can-audit-it"></a>
#
# # 怎样报告回测结果，才能让别人独立核查？
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
#
# 回测结束时，手里是一批成交、持仓及权益记录。报告需要从中提取一组精简的数字，让没有运行这次回测的人也能判断结果是否可信。本笔记本为一个策略制作这份报告，原样沿用 `04_single_asset_ml4t_backtest` 的 RSI 规则与执行约定，并解释各部分的用途。
#
# 报告刻意将四类证据分开，因为它们回答的问题不同，混在一起很容易显得策略比实际更好。这四类证据分别是组合自身的净值路径、组合与同等条件下基准的关系、资金实际承担风险的时间比例，以及已经平仓的完整交易表现如何。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 用相同策略分别运行含成本和无成本的回测，将两者的差额解读为实施策略的代价。
# - 构建一个通过同一引擎、在相同日期交易同一资产的基准，使比较能够分离出交易规则自身的影响。
# - 只用已平仓交易报告往返交易统计量，并说明为什么样本期末未平仓的头寸要计入权益曲线，却不能计入胜率。
# - 对佣金和滑点各计一次，并将交易损益与账户价值变化对账以验证这一点。
# - 计算让此次回测恰好盈亏平衡的成本费率，同时说明该数值覆盖了哪些影响、存在哪些局限。
#
# <a id="book-reference"></a>
#
# ## 对应书中内容
#
# 第 16 章第 16.5 节（绩效指标与报告）。
#
# <a id="prerequisites"></a>
#
# ## 预备知识
#
# - `04_single_asset_ml4t_backtest` 规定了本报告采用的策略、预热期与成交约定。

# %% [markdown]
# <a id="setup"></a>
#
# ## 环境设置

# %%
# 中文说明
# 利用按相同约定运行的 BTC 回测生成可供核查的绩效报告。
"""Build an auditable performance report from protocol-matched BTC backtests."""

import itertools
import re

import numpy as np
import plotly.graph_objects as go
import polars as pl
from IPython.display import display
from ml4t.backtest import BacktestConfig, DataFeed, Engine, ExecutionMode, Strategy
from ml4t.backtest.analytics import MAEMFEAnalyzer, TradeAnalyzer
from ml4t.backtest.config import ExecutionPrice, ShareType
from ml4t.diagnostic.integration import portfolio_analysis_from_result
from ml4t.diagnostic.visualization import add_annotation
from ml4t.diagnostic.visualization.portfolio import (
    plot_cumulative_returns,
    plot_drawdown_underwater,
    plot_monthly_returns_heatmap,
    plot_rolling_sharpe,
)

from data import load_crypto_perps
from utils.style import COLORS, ml4t_diverging, show_plotly_with_alt

# %% tags=["parameters"]
# 正式运行的默认设置；Papermill 在此单元之后注入覆盖值
START_DATE = "2020-01-01"
END_DATE = "2024-01-01"
INITIAL_CASH = 100_000
FEES = 0.001  # 每笔成交 10 个基点
SLIPPAGE = 0.0005  # 每笔成交 5 个基点
RSI_PERIOD = 14
RSI_LOWER = 30
RSI_UPPER = 70
POSITION_SIZE = 0.95
ROLLING_WINDOW_DAYS = 365
N_BARS = 0  # 取 0 使用完整日期范围；正数表示仅保留最近指定数量的 K 线

# %% [markdown]
# <a id="what-each-setting-decides"></a>
#
# ### 各项设置决定什么
#
# **RSI 周期。** 决定计算指标时对多少天的上涨与下跌幅度求平均，也决定预热期长度。在积累足够多的 K 线前，信号尚未产生，策略也不允许交易。
#
# **入场与退出阈值。** 指标跌破下阈值时买入，升破上阈值时卖出。两个阈值之间留出间隔，可避免策略因每一次小幅波动就反复改变持仓。
#
# **头寸规模。** 指做多时目标持仓占账户权益的比例。这里有意设为小于一：下单时还不知道下一根 K 线的开盘成交价，如果正好以满仓为目标，便没有现金余量应对向上跳空。
#
# **佣金与滑点。** 两者都按每笔成交计。佣金按交易名义金额收取；滑点体现从决策到成交期间，成交价格向不利于订单的方向偏离。这里显式设置两项费率，在计算毛收益的回测中同时关闭，这样实施成本就表现为两次回测可比较的差额。
#
# **K 线数量上限。** 零表示使用整个日期范围，正数表示只保留最近指定数量的 K 线。这样无需改代码就可以缩小运行规模。

# %%
# 显示文字：信号：`{RSI_PERIOD}` 日 RSI，低于 `{RSI_LOWER}` 买入，高于 `{RSI_UPPER}` 卖出
print(f"Signal:   {RSI_PERIOD}-day RSI, buy below {RSI_LOWER}, sell above {RSI_UPPER}")
# 显示文字：仓位：做多时以账户权益的 `{POSITION_SIZE:.0%}` 为目标，允许非整数交易单位
print(f"Sizing:   target {POSITION_SIZE:.0%} of equity when long, fractional units")
# 显示文字：成本：每笔成交的佣金 `{FEES:.2%}`、滑点 `{SLIPPAGE:.2%}`；仅用于净收益策略回测
print(f"Costs:    {FEES:.2%} commission and {SLIPPAGE:.2%} slippage per fill, net run only")
# 显示文字：初始资金：`{INITIAL_CASH:,}` USDT
print(f"Capital:  {INITIAL_CASH:,} USDT")
# 显示文字：样本：`{START_DATE}` 至 `{END_DATE}`，交易日按 UTC 划分
print(f"Sample:   {START_DATE} to {END_DATE}, UTC days")

# %% [markdown]
# <a id="1-rebuild-the-exact-backtest-being-reported"></a>
#
# ## 1. 精确重建报告所对应的回测
#
# 策略刻意沿用 `04_single_asset_ml4t_backtest` 的原规则。RSI 用简单滚动平均分别计算上涨与下跌幅度，因此只有积累完整预热窗口后才有第一个有效值。信号根据 UTC 当日收盘价生成，于收盘后提交，在下一个 UTC 日开盘时成交。

# %% [markdown]
# <a id="rsi-indicator"></a>
#
# ### RSI 指标


# %%
def compute_rsi(close: pl.Series, period: int = 14) -> pl.Series:
    # 中文说明
    # 用上涨幅度与下跌幅度的简单滚动均值计算 RSI。
    """Compute RSI from simple rolling mean gains and losses."""
    delta = close.diff()
    gain = delta.clip(lower_bound=0.0)
    loss = (-delta).clip(lower_bound=0.0)
    avg_gain = gain.rolling_mean(window_size=period, min_samples=period)
    avg_loss = loss.rolling_mean(window_size=period, min_samples=period)

    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


# %% [markdown]
# <a id="rsi-strategy"></a>
#
# ### RSI 策略
#
# 目标权重直接表达配置规则。允许交易分数单位，可以避免取整导致的头寸截断；对 BTC 这样的高单价资产，这一点尤其重要。


# %%
class RSIMeanReversionStrategy(Strategy):
    # 中文说明
    # 只做多的 RSI 阈值策略。
    """Long-only RSI threshold strategy."""

    def __init__(
        self,
        rsi_lower: float = 30,
        rsi_upper: float = 70,
        position_size: float = 0.95,
    ):
        self.rsi_lower = rsi_lower
        self.rsi_upper = rsi_upper
        self.position_size = position_size

    def on_data(self, timestamp, data, context, broker):
        # 中文说明
        # 根据收盘价计算的 RSI 状态提交目标权重订单。
        """Submit target-weight orders from the close-based RSI state."""
        rsi = context.get("rsi")
        if rsi is None or np.isnan(rsi):
            return

        asset = "BTCUSDT"
        if data.get(asset) is None:
            return

        position = broker.get_position(asset)
        is_in_position = position is not None and position.quantity > 0

        if not is_in_position and rsi < self.rsi_lower:
            broker.order_target_percent(asset, self.position_size)
        elif is_in_position and rsi > self.rsi_upper:
            broker.order_target_percent(asset, 0.0)


# %% [markdown]
# <a id="a-benchmark-that-faced-the-same-conditions"></a>
#
# ### 让基准面对同样的条件
#
# 买入持有适合作为单资产只做多规则的基准，但稍不留意就会让基准占到便宜。这里让它与策略共用引擎、K 线、目标敞口、次日开盘成交方式、分数交易单位、交易日历及成本。
#
# 它还必须经历相同的预热期。RSI 策略在指标产生数值前不能下单，如果基准在第一根 K 线就买入，它便在策略不允许交易的窗口内提前持仓。本例中该窗口恰好上涨，基准因此得到的优势会相当大，看上去就像基准击败了策略。因此两者都等到信号可用时开始交易，唯一的差异是交易规则。


# %%
class BuyAndHoldStrategy(Strategy):
    # 中文说明
    # 在首根允许交易的 K 线上买入一次，并持有至样本期末。
    """Buy once on the first tradable bar and hold to the end of the sample."""

    def __init__(self, position_size: float = 0.95):
        self.position_size = position_size
        self.submitted = False

    def on_data(self, timestamp, data, context, broker):
        # 中文说明
        # 在策略也有资格交易的第一根 K 线上入场。
        """Enter on the first bar the strategy could also have traded."""
        asset = "BTCUSDT"
        rsi = context.get("rsi")
        if rsi is None or np.isnan(rsi):
            return
        if not self.submitted and data.get(asset) is not None:
            broker.order_target_percent(asset, self.position_size)
            self.submitted = True


# %% [markdown]
# <a id="canonical-daily-bars-and-indicator-context"></a>
#
# ### 标准日线与计算指标所需的历史
#
# BTC 永续合约的原始数据为小时线。聚合为 UTC 日线时，保留标准键 `symbol` 和 `timestamp`，并在计算任何信号前校验开高低收（OHLC）数据约定。

# %%
_crypto = load_crypto_perps(
    symbols=["BTCUSDT"],
    start_date=START_DATE,
    end_date=END_DATE,
)
prices_df = (
    _crypto.filter(
        (pl.col("symbol") == "BTCUSDT")
        & (pl.col("timestamp") >= pl.lit(START_DATE).str.to_datetime().dt.replace_time_zone("UTC"))
        & (pl.col("timestamp") < pl.lit(END_DATE).str.to_datetime().dt.replace_time_zone("UTC"))
    )
    .sort("timestamp")
    .with_columns(pl.col("timestamp").dt.replace_time_zone(None))
    .group_by_dynamic("timestamp", every="1d", group_by="symbol")
    .agg(
        pl.col("open").first(),
        pl.col("high").max(),
        pl.col("low").min(),
        pl.col("close").last(),
        pl.col("volume").sum(),
    )
    .sort(["symbol", "timestamp"])
)
if N_BARS > 0:
    prices_df = prices_df.tail(N_BARS)

price_columns = ["open", "high", "low", "close"]
assert prices_df.n_unique(["symbol", "timestamp"]) == len(prices_df)
assert prices_df["symbol"].unique().to_list() == ["BTCUSDT"]
assert prices_df.select(pl.col(price_columns).is_not_null().all()).row(0) == (True,) * 4
assert prices_df.select((pl.col(price_columns) > 0).all()).row(0) == (True,) * 4
assert prices_df.select((pl.col("high") >= pl.max_horizontal("open", "close", "low")).all()).item()
assert prices_df.select((pl.col("low") <= pl.min_horizontal("open", "close", "high")).all()).item()
assert len(prices_df) > RSI_PERIOD

# 显示文字：已加载 `{len(prices_df):,}` 条无重复的 BTC UTC 日线
print(f"Loaded {len(prices_df):,} unique BTC UTC-day bars")

# %%
rsi_values = compute_rsi(prices_df["close"], RSI_PERIOD)
context_df = prices_df.select("timestamp").with_columns(rsi_values.alias("rsi"))
rsi_valid = context_df["rsi"].drop_nulls().drop_nans()

assert len(rsi_valid) <= len(context_df) - RSI_PERIOD
assert rsi_valid.is_between(0, 100, closed="both").all()
# 显示文字：共 `{len(context_df):,}` 根 K 线，RSI 预热后剩余 `{len(rsi_valid):,}` 个有效观测值
print(f"RSI warmup leaves {len(rsi_valid):,} valid observations from {len(context_df):,} bars")

# %% [markdown]
# <a id="gross-net-and-benchmark-runs"></a>
#
# ### 策略毛收益、净收益与基准回测
#
# 策略毛收益与净收益两次回测采用相同的信号及执行时间。前者关闭模型中的交易成本，后者与基准回测都包含成本。`ShareType.FRACTIONAL`、`calendar="crypto"` 和 `ExecutionMode.NEXT_BAR` 分别明确头寸规模、年化方式与成交约定。

# %%
config_gross = BacktestConfig(
    initial_cash=INITIAL_CASH,
    execution_mode=ExecutionMode.NEXT_BAR,
    execution_price=ExecutionPrice.OPEN,
    commission_rate=0.0,
    slippage_rate=0.0,
    share_type=ShareType.FRACTIONAL,
    calendar="crypto",
)
config_net = BacktestConfig(
    initial_cash=INITIAL_CASH,
    execution_mode=ExecutionMode.NEXT_BAR,
    execution_price=ExecutionPrice.OPEN,
    commission_rate=FEES,
    slippage_rate=SLIPPAGE,
    share_type=ShareType.FRACTIONAL,
    calendar="crypto",
)

# %%
strategy_parameters = {
    "rsi_lower": RSI_LOWER,
    "rsi_upper": RSI_UPPER,
    "position_size": POSITION_SIZE,
}
results_gross = Engine(
    feed=DataFeed(prices_df=prices_df, context_df=context_df),
    strategy=RSIMeanReversionStrategy(**strategy_parameters),
    config=config_gross,
).run()
results_net = Engine(
    feed=DataFeed(prices_df=prices_df, context_df=context_df),
    strategy=RSIMeanReversionStrategy(**strategy_parameters),
    config=config_net,
).run()
benchmark_results = Engine(
    feed=DataFeed(prices_df=prices_df, context_df=context_df),
    strategy=BuyAndHoldStrategy(position_size=POSITION_SIZE),
    config=config_net,
).run()

assert results_gross.equity is not None and results_gross.equity.periods_per_year == 365
assert results_net.equity is not None and results_net.equity.periods_per_year == 365
assert benchmark_results.equity is not None and benchmark_results.equity.periods_per_year == 365
assert all(fill.asset == "BTCUSDT" for fill in results_net.fills)
assert all(fill.price_source == "open" for fill in results_net.fills)
assert len(benchmark_results.fills) == 1
assert len(benchmark_results.trades) == 1
assert benchmark_results.trades[0].status == "open"

# %%
run_summary = pl.DataFrame(
    {
        "run": ["RSI gross", "RSI net", "Buy and hold net"],
        "final_value_usdt": [
            float(results_gross["final_value"]),
            float(results_net["final_value"]),
            float(benchmark_results["final_value"]),
        ],
        "total_return_pct": [
            float(results_gross["total_return_pct"]),
            float(results_net["total_return_pct"]),
            float(benchmark_results["total_return_pct"]),
        ],
        "fills": [
            len(results_gross.fills),
            len(results_net.fills),
            len(benchmark_results.fills),
        ],
    }
).with_columns(pl.col(["final_value_usdt", "total_return_pct"]).round(2))
display(run_summary)

# %% [markdown]
# <a id="2-line-the-three-return-series-up-by-date"></a>
#
# ## 2. 按日期对齐三条收益序列
#
# 计算阿尔法、贝塔和信息比率时都会输入两个收益数组，并假定一组中的第 $i$ 个元素与另一组中的第 $i$ 个元素对应同一天。接口自身不会检查。只要一个序列少一天或早一天开始，所有相对基准的数字便会基于错位的数据计算，而程序不会报错。
#
# 因此先把三项结果转换为有日期键的每日数据表，按日期一对一连接，并显式声明两侧每个键应当各有一行。完成这些步骤之后才转换成数组。连接后的断言用来检查日期对齐是否得到保留。


# %%
def daily_return_frame(result, column_name: str) -> pl.DataFrame:
    # 中文说明
    # 返回每个日历日唯一一行、且按日期排序的收益数据表。
    """Return a unique, sorted calendar-day return frame."""
    frame = (
        result.to_daily_pnl(session_aligned=False)
        .select(pl.col("date"), pl.col("return_pct").alias(column_name))
        .sort("date")
    )
    assert frame.n_unique("date") == len(frame)
    return frame


# %%
daily_returns = (
    daily_return_frame(results_gross, "gross_return")
    .join(daily_return_frame(results_net, "net_return"), on="date", how="inner", validate="1:1")
    .join(
        daily_return_frame(benchmark_results, "benchmark_return"),
        on="date",
        how="inner",
        validate="1:1",
    )
)

assert len(daily_returns) == len(results_net.to_daily_pnl(session_aligned=False))
assert daily_returns.select(pl.all().is_not_null().all()).row(0) == (True,) * 4

analysis_gross = portfolio_analysis_from_result(results_gross, calendar="crypto")
analysis_net = portfolio_analysis_from_result(
    results_net,
    calendar="crypto",
    benchmark=daily_returns["benchmark_return"],
)
analysis_benchmark = portfolio_analysis_from_result(benchmark_results, calendar="crypto")

assert analysis_net.dates.to_list() == daily_returns["date"].to_list()
assert np.allclose(analysis_gross.returns, daily_returns["gross_return"], rtol=0, atol=1e-12)
assert np.allclose(analysis_net.returns, daily_returns["net_return"], rtol=0, atol=1e-12)
assert np.allclose(
    analysis_benchmark.returns,
    daily_returns["benchmark_return"],
    rtol=0,
    atol=1e-12,
)

elapsed_days = (daily_returns["date"].max() - daily_returns["date"].min()).days
elapsed_years = elapsed_days / 365.0
assert elapsed_years > 0
# 显示文字：已对齐 `{daily_returns['date'].min()}` 至 `{daily_returns['date'].max()}` 的 `{len(daily_returns):,}` 个加密资产日收益观测值
print(
    f"Aligned {len(daily_returns):,} crypto daily returns from "
    f"{daily_returns['date'].min()} to {daily_returns['date'].max()}"
)

# %% [markdown]
# 日收益与风险统计量采用 `crypto` 日历约定，按每年 365 个观测值计算。交易活动频率则用第一个与最后一个带日期键的观测值之间实际经过的时间。将两者分开，可以避免把行数除以 365 而将首尾日期多计一期的误差带入年数估计。

# %% [markdown]
# <a id="3-what-the-portfolio-earned-and-how-it-compares"></a>
#
# ## 3. 组合赚了多少？与基准相比如何？

# %%
metrics_gross = analysis_gross.compute_summary_stats()
metrics_net = analysis_net.compute_summary_stats()
metrics_benchmark = analysis_benchmark.compute_summary_stats()
dd_result = analysis_net.compute_drawdown_analysis()
dist = analysis_net.compute_returns_distribution()

# %% [markdown]
# 第一张表描述组合自身的路径：赚了多少、波动多大、跌得有多深。第二张表描述组合与基准的关系，其中每个数字都来自上面按日期对齐的收益向量，没有用分别计算的两份摘要来拼凑结果。
#
# 两表都只描述整个样本期。没有留出期，因此这里没有任何指标能估计规则在下一时期会有怎样的表现。

# %%
performance_table = pl.DataFrame(
    {
        "metric": [
            "Total return",
            "Annual return",
            "Annual volatility",
            "Sharpe ratio",
            "Sortino ratio",
            "Maximum drawdown",
            "Calmar ratio",
        ],
        "rsi_gross": [
            metrics_gross.total_return,
            metrics_gross.annual_return,
            metrics_gross.annual_volatility,
            metrics_gross.sharpe_ratio,
            metrics_gross.sortino_ratio,
            metrics_gross.max_drawdown,
            metrics_gross.calmar_ratio,
        ],
        "rsi_net": [
            metrics_net.total_return,
            metrics_net.annual_return,
            metrics_net.annual_volatility,
            metrics_net.sharpe_ratio,
            metrics_net.sortino_ratio,
            metrics_net.max_drawdown,
            metrics_net.calmar_ratio,
        ],
        "buy_hold_net": [
            metrics_benchmark.total_return,
            metrics_benchmark.annual_return,
            metrics_benchmark.annual_volatility,
            metrics_benchmark.sharpe_ratio,
            metrics_benchmark.sortino_ratio,
            metrics_benchmark.max_drawdown,
            metrics_benchmark.calmar_ratio,
        ],
    }
).with_columns(pl.col(["rsi_gross", "rsi_net", "buy_hold_net"]).round(4))

# %% [markdown]
# **采用一致回测约定的组合表现：**

# %%
display(performance_table)

# %%
benchmark_metrics = pl.DataFrame(
    {
        "metric": ["Annual alpha", "Beta", "Information ratio"],
        "rsi_net_vs_buy_hold": [
            metrics_net.alpha,
            metrics_net.beta,
            metrics_net.information_ratio,
        ],
    }
).with_columns(pl.col("rsi_net_vs_buy_hold").round(4))
display(benchmark_metrics)

# %%
# 显示文字：RSI 策略净总收益率：`{metrics_net.total_return:.2%}`
print(f"RSI net total return:        {metrics_net.total_return:.2%}")
# 显示文字：买入持有总收益率：`{metrics_benchmark.total_return:.2%}`
print(f"Buy-and-hold total return:   {metrics_benchmark.total_return:.2%}")
# 显示文字：RSI 策略净收益相对于基准的贝塔：`{metrics_net.beta:.2f}`
print(f"Beta of RSI net to benchmark: {metrics_net.beta:.2f}")

# %% [markdown]
# 对经常空仓的规则而言，贝塔低于一很自然：没有持仓就无法参与行情。这反映的是敞口。策略只要减少交易，就能将贝塔降到任意较低的水平；要判断它*实际持仓*的时段是否选得好，应看上表的阿尔法。

# %%
fig = plot_cumulative_returns(
    analysis_net,
    benchmark_label="Buy and hold",
    show_benchmark=True,
    log_scale=False,
)
fig.data[0].name = "RSI net"
fig.data[1].name = "Buy and hold"
fig.data[0].line.color = COLORS["blue"]
fig.data[1].line.color = COLORS["neutral"]
for trace in fig.data:
    add_annotation(
        fig,
        text=trace.name,
        x=trace.x[-1],
        y=trace.y[-1],
        xref="x",
        yref="y",
        xshift=8,
        xanchor="left",
        yanchor="middle",
        font={"color": trace.line.color, "size": 11},
    )
# 显示文字：累计收益率
fig.update_layout(
    title=(
        "Cumulative return, RSI rule against buy-and-hold"
        f"<br><sup>Net cumulative return; both target {POSITION_SIZE:.0%} of equity and fill at "
        "the next open</sup>"
    ),
    yaxis_title="Cumulative return",
    height=500,
    margin={"r": 105},
)
_curves = {
    trace.name: [float(v) for v in trace.y if v is not None and np.isfinite(v)]
    for trace in fig.data
}
_curve_phrase = "; ".join(
    f"{name} runs from {min(vals):.0%} to {max(vals):.0%} and ends at {vals[-1]:.0%}"
    for name, vals in _curves.items()
    if vals
)
# 显示文字：折线图展示两项规则的累计净收益率（百分比），两者使用相同的 K 线及成本。每条曲线在右端直接标注名称。两条线共用一条线性纵轴，因此较高的序列决定两者的图表尺度。
show_plotly_with_alt(
    fig,
    (
        "Line chart of net cumulative return in percent for two rules run on the same bars "
        "with the same costs, each direct-labelled at the right rather than in a legend. Both "
        "share one linear axis, so the taller series sets the scale for both."
    ),
)

# %% [markdown]
# <a id="4-how-much-of-the-time-capital-was-at-risk"></a>
#
# ## 4. 资金实际承担风险的时间有多少？
#
# 夏普比率并不能告诉我们策略在样本期内实际持仓了多久。两个夏普比率相同的规则，如果一个每天持仓，另一个仅在十分之一的时间持仓，其含义就完全不同。后者有闲置资金可另作他用，按每单位*实际投入*资金计算的收益也高得多。
#
# 总敞口按各头寸价值的绝对值计算，净敞口则保留方向符号。对于只做多的规则，两者相同。这一点值得核查：下方断言用运行记录验证“该策略从未做空”。

# %%
exposure_df = (
    results_net.to_portfolio_state_dataframe()
    .with_columns(
        gross_exposure_pct=pl.col("gross_exposure") / pl.col("equity"),
        net_exposure_pct=pl.col("net_exposure") / pl.col("equity"),
    )
    .sort("timestamp")
)
assert len(exposure_df) == len(prices_df)
assert exposure_df.select(pl.col("equity").is_finite().all()).item()
assert np.allclose(
    exposure_df["gross_exposure_pct"],
    exposure_df["net_exposure_pct"],
    rtol=0,
    atol=1e-12,
)

exposure_summary = pl.DataFrame(
    {
        "metric": [
            "Mean gross exposure",
            "Mean net exposure",
            "Maximum gross exposure",
            "Time invested",
        ],
        "value": [
            exposure_df["gross_exposure_pct"].mean(),
            exposure_df["net_exposure_pct"].mean(),
            exposure_df["gross_exposure_pct"].max(),
            (exposure_df["gross_exposure_pct"] > 1e-12).mean(),
        ],
    }
).with_columns(pl.col("value").round(4))
display(exposure_summary)

# %%
fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=exposure_df["timestamp"].to_list(),
        y=exposure_df["gross_exposure_pct"].to_list(),
        name="Gross exposure",
        line=dict(color=COLORS["blue"], width=2),
    )
)
fig.add_trace(
    go.Scatter(
        x=exposure_df["timestamp"].to_list(),
        y=exposure_df["net_exposure_pct"].to_list(),
        name="Net exposure",
        line=dict(color=COLORS["amber"], width=1, dash="dot"),
    )
)
# 显示文字：日期
# 显示文字：承担风险的权益比例
fig.update_layout(
    title=(
        "Gross and net exposure over the sample"
        "<br><sup>Position value divided by contemporaneous equity; net backtest</sup>"
    ),
    xaxis_title="Date",
    yaxis_title="Share of equity at risk",
    yaxis_tickformat=".0%",
    height=420,
    hovermode="x unified",
)
# 显示文字：折线图按日期显示总敞口（藏蓝色实线）和净敞口（琥珀色点线），二者都用当时的头寸价值除以当时的账户权益。持仓每日盯市，因此在两次成交之间，敞口会随着价格变动偏离开仓时的比例。总敞口不区分方向，净敞口保留正负号，因此只有所有头寸均为多头时两条曲线才会重合；本策略只做多。
show_plotly_with_alt(
    fig,
    (
        "Line chart of gross exposure in solid navy and net exposure in dotted amber, each as "
        "position value divided by contemporaneous equity, against date. Both are marked "
        "daily, so a position's exposure drifts between fills as prices move rather than "
        "holding at the level it was opened at. Gross counts position value regardless of "
        "direction and net counts it signed, so the two coincide only for a book that is "
        "entirely on one side and long; this strategy is long-only."
    ),
)

# %% [markdown]
# <a id="5-what-the-completed-round-trips-looked-like"></a>
#
# ## 5. 已完成的往返交易表现如何？
#
# 如果样本结束时尚有持仓，便有一笔交易未了结。权益曲线必须计入它，因为资金确实承担着风险，并按最后一个价格计值。但胜率、盈亏比和平均持有期都必须排除它，因为在平仓前，这些单笔交易结果尚未确定。如果报告恰好在未平仓头寸浮盈时把它计入，而提前一周结束的报告却将其排除，即使每个数字本身都是真的，也会轻易美化策略。
#
# 因此以下所有统计量都只使用满足 `status="closed"` 的交易；断言还会核对筛选后的笔数是否与引擎记录一致。

# %%
closed_trades = [trade for trade in results_net.trades if trade.status == "closed"]
open_trades = [trade for trade in results_net.trades if trade.status == "open"]
assert len(closed_trades) == int(results_net["num_trades"])
assert len(open_trades) <= 1

trades_df = results_net.to_trades_dataframe().filter(pl.col("status") == "closed")
assert len(trades_df) == len(closed_trades)
assert len(trades_df) > 0
assert trades_df["direction"].unique().to_list() == ["long"]

analyzer = TradeAnalyzer(closed_trades)
mfe_analyzer = MAEMFEAnalyzer(closed_trades)
trade_summary = pl.DataFrame(
    {
        "metric": [
            "Closed round trips",
            "Win rate",
            "Profit factor",
            "Payoff ratio",
            "Average net trade",
            "Average bars held",
            "MFE/MAE edge ratio",
            "Trade efficiency",
            "Mean MFE",
            "Mean MAE",
        ],
        "value": [
            float(analyzer.num_trades),
            analyzer.win_rate,
            analyzer.profit_factor,
            analyzer.payoff_ratio,
            analyzer.avg_trade,
            analyzer.avg_bars_held,
            mfe_analyzer.edge_ratio,
            mfe_analyzer.efficiency,
            mfe_analyzer.mfe_mean,
            mfe_analyzer.mae_mean,
        ],
    }
).with_columns(pl.col("value").round(4))
display(trade_summary)

# %% [markdown]
# 最大有利变动（MFE）和最大不利变动（MAE）概括的是已经发生的路径，说明每笔已平仓交易曾经历多大的有利与不利波动。如果没有单独设计验证程序，不能用这些统计量选择或验证止损、止盈水平。

# %%
trade_log = trades_df.select(
    "symbol",
    "entry_time",
    "exit_time",
    "direction",
    "pnl",
    "net_return",
    "mfe",
    "mae",
    "exit_reason",
    "bars_held",
)
display(trade_log)

# %%
exit_reasons = (
    trades_df.group_by("exit_reason")
    .agg(
        closed_trades=pl.len(),
        mean_net_pnl=pl.col("pnl").mean(),
        total_net_pnl=pl.col("pnl").sum(),
        win_rate=(pl.col("pnl") > 0).mean(),
    )
    .sort("closed_trades", descending=True)
)
display(exit_reasons)

# %% [markdown]
# <a id="6-charge-every-cost-exactly-once"></a>
#
# ## 6. 每项成本恰好计一次
#
# 滑点已包含在成交价格中：引擎记录的是实际成交价，它相对下单参考价格的不利偏差正是滑点。因此用成交价计算损益后再扣一次记录的滑点，会造成重复计费，使策略看起来比引擎记录的实际结果更差。要还原参考价口径的损益，先从已含滑点的价格中剥离入场和退出滑点，再将滑点金额与佣金各扣除一次：
#
# $$
# \text{net P\&L}
# = \text{reference-price P\&L}
# - \text{slippage cost}
# - \text{commission}.
# $$

# %%
all_trades_df = results_net.to_trades_dataframe()
assert all_trades_df["direction"].unique().to_list() == ["long"]

reconciled_trades = (
    all_trades_df.with_columns(
        entry_reference_price=pl.col("entry_price") - pl.col("entry_slippage"),
        exit_reference_price=pl.col("exit_price") + pl.col("exit_slippage"),
    )
    .with_columns(
        reference_gross_pnl=(pl.col("exit_reference_price") - pl.col("entry_reference_price"))
        * pl.col("quantity")
        * pl.col("multiplier"),
        slippage_cost=(pl.col("entry_slippage") + pl.col("exit_slippage"))
        * pl.col("quantity").abs()
        * pl.col("multiplier"),
    )
    .with_columns(
        execution_cost=pl.col("fees") + pl.col("slippage_cost"),
        reconciled_net_pnl=pl.col("reference_gross_pnl") - pl.col("slippage_cost") - pl.col("fees"),
    )
)
assert np.allclose(reconciled_trades["reconciled_net_pnl"], reconciled_trades["pnl"], atol=1e-8)

cost_reconciliation = reconciled_trades.select(
    pl.col("reference_gross_pnl").sum().alias("reference_price_pnl"),
    pl.col("slippage_cost").sum().alias("slippage_cost"),
    pl.col("fees").sum().alias("commission"),
    pl.col("pnl").sum().alias("net_realized_and_marked_pnl"),
)
assert np.isclose(
    cost_reconciliation["reference_price_pnl"].item()
    - cost_reconciliation["slippage_cost"].item()
    - cost_reconciliation["commission"].item(),
    cost_reconciliation["net_realized_and_marked_pnl"].item(),
    atol=1e-8,
)
assert np.isclose(
    cost_reconciliation["net_realized_and_marked_pnl"].item(),
    float(results_net["final_value"]) - INITIAL_CASH,
    atol=1e-8,
)
display(cost_reconciliation)

# %% [markdown]
# <a id="one-way-turnover-and-break-even-cost"></a>
#
# ### 单边换手与盈亏平衡成本
#
# 换手计算使用所有成交，包括样本期末尚未平仓头寸的入场成交。根据含滑点的成交价格与交易方向直接还原执行基准价。不使用该笔成交报价上下文中的 `reference_price`，因为它可能代表不同的价格口径。对于已观测到、保持固定的交易路径，盈亏平衡费率以单边执行基准价名义成交金额为分母：
#
# $$
# c_{\text{break-even}}
# = \frac{\text{reference-price gross P\&L}}{\text{total one-way reference notional}}.
# $$
#
# 这个比率对实际观测的交易数量是精确的，前提是其路径保持不变。它没有建模市场冲击，也不允许不同成本费率改变后续的目标交易量或信号。

# %%
fills_df = (
    results_net.to_fills_dataframe()
    .with_columns(
        execution_base_price=pl.when(pl.col("side") == "buy")
        .then(pl.col("price") - pl.col("slippage"))
        .otherwise(pl.col("price") + pl.col("slippage")),
    )
    .with_columns(
        reference_notional=pl.col("quantity").abs() * pl.col("execution_base_price"),
        slippage_cost=pl.col("quantity").abs() * pl.col("slippage").abs(),
    )
    .with_columns(fill_cost=pl.col("commission") + pl.col("slippage_cost"))
)

# %% [markdown]
# 先汇总各笔成交的名义金额与成本，再按实际经过的日历时间将交易活动年化。

# %%
total_reference_notional = float(fills_df["reference_notional"].sum())
total_fill_cost = float(fills_df["fill_cost"].sum())
average_equity = float(results_net.to_portfolio_state_dataframe()["equity"].mean())
annual_turnover = (total_reference_notional / average_equity) / elapsed_years
observed_cost_bps = total_fill_cost / total_reference_notional * 10_000
reference_price_pnl = float(cost_reconciliation["reference_price_pnl"].item())
assert np.isclose(
    total_fill_cost,
    cost_reconciliation["slippage_cost"].item() + cost_reconciliation["commission"].item(),
    atol=1e-8,
)

if total_reference_notional > 0 and reference_price_pnl > 0:
    breakeven_bps = reference_price_pnl / total_reference_notional * 10_000
    cost_margin_bps = breakeven_bps - observed_cost_bps
else:
    breakeven_bps = np.nan
    cost_margin_bps = np.nan

turnover_table = pl.DataFrame(
    {
        "metric": [
            "Elapsed years",
            "Annual one-way turnover",
            "Observed cost per one-way notional (bps)",
            "Fixed-path break-even cost per one-way notional (bps)",
            "Cost margin (bps)",
        ],
        "value": [
            elapsed_years,
            annual_turnover,
            observed_cost_bps,
            breakeven_bps,
            cost_margin_bps,
        ],
    }
).with_columns(pl.col("value").round(2))
display(turnover_table)

# %%
if np.isfinite(breakeven_bps):
    # 显示文字：单边名义成交金额实际支付的成本：`{observed_cost_bps:.1f}` 个基点
    print(f"Cost actually paid, per one-way notional:  {observed_cost_bps:.1f} bps")
    # 显示文字：这条路径恰好盈亏平衡的成本：`{breakeven_bps:.1f}` 个基点
    print(f"Cost at which this path breaks even:       {breakeven_bps:.1f} bps")
    # 显示文字：成本余量：`{cost_margin_bps:.1f}` 个基点
    print(f"Margin:                                    {cost_margin_bps:.1f} bps")
else:
    # 显示文字：盈亏平衡成本无定义：毛损益或名义成交金额不为正。
    print("Break-even cost is undefined: gross P&L or traded notional is not positive.")

# %% [markdown]
# **此次回测不存在成本余量。** 毛损益不为正，即便零成本也没有赚钱，因此不存在能让这条路径盈亏平衡的非负成本。表中两项数字均显示为 NaN。下文讲的是存在余量时它该如何解释，不是对此次回测数字的解读；在其他回测得到这个数字之前，先了解它的含义仍然有价值。
#
# 毛损益为正时，余量回答的是“执行还能再贵多少，这项策略才会停止赚钱”。实际交易前，值得用这个数字对照经纪商的真实收费表。
#
# 即便余量存在，它也以交易路径固定为假设。实际每笔交易付出更多成本时，策略会改变交易行为：有些入场机会的收益将不足以覆盖成本，持仓可能延长，成交序列也会偏离这次回测。因此余量是成本容忍度的上界，不能预测成本提高后的行为。它还不含市场冲击：这里每笔成交采用固定滑点率，滑点不随订单规模增长，第 18 章将替换这一假设。

# %% [markdown]
# <a id="7-four-views-of-the-same-return-series"></a>
#
# ## 7. 从四个角度查看同一条收益序列
#
# 下面从四个角度查看同一条净收益序列，每个角度都回答汇总表无法回答的问题。组合从前期高点跌下后，除了跌幅有多大，还要多久才恢复？风险调整收益在整个样本中都有体现，还是集中在某一段？哪些月份贡献了结果？对于大部分时间空仓的规则，日收益分布又是什么形状？

# %%
fig = plot_drawdown_underwater(analysis=analysis_net)
fig.data[0].line.color = COLORS["negative"]
fig.data[0].fillcolor = COLORS["negative"]
fig.data[0].opacity = 0.3
fig.data[1].marker.color = COLORS["negative"]
# 显示文字：日期
# 显示文字：回撤
fig.update_layout(
    title=(
        "Drawdown from the high-water mark"
        "<br><sup>Net peak-to-trough return; zero is the high-water mark</sup>"
    ),
    xaxis_title="Date",
    yaxis_title="Drawdown",
    height=360,
)
# 显示文字：填充图按日期展示组合相对历史高水位的回撤，零线位于顶部，亏损显示在下方。每个点表示当日组合价值相对截至当日（含当日）的最高组合价值的跌幅。策略空仓且没有资金承担风险时，回撤曲线保持水平。
show_plotly_with_alt(
    fig,
    (
        "Filled drawdown chart from the high-water mark, zero at the top and losses below, "
        "against date. Each point is the distance from the highest portfolio value reached up "
        "to that date, so the series is flat wherever the rule holds no position and nothing "
        "is at risk."
    ),
)

# %% [markdown]
# 库会在两条参考线上同时标出水平值与形容词。把这类定性判断印在坐标轴上，相当于在本笔记本尚未完成度量时就先给策略下结论，读者也难以质疑。因此下图保留数值水平，移除定性措辞。

# %%
rolling = analysis_net.compute_rolling_metrics(windows=[ROLLING_WINDOW_DAYS], metrics=["sharpe"])
fig = plot_rolling_sharpe(rolling_result=rolling)
fig.data[0].line.color = COLORS["blue"]
for shape in fig.layout.shapes:
    shape.line.color = COLORS["neutral"]
for annotation in fig.layout.annotations:
    annotation.font.color = COLORS["neutral"]
# 从标签读出参考数值，不按图形的位置推断：共有三条线、两处注释。
for annotation in fig.layout.annotations:
    level = re.search(r"\(([\d.]+)\)", annotation.text or "")
    if level:
        annotation.text = f"Sharpe {level.group(1)}"
# 显示文字：日期
# 显示文字：滚动夏普比率
fig.update_layout(
    title=(
        "Rolling Sharpe ratio over the sample"
        f"<br><sup>{ROLLING_WINDOW_DAYS}-day rolling Sharpe, annualized on a 365-day year</sup>"
    ),
    xaxis_title="Date",
    yaxis_title="Rolling Sharpe ratio",
    height=420,
)
_roll = [float(v) for v in fig.data[0].y if v is not None and np.isfinite(v)]
_roll_signs = [v > 0 for v in _roll if v != 0]
_crossings = sum(1 for a, b in itertools.pairwise(_roll_signs) if a != b)
# 显示文字：折线图按日期显示 `{ROLLING_WINDOW_DAYS}` 日滚动夏普比率，水平虚线标示库采用的两条常规参考水平。序列从样本经过一个完整窗口后开始，因为此时首次有足够的历史数据。每个点只使用截至当时的该窗口计算，因此能显示如果一位观察者当时用同样长度的窗口评估，会如何看待同一条规则。
show_plotly_with_alt(
    fig,
    (
        f"Line chart of the {ROLLING_WINDOW_DAYS}-day rolling Sharpe ratio against date, with "
        "dashed horizontal reference lines at the library's two conventional levels. The "
        "series starts one window into the sample, because that is the first date a full "
        "window exists. Each point is computed from that window alone, so the line says what "
        "the same rule would have looked like to someone measuring over a window ending "
        "there."
    ),
)

# %%
fig = plot_monthly_returns_heatmap(analysis_net)
fig.data[0].colorscale = ml4t_diverging()
# 显示文字：月份
# 显示文字：年份
fig.update_layout(
    title=(
        "Return by calendar month and year"
        "<br><sup>Net calendar-month return; annual column compounds monthly observations</sup>"
    ),
    xaxis_title="Month",
    yaxis_title="Year",
)
_month_columns = [i for i, label in enumerate(fig.data[0].x) if label != "Annual"]
_months = [
    float(row[i])
    for row in fig.data[0].z
    for i in _month_columns
    if row[i] is not None and np.isfinite(row[i])
]
_zero_months = sum(1 for v in _months if v == 0)
# 显示文字：热力图按日历年月显示净收益，每行代表一年，每列代表一月，右侧另设复利年度收益列。发散色阶以绿色表示正值、红色表示负值，每格均标出数值。年度列由该行各月的“一加月收益率”连乘再减一得到；这是与相邻月度格子不同的统计量，因此单独排列。
show_plotly_with_alt(
    fig,
    (
        "Heatmap of net return by calendar month and year, one row per year and one column "
        "per month, with a compounded annual column at the right, on a diverging scale where "
        "positive is green and negative red and each cell is labelled. The annual column "
        "compounds its row: one plus each monthly return multiplied together, minus one. That "
        "is a different quantity from the cells beside it, which is why it sits apart."
    ),
)

# %%
fig = go.Figure()
fig.add_trace(
    go.Histogram(
        x=daily_returns["net_return"].to_list(),
        nbinsx=60,
        name="Daily returns",
        marker_color=COLORS["blue"],
        opacity=0.85,
        hovertemplate="Return: %{x:.2%}<br>Count: %{y}<extra></extra>",
    )
)
fig.add_vline(x=0, line_color=COLORS["neutral"], line_width=1)
fig.add_vline(
    x=dist.var_95,
    line_color=COLORS["negative"],
    line_dash="dot",
    annotation_text=f"VaR 95%: {dist.var_95:.2%}",
    annotation_position="top left",
)
# 显示文字：每日收益率
# 显示文字：天数
fig.update_layout(
    title=(
        "Distribution of daily returns"
        "<br><sup>Net calendar-day returns; vertical line marks the empirical 95% VaR</sup>"
    ),
    xaxis_title="Daily return",
    yaxis_title="Number of days",
    xaxis_tickformat=".1%",
    bargap=0.04,
    height=420,
)
_daily = daily_returns["net_return"].to_list()
_flat_days = sum(1 for r in _daily if r == 0)
# 显示文字：直方图展示每日净收益。红色竖点线表示按经验分布计算的 95% 风险价值，细线标示零。由于许多交易日为空仓，零收益是一种独立的结果，并非仅仅幅度很小的收益；这些观测会集中在零处的柱中，而不会散落到相邻的分箱里。
show_plotly_with_alt(
    fig,
    (
        "Histogram of daily net returns with a dotted red vertical line at the empirical "
        "95 percent value at risk and a thin line at zero. The rule is out of the market on "
        "many sessions, so a zero return is a distinct outcome rather than a small one, and "
        "it collects in the bar at zero rather than spreading across neighbouring bins."
    ),
)

# %% [markdown]
# <a id="8-the-report-itself"></a>
#
# ## 8. 最终报告
#
# 精简的报告应分别呈现组合路径、与基准的关系、策略实施及交易行为。具体数值从刚计算得到的结果对象中汇集，不手工复制到 Markdown。

# %%
report = {
    "Annual return (gross)": f"{metrics_gross.annual_return:.2%}",
    "Annual return (net)": f"{metrics_net.annual_return:.2%}",
    "Annual volatility (net)": f"{metrics_net.annual_volatility:.2%}",
    "Sharpe ratio (net)": f"{metrics_net.sharpe_ratio:.2f}",
    "Sortino ratio (net)": f"{metrics_net.sortino_ratio:.2f}",
    "Maximum drawdown": f"{metrics_net.max_drawdown:.2%}",
    "Maximum drawdown duration": f"{dd_result.max_duration_days} days",
    "Beta vs buy-and-hold": f"{metrics_net.beta:.2f}",
    "Closed round trips": str(analyzer.num_trades),
    "Open trades at sample end": str(len(open_trades)),
    "Win rate": f"{analyzer.win_rate:.1%}",
    "Annual one-way turnover": f"{annual_turnover:.1%}",
    "Mean gross exposure": f"{exposure_df['gross_exposure_pct'].mean():.1%}",
    "Observed one-way cost": f"{observed_cost_bps:.1f} bps",
}
report_df = pl.DataFrame({"metric": list(report), "value": list(report.values())})
display(report_df)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **基准必须面对相同的约束，包括那些容易忽略的约束。** 策略在预热期内无法交易。如果买入持有基准却能交易，比较体现的就会是预热期的影响，难以分离交易规则的作用。在有明显趋势的样本中，这种差异可能比报告想展示的大部分效应都更大。
# 2. **先按日期连接，再比较。** 相对基准的统计方法假定输入的两个收益数组已经对齐。应先按日期一对一连接两条收益序列，用断言检验结果，再传入数组。这样算出的阿尔法与贝塔才符合各自定义。
# 3. **权益路径与完整的往返交易回答不同的问题。** 样本期末仍有未平仓头寸，其资金仍在承担风险，权益曲线必须将其计入；胜率却必须排除它，因为交易还未了结。如果两种统计口径共用同一个交易池，未实现的亏损可能悄悄从报告中消失。
# 4. **每项成本只计一次，并验证这一点。** 成交价格已经包含滑点，再将记录的滑点计入按成交价计算的损益，就会重复计算。这里先还原按参考价计算的损益，扣除一次佣金与滑点，再用断言验证所得结果等于账户价值的变化。真正完成核对的是这个断言。
# 5. **决定是否交易时，盈亏平衡费率比夏普比率更便于直接使用。** 它把整次回测换算成一个可以与实际经纪商收费表对比的数字。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 只有一项资产、一条规则、一个样本，且未设留出期。所有数字仅描述计算它们的这段时间，无法估计规则下一阶段的表现。
# - 入场及退出阈值采用 RSI 的常见默认设置，没有在本数据上调选。这样避免了样本内挑选偏差，但也不能证明这些阈值是理想选择。
# - 每笔成交的滑点率固定，不随订单规模增加，也不取决于当时的市场成交量，因此会低估大账户的实际成本。
# - 盈亏平衡成本余量假定观测到的交易路径固定。更高成本会改变实际发生的交易，因此余量只能限定可承受成本，无法预测交易行为。
#
# **下一步：** `10_regime_backtest_analysis` 将同一份报告按市场状态拆分，考察哪些结果在各状态中仍然成立。第 16.5 节讨论指标解读与实务中采用的门槛。
