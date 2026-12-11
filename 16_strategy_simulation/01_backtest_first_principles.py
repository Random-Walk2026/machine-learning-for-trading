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
# <a id="backtesting-first-principles-from-returns-to-portfolio-simulation"></a>
#
# # 回测的基本原理：从收益率到投资组合模拟
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
# 用 Polars 和 NumPy 从基本原理出发，构建一个可审计的投资组合模拟器。在后续笔记本介绍回测框架之前，本实现先明确规定信号生成时间、下一交易日开盘成交方式、交易成本、现金约束和基准组合的再平衡方式。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 将一个期间的组合收益率写成各项资产收益率的加权和，所用权重在期初就已可以交易实现。
# - 每月根据十只交易所交易基金各自过去的价格进行排名，确保任何一天的排名只使用截至当天已公布的价格。
# - 按下一交易日的开盘价模拟由此产生的交易，对每一美元成交额按比例收费，并确保现金余额不为负。
# - 用同一模拟器运行固定配比的 60/40 股债组合，使两个组合可以在完全相同的交易日期、价格和费用条件下比较。
# - 按回测前写下的标准，逐项判断回测结果是否达标。
#
# <a id="book-reference"></a>
#
# ## 对应章节
# 第 16 章第 16.2 节（回测协议的制定）和第 16.4 节（非机器学习基线）。
#
# <a id="prerequisites"></a>
#
# ## 预备知识
#
# - 了解第 6 章关于策略条款表的约定。
# - 熟悉收益率、波动率、夏普比率和回撤的计算。
#
# 这里报告了样本中每个日期的结果，因此没有一项属于留出集估计：从未用这条规则此前未见过的数据评价过它。这次练习的可信度来自另一项约束：配置在运行之前就已固定，之后也不会为了改善回测结果而调整。

# %% [markdown]
# <a id="1-setup-and-protocol"></a>
#
# ## 1. 配置与回测协议
#
# 组合配置取决于两项信息，均在每月最后一个交易日收盘时读取。第一项是各只基金自身的历史价格。第二项是美国国债 10Y-2Y 利差，即十年期美国国债收益率减去两年期美国国债收益率。利差较大意味着长期借款成本高于短期，这是收益率曲线的常见形态，这里将其视为*风险偏好状态*。利差等于或低于阈值时则属于*避险状态*，其中也包括短期利率高于长期利率的曲线倒挂情形。
#
# 订单在下一交易日开盘时成交。相隔一个交易时段使回测符合实际：如果一段收益在信号出现前就已开始产生，策略就不可能赚到这段完整的收益。动量组合和基准组合都在相同的日期再平衡。

# %%
# 中文说明
# 回测基本原理：用当时可得的信息生成信号，并在下一交易日开盘时成交。
"""Backtesting first principles with point-in-time signals and next-open execution."""

import hashlib

import numpy as np
import plotly.graph_objects as go
import polars as pl
from ml4t.diagnostic.evaluation import PortfolioAnalysis
from ml4t.diagnostic.metrics import sharpe_ratio, sortino_ratio
from plotly.subplots import make_subplots

from data import load_etfs, load_macro
from utils import ML4T_DATA_PATH
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
START_DATE = "2010-01-01"
END_DATE = "2024-01-01"
LOOKBACK_PERIOD = 126
TOP_N = 3
REGIME_THRESHOLD = 0.005
INITIAL_CASH = 100_000.0
FEES = 0.0005

# %%
ETF_UNIVERSE = {
    "SPY": "US Large Cap Equity",
    "QQQ": "US Tech Equity",
    "IWM": "US Small Cap Equity",
    "EFA": "Developed International Equity",
    "EEM": "Emerging Markets Equity",
    "AGG": "US Aggregate Bonds",
    "TLT": "US Long Treasury",
    "GLD": "Gold",
    "VNQ": "US Real Estate",
    "DBC": "Commodities",
}
ETF_SYMBOLS = list(ETF_UNIVERSE)
DEFENSIVE_MIX = {"AGG": 0.60, "TLT": 0.40}
BENCHMARK_MIX = {"SPY": 0.60, "AGG": 0.40}

# %% [markdown]
# <a id="what-each-setting-decides"></a>
#
# ### 各项设置决定什么
#
# **回看窗口。** 每只基金的得分等于根据过去一个窗口内的每日收盘价计算的区间收益率，除以同一窗口内的年化波动率。窗口要足够长，才能从噪声中辨别趋势，也要足够短，才能让得分反映当前而非去年的情况。通常的折中是取约半年的交易日。
#
# **持仓广度。** 在风险偏好月份，组合等权持有得分最高的几只基金。持有的基金越多，排名所含信息对组合的影响就越弱；持有的基金越少，结果就越容易取决于单只基金。十只中选三只，既能让持仓足够集中以体现排名，又有另外两个头寸分散单只基金暴跌的风险。
#
# **市场状态阈值。** 阈值设在略高于零的位置，而非恰好设为零，这样，利差已收窄至接近零的平坦曲线也会被判为避险状态。历史上，收益率曲线倒挂前往往先走平。如果等到利差真正变号才行动，组合在曲线走平期间就会一直持有股票。
#
# **费用。** 买入或卖出的每一美元都按比例收费。设定的费率近似于佣金加上流动性良好的美国上市 ETF 买卖价差的一半。
#
# **防御组合与基准组合的配置。** 避险月份持有综合债券基金和长期美国国债基金。基准采用标准的 60/40 股债组合，并在相同日期再平衡，使比较能够单独衡量基金选择规则的效果。

# %%
# 显示文字：信号
print("Signal")
# 显示文字：回看窗口：过去 `{LOOKBACK_PERIOD}` 个交易日的收盘价
print(f"  Lookback window: {LOOKBACK_PERIOD} sessions of daily closes")
# 显示文字：风险偏好月份的持仓：等权持有 `{TOP_N}` 只基金，共 `{len(ETF_SYMBOLS)}` 只可选
print(f"  Held in a risk-on month: {TOP_N} of {len(ETF_SYMBOLS)} funds, equally weighted")
print("Regime")
# 显示文字：10Y-2Y 利差超过此阈值时为风险偏好状态：`{REGIME_THRESHOLD:.2%}`
print(f"  Risk-on while the 10Y-2Y spread exceeds: {REGIME_THRESHOLD:.2%}")
defensive = ", ".join(f"{w:.0%} {s}" for s, w in DEFENSIVE_MIX.items())
benchmark = ", ".join(f"{w:.0%} {s}" for s, w in BENCHMARK_MIX.items())
# 显示文字：避险配置：`{defensive}`
print(f"  Risk-off allocation: {defensive}")
print("Trading")
# 显示文字：再平衡：每月最后一个交易日确定目标，下一交易日开盘时成交
print("  Rebalance: last session of each month, filled at the next session's open")
# 显示文字：每美元成交额的费率：`{FEES * 10000:.0f}` 个基点
print(f"  Fee per dollar traded: {FEES * 10_000:.0f} basis points")
# 显示文字：初始资金：$`{INITIAL_CASH:,.0f}`
print(f"  Starting capital: ${INITIAL_CASH:,.0f}")
print("Comparison")
# 显示文字：基准：`{benchmark}`，在相同日期再平衡
print(f"  Benchmark: {benchmark}, rebalanced on the same dates")
# 显示文字：样本期间：`{START_DATE}` 至 `{END_DATE}`
print(f"  Sample: {START_DATE} through {END_DATE}")

# %% [markdown]
# **投资范围的局限。** 这个固定的基金池是如今为教学而人工挑选的，并非历史成分名单。十只 ETF 在 2010 年样本开始时都有有效观测值，但从今天仍有数据的熟悉基金中挑选，会引入选择偏差和幸存者偏差。因此，结果描述的是这十只存续至今的基金，不能视为对无幸存者偏差基金池的估计。

# %% [markdown]
# <a id="2-load-and-validate-the-market-panel"></a>
#
# ## 2. 加载并验证市场面板数据
#
# 标准加载器返回 Polars 长表数据，以 `symbol` 和 `timestamp` 为键。开盘价决定成交价格，收盘价决定组合的日终价值。向前填充只会沿用最近一次观察到的报价，随后仅保留数据完整的行，从而剔除基金成立前的记录。

# %%
etf_long = load_etfs(
    symbols=ETF_SYMBOLS,
    start_date=START_DATE,
    end_date=END_DATE,
)

duplicate_keys = etf_long.group_by(["symbol", "timestamp"]).len().filter(pl.col("len") > 1).height
assert duplicate_keys == 0, f"Found {duplicate_keys} duplicate ETF keys"

# %%
open_wide = etf_long.pivot(on="symbol", index="timestamp", values="open").sort("timestamp")
close_wide = etf_long.pivot(on="symbol", index="timestamp", values="close").sort("timestamp")
available_symbols = [
    symbol for symbol in ETF_SYMBOLS if symbol in open_wide.columns and symbol in close_wide.columns
]
assert available_symbols == ETF_SYMBOLS, "The configured ETF universe is incomplete"

# %%
price_panel = (
    open_wide.select(
        "timestamp",
        *(pl.col(symbol).alias(f"{symbol}_open") for symbol in ETF_SYMBOLS),
    )
    .join(
        close_wide.select(
            "timestamp",
            *(pl.col(symbol).alias(f"{symbol}_close") for symbol in ETF_SYMBOLS),
        ),
        on="timestamp",
        how="inner",
    )
    .with_columns(pl.exclude("timestamp").forward_fill())
    .drop_nulls()
    .sort("timestamp")
)

dates = price_panel["timestamp"].to_list()
open_prices = price_panel.select(f"{symbol}_open" for symbol in ETF_SYMBOLS).to_numpy()
close_prices = price_panel.select(f"{symbol}_close" for symbol in ETF_SYMBOLS).to_numpy()

assert np.isfinite(open_prices).all() and np.isfinite(close_prices).all()
assert (open_prices > 0).all() and (close_prices > 0).all()

# 显示文字：已加载 `{len(dates):,}` 根完整日线，涵盖 `{len(ETF_SYMBOLS)}` 个交易代码
print(f"Loaded {len(dates):,} complete daily bars for {len(ETF_SYMBOLS)} symbols")
# 显示文字：日期范围：`{dates[0]}` 至 `{dates[-1]}`
print(f"Date range: {dates[0]} to {dates[-1]}")

# %% [markdown]
# 计算得分前，先看这十只基金分别是什么，以及加载器为每只基金返回了多长的历史记录。只有所有候选基金在排名当天都有报价，横截面排名才有意义。因此，要检查各基金的首根日线是否对应同一天、日线总数是否相同。如果某只基金的记录开始较晚，它的评分窗口就会比其他基金短，也可能完全无法参加早期排名。

# %%
exposures = pl.DataFrame(
    {"symbol": ETF_SYMBOLS, "exposure": [ETF_UNIVERSE[symbol] for symbol in ETF_SYMBOLS]}
)
universe_table = (
    etf_long.group_by("symbol")
    .agg(
        pl.col("timestamp").min().alias("first_bar"),
        pl.col("timestamp").max().alias("last_bar"),
        pl.len().alias("bars"),
    )
    .join(exposures, on="symbol")
    .select("symbol", "exposure", "first_bar", "last_bar", "bars")
    .sort("symbol")
)
universe_table

# %% [markdown]
# <a id="3-align-the-yield-curve-regime-point-in-time"></a>
#
# ## 3. 按当时可得的信息对齐收益率曲线状态
#
# 两组序列遵循不同的日历：ETF 在交易所开市日交易，美联储则按自己的日程公布国债收益率。*向后时点连接*为每个 ETF 交易日匹配截至当天最近的一条收益率观测值，绝不会匹配到之后的观测值。由于订单在下一交易日开盘时成交，成交时月末收益率已经公布。
#
# 这种连接无法解决数据文件的版本问题。本地提取的 FRED 数据只是一份当前快照：每条序列中各日期的数值，都是 FRED *今天*公布的该日期数值。国债收益率很少修订，修订幅度也很小，因此对这条规则影响不大，但这份文件反映的仍是今天所见的历史。下面输出两项信息，用来将后续运行与本次运行进行比较：快照覆盖到哪一天，以及本次读取文件的哈希值。

# %%
macro_df = load_macro(start_date=START_DATE, end_date=END_DATE)
fred_snapshot_path = ML4T_DATA_PATH / "macro" / "fred_macro.parquet"
fred_snapshot_end = pl.read_parquet(fred_snapshot_path, columns=["date"])["date"].max()
fred_snapshot_hash = hashlib.sha256(fred_snapshot_path.read_bytes()).hexdigest()[:12]

# 显示文字：FRED 快照中的观测数据截至 `{fred_snapshot_end}`
print(f"FRED snapshot covers observations through {fred_snapshot_end}")
# 显示文字：FRED 快照内容哈希值：sha256:`{fred_snapshot_hash}`
print(f"FRED snapshot content hash: sha256:{fred_snapshot_hash}")

yield_curve = macro_df.select(
    "timestamp",
    (pl.col("YIELD_CURVE_SLOPE") / 100).alias("slope"),
).drop_nulls()

# %% [markdown]
# 向后时点连接只有一种情况会匹配失败：在 ETF 交易日当天及之前都没有收益率观测值。这只会发生在国债收益率序列开始之前。一旦序列开始，连接便总能找到匹配项，因此行数只能回答*序列是否开始得足够早*，无法说明此后是否持续更新。即使美联储整月没有发布数据，连接也会沿用最后一次观测到的斜率，照样填满每一行。
#
# 要区分这两种情况，需要查看每个交易日距离所匹配的观测日期有多久。该序列在每个工作日发布，因此匹配到一天前的数据很正常；数据源若正常更新，滞后时间最多也就相当于一个假期长周末。这里预先设定容许的滞后时间，不根据结果倒推，因此下面的输出能用于检验，而不只是给出一个数字。

# %%
MAX_SLOPE_AGE_DAYS = 4

regime_panel = (
    price_panel.select("timestamp")
    .join_asof(
        yield_curve.sort("timestamp").with_columns(pl.col("timestamp").alias("slope_asof")),
        on="timestamp",
        strategy="backward",
    )
    .drop_nulls()
)
assert regime_panel.height == price_panel.height, (
    "Yield-curve history begins after the ETF panel does"
)

slope_age_days = regime_panel.select(
    (pl.col("timestamp") - pl.col("slope_asof")).dt.total_days()
).to_series()
# 显示文字：读取时距收益率曲线观测日的天数：中位数 `{slope_age_days.median():.0f}` 天，最大值 `{slope_age_days.max()}` 天（容许上限 `{MAX_SLOPE_AGE_DAYS}` 天）
print(
    f"Yield-curve observation age when read: median {slope_age_days.median():.0f}d, "
    f"max {slope_age_days.max()}d (tolerance {MAX_SLOPE_AGE_DAYS}d)"
)
assert slope_age_days.max() <= MAX_SLOPE_AGE_DAYS, (
    f"Yield curve went {slope_age_days.max()} days without a publication"
)

yield_curve_slope = regime_panel["slope"].to_numpy()
regime = yield_curve_slope > REGIME_THRESHOLD
risk_on_share = float(regime.mean())

# 显示文字：风险偏好天数：`{regime.sum():,}`（`{risk_on_share:.1%}`）
print(f"Risk-on days: {regime.sum():,} ({risk_on_share:.1%})")
# 显示文字：避险天数：`{(~regime).sum():,}`（`{1 - risk_on_share:.1%}`）
print(f"Risk-off days: {(~regime).sum():,} ({1 - risk_on_share:.1%})")

# %% [markdown]
# <a id="4-compute-trailing-risk-adjusted-momentum"></a>
#
# ## 4. 计算回看窗口内的风险调整动量
#
# 对于 ETF $i$，月末得分只使用截至 $t$ 的收盘价：
#
# $$
# m_{i,t} = \frac{P_{i,t}/P_{i,t-L}-1}{\operatorname{sd}(r_{i,t-L+1:t})\sqrt{252}},
# \qquad L=126.
# $$
#
# 每个日期都独立进行横截面排名。得分计算不使用任何全样本统计量。

# %%
close_frame = price_panel.select(
    "timestamp",
    *(pl.col(f"{symbol}_close").alias(symbol) for symbol in ETF_SYMBOLS),
)

daily_returns_frame = close_frame.select(
    "timestamp",
    *((pl.col(symbol) / pl.col(symbol).shift(1) - 1).alias(symbol) for symbol in ETF_SYMBOLS),
)

# %%
momentum_frame = close_frame.select(
    "timestamp",
    *(
        (
            (pl.col(symbol) / pl.col(symbol).shift(LOOKBACK_PERIOD) - 1)
            / (
                (pl.col(symbol) / pl.col(symbol).shift(1) - 1).rolling_std(LOOKBACK_PERIOD)
                * np.sqrt(252)
            )
        ).alias(symbol)
        for symbol in ETF_SYMBOLS
    ),
)
momentum_scores = momentum_frame.select(ETF_SYMBOLS).to_numpy()

first_valid_idx = int(np.flatnonzero(np.isfinite(momentum_scores).sum(axis=1) >= TOP_N)[0])
# 显示文字：首次获得有效动量得分的日期：`{dates[first_valid_idx]}`
print(f"First valid momentum date: {dates[first_valid_idx]}")

# %% [markdown]
# 下图展示样本最后一个交易日的得分，最高分排在顶部。蓝色条形代表风险偏好月份会买入的基金。读图时，分差比名次更重要：如果领先基金的得分挨得很近，谁排在前面就近乎偶然，稍微调整回看窗口就会改变入选的三只基金。

# %%
latest_scores = pl.DataFrame({"symbol": ETF_SYMBOLS, "momentum_score": momentum_scores[-1]}).sort(
    "momentum_score", descending=True
)
latest_top = latest_scores.head(TOP_N)["symbol"].to_list()

fig = go.Figure(
    go.Bar(
        x=latest_scores["momentum_score"],
        y=latest_scores["symbol"],
        orientation="h",
        marker_color=[
            COLORS["blue"] if symbol in latest_top else COLORS["neutral"]
            for symbol in latest_scores["symbol"]
        ],
    )
)
# 显示文字：样本最后一个交易日各基金在回看窗口内的风险调整动量
# 显示文字：每单位年化波动率对应的 `{LOOKBACK_PERIOD}` 个交易日收益率
# 显示文字：ETF 代码
fig.update_layout(
    title="Trailing risk-adjusted momentum by fund, last session of the sample",
    xaxis_title=f"{LOOKBACK_PERIOD}-session return per unit of annualized volatility",
    yaxis_title="ETF symbol",
    height=430,
    yaxis=dict(autorange="reversed"),
    showlegend=False,
)
fig.add_vline(x=0, line_dash="dash", line_color=COLORS["neutral"])
# 显示文字：水平条形图展示样本最后一个交易日各只基金的历史动量得分，可以直接看出月度规则据以配置的排名。得分等于基金过去 `{LOOKBACK_PERIOD}` 个交易日的收益率除以同期年化波动率，因此横轴表示单位风险对应的收益率，而非收益率本身。基金按得分从高到低自上而下排列，规则会持有的基金用藏蓝色表示，其余为灰色，竖直虚线标出零点。
show_plotly_with_alt(
    fig,
    (
        "Horizontal bar chart of one trailing momentum score per fund, drawn for the last "
        "session of the sample so the ranking the monthly rule acts on is visible directly. "
        f"The score is a fund's return over the trailing {LOOKBACK_PERIOD}-session window "
        "divided by its annualized volatility over that same window, so the axis is return "
        "per unit of risk rather than return. Funds are sorted with the highest score at the "
        "top, the ones the rule would hold are drawn in navy and the rest in grey, and a "
        "dashed vertical line marks zero."
    ),
)

# %% [markdown]
# <a id="5-generate-target-weights-that-were-tradable-when-the-period-began"></a>
#
# ## 5. 生成期初即可交易实现的目标权重
#
# 信号由每月最后一个交易日的收盘价生成，因此最早只能在下一交易日开盘时据此交易。将整个权重矩阵下移一行即可体现这段时差：执行权重矩阵的第 $k$ 行保存的是前一交易日收盘时生成的目标权重。第一行采用防御组合的权重，因为首日还没有足够的历史数据来计算动量得分。
#
# 下面用日历核对成交次数，而不是用构造权重的逻辑自证。在这段样本上运行月度规则，除了首日建仓成交一次外，此后覆盖的每个月都必须成交一次。若次数不符，就说明识别月份边界时出了错。

# %%
month_end_signal = np.zeros(len(dates), dtype=bool)
for idx in range(len(dates) - 1):
    month_end_signal[idx] = (dates[idx].year, dates[idx].month) != (
        dates[idx + 1].year,
        dates[idx + 1].month,
    )
month_end_signal[-1] = True

defensive_weights = np.zeros(len(ETF_SYMBOLS))
for symbol, weight in DEFENSIVE_MIX.items():
    defensive_weights[ETF_SYMBOLS.index(symbol)] = weight

# %%
signal_weights = np.zeros_like(close_prices)
current_target = defensive_weights.copy()

for idx in range(len(dates)):
    if month_end_signal[idx]:
        current_target = defensive_weights.copy()
        valid = np.flatnonzero(np.isfinite(momentum_scores[idx]))
        if idx >= first_valid_idx and regime[idx] and len(valid) >= TOP_N:
            ordered = valid[np.argsort(momentum_scores[idx, valid])]
            selected = ordered[-TOP_N:]
            current_target = np.zeros(len(ETF_SYMBOLS))
            current_target[selected] = 1 / TOP_N
    signal_weights[idx] = current_target

# %%
execution_weights = np.vstack([defensive_weights, signal_weights[:-1]])
rebalance_at_open = np.r_[True, month_end_signal[:-1]]

calendar_months = {(day.year, day.month) for day in dates}
assert np.allclose(execution_weights.sum(axis=1), 1.0)
assert rebalance_at_open.sum() == len(calendar_months), "one fill per month, plus the first buy"
# 显示文字：样本中的日历月数：`{len(calendar_months)}`
print(f"Calendar months in the sample: {len(calendar_months)}")
# 显示文字：下一交易日开盘再平衡次数（含首次建仓）：`{rebalance_at_open.sum()}`
print(f"Next-open rebalances, including the opening purchase: {rebalance_at_open.sum()}")

# %% [markdown]
# <a id="6-read-the-regime-and-the-allocation-it-produced"></a>
#
# ## 6. 对照市场状态解读相应的资产配置
#
# 上下两幅图共用时间轴，可以对照阅读：上图显示利差，下图显示由此得到的权重。权重用热力图展示，是因为折线图需要用十种颜色区分十只基金，也因为这里要辨认的是哪些基金何时持有、何时空仓，而非权重水平本身。AGG 和 TLT 两行的深色条带代表采取防御配置的月份；三只股票基金所在行同时出现深色条带，则代表一次动量轮动。上图中的虚线标出阈值，利差低于阈值一段时间后，应当能看到组合转向债券持仓。债券配置会滞后出现，不会与利差变化同步，因为市场状态在月末读取，相应的目标权重要到下一交易日才会成交。

# %%
fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.08,
    row_heights=[0.35, 0.65],
    subplot_titles=["10Y-2Y Treasury spread", "Target weights, dated to the session they fill on"],
)
fig.add_trace(
    go.Scatter(x=dates, y=yield_curve_slope * 100, line=dict(color=COLORS["blue"])), row=1, col=1
)
fig.add_hline(
    y=REGIME_THRESHOLD * 100, line_dash="dash", line_color=COLORS["neutral"], row=1, col=1
)
fig.add_trace(
    go.Heatmap(
        x=dates,
        y=ETF_SYMBOLS,
        z=execution_weights.T,
        zmin=0,
        zmax=float(execution_weights.max()),
        colorscale=[[0, COLORS["silver"]], [1, COLORS["blue"]]],
        colorbar=dict(title="Weight", tickformat=".0%"),
    ),
    row=2,
    col=1,
)
# 显示文字：10Y-2Y 利差及其对应的目标权重
fig.update_layout(
    title="The 10Y-2Y spread and the target weights it produced",
    height=700,
    showlegend=False,
)
# 显示文字：利差（百分点）
fig.update_yaxes(title_text="Spread (percentage points)", row=1, col=1)
# 显示文字：ETF 代码
fig.update_yaxes(title_text="ETF symbol", row=2, col=1)
# 显示文字：日期
fig.update_xaxes(title_text="Date", row=2, col=1)
# 显示文字：上下两幅图共用日期轴。上图显示以百分点计的美国国债 10Y-2Y 利差，水平虚线标出避险阈值。下图用热力图展示各基金在各日期的目标权重，每只基金占一行，日期取按该权重成交的交易日，而非生成权重的交易日。这样绘制后，对照两图时就已计入这段时差：月末读取市场状态，下一交易日开盘时按相应的权重成交。
show_plotly_with_alt(
    fig,
    (
        "Two stacked panels sharing a date axis. The upper panel is the 10Y-2Y Treasury "
        "spread in percentage points, with a dashed horizontal line at the risk-off "
        "threshold. The lower panel is a heatmap of target weight by fund and date, one row "
        "per fund, dated to the session each weight fills on rather than the session that "
        "produced it. Drawn so the two panels can be read against each other with that shift "
        "already applied: the regime is read at a month end and the weights it produces are "
        "executed at the next open."
    ),
)

# %% [markdown]
# <a id="7-the-fundamental-return-equation"></a>
#
# ## 7. 收益率的基本公式
#
# 如果能在第 $t$ 期开始前按给定权重完成交易，组合收益率就等于权重向量与资产收益率向量的内积：
#
# $$
# R_{p,t} = \sum_{i=1}^{N} w_{i,t}r_{i,t} = \mathbf{w}_t^\top\mathbf{r}_t.
# $$
#
# 由收盘价生成的信号，不能代入这个公式来计算截至同一次收盘的收盘到收盘收益率。因此，下面的模拟器等到下一交易日开盘才成交，之后在每次收盘时对持仓估值。明确这一事件顺序，就能避免在同一根 K 线内引入前视偏差。

# %%
toy_weights = np.array([0.60, 0.40])
toy_asset_returns = np.array([0.01, -0.0025])
toy_portfolio_return = float(toy_weights @ toy_asset_returns)
# 显示文字：示例组合收益率：`{toy_portfolio_return:.3%}`
print(f"Toy portfolio return: {toy_portfolio_return:.3%}")

# %% [markdown]
# <a id="8-simulate-next-open-fills-with-a-cash-constraint"></a>
#
# ## 8. 在现金约束下模拟下一交易日开盘成交
#
# 每次按计划再平衡时，模拟器先卖出，扣除费用，再按剩余现金调整买入规模。日终按收盘价计算组合净值。这一顺序可以避免同时按全部目标金额调仓时可能出现的问题：透支现金支付费用，导致现金余额为负。


# %%
def simulate_portfolio(
    opens: np.ndarray,
    closes: np.ndarray,
    target_weights: np.ndarray,
    rebalance_mask: np.ndarray,
    initial_cash: float,
    fee_rate: float,
) -> dict[str, np.ndarray]:
    # 中文说明
    # 模拟只做多的组合在下一交易日开盘时再平衡，并按成交额比例收费。
    """Simulate long-only next-open rebalancing with proportional fees."""
    n_bars, n_assets = closes.shape
    holdings = np.zeros(n_assets)
    cash = initial_cash
    equity = np.zeros(n_bars)
    cash_path = np.zeros(n_bars)
    for idx in range(n_bars):
        if rebalance_mask[idx]:
            open_values = holdings * opens[idx]
            open_equity = cash + open_values.sum()
            target_values = target_weights[idx] * open_equity
            sells = np.maximum(open_values - target_values, 0.0)
            holdings -= sells / opens[idx]
            cash += sells.sum() * (1 - fee_rate)
            remaining_values = holdings * opens[idx]
            requested_buys = np.maximum(target_values - remaining_values, 0.0)
            required_cash = requested_buys.sum() * (1 + fee_rate)
            buy_scale = min(1.0, cash / required_cash) if required_cash > 0 else 0.0
            executed_buys = requested_buys * buy_scale
            holdings += executed_buys / opens[idx]
            cash -= executed_buys.sum() * (1 + fee_rate)
        if cash < -1e-8:
            raise RuntimeError(f"Cash constraint violated at bar {idx}: {cash}")
        cash = max(cash, 0.0)
        cash_path[idx] = cash
        equity[idx] = cash + float(holdings @ closes[idx])

    return {"equity": equity, "cash": cash_path}


# %% [markdown]
# 动量策略和基准采用相同的初始资金、费率、数据窗口，以及标记每月何时在下一交易日开盘再平衡的掩码。两者只有目标权重的确定规则不同。

# %%
strategy_result = simulate_portfolio(
    open_prices,
    close_prices,
    execution_weights,
    rebalance_at_open,
    INITIAL_CASH,
    FEES,
)

benchmark_weights = np.zeros_like(close_prices)
for symbol, weight in BENCHMARK_MIX.items():
    benchmark_weights[:, ETF_SYMBOLS.index(symbol)] = weight
benchmark_result = simulate_portfolio(
    open_prices,
    close_prices,
    benchmark_weights,
    rebalance_at_open,
    INITIAL_CASH,
    FEES,
)

# %%
portfolio_value = strategy_result["equity"]
benchmark_value = benchmark_result["equity"]
portfolio_returns = (
    np.diff(np.r_[INITIAL_CASH, portfolio_value]) / np.r_[INITIAL_CASH, portfolio_value][:-1]
)
benchmark_returns = (
    np.diff(np.r_[INITIAL_CASH, benchmark_value]) / np.r_[INITIAL_CASH, benchmark_value][:-1]
)

assert strategy_result["cash"].min() >= 0
assert benchmark_result["cash"].min() >= 0
# 显示文字：动量组合期末价值：$`{portfolio_value[-1]:,.2f}`
print(f"Final momentum value: ${portfolio_value[-1]:,.2f}")
# 显示文字：60/40 组合期末价值：$`{benchmark_value[-1]:,.2f}`
print(f"Final 60/40 value: ${benchmark_value[-1]:,.2f}")
# 显示文字：最低现金余额：$`{strategy_result['cash'].min():,.2f}`
print(f"Minimum cash balance: ${strategy_result['cash'].min():,.2f}")

# %% [markdown]
# <a id="9-compute-one-internally-consistent-metric-set"></a>
#
# ## 9. 计算一组口径一致的指标
#
# 夏普比率和索提诺比率均采用平均每期超额收益率，年化无风险利率取零，与 `PortfolioAnalysis` 的口径一致。复合年增长率（CAGR）单独衡量增长，不代入夏普比率的分子。


# %%
def calculate_metrics(returns: np.ndarray, periods_per_year: int = 252) -> dict[str, float]:
    # 中文说明
    # 计算增长、风险和风险调整后绩效指标。
    """Calculate growth, risk, and risk-adjusted performance metrics."""
    total_return = float(np.prod(1 + returns) - 1)
    annual_return = float((1 + total_return) ** (periods_per_year / len(returns)) - 1)
    annual_vol = float(np.std(returns, ddof=1) * np.sqrt(periods_per_year))
    cumulative = np.cumprod(1 + returns)
    running_max = np.maximum.accumulate(np.r_[1.0, cumulative])[1:]
    max_dd = float(np.min(cumulative / running_max - 1))

    return {
        "Total Return (%)": total_return * 100,
        "CAGR (%)": annual_return * 100,
        "Annual Volatility (%)": annual_vol * 100,
        "Sharpe Ratio": float(sharpe_ratio(returns, periods_per_year=periods_per_year)),
        "Sortino Ratio": float(sortino_ratio(returns, periods_per_year=periods_per_year)),
        "Max Drawdown (%)": max_dd * 100,
        "Calmar Ratio": annual_return / abs(max_dd) if max_dd else np.nan,
    }


# %%
strategy_metrics = calculate_metrics(portfolio_returns)
benchmark_metrics = calculate_metrics(benchmark_returns)
comparison = pl.DataFrame(
    [
        {"portfolio": "ETF Momentum", **strategy_metrics},
        {"portfolio": "60/40 Benchmark", **benchmark_metrics},
    ]
)
comparison

# %% [markdown]
# <a id="10-score-the-run-against-criteria-fixed-before-it"></a>
#
# ## 10. 按事先确定的标准评价回测结果
#
# 策略条款表用简短的书面说明列出策略必须达到哪些要求才值得运行。用它评价任何回测之前，就应先商定这些要求。先写下标准，才能避免事后迎合回测结果调整标准。这里三条就够了：风险调整后收益必须超过下限，组合相对自身峰值的跌幅必须低于上限，样本期内的收益必须超过 60/40 组合的同期收益。

# %%
criteria = pl.DataFrame(
    {
        "criterion": ["Sharpe ratio", "Absolute max drawdown", "Total return vs 60/40"],
        "observed": [
            strategy_metrics["Sharpe Ratio"],
            abs(strategy_metrics["Max Drawdown (%)"]) / 100,
            strategy_metrics["Total Return (%)"] / 100,
        ],
        "required": [0.5, 0.25, benchmark_metrics["Total Return (%)"] / 100],
        "passed": [
            strategy_metrics["Sharpe Ratio"] > 0.5,
            abs(strategy_metrics["Max Drawdown (%)"]) < 25,
            strategy_metrics["Total Return (%)"] > benchmark_metrics["Total Return (%)"],
        ],
    }
)
criteria

# %% [markdown]
# 即使一条规则没有达到自身条款表中的全部要求，也仍然值得保留作参照。本章余下部分就这样使用这条规则。它的价值在于，日期、成交方式、费用和基准等所有假设都清楚可见。后续策略如果声称表现更好，就必须在相同日期用同一模拟器运行，这一说法才有意义。

# %% [markdown]
# <a id="11-compare-cumulative-performance-and-drawdowns"></a>
#
# ## 11. 比较累计表现与回撤
#
# 初始资金的增长幅度说明哪个组合最终领先；回撤曲线则揭示了只比较期末结果时看不到的路径风险。

# %%
strategy_cum = portfolio_value / INITIAL_CASH - 1
benchmark_cum = benchmark_value / INITIAL_CASH - 1

fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=dates,
        y=strategy_cum * 100,
        name="ETF Momentum",
        line=dict(color=COLORS["blue"], width=2),
    )
)
fig.add_trace(
    go.Scatter(
        x=dates,
        y=benchmark_cum * 100,
        name="60/40 Benchmark",
        line=dict(color=COLORS["neutral"], dash="dash"),
    )
)
# 显示文字：同一交易协议下动量组合与 60/40 组合的比较
# 显示文字：日期
# 显示文字：累计净收益率 (%)
fig.update_layout(
    title="Momentum and 60/40 compared under one trading protocol",
    xaxis_title="Date",
    yaxis_title="Cumulative net return (%)",
    height=500,
)
fig.add_hline(y=0, line_dash="dot", line_color=COLORS["neutral"])
# 显示文字：折线图比较两个组合的累计净收益率：藏蓝色实线代表 ETF 动量组合，灰色虚线代表 60/40 基准。两者都以相同的初始资金为计算基准，每笔交易采用相同的成本标准。两条曲线都从首个交易日收盘时的收益率起绘，而非从零起绘，因此每个点都表示最初投入的资金截至当天的增长幅度。图中并列展示了这条规则的完整收益路径和它需要超越的被动投资方案。
show_plotly_with_alt(
    fig,
    (
        "Line chart of cumulative net return for the ETF momentum portfolio in solid navy "
        "against the 60/40 benchmark in dashed grey. Both are measured against the same "
        "starting capital and carry the same per-trade costs, and both begin at the first "
        "session's close rather than at zero, so each point is growth on the capital "
        "committed at the start. Drawn to put the rule's whole path beside the passive "
        "alternative it has to beat."
    ),
)

# %% [markdown]
# 回撤按相对于截至当时峰值的跌幅计算，图中零位于顶部，亏损显示在下方。


# %%
def compute_drawdown(equity: np.ndarray, initial_cash: float) -> np.ndarray:
    # 中文说明
    # 返回组合相对于截至当时峰值的回撤百分比。
    """Return percentage drawdown from the running portfolio peak."""
    running_max = np.maximum.accumulate(np.r_[initial_cash, equity])[1:]
    return equity / running_max - 1


# %%
strategy_dd = compute_drawdown(portfolio_value, INITIAL_CASH)
benchmark_dd = compute_drawdown(benchmark_value, INITIAL_CASH)

fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=dates,
        y=strategy_dd * 100,
        name="ETF Momentum",
        fill="tozeroy",
        line=dict(color=COLORS["blue"]),
    )
)
fig.add_trace(
    go.Scatter(
        x=dates,
        y=benchmark_dd * 100,
        name="60/40 Benchmark",
        line=dict(color=COLORS["neutral"], dash="dash"),
    )
)
# 显示文字：各组合相对于自身截至当时峰值的回撤
# 显示文字：日期
# 显示文字：相对于截至当时峰值的回撤 (%)
fig.update_layout(
    title="Drawdown of each portfolio from its own running peak",
    xaxis_title="Date",
    yaxis_title="Drawdown from running peak (%)",
    height=420,
)
fig.update_yaxes(range=[min(strategy_dd.min(), benchmark_dd.min()) * 110, 0])
# 显示文字：回撤图展示各组合相对于自身截至当时峰值的跌幅，顶部为零，亏损位于下方。藏蓝色填充区域代表动量规则，灰色虚线代表 60/40 基准。两条序列分别以自身峰值而非共同峰值为基准。因此，在任一给定日期，都可以从图中单独读出各组合比自身历史高点低了多少，不受另一组合的影响。
show_plotly_with_alt(
    fig,
    (
        "Underwater chart of each portfolio's drawdown from its own running peak, zero at the "
        "top and losses below, the momentum rule as a filled navy area and the 60/40 "
        "benchmark as a dashed grey line. Each series is measured against its own peak rather "
        "than a shared one, so the question the panel answers is how far below its own "
        "high-water mark each portfolio was on a given date, independently of the other."
    ),
)

# %% [markdown]
# <a id="12-compare-performance-by-contemporaneous-regime"></a>
#
# ## 12. 按同期市场状态比较表现
#
# 这项描述性分析按当天观察到的收益率曲线状态对策略的已实现收益率分组。它并不意味着收益率差异是由曲线状态造成的。

# %%
risk_on_returns = portfolio_returns[regime]
risk_off_returns = portfolio_returns[~regime]
regime_metrics = pl.DataFrame(
    {
        "regime": ["Risk-on", "Risk-off"],
        "days": [len(risk_on_returns), len(risk_off_returns)],
        "mean_daily_return_bps": [
            risk_on_returns.mean() * 10_000,
            risk_off_returns.mean() * 10_000,
        ],
        "annualized_volatility_pct": [
            risk_on_returns.std(ddof=1) * np.sqrt(252) * 100,
            risk_off_returns.std(ddof=1) * np.sqrt(252) * 100,
        ],
    }
)
regime_metrics

# %%
fig = make_subplots(
    rows=1,
    cols=2,
    horizontal_spacing=0.18,
    subplot_titles=["Mean net return", "Annualized volatility"],
)
fig.add_trace(
    go.Bar(
        x=regime_metrics["regime"],
        y=regime_metrics["mean_daily_return_bps"],
        marker_color=[COLORS["blue"], COLORS["neutral"]],
        showlegend=False,
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Bar(
        x=regime_metrics["regime"],
        y=regime_metrics["annualized_volatility_pct"],
        marker_color=[COLORS["blue"], COLORS["neutral"]],
        showlegend=False,
    ),
    row=1,
    col=2,
)
# 显示文字：按收益率曲线状态分组的策略收益率与波动率
fig.update_layout(
    title="Strategy returns and volatility, split by the state of the curve",
    height=420,
)
# 显示文字：平均日收益率（基点）
fig.update_yaxes(title_text="Mean daily return (bps)", row=1, col=1)
# 显示文字：年化波动率 (%)
fig.update_yaxes(title_text="Annualized volatility (%)", row=1, col=2)
# 显示文字：收益率曲线状态
fig.update_xaxes(title_text="Yield-curve regime", row=1, col=1)
fig.update_xaxes(title_text="Yield-curve regime", row=1, col=2)
# 显示文字：两幅柱状图按当日收益率曲线的状态，对动量规则的已实现日收益率进行分组。左图显示平均日收益率，单位为基点；右图显示年化波动率，单位为百分比。两图的横轴均为收益率曲线状态。分成两幅图，是因为按状态分组要回答两个不同的问题：不同状态下，这条规则赚取的收益是否不同，收益的波动幅度是否也不同。
show_plotly_with_alt(
    fig,
    (
        "Two bar panels splitting the momentum rule's realized daily returns by the state of "
        "the yield curve on the same session. The left panel is mean daily return in basis "
        "points, the right annualized volatility in percent, and the horizontal axis of both "
        "is the curve regime. Drawn as two panels because a regime split asks two separate "
        "questions: whether the state changes what the rule earns, and whether it changes how "
        "much the rule moves."
    ),
)

# %% [markdown]
# <a id="13-reconcile-with-ml4t-diagnostic"></a>
#
# ## 13. 与 `ml4t-diagnostic` 核对结果
#
# 向该库传入相同的日收益率数组和日期。它给出的夏普比率、索提诺比率、CAGR、波动率和回撤等主要指标，在显示精度内应与上表一致。

# %%
analysis = PortfolioAnalysis(
    returns=portfolio_returns,
    benchmark=benchmark_returns,
    dates=dates,
    periods_per_year=252,
)
diagnostic_metrics = analysis.compute_summary_stats()

assert np.isclose(diagnostic_metrics.sharpe_ratio, strategy_metrics["Sharpe Ratio"])
assert np.isclose(diagnostic_metrics.sortino_ratio, strategy_metrics["Sortino Ratio"])
assert np.isclose(diagnostic_metrics.max_drawdown * 100, strategy_metrics["Max Drawdown (%)"])
print(diagnostic_metrics.summary())

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **事件顺序是模型的一部分，而非实现细节。** 从收盘生成信号到开盘成交，相隔多久是一项建模选择，改变这个间隔就会改变结果。运行前先写明这一间隔，并用整个权重矩阵的平移来体现。若把它写成循环内的条件，就容易忽略它。
# 2. **对于不能做空或借款的模拟器，必须规定现金不足时如何交易。** 一种规则是先卖后买，买卖两边分别计费，再根据剩余现金按比例调整买入金额。另一种规则是同时把所有头寸调到目标值，但这样实际上会透支现金支付费用。
# 3. **基准必须在同一个模拟器中运行。** 如果策略绩效根据成交记录并计入费用来计算，基准绩效却直接根据收益率序列计算，比较的就是两套协议，而非两种策略。这里两个组合都在相同日期、以相同价格交易。
# 4. **先与库的结果核对，再相信指标。** 夏普比率、索提诺比率和回撤都有多种合理的计算口径。自行实现时，最先遇到的错误通常是计算结果与库的结果相差一个年化因子。真正执行核验的是第 13 节的断言，而非文字说明。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 基金池中的十只基金是因为存续至今才被选入，因此存在选择偏差和幸存者偏差。这里没有估计过，如果按当时可投资的基金构建基金池，这条规则会取得怎样的收益。
# - 宏观序列只有一份当前快照，没有按各次发布版本保存的面板数据，因此任何历史日期所用的利差都可能在此后经过修订。
# - 报告涵盖每个日期，没有留出期，因此不能根据这段样本判断规则接下来会有怎样的表现。
# - 所有交易均以开盘价成交，不计市场冲击，统一费率之外也不另计滑点。对于规模超过小额账户的交易，这一假设偏于乐观。第 18 章将用成本模型来刻画这些交易的成交成本。
#
# **下一步：** `03_single_asset_vectorbt` 和 `04_single_asset_ml4t_backtest` 分别在两个引擎中实现同一条 RSI 规则，`06_framework_parity` 则逐项辨别导致结果不同的因素。第 16.4 节讨论固定规则基线的作用。
