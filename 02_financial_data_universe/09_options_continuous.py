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
# <a id="constructing-continuous-options-series"></a>
#
# # 构建连续期权序列
#
# **Docker 镜像**: `ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
#
# 说明为什么“固定期限”期权序列会把不同合约拼接起来，在每次换仓时产生虚假的价格跳变，进而使收益标签失真。实现两种避开这类跳变的方法：计算同一合约的持有期收益率（构造正确的标签），以及将换仓日收益率置零后重建连续序列（用于逐日盯市回测）。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 在 30 天平值跨式组合的时间序列中识别换仓，并以非换仓日收益率为参照，量化换仓造成的偏差。
# - 在原始期权链中查找开仓合约的平仓价格，计算同一合约的持有期收益率。
# - 构建适合回测的连续价格序列，并衡量换仓日收益率的取法对序列的影响。
# - 区分收益标签与逐日盯市序列各自需要的构建方法。
#
# <a id="book-reference"></a>
#
# ## 对应书中章节
#
# §2.2“各资产类别的市场数据概况”中关于衍生品的部分。期货的对应示例见 `06_futures_continuous`，扩展到案例研究的应用见 `case_studies/sp500_options/02_labels`。
#
# <a id="prerequisites"></a>
#
# ## 先决条件
#
# - 通过 `07_sp500_options_eda` 了解期权链的结构。
# - 通过 `08_options_greeks_computation` 了解 theta 和时间价值衰减。
# - 位于 `$ML4T_DATA_PATH/sp500_options/` 的 AlgoSeek 标普 500 期权探索性数据分析 Parquet 文件。

# %%
# 中文说明
# 构建连续期权序列——固定期限序列的换仓调整。
"""Constructing Continuous Options Series — constant-maturity roll adjustment."""

import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from data import load_sp500_options_eda
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
DEMO_SYMBOL = "AAPL"
DEMO_YEAR = 2019

# 固定期限合约的筛选条件。这些参数决定序列每天持有哪份合约，因此应与其他输入参数一同声明，而非放在使用它们的代码旁。
DTE_WINDOW = (25, 35)
TARGET_DELTA = 0.50
DELTA_TOL = 0.15
MIN_BID = 0.01
MAX_REL_SPREAD = 0.30

# 用于计算同一合约收益率的持有期，以交易日计。
HOLDING_PERIOD = 10

# %% [markdown]
# <a id="1-the-constant-maturity-construction"></a>
#
# ## 1. 固定期限序列的构建
#
# 30 天平值跨式组合是常见的波动率交易工具：同时买入（或同时卖出）一份平值看涨期权和一份平值看跌期权，两者均距到期约 30 天。为构建日度时间序列，我们每天选择“最优”的跨式组合，即剩余到期天数（DTE）最接近 30 天、Delta 最接近 50-delta 的组合。
#
# 问题在于，每天的选择都是**独立**的。每当新的周度或月度期权进入 25–35 天的剩余期限窗口，或标的价格变动足以使另一个行权价成为平值行权价时，所选合约的标识（行权价、到期日）就会改变。

# %% [markdown]
# <a id="loading-the-raw-chains-for-one-symbol"></a>
#
# ### 加载单个标的的原始期权链

# %%
raw = load_sp500_options_eda(
    symbols=[DEMO_SYMBOL],
    start_date=f"{DEMO_YEAR}-01-01",
    end_date=f"{DEMO_YEAR}-12-31",
).rename({"timestamp": "date"})

# 显示文字：`{DEMO_SYMBOL}` 原始期权数据（`{DEMO_YEAR}`）：`{len(raw):,}` 行
print(f"Raw {DEMO_SYMBOL} options ({DEMO_YEAR}): {len(raw):,} rows")
# 显示文字：日期数：`{raw['date'].n_unique()}`
print(f"  Dates: {raw['date'].n_unique()}")
# 显示文字：不同的（行权价，到期日）组合数：`{raw.select(pl.struct('strike', 'expiration')).n_unique():,}`
print(
    f"  Unique (strike, expiration): {raw.select(pl.struct('strike', 'expiration')).n_unique():,}"
)

# %% [markdown]
# <a id="selecting-a-constant-maturity-straddle"></a>
#
# ### 选择固定期限跨式组合
#
# 每个交易日，选择剩余到期天数最接近 30 天的平值跨式组合。
# 这复现了 `materialize_options.py` 中的逻辑。

# %% [markdown]
# <a id="straddle-selection-logic"></a>
#
# ### 跨式组合的选择逻辑
#
# 每个交易日，选择剩余到期天数最接近 30 天的平值跨式组合。


# %%
def select_constant_maturity_straddle(raw_options: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 选择每天的平值跨式组合：一份看涨期权和一份看跌期权，两者的行权价和到期日必须相同。
    #
    # 将两条腿分别排序后仅按日期连接，不能保证得到跨式组合。这样选出的是各自最接近目标的看涨期权和看跌期权。如果两者的合约条件不一致，得到的就是宽跨式组合或对角价差组合，却仍会被当作单一工具来定价、跟踪和换仓。因此，应先按行权价和到期日将两条腿配对，再对配好的组合排序。
    """Select each day's ATM straddle: one call and one put on the SAME strike and expiration.

    Ranking the two legs independently and joining them on the date alone does not produce a
    straddle. It produces whichever call and whichever put each sat closest to the target, and
    when those differ the result is a strangle or a diagonal - priced, tracked and rolled as
    though it were a single instrument. The legs are therefore paired on strike and expiration
    first, and the ranking is applied to the pair.
    """
    opts = raw_options.with_columns(
        pl.col("delta").abs().alias("abs_delta"),
        ((pl.col("ask") - pl.col("bid")) / pl.col("mid_price").clip(lower_bound=0.01)).alias(
            "rel_spread"
        ),
    )
    filtered = opts.filter(
        pl.col("days_to_maturity").is_between(DTE_WINDOW[0], DTE_WINDOW[1])
        & (pl.col("bid") >= MIN_BID)
        & (pl.col("rel_spread") <= MAX_REL_SPREAD)
        & (pl.col("iv_convergence") == "Converged")
        & pl.col("abs_delta").is_between(TARGET_DELTA - DELTA_TOL, TARGET_DELTA + DELTA_TOL)
    )

    key = ["date", "strike", "expiration"]
    calls = filtered.filter(pl.col("call_put") == "C").select(
        *key,
        "days_to_maturity",
        "underlying_price",
        pl.col("mid_price").alias("call_mid"),
        pl.col("bid").alias("call_bid"),
        pl.col("ask").alias("call_ask"),
        pl.col("delta").alias("call_delta"),
        pl.col("theta").alias("call_theta"),
        pl.col("abs_delta").alias("call_abs_delta"),
    )
    puts = filtered.filter(pl.col("call_put") == "P").select(
        *key,
        pl.col("mid_price").alias("put_mid"),
        pl.col("bid").alias("put_bid"),
        pl.col("ask").alias("put_ask"),
        pl.col("delta").alias("put_delta"),
        pl.col("theta").alias("put_theta"),
    )

    # 按完整键做内连接才能保证得到跨式组合：对于给定的行权价和到期日，只有两条腿均有报价且均通过筛选，才保留该组合。
    pairs = calls.join(puts, on=key, how="inner").with_columns(
        (pl.col("call_mid") + pl.col("put_mid")).alias("instr_mid"),
        (pl.col("call_theta") + pl.col("put_theta")).alias("instr_theta"),
        (pl.col("call_delta") + pl.col("put_delta")).alias("instr_delta"),
        (pl.col("call_abs_delta") - TARGET_DELTA).abs().alias("_delta_gap"),
        (pl.col("days_to_maturity") - sum(DTE_WINDOW) / 2).abs().alias("_dte_gap"),
    )

    return (
        pairs.sort(["date", "_delta_gap", "_dte_gap", "strike"])
        .group_by("date")
        .first()
        .drop(["_delta_gap", "_dte_gap"])
        .sort("date")
    )


# %%
cm_straddles = select_constant_maturity_straddle(raw)
# 显示文字：固定期限跨式组合序列：`{len(cm_straddles)}` 天
print(f"Constant-maturity straddle series: {len(cm_straddles)} days")
# 显示文字：日期范围：`{cm_straddles['date'].min()}` 至 `{cm_straddles['date'].max()}`
print(f"  Date range: {cm_straddles['date'].min()} to {cm_straddles['date'].max()}")
cm_straddles.select(["date", "strike", "expiration", "days_to_maturity", "instr_mid"]).head(10)

# %% [markdown]
# <a id="2-the-roll-problem"></a>
#
# ## 2. 换仓问题
#
# 序列选用的合约多久更换一次？

# %%
cm_straddles = cm_straddles.with_columns(
    pl.col("expiration").shift(1).alias("prev_exp"),
    pl.col("strike").shift(1).alias("prev_strike"),
    pl.col("instr_mid").shift(1).alias("prev_mid"),
)

cm_straddles = cm_straddles.with_columns(
    (pl.col("expiration") != pl.col("prev_exp")).fill_null(False).alias("expiry_moved"),
    (pl.col("strike") != pl.col("prev_strike")).fill_null(False).alias("strike_moved"),
    ((pl.col("instr_mid") - pl.col("prev_mid")) / pl.col("prev_mid")).alias("daily_return"),
).with_columns(
    (pl.col("expiry_moved") | pl.col("strike_moved")).alias("is_roll"),
    pl.when(pl.col("expiry_moved"))
    .then(pl.lit("expiry changed"))
    .when(pl.col("strike_moved"))
    .then(pl.lit("strike moved, same expiry"))
    .otherwise(pl.lit("same contract"))
    .alias("change_kind"),
)

n_rolls = cm_straddles.filter(pl.col("is_roll")).height
n_total = len(cm_straddles) - 1
# 显示文字：合约发生变更的天数：`{n_rolls}` 天，共 `{n_total}` 天（`{n_rolls / n_total:.0%}`）
print(f"Contract changes: {n_rolls} out of {n_total} days ({n_rolls / n_total:.0%})")

# %% [markdown]
# <a id="roll-days-against-non-roll-days"></a>
#
# ### 换仓日与非换仓日的比较
#
# 如果固定期限序列确实对应一种可交易工具，那么更换合约的日子和合约不变的日子应该有相似的收益特征。实际并非如此。
#
# **但“合约变更”包含两种不同的事件。** 一种情况是现货价格变动，相邻行权价更接近平值，因此改选同一到期日的另一行权价。另一种情况是新挂牌的合约进入剩余天数窗口，因此改选另一到期日。只有第二种情况会重置时间价值，所以也只有它应当造成这种虚假的价格跳变。如果把两种情况归为一类，就会把一个大效应和一个小效应平均起来，得到的中间值对两者都没有代表性。

# %%
by_change = (
    cm_straddles.drop_nulls("daily_return")
    .group_by("change_kind")
    .agg(
        pl.len().alias("days"),
        pl.col("daily_return").mean().alias("mean_return"),
        pl.col("daily_return").median().alias("median_return"),
        (pl.col("daily_return") > 0).mean().alias("pct_positive"),
    )
    .sort("mean_return", descending=True)
)
# 显示文字：按所选合约的变更类型统计的日收益率：
print("Daily return by what changed in the selection:")
print(by_change)

roll_rets = cm_straddles.filter(pl.col("is_roll"))["daily_return"].drop_nulls()
nonroll_rets = cm_straddles.filter(~pl.col("is_roll"))["daily_return"].drop_nulls()

roll_summary = pl.DataFrame(
    {
        "metric": ["count", "mean_return", "median_return", "pct_positive"],
        "roll_days": [
            float(roll_rets.len()),
            roll_rets.mean(),
            roll_rets.median(),
            (roll_rets > 0).mean(),
        ],
        "non_roll_days": [
            float(nonroll_rets.len()),
            nonroll_rets.mean(),
            nonroll_rets.median(),
            (nonroll_rets > 0).mean(),
        ],
    }
)
roll_summary = roll_summary.with_columns(
    (pl.col("roll_days") - pl.col("non_roll_days")).alias("difference"),
)
roll_summary

# %% [markdown]
# 分组后的差异就是这里的结果：三组中只有一组的平均收益率为正。到期日变更组的平均收益率为较大的正值。仅行权价变更组与合约不变组的平均收益率相近，且都为负，反映了正常的时间价值衰减。
#
# 到期日变更组的结果符合上述机制的预期。换到较晚的到期日，相当于重新买回此前已经衰减的时间价值，序列却把这笔差额记成了收益，而实际并没有任何头寸赚到这笔钱。
#
# 行权价变更组的结果容易让人得出一个缺乏依据的结论。在到期日不变的情况下换到相邻行权价，只是用一份相似的合约替换原合约，没有时间价值需要重置，因此该组的均值果然接近合约不变组的均值。但这只能说明两个平均数接近，无法说明每天的收益率是否正确，而实际使用的恰恰是逐日收益率。第 5 节取得所持合约自身的价格后，会直接逐日衡量。届时得到的答案与这张表给人的印象不同。
#
# 把所有变更合并为一个“换仓日”均值，就会把一个较大的正效应与两个难以区分的负效应混在一起，最终得到的数值无法代表三者中的任何一个。
#
# 这张表不能证明更换行权价无害。即使两组均值一致，各天的数值仍可能有的高估、有的低估。真正要看的是每天的差额：序列记录的收益率与实际持有的合约本可获得的收益率相差多少。计算这个差额需要所持合约自身的价格。第 5 节会找回这些价格，并逐日进行比较。
#
# 期货中对应的现象是展期收益。两者原本只是程度不同，但程度上的差异足以改变性质。期货按季度展期，每年只需做四次小幅调整。这里的序列在大多数日子都会重选合约，因此虚假成分并非一条原本可靠的收益序列中偶尔需要修正的部分，而是占了序列的很大一部分。
#
# **先说明收益率的正负号，因为下文都依赖这一约定。** 本笔记本中的每个收益率都是*交易工具本身*的收益率，即今日价格除以昨日价格，再减一。正值表示跨式组合变贵了。
#
# 这是多头口径。这里所有序列无一例外都采用这一口径，因为价格序列及其收益率在各节中应当具有相同的含义。使用这些数据的案例研究做的是卖出跨式组合，而非买入。在持仓数量固定且不计成本的情况下，卖方在*单个*期间的盈亏按收益率表示，就是下文所列多头收益率的相反数。
#
# 这一关系不能直接推广到累计收益率，而且差异并不小。将每期收益率取反再复利累积，与先复利累积再取反，得到的是不同的序列：多头先获得 $+10\%$、再获得 $-10\%$，复利收益率为 $-1\%$；对每期收益率分别取反后再复利累积，结果也一样。只有明确仓位规模如何确定，空头累计收益率才有定义：是全期持仓数量固定，还是每天根据账户权益重新确定仓位？因此，本笔记本输出多头序列，并在需要空头数值时说明所用口径。

# %% [markdown]
# <a id="the-sawtooth"></a>
#
# ### 锯齿形走势

# %%
dates = cm_straddles["date"].to_list()
prices = cm_straddles["instr_mid"].to_list()
dtes = cm_straddles["days_to_maturity"].to_list()
rolls = cm_straddles["is_roll"].to_list()

roll_dates = [d for d, r in zip(dates, rolls, strict=False) if r]
roll_prices = [p for p, r in zip(prices, rolls, strict=False) if r]
nonroll_dates = [d for d, r in zip(dates, rolls, strict=False) if not r]
nonroll_prices = [p for p, r in zip(prices, rolls, strict=False) if not r]

# %% [markdown]
# 两个子图在同一单元格中绘制，以免内嵌绘图后端在绘制途中输出图形，使成图上方多出一幅只画了一半的图。

# %%
fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    subplot_titles=[
        f"{DEMO_SYMBOL} constant-maturity straddle mid",
        "Days to expiration",
    ],
    vertical_spacing=0.08,
)

fig.add_trace(
    go.Scatter(
        x=nonroll_dates,
        y=nonroll_prices,
        mode="markers",
        name="Same contract",
        marker=dict(size=4, color=COLORS["blue"]),
        opacity=0.7,
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=roll_dates,
        y=roll_prices,
        mode="markers",
        name="Contract switch",
        marker=dict(size=6, color=COLORS["negative"], symbol="diamond"),
        opacity=0.9,
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=dates,
        y=prices,
        mode="lines",
        name="Price",
        line=dict(width=1, color=COLORS["neutral"]),
        showlegend=False,
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=dates,
        y=dtes,
        mode="lines+markers",
        name="DTE",
        marker=dict(size=3, color=COLORS["positive"]),
        line=dict(width=1),
    ),
    row=2,
    col=1,
)

# 显示文字：跨式组合中间价 ($)
fig.update_yaxes(title_text="Straddle Mid ($)", row=1, col=1)
fig.update_yaxes(title_text="DTE", row=2, col=1)
# 显示文字：日期
fig.update_xaxes(title_text="Date", row=2, col=1)
fig.update_layout(height=600, legend=dict(x=0.01, y=0.99))
# 显示文字：上下两个子图共用一条覆盖全年的日期轴。上图用带数据点标记的折线绘出所选跨式组合的每日中间价，并用不同标记区分合约不变日和换仓日。曲线形成密集的锯齿带，没有平滑的趋势，几乎每个点都标记为更换合约，而非继续持有。下图绘出剩余到期天数，曲线在一个窄幅区间的上下边界之间快速、连续地来回波动，没有持续上升或下降的区段。
show_plotly_with_alt(
    fig,
    "Two stacked panels sharing a date axis across the year. The upper panel plots the daily mid price of the selected straddle as a line with the points marked, distinguishing days when the contract stayed the same from days when it switched; the trace is a dense jagged band with no smooth trend, and almost every point is marked as a contract switch rather than a continuation. The lower panel plots days to expiration, which zigzags rapidly and continuously between the two edges of a narrow band, with no sustained run in either direction.",
)

# %% [markdown]
# %% [markdown]
# 下面直接根据合约标识计算连续持有天数。如果改为统计“未变更”标记连续出现的次数，就会漏掉每份合约的首个观测值。例如，合约标识依次为 A、B、B、B 时，B 虽然持有了三天，却只有两个“未变更”标记。这样算出的每段持有期都会恰好少一天。

# %%
_dte = cm_straddles["days_to_maturity"]
_delta_dte = (_dte - _dte.shift(1)).drop_nulls()
_held_runs = (
    cm_straddles.select("strike", "expiration")
    .with_columns(
        (
            (pl.col("strike") != pl.col("strike").shift(1))
            | (pl.col("expiration") != pl.col("expiration").shift(1))
        )
        .fill_null(True)
        .cum_sum()
        .alias("spell")
    )
    .group_by("spell")
    .agg(pl.len().alias("days"))
)
# 显示文字：全年的剩余到期天数始终介于 `{_dte.min()}` 天与 `{_dte.max()}` 天之间
print(f"Days to expiration stays within {_dte.min()} and {_dte.max()} all year")
# 显示文字：其中有 `{(_delta_dte < 0).sum()}` 天减少，`{(_delta_dte > 0).sum()}` 天增加
print(f"  it falls on {(_delta_dte < 0).sum()} days and rises on {(_delta_dte > 0).sum()}")
# 显示文字：同一合约的最长连续持有期：`{_held_runs['days'].max()}` 天
print(f"  longest stretch holding one contract: {_held_runs['days'].max()} days")
# 显示文字：平均连续持有期：`{_held_runs['days'].mean():.2f}` 天
print(f"  mean stretch: {_held_runs['days'].mean():.2f} days")

# %% [markdown]
# 这里的锯齿比通常所描述的细密得多。剩余到期天数从未走完整个筛选窗口再重置：同一合约最长只连续持有几天，平均不到两天。因此图中呈现的是窄幅区间内快速往返的折线，而非缓慢衰减、偶尔跳升的走势。
#
# 走势仍以下行为主，这是时间衰减的体现；向上的台阶则对应前面识别出的到期日变更。但这种变化的频度对后续分析很重要。每隔几天就重置的序列，不能看作真实工具的收益序列仅在少数日子受到轻微干扰。受影响的观测占了多数，对这些日子所做的任何调整都会涉及大部分样本。

# %% [markdown]
# <a id="3-same-contract-holding-returns"></a>
#
# ## 3. 同一合约的持有期收益率
#
# 计算跨式交易收益率的正确方法是：在第 $t$ 天以中间价开仓，在第 $t + h$ 天以中间价平掉**同一合约**。这需要在 $h$ 天后的原始期权链中查找当初开仓的那份合约。
#
# $$r_{same} = \frac{P_{exit}^{mid}(K, T) - P_{entry}^{mid}(K, T)}{P_{entry}^{mid}(K, T)}$$
#
# 其中，$(K, T)$ 标识具体的行权价和到期日。

# %% [markdown]
# <a id="an-exit-price-lookup-from-the-raw-chain"></a>
#
# ### 从原始期权链构建平仓价格查询表


# %%
def build_exit_lookup(raw_options: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 构建查询表：(date, strike, expiration, call_put) → mid_price。
    #
    # 用于查找指定合约在开仓 h 天后的平仓价格。
    """Build a lookup table: (date, strike, expiration, call_put) → mid_price.

    Used to find the exit price of a specific contract h days after entry.
    """
    return raw_options.filter(
        pl.col("bid") >= MIN_BID,
        pl.col("iv_convergence") == "Converged",
    ).select(
        [
            "date",
            "strike",
            "expiration",
            "call_put",
            "mid_price",
            "bid",
            "ask",
            "delta",
            "theta",
            "days_to_maturity",
        ]
    )


# %%
# 从原始期权链构建查询表
lookup = build_exit_lookup(raw)
# 显示文字：平仓价格查询表：`{len(lookup):,}` 行
print(f"Exit price lookup: {len(lookup):,} rows")
# 显示文字：不同合约数：`{lookup.select(pl.struct('strike', 'expiration', 'call_put')).n_unique():,}`
print(
    f"  Unique contracts: {lookup.select(pl.struct('strike', 'expiration', 'call_put')).n_unique():,}"
)

# %% [markdown]
# <a id="computing-same-contract-returns"></a>
#
# ### 计算同一合约的收益率
#
# 对于每天选出的固定期限跨式组合，在原始期权链中查找同一合约在 $h$ 个交易日后的价格。

# %%
# 获取交易日历（按日期排序）
trading_dates = cm_straddles["date"].unique().sort().to_list()
date_to_idx = {d: i for i, d in enumerate(trading_dates)}


def get_exit_date(entry_date, h: int, cal: list):
    # 中文说明
    # 获取 entry_date 之后第 h 个交易日的日期。
    """Get the trading date h business days after entry_date."""
    idx = date_to_idx.get(entry_date)
    if idx is None or idx + h >= len(cal):
        return None
    return cal[idx + h]


# 将开仓与平仓记录配对
entries = cm_straddles.select(
    [
        "date",
        "strike",
        "expiration",
        "instr_mid",
        "call_mid",
        "put_mid",
        "instr_delta",
        "is_roll",
    ]
).rename({"date": "entry_date", "instr_mid": "entry_mid"})

# 添加平仓日期
exit_dates = [
    get_exit_date(d, HOLDING_PERIOD, trading_dates) for d in entries["entry_date"].to_list()
]
entries = entries.with_columns(pl.Series("exit_date", exit_dates).cast(pl.Date))

# 剔除平仓日期超出数据范围的开仓记录
entries = entries.filter(pl.col("exit_date").is_not_null())
# 显示文字：待查询的开仓和平仓记录对数：`{len(entries):,}`
print(f"Entry-exit pairs to look up: {len(entries):,}")

# %%
# 查找看涨期权的平仓价格
call_exit = lookup.filter(pl.col("call_put") == "C").select(
    [
        pl.col("date").alias("exit_date"),
        "strike",
        "expiration",
        pl.col("mid_price").alias("call_exit_mid"),
    ]
)

# 查找看跌期权的平仓价格
put_exit = lookup.filter(pl.col("call_put") == "P").select(
    [
        pl.col("date").alias("exit_date"),
        "strike",
        "expiration",
        pl.col("mid_price").alias("put_exit_mid"),
    ]
)

# 连接：开仓合约 → 相同 (strike, expiration) 对应的平仓价格
same_contract = entries.join(call_exit, on=["exit_date", "strike", "expiration"], how="left").join(
    put_exit, on=["exit_date", "strike", "expiration"], how="left"
)

# 计算同一跨式组合的平仓中间价
same_contract = same_contract.with_columns(
    (pl.col("call_exit_mid") + pl.col("put_exit_mid")).alias("exit_mid"),
)

same_contract = same_contract.with_columns(
    ((pl.col("exit_mid") - pl.col("entry_mid")) / pl.col("entry_mid")).alias("same_contract_ret"),
)

# 有多少条记录成功查到了平仓价格？
found = same_contract.filter(pl.col("exit_mid").is_not_null()).height
# 显示文字：已查到平仓价格：`{found}` / `{len(same_contract)}`（`{found / len(same_contract):.1%}`）
print(f"Exit prices found: {found} / {len(same_contract)} ({found / len(same_contract):.1%})")

# %% [markdown]
# <a id="naive-against-same-contract"></a>
#
# ### 朴素拼接收益率与同一合约收益率的比较

# %% [markdown]
# 对固定期限序列执行 `shift` 得到的就是朴素收益率。要单独考察构建方法的影响，两种算法必须覆盖同一时间窗口：同一合约的收益率从选定合约当天算到 `HOLDING_PERIOD` 天后，朴素收益率也必须如此。如果像移动标签后的版本那样晚一天开仓，两个序列的差异就会一部分来自覆盖日期不同，另一部分来自换仓，比较时便无法区分这两种影响。

# %%
naive_rets = cm_straddles.with_columns(
    pl.col("instr_mid").shift(-HOLDING_PERIOD).alias("naive_exit"),
).with_columns(
    ((pl.col("naive_exit") - pl.col("instr_mid")) / pl.col("instr_mid")).alias("naive_ret"),
)

# 对齐数据以便比较
comparison = (
    same_contract.filter(pl.col("same_contract_ret").is_not_null())
    .select(["entry_date", "same_contract_ret"])
    .join(
        naive_rets.select([pl.col("date").alias("entry_date"), "naive_ret"]).drop_nulls(),
        on="entry_date",
        how="inner",
    )
)

# 显示文字：配对观测数：`{len(comparison):,}`
print(f"Paired observations: {len(comparison):,}")

naive_vs_same = pl.DataFrame(
    {
        "metric": ["mean_return", "std", "median_return", "pct_positive"],
        "naive_chained": [
            comparison["naive_ret"].mean(),
            comparison["naive_ret"].std(),
            comparison["naive_ret"].median(),
            (comparison["naive_ret"] > 0).mean(),
        ],
        "same_contract": [
            comparison["same_contract_ret"].mean(),
            comparison["same_contract_ret"].std(),
            comparison["same_contract_ret"].median(),
            (comparison["same_contract_ret"] > 0).mean(),
        ],
    }
)
corr = comparison.select(pl.corr("naive_ret", "same_contract_ret").alias("correlation")).item()
# 显示文字：相关系数（朴素收益率，同一合约收益率） = `{corr:.3f}`
print(f"Correlation(naive, same-contract) = {corr:.3f}")
naive_vs_same

# %% [markdown]
# 这里要看的是相关系数，其值很低。将其平方，就得到朴素序列与实际交易本可获得的收益率所共有的方差占比。这个比例很小，说明朴素序列的大部分波动并非来自这笔交易。
#
# 两种收益率针对同一工具，在相同的日期、相同的持有期内计算。唯一的差别是，一种始终跟踪开仓时选定的合约，另一种则跟踪筛选规则在持有期内陆续选出的合约。用后者构造的标签，主要记录的是筛选规则的选择结果。

# %%
# 散点图：朴素收益率与同一合约收益率的比较
fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=comparison["naive_ret"].to_list(),
        y=comparison["same_contract_ret"].to_list(),
        mode="markers",
        marker=dict(size=3, color=COLORS["blue"], opacity=0.4),
        name="Returns",
    )
)
fig.add_trace(
    go.Scatter(
        x=[-0.5, 0.5],
        y=[-0.5, 0.5],
        mode="lines",
        line=dict(dash="dash", color=COLORS["neutral"]),
        name="45° line",
    )
)
# 显示文字：`{DEMO_SYMBOL}`：同一合约收益率与朴素拼接收益率的比较
# 显示文字：朴素收益率（拼接固定期限序列）
# 显示文字：同一合约的持有期收益率
fig.update_layout(
    title=f"{DEMO_SYMBOL}: same-contract against naive chained returns",
    xaxis_title="Naive (chained constant-maturity)",
    yaxis_title="Same-contract holding return",
    width=600,
    height=500,
)
# 显示文字：散点图以相同日期内的朴素拼接收益率为横轴、同一合约的持有期收益率为纵轴，并绘有一条四十五度虚线。散点分布很广，仅大致沿虚线方向排列。
show_plotly_with_alt(
    fig,
    "A scatter of the same-contract holding return against the naive chained return over the same days, with a dashed forty-five degree line. The cloud is broad and only loosely oriented along that line.",
)

# %% [markdown]
# <a id="4-building-a-continuous-series-for-backtesting"></a>
#
# ## 4. 构建用于回测的连续序列
#
# 回测所需的价格序列，其日收益率必须反映实际盈亏，不能在换仓时出现虚假跳变。期货按季度展期，适合采用巴拿马调整法；跨式组合在大多数交易日都会重选合约，因此必须基于收益率做调整：
#
# 1. 在非换仓日，日收益率就是所持合约自身的涨跌幅。这一点没有争议。
# 2. 在换仓日，一个直观的做法是将收益率设为零，理由是换仓属于交易行为，本身并不产生收益。
# 3. 用选定的收益率重建价格：$P_{adj,t} = P_0 \prod (1 + r_i)$。
#
# **第 2 步是错的，本节将量化这一错误的影响。** 在换仓日，你确实持有头寸：从昨日收盘到今日收盘，你一直持有昨天的合约。它的价格随市场变动，而这部分变动就是真实盈亏。将换仓日收益率置零，会在消除虚假跳变的同时抹去当天的真实收益。
#
# 换仓日正确的收益率是*实际持有*的合约的收益率：取昨天的行权价和到期日，分别用昨天和今天的价格计算。第 3 节已经用原始期权链构建了所需的查询表，因此只需查表。
#
# 下面分别计算这两种收益率，并列出差异。换仓时实际承担的买卖价差属于换仓成本，需单独处理，第 18 章将其作为交易成本建模。


# %%
def held_contract_returns(cm_series: pl.DataFrame, raw_options: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 返回逐日涨跌幅，每天均按从前一日持有至当天的实际合约计算。
    #
    # 在非换仓日，它就是序列当天列出的合约。在换仓日，取昨天的行权价和到期日，用今天收盘时原始期权链中的报价重新定价。
    """Return each day's move of the contract actually held coming into that day.

    On a non-roll day that is the same contract the series already shows. On a roll day it is
    yesterday's strike and expiration, repriced from the raw chain at today's close.
    """
    previous = cm_series.select(
        "date",
        pl.col("date").shift(1).alias("prev_date"),
        pl.col("strike").shift(1).alias("prev_strike"),
        pl.col("expiration").shift(1).alias("prev_expiration"),
        pl.col("instr_mid").shift(1).alias("prev_mid"),
    ).drop_nulls("prev_date")

    calls = raw_options.filter(pl.col("call_put") == "C").select(
        "date", "strike", "expiration", pl.col("mid_price").alias("call_now")
    )
    puts = raw_options.filter(pl.col("call_put") == "P").select(
        "date", "strike", "expiration", pl.col("mid_price").alias("put_now")
    )

    return (
        previous.join(
            calls,
            left_on=["date", "prev_strike", "prev_expiration"],
            right_on=["date", "strike", "expiration"],
            how="left",
        )
        .join(
            puts,
            left_on=["date", "prev_strike", "prev_expiration"],
            right_on=["date", "strike", "expiration"],
            how="left",
        )
        .with_columns(
            ((pl.col("call_now") + pl.col("put_now")) / pl.col("prev_mid") - 1).alias("held_ret")
        )
        .select("date", "held_ret")
    )


def build_continuous_straddle_series(cm_series: pl.DataFrame, held: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 用两种方法重建跨式组合的价格序列，以比较换仓日的不同处理方式。
    #
    # ``zeroed_daily_ret`` 将换仓日收益率设为零。``held_daily_ret`` 使用换仓前实际持有的合约在当天的收益率。在每个非换仓日，两者一致。
    """Rebuild a straddle price series two ways, so the roll-day choice can be compared.

    ``zeroed_daily_ret`` sets roll days to zero. ``held_daily_ret`` uses the return of the
    contract that was actually held into the roll. They agree on every non-roll day.
    """
    df = cm_series.join(held, on="date", how="left").with_columns(
        (pl.col("instr_mid") / pl.col("instr_mid").shift(1) - 1).alias("raw_daily_ret"),
    )

    df = df.with_columns(
        pl.when(pl.col("is_roll"))
        .then(0.0)
        .otherwise(pl.col("raw_daily_ret"))
        .alias("zeroed_daily_ret"),
        pl.when(pl.col("is_roll"))
        .then(pl.col("held_ret"))
        .otherwise(pl.col("raw_daily_ret"))
        .alias("held_daily_ret"),
    )

    start_price = cm_series["instr_mid"][0]
    for source, target in [
        ("zeroed_daily_ret", "price_zeroed"),
        ("held_daily_ret", "price_held"),
    ]:
        prices = [start_price]
        for r in df[source].fill_null(0.0).to_list()[1:]:
            prices.append(prices[-1] * (1.0 + r))
        df = df.with_columns(pl.Series(target, prices))

    return df


# %%
held = held_contract_returns(cm_straddles, raw)
adjusted = build_continuous_straddle_series(cm_straddles, held)

adj_roll = adjusted.filter(pl.col("is_roll"))
_found = adj_roll["held_ret"].drop_nulls().len()
# 显示文字：换仓日：`{adj_roll.height}` 天，共 `{adjusted.height}` 天
print(f"Roll days: {adj_roll.height} of {adjusted.height}")
# 显示文字：其中有 `{_found}` 天可在原始期权链中找到所持合约
print(f"  held contract found in the raw chain on {_found} of them")
# 显示文字：原始序列在这些日子显示的虚假收益率：`{adj_roll['raw_daily_ret'].mean():+.4f}`
print(
    f"  phantom return the raw series shows on those days: {adj_roll['raw_daily_ret'].mean():+.4f}"
)
# 显示文字：所持合约实际获得的收益率：          `{adj_roll['held_ret'].mean():+.4f}`
print(f"  return the held contract actually earned:          {adj_roll['held_ret'].mean():+.4f}")

# %% [markdown]
# 每个换仓日都能查到所持合约，因此没有理由因数据问题而舍弃当天的收益。被舍弃的收益率也不是围绕零波动的噪声：平均来看，持有至换仓时的头寸是盈利的，因此将这些日子的收益率置零不仅没有消除偏差，反而引入了偏差。
#
# 现在也可以回答第 2 节留下的问题了。按变更类型对换仓日分组后，仅行权价变更日的平均收益率接近合约不变日，这只能说明两组均值相近。构建误差要逐日计算，即序列记录的收益率减去所持合约本可获得的收益率。即使平均误差很小，个别日子的误差也可能很大。

# %%
_error_by_kind = (
    adjusted.filter(pl.col("is_roll"))
    .drop_nulls("held_ret")
    .with_columns((pl.col("raw_daily_ret") - pl.col("held_ret")).alias("construction_error"))
    .group_by("change_kind")
    .agg(
        pl.len().alias("days"),
        pl.col("construction_error").mean().alias("mean_error"),
        pl.col("construction_error").abs().mean().alias("mean_abs_error"),
        pl.col("construction_error").abs().max().alias("worst_abs_error"),
    )
    .sort("mean_abs_error", descending=True)
)
# 显示文字：逐日构建误差，即原始序列收益率减去实际所持合约的收益率：
print("Per-day construction error, raw series minus the contract actually held:")
print(_error_by_kind)

# %% [markdown]
# 只更换行权价的日子同样存在误差，平均误差达数个百分点。误差定义为原始序列收益率减去所持合约收益率，因此正负号表明各组平均偏向哪一侧：到期日变更组为正，表示原始序列高估了头寸收益；仅行权价变更组为负，表示原始序列低估了头寸收益。两类偏差方向相反，幅度都不小。
#
# 两组的平均绝对误差都大于平均误差的绝对值，这说明各天的误差并非都与所属组的平均误差同向。平均误差是正负误差抵消后的净值，而每组误差最大的那一天都相差数十个百分点。即使平均偏差碰巧不大，在提取标签的那一天，偏差仍可能很大。
#
# 因此，第 2 节中两组均值相近，并不是因为序列在那些日子正确记录了收益率。行权价变更日记录的收益率，有一部分来自并未实际持有的合约。该组均值与合约不变组均值相近，只是汇总后的巧合。比较一个量的平均值，不能证明它在每个观测日都正确；只有逐日比对才能验证，而这里的序列没有通过验证。

# %%
_zeroed_total = (1 + adjusted["zeroed_daily_ret"].fill_null(0.0)).product() - 1
_held_total = (1 + adjusted["held_daily_ret"].fill_null(0.0)).product() - 1
_short_held_total = (1 - adjusted["held_daily_ret"].fill_null(0.0)).product() - 1
# 显示文字：`{DEMO_YEAR}` 年持有跨式组合多头头寸的累计收益率：
print(f"Cumulative return of holding the straddle long over {DEMO_YEAR}:")
# 显示文字：将换仓日收益率置零：         `{_zeroed_total:+.1%}`
print(f"  zeroing roll-day returns:         {_zeroed_total:+.1%}")
# 显示文字：采用所持合约的收益率： `{_held_total:+.1%}`
print(f"  using the held contract's return: {_held_total:+.1%}")
# 显示文字：两个序列的累计收益率之差：         `{_held_total - _zeroed_total:+.1%}`
print(f"  the two series differ by:         {_held_total - _zeroed_total:+.1%}")
# 显示文字：在 `{DEMO_YEAR}` 年的相同日期，卖出并持有相同合约的空头头寸：
print(f"Same contracts, same days, held over {DEMO_YEAR}, sold rather than bought:")
# 显示文字：空头序列，每日按账户权益重设名义头寸： `{_short_held_total:+.1%}`
print(f"  short series, notional reset against equity each day: {_short_held_total:+.1%}")
# 显示文字：直接将多头累计收益率取反所得的结果：  `{-_held_total:+.1%}`
print(f"  what negating the long cumulative return would say:  {-_held_total:+.1%}")

# %% [markdown]
# 这里的空头累计收益率，是将每天所持合约的收益率逐日取反，再在同一年内按复利累积得到的。它反映的是每天按账户权益重设名义头寸时的盈亏。必须说明这一仓位口径，因为它决定了计算结果。
#
# 在*这一*口径下，空头收益率并不等于多头收益率的相反数。输出的两个数值表明差别有多大：多空双方全年都亏损，因此简单翻转符号，不仅数值大小有误，连盈亏方向也会弄错。两个序列每天各自按自身权益重设风险敞口，分别再平衡的两条路径不会始终互为镜像。
#
# 换一种仓位口径就会得到不同的答案，其中有一种恰好等于取反的结果：每天持有相同合约，数量相同、方向相反，始终不再平衡，则扣除成本前的美元盈亏恰好互为相反数。若初始资本也相同，空头收益率便是多头收益率的相反数。这里并不是说取反通常都是错的，而是说，只有明确仓位规模的确定方式，空头累计收益率才有定义。直接将复利累积后的多头收益率取反，就默默假定了一种特定的仓位口径，而上面的序列并未采用这种口径。
#
# 使用相同的合约、日期和价格，仅仅一年，两种换仓口径算出的累计收益率就相差数十个百分点。唯一的区别是如何处理换仓日。对于一个专门用于回测的序列，这意味着评估同一策略会得到两个实质上不同的答案。
#
# 将收益率置零看上去更保守，却并不更稳妥。由于大多数日子都会换仓，这种做法抹去了大部分样本日的真实收益。被抹去的收益率平均值并不为零，因此在多数观测日反复做这样的扣减，会造成方向性的偏差，无法像噪声那样相互抵消。在本例中，它使跨式组合的表现看起来比实际更差。
#
# 值得指出这种错误的一般形式，因为它并非跨式组合所独有。换仓日同时发生了两件事：交易工具变了，市场价格也变了。抹去当天收益的调整会将两者一并抹去。期货尚能容忍这种粗略做法，因为按季度展期每年只涉及四天，而这里涉及大多数交易日。

# %%
# 绘图比较原始价格序列与调整后的价格序列
fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    subplot_titles=[
        "Constant-maturity straddle mid",
        "Reconstructed continuous price, two roll conventions",
    ],
    vertical_spacing=0.08,
)

fig.add_trace(
    go.Scatter(
        x=adjusted["date"].to_list(),
        y=adjusted["instr_mid"].to_list(),
        mode="lines",
        name="Raw",
        line=dict(color=COLORS["negative"], width=1.5),
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=adjusted["date"].to_list(),
        y=adjusted["price_zeroed"].to_list(),
        mode="lines",
        name="Roll days zeroed",
        line=dict(color=COLORS["amber"], width=1.5, dash="dot"),
    ),
    row=2,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=adjusted["date"].to_list(),
        y=adjusted["price_held"].to_list(),
        mode="lines",
        name="Held contract's return",
        line=dict(color=COLORS["blue"], width=1.5),
    ),
    row=2,
    col=1,
)

# 显示文字：跨式组合中间价 ($)
fig.update_yaxes(title_text="Straddle Mid ($)", row=1, col=1)
# 显示文字：重建价格 ($)
fig.update_yaxes(title_text="Reconstructed price ($)", row=2, col=1)
# 显示文字：`{DEMO_SYMBOL}` 跨式组合：所选组合的价格与两种重建结果
fig.update_layout(
    height=560,
    title=f"{DEMO_SYMBOL} straddle: selected price and two reconstructions",
    legend=dict(orientation="h", yanchor="bottom", y=-0.16, x=0),
)
# 显示文字：上下两个子图共用日期轴。上图显示所选跨式组合的中间价，走势反复呈锯齿状。下图显示两条重建的价格序列，两者起点相同，随后在年内逐渐分离。将换仓日收益率置零的序列比按所持合约收益率重建的序列跌得更深，两者之间的差距持续扩大。
show_plotly_with_alt(
    fig,
    "Two stacked panels sharing a date axis. The upper panel shows the selected straddle's mid price with its repeated sawtooth. The lower panel shows two reconstructed price series that start together and separate steadily through the year, the roll-zeroed one falling further than the one built from the held contract's returns, with the gap widening throughout.",
)

# %% [markdown]
# 两种重建方法都消除了锯齿形走势，达到了调整的目的。由于它们在大多数日子采用的收益率不同，两条序列在年内逐渐分离。将换仓日收益率置零的序列位于下方，两者之间的差距单调扩大：每逢换仓日，就又有一天的收益率被抹去。
#
# 回测应当使用按所持合约收益率构建的序列。换仓成本，即切换合约时实际承担的买卖价差，应单独扣除，按第 18 章的方法计入交易成本，而不应纳入价格序列。
#
# 对于**标签**，这两种重建方法都不合适。标签应当是一笔实际可以开仓并持有的交易的收益率，也就是第 3 节用同一合约计算的持有期收益率。

# %% [markdown]
# <a id="5-summary-three-approaches-compared"></a>
#
# ## 5. 小结：三种方法的比较
#
# | 方法 | 构造方式 | 适用场景 |
# |----------|-----------|--------------|
# | 朴素法（拼接） | 对固定期限序列应用 `shift(-h)` | 无。会污染标签 |
# | 同一合约法 | 查询建仓合约在 h 天后的价格 | 构造标签，反映每笔交易的盈亏 |
# | 连续序列（采用所持合约收益率） | 换仓日采用所持合约的收益率 | 回测中的逐日盯市 |
# | 连续序列（换仓日收益率置零） | 换仓日收益率取零 | 无。会抹去真实盈亏 |
#
# 四种方法中有三种需要原始期权链。只有将换仓日收益率置零的方法可以省去这一步，这也是它唯一的吸引力。对于每季度重选合约的序列，这种简化尚有道理。对于大多数交易日都重选合约的序列，这样做会抹去样本期的大部分收益。上一节已实际测算了这一损失。

# %% [markdown]
# 最后一张表并列比较了各构造方法在相同日期区间内得出的前瞻收益率。

# %%
adjusted = adjusted.with_columns(
    pl.col("instr_mid").shift(-HOLDING_PERIOD).alias("raw_exit"),
).with_columns(
    ((pl.col("raw_exit") - pl.col("instr_mid")) / pl.col("instr_mid")).alias("naive_fwd_ret"),
)

# 根据调整后的连续序列计算收益率
adjusted = adjusted.with_columns(
    pl.col("price_held").shift(-HOLDING_PERIOD).alias("adj_exit"),
).with_columns(
    ((pl.col("adj_exit") - pl.col("price_held")) / pl.col("price_held")).alias("cont_fwd_ret"),
)

# 与同一合约的持有期收益率合并
comparison_all = (
    adjusted.select([pl.col("date").alias("entry_date"), "naive_fwd_ret", "cont_fwd_ret"])
    .join(
        same_contract.select(["entry_date", "same_contract_ret"]),
        on="entry_date",
        how="left",
    )
    .drop_nulls()
)

# 显示文字：配对观测数：`{len(comparison_all):,}`
print(f"Paired observations: {len(comparison_all):,}")

three_way = pl.DataFrame(
    {
        "metric": ["mean", "std", "corr_with_same_contract"],
        "naive": [
            comparison_all["naive_fwd_ret"].mean(),
            comparison_all["naive_fwd_ret"].std(),
            comparison_all.select(pl.corr("naive_fwd_ret", "same_contract_ret")).item(),
        ],
        "continuous": [
            comparison_all["cont_fwd_ret"].mean(),
            comparison_all["cont_fwd_ret"].std(),
            comparison_all.select(pl.corr("cont_fwd_ret", "same_contract_ret")).item(),
        ],
        "same_contract": [
            comparison_all["same_contract_ret"].mean(),
            comparison_all["same_contract_ret"].std(),
            1.0,
        ],
    }
)
three_way

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **固定期限序列本身不是一种交易工具。** 选择规则每天独立选出最接近目标的跨式组合，因此一年中大多数交易日所选的合约都与前一天不同。每次切换都会重置时间价值，使序列中出现实际头寸从未经历的价格跳变。
#
# 2. **换仓造成的偏差具有系统性，而且幅度很大。** 换仓日与非换仓日的平均收益率符号相反，两个均值均已在上文输出，此处不再列出。期货中与之类似的是展期收益，但按季度换仓的期货每年只有四个这样的交易日，而在本序列中，这样的交易日占了大多数，原本只需校正的成分成了信号的主体。按合约的哪些要素发生变化来划分换仓日很有意义，但不宜过度解读：仅行权价变化的交易日与合约未变的交易日平均收益率接近，但对照实际所持合约的收益率，前一组的逐日构造误差平均达数个百分点，而且与到期日发生变化时的误差方向相反。两个均值接近，并不能说明各个观测值是否正确。
#
# 3. **空头头寸的累计收益率并不等于多头累计收益率的相反数。** 在持仓数量固定的单个期间内，两者确实互为相反数，因此本笔记本按一种口径输出结果，并说明另一种口径。复利会打破这种对称性：在示例年份，多头序列和每日重设头寸规模的空头序列累计收益率均为负，因此直接将多头累计收益率变号来推算卖方的结果，不仅数值有误，连盈亏方向也反了。
#
# 4. **构造误差需要逐日衡量。** 序列记录的收益率与实际所持合约收益率之差，就是传入标签或回测的误差。第 5 节逐日测量了这个差值，而没有根据各组均值推断它。
#
# 5. **同一合约的持有期收益率才是正确的标签。** 在 h 天后的原始期权链中查询建仓合约的价格，即可算出一笔实际可以执行的交易的盈亏。该收益率与朴素拼接收益率的相关性很低，以至于用朴素序列构造的标签主要记录的是合约选择规则的结果。
#
# 6. **将换仓日收益率置零会抹去真实盈亏。** 换仓日当天，你仍持有前一天的合约，而它的价格发生了变化。这一变动带来的是收益，并非交易本身。本例的每个换仓日都能从原始期权链中查到所持合约的价格。即使用完全相同的价格，两种重构方法得出的累计收益率仅一年就相差数十个百分点。被舍弃的收益率平均不为零，因此这种误差具有方向性，并在样本中的大多数交易日按复利累积。连续序列应采用所持合约的收益率。
#
# 7. **换仓成本属于交易成本，不属于收益。** 切换合约时因跨越买卖价差而实际付出的成本属于执行成本，在第 18 章中单独核算，不计入价格序列。这正是调整换仓日收益率的目的，不能因此抹去当天的收益。
#
# <a id="next"></a>
#
# ## 下一步
#
# 标普 500 期权案例研究（[`02_labels`](../case_studies/sp500_options/02_labels.ipynb)）采用第 3 节的同一合约法，从原始期权链中取价，为整个标的范围内的多年样本构造标签。这套流程用于生成标签，不做回测，因此没有连续盯市序列，也不需要这样的序列。
