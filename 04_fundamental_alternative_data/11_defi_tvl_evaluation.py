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
# <a id="alternative-data-evaluation-defi-tvl-case-study"></a>
#
# # 另类数据评估：DeFi 总锁仓价值案例
#
# **第 4 章：基本面数据与另类数据**
# **Docker 镜像**：`ml4t`
# **对应小节**：第 4.4 节（认识另类数据）
#
# <a id="purpose"></a>
#
# ## 目的
#
# 数据供应商的推介通常如出一辙：别人没有这条序列，而这份回测显示它有效。决定是否购买它，或是否花两周时间接入这样一条免费序列，却是另一项工作。前一本笔记本做了其中一部分，本篇完成整个评估。
#
# 数据集进入研究流程前要回答四个不能相互替代的问题。它能预测什么吗？数据本身可靠吗？使用是否合法，是否含有重大非公开信息？带来的价值是否足以抵偿持续使用的成本？第一和第四项以量化衡量，第二项在测量后还需判断，第三项是**硬性门槛**，一旦不满足，无论其他三项表现如何都应阻止接入。
#
# 评估对象是 DeFi Llama 免费提供的总锁仓价值序列。因此商业上的取舍主要是工程时间，无须考虑授权费。这使问题更加清楚：不能用已付出的数据价格替研究结果辩护。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 学完本笔记本，你将能够：
#
# - 将另类数据评估拆成四个问题，并指出哪些可以单独否决项目。
# - 在多种信号定义与预测期限下衡量信号和前瞻收益的关系，在所有统计量中计入窗口重叠的影响。
# - 理解从多项结果中挑出最强关系会怎样影响显著性，同时披露一共测了多少项。
# - 衡量关系随时间的稳定程度，避免只报告一个全样本数字。
# - 审计缺日、空值和不合理变动，区分数据缺陷与行业起步阶段特有的现象。
# - 解释为什么缺少历史版本本身就能否决回测，无论其他审计结果如何。
# - 在给定基金规模和配置比例下，计算信号至少要取得多少毛收益才能抵偿使用成本。
#
# <a id="prerequisites"></a>
#
# ## 先修知识
#
# 两个数据来源均免费，由同一下载器缓存至本地：
#
# ```bash
# python data/crypto/onchain/download.py
# ```
#
# <a id="cross-references"></a>
#
# ## 相关资料
#
# - **数据来源**：[`09_onchain_fundamentals`](09_onchain_fundamentals.ipynb) 介绍 TVL 序列
# - **相关示例**：[`07_macro_data_alignment`](07_macro_data_alignment.ipynb) 用提供历史版本的序列实测修订幅度
#
# <a id="the-four-questions"></a>
#
# ## 四个问题
#
# | 问题 | 如何回答 | 能否单独否决？ |
# |----------|-----------------|--------------------------|
# | **信号** | 它与前瞻收益是否相关？关系能否经受时间考验？ | 否。信号弱可降低优先级 |
# | **数据** | 检查覆盖、缺口、编制方法，及能否还原当时看到的历史 | 能，若最后一项不成立 |
# | **法律** | 如何获取数据？是否属于重大非公开信息？许可证允许哪些用途？ | 能 |
# | **商业** | 将维持数据源的成本与信号实际影响的资本比较 | 否。它决定信号需要跨过的收益门槛 |

# %%
# 中文说明
# 另类数据评估：以 DeFi TVL 为例，用真实数据源考察四个评估维度。
"""Alternative Data Evaluation: DeFi TVL Case Study - measure four evaluation dimensions on a real alt-data feed."""

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import polars as pl
import statsmodels.api as sm

from data import load_coingecko_ohlcv, load_defillama_chain_tvl
from utils.style import COLORS, show_plotly_with_alt

# %% [markdown]
# 下列设置分三组。信号定义和预测期限决定测量的关系总数，多重比较的讨论取决于这个数字。审计阈值规定怎样的变动不合理，以及早期历史到哪里结束。成本假设用于计算盈亏平衡点，尤其值得替换成读者自己的情况。

# %% tags=["parameters"]
HORIZONS = [7, 14, 30, 60]  # 前瞻收益期限，以天计
ZSCORE_DAYS = 90  # 将 TVL 水平标准化的参照窗口
ROLLING_WINDOW = 180  # 衡量关系稳定性的窗口
MODERN_ERA_START = "2020-01-01"  # 从哪天起，审计不再将历史视为行业启动阶段
EXTREME_DAILY_MOVE = 0.20  # 单日变动超过该值就标记检查
INTEGRATION_HOURS = 40  # 将数据源接入流程所需的一次性工程工时
MAINTENANCE_HOURS = 20  # 维持运行所需的年度工时
HOURLY_RATE = 150  # 工程师每小时的全成本，单位为美元
DATA_FEES = 0  # DeFi Llama 免费提供该序列
ALLOCATION_SHARE = 0.10  # 该信号影响的资金占基金资本的比例
TARGET_RETURN_ON_COST = 3.0  # 研究预算期望取得的成本回报倍数

# %% [markdown]
# <a id="1-the-data-under-evaluation"></a>
#
# ## 1. 评估对象
#
# 两个序列分别是接受评估的 TVL 历史，以及拟据此交易的以太币价格。

# %%
tvl = (
    load_defillama_chain_tvl("total").sort("timestamp").with_columns(tvl_bn=pl.col("tvl_usd") / 1e9)
)
# CoinGecko 免费层会在当日日线后追加实时快照，因此最后一个日期可能出现两行，保留较晚的那一行。
eth = (
    load_coingecko_ohlcv("ethereum")
    .select("timestamp", pl.col("price_usd").alias("eth_price"))
    .group_by("timestamp")
    .agg(pl.col("eth_price").last())
    .sort("timestamp")
)
panel = tvl.join(eth, on="timestamp", how="inner").sort("timestamp")

# 显示文字：TVL 历史：`{len(tvl):,}` 天，`{tvl['timestamp'].min()}` 至 `{tvl['timestamp'].max()}`
print(f"TVL history: {len(tvl):,} days, {tvl['timestamp'].min()} to {tvl['timestamp'].max()}")
# 显示文字：价格历史：`{len(eth):,}` 天，`{eth['timestamp'].min()}` 至 `{eth['timestamp'].max()}`
print(f"Price history: {len(eth):,} days, {eth['timestamp'].min()} to {eth['timestamp'].max()}")
# 显示文字：连接后的覆盖期：`{len(panel):,}` 天，`{panel['timestamp'].min()}` 至 `{panel['timestamp'].max()}`
print(f"Joined: {len(panel):,} days, {panel['timestamp'].min()} to {panel['timestamp'].max()}")

# %% [markdown]
# <a id="2-signal-does-it-relate-to-forward-returns"></a>
#
# ## 2. 信号：与前瞻收益有关吗？
#
# 以三种方法把水平值转换为信号，每个信号检验四个期限，合计十二种关系。应记住这个数字：即便什么都没有，从十二个观测到的相关系数中挑最大的，也往往大于只测一次的结果。
#
# 用各窗口两端的价格计算前瞻收益。相邻窗口除一天以外都重叠，因此下方每项统计都采用 Newey-West 标准误，滞后阶数取相应期限减一。

# %%
SIGNALS = {
    "growth_7d": pl.col("tvl_bn").pct_change(7),
    "growth_30d": pl.col("tvl_bn").pct_change(30),
    f"zscore_{ZSCORE_DAYS}d": (pl.col("tvl_bn") - pl.col("tvl_bn").rolling_mean(ZSCORE_DAYS))
    / pl.col("tvl_bn").rolling_std(ZSCORE_DAYS),
}
FORWARD = {f"fwd_{h}d": pl.col("eth_price").shift(-h) / pl.col("eth_price") - 1 for h in HORIZONS}
measured = panel.with_columns(**SIGNALS).with_columns(**FORWARD)
measured.select("timestamp", *SIGNALS, *FORWARD).tail(3)


# %%
def relationship(frame: pl.DataFrame, signal: str, forward: str, horizon: int) -> dict:
    # 中文说明
    # 计算 `signal` 与 `forward` 的相关系数，以及考虑窗口重叠后的 t 统计量。
    """Correlation of `signal` with `forward`, and a t-statistic that prices in the overlap."""
    pair = frame.select(signal, forward).drop_nulls()
    x, y = pair[signal].to_numpy(), pair[forward].to_numpy()
    fit = sm.OLS(y, sm.add_constant(x)).fit(cov_type="HAC", cov_kwds={"maxlags": horizon - 1})
    return {
        "signal": signal,
        "horizon_days": horizon,
        "observations": len(pair),
        "independent_windows": round(len(pair) / horizon, 1),
        "correlation": float(np.corrcoef(x, y)[0, 1]),
        "t_statistic": float(fit.tvalues[1]),
    }


relationships = pl.DataFrame(
    [
        relationship(measured, signal, f"fwd_{horizon}d", horizon)
        for signal in SIGNALS
        for horizon in HORIZONS
    ]
)
relationships.sort(pl.col("correlation").abs(), descending=True)

# %% [markdown]
# 表格要将相关系数与 t 统计量并排看。推介材料往往会首先展示最大的相关系数，而对应的 t 统计量恰好说明为什么不应据此下结论。

# %%
grid = relationships.pivot(on="horizon_days", index="signal", values="t_statistic")
signals_order = list(SIGNALS)
fig = go.Figure(
    go.Heatmap(
        z=[grid.filter(pl.col("signal") == s).drop("signal").row(0) for s in signals_order],
        x=[f"{h} days" for h in HORIZONS],
        y=signals_order,
        colorscale=[[0.0, COLORS["negative"]], [0.5, COLORS["silver"]], [1.0, COLORS["positive"]]],
        zmid=0,
        zmin=-2,
        zmax=2,
        text=[
            [f"{v:.2f}" for v in grid.filter(pl.col("signal") == s).drop("signal").row(0)]
            for s in signals_order
        ],
        texttemplate="%{text}",
        textfont={"size": 14},
        colorbar=dict(title="t"),
    )
)
# 显示文字：没有一个信号与期限配对的 t 统计量达到二
# 显示文字：前瞻收益期限
# 显示文字：信号
fig.update_layout(
    title="No signal and horizon pair reaches a t-statistic of two",
    xaxis_title="Forward return horizon",
    yaxis_title="Signal",
    height=340,
)
# 显示文字：热力图展示三种 TVL 信号与四种前瞻收益期限组合的 t 统计量，均已校正窗口重叠。发散色阶两端为正负二，所有单元格的值都离界线较远，颜色都较浅。
show_plotly_with_alt(
    fig,
    "Heatmap of overlap-corrected t-statistics for three TVL signals against four forward-return "
    "horizons, on a diverging scale bounded at plus and minus two. Every cell sits well inside "
    "the bounds and the colours are pale throughout.",
)

# %% [markdown]
# 色标固定在通常作为门槛的正负二，若某个单元格触及门槛就会显示饱和色，实际没有一个。网格中每组关系与其自身的不确定性相比都很小，这还未考虑一共检验了十二组。即使在零假设下抽取十二次，绝对值最大的 t 统计量通常也会超过这里的最高值。
#
# <a id="stability"></a>
#
# ### 稳定性
#
# 全样本相关系数只是一个数字，无法看出它怎样形成。让窗口沿样本滚动，才能看出关系是否持续存在，还是由某一次事件驱动。

# %%
stability_signal, stability_horizon = "growth_30d", 30
rolling = measured.select("timestamp", stability_signal, f"fwd_{stability_horizon}d").drop_nulls()
rolling_correlations = [
    rolling.slice(i - ROLLING_WINDOW, ROLLING_WINDOW)
    .select(pl.corr(stability_signal, f"fwd_{stability_horizon}d"))
    .item()
    for i in range(ROLLING_WINDOW, len(rolling))
]
rolling_ic = pl.DataFrame(
    {
        "timestamp": rolling["timestamp"][ROLLING_WINDOW:],
        "rolling_correlation": rolling_correlations,
    }
).drop_nulls()

# 显示文字：窗口：共 `{len(rolling_ic):,}` 个，每个 `{ROLLING_WINDOW}` 天
print(f"Windows: {len(rolling_ic):,} of {ROLLING_WINDOW} days each")
# 显示文字：均值：`{rolling_ic['rolling_correlation'].mean():+.3f}`
print(f"Mean: {rolling_ic['rolling_correlation'].mean():+.3f}")
# 显示文字：范围：`{rolling_ic['rolling_correlation'].min():+.3f}` 至 `{rolling_ic['rolling_correlation'].max():+.3f}`
print(
    f"Range: {rolling_ic['rolling_correlation'].min():+.3f} to {rolling_ic['rolling_correlation'].max():+.3f}"
)
# 显示文字：相关系数为正的窗口占比：`{(rolling_ic['rolling_correlation'] > 0).mean():.0%}`
print(
    f"Share of windows with a positive correlation: {(rolling_ic['rolling_correlation'] > 0).mean():.0%}"
)

# %%
fig = px.area(
    rolling_ic.to_pandas(),
    x="timestamp",
    y="rolling_correlation",
    title="The relationship changes sign inside the one year of data available",
    labels={
        "timestamp": "Window ending",
        "rolling_correlation": f"Correlation over the trailing {ROLLING_WINDOW} days",
    },
    color_discrete_sequence=[COLORS["slate"]],
)
fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"])
fig.update_layout(height=380)
# 显示文字：填充折线图展示三十日 TVL 增长率与以太币三十日前瞻收益之间的滚动相关系数。曲线穿过零线，在两侧都停留过一段时间。
show_plotly_with_alt(
    fig,
    "Filled line chart of the rolling correlation between thirty-day TVL growth and the "
    "thirty-day forward ether return. The line crosses zero and spends time on both sides of it.",
)

# %% [markdown]
# 滚动窗口彼此高度重叠，程度与前瞻收益窗口相当，因此这幅图只能描述样本中的关系，不能充当统计检验。图中所见已足以说明：一种关系在短短一年的数据里就改变了符号，其存在尚未得到证实。样本太短，无法区分关系不稳定与根本不存在关系这两种情形。
#
# **对信号的结论是尚未证实，不能判定它已经失效。** 原因在于样本：用一年日频数据考察一个月的前瞻收益，大约只有十个独立窗口。要改变这一判断，需要更长的价格历史，更巧妙的信号设计解决不了样本不足的问题。

# %% [markdown]
# <a id="3-data-is-the-series-itself-sound"></a>
#
# ## 3. 数据：序列本身可靠吗？
#
# 四项低成本检查即可起步：历史有多长，有没有缺失日期，有没有缺值，以及是否有大得不合常理的单日变动。

# %%
gaps = tvl.with_columns(
    gap_days=(pl.col("timestamp") - pl.col("timestamp").shift(1)).dt.total_days()
)
moves = tvl.with_columns(daily_change=pl.col("tvl_bn").pct_change())
modern = moves.filter(pl.col("timestamp") >= pl.lit(MODERN_ERA_START).str.to_date())

audit = pl.DataFrame(
    {
        "check": [
            "history in years",
            "days absent from the history",
            "missing values",
            f"daily moves above {EXTREME_DAILY_MOVE:.0%}, whole history",
            f"daily moves above {EXTREME_DAILY_MOVE:.0%}, since {MODERN_ERA_START}",
        ],
        "result": [
            f"{(tvl['timestamp'].max() - tvl['timestamp'].min()).days / 365.25:.1f}",
            str(
                int(
                    gaps.select(
                        (pl.col("gap_days") - 1).filter(pl.col("gap_days") > 1).sum()
                    ).item()
                    or 0
                )
            ),
            str(tvl["tvl_usd"].null_count()),
            str(int((moves["daily_change"].abs() > EXTREME_DAILY_MOVE).sum())),
            str(int((modern["daily_change"].abs() > EXTREME_DAILY_MOVE).sum())),
        ],
    }
)
audit

# %% [markdown]
# 两个异常变动计数其实是对两个不同窗口做相同检查，二者的差距才是发现。几乎所有看似不合理的日变动都集中在 TVL 仅数百万美元的早期，当时一个新协议上线就足以让总量变动一半。
#
# 按**日期**筛去那些早期年份。看似等价的水平阈值其实不同：从高峰回落时，序列还能再次经过较低水平，按数值过滤会删去后来回撤中途的日期。原本连续的序列因此有了洞，缺口审计会把筛选造成的问题误报为数据自身的缺陷。

# %%
# 显示文字：不合理的日变动几乎全在行业启动期出现
fig = px.scatter(
    moves.drop_nulls("daily_change").to_pandas(),
    x="timestamp",
    y="daily_change",
    title="Implausible daily moves belong to the launch years, not to the series",
    labels={"timestamp": "Date", "daily_change": "One-day change in total value locked"},
    color_discrete_sequence=[COLORS["blue"]],
    opacity=0.5,
)
for level in (EXTREME_DAILY_MOVE, -EXTREME_DAILY_MOVE):
    fig.add_hline(y=level, line_dash="dot", line_color=COLORS["negative"])
fig.add_vline(x=MODERN_ERA_START, line_dash="dash", line_color=COLORS["neutral"])
fig.update_layout(height=400, yaxis_tickformat=".0%")
# 显示文字：散点图按日期展示 TVL 的每一次单日变化，用点线标出正负百分之二十，另以竖向虚线标出 2020 年初。越界的点几乎全部聚集在竖线左侧。
show_plotly_with_alt(
    fig,
    "Scatter of every one-day change in total value locked against date, with dotted rules at "
    "plus and minus twenty percent and a dashed vertical rule at the start of 2020. Points "
    "outside the rules cluster almost entirely to the left of the vertical.",
)

# %% [markdown]
# <a id="the-hard-gate-no-vintages"></a>
#
# ### 硬性门槛：没有历史版本
#
# 上述检查全部通过，但仍有一件未纳入这些检查的事情决定这道门槛能否通过。
#
# DeFi Llama 按其**当前掌握的信息**提供序列。新增协议时会连同其往年历史一起回填；若修正某项存入代币的价格来源，使用过该代币的所有历史日期都会重算。因此序列会被重述，API 却不支持回查它在某个历史日期当时显示的数值。
#
# 用它回测，读到的是今天对 2021 年的认识，包含 2021 年当时根本无人跟踪的协议。早期版本没有保存在可用档案中，因此也无法测量差距有多大。前面的笔记本能测出国债收益率的修订，是因为有历史版本库；这里同样的问题没有答案。
#
# 因此这是一项可以直接否决回测的条件。按重述历史计算出的信号，无法证实当时就能算出来；再强的统计表现也无法弥补。解决办法是从现在起每日保存快照，约一年后开始形成可用的历史，或将研究结论严格限定在开始保存快照以后的时期内。

# %% [markdown]
# <a id="4-legal-how-the-data-was-obtained-and-what-it-is"></a>
#
# ## 4. 法律：数据从哪来，它是什么性质？
#
# 这是定性的硬性门槛，任一项不能通过都可否决其他结果。对四项输入逐项记录事实，不做打分。

# %%
legal_review = pl.DataFrame(
    {
        "question": [
            "How was the data obtained?",
            "Could it be material non-public information?",
            "What does the licence permit?",
            "What jurisdictional issues attach?",
        ],
        "finding": [
            "Aggregated from public blockchain state, readable by anyone running a node.",
            "No. On-chain balances are public the moment they are written; the aggregation adds "
            "convenience, not access.",
            "Free access with attribution requested and published rate limits; no redistribution "
            "of the raw feed as a product.",
            "Crypto regulation differs by jurisdiction, and an institution's compliance review "
            "attaches to the smart-contract exposure a strategy would take, not to the data.",
        ],
    }
)
legal_review

# %% [markdown]
# 第二行指出了关键区别，这一区别也适用于其他数据集。判别一项重大信息的非公开性质，获取难度并非依据，关键在于提供者无权披露。停车场的卫星图像和从公开网页抓取的内容都很难取得，但两者都是公开信息。对某家公司负有义务的人从该公司内部系统汇集的数据，无论取得成本多低，都属于非公开信息。

# %% [markdown]
# <a id="5-commercial-what-carrying-it-costs"></a>
#
# ## 5. 商业：维护数据源的成本
#
# 数据免费，使用却有成本。有人要构建加载器，数据结构变化时还要有人维护，受信号影响的资本也本可参考别的信息。应问的是信号要带来多少毛收益，才能赚回成本的规定倍数。


# %%
def break_even_alpha(aum: float) -> dict:
    # 中文说明
    # 设置两道门槛：刚好覆盖成本的收益率，以及收回规定成本倍数的收益率。
    """Two bars: the return that covers the cost, and the one that returns a multiple of it."""
    annual_cost = DATA_FEES + (INTEGRATION_HOURS + MAINTENANCE_HOURS) * HOURLY_RATE
    capital = aum * ALLOCATION_SHARE
    cost_recovery = annual_cost / capital * 10_000
    return {
        "aum_usd": int(aum),
        "annual_cost_usd": int(annual_cost),
        "capital_informed_usd": int(capital),
        "cost_recovery_bps": round(cost_recovery, 1),
        "target_bps": round(cost_recovery * TARGET_RETURN_ON_COST, 1),
    }


costs = pl.DataFrame([break_even_alpha(aum) for aum in (10e6, 50e6, 500e6, 5e9)])
costs

# %% [markdown]
# 两列是两道不同门槛，都应保留。**成本回收**是信号只够付清自身成本的收益率。**目标收益**将这一数值乘上研究预算期望的回报倍数。后者衡量项目是否值得启动，前者只够判断是否值得继续维持。
#
# 工程成本不随基金规模变化，因此两道收益门槛都会随资本增加而降低。这是许多另类数据决策的共同特征，也解释了为什么同一数据源在一家机构值得买，在另一家却不值得。除信号是否真实，还要看信号的强度对其所影响的资本是否足够。
#
# 本例将初次集成工时计入第一年，第二年因而较便宜。表中没有计入研究人员时间的机会成本，而它通常才是较大的一项，无法仅靠表格给出。

# %% [markdown]
# <a id="6-the-four-answers-together"></a>
#
# ## 6. 合并四项评估结果
#
# 把问题分开，是因为最后应按规则组合，不能用简单算术平均。若用加权总分，强信号就可能抵消没有通过的硬性门槛，这恰好是该框架要避免的错误。

# %%
verdict = pl.DataFrame(
    {
        "question": ["Signal", "Data", "Legal", "Commercial"],
        "what was measured": [
            f"{len(relationships)} signal-horizon pairs; largest |t| "
            f"{relationships['t_statistic'].abs().max():.2f}; rolling correlation changes sign",
            f"{(tvl['timestamp'].max() - tvl['timestamp'].min()).days / 365.25:.1f} years, no "
            f"missing days, no missing values, {int((modern['daily_change'].abs() > EXTREME_DAILY_MOVE).sum())} "
            f"implausible move since {MODERN_ERA_START}",
            "Public on-chain state; no material non-public information; attribution requested",
            f"${(INTEGRATION_HOURS + MAINTENANCE_HOURS) * HOURLY_RATE:,} a year in engineering, "
            f"no data fees; cost recovery from "
            f"{costs['cost_recovery_bps'].min():.1f} to {costs['cost_recovery_bps'].max():.1f} bps",
        ],
        "outcome": [
            "Unproven on this sample",
            "Blocked: no vintages",
            "Clear",
            "Affordable above mid size",
        ],
        "hard gate": [False, True, True, False],
    }
)
verdict

# %% [markdown]
# 只看第二行就足以决定下一步。数据干净、许可宽松、成本也低，但在历史被重述且没有旧版本可查的情况下，这些优点都不能弥补缺口。能改变结论的行动是立即开始每日保存快照，待一年后积累了足以检验、又符合历史信息时点的记录，再回来评估信号。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. 分开评估各个问题，并区分硬性门槛和可评分的项目。综合得分会让强信号盖过法律问题或无法重建的历史，这种算法会导向本框架正要避免的决定。
# 2. 报告一共测了多少关系。无论有无信号，十二个信号期限组合总有相关性最大的一组。只报最大值而隐藏检验次数，就会把一次筛查看似变成研究发现。
# 3. 每一项统计量均须考虑重叠。按日采样的前瞻收益与相邻窗口只有一天不同，无论是初筛表格还是正式检验，均可采用相同的 Newey-West 协方差校正。
# 4. 在可用样本内改变符号的关系，尚不能认定存在。应把滚动结果与全样本数字一起报告。短样本意味着证据不足，不能据此宣布已推翻假设。
# 5. 排除不适用的早期历史时按日期过滤。水平阈值会在序列见顶回落、再次经过低位时误删回撤中途的日期，造成日后被审计误认为源数据缺陷的缺口。
# 6. 再干净的重述序列，只要缺少历史版本，也不能支撑符合当时时点的回测。现在启用快照成本低，但要到以后才见成效。在此之前应等待，不能仅靠「谨慎使用」就推进回测。
# 7. 区分刚够覆盖成本的收益率，与预算对所资助项目要求的收益率。两者都随受信号影响的资本增加而降低。因此同一数据集在不同公司可能有不同的购买价值，判断时不能只问信号是否真实。
