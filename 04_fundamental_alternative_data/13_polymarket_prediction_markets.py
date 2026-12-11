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
# <a id="polymarket-prediction-markets-crypto-settled-event-contracts"></a>
#
# # Polymarket 预测市场：以加密资产结算的事件合约
#
# **第 4 章：基本面数据与另类数据**
# **Docker 镜像**：`ml4t`
# **对应小节**：第 4.4 节（认识另类数据）
#
# <a id="purpose"></a>
#
# ## 目的
#
# 上一本笔记本读取了受监管的预测市场的数据，本篇考察另一类市场。Polymarket 在 Polygon 区块链上运行，以美元稳定币代替美元结算，不设持仓限额，并按用户提议挂牌合约。据报道，它的成交量远高于受监管的交易场所。第 5 部分将解释为什么这份数据无法证实这一说法。Polymarket 不向美国人士开放。
#
# 这两个场所值得放在一起研究。从交易场所而非供应商取得另类数据时，两者之间的差异正是选择数据来源时要考虑的问题：哪些人获准参与交易，决定由谁定价；场所挂牌哪些合约，决定其数据能回答哪些问题。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 学完本笔记本，你将能够：
#
# - 说明受监管与不受监管的预测市场有哪些结构差异，并区分哪些差异会影响数据，哪些只影响交易。
# - 在开始计算前，查明一份快照实际包含多少个市场、多少根价格柱和多少个日期。
# - 在两个场所识别门槛阶梯，并检查阶梯必须满足的单调性。
# - 解释为什么两个场所的成交量字段不能直接比较，以及可以改为比较什么。
# - 在两个场所构建相同的概率特征，并结合样本量解读这些特征。
#
# <a id="prerequisites"></a>
#
# ## 先修知识
#
# ```bash
# python data/prediction_markets/download.py
# ```
#
# <a id="cross-references"></a>
#
# ## 相关资料
#
# - **上游来源**：`data/prediction_markets/download.py`
# - **相关示例**：[`12_kalshi_prediction_markets`](12_kalshi_prediction_markets.ipynb)（受 CFTC 监管的交易场所）

# %%
# 中文说明
# Polymarket 预测市场：比较加密资产结算的事件合约与 Kalshi 合约，为机器学习构建特征。
"""Polymarket Prediction Markets - compare crypto-based event contracts with Kalshi for ML feature engineering."""

import plotly.express as px
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from data.prediction_markets.loader import load_kalshi, load_polymarket
from utils.paths import get_output_dir
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
CONFIDENT_PROBABILITY = 0.2  # 若合约价格与 0 或 1 的距离小于此值，就将其标记为结果已基本确定的合约
LIVE = False  # 设为 True 可实时查询 Polymarket 市场列表；为保证可复现性，默认关闭

# %%
OUTPUT_DIR = get_output_dir(4, "polymarket")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# <a id="1-the-two-venues"></a>
#
# ## 1. 两个交易场所
#
# 两者都挂牌二元合约，价格可直接读作概率。其余差异可分成两组。
#
# | | Polymarket | Kalshi |
# |---|---|---|
# | 监管机构 | 无 | 美国商品期货交易委员会 |
# | 结算资产 | USDC，美元稳定币 | 美元 |
# | 持仓限额 | 无 | 每份合约二万五千美元 |
# | 是否向美国人士开放 | 否 | 是 |
# | 挂牌范围 | 用户提议，范围较广 | 交易所确定，范围较窄 |
#
# 前四行讨论**谁可交易、可交易多少**，这决定价格汇集了哪些人的看法。若不向美国人士开放，场所对美国利率决策的定价，便排除了与该决定最接近的一群人。这是参与者选择效应，不能简单视为数据缺陷。在把任何一边的价格当作整个市场的判断前，都应记住这一点。
#
# 最后一行讨论**哪些合约可以挂牌**，决定数据究竟能回答哪些问题。第 3 部分还会说明，这也是最容易被夸大的一项区别。

# %% [markdown]
# <a id="2-what-the-snapshot-contains"></a>
#
# ## 2. 快照里有什么？
#
# 下载器随书提供的是一份小而可复现的样本，应先确切了解它有多小。后续所有结论都受下方三个数值限制。

# %%
poly = load_polymarket().sort("symbol", "timestamp")
print(f"Rows: {len(poly)}")
print(f"Markets: {poly['symbol'].n_unique()}")
# 显示文字：日期数：`{poly['timestamp'].n_unique()}`，从 `{poly['timestamp'].min()}` 至 `{poly['timestamp'].max()}`
print(
    f"Dates: {poly['timestamp'].n_unique()}, {poly['timestamp'].min()} to {poly['timestamp'].max()}"
)
print(f"Categories: {', '.join(sorted(poly['category'].unique()))}")

# %%
latest = (
    poly.sort("timestamp")
    .group_by("symbol")
    .agg(
        pl.col("category").last(),
        pl.col("close").last().alias("probability"),
        pl.col("volume").sum().alias("price_points"),
        pl.len().alias("bars"),
    )
    .sort("probability", descending=True)
)
latest

# %%
# 显示文字：两天均出现的市场数：`{(latest['bars'] == 2).sum()}`
print(f"Markets appearing on both dates: {(latest['bars'] == 2).sum()}")
# 显示文字：只在一天出现的市场数：`{(latest['bars'] == 1).sum()}`
print(f"Markets appearing on one date only: {(latest['bars'] == 1).sum()}")

# %% [markdown]
# 大部分市场只出现一次，所有市场最多出现两次。这样的快照可以做最基本的运行检查，可以看价格横截面、比较两个场所的结构，但无法估计时间序列分布、波动率等需要连续历史的量。以下各节会明确标出哪里受限。

# %%
# 显示文字：几乎每个挂牌市场的报价都靠近区间的一端
fig = px.scatter(
    latest.with_columns(
        label=pl.col("symbol").str.replace(":YES", "").str.slice(0, 44)
    ).to_pandas(),
    x="probability",
    y="label",
    color="category",
    title="Almost every listed market is priced at one end of the range",
    labels={"probability": "Implied probability", "label": "", "category": "Category"},
)
fig.update_layout(height=460, xaxis_tickformat=".0%", xaxis_range=[-0.05, 1.05], margin=dict(l=300))
# 显示文字：点图展示快照中所有市场的隐含概率，按类别着色。点密集地挤在横轴两端，中段几乎空白。
show_plotly_with_alt(
    fig,
    "Dot plot of every market in the snapshot against its implied probability, coloured by "
    "category. The points cluster hard against both ends of the axis with almost nothing in the "
    "middle.",
)

# %% [markdown]
# 建特征前先理解横轴中段为何经常空着。在事件真正悬而未决的一段时间内，合约才可能接近五五开。多数挂牌问题要么已经由事实决定，要么从来就没有太大悬念。因此「市场给出的概率」只在小而不断变化的一批合约上包含新增信息，其余时候往往只是在报告一个已基本确定的事实。

# %% [markdown]
# <a id="3-both-venues-price-ladders"></a>
#
# ## 3. 两个场所都有门槛阶梯
#
# 容易让人觉得，Kalshi 上市的是一系列利率门槛，Polymarket 上市的只是彼此独立的事件押注。快照显示这种区别并不成立：有好几份合约问的都是同一天比特币价格是否高于不同门槛，结构与 Kalshi 的利率阶梯相同，只是换了标的。

# %% [markdown]
# 一组合约成为有效阶梯需满足两个条件。首先**结算条件相同**：问 5 月 2 日比特币是否高于某个价格，与问 5 月 31 日是否高于相同价格，是不同问题。其次必须在**同一天报价**，因为跨日比较衡量的是市场变动，而非某一时点的分布形状。代码中带有结算条件，所以两个条件都能显式检查。

# %%
LADDER_TICKER = r"(?i)^BITCOIN-ABOVE-(?<threshold_k>\d+)K-ON-(?<resolves>[A-Z]+-\d+)"

candidates = (
    poly.with_columns(parsed=pl.col("symbol").str.extract_groups(LADDER_TICKER))
    .unnest("parsed")
    .drop_nulls("threshold_k")
    .with_columns(pl.col("threshold_k").cast(pl.Int64))
)
if candidates.is_empty():
    ladder = candidates.select("symbol", "threshold_k", "resolves", "timestamp", "close")
    breaks = ladder
    # 显示文字：本快照中没有可用的门槛阶梯。
    print("No threshold ladder in this snapshot.")
else:
    # 选择同一结算条件、同一报价日下合约最多的组绘图。若合约数并列，先取报价日期较晚者，再按结算条件排序，从而保证相同输入每次得到同一组。
    best = (
        candidates.group_by("resolves", "timestamp")
        .len()
        .sort(["len", "timestamp", "resolves"], descending=[True, True, False])
        .row(0, named=True)
    )
    ladder = (
        candidates.filter(
            (pl.col("resolves") == best["resolves"]) & (pl.col("timestamp") == best["timestamp"])
        )
        .sort("threshold_k")
        .select("symbol", "threshold_k", "resolves", "timestamp", "close")
    )
    breaks = ladder.filter(pl.col("close").diff() > 0)
    # 显示文字：于 `{best['resolves']}` 结算、在 `{best['timestamp']}` 报价的合约数：`{len(ladder)}`
    print(f"Contracts resolving on {best['resolves']}, priced {best['timestamp']}: {len(ladder)}")
    # 显示文字：高门槛买价超过低门槛买价的位置数：`{len(breaks)}`
    print(f"Places where a higher threshold's bid exceeds a lower threshold's: {len(breaks)}")
ladder

# %%
fig = px.line(
    ladder.to_pandas(),
    x="threshold_k",
    y="close",
    markers=True,
    title="An unregulated venue prices the same ladder shape as a regulated one",
    labels={
        "threshold_k": "Bitcoin price threshold (thousands of USD)",
        "close": "Probability the price is above the threshold",
    },
    color_discrete_sequence=[COLORS["amber"]],
)
fig.update_layout(height=380, yaxis_tickformat=".0%", yaxis_range=[-0.02, 1.05])
# 显示文字：带标记的折线图展示在同一日期，比特币超过各挂牌价格门槛的概率。最低门槛处接近确定，最高门槛处几乎为零，第二与第三个门槛之间下降最陡。
show_plotly_with_alt(
    fig,
    "Line chart with markers of the probability Bitcoin exceeds each listed price threshold on a "
    "single date, falling from near certainty at the lowest threshold to almost nothing at the "
    "highest, with the steep fall between the second and third.",
)

# %% [markdown]
# 曲线与上篇美联储利率阶梯的形状相同，并受同一约束：高门槛概率不能高于低门槛。两场所的差异在于主题。Kalshi 的阶梯基于监管方批准的事件，实际多为经济数据发布和政策决定；Polymarket 的主题由用户提出，本快照涉及加密资产价格、航天发射和央行人事任命。

# %% [markdown]
# <a id="4-the-same-event-on-both-venues"></a>
#
# ## 4. 两个场所讨论同一类事件
#
# 两者都挂牌与美联储决策有关的合约，因此该主题可以直接对照。即便如此，也不能简单一一比价，原因值得辨明。

# %%
kalshi = load_kalshi()
kalshi_latest = (
    kalshi.sort("timestamp")
    .group_by("symbol")
    .agg(
        pl.col("close").last().alias("probability"),
        pl.col("volume").sum().alias("volume_contracts"),
    )
    .with_columns(threshold=pl.col("symbol").str.split("-T").list.last().cast(pl.Float64))
    .sort("threshold")
)
poly_fed = latest.filter(
    pl.col("symbol").str.contains(r"(?i)fed|powell|interest-rate|shelton")
).sort("probability", descending=True)

# 显示文字：Kalshi 利率合约数：`{len(kalshi_latest)}`
print(f"Kalshi rate contracts: {len(kalshi_latest)}")
# 显示文字：Polymarket 政策合约数：`{len(poly_fed)}`
print(f"Polymarket policy contracts: {len(poly_fed)}")

# %%
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=("Kalshi: one meeting's rate thresholds", "Polymarket: separate policy events"),
    horizontal_spacing=0.35,
)
fig.add_trace(
    go.Bar(
        x=kalshi_latest["probability"],
        y=[f"above {t}%" for t in kalshi_latest["threshold"]],
        orientation="h",
        marker_color=COLORS["blue"],
        text=[f"{p:.0%}" for p in kalshi_latest["probability"]],
        textposition="outside",
        cliponaxis=False,
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Bar(
        x=poly_fed["probability"],
        y=[s.replace(":YES", "").replace("-", " ").title()[:38] for s in poly_fed["symbol"]],
        orientation="h",
        marker_color=COLORS["amber"],
        text=[f"{p:.1%}" for p in poly_fed["probability"]],
        textposition="outside",
        cliponaxis=False,
    ),
    row=1,
    col=2,
)
# 显示文字：隐含概率
fig.update_xaxes(range=[0, 1.15], tickformat=".0%", title_text="Implied probability", row=1, col=1)
# 若下载配置选择了其他类别，政策子集可能为空，此时没有最大值可供缩放，应使用默认轴范围，避免出错。
poly_ceiling = 1.0 if poly_fed.is_empty() else float(poly_fed["probability"].max()) * 1.5
# 显示文字：隐含概率，使用独立刻度
fig.update_xaxes(
    range=[0, poly_ceiling],
    tickformat=".1%",
    title_text="Implied probability, own scale",
    row=1,
    col=2,
)
fig.update_layout(height=440, showlegend=False, margin=dict(l=170, r=90))
# 显示文字：两幅水平柱状图各用自己的概率刻度。左图的柱跨越几乎整个区间，右图的柱全在距离零几个百分点以内，所以未共用刻度。
show_plotly_with_alt(
    fig,
    "Two horizontal bar panels on separate probability scales. The left panel's bars span nearly "
    "the whole range; the right panel's all sit within a few percent of zero, which is why the "
    "scales are not shared.",
)

# %% [markdown]
# 两幅图有意采用不同刻度。Kalshi 的门槛阶梯横跨广阔的概率范围，因为有的门槛几乎肯定跨过，有的几乎不可能。本快照中的 Polymarket 政策合约却全是尾部事件，共用横轴会使它们压缩得几乎看不见，还会制造同类可比的错觉。它们问的是关于同一机构的不同问题。
#
# 若两处恰好挂牌完全相同的问题，其价格差异才是值得研究的量，反映的是谁有权参与交易，并不能据此评断谁的预测更对。要作这种比较，必须有真正相同的合约，这份快照并未提供。

# %% [markdown]
# <a id="5-one-of-these-columns-is-not-a-volume"></a>
#
# ## 5. 两个同名字段中，只有一个是成交量
#
# 两个来源都有 `volume` 列，但要了解含义，必须检查数据提供端的实现。Kalshi 记录实际成交的合约数，属于成交量。Polymarket 加载器却是从不带数量的价格历史构建价格柱，并以**当天的价格观测数**填充该列，提供端的注释也称其为代理量。它衡量采样频率，报价越频繁就越高，并不代表有多少头寸发生转手。

# %%
pl.DataFrame(
    {
        "venue": ["Polymarket", "Kalshi"],
        "column_total": [float(poly["volume"].sum()), float(kalshi["volume"].sum())],
        "what_it_counts": ["price observations in the bar", "contracts traded"],
        "is_a_volume": [False, True],
        "bars": [len(poly), len(kalshi)],
    }
)

# %% [markdown]
# 所以不能凭这两份数据比较交易活跃度，也不应拿两个合计相除。Polymarket 的确公布各市场的实际成交量，第 7 部分实时接口获取的市场元数据含有该值，只是它并未进入价格柱。列名的含义和其他说法一样需要核实。这种错误尤其容易被带入后续流程，因为所有计算照常运行，但产生的数字全部答非所问。

# %% [markdown]
# <a id="6-features"></a>
#
# ## 6. 构建特征
#
# 这里沿用上一本笔记本的特征。无论何处报价，概率路径的含义相通，同时接入两家场所的流程应使用同一套特征定义。
#
# **确信程度**衡量价格离五五开有多远。**极端**标志表示报价接近零或一。两者都不能证明事件已尘埃落定：报一个百分点的合约仍有巨大上升空间，最能震动市场的往往正是先前被市场排除的事件。标志将仍有悬念、价格持续反映判断的合约，同出现变化就足以成为新闻的合约区分开。策略应区别处理，两类都值得关注。

# %%
features = poly.select(
    "timestamp",
    "symbol",
    "category",
    "open",
    "high",
    "low",
    "close",
    "volume",
    conviction=(pl.col("close") - 0.5).abs(),
    extreme=(
        (pl.col("close") > 1 - CONFIDENT_PROBABILITY) | (pl.col("close") < CONFIDENT_PROBABILITY)
    ).cast(pl.Int8),
    intraday_range=pl.col("high") - pl.col("low"),
)
print(f"Rows: {len(features)}")
# 显示文字：标为极端的行数：`{int(features['extreme'].sum())}`
print(f"Rows flagged extreme: {int(features['extreme'].sum())}")
# 显示文字：有日内振幅的行数：`{int((features['intraday_range'] > 0).sum())}`
print(f"Rows with any intraday range: {int((features['intraday_range'] > 0).sum())}")
features.head(8)

# %% [markdown]
# 每一行都标为极端，相当于把第 2 部分点图的现象写成一列。在所有市场都极端的样本中，该标志无法区分任何东西，确信程度也近乎常数。定义本身并无问题，是快照提醒我们：特征要有用，须选择分布在不同概率水平的市场，而且选市场应是第一步。

# %% [markdown]
# <a id="7-querying-the-live-venue"></a>
#
# ## 7. 实时查询交易场所
#
# 以上全部读取随书快照，以保证可复现。若将 `LIVE` 设为真，就会向交易所查询当前市场列表。它适合探索现况，但不能保证同一本笔记本重复运行两次得到相同结果。

# %%
if LIVE:
    from ml4t.data.providers.polymarket import PolymarketProvider

    provider = PolymarketProvider()
    live_markets = provider.list_markets(active=True, closed=False, limit=200)
    provider.close()
    live = pl.DataFrame(
        {
            "slug": [m.get("slug", "") for m in live_markets],
            "question": [m.get("question", "")[:80] for m in live_markets],
            "volume": [float(m.get("volume", 0)) for m in live_markets],
            "liquidity": [float(m.get("liquidity", 0)) for m in live_markets],
        }
    ).sort("volume", descending=True)
    # 显示文字：返回的活跃市场数：`{len(live)}`
    print(f"Active markets returned: {len(live)}")
else:
    live = None
    # 显示文字：LIVE 为假，仅使用随书快照。
    print("LIVE is false; reading the shipped snapshot only.")

live.head(10) if live is not None else None

# %% [markdown]
# <a id="8-saving-the-feature-panel"></a>
#
# ## 8. 保存特征面板

# %%
output_file = OUTPUT_DIR / "polymarket_features.parquet"
features.write_parquet(output_file)
# 显示文字：已将 `{len(features)}` 行写入 `{output_file}`
print(f"Wrote {len(features)} rows to {output_file}")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. 两家场所的结构差异在于谁能交易和哪些事件能挂牌。前者使价格具有参与者选择效应，例如不向美国人士开放的场所给美国政策决定定价时，没有最接近该决定的人参与。后者决定数据能回答哪些问题。
# 2. 不宜夸大挂牌机制的不同。两边都能提供门槛阶梯，且概率都应随门槛升高而单调不增。共同的是机制，有别的是合约主题。
# 3. 相信列名之前应先看数据提供端的实现。Kalshi 的 `volume` 是成交合约数，Polymarket 的同名列由于仅从无数量的价格历史生成，数的是报价观测。将两者强行比较不会报错，却无法回答关于任一场所成交量的问题。
# 4. 大多数挂牌合约在绝大多数时刻，其价格都显示结果接近确定。使用这类数据，首先必须选出问题尚有悬念的市场。
# 5. 计算前先确认快照规模。两个日期、每个市场最多两根价格柱，够看横截面和比较结构，却不足以断言任何东西怎样随时间变化。
#
# **上一篇**：[`12_kalshi_prediction_markets`](12_kalshi_prediction_markets.ipynb) 完整介绍了
# 受监管的交易场所及其利率门槛阶梯。
