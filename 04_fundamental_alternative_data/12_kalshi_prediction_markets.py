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
# <a id="kalshi-prediction-markets-regulated-event-contracts"></a>
#
# # Kalshi 预测市场：受监管的事件合约
#
# **第 4 章：基本面数据与另类数据**
# **Docker 镜像**：`ml4t`
# **对应小节**：第 4.4 节（认识另类数据）
#
# <a id="purpose"></a>
#
# ## 目的
#
# 预测市场合约在指定事件发生时支付一美元，否则支付零。因此，报价直接给出事件发生的概率，中间无需模型。例如，如果一份押注“2027 年 4 月会议确定的联邦基金利率高于 4.25%”的合约以十四美分交易，那么实际拿钱下注的市场参与者给这一事件定出的概率就是百分之十四。
#
# Kalshi 是美国商品期货交易委员会在美国指定的首家此类交易所。作为美国境内的合法交易场所，它的数据可以纳入机构研究流程。本笔记本读取 Kalshi 的美联储利率合约数据，修复交投清淡的数据源在采集时产生的异常，检查这些合约必须满足的无套利关系，并衡量报价背后的交易活动是否足以支撑特征构建。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 学完本笔记本，你将能够：
#
# - 将二元事件合约的价格解读为概率，并从合约代码读出决定结算结果的事件。
# - 识别沿用旧报价的数据源在采集时产生的异常，并在修复时避免引入未来信息。
# - 将针对同一事件、设有不同门槛的一组合约解读为一个分布，并检查该分布必须满足的单调性。
# - 衡量报价背后的交易活动，区分发生了变动的价格与沿用的旧价。
# - 构建利率敏感策略所需的概率特征，并说明样本支持哪些结论。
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
# - **相关示例**：[`13_polymarket_prediction_markets`](13_polymarket_prediction_markets.ipynb)（不受监管、成交量更高的另一家交易场所）

# %%
# 中文说明
# Kalshi 预测市场：从受监管的二元合约构建事件概率指标。
"""Kalshi Prediction Markets - build event probability indicators from regulated binary contracts."""

import plotly.express as px
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from data.prediction_markets.loader import load_kalshi
from utils.paths import get_output_dir
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
MOMENTUM_DAYS = 5  # 衡量隐含概率变化的窗口
VOLATILITY_DAYS = 10  # 衡量其标准差及 z 分数的窗口
CONFIDENT_PROBABILITY = 0.2  # 若合约价格与 0 或 1 的距离小于此值，就将其结果视为基本确定。

# %%
OUTPUT_DIR = get_output_dir(4, "kalshi")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# <a id="1-what-a-contract-is"></a>
#
# ## 1. 什么是事件合约？
#
# Kalshi 合约的结算值只有一美元或零，价格落在两者之间，可读作事件发生的概率。最小报价单位为一美分，所以概率的报价精度为一个百分点。
#
# **本数据源采集买价。** 下载器取 `yes_bid`，即当前愿为 YES 一侧支付的最高价格。因此下文每个价格都是市场估值的一个下界，偏离程度取决于买卖价差。高流动性合约的价差可能只有一美分；本例中的合约有时数日不成交，差距可能大得多，文件又没有提供具体价差。此处不能将买价读成中间价或成交价。
#
# | 属性 | 内容 |
# |----------|-------|
# | 监管机构 | 美国商品期货交易委员会 |
# | 结算货币 | 美元 |
# | 持仓限额 | 每份合约二万五千美元 |
# | 交易时间 | 连续交易 |
# | 最小报价单位 | 一美分 |
#
# <a id="reading-a-ticker"></a>
#
# ### 读懂合约代码
#
# `KXFED-27APR-T4.25` 指明三件事。`KXFED` 为联邦基金利率系列，`27APR` 为联邦公开市场委员会 2027 年 4 月的会议，`T4.25` 为利率门槛。会议后利率若**高于** 4.25%，合约即支付一美元，其价格因此反映市场对该结果的概率判断。
#
# 门槛使该系列特别值得分析。一份合约给出一个概率，同一次会议的一系列门槛合约则给出整条分布，第 4 部分会将它画出来。

# %% [markdown]
# <a id="2-the-data-and-how-much-trading-is-behind-it"></a>
#
# ## 2. 数据中有多少真实交易？
#
# 先查清三件事：共有多少根价格柱，多少根记录了交易，以及多少根记录了价格变动。在如此年轻的市场，这些数值相差很大。后续统计如何解读，取决于统计量实际数的是哪一种。

# %%
raw = load_kalshi()
# 显示文字：价格柱：`{len(raw):,}` 根，涉及 `{raw['symbol'].n_unique()}` 份合约
print(f"Bars: {len(raw):,} across {raw['symbol'].n_unique()} contracts")
# 显示文字：日期：`{raw['timestamp'].min()}` 至 `{raw['timestamp'].max()}`
print(f"Dates: {raw['timestamp'].min()} to {raw['timestamp'].max()}")
# 显示文字：实际有成交的价格柱：`{int((raw['volume'] > 0).sum())}`
print(f"Bars recording a trade: {int((raw['volume'] > 0).sum())}")
# 显示文字：全样本成交的合约份数：`{raw['volume'].sum():,.0f}`
print(f"Contracts traded in the whole sample: {raw['volume'].sum():,.0f}")
raw.head(5)

# %% [markdown]
# 数百根价格柱里只有五根有成交，这是理解整篇笔记本的前提。其余各柱的价格均为延续下来的报价。报价当然有意义，说明有人愿意在该价位交易，但不能当作已成的交易。

# %% [markdown]
# <a id="the-artifacts-a-carry-forward-feed-produces"></a>
#
# ### 沿用旧报价所产生的采集异常
#
# 交易稀疏造成两类问题，任何计算前均应处理。
#
# 同一根柱的最高价为正、某一价格字段却恰好为零，这是采集异常。仍在交易的合约正常价格严格介于零和一之间，一份收在九十美分左右的合约，不应在当天真实成交于零。若保留这样的记录，单独一根柱就能让价格本来几乎锁定的合约看上去变成全样本振幅最大的一个。
#
# 无成交量的柱也谈不上日内波幅。此时高低价沿用上次实际成交时的记录，二者之差更多反映报价有多陈旧，而非当天不确定性。对这样的柱，值得保留的有效价格字段只有收盘报价。

# %%
suspect = (pl.col("high") > 0.0) & (
    (pl.col("open") == 0.0) | (pl.col("low") == 0.0) | (pl.col("close") == 0.0)
)
artifacts = raw.filter(suspect).select(
    "timestamp", "symbol", "open", "high", "low", "close", "volume"
)
# 显示文字：某价格字段为零而最高价为正的柱数：`{len(artifacts)}`
print(f"Bars with a zero price field alongside a positive high: {len(artifacts)}")
artifacts.head(8)

# %%
traded = pl.col("volume") > 0
kalshi = (
    raw.sort("symbol", "timestamp")
    .with_columns(
        # 先将不可能的收盘价置空，再用最近一次真实收盘价向前填充。只能沿时间向前填充。用后值回填会把较晚的价格放在较早的日期上，恰好引入本章要防止的前视偏差，而且填完后就看不出回填的痕迹。
        pl.when((pl.col("close") == 0.0) & (pl.col("high") > 0.0))
        .then(None)
        .otherwise(pl.col("close"))
        .alias("close")
    )
    .with_columns(pl.col("close").forward_fill().over("symbol"))
    .with_columns(
        # 无成交的柱按收盘价记录为平坦快照，无须人为保留区间。
        pl.when(traded).then(pl.col("open")).otherwise(pl.col("close")).alias("open"),
        pl.when(traded).then(pl.col("high")).otherwise(pl.col("close")).alias("high"),
        pl.when(traded).then(pl.col("low")).otherwise(pl.col("close")).alias("low"),
    )
)
# 显示文字：修复后仍无可用收盘价的柱：`{kalshi['close'].null_count()}`
print(f"Bars with no usable close after the repair: {kalshi['close'].null_count()}")
# 显示文字：仍超出零至一范围的价格：`{kalshi.filter((pl.col('close') < 0) | (pl.col('close') > 1)).height}`
print(
    f"Prices still outside the zero-to-one range: {kalshi.filter((pl.col('close') < 0) | (pl.col('close') > 1)).height}"
)

# %% [markdown]
# <a id="3-the-contract-universe"></a>
#
# ## 3. 合约范围
#
# 去除采集异常后，可按合约汇总起始与结束概率、概率一共变动多少次，以及其中多少次伴随实际成交。

# %%
summary = (
    kalshi.sort("timestamp")
    .group_by("symbol")
    .agg(
        pl.col("close").first().alias("first_probability"),
        pl.col("close").last().alias("last_probability"),
        (pl.col("close").max() - pl.col("close").min()).alias("probability_range"),
        pl.col("close").diff().ne(0).sum().alias("days_the_price_moved"),
        (pl.col("volume") > 0).sum().alias("days_traded"),
        pl.len().alias("bars"),
    )
    .sort("probability_range", descending=True)
)
summary

# %% [markdown]
# 最后两列的差距最能说明数据特性。报价即使无人接受也会更新，所以价格变动频率远高于成交频率。更新的报价确实传递信息，这不是数据缺陷；只是基于本序列算出的统计量主要衡量报价修订，而非交易活动。

# %% [markdown]
# <a id="4-a-threshold-ladder-is-a-distribution"></a>
#
# ## 4. 一系列门槛组成一个分布
#
# 这里的合约都对应联邦基金利率，并有多份合约对同一场会议设定不同门槛。每份合约只在利率*高于*门槛时支付，因而按门槛排列同场会议的合约，便得到市场隐含的利率生存函数，即利率超过各个水平的概率。
#
# 这种结构要求固定次序：较高的门槛更难越过，其概率不能超过较低门槛的概率。
#
# 在本数据上检查次序只能作为**诊断**，因为观察到的都是买价，不能当成套利检验。若两个合约的买卖价差不同，即便中间价排序正确，较高门槛的买价也可能高于较低门槛的买价，交易者并无可执行套利。真正的套利要用高门槛合约的买价对比低门槛合约的卖价，并扣除费用。
#
# 因此发现违例只说明买价排序被打破，不能说明原因。价差宽度不同、两个报价新旧不同都可造成这种现象；区分两者需要卖价，而本数据源没有。仍值得检查，因为若从未破坏次序，说明报价之间联动，这是使用任一价格前值得知道的性质。

# %% [markdown]
# 下载器配置了六个 Kalshi 系列，只有利率系列的代码遵循「会议加门槛」这一格式，所以先筛出符合相应格式的代码再构建阶梯。其他系列的合约保留为未解析行，既避免程序中断，也避免从名称的错误位置读出一个似是而非的门槛。

# %%
THRESHOLD_TICKER = r"^KXFED-(?<meeting>[0-9]{2}[A-Z]{3})-T(?<threshold>[0-9]+(?:\.[0-9]+)?)$"

# 先筛门槛合约，再取其中最新日期；若先取全表最新日期，当其他系列交易时间较新时，筛完可能一无所获。
threshold_contracts = (
    kalshi.with_columns(parsed=pl.col("symbol").str.extract_groups(THRESHOLD_TICKER))
    .unnest("parsed")
    .drop_nulls("meeting")
    .with_columns(pl.col("threshold").cast(pl.Float64))
)
ladder = (
    threshold_contracts.filter(pl.col("timestamp") == threshold_contracts["timestamp"].max())
    .select("meeting", "threshold", "symbol", probability="close")
    .sort("meeting", "threshold")
    if not threshold_contracts.is_empty()
    else threshold_contracts.select("meeting", "threshold", "symbol", probability=pl.col("close"))
)
# 显示文字：已加载的合约数：`{kalshi['symbol'].n_unique()}`
print(f"Contracts loaded: {kalshi['symbol'].n_unique()}")
# 显示文字：其中，利率门槛合约数：`{threshold_contracts['symbol'].n_unique()}`
print(f"Of those, rate-threshold contracts: {threshold_contracts['symbol'].n_unique()}")
violations = ladder.with_columns(rises=pl.col("probability").diff().over("meeting") > 0).filter(
    pl.col("rises")
)
# 显示文字：可组成门槛阶梯的会议数：`{ladder['meeting'].n_unique()}`
print(f"Meetings with a threshold ladder: {ladder['meeting'].n_unique()}")
# 显示文字：高门槛买价高于低门槛买价的位置数：`{len(violations)}`
print(f"Places where a higher threshold's bid exceeds a lower threshold's: {len(violations)}")
ladder

# %%
# 若合约数相同，用会议标签打破并列，保证每次画同一场会议。
widest_meeting = (
    ladder.group_by("meeting").len().sort(["len", "meeting"], descending=[True, False])["meeting"]
)
fig = px.line(
    ladder.filter(pl.col("meeting") == widest_meeting[0]).to_pandas()
    if len(widest_meeting)
    else ladder.to_pandas(),
    x="threshold",
    y="probability",
    markers=True,
    title="A ladder of thresholds prices the whole distribution of outcomes",
    labels={
        "threshold": "Rate threshold (%)",
        "probability": "Probability the rate is above the threshold",
    },
    color_discrete_sequence=[COLORS["blue"]],
)
fig.update_layout(height=380, yaxis_tickformat=".0%", yaxis_range=[0, 1.02])
# 显示文字：带标记折线图展示同一次会议中联邦基金利率高于各挂牌门槛的概率。最低门槛处几乎确定，最高门槛处接近零，中间两个门槛之间下降最陡。
show_plotly_with_alt(
    fig,
    "Line chart with markers of the probability the federal funds rate exceeds each traded "
    "threshold at one meeting, falling from near certainty at the lowest threshold to almost "
    "nothing at the highest, with the steepest fall between the middle two.",
)

# %% [markdown]
# 市场认为最可能涉及的门槛之间降幅最大，分布的概率质量就集中在那里。相邻两点之差大致是利率落入两门槛之间的概率。之所以说大致，是因为每个点都是买价，两买价之差同时受各自价差影响。

# %% [markdown]
# <a id="5-how-the-probabilities-moved"></a>
#
# ## 5. 概率如何变化？
#
# 每份合约的价格轨迹反映市场判断如何随时间改变。门槛靠近预期利率的合约波动较大；门槛高出或低于预期很多的合约则几乎锁定，因为一般消息不太可能改变其结果。

# %%
most_movement = summary.head(3)["symbol"].to_list()
paths = kalshi.filter(pl.col("symbol").is_in(most_movement)).sort("timestamp")

fig = px.line(
    paths.to_pandas(),
    x="timestamp",
    y="close",
    color="symbol",
    title="Thresholds near the expected rate move; the rest stay pinned",
    labels={"timestamp": "Date", "close": "Implied probability", "symbol": ""},
    color_discrete_sequence=[COLORS["blue"], COLORS["amber"], COLORS["copper"]],
)
fig.update_layout(
    height=400,
    yaxis_tickformat=".0%",
    yaxis_range=[0, 1.05],
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
)
# 显示文字：折线图展示价格变动最大的三份合约的隐含概率。每条线呈阶梯形，常在同一水平维持数周后突然跳变。
show_plotly_with_alt(
    fig,
    "Line chart of the implied probability of the three contracts whose prices moved most, each "
    "a step function that holds a level for weeks and then jumps.",
)

# %% [markdown]
# 每条轨迹都是阶梯，这种形状主要由样本决定，不能直接解释为市场连续演化的轨迹。三个月内每份合约的报价只修订寥寥数次，修订之间按构造就会保持平坦。

# %%
meetings = sorted(
    kalshi.with_columns(meeting=pl.col("symbol").str.split("-").list.get(1))["meeting"].unique()
)
fig = make_subplots(
    rows=len(meetings),
    cols=1,
    shared_xaxes=True,
    subplot_titles=[f"Meeting {m}" for m in meetings],
    vertical_spacing=0.08,
)
for row, meeting in enumerate(meetings, 1):
    for symbol in sorted(kalshi.filter(pl.col("symbol").str.contains(meeting))["symbol"].unique()):
        series = kalshi.filter(pl.col("symbol") == symbol).sort("timestamp")
        fig.add_trace(
            go.Scatter(
                x=series["timestamp"],
                y=series["close"],
                mode="lines",
                name=symbol.split("-T")[-1] + "%",
                showlegend=(row == 1),
            ),
            row=row,
            col=1,
        )
    fig.update_yaxes(tickformat=".0%", range=[0, 1.05], row=row, col=1)
# 显示文字：整条曲线移动时，同一次会议各门槛对应的隐含概率始终保持原有的高低次序
fig.update_layout(
    height=250 * len(meetings),
    title_text="Each meeting's ladder holds its ordering as the whole curve shifts",
)
# 显示文字：每场联邦公开市场委员会会议各用一幅图，展示该场会议各挂牌门槛的隐含概率路径。每幅图内各线始终保持上下次序。
show_plotly_with_alt(
    fig,
    "One panel per Federal Open Market Committee meeting, each showing the implied probability "
    "path of every traded threshold for that meeting. Within each panel the lines keep their "
    "vertical ordering throughout.",
)

# %% [markdown]
# <a id="6-features-and-what-this-sample-supports"></a>
#
# ## 6. 特征，以及本样本能支持什么
#
# 利率敏感策略可从概率路径提取几类特征：近期移动了多远，变动幅度有多不稳定，当前值在近期范围中处于什么位置，以及结果是否已接近确定。
#
# 这里有意不用日内振幅。修复后，无成交柱的高低价都等于其收盘价。除五根有成交的柱外，振幅特征将全是零，衡量到的只是修复规则。

# %%
features = kalshi.sort("symbol", "timestamp").with_columns(
    probability_change=(pl.col("close") - pl.col("close").shift(MOMENTUM_DAYS)).over("symbol"),
    probability_volatility=pl.col("close").diff().rolling_std(VOLATILITY_DAYS).over("symbol"),
    # 若整个窗口中价格都未变化，便没有标准化所需的尺度，此时 z 分数未定义。填零会被理解为「恰好处在平均水平」。
    probability_zscore=(
        pl.when(pl.col("close").rolling_std(VOLATILITY_DAYS) > 0)
        .then(
            (pl.col("close") - pl.col("close").rolling_mean(VOLATILITY_DAYS))
            / pl.col("close").rolling_std(VOLATILITY_DAYS)
        )
        .otherwise(None)
    ).over("symbol"),
    near_certain=(
        (pl.col("close") > 1 - CONFIDENT_PROBABILITY) | (pl.col("close") < CONFIDENT_PROBABILITY)
    ).cast(pl.Int8),
)

defined = features.select(
    pl.len().alias("bars"),
    pl.col("probability_change").is_not_null().sum().alias("change_defined"),
    (pl.col("probability_change") != 0).sum().alias("change_non_zero"),
    pl.col("probability_zscore").is_not_null().sum().alias("zscore_defined"),
)
defined

# %% [markdown]
# 最后两列才是本节要测量的内容。动量特征在大部分价格柱上有定义，但只有少数非零。若价格在整个窗口内没动过，z 分数也无定义。以这些列拟合模型，实际上只是拿少数事件冒充一整张日频面板。
#
# 这是对本次快照的判断。特征构建方法本身合理，待市场积累更长历史，数据源可能足以支持它。读这张表应养成习惯：用特征前先数清，有多少数值真正承载了新信息。

# %%
features.select(
    "timestamp",
    "symbol",
    "close",
    "probability_change",
    "probability_volatility",
    "probability_zscore",
    "near_certain",
).tail(8)

# %% [markdown]
# <a id="7-saving-the-feature-panel"></a>
#
# ## 7. 保存特征面板

# %%
output_file = OUTPUT_DIR / "kalshi_features.parquet"
features.write_parquet(output_file)
# 显示文字：已将 `{len(features):,}` 行写入 `{output_file}`
print(f"Wrote {len(features):,} rows to {output_file}")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. 二元合约的价格可以直接解读为概率，无需借助模型。这正是预测市场值得研究的原因：研究流程中的其他预测都需要校准，而这里的概率可以从报价中直接读出。不过，要先查明数据源记录的是哪种价格。本例记录的是 YES 一侧当前的最高挂单买价。这个买价低于市场对事件概率的估计，两者相差多少取决于买卖价差。订单簿稀薄时，价差可能很大。
# 2. 对于同一事件，各门槛合约的价格共同刻画了一个分布。值得核查的是，超过较高门槛的概率不能大于超过较低门槛的概率。仅用买价检查这一次序，有助于发现报价可能已经陈旧。要检验是否存在套利机会，还需要将一份合约的买价与另一份合约的卖价作比较。
# 3. 要区分有成交的价格柱和沿用旧报价的价格柱。沿用的报价仍然包含信息。合并两类价格柱计算的统计量衡量的是报价变动，而以成交量或日内振幅命名的特征，衡量的则是沿用旧值的效果。
# 4. 只用过去的值向前填充，切勿用后值回填。用较晚的值填补序列开头的缺口，就会把明天的价格记在今天的日期上，下游结果也不会显露回填的痕迹。
# 5. 用特征拟合模型前，先数清其中有多少个值真正提供了信息。如果一列在每行都有定义，却只有寥寥数行非零，那它只在形式上构成面板。
#
# **下一步**：[`13_polymarket_prediction_markets`](13_polymarket_prediction_markets.ipynb) 读取另一家不受监管的交易场所的数据。该场所的成交量高出几个数量级，使用其数据时面临的取舍也不同。
