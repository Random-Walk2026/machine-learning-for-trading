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
# <a id="us-equities-panel-feasibility-analysis"></a>
#
# # 美国股票面板：可行性分析
#
# 构建交易策略前，先问数据究竟能否支撑它。本笔记本只检验可行性，不拟合模型，也不进行预测。
#
# 待检查的策略在 `config/setup.yaml` 中描述：它面向广泛的美国股票市场，每日为当时允许持有的股票排序一次，买入最高十分之一，卖空最低十分之一。该文件规定调仓频率、交易成本假设，以及历史如何划分为策略设计期和测试期。本笔记本逐项用实际数据核查这些假设并报告结果。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本笔记本后，你将能够：
#
# - 仅凭某一日期之前已知的信息，确定策略在当日允许持有哪些股票，并统计各交易日实际有多少只可选
# - 区分复权价与当时真实成交的行情价格；用前者计算收益，用实际成交数据筛选价格和成交量
# - 比较按成交金额比例计费与按每股固定美分数计费，判断价格跨度如此大的股票池能支持哪种假设
# - 从一张图读出，价格变动中有多大比例超过捕捉它们所需的交易成本
# - 在每只股票内部计算相关系数，衡量一天的收益有多少会延续至下一天，避免把数千只股票首尾堆成一列再算相关
# - 核实样本长度能否支持向前滚动划分，并使测试期保持未读
#
# <a id="book-reference"></a>
#
# ## 书中对应内容
#
# 第 6 章第 6.2 至 6.6 节。本笔记本读取美国股票日频面板及 `config/setup.yaml`，不写入任何文件。
#
# <a id="prerequisites"></a>
#
# ## 先修知识
#
# 除下文将定义的概念外，没有其他要求。即使读者从未构建按时点可得的股票池，也未做过向前滚动评估，这两种方法都会在首次使用时说明。

# %%
# 中文说明
# 美国股票面板案例：可行性分析。
"""US Equities Panel Case Study - Feasibility Analysis."""

import warnings
from datetime import date

import matplotlib.pyplot as plt
import pandas as pd
import polars as pl
import yaml
from IPython.display import display
from ml4t.diagnostic.splitters.calendar import TradingCalendar

from case_studies.utils.coverage import assert_sessions_complete
from case_studies.utils.feasibility import exceedance_curve, fold_timeline, panel_acf
from data import load_us_equities
from utils.cv_splits import generate_cv_splits
from utils.paths import get_case_study_dir
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

warnings.filterwarnings("ignore")

# %% tags=["parameters"]
CASE_STUDY_ID = "us_equities_panel"
START_DATE = "1990-01-01"
END_DATE = "2018-03-31"  # 归档中的最后一个交易日
MIN_PRICE = 5.0
MIN_ADV_USD = 1_000_000
ADV_WINDOW = 21

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 策略的所有假设均在 `config/setup.yaml` 声明，本笔记本直接读取这些值，避免两份定义不一致。这里有四组设置，每组都会决定下文要检验的一项条件。
#
# **如何划分历史。** 归档从 1990 年开始，到下列年份的第一季度末：
# 2018. 最后两年零一个季度为*留出期*。设计策略时不查看这段历史，以免最终评估沦为对已用同一数据调好选择的再次演练。本笔记本所有计算都使用此前的开发期，`holdout_start` 标明分界线。
#
# **策略交易什么。** 并非归档中的所有股票都可交易，筛选规则也不在 `setup.yaml` 中，而在上方参数单元中声明了三个阈值：最低价格、最低日均成交额，以及计算成交额均值的交易日数。B.2 节解释并应用各条件。`setup.yaml` 确实固定了需要建立的持仓数：排序两侧最多各五十只，所以每个策略交易日必须至少有一百只股票通过筛选。
#
# **交易成本如何假设。** 完整往返按交易金额的一定比例收费，`setup.yaml` 为每一侧给出一个范围，而非固定单点。实际采用区间中点，再乘二计入买卖两侧。同时列出另一种每股固定美分数的收费方式作为对照，B.3 节将比较两者。
#
# **预测什么。** 主要预测未来一个交易日的收益，同时设五日与二十一日变体。单日期限既决定头寸改变频率，也决定训练与验证数据间须预留多宽的间隔。

# %%
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
SETUP = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())

HOLDOUT_START = str(SETUP["evaluation"]["holdout_start"])
HOLDOUT_END = str(SETUP["evaluation"]["holdout_end"])
PRIMARY_LABEL = SETUP["labels"]["primary"]
LABEL_BUFFER = SETUP["labels"]["buffer"]
VARIANT_BUFFERS = SETUP["labels"]["variant_buffers"]
LABELS = [PRIMARY_LABEL, *SETUP["labels"]["variants"]]
HORIZONS = sorted(int(name.rsplit("_", 1)[-1].removesuffix("d")) for name in LABELS)
PRIMARY_HORIZON = int(PRIMARY_LABEL.rsplit("_", 1)[-1].removesuffix("d"))
BREADTH_FLOOR = 2 * max(SETUP["backtest"]["sweep"]["top_k_grid"][PRIMARY_LABEL])
PER_LEG_RANGE = SETUP["costs"]["per_leg_cost_bps_range"]
COST_BPS = 2 * sum(PER_LEG_RANGE) / len(PER_LEG_RANGE)
HALF_SPREADS = [c for c in SETUP["backtest"]["sweep"]["cost_grid_half_spread_usd"] if c > 0]
HALF_SPREAD_USD = HALF_SPREADS[len(HALF_SPREADS) // 2]
PER_SHARE = SETUP["costs"]["per_share"]
CALENDAR = SETUP["evaluation"]["calendar"]

# 显示文字：归档范围：`{START_DATE}` 至 `{END_DATE}`
print(f"Archive: {START_DATE} to {END_DATE}")
# 显示文字：以下各项使用的开发期：`{START_DATE}` 至 `{HOLDOUT_START}`
print(f"  Development period, used everywhere below:  {START_DATE} to {HOLDOUT_START}")
# 显示文字：本笔记本不读取的留出期：`{HOLDOUT_START}` 至 `{HOLDOUT_END}`
print(f"  Holdout, not read by this notebook:         {HOLDOUT_START} to {HOLDOUT_END}")
# 显示文字：股票池：归档中有 `{SETUP['universe']['n_assets']:,}` 只股票，每日重新筛选
print(f"Universe: {SETUP['universe']['n_assets']:,} stocks in the archive, screened down each day")
# 显示文字：某只股票当日实际收盘价须超过 `{MIN_PRICE:.0f}` 美元，过去 `{ADV_WINDOW}` 个交易日平均每天成交额须超过 `{MIN_ADV_USD / 1000000.0:.0f}` 百万美元
print(
    f"  A stock qualifies on a date when it printed above ${MIN_PRICE:.0f} and traded more than "
    f"${MIN_ADV_USD / 1e6:.0f}M a day on average over the previous {ADV_WINDOW} sessions"
)
# 显示文字：同时最多买入 `{BREADTH_FLOOR // 2}` 只并卖空 `{BREADTH_FLOOR // 2}` 只，所以每日至少需有 `{BREADTH_FLOOR}` 只合格股票才能配足仓位
print(
    f"  Up to {BREADTH_FLOOR // 2} bought and {BREADTH_FLOOR // 2} sold at once, so at least "
    f"{BREADTH_FLOOR} must qualify on a date for the book to be filled"
)
# 显示文字：成本假设：单边为交易金额的 `{PER_LEG_RANGE[0]}` 至 `{PER_LEG_RANGE[1]}` 个基点；按区间中点计算，往返为 `{COST_BPS:.0f}` 个基点
print(
    f"Assumed cost: {PER_LEG_RANGE[0]} to {PER_LEG_RANGE[1]} basis points of the money traded per "
    f"leg, so {COST_BPS:.0f} bps for a round trip at the midpoint of that band"
)
# 显示文字：对照每股计费方式：每股每边承担 `{HALF_SPREAD_USD}` 美元价差与 `{PER_SHARE}` 美元佣金
print(
    f"  Compared against a per-share charge of ${HALF_SPREAD_USD} of spread plus ${PER_SHARE} of "
    f"commission per share, per leg"
)
# 显示文字：预测期限如下：`{', '.join((f'{h} day' if h == 1 else f'{h} days' for h in HORIZONS))}`；其中 `{PRIMARY_HORIZON}` 日为主期限，并决定调仓频率。交易日历为 `{CALENDAR}`。
print(
    f"Forecast horizons: {', '.join(f'{h} day' if h == 1 else f'{h} days' for h in HORIZONS)} "
    f"ahead; the {PRIMARY_HORIZON}-day horizon is the primary one and sets how often positions "
    f"change. Trading calendar: {CALENDAR}"
)

# %% [markdown]
# <a id="a-orientation"></a>
#
# ## A. 案例概览
#
# <a id="what-the-archive-holds"></a>
#
# ### 归档包含什么
#
# 每只股票每个交易日一行，涵盖截至 2018 年第一季度期间曾交易的美国普通股，也包括中途因被收购、私有化或倒闭而停止交易者。只有包括它们，按历史某日构建的股票池才会等于当时真正存在的股票池。若归档只收录幸存者，策略回测就会获得一张当时没人能够列出的名单。
#
# 每行有两种价格。**实际报价**是交易所当日记录的价格。**复权价**将同一序列向历史回溯调整，不让拆股与派息表现为价格涨跌。例如一拆二使股价隔夜减半，却不会使任何人的财富减半，未复权收益率却会把它记为下跌一半。因此应从复权序列的变化计算收益，不能直接用实际报价的变化替代。
#
# 下文两种价格各有用途，颠倒使用在两个方向都可能悄悄出错。收益用复权序列。B.2 节的筛选用实际报价，因为某只股票在 1997 年某日是否高于五美元，是当日就能确认的事实；而该日的复权价包含之后所有公司行动的影响。
#
# <a id="why-sorting-stocks-against-each-other-is-a-strategy"></a>
#
# ### 为什么给股票相互排序可以形成策略
#
# 该策略不判断整个市场的方向。每日用某种近期表现指标给允许持有的股票排序，均分为十组，即**十分位组**，买入最高组、卖空最低组。卖出本来不持有的股票，需要先借入股票，并向出借者付费；多头没有这一成本。`setup.yaml::costs` 为借券费用作出假设。
#
# 策略押注的是排名能延续：今天靠前的股票，明天跑赢均值的可能性更高。这是否属实是第 7 章及以后要研究的问题。此处先问数据具不具备检验它的条件。
#
# 这种策略需要广度。若仅将五十只股票分成十组，每组只有五只，结果就更像五家公司的故事，难以说明排序本身。因此同一时点合格股票是否足够多，比某一只是否值得长期持有更重要。
#
# <a id="the-three-questions-this-notebook-asks"></a>
#
# ### 本笔记本提出的三个问题
#
# 1. **策略行动时，可交易股票池够宽吗？** 头寸每日变化，每日都须能在排名两端配足持仓。
# 2. **典型价格变动是否大于捕捉它所需的成本？** 往返要支付买卖两侧费用，两种计费方式对低价股票的影响截然不同。
# 3. **历史是否足够长，能进行可信评估？** 需要反复划分训练与验证窗口，同时保留完全未看的留出期。

# %% [markdown]
# <a id="b-universe-and-cost-feasibility"></a>
#
# ## B. 股票池与成本的可行性
#
# <a id="b1-load-the-data-and-look-at-the-universe"></a>
#
# ### B.1 加载数据并考察股票池
#
# 加载器读出整个归档，每只股票每个交易日一行。下方所有计算只取开发期。先核实一个基本条件：面板股票数不能超过 `setup.yaml` 声明的数量。

# %%
panel = load_us_equities(start_date=START_DATE, end_date=END_DATE)
research = panel.filter(pl.col("timestamp") < pl.lit(HOLDOUT_START).str.to_date()).sort(
    ["symbol", "timestamp"]
)

n_declared = SETUP["universe"]["n_assets"]
assert panel["symbol"].n_unique() <= n_declared, "the panel holds more stocks than setup.yaml"
# 显示文字：归档 `{panel['symbol'].n_unique():,}` 只股票，声明 `{n_declared:,}` 只；开发期 `{research['symbol'].n_unique():,}` 只股票、`{len(research):,}` 根日线、`{research['timestamp'].n_unique():,}` 个日期，截至 `{research['timestamp'].max()}`
print(
    f"{panel['symbol'].n_unique():,} stocks against {n_declared:,} declared | development period "
    f"{research['symbol'].n_unique():,} stocks, {len(research):,} daily bars, "
    f"{research['timestamp'].n_unique():,} dates, to {research['timestamp'].max()}"
)

# %% [markdown]
# 三千个股票代码只是一张名录，还算不上描述。对后文最重要的是这些股票的价格相差多远，因为 B.2 节的筛选和 B.3 节的成本比较都取决于它。表格按每只股票在开发期的实际收盘价中位数分组，并列出各价位在典型交易日有多少资金换手。
#
# 这里的*成交额*是成交股数乘以价格，因此衡量的是资金而非股数，正是流动性筛选所用的量。阅读表格时，重点是差距有多大：最便宜组的成交额只是最高价组的一小部分，以每股几美分计价的费用对它们负担很不相同。B.3 节将这一事实画成图。

# %%
price_band = (
    pl.when(pl.col("median_close_usd") < MIN_PRICE)
    .then(pl.lit(f"1. under ${MIN_PRICE:.0f}"))
    .when(pl.col("median_close_usd") < 20)
    .then(pl.lit(f"2. ${MIN_PRICE:.0f} to $20"))
    .when(pl.col("median_close_usd") < 100)
    .then(pl.lit("3. $20 to $100"))
    .otherwise(pl.lit("4. $100 and above"))
)
by_stock = research.group_by("symbol").agg(
    pl.col("close").median().alias("median_close_usd"),
    (pl.col("close") * pl.col("volume")).median().alias("turnover_usd"),
    pl.len().alias("bars"),
)
bands = (
    by_stock.with_columns(price_band.alias("price_band"))
    .group_by("price_band")
    .agg(
        pl.len().alias("stocks"),
        pl.col("median_close_usd").median().round(2).alias("median_close_usd"),
        (pl.col("turnover_usd").median() / 1e6).round(2).alias("median_turnover_musd"),
        pl.col("bars").sum().alias("daily_bars"),
    )
    .with_columns((100 * pl.col("daily_bars") / pl.col("daily_bars").sum()).round(1).alias("pct"))
    .sort("price_band")
)
with pl.Config(tbl_rows=bands.height, tbl_cols=bands.width):
    display(bands)

# %% [markdown]
# <a id="b2-how-many-stocks-the-strategy-is-allowed-to-hold-when-it-trades"></a>
#
# ### B.2 策略交易时有多少只股票可供持有
#
# 归档中某只股票在某日有记录，并不意味着当日就能买入。能否买入取决于两个门槛，两者都只使用在适用日期之前就已存在的信息。这样构建的规则称为**按时点可得（point-in-time）**。回测能否还原当时的决策，而非利用事后信息预演，区别就在这里。
#
# 第一个门槛是价格下限。股价低于几美元时，最小价格变动就占股价的很大比例。策略分散持有一百个头寸，并非押注单只股票，因此纳入这些低价股只会给组合增添噪声。基于 A 节所述的原因，判断是否达到价格下限要用当时的实际成交价。
#
# 第二个门槛是成交额下限。组合拟建立的头寸相对于当天成交额必须足够小，否则买入本身就会推高买方支付的价格。这里取近期多个交易日的平均成交额，因为单日的异常成交不足以证明某只股票能承接一个头寸。只有当窗口中的记录对应连续交易日时，算出的才是指定窗口的平均值。因此要给交易日编号，仅在股票的回看窗口连续时才允许其入选，以免复牌股票凭停牌前的成交量通过筛选。这也意味着，归档积累满一个窗口的交易日之前，筛选无法作出判断。
#
# 需要统计的是策略每个行动日各有多少只股票合格。全样本的合计数回答不了这个问题，对所有日期取平均也会掩盖策略在决定结果的那些日期能否配足仓位。

# %% [markdown]
# 先处理一个基础问题：归档有少量休市日的零星成交，但策略不可能在这些日期行动。`get_sessions` 将时间戳映射到相应交易日；日期映射回自身，代表当天交易所确实开市。依次给这些日期编号，建立交易日计数器，才使“往前二十一个交易日”真正表示交易日而非行。

# %%
dates = research.select("timestamp").unique().sort("timestamp")
mapped = pl.Series(
    TradingCalendar(CALENDAR)
    .get_sessions(pd.DatetimeIndex(dates["timestamp"].to_list(), tz="UTC"))
    .to_numpy()
).cast(pl.Date)
calendar = dates.filter(mapped == pl.col("timestamp")).with_row_index("session")

# 这项筛选能识别归档包含但交易所没开市的日期，却无法识别交易所确已开市、归档整天漏报的情形，因为根本没有相应记录可以测试。归档上游确实恰好缺少一天，即 `2017-11-08`，是 1962 至 2018 年间共 14,156 个纽约证券交易所交易日中唯一的缺口。显式声明这一天，使之后若发现第二个缺口会拒绝继续，而不是悄悄接受。
KNOWN_ABSENT_SESSIONS = [date(2017, 11, 8)]
_declared = assert_sessions_complete(
    calendar["timestamp"].to_list(),
    calendar=CALENDAR,
    known_absent=KNOWN_ABSENT_SESSIONS,
    source="01_feasibility_analysis session index",
)
# 显示文字：共 `{calendar.height:,}` 个 `{CALENDAR}` 交易日，涵盖 `{calendar['timestamp'].min()}` 至 `{calendar['timestamp'].max()}` 所有开市日，仅缺 `{_declared}`
print(
    f"{calendar.height:,} {CALENDAR} sessions, every one the exchange held between "
    f"{calendar['timestamp'].min()} and {calendar['timestamp'].max()} except {_declared}"
)

# %% [markdown]
# 筛选规则如下。`covered` 标记回看窗口连续的行，`eligible` 标记其中又同时通过价格和成交额两个门槛的行，`breadth` 统计每个可作筛选判断的日期有多少只股票合格。

# %%
dollar_volume = (pl.col("close") * pl.col("volume")).rolling_mean(ADV_WINDOW)
covered = pl.col("session") - pl.col("session").shift(ADV_WINDOW - 1) == ADV_WINDOW - 1
qualifies = pl.col("covered") & (pl.col("close") > MIN_PRICE) & (pl.col("adv") > MIN_ADV_USD)
screened = (
    research.join(calendar, on="timestamp")
    .sort(["symbol", "timestamp"])
    .with_columns(
        dollar_volume.over("symbol").alias("adv"), covered.over("symbol").alias("covered")
    )
    .with_columns(qualifies.alias("eligible"))
)
breadth = (
    screened.filter("covered")
    .group_by("timestamp")
    .agg(pl.col("eligible").sum().alias("n_eligible"))
    .sort("timestamp")
)
tradable = screened.filter("eligible")

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
# 显示文字：通过筛选的股票数
ax.plot(
    breadth["timestamp"],
    breadth["n_eligible"],
    color=COLORS["blue"],
    linewidth=0.8,
    label="stocks passing the screen",
)
# 显示文字：多空两侧合计须建立的持仓数
ax.axhline(
    BREADTH_FLOOR,
    color=COLORS["copper"],
    ls="--",
    lw=1.5,
    label="positions to fill across both sides",
)
ax.set_ylabel("Stocks passing the screen")
ax.set_ylim(0, None)
ax.legend(frameon=False, fontsize=8, loc="upper left")
# 显示文字：合格股票数远多于策略要建立的持仓数
# 显示文字：各日期达到价格与成交额门槛的股票数量
add_message_title(
    ax,
    "Far more stocks qualify than the strategy has positions to fill",
    subtitle="Stocks clearing the price and turnover thresholds, counted on each date",
)
# 显示文字：折线展示每个日期通过筛选的股票数，在样本期总体上升，2008 年危机期间急跌，之后回升至最高点，并在最后两年回落。图底部附近的水平虚线标出策略须建立的持仓数，整个样本中合格股票数都远高于它。
show_with_alt(
    fig,
    "A single line traces how many stocks pass the screen on each date across the sample. "
    "It rises steadily over the period, dips sharply in the 2008 crisis, recovers to its "
    "highest level, and falls back over the last two years. A dashed horizontal line near "
    "the bottom of the panel marks the number of positions the strategy fills, and the "
    "line stays far above it throughout.",
)

# %% [markdown]
# <a id="b3-what-a-round-trip-costs-and-what-a-move-is-worth"></a>
#
# ### B.3 一次往返成本是多少，一次价格变动又值多少
#
# `setup.yaml::costs.model` 按交易金额比例计收往返成本，并列出按股计费的对照假设，后者包括各以每股美分数计的半边价差与佣金。它们是两种不同类型的假设。按金额比例收费时，五美元与五百美元的股票承担相同费率；按每股固定美分数收费，前者相对于股价的负担则是后者的一百倍。B.1 节显示本股票池恰好横跨这样的价格区间。
#
# 下图将每股费用除以各股实际价格中位数，转换成与按比例计费相同的单位，即**基点**（百分之一的百分之一），再与声明的按比例往返费率对照。取对数纵轴是因为曲线跨越好几个数量级，这本身就是结果：一个固定的每股美分数描述不了整个股票池。

# %%
per_share_leg = HALF_SPREAD_USD + PER_SHARE
cost = (
    tradable.group_by("symbol")
    .agg(pl.col("close").median().alias("price"))
    .drop_nulls("price")
    .with_columns((2 * per_share_leg / pl.col("price") * 1e4).alias("per_share_bps"))
    .sort("per_share_bps")
)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
# 显示文字：按股计费
ax.plot(range(len(cost)), cost["per_share_bps"], color=COLORS["blue"], lw=1.6, label="per share")
# 显示文字：声明的按比例往返成本
ax.axhline(
    COST_BPS, color=COLORS["copper"], ls="--", lw=1.5, label="declared proportional round trip"
)
ax.set_yscale("log")
# 显示文字：股票按实际价格中位数从高到低排列
ax.set_xlabel("Stocks, ordered from the highest median printed price to the lowest")
# 显示文字：往返成本（基点，对数刻度）
ax.set_ylabel("Round-trip cost (bps, log scale)")
ax.legend(frameon=False, fontsize=8, loc="upper left")
# 显示文字：对低价股票，固定每股费用的相对成本高出数个数量级
# 显示文字：将配置中的每股价差与佣金折算为相对各股价格中位数的比例
add_message_title(
    ax,
    "The per-share charge costs low-priced stocks orders of magnitude more",
    subtitle="The configured per-share spread and commission over each stock's median price",
)
# 显示文字：以对数纵轴显示按基点计的往返成本，股票按实际价格中位数从高到低排列。曲线在左下角几乎垂直上升，在区间中段的大部分位置渐平，接近右端又向上急升。水平虚线是声明的按比例往返费率；曲线在约三分之二处穿过它，末端比它高出一个数量级。
show_with_alt(
    fig,
    "Round-trip cost in basis points on a logarithmic axis, against stocks ordered from "
    "the highest median printed price to the lowest. The curve climbs almost vertically "
    "out of the bottom left, flattens across most of the middle of the range, then turns "
    "up again and rises steeply at the right-hand end. A dashed horizontal line marks the "
    "declared proportional round trip; the curve crosses it about two thirds of the way "
    "along and finishes an order of magnitude above it.",
)

# %% [markdown]
# 因此，生产环境采用按交易金额比例计费的成本模型。对所有股票使用同一比例，每只股票的成本估计都会有误差，但误差幅度有限。采用统一的每股费用，低价端的成本估计则会偏差数个数量级，而宽口径筛选恰恰在低价端纳入的股票最多。
#
# 有了统一的成本线，就可以把各候选期限的价格变动放在同一坐标轴上比较。下图是**超越概率曲线**，读的是分布的右尾。对于横轴上的每个变动幅度，曲线给出全部变动中至少达到该幅度的比例。曲线与成本线交点的纵坐标，就是变动幅度超过交易成本的比例。
#
# 作图时只统计通过筛选的股票及其对应日期。策略当日无法持有的股票，即使价格发生变动，也不构成交易机会。将其计入，会高估价格变动足以覆盖交易成本的频率。
#
# 这张图展示的是忽略方向后的价格变动幅度分布，不能据此读出策略收益。变动均未保留正负号，计算中没有等到次日才入场，也没有确定头寸在行情中处于多头还是空头一侧。策略能否选对方向，是从第 7 章起要研究的问题。这里只考察价格变动是否大到值得尝试。

# %% [markdown]
# 前瞻收益须以交易日计量。某股票若停牌一周，相邻两行可能相隔五个交易日；简单向后读取五行，就会覆盖比标签定义更长的日历时段。上方构建的交易日计数器可以确定哪些行对确实相隔所声明的期限。

# %%
ahead = {h: pl.col("session").shift(-h) - pl.col("session") == h for h in HORIZONS}
returns = screened.with_columns(
    pl.when(ahead[h].over("symbol"))
    .then((pl.col("adj_close").shift(-h) / pl.col("adj_close") - 1).over("symbol"))
    .alias(f"h{h}")
    for h in HORIZONS
)
moves = returns.filter("eligible")

styles = ((COLORS["blue"], "-"), (COLORS["amber"], "-"), (COLORS["neutral"], "-."))
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
for h, (color, ls) in zip(HORIZONS, styles, strict=True):
    magnitude, fraction = exceedance_curve(moves[f"h{h}"].abs().drop_nulls().to_numpy() * 1e4)
    # 显示文字：`{h}` 日变动
    ax.plot(magnitude, fraction, color=color, ls=ls, lw=1.6, label=f"{h}-day move")
# 显示文字：往返成本
ax.axvline(COST_BPS, color=COLORS["slate"], ls=":", lw=1.8, label="round-trip cost")
ax.set_xscale("log")
ax.set_xlim(1, 2e4)
# 显示文字：绝对变动（基点，对数刻度）
ax.set_xlabel("Absolute move (bps, log scale)")
# 显示文字：至少达到该幅度的变动比例
ax.set_ylabel("Fraction of moves at least this large")
ax.legend(frameon=False, fontsize=8, loc="lower left")
# 显示文字：每个期限的大多数价格变动都大于相应交易成本
# 显示文字：按复权价计算的绝对收益，对照配置的往返成本
add_message_title(
    ax,
    "Most moves at every horizon are larger than the cost of trading them",
    subtitle="Absolute returns from the adjusted price, against the configured round trip",
)
# 显示文字：三条曲线分别表示在一日、五日与二十一日期限上，绝对变动至少达到横轴指定基点数的比例。横轴采用对数刻度。曲线均从一降至零，期限越长，曲线越靠右。竖点线标出往返成本，三条曲线在该处均仍接近面板顶部。
show_with_alt(
    fig,
    "Three curves show the fraction of absolute moves at least as large as the value on a "
    "logarithmic basis-point axis, one for each of the one-day, five-day and twenty-one-day "
    "horizons. Each falls from one to zero, and the longer the horizon the further right "
    "the curve sits. A dotted vertical line marks the round-trip cost, and all three curves "
    "are still close to the top of the panel where it stands.",
)

# %% [markdown]
# <a id="b4-how-much-of-one-days-return-carries-into-the-next"></a>
#
# ### B.4 一日收益有多少会延续到下一天
#
# 只有当个股近期表现对次日有一定指示作用，每日调仓带来的交易才值得。最简单的检验是问该股票自己的收益能否预测下一期收益。
#
# 用**自相关**衡量：即某只股票某日收益与若干日后自身收益之间的相关性。将其对间隔天数作图，可观察序列自身历史能解释多少，以及这种联系衰减得多快。
#
# 先在每只股票内部计算，再跨股票平均。把数千只股票首尾相接后求相关也会得到一个数，但每当一只股票的历史结束、下一只开始，就会将两家无关公司的收益拿来配对，结果是错的。只有至少具备一年交易日历史的股票才贡献曲线，因为寥寥几个观测算出的相关大多是噪声。阴影区显示股票间结果分散程度，零附近的带状区间则说明若收益完全不包含关于自身历史的信息，合理的随机相关可能有多大。

# %%
acf = panel_acf(
    returns,
    entity_col="symbol",
    value_col=f"h{PRIMARY_HORIZON}",
    max_lags=max(HORIZONS),
    min_obs=252,
).filter(pl.col("lag") > 0)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
# 显示文字：无信息条件下的预期范围
ax.axhspan(
    -acf["band"][0],
    acf["band"][0],
    color=COLORS["copper"],
    alpha=0.3,
    zorder=0,
    label="range expected from no information",
)
# 显示文字：股票横截面的第 10 至第 90 百分位数
ax.fill_between(
    acf["lag"],
    acf["acf_p10"],
    acf["acf_p90"],
    color=COLORS["blue"],
    alpha=0.15,
    label="10th to 90th percentile across stocks",
)
ax.bar(acf["lag"], acf["acf"], color=COLORS["blue"], width=0.6, zorder=2, label="average")
# 显示文字：两次收益相隔的天数
ax.set_xlabel("Days between the two returns")
# 显示文字：日收益自相关
ax.set_ylabel("Autocorrelation of the daily return")
ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.16))
# 显示文字：只有一日滞后超出参考带，且方向向下
# 显示文字：各股票内计算后再平均，对照无信息时的预期范围
add_message_title(
    ax,
    "Only the one-day lag clears the band, and it points down",
    subtitle="Averaged within each stock, over the range expected from no information",
)
# 显示文字：柱体给出滞后一至二十一天时的平均日收益自相关。水平阴影带是无信息时的预期范围，另一块较宽阴影表示股票间第十至第九十百分位区间。只有滞后一天的柱子向下突破无信息带；其余柱子都很短，留在带内。
show_with_alt(
    fig,
    "Bars give the average autocorrelation of the daily return at each lag from one to "
    "twenty-one days. A shaded horizontal band spans the range expected from no "
    "information, and a second, wider shaded region traces the tenth to ninetieth "
    "percentile across stocks. Only the bar at lag one reaches below the no-information "
    "band, and it points downwards; every other bar is short and sits inside it.",
)

# %%
beyond_one = acf.filter(pl.col("lag") > 1)["acf"].abs().max()
# 显示文字：滞后一天的平均自相关为 `{acf['acf'][0]:+.4f}`，参考带阈值为 `{acf['band'][0]:.4f}`，个股自相关的第 90 与第 10 百分位数之差为 `{acf['acf_p90'][0] - acf['acf_p10'][0]:.4f}`
# 在超过一天的各滞后期中，平均自相关的绝对值最大为 `{beyond_one:.4f}`，共测量 `{acf['n_entities'][0]:,}` 只股票
print(
    f"Lag one average {acf['acf'][0]:+.4f} against a band of {acf['band'][0]:.4f}, over a "
    f"per-stock 10th-90th spread of {acf['acf_p90'][0] - acf['acf_p10'][0]:.4f}\n"
    f"Largest absolute average beyond lag one {beyond_one:.4f}, measured on "
    f"{acf['n_entities'][0]:,} stocks"
)

# %% [markdown]
# 只有滞后一天的平均相关突破参考带，方向为负，意味着前一日变动有轻微的次日回吐倾向。和背后的个股差异相比，它很小，单凭这点不足以建立组合。更长的滞后全部留在带内。因此最终的排序如有信息，应来自同一天个股与其他股票之间的横截面比较，而不能仅靠自身上一日收益。
#
# <a id="b5-move-size-against-cost"></a>
#
# ### B.5 价格变动幅度与成本的比较
#
# 两个数字概括 B.3 节的图。第一，单次调仓间隔的价格绝对变动中位数除以声明的往返成本，说明典型变动是典型成本的多少倍。第二，变动超过往返成本的比例，即超越概率曲线与成本线交点的读数。
#
# 二者都不能证明策略赚了钱。上涨与下跌被同等计数，无论价格朝哪一边变动，往返两侧都要付费。能排除的只是这样一种立即失去可行性的设计：典型价格变动还小于捕捉它所需的成本。

# %%
move_bps = moves[f"h{PRIMARY_HORIZON}"].abs().drop_nulls() * 1e4
per_share = cost["per_share_bps"]
# 显示文字：声明的按比例往返成本为 `{COST_BPS:.0f}` 基点；`{PRIMARY_HORIZON}` 日绝对变动中位数为 `{move_bps.median():.0f}` 基点，即往返成本的 `{move_bps.median() / COST_BPS:.1f}` 倍，超过成本的比例为 `{(move_bps > COST_BPS).mean():.3f}`。同一股票池按股计费的往返成本从 `{per_share.min():.2f}` 至 `{per_share.max():.0f}` 基点，中位数 `{per_share.median():.1f}` 基点。
print(
    f"Declared proportional round trip {COST_BPS:.0f} bps\n"
    f"Median absolute {PRIMARY_HORIZON}-day move {move_bps.median():.0f} bps, "
    f"{move_bps.median() / COST_BPS:.1f}x that round trip, share larger than it "
    f"{(move_bps > COST_BPS).mean():.3f}\n"
    f"Per-share round trip over the same universe {per_share.min():.2f} to {per_share.max():.0f} "
    f"bps, median {per_share.median():.1f} bps"
)

# %% [markdown] tags=["results"]
# 单日绝对变动幅度的中位数为 116 个基点，是设定的往返成本 25 个基点的 4.6 倍。单日变动幅度超过该成本的比例为 0.867。若改为按股计费，同样一笔往返交易的成本在合格股票池中从最高价股票的 0.01 个基点到最低价股票的 112 个基点不等，中位数为 23.8 个基点。

# %% [markdown]
# <a id="c-design-decisions"></a>
#
# ## C. 设计决策
#
# 前面各节给出了证据。这里将证据与 `setup.yaml` 记录的选择对照，说明每项选择的依据。
#
# <a id="c1-how-often-to-rebalance"></a>
#
# ### C.1 多久调仓一次
#
# `setup.yaml::decision.cadence` 在收盘时给股票排序，下一次开盘交易。B.3 节支持以如此频率尝试交易：单日变动幅度是往返成本的数倍，成本本身不会迫使策略降低频率。B.4 节则解释为何还构建五日与二十一日排序标签。个股上一日收益几乎解释不了下一日，说明没有一个必须靠日频节奏才能抓住的迅速消退趋势；较长持有期完全可能更适合排序最终捕获的内容。
#
# <a id="c2-what-would-send-this-design-back"></a>
#
# ### C.2 哪些结果会使设计退回重做
#
# `setup.yaml::kill_conditions` 声明四个门槛，各自留到相应证据可用的阶段测量。前两个问排序到底是否有效：与随后收益在横截面上是否有关，以及计入空头借券费后，单位风险收益能否维持在下限之上。另两个问它能否在真正可交易的范围内有效：相对于交易成本，单位风险收益是否足够高；成果是否集中在流动性最低的五分之一股票中。如果是后者，策略可能只是靠建立在目标规模下无法真实取得的仓位而获得报酬。
#
# 本笔记本本可发现一种成本上的失败：典型行情幅度比捕捉它所需的往返成本更小。B.5 节测量的就是此项。第 18 章还会对实际回测成交重新测量，而不只看原始价格变动。
#
# <a id="c3-what-the-strategy-does-with-the-ordering"></a>
#
# ### C.3 策略如何使用排序
#
# `setup.yaml::mapping.class` 将合格股票分成十个等份，持有最高组多头与最低组空头。两侧都持有可利用完整顺序，底部与顶部携带同样多的排序信息；仅做多会舍弃一半。
#
# 每个持仓在所属组中平分资金。若按风险优化权重，结果将混入对股票共同变动方式的估计，便无法单独识别排序本身的贡献。第 17 章固定排序来比较不同配置方法。

# %% [markdown]
# <a id="d-walk-forward-structure"></a>
#
# ## D. 向前滚动结构
#
# <a id="d1-how-much-an-evaluation-has-to-spend"></a>
#
# ### D.1 一次评估能够使用多少样本
#
# 这样的面板看似样本庞大，但每日只调仓一次的策略，不能把每行都当独立机会。真正逐次消耗的是决策日期。在同一天扩大横截面，能够更精确地衡量当天的现象，却不会多出另一个决策日期。

# %%
eligible_per_date = breadth["n_eligible"]
# 显示文字：归档共 `{len(dates):,}` 个日期，其中 `{len(calendar):,}` 个交易日，可作筛选判断的有 `{len(breadth):,}` 个；每日合格股票平均 `{eligible_per_date.mean():.0f}` 只，最少 `{eligible_per_date.min():,}`，最多 `{eligible_per_date.max():,}`，其中低于需建立的 `{BREADTH_FLOOR}` 个仓位的日期共 `{(eligible_per_date < BREADTH_FLOOR).sum()}` 个
print(
    f"Sessions {len(calendar):,} of {len(dates):,} dates in the archive, of which the screen can "
    f"decide on {len(breadth):,}\n"
    f"Eligible stocks per date: {eligible_per_date.mean():.0f} on average, "
    f"{eligible_per_date.min():,} at the fewest, {eligible_per_date.max():,} at the widest, "
    f"below the {BREADTH_FLOOR} positions to fill on {(eligible_per_date < BREADTH_FLOOR).sum()} "
    f"of them"
)

# %% [markdown]
# <a id="d2-the-folds"></a>
#
# ### D.2 验证折
#
# 先在一段历史上拟合模型，再在紧接着的一段历史上评估，然后将这对窗口向前推进，重复操作。每组“先拟合、后评估”的训练和验证窗口叫作一个**折**。由于划分始终沿时间向前推进，这种评估称为**向前滚动验证**。
#
# 决定评估是否可信的一项细节是：预测的是未来一天的收益，故训练块末日那一行的标签使用了块结束后的价格。如果隔天直接验证，就会在模型已间接看过的数据上评分。解决办法是在训练与验证之间留出至少一个预测期限的间隔，称为**清除间隔（purging）**。宽度取自 `setup.yaml` 中的 `labels.buffer`。较长期的两个变体分别在 `labels.variant_buffers` 中声明自己的较宽间隔，每个生成验证折的阶段都按要训练的标签解析间隔。因此下方时间轴只表示主标签的设计，三个标签并非共用一套设计。
#
# 划分器收到包括留出期在内的归档日期，自行按 `evaluation.holdout_start` 应用留出期边界，后续各阶段也采用同一做法。传入的是日期而没有价格，因此上方的统计不会接触留出期的具体表现。
#
# 每折的标识由划分器生成。后续所有阶段打印这个标识，也用它当作连接键，所以这个标识就是该折贯穿整个案例的名称。若在此按行的位置另行编号，图中的“第 0 折”就可能不再是其他阶段所报告的那一折。
#
# 图中从上到下按最早窗口优先排列，所以读者目光向下移动时，时间总是向前推进，无论折标识本身如何排序；每行显示原有标识。较小标识到底属于样本哪一端取决于划分器的约定。因此下方从返回的边界读出编号方向，不把它写死。否则一旦约定改变，文字会悄悄出错，而后续各阶段仍要按这些标识连接数据。
#
# 两个断言检查这种图示尺度下看不清的条件：实际折数等于 `setup.yaml` 声明的折数，且没有验证窗口伸入留出期。图中直接使用划分器返回的边界，不另行重算，因此图与实际折不会不一致。

# %%
splits = generate_cv_splits(
    panel.select("timestamp"),
    case_study_id=CASE_STUDY_ID,
    label_buffer=LABEL_BUFFER,
    date_col="timestamp",
)
last_val = max(split["val_end"] for split in splits)
assert len(splits) == SETUP["evaluation"]["n_splits"], "fold count differs from setup.yaml"
assert str(last_val.date()) < HOLDOUT_START, "a fold reaches into the holdout"
# 根据边界读出编号方向：对照训练窗口最早开启的折，以及验证窗口最晚结束的折。
_by_date = sorted(splits, key=lambda split: split["train_start"])
_earliest_fold, _latest_fold = _by_date[0]["fold"], _by_date[-1]["fold"]
_direction = (
    "ascend with time" if _earliest_fold < _latest_fold else "descend as the folds move forward"
)
# 显示文字：共 `{len(splits)}` 折，每折训练期 `{SETUP['evaluation']['train_size']}`、验证期 `{SETUP['evaluation']['val_size']}`，清除间隔由 labels.buffer 指定为 `{LABEL_BUFFER}`；各变体声明 `{', '.join((f'{k} at {v}' for (k, v) in VARIANT_BUFFERS.items()))}`。折标识 `{_direction}`：最早窗口为第 `{_earliest_fold}` 折，留出期前最后窗口为第 `{_latest_fold}` 折。末次验证结束于 `{last_val.date()}`，留出期始于 `{HOLDOUT_START}`。
print(
    f"{len(splits)} folds | training {SETUP['evaluation']['train_size']} and validation "
    f"{SETUP['evaluation']['val_size']} each, purged by labels.buffer {LABEL_BUFFER}; the variants "
    f"declare {', '.join(f'{k} at {v}' for k, v in VARIANT_BUFFERS.items())}\n"
    f"Fold ids {_direction}: the earliest window is fold {_earliest_fold} and the last one before "
    f"the holdout is fold {_latest_fold}\n"
    f"Last validation ends {last_val.date()}, the holdout opens {HOLDOUT_START}"
)

fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"])
fold_timeline(ax, splits, holdout=(HOLDOUT_START, HOLDOUT_END))
# 显示文字：日期
ax.set_xlabel("Date")
# 显示文字：各折向前滚动，并在留出期之前停止
# 显示文字：边界直接采用 generate_cv_splits 返回的结果；`{LABEL_BUFFER}` 的清除间隔只有一个交易日，在图中窄到看不见
add_message_title(
    ax,
    "Folds roll forward and stop short of the holdout",
    subtitle=f"Boundaries as generate_cv_splits returned them; the {LABEL_BUFFER} purge is one "
    "session and too narrow to see",
)
# 显示文字：每行一个向前滚动折，从上到下按时间先后排列。最上方是最早的第 `{_earliest_fold}` 折，最下方是留出期前最后的第 `{_latest_fold}` 折。每行由较长深色训练条和紧随其后的较短浅色验证条组成。向下看，两个条形同时向后推移，展示窗口如何沿样本向前滚动。右端阴影为留出期，没有任何折的验证条伸入其中。
show_with_alt(
    fig,
    "One horizontal row per walk-forward fold, drawn earliest-first down the axis so the top row "
    f"is the earliest window and the bottom row the last one before the holdout: fold "
    f"{_earliest_fold} at the top and fold {_latest_fold} at the bottom. Each row is a long dark "
    "training bar followed immediately by a short lighter validation bar. Reading downward, both "
    "bars shift later in time, so the folds roll forward across the sample. A shaded holdout "
    "block stands at the right-hand edge, and no fold's validation bar reaches it.",
)

# %% [markdown]
# <a id="e-what-this-notebook-hands-on"></a>
#
# ## E. 本笔记本移交什么
#
# 没有输出文件。B.2 节的筛选是针对面板的规则；后续笔记本会在各自处理的行上应用规则，无需从此处读取某张名单。

# %% [markdown]
# <a id="f-what-the-evidence-says-about-each-setting"></a>
#
# ## F. 各项设置背后的证据
#
# 每个设置占一行，给出支撑它的证据，以及读者用自己的数据时应在什么条件下作不同选择。
#
# | 设置 | 证据 | 何时应另作选择 |
# |---|---|---|
# | `universe.n_assets` | B.1 将归档与声明数量比较，B.2 统计每个日期通过筛选的股票数 | 合格股票数量不足以配足排序两端的仓位时 |
# | `costs.model` | B.3 将按股收费换算为相同单位，并在整个股票池上绘图 | 可以用各股票各时期的实际报价代替假设，或价格不再跨越多个数量级时 |
# | `decision.cadence`、`labels.primary` | B.3 比较变动幅度与成本，B.4 测量日收益的延续程度，B.5 计算两者比值 | 变动不再足以覆盖往返成本，或更长期限的收益增益超过所节省的交易成本时 |
# | `evaluation.n_splits` | D.1 可用的决策日期，D.2 验证折边界 | 在留出期前再也排不下所需验证折时 |

# %%
# 显示文字：universe.n_assets 为 `{SETUP['universe']['n_assets']:,}`，各决策日合格股票为 `{eligible_per_date.min():,}` 至 `{eligible_per_date.max():,}` 只，需配足 `{BREADTH_FLOOR}` 个仓位；costs.model 为 `{SETUP['costs']['model']}`，往返 `{COST_BPS:.0f}` 基点；decision.cadence 为 `{SETUP['decision']['cadence']}`，labels.primary 为 `{PRIMARY_LABEL}`；evaluation.n_splits 为 `{SETUP['evaluation']['n_splits']}`，实际生成 `{len(splits)}` 折，最后验证结束于 `{last_val.date()}`，未触及留出期
print(
    f"universe.n_assets {SETUP['universe']['n_assets']:,}, eligible per decision date "
    f"{eligible_per_date.min():,} to {eligible_per_date.max():,} against {BREADTH_FLOOR} positions "
    f"to fill\n"
    f"costs.model {SETUP['costs']['model']}, round trip {COST_BPS:.0f} bps | decision.cadence "
    f"{SETUP['decision']['cadence']} | labels.primary {PRIMARY_LABEL}\n"
    f"evaluation.n_splits {SETUP['evaluation']['n_splits']}, generated {len(splits)}, last "
    f"validation ends {last_val.date()}, holdout untouched"
)

# %% [markdown] tags=["results"]
# 通过筛选的股票数最少 290 只、最多 2,693 只；相比之下，多空两侧总计仅需 100 个头寸。凡是筛选能作出判断的日期，都没有低于这一需求。按声明设计生成了十六折，最后验证窗口结束于 2015-12-30，留出期未被查看。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **根据决策适用日期之前就已存在的信息，确定策略当日可以持有哪些股票。** 一次性对整个样本做筛选，选中的恰好是事后看来始终保持流动性的股票。在这样的股票池上回测，评估的是当时无人能作出的选择。
# 2. **用复权价格序列计算收益，用当时的实际报价筛选股票。** 未复权收益会把一拆二记成价格下跌一半，而某个历史日期的复权价使用了那之后发生的公司行动信息。
# 3. **按交易日计数，不能只数数据行。** 个股的行只对应它实际有交易的日期。只有在回看期间的每个交易日该股都有交易，回溯固定行数才等于回溯同样多的交易日。停牌、暂停交易或较晚上市都会打破这一对应关系。
# 4. **采用每股成本假设前，先对照股价分布进行检查。** 固定的每股美分数占各只股票股价的比例不同。如果股票池的价格跨度达到两个数量级，统一的每股费用在低价端也会产生同等倍数的偏差。
# 5. **计算面板自相关时，先在各实体内部计算，再取平均。** 将多个实体首尾相接成一条序列，会把不同实体交界处的配对也算进去。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 归档止于 2018 年第一季度，因此留出期已是最近的可用历史，此后没有数据可供核验。
# - 所有股票在所有日期都使用同一个按比例计费的成本假设。2001 年报价十进制化之前，买卖价差比之后宽得多。`setup.yaml::costs.era_dependent` 记录了这一点，但计算中没有应用这一差异。
# - 空头借券费采用固定年费率。实际费率随股票和时间而变，借券费上涨的恰恰是最多人想卖空的股票。
# - 价格和成交额门槛均为固定美元金额，未经通胀调整，因此样本初期的筛选比末期更严格。
#
# **下一步**：在这一开发期内构建各个设定预测期限的标签。
