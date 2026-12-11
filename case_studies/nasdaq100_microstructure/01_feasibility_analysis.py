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
# <a id="nasdaq-100-microstructure-feasibility-analysis"></a>
#
# # NASDAQ-100 市场微观结构：可行性分析
#
# 构建交易策略之前，值得先问一句：现有数据究竟能否支撑这样的策略？
# 本笔记本只考察这个问题，不拟合模型，也不做预测。
#
# `config/setup.yaml` 描述了待检验的策略。它交易 NASDAQ-100 指数成分股，每十五分钟排序一次，持有排名两端的股票，直到下一次排序。该文件规定了交易哪些股票、其中哪些股票的交易成本足够低而值得持有、多久调仓一次、一笔交易的成本是多少，以及如何划分历史数据，分别用于策略设计和测试。本笔记本用数据逐项检验这些假设，并报告检验结果。
#
# 难点在于成本。十五分钟内的价格变动与捕捉这一变动的交易成本处于同一数量级，因此成本估计高出一倍或低估一半，就会改变结论。这也是本笔记本在成本测量上花费篇幅最多的原因。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本笔记本后，你将能够：
#
# - 将买卖报价的价差换算为每只股票的往返交易成本，并理解为什么一个平均成本无法代表横截面的任何一端
# - 统计策略在每个调仓时点可持有的股票数量，并与投资组合参数网格要求的数量比较
# - 当各股成本不同时，将每次价格变动幅度除以对应股票的成本，从而比较变动幅度与成本
# - 在每只股票内部计算相关性，判断上一次价格变动是否对下一次有预测价值，避免把各股序列首尾相接后计算相关性
# - 检查历史数据的滚动前推划分能否在现有样本中完成，并确保测试期数据未被读取
#
# <a id="book-reference"></a>
#
# ## 对应书中章节
#
# 第 6 章，第 6.2-6.6 节。本笔记本读取 AlgoSeek 分钟 K 线和 `config/setup.yaml`，并写出逐股成本数据，供后续回测按股计费。
#
# <a id="prerequisites"></a>
#
# ## 预备知识
#
# 下文会介绍所需的全部概念。即使读者从未使用过报价数据，也未曾为滚动前推评估划分样本，都可以在这两项内容首次出现时读到相应说明。

# %%
# 中文说明
# NASDAQ-100 市场微观结构案例研究 - 可行性分析。
"""NASDAQ-100 Microstructure Case Study - Feasibility Analysis."""

import warnings

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import yaml
from IPython.display import display

from case_studies.utils.feasibility import exceedance_curve, fold_timeline, panel_acf
from data import load_nasdaq100_bars
from utils.cv_splits import generate_cv_splits
from utils.paths import get_case_study_dir
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

warnings.filterwarnings("ignore")

# %% tags=["parameters"]
CASE_STUDY_ID = "nasdaq100_microstructure"
START_DATE = "2020-01-01"
MAX_SYMBOLS = 0  # 0 表示加载声明的整个股票池；正值表示按确定性规则选取子集

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 策略的全部假设都在 `config/setup.yaml` 中声明。本笔记本直接读取这些值，无须重复设置，因此两处的取值始终一致。这里涉及四组设置，每组都决定了下文要检验的一项内容。
#
# **如何划分历史数据。** 样本从 2020 年初延续到 2021 年底。最后六个月作为*留出集*：设计策略时不查看这段历史，这样最终在这段数据上评估策略时，就不会只是在同一批数据上重演已经调优的选择。下文的 `load_bars` 将每个数据框都截在 `holdout_start` 之前，因此本笔记本的各项测量都接触不到留出集。
#
# **策略交易哪些股票。** `setup.yaml` 列出指数成分股，又在 `universe.cost_feasible` 下列出一个较小的子集，其中股票的成本足够低，适合按这一频率交易。验证期和留出集各自的子集分别预先固定。第二份名单规定了本案例中哪些股票可以持有，B.2 节和 B.5 节以它为依据，而非使用完整名单。策略同时持有排名两端的股票，每侧最多 20 只，因此每次调仓时至少需要 40 只合格股票同时有报价。
#
# 完整名单只遵循一条规则：**一只股票只有在 `holdout_start` 之前至少有一个交易日的数据，才能进入股票池。** 档案收录的股票比这更多。有些股票到留出期才首次出现报价。只在留出期出现的股票既没有数据可供模型拟合，也没有价差记录在本笔记本写出的留出期前流动性数据中。如果在留出集回测中交易这只股票，采用的成本就从未针对该股实测过。B.1 节用断言双向核对声明的名单与档案。这样，交付的数据只要新增或少了一只股票，笔记本就会停止运行，避免下文所有横截面统计量在不知不觉中改变。
#
# **策略何时可以交易。** `decision.bar_frequency` 将决策时点设在每根十五分钟 K 线收盘时，`execution_delay` 则将相应交易安排在下一根 K 线内。若给一根 K 线评分后又按该根 K 线的收盘价交易，策略就能按评分时已经用过的价格成交，因此这里明确规定了执行延迟。
#
# **假设一笔交易的成本是多少。** 往返交易的买入和卖出两侧都要支付两项成本：按股收取的佣金，以及最高买价和最低卖价之差的一半。两项成本均以美元计，B.3 节将其换算为基点，只有这样才能与价格变动幅度比较。

# %%
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
SETUP = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())

HOLDOUT_START = str(SETUP["evaluation"]["holdout_start"])
HOLDOUT_END = str(SETUP["evaluation"]["holdout_end"])
PRIMARY_LABEL = SETUP["labels"]["primary"]
DECLARED_SYMBOLS = set(SETUP["universe"]["symbols"])
BREADTH_FLOOR = 2 * max(max(grid) for grid in SETUP["backtest"]["sweep"]["top_k_grid"].values())
PER_SHARE_USD = float(SETUP["costs"]["per_share"])
FRICTION_FLOOR_BPS = float(SETUP["costs"]["friction_floor_bps"])
COST_FEASIBLE = SETUP["universe"]["cost_feasible"]["validation"]
CADENCE = f"{SETUP['decision']['bar_frequency'].split('_')[0]}m"
LABEL_BUFFER = SETUP["labels"]["buffer"]
# 这里取计算结果所用的时间跨度，不取清除缓冲期。两者在这里相差一根 K 线，因为标签要读取其标称时距之后一根 K 线的报价。如果取缓冲期，图中标为 5、15 和 60 的轴标签实际对应的就会是 6、16 和 61 分钟。
HORIZONS = sorted({int(h.rstrip("min")) for h in SETUP["labels"]["horizons"].values()})
WINDOW = {
    "start_date": START_DATE,
    "end_date": HOLDOUT_START,
    "max_symbols": MAX_SYMBOLS,
    "symbols": sorted(DECLARED_SYMBOLS),
}

# 显示文字：样本：`{START_DATE}` 至 `{HOLDOUT_END}`
print(f"Sample: {START_DATE} to {HOLDOUT_END}")
# 显示文字：开发期（下文各处均使用）：  `{START_DATE}` 至 `{HOLDOUT_START}`
print(f"  Development period, used everywhere below:  {START_DATE} to {HOLDOUT_START}")
# 显示文字：留出集（本笔记本不读取）：         `{HOLDOUT_START}` 至 `{HOLDOUT_END}`
print(f"  Holdout, not read by this notebook:         {HOLDOUT_START} to {HOLDOUT_END}")
# 显示文字：股票池：声明了 `{len(DECLARED_SYMBOLS)}` 只指数成分股
print(f"Universe: {len(DECLARED_SYMBOLS)} index constituents declared")
# 显示文字：其中 `{len(COST_FEASIBLE)}` 只股票因交易成本足够低，已被列入固定的验证期交易名单。每侧最多持有 `{BREADTH_FLOOR // 2}` 只，因此每根决策 K 线上至少需要 `{BREADTH_FLOOR}` 只股票同时有报价，才能配齐多空两侧的头寸
print(
    f"  {len(COST_FEASIBLE)} of them are frozen as cheap enough to trade in validation, and up to "
    f"{BREADTH_FLOOR // 2} are held per side, so at least {BREADTH_FLOOR} must be quoting at a "
    f"decision bar to fill both legs"
)
# 显示文字：决策 K 线：每 `{CADENCE}` 决策一次，在下一根 K 线内下单
print(f"Decision bars: every {CADENCE}, with the trade placed in the following bar")
# 显示文字：假设成本：买卖每侧均按每股 $`{PER_SHARE_USD}` 收取佣金，另加报价价差的一半；设定的交易摩擦成本下限为 `{FRICTION_FLOOR_BPS:.0f}` 个基点
print(
    f"Assumed cost: ${PER_SHARE_USD} per share in commission, plus half the quoted spread on each "
    f"side, against a declared friction floor of {FRICTION_FLOOR_BPS:.0f} bps"
)
# 显示文字：预测时距：向前预测 `{', '.join((f'{h} minutes' for h in HORIZONS))}`；主标签为 `{PRIMARY_LABEL.rsplit('_', 1)[1]}`，其缓冲期 `{LABEL_BUFFER}` 决定训练期与验证期之间的间隔
print(
    f"Forecast horizons: {', '.join(f'{h} minutes' for h in HORIZONS)} ahead; "
    f"{PRIMARY_LABEL.rsplit('_', 1)[1]} is the primary label and its {LABEL_BUFFER} buffer sets "
    f"the gap that separates training from validation"
)


# %%
def load_bars(frequency: str = "1m") -> pl.DataFrame:
    # 中文说明
    # 开发窗口内有报价的 K 线，附买卖报价中点。
    """Quoted bars over the development window, with the quote midpoint attached."""
    return (
        load_nasdaq100_bars(frequency=frequency, include_quotes=True, **WINDOW)
        .filter(
            pl.col("timestamp") < pl.lit(HOLDOUT_START).str.to_datetime(),
            pl.col("bid_close") > 0,
            pl.col("ask_close") >= pl.col("bid_close"),
        )
        .select(
            "timestamp",
            "symbol",
            "close",
            session=pl.col("timestamp").dt.date(),
            mid=(pl.col("bid_close") + pl.col("ask_close")) / 2,
            half_spread_usd=(pl.col("ask_close") - pl.col("bid_close")) / 2,
        )
        .sort(["symbol", "timestamp"])
    )


# %% [markdown]
# <a id="a-orientation"></a>
#
# ## A. 概览
#
# <a id="what-the-data-is-and-the-two-prices-in-it"></a>
#
# ### 数据内容与其中的两种价格
#
# 在任一时刻，一只上市股票都有两个报价。*买价*是市场上公开挂出的最高买入价，*卖价*（offer，也称 ask）是挂出的最低卖出价。两者合称*报价*。汇总美国各交易所最优买卖报价的数据流称为 NBBO，即全国最优买卖报价。要立即买入，就得支付卖价；要立即卖出，就只能收到买价。因此两者之差，即*价差*，就是成交后立即反向交易的成本，其中一半可归到交易的一侧。
#
# 市场上最接近单一代表价格的是买卖报价的*中点*。这一点很重要，因为最近成交价并不具备这种代表性：如果上一笔按买价成交，下一笔按卖价成交，看起来价格动了，实际上报价并没有变。因此成交价序列会呈现锯齿状波动，而报价中点不会出现这种波动。下文所有收益率都按报价中点计算，所有成本都根据报价计算。
#
# <a id="why-ranking-names-every-fifteen-minutes-is-a-strategy-at-all"></a>
#
# ### 为什么每十五分钟给股票排序就能构成策略
#
# 策略不判断大盘方向。每十五分钟，它根据某个衡量近期表现的指标，把允许持有的股票排序，买入排名靠前的股票，卖空排名靠后的股票，到下一次排序时平仓。同时持有两端，可以抵消整个市场的共同变动，因此策略押注的是股票间的相对排名，而非市场方向。
#
# 难点来自这一时距下价格变动与成本的数量关系。十五分钟内，一只典型的 NASDAQ-100 成分股价格变动几十个基点，一次往返交易则要花费几个基点。两者足够接近，以至于策略是否可行取决于它交易哪些股票，B.3 节正是要逐股测量这笔成本。
#
# <a id="the-three-questions-this-notebook-asks"></a>
#
# ### 本笔记本要回答的三个问题
#
# 1. **策略交易时，股票池中是否确实有足够的股票可选？** 策略每十五分钟调仓一次，因此在每根这样的 K 线上，都要有足够多的合格股票同时报价，才能配齐多空两侧的头寸。
# 2. **典型的价格变动幅度是否超过捕捉这次变动的成本？** 这里逐股实测成本，因为同样是一美分的价差，对股价 $25 和 $500 的股票而言，相对成本相差很大。
# 3. **历史数据是否足以做出可靠评估？** 在不动用留出集的前提下，要有足够的数据多次划分训练期和验证期。

# %% [markdown]
# <a id="b-universe-and-cost-feasibility"></a>
#
# ## B. 股票池与交易成本的可行性
#
# <a id="b1-load-the-data-and-look-at-the-universe"></a>
#
# ### B.1 加载数据并考察股票池
#
# 数据加载器为每只股票的每一分钟返回一行，包含该分钟的最后成交价，以及分钟结束时的买价和卖价。在开始任何计算前，先检查两点：声明的名单是否与按规则可以纳入的股票集合完全一致，以及是否存在买卖价倒挂或报价非正的情况，因为倒挂报价的中点不能代表价格。
#
# 第一项检查要双向进行。如果名单里有一只股票在档案中从未出现报价，面板就会比后文各节假定的少一列。反过来，如果档案里有一只股票在留出期之前就有报价，却*未被*列入名单，它就会未经选择而悄然进入每个横截面、每次排名和流动性统计。此前正是因为只核对了第一个方向，才会按一份只有 114 只股票的名单读入了含 123 只股票的数据。

# %%
eligible = (
    set(
        load_nasdaq100_bars(start_date=START_DATE, end_date=HOLDOUT_START, lazy=True)
        .filter(pl.col("timestamp") < pl.lit(HOLDOUT_START).str.to_datetime())
        .select("symbol")
        .unique()
        .collect()["symbol"]
    )
    if not MAX_SYMBOLS
    else DECLARED_SYMBOLS
)
assert eligible == DECLARED_SYMBOLS, (
    f"declared but never quoted before {HOLDOUT_START}: {sorted(DECLARED_SYMBOLS - eligible)}; "
    f"quoted before {HOLDOUT_START} but not declared: {sorted(eligible - DECLARED_SYMBOLS)}"
)

minute_bars = load_bars()
# 显示文字：`{minute_bars['symbol'].n_unique()}` 只股票，共 `{len(minute_bars):,}` 条分钟报价记录，时间从 `{minute_bars['timestamp'].min()}` 至 `{minute_bars['timestamp'].max()}`
print(
    f"{minute_bars['symbol'].n_unique()} symbols, {len(minute_bars):,} quoted minutes, "
    f"{minute_bars['timestamp'].min()} to {minute_bars['timestamp'].max()}"
)

# %% [markdown]
# 列出一百来个股票代码，还看不出这些股票有何差别。对这项策略而言，股价水平很重要，因为价差以美分报价：同样一美分的价差，对股价 $25 的股票相当于四个基点，对股价 $200 的股票却只有半个基点。下表按股价区间划分股票池，分别列出各区间的典型报价价差有多少美分、折合多少基点，以及该区间有多少只股票入选了预先固定的合格名单。
#
# 请对照阅读两列价差。以美分计的价差随股价上升而急剧扩大，这是最小报价单位固定、而高价股的绝对报价价差更宽所致。只有以基点计的价差才可与收益率比较。它并未随着股价上升而相应地一路下降，而是在股价区间的中段最低、两端较高。因此，股价只是决定一只股票交易成本高低的因素之一。这也是 B.3 节逐股测量成本，而不按各股价格去换算同一个平均值的原因。

# %%
PRICE_BANDS = [50.0, 100.0, 250.0]
band_label = (
    pl.when(pl.col("mean_price") < PRICE_BANDS[0])
    .then(pl.lit(f"1  under ${PRICE_BANDS[0]:.0f}"))
    .when(pl.col("mean_price") < PRICE_BANDS[1])
    .then(pl.lit(f"2  ${PRICE_BANDS[0]:.0f} to ${PRICE_BANDS[1]:.0f}"))
    .when(pl.col("mean_price") < PRICE_BANDS[2])
    .then(pl.lit(f"3  ${PRICE_BANDS[1]:.0f} to ${PRICE_BANDS[2]:.0f}"))
    .otherwise(pl.lit(f"4  over ${PRICE_BANDS[2]:.0f}"))
)
by_symbol = minute_bars.group_by("symbol").agg(
    mean_price=pl.col("close").mean(),
    median_half_spread_usd=pl.col("half_spread_usd").median(),
    median_half_spread_bps=(pl.col("half_spread_usd") / pl.col("mid") * 1e4).median(),
)
bands = (
    by_symbol.with_columns(band_label.alias("price_band"))
    .group_by("price_band")
    .agg(
        symbols=pl.len(),
        eligible=pl.col("symbol").is_in(COST_FEASIBLE).sum(),
        median_price_usd=pl.col("mean_price").median().round(0),
        median_half_spread_cents=(pl.col("median_half_spread_usd") * 100).median().round(2),
        median_half_spread_bps=pl.col("median_half_spread_bps").median().round(2),
    )
    .sort("price_band")
)
with pl.Config(tbl_rows=bands.height, tbl_cols=bands.width, tbl_width_chars=200):
    display(bands)

# %% [markdown]
# <a id="b2-how-many-names-the-strategy-is-allowed-to-hold-when-it-rebalances"></a>
#
# ### B.2 调仓时有多少只股票可供策略持有
#
# 只统计整个样本里一共有多少只股票，会掩盖这类策略必须回答的问题：*到了必须做选择的那一刻*，究竟有多少只股票可选？图中绘出两条计数曲线，分别统计声明的股票池，以及 `universe.cost_feasible` 为验证期预先固定的合格子集。真正构成约束的是第二条，因为策略只能持有这些股票。参考线表示 `backtest.sweep.top_k_grid` 中最大配置的要求：多空每侧各二十个头寸，因此需要四十只合格股票同时有报价。
#
# 如果合格股票数量跌破参考线，策略就无法配齐设定的组合。图后的输出列出发生这种情况的日期，读者可以据此核查，究竟是当时市场上有报价的股票确实变少了，还是 K 线划分方式造成的假象。

# %%
decision_bars = load_bars(CADENCE)
breadth = (
    decision_bars.group_by("timestamp")
    .agg(declared=pl.len(), screened=pl.col("symbol").is_in(COST_FEASIBLE).sum())
    .sort("timestamp")
)
thin = breadth.filter(pl.col("screened") < BREADTH_FLOOR)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ts = breadth["timestamp"]
# 显示文字：声明的股票池
ax.plot(ts, breadth["declared"], color=COLORS["neutral"], lw=0.6, label="declared universe")
# 显示文字：可持有的合格股票
ax.plot(ts, breadth["screened"], color=COLORS["blue"], lw=0.6, label="eligible to hold")
# 显示文字：最大组合所需股票数
ax.axhline(
    BREADTH_FLOOR, color=COLORS["copper"], ls="--", lw=1.5, label="names the largest book needs"
)
ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
# 显示文字：决策 K 线上有报价的股票数
ax.set_ylabel("Symbols quoting at the decision bar")
ax.legend(frameon=False, fontsize=8, loc="center left")
# 显示文字：各决策时点有报价的合格股票均超过所需的 40 只，最多多出 10 只，相当于最低要求的四分之一
# 显示文字：每根决策 K 线上有报价的股票数：声明的股票池与预先固定的合格名单对比
add_message_title(
    ax,
    "The eligible book clears the floor, with a quarter of its names to spare",
    subtitle="Symbols quoting per decision bar, declared universe against the frozen eligible list",
)
# 显示文字：两条曲线贯穿整个样本期，分别表示每根决策 K 线上，声明的股票池和预先固定的合格名单中有报价的股票数。水平参考线位于四十只股票处，表示配齐最大组合所需的数量。
show_with_alt(
    fig,
    "Two lines across the sample: the count of declared names quoting at each decision bar, and the count from the frozen eligible list, against a horizontal line at the forty names the largest book has to fill.",
)
_thin_dates = thin["timestamp"].dt.date().unique().sort().to_list()
# 显示文字：每根 K 线上，声明的股票中有 `{breadth['declared'].min()}` 至 `{breadth['declared'].max()}` 只有报价，成本符合要求的有 `{breadth['screened'].min()}` 至 `{breadth['screened'].max()}` 只；合格股票数低于 `{BREADTH_FLOOR}` 只这一下限的有 `{len(thin)}` 根 K 线，总计 `{len(breadth):,}` 根
# 显示文字：，均出现在
print(
    f"Declared {breadth['declared'].min()} to {breadth['declared'].max()} per bar, cost-feasible "
    f"{breadth['screened'].min()} to {breadth['screened'].max()}; under the floor of "
    f"{BREADTH_FLOOR} on {len(thin)} of {len(breadth):,} bars"
    + (", all on " + ", ".join(str(d) for d in _thin_dates) if _thin_dates else "")
)

# %% [markdown]
# <a id="b3-what-a-round-trip-costs-symbol-by-symbol"></a>
#
# ### B.3 逐股测量往返交易成本
#
# `setup.yaml::costs` 在买卖每一侧均收取按股计算的佣金，再加上报价价差的一半。两项都是美元金额，只有除以股价之后才能与收益率比较。B.1 节的表格已说明这一点，本节进一步为每只股票算出一个成本值。一次*往返交易*是指先买入、随后卖出，因此两项费用都要各付两次，最终按成交价格的基点数表示。
#
# 图中每根柱代表一只股票，从成本最低排到最高，以便直接看出分布形状。图中还画了两条参考线：一条是整个股票池的成本中位数，另一条是 `costs.friction_floor_bps`，即 `setup.yaml` 为乐观情形设定的成本水平。深色柱代表 `universe.cost_feasible` 中预先固定的合格名单。筛选这份名单时使用的是同一指标，但测量窗口在验证期开始前就已结束，因此深色柱应集中在低成本端，却不一定恰好是最左边的五十根。
#
# 与 B.2 节和 B.5 节不同，这里画出了整个股票池，因为要看清合格名单的筛选界线，就必须同时看到哪些股票被筛掉了。

# %%
spread_bps = pl.col("half_spread_usd") / pl.col("mid") * 1e4
rt_cost = 2 * pl.col("median_half_spread_bps") + 2e4 * PER_SHARE_USD / pl.col("mean_price")
liquidity_profile = (
    minute_bars.group_by("symbol")
    .agg(
        median_half_spread_usd=pl.col("half_spread_usd").median(),
        median_half_spread_bps=spread_bps.median(),
        mean_price=pl.col("close").mean(),
    )
    .with_columns(rt_cost_bps_median=rt_cost)
    .sort("rt_cost_bps_median")
    .with_row_index("cost_rank", offset=1)
)
cost = liquidity_profile["rt_cost_bps_median"]
UNIVERSE_COST_BPS = float(cost.median())

tone = (COLORS["blue"], COLORS["silver_muted"])
bars = np.where(liquidity_profile["symbol"].is_in(COST_FEASIBLE), *tone)
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.bar(liquidity_profile["cost_rank"], cost, color=bars, width=1.0)
# 显示文字：股票池成本中位数
ax.axhline(UNIVERSE_COST_BPS, color=COLORS["copper"], ls="--", lw=1.5, label="universe median")
# 显示文字：设定的交易摩擦成本下限
ax.axhline(
    FRICTION_FLOOR_BPS, color=COLORS["amber"], ls=":", lw=1.5, label="declared friction floor"
)
ax.set_xlim(0, len(liquidity_profile) + 1)
# 显示文字：股票（按实测往返交易成本排序）
ax.set_xlabel("Symbols, ordered by measured round-trip cost")
# 显示文字：往返交易成本（基点）
ax.set_ylabel("Round-trip cost (bps)")
ax.legend(frameon=False, fontsize=8)
# 显示文字：统一成本既不能代表股票池的低成本端，也不能代表高成本端
# 显示文字：各股往返交易成本，深色柱表示允许持有的股票
add_message_title(
    ax,
    "One cost level fits neither end of this universe",
    subtitle="Round trip per symbol; the names eligible to hold are the dark bars",
)
# 显示文字：每根柱代表一只股票，按往返交易成本从低到高排列，合格股票以深色表示。两条水平线分别标出整个股票池的成本中位数和设定的交易摩擦成本下限。
show_with_alt(
    fig,
    "One bar per symbol, ordered from the tightest round-trip cost to the widest, with the eligible names drawn dark and horizontal lines at the universe median and at the declared friction floor.",
)

# %% [markdown]
# <a id="b4-whether-the-last-move-says-anything-about-the-next"></a>
#
# ### B.4 上一次价格变动能否为下一次提供信息
#
# 只有在一根决策 K 线上观察到的信息对下一根仍有用，每十五分钟调仓一次才值得为此交易。最省事的检验是看最近一次价格变动本身是否有延续性。回答这个问题的统计量是*自相关系数*，即一个序列与其自身滞后一定根数 K 线后的序列之间的相关系数。相隔的 K 线根数称为滞后阶数。
#
# 计算时的两项选择会影响答案。首先，在每只股票内部计算自相关系数，再取平均值。如果把所有股票首尾相接拼成一个序列再计算相关性，测到的主要会是一只股票的历史结束、另一只股票的历史开始时的衔接。其次，只在同一交易日内计算，且只考察四个滞后阶数。再往前追溯，大多数配对就会把一个交易日的尾盘与下一个交易日的开盘连在一起，中间相隔十七个小时，而滞后阶数并不反映这段间隔。
#
# 阴影带表示各股之间的差异有多大，水平色带表示在当前样本量下，相关系数与零无法区分的范围。

# %%
decision_returns = decision_bars.with_columns(
    ret=pl.col("mid").pct_change().over(["symbol", "session"])
).drop_nulls("ret")
acf = panel_acf(decision_returns, entity_col="symbol", value_col="ret", max_lags=4)[1:]

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
# 显示文字：无预测信息时的预期范围
ax.axhspan(
    -acf["band"][0],
    acf["band"][0],
    color=COLORS["copper"],
    alpha=0.3,
    zorder=0,
    label="range expected from no information",
)
# 显示文字：各股的第 10 至第 90 百分位数
ax.fill_between(
    acf["lag"],
    acf["acf_p10"],
    acf["acf_p90"],
    color=COLORS["blue"],
    alpha=0.15,
    label="10th to 90th percentile across symbols",
)
ax.bar(acf["lag"], acf["acf"], color=COLORS["blue"], width=0.4)
ax.set_xticks(acf["lag"])
# 显示文字：两个收益率之间相隔的决策 K 线根数
ax.set_xlabel("Decision bars between the two returns")
# 显示文字：个股收益率与其自身历史收益率的相关系数
ax.set_ylabel("Correlation with the symbol's own past")
ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.18))
# 显示文字：收益率本身没有对下一根决策 K 线仍然有效的预测信息
# 显示文字：各股自相关系数的均值，阴影表示横截面上第一至第九个十分位数的区间
add_message_title(
    ax,
    "Nothing in the return itself carries to the next decision bar",
    subtitle="Mean within-symbol autocorrelation, interdecile range across symbols shaded",
)
# 显示文字：个股收益率与其自身历史收益率的自相关系数。滞后阶数以决策 K 线根数计，每根柱表示一个滞后阶数下的均值，背景阴影表示各股自相关系数第一至第九个十分位数的区间。
show_with_alt(
    fig,
    "Autocorrelation of a symbol's return with its own past, one bar per lag in decision bars, with the interdecile range across symbols shaded behind the mean.",
)

# %% [markdown]
# 这个否定结果很有用，无须因此气馁。它排除了最简单的信号——买入刚刚上涨的股票——也说明这里若有预测信息，就必须从计算收益率时被略去的原始字段中去找。第 8 章正是用这些字段构建订单流和报价特征。

# %% [markdown]
# <a id="b5-move-scale-against-cost"></a>
#
# ### B.5 价格变动幅度与成本的比较
#
# 本节最后要问的是，有多大比例的价格变动，其幅度超过了捕捉该变动的成本？股票池中最高与最低的成本相差二十多倍，因此面对原始收益率，只画一条统一的成本线，无法回答任何一只具体股票的问题。这里将每次价格变动的幅度除以该股的往返交易成本，这样所有股票的盈亏平衡点都在一倍处，不同时距的结果也就可以比较了。
#
# 图中绘制的是*超越概率曲线*：对于横轴上的每个倍数，曲线给出变动幅度至少达到该倍数的比例。从一倍处向上找到曲线，就能读出变动幅度足以覆盖自身成本的比例。这里取的是变动的绝对值，因此衡量的是价格移动了多远。策略能捕捉其中多少，则属于预测问题，从第 7 章开始讨论。
#
# 统计总体是合格名单，即 `universe.cost_feasible` 允许策略在验证期持有的股票。策略不能持有的股票即使出现价格变动，也不构成交易机会；将其计入会高估价格变动超过成本的频率。

# %%
moves = (
    minute_bars.filter(pl.col("symbol").is_in(COST_FEASIBLE))
    .with_columns(
        (pl.col("mid").pct_change(h).over(["symbol", "session"]).abs() * 1e4).alias(f"h{h}")
        for h in HORIZONS
    )
    .join(liquidity_profile.select("symbol", "rt_cost_bps_median"), on="symbol")
    .with_columns((pl.col(f"h{h}") / pl.col("rt_cost_bps_median")).alias(f"m{h}") for h in HORIZONS)
)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
for h, color in zip(HORIZONS, (COLORS["blue"], COLORS["amber"], COLORS["copper"]), strict=True):
    multiple, fraction = exceedance_curve(moves[f"m{h}"].drop_nulls().to_numpy())
    # 显示文字：`{h}` 分钟价格变动
    ax.plot(multiple, fraction, color=color, lw=1.6, label=f"{h}-minute move")
# 显示文字：往返交易盈亏平衡点
ax.axvline(1, color=COLORS["neutral"], ls="--", lw=1.5, label="break-even on the round trip")
ax.set_xscale("log")
ax.set_xlim(0.01, 100)
# 显示文字：价格变动绝对值相当于该股往返交易成本的倍数（对数刻度）
ax.set_xlabel("Absolute move as a multiple of the symbol's round-trip cost (log scale)")
# 显示文字：变动幅度至少达到该水平的比例
ax.set_ylabel("Fraction of moves at least this large")
ax.legend(frameon=False, fontsize=8, loc="lower left")
# 显示文字：大多数价格变动的幅度超过了捕捉该变动所需的往返交易成本
# 显示文字：报价中点的变动绝对值除以各股实测成本后，达到或超过各倍数的比例
add_message_title(
    ax,
    "Most moves are larger than the round trip that captures them",
    subtitle="Exceedance of absolute midpoint moves scaled by each symbol's own measured cost",
)
# 显示文字：三条曲线分别对应三个预测时距，表示报价中点的变动绝对值至少达到该股往返交易成本各个倍数的比例。横轴采用对数刻度，一倍处标出盈亏平衡点。
show_with_alt(
    fig,
    "Three curves, one per forecast horizon, giving the fraction of absolute midpoint moves at least as large as each multiple of the symbol's own round-trip cost, on a logarithmic axis with break-even marked at one.",
)

# %%
# 显示文字：声明的 `{len(liquidity_profile)}` 只股票的往返交易成本为 `{cost.min():.2f}` 至 `{cost.max():.2f}` 个基点，中位数为 `{UNIVERSE_COST_BPS:.2f}` 个基点
print(
    f"Round-trip cost across the {len(liquidity_profile)} declared symbols: {cost.min():.2f} to "
    f"{cost.max():.2f} bps, median {UNIVERSE_COST_BPS:.2f}"
)
# 显示文字：下列价格变动统计涵盖验证期允许持有的 `{moves['symbol'].n_unique()}` 只股票
print(f"Moves below are over the {moves['symbol'].n_unique()} names eligible to hold in validation")
for h in HORIZONS:
    med, share = moves.select(pl.col(f"h{h}").median(), (pl.col(f"m{h}") > 1).mean()).row(0)
    # 显示文字：`{h:>2}` 分钟价格变动幅度：中位数为 `{med:.1f}` 个基点，超过该股往返交易成本的比例为 `{share:.3f}`
    print(f"  {h:>2}-minute move: median {med:.1f} bps, clears its own round trip {share:.3f}")

# %% [markdown] tags=["results"]
# 在声明的 115 只股票中，报价价差最窄的股票实测往返交易成本为 1.16 个基点，最宽的为 28.17 个基点，中位数为 6.16 个基点。最高成本是最低成本的二十多倍，因此不能统一采用一个成本值。在策略允许持有的 50 只股票中，报价中点变动绝对值的中位数在 5 分钟时为 9.1 个基点，在 15 分钟时为 15.8 个基点，在 60 分钟时为 30.6 个基点。在这三个时距上，变动幅度超过该股往返交易成本的比例分别为 0.757、0.856 和 0.926。按策略实际采用的交易频率，典型变动幅度不到往返交易成本的三倍，而策略能赚到的仅是其中方向判断正确的部分。

# %% [markdown]
# <a id="c-design-decisions"></a>
#
# ## C. 策略设计决策
#
# <a id="c1-cadence"></a>
#
# ### C.1 调仓频率
#
# `setup.yaml::decision.bar_frequency` 设定按十五分钟 K 线调仓，`execution_delay` 将交易安排在下一根 K 线内。B.5 节衡量了这一选择的两面：时距较短，价格变动超过往返交易成本的机会就较少；时距较长，同一段样本内可做的决策就较少。若用一根 K 线的收盘价评分，又按这个价格成交，就等于把信号所用的价格直接当成成交价，因此在这里统一规定执行延迟。
#
# <a id="c2-kill-conditions"></a>
#
# ### C.2 终止策略的条件
#
# 有三种情况会让这项策略停下来重新设计。这里先列出条件，检验则留到后面取得相应证据的章节。第一，综合各个验证折，没有任何特征与未来收益率的相关性能够与零区分，这由第 8 章测量。第二，预期的成本前收益优势始终低于 B.3 节实测的往返交易成本，这由第 17 章核算。第三，信号在一根 K 线的执行延迟内就已衰减，这由第 7 章检验。事先写下这些条件，是为了依据既定门槛决定是否放弃策略，避免仅凭结果令人失望就做决定。
#
# <a id="c3-mapping-class"></a>
#
# ### C.3 映射类型
#
# `setup.yaml::mapping.class` 在每根决策 K 线上对股票排序，并持有排名两端的股票。这里有两个条件支持这种做法。这些都是交易活跃的大盘股，借券建立空头头寸的成本与买入股票建立多头头寸的成本大致一样低。同时持有多空两侧还能抵消整个市场的共同变动，而基于横截面构建的评分本来就没有依据预测这种变动。

# %% [markdown]
# <a id="d-walk-forward-structure"></a>
#
# ## D. 滚动前推评估的结构
#
# <a id="d1-effective-sample-size"></a>
#
# ### D.1 有效样本量
#
# 这个面板有数百万行，看起来规模庞大，但行数容易让人误判样本量。评估实际能用的是一根根决策 K 线：同一时刻观察到的一百只股票，共同受到当时推动市场变动的因素影响。对于这个共同成分，只有一次观测，不能算作一百次。因此，衡量任何横截面指标时，合理的分母是下文统计的决策 K 线数，它比数据行数小三个数量级。

# %%
# 显示文字：共 `{len(breadth):,}` 根决策 K 线，覆盖 `{decision_bars['session'].n_unique():,}` 个交易日 | 每根决策 K 线平均有 `{breadth['declared'].mean():.0f}` 只股票有报价
print(
    f"Decision bars {len(breadth):,} over {decision_bars['session'].n_unique():,} sessions "
    f"| symbols per decision bar {breadth['declared'].mean():.0f}"
)

# %% [markdown]
# <a id="d2-fold-demonstration"></a>
#
# ### D.2 滚动前推分折示例
#
# 滚动前推划分将开发期切成连续的时间块：先在*训练*窗口拟合模型，再在*验证*窗口给模型评分，然后将这两个窗口一起向前移动，得到下一折。两个窗口之间留有一段*剔除间隔*，这段数据既不用于训练，也不用于验证。之所以需要这个间隔，是因为标签描述的是未来的结果：训练期最后一根 K 线对应的目标值要到十五分钟后才能确定。如果不留间隔，确定目标值的时刻就会落在验证期内，验证评分也就有一部分来自拟合模型时用过的数据。
#
# `generate_cv_splits` 根据 `setup.yaml::evaluation` 中的窗口宽度确定边界，并根据标签缓冲期设置剔除间隔。图中直接采用该函数返回的边界，无需重新计算，因此图示与实际分折始终一致。该函数按时间顺序为各折编号，第 0 折最早，编号最大的一折在紧邻留出集处结束。下图和随后的打印输出都用这个编号标记各折，所以各折越往后，编号越大。后续各阶段打印的也是同一套编号。
#
# 划分器接收包含留出集在内的完整样本，并自行按 `evaluation.holdout_start` 设置留出集边界。后续各阶段也采用这一做法：`02_labels` 为整个样本区间写入标签，`05_evaluation` 再根据这个数据框划分各折。如果传给划分器的数据框在留出集开始前就已截断，两折的第一根训练 K 线都会偏移四个交易日，图中显示的训练窗口也就不是实际流程用于训练的窗口。这是本笔记本唯一读取留出期时间戳的地方，留出期的价格、报价和收益率均未加载。
#
# 图中所示的间隔为主标签的缓冲期，由 `labels.buffer` 指定。已声明的标签变体中，期限最长的是 `fwd_ret_60m`，其目标值要到一小时后才能确定，因此在 `labels.variant_buffers` 中单独设置了更宽的缓冲期。为该变体划分每一折时，需要剔除四根 K 线，而非一根。
#
# 这里有一折的边界恰好落在交易日结束时，下方的检查考虑了这种情况。本案例的标签不会跨越交易日边界：`02_labels` 按股票和交易日的组合划定每个窗口，所以每天最后几根 K 线没有标签。因此，如果训练期结束于当日最后一根 K 线，就没有需要剔除的数据，因为这根 K 线没有可能泄露未来信息的前向窗口。断言检查的是每根有标签的训练 K 线所对应的目标值是否都在第一根验证 K 线之前确定，而不是剔除的 K 线数量是否固定。

# %%
full_timeline = (
    load_nasdaq100_bars(
        frequency=CADENCE,
        include_quotes=False,
        start_date=START_DATE,
        end_date=HOLDOUT_END,
        max_symbols=MAX_SYMBOLS,
        symbols=sorted(DECLARED_SYMBOLS),
    )
    .select("timestamp")
    .unique()
    .sort("timestamp")
)
splits = generate_cv_splits(
    full_timeline,
    case_study_id=CASE_STUDY_ID,
    label_buffer=LABEL_BUFFER,
    date_col="timestamp",
)
last_val = max(s["val_end"] for s in splits)
assert len(splits) == SETUP["evaluation"]["n_splits"], "fold count differs from setup.yaml"
assert last_val < np.datetime64(HOLDOUT_START), "a fold reaches into the holdout"
grid = full_timeline["timestamp"].to_numpy()
session_ends = set(
    full_timeline.group_by(pl.col("timestamp").dt.date().alias("session"))
    .agg(pl.col("timestamp").max())["timestamp"]
    .to_list()
)
# 显示文字：共 `{len(splits)}` 折，覆盖 `{len(full_timeline):,}` 根决策 K 线
print(f"{len(splits)} folds over {len(full_timeline):,} decision bars")
for split in sorted(splits, key=lambda s: s["train_start"]):
    train_end, val_start = split["train_end"], split["val_start"]
    purged = int(((grid > np.datetime64(train_end)) & (grid < np.datetime64(val_start))).sum())
    unlabelled = train_end in session_ends
    assert purged >= 1 or unlabelled, (
        f"training ends {train_end} mid-session with no bar purged before {val_start}"
    )
    why = "training ends on a session's last bar, which carries no label" if unlabelled else ""
    # 显示文字：第 `{split['fold']}` 折 | 训练期 `{split['train_start']}` 至 `{train_end}` | 验证期 `{val_start}` 至 `{split['val_end']}` | 已剔除 `{purged}` 根 K 线`{('; ' + why if why else '')}`
    print(
        f"  Fold {split['fold']} | train {split['train_start']} to {train_end} | validate "
        f"{val_start} to {split['val_end']} | {purged} bar purged{'; ' + why if why else ''}"
    )

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
fold_timeline(ax, splits, holdout=(HOLDOUT_START, HOLDOUT_END))
ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
# 显示文字：各折依次向前滚动，均在留出集开始前结束
# 显示文字：边界取自 generate_cv_splits 的返回结果，剔除间隔仅一根 K 线，在图中难以看清
add_message_title(
    ax,
    "Folds roll forward and stop short of the holdout",
    subtitle="Boundaries as generate_cv_splits returned them; the one-bar purge is too narrow to see",
)
# 显示文字：图中每一折先是训练期，随后是验证期。各折沿样本时间轴向前滚动，均在留出期开始前结束。
show_with_alt(
    fig,
    "Each fold drawn as a training span followed by a validation span, rolling forward through the sample and stopping before the holdout period begins.",
)

# %% [markdown]
# <a id="e-derived-artifacts"></a>
#
# ## E. 派生文件
#
# 本笔记本写入一个文件，供后续两个步骤读取。
# `setup.yaml::costs.asset_spreads_source` 指定了 `liquidity_profile.parquet`。成本模型从该文件中按股票关联 `median_half_spread_usd`，使回测按每只股票各自的实测价差计费，而不统一采用平均价差。`_build_cost_feasible_universe.py` 则按同一列排序，确定并冻结 B.2 节和 B.5 节使用的合格股票名单。

# %%
profile_path = CASE_DIR / "liquidity_profile.parquet"
liquidity_profile.write_parquet(profile_path)
# 显示文字：已写入：`{profile_path.name}`（`{len(liquidity_profile)}` 只股票）
print(f"Written: {profile_path.name} ({len(liquidity_profile)} symbols)")

# %% [markdown]
# <a id="f-findings-vs-setupyaml"></a>
#
# ## F. 分析结果与 `setup.yaml` 对照
#
# 下表逐项列出已声明的设置、本笔记本中支持各项设置的依据，以及读者使用自己的数据时应在什么情况下调整设置。
#
# | 参数 | 依据 | 调整条件 |
# |---|---|---|
# | `universe.symbols` | B.2 各根决策 K 线上有报价的股票数 | 多头或空头任一侧可选的股票数少于参数扫描要求的持仓数 |
# | `universe.cost_feasible` | B.3 按成本排序的结果及合格名单的筛选界线 | 合格股票不再位于成本排序的低端 |
# | `costs.model` | B.3 各股实测半价差 | 同一价差水平适用于整个横截面，或数据供应商停止提供报价 |
# | `decision.bar_frequency` | B.4 收益率的持续性，B.5 不同期限下价格变动超过成本的比例 | 较长期限下价格变动超过成本的频率足以弥补决策机会的减少 |
# | `evaluation.n_splits` | D.1 决策 K 线数，D.2 各折边界 | 开发窗口不再足以容纳所设折数 |

# %%
# 显示文字：universe.n_assets `{SETUP['universe']['n_assets']}`，筛选后有报价的股票数为 `{breadth['screened'].min()}` 至 `{breadth['screened'].max()}` | costs.model `{SETUP['costs']['model']}`，实测往返交易成本中位数为 `{UNIVERSE_COST_BPS:.2f}` 个基点，声明的成本下限为 `{FRICTION_FLOOR_BPS:.0f}` 个基点
# decision.bar_frequency `{SETUP['decision']['bar_frequency']}` | labels.primary `{PRIMARY_LABEL}` | evaluation.n_splits `{SETUP['evaluation']['n_splits']}`，实际生成 `{len(splits)}` 折，最后一个验证期结束于 `{last_val.date()}`，留出集未参与训练或验证
print(
    f"universe.n_assets {SETUP['universe']['n_assets']}, screened breadth "
    f"{breadth['screened'].min()} to {breadth['screened'].max()} | costs.model "
    f"{SETUP['costs']['model']}, measured round trip median "
    f"{UNIVERSE_COST_BPS:.2f} bps against a declared floor of {FRICTION_FLOOR_BPS:.0f} bps\n"
    f"decision.bar_frequency {SETUP['decision']['bar_frequency']} | labels.primary "
    f"{PRIMARY_LABEL} | evaluation.n_splits {SETUP['evaluation']['n_splits']}, generated "
    f"{len(splits)}, last validation ends {last_val.date()}, holdout untouched"
)

# %% [markdown] tags=["results"]
# 在每根决策 K 线上，声明的股票池中有 101 至 103 只股票有报价，其中合格股票有 46 至 50 只。因此，在全部 9,778 根决策 K 线上，可选股票数均达到所设最大投资组合需要的 40 只。实测往返交易成本中位数为 6.16 个基点，高于 `setup.yaml` 声明的 5 个基点交易摩擦下限，因此该下限反映的是这个股票池交易成本偏乐观的情形，而非典型水平。在 13,094 根决策 K 线上共划出两折，训练始于 2020-01-02，最后一个验证期结束于 2021-06-30，留出集未参与训练或验证。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **有报价时，逐只股票测量成本。** 价差以美分计价，对整个股票池统一用平均股价换算，会使成本排序两端的估计都失真。在日内尺度上，这种误差与所要衡量的价格变动处于同一量级。
# 2. **比较不同期限前，先将每次价格变动的幅度除以该股自身的交易成本**，这样每只股票的盈亏平衡点都是一倍成本，整个横截面就可以用同一条曲线来解读。
# 3. **用报价中点计算收益率，不用每根 K 线的收盘成交价。** 成交价在买价与卖价之间交替，仅仅因为成交落在报价的不同侧，价格就会出现表面上的变动。
# 4. **计算面板自相关时，按股票分别计算，并限定在同一交易日内。** 将不同股票的序列拼起来计算，会把各股历史序列衔接处的变化计入相关性。跨越交易日边界，则会把滞后期数未能体现的隔夜间隔也算进去。
# 5. **计数应以决策 K 线为单位，而非数据行。** 宽面板在同一时刻只有一个共同观测值，并非每只股票各有一个共同观测值。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 成本按报价价差加佣金计算，假定订单规模在一根 K 线内可以消化。订单本身推动价格朝不利于成交的方向变动，这种市场冲击要到后续成本分析阶段才计入。
# - 以 K 线根数计算的期限，只有在其间每根 K 线都有报价时，才等于标称的时钟时长。如果报价中断，实际期限就会长于标签所示的期限。
# - 合格名单依据验证开始前就已结束的一个窗口确定并冻结，因此可用于实时交易，但这也意味着策略持有的股票是依据稍有滞后的流动性数据选出的。
#
# **下一步**：用同一窗口内的报价中点，构建各个设定期限的标签。
