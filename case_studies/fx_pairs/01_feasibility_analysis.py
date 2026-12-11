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
# <a id="fx-pairs-feasibility-analysis"></a>
#
# # 外汇货币对：可行性分析
#
# 在构建交易策略之前，值得先问一句：现有数据究竟能否支撑这项策略？本笔记本只回答这个问题，不拟合模型，也不做预测。
#
# `config/setup.yaml` 描述了待检验的策略。它交易二十个货币对，每天排序一次，买入排名靠前的货币对，卖出排名靠后的货币对。该文件列出了策略交易哪些货币对、每天何时做决策、假设每笔交易的成本是多少，以及如何划分历史数据用于策略设计和测试。本笔记本用数据逐项核验这些假设，并报告结果。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本笔记本后，你将能够：
#
# - 将连续不断的行情数据划分为交易日，并从每天的 K 线中选出一根，使每日截止时点做出的决策确实能以该 K 线的价格交易
# - 统计策略每个调仓日有多少交易品种提供报价，并与需要建立的头寸数比较
# - 当多个品种具有相同的风险敞口时，区分交易品种的数量与它们所代表的独立押注数量
# - 从一张图上读出价格变动幅度超过相应交易成本的比例
# - 在各品种内部计算相关性，衡量一天的收益率在多大程度上会延续到次日，而不把所有品种拼成一条序列计算
# - 检查现有历史样本是否足以按设定向前滚动划分，并确认测试期数据未被读取
#
# <a id="book-reference"></a>
#
# ## 对应书中章节
#
# 第 6 章，第 6.2-6.6 节。本笔记本读取 OANDA 的四小时现货 K 线和 `config/setup.yaml`，不写出任何数据。
#
# <a id="prerequisites"></a>
#
# ## 预备知识
#
# 下文会介绍所需的全部知识。即使你从未交易过外汇，也从未为滚动向前评估划分过样本，首次用到这两项内容时都能看到相应说明。

# %%
# 中文说明
# 外汇货币对案例研究 - 可行性分析。
"""FX Pairs Case Study - Feasibility Analysis."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import yaml
from IPython.display import display
from ml4t.diagnostic.splitters.calendar import TradingCalendar

from case_studies.utils.feasibility import exceedance_curve, fold_timeline, panel_acf
from case_studies.utils.warning_policy import apply_notebook_warning_policy
from data import load_fx_pairs
from utils.cv_splits import generate_cv_splits
from utils.paths import get_case_study_dir
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

apply_notebook_warning_policy()

# %% tags=["parameters"]
CASE_STUDY_ID = "fx_pairs"
START_DATE = "2011-01-01"
END_DATE = "2025-12-31"

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 策略的全部假设都在 `config/setup.yaml` 中声明。本笔记本直接读取这些值，无需另行填写，因此两处的设置始终一致。这里涉及四组设置，每组都决定了下文要检验的一项内容。
#
# **如何划分历史数据。** 样本从 2011 年延续到 2025 年底。最后两年是*留出集*：设计策略时不查看这段历史，这样，最终用它评估策略时，得到的结果就不会只是重现此前已用同一批数据调优的选择。本笔记本的所有计算都使用较早的一段数据，称为开发期，分界点是 `holdout_start`。
#
# **策略交易哪些品种。** `setup.yaml` 列出了二十个货币对。策略在每个货币对上都建立头寸，最多买入十个、卖出十个，因此每个调仓日都需要二十个货币对全部有报价。二十个这一最低要求来自策略随后要搜索的头寸数量网格，并非另设的假定。
#
# **假设一笔交易的成本是多少。** 配置给出了*点差*的范围。点差是买入一个货币对的价格与卖出它的价格之差。美元货币对采用一个范围，其余货币对采用更宽的范围。B.3 节解释两者为何不同，并将点差范围换算成可与收益率比较的成本。
#
# **预测什么。** 主要预测目标是下一个交易日的收益率，另外两个目标分别看未来五天和二十一天。一天是主要预测期限，既决定调仓频率，也决定训练数据与验证数据之间必须留出多宽的间隔。
#
# 配置声明了两套日历，各有用途。`decision.session_calendar` 指定交易场所，其每日换日时点决定一根四小时 K 线归属哪个交易日，本笔记本据此找到每天的最后一根 K 线。滚动向前划分器则按 `evaluation.calendar` 这套日历计算训练窗口和验证窗口。

# %%
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
SETUP = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())

HOLDOUT_START = str(SETUP["evaluation"]["holdout_start"])
HOLDOUT_END = str(SETUP["evaluation"]["holdout_end"])
DECLARED_PAIRS = sorted(SETUP["universe"]["symbols"])
PRIMARY_LABEL = SETUP["labels"]["primary"]
LABEL_BUFFER = SETUP["labels"]["buffer"]
HORIZONS = sorted(int(n.split("_")[-1][:-1]) for n in [PRIMARY_LABEL, *SETUP["labels"]["variants"]])
PRIMARY_HORIZON = int(PRIMARY_LABEL.split("_")[-1][:-1])
BREADTH_FLOOR = 2 * max(SETUP["backtest"]["sweep"]["top_k_grid"][PRIMARY_LABEL])
SPREAD_BPS = SETUP["costs"]["spread_bps"]
SESSION_CALENDAR = SETUP["decision"]["session_calendar"]
PERIODS_PER_YEAR = SETUP["evaluation"]["periods_per_year"]

# 显示文字：样本：`{START_DATE}` 至 `{END_DATE}`
print(f"Sample: {START_DATE} to {END_DATE}")
# 显示文字：开发期，下文各处均使用：  `{START_DATE}` 至 `{HOLDOUT_START}`
print(f"  Development period, used everywhere below:  {START_DATE} to {HOLDOUT_START}")
# 显示文字：留出集，本笔记本不读取：         `{HOLDOUT_START}` 至 `{HOLDOUT_END}`
print(f"  Holdout, not read by this notebook:         {HOLDOUT_START} to {HOLDOUT_END}")
# 显示文字：交易范围：配置声明了 `{len(DECLARED_PAIRS)}` 个货币对
print(f"Universe: {len(DECLARED_PAIRS)} currency pairs declared")
# 显示文字：最多同时买入 `{BREADTH_FLOOR // 2}` 个货币对、卖出 `{BREADTH_FLOOR // 2}` 个货币对，因此调仓日必须有全部 `{BREADTH_FLOOR}` 个货币对的报价，才能建齐头寸
print(
    f"  Up to {BREADTH_FLOOR // 2} bought and {BREADTH_FLOOR // 2} sold at once, so all "
    f"{BREADTH_FLOOR} must be quoting on a rebalancing date to fill the book"
)
# 显示文字：假设成本：美元货币对的点差为 `{SPREAD_BPS['major_pairs'][0]}` 至 `{SPREAD_BPS['major_pairs'][-1]}` 个基点，其余货币对为 `{SPREAD_BPS['cross_pairs'][0]}` 至 `{SPREAD_BPS['cross_pairs'][-1]}` 个基点，开仓和平仓各计一次
print(
    f"Assumed cost: a spread of {SPREAD_BPS['major_pairs'][0]} to {SPREAD_BPS['major_pairs'][-1]} "
    f"basis points on pairs quoted against the US dollar, and "
    f"{SPREAD_BPS['cross_pairs'][0]} to {SPREAD_BPS['cross_pairs'][-1]} on the rest, charged once "
    f"on the way in and once on the way out"
)
# 显示文字：预测期限：未来 `{', '.join((f'{h} day' if h == 1 else f'{h} days' for h in HORIZONS))}`，其中 `{PRIMARY_HORIZON}` 天为主要期限，决定调仓频率
print(
    f"Forecast horizons: {', '.join(f'{h} day' if h == 1 else f'{h} days' for h in HORIZONS)} "
    f"ahead; the {PRIMARY_HORIZON}-day horizon is the primary one and sets how often positions "
    f"change"
)
# 显示文字：日历：`{SESSION_CALENDAR}` 决定 K 线归属哪个交易日，`{SETUP['evaluation']['calendar']}` 用于计算滚动向前窗口
print(
    f"Calendars: {SESSION_CALENDAR} decides which day a bar belongs to, "
    f"{SETUP['evaluation']['calendar']} counts the walk-forward windows"
)

# %% [markdown]
# <a id="a-orientation"></a>
#
# ## A. 基本概念
#
# <a id="what-a-currency-pair-is"></a>
#
# ### 什么是货币对
#
# 货币对的价格表示一种货币以另一种货币计价的价值。`EUR_USD` 表示一欧元能换多少美元。第一种货币是**基础货币**，第二种是**报价货币**，汇率表示每单位基础货币可兑换多少单位报价货币。买入这个货币对就是买入欧元并支付美元，因此每个头寸都同时做多一种货币、做空另一种货币。股票交易的一方是现金，外汇交易则没有这样单独的现金一方。这一点对下文很重要：做空一个货币对只需将买入操作反向执行，成本相同，也无需借入任何资产。
#
# 两种货币中有一种是美元的，称为**美元货币对**，本例中有七个。不含美元的货币对称为**交叉货币对**，例如 `EUR_JPY` 和 `AUD_NZD`。交叉货币对的报价由两个美元货币对的报价合成，因此银行为 `EUR_JPY` 报价时，需要同时对两个价格负责，并据此收费。B.3 节给出了相应的数值。
#
# <a id="why-sorting-currency-pairs-is-a-strategy"></a>
#
# ### 为什么给货币对排序可以构成策略
#
# 这项策略不对任何单一货币的走势作判断。它每天根据从近期价格中读出的信息给二十个货币对排序，买入排名靠前的，卖出排名靠后的。`setup.yaml::mapping.entry_logic` 列出了两项排序依据：**动量**，即货币对在过去一个窗口内的价格变动幅度，以及**套息收益**，即两种货币之间的利差，持仓过夜会赚取或支付这笔利差。策略押注的是排名具有延续性：今天排名靠前的货币对，明天表现高于平均水平的可能性大于一半。第 7 章及后续章节将检验这一点。本笔记本只问现有数据能否支撑这样的尝试。
#
# 这类策略需要许多走势具有一定独立性的品种。如果二十个货币对总是同涨同跌，给它们排序，看似有二十笔押注，实则只有一笔。B.2 节将衡量这组货币对究竟代表多少笔独立押注。
#
# <a id="the-market-has-no-closing-bell"></a>
#
# ### 没有收盘钟声的市场
#
# 按纽约时间，现货外汇从周日晚间到周五晚间连续交易。这里没有交易所，也没有收盘集合竞价，因此“每日收盘”是人为约定的时点，需要选定一个具体时间。`setup.yaml::decision.snapshot` 选择纽约时间下午 5 点，这是银行间市场认定新起息日开始的换日时点。`decision.session_calendar` 指定的日历按此规则换日，因此下午 5 点之后记录的四小时 K 线归入下一个交易日，而非其时间戳所标示的日期。
#
# <a id="the-three-questions-this-notebook-asks"></a>
#
# ### 本笔记本提出的三个问题
#
# 1. **策略交易时，交易范围内的货币对都有报价吗？** 策略每天调仓一次，每个调仓日都要建齐多空两侧的头寸。
# 2. **典型的价格变动幅度是否大于捕捉它所需的交易成本？** 每笔往返交易都要两次跨越买卖价差，而有些货币对的点差比其他货币对更宽。
# 3. **历史数据是否足以公允地评估策略？** 既要能多次划分训练期和验证期，又要让留出集始终不被使用。

# %% [markdown]
# <a id="b-universe-and-cost-feasibility"></a>
#
# ## B. 交易范围与成本的可行性
#
# <a id="b1-load-the-data-and-look-at-the-universe"></a>
#
# ### B.1 加载数据并查看交易范围
#
# 数据加载器返回四小时 K 线。通过两个步骤，可以将其转换为策略决策所用的日频序列。
#
# 首先，日历按照前述纽约时间下午 5 点换日的规则，将每根 K 线归入一个交易日。其次，每天查看全部货币对的四小时 K 线，取其中最晚的时间戳，该时点的 K 线就是**决策 K 线**。在所有货币对中统一取最晚时间，而不对每个货币对单独取值，才能使面板中同一天的价格都对应同一时刻。某个货币对在该时刻没有 K 线，就在当天的面板中缺席，不沿用它此前的旧价。B.2 节统计的正是该时刻有 K 线的货币对数量。
#
# 这样还需要核验一点。每日截止时点做出的决策只能依据当时已经记录的价格，因此选中的 K 线应当是当天按日历安排的最后一根。如果所有货币对都缺失最后一根 K 线，上述规则就会悄然把快照提前数小时，表面上却看不出问题。日历给出了每个交易日的收盘时点，因此要检查所选 K 线与收盘的间隔不超过一根四小时 K 线。开始计算前还要检查两项条件。第一，双向核对数据中的货币对集合与 `setup.yaml` 声明的集合，确认两者完全一致，因为数据中存在但配置中缺失的货币对会在 B.3 节关联成本时被丢弃，却不会改变任何行数统计。第二，所有收盘价都必须大于零，因为下文计算的每个比率都要用收盘价作分母。

# %%
bars = load_fx_pairs(start_date=START_DATE, end_date=END_DATE)
calendar = TradingCalendar(SESSION_CALENDAR)
sessions = calendar.get_sessions(pd.DatetimeIndex(bars["timestamp"].to_pandas()))
bars = bars.with_columns(pl.Series("session", sessions.values).cast(pl.Date)).drop_nulls("session")

research = bars.filter(pl.col("session") < pl.lit(HOLDOUT_START).str.to_date())
decision_bar = research.group_by("session").agg(pl.col("timestamp").max().alias("timestamp"))
daily = research.join(decision_bar, on=["session", "timestamp"]).sort(["symbol", "session"])
returns = daily.with_columns(pl.col("close").pct_change().over("symbol").alias("ret"))

# %% [markdown]
# 交易日历的时间表给出了每个交易日规定的收盘时点，下面三项检查依据这张时间表和刚构建的面板进行。计算时间差之前，先把两个时点都转换为自纪元起算的秒数，再相减，这样无论 K 线时间戳是否附带时区，比较都成立。

# %%
schedule = calendar.calendar.schedule(pd.Timestamp(START_DATE), pd.Timestamp(HOLDOUT_START))
declared_close = pl.DataFrame(
    {
        "session": pd.Series(schedule.index.date),
        "close_at": schedule["market_close"].dt.tz_convert("UTC").dt.tz_localize(None).to_numpy(),
    }
).with_columns(pl.col("session").cast(pl.Date))
to_close = (pl.col("close_at").dt.epoch("s") - pl.col("timestamp").dt.epoch("s")) // 60
lag_minutes = decision_bar.join(declared_close, "session", how="left").select(to_close).to_series()

loaded = set(daily["symbol"].unique().to_list())
assert loaded == set(DECLARED_PAIRS), (
    f"data and setup.yaml disagree: {loaded ^ set(DECLARED_PAIRS)}"
)
assert daily["close"].min() > 0, "a non-positive close is not a denominator"
assert lag_minutes.max() <= 240, "a decision bar sits more than one bar before the declared close"
# 显示文字：`{daily['symbol'].n_unique()}` 个货币对，`{len(daily):,}` 个日收盘价，`{daily['session'].min()}` 至 `{daily['session'].max()}`
# 决策 K 线距 `{SESSION_CALENDAR}` 收盘时点的最大间隔：`{lag_minutes.max()}` 分钟，相当于一根 K 线的时长
print(
    f"{daily['symbol'].n_unique()} pairs, {len(daily):,} daily closes, "
    f"{daily['session'].min()} to {daily['session'].max()}\n"
    f"widest gap from a decision bar to the {SESSION_CALENDAR} close: {lag_minutes.max()} minutes, "
    f"the width of one bar"
)

# %% [markdown]
# 单列二十个交易代码，还看不出这些货币对的特点。市场按货币对是否含美元来分组，成本模型也已采用这一分法，因此下表按组排序。表中列出了每个货币对典型的日变动幅度，单位是**基点**。一个基点是百分之一的百分之一，是衡量这类微小变动的惯用单位。表中还列出了年化波动率，即把日收益率的标准差换算到年度尺度，便于用熟悉的尺度比较各货币对。
#
# 用这个面板做计算之前，有两点值得注意。首先，每个货币对在样本的每个交易日都有价格，因此没有货币对中途进入或退出交易范围，也不需要设置纳入规则。其次，各货币对之间不能简单互换：表中最大的典型日变动幅度超过最小值的两倍。这初步表明，给全部二十个货币对画一条统一的成本线，无法准确回答任何一个具体货币对的成本问题。

# %%
universe = (
    returns.group_by("symbol")
    .agg(
        pl.len().alias("days"),
        (pl.col("ret").abs().median() * 1e4).round(1).alias("median_move_bps"),
        (pl.col("ret").std() * np.sqrt(PERIODS_PER_YEAR) * 100).round(1).alias("annual_vol_pct"),
    )
    .with_columns(
        pl.col("symbol").str.split("_").list.first().alias("base"),
        pl.col("symbol").str.split("_").list.last().alias("quote"),
        pl.when(pl.col("symbol").str.contains("USD"))
        .then(pl.lit("dollar pair"))
        .otherwise(pl.lit("cross"))
        .alias("quoted_as"),
    )
    .select("quoted_as", "symbol", "base", "quote", "days", "median_move_bps", "annual_vol_pct")
    .sort(["quoted_as", "symbol"], descending=[True, False])
)
with pl.Config(tbl_rows=universe.height, tbl_cols=universe.width):
    display(universe)

# %% [markdown]
# <a id="b2-how-many-pairs-are-quoting-when-the-strategy-trades"></a>
#
# ### B.2 策略交易时有多少货币对提供报价
#
# 一个买入十个货币对、卖出另外十个货币对的组合，需要全部二十个货币对在调仓日都有报价。下图的线给出每个决策 K 线时点有报价的货币对数量。与之对照的是散点，每个点代表至少有一个货币对没有价格记录的四小时 K 线时点。另一种设计可以按这一频率交易，但由于大多数四小时 K 线时点都覆盖全部货币对，图中只标出覆盖不足的时点。这些散点说明了采用每日快照的原因：部分货币对没有价格记录的时点无法支持面向全部货币对的决策，而每日取样规则选中的时点恰好都有完整报价。

# %%
snap = daily.group_by("session").agg(pl.col("symbol").n_unique().alias("n")).sort("session")
grid = research.group_by("timestamp").agg(pl.col("symbol").n_unique().alias("n")).sort("timestamp")

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
gaps = grid.filter(pl.col("n") < BREADTH_FLOOR)
floor = dict(color=COLORS["copper"], lw=5, alpha=0.35, zorder=1)
# 显示文字：多空两侧所需的头寸总数
ax.axhline(BREADTH_FLOOR, label="positions to fill on both sides", **floor)
# 显示文字：决策 K 线
ax.plot(snap["session"], snap["n"], color=COLORS["blue"], lw=1.4, label="decision bar", zorder=3)
# 显示文字：部分货币对缺失的四小时 K 线
ax.plot(
    gaps["timestamp"],
    gaps["n"],
    ".",
    ms=3,
    color=COLORS["neutral"],
    label="four-hour bar missing pairs",
)
ax.set_ylim(0, len(DECLARED_PAIRS) + 2)
# 显示文字：有报价的货币对数量
ax.set_ylabel("Pairs quoting")
ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.14))
# 显示文字：决策 K 线时点所有货币对都有报价，四小时采样时点有时缺少部分报价
# 显示文字：每个每日快照时点以及每个报价不全的四小时 K 线时点上，有价格记录的货币对数量
add_message_title(
    ax,
    "Every pair quotes at the decision bar; the four-hour grid drops some",
    subtitle="Pairs with a price at each daily snapshot, and at each four-hour bar that falls short",
)
# 显示文字：图中按时间绘出 2011 至 2024 年有报价的货币对数量。整个历史区间内，一条实线始终位于货币对总数的位置，因为每个每日决策 K 线时点都覆盖全部货币对。线下方的散点表示覆盖数量不足的四小时 K 线时点。这些点在 2011 至 2013 年间以及 2019 年和 2020 年前后较密集，中间时段则很少。
show_with_alt(
    fig,
    "Count of pairs quoting, plotted against time from 2011 to 2024. A solid band sits at "
    "the full universe for the whole history, because every daily decision bar carries "
    "every pair. Below it, scattered points mark four-hour bars that carry fewer - dense "
    "through 2011 to 2013 and again around 2019 and 2020, and rare in between.",
)

# %% [markdown]
# 二十个货币对不等于二十笔独立押注。这二十个货币对总共只涉及八种货币，每种货币都同时出现在多个货币对中，下表统计了各自出现的次数。当欧元相对其他所有货币变动时，凡是含欧元的货币对都会随之变动。一个持有所有这些货币对的组合，实际上重复持有了同一头寸。

# %%
legs = (
    pl.concat([universe.select(currency="base"), universe.select(currency="quote")])
    .group_by("currency")
    .agg(pl.len().alias("appears_in_pairs"))
    .sort(["appears_in_pairs", "currency"], descending=[True, False])
)
display(legs)

# %% [markdown]
# 下图用一个数衡量这种敞口重叠。二十个货币对的日收益率彼此相关，相关矩阵的特征值反映了方差如何分布在各个独立方向上。如果只有少数特征值很大，就说明大部分波动来自少数共同因素。如果二十个特征值相等，就意味着二十条序列互不相关。**参与率** $(\sum_i \lambda_i)^2 / \sum_i \lambda_i^2$ 用一个数概括这种分布。当各货币对彼此独立时，参与率等于货币对数量。当它们的走势完全一致时，参与率等于一。因此，参与率可解读为这个横截面实际包含的独立押注数量。

# %%
wide = returns.select("symbol", "session", "ret").pivot(index="session", on="symbol", values="ret")
spectrum = np.corrcoef(wide.drop("session").drop_nulls().to_numpy(), rowvar=False)
eigenvalues = np.sort(np.linalg.eigvalsh(spectrum))[::-1]
share = eigenvalues / eigenvalues.sum()
participation = float(eigenvalues.sum() ** 2 / (eigenvalues**2).sum())

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
pc = np.arange(1, len(share) + 1)
# 显示文字：各主成分
ax.bar(pc, share * 100, color=COLORS["blue"], width=0.7, label="per component")
# 显示文字：累计
ax.plot(pc, np.cumsum(share) * 100, "o-", color=COLORS["amber"], lw=1.4, ms=3, label="cumulative")
# 显示文字：独立押注数
ax.axvline(participation, color=COLORS["copper"], ls="--", lw=1.5, label="independent bets")
# 显示文字：日收益率相关矩阵的主成分
ax.set_xlabel("Principal component of the daily return correlation matrix")
# 显示文字：方差解释率 (%)
ax.set_ylabel("Variance explained (%)")
ax.set_xticks(pc)
ax.legend(frameon=False, fontsize=8, loc="center right")
# 显示文字：多个货币对包含同一种货币，独立押注数远少于货币对数
# 显示文字：各主成分的方差解释率，图中标出了参与率
add_message_title(
    ax,
    "Shared currencies leave far fewer bets than there are pairs",
    subtitle="Variance explained by each component, with the participation ratio marked",
)
# 显示文字：柱形表示日收益率相关矩阵各主成分的方差解释率，从第一主成分的约百分之三十降至第八主成分的接近零。柱形上方的累计曲线逐步上升，在百分之百处趋平。竖直虚线标出的参与率略高于五，远小于构建该矩阵所用的二十个货币对的数量。
show_with_alt(
    fig,
    "Bars of the variance each principal component of the daily return correlation matrix "
    "explains, falling from about thirty percent for the first to near zero by the "
    "eighth, with a cumulative curve rising over them and flattening at one hundred "
    "percent. A dashed vertical rule marks the participation ratio at just over five, "
    "well short of the twenty pairs the matrix is built from.",
)

# %% [markdown]
# <a id="b3-what-a-round-trip-costs-and-what-a-move-is-worth"></a>
#
# ### B.3 往返交易的成本与价格变动的价值
#
# 买入一个货币对再卖出，要两次跨越买卖价差：开仓时支付两个报价中较高的价格，平仓时收到较低的价格。`setup.yaml::costs` 以基点为单位给出点差范围，美元货币对用一个范围，交叉货币对用一个更宽的范围。原因已在 A 节说明：交叉货币对的报价要用两个美元货币对的报价合成，报价银行会对两者分别收费。这里按各自范围的上限计费，采用的是较保守的成本假设。
#
# 数据只记录成交价，没有买方报价或卖方报价，因此无法用它测量点差。这里按配置声明的假设计费，`16_costs` 会在更严苛的成本假设下重新运行策略，以检验结果在多大程度上依赖这一假设。配置只设定了两档成本，美元货币对一档，交叉货币对一档，因此整个交易范围的成本只需两个数就能表示，这里直接输出这两个数，无需绘制曲线。

# %%
cost = universe.select(
    "symbol",
    pl.when(pl.col("quoted_as") == "dollar pair")
    .then(2 * SPREAD_BPS["major_pairs"][-1])
    .otherwise(2 * SPREAD_BPS["cross_pairs"][-1])
    .alias("cost_bps"),
).sort(["cost_bps", "symbol"])
COST_BPS = float(cost["cost_bps"].median())
by_class = cost.group_by("cost_bps").len().sort("cost_bps").rows()
# 显示文字：假设的往返交易成本：
# 显示文字：| 全部货币对的中位数为 `{COST_BPS:.0f}` 个基点
print(
    "Assumed round trip: "
    + " | ".join(f"{n} pairs at {bps} bps" for bps, n in by_class)
    + f" | universe median {COST_BPS:.0f} bps"
)

# %% [markdown]
# 各货币对的成本不同，在原始收益率上画一条统一的成本线，无法准确回答任何一个具体货币对的问题：足以覆盖 `EUR_USD` 交易成本的变动幅度，未必能覆盖 `GBP_JPY` 的成本。因此，用每次价格变动的幅度除以该货币对自身的交易成本。这样，无论各自成本是多少，每个货币对的盈亏平衡点都是 1，各个候选期限也就能放在同一坐标轴上比较。
#
# 下图是**超越曲线**，读图时看的是阈值右侧的观测：对横轴上的每个成本倍数，曲线给出幅度至少达到该倍数的价格变动所占的比例。曲线与横坐标 1 处竖线的交点给出了变动幅度大于相应交易成本的比例。绘图使用了开发期内每个货币对每一天的数据，也就是这里的整个面板，因为 B.1 节已确认全部二十个货币对自始至终都有报价，也没有纳入规则将其中任何一个剔除。
#
# 读图时要分清一个概念。图中给出的是价格变动幅度的分布，忽略了方向。它不代表策略可赚取的收益率：这里的变动都不带正负号，计算时没有等到下一根 K 线才入场，也没有把观测限定在调仓时点。策略能否选中某些价格变动并持有方向正确的头寸，是第 7 章及后续章节要回答的问题。这里仅考察变动幅度是否大到值得一试。

# %%
moves = (
    daily.with_columns(
        pl.col("close").pct_change(h).abs().over("symbol").alias(f"h{h}") for h in HORIZONS
    )
    .join(cost, "symbol")
    .with_columns(pl.col(f"h{h}") * 1e4 / pl.col("cost_bps") for h in HORIZONS)
)
spacing = pl.col("timestamp").diff().over("symbol") == pl.duration(hours=4)
intraday = (
    research.sort(["symbol", "timestamp"])
    .with_columns(pl.col("close").pct_change().abs().over("symbol").alias("bar"))
    .filter(spacing)
    .join(cost, "symbol")
    .with_columns(pl.col("bar") * 1e4 / pl.col("cost_bps"))
)
curves = [("four-hour bar", intraday["bar"])]
curves += [(f"{h}-day move", moves[f"h{h}"]) for h in HORIZONS]

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
styles = [
    (COLORS["neutral"], "--"),
    (COLORS["blue"], "-"),
    (COLORS["amber"], "-"),
    (COLORS["copper"], "-"),
]
for (label, series), (color, style) in zip(curves, styles, strict=True):
    magnitude, fraction = exceedance_curve(series.drop_nulls().to_numpy())
    ax.plot(magnitude, fraction, color=color, ls=style, lw=1.6, label=label)
# 显示文字：往返交易盈亏平衡点
ax.axvline(1, color=COLORS["slate"], ls=":", lw=1.8, label="break-even on the round trip")
ax.set(xscale="log", xlim=(0.01, 200))
# 显示文字：绝对变动幅度相当于该货币对往返交易成本的倍数（对数刻度）
ax.set_xlabel("Absolute move as a multiple of the pair's own round trip (log scale)")
# 显示文字：变动幅度至少达到该值的比例
ax.set_ylabel("Fraction of moves at least this large")
ax.legend(frameon=False, fontsize=8, loc="lower left")
# 显示文字：期限越长，变动幅度超过往返交易成本的比例越高
# 显示文字：开发期内各货币对收益率的绝对值除以各自的假设交易成本
add_message_title(
    ax,
    "Each longer horizon puts more of the move clear of the round trip",
    subtitle="Absolute returns scaled by each pair's own assumed cost, development period",
)
# 显示文字：横轴采用对数刻度，四条曲线分别给出绝对变动幅度至少达到各货币对自身往返成本给定倍数的比例。四条曲线均向右下降，全程按期限排列：四小时 K 线的曲线最低，二十一天变动的曲线最高。在点线标出的盈亏平衡点，即成本的一倍处，四小时曲线已降至一半以下，而较长期限的曲线仍接近纵轴顶端。
show_with_alt(
    fig,
    "Four curves on a logarithmic horizontal axis, each giving the fraction of absolute "
    "moves at least as large as a given multiple of the pair's own round-trip cost. All "
    "four fall away to the right, and they are ordered by horizon throughout: the "
    "four-hour bar is lowest and the twenty-one-day move highest. At the break-even "
    "multiple of one, marked by a dotted rule, the four-hour curve has already dropped "
    "below half while the longer horizons are still near the top of the axis.",
)

# %% [markdown]
# <a id="b4-how-much-of-one-days-return-carries-into-the-next"></a>
#
# ### B.4 一天的收益率在多大程度上会延续到次日
#
# 在一次每日快照时开仓、下一次快照时平仓，头寸获得的是该货币对在这段时间的收益率。在着手预测这一收益率之前，值得先问问：仅凭该货币对自身的近期走势，已经能解释其中多少？如果昨天上涨的货币对往往还会继续上涨，那么最简单的排序做法——买入昨天上涨的货币对——本身就构成一项策略，而按日交易必须足够及时，才能在这种倾向消退前采取行动。
#
# 这里测量的是**自相关性**，即一个货币对在某一天的收益率与若干天后其收益率之间的相关性。以间隔天数为横轴绘图，就能看出序列自身的过去能解释当前变动的程度，以及这种解释力消退的速度。
#
# 计算时，先在每个货币对内部求自相关，再对各货币对取平均。把二十个货币对拼成一条长序列再算自相关，也会得到一个数，但这个数是错的：每到一个货币对的历史结束、下一个货币对的历史开始的接缝处，就会把不同汇率接在一起算相关，例如用欧元兑美元的收益率与澳元兑新西兰元的收益率配对。阴影区域显示各货币对的结果相差多大，零值附近的色带则表示，如果一个货币对的收益率完全不含有关其自身过去的信息，仍可能观测到多大的相关性。
#
# 这里界定的是原始收益率序列自身的延续程度，不适用于用多天数据构建的特征。第 7 章将检验候选信号与随后收益率的关系，第 8 章将构建信号所用的特征。

# %%
acf = panel_acf(returns, entity_col="symbol", value_col="ret", max_lags=max(HORIZONS))
acf = acf.filter(pl.col("lag") > 0)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
band, spread = dict(alpha=0.3, zorder=1), dict(alpha=0.15, zorder=2)
# 显示文字：无信息时的预期范围
ax.axhspan(
    -acf["band"][0],
    acf["band"][0],
    color=COLORS["copper"],
    label="range expected from no information",
    **band,
)
# 显示文字：各货币对的第 10 至第 90 百分位数
ax.fill_between(
    acf["lag"],
    acf["acf_p10"],
    acf["acf_p90"],
    color=COLORS["blue"],
    label="10th to 90th percentile across pairs",
    **spread,
)
# 显示文字：各货币对的平均值
ax.bar(
    acf["lag"], acf["acf"], color=COLORS["blue"], width=0.6, zorder=3, label="average across pairs"
)
ax.set(xlim=(0.4, max(HORIZONS) + 0.6), ylim=(-0.06, 0.06))
ax.set_xticks(range(1, max(HORIZONS) + 1, 2))
# 显示文字：两次收益率观测之间的天数
ax.set_xlabel("Days between the two returns")
# 显示文字：日收益率的自相关系数
ax.set_ylabel("Autocorrelation of the daily return")
ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.16))
# 显示文字：货币对自身的过去收益率几乎无法解释其下一期收益率
# 显示文字：各货币对内部自相关系数的平均值
add_message_title(
    ax,
    "A pair's own past return accounts for almost none of its next one",
    subtitle="Averaged within each pair",
)
# 显示文字：柱形表示滞后一至二十一天时，各货币对内部日收益率自相关系数的平均值。所有柱形都很短，正负交替，没有连续朝向一侧的情形，并且全部落在图中表示无信息时预期范围的阴影带内。后方更宽的阴影带表示各货币对的第十至第九十百分位数范围，在每个滞后期也都横跨零值。
show_with_alt(
    fig,
    "Bars of the average within-pair autocorrelation of daily returns at lags one to "
    "twenty-one. Every bar is small and they alternate in sign with no run of one "
    "direction, and all of them sit inside the shaded band the chart marks as the range "
    "expected from no information. A wider shaded band behind them gives the tenth to "
    "ninetieth percentile across pairs, and it too straddles zero at every lag.",
)

# %% [markdown]
# <a id="b5-move-size-against-cost"></a>
#
# ### B.5 比较价格变动幅度与成本
#
# 两个数就能概括 B.3 节的图。第一个数是一个调仓间隔内绝对变动幅度的中位数除以往返交易成本的中位数，表示典型变动幅度相当于典型成本的多少倍。第二个数是变动幅度超过相应货币对自身交易成本的比例，即超越曲线与盈亏平衡线交点的纵坐标。这里也列出四小时 K 线的相同比例，因为 C.1 节将用到两者的比较。
#
# 这两个数都不能说明策略赚到了收益。计算时，下跌与上涨完全按相同方式计入，这里也没有判定头寸原本会处于哪一侧。它们所排除的是一种足以让设计立即失败的情形：典型价格变动的幅度小于捕捉它所需的交易成本。

# %%
primary = f"h{PRIMARY_HORIZON}"
cleared = moves.drop_nulls(primary)
median_move_bps = float((cleared[primary] * cleared["cost_bps"]).median())
clears_cost = float((cleared[primary] > 1).mean())
clears_intraday = float((intraday["bar"].drop_nulls() > 1).mean())
# 显示文字：各货币对的往返交易成本为 `{cost['cost_bps'].min()}` 至 `{cost['cost_bps'].max()}` 个基点，中位数为 `{COST_BPS:.0f}` 个基点
# `{PRIMARY_HORIZON}` 天绝对变动幅度的中位数为 `{median_move_bps:.1f}` 个基点，是往返交易成本中位数的 `{median_move_bps / COST_BPS:.1f}` 倍
# 变动幅度超过相应货币对自身往返交易成本的比例：一天为 `{clears_cost:.3f}`，四小时 K 线为 `{clears_intraday:.3f}`
print(
    f"Round trip {cost['cost_bps'].min()} to {cost['cost_bps'].max()} bps across pairs, median "
    f"{COST_BPS:.0f} bps\n"
    f"Median absolute {PRIMARY_HORIZON}-day move {median_move_bps:.1f} bps, "
    f"{median_move_bps / COST_BPS:.1f}x the median round trip\n"
    f"Share of moves larger than their own pair's round trip {clears_cost:.3f} at one day, "
    f"{clears_intraday:.3f} at the four-hour bar"
)

# %% [markdown] tags=["results"]
# 七个美元货币对的假设往返交易成本为 6 个基点，十三个交叉货币对为 16 个基点，整体中位数为 16 个基点。单日绝对变动幅度的中位数为 31.3 个基点，是成本中位数的 2.0 倍。单日变动幅度超过相应货币对自身交易成本的比例为 0.776。按四小时 K 线计算，这一比例降至 0.461。

# %% [markdown]
# <a id="c-design-decisions"></a>
#
# ## C. 设计决策
#
# 前面各节给出了证据。本节将这些证据与 `setup.yaml` 中记录的选择逐一对照，说明每项选择的依据。
#
# <a id="c1-how-often-to-rebalance"></a>
#
# ### C.1 多久调仓一次
#
# 按照 `setup.yaml::decision.cadence`，策略在每日快照时对货币对排序，按下一根 K 线的开盘价交易。B.3 节的结果支持采用这一间隔，而非更快的调仓频率：四小时价格变动能否覆盖往返交易成本，大约各占一半，而单日变动能覆盖成本的比例高得多。因此，缩短间隔意味着付出相同的成本，却只能捕捉更小的变动。B.2 节从报价覆盖面给出了另一项依据：每日快照中有报价的货币对，在某些四小时时点会缺少报价。如果部分货币对在某一时点没有 K 线，按该时点的数据排序就只能排出其余货币对的名次。
#
# <a id="c2-what-would-send-this-design-back"></a>
#
# ### C.2 哪些结果会让这项设计需要重做
#
# 只有在某些结果足以叫停设计时，可行性研究才有意义。这样的结果有三种，分别在能取得相应证据的环节检验，不在本节集中衡量。
#
# 本笔记本有可能发现的是成本过高：如果典型价格变动小于捕捉它所需的往返交易成本，按排序交易所付出的成本就会超过希望捕捉的变动幅度。B.5 节衡量的就是这一点。第 18 章会用回测中实际发生的交易重新衡量，而不再以原始价格变动为依据。
#
# 另外两种结果取决于策略表现，而非数据本身的属性。第 7 章考察，在所考察的期限中，是否有任何一个期限的后续收益率与排序有关。如果排序的表现完全来自各货币对一致做多或做空美元，那么即便有二十个交易代码，策略押注的也只是一种货币的方向，并非横截面上的相对表现。`12_model_analysis` 衡量模型捕捉到的信息有多少来自这一项敞口。
#
# <a id="c3-what-the-strategy-does-with-the-ordering"></a>
#
# ### C.3 策略如何使用排序结果
#
# 按照 `setup.yaml::mapping.class`，策略同时持有多头和空头头寸：买入排名靠前的货币对，卖出排名靠后的货币对。A 节解释了为何这种做法在股票市场成本高，在这里成本却低：货币对本身就是一个相对价格，做空无需借券，成本与做多相同。同时持有多头和空头，也使策略在参与排序的每个货币对上都建立头寸，从而用足 B.2 节测得的投资广度。
#
# 每个头寸分得的资金相同。如果按风险优化权重，就需要估计各货币对如何联动，届时便无法区分排序本身和这项估计各自对结果的贡献。第 17 章在保持排序不变的情况下比较不同的加权方案。

# %% [markdown]
# <a id="d-walk-forward-structure"></a>
#
# ## D. 滚动前推评估的结构
#
# <a id="d1-how-much-an-evaluation-has-to-spend"></a>
#
# ### D.1 有多少个决策日可供评估
#
# 四小时 K 线构成的面板看起来很大，但每天只调仓一次的策略不能把每一行都视为独立的交易机会。可供评估的样本量要按决策日来算。交易日历给出开发期应有的交易日数。将其与实际观测到的天数核对，再将实际的货币对交易日总数与完整面板应有的总数核对，就能看出是否存在缺失。

# %%
expected = calendar.trading_days_between(pd.Timestamp(START_DATE), pd.Timestamp(HOLDOUT_START))
# 显示文字：日历交易日数 `{expected:,}` | 实际观测日数 `{daily['session'].n_unique():,}` | 货币对交易日数：实际 `{len(daily):,}`，应有 `{expected * len(DECLARED_PAIRS):,}`
print(
    f"Calendar trading days {expected:,} | observed {daily['session'].n_unique():,} "
    f"| pair-days {len(daily):,} of {expected * len(DECLARED_PAIRS):,}"
)

# %% [markdown]
# <a id="d2-the-folds"></a>
#
# ### D.2 各折的划分
#
# 先用一段历史数据拟合模型，再用紧随其后的一段数据评估模型，然后将这两个窗口一起向前移动，重复这一过程。每一组先拟合、后评估的窗口称为一**折**。这种评估方法称为**滚动前推**，因为划分窗口始终沿时间顺序推进。
#
# 有一个细节决定了评估是否可信。要预测的是未来一天的收益率，因此训练期最后一天的样本要用训练期结束后的价格来计算标签。如果紧接着就在训练结束后的第一天验证，就相当于用模型已经见过的部分数据为它评分。解决办法是在训练期与验证期之间留出至少与预测期限一样长的间隔，这种做法称为**清除**。间隔长度由 `setup.yaml` 中的 `labels.buffer` 指定。两个较长期限的变体在 `labels.variant_buffers` 中分别指定了更长的间隔：`fwd_ret_5d` 为五天，`fwd_ret_21d` 为二十一天。每个生成评估折的阶段都会根据即将用于训练的标签确定间隔，所以下面的时间线展示的是主标签的设计，三个标签并不共用这一设计。
#
# 划分器接收包括留出集在内的整个样本，并自行根据 `evaluation.holdout_start` 确定留出集边界，后续各阶段也采用同样的做法。传入划分器的只有交易日期，没有价格，所以上面计算的任何数值都没有用到留出集里的数据。
#
# `generate_cv_splits` 按时间顺序为各折编号，因此第 0 折最早，编号最大的那一折是留出集之前的最后一折。图中从最早的一折开始绘制，每折都标上相应编号，因此编号随日期递增，后续各阶段输出的也是同一套编号。下面的三个断言用于核实图中无法确认的事项。训练窗口以年计，而清除间隔仅为一个交易日，窄到无法在图上辨认，只有根据时间线数出间隔的交易日数，才能确认其与标签期限相符。另外两个断言分别检查折数是否与 `setup.yaml` 中声明的一致，以及是否有验证窗口延伸到留出集内。随后直接按划分器返回的边界绘图，无需重新计算，因此图示与实际划分始终一致。

# %%
timeline = bars.select(pl.col("session").alias("timestamp")).unique().sort("timestamp")
splits = generate_cv_splits(
    timeline,
    case_study_id=CASE_STUDY_ID,
    label_buffer=LABEL_BUFFER,
    date_col="timestamp",
)

grid = timeline["timestamp"].to_numpy()
purge_gaps = {
    int(((grid > np.datetime64(s["train_end"])) & (grid < np.datetime64(s["val_start"]))).sum())
    for s in splits
}
last_val = max(split["val_end"] for split in splits)
assert len(splits) == SETUP["evaluation"]["n_splits"], "fold count differs from setup.yaml"
assert last_val < np.datetime64(HOLDOUT_START), "a fold reaches into the holdout"
assert purge_gaps == {PRIMARY_HORIZON}, "a purge gap is not the primary label horizon"
# 显示文字：`{len(splits)}` 折 | 每个边界的清除间隔为 `{min(purge_gaps)}` 个交易日，由 labels.buffer 的取值 `{LABEL_BUFFER}` 确定，与 `{PRIMARY_HORIZON}` 天的主预测期限相符 | 最后一个验证窗口结束于 `{pd.Timestamp(last_val).date()}`，留出集开始于 `{HOLDOUT_START}`
print(
    f"{len(splits)} folds | purge gap {min(purge_gaps)} trading day at every boundary, from "
    f"labels.buffer {LABEL_BUFFER} against the {PRIMARY_HORIZON}-day primary horizon | last "
    f"validation ends {pd.Timestamp(last_val).date()}, the holdout opens {HOLDOUT_START}"
)

fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"])
fold_timeline(ax, splits, holdout=(HOLDOUT_START, HOLDOUT_END))
# 显示文字：交易日
ax.set_xlabel("Trading day")
# 显示文字：各折依次向前滚动，均在留出集开始前结束
# 显示文字：边界由 generate_cv_splits 返回，一天的清除间隔太窄，图中无法辨认
add_message_title(
    ax,
    "Folds roll forward and stop short of the holdout",
    subtitle="Boundaries as generate_cv_splits returned them; the one-day purge is too narrow to see",
)
# 显示文字：每条横条代表滚动前推评估的一折，较长的训练期直接接上较短的验证期。横条从图底部的第七折到顶部的第零折逐级向右上方移动，因此编号最小的折对应最近的窗口。右侧阴影区域表示留出集，没有横条延伸到其中。
show_with_alt(
    fig,
    "One horizontal bar per walk-forward fold, each a long training stretch running "
    "straight into a shorter validation stretch. The bars step up and to the right from "
    "fold seven at the bottom of the history to fold zero at the top, so the lowest fold "
    "number is the most recent window. A shaded region on the right marks the holdout, "
    "and no bar reaches into it.",
)

# %% [markdown]
# <a id="e-what-this-notebook-hands-on"></a>
#
# ## E. 本笔记本向后续阶段传递什么
#
# 没有输出。货币对集合固定，已在 `setup.yaml::universe.symbols` 中声明。本笔记本从这里读取名单，后续阶段需要时也从同一处读取。B.1 节已确认，名单上的每个货币对在样本的每个交易日都有报价，因此没有供后续笔记本筛选可交易货币对的资格表。

# %% [markdown]
# <a id="f-what-the-evidence-says-about-each-setting"></a>
#
# ## F. 各项设置的证据依据
#
# 下表每行列出一项设置、支持该设置的证据，以及读者使用自己的数据时应作出不同选择的条件。
#
# | 设置 | 证据 | 何时应调整设置 |
# |---|---|---|
# | `universe.symbols` | B.2 节，每个决策日有报价的货币对数量，以及它们代表的独立押注数 | 有货币对在每日快照时不再报价，或独立押注数进一步减少 |
# | `decision.cadence` | B.2 节，各快照时有报价的货币对数量；B.3 节，价格变动幅度与成本的比较 | 在所有货币对都有报价的一组时点上，更短间隔内的价格变动开始足以覆盖往返交易成本 |
# | `costs.spread_bps` | B.3 节，两类货币对均按各自声明的点差范围上限计费 | 从报价估算的点差落在声明的范围之外 |
# | `evaluation.n_splits` | D.1 节，可用交易日数；D.2 节，各折的边界 | 开发期不再能容纳所有折 |

# %%
# 显示文字：universe.n_assets `{SETUP['universe']['n_assets']}`，每个决策日有报价的货币对为 `{snap['n'].min()}` 至 `{snap['n'].max()}` 个，数量不足 `{BREADTH_FLOOR}` 的有 `{snap.filter(pl.col('n') < BREADTH_FLOOR).height}` 天，共 `{len(snap)}` 天，独立押注数为 `{participation:.1f}`
# decision.cadence `{SETUP['decision']['cadence']}` | labels.primary `{PRIMARY_LABEL}` | 每次跨越点差的成本 costs.spread_bps，美元货币对 `{SPREAD_BPS['major_pairs']}`，交叉货币对 `{SPREAD_BPS['cross_pairs']}`
# evaluation.n_splits `{SETUP['evaluation']['n_splits']}`，实际生成 `{len(splits)}` 折，最后一个验证窗口结束于 `{pd.Timestamp(last_val).date()}`，留出集未动用
print(
    f"universe.n_assets {SETUP['universe']['n_assets']}, pairs quoting per decision date "
    f"{snap['n'].min()} to {snap['n'].max()}, short of {BREADTH_FLOOR} on "
    f"{snap.filter(pl.col('n') < BREADTH_FLOOR).height} of {len(snap)} dates, independent bets "
    f"{participation:.1f}\n"
    f"decision.cadence {SETUP['decision']['cadence']} | labels.primary {PRIMARY_LABEL} | "
    f"costs.spread_bps per crossing, dollar pairs {SPREAD_BPS['major_pairs']}, crosses "
    f"{SPREAD_BPS['cross_pairs']}\n"
    f"evaluation.n_splits {SETUP['evaluation']['n_splits']}, generated {len(splits)}, last "
    f"validation ends {pd.Timestamp(last_val).date()}, holdout untouched"
)

# %% [markdown] tags=["results"]
# 在全部 3,355 个决策日，二十个货币对都有报价，因此每次都能建齐组合所需的头寸。但根据相关矩阵的特征值谱，独立押注数为 5.3，约为名义数量的四分之一。共生成八折，最后一个验证窗口结束于 2023-12-28。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **在策略决策的时刻统计有报价的标的数量，并取用同一时刻的价格。** 如果退而使用各标的最近一根 K 线，就会用较早的过时价格填补缺失值，面板中的价格也就不再对应同一时刻。
# 2. **要数的是独立押注，而非标的。** 当多个标的具有相同的风险敞口时，相关矩阵特征值谱的参与率给出了组合实际获得的投资广度，其数值可能只相当于标的数量的一小部分。
# 3. **比较不同期限前，先将每次价格变动幅度除以该标的自身的交易成本**，这样就能在同一坐标轴上考察所有标的，看有多大比例的价格变动超过其交易成本。
# 4. **计算面板自相关时，先在各标的内部计算，再取平均。** 把不同标的拼成一个序列，会把拼接处跨标的的相关性也算进去。
# 5. **用交易日历确定决策时间戳，不能只凭观测数据。** 如果总是取观测到的最后一根 K 线，数据不完整时，快照时刻就会悄然偏移。将其与日历规定的收盘时间核对，才能让这种偏移触发报错，而不是照常输出一个数值。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 点差取自假设，而非实测。数据只记录成交价格，没有买卖报价，因此无法从中识别哪些货币对的实际点差超出了声明的范围。
# - 本案例的各个阶段都没有计入头寸隔夜持有时支付或收取的掉期点，因此报告的每项成本都只反映跨越买卖价差的成本，不含持仓成本。如果两种货币的利差对持仓方向不利，实际成本就会高于这里计入的成本。
# - 选择这二十个货币对时，已经知道哪些货币对在今天具有流动性，本笔记本中的任何规则都无法消除名单本身的选择偏差。
#
# **下一步**：使用本开发期的数据，按设定的预测期限构建标签。
