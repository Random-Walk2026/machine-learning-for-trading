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
# <a id="us-firm-characteristics-feasibility-analysis"></a>
#
# # 美国公司特征：可行性分析
#
# 在构建交易策略之前，值得先问一句：这些数据究竟能否支撑这样的策略？
# 本笔记本只考察这个问题，不拟合模型，也不做预测。
#
# `config/setup.yaml` 描述了要检验的策略。策略每月根据当时已知的信息对数千家美国公司排序，买入排名靠前的股票，卖空排名靠后的股票。该文件规定了哪些公司可以入选、多久调仓一次、假设每笔交易的成本是多少，以及如何划分历史数据，分别用于设计和检验策略。本笔记本用数据逐项核查这些假设，并报告结果。
#
# 这里使用的是随 Chen、Pelger 和 Zhu（2020）发布的面板数据。每家公司有四十六项指标，每家公司每月占一行。A 节介绍这些指标，以及这份数据有何特别之处。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 学完本笔记本后，你将能够：
#
# - 检验数据集的实际编码方式是否与文档所述一致，而不只是相信文档
# - 根据公司在股票池中停留的时间描述股票池，并说明这对哪些统计量可以计算有何影响
# - 统计策略在每个调仓日的横截面公司数，并与组合多空两侧所需的头寸数比较
# - 从一张图中读出月度涨跌幅超过相应交易成本的观测占比
# - 通过在各公司内部计算相关性，衡量一家公司能保持其排名多久，而不把整个面板堆叠成一个序列来计算相关性
# - 检查现有样本能否容纳历史数据的滚动前推划分，并确认测试期数据未被读取
#
# <a id="book-reference"></a>
#
# ## 书中对应章节
#
# 第 6 章，第 6.2-6.6 节。本笔记本通过 `load_firm_characteristics` 和 `config/setup.yaml` 读取已发布的面板数据，不写入任何内容。
#
# <a id="prerequisites"></a>
#
# ## 预备知识
#
# 掌握下文介绍的概念即可。即使读者从未接触过横截面排序，也未曾为滚动前推评估划分样本，这两种方法都会在首次使用时得到解释。

# %%
# 中文说明
# 美国公司特征案例研究 - 可行性分析。
"""US Firm Characteristics Case Study - Feasibility Analysis."""

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import yaml
from IPython.display import display
from matplotlib.ticker import PercentFormatter

from case_studies.utils.feasibility import exceedance_curve, fold_timeline, panel_acf
from case_studies.utils.warning_policy import apply_notebook_warning_policy
from data import load_firm_characteristics
from utils.artifact_specs import resolve_label_horizon
from utils.cv_splits import generate_cv_splits
from utils.paths import get_case_study_dir
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

apply_notebook_warning_policy()

# %% tags=["parameters"]
CASE_STUDY_ID = "us_firm_characteristics"
START_DATE = "1990-01-01"
END_DATE = "2016-12-31"
ACF_LAGS = 12

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 策略的所有假设都在 `config/setup.yaml` 中声明。本笔记本直接读取这些值，无需重复设置，因此两处始终一致。这里涉及四组设置，每组都决定了下文要检验的一项内容。
#
# **如何划分历史数据。** 样本从 1990 年延续到 2016 年底。最后一年是*留出集*：设计策略时不查看这段历史，这样最终用它评估策略时，就不会只是在同一批数据上重演已经调优的选择。本笔记本的所有计算都使用较早的那部分数据，称为开发期，分界点由 `holdout_start` 指定。
#
# **策略交易哪些股票。** 发布数据中包含哪些股票，策略就以哪些股票为交易范围。`universe.inclusion_rule` 指明的是数据提供方采用的规则，并非本案例自行制定的规则：只有当一家公司的四十六项指标在某个月全部可用时，该公司当月的记录才会纳入面板。无法再按流动性筛选，因为这份数据不含可用于筛选的价格、成交量或股数。`setup.yaml` 明确规定了需要建立的头寸数：多空两侧各从排序中最多选取五十家公司，因此每个调仓月至少要有一百家公司可选。
#
# **假设交易成本是多少。** 这里采用区间而非单一数值。`costs.per_leg_cost_bps_range` 给出单边成本占交易金额比例的低端和高端估计。将两个端点都翻倍，就得到往返交易成本的区间。B.3 节画出整个区间而非一条线，因为单一数值所暗示的精度超出了这份数据能支持的程度。
#
# **预测什么。** 预测下个月的收益率。配置中还声明了同一结果的两种变体：一种对极端收益率做缩尾处理，另一种转换为上涨或下跌的标签。三种标签的衡量期都是一个月，训练数据和验证数据之间也使用相同的间隔。

# %%
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
SETUP = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())

HOLDOUT_START = str(SETUP["evaluation"]["holdout_start"])
HOLDOUT_END = str(SETUP["evaluation"]["holdout_end"])
PRIMARY_LABEL = SETUP["labels"]["primary"]
LABEL_BUFFER = str(SETUP["labels"]["buffer"])
OUTCOME_HORIZON = resolve_label_horizon(CASE_STUDY_ID, PRIMARY_LABEL, SETUP)
BREADTH_FLOOR = 2 * max(SETUP["backtest"]["sweep"]["top_k_grid"][PRIMARY_LABEL])
LEG_BPS = SETUP["costs"]["per_leg_cost_bps_range"]
ROUND_TRIP_BPS = (2 * LEG_BPS[0], 2 * LEG_BPS[1])
COST_LO, COST_HI = ROUND_TRIP_BPS[0] / 1e4, ROUND_TRIP_BPS[1] / 1e4
TRACKED = {"BEME": "book-to-market", "PROF": "profitability", "r12_2": "momentum"}

# 显示文字：样本期：`{START_DATE}` 至 `{END_DATE}`
print(f"Sample: {START_DATE} to {END_DATE}")
# 显示文字：开发期，下文均使用这段数据：  `{START_DATE}` 至 `{HOLDOUT_START}`
print(f"  Development period, used everywhere below:  {START_DATE} to {HOLDOUT_START}")
# 显示文字：留出集，本笔记本不读取：         `{HOLDOUT_START}` 至 `{HOLDOUT_END}`
print(f"  Holdout, not read by this notebook:         {HOLDOUT_START} to {HOLDOUT_END}")
# 显示文字：股票池：按发布数据的规则 '`{SETUP['universe']['inclusion_rule']}`' 纳入的全部公司 - 仅当各项指标均可用时，才纳入该公司当月的记录
print(
    f"Universe: whatever the release contains, under its rule "
    f"'{SETUP['universe']['inclusion_rule']}' - a firm-month is present only when every measure is"
)
# 显示文字：一次最多买入 `{BREADTH_FLOOR // 2}` 只股票、卖空 `{BREADTH_FLOOR // 2}` 只股票，因此一个月至少要有 `{BREADTH_FLOOR}` 家公司可选，才能建齐组合头寸
print(
    f"  Up to {BREADTH_FLOOR // 2} bought and {BREADTH_FLOOR // 2} sold at once, so at least "
    f"{BREADTH_FLOOR} firms must be present in a month for the book to be filled"
)
# 显示文字：假设成本：单边成本为交易金额的 `{LEG_BPS[0]}` 至 `{LEG_BPS[1]}` 个基点，因此往返成本为 `{ROUND_TRIP_BPS[0]}` 至 `{ROUND_TRIP_BPS[1]}` 个基点
print(
    f"Assumed cost: {LEG_BPS[0]} to {LEG_BPS[1]} basis points of the money traded per leg, so "
    f"{ROUND_TRIP_BPS[0]} to {ROUND_TRIP_BPS[1]} bps for a round trip"
)
# 显示文字：预测期限：`{PRIMARY_LABEL}` 衡量未来一个月的收益率，其变体 `{' and '.join(SETUP['labels']['variants'])}` 的结果也在同一期限结束时确定
print(
    f"Forecast horizon: {PRIMARY_LABEL}, the return over the coming month, with variants "
    f"{' and '.join(SETUP['labels']['variants'])} resolving at the same horizon"
)

# %% [markdown]
# <a id="a-orientation"></a>
#
# ## A. 基本概念
#
# <a id="what-a-firm-characteristic-is"></a>
#
# ### 什么是公司特征
#
# **特征**是公司某个可量化的属性，可能有助于解释其股票接下来的表现。例如，相对于公司拥有的资产价值，股票有多便宜，公司盈利能力如何，近期有多少投资，股价此前涨跌了多少、波动有多大，以及股票是否容易交易。每项特征都根据财务报表和历史价格，逐公司、逐月计算。这份数据包含四十六项特征。
#
# 基于这些特征构建策略，依据的是相对比较，不是绝对估值。这里的指标都不试图回答一家公司值多少钱。它们能用来排序：给定两家公司，哪一家更像过去那些在随后一个月里通常表现良好的公司？因此，策略对股票排序，而不预测股价。
#
# <a id="what-makes-this-release-unusual"></a>
#
# ### 这份数据有何特别之处
#
# 有三个特点，每个都影响本笔记本能检验什么。
#
# 这份数据经过了**匿名化处理**。公司以标识符代替名称，同一标识符只在单个已发布的数据块内保持稳定，不能贯穿整份数据。因此，无法查明一家公司的身份、将它与披露文件匹配，或在整个历史期间可靠地追踪它。
#
# 这份数据**不含价格**。每一列记录的要么是一项特征，要么是当月的已实现收益率。数据中没有报价、成交量或股数，因此交易成本只能假设，无法实测，也不能按流动性筛选股票池。
#
# 这些特征是**排名，而非原始数值**。以账面市值比为例，数据提供方不公布比率本身，而是每月按该比率对所有公司排序，公布各公司在排序中的位置，并将排名缩放到以零为中心的固定区间：排名最低的公司位于一端，最高的位于另一端，居中的公司取值为零。这样的构造使每项特征在每个月都有相同的分布，每项特征保留的信息都只有相对位置。B.1 节将核实数据是否确实采用了这种编码方式。
#
# <a id="why-sorting-firms-against-each-other-is-a-strategy"></a>
#
# ### 为什么对公司做相对排序可以构成一种策略
#
# 策略不判断整体市场的走势。它每月根据模型从特征中提取的信息对公司排序，买入排名靠前的股票，卖空排名靠后的股票。卖空组合尚未持有的股票，需要先借入股票并向出借方支付费用，多头一侧无需承担这项成本。
#
# 同时持有排序两端的头寸，才能检验排序本身。只买入排名靠前股票的组合，其涨跌既受排序影响，也同样受市场影响，因而无法单独衡量排序的贡献。
#
# <a id="the-three-questions-this-notebook-asks"></a>
#
# ### 本笔记本要回答的三个问题
#
# 1. **在策略交易的日期，横截面是否足够宽？** 策略每月调仓，每个月都必须有足够的股票来建齐多空两侧的头寸。
# 2. **典型的月度涨跌幅是否超过捕捉这段行情所需的交易成本？** 这里的成本来自假设而非实测，因此要与一个区间比较，而非与单一数值比较。
# 3. **历史数据是否足以支持可靠的评估？** 既要能多次划分训练期和验证期，又要让留出集始终不被使用。

# %% [markdown]
# <a id="b-universe-and-cost-feasibility"></a>
#
# ## B. 股票池与交易成本的可行性
#
# <a id="b1-load-the-data-and-look-at-the-universe"></a>
#
# ### B.1 加载数据并考察股票池
#
# 加载器为每家公司每月返回一行，`ret` 记录当月的已实现收益率。留出集在这里一次性划出，因此下文的所有计算都只使用设计策略时允许查看的数据。
#
# 开始计算前，先检查三项性质。前两项是常规检查：确认下文持续跟踪的三项特征都存在，并确认没有任何一行落入留出集。第三项检查 A 节所述的编码方式，核实四十六项特征的每个取值是否都落在排名应处的区间内。这项检查能发现这里尤其值得防范的错误：把原始数值当作排名，或把排名当作原始数值，一路算到最后都可能得到看似合理的数字，而原始的账面市值比或利润率在第一行就会远远超出排名的取值范围。

# %%
window = pl.col("timestamp").is_between(
    pl.lit(START_DATE).str.to_date(), pl.lit(END_DATE).str.to_date(), closed="both"
)
panel = load_firm_characteristics(split="all").filter(window)
research = panel.filter(pl.col("timestamp") < pl.lit(HOLDOUT_START).str.to_date()).sort(
    ["symbol", "timestamp"]
)
CHARACTERISTICS = [c for c in research.columns if c not in ("symbol", "timestamp", "ret", "split")]

# %%
values = research.select(CHARACTERISTICS)
lowest = float(values.min().to_numpy().min())
highest = float(values.max().to_numpy().max())
assert not set(TRACKED) - set(research.columns), "a characteristic is absent from the release"
assert research["timestamp"].max() < np.datetime64(HOLDOUT_START), "the frame reaches the holdout"
assert lowest >= -0.5 and highest <= 0.5, "a characteristic falls outside the interval of a rank"
# 显示文字：`{research['symbol'].n_unique():,}` 家公司，`{len(research):,}` 条公司月度记录，`{research['timestamp'].n_unique():,}` 个月末，时间从 `{research['timestamp'].min()}` 至 `{research['timestamp'].max()}`
# `{len(CHARACTERISTICS)}` 项特征，所有取值均在 `{lowest:.2f}` 与 `{highest:.2f}` 之间
print(
    f"{research['symbol'].n_unique():,} firms, {len(research):,} firm-months, "
    f"{research['timestamp'].n_unique():,} month-ends from {research['timestamp'].min()} to "
    f"{research['timestamp'].max()}\n"
    f"{len(CHARACTERISTICS)} characteristics, every value between {lowest:.2f} and {highest:.2f}"
)

# %% [markdown]
# 一万个匿名标识符只说明数量，还不足以描述股票池。要判断这个面板算出的结果是否可信，读者首先需要知道一家公司会在面板中停留多久，因为下文有两件事取决于此。B.4 节的统计量要在每家公司内部计算，因此需要公司有足够长的历史记录。如果股票池成员更替很快，策略就要不断买进和卖出股票，而这些买卖正是 B.3 节交易成本的计费对象。
#
# 下表按各家公司出现的月数分组。`share_unbroken` 表示各组中月度记录连续无缺口的公司占比。缺口之所以重要，是因为如果下一行记录已经是两年后，那么算出的就根本不是公司本月排名与“一个月后”排名之间的相关性。
#
# 读表时，应关注哪些组贡献了最多的数据行，而不只是哪些组的公司最多。大多数公司在面板中停留的时间很短，但面板中的大部分记录仍来自停留时间长的公司。

# %%
months = research.select("timestamp").unique().sort("timestamp").with_row_index("month")
indexed = research.join(months, on="timestamp")
tenure_band = (
    pl.when(pl.col("months_present") < 24)
    .then(pl.lit("1. under 2 years"))
    .when(pl.col("months_present") < 60)
    .then(pl.lit("2. 2 to 5 years"))
    .when(pl.col("months_present") < 120)
    .then(pl.lit("3. 5 to 10 years"))
    .otherwise(pl.lit("4. 10 years or more"))
)
by_firm = indexed.group_by("symbol").agg(
    pl.len().alias("months_present"),
    (pl.col("month").max() - pl.col("month").min() + 1).alias("span"),
)
by_firm = by_firm.with_columns((pl.col("months_present") == pl.col("span")).alias("unbroken"))
tenure = (
    by_firm.with_columns(tenure_band.alias("tenure"))
    .group_by("tenure")
    .agg(
        pl.len().alias("firms"),
        pl.col("months_present").sum().alias("firm_months"),
        pl.col("unbroken").mean().round(3).alias("share_unbroken"),
    )
    .with_columns(
        (100 * pl.col("firm_months") / pl.col("firm_months").sum()).round(1).alias("pct_of_rows")
    )
    .sort("tenure")
)
with pl.Config(tbl_rows=tenure.height, tbl_cols=tenure.width):
    display(tenure)

# %% [markdown]
# <a id="b2-how-many-firms-are-available-when-the-strategy-trades"></a>
#
# ### B.2 策略交易时有多少家公司可选
#
# 若组合买入五十家公司的股票，同时卖空另外五十家公司的股票，那么调仓当月必须有一百家公司可选。因此，决定策略能否实施的是每个月有多少家公司，而非整个样本共有多少家公司。如果某段时间的横截面太窄，连多头或空头一侧的头寸都建不齐，整个历史期间的平均值就会掩盖这段情况。

# %%
breadth = research.group_by("timestamp").agg(pl.len().alias("n_firms")).sort("timestamp")

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
# 显示文字：横截面公司数
ax.plot(
    breadth["timestamp"],
    breadth["n_firms"],
    color=COLORS["blue"],
    linewidth=1.2,
    label="firms in the cross-section",
)
# 显示文字：多空两侧所需的头寸总数
ax.axhline(
    BREADTH_FLOOR,
    color=COLORS["copper"],
    ls="--",
    lw=1.5,
    label="positions to fill across both sides",
)
ax.set_ylim(0, None)
# 显示文字：月末公司数
ax.set_ylabel("Firms at the month-end")
ax.legend(frameon=False, fontsize=8, loc="lower left")
# 显示文字：横截面公司数始终远高于所需头寸数
# 显示文字：每个月末各项指标均可用的公司数
add_message_title(
    ax,
    "The cross-section never comes near the number of positions to fill",
    subtitle="Firms with every measure available, counted at each month-end",
)
# 显示文字：将每个月末各项特征齐全的公司数与多空组合两侧所需的头寸总数比较。
show_with_alt(
    fig,
    "Firms carrying every characteristic at each month-end, against the number of positions the long-short book has to fill on both sides.",
)

# %% [markdown]
# <a id="b3-what-a-round-trip-costs-and-what-a-move-is-worth"></a>
#
# ### B.3 往返交易的成本与股价涨跌的幅度
#
# 这份数据不含报价，因此无法据此估算各只股票的交易成本。`setup.yaml::costs` 为单边成本设定了一个区间，以交易金额的**基点**表示，一个基点等于百分之一的百分之一。这里将两个端点都翻倍，得到往返交易成本区间，并在图上画出上下限。如果把这个如实反映不确定性的区间压缩成一个中点，就会暗示这份数据具备它所达不到的精度。
#
# 多空排序策略赚取的是买入股票与卖空股票之间的收益率差，而非市场收益率。因此，应与成本比较的是同一个月里各公司股票的收益率相差多大，而非市场涨跌了多少。**十分位距**是衡量这种差异的一种方法：逐月用第 90 百分位公司的收益率减去第 10 百分位公司的收益率。如果这一差距缩小到接近往返交易成本，那么支付交易成本后就没有收益可赚了。

# %%
returns = research.select("timestamp", "ret").drop_nulls("ret")
dispersion = (
    returns.group_by("timestamp")
    .agg((pl.col("ret").quantile(0.9) - pl.col("ret").quantile(0.1)).alias("interdecile"))
    .sort("timestamp")
)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
# 显示文字：公司股票收益率的第 90 百分位数减去第 10 百分位数
ax.plot(
    dispersion["timestamp"],
    dispersion["interdecile"],
    color=COLORS["blue"],
    lw=1.2,
    label="90th minus 10th percentile of firm returns",
)
# 显示文字：假设的往返交易成本
ax.axhspan(COST_LO, COST_HI, color=COLORS["copper"], alpha=0.35, label="assumed round trip")
ax.set_yscale("log")
ax.set_ylim(COST_LO / 2, None)
ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=1))
# 显示文字：公司间的月度收益率差（对数刻度）
ax.set_ylabel("Spread across firms in one month (log scale)")
ax.legend(frameon=False, fontsize=8, loc="lower left")
# 显示文字：多空排序策略所面对的股票间月度收益率差始终远高于往返交易成本
# 显示文字：每月第 90 与第 10 百分位公司之间的收益率差
add_message_title(
    ax,
    "The spread a long-short sorts within never approaches the round trip",
    subtitle="Monthly spread between the firms at the 90th and 10th percentiles",
)
# 显示文字：用对数刻度展示每月收益率位于第 90 和第 10 百分位的公司之间的收益率差，并与假设的往返交易成本区间比较。
show_with_alt(
    fig,
    "Monthly spread between the firms at the 90th and 10th percentiles of return, on a log scale, against the band of assumed round-trip cost.",
)

# %% [markdown]
# 这个序列有两个特点值得指出，因为两者都关系到后续决策。市场承压时，收益率差会急剧扩大，因此横截面排序的机会恰恰在风险最高时最大。自世纪之交以来，收益率差总体上逐渐下降：在样本期内，是机会本身在收窄，而不是成本上升挤压了机会。
#
# 下图直接考察成本问题。这是一条**超越概率曲线**，读的是给定幅度右侧的占比：在横轴上选一个涨跌幅，曲线便给出涨跌幅至少达到该值的公司月度记录占比。曲线与成本区间相交处的纵坐标，表示涨跌幅超过相应往返交易成本的观测占比。
#
# 读这张图时，要分清涨跌幅和策略收益。图中给出的是价格变动幅度的分布，忽略了方向。它并不表示策略能获得的收益率：所有涨跌幅都取了绝对值，也没有确定头寸在行情中会站在哪一边。排序能否选对方向，是从第 7 章开始才探讨的问题。这里只考察变动幅度是否大到值得一试。

# %%
magnitude, fraction = exceedance_curve(returns["ret"].abs().to_numpy())

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
# 显示文字：所有公司月度记录
ax.plot(magnitude * 1e4, fraction, color=COLORS["blue"], lw=1.6, label="all firm-months")
# 显示文字：假设的往返交易成本
ax.axvspan(*ROUND_TRIP_BPS, color=COLORS["copper"], alpha=0.35, label="assumed round trip")
ax.set_xscale("log")
ax.set_xlim(1, 3e4)
# 显示文字：月收益率绝对值（基点，对数刻度）
ax.set_xlabel("Absolute monthly return (bps, log scale)")
# 显示文字：涨跌幅至少达到该值的公司月度记录占比
ax.set_ylabel("Fraction of firm-months at least this large")
ax.legend(frameon=False, fontsize=8, loc="lower left")
# 显示文字：几乎每次月度涨跌的幅度都超过了需要覆盖的往返交易成本
# 显示文字：开发期内各公司股票收益率的绝对值
add_message_title(
    ax,
    "Almost every monthly move is larger than the round trip it has to clear",
    subtitle="Absolute firm returns over the development period",
)
# 显示文字：各公司股票月收益率绝对值的超越概率曲线：涨跌幅至少达到给定值的公司月度记录占比，与假设的往返交易成本区间对照。
show_with_alt(
    fig,
    "Exceedance curve of absolute monthly firm returns: the fraction of firm-months moving at least a given size, against the assumed round-trip cost band.",
)

# %% [markdown]
# <a id="b4-how-long-a-firm-keeps-its-place-in-the-ranking"></a>
#
# ### B.4 一家公司的排名能保持多久
#
# 只有当某个月末的特征到下个月末仍有信息价值，每月调仓才值得为此进行交易。由于每项特征都是排序中的位置，而非原始数值，问题可以问得很精确：一家公司在该项排序中的位置变化得有多快？
#
# 这里用**自相关系数**衡量，即一家公司某个月的排名与若干个月后自身排名之间的相关系数。以间隔月数为横轴画出自相关系数，就能看出一家公司能保持其排名多久。答案因排序指标而异，而且差别很大，这正是把三条曲线画在一起的原因。账面市值比和盈利能力来自每年更新几次的财务报表。动量衡量过去一段时间的收益率，计算窗口每月剔除最早的一个月，再纳入最新的一个月，因此即使公司本身毫无变化，其动量排名也可能改变。
#
# 计算时先在每家公司内部求自相关系数，再对各家公司的结果取平均。如果把数千家公司的记录拼成一条长序列再求相关系数，也会得到一个数字，但这个数字是错的：在每家公司历史记录的末尾与下一家公司记录的开头相接处，参与计算的是两家互不相关的公司。月度记录有缺口的公司会被剔除，因为有了缺口，某个月的下一行看起来是次月，实际上却不是。历史记录太短、无法估计最长滞后期自相关系数的公司也会被剔除。图中的色带表示，如果一家公司的排名完全不含自身过去排名的信息，仍有可能观察到多大范围的相关系数。

# %%
unbroken = by_firm.filter(pl.col("unbroken")).select("symbol")
tracked = indexed.join(unbroken, on="symbol").sort(["symbol", "timestamp"])
acfs = {
    name: panel_acf(tracked, entity_col="symbol", value_col=name, max_lags=ACF_LAGS, min_obs=48)
    for name in TRACKED
}

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
palette = (COLORS["blue"], COLORS["amber"], COLORS["copper"])
for (name, label), color in zip(TRACKED.items(), palette, strict=True):
    acf = acfs[name]
    ax.plot(acf["lag"], acf["acf"], color=color, lw=1.6, marker="o", ms=3, label=label)
band = float(acfs[next(iter(TRACKED))]["band"][0])
# 显示文字：无历史排名信息时的预期范围
ax.axhspan(
    -band, band, color=COLORS["neutral"], alpha=0.2, label="range expected from no information"
)
# 显示文字：两次排名相隔的月数
ax.set_xlabel("Months between the two ranks")
# 显示文字：公司排名与其历史排名的相关系数
ax.set_ylabel("Correlation of a firm's rank with its own past")
ax.legend(frameon=False, fontsize=8, ncol=2)
# 显示文字：动量排名的持续性在一年内衰减，财务指标排名的持续性则未衰减
# 显示文字：仅纳入月度记录连续的公司，在各公司内部计算后取平均
add_message_title(
    ax,
    "Momentum ranks decay inside a year; the accounting ranks do not",
    subtitle="Averaged within each firm, over firms with an unbroken monthly history",
)
# 显示文字：按滞后月数展示公司在账面市值比、盈利能力和动量三项指标上横截面排名的自相关系数，并与排名不含历史信息时的预期区间比较。
show_with_alt(
    fig,
    "Autocorrelation of a firm's cross-sectional rank with its own past, by months of lag, for book-to-market, profitability and momentum, against the band expected from no information.",
)

# %% [markdown]
# <a id="b5-move-size-against-cost"></a>
#
# ### B.5 涨跌幅与成本的比较
#
# 两个数字可以概括 B.3 节图中的结果。第一个数字是月度涨跌幅绝对值的中位数除以假设的往返交易成本区间的中点，说明典型涨跌幅是典型成本的多少倍。第二个数字是涨跌幅超过该区间上限的观测占比，这是衡量同一问题的更保守方式。
#
# 这两个数字都不能说明策略能赚到钱。它们对下跌和上涨一视同仁，而无论价格往哪个方向走，往返交易的两次单边成本都要支付。它们排除的是一种会让策略设计一开始就行不通的情形：典型的涨跌幅小于捕捉这段行情的成本。

# %%
absolute = returns.select(pl.col("ret").abs().alias("move"))
median_move_bps = float(absolute["move"].median()) * 1e4
clears_cost = float((absolute["move"] > ROUND_TRIP_BPS[1] / 1e4).mean())
# 显示文字：月度涨跌幅绝对值的中位数为 `{median_move_bps:.0f}` 个基点，往返交易成本为 `{ROUND_TRIP_BPS[0]}` 至 `{ROUND_TRIP_BPS[1]}` 个基点，前者是该区间中点的 `{median_move_bps / np.mean(ROUND_TRIP_BPS):.0f}` 倍
# 涨跌幅超过区间上限的观测占比为 `{clears_cost:.3f}`
print(
    f"Median absolute monthly move {median_move_bps:.0f} bps against a round trip of "
    f"{ROUND_TRIP_BPS[0]} to {ROUND_TRIP_BPS[1]} bps, "
    f"{median_move_bps / np.mean(ROUND_TRIP_BPS):.0f}x the middle of that range\n"
    f"Share of moves larger than the upper end of the range {clears_cost:.3f}"
)

# %% [markdown] tags=["results"]
# 月度涨跌幅绝对值的中位数为 706 个基点，假设的往返交易成本为 10 至 40 个基点，前者是该区间中点的 28 倍。涨跌幅超过区间上限的公司月度记录占比为 0.961。

# %% [markdown]
# <a id="c-design-decisions"></a>
#
# ## C. 设计决策
#
# 前面各节给出了证据。本节将这些证据与 `setup.yaml` 中记录的选择对应起来，说明每项选择的依据。
#
# <a id="c1-how-often-to-rebalance"></a>
#
# ### C.1 多久调仓一次
#
# `setup.yaml::decision.cadence` 规定，策略在月末收盘时对公司排序，在下次开盘时交易。这份数据按月发布，因此没有更高频的调仓方案可供比较；数据频率决定了策略可能达到的最高频率。B.4 节表明，即使能更频繁地调仓，价值也不大：财务指标排名从一个月到下个月几乎不变，因此更频繁地调仓，多半只是在付费交易排名中的噪声，而非响应排序信号的变化。
#
# 数据提供方在六月底更新年度财务变量，在每个月末更新月度变量，供次月使用。由于没有公布财务报告的披露日期，本笔记本无法核实每个数值何时可以获知。这是发布数据本身的局限，并非策略设计的选择。
#
# <a id="c2-what-would-send-this-design-back"></a>
#
# ### C.2 什么结果会让这套设计需要重做
#
# 只有当某种结果足以叫停策略设计时，可行性研究才有意义。本笔记本有可能发现的这类问题是交易成本过高：如果典型的月度涨跌幅小于捕捉这段行情所需的往返交易成本，排序策略付出的交易成本就会超过它试图捕捉的行情幅度。B.5 节做的就是这项测量，第 18 章会对回测中实际执行的交易重复测量，届时比较的对象不再是未经处理的价格涨跌幅。
#
# 其余问题涉及策略的表现，而非数据本身的性质，因此各自在能获得相应证据时检验。第 7 章考察排序与随后的收益率究竟有没有关系。第 16 章考察扣除空头一侧的借券费用后，单位风险收益是否足以让策略值得运行。如果收益集中在最难交易的股票上，那么策略在大规模运作时就无法获得这样的收益。这份数据无法回答这个问题，因为它没有公布衡量各只股票按美元金额交易难易程度的指标。
#
# <a id="c3-what-the-strategy-does-with-the-ordering"></a>
#
# ### C.3 策略如何使用排序结果
#
# `setup.yaml::mapping.class` 按模型评分对公司排序，并持有排序两端的头寸。A 节已经说明原因：如果只买入排名靠前的股票，组合表现既受排序影响，也同样随市场波动。
#
# 多空两侧分别将本侧资金等额分配给所持的每只股票。如果针对风险优化权重，就需要估计这些股票如何共同波动，并把这一估计纳入组合结果，因而无法再把排序本身的贡献与估计的贡献区分开来。`setup.yaml` 在这里排除这类权重还有第二个原因：这些方法需要每只股票的历史收益率，而公司标识符仅在单个已发布的数据块内保持稳定，无法据此可靠地获得每只股票的历史收益率序列。

# %% [markdown]
# <a id="d-walk-forward-structure"></a>
#
# ## D. 滚动前推评估的结构
#
# <a id="d1-how-much-an-evaluation-has-to-spend"></a>
#
# ### D.1 有多少个时点可用于评估
#
# 七十五万行数据看起来是个大样本，但每月调仓一次的策略不能把每一行都当作一次独立的机会。它可用于评估的是一个个月末时点。某个月的横截面越宽，对该月结果的估计就越精确，却不会因此多出一个月的观测。

# %%
# 显示文字：月末时点数 `{research['timestamp'].n_unique():,}` | 公司数 `{research['symbol'].n_unique():,}` | 公司月度记录数 `{len(research):,}`
# 每个月末的公司数：中位数为 `{breadth['n_firms'].median():,.0f}`，最少为 `{breadth['n_firms'].min():,}`，最多为 `{breadth['n_firms'].max():,}`
print(
    f"Month-ends {research['timestamp'].n_unique():,} | firms {research['symbol'].n_unique():,} | "
    f"firm-months {len(research):,}\n"
    f"Firms per month-end: {breadth['n_firms'].median():,.0f} at the median, "
    f"{breadth['n_firms'].min():,} at the fewest, {breadth['n_firms'].max():,} at the widest"
)

# %% [markdown]
# <a id="d2-the-folds"></a>
#
# ### D.2 交叉验证的各折
#
# 先用一段历史数据拟合模型，再用随后的一段数据评估模型，然后将这两个窗口一起向前滚动，重复上述过程。每一对先拟合、后评估的窗口称为**一折**。这种评估方式称为**滚动前推验证**，因为切分始终沿时间顺序向前推进。
#
# 窗口边界由两项设置决定，两者回答的问题不同。在训练窗口与随后的验证窗口之间留出间隔，这种做法称为**清除**。间隔宽度取自 `setup.yaml` 中的 `labels.buffer`，本例为一个月，对三种标签均适用。另一项设置 `labels.horizons` 表示从标签自身的时间戳算起，还要过多久才能确定结果。它决定了在留出期开始前，必须从最后一个验证窗口的末尾扣除多长时间。在这份数据中，这两个时长并不相同。每行将某个月末观测到的特征与次月取得的收益率配对，并以取得收益的月份标记日期。因此，每行的结果在该行标注的时间戳上就已实现，从时间戳到结果实现的期限为零，最后一个验证窗口无需缩短。缓冲期仍保留一个月，这是出于审慎，并非必须如此。
# [`02_labels`](02_labels.ipynb) 直接用数据核实这种时间对齐关系，而非预先假定它成立。
#
# 切分器接收包括留出集在内的完整样本，并自行按 `evaluation.holdout_start` 划定留出集边界，后续各阶段也采用相同做法。传给切分器的只有月末日期，没有收益率，因此上文计算的任何数值都未用到留出集中的观测值。
#
# `generate_cv_splits` 按时间顺序给各折编号，因此第 0 折最早，编号最大的是留出集之前的最后一折。图中从最早的一折开始绘制，并标出每折的编号，所以编号随日期递增。后续各阶段输出的也是这套编号。下方的两条断言核对了按此比例绘图无法看清的两点：折数与 `setup.yaml` 声明的一致，且没有验证窗口延伸到留出集。绘图时直接采用切分器返回的边界，无需重新计算，因此图中的边界与实际分折完全一致。

# %%
splits = generate_cv_splits(
    panel.select("timestamp"),
    case_study_id=CASE_STUDY_ID,
    label_buffer=LABEL_BUFFER,
    outcome_horizon=OUTCOME_HORIZON,
    date_col="timestamp",
)
last_val = max(split["val_end"] for split in splits)
assert len(splits) == SETUP["evaluation"]["n_splits"], "fold count differs from setup.yaml"
assert last_val < np.datetime64(HOLDOUT_START), "a fold reaches into the holdout"
# 显示文字：`{len(splits)}` 折 | 每折训练期为 `{SETUP['evaluation']['train_size']}`，验证期为 `{SETUP['evaluation']['val_size']}`，按 labels.buffer 留出 `{LABEL_BUFFER}` 的间隔，结果实现期限为 `{OUTCOME_HORIZON}`
# 验证期从 `{min((split['val_start'] for split in splits)).date()}` 至 `{last_val.date()}`，留出期始于 `{HOLDOUT_START}`
print(
    f"{len(splits)} folds | training {SETUP['evaluation']['train_size']} and validation "
    f"{SETUP['evaluation']['val_size']} each, purged by labels.buffer {LABEL_BUFFER}, "
    f"outcome horizon {OUTCOME_HORIZON}\n"
    f"Validation runs {min(split['val_start'] for split in splits).date()} to "
    f"{last_val.date()}, and the holdout opens {HOLDOUT_START}"
)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
fold_timeline(ax, splits, holdout=(HOLDOUT_START, HOLDOUT_END))
ax.set_xlabel("Month-end")
# 显示文字：各折依次向前滚动，均在留出期开始前结束
# 显示文字：边界取自 generate_cv_splits 的返回结果，每折的训练窗口与验证窗口相隔一个月
add_message_title(
    ax,
    "Folds roll forward and stop short of the holdout",
    subtitle="Boundaries as generate_cv_splits returned them; one month separates each pair",
)
# 显示文字：generate_cv_splits 返回的滚动前推验证各折边界：十个训练窗口各自后接一个验证窗口，最后一个验证窗口结束后才进入留出期。
show_with_alt(
    fig,
    "Walk-forward fold boundaries as generate_cv_splits returned them: ten training windows each followed by its validation window, and the held-back period after the last of them.",
)

# %% [markdown]
# <a id="e-what-this-notebook-hands-on"></a>
#
# ## E. 本笔记本向后续环节提供什么
#
# 没有额外输出。股票池由发布的数据直接确定，因此无需另建一张资格表供后续笔记本筛选：面板本身就只包含当时可参与排序的公司观测记录。

# %% [markdown]
# <a id="f-what-the-evidence-says-about-each-setting"></a>
#
# ## F. 各项设置的依据
#
# 每行对应一项设置，列出选择它的依据，以及读者使用自己的数据时应在什么条件下作出不同选择。
#
# | 设置 | 依据 | 何时应作出不同选择 |
# |---|---|---|
# | `universe.inclusion_rule` | B.1 的入样公司及其留存时长，B.2 的各月末公司数 | 当月公司数不足以建满排序策略的多空两侧头寸 |
# | `decision.cadence` | B.3 的价格变动幅度与成本对比，B.4 的排名持续时间 | 价格变动幅度不再足以覆盖往返交易成本，或用于排序的指标在一个调仓周期内彻底改变 |
# | `costs.per_leg_cost_bps_range` | B.3 的分析，以及发布的数据中没有任何报价这一事实 | 可以逐家公司测算交易成本，或组合开始交易成本超出该区间的股票 |
# | `mapping.class` | B.2 的各月末公司数与多空两侧所需头寸数对比 | 某一侧无法建满头寸，或已无股票可供借入 |
# | `evaluation.n_splits` | D.1 的可用月末数，D.2 的各折边界 | 留出期之前的历史已不足以容纳所有折 |

# %%
# 显示文字：universe.inclusion_rule `{SETUP['universe']['inclusion_rule']}` | mapping.class `{SETUP['mapping']['class']}` | decision.cadence `{SETUP['decision']['cadence']}`
# 各月末公司数为 `{breadth['n_firms'].min():,}` 至 `{breadth['n_firms'].max():,}` 家，低于所需 `{BREADTH_FLOOR}` 个头寸的月末有 `{breadth.filter(pl.col('n_firms') < BREADTH_FLOOR).height}` 个，月末总数为 `{len(breadth)}` 个 | costs.per_leg_cost_bps_range `{LEG_BPS}` | labels.primary `{PRIMARY_LABEL}`
# evaluation.n_splits `{SETUP['evaluation']['n_splits']}`，实际生成 `{len(splits)}` 折，验证期从 `{min((split['val_start'] for split in splits)).date()}` 至 `{last_val.date()}`，留出集未动用
print(
    f"universe.inclusion_rule {SETUP['universe']['inclusion_rule']} | mapping.class "
    f"{SETUP['mapping']['class']} | decision.cadence {SETUP['decision']['cadence']}\n"
    f"firms per month-end {breadth['n_firms'].min():,} to {breadth['n_firms'].max():,}, below the "
    f"{BREADTH_FLOOR} positions to fill on "
    f"{breadth.filter(pl.col('n_firms') < BREADTH_FLOOR).height} of {len(breadth)} month-ends | "
    f"costs.per_leg_cost_bps_range {LEG_BPS} | labels.primary {PRIMARY_LABEL}\n"
    f"evaluation.n_splits {SETUP['evaluation']['n_splits']}, generated {len(splits)}, validation "
    f"{min(split['val_start'] for split in splits).date()} to {last_val.date()}, holdout untouched"
)

# %% [markdown] tags=["results"]
# 各月末横截面包含 2,032 至 2,826 家公司，远多于排序策略在多空两侧合计所需的 100 个头寸，312 个月末的公司数均未低于这一门槛。共生成十折，验证窗口覆盖 2006-11-30 至 2015-12-31，留出年份在最后一个验证窗口结束后开始。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **在用数据集做任何计算之前，先核对其编码方式。** 无论把排名当作指标水平，还是把指标水平当作排名，直到计算结束，所得数字都可能看似合理。在加载数据时加一条断言，就能拦住这种错误。
# 2. **用成员在股票池中的留存时长来描述股票池。** 典型成员有多长的历史，决定了哪些统计量能够计算。公司数量最多的组，往往不是贡献面板观测行数最多的组。
# 3. **在策略实际调仓的日期清点股票池中的公司数**，并与多空两侧所需的头寸数比较。全样本平均值会掩盖可选公司较少的时段。
# 4. **用策略实际赚取的收益来衡量机会。** 多空排序策略赚取的是买入股票与卖空股票之间的收益率差，因此必须超过交易成本的是这一收益率差，而非市场涨跌幅。
# 5. **如果成本取自假设而非实测，应明确说明**，并绘出设定的区间。只取区间中点会让成本估计显得比数据所能支持的更精确。
# 6. **计算面板自相关时，先在各实体内部计算，再对各实体取平均**，计算前先剔除历史记录存在缺口的实体。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 标识符仅在各自发布的数据块内保持稳定，因此无法在整个历史区间内可靠地追踪同一家公司，也无法根据发布的数据核查提供方如何处理已停止交易的公司。
# - 数据截至最后一年的十二月，因此留出集仅覆盖一年，是本书所有案例研究中最短的留出期。时间短到一个异常年份就足以主导评估结果。
# - 所有公司在所有月份都采用同一个假设成本区间。排序可能选中规模最小、交易最不活跃的公司，这些股票的实际往返交易成本会远高于设定区间，而发布的数据中没有衡量个股交易难易程度的指标。
# - 2001 年实行十进制报价之前，买卖价差远大于实施之后。`setup.yaml::costs.era_note` 记录了这一差异，但成本计算并未将其纳入。
#
# **下一步**：使用这段开发期的数据，按设定的月度期限构建标签。
