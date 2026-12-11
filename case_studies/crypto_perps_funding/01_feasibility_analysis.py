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
# <a id="crypto-perpetuals-funding-feasibility-analysis"></a>
#
# # 加密货币永续合约资金费：可行性分析
#
# 在构建交易策略之前，值得先问一个问题：现有数据究竟能否支撑这样的策略？
# 本笔记本只检验这一点，不拟合模型，也不做预测。
#
# `config/setup.yaml` 描述了待检验的策略。该策略交易币安的永续合约，每八小时按各合约当前的多头持仓成本排序，买入排名一端的合约，同时卖出另一端的合约。该文件规定了交易哪些合约、何时可以调整头寸、每笔交易的假定成本，以及如何划分历史数据，分别用于策略设计和测试。本笔记本逐项用数据检验这些假设，并报告结果。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本笔记本后，你将能够：
#
# - 对于各实体起始日期不同的面板，在策略可以交易的各个时点统计成员数，并与策略希望持有的头寸数比较
# - 从一张图中读出，有多大比例的价格变动幅度超过捕捉该变动所需的手续费
# - 在每份合约内部计算相关性，而不把不同合约拼成一个序列，据此衡量某项指标对同一合约的描述能维持多久
# - 根据这种持续性推算样本含有多少个独立观测值，这个数量小于样本行数
# - 检查现有样本是否足以按前向滚动方式划分历史数据，并确认测试期数据未经读取
#
# <a id="book-reference"></a>
#
# ## 对应书中章节
#
# 第 6 章，第 6.2-6.6 节。本笔记本读取币安永续合约 K 线和 `config/setup.yaml`，不写入任何文件。
#
# <a id="prerequisites"></a>
#
# ## 预备知识
#
# 下文会定义所需概念，无需其他预备知识。即使读者从未交易过永续合约，也从未为前向滚动评估划分过样本，都可以在首次用到相应概念时看到解释。

# %%
# 中文说明
# 加密货币永续合约资金费案例研究 - 可行性分析。
"""Crypto Perpetuals Funding Case Study - Feasibility Analysis."""

import re

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import yaml
from IPython.display import display

from case_studies.utils.feasibility import exceedance_curve, fold_timeline, panel_acf
from case_studies.utils.warning_policy import apply_notebook_warning_policy
from data import load_crypto_perps
from utils.cv_splits import generate_cv_splits, normalize_label_buffer
from utils.paths import get_case_study_dir
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt, zero_line

apply_notebook_warning_policy()

# %% tags=["parameters"]
CASE_STUDY_ID = "crypto_perps_funding"
START_DATE = "2020-01-01"
END_DATE = "2025-12-31"
MAX_SYMBOLS = 0

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 策略的所有假设都在 `config/setup.yaml` 中声明。本笔记本直接读取这些值，无需重复定义，因此两处始终一致。这里涉及四组设置，每组都决定了下文要检验的一项内容。
#
# **如何划分历史数据。** 样本从 2020 年延续至 2025 年底。最后两年是*留出集*：设计策略时不查看这段历史数据，这样，最终在留出集上评估时，就不会只是在同一批数据上重演已经调优的选择。本笔记本的所有计算都使用较早的那段数据，称为开发期。`holdout_start` 指定了分界点。
#
# **策略交易哪些合约。** `setup.yaml` 列出了 19 份合约。并非每份合约都贯穿整个样本期：永续合约从交易所挂牌时才开始有数据，此前没有历史记录。因此，这是一个*非平衡面板*，其宽度需要实际测量。策略持有排名两端的合约，每侧最多 10 份，所以每次调仓时至少要有 20 份合约同时报价。这一下限来自策略随后要搜索的组合规模参数网格，并非额外假设。
#
# **何时可以交易。** `decision.cadence` 将每次决策安排在交易所每八小时一次的资金费结算时点，每天三次。这个频率取决于信息何时更新，无需调优：只有一个资金费周期结算时，策略用于排序的指标才有新的观测值。
#
# **每笔交易的假定成本。** 交易所按固定费率收费，分为两档，以基点报价，往返交易的开仓和平仓各收一次。与买卖价差不同，这项费率由交易所公布，无需根据数据估计。B.3 节将它与相应交易期间的价格变动幅度作比较。

# %%
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
SETUP = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())

HOLDOUT_START = str(SETUP["evaluation"]["holdout_start"])
HOLDOUT_END = str(SETUP["evaluation"]["holdout_end"])
HOLDOUT_TS = pl.lit(HOLDOUT_START).str.to_datetime().dt.replace_time_zone("UTC")
PRIMARY_LABEL, LABEL_BUFFER = SETUP["labels"]["primary"], SETUP["labels"]["buffer"]
# `labels.buffer` 的值是 "8H"，而 pandas 已弃用 "H"，改用 "h"，因此直接用配置中的字符串构造
# Timedelta 会在下文每张图的下方显示 FutureWarning。
# 144 次已登记的训练运行都使用该配置字符串计算哈希值，因此保留声明的原值，
# 只在此处转换。`normalize_label_buffer` 会识别单位，而非简单调用 `.lower()`：
# "21D" 保持为 "21D"，"3M" 转为 "90D"，"30T" 转为 "30min"。
LABEL_BUFFER_DELTA = pd.Timedelta(normalize_label_buffer(LABEL_BUFFER))
DECLARED = set(SETUP["universe"]["symbols"])
BREADTH_FLOOR = 2 * max(SETUP["backtest"]["sweep"]["top_k_grid"][PRIMARY_LABEL])
BAR_HOURS = int(SETUP["decision"]["cadence"].split("_")[0])
HORIZONS = sorted(
    int(re.search(r"(\d+)h$", name).group(1))
    for name in (PRIMARY_LABEL, *SETUP["labels"]["variants"])
    if name.startswith("fwd_ret")
)
MAKER_RT, TAKER_RT = (2 * SETUP["costs"]["fee_schedule"][k] for k in ("maker_bps", "taker_bps"))
MAJORS = set(SETUP["features"]["majors"])
PREMIUM = "premium_index_close"
AVAILABLE = pl.col("timestamp") + pl.duration(hours=BAR_HOURS)  # K 线收盘时，其数据才完整可知
ACF_LAGS = 21 * 24 // BAR_HOURS  # 三周内的结算次数，即 B.4 节图中所示的跨度

# 显示文字：样本：`{START_DATE}` 至 `{END_DATE}`
print(f"Sample: {START_DATE} to {END_DATE}")
# 显示文字：开发期，下文所有计算均使用此段数据：  `{START_DATE}` 至 `{HOLDOUT_START}`
print(f"  Development period, used everywhere below:  {START_DATE} to {HOLDOUT_START}")
# 显示文字：留出集，本笔记本不读取：         `{HOLDOUT_START}` 至 `{HOLDOUT_END}`
print(f"  Holdout, not read by this notebook:         {HOLDOUT_START} to {HOLDOUT_END}")
# 显示文字：交易标的池：已声明 `{len(DECLARED)}` 份永续合约
print(f"Universe: {len(DECLARED)} perpetual contracts declared")
# 显示文字：每侧最多持有 `{BREADTH_FLOOR // 2}` 份合约，因此结算时至少要有 `{BREADTH_FLOOR}` 份合约报价，才能配齐多空两侧的头寸
print(
    f"  Up to {BREADTH_FLOOR // 2} held per side, so at least {BREADTH_FLOOR} must be quoting at a "
    f"settlement to fill both legs"
)
# 显示文字：决策时间：按资金费结算时间表，每 `{BAR_HOURS}` 小时一次，每天 `{24 // BAR_HOURS}` 次，在结算时点执行交易
print(
    f"Decision times: every {BAR_HOURS} hours on the funding schedule, "
    f"{24 // BAR_HOURS} a day, execution at the settlement itself"
)
# 显示文字：假定成本：挂单档往返交易 `{MAKER_RT}` 个基点，吃单档往返交易 `{TAKER_RT}` 个基点
print(
    f"Assumed cost: {MAKER_RT} bps round trip at the maker tier, {TAKER_RT} bps at the taker tier"
)
# 显示文字：预测期限：未来 `{' and '.join((f'{h} hours' for h in HORIZONS))}`；主预测期限为 `{HORIZONS[0]}` 小时，由此确定训练期与验证期之间的间隔
print(
    f"Forecast horizons: {' and '.join(f'{h} hours' for h in HORIZONS)} ahead; {HORIZONS[0]} hours "
    f"is the primary horizon and sets the gap that separates training from validation"
)

# %% [markdown]
# <a id="a-orientation"></a>
#
# ## A. 概览
#
# <a id="what-a-perpetual-future-is"></a>
#
# ### 什么是永续合约
#
# 普通期货合约有到期日。随着到期日临近，期货价格会向标的价格收敛，因为到期当天两者必须一致。*永续*合约永不到期，因此没有这种自然的收敛机制。交易所通过另一种机制促使价格收敛。每八小时，交易所就将合约价格与根据多家交易所现货市场价格编制的*指数价格*作比较，由价格偏贵的一方向另一方付款。这笔款项称为*资金费*，款项结算的时刻称为*资金费结算时点*，用于计算款项金额的动态指标称为*溢价指数*。
#
# 溢价指数可正可负。当合约交易价格高于其跟踪的指数时，溢价指数为正。使用杠杆的买家大量涌入时就会出现这种情况。合约交易价格低于指数时，溢价指数为负。资金费在合约多空双方之间划转，交易所并不留存，因此它不属于交易成本，而是持仓拥挤的一方为继续持仓而向另一方支付的款项。
#
# <a id="why-ranking-contracts-is-a-strategy-at-all"></a>
#
# ### 为什么按合约排名可以构成交易策略
#
# 该策略不收取这笔资金费。它将溢价视为交易拥挤程度的指标：如果多头为维持头寸支付高额资金费，说明有大量借入资金押注这份合约。策略押注的是价格接下来的走势，而非资金费本身。每八小时，它按溢价对可交易合约排序，买入排名一端的合约，卖出另一端的合约，持有至下一次结算。排名是否含有预测信息，将从第 7 章开始讨论。本笔记本要问的是，数据能否支撑这样的尝试。
#
# 这类策略对广度的要求高于对深度的要求。六份合约无论如何也选不出十份，因此，与单份合约的报价质量相比，更重要的是能否有足够多的合约同时报价。
#
# <a id="the-three-questions-this-notebook-asks"></a>
#
# ### 本笔记本要回答的三个问题
#
# 1. **策略交易时，标的池里有足够的合约吗？** 策略在每次结算时调整头寸，因此每个结算时点都要有足够多的合约报价，才能配齐组合多空两侧的头寸。
# 2. **典型的价格变动幅度是否超过捕捉这段变动所需的手续费？** 每次往返交易都要向交易所支付两次手续费，各合约的手续费占价格的比例相同。
# 3. **是否有足够多的独立历史观测值来可靠地评估策略？** 在不动用留出集的前提下，数据要足以多次划分训练期和验证期。如果相邻观测值相似，数据行数就不等于独立观测值的数量。

# %% [markdown]
# <a id="b-universe-and-cost-feasibility"></a>
#
# ## B. 交易标的池与成本的可行性
#
# <a id="b1-load-and-verify-the-declared-universe"></a>
#
# ### B.1 加载并核验已声明的交易标的池
#
# 加载器按资金费结算周期聚合原始小时 K 线，因此每一行对应一份合约在一次结算时的 K 线，标记的是该 K 线的开盘时间戳。在这里将时间戳一次性调整为数据实际可用的时点，此后隔离留出集、划分各折和确定预测期限都使用这一时间戳。这是一个非平衡面板。

# %%
bars = load_crypto_perps(
    frequency=f"{BAR_HOURS}h", start_date=START_DATE, end_date=END_DATE, max_symbols=MAX_SYMBOLS
)
bars = bars.with_columns(AVAILABLE).sort(["symbol", "timestamp"])
research = bars.filter(pl.col("timestamp") < HOLDOUT_TS)

loaded = set(research["symbol"].unique().to_list())
assert not loaded - DECLARED, f"in the data, undeclared in setup.yaml: {sorted(loaded - DECLARED)}"
# 显示文字：实际载入 `{len(loaded)}` 份合约，共声明 `{len(DECLARED)}` 份；资金费周期 K 线共 `{len(research):,}` 根，时间从 `{research['timestamp'].min().date()}` 至 `{research['timestamp'].max().date()}`
print(
    f"{len(loaded)} of {len(DECLARED)} declared contracts, {len(research):,} funding bars, "
    f"{research['timestamp'].min().date()} to {research['timestamp'].max().date()}"
)

# %% [markdown]
# 仅列出十九个交易代码，还不足以说明这些合约的特点。下表沿用成本模型的分组方式。`costs.fee_schedule` 设有两档费率，`features.majors` 列出按较低费率结算的五份合约，其余合约均支付吃单手续费。分档依据是哪些合约的成交量最大，并非本节的测量结果；可以用成交额一列核验这一分档。
#
# 有三列描述每份合约。*首次结算*指开发窗口内最早一根资金费周期 K 线的日期。对多数合约而言，这是交易所挂牌该合约的日期，而非样本起始日。*结算覆盖率*指从该日到开发窗口结束的所有八小时时段中，有 K 线记录的时段所占的比例。该值小于一，说明合约历史记录有缺口，B.3 节需要处理的正是这些缺口。*溢价中位数*是策略排序指标的中位数，以合约所跟踪指数的基点数表示，既能看出溢价通常是正是负，也能看出合约间的差异有多大。

# %%
LAST_SETTLEMENT = research["timestamp"].max()
slots_since_listing = (
    (pl.lit(LAST_SETTLEMENT) - pl.col("listed")).dt.total_hours() // BAR_HOURS
) + 1
roster = (
    research.with_columns(turnover=pl.col("close") * pl.col("volume"))
    .group_by("symbol")
    .agg(
        pl.col("timestamp").min().alias("listed"),
        pl.len().alias("settlements"),
        pl.col(PREMIUM).median().mul(1e4).alias("median_premium"),
        pl.col("turnover").median().alias("median_turnover"),
    )
    .with_columns(
        pl.when(pl.col("symbol").is_in(MAJORS))
        .then(pl.lit("maker"))
        .otherwise(pl.lit("taker"))
        .alias("fee_tier"),
        (pl.col("settlements") / slots_since_listing).alias("settled_share"),
    )
    .select(
        "fee_tier",
        "symbol",
        pl.col("listed").dt.date().alias("first_settlement"),
        "settlements",
        pl.col("settled_share").round(3),
        pl.col("median_premium").round(1).alias("median_premium_bps"),
        (pl.col("median_turnover") / 1e6).round(1).alias("median_turnover_musd"),
    )
    .sort(["fee_tier", "first_settlement", "symbol"])
)
with pl.Config(tbl_rows=roster.height, tbl_cols=roster.width, tbl_width_chars=200):
    display(roster)

# %% [markdown]
# <a id="b2-breadth-at-every-funding-timestamp"></a>
#
# ### B.2 各资金费结算时点的标的池广度
#
# 只统计整个样本共有多少份合约，会掩盖这类策略必须回答的问题：*在策略必须作出选择的那一刻*，有多少份合约同时报价？参考线表示 `backtest.sweep.top_k_grid` 中最大规模选项所需的合约数：每侧十个头寸，因此需要二十份合约同时报价。当广度低于这条线时，策略无法按声明的规模配齐头寸，只能减少持有的合约数，或从参数网格中去掉该选项。

# %%
breadth = research.group_by("timestamp").agg(n=pl.col("symbol").n_unique()).sort("timestamp")

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.plot(breadth["timestamp"], breadth["n"], color=COLORS["blue"], lw=1.0)
# 显示文字：最大组合所需的合约数
ax.axhline(
    BREADTH_FLOOR, color=COLORS["copper"], ls="--", lw=1.5, label="contracts the largest book needs"
)
ax.set_ylim(0, BREADTH_FLOOR + 2)
ax.set_yticks(range(0, BREADTH_FLOOR + 3, 5))
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
# 显示文字：资金费结算时点有报价的合约数
ax.set_ylabel("Contracts quoting at the funding timestamp")
ax.legend(frameon=False, fontsize=8, loc="lower right")
# 显示文字：标的池从未达到策略最大持仓组合所需的合约数
# 显示文字：各结算时点有已结算资金费周期 K 线的永续合约数，与每侧持有 10 份合约的组合所需的 20 份对比
add_message_title(
    ax,
    "The universe never fills the largest book the strategy may hold",
    subtitle="Perpetuals with a settled funding bar at each timestamp, against the 20 a top-10 book needs",
)
# 显示文字：阶梯线表示各资金费结算时点有报价的永续合约数。数量从 2020 年初的 2 份增至春季的 7 份，再增至当年年底的 16 份。除 2022 年初两次短暂降至 12 份外，2021 年和 2022 年一直保持在 16 份，随后在 2023 年升至 19 份。每侧持有 10 份合约的组合共需 20 份，图中以虚线标示。整个窗口内，阶梯线始终未触及这条虚线。
show_with_alt(
    fig,
    "Step line of the number of perpetuals quoting at each funding timestamp, rising from 2 at "
    "the start of 2020 to 7 by the spring, then to 16 by the end of that year. It holds at 16 "
    "through 2021 and 2022, apart from two narrow drops to 12 in early 2022, and steps up again "
    "to 19 during 2023. A dashed line at 20, the contracts a top-10 book needs on both sides, "
    "runs above the series for the whole window and is never reached.",
)

# %% [markdown]
# <a id="b3-what-a-move-is-worth-against-the-fee"></a>
#
# ### B.3 价格变动幅度与手续费的比较
#
# `setup.yaml::costs.fee_schedule` 对每笔交易按两档固定费率收费，并未逐份合约计入价差。因此，这里的成本采用交易所公布的费率，无需从数据中估算。我们要问的是：对于构建标签所用的每个预测期限，有多大比例的价格变动幅度超过这项费用？
#
# 下图是一条*超越概率曲线*：横轴上的每个变动幅度，都对应着幅度至少达到该值的价格变动所占的比例。从横轴上的往返手续费位置向上读，就能得到幅度足以覆盖自身交易费用的价格变动占比。这里取的是变动的绝对值，因此衡量的是价格变动了多少，并不能说明策略可以捕捉其中多少。后者属于预测问题，从第 7 章开始讨论。
#
# 构建曲线时有两个细节很重要。本案例没有设置准入规则，`setup.yaml` 中的合约清单是固定的，因此统计总体包括面板中的每一条结算记录，无需筛选子集。此外，只有当终点 K 线与起点恰好相隔一个预测期限时，才计入这次变动。B.1 节的表格显示，部分合约的历史记录存在缺口，因此按时间戳而非行号匹配终点，以免把跨越三天缺口的价格变动计入八小时变动的分布。

# %%
moves = bars
for h in HORIZONS:
    endpoint = pl.col("timestamp") + pl.duration(hours=h)
    ahead = pl.col("close").shift(-h // BAR_HOURS).over("symbol")
    on_grid = pl.col("timestamp").shift(-h // BAR_HOURS).over("symbol") == endpoint
    known = endpoint < HOLDOUT_TS
    moves = moves.with_columns(
        pl.when(on_grid & known).then((ahead / pl.col("close") - 1).abs() * 1e4).alias(f"h{h}")
    )

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
for h, color in zip(HORIZONS, (COLORS["blue"], COLORS["amber"]), strict=True):
    magnitude, fraction = exceedance_curve(moves[f"h{h}"].drop_nulls().to_numpy())
    # 显示文字：`{h}` 小时价格变动幅度
    ax.plot(magnitude, fraction, color=color, lw=1.6, label=f"{h}-hour move")
# 显示文字：挂单往返手续费
ax.axvline(MAKER_RT, color=COLORS["neutral"], ls=":", lw=1.5, label="maker round trip")
# 显示文字：吃单往返手续费
ax.axvline(TAKER_RT, color=COLORS["copper"], ls="--", lw=1.5, label="taker round trip")
ax.set_xscale("log")
ax.set_xlim(left=1)
# 显示文字：绝对变动幅度（基点，对数刻度）
ax.set_xlabel("Absolute move (bps, log scale)")
# 显示文字：变动幅度至少达到该值的比例
ax.set_ylabel("Fraction of moves at least this large")
ax.legend(frameon=False, fontsize=8, loc="lower left")
# 显示文字：两个预测期限内的价格变动幅度通常都超过往返手续费
# 显示文字：永续合约收益率绝对值的超越概率，与设定的挂单和吃单往返手续费对照
add_message_title(
    ax,
    "Moves at both horizons clear the round trip that captures them",
    subtitle="Exceedance of absolute perpetual returns against the declared maker and taker round trips",
)
# 显示文字：两条超越概率曲线的横轴以对数刻度表示变动幅度，从 1 个基点延伸到 10,000 个基点以上。在约 10 个基点以内，两条曲线都基本保持在 1.0，进入数百个基点的范围后逐渐下降，到约 2,000 个基点时降至零。无论变动幅度多大，24 小时曲线都高于 8 小时曲线，说明在每个阈值上，较长期限内变动幅度达到或超过阈值的比例都更高。标示 4 个基点挂单往返手续费的点线和标示 8 个基点吃单往返手续费的虚线都落在左侧的平坦区段，在这里，几乎每次价格变动的幅度都超过捕捉该变动所需的手续费。
show_with_alt(
    fig,
    "Two exceedance curves on a logarithmic move axis running from 1 bp to beyond 10,000 bps. "
    "Both sit at essentially 1.0 out to about 10 bps, fall away through the hundreds, and reach "
    "zero by roughly 2,000 bps. The 24-hour curve lies above the 8-hour one at every size, so a "
    "longer horizon carries more mass at every threshold. A dotted line at the 4 bp maker round "
    "trip and a dashed line at the 8 bp taker round trip both fall inside the flat left-hand "
    "stretch, where almost every move is larger than the fee charged to capture it.",
)

# %% [markdown]
# <a id="b4-how-long-the-premium-describes-the-contract"></a>
#
# ### B.4 溢价能在多长时间内反映同一份合约的状况
#
# 只有当一次结算时的溢价信息在下一次结算时仍能反映同一份合约的状况，每八小时重新排名才值得为此交易。回答这个问题的统计量是*自相关*，即一个序列与其自身滞后固定步数所得序列之间的相关性，这个步数称为滞后阶数。滞后 1 期时，考察的是当前持仓成本高的合约在上一次结算时持仓成本是否也高；滞后 21 期时，考察的是一周前的持仓成本是否也高。
#
# 计算方法中的两个选择会影响答案。首先，*在每份合约内部*计算自相关，然后取平均值。如果把所有合约拼成一个序列再计算相关性，主要衡量到的会是一份合约的历史结束、下一份合约的历史开始时的衔接情况。其次，每份合约只取最长的一段连续结算记录，因为辅助函数按行数计算滞后阶数：如果中间有数据缺口，第 1 行和第 2 行就不再相隔八小时。阴影带表示各合约之间的差异大小，水平条带则表示在当前样本量下，相关系数与零无显著差异的范围。

# %%
gap = pl.col("timestamp").diff().over("symbol").ne(pl.duration(hours=BAR_HOURS)).fill_null(True)
unbroken = (
    research.with_columns(gap.cum_sum().over("symbol").alias("run"))
    .with_columns(pl.len().over("symbol", "run").alias("run_len"))
    .filter(pl.col("run_len") == pl.col("run_len").max().over("symbol"))
)
# 按定义，序列与其自身的相关系数为 1，画出这根柱子会使其余各柱在图上显得过矮
acf = panel_acf(unbroken, entity_col="symbol", value_col=PREMIUM, max_lags=ACF_LAGS)
drawn = acf.filter(pl.col("lag") > 0)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
# 显示文字：无预测信息时的预期范围
ax.axhspan(
    -acf["band"][0],
    acf["band"][0],
    color=COLORS["copper"],
    alpha=0.35,
    zorder=0,
    label="range expected from no information",
)
# 显示文字：各合约的第 10 至第 90 百分位数
ax.fill_between(
    drawn["lag"],
    drawn["acf_p10"],
    drawn["acf_p90"],
    color=COLORS["blue"],
    alpha=0.15,
    label="10th to 90th percentile across contracts",
)
ax.bar(drawn["lag"], drawn["acf"], color=COLORS["blue"], width=0.7)
# 显示文字：两次观测相隔的结算期数
ax.set_xlabel("Settlements between the two readings")
# 显示文字：合约溢价与其自身历史值的相关系数
ax.set_ylabel("Correlation with the contract's own past")
ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.18))
# 显示文字：溢价的持续时间超过所有已设定的标签期限
# 显示文字：各合约内部自相关系数的均值，阴影表示各合约的第 10-90 百分位区间
add_message_title(
    ax,
    "Premium persistence outlasts every horizon the labels declare",
    subtitle="Mean within-contract autocorrelation, shaded 10th-90th percentile across contracts",
)
# 显示文字：柱形图展示溢价指数的合约内自相关系数均值如何随滞后期变化，滞后期从一个结算周期到六十三个结算周期。第一根柱约为 0.48，接下来几根降至约 0.40，此后缓慢衰减，到图中最长的滞后期时约为 0.22。阴影带表示各合约的第 10 至第 90 百分位区间，其上沿从约 0.68 降至约 0.42，区间始终较宽。零附近的窄条带标出了无预测信息时的预期范围，每根柱子都远高于它，因此溢价的持续时间既超过 8 小时的标签期限，也超过 24 小时的标签期限。
show_with_alt(
    fig,
    "Bars of the mean within-contract autocorrelation of the premium index against lag, from one "
    "settlement to sixty-three. The first bar is about 0.48, the next few fall to about 0.40, and "
    "the decay is slow from there to roughly 0.22 at the longest lag drawn. A shaded band for the "
    "10th to 90th percentile across contracts runs from about 0.68 down to about 0.42 at its "
    "upper edge and is wide throughout. A narrow strip around zero marks the range expected from "
    "no information, and every bar sits far above it, so persistence outlasts both the 8-hour and "
    "the 24-hour label horizon.",
)

# %% [markdown]
# 横截面组合还要求各合约在同一时点的溢价有所不同，因此先在每个结算时点计算横截面分位数，再对各分位数取日内中位数。如果先汇总不同时点的数据，就会把整体溢价水平的变化也计入分位区间。

# %%
BANDS = (("lo", 0.1), ("mid", 0.5), ("hi", 0.9))
spread = (
    research.group_by("timestamp")
    .agg(pl.col(PREMIUM).quantile(q).mul(1e4).alias(name) for name, q in BANDS)
    .group_by(pl.col("timestamp").dt.truncate("1d").alias("day"))
    .agg(pl.col(name).median() for name, _ in BANDS)
    .sort("day")
    .drop_nulls()
)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
# 显示文字：各合约的第 10 至第 90 百分位数
ax.fill_between(
    spread["day"],
    spread["lo"],
    spread["hi"],
    color=COLORS["blue"],
    alpha=0.25,
    label="10th to 90th percentile of contracts",
)
# 显示文字：合约溢价中位数
ax.plot(spread["day"], spread["mid"], color=COLORS["blue"], lw=0.8, label="median contract")
zero_line(ax)
ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.12))
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
# 显示文字：溢价指数（以所跟踪指数的基点数表示）
ax.set_ylabel("Premium index (bps of the tracked index)")
# 显示文字：溢价整体水平的变动幅度大于各合约之间的差异
# 显示文字：各资金费结算时点的横截面分位数，图中取各分位数的日内中位数
add_message_title(
    ax,
    "The premium moves as a common level more than contracts disperse",
    subtitle="Cross-sectional quantiles at each funding timestamp, shown at their daily median",
)
# 显示文字：阴影表示每个资金费结算时点各合约溢价指数的第 10 至第 90 百分位区间，穿过阴影的线表示各合约溢价的中位数，两者均按日取中位数。2020 年和 2021 年，中位数大致在负 20 至正 40 个基点之间波动，阴影带整体随中位数移动，而不是围绕它上下波动。从 2022 年起，除个别时点骤降至约负 35 个基点外，整段区间都收窄至零附近几个基点之内，到 2023 年末又转为正值。与中位数的变动幅度相比，阴影带很窄；中位数反映的整体水平正是多空组合会抵消的部分。
show_with_alt(
    fig,
    "The 10th to 90th percentile of the premium index across contracts at each funding timestamp, "
    "shaded, with the median contract drawn through it, both thinned to a daily median. Through "
    "2020 and 2021 the median swings between roughly minus 20 and plus 40 basis points and the "
    "band moves with it rather than around it. From 2022 the whole picture narrows to within a "
    "few basis points of zero, apart from isolated spikes to about minus 35, and turns positive "
    "again through late 2023. The band is narrow relative to how far the median travels, which is "
    "the level a long-short book cancels.",
)

# %% [markdown]
# <a id="b5-move-scale-against-cost"></a>
#
# ### B.5 价格变动幅度与成本之比
#
# 该比值等于主预测期限内价格变动绝对值的中位数除以吃单往返手续费。非主流合约按这一档费率付费。这个比值无法说明价格变动是否可以预测。

# %%
primary = moves[f"h{HORIZONS[0]}"].drop_nulls()
# 显示文字：往返手续费：挂单 `{MAKER_RT}` 个基点，吃单 `{TAKER_RT}` 个基点 | `{HORIZONS[0]}` 小时价格变动幅度的中位数为 `{primary.median():.0f}` 个基点，相当于吃单往返手续费的 `{primary.median() / TAKER_RT:.0f}` 倍，变动幅度超过吃单往返手续费的比例为 `{(primary > TAKER_RT).mean():.3f}`
print(
    f"Round trip {MAKER_RT} bps at maker and {TAKER_RT} bps at taker | median {HORIZONS[0]}-hour "
    f"move {primary.median():.0f} bps, ratio {primary.median() / TAKER_RT:.0f}x, share above the "
    f"taker round trip {(primary > TAKER_RT).mean():.3f}"
)

# %% [markdown] tags=["results"]
# 挂单往返手续费为 4 个基点，吃单往返手续费为 8 个基点。8 小时价格变动绝对值的中位数为 138 个基点，是吃单往返手续费的 17 倍，变动幅度超过该费用的比例为 0.963。分子是无方向的变动幅度，因此它只给出了预测所能捕捉的价格变动上限，无法说明价格是否具有可预测性。

# %% [markdown]
# <a id="c-design-decisions"></a>
#
# ## C. 设计决策
#
# <a id="c1-cadence"></a>
#
# ### C.1 决策频率
#
# `setup.yaml::decision.cadence` 规定按资金费结算周期调仓，并在结算时点执行交易。这一频率取决于信息的更新时间，无需作为超参数遍历：每个周期结算时才会产生一个新的溢价观测值，因此在两次结算之间再决策一次，就会重复读取同一个溢价值，并为此支付两次交易费用。B.4 节的结果支持至少持仓一个周期。
#
# <a id="c2-kill-conditions"></a>
#
# ### C.2 策略终止条件
#
# 以下四项条件均可检验，其中任何一项成立，都需要重新设计策略。每项都在能取得相应证据的环节检验：毛收益被手续费完全抵消，在第 16 章检验；溢价到下一次资金费结算时已失去预测能力，在第 7 章用信息系数检验；交易所更改资金费的计算公式、上限或结算间隔，导致训练数据的分布所描述的产品已不复存在；横截面等权组合的夏普比率更高，在第 17 章检验。
#
# <a id="c3-mapping-class"></a>
#
# ### C.3 映射类型
#
# `setup.yaml::mapping.class` 按溢价对合约排序，同时持有多头和空头头寸。永续合约允许双向建仓，多空两侧相互抵消了共同的溢价水平，而 B.4 节表明，共同水平的变化占溢价变动的大部分。仓位配置采用等权或风险平价：第 16 章固定采用等权，第 17 章遍历其余配置。

# %% [markdown]
# <a id="d-walk-forward-structure"></a>
#
# ## D. 前向滚动验证结构
#
# <a id="d1-effective-sample-size"></a>
#
# ### D.1 有效样本量
#
# 评估所依赖的是独立观测值的数量，不能直接用数据行数衡量。对 B.4 节平均自相关曲线的初始正序列求和，可得到积分自相关时间，即一个独立的溢价观测值相当于多少个资金费周期。这个量针对的是单份合约自身的溢价序列，并不衡量组合跨合约作出的决策。这里的序列始终没有变为负值，因此下文给出的独立观测值数量是上限。

# %%
curve = acf["acf"].to_numpy()
pairs = curve[1::2][: len(curve[2::2])] + curve[2::2]
turns = np.flatnonzero(pairs <= 0)
tau = 1 + 2 * pairs[: turns[0] if turns.size else len(pairs)].sum()
raw_periods = SETUP["evaluation"]["periods_per_year"] * 24 // BAR_HOURS
# 显示文字：资金费结算时点数 `{len(breadth):,}` | 每个时点的合约数 `{breadth['n'].mean():.1f}` | 积分自相关时间为 `{tau:.0f}` 个资金费周期，因此每份合约每年在 `{raw_periods:,}` 次结算中最多有 `{raw_periods / tau:.0f}` 个独立溢价观测值
print(
    f"Funding timestamps {len(breadth):,} | contracts per timestamp {breadth['n'].mean():.1f} | "
    f"integrated autocorrelation {tau:.0f} funding periods, so at most {raw_periods / tau:.0f} "
    f"independent premium observations per contract a year against {raw_periods:,} settlements"
)

# %% [markdown]
# <a id="d2-fold-demonstration"></a>
#
# ### D.2 滚动划分示例
#
# 前向滚动划分将开发期切成连续的区段：先用*训练*窗口拟合模型，再用*验证*窗口为模型评分，随后将这一对窗口一起向前滚动，形成下一折。两个窗口之间留有一段*剔除间隔*，其中的数据既不用于训练，也不用于验证。之所以需要这段间隔，是因为标签描述的是未来：训练期最后一个时点对应的目标值，要过几个小时才能确定。如果不留间隔，这一时刻就会落入验证期，验证评分也就有一部分来自模型拟合时用过的数据。
#
# `generate_cv_splits` 根据 `setup.yaml::evaluation` 中的窗口宽度确定边界，并根据标签缓冲期确定间隔。图中直接绘制它返回的边界，无需重新计算，因此图示与实际划分的各折完全一致。
#
# 划分器接收包含留出集在内的完整样本，再自行按 `evaluation.holdout_start` 指定的边界隔离留出集。此后的各个阶段也都采用相同做法。如果先裁剪数据，大多数折的首个训练结算时点就会发生偏移，图中显示的训练窗口也就不是实际流程用于训练的窗口。划分器按时间顺序为各折编号，因此第 0 折最早，编号最大的折在留出集开始前结束。图中从最早的一折开始绘制，并标出各自的编号，所以日期越晚，编号越大；后续各阶段输出的编号也都相同。
#
# 图中所示的间隔取自主标签的缓冲期 `labels.buffer`。已声明的变体中，`fwd_ret_24h` 的期限最长，要到三次结算后才能确定标签值，因此在 `labels.variant_buffers` 中单独设有更宽的缓冲期。图中展示的是主标签的间隔，为该变体划分的折则按比例扩大间隔。

# %%
splits = generate_cv_splits(
    bars.select("timestamp"),
    case_study_id=CASE_STUDY_ID,
    label_buffer=LABEL_BUFFER,
    date_col="timestamp",
)
last_val = max(split["val_end"] for split in splits)
assert len(splits) == SETUP["evaluation"]["n_splits"], "fold count differs from setup.yaml"
holdout_opens = pd.Timestamp(HOLDOUT_START, tz="UTC")
assert last_val + LABEL_BUFFER_DELTA < holdout_opens, "a fold's last label reaches the holdout"
BUFFER_SLOTS = int(LABEL_BUFFER_DELTA / pd.Timedelta(hours=BAR_HOURS))
purged = {
    int((s["val_start"] - s["train_end"]) / pd.Timedelta(hours=BAR_HOURS)) - 1 for s in splits
}
assert purged == {BUFFER_SLOTS}, (
    f"{sorted(purged)} settlements purged, not the {BUFFER_SLOTS} the {LABEL_BUFFER} buffer needs"
)
widths = {
    ((s["train_end"] - s["train_start"]).days, (s["val_end"] - s["val_start"]).days) for s in splits
}
assert len(widths) == 1, f"folds differ in width: {sorted(widths)}"
train_days, val_days = widths.pop()
# 显示文字：共 `{len(splits)}` 折 | 每折训练 `{train_days}` 天，验证 `{val_days}` 天 | 两者之间剔除 `{purged.pop()}` 个结算时点，与 `{LABEL_BUFFER}` 的标签缓冲期一致
print(
    f"{len(splits)} folds | training {train_days} days and validating {val_days} days each | "
    f"{purged.pop()} settlement purged between them, matching the {LABEL_BUFFER} label buffer"
)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
fold_timeline(ax, splits, holdout=(HOLDOUT_START, HOLDOUT_END))
# 显示文字：各折向前滚动，均在留出集开始前结束
# 显示文字：边界直接采用 generate_cv_splits 的返回结果；剔除间隔仅有一个结算周期，在图中窄到无法分辨
add_message_title(
    ax,
    "Folds roll forward and stop short of the holdout",
    subtitle="Boundaries as generate_cv_splits returned them; the one-settlement purge is too narrow to see",
)
# 显示文字：两条水平条沿日期轴展示两个折。折 1 的训练期从 2020 年初到 2021 年底，验证期为 2022 年全年。折 0 的训练期从 2021 年初到 2022 年底，验证期为 2023 年全年。训练窗口和验证窗口一起向前滚动一年，时间较晚的折在图上的位置较高，编号却较小。阴影标出的留出集覆盖 2024 年和 2025 年，两个验证窗口都未延伸到留出集。每个训练窗口与随后的验证窗口之间都剔除了一个结算期，图例标出了这一间隔，但在当前比例尺下，间隔太窄，无法分辨。
show_with_alt(
    fig,
    "Two horizontal fold bars against a date axis. Fold 1 trains from the start of 2020 to the "
    "end of 2021 and validates through 2022; fold 0 trains from the start of 2021 to the end of "
    "2022 and validates through 2023, so the pair slides forward by one year and the later fold "
    "carries the higher position on the axis while holding the lower number. A shaded holdout "
    "block covers 2024 and 2025 and neither validation window reaches it. The one-settlement "
    "purge gap between each training and validation window is present in the legend and too "
    "narrow to resolve at this scale.",
)

# %% [markdown]
# <a id="e-derived-artifacts"></a>
#
# ## E. 派生文件
#
# 本笔记本不写入任何文件。`setup.yaml::universe.symbols` 固定了合约清单，数据加载器也不会载入合约上市前的记录，
# 因此后续笔记本无需按资格表筛选合约。面板本身就只包含
# 当时可以交易的合约记录。

# %% [markdown]
# <a id="f-findings-vs-setupyaml"></a>
#
# ## F. 分析结果与 `setup.yaml` 对照
#
# 下表逐项列出已声明的设置、本笔记本中作为设置依据的证据，以及
# 读者使用自己的数据时应在什么情况下调整这些设置。
#
# | 设置项 | 证据 | 调整条件 |
# |---|---|---|
# | `universe.symbols`, `backtest.sweep.top_k_grid` | B.2 将有报价的合约数与多空两侧各持有 10 个合约所需的数量作比较 | 有报价的合约数少于组合所需数量；本例中，每个结算时点都无法满足每侧持有 10 个合约的配置 |
# | `decision.cadence` | B.3 的超越比例，B.4 的溢价持续性 | 价格变动幅度不再超过往返交易费用，或溢价在一个资金费结算期内便已衰减 |
# | `costs.fee_schedule` | B.3 中声明的两档往返交易费用 | 交易所调整某档费率，或某个合约改用另一档费率 |
# | `evaluation.n_splits` | D.1 的独立观测数，D.2 的分折边界 | 开发窗口不再能容纳这些折 |

# %%
# 显示文字：universe.n_assets `{SETUP['universe']['n_assets']}`，有报价的合约数从 `{breadth['n'].min()}` 到 `{breadth['n'].max()}`，低于下限 `{BREADTH_FLOOR}` 的时间戳有 `{breadth.filter(pl.col('n') < BREADTH_FLOOR).height:,}` 个，共 `{len(breadth):,}` 个时间戳
# decision.cadence `{SETUP['decision']['cadence']}` | labels.primary `{PRIMARY_LABEL}`
# evaluation.n_splits `{SETUP['evaluation']['n_splits']}`，实际生成 `{len(splits)}` 折，最后一个验证期结束于 `{last_val.date()}`，留出集未使用
print(
    f"universe.n_assets {SETUP['universe']['n_assets']}, breadth {breadth['n'].min()} to "
    f"{breadth['n'].max()}, under the floor of {BREADTH_FLOOR} on "
    f"{breadth.filter(pl.col('n') < BREADTH_FLOOR).height:,} of {len(breadth):,} timestamps\n"
    f"decision.cadence {SETUP['decision']['cadence']} | labels.primary {PRIMARY_LABEL}\n"
    f"evaluation.n_splits {SETUP['evaluation']['n_splits']}, generated {len(splits)}, last "
    f"validation ends {last_val.date()}, holdout untouched"
)

# %% [markdown] tags=["results"]
# 声明的合约池包含 19 个合约。各资金费结算时点有报价的合约数从 2 到 19 不等，
# 所有 4,382 个时点都未达到所设最大组合需要的 20 个。因此，在整个开发窗口内，
# 每侧持有 10 个合约的网格配置从未能同时配足多空两侧。共生成两折，
# 最后一个验证期结束于 2023-12-31。积分自相关时间为 37 个资金费结算期，
# 因此每个合约每年的 1,095 次结算至多相当于 30 个独立的溢价观测值。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **在策略允许交易的每个时点，统计面板中有报价的合约数。** 合约从各自的上市日开始进入面板，
#    因此有报价的合约数随时间而变。在每个交易时点，这一数量都必须足以构建策略所需的组合，
#    仅平均数量达标还不够。
# 2. **计算面板自相关时，在每个实体内部使用连续无缺口的区段。** 把合约序列首尾拼接会把两个合约交界处的变化计入结果，
#    按行数计算滞后期则会跨过数据缺口。
# 3. **判断样本量是否可信之前，先把持续性换算成独立观测数**。如果初始正值序列超出了图中展示的滞后范围，
#    就把这个观测数视为上限。
# 4. **区分共同水平与横截面离散程度。** 多空两侧抵消共同水平后，排序反映的是剩下的合约间差异，
#    而在本例中，共同水平的变动占比更大。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 合约清单固定不变，制定时已经知道哪些永续合约一直挂牌交易，因此存在选择偏差和退市偏差，
#   最早几折的横截面也窄得多。
# - 此处的成本仅包括交易所公布的手续费。估算滑点和入场买卖价差需要知道交易的名义金额，这两项在成本分析阶段计入。
#   资金费本身不计入成本。策略持仓是为了获取价格变动带来的收益，而非收取多空双方之间划转的资金费，
#   因此标签和登记在册的回测都只衡量扣除手续费后的价格变动，
#   溢价则用作特征。第 13 章在登记系统之外对选定配置再做一次回测，
#   加入官方资金费结算数据，单独展示这些资金划转
#   原本会带来多少收益或支出。
#
# **下一步**：基于这个开发窗口，按已声明的预测期限构建标签。
