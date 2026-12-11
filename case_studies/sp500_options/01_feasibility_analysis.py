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
# <a id="sp-500-options-feasibility-analysis"></a>
#
# # 标普 500 股票期权：可行性分析
#
# 构建交易策略前，先要问现有数据究竟能否支撑它。本笔记本仅检验可行性，不拟合模型，也不生成预测。
#
# `config/setup.yaml` 描述了待检验的策略。它每周在数百只标普 500 成份股上卖出期权组合，在每次收盘时对冲组合对股价的敞口，直到约一个月后期权到期。该文件指定可交易股票、每周的操作日、交易成本假设，以及历史数据中用于策略开发和测试的各个区段。本笔记本用数据逐项核对并报告结果。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本笔记本后，你将能：
#
# - 把行权价和到期日相同的看涨与看跌期权配成一个持仓，从每份合约每天只提供一次收盘报价的期权链中读出组合价格。
# - 按仓位赚取收益的基数表示交易成本，即占期权权利金的比例，并解释为何换用股价作分母，同一成本会得出不同的股票排序。
# - 在策略的每个交易日，统计有目标期限期权的股票数量，与需要填满的持仓数比较。
# - 从一张图读出价格变动超过交易成本的比例。
# - 分股票计算相关系数，测量隐含波动率与已实现波动率之差能持续多久，避免把数百只股票堆成一条序列。
# - 在期权到期才能确定持仓结果的情况下，检查现有历史能否容纳前向滚动划分，并使测试期数据保持封存。
#
# <a id="book-reference"></a>
#
# ## 对应书中章节
#
# 第 6 章，第 6.2–6.6 节。本笔记本读取每日跨式组合面板、构造面板的期权链、每日股价、每日隐含波动率汇总和 `config/setup.yaml`，不写出文件。
#
# <a id="prerequisites"></a>
#
# ## 先修要求
#
# 所需概念均在下文定义。读者即使没有期权交易经验，也能在相关术语首次出现时，找到对合约、权利金、隐含波动率及对冲的说明。

# %%
# 中文说明
# 标普 500 股票期权案例研究——可行性分析。
"""S&P 500 Options Case Study - Feasibility Analysis."""

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import yaml
from IPython.display import display
from ml4t.diagnostic.splitters.calendar import TradingCalendar

from case_studies.sp500_options._straddle_moves import straddle_premium_moves
from case_studies.sp500_options._underlying_returns import reconcile_underlying_log_returns
from case_studies.utils.feasibility import exceedance_curve, fold_timeline, panel_acf
from case_studies.utils.warning_policy import apply_notebook_warning_policy
from data import (
    load_sp500_daily_bars,
    load_sp500_options_straddles,
    load_sp500_options_straddles_raw,
    load_sp500_options_surface,
)
from utils.artifact_specs import resolve_label_buffer_unit
from utils.cv_splits import generate_cv_splits
from utils.paths import get_case_study_dir
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

apply_notebook_warning_policy()

# %% tags=["parameters"]
CASE_STUDY_ID = "sp500_options"
START_DATE = "2017-01-01"
END_DATE = "2021-12-31"

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 策略的全部假设均在 `config/setup.yaml` 中声明。本笔记本直接读取这些值，避免两处分别维护造成分歧。以下四组设置各自决定后文检验的一项问题。
#
# **历史样本如何划分。** 样本从 2017 年初覆盖至 2021 年底。最后一年是*留出期*：在设计策略时不查看这段历史，等到最终评估时，才不会只是在同一批数据上重演已经调好的选择。笔记本中的所有计算均使用此前的开发期；`holdout_start` 指定两者的分界。
#
# **策略交易什么。** 股票名单随日期变化。只要某只标普 500 成份股当天有 A 节所述且符合 `features.target_dte` 目标期限的期权组合报价，就可纳入。策略仅对交易成本最低的五分之一排序，该比例由 `backtest.sweep.htm_cost_cascade.liquid_quantile` 指定；选排名靠前者持仓，最多 `top_k` 只。因此，要配满组合，每个交易日有报价的股票数应达到 `top_k` 的五倍。B.2 节会实际清点。
#
# **假设一笔交易有多少成本。** 以能够卖出组合的价格与能够买回组合的价格之差衡量。`costs.components.option_spread` 将这项价差表示为权利金的比例，与股票成本模型的单位不同。由于一直持有至期权到期，无需买回，只付一次跨价成本。`htm_cost_cascade.cost_fractions` 扫描交易者实际承担这一次成本的不同比例。B.3 节测量价差，B.5 节将它与价格变动幅度比较。
#
# **预测什么。** `labels.primary` 指定从建仓日到期权到期日之间的持仓收益。每周开仓，新仓开始时，前一笔尚未结束。下面的设置给出每周开仓之间的步长与设计假设的持有期。由于结果到期才确定，前向滚动划分需用 `labels.buffer` 留出隔离区间，D 节会读取这一设置。

# %%
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
SETUP = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())

HOLDOUT_START = str(SETUP["evaluation"]["holdout_start"])
HOLDOUT_END = str(SETUP["evaluation"]["holdout_end"])
PRIMARY_LABEL = SETUP["labels"]["primary"]
LABEL_BUFFER = SETUP["labels"]["buffer"]
BUFFER_DAYS = int(LABEL_BUFFER.rstrip("D"))
# 缓冲期按什么单位计数？`ret_to_expiry` 在自身合约到期时才能确定，遵循自然日历。`setup.yaml` 在 `labels.buffer_unit` 中声明该单位；其他案例的标签均按交易日排列，使用默认值 `sessions`。仅靠时长的写法无法区分，下文不自行推断单位。
BUFFER_UNIT = resolve_label_buffer_unit(CASE_STUDY_ID, PRIMARY_LABEL, SETUP)
BUFFER_NOUN = "sessions" if BUFFER_UNIT == "sessions" else "calendar days"
CASCADE = SETUP["backtest"]["sweep"]["htm_cost_cascade"]
TOP_K = max(SETUP["backtest"]["sweep"]["top_k_grid"][PRIMARY_LABEL])
BREADTH_FLOOR = int(np.ceil(TOP_K / CASCADE["liquid_quantile"]))
# 最低成本档假设交易者只付报价半价差的这一比例。持有至到期只跨价一次，因此费用等于完整往返价差的一半乘以该比例。
ENTRY_COST_SHARE = min(CASCADE["cost_fractions"]) / 2
TARGET_DTE = SETUP["features"]["target_dte"]
VRP_WINDOW = SETUP["features"]["windows"]["vrp_reference"]
HORIZONS = sorted(
    {SETUP["labels"]["rebalance_step"][PRIMARY_LABEL], SETUP["decision"]["holding_period_days"]}
)
SESSIONS = TradingCalendar(SETUP["evaluation"]["calendar"]).trading_days_between(
    START_DATE, HOLDOUT_START
)

# 显示文字：样本：`{START_DATE}` 至 `{END_DATE}`
print(f"Sample: {START_DATE} to {END_DATE}")
# 显示文字：以下各项使用的开发期：`{START_DATE}` 至 `{HOLDOUT_START}`
print(f"  Development period, used everywhere below:  {START_DATE} to {HOLDOUT_START}")
# 显示文字：本笔记本未读取的留出期：`{HOLDOUT_START}` 至 `{HOLDOUT_END}`
print(f"  Holdout, not read by this notebook:         {HOLDOUT_START} to {HOLDOUT_END}")
# 显示文字：股票池：当天有 `{TARGET_DTE}` 天期期权组合报价的所有标普 500 成份股
print(f"Universe: every S&P 500 constituent quoting a {TARGET_DTE}-day option combination that day")
# 显示文字：仅对当日成本最低的 `{CASCADE['liquid_quantile']:.0%}` 排序，持有 `{TOP_K}` 个仓位，因此至少要有 `{BREADTH_FLOOR}` 只股票报价才能配满
print(
    f"  Ranked inside the cheapest {CASCADE['liquid_quantile']:.0%} of a date, {TOP_K} positions "
    f"held, so at least {BREADTH_FLOOR} must be quoting for that book to be filled"
)
# 显示文字：假设每次跨价成本为权利金的 `{SETUP['costs']['components']['option_spread']['estimate_pct_of_premium'][0]}`% 至 `{SETUP['costs']['components']['option_spread']['estimate_pct_of_premium'][-1]}`%；分档检验依次计入其中的 `{', '.join((f'{f:.0%}' for f in CASCADE['cost_fractions']))}`
print(
    f"Assumed cost: {SETUP['costs']['components']['option_spread']['estimate_pct_of_premium'][0]} "
    f"to {SETUP['costs']['components']['option_spread']['estimate_pct_of_premium'][-1]} percent of "
    f"the premium per crossing, of which the cascade charges "
    f"{', '.join(f'{f:.0%}' for f in CASCADE['cost_fractions'])} in turn"
)
# 显示文字：预测目标为 `{PRIMARY_LABEL}`，即从建仓到到期的收益；每 `{SETUP['labels']['rebalance_step'][PRIMARY_LABEL]}` 个交易日开一批仓，假设持有期为 `{SETUP['decision']['holding_period_days']}`
print(
    f"Prediction: {PRIMARY_LABEL}, the return from entry to expiration; positions opened every "
    f"{SETUP['labels']['rebalance_step'][PRIMARY_LABEL]} sessions and assumed held for "
    f"{SETUP['decision']['holding_period_days']}"
)
# 显示文字：按照 `{SETUP['evaluation']['calendar']}` 日历做 `{SETUP['evaluation']['n_splits']}` 折前向滚动检验；为到期才知道的结果隔开 `{BUFFER_DAYS}` `{BUFFER_NOUN}`
print(
    f"Walk-forward: {SETUP['evaluation']['n_splits']} folds on the {SETUP['evaluation']['calendar']}"
    f" calendar, with {BUFFER_DAYS} {BUFFER_NOUN} of separation for an outcome known at expiration"
)

# %% [markdown]
# <a id="a-orientation"></a>
#
# ## A. 基本概念与待检验的问题
#
# <a id="what-a-straddle-is"></a>
#
# ### 什么是跨式组合
#
# 期权是在股票上订立的合约。**看涨期权**赋予持有人截至指定日期（**到期日**）按固定价格（**行权价**）买入股票的权利；**看跌期权**则赋予持有人按相同约定卖出股票的权利。持有人为这种权利支付的价款称为**权利金**。**跨式组合**把同一股票上、相同行权价和到期日的一份看涨期权与一份看跌期权合并视为一个仓位，组合价格等于两份权利金之和。**平值**指行权价最接近当前股价，此时跨式组合对股价涨跌方向的偏向最小。
#
# 买入平值跨式组合的人，只要到期股价远离行权价，无论大涨还是大跌都可获利；若股价收在行权价附近，则损失权利金。卖方站在相反的一侧，起初收取权利金，随后按股价偏移程度支付。这个策略就在数百只股票上同时卖出跨式组合。
#
# <a id="what-the-seller-is-paid-for"></a>
#
# ### 卖方因何获得报酬
#
# 跨式组合的价值取决于市场预计到期前股价能移动多远。交易价格隐含了一个波动幅度，统计上的表示是收益率的年化标准差，这就是**隐含波动率**。随后根据股票实际日收益按同样方法量出的波动，称为**已实现波动率**。股票市场中，前者平均而言高于后者，两者之差在本例称为**方差风险溢价**。预判这一差距正确的跨式卖方可赚取其中的差额；再按各股票自身的预期差距大小排序，就形成了横截面策略。
#
# 这个差距变成实际收入之前，有两道障碍。第一是方向。股价偏离行权价后，跨式对涨跌方向的敏感性变得不再均衡，开始像一笔持股仓位。**Delta** 用来衡量这项敞口，即股价每变动一美元，仓位价值变化多少。持有相应数量和方向的股票抵消该敞口，称为 **Delta 对冲**；`setup.yaml::hedging_protocol` 规定在每次收盘时调整。对冲的目的在于使仓位主要暴露于波动率差，而非股票方向。第二道障碍是成本，见 B.3 节。
#
# <a id="why-the-premium-is-the-denominator"></a>
#
# ### 为何用权利金作分母
#
# 持股收益相对于股价计算，交易成本常是几十或几百美元股价中的几美分。卖出跨式组合则是基于权利金获取收益，权利金仅占股价的几个百分点，而且买卖价差也是针对该权利金报价。同样几美分在这里的分量远高于直接买卖股票。因此本笔记本用权利金的比例表示所有成本；B.1 节会并列展示两种单位，便于在后文使用前看清区别。
#
# <a id="the-three-questions-this-notebook-asks"></a>
#
# ### 本笔记本提出的三个问题
#
# 1. **策略交易时，真的有足够大的股票池吗？** 每周开仓一次。一只股票仅在其某个挂牌到期日落入目标期限窗口的那几周才合格，因此每个决策日都要有足够标的配满组合。
# 2. **权利金的典型变动是否超过交易成本？** 卖出跨式要承担买卖报价差，一直持有至到期与否将决定需要跨价一次还是两次。
# 3. **是否有足够历史做可信的评估？** 既要支持多次划分训练期和验证期，又要封存留出期，还要给期权到期才能确定的结果留出时间。

# %% [markdown]
# <a id="b-universe-and-cost-feasibility"></a>
#
# ## B. 股票池与成本的可行性
#
# <a id="b1-load-the-data-and-look-at-the-universe"></a>
#
# ### B.1 载入数据并了解股票池
#
# 加载器返回跨式组合面板。对每只股票，仅在某个挂牌到期日落入目标期限窗口的交易日返回一行。每行包含共用同一行权价、同一到期日且最接近平值的看涨和看跌期权，以及二者的合计价格和组合买卖报价差。
#
# 开始计算前，先检验四项性质。第一，两条期权腿的行权价和到期日均相同；这是构成跨式组合的条件。第二，组合价格大于零，因为下面所有比例均以它作分母。第三，每只股票每个交易日最多只出现一个跨式组合，否则它在面板均值中的权重会翻倍。第四，组合价格与组合价差分别等于两条腿对应数值之和；B.3 节的成本计算均以这一关系为基础。
#
# 第四项成立不能推出第一项。即使两腿配错，加总仍可正确。只有检查行权价和到期日，才能区分真正的跨式组合和碰巧被加在一起的看涨与看跌期权。

# %%
straddles = load_sp500_options_straddles(start_date=START_DATE, end_date=END_DATE)
research = straddles.filter(pl.col("timestamp") < pl.lit(HOLDOUT_START).str.to_date())
legs = research.select(
    (pl.col("instr_mid") - pl.col("call_mid") - pl.col("put_mid")).abs().max().alias("mid"),
    (
        pl.col("instr_spread")
        - (pl.col("call_ask") - pl.col("call_bid"))
        - (pl.col("put_ask") - pl.col("put_bid"))
    )
    .abs()
    .max()
    .alias("spread"),
)

# 这里用 `ne_missing` 代替 `!=`。在 Polars 中，涉及空值的比较结果为空，`filter` 会丢弃条件值为空的行。因此，一份缺少行权价或到期日的跨式组合可能通过 `!=` 检验，只因结果里根本不会显示这行，并不能证明配对正确。`ne_missing` 会把仅有一侧为空视为不同；断言恰好要确保不存在这样的差异。
unpaired = research.filter(
    pl.col("put_strike").ne_missing(pl.col("strike"))
    | pl.col("put_expiration").ne_missing(pl.col("expiration"))
)
assert len(unpaired) == 0, "a straddle's legs do not share a strike and an expiration"
assert research["instr_mid"].min() > 0, "a straddle mid is not a usable denominator"
assert not research.select(pl.struct("symbol", "timestamp").is_duplicated().any()).item(), (
    "a stock carries more than one straddle on a session"
)
assert legs["mid"][0] < 1e-9 and legs["spread"][0] < 1e-9, (
    "a straddle price or spread is not the sum of its two legs"
)

timeline = research.select("timestamp").unique().sort("timestamp").with_row_index("s")
# 显示文字：`{research['symbol'].n_unique()}` 只股票，`{len(research):,}` 个跨式组合交易日，覆盖 `{len(timeline):,}` 个交易日，从 `{timeline['timestamp'][0]}` 至 `{timeline['timestamp'][-1]}`
# 建仓时距到期为 `{research['instr_dte'].min()}` 至 `{research['instr_dte'].max()}` 个自然日；features.target_dte 要求的目标为 `{TARGET_DTE}` 天
print(
    f"{research['symbol'].n_unique()} stocks, {len(research):,} straddle-days over "
    f"{len(timeline):,} sessions, {timeline['timestamp'][0]} to {timeline['timestamp'][-1]}\n"
    f"maturity at entry {research['instr_dte'].min()} to {research['instr_dte'].max()} calendar "
    f"days, against the {TARGET_DTE} days features.target_dte asks for"
)

# %% [markdown]
# 列出六百个股票代码还不足以描述股票池。期权市场常按预期波动大小给股票分组，因为权利金正是为这种波动定价。下表按每只股票自身的隐含波动率中位数将股票池等分为四组，列出各组交易跨式组合的成本。
#
# 有两列用不同单位表示同一成本，两者的差异正是本案例研究的出发点。往返成本占权利金的比例，表示持仓从收入基数中实际让渡多少；往返成本占股价的**基点数**则是股票成本模型通常使用的口径，一个基点等于百分之一的百分之一。按前一列比较，四组几乎无法区分；按后一列比较，波动最大的组看起来比最平静的组贵近一倍。这是因为波动越大，权利金越高，价差也同比增大。以股价表示成本的模型会按标的波动性对股票排序，无法反映它们相对于权利金的交易成本高低。

# %%
by_symbol = research.group_by("symbol").agg(
    pl.col("iv_atm").median().alias("implied_vol"),
    (pl.col("instr_pct_of_S") * 100).median().alias("premium_pct_of_share"),
    (pl.col("instr_rel_spread") * 100).median().alias("round_trip_pct_of_premium"),
    (pl.col("instr_spread") / pl.col("underlying_price") * 1e4).median().alias("round_trip_bps"),
    pl.len().alias("straddle_days"),
)
groups = (
    by_symbol.with_columns(
        ((pl.col("implied_vol").rank("ordinal") - 1) * 4 // pl.len()).alias("group")
    )
    .group_by("group")
    .agg(
        pl.len().alias("stocks"),
        (pl.col("implied_vol") * 100).min().round(0).alias("implied_vol_from_pct"),
        (pl.col("implied_vol") * 100).max().round(0).alias("implied_vol_to_pct"),
        pl.col("premium_pct_of_share").median().round(1),
        pl.col("round_trip_pct_of_premium").median().round(1),
        pl.col("round_trip_bps").median().round(0),
        pl.col("straddle_days").sum(),
    )
    .sort("group")
    .drop("group")
)
with pl.Config(tbl_rows=groups.height, tbl_cols=groups.width):
    display(groups)

# %% [markdown]
# <a id="b2-how-many-stocks-carry-a-straddle-when-the-strategy-trades"></a>
#
# ### B.2 策略交易时，有多少只股票有跨式组合
#
# `setup.yaml::decision.entry_cadence` 规定在每周最后一个交易日开仓，因此这一天必须有足够的股票可供交易。只有当一只股票的某个挂牌到期日恰好落在目标期限窗口内，它在当天才符合资格。符合资格的股票每周都会变化，原因在于期权的挂牌安排。
#
# 所有有期权挂牌的美国股票都有**月度**到期合约，每月第三周到期一次，到期日为第三个星期五；若当天休市，则提前至前一个交易日。流动性好的股票在其余多数星期五另有**周度**到期合约。因此，只要某周的目标期限窗口包含月度到期日，整个股票池就都符合资格；其他周则只有挂牌周度合约的股票符合资格。下图据此分组计数，并标出了配满持仓所需的股票数量下限。由于策略仅对当日成本最低的五分之一进行排序，所以股票总数至少要达到持仓数的五倍。
#
# 断言明确了这项分类的假设：每月只有一个到期日落在第三周，因此落在第三周的就是月度到期日，其余都是周度到期日。

# %%
decisions = research.group_by(pl.col("timestamp").dt.truncate("1w")).agg(
    pl.col("timestamp").max().alias("decision_date")
)
monthly = ((pl.col("expiration").dt.day() - 1) // 7 + 1) == 3
entries = research.join(decisions, left_on="timestamp", right_on="decision_date").with_columns(
    monthly.alias("monthly_expiry")
)
third_week = research.filter(monthly).select("expiration").unique()
assert third_week.height == third_week.select(pl.col("expiration").dt.truncate("1mo")).n_unique(), (
    "more than one expiration falls in the third week of a month"
)
breadth = (
    entries.group_by("timestamp")
    .agg(
        pl.col("symbol").n_unique().alias("n_symbols"),
        pl.col("symbol").filter(pl.col("monthly_expiry")).n_unique().alias("n_monthly"),
        pl.col("symbol").filter(~pl.col("monthly_expiry")).n_unique().alias("n_weekly"),
    )
    .sort("timestamp")
)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
# 显示文字：挂牌的周度到期合约
# 显示文字：挂牌的月度到期合约
ax.stackplot(
    breadth["timestamp"],
    breadth["n_weekly"],
    breadth["n_monthly"],
    colors=[COLORS["blue"], COLORS["amber"]],
    labels=["expiration listed weekly", "expiration listed monthly"],
)
# 显示文字：仅从成本最低的五分之一中选取持仓时，配满组合所需的跨式报价总数
ax.axhline(
    BREADTH_FLOOR,
    color=COLORS["copper"],
    ls="--",
    lw=1.5,
    label="straddles the cheapest fifth needs to fill the book",
)
ax.set_ylim(0, None)
# 显示文字：有跨式组合报价的股票数
ax.set_ylabel("Stocks quoting a straddle")
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.14))
# 显示文字：月度到期日进入目标窗口时，股票池随之扩大
# 显示文字：各周决策日有目标期限跨式组合的股票数，按挂牌类型分组
add_message_title(
    ax,
    "The universe swells whenever a monthly expiration falls in the window",
    subtitle="Stocks with a target-maturity straddle at each weekly decision date, by listing",
)
# 显示文字：堆叠面积图按周度和月度到期合约分组，显示 2017 至 2021 年每个周决策日有跨式报价的股票数。周度合约构成的底层持续约为 150 至 250 只；在月度到期日落入目标期限窗口的那些周，月度区域把峰值推至约 400 至 470 只，整体呈规律的锯齿形。100 只处的虚线表示只从成本最低五分之一中选股时配满组合所需的数量。209 个决策日中仅 4 日低于该线，全部是 2020 年 3 至 4 月低谷中的连续数周，在图中形成一个缺口。
show_with_alt(
    fig,
    "Stacked area chart of the count of stocks quoting a straddle at each weekly decision "
    "date from 2017 to 2021, split into weekly-listed and monthly-listed expirations. The "
    "weekly-listed base sits between roughly 150 and 250 names throughout, and the monthly "
    "band spikes to between 400 and 470 in the weeks a monthly expiration falls inside the "
    "target-maturity window, giving the series a regular sawtooth. A dashed line at 100 marks "
    "the straddles the cheapest fifth needs to fill the book; the total falls below it on 4 of "
    "the 209 decision dates, all of them consecutive weeks in the March-April 2020 trough, "
    "which reads as a single notch in the series.",
)

# %% [markdown]
# <a id="b3-what-a-round-trip-costs-and-what-a-move-is-worth"></a>
#
# ### B.3 往返交易的成本与权利金变动幅度
#
# 卖出跨式组合时，两条腿都按买方报价卖出，低于显示的中间价。之后若买回，两条腿均要按卖方报价成交。因此，完整开仓和平仓会付出组合买价与组合卖价之间的整个价差。将其除以组合中间价，就能看出股价尚未变化时仓位已经让渡了多少比例的权利金。这正是 `costs.components.option_spread` 所作的假设，也是下方曲线测量的值：每只股票一个点，按成本排序。
#
# 这里使用 B.2 节统计的决策日报价。因为与建仓有关的是临近开仓时的价差，所以不将所有交易日混在一起。这些决策日是形成排名的周五，实际成交按下一交易日收盘计价，原因见 C.1 节。这里的成本与 B.4 中的变动都取自同一份周五报价，因此 B.5 可以比较两者；二者都不代表某笔具体订单的成交价。标出成本最低五分之一的线是策略选股的阈值。此图按整个开发期计算，策略实际按日期分别应用阈值，第二张图检验的正是后者。
#
# `costs.components.option_spread` 将每次跨价的假定成本表示为权利金的百分比区间；跨价一次等于往返成本的一半。下方断言在成本最低的五分之一中核对这个区间，因为这里才是策略实际交易的股票。股票池其余部分相对区间处于何处，将在 F 节给出实测数字。

# %%
cost = (
    entries.group_by("symbol")
    .agg(
        pl.col("instr_rel_spread").median().alias("round_trip"),
        (pl.col("instr_spread") / pl.col("underlying_price") * 1e4).median().alias("spread_bps"),
    )
    .sort("round_trip")
)
COST_SHARE = float(cost["round_trip"].median())
LIQUID_CUT = float(cost["round_trip"].quantile(CASCADE["liquid_quantile"]))
ASSUMED_PCT = SETUP["costs"]["components"]["option_spread"]["estimate_pct_of_premium"]
assert min(ASSUMED_PCT) <= LIQUID_CUT * 50 <= max(ASSUMED_PCT), (
    "the cheapest fifth crosses at a cost outside costs.components.option_spread"
)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.plot(range(len(cost)), cost["round_trip"] * 100, color=COLORS["blue"], lw=1.6)
# 显示文字：股票池中位数
ax.axhline(COST_SHARE * 100, color=COLORS["copper"], ls="--", lw=1.5, label="universe median")
# 显示文字：成本最低的五分之一股票
ax.axhline(
    LIQUID_CUT * 100, color=COLORS["amber"], ls=":", lw=1.8, label="cheapest fifth of stocks"
)
# 显示文字：股票，按各自往返成本排序
ax.set_xlabel("Stocks, ordered by their own round-trip cost")
# 显示文字：往返成本（占跨式组合权利金的百分比）
ax.set_ylabel("Round trip (% of straddle premium)")
ax.legend(frameon=False, fontsize=8, loc="upper left")
# 显示文字：股票在往返成本排序中的位置，决定了其跨式组合的权利金变动需要越过多高的成本门槛
# 显示文字：各股票组合买卖价差相对于组合中间价的中位数
add_message_title(
    ax,
    "Where a stock sits in this ordering decides what its move has to clear",
    subtitle="Median gap between the combined bid and ask over the combined mid, per stock",
)
# 显示文字：折线图显示约 600 只股票各自的往返成本中位数，以跨式组合权利金的百分比表示，横轴按成本从低到高排列。曲线从最便宜股票的不足 4% 起步，第 200 只附近经过 10%；从第 500 只后变陡，最贵时接近 27%。虚线标出股票池中位数，约为 12%；点线标出最低五分之一的界限，约为 9%。因此，中段股票之间的成本变化平缓，只有高成本尾部明显变陡。
show_with_alt(
    fig,
    "Line chart of each of about 600 stocks' median round-trip cost, as a percentage of the "
    "straddle premium, with the stocks sorted along the horizontal axis by that cost. The "
    "curve rises from under 4 percent at the cheapest names, passes 10 percent around the "
    "200th stock, and steepens after the 500th to reach nearly 27 percent at the most "
    "expensive. A dashed line marks the universe median near 12 percent and a dotted line the "
    "cheapest-fifth threshold near 9 percent, so the ordering is shallow across the middle of "
    "the universe and steep only at its expensive tail.",
)

# %% [markdown]
# 用五年数据只计算一次成本，看不出各周是否相似。下图在每个决策日重新计算当天有报价股票的中位数，以及当天成本最低五分之一的上界；后者就是策略实际采用的筛选规则。
#
# 有两种形态需要分开看。周与周之间的锯齿，是 B.2 节的挂牌周期在成本上的体现。当月度到期日在窗口内时，参与中位数计算的股票约多一倍，新增的股票与平常报价的那批不同。较慢的起伏则反映价差本身。价差变化最大的几周恰逢 B.2 节股票数量降至最低，这意味着选择最少时，开仓反而最贵。

# %%
by_date = (
    entries.group_by("timestamp")
    .agg(
        pl.col("instr_rel_spread").median().alias("median_round_trip"),
        pl.col("instr_rel_spread").quantile(CASCADE["liquid_quantile"]).alias("liquid_cut"),
    )
    .sort("timestamp")
)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
# 显示文字：当天股票的成本中位数
ax.plot(
    by_date["timestamp"],
    by_date["median_round_trip"] * 100,
    color=COLORS["blue"],
    lw=1.2,
    label="median stock that day",
)
# 显示文字：当天成本最低五分之一的上界
ax.plot(
    by_date["timestamp"],
    by_date["liquid_cut"] * 100,
    color=COLORS["amber"],
    lw=1.2,
    label="cheapest fifth that day",
)
ax.set_ylim(0, None)
# 显示文字：往返成本（占跨式组合权利金的百分比）
ax.set_ylabel("Round trip (% of straddle premium)")
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.legend(frameon=False, fontsize=8, loc="upper left")
# 显示文字：价差扩大与股票池收缩发生在相同的几周
# 显示文字：按每个决策日有报价的股票重新计算跨价成本
add_message_title(
    ax,
    "Spreads widen and the universe thins in the same weeks",
    subtitle="Cost of crossing, recomputed across the stocks quoting at each decision date",
)
# 显示文字：两条曲线描绘 2017 至 2021 年各周决策日的往返成本，均以跨式组合权利金的百分比表示，一条代表当天股票中位数，另一条代表当天成本最低五分之一的上界。后者始终比前者低三至五个百分点，两者走势一致。按权利金的百分数读图，中位数多介于 9 至 16，最低五分之一的上界多介于 4 至 11。两者均于 2020 年 3 月骤升，中位数峰值超过 22%；随后回落，但稳定在比此前更高的水平。
show_with_alt(
    fig,
    "Two lines tracking the round trip as a percentage of straddle premium at each weekly "
    "decision date from 2017 to 2021: the median stock that day, and the cheapest fifth that "
    "day. The cheapest-fifth line runs three to five points below the median line throughout "
    "and the two move together. The median runs mostly between 9 and 16 percent and the "
    "cheapest fifth between 4 and 11. Both jump sharply in March 2020, the median peaking "
    "above 22 percent, and both settle after it at a level higher than they held before.",
)

# %% [markdown]
# 与这笔成本相对的是权利金本身的变动幅度。对于面板在决策日选出的每个跨式组合，都沿其自身合约的行权价和到期日向后跟踪。面板每天重新挑选最接近平值的合约，直接对面板价格做差，会把更换合约计作价格变化。滞后步长按期权链实际报价的交易日计数；某日若没有双边报价，就不生成结果，避免错误配对日期。`straddle_premium_moves` 实现了上述三项处理。
#
# 再用每次建仓面临的自身往返价差除入权利金变动幅度，使每只股票无论价差大小，都以 1 倍作为盈亏平衡门槛。考察两个期限：每周开仓的间隔，以及策略设计假设的持有期。二者都短于合约剩余寿命；合约约在建仓后四周内到期。
#
# 图中绘制的是**超越概率曲线**，读图时看右尾：横轴上的每个倍数对应变动幅度至少达到该倍数的比例。图中画了两条成本线。第一条是完整往返成本，即需要买回仓位时的成本。第二条代表本策略支付的成本：持有至到期免去买回，只需跨价一次，而且 `htm_cost_cascade.cost_fractions` 的最低档还假设实际只付这一次跨价成本的一部分。两条线的距离概括了策略设计在成本方面的立论。
#
# 此图只给出权利金变动的幅度分布，忽略方向。图中没有给涨跌赋符号，无法直接读出策略收益。跨式卖方仅在波动小时才能保住权利金；排序能否识别变动最小的跨式组合，是第 7 章及以后要检验的问题。

# %%
KEYS = ["symbol", "strike", "expiration", "timestamp"]
moves = straddle_premium_moves(
    load_sp500_options_straddles_raw(start_date=START_DATE, end_date=HOLDOUT_START, lazy=True),
    entries,
    horizons=HORIZONS,
).join(entries.select(*KEYS, "instr_rel_spread"), on=KEYS)
moves = moves.with_columns(
    (pl.col(f"h{h}") / pl.col("instr_rel_spread")).alias(f"h{h}") for h in HORIZONS
)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
for h, color in zip(HORIZONS, (COLORS["blue"], COLORS["amber"]), strict=True):
    multiple, fraction = exceedance_curve(moves[f"h{h}"].drop_nulls().to_numpy())
    # 显示文字：`{h}` 个交易日的变动幅度
    ax.plot(multiple, fraction, color=color, lw=1.6, label=f"{h}-session move")
# 显示文字：开仓、平仓各跨价一次
ax.axvline(1, color=COLORS["copper"], ls="--", lw=1.5, label="both legs crossed")
# 显示文字：只跨价一次，按最低成本档
ax.axvline(ENTRY_COST_SHARE, color=COLORS["copper"], ls=":", lw=1.8, label="one leg, cheapest rung")
ax.set_xscale("log")
ax.set_xlim(0.03, 100)
# 显示文字：权利金绝对变动相对于该笔建仓往返成本的倍数（对数刻度）
ax.set_xlabel("Absolute premium move as a multiple of the entry's own round trip (log scale)")
# 显示文字：变动幅度至少达到该水平的比例
ax.set_ylabel("Fraction of moves at least this large")
ax.legend(frameon=False, fontsize=8, loc="lower left")
# 显示文字：价格变动能否越过成本门槛，取决于仓位实际承担哪一档成本
# 显示文字：以各笔建仓的自身价差为基准，衡量权利金绝对变动的超越概率
add_message_title(
    ax,
    "Which cost line the position pays decides whether its move clears it",
    subtitle="Exceedance of absolute premium moves at entry, over the spread that entry crosses",
)
# 显示文字：两条超越概率曲线使用对数横轴，分别对应 5 个和 10 个交易日，纵轴是权利金绝对变动至少达到自身建仓往返成本给定倍数的比例。两条曲线都从左侧接近 1.0 处起步，在超过往返成本十倍后降至接近零；10 日曲线始终高于 5 日曲线。在 1 倍往返成本处，竖虚线表示开仓与平仓均跨价，5 日曲线约为 0.5，10 日曲线约为 0.7。约十分之一倍处的竖点线表示只跨价一次的最低成本档，5 日曲线在那里仍为 0.948，10 日曲线略高。
show_with_alt(
    fig,
    "Two exceedance curves on a logarithmic horizontal axis, giving the fraction of absolute "
    "premium moves at least as large as a given multiple of the entry's own round trip, for "
    "the 5-session and the 10-session move. Both start near 1.0 at the left and fall to "
    "almost zero beyond ten times the round trip, with the 10-session curve above the "
    "5-session curve everywhere. A dashed vertical line at one times the round trip marks "
    "both legs crossed, where the 5-session curve reads about 0.5 and the 10-session about "
    "0.7; a dotted vertical line near one tenth marks the one-leg cheapest rung, where the "
    "5-session curve still reads 0.948 and the 10-session sits just above it.",
)

# %% [markdown]
# <a id="b4-how-long-the-volatility-premium-lasts"></a>
#
# ### B.4 波动率溢价能持续多久
#
# 每周重新排序会产生交易，只有当某个决策日的数据对下一次决策仍有参考价值，这种换手才有理由。策略排序的对象是 A 节定义的差，即各股票的平值隐含波动率减去近期已实现波动率。后者取 `features.windows.vrp_reference` 指定窗口内日对数收益率的标准差并年化。收益只在同一稳定证券身份内计算，避免同一代码转由另一家公司使用时产生虚假收益。隐含波动率取自每日曲面汇总，该汇总每天记录相应期限档中最接近平值的合约。
#
# 这里计算的是**自相关**：同一股票在某个交易日的波动率差，与若干交易日后这一差值之间的相关性。以交易日间隔为横轴作图，可看出历史值对当前值的解释力以及这种联系消退的速度。
#
# 先在每只股票内计算，再对股票取平均。把数百只股票首尾串成单一长序列也能算出一个数，但一只股票的历史结束、下一只开始之处，就把两家无关公司的数值拿来计算相关，所得数字失真。此外，这里的滞后是行偏移，不是日期差。因此，仅当股票从首笔到最后一笔观测之间的每个交易日都有报价时，行偏移才有一致的含义；下方还筛选出至少覆盖半个开发期的股票。阴影区域显示不同股票之间的差异，零点附近的色带则表示，如果该差值对自身过去毫无记忆，仍可能观察到多大相关性。

# %%
bars = load_sp500_daily_bars(start_date=START_DATE, end_date=HOLDOUT_START)
rolling = pl.col("clean_log_return").rolling_std(VRP_WINDOW, min_samples=VRP_WINDOW)
realized = (
    reconcile_underlying_log_returns(bars)
    .select(
        "timestamp",
        "symbol",
        (
            rolling.over(["symbol", "sec_id"]) * np.sqrt(SETUP["evaluation"]["periods_per_year"])
        ).alias("realized_vol"),
    )
    .drop_nulls()
)
surface = load_sp500_options_surface(start_date=START_DATE, end_date=HOLDOUT_START)
span = pl.col("s").max().over("symbol") - pl.col("s").min().over("symbol") + 1
premium = (
    surface.select("timestamp", "symbol", "iv_30_atm")
    .drop_nulls()
    .join(realized, on=["timestamp", "symbol"], how="inner")
    .join(timeline, on="timestamp")
    .with_columns((pl.col("iv_30_atm") - pl.col("realized_vol")).alias("vol_gap"))
    .filter((pl.len().over("symbol") == span) & (pl.len().over("symbol") >= SESSIONS // 2))
    .sort(["symbol", "timestamp"])
)
acf = panel_acf(
    premium,
    entity_col="symbol",
    value_col="vol_gap",
    max_lags=max(HORIZONS) * 2,
    min_obs=SESSIONS // 2,
).filter(pl.col("lag") > 0)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
# 显示文字：无历史信息时的预期范围
ax.axhspan(
    -acf["band"][0],
    acf["band"][0],
    color=COLORS["copper"],
    alpha=0.3,
    zorder=1,
    label="range expected from no information",
)
# 显示文字：各股票的第 10 至第 90 百分位数
ax.fill_between(
    acf["lag"],
    acf["acf_p10"],
    acf["acf_p90"],
    color=COLORS["blue"],
    alpha=0.15,
    zorder=2,
    label="10th to 90th percentile across stocks",
)
# 显示文字：各股票的平均值
ax.bar(
    acf["lag"], acf["acf"], color=COLORS["blue"], width=0.6, zorder=3, label="average across stocks"
)
ax.set_xticks(range(1, acf["lag"].max() + 1, 2))
# 显示文字：两次观测之间的交易日数
ax.set_xlabel("Sessions between the two observations")
# 显示文字：与自身过去数值的相关性
ax.set_ylabel("Correlation with its own past")
ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.16))
# 显示文字：一周后，波动率差仍与先前相似
# 显示文字：隐含波动率减去已实现波动率后，逐股自相关的平均值
add_message_title(
    ax,
    "A week on, the volatility gap still resembles what it was",
    subtitle="Mean within-stock autocorrelation of implied less realized volatility",
)
# 显示文字：柱状图按两次观测间隔的交易日数（1 至 20）展示隐含波动率减去已实现波动率后的逐股自相关均值。阴影带为各股票的第 10 至第 90 百分位数，水平带表示无历史信息时的预期范围。柱高几乎线性下降：间隔 1 日约为 0.92，5 日约 0.74，10 日约 0.47，20 日约 0.01。直到第 18 个交易日，柱高仍处于无信息区间（约为正负 0.065）之外。因此，一周后的波动率差仍与入场时相似。
show_with_alt(
    fig,
    "Bar chart of the mean within-stock autocorrelation of implied less realized volatility "
    "against the number of sessions between the two observations, from 1 to 20, with a shaded "
    "band showing the 10th to 90th percentile across stocks and a horizontal band showing the "
    "range expected from no information. The bars decay almost linearly, from about 0.92 at "
    "one session to 0.74 at five, 0.47 at ten and 0.01 at twenty. They stay clear of the "
    "no-information band, which spans roughly plus or minus 0.065, out to session 18, so the "
    "gap a week later still resembles the gap observed at entry.",
)

# %% [markdown]
# <a id="b5-move-size-against-cost"></a>
#
# ### B.5 变动幅度与交易成本比较
#
# 用三组数字概括 B.3 和 B.4 节的图形。第一组是一个周度间隔内的变动幅度中位数，与同一决策日所报往返价差之比，表示典型变动相当于典型成本的多少倍。第二组分别给出变动幅度超过两条成本线的比例，即超越概率曲线与两条成本线交点的纵坐标。第三组表示一周后波动率差还保留多少持续性。
#
# 这些数字均不能证明策略能赚到钱。权利金涨跌在绝对变动统计中权重相同，但对跨式卖方一个是损失，另一个是收益。它们排除的是一种会让设计立即失败的情况：典型价格变动小于建仓成本。

# %%
short = moves[f"h{HORIZONS[0]}"].drop_nulls()
# 显示文字：往返成本占权利金 `{cost['round_trip'].min():.3f}` 至 `{cost['round_trip'].max():.3f}`，中位数 `{COST_SHARE:.4f}`；同一笔成本占股价 `{cost['spread_bps'].median():.1f}` 个基点
# `{HORIZONS[0]}` 个交易日的变动中位数为往返成本的 `{short.median():.2f}` 倍；超过完整往返成本的建仓比例为 `{(short > 1).mean():.3f}`，超过最低档单次跨价成本的比例为 `{(short > ENTRY_COST_SHARE).mean():.3f}`
# `{premium['symbol'].n_unique()}` 只股票的波动率差均值为 `{premium['vol_gap'].mean():.4f}`，该差为正的交易日占 `{(premium['vol_gap'] > 0).mean():.3f}`；与一周后数值的相关系数为 `{acf.filter(pl.col('lag') == HORIZONS[0])['acf'][0]:.3f}`
print(
    f"Round trip {cost['round_trip'].min():.3f} to {cost['round_trip'].max():.3f} of premium, "
    f"median {COST_SHARE:.4f}; the same charge on the share price is "
    f"{cost['spread_bps'].median():.1f} bps\n"
    f"Median {HORIZONS[0]}-session move {short.median():.2f}x the round trip; larger than both legs "
    f"on {(short > 1).mean():.3f} of entries, larger than one leg at the cheapest rung on "
    f"{(short > ENTRY_COST_SHARE).mean():.3f}\n"
    f"Volatility gap averages {premium['vol_gap'].mean():.4f} across "
    f"{premium['symbol'].n_unique()} stocks, is positive on {(premium['vol_gap'] > 0).mean():.3f} "
    f"of sessions, and correlates {acf.filter(pl.col('lag') == HORIZONS[0])['acf'][0]:.3f} with "
    f"itself a week later"
)

# %% [markdown] tags=["results"]
# 中位股票付出的完整往返成本占跨式权利金的 0.1184，折合股价的 70.1 个基点。建仓后五个交易日的变动幅度中位数恰好等于自身的往返成本，为 1.00 倍；0.497 的建仓样本超过该门槛。若与成本阶梯中最低档的单次跨价成本比较，则有 0.948 超过。172 只股票的波动率差平均为 -0.0008 个波动率点，在 0.596 的交易日中为正，与一周后自身数值的相关系数为 0.735。

# %% [markdown]
# <a id="c-design-decisions"></a>
#
# ## C. 策略设计决策
#
# 上文给出了数据证据。本节将这些证据与 `setup.yaml` 中记录的选择逐项对应，说明每项选择的依据。
#
# <a id="c1-how-often-to-trade-and-at-what-price"></a>
#
# ### C.1 交易频率与成交价格
#
# `setup.yaml::decision.entry_cadence` 在周五收盘时对股票排序，`decision.execution_delay` 按下一交易日的收盘价为由此产生的交易定价。这个约定由数据决定：期权链每天只记录每份合约的一次收盘报价，没有开盘价、最高价或最低价，因此模拟成交只能使用收盘价。周五收盘时作出决策，最早能用到的是周一的收盘价。随后，`hedge_cadence` 在每次收盘时重新对冲仓位的方向敞口，直至到期。
#
# B.4 节为按周交易提供了依据：同一只股票的波动率差在一周后仍与此前相似，两次决策之间用于重建排序的信号仍有持续性。*各股票之间的相对次序*是否同样稳定，则由第 7 章检验。B.2 节从另一方面约束交易频率，因为可供排序的股票名单随到期日历更替，这一点不受策略控制。
#
# <a id="c2-what-would-send-this-design-back"></a>
#
# ### C.2 哪些结果会使这一设计需要重做
#
# 可行性研究只有在某些结果足以使设计止步时才有意义。这样的结果有三种，要在各自能取得证据的环节衡量。
#
# 本笔记本能识别的是成本问题：如果权利金的典型变动小于取得仓位必须付出的成本，任何排序都无法补救。B.5 节衡量了这一点。第 18 章会使用回测中实际执行的交易重新衡量，并逐档检验整套成本阶梯。
#
# 另外两种结果取决于策略的表现。第 7 章检验排序与随后的收益是否存在关联。第 19 章考察卖出期权特有的问题：股价偏离行权价越远，跨式空头的亏损越大，潜在亏损没有上限。因此，连续大幅波动造成的亏损可能超过组合在这段时间前后收取的全部权利金。风险控制环节会将这种亏损与组合收取的权利金进行比较。
#
# <a id="c3-what-the-strategy-does-with-the-ranking"></a>
#
# ### C.3 策略如何使用排序结果
#
# `setup.yaml::mapping.class` 卖出排名靠前的跨式组合，其余不持仓。B.3 节解释了为何只在各决策日成本最低的五分之一中排序：对价差最宽的股票，价差占权利金的比例大到足以主导仓位盈亏，盖过策略要捕捉的波动率差。随后，`sizing` 根据每个仓位对隐含波动率变化的敏感度调整其规模，以免某只高价股主导以获取波动率敞口为目的的组合。

# %% [markdown]
# <a id="d-walk-forward-structure"></a>
#
# ## D. 前向滚动评估结构
#
# <a id="d1-how-much-an-evaluation-has-to-spend"></a>
#
# ### D.1 评估能用多少样本
#
# 用跨式组合与交易日组成的面板可能很大，但每周只开一次仓的策略无法把每一行当成独立机会。评估真正能够使用的单位是决策日。
#
# 这里有一个直接交易股票的案例里没有的量：在开发期最后一个决策日卖出的跨式组合，并不会当天就有结果。要经过 `labels.buffer` 规定的时间，等期权到期才知道。因此，笔记本最晚能据以得出结论的决策日，是结果仍能在留出期开始前确定的最后一日，比留出期边界更早。D.2 节的图必须停在那里。
#
# `labels.buffer` 写作 `35D`，单看这段时长无法判断是三十五个交易日还是三十五个自然日。这里用自然日，因为期权按日期到期，其间交易所休市不会使到期日顺延。`labels.buffer_unit` 声明了这一点，下面按声明计算封存边界。若误按交易日计，边界会落在 2020-11-10，并丢弃十一个结果原本能够在留出期开始前确定的决策日。

# %%
if BUFFER_UNIT == "sessions":
    outcome_seal = timeline["timestamp"][-(BUFFER_DAYS + 1)]
else:
    # 沿用 `utils.cv_splits` 的规则：在 `t` 作出的决策到 `t + buffer` 才产生结果，因此最后一个可用决策日是严格早于“边界减去缓冲期”的最后一个交易日。这里独立写出规则，不从划分器取值，以便 D.2 节真正检验两者是否一致。
    seal_cutoff = pl.lit(HOLDOUT_START).str.to_date() - pl.duration(days=BUFFER_DAYS)
    outcome_seal = timeline.filter(pl.col("timestamp") < seal_cutoff)["timestamp"][-1]
# 显示文字：交易日 `{SESSIONS}` 个｜决策日 `{len(decisions):,}` 个｜每个决策日有 `{breadth['n_symbols'].min()}` 至 `{breadth['n_symbols'].max()}` 只股票，中位数为 `{breadth['n_symbols'].median():.0f}` 只
# 在 `{len(breadth)}` 个决策日中，有 `{breadth.filter(pl.col('n_symbols') < BREADTH_FLOOR).height}` 个决策日的股票数低于配满持仓所需的 `{BREADTH_FLOOR}` 只｜结果能在留出期开始前确定的最后一个交易日为 `{outcome_seal}`
print(
    f"Trading sessions {SESSIONS} | decision dates {len(decisions):,} | stocks per decision date "
    f"{breadth['n_symbols'].min()} to {breadth['n_symbols'].max()}, median "
    f"{breadth['n_symbols'].median():.0f}\n"
    f"Below the {BREADTH_FLOOR} the book needs on "
    f"{breadth.filter(pl.col('n_symbols') < BREADTH_FLOOR).height} of {len(breadth)} decision "
    f"dates | last date whose outcome resolves before the holdout {outcome_seal}"
)

# %% [markdown]
# <a id="d2-the-folds"></a>
#
# ### D.2 各折划分
#
# 在一段历史上拟合模型，在紧随其后的历史上评估，再把两段一起向前移动并重复。每一对“拟合后评估”的区段称为一**折**。这种划分总是顺着时间向前，因此称为**前向滚动评估**。
#
# 要保证评估可信，必须处理一个细节：临近训练期末开立的仓位，标签取决于训练期结束之后的价格。如果训练后立刻开始验证，模型实际已间接见过部分验证数据。解决办法是在两段之间留出至少足以等到结果确定的间隔，称为**剔除（purging）**。宽度来自 `labels.buffer`；`labels.buffer_unit` 指定 `generate_cv_splits` 应按 `evaluation.calendar` 日历上的交易日计数，还是按自然日计数。本案例选自然日，因为结果在合约的指定到期日才确定。
#
# 提供给划分器的是开发期内面板实际有报价的交易日，这也是后续各阶段构建折时使用的时间轴。只有挂牌到期日落入目标期限窗口时才有决策日，只有结果能在留出期之前确定时才有可用标签。划分器在远端也应用同一缓冲期，因此最后一个验证交易日正是 D.1 节确定的日期，并非开发期的最后一个交易日。
#
# `generate_cv_splits` 按时间先后为各折编号，所以第 0 折最早，编号最高的一折紧邻留出期。图中按最早在先的顺序画出并标记相应编号，日期和编号一起递增；后续各阶段打印的是相同编号。
#
# 下方四项检查确认图形本身无法证明的条件。训练区段长达数年，相比之下剔除间隔很窄；只有沿实际交易日时间轴清点，才能确认间隔达到缓冲宽度。只有将最终验证日与 D.1 节的结果比较，才能确认最后一笔被评估的仓位不会在留出期才确定结果。另外两项确认折数符合 `setup.yaml` 的声明，并且没有验证窗口伸入留出期。最后直接绘制划分器返回的边界，避免重新计算导致图形与实际分折不一致。

# %%
splits = generate_cv_splits(
    research.select("timestamp").unique(),
    case_study_id=CASE_STUDY_ID,
    label_buffer=LABEL_BUFFER,
    date_col="timestamp",
    buffer_unit=BUFFER_UNIT,
)

grid = timeline["timestamp"].to_numpy()
if BUFFER_UNIT == "sessions":
    # 严格处于两个边界之间的交易日，即划分器在时间轴上实际隔开的交易日。
    purge_gaps = {
        int(((grid > np.datetime64(s["train_end"])) & (grid < np.datetime64(s["val_start"]))).sum())
        for s in splits
    }
else:
    # 这里使用自然日，因此隔离期不等同于固定数量的交易日。若断言固定交易日数，遇到假日也会报错。实际要确认的是，从训练区段的最后一天起算，经过完整缓冲期后，第一个交易日就是对应验证区段的起点。
    purge_gaps = {
        int(
            (np.datetime64(s["val_start"]) - np.datetime64(s["train_end"])) / np.timedelta64(1, "D")
        )
        for s in splits
    }
last_val = max(split["val_end"] for split in splits)
assert len(splits) == SETUP["evaluation"]["n_splits"], "fold count differs from setup.yaml"
assert last_val < np.datetime64(HOLDOUT_START), "a fold reaches into the holdout"
if BUFFER_UNIT == "sessions":
    assert purge_gaps == {BUFFER_DAYS}, "a purge gap is not the declared label buffer"
else:
    assert min(purge_gaps) >= BUFFER_DAYS, "a purge gap is narrower than the declared label buffer"
    for split in splits:
        opens = np.datetime64(split["val_start"])
        earliest = np.datetime64(split["train_end"]) + np.timedelta64(BUFFER_DAYS, "D")
        sessions_skipped = int(((grid > earliest) & (grid < opens)).sum())
        assert sessions_skipped == 0, "a validation block opens later than the buffer requires"
assert last_val == np.datetime64(outcome_seal), (
    "the last validation outcome resolves after the seal"
)
gap_phrase = (
    f"purge gap {min(purge_gaps)} sessions at every boundary"
    if BUFFER_UNIT == "sessions"
    else f"purge gap at least {BUFFER_DAYS} calendar days at every boundary, "
    f"{min(purge_gaps)} at the narrowest"
)
# 显示文字：`{len(splits)}` 折｜`{gap_phrase}`，按 labels.buffer 的 `{LABEL_BUFFER}` 以 `{BUFFER_NOUN}` 计数｜最后验证日 `{last_val.date()}`，是结果仍能在 `{HOLDOUT_START}` 留出期开始前确定的最后一日
print(
    f"{len(splits)} folds | {gap_phrase}, from labels.buffer {LABEL_BUFFER} counted as "
    f"{BUFFER_NOUN} | last validation ends {last_val.date()}, the last date whose outcome "
    f"resolves before the holdout opens on {HOLDOUT_START}"
)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
fold_timeline(ax, splits, holdout=(HOLDOUT_START, HOLDOUT_END))
ax.set_xlabel("Session")
# 显示文字：各折随时间向前滚动，最后停在结果仍可按时确定的位置
# 显示文字：边界取自 generate_cv_splits 的返回值；剔除间隔将每折的训练期与验证期隔开
add_message_title(
    ax,
    "Folds roll forward and stop where the last outcome still resolves",
    subtitle="Boundaries as generate_cv_splits returned them; the purge gap separates each pair",
)
# 显示文字：水平时间轴中每折占一行，第 1 折在上，第 0 折在下。每行含训练区段、窄窄的剔除间隔和验证区段；2021 至 2022 年的留出期另用浅色带表示。按原图说明，第 1 折是较早的一轮，从 2017 年初训练至 2018 年末，验证覆盖 2019 年并延续到 2020 年头几天；第 0 折从 2018 年初训练至 2019 年末，验证覆盖 2020 年直至 11 月。每折训练与验证之间均有剔除间隔，两段验证期都未进入留出期。
show_with_alt(
    fig,
    "Horizontal timeline with one row per cross-validation fold, fold 1 on the upper row and "
    "fold 0 on the lower, each drawn as a training span, a narrow purge gap and a validation "
    "span, with the holdout drawn as a separate pale band running from 2021 to 2022. Fold 1 is "
    "the earlier pass, training from early 2017 to late 2018 and validating through 2019 into "
    "the first days of 2020; fold 0 trains from early 2018 to late 2019 and validates through "
    "2020 to November. Each training span is separated from its own validation span by the "
    "purge gap, and neither validation span reaches the holdout.",
)

# %% [markdown]
# <a id="e-what-this-notebook-hands-on"></a>
#
# ## E. 本笔记本向下游提供什么
#
# 本笔记本不生成下游文件。股票资格由期权挂牌安排决定：某个到期日落入目标期限窗口时，该股当天才可交易。因此无须生成供后续阶段筛选的资格表。每天依据当日所报价差选出成本最低的五分之一，B.3 节的第二张图正是按这一规则绘制，成本分析阶段会重新计算。

# %% [markdown]
# <a id="f-what-the-evidence-says-about-each-setting"></a>
#
# ## F. 各项设置的证据
#
# 下表每行对应一项设置，列出选择的依据，以及读者在自己的数据上应考虑改用其他设置的情形。
#
# | 设置 | 证据 | 何时应调整 |
# |---|---|---|
# | `universe.underlying` | B.2，逐决策日统计有跨式报价的股票数 | 即使不在市场失序期间，股票数也低于从最便宜五分之一中配满持仓所需的数量 |
# | `decision.entry_cadence` | B.2 的挂牌周期、B.4 的波动率差持续时间 | 差值在一周内已经消退，或股票覆盖范围不再随到期日历更替 |
# | `costs.components.option_spread` | B.3，成本最低五分之一的界限与中位股票的各自半程往返成本 | 实际交易股票池的一次跨价成本高于或低于声明范围 |
# | `backtest.sweep.htm_cost_cascade` | B.1 用两种单位衡量成本；B.3 按股票和时间衡量成本 | 价差缩小到是否买回仓位已不会左右价格变动能否覆盖成本 |
# | `evaluation.n_splits` | D.1 的决策日和结果封存边界、D.2 的分折边界 | 开发期中截至结果尚可确定的最后一个日期之前，已容纳不了预设的各折 |

# %%
thin = breadth.filter(pl.col("n_symbols") < BREADTH_FLOOR).sort("timestamp")
# 显示文字：universe.underlying `{SETUP['universe']['underlying']}`，有报价的股票共 `{research['symbol'].n_unique()}` 只，其中 `{len(cost)}` 只曾在某一决策日报价；成本最低五分之一的往返成本不超过权利金的 `{LIQUID_CUT:.4f}`
# decision.entry_cadence `{SETUP['decision']['entry_cadence']}`｜decision.execution_delay `{SETUP['decision']['execution_delay']}`｜labels.primary `{PRIMARY_LABEL}`｜labels.buffer `{LABEL_BUFFER}`（`{BUFFER_UNIT}`）
# costs.components.option_spread 假定每次跨价成本占权利金的 `{ASSUMED_PCT[0]}`% 至 `{ASSUMED_PCT[-1]}`%；实测最低五分之一的界限为 `{LIQUID_CUT * 50:.2f}`%，中位股票为 `{COST_SHARE * 50:.2f}`%，价差最宽的股票为 `{cost['round_trip'].max() * 50:.2f}`%
# htm_cost_cascade 从成本最低的 `{CASCADE['liquid_quantile']:.0%}` 中选前 top_k `{CASCADE['top_k']}` 个，cost_fractions 为 `{CASCADE['cost_fractions']}`；共 `{len(breadth)}` 个日期中有 `{thin.height}` 个低于所需数量（`{thin['timestamp'].min()}` 至 `{thin['timestamp'].max()}`）
# evaluation.n_splits 声明 `{SETUP['evaluation']['n_splits']}` 折，实际生成 `{len(splits)}` 折；最后验证日为 `{last_val.date()}`，留出期保持封存
print(
    f"universe.underlying {SETUP['universe']['underlying']}, {research['symbol'].n_unique()} stocks"
    f" quoted, {len(cost)} of them on a decision date, cheapest fifth of those at or under "
    f"{LIQUID_CUT:.4f} of premium\n"
    f"decision.entry_cadence {SETUP['decision']['entry_cadence']} | "
    f"decision.execution_delay {SETUP['decision']['execution_delay']} | "
    f"labels.primary {PRIMARY_LABEL} | labels.buffer {LABEL_BUFFER} ({BUFFER_UNIT})\n"
    f"costs.components.option_spread {ASSUMED_PCT[0]} to {ASSUMED_PCT[-1]} percent of premium per "
    f"crossing; measured {LIQUID_CUT * 50:.2f} at the cheapest fifth, {COST_SHARE * 50:.2f} at the "
    f"median stock, {cost['round_trip'].max() * 50:.2f} at the widest\n"
    f"htm_cost_cascade top_k {CASCADE['top_k']} of the cheapest {CASCADE['liquid_quantile']:.0%}, "
    f"cost_fractions {CASCADE['cost_fractions']}, below the floor on {thin.height} of "
    f"{len(breadth)} dates ({thin['timestamp'].min()} to {thin['timestamp'].max()})\n"
    f"evaluation.n_splits {SETUP['evaluation']['n_splits']}, generated {len(splits)}, last "
    f"validation ends {last_val.date()}, holdout untouched"
)

# %% [markdown] tags=["results"]
# 开发期共有 605 只股票有报价，其中 599 只至少在一个决策日出现；成本最低的五分之一，往返成本占权利金的比例不超过 0.0887。各决策日有跨式组合的股票数在 77 至 469 只之间。要在成本最低五分之一中配满前 20 个仓位，至少需 100 只股票；209 个决策日中有 4 个低于该数，均在 2020-03-06 至 2020-04-09 之间。在最低五分之一的界限处，一次跨价成本为权利金的 4.44%，在配置假设的 2% 至 5% 之内；中位股票为 5.92%，超过假设。共生成两折，最后一折验证截止 2020-11-10，也是本处结果所述、持仓能在留出期开始前确定结果的最后一个日期。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **应按仓位赚取收益的单位表达成本。** 期权空头以权利金为收入基数，价差也是针对权利金报价。沿用股票成本模型会按标的波动率排序，不能反映其相对交易成本。
# 2. **按策略真正发生的跨价次数计费。** 持有至到期无需买回，只跨价一次；主动平仓需跨价两次。对于相同的价格变动分布，本例比较的两条成本线相差一个数量级。
# 3. **应在策略实际决策日清点股票池。** 若成员资格取决于挂牌日历，股票数会因策略无法控制的原因周期起伏。对所有交易日取平均会掩盖这一现象。
# 4. **跟踪衍生品时必须沿同一份合约计算。** 每天重选最接近目标的合约所形成的面板并非一份合约的价格序列，直接求差会测到换约效应。期限用合约报价对应的交易日来定位，不能用行数代替。
# 5. **先在每个实体内部计算面板自相关，再取平均。** 把各实体首尾相接，会把不同实体之间的拼接也算入相关。
# 6. **当交易结果迟于决策到达时，最后可用日期早于样本边界。** 若到期才能确定结果，前向滚动划分需在留出期之前留出一个标签期限；最晚一折的验证就在这一更早日期结束。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 此处只计入期权报价的买卖价差。佣金、Delta 对冲所需的股票交易以及持仓占用的保证金，都需要先确定计量所用的名义金额，留到成本阶段计入。
# - B.3 节的变动以未对冲持仓的估值计算。每次收盘重新对冲方向敞口会消去卖方原可能获得的部分收益；经对冲的结果在标签构造阶段生成。
# - B.4 节使用期限档内最接近平值的合约隐含波动率，期限并不固定。因此，合约到期日的切换会与所测的溢价一道推动序列变化。
# - 股票池变薄和价差扩大出现在相同的几周，这也正是做空波动率仓位风险最大的时候。两张图都无法区分一只股票是停止报价，还是报价不再满足面板质量条件。
#
# **下一步**：用这个开发期按已声明的期限构造标签。
