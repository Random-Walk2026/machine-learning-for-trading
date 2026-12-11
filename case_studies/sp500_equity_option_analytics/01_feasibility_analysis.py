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
# <a id="sp-500-equity--option-analytics-feasibility-analysis"></a>
#
# # 标普 500 股票与期权分析：可行性分析
#
# 在构建交易策略之前，值得先问一个问题：现有数据究竟能否支撑这样的策略？
# 本笔记本只考察这一点，不拟合模型，也不做预测。
#
# `config/setup.yaml` 描述了要检验的策略。策略每周根据标普 500 成份股各自的上市期权所提供的一个数值对股票排名，然后买入排名靠前的股票。它只持有股票，从不持有期权：期权市场提供对股价的判断，策略在股票市场建立头寸。该文件规定了策略可以持有哪些股票、每周在哪一天决策、假定的交易成本是多少，以及如何划分历史数据，分别用于设计和检验策略。本笔记本用数据逐项核对这些假设，并报告结果。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 学完本笔记本后，你将能够：
#
# - 从期权曲面汇总表中读出隐含波动率，并在使用该列做任何计算之前，查明数据集如何记录计算失败的情况
# - 用策略成本模型所敏感的特征描述一个包含数百只股票的股票池，而不只是清点股票数量
# - 根据期权到期日历解释为什么有期权报价的股票数量按月波动，以及为什么这种波动与策略的操作无关
# - 理解为什么按股收费和按交易金额的百分比收费代表对交易摩擦的两种不同假设，而非同一假设的两种计量单位
# - 用实际开仓价和平仓价衡量股价变动幅度，再从一张图上读出有多大比例的变动幅度超过相应的交易成本
# - 通过计算两次股票横截面排名的相关性，而非单只股票历史序列的自相关性，衡量到下一个决策日时原有排序还保留了多少
# - 检查现有历史数据能否容纳前向滚动划分，并确认划分过程中未使用测试期数据
#
# <a id="book-reference"></a>
#
# ## 对应书中章节
#
# 第 6 章，第 6.2-6.6 节。本笔记本读取每日隐含波动率曲面汇总表、每日股价和 `config/setup.yaml`，不写出任何数据。
#
# <a id="prerequisites"></a>
#
# ## 预备知识
#
# 下文会解释所需概念，无须其他预备知识。即使读者从未交易过期权，也能在首次遇到期权、期权价格和隐含波动率时读到相应的解释。

# %%
# 中文说明
# 标普 500 股票与期权分析 - 可行性分析。
"""S&P 500 Equity + Option Analytics - Feasibility Analysis."""

import datetime as dt

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import yaml
from IPython.display import display
from ml4t.diagnostic.splitters.calendar import TradingCalendar

from case_studies.utils.feasibility import (
    cross_sectional_persistence,
    exceedance_curve,
    fold_timeline,
)
from case_studies.utils.warning_policy import apply_notebook_warning_policy
from data import load_sp500_daily_bars, load_sp500_options_surface
from utils.cv_splits import generate_cv_splits
from utils.paths import get_case_study_dir
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

apply_notebook_warning_policy()

# %% tags=["parameters"]
CASE_STUDY_ID = "sp500_equity_option_analytics"
START_DATE = "2017-01-01"
END_DATE = "2021-12-31"

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 策略的所有假设都在 `config/setup.yaml` 中声明。本笔记本直接读取这些值，无须另行填写，因此两处的设置始终一致。这里涉及四组设置，下文会分别检验它们所规定的内容。
#
# **如何划分历史数据。** 样本从 2017 年初延续到 2021 年底。最后一年是*留出集*：设计策略时不查看这段历史数据，这样，最终在这段数据上的评估就不会只是重复检验已经用同一批数据调优过的选择。本笔记本中的所有计算都使用此前的历史数据，这一时期称为开发期，两者以 `evaluation.holdout_start` 为界。
#
# **策略依据什么排名，持有什么。** 排名依据期权曲面汇总表中的一列，即 A 节定义的三十天平值隐含波动率。`features.surface` 记录了计算该数值时从哪些合约中选取样本。只有当某只股票在某日有该数值时，它才能参与当日排名，而这样的数值并非每天都有。策略持有排名靠前的股票，最多持有 `backtest.sweep.top_k_grid` 只，因此这个数量就是股票池在决策日必须达到的下限。B.2 节将实际数量与这一下限比较。
#
# **假定一笔交易的成本是多少。** `costs.model` 声明按比例计费：一次往返交易的成本以基点表示，无论每股价格多少，所有股票适用同一费率。一个基点是百分之一的百分之一。参数扫描还考察按股计费的方案，将佣金与以美分计的半买卖价差相加，再根据股价换算成百分比。B.3 节衡量这两种方案在整个股票池中的差距。
#
# **预测什么，如何评估。** `labels.primary` 指定了策略试图据以对股票排名的未来股票收益率，`labels.horizons` 给出设计中考虑的所有持有期。由于在一个决策日建立的头寸到下一个决策日仍未平仓，前向滚动划分必须在训练期与验证期之间留出间隔。`labels.buffer` 指定了这一间隔，D 节会读取该值。

# %%
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
SETUP = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())

HOLDOUT_START = str(SETUP["evaluation"]["holdout_start"])
HOLDOUT_END = str(SETUP["evaluation"]["holdout_end"])
PRIMARY_LABEL = SETUP["labels"]["primary"]
LABEL_BUFFER = SETUP["labels"]["buffer"]
BUFFER_SESSIONS = int(LABEL_BUFFER.rstrip("D"))
HORIZONS = sorted({int(h.rstrip("D")) for h in SETUP["labels"]["horizons"].values()})
PRIMARY_HORIZON = int(SETUP["labels"]["horizons"][PRIMARY_LABEL].rstrip("D"))
BREADTH_FLOOR = max(SETUP["backtest"]["sweep"]["top_k_grid"][PRIMARY_LABEL])
COST_BPS = SETUP["costs"]["round_trip_cost_bps"]
PER_SHARE = SETUP["costs"]["per_share"]
HALF_SPREADS = SETUP["backtest"]["sweep"]["cost_grid_half_spread_usd"]
ATM_IV = "iv_30_atm"
# 下文的每条序列都按单只证券分别构建，与 02_labels 和 03_financial_features 的做法相同。
SECURITY = "sec_id"
DTE_LOW, DTE_HIGH = SETUP["features"]["surface"]["dte_buckets"]["30d"]
IV_LAG = int(SETUP["decision"]["iv_feature_lag"].split("_")[0])
IV_STALE = SETUP["features"]["windows"]["iv_forward_fill"]
CALENDAR = TradingCalendar(SETUP["evaluation"]["calendar"])
SESSIONS = CALENDAR.trading_days_between(START_DATE, HOLDOUT_START)
# 持续性按决策日而非交易日衡量，因此要将本次排序与策略下次决策时的排序比较。
# 考察两个月的决策日就足以看到相关性曲线趋于平缓。
PERSISTENCE_WEEKS = 8

# 显示文字：样本期：`{START_DATE}` 至 `{END_DATE}`
print(f"Sample: {START_DATE} to {END_DATE}")
# 显示文字：开发期，下文均使用此期间的数据：  `{START_DATE}` 至 `{HOLDOUT_START}`
print(f"  Development period, used everywhere below:  {START_DATE} to {HOLDOUT_START}")
# 显示文字：留出集，本笔记本不读取此期间的数据：         `{HOLDOUT_START}` 至 `{HOLDOUT_END}`
print(f"  Holdout, not read by this notebook:         {HOLDOUT_START} to {HOLDOUT_END}")
# 显示文字：排名依据：`{ATM_IV}`，即距到期 `{DTE_LOW}` 至 `{DTE_HIGH}` 天的合约的平值隐含波动率，滞后 `{IV_LAG}` 个交易日读取，最多沿用 `{IV_STALE}`
print(
    f"Ranked on: {ATM_IV}, the at-the-money implied volatility of contracts maturing in "
    f"{DTE_LOW} to {DTE_HIGH} days, read {IV_LAG} session late and carried at most {IV_STALE}"
)
# 显示文字：股票池：按 `{SETUP['universe']['eligibility_rule']}` 规则纳入 `{SETUP['universe']['n_assets']}` 只成份股，策略最多持有其中 `{BREADTH_FLOOR}` 只
print(
    f"Universe: {SETUP['universe']['n_assets']} constituents under "
    f"{SETUP['universe']['eligibility_rule']}, of which the strategy holds up to {BREADTH_FLOOR}"
)
# 显示文字：假定成本：按 `{SETUP['costs']['model']}` 方案计费，每次往返交易 `{COST_BPS}` 个基点。供对照的按股计费方案为每股佣金 `{PER_SHARE}`，加上 `{min(HALF_SPREADS)}` 至 `{max(HALF_SPREADS)}` 美元的半买卖价差
print(
    f"Assumed cost: {SETUP['costs']['model']} regime, {COST_BPS} bps a round trip, against a "
    f"per-share companion of {PER_SHARE} commission plus a half-spread from "
    f"{min(HALF_SPREADS)} to {max(HALF_SPREADS)} dollars"
)
# 显示文字：预测目标：`{PRIMARY_LABEL}`，预测期限为 `{HORIZONS}` 个交易日，根据 `{SETUP['decision']['snapshot']}` 时点的数据快照决策，在 `{SETUP['decision']['execution_delay']}` 执行交易
print(
    f"Prediction: {PRIMARY_LABEL}, over horizons of {HORIZONS} sessions, decided at the "
    f"{SETUP['decision']['snapshot']} snapshot and executed at the "
    f"{SETUP['decision']['execution_delay']}"
)
# 显示文字：前向滚动划分：按 `{SETUP['evaluation']['calendar']}` 交易日历划分 `{SETUP['evaluation']['n_splits']}` 折，训练期与验证期之间间隔 `{BUFFER_SESSIONS}` 个交易日
print(
    f"Walk-forward: {SETUP['evaluation']['n_splits']} folds on the "
    f"{SETUP['evaluation']['calendar']} calendar, with {BUFFER_SESSIONS} sessions of separation "
    f"between training and validation"
)

# %% [markdown]
# <a id="a-orientation"></a>
#
# ## A. 基本概念
#
# <a id="what-the-option-market-is-being-asked"></a>
#
# ### 从期权市场了解什么
#
# 期权是以股票为标的的合约。**看涨期权**赋予持有人一项权利，可以在约定日期（**到期日**）或之前，以固定价格（**行权价**）买入股票。**看跌期权**则赋予持有人按相同条款卖出股票的权利。持有人为取得这项权利所支付的金额称为**权利金**。行权价最接近当前股价的合约称为**平值**合约。
#
# 一份合约价值几何，首要因素是市场预计股价在到期前会变动多大。因此，成交权利金隐含了市场预期的波动幅度。用统计学的方式表达，这就是收益率的年化标准差。这个数值称为**隐含波动率**。它不是交易所公布的价格，而是反推出来的：将多大的波动率代入定价模型，才能得到合约实际成交的权利金？如果合约鲜有成交，或买价高于卖价，求解就可能失败。数据供应商会记录这种失败，而不删除该行。B.1 节将处理这种情况。
#
# <a id="the-one-number-this-strategy-reads"></a>
#
# ### 策略读取的一个数值
#
# 在任一时点，一只股票都有数百份上市期权合约，涵盖许多行权价和到期日。因此，如果策略每天只取每只股票的一个数值，就必须说明如何选取。`features.surface` 规定，先筛出剩余期限在指定天数范围内的合约，再分别选出最接近平值的看涨和看跌期权，取两者隐含波动率的平均值。`materialize_options.py` 对整个市场统一执行一次这项计算，写出本笔记本加载的每日曲面汇总表。因此，一只股票只有在某天有上市合约的到期日落入该期限窗口时，当天才有数值。这取决于期权挂牌日历，与股票本身无关。B.2 节将考察这对股票池的影响。
#
# <a id="what-the-strategy-does-with-it"></a>
#
# ### 策略如何使用这个数值
#
# 策略按该数值对股票排名，等权买入排名靠前的股票，持有至下一周决策时。它从不持有期权。由此有两点贯穿下文。第一，所有成本都是以股价为基准的普通股票交易成本，而不是以权利金为基准的期权交易成本。第二，没有需要对冲的敞口：股票头寸对股价变动的敞口正是建立这一头寸的目的，并非其附带影响。
#
# <a id="the-three-questions-this-notebook-asks"></a>
#
# ### 本笔记本考察的三个问题
#
# 1. **策略决策时，股票池中有足够多的股票吗？** 策略每周决策一次，只有能从期权市场取得上述数值的股票才能参与排名，因此每个决策日都必须有足够多的股票具备该数值，才能配齐组合头寸。
# 2. **典型的股价变动幅度能否超过交易成本？** 设定的比例费率对所有股票一视同仁，按股计费折算后的费率则因股票而异，而股票池中的每股价格从几美元到远超一千美元不等。
# 3. **历史数据足以支持公正的评估吗？** 数据要足以多次划分训练期和验证期，同时保留留出集不用，并在训练期和验证期之间留出足够的间隔，使训练期内建立的头寸不会到验证期内才平仓。

# %% [markdown]
# <a id="b-universe-and-cost-feasibility"></a>
#
# ## B. 股票池与交易成本的可行性
#
# <a id="b1-load-the-data-and-look-at-the-universe"></a>
#
# ### B.1 加载数据并考察股票池
#
# 这里加载两个文件：一个是曲面汇总表，每只股票每个交易日对应一行；另一个记录每日股价。
#
# 隐含波动率数据有一个特点，决定了该如何使用这一列。当 A 节所述的求解过程未收敛时，供应商会以负数记录失败，而不将字段留空，跨期限计算的差值或比值也会受到影响。负的年化标准差没有实际意义，比缺失值更棘手：删除缺失值的操作会保留它，排名时，这只股票会因为求解失败而落到末尾，看起来却像是期权便宜所致。`load_sp500_options_surface` 将这些占位值以及用它们推导出的所有曲面指标都作为缺失值返回，使本笔记本和后续各阶段读取的数据一致。下文报告有多少条股票日观测缺少该值，断言则明确了加载器应始终保证的条件。
#
# 另一条断言要求汇总表中每只股票每个交易日最多只有一行，因为若多出一行，该股票在面板上计算的各项平均值中就会被计入两次，权重翻倍。
#
# 下文所有序列都按**证券**分别构建，以 `sec_id` 标识，而不按股票代码构建。合并或分拆后，股票代码可能被重新分配；同一只证券也可能更换代码。因此，按股票代码划定窗口，可能会把一家已不存在的公司的隐含波动率带入继任公司的序列，也可能因更名而把一家仍在经营的公司的历史截成两段。正因如此，`02_labels` 和 `03_financial_features` 都按 `sec_id` 划定每个窗口，本笔记本也按同一口径衡量它们将要构建的数据。下文分别输出股票代码数和这些代码所代表的证券数，以显示两种计数口径的差别。

# %%
surface = load_sp500_options_surface(start_date=START_DATE, end_date=END_DATE)
bars = load_sp500_daily_bars(start_date=START_DATE, end_date=END_DATE)
development = pl.col("timestamp") < pl.lit(HOLDOUT_START).str.to_date()
quotes = bars.filter(development).select(
    "timestamp", "symbol", "sec_id", "open", "close", "adj_factor"
)
summary = surface.filter(development)

assert not summary.select(pl.struct("symbol", "timestamp").is_duplicated().any()).item(), (
    "a stock carries more than one surface row on a session"
)
assert summary.select((pl.col(ATM_IV).drop_nulls() > 0).all()).item(), (
    "an implied volatility that is present is not positive"
)

solved = summary.select("timestamp", "symbol", ATM_IV).drop_nulls(ATM_IV)
panel = solved.join(quotes, ["timestamp", "symbol"]).sort([SECURITY, "timestamp"])
# 显示文字：`{panel['symbol'].n_unique()}` 个股票代码代表 `{panel[SECURITY].n_unique()}` 只证券，`{panel['timestamp'].n_unique():,}` 个交易日共有 `{len(panel):,}` 条股票日观测，日期从 `{panel['timestamp'].min()}` 至 `{panel['timestamp'].max()}`
# 曲面汇总表共 `{len(summary):,}` 行，其中 `{summary[ATM_IV].null_count():,}` 行因无报价或求解失败而缺少隐含波动率
print(
    f"{panel['symbol'].n_unique()} tickers standing for {panel[SECURITY].n_unique()} securities, "
    f"{len(panel):,} stock-sessions over "
    f"{panel['timestamp'].n_unique():,} sessions, {panel['timestamp'].min()} to "
    f"{panel['timestamp'].max()}\n"
    f"{summary[ATM_IV].null_count():,} of {len(summary):,} surface rows carry no implied "
    f"volatility, whether unquoted or unsolved"
)

# %% [markdown]
# 列出六百个股票代码，还不足以描述这些股票的特点。这里用来排序的是每股价格，因为 B.3 节要考察的是，按每股多少美分计费和按交易金额的百分比计费，为何会给同一股票池得出不同的成本排序，而差别恰恰来自股价。下表以每股五十美元、一百美元和二百五十美元为分界，列出各组的特征。
#
# 从表中可以读出三点。整个股票池的股价跨度接近三个数量级，因此，假定每股收取固定费用，对价格两端的股票有截然不同的影响。隐含波动率并不随股价单调变化：价格最低和最高的两组恰好是波动率最高的两组，因此，基于股价的成本模型并未在无形中按股价波动幅度筛选股票。此外，在这段时期内，各组有可用期权报价的交易日占比至多约为一半，这体现了 B.2 节将讨论的挂牌周期。

# %%
PRICE_CUTS = [50, 100, 250]
band = pl.col("price")
label = pl.when(band < PRICE_CUTS[0]).then(pl.lit(f"under {PRICE_CUTS[0]}"))
for low, high in zip(PRICE_CUTS, PRICE_CUTS[1:], strict=False):
    label = label.when(band < high).then(pl.lit(f"{low} to {high}"))
label = label.otherwise(pl.lit(f"{PRICE_CUTS[-1]} and over"))

n_sessions = quotes["timestamp"].n_unique()
by_security = panel.group_by(SECURITY).agg(
    pl.col("close").median().alias("price"),
    (pl.col(ATM_IV) * 100).median().alias("implied_vol"),
    pl.len().alias("stock_sessions"),
)
groups = (
    by_security.with_columns(label.alias("share_price"))
    .group_by("share_price")
    .agg(
        pl.len().alias("stocks"),
        pl.col("price").median().round(0).alias("median_price"),
        pl.col("implied_vol").median().round(1).alias("median_implied_vol_pct"),
        (pl.col("stock_sessions").median() / n_sessions * 100).round(0).alias("pct_of_sessions"),
        pl.col("stock_sessions").sum().alias("stock_sessions"),
    )
    .sort("median_price")
)
with pl.Config(tbl_rows=groups.height, tbl_cols=groups.width):
    display(groups)
# 显示文字：在 `{n_sessions:,}` 个交易日内，股票池中各股的股价中位数介于 `{by_security['price'].min():.2f}` 至 `{by_security['price'].max():.2f}` 之间
print(
    f"Share price across the universe {by_security['price'].min():.2f} to "
    f"{by_security['price'].max():.2f}, over {n_sessions:,} sessions"
)

# %% [markdown]
# <a id="b2-how-many-stocks-can-be-ranked-when-the-strategy-decides"></a>
#
# ### B.2 策略决策时有多少只股票可参与排名
#
# `setup.yaml::decision.cadence` 规定在每周最后一个交易日收盘时决策，因此股票池必须在这一时点可用。统计当日可参与排名的股票时，要考虑设计中假定的延迟：曲面汇总表描述的是其日期标记所对应的收盘状态，到下一个交易日才读取，而 `03_financial_features` 允许在数据短暂缺失时沿用前值。因此，下文先应用这一滞后期和允许沿用前值的期限，再进行计数。两者都以交易日计，而汇总表会跳过股票没有曲面数据点的交易日，所以必须先将面板对齐到交易日历，再应用这两项设置。如果按行数计算滞后，一个月前的值也会被当作仅滞后一个交易日的值。
#
# 可参与排名的股票数量会波动，原因在于期权挂牌日历，与股票本身无关。所有有期权上市的美国股票都有**月度**到期日，每月第三周一次，通常为当月第三个星期五；若当天休市，则提前至前一个交易日。流动性好的股票在其余大多数星期五还有**周度**到期日。只有当一只股票的某个期权到期日落入期限窗口时，该股票才会进入当天的汇总表。因此，当月度到期日落入该窗口时，整个股票池都符合条件；其余交易日则只有具备周度期权的股票符合条件。下图据此对决策日分组。判断到期日是否落入窗口，要以该数值记录时的交易日为准，而非决策日，因为两者相隔一个交易日，判断结果会有所不同。
#
# 期限窗口的宽度为十一个日历日，而月度到期日每月只有一个，因此窗口内每次最多只有一个月度到期日。断言表述的就是这个条件。

# %%
sessions = bars["timestamp"].unique().sort().to_list()
last_session = max(s for s in sessions if s < dt.date.fromisoformat(HOLDOUT_START))


def _monthly_expirations(first: dt.date, last: dt.date) -> set[dt.date]:
    # 中文说明
    # 每月第三周的到期日，如遇休市则提前至前一个交易日。
    """Third-week expirations, moved back to the previous session on a market holiday."""
    trading = set(sessions)
    dates, day = set(), first
    while day <= last:
        if day.weekday() == 4 and 15 <= day.day <= 21:
            expiry = day
            while expiry not in trading and expiry <= last_session:
                expiry -= dt.timedelta(days=1)
            dates.add(expiry)
        day += dt.timedelta(days=1)
    return dates


monthlies = _monthly_expirations(
    dt.date.fromisoformat(START_DATE), last_session + dt.timedelta(days=DTE_HIGH)
)
in_window = {
    day
    for day in sessions
    if any(day + dt.timedelta(days=k) in monthlies for k in range(DTE_LOW, DTE_HIGH + 1))
}
# 决策时读取的值记录于 IV_LAG 个交易日之前，因此应根据记录该值的交易日判断期权挂牌情况，
# 而非根据决策日判断；相应标记也随该值一同向后沿用。
listings = (
    pl.DataFrame({"timestamp": sessions})
    .sort("timestamp")
    .with_columns(pl.col("timestamp").is_in(in_window).shift(IV_LAG).alias("monthly_in_window"))
    .drop_nulls("monthly_in_window")
)
assert len({(d.year, d.month) for d in monthlies}) == len(monthlies), (
    "two monthly expirations fall in the same month"
)


# %% [markdown]
# 汇总表只在股票有曲面数据点的交易日才记录一行，因此没有形成完整的网格：同一只股票的相邻两行之间可能跳过整整几周。`iv_feature_lag` 和 `iv_forward_fill` 都以交易日为单位，因此应用这两项设置之前，要先将面板对齐到交易日网格。如果直接按原有行移位，最早一个月前的值也会被当作“滞后一个交易日”的值，而五个交易日的填充上限则会用在五行上，这五行的跨度可能远超五个交易日。
#
# 网格由股票日行情中每只**证券**实际交易的日期构成，`03_financial_features::on_session_grid` 正是按这一网格对曲面数据重新索引。这种构建方式能防止滞后取值和填充跨越股票代码易主的界限：两项操作都在各自的 `sec_id` 内执行，因此，已经终止交易的证券最后一次报价所对应的波动率，不会被带入后来使用该代码的公司的序列。

# %%
grid = quotes.select("timestamp", "symbol", SECURITY).join(
    summary.select("timestamp", "symbol", ATM_IV), on=["timestamp", "symbol"], how="left"
)
rankable = (
    grid.sort([SECURITY, "timestamp"])
    .with_columns(pl.col(ATM_IV).shift(IV_LAG).forward_fill(limit=IV_STALE).over(SECURITY))
    .drop_nulls(ATM_IV)
)
decisions = rankable.group_by(pl.col("timestamp").dt.truncate("1w")).agg(
    pl.col("timestamp").max().alias("decision_date")
)
entries = rankable.join(decisions, left_on="timestamp", right_on="decision_date").join(
    listings, on="timestamp"
)
# 月度到期日是否落入期限窗口取决于日期，与股票无关，
# 因此这里分出的是两组决策日，而不是把同一次统计的股票数拆成两部分。
breadth = (
    entries.group_by("timestamp")
    .agg(
        pl.col(SECURITY).n_unique().alias("n_stocks"),
        pl.col("monthly_in_window").first(),
    )
    .sort("timestamp")
)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.plot(breadth["timestamp"], breadth["n_stocks"], color=COLORS["silver_muted"], lw=0.6, zorder=1)
for monthly, color, name in (
    (False, COLORS["blue"], "only weekly expirations in the window"),
    (True, COLORS["amber"], "a monthly expiration in the window"),
):
    group = breadth.filter(pl.col("monthly_in_window") == monthly)
    ax.scatter(group["timestamp"], group["n_stocks"], s=9, color=color, label=name, zorder=2)
# 显示文字：配齐组合头寸所需的股票数
ax.axhline(
    BREADTH_FLOOR, color=COLORS["copper"], ls="--", lw=1.5, label="stocks the book has to fill"
)
ax.set_ylim(0, SETUP["universe"]["n_assets"])
# 显示文字：可参与排名的股票数
ax.set_ylabel("Stocks that can be ranked")
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.14))
# 显示文字：当月度到期日落入期限窗口时，可参与排名的股票数翻倍
# 显示文字：每周决策时同时具备滞后隐含波动率和股价的股票数
add_message_title(
    ax,
    "The universe doubles on the dates a monthly expiration is in reach",
    subtitle="Stocks with a lagged implied volatility and a share price, at each weekly decision",
)
# 显示文字：散点图显示从 2017 年至 2020 年底每个周度决策日可参与排名的股票数，纵轴上限为设定的股票池规模 633 只。散点落在两条互不相连的带状区域，中间没有散点。月度到期日落入期限窗口的那些日期，在整个样本期内形成一条略高于五百只股票的水平带。窗口内只有周度到期日的那些日期落在下方的带状区域，股票数从 2017 年的接近 210 只，在 2018 年初跃升至约 260 只，到 2020 年底逐渐回落至约 250 只。一条灰色细线按日期顺序连接各点，每当相邻两个决策日在月度周期中分属不同组时，连线便在两条带之间近乎垂直地往返。图底部的虚线标出组合需要配齐的二十个头寸，远低于两条带中的所有散点。
show_with_alt(
    fig,
    "Scatter of the number of stocks that can be ranked at each weekly decision date from 2017 "
    "to the end of 2020, on an axis running to the declared universe of 633. The points fall "
    "into two separate bands with nothing between them. Dates with a monthly expiration inside "
    "the maturity window sit in a flat band just above five hundred stocks for the whole sample. "
    "Dates carrying only weekly expirations sit in a lower band that starts near 210 in 2017, "
    "steps up to about 260 early in 2018 and drifts back to about 250 by the end of 2020. A thin "
    "grey line joins the points in date order and runs vertically between the two bands wherever "
    "consecutive decision dates fall on opposite sides of the monthly cycle. The dashed rule "
    "marking the twenty positions the book has to fill lies along the bottom of the chart, far "
    "below every point in either band.",
)

# %% [markdown]
# 可参与排名的股票数从未接近下限，因此数量并不制约这项策略。波动改变的是*哪些*股票能参与排名。在可选股票较少的日期，横截面约为整个股票池的一半，缺席的是流动性较差的那一半。因此，对各决策日的统计量取平均，实际上是在两个不同的股票池上求平均。允许沿用前值也无法弥合这一差距，因为股票较少的阶段持续得比允许沿用前值的期限更久。
#
# <a id="b3-what-a-trade-costs-and-what-a-move-is-worth"></a>
#
# ### B.3 交易成本有多高，股价变动幅度有多大
#
# `setup.yaml::costs.model` 声明按比例计费：每次往返交易的成本以基点表示，所有股票适用同一费率。参数扫描还保留了按股计费的对照方案，将每股佣金与以美分计的半买卖价差相加。因此，换算后的百分比取决于股价；同样一美分，占低价股股价的比例远高于高价股。
#
# 下图的曲线把按股计费的成本换算成比例计费所用的单位，每个点代表一只股票，按股价排列。带状区域覆盖设定的所有半买卖价差档位，从只收佣金的最低成本档一直到最高成本档。水平线表示同一只股票按比例计费时的成本。这里使用名义报价，不做拆股和分红调整，因为佣金以股票实际成交的价格为基准。

# %%
prices = (
    quotes.join(panel.select(SECURITY).unique(), on=SECURITY)
    .with_columns(
        (pl.col("open") * pl.col("adj_factor")).alias("adj_open"),
        (pl.col("close") * pl.col("adj_factor")).alias("adjusted"),
    )
    .sort([SECURITY, "timestamp"])
)
cost = (
    prices.group_by(SECURITY)
    .agg(pl.col("close").median().alias("price"))
    .with_columns(
        (2 * (min(HALF_SPREADS) + PER_SHARE) / pl.col("price") * 1e4).alias("cheapest"),
        (2 * (max(HALF_SPREADS) + PER_SHARE) / pl.col("price") * 1e4).alias("dearest"),
    )
    .sort("price", descending=True)
)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
rank = np.arange(len(cost))
ax.fill_between(rank, cost["cheapest"], cost["dearest"], color=COLORS["blue"], alpha=0.25)
# 显示文字：仅计佣金
ax.plot(rank, cost["cheapest"], color=COLORS["blue"], lw=1.2, label="commission only")
# 显示文字：设定的最大半买卖价差
ax.plot(rank, cost["dearest"], color=COLORS["amber"], lw=1.2, label="widest declared half-spread")
# 显示文字：设定的比例费率
ax.axhline(COST_BPS, color=COLORS["copper"], ls="--", lw=1.5, label="declared percentage cost")
ax.set_yscale("log")
# 显示文字：股票，按每股价格从高到低排列
ax.set_xlabel("Stocks, ordered from the highest share price to the lowest")
# 显示文字：往返交易成本（占股价的基点数，对数刻度）
ax.set_ylabel("Round-trip cost (bps of the share price, log scale)")
ax.legend(frameon=False, fontsize=8, loc="upper left")
# 显示文字：按股计费时，低价股的相对交易成本高出数个数量级
# 显示文字：设定的佣金与半买卖价差之和占各股报价中位数的比例
add_message_title(
    ax,
    "A per-share charge costs low-priced stocks orders of magnitude more",
    subtitle="Declared commission and half-spread over each stock's median quoted price",
)
# 显示文字：纵轴采用对数刻度，图上有两条上升曲线，两者之间以阴影填充。横轴每个位置代表一只股票，从左到右按股价从高到低排列。下方曲线表示仅计佣金的成本：起点接近零点零四个基点，在最初几只股票处陡升，随后在股票池中段缓慢上升，到最后约二十只股票处再次急升，终点约为三十个基点。上方曲线表示采用设定的最大半买卖价差时的成本，形状相同，数值约为下方曲线的三十倍，从接近一个基点升至略高于六百个基点。水平虚线标出设定的十三个基点。上方曲线在横轴约六分之一处穿过虚线，下方曲线则到最后几只股票处才与虚线相交，因此对股票池中的大多数股票而言，阴影带都横跨这条虚线。
show_with_alt(
    fig,
    "Two rising curves on a logarithmic vertical axis, one stock per horizontal position, "
    "ordered from the highest share price on the left to the lowest on the right, with the band "
    "between them shaded. The lower curve is the commission-only cost: it starts near four "
    "hundredths of a basis point, climbs steeply over the first few stocks, then rises gently "
    "across the middle of the universe and turns up sharply among the last twenty or so, ending "
    "around thirty. The upper curve is the widest declared half-spread and has the same shape "
    "about a factor of thirty higher, starting near one basis point and ending just above six "
    "hundred. The dashed horizontal rule at the declared thirteen basis points is crossed by the "
    "upper curve about a sixth of the way along and by the lower curve only among the last few "
    "stocks, so the shaded band straddles the rule across most of the universe.",
)

# %% [markdown]
# 成本带横跨这条水平线，两侧都有分布。因此，当股票池的股价差异这么大时，无论把每股费用定为多少美分，都无法在整个股票池中复现按比例收费的结果。这就是以按比例收费为主、以按股收费为辅的原因。两者对交易摩擦的假设不同，第 18 章会分别检验两种方案下的一系列成本设定，而不预先择一。
#
# 与成本相比较的是策略持仓期间本会经历的价格变动。计算变动幅度用的是实际开仓价和平仓价。`decision` 规定了这两个价格，`02_labels` 据此构建所有标签：按决策后的下一个交易日的复权开盘价建仓，按决策后第 $h$ 个交易日的复权收盘价平仓。决策日收盘比策略最早能成交的时点早一个交易日，因此，从决策日收盘价算起会把读取数据到执行交易之间的隔夜跳空也算进去，而这段时间策略还没有持仓。
#
# 统计范围有三项限制。首先，价格已针对拆股和分红做了复权处理，因此不会把公司行动算作价格变动。其次，每个窗口都限于同一证券标识，因此也不会把股票代码从一家公司转给另一家公司所造成的价格差算进去。最后，窗口必须在市场交易日日历上完整，仅看该证券的数据行还不够。假如一只股票停牌两周，两行相邻记录就会横跨这段空档，此时 $h$ 行并不等于 $h$ 个交易日。我们只在策略当日能够排名的股票上计算这些窗口，这才是问题所针对的总体：如果策略当天根本不可能持有某只股票，它的价格变动也就算不上策略错过的机会。开发期最后几个交易日没有窗口，因为这些窗口的终点会落入留出集。
#
# 图中画的是**超越概率曲线**，读图时看横轴上每个幅度值右侧的观测：曲线的高度就是变动幅度至少达到该值的比例。曲线与成本线交点的高度，就是变动幅度超过交易成本的比例。这里要分清它衡量的是什么：由于完全忽略了涨跌方向，它描述的是股价变动幅度的分布，并不代表策略能获得的收益。排名能否选中上涨的股票，是从第 7 章开始考察的问题。

# %%
# 交易日网格采用市场的交易日历，因此 `h` 统计的是交易日数，而不是保留下来的数据行数。
grid_sessions = pl.DataFrame({"timestamp": sessions}).sort("timestamp").with_row_index("session")
held = prices.join(grid_sessions, on="timestamp").sort([SECURITY, "session"])
entry = pl.col("adj_open").shift(-1).over(SECURITY)
returns = (
    held.with_columns(
        *[
            pl.when(
                (pl.col("session").shift(-h).over(SECURITY) - pl.col("session") == h) & (entry > 0)
            )
            .then((pl.col("adjusted").shift(-h).over(SECURITY) / entry - 1).abs() * 1e4)
            .alias(f"h{h}")
            for h in HORIZONS
        ]
    )
    .join(rankable.select("timestamp", SECURITY), ["timestamp", SECURITY])
    .sort([SECURITY, "session"])
)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
for h, color in zip(HORIZONS, (COLORS["blue"], COLORS["amber"]), strict=True):
    magnitude, fraction = exceedance_curve(returns[f"h{h}"].drop_nulls().to_numpy())
    # 显示文字：`{h}` 个交易日的变动幅度
    ax.plot(magnitude, fraction, color=color, lw=1.6, label=f"{h}-session move")
# 显示文字：设定的往返交易成本
ax.axvline(COST_BPS, color=COLORS["copper"], ls="--", lw=1.5, label="declared round trip")
ax.set_xscale("log")
ax.set_xlim(1, 20_000)
# 显示文字：绝对变动幅度（基点，对数刻度）
ax.set_xlabel("Absolute move (bps, log scale)")
# 显示文字：变动幅度至少达到该值的比例
ax.set_ylabel("Fraction of moves at least this large")
ax.legend(frameon=False, fontsize=8, loc="lower left")
# 显示文字：在两个持有期内，股价变动幅度几乎都超过了设定的往返交易成本
# 显示文字：股票可参与排名的交易日上，收益率绝对值达到各阈值的比例
add_message_title(
    ax,
    "Moves at both horizons clear the declared round trip almost always",
    subtitle="Exceedance of absolute returns on the sessions that can be ranked",
)
# 显示文字：图中有两条超越概率曲线，横轴表示以基点计的绝对变动幅度，采用对数刻度，范围从一到两万。每条曲线的高度表示变动幅度至少达到相应横轴值的比例。因此，两条曲线在左侧都平稳地从一开始，在数百基点的区间内下降，到略高于一千基点时降至零。十个交易日的曲线始终高于五个交易日的曲线，表示在每个幅度阈值上，较长持有期出现至少这么大变动的比例都更高。竖直虚线标出设定的十三个基点往返交易成本，远在两条曲线开始下降的位置左侧，因此两条曲线与虚线相交时都仍接近一。
show_with_alt(
    fig,
    "Two exceedance curves on a logarithmic horizontal axis of absolute move size in basis "
    "points, the axis running from one to twenty thousand. Each gives the fraction of moves at "
    "least as large as the magnitude beneath it, so both start flat at one on the left, fall "
    "away through the hundreds, and reach zero a little past a thousand. The ten-session curve "
    "lies above the five-session one throughout, meaning larger moves at every magnitude. The "
    "dashed vertical rule at the declared thirteen basis point round trip sits far to the left "
    "of where either curve begins to fall, so both are still close to one where they cross it.",
)

# %% [markdown]
# <a id="b4-how-much-of-the-ranking-is-left-at-the-next-decision"></a>
#
# ### B.4 到下一个决策日，排名还能保留多少
#
# 只有当一个决策日的数据到下一个决策日仍有参考价值时，每周重新排名才值得为此交易。`mapping.entry_logic` 依据股票在横截面上的*名次*采取行动，而不是依据其隐含波动率的高低。两者有别：所有股票的波动率可以一起上升，彼此的排序却丝毫不变。因此，要衡量的是排序。
#
# 具体做法是先在一个决策日给股票排名，隔若干个决策日再排一次，然后只取两天都参与排名的股票，计算两次排序的相关系数。以间隔周数为横轴画出相关系数，就能看出原有排序保留了多少，其余部分又以多快的速度发生变化。
#
# 之所以这样计算，而不逐只股票计算其历史序列的自相关，原因见 B.2 节。计算单只股票的自相关需要该股有连续报价，而在可排名股票较少的日期，股票池中超过三分之二的股票没有出现在汇总表中。因此，那种算法只能回答少数始终有报价的股票表现如何，反而会舍弃所有真正受到期权挂牌周期影响的股票。比较两次排序时，只要一只股票在这两个日期都有数据，就能纳入计算，没有哪只股票会被永久排除。阴影区域显示不同日期组合的结果相差多大，零值附近的色带则表示，对于这么多只股票，两个互不相关的排序也可能产生多大的相关系数。

# %%
persistence = cross_sectional_persistence(
    entries,
    time_col="timestamp",
    entity_col=SECURITY,
    value_col=ATM_IV,
    max_lags=PERSISTENCE_WEEKS,
)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
# 显示文字：无关排序之间相关系数的预期范围
ax.axhspan(
    -persistence["band"][0],
    persistence["band"][0],
    color=COLORS["copper"],
    alpha=0.3,
    zorder=1,
    label="range expected from unrelated orderings",
)
# 显示文字：各日期组合的第 10 至第 90 百分位数
ax.fill_between(
    persistence["lag"],
    persistence["rho_p10"],
    persistence["rho_p90"],
    color=COLORS["blue"],
    alpha=0.15,
    zorder=2,
    label="10th to 90th percentile across pairs of dates",
)
# 显示文字：各日期组合的平均值
ax.plot(
    persistence["lag"],
    persistence["rho"],
    color=COLORS["blue"],
    lw=1.6,
    marker="o",
    ms=4,
    zorder=3,
    label="average across pairs of dates",
)
ax.set_ylim(0, 1.02)
ax.set_xticks(persistence["lag"].to_list())
# 显示文字：两次排名相隔的决策期数
ax.set_xlabel("Decision dates between the two rankings")
# 显示文字：两次排序的相关系数
ax.set_ylabel("Correlation between the two orderings")
ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.16))
# 显示文字：一周后，原有排序大体保留
# 显示文字：不同决策日之间隐含波动率排序的相关系数
add_message_title(
    ax,
    "Most of the ranking is still there a week later",
    subtitle="Correlation of the implied volatility ordering between decision dates",
)
# 显示文字：带标记的折线显示两次隐含波动率排序之间的相关系数。横轴是两次排名相隔的决策期数，从一到八，纵轴从零到一。间隔一周时，相关系数略高于十分之九，前四周下降最快，随后在余下区间趋于平稳，接近四分之三。阴影带表示各日期组合的第十至第九十百分位数。间隔一周时色带几乎看不见，随后随间隔延长而变宽，到八周时大约覆盖 0.68 至 0.83。图底部的另一条阴影带上沿约为 0.11，表示对于这么多只股票，两个无关排序之间相关系数的预期范围。无论间隔多久，曲线都远高于这条色带。
show_with_alt(
    fig,
    "Line with markers showing the correlation between two implied volatility orderings against "
    "the number of decision dates separating them, from one to eight, on a vertical axis from "
    "zero to one. It starts a little above nine tenths at one week, falls fastest over the first "
    "four weeks, and then flattens near three quarters for the rest of the axis. A shaded band "
    "gives the tenth to ninetieth percentile across pairs of dates; it is barely visible at one "
    "week and widens with the lag, spanning roughly 0.68 to 0.83 by eight. A second shaded band "
    "along the bottom of the axis, reaching about 0.11, is the range expected between unrelated "
    "orderings of this many stocks, and the curve stays far above it at every lag.",
)

# %% [markdown]
# <a id="b5-move-size-against-cost"></a>
#
# ### B.5 价格变动幅度与交易成本的比较
#
# 三个数字概括了 B.3 和 B.4 节的图示结果。第一个是主要持有期内绝对变动幅度的中位数，以设定的往返交易成本的倍数表示，说明典型的价格变动幅度相当于典型成本的多少倍。第二个是变动幅度超过该往返成本的比例，也就是超越概率曲线与成本线交点的纵坐标。第三个是到下一个决策日，原有排序还保留了多少。
#
# 这三个数字都不能说明策略能够获利。无论股价上涨还是下跌，只要幅度相同，统计时就同等对待，但上涨有利于多头头寸，下跌则对其不利。它们排除的是这样一种情形：典型的价格变动幅度连建立头寸的成本都抵不过，导致策略设计从一开始就不可行。

# %%
primary = f"h{PRIMARY_HORIZON}"
median_move, above_cost = (
    returns.drop_nulls(primary)
    .select(pl.col(primary).median(), (pl.col(primary) > COST_BPS).mean().alias("share"))
    .row(0)
)
one_week = persistence.filter(pl.col("lag") == 1)["rho"][0]
# 显示文字：`{PRIMARY_HORIZON}` 个交易日的变动幅度中位数为 `{median_move:.0f}` 个基点，相当于设定的往返交易成本的 `{median_move / COST_BPS:.0f}` 倍；该成本为 `{COST_BPS}` 个基点，变动幅度超过它的比例为 `{above_cost:.3f}`
# 改为按股收费，同一笔往返交易的成本从股价最高股票的 `{cost['cheapest'].min():.2f}` 个基点到股价最低股票的 `{cost['dearest'].max():.0f}` 个基点不等
# 原排序与下一个决策日排序的相关系数为 `{one_week:.2f}`，与后续排序的相关系数为 `{persistence['rho'][-1]:.2f}`（相隔 `{PERSISTENCE_WEEKS}` 个决策期）
print(
    f"Median {PRIMARY_HORIZON}-session move {median_move:.0f} bps, {median_move / COST_BPS:.0f}x "
    f"the declared {COST_BPS} bps round trip, and {above_cost:.3f} of moves are larger than it\n"
    f"Priced per share instead, the same round trip runs from {cost['cheapest'].min():.2f} bps on "
    f"the most expensive stock to {cost['dearest'].max():.0f} bps on the cheapest\n"
    f"The ranking correlates {one_week:.2f} with itself one decision date later, "
    f"{persistence['rho'][-1]:.2f} after {PERSISTENCE_WEEKS}"
)

# %% [markdown] tags=["results"]
# 五个交易日的绝对变动幅度中位数为 209 个基点，是设定的 13 个基点往返交易成本的十六倍，变动幅度超过该成本的比例为 0.965。改为按股收费，同一笔往返交易的成本从股价最高股票的 0.04 个基点到股价最低股票的 619 个基点不等。隐含波动率排序与下一个决策日排序的相关系数为 0.92，相隔八个决策期时为 0.75。

# %% [markdown]
# <a id="c-design-decisions"></a>
#
# ## C. 设计决策
#
# 前面各节给出了证据。本节将这些证据与 `setup.yaml` 中记录的选择对应起来，说明每项选择的依据。
#
# <a id="c1-when-to-decide-and-when-to-trade"></a>
#
# ### C.1 何时决策，何时交易
#
# `setup.yaml::decision.snapshot` 规定在周五收盘时读取数据，`decision.execution_delay` 规定在下周一开盘时成交。与配套的卖出期权案例不同，本策略交易股票，而股票有开盘集合竞价。因此，周五收盘时作出决策后，最早可以按周一开盘价成交，不必等到再次收盘。`decision.iv_feature_lag` 也基于同样的时序考虑：波动率曲面汇总表反映其时间戳所对应的收盘情况，不会在该时点之前发布。因此，排名采用上一个交易日的数值，不可能读到决策时尚不存在的数据。
#
# B.4 节的结果支持按周而非按日调仓。一周后原有排序大体保留，所以每日调仓意味着为几乎没有变化的横截面排序再次支付买卖价差。但几周之内，排序的变化就已足够大，按月调仓又会依据过时的排名交易。
#
# <a id="c2-what-would-send-this-design-back"></a>
#
# ### C.2 哪些结果意味着需要重新设计
#
# 只有当某些结果足以叫停设计时，可行性研究才有意义。有三种结果足以叫停本设计，每一种都要在能取得相应证据的环节检验，无须集中在这里。
#
# 本笔记本能够检出的是成本问题：如果股价的典型变动幅度不超过往返交易成本，再好的排名也无济于事。B.5 节衡量的就是这一点。第 18 章会针对回测中实际执行的交易重复这项检验，遍历两种收费方案下的成本设定，而不预设其中一种。
#
# 另外两项涉及策略的表现，而非数据本身的属性，现阶段都无法得出结论。第 7 章考察排名与随后的收益率究竟有没有关系。
#
# 本案例特有的问题是：期权市场反映的预期，是否比免费可得的历史股价提供更多信息？后续环节也未能回答这个问题。从第 11 章开始，所有模型都同时使用期权衍生特征和价格衍生特征进行拟合。因此，这些环节报告的是，在两类特征都可用时，每一列特征对模型有多大贡献，无法说明同一模型仅使用价格特征时会有怎样的表现。要区分两类特征的作用，需要去掉期权特征再拟合一次，而本案例没有任何笔记本这样做。[`13_model_analysis`](13_model_analysis.ipynb) 在这组数据上比较了各模型族，也指出其特征重要性排名存在同样的局限。
#
# <a id="c3-what-the-strategy-does-with-the-ranking"></a>
#
# ### C.3 策略如何使用排名
#
# `setup.yaml::mapping.class` 以相同权重持有排名靠前股票的多头头寸。本例关注的是信号，只做多可以避开借券和寻找券源的摩擦，等权配置则避免在待检验的优化之上再叠加一层优化。第 17 章以此为基准，逐一检验不同的配置方法。

# %% [markdown]
# <a id="d-walk-forward-structure"></a>
#
# ## D. 滚动前推结构
#
# <a id="d1-how-much-an-evaluation-has-to-spend"></a>
#
# ### D.1 有多少观测可用于评估
#
# 按股票和交易日组织的面板看似庞大，但每周只决策一次的策略不能把每一行都当作一次独立机会。可用于评估的是决策日，而 B.4 节说明，即使是决策日，提供的信息也少于其数量所暗示的水平：相邻两周对同一批股票给出的排序几乎相同，因此并非独立抽样。

# %%
# 显示文字：交易日数 `{SESSIONS}` | 决策日数 `{len(breadth):,}` | 每个决策日的股票数为 `{breadth['n_stocks'].min()}` 至 `{breadth['n_stocks'].max()}`，中位数为 `{breadth['n_stocks'].median():.0f}`
# 股票数低于组合所需的 `{BREADTH_FLOOR}` 只的决策日有 `{breadth.filter(pl.col('n_stocks') < BREADTH_FLOOR).height}` 个，共 `{len(breadth)}` 个决策日
print(
    f"Trading sessions {SESSIONS} | decision dates {len(breadth):,} | stocks per decision date "
    f"{breadth['n_stocks'].min()} to {breadth['n_stocks'].max()}, median "
    f"{breadth['n_stocks'].median():.0f}\n"
    f"Below the {BREADTH_FLOOR} the book needs on "
    f"{breadth.filter(pl.col('n_stocks') < BREADTH_FLOOR).height} of {len(breadth)} decision dates"
)

# %% [markdown]
# <a id="d2-the-folds"></a>
#
# ### D.2 滚动前推的各折
#
# 先用一段历史数据拟合模型，再用紧随其后的时段评估模型，然后将这两个时段一起向前滚动，重复这一过程。每一对先拟合、后评估的时段构成**一折**。这种评估方法称为**滚动前推**，因为划分始终沿时间向前推进。
#
# 评估是否可靠，取决于一个细节。接近训练期末尾时建立的头寸，其标签要用训练期结束后的价格计算。因此，如果紧接训练期的下一个交易日就开始验证，就会用模型已部分见过的结果给模型打分。解决办法是在训练期和验证期之间留出间隔，长度至少要覆盖从决策到结果确定所需的时间。这种隔离处理称为**清除**。间隔长度取自 `labels.buffer`，由 `generate_cv_splits` 按 `evaluation.calendar` 指定的日历以交易日计数。
#
# 传给划分器的是面板中实际出现的交易日，即至少有一只股票既成功求出了隐含波动率，又有股价的日期。后续环节也以这条时间线构建各折，因为它们读取的标签文件按同一组日期写入。由于计算远期收益率需要用到后续交易日，标签文件比样本终点提前一个预测期结束。划分器按时间顺序为各折编号，因此折 0 在前，折 1 的末端靠近留出集。图中按从早到晚的顺序绘制各折，并用划分器给出的编号标注，因此编号随日期递增。后续各环节输出的也是同一组编号。
# 图中直接使用划分器返回的边界，没有重新计算。
#
# 与按年计的训练期相比，清除间隔很短，只有沿交易日时间线逐日计数，才能确认其长度符合缓冲期设定。三条断言分别核对间隔长度、折数，以及所有验证窗口是否都在留出集之前结束。

# %%
splits = generate_cv_splits(
    panel.select("timestamp"),
    case_study_id=CASE_STUDY_ID,
    label_buffer=LABEL_BUFFER,
    outcome_horizon=SETUP["labels"]["horizons"][PRIMARY_LABEL],
    date_col="timestamp",
)

grid = np.sort(panel["timestamp"].unique().to_numpy())
purge_gaps = {
    int(((grid > np.datetime64(s["train_end"])) & (grid < np.datetime64(s["val_start"]))).sum())
    for s in splits
}
last_val = max(split["val_end"] for split in splits)
assert len(splits) == SETUP["evaluation"]["n_splits"], "fold count differs from setup.yaml"
assert last_val < np.datetime64(HOLDOUT_START), "a fold reaches into the holdout"
assert purge_gaps == {BUFFER_SESSIONS}, "a purge gap is not the declared label buffer"
# 显示文字：共 `{len(splits)}` 折 | 各边界的清除间隔均为 `{min(purge_gaps)}` 个交易日，取自 labels.buffer `{LABEL_BUFFER}` | 最后一个验证期结束于 `{last_val.date()}`，早于留出集起始日 `{HOLDOUT_START}`
print(
    f"{len(splits)} folds | purge gap {min(purge_gaps)} sessions at every boundary, from "
    f"labels.buffer {LABEL_BUFFER} | last validation ends {last_val.date()}, before the holdout "
    f"opens on {HOLDOUT_START}"
)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
fold_timeline(ax, splits, holdout=(HOLDOUT_START, HOLDOUT_END))
ax.set_xlabel("Session")
# 显示文字：两折依次向前滚动，均在留出集开始前结束
# 显示文字：边界取自 generate_cv_splits 的返回结果，每折的训练期与验证期之间均留有清除间隔
add_message_title(
    ax,
    "Both folds roll forward and end before the holdout opens",
    subtitle="Boundaries as generate_cv_splits returned them; the purge gap separates each pair",
)
# 显示文字：时间线上每行表示滚动前推的一折，按从早到晚的顺序排列，并标出划分器分配的折号，因此折号从上到下递减。每行先是表示两年训练期的条形，随后是表示一年验证期的条形。折 1 从 2017 年初训练至 2018 年末，在 2019 年全年验证。折 0 从 2018 年初训练至 2019 年末，在 2020 年全年验证，两个时段都比上一行推后一年。每折训练期与验证期之间有十个交易日的清除间隔，在此比例尺下太窄，看不出条形之间的空隙。阴影标出了覆盖 2021 年的留出集，两折的条形都没有延伸到该区域。
show_with_alt(
    fig,
    "Timeline with one row per walk-forward fold, drawn earliest first and labelled with the "
    "fold number the splitter assigned, so the labels count down. Each row carries a two-year "
    "training bar followed by a one-year validation bar. Fold 1 trains from the start of 2017 "
    "to the end of 2018 and validates through 2019; fold 0 trains from the start of 2018 to the "
    "end of 2019 and validates through 2020, each shifted one year later than the row above it. "
    "The ten sessions of purging between each pair are too narrow to separate the bars at this "
    "scale. A shaded holdout region covers 2021 and neither fold's bars reach it.",
)

# %% [markdown]
# <a id="e-what-this-notebook-hands-on"></a>
#
# ## E. 本笔记本向后续环节提供什么
#
# 没有输出。如 B.2 节所示，哪些股票进入股票池取决于期权的实际挂牌情况，因此没有供后续环节筛选的资格表。`03_financial_features` 在相同的时间窗口内调用相同的两个加载器，就能重建同一股票池。

# %% [markdown]
# <a id="f-what-the-evidence-says-about-each-setting"></a>
#
# ## F. 各项设置的依据
#
# 下表每行对应一项设置，列出其依据，以及读者使用自己的数据时应在什么情况下作出不同选择。
#
# | 设置 | 依据 | 何时应改变选择 |
# |---|---|---|
# | `universe.n_assets` | B.2 节，各决策日可参与排名的股票数 | 某个决策日的股票数降至接近组合所需的持仓数 |
# | `decision.cadence` | B.3 节的变动幅度分布，B.4 节的排序持续时间 | 排序在一周内就被替换，或价格变动幅度不再超过往返交易成本 |
# | `costs.model` | B.3 节，按股收费的成本带与按比例收费的水平线的比较 | 能够取得各只股票的实测买卖价差，此时按股收费应从辅助方案改为主要方案 |
# | `evaluation.n_splits` | D.1 节的决策日数，D.2 节的各折边界 | 留出集之前的开发期已容纳不下这些折 |

# %%
thin = breadth.filter(pl.col("n_stocks") < BREADTH_FLOOR)
# 显示文字：universe.n_assets `{SETUP['universe']['n_assets']}`，共有 `{panel[SECURITY].n_unique()}` 只证券成功求出隐含波动率，每个决策日有 `{breadth['n_stocks'].min()}` 至 `{breadth['n_stocks'].max()}` 只可参与排名；低于组合所需的 `{BREADTH_FLOOR}` 只的日期有 `{thin.height}` 个，共 `{len(breadth)}` 个日期
# decision.cadence `{SETUP['decision']['cadence']}` | decision.execution_delay `{SETUP['decision']['execution_delay']}` | labels.primary `{PRIMARY_LABEL}` | labels.buffer `{LABEL_BUFFER}`
# costs.model `{SETUP['costs']['model']}`，成本为 `{COST_BPS}` 个基点；同一笔往返交易若按股收费，在整个股票池中的成本为 `{cost['cheapest'].min():.2f}` 至 `{cost['dearest'].max():.0f}` 个基点
# evaluation.n_splits `{SETUP['evaluation']['n_splits']}`，实际生成 `{len(splits)}` 折，最后一个验证期结束于 `{last_val.date()}`，未使用留出集
print(
    f"universe.n_assets {SETUP['universe']['n_assets']}, {panel[SECURITY].n_unique()} securities "
    f"quoted a solved implied volatility, {breadth['n_stocks'].min()} to "
    f"{breadth['n_stocks'].max()} of them per decision date, below the {BREADTH_FLOOR} the book "
    f"needs on {thin.height} of {len(breadth)} dates\n"
    f"decision.cadence {SETUP['decision']['cadence']} | decision.execution_delay "
    f"{SETUP['decision']['execution_delay']} | labels.primary {PRIMARY_LABEL} | labels.buffer "
    f"{LABEL_BUFFER}\n"
    f"costs.model {SETUP['costs']['model']} at {COST_BPS} bps; the same round trip charged per "
    f"share spans {cost['cheapest'].min():.2f} to {cost['dearest'].max():.0f} bps across the "
    f"universe\n"
    f"evaluation.n_splits {SETUP['evaluation']['n_splits']}, generated {len(splits)}, last "
    f"validation ends {last_val.date()}, holdout untouched"
)

# %% [markdown] tags=["results"]
# 开发期内，599 只证券曾以 609 个股票代码交易，并有成功求出的隐含波动率。设定的股票池有 633 只股票，每个决策日可参与排名的有 213 至 503 只，始终远高于组合所需的 20 只。设定的往返交易成本为 13 个基点，同一笔交易若改为按股收费，成本则从 0.04 到 619 个基点不等。共生成两折，最后一个验证期结束于 2020-12-23，各训练期与验证期之间均留出十个交易日的清除间隔。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **占位值不是测量结果。** 如果数据供应商用一个哨兵值标记计算失败，排序时仍会把它当作有效数字，因为删除缺失值并不会将它删掉。在用这一列做任何计算之前，先弄清文件如何记录计算失败，并在加载器中统一处理，让所有读取方得到一致的结果。
# 2. **在策略实际决策的日期统计股票池规模。** 如果股票池成员由挂牌日历而非流动性规则决定，股票数量就会因策略无法控制的因素而周期性波动；对所有交易日取平均会掩盖这一点。
# 3. **用实际收费的单位表示成本。** 按股收费与按成交额的一定比例收费，对交易摩擦作出了不同的假设。对于股价横跨三个数量级的股票池，两种方案得出的成本排序差异很大。
# 4. **衡量策略决策依据的持续性。** 对于按排名交易的策略，要衡量的是不同证券之间的排序，而非单只证券的数值水平。计算两次排序的相关系数，可以纳入时而出现、时而缺席的证券，计算单只证券历史序列的自相关则做不到这一点。
# 5. **针对拆股和分红调整价格，并将计算限定在同一证券标识内**，以免将公司行动当作价格变动计入收益率分布。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 开发期为四年。由于排序的持续性衰减缓慢，独立观测数少于决策日数所暗示的水平。
# - 这里的成本包括设定的佣金和半价差。衡量市场冲击需要知道头寸规模，这一项在成本分析阶段纳入。
# - B.3 节统计的是不分涨跌方向、也不附加条件的价格变动幅度。本节的结果无法说明排名能否选中上涨的股票，这要从第 7 章开始检验。
# - 隐含波动率取自剩余期限落在指定窗口内的合约，而非剩余期限固定的合约。因此，这一序列既受待测波动率变化的影响，也会随合约到期日的切换而变化。
#
# **下一步**：在这一开发期内，按设定的预测期构建标签。
