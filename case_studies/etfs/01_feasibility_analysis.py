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
# <a id="etfs-feasibility-analysis"></a>
#
# # ETF：可行性分析
#
# 构建交易策略之前，先要问数据能否支撑这项尝试。本笔记本专门回答这个问题，不拟合模型，也不作预测。
#
# 要检验的策略见 `config/setup.yaml`。它交易交易所交易基金，每月排名一次，持有排名最高的基金。该文件说明策略交易哪些基金、其中哪些基金的流动性足以持仓、多久调仓一次、每次交易的假设成本，以及如何将历史数据分为拟合和测试两部分。本笔记本用数据逐一核查这些假设，并报告结果。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本篇后，你将能够：
#
# - 只用某日之前已经存在的信息，判断策略当天允许持有哪些基金，并统计每个调仓日能选多少只。
# - 把按每股多少美分报价的佣金换算为可在价格悬殊的基金之间比较的成本。
# - 从一张图上读出价格变动幅度大于相应交易成本的比例。
# - 在每只基金内部计算相关性，衡量一个月的收益能延续多少到下个月；不要把一百只基金首尾相接拼成一条序列。
# - 检查步进式划分能否在已有的历史样本内实施，并确认测试期的数据未被读入评估。
#
# <a id="book-reference"></a>
#
# ## 书中对应内容
#
# 对应第 6 章第 6.2–6.6 节。本笔记本读取基金日度价格及 `config/setup.yaml`，写出后两份笔记本筛选数据时使用的资格表。
#
# <a id="prerequisites"></a>
#
# ## 先决条件
#
# 除下文定义的内容外，无需其他先修知识。即使读者从未交易过基金，也未为步进评估划分过样本，都可以在这些概念首次出现时找到解释。

# %%
# 中文说明
# ETF 案例研究：可行性分析。
"""ETF Case Study - Feasibility Analysis."""

import re

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import yaml
from IPython.display import display

from case_studies.utils.feasibility import exceedance_curve, fold_timeline, panel_acf
from case_studies.utils.warning_policy import apply_notebook_warning_policy
from data import load_etfs, load_etfs_unadjusted
from utils.cv_splits import generate_cv_splits
from utils.paths import get_case_study_dir
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

apply_notebook_warning_policy()

# %% tags=["parameters"]
CASE_STUDY_ID = "etfs"
START_DATE = "2006-01-01"
END_DATE = "2025-12-31"
ADV_THRESHOLD = 10e6
MIN_SESSIONS_PER_YEAR = 200

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 策略的全部假设均在 `config/setup.yaml` 中声明。本笔记本直接读取这些值，省去重复录入，二者自然保持一致。这里重要的设置有四组，下文将检验每一组所决定的事情。
#
# **历史如何划分。** 样本从 2006 年延续到 2025 年底。最后两年为*留出期*：设计策略时不查看这段历史，最终评估时得到的就不是在同一份数据上反复调优后的预演。本笔记本的所有计算都使用更早的那部分，即开发期。边界由 `holdout_start` 给出。
#
# **策略交易什么。** `setup.yaml` 列出 100 只基金。并非所有基金在所有时候都可交易：只有上一年交易量足够大的基金才能获准进入当年投资范围，B.2 节会解释并应用这条规则。策略只持有领先者，最多 20 只，因此每个再平衡日至少需要 20 只合格基金。该下限来自之后要搜索的组合规模网格，未另外增加假设。
#
# **假设交易成本是多少。** 成本有两项，都按每股多少美元报价：经纪商佣金，以及买方愿付价格与卖方愿收价格之差的一半。B.3 节将它们换算成可在不同基金之间比较的成本。
#
# **预测什么。** 本策略预测未来 21 个交易日的收益，约为一个月；另一变体预测未来 5 个交易日的收益。21 个交易日是主要期限，同时决定再平衡频率以及训练集和验证集之间必须留出的间隔。
#
# 策略依赖的一个数值未在 `setup.yaml` 中以机器可读的形式提供。基金必须超过的日成交额下限，只在 `universe.eligibility_note` 的文字说明中出现。因此我们将它设在上面的参数单元，B.2 节将说明其用途。

# %%
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
SETUP = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())

HOLDOUT_START = str(SETUP["evaluation"]["holdout_start"])
HOLDOUT_END = str(SETUP["evaluation"]["holdout_end"])
PRIMARY_LABEL = SETUP["labels"]["primary"]
LABEL_BUFFER = SETUP["labels"]["buffer"]
DECLARED_ASSETS = set(SETUP["universe"]["assets"])
BREADTH_FLOOR = max(SETUP["backtest"]["sweep"]["top_k_grid"][PRIMARY_LABEL])
PER_SHARE = SETUP["costs"]["per_share"]
HALF_SPREADS = SETUP["costs"]["asset_spreads"]
DEFAULT_HALF_SPREAD = SETUP["costs"]["default_half_spread_usd"]
LABELS = [PRIMARY_LABEL, *SETUP["labels"]["variants"]]
HORIZONS = sorted(int(re.search(r"(\d+)d$", n).group(1)) for n in LABELS)
PRIMARY_HORIZON = int(re.search(r"(\d+)d$", PRIMARY_LABEL).group(1))

# 显示文字：样本：`{START_DATE}` 至 `{END_DATE}`
print(f"Sample: {START_DATE} to {END_DATE}")
# 显示文字：下文统一使用的开发期：`{START_DATE}` 至 `{HOLDOUT_START}`
print(f"  Development period, used everywhere below:  {START_DATE} to {HOLDOUT_START}")
# 显示文字：本笔记本不读取的留出期：`{HOLDOUT_START}` 至 `{HOLDOUT_END}`
print(f"  Holdout, not read by this notebook:         {HOLDOUT_START} to {HOLDOUT_END}")
# 显示文字：投资范围：声明了 `{len(DECLARED_ASSETS)}` 只基金
print(f"Universe: {len(DECLARED_ASSETS)} funds declared")
# 显示文字：最多同时持有 `{BREADTH_FLOOR}` 只，因此每个再平衡日至少需要 `{BREADTH_FLOOR}` 只合格基金才能配满组合
print(
    f"  Up to {BREADTH_FLOOR} held at once, so at least {BREADTH_FLOOR} must be admitted on a "
    f"rebalancing date to fill the book"
)
# 显示文字：上一年的日均成交额需达到 `{ADV_THRESHOLD / 1000000.0:.0f}` 百万美元，才能获准进入今年的投资范围
print(
    f"  Admitted to a year after averaging ${ADV_THRESHOLD / 1e6:.0f}M of daily turnover in the "
    f"year before"
)
# 显示文字：假设成本：佣金为每股 `{PER_SHARE}` 美元，按流动性分层的半价差为每股 `{min(HALF_SPREADS.values())}` 至 `{DEFAULT_HALF_SPREAD}` 美元
print(
    f"Assumed cost: ${PER_SHARE} per share in commission, plus a half-spread of "
    f"${min(HALF_SPREADS.values())} to ${DEFAULT_HALF_SPREAD} per share by liquidity tier"
)
# 显示文字：预测期限：向前 `{' and '.join((f'{h} sessions' for h in HORIZONS))}`；主要期限为 `{PRIMARY_HORIZON}` 个交易日，并决定再平衡频率
print(
    f"Forecast horizons: {' and '.join(f'{h} sessions' for h in HORIZONS)} ahead; "
    f"{PRIMARY_HORIZON} sessions is the primary horizon and sets the rebalancing frequency"
)

# %% [markdown]
# <a id="a-orientation"></a>
#
# ## A. 背景
#
# <a id="what-an-exchange-traded-fund-is"></a>
#
# ### 什么是交易所交易基金
#
# 交易所交易基金持有一组资产，例如某个指数的成分股、一篮子债券，或金库里的黄金；它发行自己的基金份额，份额可以像普通股票一样在交易所买卖。购买一份基金，就间接拥有其所持资产的一小部分。交易者可以在交易时段按交易所当时报价买入或卖出，无需向基金管理人申购或赎回。这样的组合因此具有可操作性：无论要配置日本股票、投资级债券还是黄金，都可以通过同一类工具，在同一账户里用同样的订单类型下单。
#
# 策略交易的一百只基金覆盖了投资者通过这种方式能持有的大多数资产，包括宽基股票指数、指数内的行业板块、单个国家市场、政府及公司债券、货币、大宗商品，以及高股息或低波动等按规则选出的篮子。
#
# <a id="why-ranking-funds-is-a-strategy-at-all"></a>
#
# ### 为什么给基金排序也能构成策略
#
# 策略不对某个单一市场作方向判断。它每月按某项近期表现指标给所有允许持有的基金排序，买入榜首基金，卖出跌出入选区间的持仓。它押注的是排序具有延续性：本月接近榜首的基金，下月表现高于平均水平的可能性更大。这是否成立，是第 7 章及后续内容要回答的问题。这里先问现有数据是否足以开展这项尝试。
#
# 这类策略更看重选择面有多广。手上只有 5 只基金，却要挑出 20 只，根本无从选择。因此，比起某一只基金的报价有多充分，更重要的是有多少基金同时有报价。
#
# <a id="the-three-questions-this-notebook-asks"></a>
#
# ### 本笔记本的三个问题
#
# 1. **在策略实际交易时，投资范围是否够用？** 每月调仓一次，所以每个调仓日都必须有足够多可交易基金来配满组合。
# 2. **典型的价格变动是否值得支付交易成本去捕捉？** 每一轮买入再卖出都要支付佣金并跨越买卖价差，两边各支付一次。对价格为 20 美元和 500 美元的基金，这些费用占价格的比例不同。
# 3. **历史是否足以进行可信的评估？** 我们需要多次划分训练期和验证期，同时不动用留出期。

# %% [markdown]
# <a id="b-universe-and-cost-feasibility"></a>
#
# ## B. 投资范围与交易成本的可行性
#
# <a id="b1-load-the-data-and-look-at-the-universe"></a>
#
# ### B.1 加载数据，查看投资范围
#
# 加载器为每只基金的每个交易日返回一行。其 `close` 已经*复权*：基金拆分份额或分配收益时，之前的整段历史都会按比例调整，使这些变动不出现在价格走势中。因此从复权序列算出的变化反映收益，而不会把公司行动误当成行情波动。这也是我们使用该序列测量涨跌幅的原因。
#
# 计算美元金额时不能使用它。在比值中复权因子可以约掉，在价格水平上却不会抵消，因此历史上较早的复权收盘价并非当时有人支付的价格。我们同时加载第二组数据，包含实际成交价格与成交股数。**收益来自复权序列，美元金额来自实际成交序列**；下文会指明每个量采用哪一种。
#
# 两种价格在样本末尾一致，往前追溯则会分离。下面的首日数据同时展示了两个原因。一是基金此后每次分配收益，都会拉低此前的复权价格，因此大多数基金的复权收盘价较低。二是拆股同样会缩放整个序列，而且可能向两个方向调整：后来一拆四的基金，其 2006 年复权收盘价接近实际成交价的四分之一；后来反向拆股的基金则可能高出数倍。
#
# 开始计算前先检查三件事：没有基金落在声明名单以外；所有收盘价均为正数，因为下文每个比率都以价格为分母；每个复权价格都有对应的实际成交价，否则基金可能会在筛选中被悄悄漏掉。

# %%
traded = load_etfs_unadjusted(start_date=START_DATE, end_date=END_DATE).select(
    [
        "symbol",
        "timestamp",
        pl.col("close").alias("traded_close"),
        pl.col("volume").alias("traded_volume"),
    ]
)
prices = (
    load_etfs(start_date=START_DATE, end_date=END_DATE)
    .select(["symbol", "timestamp", "close", "volume"])
    .join(traded, ["symbol", "timestamp"], how="left")
    .sort(["symbol", "timestamp"])
)
research = prices.filter(pl.col("timestamp") < pl.lit(HOLDOUT_START).str.to_date())

undeclared = sorted(set(prices["symbol"].unique().to_list()) - DECLARED_ASSETS)
assert not undeclared, f"loaded but absent from setup.yaml::universe.assets: {undeclared}"
assert prices["close"].min() > 0, "a non-positive close is not a denominator"
untraded = prices.filter(pl.col("traded_close").is_null())
assert untraded.is_empty(), (
    f"{len(untraded):,} adjusted closes have no traded price, so any dollar screen would "
    f"silently skip them: {sorted(untraded['symbol'].unique().to_list())[:5]}"
)
# 显示文字：`{research['symbol'].n_unique()}` 只基金，`{len(research):,}` 个日收盘价，日期从 `{research['timestamp'].min()}` 至 `{research['timestamp'].max()}`
print(
    f"{research['symbol'].n_unique()} funds, {len(research):,} daily closes, "
    f"{research['timestamp'].min()} to {research['timestamp'].max()}"
)

_first = research.filter(pl.col("timestamp") == pl.col("timestamp").min())
_gaps = _first.with_columns(traded_over_adjusted=pl.col("traded_close") / pl.col("close")).sort(
    "traded_over_adjusted", descending=True
)
# 显示文字：首个交易日 `{_first['timestamp'][0]}`，共 `{len(_gaps)}` 只基金有报价。其中 `{(_gaps['traded_over_adjusted'] > 1).sum()}` 只的实际收盘价高于复权收盘价，中位倍数为 `{_gaps['traded_over_adjusted'].median():.2f}`；比值位于两个极端的基金后来都发生了份额拆分或合并：
print(
    f"On the first session, {_first['timestamp'][0]}, {len(_gaps)} funds were quoting. The traded "
    f"close is above the adjusted one for "
    f"{(_gaps['traded_over_adjusted'] > 1).sum()} of them, median "
    f"{_gaps['traded_over_adjusted'].median():.2f}x, and the two extremes are the funds that later "
    f"split:"
)
display(
    pl.concat([_gaps.head(2), _gaps.tail(2)]).select(
        "symbol",
        adjusted=pl.col("close").round(2),
        traded=pl.col("traded_close").round(2),
        traded_over_adjusted=pl.col("traded_over_adjusted").round(2),
    )
)

# %% [markdown]
# 一百个代码只能列出成员，无法说明它们的特点。成本模型已经按成交活跃程度对它们分组，因为这影响预期买卖价差的大小。`setup.yaml::costs.asset_spreads` 指定了两档，其余采用默认值：
#
# - **半美分**：跟踪主要指数的七只基金，依次为标普 500、纳斯达克 100、道琼斯、罗素 2000、美国全市场、美国以外的发达市场及新兴市场。
# - **一美分**：对应标普 500 各板块的十一只基金，每个板块一只。
# - **两美分**：其余基金，涵盖单个国家、债券、货币、大宗商品、细分行业和依规则选出的篮子。
#
# 这套分档来自行业经验，因为日线不含买价与卖价，无法直接从数据估计。下表用来交叉核查。*成交额*指成交股数乘以价格，衡量成交了多少钱，而非转手多少股。它也是 B.2 节资格规则读取的量。如果分档合理，假设价差越宽，成交额理应越低。实际数据正是如此，每下降一档，成交额大致降至原来的五分之一。

# %%
half_spread = pl.col("symbol").replace_strict(
    HALF_SPREADS, default=DEFAULT_HALF_SPREAD, return_dtype=pl.Float64
)
arrivals = research.group_by("symbol").agg(pl.col("timestamp").min().alias("arrived"))
tiers = (
    research.with_columns(
        half_spread_usd=half_spread,
        turnover=pl.col("traded_close") * pl.col("traded_volume"),
    )
    .join(arrivals, "symbol")
    .group_by("half_spread_usd")
    .agg(
        pl.col("symbol").n_unique().alias("funds"),
        pl.col("close").median().round(2).alias("median_close_usd"),
        (pl.col("turnover").median() / 1e6).round().cast(pl.Int64).alias("median_turnover_musd"),
        pl.col("arrived").max().alias("last_arrival"),
    )
    .sort("half_spread_usd")
)
with pl.Config(tbl_rows=tiers.height, tbl_cols=tiers.width):
    display(tiers)

# %% [markdown]
# <a id="b2-how-many-funds-the-strategy-is-allowed-to-hold-when-it-rebalances"></a>
#
# ### B.2 再平衡时策略有多少只基金可选
#
# 不是每只基金在每个日期都可以持有。一只基金若在 2009 年几乎无人交易，在 2009 年就无法大规模买入，不管它今天有多活跃。因此只有在*上一年*的日均成交额超过声明下限的基金，才能进入当年投资范围。根据前一年决定成员资格，使规则能在实时环境中执行：在每年首个交易日，规则使用的信息都已经发生。
#
# 用另一种选择方法恰恰会犯这条规则想防止的错误。若根据全样本成交额挑选基金，入选的恰是事后证明能一直保持流动性的基金；策略就会在一个利用当时不可能掌握的信息拼出的投资范围内受测。仅使用先前已经可知信息的规则称为*时点一致*（point-in-time）规则。能否做到这一点，决定了我们是在做历史回测，还是在用已知结局进行预演。
#
# 还有两个细节。一只全年只有部分时段有报价的基金，并没有完整的一年成交额可作为准入依据，所以需要先达到最低交易日数，均值才有意义。成交额还必须用实际成交价乘以成交股数，不能使用复权价。收益分配会重新调整更早的复权历史；若用它衡量美元下限，依据的就是未曾成交过的价格，而且越往早年，累积的分配越多，这种错误越严重。

# %%
eligibility = (
    prices.with_columns(
        turnover=pl.col("traded_close") * pl.col("traded_volume"),
        year=pl.col("timestamp").dt.year(),
    )
    .group_by(["symbol", "year"])
    .agg(pl.col("turnover").mean().alias("avg_turnover"), pl.len().alias("n_days"))
    .filter((pl.col("n_days") >= MIN_SESSIONS_PER_YEAR) & (pl.col("avg_turnover") >= ADV_THRESHOLD))
    .select("symbol", (pl.col("year") + 1).alias("eligible_year"))
    .unique()
    .sort(["symbol", "eligible_year"])
)

# %% [markdown]
# 一个全样本总数会掩盖这类策略真正需要回答的问题：*必须作出选择的那一刻*，有多少只合格基金？策略在每月最后一个交易日再平衡，因此按月末计数，再与最大组合要填满的 20 个持仓位比较。

# %%
month_end = research.filter(
    pl.col("timestamp") == pl.col("timestamp").max().over(pl.col("timestamp").dt.truncate("1mo"))
)
eligible = eligibility.rename({"eligible_year": "year"}).with_columns(eligible=pl.lit(True))
breadth = (
    month_end.with_columns(year=pl.col("timestamp").dt.year())
    # 左连接能保留没有任何基金符合资格的日期；内连接会丢掉这些日期
    .join(eligible, ["symbol", "year"], how="left")
    .group_by("timestamp")
    .agg(pl.col("eligible").fill_null(False).sum().alias("n_eligible"))
    .sort("timestamp")
)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.plot(breadth["timestamp"], breadth["n_eligible"], color=COLORS["blue"], linewidth=1.2)
# 显示文字：最大同时持仓数
ax.axhline(
    BREADTH_FLOOR, color=COLORS["copper"], ls="--", lw=1.5, label="most positions ever held at once"
)
ax.set_ylim(0, len(DECLARED_ASSETS) + 5)
# 显示文字：决策日符合资格的基金数
ax.set_ylabel("Funds eligible on the decision date")
ax.legend(frameon=False, fontsize=8, loc="lower right")
# 显示文字：从第二年起，符合资格的基金数超过策略能持有的数量
# 显示文字：各月末统计：上一年成交额达到下限的基金数
add_message_title(
    ax,
    "From the second year on, more funds are eligible than the strategy can hold",
    subtitle="Funds clearing the prior year's dollar-volume floor, counted at each month-end",
)
# 显示文字：阶梯线从 2006 年初的零只升至 2018 年约 96 只，此后保持平稳。水平虚线位于 20 只，标记策略最大持仓数。阶梯线在 2007 年越过 20，此后整个样本期内都远高于这一水平。
show_with_alt(
    fig,
    "A step line rising from zero at the start of 2006 to about 96 funds by 2018 and flat "
    "afterwards, against a dashed horizontal line at 20 marking the largest book the strategy "
    "ever holds. The line crosses 20 during 2007 and stays well above it for the rest of the "
    "sample.",
)

# %% [markdown]
# <a id="b3-what-a-round-trip-costs-and-what-a-move-is-worth"></a>
#
# ### B.3 一次往返交易的成本与一次价格变动的价值
#
# 买入一只基金，过后再卖出，会产生两项费用，每项都要付两次。
#
# 第一项是经纪商收取的**佣金**，按每股多少美分报价。第二项是**买卖价差**。在任一时刻，立即买入所要支付的价格略高于立即卖出所能得到的价格，要求马上成交就要跨越这一价差。按惯例，往返交易的买入和卖出两侧各计入一半价差，因此 `setup.yaml` 列出的是*半价差*。两项费用都以每股美元金额计，与份额本身的价格高低无关。同样是两美分，对价格为 20 美元的基金，费用占比高于价格为 500 美元的基金。
#
# 因此，要将交易成本与收益率比较，得先换算单位。把成本表示为价格的一定比例，所得数值对每只基金就有相同的含义。下文使用**基点**，一个基点等于百分之一的百分之一，是表示这类微小数值的惯用单位。
#
# 估算价差有一项限制。日线记录的是实际成交情况，数据中没有买方和卖方的挂单报价，因此无法据此测量半价差。我们按 B.1 节所述分档设定半价差。`17_costs` 会在更严苛的成本假设下重新运行策略，检验结果对这项设定有多敏感。

# %%
cost = (
    research.group_by("symbol")
    .agg(pl.col("traded_close").median().alias("price"))
    .with_columns((2 * (half_spread + PER_SHARE) / pl.col("price") * 1e4).alias("cost_bps"))
    .sort("cost_bps")
)
COST_BPS = float(cost["cost_bps"].median())

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.bar(cost["symbol"], cost["cost_bps"], color=COLORS["blue"], width=0.7)
# 显示文字：投资范围中位数
ax.axhline(COST_BPS, color=COLORS["copper"], ls="--", lw=1.5, label="universe median")
# 显示文字：往返交易成本（基点）
ax.set_ylabel("Round-trip cost (bps)")
# 显示文字：基金，按往返成本排序
ax.set_xlabel("Funds, sorted by round-trip cost")
ax.set_xticks([])  # 一百个代码挤在一起无法阅读，重点是曲线显示的成本差异
ax.legend(frameon=False, fontsize=8)
# 显示文字：同一投资范围内的往返成本相差一个数量级
# 显示文字：每只基金两次半价差加两次佣金，除以其实际收盘价中位数，再排序
add_message_title(
    ax,
    "Round-trip cost spans an order of magnitude across the same universe",
    subtitle="Each fund's two half-spreads and two commissions over its median traded close, sorted",
)
# 显示文字：每只基金一根柱，从左到右按成本升序排列，从不足 1 个基点升至约 35 个。虚线标出投资范围的中位数，约为 6 个基点。大多数基金介于 2 到 12 个基点之间，右端一小截尾部超过 20 个基点。
show_with_alt(
    fig,
    "One bar per fund, sorted left to right, rising from under 1 basis point to about 35. A "
    "dashed line marks the universe median near 6 basis points; most funds sit between 2 and "
    "12, and a short tail at the right runs above 20.",
)

# %% [markdown]
# 由于成本相差一个数量级，在原始收益上统一画一条成本线，反而不能具体回答任何一只基金的问题：足以覆盖大型指数基金成本的价格波动，未必能覆盖交投清淡基金的成本。因此，我们将每次价格变动除以该基金在建仓价格下会收取的往返成本。按这个尺度，每只基金的盈亏平衡点都是 1，无论其成本金额是多少。
#
# 下图是**超越概率曲线**，读图时累计横轴给定位置及其右侧的观测。对于横轴上每个倍数，曲线表示至少达到该幅度的价格变动占比。横坐标为 1 处的曲线值，是价格变动幅度足以覆盖其交易成本的比例。
#
# 图中只纳入通过资格规则的基金及年份，没有使用面板的每一行。一只基金在策略当年不允许持有时发生的价格变动，并非策略错过的机会；将其计入会高估价格变动覆盖成本的频率。
#
# 解读时要分清图上测量的对象。它给出开发期内每只获准基金在各交易日的价格变动幅度分布，忽略方向。它无法直接换算成策略能赚到的收益：这里的变动不带正负号，没有延迟一天才入场，也没有限定在再平衡日。策略能否选对方向，是第 7 章起要研究的问题。此处只检查波动是否大到值得尝试。

# %%
tradable = research.with_columns(year=pl.col("timestamp").dt.year()).join(
    eligibility.rename({"eligible_year": "year"}), ["symbol", "year"], how="semi"
)
returns = tradable.with_columns(
    cost_bps=2 * (half_spread + PER_SHARE) / pl.col("traded_close") * 1e4
).with_columns(
    (pl.col("close").pct_change(h).abs() * 1e4 / pl.col("cost_bps").shift(h))
    .over("symbol")
    .alias(f"h{h}")
    for h in HORIZONS
)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
for h, color in zip(HORIZONS, (COLORS["amber"], COLORS["blue"]), strict=True):
    multiple, fraction = exceedance_curve(returns[f"h{h}"].drop_nulls().to_numpy())
    # 显示文字：`{h}` 个交易日的价格变动
    ax.plot(multiple, fraction, color=color, lw=1.6, label=f"{h}-session move")
# 显示文字：覆盖往返成本的盈亏平衡点
ax.axvline(1, color=COLORS["copper"], ls="--", lw=1.5, label="break-even on the round trip")
ax.set_xscale("log")
ax.set_xlim(0.02, 2_000)
# 显示文字：价格变动绝对值相当于该基金往返成本的倍数（对数刻度）
ax.set_xlabel("Absolute move as a multiple of the fund's own round trip (log scale)")
# 显示文字：价格变动不小于该幅度的比例
ax.set_ylabel("Fraction of moves at least this large")
ax.legend(frameon=False, fontsize=8, loc="lower left")
# 显示文字：在两种期限内，几乎每次价格变动的幅度都超过了对应交易成本
add_message_title(ax, "Almost every move at either horizon exceeds the cost of taking it")
# 显示文字：两条曲线均向下倾斜。横轴采用对数刻度，表示价格变动幅度相当于基金自身往返成本的多少倍。纵轴表示价格变动幅度至少达到给定倍数的比例。两条曲线的起点都接近 1.0，在横轴一倍成本处的盈亏平衡虚线上仍接近 1.0。21 个交易日的曲线始终高于 5 个交易日的曲线，两条曲线都在超过一百倍成本后降至零。
show_with_alt(
    fig,
    "Two falling curves on a logarithmic horizontal axis giving the fraction of moves at least "
    "a given multiple of the fund's own round-trip cost. Both start near 1.0 and are still "
    "close to it at the dashed break-even line at one times cost, the 21-session curve sitting "
    "above the 5-session one throughout, and both reach zero beyond a hundred times cost.",
)

# %% [markdown]
# <a id="b4-how-much-of-one-months-return-carries-into-the-next"></a>
#
# ### B.4 一个月的收益有多少会延续到下个月
#
# 一个在月末建立、下个月末平掉的仓位，会获得该基金在这段时间内的收益。着手预测这种收益之前，先问基金自身的近期历史已经能解释多少。如果上月上涨的基金往往继续上涨，那么最简单的排名方法——买入上月领先者——本身就已是一种策略。再平衡必须足够频繁，才能在这种倾向消失之前采取行动。
#
# 我们测量的是**自相关**，即基金某月收益与若干个月后其自身收益之间的相关性。将自相关对间隔月数作图，可以看出序列自身的过去对它能解释多少，以及这种联系消退得有多快。
#
# 先在每只基金内部计算，再跨基金取平均。如果把一百只基金首尾相接拼成一条长序列，算相关也能得到一个数，却是错误的：每当一只基金的历史结束、下一只的历史开始，就可能在拿黄金与巴西股票做相关。阴影区域展示结果在各基金间的差异，零附近的带状区域则表示，假如基金收益的历史对其自身完全不含信息，自相关仍可能达到多大。

# %%
monthly = month_end.with_columns(monthly_return=pl.col("close").pct_change().over("symbol"))
# 序列与自身的相关系数按定义为 1；若把这根柱也画出来，其余柱子都会显得扁平
acf = panel_acf(monthly, entity_col="symbol", value_col="monthly_return", max_lags=12).filter(
    pl.col("lag") > 0
)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
# 显示文字：无信息时预期出现的范围
ax.axhspan(
    -acf["band"][0],
    acf["band"][0],
    color=COLORS["copper"],
    alpha=0.18,
    zorder=0,
    label="range expected from no information",
)
# 显示文字：各基金的第 10 至第 90 百分位数
ax.fill_between(
    acf["lag"],
    acf["acf_p10"],
    acf["acf_p90"],
    color=COLORS["blue"],
    alpha=0.15,
    label="10th to 90th percentile across funds",
)
ax.bar(acf["lag"], acf["acf"], color=COLORS["blue"], width=0.6)
# 显示文字：两个收益之间相隔的月数
ax.set_xlabel("Months between the two returns")
# 显示文字：基金收益与其自身历史收益的相关性
ax.set_ylabel("Correlation of a fund's return with its own past")
ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.18))
# 显示文字：基金自身的历史收益几乎无法解释下一期收益
# 显示文字：按基金分别计算后取平均
add_message_title(
    ax,
    "A fund's own past return accounts for almost none of its next one",
    subtitle="Averaged within each fund",
)
# 显示文字：图中为滞后一至十二个月的柱形，正负交替，全部介于 -0.05 和 +0.05 之间；背景的阴影带对应不含信息时预期出现的取值。所有柱都足够短，完全落在这条带内。在每个滞后阶数上，各基金间第 10 至第 90 百分位之间的区间都是平均柱高的数倍。
show_with_alt(
    fig,
    "Bars for lags of one to twelve months, alternating in sign and all between -0.05 and "
    "+0.05, drawn against a shaded band marking what no information would produce. Every bar "
    "is small enough to sit inside that band, and the 10th-to-90th-percentile spread across "
    "funds is several times wider than the average bar at every lag.",
)

# %% [markdown]
# <a id="b5-move-size-against-cost"></a>
#
# ### B.5 价格变动幅度与成本的比较
#
# 两个数字概括了 B.3 节的图。第一，将一个再平衡周期内价格变动绝对值的中位数除以往返成本中位数，衡量典型价格变动是典型成本的多少倍。第二，统计各次价格变动超过其所属基金自身成本的比例，即超越概率曲线在盈亏平衡线上的读数。
#
# 两个数字都不能说明策略一定赚钱。它们对上涨和下跌一视同仁，而且尚未决定头寸究竟会处在哪一侧。它们排除的是策略设计从一开始就无法成立的情形，即典型价格变动甚至不足以覆盖捕捉它的成本。

# %%
moves = returns.select(
    move_bps=1e4 * pl.col("close").pct_change(PRIMARY_HORIZON).abs().over("symbol"),
    clears=pl.col(f"h{PRIMARY_HORIZON}") > 1,
)
# 显示文字：各基金的往返成本为 `{cost['cost_bps'].min():.2f}` 至 `{cost['cost_bps'].max():.2f}` 个基点，中位数为 `{COST_BPS:.2f}` 个基点。
# `{PRIMARY_HORIZON}` 个交易日价格变动绝对值的中位数为 `{moves['move_bps'].median():.1f}` 个基点，是往返成本中位数的 `{moves['move_bps'].median() / COST_BPS:.0f}` 倍。
# 价格变动超过所属基金自身往返成本的比例为 `{moves['clears'].mean():.3f}`。
print(
    f"Round trip {cost['cost_bps'].min():.2f} to {cost['cost_bps'].max():.2f} bps across funds, "
    f"median {COST_BPS:.2f} bps\n"
    f"Median absolute {PRIMARY_HORIZON}-session move {moves['move_bps'].median():.1f} bps, "
    f"{moves['move_bps'].median() / COST_BPS:.0f}x the median round trip\n"
    f"Share of moves larger than their own fund's round trip {moves['clears'].mean():.3f}"
)

# %% [markdown] tags=["results"]
# 按各基金实际收盘价中位数估算，往返成本为 0.86 至 35.23 个基点，投资范围中位数为 6.29 个基点。21 个交易日价格变动绝对值的中位数为 288.3 个基点，是该成本的四十六倍。价格变动中有 0.973 超过了相应基金的往返成本。

# %% [markdown]
# <a id="c-design-decisions"></a>
#
# ## C. 设计决策
#
# 上面各节给出证据，本节将证据与 `setup.yaml` 中记录的选择相对照，说明每项选择的依据。
#
# <a id="c1-how-often-to-rebalance"></a>
#
# ### C.1 多久再平衡一次
#
# `setup.yaml` 在月末收盘时给基金排序，在下一个开盘时成交。B.3 节从成本角度支持这一交易频率：一个再平衡周期内的价格变动远大于相应基金的往返费用，成本不会迫使策略降低频率。B.4 节从另一个方向提供支持，排除了必须更快交易的理由。一只基金的上期收益几乎不能解释下期收益，因此没有证据表明存在一种会迅速消退、令月度决策来不及捕捉的倾向。无论最终排序依据是什么，都需要从该基金的上期收益以外寻找信息，第 7 章起才开始构建这样的指标。
#
# 再平衡间隔还有一个后果。所预测的是未来 21 个交易日的收益，大约等于一个月的交易日数，因此每个仓位的持有期大体对应其标签期限；一次持有大致结束，才开始下一次。`labels.variants` 仍保留 5 个交易日的变体，以便同时衡量较短持有期。
#
# <a id="c2-what-would-send-this-design-back"></a>
#
# ### C.2 什么结果会让我们退回修改设计
#
# 可行性研究要有意义，前提是确实存在能叫停设计的结果。这里有三种，每种都在能取得相应证据的阶段测量。
#
# 本笔记本本身可能发现的是成本问题：若典型价格变动小于捕捉它所需的往返成本，策略为按排名交易付出的成本就超过了它要获取的变动，换什么模型都无济于事。B.5 节进行了这项测量；第 18 章会用回测实际下达的交易重新测量，与这里用原始价格变动的做法对照。
#
# 另外两种是策略结果，需要到后面检验。第 7 章问，在任何回看窗口下，排序与后续收益究竟有没有关联。第 16 章问，简单等权持有所有合格基金，能否在每单位风险上赚得更多，且最坏情形亏得更少。如果能，说明排名产生的额外交易成本没有得到补偿。
#
# <a id="c3-what-the-strategy-does-with-the-ranking"></a>
#
# ### C.3 策略如何使用排名
#
# `setup.yaml` 买入排名最高的基金，对垫底的基金则不建仓。看空一只基金意味着借入其份额后卖出，而很多基金借券昂贵甚至无券可借。因此若加入空头一侧，测到的结果会在很大程度上反映借券成本，难以单独评价排名的质量。
#
# 每只所持基金分配同等资金。如果改用针对风险优化的权重，基金之间联动程度的估计也会进入结果，排名本身的贡献就无法与该估计的贡献分开。第 17 章会固定排名，比较不同配置方法。

# %% [markdown]
# <a id="d-walk-forward-structure"></a>
#
# ## D. 步进式评估结构
#
# <a id="d1-how-much-an-evaluation-has-to-spend"></a>
#
# ### D.1 有多少决策日可供评估
#
# 日度价格面板看似庞大，但每月才调仓一次的策略不能把每一行都视为一次独立机会。评估能用的是策略实际作出决策的日期。从这个角度看，三个数就能描述样本：样本包含多少个交易日，其中有多少天是策略采取行动的决策日，以及在一个典型的决策日有多少只基金可供选择。

# %%
# 显示文字：交易日数 `{research['timestamp'].n_unique():,}` | 决策日数 `{len(breadth):,}` | 每个决策日的合格基金数 `{breadth['n_eligible'].mean():.0f}`
print(
    f"Sessions {research['timestamp'].n_unique():,} | decision dates {len(breadth):,} "
    f"| eligible funds per decision date {breadth['n_eligible'].mean():.0f}"
)

# %% [markdown]
# <a id="d2-the-folds"></a>
#
# ### D.2 各个折
#
# 先用一段历史拟合模型，在紧随其后的历史区间评估；然后把这对区间向前移动，重复整个过程。每一组“先拟合、后评估”的区间称为一个**折**。这种评估叫作**步进式评估**，因为每次划分都顺着时间的方向向前。
#
# 一个细节决定评估是否可信。预测目标是未来 21 个交易日的收益，因此训练区块末尾附近的行，其标签会用到区块结束后的价格。如果训练后紧接的交易日立刻进入验证，评分就会用到模型已经间接接触过的数据。解决办法是在两者之间留出一个至少等于预测期限的空档，这种处理称为**剔除重叠样本**（purging）。宽度读取 `setup.yaml` 中的 `labels.buffer`。5 个交易日的变体另行声明了较短间隔，也被主标签的间隔覆盖。
#
# 下方三个断言确认图形不能证明的事。间隔为 21 个交易日，而训练区块以年计，图上太窄看不清；只有在实际交易日时间线上逐日计数，才能确认其宽度等于期限。另两个断言分别核实折数与 `setup.yaml` 声明的一致，以及没有验证窗口伸入留出期。随后直接绘制分割器返回的边界，不再重新计算，所以图与实际折不会产生分歧。
#
# `generate_cv_splits` 按时间先后编号，第 0 折最早，编号最大的折是留出期前的最后一折。图上也从最早一折画起，每个区块标上原编号，因而编号与日期一同递增；后续各阶段打印的是同一套编号。
#
# 分割器接收包含留出期在内的整个样本，根据 `evaluation.holdout_start` 自行应用留出期边界；后续各阶段也遵循同一做法。如先裁切数据，大多数折的首个训练日会挪动几个交易日，图上就会出现实际流程未使用的训练窗口。

# %%
splits = generate_cv_splits(
    prices.select("timestamp"),
    case_study_id=CASE_STUDY_ID,
    label_buffer=LABEL_BUFFER,
    date_col="timestamp",
)
sessions = prices.select("timestamp").unique().sort("timestamp")["timestamp"].to_numpy()
purge_gaps = {
    int(
        (
            (sessions > np.datetime64(s["train_end"])) & (sessions < np.datetime64(s["val_start"]))
        ).sum()
    )
    for s in splits
}
last_val = max(s["val_end"] for s in splits)
assert len(splits) == SETUP["evaluation"]["n_splits"], "fold count differs from setup.yaml"
assert last_val < np.datetime64(HOLDOUT_START), "a fold reaches into the holdout"
assert purge_gaps == {PRIMARY_HORIZON}, "a purge gap is not the primary label horizon"

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
fold_timeline(ax, splits, holdout=(HOLDOUT_START, HOLDOUT_END))
purge_note = f"Training, the {PRIMARY_HORIZON}-session purge gap, validation, and the holdout"
# 显示文字：每一折先训练、留出空档、再验证，没有一折进入留出期
# 显示文字：训练、`{PRIMARY_HORIZON}` 个交易日的剔除间隔、验证，以及留出期
add_message_title(
    ax, "Each fold trains, pauses, then validates, and none reaches the holdout", purge_note
)
# 显示文字：八条横条，每条代表一折，依次由较长的深色训练区块、一条很薄的浅色剔除间隔和较短的琥珀色验证区块构成。每一折比下方一折提前一年。右侧阴影列为留出期，没有一折与其重叠。
show_with_alt(
    fig,
    "Eight horizontal bars, one per fold, each made of a long dark training block, a thin pale "
    "purge gap and a short amber validation block. Each fold sits one year earlier than the "
    "one below it, and the shaded holdout column on the right is reached by none of them.",
)

# %% [markdown]
# <a id="e-what-this-notebook-hands-on"></a>
#
# ## E. 本笔记本向后续步骤交付什么
#
# 输出一张表，记录通过流动性规则的基金与年份组合。`02_labels` 和 `03_financial_features` 会与该表连接，因此每只基金只在获准进入投资范围的年份提供样本行。该表同时覆盖开发期与留出期，因为最终在留出期评估时，策略也必须知道当时允许持有哪些基金。这不会提前向策略设计泄露信息：某年的成员资格完全由上一年决定，而以上诊断均未读取留出年份。

# %%
eligibility.write_csv(CASE_DIR / "eligibility.csv")
# 显示文字：已写入 eligibility.csv，包含 `{len(eligibility):,}` 个基金与年份组合
print(f"Written: eligibility.csv, {len(eligibility):,} fund-year pairs")

# %% [markdown]
# <a id="f-what-the-evidence-says-about-each-setting"></a>
#
# ## F. 每项设置有哪些证据支持
#
# 每项设置一行，列出其依据，以及读者在自己的数据上应当作出不同选择的条件。
#
# | 设置 | 依据 | 何时需要改选 |
# |---|---|---|
# | `universe.eligibility_rule` | B.2，各决策日获准交易的基金数 | 可选基金少于策略要填满的持仓数 |
# | `decision.cadence` | B.3，价格变动与成本之比；B.4，月收益延续到下个月的程度 | 变动幅度已不足以覆盖往返成本，或被预测的收益结果要到下一个决策日之后才会确定 |
# | `costs.asset_spreads` | B.3，按声明的佣金和半价差测算每只基金的成本 | 能取得实际买卖报价，且实际价差与原先分档不符 |
# | `evaluation.n_splits` | D.1，决策日数；D.2，各折边界 | 开发期不足以容纳这些折 |
#
# 选择广度图提出了一个单看图形无法回答的问题。如果投资范围在样本中段少于待填仓位，影响很大：策略会在普通的决策日无法配满组合。如果只发生在最初阶段，当时还没有任何基金拥有可供准入判断的上一年数据，影响就小得多，因为可以在此后再启动评估。因此，我们逐年统计低于下限的日期，并从数列本身确定从哪一天起广度再也没有低于下限，而非凭图片估读。

# %%
thin = breadth.filter(pl.col("n_eligible") < BREADTH_FLOOR).sort("timestamp")
by_year = thin.group_by(pl.col("timestamp").dt.year().alias("year")).len().sort("year")
cleared = breadth.filter(pl.col("timestamp") > thin["timestamp"].max())["timestamp"].min()

# 显示文字：universe.n_assets `{SETUP['universe']['n_assets']}`，每个决策日符合资格的基金有 `{breadth['n_eligible'].min()}` 至 `{breadth['n_eligible'].max()}` 只。
# 共 `{len(breadth)}` 个决策日，其中 `{thin.height}` 个低于 `{BREADTH_FLOOR}` 只的下限（
# 显示文字：），自 `{cleared}` 起再也未跌破。
# decision.cadence `{SETUP['decision']['cadence']}` | labels.primary `{PRIMARY_LABEL}`
# evaluation.n_splits `{SETUP['evaluation']['n_splits']}`，已生成 `{len(splits)}` 折，最后一次验证于 `{last_val.date()}` 结束，未触及留出期。
# labels.buffer `{LABEL_BUFFER}`，剔除间隔为 `{min(purge_gaps)}` 个交易日，主预测期限为 `{PRIMARY_HORIZON}` 个交易日。
print(
    f"universe.n_assets {SETUP['universe']['n_assets']}, eligible per decision date "
    f"{breadth['n_eligible'].min()} to {breadth['n_eligible'].max()}\n"
    f"below the floor of {BREADTH_FLOOR} on {thin.height} of {len(breadth)} decision dates ("
    + ", ".join(f"{n} in {y}" for y, n in zip(by_year["year"], by_year["len"], strict=True))
    + f"), and never again from {cleared}\n"
    f"decision.cadence {SETUP['decision']['cadence']} | labels.primary {PRIMARY_LABEL}\n"
    f"evaluation.n_splits {SETUP['evaluation']['n_splits']}, generated {len(splits)}, "
    f"last validation ends {last_val.date()}, holdout untouched\n"
    f"labels.buffer {LABEL_BUFFER}, purge gap {min(purge_gaps)} sessions against the "
    f"{PRIMARY_HORIZON}-session primary horizon"
)

# %% [markdown] tags=["results"]
# 声明的 100 只基金中，每个决策日合格基金数介于 0 与 96 之间。在 216 个决策日中，有 12 个日期低于最大组合所需的二十只，全部出现在样本首年 2006 年，当时尚无基金能按上一年数据获得资格。自 2007-01-31 起，合格基金数始终不少于二十。共生成八折，最后一个验证窗口于 2023-11-29 结束；每个训练区块与随后验证窗口之间间隔 21 个交易日，恰与主标签期限相等。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **按决策生效日之前已经掌握的信息，确定策略当时允许持有哪些资产。** 在全样本上一次性做流动性筛选，会选中事后证明一直保持流动性的基金；据此进行的回测衡量的是当时谁也无法作出的选择。
# 2. **在策略真正行动的日期统计投资范围的广度。** 按所有交易日取平均，会掩盖在那些决定结果的时点上能否配满组合。
# 3. **与收益率比较前，先把每股成本换算成占价格的比例**，再用每种工具自身的成本给每次价格变动做归一化。一美分价差对价格为 20 美元的基金是明显成本，对价格为 500 美元的基金则很小。在原始收益上统一画一条成本线，无法具体说明哪只基金的波动值得交易。
# 4. **只在策略当时获准交易的总体上衡量机会。** 一只基金若当年不满足流动性规则，其价格变动就不是策略可利用的机会，把它算上会高估覆盖交易成本的频率。
# 5. **先在各个实体内部计算面板自相关，再取平均。** 将实体首尾拼成一条序列，会连不同实体的拼接点也一起计算。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 选择这一百只基金时，已经知道哪些基金直到今天仍在交易。时点一致规则能去除名单内部的一类偏差，无法消除名单本身的选择偏差。
# - 实际成交价格取自 Yahoo。Yahoo 会针对拆股重述价格，却不调整分配，因此构建序列时要乘回相应的拆股因子。基金的拆股历史也就构成输入的一部分；如果 Yahoo 漏记了某次拆股，该基金的每股成本将会失真。
# - 日线不含买价和卖价，因此半价差按流动性分档赋值。美元成交额下限是固定数值，不按通胀调整。
# - 资格每年确定一次，持仓则每月调整。若基金在三月失去流动性，它仍会保留资格，直至次年一月。
#
# **下一步**：用此开发期的数据，按声明的各个期限构造标签。
