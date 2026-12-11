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
# <a id="cme-futures-feasibility-analysis"></a>
#
# # CME 期货：可行性分析
#
# 在构建交易策略之前，值得先问一个问题：现有数据究竟能否支持这样的策略？本笔记本只考察这一点，不拟合模型，也不做预测。
#
# `config/setup.yaml` 描述了要检验的策略。该策略交易芝加哥商业交易所的期货合约，每周对合约排名一次，买入排名最高的合约，卖出排名最低的合约。该文件规定了交易哪些品种、多久调仓一次、假定交易成本是多少，以及如何划分历史数据以拟合和测试模型。本笔记本用数据逐项检验这些假设，并报告结果。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本笔记本后，你将能够：
#
# - 统计策略在每个调仓日有多少份合约有报价，并与多空两侧各自所需的头寸数比较
# - 使用交易所公布的各合约最小变动价位，估算跨越买卖价差的成本，而不从价格中推断最小变动价位
# - 从一张图中读出价格变动幅度超过相应交易成本的比例
# - 衡量信号能在多长时间内提供有效信息，据此判断每周调仓一次是否足以及时利用信号
# - 检查现有样本是否足以按时间向前滚动划分历史数据，并确认测试期数据未被读取
#
# <a id="book-reference"></a>
#
# ## 对应书中章节
#
# 第 6 章，第 6.2-6.6 节。本笔记本读取 CME 结算价、`config/setup.yaml` 和交易所的合约规格，不写入任何数据。

# %%
# 中文说明
# CME 期货案例研究 - 可行性分析。
"""CME Futures Case Study - Feasibility Analysis."""

import re
from datetime import date

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import yaml
from IPython.display import display
from pandas.tseries.holiday import GoodFriday

from case_studies.utils.feasibility import exceedance_curve, fold_timeline, panel_acf
from case_studies.utils.warning_policy import apply_notebook_warning_policy
from data import load_cme_futures
from utils.config import REPO_ROOT
from utils.cv_splits import generate_cv_splits
from utils.paths import get_case_study_dir
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

apply_notebook_warning_policy()

# %% tags=["parameters"]
CASE_STUDY_ID = "cme_futures"
START_DATE = "2011-01-01"
END_DATE = "2025-12-31"

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 策略的所有假设都在 `config/setup.yaml` 中声明。本笔记本直接读取这些值，无需再定义一遍，因此两处的设置始终一致。这里涉及四组设置，每组都决定了下文要检验的一项设计选择。
#
# **如何划分历史数据。** 样本从 2011 年延续到 2025 年底。最后两年是*留出集*：设计策略时不查看这段历史，这样最终在这段数据上评估策略时，结果才不会只是重现已用同一批数据调优的选择。本笔记本的所有计算都使用较早的那部分数据，称为开发期。`holdout_start` 是两者的分界点。
#
# **策略交易哪些品种。** `setup.yaml` 列出了 30 个 CME 品种，分属七个板块。策略同时持有多头和空头头寸，拟考察的最大组合每侧持有 10 个品种，因此每个调仓日都必须至少有 20 个品种有报价。B.2 节以此作为检验品种覆盖度的下限。这个数字来自策略随后要搜索的一组候选组合规模，并非另设的假定。
#
# **假定一笔交易的成本是多少。** 跨越买卖价差的成本按最小变动价位的个数计算：大多数品种按一档计，`setup.yaml` 列为流动性较低的品种按两档计。B.3 节将其换算成可在品种间比较的成本。
#
# **预测什么。** 策略预测未来 5 个交易日的收益率，另一个版本预测未来 21 个交易日的收益率。5 个交易日是主要预测期，调仓频率以及训练数据与验证数据之间必须留出的间隔都由它决定。

# %%
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
SETUP = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())

HOLDOUT_START = str(SETUP["evaluation"]["holdout_start"])
HOLDOUT_END = str(SETUP["evaluation"]["holdout_end"])
PRIMARY_LABEL = SETUP["labels"]["primary"]
LABEL_BUFFER = SETUP["labels"]["buffer"]
PRODUCT_GROUPS = SETUP["universe"]["product_groups"]
DECLARED_PRODUCTS = sorted(p for g in PRODUCT_GROUPS.values() for p in g)
POSITIONS_PER_SIDE = max(SETUP["backtest"]["sweep"]["top_k_grid"][PRIMARY_LABEL])
BREADTH_FLOOR = 2 * POSITIONS_PER_SIDE
SPREAD_TICKS = SETUP["costs"]["spread_ticks"]
ILLIQUID = set(SETUP["costs"]["illiquid_products"])
LABELS = [PRIMARY_LABEL, *SETUP["labels"]["variants"]]
HORIZONS = sorted(int(re.search(r"(\d+)d$", name).group(1)) for name in LABELS)
PRIMARY_HORIZON = int(re.search(r"(\d+)d$", PRIMARY_LABEL).group(1))

# 显示文字：样本：`{START_DATE}` 至 `{END_DATE}`
print(f"Sample: {START_DATE} to {END_DATE}")
# 显示文字：开发期，下文均使用此期间：  `{START_DATE}` 至 `{HOLDOUT_START}`
print(f"  Development period, used everywhere below:  {START_DATE} to {HOLDOUT_START}")
# 显示文字：留出集，本笔记本不读取：         `{HOLDOUT_START}` 至 `{HOLDOUT_END}`
print(f"  Holdout, not read by this notebook:         {HOLDOUT_START} to {HOLDOUT_END}")
# 显示文字：品种池：`{len(DECLARED_PRODUCTS)}` 个品种，分属 `{len(PRODUCT_GROUPS)}` 个板块
print(f"Universe: {len(DECLARED_PRODUCTS)} products in {len(PRODUCT_GROUPS)} sectors")
# 显示文字：最多持有 `{POSITIONS_PER_SIDE}` 个多头头寸和 `{POSITIONS_PER_SIDE}` 个空头头寸，因此至少需要 `{BREADTH_FLOOR}` 个品种有报价，才能配齐两侧头寸
print(
    f"  Up to {POSITIONS_PER_SIDE} positions long and {POSITIONS_PER_SIDE} short, so at least "
    f"{BREADTH_FLOOR} products must be quoted to fill both sides"
)
# 显示文字：假定价差：大多数品种为 `{SPREAD_TICKS['liquid']}` 个最小变动价位，另按 `{SPREAD_TICKS['illiquid']}` 个最小变动价位计的是列为流动性较低的 `{len(ILLIQUID)}` 个品种
print(
    f"Assumed spread: {SPREAD_TICKS['liquid']} minimum price increment for most products, "
    f"{SPREAD_TICKS['illiquid']} for the {len(ILLIQUID)} listed as less liquid"
)
# 显示文字：预测期：未来 `{' and '.join((f'{h} sessions' for h in HORIZONS))}`；主要预测期为 `{PRIMARY_HORIZON}` 个交易日，调仓频率由此确定
print(
    f"Forecast horizons: {' and '.join(f'{h} sessions' for h in HORIZONS)} ahead; "
    f"{PRIMARY_HORIZON} sessions is the primary horizon and sets the rebalancing frequency"
)

# %% [markdown]
# <a id="a-orientation"></a>
#
# ## A. 基础知识
#
# <a id="what-a-futures-contract-is"></a>
#
# ### 什么是期货合约
#
# 期货合约是买卖双方约定，按今天商定的价格，在未来某个确定日期买入或卖出固定数量的标的，例如一桶石油、一蒲式耳玉米或一篮子股票。芝加哥商业交易所挂牌交易的这类合约涵盖股指、利率、能源、金属、货币、农作物和牲畜，交易所还充当结算机构，介于每一对买卖双方之间。正因如此，本例这样的组合才切实可行：玉米头寸和黄金头寸使用的是同一类工具，交易方式相同，交易对手也相同。
#
# 每个品种同时挂牌多个交割月份的合约。距交割最近的是**近月合约**，几乎所有交易都集中在这里，因此本策略交易的就是近月合约。合约会到期，所以持仓超过几周，就必须将原合约平仓，再在下一个交割月份的合约上重新建仓。这称为**移仓**。
#
# <a id="why-the-roll-matters-and-what-carry-is"></a>
#
# ### 为什么移仓很重要，什么是持有收益
#
# 移仓并非没有代价，其成本或收益可以事先从价格中看出。如果次月合约的交易价格高于近月合约，那么每次移仓都是卖出较便宜的合约、买入较贵的合约，多头头寸就会回吐一部分价格变动带来的收益。如果次月合约价格较低，移仓反而会增加收益。这一影响的大小和正负称为**持有收益**，值得注意的是，仅凭今天的价格就能读出它，无需做任何预测。
#
# 这就为横截面期货策略提供了依据。按持有收益对 30 个品种排名，做多排名靠前的品种，同时做空排名靠后的品种，押注的是已经可以观察到的差异，而非某个单一市场的走向。
#
# <a id="the-three-questions-this-notebook-asks"></a>
#
# ### 本笔记本要回答的三个问题
#
# 1. **策略交易时，品种池中有足够多的品种可选吗？** 策略每周调仓一次，因此每个调仓日都要有足够多的品种有报价，才能配齐多空两侧的头寸。
# 2. **一次典型价格变动的幅度，是否超过捕捉它所需的成本？** 每笔往返交易都要跨越两次买卖价差，而玉米与股指的价差大小并不相同。
# 3. **历史数据是否足以进行公正的评估？** 既要足以多次划分训练期和验证期，也要让留出集始终不参与其中。

# %% [markdown]
# <a id="b-universe-and-cost-feasibility"></a>
#
# ## B. 品种池与交易成本的可行性
#
# <a id="b1-load-the-data-and-look-at-the-universe"></a>
#
# ### B.1 加载数据并查看品种池
#
# 加载器为每个品种、交割月份和交易日的组合返回一行数据。交割月份按距离到期的远近编号，因此 `tenor == 0` 表示近月合约，`tenor == 1` 表示紧随其后的合约。B.4 节两者都用，其余部分只用近月合约。
#
# 返回的两列价格回答不同的问题。`raw_close` 是交易所实际公布的结算价，即交易本会采用的价格。`adj_close` 是*回溯调整价*：每当序列从一个交割月份切换到下一个月，就调整此前的历史价格，使两份合约之间的价差不至于表现为价格跳动。因此，调整后序列的变化反映的是收益，而非移仓造成的假象，所以用它来衡量价格变动。这里需要先了解它的一个特性：经过足够多次累积调整后，调整价可能降至零或负值，此时以它为基数计算百分比变化就没有意义。下文每次用它作除数时，都会先检查这一点。

# %%
futures = load_cme_futures(products=DECLARED_PRODUCTS, start_date=START_DATE, end_date=END_DATE)
front = (
    futures.filter(pl.col("tenor") == 0)
    .select(["product", "session_date", "raw_close", "adj_close"])
    .sort(["product", "session_date"])
)
research = front.filter(pl.col("session_date") < pl.lit(HOLDOUT_START).str.to_date())

# 双向核对。如果只查清单中已声明却缺失的品种，就会漏掉档案中存在而 `setup.yaml` 未声明的品种，这些品种就可能悄然进入每个横截面和每次排名。上面的加载操作只取已声明的品种，因此这里用断言确认这一限制没有滤掉任何品种，即两个集合相等。
archive = set(load_cme_futures(start_date=START_DATE, end_date=END_DATE)["product"].unique())
missing = sorted(set(DECLARED_PRODUCTS) - set(research["product"].unique().to_list()))
undeclared = sorted(archive - set(DECLARED_PRODUCTS))
assert not missing, f"declared in setup.yaml but absent from the data: {missing}"
assert not undeclared, f"carried by the archive but not declared in setup.yaml: {undeclared}"
# 显示文字：`{research['product'].n_unique()}` 个品种，`{len(research):,}` 条结算记录，`{research['session_date'].min()}` 至 `{research['session_date'].max()}`
print(
    f"{research['product'].n_unique()} products, {len(research):,} settlements, "
    f"{research['session_date'].min()} to {research['session_date'].max()}"
)

# %% [markdown]
# 下面列出这 30 个品种，以及每个品种的一份合约代表多大的交易义务。交易所为每个品种公布一份合约规格。在用价格做任何计算之前，值得先了解其中六个字段，因为本笔记本的所有成本数字都以它们为基础。
#
# **合约规模。** 一份期货合约对应固定的标的数量，报价则是每单位标的的价格。一份玉米合约对应 5,000 蒲式耳，玉米按每蒲式耳报价。一份澳元合约对应 A$100,000，按每澳元报价。一份 E-mini 标普 500 合约的价值为指数点数的 50 倍，按指数点报价。因此，这一列对玉米而言是蒲式耳数，对澳元而言是货币单位数，对标普指数而言则是每个指数点对应的美元数。这一列的作用就是将报价换算为金额。
#
# **最小变动价位**，也称*最小跳动单位*，是报价可以变动的最小幅度。玉米报价每跳为每蒲式耳四分之一美分，E-mini 标普指数为四分之一个指数点，10 年期美国国债则为面值的百分之一的六十四分之一。
#
# **每跳价值。** 一份合约的报价变动一档所对应的美元金额，等于最小变动价位乘以合约规模。交易所单独公布每跳价值，值得看清为什么直接相乘的数值有时与它不同。玉米的最小变动价位是四分之一美分，合约规模是 5,000 蒲式耳，因此报价每变动一档，合约价值就变动 1,250。由于玉米按每蒲式耳多少美分报价，这里的 1,250 是美分，而非 1,250 美元。交易所公布的每跳价值以美元计，下表列出了具体金额。谷物和牲畜按美分报价，美国国债合约则按面值的百分数报价，而不用面值的小数比例。两种情况下，报价单位都是合约规模计量单位的百分之一，换算系数为 100。将最小变动价位与合约规模的乘积除以公布的每跳价值，就能逐个品种反推出这个系数，下面的代码单元做的就是这项计算。用断言确认结果恰好为 1 或恰好为 100，就能确保表中的合约价值以美元而非美分表示。
#
# **合约价值**，也称*名义*价值，指一份合约的全部价值：先将结算价换算为每单位标的的美元价格，再乘以合约规模。表中统一使用一个参考日期，即留出期开始前的最后一个结算日，这样整张表都不依赖本笔记本不应读取的数据。值得注意的是这一列的数值跨度：一份玉米合约涉及的金额约为 $24,000，一份纳斯达克 100 指数（NASDAQ-100）合约则约为 $340,000。因此，同样以每份合约多少美元表示的成本，在每一行的分量都不同，下文的所有成本都改为相对于合约价值来表示。
#
# **初始保证金**及其带来的杠杆。持有一份合约无需支付全部合约价值，只需向结算机构缴纳保证金，账户每天随价格变动结算盈亏。保证金只占合约价值的百分之几，合约价值与保证金之比就是头寸的杠杆倍数。例如，下表中的 2 年期美国国债期货只需约 $1,300 的保证金，就能控制价值约 $206,000 的国债。这个比率不能衡量头寸有多激进。交易所根据合约价格的波动幅度设定保证金，因此波动最小的合约杠杆最高。2 年期国债的杠杆为 158 倍，白银为 8 倍，两者的日风险比这两个倍数看起来更接近。对本策略而言，杠杆意味着所需筹措的资金按保证金的倍数计算，而非按参与排名的合约价值的倍数计算。
#
# 这里使用的保证金率来自 CME 公布的保证金标准，本案例 README 的“保证金模型”一节说明了其用法，也指出了哪些地方使用了近似值：四份股指合约共用一个费率，四份能源合约共用另一个费率，因此各组内的杠杆倍数相同。这些费率能反映持仓所需资金的数量级，并非经纪商的报价。
#
# **交割月份。** 一个品种每年挂牌多少个交割月份，就决定了持有该品种的头寸需要移仓多少次。能源品种全年十二个月都有合约挂牌，因此持仓一年要移仓十二次。货币、股指和美国国债每年有四个交割月份，均匀分布在全年，因此要移仓四次。金属、农作物和牲畜的移仓次数大多介于两者之间，周期取决于各自的交割和销售季节。每次移仓都要支付两次价差，并获得或付出相应的持有收益，因此借助这一列，就能把每次移仓的持有收益换算为每年的持有收益。
#
# 最后一列是样本中各品种首次结算的日期。除 E-mini 罗素 2000 指数期货在 2017 年才出现外，其余品种从样本开始就有。正因如此，品种池规模不是一个常数，而是需要检验的问题。B.2 节将对此展开分析。

# %%
specs = yaml.safe_load((REPO_ROOT / "data/futures/market/futures_specs.yaml").read_text())
unticked = sorted(set(research["product"].unique().to_list()) - set(specs["products"]))
assert not unticked, f"no contract specification for: {unticked}"
listed = {p: specs["products"][p] for p in DECLARED_PRODUCTS}

ticks = pl.DataFrame(
    {
        "product": list(listed),
        "name": [p["name"] for p in listed.values()],
        "contract_size": [int(p["multiplier"]) for p in listed.values()],
        "tick": [p["tick_size"] for p in listed.values()],
        "tick_value": [p["tick_value"] for p in listed.values()],
        "margin_pct": [p["initial_margin_pct"] for p in listed.values()],
        "months_listed": [len(p["contract_months"]) for p in listed.values()],
    }
).with_columns(
    (pl.col("tick") * pl.col("contract_size") / pl.col("tick_value")).round(6).alias("quote_scale")
)
scales = set(ticks["quote_scale"].to_list())
assert scales <= {1.0, 100.0}, f"unexpected quote scale, expected 1 or 100: {sorted(scales)}"

sectors = pl.DataFrame(
    {
        "product": [p for g in PRODUCT_GROUPS.values() for p in g],
        "sector": [s for s, g in PRODUCT_GROUPS.items() for _ in g],
    }
)
REFERENCE_DATE = research["session_date"].max()
reference = research.filter(pl.col("session_date") == REFERENCE_DATE)
assert reference.height == len(DECLARED_PRODUCTS), (
    f"{reference.height} of {len(DECLARED_PRODUCTS)} products settle on {REFERENCE_DATE}"
)

universe = (
    reference.select("product", "raw_close")
    .join(ticks, "product")
    .join(sectors, "product")
    .join(research.group_by("product").agg(pl.col("session_date").min()), "product")
    .with_columns(
        (pl.col("raw_close") / pl.col("quote_scale") * pl.col("contract_size")).alias("value")
    )
    .with_columns(
        pl.col("value").round().cast(pl.Int64).alias("contract_value_usd"),
        (pl.col("value") * pl.col("margin_pct")).round().cast(pl.Int64).alias("margin_usd"),
        (1 / pl.col("margin_pct")).round(1).alias("leverage"),
        pl.when(pl.col("months_listed") == 12)
        .then(pl.lit("monthly"))
        .when(pl.col("months_listed") == 4)
        .then(pl.lit("quarterly"))
        .otherwise(pl.format("{} per year", pl.col("months_listed")))
        .alias("delivery_months"),
        pl.col("session_date").alias("first_session"),
    )
    .select(
        "sector",
        "product",
        "name",
        "contract_size",
        "tick",
        "tick_value",
        "contract_value_usd",
        "margin_usd",
        "leverage",
        "delivery_months",
        "first_session",
    )
    .sort(["sector", "product"])
)
# 显示文字：合约价值按 `{REFERENCE_DATE}` 的结算价计算，该日是留出期开始前的最后一个交易日
print(
    f"Contract values are computed from the settlements of {REFERENCE_DATE}, "
    f"the last session before the holdout begins"
)
with pl.Config(tbl_rows=universe.height, tbl_cols=universe.width, tbl_width_chars=250):
    display(universe)

# %% [markdown]
# <a id="b2-how-many-products-are-quoted-when-the-strategy-rebalances"></a>
#
# ### B.2 策略调仓时有多少个品种有报价
#
# 策略每周在最后一次结算时调整头寸。这些日期就是策略的**调仓日**，品种池的规模也只有在这些日期才重要。若只对整个样本统计一次，就会掩盖横截面策略必须回答的问题：*在策略必须作出选择的那一刻*，这些品种是否都在场？
#
# 在一周中随意选一天统计，同样会掩盖这个问题，尤其会漏掉最差的情况。每周最后一个交易日通常是周五，但遇到节假日可能提前到周四，而节假日恰恰是结算文件只涵盖部分品种的时候。因此，无论当周最后一个交易日是星期几，下文都在这一天计数，再与最大组合所需的 20 个品种比较。

# %%
decisions = research.group_by(pl.col("session_date").dt.truncate("1w")).agg(
    pl.col("session_date").max().alias("decision_date")
)
breadth = (
    research.join(decisions, left_on="session_date", right_on="decision_date")
    .group_by("session_date")
    .agg(pl.col("product").n_unique().alias("n_products"))
    .sort("session_date")
)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.plot(breadth["session_date"], breadth["n_products"], color=COLORS["blue"], linewidth=1.2)
# 显示文字：可配齐多空两侧头寸
ax.axhline(BREADTH_FLOOR, color=COLORS["copper"], ls="--", lw=1.5, label="both sides can be filled")
ax.set_ylim(0, len(DECLARED_PRODUCTS) + 2)
# 显示文字：调仓日有报价的品种数
ax.set_ylabel("Products quoting on the rebalancing date")
ax.legend(frameon=False, fontsize=8, loc="lower right")
# 显示文字：少数有节假日的周，可交易品种不足
# 显示文字：每周最后一个交易日（即策略调仓日）有结算价的品种数
add_message_title(
    ax,
    "A handful of holiday weeks leave too few products to trade",
    subtitle="Products settling on the last session of each week, when the strategy rebalances",
)
# 显示文字：折线图显示 2011 年至 2024 年各调仓日有报价的品种数。曲线一直稳定在 29，直到 2017 年年中 E-mini 罗素 2000 指数期货首次结算时升至 30，此后保持在这一水平。其间出现了十二次短暂的尖锐下探，大多降到接近二十或略高于二十，最低一次降至 8。位于 20 的水平虚线标出仍能配齐多空两侧头寸所需的品种数，只有这些下探处跌破虚线。
show_with_alt(
    fig,
    "Line chart of products quoting on each rebalancing date from 2011 to 2024. The line sits "
    "flat at 29 until mid-2017, when it steps to 30 as the E-mini Russell 2000 first settles, "
    "and holds there. A dozen narrow downward spikes interrupt it, most reaching the high teens "
    "or low twenties and the deepest falling to 8. A dashed horizontal rule at 20 marks the "
    "breadth at which both sides of the book can still be filled; only the spikes cross it.",
)

# %% [markdown]
# <a id="b3-what-crossing-the-spread-costs-and-what-a-move-is-worth"></a>
#
# ### B.3 跨越价差的成本与价格变动的价值
#
# 交易要支付卖方愿意卖出的价格与买方愿意买入的价格之差，即买卖价差，而且要支付两次，建仓和平仓时各一次。`setup.yaml` 假设大多数品种的价差为一个最小变动价位，流动性较低的品种为两个。对于近月合约几乎不间断成交的市场，这是通常采用的假设。
#
# 要把这一假设换算为成本，就需要知道最小变动价位本身。这里直接采用交易所公布的合约规格，不从结算价中推断。原因从数据中就能看出：有些品种公布的结算价并非其最小变动价位的整数倍，因为结算价是交易日结束时计算出的数值，并非一笔成交的价格。从这些结算价推断出的最小变动价位会小于交易所规定的数值，从而低估策略在真实交易中要付出的成本。下文列出了出现这种情况的品种。

# %%
between = (
    research.join(ticks, "product")
    .with_columns((pl.col("raw_close") / pl.col("tick")).alias("in_ticks"))
    .with_columns((pl.col("in_ticks") - pl.col("in_ticks").round()).abs().alias("offset"))
    .filter(pl.col("offset") > 1e-6)  # 符合报价档位的价格除以最小变动价位后为整数，误差约为 ~1e-12
    .group_by("product")
    .agg(pl.col("offset").min())
    .sort("product")
)
# 显示文字：共有 `{between.height}` 个品种（总计 `{research['product'].n_unique()}` 个）的结算价偏离自身的报价档位（`{', '.join(between['product'])}`），最小偏差为一个最小变动价位的 `{between['offset'].min():.2f}` 倍
print(
    f"{between.height} of {research['product'].n_unique()} products settle off their own "
    f"increment grid ({', '.join(between['product'])}), the smallest offset "
    f"{between['offset'].min():.2f} of an increment"
)

# %% [markdown]
# 按合约规格确定最小变动价位后，就能将假定价差换算为占合约价值多少个基点的成本，每个品种各有一个数值。一个基点是一个百分点的百分之一。用这种方式表示成本，玉米就可以与股指相比较。

# %%
illiquid, liquid = SPREAD_TICKS["illiquid"], SPREAD_TICKS["liquid"]
spread = pl.when(pl.col("product").is_in(ILLIQUID)).then(illiquid).otherwise(liquid)
cost = (
    research.group_by("product")
    .agg(pl.col("raw_close").median().alias("price"))
    .join(ticks, "product")
    .with_columns((spread * pl.col("tick") / pl.col("price") * 1e4).alias("spread_bps"))
    .sort("spread_bps")
)
COST_BPS = float(cost["spread_bps"].median())

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.bar(cost["product"], cost["spread_bps"], color=COLORS["blue"], width=0.7)
# 显示文字：品种池中位数
ax.axhline(COST_BPS, color=COLORS["copper"], ls="--", lw=1.5, label="universe median")
# 显示文字：往返交易价差（基点）
ax.set_ylabel("Round-trip spread (bps)")
ax.tick_params(axis="x", labelsize=6, rotation=90)
ax.legend(frameon=False, fontsize=8)
# 显示文字：同一品种池内，各品种的交易成本相差一个数量级
# 显示文字：假定价差除以结算价中位数，每根柱代表一个品种
add_message_title(
    ax,
    "The same universe spans an order of magnitude in what a trade costs",
    subtitle="The assumed spread over the median settlement price, one bar per product",
)
# 显示文字：柱状图以基点表示往返交易价差，每根柱代表一个品种，按成本从低到高排列。股指和货币合约的成本最低，约为半个基点；往后是金属和能源品种，柱高逐渐上升；谷物和牲畜位于成本最高的一端，其中玉米最高，达到中位数的数倍。水平虚线标出整个品种池的中位数，约一半品种的价差低于这条线。
show_with_alt(
    fig,
    "Bar chart of round-trip spread in basis points, one bar per product, sorted from cheapest "
    "to dearest. The equity index and currency contracts sit lowest at roughly half a basis "
    "point, the bars rise gradually through the metals and energy products, and the grains and "
    "livestock occupy the expensive tail, with corn highest at several times the median. A "
    "dashed horizontal rule marks the universe median, which about half the products sit below.",
)

# %% [markdown]
# 由于这些成本相差一个数量级，若在原始收益率图上为所有品种画一条统一的成本线，就无法回答任何特定品种的问题：足以覆盖股指价差的价格变动，未必足以覆盖玉米的价差。因此，在比较之前，先将每次价格变动的幅度除以所属品种自身的价差。在这个尺度上，无论各品种的成本是多少，盈亏平衡点都为 1。
#
# 下图看的是分布的右尾：对于横轴上的每个倍数，曲线给出价格变动幅度至少达到该倍数的比例。曲线与倍数为 1 的直线相交处，给出的就是价格变动幅度超过相应交易成本的比例。
#
# 要分清这张图表示什么。它给出的是开发期内所有品种在每个交易日的价格变动幅度分布，不考虑方向。它并不代表策略能获得的收益：这里的变动幅度都不带正负号，没有等一天再建仓，也没有限定在调仓日。策略能否识别哪些价格变动值得参与，并选对方向，是第 7 章起才要研究的问题。这里只考察变动幅度是否大到值得一试。

# %%
returns = (
    research.with_columns(
        pl.when(pl.col("adj_close").shift(h).over("product") > 0)
        .then(pl.col("adj_close").pct_change(h).abs().over("product"))
        .alias(f"h{h}")
        for h in HORIZONS
    )
    .join(cost.select("product", "spread_bps"), "product")
    .with_columns(pl.col(f"h{h}") * 1e4 / pl.col("spread_bps") for h in HORIZONS)
)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
for h, color in zip(HORIZONS, (COLORS["blue"], COLORS["amber"]), strict=True):
    multiple, fraction = exceedance_curve(returns[f"h{h}"].drop_nulls().to_numpy())
    # 显示文字：`{h}` 个交易日的价格变动幅度
    ax.plot(multiple, fraction, color=color, lw=1.6, label=f"{h}-session move")
# 显示文字：恰好覆盖价差的盈亏平衡点
ax.axvline(1, color=COLORS["copper"], ls="--", lw=1.5, label="break-even on the spread")
ax.set_xscale("log")
ax.set_xlim(0.02, 2_000)
# 显示文字：价格变动幅度相当于品种自身价差的倍数（对数刻度）
ax.set_xlabel("Size of the move as a multiple of the product's own spread (log scale)")
# 显示文字：价格变动幅度至少达到该值的比例
ax.set_ylabel("Fraction of moves at least this large")
ax.legend(frameon=False, fontsize=8, loc="lower left")
# 显示文字：两个期限内，几乎每次价格变动的幅度都超过了交易所需跨越的价差
# 显示文字：每次价格变动取绝对值，再除以所属品种的价差
add_message_title(
    ax,
    "Almost every move at either horizon is larger than the spread it crosses",
    subtitle="Absolute price moves, each divided by the spread of the product it belongs to",
)
# 显示文字：生存曲线的横轴采用对数刻度，显示价格变动的绝对幅度至少达到品种自身价差给定倍数的比例。两条曲线分别对应 5 个和 21 个交易日的期限，均从 1.0 起步，直到约 3 倍价差处才开始下降；21 个交易日的曲线始终位于 5 个交易日的曲线上方。倍数为 1 处的竖直虚线标出恰好覆盖价差的盈亏平衡点，两条曲线在与它相交处的值仍基本为 1.0。
show_with_alt(
    fig,
    "Survival curves on a logarithmic x axis showing the fraction of absolute price moves at "
    "least as large as a given multiple of the product's own spread. Two curves, one for the "
    "5-session horizon and one for 21 sessions, both start at 1.0 and stay flat out to a "
    "multiple of about 3 before falling away, the 21-session curve staying above the 5-session "
    "one throughout. A dashed vertical rule at a multiple of 1 marks break-even on the spread; "
    "both curves are still at essentially 1.0 where it crosses.",
)

# %% [markdown]
# <a id="b4-how-long-the-carry-signal-stays-informative"></a>
#
# ### B.4 持有收益信号能在多长时间内提供有效信息
#
# 只有当一个调仓日的信号到下一个调仓日仍有参考价值时，每周调仓带来的换手才值得。如果排名在相邻两个周五之间彻底改变，策略就等于在花交易成本追逐噪声。
#
# 排名依据的是持有收益，这里用期限结构的斜率来衡量。具体做法是用同一交易日的次月合约价格减去近月合约价格，再除以近月合约价格。斜率为正，说明次月合约比近月合约贵，因此多头每次移仓都要付出成本。
#
# 要回答“这个信号能在多长时间内提供有效信息”，可以计算**自相关系数**，即今天的斜率与若干个交易日后斜率之间的相关系数。以相隔的交易日数为横轴绘制自相关系数，就能看出信号与自身历史值的相关性衰减得有多快。对策略设计而言，重要的是相隔 5 个交易日时的自相关系数，因为这正好是一个调仓周期。
#
# 先在每个品种内部计算自相关系数，再对各品种的结果取平均。把全部 30 个品种依次拼成一条长序列再计算自相关系数，也能得到一个数值，但结果是错的。相邻品种的历史序列共有 29 个衔接点，跨过这些衔接点就会把不同品种的观测值配成对，就像拿黄金和铜作比较。阴影带显示自相关系数在品种间的差异有多大，零值附近的灰色带则显示，即使斜率完全不含信息，仍可能观察到什么范围的相关系数。

# %%
research_window = pl.col("session_date") < pl.lit(HOLDOUT_START).str.to_date()
term = (
    futures.filter((pl.col("tenor") <= 1) & research_window)
    .pivot(on="tenor", index=["product", "session_date"], values="raw_close")
    .rename({"0": "near", "1": "deferred"})
    .drop_nulls()
    .filter(pl.col("near") > 0)
    .sort(["product", "session_date"])
    .with_columns(((pl.col("deferred") - pl.col("near")) / pl.col("near")).alias("slope"))
)
acf = panel_acf(term, entity_col="product", value_col="slope", max_lags=max(HORIZONS))

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.fill_between(acf["lag"], acf["acf_p10"], acf["acf_p90"], color=COLORS["blue"], alpha=0.15)
ax.bar(acf["lag"], acf["acf"], color=COLORS["blue"], width=0.6)
# 显示文字：无信息时的预期范围
ax.axhspan(
    -acf["band"][0],
    acf["band"][0],
    color=COLORS["copper"],
    alpha=0.3,
    label="range expected from no information",
)
# 显示文字：两次观测相隔的交易日数
ax.set_xlabel("Sessions between the two observations")
# 显示文字：期限结构斜率的自相关系数
ax.set_ylabel("Correlation of the term-structure slope with itself")
ax.legend(frameon=False, fontsize=8, loc="upper right")
# 显示文字：持有收益变化较慢，每周调仓仍能利用这一信号
# 显示文字：按品种分别计算自相关后取平均，阴影带表示第 10 至第 90 百分位数的范围
add_message_title(
    ax,
    "Carry changes slowly enough that a weekly rebalance still acts on it",
    subtitle="Averaged within each product, shaded from the 10th to the 90th percentile",
)
# 显示文字：柱状图展示期限结构斜率的自相关性如何随两次观测相隔的交易日数变化，间隔从 0 到 21 个交易日。柱高从 1.0 开始平稳下降，间隔接近一周时降至约 0.5，相隔 21 个交易日时仍接近 0.2。灰色带表示各品种自相关系数从第 10 到第 90 百分位的范围，随间隔拉长而变宽。零值附近的水平阴影带表示斜率不含信息时自相关系数的预期范围，所有柱高均在该范围之上。
show_with_alt(
    fig,
    "Bar chart of the autocorrelation of the term-structure slope against the number of "
    "sessions between the two observations, from 0 to 21. The bars start at 1.0 and decay "
    "smoothly, passing roughly 0.5 near the one-week mark and still standing near 0.2 at 21 "
    "sessions. A grey band shows the 10th-to-90th-percentile spread across products, widening "
    "with distance, and a shaded horizontal strip around zero marks the range expected from no "
    "information; every bar stays clear of it.",
)

# %% [markdown]
# <a id="b5-move-size-against-cost"></a>
#
# ### B.5 价格变动幅度与交易成本的比较
#
# 前面三节的图示结果可以用两个数概括。第一个数是 5 个交易日价格变动幅度的中位数除以价差中位数，表示一次典型价格变动的幅度是一次典型往返交易价差成本的多少倍。第二个数是价格变动幅度超过所属品种价差的比例，对应上图曲线与盈亏平衡线交点的纵坐标。
#
# 这两个数都不能说明策略收益足以覆盖总成本。价差只是成本的一部分，佣金和每次移仓产生的滑点都需要知道头寸规模才能计算，到第 16 章回测时才会计入。这两个数排除了一种会让策略设计从一开始就行不通的情况，即典型价格变动的幅度小于捕捉该变动所需的交易成本。

# %%
multiple = pl.col(f"h{PRIMARY_HORIZON}")
median_move_bps, beats_own_spread = (
    returns.drop_nulls(f"h{PRIMARY_HORIZON}")
    .select(
        (multiple * pl.col("spread_bps")).median().alias("mid"),
        (multiple > 1).mean().alias("share"),
    )
    .row(0)
)
# 显示文字：往返交易价差从 `{cost['spread_bps'][0]:.2f}` 个基点（`{cost['product'][0]}`）到 `{cost['spread_bps'][-1]:.2f}` 个基点（`{cost['product'][-1]}`），中位数为 `{COST_BPS:.2f}` 个基点 | `{PRIMARY_HORIZON}` 个交易日价格变动幅度的中位数为 `{median_move_bps:.1f}` 个基点，是价差中位数的 `{median_move_bps / COST_BPS:.0f}` 倍，变动幅度超过所属品种价差的比例为 `{beats_own_spread:.3f}`
print(
    f"Round-trip spread {cost['spread_bps'][0]:.2f} bps on {cost['product'][0]} to "
    f"{cost['spread_bps'][-1]:.2f} bps on {cost['product'][-1]}, median {COST_BPS:.2f} bps"
    f" | median {PRIMARY_HORIZON}-session move {median_move_bps:.1f} bps, ratio "
    f"{median_move_bps / COST_BPS:.0f}x, share beating their own spread {beats_own_spread:.3f}"
)

# %% [markdown] tags=["results"]
# 三十个品种的往返交易价差中位数为 1.13 个基点，最低为 E-mini Nasdaq-100 的 0.43 个基点，最高为玉米的 5.80 个基点。五个交易日价格变动绝对幅度的中位数为 121.3 个基点，约为价差中位数的一百倍。变动幅度超过所属品种价差的比例为 0.991。

# %% [markdown]
# <a id="c-design-decisions"></a>
#
# ## C. 设计决策
#
# 前面三节提供了实证依据。本节将这些证据与 `setup.yaml` 中记录的选择逐一对照，说明每项选择的依据。
#
# <a id="c1-how-often-to-rebalance"></a>
#
# ### C.1 多久调仓一次
#
# 按照 `setup.yaml` 的设定，策略在周五结算时做出调仓决策，在周一开盘时执行。B.3 节的结果支持按这一频率交易：5 个交易日的价格变动幅度已经远超价差，成本并未迫使策略降低交易频率。B.4 节从信号持续性的角度提供了支持：在同样长的间隔内，持有收益信号尚未衰减殆尽。调仓更频繁，意味着在信号几乎没有变化时反复交易；调仓更慢，则会浪费一部分信号信息。
#
# <a id="c2-what-would-send-this-design-back"></a>
#
# ### C.2 什么结果会让这套设计需要重做
#
# 只有在某些结果足以否决设计时，可行性研究才有意义。本笔记本能够发现的是成本问题：如果大多数品种的假设价差都超过其典型价格变动幅度，那么按排名交易所付出的成本就会超过策略试图捕捉的价格变动，任何模型都无法弥补这一点。B.5 节的测算就能揭示这种情况。
#
# 这套设计能否奏效，还取决于策略的实际表现，这些结果无法从数据本身的特性中得出，要在回测阶段衡量。`19_strategy_analysis` 检查验证期夏普比率的置信区间是否完全高于零，以及在留出集上，策略相对于相同品种等权组合的表现差异区间是否完全低于零。
#
# <a id="c3-what-the-strategy-does-with-the-ranking"></a>
#
# ### C.3 策略如何使用排名
#
# 按照 `setup.yaml` 的设定，策略根据持有收益和动量对品种排序，做多排名靠前的品种，做空排名靠后的品种。对排名靠后的品种建立头寸意味着卖空期货。在这个市场上，卖空无需额外付费：无需借入股票，因此持有空头头寸与持有多头头寸的成本相同。这里有意暂不确定每个头寸的配置金额，稍后将比较七种配置规则再做决定，包括按相等名义金额配置、按排名得分成比例配置、根据各品种近期波动率调整金额，以及根据估计的协方差矩阵确定金额。

# %% [markdown]
# <a id="d-walk-forward-structure"></a>
#
# ## D. 前推验证的结构
#
# <a id="d1-how-much-evaluation-has-to-spend"></a>
#
# ### D.1 有多少样本可用于评估
#
# 日度价格面板看起来很大，但每周只做一次决策的策略无法把每一行都当作一次独立机会。可供评估的机会要按调仓日来数。从这个角度看，三个数字就能描述样本：共有多少个交易日，其中多少个是调仓日，以及一个调仓日通常有多少个品种可选。

# %%
# 显示文字：交易日数 `{research['session_date'].n_unique():,}` | 调仓日数 `{len(decisions):,}` | 每个调仓日的品种数 `{breadth['n_products'].mean():.0f}`
print(
    f"Sessions {research['session_date'].n_unique():,} | rebalancing dates {len(decisions):,} "
    f"| products per rebalancing date {breadth['n_products'].mean():.0f}"
)

# %% [markdown]
# <a id="d2-the-folds"></a>
#
# ### D.2 验证折
#
# 先用一段历史数据拟合模型，用紧随其后的一段数据评估模型，再将这两个区间一同向前推进，重复这一过程。每一对先训练、后验证的区间称为一**折**。这种评估方法称为**前推验证**，因为数据划分始终沿时间顺序推进。
#
# 评估是否可靠，取决于一个细节。要预测的标签是未来 5 个交易日的收益率，因此，靠近训练区间末尾的样本会用到区间结束后的价格来计算标签。如果训练结束后的次日就开始验证，相当于用模型已经见过的部分数据给它评分。解决办法是在训练和验证之间留出足以覆盖预测期限的间隔，这种做法称为**清洗**。间隔宽度由 `setup.yaml` 中的 `labels.buffer` 指定。预测期限较长的 21 个交易日变体单独指定了间隔，后续使用该变体的笔记本按其设定划分数据。
#
# 下面三条断言用来核实图中无法确认的事项。训练区间以年计，清洗间隔只有几个交易日，窄到在图中看不出来。只有断言才能确认间隔至少覆盖整个预测期限。另外两条断言检查折数是否与 `setup.yaml` 声明的一致，以及是否所有验证窗口都止于留出集之前。绘图时直接使用划分器返回的边界，无需重新计算，因此图上所示与实际划分必然一致。
#
# `generate_cv_splits` 按时间先后给各折编号，因此第 0 折最早，编号最大的折是留出集之前的最后一折。图中从最早的一折开始绘制，每折都标有对应的编号，编号随日期递增。后续各阶段输出的都是这套编号。
#
# 划分器接收包含留出集的完整样本，并自行按 `evaluation.holdout_start` 指定的边界划出留出集。后续各阶段也采用相同做法。如果先截短数据，大多数折的训练起始日期就会偏移几个交易日，图中显示的训练窗口也就与流程实际使用的窗口不符。

# %%
splits = generate_cv_splits(
    front.select("session_date").rename({"session_date": "timestamp"}),
    case_study_id=CASE_STUDY_ID,
    label_buffer=LABEL_BUFFER,
    date_col="timestamp",
)
last_val = max(s["val_end"] for s in splits)
sessions = research["session_date"].unique().sort().to_numpy()
purge = min(int(((sessions > s["train_end"]) & (sessions < s["val_start"])).sum()) for s in splits)
assert len(splits) == SETUP["evaluation"]["n_splits"], "fold count differs from setup.yaml"
assert last_val < np.datetime64(HOLDOUT_START), "a fold reaches into the holdout"
assert purge >= PRIMARY_HORIZON, "the purge gap is narrower than the primary label horizon"

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
fold_timeline(ax, splits, holdout=(HOLDOUT_START, HOLDOUT_END))
# 显示文字：每一折先训练，留出间隔后再验证，所有折都止于留出集之前
# 显示文字：训练区间、清洗间隔和验证区间均按划分器返回的结果绘制
add_message_title(
    ax,
    "Each fold trains, pauses, then validates, and none reaches the holdout",
    subtitle="Training, purge and validation blocks exactly as the splitter returns them",
)
# 显示文字：水平时间轴从 2011 年延伸至 2026 年，每行代表一折，编号从 0 到 4。每行先是一段较长的深色训练区间，接着是一小段未着色的清洗间隔，然后是一段较短的琥珀色验证区间。各区间逐折向前推进，训练窗口逐折延长，各验证区间依次覆盖相邻的时段，互不重叠。右侧的阴影带标出留出集，各折的区间均未延伸至此。
show_with_alt(
    fig,
    "Horizontal timeline with one row per fold, folds 0 to 4, spanning 2011 to 2026. Each row "
    "shows a long dark training block, a narrow unshaded purge gap, then a shorter amber "
    "validation block. The blocks step forward and the training window lengthens from fold to "
    "fold, so the validation blocks tile successive periods without overlapping. A shaded band "
    "on the right marks the holdout, which no fold's blocks reach.",
)

# %% [markdown]
# <a id="e-what-this-notebook-hands-on"></a>
#
# ## E. 本笔记本向后续步骤传递什么
#
# 没有需要传递的结果。哪些品种可交易取决于交易所的挂牌情况，而某个品种在给定日期要么有结算价，要么没有，因此无需为后续笔记本提供品种筛选规则。下一个笔记本将使用与本笔记本相同的价格数据构建标签。

# %% [markdown]
# <a id="f-what-the-evidence-says-about-each-setting"></a>
#
# ## F. 各项设置的实证依据
#
# 下表每行对应一项设置，列出其依据，以及读者在使用自己的数据时应考虑改用其他设置的条件。
#
# | 设置 | 依据 | 何时应调整 |
# |---|---|---|
# | `universe.n_products` | B.2，各调仓日有报价的品种数 | 可用品种数不足以建满策略所需的多头和空头头寸 |
# | `decision.cadence` | B.3，价格变动幅度；B.4，持有收益信号的持续时间 | 价格变动幅度不再超过价差，或持有收益信号在一个调仓间隔内衰减 |
# | `costs.spread_ticks` | B.3，合约规格规定的各品种最小价格变动单位 | 交易所调整了最小价格变动单位，或某个品种的流动性分级发生变化 |
# | `evaluation.n_splits` | D.1，调仓日；D.2，各折的边界 | 开发期不再足以容纳这些折 |
#
# 品种数量图提出了一个单凭图形无法回答的问题。只有在普通交易日，有报价的品种数降至 20 以下才构成问题。如果每年都在同一个节假日出现这种情况，而当天的结算文件只包含有交易的品种，那么这种缺失是已知且可预见的，并不意味着市场交投转淡。因此，下面逐一列出品种数低于下限的日期，并注明当天是星期几、是否为耶稣受难日。图中品种数向上跃升的日期也同样从数据中确定：取最后加入的品种首次结算的日期，无需从坐标轴上估读。
#
# 品种数低于下限的日期中，有两天是普通周五。值得把它们与节假日分开看，因为这两天的数据缺口根本不反映市场状况。区分结算文件缺失和交易清淡，要看缺失的**形态**：交易清淡时，最先消失的是流动性最差的合约，近月合约仍然有报价；当文件未载入时，一个品种的所有期限会同时消失。下面的检查既衡量这种缺失形态，也检查每个日期缺少哪些板块。每批结算按清算场所组织，不按风险因子划分，因此预计各板块会整块缺失，只有股指板块例外。该板块分属不同场所：E-mini 道琼斯指数期货是 CBOT 合约，其余三个是 CME 合约。两天中都只有股指板块是部分缺失，一天只缺道指合约，另一天缺其余三个合约。对这两天的各项检查都不支持交投清淡的解释，因此 `setup.yaml` 将这两个日期列在 `universe.excluded_sessions` 下，构建标签和特征的笔记本会将其剔除。本笔记本保留这两个日期，因为它负责诊断面板数据的问题；如果绘图前就删掉品种数异常的日期，图中也就看不出问题了。

# %%
listings = (
    research.group_by("product").agg(pl.col("session_date").min().alias("listed")).sort("listed")
)
newest = listings.row(-1, named=True)
modal_before = breadth.filter(pl.col("session_date") < newest["listed"])["n_products"].mode().max()
modal_after = breadth.filter(pl.col("session_date") >= newest["listed"])["n_products"].mode().max()

thin = breadth.filter(pl.col("n_products") < BREADTH_FLOOR).sort("session_date")
good_friday = set(
    GoodFriday.dates(str(breadth["session_date"].min()), str(breadth["session_date"].max())).date
)
thin_lines = "\n".join(
    f"  {d} {d:%a} breadth {n:>2} " + ("Good Friday" if d in good_friday else "regular session")
    for d, n in zip(thin["session_date"], thin["n_products"], strict=True)
)

# 对这两个普通周五，使用涵盖三个期限的完整面板进行核查，而非只看近月合约，
# 这样，“所有期限均缺失”就是本单元格验证得出的结论，而非预设的假定。
TENORS = futures["tenor"].n_unique()
gap_lines = []
for gap_date in [date.fromisoformat(str(d)) for d in SETUP["universe"]["excluded_sessions"]]:
    day = futures.filter(pl.col("session_date") == gap_date)
    absent = sorted(set(DECLARED_PRODUCTS) - set(day["product"].unique().to_list()))
    tenors_per_present = day.group_by("product").agg(pl.col("tenor").n_unique().alias("t"))
    partial = tenors_per_present.filter(pl.col("t") < TENORS).height
    absent_set = set(absent)
    whole, part = [], []
    for sector, members in PRODUCT_GROUPS.items():
        gone = sorted(p for p in members if p in absent_set)
        if not gone:
            continue
        if len(gone) == len(members):
            whole.append(sector)
        else:
            part.append(f"{sector} ({', '.join(gone)})")
    gap_lines.append(
        f"  {gap_date} {gap_date:%a} {len(absent)} of {len(DECLARED_PRODUCTS)} products absent, "
        f"each at all {TENORS} tenors; {partial} of the {len(day['product'].unique())} present "
        f"are short a tenor\n"
        f"    sectors losing every product: {', '.join(sorted(whole))}\n"
        f"    sectors losing only part: {', '.join(sorted(part)) if part else 'none'}"
    )

# 显示文字：universe.n_products `{SETUP['universe']['n_products']}`，每个调仓日有 `{breadth['n_products'].min()}` 至 `{breadth['n_products'].max()}` 个品种，最常见的品种数为 `{modal_before}`（`{newest['product']}` 于 `{newest['listed']}` 首次结算之前），此后为 `{modal_after}`
# 以 `{BREADTH_FLOOR}` 为下限，有 `{thin.height}` 个调仓日低于下限（共 `{len(breadth)}` 个调仓日），其中 `{sum((d in good_friday for d in thin['session_date']))}` 个是耶稣受难日：
# `{thin_lines}`
# 两个普通周五与完整面板的对照结果：
# 显示文字：decision.cadence `{SETUP['decision']['cadence']}` | labels.primary `{PRIMARY_LABEL}`
# evaluation.n_splits `{SETUP['evaluation']['n_splits']}`，实际生成 `{len(splits)}` 折，最后一个验证窗口结束于 `{last_val.date()}`，未使用留出集
# labels.buffer `{LABEL_BUFFER}`，最窄的清洗间隔为 `{purge}` 个交易日，主预测期限为 `{PRIMARY_HORIZON}` 个交易日
print(
    f"universe.n_products {SETUP['universe']['n_products']}, products per rebalancing date "
    f"{breadth['n_products'].min()} to {breadth['n_products'].max()}, most often {modal_before} "
    f"before {newest['product']} first settles {newest['listed']} and {modal_after} after\n"
    f"below the floor of {BREADTH_FLOOR} on {thin.height} of {len(breadth)} rebalancing dates, "
    f"{sum(d in good_friday for d in thin['session_date'])} of them Good Friday:\n"
    f"{thin_lines}\n"
    f"the two ordinary Fridays, against the full panel:\n" + "\n".join(gap_lines) + "\n"
    f"decision.cadence {SETUP['decision']['cadence']} | labels.primary {PRIMARY_LABEL}\n"
    f"evaluation.n_splits {SETUP['evaluation']['n_splits']}, generated {len(splits)}, "
    f"last validation ends {last_val.date()}, holdout untouched\n"
    f"labels.buffer {LABEL_BUFFER}, narrowest purge gap {purge} sessions against the "
    f"{PRIMARY_HORIZON}-session primary horizon"
)

# %% [markdown] tags=["results"]
# 在 E-mini Russell 2000 于 2017-07-10 首次结算之前，交易品种池有 29 个品种，之后为 30 个，但在某个耶稣受难日，有报价的品种数一度降至 8 个。678 个调仓日中有 7 天低于 20 个品种的下限，其中五天是耶稣受难日，两天是普通周五。
#
# 上面的测算表明，这两个周五的缺口源于结算文件缺失，并非交投清淡。2020-02-28，面板中的 30 个品种有 18 个完全缺失；2014-06-13 缺失的是另外 12 个。两组没有重叠，合在一起恰好覆盖所有品种，每个品种一次。每个缺失品种的三个期限都没有结算价，并非近月合约尚在、只有远月合约缺失；各板块也是整块缺失。两次都只有股指板块是部分缺失，而其分界线也解释了其他板块的情况：2020-02-28 保留了三个 CME 合约，缺少那个 CBOT 合约，2014-06-13 则正好相反。这两天各自缺少的都是一个交易场所的数据，这与按场所组织结算的方式吻合，并非交易意愿减弱时会出现的情形。这些缺失品种在相邻交易日均交易正常。因此，这两天的面板数据存在文件缺失，`setup.yaml` 将两个日期都列在 `universe.excluded_sessions` 下。
# `02_labels`、`03_financial_features` 和 `04_model_based_features` 会在进行任何计算前剔除这两天，因为如果有一天只对一半品种排名，当天算出的横截面百分位就无法与其他日期比较。
#
# 共生成五折，最后一个验证窗口结束于 2023-12-21。训练区间与其后验证窗口之间最短相隔 5 个交易日，恰好等于主标签的预测期限。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **在策略实际交易的日期统计可用品种数。** 若在一周中任意选日统计，平均结果就会掩盖节假日里多空头寸配不齐的情况，而恰恰是这些交易日决定了设计是否可行。
# 2. **从合约规格中读取最小价格变动单位，不要根据价格反推。**
#    结算价是计算值，其中有些落在两个相邻的合法报价档位之间，因此据此反推的最小价格变动单位会低估交易实际需要跨越的价差。
# 3. **先统一各品种的衡量尺度，再比较价格变动幅度与成本。** 将每次价格变动的幅度除以所属品种的价差，所有品种的盈亏平衡点就都是 1。当成本相差一个数量级时，在原始收益率图上画一条统一的成本线做不到这一点。
# 4. **计算面板自相关时，先在各实体内计算，再取平均。** 将各实体拼接成一个序列，会把实体之间拼接处的关系也算进去。
# 5. **检查每个分母。** 当累积移仓调整额超过价格水平时，回溯调整后的价格序列可能降至零；以非正数为基数计算的百分比变化不能作为收益率。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 这里的成本只包括买卖价差。佣金和每次移仓产生的滑点都需要知道头寸规模才能计算，到第 16 章回测时才会计入。
# - 价差是依据合约规格作出的假设，并非根据报价实测得出。结算数据不含买价或卖价。
#
# **下一步**：使用本开发期的数据，按设定的预测期限构建标签。
