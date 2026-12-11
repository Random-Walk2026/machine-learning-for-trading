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
# <a id="cme-futures-label-engineering"></a>
#
# # CME 期货：标签工程
#
# 本案例中的所有模型都以这里定义的标签为预测目标，因此，标签定义中的错误在引入时不会报错，却会影响此后的每一项指标和每一次回测。本笔记本选定计算远期收益率所用的价格序列，确定计算的起止日期，检查每个有标签的行之后是否都有一段连续的本品种交易日，衡量这些行包含多少独立信息，并以标签为准衡量一个简单的期限结构信号本身已有多强的预测力，最后写出供后续阶段读取的两个标签文件。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 在期货面板的两条价格序列之间作出选择，并说明各自回答什么问题
# - 用起止两个价格写出远期收益率，再检验每个有标签的窗口是否覆盖该品种连续的一段交易日，而不直接假定其连续
# - 按各标签结果揭晓的日期筛选，而非按信号观测日期筛选，使诊断不使用留出测试期的数据
# - 衡量逐交易日采样的标签有多少信息重复，并将行数换算为等效的独立观测数
# - 使用考虑了这种重复性的标准误，以标签为准衡量一个简单的期限结构信号本身已有多强的预测力
#
# <a id="book-reference-prerequisites-and-artifacts"></a>
#
# ## 对应章节、前置条件与产出文件
#
# 对应第 7 章第 7.2 节。本笔记本通过 `load_cme_futures()` 读取经换月调整的每日结算价面板，其覆盖范围已由 [`01_feasibility_analysis`](01_feasibility_analysis.ipynb) 确认；同时读取 `config/setup.yaml`，其中规定了品种范围、标签集、预测期限和留出测试期的开始日期。本笔记本写出 `labels/fwd_ret_5d.parquet` 和 `labels/fwd_ret_21d.parquet`。[`04_model_based_features`](04_model_based_features.ipynb) 和 [`05_evaluation`](05_evaluation.ipynb) 均读取主标签文件，以此评估各自构建的特征；各建模笔记本则通过 `utils/modeling.py` 读取两个文件。它们都按标签文件自身的时间轴划分交叉验证折，而非按价格序列划分，因此，哪些行写入这些文件决定了各折的边界。

# %%
# 中文说明
# CME 期货：标签工程。
"""CME Futures: Label Engineering."""

import math
from datetime import date

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import yaml
from IPython.display import display
from ml4t.diagnostic.metrics import compute_ic_hac_stats, cross_sectional_ic_series

from case_studies.utils.artifact_digest import value_digest, write_artifact
from case_studies.utils.artifact_quality import quality_report, render_quality_report
from case_studies.utils.label_diagnostics import effective_sample_size, panel_autocorrelation
from case_studies.utils.warning_policy import apply_notebook_warning_policy
from data import load_cme_futures
from data.futures.contracts import annualized_carry, expiry_ordered_curve
from utils.artifact_specs import resolve_label_horizon
from utils.paths import get_case_study_dir
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

apply_notebook_warning_policy()

CASE_STUDY_ID = "cme_futures"
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
LABELS_DIR = CASE_DIR / "labels"

# %% [markdown]
# 两个参数默认都未设置，下文会读取这两个参数。`START_DATE` 将历史数据的起点推后；`MAX_PRODUCTS` 只保留按字母顺序排在最前面的若干品种。设置其中任何一个都能缩短运行时间，代价是面板数据变少：G 节的秩相关系数和 E 节的横截面离散度都需要每个交易日有足够多的品种才有意义。

# %% tags=["parameters"]
MAX_PRODUCTS = None
START_DATE = None

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 定义标签所需的全部设置都在 `config/setup.yaml` 中声明，并在此处绑定到变量。若在单元格中手动输入预测期限或边界，就等于为流程中其他环节从文件读取的值另存一份副本。只要修改其中一处，两处的值就会不一致。
#
# `resolve_label_horizon` 优先使用显式指定的 `labels.horizons` 条目，缺省时使用交叉验证的缓冲间隔。这两个字段分开设置，因为保持各折独立所需的间隔不一定等于标签结果揭晓所需的期限。本例中两者相同，均以交易日计。

# %%
setup = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())

PRIMARY_LABEL = setup["labels"]["primary"]
LABEL_NAMES = [PRIMARY_LABEL, *setup["labels"].get("variants", [])]
VARIANT_LABEL = LABEL_NAMES[1]
HORIZONS = {
    name: int(resolve_label_horizon(CASE_STUDY_ID, name, setup).rstrip("Dd"))
    for name in LABEL_NAMES
}
PRIMARY_HORIZON = HORIZONS[PRIMARY_LABEL]
HOLDOUT_START = date.fromisoformat(setup["evaluation"]["holdout_start"])
# 有两个交易日只有一家清算机构的结算文件，缺少另一家的文件；`setup.yaml` 列明了具体日期和原因。在这里剔除这两个交易日，可以避免跨越半数品种缺少结算价的日期计算远期收益率。
EXCLUDED_SESSIONS = [
    date.fromisoformat(str(d)) for d in setup["universe"].get("excluded_sessions", [])
]
GROUPS = setup["universe"]["product_groups"]
SECTORS = {product: sector for sector, ps in GROUPS.items() for product in ps}
REBALANCE_STEP = setup["labels"]["rebalance_step"]

# 显示文字：`{PRIMARY_LABEL}` 是主标签，表示未来 `{PRIMARY_HORIZON}` 个交易日的收益率，也是这里所有模型的预测目标。`{VARIANT_LABEL}` 是唯一的变体，以相同方法计算 `{HORIZONS[VARIANT_LABEL]}` 个交易日的收益率。
# 两者都按同一份每周调仓日程交易，但期限较长者交易频率较低：回测中，主标签每次交易后向前推进 `{REBALANCE_STEP[PRIMARY_LABEL]}` 个调仓时点，变体则推进 `{REBALANCE_STEP[VARIANT_LABEL]}` 个，因此变体的调仓频率是主标签的三分之一。
# 从 `{HOLDOUT_START}` 起的交易日均属留出测试期。只要某个标签的结果在此期间揭晓，它就属于留出测试期，因此下文所有诊断都止于这一边界之前。
# 品种范围由文件中的固定清单确定，共有 `{len(SECTORS)}` 个品种，分属 `{len(GROUPS)}` 个板块。
print(
    f"{PRIMARY_LABEL} is the primary label - the return over the next {PRIMARY_HORIZON}"
    f" trading sessions, and what every model here is trained to predict. {VARIANT_LABEL} is"
    f" the one variant, the same return over {HORIZONS[VARIANT_LABEL]} sessions.\nBoth are"
    f" traded off the same weekly rebalancing schedule, and the longer horizon is traded"
    f" less often: the backtest advances {REBALANCE_STEP[PRIMARY_LABEL]} slot per trade on"
    f" the primary and {REBALANCE_STEP[VARIANT_LABEL]} on the variant, so the variant"
    f" rebalances a third as often.\nSessions from"
    f" {HOLDOUT_START} on are the held-out test period, and a label belongs to it as soon as"
    f" its outcome falls there, so that is the boundary every diagnostic below stops at.\n"
    f"The universe is the fixed list of {len(SECTORS)} products the file declares, in"
    f" {len(GROUPS)} sectors."
)

# %% [markdown]
# <a id="a-the-learning-task"></a>
#
# ## A. 学习任务
#
# 本例提出的是一个横截面假设，关注各品种的期货曲线形状。每个品种都有一系列到期日不同的合约，各合约的交易价格也不同。**近月合约**是最接近到期的合约，也是本策略交易的合约。若近月合约的价格高于下一到期合约，曲线便向下倾斜，持有该品种可获得市场补偿，称为**现货溢价**。若近月合约的价格低于下一到期合约，曲线便向上倾斜，持有该品种需要付出成本，称为**期货溢价**。假设认为，在随后一周的品种间收益率排名中，现货溢价品种的表现优于期货溢价品种。因此，标签取近月合约价格在随后持有期内的收益率，使用该标签的策略在三十个品种中做多排名靠前的品种，做空排名靠后的品种。
#
# `setup.yaml` 规定了决策节奏：周五观察结算价，周一开盘时按信号建仓。主标签的预测期限由此定为一个交易周。变体考察的是，把衡量收益的期限从五个交易日延长到二十一个交易日后，同一曲线信号是否仍能带来收益。这考察的是信号的有效期和按信号交易的成本，并非另一个假设。两者沿用同一份每周交易日程，但调仓频率不同。标签在每个交易日采样，而非只在周五采样，因此行数增至五倍，代价是窗口发生重叠。F 节衡量这些观测实际提供了多少信息。

# %% [markdown]
# <a id="b-preparation-before-the-label"></a>
#
# ## B. 构造标签前的准备
#
# **两条价格序列各有用途，使用这份数据时很容易选错。** 每行都包含实际交易合约的原始结算价（`raw_close`）和经比例调整、在换月处连续的价格（`adj_close`）。远期收益率必须用调整后的序列计算：按比例回溯调整会重新缩放换月前的历史价格，使从一个合约换到下一个合约不会被记作价格变动。若用原始序列跨换月日计算收益率，就会把近月与远月合约之间的基差记作利润。当期的期限结构指标，包括 G 节的持有收益信号和 [`03_financial_features`](03_financial_features.ipynb) 中的所有曲线特征，则读取 `raw_close`，因为对两个*经过调整的*合约价格求差，衡量的是历次换月的累积影响，而非当天的曲线。第 2 章的 [`06_futures_continuous`](../../02_financial_data_universe/06_futures_continuous.ipynb) 构建了调整后的序列。
#
# 加载器为每个品种返回三个合约，以 `position` 为索引：0 是近月合约，1 和 2 是曲线上随后两个合约。策略只交易近月合约，因此只为近月合约生成标签，并在此处就将其单独取出：`position` 是行标识的一部分，只保留一个合约位置，剔除的就是其他位置对应的整条序列，不会从序列内部删行。向前移位前不做资格筛选，这个顺序很重要：一旦从序列内部删行，移位计算的就是剩余行数，预测期限也就不再按交易日计量，窗口会悄然跨过被删除的部分。

# %%
bars = load_cme_futures(products=sorted(SECTORS)).rename(
    {"session_date": "timestamp", "tenor": "position"}
)
bars = bars.filter(~pl.col("timestamp").is_in(EXCLUDED_SESSIONS))
if START_DATE is not None:
    bars = bars.filter(pl.col("timestamp") >= date.fromisoformat(START_DATE))
if MAX_PRODUCTS is not None:
    keep = sorted(bars["product"].unique().to_list())[:MAX_PRODUCTS]
    bars = bars.filter(pl.col("product").is_in(keep))
bars = bars.sort(["product", "position", "timestamp"]).with_columns(
    pl.col("product").replace_strict(SECTORS).alias("sector")
)
front = bars.filter(pl.col("position") == 0)

# 将其记入每个标签的 `inputs`，否则无法区分本次运行和重新下载更新后的数据再运行。
MARKET_DATA_DIGEST = value_digest(front, ["product", "position", "timestamp", "adj_close"])

# 显示文字：`{front['product'].n_unique()}` 个品种，`{front.height:,}` 条近月合约交易日记录
print(f"{front['product'].n_unique()} products, {front.height:,} front-contract sessions")
# 显示文字：交易日范围：`{front['timestamp'].min()}` 至 `{front['timestamp'].max()}`
print(f"Sessions {front['timestamp'].min()} to {front['timestamp'].max()}")
print(f"market_data digest: {MARKET_DATA_DIGEST}")

# %% [markdown]
# 下表列出这三十个品种，分组方式与交易所和策略一致。标签必须能够跨板块比较：排序模型只看到一列目标值，并不知道一份美国国债和一桶原油的价格波动幅度不同。E 节衡量这些尺度相差多大。
#
# 表中有两点与后文有关。除股指板块外，各板块的 `earliest_start` 和 `latest_start` 均相同。股指板块有一个品种比其余三个晚六年半才进入面板，因此，凡是包含该品种的交叉验证折，其标签历史都较短。这也解释了为什么股指板块的 `fewest_sessions` 与 `most_sessions` 相差最大。其余板块内部的差距都只有一两个交易日，但不同板块的交易日总数相差超过一百个，因为谷物、牲畜和金融品种在交易所的休市日不同。没有一份交易日历通用于所有品种，因此下文按各品种自身的结算日计算预测期限，D 节检验这种做法的可靠程度。

# %%
universe = (
    front.group_by("sector", "product")
    .agg(pl.col("timestamp").min().alias("start"), pl.len().alias("sessions"))
    .group_by("sector")
    .agg(
        pl.col("product").sort().str.join(" ").alias("products"),
        pl.col("start").min().alias("earliest_start"),
        pl.col("start").max().alias("latest_start"),
        pl.col("sessions").min().alias("fewest_sessions"),
        pl.col("sessions").max().alias("most_sessions"),
    )
    .sort("sector")
)
with pl.Config(tbl_rows=universe.height, tbl_width_chars=170, fmt_str_lengths=40):
    display(universe)

# %% [markdown]
# <a id="c-label-construction"></a>
#
# ## C. 标签构造
#
# 标签明确了建仓和平仓分别采用什么价格。本例用同一个公式计算两个期限的标签：
#
# $$r^{(h)}_{p,t} = \frac{A_{p,t+h}}{A_{p,t}} - 1$$
#
# 其中，$A$ 是品种 $p$ 的近月合约经比例调整后的结算价，$t+h$ 表示从起点向后数 $h$ 个**该品种自身的交易日**。第 7.2 节将这种收益率称为收盘到收盘收益率：两端都取结算价，相当于在起止两个交易日的相同时刻分别建仓和平仓。`setup.yaml` 将策略的实际成交时点设在随后周一的开盘时刻，因此标签衡量的是策略试图捕捉的价格变动，并非策略按另一价格成交后实际能获得的收益。
#
# 计算时先检查分母，而不对其截断。结算价可能为零或负数：本面板中的一个远月原油合约在 2020-04-20 的结算价就低于零。如果把分母的下限设为一个很小的正数再做除法，就会凭空产生一个巨大的收益率，而此时正确的处理是将该值视为未定义。本笔记本标注的近月合约结算价始终为正，D 节通过逐行核对来验证这一点。
#
# 这里先在完整交易日序列上生成两列编号，因为只有在删行之前编号，两列才有预期的含义。`from_end` 从每个品种的最后一个交易日向前倒数，供 D 节绘制边界图；`session` 按时间顺序为各交易日编号，使 F 节在滤除末尾的空值和留出集后，仍能按交易日统计重叠程度。标签 parquet 文件只选取四列，不包含这两列编号。


# %%
def forward_return(df: pl.DataFrame, horizon: int, name: str) -> pl.DataFrame:
    # 中文说明
    # `horizon` 个交易日的收盘到收盘收益率；窗口跨越缺口时为空值。
    """Close-to-close return over `horizon` sessions, null where the window spans a hole."""
    base = pl.when(pl.col("adj_close") > 0).then(pl.col("adj_close"))
    holes_ahead = pl.col("_holes").shift(-horizon).over("product") - pl.col("_holes")
    return df.with_columns(
        pl.when(holes_ahead == 0)
        .then(pl.col("adj_close").shift(-horizon).over("product") / base - 1)
        .otherwise(None)
        .alias(name)
    )


# 如果相邻两次交易日记录的间隔比一个长周末再加一个交易所休市日还长，就视为品种序列存在缺口，而非日历效应。`_holes` 累计记录缺口数，因此对窗口两端的计数求差即可判断窗口是否跨越缺口。
MAX_SESSION_GAP_DAYS = 5
spacing = (pl.col("timestamp") - pl.col("timestamp").shift(1).over("product")).dt.total_days()

labels_df = front.with_columns(
    (pl.len().over("product") - 1 - pl.int_range(pl.len()).over("product")).alias("from_end"),
    pl.int_range(pl.len()).over("product").alias("session"),
    (spacing > MAX_SESSION_GAP_DAYS).fill_null(False).cum_sum().over("product").alias("_holes"),
)
for label_name, horizon in HORIZONS.items():
    labels_df = forward_return(labels_df, horizon, label_name)

print(f"Constructed {', '.join(LABEL_NAMES)}")
gaps = labels_df.group_by("product").agg(pl.col("_holes").max()).filter(pl.col("_holes") > 0)
# 显示文字：共有 `{gaps['_holes'].sum()}` 个超过 `{MAX_SESSION_GAP_DAYS}` 天的缺口，涉及 `{gaps.height}` 个品种
print(f"{gaps['_holes'].sum()} holes above {MAX_SESSION_GAP_DAYS} days, in {gaps.height} products")

# %% [markdown]
# <a id="d-window-validity"></a>
#
# ## D. 窗口有效性
#
# 移位操作总会返回结果，问题在于结果是否真是标签声称要衡量的量。下列每项条件即使不满足，也可能不报错，留下的数值依然看似合理，因此每项都用断言检验。
#
# 第二个断言逐行核对总数，而非仅检查界限。每个没有标签的行都必须且只能归于一个原因：位于该品种序列的末尾、远期窗口内存在缺口，或起点的结算价非正。这三类行数与有标签的行数相加，必须等于数据框的总行数。如果标签窗口跨越了品种边界，或短期标签被长期标签的空值掩盖，这个等式就不再成立。
#
# 第三个断言限定窗口最多可以跨越多少个日历日，使缺口判定规则可以接受检验，而不只是一个定义。按每周五个交易日计，$h$ 个交易日约跨越 $7h/5$ 个日历日，另为交易所休市日预留一周。只有一次事件触发了该规则：2012 年 2 月，三个牲畜品种的记录中断了十天。若不应用该规则，那段时间的月度标签窗口就会长到任何节假日安排都无法解释。

# %%
for label_name, horizon in HORIZONS.items():
    checked = labels_df.with_columns(
        (pl.col("timestamp").shift(-horizon).over("product") - pl.col("timestamp"))
        .dt.total_days()
        .alias("_span")
    )
    tail = pl.col("from_end") < horizon
    holed = pl.col("_holes").shift(-horizon).over("product") != pl.col("_holes")
    unpriced = ~tail & ~holed & (pl.col("adj_close") <= 0)
    causes = {"tail": tail, "hole in window": ~tail & holed, "no anchor price": unpriced}
    # 1. 远期窗口不完整时，标签必须为空，不能有数值。
    assert checked.filter(tail)[label_name].null_count() == checked.filter(tail).height

    # 2. 有标签的行加上因三种原因缺少标签的行，必须涵盖全部行，每个缺失行只归因一次。
    counts = {cause: checked.filter(cond).height for cause, cond in causes.items()}
    labelled = checked.drop_nulls(label_name)
    assert labelled.height + sum(counts.values()) == checked.height, (label_name, counts)

    # 3. 任何有标签窗口的日历跨度都不能超过仅凭节假日就能解释的范围。
    tolerance = math.ceil(horizon * 7 / 5) + 7
    assert labelled.filter(pl.col("_span") > tolerance).height == 0, label_name

    # 4. 不得从空收益率生成离散标签。由于本笔记本只写出连续标签，
    # 这一条件由数据类型自然满足。
    assert labels_df.schema[label_name] == pl.Float64, label_name

    unlabelled = ", ".join(f"{n:,} {cause}" for cause, n in counts.items())
    # 显示文字：`{label_name}`：`{labelled.height:,}` 行有标签，最长跨度为 `{labelled['_span'].max()}` 天，容许上限为 `{tolerance}` 天；无标签行：`{unlabelled}`
    print(
        f"{label_name}: {labelled.height:,} labelled, spans up to {labelled['_span'].max()}d "
        f"against a {tolerance}d tolerance; unlabelled {unlabelled}"
    )

# %% [markdown]
# 四个断言都将各品种的结算日视为其交易日历。面板记录的是结算价，而非开市时间，因此这种对应关系是一种推断，值得检验：如果品种在某天有交易，但文件中没有该日的记录，那么每个跨越该日的窗口就会比标称期限多覆盖一个交易日。
#
# 面板本身就提供了检验依据。如果板块内某个品种在某日有结算价，说明该板块的市场当天开市。因此，若同板块另一品种当天没有记录，说明缺少了结算价，而非因节假日休市。统计这些日期以及跨越其中任一日期的有标签窗口，就能限定预测期限可能偏离的范围。如果数量大到足以影响结果，就必须先重建面板，才能信任标签。这项检验无法发现整个板块共同休市的情形，持续较久的情形则由上文的日历跨度断言检出。

# %%
grid = front.select("timestamp").unique().sort("timestamp").with_row_index("_grid")
marks = (
    front.group_by("product", "sector")
    .agg(pl.col("timestamp").min().alias("_from"), pl.col("timestamp").max().alias("_to"))
    .join(front.select("sector", "timestamp").unique(), on="sector")
    .filter(pl.col("timestamp").is_between(pl.col("_from"), pl.col("_to")))
    .join(front.select("product", "timestamp"), on=["product", "timestamp"], how="anti")
    .join(grid, on="timestamp")
    .select("product", pl.col("_grid").alias("_absent"))
)
positioned = labels_df.join(grid, on="timestamp").sort("product", "timestamp")

# 显示文字：逐品种逐日检查时，有 `{marks.height}` 个品种交易日缺少结算价，而同板块其他品种当天有结算价；检查范围共 `{front.height:,}` 行
print(
    f"{marks.height} product-sessions have no settlement on a date another product in the "
    f"same sector settled, over {front.height:,} rows"
)
for label_name, horizon in HORIZONS.items():
    spanning = (
        positioned.with_columns(pl.col("_grid").shift(-horizon).over("product").alias("_end"))
        .drop_nulls(label_name)
        .join(marks, on="product")
        .filter(pl.col("_absent").is_between(pl.col("_grid") + 1, pl.col("_end")))
        .select("product", "timestamp")
        .unique()
    )
    # 显示文字：`{label_name}`：有 `{spanning.height}` 个有标签窗口跨越了其中至少一个缺失日
    print(f"  {label_name}: {spanning.height} labelled windows run across one of them")

# %% [markdown]
# 下图的位置零表示每个品种的最后一个交易日，位置一表示倒数第二个交易日，依此向前倒数。有标签的品种占比必须恰好在末尾 `horizon` 个位置上为零，在此前的所有位置上均为一。仅统计有效行数时看似正常的两种错误，在图上一目了然：如果用虚构数值填补末尾的空值，曲线左端就会高于零；如果短期标签被长期标签的空值掩盖，短期标签曲线的阶跃点就会移到长期标签的期限处。绘图时只判断哪些标签为空，不读取标签的数值，因此使用整个面板，而不局限于开发窗口。

# %%
profile = (
    labels_df.filter(pl.col("from_end") <= max(HORIZONS.values()) + 3)
    .group_by("from_end")
    .agg([pl.col(name).is_not_null().mean().alias(name) for name in LABEL_NAMES])
    .sort("from_end")
)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
for name, colour, fmt in zip(
    LABEL_NAMES, (COLORS["blue"], COLORS["amber"]), ("o-", "s--"), strict=True
):
    tag = f"{name}, h={HORIZONS[name]}"
    ax.plot(profile["from_end"], profile[name], fmt, ds="steps-mid", ms=3, c=colour, label=tag)
    ax.axvline(HORIZONS[name] - 0.5, color=colour, linestyle=":", lw=1)
# 显示文字：距各品种序列末尾的交易日数
ax.set_xlabel("Sessions from the end of each product's series")
# 显示文字：标签非空的品种占比
ax.set_ylabel("Share of products with a non-null label")
ax.set_ylim(-0.05, 1.08)
# 显示文字：各标签在序列末尾为空的交易日数恰好等于各自的预测期限
# 显示文字：点线标出各标签的预测期限；涵盖整个面板的全部三十个品种
add_message_title(
    ax,
    "Each label nulls exactly its own horizon of trailing sessions",
    subtitle="Dotted lines mark each label's horizon; all thirty products, whole panel",
)
ax.legend(loc="center left", frameon=False)
# 显示文字：从各品种序列末尾倒数，各位置的非空标签占比。
show_with_alt(fig, "Non-null label rate by position from the end of each product's series.")

# %% [markdown]
# <a id="e-distribution-and-base-rate"></a>
#
# ## E. 分布与基准率
#
# 标签值的量级如何？在不同品种、不同市场状态下，同一量级的含义是否相同？从本节到 G 节，所有指标都在**开发窗口**内计算：只纳入留出测试期之前的交易日，并且只纳入标签结果在测试期开始前就已揭晓的交易日。第二个条件容易处理错。如果按行的观测日期筛选，就会保留 2023 年最后几周观测到、但五个或二十一个交易日后的结果落在 2024 年的行。这样一来，诊断看似没有接触留出期，实际上却读取了其中的价格。这里按 `_label_end` 筛选，即按标签窗口的结束日期筛选。该日期是从观测日开始，在本品种的序列中向后推移一个标签期限所得的日期。
#
# 标签文件本身保留所有行，包括留出集中的行：留出限制的是本笔记本可以查看的数据，后续阶段仍会收到这些行。

# %%
dev = {
    name: labels_df.with_columns(
        pl.col("timestamp").shift(-horizon).over("product").alias("_label_end")
    )
    .filter(pl.col("_label_end") < HOLDOUT_START)
    .drop_nulls(name)
    for name, horizon in HORIZONS.items()
}
for label_name, frame in dev.items():
    # 显示文字：`{label_name}`：开发窗口共 `{frame.height:,}` 行，最后一行的观测日期为 `{frame['timestamp'].max()}`，结果于 `{frame['_label_end'].max()}` 揭晓
    print(
        f"{label_name}: {frame.height:,} development rows, last one observed "
        f"{frame['timestamp'].max()} and resolved {frame['_label_end'].max()}"
    )

# %% [markdown]
# 两个标签绘在同一坐标系中，使用完全相同的分箱，计数轴采用对数刻度。期限延长，收益率分布必然变宽，值得考察的是它如何变宽。仅凭两个分布的宽度，无法判断月度标签的分布主体是均匀展宽，还是额外的概率质量集中到了两端尾部，而正是尾部决定了少数几行对平方误差模型的拟合有多大影响。横轴关于零对称，显示范围比两个标签各自的取值范围都窄，因此超出范围的行不绘出，在下方另行统计。即使中心分箱容纳了一万行，对数计数轴仍能让读者看清尾部分箱。

# %%
bins = np.linspace(-0.20, 0.20, 81)
styles = {
    VARIANT_LABEL: dict(color=COLORS["amber"], alpha=0.6, zorder=1),
    PRIMARY_LABEL: dict(color=COLORS["blue"], histtype="step", lw=2, zorder=2),
}
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
for name in (VARIANT_LABEL, PRIMARY_LABEL):
    series = dev[name][name]
    tag = f"{name}, std {series.std():.3f}, kurtosis {series.kurtosis():.1f}"
    ax.hist(series.to_numpy(), bins=bins, label=tag, **styles[name])
ax.axvline(0, color=COLORS["neutral"], linestyle="--", lw=0.8)
ax.set_yscale("log")
# 显示文字：按调整后的近月合约价格计算的远期收益率
ax.set_xlabel("Forward return on the adjusted front contract")
# 显示文字：各分箱行数（对数刻度）
ax.set_ylabel("Rows per bin, log scale")
# 显示文字：月度标签的概率质量从分布中心向两侧尾部转移
# 显示文字：开发窗口内使用相同分箱；超出横轴范围的行在下方另行统计
add_message_title(
    ax,
    "The monthly label moves mass out of the centre into both tails",
    subtitle="Identical bins, development window; rows beyond the axis are counted below",
)
ax.legend(loc="lower center", frameon=False)
# 显示文字：两个标签的直方图采用相同的分箱和对数计数轴。
show_with_alt(fig, "Histograms of both labels on identical bins and a log count axis.")

std = {name: dev[name][name].std() for name in LABEL_NAMES}
for name in LABEL_NAMES:
    outside = dev[name].filter(pl.col(name).abs() > bins[-1]).height
    # 显示文字：`{name}`：标准差 `{std[name]:.5f}`，峰度 `{dev[name][name].kurtosis():.2f}`，`{outside:,}` 行超出横轴范围
    print(
        f"{name}: std {std[name]:.5f}, kurtosis {dev[name][name].kurtosis():.2f}, "
        f"{outside:,} rows beyond the axis"
    )
root_h = math.sqrt(HORIZONS[VARIANT_LABEL] / PRIMARY_HORIZON)
ratio = std[VARIANT_LABEL] / std[PRIMARY_LABEL]
# 显示文字：分布宽度之比为 `{ratio:.2f}`，按期限平方根缩放推算的比值为 `{root_h:.2f}`
print(f"width ratio {ratio:.2f} against {root_h:.2f} under square-root-of-horizon scaling")

# %% [markdown]
# 第 7.2 节要求跟踪基准率随时间的变化。对于按横截面排序的连续标签，需要保持稳定的是模型排序时各品种之间的离散度：离散度一旦变化，同样的秩相关系数对应的收益也会不同。因此，先在每个交易日计算各品种之间的离散度，再按年对每日离散度取平均。这样就排除了整个面板在相邻交易日之间的共同变动，而这种变动是排序模型看不到的。

# %%
annual = (
    dev[PRIMARY_LABEL]
    .group_by("timestamp")
    .agg(pl.col(PRIMARY_LABEL).std().alias("dispersion"))
    .with_columns(pl.col("timestamp").dt.year().alias("year"))
    .group_by("year")
    .agg(pl.col("dispersion").mean())
    .sort("year")
)
peak, low = (annual.sort("dispersion", descending=d).row(0, named=True) for d in (True, False))
median_dispersion = annual["dispersion"].median()

fig, ax = plt.subplots(figsize=FIGSIZE["single_wide"])
ax.bar(annual["year"], annual["dispersion"], color=COLORS["blue"], width=0.7)
# 显示文字：各年度离散度的中位数
ax.axhline(median_dispersion, color=COLORS["copper"], linestyle="--", lw=1.2, label="median year")
ax.set_xticks(annual["year"].to_list()[::2])
# 显示文字：年份
ax.set_xlabel("Year")
# 显示文字：品种间标准差的交易日均值
ax.set_ylabel("Cross-product std, mean over sessions")
# 显示文字：波动最大年份的品种间离散度接近最平静年份的两倍
# 显示文字：`{PRIMARY_LABEL}` 每日品种间离散度的年度均值
add_message_title(
    ax,
    "Cross-product dispersion nearly doubles from quietest year to loudest",
    subtitle=f"Daily spread across products in {PRIMARY_LABEL}, averaged over each year",
)
ax.legend(loc="upper left", frameon=False)
# 显示文字：主标签每日品种间离散度的年度均值。
show_with_alt(fig, "Annual mean of the daily cross-product dispersion of the primary label.")

# 显示文字：离散度峰值为 `{peak['dispersion']:.1%}`（`{peak['year']:.0f}` 年），最低值为 `{low['dispersion']:.1%}`（`{low['year']:.0f}` 年），两者之比为 `{peak['dispersion'] / low['dispersion']:.2f}`；各年度的中位数为 `{median_dispersion:.1%}`
print(
    f"dispersion peaks at {peak['dispersion']:.1%} in {peak['year']:.0f} against "
    f"{low['dispersion']:.1%} in {low['year']:.0f}, a ratio of "
    f"{peak['dispersion'] / low['dispersion']:.2f}; median year {median_dispersion:.1%}"
)

# %% [markdown]
# 在各板块内分别考察离散度，就能看出为何不宜将所有品种合并后按同一尺度拟合。能源和美国国债品种共用同一列标签，但标签在两个板块中的分布宽度相差很大。因此，在合并数据上拟合的平方误差模型会把大部分拟合能力用在高波动板块，将美国国债的大幅价格变动当作噪声。这解释了为何要按品种间的相对排名交易，也是 `03_financial_features` 对特征进行板块内归一化的依据。

# %%
sector_std = (
    dev[PRIMARY_LABEL]
    .group_by("sector")
    .agg(pl.col(PRIMARY_LABEL).std().alias("std"))
    .with_columns(pl.col("sector").str.replace_all("_", " ").str.to_titlecase().alias("label"))
    .sort("std")
)
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.barh(sector_std["label"], sector_std["std"], color=COLORS["blue"], height=0.65)
# 显示文字：开发窗口内 `{PRIMARY_LABEL}` 的标准差
ax.set_xlabel(f"Standard deviation of {PRIMARY_LABEL}, development window")
# 显示文字：同一目标变量在能源板块的分布远宽于美国国债板块
# 显示文字：开发窗口内各板块的标签标准差
add_message_title(
    ax,
    "One shared target is far wider in energy than in treasuries",
    subtitle="Standard deviation of the label within each sector, development window",
)
# 显示文字：按品种所属板块计算的主标签标准差。
show_with_alt(fig, "Standard deviation of the primary label by product sector.")

narrow, wide = sector_std.row(0, named=True), sector_std.row(-1, named=True)
# 显示文字：同一标签的标准差从 `{narrow['std']:.6f}`（`{narrow['sector']}` 板块）到 `{wide['std']:.6f}`（`{wide['sector']}` 板块）不等，最大值为最小值的 `{wide['std'] / narrow['std']:.1f}` 倍
print(
    f"on one shared label the standard deviation runs from {narrow['std']:.6f} in "
    f"{narrow['sector']} to {wide['std']:.6f} in {wide['sector']}, a factor of "
    f"{wide['std'] / narrow['std']:.1f}"
)

# %% [markdown] tags=["results"]
# 在开发窗口内，周度标签的标准差为 0.03144，月度标签为 0.06421，月度与周度之比为 2.04，而按期限平方根缩放推算的比值为 2.05。同一列目标值的尺度在两个方面并不统一：从年度看，每日品种间离散度的年度均值在 2020 年达到峰值 3.9%，各年度的中位数为 2.7%；从板块看，周度标签的板块内标准差从美国国债板块的 0.008212 到能源板块的 0.055922 不等，最宽与最窄板块的分布宽度之比为 6.8x。

# %% [markdown]
# <a id="f-overlap-and-effective-sample-size"></a>
#
# ## F. 窗口重叠与有效样本量
#
# 每个交易日都生成一个标签，但五个交易日的收益率涵盖五个交易日，因此今天和明天的标签有四天的价格变动相同。输入有重叠的行不能视为相互独立的证据。把这些行当作独立观测，会低估统计量自身的不确定性。下面用两种方法衡量这种重叠的程度。
#
# 第一种方法是计算标签与其滞后值的自相关。如果相邻两行之间的联系仅来自窗口的重叠部分，自相关就应随滞后期线性下降，并在窗口不再重叠时降至零，此时的滞后期恰好等于标签期限。如果超过这一滞后期仍有相关性，就说明该品种过去的收益率确实能预测其未来收益率，这是另一种现象。
#
# 第二种方法把行数换算为独立观测数。第 7.2 节根据每行前瞻窗口中未被其他标签窗口覆盖的份额，即该行的平均独特性，给每行赋权，再将权重相加。若每个交易日都生成一个五个交易日的标签，那么它与前后相邻的标签分别共享五天价格变动中的四天。因此，每行的权重趋近于五分之一，权重之和趋近于总行数的五分之一。`effective_sample_size` 按品种分别计算，因为窗口只在同一品种内相互重叠。
#
# 这两项计算都使用 `session`。它沿完整序列给每个品种的结算日顺序编号，而不是按各行在开发期数据表中的位置编号。开发期数据表缺少因窗口跨越缺口而被置为空值的行，也缺少序列末尾根本没有前瞻窗口的行。如果只按保留下来的行编号，缺口两侧的行就会显得相邻，从而把实际上毫无重叠的窗口配成一对。
#
# 这两个数值都不决定**剔除间隔**。这个间隔是训练折与随后的验证折之间剔除的一段交易日，目的是确保任何训练行的结果都不会在模型评分窗口内才确定。按构造，该间隔等于标签期限。这两个数值说明的是，保留下来的训练行实际提供了多少独立证据。

# %%
max_lag = HORIZONS[VARIANT_LABEL] + 4
acf = {
    name: panel_autocorrelation(
        dev[name], name, max_lag=max_lag, bar_col="session", entity_col="product"
    )
    for name in LABEL_NAMES
}

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
lags = np.arange(1, max_lag + 1)
for name, colour in zip(LABEL_NAMES, (COLORS["blue"], COLORS["amber"]), strict=True):
    ax.plot(lags, acf[name], "o-", ms=3, c=colour, lw=1.8, label=name)
    ax.axvline(HORIZONS[name], color=colour, linestyle=":", lw=1.5)
ax.axhline(0, color=COLORS["neutral"], lw=0.8)
# 显示文字：滞后期（交易日）
ax.set_xlabel("Lag in trading sessions")
# 显示文字：面板自相关系数
ax.set_ylabel("Panel autocorrelation")
# 显示文字：滞后期达到各标签自身的期限时，窗口重叠降至零
# 显示文字：点线标出各标签的期限，超过相应滞后期后，窗口不再重叠
add_message_title(
    ax,
    "The overlap in each label decays to zero at its own horizon",
    subtitle="Dotted lines mark each horizon, the lag beyond which no window is shared",
)
ax.legend(loc="upper right", frameon=False)
# 显示文字：两个标签的面板自相关系数随滞后期（以交易日计）的变化。
show_with_alt(fig, "Panel autocorrelation of both labels against lag in trading sessions.")

for label_name, horizon in HORIZONS.items():
    n_rows, n_eff = effective_sample_size(
        dev[label_name], horizon=horizon, bar_col="session", entity_col="product"
    )
    # 显示文字：`{label_name}`：N=`{n_rows:,}`，N_eff=`{n_eff:,.0f}`，比值为 `{n_eff / n_rows:.4f}`，窗口按此程度充分重叠时的参考值为 `{1 / horizon:.4f}`；滞后一个交易日时自相关系数为 `{acf[label_name][0]:.3f}`，滞后期等于标签期限时为 `{acf[label_name][horizon - 1]:.3f}`
    print(
        f"{label_name}: N={n_rows:,}, N_eff={n_eff:,.0f}, ratio {n_eff / n_rows:.4f} against "
        f"{1 / horizon:.4f} for windows overlapping this fully; autocorrelation "
        f"{acf[label_name][0]:.3f} at lag one, {acf[label_name][horizon - 1]:.3f} at its horizon"
    )

# %% [markdown] tags=["results"]
# 周标签在开发期的 97,921 行相当于 19,611 个有效观测，比值为 0.2003，而五个交易日的窗口充分重叠时对应的参考值为 0.2000。月标签的 97,393 行相当于 4,669 个有效观测，比值为 0.0479，参考值为 0.0476。两个比值都略高于各自的参考值，因为每个品种的序列都有首尾两端，两端的窗口与相邻窗口重叠的个数少于序列内部，而参考值假设每个窗口都充分参与重叠。周标签的自相关系数从滞后一个交易日时的 0.797 降至滞后五个交易日时的 -0.004。月标签则从滞后一个交易日时的 0.950 降至滞后二十一个交易日时的 -0.014。两者都沿直线下降，在各自的标签期限处降至零附近，此后不再有自相关。

# %% [markdown]
# <a id="g-baseline-floor"></a>
#
# ## G. 基准水平
#
# 在构建任何特征之前，先用主标签评估一个信号，以便衡量后续的改进幅度。这个信号就是 A 节假设中提到的**持有收益**：取近月合约与次近月合约价格之比的自然对数，再按两者到期时间之差折算为年率，
#
# $$c_{p,t} = \frac{12}{m^{(1)}_{p,t} - m^{(0)}_{p,t}} \, \ln \frac{F^{(0)}_{p,t}}{F^{(1)}_{p,t}}$$
#
# 其中，上标表示当日有报价的合约按到期先后排列的顺序，$m$ 表示合约月份，两个价格都使用**原始**结算价。如果对两条调整后的序列求差，得到的会是历次换月的累积影响，而非当日的期货曲线。合约顺序由每行的 `contract_month` 确定，不能用 `position`，因为后者按成交量排序，在换月前后会把即将到期的合约排在第二位。近月升水时，持有收益为正；近月贴水时为负。这就是 [`03_financial_features`](03_financial_features.ipynb) 构建的 `carry_pct` 特征。
#
# 评分指标是**信息系数**：在每个交易日有报价的品种之间，计算信号与标签的秩相关系数，再对各交易日取平均。策略按同一交易日内各品种的排名交易，因此排名模型也应按这种方式评分。只有当日报价品种数至少达到通常数量的一半时，才为该交易日评分。采用比例而非固定数量，使这条规则在不同规模的品种池中具有相同的含义。低于这一门槛的交易日不计入平均值。
#
# 该均值的标准误经过 HAC 调整，即采用异方差与自相关一致的 Newey-West 估计量。相邻观测含有相同信息时，这种估计会扩大误差条。这里需要调整的原因，F 节已经作了量化：连续五个交易日的五日标签，在很大程度上相当于把同一周的收益率观测了五次，而常规标准误把它们当作五次独立观测。下方同时输出两种统计量，以便看出调整幅度。

# %%
carry = expiry_ordered_curve(bars).select(
    "product",
    "timestamp",
    annualized_carry(pl.col("f0"), pl.col("f1"), pl.col("m0"), pl.col("m1")).alias("carry"),
)
baseline = (
    dev[PRIMARY_LABEL].join(carry, on=["product", "timestamp"], how="inner").drop_nulls("carry")
)
min_obs = int(baseline.group_by("timestamp").len()["len"].median() // 2)

ic = cross_sectional_ic_series(
    baseline,
    baseline,
    pred_col="carry",
    ret_col=PRIMARY_LABEL,
    date_col="timestamp",
    entity_col="product",
    min_obs=min_obs,
).sort("timestamp")  # 只有按时间顺序排列，HAC 自协方差才有意义
stats = compute_ic_hac_stats(ic, ic_col="ic", label_horizon=PRIMARY_HORIZON)

# 显示文字：用开发期 `{dev[PRIMARY_LABEL].height:,}` 行中的 `{baseline.height:,}` 行评估持有收益信号与 `{PRIMARY_LABEL}` 的关系，其余行没有第二份合约的报价
#   `{ic.height:,}` 个交易日中有 `{stats['n_periods']:,}` 个参与评分，其余交易日的报价品种数低于 `{min_obs}` 个的门槛；平均 IC 为 `{stats['mean_ic']:.4f}`
#   采用 `{stats['effective_lags']}` 个 Bartlett 滞后项，HAC t 统计量为 `{stats['t_stat']:.2f}`，未经调整的 t 统计量为 `{stats['naive_t_stat']:.2f}`，p 值为 `{stats['p_value']:.3g}`
print(
    f"Carry against {PRIMARY_LABEL} on {baseline.height:,} of the "
    f"{dev[PRIMARY_LABEL].height:,} development rows; the rest have no second contract quoted"
    f"\n  {stats['n_periods']:,} of {ic.height:,} sessions scored, the others below the "
    f"{min_obs}-product floor; mean IC {stats['mean_ic']:.4f}"
    f"\n  HAC t {stats['t_stat']:.2f} on {stats['effective_lags']} Bartlett lags, "
    f"naive t {stats['naive_t_stat']:.2f}, p {stats['p_value']:.3g}"
)

# %% [markdown] tags=["results"]
# 开发期的 3,350 个交易日中，有 3,337 个交易日至少有 14 个品种报价。在这些交易日，持有收益信号与周标签的平均信息系数为 0.0236，正号与近月升水假设的预期一致。采用常规标准误时，t 统计量为 5.42。Newey-West 规则在这里选取了 8 个滞后项，多于仅按标签期限所需的四个；HAC 调整后的 t 统计量为 2.80，p 值为 0.0051。因此，各特征要超越的基准是 0.0236 的平均 IC。对窗口重叠作出校正后，该水平仍显著异于零。

# %% [markdown]
# <a id="h-artifacts-and-the-audit-record"></a>
#
# ## H. 产物与审计记录
#
# 每个标签分别写入一个 parquet 文件，旁边各有一个小型 JSON 文件，称为**摘要伴随文件**。借助它，无需读取 parquet 文件就能判断“这份数据和上次的一样吗”，也能查明数据来源。它记录文件中各值的哈希值：只要有一个值改变，哈希值就会改变，但仅调整行序不会改变哈希值。它还记录行数、标识一行所用的列、写入文件的笔记本，并在 `inputs` 中记录构建标签所用价格数据的哈希值。最后这个字段可以区分重新运行时用的是同一份下载数据还是更新后下载的数据，否则两种情况无从区分。
#
# 每行由日期、品种和 `position` 共同标识。在这两个文件中，`position` 始终为零，仍将它保留在键中，是因为它明确了标签描述的是近月合约，而非某个远月合约。

# %%
for label_name in LABEL_NAMES:
    keys = ["timestamp", "product", "position"]
    record = write_artifact(
        labels_df.select([*keys, label_name]).drop_nulls(),
        LABELS_DIR / f"{label_name}.parquet",
        keys=keys,
        written_by="02_labels",
        inputs={"market_data": MARKET_DATA_DIGEST},
    )
    # 显示文字：`{label_name}`.parquet：`{record['n_rows']:,}` 行，摘要 `{record['digest']}`
    print(f"{label_name}.parquet: {record['n_rows']:,} rows, digest {record['digest']}")

# %% [markdown]
# 下面是第 7.2 节要求在完成标签定义时生成的记录，每个标签一行，直接取自上面计算的数值，无需手工填写。`consumed by` 一行给出了标签的后续用途：`04_model_based_features` 和 `05_evaluation` 都用主标签评估各自构建的特征，各模型笔记本则通过 `utils/modeling.py` 读取两个文件，每个标签分别训练一次。

# %%
readers = {
    PRIMARY_LABEL: "04_model_based_features.py and 05_evaluation.py, then the model notebooks",
    VARIANT_LABEL: "the model notebooks through utils/modeling.py, as the second label",
}
# 显示文字：标签审计记录
print("\nLabel audit record")
for label_name, horizon in HORIZONS.items():
    frame = dev[label_name]
    # 显示文字：`{label_name}`
    #   锚点       t 时刻经比例调整的近月合约结算价
    #   期限       按该品种自身的交易日历计 `{horizon}` 个交易日
    #   结果确定   固定在 t+h 确定；采用每日结算价，无需处理日内先后顺序冲突
    #   重叠       相邻两行共享 `{horizon - 1}` 个交易日
    #   基准水平   均值 `{frame[label_name].mean():+.5f}`，标准差 `{frame[label_name].std():.5f}`
    #   使用方     `{readers[label_name]}`
    print(
        f"\n{label_name}\n  anchor       ratio-adjusted front-contract settlement at t"
        f"\n  horizon      {horizon} trading sessions on the product's own calendar"
        f"\n  resolution   fixed at t+h; daily settlements need no intraday tie-break"
        f"\n  overlap      {horizon - 1} sessions shared by consecutive rows"
        f"\n  base rate    mean {frame[label_name].mean():+.5f}, std {frame[label_name].std():.5f}"
        f"\n  consumed by  {readers[label_name]}"
    )

# %% [markdown]
# <a id="what-the-labels-hold-and-what-they-owe"></a>
#
# ## 标签包含哪些值，应覆盖哪些记录
#
# 对于本阶段刚写出的文件，有两个问题要回答，而已有的行只能回答其中一个。第一个问题是各列包含什么：有没有空值，恰好为零的值占多少，极端值离分布主体有多远，有没有常数列。若某项越过阈值，需要用一句话说明，单凭越过阈值不能下结论。
#
# 第二个问题是覆盖率，计算时需要从标签以外取得分母。**参照是 `front`**，它包含各品种近月合约实际结算的每个交易日，原则上可以据此计算前瞻收益率。只比较两个标签，会漏掉两者同时缺失的交易日；分别与结算面板比较，就不会漏掉这些日期。
#
# 单凭一个百分比不能下结论，因此在输出覆盖率之前，要先为每个标签说明哪些位置允许缺失。在一个品种历史记录的最后 `horizon` 个结算日，无需给出前瞻收益率，因为确定收益率所需的期末价格已超出样本范围。计数按 `(product, position)` 这个组合进行，而非仅按品种进行，因为每一行描述的是这个组合，只按品种计数会把不同合约位置合并到同一区间。最终核验需要解释的是剩余缺口，即合约自身区间内缺失、无法用标签期限解释的键。

# %%
LABEL_KEY = ["product", "position", "timestamp"]
expected_keys = front.select(LABEL_KEY).unique()
# 显示文字：结算面板：`{expected_keys.height:,}` 个 (product, position, session) 键，涵盖 `{expected_keys['product'].n_unique()}` 个品种和 `{expected_keys['timestamp'].n_unique()}` 个交易日
print(
    f"settlement panel: {expected_keys.height:,} (product, position, session) keys across "
    f"{expected_keys['product'].n_unique()} products and "
    f"{expected_keys['timestamp'].n_unique()} sessions\n"
)
for label_name in LABEL_NAMES:
    written = labels_df.select([*LABEL_KEY, label_name]).drop_nulls()
    render_quality_report(
        quality_report(
            written,
            name=label_name,
            key_columns=LABEL_KEY,
            expected=expected_keys,
            keys=LABEL_KEY,
            entity=["product", "position"],
            session="timestamp",
            expected_missing={
                "trailing": (
                    HORIZONS[label_name],
                    f"{HORIZONS[label_name]}-settlement forward window past the end of the sample",
                )
            },
        )
    )
    print()

# %% [markdown]
# <a id="sign-off"></a>
#
# ### 核验结论
#
# **两个标签都完整，样本末尾的缺口恰好等于标签期限。** 结算面板含有 113,476 个近月合约键，涵盖 30 个品种和 3,872 个交易日。`fwd_ret_5d` 的覆盖率为 99.85%，`fwd_ret_21d` 为 99.39%。在样本末尾，30 个品种各自缺失的键数都恰好等于相应的标签期限，两个标签分别合计缺失 150 和 630 个键，没有一个品种多缺。输出中也没有结算面板以外的键。
#
# **五个结算日期限的剩余缺口为 15 个键，二十一个结算日期限为 63 个键，两者都出现在同样的三个品种中。** 这些缺口位于品种自身的序列内部，每个品种缺失的数量恰好等于一个标签期限：短期限缺 5 个结算日，长期限缺 21 个。当一个品种的结算日序列中断时，跨过断点的前瞻窗口就不完整，因此不给出标签，以免跨越缺口计算收益率。受影响的只有三十个品种中的三个，即便在较长期限下，缺失的键也仅占面板的 0.06%，因此没有改变任何交叉验证折或排名。仍要输出这个剩余缺口，因为如果从不报告，即使缺口扩大也不会有人察觉。
#
# **两个标签都没有任何一列越过分布阈值。** 两者都不是常数，都不含非有限值，也都没有大量取值集中在零点。期货前瞻收益率几乎不会恰好为零，其分布具有厚尾；这里没有对任何值做缩尾处理。
# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **使用期货面板时，动手编写代码前要先明确每种价格序列能回答什么问题。** 收益率必须用换月调整后的序列计算，否则换月价差会被计作利润。期限结构指标必须用原始价格序列计算，否则衡量的就是历次换月的累积影响。这两条序列看似可以互换，实际各有用途。
# 2. **逐行解释标签缺失的原因，仅统计有标签的行还不够。** 序列末尾窗口不完整、窗口内部出现断点、窗口越过一个品种的末尾进入下一个品种，这些情况都可能悄无声息地产生貌似合理的数字。只有逐项核对，要求所有类别的行数之和等于数据表的总行数，才能发现这些问题。
# 3. **诊断可使用哪些数据，取决于结果确定的日期，而非信号被观测到的日期。** 如果一行在测试期之前就已观测到，但其结果到测试期内才确定，那么它就属于测试期。因此，可用数据的边界要从测试期边界向前推一个标签期限，按各品种自身的交易日计数。
# 4. **前瞻窗口重叠时，行数会夸大证据量。** 有效样本量说明高估了多少。折与折之间的剔除间隔由前瞻窗口决定，与有效样本量无关。
# 5. **拟合模型前，要检查同一目标列在各处是否具有相同含义。** 这个标签的离散程度在不同板块间相差达七倍，因此有理由按品种间的相对排名建模，而不宜把所有品种合在同一尺度上做回归。
#
# **已知局限。** 标签按收盘到收盘计算收益率，而回测在周一开盘时成交，这里没有衡量两者的差异。品种池采用固定的三十个品种，没有在各历史时点按当时的流动性筛选。窗口完整性检查以每个品种的实际结算日代表其交易日历。D 节能界定这种替代可能造成的偏差，却无法确认两者完全一致：如果整个板块都缺少同一段记录，就无法与节假日休市区分，除非缺失时长超过日历跨度断言允许的上限。基准仅包含一个信号，只用到期最近的两份合约构建。
#
# **下一步**：[`03_financial_features`](03_financial_features.ipynb) 使用同一结算面板构建持有收益、动量、季节性和复合特征，[`05_evaluation`](05_evaluation.ipynb) 则首次用这里写出的主标签评估这些特征。
