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
# <a id="fx-pairs-label-engineering"></a>
#
# # 外汇货币对：标签工程
#
# 本案例中的每个模型都以这里定义的标签为预测目标，因此，标签一旦出错，构造时不会报错，却会影响后续的每项指标和每次回测。本笔记本明确按哪个价格买入、按哪个价格卖出，验证每个有标签的行都在同一货币对内拥有完整的前瞻窗口，衡量这些行包含多少独立信息，检验仅凭过去一段时间的收益率已经能预测什么，并写出供评估和建模笔记本读取的标签文件。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 在计算任何前瞻收益率之前，先按照实际做交易决策所用的交易日，聚合连续报价的 K 线序列
# - 编写断言，使其在前瞻收益率的窗口不完整、计算跨越两种不同交易工具，或窗口跨越某种工具停止报价的时段时失败
# - 根据前瞻收益率的结束日期而非起始日期，将诊断限定在结果已知的历史数据内
# - 衡量相邻两行的前瞻窗口有多少重叠，并将行数换算为相当的独立观测数
# - 衡量仅凭过去一段时间的收益率能多准确地对明日收益率排序，为后续特征设定需要超越的基准，并在计算标准误时考虑窗口重叠造成的行间依赖
#
# <a id="book-reference-prerequisites-and-artifacts"></a>
#
# ## 书中对应章节、前置条件与产物
#
# 对应第 7 章第 7.2 节。本笔记本通过 `load_fx_pairs()` 读取四小时现货 K 线，其覆盖范围已由 [`01_feasibility_analysis`](01_feasibility_analysis.ipynb) 确认；同时读取 `config/setup.yaml`，其中声明了货币对范围、标签集、各标签期限和留出集的起始日期。本笔记本写出 `labels/fwd_ret_1d.parquet`、`labels/fwd_ret_5d.parquet` 和 `labels/fwd_ret_21d.parquet`。[`05_evaluation`](05_evaluation.ipynb) 读取这三个文件，并根据 `setup.yaml` 确定主标签；从 [`06_linear`](06_linear.ipynb) 开始，各建模笔记本均使用主标签训练模型。

# %%
# 中文说明
# 外汇货币对：标签工程。
"""FX Pairs: Label Engineering."""

import math
from datetime import date

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import yaml
from ml4t.diagnostic.metrics import compute_ic_hac_stats, cross_sectional_ic_series
from ml4t.diagnostic.splitters.calendar import TradingCalendar

from case_studies.utils.artifact_digest import value_digest, write_artifact
from case_studies.utils.artifact_quality import quality_report, render_quality_report
from case_studies.utils.label_diagnostics import effective_sample_size, panel_autocorrelation
from case_studies.utils.warning_policy import apply_notebook_warning_policy
from data import load_fx_pairs
from utils.artifact_specs import resolve_label_horizon
from utils.paths import get_case_study_dir
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

apply_notebook_warning_policy()

CASE_STUDY_ID = "fx_pairs"
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
LABELS_DIR = CASE_DIR / "labels"

# %% [markdown]
# 这两个参数默认均未设置，下文会读取它们。`START_DATE` 将历史数据的起始日期推后；`MAX_SYMBOLS` 只保留按字母顺序排在最前面的若干货币对。设置其中任何一个参数都能缩短运行时间，代价是面板数据减少：G 节的秩相关系数和 E 节的横截面离散度都要求每个交易日有足够多的货币对才有意义。

# %% tags=["parameters"]
MAX_SYMBOLS = None
START_DATE = None

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 定义标签所需的全部参数都在 `config/setup.yaml` 中声明，并在此处绑定到变量。若在单元格里直接写入期限或边界，就相当于把流程中其他环节从文件读取的值又抄了一份。只要其中一处被修改，两处就会不一致。
#
# 一个**交易日**按该市场自身的规则划分。即期外汇从周日晚间到周五晚间连续报价。在交易所，收盘铃标志着一天结束；在这里，则要由交易日历划分哪一刻是前一天的结束、后一天的开始。B 节确定并应用这项划分。下文的所有期限均按交易日数计算，不按自然日数计算。
#
# `resolve_label_horizon` 优先使用显式声明的 `labels.horizons` 条目，未声明时则使用交叉验证的缓冲间隔。之所以将这两个字段分开，是因为保持各折独立所需的间隔不一定等于结果确定所需的期限。本例中两者恰好一致，三个期限均以交易日为单位声明。
#
# 下文输出每个参数值时，都用一句话说明它决定什么，而非只列出名称和数值。读者要判断这些做法能否用于自己的数据，就需要知道改变参数值会带来什么变化。

# %%
setup = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())

PRIMARY_LABEL = setup["labels"]["primary"]
LABEL_NAMES = [PRIMARY_LABEL, *setup["labels"].get("variants", [])]
HORIZONS = {
    name: int(resolve_label_horizon(CASE_STUDY_ID, name, setup).rstrip("Dd"))
    for name in LABEL_NAMES
}
PRIMARY_HORIZON = HORIZONS[PRIMARY_LABEL]
LONGEST_LABEL = max(HORIZONS, key=HORIZONS.get)
HOLDOUT_START = date.fromisoformat(setup["evaluation"]["holdout_start"])
HOLDOUT_END = date.fromisoformat(setup["evaluation"]["holdout_end"])
CALENDAR = setup["decision"]["session_calendar"]
RANKED_RETURNS = [name for name in setup["features"]["ranked"] if name.startswith("ret_")]
LOOKBACK = max(int(name.removeprefix("ret_").removesuffix("d")) for name in RANKED_RETURNS)

# 显示文字：`{PRIMARY_LABEL}` 是所有模型训练时使用的标签，表示
print(f"{PRIMARY_LABEL} is the label every model is trained on: the spot return over the")
# 显示文字：未来 `{PRIMARY_HORIZON}` 个交易日`{'s' * (PRIMARY_HORIZON != 1)}`的现货收益率，与
print(f"  next {PRIMARY_HORIZON} session{'s' * (PRIMARY_HORIZON != 1)}, matching the")
# 显示文字：`{setup['decision']['cadence']}` 的调仓频率一致。
print(f"  {setup['decision']['cadence']} cadence at which positions may be changed.")
for name in LABEL_NAMES[1:]:
    # 显示文字：同时写出 `{name}`，期限为 `{HORIZONS[name]}` 个交易日，以便后续
    print(f"{name} is written alongside it, over {HORIZONS[name]} sessions, so a later")
    # 显示文字：笔记本检验同一排序在多长的期限内仍然成立。
    print("  notebook can ask how far out the same ordering still holds.")
# 显示文字：`{CALENDAR}` 日历决定每根四小时 K 线归属哪个交易日，因为
print(f"The {CALENDAR} calendar decides which four-hour bar belongs to which session, because")
# 显示文字：即期外汇全天候报价。留出集从 `{HOLDOUT_START}` 开始，到
print(f"  spot currencies quote around the clock. The holdout runs {HOLDOUT_START} to")
# 显示文字：`{HOLDOUT_END}` 结束。下文的诊断均不读取窗口在留出集内结束的收益率。
print(f"  {HOLDOUT_END}; no diagnostic below reads a return that finishes inside it.")
# 显示文字：G 节检验的信号是过去 `{LOOKBACK}` 个交易日的收益率，其回看期最长，
print(f"The signal Section G measures is the trailing {LOOKBACK}-session return, the longest")
# 显示文字：比较范围是 setup.yaml 用于货币对横截面排序的各项历史收益率（`{', '.join(RANKED_RETURNS)}`）。
print(f"  of the trailing returns setup.yaml ranks across pairs ({', '.join(RANKED_RETURNS)}).")

# %% [markdown]
# <a id="a-the-learning-task"></a>
#
# ## A. 学习任务
#
# `setup.yaml::mapping` 描述的策略每天对二十个货币对排序一次，买入排名靠前的，卖出排名靠后的。因此，要预测的是相对表现：问题不在于某个货币对会上涨与否，而在于它最终排在其余十九个货币对的什么位置。预测目标因此是各货币对自身的前瞻现货收益率，而模型的评价依据是它对这些收益率给出的排序。
#
# 现阶段尚未确定应沿哪个方向排序。`setup.yaml::mapping` 指定按动量排序，而 `setup.yaml::features` 随后声明了两类特征，它们使用相同的历史价格，对效应方向的判断却相反：动量假设货币对会延续已有走势，均值回归则假设货币对偏离自身近期价格区间后会回归。两种解释都使用相同的前瞻收益率作为标签。`03_financial_features` 构建两类特征，`05_evaluation` 分别测量各期限上的效应符号。因此，下文 G 节报告实测符号，而不预设符号再加以验证。
#
# 决策频率由 `setup.yaml::decision` 指定：观察纽约时间下午 5 点的收盘价，据此在下一根 K 线的开盘价建仓，因此主标签的期限为一个交易日。两个变体分别检验同一关系在一周和一个月内能否带来收益。它们考察的是效应衰减多快、投资组合需要多频繁地换仓，并未另提假设。因此，G 节只用主标签衡量基准信号的表现，`05_evaluation` 则比较三个标签。

# %% [markdown]
# <a id="b-preparation-before-the-label"></a>
#
# ## B. 构建标签前的准备
#
# 即期外汇没有统一的交易所收盘时点，因此日 K 线须按约定划分，无法直接观测。数据商提供带 UTC 时间戳的四小时 K 线，交易决策则以纽约时间下午 5 点的换日时点为准。每二十四小时中有八个小时，两种计时方式会把 K 线归入不同的自然日。`TradingCalendar` 根据 `setup.yaml::decision.session_calendar` 声明的交易场所日历，将每根四小时 K 线归入其实际所属的交易日。日收盘价取自该交易日的最后一根 K 线，而非 UTC 午夜前的最后一根。若改按 UTC 日期聚合，就会把周日晚间的 K 线和周一交易日的数据放在同一行。
#
# 聚合时先在每个交易日分组内排序，再取最后一根 K 线，因为 Polars 的 `group_by` 不保证保留输入顺序。若随意取当天某根 K 线作为日收盘价，结果会出错，却不会抛出异常。
#
# 移位之前不做任何资格筛选，这个顺序很重要：一旦删除序列中间的行，移位就只会对剩余行计数，期限便不再按交易日衡量，窗口也会在不报错的情况下跨过被删除的时段。货币对范围固定为 `setup.yaml` 声明的二十个货币对，因此带有 `01_feasibility_analysis` 所记录的选择偏差。
#
# 下文不只给出数量，还按这个市场的分类逐一列出货币对。一方为美元的货币对由银行直接报价；不含美元的货币对称为**交叉盘**，其报价由两个含美元的货币对的报价合成，因此交易成本更高。在构建标签前值得先看清这一构成：交叉盘随两个美元汇率而非一个美元汇率变动，因此，货币对范围内有多少交叉盘也会影响其收益率特征。


# %%
def to_daily_sessions(bars: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 聚合四小时 K 线，使每个货币对在每个交易日各占一行。
    """Aggregate four-hour bars to one row per pair and trading session."""
    sessions = TradingCalendar(CALENDAR).get_sessions(pd.DatetimeIndex(bars["timestamp"]))
    return (
        bars.rename({"timestamp": "bar_ts"})
        .with_columns(pl.Series("timestamp", sessions.values).cast(pl.Date))
        .drop_nulls("timestamp")
        .group_by(["symbol", "timestamp"])
        .agg(pl.col("close").sort_by("bar_ts").last())
        .sort(["symbol", "timestamp"])
    )


bars = load_fx_pairs(frequency="4h", start_date=START_DATE, end_date=str(HOLDOUT_END))
prices = to_daily_sessions(bars.select(["symbol", "timestamp", "close"]))
if MAX_SYMBOLS is not None:
    keep = sorted(prices["symbol"].unique().to_list())[:MAX_SYMBOLS]
    prices = prices.filter(pl.col("symbol").is_in(keep))

assert prices.filter(pl.col("timestamp").dt.weekday() > 5).height == 0, "weekend session"

# 计算构建标签所用数据的摘要，并将其记入每个标签的 `inputs`：否则，使用重新下载的更新数据再次运行，将无法与本次运行区分。
MARKET_DATA_DIGEST = value_digest(prices, ["symbol", "timestamp", "close"])

universe = sorted(prices["symbol"].unique().to_list())
against_usd, crosses = [s for s in universe if "USD" in s], [s for s in universe if "USD" not in s]
# 显示文字：`{len(universe)}` 个货币对，`{prices.height:,}` 条货币对与交易日观测记录
print(f"{len(universe)} pairs, {prices.height:,} pair-sessions")
# 显示文字：交易日范围：`{prices['timestamp'].min()}` 至 `{prices['timestamp'].max()}`
print(f"Sessions {prices['timestamp'].min()} to {prices['timestamp'].max()}")
# 显示文字：`{len(against_usd)}` 个货币对直接兑美元报价：`{', '.join(against_usd)}`
print(f"{len(against_usd)} quote against the US dollar: {', '.join(against_usd)}")
# 显示文字：`{len(crosses)}` 个是交叉盘，报价由两个含美元的货币对合成，因此买卖
print(f"{len(crosses)} are crosses, combined from two dollar pairs and so quoted at a wider")
# 显示文字：价差较宽：`{', '.join(crosses)}`
print(f"  spread: {', '.join(crosses)}")
print(f"market_data digest: {MARKET_DATA_DIGEST}")

# %% [markdown]
# <a id="c-label-construction"></a>
#
# ## C. 构建标签
#
# 三个期限共用同一套成交价格约定，只需定义一次：
#
# $$r^{(h)}_{i,t} = \frac{P_{i,t+h}}{P_{i,t}} - 1$$
#
# 其中，$P$ 是货币对 $i$ 在纽约时间下午 5 点的收盘价，$t+h$ 表示沿该货币对的交易日向后数 $h$ 个交易日。这就是第 7.2 节的收盘到收盘约定。回测的实际成交时点不同：`setup.yaml::decision.execution_delay` 规定按下一根 K 线的开盘价成交，比计算该收益率所用的起始价格晚几个小时。因此，使用这一标签训练的模型所预测的收益比实际能获得的略多，两者之差是一项成本，本笔记本并未衡量。
#
# 这里在完整的交易日序列上生成两个辅助编号列，因为两列都只有在删除任何行之前编号才有意义。`from_end` 从每个货币对的最后一个交易日倒数，用于 D 节的边界分布图；`session` 按时间顺序为各货币对的交易日编号，以便滤除尾部空值和留出集后，F 节的重叠统计仍按交易日计数。标签 Parquet 文件只选取三列，不包含这两个辅助列。


# %%
def forward_return(df: pl.DataFrame, horizon: int, name: str) -> pl.DataFrame:
    # 中文说明
    # 分别计算各货币对跨 `horizon` 个交易日的收盘到收盘收益率。
    """Close-to-close return over `horizon` trading sessions, per pair."""
    return df.with_columns(
        (pl.col("close").shift(-horizon).over("symbol") / pl.col("close") - 1).alias(name)
    )


labels_df = prices.with_columns(
    (pl.len().over("symbol") - 1 - pl.int_range(pl.len()).over("symbol")).alias("from_end"),
    pl.int_range(pl.len()).over("symbol").alias("session"),
)
for label_name, horizon in HORIZONS.items():
    labels_df = forward_return(labels_df, horizon, label_name)
labels_df = labels_df.with_columns(
    pl.col("timestamp").shift(-PRIMARY_HORIZON).over("symbol").alias("_label_end")
)

print(f"Constructed {', '.join(LABEL_NAMES)}")

# %% [markdown]
# <a id="d-window-validity"></a>
#
# ## D. 窗口有效性
#
# 移位总会返回结果，问题在于它返回的是否就是标签所指的量。下列每项性质即使不成立，也不会报错，留下的数值仍貌似合理，因此要逐项编写断言，而不只是用文字描述。
#
# 第一条断言确保“$h$ 个交易日”名实相符。移位按行移动，只有当一个货币对在面板的每个交易日都有一行时，移位才是在数交易日。如果某个货币对停止报价两周，同样的行偏移量会使窗口晚两周结束，却不会触发异常。与其为窗口可跨越的自然日数设定上限，再寄希望于上限足够严格，不如直接断言一个能排除这种延长的条件：样本中每个货币对在每个交易日都有报价。这是数据本身的性质，并非代码的保证，因此要在这里实际检验。若交易范围包含退市或停牌的品种，就无法通过这项检查，届时必须改用带容差的时长表示期限。
#
# 第三条断言用另一种方法重新计算每个标签：在面板的交易日列表上，向后数 `horizon` 个位置，连接同一货币对在该日的收盘价，并要求两种结果完全一致，包括空值。如果移位未按货币对分组，或跳过了缺失的交易日，它就会产生与连接法不同的标签。因此，这项检查能验证移位得到的确实是标签所指的收益率，而非重复一遍构建标签的步骤。
#
# 下方输出的自然日跨度仅用于描述，不承担校验作用。它们说明每个期限实际覆盖多长时间，自然日数与交易日数之间没有固定倍数关系：五个交易日的收益率可能跨越一周或更久，取决于其间周末和节假日的分布。将这一期限与其他市场的期限比较时，应引用这个实际跨度。

# %%
sessions_per_pair = labels_df.group_by("symbol").agg(pl.col("timestamp").n_unique().alias("n"))
n_sessions = labels_df["timestamp"].n_unique()
# 面板的交易日列表统一编号一次，供所有货币对共用。断言 3 从此列表读取标签的结束交易日，而不从货币对自身的数据行读取。
numbered = labels_df.join(
    labels_df.select("timestamp")
    .unique()
    .sort("timestamp")
    .with_row_index("_session_n")
    .with_columns(pl.col("_session_n").cast(pl.Int64)),
    on="timestamp",
    how="left",
)

# 1. 每个货币对在每个交易日都有报价，因此移动 h 行就等于移动 h 个交易日。
assert sessions_per_pair["n"].min() == n_sessions, "a pair is missing a session"

for label_name, horizon in HORIZONS.items():
    checked = labels_df.with_columns(
        (pl.col("timestamp").shift(-horizon).over("symbol") - pl.col("timestamp"))
        .dt.total_days()
        .alias("_span")
    )
    tail = checked.filter(pl.col("from_end") < horizon)
    labelled = checked.drop_nulls(label_name)

    # 2. 前瞻窗口不完整时，标签必须为空，不能有数值。
    assert tail[label_name].null_count() == tail.height, label_name

    # 3. 每个标签都是同一货币对从当日到面板交易日列表中往后第 `horizon` 个交易日的收益率。这里用连接操作计算，而非沿用构建标签时的移位操作：若窗口在另一个货币对或错误的交易日结束，结果就会不一致。
    ahead = numbered.select(
        "symbol",
        pl.col("_session_n") - horizon,
        pl.col("close").alias("_close_ahead"),
    ).rename({"_session_n": "_origin_n"})
    joined = numbered.join(
        ahead, left_on=["symbol", "_session_n"], right_on=["symbol", "_origin_n"], how="left"
    ).with_columns((pl.col("_close_ahead") / pl.col("close") - 1).alias("_joined"))
    disagree = joined.filter(
        ~pl.col(label_name).eq_missing(pl.col("_joined"))
        & ~((pl.col(label_name) - pl.col("_joined")).abs() < 1e-12).fill_null(False)
    )
    assert disagree.height == 0, f"{label_name}: {disagree.height} labels disagree with the join"

    # 4. 不得从空收益率推导离散标签。本笔记本只写出连续标签，因此根据数据类型即可确定此条件自然成立。
    assert labels_df.schema[label_name] == pl.Float64, label_name

    # 显示文字：`{label_name}`：`{labelled.height:,}` 行有标签，尾部 `{tail.height:,}` 行为空，窗口最长跨越 `{labelled['_span'].max()}` 个自然日
    print(
        f"{label_name}: {labelled.height:,} labelled, {tail.height:,} tail rows null, "
        f"windows span up to {labelled['_span'].max()} calendar days"
    )

# %% [markdown]
# 下图的位置零对应每个货币对的最后一个交易日。非空比例必须恰好在最后 `horizon` 个位置降为零，在其余位置保持水平。这里只看有效行总数，无法发现图中可以识别的两类错误：本应置空的尾部被填入虚构值，或短期限标签因套用了长期限标签的空值范围而被遮蔽。此图只读取哪些行为空，从不读取收益率，因此用全样本绘制：它描述的是文件的内容，而非市场表现。

# %%
profile = (
    labels_df.filter(pl.col("from_end") <= max(HORIZONS.values()) + 3)
    .group_by("from_end")
    .agg([pl.col(name).is_not_null().mean().alias(name) for name in LABEL_NAMES])
    .sort("from_end")
)
palette = (COLORS["blue"], COLORS["amber"], COLORS["copper"])
markers = ("o-", "s--", "^:")

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
for name, colour, fmt in zip(LABEL_NAMES, palette, markers, strict=True):
    tag = f"{name}, h={HORIZONS[name]}"
    ax.plot(profile["from_end"], profile[name], fmt, ds="steps-mid", ms=3, c=colour, label=tag)
    ax.axvline(HORIZONS[name] - 0.5, color=colour, linestyle=":", lw=1)
# 显示文字：距各货币对序列末尾的交易日数
ax.set_xlabel("Sessions from the end of each pair's series")
# 显示文字：标签非空的货币对占比
ax.set_ylabel("Share of pairs with a non-null label")
ax.set_ylim(-0.05, 1.08)
# 显示文字：各标签尾部置空的交易日数恰好等于各自的期限
# 显示文字：点线标出各期限的边界；若尾部填入虚构值，曲线就会水平穿过边界
add_message_title(
    ax,
    "Each label nulls exactly its own horizon of trailing sessions",
    subtitle="Dotted lines mark each horizon; a fabricated tail would sit flat across it",
)
ax.legend(loc="center left", frameon=False)
# 显示文字：从各货币对序列末尾倒数，各位置上标签非空的比例。
show_with_alt(fig, "Non-null label rate by position from the end of each pair's series.")

# %% [markdown]
# <a id="e-distribution-and-base-rate"></a>
#
# ## E. 分布与基准率
#
# 标签的数值有多大？在不同市场状态下，其含义是否相同？从这里到 G 节，所有计算仅使用留出集开始之前的历史数据。判断一行是否属于这段历史，看的是前瞻窗口**结束**的日期，而非起始日期。两个日期相隔一个标签期限，这个差别至关重要：在留出集开始前一周观测到的一行，如果标签是二十一个交易日的收益率，就会计入留出集内发生的价格变动。按观测日期筛选会保留这一行。标签文件本身保留所有行，因为这项规则限制的是笔记本可以查看哪些数据，而非写出哪些数据。本笔记本下文将按此规则得到的可用历史区间称为**开发窗口**，以下所有图表和统计量均据此生成。

# %%
dev = {
    name: labels_df.with_columns(
        pl.col("timestamp").shift(-horizon).over("symbol").alias("_label_end")
    )
    .filter(pl.col("_label_end") < HOLDOUT_START)
    .drop_nulls(name)
    for name, horizon in HORIZONS.items()
}
for label_name, frame in dev.items():
    # 显示文字：`{label_name}`：开发窗口内共 `{frame.height:,}` 行，观测日期截至 `{frame['timestamp'].max()}`
    print(f"{label_name}: {frame.height:,} development rows through {frame['timestamp'].max()}")

# %% [markdown]
# 三个标签绘在同一坐标系中，采用相同的分箱，计数轴使用对数刻度。此图要说明的是分布形状；若只想表示宽度，三个离散度数值就足够了。各期限的分布主体居中、形状相同，只是期限越长，主体越宽。横轴的显示范围比每个标签的取值范围都窄，范围外的数据行只在下方计数，不绘入图中。因此，此图能说明分布主体的形状，却不能说明尾部的形状。图下输出的偏度则计入尾部。对于单交易日标签，两者给出的印象不同：少数交易日出现大幅贬值，落在绘图范围之外，将偏度明显拉向负值。这种不对称性是日频外汇标签的一个特征，只展示分布中部的图无法呈现它。

# %%
bins = np.linspace(-0.06, 0.06, 81)
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
for name, colour in zip(LABEL_NAMES, palette, strict=True):
    series = dev[name][name]
    tag = f"{name}, std {series.std():.4f}"
    ax.hist(series.to_numpy(), bins=bins, histtype="step", lw=1.8, color=colour, label=tag)
ax.axvline(0, color=COLORS["neutral"], linestyle="--", lw=0.8)
ax.set_yscale("log")
# 显示文字：前瞻现货收益率
ax.set_xlabel("Forward spot return")
# 显示文字：每个分箱的行数（对数刻度）
ax.set_ylabel("Rows per bin, log scale")
ax.set_ylim(0.7, ax.get_ylim()[1] * 6)  # 在顶部留白，避免图例遮住最高的分箱
# 显示文字：各期限的分布都以零为中心，期限越长，分布越宽
# 显示文字：开发窗口内采用相同分箱；超出横轴范围的行数列于下方
add_message_title(
    ax,
    "Every horizon centres on zero; the longer ones simply spread wider",
    subtitle="Identical bins, development window; rows beyond the axis are counted below",
)
ax.legend(loc="upper left", frameon=False)
# 显示文字：三个标签的直方图，分箱相同，计数轴采用对数刻度。
show_with_alt(fig, "Histograms of the three labels on identical bins and a log count axis.")

std = {name: dev[name][name].std() for name in LABEL_NAMES}
for name in LABEL_NAMES:
    frame, column = dev[name], pl.col(name)
    out = frame.filter(column < bins[0]).height, frame.filter(column > bins[-1]).height
    # 显示文字：`{name}`：标准差 `{std[name]:.5f}`，偏度 `{frame[name].skew():+.3f}`，正值占比 `{(frame[name] > 0).mean():.3f}`，横轴范围左侧有 `{out[0]:,}` 行，右侧有 `{out[1]:,}` 行
    print(
        f"{name}: std {std[name]:.5f}, skew {frame[name].skew():+.3f}, share positive "
        f"{(frame[name] > 0).mean():.3f}, {out[0]:,} left and {out[1]:,} right of the axis"
    )
ratio = std[LONGEST_LABEL] / std[PRIMARY_LABEL]
root_h = math.sqrt(HORIZONS[LONGEST_LABEL] / PRIMARY_HORIZON)
# 显示文字：实际宽度比为 `{ratio:.2f}`，按期限平方根缩放推算的宽度比为 `{root_h:.2f}`
print(f"width ratio {ratio:.2f} against {root_h:.2f} under square-root-of-horizon scaling")

# %% [markdown]
# 第 7.2 节要求跟踪基准率随时间的变化。对于要在横截面上排序的连续标签，需要保持稳定的是模型排序所依据的收益率离散程度：离散程度下降时，相同的秩相关系数能转化出的收益更少。先在每个交易日计算货币对之间的离散度，再对全年各交易日取平均。如果把一年内所有货币对在所有交易日的观测合并起来计算一个标准差，衡量的就成了另一件事：它既包含每天各货币对之间的差异，也包含整个面板的均值在不同交易日之间的波动，而排序模型的评分只取决于前者。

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
# 显示文字：货币对间标准差的交易日均值
ax.set_ylabel("Cross-pair std, mean over sessions")
ax.set_ylim(0, annual["dispersion"].max() * 1.25)  # 在顶部留白，避免图例遮住柱形
# 显示文字：各年货币对间的离散度有所变化，最高值接近最低值的两倍
# 显示文字：`{PRIMARY_LABEL}` 在各货币对间的每日离散度，按年取平均
add_message_title(
    ax,
    "Cross-pair dispersion drifts by nearly a factor of two across years",
    subtitle=f"Daily spread across pairs in {PRIMARY_LABEL}, averaged over each year",
)
ax.legend(loc="upper right", frameon=False)
# 显示文字：主标签在各货币对间的每日离散度的年度均值。
show_with_alt(fig, "Annual mean of the daily cross-pair dispersion of the primary label.")

# 显示文字：离散度峰值为 `{peak['dispersion']:.2%}`，出现在 `{peak['year']:.0f}` 年；最低值为 `{low['dispersion']:.2%}`，出现在 `{low['year']:.0f}` 年，两者之比为 `{peak['dispersion'] / low['dispersion']:.2f}`；各年度离散度的中位数为 `{median_dispersion:.2%}`
print(
    f"dispersion peaks at {peak['dispersion']:.2%} in {peak['year']:.0f} against "
    f"{low['dispersion']:.2%} in {low['year']:.0f}, a ratio of "
    f"{peak['dispersion'] / low['dispersion']:.2f}; median year {median_dispersion:.2%}"
)

# %% [markdown] tags=["results"]
# 在开发窗口内，单交易日标签的标准差为 0.00610，月度标签为 0.02664，后者与前者之比为 4.37，而按期限平方根缩放推算的比值为 4.58。三个标签在零值两侧的观测数量都接近平衡，正值占比在 0.503 至 0.504 之间，因此任务是对相对于漂移的微小偏差排序，而非预测漂移本身。日频标签的两侧尾部并不对称：一个交易日的偏度为 -0.762，五个交易日为 -0.173，二十一个交易日为 +0.021。可见，单交易日标签的左尾效应在两个较长期限上被平均掉了。排序所依据的收益率离散程度也并非恒定：货币对间的离散度在 2011 年达到峰值 0.65%，而 2019 年为 0.36%，两者之比为 1.79。

# %% [markdown]
# <a id="f-overlap-and-effective-sample-size"></a>
#
# ## F. 窗口重叠与有效样本量
#
# 如果每个交易日都对跨多个交易日的标签采样，相邻行的前瞻窗口就会大部分重叠，因此仅看行数会高估证据量。可以从两个角度衡量这一问题：重叠衰减得有多快，以及这些重叠行相当于多少行独立观测。`effective_sample_size` 对每个货币对分别应用第 7.2 节的平均唯一性加权法，因为某一时刻有多少个窗口同时开放，取决于该货币对自身的序列。
#
# 单交易日标签可以用来检验计算方法本身。相邻的单交易日前瞻收益率来自互不重叠的收益区间，因此每一行的窗口都与相邻行完全错开，每个唯一性权重都必须为一，有效样本量也必须等于行数。若加权时把作为起点的交易日也算作窗口占用的一天，算出的有效样本量就会减半，这个错误却很容易被看成更精细的估计。
#
# 即使窗口完全不重叠，各行仍可能相互依赖，下图就展示了这一点。单交易日标签的窗口没有重叠，但在图示的每个滞后期，其自相关系数虽小，却不为零。唯一性加权只消除窗口重叠造成的重复计数，无法说明收益率在时间上是否相关，因此 G 节仍须单独校正标准误。

# %%
max_lag = HORIZONS[LONGEST_LABEL] + 4
acf = {n: panel_autocorrelation(dev[n], n, max_lag=max_lag, bar_col="session") for n in LABEL_NAMES}
lags = np.arange(1, max_lag + 1)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
for name, colour in zip(LABEL_NAMES, palette, strict=True):
    ax.plot(lags, acf[name], "o-", ms=3, c=colour, lw=1.8, label=name)
    ax.axvline(HORIZONS[name], color=colour, linestyle=":", lw=1.5)
ax.axhline(0, color=COLORS["neutral"], lw=0.8)
# 显示文字：滞后期（交易日数）
ax.set_xlabel("Lag in sessions")
# 显示文字：面板自相关系数
ax.set_ylabel("Panel autocorrelation")
ax.set_ylim(top=1.05)  # 在顶部留白，避免一阶滞后的数据点落在上边框上
# 显示文字：滞后达到各标签自身的期限时，窗口重叠衰减至零
# 显示文字：点线标出各标签的期限；超过相应期限后仍存在的自相关并非由重叠造成
add_message_title(
    ax,
    "The overlap in each label decays to zero at its own horizon",
    subtitle="Dotted lines mark each horizon; what remains past one is not overlap",
)
ax.legend(loc="upper right", frameon=False)
# 显示文字：三个标签的面板自相关系数随滞后交易日数的变化。
show_with_alt(fig, "Panel autocorrelation of the three labels against lag in sessions.")

# 期限为 h 的标签使用窗口内实现的 h 个收益率，下一交易日的相邻标签与它共用其中 h-1 个，因此平均唯一性收敛到 1/h。
for label_name, horizon in HORIZONS.items():
    n_rows, n_eff = effective_sample_size(dev[label_name], horizon=horizon, bar_col="session")
    at_h = "" if horizon == 1 else f", {acf[label_name][horizon - 1]:+.3f} at lag {horizon}"
    # 显示文字：`{label_name}`：N=`{n_rows:,}`，N_eff=`{n_eff:,.0f}`，比值为 `{n_eff / n_rows:.4f}`，这种重叠程度下的理论比值为 `{1 / horizon:.4f}`；一阶滞后的自相关系数为 `{acf[label_name][0]:+.3f}``{at_h}`
    print(
        f"{label_name}: N={n_rows:,}, N_eff={n_eff:,.0f}, ratio {n_eff / n_rows:.4f} against "
        f"{1 / horizon:.4f} for windows overlapping this fully; autocorrelation "
        f"{acf[label_name][0]:+.3f} at lag one{at_h}"
    )

# %% [markdown] tags=["results"]
# 单交易日标签在开发窗口内有 67,080 行，相当于 67,080 个有效观测。这个结果验证的是加权方法：相邻窗口互不重叠，因此每个唯一性权重均为一。周度标签的 67,000 行相当于 13,416 个有效观测，比值为 0.2002，理论值为 0.2000；月度标签的 66,680 行相当于 3,194 个有效观测，比值为 0.0479，理论值为 0.0476。滞后一个交易日时，单交易日标签的自相关系数为 -0.003，周度标签为 +0.792，月度标签为 +0.947。滞后达到各标签自身的期限时，自相关都降至零。每个交叉验证折所需的剔除间隔由前瞻窗口本身决定，与这些观测数无关。

# %% [markdown]
# <a id="g-baseline-floor"></a>
#
# ## G. 基线水平
#
# 在构建任何特征之前，先在开发窗口内用主标签评估一个信号，为下一份笔记本中的特征提供比较基准。`setup.yaml` 规定了按历史收益率对货币对进行排名所用的回看窗口。这里的信号就是最长窗口内的原始收益率，`03_financial_features` 会重新计算它，记为 `ret_126d`。这里特意选用可能体现该效应的最简单信号。如果构建出的特征表现不比原始收益率好，就没有带来增益，这个基准值正可用于判断这一点。
#
# A 节没有预设系数的符号，现在可以从测量结果中看到它。动量假说预测，在回看窗口内上涨的货币对会继续上涨，对应的就是**正**信息系数。均值回归假说则预测信息系数为**负**。因此，同一个系数因符号不同而支持相反的解读，其符号要从测量结果中读取，不能事先假定。
#
# 先计算每个交易日的横截面秩相关系数，再对各交易日取平均，得到的系数就是排名模型的评分指标。如果把所有货币对在所有交易日的观测混在一起，就会混淆横截面关系和时间序列关系。库函数按时间顺序返回系数序列，标准误的计算依赖这一顺序。每个交易日所需的最少货币对数取各日货币对数中位数的一半，而非固定数量，这样，即使货币对池的规模不同，门槛的含义也相同。主标签的窗口互不重叠，但用于计算每日系数的历史收益率变化缓慢，因此系数序列仍存在序列依赖。为此，标准误采用 HAC 校正，带宽按 Newey-West 规则确定。报告的期数是统计量实际使用的交易日数：如果某日的货币对数低于门槛，就不计算该日的系数，也不将该日计入平均值。

# %%
SIGNAL = f"ret_{LOOKBACK}d"

baseline = (
    labels_df.with_columns(
        (pl.col("close") / pl.col("close").shift(LOOKBACK).over("symbol") - 1).alias(SIGNAL)
    )
    .filter(pl.col("_label_end") < HOLDOUT_START)
    .drop_nulls([PRIMARY_LABEL, SIGNAL])
)
min_obs = int(baseline.group_by("timestamp").len()["len"].median() // 2)

ic = cross_sectional_ic_series(
    baseline,
    baseline,
    pred_col=SIGNAL,
    ret_col=PRIMARY_LABEL,
    date_col="timestamp",
    entity_col="symbol",
    min_obs=min_obs,
).sort("timestamp")  # 打乱时间顺序后，HAC 自协方差就失去了意义
stats = compute_ic_hac_stats(ic, ic_col="ic", label_horizon=PRIMARY_HORIZON)

# 显示文字：基线：用 `{SIGNAL}` 预测 `{PRIMARY_LABEL}`，共 `{baseline.height:,}` 行，每个横截面至少包含 `{min_obs}` 个货币对
print(
    f"Baseline: {SIGNAL} against {PRIMARY_LABEL}, {baseline.height:,} rows, "
    f"minimum cross-section {min_obs} pairs"
)
# 显示文字：参与评分的交易日数 `{stats['n_periods']:,}`，平均 IC `{stats['mean_ic']:+.4f}`
print(f"  sessions scored {stats['n_periods']:,}, mean IC {stats['mean_ic']:+.4f}")
# 显示文字：HAC 校正后的 t 统计量 `{stats['t_stat']:+.2f}`，Bartlett 滞后阶数 `{stats['effective_lags']}`，未经校正的 t 统计量 `{stats['naive_t_stat']:+.2f}`，p 值 `{stats['p_value']:.3g}`
print(
    f"  HAC t {stats['t_stat']:+.2f} on {stats['effective_lags']} Bartlett lags, "
    f"naive t {stats['naive_t_stat']:+.2f}, p {stats['p_value']:.3g}"
)

# %% [markdown] tags=["results"]
# 在参与评分的 3,228 个交易日中，每日横截面至少包含 10 个货币对，过去 126 个交易日的收益率与单交易日标签之间的平均信息系数为 +0.0035。这个符号与动量假说的预测一致，与均值回归假说的预测相反，但据此无法支持任何一方：未经校正的 t 统计量为 +0.43，采用 8 阶 Bartlett 滞后的 HAC 校正统计量为 +0.46，p 值为 0.649，两种统计量都不能表明该系数显著异于零。在这一预测期限上，原始历史收益率无法确定效应的方向，因此特征需要超越的基准值是零，已登记的两类特征仍有待检验。

# %% [markdown]
# <a id="h-artifacts-and-the-audit-record"></a>
#
# ## H. 输出文件与审计记录
#
# 每个标签都写入独立的 parquet 文件。`write_artifact` 还会在同一目录下生成一个小型 JSON 文件，在同名文件的名称后加上 `.digest.json` 后缀。这样，数据文件本身就带有来源信息。即使几个月后才拿到结果，也能判断它究竟来自这里的这些具体数值，还是来自重新下载更新后的数据并再次运行所得的数值。仅凭两个 parquet 文件相同的行列数，无法区分二者。
#
# JSON 文件记录了根据文件内各数值计算的哈希值：任何一项收益率发生变化都会改变哈希值，调整行序则不会。它还记录了行数、标识每一行的列（这里是时间戳和货币对）、写入文件的笔记本，以及计算收益率所用价格序列的哈希值。最后这个字段把标签与其数据版本关联起来。
#
# 模型训练所用的交叉验证折根据这里写出的标签 parquet 文件的时间轴划分，间隔由 `config/setup.yaml` 声明的前向滚动窗口确定。因此，一个标签包含哪些行，决定了它的各折边界落在哪里。

# %%
for label_name in LABEL_NAMES:
    record = write_artifact(
        labels_df.select(["timestamp", "symbol", label_name]).drop_nulls(),
        LABELS_DIR / f"{label_name}.parquet",
        keys=["timestamp", "symbol"],
        written_by="02_labels",
        inputs={"market_data": MARKET_DATA_DIGEST},
    )
    # 显示文字：`{label_name}`.parquet：`{record['n_rows']:,}` 行，摘要 `{record['digest']}`
    print(f"{label_name}.parquet: {record['n_rows']:,} rows, digest {record['digest']}")

# %% [markdown]
# 第 7.2 节要求在完成标签定义时生成这份记录。每个标签占一行，内容由上面计算出的数值生成，无需手工填写。

# %%
readers = dict.fromkeys(LABEL_NAMES, "05_evaluation.py, and 06_linear onward when run on it")
readers[PRIMARY_LABEL] = "05_evaluation.py, and 06_linear onward, which default to it"
# 显示文字：标签审计记录
print("\nLabel audit record")
for label_name, horizon in HORIZONS.items():
    frame = dev[label_name]
    # 显示文字：`{label_name}`
    #   锚点         交易日 t 纽约时间下午 5 点的收盘价
    #   期限         `{horizon}` 个交易日`{'s' * (horizon != 1)}`
    #   结果确定时点 固定为 t+h，以交易日历规定的当日收盘时点为准
    #   窗口重叠     相邻两行共享 `{horizon - 1}` 个交易日`{'s' * (horizon != 2)}`
    #   基准率       均值 `{frame[label_name].mean():+.6f}`，标准差 `{frame[label_name].std():.5f}`
    #   使用方       `{readers[label_name]}`
    print(
        f"\n{label_name}\n  anchor       New York 5pm close of the session at t"
        f"\n  horizon      {horizon} session{'s' * (horizon != 1)}"
        f"\n  resolution   fixed at t+h; the session close is the tie-break the calendar sets"
        f"\n  overlap      {horizon - 1} session{'s' * (horizon != 2)} shared by consecutive rows"
        f"\n  base rate    mean {frame[label_name].mean():+.6f}, std {frame[label_name].std():.5f}"
        f"\n  consumed by  {readers[label_name]}"
    )

# %% [markdown]
# <a id="what-the-labels-hold-and-what-they-owe"></a>
#
# ## 标签包含什么，应当覆盖什么
#
# 对于本阶段刚写出的文件，有两个问题要问，而文件中已有的行只能回答其中一个。第一个问题是每列包含什么：有无空值、恰好为零的值占多少、极端值距离分布主体有多远，以及是否有常数列。如果某项指标越过阈值，就需要用一句话说明，单凭越过阈值本身还不能下结论。
#
# 第二个问题是覆盖率，其分母必须取自标签之外。**参照数据是 `prices`**，它包含每个货币对实际有报价的所有交易日，原则上可以从这些交易日出发计算前瞻收益率。如果只把一个标签与另外两个比较，三个标签同时缺失的交易日就会被掩盖。与价格面板比较则能发现这些遗漏。
#
# 单凭百分比无法下结论，因此在输出数值之前，要先为每个标签声明哪些位置允许缺失。在一个货币对历史记录的最后 `horizon` 个交易日，前瞻收益率无需有值，因为确定该收益率所需的价格已超出样本末端。这里三个期限中，最长的是最短的二十一倍，因此各标签损失的行数应有明显差别。计数按货币对分别进行。验收时需要说明的是扣除预期缺口后剩余的部分：在货币对自身的历史区间内，有哪些键的缺失无法用预测期限解释。

# %%
expected_keys = prices.select(["symbol", "timestamp"]).unique()
# 显示文字：价格面板：`{expected_keys.height:,}` 个有报价的 (symbol, session) 键，覆盖 `{expected_keys['symbol'].n_unique()}` 个货币对和 `{expected_keys['timestamp'].n_unique()}` 个交易日
print(
    f"price panel: {expected_keys.height:,} quoted (symbol, session) keys across "
    f"{expected_keys['symbol'].n_unique()} pairs and "
    f"{expected_keys['timestamp'].n_unique()} sessions\n"
)
for label_name in LABEL_NAMES:
    written = labels_df.select(["symbol", "timestamp", label_name]).drop_nulls()
    render_quality_report(
        quality_report(
            written,
            name=label_name,
            key_columns=["symbol", "timestamp"],
            expected=expected_keys,
            keys=["symbol", "timestamp"],
            entity="symbol",
            session="timestamp",
            expected_missing={
                "trailing": (
                    HORIZONS[label_name],
                    f"{HORIZONS[label_name]}-session forward window past the end of the sample",
                )
            },
        )
    )
    print()

# %% [markdown]
# <a id="sign-off"></a>
#
# ### 验收结论
#
# **三个标签都完整，所有缺口都由各自的预测期限造成。** 价格面板包含 77,480 个有报价的键，覆盖 20 个货币对和 3,874 个交易日。`fwd_ret_1d` 的覆盖率达到 99.97%，`fwd_ret_5d` 为 99.87%，`fwd_ret_21d` 为 99.46%。原文称每个缺失键都落在相应货币对的最后一个交易日之后（译注：按上文的键定义，缺失键位于该货币对最后若干个有报价的交易日，越过最后一个交易日的是相应前瞻窗口的终点）。对每个标签，20 个货币对各自缺少的键数都恰好等于该标签的期限，没有一个多缺。**每个缺失键都有成因，输出中的每个键也都能在价格面板中找到。** 原文称上述三个百分比之比为 1:5:21，恰好等于期限之比（译注：前面列出的是覆盖率，成此比例的是缺失键数，亦即以同一面板为分母、未经四舍五入的缺失率）。持有期越长，样本末端损失的历史行数就按比例增加。从表中核对这一关系，是检验三个标签构建方式是否一致的最简便方法。
#
# **三个标签均无任何一列越过分布阈值。** 没有常数列，没有任何列含非有限值，也没有任何列的取值集中在零点。上面对这三种情况一律检查，均未触发标记。日频外汇前瞻收益率几乎不会恰好为零，且具有厚尾。这里没有对任何数值做缩尾处理，如何处理尾部由后续建模阶段决定。
# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **在做任何跨日测量前，先确定交易日在哪里结束。** 即期外汇没有交易所统一收盘的时点，所以日线是按约定划分的，并非直接观测所得。按 UTC 日期而非交易场所自身的交易日聚合，会把每天三分之一的时段划入错误的行，此后计算的每个前瞻收益率都会继承这一错误。
# 2. **将前瞻收益率必须满足的性质写成断言，不能只用文字描述。** 窗口不完整、窗口跨过某一品种停止报价的时段、使用两个不同品种的价格计算收益率，这三种情况都可能产生看似合理的数值，却不触发任何异常。
# 3. **根据收益率窗口的结束日期而非起始日期，决定诊断可以使用哪些数据。** 一行数据即使在留出集开始前就已观测到，只要其结果在留出集期间才确定，就属于留出集。因此，可用数据的边界是从留出集起始日期向前推一个预测期限，按各品种自身的交易日计数。
# 4. **选择可以直接看出答案的预测期限，核对有效样本量的计算。** 相邻的单交易日收益率区间互不重叠，因此有效观测数必须等于行数。如果加权时把作为锚点的交易日也算进去，结果就会减半，这个错误却容易被误认为是更精细的估算。
# 5. **在测量前写明各个竞争假说预测的符号。** 同一个历史收益率信号，其系数的正负分别支持相反的观点。因此，如果系数与零没有显著差异，就无法否定其中任何一个假说，需要超越的基准值仍是零。
#
# **已知局限。** 标签衡量收盘价到收盘价的收益率，而回测按下一根 K 线的开盘价成交，这里的计算没有衡量两者之间的差距。货币对池是包含二十个货币对的固定名单，并未根据各时点当时的流动性进行筛选。基线仅评估一个回看窗口下的一个信号在一个预测期限上的表现，`05_evaluation` 才会评估同一信号在全部三个期限上的表现。
#
# **下一步**：`03_financial_features.py` 用同一组价格序列构建动量、均值回归、波动率和美元因子列。`05_evaluation.py` 是第一份读取这里所写文件的笔记本，它会用这些标签评估上述特征列。
