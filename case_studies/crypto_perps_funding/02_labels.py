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
# <a id="crypto-perpetuals-label-engineering"></a>
#
# # 加密货币永续合约：标签工程
#
# 本案例中的每个模型都以这里定义的标签为预测目标，因此标签定义中的错误在产生时可能悄无声息，却会影响后续的每一项指标和每一次回测。本笔记本确定成交价格的取法，验证每个有标签的行都有完整的前向窗口，衡量这些行包含多少独立信息，确定最简单的信号对标签已有怎样的预测能力，并写出本案例后续训练所用的标签文件。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 将数据提供方使用的 K 线开盘时间戳调整为每根 K 线的数据实际可知的时点，并从该时点起计算前向收益率
# - 在计算收益率所用的价格序列上衡量前向窗口，使预测变量的缺口不会决定标签是否存在
# - 用断言验证每个有标签的行都有一个属于同一合约且没有缺口的窗口，并查明每个无标签行的成因
# - 将诊断限定在留出集开始时结果已经确定的行，这与选取此前已观测到的行并不相同
# - 用衰减曲线和有效行数衡量相互重叠的前向窗口包含多少独立信息
# - 衡量预先指定的最简单信号对标签的预测能力，并使用考虑相邻测量值之间依赖性的标准误
#
# <a id="book-reference-prerequisites-and-artifacts"></a>
#
# ## 书中对应章节、前置条件与产出文件
#
# 第 7 章第 7.2 节。本笔记本通过 `load_crypto_perps()` 读取币安永续合约的八小时 K 线，其数据覆盖范围已在 [`01_feasibility_analysis`](01_feasibility_analysis.ipynb) 中确认。本笔记本还读取 `config/setup.yaml`，其中声明了标签集合、预测期限和留出集边界。输出文件为 `labels/fwd_ret_8h.parquet`、`labels/fwd_ret_24h.parquet`、`labels/fwd_dir_8h.parquet` 和 `labels/fwd_dir_8h_3c.parquet`。
#
# `04_model_based_features.py` 直接读取主标签文件，`05_evaluation.py` 和各建模笔记本则通过 `utils/modeling.py::load_modeling_dataset` 读取。它们各自在训练中使用的滚动前推交叉验证折，均由 `case_studies/utils/cv_window.py` 根据同一文件的时间轴推导。

# %%
# 中文说明
# 加密货币永续合约资金费：标签工程。
"""Crypto Perps Funding: Label Engineering."""

from datetime import UTC, datetime, timedelta

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import yaml
from ml4t.diagnostic.metrics import compute_ic_hac_stats, cross_sectional_ic_series

from case_studies.utils.artifact_digest import value_digest, write_artifact
from case_studies.utils.artifact_quality import quality_report, render_quality_report
from case_studies.utils.feature_engineering import rolling_zscore
from case_studies.utils.label_diagnostics import effective_sample_size, panel_autocorrelation
from case_studies.utils.warning_policy import apply_notebook_warning_policy
from data import load_crypto_perps
from utils.artifact_specs import resolve_label_horizon
from utils.paths import get_case_study_dir
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

apply_notebook_warning_policy()

CASE_STUDY_ID = "crypto_perps_funding"
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
LABELS_DIR = CASE_DIR / "labels"

# %% [markdown]
# 这两个参数默认均未设置，下文会读取它们。`START_DATE` 将历史数据的起点推后，`MAX_SYMBOLS` 仅保留按字母顺序排在前面的若干合约。设置其中任何一个都能缩短运行时间，代价是 G 节计算秩相关时可用的横截面数据更少。

# %% tags=["parameters"]
MAX_SYMBOLS = None
START_DATE = None

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 定义标签所需的全部设置都在 `config/setup.yaml` 中声明，并在这里绑定到变量。如果在单元格里直接写入预测期限或边界，就会为流程中其他环节从文件读取的值另存一份副本，只要修改其中一处，两处就会不一致。
#
# `resolve_label_horizon` 优先使用显式声明的 `labels.horizons` 条目，若无该条目，则使用交叉验证缓冲期。这两个字段分别设置，因为保持各折独立所需的间隔不一定等于结果确定所需的期限。本例中两者恰好相同，均以小时声明。各自除以一根 K 线的时长，就得到结算期数，也是移位操作的计数单位。在这一时间网格上，一天有三个结算期。出于同样的考虑，G 节的两个平滑窗口都以天计，即使交易所将来改变结算频率，按天表示的时长仍然正确。

# %%
setup = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())
BAR_HOURS = setup["features"]["bar_hours"]
PER_DAY = 24 // BAR_HOURS

PRIMARY_LABEL = setup["labels"]["primary"]
VARIANT_LABEL = setup["labels"]["variants"][0]
RETURN_LABELS = [PRIMARY_LABEL, VARIANT_LABEL]
BINARY_LABEL, THREE_CLASS_LABEL = setup["labels"]["variants"][1:]
ALL_LABELS = [*RETURN_LABELS, BINARY_LABEL, THREE_CLASS_LABEL]
HORIZONS = {
    name: int(resolve_label_horizon(CASE_STUDY_ID, name, setup).rstrip("Hh")) // BAR_HOURS
    for name in RETURN_LABELS
}
window = setup["evaluation"]
HOLDOUT_START = datetime.fromisoformat(window["holdout_start"]).replace(tzinfo=UTC)
WINDOW_END = datetime.fromisoformat(window["holdout_end"]).replace(tzinfo=UTC) + timedelta(days=1)

for name, horizon in HORIZONS.items():
    # 显示文字：`{name}`：`{horizon}` 个结算期的收益率，每期 `{BAR_HOURS}` 小时，因此一行之后必须有 `{horizon * BAR_HOURS}` 小时的价格数据，该行才能获得此标签。
    print(
        f"{name}: the return over {horizon} settlement period(s) of {BAR_HOURS} hours each, so "
        f"{horizon * BAR_HOURS} hours of price must follow a row before it can carry this label."
    )
# 显示文字：`{BINARY_LABEL}` 和 `{THREE_CLASS_LABEL}` 都由 `{PRIMARY_LABEL}` 离散化得到。除非某一阶段另行指定标签，否则均使用这一主标签训练，因此三个标签的值都在同一时点确定。
print(
    f"{BINARY_LABEL} and {THREE_CLASS_LABEL} discretise {PRIMARY_LABEL}, the primary label a "
    f"stage trains on unless it names another, so all three resolve at the same time."
)
# 显示文字：留出集从 `{HOLDOUT_START.date()}` 开始。只有当前向窗口在该日期之前结束时，相应的行才纳入这里的诊断。
print(
    f"The holdout runs from {HOLDOUT_START.date()}; a row enters a diagnostic here only where its "
    f"own forward window closes before that date."
)

# %% [markdown]
# <a id="a-the-learning-task"></a>
#
# ## A. 学习任务
#
# 永续合约是一种没有到期日的衍生品合约。它没有交割日来迫使价格向现货价格收敛，因此交易所规定多空双方按固定间隔支付费用：每八小时，持仓拥挤一方的持有人向另一方的持有人付款。这笔款项称为资金费，金额随*溢价指数*变动。该指数衡量永续合约成交价与标的资产成交价之间的差距。
#
# 这里的假设是，溢价衡量持仓拥挤程度，并具有均值回归特性。当溢价指数远高于自身近期水平时，多头正在为持有合约付费，预计该永续合约的价格表现将弱于合约池中的其他合约。因此，标签取永续合约自身的前向价格收益率，并在各合约之间比较排名，而非孤立地判断其高低。
#
# 决策频率取决于市场自身的结算节奏。币安每八小时结算一次资金费，溢价指数也按这一时间网格发布，每次结算时都可以执行交易决策，因此主标签的预测期限定为一个结算期。变体标签考察同一关系在三个结算期内是否仍能带来收益。它考察的是拥挤持仓需要多久才能消退，以及策略需要多频繁地交易，并未提出第二个假设。
#
# 标签并不代表实际支付的资金费。溢价指数可以预测资金费，但实际资金费率还计入利率成分，并受交易所规定的上下限约束。收取资金费的策略需要另行基于资金费率序列构造，无法用这个标签衡量。

# %% [markdown]
# <a id="b-preparation-before-the-label"></a>
#
# ## B. 构建标签前的准备
#
# 一个序列就包含了标签所需的全部数据。`load_crypto_perps` 返回永续合约的八小时 K 线，以及按同一结算时间网格发布的溢价指数。因此，计算收益率所用的价格和 G 节用于排序的预测变量，是同一数据框中的两列。`03_financial_features` 也使用同一调用构建全部特征。
#
# 只有当序列时间戳的含义与标签的假设一致时，前向窗口才有意义。币安用每根 K 线的**开盘**时刻作为该行的时间戳，因此标记为午夜的行所列的收盘价和溢价，要到八小时后才能知道。为此，在进行任何移位或筛选之前，先将整个序列的时间戳向后推移一根 K 线的时长。得到的 `timestamp` 就是已收盘 K 线的收盘价与溢价同时可用的时点。如果按数据提供方的时间戳构建标签，就会把预测变量与已经发生的收益配对。
#
# 移位前不做任何资格筛选。这个顺序很重要：如果先删除行，移位就会按剩余行数计数，预测期限也就不再按结算期衡量，窗口会悄然跨过所有被删除的时段。同样的道理也决定了应在哪个序列上衡量窗口。该标签是永续合约的前向收益率，因此窗口是否完整取决于合约自身的 K 线。如果在已与溢价指数连接的数据框上衡量窗口，那么只要某次结算缺少指数，即使首尾两个价格都存在，标签也会成为空值。有些结算时点合约有成交却没有指数，因此两者对应的行并不完全相同。
#
# 合约池是由十九个合约组成的固定研究面板，并非按各时点的流动性排名选取。`01_feasibility_analysis` 记录了这种选择偏差，本笔记本也继承了这一偏差。

# %% [markdown]
# 这里用断言检查结算时间网格是否对齐。下面构建标签时，要将移位后的时间戳与 `t` 加上预测期限所得的时点进行比较，因此一个偏离网格的时间戳就会让原本定义明确的标签变为空值。还要检查是否有重复键，因为重复键会增加行数，此后每次跨过该键移位时都会错误地配对 K 线。第三条断言使 D 节可以仅凭窗口解释某行为何没有标签：交易所发布的每根 K 线都有收盘价，因此不会有任何一行因自身时间戳上缺少价格而没有标签。

# %%
available_at = (pl.col("timestamp") + pl.duration(hours=BAR_HOURS)).alias("timestamp")
bars = (
    load_crypto_perps(frequency=f"{BAR_HOURS}h", start_date=START_DATE)
    .with_columns(available_at)
    .filter(pl.col("timestamp") < WINDOW_END)
    .sort(["symbol", "timestamp"])
)
if MAX_SYMBOLS is not None:
    bars = bars.filter(pl.col("symbol").is_in(sorted(bars["symbol"].unique())[:MAX_SYMBOLS]))

stamps = bars["timestamp"].dt.hour().unique().sort().to_list()
assert stamps == list(range(0, 24, BAR_HOURS)), f"off-grid stamps {stamps}"
assert bars.select(["timestamp", "symbol"]).is_duplicated().sum() == 0, "repeated key"
assert bars["close"].null_count() == 0, "a published bar with no close"

MARKET_DATA_DIGEST = value_digest(bars, ["symbol", "timestamp", "close"])

# 显示文字：`{bars['symbol'].n_unique()}` 个合约，按数据可用时点计共 `{bars.height:,}` 根 K 线，从 `{bars['timestamp'].min()}` 到 `{bars['timestamp'].max()}`
print(
    f"{bars['symbol'].n_unique()} symbols, {bars.height:,} bars on the availability clock, "
    f"{bars['timestamp'].min()} to {bars['timestamp'].max()}"
)
no_premium = bars["premium_index_close"].null_count()
# 显示文字：有报价但未同时发布溢价指数的 K 线数：`{no_premium}`
print(f"Bars that quote a price with no premium index published alongside them: {no_premium}")
print(f"market_data digest: {MARKET_DATA_DIGEST}")

# %% [markdown]
# <a id="c-label-construction"></a>
#
# ## C. 标签构建
#
# 两个预测期限共用同一套成交价格约定，只需定义一次：
#
# $$r^{(h)}_{i,t} = \frac{C_{i,t+h}}{C_{i,t}} - 1$$
#
# 其中，$C$ 是永续合约在下标所示时刻结束的那根 K 线的收盘价，$t+h$ 是合约 $i$ 再过 $h$ 个结算期的时点。这就是第 7.2 节采用的收盘到收盘约定，时间网格上两个端点的价格都是市场实际成交价。由于网格时点精确，窗口终点必须恰好落在 `t` 加上预测期限的时点。如果向前移位得到的时间戳不符合这一要求，该行就保留空值，不跨过缺口赋予标签。
#
# 同样的精确性也让 `slot` 有明确的含义。上面的断言检查每个时间戳都落在网格上，因此自某合约首根 K 线以来经过的小时数可以被结算周期的小时数整除。这样，`slot` 表示该行所在的结算期，而非它在恰好保留下来的行中的位置。F 节据此计算重叠统计量，D 节则统计缺少了多少个结算期。`slot` 和 `from_end` 是中间计算列，标签文件包含时间戳、合约代码和标签。
#
# 上面记录的摘要值会写入每个标签的 `inputs` 条目。摘要涵盖键和公式读取的唯一一列价格，因此可以区分使用更新后下载的数据重新运行和使用原数据重新运行。


# %%
def forward_return(df: pl.DataFrame, horizon: int, name: str) -> pl.DataFrame:
    # 中文说明
    # 计算跨 `horizon` 个结算期的收盘到收盘收益率，跨越时间网格缺口时返回空值。
    """Close-to-close return over `horizon` settlement periods, null across a grid hole."""
    span = pl.col("timestamp") + pl.duration(hours=BAR_HOURS * horizon)
    return df.with_columns(
        pl.col("timestamp").shift(-horizon).over("symbol").alias("_label_end"),
        pl.col("close").shift(-horizon).over("symbol").alias("_close_end"),
    ).with_columns(
        pl.when(pl.col("_label_end") == span)
        .then(pl.col("_close_end") / pl.col("close") - 1)
        .otherwise(None)
        .alias(name)
    )


from_end = pl.len().over("symbol") - 1 - pl.int_range(pl.len()).over("symbol")
elapsed = pl.col("timestamp") - pl.col("timestamp").min().over("symbol")
slot = (elapsed.dt.total_hours() // BAR_HOURS).cast(pl.Int64)
labels_df = bars.with_columns(from_end.alias("from_end"), slot.alias("slot"))
for name, horizon in HORIZONS.items():
    labels_df = forward_return(labels_df, horizon, name).drop(["_label_end", "_close_end"])
labels_df = labels_df.with_columns(
    pl.col("timestamp").shift(-HORIZONS[PRIMARY_LABEL]).over("symbol").alias("_label_end")
)

# %% [markdown]
# 两个方向标签都由同一收益率离散化得到。Polars 的比较运算会传播空值，因此把 `ret > 0` 转换为整数后，无标签的行仍然没有标签。使用 `when(ret > 0).then(1).otherwise(0)` 则会产生不同的结果。条件为空时不满足真值条件，程序会执行 `otherwise` 分支，把所有缺少前向窗口的行归入“下跌”类，凭空造出结果。
#
# 三分类标签以开发样本的两个三分位点为阈值。这两个固定阈值应用于所有行，而按构造得到的类别均衡只在开发样本整体上有保证。因此，这种均衡本身不能说明标签的性质。E 节的逐年图展示了这组阈值在各年的实际表现，“已知局限”一节说明了在每一折内单独校准阈值会带来哪些变化。

# %%
dev_primary = labels_df.filter(pl.col("_label_end") < HOLDOUT_START).drop_nulls(PRIMARY_LABEL)
p33 = dev_primary[PRIMARY_LABEL].quantile(0.33)
p67 = dev_primary[PRIMARY_LABEL].quantile(0.67)

labels_df = labels_df.with_columns(
    (pl.col(PRIMARY_LABEL) > 0).cast(pl.Int8).alias(BINARY_LABEL),
    pl.when(pl.col(PRIMARY_LABEL).is_null())
    .then(None)
    .when(pl.col(PRIMARY_LABEL) > p67)
    .then(1)
    .when(pl.col(PRIMARY_LABEL) < p33)
    .then(-1)
    .otherwise(0)
    .cast(pl.Int8)
    .alias(THREE_CLASS_LABEL),
)
print(f"Constructed {', '.join(ALL_LABELS)}")
# 显示文字：开发样本的三分位点：`{p33:.6f}` 和 `{p67:.6f}`
print(f"Development terciles: {p33:.6f} and {p67:.6f}")

# %% [markdown]
# <a id="d-window-validity"></a>
#
# ## D. 窗口有效性
#
# 移位操作总会返回某个结果，问题在于这个结果是否就是标签声称衡量的量。下面的每个条件即使遭到破坏，也不会报错，留下的数字仍可能看似合理，因此要逐项用断言验证。
#
# 第三条断言做的是完整核对，而非只检查界限。每个无标签行都必须恰好归因于一种情况：或者位于该合约序列的尾部，或者序列内部的时间网格缺少结算期。有标签的行数与这两种情况的行数相加，必须等于数据框的总行数。如果标签跨越合约边界，或者短期限标签被长期限标签的空值范围遮蔽，这一等式就不会成立。

# %%
for name, horizon in HORIZONS.items():
    span = pl.col("timestamp") + pl.duration(hours=BAR_HOURS * horizon)
    checked = forward_return(labels_df.drop("_label_end"), horizon, "_check")
    tail = pl.col("from_end") < horizon
    landed = pl.col("_label_end") == span
    causes = {"tail": tail, "grid hole": ~tail & ~landed}
    # 1. 前向窗口不完整时，标签必须为空，不能有数值。
    assert checked.filter(tail)["_check"].null_count() == checked.filter(tail).height
    # 2. 在结算时间网格上，每个有标签的窗口都恰好跨越其预测期限。
    assert checked.drop_nulls("_check").filter(~landed).height == 0
    # 3. 有标签的行与两种原因造成的无标签行合计覆盖全部行，每个无标签行只归因一次。
    counts = {cause: checked.filter(cond).height for cause, cond in causes.items()}
    labelled = checked["_check"].count()
    assert labelled + sum(counts.values()) == checked.height, (name, counts)
    unlabelled = ", ".join(f"{n:,} {cause}" for cause, n in counts.items())
    # 显示文字：`{name}`：有标签 `{labelled:,}` 行，无标签 `{unlabelled}`
    print(f"{name}: {labelled:,} labelled; unlabelled {unlabelled}")

# 4. 收益率为空时，不得生成有值的离散标签。
nulls = {n: labels_df[n].null_count() for n in ALL_LABELS}
assert nulls[BINARY_LABEL] == nulls[THREE_CLASS_LABEL] == nulls[PRIMARY_LABEL], nulls
# 显示文字：两个方向标签的空值位置均与 `{PRIMARY_LABEL}` 完全一致
print(f"Both direction labels null exactly where {PRIMARY_LABEL} does")

# %% [markdown]
# 下图的位置零代表每个合约最后一根可用的 K 线。非空率必须恰好在最后 `horizon` 个位置降为零，在更早的位置上保持平坦。单看有效行总数，无法发现这项检查能识别的两类错误：在本该为空的尾部虚构标签，或用长期限标签的空值范围遮蔽短期限标签。在预测期限以外，图中每个位置的非空率都是一。D 节统计的网格缺口十分罕见，没有落在任何合约的这几个末端位置，因此只体现在该节的计数中，没有出现在这里。

# %%
profile = (
    labels_df.filter(pl.col("from_end") <= max(HORIZONS.values()) + 3)
    .group_by("from_end")
    .agg([pl.col(n).is_not_null().mean().alias(n) for n in RETURN_LABELS])
    .sort("from_end")
)
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
for name, colour, fmt in zip(
    RETURN_LABELS, (COLORS["blue"], COLORS["amber"]), ("o-", "s--"), strict=True
):
    label = f"{name}, h={HORIZONS[name]}"
    ax.plot(profile["from_end"], profile[name], fmt, ds="steps-mid", color=colour, label=label)
    ax.axvline(HORIZONS[name] - 0.5, color=colour, linestyle=":", lw=1)
# 显示文字：距各合约序列末端的结算期数
ax.set_xlabel("Settlement periods from the end of each symbol's series")
# 显示文字：标签非空的合约占比
ax.set_ylabel("Share of symbols with a non-null label")
ax.set_ylim(-0.05, 1.08)
note = "Dotted lines mark each horizon; a fabricated tail would sit flat across it"
# 显示文字：各标签在序列末尾置空的期数恰好等于各自的预测期限
# 显示文字：点线标出各预测期限；若尾部标签是虚构的，曲线会水平穿过点线
add_message_title(ax, "Each label nulls exactly its own horizon of trailing periods", subtitle=note)
ax.legend(loc="center right", frameon=False)
# 显示文字：按距各序列末端的位置统计的标签非空率。
show_with_alt(fig, "Non-null label rate by position from the end of each series.")

# %% [markdown]
# <a id="e-distribution-and-base-rate"></a>
#
# ## E. 分布与基准率
#
# 标签的数值有多大？在各个市场状态下，它的含义是否相同？从这里到 G 节，所有计算都仅使用开发窗口，并按标签的**终点**而非观测日期截取数据。在留出集开始前不久观测到的行，其结果仍要到留出集内才能确定，因此按观测日期筛选会纳入当时结果尚不可知的行。标签文件保留所有行，因为这个限制只适用于本笔记本分析的数据，不限制写出的数据。

# %%
dev = {
    name: forward_return(labels_df.drop("_label_end"), horizon, "_check")
    .filter(pl.col("_label_end") < HOLDOUT_START)
    .drop_nulls(name)
    for name, horizon in HORIZONS.items()
}
for name, frame in dev.items():
    # 显示文字：`{name}`：开发样本共 `{frame.height:,}` 行，截至 `{frame['timestamp'].max()}`
    print(f"{name}: {frame.height:,} development rows through {frame['timestamp'].max()}")

# %% [markdown]
# 两个收益率标签绘制在同一坐标轴上，使用完全相同的分箱，计数轴采用对数刻度。值得关注的差异在于分布形状，宽度用两个离散程度指标就能概括。对于较长期限的标签，落在横轴右界之外的概率质量远多于落在左界之外的概率质量。偏度反映了这种不对称性，但统计矩表无法直观呈现它。横轴左右对称，显示范围比两个标签各自的取值范围都窄，因此下方分别统计超出左右边界的行数，不将这些行绘入图中。

# %%
bins = np.linspace(-0.45, 0.45, 91)
styles = {
    VARIANT_LABEL: dict(color=COLORS["amber"], alpha=0.6, zorder=1),
    PRIMARY_LABEL: dict(color=COLORS["blue"], histtype="step", lw=2, zorder=2),
}
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
for name in (PRIMARY_LABEL, VARIANT_LABEL):
    series = dev[name][name]
    label = f"{name}, std {series.std():.3f}, skew {series.skew():.1f}"
    ax.hist(series.to_numpy(), bins=bins, label=label, **styles[name])
ax.axvline(0, color=COLORS["neutral"], linestyle="--", lw=0.8)
ax.set_yscale("log")
# 显示文字：前向收益率
ax.set_xlabel("Forward return")
# 显示文字：每个分箱的行数（对数刻度）
ax.set_ylabel("Rows per bin, log scale")
note = "Identical bins, development window; rows beyond the axis are counted below"
# 显示文字：预测期限更长时，分布不仅更宽，两侧尾部也更厚
# 显示文字：开发窗口内使用相同分箱，超出横轴范围的行数列于下方
add_message_title(ax, "The longer horizon fattens both tails, not just the width", subtitle=note)
ax.legend(loc="upper left", frameon=False)
# 显示文字：两个标签的直方图使用相同分箱，计数轴采用对数刻度。
show_with_alt(fig, "Histograms of both labels on identical bins and a log count axis.")

for name in RETURN_LABELS:
    col, series = pl.col(name), dev[name][name]
    lo, hi = dev[name].filter(col < bins[0]).height, dev[name].filter(col > bins[-1]).height
    # 显示文字：`{name}`：标准差 `{series.std():.5f}`，偏度 `{series.skew():.2f}`，超出横轴左界 `{lo}` 行、右界 `{hi}` 行
    print(f"{name}: std {series.std():.5f}, skew {series.skew():.2f}, {lo} left {hi} right of axis")

# %% [markdown]
# 第 7.2 节要求跟踪基准率随时间的变化。对于离散标签，这意味着逐期统计各类别的占比。这里的两个划分阈值是常数，因此各年间变化的是标签所依据的收益率的波动率，这种变化体现在中间类别的占比上。

# %%
annual = (
    dev[PRIMARY_LABEL]
    .with_columns(pl.col("timestamp").dt.year().alias("year"))
    .group_by(["year", THREE_CLASS_LABEL])
    .agg(pl.len().alias("n"))
    .with_columns((pl.col("n") / pl.col("n").sum().over("year")).alias("fraction"))
    .sort("year")
)
years = annual["year"].unique().sort().to_list()
classes = {
    -1: ("down", COLORS["blue"]),
    0: ("middle", COLORS["neutral"]),
    1: ("up", COLORS["amber"]),
}

fig, ax = plt.subplots(figsize=FIGSIZE["single_wide"])
for offset, (cls, (cls_name, colour)) in enumerate(classes.items()):
    rows = annual.filter(pl.col(THREE_CLASS_LABEL) == cls).sort("year")
    x = np.arange(len(years)) + (offset - 1) * 0.27
    ax.bar(x, rows["fraction"].to_numpy(), 0.27, color=colour, label=cls_name)
# 显示文字：合并样本占比
ax.axhline(1 / 3, color=COLORS["copper"], linestyle="--", lw=1.2, label="pooled share")
ax.set_xticks(np.arange(len(years)), [str(year) for year in years])
# 显示文字：年份
ax.set_xlabel("Year")
# 显示文字：各类别行数占比
ax.set_ylabel("Share of rows in each class")
note = "Development window; the cuts are the pooled terciles, so only the mix moves"
# 显示文字：阈值固定时，各类别占比会随波动率变化
# 显示文字：开发窗口内以合并样本的三分位点为阈值，因此只有类别占比发生变化
add_message_title(ax, "A fixed cut lets the class mix drift with volatility", subtitle=note)
ax.legend(loc="upper left", frameon=False, ncols=4)
# 显示文字：三分类标签中各类别逐年的占比。
show_with_alt(fig, "Class shares of the three-class label, year by year.")

middle = annual.filter(pl.col(THREE_CLASS_LABEL) == 0)["fraction"]
# 显示文字：`{THREE_CLASS_LABEL}` 的中间类别占比逐年变化，范围为 `{middle.min():.3f}` 至 `{middle.max():.3f}`
print(f"{THREE_CLASS_LABEL} middle share runs {middle.min():.3f} to {middle.max():.3f} by year")

# %% [markdown] tags=["results"]
# 在开发窗口内，八小时标签的标准差为 0.03417，偏度为 1.31。二十四小时标签的标准差为 0.06424，与预测期限所暗示的八小时标准差的三的平方根倍接近，但偏度达到 8.20，额外的概率质量集中在一侧。三分类标签按构造在合并样本上均衡，在任何单一年份内却都不均衡：在开发样本的四年间，中间类别的行数占比从 0.229 到 0.448 不等。

# %% [markdown]
# <a id="f-overlap-and-effective-sample-size"></a>
#
# ## F. 窗口重叠与有效样本量
#
# 每期都对多期标签采样，会使相邻行共享前向窗口的大部分区间，因此直接使用行数会高估证据量。两项测量从不同角度量化这一影响：重叠随滞后期衰减得有多快，以及计入重叠后这些行相当于多少个有效观测。`effective_sample_size` 按合约应用第 7.2 节的平均唯一性权重，因为并发程度取决于同一合约自身各窗口的重叠情况。
#
# 单期标签可以用来检验测量方法本身，而非检验数据。相邻的单期前向收益率基于互不重叠的收益区间，因此没有任何一行与相邻行共享窗口的任何部分，每个唯一性权重都必须为 1，有效样本量也必须等于行数。如果加权时把作为起点的 K 线也算作窗口占用的一期，结果就会减半，却可能被误认为是对估计的细化。
#
# 区间互不重叠并不意味着相互独立，下图说明了这一点：单期标签的窗口与其他任何行都没有重叠，其自相关却仍不为零。平均唯一性只对窗口重叠作折减，不对序列依赖作折减，因此这里的测量都没有扣除后者的影响，按预测期限设置折间隔也做不到这一点。
#
# 两项统计量都以各行所在的结算期 `slot` 为计数依据，因此 D 节统计的缺口仍会保留。只有当两个结算时点之间恰好相隔指定的滞后期数时，这对观测才参与自相关计算；每个窗口的唯一性也只按它实际跨越的结算期加权。这也解释了为何变体标签的有效样本比例略高于 1/h，而非与之精确到小数点后四位都相同：缺口会让重叠提前结束，缺口两侧的行因而保留了一部分在窗口充分重叠时会因共享而被折减的信息。

# %%
max_lag = HORIZONS[VARIANT_LABEL] + 4
acf = {n: panel_autocorrelation(dev[n], n, max_lag=max_lag, bar_col="slot") for n in RETURN_LABELS}

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
for name, colour in zip(RETURN_LABELS, (COLORS["blue"], COLORS["amber"]), strict=True):
    ax.plot(np.arange(1, max_lag + 1), acf[name], marker="o", color=colour, lw=2, label=name)
    ax.axvline(HORIZONS[name], color=colour, linestyle=":", lw=1.5)
ax.axhline(0, color=COLORS["neutral"], lw=0.8)
# 显示文字：滞后期数（以结算期计）
ax.set_xlabel("Lag in settlement periods")
# 显示文字：面板自相关
ax.set_ylabel("Panel autocorrelation")
note = "Dotted lines mark each label's horizon; demeaned within symbol, then pooled"
# 显示文字：窗口重叠是自相关的主要来源，滞后达到预测期限时重叠结束
# 显示文字：点线标出各标签的预测期限；数据先在各合约内去均值，再合并计算
add_message_title(ax, "Overlap drives the autocorrelation and ends at the horizon", subtitle=note)
ax.legend(loc="upper right", frameon=False)
# 显示文字：两个标签的面板自相关随滞后期数的变化。
show_with_alt(fig, "Panel autocorrelation of both labels against lag in periods.")

for name, horizon in HORIZONS.items():
    n_rows, n_eff = effective_sample_size(dev[name], horizon=horizon, bar_col="slot")
    # 显示文字：`{name}`：N=`{n_rows:,}`，N_eff=`{n_eff:,.0f}`，比值为 `{n_eff / n_rows:.3f}`，窗口充分重叠时的对应值为 `{1 / horizon:.3f}`；滞后一期的自相关为 `{acf[name][0]:.3f}`，滞后达到预测期限时为 `{acf[name][horizon - 1]:.3f}`
    print(
        f"{name}: N={n_rows:,}, N_eff={n_eff:,.0f}, ratio {n_eff / n_rows:.3f} against "
        f"{1 / horizon:.3f} for windows overlapping this fully; autocorrelation "
        f"{acf[name][0]:.3f} at lag one, {acf[name][horizon - 1]:.3f} at its horizon"
    )

# %% [markdown] tags=["results"]
# 八小时标签的 66,604 行开发样本对应 66,604 个有效观测。预测期限为一期时，相邻窗口互不重叠，因此这一结果验证的是加权方法，而非数据。二十四小时标签的 66,550 行对应 22,201 个有效观测，比例为 0.334，而三期窗口充分重叠时的理论比例为 0.333。其自相关从滞后一期时的 0.673 降至滞后三期时的 -0.020。每个交叉验证折所需的清除间隔由前向窗口本身决定，与这一有效观测数无关。

# %% [markdown]
# <a id="g-baseline-floor"></a>
#
# ## G. 基线水平
#
# 在开发窗口内，先不做特征工程，只用一个信号来预测主标签，即溢价指数的滚动 z 分数。`setup.yaml` 将该信号指定为处理变量，`03_financial_features` 使用与这里相同的辅助函数重新计算它，并沿用该名称。只有在构建特征前先衡量预先指定的最简单信号已有怎样的预测能力，才有依据判断后续改进。
#
# 信息系数（IC）是在每个结算时点计算横截面秩相关，再对各结算时点取平均，这也是评价排序模型的指标。库函数将输出按时间顺序排列，标准误的计算依赖这个顺序。最小横截面规模设为横截面规模中位数的一半，而非固定数量，因此在不同大小的合约池中具有相同的含义。某次结算的横截面规模低于门槛时，就不计算该期相关系数。打印的计数是参与统计的结算期数，并非窗口内的结算期总数。
#
# 标准误采用 Newey-West 估计，带宽取一天所包含的结算期数。如果只按预测期限选取带宽，带宽就会为零，相当于不做校正。主标签的窗口虽然没有重叠，但产生 IC 的溢价 z 分数变化缓慢，因此 IC 序列仍存在序列依赖。

# %%
ZSCORE_BARS = setup["features"]["windows"]["premium_zscore"]["14d"]
TREATMENT = setup["causal"]["treatment"]
ZSCORE_CLIP = setup["features"]["clip"]["zscore"]

baseline = (
    labels_df.with_columns(
        rolling_zscore("premium_index_close", ZSCORE_BARS, "symbol")
        .clip(-ZSCORE_CLIP, ZSCORE_CLIP)
        .alias("premium_z")
    )
    .filter(pl.col("_label_end") < HOLDOUT_START)
    .drop_nulls([PRIMARY_LABEL, "premium_z"])
)
median_cross_section = int(baseline.group_by("timestamp").len()["len"].median())
ic = cross_sectional_ic_series(
    baseline,
    baseline,
    pred_col="premium_z",
    ret_col=PRIMARY_LABEL,
    date_col="timestamp",
    entity_col="symbol",
    min_obs=median_cross_section // 2,
).sort("timestamp")  # 打乱时间顺序后计算的 HAC 自协方差没有意义
stats = compute_ic_hac_stats(ic, ic_col="ic", maxlags=PER_DAY)

# 显示文字：基线：以 `{ZSCORE_BARS}` 期溢价 z 分数（特征 `{TREATMENT}`）预测 `{PRIMARY_LABEL}`，共 `{baseline.height:,}` 行，横截面规模中位数为 `{median_cross_section}`
print(
    f"Baseline: {ZSCORE_BARS}-period premium z-score, the feature {TREATMENT}, against "
    f"{PRIMARY_LABEL}: {baseline.height:,} rows, median cross-section {median_cross_section}"
)
# 显示文字：参与评分的结算期数为 `{stats['n_periods']:,}`，窗口内共有 `{ic.height:,}` 期；其余各期有报价的合约数少于 `{median_cross_section // 2}`，未计算相关系数
print(
    f"  settlements scored {stats['n_periods']:,} of {ic.height:,} in the window; the rest had "
    f"fewer than {median_cross_section // 2} symbols quoting and carry no correlation"
)
# 显示文字：平均 IC 为 `{stats['mean_ic']:.4f}`
print(f"  mean IC {stats['mean_ic']:.4f}")
# 显示文字：HAC t 值为 `{stats['t_stat']:.2f}`，使用 `{stats['effective_lags']}` 个 Bartlett 滞后项，未经校正的 t 值为 `{stats['naive_t_stat']:.2f}`，p 值为 `{stats['p_value']:.3g}`
print(
    f"  HAC t {stats['t_stat']:.2f} on {stats['effective_lags']} Bartlett lags, "
    f"naive t {stats['naive_t_stat']:.2f}, p {stats['p_value']:.3g}"
)

# %% [markdown]
# 仅凭均值无法判断这种关系贯穿整个窗口，还是集中在某一段时间。只有在后一种情况下，基线才会是单一市场状态造成的假象。下图的平滑窗口包含三十天的结算期。

# %%
IC_SMOOTHING = 30 * PER_DAY
smooth = pl.col("ic").rolling_mean(IC_SMOOTHING, min_samples=IC_SMOOTHING // 3).alias("ic_smooth")
rolling_ic = ic.with_columns(smooth).drop_nulls("ic_smooth")
mean_ic = stats["mean_ic"]

fig, ax = plt.subplots(figsize=FIGSIZE["single_wide"])
# 显示文字：三十天滚动均值
ax.plot(
    rolling_ic["timestamp"].to_list(),
    rolling_ic["ic_smooth"].to_numpy(),
    color=COLORS["blue"],
    label="thirty-day rolling mean",
)
# 显示文字：开发窗口均值 `{mean_ic:+.3f}`
ax.axhline(mean_ic, color=COLORS["amber"], linestyle="--", label=f"development mean {mean_ic:+.3f}")
ax.axhline(0, color=COLORS["neutral"], lw=0.8)
# 显示文字：结算日期
ax.set_xlabel("Settlement date")
# 显示文字：横截面秩 IC
ax.set_ylabel("Cross-sectional rank IC")
note = "Rolling mean of the per-settlement IC over the development window"
# 显示文字：溢价反转贯穿整个窗口，但强弱不一
# 显示文字：开发窗口内各结算期 IC 的滚动均值
add_message_title(ax, "Premium reversal runs through the whole window, unevenly", subtitle=note)
ax.legend(loc="upper right", frameon=True, framealpha=0.9)
# 显示文字：窗口内各结算期秩 IC 的滚动均值。
show_with_alt(fig, "Rolling mean of the per-settlement rank IC over the window.")

# %% [markdown] tags=["results"]
# 溢价 z 分数对八小时标签的平均 IC 为 -0.0352，负号符合反转信号的预期。使用未经校正的标准误时，t 统计量为 -7.90；使用三个 Newey-West 滞后项时，t 统计量为 -7.92。两者接近，是因为这一带宽下的校正幅度很小。特征需要超越的就是 -0.0352 所代表的预测能力。这一基线根据横截面规模达到至少八个合约的 3,655 个结算期计算，整个合约池的横截面规模中位数为 16 个合约。

# %% [markdown]
# <a id="h-artifacts-and-the-audit-record"></a>
#
# ## H. 产出文件与审计记录
#
# 每个标签都写入单独的 Parquet 文件，笔记本还在每个文件旁写入一个小型 JSON 文件，描述相应 Parquet 文件的内容。这样，事后也能识别标签文件：即使两次运行生成的文件行列数和大小都相同，只要数值不同，就能区分。JSON 文件记录了所写数值的摘要，任何数值变化都会改变摘要。它还记录行数、标识每一行的列、写出文件的笔记本，以及构建标签所用价格数据的摘要。最后这项摘要把标签与其使用的数据版本关联起来。
#
# `case_studies/utils/cv_window.py` 根据 `config/setup.yaml` 和这里写出的 Parquet 文件的时间轴，为每个标签分别划定训练模型所用的前向滚动验证折。因此，哪些行写入文件，决定了各折的边界落在哪里。

# %%
for name in ALL_LABELS:
    record = write_artifact(
        labels_df.select(["timestamp", "symbol", name]).drop_nulls(),
        LABELS_DIR / f"{name}.parquet",
        keys=["timestamp", "symbol"],
        written_by="02_labels",
        inputs={"market_data": MARKET_DATA_DIGEST},
    )
    # 显示文字：`{name}`.parquet：`{record['n_rows']:,}` 行，摘要 `{record['digest']}`
    print(f"{name}.parquet: {record['n_rows']:,} rows, digest {record['digest']}")

# %% [markdown]
# 第 7.2 节要求在完成标签定义时生成这份记录。每个标签占一行，内容由上面计算出的数值生成，无需手工填写。

# %%
base_rates = {
    PRIMARY_LABEL: f"mean {dev[PRIMARY_LABEL][PRIMARY_LABEL].mean():+.5f}",
    VARIANT_LABEL: f"mean {dev[VARIANT_LABEL][VARIANT_LABEL].mean():+.5f}",
    BINARY_LABEL: f"up share {dev[PRIMARY_LABEL][BINARY_LABEL].mean():.4f}",
    THREE_CLASS_LABEL: f"cut at {p33:.6f} and {p67:.6f} on the pooled development sample",
}
readers = dict.fromkeys(
    ALL_LABELS, "the modelling notebooks, as a variant declared in `setup.yaml`"
)
readers[PRIMARY_LABEL] = "04_model_based_features.py, 05_evaluation.py and the modelling notebooks"
# 显示文字：标签审计记录
print("\nLabel audit record")
for name, base in base_rates.items():
    horizon = HORIZONS.get(name, HORIZONS[PRIMARY_LABEL])
    # 显示文字：`{name}`
    #   锚点         在 t 时刻结束的永续合约 K 线的收盘价
    #   预测期限     `{horizon}` 个结算周期，共 `{horizon * BAR_HOURS}` 小时
    #   结果确定时点 固定为 t+h。每个时间戳标明对应 K 线的
    #                收盘时点，因此无需判定日内事件的先后顺序
    #   重叠         相邻行共享 `{horizon - 1}` 个周期
    #   基准率       `{base}`
    #   使用方       `{readers[name]}`
    print(
        f"\n{name}\n  anchor       perpetual close of the bar completing at t"
        f"\n  horizon      {horizon} settlement periods, {horizon * BAR_HOURS} hours"
        f"\n  resolution   fixed at t+h; a timestamp names the boundary at which its own bar"
        f"\n               closed, so no intraday tie-break arises"
        f"\n  overlap      {horizon - 1} periods shared by consecutive rows"
        f"\n  base rate    {base}\n  consumed by  {readers[name]}"
    )

# %% [markdown]
# <a id="what-the-labels-hold-and-what-they-owe"></a>
#
# ## 标签包含什么，应覆盖哪些观测
#
# 对于本阶段刚写出的文件，有两个问题要问，而文件中已有的行只能回答其中一个。第一个问题是每列里有什么：有没有空值，恰好等于零的占比有多大，极端值偏离分布主体有多远，以及有没有常数列。越过阈值需要给出一句解释，单凭这一点还不能下结论：如果一半行的收益率为零，就说明有问题，而对均衡的方向标签来说，这正是预期的表现。
#
# 第二个问题是覆盖率，计算它需要从标签以外取得分母。**参照基准是 `bars`**，它包含每份永续合约实际有交易的所有结算周期，原则上都可以在这些周期上计算前瞻收益率。如果只拿一个标签与其余三个比较，四个标签同时缺失的周期就会被掩盖。与 K 线面板对照，就能发现这些周期。
#
# 单凭百分比无法判断覆盖率是否合理，因此在输出数值之前，先为每个标签明确哪些位置允许缺失。在每个品种历史序列的最后 `horizon` 个结算周期，前瞻收益率本就不应有值，因为计算它所需的期末价格落在窗口结束之后。两个离散化标签都是主收益率标签的函数，预测期限与主标签完全相同。表中应显示三者的缺口一致，这有其原因，并非巧合。缺口按品种分别统计，因此样本期中途上市的永续合约只按自身的结算周期核算。最后验收时需要解释的是余下的缺口：这些键缺失在品种自身的时间跨度内，无法用预测期限解释。

# %%
LABEL_HORIZONS = {
    **HORIZONS,
    BINARY_LABEL: HORIZONS[PRIMARY_LABEL],
    THREE_CLASS_LABEL: HORIZONS[PRIMARY_LABEL],
}
expected_keys = bars.select(["symbol", "timestamp"]).unique()
# 显示文字：K 线面板：`{expected_keys.height:,}` 个有交易的 (symbol, period) 键，覆盖 `{expected_keys['symbol'].n_unique()}` 份永续合约和 `{expected_keys['timestamp'].n_unique()}` 个结算周期
print(
    f"bar panel: {expected_keys.height:,} traded (symbol, period) keys across "
    f"{expected_keys['symbol'].n_unique()} perpetuals and "
    f"{expected_keys['timestamp'].n_unique()} settlement periods\n"
)
for name in ALL_LABELS:
    written = labels_df.select(["symbol", "timestamp", name]).drop_nulls()
    render_quality_report(
        quality_report(
            written,
            name=name,
            key_columns=["symbol", "timestamp"],
            expected=expected_keys,
            keys=["symbol", "timestamp"],
            entity="symbol",
            session="timestamp",
            expected_missing={
                "trailing": (
                    LABEL_HORIZONS[name],
                    f"{LABEL_HORIZONS[name]}-period forward window past the end of the window",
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
# **四个标签均完整，两个离散化标签缺失的键与主标签逐一吻合。** K 线面板包含 108,298 个有交易的键，覆盖 19 份永续合约和 6,575 个八小时结算周期。`fwd_ret_8h` 的覆盖率为 99.98%，`fwd_ret_24h` 为 99.93%。在窗口末尾，19 份永续合约各自缺失的周期数都恰好等于相应标签的预测期限，分别为一个和三个周期，没有一份合约多缺一个周期。`fwd_dir_8h` 和 `fwd_dir_8h_3c` 缺失的 27 个键与 `fwd_ret_8h` 完全相同。由主收益率推导的标签理应如此，但仍值得对照表格核实：如果离散化过程又丢失了行，这里的数字就会不同。
#
# **八小时预测期限下，剩余缺口为 8 个键，一天预测期限下为 24 个键，两者都出现在同样的四份永续合约中。** 这些缺口位于各品种自身的时间跨度内，每个品种缺失的键数恰好是其预测期限所含周期数的两倍。这对应于该永续合约的 K 线序列中有两处中断，每处造成的缺口都相当于一个前瞻窗口。这一缺口仅占面板的 0.02%，不改变任何验证折或排名。将其输出，便于检查它是否维持在这一规模。
#
# **四个标签中，没有任何一列越过分布阈值。** 没有常数列，也没有任何列含有非有限值。方向标签各取值的占比接近一半，符合均衡指示变量的预期表现。设置零值占比上限，是为了发现大部分观测值都为零的*收益率*。这个上限有意留得较宽，以免对本就应有一半零值的标签误报。两个收益率标签都呈现出永续合约八小时收益率所具有的厚尾特征，这里未对任何数值做缩尾处理。
# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **首先将数据提供方的时间戳调整为数据实际可知的时点。** 如果用开盘时间标记 K 线，就会把当时无法通过交易获得的收益率归到该时点，此后的每次移位都会继承这一错误。
# 2. **在计算收益率所用的价格序列上度量前瞻窗口。** 如果在已合并预测变量的数据表上构建标签，标签就会继承预测变量的缺口。某次结算缺少预测变量，即使期初和期末价格都存在，相应标签也会变成空值。一行能否生成标签只取决于价格，能否用该行做预测则取决于预测变量。用来回答后一个问题的数据合并应放在后面。
# 3. **用断言检查前瞻窗口，并逐一核清每个无标签行的成因。** 窗口不完整、结算时间网格有缺口、标签跨越品种边界，这些问题都可能不触发报错，却留下貌似合理的数值。要求各项计数之和与总行数相符，就能发现粗看行数时察觉不到的问题。
# 4. **按标签窗口的终点截取诊断样本。** 如果一行在留出集开始前就已观测到，但结果要到留出集内才确定，它就属于留出集。因此，计算可用观测的截止边界时，要从留出集起点按市场自身的结算网格回推一个预测期限。
# 5. **前瞻窗口重叠时，行数会高估证据量，有效观测数可以量出高估了多少。** 选一个答案显而易见的预测期限来检验度量方法：相邻的单周期收益率区间互不重叠，因此有效观测数必须等于行数。如果加权时把起点 K 线也计入窗口，有效观测数就会减半。
# 6. **衡量研究假设所指定的信号本身已有的预测能力，并使用考虑序列依赖性的标准误。** 对存在序列依赖的 IC 序列使用朴素 t 统计量，会把相关的结算期视为独立证据。如果统计周期数时把未参与评分的结算期也算进去，就会从另一个方面高估证据量。
#
# **已知局限。** 标签衡量的是价格收益率，不包含资金费现金流，因此这里没有衡量赚取资金费的持有收益策略。研究范围是固定的十九个品种组成的面板，并未按各时点的流动性排名选取品种。三分类的两个切分阈值是用整个开发样本估计出的常数，其影响可以从 E 节的逐年图中看出。如果在每个训练折内单独校准，各行所属的类别就会改变，本笔记本没有这样做。基线只考察了一个信号，且只使用一种回看窗口长度。
#
# **下一步**：`03_financial_features.py` 使用同一组 K 线序列构建特征面板。这些特征与本节的标签首次在 `04_model_based_features.py` 中合并，并在此基础上加入 GJR-GARCH 特征和 HMM 市场状态特征。
