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
# <a id="us-firm-characteristics-label-engineering"></a>
#
# # 美国公司特征：标签工程
#
# 本案例的每个模型都以预测这里定义的标签为训练目标。因此，标签一旦出错，当时可能毫无迹象，却会影响此后的每项指标和每次回测。本笔记本明确标签衡量什么、何时可知，用数据核对面板的配对方式是否符合提供方的说明，衡量各行包含多少独立信息，并评估研究已指定的最简单信号对标签的预测表现，最后写出后续流程所依赖的标签文件。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 根据数据判断预先构建的研究面板已将每行与哪个月的收益率配对，而不直接采信提供方的说明
# - 检查标签是否恰好只在未观测到结果的行上缺失；仅统计有标签的行数无法判断这一点
# - 判断公司分类规则是否需要在每个训练期内重新估计，还是其构造方式本身就排除了后续数据
# - 衡量下一行的标签重复了上一行结果的多少，并将行数换算成等效的独立观测数
# - 衡量研究已指定的信号对标签的预测表现，让后续构建的特征有一个在其产生之前就已确定的比较基准
#
# <a id="book-reference-prerequisites-and-artifacts"></a>
#
# ## 对应章节、前置条件与输出文件
#
# 对应第 7 章第 7.2 节。本笔记本通过 `load_firm_characteristics()` 读取 Chen-Pelger-Zhu 面板；[`01_feasibility_analysis`](01_feasibility_analysis.ipynb) 已检验该面板的横截面广度和交易成本下的可行性。本笔记本还读取 `config/setup.yaml`，其中声明了标签集、缓冲期和留出集边界。输出包括供回测为头寸定价的 `labels/prices.parquet`、每个已声明标签各自的 parquet 文件、与上述各文件一同保存并说明其内容的小型 JSON 记录，以及 `config/cv_config.json`，后者将这些标签所决定的交叉验证折边界纳入版本控制。

# %%
# 中文说明
# 美国公司特征：标签工程。
"""US Firm Characteristics: Label Engineering."""

import json
from datetime import date

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import yaml
from matplotlib.ticker import PercentFormatter
from ml4t.diagnostic.metrics import compute_ic_hac_stats, cross_sectional_ic_series

from case_studies.utils.artifact_digest import value_digest, write_artifact
from case_studies.utils.artifact_quality import quality_report, render_quality_report
from case_studies.utils.label_diagnostics import effective_sample_size, panel_autocorrelation
from case_studies.utils.warning_policy import apply_notebook_warning_policy
from data import load_firm_characteristics
from utils.artifact_specs import resolve_label_buffer, resolve_label_horizon
from utils.cv_splits import generate_cv_splits
from utils.paths import display_path, get_case_study_dir
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

apply_notebook_warning_policy()

CASE_STUDY_ID = "us_firm_characteristics"
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
LABELS_DIR = CASE_DIR / "labels"

# %% [markdown]
# 这两个参数界定研究窗口，下文会读取二者。发布数据的起点比这里采用的窗口早二十年。`setup.yaml` 声明的交叉验证折要求在首个验证年之前有十年的训练数据；所选窗口留足了这段时间，也无需追溯到横截面规模仅为后来一半的时期。

# %% tags=["parameters"]
START_DATE = "1990-01-01"
END_DATE = "2016-12-31"

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 定义标签所需的全部参数都在 `config/setup.yaml` 中声明，并在这里绑定到变量。若在单元格中手动输入期限或边界，就会为流程其余部分从文件中读取的值另建一份副本；只要修改其中一处，两者便会失去同步。
#
# 配置声明了三种时长，使用这个面板时很容易混淆其中任意两种。`labels.buffer` 是训练窗口与随后的验证窗口之间预留的间隔。`labels.horizons` 是从标签自身的时间戳到结果确定所经过的时间，划分器据此确定最后一个验证折的截止位置。第三种时长是标签衡量结果所跨的时间，它是计算 Newey-West 滞后阶数和有效样本量的时间单位。这里的缓冲期为一个月。由于发布数据按收益实现的月份为每行标注日期，结果确定期为零。标签跨度为一个月，缓冲期也是按这一跨度设定的。D 节将检验确定第二种时长所依据的时间对齐关系。

# %%
SETUP = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())

PRIMARY_LABEL = SETUP["labels"]["primary"]
LABEL_NAMES = [PRIMARY_LABEL, *SETUP["labels"].get("variants", [])]
WINSORIZED_LABEL, CLASS_LABEL = LABEL_NAMES[1], LABEL_NAMES[2]
OUTCOME_HORIZON = resolve_label_horizon(CASE_STUDY_ID, PRIMARY_LABEL, SETUP)
LABEL_BUFFER = resolve_label_buffer(CASE_STUDY_ID, PRIMARY_LABEL, SETUP)
LABEL_SPAN_MONTHS = int(str(LABEL_BUFFER).rstrip("Mm"))
HOLDOUT_START = date.fromisoformat(str(SETUP["evaluation"]["holdout_start"]))
BASELINE_SIGNAL = SETUP["causal"]["treatment"]
KEYS = ["timestamp", "symbol"]

# 显示文字：标签：`{LABEL_NAMES}`，主标签 `{PRIMARY_LABEL}`，跨度 `{LABEL_SPAN_MONTHS}` 个月，缓冲期 `{LABEL_BUFFER}`，结果确定期 `{OUTCOME_HORIZON}`
# 研究窗口从 `{START_DATE}` 到 `{END_DATE}`，留出集始于 `{HOLDOUT_START}`
print(
    f"Labels: {LABEL_NAMES}, primary {PRIMARY_LABEL}, span {LABEL_SPAN_MONTHS} month, "
    f"buffer {LABEL_BUFFER}, outcome horizon {OUTCOME_HORIZON}\n"
    f"Study window {START_DATE} to {END_DATE}, holdout opens {HOLDOUT_START}"
)

# %% [markdown]
# <a id="a-the-learning-task"></a>
#
# ## A. 学习任务
#
# 本研究检验的是一个横截面假设。各公司的财务比率、基于价格的指标和换手率代理指标各不相同。该假设认为，在这些指标上排名靠前的公司，下个月的收益率会高于排名靠后的公司。这里的排名以当月有交易的其他公司为参照，而非孤立地评价一家公司。因此，标签取公司的月度总收益率，使用该标签的策略在横截面上构建多空组合。
#
# 决策频率由 `setup.yaml` 规定：月末收盘时确定持仓，下次开盘时执行，因此一个月既是头寸的持有期，也是衡量结果的区间。会计变量每年六月底更新一次，基于价格的变量每月末更新一次，因此每月调仓是这份数据所支持的最高频率。
#
# 两个变体都是对同一个月度结果的变换，没有另行定义结果。之所以采用缩尾收益率，是因为个股月度收益率的横截面中会出现高达百分之几百的数值，采用平方误差损失拟合时，模型会集中精力拟合这些极端值。分类标签把同一收益率转化为一个排名问题：这家公司的收益率是否位于当月的前半数？相较于收益率的大小，这一问题更贴近多空组合的实际决策依据。

# %% [markdown]
# <a id="b-preparation-before-the-label"></a>
#
# ## B. 构建标签前的准备
#
# **面板已经对齐，使用这份数据时很容易犯的错误就是再次对齐。** Chen、Pelger 和 Zhu 发布的数据每行包含一对观测：一家公司在某月末的特征，以及该公司随后一个月实现的收益率。行日期取收益实现的月份，因此模型读取的信息比它预测的结果早一个月。如果再将 `ret` 向前移一次，就会把公司的特征与两个月后实现的收益率配对。这里先不把这种对齐关系当作既定事实，D 节将用数据检验。
#
# 除此之外不再做变换。提供方已对特征做过横截面秩变换，收益率则是原始月度总收益率。哪些公司进入股票池由提供方的完整性规则决定：只有全部特征均可用，才保留该公司当月的观测。因此，这道筛选在运行本笔记本前就已完成，本笔记本和阶段 03 都不会再剔除任何一行。
#
# 如果标签需要通过移动价格序列来构建，而非直接从某一列读取，那么构建标签与筛选样本的先后顺序就很重要，顺序弄反也不会报错。移位按行计数，若先剔除不合格的行，移位就会跨过被删除的部分。这样一来，缺口有多长，原本的单月标签就会跨越多长时间，整列看起来却仍然完整。先构建标签再筛选，或将期限表示为一段实际时长、让缺口产生空值，都能避免这个问题。

# %%
window = pl.col("timestamp").is_between(
    pl.lit(START_DATE).str.to_date(), pl.lit(END_DATE).str.to_date()
)
firm_chars = load_firm_characteristics(split="all").filter(window).sort(["symbol", "timestamp"])
CHARACTERISTICS = [c for c in firm_chars.columns if c not in {*KEYS, "ret", "split"}]

# 将其记入下文写出的每个产物的 `inputs`；否则，使用更新版数据重新运行时，将无法与本次运行区分。
MARKET_DATA_DIGEST = value_digest(firm_chars, [*KEYS, "ret"])

# 显示文字：`{firm_chars['symbol'].n_unique():,}` 家公司，`{firm_chars.height:,}` 条公司月度观测
print(f"{firm_chars['symbol'].n_unique():,} firms, {firm_chars.height:,} firm-months")
# 显示文字：月末日期从 `{firm_chars['timestamp'].min()}` 到 `{firm_chars['timestamp'].max()}`，共 `{len(CHARACTERISTICS)}` 个特征，`{firm_chars['ret'].null_count()}` 行缺少收益率
print(
    f"Month-ends {firm_chars['timestamp'].min()} to {firm_chars['timestamp'].max()}, "
    f"{len(CHARACTERISTICS)} characteristics, {firm_chars['ret'].null_count()} rows without a return"
)
print(f"market_data digest: {MARKET_DATA_DIGEST}")

# %% [markdown]
# <a id="c-label-construction"></a>
#
# ## C. 标签构建
#
# 三个标签沿用同一套执行约定，只需定义一次：
#
# $$r_{i,t} = \frac{P_{i,t}}{P_{i,t-1}} - 1$$
#
# 其中，$P_{i,t}$ 为公司 $i$ 在月份 $t$ 的月末复权收盘价；记录 $r_{i,t}$ 的行还包含在月份 $t-1$ 收盘时观测到的特征。这就是第 7.2 节从收盘到收盘的约定，决策在两次收盘中较早的那一次作出。按照 `setup.yaml` 的声明，使用该标签的策略在下次开盘时才成交，因此标签略去了从决策时的收盘到该次开盘之间的隔夜价格变动。发布数据不含开盘价，无法衡量这段价差，因此这里保留标签与实际交易收益率之间的这一已知差异，不作校正。
#
# $r_{i,t}$ 已由提供方计算，标签库没有需要移位的序列，因此这里不调用它。`fixed_time_horizon_labels` 用价格列除以该列的滞后值，而发布数据没有价格列。两个变体都是对主标签的横截面变换，均在各月内单独计算。
#
# **两种阈值均取自其适用月份的横截面**，因此都只用到了当时可得的信息。第 7.2 节在这里作了区分：在某个月有交易的公司之间计算百分位数，只用到该月收盘时已有的信息；沿时间轴计算百分位数则会用到后续月份的数据，因此必须在训练折内估计。按中位数划分本身也使两个类别的占比都接近一半，E 节将实际测量这一比例，而不预设结果。
#
# 标签在其所在行标注的月末即可确定，因为该行报告的收益是截至该月末的一个月内实现的。能否查看一个标签，取决于其结果确定的日期。若结果在 `evaluation.holdout_start` 当天或之后确定，该行就属于为最终测试预留的时期，因此会写入标签文件，但不参与下文的任何测量。文件本身保留所有行，因为后续阶段需要在留出集的月份上评分。
#
# `month` 列为面板自身的各个月末依次编号。D 节和 F 节依据这个编号计数，而不按行的位置计数。这样，当某家公司缺少一个月的观测时，缺口两侧的行就不会被当作连续观测。

# %%
month_ends = firm_chars.select("timestamp").unique().sort("timestamp").with_row_index("month")
bounds = firm_chars.group_by("timestamp").agg(
    pl.col("ret").median().alias("_median"),
    pl.col("ret").quantile(0.01).alias("_lo"),
    pl.col("ret").quantile(0.99).alias("_hi"),
)
labels_df = (
    firm_chars.join(month_ends, on="timestamp", how="left")
    .join(bounds, on="timestamp", how="left")
    .with_columns(
        pl.col("timestamp").alias("_label_end"),
        pl.col("ret").alias(PRIMARY_LABEL),
        pl.col("ret").clip(pl.col("_lo"), pl.col("_hi")).alias(WINSORIZED_LABEL),
        pl.when(pl.col("ret").is_not_null())
        .then(pl.col("ret") > pl.col("_median"))
        .cast(pl.Int32)
        .alias(CLASS_LABEL),
    )
)
dev = labels_df.filter(pl.col("_label_end") < HOLDOUT_START)
# 显示文字：已为 `{labels_df.height:,}` 条公司月度观测构建标签 `{', '.join(LABEL_NAMES)}`，其中开发期截至 `{dev['timestamp'].max()}`，共 `{dev.height:,}` 行，涵盖 `{dev['timestamp'].n_unique()}` 个月末和 `{dev['symbol'].n_unique():,}` 家公司
print(
    f"Constructed {', '.join(LABEL_NAMES)} on {labels_df.height:,} firm-months, "
    f"{dev.height:,} of them development rows through {dev['timestamp'].max()}: "
    f"{dev['timestamp'].n_unique()} month-ends, {dev['symbol'].n_unique():,} firms"
)

# %% [markdown]
# <a id="d-window-validity"></a>
#
# ## D. 窗口有效性
#
# 得到的列总会有正确的长度，问题在于其中的值是否确为标签声称衡量的量。这里的收益率已由提供方计算，本笔记本未做移位，因此没有自行构建的窗口需要验证。主标签就是换了名称的 `ret`，缩尾标签是按各自月份的百分位数截断后的 `ret`，分类标签也只在 `ret` 有值时才有定义。对这三项中的任何一项设置断言，都只会重复构建该列的表达式，这样的断言不可能失败，因此三项均不设断言。
#
# 真正可能出错的是两次按月连接。任何一次连接中出现重复的月末日期，都会使面板行数成倍增加，却不触发异常。代码用断言检查了这一点。提供方对特征与收益率的配对方式是否如 B 节所述，取决于发布的数据，而非这段代码。下一个单元格将从数据中检验这一点。

# %%
# 每家公司每月只有一行，因此两次按月连接都没有使面板行数膨胀。
assert labels_df.select(pl.struct(KEYS).n_unique()).item() == labels_df.height

clipped = labels_df.filter(pl.col(PRIMARY_LABEL) != pl.col(WINSORIZED_LABEL)).height
skipped = labels_df.select((pl.col("month").diff().over("symbol") > 1).sum()).item()
# 显示文字：共有 `{clipped:,}` 条收益率按其所在月份的百分位数截断，收益率共 `{labels_df.height:,}` 条；各公司的历史记录中共有 `{skipped:,}` 处跳过了月末观测
print(
    f"{clipped:,} of {labels_df.height:,} returns clipped by their own month's percentiles; "
    f"{skipped:,} places where a firm skips a month-end inside its own history"
)

# %% [markdown]
# B 节所述的对齐关系是后续所有数值的基础，可以用发布数据本身加以检验。`ST_REV` 是短期反转特征：它取截至特征观测日各公司自身最近一个月的收益率，再在公司之间排名。因此，检验 `ST_REV` 与标签的秩相关性，就能判断特征记录于哪一行的收益实现之后，只有一个滞后期能体现这一对应关系。只对恰好相隔一个月末的行进行配对，因此若某家公司缺少一个月的观测，该缺口处就不产生配对。

# %%
step = pl.col("month").diff().over("symbol")
alignment = dev.with_columns(
    pl.when(step == 1).then(pl.col(PRIMARY_LABEL).shift(1).over("symbol")).alias("_previous"),
    pl.when(step.shift(-1).over("symbol") == 1)
    .then(pl.col(PRIMARY_LABEL).shift(-1).over("symbol"))
    .alias("_next"),
)
for described, column in (
    ("the previous month's", "_previous"),
    ("this row's own", PRIMARY_LABEL),
    ("the next month's", "_next"),
):
    paired = alignment.drop_nulls(["ST_REV", column])
    value = paired.select(pl.corr("ST_REV", column, method="spearman")).item()
    # 显示文字：ST_REV 与`{described:>21}`收益率的秩相关系数：`{value:+.3f}`
    print(f"ST_REV against {described:>21} return: rank correlation {value:+.3f}")

# %% [markdown]
# 下图的零点是每家公司在面板中出现的最后一个月。该处的每个标签都必须有值，因为当月报告的收益在这一行写入前就已实现。灰线显示同一面板向前移位一次后的结果。此图正是为了揭示这一错误：如果只看有效行的总数，两种形态都会被判为完整。
#
# 横轴按面板自身的月末序列计数，而不按行计数。因此，如果某家公司缺少一个月的观测，缺口两侧的观测就会显示为相隔两个月末，而非一个。

# %%
profile = (
    labels_df.with_columns(
        (pl.col("month").max().over("symbol") - pl.col("month")).alias("from_end"),
        pl.col(PRIMARY_LABEL).shift(-LABEL_SPAN_MONTHS).over("symbol").alias("_shifted"),
    )
    .filter(pl.col("from_end") <= LABEL_SPAN_MONTHS + 4)
    .group_by("from_end")
    .agg(pl.col(c).is_not_null().mean() for c in [*LABEL_NAMES, "_shifted"])
    .sort("from_end")
)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
back = profile["from_end"]
markers = zip(LABEL_NAMES, (COLORS["blue"], COLORS["amber"], COLORS["copper"]), "os^", strict=True)
for name, color, marker in markers:
    ax.plot(back, profile[name], marker, ms=8, mfc="none", c=color, label=name)
ax.plot(
    back, profile["_shifted"], "--", ds="steps-mid", lw=1.4, c=COLORS["neutral"], label="shifted"
)
# 显示文字：从各公司在面板中的最后一个月往前数的月末数
# 显示文字：有标签的公司占比
ax.set(
    xlabel="Month-ends back from each firm's last month in the panel",
    ylabel="Share of firms carrying a label",
    ylim=(-0.08, 1.12),
)
# 显示文字：每家公司在面板中的最后一个月都有标签
# 显示文字：三个标签的曲线重合；向前移位一次就会使零点处的标签全部缺失
add_message_title(
    ax,
    "Every firm's last month in the panel carries a label",
    subtitle="All three labels sit on one another; one forward shift empties position zero",
)
ax.legend(loc="lower right", frameon=False, ncol=2)
# 显示文字：从各公司的最后一次观测往前数，按相隔的月末数展示标签非空的比例。
show_with_alt(fig, "Non-null label rate by month-ends back from each firm's last observation.")

# %% [markdown]
# <a id="e-distribution-and-base-rate"></a>
#
# ## E. 分布与基准率
#
# 标签的数值尺度有多大？在不同市场状态下，同样的数值是否具有相同含义？
#
# 两个连续标签绘在同一坐标系中，采用相同的分箱，计数轴使用对数刻度。图要展示的是分布形状；若只关心宽度，两个分布各自的标准差就足以说明。两个序列在分布主体部分几乎无法区分，只有到了尾部才分开：缩尾标签止于所有月份中最外侧的截断边界，原始标签则继续延伸。横轴必须越过这条边界，否则图形恰好会在两个标签开始分离的地方被截断。即便如此，横轴上限仍远低于原始标签的最大收益率，超出范围的观测不绘出，只在图下方列出行数。

# %%
bins = np.linspace(-1.0, 2.0, 91)
histograms = {
    PRIMARY_LABEL: dict(color=COLORS["neutral"], histtype="step", lw=2, zorder=2),
    WINSORIZED_LABEL: dict(color=COLORS["amber"], alpha=0.8, zorder=1),
}
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
for name, style in histograms.items():
    series = dev[name]
    tag = f"{name}, std {series.std():.3f}, kurtosis {series.kurtosis():.1f}"
    ax.hist(series.to_numpy(), bins=bins, label=tag, **style)
ax.axvline(0, color=COLORS["neutral"], linestyle="--", lw=0.8)
# 显示文字：单月总收益率
# 显示文字：每个分箱的公司月度观测数（对数刻度）
ax.set(xlabel="One-month total return", ylabel="Firm-months per bin, log scale", yscale="log")
ax.xaxis.set_major_formatter(PercentFormatter(1.0))
# 显示文字：按各月百分位数缩尾只会收窄分布的尾部
# 显示文字：开发窗口内采用相同分箱；超出横轴范围的行数列于下方
add_message_title(
    ax,
    "Winsorizing at the monthly percentiles pulls in only the tails",
    subtitle="Identical bins, development window; rows beyond the axis are counted below",
)
ax.legend(loc="upper right", frameon=False, fontsize=8)
# 显示文字：原始标签与缩尾标签的直方图，使用相同分箱，计数采用对数刻度。
show_with_alt(fig, "Histograms of the raw and winsorized labels on identical bins, log counts.")

for name in (PRIMARY_LABEL, WINSORIZED_LABEL):
    series, drawn = dev[name], dev[name].is_between(bins[0], bins[-1]).sum()
    # 显示文字：`{name}`：均值 `{series.mean():+.5f}`，标准差 `{series.std():.5f}`，峰度 `{series.kurtosis():.2f}`，范围从 `{series.min():.3f}` 到 `{series.max():.3f}`，`{series.len() - drawn:,}` 行超出横轴范围
    print(
        f"{name}: mean {series.mean():+.5f}, std {series.std():.5f}, "
        f"kurtosis {series.kurtosis():.2f}, range {series.min():.3f} to {series.max():.3f}, "
        f"{series.len() - drawn:,} rows beyond the axis"
    )

# %% [markdown]
# 第 7.2 节要求跟踪标签的数值尺度和基准率随时间的变化。对于连续标签，需要关注模型据以排名的公司间收益率差异能否维持：差异收窄时，同样的秩相关性所对应的收益也会减少。先在每个月末计算各公司收益率的离散程度，再按年取平均。因为如果把一年内所有公司月度观测合在一起计算一个标准差，就会把市场自身的逐月波动也计入公司间的差异，而排名模型只根据公司间的差异评分。对于分类标签，需要关注的是归入高收益类别的公司占比。下图的下半部分显示，按中位数划分是否确实产生了预期的类别平衡。

# %%
monthly = dev.group_by("timestamp").agg(
    pl.col(PRIMARY_LABEL).std().alias("dispersion"),
    pl.col(CLASS_LABEL).mean().alias("upper_share"),
    (pl.col("ret") == pl.col("_median")).mean().alias("tied"),
)
annual = (
    monthly.group_by(pl.col("timestamp").dt.year().alias("year"))
    .agg(pl.col("dispersion").mean(), pl.col("upper_share").mean())
    .sort("year")
)
fig, axes = plt.subplots(2, 1, sharex=True, figsize=FIGSIZE["dual_v"])
panels = (
    ("dispersion", COLORS["blue"], annual["dispersion"].median(), "Cross-firm return std"),
    ("upper_share", COLORS["amber"], 0.5, "Share in the upper class"),
)
for ax, (column, color, reference, ylabel) in zip(axes, panels, strict=True):
    ax.plot(annual["year"], annual[column], "o-", ms=4, lw=1.8, c=color)
    ax.axhline(reference, color=COLORS["neutral"], ls="--", lw=1.1)
    ax.set_ylabel(ylabel)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
# 下半幅子图的纵轴以类别占比各半处为中心，根据该子图实际绘制的年度序列对称设置上下限。
# 这样，曲线到中心线的距离就表示类别占比偏离均分的幅度。如果用月度序列的取值范围设置上下限，下半幅子图的大部分区域就会留白，年度序列的起伏也会显得平坦。
reach = (annual["upper_share"] - 0.5).abs().max() * 1.3
# 显示文字：年份
axes[1].set(ylim=(0.5 - reach, 0.5 + reach), xlabel="Year")
# 显示文字：离散程度随市场状态而变，按中位数划分的类别仍大致均衡
# 显示文字：月度横截面统计量的年度均值；虚线分别标示典型年份的离散程度和类别均分线
add_message_title(
    axes[0],
    "Dispersion shifts across regimes while the median split stays balanced",
    subtitle="Annual means of the monthly cross-section; dashed lines mark the typical year's "
    "dispersion and an even split",
)
# 显示文字：上图为公司间收益率离散程度的年度均值，下图为高收益类别的公司占比。
show_with_alt(fig, "Annual mean cross-firm return dispersion above, upper-class share below.")

peak, trough = (annual.sort("dispersion", descending=d).row(0, named=True) for d in (True, False))
# 显示文字：离散程度在 `{peak['year']:.0f}` 年达到峰值 `{peak['dispersion']:.1%}`，相比之下，`{trough['year']:.0f}` 年为 `{trough['dispersion']:.1%}`；各年度的中位数为 `{annual['dispersion'].median():.1%}`
# 高收益类别的月度占比从 `{monthly['upper_share'].min():.3f}` 到 `{monthly['upper_share'].max():.3f}`，均值为 `{monthly['upper_share'].mean():.3f}`；占比低于一半是因为部分公司的收益率恰好等于中位数，这些公司最多占当月公司的 `{monthly['tied'].max():.3f}`
print(
    f"dispersion peaks at {peak['dispersion']:.1%} in {peak['year']:.0f} against "
    f"{trough['dispersion']:.1%} in {trough['year']:.0f}; median year "
    f"{annual['dispersion'].median():.1%}\n"
    f"upper class runs {monthly['upper_share'].min():.3f} to {monthly['upper_share'].max():.3f} "
    f"per month, mean {monthly['upper_share'].mean():.3f}; the shortfall is returns tied at the "
    f"median, up to {monthly['tied'].max():.3f} of a month's firms"
)

# %% [markdown] tags=["results"]
# 在开发窗口内，原始标签的标准差为 0.17430，峰度为 335.36，缩尾标签的对应值为 0.14850 和 6.47。按各月自身的百分位数截断，只改变了五十分之一的行，却几乎消除了全部四阶矩。公司间收益率的离散程度并不稳定，2000 年达到峰值 22.4%，2013 年为 11.8%，各年度的中位数为 15.3%。相比之下，分类标签的基准率较为稳定，月度值介于 0.438 和 0.500 之间，均值为 0.498。高收益类别占比不足一半，是因为部分公司的收益率恰好等于当月中位数；这些公司在单月的占比最高达 0.084。

# %% [markdown]
# <a id="f-overlap-and-effective-sample-size"></a>
#
# ## F. 窗口重叠与有效样本量
#
# 如果标签的采样间隔短于它所衡量的时间跨度，相邻行就会反映同一价格路径上相互重叠的区段，此时行数会夸大数据实际提供的证据。这里每家公司每月观测一次，每个标签衡量一个月，因此相邻标签采用的收益率区间没有重叠。两项测量从不同尺度反映这一点：一项是各滞后期的自相关系数，另一项是根据每行窗口被其他行覆盖的程度调低该行权重后得到的行数，即第 7.2 节所述的平均唯一性加权计数。
#
# 两项测量都读取 `month`，即每行在面板自身月末序列中的位置，而非它在当前保留的行中的位置。否则，如果某家公司缺少一个月的观测，缺口两侧的行就会被当作连续观测，实际毫无重叠的两个窗口也会被配成一对。

# %%
MAX_LAG = 12
acf = {n: panel_autocorrelation(dev, n, max_lag=MAX_LAG, bar_col="month") for n in LABEL_NAMES}

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
lags = np.arange(1, MAX_LAG + 1)
palette = (COLORS["blue"], COLORS["amber"], COLORS["copper"])
for name, color in zip(LABEL_NAMES, palette, strict=True):
    ax.plot(lags, acf[name], "o-", ms=3, lw=1.6, c=color, label=name)
ax.axhline(0, color=COLORS["neutral"], lw=0.8)
# 显示文字：滞后期（按月末计）
# 显示文字：面板自相关系数
ax.set(xlabel="Lag in month-ends", ylabel="Panel autocorrelation")
# 显示文字：月度标签呈现微弱反转，未出现由窗口重叠造成的自相关衰减
# 显示文字：相邻标签的收益率区间没有重叠，因此图中各滞后期均不涉及窗口重叠
add_message_title(
    ax,
    "Monthly labels carry weak reversal rather than an overlap decay",
    subtitle="Consecutive labels share no return interval, so every lag drawn is already "
    "overlap-free",
)
ax.legend(loc="lower right", frameon=False)
# 显示文字：三个标签的面板自相关系数随滞后期的变化，滞后期按月末计。
show_with_alt(fig, "Panel autocorrelation of all three labels against lag in month-ends.")

# 期限为 h 的标签使用其窗口内实现的 h 期收益率，晚一期的相邻标签与它共享其中的 h-1 期，因此期限为一期时，两者没有任何重叠。
n_rows, n_eff = effective_sample_size(dev, horizon=LABEL_SPAN_MONTHS, bar_col="month")
assert n_eff == n_rows, "a one-month label overlaps nothing, so every row must weigh one"
# 显示文字：`{PRIMARY_LABEL}`：N=`{n_rows:,}`，N_eff=`{n_eff:,.0f}`，比值 `{n_eff / n_rows:.4f}`；滞后一期的自相关系数为 `{acf[PRIMARY_LABEL][0]:+.4f}`，滞后 `{MAX_LAG}` 期时为 `{acf[PRIMARY_LABEL][-1]:+.4f}`
print(
    f"{PRIMARY_LABEL}: N={n_rows:,}, N_eff={n_eff:,.0f}, ratio {n_eff / n_rows:.4f}; "
    f"autocorrelation {acf[PRIMARY_LABEL][0]:+.4f} at lag one, "
    f"{acf[PRIMARY_LABEL][-1]:+.4f} at lag {MAX_LAG}"
)

# %% [markdown] tags=["results"]
# 开发窗口内的 780,882 条公司月度观测相当于 780,882 条有效观测：单月标签按月采样，与相邻标签没有共同的收益率区间，因此平均唯一性为一，有效观测数与行数之比为 1.0000。剩余的自相关来自收益率过程本身，而非标签的构造方式：滞后一个月时为 -0.0227，滞后十二个月时为 -0.0045。这正是特征 `ST_REV` 已经体现的短期反转。每个交叉验证折需要预留的清除间隔由前瞻窗口决定，这里为一个月。

# %% [markdown]
# <a id="g-baseline-floor"></a>
#
# ## G. 基准水平
#
# 这里只在开发期各月用主标签评估一个信号，不做任何特征工程。这个信号就是 `setup.yaml` 指定的原始动量特征，直接采用提供方给出的排名；它也是 `09_causal_dml.py` 所估计效应的处理变量。下一个笔记本构建的特征必须超过这一基准值，而只有在任何特征构建之前就确定基准，超过它才有意义。
#
# 信息系数是信号与结果在当月有交易的公司之间的秩相关系数，先逐月末计算，再取平均。这是排名模型的评分依据。若将所有公司月度观测合并起来计算一个相关系数，回答的就是另一个问题，因为这样会把公司之间的相对排名与市场自身的逐月变动混为一谈。库函数返回按时间排序的序列，下文计算标准误依赖这一次序。
#
# 如果某个月的横截面包含的公司太少，得到的秩相关系数噪声就太大，不宜计入平均值，因此公司数低于下限的月份会被剔除。下限取各月公司数中位数的一半，而非固定数量，这样同一规则也适用于规模不同的股票池。标准误采用 Newey-West 调整，允许一个月的信息系数与下个月的信息系数相关。统计结果报告的观测数是实际参与计算的月末数。

# %%
baseline = dev.drop_nulls([BASELINE_SIGNAL, PRIMARY_LABEL])
min_obs = int(baseline.group_by("timestamp").len()["len"].median() // 2)

ic = cross_sectional_ic_series(
    baseline,
    baseline,
    pred_col=BASELINE_SIGNAL,
    ret_col=PRIMARY_LABEL,
    date_col="timestamp",
    entity_col="symbol",
    min_obs=min_obs,
).sort("timestamp")  # 打乱时间顺序后计算的 HAC 自协方差没有意义
stats = compute_ic_hac_stats(ic, ic_col="ic", label_horizon=LABEL_SPAN_MONTHS)

# 无论横截面大小如何，`ic` 对每个月末都保留一行；公司数低于 `min_obs` 时，相关系数留空。计算统计量时会剔除这些空值，因此报告的是实际纳入计算的观测数。
# 显示文字：基准：用 `{PRIMARY_LABEL}` 评估 `{BASELINE_SIGNAL}`，横截面至少包含 `{min_obs}` 家公司
#   计入统计量的月末数为 `{stats['n_periods']:,}`，共 `{dev['timestamp'].n_unique()}` 个月末
#   平均 IC `{stats['mean_ic']:+.5f}`，HAC 标准误 `{stats['hac_se']:.5f}`
#   HAC t 值 `{stats['t_stat']:+.2f}`，Bartlett 滞后阶数 `{stats['effective_lags']}`，未经调整的 t 值 `{stats['naive_t_stat']:+.2f}`，p 值 `{stats['p_value']:.3g}`
print(
    f"Baseline: {BASELINE_SIGNAL} against {PRIMARY_LABEL}, minimum cross-section {min_obs} firms\n"
    f"  month-ends entering the statistic {stats['n_periods']:,} "
    f"of {dev['timestamp'].n_unique()}\n"
    f"  mean IC {stats['mean_ic']:+.5f}, HAC standard error {stats['hac_se']:.5f}\n"
    f"  HAC t {stats['t_stat']:+.2f} on {stats['effective_lags']} Bartlett lags, "
    f"naive t {stats['naive_t_stat']:+.2f}, p {stats['p_value']:.3g}"
)

# %% [markdown] tags=["results"]
# 在开发期全部 312 个月末，每个横截面至少有 1293 家公司，原始动量与月度标签的平均信息系数为 +0.04398。使用未经调整的标准误，得到的 t 统计量为 +6.89。单看一个月的标签期限，无需纳入任何滞后项，但 Newey-West 规则在这里选取了 5 个滞后项，得到的 HAC t 统计量为 +6.14，标准误为 0.00716。因此，评价特征时，比较基准并非零：特征必须超越 0.04398 的平均信息系数。数据已经表明该值显著异于零，而这一基准在构建任何特征之前就已确定。

# %% [markdown]
# <a id="h-artifacts-and-the-audit-record"></a>
#
# ## H. 输出文件与审计记录
#
# 这里每写出一个文件，都会在同一目录保存一份小型 JSON 记录，让后来的读者无需打开文件就能区分其不同版本，并能追溯内容来源。记录包含一个摘要，即根据文件中的值计算出的短字符串，任何一个值改变，摘要都会随之改变。记录还包含行数、标识每行的列、写出文件的笔记本，以及生成该文件所用的每个文件或数据集的摘要。最后一项将标签与计算它时使用的数据版本关联起来：缺少这一项，使用更新后下载的数据重新运行，就会与使用原先下载的数据重新运行毫无区别。
#
# 先写出特征面板，因为回测用它为本案例的头寸定价，三个标签也都来自它的 `ret` 列。两个变体都是由主标签变换而来，因此还会额外记录主标签的摘要。

# %%
prices = write_artifact(
    firm_chars.select([*KEYS, "ret", *CHARACTERISTICS]),
    LABELS_DIR / "prices.parquet",
    keys=KEYS,
    written_by="02_labels",
    inputs={"market_data": MARKET_DATA_DIGEST},
)
# 显示文字：prices.parquet：`{prices['n_rows']:,}` 行，摘要 `{prices['digest']}`
print(f"prices.parquet: {prices['n_rows']:,} rows, digest {prices['digest']}")

records: dict[str, dict] = {}
for name in LABEL_NAMES:
    derived = {} if name == PRIMARY_LABEL else {PRIMARY_LABEL: records[PRIMARY_LABEL]["digest"]}
    records[name] = write_artifact(
        labels_df.select([*KEYS, name]).drop_nulls(),
        LABELS_DIR / f"{name}.parquet",
        keys=KEYS,
        written_by="02_labels",
        inputs={"prices": prices["digest"], **derived},
    )
    # 显示文字：`{name}`.parquet：`{records[name]['n_rows']:,}` 行，摘要值 `{records[name]['digest']}`
    print(f"{name}.parquet: {records[name]['n_rows']:,} rows, digest {records[name]['digest']}")

# %% [markdown]
# 各建模阶段使用的训练期和验证期由 `case_studies/utils/cv_window.py` 针对每个标签分别计算，依据是 `config/setup.yaml` 和上文写出的标签文件中的日期范围。因此，哪些行写入文件，决定了各期的起止日期。凡是需要这些时段的阶段，都用同样的方法推导，而不读取先前某个笔记本碰巧写出的文件，因此都不依赖流水线的运行顺序。下面的单元格再次运行生成器，将结果保存到 `config/cv_config.json`，并纳入版本控制，记录由这些标签推导出的各折时间边界。这样，边界如有变动，就能在版本差异中看到。
#
# 传给生成器的两个时长就是上文区分的那两个。`label_buffer` 设定训练窗口与其验证窗口之间的间隔。`outcome_horizon` 表示最后一个验证日期之后还要过多久，结果才会确定。它决定了在留出集开始之前，最后一折的末尾需要缩短多少。这里无需缩短，因为每行的收益率在该行时间戳所标示的时点就已实现。

# %%
splits = generate_cv_splits(
    labels_df.select("timestamp"),
    case_study_id=CASE_STUDY_ID,
    label_buffer=LABEL_BUFFER,
    outcome_horizon=OUTCOME_HORIZON,
)
assert len(splits) == int(SETUP["evaluation"]["n_splits"])
assert max(split["val_end"] for split in splits).date() < HOLDOUT_START

BLOCKS = ("train_start", "train_end", "val_start", "val_end")
cv_config = {
    "case_study_id": CASE_STUDY_ID,
    "n_splits": len(splits),
    "train_size": str(SETUP["evaluation"]["train_size"]),
    "val_size": str(SETUP["evaluation"]["val_size"]),
    "holdout_start": HOLDOUT_START.isoformat(),
    "holdout_end": str(SETUP["evaluation"]["holdout_end"]),
    "splits": [
        {"fold": int(split["fold"]), "label_buffer": LABEL_BUFFER}
        | {key: split[key].date().isoformat() for key in BLOCKS}
        for split in splits
    ],
}
cv_path = CASE_DIR / "config" / "cv_config.json"
cv_path.write_text(json.dumps(cv_config, indent=2) + "\n")
last_val = max(split["val_end"] for split in splits).date()
# 显示文字：已保存 `{display_path(cv_path)}`：共 `{len(splits)}` 折，验证期截至 `{last_val}`
print(f"Saved {display_path(cv_path)}: {len(splits)} folds, validation through {last_val}")

# %% [markdown]
# 按第 7.2 节的要求，标签定义最后要附上这份记录。每个标签占一行，直接用上文计算出的数值生成，无需手工填写。

# %%
shared = "cv_window.py, for this label's training and validation periods; the model stages"
readers = {PRIMARY_LABEL: f"{shared}; 03_financial_features.py, to check firm identities match"}
# 显示文字：标签审计记录
print("\nLabel audit record")
for name in LABEL_NAMES:
    series = dev[name]
    base_rate = (
        f"upper class {series.mean():.3f} of firms"
        if name == CLASS_LABEL
        else f"mean {series.mean():+.5f}, std {series.std():.5f}"
    )
    # 显示文字：`{name}`
    #   锚点         该行所标月份的上月末复权收盘价
    #   跨度         `{LABEL_SPAN_MONTHS}` 个月，即该行所标的月份
    #   确定时点     在该月月末收盘时确定，即该行时间戳所标的时点；月线数据无需区分日内先后
    #   重叠         相邻行共有 `{LABEL_SPAN_MONTHS - 1}` 个月重叠
    #   基准率       `{base_rate}`
    #   使用方       `{readers.get(name, shared)}`
    print(
        f"\n{name}\n  anchor       the adjusted close of the month before the one dating the row"
        f"\n  span         {LABEL_SPAN_MONTHS} month, the month the row is dated by"
        f"\n  resolution   fixed at that month's close, the timestamp the row itself carries;"
        f" monthly bars need no intraday tie-break"
        f"\n  overlap      {LABEL_SPAN_MONTHS - 1} months shared by consecutive rows"
        f"\n  base rate    {base_rate}"
        f"\n  consumed by  {readers.get(name, shared)}"
    )

# %% [markdown]
# <a id="what-the-labels-hold-and-what-they-owe"></a>
#
# ## 标签包含哪些值，应覆盖哪些观测
#
# 对于本阶段刚写出的文件，有两个问题，仅凭文件里已有的行只能回答其中一个。第一个问题是每列里有哪些值：有无空值，恰好等于零的值占多少，极值离分布主体有多远，有没有整列取值恒定。越过阈值需要给一句说明，单凭这一点还不能下结论：缩尾后的收益率*本来就应该*在上下界处聚集，分类标签的取值也理应集中。
#
# 第二个问题是覆盖率，计算时需要从标签之外确定分母。**参照基准是 `firm_chars`**，即面板中的全部公司月度观测，原则上每条观测都可以有标签。如果只把一个标签与另外两个比较，就会漏掉三者同时缺失的月份；逐一与面板比较，就能发现这样的月份。
#
# 在这里，各标签允许缺失哪些观测格外容易说清，要求也格外严格：**结果确定时滞为零。** 每行标注的是收益率已经实现的月份，而非结果仍在未来的月份，因此样本末尾没有越界的前向窗口，样本开头也无需预热以填满窗口。只要面板中某条公司月度观测有收益率，这三个标签就都应有值。出现缺失，要么是源数据中的收益率为空，要么是本阶段的处理所致。

# %%
expected_keys = firm_chars.select(KEYS).unique()
# 显示文字：面板：`{expected_keys.height:,}` 个（公司，月份）组合键，涵盖 `{expected_keys['symbol'].n_unique()}` 家公司和 `{expected_keys['timestamp'].n_unique()}` 个月
print(
    f"panel: {expected_keys.height:,} (firm, month) keys across "
    f"{expected_keys['symbol'].n_unique()} firms and "
    f"{expected_keys['timestamp'].n_unique()} months\n"
)
for name in LABEL_NAMES:
    written = labels_df.select([*KEYS, name]).drop_nulls()
    render_quality_report(
        quality_report(
            written,
            name=name,
            key_columns=KEYS,
            expected=expected_keys,
            keys=KEYS,
            entity="symbol",
            session="timestamp",
            expected_missing={
                "trailing": (0, "the outcome horizon is zero, so nothing runs off the end")
            },
        )
    )
    print()

# %% [markdown]
# <a id="sign-off"></a>
#
# ### 验收结论
#
# **三个标签均与面板完全对应：804,530 条公司月度观测中，每个文件都覆盖了 804,530 条，无一缺失，也无多余记录。** 这正是结果确定时滞为零时应得到的数量。把它打印出来，正是为了核对这个预期。本书的其他每个案例都会在样本末尾损失一个预测期，在开头损失一段预热期。本案例的每行都以收益率实现的月份标记，因此末尾没有前向窗口越界，开头也无需等待窗口填满。这里哪怕少一个键，也意味着源数据中有空的收益率，或本阶段丢了一行；实际一个键也没少。
#
# **三个文件中，没有任何一列越过分布阈值。** 没有常数列，也没有哪列含有非有限值。缩尾标签由主标签变换而来，两者的键完全一致。这一点已由相同的覆盖情况证实，无需假定：如果变换本身丢了行，计数就会不同。缩尾处理按上文指定的边界截断取值，因此其分布尾部自然比原始收益率的尾部更短。分类标签的取值集中则是离散化的结果。零值占比的上限设得足够宽松，两种标签均未触发告警。
# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **使用预先构建的面板前，先从数据中验证其对齐方式。** 选取一个反映过去收益率的特征，在各个候选滞后期分别计算它与标签的相关性，就能判断特征记录在何时、先于哪一行的结果。对已移位的面板再移位一次，会造成错配，却不会报错。
# 2. **用断言核验：标签恰好出现在已观测到结果的位置。** 只统计有效行数，虚构的尾部和真正完整的尾部可能得到相同的计数。以各实体自身的最后一期为基准，查看距该期不同位置的空值率，就能区分两者。
# 3. **按每期交易公司的横截面确定阈值，可以一次处理整个样本；沿时间轴确定阈值，则必须在每个训练期内重新估计。** 各月的中位数和百分位数只使用当月已有的信息，因此较晚月份的信息不会经由这些阈值渗入较早的行。
# 4. **只有当前向窗口重叠时，行数才会夸大证据量。** 若每个标签的度量期内只观测一次，各行就完全独立，因此算出的有效观测数应当等于行数。这个情形值得检验，因为答案事先已知。
# 5. **用研究设计指定的信号作比较基准，不要挑选现有信号中最强的一个。** 后续特征需要超越的数值，只有在构建这些特征之前就已确定才有意义。
#
# **已知局限。** 发布的数据已匿名化，公司标识只在各自发布的数据块内保持一致，因此这里无法与具名证券或公司行动记录逐项核对。收益率由数据提供方计算，本案例沿用其处理退市和股息再投资的惯例，未经独立核验。标签衡量从收盘到收盘的收益率，而策略在下一次开盘时成交。发布的数据没有开盘价，无法量化这项差异。作为比较基准的信号只是数据所含数十个特征中的一个。
#
# **下一步**：`03_financial_features.py` 利用这些公司特征构建价值、质量、投资、动量和风险特征，并据此构建复合特征和交互项；`04_evaluation.py` 使用本节的标签对这些特征进行评分。
