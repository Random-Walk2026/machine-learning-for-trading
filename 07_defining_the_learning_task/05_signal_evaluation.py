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
# <a id="signal-evaluation-ic-quantiles-and-spreads"></a>
#
# # 信号评估：信息系数、分位数组与收益差
#
# **第 7 章：定义学习任务**
# **对应小节**：7.3 用特征和标签评估做初步筛选
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
#
# 本篇通过信息系数（IC）、分位数组收益和组间收益差演示**单因子评估**，回答两个问题：“这个因子能否预测横截面收益？它在哪种持有期限上有效？”
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 1. 计算横截面 IC，理解其时间序列性质。
# 2. 解读 IC、ICIR 及经 HAC 调整的显著性。
# 3. 分析分位数组收益、收益差以及各组收益是否随排名单调变化。
# 4. 比较不同期限，并正确处理收益窗口重叠带来的问题。
# 5. 测量换手率与信号半衰期。
#
# <a id="data-policy"></a>
#
# ## 数据约定
#
# 所有示例都使用案例研究存储库中的**真实 ETF 数据**。本篇完全不使用合成数据。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# - `02_preprocessing_pipeline` 介绍遵守数据切分边界的预处理，后面的**按验证折评估**以此为基础计算 IC。
# - `03_label_methods` 提供作为 `y_true` 的前瞻收益率标签。
# - 了解秩相关系数（Spearman）和滚动向前交叉验证。

# %%
# 中文说明
# 信号评估：用 IC、五分位组收益差和分类诊断分析阿尔法信号。
"""Signal Evaluation - IC analysis, quintile spreads, and classification diagnostics for alpha signals."""

from __future__ import annotations

import json

import numpy as np
import plotly.graph_objects as go
import polars as pl
from IPython.display import display
from ml4t.diagnostic.evaluation.binary_metrics import (
    binary_classification_report,
    wilson_score_interval,
)
from ml4t.diagnostic.metrics import cross_sectional_ic, pooled_ic
from ml4t.diagnostic.signal import analyze_signal
from plotly.subplots import make_subplots
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import (
    auc,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from data import load_etfs
from utils.paths import get_chapter_dir
from utils.reproducibility import set_global_seeds
from utils.style import (  # 导入 utils.style 即启用 ml4t 的 Plotly 模板
    COLORS,
    show_plotly_with_alt,
)

# %% tags=["parameters"]
SEED = 42
# 路径以章节所在目录为基准解析，不依赖当前工作目录。执行器会将 cwd 设为章节目录，因此直接使用相对于仓库根目录的路径字面量，会把出版用文件写到比预定位置深一层的目录中，图书制图流程便会继续从预定路径读取旧文件。
OUTPUT_DIR = get_chapter_dir(7) / "output"
START_DATE = "2006-01-01"
MAX_SYMBOLS = 0
N_PERMUTATIONS = 1000
DECAY_HORIZONS = (1, 2, 3, 5, 7, 10, 15, 21, 42)
N_SPLITS = 8

# %%
set_global_seeds(SEED)


# %% [markdown]
# <a id="data-contract"></a>
#
# ## 数据接口约定
#
# 信号分析需要两个符合特定结构的 DataFrame：
#
# **因子面板**：
# - `timestamp`：决策日期。
# - `symbol`：资产标识符。
# - `factor` 或其他信号列：因子取值。
#
# **价格面板**：
# - `timestamp`：同因子面板。
# - `symbol`：同因子面板。
# - `close` 或 `price`：收盘价。
#
# `ml4t-diagnostic` 库使用 ASOF 连接对齐两张表，在各决策点计算前瞻收益率。

# %%
# 加载真实 ETF 数据
etfs = load_etfs()
# 显示文字：ETF 证券池：`{etfs['symbol'].n_unique()}` 个证券代码，`{len(etfs):,}` 行
print(f"ETF universe: {etfs['symbol'].n_unique()} symbols, {len(etfs):,} rows")
# 显示文字：日期范围：`{etfs['timestamp'].min()}` 至 `{etfs['timestamp'].max()}`
print(f"Date range: {etfs['timestamp'].min()} to {etfs['timestamp'].max()}")

# %% [markdown]
# <a id="preparing-factor-and-price-panels"></a>
#
# ## 准备因子和价格面板
#
# 这里计算一个简单的动量因子（21 天收益率），并将数据整理成 `analyze_signal()` 所要求的格式。

# %% [markdown]
# 下方用 21 天收益率作为教学因子。生产中使用的因子由第 8 章的特征流程生成。

# %%
if START_DATE != "2006-01-01":
    etfs = etfs.filter(pl.col("timestamp") >= pl.lit(START_DATE).str.to_date())
if MAX_SYMBOLS > 0:
    keep = sorted(etfs["symbol"].unique().to_list())[:MAX_SYMBOLS]
    etfs = etfs.filter(pl.col("symbol").is_in(keep))

# 逐资产计算 21 天动量
factor_df = (
    etfs.sort(["symbol", "timestamp"])
    .with_columns(
        [(pl.col("close") / pl.col("close").shift(21).over("symbol") - 1).alias("factor")]
    )
    .filter(pl.col("factor").is_not_null())
    .select(["timestamp", "symbol", "factor"])
)

# 价格面板
prices_df = etfs.select(["timestamp", "symbol", "close"]).rename({"close": "price"})

# 显示文字：因子面板：`{factor_df.shape}`
print(f"Factor panel: {factor_df.shape}")
# 显示文字：价格面板：`{prices_df.shape}`
print(f"Price panel: {prices_df.shape}")
# 显示文字：因子概况：
print("Factor summary:")
display(factor_df.select("factor").describe())

# %%
# 前瞻收益率，供下方按验证折评估和二元分类的章节复用。
eval_df = (
    factor_df.join(prices_df, on=["timestamp", "symbol"], how="inner")
    .sort(["symbol", "timestamp"])
    .with_columns(
        fwd_21d=(pl.col("price").shift(-21).over("symbol") / pl.col("price") - 1),
    )
    .filter(pl.col("fwd_21d").is_not_null())
)
# 显示文字：评估面板：`{eval_df.shape}`（因子与 21D 前瞻收益率）
print(f"\nEvaluation panel: {eval_df.shape} (factor + 21D forward returns)")

# %% [markdown]
# <a id="correctness-screens"></a>
#
# ### 正确性筛查
#
# 评估预测能力之前，先核实依据所声明的流程是否能正确使用因子。正文的*正确性筛查*一节规定四项检查，本篇演示覆盖率和因子是否陈旧。使用基本面或第三方数据时，时点与滞后是否一致、筛选掩码是否对齐都很关键（第 8–10 章）；对于从价格直接推导的动量信号，这两项很容易满足。

# %% [markdown]
# **覆盖率**是因子具有非空值的（日期，资产）组合占所有组合的比例，分别报告整体和逐日结果。

# %%
all_pairs = prices_df.select("timestamp", "symbol").unique()
factor_pairs = factor_df.select("timestamp", "symbol").unique()
coverage = len(factor_pairs) / len(all_pairs)

# 逐日覆盖率（有因子值的资产数 / 资产总数）
daily_coverage = (
    all_pairs.join(factor_df, on=["timestamp", "symbol"], how="left")
    .group_by("timestamp")
    .agg(
        total=pl.len(),
        has_factor=pl.col("factor").is_not_null().sum(),
    )
    .with_columns(coverage=(pl.col("has_factor") / pl.col("total")))
    .sort("timestamp")
)

# 显示文字：=== 正确性筛查：覆盖率 ===
print("=== Correctness Screen: Coverage ===\n")
# 显示文字：整体覆盖率：`{coverage:.1%}`
print(f"Overall coverage: {coverage:.1%}")
# 显示文字：逐日覆盖率：最小 `{daily_coverage['coverage'].min():.1%}`，中位数 `{daily_coverage['coverage'].median():.1%}`，最大 `{daily_coverage['coverage'].max():.1%}`
print(
    f"Per-date coverage - min: {daily_coverage['coverage'].min():.1%}, "
    f"median: {daily_coverage['coverage'].median():.1%}, "
    f"max: {daily_coverage['coverage'].max():.1%}"
)
# 显示文字：注意：覆盖率低于 100% 属于预期结果。动量因子需要 21 天历史，
print("\nNote: Coverage < 100% is expected - momentum requires 21 days of history,")
# 显示文字：因此新上市资产的前 21 个交易日还没有因子值。
print("so new listings lack factor values during their first 21 trading days.")

# %% [markdown]
# **陈旧性检查**考察因子更新频率是否符合定义。由价格推导的动量信号应在每个交易日产生新值；若变化比例明显低于一，先排查数据缺口，而非归咎于信号。

# %%
staleness = (
    factor_df.sort(["symbol", "timestamp"])
    .with_columns(
        factor_change=(pl.col("factor") != pl.col("factor").shift(1).over("symbol")).cast(pl.Int32)
    )
    .group_by("symbol")
    .agg(
        n_obs=pl.len(),
        n_changes=pl.col("factor_change").sum(),
    )
    .with_columns(change_rate=(pl.col("n_changes") / pl.col("n_obs")))
)

median_change_rate = staleness["change_rate"].median()
min_change_rate = staleness["change_rate"].min()

# 显示文字：=== 正确性筛查：更新是否及时 ===
print("\n=== Correctness Screen: Staleness ===\n")
# 显示文字：每日变化率的中位数：`{median_change_rate:.1%}`
print(f"Median daily change rate: {median_change_rate:.1%}")
# 显示文字：最小变化率（情况最差的资产）：`{min_change_rate:.1%}`
print(f"Min change rate (worst asset): {min_change_rate:.1%}")
if median_change_rate > 0.9:
    # 显示文字：[PASS] 因子每天更新，符合对价格衍生信号的预期。
    print("[PASS] Factor updates daily as expected for a price-derived signal.")
else:
    # 显示文字：[WARNING] 部分资产的因子值长期未更新，请检查数据缺口。
    print("[WARNING] Some assets show stale factor values - investigate data gaps.")

# %% [markdown]
# <a id="information-coefficient-ic-analysis"></a>
#
# ## 信息系数（IC）分析
#
# IC 衡量信号与前瞻收益率之间的**横截面**秩相关：
#
# $$IC_t = \text{Spearman}(\text{signal}_{t}, \text{return}_{t \to t+h})$$
#
# 相关系数在每个时点 $t$ 跨资产计算。

# %%
# 运行信号分析
PERIODS = (1, 5, 21)  # 前瞻收益率期限（天）
QUANTILES = 5  # 五分位组分析

result = analyze_signal(
    factor_df,
    prices_df,
    periods=PERIODS,
    quantiles=QUANTILES,
    ic_method="spearman",  # 秩相关系数（对异常值较稳健）
    date_col="timestamp",
    asset_col="symbol",
)

# 显示文字：信号分析完成
print("Signal analysis complete")
# 显示文字：资产数：`{result.n_assets}`，日期数：`{result.n_dates}`
print(f"Assets: {result.n_assets}, Dates: {result.n_dates}")

# %%
# 分期限的信息系数
ic_rows = []
for period in PERIODS:
    period_key = f"{period}D"
    ic_mean = result.ic.get(period_key, float("nan"))
    icir = result.ic_ir.get(period_key, float("nan"))
    t_stat = result.ic_t_stat.get(period_key, float("nan"))
    p_value = result.ic_p_value.get(period_key, float("nan"))
    sig = "***" if p_value < 0.01 else "**" if p_value < 0.05 else "*" if p_value < 0.10 else ""
    ic_rows.append(
        {
            "horizon": period_key,
            "mean_ic": round(ic_mean, 4),
            "icir": round(icir, 3),
            "t_stat": round(t_stat, 2),
            "p_value": round(p_value, 4),
            "sig": sig,
        }
    )

ic_summary = pl.DataFrame(ic_rows)
ic_summary

# %% [markdown]
# <a id="two-ic-conventions-pooled-vs-cross-sectional"></a>
#
# ### 两种 IC 口径：合并计算与横截面计算
#
# 库同时提供两种口径。对于排序策略，必须分清二者：
#
# - **`pooled_ic`**：将**所有（日期，资产）观测**放在一起，只计算一个全局 Spearman 相关系数。会将*哪些日子的整体表现好*和*同一日内将哪些资产排对了*混在一起，对收益率均值随时间变化较敏感。
# - **`cross_sectional_ic`**：每日分别计算 Spearman 相关系数，再跨日期求平均。只测量多空策略能转化为收益的逐日排序能力，并能根据逐日 IC 序列给出 ICIR、t 统计量与 p 值。
#
# 第 14 章统一采用横截面口径。对同一份数据，两者可能相差很大：视收益率的市场状态结构而定，合并计算的 IC 绝对大小可能被高估，也可能被低估。

# %%
# 从 eval_df 构建期限为 21D 的（date、symbol、y_pred、y_true）数据帧
ic_frame = eval_df.select(
    [
        pl.col("timestamp").alias("date"),
        pl.col("symbol"),
        pl.col("factor").alias("y_pred"),
        pl.col("fwd_21d").alias("y_true"),
    ]
).drop_nulls()

ic_pooled = pooled_ic(ic_frame["y_pred"], ic_frame["y_true"], method="spearman")
ic_xs = cross_sectional_ic(
    ic_frame,
    ic_frame,
    pred_col="y_pred",
    ret_col="y_true",
    date_col="date",
    entity_col="symbol",
    method="spearman",
    min_obs=5,
)

# 显示文字：pooled_ic：`{ic_pooled:.4f}`（一次全局 Spearman 相关）
print(f"pooled_ic           : {ic_pooled:.4f}  (one global Spearman)")
# 显示文字：cross_sectional_ic：`{ic_xs['ic_mean']:.4f}`（`{ic_xs['n_periods']}` 个逐日 Spearman 相关的均值；t=`{ic_xs['ic_t']:.2f}`，p=`{ic_xs['p_value']:.4f}`）
print(
    f"cross_sectional_ic  : {ic_xs['ic_mean']:.4f}  "
    f"(mean of {ic_xs['n_periods']} daily Spearmans; "
    f"t={ic_xs['ic_t']:.2f}, p={ic_xs['p_value']:.4f})"
)

# %% [markdown]
# <a id="interpreting-an-ic-magnitude"></a>
#
# ### 解读 IC 的大小
#
# 解读平均 IC，应参照均值的标准误，而非只看醒目的点估计。标准误由逐日 IC 序列的期数 $T$ 及其离散程度共同决定：
#
# $$\text{SE}(\bar{\text{IC}}) \approx \frac{\sigma_{\text{IC}}}{\sqrt{T}}$$
#
# 因此相同的点估计在不同的 $\sigma_{\text{IC}}$ 和 $T$ 下，所提供的证据可截然不同。下面固定一个 $\bar{\text{IC}}$，针对三组不同的样本量和离散程度计算置信区间，方便核对并重新运行计算。

# %% tags=["results"]
IC_SCENARIO_MEAN = 0.02  # 固定一个平均 IC 点估计，三个情景都用它
IC_SCENARIOS = (
    ("ten years, tight daily IC", 2_500, 0.05),
    ("ten years, wide daily IC", 2_500, 0.30),
    ("one year, wide daily IC", 250, 0.30),
)
Z_95 = 1.96

# 显示文字：各行平均 IC 均固定为 `{IC_SCENARIO_MEAN}`，只改变 T 和 sigma。
print(f"Mean IC held at {IC_SCENARIO_MEAN} in every row; only T and sigma move.\n")
print(f"{'scenario':<28}{'T':>7}{'sigma':>8}{'SE':>9}{'95% CI':>20}")
print("-" * 72)
for label, T, sigma in IC_SCENARIOS:
    se = sigma / np.sqrt(T)
    lo, hi = IC_SCENARIO_MEAN - Z_95 * se, IC_SCENARIO_MEAN + Z_95 * se
    print(f"{label:<28}{T:>7,}{sigma:>8.2f}{se:>9.4f}{f'[{lo:+.3f}, {hi:+.3f}]':>20}")

# %% [markdown]
# 同一个点估计，第一行的区间明显高于零；第二行也高于零，但未告诉我们信号尾部如何表现；第三行则难以与零区分。因此报告逐日 IC 的均值时，应同时列出置信区间或 $t$ 统计量，最好还给出逐日序列的离散程度。
#
# **ICIR** $= \bar{\text{IC}} / \sigma_{\text{IC}}$ 是信号层面与信息比率相对应的指标。逐日 IC 无序列相关时，$t \approx \text{ICIR} \times \sqrt{T}$；存在序列相关这一更现实的情形下，应使用经 HAC 调整的 $t$。
#
# 接下来打印的区间是股票因子文献对多年、按日再平衡的横截面研究中常见量级的归纳。它们只是上述标准误计算的出发点，不能单独作为解释。区间统一在参数表中声明，使下方代码与正文采用相同的判据。

# %% tags=["results"]
IC_BANDS = (
    (
        0.02,
        "at or below the daily-IC noise floor on multi-year samples; the SE alone often spans it",
    ),
    (0.04, "detectable on 5-to-10-year samples at the dispersions seen in published studies"),
    (
        0.06,
        "comparable to documented equity-factor effects such as momentum or short-term reversal",
    ),
    (
        0.10,
        "above most factor-zoo benchmarks; the question is whether it survives expanding-window evaluation",
    ),
    (
        float("inf"),
        "outside the published academic range; the prior is leakage or label corruption until ruled out",
    ),
)


def ic_band(ic: float) -> str:
    # 中文说明
    # 返回绝对平均 IC 所在的文献参考区间。
    """Return the literature band an absolute mean IC falls into."""
    for upper, description in IC_BANDS:
        if abs(ic) < upper:
            return description
    return IC_BANDS[-1][1]


# 显示文字：|平均 IC| 的参考区间（股票因子文献）：
print("Reference bands for |mean IC| (equity-factor literature):")
lower = 0.0
for upper, description in IC_BANDS:
    edge = "and above" if upper == float("inf") else f"to {upper:.2f}"
    print(f"  {lower:.2f} {edge:<12} {description}")
    lower = upper

# 显示文字：此因子的 21 天平均 IC：`{result.ic.get('21D', float('nan')):.4f}`
print(f"\nThis factor's 21-day mean IC: {result.ic.get('21D', float('nan')):.4f}")
# 显示文字：所在区间：`{ic_band(result.ic.get('21D', float('nan')))}`
print(f"  falls in: {ic_band(result.ic.get('21D', float('nan')))}")

# %% [markdown]
# 图上以低不透明度绘制原始逐日 IC，再叠加两条滚动均线。在这一样本量下，原始值挤成一整片，仅看它读不出结构。更能指导判断的是平滑水平是否偏离零；两个长度不同的窗口用于检查较短窗口下看似存在的漂移，取更长期平均后是否依然存在。

# %%
fig = make_subplots(
    rows=1, cols=2, subplot_titles=["Daily IC, 21-day horizon", "Distribution of daily IC"]
)

# 获取 21D IC 序列
ic_21d = result.ic_series.get("21D", [])
if ic_21d:
    # 原始序列仅作背景：5,000 个相互重叠的逐日值画出来是一整条色带。
    fig.add_trace(
        go.Scatter(
            y=ic_21d,
            mode="lines",
            name="Daily IC",
            line=dict(color=COLORS["neutral"], width=0.4),
            opacity=0.25,
        ),
        row=1,
        col=1,
    )

    ic_series = pl.Series(ic_21d)
    for window, color, width in ((63, COLORS["amber"], 1.5), (252, COLORS["blue"], 2.0)):
        fig.add_trace(
            go.Scatter(
                y=ic_series.rolling_mean(window_size=window).to_list(),
                mode="lines",
                name=f"{window}-day mean",
                line=dict(color=color, width=width),
            ),
            row=1,
            col=1,
        )

    fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"], row=1, col=1)

    # 分布
    fig.add_trace(
        go.Histogram(x=ic_21d, nbinsx=30, name="IC Distribution", marker_color=COLORS["blue"]),
        row=1,
        col=2,
    )

    mean_ic = np.mean(ic_21d)
    fig.add_vline(x=mean_ic, line_dash="dash", line_color=COLORS["negative"], row=1, col=2)

# 显示文字：交易日（按时间先后排列的索引）
fig.update_xaxes(title_text="Trading day (index, chronological)", row=1, col=1)
# 显示文字：IC（Spearman）
fig.update_yaxes(title_text="IC (Spearman)", row=1, col=1)
fig.update_xaxes(title_text="IC", row=1, col=2)
fig.update_yaxes(title_text="Count", row=1, col=2)
# 显示文字：动量因子的逐日横截面 IC
fig.update_layout(
    height=350, showlegend=True, title_text="Daily cross-sectional IC of the momentum factor"
)
# 显示文字：两幅子图。左侧以约五千个按时间排列的交易日为横轴，绘出逐日横截面 IC。浅灰色的原始序列在约负 0.9 到正 0.9 间形成一条看不出趋势的色带。叠加的两条均线中，较短的琥珀色曲线通常在零上下约 0.2 个相关系数单位内波动；较长的藏青色曲线更平，波动范围约为前者的一半。两者在样本中都没有持续停留在某个偏离零的水平。右图是相同逐日值的直方图：以零为中心，呈宽而近似对称的钟形，延伸到约正负 0.8，表示均值的红色虚线几乎与零刻度重合。
show_plotly_with_alt(
    fig,
    alt=(
        "Two panels. The left panel plots the daily cross-sectional IC against a "
        "chronological index of roughly five thousand trading days. The raw series is a "
        "faint grey band filling the range from about minus 0.9 to plus 0.9 with no "
        "visible trend, and two rolling means are drawn over it. The shorter amber mean "
        "swings within roughly a fifth of a correlation unit either side of zero; the "
        "longer navy mean is flatter still and stays inside about half that. Neither "
        "settles at a level away from zero anywhere in the sample. The right panel is a "
        "histogram of the same "
        "daily values: a broad, roughly symmetric bell centred on zero and running out to "
        "about plus and minus 0.8, with a dashed red line marking the mean sitting "
        "essentially on the zero gridline."
    ),
)

# %% [markdown]
# <a id="publication-figure-artifact"></a>
#
# ### 供出版图使用的数据文件
#
# 书中的 IC 时间序列图读取紧凑的 NumPy 数据文件，调整图形格式时无需重新加载 ETF 面板或重算逐日横截面 IC。

# %% [markdown]
# 下方成对的数据按原生时间戳排序，不按转换后的字符串排序。只有补零的 ISO 日期文本才能保证字典序就是时间顺序；换用其他显示格式可能悄悄弄乱序列。

# %%
ic_pairs: list[tuple[object, float]] = []
for date_df in eval_df.partition_by("timestamp"):
    if len(date_df) < 20:
        continue
    corr, _ = spearmanr(date_df["factor"].to_numpy(), date_df["fwd_21d"].to_numpy())
    if not np.isnan(corr):
        ic_pairs.append((date_df["timestamp"][0], float(corr)))

ic_pairs.sort(key=lambda t: t[0])
ic_dates_for_figure = [str(ts) for ts, _ in ic_pairs]
ic_values_arr = np.array([v for _, v in ic_pairs])

rolling_window = 63
rolling_ic_for_figure = np.full_like(ic_values_arr, np.nan)
for i in range(rolling_window, len(ic_values_arr)):
    rolling_ic_for_figure[i] = np.mean(ic_values_arr[i - rolling_window : i])

min_train = int(len(ic_dates_for_figure) * 0.3)
test_size = 252
fold_boundaries_for_figure = ic_dates_for_figure[min_train::test_size]

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
figure_7_3_artifact = OUTPUT_DIR / "figure_7_3_ic_time_series_with_folds.npz"
np.savez(
    figure_7_3_artifact,
    ic_dates=np.array(ic_dates_for_figure),
    ic_values=ic_values_arr,
    rolling_ic=rolling_ic_for_figure,
    fold_boundaries=np.array(fold_boundaries_for_figure),
)
# 显示文字：已写入出版图数据文件：`{figure_7_3_artifact}`
print(f"Wrote publication figure artifact: {figure_7_3_artifact}")

# %% [markdown]
# <a id="quantile-analysis"></a>
#
# ## 分位数组分析
#
# 按信号分位数组考察收益，以评估**单调性**（信号更高是否对应更高收益）和**收益差**（最高与最低分位数组之间的收益率相差多少）。

# %%
# 各分位数组收益率
# 显示文字：=== 按分位数组计算的平均收益 ===
print("\n=== Mean Returns by Quantile ===\n")

for period in PERIODS:
    period_key = f"{period}D"
    quantile_rets = result.quantile_returns.get(period_key, {})

    if quantile_rets:
        # 显示文字：`{period_key}` 前瞻收益率：
        print(f"{period_key} Forward Returns:")
        for quantile in sorted(quantile_rets.keys()):
            ret = quantile_rets[quantile]
            bar = "█" * int(abs(ret) * 500)  # 简单文本条形图
            sign = "+" if ret >= 0 else ""
            print(f"  Q{quantile}: {sign}{ret:.4%} {bar}")
        print()

# %%
# 绘制各分位数组收益率
fig = make_subplots(
    rows=1,
    cols=len(PERIODS),
    subplot_titles=[f"{p}D Forward Returns" for p in PERIODS],
    horizontal_spacing=0.12,
)

for i, period in enumerate(PERIODS, 1):
    period_key = f"{period}D"
    period_returns = result.quantile_returns.get(period_key, {})

    if period_returns:
        quantiles = [f"Q{q}" for q in sorted(period_returns.keys())]
        returns = [period_returns[q] for q in sorted(period_returns.keys())]

        fig.add_trace(
            go.Bar(
                x=quantiles,
                y=returns,
                name=period_key,
                showlegend=False,
                marker_color=[COLORS["amber"] if v < 0 else COLORS["blue"] for v in returns],
            ),
            row=1,
            col=i,
        )

for i in range(1, len(PERIODS) + 1):
    # 显示文字：分位数组
    fig.update_xaxes(title_text="Quantile", row=1, col=i)
    fig.update_yaxes(tickformat=".2%", row=1, col=i)
# 只在第一幅子图标注共用的纵轴标题，避免挤到相邻子图的柱上；各子图仍按各自期限保留独立的数值刻度。
# 显示文字：平均前瞻收益率
fig.update_yaxes(title_text="Mean forward return", row=1, col=1)
# 显示文字：三个期限内按信号分位数组计算的平均前瞻收益率
fig.update_layout(title="Mean forward return by signal quantile, three horizons", height=350)
# 显示文字：三幅柱状图分别对应一个前瞻收益期限，展示五组信号从 Q1 到 Q5 的平均前瞻收益。所有子图中的每根柱都为正，说明样本期间五个分位数组都有正收益。但顺序与信号排名不同：一天期中 Q1 最高、Q4 最低；五天期从 Q1 到 Q4 递减，到 Q5 略升；二十一天期中五根柱几乎持平，Q5 最低。各子图纵轴刻度不同，可以比较同图各组的柱高，不宜跨图直接比较。
show_plotly_with_alt(
    fig,
    alt=(
        "Three bar panels, one per forward-return horizon, each showing the mean forward "
        "return of the five signal quantiles from Q1 to Q5. Every bar in every panel is "
        "positive, so all five quantiles earned money over the sample. The ordering does "
        "not follow the signal: in the one-day panel Q1 is the tallest bar and Q4 the "
        "shortest; in the five-day panel the bars fall from Q1 to Q4 and tick up at Q5; in "
        "the twenty-one-day panel the five bars are nearly level with Q5 the lowest. "
        "Each panel carries its own vertical scale, so the heights are comparable within a "
        "panel and not across panels."
    ),
)

# %% [markdown]
# 三个期限都没有出现收益随分位数组升高而递增的情况，最短期限甚至向下排列，信号最低组的收益最高。若按直觉做多高分组、做空低分组，恰好会做空表现较好的那一侧。下面用收益差和单调性将其量化，应先看正负号。

# %%
# 收益差与单调性分析
spread_rows = []
for period in PERIODS:
    period_key = f"{period}D"
    spread = result.spread.get(period_key, float("nan"))
    t_stat = result.spread_t_stat.get(period_key, float("nan"))
    mono = result.monotonicity.get(period_key, float("nan"))
    spread_rows.append(
        {
            "horizon": period_key,
            "spread_pct": round(spread * 100, 4),
            "t_stat": round(t_stat, 2),
            "monotonicity_rho": round(mono, 3),
        }
    )

spread_summary = pl.DataFrame(spread_rows)
spread_summary

# %% [markdown]
# <a id="monotonicity-interpretation"></a>
#
# ### 如何解读单调性
#
# `analyze_signal` 报告的单调性是**分位数组名次与各组平均收益率之间的 Spearman 秩相关**，取值从 $-1$ 到 $+1$。$+1$ 表示组收益严格随名次递增，$-1$ 表示严格递减，$0$ 表示不存在秩相关。它是相关系数，不是百分比，下文按相关系数报告。
#
# 下方按验证折计算的另一个统计量定义不同。它是*相邻分位数组中收益往上走的步数占全部步数的比例*，取值从 $0$ 到 $1$。两个统计量用不同方式回答同一个问题，但尺度不同；两者同时出现时使用不同名称。
#
# 下面的区间按绝对值评定排序的**强度**。正负号应另看，而且在这里更重要：排序很强但指向相反代表信号反向，不是信号微弱，两者对应的处理正好相反。区间在参数表统一声明，代码据以评判的标准与正文一致。

# %% tags=["results"]
MONOTONICITY_BANDS = (
    (0.60, "weak ordering; consider a non-linear model"),
    (0.80, "moderate ordering; may work as a long-short book"),
    (1.01, "strong, consistent ordering"),
)


def monotonicity_band(value: float) -> str:
    # 中文说明
    # 根据单调性相关系数 rho 的绝对值返回约定的强度区间。
    """Return the strength convention the magnitude of a monotonicity rho falls into."""
    for upper, description in MONOTONICITY_BANDS:
        if abs(value) < upper:
            return description
    return MONOTONICITY_BANDS[-1][1]


lower = 0.0
# 显示文字：|rho| 参考区间（表示排序强度，正负号单独解读）：
print("Reference bands for |rho| (ordering strength; the sign is read separately):")
for upper, description in MONOTONICITY_BANDS:
    print(f"  {lower:.2f} to {min(upper, 1.0):.2f}  {description}")
    lower = upper

print()
for period in PERIODS:
    mono = result.monotonicity.get(f"{period}D", float("nan"))
    direction = "as signalled" if mono > 0 else "inverted" if mono < 0 else "flat"
    print(f"  {period}D: {mono:+.2f}  {direction}, {monotonicity_band(mono)}")

# %% [markdown]
# <a id="horizon-comparison"></a>
#
# ## 持有期限比较
#
# 比较各前瞻收益期限的 IC，以确定最适合该信号的持有期。

# %%
fig = make_subplots(rows=1, cols=2, subplot_titles=["Mean IC by horizon", "ICIR by horizon"])

horizons = list(PERIODS)
ics = [result.ic.get(f"{h}D", float("nan")) for h in horizons]
icirs = [result.ic_ir.get(f"{h}D", float("nan")) for h in horizons]

# IC 图（对色觉差异友好的蓝色和琥珀色）
fig.add_trace(
    go.Bar(
        x=[f"{h}D" for h in horizons],
        y=ics,
        name="Mean IC",
        marker_color=[COLORS["blue"] if v > 0 else COLORS["amber"] for v in ics],
    ),
    row=1,
    col=1,
)

# ICIR 图
icir_colors = [
    COLORS["blue"] if v > 0.5 else COLORS["slate"] if v > 0 else COLORS["amber"] for v in icirs
]
fig.add_trace(
    go.Bar(x=[f"{h}D" for h in horizons], y=icirs, name="ICIR", marker_color=icir_colors),
    row=1,
    col=2,
)

fig.add_hline(y=0.5, line_dash="dash", line_color=COLORS["neutral"], row=1, col=2)

# 显示文字：期限
fig.update_xaxes(title_text="Horizon", row=1, col=1)
# 显示文字：平均 IC
fig.update_yaxes(title_text="Mean IC", row=1, col=1)
fig.update_xaxes(title_text="Horizon", row=1, col=2)
fig.update_yaxes(title_text="ICIR", row=1, col=2)
# 显示文字：三个评估期限的平均 IC 与 ICIR
fig.update_layout(
    height=350, showlegend=False, title_text="Mean IC and ICIR across the three evaluated horizons"
)
# 显示文字：两幅柱状图共用三个期限：一天、五天和二十一天。左图绘制平均 IC，一天和五天的琥珀色柱向零下伸展，五天的更长；二十一天的藏青色柱略高于零。纵轴全幅还不到 0.01 个相关系数单位。右图绘制 ICIR，顶部有一条参考虚线，三根柱都贴近零，像基线上的一条平线，远未接近参考线。
show_plotly_with_alt(
    fig,
    alt=(
        "Two bar panels over the same three horizons, one day, five days and twenty-one "
        "days. The left panel plots mean IC: the one-day and five-day bars hang below "
        "zero in amber, the five-day the longer of the two, and the twenty-one-day bar "
        "rises just above zero in navy. The whole vertical range spans less than one "
        "hundredth of a correlation unit. The right panel plots ICIR on an axis whose top "
        "is a dashed reference line; all three bars are so close to zero that they read as "
        "a flat line along the baseline, nowhere near that reference."
    ),
)

# %% [markdown]
# 两幅子图应一起读。左侧的柱随期限改变符号，容易让人联想到“短期反转让位于动量”。然而右图表明左图的所有变化都还在噪声范围内：ICIR 几乎为零，意味着逐日 IC 的标准差比均值高出多个数量级。在这样的量级下，符号变化不构成研究发现。

# %% [markdown]
# <a id="overlapping-returns-warning"></a>
#
# ### 注意收益窗口重叠
#
# 跨期限比较 IC 时，应留意**较长期限的前瞻收益率存在窗口重叠**，这会使 IC 序列产生自相关。
#
# 例如相邻两个交易日的 21 天前瞻收益率有 20 天重叠。这意味着：
#
# 1. 较长期限下的 **IC 序列存在自相关**。
# 2. 如果不作 HAC 调整，会**低估标准误**。
# 3. **跨期限比较 IC 要谨慎**：长期限下 IC 较高可能反映重叠，而非更强的预测能力。
#
# **实践做法**：使用经 HAC 调整的 t 统计量（如 `analyze_signal` 所提供的），对随持有期限单调上升的 IC 保持审慎。

# %% [markdown]
# <a id="ic-decay-analysis"></a>
#
# ### IC 衰减分析
#
# IC 衰减有助于判断最合适的再平衡频率。若信号的 IC 一周内就减半，便不应持有一个月。这里在更细的期限网格上计算 IC，估计其有效寿命。
#
# 下图只为峰值*之后*首次降至半峰值的交点画标记。如果从最短期限开始寻找，那么曲线在上行时会把标记放在第一个网格点，实际上与衰减恰好相反，却容易让读者读成衰减。当网格内没有回落，例如峰值就出现在最长期限时，则不画任何标记。

# %%
# 对更细的期限网格计算 IC（一次调用，批量处理所有期限）
decay_horizons = DECAY_HORIZONS

decay_result = analyze_signal(
    factor_df,
    prices_df,
    periods=decay_horizons,
    quantiles=3,
    ic_method="spearman",
    date_col="timestamp",
    asset_col="symbol",
)
decay_ics = [decay_result.ic.get(f"{h}D", float("nan")) for h in decay_horizons]

# %%
# 绘制 IC 衰减曲线
fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=decay_horizons,
        y=decay_ics,
        mode="lines+markers",
        name="Mean IC",
        line=dict(width=2),
    )
)
fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"])

# 从峰值之后开始寻找交点，见图前的说明。
peak_idx = int(np.argmax(decay_ics))
peak_ic = decay_ics[peak_idx]
half_ic = peak_ic / 2
crossing = None
if peak_ic > 0:
    for i in range(peak_idx + 1, len(decay_ics)):
        if decay_ics[i] < half_ic:
            crossing = decay_horizons[i]
            break
if crossing is not None:
    fig.add_vline(
        x=crossing,
        line_dash="dot",
        line_color=COLORS["negative"],
        annotation_text=f"IC below half its peak by day {crossing}",
    )

# 显示文字：平均 IC 与前瞻收益期限的关系
# 显示文字：前瞻收益期限（天）
# 显示文字：平均 IC（Spearman）
fig.update_layout(
    title="Mean IC against forward-return horizon",
    xaxis_title="Forward return horizon (days)",
    yaxis_title="Mean IC (Spearman)",
    height=350,
)
# 显示文字：折线带有标记点，横轴为从一天至四十二天的前瞻收益期限，纵轴为平均 IC，全部纵轴范围不足 0.01 个相关系数单位。最短期限为负，约五天时最低，在十至十五天之间向上穿过零值虚线，二十一天处略有回落，最后在四十二天达到最高点。没有观察到达峰后衰减；直到网格终点曲线仍在上升。
show_plotly_with_alt(
    fig,
    alt=(
        "A line with markers showing mean IC against forward-return horizon over a grid "
        "running from one to forty-two days. The whole vertical range spans less than "
        "one hundredth of a correlation unit. The line starts negative at the shortest "
        "horizons, reaches its lowest point around five days, climbs through the dashed "
        "zero line between ten and fifteen days, dips slightly at twenty-one and ends at "
        "its highest point at forty-two days. There is no peak followed by decay: the "
        "profile is still rising where the grid stops."
    ),
)

# %% [markdown]
# **解读**：期限与 IC 曲线是选择再平衡频率的工具。若信号衰减清楚，可在 IC 峰值附近再平衡，在效力消失前停止持有。这里的因子*没有*表现出这种衰减。上面打印的各期限 IC 距零均只有千分之几，没有一个在统计上显著区别于零；曲线在最长期限仍上升，未从峰值回落。只有峰值*之后*存在交点才画半峰值标记，本图没有可标之处。若在最短期限画标记，就等于把衰减方向倒读了。在这个证券池中，该因子没有显示出可利用的横截面期限结构。

# %% [markdown]
# <a id="turnover-analysis"></a>
#
# ## 换手率分析
#
# 高换手率会通过交易成本侵蚀收益。即使信号的 IC 很高，如果换手率过高，扣除交易成本后也可能无利可图。

# %%
# 换手率指标
# 显示文字：=== 换手率分析 ===
print("\n=== Turnover Analysis ===\n")

if result.turnover:
    # 显示文字：各期限的平均换手率：
    print("Mean Turnover by Period:")
    for period_key, turnover in result.turnover.items():
        print(f"  {period_key}: {turnover:.1%}")
else:
    # 显示文字：换手率：未计算
    print("Turnover: Not computed")

if result.autocorrelation:
    # 显示文字：信号自相关（滞后 1–5 期）：`{[f'{ac:.3f}' for ac in result.autocorrelation[:5]]}`
    print(
        f"\nSignal Autocorrelation (lag 1-5): {[f'{ac:.3f}' for ac in result.autocorrelation[:5]]}"
    )
else:
    # 显示文字：自相关：未计算
    print("\nAutocorrelation: Not computed")

if result.half_life:
    # 显示文字：信号半衰期：`{result.half_life:.1f}` 期
    print(f"\nSignal Half-Life: {result.half_life:.1f} periods")

    # 解读
    if result.half_life < 5:
        # 显示文字：解读：衰减快，需要频繁再平衡
        print("  Interpretation: Fast decay - requires frequent rebalancing")
    elif result.half_life < 20:
        # 显示文字：解读：衰减适中，适合按周再平衡
        print("  Interpretation: Moderate decay - weekly rebalancing appropriate")
    else:
        # 显示文字：解读：衰减慢，按月再平衡即可
        print("  Interpretation: Slow decay - monthly rebalancing sufficient")

# %% [markdown]
# <a id="turnover-and-costs"></a>
#
# ### 换手率与成本
#
# 一种简单的成本调整 IC（Grinold 近似）为：
#
# $$IC_{net} \approx IC - \frac{c \times \text{turnover}}{E[r]}$$
#
# 其中 $c$ 为往返交易成本，$E[r]$ 为预期收益率。对多数股票策略，整个组合每月换手一次以上，就会明显侵蚀阿尔法收益。

# %% [markdown]
# <a id="break-even-cost-analysis"></a>
#
# ### 盈亏平衡成本分析
#
# 可行性检查要问的是：**这个信号能否承担交易成本？**
#
# 将预期收益差（最高分位组减最低分位组的收益）与实现它的成本比较。如果往返成本超过预期优势，在给定的再平衡频率下该信号就不可交易。

# %%
# 盈亏平衡成本分析
# 显示文字：=== 盈亏平衡成本分析 ===
print("\n=== Break-Even Cost Analysis ===\n")

# 获取 21 天收益差和换手率
spread_21d = result.spread.get("21D", float("nan"))
turnover_21d = result.turnover.get("21D", 0.5) if result.turnover else 0.5  # 默认为 50%

# 定义交易成本假设（对美国股票采取保守估计）。这些设置应当与实际交易方案的成本模型一致。
COST_ASSUMPTIONS = {
    "spread_bps": 10,  # 以基点表示的半价差
    "commission_bps": 5,  # 单边佣金
    "market_impact_bps": 10,  # 预期市场冲击
}

round_trip_cost = (
    2 * COST_ASSUMPTIONS["spread_bps"]
    + 2 * COST_ASSUMPTIONS["commission_bps"]
    + 2 * COST_ASSUMPTIONS["market_impact_bps"]
) / 10000  # 转换成小数

# 显示文字：成本假设（每条交易腿）：
print("Cost Assumptions (per leg):")
# 显示文字：买卖价差：`{COST_ASSUMPTIONS['spread_bps']}` 基点
print(f"  Spread:        {COST_ASSUMPTIONS['spread_bps']} bps")
# 显示文字：佣金：`{COST_ASSUMPTIONS['commission_bps']}` 基点
print(f"  Commission:    {COST_ASSUMPTIONS['commission_bps']} bps")
# 显示文字：市场冲击：`{COST_ASSUMPTIONS['market_impact_bps']}` 基点
print(f"  Market impact: {COST_ASSUMPTIONS['market_impact_bps']} bps")
# 显示文字：往返：`{round_trip_cost * 10000:.0f}` 基点（`{round_trip_cost:.2%}`）
print(f"  Round-trip:    {round_trip_cost * 10000:.0f} bps ({round_trip_cost:.2%})")

# %%
# 计算扣除成本后的收益差
expected_turnover_per_period = turnover_21d * 2  # 计入多空两条腿
cost_drag = round_trip_cost * expected_turnover_per_period

cost_adjusted_spread = spread_21d - cost_drag

# 显示文字：21D 信号分析：
print("\n21D Signal Analysis:")
# 显示文字：原始收益差：`{spread_21d:.2%}`
print(f"  Raw spread:            {spread_21d:.2%}")
# 显示文字：预期换手率：`{expected_turnover_per_period:.0%}`
print(f"  Expected turnover:     {expected_turnover_per_period:.0%}")
# 显示文字：每期成本拖累：`{cost_drag:.2%}`
print(f"  Cost drag per period:  {cost_drag:.2%}")
# 显示文字：扣费后收益差：`{cost_adjusted_spread:.2%}`
print(f"  Cost-adjusted spread:  {cost_adjusted_spread:.2%}")

# 计算盈亏平衡点
if spread_21d > 0:
    break_even_cost = spread_21d / expected_turnover_per_period
    # 显示文字：盈亏平衡成本：`{break_even_cost * 10000:.0f}` 基点
    print(f"  Break-even cost:       {break_even_cost * 10000:.0f} bps")

    if cost_adjusted_spread > 0:
        # 显示文字：[PASS] 在所设成本下，信号仍有正收益
        print("\n[PASS] Signal survives cost assumptions")
    else:
        # 显示文字：[WARNING] 在当前换手率和假设成本下，信号无法覆盖成本
        print("\n[WARNING] Signal does not survive cost assumptions at this turnover")
        # 显示文字：可考虑延长持有期、降低换手率或减小仓位
        print("   Consider: longer horizon, lower turnover, or reduced position sizing")
else:
    # 显示文字：[WARNING] 收益差为负，信号方向可能反了
    print("\n[WARNING] Negative spread - signal direction may be inverted")

# %% [markdown]
# <a id="feasibility-guidelines"></a>
#
# ### 可行性检查指引
#
# 正文*初步可行性检查*一节提出三项检验：
#
# 1. **换手率代理量**：衡量排名前 k 的集合中资产进入和退出的比例（见上文）。
# 2. **盈亏平衡成本检查**：将收益差与保守的成本估计比较。
# 3. **容量警示**：按流动性分组，分别重新计算 IC（留待第 8 章）。
#
# **注意**：流动性分组分析需要实际的市场微观结构数据（平均成交量、买卖价差）；这里的示例特征不具备这些信息。第 8 章将使用真实案例研究数据演示这项检查。

# %% [markdown]
# <a id="fold-aware-evaluation"></a>
#
# ## 按验证折评估
#
# **重要**：上面的 IC 将所有日期汇为一个统计量，但实际交易策略应通过滚动向前验证在**样本外**数据上评估。本节演示按折计算 IC。
#
# <a id="why-folds-matter"></a>
#
# ### 为什么要分折
#
# 全局 IC 可能误导，原因如下：
# 1. **依赖市场状态**：某些时期 IC 较高，其他时期可能为零。
# 2. **前视污染**：用全量数据调参会泄漏未来信息。
# 3. **检测过拟合**：各折的 IC 一致，提示信号较稳健。
#
# 正文强调应**逐折**计算 IC，报告折级统计量的分布，不能只报告总体均值。

# %% [markdown]
# 下方使用扩展窗口切分：用分界点之前的全部数据训练，随后一段作为测试期。


# %%
def create_walk_forward_splits(
    dates: list, n_splits: int = 5, min_train_pct: float = 0.2, test_periods: int = 63
) -> list[tuple[list, list]]:
    # 中文说明
    # 生成滚动向前交叉验证的数据切分。
    #
    # 参数：
    #     dates：已排序并去重的日期。
    #     n_splits：测试折数。
    #     min_train_pct：最少训练数据占总量的比例。
    #     test_periods：每个测试折包含的期数。
    #
    # 返回：
    #     由 (train_dates, test_dates) 元组组成的列表。
    """Create walk-forward cross-validation splits.

    Args:
        dates: Sorted unique dates
        n_splits: Number of test folds
        min_train_pct: Minimum training data as fraction of total
        test_periods: Number of periods per test fold

    Returns:
        List of (train_dates, test_dates) tuples
    """
    n_dates = len(dates)
    min_train = int(n_dates * min_train_pct)

    splits = []
    for i in range(n_splits):
        # 测试窗口
        test_start = min_train + i * test_periods
        test_end = min(test_start + test_periods, n_dates)

        if test_start >= n_dates:
            break

        train_dates = dates[:test_start]
        test_dates = dates[test_start:test_end]

        if len(test_dates) > 0:
            splits.append((train_dates, test_dates))

    return splits


# %%
# 为本例数据创建各个切分
unique_dates = sorted(factor_df["timestamp"].unique().to_list())
n_splits = N_SPLITS
test_periods = 63  # 每折约 3 个月

splits = create_walk_forward_splits(
    unique_dates, n_splits=n_splits, min_train_pct=0.3, test_periods=test_periods
)

# 显示文字：已生成 `{len(splits)}` 个滚动向前切分
print(f"Created {len(splits)} walk-forward splits")
# 显示文字：各折的结构：
print("\nSplit structure:")
for i, (train_dates, test_dates) in enumerate(splits):
    # 显示文字：第 `{i + 1}` 折：训练 `{len(train_dates)}` 天，测试 `{len(test_dates)}` 天
    print(f"  Fold {i + 1}: Train {len(train_dates)} days, Test {len(test_dates)} days")
    # 显示文字：训练：`{train_dates[0]}` 至 `{train_dates[-1]}`
    print(f"           Train: {train_dates[0]} to {train_dates[-1]}")
    # 显示文字：测试：`{test_dates[0]}` 至 `{test_dates[-1]}`
    print(f"           Test:  {test_dates[0]} to {test_dates[-1]}")

# %% [markdown]
# <a id="compute-per-fold-ic"></a>
#
# ### 逐折计算 IC
#
# 每一折都**只用测试期**计算 IC。这样模拟信号在实盘中的表现，因为必须先预测，之后才能看到未来收益。

# %%
# 逐折从 eval_df 取相应日期的数据，前瞻收益已在上面统一算过一次。
fold_results = []
evaluated_dates: list = []  # 收集测试窗口内的每个日期，以便在相同日期上比较 IC

for fold_idx, (train_dates, test_dates) in enumerate(splits):
    test_data = eval_df.filter(pl.col("timestamp").is_in(test_dates))

    if len(test_data) < 100:
        continue

    # 逐日计算横截面 IC，再取平均
    ic_per_date = []
    for date_df in test_data.partition_by("timestamp"):
        if len(date_df) < 10:  # 资产数要足够，相关系数才有意义
            continue
        corr, _ = spearmanr(date_df["factor"].to_numpy(), date_df["fwd_21d"].to_numpy())
        if not np.isnan(corr):
            ic_per_date.append(corr)

    if not ic_per_date:
        continue

    fold_ic = np.mean(ic_per_date)

    # 计算分位数组收益差，以及相邻各组中排序向上的步数占比。这与 analyze_signal 报告的 Spearman rho 不同，见上文“如何解读单调性”。
    test_with_q = test_data.with_columns(
        quantile=pl.col("factor")
        .rank()
        .over("timestamp")
        .qcut(5, labels=[str(i) for i in range(1, 6)])
        .over("timestamp")
    )
    q_rets = test_with_q.group_by("quantile").agg(pl.col("fwd_21d").mean()).sort("quantile")
    q_vals = q_rets["fwd_21d"].to_list()
    fold_spread = q_vals[-1] - q_vals[0] if len(q_vals) >= 2 else float("nan")
    # 单调性：相邻分位数组中顺序符合预期的比例
    if len(q_vals) >= 2:
        diffs = [q_vals[i + 1] - q_vals[i] for i in range(len(q_vals) - 1)]
        fold_step_frac = sum(1 for d in diffs if d > 0) / len(diffs)
    else:
        fold_step_frac = float("nan")

    evaluated_dates.extend(test_dates)
    fold_results.append(
        {
            "fold": fold_idx + 1,
            "test_start": str(test_dates[0]),
            "test_end": str(test_dates[-1]),
            "n_obs": len(test_data),
            "ic": fold_ic,
            "spread": fold_spread,
            "up_step_fraction": fold_step_frac,
        }
    )

# %%
fold_df = pl.DataFrame(fold_results)
# 显示文字：=== 逐折 IC 结果（21D 期限）===
print("\n=== Per-Fold IC Results (21D horizon) ===\n")
print(fold_df)

# %%
# 汇总折级统计量
fold_ic_mean = fold_df["ic"].mean()
fold_ic_std = fold_df["ic"].std()
fold_ic_min = fold_df["ic"].min()
fold_ic_max = fold_df["ic"].max()
pct_positive = (fold_df["ic"] > 0).mean() * 100

# 显示文字：=== 各折汇总 ===
print("\n=== Fold-Level Summary ===")
# 显示文字：IC 均值：`{fold_ic_mean:.4f}`
print(f"Mean IC:       {fold_ic_mean:.4f}")
# 显示文字：IC 标准差：`{fold_ic_std:.4f}`
print(f"Std IC:        {fold_ic_std:.4f}")
# 显示文字：IC 范围：[`{fold_ic_min:.4f}`，`{fold_ic_max:.4f}`]
print(f"IC Range:      [{fold_ic_min:.4f}, {fold_ic_max:.4f}]")
# 显示文字：IC > 0 的折占比：`{pct_positive:.0f}`%
print(f"% Folds > 0:   {pct_positive:.0f}%")
# 显示文字：折级 ICIR：`{fold_ic_mean / fold_ic_std:.3f}`
print(f"Fold ICIR:     {fold_ic_mean / fold_ic_std:.3f}" if fold_ic_std > 0 else "N/A")

# %%
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=["IC by test fold", "Distribution of fold IC"],
    horizontal_spacing=0.15,
)

# 用各测试折的起始日期标注横轴，提供时间背景
fold_labels = [r["test_start"][:7] for r in fold_results]  # YYYY-MM 年月格式

# 色觉友好配色：正值为蓝色，负值为琥珀色
fig.add_trace(
    go.Bar(
        x=fold_labels,
        y=[r["ic"] for r in fold_results],
        marker_color=[COLORS["blue"] if r["ic"] > 0 else COLORS["amber"] for r in fold_results],
        name="Fold IC",
    ),
    row=1,
    col=1,
)

# 添加全局均值线
fig.add_hline(
    y=fold_ic_mean,
    line_dash="dash",
    line_color=COLORS["blue"],
    line_width=1.5,
    annotation_text=f"Mean={fold_ic_mean:.3f}",
    row=1,
    col=1,
)
fig.add_hline(y=0, line_dash="dot", line_color=COLORS["neutral"], row=1, col=1)

# IC 值直方图
fig.add_trace(
    go.Histogram(x=[r["ic"] for r in fold_results], nbinsx=10, marker_color=COLORS["blue"]),
    row=1,
    col=2,
)
fig.add_vline(x=0, line_dash="dot", line_color=COLORS["neutral"], row=1, col=2)
fig.add_vline(x=fold_ic_mean, line_dash="dash", line_color=COLORS["blue"], row=1, col=2)

# 显示文字：测试折起始时间
fig.update_xaxes(title_text="Test Fold Start", row=1, col=1)
# 显示文字：IC（Spearman）
fig.update_yaxes(title_text="IC (Spearman)", row=1, col=1)
fig.update_xaxes(title_text="IC", row=1, col=2)
fig.update_yaxes(title_text="Count", row=1, col=2)

# 显示文字：滚动向前各测试折的样本外 IC
fig.update_layout(
    height=400,
    showlegend=False,
    font=dict(size=12),
    title_text="Out-of-sample IC across the walk-forward test folds",
)
# 显示文字：两幅子图覆盖八个滚动向前测试折，其起始日期从 2012 年初至 2013 年末。左图每折一根柱：七根藏青色柱在零以上，一根琥珀色柱在零以下，负值柱的长度明显短于其余七根。虚线标出明显高于零的各折均值，点线标出零。右图给出这八个值的直方图，由于样本数少而稀疏，多数频数集中在零值略右，另有一根柱远在右侧，与其余柱分开。
show_plotly_with_alt(
    fig,
    alt=(
        "Two panels covering the eight walk-forward test folds, whose start dates run "
        "from early 2012 to late 2013. The left panel is a bar per fold: seven bars stand "
        "above zero in navy and one amber bar hangs below it, the negative fold being much "
        "the shortest of the eight. A dashed line marks the fold mean, well above zero, "
        "and a dotted line marks zero itself. The right panel is a histogram of those "
        "eight values, sparse by construction, with most of the mass just above zero and a "
        "single isolated bar far to the right."
    ),
)

# %% [markdown]
# <a id="interpretation-full-sample-vs-fold-level-ic"></a>
#
# ### 解读：全样本 IC 与折级 IC
#
# 一种直观读法是直接比较全样本 IC 与折级均值，将差异归于聚合方式：各折使用样本外数据，两者的差距似乎就体现了对过于乐观的全样本估计所作的合理折减。
#
# 这种解读只有在两个统计量覆盖**完全相同的日期**时才成立。本例不是这样。全样本 IC 平均了面板中的所有日期；折级均值只平均各测试窗口内的日期。根据前面设定的 `min_train_pct` 和折数，这些窗口其实只覆盖样本靠前的一段连续数百个日期，下方会打印跨度和占比。两个数字描述的是不同的时期，差异不能归因于聚合，也不能据此推断信息泄漏。这里各折 IC 只接触其自身的测试日期，按结构就不会因汇总这些日期而产生泄漏。
#
# 可再算第三个数字：同样的横截面 IC，只在各折实际评估过的日期上计算。这样就能将差距拆成可区分的两部分：
#
# | 比较项 | 能分离的影响 |
# |------------|----------|
# | 折日期 IC 与全样本 IC | **时期**：这个测试窗口是否缺乏代表性？ |
# | 折级均值与折日期 IC | **聚合方式**：先按折再平均是否改变了结果？ |

# %%
# 同口径统计量：使用相同的逐日 Spearman 系数，只保留各测试折涵盖的日期
fold_window = eval_df.filter(pl.col("timestamp").is_in(evaluated_dates))
fold_window_ics = []
for date_df in fold_window.partition_by("timestamp"):
    if len(date_df) < 10:
        continue
    corr, _ = spearmanr(date_df["factor"].to_numpy(), date_df["fwd_21d"].to_numpy())
    if not np.isnan(corr):
        fold_window_ics.append(corr)
fold_window_ic = float(np.mean(fold_window_ics))

full_sample_ic = result.ic.get("21D", float("nan"))
n_all_dates = eval_df["timestamp"].n_unique()
n_fold_dates = len(fold_window_ics)

# 显示文字：=== 同口径 IC 比较（21D）===
print("\n=== Like-for-Like IC Comparison (21D) ===")
# 显示文字：全样本横截面 IC（`{n_all_dates:,}` 个日期）：`{full_sample_ic:>8.4f}`
print(f"Full-sample cross-sectional IC ({n_all_dates:,} dates): {full_sample_ic:>8.4f}")
# 显示文字：相同统计量，仅计算各折日期（`{n_fold_dates:,}` 个日期）：`{fold_window_ic:>8.4f}`
print(f"Same statistic, fold dates only ({n_fold_dates:,} dates): {fold_window_ic:>8.4f}")
# 显示文字：折级 IC 均值（`{n_fold_dates:,}` 个日期）：`{fold_ic_mean:>8.4f}`
print(f"Fold-level mean IC              ({n_fold_dates:,} dates): {fold_ic_mean:>8.4f}")
# 显示文字：--- 分解全样本与折级结果的差距 ---
print("\n--- Decomposition of the full-sample vs fold-level gap ---")
# 显示文字：时期效应（折日期 IC 减去全样本 IC）：`{fold_window_ic - full_sample_ic:>8.4f}`
print(
    f"Period effect      (fold-date IC - full-sample IC): {fold_window_ic - full_sample_ic:>8.4f}"
)
# 显示文字：聚合效应（折级均值减去折日期 IC）：`{fold_ic_mean - fold_window_ic:>8.4f}`
print(f"Aggregation effect (fold mean    - fold-date IC):   {fold_ic_mean - fold_window_ic:>8.4f}")

fold_span = f"{min(evaluated_dates)} to {max(evaluated_dates)}"
coverage_pct = 100 * n_fold_dates / n_all_dates
# 显示文字：各折的评估跨度为 `{fold_span}`，覆盖面板日期的 `{coverage_pct:.0f}`%。
print(f"\nFolds evaluate {fold_span} - {coverage_pct:.0f}% of the panel's dates.")
if abs(fold_window_ic - full_sample_ic) > abs(fold_ic_mean - fold_window_ic):
    # 显示文字：[READ] 差距来自时期效应：这个窗口不能代表一般的窗口。
    print("[READ] The gap is a period effect: this window is not the average window.")
    # 显示文字：这个差异本身既不能说明过拟合，也不能说明发生了信息泄漏。
    print("       It says nothing about overfitting, and nothing about leakage.")
else:
    # 显示文字：[READ] 在相同日期上差距仍然存在，说明存在聚合效应。
    print("[READ] The gap survives on identical dates, so it is an aggregation effect.")

# %% [markdown]
# <a id="within-time-permutation-test"></a>
#
# ### 同期截面内的置换检验
#
# 本章建议用**同期截面内的置换检验**建立零分布：在保留数据结构的前提下打乱特征与标签的对应，再问仅凭随机性有多大概率得到所观察到的 IC。答案是否有意义取决于两个细节。
#
# **零分布必须覆盖与观测统计量完全相同的日期。** 若用面板中的全部日期构建零分布，每次置换都会对约 5,000 个日期的逐日 IC 取一次均值，多次置换所得的均值构成零分布；观测统计量却只对约 500 个日期的逐日 IC 取均值。样本量越大，均值的离散度自然越小，因此这样的零分布会窄约 $\sqrt{5000/500} \approx 3$ 倍，几乎什么信号都能拒绝原假设。这里仅对折日期做置换。
#
# **零分布必须保留时间依赖。** 如果每天独立随机打乱资产，就隐含假设逐日 IC 独立，零分布均值的标准误会按 $\sigma/\sqrt{n_{\text{dates}}}$ 缩小。但这里是逐日采样的 21 天前瞻收益，相邻日期在 21 天中共享 20 天的收益。因此收益率与逐日 IC 都高度自相关，真实标准误大得多。同一日期内独立打乱，可能把标准误低估约一个数量级。
#
# 改用**分块置换**：每 21 个交易日（即标签期限）作为一块，抽取一种资产标识置换，在该块内保持映射不变。一块之内，各资产自身的收益路径仍完整，观测 IC 继承的自相关也会保留在零分布里；不同块之间则独立更改映射。零分布这时回答的是恰当的问题：*考虑到这份数据的持续性，在这个窗口里，纯随机配对有多常能排得这么好？*

# %%
# 分块置换：每 BLOCK_SESSIONS 个交易日重排一次资产标识，仅限测试折日期
rng = np.random.default_rng(SEED)
n_permutations = N_PERMUTATIONS
BLOCK_SESSIONS = 21  # 标签期限：分块长度至少要覆盖重叠区间

perm_df = fold_window.sort(["timestamp", "symbol"])
dates_arr = perm_df["timestamp"].to_numpy()
factors_arr = perm_df["factor"].to_numpy()
returns_arr = perm_df["fwd_21d"].to_numpy()
symbol_codes = perm_df["symbol"].cast(pl.Categorical).to_physical().to_numpy()
n_symbols = int(symbol_codes.max()) + 1
unique_dates_perm = np.unique(dates_arr)

# 按日期分组，每个日期内的记录已按证券代码排序
date_groups = [np.where(dates_arr == d)[0] for d in unique_dates_perm]
date_groups = [idx for idx in date_groups if len(idx) >= 10]

# 重排资产标识不改变秩，因此两侧的秩都可以只预先计算一次
factor_ranks_by_group = [rankdata(factors_arr[idx]) for idx in date_groups]
return_ranks_by_group = [rankdata(returns_arr[idx]) for idx in date_groups]
symbols_by_group = [symbol_codes[idx] for idx in date_groups]

# %%
permuted_ics = []
for _ in range(n_permutations):
    ic_per_date = []
    block_keys = None
    for i, f_ranks in enumerate(factor_ranks_by_group):
        # 只有跨过分块边界时才重新置换
        if i % BLOCK_SESSIONS == 0:
            block_keys = rng.permutation(n_symbols)
        # 块内使用同一组键向量，因此资产到资产的映射在该块内不变
        order = np.argsort(block_keys[symbols_by_group[i]], kind="stable")
        r_ranks = return_ranks_by_group[i][order]
        corr = np.corrcoef(f_ranks, r_ranks)[0, 1]
        if not np.isnan(corr):
            ic_per_date.append(corr)
    if ic_per_date:
        permuted_ics.append(np.mean(ic_per_date))

permuted_ics = np.array(permuted_ics)
# 现在观测统计量与零分布采用相同估计量，也使用相同日期
observed_ic_mean = fold_window_ic

# (r + 1) / (B + 1)：置换检验的 p 值不会严格等于零，因为实际观察到的配对本身就是原假设下可能出现的一种排列。
n_at_least = int(np.sum(permuted_ics >= observed_ic_mean))
p_value_perm = (n_at_least + 1) / (len(permuted_ics) + 1)

# 显示文字：=== 同期截面内的分块置换检验 ===
print("=== Within-Time Block Permutation Test ===\n")
# 显示文字：日期数：`{len(factor_ranks_by_group):,}`（只用测试折窗口，每块 `{BLOCK_SESSIONS}` 个交易日）
print(
    f"Dates: {len(factor_ranks_by_group):,} (fold windows only, block = {BLOCK_SESSIONS} sessions)"
)
# 显示文字：观测平均 IC：`{observed_ic_mean:.4f}`
print(f"Observed mean IC: {observed_ic_mean:.4f}")
# 显示文字：置换零分布：均值 `{permuted_ics.mean():.4f}`，标准差 `{permuted_ics.std():.4f}`
print(f"Permutation null - mean: {permuted_ics.mean():.4f}, std: {permuted_ics.std():.4f}")
# 显示文字：置换检验单侧 p 值：`{p_value_perm:.4f}`
print(f"Permutation p-value (one-sided): {p_value_perm:.4f}")
# 显示文字：置换次数：`{n_permutations}`（可分辨的最小 p 值 = `{1 / (n_permutations + 1):.4f}`）
print(f"Permutations: {n_permutations} (finest resolvable p = {1 / (n_permutations + 1):.4f})")

# %%
# 绘图比较置换分布与观测 IC
fig = go.Figure()
fig.add_trace(
    go.Histogram(
        x=permuted_ics,
        nbinsx=30,
        name="Permuted IC",
        marker_color=COLORS["slate"],
        opacity=0.8,
    )
)
fig.add_vline(
    x=observed_ic_mean,
    line_dash="solid",
    line_color=COLORS["negative"],
    line_width=2,
    annotation_text=f"Observed IC={observed_ic_mean:.4f}",
)
# 显示文字：平均 IC 的分块置换零分布与观测值对照
# 显示文字：平均 IC（分块置换，仅测试折日期）
fig.update_layout(
    title="Block-permutation null for mean IC, against the observed value",
    xaxis_title="Mean IC (block-permuted, fold dates only)",
    yaxis_title="Count",
    height=350,
    showlegend=False,
)
# 显示文字：蓝灰色直方图显示测试折日期上平均 IC 的分块置换零分布。分布呈以零为中心的对称钟形，范围约为正负 0.045。红色垂直实线标出观测平均 IC，明显位于零分布右端以外，没有一个置换值接近它。
show_plotly_with_alt(
    fig,
    alt=(
        "A histogram of the block-permutation null for mean IC over the fold dates, drawn "
        "in slate. It is a symmetric bell centred on zero, running out to roughly plus and "
        "minus 0.045. A solid red vertical line marks the observed mean IC, standing well "
        "clear of the right-hand edge of the null with no permuted value anywhere near it."
    ),
)

# %% [markdown]
# 可以检查分块零分布是否更如实：使用相同日期重跑置换，但把块长设为一个交易日，这就等同于每日独立做截面内重排；再比较两种零分布的宽度。

# %% tags=["results"]
naive_ics = []
for _ in range(n_permutations):
    ic_per_date = []
    for i, f_ranks in enumerate(factor_ranks_by_group):
        keys = rng.permutation(n_symbols)  # 每天赋予一套新的资产映射
        order = np.argsort(keys[symbols_by_group[i]], kind="stable")
        corr = np.corrcoef(f_ranks, return_ranks_by_group[i][order])[0, 1]
        if not np.isnan(corr):
            ic_per_date.append(corr)
    if ic_per_date:
        naive_ics.append(np.mean(ic_per_date))
naive_ics = np.array(naive_ics)

naive_p = (int(np.sum(naive_ics >= observed_ic_mean)) + 1) / (len(naive_ics) + 1)
# 显示文字：=== 零分布宽度：每日独立打乱与分块置换 ===
print("=== Null width: independent within-date shuffle vs block permutation ===\n")
# 显示文字：每日独立打乱：标准差 `{naive_ics.std():.4f}`，单侧 p 值 `{naive_p:.4f}`
print(f"  independent shuffle  std {naive_ics.std():.4f}   one-sided p {naive_p:.4f}")
# 显示文字：每块 `{BLOCK_SESSIONS}` 个交易日：标准差 `{permuted_ics.std():.4f}`，单侧 p 值 `{p_value_perm:.4f}`
print(
    f"  block of {BLOCK_SESSIONS} sessions  std {permuted_ics.std():.4f}   one-sided p {p_value_perm:.4f}"
)
# 显示文字：同一组日期上零分布的宽度之比：`{permuted_ics.std() / naive_ics.std():.1f}` 倍
print(f"\n  ratio of null widths: {permuted_ics.std() / naive_ics.std():.1f}x, on identical dates")

# %% [markdown]
# **解读**：在测试折覆盖的窗口内，观测 IC 超出了所有分块置换结果，所以*在这些折覆盖的年份中*，该因子对 ETF 的排序好于随机。这是检验唯一支持的结论，必须弄清其适用范围。
#
# 对照**信息系数（IC）分析**中的全样本 IC，它与零没有显著差别，HAC 调整的 $t$ 统计量远低于一。这不是对同一个量给出了矛盾的判断，而是两个不同窗口的结果。前面的分解已说明，全样本与折级结果的全部差距都来自时期，聚合项四舍五入后为零。因子在各折覆盖的两年有效，在完整面板上则无所表现。各折说明了那些年份的情况，不能代表信号总体。
#
# 有两点可推广至其他因子：
#
# - **窗口恰好有利于信号很常见，不应视为意外。** 以上 `min_train_pct` 和折数只评估面板靠前部分，最后十年一次也没有评分；分解结果旁边打印了覆盖比例。让大部分样本从未被评估的切分方案，不能支撑针对整个样本的结论。
# - **零分布必须保留与数据相当的依赖程度。** 刚才的比较给出了量化结果：在相同日期上，每天独立重排资产所得零分布，比按标签期限分块窄数倍。这两种零分布在本例都拒绝原假设，且在当前置换次数下两个 p 值都已达到可分辨的下限，所以两者的差别体现在宽度，而非 p 值。当因子 IC 落在边界附近而非远在边界之外时，低估如此多的宽度会直接改变拒绝与否，而大多数候选因子恰恰接近边界。
#
# 其他证据指向相反的方向，分位数组分析已展示了这一点：所有期限的全样本最高减最低五分位组收益差都为**负**，各期限的单调性也都为负；短期尤为明显，排序几乎完美，只是方向相反。最低五分位组的收益超过最高组。在该面板上，ETF 的横截面 21 天动量其实是**反转**信号。单个有利窗口不会推翻这个结论，反倒说明切分方案很容易遮住它。

# %% [markdown]
# <a id="factor-scorecard-output"></a>
#
# ## 输出因子评分卡
#
# 导出供下游使用的结构化摘要，同时包含全局和折级统计量。

# %%
# 使用折级统计量构建因子评分卡
scorecard = {
    "factor_name": "momentum_21d",
    "n_assets": result.n_assets,
    "n_dates": result.n_dates,
    "horizons": {},
}

for period in PERIODS:
    period_key = f"{period}D"
    scorecard["horizons"][period_key] = {
        "ic_mean": round(result.ic.get(period_key, float("nan")), 4),
        "ic_std": round(np.std(result.ic_series.get(period_key, [])), 4)
        if result.ic_series.get(period_key)
        else None,
        "icir": round(result.ic_ir.get(period_key, float("nan")), 3),
        "t_stat": round(result.ic_t_stat.get(period_key, float("nan")), 2),
        "p_value": round(result.ic_p_value.get(period_key, float("nan")), 4),
        "spread": round(result.spread.get(period_key, float("nan")), 4),
        "monotonicity": round(result.monotonicity.get(period_key, float("nan")), 3),
    }

# 加入折级统计量（仅 21D）
if fold_results:
    scorecard["fold_evaluation"] = {
        "n_folds": len(fold_results),
        "ic_mean": round(fold_ic_mean, 4),
        "ic_std": round(fold_ic_std, 4),
        "ic_min": round(fold_ic_min, 4),
        "ic_max": round(fold_ic_max, 4),
        "pct_positive_folds": round(pct_positive, 1),
        "fold_icir": round(fold_ic_mean / fold_ic_std, 3) if fold_ic_std > 0 else None,
    }

if result.turnover:
    scorecard["turnover"] = {k: round(v, 3) for k, v in result.turnover.items()}
if result.half_life:
    scorecard["half_life_periods"] = round(result.half_life, 1)

# 显示评分卡
# 显示文字：=== 因子评分卡 ===
print("\n=== Factor Scorecard ===\n")
print(json.dumps(scorecard, indent=2))

# %% [markdown]
# <a id="binary-label-evaluation"></a>
#
# ## 二元标签评估
#
# 标签为二元时（例如“正收益”与“负收益”），我们用分类指标进行评估，不用 IC。特征在这里充当区分正负样本的**评分**。
#
# **主要指标**：
# - **ROC AUC**：ROC 曲线下面积（不依赖单个分类阈值的排序指标）。
# - **PR AUC**：精确率—召回率曲线下面积（更适合类别不平衡的数据）。
# - **混淆矩阵**：在选定阈值下统计 TP、FP、TN、FN。

# %%
# Positive = return > 0, negative = return <= 0.
binary_df = eval_df.with_columns(
    pl.when(pl.col("fwd_21d") > 0).then(1).otherwise(0).alias("binary_label")
)

# 用因子作为评分（值越高，越倾向预测为正类）
y_true = binary_df["binary_label"].to_numpy()
y_score = binary_df["factor"].to_numpy()

# 处理 NaN；sklearn 支持原生 int32/float64 数据类型。
mask = ~(np.isnan(y_true) | np.isnan(y_score))
y_true = y_true[mask]
y_score = y_score[mask]

# 显示文字：二元评估：`{len(y_true):,}` 个样本
print(f"Binary evaluation: {len(y_true):,} samples")
# 显示文字：类别占比：正类 `{y_true.mean():.1%}`
print(f"Class balance: {y_true.mean():.1%} positive")

# %% [markdown]
# 下面的 ROC 和精确率—召回率曲线通过手写阈值扫描构造，没有调用 sklearn 的曲线辅助函数。代码注释记载了环境原因：项目锁定的依赖版本下，该库的执行路径会失败。手工扫描是确定性的，与库结果的差异远小于绘图分辨率。

# %%
roc_auc = roc_auc_score(y_true, y_score)

# 在 econml 要求锁定的 sklearn 版本下，sklearn 的 _binary_clf_curve 在依赖执行状态的某些运行中，对此数组会抛出 IndexError；具体失败机制尚未查明。
_order = np.argsort(-y_score, kind="mergesort")
# 将整数提升为 int64，防止在 466k 个样本下 np.cumsum 出现 int32 溢出。
_yt_sorted = y_true[_order].astype(np.int64)
_score_sorted = y_score[_order]
_n_pos = int(_yt_sorted.sum())
_n_neg = len(_yt_sorted) - _n_pos
_tps_cum = np.cumsum(_yt_sorted)
_fps_cum = np.cumsum(1 - _yt_sorted)
fpr = np.concatenate([[0.0], _fps_cum / _n_neg])
tpr = np.concatenate([[0.0], _tps_cum / _n_pos])
# 通过同一 _order 索引对齐阈值与 fpr/tpr，无需再排序。与 sklearn 不同，这里不合并并列值；对 466k 个不同或近乎不同的浮点评分，AUC 差异低于 1e-6。
roc_thresholds = np.concatenate([[np.inf], _score_sorted])

# 精确率—召回率：手写扫描略去 sklearn 在末尾添加的 (precision=1, recall=0) 哨兵点。在 466k 个点下，梯形积分计算的 AUC 差异低于 1e-6。
_pred_pos = np.arange(1, len(_yt_sorted) + 1)
precision = _tps_cum / _pred_pos
recall = _tps_cum / _n_pos
pr_auc = auc(recall, precision)

# 显示文字：不依赖单一阈值的指标：
print("\nThreshold-Free Metrics:")
print(f"  ROC AUC: {roc_auc:.3f}")
print(f"  PR AUC:  {pr_auc:.3f}")

# 解读
if roc_auc > 0.55:
    # 显示文字：解读：AUC 高于 0.55，评分能将正样本排在负样本之前
    print("  Interpretation: AUC above 0.55 - score ranks positives above negatives")
elif roc_auc > 0.52:
    # 显示文字：解读：AUC 落在 (0.52, 0.55]，存在较弱的排序信号，此处未评估是否可交易
    print(
        "  Interpretation: AUC in (0.52, 0.55] - small ranking signal; tradeability not evaluated here"
    )
else:
    # 显示文字：解读：AUC 等于或接近 0.5，评分不能区分两类
    print("  Interpretation: AUC at or near 0.5 - score does not separate the two classes")

# %%
fig = make_subplots(rows=1, cols=2, subplot_titles=["ROC curve", "Precision-recall curve"])

# ROC 曲线
fig.add_trace(
    go.Scatter(
        x=fpr,
        y=tpr,
        mode="lines",
        name=f"ROC (AUC={roc_auc:.3f})",
        line=dict(color=COLORS["blue"], width=2),
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=[0, 1],
        y=[0, 1],
        mode="lines",
        name="Random",
        line=dict(dash="dash", color=COLORS["neutral"]),
    ),
    row=1,
    col=1,
)

# PR 曲线
fig.add_trace(
    go.Scatter(
        x=recall,
        y=precision,
        mode="lines",
        name=f"PR (AUC={pr_auc:.3f})",
        line=dict(color=COLORS["blue"], width=2),
    ),
    row=1,
    col=2,
)
baseline_precision = y_true.mean()
fig.add_hline(
    y=baseline_precision,
    line_dash="dash",
    line_color=COLORS["neutral"],
    row=1,
    col=2,
    annotation_text=f"Prevalence={baseline_precision:.1%}",
    annotation_position="bottom right",
)

# 显示文字：假阳性率
fig.update_xaxes(title_text="False Positive Rate", row=1, col=1)
# 显示文字：真阳性率
fig.update_yaxes(title_text="True Positive Rate", row=1, col=1)
# 显示文字：召回率
fig.update_xaxes(title_text="Recall", row=1, col=2)
# 显示文字：精确率
fig.update_yaxes(title_text="Precision", row=1, col=2)

# 显示文字：不依赖单一阈值地区分正负前瞻收益
fig.update_layout(
    height=400,
    showlegend=True,
    font=dict(size=12),
    title_text="Threshold-free separation of positive from negative forward returns",
)
# 显示文字：两幅子图。左图将 ROC 曲线与随机猜测的对角虚线比较，两者几乎难以区分，实线从一个角到另一个角都沿着对角线，图例列出曲线下面积。右图以召回率为横轴、精确率为纵轴：曲线在整个召回率范围内近乎水平，贴着标示基准正例率的虚线，注释注明了该基准比例。两幅子图都没有显示评分能够区分两类。
show_plotly_with_alt(
    fig,
    alt=(
        "Two panels. The left panel plots the ROC curve against the dashed random-guess "
        "diagonal; the two are indistinguishable, the solid curve tracing the diagonal "
        "from corner to corner, and the legend reports its area. The right panel plots "
        "precision against recall: the curve is flat across the whole recall range and "
        "sits on the dashed prevalence line, which the annotation labels with the base "
        "rate. Neither panel shows the score separating the classes."
    ),
)

# %%
# 以中位数为阈值的混淆矩阵
threshold = np.median(y_score)
y_pred = (y_score >= threshold).astype(int)

cm = confusion_matrix(y_true, y_pred)
tn, fp, fn, tp = cm.ravel()

# 显示文字：混淆矩阵（阈值 = 中位数）：
print("\nConfusion Matrix (threshold = median):")
# 显示文字：真阳性：`{tp:,}`
print(f"  True Positives:  {tp:,}")
# 显示文字：假阳性：`{fp:,}`
print(f"  False Positives: {fp:,}")
# 显示文字：真阴性：`{tn:,}`
print(f"  True Negatives:  {tn:,}")
# 显示文字：假阴性：`{fn:,}`
print(f"  False Negatives: {fn:,}")

precision_at_thresh = tp / (tp + fp) if (tp + fp) > 0 else 0
recall_at_thresh = tp / (tp + fn) if (tp + fn) > 0 else 0
f1 = (
    2 * precision_at_thresh * recall_at_thresh / (precision_at_thresh + recall_at_thresh)
    if (precision_at_thresh + recall_at_thresh) > 0
    else 0
)

# 显示文字：当阈值 = `{threshold:.4f}` 时：
print(f"\nAt threshold = {threshold:.4f}:")
# 显示文字：精确率：`{precision_at_thresh:.1%}`
print(f"  Precision: {precision_at_thresh:.1%}")
# 显示文字：召回率：`{recall_at_thresh:.1%}`
print(f"  Recall:    {recall_at_thresh:.1%}")
# 显示文字：F1 分数：`{f1:.3f}`
print(f"  F1 Score:  {f1:.3f}")

# %% [markdown]
# <a id="library-binary-metrics"></a>
#
# ### 库提供的二元分类指标
#
# 精确率与召回率的点估计带有噪声。`ml4t-diagnostic` 提供 `binary_classification_report()`，一次调用即可给出 Wilson 置信区间和统计检验结果。

# %%
# 为库构造 Polars Series（要求取值为 0/1 的整数序列）
signals_pl = pl.Series("signal", y_pred)
labels_pl = pl.Series("label", y_true)

report = binary_classification_report(signals_pl, labels_pl, confidence=0.95)

# 显示文字：=== ml4t-diagnostic 二元分类报告 ===
print("=== ml4t-diagnostic Binary Classification Report ===\n")
# 显示文字：精确率：`{report.precision:.3f}`，置信区间：[`{report.precision_ci[0]:.3f}`，`{report.precision_ci[1]:.3f}`]
print(
    f"Precision:  {report.precision:.3f}  CI: [{report.precision_ci[0]:.3f}, {report.precision_ci[1]:.3f}]"
)
# 显示文字：召回率：`{report.recall:.3f}`，置信区间：[`{report.recall_ci[0]:.3f}`，`{report.recall_ci[1]:.3f}`]
print(
    f"Recall:     {report.recall:.3f}  CI: [{report.recall_ci[0]:.3f}, {report.recall_ci[1]:.3f}]"
)
# 显示文字：F1 分数：`{report.f1_score:.3f}`
print(f"F1 Score:   {report.f1_score:.3f}")
# 显示文字：提升度（lift）：`{report.lift:.2f}` 倍
print(f"Lift:       {report.lift:.2f}x")
print(f"Coverage:   {report.coverage:.1%}")
# 显示文字：二项检验 p 值：`{report.binomial_pvalue:.4f}`
print(f"\nBinomial p-value: {report.binomial_pvalue:.4f}")
# 显示文字：Z 检验（相对于基准正例率）：z=`{report.z_test_stat:.2f}`，p=`{report.z_test_pvalue:.4f}`
print(f"Z-test (vs base rate): z={report.z_test_stat:.2f}, p={report.z_test_pvalue:.4f}")

# %%
# 为指定指标计算 Wilson 得分区间
prec_ci = wilson_score_interval(tp, tp + fp, confidence=0.95)
recall_ci = wilson_score_interval(tp, tp + fn, confidence=0.95)

# 显示文字：Wilson 得分区间（95%）：
print("\nWilson Score Intervals (95%):")
# 显示文字：精确率：[`{prec_ci[0]:.3f}`，`{prec_ci[1]:.3f}`]
print(f"  Precision: [{prec_ci[0]:.3f}, {prec_ci[1]:.3f}]")
# 显示文字：召回率：[`{recall_ci[0]:.3f}`，`{recall_ci[1]:.3f}`]
print(f"  Recall:    [{recall_ci[0]:.3f}, {recall_ci[1]:.3f}]")
# 显示文字：与正态近似置信区间相比，Wilson 区间更准确，
print("\nWilson intervals are more accurate than normal approximation CIs,")
# 显示文字：尤其在比例接近 0 或 1 时。
print("especially when proportions are near 0 or 1.")

# %% [markdown]
# <a id="binary-evaluation-guidelines"></a>
#
# ### 二元评估指引
#
# | 指标 | 衡量内容 | 交易解读 |
# |--------|------------------|------------------------|
# | **ROC AUC** | 排序质量 | 附上置信区间，与无预测能力的对角线比较 |
# | **PR AUC** | 各召回率下的精确率 | 正例罕见时使用 |
# | **精确率** | 预测为正的样本中预测正确的比例 | 关系到交易入场 |
# | **召回率** | 实际正例中被找出的比例 | 关系到错失机会的成本 |
#
# **阈值选择**取决于交易目标：
# - 高精确率、低召回率：交易较少，胜率较高。
# - 高召回率、低精确率：捕捉更多机会，但胜率较低。
# - 最佳阈值取决于成本与容量约束。

# %% [markdown]
# <a id="fold-aware-binary-evaluation"></a>
#
# ### 按验证折做二元评估
#
# 与 IC 一样，应逐折计算 ROC AUC，以评估样本外分类表现。

# %%
# 逐折计算 ROC AUC
fold_auc_results = []

for fold_idx, (train_dates, test_dates) in enumerate(splits):
    # 筛选测试期
    test_binary = binary_df.filter(pl.col("timestamp").is_in(test_dates))

    if len(test_binary) < 50:
        continue

    # 提取数组
    y_true_fold = test_binary["binary_label"].to_numpy()
    y_score_fold = test_binary["factor"].to_numpy()

    # 处理 NaN
    mask = ~(np.isnan(y_true_fold) | np.isnan(y_score_fold))
    y_true_fold = y_true_fold[mask]
    y_score_fold = y_score_fold[mask]

    if len(np.unique(y_true_fold)) < 2:  # 两种类别都必须存在
        continue

    try:
        fold_auc = roc_auc_score(y_true_fold, y_score_fold)
        fold_auc_results.append(
            {
                "fold": fold_idx + 1,
                "n_samples": len(y_true_fold),
                "base_rate": y_true_fold.mean(),
                "roc_auc": fold_auc,
            }
        )
    except ValueError:
        pass  # 若无法计算 ROC 则跳过

if fold_auc_results:
    fold_auc_df = pl.DataFrame(fold_auc_results)
    # 显示文字：逐折 ROC AUC
    print("Per-Fold ROC AUC")
    display(fold_auc_df)

    # 汇总
    auc_mean = np.mean([r["roc_auc"] for r in fold_auc_results])
    auc_std = np.std([r["roc_auc"] for r in fold_auc_results])
    # 显示文字：折级 AUC：`{auc_mean:.3f}` ± `{auc_std:.3f}`
    print(f"Fold-level AUC: {auc_mean:.3f} ± {auc_std:.3f}")
    # 显示文字：全局 AUC：`{roc_auc:.3f}`
    print(f"Global AUC:     {roc_auc:.3f}")

# %% [markdown]
# <a id="summary"></a>
#
# ## 小结
#
# <a id="key-metrics-for-signal-evaluation"></a>
#
# ### 信号评估的主要指标
#
# | 指标 | 衡量内容 | 解读方式 |
# |--------|------------------|----------------|
# | **IC** | 横截面预测能力 | 相对于其自身标准误判断；*解读 IC 的大小*一节列出了文献参考区间 |
# | **ICIR** | 风险调整后的 IC（均值/标准差） | 结合 IC 解读；接近零说明均值埋在逐日波动之内 |
# | **折级 ICIR** | IC 在不同测试折间的稳定性 | 同时核对各折实际覆盖哪些日期 |
# | **收益差** | 最高组减最低组收益 | 先看符号，再比较幅度能否覆盖成本 |
# | **单调性** | 分位数组排名与平均收益率之间的 Spearman rho | 先读符号，再按*如何解读单调性*中列出的区间判断强度 |
# | **换手率** | 信号稳定性 | 与上面算出的盈亏平衡成本对照 |
# | **半衰期** | 信号衰减速度 | 仅在期限曲线确实衰减时解读 |
#
# <a id="fold-aware-evaluation-critical"></a>
#
# ### 按验证折评估（重要）
#
# 始终使用滚动向前验证，**逐折**计算指标：
#
# 1. 建立扩展窗口或滚动窗口的切分。
# 2. 在每个测试折上计算 IC（或 AUC）。
# 3. 报告折级指标的**分布**，而非仅报告合并后的数值。
# 4. 解读全样本与折级结果之差前，**只用各测试折覆盖的日期**重算全样本口径的统计量。本篇的分解显示全部差距皆为时期效应：各折恰好覆盖面板靠前且表现有利的一段，与聚合方式或过拟合无关。基于不同日期计算的两个统计量有差距，并不构成聚合效应或过拟合的证据。
#
# <a id="api-reference"></a>
#
# ### API 参考
#
# ```python
# from ml4t.diagnostic.signal import analyze_signal
#
# result = analyze_signal(
#     factor_df,                # timestamp, symbol, factor
#     prices_df,                # timestamp, symbol, price
#     periods=(1, 5, 21),       # Forward return horizons
#     quantiles=5,              # Number of quantiles
#     ic_method="spearman",     # Rank correlation
# )
#
# # Access results
# result.ic              # Mean IC by period
# result.ic_ir           # ICIR by period
# result.quantile_returns # Returns by quantile
# result.spread          # Top-bottom spread
# result.monotonicity    # Spearman rho of quantile rank vs mean return, in [-1, 1]
# result.turnover        # Signal turnover
# result.summary()       # Human-readable summary
# ```
#
# <!-- ml4t-zh-fence:99f9629bfd5d7923 -->
# **代码注释（中文对照）**
#
# - 第 4 行：时间戳 timestamp、证券代码 symbol、因子值 factor
# - 第 5 行：时间戳 timestamp、证券代码 symbol、价格 price
# - 第 6 行：前瞻收益率期限
# - 第 7 行：分位数组的数量
# - 第 8 行：秩相关系数
# - 第 11 行：读取分析结果
# - 第 12 行：各期限的平均 IC
# - 第 13 行：各期限的 ICIR
# - 第 14 行：各分位数组收益
# - 第 15 行：最高组减最低组的收益差
# - 第 16 行：分位数组名次与平均收益之间的 Spearman rho，范围为 [-1, 1]
# - 第 17 行：信号换手率
# - 第 18 行：供人阅读的摘要
# <!-- /ml4t-zh-fence -->
#
# <a id="next-notebooks"></a>
#
# ### 后续笔记本
#
# - [`06_ic_inference`](06_ic_inference.ipynb)：用 HAC 调整与分块自助抽样对 IC 作统计推断。
# - [`07_multiple_testing`](07_multiple_testing.ipynb)：同时评估多个因子时控制错误发现率（FDR）。
