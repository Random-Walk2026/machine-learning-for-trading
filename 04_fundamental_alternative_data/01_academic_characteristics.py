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
# <a id="chen-pelger-zhu-academic-asset-pricing-dataset"></a>
#
# # Chen–Pelger–Zhu 学术资产定价数据集
#
# **第 4 章：基本面数据与另类数据**
# **Docker 镜像**：`ml4t`
# **对应小节**：第 4.1 节（按历史时点取数的流水线）
#
# <a id="purpose"></a>
#
# ## 目的
#
# 用机器学习进行资产定价的研究往往难以复现，因为底层公司数据通常需要订阅 WRDS 才能获取。Chen、Pelger 和 Zhu（2021）公开了研究面板，消除了这一障碍。面板含五十年美国股票的月度观测，每条记录有 46 项公司特征和随后一个月的收益率，公司名称和 CRSP 标识符均已移除。本笔记本读取并介绍这个面板，测量各项特征与下个月收益率的关联强度。
#
# 这是 `us_firm_characteristics` 案例研究的基准数据集。该案例的所有模型都会沿用这里确定的数据结构、样本划分边界和标准化规则。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本笔记本后，你将能够：
#
# - 加载公开的面板，报告历史上每个月覆盖的股票数量。
# - 从八个经济类别理解 46 项特征，并说明每一类度量的经济量。
# - 通过检查各特征的取值范围，验证数据已经过横截面秩标准化。
# - 逐月计算信息系数，即某项特征与随后一期收益率的秩相关系数，再求整个训练期的均值。
# - 针对相邻月份间的序列相关，对上述均值的显著性检验进行校正，并说明校正幅度。
# - 说明面板内匿名标识符能支持哪些研究，又排除了哪些用法。
#
# <a id="cross-references"></a>
#
# ## 相关内容
#
# - **下游应用**：第 11 章 `case_studies/us_firm_characteristics/05_linear.py`，第 12 章 `06_gbm.py`
# - **相关章节**：第 14 章 `case_studies/us_firm_characteristics/08_latent_factors.py`
# - **综合分析**：`case_studies/us_firm_characteristics/10_model_analysis.py`
#
# <a id="prerequisites"></a>
#
# ## 先修知识
#
# 运行本笔记本前请下载数据集：
# ```bash
# python data/equities/firm_characteristics/download.py
# ```
#
# <a id="data-source"></a>
#
# ## 数据来源
#
# | 项目 | 内容 |
# |-----------|-------|
# | **论文** | 《资产定价中的深度学习》（“Deep Learning in Asset Pricing”，Chen、Pelger、Zhu，2021） |
# | **仓库** | https://github.com/jasonzy121/Deep_Learning_Asset_Pricing |
# | **特征** | 46 项公司特征，每月按横截面秩标准化 |
# | **收益率** | 下个月的超额收益率，保留原始尺度 |
# | **时期** | 1967 年 1 月至 2016 年 12 月 |
# | **标识符** | 数组中的匿名位置，各样本划分独立编号 |
#
# <a id="data-construction-from-paper-section-iiia"></a>
#
# ## 数据是如何构造的（依据论文第 III.A 节）
#
# <a id="stock-universe"></a>
#
# ### 股票池
# - 来源：CRSP 中的全部证券。
# - 只纳入 46 项特征全部可用的股票。
# - 因缺失数据而被这项要求排除的，主要是小市值股票。
# - 在典型月份，发布的面板覆盖约两千只股票。
#
# <a id="46-firm-characteristics"></a>
#
# ### 46 项公司特征
# 特征来源如下：
# 1. Kenneth French 数据图书馆
# 2. Freyberger、Neuhierl 和 Weber（2020）
#
# **类别**（参见论文表 A.II；本笔记本采用以下分组）：
# - **估值**：BEME、E2P、S2P、CF2P、D2P、A2ME、Q
# - **盈利能力**：ROA、ROE、PROF、OP、PM、PCM、NI、RNA
# - **投资**：Investment、NOA、OA、AC、AT、D2A
# - **动量／历史收益**：r2_1、r12_2、r12_7、r36_13、ST_REV、LT_Rev、Rel2High
# - **风险**：Beta、MktBeta、IdioVol、Variance、Resid_Var
# - **流动性／规模**：LME、LTurnover、Spread、SUV
# - **杠杆**：Lev、OL、FC2Y、C、CF、DPI2A
# - **其他**：ATO、CTO、SGA2S
#
# **构造规则**：
# - 年度变量在六月底更新（Fama–French 惯例）。
# - 月度变量在月底更新，供下个月使用。
# - 数据全部来自 CRSP/Compustat 会计数据或 CRSP 历史收益率。
#
# <a id="macroeconomic-companion-series"></a>
#
# ### 配套宏观经济序列
# 论文把公司面板与 178 条宏观时间序列配合使用：124 条来自 FRED-MD（McCracken 和 Ng，2016），46 条是各公司特征自身的横截面中位数，另外 8 条是 Welch 和 Goyal（2007）的股票溢价预测变量。第 14 章的随机贴现因子 GAN 等条件模型将它们用作状态变量。它们与公司面板分开发布；请从论文仓库整理后按 `timestamp` 连接。
#
# <a id="cross-sectional-rank-normalization"></a>
#
# ### 横截面秩标准化
# 依照 Kelly、Pruitt、Su（2019）和 Kozak、Nagel、Santosh（2020），在每个月的所有股票中对每项特征排名，再把秩映射到区间 $\left[-\frac{1}{2}, +\frac{1}{2}\right]$。这带来两个重要结果。第一，无论原来用什么单位，每个特征现在占据相同的取值范围，市净率和换手率等指标可以在相同尺度上进入模型。第二，排名只保留先后次序，原始极端值变成极端名次，不再保留原来的极端数值，从而限制任何一只股票对拟合系数的影响。
#
# <a id="key-concepts"></a>
#
# ## 关键概念
#
# - **信息系数（IC）**：在一个月的股票横截面中，特征与随后一个月实际收益率之间的秩相关。它是衡量单个信号能否正确排列股票的常用指标。
# - **超额收益率**：扣除无风险利率后的收益率。`ret` 列保存的是随后一个月的超额收益率，也是这里所有模型要预测的量。
# - **匿名标识符**：`symbol` 列记录公司在作者发布的数组轴上的位置，用其代替已删除名称的公司。它只能在同一个样本划分内跨月连接同一家公司。
#
# ---

# %%
# 中文说明
# Chen–Pelger–Zhu 学术资产定价数据集：探索用于机器学习基准比较的匿名公司特征。
"""Chen-Pelger-Zhu Academic Asset Pricing Dataset - explore anonymized firm characteristics for ML benchmarking."""

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import polars as pl
from ml4t.diagnostic.metrics import compute_ic_hac_stats, cross_sectional_ic_series

from data import load_firm_characteristics
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, ml4t_diverging, show_plotly_with_alt

# 导入 utils.style 会在整个仓库注册并启用 ML4T 的 Plotly 模板（配色、网格线、字体）。下文的 px/go 图均继承其配色方案。

# %% tags=["parameters"]
# 生产环境的默认值；在持续集成（CI）中由 Papermill 注入覆盖参数
SEED = 42
# 面板的标签只覆盖随后一个月的收益，所以相邻月份的 IC 使用的是互不重叠的收益区间。下面选择 HAC 滞后阶数时会明确这一点。
LABEL_HORIZON_MONTHS = 1
# 当两项特征的相关系数绝对值达到这个水平时，将其列为冗余。这是第 3 节列出特征对的阈值，不是建模决策。降低阈值会让清单变长，不改变任何拟合结果。
REDUNDANCY_THRESHOLD = 0.5

# %%
set_global_seeds(SEED)

# %% [markdown]
# ---
#
# <a id="section-1-what-is-in-the-panel"></a>
#
# ## 第 1 节：面板里有什么
#
# 公开文件中，每只股票在每个月占一行。除 46 项特征外，`ret` 是随后一个月的超额收益率，`split` 是作者分配的训练／验证／测试标签，`symbol` 是匿名整数标识符。

# %%
df = load_firm_characteristics(split="all")

ID_COLS = ["symbol", "timestamp", "ret", "split"]
feature_cols = [c for c in df.columns if c not in ID_COLS]

print(f"Rows: {len(df):,}")
print(f"Characteristics: {len(feature_cols)}")
# 显示文字：不同的匿名标识符数量：`{df['symbol'].n_unique():,}`
print(f"Distinct anonymous identifiers: {df['symbol'].n_unique():,}")

# %% [markdown]
# 作者按日期而非随机划分历史，只有这样才符合时间先后关系：用最早的年份拟合，在中间的年份调参，用最近的年份评估。下面直接从文件读取分界日期，不自行假定，因为笔记本中的每张图都标记了这些边界。

# %%
split_bounds = (
    df.group_by("split")
    .agg(
        pl.col("timestamp").min().alias("start"),
        pl.col("timestamp").max().alias("end"),
        pl.len().alias("n_obs"),
        pl.col("symbol").n_unique().alias("n_stocks"),
    )
    .sort("start")
)
split_bounds

# %% [markdown]
# <a id="what-the-identifier-is-and-how-far-it-reaches"></a>
#
# ### 标识符表示什么，能追踪到哪里
#
# 作者将每个样本划分单独发布为一个数组，数组的第二个轴对应公司。在同一划分内，每家公司的位置始终固定，`download.py` 将这个位置写入 `symbol`。作者没有公布三个数组之间的映射，因此无法确定训练数组和测试数组中位于同一位置的是否为同一家公司。加载器将三套编号按一百万的间隔错开，以防误连。
#
# 可以用数据验证标识符在同一划分内的追踪作用。如果 `symbol` 是行号，每个值就只会出现一次。逐个统计每个标识符在训练集中实际出现过的月份数，就能看出它代表什么。

# %%
months_per_symbol = (
    df.filter(pl.col("split") == "train").group_by("symbol").agg(pl.len().alias("months"))
)
n_train_months = df.filter(pl.col("split") == "train")["timestamp"].n_unique()

# 显示文字：训练期月份数：`{n_train_months}`
print(f"Months in the training split: {n_train_months}")
# 显示文字：训练期标识符数：`{len(months_per_symbol):,}`
print(f"Identifiers in the training split: {len(months_per_symbol):,}")
# 显示文字：每个标识符出现月数的中位数：`{months_per_symbol['months'].median():.0f}`
print(f"Median months per identifier: {months_per_symbol['months'].median():.0f}")
# 显示文字：最长历史：`{months_per_symbol['months'].max()}` 个月
print(f"Longest history: {months_per_symbol['months'].max()} months")
# 显示文字：至少出现满一年（月度观测）的标识符占比：`{(months_per_symbol['months'] >= 12).mean():.1%}`
print(
    f"Share appearing in at least a year of months: {(months_per_symbol['months'] >= 12).mean():.1%}"
)

# %% [markdown]
# <a id="how-wide-is-the-cross-section"></a>
#
# ### 横截面有多宽？
#
# 某月有多少只股票可用，影响该月横截面统计量的可信度；五十年间这一数量变化很大。竖线标出上面读得的两处样本分界。

# %%
monthly_counts = df.group_by("timestamp").len().sort("timestamp")

valid_start = split_bounds.filter(pl.col("split") == "valid")["start"].item()
test_start = split_bounds.filter(pl.col("split") == "test")["start"].item()

fig = px.line(
    monthly_counts.to_pandas(),
    x="timestamp",
    y="len",
    title="Coverage rises through the 1990s, peaks in the mid-2000s, then thins",
    labels={"len": "Stocks in the cross-section", "timestamp": "Month"},
    color_discrete_sequence=[COLORS["blue"]],
)
for boundary, label in [(valid_start, "Validation"), (test_start, "Test")]:
    fig.add_vline(x=boundary, line_dash="dash", line_color=COLORS["neutral"])
    fig.add_annotation(
        x=boundary,
        y=1.0,
        yref="paper",
        yanchor="bottom",
        text=label,
        showarrow=False,
        font=dict(color=COLORS["neutral"]),
    )
# 显示文字：折线图展示 1967 至 2016 年每月横截面的股票数，从约四百只上升，在 2000 年代中期接近峰值两千八百只，期末回落至约一千九百只。两条垂直虚线分别标记验证期与测试期的起点。
show_plotly_with_alt(
    fig,
    "Line chart of the number of stocks in each monthly cross-section from 1967 to 2016, rising from about four hundred to a peak near two thousand eight hundred in the mid-2000s and easing to about nineteen hundred by the end. Two dashed vertical rules mark the validation and test split boundaries.",
)

# %% [markdown]
# ---
#
# <a id="section-2-the-characteristic-taxonomy"></a>
#
# ## 第 2 节：特征分类
#
# 这 46 列并非 46 个独立的想法。它们分成八组，每组从不同角度测量同一种经济量：相对会计价值的便宜程度、盈利能力、资产基础增长速度、近期价格变化、波动大小、交易难易、债务多少，以及将资产转为销售额的效率。了解这些分组，才能读懂第 3 节的相关结构与第 4 节的信息系数。

# %%
CHARACTERISTIC_CATEGORIES = {
    "Valuation": ["BEME", "E2P", "S2P", "CF2P", "D2P", "A2ME", "Q"],
    "Profitability": ["ROA", "ROE", "PROF", "OP", "PM", "PCM", "NI", "RNA"],
    "Investment": ["Investment", "NOA", "OA", "AC", "AT", "D2A"],
    "Momentum": ["r2_1", "r12_2", "r12_7", "r36_13", "ST_REV", "LT_Rev", "Rel2High"],
    "Risk": ["Beta", "MktBeta", "IdioVol", "Variance", "Resid_Var"],
    "Liquidity/Size": ["LME", "LTurnover", "Spread", "SUV"],
    "Leverage": ["Lev", "OL", "FC2Y", "C", "CF", "DPI2A"],
    "Other": ["ATO", "CTO", "SGA2S"],
}

CATEGORY_OF = {
    feature: category
    for category, features in CHARACTERISTIC_CATEGORIES.items()
    for feature in features
}

assert set(CATEGORY_OF) == set(feature_cols), "every characteristic belongs to exactly one group"

for category, features in CHARACTERISTIC_CATEGORIES.items():
    print(f"{category} ({len(features)}): {', '.join(features)}")

# %% [markdown]
# <a id="checking-that-the-ranks-were-applied"></a>
#
# ### 检验数据是否已经过秩变换
#
# 前文所述的标准化方法有一个可以用数据检验的推论：在每个月，每项特征的取值都落在同一个有界区间内。检查时，在整个面板的 46 个特征列中找出所有观测值的总体最小值和总体最大值。检查结果也能确认这些特征没有缺失值。这一点很重要，因为作者只纳入了所有特征均完整的股票。

# %%
lowest = min(df.select(feature_cols).min().row(0))
highest = max(df.select(feature_cols).max().row(0))
# 显示文字：任一特征达到的最低值：`{lowest:.3f}`
print(f"Lowest value reached by any characteristic: {lowest:.3f}")
# 显示文字：任一特征达到的最高值：`{highest:.3f}`
print(f"Highest value reached by any characteristic: {highest:.3f}")
# 显示文字：已检查的特征数：`{len(feature_cols)}`
print(f"Characteristics checked: {len(feature_cols)}")
# 显示文字：这些特征中的缺失值数：`{df.select(feature_cols).null_count().to_numpy().sum()}`
print(f"Missing values among them: {df.select(feature_cols).null_count().to_numpy().sum()}")

# %% [markdown]
# 落在同一范围不代表均匀填满该范围。若大量股票的原始特征并列，秩值就会挤在一起，其他位置留下空档，实际信息量比取值范围看起来要少。并列取决于各原始变量，必须逐项测量，不能单凭变换方法推断。把区间等分成十组，用观测最多组的数量除以最少组的数量，每个特征得到一个比值：等于一表示两组一样满，越大于一表示堆积越明显。

# %%
DECILE_EDGES = np.linspace(-0.5, 0.5, 11)
fill_ratios = {
    feature: (lambda counts: counts.max() / counts.min())(
        np.histogram(df[feature].to_numpy(), bins=DECILE_EDGES)[0]
    )
    for feature in feature_cols
}
least_even = max(fill_ratios, key=fill_ratios.get)
# 显示文字：分布最不均匀的特征：`{least_even}`
print(f"Least evenly filled characteristic: {least_even}")
# 显示文字：最满一组与最空一组的数量之比：`{fill_ratios[least_even]:.4f}`
print(f"Its fullest bin against its emptiest: {fill_ratios[least_even]:.4f}")

# %% [markdown]
# 指标覆盖所有 46 个特征；直方图选其中一个，让读者看清数字所指的“平坦”是什么形状，方便在自己的数据中识别。

# %%
fig = px.histogram(
    df.select("BEME").to_pandas(),
    x="BEME",
    nbins=100,
    color_discrete_sequence=[COLORS["blue"]],
    title="Ranking spreads a characteristic evenly across the interval",
    labels={"BEME": "BEME (book-to-market, cross-sectionally ranked)", "count": "Stock-months"},
)
# 显示文字：使用所有股票月份，绘出经横截面排名的账面市值比直方图。从负二分之一到正二分之一，整个区间近似平坦。
show_plotly_with_alt(
    fig,
    "Histogram of every stock-month of the cross-sectionally ranked book-to-market characteristic, flat across the whole interval from minus one-half to plus one-half.",
)

# %% [markdown]
# ---
#
# <a id="section-3-correlation-structure"></a>
#
# ## 第 3 节：相关结构
#
# 构造时用到部分相同会计数据的特征往往共同变动。用不同时间窗口计算的两个波动率指标，或共用一个分母的两个估值比率，都包含大量相同的信息。线性模型同时用两个这样的指标拟合时，会在二者之间任意分配系数。先衡量冗余程度，才能判断后续选用的模型是否需要处理这种冗余。
#
# 由于每个月都单独进行标准化，汇集所有股票的月度观测计算一个相关系数，衡量的就是各项特征在横截面内如何共同变化。这正是此处关心的问题。特征水平在几十年间如何变动，则是另一个问题。

# %%
corr_matrix = np.corrcoef(df.select(feature_cols).to_numpy(), rowvar=False)

fig = go.Figure(
    data=go.Heatmap(
        z=corr_matrix,
        x=feature_cols,
        y=feature_cols,
        colorscale=[
            [0.0, ml4t_diverging()[0]],
            [0.5, ml4t_diverging()[1]],
            [1.0, ml4t_diverging()[2]],
        ],
        zmid=0,
        zmin=-1,
        zmax=1,
        colorbar=dict(title="Correlation"),
    )
)
# 显示文字：特征形成若干相关性较强的组，46 项特征远非相互独立
fig.update_layout(
    title="Characteristics form correlated blocks, so the 46 are far from independent",
    width=1000,
    height=900,
    xaxis_tickangle=-45,
)
# 显示文字：46 项公司特征的相关热图使用固定在负一至正一的双向色阶。对角线附近高相关的方块表明，通过相同会计输入构造的特征聚集在一起。
show_plotly_with_alt(
    fig,
    "Correlation heatmap of the 46 firm characteristics on a diverging scale fixed between minus one and one, showing square blocks of high correlation along the diagonal where characteristics built from the same accounting inputs group together.",
)

# %% [markdown]
# 将热图中的成组关系列成清单，更便于采取行动。下表按相关系数从最正到最负排列达到参数单元格所声明的冗余阈值的特征对。

# %%
upper = np.triu_indices_from(corr_matrix, k=1)
redundant_pairs = (
    pl.DataFrame(
        {
            "feature_1": [feature_cols[i] for i in upper[0]],
            "feature_2": [feature_cols[j] for j in upper[1]],
            "correlation": corr_matrix[upper],
        }
    )
    .filter(pl.col("correlation").abs() >= REDUNDANCY_THRESHOLD)
    .sort("correlation", descending=True)
)
# 显示文字：绝对值达到或超过 |`{REDUNDANCY_THRESHOLD}`| 的特征对数：`{len(redundant_pairs)}`
print(f"Pairs at or above |{REDUNDANCY_THRESHOLD}|: {len(redundant_pairs)}")
redundant_pairs

# %% [markdown]
# ---
#
# <a id="section-4-how-each-characteristic-relates-to-next-month-returns"></a>
#
# ## 第 4 节：各项特征与下月收益有何关系
#
# 信息系数每月回答一个问题：按某项特征给当月所有股票排序，这个顺序与随后实现的收益率排名有多一致？应使用秩相关，一是特征经过排名后只有次序有意义，二是单个极端回报对统计量的影响体现为一个名次，而非完整的极端数值。对月度 IC 取平均，便得到该特征的平均排序能力，这遵循 Fama–MacBeth 的计算思路。
#
# **本节所有计算只使用训练集。** 按预测收益的能力对特征排名，本身就是选择决策。如果使用验证期和测试期来选择，会把这些年份的信息泄漏到之后依据排名构造的所有模型，包括第 11、12 章拟合的模型。发布的面板自带划分标签，正是为了守住这条界线。

# %%
train = df.filter(pl.col("split") == "train")
train_returns = train.select("symbol", "timestamp", pl.col("ret").alias("forward_return"))

# 显示文字：训练月份数：`{train['timestamp'].n_unique()}`
print(f"Training months: {train['timestamp'].n_unique()}")
# 显示文字：训练行数：`{len(train):,}`
print(f"Training rows: {len(train):,}")

# %% [markdown]
# <a id="the-two-significance-tests-and-why-they-differ"></a>
#
# ### 两种显著性检验及其差异
#
# 计算月度 IC 均值的 t 统计量时，要用该均值除以均值的标准误。按常规方法估计标准误，假定每个月都是一次独立抽样。实际上，各月并不独立：变化缓慢的共同因子会使某项特征持续一段时间受到青睐或失宠，因此，在连续出现多个正 IC 后，后续 IC 继续为正的频率高于各月独立时的预期。Newey 和 West 的估计量根据序列长度选取滞后窗口，并根据这种序列相关的程度增大标准误。
#
# `compute_ic_hac_stats` 同时报告校正后和未经校正的 t 统计量，可以直接看出两者相差多少。

# %%
ic_rows = []
for feature in feature_cols:
    ic_series = cross_sectional_ic_series(
        train.select("symbol", "timestamp", pl.col(feature).alias("prediction")),
        train_returns,
        date_col="timestamp",
        entity_col="symbol",
        method="spearman",
    )
    stats = compute_ic_hac_stats(ic_series, ic_col="ic", label_horizon=LABEL_HORIZON_MONTHS)
    ic_rows.append(
        {
            "feature": feature,
            "category": CATEGORY_OF[feature],
            "IC": stats["mean_ic"],
            "t_stat_HAC": stats["t_stat"],
            "t_stat_naive": stats["naive_t_stat"],
            "hac_lags": stats["effective_lags"],
        }
    )

ic_df = pl.DataFrame(ic_rows).sort("IC", descending=True)
ic_df

# %% [markdown]
# 按上述顺序绘出的 IC 同时揭示两点：绝对值最大的 IC 仍然很小；排在两端的那些特征，也正是熟悉因子文献的读者会预期出现的特征。

# %%
# 显示文字：没有任何单一特征具有很大的信息系数
fig = px.bar(
    ic_df.with_columns(
        pl.when(pl.col("IC") > 0)
        .then(pl.lit("Ranks with the return"))
        .otherwise(pl.lit("Ranks against the return"))
        .alias("Direction")
    ).to_pandas(),
    x="feature",
    y="IC",
    color="Direction",
    color_discrete_map={
        "Ranks with the return": COLORS["blue"],
        "Ranks against the return": COLORS["copper"],
    },
    category_orders={"Direction": ["Ranks with the return", "Ranks against the return"]},
    title="No single characteristic carries a large information coefficient",
    labels={
        "IC": "Mean monthly rank correlation with next-month return",
        "feature": "Characteristic",
    },
)
fig.update_layout(xaxis_tickangle=-45, height=520)
fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"])
# 显示文字：条形图展示各特征与下月收益率的平均月度秩相关，按数值从最正到最负排列，并依符号着色。所有条形的绝对值都很小，动量与价值在正端，波动率和短期反转在负端。
show_plotly_with_alt(
    fig,
    "Bar chart of each characteristic's mean monthly rank correlation with the next month's return, sorted from most positive to most negative and coloured by sign. Every bar is small in absolute terms, with momentum and value at the positive end and volatility and short-term reversal at the negative one.",
)

# %% [markdown]
# 序列相关校正的影响值得直接观察。下图每一点代表一项特征，由校正前后的 t 统计量定位。对角线上的点未受影响；向水平中线靠拢的点，校正后显著性降低。点状参考线位于常用的正负两个标准误阈值，两线之间的点未通过基于校正统计量的检验。

# %%
t_limit = float(np.ceil(max(ic_df["t_stat_naive"].abs().max(), ic_df["t_stat_HAC"].abs().max())))
# 显示文字：校正逐月持续性后，t 统计量有升有降
fig = px.scatter(
    ic_df.to_pandas(),
    x="t_stat_naive",
    y="t_stat_HAC",
    hover_name="feature",
    color_discrete_sequence=[COLORS["blue"]],
    title="Correcting for month-to-month persistence moves t-statistics both ways",
    labels={
        "t_stat_naive": "t-statistic assuming independent months",
        "t_stat_HAC": "t-statistic with Newey-West correction",
    },
)
fig.add_shape(
    type="line",
    x0=-t_limit,
    y0=-t_limit,
    x1=t_limit,
    y1=t_limit,
    line=dict(color=COLORS["neutral"], dash="dash"),
)
for threshold in (-2, 2):
    fig.add_hline(y=threshold, line_dash="dot", line_color=COLORS["neutral"])
fig.update_layout(height=520)
# 显示文字：将各特征的 Newey–West 校正 t 统计量与未校正值画成散点图。对角虚线表示二者相等，正负二处为点线。各点接近对角线，分布在两侧。
show_plotly_with_alt(
    fig,
    "Scatter of each characteristic's Newey-West-corrected t-statistic against its uncorrected one, with a dashed diagonal for equality and dotted rules at plus and minus two. Points lie close to the diagonal and fall on both sides of it.",
)

# %% [markdown]
# ---
#
# <a id="section-5-the-return-distribution"></a>
#
# ## 第 5 节：收益率分布
#
# 各特征经过排名，`ret` 则没有。其预测值必须能直接解释为收益率，因此保留原量纲，也使在此面板拟合模型时使用的损失函数可以与经济量相比较。
#
# 与正态分布相比，月度股票收益率有更厚的尾部，而且在样本后期的年代，尾部进一步变厚。表格列出统计矩，图形呈现分布形状。

# %%
return_stats = df.group_by("split").agg(
    pl.col("ret").mean().alias("mean"),
    pl.col("ret").std().alias("std"),
    pl.col("ret").min().alias("min"),
    pl.col("ret").max().alias("max"),
    pl.col("ret").quantile(0.25).alias("q25"),
    pl.col("ret").quantile(0.75).alias("q75"),
)
return_stats.sort("split")

# %% [markdown]
# 下图比较密度而非观测数量，因为三个划分的行数差别很大。直接比较频数反映的是样本量，而不是分布形态。横轴截取正负百分之六十，面板中的最大收益率可达该值的数倍，全部绘出会让所有柱条挤成一个尖峰。完整取值范围记录在上表的 `max` 列。

# %%
fig = px.histogram(
    df.select("ret", "split").to_pandas(),
    x="ret",
    color="split",
    histnorm="probability density",
    nbins=120,
    range_x=[-0.6, 0.6],
    category_orders={"split": ["train", "valid", "test"]},
    color_discrete_sequence=[COLORS["blue"], COLORS["amber"], COLORS["copper"]],
    title="Next-month returns are more dispersed in the later splits",
    labels={"ret": "Next-month excess return (clipped at +/-60%)", "split": "Split"},
    opacity=0.6,
    barmode="overlay",
)
# 显示文字：叠加展示训练、验证与测试集下月超额收益率的密度直方图，横轴截在正负百分之六十。后两个划分的分布比训练期更宽，峰值也明显较低。
show_plotly_with_alt(
    fig,
    "Overlaid density histograms of next-month excess returns for the training, validation and test splits, clipped to plus and minus sixty percent. The later splits are visibly wider and lower-peaked than the training split.",
)

# %% [markdown]
# ---
#
# <a id="section-6-what-this-panel-supports"></a>
#
# ## 第 6 节：这份面板可以支持哪些研究
#
# 匿名处理决定了可回答的问题。在一个划分内，同一编号可以逐月追踪同一家公司，因此可以估计固定效应、构造公司自身的时间序列，或跨月持有并调仓。`case_studies/us_firm_characteristics/11_backtest.py` 用的就是最后一种方法：每月在横截面上按模型预测排名，给排名最前和最后的公司分配权重，再对这些权重赚取的实际超额收益进行复利累积。按收益率回测所需的权重和实现收益，这里都有。
#
# 一旦跨越划分边界，标识符就不可比较。数据包未公布三个数组之间的公司映射，因此不能将训练期的某个仓位直接延续到测试期，也无法把一项策略连续模拟整个五十年。
#
# 这里缺少的是价格。没有价格，便没有用货币金额给投资组合加权所需的市场价值，也没有可用来估计成交成本的价差或深度，更不能判断建仓本来要付多少钱。执行与成本要在提供价格的案例中测量；本面板能支持预测，以及该预测所隐含的无摩擦组合收益。
#
# 在这些限制内，它是用相同数据比较模型家族的干净基准。各模型使用相同的 46 项输入、相同的目标和按日期划分的相同样本。因而观测到的准确性差异源自模型，而非各自使用的数据集。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. 逐月对横截面进行秩标准化，使各特征处于同一有界尺度，既消除了单位，也限制单个极端观测的影响。同时也舍弃了绝对水平，因此无法利用此面板判断某一年整个市场的估值有多贵。
# 2. 若多项特征根据相同会计数据构造，便会形成相关的组。在全部 46 项上拟合无正则化线性模型时，模型可能在组内任意分摊系数。常见的应对方法是正则化和树集成，第 11、12 章会对本面板使用两种方法。
# 3. 单项特征的信息系数绝对值很小，是股票横截面信号的常态。因此案例会联合拟合全部 46 项特征，而非把其中任意一项直接用于交易。
# 4. 求月度 IC 均值并按月份独立来检验，会夸大显著性，因为特征的有效性会连续维持一段时间。应报告经 Newey–West 校正的统计量，并先看它移动了多少，再依据任一版本下结论。
# 5. 只在训练集上评估特征有实质意义。在全部历史上计算的任何排名都已经看过测试年份，依据这种排名建立的模型也会继承泄漏。
#
# **已知局限**：面板没有价格或公司名称，不同样本划分的标识符
# 无法比较；同时要求 46 项特征全部存在，会使标的池偏离小市值股票，因此覆盖样本并非从 CRSP 随机抽取。
#
# **下一步**：`case_studies/us_firm_characteristics/` 将在本
# 面板上拟合线性模型、树模型和神经网络模型。
