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
# <a id="macro-based-regime-detection"></a>
#
# # 用宏观指标识别市场状态
#
# **第 1 章 · §1.4 跟上市场状态的变化**
#
# **Docker 镜像**: `ml4t`
#
# `factor_regimes` 根据因子本身的收益估计市场状态。本笔记本要考察的是，能否从市场之外得到相同的划分。所用的宏观经济序列由圣路易斯联邦储备银行通过其 FRED 数据库发布，涵盖失业率、政策利率、收益率曲线形态和通胀。
#
# 宏观指标作为输入的吸引力在于，它们并非收益率。根据收益率估计的市场状态，可能只是换一种方式描述拟合数据本身的波动。根据劳动力市场和利率环境估计的状态则描述了经济状况，可以用股市的实际表现加以检验。本笔记本的后半部分就做这项检验，用以区分模型究竟识别出了有意义的状态，还是仅仅把时间划成了几段。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 学完本笔记本后，你将能够：
#
# - 将不定期发布的经济序列对齐为月度面板，避免较晚发布的数据进入较早月份。
# - 解释为什么要用有趋势序列的变化率而非其水平值进行聚类，并识别忽略这一点会造成的问题。
# - 按照明确给出的规则为无名的簇赋予经济含义，并说明规则的假设。
# - 用聚类从未见过的证据——股市的已实现波动率和回撤——检验估计出的市场状态，并说明这两项检验中哪一项通过了。
# - 根据聚类能否识别反复出现的经济状况来评价它，而非只看分离度得分，并说明两种评价为何可能得出相反的结论。
# - 衡量更换随机起点或略微缩短样本后，原有划分能保留多少，并将这一指标与原结果一并报告，而不用它取代原结果。
#
# <a id="book-reference"></a>
#
# ## 对应书中章节
#
# 第 1 章第 1.4 节“跟上市场状态的变化”。该章的图 1.6 就是下文绘制的市场状态与波动率面板图。
#
# <a id="prerequisites"></a>
#
# ## 前置准备
#
# - `factor_regimes` 介绍了高斯混合模型、轮廓系数，以及为什么用全样本拟合的模型起到的是描述而非预测的作用。
# - FRED 面板数据，由 `load_macro` 读取。需要一个 `FRED_API_KEY`，并运行一次 `uv run python data/macro/download.py`。两项操作均见 `data/macro/README.md`。
# - 标普 500 指数的每日收盘点位，由 `load_sp500_index` 读取。数据随仓库提供，无需下载。
#
# <a id="a-caveat-that-applies-to-every-number-below"></a>
#
# ## 解读下文所有数字时都要注意的一点
#
# FRED 提供的是各序列的最新修订值。失业率、工业生产和价格指数在首次发布后都会修订，有时修订幅度还很大。因此，本笔记本读到的 2008 年某个月的数值，并非人们在 2008 年当时能看到的值。这里可以接受这一点，因为标签仅用于描述，不据此采取行动。交易策略则必须读取 `load_macro_initial_release` 以获取各日期当时可见的数值，还必须等到数据实际发布后才能使用——一个月的失业率要到下个月的头几天才会公布。

# %% [markdown]
# <a id="setup"></a>
#
# ## 环境设置

# %%
# 中文说明
# 用宏观指标识别市场状态——对 FRED 指标进行聚类，并用标普 500 指数的表现检验结果。
"""Macro-based regime detection - clustering FRED indicators and validating against the S&P 500."""

from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl
import seaborn as sns
from IPython.display import Markdown, display
from matplotlib import pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.cluster.hierarchy import cophenet, dendrogram, linkage
from scipy.spatial.distance import pdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler, scale

import utils.style as style
from data import load_macro, load_macro_metadata, load_sp500_index
from utils.paths import get_output_dir
from utils.reproducibility import set_global_seeds

COLORS = style.COLORS

# %% tags=["parameters"]
# 生产环境默认值（测试套件运行本笔记本时，Papermill 会覆盖这些值）
SEED = 42

# %% [markdown]
# <a id="settings-and-what-each-one-decides"></a>
#
# ### 各项设置及其作用
#
# `SEED` 固定每个估计器的随机起点，使簇编号和图表可以复现。
#
# `N_REGIMES` 指定各次拟合使用的簇数。取四个簇沿用了本笔记本参考的 Two Sigma 研究，该研究在一个包含十八个因子的面板中报告了四种市场状态。这个数量是预先选定的，并非拟合结果。`factor_regimes` 展示了需要自行确定簇数时，如何比较模型选择准则。
#
# `PANEL_START` 指定面板允许纳入的最早月份。FRED 文件始于 2000 年，这里使用的序列从那时起都有数据，因此将起点设在两年后。这与计算滚动统计量时舍去预热期的道理相同：必须先有此前十二个月的数据，才能算出同比通胀率。
#
# `MAX_MISSING_SHARE` 指定一个序列在扩展面板中允许的最大缺失比例，超过这一比例就将其剔除。`MIN_COPHENETIC` 是衡量树状图的一个惯用阈值，超过它通常就认为树状图忠实地反映了距离矩阵。这里给出这个经验标准，是为了给本笔记本计算的数值提供参照。

# %%
N_REGIMES = 4
PANEL_START = pl.datetime(2002, 1, 1)
MAX_MISSING_SHARE = 0.5
MIN_COPHENETIC = 0.7
MONTHS_PER_YEAR = 12
ROLLING_VOL_MONTHS = 12
DATE_COL = "timestamp"

OUTPUT_DIR = get_output_dir(1, "macro_regimes")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

set_global_seeds(SEED)

# %% [markdown]
# <a id="the-fred-panel"></a>
#
# ## FRED 面板数据
#
# 加载器返回一张宽表，以每日日期为索引，每个序列占一列。对于不按日发布的序列，最近一次发布的值会向后沿用，因此文件中没有需要插值的空缺。要了解一个序列实际的观测频率，必须查看其元数据，单看数据列无法判断。

# %%
macro_raw = load_macro()
if macro_raw[DATE_COL].dtype == pl.Date:
    macro_raw = macro_raw.with_columns(pl.col(DATE_COL).cast(pl.Datetime))

# 显示文字：FRED 面板：`{macro_raw.height}` 行，`{macro_raw.width - 1}` 个序列
print(f"FRED panel: {macro_raw.height} rows, {macro_raw.width - 1} series")
# 显示文字：覆盖时段：`{macro_raw[DATE_COL].min():%Y-%m-%d}` 至 `{macro_raw[DATE_COL].max():%Y-%m-%d}`
print(f"Covering {macro_raw[DATE_COL].min():%Y-%m-%d} to {macro_raw[DATE_COL].max():%Y-%m-%d}")

# %% [markdown]
# <a id="what-the-panel-holds"></a>
#
# ### 面板中有哪些数据
#
# 配套的元数据说明了每列代表什么、数据源多久发布一次，以及该列是观测序列还是本仓库根据其他序列推导出的序列。发布频率和推导方式都会影响后续分析：季度序列用于月度聚类时，每个值会重复三次；推导出的列也可能与面板中以自身名称收录的某个序列重复。

# %%
metadata = load_macro_metadata().to_pandas().set_index("series")

# 这里重建索引，而不直接选取行。元数据文件与数据文件分开维护，更新可能滞后。元数据中尚无说明的列也应列在表中并注明情况，以免笔记本因此中断或悄然漏掉该列。
inventory = (
    metadata.reindex([c for c in macro_raw.columns if c != DATE_COL])[
        ["description", "native_frequency", "formula"]
    ]
    .rename(
        columns={
            "description": "Series",
            "native_frequency": "Published",
            "formula": "Derived as",
        }
    )
    .fillna({"Series": "not described in the metadata file", "Published": "unknown"})
)
inventory["Derived as"] = inventory["Derived as"].fillna("-")
inventory.index.name = "Column"
inventory

# %% [markdown]
# <a id="four-indicators-that-describe-conditions"></a>
#
# ## 描述经济状况的四个指标
#
# 核心模型使用四个序列，每个序列都对应一个含义明确的经济指标：
#
# - **UNRATE**，失业率，反映劳动力市场状况。
# - **DFF**，有效联邦基金利率，反映货币政策立场。
# - **T10Y2Y**，十年期美国国债收益率减去两年期美国国债收益率，反映收益率曲线的形态。负值表示短期债券收益率高于长期债券收益率。美国战后大多数经济衰退之前都出现过这种收益率曲线倒挂。
# - **CPIAUCSL**，消费者价格指数，用来衡量通胀。模型使用其变化率，原因见下文。
#
# 四个指标足够精简，每个簇都可以用一句话描述，这也正是给市场状态加标签的目的。本笔记本后面将用扩展面板做对照实验。

# %%
CORE_SERIES = ["unrate", "dff", "t10y2y", "cpiaucsl"]

missing = [c for c in CORE_SERIES if c not in macro_raw.columns]
if missing:
    raise ValueError(
        f"The FRED panel is missing {missing}, which the core model is built on. "
        "Re-run data/macro/download.py; data/macro/README.md lists what it fetches."
    )

# %% [markdown]
# <a id="from-daily-rows-to-a-monthly-panel"></a>
#
# ### 从逐日记录到月度面板
#
# `group_by_dynamic` 按自然月切分日度数据，`last()` 取每个月内的最后一个观测值。用窗口右端点标记各个窗口，可以确保数据不越过时间边界：覆盖一月的窗口标为二月 1 日，因此这一行只会包含一月的观测值，不会混入更晚的数据。
#
# 随后将时间戳向前移一天，落在该行实际描述月份的最后一天。如果不做这一步，本笔记本中的每个日期都会晚一个月——记录四月失业率的行会标成五月，图轴、打印的日期以及交给图书构建流程的数组都会带上这个错误。


# %%
def to_monthly(frame: pl.DataFrame, columns: list[str]) -> pl.DataFrame:
    # 中文说明
    # 取每个自然月的最后一个观测值，并标上其所属月份的月末日期。
    """Last observation of each calendar month, stamped on the month it describes."""
    return (
        frame.select([DATE_COL, *columns])
        .sort(DATE_COL)
        .group_by_dynamic(DATE_COL, every="1mo", label="right")
        .agg([pl.col(c).last() for c in columns])
        .with_columns(pl.col(DATE_COL).dt.offset_by("-1d"))
    )


# %%
macro_monthly = (
    to_monthly(macro_raw, CORE_SERIES)
    .drop_nulls(subset=CORE_SERIES)
    .filter(pl.col(DATE_COL) >= PANEL_START)
)

# 显示文字：月度数据行数：`{macro_monthly.height}`
print(f"Monthly rows: {macro_monthly.height}")
# 显示文字：覆盖时段：`{macro_monthly[DATE_COL].min():%Y-%m}` 至 `{macro_monthly[DATE_COL].max():%Y-%m}`
print(f"Covering {macro_monthly[DATE_COL].min():%Y-%m} to {macro_monthly[DATE_COL].max():%Y-%m}")

# %% [markdown]
# <a id="why-the-price-index-enters-as-a-rate-not-a-level"></a>
#
# ### 为什么使用价格指数的变化率而非水平值
#
# 在样本期内，消费者价格指数几乎月月上涨。如果用指数水平聚类，早期月份会全部归入一簇，晚期月份会全部归入另一簇，因为时间趋势是该列方差的最大来源。这样划分反映的是时间先后，而非通胀状况。同比变化百分比消除了趋势，留下的正是读者所理解的通胀：过去十二个月里价格上涨了多少。计算同比变化会损失面板开头的十二个月，因此用于聚类的面板比 `PANEL_START` 晚一年开始。
#
# 另外三个序列本身已经是比率或利率差，无需这样处理。接下来对四个序列全部做标准化。它们的变化都以百分点计量，但变动范围不同：一个周期内失业率会变动数个百分点，而收益率利差的变动只是一个百分点的一小部分。因此，如果不做标准化，距离就主要由失业率决定。

# %%
macro_df = macro_monthly.select(CORE_SERIES).to_pandas()
macro_df.index = pd.DatetimeIndex(macro_monthly[DATE_COL].to_pandas())
macro_df["cpi_yoy"] = macro_df["cpiaucsl"].pct_change(MONTHS_PER_YEAR) * 100
macro_df = macro_df.drop(columns=["cpiaucsl"]).dropna()

macro_scaled = StandardScaler().fit_transform(macro_df)

PANEL_FIRST_YEAR = macro_df.index.min().year
PANEL_LAST_YEAR = macro_df.index.max().year
# 显示文字：聚类面板：`{len(macro_df)}` 个月，`{PANEL_FIRST_YEAR}` 年至 `{PANEL_LAST_YEAR}` 年
print(f"Clustering panel: {len(macro_df)} months, {PANEL_FIRST_YEAR} to {PANEL_LAST_YEAR}")

# %% [markdown]
# <a id="the-four-series-before-anything-is-fitted"></a>
#
# ### 拟合前的四个序列
#
# 下表按各序列的原始单位，汇总了它们在聚类面板覆盖期内的统计量。解读每个序列的四分位距时，要对照其自身的最小值和最大值：政策利率覆盖了从零利率下限到紧缩周期峰值的整个区间，而失业率大多集中在中位数附近，只有一次远远偏离这一区域。混合模型即将划分的就是呈现这些分布形态的数据，而失业率的这种形态解释了为什么有的簇最终只包含很少几个月。

# %%
UNITS = {
    "unrate": "Unemployment rate (%)",
    "dff": "Fed funds rate (%)",
    "t10y2y": "10Y minus 2Y Treasury (percentage points)",
    "cpi_yoy": "CPI, change over 12 months (%)",
}
macro_df.rename(columns=UNITS).describe().T.style.format("{:.2f}")

# %% [markdown]
# <a id="fit-the-mixture"></a>
#
# ## 拟合混合模型
#
# 这里使用与 `factor_regimes` 相同的估计器：采用完整协方差矩阵的高斯混合模型。从不同初始值出发拟合十次，保留似然值最高的结果。

# %%
gmm_core = GaussianMixture(
    n_components=N_REGIMES,
    covariance_type="full",
    random_state=SEED,
    n_init=10,
    reg_covar=1e-6,
)
gmm_core.fit(macro_scaled)
core_labels = gmm_core.predict(macro_scaled)
core_probabilities = gmm_core.predict_proba(macro_scaled)
core_silhouette = float(silhouette_score(macro_scaled, core_labels))

# 显示文字：核心模型的轮廓系数：`{core_silhouette:.3f}`
print(f"Core model silhouette: {core_silhouette:.3f}")

# %% [markdown]
# <a id="what-the-clusters-contain"></a>
#
# ### 各簇包含什么
#
# 混合模型返回的是数字编号。下表给出这些编号的含义：对分入每个簇的所有月份，按原始单位计算各指标的均值。

# %%
cluster_means = macro_df.groupby(core_labels).mean()
cluster_means.index.name = "Cluster"
cluster_means.rename(columns=UNITS).style.format("{:.2f}")

# %% [markdown]
# <a id="naming-the-clusters"></a>
#
# ### 为簇命名
#
# 簇编号并不是市场状态的名称，模型本身也无法提供这些名称。下面的规则读取每个簇的指标均值，按固定顺序逐项判断，采用第一条符合条件的描述。判断顺序和阈值都体现了对 2002 年后美国经济的判断，目的是让每个名称符合读者对它的理解：失业率超过百分之十，无论利率环境如何，都算危机；失业率高企且政策利率触底，代表危机过后的阶段，而非危机本身；政策利率高且收益率曲线平坦，则代表紧缩周期。
#
# 并非每个分支都会被触发。最终出现哪些名称，取决于混合模型找到了哪些簇。下表列出的是本次拟合实际得到的名称，而非规则可能给出的所有名称。
#
# 把规则集中写在一处，是为了让读者可以质疑它。其他读者可能设定不同的阈值，为同一划分得出不同的名称。实际情况就是如此：聚类是根据数据估计出来的，名称则体现了人为判断。


# %%
def name_clusters(means: pd.DataFrame) -> dict[int, str]:
    # 中文说明
    # 根据每个簇的指标均值，为其赋予相应的经济描述。
    """Attach an economic description to each cluster from its average indicators."""
    names: dict[int, str] = {}
    for cluster in means.index:
        row = means.loc[cluster]
        if row["unrate"] > 10:
            names[cluster] = "Crisis"
        elif row["unrate"] > 6 and row["dff"] < 0.5:
            names[cluster] = "Recovery"
        elif row["dff"] > 3 and row["t10y2y"] < 0.5:
            names[cluster] = "Tightening"
        elif row["cpi_yoy"] > 4:
            names[cluster] = "Inflation"
        elif row["unrate"] < 5 and row["dff"] < 2:
            names[cluster] = "Expansion"
        else:
            names[cluster] = "Transition"
    return names


# %%
cluster_names = name_clusters(cluster_means)
if len(set(cluster_names.values())) != len(cluster_names):
    raise ValueError(f"Two clusters received the same name: {cluster_names}")

regime_name = pd.Series(
    [cluster_names[label] for label in core_labels], index=macro_df.index, name="regime"
)
ordered_names = [cluster_names[cluster] for cluster in cluster_means.index]
pd.DataFrame(
    {"Name": ordered_names, "Months": regime_name.value_counts()[ordered_names].to_numpy()},
    index=cluster_means.index,
)

# %% [markdown]
# <a id="do-the-regimes-correspond-to-anything-the-market-did"></a>
#
# ## 这些状态与市场的实际表现相符吗？
#
# 聚类过程完全没有使用市场数据。如果这四个簇捕捉到了真实的经济状况，而非任意切分一个四维点云，那么股票收益率在各簇中的表现应当有所不同，差异的方向也应符合经济推理的预期。
#
# 将标普 500 指数日度序列重采样为月末收盘点位，再按日期与宏观面板连接。两者现在都以实际所属月份的最后一天为时间戳，因此日期精确匹配，每行宏观数据都与其所描述月份的收盘点位对应。

# %%
sp500 = load_sp500_index().to_pandas()
sp500[DATE_COL] = pd.to_datetime(sp500[DATE_COL])
sp500 = sp500.set_index(DATE_COL)

sp500_monthly = sp500["close"].resample("ME").last().to_frame()
sp500_monthly["returns"] = sp500_monthly["close"].pct_change()

aligned = sp500_monthly.reindex(macro_df.index)
if aligned["close"].isna().any():
    raise ValueError("A macro month found no S&P 500 close on the same month-end")

# 显示文字：已将 `{len(aligned)}` 个月的标普 500 指数收盘点位与宏观面板对齐
print(f"Aligned {len(aligned)} months of S&P 500 closes to the macro panel")

# %% [markdown]
# <a id="two-statistics-per-regime-and-what-each-one-is"></a>
#
# ### 各市场状态的两项统计量及其含义
#
# **年化波动率**的计算方法是，取归入某一市场状态的所有月份，计算其月收益率的标准差，再乘以十二的平方根。它只描述处于该状态的月份。
#
# **最大回撤**的算法不同，而且这一区别很重要。先沿整条指数序列按时间顺序计算截至各月的历史峰值，再衡量每个月相对该峰值的跌幅。对每种市场状态，报告的是属于该状态的月份中最深的一次跌幅。因此，该数值表示指数在这种状态下相对历史峰值跌得最深的位置，而非仅在这种状态下持仓的投资组合的回撤。由此，最大回撤落在哪种状态，说明的是指数触底时市场正处于哪种状态；这才是表中值得关注的信息。

# %%
aligned["regime"] = regime_name.to_numpy()
aligned["drawdown"] = aligned["close"] / aligned["close"].cummax() - 1

regime_stats = aligned.groupby("regime").agg(
    months=("returns", "count"),
    monthly_std=("returns", "std"),
    worst_drawdown=("drawdown", "min"),
)
regime_stats["annual_vol"] = regime_stats["monthly_std"] * np.sqrt(MONTHS_PER_YEAR) * 100
regime_stats["max_dd_pct"] = -regime_stats["worst_drawdown"] * 100
regime_stats = regime_stats.sort_values("annual_vol")
regime_order = regime_stats.index.tolist()

regime_stats[["months", "annual_vol", "max_dd_pct"]].rename(
    columns={
        "months": "Months",
        "annual_vol": "Annualized volatility (%)",
        "max_dd_pct": "Deepest index drawdown reached (%)",
    }
).style.format(
    {"Annualized volatility (%)": "{:.1f}", "Deepest index drawdown reached (%)": "{:.1f}"}
)

# %% [markdown]
# <a id="the-regime-panel"></a>
#
# ### 市场状态面板图
#
# 每行代表一种市场状态，按属于该状态的月份的收益率波动率排序。左图显示各状态出现的时段，并标出了三个事件的发生时间。右侧两图显示上文的两项统计量，可以将条形长短的次序与左图的色带分布对照阅读。这就是图 1.6。

# %%
EVENTS = {2008: "Global financial crisis", 2020: "COVID-19", 2022: "Inflation"}
REGIME_SHADES = [COLORS["recede"], COLORS["copper"], COLORS["amber"], COLORS["blue"]]


# %%
def year_ticks(dates: pd.DatetimeIndex, every: int) -> tuple[list[int], list[str]]:
    # 中文说明
    # 每隔 *every* 年，给出该年第一个月的刻度位置和标签。
    """Positions and labels for the first month of every *every*-th year."""
    years = dates.year.tolist()
    ticks = [j for j, y in enumerate(years) if y % every == 0 and (j == 0 or years[j - 1] != y)]
    return ticks, [str(years[j]) for j in ticks]


# %%
def draw_regime_row(ax, occupied: np.ndarray, colour: str, label: str) -> None:
    # 中文说明
    # 在横跨全宽的一行上，为处于该市场状态的月份着色。
    """Shade the months a regime was in force across one full-width row."""
    for j in np.flatnonzero(occupied):
        ax.axvspan(j, j + 1, color=colour)
    ax.set_xlim(0, len(occupied))
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.set_ylabel(label, rotation=0, ha="right", va="center")


# %%
def draw_stat_bar(ax, value: float, colour: str, limit: float, heading: str | None) -> None:
    # 中文说明
    # 绘制一根水平条，并在末端标注其数值。
    """Draw one horizontal bar with its value written at the end."""
    ax.barh([0], [value], color=colour, height=0.6)
    ax.set_xlim(0, limit)
    ax.set_ylim(-0.5, 0.5)
    ax.set_yticks([])
    ax.text(value + limit * 0.02, 0, f"{value:.0f}%", ha="left", va="center", fontsize=8)
    if heading:
        ax.set_title(heading, fontsize=8)


# %%
def mark_events(ax, dates: pd.DatetimeIndex, label_them: bool) -> None:
    # 中文说明
    # 在每个已注明年份的事件对应的首月画一条竖线，并在顶行标注事件名称。
    """Draw a rule at the first month of each dated episode, labelling it on the top row."""
    for event_year, event_label in EVENTS.items():
        position = next((j for j, y in enumerate(dates.year) if y == event_year), None)
        if position is None:
            continue
        ax.axvline(x=position, color=COLORS["neutral"], alpha=0.35, linewidth=0.8)
        if label_them:
            ax.annotate(
                event_label,
                xy=(position, 1.3),
                xycoords=("data", "axes fraction"),
                ha="center",
                fontsize=6,
                color=COLORS["neutral"],
            )


# %%
def draw_panel_row(fig, grid, i: int, regime: str, first: bool, last: bool) -> None:
    # 中文说明
    # 绘制一种市场状态的时间线及其两根统计量条形。
    """Draw one regime's timeline row and its two statistic bars."""
    shade = REGIME_SHADES[i]
    ax_band = fig.add_subplot(grid[i, 0])
    draw_regime_row(ax_band, regime_name.to_numpy() == regime, shade, regime)
    mark_events(ax_band, macro_df.index, label_them=first)
    if last:
        ax_band.set_xticks(ticks)
        ax_band.set_xticklabels(tick_labels, fontsize=7)
        # 显示文字：年份
        ax_band.set_xlabel("Year")
    else:
        ax_band.set_xticks([])

    stats = regime_stats.loc[regime]
    heading = ("Annualized\nvolatility", "Deepest index\ndrawdown") if first else (None, None)
    draw_stat_bar(fig.add_subplot(grid[i, 1]), stats["annual_vol"], shade, 25, heading[0])
    draw_stat_bar(fig.add_subplot(grid[i, 2]), stats["max_dd_pct"], shade, 70, heading[1])


# %%
ticks, tick_labels = year_ticks(macro_df.index, every=4)
n_rows = len(regime_order)

fig = plt.figure(figsize=(style.PAGE_WIDTH, 0.85 * n_rows + 1.4))
grid = GridSpec(n_rows, 3, figure=fig, width_ratios=[3.5, 1, 1], wspace=0.15, hspace=0.15)

for i, regime in enumerate(regime_order):
    draw_panel_row(fig, grid, i, regime, first=(i == 0), last=(i == n_rows - 1))

# 显示文字：按波动率排列宏观状态，得到的顺序与按回撤排列时不同
fig.suptitle(
    "Ordering the macro regimes by volatility does not order them by drawdown",
    fontsize=10,
    ha="left",
    x=0.02,
)
# 显示文字：根据失业率、联邦基金利率、10Y-2Y 国债利差和 CPI 的 12 个月变化率识别的市场状态
fig.text(
    0.5,
    0.0,
    "Regimes from unemployment, the fed funds rate, the 10Y-2Y spread and 12-month CPI change",
    ha="center",
    fontsize=7,
    color=COLORS["neutral"],
)
# 显示文字：四行时间线上下排列，每行代表一种市场状态，旁边的两列水平条分别表示年化波动率和指数最大回撤。从上到下，波动率条逐行变长，回撤条的长度则不遵循同样的顺序。
style.show_with_alt(
    fig,
    "Four stacked timeline rows, one per regime, beside two columns of horizontal bars for "
    "annualized volatility and the deepest index drawdown. The volatility bars grow "
    "steadily down the rows while the drawdown bars do not follow the same order.",
)

# %% [markdown]
# <a id="reading-the-panel-honestly"></a>
#
# ### 怎样如实解读这张图
#
# 图中各行本来就是按波动率排序的，因此波动率逐行递增是绘图方式决定的，本身说明不了什么。有信息量的是回撤这一列，因为没有任何条件要求回撤遵循相同的顺序，而它的顺序也确实不同。

# %%
ORDINALS = ["first", "second", "third", "fourth", "fifth", "sixth"]


def rank_by_volatility(regime: str) -> str:
    # 中文说明
    # 该市场状态在面板图所用波动率排序中的位置。
    """Where a regime sits in the volatility ordering the panel is drawn in."""
    return ORDINALS[regime_order.index(regime)]


calmest_regime = str(regime_stats["annual_vol"].idxmin())
loudest_regime = str(regime_stats["annual_vol"].idxmax())
vol_spread = float(regime_stats["annual_vol"].max() - regime_stats["annual_vol"].min())
deepest_month = aligned["drawdown"].idxmin()
deepest_regime = str(aligned.loc[deepest_month, "regime"])
shallowest_regime = str(regime_stats["max_dd_pct"].idxmin())
# 显示文字：年化波动率在 **`{calmest_regime}`** 状态下最低，在 **`{loudest_regime}`** 状态下最高，相差 **`{vol_spread:.0f}` 个百分点**。整个面板期内最深的跌幅为 **`{regime_stats['max_dd_pct'].max():.0f}`%**，出现在 **`{deepest_month:%B %Y}`**。命名规则将该月归为 **`{deepest_regime}`**，在四种状态中按波动率排在 **`{rank_by_volatility(deepest_regime)}`**。跌幅最浅的是 **`{shallowest_regime}`**，按波动率排在 **`{rank_by_volatility(shallowest_regime)}`**。
display(
    Markdown(
        f"Annualized volatility runs from **{calmest_regime}** to **{loudest_regime}**, a "
        f"span of **{vol_spread:.0f} percentage points**. The deepest decline of the whole "
        f"panel, **{regime_stats['max_dd_pct'].max():.0f}%**, falls in "
        f"**{deepest_month:%B %Y}**, which the naming rule calls **{deepest_regime}** - the "
        f"**{rank_by_volatility(deepest_regime)}** of the four by volatility. The shallowest "
        f"decline belongs to **{shallowest_regime}**, the "
        f"**{rank_by_volatility(shallowest_regime)}**."
    )
)

# %% [markdown]
# 波动率的排序在经济上讲得通：紧缩周期中政策利率高企，市场却较为平静，而价格水平异常或失业率异常的两种状态波动较大。这部分检验通过了。聚类过程并未预设这一结果，因为它从未用过收益率数据。
#
# 回撤这一列揭示了模型的局限。回撤不遵循波动率的排序，最深的跌幅出现在规则命名为危机过后复苏期的状态，此时失业率高企，政策利率处于下限。这种组合是央行应对市场暴跌的结果，因此标签随暴跌而来，无法先于暴跌出现。风险报告最希望提前预警的状态，这个模型却只能在其出现后加以确认。
#
# 这说明了宏观状态标签的用途，而用途取决于输入指标的性质。失业率按月统计，次月发布；政策利率则是针对市场已经计入价格的经济状况作出调整。由这些指标构建的标签描述了投资组合当前所处的环境。第 1.4 节主张的正是这种用法：将识别出的环境与预先设定的风险应对措施相联系，而不要将标签解读为预测。

# %% [markdown]
# <a id="how-much-of-this-partition-would-survive-a-small-change"></a>
#
# ### 稍作改动后，原有划分能保留多少？
#
# 以上内容描述的都是一次拟合的结果。在把这些结果写下来之前，值得先问：其中有多少反映了数据本身的特征，又有多少只是这一次运行的产物？
#
# 下面施加两种扰动，两者都不改变数据传达的信息。第一种是从不同的随机起点重新拟合。由于期望最大化算法会收敛到局部最优解，混合模型完全可能给出不同的结果。第二种是去掉面板开头的几个月。起始日期之类的选择往往一经确定就不再复查，但它体现的是对覆盖范围的判断，并非测量结果。
#
# 用**调整兰德指数**衡量两种划分的一致程度：先计算两种划分判断一致的月份对所占的比例，即两个相应月份在两种划分中都同属一簇，或都分属不同簇。再重新标定这一比例，使随机重新分配标签的得分为零，完全相同的划分得分为一。该指标不受簇编号方式的影响，因此适用于这里的比较。


# %%
def refit(data: np.ndarray, seed: int) -> np.ndarray:
    # 中文说明
    # 从一个随机起点出发，用 *data* 拟合核心混合模型，并返回其标签。
    """Fit the core mixture to *data* from one random start and return its labels."""
    return (
        GaussianMixture(
            n_components=N_REGIMES,
            covariance_type="full",
            random_state=seed,
            n_init=10,
            reg_covar=1e-6,
        )
        .fit(data)
        .predict(data)
    )


# %%
perturbations = []
for seed in (0, 7, 123, 2024):
    labels = refit(macro_scaled, seed)
    perturbations.append(
        {
            "Change": f"random start {seed}",
            "Agreement with the fit above": adjusted_rand_score(core_labels, labels),
            "Silhouette": silhouette_score(macro_scaled, labels),
            "Smallest cluster (months)": int(np.bincount(labels).min()),
        }
    )
for dropped in (1, 3, 6, 12):
    labels = refit(macro_scaled[dropped:], SEED)
    perturbations.append(
        {
            "Change": f"drop first {dropped} months",
            "Agreement with the fit above": adjusted_rand_score(core_labels[dropped:], labels),
            "Silhouette": silhouette_score(macro_scaled[dropped:], labels),
            "Smallest cluster (months)": int(np.bincount(labels).min()),
        }
    )
stability = pd.DataFrame(perturbations).set_index("Change")
stability.style.format({"Agreement with the fit above": "{:.2f}", "Silhouette": "{:.3f}"})

# %%
worst_agreement = float(stability["Agreement with the fit above"].min())
smallest_ever = int(stability["Smallest cluster (months)"].min())
# 显示文字：各次扰动与上述拟合结果的一致度最低为 **`{worst_agreement:.2f}`**。所有扰动产生的簇中，最小的仅包含 **`{smallest_ever}` 个月**，而上述拟合中最小的簇包含 **`{int(np.bincount(core_labels).min())}`** 个月。
display(
    Markdown(
        f"The least agreement any perturbation reaches is **{worst_agreement:.2f}**, and the "
        f"smallest cluster any of them produces holds **{smallest_ever} months** against "
        f"**{int(np.bincount(core_labels).min())}** in the fit above."
    )
)

# %% [markdown]
# 这些划分没有哪一个是错的。它们从不同起点回答了同一个问题，数据本身并未显示哪个起点更好，但有相当一部分月份在这些划分中的归属不同。有些划分单独分出了一个很小的簇，使得命名规则走到另一个分支，于是同一个面板得到了一组不同的市场状态名称。
#
# 面对这种情况，不应挑选名称看起来最合理的那次拟合。应当说明拟合了什么模型、用了哪个样本窗口、从哪个起点出发，并在报告结果时一并公布扰动检验表，让读者看清哪些解读经得起变动。无论图形看起来如何，任何在这种一致程度下就不再成立的下游应用，都得不到这个模型的支持。
#
# 这张表体现了本章的论点。模型很普通，四行代码就能完成拟合。一个结果能否用于实践，而非仅仅算作一个个例，取决于拟合后的检验，也取决于研究者能否坚持在检验结果不理想时照实报告。

# %% [markdown]
# <a id="figure-16-inputs"></a>
#
# ### 图 1.6 的输入数据
#
# 印刷版图 1.6 由本书仓库中的脚本
# `book/01_process_is_edge/figures/scripts/generate_figure_1_6_macro_regimes_volatility.py`
# 绘制。该脚本读取下方写出的数组，无需重新拟合聚类模型。

# %%
ARTIFACT_DIR = OUTPUT_DIR / "figure_1_6"
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
np.savez(
    ARTIFACT_DIR / "inputs.npz",
    dates=macro_df.index.astype("datetime64[ns]").astype("int64"),
    macro_labels=np.asarray(core_labels, dtype=np.int64),
    regime_order=np.asarray(regime_order, dtype=object),
    raw_regime_for_order=np.asarray(
        [next(c for c, name in cluster_names.items() if name == regime) for regime in regime_order],
        dtype=np.int64,
    ),
    annual_vol=regime_stats.loc[regime_order, "annual_vol"].to_numpy(dtype=float),
    max_dd_pct=regime_stats.loc[regime_order, "max_dd_pct"].to_numpy(dtype=float),
    event_years=np.asarray(list(EVENTS), dtype=np.int64),
    event_labels=np.asarray(list(EVENTS.values()), dtype=object),
    start_year=np.int64(PANEL_FIRST_YEAR),
    end_year=np.int64(PANEL_LAST_YEAR),
)

# %% [markdown]
# <a id="how-the-four-indicators-move-together"></a>
#
# ## 四个指标如何联动
#
# 对四个相关的输入指标进行聚类，并不等于沿四个相互独立的方向聚类。因此，在扩展面板中更大规模地考察这个问题之前，值得先看一看这些指标之间的相关性。这里只画出矩阵的一个三角区，因为矩阵是对称的，另一半不提供额外信息。色标固定为相关系数的完整取值范围，因此这里的颜色与本书其他相关性图中的颜色含义相同。

# %%
correlations = macro_df.rename(columns=UNITS).corr()

fig, ax = plt.subplots(figsize=style.FIGSIZE["single_tall"])
sns.heatmap(
    correlations,
    mask=style.upper_triangle_mask(correlations),
    annot=True,
    fmt=".2f",
    cmap=style.ml4t_diverging(),
    vmin=-1,
    vmax=1,
    center=0,
    square=True,
    linewidths=0.5,
    cbar_kws={"shrink": 0.7, "label": "Correlation"},
    ax=ax,
)
ax.set_xlabel("")
ax.set_ylabel("")
# 显示文字：四个指标中，没有任何一对接近相互独立
# 显示文字：聚类面板中各指标的皮尔逊相关系数
style.add_message_title(
    ax,
    "No pair of the four indicators is close to independent",
    subtitle="Pearson correlation over the clustering panel",
)
# 显示文字：四个宏观指标的下三角相关性热图，采用从红到蓝的色标，范围固定为负一到一。失业率与收益率利差呈强正相关，联邦基金利率与收益率利差呈强负相关，通胀率与失业率呈中等程度的负相关。
style.show_with_alt(
    fig,
    "A lower-triangular correlation heatmap of four macro indicators on a red-to-blue scale "
    "fixed between minus one and one. The unemployment rate and the yield spread are "
    "strongly positive, the fed funds rate is strongly negative against the yield spread, "
    "and inflation is moderately negative against unemployment.",
)

# %% [markdown]
# 失业率与收益率利差同向变动，联邦基金利率与利差反向变动。这两种关系体现了同一机制的两个侧面：劳动力市场走弱时，美联储下调短期利率，拉低收益率曲线的短端，使曲线变陡、利差扩大；经济过热时，美联储上调短期利率，使曲线趋平甚至倒挂。在这四个指标中，通胀与其他指标的关联最弱，但仍不独立于它们。
#
# 这就是为什么要对指标联合聚类，而非逐个序列设定阈值。单看任何一个指标，它传递的信息都与相关指标类似，只是还带有自身的噪声。联合模型同时考察四个指标所处的水平，因此，即使紧缩周期和复苏期都伴随着不同寻常的短期利率，它也能将两者区分开来。

# %% [markdown]
# <a id="the-counter-experiment-every-series-in-the-panel"></a>
#
# ## 对照实验：使用面板中的全部序列
#
# 核心模型使用的是根据经济含义选出的四个序列。自然要问，加入文件中的其余序列，效果会不会更好？最直接的检验方法是用全部序列拟合同样的混合模型，再比较分离度得分。
#
# 这种比较本身就有陷阱，本节要揭示的正是这一点。构建扩展面板时，除了按数据覆盖率筛选，没有再对指标作任何取舍。这也正是此类面板的常见构建方式。

# %%
value_columns = [c for c in macro_raw.columns if c != DATE_COL]
monthly_full = to_monthly(macro_raw, value_columns).filter(pl.col(DATE_COL) >= PANEL_START)

missing_share = {
    column: monthly_full.select(pl.col(column).is_null().sum()).item() / monthly_full.height
    for column in value_columns
}
kept_columns = [c for c, share in missing_share.items() if share <= MAX_MISSING_SHARE]

extended_pl = monthly_full.select([DATE_COL, *kept_columns]).drop_nulls()
extended_df = extended_pl.select(kept_columns).to_pandas()
extended_df.index = pd.DatetimeIndex(extended_pl[DATE_COL].to_pandas())

# 让两个模型使用完全相同的月份。如果不对齐，两个面板的起始日期会相差一个月：核心面板要等十二个月才能计算同比变化，扩展面板则要等到美联储资产负债表序列开始有数据。这样一来，下面每项比较都会部分反映样本窗口的差异。
extended_df = extended_df.loc[extended_df.index.intersection(macro_df.index)].apply(scale)
if not extended_df.index.equals(macro_df.index):
    raise ValueError("The extended panel does not cover the same months as the core panel")

# 显示文字：通过覆盖率筛选的序列数为 **`{len(kept_columns)}` / `{len(value_columns)}`**。将这些序列限定在核心面板覆盖的月份后，两个模型使用相同的 **`{len(extended_df)}` 个月**。
display(
    Markdown(
        f"The coverage filter keeps **{len(kept_columns)} of {len(value_columns)}** series, "
        f"and holding them to the core panel's months leaves **{len(extended_df)} months** "
        "across both models."
    )
)

# %% [markdown]
# <a id="what-the-filter-let-through"></a>
#
# ### 哪些序列通过了筛选
#
# 前面的拼接流程没有检查各列到底代表什么。看看笔记本开头的元数据表，就能知道哪些序列被纳入面板。期限从一年到三十年的美国国债收益率几乎同步变动；某个派生列等于十年期收益率减去两年期收益率，而面板中已有一个单独命名的序列，定义完全相同。名义 GDP 和实际 GDP 都是按季度发布，同一个数值会连续出现三个月。此外，三个价格指数都以水平值进入面板，而核心面板先前已经否决了对其中一个指数采用这种处理方式。
#
# 即使不读元数据，也能检验其中两种现象。同一序列被收录两次时，两列在面板的任何位置都没有差异；季度发布的数值如果向前填充到月度时间网格，那么每三个月中会有两个月的数值与上月相同。


# %%
def duplicate_pairs(frame: pd.DataFrame, tolerance: float = 1e-9) -> list[tuple[str, str]]:
    # 中文说明
    # 找出标准化序列在给定 *tolerance*（容差）内相同的列对。
    """Column pairs that hold the same standardized series to within *tolerance*."""
    columns = list(frame.columns)
    return [
        (a, b)
        for i, a in enumerate(columns)
        for b in columns[i + 1 :]
        if float((frame[a] - frame[b]).abs().max()) < tolerance
    ]


# %%
duplicates = duplicate_pairs(extended_df)
carried_forward = (extended_df.diff() == 0).mean().sort_values(ascending=False)
stalest = str(carried_forward.index[0])
# 显示文字：逐对比较所有列，共找到 **`{len(duplicates)}`** 对包含相同标准化序列的列：``{', '.join((f'`{a}` and `{b}`' for (a, b) in duplicates)) or 'none'}``。最常重复上月数值的是 ``{stalest}``，在面板覆盖的月份中，有 **`{carried_forward.iloc[0]:.0%}`** 的月份与上月相同。
display(
    Markdown(
        f"Comparing every pair of columns finds **{len(duplicates)}** holding the same "
        f"standardized series: {', '.join(f'`{a}` and `{b}`' for a, b in duplicates) or 'none'}. "
        f"The column that repeats itself most is `{stalest}`, unchanged from the month before "
        f"in **{carried_forward.iloc[0]:.0%}** of the panel."
    )
)

# %% [markdown]
# <a id="the-series-drawn"></a>
#
# ### 画出保留下来的时间序列
#
# 将每个保留的列标准化，再用共用的坐标尺度绘制各个小图。阅读这组小图，要看的是曲线的形状，而不是各图的数值水平：其中有多少条曲线其实描出了同一走势？

# %%
n_columns = 5
n_rows_grid = int(np.ceil(len(extended_df.columns) / n_columns))
fig, axes = plt.subplots(
    n_rows_grid,
    n_columns,
    figsize=(style.PAGE_WIDTH, 0.85 * n_rows_grid + 0.6),
    sharex=True,
    sharey=True,
)
for ax, column in zip(axes.flat, extended_df.columns):
    ax.plot(extended_df.index, extended_df[column], color=COLORS["blue"], linewidth=0.7)
    ax.set_title(column, fontsize=6)
    ax.tick_params(labelsize=5)
for ax in axes.flat[len(extended_df.columns) :]:
    ax.set_visible(False)

# 显示文字：缓慢变化的趋势主导了面板；只有 VIX 和首次申领失业救济人数出现尖峰
fig.suptitle(
    "Slow trends dominate the panel; only the VIX and claims spike",
    fontsize=10,
    ha="left",
    x=0.02,
)
# 显示文字：一组共用坐标尺度的小图，展示标准化后的时间序列。若干序列从窗口起点一直稳步上升至终点，各期限国债收益率则一起大幅起伏。只有 VIX 和首次申领失业救济人数会在原本平缓的曲线上出现突兀、孤立的尖峰。
style.show_with_alt(
    fig,
    "A grid of small standardized time-series panels sharing their axes. Several rise "
    "steadily from one end of the window to the other, the Treasury yields move together "
    "in broad waves, and only the VIX and initial jobless claims show sharp isolated "
    "spikes against an otherwise flat line.",
)

# %% [markdown]
# <a id="how-much-independent-variation-is-left"></a>
#
# ### 还剩多少彼此独立的变化
#
# 主成分分析可以量化图中看到的信息重复。提取每个主成分时，取的是尚未解释的方差最大的方向。累计解释比例则说明，前几个方向合在一起能解释面板总变动的多少。

# %%
pca = PCA(n_components=min(10, extended_df.shape[1]))
reduced = pca.fit_transform(extended_df)

explained = pd.DataFrame(
    {
        "Component": [f"PC{i + 1}" for i in range(pca.n_components_)],
        "Share of variance": pca.explained_variance_ratio_,
        "Cumulative": np.cumsum(pca.explained_variance_ratio_),
    }
).set_index("Component")
explained.style.format("{:.1%}")

# %%
two_component_share = float(explained["Cumulative"].iloc[1])
# 显示文字：对于这 **`{extended_df.shape[1]}` 列**数据，只需两个方向，就能解释方差的 **`{two_component_share:.0%}`**。
display(
    Markdown(
        f"Two directions account for **{two_component_share:.0%}** of the variance across "
        f"**{extended_df.shape[1]} columns**."
    )
)

# %% [markdown]
# <a id="which-columns-each-direction-is-made-of"></a>
#
# ### 每个方向由哪些列构成
#
# 方差占比告诉我们一个方向解释了多少变化，载荷则告诉我们这个方向代表什么。下表每一列都列出相应主成分中权重绝对值最大的四个序列，按权重绝对值从大到小排列。

# %%
loadings = pd.DataFrame(pca.components_.T, index=extended_df.columns, columns=explained.index)
pd.DataFrame(
    {
        component: loadings[component].abs().sort_values(ascending=False).index[:4].tolist()
        for component in explained.index[:4]
    },
    index=[f"Heaviest {i + 1}" for i in range(4)],
)

# %% [markdown]
# 第一主成分反映了小图中看到的共同趋势，第二主成分反映了美国国债收益率曲线长端的利率水平。这两个方向都不是市场状态。真正会在市场状况急转时变动的序列，如 VIX 和首次申领失业救济人数，直到第三、第四主成分才显现；这两个方向合计只解释了很小一部分方差。因此，在这个面板上拟合混合模型，主要拟合到的是一个月份在样本时间轴上的位置。下面的连续区段计数就会说明这一点。

# %% [markdown]
# <a id="fit-the-same-models-to-the-extended-panel"></a>
#
# ## 在扩展面板上拟合同样的模型
#
# 分别拟合一个混合模型，并用 k 均值进行一次划分，簇数都与核心模型相同。另在前十个主成分上再拟合一个混合模型，以观察减少信息重复是否会改变结果。

# %%
gmm_extended = GaussianMixture(
    n_components=N_REGIMES, covariance_type="full", random_state=SEED, n_init=10, reg_covar=1e-6
).fit(extended_df)
extended_labels = gmm_extended.predict(extended_df)
extended_probabilities = gmm_extended.predict_proba(extended_df)

kmeans_labels = KMeans(n_clusters=N_REGIMES, random_state=SEED, n_init=10).fit_predict(extended_df)

gmm_pca = GaussianMixture(
    n_components=N_REGIMES, covariance_type="full", random_state=SEED, n_init=10, reg_covar=1e-6
).fit(reduced)
pca_labels = gmm_pca.predict(reduced)

comparison = pd.DataFrame(
    {
        "Model": [
            f"Core, {len(CORE_SERIES)} chosen series",
            f"Extended, {extended_df.shape[1]} series",
            "Extended, 10 principal components",
            f"Extended, {extended_df.shape[1]} series, k-means",
        ],
        "Silhouette": [
            core_silhouette,
            silhouette_score(extended_df, extended_labels),
            silhouette_score(reduced, pca_labels),
            silhouette_score(extended_df, kmeans_labels),
        ],
    }
).set_index("Model")
comparison.style.format("{:.3f}")

# %% [markdown]
# <a id="the-score-says-the-extended-panel-is-better-look-at-what-it-bought"></a>
#
# ### 扩展面板得分更高，但换来了什么？
#
# 把连续带有同一标签、向两端都不能再延长的一段月份称为一个**状态区段**。统计区段数，可以区分两种情况：模型是找回了反复出现的经济环境，还是只把样本沿时间轴切成相邻的几块？反复出现的环境会产生多个区段，模型会重新使用先前出现过的标签。如果只是按时间切段，区段数就恰好等于簇数，而且模型再也不会回到过去的簇。


# %%
def episode_count(labels: np.ndarray) -> int:
    # 中文说明
    # 统计连续带有相同标签且无法进一步延长的月份区段数。
    """Number of maximal runs of consecutive months sharing a label."""
    return int(np.sum(np.diff(labels) != 0)) + 1


def revisited_clusters(labels: np.ndarray) -> int:
    # 中文说明
    # 统计模型离开后又重新进入的簇有多少个。
    """How many clusters the model returns to after having left them."""
    starts = [labels[0], *labels[1:][np.diff(labels) != 0]]
    return sum(1 for cluster in set(starts) if starts.count(cluster) > 1)


episodes = pd.DataFrame(
    {
        "Model": [
            f"Core, {len(CORE_SERIES)} chosen series",
            f"Extended, {extended_df.shape[1]} series",
        ],
        "Clusters": [N_REGIMES, N_REGIMES],
        "Episodes": [episode_count(core_labels), episode_count(extended_labels)],
        "Clusters revisited": [
            revisited_clusters(core_labels),
            revisited_clusters(extended_labels),
        ],
    }
).set_index("Model")
episodes

# %%
extended_episodes = episode_count(extended_labels)
core_episodes = episode_count(core_labels)
# 显示文字：扩展模型将 `{len(extended_df)}` 个月分为 **`{N_REGIMES}` 个簇**，共形成 **`{extended_episodes}` 个连续区段**；离开后重新进入的簇有 **`{revisited_clusters(extended_labels)}`** 个。核心模型则形成了 **`{core_episodes}` 个区段**，重新进入了 **`{revisited_clusters(core_labels)}`** 个簇。
display(
    Markdown(
        f"The extended model splits {len(extended_df)} months into **{extended_episodes} "
        f"episodes** from **{N_REGIMES} clusters**, returning to "
        f"**{revisited_clusters(extended_labels)}** of them, against "
        f"**{core_episodes} episodes** and "
        f"**{revisited_clusters(core_labels)}** revisited for the core model."
    )
)

# %% [markdown]
# 当区段数等于簇数，而且没有一个簇被重新进入时，说明模型给每个月都分配了与相邻月份相同的簇，离开某种状态后就再也没有回去。实际上，它只是把日历切成了几个连续年代。核心模型却会再次进入旧状态，所以能把 2008 年和 2020 年两次危机过后的环境归为同一类。把三个价格指数、两个 GDP 序列、货币存量和就业人数这些带趋势的水平值放入面板，就会产生上述按年代分组的问题。核心面板恰恰是通过采用变化率来避免它的。轮廓系数反而会奖励这种分组，因为在它衡量距离的空间里，趋势面板中前后相接的几个年代确实相隔很远。
#
# 这个教训不只适用于本数据集。衡量分离程度的得分回答的是“这些组相距够远吗”，而状态模型需要回答“下次类似环境再出现时，这个标签能给我有用的信息吗”。这两个问题的答案未必一致。未经经济判断就拼出来的面板，正容易让二者分道扬镳。

# %% [markdown]
# <a id="the-two-partitions-drawn"></a>
#
# ### 画出两种划分
#
# 图中给出两个混合模型对同一批月份的归类概率。颜色越深，表示模型越确信该月属于相应的簇。


# %%
def plot_assignment_heatmap(probabilities: np.ndarray, dates: pd.DatetimeIndex, claim: str) -> None:
    # 中文说明
    # 以热力图绘出各月归入各簇的概率。
    """Draw per-month cluster assignment probabilities as a heatmap."""
    fig, ax = plt.subplots(figsize=style.FIGSIZE["single_wide"])
    image = ax.imshow(probabilities.T, aspect="auto", cmap="Blues", vmin=0, vmax=1)
    positions, labels = year_ticks(dates, every=4)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_yticks(range(probabilities.shape[1]))
    ax.set_yticklabels([f"Cluster {i}" for i in range(probabilities.shape[1])])
    # 显示文字：年份
    ax.set_xlabel("Year")
    # 显示文字：归类概率
    fig.colorbar(image, ax=ax, shrink=0.8, label="Assignment probability")
    style.add_message_title(ax, claim)
    # 显示文字：一张热力图，每行代表一个簇，每列代表一个月，以颜色深浅表示归入该簇的概率。
    style.show_with_alt(
        fig,
        "A heatmap with one row per cluster and one column per month, shaded by assignment "
        "probability.",
    )


# %%
plot_assignment_heatmap(
    core_probabilities, macro_df.index, "The core model returns to conditions it has seen before"
)

# %%
plot_assignment_heatmap(
    extended_probabilities, extended_df.index, "The extended model never returns to a cluster"
)

# %% [markdown]
# <a id="clustering-the-indicators-rather-than-the-months"></a>
#
# ## 给指标本身聚类
#
# 此前我们一直在给月份分组。同样的方法也可以用来给列分组，回答另一个问题：哪些指标携带着相同的信息？Ward 连接法每次挑出合并后使组内方差增加最少的两组，将它们合为一组，逐步构成一棵树。
#
# **共表型相关系数（cophenetic correlation）**衡量这棵树在多大程度上保留了构树时所用的距离。对每一对对象，先读出它们在树上首次汇合的高度，再计算这些高度与各对对象原始距离之间的相关系数。得分接近一，说明这棵树忠实地概括了距离矩阵；得分低则表示它强加给数据的层次结构缺乏依据。
#
# 下面构建两棵树。它们回答的问题不同，共表型相关系数也不能互相替代。第一棵树对各列指标进行聚类，图中的块状结构说的就是它；第二棵树则对月份进行聚类。

# %%
column_distances = pdist(extended_df.T)
column_linkage = linkage(column_distances, method="ward")
column_cophenetic, _ = cophenet(column_linkage, column_distances)

month_distances = pdist(extended_df)
month_linkage = linkage(month_distances, method="ward")
month_cophenetic, _ = cophenet(month_linkage, month_distances)

# 显示文字：指标聚类树的共表型相关系数为 **`{column_cophenetic:.2f}`**，月份聚类树的为 **`{month_cophenetic:.2f}`**，可与常用的参考阈值 `{MIN_COPHENETIC}` 比较。
display(
    Markdown(
        f"Cophenetic correlation is **{column_cophenetic:.2f}** for the tree over the "
        f"indicators and **{month_cophenetic:.2f}** for the tree over the months, against a "
        f"conventional bar of {MIN_COPHENETIC}."
    )
)

# %%
fig, ax = plt.subplots(figsize=style.FIGSIZE["single_tall"])
dendrogram(
    column_linkage,
    labels=extended_df.columns.tolist(),
    orientation="right",
    ax=ax,
    color_threshold=0,
    link_color_func=lambda _: COLORS["neutral"],
)
# 显示文字：Ward 连接距离
ax.set_xlabel("Ward linkage distance")
ax.tick_params(axis="y", labelsize=6)
# 显示文字：同一利差的两个名称最先合并，距离为零
# 显示文字：对标准化后的指标列采用 Ward 连接法聚类
style.add_message_title(
    ax,
    "The two names for the same spread merge first, at zero distance",
    subtitle="Ward linkage over the standardized indicator columns",
)
# 显示文字：面板各列的横向树状图。一对指标在左边缘合并，几乎看不出枝长。不同期限的美国国债收益率与带趋势的水平序列分别形成另两组，而 VIX 和首次申领失业救济人数一直独立到最后一次合并。
style.show_with_alt(
    fig,
    "A horizontal dendrogram of the panel's columns. One pair joins at the left edge with "
    "no visible branch length; the Treasury maturities and the trending level series form "
    "two further groups, and the VIX and initial claims stand apart until the last merge.",
)

# %%
first_merge_distance = float(column_linkage[0, 2])
merged_first = [extended_df.columns[int(i)] for i in column_linkage[0, :2]]
# 显示文字：树上最先合并的是 ``{merged_first[0]}`` 和 ``{merged_first[1]}``，距离为 **`{first_merge_distance:.1e}`**。
display(
    Markdown(
        f"The first merge the tree makes is `{merged_first[0]}` with `{merged_first[1]}`, at "
        f"a distance of **{first_merge_distance:.1e}**."
    )
)

# %% [markdown]
# 距离为零的一次合并，意味着这两列其实是同一列的两份拷贝，聚类树在考虑其他关系之前就发现了它们。再往上，可以辨认出几组有明确含义的指标：主要体现趋势的时间序列、中短期限的美国国债收益率、与失业指标聚在一起的收益率曲线形状指标，以及最后才在最大距离处与其他类别合并的 VIX 和首次申领失业救济人数。最后这一组是整个面板中唯一能以危机演变速度发生变化的部分。因此，主成分分析把前两个方向用来解释趋势和长期利率水平，到第三、第四个方向才轮到这组指标。
#
# 聚类树本身不能替你决定选哪些指标。它能指出哪些列重复；至于重复的两列该留哪一列，要根据数据本身无法回答的问题来定：这列代表什么，以及需要决策时，它是否已经公布？

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# - **选择水平值还是变化率是首要决策。** 它远不止是一个预处理细节。如果让带趋势的水平值参与聚类，时间的流逝就会成为方差的主导方向，最终得到的其实是冠上了经济名称的日历分段。
# - **分离得分无法代替验证。** 轮廓系数回答的是各组在拟合所使用的空间里是否相隔较远。分组是否具有经济含义是另一个问题；统计连续区段并检查模型是否曾经重新进入某个簇，是一种成本很低的检验方法。
# - **序列更多，信息未必更多。** 九个期限的美国国债收益率、用两种名称保存的同一利差和两种 GDP 指标，放在一张面板里仍然只有少数几个独立的变化方向。主成分和层次聚类树都直接揭示了这一点。
# - **给簇起名字，就提出了一项需要依据的判断。** 混合模型只负责划分。这里每一个经济名称都来自人工设定的阈值规则；更换规则，同一组划分就可能得到不同的名称。
# - **用模型从未见过的信息检验状态。** 这些状态是在没有使用市场行情的情况下拟合出来的，因此股票波动率和回撤可以提供独立检验。检验只通过了一半：按波动率排列的顺序有合理的经济解释；但最深的回撤出现在一个因危机已经发生才获得相应名称的状态中。
# - **撰写结论之前，先扰动拟合条件。** 换一个随机初值，或将样本缩短三个月，分组就足以发生变化，命名规则分配的状态名称也随之改变。应把这项结果与主结果一起报告；一个轻微扰动就被推翻的故事，原本就没有得到数据的支持。
#
# **已知局限。** FRED 提供的是修订后的数值，因此这里的数值在各自标注的历史日期都尚不可得。混合模型没有状态转移结构，也没有时间概念，并不会偏好让相邻月份沿用同一个标签；这里的长区段来自指标变化缓慢，而非模型设计。面板始于 2002 年，只包括一次严重衰退、一次大流行和一段通胀时期。每种环境的重复次数都太少，无法推断它多久重现一次，这也正是扰动检验表中结果不稳定的直接原因。命名规则的阈值是针对 2002 年以后的美国经济设定的，不能直接移用到其他国家或时代。
#
# **下一步**：第 1 章最后讨论研究流程要具备哪些条件，才能经受住这类变化。从第 6 章起将介绍向前滚动估计。借助这种方法，描述历史的市场状态标签才能成为策略在当时可以据以行动的标签。
