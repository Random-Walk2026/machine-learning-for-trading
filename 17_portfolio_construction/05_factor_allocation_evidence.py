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
# <a id="which-return-sources-actually-diversify-each-other"></a>
#
# # 哪些收益来源真正能够相互分散风险
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
# 资产配置者需要有可供选择的收益来源。考察一个候选来源时，仅看它过去是否赚取过溢价还不够，更值得问的是：当其他来源赚不到溢价时，它能否赚取溢价？本笔记本使用 AQR 和 Kenneth French 数据库近一个世纪的因子收益，梳理已发表的相关证据。
#
# 这里区分三个容易混淆的问题。第一，文献已经检验过数百个候选因子，按与之相称的证据门槛判断，一个因子的溢价是否真实存在？第二，两个因子能否相互分散风险，样本中观察到的这种关系是否另有依据？第三，当投资组合最需要收益时，因子能否提供收益？对于第三个问题，现有证据只能描述观察到的情况，无法据此作出检验。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 计算因子平均收益率经序列相关修正的 t 统计量，并根据文献已尝试的候选因子数量，选取适当的门槛作出判断。
# - 衡量两个因子在不同资产类别中的相关性，并区分哪些相关关系有结构性解释，哪些没有。
# - 解读危机窗口表，并理解为何事后选定的一组窗口不能用来检验任何假设。
# - 以因子的发表日期为界拆分其历史，准确说明发表后表现较弱能证明什么、不能证明什么。
#
# <a id="book-reference"></a>
#
# ## 教材对应内容
# 第 17 章第 17.4 节（定义基准配置方法）。
#
# <a id="prerequisites"></a>
#
# ## 先修知识
#
# - 无。本篇全部数据均来自 AQR 和 Fama-French 已发布的序列，无须使用案例研究的数据。

# %% [markdown]
# <a id="data-requirements"></a>
#
# ## 数据要求
#
# <a id="fama-french-data-automatic"></a>
#
# ### Fama-French 数据（自动获取）
# 首次使用时自动从 Kenneth French 数据库获取数据。
#
# <a id="aqr-data-one-time-download-required"></a>
#
# ### AQR 数据（须下载一次）
# 运行本笔记本前，必须先下载一次 AQR 因子数据：
#
# ```python
# from ml4t.data.providers import AQRFactorProvider
# AQRFactorProvider.download()  # Downloads ~50MB of Excel files from AQR
# ```
#
# <!-- ml4t-zh-fence:15d19eb3f4bab42d -->
# **代码注释（中文对照）**
#
# - 第 2 行：从 AQR 下载约 50MB 的 Excel 文件
# <!-- /ml4t-zh-fence -->
#
# 两种数据来源均可免费用于学术与研究用途。

# %% [markdown]
# <a id="setup"></a>
#
# ## 准备工作

# %%
# 中文说明
# 因子配置的证据：用已发表的因子收益评估分散化效果。
"""Factor Allocation Evidence - assess diversification across published factor returns."""

import importlib
import logging
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
import structlog
from plotly.subplots import make_subplots
from scipy import stats

from utils import DATA_DIR
from utils.style import COLORS, ml4t_diverging, show_plotly_with_alt

structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.WARNING))

# 数据提供程序包会导入可选的 Oanda 代码，其 Python 3.14 语法警告与这里的因子数据提供程序无关。只在导入该可选包时抑制相关警告。
with warnings.catch_warnings():
    warnings.simplefilter("ignore", SyntaxWarning)
    provider_module = importlib.import_module("ml4t.data.providers")

AQRFactorProvider = provider_module.AQRFactorProvider
FamaFrenchProvider = provider_module.FamaFrenchProvider


# %% [markdown]
# <a id="what-each-setting-decides"></a>
#
# ### 各项设置决定什么
#
# 这里无须选择日期范围：每种因子的可用历史完全取决于发布方已公布的数据。不同因子的历史并不相同，图中需要明确展示这种差异。
#
# 真正需要选择的是证据门槛。下文设定两个阈值：常规阈值假定只检验了一个假设，较高阈值针对已在广泛候选空间内进行搜索的文献。二者何时适用，是第二部分讨论的主题。

# %% tags=["parameters"]
DISCOVERY_T_THRESHOLD = 3.0
CONVENTIONAL_T_THRESHOLD = 2.0

# %% [markdown]
# <a id="initialize-data-providers"></a>
#
# ## 初始化数据提供程序
#
# 后面所有数据来自两个提供方。AQR Capital Management 以 Excel 工作簿发布长历史及跨资产序列；Kenneth French 数据库发布美国股票三因子、五因子和六因子序列。

# %%
try:
    aqr = AQRFactorProvider(data_path=DATA_DIR / "factors" / "aqr")
except FileNotFoundError as err:
    raise RuntimeError(
        "AQR factor data is required for this notebook. Run AQRFactorProvider.download() first."
    ) from err

# 重新获取 French 源数据压缩包，让本次留有签名记录的运行实际经过下载和解析流程，以免认证的只是本地旧缓存。已下载的 AQR 工作簿是预先指定的标准输入，在证据包中单独核对。
ff = FamaFrenchProvider(cache_path=DATA_DIR / "factors" / "fama-french", use_cache=False)

# 显示文字：AQR：`{len(aqr.list_categories())}` 个类别，`{len(aqr.list_datasets())}` 个数据集
print(f"AQR:    {len(aqr.list_datasets())} datasets in {len(aqr.list_categories())} categories")
# 显示文字：French：`{len(ff.list_categories())}` 个类别，`{len(ff.list_datasets())}` 个数据集
print(f"French: {len(ff.list_datasets())} datasets in {len(ff.list_categories())} categories")

# %% [markdown]
# 核对数据提供方看似琐碎，却有实际意义：本笔记本合并了多个来源，它们的历史跨度和命名惯例不同。先验证覆盖范围，可以避免后来因样本期间错位得出过强的结论。

# %% [markdown]
# <a id="load-core-factor-data"></a>
#
# ## 加载核心因子数据
#
# 分析使用以下主要因子数据集：
#
# 1. **Fama-French 因子**：FF3、FF5、动量（1926 年至今）
# 2. **AQR 股票因子**：QMJ 和 BAB
# 3. **跨资产**：VME（1972 年至今）、TSMOM（1985 年至今）
# 4. **长历史**：Century of Factor Premia（《一个世纪的因子溢价》，当前数据版本覆盖 1926-2024 年）

# %%
# Fama-French 核心因子
ff3 = ff.fetch("ff3")  # 市场、SMB、HML、RF
ff5 = ff.fetch("ff5")  # 新增 RMW、CMA
mom = ff.fetch("mom")  # 动量因子

# 对各来源仅取数一次，并按共同的月度时间戳连接数据表。
ff4 = ff3.join(mom, on="timestamp", how="inner")
ff6 = ff5.join(mom, on="timestamp", how="inner")

# 显示文字：三因子：`{len(ff3):,}` 个月，`{ff3['timestamp'].min():%Y-%m}` 至 `{ff3['timestamp'].max():%Y-%m}`
print(
    f"Three-factor:  {len(ff3):,} months, "
    f"{ff3['timestamp'].min():%Y-%m} to {ff3['timestamp'].max():%Y-%m}"
)
# 显示文字：五因子：`{len(ff5):,}` 个月
print(f"Five-factor:   {len(ff5):,} months")
# 显示文字：动量：`{len(mom):,}` 个月
print(f"Momentum:      {len(mom):,} months")

# %%
# AQR 因子（如有）
qmj = aqr.fetch("qmj_factors")
bab = aqr.fetch("bab_factors")
vme = aqr.fetch("vme_factors")
tsmom = aqr.fetch("tsmom")
century = aqr.fetch("century_premia")

for label, frame in (
    ("Quality minus junk", qmj),
    ("Betting against beta", bab),
    ("Value and momentum everywhere", vme),
    ("Time-series momentum", tsmom),
    ("Century of factor premia", century),
):
    # 显示文字：`{label:<32}`，共 `{len(frame):>6,}` 个月
    print(f"{label:<32} {len(frame):>6,} months")
# 显示文字：最长的历史序列延伸至 `{century['timestamp'].max():%Y-%m}`
print(f"Longest history runs through {century['timestamp'].max():%Y-%m}")

# %% [markdown]
# <a id="return-units-and-conventions"></a>
#
# ## 收益率单位与惯例
#
# 此处各因子序列均为**以小数表示的月收益率**：百分之一即当月收益 1%。需要了解两种提供程序如何实现这个口径，因为将百分数和小数混用会在没有提示的情况下使数值相差一百倍。
#
# - `FamaFrenchProvider` 在取数时，将以百分数发布的 French 原始数据除以一百。
# - `AQRFactorProvider` 原样返回文件中的数值，这些数据本来就以小数表示。
#
# 这些都是**当前版本已发表的研究序列**。提供方可修订数据、回填历史或延长序列。观测时间戳表示收益所属月份，不能说明投资者当时何日取得了最终版本的数据。因此本文给出历史证据，并非基于各时点当时可见数据的回测。
#
# **术语**：
# - `Mkt-RF`：市场超额收益率（市场收益率减去无风险利率）
# - `HML`、`SMB`、`MOM`：多空因子组合（本身已是超额收益率）
# - 缺失值：在全部计算中通过 `dropna()` 排除

# %%
# 转为 pandas 以便分析（提供程序返回 Polars）
ff3_pd = ff3.to_pandas().set_index("timestamp")
mom_pd = mom.to_pandas().set_index("timestamp")
ff4_pd = ff4.to_pandas().set_index("timestamp")

# 合理性检查：核实采用小数单位（若提供程序有误则报错）
for col in ["Mkt-RF", "HML", "SMB", "MOM"]:
    if col in ff4_pd.columns:
        median_abs = ff4_pd[col].dropna().abs().median()
        assert median_abs < 0.20, (
            f"{col}: median |r| = {median_abs:.2f} suggests percent units (provider bug)"
        )

# 显示文字：合并后的 French 面板：`{len(ff4_pd):,}` 个月，`{ff4_pd.index.min():%Y-%m}` 至 `{ff4_pd.index.max():%Y-%m}`
print(
    f"Combined French panel: {len(ff4_pd):,} months, "
    f"{ff4_pd.index.min():%Y-%m} to {ff4_pd.index.max():%Y-%m}"
)

# %% [markdown]
# 教学笔记本值得保留单位检查，因为因子数据集经常混用百分数和小数。若这种错误悄然混入，就会严重扭曲后续各项夏普比率和 t 统计量。

# %% [markdown]
# <a id="reference-data-nber-recessions"></a>
#
# ## 参考数据：NBER 衰退期
#
# 来源：美国全国经济研究所（NBER）商业周期测定委员会（https://www.nber.org/research/data/us-business-cycle-expansions-and-contractions)。这份静态清单收录截至 2020 年经济收缩的 NBER 衰退期；未来如有新衰退，需要显式更新数据源。

# %%
# NBER 衰退日期（从峰值到谷底）
RECESSIONS = [
    ("1929-08-01", "1933-03-01"),  # 大萧条
    ("1937-05-01", "1938-06-01"),  # 1937 年衰退
    ("1945-02-01", "1945-10-01"),  # 第二次世界大战后
    ("1948-11-01", "1949-10-01"),  # 1948 年衰退
    ("1953-07-01", "1954-05-01"),  # 1953 年衰退
    ("1957-08-01", "1958-04-01"),  # 1957 年衰退
    ("1960-04-01", "1961-02-01"),  # 1960 年衰退
    ("1969-12-01", "1970-11-01"),  # 1969 年衰退
    ("1973-11-01", "1975-03-01"),  # 石油危机
    ("1980-01-01", "1980-07-01"),  # 1980 年衰退
    ("1981-07-01", "1982-11-01"),  # 80 年代初期衰退
    ("1990-07-01", "1991-03-01"),  # 1990 年衰退
    ("2001-03-01", "2001-11-01"),  # 互联网泡沫破裂
    ("2007-12-01", "2009-06-01"),  # 全球金融危机
    ("2020-02-01", "2020-04-01"),  # 新冠疫情（COVID-19）
]

# 供详细分析的主要危机期间
CRISES = {
    "1987 Black Monday": ("1987-10-01", "1987-10-31"),
    "1998 LTCM": ("1998-08-01", "1998-10-31"),
    "2000-02 Dot-com": ("2000-03-01", "2002-10-31"),
    "2008-09 GFC": ("2007-10-01", "2009-03-31"),
    "2020 COVID": ("2020-02-01", "2020-03-31"),
    "2022 Inflation": ("2022-01-01", "2022-10-31"),
}

# %% [markdown]
# ---
#
# <a id="part-1-a-century-of-factor-performance"></a>
#
# # 第一部分：一个世纪的因子表现
#
# <a id="are-factor-premia-real"></a>
#
# ## 因子溢价真实存在吗？
#
# 对因子投资最有力的质疑之一是，那些溢价可能只是研究者在 1963-1990 年这段期间数据挖掘的产物。AQR 的 **Century of Factor Premia（一个世纪的因子溢价）** 数据集以始于 1926 年的历史回应这一点，其中相当大一部分数据早于这些因子在学术文献中的发表时间。
#
# > “价值与动量溢价在早于其被发现的数据中就已存在，
# > 这一事实提供了很有说服力的发表前证据。”——Ilmanen 等（2021）
#
# **重要区分**：这里指“发现前”或“发表前”的证据。若严格按研究流程定义，“样本外”
# 要求在查看任何数据前预先登记策略。这里的证据较强，是因为它较少受到事后挑选窗口的影响。

# %% [markdown]
# 整本笔记本使用固定配色，让读者在不同图中都能凭颜色认出同一因子。当一张图同时展示的因子超过五个时，只用颜色突出其中一个，其余均用中性色。读者无法同时记住八种颜色，要求读者这样做的图也就没人会读。

# %%
factor_colors = {
    "Mkt-RF": COLORS["blue"],
    "HML": COLORS["copper"],
    "SMB": COLORS["neutral"],
    "MOM": COLORS["amber"],
    "Value": COLORS["copper"],
    "Momentum": COLORS["amber"],
    "Carry": COLORS["positive"],
    "Defensive": COLORS["slate"],
}

labels = {
    "Mkt-RF": "Market (Mkt-RF)",
    "HML": "Value (HML)",
    "SMB": "Size (SMB)",
    "MOM": "Momentum (MOM)",
    "RMW": "Profitability (RMW)",
    "CMA": "Investment (CMA)",
    "QMJ": "Quality (QMJ)",
    "BAB": "Low-Vol (BAB)",
    "TSMOM": "Trend (TSMOM)",
}

# %%
cum_returns = (1 + ff4_pd[["Mkt-RF", "HML", "SMB", "MOM"]]).cumprod()
terminal_growth = cum_returns.iloc[-1]

fig = go.Figure()

for col in ["Mkt-RF", "MOM", "HML", "SMB"]:
    fig.add_trace(
        go.Scatter(
            x=cum_returns.index,
            y=cum_returns[col],
            name=labels.get(col, col),
            line=dict(color=factor_colors[col], width=2),
            hovertemplate="%{x|%Y-%m}<br>%{y:.2f}x<extra></extra>",
        )
    )

# %% [markdown]
# <a id="add-recession-context"></a>
#
# ### 加入衰退背景
#
# 用衰退阴影帮助区分长期复利增长与危机期表现。

# %%
# 添加衰退期间的阴影带
for start, end in RECESSIONS:
    start_dt = datetime.strptime(start, "%Y-%m-%d")
    end_dt = datetime.strptime(end, "%Y-%m-%d")
    if start_dt >= cum_returns.index.min():
        fig.add_vrect(
            x0=start_dt,
            x1=end_dt,
            fillcolor=COLORS["silver_muted"],
            opacity=0.35,
            layer="below",
            line_width=0,
        )

wealth_tick_values = [0.25, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1_000]
wealth_tick_text = [f"{value:g}x" for value in wealth_tick_values]
# 显示文字：月份
# 显示文字：初始 1 美元的净值（对数刻度）
fig.update_layout(
    title=(
        f"Market and momentum dominate long-run factor wealth<br><sup>Growth of $1 in "
        f"published long-short factor returns, {cum_returns.index.min():%Y-%m} to "
        f"{cum_returns.index.max():%Y-%m}; log scale; shaded bands are NBER recessions</sup>"
    ),
    xaxis_title="Month",
    yaxis_title="Growth of $1 (log scale)",
    yaxis_type="log",
    yaxis=dict(tickmode="array", tickvals=wealth_tick_values, ticktext=wealth_tick_text),
    legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
    hovermode="x unified",
    height=500,
)

# 显示文字：四条起始资金为一美元的净值路径，采用对数纵轴，时间从 1920 年代延伸至今，分别表示市场、动量、价值与规模因子，阴影标示衰退期。
show_plotly_with_alt(
    fig,
    "Four growth-of-one-dollar paths on a logarithmic axis from the 1920s to the present, for the market, momentum, value and size factors, with recessions shaded.",
)

# %% [markdown]
# <a id="what-the-wealth-paths-establish"></a>
#
# ### 财富路径能说明什么
#
# 市场、价值、规模和动量序列都是已发表的多空研究组合。全历史财富路径显示历史收益的数量级，不等于可实现的投资者收益。后面的推断和分期对比将检验表面溢价在统计上是否显著，以及 SMB 在 1981 年发表之后是否减弱。
#
# > **重要**：这里记录的是**多空因子组合收益率**，不是可直接交易的
# > 策略。上面的累计收益图呈现理论财富路径，
# > 假设满足：(1) 完美再平衡，(2) 零交易成本，(3) 杠杆
# > 容量无限，(4) 空头仓位不产生融资成本。实际
# > 实施因子策略时存在显著滑点、融资
# > 成本和容量限制。应将这些数据用作已发表因子
# > 收益的证据，不能照字面将该净值轨迹视作可投资结果。

# %%
# 显示文字：在 French 各序列共有的历史区间，一美元在未扣减任何成本下的增长：
print("Growth of one dollar over the shared French history, gross of everything:")
for name, value in sorted(terminal_growth.items(), key=lambda item: -item[1]):
    print(f"  {name:<8} ${value:>12,.0f}")

# %% [markdown]
# 这些数量级展示了微弱的月度优势经过长期复利会产生怎样的结果，也揭示了将长期因子图误读为可实现收益的危险。这里没有扣除空头融资、换手、容量限制或税收的影响。序列是纸面研究构造，而一些因子赖以取得收益的换手越高，纸面结果与可投资版本的差距恰恰会越大。

# %% [markdown]
# <a id="century-of-factor-premia-pre-publication-evidence"></a>
#
# ## 一个世纪的因子溢价：发表前证据
#
# AQR 的“Century of Factor Premia”数据集提供了因子发现前的溢价证据。大量数据（1926-1963 年）早于这些因子的学术发表，因而较不容易受到事后挑选窗口的影响。
#
# 注意：“发现前”在这里比“样本外”更准确。真正的样本外检验要求研究者在查看任何数据之前预先登记策略。

# %%
century_pd = century.to_pandas().set_index("timestamp")
century_columns = [
    "All asset classes Value",
    "All asset classes Momentum",
    "All asset classes Carry",
    "All asset classes Defensive",
]
assert set(century_columns) <= set(century_pd.columns)
century_factors = century_pd[century_columns].dropna()
cum_century = (1 + century_factors).cumprod()

# 显示文字：世纪因子面板：共同覆盖 `{len(century_factors):,}` 个月，`{century_factors.index.min():%Y-%m}` 至 `{century_factors.index.max():%Y-%m}`
print(
    f"Century panel: {len(century_factors):,} common months, "
    f"{century_factors.index.min():%Y-%m} to {century_factors.index.max():%Y-%m}"
)

# %% [markdown]
# 所选的四列都是汇总所有资产类别的序列，每列将相应因子的选股子策略和宏观子策略合并。采用这些聚合列而非各地区变体，使图上只有四条线而非四十条，且易于比较：每条都把同一个因子定义应用于同一组市场。

# %%
fig = go.Figure()

for col in cum_century.columns:
    short_name = col.removeprefix("All asset classes ")
    fig.add_trace(
        go.Scatter(
            x=cum_century.index,
            y=cum_century[col],
            name=short_name,
            line=dict(color=factor_colors[short_name], width=2),
            hovertemplate="%{x|%Y-%m}<br>%{y:.2f}x<extra></extra>",
        )
    )

# 显示文字：月份
# 显示文字：初始 1 美元的净值（对数刻度）
fig.update_layout(
    title=(
        "Four aggregate premia persist across the Century sample"
        f"<br><sup>AQR published factor returns, {cum_century.index.min():%Y-%m} to "
        f"{cum_century.index.max():%Y-%m}; pre-publication history is not a "
        "preregistered holdout</sup>"
    ),
    xaxis_title="Month",
    yaxis_title="Growth of $1 (log scale)",
    yaxis_type="log",
    legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
    height=500,
)
# 显示文字：以对数纵轴绘制“一个世纪的因子溢价”数据中价值、动量、持有收益（carry）和防御四个聚合因子各自的一美元净值路径。期末全部远高于一美元，动量最高。价值和 carry 自约 2010 年以来大致横盘。
show_plotly_with_alt(
    fig,
    "Four growth-of-one-dollar paths on a logarithmic axis for the value, momentum, carry and defensive aggregates of the Century of Factor Premia data, each ending far above one, momentum highest, with value and carry roughly flat since about 2010.",
)

# %% [markdown]
# ---
#
# <a id="part-1-summary-what-a-premium-in-the-long-history-is-evidence-of"></a>
#
# ## 第一部分小结：长期历史中的溢价能证明什么
#
# 在可追溯至 1926 年、且大部分早于因子发表的数据中，价值、动量、carry 与防御因子都显示出正溢价。这使“结果来自事后选择窗口”的解释更难成立，长历史证据直接回应的就是这一项质疑。
#
# 它说明收益数据中确实存在扣费前溢价。从毛溢价到配置者实际取得的收益之间，还隔着四项未由已发表研究序列衡量的因素：持有该组合的换手成本、空头融资成本、组合自身交易开始影响成交价格时的容量，以及再平衡时机和公司行为造成的拖累。第 16 章对第一项建模，第 18 章衡量第三项。
#
# ---

# %% [markdown]
# ---
#
# <a id="part-2-statistical-rigor-do-factors-pass-significance-tests"></a>
#
# # 第二部分：统计严谨性——因子能通过显著性检验吗？
#
# 常规显著性阈值假设仅检验了一个假设。已发表的因子多达数百种，能发表的又通常是跨过某项门槛的候选。因此，评判这些因子时，常规阈值并不合适。
#
# Harvey、Liu 和 Zhu（2016）主张提高门槛，理由是：一个领域若已遍历庞大的搜索空间，对其中任何单项发现都应要求更高的证据标准。他们的结论十分直截了当：
#
# > “金融经济学中，大多数被宣称成立的研究发现很可能是错的。”
#
# 使用下文的较高阈值时，请注意以下四点，以免用错统计量：
#
# 1. 它适用于**平均收益率**的 t 统计量。夏普比率的显著性涉及另一种统计量，服从不同的分布。
# 2. 这是针对横截面因子发现提出的建议，无意充当普遍的统计推断定律。
# 3. 阈值应多高取决于尝试过多少个候选。一次预先登记的单独检验，与遍历数百种候选的搜索，无须使用相同的门槛。
# 4. 此处的 t 统计量使用 Newey-West 修正。月度因子收益存在自相关，未经修正的标准误差会偏小。


# %% [markdown]
# <a id="the-t-statistic-the-threshold-applies-to"></a>
#
# ### 阈值适用的 t 统计量
#
# 用 Newey-West 修正的平均超额收益率 t 统计量。月度因子收益具有序列依赖，未经修正的标准误差会低估不确定性，进而系统性夸大 t 统计量。


# %%
def calculate_mean_return_tstat(returns, periods_per_year=12):
    # 中文说明
    # 计算 Harvey 检验所用的 Newey-West 修正平均收益率 t 统计量。
    """Calculate the Newey-West mean-return t-statistic used in the Harvey test."""
    if hasattr(returns, "values"):
        returns = returns.values
    returns = returns[~np.isnan(returns)]

    n = len(returns)
    if n < 12:
        return {"mean_tstat": np.nan, "mean_return": np.nan, "nw_se_monthly": np.nan}

    mean_ret = np.mean(returns)

    # 选择 Newey-West 滞后阶数
    max_lag = int(np.floor(4 * (n / 100) ** (2 / 9)))
    max_lag = max(1, min(max_lag, n // 4))

    # 计算 Newey-West 异方差与自相关一致（HAC）方差
    resid = returns - mean_ret
    gamma_0 = np.sum(resid**2) / n

    gamma_sum = 0
    for j in range(1, max_lag + 1):
        weight = 1 - j / (max_lag + 1)  # Bartlett 核
        gamma_j = np.sum(resid[j:] * resid[:-j]) / n
        gamma_sum += 2 * weight * gamma_j

    nw_var = (gamma_0 + gamma_sum) / n
    nw_se = np.sqrt(max(nw_var, 1e-10))

    mean_tstat = mean_ret / nw_se if nw_se > 0 else 0

    # 年化处理：mean_return 按 periods_per_year 缩放，nw_se 保留月频口径。统计推断使用基于月度数据计算的 mean_tstat，不用年化标准误差。
    return {
        "mean_tstat": mean_tstat,
        "mean_return": mean_ret * periods_per_year,
        "nw_se_monthly": nw_se,
    }


# %% [markdown]
# <a id="sharpe-ratio-uncertainty"></a>
#
# ### 夏普比率的不确定性
#
# 夏普比率的 t 统计量与 Harvey 阈值所对应的统计量**不同**。下方近似先将月频估计值及其标准误差一起转换成年化单位，再针对收益自相关扩大不确定性。这是便于核查的 Lo 式诊断，并非 Lo（2002）的完整协方差表达式。


# %%
def compute_autocorrelation_adjustment(returns, max_lag: int) -> tuple[list[float], float]:
    autocorrs = []
    for k in range(1, max_lag + 1):
        if len(returns) > k + 1:
            rho_k = np.corrcoef(returns[:-k], returns[k:])[0, 1]
            autocorrs.append(np.clip(rho_k, -0.95, 0.95))
        else:
            autocorrs.append(0.0)

    lr_var_factor = 1.0
    for k, rho_k in enumerate(autocorrs, start=1):
        weight = 1 - k / (max_lag + 1)
        lr_var_factor += 2 * weight * rho_k
    return autocorrs, max(lr_var_factor, 0.1)


# %% [markdown]
# 在夏普比率函数内复用自相关调整，使统计假设保持清晰，又不至于把代码全部塞进一个过大的单元。


# %%
def calculate_sharpe_stats(returns, periods_per_year=12):
    # 中文说明
    # 计算经过序列相关调整的年化夏普比率统计量。
    """Calculate annualized Sharpe statistics with a serial-correlation adjustment."""
    if hasattr(returns, "values"):
        returns = returns.values
    returns = returns[~np.isnan(returns)]

    n = len(returns)
    monthly_mean = np.mean(returns)
    monthly_std = np.std(returns, ddof=1)
    mean_ret = monthly_mean * periods_per_year
    std_ret = monthly_std * np.sqrt(periods_per_year)
    monthly_sharpe = monthly_mean / monthly_std if monthly_std > 0 else 0
    sharpe = monthly_sharpe * np.sqrt(periods_per_year)

    max_lag = int(np.floor(4 * (n / 100) ** (2 / 9)))
    max_lag = max(1, min(max_lag, n // 4))
    autocorrs, lr_var_factor = compute_autocorrelation_adjustment(returns, max_lag)
    se_monthly = np.sqrt((1 + 0.5 * monthly_sharpe**2) / n)
    se_sharpe = se_monthly * np.sqrt(lr_var_factor * periods_per_year)
    sharpe_tstat = sharpe / se_sharpe if se_sharpe > 0 else 0

    ci_lower = sharpe - 1.96 * se_sharpe
    ci_upper = sharpe + 1.96 * se_sharpe
    p_value = 2 * stats.norm.sf(abs(sharpe_tstat))
    mean_stats = calculate_mean_return_tstat(returns, periods_per_year)
    rho1 = autocorrs[0] if autocorrs else 0.0

    return {
        "sharpe": sharpe,
        "sharpe_tstat": sharpe_tstat,
        "t_stat": mean_stats["mean_tstat"],
        "p_value": p_value,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "ann_return": mean_ret,
        "ann_vol": std_ret,
        "n_months": n,
        "autocorr": rho1,
        "lr_var_factor": lr_var_factor,
        "sharpe_se": se_sharpe,
    }


# %% [markdown]
# <a id="maximum-drawdown"></a>
#
# ### 最大回撤
#
# 用于计算从峰值至谷底回撤的简易函数。


# %%
def calculate_max_drawdown(returns):
    # 中文说明
    # 根据收益率序列计算最大回撤。
    """Calculate maximum drawdown from return series."""
    if hasattr(returns, "values"):
        returns = returns.values
    returns = returns[~np.isnan(returns)]
    cum_returns = np.cumprod(1 + returns)
    rolling_max = np.maximum.accumulate(cum_returns)
    drawdowns = cum_returns / rolling_max - 1
    return np.min(drawdowns)


# %% [markdown]
# <a id="compute-factor-statistics"></a>
#
# ### 计算因子统计量
#
# 对 Fama-French 与 AQR 的所有可用因子应用统计函数。

# %%
# 计算各因子的统计量
factor_stats = {}

# 统计推断使用每项 French 因子各自来源的完整可用历史。经内连接得到的 FF4 面板仅适合比较共同历史区间。
for col in ["Mkt-RF", "HML", "SMB"]:
    factor_stats[col] = calculate_sharpe_stats(ff3_pd[col].dropna())
factor_stats["MOM"] = calculate_sharpe_stats(mom_pd["MOM"].dropna())

# FF5 新增因子（只转换一次，随后复用）
ff5_pd = ff5.to_pandas().set_index("timestamp")
for col in ["RMW", "CMA"]:
    if col in ff5_pd.columns:
        factor_stats[col] = calculate_sharpe_stats(ff5_pd[col].dropna())

# AQR 因子
if qmj is not None:
    qmj_pd = qmj.to_pandas().set_index("timestamp")
    if "USA" in qmj_pd.columns:
        factor_stats["QMJ"] = calculate_sharpe_stats(qmj_pd["USA"].dropna())
    elif "Global" in qmj_pd.columns:
        factor_stats["QMJ"] = calculate_sharpe_stats(qmj_pd["Global"].dropna())

if bab is not None:
    bab_pd = bab.to_pandas().set_index("timestamp")
    if "USA" in bab_pd.columns:
        factor_stats["BAB"] = calculate_sharpe_stats(bab_pd["USA"].dropna())
    elif "Global" in bab_pd.columns:
        factor_stats["BAB"] = calculate_sharpe_stats(bab_pd["Global"].dropna())

# %%
stats_df = pd.DataFrame(factor_stats).T
stats_df["significant_conventional"] = stats_df["t_stat"] > CONVENTIONAL_T_THRESHOLD
stats_df["significant_harvey"] = stats_df["t_stat"] > DISCOVERY_T_THRESHOLD
# 显示文字：平均收益统计量超过常规阈值 `{CONVENTIONAL_T_THRESHOLD}` 的因子：`{len(stats_df)}` 个中有 `{int(stats_df['significant_conventional'].sum())}` 个
print(
    f"Clear the conventional bar of {CONVENTIONAL_T_THRESHOLD}: "
    f"{int(stats_df['significant_conventional'].sum())} of {len(stats_df)} factors"
)
# 显示文字：平均收益统计量超过 Harvey 阈值 `{DISCOVERY_T_THRESHOLD}` 的因子：`{len(stats_df)}` 个中有 `{int(stats_df['significant_harvey'].sum())}` 个
print(
    f"Clear the Harvey bar of {DISCOVERY_T_THRESHOLD}:       "
    f"{int(stats_df['significant_harvey'].sum())} of {len(stats_df)} factors"
)
factor_order = ["Mkt-RF", "MOM", "HML", "RMW", "CMA", "QMJ", "BAB", "SMB"]
factor_order = [f for f in factor_order if f in factor_stats]

# %% [markdown]
# Harvey 阈值直接用于平均收益率的 t 统计量。柱高超过三，即通过保守的因子发现筛选。悬停文字另显示年化夏普比率，作为经济效应大小的独立诊断。

# %%
fig = go.Figure()
fig.add_trace(
    go.Bar(
        x=[labels.get(factor, factor) for factor in factor_order],
        y=[factor_stats[factor]["t_stat"] for factor in factor_order],
        marker_color=[
            COLORS["blue"]
            if factor_stats[factor]["t_stat"] > DISCOVERY_T_THRESHOLD
            else COLORS["neutral"]
            for factor in factor_order
        ],
        customdata=np.array([[factor_stats[factor]["sharpe"]] for factor in factor_order]),
        hovertemplate="<b>%{x}</b><br>Mean t (NW): %{y:.2f}<br>Annualized Sharpe: "
        "%{customdata[0]:.2f}<extra></extra>",
    )
)
fig.add_hline(y=DISCOVERY_T_THRESHOLD, line_dash="dash", line_color=COLORS["amber"], line_width=2)
fig.add_hline(
    y=CONVENTIONAL_T_THRESHOLD, line_dash="dot", line_color=COLORS["neutral"], line_width=2
)
fig.add_hline(y=0, line_color=COLORS["neutral"], line_width=1)

# 显示文字：已发表的因子组合
# 显示文字：平均收益率的 t 统计量（Newey-West）
fig.update_layout(
    title=(
        "Two thresholds, and the factors that fall between them"
        f"<br><sup>Newey-West t-statistics on mean monthly returns. Dotted line: the conventional "
        f"threshold of {CONVENTIONAL_T_THRESHOLD:.0f}. Dashed line: Harvey's discovery threshold "
        f"of {DISCOVERY_T_THRESHOLD:.0f}. Bars between them clear the first and not the second. "
        "Histories differ by factor.</sup>"
    ),
    xaxis_title="Published factor portfolio",
    yaxis_title="Mean-return t-statistic (Newey-West)",
    showlegend=False,
    height=450,
)

# 显示文字：各因子平均月收益的 Newey-West t 统计量柱状图。点线表示常规阈值二，虚线表示因子发现阈值三，越过较高阈值的柱使用彩色。
show_plotly_with_alt(
    fig,
    "Bars of the Newey-West t-statistic on each factor's mean monthly return, with a dotted line at the conventional threshold of two and a dashed line at the discovery threshold of three; bars clearing the higher line are coloured.",
)

# %% [markdown]
# <a id="test-the-smb-decay-claim-directly"></a>
#
# ### 直接检查 SMB 衰减的说法
#
# 全样本 SMB 统计量不能证明发表后发生衰减。以 1981 年的发表年份为分界，可将两个时期并列呈现，但这仍是明确的事后描述。

# %%
smb_returns = ff3_pd["SMB"].dropna()
smb_periods = {
    "Pre-1981": smb_returns[smb_returns.index < "1981-01-01"],
    "1981-present": smb_returns[smb_returns.index >= "1981-01-01"],
}
smb_period_stats = {name: calculate_sharpe_stats(values) for name, values in smb_periods.items()}

fig = go.Figure(
    go.Bar(
        x=list(smb_period_stats),
        y=[stats["ann_return"] * 100 for stats in smb_period_stats.values()],
        marker_color=[COLORS["blue"], COLORS["neutral"]],
        text=[f"t = {stats['t_stat']:.2f}" for stats in smb_period_stats.values()],
        textposition="outside",
        hovertemplate="<b>%{x}</b><br>Annualized mean: %{y:.2f}%<br>%{text}<extra></extra>",
    )
)
fig.add_hline(y=0, line_color=COLORS["neutral"], line_width=1)
# 显示文字：样本期间
# 显示文字：年化平均收益率（%）
fig.update_layout(
    title=(
        "The size premium's two halves differ across its publication year"
        "<br><sup>Annualized mean monthly return; labels show Newey-West t-statistics; "
        "ex-post period split</sup>"
    ),
    xaxis_title="Sample period",
    yaxis_title="Annualized mean return (%)",
    height=420,
)
# 显示文字：两根柱分别展示规模因子在 1981 年以前以及自 1981 年起的年化平均收益率，并各自标注 Newey-West t 统计量。
show_plotly_with_alt(
    fig,
    "Two bars of annualized mean return for the size factor, before and from 1981, each labelled with its Newey-West t-statistic.",
)

# %%
for period, period_stats in smb_period_stats.items():
    # 显示文字：`{period:<14}` 年化均值 `{period_stats['ann_return']:>7.1%}`，t 统计量 `{period_stats['t_stat']:>5.2f}`
    print(
        f"{period:<14} annualized mean {period_stats['ann_return']:>7.1%}   "
        f"t-statistic {period_stats['t_stat']:>5.2f}"
    )

# %% [markdown]
# 分界点是因子的发表年份，选择它时我们已知此后发生了什么。因此，此对比属于两段历史的描述，无法检验成因，至少有三种同样说得通的解释。可能是溢价公开后被套利消除；可能是四十年间市场因其他原因发生变化；也可能前半段估计碰巧偏高，后半段反而更接近真实水平，此时所谓“衰减”只是划线位置造成的表象。
#
# 要区分这些解释，还需要当前划分所欠缺的要素：事前就有理由预期断点应出现在该日期而非其他日期。

# %% [markdown]
# ---
#
# <a id="part-3-value-and-momentum-everywhere"></a>
#
# # 第三部分：无处不在的价值与动量
#
# Asness、Moskowitz 和 Pedersen（2013）记录了价值与动量溢价，不仅见于美国股票，也见于**全球 8 种不同资产类别**。这一结果削弱了针对仅研究美国股票因子的“单一市场数据挖掘”质疑。
#
# > “我们在八个不同的市场和资产类别中，
# > 均发现一致的价值与动量收益溢价。”——Asness、Moskowitz 和 Pedersen（2013）

# %%
vme_pd = vme.to_pandas().set_index("timestamp")
# 显示文字：价值与动量面板：`{len(vme_pd):,}` 个月，`{len(vme_pd.columns)}` 条序列
print(f"Value-and-momentum panel: {len(vme_pd):,} months, {len(vme_pd.columns)} series")

# %% [markdown]
# 将 AQR VME 的列名后缀（`VALLS_VME_XX90`、`MOMLS_VME_XX90`）映射为显示标签。`EQ`、`FX`、`FI`、`COM` 用于跨资产分组；`US90`、`UK90`、`ROE90`、`JP90` 用于地区股票分组。

# %%
asset_class_map = {
    "US90": "US Equities",
    "UK90": "UK Equities",
    "ROE90": "Europe ex-UK",
    "JP90": "Japan",
    "EQ": "All Equities",
    "FX": "Currencies",
    "FI": "Fixed Income",
    "COM": "Commodities",
}
vme_stats = []

# %% [markdown]
# 汇总价值和动量的一行（“Everywhere”）使用配套的 `VAL` / `MOM` 两列，覆盖范围不局限于任何单一资产类别。

# %%
if "VAL" in vme_pd.columns and "MOM" in vme_pd.columns:
    val_data = vme_pd["VAL"].dropna()
    mom_data = vme_pd["MOM"].dropna()
    if len(val_data) > 12 and len(mom_data) > 12:
        common_idx = val_data.index.intersection(mom_data.index)
        val_stats = calculate_sharpe_stats(val_data.loc[common_idx])
        mom_stats = calculate_sharpe_stats(mom_data.loc[common_idx])
        corr = val_data.loc[common_idx].corr(mom_data.loc[common_idx])
        vme_stats.append(
            {
                "Asset Class": "EVERYWHERE",
                "Value SR": val_stats["sharpe"],
                "Value t": val_stats["t_stat"],
                "Momentum SR": mom_stats["sharpe"],
                "Momentum t": mom_stats["t_stat"],
                "Val-Mom Corr": corr,
                "Common Months": len(common_idx),
            }
        )

# %%
# 然后按资产类别逐项添加。
for suffix, display_name in asset_class_map.items():
    val_col = f"VALLS_VME_{suffix}"
    mom_col = f"MOMLS_VME_{suffix}"
    assert val_col in vme_pd.columns and mom_col in vme_pd.columns
    val_data = vme_pd[val_col].dropna()
    mom_data = vme_pd[mom_col].dropna()
    common_idx = val_data.index.intersection(mom_data.index)
    assert len(common_idx) > 12
    val_stats = calculate_sharpe_stats(val_data.loc[common_idx])
    mom_stats = calculate_sharpe_stats(mom_data.loc[common_idx])
    vme_stats.append(
        {
            "Asset Class": display_name,
            "Value SR": val_stats["sharpe"],
            "Value t": val_stats["t_stat"],
            "Momentum SR": mom_stats["sharpe"],
            "Momentum t": mom_stats["t_stat"],
            "Val-Mom Corr": val_data.loc[common_idx].corr(mom_data.loc[common_idx]),
            "Common Months": len(common_idx),
        }
    )

# %%
assert len(vme_stats) == 9
vme_df = pd.DataFrame(vme_stats)
class_corr = vme_df.loc[vme_df["Asset Class"] != "EVERYWHERE", "Val-Mom Corr"]
median_vme_corr = float(class_corr.median())
min_vme_corr = float(class_corr.min())
max_vme_corr = float(class_corr.max())

# %% [markdown]
# 跨资产的比较比任何单一地区更重要。下图将经济效应大小（夏普比率）与分散化指标（相关系数）分开显示。

# %% [markdown]
# 双面板：左侧为各资产类别的夏普比率，右侧为价值与动量的相关系数。

# %%
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=("Annualized Sharpe", "Value-Momentum Correlation"),
)

# %% [markdown]
# 左图并列绘制价值因子与动量因子的夏普比率条形。

# %%
_ = fig.add_trace(
    go.Bar(
        x=vme_df["Asset Class"],
        y=vme_df["Value SR"],
        name="Value",
        marker_color=factor_colors["Value"],
    ),
    row=1,
    col=1,
)
_ = fig.add_trace(
    go.Bar(
        x=vme_df["Asset Class"],
        y=vme_df["Momentum SR"],
        name="Momentum",
        marker_color=factor_colors["Momentum"],
    ),
    row=1,
    col=1,
)

# %% [markdown]
# 右图绘制价值与动量的相关系数。蓝色表示负相关（可分散风险），红色表示正相关。

# %%
_ = fig.add_trace(
    go.Bar(
        x=vme_df["Asset Class"],
        y=vme_df["Val-Mom Corr"],
        name="Correlation",
        marker_color=[
            COLORS["negative"] if value > 0 else COLORS["blue"] for value in vme_df["Val-Mom Corr"]
        ],
        showlegend=False,
    ),
    row=1,
    col=2,
)

# %%
fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"], row=1, col=2)
fig.update_layout(
    title=(
        "Value and momentum are negatively correlated in every asset class"
        "<br><sup>Monthly published long-short returns, before any implementation cost</sup>"
    ),
    barmode="group",
    height=480,
    legend=dict(yanchor="top", y=0.99, xanchor="right", x=0.45),
)
# 显示文字：资产类别
fig.update_xaxes(title_text="Asset class", tickangle=-30)
# 显示文字：年化夏普比率
fig.update_yaxes(title_text="Annualized Sharpe ratio", row=1, col=1)
# 显示文字：相关系数
_ = fig.update_yaxes(title_text="Correlation", range=[-1, 1], row=1, col=2)

# %%
# 显示文字：按资产类别绘制两幅图。左图并列展示价值与动量的年化夏普比率，右图是二者的相关系数，右侧所有条形均低于零。
show_plotly_with_alt(
    fig,
    "Two panels by asset class: annualized Sharpe ratios for value and momentum side by side on the left, and their correlation on the right, every bar on the right below zero.",
)

# %%
everywhere_corr = float(vme_df.loc[vme_df["Asset Class"] == "EVERYWHERE", "Val-Mom Corr"].iloc[0])
# 显示文字：各子策略中价值与动量的相关系数：
print("Value-momentum correlation across the sleeves:")
print(f"  lowest  {min_vme_corr:+.2f}")
# 显示文字：中位数 `{median_vme_corr:+.2f}`
print(f"  median  {median_vme_corr:+.2f}")
print(f"  highest {max_vme_corr:+.2f}")
# 显示文字：汇总全部资产类别的结果：`{everywhere_corr:+.2f}`
print(f"  pooled across everything: {everywhere_corr:+.2f}")

# %% [markdown]
# <a id="the-diversification-benefit"></a>
#
# ### 分散化的收益
#
# 一个关键发现是，在所示每组 VME 子策略中，**价值与动量均负相关**。这带来潜在的分散化收益，但已发布的多空收益未扣除读者实际实施时的成本，也未体现其约束。
#
# 这种负相关有其机制：两个策略按构造几乎会买入相反的东西。价值策略买入价格已下跌、按某个基本面比率衡量变得便宜的资产；动量策略买入近期上涨的资产。一项资产刚刚下跌，同一条信息会驱使价值组合买入、动量组合剔除。于是，当其中一方得到回报时，另一方往往得不到。
#
# 这是一个结构性解释，价值超过单纯的样本相关系数。在一段样本上量出的负相关可能只是抽样噪声；如果负相关背后有其内在原因，它便更可能持续。

# %% [markdown]
# ---
#
# <a id="part-4-factor-correlations-and-diversification"></a>
#
# # 第四部分：因子相关性与分散化

# %% [markdown]
# 计算相关系数需要各条序列在相同月份都有观测，因此下方面板仅保留所有序列共同有历史数据的窗口。它由最短序列决定，使最长序列损失数十年历史，这是实实在在的代价。另一种做法是让相关矩阵的不同元素各自使用不同样本，结果将很难相互比较。

# %%
combined_pl = ff6.select(["timestamp", "Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM"]).with_columns(
    pl.col("timestamp").cast(pl.Datetime("us"))
)

# 将 AQR 因子加入共同期间面板。
if qmj is not None and "USA" in qmj.columns:
    qmj_usa = qmj.select([pl.col("timestamp"), pl.col("USA").alias("QMJ")]).with_columns(
        pl.col("timestamp").cast(pl.Datetime("us"))
    )
    combined_pl = combined_pl.join(qmj_usa, on="timestamp", how="full", coalesce=True)

if bab is not None and "USA" in bab.columns:
    bab_usa = bab.select([pl.col("timestamp"), pl.col("USA").alias("BAB")]).with_columns(
        pl.col("timestamp").cast(pl.Datetime("us"))
    )
    combined_pl = combined_pl.join(bab_usa, on="timestamp", how="full", coalesce=True)

# 筛选共同期间（1972 年起）并删除空值
combined_pl = combined_pl.filter(pl.col("timestamp") >= pl.date(1972, 1, 1)).drop_nulls()

# 显示文字：八因子共同面板：`{len(combined_pl):,}` 个月，`{combined_pl['timestamp'].min():%Y-%m}` 至 `{combined_pl['timestamp'].max():%Y-%m}`
print(
    f"Common eight-factor panel: {len(combined_pl):,} months, "
    f"{combined_pl['timestamp'].min():%Y-%m} to {combined_pl['timestamp'].max():%Y-%m}"
)

# 只为计算相关性和可视化而转换为 pandas
combined_data = combined_pl.to_pandas().set_index("timestamp")

# %%
# 计算共同期间内的因子相关矩阵。
corr_matrix = combined_data.corr()

# 创建显示标签
corr_labels = {col: labels.get(col, col) for col in corr_matrix.columns}
corr_display = corr_matrix.copy()
corr_display.index = [corr_labels.get(c, c) for c in corr_display.index]
corr_display.columns = [corr_labels.get(c, c) for c in corr_display.columns]

# %% [markdown]
# 遮蔽重复的上三角，并采用以零为中心、范围固定的发散色标。

# %%
corr_plot = corr_display.mask(np.triu(np.ones(corr_display.shape, dtype=bool), k=1))
corr_text = corr_plot.apply(
    lambda column: column.map(lambda value: "" if pd.isna(value) else f"{value:.2f}")
)
fig = go.Figure(
    go.Heatmap(
        z=corr_plot.to_numpy(),
        x=corr_plot.columns,
        y=corr_plot.index,
        text=corr_text.to_numpy(),
        texttemplate="%{text}",
        colorscale=ml4t_diverging(),
        zmin=-1,
        zmax=1,
        zmid=0,
        colorbar=dict(title="Correlation"),
        hovertemplate="%{y} vs %{x}<br>Correlation: %{z:.2f}<extra></extra>",
    )
)

# %% [markdown]
# 添加直接说明结论的标题，并显式指定图形尺寸。

# %%
_ = fig.update_layout(
    title=(
        "Pairwise correlations among the factors, over their shared history"
        "<br><sup>Pairwise correlations over the window in which all factors have history</sup>"
    ),
    height=560,
    margin=dict(l=135, r=90, b=120),
    xaxis_title="Factor",
    yaxis_title="Factor",
)

# 显示文字：八个因子在共同窗口的下三角相关热力图，各单元格标示数值，采用以零为中心的发散色标。
show_plotly_with_alt(
    fig,
    "Lower-triangle correlation heatmap of eight factors over their shared window, each cell labelled, on a diverging scale centred at zero.",
)

# %%
# 显示文字：共同窗口内美国股票价值因子与动量因子的相关系数：`{corr_matrix.loc['HML', 'MOM']:+.2f}`
print(
    "Value against momentum, US equity factors over the shared window: "
    f"{corr_matrix.loc['HML', 'MOM']:+.2f}"
)
# 显示文字：汇总所有 VME 资产类别后，同一对因子的相关系数：`{everywhere_corr:+.2f}`
print(f"The same pair pooled across all VME asset classes: {everywhere_corr:+.2f}")

# %% [markdown]
# <a id="key-correlation-insights"></a>
#
# ### 如何解读主要相关关系
#
# 1. **价值与动量**：热力图上方的两行并列给出美国股票估计和跨资产估计。两者均为负，但数值不同。跨资产证据的增量正在于此：只在单一市场成立的关系，可能只是那个市场的特点；若在八个市场均成立，这种解释就难以令人信服。
#
# 2. **质量（QMJ）和低波动（BAB）与市场的关系**：要区分三种性质。*多空*只说明组合同持多头和空头；*金额中性*说明两边资金规模相等；*贝塔中性*说明两边的市场敞口相互抵消。当两条腿的贝塔不同时，金额相等无法保证贝塔中性。BAB 的构造目标是第三种：对低贝塔一腿加杠杆至贝塔为一，对高贝塔一腿降杠杆至贝塔为一，再持有方向相反的两腿，使*估计*净贝塔按构造为零。由于这些贝塔用过去收益估计且会变化，实际敞口仍可偏离零。下三角中的相关系数说明各因子在该窗口内与市场的联动程度。相关系数经过双方波动率缩放，与贝塔不同，因此这些数值支持的是联动关系的描述；用于估计敞口的则是 `01_portfolio_metrics` 对收益序列所做的回归。

# %% [markdown]
# ---
#
# <a id="part-5-crisis-performance-who-provides-crisis-alpha"></a>
#
# # 第五部分：危机中的表现——谁能提供“危机阿尔法”？
#
# 组合其他部分亏损时仍赚钱的因子，比只在平静市场中取得相同溢价的因子对配置者更有价值，因为它能帮助投资者在危机中继续持有整体组合。**危机阿尔法**指在股票市场回撤期间取得正收益。
#
# 以下窗口是事后选取的。它们能描述历史上的联动，却无法证明因子能够为未来危机提供保险。

# %%
# 计算危机期间收益
crisis_factors = ["Mkt-RF", "HML", "SMB", "MOM"]
if "QMJ" in combined_data.columns:
    crisis_factors.append("QMJ")
if "BAB" in combined_data.columns:
    crisis_factors.append("BAB")

crisis_returns = {}
for crisis_name, (start, end) in CRISES.items():
    start_dt = pd.to_datetime(start)
    end_dt = pd.to_datetime(end)

    mask = (combined_data.index >= start_dt) & (combined_data.index <= end_dt)
    crisis_data = combined_data[mask]

    if len(crisis_data) > 0:
        crisis_returns[crisis_name] = {}
        for col in crisis_factors:
            if col in crisis_data.columns:
                data = crisis_data[col].dropna()
                if len(data) > 0:
                    cum_ret = (1 + data).prod() - 1
                    crisis_returns[crisis_name][col] = cum_ret

crisis_df = pd.DataFrame(crisis_returns).T

# %%
tsmom_pd = tsmom.to_pandas().set_index("timestamp")
assert "TSMOM" in tsmom_pd.columns
for crisis_name, (start, end) in CRISES.items():
    tsmom_crisis = tsmom_pd.loc[pd.to_datetime(start) : pd.to_datetime(end), "TSMOM"].dropna()
    if len(tsmom_crisis) > 0:
        crisis_df.loc[crisis_name, "TSMOM"] = (1 + tsmom_crisis).prod() - 1

# %% [markdown]
# 用色彩区分收益正负的热力图，展示危机期模式，无须为七种因子分配七种类别色。空白格表示该因子的历史尚未开始。

# %%
available_factors = [
    f for f in ["Mkt-RF", "MOM", "HML", "QMJ", "BAB", "TSMOM", "SMB"] if f in crisis_df.columns
]
crisis_plot = crisis_df[available_factors].rename(columns=labels) * 100
tsmom_positive = int((crisis_df["TSMOM"].dropna() > 0).sum())
tsmom_observed = int(crisis_df["TSMOM"].notna().sum())

fig = go.Figure(
    go.Heatmap(
        z=crisis_plot.to_numpy(),
        x=crisis_plot.columns,
        y=crisis_plot.index,
        text=np.round(crisis_plot.to_numpy(), 1),
        texttemplate="%{text:.1f}%",
        colorscale=ml4t_diverging(),
        zmid=0,
        colorbar=dict(title="Return (%)"),
        hovertemplate="%{y}<br>%{x}: %{z:.1f}%<extra></extra>",
    )
)

# %%
# 显示文字：已发表的因子组合
# 显示文字：选定的危机窗口
fig.update_layout(
    title=(
        "Trend following was positive in most of these chosen windows"
        "<br><sup>Cumulative monthly returns over windows chosen after the fact; blanks predate "
        "a factor's history</sup>"
    ),
    xaxis_title="Published factor portfolio",
    yaxis_title="Selected crisis window",
    height=520,
    margin=dict(l=105, r=75, b=100),
)
# 显示文字：因子累计收益热力图，每个具名危机窗口占一行，每个因子占一列。红色表示亏损，蓝色表示盈利；因子历史尚未开始的位置留空。
show_plotly_with_alt(
    fig,
    "Heatmap of cumulative factor return, one row per named crisis window and one column per factor, red for losses and blue for gains, with blank cells where a factor's history had not begun.",
)

# %% [markdown]
# **解读**：危机期间的表现让相关性与溢价具有
# 切实的经济意义。若一个因子平时能以不错速度复利增长，却恰好在其余组合承压时失效，它在配置中的价值便会大打折扣。

# %% [markdown]
# <a id="crisis-performance-observations"></a>
#
# ### 危机表现观察
#
# 1. **市场（Mkt-RF）**：按这里的危机定义，市场收益大幅为负。
#
# 2. **动量（MOM）**：表现不一。有些事件中提供了危机阿尔法，但在 2009 年趋势猛烈反转时经历了著名的“动量崩盘”。
#
# 3. **价值（HML）**：危机期间通常为负，因为便宜的股票变得更便宜。2020 年的新冠疫情暴跌对价值策略尤为不利。
#
# 4. **质量（QMJ）**：危机收益因事件而异。热力图可看出何时符合历史上常说的“避险资金涌向高质量资产”，何时不符合。
#
# 5. **趋势（TSMOM）**：在大多数有数据的危机窗口里，这条已发表的聚合序列为正，但并非全部。历史始于 1985 年，无法衡量更早的危机。

# %% [markdown]
# ---
#
# <a id="part-6-risk-and-return-in-one-view"></a>
#
# # 第六部分：在同一张图中观察风险与收益

# %% [markdown]
# <a id="summary-helper"></a>
#
# ### 汇总辅助函数
#
# 最后一张图使用相同的数值行结构汇集 French 与 AQR 来源。


# %%
def append_summary_row(
    summary_stats: list[dict[str, object]],
    factor: str,
    source: str,
    returns: pd.Series,
    stats_dict: dict[str, float],
) -> None:
    # 中文说明
    # 为一个因子序列追加一行数值摘要。
    """Append one numeric summary row for a factor series."""
    summary_stats.append(
        {
            "Factor": labels.get(factor, factor),
            "Source": source,
            "Period": f"{returns.index.min():%Y}-{returns.index.max():%Y}",
            "Ann. Return": stats_dict["ann_return"],
            "Ann. Volatility": stats_dict["ann_vol"],
            "Sharpe Ratio": stats_dict["sharpe"],
            "t-statistic": stats_dict["t_stat"],
            "Max Drawdown": calculate_max_drawdown(returns),
            "Skewness": returns.skew(),
            "Months": len(returns),
        }
    )


# %%
# 构建综合汇总表
summary_stats = []

# Fama-French 因子
for factor in ["Mkt-RF", "HML", "SMB", "MOM"]:
    if factor in factor_stats:
        source_data = mom_pd if factor == "MOM" else ff3_pd
        returns = source_data[factor].dropna()
        s = factor_stats[factor]

        append_summary_row(summary_stats, factor, "French", returns, s)

# FF5 新增因子（ff5_pd 已在上文转换）
for factor in ["RMW", "CMA"]:
    if factor in factor_stats:
        returns = ff5_pd[factor].dropna()
        s = factor_stats[factor]

        append_summary_row(summary_stats, factor, "French", returns, s)

# AQR 因子
for factor, data in [("QMJ", qmj), ("BAB", bab)]:
    if data is not None and factor in factor_stats:
        data_pd = data.to_pandas().set_index("timestamp")
        col = "USA" if "USA" in data_pd.columns else data_pd.columns[0]
        returns = data_pd[col].dropna()
        s = factor_stats[factor]

        append_summary_row(summary_stats, factor, "AQR", returns, s)

summary_df = pd.DataFrame(summary_stats).set_index("Factor")
label_positions = {
    "Market (Mkt-RF)": "middle left",
    "Momentum (MOM)": "top center",
    "Value (HML)": "top center",
    "Size (SMB)": "bottom center",
    "Profitability (RMW)": "top right",
    "Investment (CMA)": "bottom right",
    "Quality (QMJ)": "top right",
    "Low-Vol (BAB)": "top center",
}

# %% [markdown]
# 用标示名称的风险－收益图取代重复铺列的摘要数据。因子历史的起点不同，这些比较仍属历史性描述。

# %%
fig = go.Figure(
    go.Scatter(
        x=summary_df["Ann. Volatility"] * 100,
        y=summary_df["Ann. Return"] * 100,
        mode="markers+text",
        text=summary_df.index,
        textposition=[label_positions[label] for label in summary_df.index],
        marker=dict(
            size=12,
            color=[
                COLORS["blue"] if value > DISCOVERY_T_THRESHOLD else COLORS["neutral"]
                for value in summary_df["t-statistic"]
            ],
        ),
        customdata=summary_df[["Sharpe Ratio", "t-statistic", "Max Drawdown", "Period"]],
        hovertemplate=(
            "<b>%{text}</b><br>Annualized return: %{y:.1f}%<br>Annualized volatility: "
            "%{x:.1f}%<br>Sharpe: %{customdata[0]:.2f}<br>Mean t (NW): "
            "%{customdata[1]:.2f}<br>Max drawdown: %{customdata[2]:.1%}<br>Period: "
            "%{customdata[3]}<extra></extra>"
        ),
    )
)
# 显示文字：年化波动率（%）
# 显示文字：年化平均收益率（%）
fig.update_layout(
    title=(
        "Annualized return against volatility for eight published factors"
        "<br><sup>Published monthly factor returns; blue markers clear the discovery "
        "threshold; "
        "sample histories differ</sup>"
    ),
    xaxis_title="Annualized volatility (%)",
    yaxis_title="Annualized mean return (%)",
    height=500,
    margin=dict(l=75, r=75, b=80),
    showlegend=False,
)
# 显示文字：八个因子的散点图，横轴为年化波动率，纵轴为年化平均收益率。各点标有名称，并依据其 t 统计量是否跨过发现阈值着色。
show_plotly_with_alt(
    fig,
    "Scatter of eight factors, annualized volatility against annualized mean return, each point labelled, coloured by whether its t-statistic clears the discovery threshold.",
)

# %%
# 显示文字：各资产类别内分别计算的价值因子与动量因子相关系数的中位数：`{median_vme_corr:+.2f}`
print(f"Median value-momentum correlation across asset classes: {median_vme_corr:+.2f}")
# 显示文字：平均收益跨过发现阈值的因子数：`{len(stats_df)}` 个中有 `{int(stats_df['significant_harvey'].sum())}` 个
print(
    f"Factor means clearing the discovery threshold: "
    f"{int(stats_df['significant_harvey'].sum())} of {len(stats_df)}"
)
# 显示文字：趋势跟踪取得正收益的危机窗口数：`{tsmom_observed}` 个中有 `{tsmom_positive}` 个
print(f"Crisis windows in which trend following was positive: {tsmom_positive} of {tsmom_observed}")

# %% [markdown] tags=["results"]
# <a id="what-this-run-produced"></a>
#
# ### 本次运行得出了什么
#
# 上文产生这些数字的图上方列出了三个计数。第一，平均月收益经自相关修正后，t 统计量跨过常规阈值 2 的因子有几个；第二，跨过 Harvey 发现阈值 3 的有几个。两者之差展示了在这组因子上为多重检验提高门槛的代价。第三，在人工挑选的危机窗口中，趋势跟踪取得正收益的窗口有几个。
#
# 三项计数都未检验任何前瞻命题。每条序列都是已发表的研究组合，之所以进入文献，已经历过某种门槛筛选；所选的危机窗口也正是因为已知其中发生过危机才入选。

# %% [markdown]
# ---
#
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **两个有结构性理由负相关的因子，其配置价值超过两个各自夏普比率很高的因子。** 价值策略买入下跌的资产，动量策略买入上涨的资产，所以同一条信息能让某项资产进入一个组合、离开另一个。这种机制提供了样本外仍可能维持这种关系的理由，超出了单一相关系数估计所能说明的范围。
# 2. **相信一个已发表因子所需跨过的门槛，高于让它发表的门槛。** 数百种候选因子接受过检验，留存者已按阈值筛选，再以同一阈值评判它们便成了循环论证。提高至 Harvey 的发现门槛可检验这个问题。本篇因子中被淘汰的比例小于整个文献，这在意料之中，因为这里选的是该领域被重复验证最多的因子，并非从全部已发表因子中随机抽取。
# 3. **历史长并不自动等于证据强。** 所有序列都是当前版本的公开研究数据，提供方可修订或回填；收益也均未扣除融资、换手或实际配置会遇到的容量限制。
# 4. **事后选择的危机窗口无法检验保险效果。** 趋势跟踪在所示大多数窗口中取得正收益，但窗口正是因为经历过危机才被选中。了解这一历史事实有价值，却不能以此对下一次危机作前瞻断言。
# 5. **因子在发表后转弱，是值得记录的衰减现象，不能据此断定成因。** 按此划分，规模溢价在发表后确实较弱。究竟是发表造成的、市场变了，还是原始估计碰巧偏高，这些证据无法区分。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 各序列均为已发表的多空研究组合，展示实施成本前的收益。真正交付给配置者的收益要承受融资、卖空、换手与容量等因素的影响，本篇没有衡量这些项目。
# - 因子的历史长度不同。比较整个集合时，要么受限于最短的共同窗口，要么只能比较基于不同样本计算的统计量。两种做法都在本篇出现，各图注明所用口径。
# - 选择危机窗口、发表前后的分界日期时，已经知道后来发生的事。它们提供描述，无法构成前瞻检验。
#
# **下一篇：** [`06_hierarchical_risk_parity`](06_hierarchical_risk_parity.ipynb) 将上述相关结构读作一棵树，以此构建配置器，无须对矩阵求逆。教材第 17.4 节讨论基准配置方法与因子分散化。
#
# <a id="references"></a>
#
# ## 参考文献
#
# - Asness、Moskowitz 和 Pedersen（2013），《Value and Momentum Everywhere》（无处不在的价值与动量）
# - Harvey、Liu 和 Zhu（2016），《...and the Cross-Section of Expected Returns》（……与预期收益率的横截面）
# - Ilmanen 等（2021），《How Do Factor Premia Vary Over Time?》（因子溢价如何随时间变化？）
# - Moskowitz、Ooi 和 Pedersen（2012），《Time Series Momentum》（时间序列动量）
# - Lo（2002），《The Statistics of Sharpe Ratios》（夏普比率的统计性质）
#
# 完整参考文献以及数据图书馆和 AQR 的授权细节见本章正文。
