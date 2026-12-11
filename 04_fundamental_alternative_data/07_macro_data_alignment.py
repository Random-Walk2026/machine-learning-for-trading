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
# <a id="macro-data-alignment-multi-frequency-integration"></a>
#
# # 宏观数据对齐：整合不同发布频率的序列
#
# **第 4 章：基本面数据与另类数据**
# **Docker 镜像**：`ml4t`
# **对应小节**：第 4.3 节（不同资产类别的基本面）
#
# <a id="purpose"></a>
#
# ## 目的
#
# 上一本笔记本已确认，随书宏观面板采用自然日网格，从各序列标注的日期起向前沿用其数值。这样排列很方便，但直接回测会出错，因为宏观观测标记的是它所*衡量*的期间，并非*公布*日期。一月失业率标为一月一日，公众要到二月初才能看到。若直接读取网格，一月十五日的模型就在依据三周后才公布的数字交易。
#
# 本笔记本为每次观测补上发布日期，重建每日面板，让各日仅包含截至当时已经公布的数据；随后衡量新旧面板的差距，并在校正后构建特征。最后还会处理另一种前视偏差：最先公布的数字，往往不同于今天数据库里的修订值。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 学完本笔记本，你将能够：
#
# - 根据序列的发布频率，从观测日期标签还原它所衡量的期间。
# - 根据报告期末及发布时滞计算观测的公开日期，并说明时滞的依据。
# - 用向后查找的历史时点连接重建每日面板，使每个日期只包含当时已公布的信息，并量化原面板提前使用了多少天的信息。
# - 构建变化量、z 分数和状态分类等平稳化特征，让窗口长度按其名称所指的时间网格计数。
# - 比较同一序列初次发布值与修订后数值，并说明差异对回测的影响。
# - 将宏观面板连接到价格序列，同时保留真实交易日历，避免凭空产生交易日。
#
# <a id="prerequisites"></a>
#
# ## 先修知识
#
# - 了解随书面板的内容，见 [`06_fred_macro_eda`](06_fred_macro_eda.ipynb)。
# - 面板本身见 `python data/macro/download.py`，第 6 部分所用的首次发布版本面板见 `python data/macro/download_alfred.py`。
#
# <a id="cross-references"></a>
#
# ## 相关资料
#
# - **上游来源**：[`06_fred_macro_eda`](06_fred_macro_eda.ipynb)、`data/macro/download.py`
# - **后续示例**：`08_financial_features/04_fundamentals_macro_calendar.py`（宏观状态特征）
# - **相关示例**：[`09_onchain_fundamentals`](09_onchain_fundamentals.ipynb)（加密资产基本面）

# %%
# 中文说明
# 宏观数据对齐：为日频交易模型按历史信息时点整合多频率宏观数据。
"""Macro Data Alignment - align multi-frequency macro data for daily trading models with PIT correctness."""

import plotly.express as px
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from data import load_etfs, load_macro, load_macro_metadata
from data.macro.loader import load_macro_initial_release

# 导入 utils.style 后，在整个仓库中注册并默认启用 ML4T 的 Plotly 模板，包括配色、字体和背景。
from utils.style import COLORS, show_plotly_with_alt

# %% [markdown]
# 两个参数决定展示的内容，不影响计算方法。图表从 2020 年开始，能同时涵盖疫情冲击与紧缩周期。最后的价格连接选用流动性最强的美国股票 ETF，演示将宏观特征附到交易资产上的做法。

# %% tags=["parameters"]
VIZ_START = "2020-01-01"  # 各幅窗口图的起始日期
PRICE_SYMBOL = "SPY"  # 第 7 部分将宏观特征连接到的价格序列

# %% [markdown]
# <a id="1-two-dates-and-why-only-one-of-them-is-usable"></a>
#
# ## 1. 两个日期，哪一个可以用于回测？
#
# 每项宏观观测都对应一个**参考期**，即它衡量的那段时间，还对应一个**发布日期**，即统计机构向公众披露的那天。FRED 常用参考期第一天给观测标记日期，便于对齐序列，但那一天还没人知道该数值。
#
# 两个日期之差是**发布时滞**。首先要等参考期本身结束，其次要等机构收集并公布数据。两段时间都必须计入。

# %% [markdown]
# 下列滞后按从参考期**期末**起算的自然日数表示，这与各机构表述发布时间的口径相同。下一节会依发布频率另加参考期长度。把两部分分开，才能避免月度序列提前约四周出现。例如劳工统计局在次月第一个星期五公布上月就业报告，距上月末至多七天，距 FRED 标出的上月初却约有三十六天。
#
# **这些数值是发布日程的边界，并非逐次记录的实际发布日期。**「第一个星期五」「大约月中」规定的是一个范围，所以下面的时滞都取该范围偏晚的一端。宁可在面板中保守几天，也应避免偶尔提前一天，后者才会造成前视偏差。若要彻底消除近似误差，需使用历史档案为每项观测记录的版本日期，第 6 部分便采用它。本面板本身不带此项。

# %%
RELEASE_LAGS = {
    "icsa": 5,  # 每周初请失业金人数：周四公布截至前一个周六的一周数据，时滞固定。
    "walcl": 2,  # 美联储 H.4.1：周四下午公布周三的资产负债表
    "unrate": 7,  # 就业形势报告：次月首个周五，即月末后 1 至 7 天
    "payems": 7,
    "civpart": 7,
    "cpiaucsl": 18,  # CPI：次月 10 至 15 日
    "cpilfesl": 18,
    "indpro": 18,  # 工业产出 G.17：约在 15 至 17 日
    "m2sl": 28,  # 货币存量 H.6：第四个星期二
    "pcepi": 31,  # 个人收入与支出：约在次月末
    "gdp": 31,  # GDP 预估值：季末后第一个月的最后一周
    "gdpc1": 31,
}
# 日频市场序列按天计无需额外滞后，因为当日数值在当天傍晚公布。
DAILY_SERIES = [
    "dff",
    "dgs1",
    "dgs2",
    "dgs3",
    "dgs5",
    "dgs7",
    "dgs10",
    "dgs20",
    "dgs30",
    "t10y2y",
    "vixcls",
]

meta = load_macro_metadata()
lag_table = (
    meta.select("series", "description", "native_frequency")
    .filter(pl.col("series").is_in(list(RELEASE_LAGS)))
    .with_columns(
        lag_after_period_end=pl.col("series").replace_strict(RELEASE_LAGS, return_dtype=pl.Int32)
    )
    .sort("native_frequency", "lag_after_period_end")
)
lag_table

# %% [markdown]
# <a id="2-the-panel-as-shipped"></a>
#
# ## 2. 随书提供的原面板
#
# 第 3 部分将校正这个每日面板，动手前再看一下表的结构与日期标记惯例。月度序列每月第一天就显示新值，这是上述标记习惯造成的，并非数据本身在当日已知。

# %%
macro = load_macro().sort("timestamp")
# 显示文字：行数：`{len(macro):,}`　序列数：`{len(macro.columns) - 1}`
print(f"Rows: {len(macro):,}   Series: {len(macro.columns) - 1}")
# 显示文字：覆盖期：`{macro['timestamp'].min()}` 至 `{macro['timestamp'].max()}`
print(f"Span: {macro['timestamp'].min()} to {macro['timestamp'].max()}")

first_changes = (
    macro.select("timestamp", "cpiaucsl")
    .with_columns(changed=pl.col("cpiaucsl") != pl.col("cpiaucsl").shift(1))
    .filter(pl.col("changed") & (pl.col("timestamp").dt.year() == 2024))
    .select("timestamp", "cpiaucsl")
    .head(4)
)
# 显示文字：2024 年 CPI 出现新数值的日期：
print("The dates CPI takes a new value in 2024:")
first_changes

# %% [markdown]
# <a id="3-re-dating-an-observation-to-the-day-it-was-published"></a>
#
# ## 3. 将观测重新标到实际发布的日期
#
# 校正分三步，所需信息都可从现有面板及前述日程取得。先找出观测所属参考期，加上期间长度到达期末，再加发布时滞到达公布日。随后每日面板上的某日只有在该观测已公布时才可载入此值。
#
# 最后一步是**向后查找的历史时点连接**：对每日网格中的每一行，选取发布日期不晚于当日的最近一次观测。`join_asof` 一次遍历即可完成。这里更重要的是语义清楚，自己写嵌套循环很容易在报告期边界处留下细微错误。


# %% [markdown]
# 要从面板复原原始观测，需要找出向前填充何时开始携带一次新发布的数值。不同频率的处理方法不同。
#
# 月度、季度序列标在期间第一天，因此按月或季分组再取首行，可以找回每次发布，即使其数值碰巧与前一期相同。
#
# 周度序列标在机构选定的星期几，例如初请失业金人数标周六，美联储资产负债表标周三。日历库不知道该选哪天，要从数据中判断：一列最常在哪个星期几改变，那就是其标记日。选取每周的所有该日记录，就能每周保留一行，包括数值重复的周。这一点很重要，因为后面要算四周平均，是四个星期的平均，而非四个不同数值的平均。


# %%
def stamp_weekday(values: pl.Series, dates: pl.Series) -> int:
    # 中文说明
    # 周度序列的标记日是该数值最常发生变化的星期几。
    """The weekday a weekly series is stamped on: the one its value changes on most often."""
    changed = dates.filter(values.ne_missing(values.shift(1)))
    return int(changed.dt.weekday().mode().item())


def published_observations(panel: pl.DataFrame, series: str, frequency: str, lag: int):
    # 中文说明
    # 为 `series` 每次发布生成一行，记录参考期及对应的发布日期。
    """One row per release of `series`: its reference period, and the date it was published."""
    rows = panel.select(
        pl.col("timestamp").alias("stamped_on"), pl.col(series).alias("value")
    ).drop_nulls()
    period_length = {"monthly": "1mo", "quarterly": "1q"}.get(frequency)
    if period_length is None:
        # 周频：每逢标记日都取一行，即使与上周读数相同仍是本周的观测。日期标签已是该周的截止日。
        weekday = stamp_weekday(rows["value"], rows["stamped_on"])
        return (
            rows.filter(pl.col("stamped_on").dt.weekday() == weekday)
            .with_columns(period_end=pl.col("stamped_on"))
            .with_columns(published_on=pl.col("period_end").dt.offset_by(f"{lag}d"))
        )
    # 月频或季频：日期标为本期第一天，本期于下期开始前一天结束。
    return (
        rows.group_by(pl.col("stamped_on").dt.truncate(period_length).alias("period"))
        .agg(pl.col("stamped_on").min(), pl.col("value").first())
        .drop("period")
        .sort("stamped_on")
        .with_columns(
            period_end=pl.col("stamped_on").dt.offset_by(period_length).dt.offset_by("-1d")
        )
        .with_columns(published_on=pl.col("period_end").dt.offset_by(f"{lag}d"))
    )


# %% [markdown]
# 将此法用于 CPI，三列就能说清全部时间关系：月初标记的数值衡量整个月，到月底才完整，并在次月中旬左右公开。

# %%
cpi_releases = published_observations(macro, "cpiaucsl", "monthly", RELEASE_LAGS["cpiaucsl"])
cpi_releases.filter(pl.col("stamped_on").dt.year() == 2024).head(4)

# %% [markdown]
# 随后按历史时点连接，重建每日列。凡存在发布时滞的序列都如此处理，日频市场序列则直接沿用，因为它们的参考日与发布日期是同一天。


# %%
def point_in_time_panel(panel: pl.DataFrame, metadata: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 重建 `panel`，使每个日期仅带有截至当日已公布的观测。
    """Rebuild `panel` so each date carries only what had been published by that date."""
    frequency_of = dict(zip(metadata["series"], metadata["native_frequency"], strict=True))
    result = panel.select("timestamp", *DAILY_SERIES)

    for series, lag in RELEASE_LAGS.items():
        releases = published_observations(panel, series, frequency_of[series], lag).select(
            "published_on", pl.col("value").alias(series)
        )
        result = result.join_asof(
            releases.sort("published_on"),
            left_on="timestamp",
            right_on="published_on",
            strategy="backward",
        ).drop("published_on")
    return result


pit = point_in_time_panel(macro, meta)
# 显示文字：按历史时点重建的面板：`{pit.shape[0]:,}` 行 × `{pit.shape[1]}` 列
print(f"Point-in-time panel: {pit.shape[0]:,} rows x {pit.shape[1]} columns")
pit.select("timestamp", "cpiaucsl", "unrate", "gdp").tail(5)

# %% [markdown]
# <a id="how-much-look-ahead-the-shipped-panel-carried"></a>
#
# ### 随书面板究竟提前用了多少信息？
#
# 可以直接比较两个面板在同一天提供的最新观测分别有多旧。原面板给出标在当前参考期首日的观测，历史时点面板只给出实际已公布的最新观测。

# %%
comparison = (
    macro.select("timestamp", pl.col("cpiaucsl").alias("as_shipped"))
    .join(pit.select("timestamp", pl.col("cpiaucsl").alias("as_published")), on="timestamp")
    .drop_nulls()
    .with_columns(same=pl.col("as_shipped") == pl.col("as_published"))
)
# 显示文字：两个面板的 CPI 水平相同的日期占比：`{comparison['same'].mean():.1%}`
print(f"Dates where the two panels agree on the CPI level: {comparison['same'].mean():.1%}")

lead = (
    comparison.filter(pl.col("timestamp") >= pl.lit(VIZ_START).str.to_date())
    .select("timestamp", "as_shipped", "as_published")
    .unpivot(index="timestamp", variable_name="panel", value_name="cpi")
)
fig = px.line(
    lead.to_pandas(),
    x="timestamp",
    y="cpi",
    color="panel",
    color_discrete_map={"as_shipped": COLORS["copper"], "as_published": COLORS["blue"]},
    title="The shipped panel steps up seven weeks before the release it reports",
    labels={"timestamp": "Date", "cpi": "CPI index level", "panel": ""},
)
fig.update_layout(height=420, legend=dict(orientation="h", y=1.02, yanchor="bottom"))
# 显示文字：两条阶梯线展示 2020 年以来的 CPI 指数水平，一条取自随书面板，一条重新标到公布日。两者形状相同，但按公布日绘制的线每次约晚七周才迈上新台阶。
show_plotly_with_alt(
    fig,
    "Two staircase lines of the CPI index level from 2020, one from the panel as shipped and one re-dated to publication. They have the same shape and the published line steps up about seven weeks later at every step.",
)

# %% [markdown]
# 两条线是水平错开的同一条阶梯，错开的这段正是问题所在。模型从较早那条线读取任何数字，都会早于其公开时间。GDP 的参考期为一季度，偏移最大；每周初请失业金人数的偏移则最小。

# %%
staleness = []
for series, lag in RELEASE_LAGS.items():
    frequency = meta.filter(pl.col("series") == series)["native_frequency"][0]
    releases = published_observations(macro, series, frequency, lag)
    staleness.append(
        {
            "series": series,
            "frequency": frequency,
            "median_days_stamp_to_publication": int(
                (releases["published_on"] - releases["stamped_on"]).dt.total_days().median()
            ),
        }
    )
pl.DataFrame(staleness).sort("median_days_stamp_to_publication", descending=True)

# %% [markdown]
# <a id="4-features-with-windows-counted-on-the-grid-they-name"></a>
#
# ## 4. 构建特征，按窗口所指的网格计数
#
# 原始宏观水平值常有趋势，直接拟合会使模型学到趋势本身。常见处理包括计算一段窗口内的变化、相对于滚动窗口的 z 分数，以及按阈值划分经济状态。
#
# 先明确窗口的时间含义。本面板一行代表一个**自然**日，所以 252 行是 252 个自然日，即约八个月，而非这个数字通常代指的一个交易年。因此下文按自然日命名和计算所有窗口：一年 365 天，一季 90 天，一月 30 天。

# %%
CALENDAR_YEAR, CALENDAR_QUARTER, CALENDAR_MONTH = 365, 90, 30

features = pit.with_columns(
    # 收益率曲线：当前水平、季度动量、在过去一年取值中的相对位置。
    yield_curve_change_90d=pl.col("t10y2y") - pl.col("t10y2y").shift(CALENDAR_QUARTER),
    yield_curve_zscore_365d=(pl.col("t10y2y") - pl.col("t10y2y").rolling_mean(CALENDAR_YEAR))
    / pl.col("t10y2y").rolling_std(CALENDAR_YEAR),
    yield_curve_regime=pl.when(pl.col("t10y2y") < 0)
    .then(pl.lit("inverted"))
    .when(pl.col("t10y2y") < 0.5)
    .then(pl.lit("flat"))
    .when(pl.col("t10y2y") < 1.5)
    .then(pl.lit("normal"))
    .otherwise(pl.lit("steep"))
    .alias("yield_curve_regime"),
    # 波动率：采用更短的回看期，因为 VIX 往往在数周内均值回归，无须以年计。
    vix_change_30d=pl.col("vixcls") - pl.col("vixcls").shift(CALENDAR_MONTH),
    vix_zscore_90d=(pl.col("vixcls") - pl.col("vixcls").rolling_mean(CALENDAR_QUARTER))
    / pl.col("vixcls").rolling_std(CALENDAR_QUARTER),
    volatility_regime=pl.when(pl.col("vixcls") < 15)
    .then(pl.lit("calm"))
    .when(pl.col("vixcls") < 25)
    .then(pl.lit("normal"))
    .when(pl.col("vixcls") < 35)
    .then(pl.lit("unsettled"))
    .otherwise(pl.lit("frightened"))
    .alias("volatility_regime"),
    # 劳动力市场：取过去一年的变化，这也是判断衰退起止时参考的指标。
    unemployment_change_365d=pl.col("unrate") - pl.col("unrate").shift(CALENDAR_YEAR),
    labor_market_regime=pl.when(pl.col("unrate") < 4.0)
    .then(pl.lit("tight"))
    .when(pl.col("unrate") < 6.0)
    .then(pl.lit("normal"))
    .otherwise(pl.lit("slack"))
    .alias("labor_market_regime"),
    # 通胀：在自然日网格上由指数水平计算同比增速。
    inflation_yoy=pl.col("cpiaucsl") / pl.col("cpiaucsl").shift(CALENDAR_YEAR) - 1,
)
features.select(
    "timestamp",
    "yield_curve_regime",
    "volatility_regime",
    "labor_market_regime",
    "inflation_yoy",
).tail(5)

# %% [markdown]
# <a id="the-four-week-claims-average-computed-on-weekly-observations"></a>
#
# ### 用周度观测计算四周平均初请人数
#
# 美国劳工部除公布每周初请失业金人数外，还报告四周移动平均，因为单周数据噪声较大。平均应直接取连续四条周度观测，再将结果连接回每日网格。对向前填充后的日面板取滚动平均，算出的是另一种统计量：它平均的是填充后的每一天，等于按每周在窗口里碰巧占了几天给予不同权重。

# %%
claims_releases = published_observations(
    macro, "icsa", "weekly", RELEASE_LAGS["icsa"]
).with_columns(claims_4wk_average=pl.col("value").rolling_mean(4))
features = features.join_asof(
    claims_releases.select("published_on", "claims_4wk_average").sort("published_on"),
    left_on="timestamp",
    right_on="published_on",
    strategy="backward",
).drop("published_on")
features.select("timestamp", "icsa", "claims_4wk_average").tail(5)

# %% [markdown]
# <a id="5-what-the-regimes-look-like"></a>
#
# ## 5. 各类状态的实际分布
#
# 四种状态分类中的三种，可对照生成它们的原始序列查看。一个从不触发的阈值和一个始终触发的阈值都没有用，只看定义却发现不了。

# %%
viz = features.filter(pl.col("timestamp") >= pl.lit(VIZ_START).str.to_date()).to_pandas()

fig = make_subplots(
    rows=3,
    cols=1,
    shared_xaxes=True,
    subplot_titles=(
        "Yield curve spread, 10-year minus 2-year",
        "Unemployment rate, as published",
        "VIX",
    ),
    vertical_spacing=0.08,
)
fig.add_trace(
    go.Scatter(x=viz["timestamp"], y=viz["t10y2y"], mode="lines", line={"color": COLORS["blue"]}),
    row=1,
    col=1,
)
fig.add_hline(y=0, line_dash="dash", line_color=COLORS["negative"], row=1, col=1)
fig.add_trace(
    go.Scatter(x=viz["timestamp"], y=viz["unrate"], mode="lines", line={"color": COLORS["slate"]}),
    row=2,
    col=1,
)
fig.add_trace(
    go.Scatter(x=viz["timestamp"], y=viz["vixcls"], mode="lines", line={"color": COLORS["copper"]}),
    row=3,
    col=1,
)
fig.add_hline(y=20, line_dash="dash", line_color=COLORS["neutral"], row=3, col=1)
# 显示文字：百分点
fig.update_yaxes(title_text="Percentage points", row=1, col=1)
# 显示文字：占劳动力人口的百分比
fig.update_yaxes(title_text="% of labour force", row=2, col=1)
# 显示文字：指数
fig.update_yaxes(title_text="Index", row=3, col=1)
# 显示文字：划分状态的三个原始序列
fig.update_layout(
    height=700,
    title_text="The three series the regime classifications are cut from",
    showlegend=False,
)
# 显示文字：三幅图上下排列，共用从 2020 年开始的时间轴，依次为十年期减两年期国债利差（含零线）、按公布日排列的失业率，以及以二十为参考线的 VIX。
show_plotly_with_alt(
    fig,
    "Three stacked panels sharing a time axis from 2020: the ten-year minus two-year Treasury spread with a zero line, the unemployment rate as published, and the VIX with a rule at twenty.",
)

# %%
regime_columns = [c for c in features.columns if c.endswith("_regime")]
shares = pl.concat(
    [
        features.filter(pl.col("timestamp") >= pl.lit(VIZ_START).str.to_date())
        .drop_nulls(column)
        .group_by(column)
        .len()
        .rename({column: "regime"})
        .with_columns(classification=pl.lit(column), share=pl.col("len") / pl.col("len").sum())
        for column in regime_columns
    ]
)
# 显示文字：各种状态标签都曾出现，且没有一种覆盖整个窗口
fig = px.bar(
    shares.to_pandas(),
    x="share",
    y="classification",
    color="regime",
    orientation="h",
    title="Every regime label is reached, and none covers the whole window",
    labels={"share": "Share of days since the window opened", "classification": ""},
)
fig.update_layout(height=320, xaxis_tickformat=".0%")
# 显示文字：每种状态分类绘一根水平堆叠柱，显示各标签占总天数的比例。每种分类都跨多个标签，没有任何一根柱完全由单一标签占满。
show_plotly_with_alt(
    fig,
    "Horizontal stacked bars, one per regime classification, showing the share of days each regime label held. Every classification is split across several labels and none is filled by a single one.",
)

# %% [markdown]
# <a id="6-the-second-look-ahead-revisions"></a>
#
# ## 6. 第二种前视偏差：数据修订
#
# 把观测移到发布日期，解决的是*何时*能看到数值，却没有解决能看到*哪个版本*。统计机构首先发布估计值，再进行修订，有时延续数年；今天数据库里保存的是修订值。用今天的数据库回测，就可能读取交易当日还不存在的数字。
#
# ALFRED 保存了 FRED 发布过的各个历史版本，可解答此问题。`data/macro/download_alfred.py` 生成其中一个切片：对于每个观测日期，保留初次发布值。将它与当前面板比较，就能直接在真实数据中测出修订幅度。

# %%
initial = load_macro_initial_release()
revisable = [c for c in initial.columns if c != "timestamp" and c in macro.columns]

vintages = initial.select("timestamp", *revisable).join(
    macro.select("timestamp", *revisable), on="timestamp", how="inner", suffix="_current"
)


def revision_episodes(frame: pl.DataFrame, column: str) -> pl.DataFrame:
    # 中文说明
    # 从两个向前填充的面板中提取 `column` 的各次独立修订，每次一行。
    #
    # 两个面板都会将数值延续到周末或假日，一次周五读数的修订因而可能表现为连续三个日期的数值不同。若相邻差异日期对应的是同一对数值，应合并为一次修订。
    """The distinct revisions of `column`, one row each, from two forward-filled panels.

    Both panels carry each value forward over weekends and holidays, so a single revised
    Friday reading shows up as three differing panel dates. Consecutive differing dates that
    carry the same pair of values are one revision, and are collapsed here.
    """
    differing = (
        frame.select(
            "timestamp",
            first_published=pl.col(column),
            current=pl.col(f"{column}_current"),
        )
        .with_columns(revision=pl.col("first_published") - pl.col("current"))
        .filter(pl.col("revision").abs() > 1e-9)
        .sort("timestamp")
    )
    if differing.is_empty():
        return differing.with_columns(episode=pl.lit(None, dtype=pl.Int64))
    # 若日期不连续，或任一侧的数值改变，就开始新一段。仅比较差值会把两次碰巧差得一样多的修订合并。
    breaks = (
        ((pl.col("timestamp") - pl.col("timestamp").shift(1)).dt.total_days() > 1)
        | pl.col("first_published").ne_missing(pl.col("first_published").shift(1))
        | pl.col("current").ne_missing(pl.col("current").shift(1))
    )
    return (
        differing.with_columns(episode=breaks.fill_null(True).cum_sum())
        .group_by("episode")
        .agg(
            pl.col("timestamp").min().alias("observation_date"),
            pl.col("first_published").first(),
            pl.col("current").first(),
            pl.col("revision").first(),
        )
        .sort("observation_date")
    )


revision_summary = pl.DataFrame(
    [
        {
            "series": column,
            "panel_dates_compared": len(vintages),
            "revisions": len(revision_episodes(vintages, column)),
            "largest_revision": float(
                (vintages[column] - vintages[f"{column}_current"]).abs().max()
            ),
        }
        for column in revisable
    ]
).sort("largest_revision", descending=True)
revision_summary

# %% [markdown]
# 日频市场利率原本是最不可能被修订的序列，却仍可见两者各有少数观测被更改。改动与利率水平相比很小，与一天的波幅相比却不小。由调查编制的序列修订幅度更大。GDP 在季末约四周后公布预估值，三个月内再修订两次，随后几年每次年度更新还会修订。
#
# 对策略而言，问题并非数字略有不同。带阈值的规则可能在修订序列上触发，却未在最初公布的序列上触发。此时回测报告的交易，在当时根本做不出来。下图指出十年期收益率两个版本实际出现分歧的位置。

# %%
gap = revision_episodes(vintages, "dgs10")
# 显示文字：自档案开始以来，10 年期收益率修订次数：`{len(gap)}`
print(f"Times the 10-year yield has been revised since the archive begins: {len(gap)}")
gap

# %% [markdown]
# <a id="7-joining-macro-onto-prices"></a>
#
# ## 7. 将宏观数据连接到价格
#
# 最后一个容易出错之处是连接方向。价格仅存在于交易日，宏观面板则每天都有记录。若把价格连接到宏观面板，周末和假日都会出现空价格行，后面的向前填充还可能悄然填入价格。应将价格表置于左侧，只为实际发生交易的日期附上宏观列。

# %%
prices = (
    load_etfs(symbols=[PRICE_SYMBOL], start_date=VIZ_START)
    .sort("timestamp")
    .select("timestamp", close="close")
    .with_columns(daily_return=pl.col("close").pct_change())
)
combined = prices.join(features, on="timestamp", how="left")

# 显示文字：交易日数：`{len(prices):,}`
print(f"Trading days: {len(prices):,}")
# 显示文字：连接后的行数：`{len(combined):,}`
print(f"Rows after the join: {len(combined):,}")
# 显示文字：未连接到宏观数据的行数：`{combined['yield_curve_regime'].is_null().sum()}`
print(f"Rows with no macro attached: {combined['yield_curve_regime'].is_null().sum()}")
combined.select(
    "timestamp", "close", "daily_return", "yield_curve_regime", "volatility_regime"
).tail(5)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. 宏观观测的日期标签代表衡量期间，发布日期另有其日。二者的距离包含参考期全长和机构发布时滞两部分。决定回测在某日能读取哪一期时，必须将这两部分滞后都计入。
# 2. 按发布日期向后查找的历史时点连接可以落实这一约束：对每个日期选取截至当日已公布的最新观测。一次调用即可，手写替代方案容易误判期界。
# 3. 窗口以行计数，实际含义取决于网格。自然日面板中的 252 行约为八个月，不能当成一个交易年。应按当前网格命名窗口，或将数据移到名称所指的网格。
# 4. 若输入已向前填充，用它计算的统计量可能与名称不符。周度序列的四周平均须用四个周度观测；在填充后的日频面板上滚动求均值，会按每周实际占用的天数加权。
# 5. 发布日期与数据版本需要分别校正，做完前者并不意味着后者也正确。即使日频市场利率也可能事后修订，任何带阈值的规则都可能只在修订版触发。
# 6. 将价格序列放在连接左边，再将宏观列附上去。若以每日都有一行的宏观面板为左表，就会多出周末和假日，而那些天并未交易。
