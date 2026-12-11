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
# <a id="macro-data-loading-fred-economic-series"></a>
#
# # 加载宏观数据：FRED 经济时间序列
#
# **第 4 章：基本面数据与另类数据**
# **Docker 镜像**：`ml4t`
# **对应小节**：第 4.3 节（不同资产类别的基本面）
#
# <a id="purpose"></a>
#
# ## 目的
#
# 圣路易斯联邦储备银行通过 FRED 发布数十万条经济时间序列，批量快照免费获取，无须注册。其中几项就能描述本书所有策略共同面对的经济环境，例如资金成本、市场为防范下跌愿意支付的保险费，以及有多少人在工作。
#
# 工程上的难点在于发布时间不同。美国国债收益率在每个工作日公布，初请失业金人数每周四公布，失业率每月在某个周五公布，GDP 每季公布一次，随后还要修订两次。每天消费这些数据的模型，必须决定月度指标在两次发布之间的二十来天如何取值。处理错了，宏观特征就容易泄露未来信息。
#
# 本笔记本读取随书提供的面板，核实它实际包含什么，并展示如何从已摊平到统一时间网格的数据中，还原各序列的发布节奏。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 学完本笔记本，你将能够：
#
# - 加载随书的宏观面板，辨认每一行所属的日期网格。
# - 阅读元数据表，了解各序列的名称、含义及来源的发布频率。
# - 通过数值发生变化的频率估计真实发布节奏，避免把向前填充后整齐划一的行数误当成发布次数。
# - 绘制收益率曲线、波动率指数及期限利差，并标注推动它们变动的政策事件。
# - 按元数据声明的公式检验派生列。
# - 解释为什么需要填入最近一次已公布的值才能保证回测不偷看未来，以及这种做法留下了什么问题。
#
# <a id="prerequisites"></a>
#
# ## 先修知识
#
# 面板以 parquet 文件随书提供，不需要 API 密钥。若文件缺失，`load_macro` 会抛出 `DataNotFoundError`，并在错误信息中给出下载命令。
#
# <a id="cross-references"></a>
#
# ## 相关资料
#
# - **上游来源**：`DATA_DIR` 下的 `macro/fred_macro.parquet`
# - **后续示例**：[`07_macro_data_alignment`](07_macro_data_alignment.ipynb)（考虑发布时滞，将这些序列与交易日历对齐）
# - **相关示例**：`08_financial_features/04_fundamentals_macro_calendar.py`（宏观状态特征）

# %%
# 中文说明
# 加载宏观数据：读取并探索 FRED 经济时间序列。
"""Macro Data Loading: FRED Economic Series - load and explore macroeconomic time series from FRED."""

import statistics

import plotly.express as px
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from data import load_macro, load_macro_metadata
from utils.style import COLORS, show_plotly_with_alt

# %% [markdown]
# 第一幅图之后的图表都只截取近期窗口。需要标注的都是近期事件，若放在二十六年的时间轴上便不易辨认。窗口始于 2020 年初，可以在同一张图中看到疫情冲击、随后的紧缩周期以及之后的宽松阶段。

# %% tags=["parameters"]
RECENT_START = "2020-01-01"  # 以下各幅窗口图的起始日期

# %% [markdown]
# <a id="1-the-panel-and-its-grid"></a>
#
# ## 1. 面板及其日期网格
#
# 读面板首先要弄清一行代表什么。这里每行对应一个自然日，含周末及假日。这是随书文件的编排方式；那些日子市场休市，没有序列发布，FRED 本身并不采用这样的完整网格。

# %%
macro = load_macro().sort("timestamp")

first_date, last_date = macro["timestamp"].min(), macro["timestamp"].max()
print(f"Rows: {len(macro):,}")
# 显示文字：列数：`{len(macro.columns) - 1}` 个序列
print(f"Columns: {len(macro.columns) - 1} series")
# 显示文字：覆盖期：`{first_date}` 至 `{last_date}`
print(f"Span: {first_date} to {last_date}")
# 显示文字：覆盖期内自然日数：`{(last_date - first_date).days + 1:,}`
print(f"Calendar days in that span: {(last_date - first_date).days + 1:,}")

# %% [markdown]
# 行数等于覆盖期内的自然日数，说明网格包含每一天。这有两层影响。周末行沿用周五的数值，不能视作新观测。若按行计算统计量，例如日收益，就会每周多算两个零变化日，而这两天原本都不是交易日。

# %% [markdown]
# <a id="2-what-each-series-is"></a>
#
# ## 2. 各个序列代表什么？
#
# 面板附有元数据表，与其猜一个八个小写字母的列名代表什么，不如直接查表。`native_frequency` 是数据来源的发布频率，`kind` 区分 FRED 发布的序列与本仓库自行计算的序列，有计算公式时则列在 `formula` 中。

# %%
meta = load_macro_metadata()
meta.select("series", "description", "native_frequency", "kind", "formula")

# %% [markdown]
# 按发布频率分组，可以把面板拆成各自遵循不同公布节奏的序列，以及派生列。宏观面板多种频率并存的难题，在一张表里即可看清。

# %%
meta.group_by("native_frequency").agg(
    pl.len().alias("n_series"), pl.col("series").sort().alias("series")
).sort("n_series", descending=True)

# %% [markdown]
# <a id="3-treasury-yields"></a>
#
# ## 3. 美国国债收益率
#
# 美国国债收益率是美国政府为特定期限的借款所支付的利率，以年百分比报价。最常放在一起解读的是两年期和十年期收益率。两年期收益率随市场对美联储未来两年左右政策行动的预期而变动，十年期收益率则反映远超当前政策周期的经济增长和通胀预期。两者之间的利差是第 5 部分的主题。

# %%
yields = macro.select("timestamp", "dgs2", "dgs10").drop_nulls()
# 显示文字：两种收益率均有数据的观测数：`{len(yields):,}`
print(f"Observations with both yields: {len(yields):,}")
# 显示文字：本快照最后日期：`{yields['timestamp'].max()}`
print(f"Last date in this snapshot: {yields['timestamp'].max()}")
yields.tail(3)

# %% [markdown]
# 下图采用近期窗口，因为后文会多次回到这轮紧缩周期。标注对应周期中首次和末次加息。只有窗口涵盖事件日期时才显示标注；如果晚于事件才开始画图，就无处标注。图后的单元会打印两个日期的收益率，若某个日期不在窗口中也会说明，因此可以知道图上为何少了一条标注。

# %%
yields_recent = yields.filter(pl.col("timestamp") >= pl.lit(RECENT_START).str.to_date())
yields_pd = yields_recent.to_pandas()

fig = go.Figure()
for column, label, color in [
    ("dgs2", "2-year Treasury", COLORS["copper"]),
    ("dgs10", "10-year Treasury", COLORS["blue"]),
]:
    fig.add_trace(
        go.Scatter(
            x=yields_pd["timestamp"],
            y=yields_pd[column],
            mode="lines",
            name=label,
            line=dict(color=color, width=1.5),
        )
    )
for date, label in [
    ("2022-03-16", "First increase of the cycle"),
    ("2023-07-26", "Last increase of the cycle"),
]:
    # 若事件发生在图示窗口之外，便没有相应数据点可供标注。
    at_date = yields_pd.loc[yields_pd["timestamp"].astype(str) == date, "dgs2"]
    if at_date.empty:
        continue
    fig.add_annotation(
        x=date,
        y=float(at_date.iloc[0]),
        text=label,
        showarrow=True,
        arrowhead=2,
        ax=30,
        ay=-40,
    )
# 显示文字：两年期与十年期国债收益率，图中标出紧缩周期
# 显示文字：日期
# 显示文字：收益率（年百分比）
fig.update_layout(
    title="Two- and ten-year Treasury yields, with the tightening cycle marked",
    xaxis_title="Date",
    yaxis_title="Yield (% per year)",
    height=400,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
)
# 显示文字：折线图在同一日期轴上绘出近期两年期和十年期国债收益率，单位为年百分比。若窗口包含相关日期，则标注本轮紧缩周期首次与末次加息。
show_plotly_with_alt(
    fig,
    "Line chart of the two-year and ten-year Treasury yields over the recent window, in percent "
    "per year, against a shared date axis. The first and last policy increases of the tightening "
    "cycle are annotated where the window contains them.",
)

# %%
# 显式报告窗口未覆盖的日期。
for _label, _at in (("first increase", "2022-03-16"), ("last increase", "2023-07-26")):
    _row = yields_recent.filter(pl.col("timestamp") == pl.lit(_at).str.to_date())
    if len(_row):
        # 显示文字：`{_label:<16}` `{_at}`  两年期（2 年）`{_row['dgs2'][0]:.2f}`%  十年期（10 年）`{_row['dgs10'][0]:.2f}`%
        print(
            f"{_label:<16} {_at}   2-year {_row['dgs2'][0]:.2f}%   10-year {_row['dgs10'][0]:.2f}%"
        )
    else:
        # 显示文字：`{_label:<16}` `{_at}` 在绘图窗口之外，因而没有标注
        print(f"{_label:<16} {_at}   outside the plotted window, so it carries no annotation")

# %% [markdown]
# 若两个日期都在窗口内，上面的行分别给出紧缩周期开始与结束当日的两种收益率。应将两端对照着读，因为两个期限不一定同步变动：政策制定者设定的是政策利率，两年期的期限较短，对该利率的预期起主导作用；十年期则还包含更多因素。第 5 部分会专门看两者的差距。若某行显示日期未覆盖，表示窗口起点晚于周期的那一端，无法作成对比较；可将 `RECENT_START` 提前，扩大窗口。

# %% [markdown]
# <a id="4-the-vix"></a>
#
# ## 4. VIX 波动率指数
#
# VIX 是标普 500 指数期权市场对未来三十天波动率的定价，以年化百分比报价。它是使已观察到的期权价格合理所隐含的未来波动率，区别于任何个人给出的预测。当市场对下跌保护的需求增加时它会上升，因此常用来衡量市场有多恐慌，而非过去实际有多波动。

# %% [markdown]
# 下方的两个水平是市场惯用的分界，将状态分为平静、不安和恐慌。只在一处声明它们，图中的线据此绘制，标签取对应的水平格式化，图后的计数也用同样两个值，避免彼此不一致。

# %%
VIX_BANDS = [
    (20, "Unsettled", COLORS["neutral"]),
    (30, "Frightened", COLORS["slate"]),
]

vix = macro.select("timestamp", "vixcls").drop_nulls()
# 显示文字：观测数：`{len(vix):,}`
print(f"Observations: {len(vix):,}")
# 显示文字：全历史均值：`{vix['vixcls'].mean():.1f}`
print(f"Mean over the full history: {vix['vixcls'].mean():.1f}")
# 显示文字：历史最高值：`{vix['vixcls'].max():.1f}`
print(f"Highest value in the history: {vix['vixcls'].max():.1f}")
# 显示文字：达到最高值的日期：`{vix.filter(pl.col('vixcls') == vix['vixcls'].max())['timestamp'][0]}`
print(f"Date it was reached: {vix.filter(pl.col('vixcls') == vix['vixcls'].max())['timestamp'][0]}")

# %% [markdown]
# 两条参考线标出市场惯用的两个分界水平，将市场状态分为平静、不安和恐慌。这些水平是市场惯例，并不用作计算其他量的阈值。画出它们，是为了给“平静”和“恐慌”提供明确参照，否则这些说法就只是读者看着曲线得出的主观印象。

# %%
vix_recent = vix.filter(pl.col("timestamp") >= pl.lit(RECENT_START).str.to_date())
vix_pd = vix_recent.to_pandas()

fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=vix_pd["timestamp"],
        y=vix_pd["vixcls"],
        mode="lines",
        name="VIX",
        line=dict(color=COLORS["amber"], width=1.5),
        fill="tozeroy",
        fillcolor="rgba(212, 168, 75, 0.15)",  # COLORS["amber"] 的半透明色
    )
)
for level, reading, color in VIX_BANDS:
    # 标签数字直接从对应水平生成，改阈值时就不会仍显示旧值。
    label = f"{reading} above {level:g}"
    fig.add_hline(
        y=level,
        line_dash="dash",
        line_color=color,
        annotation_text=label,
        annotation_position="right",
    )
for date, label in [
    ("2020-03-16", "COVID crash"),
    ("2023-03-13", "Silicon Valley Bank fails"),
]:
    at_date = vix_pd.loc[vix_pd["timestamp"].astype(str) == date, "vixcls"]
    if at_date.empty:
        continue
    fig.add_annotation(
        x=date, y=float(at_date.iloc[0]), text=label, showarrow=True, arrowhead=2, ax=0, ay=-30
    )
# 显示文字：VIX、常用区间及市场事件标注
# 显示文字：日期
# 显示文字：VIX（年化波动率，%）
fig.update_layout(
    title="VIX with conventional bands and annotated market episodes",
    xaxis_title="Date",
    yaxis_title="VIX (annualized % volatility)",
    height=400,
    showlegend=False,
    margin=dict(r=140),
)
# 显示文字：填充折线图展示近期窗口内的 VIX 年化波动率（%），水平虚线表示常用区间的分界。若窗口覆盖某个市场事件的日期，图上会标出其名称。
show_plotly_with_alt(
    fig,
    "Filled line chart of the VIX over the recent window, in annualized percent volatility, "
    "with dashed horizontal rules at the conventional band levels. Named market episodes are "
    "annotated where the window contains their dates.",
)

# %% [markdown]
# 常见的说法是，VIX 大部分时间低于下界，而高于上界时通常每次只持续几天。可用同一对分界线分别检验这两个说法。下方既对绘图窗口计数，也统计整段历史。

# %%
_below, _above = VIX_BANDS[0][0], VIX_BANDS[1][0]


def spells_above(values: list[float], level: float) -> list[int]:
    # 中文说明
    # 计算 *values* 中连续高于 *level* 的各段长度。
    #
    # 持续长度按行数计算，本面板每行是一个自然日。VIX 周末和节假日不发布，这些日子被向前填充。因此连续 `n` 行表示 `n` 个自然日，对应的交易日更少。仅凭面板无法辨认哪些行来自填充，因为交易日收于与前日相同的点位也显示为不变。
    """Lengths of the consecutive runs in *values* that sit above *level*.

    Counted in rows, and a row of this panel is a calendar day: the weekends and holidays the
    VIX is not published on are forward-filled rather than absent, so a run of `n` rows is `n`
    calendar days and fewer trading sessions. Which rows are fills cannot be recovered from the
    panel, because a session that closes at the previous day's level looks the same.
    """
    runs, run = [], 0
    for x in values:
        if x > level:
            run += 1
        else:
            if run:
                runs.append(run)
            run = 0
    return runs + ([run] if run else [])


for _label, _frame in (("full history", vix), ("plotted window", vix_recent)):
    _v = _frame["vixcls"]
    _runs = spells_above(_v.to_list(), _above)
    _spells = (
        f"spells above {_above:g}: none"
        if not _runs
        else (
            f"spells above {_above:g}: {len(_runs)}, "
            f"median {statistics.median(_runs):g}, longest {max(_runs)} calendar days"
        )
    )
    # 显示文字：`{_label:<15}` 低于 `{_below:g}`：`{(_v < _below).mean():>6.1%}`　高于 `{_above:g}`：`{(_v > _above).mean():>6.1%}`　`{_spells}`
    print(
        f"{_label:<15} below {_below:g}: {(_v < _below).mean():>6.1%}   "
        f"above {_above:g}: {(_v > _above).mean():>6.1%}   {_spells}"
    )

# %% [markdown]
# 持续时长以自然日计，因为面板一行就是一天。「面板及其日期网格」已经确认这一点。这里是它第一次实际影响数值的地方，其他按行计量的窗口也会受同样影响。

# %% [markdown]
# 解读时应将持续时长的中位数与最长纪录放在一起。中位数反映典型事件，却说不出最极端情形有多糟，而那恰是风险模型应关注的。两行同时给出全历史与图示期间的两项统计，可用来判断图是否涵盖尾部。如果窗口中的最长纪录比全历史短，说明最极端事件在图外；单盯着图看多久也发现不了。

# %% [markdown]
# <a id="5-the-yield-curve-spread-and-checking-a-derived-column"></a>
#
# ## 5. 收益率曲线利差与派生列核验
#
# 十年期减去两年期收益率，便得到衡量曲线斜率的期限利差。期限较长的贷款一般回报更高，所以差值通常为正。变为负值时称曲线**倒挂**：借给政府两年的利率反而高于十年，通常反映市场预期十年到期前政策利率将大幅下降。自 1970 年以来，美国每次衰退前都出现过倒挂，尽管其领先时间从数月到数年不等，市场仍会密切关注。
#
# 面板将该指标保存了两份。`t10y2y` 是 FRED 发布的利差，`YIELD_CURVE_SLOPE` 由本仓库按元数据中的公式计算。既然两个列名指向同一量，就应实际核对；若派生列公式与说明悄然偏离，往往要等下游结果出错才会察觉。

# %%
declared_formula = meta.filter(pl.col("series") == "YIELD_CURVE_SLOPE")["formula"][0]
# 显示文字：YIELD_CURVE_SLOPE 声明的公式：`{declared_formula}`
print(f"YIELD_CURVE_SLOPE is declared as: {declared_formula}")

agreement = macro.select(
    (pl.col("t10y2y") - (pl.col("dgs10") - pl.col("dgs2"))).abs().alias("gap_to_recomputed"),
    (pl.col("t10y2y") - pl.col("YIELD_CURVE_SLOPE")).abs().alias("gap_to_derived_column"),
).drop_nulls()
# 显示文字：FRED 利差与十年期减两年期（10Y−2Y）之差的最大值：`{agreement['gap_to_recomputed'].max():.2e}`
print(
    f"Largest gap between FRED's spread and 10Y minus 2Y: {agreement['gap_to_recomputed'].max():.2e}"
)
# 显示文字：FRED 利差与派生列之间的最大差距：`{agreement['gap_to_derived_column'].max():.2e}`
print(
    f"Largest gap between FRED's spread and the derived column: {agreement['gap_to_derived_column'].max():.2e}"
)

# %% [markdown]
# 上面打印的差距就是核验结果。若差异接近浮点精度极限，两列可视为同一指标，可任选其一。如果明显不一致，优先使用 `dgs10` 与 `dgs2` 重新计算的结果，因为其输入均在面板中，可逐项查验。

# %%
spread = macro.select("timestamp", "t10y2y").drop_nulls()
inverted_days = spread.filter(pl.col("t10y2y") < 0).height
# 显示文字：全历史中收益率曲线倒挂的天数：共 `{len(spread):,}` 天，其中倒挂 `{inverted_days:,}` 天
print(f"Days in the full history with an inverted curve: {inverted_days:,} of {len(spread):,}")
# 显示文字：倒挂天数占全历史的比例：`{inverted_days / len(spread):.1%}`
print(f"Share of the history inverted: {inverted_days / len(spread):.1%}")

# %%
spread_recent = spread.filter(pl.col("timestamp") >= pl.lit(RECENT_START).str.to_date())
spread_pd = spread_recent.to_pandas()
inverted = spread_pd[spread_pd["t10y2y"] < 0]

fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=spread_pd["timestamp"],
        y=spread_pd["t10y2y"],
        mode="lines",
        name="10-year minus 2-year",
        line=dict(color=COLORS["blue"], width=1.5),
    )
)
if len(inverted) > 0:
    fig.add_trace(
        go.Scatter(
            x=inverted["timestamp"],
            y=inverted["t10y2y"],
            mode="none",
            fill="tozeroy",
            fillcolor="rgba(200, 117, 51, 0.3)",  # COLORS["copper"] 的半透明色
            name="Inverted",
        )
    )
fig.add_hline(y=0, line_color=COLORS["negative"], line_width=2)
# 显示文字：十年期减两年期的利差，阴影表示倒挂
# 显示文字：日期
# 显示文字：利差（百分点）
fig.update_layout(
    title="Ten-year minus two-year spread, with inversions shaded",
    xaxis_title="Date",
    yaxis_title="Spread (percentage points)",
    height=400,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
)
# 显示文字：折线图以百分点展示近期十年期与两年期国债利差，标出零线，并为低于零的区域着色。
show_plotly_with_alt(
    fig,
    "Line chart of the ten-year minus two-year Treasury spread over the recent window, in "
    "percentage points, with a zero line and the region below it shaded.",
)

# %% [markdown]
# <a id="6-mixed-frequencies-and-why-the-row-counts-do-not-show-them"></a>
#
# ## 6. 多种频率并存，为什么行数看不出来？
#
# 最直观的做法是统计非空行数来判断序列多久发布一次，但在本面板里对每个序列都行不通。月度失业率每天有值，季度 GDP 也每天有值。生成文件时已将各序列最近一次发布的值沿用到之后的每日网格，本能揭示原频率的空值都消失了。
#
# 填充后仍能看出的，是数值*变化*得多频繁。月度数值向前填充后，无论网格多密，每次大致保持一个月，因此数变化次数可以恢复发布节奏。严格说只能得到发布次数的下界，因为连续两次发布相同的数字看起来像一次。对按较粗精度取整的序列，这一点尤为重要；对价格的影响一般较小。

# %%
cadence = pl.DataFrame(
    {
        "series": [c for c in macro.columns if c != "timestamp"],
        "rows_with_a_value": [
            int(macro[c].is_not_null().sum()) for c in macro.columns if c != "timestamp"
        ],
        "value_changes": [
            int((macro[c] != macro[c].shift(1)).sum()) for c in macro.columns if c != "timestamp"
        ],
    }
).join(meta.select(pl.col("series"), "native_frequency", "description"), on="series", how="left")

years = (last_date - first_date).days / 365.25
cadence = cadence.with_columns(changes_per_year=(pl.col("value_changes") / years).round(1)).sort(
    "changes_per_year", descending=True
)
cadence.select("series", "description", "native_frequency", "rows_with_a_value", "changes_per_year")

# %%
# 显示文字：各序列每年数值变化的频次，按发布频率分组
fig = px.bar(
    cadence.drop_nulls("native_frequency").to_pandas(),
    x="changes_per_year",
    y="series",
    color="native_frequency",
    orientation="h",
    hover_name="description",
    title="How often each series changes value per year, by publication frequency",
    labels={
        "changes_per_year": "Times the value changes per year (a lower bound on releases)",
        "series": "",
        "native_frequency": "Published",
    },
    log_x=True,
)
fig.update_layout(
    height=620,
    yaxis=dict(categoryorder="total ascending"),
    margin=dict(l=150),  # 默认布局会裁掉 YIELD_CURVE_SLOPE 和 YIELD_CURVE_5_10
)
# 显示文字：水平柱状图在对数轴上展示面板中各序列每年的数值变化次数，每个序列一根柱，按 FRED 元数据登记的发布频率着色。
show_plotly_with_alt(
    fig,
    "Horizontal bar chart, on a logarithmic axis, of how often each series in the panel changes "
    "value per year, one bar per series, coloured by the publication frequency recorded in the "
    "FRED metadata.",
)

# %% [markdown]
# 仅用面板中数值的变化便能推断各序列的发布频率。颜色来自 FRED 元数据，用于对照，不参与计数。若只数同一面板的行数，所有序列都会显得像日频。
#
# 失业率能具体展示为何只能得到下界。它每月发布，四舍五入到 0.1 个百分点，一年当中公布值时有重复，数值变化次数因而低于发布次数。下方在一年内分别统计两者。
#
# <a id="why-forward-fill-and-what-it-costs"></a>
#
# ### 为什么向前填充，它又有什么代价？
#
# 判断填充是否适用于回测，要看某日数值由哪些观测计算。沿用上次已公布值只读取当时已公开的信息，因而合格。对已发布值做任何只看过去的计算也合格，例如最近三期的均值、指数加权均值，或纯用历史拟合的预测。
#
# 凡是读取未来都不合格。在两个月度读数之间插值，会让月内第十天的估计部分取决于第三十天才发布的读数。向后填充更是直接取未来值。居中移动平均有半个窗口落在未来；全样本估算的季节调整因子则使用了所有年份，包括被调整日期之后的年份。
#
# 向前填充仍未说明所沿用的值*何时*公开。例如三月的失业率在四月初公布，若三月十五日的记录就列出三月失业率，仍然展示了当时无人知晓的数字。这一缺口就是发布时滞。如何处理，见 [`07_macro_data_alignment`](07_macro_data_alignment.ipynb)。

# %%
unrate_2024 = macro.select("timestamp", "unrate").filter(pl.col("timestamp").dt.year() == 2024)
by_month = (
    unrate_2024.group_by(pl.col("timestamp").dt.month().alias("month"))
    .agg(
        pl.col("timestamp").min().alias("first_day"),
        pl.col("unrate").n_unique().alias("distinct_values_in_month"),
        pl.col("unrate").first().alias("rate"),
    )
    .sort("month")
)
changes = int((unrate_2024["unrate"] != unrate_2024["unrate"].shift(1)).sum())
# 显示文字：2024 年的行数：`{len(unrate_2024)}`
print(f"Rows in 2024: {len(unrate_2024)}")
# 显示文字：2024 年的月数，即发布次数：`{len(by_month)}`
print(f"Months, and so releases, in 2024: {len(by_month)}")
# 显示文字：公布的失业率发生变化的天数：`{changes}`
print(f"Days on which the printed rate changed: {changes}")
by_month

# %% [markdown]
# <a id="7-three-series-together"></a>
#
# ## 7. 合看三组序列
#
# 上面三幅图各看一个市场。将它们放在同一日期轴上，可以同时观察三个市场在同一段时间的情况。本书后面需要判断利率、曲线和波动率的变动是否源于同一事件，而非三件碰巧同时发生的事情时，也会采用这种画法。

# %%
recent = macro.filter(pl.col("timestamp") >= pl.lit(RECENT_START).str.to_date()).to_pandas()

fig = make_subplots(
    rows=3,
    cols=1,
    shared_xaxes=True,
    subplot_titles=(
        "Treasury yields",
        "Curve spread, 10-year minus 2-year",
        "VIX",
    ),
    vertical_spacing=0.08,
)
fig.add_trace(
    go.Scatter(
        x=recent["timestamp"],
        y=recent["dgs2"],
        mode="lines",
        name="2-year",
        line=dict(color=COLORS["copper"]),
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=recent["timestamp"],
        y=recent["dgs10"],
        mode="lines",
        name="10-year",
        line=dict(color=COLORS["blue"]),
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=recent["timestamp"],
        y=recent["t10y2y"],
        mode="lines",
        name="10-year minus 2-year",
        line=dict(color=COLORS["blue"]),
        fill="tozeroy",
        fillcolor="rgba(26, 45, 74, 0.12)",  # COLORS["slate"] 的半透明色
    ),
    row=2,
    col=1,
)
fig.add_hline(y=0, line_dash="dash", line_color=COLORS["negative"], row=2, col=1)
fig.add_trace(
    go.Scatter(
        x=recent["timestamp"],
        y=recent["vixcls"],
        mode="lines",
        name="VIX",
        line=dict(color=COLORS["amber"]),
        fill="tozeroy",
        fillcolor="rgba(212, 168, 75, 0.15)",  # COLORS["amber"] 的半透明色
    ),
    row=3,
    col=1,
)
fig.add_hline(y=20, line_dash="dash", line_color=COLORS["neutral"], row=3, col=1)
# 显示文字：年百分比
fig.update_yaxes(title_text="% per year", row=1, col=1)
# 显示文字：百分点
fig.update_yaxes(title_text="Percentage points", row=2, col=1)
# 显示文字：指数
fig.update_yaxes(title_text="Index", row=3, col=1)
# 显示文字：在同一时间轴上查看收益率、期限利差与波动率
fig.update_layout(
    height=650,
    title_text="Yields, curve spread and volatility on one time axis",
    legend=dict(orientation="h", yanchor="bottom", y=1.06, xanchor="center", x=0.5),
    # 图例位于绘图区上方，夹在总标题与首幅子图的标题之间，默认的顶部留白会使三者过于拥挤。
    margin=dict(t=130),
)
# 显示文字：近期窗口的三幅图上下排列，共用日期轴。第一幅为两年期与十年期国债收益率（年百分比）；第二幅为两者的十年减两年利差（百分点），虚线标零；第三幅为 VIX 年化波动率（%），虚线标出较低的区间分界。
show_plotly_with_alt(
    fig,
    "Three stacked panels sharing one date axis over the recent window: the two- and ten-year "
    "Treasury yields in percent per year, the ten-year minus two-year spread in percentage "
    "points with a dashed zero line, and the VIX in annualized percent volatility with a dashed "
    "rule at the lower band level.",
)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. 用面板计算前，先弄清每行代表什么。这里是包括周末的自然日网格，而各来源均不按全年每个自然日发布。
# 2. 一旦向前填充，行数便不能代表发布频率。统计数值变化次数，可估算每个来源发布次数的下界，足以区分日频、周频和月频。只要相邻两次公布了相同的四舍五入结果，计数就会低于实际发布次数。
# 3. 填充是否安全，取决于某个日期的数值是否只用到截至该日已发布的观测。向前填充、只回看过去的平均数以及因果预测都符合这一要求。插值、向后填充、居中窗口和全样本季节调整都会读到未来，且不会自动提醒。
# 4. 向前填充仍未处理发布时滞：表中某日沿用的数字可能尚未对市场公布。这需要单独校正，下一本笔记本便从这里开始。
# 5. 同一面板同时保留官方公布值与自行计算值时，应对照元数据声明的公式核验派生列，不能只看列名。
#
# <a id="optional-keeping-the-panel-current"></a>
#
# ## 可选操作：更新面板
#
# 随书 parquet 是快照，足够运行全书的笔记本。搭建在线更新流程时可用封装 FRED API 的 `ml4t-data`：`MacroDataManager` 下载并重新加载国债收益率曲线，计算曲线斜率和状态标签；`FREDProvider` 根据 FRED 标识符获取任意序列。两者均需在 [fred.stlouisfed.org](https://fred.stlouisfed.org/docs/api/api_key.html) 获取免费 API 密钥。
#
# ```python
# from ml4t.data.macro import MacroDataManager
# from ml4t.data.providers.fred import FREDProvider
#
# manager = MacroDataManager()
# manager.download_treasury_yields()   # fetch the curve
# manager.get_yield_curve_slope()      # 10-year minus 2-year
# manager.get_regime()                 # the regime label derived from the slope
#
# provider = FREDProvider()
# provider.fetch_ohlcv("UMCSENT", start="2020-01-01")   # consumer sentiment
# ```
#
# <!-- ml4t-zh-fence:f67915521dff1bcb -->
# **代码注释（中文对照）**
#
# - 第 5 行：获取收益率曲线
# - 第 6 行：10 年期减 2 年期收益率
# - 第 7 行：由曲线斜率得到的状态标签
# - 第 10 行：消费者信心
# <!-- /ml4t-zh-fence -->
