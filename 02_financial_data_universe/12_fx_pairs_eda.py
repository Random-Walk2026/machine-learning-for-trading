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
# <a id="fx-pairs-exploratory-data-analysis"></a>
#
# # 外汇货币对：探索性数据分析
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
# 了解外汇案例使用的基础数据：OANDA 提供的 20 个货币对的 4 小时行情。外汇采用场外交易（OTC），没有集中汇总的逐笔成交记录，报价和报告的交易量都与场所有关。交易日的起止也是市场约定，并不存在一次统一的开收盘事件。本笔记本考察数据覆盖范围、报价惯例、OHLC 数据完整性、每周五天全天候（24/5）交易日历中的时间间隔，以及后面章节使用的日线聚合方式。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
# - 加载并检查 20 个货币对的 4 小时开高低收（OHLC）和指示性交易量面板。
# - 区分直接报价（美元为报价货币）、间接报价（美元为基础货币）和交叉货币对。
# - 按 OANDA 的指标定义解读外汇数据中的量，而不把它误当作全市场的权威成交记录。
# - 从文件的时间戳还原交易时段网格，并以该网格为依据聚合日线。
#
# <a id="book-reference"></a>
#
# ## 对应书中内容
# 第 2 章 §2.2（各资产类别的市场数据：外汇）。基于这份数据的外汇案例位于 `case_studies/fx_pairs/`。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
# - OANDA 的 4 小时外汇 Parquet 文件已落盘至 `ML4T_DATA_PATH` 下。
# - 使用加载器 `data.load_fx_pairs`。

# %%
# 中文说明
# 外汇货币对：对 OANDA 货币对数据进行探索性分析。
"""FX Pairs: exploratory data analysis of OANDA currency pair data."""

import plotly.graph_objects as go
import polars as pl

from data import load_fx_pairs
from utils.data_quality import check_ohlc_invariants, per_asset_stats
from utils.style import COLORS, show_plotly_with_alt

# %% [markdown]
# <a id="declared-parameters"></a>
#
# ### 事先声明的参数
#
# `SESSION_TIMEZONE` 与 `SESSION_ROLLOVER_HOUR` 的取值有实证依据。第 5 节将展示，文件中的行情柱按锚定纽约时间下午 5 点的网格打上时间戳；银行间市场把该时点的换日视为下一个起息日的开始。因此，日线应以这个换日点划分，而非按 UTC 午夜划分。这里把两个参数集中声明，既能看清整套约定，也便于持续集成（CI）覆盖它们。
#
# `MAX_PAIRS` 会直接传入加载器，因此 CI 可以缩小标的范围，后续各单元无需感知这一变化。

# %% tags=["parameters"]
FREQUENCY = "4h"
MAX_PAIRS = 0  # 设为 0 时，加载全部 20 个货币对

SESSION_TIMEZONE = "America/New_York"
SESSION_ROLLOVER_HOUR = 17  # 纽约时间下午 5 点进入下一个起息日

DEMO_PAIR = "EURUSD"
LONG_GAP_HOURS = 24  # 达到或超过该长度的间隔，不能视为相邻行情柱之间的正常步长
GAP_HIST_MAX_HOURS = 80
GAP_HIST_BIN_HOURS = 2

# %% [markdown]
# <a id="1-load-and-inspect"></a>
#
# ## 1. 加载并检查数据

# %%
fx_4h = load_fx_pairs(frequency=FREQUENCY, max_symbols=MAX_PAIRS)

# 显示文字：=== 外汇数据集 ===
print("=== FX Dataset ===")
print(f"Shape: {fx_4h.shape}")
print(f"Columns: {fx_4h.columns}")
# 显示文字：日期范围：`{fx_4h['timestamp'].min()}` 至 `{fx_4h['timestamp'].max()}`
print(f"Date range: {fx_4h['timestamp'].min()} to {fx_4h['timestamp'].max()}")

# %% [markdown]
# <a id="the-volume-column-is-not-traded-volume"></a>
#
# ### volume 列不代表实际成交量
#
# 外汇市场在场外交易，并无汇总所有成交的统一行情带，因此这份文件无法告诉我们某种货币在全市场实际交易了多少。该列衡量的是一个范围更窄、值得准确定义的指标：`data/fx/README.md` 将其记为 **tick volume（报价更新次数）**，也就是在一根行情柱所覆盖的时段内，该交易场所更新报价的次数。每次更新记一次，并不加总交易规模。
#
# 因此，不能用该列衡量任何以货币数量计值的交易规模。不过，当市场发生变动时，场所通常会调整报价，所以它仍能提供有关活跃度的信息。第 2 节将说明报价活跃度与实际交易规模可能相差多远。

# %%
fx_4h.head()

# %% [markdown]
# <a id="symbol-normalization"></a>
#
# ### 统一货币对代码
#
# 原文件用下划线分隔两种货币的代码（`EUR_USD`）。所有后续流程都采用连写的标准形式（`EURUSD`），使各表用于连接的键值能够匹配。

# %%
fx = fx_4h.with_columns(pl.col("symbol").str.replace_all("_", "").alias("symbol"))
pairs = fx["symbol"].unique().sort().to_list()

# 显示文字：货币对（`{len(pairs)}` 个）：`{', '.join(pairs)}`
print(f"Currency pairs ({len(pairs)}): {', '.join(pairs)}")

# %% [markdown]
# <a id="2-coverage-summary"></a>
#
# ## 2. 数据覆盖概览

# %%
pair_stats = per_asset_stats(
    fx,
    time_col="timestamp",
    asset_col="symbol",
    price_col="close",
    volume_col="volume",
)

pair_stats.sort("avg_volume", descending=True)

# %% [markdown]
# <a id="the-ranking-is-a-ranking-of-quote-updates"></a>
#
# ### 排名反映的是报价更新次数
#
# 按平均报价更新次数对货币对排序，全球最主要的货币对在表中的位置远非最前。下一单元会打印它们的确切名次，免得只凭图表印象判断。
#
# 容易把这张表误读成流动性排名。它统计的只是一个场所的报价更新，因此排序反映该场所为各货币对重新报价的频率。一个货币对可能因种种原因而被频繁重新报价，而这些原因与它在任何地方究竟成交了多少毫无关系。根据文件本身，能够可靠作出的判断是：这一列不能给市场规模排名。主要货币对位居中游就是证据。至于*为什么*形成了眼前的具体顺序，则要依赖文件中没有的成交数据。

# %%
vol_rank = (
    fx.group_by("symbol")
    .agg(pl.col("volume").mean().alias("avg_volume"))
    .sort("avg_volume", descending=True)
    .with_row_index("rank", offset=1)
)

_majors = ["EURUSD", "USDJPY", "GBPUSD"]
# 显示文字：按每根行情柱的平均报价更新次数排名，共 `{vol_rank.height}` 个货币对：
print(f"Rank by average indicative volume, of {vol_rank.height}:")
for row in vol_rank.filter(pl.col("symbol").is_in(_majors)).iter_rows(named=True):
    # 显示文字：`{row['symbol']}`：排名第 `{row['rank']}`，每根行情柱平均更新报价 `{row['avg_volume']:,.0f}` 次
    print(f"  {row['symbol']}: rank {row['rank']}, {row['avg_volume']:,.0f} per bar")
# 显示文字：排名第一：`{vol_rank['symbol'][0]}`，平均每根行情柱 `{vol_rank['avg_volume'][0]:,.0f}` 次报价更新
print(f"  top of the table: {vol_rank['symbol'][0]}, {vol_rank['avg_volume'][0]:,.0f} per bar")

fig = go.Figure(
    go.Bar(
        x=vol_rank["avg_volume"].to_list(),
        y=vol_rank["symbol"].to_list(),
        orientation="h",
        marker_color=COLORS["slate"],
    )
)
# 显示文字：各货币对每根 4 小时行情柱的平均报价更新次数
# 显示文字：每根 4 小时行情柱的报价更新次数
fig.update_layout(
    title="Average indicative volume per 4h bar, by pair",
    xaxis_title="Indicative volume per 4h bar",
    yaxis=dict(autorange="reversed"),
    height=520,
)
# 显示文字：这张水平条形图按每根四小时行情柱的平均报价更新次数对二十个货币对排序。GBPAUD 的条形最长，约为两万八千次。各条依次缩短，排在末尾的 USDCHF 约为五千次。USDJPY、GBPUSD 和 EURUSD 均位于排名的后半段，远离榜首。
show_plotly_with_alt(
    fig,
    "A horizontal bar chart of twenty currency pairs ranked by average indicative volume per "
    "four-hour bar. GBPAUD is the longest bar at roughly twenty-eight thousand and the bars "
    "shorten steadily down to USDCHF at roughly five thousand. USDJPY, GBPUSD and EURUSD sit "
    "in the lower half of the ranking rather than near the top.",
)

# %% [markdown]
# <a id="3-quote-conventions"></a>
#
# ## 3. 报价惯例
#
# 货币对采用**基础货币／报价货币（BASE/QUOTE）**的约定：价格表示购买一单位基础货币需要多少单位报价货币。EURUSD 是每欧元能换到的美元数，因此美元走强时该报价下跌。USDJPY 是每美元能换到的日元数，美元走强时报价上涨。EURGBP 则根本不包含美元。
#
# 因此，美元强弱对应的价格方向取决于美元在代码中的位置。若要用多个货币对构建一个综合指标，必须先将其中一组报价取倒数，再求平均。下面以同一规则给所有货币对分类：美元是报价货币时归入*直接报价*；美元是基础货币时归入*间接报价*；两端都没有美元时归入*交叉货币对*。这样就无需手动标注少数几个样本。


# %%
def classify_pair(sym: str) -> tuple[str, str]:
    # 中文说明
    # 按美元在货币对中的角色，为标准化的外汇代码（如 'EURUSD'）分类。
    """Classify a canonical FX symbol (e.g. 'EURUSD') by the role the dollar plays in it."""
    base, quote = sym[:3], sym[3:]
    if quote == "USD":
        return "Direct", "invert for USD strength"
    if base == "USD":
        return "Indirect", "reads as USD strength already"
    return "Cross", "no USD leg"


quote_conventions = pl.DataFrame(
    [
        {
            "symbol": p,
            "convention": classify_pair(p)[0],
            "meaning": f"{p[3:]} per {p[:3]}",
            "usd_strength": classify_pair(p)[1],
        }
        for p in pairs
    ]
).sort("convention", "symbol")

# 显示文字：已分类：`{quote_conventions.height}` 个货币对，总计 `{len(pairs)}` 个
print(f"Pairs classified: {quote_conventions.height} of {len(pairs)}")
print(quote_conventions["convention"].value_counts().sort("convention"))
quote_conventions

# %% [markdown]
# <a id="4-data-quality"></a>
#
# ## 4. 数据质量
#
# <a id="a-percentage-cannot-show-you-one-bad-bar"></a>
#
# ### 百分比未必能显出一根坏行情柱
#
# `check_ohlc_invariants` 报告每条 OHLC 约束在全部行中的通过比例。面板足够大时，单个违规值造成的变化小于显示精度，四舍五入后就看不见了。因此，一列看似全为百分之百的结果，既可能意味着数据完全干净，也可能隐藏了几根有问题的行情柱。表中会同时打印违规条数：零条违规与“通过率四舍五入后等于百分之百”是两个不同的结论。

# %%
invariants = check_ohlc_invariants(fx)

_conditions = {
    "high_gte_low": pl.col("high") >= pl.col("low"),
    "high_gte_open": pl.col("high") >= pl.col("open"),
    "high_gte_close": pl.col("high") >= pl.col("close"),
    "low_lte_open": pl.col("low") <= pl.col("open"),
    "low_lte_close": pl.col("low") <= pl.col("close"),
    "volume_non_negative": pl.col("volume") >= 0,
}
breaches = pl.DataFrame(
    {
        "check": list(_conditions),
        "breaches": [fx.filter(~cond).height for cond in _conditions.values()],
    }
)
# 显示文字：已检查行数：`{fx.height:,}`
print(f"Rows checked: {fx.height:,}")
invariants.join(breaches, on="check", how="left")

# %% [markdown]
# <a id="the-gap-between-bars-is-the-calendar"></a>
#
# ### 相邻行情柱的间隔反映了交易日历
#
# 外汇从周日傍晚至周五傍晚连续交易，因此相邻两根行情柱的时间间隔未必总是恰好等于柱长。检查会覆盖每个货币对，而非只选一个代表品种。我们要查的是文件是否有缺口，如果只取流动性最好的货币对，恰好是在最不容易看到问题的样本上做检查。
#
# 这里要区分三种情形。间隔恰好等于一根行情柱长度，是常规情况。周五跳到周日属于正常的周末休市，是日历按预期运作的结果，并没有缺数据。剩余情形既不属于前者也不属于后者，下一单元将展示它们的性质。

# %%
BAR_HOURS = int(FREQUENCY.rstrip("h"))

stepped = (
    fx.sort("symbol", "timestamp")
    .with_columns(
        pl.col("timestamp").diff().dt.total_hours().over("symbol").alias("gap_hours"),
        pl.col("timestamp").shift(1).over("symbol").alias("previous_timestamp"),
    )
    .drop_nulls("gap_hours")
)

_is_weekend = (pl.col("previous_timestamp").dt.weekday() == 5) & (
    pl.col("timestamp").dt.weekday() == 7
)
stepped = stepped.with_columns(
    pl.when(pl.col("gap_hours") == BAR_HOURS)
    .then(pl.lit("one bar"))
    .when(_is_weekend)
    .then(pl.lit("weekend close"))
    .otherwise(pl.lit("neither"))
    .alias("step_kind")
)

# 显示文字：相邻行情柱之间的间隔数：`{stepped.height:,}`
print(f"Intervals between consecutive bars: {stepped.height:,}")
print(stepped.group_by("step_kind").len().sort("len", descending=True))

# %%
_neither = stepped.filter(pl.col("step_kind") == "neither").with_columns(
    pl.col("previous_timestamp").dt.date().alias("date"),
    pl.col("previous_timestamp").dt.strftime("%m-%d").alias("month_day"),
)
# 显示文字：既不等于一根行情柱长度、又不是周末休市的间隔：`{_neither.height:,}`
print(f"Steps that are neither one bar nor a weekend: {_neither.height:,}")

_per_date = _neither.group_by("date").agg(pl.col("symbol").n_unique().alias("pairs"))
_universe = fx["symbol"].n_unique()
_universe_wide = _per_date.filter(pl.col("pairs") == _universe)
_wide_steps = _neither.join(_universe_wide.select("date"), on="date").height
# 显示文字：这些间隔共始于 `{_per_date.height}` 个不同日期，其中 `{_universe_wide.height}` 个日期同时影响全部 `{_universe}` 个货币对。这些日期解释了 `{_neither.height:,}` 个间隔中的 `{_wide_steps:,}` 个，占 `{100 * _wide_steps / _neither.height:.0f}`%。
print(
    f"Distinct dates they start from: {_per_date.height}, of which "
    f"{_universe_wide.height} take out all {_universe} pairs at once. Those dates account "
    f"for {_wide_steps:,} of the {_neither.height:,} steps "
    f"({100 * _wide_steps / _neither.height:.0f}%)."
)

# 显示文字：按年内日期汇总：
print("\nBy day of the year:")
print(
    _neither.group_by("month_day")
    .agg(pl.len().alias("steps"), pl.col("date").n_unique().alias("years"))
    .sort("steps", descending=True)
    .head(8)
)

# %% [markdown]
# 第三组间隔反映了节假日安排。平安夜和 12 月 31 日是最常见的两个日期，两者在样本的大多数年份都反复出现。其余间隔也多集中在这两个日期前后几天。
#
# 要区分正常休市与数据故障，可以看有多少个货币对同时受到影响。在大约一半的这些日期，全部货币对的数据都同时中断。由于这些日期反复出现，它们合计占了这类间隔的绝大多数。若用下载故障来解释平安夜的现象，就得假定故障同时影响了二十个独立报价的品种，而且偏偏发生在 12 月 24 日。其余日期只涉及部分货币对，这些间隔值得作为潜在故障排查。这样一来，需要调查的范围比文件中的全部长间隔小得多。
#
# 因此，尽管按间隔数量看，“只有周末休市”已很接近实际，这一概括仍有误。剩余间隔数量虽少，却有规律可循，也可以根据日历预测。把所有长间隔都按周末处理的流程，每年都会将年末节假日休市误判为数据缺失。

# %%
gap_hours = stepped.filter(pl.col("gap_hours") <= GAP_HIST_MAX_HOURS)["gap_hours"].to_list()

fig = go.Figure()
fig.add_trace(
    go.Histogram(
        x=gap_hours,
        xbins=dict(start=0, end=GAP_HIST_MAX_HOURS, size=GAP_HIST_BIN_HOURS),
        marker_color=COLORS["slate"],
    )
)
fig.add_vline(x=BAR_HOURS, line_color=COLORS["amber"], line_width=1)
# 显示文字：一根行情柱
fig.add_annotation(
    x=BAR_HOURS,
    y=1,
    xref="x",
    yref="paper",
    xshift=8,
    yshift=-6,
    text="one bar",
    showarrow=False,
    xanchor="left",
    yanchor="top",
    font=dict(color=COLORS["amber"]),
)
# 显示文字：所有货币对的相邻行情柱间隔（小时）
# 显示文字：距前一根行情柱的小时数
# 显示文字：间隔数（对数刻度）
fig.update_layout(
    title="Hours between consecutive bars, all pairs",
    xaxis_title="Hours since previous bar",
    yaxis_title="Intervals (log scale)",
    yaxis_type="log",
    height=420,
)
# 显示文字：直方图展示相邻行情柱之间的小时数，纵轴以对数刻度计算间隔出现次数。四小时处有一根远高于其他位置的柱，包含十万多个间隔。另一簇约分布在四十四至五十四小时，峰值接近一万两千次。在这两簇之间及之外，从八到七十六小时的一些零散取值上还出现了孤立的柱，高度从十几到数百不等。
show_plotly_with_alt(
    fig,
    "A histogram of the hours between consecutive bars, counted on a logarithmic axis. A "
    "single bar at four hours towers over everything else at more than a hundred thousand "
    "intervals. A second cluster spans roughly forty-four to fifty-four hours and peaks near "
    "twelve thousand. Between and beyond those two, isolated bars of ten to several hundred "
    "intervals appear at scattered values from eight hours out to seventy-six.",
)

# %% [markdown]
# <a id="5-the-session-grid-and-daily-aggregation-on-it"></a>
#
# ## 5. 交易时段网格及日线聚合
#
# 要得到日线，先要界定一天从哪里开始。UTC 午夜似乎是显而易见的选择，但在采用它之前，不妨先问原始时间戳本来是按什么网格记录的。文件本身就能给出答案。

# %%
_stamps = fx.select("timestamp").unique().sort("timestamp")
_utc_hours = sorted(_stamps.select(pl.col("timestamp").dt.hour().unique()).to_series().to_list())
_local = _stamps.with_columns(
    pl.col("timestamp")
    .dt.replace_time_zone("UTC")
    .dt.convert_time_zone(SESSION_TIMEZONE)
    .alias("local")
)
_local_hours = sorted(_local.select(pl.col("local").dt.hour().unique()).to_series().to_list())

# 显示文字：按 UTC 观察，行情柱的时间戳落在一天中的这些整点小时：`{_utc_hours}`
print(f"Distinct hours-of-day the bars are stamped on, in UTC: {_utc_hours}")
# 显示文字：同一批时间戳换算至 `{SESSION_TIMEZONE}` 后落在：`{_local_hours}`
print(f"Same timestamps in {SESSION_TIMEZONE}:                  {_local_hours}")

# %% [markdown]
# 同一批时间戳在 UTC 下落入十二种小时值，换成纽约时间却只有六种。行情柱遵循的是纽约当地时间的六个固定时点，其中包括下午 5 点。每年两次切换夏令时与冬令时，整个网格相对 UTC 平移一小时，这才使每个本地时点对应两个不同的 UTC 小时值。
#
# 据此就能确定日线边界。原文件的时间戳与银行间市场的换日约定一致，所以一个交易时段从纽约时间下午 5 点延续到次日下午 5 点；下午 5 点之后记录的行情柱计入下一个交易日。案例中的 [`01_feasibility_analysis`](../case_studies/fx_pairs/01_feasibility_analysis.ipynb) 正是为此采用交易时段日历，并在 `setup.yaml` 中的 `decision.session_calendar` 声明这项约定。
#
# 下面将两种聚合方式都计算一遍，让选择方便的边界会付出什么代价一目了然。

# %%
sessioned = fx.with_columns(
    pl.col("timestamp")
    .dt.replace_time_zone("UTC")
    .dt.convert_time_zone(SESSION_TIMEZONE)
    .alias("local_time")
).with_columns(
    (pl.col("local_time") + pl.duration(hours=24 - SESSION_ROLLOVER_HOUR))
    .dt.date()
    .alias("session")
)

_agg = [
    pl.col("open").first(),
    pl.col("high").max(),
    pl.col("low").min(),
    pl.col("close").last(),
    pl.col("volume").sum(),
    pl.len().alias("bars"),
]

session_daily = (
    sessioned.sort("symbol", "local_time")
    .group_by("symbol", "session")
    .agg(_agg)
    .sort("symbol", "session")
)
utc_daily = (
    fx.sort("symbol", "timestamp")
    .group_by_dynamic("timestamp", every="1d", group_by="symbol")
    .agg(_agg)
)

_bars_per_day = 24 // BAR_HOURS
for label, frame in [("UTC calendar day", utc_daily), ("5PM New York session", session_daily)]:
    _full = frame.filter(pl.col("bars") == _bars_per_day).height
    # 显示文字：`{label:22s}`：共 `{frame.height:,}` 行日线，其中完整的有 `{_full:,}` 行（`{100 * _full / frame.height:.1f}`%），只含一根 4 小时行情柱的有 `{frame.filter(pl.col('bars') == 1).height:,}` 行
    print(
        f"{label:22s} {frame.height:,} daily rows, "
        f"{_full:,} of them complete ({100 * _full / frame.height:.1f}%), "
        f"{frame.filter(pl.col('bars') == 1).height:,} containing a single 4h bar"
    )

# %% [markdown]
# 按 UTC 自然日聚合，会凭空造出数千个只含一根行情柱的交易日。交易时段从纽约时间周日傍晚开始，换算成 UTC，依季节而定，已是周日夜间或周一清晨。于是，按 UTC 划分的周日只分到一根行情柱，其余都归入周一。数据并无缺失，只是分日边界放错了位置，每周两次切开了本属同一交易时段的数据。
#
# 即便在两种约定都覆盖的日期，两者得出的当日收盘价也有差异。

# %%
_compare = utc_daily.with_columns(pl.col("timestamp").dt.date().alias("day")).join(
    session_daily.rename({"session": "day"}), on=["symbol", "day"], suffix="_session"
)
_diff = (pl.col("close") - pl.col("close_session")).abs()
_differs = _compare.filter(_diff > 0)

# 显示文字：两种约定均覆盖的天数：`{_compare.height:,}`
print(f"Days both conventions cover: {_compare.height:,}")
# 显示文字：收盘价不一致的天数：`{_differs.height:,}`（`{100 * _differs.height / _compare.height:.1f}`%）
print(
    f"  days where the close differs: {_differs.height:,} ({100 * _differs.height / _compare.height:.1f}%)"
)
# 显示文字：差异大小（基点）：均值 `{_compare.select((_diff / pl.col('close_session') * 10000.0).mean()).item():.1f}`，最大值 `{_compare.select((_diff / pl.col('close_session') * 10000.0).max()).item():.0f}`
print(
    "  size of that difference, in basis points: mean "
    f"{_compare.select((_diff / pl.col('close_session') * 1e4).mean()).item():.1f}, "
    f"max {_compare.select((_diff / pl.col('close_session') * 1e4).max()).item():.0f}"
)

session_daily.filter(pl.col("symbol") == DEMO_PAIR).tail(5)

# %% [markdown]
# 多数日期相差几个基点，已经不能归结为舍入误差。对波动较小的货币对，这就可能相当于一整天的价格变动。因此，以 UTC 收盘价构造的标签和以交易时段收盘价构造的标签，在衡量不同的结果，并非同一结果的两次估计。
#
# 更一般地说，**用什么边界聚合，本身就是一项建模选择，而数据往往能告诉你它原先依据的是哪套约定。** 本例中，十二个 UTC 小时值对应六个本地小时值，正是文件给出的线索。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **volume 列统计报价更新次数。** 仓库自己的数据模式把它称为 tick volume。按该列排序时，全球主要货币对落在中游。这已足以说明它无法衡量市场规模，但不足以解释具体排名；后一个问题需要本文件没有记录的成交数据。
#
# 2. **美元的方向取决于美元在代码中的位置。** 直接报价表示每单位外币值多少美元，加入美元强弱综合指标前需要取倒数；间接报价已经是美元走强时报价上升的方向；交叉货币对则没有美元这一腿。上文按明确规则对每个货币对分类，避免了仅给少数品种手动贴标签。
#
# 3. **通过比例与违规行数回答不同问题。** 面板如此之大，一根行情柱出错不足以让显示出来的百分比发生可见变化，因此约束检查表需要并排列出违规计数。
#
# 4. **长间隔主要反映交易日历，需区分三种情形。** 绝大多数间隔等于一根行情柱，其余间隔大部分是周五至周日的休市，再余下的是节假日休市，主要集中在圣诞节与新年前后，并在相同日期影响整个标的池。把每个长间隔都当成周末，年年都会把年末假期误读为缺数据。
#
# 5. **原文件时间戳遵循纽约交易时段网格。** 由于夏令时会移动网格，时间戳在 UTC 下落入十二种小时值，在纽约时间下只有六种。以 UTC 午夜聚合会在错误的位置切断时段，造成几千个只有一根柱的交易日。多数日期算出的收盘价还会与时段收盘价相差一个日常波动的量级。这里的日线以纽约时间下午 5 点换日，这与原文件和案例里声明的约定一致。
#
# **下一步**：`13_data_quality_framework` 将介绍跨资产的数据质量检验，使用本面板和此前构建的其他面板。
