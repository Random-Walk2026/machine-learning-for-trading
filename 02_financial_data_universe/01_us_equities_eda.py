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

# %% [markdown] tags=[]
# <a id="us-equities--exploratory-data-analysis"></a>
#
# # 美国股票——探索性数据分析
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
#
# 了解**美国股票面板数据**的字段结构、价格口径，以及覆盖范围如何随时间变化。
# 其中，覆盖范围的变化决定了这份数据能否用于回测。
#
# 面板数据来自旧版 Quandl WIKI 日终行情文件。该文件由社区维护，免费提供，于 2018 年 3 月停止更新。
# 数据的来源至关重要。它决定了这份面板能告诉我们什么、又有哪些问题无法回答。
# 本笔记本的任务就是厘清这一点。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 通过 `data.load_us_equities` 加载面板，检查其标准字段结构。
# - 区分原始价格列与经过拆股和分红调整的复权价格列。
# - 绘图展示面板每年覆盖多少个股票代码，以及这些代码何时进入、何时退出面板。
# - 从覆盖范围图中寻找关于*数据采集过程*的证据，而非据此判断市场状况。
# - 检查整个面板的 OHLC 不变量和空值率。
#
# <a id="how-this-notebook-relates-to-15_survivorship_bias_detection"></a>
#
# ## 本笔记本与 `15_survivorship_bias_detection` 的关系
#
# 本笔记本厘清**文件中究竟有哪些数据**。结尾指出覆盖记录中的一处异常，
# 并有意将这一问题留待后续讨论。
#
# `15_survivorship_bias_detection` 从这处异常出发，进一步追问：
# *根据面板对退出代码的记录，回测若忽略这些代码，结果会有多大偏差？*
# 请先阅读本笔记本，它篇幅较短，也交代了问题的由来。
#
# <a id="book-reference"></a>
#
# ## 对应书中章节
#
# §2.2“各资产类别的市场数据概览”中的股票部分。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# `data` 包须位于 `PYTHONPATH` 搜索路径中，面板的 Parquet 文件须位于
# `ML4T_DATA_PATH/equities/market/us_equities/`。若缺少该文件，请运行
# `python data/equities/market/us_equities/download.py`。

# %% tags=[]
# 中文说明
# 美国股票——美国股票面板数据的探索性分析。
"""US Equities — Exploratory data analysis of the US equities panel."""

import plotly.graph_objects as go
import polars as pl
from IPython.display import Markdown, display

from data import load_us_equities
from utils.data_quality import check_ohlc_invariants
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
# 生产环境默认值——在持续集成环境中，Papermill 会注入参数以覆盖默认值
MAX_SYMBOLS = 0  # 0 = all symbols; a positive value subsets for fast execution

# %% [markdown] tags=[]
# <a id="1-load-and-inspect"></a>
#
# ## 1. 加载并检查数据

# %% tags=[]
wiki = load_us_equities()

if MAX_SYMBOLS:
    keep = sorted(wiki["symbol"].unique().to_list())[:MAX_SYMBOLS]
    wiki = wiki.filter(pl.col("symbol").is_in(keep))

# 显示文字：=== 美国股票面板数据 ===
print("=== US equities panel ===")
print(f"Shape: {wiki.shape}")
print(f"Columns: {wiki.columns}")

# %% tags=[]
print("Schema:")
for col, dtype in wiki.schema.items():
    print(f"  {col}: {dtype}")

# %% [markdown] tags=[]
# <a id="raw-versus-adjusted-prices"></a>
#
# ### 原始价格与复权价格
#
# 这份面板包含**两种**价格口径。选择哪一种并非风格偏好，
# 它会改变计算结果。
#
# | 列类型 | 列名 | 用途 |
# |---|---|---|
# | 原始 | `open`, `high`, `low`, `close`, `volume` | 按实际成交价位进行分析 |
# | 复权 | `adj_open`, `adj_high`, `adj_low`, `adj_close`, `adj_volume` | 计算收益率和进行回测 |
#
# 复权列旨在计入拆股和分红的影响，使跨越公司行动日期计算的收益率
# 反映投资者实际可能获得的收益率。计算收益率时使用 `adj_*`，
# 需要知道一笔交易当时会以什么价格成交时，则使用原始列。
#
# 面板还提供了用于复权的两项公司行动数据，即 `ex-dividend` 和
# `split_ratio`。因此，`02_corporate_actions` 可以通过实例验证复权结果，
# 无需直接假定其正确。AAPL 通过了这项检查，但并非所有股票都能通过，
# 详见 `15_survivorship_bias_detection` §3。

# %% [markdown] tags=[]
# <a id="2-coverage-the-cross-section"></a>
#
# ## 2. 覆盖范围：横截面

# %% tags=[]
print("=== Coverage ===")
# 显示文字：不同股票代码数：`{wiki['symbol'].n_unique():,}`
print(f"Unique symbols: {wiki['symbol'].n_unique():,}")
# 显示文字：日期范围：`{wiki['timestamp'].min()}` 至 `{wiki['timestamp'].max()}`
print(f"Date range: {wiki['timestamp'].min()} to {wiki['timestamp'].max()}")
# 显示文字：总行数：`{len(wiki):,}`
print(f"Total rows: {len(wiki):,}")

# %% tags=[]
# 每个股票代码占一行：何时进入面板、何时退出，以及有多少个交易日。
dataset_end = wiki.select(pl.col("timestamp").max()).item()

lifespans = (
    wiki.group_by("symbol")
    .agg(
        [
            pl.len().alias("days"),
            pl.col("timestamp").min().alias("first_date"),
            pl.col("timestamp").max().alias("last_date"),
            pl.col("adj_close").mean().alias("avg_price"),
        ]
    )
    .with_columns(
        [
            pl.col("first_date").dt.year().alias("entry_year"),
            pl.col("last_date").dt.year().alias("exit_year"),
            (pl.col("last_date") < dataset_end).alias("leaves_early"),
        ]
    )
)

# %% [markdown] tags=[]
# 各股票代码的覆盖情况分布——交易日数和平均复权价格。

# %% tags=[]
lifespans.select(["days", "avg_price"]).describe()

# %% [markdown] tags=[]
# <a id="3-coverage-through-time"></a>
#
# ## 3. 覆盖范围随时间的变化
#
# 上面的横截面统计说明面板*总共*包含多少个股票代码，却没有说明这些代码
# **何时**有报价。同样的总数，既可能来自每年都有报价的一组固定股票，
# 也可能来自一个随公司上市和退市而扩大或缩小的股票池。这是两种不同的
# 数据集，其中只有一种可以用于回测。
#
# 可以从两个角度回答这个问题：
#
# - **股票池规模**——每个日历年有多少个不同的股票代码有报价。
# - **进入与退出**——每年有多少个股票代码*首次*出现观测记录，
#   又有多少个代码在该年出现了*最后一次*观测记录。
#
# 对于跟踪真实股票市场的面板，进入与退出都应持续发生：每年都有公司首次公开发行，
# 也都有公司被收购或倒闭。

# %% tags=[]
active_by_year = (
    wiki.select(pl.col("timestamp").dt.year().alias("year"), "symbol")
    .group_by("year")
    .agg(pl.col("symbol").n_unique().alias("active"))
    .sort("year")
)

peak = active_by_year.sort("active", descending=True).head(1)
peak_year, peak_active = peak["year"][0], peak["active"][0]

fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=active_by_year["year"].to_list(),
        y=active_by_year["active"].to_list(),
        mode="lines",
        name="Symbols quoted",
        line=dict(color=COLORS["blue"], width=2),
    )
)
# 显示文字：峰值：`{peak_active:,}` 个股票代码（`{peak_year}` 年）
fig.add_annotation(
    x=peak_year,
    y=peak_active,
    text=f"Peak: {peak_active:,} symbols ({peak_year})",
    showarrow=True,
    arrowhead=2,
    ax=-70,
    ay=-30,
    font=dict(color=COLORS["copper"]),
)
# 显示文字：每年有报价的不同股票代码数
# 显示文字：年份
# 显示文字：不同股票代码数
fig.update_layout(
    title="Distinct symbols quoted per year",
    xaxis_title="Year",
    yaxis_title="Distinct symbols",
    height=420,
)
# 显示文字：折线表示每年有报价的不同股票代码数。从 1960 年代初起，折线稳步上升，在面板记录结束前几年达到峰值，随后急剧下降。
show_plotly_with_alt(
    fig,
    "A line of the number of distinct symbols quoted each year. It rises steadily from the "
    "early 1960s, reaches its highest point a few years before the panel ends, and falls "
    "away sharply after that.",
)

# %% [markdown] tags=[]
# 股票池规模增长了五十年，达到峰值，随后缩小。市场不会这样变化，
# *数据采集过程*却会。先记住这一点，下一张图会揭示背后的机制。

# %% tags=[]
entries = (
    lifespans.group_by("entry_year").agg(pl.len().alias("entries")).rename({"entry_year": "year"})
)
# 如果某个股票代码的最后一条记录恰在面板的最后一天，它就没有退出——当天仍有报价。
exits = (
    lifespans.filter(pl.col("leaves_early"))
    .group_by("exit_year")
    .agg(pl.len().alias("exits"))
    .rename({"exit_year": "year"})
)

years = pl.DataFrame(
    {"year": list(range(lifespans["entry_year"].min(), lifespans["exit_year"].max() + 1))}
)
flows = (
    years.join(entries, on="year", how="left")
    .join(exits, on="year", how="left")
    .with_columns([pl.col("entries").fill_null(0), pl.col("exits").fill_null(0)])
    .sort("year")
)

first_exit_year = flows.filter(pl.col("exits") > 0)["year"].min()

fig = go.Figure()
fig.add_trace(
    go.Bar(
        x=flows["year"].to_list(),
        y=flows["entries"].to_list(),
        name="Entries (first observation)",
        marker_color=COLORS["slate"],
    )
)
fig.add_trace(
    go.Bar(
        x=flows["year"].to_list(),
        y=[-n for n in flows["exits"].to_list()],
        name="Exits (last observation)",
        marker_color=COLORS["copper"],
    )
)
fig.add_vline(x=first_exit_year - 0.5, line_dash="dash", line_color=COLORS["amber"])
# 显示文字：首次记录到退出的年份：`{first_exit_year}`
fig.add_annotation(
    x=first_exit_year - 0.5,
    y=max(flows["entries"].to_list()),
    text=f"First exit on record: {first_exit_year}",
    showarrow=False,
    xanchor="right",
    font=dict(color=COLORS["amber"]),
)
fig.add_hline(y=0, line_color=COLORS["neutral"], line_width=1)
# 显示文字：每年出现首条和末条观测记录的股票代码数
# 显示文字：年份
fig.update_layout(
    title="First and last observations per year",
    xaxis_title="Year",
    yaxis_title="Symbols",
    barmode="relative",
    height=420,
)
# 显示文字：横轴上方的柱子表示每年首次出现观测记录的股票代码数，下方的柱子表示每年最后一次出现观测记录的股票代码数。上方的柱子贯穿整个时期，最初几年稀疏且断续，此后稳步增高。下方直到靠近图右缘的虚线处才出现柱子，此后每年都有。
show_plotly_with_alt(
    fig,
    "Bars above the axis count symbols recording their first observation in each year and "
    "bars below it count those recording their last. The upper bars run through the whole "
    "span, sparse and intermittent in the earliest years and growing steadily after that; "
    "the lower bars are absent entirely until a dashed rule near the right edge, after "
    "which they appear in every remaining year.",
)

# %% [markdown] tags=[]
# <a id="4-what-the-exit-record-actually-shows"></a>
#
# ## 4. 退出记录究竟说明了什么
#
# 从 1962 年起，每年都有股票代码进入面板。退出记录却不连续：**面板没有记录到任何股票代码
# 在 2014 年之前退出。**
#
# 2014 年之前显然也有公司退出市场——有的被收购，有的破产，有的私有化。安然公司于 2002 年退市。
# 因此，这张图呈现的并非股票市场的实际情况。它揭示的是文件本身的情况：
# **此前一直没有采集退出信息，大约到 2014 年
# 才开始采集。**
#
# 这就是使用免费且由社区维护的数据所付出的代价。面板收录的是项目运行时仍然存在的股票代码，
# 每只股票的历史数据都回填至其首次公开发行之时。此前已经消失的代码从未被纳入面板，
# 因此它们何时消失也从未被记录。从 2014 年起，面板开始实时更新，退出的代码*确实*有了记录。
# 后来，随着贡献者陆续离开，记录到的进入和退出数量都逐渐减少，
# 直至 2018 年 3 月数据停止更新。
#
# 这对回测意味着：
#
# - 对于 2014 年之前的时期，面板**只包含存续到 2014 年的公司**。用它回测 1990 年代，
#   不会看到一家倒闭的公司，因为面板里根本没有这些公司。
# - 从 2014 年起，面板确实记录了退出情况，可以支持考虑幸存者偏差的分析。
# - 2014 年之前没有退出记录，意味着**缺乏证据**，并不能证明没有股票退出。
#   我们不知道哪些股票退出了，面板也无法给出答案。

# %% tags=[]
exit_summary = (
    lifespans.filter(pl.col("leaves_early"))
    .group_by("exit_year")
    .agg(pl.len().alias("symbols"))
    .sort("exit_year")
    .rename({"exit_year": "year"})
)
exit_summary

# %% tags=[]
n_total = lifespans.height
n_left = lifespans.filter(pl.col("leaves_early")).height
n_still = n_total - n_left
first_year, last_year = lifespans["entry_year"].min(), flows["year"].max()

longest_run = lifespans["days"].max()
# 显示文字：**覆盖情况汇总。** 面板在 **`{first_year}`-`{last_year}`** 年间共收录 **`{n_total:,}` 个股票代码**，单个代码的历史记录最长达 **`{longest_run:,}` 个交易日**。其中 **`{n_still:,}`** 个（`{n_still / n_total:.1%}`）在最后一天（`{dataset_end}`）仍有报价，**`{n_left:,}`** 个（`{n_left / n_total:.1%}`）在此之前退出。所有退出都发生在 **`{first_exit_year}` 年或之后**，因此面板在最初的 **`{first_exit_year - first_year}` 年**里没有一条退出记录。
display(
    Markdown(
        f"**Coverage summary.** The panel holds **{n_total:,} symbols** over "
        f"**{first_year}-{last_year}**, and its longest single-symbol history runs "
        f"**{longest_run:,} trading days**. **{n_still:,}** ({n_still / n_total:.1%}) are "
        f"still quoted on the final date ({dataset_end}); **{n_left:,}** "
        f"({n_left / n_total:.1%}) leave earlier. Every one of those exits falls in "
        f"**{first_exit_year} or later**, so the panel records no exit across its first "
        f"**{first_exit_year - first_year} years**."
    )
)

# %% [markdown] tags=[]
# <a id="5-data-quality"></a>
#
# ## 5. 数据质量

# %% tags=[]
null_counts = wiki.null_count()
total_nulls = null_counts.sum_horizontal()[0]
print("=== Nulls ===")
# 显示文字：空值总数：`{total_nulls:,}`
print(f"Total null values: {total_nulls:,}")
for col in null_counts.columns:
    val = null_counts[col][0]
    if val > 0:
        print(f"  {col}: {val:,} ({val / len(wiki) * 100:.4f}%)")
# 显示文字：空值率：占全部数值的 `{total_nulls / (len(wiki) * len(wiki.columns)) * 100:.4f}`%
print(f"\nNull rate: {total_nulls / (len(wiki) * len(wiki.columns)) * 100:.4f}% of values")

# %% tags=[]
invariants = check_ohlc_invariants(
    wiki,
    open_col="adj_open",
    high_col="adj_high",
    low_col="adj_low",
    close_col="adj_close",
    volume_col="adj_volume",
)

# 显示文字：OHLC 不变量（复权价格）：
print("OHLC invariants (adjusted prices):")
for row in invariants.iter_rows(named=True):
    status = "[OK]" if row["valid_pct"] >= 99.99 else "[WARN]"
    print(f"  {status} {row['check']}: {row['valid_pct']:.2f}%")

# %% [markdown] tags=[]
# 两项检查都通过了，却都无法发现 §4 中的覆盖缺口。空值检查和 OHLC
# 不变量检查都属于*行内*检查，检验的是每条观测记录内部是否一致。
# 幸存者问题取决于**哪些行得以出现在数据中**。无论做多少次逐行验证，
# 都找不出一个从未写入文件的股票代码。

# %% [markdown] tags=[]
# <a id="6-example-a-single-symbol"></a>
#
# ## 6. 示例：单个股票代码

# %% tags=[]
aapl = wiki.filter(pl.col("symbol") == "AAPL").sort("timestamp")

print("=== AAPL ===")
# 显示文字：交易日数：`{len(aapl):,}`
print(f"Trading days: {len(aapl):,}")
# 显示文字：日期范围：`{aapl['timestamp'].min()}` 至 `{aapl['timestamp'].max()}`
print(f"Date range: {aapl['timestamp'].min()} to {aapl['timestamp'].max()}")

# %% [markdown] tags=[]
# AAPL 最近五个交易日的复权价格。

# %% tags=[]
aapl.select(["timestamp", "adj_open", "adj_high", "adj_low", "adj_close", "adj_volume"]).tail(5)

# %% [markdown] tags=[]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# - **先分析覆盖范围，再分析各行记录。** 空值检查和 OHLC 不变量检查检验的是
#   每条观测记录内部是否一致。幸存者问题取决于哪些行得以出现在数据中，
#   任何行内检查都找不出一个从未写入文件的股票代码。
# - **把进入量和退出量都画出来，不能只看总数。** 统计每年的股票代码数，与分别统计每年首次和
#   最后一次出现观测记录的代码数，回答的是不同的问题。只有后者揭示了
#   面板直到样本期中途才开始记录退出。两种数据集都可能有
#   相同的总数。
# - **数据采集记录中的中断并不代表市场事件。** 整个历史时期都不断有公司被收购，
#   也确实有公司倒闭，只是面板直到开始实时采集数据才记录这些情况。
#   遇到覆盖范围不连续，先将它视为文件本身的特征，再查找造成这一现象的
#   数据采集机制。
# - **没有退出记录，意味着缺乏证据。** 对于开始记录退出之前年份的情况，
#   这份面板无法说明哪些股票代码退出了，因此也无法说明用它回测会有多大偏差。
#   这一判断比“偏差很小”更有力，但比给出任何具体数字都更保守。
# - **说明数值采用了哪种价格口径。** 原始价格反映一笔交易当时会以什么价格成交，
#   计算收益率则应使用复权列。面板同时提供这两种口径，每逢拆股或分红，
#   用两种口径计算跨越该事件的收益率都会得到不同结果。
#
# **已知局限。** 面板来自已停止更新的 Quandl WIKI 文件，因此数据止于 2018 年，
# 这里的分析也仅限于此。股票以交易代码标识，而代码在股票退市后会被再次使用，
# 因此一个代码拥有很长的历史记录，并不能证明它始终对应同一家公司。此外，
# 本笔记本直接采用复权列的数据。`02_corporate_actions` 通过实例核验这些数据，
# `15_survivorship_bias_detection` 则找出未通过检查的情况。
#
# **下一步**：`02_corporate_actions` 通过实例验证 `adj_*` 列所用的复权因子。
# `15_survivorship_bias_detection` 从上述覆盖情况出发，进一步探究回测忽略退出的股票后，
# 结果会有多大偏差。**对应书中章节**：§2.2。
