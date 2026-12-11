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
# <a id="futures-session-aggregation-hourly-to-daily"></a>
#
# # 按期货交易时段聚合：从小时 K 线到日 K 线
#
# **Docker 镜像**：`ml4t`
#
# **目的**：将 Databento 以 UTC 标记的小时级期货连续序列，按 CME 美国中部时间下午 4:00 的交易时段边界聚合为日 K 线，同时向历史价格施加比例调整，消除换月造成的价格缺口。
#
# **学习目标**：
#
# - 理解为什么 CME 交易日不同于 UTC 日历日期，以及星期日晚间的小时 K 线如何计入星期一的交易日。
# - 对连续序列进行比例（乘法）回溯调整，使跨换月点的百分比收益率得到保留。
# - 针对全部 30 个品种及每个品种成交最活跃的三个合约，按正确的交易日把小时 K 线聚合为日 OHLCV，记录每根 K 线究竟对应哪个挂牌合约及其合约月份。
#
# **对应书中章节**：§2.2“各资产类别的市场数据概览”中关于期货的部分。`06_futures_continuous` 将比较不同调整方法。
#
# **前置条件**：`data` 包位于 `PYTHONPATH` 中，`ML4T_DATA_PATH/futures/market/continuous/` 下已有小时级连续序列的 Parquet 数据和合约代码表 `contract_symbols.parquet`（均由 `data/futures/market/download.py` 写出）。有关比例调整与巴拿马调整的教学说明，请参阅 [`06_futures_continuous`](06_futures_continuous.ipynb)。

# %%
# 中文说明
# 按交易时段将期货小时 K 线聚合为日 K 线。
"""Session-aware aggregation of hourly futures to daily bars."""

import os
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from data import load_cme_futures
from data.futures.contracts import attach_contracts, load_contract_symbols
from data.futures.roll import roll_factors
from utils import ML4T_DATA_PATH
from utils.paths import REPO_ROOT, get_chapter_dir
from utils.style import COLORS, ml4t_palette, show_plotly_with_alt


def _rel(path):
    # 中文说明
    # 用于显示的仓库相对路径，防止输出中出现本机的绝对路径。
    """Repo-relative display path (keeps absolute machine paths out of outputs)."""
    try:
        return path.relative_to(REPO_ROOT)
    except ValueError:
        return path


# %% [markdown]
# <a id="where-the-aggregated-bars-are-written"></a>
#
# ### 聚合后的 K 线写到哪里
#
# 设置 `WRITE_TO_DATA=1` 会把日频 Parquet 文件正式写入 `ML4T_DATA_PATH`，后续章节与案例研究会从这里读取。默认情况下，结果写到本章自己的输出目录。因此，仅为了解原理而运行本笔记本时，不会覆盖后续工作依赖的数据。

# %% tags=["parameters"]
WRITE_TO_DATA = os.environ.get("WRITE_TO_DATA", "0") == "1"

# %%
OUTPUT_DIR = (
    ML4T_DATA_PATH / "futures" / "market" / "continuous" / "daily"
    if WRITE_TO_DATA
    else get_chapter_dir(2) / "output" / "futures_daily"
)

# %% [markdown]
# <a id="1-cme-session-boundaries"></a>
#
# ## 1. CME 交易时段的边界
#
# <a id="session-definition"></a>
#
# ### 交易时段定义
#
# CME Globex 的交易时段安排如下：
# - **开市**：美国中部时间（CT）星期日 5:00 PM 开始星期一的交易时段。
# - **收市**：中部时间 4:00 PM（以收市日确定交易日期）。
# - **日常维护**：中部时间 4:00–5:00 PM（休市 1 小时）。
#
# <a id="why-this-matters"></a>
#
# ### 为什么时段边界重要
#
# 如果按日历日期（UTC 午夜）聚合，就会把一个交易时段拆成两天，生成错误的日 K 线：
#
# | 划分方法 | 星期日 11 PM UTC | 星期一 3 PM UTC |
# |----------|------------------|-----------------|
# | **日历日期（错误）** | 星期日 | 星期一 |
# | **CME 交易日（正确）** | 星期一 | 星期一 |
#
# 这两根小时 K 线实际上都属于星期一的交易时段，该时段在中部时间星期一 4 PM 结束。

# %%
# 时区常量
CT = ZoneInfo("America/Chicago")
UTC = ZoneInfo("UTC")

# CME 交易时段于美国中部时间下午 4 点结束
SESSION_END_HOUR_CT = 16  # 下午 4:00


def assign_cme_session_date(ts: datetime) -> datetime:
    # 中文说明
    # 为 UTC 时间戳分配对应的 CME 交易日。
    #
    # 交易日取交易时段**结束**的日期（美国中部时间下午 4 点）。
    # UTC 时间星期日晚上 11 点的一根 K 线属于星期一的交易时段。
    #
    # CME 在中部时间星期五下午 4 点收市，星期日下午 5 点再度开市。
    # 星期五下午 4 点以后的 K 线仍归星期五，绝对不能顺延到星期六。
    #
    # 参数：
    #     ts：UTC 时间戳。
    #
    # 返回值：
    #     交易日期（date 类型，不含时刻）。
    """
    Assign CME session date to a UTC timestamp.

    The session date is the date when the session ENDS (4 PM CT).
    A bar at Sunday 11 PM UTC belongs to Monday's session.

    CME closes Friday at 4 PM CT and reopens Sunday 5 PM CT.
    Bars after Friday 4 PM CT still belong to Friday's session —
    they must NOT roll to Saturday.

    Args:
        ts: UTC timestamp

    Returns:
        Session date (as date, no time component)
    """
    # 转换为美国中部时间
    ts_ct = ts.astimezone(CT)

    # 美国中部时间下午 4 点及以后，先将次日的日历日期作为这根 K 线的候选交易时段日期。
    if ts_ct.hour >= SESSION_END_HOUR_CT:
        candidate = ts_ct.date() + timedelta(days=1)
        # 星期五中部时间下午 4 点之后仍归星期五（星期六没有交易时段）
        # isoweekday: Mon=1, Fri=5, Sat=6
        if candidate.isoweekday() == 6:  # 星期六
            candidate = ts_ct.date()  # 仍归星期五
        session_date = candidate
    else:
        session_date = ts_ct.date()

    return session_date


# %%
# 快速测试
test_times = [
    datetime(2024, 1, 7, 23, 0, tzinfo=UTC),  # 星期日 11 PM UTC = 星期日 5 PM CT → 归星期一
    datetime(2024, 1, 8, 15, 0, tzinfo=UTC),  # 星期一 3 PM UTC = 星期一 9 AM CT → 归星期一
    datetime(2024, 1, 8, 22, 0, tzinfo=UTC),  # 星期一 10 PM UTC = 星期一 4 PM CT → 归星期二
    datetime(
        2024, 1, 12, 22, 0, tzinfo=UTC
    ),  # 星期五 10 PM UTC = 星期五 4 PM CT → 归星期五（不是星期六）
]

# 显示文字：交易日归属示例：
print("Session Assignment Examples:")
for ts in test_times:
    ts_ct = ts.astimezone(CT)
    session = assign_cme_session_date(ts)
    print(f"  {ts} ({ts_ct.strftime('%a %I:%M %p CT')}) -> Session: {session}")

# %% [markdown]
# <a id="2-load-hourly-continuous-data"></a>
#
# ## 2. 加载小时级连续序列
#
# 从 DataBento 的小时数据中加载全部品种及各个合约档位。

# %%
hourly = load_cme_futures(continuous=True, frequency="hourly")
products = sorted(hourly["product"].unique().to_list())

# 显示文字：已加载 `{len(hourly):,}` 根小时 K 线
print(f"Loaded {len(hourly):,} hourly bars")
print(f"Products: {hourly['product'].n_unique()}")
print(f"Tenors: {sorted(hourly['tenor'].unique().to_list())}")
# 显示文字：日期范围：`{hourly['timestamp'].min()}` 至 `{hourly['timestamp'].max()}`
print(f"Date range: {hourly['timestamp'].min()} to {hourly['timestamp'].max()}")
# 显示文字：可用品种：`{', '.join(products)}`
print(f"Available products: {', '.join(products)}")

# %% [markdown]
# <a id="which-contract-each-bar-holds"></a>
#
# ### 每根 K 线对应哪个合约
#
# Databento 的连续代码 `ES.v.0`、`ES.v.1` 和 `ES.v.2` 按当日成交量对一个品种的挂牌合约进行排序，因此 `tenor` 表示成交量名次，并非到期先后。临近换月时，最先到期的合约通常已经失去成交量第一的位置，这时 `tenor` 1 对应的合约反倒比 `tenor` 0 更早到期。凡是要读取期限曲线的研究——包括持有收益、两个到期月之间的曲线斜率及两者的时间间隔——都必须知道对应的是哪份合约。
#
# 每根 K 线都携带其来源合约的 `instrument_id`。Databento 会在不同时期重复使用这些 ID，因此合约代码表是在一段有效日期内将每个 ID 映射到交易所代码。再用代码中的月份字母和年份数字确定合约月份：例如，2011 年 K 线上的 `ESH1` 就是 2011 年 3 月到期的合约。

# %%
hourly = attach_contracts(hourly, load_contract_symbols())
hourly.filter(pl.col("product") == "ES").select(
    "timestamp", "product", "tenor", "raw_symbol", "contract_month", "close", "volume"
).head(9)

# %%
# 成交量排序把较晚到期合约排在较早到期合约之前的频率
rank_order = (
    hourly.group_by("product", pl.col("timestamp").dt.date().alias("date"), "tenor")
    .agg(pl.col("contract_month").last())
    .pivot(on="tenor", index=["product", "date"], values="contract_month")
    .drop_nulls(["0", "1"])
)
inverted = (rank_order["1"] < rank_order["0"]).mean()
# 显示文字：同时有档位 0 和 1 的品种交易日数：`{len(rank_order):,}`
print(f"Product-days with tenors 0 and 1: {len(rank_order):,}")
# 显示文字：在这些品种交易日中，档位 1 早于档位 0 到期的比例为 `{inverted:.1%}`
print(f"  tenor 1 expires before tenor 0 on {inverted:.1%} of them")

# %% [markdown]
# <a id="3-assign-session-dates"></a>
#
# ## 3. 分配交易日
#
# 使用 Polars 表达式高效地新增 `session_date` 列。


# %%
def add_session_date(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 按照 CME 交易时段边界添加 session_date 列。
    #
    # 星期五中部时间下午 4 点以后仍属星期五；CME 在星期六没有交易时段。
    """Add session_date column based on CME session boundaries.

    Friday after 4 PM CT stays as Friday — CME has no Saturday session.
    """
    return (
        df.with_columns(pl.col("timestamp").dt.convert_time_zone("America/Chicago").alias("ts_ct"))
        .with_columns(
            pl.col("ts_ct").dt.date().alias("_ct_date"),
            (pl.col("ts_ct").dt.hour() >= SESSION_END_HOUR_CT).alias("_after_close"),
            # isoweekday: Mon=1 ... Fri=5, Sat=6, Sun=7
            (pl.col("ts_ct").dt.weekday() == 5).alias("_is_friday"),
        )
        .with_columns(
            # 中部时间下午 4 点之后归入次日，星期五除外（星期六没有交易时段）
            pl.when(pl.col("_after_close") & ~pl.col("_is_friday"))
            .then(pl.col("_ct_date") + pl.duration(days=1))
            .otherwise(pl.col("_ct_date"))
            .alias("session_date")
        )
        .drop("ts_ct", "_ct_date", "_after_close", "_is_friday")
    )


# %%
hourly_with_sessions = add_session_date(hourly)

# 显示文字：已分配的交易日（ES 样例）：
print("Session dates assigned (ES sample):")
hourly_with_sessions.filter(pl.col("product") == "ES").select(
    "timestamp", "session_date", "product", "tenor", "close", "volume"
).head(15)

# %% [markdown]
# 以一个日历日内的 ES 近月合约为例：满足 `timestamp <
# 2024-01-08 22:00 UTC` 的 K 线，其 session_date 为 2024-01-08；UTC 时间 22:00（即中部时间 16:00，收市时刻）及以后的 K 线，其 session_date 为 2024-01-09。

# %%
(
    hourly_with_sessions.filter(
        (pl.col("product") == "ES")
        & (pl.col("tenor") == 0)
        & (pl.col("timestamp").dt.date() == pl.lit("2024-01-08").str.to_date())
    )
    .sort("timestamp")
    .select("timestamp", "session_date", "close", "volume")
)

# %% [markdown]
# 看实际行情记录更直观。下图用美国中部时间展示四天的 ES 近月小时收盘价，按各根 K 线所属的交易日着色。星期五的交易时段在中部时间 16:00 结束；星期六没有交易时段；到星期日中部时间 17:00 重新开市，而星期日晚间的 K 线采用**星期一**的颜色，不是星期日的颜色。日历日期与交易日期每个周末都会出现这种分歧。

# %%
_boundary_window = (
    hourly_with_sessions.filter(
        (pl.col("product") == "ES")
        & (pl.col("tenor") == 0)
        & (pl.col("timestamp").dt.date() >= pl.lit("2024-01-05").str.to_date())
        & (pl.col("timestamp").dt.date() <= pl.lit("2024-01-09").str.to_date())
    )
    .with_columns(pl.col("timestamp").dt.convert_time_zone("America/Chicago").alias("ts_ct"))
    .sort("timestamp")
)

_sessions = _boundary_window["session_date"].unique().sort().to_list()
_session_colors = dict(zip(_sessions, ml4t_palette(len(_sessions), categorical=True)))

fig = go.Figure()
for sess in _sessions:
    seg = _boundary_window.filter(pl.col("session_date") == sess)
    fig.add_trace(
        go.Scatter(
            x=seg["ts_ct"].to_list(),
            y=seg["close"].to_list(),
            mode="lines+markers",
            line=dict(color=_session_colors[sess], width=1.5),
            marker=dict(size=5),
            name=str(sess),
        )
    )
# 显示文字：按 CME 交易日着色的小时 K 线
# 显示文字：时间戳（美国中部时间）
# 显示文字：ES 近月收盘价
# 显示文字：交易日
fig.update_layout(
    title="Hourly bars coloured by CME session date",
    xaxis_title="Timestamp (Central Time)",
    yaxis_title="ES front-month close",
    height=420,
    legend_title="Session date",
)
# 显示文字：以中部时间绘制数日收盘价，并按每根 K 线归属的交易时段着色。颜色在下午 4 点而非午夜切换，因此星期日晚间和紧随其后的星期一使用同一种颜色。
show_plotly_with_alt(
    fig,
    "A close-price line over several days in Central Time, coloured by the session each bar "
    "is assigned to. The colour changes at 4 PM rather than at midnight, so a Sunday evening "
    "and the Monday after it carry one colour between them.",
)

# %% [markdown]
# 颜色使交易时段的分界清晰可见：星期日晚间成交的 K 线采用星期一的颜色，因为其所属的 CME 交易时段要到星期一下午才结束。如果使用日历日期，就会把这些 K 线单独划为一天，这一天只包含晚间的几个小时。

# %% [markdown]
# <a id="3b-ratio-back-adjustment"></a>
#
# ## 3b. 向历史价格作比例调整
#
# Databento 的连续合约**未经调整**，因此每次换月时价格都会跳变。在跳点两侧计算出的收益会反映两份合约的价差，而非市场本身的涨跌。下面的换月表给出了这些跳变的幅度。我们用 `instrument_id` 识别换月点，并采用**比例（乘法）**方法回溯调整：
#
# 1. 查找同一序列相邻两行的 `instrument_id` 发生变化的位置。
# 2. 使用**同一个小时**的报价计算比例 = 新合约收盘价 / 旧合约收盘价。
# 3. 向过去累乘各次换月比例（最新价格保持未调整状态）。
# 4. 将全部开、高、低、收价格乘以累计比例。
#
# 第 2 步最容易出错。相邻两行不一定对应相邻两个小时：一次 ES 近月换月，是从旧合约星期五上午的最后一根 K 线，跳到 57 小时后新合约星期日晚间的开盘。若用新合约开盘价除以旧合约收盘价，就会把不同日期的价格相除，把周末的市场涨跌也吸收进调整因子。这样，当持有人实际赚取了收益时，调整后的序列却会显示零收益。旧合约最后一个小时，准备换入的合约通常在下一成交量档位仍有报价。`data.futures.roll` 优先用该小时的两个报价配对；如不可用，则退而尝试新合约的第一个小时。如果两个小时都凑不齐两份报价，程序会标记此次换月，而不会无声地混用不同时刻的价格。
#
# 比例调整可以保留**百分比收益率**，这对 IC、动量特征和回测至关重要。相比之下，巴拿马（加法）调整会扭曲较早数据的收益率；如果商品合约累积调整额很大，历史价格甚至可能变成负数。
#
# 不同调整方法的教学说明见 [`06_futures_continuous`](06_futures_continuous.ipynb)。

# %%
# 按（品种、档位）分组排序并检测换月
hourly_sorted = hourly_with_sessions.sort(["product", "tenor", "timestamp"])

roll_table = roll_factors(hourly_sorted)
roll_ratios = roll_table.select("product", "tenor", "timestamp", "ratio")

print(roll_table.group_by("tenor", "basis").len().sort("tenor", "basis"))

# 显示文字：检测到的换月次数：`{len(roll_ratios)}`
print(f"Roll transitions detected: {len(roll_ratios)}")
# 显示文字：发生过换月的品种数：`{roll_ratios['product'].n_unique()}`
print(f"Products with rolls: {roll_ratios['product'].n_unique()}")

# 只看近月：远月档位的成交量较低，成交量领先的合约常来回切换，因此这些档位换月更频繁得多。混合各档位统计，会高估近月的换月次数。
es_rolls = roll_ratios.filter((pl.col("product") == "ES") & (pl.col("tenor") == 0)).sort(
    "timestamp"
)
# 显示文字：ES 近月合约的换月比例（共 `{len(es_rolls)}` 次换月）：
print(f"ES front-month roll ratios ({len(es_rolls)} rolls):")
es_rolls.select("timestamp", "ratio").head(10)

# %% [markdown]
# <a id="ratio-back-adjustment-function"></a>
#
# ### 比例回溯调整函数
#
# 在每个（品种、档位）组内从后向前遍历，逐次累乘换月比例，得到适用于全部 OHLC 价格的累计乘数。


# %%
def ratio_adjust(group: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 对单个（品种、档位）组进行比例回溯调整。
    """Apply ratio back-adjustment to a single (product, tenor) group."""
    group = group.sort("timestamp")

    # 取得本组的换月比例
    group_rolls = roll_ratios.filter(
        (pl.col("product") == group["product"][0]) & (pl.col("tenor") == group["tenor"][0])
    ).select("timestamp", "ratio")

    if len(group_rolls) == 0:
        return group.with_columns(pl.lit(1.0).alias("_cumulative_ratio"))

    # 连接换月比例表
    group = group.join(group_rolls, on="timestamp", how="left").with_columns(
        pl.col("ratio").fill_null(1.0)
    )

    # 累计比例：将所有未来的换月比例相乘（逆序累乘）。
    # 换月前的 K 线要乘以本次换月比例；换月当时及以后的 K 线不乘。
    n = len(group)
    ratios = group["ratio"].to_numpy()
    adj = np.ones(n)
    cumulative = 1.0
    for i in range(n - 1, -1, -1):
        adj[i] = cumulative
        if ratios[i] != 1.0:
            cumulative *= ratios[i]

    return group.with_columns(pl.Series("_cumulative_ratio", adj)).drop("ratio")


# %%
# 逐组应用
adjusted_groups = []
products_tenors = hourly_sorted.select("product", "tenor").unique().sort("product", "tenor")
n_groups = len(products_tenors)

for i, row in enumerate(products_tenors.iter_rows(named=True)):
    group = hourly_sorted.filter(
        (pl.col("product") == row["product"]) & (pl.col("tenor") == row["tenor"])
    )
    adjusted = ratio_adjust(group)
    adjusted_groups.append(adjusted)
    if (i + 1) % 30 == 0 or i == n_groups - 1:
        # 显示文字：已调整 `{i + 1}`/`{n_groups}` 个组
        print(f"  Adjusted {i + 1}/{n_groups} groups")

hourly_adjusted = pl.concat(adjusted_groups)

# %% [markdown]
# <a id="two-price-series-and-no-unlabelled-one"></a>
#
# ### 两套价格序列，每列都要标明口径
#
# 比例调整保留了同一档位的收益率，却改变了价格水平。因此，读者希望从这个数据框获取的两种信息不能由同一列提供。
#
# - `adj_*` 是换月前后连续的调整价格；收益率、动量、波动率和标签均由它构建。
# - `raw_*` 是当时实际报出的价格；计算持有收益、期限结构、展期收益、名义金额和成本需要用它，因为这些指标都要在同一时刻比较合约。
#
# 如果把经过调整的近月和远月价格水平相减，算出的是累积换月历史的影响，而不是期限曲线的形状；偏偏所得数字还颇为可信。因此，数据框同时保留两套价格，并提供 `cum_ratio`，让使用者可以按 `adj_close == raw_close * cum_ratio` 核对两者；同时，完全不提供无前缀的 `open`/`high`/`low`/`close` 列，使用者必须明确选择所需的口径。

# %%
hourly_adjusted = hourly_adjusted.with_columns(
    pl.col("open").alias("raw_open"),
    pl.col("high").alias("raw_high"),
    pl.col("low").alias("raw_low"),
    pl.col("close").alias("raw_close"),
)

# 调整后的 OHLC（乘以累计比例，不做加法）。
hourly_adjusted = hourly_adjusted.with_columns(
    (pl.col("open") * pl.col("_cumulative_ratio")).alias("adj_open"),
    (pl.col("high") * pl.col("_cumulative_ratio")).alias("adj_high"),
    (pl.col("low") * pl.col("_cumulative_ratio")).alias("adj_low"),
    (pl.col("close") * pl.col("_cumulative_ratio")).alias("adj_close"),
).drop("open", "high", "low", "close")

# 显示文字：已对 `{len(hourly_adjusted):,}` 根小时 K 线进行比例调整
print(f"\nRatio adjustment applied to {len(hourly_adjusted):,} hourly bars")

# 显示 ES 近月的调整幅度
es_adj = hourly_adjusted.filter((pl.col("product") == "ES") & (pl.col("tenor") == 0)).sort(
    "timestamp"
)
# 显示文字：ES 近月累计比例范围：`{es_adj['_cumulative_ratio'].min():.4f}` 至 `{es_adj['_cumulative_ratio'].max():.4f}`
print(
    f"ES front month cumulative ratio range: "
    f"{es_adj['_cumulative_ratio'].min():.4f} to {es_adj['_cumulative_ratio'].max():.4f}"
)

# %% [markdown]
# 把两条序列放在一起，最容易看出调整的效果。上图将 ES 近月原始（未调整）收盘价与比例调整后的序列并列绘制：两者在右端重合，因为近期价格是调整的基准；向过去追溯时，各次换月比例相继复合，两条曲线随之分开。下图显示的就是这个累计乘数，每个向下的台阶都对应一次换月，表明同一小时内新合约比旧合约便宜。原始价格把这些换月缺口算成虚假的收益，调整后的序列消除了这些虚假收益。

# %%
es_adj_daily = (
    es_adj.group_by("session_date")
    .agg(
        pl.col("raw_close").last(),
        pl.col("adj_close").last(),
        pl.col("_cumulative_ratio").last().alias("cum_ratio"),
    )
    .sort("session_date")
)
_x = es_adj_daily["session_date"].to_list()

fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    row_heights=[0.68, 0.32],
    vertical_spacing=0.06,
)
fig.add_trace(
    go.Scatter(
        x=_x,
        y=es_adj_daily["raw_close"].to_list(),
        mode="lines",
        line=dict(color=COLORS["copper"], width=1),
        name="Raw (unadjusted)",
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=_x,
        y=es_adj_daily["adj_close"].to_list(),
        mode="lines",
        line=dict(color=COLORS["blue"], width=1),
        name="Ratio-adjusted",
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=_x,
        y=es_adj_daily["cum_ratio"].to_list(),
        mode="lines",
        line=dict(color=COLORS["slate"], width=1),
        name="Cumulative ratio",
        showlegend=False,
    ),
    row=2,
    col=1,
)
fig.add_hline(y=1.0, line=dict(color=COLORS["neutral"], width=1, dash="dot"), row=2, col=1)
# 显示文字：ES 近月原始收盘价与比例调整后的收盘价
# 显示文字：价格序列
fig.update_layout(
    title="ES front month, raw and ratio-adjusted close",
    height=560,
    legend_title="Price series",
)
# 显示文字：价格
fig.update_yaxes(title_text="Price", row=1, col=1)
# 显示文字：累计比例
fig.update_yaxes(title_text="Cumulative ratio", row=2, col=1)
# 显示文字：交易日
fig.update_xaxes(title_text="Session date", row=2, col=1)
# 显示文字：上图是整个历史区间内未调整和经比例调整的近月价格序列。未调整曲线每次换月时都有跳变，而调整后的曲线平滑通过相同的日期。下图是累计调整比例：曲线呈阶梯状，只在换月日发生变化，并且始终接近一。
show_plotly_with_alt(
    fig,
    "Above, the unadjusted and ratio-adjusted front-month price series over the full "
    "history. The unadjusted line steps at each roll while the adjusted one runs through the "
    "same dates without a break. Below, the cumulative adjustment ratio: a staircase that "
    "changes only on roll dates and stays close to one.",
)

# %% [markdown]
# 下面的聚合步骤将使用调整后的数据框，替换先前的小时数据框。`cum_ratio` 得以保留，因此原始与调整后的价格仍可相互核对。

# %%
hourly_with_sessions = hourly_adjusted.rename({"_cumulative_ratio": "cum_ratio"})

# %% [markdown]
# <a id="4-aggregate-to-daily-ohlcv"></a>
#
# ## 4. 聚合为日 OHLCV
#
# 按交易时段边界将小时 K 线聚合成日 K 线。调整后（`adj_*`）与原始（`raw_*`）两套序列采用相同的聚合方式：
# - **开盘价**：第一根 K 线的开盘价。
# - **最高价**：所有小时最高价中的最大值。
# - **最低价**：所有小时最低价中的最小值。
# - **收盘价**：最后一根 K 线的收盘价。
# - **成交量**：所有小时成交量之和。
#
# 合约相关列（`instrument_id`、`raw_symbol`、`contract_month`）取最后一根 K 线的值。因此，若该交易日序列切换了合约，这些列描述的是报出 `raw_close` 的那份合约。

# %%
# 按 session_date、product 和 tenor 分组，聚合为日 K 线
daily = (
    hourly_with_sessions.sort(["product", "tenor", "timestamp"])
    .group_by(["session_date", "product", "tenor"])
    .agg(
        [
            pl.col("adj_open").first(),
            pl.col("adj_high").max(),
            pl.col("adj_low").min(),
            pl.col("adj_close").last(),
            pl.col("raw_open").first(),
            pl.col("raw_high").max(),
            pl.col("raw_low").min(),
            pl.col("raw_close").last(),
            pl.col("cum_ratio").last(),
            pl.col("instrument_id").last(),
            pl.col("raw_symbol").last(),
            pl.col("contract_month").last(),
            pl.col("volume").sum(),
            pl.len().alias("bar_count"),
            pl.col("timestamp").min().alias("session_start"),
            pl.col("timestamp").max().alias("session_end"),
        ]
    )
    .sort(["product", "tenor", "session_date"])
)

# 显示文字：日 K 线数：`{len(daily):,}`
print(f"Daily bars: {len(daily):,}")
print(f"Products: {daily['product'].n_unique()}")
# 显示文字：交易日期范围：`{daily['session_date'].min()}` 至 `{daily['session_date'].max()}`
print(f"Session date range: {daily['session_date'].min()} to {daily['session_date'].max()}")

# %%
es_daily = daily.filter((pl.col("product") == "ES") & (pl.col("tenor") == 0))
# 显示文字：ES 近月日 K 线（前 20 个交易时段）：
print("ES front month daily bars (first 20 sessions):")
es_daily.select(
    "session_date", "adj_open", "adj_high", "adj_low", "adj_close", "volume", "bar_count"
).head(20)

# %% [markdown]
# <a id="5-validate-aggregation"></a>
#
# ## 5. 验证聚合结果
#
# 日频数据框有两项值得测量的内容，但它们能证明的事情不同。
#
# **每个交易时段包含的 K 线数**确实有信息含量：这是参与构建每根日 K 线的小时 K 线数量。看其分布，就能辨认哪些时段较短，以及它们为什么较短。
#
# **OHLC 价格约束**则不能用同样的方式验证聚合。这里每个日价格都从小时价格中选出，并非由多个价格算出：日开盘价是时段内的第一个开盘价，日收盘价是最后一个收盘价，日最高价是所有小时最高价之最大，日最低价是所有小时最低价之最小。只要每根小时 K 线的开盘和收盘都介于低价与高价之间（low ≤ open, close ≤ high），日 K 线就自然满足同样的关系：全时段的最低价不会高于第一根小时 K 线自己的最低价，而后者又不会高于其开盘价。所以下面的检查无法发现聚合方式本身有误。它能发现的是输入的小时 K 线本身有问题，或后来有人修改了代码，用算术计算取代原来的取值。由于这里的关系是精确成立的，只要出现任何越界，都值得调查。

# %%
bar_counts = daily.group_by("bar_count").len().sort("bar_count")
typical_sessions = daily.filter(pl.col("bar_count").is_between(20, 24))
# 显示文字：常规交易时段（20–24 根小时 K 线）：`{len(typical_sessions):,}` / `{len(daily):,}`
print(f"Typical sessions (20-24 bars): {len(typical_sessions):,} / {len(daily):,}")

# 突出出现次数最多的组，即众数组；完整的 23 小时交易时段占绝大多数。
_modal_bars = bar_counts.sort("len", descending=True)["bar_count"][0]
fig = go.Figure(
    go.Bar(
        x=bar_counts["bar_count"].to_list(),
        y=bar_counts["len"].to_list(),
        marker_color=[
            COLORS["amber"] if bc == _modal_bars else COLORS["slate"]
            for bc in bar_counts["bar_count"].to_list()
        ],
    )
)
# 显示文字：`{_modal_bars}` 小时的交易时段
fig.add_annotation(
    x=_modal_bars,
    y=bar_counts.filter(pl.col("bar_count") == _modal_bars)["len"][0],
    text=f"{_modal_bars}-hour session",
    showarrow=True,
    arrowhead=2,
    yshift=6,
)
# 显示文字：每个交易时段的小时 K 线数
# 显示文字：该交易时段内的小时 K 线数
# 显示文字：日 K 线数量
fig.update_layout(
    title="Hourly bars per session",
    xaxis_title="Hourly bars in the session",
    yaxis_title="Number of daily bars",
    height=420,
    showlegend=False,
    xaxis=dict(dtick=2),
)
# 显示文字：直方图展示各日交易时段分别含有多少根小时 K 线。代表完整时段的柱子远高于其余各柱，左侧是由较短时段形成的稀疏尾部。
show_plotly_with_alt(
    fig,
    "A histogram of how many hourly bars each daily session contains. One column towers over "
    "the rest at the full-length session, with a thin tail of shorter sessions to its left.",
)

# %% [markdown]
# 有一组占据绝对多数：完整时段是远高于其他组的众数。位于其左侧的情况都有原因，包括节假日、半日交易，以及流动性很低、一天中部分时段完全没有成交记录的远月档位。尾部数量虽少，却应该保留在图上：只有少数小时 K 线的交易日，日最高价和最低价所能说明的情况远不如其他交易日。

# %%
# 检查 OHLC 价格约束
ohlc_check = daily.with_columns(
    [
        (pl.col("adj_low") <= pl.col("adj_open")).alias("low_le_open"),
        (pl.col("adj_low") <= pl.col("adj_close")).alias("low_le_close"),
        (pl.col("adj_high") >= pl.col("adj_open")).alias("high_ge_open"),
        (pl.col("adj_high") >= pl.col("adj_close")).alias("high_ge_close"),
    ]
)

# 显示文字：对 `{len(ohlc_check):,}` 根日 K 线检查 OHLC 价格约束：
print(f"OHLC invariants over {len(ohlc_check):,} daily bars:")
for col in ["low_le_open", "low_le_close", "high_ge_open", "high_ge_close"]:
    breaches = int((~ohlc_check[col]).sum())
    status = "[OK]" if breaches == 0 else "[FAIL]"
    print(f"  {status} {col}: {breaches} breaches")

# %% [markdown]
# <a id="6-coverage-summary"></a>
#
# ## 6. 覆盖情况汇总
#
# 汇总各品种的日频数据覆盖情况。

# %%
# 各品种的覆盖情况
coverage = (
    daily.group_by("product")
    .agg(
        [
            pl.col("session_date").min().alias("start_date"),
            pl.col("session_date").max().alias("end_date"),
            pl.len().alias("total_bars"),
            pl.col("tenor").n_unique().alias("tenors"),
        ]
    )
    .sort("product")
)

# 显示文字：各品种的日频数据覆盖情况：
print("Daily data coverage by product:")
coverage

# %%
tenor_coverage = (
    daily.group_by("tenor")
    .agg(
        pl.col("product").n_unique().alias("products"),
        pl.len().alias("total_bars"),
    )
    .sort("tenor")
)
# 显示文字：按合约档位划分的覆盖情况：
print("Coverage by tenor:")
tenor_coverage

# %% [markdown]
# <a id="7-save-daily-data"></a>
#
# ## 7. 保存日频数据
#
# 保存按交易时段聚合的日频数据，供后续使用。

# %%
# 创建输出目录
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 保存合并后的日频数据文件
output_path = OUTPUT_DIR / "continuous_daily.parquet"
daily.write_parquet(output_path)
roll_table.write_parquet(OUTPUT_DIR / "roll_factors.parquet")
print(f"Saved: {_rel(output_path)}")
# 显示文字：大小：`{output_path.stat().st_size / 1000000.0:.1f}` MB
print(f"Size: {output_path.stat().st_size / 1e6:.1f} MB")

# %%
# 另按品种保存文件，以便使用
per_product_dir = OUTPUT_DIR / "by_product"
per_product_dir.mkdir(exist_ok=True)

for product in products:
    product_df = daily.filter(pl.col("product") == product)
    product_path = per_product_dir / f"{product}.parquet"
    product_df.write_parquet(product_path)

# 显示文字：按品种拆分的文件已保存至：`{_rel(per_product_dir)}`/
print(f"\nSaved per-product files to: {_rel(per_product_dir)}/")
print(f"Products: {len(products)}")

# %% [markdown]
# <a id="8-using-the-daily-data"></a>
#
# ## 8. 使用日频数据
#
# 现在可以通过 `load_cme_futures()` 访问日频数据（日频为默认频率）。这一加载器定义在 `data/__init__.py` 中，可供后续章节使用。

# %%
es_nq_2024 = (
    pl.read_parquet(OUTPUT_DIR / "continuous_daily.parquet")
    .filter(
        pl.col("product").is_in(["ES", "NQ"])
        & (pl.col("tenor") == 0)
        & (pl.col("session_date") >= pl.lit("2024-01-01").str.to_date())
        & (pl.col("session_date") <= pl.lit("2024-12-31").str.to_date())
    )
    .sort("session_date", "product")
)
# 显示文字：ES 和 NQ 近月，2024 年：`{len(es_nq_2024)}` 根日 K 线
print(f"ES + NQ front month, 2024: {len(es_nq_2024)} daily bars")
es_nq_2024.head(10)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **CME 交易时段于中部时间下午 4 点结束**，而非在 UTC 午夜结束。收市日期就是交易日期，因此星期日晚间的交易计入星期一。
# 2. **按交易时段聚合，而非按日历日期聚合。** 按 UTC 日期分组，会把一个交易时段拆到两行中，同时让一根日 K 线的开、高、低、收来自两个不同的交易时段。后续步骤无法恢复正确结果，而所得数据框从外观上却看不出异常。
# 3. **先按品种和档位分别做比例回溯调整，再聚合。** 顺序很重要：若先聚合后调整，日最高价和日最低价可能取自换月点两侧、口径不同的价格。这段历史中的累计比例一直在一附近，流动性充足的合约经历一连串季度换月时通常呈现这样的结果。
# 4. **交易时段长度有一个众数，偏离者各有原因。** 多数交易时段覆盖完整交易日。较短的时段可能是节假日、部分交易日或流动性不足以持续产生成交记录的远月档位。与其只报一个汇总值，不如画出分布，因为需要解释的正是尾部。
# 5. **永远不会失败的检查无法检验所声称的性质。** 日 OHLC 的约束由四次取值而非四次计算自然导出，所以任何有效的小时输入都会满足它。花一行代码执行检查仍有价值：它能发现损坏的输入 K 线，或者今后有人把原本的取值操作改成计算。本节明确了检查发现的是哪一类问题，不会暗示它验证了聚合算法的正确性。
# 6. **`tenor` 表示成交量名次，期限曲线则应按合约月份读取。** 日频数据框保留每一行报价的具体合约，因此期限结构特征可以按到期次序排列两个价格并计算它们相隔多久，无需假定成交量排第二的就一定是下一到期月的合约。
#
# <a id="next-steps"></a>
#
# ## 后续学习
#
# - [`06_futures_continuous`](06_futures_continuous.ipynb)：换月检测及其他调整方法（巴拿马调整和日历调整）。
# - **第 8 章**：期货日频数据的特征工程。
# - **第 16 章**：使用交易时段归属正确的收益率进行回测。
