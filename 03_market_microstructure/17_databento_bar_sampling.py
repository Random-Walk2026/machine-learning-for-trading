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
# <a id="databento-mbo-multi-day-bar-calibration-study"></a>
#
# # DataBento MBO：跨交易日校准柱线参数
#
# **第 3 章：市场微观结构**
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
#
# 用 NVDA 的 10 个交易日 MBO 数据校准柱线采样参数，这是单日 ITCH 样本无法支持的。本研究考察：日成交量的变化会使每天的柱数波动多少？不平衡柱的参数在不同市场条件下是否稳健？
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本笔记本后，你将能够：
# - 用 Polars 流式处理高效载入多个交易日的 MBO 成交数据。
# - 量化每日成交量的差异及其对固定阈值柱数的影响。
# - 围绕目标日柱数，校准成交额柱、成交量柱和不平衡柱的阈值。
# - 根据逐日诊断提出适合生产环境的校准方法。
#
# <a id="book-reference"></a>
#
# ## 书中对应内容
#
# §3.4《采样的艺术》中关于多日校准的段落，涉及固定阈值不平衡柱。
#
# <a id="prerequisites"></a>
#
# ## 先决条件
#
# - DataBento XNAS-ITCH MBO Parquet 文件位于 `data/equities/market/microstructure/market_by_order/NVDA/`（2024 年 11 月的 10 个交易日）。
#
# ---

# %% [markdown]
# <a id="1-setup"></a>
#
# ## 1. 环境设置

# %%
# 中文说明
# DataBento MBO 跨日柱线校准研究：在多个交易日上校准采样参数。
"""DataBento MBO: Multi-Day Bar Calibration Study — calibrating bar sampling parameters across trading days."""

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import seaborn as sns
from scipy import stats

# 导入 ML4T 的路径解析工具及 MBO 数据加载器。
from data import load_mbo_data
from utils.paths import get_output_dir
from utils.style import show_with_alt

# %% tags=["parameters"]
# 正常运行的默认值；持续集成测试通过 Papermill 注入覆盖参数。
N_DAYS = 10  # 要分析的交易日数。
MAX_ROWS_PER_DAY = 0  # 0 = all rows

# %%
# 样式配置。
sns.set_style("whitegrid")

# Polars 显示配置。

# %%
# 目录与配置。
OUTPUT_DIR = get_output_dir(3, "databento")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SYMBOL = "NVDA"
# 通过标准加载器取得文件路径，兼容旧布局和新布局。
data_files = load_mbo_data(symbols=[SYMBOL], list_files=True)
SYMBOL_DATA_DIR = data_files[0].parent if data_files else None

# 多日分析配置。
TARGET_BARS_PER_DAY = 500  # 常规交易时段为 6.5 小时，目标约为每分钟 1 根柱线。
THRESHOLD_LABEL_FMTS = {
    "time": lambda t: f"{int(t)}m",
    "tick": lambda t: f"{int(t):,}",
    "volume": lambda t: f"{int(t / 1000)}K",
    "dollar": lambda t: f"${int(t / 1000)}K",
}

# 统一 MAX_ROWS_PER_DAY 参数，0 表示不设上限。
if MAX_ROWS_PER_DAY == 0:
    MAX_ROWS_PER_DAY = None

# %% [markdown]
# <a id="2-multi-day-data-loading"></a>
#
# ## 2. 载入多日数据
#
# 载入多日成交数据，为校准做准备。筛选至常规交易时段（RTH，美东时间 9:30–16:00；原文给出的 UTC 范围为 13:30–21:00，实际代码按当地时间处理）。

# %% [markdown]
# <a id="load-single-day-trades"></a>
#
# ### 载入单日成交
#
# 解析一个 Parquet 文件，得到常规时段的成交及其主动方分类。


# %%
def _load_day_trades(file_path: Path, max_rows_per_day: int | None = None) -> pl.DataFrame:
    # 中文说明
    # 读取并处理一个日度 Parquet 文件的成交消息。
    #
    # 筛选 America/New_York 的常规时段（09:30–16:00），按 DataBento 的 Trade 记录约定映射成交主动方。
    """Load and process trades from a single daily parquet file.

    Filters to Regular Trading Hours (09:30-16:00 America/New_York) and maps the
    aggressor side from DataBento's Trade-record convention.
    """
    # 从末尾的 8 位数字提取日期，兼容两种布局：Download Center 的 `xnas-itch-YYYYMMDD.mbo.dbn.parquet` 和 API 的 `YYYYMMDD.parquet`。
    date_str = re.search(r"(\d{8})", file_path.stem).group(1)
    trade_date = f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]}"

    # 载入原始 MBO 数据。
    df = pl.read_parquet(file_path)

    # 统一事件时间列名，API 文件使用 `ts_event`。
    if "timestamp" not in df.columns and "ts_event" in df.columns:
        df = df.rename({"ts_event": "timestamp"})

    # 选择列。
    df = df.select(["timestamp", "action", "side", "price", "size"])

    # 转换时间戳：使用 UTC，但为后续处理去掉时区标记。
    df = df.with_columns(pl.col("timestamp").cast(pl.Datetime("ns")))

    # 只筛选成交报告（action == 'T'）。
    df = df.filter(pl.col("action") == "T")

    # 常规时段为 America/New_York 的 09:30–16:00。先将 UTC 时刻换算为交易所当地时间，使 EDT 与 EST 时期的窗口都准确。固定 UTC 窗口可能误纳入一小时盘前交易。
    _et = pl.col("timestamp").dt.replace_time_zone("UTC").dt.convert_time_zone("America/New_York")
    df = df.filter(
        ((_et.dt.hour() > 9) | ((_et.dt.hour() == 9) & (_et.dt.minute() >= 30)))
        & (_et.dt.hour() < 16)
    )

    # 添加日期列。
    df = df.with_columns(pl.lit(trade_date).alias("date"))

    # 对于 Trade（T）记录，DataBento 用 `side` 表示成交主动方：B = 买方发起（+1），A = 卖方发起（-1），N = 未知（0）。
    # （按原有挂单方向解读 `side` 的方式适用于 Fill `F` 记录，不适用于 `T` 记录。）
    df = df.with_columns(
        pl.when(pl.col("side") == "B")
        .then(1)
        .when(pl.col("side") == "A")
        .then(-1)
        .otherwise(0)
        .alias("side_num")
    )

    # 选择最终保留的列。
    df = df.select(
        [
            "timestamp",
            "date",
            pl.col("price"),
            pl.col("size").alias("volume"),
            pl.col("side_num").alias("side"),
        ]
    )

    if max_rows_per_day is not None:
        df = df.head(max_rows_per_day)

    return df


# %% [markdown]
# <a id="combine-multi-day-trades"></a>
#
# ### 合并多日成交
#
# 寻找各日文件，依次调用辅助函数载入，最后合并为一个数据表。


# %%
def load_multiday_trades(
    data_dir: Path, n_days: int, max_rows_per_day: int | None = None
) -> pl.DataFrame:
    # 中文说明
    # 载入多个交易日的成交数据。
    #
    # 参数
    # ----------
    # data_dir : Path
    #     存放各日 Parquet 文件的目录。
    # n_days : int
    #     要载入的交易日数。
    # max_rows_per_day : int，可选
    #     限制每日行数，用于测试。
    #
    # 返回值
    # -------
    # pl.DataFrame
    #     合并的成交数据，含 timestamp、date（str）、price、volume、side 列。
    """Load trade data from multiple days.

    Parameters
    ----------
    data_dir : Path
        Directory containing daily parquet files
    n_days : int
        Number of trading days to load
    max_rows_per_day : int, optional
        Limit rows per day (for testing)

    Returns
    -------
    pl.DataFrame
        Combined trades with columns: timestamp, date (str), price, volume, side
    """
    data_files = sorted(data_dir.glob("*.parquet"))[:n_days]

    if not data_files:
        # 显示文字：在 `{data_dir}` 中找不到数据文件
        print(f"No data files found in {data_dir}")
        return pl.DataFrame()

    all_trades = []

    for file_path in data_files:
        df = _load_day_trades(file_path, max_rows_per_day)
        all_trades.append(df)
        # 从载入的数据表中提取日期以便记录日志。
        trade_date = df["date"][0] if len(df) > 0 else file_path.name
        # 显示文字：`{trade_date}`：`{len(df):,}` 笔成交
        print(f"  {trade_date}: {len(df):,} trades")

    if not all_trades:
        return pl.DataFrame()

    combined = pl.concat(all_trades).sort(["date", "timestamp"])
    # 显示文字：合计 `{len(all_trades)}` 天，共 `{len(combined):,}` 笔成交
    print(f"\nTotal: {len(combined):,} trades across {len(all_trades)} days")

    return combined


# %%
# 载入多个交易日的成交数据。
# 显示文字：正在载入 `{SYMBOL}` 的 `{N_DAYS}` 天成交数据……
print(f"Loading {N_DAYS} days of {SYMBOL} trade data...\n")
trades = load_multiday_trades(SYMBOL_DATA_DIR, n_days=N_DAYS, max_rows_per_day=MAX_ROWS_PER_DAY)

if len(trades) == 0:
    # 显示文字：未载入任何成交，请检查数据目录。
    print("No trade data loaded. Check data directory.")
    trades = None

# %% [markdown]
# <a id="trades-with-no-aggressor-side"></a>
#
# ### 没有主动方标签的成交
#
# 如果无法确定主动方，DataBento 就将成交标为 `N`，本例将该方向映射为零。成交量柱和不平衡柱都不能用这样的记录：前者需要将柱内成交量拆分为买量和卖量，后者要累积带符号的订单流。成交笔数柱和成交额柱原本可以使用这类成交，时间柱更完全不看方向。
#
# 然而，这里要在各采样器之间比较，必须使用相同的一组成交。因此统一只使用有方向标签的成交，并打印被排除的占比。在流动性好的股票中这一比例并不小；用这些柱线与当日全部成交笔数比较时，需要知道两者的口径差别。

# %%
if trades is not None and len(trades) > 0:
    classified = trades.filter(pl.col("side") != 0)
    unclassified = len(trades) - len(classified)
    # 显示文字：`{len(trades):,}` 笔成交中有 `{unclassified:,}` 笔无主动方标签（`{unclassified / len(trades):.1%}`）；下面各种柱线都用剩余 `{len(classified):,}` 笔构建。
    print(
        f"{unclassified:,} of {len(trades):,} trades carry no aggressor side "
        f"({unclassified / len(trades):.1%}); every bar type below is built from the "
        f"remaining {len(classified):,}."
    )
    trades_all_sides = trades
    trades = classified

# %% [markdown]
# <a id="3-daily-volume-profile"></a>
#
# ## 3. 各交易日的成交量概况
#
# 校准柱线阈值之前，先了解交易活动每天有多大差异，由此判断为何只在一天上校准并不充分。

# %%
if trades is not None and len(trades) > 0:
    # 这里使用当天所有成交，包括没有主动方的记录，因为本节描述的是全天交易，而非各采样器能用的子样本。
    daily_stats = (
        trades_all_sides.group_by("date")
        .agg(
            [
                pl.len().alias("trade_count"),
                pl.col("volume").sum().alias("total_volume"),
                (pl.col("price") * pl.col("volume")).sum().alias("dollar_volume"),
                pl.col("price").mean().alias("avg_price"),
            ]
        )
        .sort("date")
    )

    # 添加派生指标。
    daily_stats = daily_stats.with_columns(
        [
            (pl.col("dollar_volume") / 1e6).alias("dollar_volume_M"),
            (pl.col("total_volume") / 1e6).alias("volume_M"),
        ]
    )

    # 显示文字：=== 每日交易概况 ===
    print("=== Daily Trading Profile ===\n")
    print(daily_stats.select(["date", "trade_count", "volume_M", "dollar_volume_M"]))

    # 计算变异程度。
    cv_trades = daily_stats["trade_count"].std() / daily_stats["trade_count"].mean()
    cv_volume = daily_stats["total_volume"].std() / daily_stats["total_volume"].mean()
    cv_dollar = daily_stats["dollar_volume"].std() / daily_stats["dollar_volume"].mean()

    # 显示文字：=== 日间变异（变异系数 CV = 标准差/均值）===
    print("\n=== Day-to-Day Variability (CV = StdDev/Mean) ===")
    # 显示文字：成交笔数 CV：`{cv_trades:.2%}`
    print(f"  Trade count CV: {cv_trades:.2%}")
    # 显示文字：成交量 CV：`{cv_volume:.2%}`
    print(f"  Volume CV:      {cv_volume:.2%}")
    # 显示文字：美元成交额 CV：`{cv_dollar:.2%}`
    print(f"  Dollar volume CV: {cv_dollar:.2%}")
    widest = max(cv_trades, cv_volume, cv_dollar)
    # 显示文字：结论：其中变异最大的是 `{widest:.0%}`，因此按一天校准的阈值不能直接推广至次日。
    print(
        f"\nConclusion: the widest of these is {widest:.0%}, so a threshold calibrated on "
        f"one day does not carry to the next."
    )

# %% [markdown]
# <a id="4-bar-samplers"></a>
#
# ## 4. 柱线采样器
#
# 从 ml4t.engineer.bars 导入向量化的柱线采样器。

# %%
# 导入柱线采样器。
from ml4t.engineer.bars import (
    DollarBarSampler,
    ImbalanceBarSampler,
    TickBarSampler,
    TickImbalanceBarSampler,
    VolumeBarSampler,
)

# 显示文字：柱线采样器已成功导入
print("Bar samplers imported successfully")

# %% [markdown]
# <a id="5-calibration-functions"></a>
#
# ## 5. 校准函数
#
# 定义构建柱线和计算校准统计量的函数。

# %% [markdown]
# <a id="time-bar-construction"></a>
#
# ### 构建时间柱
#
# 把成交按固定时间间隔分组，构建开高低收量（OHLCV）柱线。


# %%
def _build_time_bars(day_trades: pl.DataFrame, threshold: float) -> pl.DataFrame:
    # 中文说明
    # 使用 group_by_dynamic 将成交汇总为时间柱。
    """Aggregate trades into time bars using group_by_dynamic."""
    return (
        day_trades.group_by_dynamic("timestamp", every=f"{int(threshold)}m")
        .agg(
            [
                pl.col("price").first().alias("open"),
                pl.col("price").max().alias("high"),
                pl.col("price").min().alias("low"),
                pl.col("price").last().alias("close"),
                pl.col("volume").sum().alias("volume"),
                pl.len().alias("tick_count"),
            ]
        )
        .filter(pl.col("volume") > 0)
    )


# %% [markdown]
# <a id="imbalance-bar-construction"></a>
#
# ### 构建不平衡柱
#
# 筛选出主动方向已知的成交，并建立不平衡柱。


# %%
def _build_imbalance_bars(
    day_trades: pl.DataFrame, bar_type: str, threshold: float, alpha: float
) -> pl.DataFrame | None:
    # 中文说明
    # 根据方向已知的成交，构建成交量或成交笔数不平衡柱。
    #
    # 若有方向的成交不足 50%，则返回 None。
    """Build volume or tick imbalance bars from trades with known side.

    Returns None if fewer than 50% of trades have a classified side.
    """
    usable = day_trades.filter(pl.col("side") != 0)
    if len(usable) < len(day_trades) * 0.5:
        return None

    if bar_type == "imbalance":
        # 成交量不平衡柱（VIB）：θ = Σ b_t × v_t。
        sampler = ImbalanceBarSampler(expected_ticks_per_bar=int(threshold), alpha=alpha)
    else:
        # 成交笔数不平衡柱（TIB）：θ = Σ b_t。
        sampler = TickImbalanceBarSampler(expected_ticks_per_bar=int(threshold), alpha=alpha)

    return sampler.sample(usable)


# %% [markdown]
# <a id="build-bars-for-a-day"></a>
#
# ### 构建一天的柱线
#
# 将一个交易日的数据交给对应类型的采样器。


# %%
def build_bars_for_day(
    day_trades: pl.DataFrame,
    bar_type: str,
    threshold: float,
    alpha: float = 0.1,
) -> pl.DataFrame | None:
    # 中文说明
    # 按给定参数构建单日柱线。
    #
    # 参数
    # ----------
    # day_trades : pl.DataFrame
    #     一天的成交（timestamp、price、volume、side）。
    # bar_type : str
    #     类型取 'time'、'tick'、'volume'、'dollar'、'imbalance'、'tick_imbalance' 之一。
    # threshold : float
    #     柱线阈值，含义取决于 bar_type。
    # alpha : float
    #     不平衡柱指数加权移动平均的 alpha 系数。
    #
    # 返回值
    # -------
    # pl.DataFrame 或 None
    #     OHLCV 柱线；数据不足时返回 None。
    """Build bars for a single day with given parameters.

    Parameters
    ----------
    day_trades : pl.DataFrame
        Trades for one day (timestamp, price, volume, side)
    bar_type : str
        One of: 'time', 'tick', 'volume', 'dollar', 'imbalance', 'tick_imbalance'
    threshold : float
        Bar threshold (meaning depends on bar_type)
    alpha : float
        EWMA alpha for imbalance bars

    Returns
    -------
    pl.DataFrame or None
        OHLCV bars or None if insufficient data
    """
    if len(day_trades) < 100:
        return None

    try:
        if bar_type == "time":
            bars = _build_time_bars(day_trades, threshold)
        elif bar_type == "tick":
            sampler = TickBarSampler(ticks_per_bar=int(threshold))
            bars = sampler.sample(day_trades)
        elif bar_type == "volume":
            sampler = VolumeBarSampler(volume_per_bar=threshold)
            bars = sampler.sample(day_trades)
        elif bar_type == "dollar":
            sampler = DollarBarSampler(dollars_per_bar=threshold)
            bars = sampler.sample(day_trades)
        elif bar_type in ("imbalance", "tick_imbalance"):
            bars = _build_imbalance_bars(day_trades, bar_type, threshold, alpha)
            if bars is None:
                return None
        else:
            raise ValueError(f"Unknown bar_type: {bar_type}")

        return bars if len(bars) > 10 else None

    except Exception as e:
        # 显示文字：构建 `{bar_type}` 柱线时出错：`{e}`
        print(f"Error building {bar_type} bars: {e}")
        return None


# %% [markdown]
# <a id="compute-bar-statistics"></a>
#
# ### 计算柱线统计量
#
# 计算柱线收益率的正态性、自相关和方差比等统计性质。


# %%
def compute_bar_statistics(bars: pl.DataFrame) -> dict | None:
    # 中文说明
    # 计算柱线收益率的统计性质。
    #
    # 指标说明：
    # - **Jarque-Bera（JB）**：检验收益率分布偏离正态分布的程度。数值越低，分布越接近正态。JB=0 表示完全符合正态特征，较高值提示厚尾或偏态。事件驱动柱线的 JB 通常低于时间柱。
    #
    # - **一阶自相关**：r(t) 与 r(t-1) 的相关性。在有效市场中，该值应接近 0。较高值提示收益率可能具有可预测性，或受到市场微观结构的影响。
    #
    # - **偏度**：衡量收益率分布的不对称程度。0 表示对称。股票收益率分布常呈负偏（左尾较厚）。
    #
    # - **峰度**：衡量分布的尾部厚度。这里采用超额峰度，正态分布的超额峰度为 0。正值表示厚尾。金融收益率分布的超额峰度通常大于 0。
    #
    # - **方差比 VR(q)**：Var(q 期收益率) / (q × Var(1 期收益率))。在随机游走下，VR(q) = 1。VR > 1 表示动量，VR < 1 表示均值回归。
    #
    # 返回值
    # -------
    # dict 或 None
    #     包含各项统计量的字典，数据不足时返回 None。
    """Compute statistical properties for bar returns.

    Metrics explained:
    - **Jarque-Bera (JB)**: Tests deviation from normality. Lower = more normal.
      JB=0 is perfectly normal; higher values indicate fat tails/skewness.
      Event-driven bars typically show lower JB than time bars.

    - **Autocorrelation(1)**: Correlation of r(t) with r(t-1). Should be ~0
      for efficient markets. High values suggest predictability or microstructure effects.

    - **Skewness**: Asymmetry of return distribution. 0 = symmetric.
      Negative skew (fat left tail) is common in equity returns.

    - **Kurtosis**: Tail weight (excess kurtosis, 0 = normal). Positive values
      indicate fat tails. Financial returns typically show kurtosis > 0.

    - **Variance Ratio VR(q)**: Var(q-period returns) / (q × Var(1-period returns)).
      Under random walk, VR(q) = 1. VR > 1 = momentum; VR < 1 = mean reversion.

    Returns
    -------
    dict or None
        Dictionary of statistics or None if insufficient data
    """
    if bars is None or len(bars) < 30:
        return None

    closes = bars["close"].to_numpy()
    returns = np.diff(np.log(closes))
    returns = returns[~np.isnan(returns) & ~np.isinf(returns)]

    if len(returns) < 20:
        return None

    # Jarque–Bera 检验。
    jb_stat, jb_pval = stats.jarque_bera(returns)

    # 分布矩。
    skewness = stats.skew(returns)
    kurtosis = stats.kurtosis(returns)  # 超额峰度。

    # 滞后 1 期的自相关。
    autocorr = np.corrcoef(returns[:-1], returns[1:])[0, 1]

    # 方差比 VR(5)，用于检验随机游走。
    # VR(q) = Var(r_t + ... + r_{t+q-1}) / (q * Var(r_t))
    # 随机游走下，VR(q) = 1。
    q = 5
    if len(returns) > q * 2:
        # 多期收益率。
        multi_returns = np.array([np.sum(returns[i : i + q]) for i in range(len(returns) - q + 1)])
        var_ratio = np.var(multi_returns) / (q * np.var(returns))
    else:
        var_ratio = np.nan

    return {
        "n_bars": len(bars),
        "jb_stat": jb_stat,
        "jb_pval": jb_pval,
        "skewness": skewness,
        "kurtosis": kurtosis,
        "autocorr": autocorr,
        "var_ratio": var_ratio,
        "mean_ret": np.mean(returns) * 100,
        "std_ret": np.std(returns) * 100,
    }


# %% [markdown]
# <a id="6-calibration-experiment"></a>
#
# ## 6. 校准实验
#
# 遍历所有交易日与柱线类型运行校准实验，测试多个阈值，寻找每天约产生 500 根柱线的设定。

# %% [markdown]
# 对这样规模的股票，希望每天产生数百根柱线。以下参数网格围绕各采样器达到该目标所需的阈值展开。测试一个范围而非一个孤立的值，可以看出敏感性：当阈值变动一定幅度时，柱数改变多少，和柱数本身一样，都是采样器的性质。

# %%
CALIBRATION_GRID = {
    "time": [1, 2, 5, 10],  # 分钟。
    "tick": [500, 1000, 2000, 4000],
    "volume": [25_000, 50_000, 100_000, 200_000],
    "dollar": [5_000_000, 10_000_000, 15_000_000, 25_000_000],
}
# 信息柱校准。对持续失衡的订单流（NVDA 的主动买入占比约 52–60%），使用慢速自适应（α=0.001）可防止阈值螺旋变化。

# 成交量不平衡柱（VIB）：θ = Σ b_t × v_t。
# 阈值：E[T] × |2v⁺ - E[v]|。
VIB_EXPECTED_T = [5_000, 10_000, 20_000, 50_000]

# 成交笔数不平衡柱（TIB）：θ = Σ b_t。
# 阈值：E[T] × |2P[b=1] - 1|。
# 若 E[T] 相同，TIB 的柱数约为 VIB 的 800 倍。
TIB_EXPECTED_T = [500, 1_000, 2_000, 3_000]

# 各方案共用参数，采用慢速自适应以防阈值螺旋变化。
IMBALANCE_ALPHA = [0.001]  # 不要取 0.1！采用这里的取值可防止形成反馈循环。
IMBALANCE_WARMUP = 100  # 预热期较长可使初始化更稳定。

# %%
if trades is not None and len(trades) > 0:
    # 显示文字：=== 正在运行校准实验 ===
    print("=== Running Calibration Experiment ===\n")

    # 取得不重复的日期。
    dates = trades["date"].unique().sort().to_list()

    # 保存结果，各单元逐步向其中追加。
    calibration_results = []
    stats_results = []

# %%
if trades is not None and len(trades) > 0:
    for bar_type, thresholds in CALIBRATION_GRID.items():
        print(f"\n{bar_type.upper()} bars:")

        for threshold in thresholds:
            for date in dates:
                day_trades = trades.filter(pl.col("date") == date).drop("date")
                bars = build_bars_for_day(day_trades, bar_type, threshold)

                if bars is not None:
                    bar_stats = compute_bar_statistics(bars)
                    calibration_results.append(
                        {
                            "bar_type": bar_type,
                            "threshold": str(threshold),
                            "threshold_num": float(threshold),
                            "date": date,
                            "n_bars": len(bars),
                            "expected_t": None,
                            "alpha": None,
                        }
                    )
                    if bar_stats:
                        bar_stats["bar_type"] = bar_type
                        bar_stats["threshold"] = str(threshold)
                        bar_stats["date"] = date
                        stats_results.append(bar_stats)

            # 汇总当前阈值的结果。
            threshold_bars = [
                r["n_bars"]
                for r in calibration_results
                if r["bar_type"] == bar_type and r["threshold"] == str(threshold)
            ]
            if threshold_bars:
                # 显示文字：`{threshold:>12}`：每天 `{np.mean(threshold_bars):>6.0f}` 根柱线（±`{np.std(threshold_bars):.0f}`）
                print(
                    f"  {threshold:>12}: {np.mean(threshold_bars):>6.0f} bars/day "
                    f"(±{np.std(threshold_bars):.0f})"
                )

# %% [markdown]
# <a id="imbalance-bar-single-day-helper"></a>
#
# ### 单日不平衡柱辅助函数
#
# 按给定的不平衡柱配置处理一天的成交并追加结果。


# %%
def _process_imbalance_day(
    day_trades, date, sampler_cls, expected_t, alpha, bar_type_name, tkey, cal_results, stat_results
):
    # 中文说明
    # 对单日数据采样不平衡柱，记录校准结果与统计量。
    """Sample imbalance bars for one day and record calibration + stat results."""
    known = day_trades.filter(pl.col("side") != 0)
    if len(known) < 1000:
        return
    try:
        sampler = sampler_cls(
            expected_ticks_per_bar=expected_t,
            alpha=alpha,
            min_bars_warmup=IMBALANCE_WARMUP,
        )
        bars = sampler.sample(known)
    except Exception:
        bars = None
    if bars is not None and len(bars) > 10:
        bar_stats = compute_bar_statistics(bars)
        cal_results.append(
            {
                "bar_type": bar_type_name,
                "threshold": tkey,
                "threshold_num": float(expected_t),
                "date": date,
                "n_bars": len(bars),
                "expected_t": expected_t,
                "alpha": alpha,
            }
        )
        if bar_stats:
            bar_stats.update(
                {
                    "bar_type": bar_type_name,
                    "threshold": tkey,
                    "date": date,
                    "expected_t": expected_t,
                    "alpha": alpha,
                }
            )
            stat_results.append(bar_stats)


# %% [markdown]
# <a id="imbalance-bar-calibration-sweep"></a>
#
# ### 遍历不平衡柱校准参数
#
# 针对一种不平衡柱，遍历不同阈值和 alpha 系数。


# %%
def _calibrate_imbalance_bars(
    trades_df,
    dates,
    expected_t_list,
    alpha_list,
    sampler_cls,
    bar_type_name,
    cal_results,
    stat_results,
):
    # 中文说明
    # 为一种不平衡柱遍历校准参数。
    """Run calibration sweep for one imbalance bar type."""
    for expected_t in expected_t_list:
        for alpha in alpha_list:
            tkey = f"E[T]={expected_t},α={alpha}"
            for date in dates:
                day = trades_df.filter(pl.col("date") == date).drop("date")
                _process_imbalance_day(
                    day,
                    date,
                    sampler_cls,
                    expected_t,
                    alpha,
                    bar_type_name,
                    tkey,
                    cal_results,
                    stat_results,
                )
            bars_et = [
                r["n_bars"]
                for r in cal_results
                if r["bar_type"] == bar_type_name and r.get("expected_t") == expected_t
            ]
            if bars_et:
                # 显示文字：E[T]=`{expected_t:>5}`：每天 `{np.mean(bars_et):>6.0f}` 根柱线（±`{np.std(bars_et):.0f}`）
                print(
                    f"  E[T]={expected_t:>5}: {np.mean(bars_et):>6.0f} bars/day "
                    f"(±{np.std(bars_et):.0f})"
                )


# %%
if trades is not None and len(trades) > 0:
    # 显示文字：成交笔数不平衡柱（TIB）：
    print("\nTICK IMBALANCE BARS (TIBs):")
    # 显示文字：公式：θ = Σ b_t（累积带符号的成交笔数）
    print("  Formula: θ = Σ b_t (accumulate signed ticks)")
    _calibrate_imbalance_bars(
        trades,
        dates,
        TIB_EXPECTED_T,
        IMBALANCE_ALPHA,
        TickImbalanceBarSampler,
        "tick_imbalance",
        calibration_results,
        stats_results,
    )

# %%
if trades is not None and len(trades) > 0:
    # 显示文字：成交量不平衡柱（VIB）：
    print("\nVOLUME IMBALANCE BARS (VIBs):")
    # 显示文字：公式：θ = Σ b_t × v_t（累积带符号成交量）
    print("  Formula: θ = Σ b_t × v_t (accumulate signed volume)")
    _calibrate_imbalance_bars(
        trades,
        dates,
        VIB_EXPECTED_T,
        IMBALANCE_ALPHA,
        ImbalanceBarSampler,
        "volume_imbalance",
        calibration_results,
        stats_results,
    )

# %%
if trades is not None and len(trades) > 0:
    calibration_df = pl.DataFrame(
        calibration_results,
        schema={
            "bar_type": pl.Utf8,
            "threshold": pl.Utf8,
            "threshold_num": pl.Float64,
            "date": pl.Utf8,
            "n_bars": pl.Int64,
            "expected_t": pl.Int64,
            "alpha": pl.Float64,
        },
    )
    stats_df = pl.DataFrame(stats_results)

    # 显示文字：校准运行总次数：`{len(calibration_df):,}`
    print(f"\nTotal calibration runs: {len(calibration_df):,}")
    # 显示文字：统计分析运行次数：`{len(stats_df):,}`
    print(f"Statistical analysis runs: {len(stats_df):,}")

# %% [markdown]
# <a id="7-visualizations"></a>
#
# ## 7. 可视化
#
# 绘图展示校准结果和统计性质的比较。

# %% [markdown]
# <a id="figure-1-daily-volume-profile"></a>
#
# ### 图 1：每日成交量概况

# %%
if trades is not None and "daily_stats" in dir() and len(daily_stats) > 0:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    dates_plot = range(len(daily_stats))
    date_labels = [d[:5] for d in daily_stats["date"].to_list()]  # 月-日（MM-DD）

    # 成交笔数。
    ax = axes[0]
    ax.bar(dates_plot, daily_stats["trade_count"].to_numpy() / 1000, color="steelblue")
    # 显示文字：均值
    ax.axhline(daily_stats["trade_count"].mean() / 1000, color="red", linestyle="--", label="Mean")
    ax.set_xticks(dates_plot)
    ax.set_xticklabels(date_labels, rotation=45, ha="right")
    # 显示文字：成交笔数（千笔）
    ax.set_ylabel("Trades (thousands)")
    # 显示文字：每日成交笔数
    ax.set_title("Daily Trade Count")
    ax.legend()

    # 成交量
    ax = axes[1]
    ax.bar(dates_plot, daily_stats["volume_M"].to_numpy(), color="forestgreen")
    ax.axhline(daily_stats["volume_M"].mean(), color="red", linestyle="--", label="Mean")
    ax.set_xticks(dates_plot)
    ax.set_xticklabels(date_labels, rotation=45, ha="right")
    # 显示文字：成交量（百万股）
    ax.set_ylabel("Volume (millions)")
    # 显示文字：每日成交量
    ax.set_title("Daily Volume")
    ax.legend()

    # 美元成交额。
    ax = axes[2]
    ax.bar(dates_plot, daily_stats["dollar_volume_M"].to_numpy() / 1000, color="coral")
    ax.axhline(
        daily_stats["dollar_volume_M"].mean() / 1000,
        color="red",
        linestyle="--",
        label="Mean",
    )
    ax.set_xticks(dates_plot)
    ax.set_xticklabels(date_labels, rotation=45, ha="right")
    # 显示文字：美元成交额（十亿美元）
    ax.set_ylabel("Dollar Volume (billions)")
    # 显示文字：每日美元成交额
    ax.set_title("Daily Dollar Volume")
    ax.legend()

    # 显示文字：`{SYMBOL}` 每日交易概况（`{N_DAYS}` 天）
    plt.suptitle(f"{SYMBOL} Daily Trading Profile ({N_DAYS} Days)", y=1.02)
    # 显示文字：三幅图按日展示同一只证券在样本期的每日成交笔数、每日成交股数及每日美元成交额。
    show_with_alt(
        fig,
        "Three panels for one symbol over the sample of trading days: the number of trades per day, the shares traded per day, and the dollar value traded per day, each as a series across the days.",
    )

    # 显示文字：上图的离散程度说明为何单日校准的阈值无法直接移用：相同阈值在清淡与繁忙两个交易日面对的成交活动量有实质差异。
    print(
        "\nThe dispersion above is why a threshold calibrated on one day does not "
        "transfer: the same threshold meets a materially different amount of trading "
        "on a quiet day and a busy one."
    )

# %% [markdown]
# <a id="figure-2-bar-count-by-threshold"></a>
#
# ### 图 2：不同阈值下的柱线数量


# %% [markdown]
# <a id="bar-calibration-subplot-helper"></a>
#
# ### 柱线校准子图辅助函数
#
# 为一种柱线绘制日柱数与阈值的关系，并标出误差棒和目标线。


# %%
def _plot_bar_calibration(ax, calibration_df, bar_type):
    # 中文说明
    # 为一种柱线绘制柱数与阈值的关系。
    """Plot bar count vs threshold for one bar type."""
    type_data = calibration_df.filter(
        (pl.col("bar_type") == bar_type) & (pl.col("threshold").str.contains("=").not_())
    )
    if len(type_data) == 0:
        # 显示文字：`{bar_type.title()}` 柱线（无数据）
        ax.set_title(f"{bar_type.title()} Bars (no data)")
        return

    threshold_stats = (
        type_data.group_by(["threshold", "threshold_num"])
        .agg(
            [
                pl.col("n_bars").mean().alias("mean_bars"),
                pl.col("n_bars").std().alias("std_bars"),
            ]
        )
        .sort("threshold_num")
    )

    thresholds = threshold_stats["threshold_num"].to_numpy()
    mean_bars = threshold_stats["mean_bars"].to_numpy()
    std_bars = threshold_stats["std_bars"].fill_null(0).to_numpy()

    ax.errorbar(
        range(len(thresholds)),
        mean_bars,
        yerr=std_bars,
        marker="o",
        capsize=5,
        linewidth=2,
        markersize=8,
    )
    # 显示文字：目标=`{TARGET_BARS_PER_DAY}`
    ax.axhline(
        TARGET_BARS_PER_DAY, color="red", linestyle="--", label=f"Target={TARGET_BARS_PER_DAY}"
    )

    labels = [THRESHOLD_LABEL_FMTS.get(bar_type, str)(t) for t in thresholds]
    ax.set_xticks(range(len(thresholds)))
    ax.set_xticklabels(labels)
    ax.set_xlabel("Threshold")
    # 显示文字：每日柱数
    ax.set_ylabel("Bars per Day")
    ax.set_title(f"{bar_type.title()} Bars")
    ax.legend()


# %%
if "calibration_df" in dir() and len(calibration_df) > 0:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    for i, bar_type in enumerate(["tick", "volume", "dollar", "time"]):
        _plot_bar_calibration(axes[i // 2, i % 2], calibration_df, bar_type)

    # 显示文字：柱线数量校准（`{SYMBOL}`，`{N_DAYS}` 天）
    plt.suptitle(f"Bar Count Calibration ({SYMBOL}, {N_DAYS} Days)", y=1.02)
    # 显示文字：每种柱线一幅图，展示相应采样器在各候选阈值下的每日柱数，可据此读出达到目标柱数的阈值。
    show_with_alt(
        fig,
        "One panel per bar type, each plotting the number of bars produced per day against the candidate threshold values swept for that sampler, so the threshold giving a target bar count can be read off.",
    )

# %% [markdown]
# <a id="figure-3-statistical-properties-comparison"></a>
#
# ### 图 3：统计性质比较

# %%
if "stats_df" in dir() and len(stats_df) > 0:
    # 为每类柱线选择最接近目标 500 根的阈值。
    best_thresholds = {}

    for bar_type in ["time", "tick", "volume", "dollar"]:
        type_cal = calibration_df.filter(
            (pl.col("bar_type") == bar_type) & (pl.col("threshold").str.contains("=").not_())
        )
        if len(type_cal) > 0:
            thresh_means = type_cal.group_by("threshold").agg(
                pl.col("n_bars").mean().alias("mean_bars")
            )
            # 寻找最接近目标的阈值。
            thresh_means = thresh_means.with_columns(
                (pl.col("mean_bars") - TARGET_BARS_PER_DAY).abs().alias("dist")
            )
            best = thresh_means.sort("dist").head(1)["threshold"].item()
            best_thresholds[bar_type] = str(best)

# %%
if "stats_df" in dir() and len(stats_df) > 0:
    # 从校准结果中找出最佳 TIB 设置并添加进来。
    tib_cal = calibration_df.filter(pl.col("bar_type") == "tick_imbalance")
    if len(tib_cal) > 0:
        tib_means = tib_cal.group_by("threshold").agg(pl.col("n_bars").mean().alias("mean_bars"))
        tib_means = tib_means.with_columns(
            (pl.col("mean_bars") - TARGET_BARS_PER_DAY).abs().alias("dist")
        )
        best_tib = tib_means.sort("dist").head(1)["threshold"].item()
        best_thresholds["tick_imbalance"] = best_tib
    else:
        best_thresholds["tick_imbalance"] = "E[T]=1000,α=0.001"

    # 从校准结果中找出最佳 VIB 设置并添加进来。
    vib_cal = calibration_df.filter(pl.col("bar_type") == "volume_imbalance")
    if len(vib_cal) > 0:
        vib_means = vib_cal.group_by("threshold").agg(pl.col("n_bars").mean().alias("mean_bars"))
        vib_means = vib_means.with_columns(
            (pl.col("mean_bars") - TARGET_BARS_PER_DAY).abs().alias("dist")
        )
        best_vib = vib_means.sort("dist").head(1)["threshold"].item()
        best_thresholds["volume_imbalance"] = best_vib
    else:
        best_thresholds["volume_imbalance"] = "E[T]=10000,α=0.001"

    # 显示文字：已选阈值（最接近每天 500 根柱）：
    print("Selected thresholds (closest to 500 bars/day):")
    for bt, th in best_thresholds.items():
        print(f"  {bt}: {th}")

# %%
combined_stats = None
if "stats_df" in dir() and len(stats_df) > 0 and "best_thresholds" in dir():
    best_stats = []
    for bar_type, threshold in best_thresholds.items():
        type_stats = stats_df.filter(
            (pl.col("bar_type") == bar_type) & (pl.col("threshold") == threshold)
        )
        best_stats.append(type_stats)

    if best_stats:
        combined_stats = pl.concat(best_stats)

# %%
stat_metrics = [
    ("jb_stat", "Jarque-Bera (log scale)", True),
    ("autocorr", "Lag-1 Autocorrelation", False),
    ("kurtosis", "Excess Kurtosis", False),
    ("var_ratio", "Variance Ratio VR(5)", False),
]
bar_types_order = [
    "time",
    "tick",
    "volume",
    "dollar",
    "tick_imbalance",
    "volume_imbalance",
]
box_colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
label_map = {"tick_imbalance": "TIB", "volume_imbalance": "VIB"}

# %%
if combined_stats is not None and len(combined_stats) > 0:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    for i, (metric, title, use_log) in enumerate(stat_metrics):
        ax = axes[i // 2, i % 2]
        data_for_plot, labels = [], []
        for bt in bar_types_order:
            bt_data = combined_stats.filter(pl.col("bar_type") == bt)[metric].to_numpy()
            if len(bt_data) > 0:
                data_for_plot.append(bt_data)
                labels.append(label_map.get(bt, bt.title()))
        if data_for_plot:
            bp = ax.boxplot(data_for_plot, tick_labels=labels, patch_artist=True)
            for patch, color in zip(bp["boxes"], box_colors[: len(bp["boxes"])], strict=False):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)
            if use_log:
                ax.set_yscale("log")
            if metric == "var_ratio":
                # 显示文字：随机游走
                ax.axhline(1.0, color="red", linestyle="--", label="Random Walk")
                ax.legend()
            ax.set_ylabel(title)
            ax.set_title(title)

    # 显示文字：各类柱线的统计性质（`{SYMBOL}`，`{N_DAYS}` 天）
    plt.suptitle(f"Statistical Properties by Bar Type ({SYMBOL}, {N_DAYS} Days)", y=1.02)
    # 显示文字：每幅图给出一种统计诊断，对比各采样器在样本交易日生成的柱线类型。
    show_with_alt(
        fig,
        "A grid of panels, one statistical diagnostic each, comparing the bar types produced by the different samplers over the sample of days.",
    )

# %% [markdown]
# <a id="figure-4-tick-imbalance-bar-sensitivity-et-at-fixed-α"></a>
#
# ### 图 4：成交笔数不平衡柱的敏感性（固定 α，改变 E[T]）
#
# 能达到每天约 500 根目标的是成交笔数不平衡柱（TIB）；相同 E[T] 下成交量不平衡柱少得多。将 α 固定在较稳健的值（更大的 α 会助长阈值螺旋变化），下方参数扫描就可以单独观察柱数与逐日稳定性对 E[T] 阈值的反应。

# %%
imb_has_data = False
if "calibration_df" in dir() and len(calibration_df) > 0:
    # 提取成交笔数不平衡柱结果。校准记录使用此标签，bar_type 没有单独叫作 "imbalance" 的值。
    imb_results = calibration_df.filter(pl.col("bar_type") == "tick_imbalance")

    if len(imb_results) > 0 and "expected_t" in imb_results.columns:
        imb_has_data = True
        # 通过透视整理热图数据。
        heatmap_data = (
            imb_results.group_by(["expected_t", "alpha"])
            .agg(
                [
                    pl.col("n_bars").mean().alias("mean_bars"),
                    pl.col("n_bars").std().alias("std_bars"),
                ]
            )
            .sort(["expected_t", "alpha"])
        )

        # 创建透视表。
        pivot = heatmap_data.pivot(index="expected_t", on="alpha", values="mean_bars").sort(
            "expected_t"
        )

        # 提取热图数据。
        expected_t_vals = pivot["expected_t"].to_list()
        alpha_vals = [col for col in pivot.columns if col != "expected_t"]
        heatmap_matrix = pivot.select(alpha_vals).to_numpy()

# %%
if imb_has_data:
    # 在这个单元中创建图。若在上一个单元新建图、下一个单元才开始画，内联绘图后端会先发布一幅空图。
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ax = axes[0]
    im = ax.imshow(heatmap_matrix, cmap="YlOrRd", aspect="auto")
    ax.set_xticks(range(len(alpha_vals)))
    ax.set_xticklabels([f"α={a}" for a in alpha_vals])
    ax.set_yticks(range(len(expected_t_vals)))
    ax.set_yticklabels([f"E[T]={t}" for t in expected_t_vals])
    # 显示文字：Alpha（EWMA 衰减系数）
    ax.set_xlabel("Alpha (EWMA decay)")
    # 显示文字：每根柱线的预期成交笔数
    ax.set_ylabel("Expected Ticks per Bar")
    # 显示文字：平均每日柱数
    ax.set_title("Mean Bars per Day")

    # 添加数值标注。
    for i in range(len(expected_t_vals)):
        for j in range(len(alpha_vals)):
            val = heatmap_matrix[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.0f}", ha="center", va="center", fontsize=10)

    # 显示文字：每日柱数
    fig.colorbar(im, ax=ax, label="Bars/Day")

    # 突出目标：寻找最接近 500 的单元格。
    target_diff = np.abs(heatmap_matrix - TARGET_BARS_PER_DAY)
    best_idx = np.unravel_index(np.nanargmin(target_diff), target_diff.shape)
    ax.add_patch(
        plt.Rectangle(
            (best_idx[1] - 0.5, best_idx[0] - 0.5),
            1,
            1,
            fill=False,
            edgecolor="blue",
            linewidth=3,
        )
    )

    # 变异系数面板应在本单元绘制。如果跨两个单元绘制一幅图，第一个单元结束时就会输出半成品，还没有替代文字。
    cv_pivot = (
        heatmap_data.with_columns((pl.col("std_bars") / pl.col("mean_bars")).alias("cv"))
        .pivot(index="expected_t", on="alpha", values="cv")
        .sort("expected_t")
    )

    cv_matrix = cv_pivot.select(alpha_vals).to_numpy()

    ax = axes[1]
    im = ax.imshow(cv_matrix, cmap="YlGn_r", aspect="auto")
    ax.set_xticks(range(len(alpha_vals)))
    ax.set_xticklabels([f"α={a}" for a in alpha_vals])
    ax.set_yticks(range(len(expected_t_vals)))
    ax.set_yticklabels([f"E[T]={t}" for t in expected_t_vals])
    ax.set_xlabel("Alpha (EWMA decay)")
    ax.set_ylabel("Expected Ticks per Bar")
    # 显示文字：每日柱数的变异系数
    ax.set_title("Coefficient of variation of the daily bar count")

    for i in range(len(expected_t_vals)):
        for j in range(len(alpha_vals)):
            val = cv_matrix[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=10)

    fig.colorbar(im, ax=ax, label="CV")

    # 显示文字：成交笔数不平衡柱的敏感性（`{SYMBOL}`，α=`{IMBALANCE_ALPHA[0]}`）
    plt.suptitle(f"Tick Imbalance Bar Sensitivity ({SYMBOL}, α={IMBALANCE_ALPHA[0]})", y=1.02)
    # 显示文字：图中固定衰减率，改变目标柱线规模，展示成交笔数不平衡采样器的反应，包括每日柱数的变异系数。
    show_with_alt(
        fig,
        "Panels showing how the tick imbalance sampler responds as its target bar size is varied at a fixed decay rate, including the coefficient of variation of the daily bar count.",
    )

    # 显示文字：目标每天约 `{TARGET_BARS_PER_DAY}` 根柱线的最佳参数：
    print(f"\nBest parameters for ~{TARGET_BARS_PER_DAY} bars/day:")
    print(f"  E[T]={expected_t_vals[best_idx[0]]}, α={alpha_vals[best_idx[1]]}")

# %% [markdown]
# <a id="8-bar-timing-comparison-how-bars-stretch-along-time"></a>
#
# ## 8. 比较柱线时刻：柱线如何在时钟上伸缩
#
# 信息驱动柱线在**市场活跃时聚集**，在**市场平静时间隔拉长**。本节直接将这一现象画出来。
#
# 在同一固定时间窗口（如一小时）中比较：
# - 时间柱：无论市场活跃度如何，间距总相同。
# - 事件柱：在交易活跃时期密集形成。

# %%
# 构建一天的柱线，绘制柱线形成时刻。
if trades is not None and len(trades) > 0:
    # 使用第一个交易日。
    first_date = trades["date"].unique().sort().head(1).item()
    day_trades = trades.filter(pl.col("date") == first_date).drop("date")

    # 显示文字：正为 `{first_date}` 构建柱线（`{len(day_trades):,}` 笔成交）
    print(f"Building bars for {first_date} ({len(day_trades):,} trades)")

    # 按校准阈值构建柱线，目标为每天约 500 根。
    bar_data = {}

    # 时间柱（1 分钟）。
    time_bars = (
        day_trades.group_by_dynamic("timestamp", every="1m")
        .agg(
            [
                pl.col("timestamp").first().alias("bar_start"),
                pl.col("timestamp").last().alias("bar_end"),
                pl.col("price").first().alias("open"),
                pl.col("price").max().alias("high"),
                pl.col("price").min().alias("low"),
                pl.col("price").last().alias("close"),
                pl.col("volume").sum().alias("volume"),
                pl.len().alias("tick_count"),
            ]
        )
        .filter(pl.col("volume") > 0)
    )
    time_bars = time_bars.with_columns(
        (pl.col("bar_end") - pl.col("bar_start"))
        .dt.total_nanoseconds()
        .truediv(1e9)
        .alias("duration_sec")
    )
    bar_data["time"] = time_bars

# %%
if trades is not None and len(trades) > 0:
    # 成交笔数柱，根据总成交笔数设定阈值，目标每天约 500 根。
    avg_daily_ticks = len(day_trades)
    tick_threshold = max(100, avg_daily_ticks // 500)
    tick_sampler = TickBarSampler(ticks_per_bar=tick_threshold)
    tick_bars = tick_sampler.sample(day_trades)
    # 添加持续时间。
    if "timestamp" in tick_bars.columns:
        tick_bars = (
            tick_bars.with_columns(pl.col("timestamp").alias("bar_start"))
            .with_columns(pl.col("bar_start").shift(-1).alias("bar_end"))
            .with_columns(
                (pl.col("bar_end") - pl.col("bar_start"))
                .dt.total_nanoseconds()
                .truediv(1e9)
                .alias("duration_sec")
            )
        )
    bar_data["tick"] = tick_bars

    # 成交量柱。
    total_volume = day_trades["volume"].sum()
    vol_threshold = max(1000, int(total_volume / 500))
    vol_sampler = VolumeBarSampler(volume_per_bar=vol_threshold)
    vol_bars = vol_sampler.sample(day_trades)
    if "timestamp" in vol_bars.columns:
        vol_bars = (
            vol_bars.with_columns(pl.col("timestamp").alias("bar_start"))
            .with_columns(pl.col("bar_start").shift(-1).alias("bar_end"))
            .with_columns(
                (pl.col("bar_end") - pl.col("bar_start"))
                .dt.total_nanoseconds()
                .truediv(1e9)
                .alias("duration_sec")
            )
        )
    bar_data["volume"] = vol_bars

# %%
if trades is not None and len(trades) > 0:
    total_dollar = (day_trades["price"] * day_trades["volume"]).sum()
    dollar_threshold = max(100_000, int(total_dollar / 500))
    dollar_sampler = DollarBarSampler(dollars_per_bar=dollar_threshold)
    dollar_bars = dollar_sampler.sample(day_trades)
    if "timestamp" in dollar_bars.columns:
        dollar_bars = (
            dollar_bars.with_columns(pl.col("timestamp").alias("bar_start"))
            .with_columns(pl.col("bar_start").shift(-1).alias("bar_end"))
            .with_columns(
                (pl.col("bar_end") - pl.col("bar_start"))
                .dt.total_nanoseconds()
                .truediv(1e9)
                .alias("duration_sec")
            )
        )
    bar_data["dollar"] = dollar_bars

# %%
if trades is not None and len(trades) > 0:
    # 信息柱采用慢速自适应以免阈值螺旋变化。
    known_side = day_trades.filter(pl.col("side") != 0)
    if len(known_side) > 1000:
        # 成交笔数不平衡柱（TIB）：θ = Σ b_t。
        tib_sampler = TickImbalanceBarSampler(
            expected_ticks_per_bar=1000, alpha=0.001, min_bars_warmup=100
        )
        tib_bars = tib_sampler.sample(known_side)
        if "timestamp" in tib_bars.columns:
            tib_bars = (
                tib_bars.with_columns(pl.col("timestamp").alias("bar_start"))
                .with_columns(pl.col("bar_start").shift(-1).alias("bar_end"))
                .with_columns(
                    (pl.col("bar_end") - pl.col("bar_start"))
                    .dt.total_nanoseconds()
                    .truediv(1e9)
                    .alias("duration_sec")
                )
            )
        bar_data["tick_imbalance"] = tib_bars

        # 成交量不平衡柱（VIB）：θ = Σ b_t × v_t。
        vib_sampler = ImbalanceBarSampler(
            expected_ticks_per_bar=10000, alpha=0.001, min_bars_warmup=100
        )
        vib_bars = vib_sampler.sample(known_side)
        if "timestamp" in vib_bars.columns:
            vib_bars = (
                vib_bars.with_columns(pl.col("timestamp").alias("bar_start"))
                .with_columns(pl.col("bar_start").shift(-1).alias("bar_end"))
                .with_columns(
                    (pl.col("bar_end") - pl.col("bar_start"))
                    .dt.total_nanoseconds()
                    .truediv(1e9)
                    .alias("duration_sec")
                )
            )
        bar_data["volume_imbalance"] = vib_bars

    # 显示文字：已生成的柱线：
    print("\nBars created:")
    for name, df in bar_data.items():
        print(f"  {name}: {len(df)} bars")

# %% [markdown]
# <a id="figure-5-bar-timing-on-time-axis"></a>
#
# ### 图 5：在时间轴上比较柱线形成时刻
#
# 该图展示不同采样方法如何对同一时段取样。每条水平线代表一种柱线，每个标记代表一根柱线形成的时刻。

# %%
y_positions = {
    "time": 6,
    "tick": 5,
    "volume": 4,
    "dollar": 3,
    "tick_imbalance": 2,
    "volume_imbalance": 1,
}
timing_colors = {
    "time": "#1f77b4",
    "tick": "#ff7f0e",
    "volume": "#2ca02c",
    "dollar": "#d62728",
    "tick_imbalance": "#9467bd",
    "volume_imbalance": "#8c564b",
}

# %%
timestamps = []
if "bar_data" in dir() and bar_data:
    # 查找实际时间戳供筛选。
    sample_bars = bar_data.get("time", list(bar_data.values())[0])
    timestamps = sample_bars["timestamp"].to_list() if "timestamp" in sample_bars.columns else []

    if timestamps:
        fig, ax = plt.subplots(figsize=(16, 6))

        for bar_type, bars in bar_data.items():
            if "timestamp" not in bars.columns:
                continue
            # 取出时间戳，为清晰起见只保留最初 100 根柱线。
            ts = bars["timestamp"].head(100).to_list()
            y = [y_positions[bar_type]] * len(ts)
            ax.scatter(
                ts,
                y,
                c=timing_colors[bar_type],
                s=30,
                alpha=0.7,
                label=f"{bar_type.title()} ({len(bars)} bars)",
            )
            ax.hlines(
                y_positions[bar_type],
                ts[0],
                ts[-1],
                colors=timing_colors[bar_type],
                alpha=0.3,
                linewidth=1,
            )

        ax.set_yticks(list(y_positions.values()))
        ax.set_yticklabels([k.title() for k in y_positions.keys()])
        # 显示文字：时间
        ax.set_xlabel("Time")
        # 显示文字：柱线类型
        ax.set_ylabel("Bar Type")
        # 显示文字：各类型最初一百根柱线的开始时刻
        ax.set_title("Bar start times over the first hundred bars, by bar type")
        ax.legend(loc="upper right")
        plt.xticks(rotation=45)
        # 显示文字：每行表示一种采样器，展示它在交易时段中切出最初一百根柱线的时间。可将繁忙时聚集的事件柱与间隔均匀的时间柱比较。
        show_with_alt(
            fig,
            "A timeline of when each bar type cut its first hundred bars over the session, one row per bar type, so the clustering of event-driven bars in busy periods can be compared against the even spacing of time bars.",
        )

        # 显示文字：主要观察：时间柱的间距均匀。
        print("\nKey observation: Time bars are evenly spaced.")
        # 显示文字：事件驱动柱在交易活跃时段集中出现。
        print("Event-driven bars cluster during high-activity periods.")

# %% [markdown]
# <a id="9-cross-perspective-distributions"></a>
#
# ## 9. 从不同维度比较分布
#
# 每种柱线会固定某个量，让其他性质自由变化：
# - **时间柱**：时长固定，成交量和成交笔数可变。
# - **成交笔数柱**：笔数固定，时长和成交量可变。
# - **成交量柱**：成交量固定，时长和笔数可变。
# - **成交额柱**：美元成交额固定，时长和笔数可变。
# - **TIB**：自适应成交笔数不平衡阈值，各项均可变。
# - **VIB**：自适应成交量不平衡阈值，各项均可变。
#
# 本节直接画出这些分布。

# %%
if "bar_data" in dir() and bar_data:
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))

    bar_types = ["time", "tick", "volume", "dollar", "tick_imbalance", "volume_imbalance"]
    bar_type_colors = {
        "time": "#1f77b4",
        "tick": "#ff7f0e",
        "volume": "#2ca02c",
        "dollar": "#d62728",
        "tick_imbalance": "#9467bd",
        "volume_imbalance": "#8c564b",
    }

    # 横轴截至所有序列合并后的第九十九百分位，避免一个长尾把其他分布全挤进第一个区间。
    ax = axes[0, 0]
    all_durations = []
    for bt in bar_types:
        if bt in bar_data and "duration_sec" in bar_data[bt].columns:
            durations = bar_data[bt]["duration_sec"].drop_nulls().to_numpy()
            durations = durations[durations > 0]
            if len(durations) > 10:
                ax.hist(durations, bins=50, alpha=0.5, label=bt.title(), color=bar_type_colors[bt])
                all_durations.append(durations)
    # 显示文字：持续时间（秒）
    ax.set_xlabel("Duration (seconds)")
    ax.set_ylabel("Count")
    # 显示文字：柱线持续时间分布
    ax.set_title("Bar Duration Distribution")
    ax.legend()
    if all_durations:
        xmax = float(np.quantile(np.concatenate(all_durations), 0.99))
        ax.set_xlim(0, xmax)

    # 图 2：每根柱线的成交量。
    ax = axes[0, 1]
    all_volumes = []
    for bt in bar_types:
        if bt in bar_data and "volume" in bar_data[bt].columns:
            volumes = bar_data[bt]["volume"].drop_nulls().to_numpy()
            if len(volumes) > 10:
                ax.hist(
                    volumes / 1000, bins=50, alpha=0.5, label=bt.title(), color=bar_type_colors[bt]
                )
                all_volumes.append(volumes / 1000)
    # 显示文字：成交量（千股）
    ax.set_xlabel("Volume (thousands)")
    ax.set_ylabel("Count")
    # 显示文字：柱线成交量分布
    ax.set_title("Bar Volume Distribution")
    ax.legend()
    if all_volumes:
        xmax = float(np.quantile(np.concatenate(all_volumes), 0.99))
        ax.set_xlim(0, xmax)

    # 图 3：每根柱线的成交笔数。
    ax = axes[0, 2]
    all_ticks = []
    for bt in bar_types:
        if bt in bar_data and "tick_count" in bar_data[bt].columns:
            ticks = bar_data[bt]["tick_count"].drop_nulls().to_numpy()
            if len(ticks) > 10:
                ax.hist(ticks, bins=50, alpha=0.5, label=bt.title(), color=bar_type_colors[bt])
                all_ticks.append(ticks)
    # 显示文字：成交笔数
    ax.set_xlabel("Tick Count")
    ax.set_ylabel("Count")
    # 显示文字：柱线成交笔数分布
    ax.set_title("Bar Tick Count Distribution")
    ax.legend()
    if all_ticks:
        xmax = float(np.quantile(np.concatenate(all_ticks), 0.99))
        ax.set_xlim(0, xmax)

    # 图 4：比较变异系数（CV）。
    ax = axes[1, 0]
    cv_data = []
    for bt in bar_types:
        if bt not in bar_data:
            continue
        bars = bar_data[bt]
        row = {"bar_type": bt.title()}
        if "duration_sec" in bars.columns:
            d = bars["duration_sec"].drop_nulls().to_numpy()
            d = d[d > 0]
            row["duration_cv"] = np.std(d) / np.mean(d) if len(d) > 10 else np.nan
        else:
            row["duration_cv"] = np.nan
        if "volume" in bars.columns:
            v = bars["volume"].drop_nulls().to_numpy()
            row["volume_cv"] = np.std(v) / np.mean(v) if len(v) > 10 else np.nan
        else:
            row["volume_cv"] = np.nan
        if "tick_count" in bars.columns:
            t = bars["tick_count"].drop_nulls().to_numpy()
            row["tick_cv"] = np.std(t) / np.mean(t) if len(t) > 10 else np.nan
        else:
            row["tick_cv"] = np.nan
        cv_data.append(row)

    if cv_data:
        x = np.arange(len(cv_data))
        width = 0.25
        for i, col in enumerate(["duration_cv", "volume_cv", "tick_cv"]):
            values = [r.get(col, np.nan) for r in cv_data]
            ax.bar(x + i * width, values, width, label=col.replace("_cv", "").title())
        ax.set_xticks(x + width)
        ax.set_xticklabels([r["bar_type"] for r in cv_data], rotation=30, ha="right")
        # 显示文字：变异系数
        ax.set_ylabel("Coefficient of Variation")
        # 显示文字：各类柱线的变异程度
        ax.set_title("Variability by Bar Type")
        ax.legend()
        ax.axhline(0, color="black", linewidth=0.5)

    # 图 5：持续时间的箱线图。
    ax = axes[1, 1]
    duration_data = []
    duration_labels = []
    for bt in bar_types:
        if bt in bar_data and "duration_sec" in bar_data[bt].columns:
            d = bar_data[bt]["duration_sec"].drop_nulls().to_numpy()
            d = d[(d > 0) & (d < np.percentile(d, 99))]
            if len(d) > 10:
                duration_data.append(d)
                duration_labels.append(bt.title())
    if duration_data:
        bp = ax.boxplot(duration_data, tick_labels=duration_labels, patch_artist=True)
        for patch, bt in zip(bp["boxes"], duration_labels, strict=False):
            patch.set_facecolor(bar_type_colors.get(bt.lower(), "gray"))
            patch.set_alpha(0.7)
    ax.set_ylabel("Duration (seconds)")
    # 显示文字：各类柱线的持续时间分布
    ax.set_title("Duration Distribution by Bar Type")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

    # 图 6：汇总统计表。
    ax = axes[1, 2]
    ax.axis("off")
    summary_text = "=== Bar Characteristics ===\n\n"
    summary_text += f"{'Bar Type':<12} {'Count':>8} {'Avg Duration':>14} {'Avg Volume':>12}\n"
    summary_text += "-" * 50 + "\n"
    for bt in bar_types:
        if bt not in bar_data:
            continue
        bars = bar_data[bt]
        n = len(bars)
        if "duration_sec" in bars.columns:
            d = bars["duration_sec"].drop_nulls().to_numpy()
            avg_dur = f"{np.mean(d[d > 0]):.1f}s" if len(d) > 0 else "N/A"
        else:
            avg_dur = "N/A"
        if "volume" in bars.columns:
            v = bars["volume"].drop_nulls().to_numpy()
            avg_vol = f"{np.mean(v) / 1000:.1f}K" if len(v) > 0 else "N/A"
        else:
            avg_vol = "N/A"
        summary_text += f"{bt.title():<12} {n:>8} {avg_dur:>14} {avg_vol:>12}\n"
    ax.text(
        0.1,
        0.9,
        summary_text,
        transform=ax.transAxes,
        fontfamily="monospace",
        fontsize=10,
        verticalalignment="top",
    )

    # 显示文字：从不同维度比较柱线分布（`{first_date}`）
    plt.suptitle(f"Cross-Perspective Bar Distributions ({first_date})", y=1.02, fontsize=14)
    # 显示文字：六幅图按两行三列排列，比较各采样器在同一交易时段的产物。上排三图是叠加直方图，每种柱线一种颜色，依次显示持续时间（秒）、每柱成交量（千股）和每柱成交笔数。各图横轴截至图中全部序列合并后的第九十九百分位，以防一个长尾将其他序列挤到第一个区间。左下图按柱线类型分组比较时长、成交量和笔数的变异系数。中下图是按类型排列的持续时间箱线图。右下方为图内文字表，列出每种类型的柱数、平均时长和平均成交量；图下也打印相同数值。
    show_with_alt(
        fig,
        "Six panels in two rows of three, comparing what each sampler produced on one session. The top row holds three overlaid histograms, one colour per bar type: bar duration in seconds, bar volume in thousands of shares, and bar tick count. Each of those three horizontal axes is capped at the ninety-ninth percentile across the series drawn in it, so one long tail cannot push the others into the first bin. Bottom left is a grouped bar chart of the coefficient of variation of duration, volume and tick count for each bar type. Bottom centre is a box plot of bar duration by bar type. Bottom right is not a chart: it is a table drawn as text inside the figure, listing each bar type with its count, mean duration and mean volume, and the same numbers are printed below the figure.",
    )

    # 第六幅图的表格画成了像素，读屏软件无法读取，故另外输出相同文字。
    print(summary_text)

    # 显示文字：主要认识：
    print("\nKey insight:")
    # 显示文字：- 时间柱：时长固定，时长 CV 低；成交量可变，成交量 CV 高。
    print("- Time bars: Low duration CV (fixed), high volume CV (varies)")
    # 显示文字：- 成交量柱：成交量固定，成交量 CV 低；时长可变，时长 CV 高。
    print("- Volume bars: Low volume CV (fixed), high duration CV (varies)")
    # 显示文字：- 信息柱：各维度均随市场活跃度而变。
    print("- Information bars: All dimensions vary based on market activity")

# %% [markdown]
# <a id="10-summary-statistics-table-calibrated-thresholds"></a>
#
# ## 10. 汇总统计表（校准后的阈值）

# %%
if "stats_df" in dir() and len(stats_df) > 0 and "best_thresholds" in dir():
    # 根据最佳阈值计算汇总统计量。
    summary_rows = []

    for bar_type, threshold in best_thresholds.items():
        type_stats = stats_df.filter(
            (pl.col("bar_type") == bar_type) & (pl.col("threshold") == threshold)
        )

        if len(type_stats) > 0:
            summary_rows.append(
                {
                    "bar_type": bar_type.title(),
                    "threshold": str(threshold),
                    "n_bars_mean": type_stats["n_bars"].mean(),
                    "n_bars_std": type_stats["n_bars"].std(),
                    "jb_median": type_stats["jb_stat"].median(),
                    "autocorr_median": type_stats["autocorr"].median(),
                    "kurtosis_median": type_stats["kurtosis"].median(),
                    "var_ratio_median": type_stats["var_ratio"].median(),
                }
            )

    summary_df = pl.DataFrame(summary_rows)

    # 显示文字：=== 汇总统计（最佳阈值）===
    print("\n=== Summary Statistics (Best Thresholds) ===\n")
    print(summary_df)

    # 解读。
    print("\n--- Interpretation ---")
    # 显示文字：| 指标 | 含义 | 较理想的值 |
    print("| Metric | Meaning | Better Value |")
    print("|--------|---------|--------------|")
    # 显示文字：| JB 统计量 | 偏离正态分布的程度 | 越低越好 |
    print("| JB Stat | Distance from normality | Lower |")
    # 显示文字：| 自相关 | 序列依赖 | 越接近 0 越好 |
    print("| Autocorr | Serial dependence | Closer to 0 |")
    # 显示文字：| 峰度 | 尾部厚度（0=正态） | 越低越好 |
    print("| Kurtosis | Tail weight (0=normal) | Lower |")
    # 显示文字：| VR(5) | 随机游走检验 | 越接近 1 越好 |
    print("| VR(5) | Random walk test | Closer to 1 |")

# %% [markdown]
# <a id="11-save-calibration-results"></a>
#
# ## 11. 保存校准结果

# %%
if "calibration_df" in dir() and len(calibration_df) > 0:
    # 保存校准结果。
    calibration_df.write_parquet(OUTPUT_DIR / f"{SYMBOL}_calibration_results.parquet")
    print(f"Saved: {SYMBOL}_calibration_results.parquet")

if "stats_df" in dir() and len(stats_df) > 0:
    stats_df.write_parquet(OUTPUT_DIR / f"{SYMBOL}_bar_statistics.parquet")
    print(f"Saved: {SYMBOL}_bar_statistics.parquet")

# 保存各交易日的交易概况。
if "daily_stats" in dir() and len(daily_stats) > 0:
    daily_stats.write_parquet(OUTPUT_DIR / f"{SYMBOL}_daily_profile.parquet")
    print(f"Saved: {SYMBOL}_daily_profile.parquet")

# 保存柱线数据，供下游使用，例如第 5 章的 GT-GAN。
if "bar_data" in dir() and bar_data:
    for bar_type_name, bars_df in bar_data.items():
        if bars_df is not None and len(bars_df) > 0:
            bar_file = OUTPUT_DIR / f"{SYMBOL}_{bar_type_name}_bars.parquet"
            bars_df.write_parquet(bar_file)
            # 显示文字：已保存 `{bar_file.name}`（`{len(bars_df)}` 根柱线）
            print(f"Saved: {bar_file.name} ({len(bars_df)} bars)")

# %% [markdown]
# <a id="12-calibration-recommendations"></a>
#
# ## 12. 校准建议
#
# 根据本次多日分析，可整理出适合生产环境的做法。
#
# <a id="recommended-thresholds-for-nvda-500-barsday"></a>
#
# ### NVDA 的建议阈值（目标每天约 500 根柱线）
#
# 上方的校准表给出每个采样器的日均柱数和柱数的跨日标准差。两个数要对照看：若每日柱数的标准差接近其均值，采样器就无法提供可预测的柱数，任何假定每天有固定样本数的下游代码在清淡日都可能出问题。后面的比较表回答的是另一个问题，列出各类柱线的分布诊断。
#
# <a id="how-to-calibrate-a-threshold"></a>
#
# ### 如何校准阈值
#
# **依据中位数交易日校准。** 若依据均值，一次异常活跃的交易日就会将均值拉高，使校准出的阈值在普通交易日产生太少柱线。
#
# **预期柱数会变化，并提前约定多大的变动可以接受。** 固定阈值柱从定义上随活跃度取样，因此柱数会随市场变化；不平衡柱的阈值也在调整，所以柱数的波动更大。
#
# **成交额柱是合理的默认选择。** 它按金额而非股数加权，与组合核算的单位一致，也能消化本会改变成交量阈值经济含义的价格变动。按 $50 股价校准的成交量阈值，在股价翻倍后会产生截然不同的采样效果。
#
# **不平衡柱用可预测性换取信息驱动的采样。** 采用慢衰减来防止阈值失控，并将目标设得较大，使每根柱线代表有意义的单边订单流累积，而非噪声。
#
# <a id="key-findings"></a>
#
# ### 主要发现
#
# 1. 在上面测试的设定中，**事件驱动柱的 Jarque–Bera 统计量和滞后 1 期自相关均低于时间柱**，各类具体数值见比较表。本笔记本没有评估这些序列用于下游机器学习模型时的表现。
#
# 2. **按一天校准的阈值，只能说适配了这一天。** 本样本中每日成交量的差异足够大，单日拟合的阈值在另一个交易日可能产生明显不同的柱数。风险大小应对照上文实际量出的离散程度判断。
#
# 3. **各类柱线的方差比 VR(5) ≈ 1**：
#    - 根据 VR(5) 无法将收益率与随机游走区分开来。
#    - 此检验未在 5 根柱线的期限上发现可预测性。
#
# ---

# %% [markdown]
# <a id="bar-type-summary-comparison-single-day"></a>
#
# ## 柱线类型汇总比较（单日）
#
# 为在第 3 章（表 3.7）中直接比较各类柱线，我们选取一个有代表性的交易日，按建议阈值构建各类柱线，并报告其统计特性。这里直接使用 DataBento 提供的成交主动方标签，无需估计。

# %%
# 用建议阈值为第一个交易日构建全部柱线类型。
if trades is not None and len(trades) > 0:
    summary_date = trades["date"].unique().sort().head(1).item()
    summary_day = trades.filter(pl.col("date") == summary_date).drop("date")
    n_summary = len(summary_day)
    buy_frac_summary = (summary_day["side"] > 0).mean()

    # 这里每条成交都已有方向。载入时已报告并排除未分类成交，因此现在重算“可用”比例一定是 100%。
    # 显示文字：交易日：`{summary_date}`，成交笔数：`{n_summary:,}`，P[buy] = `{buy_frac_summary:.3f}`
    print(f"Day: {summary_date}, Trades: {n_summary:,}, P[buy] = {buy_frac_summary:.3f}")

    # 构建目标为每天约 400–500 根的柱线。
    summary_configs = [
        ("Time (1-min)", None, None),
        ("Tick (500)", "tick", 500),
        ("Volume (50K)", "volume", 50_000),
        ("Dollar ($5M)", "dollar", 5_000_000),
    ]

    summary_results = []
    for label, bt, thresh in summary_configs:
        if bt is None:
            # 时间柱。
            bars = (
                summary_day.group_by_dynamic("timestamp", every="1m")
                .agg(
                    [
                        pl.col("price").first().alias("open"),
                        pl.col("price").max().alias("high"),
                        pl.col("price").min().alias("low"),
                        pl.col("price").last().alias("close"),
                        pl.col("volume").sum().alias("volume"),
                    ]
                )
                .filter(pl.col("volume") > 0)
            )
        else:
            bars = build_bars_for_day(summary_day, bt, thresh)

        s = compute_bar_statistics(bars) if bars is not None else None
        if s:
            summary_results.append({"label": label, **s})

    # 不平衡柱需要成交方向。载入时已排除无法分类的成交，这里每笔都有方向。
    vib_bars = build_bars_for_day(summary_day, "imbalance", 500, alpha=0.001)
    vib_stats = compute_bar_statistics(vib_bars)
    if vib_stats:
        summary_results.append({"label": "Vol Imbalance", **vib_stats})

    # 打印与表 3.7 格式一致的汇总表。
    print(f"\n{'Bar Type':<20} {'N Bars':>8} {'JB Stat':>12} {'Lag-1 AC':>10}")
    print("=" * 54)
    for row in summary_results:
        print(
            f"{row['label']:<20} {row['n_bars']:>8,} {row['jb_stat']:>12.1f} {row['autocorr']:>10.3f}"
        )
    # 显示文字：成交总笔数：`{n_summary:,}`，P[buy] = `{buy_frac_summary:.3f}`
    print(f"\nTotal trades: {n_summary:,}, P[buy] = {buy_frac_summary:.3f}")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# <a id="multi-day-calibration-is-essential"></a>
#
# ### 跨日校准不可或缺
#
# 本例的 ITCH 样本只提供单日数据，校准局限于当天的活动。DataBento 的多日 MBO 则可将逐日变异计入阈值选择，使结果更稳健。
#
# <a id="bar-type-selection-guide"></a>
#
# ### 柱线选择指南
#
# | 目标 | 建议柱线 | 理由 |
# |------|-----------------|--------|
# | 通用机器学习特征 | 成交额柱 | 按金额加权，较稳定 |
# | 信息到达 | 不平衡柱 | 随订单流调整 |
# | 高频信号 | 成交笔数柱 | 按活跃度归一化 |
# | 惯用分析 | 时间柱 | 容易对齐 |
#
# <a id="databento-vs-itch-for-bar-sampling"></a>
#
# ### DataBento 与 ITCH 柱线采样比较
#
# | 特点 | DataBento | ITCH |
# |---------|-----------|------|
# | 多日数据 | 多个交易日 | 一个交易日 |
# | 校准 | 可跨日拟合 | 在单日拟合 |
# | 主动方向 | 大部分成交由交易场所标记 | 用 Lee–Ready 规则推断 |
# | 不平衡柱 | 以记录的方向构建 | 以推断的方向构建 |
#
# <a id="next-steps"></a>
#
# ### 后续步骤
#
# 1. **OFI 分析**：订单流不平衡见 `09_databento_mbo_analysis`。
# 2. **验证 Lee–Ready**：成交方向分类见 `15_itch_lee_ready`。
# 3. **与 ITCH 比较**：单日分析见 `14_itch_bar_sampling`。
# 4. **特征工程**：从柱线构建机器学习特征见第 8 章。
#
# ---
#
# **参考资料**：
# - López de Prado (2018)：*Advances in Financial Machine Learning*（《金融机器学习进阶》），第 2 章。
# - DataBento 文档：MBO 数据模式。
