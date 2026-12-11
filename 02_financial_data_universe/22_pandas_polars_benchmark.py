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
# <a id="pandas-vs-polars-dataframe-library-benchmark"></a>
#
# # pandas 与 Polars：DataFrame 库基准测试
#
# **Docker 镜像**：`ml4t`
#
# **目的**：比较 pandas 和 Polars 在机器学习交易流程中执行典型金融数据操作时的表现。本页每个数字都取决于产生该结果时两个库的版本，因此环境设置单元会打印两个版本号，并显示运行环境是否启用了 pandas 较新的性能特性。这里不预设版本号，以实际打印值为准。
#
# **学习目标**：
# - 了解两个库执行不同操作时的性能特征。
# - 根据操作类型和数据规模，判断何时使用 pandas、何时使用 Polars。
# - 了解写时复制（Copy-on-Write）和以 PyArrow 为后端的字符串带来了哪些变化，并能从输出中判断当前运行的 pandas 是否启用了它们。
# - 测量处理大型金融数据集时的内存使用效率。
#
# **对应书中章节**：第 2 章第 2.4 节（数据存储），结合文件与数据库基准测试讨论选择引擎时的权衡。
#
# **前置条件**：熟悉 pandas 和 Polars 的基本用法，并了解已有的存储基准测试。
#
# <a id="key-categories-tested"></a>
#
# ## 主要测试类别
#
# | 类别 | 操作 | 金融应用 |
# |----------|-----------|-------------------|
# | A：滚动计算 | SMA、EMA、滚动标准差、夏普比率 | 时间序列特征 |
# | B：分组聚合 | OHLCV 重采样、横截面统计 | 构造行情柱 |
# | C：窗口函数 | Z 分数、百分位排名、滞后值 | 标准化特征 |
# | D：过滤 | 多条件谓词 | 期权链筛选 |
# | E：连接 | ASOF（成交与报价）、反连接 | 逐笔数据匹配 |
# | F：惰性求值与流式处理 | Parquet 扫描、谓词下推 | 大文件处理 |
# | G：内存 | 峰值用量、分配模式 | 资源约束 |
# | H：字符串 | 包含判断、提取、替换 | 证券代码处理 |
#
# <a id="reading-the-numbers"></a>
#
# ## 如何解读数字
#
# 只有双方计算的是同一个量，基准测试才有可比性。下面每对实现都返回各自算出的结果。测试程序分别计算两份结果的行数和基于结果值的校验量，只要两边不一致，就拒绝这对结果。如果没有这项检查，即使两种实现算的已经是不同的量，它们的耗时仍会并列出现在图上，读者无从看出两者回答的是不同的问题。这里就有两对实现曾出现这种偏差。
#
# 数据规模由下面的 `BENCHMARK_SCALE` 参数设定。可以直接修改该参数，也可以像 CI 那样通过 Papermill 注入。结果的排序取决于数据规模，因此汇总中每个数字旁都标明了对应的规模。

# %% [markdown]
# <a id="setup-and-version-detection"></a>
#
# ## 环境设置与版本检测

# %%
# 中文说明
# pandas 与 Polars 基准测试：系统比较两个库处理各项金融数据操作的性能。
"""Pandas vs Polars Benchmark — systematic performance comparison across financial data operations."""

import gc
import math
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
from IPython.display import display
from plotly.subplots import make_subplots

# %% [markdown]
# <a id="declared-parameters"></a>
#
# ### 声明参数
#
# `BENCHMARK_SCALE` 设置面板规模。`utils.storage_benchmarks` 在导入时从环境中读取该值，因此必须在执行下方的导入语句前将其写入环境，等到导入后再向函数传参就来不及了。
#
# 窗口长度和回溯期共同决定本次计时所针对的特征计算。将这些参数集中声明在这里，是因为只有两个库采用相同的窗口长度和相同的回溯期，比较才有意义。读者要调整其中一个参数时，也无需到六处查找。

# %% tags=["parameters"]
BENCHMARK_SCALE = "L"
SEED = 42

SMA_WINDOW = 20  # A1：简单移动平均
VOL_WINDOW = 20  # A2：滚动标准差
SHARPE_WINDOW = 63  # A4：一个季度的交易日数
EWM_SPAN = 20  # A5：指数移动平均
TRADING_DAYS = 252  # A4：年化因子
HORIZONS = [1, 5, 21, 63, 126, 252]  # A3：收益率回溯期
LAGS = [1, 5, 21]  # C3：自回归滞后期
TOP_OPERATIONS_CHARTED = 15  # 逐项操作子图中展示的操作数

# %%
os.environ["BENCHMARK_SCALE"] = BENCHMARK_SCALE

from utils.paths import display_path  # noqa: E402
from utils.reproducibility import set_global_seeds  # noqa: E402
from utils.storage_benchmarks import (  # noqa: E402
    ACTIVE_SCALE,
    BENCHMARK_DIR,
    N_ROWS_PER_SYMBOL,
    N_SYMBOLS,
    RESULTS_DIR,
    TIMING_RUNS,
    estimate_memory_mb,
    generate_ohlcv_data,
    generate_tick_data,
    get_scale_config,
    time_operation,
)
from utils.style import COLORS, show_plotly_with_alt  # noqa: E402

set_global_seeds(SEED)

# %% [markdown]
# <a id="version-and-feature-detection"></a>
#
# ### 版本与功能检测
#
# pandas 有三项改动会影响计时。下面的单元直接判断*实际安装*的 pandas 是否具备各项特性，不预设版本号：
#
# - **写时复制**：内部使用视图，只有修改时才复制。
# - **以 PyArrow 为后端的字符串**：使用不同的字符串数据类型，内存用量和字符串操作成本也随之改变。
# - **`pd.col()` 表达式 API**：在 assign 和 groupby 操作中引用列。
#
# 这三项都在 pandas 3 系列中成为默认行为，旧版 pandas 在下方会显示为未启用。无论实际状态如何，那就是产生本页数字时的状态；存储测试汇总时会一并写入。

# %%
PANDAS_VERSION = pd.__version__
POLARS_VERSION = pl.__version__

print("=" * 70)
print("DATAFRAME LIBRARY BENCHMARK")
print("=" * 70)
# 显示文字：pandas 版本：`{PANDAS_VERSION}`
print(f"\npandas version: {PANDAS_VERSION}")
# 显示文字：Polars 版本：`{POLARS_VERSION}`
print(f"Polars version: {POLARS_VERSION}")

try:
    COW_ENABLED = bool(pd.options.mode.copy_on_write)
except AttributeError:
    COW_ENABLED = False

try:
    PYARROW_STRINGS = "pyarrow" in str(pd.Series(["test"]).dtype)
except Exception:
    PYARROW_STRINGS = False

# 显示文字：当前安装的 pandas 性能特性：
print("\npandas performance features, as installed:")
print(f"  Copy-on-Write: {'enabled' if COW_ENABLED else 'disabled'}")
# 显示文字：以 PyArrow 为后端的字符串：`{('yes' if PYARROW_STRINGS else 'no')}`
print(f"  PyArrow strings: {'yes' if PYARROW_STRINGS else 'no'}")

POLARS_STREAMING = False
try:
    pl.Config.set_engine_affinity(engine="streaming")
    POLARS_STREAMING = True
except Exception:
    POLARS_STREAMING = False
# 显示文字：Polars 流式引擎：`{('enabled' if POLARS_STREAMING else 'not available')}`
print(f"\nPolars streaming engine: {'enabled' if POLARS_STREAMING else 'not available'}")

# %% [markdown]
# <a id="data-generation"></a>
#
# ## 生成数据
#
# 为使所有基准结果可比较，这里沿用存储基准测试中的合成 OHLCV 和逐笔数据生成器。

# %%
scale_cfg = get_scale_config(ACTIVE_SCALE)
# 显示文字：规模：`{ACTIVE_SCALE}`（目标 `{scale_cfg['target_memory']}`）
print(f"\nScale: {ACTIVE_SCALE} ({scale_cfg['target_memory']} target)")
# 显示文字：OHLCV：`{N_SYMBOLS}` 个证券 × 每个 `{N_ROWS_PER_SYMBOL:,}` 行
print(f"OHLCV: {N_SYMBOLS} symbols × {N_ROWS_PER_SYMBOL:,} rows/symbol")

# 显示文字：=== 生成合成数据 ===
print("\n=== Generating synthetic data ===\n")

# 生成 OHLCV 数据（原生 Polars 格式）
ohlcv_pl = generate_ohlcv_data(n_symbols=N_SYMBOLS, n_rows=N_ROWS_PER_SYMBOL)
total_rows = len(ohlcv_pl)
# 显示文字：OHLCV：`{total_rows:,}` 行（`{estimate_memory_mb(ohlcv_pl):.1f}` MB）
print(f"OHLCV: {total_rows:,} rows ({estimate_memory_mb(ohlcv_pl):.1f} MB)")

# 转换为 pandas（在 pandas 3.0 中触发写时复制，即 CoW）
ohlcv_pd = ohlcv_pl.to_pandas()
# 显示文字：pandas 内存用量：`{ohlcv_pd.memory_usage(deep=True).sum() / 1000000.0:.1f}` MB
print(f"pandas memory: {ohlcv_pd.memory_usage(deep=True).sum() / 1e6:.1f} MB")

# 为连接基准测试生成逐笔数据
trades_pl, quotes_pl = generate_tick_data(
    n_symbols=min(N_SYMBOLS, 50),  # 限制逐笔数据的证券数量
    seed=42,
)
n_trades = len(trades_pl)
n_quotes = len(quotes_pl)
# 显示文字：成交：`{n_trades:,}` 行
print(f"Trades: {n_trades:,} rows")
# 显示文字：报价：`{n_quotes:,}` 行
print(f"Quotes: {n_quotes:,} rows")

# 将逐笔数据转换为 pandas 格式
trades_pd = trades_pl.to_pandas()
quotes_pd = quotes_pl.to_pandas()

# 存储结果
results = []


# %% [markdown]
# <a id="comparing-two-results-and-forcing-them-to-exist"></a>
#
# ## 比较结果，并确保结果已实际计算出来
#
# 旧辅助函数分别对两个库强制求值，但两边实际做的事不同。pandas 对每个数值列求和，随后还对两个字符串列执行 `.astype(str).str.len()`；Polars 最多只对五个数值列求和，字符串列一概不处理。这部分差异并不属于测试中的任何操作，却曾在每一类测试中都算作 pandas 的耗时。
#
# 现在共用同一个归约过程，一次完成强制求值和结果比较，并在计时区间外执行，双方都不承担这项计时成本。`result_witness` 遍历 pandas 或 Polars 的结果，返回行数、所有数值的绝对值之和、所有数值的带符号和，以及所有字符串的字符总数。相同操作的两个实现必须在这四项上都一致。
#
# 求和忽略行序，这是我们想要的：pandas 和 Polars 返回的分组顺序不同，但并不代表结果有差异。引入绝对值之和，是因为带符号和未必总有比较意义。一列横截面 Z 分数按构造求和为零，两个库可能在小数点后第十五位分别落在零的两侧，对这样的数进行相对比较没有意义。恰好在带符号和趋近于零的地方，绝对值之和仍有足够的量级和辨别力；而带符号和又可发现绝对值之和看不出的符号反转。两者各自弥补对方的盲区。


# %%
def result_witness(result) -> tuple[int, float, float, int]:
    # 中文说明
    # 将结果归约为（行数、绝对值之和、带符号和、字符串字符数）。
    #
    # 接受 pandas 或 Polars 的 Series 或 DataFrame。跳过空值，不让空值传播，因为两个库在每个窗口开头都会产生空值。若校验量变成 NaN，它将不等于任何值，甚至不等于自身。
    """Reduce a result to (rows, absolute sum, signed sum, string character count).

    Accepts a pandas or Polars Series or DataFrame. Nulls are skipped rather than
    propagated, because both libraries produce them at the head of every window and
    a NaN checksum would compare equal to nothing, including itself.
    """
    if isinstance(result, pl.LazyFrame):
        result = result.collect()
    if isinstance(result, pd.Series):
        result = result.to_frame()
    if isinstance(result, pl.Series):
        result = result.to_frame()

    absolute = 0.0
    signed = 0.0
    characters = 0
    if isinstance(result, pd.DataFrame):
        rows = len(result)
        for column in result.columns:
            values = result[column]
            if pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values):
                numbers = values.to_numpy(dtype=float, na_value=np.nan)
                absolute += float(np.nansum(np.abs(numbers)))
                signed += float(np.nansum(numbers))
            elif pd.api.types.is_string_dtype(values) or values.dtype == object:
                characters += int(values.dropna().astype(str).str.len().sum())
    elif isinstance(result, pl.DataFrame):
        rows = result.height
        for column in result.columns:
            values = result[column]
            if values.dtype.is_numeric():
                numbers = values.drop_nulls().cast(pl.Float64)
                absolute += float(numbers.abs().sum() or 0.0)
                signed += float(numbers.sum() or 0.0)
            elif values.dtype == pl.String:
                characters += int(values.drop_nulls().str.len_chars().sum() or 0)
    else:
        raise TypeError(f"cannot take a witness of {type(result).__name__}")

    return rows, absolute, signed, characters


# %% [markdown]
# <a id="benchmark-runner"></a>
#
# ### 基准测试执行器
#
# 对同一操作的两种实现计时，核对结果一致后才记录这对数据。不一致就抛出异常：把两个计算不同量的实现绘成图比不画图更糟，因为看起来和比较两个结果相同的实现毫无区别。


# %%
WITNESS_RELATIVE_TOLERANCE = 1e-9


def benchmark_operation(
    name: str,
    category: str,
    pandas_func,
    polars_func,
    n_runs: int = TIMING_RUNS,
) -> dict:
    # 中文说明
    # 先检查两个库计算的内容一致，再对该操作分别计时。
    """Time an operation on both libraries, after checking they compute the same thing."""
    gc.collect()
    pd_time, pd_result = time_operation(pandas_func, n_runs=n_runs)

    gc.collect()
    pl_time, pl_result = time_operation(polars_func, n_runs=n_runs)

    pd_witness = result_witness(pd_result)
    pl_witness = result_witness(pl_result)
    pd_rows, pd_absolute, pd_signed, pd_characters = pd_witness
    pl_rows, pl_absolute, pl_signed, pl_characters = pl_witness
    # 比较带符号和时用绝对值之和确定容差的尺度，因为它限制了不同求和顺序可能累积的舍入误差。
    signed_tolerance = WITNESS_RELATIVE_TOLERANCE * max(pd_absolute, pl_absolute, 1.0)
    agrees = (
        pd_rows == pl_rows
        and pd_characters == pl_characters
        and math.isclose(pd_absolute, pl_absolute, rel_tol=WITNESS_RELATIVE_TOLERANCE, abs_tol=0.0)
        and abs(pd_signed - pl_signed) <= signed_tolerance
    )
    if not agrees:
        raise AssertionError(
            f"{name}: the two implementations do not compute the same result. "
            f"pandas (rows, |sum|, sum, characters)={pd_witness}, polars={pl_witness}"
        )

    speedup = pd_time / pl_time if pl_time > 0 else float("inf")
    # 显示文字：`{name}`：pandas 用时 `{pd_time:.4f}` 秒，Polars 用时 `{pl_time:.4f}` 秒，加速比 `{speedup:.1f}` 倍，`{pd_rows:,}` 行的结果一致
    print(
        f"  {name}: pandas={pd_time:.4f}s, polars={pl_time:.4f}s, "
        f"speedup={speedup:.1f}x, {pd_rows:,} rows agree"
    )
    return {
        "category": category,
        "operation": name,
        "pandas_time": pd_time,
        "polars_time": pl_time,
        "speedup": speedup,
    }


# %% [markdown]
# <a id="category-a-rolling-calculations"></a>
#
# ## A 类：滚动计算
#
# 滚动窗口是时间序列特征工程的基础。这里测试单窗口、多回溯期和复合计算（夏普比率）。

# %%
print("\n" + "=" * 70)
print("CATEGORY A: ROLLING CALCULATIONS")
print("=" * 70)

rolling_results = []

# %% [markdown]
# <a id="a1-simple-rolling-mean"></a>
#
# ### A1：简单滚动均值
#
# 对每个证券最近 `SMA_WINDOW` 根行情柱取移动平均，是许多交易信号的基础。双方都只返回算出的那一列，使测试程序比较的是同一个量，而非碰巧行数相同的两个数据帧。


# %%
def pd_rolling_mean():
    return ohlcv_pd.groupby("symbol")["close"].rolling(SMA_WINDOW).mean().reset_index(drop=True)


# %%
def pl_rolling_mean():
    # 中文说明
    # 用 Polars 窗口表达式对每个证券的收盘价计算滚动均值。
    """Compute the rolling mean of close per symbol using a Polars window expression."""
    return ohlcv_pl.select(pl.col("close").rolling_mean(SMA_WINDOW).over("symbol").alias("sma"))


r = benchmark_operation("rolling_mean_20", "A_rolling", pd_rolling_mean, pl_rolling_mean)
rolling_results.append(r)

# %% [markdown]
# <a id="a2-rolling-standard-deviation-volatility"></a>
#
# ### A2：滚动标准差（波动率）
#
# 按证券计算 `VOL_WINDOW` 根行情柱上的波动率，用于风险管理和信号标准化。


# %%
def pd_rolling_std():
    return ohlcv_pd.groupby("symbol")["close"].rolling(VOL_WINDOW).std().reset_index(drop=True)


# %%
def pl_rolling_std():
    # 中文说明
    # 对每个证券的收盘价计算滚动标准差，以衡量波动率。
    """Compute the rolling standard deviation of close per symbol for volatility."""
    return ohlcv_pl.select(pl.col("close").rolling_std(VOL_WINDOW).over("symbol").alias("vol"))


r = benchmark_operation("rolling_std_20", "A_rolling", pd_rolling_std, pl_rolling_std)
rolling_results.append(r)

# %% [markdown]
# <a id="a3-multi-horizon-returns"></a>
#
# ### A3：多期限收益率
#
# 特征工程常常需要一次算出多个回溯期的收益率，这里使用 `HORIZONS` 指定的各个回溯期。在这类计算中，单次遍历的表达式引擎有可能与 Python 循环拉开性能差距，因此 pandas 一侧特意采用循环写法。


# %%
def pd_multi_horizon():
    # 每个期限分别执行一次 groupby，符合 pandas 的惯用写法，也是比较内容之一；下面的 Polars 写法一次遍历就表达全部六个期限。
    return pd.DataFrame(
        {f"ret_{h}": ohlcv_pd.groupby("symbol")["close"].pct_change(h) for h in HORIZONS}
    )


# %%
def pl_multi_horizon():
    # 中文说明
    # 使用 Polars 表达式一次遍历便计算所有期限的收益率。
    """Compute returns at every horizon in one pass of Polars expressions."""
    return ohlcv_pl.select(
        [pl.col("close").pct_change(h).over("symbol").alias(f"ret_{h}") for h in HORIZONS]
    )


r = benchmark_operation("multi_horizon_returns", "A_rolling", pd_multi_horizon, pl_multi_horizon)
rolling_results.append(r)

# %% [markdown]
# <a id="a4-rolling-sharpe-ratio"></a>
#
# ### A4：滚动夏普比率
#
# 这是一项复合计算：用滚动均值除以滚动标准差，再进行年化。它测试窗口操作的串联，也曾是两个库的实现偏离之处。pandas 一侧先按证券计算 `pct_change`，却对所得的一维 Series 直接滚动，窗口会跨过相邻证券的边界，将两者一起取平均；Polars 在两个窗口上都使用 `.over("symbol")`，没有串组。结果图把按证券计算的夏普比率与混合证券数据的夏普比率并列，而当时笔记本没有任何机制提醒读者。


# %%
def pd_rolling_sharpe():
    returns = ohlcv_pd.groupby("symbol")["close"].pct_change()
    # 窗口应按组计算，不能直接在整张表上滚动。`returns` 是与面板对齐的一维 Series，`returns.rolling(...)` 会跨过相邻证券的边界，把两个证券的数据平均到一起。
    grouped = returns.groupby(ohlcv_pd["symbol"])
    sharpe = (
        grouped.rolling(SHARPE_WINDOW).mean() / grouped.rolling(SHARPE_WINDOW).std()
    ) * np.sqrt(TRADING_DAYS)
    return sharpe.reset_index(drop=True).rename("sharpe")


# %%
def pl_rolling_sharpe():
    # 中文说明
    # 用串联的 Polars 窗口按证券计算滚动夏普比率。
    """Compute the rolling Sharpe ratio per symbol with chained Polars windows."""
    return ohlcv_pl.with_columns(
        pl.col("close").pct_change().over("symbol").alias("returns")
    ).select(
        (
            pl.col("returns").rolling_mean(SHARPE_WINDOW).over("symbol")
            / pl.col("returns").rolling_std(SHARPE_WINDOW).over("symbol")
        )
        .mul(np.sqrt(TRADING_DAYS))
        .alias("sharpe")
    )


r = benchmark_operation("rolling_sharpe_63", "A_rolling", pd_rolling_sharpe, pl_rolling_sharpe)
rolling_results.append(r)

# %% [markdown]
# <a id="a5-exponential-moving-average"></a>
#
# ### A5：指数移动平均
#
# 按 `EWM_SPAN` 给出的跨度计算指数加权均值。大多数趋势跟踪信号都以这种平滑方法为基础。


# %%
def pd_ewm():
    return (
        ohlcv_pd.groupby("symbol")["close"]
        .ewm(span=EWM_SPAN, adjust=False)
        .mean()
        .reset_index(drop=True)
    )


# %%
def pl_ewm():
    # 中文说明
    # 用 ewm_mean 按证券计算收盘价的指数移动平均。
    """Compute the exponential moving average of close per symbol with ewm_mean."""
    return ohlcv_pl.select(
        pl.col("close").ewm_mean(span=EWM_SPAN, adjust=False).over("symbol").alias("ema")
    )


r = benchmark_operation("ewm_span_20", "A_rolling", pd_ewm, pl_ewm)
rolling_results.append(r)

results.extend(rolling_results)

# %% [markdown]
# <a id="category-b-groupby-aggregations"></a>
#
# ## B 类：分组聚合
#
# GroupBy 是横截面分析与重采样的核心操作。

# %%
print("\n" + "=" * 70)
print("CATEGORY B: GROUPBY AGGREGATIONS")
print("=" * 70)

groupby_results = []

# %% [markdown]
# <a id="b1-ohlcv-resampling-1-min-to-daily"></a>
#
# ### B1：OHLCV 重采样（1 分钟到日线）
#
# 将分钟行情聚合成日行情，是构造行情柱流程中的常见步骤。


# %%
def pd_resample():
    return (
        ohlcv_pd.groupby([ohlcv_pd["timestamp"].dt.date, "symbol"])
        .agg(
            {
                "open": "first",
                "high": "max",
                "low": "min",
                "close": "last",
                "volume": "sum",
            }
        )
        .reset_index(drop=True)
    )


# %%
def pl_resample():
    # 中文说明
    # 使用 Polars 的 group_by 及首值、最大、最小、末值、求和操作，将数据重采样为日行情。
    """Resample to daily bars with Polars group_by and first/max/min/last/sum."""
    return (
        ohlcv_pl.group_by([pl.col("timestamp").dt.date().alias("day"), "symbol"])
        .agg(
            [
                pl.col("open").first(),
                pl.col("high").max(),
                pl.col("low").min(),
                pl.col("close").last(),
                pl.col("volume").sum(),
            ]
        )
        .drop(["day", "symbol"])
    )


r = benchmark_operation("ohlcv_resample_daily", "B_groupby", pd_resample, pl_resample)
groupby_results.append(r)

# %% [markdown]
# <a id="b2-cross-sectional-statistics-by-date"></a>
#
# ### B2：按日期计算横截面统计量
#
# 针对每个时间戳计算全市场的统计量。


# %%
def pd_cross_sectional():
    result = ohlcv_pd.groupby("timestamp").agg(
        {
            "close": ["mean", "std", "min", "max"],
            "volume": ["sum", "mean"],
        }
    )
    result.columns = ["_".join(col) for col in result.columns]
    return result.reset_index(drop=True)


# %%
def pl_cross_sectional():
    # 中文说明
    # 用 Polars 按时间戳计算横截面统计量（均值、标准差、最小值、最大值）。
    """Compute cross-sectional statistics (mean, std, min, max) per timestamp using Polars."""
    return ohlcv_pl.group_by("timestamp").agg(
        [
            pl.col("close").mean().alias("close_mean"),
            pl.col("close").std().alias("close_std"),
            pl.col("close").min().alias("close_min"),
            pl.col("close").max().alias("close_max"),
            pl.col("volume").sum().alias("volume_sum"),
            pl.col("volume").mean().alias("volume_mean"),
        ]
    )


r = benchmark_operation(
    "cross_sectional_stats", "B_groupby", pd_cross_sectional, pl_cross_sectional
)
groupby_results.append(r)

# %% [markdown]
# <a id="b3-symbol-level-statistics"></a>
#
# ### B3：证券级统计量
#
# 对每个证券汇总整个观察期间的数据。


# %%
def pd_symbol_stats():
    result = ohlcv_pd.groupby("symbol").agg(
        {
            "close": ["mean", "std", "min", "max", "count"],
            "volume": ["sum", "mean"],
            "high": "max",
            "low": "min",
        }
    )
    result.columns = ["_".join(col) for col in result.columns]
    return result.reset_index(drop=True)


# %%
def pl_symbol_stats():
    # 中文说明
    # 用 Polars 的 group_by 按证券汇总收盘价、成交量、最高价和最低价。
    """Compute per-symbol summary statistics (close, volume, high, low) using Polars group_by."""
    return (
        ohlcv_pl.group_by("symbol")
        .agg(
            [
                pl.col("close").mean().alias("close_mean"),
                pl.col("close").std().alias("close_std"),
                pl.col("close").min().alias("close_min"),
                pl.col("close").max().alias("close_max"),
                pl.col("close").count().cast(pl.Int64).alias("close_count"),
                pl.col("volume").sum().alias("volume_sum"),
                pl.col("volume").mean().alias("volume_mean"),
                pl.col("high").max().alias("high_max"),
                pl.col("low").min().alias("low_min"),
            ]
        )
        .drop("symbol")
    )


r = benchmark_operation("symbol_stats", "B_groupby", pd_symbol_stats, pl_symbol_stats)
groupby_results.append(r)

results.extend(groupby_results)

# %% [markdown]
# <a id="category-c-window-functions"></a>
#
# ## C 类：窗口函数
#
# 窗口函数参照同组的其他行计算当前行的值，是横截面标准化的基础。

# %%
print("\n" + "=" * 70)
print("CATEGORY C: WINDOW FUNCTIONS")
print("=" * 70)

window_results = []

# %% [markdown]
# <a id="c1-cross-sectional-z-score"></a>
#
# ### C1：横截面 Z 分数
#
# 在每个时间戳上，以当时的横截面为基准标准化收益率。


# %%
def pd_zscore():
    returns = ohlcv_pd.groupby("symbol")["close"].pct_change()
    grouped = returns.groupby(ohlcv_pd["timestamp"])
    zscore = (returns - grouped.transform("mean")) / grouped.transform("std")
    return zscore.rename("zscore")


# %%
def pl_zscore():
    # 中文说明
    # 使用 Polars 的 .over() 窗口，在每个时间戳上计算收益率的横截面 Z 分数。
    """Compute cross-sectional z-score of returns at each timestamp using Polars .over() windows."""
    return ohlcv_pl.with_columns(
        pl.col("close").pct_change().over("symbol").alias("returns")
    ).select(
        (
            (pl.col("returns") - pl.col("returns").mean().over("timestamp"))
            / pl.col("returns").std().over("timestamp")
        ).alias("zscore")
    )


r = benchmark_operation("cross_sectional_zscore", "C_window", pd_zscore, pl_zscore)
window_results.append(r)

# %% [markdown]
# <a id="c2-percentile-rank"></a>
#
# ### C2：百分位排名
#
# 将每个证券的收益率在同一时刻的横截面内排名，并用比例表示。分母是参与排名的观测数，这也是 pandas 的 `rank(pct=True)` 所用的分母。Polars 一侧过去以最大名次作除数，只有榜首没有并列时才会得到相同的值。一旦榜首并列，平均名次法会使最高名次低于观测数，于是整组每个位置的结果都会不同，而非只有并列位置不同。


# %%
def pd_rank():
    returns = ohlcv_pd.groupby("symbol")["close"].pct_change()
    return returns.groupby(ohlcv_pd["timestamp"]).rank(pct=True).rename("rank_pct")


# %%
def pl_rank():
    # 中文说明
    # 用 Polars 在每个时间戳的横截面内计算收益率的百分位排名。
    """Compute percentile rank of returns within each timestamp cross-section using Polars."""
    return ohlcv_pl.with_columns(
        pl.col("close").pct_change().over("symbol").alias("returns")
    ).select(
        (
            pl.col("returns").rank().over("timestamp") / pl.col("returns").count().over("timestamp")
        ).alias("rank_pct")
    )


r = benchmark_operation("percentile_rank", "C_window", pd_rank, pl_rank)
window_results.append(r)

# %% [markdown]
# <a id="c3-lagged-values"></a>
#
# ### C3：滞后值
#
# 对 `LAGS` 中每一个滞后期各生成一列，这是自回归特征集的常见结构。


# %%
def pd_lags():
    return pd.DataFrame(
        {f"close_lag_{lag}": ohlcv_pd.groupby("symbol")["close"].shift(lag) for lag in LAGS}
    )


# %%
def pl_lags():
    # 中文说明
    # 用 Polars 的 shift 和 .over() 为每个证券生成多个滞后列（1、5、21 天）。
    """Create multiple lag columns (1, 5, 21 days) per symbol using Polars shift with .over()."""
    return ohlcv_pl.select(
        [pl.col("close").shift(lag).over("symbol").alias(f"close_lag_{lag}") for lag in LAGS]
    )


r = benchmark_operation("lagged_values", "C_window", pd_lags, pl_lags)
window_results.append(r)

results.extend(window_results)

# %% [markdown]
# <a id="category-d-filtering"></a>
#
# ## D 类：过滤
#
# 过滤按条件选出数据子集。处理期权链时常常要组合多个条件。

# %%
print("\n" + "=" * 70)
print("CATEGORY D: FILTERING")
print("=" * 70)

filter_results = []

# %% [markdown]
# <a id="d1-simple-price-filter"></a>
#
# ### D1：简单的价格过滤

# %%
# 预先计算价格阈值（中位数）
price_threshold = float(ohlcv_pl.select(pl.col("close").median()).item())


def pd_simple_filter():
    result = ohlcv_pd[ohlcv_pd["close"] > price_threshold]
    return result


# %%
def pl_simple_filter():
    # 中文说明
    # 用 Polars 的 filter 选出收盘价高于价格中位数阈值的行。
    """Filter rows where close exceeds median price threshold using Polars filter."""
    result = ohlcv_pl.filter(pl.col("close") > price_threshold)
    return result


r = benchmark_operation("simple_filter", "D_filter", pd_simple_filter, pl_simple_filter)
filter_results.append(r)

# %% [markdown]
# <a id="d2-multi-condition-filter"></a>
#
# ### D2：多条件过滤
#
# 组合价格、成交量和证券代码条件。

# %%
# 获取用于过滤的证券代码列表
symbol_list = ohlcv_pl.select("symbol").unique().head(N_SYMBOLS // 2)["symbol"].to_list()
volume_threshold = float(ohlcv_pl.select(pl.col("volume").median()).item())


def pd_multi_filter():
    result = ohlcv_pd[
        (ohlcv_pd["close"] > price_threshold)
        & (ohlcv_pd["volume"] > volume_threshold)
        & (ohlcv_pd["symbol"].isin(symbol_list))
    ]
    return result


# %%
def pl_multi_filter():
    # 中文说明
    # 用 Polars 布尔表达式同时按价格、成交量和证券是否在名单中筛选。
    """Apply compound filter on price, volume, and symbol membership using Polars boolean expressions."""
    result = ohlcv_pl.filter(
        (pl.col("close") > price_threshold)
        & (pl.col("volume") > volume_threshold)
        & (pl.col("symbol").is_in(symbol_list))
    )
    return result


r = benchmark_operation("multi_condition_filter", "D_filter", pd_multi_filter, pl_multi_filter)
filter_results.append(r)

# %% [markdown]
# <a id="d3-range-filter-options-style"></a>
#
# ### D3：范围过滤（模拟期权筛选）
#
# 模拟按价内外程度和到期日筛选期权链。


# %%
def pd_range_filter():
    # 模拟条件：价格在参考值的 95–105% 之间，成交量也在指定范围内
    ref_price = price_threshold
    result = ohlcv_pd[
        (ohlcv_pd["close"] >= ref_price * 0.95)
        & (ohlcv_pd["close"] <= ref_price * 1.05)
        & (ohlcv_pd["volume"] >= volume_threshold * 0.5)
        & (ohlcv_pd["volume"] <= volume_threshold * 2.0)
    ]
    return result


# %%
def pl_range_filter():
    # 中文说明
    # 使用 Polars 的 is_between 按价格与成交量范围过滤，模拟按期权的价内外程度划分区间。
    """Filter by price and volume ranges using Polars is_between for options-style moneyness bands."""
    ref_price = price_threshold
    result = ohlcv_pl.filter(
        pl.col("close").is_between(ref_price * 0.95, ref_price * 1.05)
        & pl.col("volume").is_between(volume_threshold * 0.5, volume_threshold * 2.0)
    )
    return result


r = benchmark_operation("range_filter", "D_filter", pd_range_filter, pl_range_filter)
filter_results.append(r)

results.extend(filter_results)

# %% [markdown]
# <a id="category-e-joins"></a>
#
# ## E 类：连接
#
# 连接对于逐笔数据处理（匹配成交与报价）和面板数据操作都至关重要。

# %%
print("\n" + "=" * 70)
print("CATEGORY E: JOINS")
print("=" * 70)

join_results = []

# %% [markdown]
# <a id="e1-asof-join-trade-quote-matching"></a>
#
# ### E1：ASOF 连接（匹配成交与报价）
#
# 将每笔成交与当时最近的一条报价匹配，这是分析逐笔数据的基本操作。

# %% [markdown]
# 两个库都要求输入先排好序，但排序条件不同。pandas 的 `merge_asof` 要求整个数据帧按 `on` 列有序，`by` 列由内部处理；Polars 则要求先按 `by` 列，再按 `on` 列排序。排序是连接的先决条件，因而只在这里做一次，放在计时范围之外。

# %%
trades_pd_sorted = trades_pd.sort_values("timestamp").reset_index(drop=True)
quotes_pd_sorted = quotes_pd.sort_values("timestamp").reset_index(drop=True)
trades_pl_sorted = trades_pl.sort(["symbol", "timestamp"])
quotes_pl_sorted = quotes_pl.sort(["symbol", "timestamp"])


def pd_asof_join():
    result = pd.merge_asof(
        trades_pd_sorted,
        quotes_pd_sorted,
        on="timestamp",
        by="symbol",
        direction="backward",
    )
    return result


# %%
def pl_asof_join():
    # 中文说明
    # 使用 Polars 的 join_asof 和 backward 策略，为每笔成交匹配时间戳不晚于该笔成交的最新一条报价。
    """Match trades to most recent quotes via Polars join_asof with backward strategy."""
    result = trades_pl_sorted.join_asof(
        quotes_pl_sorted,
        on="timestamp",
        by="symbol",
        strategy="backward",
    )
    return result


r = benchmark_operation("asof_join", "E_join", pd_asof_join, pl_asof_join)
join_results.append(r)

# %% [markdown]
# <a id="e2-anti-join-find-unmatched-trades"></a>
#
# ### E2：反连接（找出不匹配的成交）
#
# 查找同一时间戳没有对应报价的成交，可用作数据质量检查。Polars 有原生反连接。如果当前 pandas 也有，就用原生实现；如果没有，只能做带指示列的左连接后再过滤，为了随后丢弃匹配行，必须先把每一行匹配结果都构造出来。可选算法的差别正是测试对象，因此单元会直接询问所安装的 pandas 支持哪种方式，不凭版本号猜测。
#
# 此处的行数是生成器的特性，不能当作数据质量结论。`generate_tick_data` 生成的成交时间比报价时间网格偏移五十微秒，所以没有成交与报价共享完全相同的时间戳，每一笔成交都会作为未匹配结果返回。反连接仍须做足查找工作，但没有走到匹配成功的分支。实际逐笔数据中多数成交可以匹配，此时带指示列的合并需要构造和丢弃的行会比这里更多。


# %% [markdown]
# 下方直接检测 pandas 是否支持原生反连接，不从主版本号推断。版本判断可能误判实际安装的功能，一旦误判，两条分支都会运行带指示列的合并，笔记本却会声称测过一个从未调用的功能。

# %%
try:
    pd.DataFrame({"k": [1]}).merge(pd.DataFrame({"k": [1]}), on="k", how="left_anti")
    HAS_PANDAS_ANTI_JOIN = True
except (TypeError, ValueError, KeyError):
    HAS_PANDAS_ANTI_JOIN = False
# 显示文字：pandas 原生反连接：`{('yes' if HAS_PANDAS_ANTI_JOIN else 'no, using indicator merge')}`
print(f"pandas native anti-join: {'yes' if HAS_PANDAS_ANTI_JOIN else 'no, using indicator merge'}")

ANTI_JOIN_KEYS = ["timestamp", "symbol"]
quote_keys_pd = quotes_pd_sorted[ANTI_JOIN_KEYS].drop_duplicates()
quote_keys_pl = quotes_pl_sorted.select(ANTI_JOIN_KEYS).unique()


def pd_anti_join():
    if HAS_PANDAS_ANTI_JOIN:
        return trades_pd_sorted.merge(quote_keys_pd, on=ANTI_JOIN_KEYS, how="left_anti")
    merged = trades_pd_sorted.merge(quote_keys_pd, on=ANTI_JOIN_KEYS, how="left", indicator=True)
    return merged[merged["_merge"] == "left_only"].drop("_merge", axis=1)


# %%
def pl_anti_join():
    # 中文说明
    # 使用 Polars 原生反连接找出没有匹配报价的成交。
    """Find trades without matching quotes using Polars' native anti-join."""
    return trades_pl_sorted.join(quote_keys_pl, on=ANTI_JOIN_KEYS, how="anti")


r = benchmark_operation("anti_join", "E_join", pd_anti_join, pl_anti_join)
join_results.append(r)

# %% [markdown]
# <a id="e3-inner-join"></a>
#
# ### E3：内连接
#
# 通过标准内连接合并相关的表。

# %% [markdown]
# 只构建一次查找表，再转换为另一种格式。过去两边分别用 `np.random.choice` 随机抽取行业，证券顺序又分别取自两个库的 `unique()`，而两个库返回的顺序不同。这样得到的连接结果是两张不同的表，无法比较性能。

# %%
SECTORS = ["Tech", "Finance", "Healthcare", "Energy"]
symbols_df_pl = pl.DataFrame(
    {
        "symbol": sorted(ohlcv_pl["symbol"].unique().to_list()),
        "sector": np.random.choice(SECTORS, size=N_SYMBOLS),
    }
)
symbols_df_pd = symbols_df_pl.to_pandas()


def pd_inner_join():
    result = ohlcv_pd.merge(symbols_df_pd, on="symbol", how="inner")
    return result


# %%
def pl_inner_join():
    # 中文说明
    # 用 Polars 按证券代码进行内连接，将 OHLCV 与行业查找表合并。
    """Inner-join OHLCV with sector lookup table using Polars join on symbol."""
    result = ohlcv_pl.join(symbols_df_pl, on="symbol", how="inner")
    return result


r = benchmark_operation("inner_join", "E_join", pd_inner_join, pl_inner_join)
join_results.append(r)

results.extend(join_results)

# %% [markdown]
# <a id="category-f-lazy-evaluation-and-streaming"></a>
#
# ## F 类：惰性求值与流式处理
#
# 在 Parquet 文件上测试惰性求值的效果。通过谓词下推，Polars 往往在这一类操作中表现出最大的优势。

# %%
print("\n" + "=" * 70)
print("CATEGORY F: LAZY/STREAMING")
print("=" * 70)

lazy_results = []

# 将数据保存为 Parquet，以便测试惰性求值
parquet_path = BENCHMARK_DIR / f"ohlcv_{ACTIVE_SCALE.lower()}.parquet"
ohlcv_pl.write_parquet(parquet_path)
# 显示文字：Parquet 文件：`{parquet_path.stat().st_size / 1000000.0:.1f}` MB
print(f"Parquet file: {parquet_path.stat().st_size / 1e6:.1f} MB")

# %% [markdown]
# <a id="f1-lazy-filter-predicate-pushdown"></a>
#
# ### F1：惰性过滤（谓词下推）
#
# 在扫描过程中就进行过滤，Polars 可以将筛选谓词下推到 Parquet 读取器。


# %%
def pd_lazy_filter():
    # pandas：必须先读取全部记录，再过滤
    df = pd.read_parquet(parquet_path)
    result = df[df["close"] > price_threshold]
    return result


# %%
def pl_lazy_filter():
    # 中文说明
    # 使用 Polars 惰性 API 扫描 Parquet，以谓词下推在读取过程中完成过滤。
    """Scan parquet with predicate pushdown, filtering during read via Polars lazy API."""
    # Polars：通过谓词下推，在读取时就过滤
    result = pl.scan_parquet(parquet_path).filter(pl.col("close") > price_threshold).collect()
    return result


r = benchmark_operation("lazy_filter", "F_lazy", pd_lazy_filter, pl_lazy_filter)
lazy_results.append(r)

# %% [markdown]
# <a id="f2-column-projection"></a>
#
# ### F2：列投影
#
# 仅读取所需列，两个库都支持这项优化。


# %%
def pd_column_projection():
    df = pd.read_parquet(parquet_path, columns=["timestamp", "symbol", "close", "volume"])
    return df


# %%
def pl_column_projection():
    # 中文说明
    # 通过 Polars 的惰性扫描和列投影，只读取 Parquet 中选定的列。
    """Read only selected columns from parquet using Polars lazy scan with column projection."""
    df = pl.scan_parquet(parquet_path).select(["timestamp", "symbol", "close", "volume"]).collect()
    return df


r = benchmark_operation("column_projection", "F_lazy", pd_column_projection, pl_column_projection)
lazy_results.append(r)

# %% [markdown]
# <a id="f3-combined-filter--aggregation-query-optimization"></a>
#
# ### F3：过滤与聚合结合（查询优化）
#
# 这项复杂查询可受益于 Polars 的查询优化器。


# %%
def pd_combined_query():
    df = pd.read_parquet(parquet_path)
    result = (
        df[df["close"] > price_threshold]
        .groupby("symbol")
        .agg({"close": "mean", "volume": "sum"})
        .reset_index()
    )
    return result


# %%
def pl_combined_query():
    # 中文说明
    # 用一次惰性查询完成过滤和聚合，让 Polars 查询优化器优化执行计划。
    """Filter and aggregate in one lazy query, leveraging Polars query optimizer."""
    result = (
        pl.scan_parquet(parquet_path)
        .filter(pl.col("close") > price_threshold)
        .group_by("symbol")
        .agg(
            [
                pl.col("close").mean(),
                pl.col("volume").sum(),
            ]
        )
        .collect()
    )
    return result


r = benchmark_operation("combined_query", "F_lazy", pd_combined_query, pl_combined_query)
lazy_results.append(r)

results.extend(lazy_results)

# %% [markdown]
# <a id="category-g-memory-efficiency"></a>
#
# ## G 类：内存效率
#
# 本节只报告两个库各自估算的数据帧内存占用。
#
# 过去曾用 `psutil` 分别在复制前后读取进程常驻内存，并将其差值算作本次复制的内存开销。常驻内存差值无法回答这个问题：分配器可以从已持有的内存页满足请求，释放时也可能不把内存归还给内核。测量值因而受分配器状态驱动，未必反映本次复制；当时打印的两个读数在笔记本后文也没有被使用。
#
# 只要先说明计量差异，两种自报结果仍值得了解。两边的数值列每个值都占八字节，对比值几乎没有贡献；差异几乎全部来自证券代码列，两个库对它的表示不同。pandas 的 object 列是一个指针数组，指向各 Python 字符串对象，每个对象都有自己的对象头，因此七个字符的证券代码可占几十字节。Polars 则将同一列存为紧密排列的 UTF-8 数据与偏移量，证券代码占用的空间接近字符本身的大小。
#
# 两边都没有特别利用代码重复的性质。这一列保持为 `pl.String` 类型；虽然不同证券代码只有少数几个，转为分类类型还能进一步压缩，但那是另外一种测量，本篇没有测试。
#
# 下面两个值都先按字节读取，再除以同一个换算因子。Polars 的 `estimated_size("mb")` 返回二进制兆字节，而 pandas 的 `memory_usage` 返回字节。如果一边除以 1e6，另一边直接沿用数值，就会将比值虚增约 5%，这个差距小到很容易被误认为是库本身造成的。

# %%
print("\n" + "=" * 70)
print("CATEGORY G: MEMORY EFFICIENCY")
print("=" * 70)

memory_results = []

# %% [markdown]
# <a id="g1-what-each-library-says-the-panel-costs"></a>
#
# ### G1：两个库分别报告的面板内存用量

# %%
gc.collect()
BYTES_PER_MB = 1e6

pd_estimated = ohlcv_pd.memory_usage(deep=True).sum() / BYTES_PER_MB
pl_estimated = ohlcv_pl.estimated_size("b") / BYTES_PER_MB

pd_symbol_mb = ohlcv_pd["symbol"].memory_usage(deep=True) / BYTES_PER_MB
pl_symbol_mb = ohlcv_pl["symbol"].estimated_size("b") / BYTES_PER_MB

# 显示文字：面板大小，按各库自己的统计口径：
print("Panel size, each library's own accounting:")
# 显示文字：pandas 的 memory_usage(deep=True) 结果：`{pd_estimated:.1f}` MB
print(f"  pandas memory_usage(deep=True): {pd_estimated:.1f} MB")
# 显示文字：Polars 的 estimated_size 结果：`{pl_estimated:.1f}` MB
print(f"  Polars estimated_size:          {pl_estimated:.1f} MB")
# 显示文字：两者之比：`{pd_estimated / pl_estimated:.2f}` 倍
print(f"  Ratio:                          {pd_estimated / pl_estimated:.2f}x")
# 显示文字：单看证券代码列：
print("\nThe symbol column alone:")
# 显示文字：pandas：总计 `{pd_estimated:.1f}` MB，证券代码列占 `{pd_symbol_mb:.1f}` MB，每行 `{pd_symbol_mb * BYTES_PER_MB / total_rows:.0f}` 字节
print(
    f"  pandas: {pd_symbol_mb:.1f} MB of the {pd_estimated:.1f} MB, "
    f"{pd_symbol_mb * BYTES_PER_MB / total_rows:.0f} bytes a row"
)
# 显示文字：Polars：总计 `{pl_estimated:.1f}` MB，证券代码列占 `{pl_symbol_mb:.1f}` MB，每行 `{pl_symbol_mb * BYTES_PER_MB / total_rows:.0f}` 字节
print(
    f"  Polars: {pl_symbol_mb:.1f} MB of the {pl_estimated:.1f} MB, "
    f"{pl_symbol_mb * BYTES_PER_MB / total_rows:.0f} bytes a row"
)
# 显示文字：证券代码本身长 `{len(ohlcv_pl['symbol'][0])}` 个字符。
print(f"  The symbols themselves are {len(ohlcv_pl['symbol'][0])} characters.")

memory_results.append(
    {
        "category": "G_memory",
        "measure": "panel_size_mb",
        "pandas_mb": pd_estimated,
        "polars_mb": pl_estimated,
        "ratio": pd_estimated / pl_estimated,
    }
)
memory_results.append(
    {
        "category": "G_memory",
        "measure": "symbol_column_mb",
        "pandas_mb": pd_symbol_mb,
        "polars_mb": pl_symbol_mb,
        "ratio": pd_symbol_mb / pl_symbol_mb,
    }
)

# %% [markdown]
# <a id="category-h-string-operations"></a>
#
# ## H 类：字符串操作
#
# 处理大量证券代码时，字符串操作常是性能瓶颈。启用 PyArrow 字符串后，pandas 处理这类操作的方式与未启用时不同；环境设置单元给出了本次运行的实际情况。

# %%
print("\n" + "=" * 70)
print("CATEGORY H: STRING OPERATIONS")
print("=" * 70)

string_results = []

# %% [markdown]
# <a id="h1-string-contains"></a>
#
# ### H1：字符串包含判断
#
# 查找的子串从实际存在的证券代码中选取，而不写成固定字面量。例如 `SYM_0` 在这里没有区分度：生成器从 `SYM_000` 起依次为证券命名，无论有十个还是一百个证券，面板中每个代码都以 `SYM_0` 开头。该过滤条件永远为真，结果就是一次全量扫描。选出匹配证券比例最接近 `STRING_MATCH_TARGET_SHARE` 的数字作为子串，就能在各种证券数量下区分记录；单元会打印实际匹配比例。


# %%
STRING_MATCH_TARGET_SHARE = 0.25

_symbols = ohlcv_pl["symbol"].unique().to_list()
STRING_MATCH_PATTERN = min(
    (str(digit) for digit in range(10)),
    key=lambda needle: abs(
        sum(needle in symbol for symbol in _symbols) / len(_symbols) - STRING_MATCH_TARGET_SHARE
    ),
)
_matching_symbols = sum(STRING_MATCH_PATTERN in symbol for symbol in _symbols)
assert 0 < _matching_symbols < len(_symbols), (
    f"{STRING_MATCH_PATTERN!r} matches {_matching_symbols} of {len(_symbols)} symbols, "
    "so the filter is not a filter"
)
# 显示文字：查找子串 `{STRING_MATCH_PATTERN!r}`，在 `{len(_symbols)}` 个证券中匹配 `{_matching_symbols}` 个（`{_matching_symbols / len(_symbols):.0%}`）
print(
    f"String needle {STRING_MATCH_PATTERN!r} matches {_matching_symbols} of "
    f"{len(_symbols)} symbols ({_matching_symbols / len(_symbols):.0%})"
)


def pd_str_contains():
    return ohlcv_pd[ohlcv_pd["symbol"].str.contains(STRING_MATCH_PATTERN, regex=False)]


# %%
def pl_str_contains():
    # 中文说明
    # 按给定字面子串筛选证券代码列中的行。
    """Filter rows by a literal substring match on the symbol column."""
    return ohlcv_pl.filter(pl.col("symbol").str.contains(STRING_MATCH_PATTERN, literal=True))


r = benchmark_operation("str_contains", "H_string", pd_str_contains, pl_str_contains)
string_results.append(r)

# %% [markdown]
# <a id="h2-string-replace"></a>
#
# ### H2：字符串替换


# %%
def pd_str_replace():
    return ohlcv_pd["symbol"].str.replace("SYM_", "SYMBOL_", regex=False).rename("symbol_new")


# %%
def pl_str_replace():
    # 中文说明
    # 用 Polars 的 str.replace 在字面匹配模式下替换证券代码列中的子串。
    """Replace a substring in the symbol column with Polars str.replace in literal mode."""
    return ohlcv_pl.select(
        pl.col("symbol").str.replace("SYM_", "SYMBOL_", literal=True).alias("symbol_new")
    )


r = benchmark_operation("str_replace", "H_string", pd_str_replace, pl_str_replace)
string_results.append(r)

# %% [markdown]
# <a id="h3-string-extract-pattern-matching"></a>
#
# ### H3：字符串提取（模式匹配）


# %%
def pd_str_extract():
    return ohlcv_pd["symbol"].str.extract(r"SYM_(\d+)", expand=False).rename("symbol_num")


# %%
def pl_str_extract():
    # 中文说明
    # 通过正则表达式捕获组，从证券代码中提取数字后缀。
    """Extract the numeric suffix from symbol via a regex capture group."""
    return ohlcv_pl.select(
        pl.col("symbol").str.extract(r"SYM_(\d+)", group_index=1).alias("symbol_num")
    )


r = benchmark_operation("str_extract", "H_string", pd_str_extract, pl_str_extract)
string_results.append(r)

results.extend(string_results)

# %% [markdown]
# <a id="results-summary"></a>
#
# ## 结果汇总
#
# 这个单元有两处容易误算，处理方式如下。
#
# 第一，不对加速比取算术平均。加速比是比值，交换两个库后，比值的算术平均不具备对称性。一个操作中 Polars 快十倍，另一个中慢十倍，算术平均会大于五倍，而非持平。两者的几何平均才等于一；互换两库后得到其倒数，符合汇总比值所需的性质。
#
# 第二，内存测量不放进耗时表。若把这些行拼入，`pandas_time` 和 `polars_time` 列中就会混入以 MB 计的值。即使加注释，也无法阻止它们参与平均加速比、两个库分别胜出的操作数、加速比直方图，以及横纵轴均以秒计的散点图。

# %%
print("\n" + "=" * 70)
print("BENCHMARK RESULTS SUMMARY")
print("=" * 70)

results_df = pl.DataFrame(results)

# 按类别汇总
# 显示文字：### 分类别结果
print("\n### By category")
category_summary = (
    results_df.group_by("category")
    .agg(
        [
            pl.col("speedup").log().mean().exp().alias("geometric_mean_speedup"),
            pl.col("speedup").min().alias("min_speedup"),
            pl.col("speedup").max().alias("max_speedup"),
            pl.len().alias("n_ops"),
        ]
    )
    .sort("geometric_mean_speedup", descending=True)
)
display(category_summary)

print("\n### Overall")
overall_speedup = results_df.select(pl.col("speedup").log().mean().exp()).item()
# 显示文字：几何平均加速比（Polars 相对于 pandas）：`{overall_speedup:.2f}` 倍
print(f"Geometric mean speedup (Polars over pandas): {overall_speedup:.2f}x")

operations_faster = results_df.filter(pl.col("speedup") > 1.0).height
operations_slower = results_df.filter(pl.col("speedup") < 1.0).height
# 显示文字：Polars 更快的操作数：`{operations_faster}`/`{results_df.height}`
print(f"Operations where Polars is faster: {operations_faster}/{results_df.height}")
# 显示文字：pandas 更快的操作数：`{operations_slower}`/`{results_df.height}`
print(f"Operations where pandas is faster: {operations_slower}/{results_df.height}")

# 显示文字：详细结果，按加速比排序：
print("\nDetailed results, sorted by speedup:")
display(results_df.sort("speedup", descending=True))

# 显示文字：单独报告内存，因为 MB 与秒是不同的单位：
print("\nMemory, reported separately because megabytes are not seconds:")
display(pl.DataFrame(memory_results))

# %% [markdown]
# <a id="visualization"></a>
#
# ## 可视化

# %%
fig = make_subplots(
    rows=2,
    cols=2,
    subplot_titles=[
        "Speedup by category",
        "Time per operation, widest gaps first",
        "Distribution of speedups",
        "pandas time against Polars time",
    ],
    specs=[
        [{"type": "bar"}, {"type": "bar"}],
        [{"type": "histogram"}, {"type": "scatter"}],
    ],
)

# 1. 各类别的加速比
cat_data = category_summary.sort("geometric_mean_speedup", descending=True)
fig.add_trace(
    go.Bar(
        x=cat_data["category"].to_list(),
        y=cat_data["geometric_mean_speedup"].to_list(),
        marker_color=COLORS["blue"],
        text=[f"{v:.1f}x" for v in cat_data["geometric_mean_speedup"].to_list()],
        textposition="outside",
        showlegend=False,
    ),
    row=1,
    col=1,
)
fig.add_hline(y=1.0, line_dash="dash", line_color="gray", row=1, col=1)

# 2. 各操作的耗时（分组柱状图）
sorted_results = results_df.sort("speedup", descending=True).head(TOP_OPERATIONS_CHARTED)
fig.add_trace(
    go.Bar(
        name="pandas",
        x=sorted_results["operation"].to_list(),
        y=sorted_results["pandas_time"].to_list(),
        marker_color=COLORS["amber"],
    ),
    row=1,
    col=2,
)
fig.add_trace(
    go.Bar(
        name="Polars",
        x=sorted_results["operation"].to_list(),
        y=sorted_results["polars_time"].to_list(),
        marker_color=COLORS["blue"],
    ),
    row=1,
    col=2,
)

# 3. 加速比分布
fig.add_trace(
    go.Histogram(
        x=results_df["speedup"].to_list(),
        nbinsx=20,
        marker_color=COLORS["blue"],
        opacity=0.7,
        showlegend=False,
    ),
    row=2,
    col=1,
)
fig.add_vline(x=1.0, line_dash="dash", line_color="red", row=2, col=1)

# 4. pandas 与 Polars 耗时散点图
fig.add_trace(
    go.Scatter(
        x=results_df["pandas_time"].to_list(),
        y=results_df["polars_time"].to_list(),
        mode="markers",
        marker=dict(color=COLORS["blue"], size=10),
        text=results_df["operation"].to_list(),
        hovertemplate="%{text}<br>pandas: %{x:.4f}s<br>Polars: %{y:.4f}s<extra></extra>",
        showlegend=False,
    ),
    row=2,
    col=2,
)
# 添加对角线（性能相同线）
max_time = max(results_df["pandas_time"].max(), results_df["polars_time"].max())
fig.add_trace(
    go.Scatter(
        x=[0, max_time],
        y=[0, max_time],
        mode="lines",
        line=dict(dash="dash", color="gray"),
        showlegend=False,
    ),
    row=2,
    col=2,
)

# 更新图表布局
fig.update_xaxes(title_text="Category", row=1, col=1)
# 显示文字：加速比的几何平均
fig.update_yaxes(title_text="Speedup, geometric mean", row=1, col=1)

fig.update_xaxes(title_text="Operation", tickangle=45, row=1, col=2)
# 显示文字：耗时（秒）
fig.update_yaxes(title_text="Time (s)", type="log", dtick=1, row=1, col=2)

# 显示文字：加速比（pandas 耗时 / Polars 耗时）
fig.update_xaxes(title_text="Speedup (pandas time / Polars time)", row=2, col=1)
fig.update_yaxes(title_text="Count", row=2, col=1)

# 显示文字：pandas 耗时（秒）
fig.update_xaxes(title_text="pandas time (s)", row=2, col=2)
# 显示文字：Polars 耗时（秒）
fig.update_yaxes(title_text="Polars time (s)", row=2, col=2)

# 显示文字：按操作类别及具体操作比较 pandas 与 Polars
fig.update_layout(
    title_text="pandas against Polars, by operation category and by operation",
    height=850,
    width=1200,
    showlegend=True,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    barmode="group",
)

# 显示文字：pandas `{PANDAS_VERSION}` 与 Polars `{POLARS_VERSION}` 对比，`{ACTIVE_SCALE}` 规模，`{total_rows:,}` 行，`{results_df.height}` 项操作，每项计时 `{TIMING_RUNS}` 次。右上子图展示差距最大的 `{min(TOP_OPERATIONS_CHARTED, results_df.height)}` 项操作。
print(
    f"pandas {PANDAS_VERSION} against Polars {POLARS_VERSION}, {ACTIVE_SCALE} scale, "
    f"{total_rows:,} rows, {results_df.height} operations, {TIMING_RUNS} timed runs each. "
    f"The upper-right panel shows the {min(TOP_OPERATIONS_CHARTED, results_df.height)} "
    f"operations with the widest gap."
)
# %% [markdown]
# 替代文本必须描述本次实际生成的图像。凡是涉及结果而非图形布局的部分，都应按实测结果计算。若文字写死为“每组都是 pandas 柱更高”，就变成了对别人硬件的断言，而依靠替代文本的读者恰恰无法用图像核实这个说法。

# %%
_charted_pandas_slower = int((sorted_results["pandas_time"] > sorted_results["polars_time"]).sum())
_charted = sorted_results.height
_below_diagonal = operations_faster
# 显示文字：四幅子图。左上：每个参与计时的操作类别一根柱，表示 Polars 相对 pandas 的几何平均加速比，从左到右按柱高递减，每根柱标注倍数，虚线表示双方持平。右上：在以秒为单位的对数轴上并列绘出 pandas 与 Polars 的耗时，只画差距最大的操作，并未画出全部操作；所示 `{_charted}` 对柱中有 `{_charted_pandas_slower}` 对是 pandas 的柱较高。左下：加速比的直方图，虚线表示持平。右下：pandas 与 Polars 耗时的散点图，每项操作一个点，对角虚线表示耗时相同；`{results_df.height}` 个点中有 `{_below_diagonal}` 个落在对角线下，每个这样的点都对应一个 Polars 更早完成的操作。
show_plotly_with_alt(
    fig,
    "Four panels. Top left, one bar per timed operation category giving the geometric "
    "mean speedup of Polars over pandas, tallest on the left, each labelled with its "
    "multiple, against a dashed line at parity. Top right, paired bars of pandas time "
    "and Polars time on a logarithmic seconds axis, for the operations with the widest "
    "gaps rather than for all of them; the pandas bar is the taller of the pair in "
    f"{_charted_pandas_slower} of the {_charted} pairs shown. Bottom left, a histogram "
    "of the speedups with a dashed line at parity. Bottom right, a scatter of pandas "
    "time against Polars time, one point per operation, with a dashed diagonal marking "
    f"equal times; {_below_diagonal} of the {results_df.height} points sit below the "
    "diagonal, one for each operation Polars finished sooner.",
)

# %% [markdown]
# <a id="save-results"></a>
#
# ## 保存结果

# %%
# 保存详细结果
csv_path = RESULTS_DIR / f"pandas_polars_{ACTIVE_SCALE.lower()}.csv"
results_df.write_csv(csv_path)
# 显示文字：结果已保存至：`{display_path(csv_path)}`
print(f"Results saved to: {display_path(csv_path)}")

# 保存汇总结果
summary_df = pl.DataFrame(
    {
        "metric": [
            "pandas_version",
            "polars_version",
            "scale",
            "total_rows",
            "geometric_mean_speedup",
            "operations_tested",
            "polars_faster_count",
            "pandas_faster_count",
            "cow_enabled",
            "pyarrow_strings",
        ],
        "value": [
            PANDAS_VERSION,
            POLARS_VERSION,
            ACTIVE_SCALE,
            str(total_rows),
            f"{overall_speedup:.2f}",
            str(results_df.height),
            str(operations_faster),
            str(operations_slower),
            str(COW_ENABLED),
            str(PYARROW_STRINGS),
        ],
    }
)
summary_path = RESULTS_DIR / f"pandas_polars_summary_{ACTIVE_SCALE.lower()}.csv"
summary_df.write_csv(summary_path)
# 显示文字：汇总已保存至：`{display_path(summary_path)}`
print(f"Summary saved to: {display_path(summary_path)}")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点

# %% [markdown]
# 下面的排名从本次实测结果中读取，而不写死在正文里，因为排名会随数据规模和机器配置而变化。

# %%
_ranked = category_summary.sort("geometric_mean_speedup", descending=True)
_top2 = _ranked.head(2)["category"].to_list()
_bot2 = _ranked.tail(2)["category"].to_list()
# 显示文字：规模：`{ACTIVE_SCALE}`（`{total_rows:,}` 行）
print(f"Scale: {ACTIVE_SCALE} ({total_rows:,} rows)")
# 显示文字：当前规模下 Polars 领先最多的类别：`{', '.join(_top2)}`
print(f"Widest Polars margin at this scale: {', '.join(_top2)}")
# 显示文字：差距最小或 pandas 领先的类别：`{', '.join(_bot2)}`
print(f"Narrowest margin, or pandas ahead: {', '.join(_bot2)}")

# %% [markdown]
# <a id="what-the-table-above-shows"></a>
#
# ### 如何理解上表
#
# 每行代表本次数据规模下，该类别内 Polars 相对 pandas 加速比的几何平均。排序取决于规模，因此上方的单元从实测表中读取领先幅度最大和最小的类别，不在正文中预先点名。
#
# 与规模无关的是背后的机制。每次调用 Polars，在接触数据之前就需付出规划和分派任务的固定开销。在小面板上，操作本身很短，这项开销占比很大，领先幅度因而微小且不稳定，同一类别不同次运行可能落在持平线两侧。面板越大，固定开销不变，实际工作量却增加，可以并行化的操作就会逐渐拉开差距。用两种规模运行本篇即可看出方向；哪些类别的差距变化最大，既与库有关，也同样取决于机器的核心数。
#
# <a id="decision-framework"></a>
#
# ### 选择依据
#
# | 数据规模 | 选择 | 原因 |
# |-----------|--------|--------|
# | < 100K 行 | 两者均可 | pandas 仍有竞争力，Polars 需要额外学习 |
# | 100K–1M 行 | 优先 Polars | 连接、分组和字符串操作上的差距扩大 |
# | > 1M 行 | Polars | 并行化的优势在此最明显 |
# | 可视化 | 转换为 pandas | 与 matplotlib、seaborn 兼容 |
#
# <a id="migration-notes"></a>
#
# ### 迁移说明
#
# 1. **升级 pandas** 到支持写时复制和 PyArrow 字符串的版本，调用处不用改代码，但上面报告的内存用量和字符串耗时都会改变。环境设置单元会显示本次运行是否已启用这些特性。
# 2. **迁移到 Polars** 时，在你实际处理的规模下，先从上表差距最大的类别入手，最早能看到收益。
# 3. **新项目**可以从 Polars 开始，到绘图时才转换为 pandas，因为在这里，现有生态仍然需要它。
#
# **对应书中章节**：§2.4（*数据存储*）将 DataFrame 引擎的选择与磁盘格式、数据库的选择一并讨论。

# %%
print("=" * 70)
print("BENCHMARK COMPLETE")
print("=" * 70)
# 显示文字：pandas `{PANDAS_VERSION}` 对比 Polars `{POLARS_VERSION}`，规模 `{ACTIVE_SCALE}`
print(f"pandas {PANDAS_VERSION} vs Polars {POLARS_VERSION}, scale {ACTIVE_SCALE}")
# 显示文字：结果：`{display_path(csv_path)}`
print(f"Results: {display_path(csv_path)}")
