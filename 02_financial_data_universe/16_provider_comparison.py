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
# <a id="provider-comparison-multi-source-data-acquisition"></a>
#
# # 比较数据提供器：从多个来源获取数据
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
# 演示 `ml4t.data.providers` 中统一的 `fetch_ohlcv()` 接口如何访问 YahooFinance、WikiPrices 和 FRED，然后建立按优先级切换来源的机制，并生成比较价格水平的供应商差异报告。本篇为后续 ETF 案例准备轮动策略的候选基金范围。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
# - 用同一种调用方式从多个提供器获取 OHLCV。
# - 构建按优先级尝试来源的获取器，提高生产环境的容错能力。
# - 量化来源间的差异，包括行数及价格差异统计，使多源拼接过程可审计。
# - 利用支持历史版本查询的 FRED 获取宏观序列，供叠加风险控制使用。
#
# <a id="book-reference"></a>
#
# ## 对应书中章节
# 第 2 章 §2.3（多数据源拼接）。这里生成的 ETF 集合供 `case_studies/etfs/` 流程使用。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
# - 需要联网调用 YahooFinance 和 FRED。本篇专门演示从提供器获取数据，因此在生成发布版的流程中，仅这些位置有意使用实时 API 调用。
# - 历史数据段需要 `ML4T_DATA_PATH/equities/market/us_equities/us_equities.parquet` 下的 WikiPrices Parquet 文件。
# - §8 需要设置 `FRED_API_KEY`，可免费注册获取。

# %%
# 中文说明
# 比较提供器：通过 ml4t-data 的数据提供器从多个来源采集数据。
"""Provider Comparison — Multi-source data acquisition with ml4t-data providers."""

import os
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import polars as pl
from ml4t.data.providers import WikiPricesProvider, YahooFinanceProvider
from ml4t.data.providers.fred import FREDProvider

from utils.paths import display_path
from utils.style import COLORS, show_plotly_with_alt

# %% [markdown]
# <a id="declared-parameters"></a>
#
# ### 声明参数
#
# `AS_OF_DATE` 将所有窗口的右端固定下来，使输出在图书两次修订之间保持稳定，不随当前日期变化。修订图书时再向前推进该日期。
#
# 第 7 节计算夏普比率时会减去 `RISK_FREE_RATE`。将它设为参数，是因为无风险利率是一项选择而非算式常数；选错可能改变输出表中的名次。
#
# FRED 密钥只在最后的第 8 节使用，没有密钥也能运行前面所有内容。

# %% tags=["parameters"]
AS_OF_DATE = "2025-01-15"
HISTORY_YEARS = 5

COMPARE_SYMBOL = "AAPL"
COMPARE_START = "2017-01-01"
COMPARE_END = "2017-12-31"
DISCREPANCY_PCT = 0.1  # 收盘价差异超过此值，视为实质差异而非舍入误差
EXACT_MATCH_PCT = 0.01  # 低于此值，视两个收盘价为同一数值

RISK_FREE_RATE = 2.0  # 年化百分比，计算夏普比率时扣除
TRADING_DAYS_PER_YEAR = 252

FRED_SERIES = ["VIXCLS", "DGS10"]
FRED_START = "2023-01-01"
FRED_END = "2024-01-01"

# %% [markdown]
# ---
#
# <a id="section-1-understanding-the-provider-architecture"></a>
#
# ## 第 1 节：理解数据提供器架构
#
# ml4t-data 提供从多个来源获取数据的**统一接口**。各提供器均继承 `BaseProvider`，实现同一个 `fetch_ohlcv()` 方法。
#
# <a id="key-benefits"></a>
#
# ### 主要优点：
# 1. **一致性**：无论数据源为何，都使用同一个 API。
# 2. **验证**：自动检查 OHLC 价格约束。
# 3. **Polars 输出**：`22_pandas_polars_benchmark` 将实测这对本项目有多大价值。
# 4. **速率限制**：内置节流，避免触发 API 封禁。
# 5. **熔断器**：自动检测故障并恢复。

# %% [markdown]
# 下表列出各类数据提供器。本篇实际调用 Yahoo、WikiPrices 和 FRED；其余提供器需要各自的 API 密钥，将在使用相应资产类别的笔记本中演示。

# %%
providers_info = pl.DataFrame(
    {
        "provider": [
            "YahooFinanceProvider",
            "WikiPricesProvider",
            "FREDProvider",
            "EODHDProvider",
            "BinanceAPIProvider",
        ],
        "asset_class": [
            "US Equities, ETFs",
            "US Equities (Historical)",
            "Economic Indicators",
            "Global Equities",
            "Crypto",
        ],
        "api_key_required": [
            "No",
            "No (local file)",
            "Yes (free)",
            "Yes (free tier)",
            "No",
        ],
        "date_range": ["~30 years", "1962-2018", "50+ years", "~20 years", "~5 years"],
        "demonstrated_in": [
            "this notebook",
            "this notebook",
            "this notebook",
            "10_crypto_perps_eda",
            "10_crypto_perps_eda",
        ],
    }
)
providers_info

# %% [markdown]
# ---
#
# <a id="section-2-fetching-data-with-yahoo-finance"></a>
#
# ## 第 2 节：从 Yahoo Finance 获取数据
#
# Yahoo Finance 无需 API 密钥，是最简单的起点。下面为动量策略获取候选 ETF 的数据。

# %%
# 定义轮动策略使用的 ETF 投资范围
ETF_UNIVERSE = ["SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "GLD"]

end_date = AS_OF_DATE
start_date = (
    datetime.strptime(AS_OF_DATE, "%Y-%m-%d") - timedelta(days=HISTORY_YEARS * 365)
).strftime("%Y-%m-%d")

# 显示文字：正在获取 `{start_date}` 至 `{end_date}` 的数据
print(f"Fetching data from {start_date} to {end_date}")
# 显示文字：ETF 投资范围：`{ETF_UNIVERSE}`
print(f"ETF Universe: {ETF_UNIVERSE}")

# %%
# 创建 Yahoo Finance 提供器
yahoo = YahooFinanceProvider()

# 取 SPY 作为主要示例
spy_data = yahoo.fetch_ohlcv("SPY", start_date, end_date)

# 显示文字：已获取 `{len(spy_data)}` 行 SPY 数据
print(f"Fetched {len(spy_data)} rows of SPY data")
# 显示文字：日期范围：`{spy_data['timestamp'].min()}` 至 `{spy_data['timestamp'].max()}`
print(f"Date range: {spy_data['timestamp'].min()} to {spy_data['timestamp'].max()}")
# 显示文字：样本数据：
print("\nSample data:")
print(spy_data.head())

# %%
# 查看字段结构：ml4t-data 为不同来源提供统一的列名
# 显示文字：字段结构（所有提供器一致）：
print("Schema (consistent across all providers):")
for name, dtype in spy_data.schema.items():
    print(f"  {name}: {dtype}")

# %%
# 获取全部候选 ETF；如有代码缺失，明确报错
etf_data = {symbol: yahoo.fetch_ohlcv(symbol, start_date, end_date) for symbol in ETF_UNIVERSE}
# 显示文字：已获取 `{len(etf_data)}`/`{len(ETF_UNIVERSE)}` 只 ETF，共 `{sum((len(d) for d in etf_data.values())):,}` 行日频记录
print(
    f"Fetched {len(etf_data)}/{len(ETF_UNIVERSE)} ETFs · "
    f"{sum(len(d) for d in etf_data.values()):,} total daily rows"
)

# %%
# 合成一个数据框，并保留证券代码列
combined_dfs = []
for symbol, df in etf_data.items():
    combined_dfs.append(df.with_columns(pl.lit(symbol).alias("symbol")))

etf_universe_df = pl.concat(combined_dfs).sort(["symbol", "timestamp"])

(
    etf_universe_df.group_by("symbol")
    .agg(
        pl.col("timestamp").min().alias("start"),
        pl.col("timestamp").max().alias("end"),
        pl.len().alias("rows"),
        pl.col("close").last().alias("last_close"),
    )
    .sort("symbol")
)

# %% [markdown]
# ---
#
# <a id="section-3-historical-data-with-wikiprices"></a>
#
# ## 第 3 节：用 WikiPrices 获取历史数据
#
# 回测跨度达到 30 年或更长时，Yahoo Finance 存在局限。WikiPrices 提供约 1962 至 2018 年的美国股票长期历史，包含许多已退市证券。
#
# **主要优点**：覆盖了退市公司，但仍须专门检查幸存者偏差并处理退市收益（见 `08_survivorship_bias_detection`）。

# %%
from utils import ML4T_DATA_PATH

WIKI_PATHS = [
    # 首选：ML4T_DATA_PATH 下的标准目录结构
    ML4T_DATA_PATH / "equities" / "market" / "us_equities" / "us_equities.parquet",
    # Docker 挂载位置（相同的嵌套结构）
    Path("/data/equities/market/us_equities/us_equities.parquet"),
    # 测试数据夹具（CI 用的子集）
    Path("/app/tests/fixtures/data/equities/market/us_equities/us_equities.parquet"),
    Path("tests/fixtures/data/equities/market/us_equities/us_equities.parquet"),
]

wiki = None
wiki_path_used = None
wiki_load_errors = []

# %% [markdown]
# <a id="wikiprices-schema-adapter"></a>
#
# ### WikiPrices 字段结构适配器
#
# 如果 WikiPrices 已标准化为 `symbol`/`timestamp` 列，此适配器可提供与库内提供器相同的 `fetch_ohlcv()` 接口。


# %%
class CanonicalWikiPricesAdapter:
    # 中文说明
    # 适配已统一字段格式的本地 Wiki Prices Parquet 文件。
    """Adapter for canonicalized local Wiki Prices parquet."""

    def __init__(self, parquet_path: Path):
        self.parquet_path = Path(parquet_path)

    def fetch_ohlcv(self, symbol: str, start: str, end: str) -> pl.DataFrame:
        start_date = datetime.strptime(start, "%Y-%m-%d").date()
        end_date = datetime.strptime(end, "%Y-%m-%d").date()
        return (
            pl.scan_parquet(self.parquet_path)
            .filter(
                (pl.col("symbol") == symbol)
                & pl.col("timestamp").is_between(start_date, end_date, closed="both")
            )
            .select(
                [
                    pl.col("timestamp").cast(pl.Datetime("us")).alias("timestamp"),
                    "open",
                    "high",
                    "low",
                    "close",
                    "volume",
                    "adj_close",
                    "adj_open",
                    "adj_high",
                    "adj_low",
                    "adj_volume",
                    "ex_dividend",
                    "split_ratio",
                ]
            )
            .sort("timestamp")
            .collect()
        )

    def list_available_symbols(self) -> list[str]:
        return (
            pl.scan_parquet(self.parquet_path)
            .select(pl.col("symbol").unique().sort())
            .collect()
            .to_series()
            .to_list()
        )

    def close(self) -> None:
        # 中文说明
        # 实现与提供器一致的生命周期接口。
        """Mirror provider lifecycle API."""
        return None


# %% [markdown]
# <a id="load-wikiprices-provider"></a>
#
# ### 加载 WikiPrices 提供器
#
# 尝试多个位置，依次在本地安装、Docker 及 CI 测试夹具中查找 WikiPrices 数据。

# %%
for wiki_path in WIKI_PATHS:
    if wiki_path.exists():
        print(f"  Found: {display_path(wiki_path)}")
        try:
            wiki = WikiPricesProvider(parquet_path=wiki_path)
            wiki_path_used = wiki_path
            break
        except Exception as e:
            # 文件存在却无法加载才是真正的错误，应当报错，不能静默跳过。
            wiki_load_errors.append((wiki_path, str(e)))
            # 显示文字：加载 `{display_path(wiki_path)}` 时出错：`{e}`
            print(f"  ERROR loading {display_path(wiki_path)}: {e}")

# 已找到文件却没有一个能够加载，说明存在缺陷，应明确失败。
if wiki is None and wiki_load_errors:
    error_msg = "WikiPrices files found but failed to load:\n"
    for path, err in wiki_load_errors:
        error_msg += f"  {path}: {err}\n"
    raise RuntimeError(error_msg)

# %%
if wiki is None:
    raise RuntimeError(
        f"WikiPrices parquet not found in any of: {[str(p) for p in WIKI_PATHS]}. "
        "Materialise it via WikiPricesProvider.download(api_key=<nasdaq>) first."
    )

# 显示文字：WikiPrices 已从以下位置加载：`{display_path(wiki_path_used)}`
print(f"WikiPrices loaded from: {display_path(wiki_path_used)}")

# 获取 AAPL 长期历史。如果本地文件用 asset/date 而非 symbol/timestamp，可能要通过适配器包装标准本地结构。
try:
    aapl_historical = wiki.fetch_ohlcv("AAPL", "1990-01-01", "2018-03-27")
except Exception as e:
    if 'unable to find column "ticker"' not in str(e):
        raise
    # 显示文字：已检测到标准字段结构；切换到 CanonicalWikiPricesAdapter。
    print("Detected canonical schema; switching to CanonicalWikiPricesAdapter.")
    wiki = CanonicalWikiPricesAdapter(wiki_path_used)
    aapl_historical = wiki.fetch_ohlcv("AAPL", "1990-01-01", "2018-03-27")

# 显示文字：AAPL 数据：`{len(aapl_historical)}` 行，`{aapl_historical['timestamp'].min()}` → `{aapl_historical['timestamp'].max()}`
print(
    f"AAPL data: {len(aapl_historical)} rows · "
    f"{aapl_historical['timestamp'].min()} → {aapl_historical['timestamp'].max()}"
)
aapl_historical.head()

# %%
# WikiPrices 包含已退市公司，这对避免幸存者偏差至关重要。
available_symbols = wiki.list_available_symbols()
# 显示文字：WikiPrices 包含 `{len(available_symbols):,}` 个代码；样例：`{available_symbols[:10]}`
print(f"WikiPrices contains {len(available_symbols):,} symbols; sample: {available_symbols[:10]}")

# %% [markdown]
# ---
#
# <a id="section-4-multi-provider-fallback-strategy"></a>
#
# ## 第 4 节：多提供器备选策略
#
# 生产系统需要能处理以下问题的可靠策略：
# 1. API 故障
# 2. 速率限制
# 3. 数据缺口
# 4. 历史覆盖范围
#
# **备选机制**按优先顺序尝试各提供器，直至有一个成功。


# %%
@dataclass
class FetchResult:
    # 中文说明
    # 一次多提供器获取尝试的结果。
    """Result of a multi-provider fetch attempt."""

    success: bool
    data: pl.DataFrame | None
    provider_used: str | None
    providers_tried: list[str]
    error_messages: dict[str, str]


# %% [markdown]
# <a id="fallback-fetch"></a>
#
# ### 依次尝试备用来源
#
# 按优先级尝试多个提供器，返回第一个成功的结果。


# %%
def fetch_with_fallback(
    symbol: str,
    start: str,
    end: str,
    providers: list,
    provider_names: list[str],
) -> FetchResult:
    # 中文说明
    # 按顺序尝试多个提供器以获取数据。
    #
    # 参数
    # ----------
    # symbol : str
    #     证券代码。
    # start, end : str
    #     日期范围（YYYY-MM-DD）。
    # providers : list
    #     要尝试的提供器实例。
    # provider_names : list[str]
    #     写入日志的名称。
    #
    # 返回值
    # -------
    # FetchResult
    #     包含数据及元数据的结果。
    """
    Fetch data trying multiple providers in order.

    Parameters
    ----------
    symbol : str
        Ticker symbol
    start, end : str
        Date range (YYYY-MM-DD)
    providers : list
        Provider instances to try
    provider_names : list[str]
        Names for logging

    Returns
    -------
    FetchResult
        Result with data and metadata
    """
    errors = {}
    tried = []

    for provider, name in zip(providers, provider_names, strict=False):
        tried.append(name)
        try:
            data = provider.fetch_ohlcv(symbol, start, end)
            if len(data) > 0:
                return FetchResult(
                    success=True,
                    data=data,
                    provider_used=name,
                    providers_tried=tried,
                    error_messages=errors,
                )
            else:
                errors[name] = "Empty result"
        except Exception as e:
            errors[name] = str(e)

    return FetchResult(
        success=False,
        data=None,
        provider_used=None,
        providers_tried=tried,
        error_messages=errors,
    )


# %%
# 优先尝试 Yahoo，失败后再使用 WikiPrices。
providers = [yahoo, wiki]
provider_names = ["Yahoo Finance", "WikiPrices"]

result = fetch_with_fallback("AAPL", "2020-01-01", "2020-12-31", providers, provider_names)
if not result.success:
    raise RuntimeError(f"All providers failed: {result.error_messages}")
# 显示文字：通过 `{result.provider_used}` 成功获取 `{len(result.data):,}` 行；尝试过的提供器：`{result.providers_tried}`
print(
    f"Success via {result.provider_used}: {len(result.data):,} rows; tried {result.providers_tried}"
)


# %% [markdown]
# ---
#
# <a id="section-5-combining-historical-and-recent-data"></a>
#
# ## 第 5 节：合并历史与近期数据
#
# 对 30 年以上的回测，我们合并：
# 1. **WikiPrices**（1962–2018 年）：包含已退市证券。
# 2. **Yahoo Finance**（2018 年至今）：提供近期数据。
#
# 两者的覆盖期各自有一部分是另一方所欠缺的，因此，要得到从 1960 年代延伸到今天的面板，必须使用双方的数据，并明确在何处衔接。


# %%
def build_complete_history(
    symbol: str,
    yahoo_provider,
    wiki_provider=None,
    start_date: str = "1990-01-01",
    end_date: str = None,
) -> pl.DataFrame:
    # 中文说明
    # 用 WikiPrices（2018 年之前）和 Yahoo Finance（2018 年起）构建完整 OHLCV 历史。
    """Build complete OHLCV history combining WikiPrices (pre-2018) and Yahoo Finance (2018+)."""
    if end_date is None:
        end_date = AS_OF_DATE

    parts = []

    # WikiPrices 截止日期
    wiki_end = "2018-03-27"

    # 第 1 段：来自 WikiPrices 的历史数据
    if wiki_provider and start_date < wiki_end:
        try:
            historical = wiki_provider.fetch_ohlcv(symbol, start_date, wiki_end)
            if len(historical) > 0:
                parts.append(historical)
                # 显示文字：WikiPrices：`{len(historical)}` 行（`{start_date}` 至 `{wiki_end}`）
                print(f"  WikiPrices: {len(historical)} rows ({start_date} to {wiki_end})")
        except Exception as e:
            print(f"  WikiPrices: {e}")

    # 第 2 段：来自 Yahoo Finance 的近期数据
    yahoo_start = "2018-03-28" if start_date < wiki_end else start_date
    try:
        recent = yahoo_provider.fetch_ohlcv(symbol, yahoo_start, end_date)
        if len(recent) > 0:
            parts.append(recent)
            # 显示文字：Yahoo Finance：`{len(recent)}` 行（`{yahoo_start}` 至 `{end_date}`）
            print(f"  Yahoo Finance: {len(recent)} rows ({yahoo_start} to {end_date})")
    except Exception as e:
        # 显示文字：Yahoo Finance 出错：`{e}`
        print(f"  Yahoo Finance: {e}")

    if not parts:
        raise ValueError(f"No data found for {symbol}")

    # 拼接前统一字段与类型。
    # 两种提供器都应有 timestamp、open、high、low、close、volume。
    standard_cols = ["timestamp", "open", "high", "low", "close", "volume"]
    standardized = []
    for df in parts:
        # 仅选择标准列，确保所有输入结构相同。
        df_std = df.select(standard_cols)
        # 统一类型：时间戳采用微秒（us）精度，数值转为 Float64。
        df_std = df_std.with_columns(
            pl.col("timestamp").cast(pl.Datetime("us")),
            pl.col("open", "high", "low", "close").cast(pl.Float64),
            pl.col("volume").cast(
                pl.Float64
            ),  # 成交量依提供器而异，可能为 Int64 或 Float64。
        )
        standardized.append(df_std)

    # 合并并去重
    combined = pl.concat(standardized).sort("timestamp").unique("timestamp")
    # 显示文字：合并后总计 `{len(combined)}` 行
    print(f"  Combined: {len(combined)} rows total")

    return combined


# %%
# 构建 AAPL 的完整历史（1990 年至今）
aapl_complete = build_complete_history("AAPL", yahoo, wiki, "1990-01-01")
# 显示文字：合并结果：`{len(aapl_complete):,}` 行，`{aapl_complete['timestamp'].min()}` → `{aapl_complete['timestamp'].max()}`
print(
    f"Combined: {len(aapl_complete):,} rows · "
    f"{aapl_complete['timestamp'].min()} → {aapl_complete['timestamp'].max()}"
)


# %% [markdown]
# ---
#
# <a id="section-6-provider-data-comparison"></a>
#
# ## 第 6 节：比较不同提供器的数据
#
# Yahoo Finance 和 WikiPrices 都提供收盘价，但它们采用不同的复权口径，覆盖日期也不相同，因此两条序列可能相差很大。本节演示如何：
#
# 1. 按日期对齐多个来源的数据。
# 2. 量化差异，包括行数和价格偏差。
# 3. 辨认系统性偏差与随机差异。
# 4. 诊断原因，如拆股、股息或时间错位。
#
# **为什么要比较**：多来源策略必须清楚供应商何时给出不同结果。小差异会在回测中累积，较大差异则可能提示数据错误。


# %%
def compare_providers_detailed(
    symbol: str,
    start: str,
    end: str,
    provider_a,
    provider_b,
    name_a: str = "Provider A",
    name_b: str = "Provider B",
) -> dict:
    # 中文说明
    # 对指定代码在两个数据提供器中的记录作详细比较。
    #
    # 返回字典，包括：
    # - summary：总体统计。
    # - aligned：逐行对齐比较的数据框。
    # - discrepancies：两个提供器存在显著差异的记录。
    """
    Detailed comparison of two data providers for a symbol.

    Returns dict with:
    - summary: high-level stats
    - aligned: row-by-row comparison DataFrame
    - discrepancies: rows where providers disagree significantly
    """
    try:
        data_a = provider_a.fetch_ohlcv(symbol, start, end)
        data_b = provider_b.fetch_ohlcv(symbol, start, end)
    except Exception as e:
        return {"error": str(e), "summary": None, "aligned": None, "discrepancies": None}

    # 将时间戳统一到日期后连接，因为不同提供器的时分秒可能不同。
    data_a = data_a.with_columns(pl.col("timestamp").dt.date().alias("timestamp"))
    data_b = data_b.with_columns(pl.col("timestamp").dt.date().alias("timestamp"))

    # 按日期作内连接，取得双方重叠的记录。
    aligned = data_a.select(["timestamp", "open", "high", "low", "close", "volume"]).join(
        data_b.select(["timestamp", "open", "high", "low", "close", "volume"]),
        on="timestamp",
        suffix="_b",
    )

    # 计算差异
    aligned = aligned.with_columns(
        [
            ((pl.col("close") - pl.col("close_b")) / pl.col("close_b") * 100).alias(
                "close_diff_pct"
            ),
            ((pl.col("volume") - pl.col("volume_b")) / pl.col("volume_b") * 100).alias(
                "volume_diff_pct"
            ),
        ]
    )

    discrepancies = aligned.filter(pl.col("close_diff_pct").abs() > DISCREPANCY_PCT)

    # 汇总统计
    summary = {
        "symbol": symbol,
        "period": f"{start} to {end}",
        f"{name_a}_rows": len(data_a),
        f"{name_b}_rows": len(data_b),
        "aligned_rows": len(aligned),
        "missing_in_a": len(data_b) - len(aligned),
        "missing_in_b": len(data_a) - len(aligned),
        "mean_close_diff_pct": aligned["close_diff_pct"].mean() if len(aligned) > 0 else None,
        "max_close_diff_pct": aligned["close_diff_pct"].abs().max() if len(aligned) > 0 else None,
        "discrepancy_days": len(discrepancies),
        "exact_matches": len(aligned.filter(pl.col("close_diff_pct").abs() < EXACT_MATCH_PCT)),
    }

    return {"summary": summary, "aligned": aligned, "discrepancies": discrepancies}


# %%
comparison_result = compare_providers_detailed(
    COMPARE_SYMBOL,
    COMPARE_START,
    COMPARE_END,
    yahoo,
    wiki,
    "Yahoo",
    "WikiPrices",
)
if comparison_result.get("error"):
    raise RuntimeError(f"Comparison failed: {comparison_result['error']}")

summary = comparison_result["summary"]
summary_df = pl.DataFrame([summary])
summary_df

# %%
disc = comparison_result["discrepancies"]
# 显示文字：两个收盘价相差超过 `{DISCREPANCY_PCT}`% 的日期数：`{len(disc):,}`，共有 `{len(comparison_result['aligned']):,}` 个重叠日期
print(
    f"Days where the two closes differ by more than {DISCREPANCY_PCT}%: "
    f"{len(disc):,} of {len(comparison_result['aligned']):,} overlapping"
)
disc.select(["timestamp", "close", "close_b", "close_diff_pct"]).head(5)


# %% [markdown]
# <a id="reading-the-comparison"></a>
#
# ### 解读比较结果
#
# 两者报的是同一交易所的行情，原始成交记录一致。真正不同的是复权基准。上方统计表明，这项差别压倒了其他因素：完全匹配的记录数为零，每个重叠交易日都相差大致相同的较大百分比。
#
# 需要认出的特征，是整整一年持续存在的同一偏移。舍入差异会很小且逐日变化；拆股日期记错会形成台阶，某日以前一致、之后不一致。比例始终相同，说明两个序列其实是同样的价格，只是回溯调整所依据的公司行为不同。这里可以追溯到具体时间：Yahoo 的复权收盘价反映了苹果 2020 年的拆股，而 WikiPrices 已于 2018 年停止更新，不可能将它计入。
#
# 因此，比较任意两家来源时首先应检查差异随时间变化的*形状*，而非平均差异。应先对齐复权基准，否则测量到的是复权差别，而非底层数据的差别。

# %% [markdown]
# ---
#
# <a id="section-7-etf-universe-performance"></a>
#
# ## 第 7 节：候选 ETF 的表现
#
# 绘制本篇开头定义的 7 只核心 ETF。它们在轮动策略中代表不同的资产类别：
#
# | 代码 | 资产类别 | 在组合中的作用 |
# |--------|-------------|-------------------|
# | SPY | 美国大盘股 | 风险偏好上升时的股票敞口 |
# | QQQ | 美国科技股 | 高贝塔成长敞口 |
# | IWM | 美国小盘股 | 周期性敞口 |
# | EFA | 海外发达市场 | 地域分散 |
# | EEM | 新兴市场 | 成长与风险资产配置 |
# | TLT | 长期美国国债 | 避险资金流入的优质资产 |
# | GLD | 黄金 | 通胀与危机对冲 |
#
# 轮动策略根据动量信号在这些 ETF 之间切换（第 7 章）。

# %%
# 计算归一化价格（起始值 = 100）
fig = go.Figure()

for symbol, df in etf_data.items():
    # 起始统一设为 100
    normalized = (df["close"] / df["close"][0]) * 100

    fig.add_trace(
        go.Scatter(
            x=df["timestamp"].to_list(),
            y=normalized.to_list(),
            name=symbol,
            mode="lines",
        )
    )
    # 七条序列超过分类调色板的可用颜色数，因此直接在线尾标注名称，避免读者在使用重复颜色的图例中反复查找。
    fig.add_annotation(
        x=df["timestamp"][-1],
        y=normalized[-1],
        text=f" {symbol}",
        showarrow=False,
        xanchor="left",
        font=dict(size=10),
    )

# 显示文字：核心 ETF 各自以首条观测为 100 重新定基
# 显示文字：日期
# 显示文字：归一化价格
fig.update_layout(
    title="Core ETFs rebased to 100 at each series' first observation",
    xaxis_title="Date",
    yaxis_title="Normalized Price",
    height=500,
    showlegend=False,
    margin=dict(r=70),
)

fig.add_hline(y=100, line_dash="dash", line_color=COLORS["neutral"], opacity=0.5)

# 显示文字：七条价格序列各以自己的首条观测为一百，图中覆盖五年。右端直接标注每条线，一百处设虚线参考。七只产品在最初数周都大幅下跌，随后共同回升，自 2022 年起逐渐分化。五只最终明显高于参考线，一只收在参考线上，另一只在窗口的大部分时间都低于参考线，最终位置最低。
show_plotly_with_alt(
    fig,
    "Seven price series rebased to a hundred at their own first observation and plotted "
    "over five years, each labelled at its right-hand end, with a dashed reference line at "
    "a hundred. All seven drop sharply in the first weeks, recover together, and separate "
    "from 2022 onward. Five finish well above the reference line, one finishes on it, and "
    "one runs below it for most of the window and ends furthest down.",
)

# %%
# 计算表现统计量
performance_stats = []

for symbol, df in etf_data.items():
    returns = df["close"].pct_change().drop_nulls()

    total_return = (df["close"][-1] / df["close"][0] - 1) * 100
    annual_return = ((1 + total_return / 100) ** (TRADING_DAYS_PER_YEAR / len(df)) - 1) * 100
    volatility = returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR) * 100
    sharpe = (annual_return - RISK_FREE_RATE) / volatility if volatility > 0 else 0

    performance_stats.append(
        {
            "symbol": symbol,
            "total_return_pct": total_return,
            "annual_return_pct": annual_return,
            "volatility_pct": volatility,
            "sharpe_ratio": sharpe,
            "trading_days": len(df),
        }
    )

performance_df = pl.DataFrame(performance_stats).sort("annual_return_pct", descending=True)
performance_df

# %% [markdown]
# ---
#
# <a id="section-8-economic-data-with-fredprovider"></a>
#
# ## 第 8 节：用 FREDProvider 获取经济数据
#
# FRED（Federal Reserve Economic Data，圣路易斯联储经济数据库）为宏观状态识别和风险管理提供超过 800,000 条经济时间序列。交易研究常用的序列包括：
#
# | 序列 | 说明 | 频率 |
# |--------|-------------|-----------|
# | VIXCLS | VIX 波动率指数 | 日度 |
# | DGS10 | 10 年期美国国债收益率 | 日度 |
# | T10Y2Y | 收益率曲线斜率 | 日度 |
# | UNRATE | 失业率 | 月度 |
# | ICSA | 首次申领失业救济人数 | 周度 |
#
# **免费申请 API 密钥**：https://fred.stlouisfed.org/docs/api/api_key.html

# %%
if not os.getenv("FRED_API_KEY"):
    raise RuntimeError(
        "FRED_API_KEY not set. Get a free key at "
        "https://fred.stlouisfed.org/docs/api/api_key.html and export it. Only this "
        "section needs it."
    )

fred = FREDProvider()
vix = fred.fetch_ohlcv(FRED_SERIES[0], FRED_START, FRED_END)
treasury_10y = fred.fetch_ohlcv(FRED_SERIES[1], FRED_START, FRED_END)
fred.close()

vix_mean = float(vix["close"].mean())
vix_max = float(vix["close"].max())
last_yield = float(treasury_10y.filter(pl.col("close").is_not_null())["close"][-1])
# 显示文字：`{FRED_SERIES[0]}`：`{len(vix):,}` 条观测，均值 `{vix_mean:.1f}`，最大值 `{vix_max:.1f}`。`{FRED_SERIES[1]}` 的最新值为 `{last_yield:.2f}`%
print(
    f"{FRED_SERIES[0]}: {len(vix):,} obs, mean {vix_mean:.1f}, max {vix_max:.1f}. "
    f"{FRED_SERIES[1]} last value {last_yield:.2f}%"
)
vix.head()

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **一种方法签名可以接入多个来源。** 相同的 `fetch_ohlcv()` 调用可以访问股票行情、历史档案和宏观数据库。把提供器作为可切换的配置，而非为每个来源专门编写一套代码，更换来源只需改一行。
#
# 2. **采集时优先尝试备用来源，同时保留来源列。** 与其缺失某日数据，先尝试下一提供器是合理的；但若不记录是哪一家返回了数据，事后就无人能审计面板。
#
# 3. **供应商比较通常首先测到复权约定的差别，而非原始行情的差异。** 上面的两份行情对每笔原始记录都一致，但所有复权收盘价都按大致相同的比例不同，因为一家纳入了某次拆股，另一家的覆盖期却在拆股以前就结束了。完全匹配数为零、平均差异很大，都不等于数据出错。
#
# 4. **读差异的形状，而非只读均值。** 舍入误差小且逐日变化；公司行为日期错位形成台阶；整个窗口维持同一比例，说明复权基准不同。三种情况需要不同修复，平均差异无法将它们区分。
#
# 5. **拼接历史必须明确接缝。** 既然旧行情源的结束日期已知，就应按该日期筛选后连接，而不依赖事后去重。上方打印的行数用于确认没有重复计入。
#
# **下一篇**：`17_complete_pipeline` 将端到端使用这组候选资产（采集 → 质量检查 → 存储 → 查询）；`18_data_management` 增加生产用的 `DataManager`/`Universe`/`HiveStorage` 层。

# %%
# 关闭各数据提供器会话
yahoo.close()
wiki.close()
# 显示文字：- 总行数：`{len(etf_universe_df):,}`
print(f"   - Total rows: {len(etf_universe_df):,}")
