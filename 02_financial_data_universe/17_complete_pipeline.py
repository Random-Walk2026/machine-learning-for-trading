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
# <a id="complete-data-pipeline-multi-source-acquisition-to-ml-ready-data"></a>
#
# # 完整数据流程：从多源采集到机器学习可用的数据
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
# 将本章的多提供器获取、OHLC 验证、数据来源标识和高效存储串联成两套端到端流程：股票流程拼接 WikiPrices（1990–2018 年）与 Yahoo（2018 年至今），加密资产流程读取本地 Binance 小时级永续合约面板。随后演示 `ml4t.data.DataManager` 如何以少得多的代码完成同样的工作。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
# - 构建多源股票数据流程，在每一处输入输出边界执行验证。
# - 检查 24/7 全天候市场的覆盖缺口，为加密资产加入交易时段特征。
# - 为每条记录标注来源，使多源数据可供审计。
# - 用 `ml4t.data` 自带的高层接口 `DataManager`、`Universe` 和 `HiveStorage` 取代显式流程。
#
# <a id="book-reference"></a>
#
# ## 对应书中章节
# 第 2 章 §2.3（多源拼接与生产流程）。输出供 ETF 和加密永续合约案例使用。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
# - `ML4T_DATA_PATH/equities/market/us_equities/us_equities.parquet` 下已有 WikiPrices Parquet。
# - 可通过 `data.load_crypto_perps` 加载小时级加密永续合约 Parquet。
# - 可在线访问 YahooFinance。股票流程从它获取 2018 年至今的数据，与 `16_provider_comparison` 的约定相同。
#
# <a id="note-on-universe-choice"></a>
#
# ## 投资范围的选择
# WikiPrices 覆盖美国个股（约 3,200 个代码，1962–2018 年），但**不含**指数 ETF。为让 WikiPrices 与 Yahoo 的拼接真正涉及两方数据，下面的股票流程选用三只大盘股 AAPL、MSFT、JPM；ETF 轮动案例本身则只使用 Yahoo 自 2008 年起的数据，见 `case_studies/etfs/`。

# %%
# 中文说明
# 完整数据流程：从多源采集到机器学习可用的数据。
"""Complete Data Pipeline — Multi-source acquisition to ML-ready data."""

from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import polars as pl
from ml4t.data.providers import WikiPricesProvider, YahooFinanceProvider

from data import load_crypto_perps
from utils import DATA_DIR
from utils.paths import display_path, get_output_dir
from utils.style import COLORS, show_with_alt

# %% [markdown]
# <a id="declared-parameters"></a>
#
# ### 声明参数
#
# `AS_OF_DATE` 固定每个窗口的结束日期，使输出在两次修订间保持稳定，不随现实日期推移。
#
# `WIKI_END_DATE` 是拼接接缝。WikiPrices 当日停止发布，因此它既是筛选边界，也是图中竖线的位置。三个位置需要该日期，但这里只定义一次。
#
# 两个缺口阈值反映的是市场性质而不仅是尺度差别：股票市场周末和节假日休市，永续合约市场却不停市。因此同一个缺口在一份面板上可能是正常周末，在另一份则是行情中断。

# %% tags=["parameters"]
AS_OF_DATE = "2025-01-15"
WIKI_END_DATE = "2018-03-27"  # WikiPrices 最后发布数据的日期
OVERLAP_START = "2018-03-01"  # 近期数据段从此处起取，以便两段有共同日期

EQUITY_SYMBOLS = ["AAPL", "MSFT", "JPM"]
EQUITY_START = "1990-01-01"
EQUITY_MAX_GAP_DAYS = 5  # 超过任何节假日长周末可能产生的间隔

CRYPTO_SYMBOLS = ["BTCUSDT", "ETHUSDT"]
CRYPTO_START = "2024-01-01"
CRYPTO_MAX_GAP_HOURS = 1.5  # 24/7 小时面板的时间间隔不应超过一根 K 线
FUNDING_HOURS_UTC = [0, 8, 16]
RECENT_DAYS = 30  # 第一幅加密资产图的窗口

# %%
# 显示文字：数据路径：`{display_path(DATA_DIR)}`
print(f"Data path: {display_path(DATA_DIR)}")

# %% [markdown]
# ---
#
# <a id="1-pipeline-architecture"></a>
#
# ## 1. 流程架构
#
# 生产流程由三个阶段组成：
#
# | 阶段 | 输入 | 输出 |
# |-------|--------|---------|
# | **采集** | Yahoo Finance、WikiPrices、Binance | 每个来源的原始 OHLCV |
# | **处理** | 原始 OHLCV | 已验证、标准化并标有来源的数据框 |
# | **存储** | 已标记的数据框 | 按代码和日期组织的分区 Parquet |
#
# 本篇其余部分围绕四条设计原则展开：
#
# 1. **不依赖特定提供器**：调度流程不应因某行来自何处而改变。
# 2. **在边界验证**：每个输入和输出点都检查 OHLC 约束、时间缺口阈值与重复时间戳。
# 3. **记录数据来源**：每行携带 `source` 列，便于下游排查。
# 4. **增量更新**：再次运行只获取新增内容；§5 的 `DataManager` 接口会自动处理。

# %% [markdown]
# ---
#
# <a id="2-equity-pipeline"></a>
#
# ## 2. 股票数据流程
#
# <a id="the-seam-needs-a-rescale-not-just-a-filter"></a>
#
# ### 接缝处既要筛日期，也要统一价格尺度
#
# 拼接边界有两件事需要协调。第一件是机械性的：一家提供器给没有时区的时间戳，另一家给带 UTC 时区的时间戳；直接拼接会报错，而不会静默混用两种时钟。这种拒绝是正确行为，但仍需解决。两者实际上都是 UTC 日线，所以统一到 UTC 后移除时区信息，即可用同一种时钟表示，时刻本身不移动。
#
# 两份行情都发布复权价格，可复权所依据的事件集合不同。WikiPrices 只为自身覆盖期内的拆股向前回溯调整，覆盖至 2018 年。Yahoo 则计入截至今天的全部拆股，包括之后发生的事件，例如苹果在 2020 年的一拆四。若只按接缝日期过滤再拼接，序列会出现台阶；它反映公司行为，并非价格真的变动。
#
# 修复只需一个比例，但在哪一天测量至关重要。两段都已作股息调整，因此在两家*同时有报价的同一天*，两个收盘价之比只代表复权基准的差别。若跨接缝计算，把旧段最后收盘价与新段第一个收盘价相除，就会混用不同日期，把中间真实发生的市场涨跌一并塞进因子。这会强制让接缝收益变成零，又把同样的市场变动错误地传导至调过尺度的成交量。
#
# 因此近期段从接缝之前的 `OVERLAP_START` 开始获取，单纯为了制造共同报价日期。用双方最后一个共同报价日确定因子；拼接时再从历史段移除重叠行。成交量反向调整：一拆四使股价变为四分之一、股数变为四倍，所以历史成交量要除以同一个价格调整因子。
#
# 合并步骤明确断言重叠部分非空。没有重叠就无法确定因子，若此时静默跳过缩放，看起来会与本来就无须缩放的正确拼接完全相同。
#
# <a id="requirements"></a>
#
# ### 要求
#
# - **投资范围**：AAPL、MSFT、JPM（在 WikiPrices 中均有完整覆盖；SPY 等纯 ETF 在这里仅有 Yahoo 数据）。
# - **历史区间**：1990 年至今（约 35 年）。
# - **频率**：日频。
# - **调整**：同时调整拆股与股息，采用总回报口径。


# %% [markdown]
# <a id="combine-multi-source-data"></a>
#
# ### 合并多源数据
#
# Wiki Prices 止于 2018-03-27，此后由 Yahoo Finance 接续。本函数在边界拼接两个来源，并为每一行记录出处，供下游审计。


# %%
def _naive_utc(df: pl.DataFrame, column: str = "timestamp") -> pl.DataFrame:
    # 中文说明
    # 将 `column` 统一到同一时钟：使用 UTC，再去掉时区标记。
    #
    # 没有时区的时间戳解释为已是 UTC；带时区的先转换到 UTC，再移除标记。两种情况都不改变对应时刻，处理后可直接拼接。
    """Put `column` on a single clock: UTC, with the zone dropped.

    A provider that stamps naive is read as already UTC; one that stamps UTC-aware is
    converted and then stripped. Nothing moves in either case, and the two become concatenable.
    """
    if df[column].dtype.time_zone is None:
        return df
    return df.with_columns(pl.col(column).dt.convert_time_zone("UTC").dt.replace_time_zone(None))


def _combine_pipeline_sources(
    historical: pl.DataFrame | None,
    recent: pl.DataFrame | None,
    symbol: str,
    wiki_end: str = WIKI_END_DATE,
) -> pl.DataFrame:
    # 中文说明
    # 在提供器切换边界合并 Wiki Prices 与 Yahoo Finance 数据。
    """Combine Wiki Prices and Yahoo Finance data at the provider boundary."""
    if historical is None and recent is None:
        raise ValueError(f"No data available for {symbol}")

    if historical is None:
        return _naive_utc(recent).with_columns(pl.lit("yahoo").alias("source"))

    if recent is None:
        return _naive_utc(historical).with_columns(pl.lit("wiki").alias("source"))

    historical = _naive_utc(historical)
    recent = _naive_utc(recent)

    wiki_end_dt = datetime.strptime(wiki_end, "%Y-%m-%d").date()

    # 因子取自共同日期，为什么不能跨接缝计算，见上面的说明。
    overlap = (
        historical.select(pl.col("timestamp").dt.date().alias("day"), pl.col("close"))
        .join(
            recent.select(pl.col("timestamp").dt.date().alias("day"), pl.col("close")),
            on="day",
            suffix="_recent",
        )
        .sort("day")
    )
    if not overlap.height:
        raise ValueError(
            f"{symbol}: the two legs share no date, so the adjustment factor cannot be "
            "measured. Fetch the recent leg from before the seam."
        )
    wiki_close = overlap["close"][-1]
    yahoo_close = overlap["close_recent"][-1]
    if not (wiki_close and wiki_close > 0 and yahoo_close and yahoo_close > 0):
        raise ValueError(f"{symbol}: a close of zero or null on the shared date")
    scale = yahoo_close / wiki_close

    historical = historical.filter(pl.col("timestamp").dt.date() <= wiki_end_dt)
    recent = recent.filter(pl.col("timestamp").dt.date() > wiki_end_dt)

    historical = historical.with_columns(
        [
            (pl.col("open") * scale).alias("open"),
            (pl.col("high") * scale).alias("high"),
            (pl.col("low") * scale).alias("low"),
            (pl.col("close") * scale).alias("close"),
            (pl.col("volume") / scale).alias("volume"),
        ]
    )

    historical = historical.with_columns(pl.lit("wiki").alias("source"))
    recent = recent.with_columns(pl.lit("yahoo").alias("source"))

    common_cols = list(set(historical.columns) & set(recent.columns))
    combined = pl.concat([historical.select(common_cols), recent.select(common_cols)]).sort(
        "timestamp"
    )

    return combined


# %% [markdown]
# <a id="validate-pipeline-data"></a>
#
# ### 验证流程数据
#
# 检查 OHLC 约束、零价或负价、超过五个日历日的日期缺口以及重复时间戳。


# %%
def _validate_pipeline_data(df: pl.DataFrame, symbol: str) -> dict[str, Any]:
    # 中文说明
    # 对 OHLCV 数据执行质量验证。
    """Run data quality validation checks on OHLCV data."""
    issues = []

    # OHLC 价格约束
    ohlc_valid = (
        (df["high"] >= df["low"]).all()
        and (df["high"] >= df["open"]).all()
        and (df["high"] >= df["close"]).all()
        and (df["low"] <= df["open"]).all()
        and (df["low"] <= df["close"]).all()
    )
    if not ohlc_valid:
        issues.append("OHLC invariant violations")

    # 为零或负数的价格
    if (df["close"] <= 0).any():
        issues.append("Zero or negative prices")

    # 日期缺口
    dates = df["timestamp"].sort().to_list()
    max_gap_days = max(
        (dates[i] - dates[i - 1]).days for i in range(1, len(dates)) if len(dates) > 1
    )

    if max_gap_days > EQUITY_MAX_GAP_DAYS:
        issues.append(f"Date gap of {max_gap_days} days")

    # 重复日期
    if df["timestamp"].n_unique() != len(df):
        issues.append(f"Duplicate dates: {len(df) - df['timestamp'].n_unique()}")

    return {
        "symbol": symbol,
        "n_rows": len(df),
        "date_range": (df["timestamp"].min(), df["timestamp"].max()),
        "max_gap_days": max_gap_days if len(dates) > 1 else 0,
        "issues": issues,
        "is_valid": len(issues) == 0,
    }


# %% [markdown]
# <a id="fetch-historical-data-from-wiki-prices"></a>
#
# ### 从 Wiki Prices 获取历史数据
#
# 读取 Wiki Prices Parquet 中的复权 OHLCV，自动适配磁盘文件使用的实体列名（`symbol`/`asset`/`ticker`）。


# %%
def _fetch_wiki_historical(
    wiki_path: Path, symbol: str, start_date: str, end_date: str
) -> pl.DataFrame | None:
    # 中文说明
    # 获取 Wiki Prices Parquet 的历史数据，并自动检测字段结构。
    """Fetch historical data from Wiki Prices parquet with schema auto-detection."""
    schema = set(pl.scan_parquet(wiki_path).collect_schema().names())
    start_dt = datetime.strptime(start_date, "%Y-%m-%d").date()
    end_dt = datetime.strptime(end_date, "%Y-%m-%d").date()

    # 根据磁盘文件结构确定实体列与时间列名
    if "symbol" in schema:
        entity_col, time_col = "symbol", "timestamp"
    elif "asset" in schema:
        entity_col, time_col = "asset", "timestamp"
    else:
        entity_col, time_col = "ticker", "date"

    df = (
        pl.scan_parquet(wiki_path)
        .filter(
            (pl.col(entity_col) == symbol)
            & (pl.col(time_col) >= pl.lit(start_dt))
            & (pl.col(time_col) <= pl.lit(end_dt))
        )
        .select(
            [
                pl.col(time_col).cast(pl.Datetime("us")).alias("timestamp"),
                pl.col("adj_open").alias("open"),
                pl.col("adj_high").alias("high"),
                pl.col("adj_low").alias("low"),
                pl.col("adj_close").alias("close"),
                pl.col("adj_volume").alias("volume"),
            ]
        )
        .sort("timestamp")
        .collect()
    )
    return df if len(df) > 0 else None


# %% [markdown]
# <a id="process-a-single-etf-symbol"></a>
#
# ### 处理单个 ETF 代码
#
# 让一个代码依次经过获取、合并、验证、标记四步，返回包含数据和验证报告的结果字典。


# %%
def _process_etf_symbol(
    pipeline: "ETFMomentumPipeline", symbol: str, start_date: str = EQUITY_START
) -> dict[str, Any]:
    # 中文说明
    # 让单个代码经过完整流程。
    """Process a single symbol through the complete pipeline."""
    print(f"\n{symbol}:")

    # 阶段 1：获取
    historical = pipeline.fetch_historical(symbol, start_date)
    # 将近期数据段的起点提前到足以和历史段重叠。缩放因子要在重叠区间测量，没有重叠就没有可比较的共同日期。
    recent = pipeline.fetch_recent(symbol, OVERLAP_START)

    wiki_rows = len(historical) if historical is not None else 0
    yahoo_rows = len(recent) if recent is not None else 0
    # 显示文字：已获取：Wiki `{wiki_rows:,}` 行，Yahoo `{yahoo_rows:,}` 行
    print(f"  Fetched: Wiki={wiki_rows:,}, Yahoo={yahoo_rows:,}")

    # 阶段 2：合并
    try:
        combined = pipeline.combine_sources(historical, recent, symbol)
    except ValueError as e:
        return {"symbol": symbol, "error": str(e)}

    # 阶段 3：验证
    validation = _validate_pipeline_data(combined, symbol)
    if validation["issues"]:
        for issue in validation["issues"]:
            print(f"  [WARN] {issue}")
        pipeline.stats["validation_errors"] += len(validation["issues"])
    else:
        # 显示文字：已验证 `{len(combined):,}` 行，未发现问题
        print(f"  Validated: {len(combined):,} rows, no issues")

    # 阶段 4：添加元数据
    combined = combined.with_columns(
        [pl.lit(symbol).alias("symbol"), pl.lit(datetime.now()).alias("processed_at")]
    )

    pipeline.stats["symbols_processed"] += 1
    pipeline.stats["total_rows"] += len(combined)

    return {"symbol": symbol, "data": combined, "validation": validation}


# %% [markdown]
# <a id="run-etf-pipeline"></a>
#
# ### 运行 ETF 流程
#
# 遍历投资范围内各代码，逐个获取、合并并验证，最后汇总已处理代码、总行数及发现的验证问题。


# %%
def _run_etf_pipeline(
    pipeline: "ETFMomentumPipeline", symbols: list[str] | None = None
) -> dict[str, Any]:
    # 中文说明
    # 针对所有代码运行完整 ETF 流程。
    """Run the complete ETF pipeline for all symbols."""
    symbols = symbols or pipeline.UNIVERSE
    print("=" * 60)
    # 显示文字：ETF 动量数据流程
    print("ETF Momentum Pipeline")
    print("=" * 60)
    print(f"Universe: {symbols}")

    results = {}
    for symbol in symbols:
        results[symbol] = pipeline.process_symbol(symbol)

    print("\n" + "-" * 60)
    # 显示文字：汇总：`{pipeline.stats['symbols_processed']}` 个代码，`{pipeline.stats['total_rows']:,}` 行，`{pipeline.stats['validation_errors']}` 个问题
    print(
        f"Summary: {pipeline.stats['symbols_processed']} symbols, "
        f"{pipeline.stats['total_rows']:,} rows, "
        f"{pipeline.stats['validation_errors']} issues"
    )
    return results


# %% [markdown]
# <a id="etf-momentum-pipeline"></a>
#
# ### ETF 动量数据流程
#
# 按代码统一调度多源获取（Wiki Prices 和 Yahoo Finance）、数据合并、验证及元数据标记。


# %%
class ETFMomentumPipeline:
    # 中文说明
    # 股票流程：合并 WikiPrices（1962–2018 年）与 Yahoo Finance（2018 年至今）。
    #
    # 示例使用个股，因为 WikiPrices 不收录指数 ETF。书中的 ETF 轮动案例仅采用 Yahoo 自 2008 年起的数据，见 `case_studies/etfs/`。
    """Equity pipeline: combines WikiPrices (1962-2018) with Yahoo Finance (2018-present).

    Demo universe uses individual stocks because WikiPrices does not include
    index ETFs. The book's ETF rotation case study uses Yahoo-only data from
    2008 onwards (see `case_studies/etfs/`).
    """

    UNIVERSE = EQUITY_SYMBOLS
    SEAM = WIKI_END_DATE  # 此类自行保留已声明拼接边界的引用
    END_DATE = AS_OF_DATE

    def __init__(self, wiki_path: Path | None = None, storage_path: Path | None = None):
        # 中文说明
        # 传入数据来源，初始化流程。
        """Initialize pipeline with data sources."""
        from utils import ML4T_DATA_PATH

        self.wiki_path = (
            wiki_path
            or ML4T_DATA_PATH / "equities" / "market" / "us_equities" / "us_equities.parquet"
        )
        self.storage_path = storage_path or get_output_dir(2, "etf_pipeline")
        self.yahoo_provider = YahooFinanceProvider()
        self.stats = {"symbols_processed": 0, "total_rows": 0, "validation_errors": 0}

    def fetch_historical(self, symbol: str, start_date: str) -> pl.DataFrame | None:
        # 中文说明
        # 从 Wiki Prices 获取 2018 年以前的数据。
        """Fetch data from Wiki Prices (pre-2018)."""
        if not self.wiki_path.exists():
            raise FileNotFoundError(f"Wiki Prices parquet not found at {self.wiki_path}")
        return _fetch_wiki_historical(self.wiki_path, symbol, start_date, self.SEAM)

    def fetch_recent(self, symbol: str, start_date: str) -> pl.DataFrame | None:
        # 中文说明
        # 从 Yahoo Finance 获取 2018 年至今的数据。
        """Fetch data from Yahoo Finance (2018-present)."""
        df = self.yahoo_provider.fetch_ohlcv(
            symbol=symbol, start=start_date, end=self.END_DATE, frequency="1d"
        )
        return df if len(df) > 0 else None

    def combine_sources(
        self, historical: pl.DataFrame | None, recent: pl.DataFrame | None, symbol: str
    ) -> pl.DataFrame:
        # 中文说明
        # 合并 Wiki Prices 与 Yahoo Finance 数据。
        """Combine Wiki Prices and Yahoo Finance data."""
        return _combine_pipeline_sources(historical, recent, symbol, self.SEAM)

    def process_symbol(self, symbol: str, start_date: str = EQUITY_START) -> dict[str, Any]:
        # 中文说明
        # 让单个代码经过完整流程。
        """Process a single symbol through the complete pipeline."""
        return _process_etf_symbol(self, symbol, start_date)

    def run(self, symbols: list[str] | None = None) -> dict[str, Any]:
        # 中文说明
        # 对所有代码运行完整流程。
        """Run the complete pipeline for all symbols."""
        return _run_etf_pipeline(self, symbols)


# %%
# 在示例投资范围内运行股票流程
etf_pipeline = ETFMomentumPipeline()
etf_results = etf_pipeline.run()

# %%
# 绘制拼接后的数据，每个代码一个面板
fig, axes = plt.subplots(
    1, len(etf_results), figsize=(6 * len(etf_results), 5), constrained_layout=True, squeeze=False
)
for ax, (symbol, result) in zip(axes[0], etf_results.items(), strict=True):
    df = result["data"]
    for source, color in [("wiki", COLORS["blue"]), ("yahoo", COLORS["amber"])]:
        src = df.filter(pl.col("source") == source)
        label = "Wiki Prices" if source == "wiki" else "Yahoo Finance"
        if len(src) > 0:
            ax.plot(
                src["timestamp"].to_list(),
                src["close"].to_list(),
                label=label,
                alpha=0.8,
                linewidth=1,
                color=color,
            )
    # 显示文字：数据来源切换点
    ax.axvline(
        datetime.strptime(WIKI_END_DATE, "%Y-%m-%d"),
        color=COLORS["copper"],
        linestyle="--",
        alpha=0.7,
        label="Source transition",
    )
    # 显示文字：`{symbol}` 收盘价，按数据来源着色
    ax.set_title(f"{symbol}: close, coloured by source")
    # 显示文字：日期
    ax.set_xlabel("Date")
    # 显示文字：收盘价（$）
    ax.set_ylabel("Close ($)")
    ax.legend(loc="upper left")
    ax.set_yscale("log")
# 显示文字：三个面板并排，每个代码一个，均在对数轴上绘制三十年来的日收盘价。两种颜色代表两个来源，垂直虚线标记切换点。每幅图中的两段曲线都在该线相接，没有可见台阶；整个窗口内，各条序列总体上升。
show_with_alt(
    fig,
    "Three panels side by side, one per symbol, each showing a daily close on a logarithmic "
    "axis over three decades in two colours for the two sources, with a dashed vertical line "
    "at the source transition. In every panel the two coloured segments meet at that line "
    "with no visible step, and each series rises across the window.",
)

# %% [markdown]
# ---
#
# <a id="3-case-study-2-crypto-funding-rate-pipeline"></a>
#
# ## 3. 案例 2：加密永续合约资金费率数据流程
#
# <a id="requirements"></a>
#
# ### 要求
#
# - **投资范围**：BTCUSDT、ETHUSDT（永续合约）。
# - **历史区间**：2020 年至今。
# - **频率**：小时 OHLCV。
# - **覆盖**：24/7，全天候交易，无固定开闭市。


# %% [markdown]
# <a id="validate-247-coverage"></a>
#
# ### 验证 24/7 的连续覆盖
#
# 加密市场持续运行，所以这里检查小时级缺口，而非套用股票数据中本属正常的工作日及节假日间隔。


# %%
def _validate_crypto_coverage(df: pl.DataFrame, symbol: str) -> dict[str, Any]:
    # 中文说明
    # 验证加密资产数据的 24/7 覆盖。
    """Validate 24/7 coverage for crypto data."""
    issues = []
    df = df.sort("timestamp")

    timestamps = df["timestamp"].to_list()
    expected_hours = len(timestamps) - 1 if len(timestamps) > 1 else 0
    missing_hours = 0

    for i in range(1, len(timestamps)):
        gap_hours = (timestamps[i] - timestamps[i - 1]).total_seconds() / 3600
        if gap_hours > CRYPTO_MAX_GAP_HOURS:
            missing_hours += int(gap_hours) - 1

    coverage_pct = (
        (expected_hours - missing_hours) / expected_hours * 100 if expected_hours > 0 else 0
    )

    if coverage_pct < 99.0:
        issues.append(f"Coverage {coverage_pct:.1f}% ({missing_hours} hours missing)")

    if df["timestamp"].n_unique() != len(df):
        issues.append(f"Duplicate timestamps: {len(df) - df['timestamp'].n_unique()}")

    return {
        "symbol": symbol,
        "n_rows": len(df),
        "hours_coverage": expected_hours,
        "missing_hours": missing_hours,
        "coverage_pct": coverage_pct,
        "issues": issues,
        "is_valid": len(issues) == 0,
    }


# %% [markdown]
# <a id="add-session-features"></a>
#
# ### 添加时段特征
#
# 派生一天中的小时和星期几等列，供下游分析资金费率结算窗口，以及比较周末与工作日成交量。


# %%
def _add_crypto_session_features(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 为加密资产数据添加与时间有关的特征。
    """Add time-based features for crypto data."""
    return df.with_columns(
        [
            pl.col("timestamp").dt.hour().alias("hour_utc"),
            pl.col("timestamp").dt.weekday().alias("day_of_week"),
            (pl.col("timestamp").dt.hour() // 8 * 8).alias("funding_window"),
            pl.col("timestamp").dt.date().alias("session_date"),
            (pl.col("timestamp").dt.weekday() >= 5).alias("is_weekend"),
        ]
    )


# %% [markdown]
# <a id="process-a-single-crypto-symbol"></a>
#
# ### 处理单个加密资产代码
#
# 将一个代码依次送入数据获取、覆盖验证、补充特征和标注来源等步骤，返回带数据及验证报告的结果字典。


# %%
def _process_crypto_symbol(
    pipeline: "CryptoFundingRatePipeline", symbol: str, start_date: str = "2020-01-01"
) -> dict[str, Any]:
    # 中文说明
    # 处理单个加密资产代码的整套流程。
    """Process a single crypto symbol through the pipeline."""
    print(f"\n{symbol}:")

    df = pipeline.fetch_ohlcv(symbol, start_date)
    validation = _validate_crypto_coverage(df, symbol)
    # 显示文字：行数：`{len(df):,}`，覆盖率：`{validation['coverage_pct']:.1f}`%
    print(f"  Rows: {len(df):,}, Coverage: {validation['coverage_pct']:.1f}%")

    if validation["issues"]:
        for issue in validation["issues"]:
            print(f"  [WARN] {issue}")

    df = _add_crypto_session_features(df)
    df = df.with_columns([pl.lit(symbol).alias("symbol"), pl.lit("local").alias("source")])

    pipeline.stats["symbols_processed"] += 1
    pipeline.stats["total_rows"] += len(df)
    pipeline.stats["hours_of_data"] += validation["hours_coverage"]

    return {"symbol": symbol, "data": df, "validation": validation}


# %% [markdown]
# <a id="fetch-crypto-ohlcv"></a>
#
# ### 获取加密资产 OHLCV
#
# 在预加载的加密资产小时数据框中，按指定代码及请求的起始日期进行筛选。


# %%
def _fetch_crypto_ohlcv(crypto_data: pl.DataFrame, symbol: str, start_date: str) -> pl.DataFrame:
    # 中文说明
    # 从 `start_date` 起，筛选小时面板中的指定代码。
    """Filter the hourly crypto panel for one symbol from `start_date`."""
    start_dt = datetime.strptime(start_date, "%Y-%m-%d")
    df = crypto_data.filter(
        (pl.col("symbol") == symbol) & (pl.col("timestamp").dt.date() >= start_dt.date())
    ).drop("symbol")
    if df.is_empty():
        raise RuntimeError(f"No crypto data for {symbol} from {start_date}")
    return df


# %% [markdown]
# <a id="run-crypto-pipeline"></a>
#
# ### 运行加密资产流程
#
# 遍历全部加密资产代码，逐一获取、验证、补充特征，最后打印汇总。


# %%
def _run_crypto_pipeline(
    pipeline: "CryptoFundingRatePipeline",
    symbols: list[str] | None = None,
    start_date: str = "2023-01-01",
) -> dict:
    # 中文说明
    # 对所有代码运行完整的加密资产流程。
    """Run the complete crypto pipeline for all symbols."""
    symbols = symbols or pipeline.UNIVERSE
    print("=" * 60)
    # 显示文字：加密永续合约资金费率数据流程
    print("Crypto Funding Rate Pipeline")
    print("=" * 60)
    print(f"Universe: {symbols}")

    results = {}
    for symbol in symbols:
        results[symbol] = pipeline.process_symbol(symbol, start_date)

    print("\n" + "-" * 60)
    # 显示文字：汇总：`{pipeline.stats['symbols_processed']}` 个代码，`{pipeline.stats['total_rows']:,}` 行
    print(
        f"Summary: {pipeline.stats['symbols_processed']} symbols, "
        f"{pipeline.stats['total_rows']:,} rows"
    )
    return results


# %% [markdown]
# <a id="crypto-funding-rate-pipeline"></a>
#
# ### 加密永续合约资金费率数据流程
#
# 统一调度本地 Parquet 中加密永续合约小时数据的获取、验证和特征补充。


# %%
class CryptoFundingRatePipeline:
    # 中文说明
    # 加密永续合约资金费率策略所用数据流程。
    #
    # 读取预先下载并保存在本地的小时级加密资产数据。
    """
    Data pipeline for Crypto Funding Rate strategy.

    Uses pre-downloaded hourly crypto data from local storage.
    """

    UNIVERSE = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT"]
    END_DATE = AS_OF_DATE

    def __init__(self, storage_path: Path | None = None):
        # 中文说明
        # 初始化流程。
        """Initialize pipeline."""
        self.storage_path = storage_path or get_output_dir(2, "crypto_pipeline")
        self.crypto_data = load_crypto_perps(frequency="1h")
        # 显示文字：已加载 `{len(self.crypto_data):,}` 条加密资产记录
        print(f"Loaded {len(self.crypto_data):,} crypto records")
        self.stats = {"symbols_processed": 0, "total_rows": 0, "hours_of_data": 0}

    def fetch_ohlcv(self, symbol: str, start_date: str) -> pl.DataFrame | None:
        # 中文说明
        # 从本地 Parquet 获取 OHLCV。
        """Fetch OHLCV data from local parquet."""
        return _fetch_crypto_ohlcv(self.crypto_data, symbol, start_date)

    def process_symbol(self, symbol: str, start_date: str = "2020-01-01") -> dict[str, Any]:
        # 中文说明
        # 处理单个加密资产代码。
        """Process a single crypto symbol."""
        return _process_crypto_symbol(self, symbol, start_date)

    def run(self, symbols: list[str] | None = None, start_date: str = "2023-01-01") -> dict:
        # 中文说明
        # 运行完整流程。
        """Run the complete pipeline."""
        return _run_crypto_pipeline(self, symbols, start_date)


# %%
# 运行加密资产流程
crypto_pipeline = CryptoFundingRatePipeline()
crypto_results = crypto_pipeline.run(symbols=CRYPTO_SYMBOLS, start_date=CRYPTO_START)

# %%
# 观察加密数据特征：价格序列，以及按小时和星期几划分的成交量
btc_data = crypto_results["BTCUSDT"]["data"]
fig, axes = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)

# 面板 1：最近 30 天的收盘价
recent_data = btc_data.tail(24 * RECENT_DAYS)
axes[0].plot(
    recent_data["timestamp"].to_list(),
    recent_data["close"].to_list(),
    linewidth=0.8,
    alpha=0.8,
    color=COLORS["blue"],
)
# 显示文字：收盘价（$）
axes[0].set_ylabel("Close ($)")
# 显示文字：`{CRYPTO_SYMBOLS[0]}`：最近 `{RECENT_DAYS}` 天
axes[0].set_title(f"{CRYPTO_SYMBOLS[0]}: last {RECENT_DAYS} days")
axes[0].tick_params(axis="x", rotation=45)

# 面板 2：每小时平均成交量，突出资金费率结算时段
hourly_volume = (
    btc_data.group_by("hour_utc").agg(pl.col("volume").mean().alias("avg_volume")).sort("hour_utc")
)
axes[1].bar(
    hourly_volume["hour_utc"].to_list(),
    hourly_volume["avg_volume"].to_list(),
    color=COLORS["blue"],
    alpha=0.7,
)
for funding_hour in FUNDING_HOURS_UTC:
    axes[1].axvline(funding_hour, color=COLORS["copper"], linestyle="--", alpha=0.7)
# 显示文字：平均成交量
axes[1].set_ylabel("Average volume")
# 显示文字：小时（UTC）
axes[1].set_xlabel("Hour (UTC)")
# 显示文字：逐小时平均成交量，标注资金费率结算时刻
axes[1].set_title("Average volume by hour, funding hours marked")

# 面板 3：按星期几计算平均成交量，周末以红色显示
daily_volume = (
    btc_data.group_by("day_of_week")
    .agg(pl.col("volume").mean().alias("avg_volume"))
    .sort("day_of_week")
)
days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
colors = [COLORS["blue"]] * 5 + [COLORS["copper"]] * 2
axes[2].bar(range(7), daily_volume["avg_volume"].to_list(), color=colors, alpha=0.7)
axes[2].set_xticks(range(7))
axes[2].set_xticklabels(days)
axes[2].set_ylabel("Average volume")
# 显示文字：按星期几计算的平均成交量
axes[2].set_title("Average volume by weekday")

# 显示文字：三幅图。左图是最近一个月的小时价格线。中图按一天中的小时画平均成交量，每个小时一根柱，三条垂直虚线标出资金费率结算时点；成交量随时段变化，但虚线处没有明显峰值。右图按星期几画柱，工作日和周末分两种颜色，周末两根柱均低于五个工作日的柱。
show_with_alt(
    fig,
    "Three panels. The left is an hourly price line over the most recent month. The middle "
    "is a bar per hour of the day showing average volume, with dashed vertical lines at the "
    "three funding hours; the bars vary across the day without an obvious peak at those "
    "lines. The right is a bar per weekday in two colours for weekdays and weekend, with "
    "the two weekend bars shorter than the five weekday bars.",
)

# %% [markdown]
# ---
#
# <a id="4-storage-best-practices"></a>
#
# ## 4. 存储实践
#
# <a id="partitioned-parquet-storage"></a>
#
# ### 用 Parquet 分区存储
#
# 大数据集可按时间和代码分区：
#
# ```
# output/
# └── etf_momentum/
#     ├── year=2024/
#     │   ├── SPY.parquet
#     │   ├── QQQ.parquet
#     │   └── TLT.parquet
#     └── year=2023/
#         └── ...
# ```
#
# **好处**：
# - **分区裁剪**：仅读取所需日期范围。
# - **增量写入**：增加新数据，无须重写旧数据。
# - **并行读取**：可并发处理多个分区。

# %%
# 保存流程输出（示例）
# 显示文字：存储示例：
print("Storage Example:")
# 显示文字：ETF 输出：`{display_path(etf_pipeline.storage_path)}`
print(f"  ETF output: {display_path(etf_pipeline.storage_path)}")
# 显示文字：加密资产输出：`{display_path(crypto_pipeline.storage_path)}`
print(f"  Crypto output: {display_path(crypto_pipeline.storage_path)}")

# %% [markdown]
# ---
#
# <a id="5-simplifying-with-datamanager"></a>
#
# ## 5. 用 DataManager 简化流程
#
# 以上流程显式展示了每一步。在实际工作中，ml4t-data 的 `DataManager` 和 `Universe` 类可以承担大部分重复的样板代码。下面用高层 API 实现前面的 ETF 流程。

# %%
from ml4t.data import DataManager
from ml4t.data.storage import HiveStorage
from ml4t.data.storage.backend import StorageConfig
from ml4t.data.universe import Universe
from ml4t.data.update_manager import GapDetector
from ml4t.data.validation import OHLCVValidator

# 用一行定义投资范围，替代硬编码的代码清单
Universe.add_custom("etf_momentum", ["SPY", "QQQ", "IWM", "TLT", "GLD"])
print(f"Universe: {Universe.get('etf_momentum')}")

# 带存储的 DataManager：一步完成获取、存储和验证
dm_config = StorageConfig(base_path=get_output_dir(2, "dm_pipeline"), compression="zstd")
dm_storage = HiveStorage(config=dm_config)
dm = DataManager(storage=dm_storage, enable_validation=True)

# 获取并存储所有标的的行情数据
for symbol in Universe.get("etf_momentum"):
    key = dm.load(symbol, "2024-01-01", AS_OF_DATE, provider="yahoo")
    meta = dm.get_metadata(symbol)
    rows = meta.get("row_count", "?") if meta else "?"
    print(f"  {symbol}: {rows} rows → {key}")

# %%
# 执行验证与缺口检查，与前面手动实现的 validate_data() 比较
validator = OHLCVValidator(max_return_threshold=0.5)
gap_detector = GapDetector(exclude_weekends=True)

for symbol in Universe.get("etf_momentum"):
    key = f"equities/daily/{symbol}"
    if dm_storage.exists(key):
        df = dm_storage.read(key).collect()

        result = validator.validate(df)
        gaps = gap_detector.detect_gaps(df, frequency="daily")

        status = "OK" if result.passed else f"{result.error_count} issues"
        gap_status = f"{len(gaps)} gaps" if gaps else "complete"
        print(f"  {symbol}: {len(df)} rows, {status}, {gap_status}")

# %% [markdown]
# DataManager 版本仅用几行，就替换了约 100 行手动实例化提供器、合并数据和验证的代码。底层所用的提供器与检查逻辑相同；完整演示见 `17_data_management` 和 `18_incremental_updates`。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **行情拼接的关键在于对齐两个来源的复权基准。** 如果只按交接日期截取两段行情再拼接，只要旧行情源停止更新后发生过公司行为，价格序列就会在拼接处出现跳变，因为旧行情源无法针对后来的事件回溯复权。两段行情都已做过股息复权，因此只需在两者最后一个共同报价日，用新来源的收盘价除以旧来源的收盘价，即可得到调整因子。将历史价格乘以该因子就能消除基准差异，历史成交量则乘以该因子的倒数。
#
# 2. **为每一行标注数据来源。** 有了 `source` 列，就能在上图中看出行情源的切换位置，也能排查不同提供商之间的数据差异，并在需要时回退数据迁移。这只需增加一列。
#
# 3. **验证器必须与数据频率相匹配。** 股票市场会休市，因此股票流程只将超过五个自然日的间隔标为异常。加密资产永续合约全天候交易，小时行情中只要缺少一根 K 线，就会触发缺口检测。把加密资产的阈值用于股票数据，会把正常休市误报为故障。反过来，把股票的阈值用于这组加密资产数据，又会漏掉每一次数据中断。
#
# 4. **本例中，股票验证器标出的缺口都源于休市，但验证器本身无法判明原因。** 各只股票被标记的缺口都对应 2001 年 9 月的同一次休市。缺口反映的是当时的市场情况，行情源本身并无故障。缺口检测器能定位数据不连续之处，要判断原因，还得查交易日历。
#
# 5. **流程定型后，就转用 `DataManager`。** 上面显式编写的类展示了高层 API 所做的工作。第 5 节用该 API 完成了同样的工作，生产环境可采用这种更简短的实现。
#
# **下一篇**：`18_data_management` 深入介绍 `DataManager`、`Universe` 和 `HiveStorage` 的 API。`19_incremental_updates` 展示如何结合缺口检测与更新策略，降低每日刷新数据的成本。
