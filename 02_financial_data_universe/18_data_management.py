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
# <a id="data-management-from-download-to-production-pipeline"></a>
#
# # 数据管理：从下载到生产数据流程
#
# **Docker 镜像**：`ml4t`
#
# **第 2 章：金融数据全景**
#
# 前面的笔记本讲过如何获取和验证数据。本篇演示用 ml4t-data 的生产功能大规模**管理**数据：
#
# - **DataManager**：获取、存储和更新数据的统一入口。
# - **Universe**：预定义的证券代码列表（标普 500、纳斯达克 100 等）。
# - **HiveStorage**：使用分区 Parquet 加快查询，支持增量写入。
# - **增量更新**：只获取新增数据，无须重新下载历史记录。
# - **CLI**：通过命令行接口编写工作流程脚本。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本篇后，你将能够：
# 1. 通过 `DataManager` 这一统一入口执行各类数据操作。
# 2. 用 `Universe` 类加载预定义的证券池。
# 3. 用 Hive 分区 Parquet 存储和查询数据。
# 4. 执行增量更新，检测数据缺口。
# 5. 用 `ml4t-data` 命令行工具编写工作流程脚本。
#
# <a id="why-this-matters"></a>
#
# ## 为什么要学习数据管理
#
# 教程下载一次数据就够了。交易系统还需要：
# - **每日更新**，只获取新数据（速度是全量刷新的 10 倍）。
# - **分区存储**，以便按日期范围快速查询。
# - **缺口检测**，在回测前核对数据完整性。
# - **元数据跟踪**，随时可知已有哪些数据、上一次更新是什么时候。
#
# > **ml4t-data 文档**：完整参考见[增量更新指南](https://ml4trading.io/docs/data/user-guide/incremental-updates/)和[存储指南](https://ml4trading.io/docs/data/user-guide/storage/)。
#
# **前置条件**：已安装 ml4t-data，且能联网访问 Yahoo Finance。

# %% [markdown]
# <a id="setup"></a>
#
# ## 环境设置

# %%
# 中文说明
# 数据管理：DataManager、Universe、HiveStorage 与增量更新。
"""Data Management — DataManager, Universe, HiveStorage, and incremental updates."""

import logging
import shutil
from datetime import datetime
from pathlib import Path

import plotly.graph_objects as go
import polars as pl
import structlog

# ml4t-data 每次获取或存储数据时都会生成结构化调试日志。将这些日志交由标准库 logging 处理，阈值设为 WARNING，让笔记本输出集中展示示例结果。
structlog.configure(
    wrapper_class=structlog.make_filtering_bound_logger(logging.WARNING),
)

# 导入 ml4t-data 的核心组件
from ml4t.data import DataManager
from ml4t.data.storage import HiveStorage
from ml4t.data.storage.backend import StorageConfig
from ml4t.data.universe import Universe

from utils.downloading import update_through_last_complete_bar
from utils.paths import REPO_ROOT, get_output_dir
from utils.style import COLORS, show_plotly_with_alt


def _rel(path):
    # 中文说明
    # 显示相对于仓库的路径，避免输出包含本机绝对路径。
    """Repo-relative display path (keeps absolute machine paths out of outputs)."""
    try:
        return path.relative_to(REPO_ROOT)
    except ValueError:
        return path


# 本笔记本的存储示例使用这个工作目录。先清理上一次运行留下的文件，以便完整复现演示结果。
STORAGE_DIR = get_output_dir(2, "data_management")
if STORAGE_DIR.exists():
    shutil.rmtree(STORAGE_DIR)
STORAGE_DIR.mkdir(parents=True, exist_ok=True)

# 显示文字：存储目录：`{_rel(STORAGE_DIR)}`
print(f"Storage directory: {_rel(STORAGE_DIR)}")


# %% [markdown]
# <a id="declared-parameters"></a>
#
# ### 声明参数
#
# 在持续集成（CI）运行中，通常会缩小示例证券池、缩短日期范围、减少批量获取的并行工作线程数，因此这三项单独声明，而不写死在调用处。下图将每条序列的起点统一设为 `REBASE_LEVEL`，坐标轴标签和计算公式都引用这个值。

# %% tags=["parameters"]
ETF_SYMBOLS = ["SPY", "QQQ", "IWM", "TLT", "GLD"]
DEMO_START = "2024-01-01"
DEMO_END = "2024-12-31"
DEMO_PROVIDER = "yahoo"
MAX_WORKERS = 4
STORAGE_SYMBOLS = ["AAPL", "MSFT", "GOOGL"]
DEMO_SYMBOL = STORAGE_SYMBOLS[0]  # 演示分区时使用的证券代码
STORAGE_START = "2023-01-01"
STORAGE_END = "2024-12-31"
# 下面的回读示范分区裁剪，因此只查询已存储期间内的一个时间窗口。
READBACK_START = "2024-01-01"
READBACK_END = "2024-12-31"
PIPELINE_UNIVERSE = "etf_momentum"
REBASE_LEVEL = 100.0

# %% [markdown]
# ---
#
# <a id="1-datamanager-the-unified-entry-point"></a>
#
# ## 1. DataManager：统一入口
#
# `DataManager` 将提供器选择、存储和更新整合进同一个接口。比较下面两种写法：
#
# ```python
# # Without DataManager (manual)
# provider = YahooFinanceProvider()
# df = provider.fetch_ohlcv("AAPL", "2024-01-01", "2024-12-31", "daily")
#
# # With DataManager (unified)
# dm = DataManager()
# df = dm.fetch("AAPL", "2024-01-01", "2024-12-31")
# ```
#
# <!-- ml4t-zh-fence:113ed29c0c790f25 -->
# **代码注释（中文对照）**
#
# - 第 1 行：不使用 DataManager（手动操作）
# - 第 5 行：使用 DataManager（统一接口）
# <!-- /ml4t-zh-fence -->
#
# 批量操作、与存储集成和更新数据时，这个接口的优势尤其明显。

# %% [markdown]
# <a id="fetch-single-symbol"></a>
#
# ### 获取单个证券的数据

# %%
# 不给 DataManager 配置存储，只使用数据获取功能
dm = DataManager()

# 获取单个证券的数据（股票默认使用 Yahoo Finance）
aapl = dm.fetch(DEMO_SYMBOL, DEMO_START, DEMO_END, provider=DEMO_PROVIDER)

# 显示文字：AAPL：`{aapl.shape[0]}` 行，`{aapl.shape[1]}` 列
print(f"AAPL: {aapl.shape[0]} rows, {aapl.shape[1]} columns")
# 显示文字：日期范围：`{aapl['timestamp'].min().date()}` 至 `{aapl['timestamp'].max().date()}`
print(f"Date range: {aapl['timestamp'].min().date()} to {aapl['timestamp'].max().date()}")
print(f"Columns: {aapl.columns}")
aapl.head(3)

# %% [markdown]
# <a id="batch-fetch-multiple-symbols"></a>
#
# ### 批量获取多个证券的数据
#
# `batch_load` 并行获取多个证券的数据，然后按行堆叠为一个 DataFrame。这是全书采用的标准多资产格式。

# %%
# 并行获取 5 只 ETF
etf_symbols = ETF_SYMBOLS
etf_data = dm.batch_load(
    symbols=etf_symbols,
    start=DEMO_START,
    end=DEMO_END,
    provider=DEMO_PROVIDER,
    max_workers=MAX_WORKERS,
)

# 显示文字：合并后共 `{etf_data.shape[0]:,}` 行，覆盖 `{etf_data['symbol'].n_unique()}` 个证券代码
print(f"Combined: {etf_data.shape[0]:,} rows across {etf_data['symbol'].n_unique()} symbols")

# %% [markdown]
# 行数只能说明调用返回了记录，看不出这些记录包含什么。将各序列第一个交易日的水平统一到相同基准，便于读图；按资产类别着色又比按证券代码着色更直观地展示了多资产加载器的用途。三条股票曲线基本同向，债券与黄金的走势则不同。覆盖三类资产的批量获取恰好能捕捉这种分化，单一资产加载器则无法呈现。

# %%
etf_rebased = etf_data.sort("timestamp").with_columns(
    (pl.col("close") / pl.col("close").first().over("symbol") * REBASE_LEVEL).alias("rebased")
)

etf_class = {
    "SPY": "Equities",
    "QQQ": "Equities",
    "IWM": "Equities",
    "TLT": "Long bonds",
    "GLD": "Gold",
}
class_color = {"Equities": COLORS["blue"], "Long bonds": COLORS["copper"], "Gold": COLORS["amber"]}

fig = go.Figure()
seen: set[str] = set()
for sym in etf_symbols:
    s = etf_rebased.filter(pl.col("symbol") == sym)
    cls = etf_class[sym]
    fig.add_trace(
        go.Scatter(
            x=s["timestamp"].to_list(),
            y=s["rebased"].to_list(),
            mode="lines",
            line=dict(color=class_color[cls], width=1.5),
            name=cls,
            legendgroup=cls,
            showlegend=cls not in seen,
            text=sym,
            hovertemplate="%{text}: %{y:.1f}<extra></extra>",
        )
    )
    seen.add(cls)
fig.add_hline(y=REBASE_LEVEL, line=dict(color=COLORS["neutral"], width=1, dash="dot"))
# 显示文字：批量加载的 ETF：起点统一，按资产类别着色
# 显示文字：日期
# 显示文字：重设基准的收盘价（首个交易日 = `{REBASE_LEVEL:.0f}`）
# 显示文字：资产类别
fig.update_layout(
    title="Batch-loaded ETFs, rebased and coloured by asset class",
    xaxis_title="Date",
    yaxis_title=f"Rebased close (first session = {REBASE_LEVEL:.0f})",
    height=420,
    legend_title="Asset class",
)
# 显示文字：五条曲线跨越一年，首个交易日统一到同一基准水平，按股票、长期债券和黄金分为三种颜色，点线标示起始基准。三条股票曲线一同上涨至秋季后分化，其中两条期末明显高于基准，另一条回落至基准附近。黄金曲线在秋季最高，随后回落至表现领先的股票曲线附近。债券曲线几乎全年都低于基准，期末也落后最多。
show_plotly_with_alt(
    fig,
    "Five lines over one year, rebased to a common level at the first session and coloured "
    "in three groups for equities, long bonds and gold, with a dotted reference line at "
    "the rebase level. The three equity lines rise together into the autumn and then "
    "separate, two finishing well above the reference line and one falling back toward "
    "it. The gold line runs highest through the autumn and eases back to join the "
    "equity leaders. The bond line spends almost the whole year below the reference "
    "line and ends furthest below it.",
)

# %% [markdown]
# ---
#
# <a id="2-universe-predefined-symbol-lists"></a>
#
# ## 2. Universe：预定义证券代码列表
#
# ml4t-data 自带经整理的证券池，随指数成分调整保持更新，免去在 YAML 中维护列表或在程序中硬编码证券代码的工作。

# %%
# 显示文字：可用证券池：
print("Available universes:")
for name in Universe.list_universes():
    symbols = Universe.get(name)
    print(f"  {name}: {len(symbols)} symbols")

# %%
# 直接访问一个证券池
sp500 = Universe.SP500
# 显示文字：标普 500：`{len(sp500)}` 个证券代码
print(f"\nS&P 500: {len(sp500)} symbols")
print(f"First 10: {sp500[:10]}")
print(f"Last 10:  {sp500[-10:]}")

# %% [markdown]
# 证券池可以直接传给 `batch_load`。完整名单包含整个指数的成分证券，超过本示例需要获取的范围，因此这里只取一部分。

# %%
sp500_sample = dm.batch_load(
    symbols=sp500[:5],
    start="2024-06-01",
    end="2024-12-31",
    provider=DEMO_PROVIDER,
)
# 显示文字：标普 500 样本：`{sp500_sample.shape[0]:,}` 行，`{sp500_sample['symbol'].n_unique()}` 个证券代码
print(
    f"S&P 500 sample: {sp500_sample.shape[0]:,} rows, {sp500_sample['symbol'].n_unique()} symbols"
)

# %%
# 为自己的策略自定义证券池
Universe.add_custom("etf_momentum", ["SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "GLD"])
Universe.add_custom("crypto_arb", ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT"])

# 显示文字：已注册的自定义证券池：
print("\nCustom universes registered:")
for name in ["etf_momentum", "crypto_arb"]:
    print(f"  {name}: {Universe.get(name)}")

# %% [markdown]
# ---
#
# <a id="3-hivestorage-partitioned-parquet"></a>
#
# ## 3. HiveStorage：分区 Parquet
#
# 对于需要反复查询的数据，ml4t-data 各处都以 Hive 分区 Parquet 作为存储层。HiveStorage 后端把 `equities/daily/AAPL` 这样的逻辑键编码为可安全用作文件系统目录名的字符串，并在下方按 Hive 的格式建立年和月两层分区：
#
# ```
# hive_demo/
# ├── .metadata/
# │   └── equities_daily_AAPL.json
# └── equities_daily_AAPL/
#     ├── year=2024/month=1/data.parquet
#     ├── year=2024/month=2/data.parquet
#     └── ...
# ```
#
# **相较于平铺文件的好处**：
# - **分区裁剪**：查询“最近 30 天”只需读取 1 个文件，无须扫描全部历史数据。
# - **增量写入**：追加新数据，无须重写现有分区。
# - **元数据跟踪**：可查询各证券最近的更新时间。

# %% [markdown]
# <a id="datamanager-with-storage"></a>
#
# ### 为 DataManager 配置存储

# %%
# 初始化存储
storage_config = StorageConfig(
    base_path=STORAGE_DIR / "hive_demo",
    compression="zstd",
    partition_granularity="month",
)
storage = HiveStorage(config=storage_config)

# 配置存储后端后，同一个管理器就能执行加载、更新和元数据操作。
dm_stored = DataManager(storage=storage)

# %% [markdown]
# <a id="load-and-store"></a>
#
# ### 加载并存储
#
# 调用一次 `DataManager.load()`，即可从提供器获取数据并写入 Hive 分区。存储键包含资产类别、数据频率和证券代码。

# %%
symbols = STORAGE_SYMBOLS
stored_keys = {}
for symbol in symbols:
    key = dm_stored.load(symbol, STORAGE_START, STORAGE_END, provider=DEMO_PROVIDER)
    stored_keys[symbol] = key
    # 显示文字：已存储 `{symbol}` → 键：`{key}`
    print(f"  Stored {symbol} → key: {key}")

# %% [markdown]
# <a id="query-stored-data"></a>
#
# ### 查询已存储的数据

# %% [markdown]
# `storage.list_keys()` 会遍历磁盘上的目录结构，而不依赖清单文件，因此即使元数据文件丢失或过期，也能准确报告实际保存的内容。
#
# 下面的读取操作指定了日期区间，只打开与该区间重叠的分区。从两年的归档中读出一年，大约只会访问一半的文件。

# %%
stored_symbols = sorted(storage.list_keys())
# 显示文字：存储中的证券代码：`{stored_symbols}`
print(f"Symbols in storage: {stored_symbols}")
aapl_2024 = storage.read(
    stored_keys[DEMO_SYMBOL],
    start_date=datetime.strptime(READBACK_START, "%Y-%m-%d"),
    end_date=datetime.strptime(READBACK_END, "%Y-%m-%d"),
).collect()
# 显示文字：`{DEMO_SYMBOL}`，`{READBACK_START}` 至 `{READBACK_END}`：读出 `{len(aapl_2024)}` 行。已存数据覆盖 `{STORAGE_START}` 至 `{STORAGE_END}`（已裁剪分区）
print(
    f"\n{DEMO_SYMBOL} {READBACK_START} to {READBACK_END}: "
    f"{len(aapl_2024)} rows out of {STORAGE_START} to {STORAGE_END} stored (partition-pruned)"
)
# 显示文字：日期范围：`{aapl_2024['timestamp'].min().date()}` 至 `{aapl_2024['timestamp'].max().date()}`
print(f"Date range: {aapl_2024['timestamp'].min().date()} to {aapl_2024['timestamp'].max().date()}")

# %% [markdown]
# <a id="metadata"></a>
#
# ### 元数据

# %%
for symbol in symbols:
    meta = dm_stored.get_metadata(symbol)
    if meta:
        print(f"\n{symbol}:")
        for k, v in list(meta.items())[:5]:
            print(f"  {k}: {v}")

# %% [markdown]
# <a id="inspect-partition-structure"></a>
#
# ### 检查分区结构

# %% [markdown]
# 调用方不能从外部直接指定这些目录名。存储键经过编码以满足文件系统要求，每次写入都会提交到新一代目录；即使写入失败，读者也看不到只写了一半的分区。要查询实际写入了哪些分区，应使用 `partitions()`，无需自行推测路径并列举文件。

# %%
for symbol in symbols:
    parts = storage.partitions(stored_keys[symbol])
    # 显示文字：`{symbol}`：`{len(parts)}` 个分区，合计 `{sum((p.size_bytes for p in parts)) / 1024:.1f}` KB
    print(f"{symbol}: {len(parts)} partitions, {sum(p.size_bytes for p in parts) / 1024:.1f} KB")

# 显示文字：AAPL 的分区（前 8 个）：
print("\nAAPL partitions (first 8):")
for part in storage.partitions(stored_keys[DEMO_SYMBOL])[:8]:
    print(f"  {part.label}  ({part.size_bytes / 1024:.1f} KB)")

# %% [markdown]
# 两年的数据按自然月写入，每月一个 Parquet 文件，对应前面的 `partition_granularity="month"` 设置。下图展现了这种划分的两层含义。第一，按日期区间查询只读取覆盖到的月份，因此先前启用分区裁剪的查询只访问了部分文件。第二，一个月结束后数据就不再变动，增量更新只需写入一个新文件，无须重写已有文件。
#
# 各文件大小也近乎一致：每月的交易日数相近，没有哪个分区大到左右一次读取的开销。

# %%
aapl_sizes = pl.DataFrame(
    [
        {"period": part.label, "size_kb": part.size_bytes / 1024}
        for part in storage.partitions(stored_keys[DEMO_SYMBOL])
    ]
)

fig = go.Figure(
    go.Bar(
        x=aapl_sizes["period"].to_list(),
        y=aapl_sizes["size_kb"].to_list(),
        marker_color=COLORS["blue"],
    )
)
# 显示文字：`{DEMO_SYMBOL}` 的 Hive 分区，每月一个
# 显示文字：分区（年–月）
# 显示文字：分区大小（KB）
fig.update_layout(
    title=f"{DEMO_SYMBOL} Hive partitions, one per month",
    xaxis_title="Partition (year-month)",
    yaxis_title="Partition size (KB)",
    height=420,
    showlegend=False,
)
# 显示文字：每个自然月对应一根柱，柱高表示当月 Parquet 分区的大小，单位为 KB。整个区间内各柱高度相近，只有少许变化，没有哪一个月特别突出。
show_plotly_with_alt(
    fig,
    "A bar per calendar month showing the size in kilobytes of that month's Parquet "
    "partition. The bars are of similar height across the whole span, with small "
    "variation and no month standing out.",
)

# %% [markdown]
# ---
#
# <a id="4-incremental-updates"></a>
#
# ## 4. 增量更新
#
# 核心工作流程是先下载一次历史数据，然后**每天更新**，每次只获取新增记录。

# %% [markdown]
# <a id="update-a-symbol"></a>
#
# ### 更新一个证券
#
# 增量窗口从最后一根已存储的行情柱之后开始，截止到供应商实际发布的最新一根完整行情柱。这个上界必须处理：Yahoo 为交易所当日返回一条占位记录，成交量仍在累积，开盘价、最高价、最低价和收盘价都是空值；遇到价格为空的行情柱，提供器会拒绝返回。`DataManager.update()` 一直获取到 `datetime.now()`，因此每个交易日都会请求到这条记录。`update_through_last_complete_bar` 请求相同的增量，但窗口终点通过探查确定。如果提供器拒绝该窗口，就把终点往前退一天再试。占位记录通常在收盘数小时后才补齐，有时仍然不全。窗口被拒会记为错误级别日志，因此若一条错误日志之后又打印出行数，说明回退机制已经生效。

# %%
# 获取上一根已存行情柱之后、截至最近完整交易日的所有行情柱。
for symbol in symbols:
    rows = update_through_last_complete_bar(
        dm_stored, storage, symbol, provider=DEMO_PROVIDER, lookback_days=7
    )
    # 显示文字：已更新 `{symbol}` → `{rows}` 行
    print(f"  Updated {symbol} → {rows} rows")

# 检查数据是否为最新
for symbol in symbols:
    meta = dm_stored.get_metadata(symbol)
    if meta and "last_updated" in meta:
        # 显示文字：`{symbol}` 的最近更新时间：`{meta['last_updated']}`
        print(f"  {symbol} last updated: {meta['last_updated']}")

# %% [markdown]
# <a id="understanding-update-strategies"></a>
#
# ### 理解更新策略
#
# ml4t-data 支持四种更新策略：
#
# | 策略 | 行为 | 使用场景 |
# |----------|----------|----------|
# | `INCREMENTAL` | 只获取最后一个已存时间戳之后的数据 | 每日更新（默认） |
# | `APPEND_ONLY` | 从不修改已有记录 | 需保留审计轨迹的归档 |
# | `FULL_REFRESH` | 替换该证券的全部数据 | 数据损坏后的恢复 |
# | `BACKFILL` | 填补历史数据的缺口 | 修复缺失时段 |
#
# 默认的 `INCREMENTAL` 策略适合大多数工作流程，`DataManager.update()` 会自动采用它。

# %% [markdown]
# <a id="gap-detection"></a>
#
# ### 缺口检测
#
# `exclude_weekends=True` 让检测器跳过周六和周日。未提供交易日历时，检测器能自行判断的只有这一条规律。
#
# 结果也因此取决于输入序列的结构，两种常见结构会得出相反结论。这里缓存的序列覆盖每个日历日，非交易日沿用前一日收盘价，一天也没有少，所以检测器报告没有缺口。若输入只含交易日，检测器反而会把每个休市假日都标出，因为缺少交易所日历时，休市和数据中断表现为同样的空缺。两种结果都符合检测逻辑，但单凭其中任何一个都不能证实数据覆盖完整。
#
# 回测前应核实数据完整性。IncrementalUpdater 可以检测缺失的交易日。

# %%
from ml4t.data.update_manager import GapDetector

gap_detector = GapDetector(exclude_weekends=True)

for symbol, key in stored_keys.items():
    df = storage.read(key).collect()
    gaps = gap_detector.detect_gaps(df, frequency="daily")
    if gaps:
        # 显示文字：`{symbol}`：检测到 `{len(gaps)}` 处缺口
        print(f"{symbol}: {len(gaps)} gap(s) detected")
        for gap in gaps[:3]:
            # 显示文字：`{gap['start'].date()}` 至 `{gap['end'].date()}`（`{gap['size_days']}` 天）
            print(f"  {gap['start'].date()} to {gap['end'].date()} ({gap['size_days']} days)")
    else:
        # 显示文字：`{symbol}`：未发现缺口（完整）
        print(f"{symbol}: No gaps (complete)")

# %% [markdown]
# ---
#
# <a id="5-command-line-interface"></a>
#
# ## 5. 命令行接口
#
# ml4t-data 提供命令行接口，可在脚本和 cron 定时任务中使用。常用命令如下。
#
# <a id="fetch-data"></a>
#
# ### 获取数据
# ```bash
# # Single symbol
# ml4t-data fetch AAPL --start 2024-01-01 --end 2024-12-31
#
# # Multiple symbols
# ml4t-data fetch SPY QQQ IWM TLT --provider yahoo --output data/etfs.parquet
# ```
#
# <!-- ml4t-zh-fence:b8b5c2d44820428c -->
# **代码注释（中文对照）**
#
# - 第 1 行：单个证券
# - 第 4 行：多个证券
# <!-- /ml4t-zh-fence -->
#
# <a id="update-stored-data"></a>
#
# ### 更新已存储的数据
# ```bash
# # Update a symbol (incremental — only fetches new data)
# ml4t-data update AAPL --storage-path ./data
#
# # Update all stored symbols
# ml4t-data update --all --storage-path ./data
# ```
#
# <!-- ml4t-zh-fence:06a46c01feaf8d35 -->
# **代码注释（中文对照）**
#
# - 第 1 行：更新单个证券（增量，仅获取新数据）
# - 第 4 行：更新所有已存储的证券
# <!-- /ml4t-zh-fence -->
#
# <a id="validate-data-quality"></a>
#
# ### 验证数据质量
# ```bash
# # Run OHLCV validation on stored data
# ml4t-data validate ./data/etfs.parquet
# ```
#
# <!-- ml4t-zh-fence:f9f95914d6225764 -->
# **代码注释（中文对照）**
#
# - 第 1 行：对已存储的数据执行 OHLCV 验证
# <!-- /ml4t-zh-fence -->
#
# <a id="list-available-data"></a>
#
# ### 列出可用数据
# ```bash
# # List symbols in storage
# ml4t-data list --storage-path ./data
#
# # List available providers
# ml4t-data info --providers
# ```
#
# <!-- ml4t-zh-fence:f6c60be212eac932 -->
# **代码注释（中文对照）**
#
# - 第 1 行：列出已存储的证券
# - 第 4 行：列出可用的数据提供器
# <!-- /ml4t-zh-fence -->
#
# <a id="automated-daily-updates-cron"></a>
#
# ### 自动每日更新（cron）
# ```bash
# # Daily at 6 PM EST (after US market close), Monday-Friday
# 0 18 * * 1-5 cd ~/ml4t && ml4t-data update --all --storage-path ./data >> logs/update.log 2>&1
# ```
#
# <!-- ml4t-zh-fence:ae043bce8d783b5f -->
# **代码注释（中文对照）**
#
# - 第 1 行：周一至周五，美国东部标准时间每天下午 6 点（美股收盘后）
# <!-- /ml4t-zh-fence -->

# %% [markdown]
# ---
#
# <a id="6-putting-it-together-production-data-pipeline"></a>
#
# ## 6. 整合示例：生产数据流程
#
# 将上面的内容组合起来，就得到了下面的完整工作流程。书中负责统筹下载的 `data/download_all.py` 采用的正是这一模式。


# %%
def production_pipeline(
    universe_name: str,
    start: str,
    end: str,
    storage_path: Path,
) -> pl.DataFrame:
    # 中文说明
    # 为一个证券池获取、存储和验证数据，并将其按行堆叠成一个 DataFrame。
    #
    # `data/download_all.py` 为每类资产执行的都是同一种流程，差别只在证券池和提供器。
    """Fetch, store, validate, and assemble a stacked DataFrame for a universe.

    The same pattern drives `data/download_all.py` for every asset class —
    only the universe and provider differ.
    """
    from ml4t.data.validation import OHLCVValidator

    symbols = Universe.get(universe_name)
    # 显示文字：证券池“`{universe_name}`”：`{len(symbols)}` 个证券代码
    print(f"Universe '{universe_name}': {len(symbols)} symbols")

    config = StorageConfig(base_path=storage_path, compression="zstd")
    store = HiveStorage(config=config)
    manager = DataManager(storage=store, enable_validation=True)

    stored = {}
    for symbol in symbols:
        stored[symbol] = manager.load(symbol, start, end, provider=DEMO_PROVIDER)
    # 显示文字：已获取：`{len(stored)}` 个证券代码
    print(f"Fetched: {len(stored)} symbols")

    validator = OHLCVValidator(max_return_threshold=0.5)
    issues = 0
    for symbol, key in stored.items():
        df = store.read(key).collect()
        result = validator.validate(df)
        if not result.passed:
            issues += result.error_count
            # 显示文字：`{symbol}`：`{result.error_count}` 个验证问题
            print(f"  {symbol}: {result.error_count} validation issues")
    # 显示文字：验证完成：共 `{len(stored)}` 个证券代码，发现 `{issues}` 个问题
    print(f"Validated: {issues} total issue(s) across {len(stored)} symbols")

    frames = [
        store.read(key).collect().with_columns(pl.lit(symbol).alias("symbol"))
        for symbol, key in stored.items()
    ]
    combined = pl.concat(frames)
    # 显示文字：结果：`{combined.shape[0]:,}` 行，`{combined['symbol'].n_unique()}` 个证券代码
    print(f"Result: {combined.shape[0]:,} rows, {combined['symbol'].n_unique()} symbols")
    return combined


# %%
pipeline_output = production_pipeline(
    universe_name=PIPELINE_UNIVERSE,
    start=DEMO_START,
    end=DEMO_END,
    storage_path=STORAGE_DIR / "pipeline_demo",
)

pipeline_output.head()

# %% [markdown]
# 上面的问题计数来自极端收益检查，并不表示数据损坏。验证器设置了单日涨跌幅上限。在这个覆盖一年的 ETF 面板里，每条序列涨跌幅最大的一天触发了检查。这正是该规则的设计目的：列出待核实的候选记录，至于哪些是真实的数据缺陷，还需判断。
#
# 对候选记录采取什么行动，需要等到下游获得相应背景信息后再决定。`13_data_quality_framework` 就将同类标记与同一文件中的公司行动列进行比照评分，从候选清单中识别确实存在的缺陷。

# %% [markdown]
# ---
#
# <a id="summary"></a>
#
# ## 小结
#
# | 组件 | 用途 | 主要方法 |
# |-----------|---------|------------|
# | **DataManager** | 统一入口 | `fetch()`、`batch_load()`、`load()`、`update()` |
# | **Universe** | 预定义证券列表 | `Universe.SP500`、`Universe.get("nasdaq100")` |
# | **HiveStorage** | 分区 Parquet | `read()`、`write()`、分区裁剪 |
# | **GapDetector** | 检测时间序列缺口 | `detect_gaps()`、`detect_gaps_in_storage()` |
# | **CLI** | 工作流程脚本与 cron 定时任务 | `ml4t-data fetch`、`ml4t-data update` |
#
# <a id="the-ml4t-data-workflow"></a>
#
# ### ml4t-data 的工作流程
#
# ```
# 1. Initial load:    dm.load("AAPL", "2020-01-01", "2024-12-31")
# 2. Daily update:    dm.update("AAPL", lookback_days=7)
# 3. Gap check:       gap_detector.detect_gaps(df, frequency="daily")
# 4. Batch load:      dm.batch_load_universe("sp500", start, end)
# 5. Automate:        cron + ml4t-data update --all
# ```
#
# <!-- ml4t-zh-fence:9ef43aac11f5a99c -->
# **围栏内容（中文对照）**
#
# ```text
# 1. 初次加载：       dm.load("AAPL", "2020-01-01", "2024-12-31")
# 2. 每日更新：       dm.update("AAPL", lookback_days=7)
# 3. 检查缺口：       gap_detector.detect_gaps(df, frequency="daily")
# 4. 批量加载：       dm.batch_load_universe("sp500", start, end)
# 5. 自动执行：       cron + ml4t-data update --all
# ```
# <!-- /ml4t-zh-fence -->
#
# <a id="key-takeaways"></a>
#
# ### 要点
#
# - **一个入口对接多个提供器。** `DataManager.fetch()` 屏蔽数据来源的差异，无论字节来自 Yahoo、Binance、AlgoSeek 还是本地 Hive Parquet，更换来源均无需修改用户代码。
# - **`load()` 优先读缓存，`fetch()` 优先访问提供器。** 研究和回测使用 `load()`，读取快速，支持离线且结果可复现；需要刷新缓存时才使用 `fetch()`。
# - **证券池是库中的一等对象。** `Universe.SP500` 等预定义对象将代码列表移出笔记本，交由库进行版本控制。
# - **缺口检测是单独的一步。** `GapDetector` 检查已经存储的数据，缺失的交易日会作为检测结果明确列出，避免留下无提示的空值。
# - **生产任务通过 CLI 运行。** cron 调用的 `ml4t-data update --all` 与笔记本走的是同一条执行路径。
#
# <a id="further-reading"></a>
#
# ### 延伸阅读
#
# - **增量更新**：`19_incremental_updates` 详细说明本篇的更新策略及其定时运行方式。
# - **存储格式**：`20_storage_benchmark_file` 比较 Parquet、CSV 和 HDF5；`21_storage_benchmark_database` 评测以 Postgres 为后端的候选方案。
# - **数据质量**：`13_data_quality_framework` 介绍验证与异常检测。
# - **提供器比较**：`16_provider_comparison` 演示如何从多种来源获取数据。
# - **ml4t-data 文档**：[ml4trading.io/docs/data/](https://ml4trading.io/docs/data/)
