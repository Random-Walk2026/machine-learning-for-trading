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
# <a id="incremental-updates-keeping-market-data-fresh"></a>
#
# # 增量更新：及时维护行情数据
#
# **Docker 镜像**：`ml4t`
#
# **目的**：走完一次数据更新的生命周期：初次加载、按日拉取增量、检测缺口，再用一个小型面板查看数据健康状态。这样就能从头到尾看清 `data/download_all.py --update` 实际运行的流程。
#
# **学习目标**：
# 1. 比较全量刷新与增量更新的成本。
# 2. 用 `DataManager.update(..., fill_gaps=False)` 每天拉取增量，并理解为什么默认的 `fill_gaps=True` 不适合 OHLCV 行情数据。
# 3. 用 `GapDetector(exclude_weekends=True)` 检查数据完整性。
# 4. 绘制由 3 幅图组成的健康面板，查看数据量、更新时效和问题数。
#
# **对应书中内容**：§2.4（存储数据）。本笔记本从日常运维角度补充第 20 和 21 本笔记本的存储基准测试。
#
# **前置条件**：已安装 ml4t-data，且能联网访问 Yahoo Finance。
#
# **为什么要做增量更新？** 全量刷新每次都要重新获取某个标的自有记录以来的每一行，增量更新只拉取上次更新后新增的交易时段。如果标的池有几百个品种、历史长达十年，每天全量刷新涉及数百万行，增量更新却只有几百行。第 1 节会在示例标的池上实际计算这个差距。

# %% [markdown]
# <a id="setup"></a>
#
# ## 准备环境

# %%
# 中文说明
# 增量更新——每天只拉取新增数据，让行情保持最新。
"""Incremental Updates — Keeping market data fresh with daily delta fetches."""

import logging
import shutil
from datetime import datetime

import matplotlib.pyplot as plt
import polars as pl
import structlog

# 调低 ml4t-data 结构化日志的输出量，便于读者专注于演示结果。
structlog.configure(
    wrapper_class=structlog.make_filtering_bound_logger(logging.WARNING),
)

from ml4t.data import DataManager
from ml4t.data.storage import HiveStorage
from ml4t.data.storage.backend import StorageConfig
from ml4t.data.update_manager import GapDetector
from ml4t.data.validation import OHLCVValidator

from utils.downloading import update_through_last_complete_bar
from utils.paths import display_path, get_output_dir
from utils.style import COLORS, show_with_alt

# 为本笔记本的演示准备存储空间。清理此前运行生成的演示产物，使“初次加载＋增量更新”流程可以复现。
DEMO_DIR = get_output_dir(2, "incremental_updates")
if DEMO_DIR.exists():
    shutil.rmtree(DEMO_DIR)
DEMO_DIR.mkdir(parents=True, exist_ok=True)

# 显示文字：演示数据目录：`{display_path(DEMO_DIR)}`
print(f"Demo storage: {display_path(DEMO_DIR)}")


# %% [markdown]
# <a id="declared-parameters"></a>
#
# ### 事先声明的参数
#
# 这里的判断主要取决于两条时效阈值。日度股票行情若超过一个周末仍未更新，说明数据已经滞后；若超过一周毫无变化，就意味着数据源出现故障。面板会画出这两条界线，并根据它们决定显示颜色。

# %% tags=["parameters"]
DEMO_SYMBOLS = ["AAPL", "MSFT", "GOOGL"]
FULL_HISTORY_START = "2023-01-01"
FULL_HISTORY_END = "2024-12-31"
DEMO_PROVIDER = "yahoo"
UPDATE_LOOKBACK_DAYS = 7

FRESH_DAYS = 3  # 落后不超过此天数，仍视为及时
STALE_DAYS = 7  # 超过此天数，说明数据源的问题已超出一般延迟
MAX_RETURN_THRESHOLD = 0.5  # 验证器判定收益率极值的阈值
STORAGE_COMPRESSION = "zstd"

# %% [markdown]
# ---
#
# <a id="1-full-refresh-vs-incremental-update"></a>
#
# ## 1. 全量刷新与增量更新
#
# 通过一个具体例子比较两种方式。

# %% [markdown]
# <a id="step-1-initial-load-full-history"></a>
#
# ### 第 1 步：初次加载完整历史

# %%
config = StorageConfig(base_path=DEMO_DIR / "updates_demo", compression=STORAGE_COMPRESSION)
storage = HiveStorage(config=config)
dm = DataManager(storage=storage)

symbols = DEMO_SYMBOLS

# 显示文字：=== 初次加载（完整历史） ===
print("=== Initial Load (Full History) ===")
for symbol in symbols:
    dm.load(symbol, FULL_HISTORY_START, FULL_HISTORY_END, provider=DEMO_PROVIDER)
    meta = dm.get_metadata(symbol)
    # 显示文字：`{symbol}`：已存储 `{meta['row_count']}` 行
    print(f"  {symbol}: stored ({meta['row_count']} rows)")

# %% [markdown]
# <a id="step-2-incremental-update-only-new-data"></a>
#
# ### 第 2 步：增量更新（只补充新数据）
#
# 更新程序先读取存储中最后一个时间戳，然后重新获取一小段重叠窗口（`UPDATE_LOOKBACK_DAYS`），让供应商修订后的行情柱替换已存版本，并把其后新增的记录合并进来。
#
# **窗口在哪里结束，比从哪里开始更要紧。** 在交易所当前日期上，Yahoo 可能返回一行仍在累积成交量、却缺少开盘价、最高价、最低价和收盘价的记录。没有价格，就还不是一根有效的行情柱。数据提供程序会明确报错：
#
# ```
# DataValidationError: yahoo: Column 'open' contains 1 null values
# ```
#
# 这条错误提示的意思是：Yahoo 数据的开盘价列包含 1 个空值。
#
# `DataManager.update()` 默认拉取到 `datetime.now()`，所以在每个交易日都可能请求到这个未完成的记录并触发异常。`update_through_last_complete_bar` 同样拉取增量，但通过实际向供应商请求来**找到**窗口终点。它先从交易所当前日期的前一天开始，按交易所当地时间判断日期，而非 UTC，因为纽约时间 22:00 时，UTC 已经到了次日。如果供应商拒绝这个窗口，就把终点逐日向前回退。
#
# 单靠日期计算，做不到这种回退判断。占位记录通常在收盘后几小时补全，有时却会拖得更久。例如，2026-09-03 的 AAPL 日线在八个半小时后仍为 `NaN, NaN, NaN, NaN, 37197362`，而只把同一请求的终点改为 2026-09-02，每一列就都完整。从日历上看，这两个日期没有区别，因此必须实际查询供应商。
#
# 当窗口被拒绝时，ml4t-data 会记录一条错误级别日志。如果下方出现 `Failed to fetch AAPL: yahoo: Column 'open' contains 1 null values`，下一行却正常显示行数，就说明回退机制起了作用。首次请求包含了供应商尚未发布的完整行情柱，缩短窗口后的第二次请求成功了。
#
# 直接调用 `update()` 还需要注意另一个问题：其默认参数为 `fill_gaps=True`，所用的缺口检测器不认识交易日历，会把每个周末和美国休市日都视为缺少记录的交易日，并以前值向前填充，导致每个标的凭空多出数百根行情柱。处理 OHLCV 时，应保留非交易日本来就没有记录的事实，再用了解交易日历的完整性检查核实数据。第 3 节将用 `GapDetector` 示范基本检查，并说明它的日历限制。

# %%
# 显示文字：=== 增量更新 ===
print("=== Incremental Update ===")
for symbol in symbols:
    rows = update_through_last_complete_bar(
        dm, storage, symbol, provider=DEMO_PROVIDER, lookback_days=UPDATE_LOOKBACK_DAYS
    )
    # 显示文字：`{symbol}`：更新完成，共 `{rows}` 行
    print(f"  {symbol}: updated ({rows} rows)")

# %% [markdown]
# 每个标的一开始都有 502 行（从 2023-01 至 2024-12）。更新会拉取 7 天的重叠窗口，以及此后直至最后一根完整行情柱的所有交易时段，再合并记录。最终行数应恰好等于原有的 502 行加上新增交易日数。既没有为周末或休市日伪造行情，也没有纳入尚在进行的交易时段中未成形的行情柱。

# %% [markdown]
# ---
#
# <a id="2-update-strategies"></a>
#
# ## 2. 更新策略
#
# ml4t-data 为不同情形提供四种策略：

# %%
pl.DataFrame(
    {
        "strategy": ["INCREMENTAL", "APPEND_ONLY", "FULL_REFRESH", "BACKFILL"],
        "behavior": [
            "Fetch data after last stored timestamp",
            "Add new rows; never modify existing",
            "Re-download and replace all data",
            "Fetch missing periods inside existing range",
        ],
        "use_case": [
            "Daily updates (default, fastest)",
            "Audit-safe archives",
            "Recovery after corruption",
            "Patch holes in historical data",
        ],
    }
)

# %% [markdown]
# `IncrementalUpdater` 类能够对这些策略作更细致的控制。对大多数用途，调用采用 `INCREMENTAL` 策略的 `DataManager.update()` 已经足够。

# %% [markdown]
# ---
#
# <a id="3-gap-detection"></a>
#
# ## 3. 检测数据缺口
#
# 回测之前应先确认数据完整。下载失败、供应商中断服务，或对休市日的处理方式，都可能造成缺口。

# %%
gap_detector = GapDetector(exclude_weekends=True)

# 显示文字：=== 检测缺口 ===
print("=== Gap Detection ===")
for symbol in symbols:
    key = f"equities/daily/{symbol}"
    df = storage.read(key).collect()
    gaps = gap_detector.detect_gaps(df, frequency="daily")
    if gaps:
        # 显示文字：`{symbol}`：发现 `{len(gaps)}` 处缺口
        print(f"{symbol}: {len(gaps)} gap(s) found")
        for gap in gaps[:5]:
            print(f"  {gap['start'].date()} -> {gap['end'].date()} ({gap['size_days']} days)")
        if len(gaps) > 5:
            # 显示文字：……另有 `{len(gaps) - 5}` 处
            print(f"  ... and {len(gaps) - 5} more")
    else:
        # 显示文字：`{symbol}`：数据完整，未发现缺口
        print(f"{symbol}: complete (no gaps)")

# %% [markdown]
# `exclude_weekends=True` 会排除周六和周日。由于该检测器没有交易所日历，美国市场的休市日（例如马丁·路德·金纪念日、耶稣受难日、感恩节）仍可能被报为一天的缺口。这种检查可用于日常更新监控；若要把结果用于回测面板，还应对照实际交易日历另做完整性检查。

# %% [markdown]
# ---
#
# <a id="4-data-health-dashboard"></a>
#
# ## 4. 数据健康面板
#
# 在生产环境中，需要监控整个标的池的数据状态。


# %%
def data_health_report(storage: HiveStorage, symbols: list[str]) -> pl.DataFrame:
    # 中文说明
    # 逐标的统计更新时效、缺口数和验证问题数。
    """Per-symbol freshness, gap count, and validation issue count."""
    validator = OHLCVValidator(max_return_threshold=MAX_RETURN_THRESHOLD)
    detector = GapDetector(exclude_weekends=True)
    now = datetime.now()
    rows = []
    for symbol in symbols:
        df = storage.read(f"equities/daily/{symbol}").collect()
        last_date = df["timestamp"].max().replace(tzinfo=None)
        days_stale = (now - last_date).days
        gaps = detector.detect_gaps(df, frequency="daily")
        result = validator.validate(df)
        rows.append(
            {
                "symbol": symbol,
                "status": "stale" if days_stale > STALE_DAYS else "fresh",
                "rows": len(df),
                "last_date": last_date.date(),
                "days_stale": days_stale,
                "gaps": len(gaps),
                "issues": result.error_count if not result.passed else 0,
            }
        )
    return pl.DataFrame(rows)


# %%
report = data_health_report(storage, symbols)
report

# %%
fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)

axes[0].barh(report["symbol"].to_list(), report["rows"].to_list(), color=COLORS["blue"])
axes[0].set_xlabel("Rows")
# 显示文字：已保存的行数
axes[0].set_title("Rows stored")

stale_days = report["days_stale"].to_list()
freshness_color = [
    COLORS["positive"]
    if d <= FRESH_DAYS
    else COLORS["amber"]
    if d <= STALE_DAYS
    else COLORS["negative"]
    for d in stale_days
]
# 宽度为零的条形在图中看不见。如果所有标的数据都已及时更新，这幅图就会看起来一片空白。下方的标记使读者仍然能看到零值所在的位置。
axes[1].barh(report["symbol"].to_list(), stale_days, color=freshness_color)
zero_mask = [i for i, d in enumerate(stale_days) if d == 0]
if zero_mask:
    # 显示文字：已是最新（0 天）
    axes[1].scatter(
        [0] * len(zero_mask),
        [report["symbol"].to_list()[i] for i in zero_mask],
        color=[freshness_color[i] for i in zero_mask],
        s=80,
        marker="o",
        zorder=3,
        label="Fresh (0 days)",
    )
axes[1].axvline(
    FRESH_DAYS, color=COLORS["positive"], linestyle="--", alpha=0.6, label=f"{FRESH_DAYS} days"
)
axes[1].axvline(
    STALE_DAYS, color=COLORS["amber"], linestyle="--", alpha=0.6, label=f"{STALE_DAYS} days"
)
axes[1].set_xlim(left=-0.5)
# 显示文字：距更新经过的天数
axes[1].set_xlabel("Days Since Update")
# 显示文字：距上次更新的天数
axes[1].set_title("Days since last update")
axes[1].legend(fontsize=8, loc="lower right")

gaps = report["gaps"].to_list()
issues = report["issues"].to_list()
axes[2].barh(report["symbol"].to_list(), gaps, color=COLORS["negative"], label="Gaps")
# 显示文字：验证
axes[2].barh(
    report["symbol"].to_list(), issues, left=gaps, color=COLORS["amber"], label="Validation"
)
axes[2].set_xlabel("Count")
# 显示文字：数据缺口与验证标记
axes[2].set_title("Gaps and validation flags")
axes[2].legend(fontsize=8, loc="lower right")

# 显示文字：各标的的存储健康状况
fig.suptitle("Per-symbol storage health")
# 显示文字：三幅水平条形图共用一条标的轴。左图展示各标的已存的行数，横条长度大致相同。中图以两条虚线表示时效阈值，显示距离上次更新的天数；对于完全及时的标的，在零处画一个彩色标记。右图以堆叠方式展示每个标的的缺口数与验证标记数。
show_with_alt(
    fig,
    "Three horizontal-bar panels sharing a symbol axis. The left shows rows stored per "
    "symbol, with bars of near-equal length. The middle shows days since the last update "
    "against two dashed threshold lines, with a coloured marker at zero for each symbol "
    "that is fully up to date. The right stacks gap counts and validation flags per "
    "symbol.",
)

# %% [markdown]
# ---
#
# <a id="5-the-books-update-workflow"></a>
#
# ## 5. 本书采用的数据更新流程
#
# 本书的 `data/download_all.py` 脚本将同一更新模式用于所有资产类别。使用 `--update` 即可把数据集延伸到当前日期：
#
# ```bash
# # Initial download (run once)
# python data/download_all.py
#
# # Update to present (run daily/weekly)
# python data/download_all.py --update
# ```
#
# <!-- ml4t-zh-fence:64905d65b1bb622d -->
# **代码注释（中文对照）**
#
# - 第 1 行：初次下载（只运行一次）
# - 第 4 行：更新到当前日期（每日或每周运行）
# <!-- /ml4t-zh-fence -->
#
# 在内部，`download_all.py` 使用以下调用：
#
# - `ETFDataManager.from_config("data/etfs/config.yaml")` → `manager.update()`
# - `CryptoDataManager.from_config("data/crypto/config.yaml")` → `manager.update()`
# - `MacroDataManager.from_config("data/macro/config.yaml")` → `manager.download_treasury_yields()`
# - `FuturesDataManager.from_config("data/futures/config.yaml")` → `manager.download_all()`
#
# 每个管理器都从自己的 YAML 配置中读取标的、日期范围和供应商设置，然后只更新新增部分。
#
# <a id="config-driven-downloads"></a>
#
# ### 配置驱动的下载
#
# ETF 的配置位于 `data/etfs/config.yaml`，其中定义了：
#
# ```yaml
# etfs:
#   provider: yahoo
#   start: '2006-01-01'
#   end: '2025-12-31'
#   frequency: daily
#   tickers:
#     us_equity_broad:
#       symbols: [SPY, QQQ, IWM, ...]
#     us_sectors:
#       symbols: [XLB, XLC, XLE, ...]
#     # ... 9 categories, 100 ETFs total
# ```
#
# 配置示例末行的注释说明，完整清单共 9 个类别、100 只 ETF。
#
# 在 2026 年及以后运行 `--update`，数据就会越过配置中预设的结束日期，更新至当前时间，无需修改配置。

# %% [markdown]
# ---
#
# <a id="summary"></a>
#
# ## 总结
#
# <a id="key-patterns"></a>
#
# ### 关键操作
#
# | 操作 | 命令 | 适用时机 |
# |---|---|---|
# | 初次加载 | `dm.load(symbol, start, end)` | 第一次使用 |
# | 每日更新 | `dm.update(symbol, lookback_days=7)` | 每个交易日 |
# | 缺口检查 | `updater.detect_gaps(df, "daily")` | 回测之前 |
# | 全量刷新 | `UpdateStrategy.FULL_REFRESH` | 数据损坏后 |
# | 批量更新 | `download_all.py --update` | 由 cron 定时运行 |
#
# <a id="production-checklist"></a>
#
# ### 生产运行检查表
#
# 1. **初次下载**：`python data/download_all.py`（只运行一次，约 10 分钟）。
# 2. **安排定时更新**：将 `download_all.py --update` 加入 cron（每天下午 6 点）。
# 3. **监控健康状态**：回测前检查时效、缺口和验证结果。
# 4. **验证数据**：每次加载都使用 `OHLCVValidator`（见 `13_data_quality_framework`）。
#
# <a id="key-takeaways"></a>
#
# ### 要点回顾
#
# - **日常需要调整的是 `lookback_days`。** 通常无需改动标的集合。根据供应商可能回溯修订的窗口一次设好该参数（Yahoo 约回调 5 个交易日的数据，CRSP 约 30 个），同一方法就能用于多个品种。
# - **对存储中已落盘的数据检测缺口。** 数据流本身不是这一检查的对象。让每日 cron 任务以 `detect_gaps()` 收尾，就能在回测读取过时分区之前发现缺少的交易日。
# - **数据出错时用全量刷新恢复。** 验证发现原先正常的数据出现问题时，使用 `UpdateStrategy.FULL_REFRESH` 重新获取数据，不要在已损坏的 Parquet 上就地打补丁。
# - **可配置的结束日期有助于避免配置逐年过时。** 标的列表 YAML 以今天作为默认终点；`--update` 可越过文件中的 `end:` 字段继续拉取，因此不必每到新年就修改配置。
# - **cron 配合幂等的命令行接口即可用于生产。** 同一条 `download_all.py --update` 既可在笔记本中使用，也可在 CI 任务和下午 6 点的 cron 定时任务中使用。
#
# 接下来，`20_storage_benchmark_file` 将比较不同文件格式的吞吐量，具体研究每次更新都涉及的 Parquet 写入过程；`21_storage_benchmark_database` 再将同一比较扩展至数据库引擎。
#
# <a id="cross-references"></a>
#
# ### 相关资料
#
# - **数据质量**：`13_data_quality_framework`——数据验证与异常检测。
# - **DataManager 基础**：`18_data_management`——数据获取、批量处理、Universe 与存储。
# - **存储基准测试**：`20_storage_benchmark_file`（文件格式）和 `21_storage_benchmark_database`（数据库引擎）。
# - **下载脚本**：`data/download_all.py`——统一协调本书各类数据下载的脚本。
# - **ml4t-data 文档**：[增量更新使用指南](https://ml4trading.io/docs/data/user-guide/incremental-updates/)
