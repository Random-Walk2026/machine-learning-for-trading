# 中文说明
# 存储基准测试的共用工具。
#
# 本模块为本地和服务器基准测试提供以下共用功能：
# - 生成合成数据（OHLCV、逐笔数据）
# - 支持预热和百分位数统计的计时机制
# - 强制物化并校验结果
# - 通过 YAML 或环境变量进行配置
# - 内存用量估算工具
"""Shared utilities for storage benchmarks.

This module provides common functionality used by both local and server benchmarks:
- Synthetic data generation (OHLCV, tick data)
- Timing infrastructure with warm-up and percentiles
- Result validation with forced materialization
- Configuration via YAML or environment variables
- Memory estimation utilities
"""

import gc
import os
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
import yaml

# =============================================================================
# 配置
# =============================================================================

# 基准测试规模配置
# BENCHMARK_SCALE: XS, S, M, L, XL, XXL
BENCHMARK_SCALE = os.environ.get("BENCHMARK_SCALE", "").upper()

# 章节目录路径
from utils.paths import display_path, get_chapter_dir

CHAPTER_DIR = get_chapter_dir(2)
CODE_DIR = CHAPTER_DIR

# 若有 YAML 配置文件，则从中加载配置
CONFIG_PATH = CODE_DIR / "benchmark_config.yaml"


def load_config() -> dict:
    # 中文说明
    # 从 YAML 文件加载基准测试配置。
    """Load benchmark configuration from YAML file."""
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH) as f:
            return yaml.safe_load(f)
    return {}


CONFIG = load_config()

# 新版规模配置（来自 YAML 或采用默认值）
# 格式：{scale: {ohlcv: {symbols, rows_per_symbol, total_rows}, tick: {...}}}
SCALE_CONFIGS_NEW = {}
if CONFIG.get("scales"):
    for scale_name, scale_cfg in CONFIG["scales"].items():
        ohlcv = scale_cfg.get("ohlcv", {})
        tick = scale_cfg.get("tick", {})
        SCALE_CONFIGS_NEW[scale_name] = {
            "ohlcv": {
                "symbols": ohlcv.get("symbols", 10),
                "rows_per_symbol": ohlcv.get("rows_per_symbol", 1000),
                "total_rows": ohlcv.get("total_rows", 10000),
            },
            "tick": {
                "symbols": tick.get("symbols", 5),
                "trades": tick.get("trades", 5000),
                "quotes": tick.get("quotes", 25000),
            },
            "target_memory": scale_cfg.get("target_memory", "1MB"),
            "description": scale_cfg.get("description", ""),
        }
else:
    # 没有 YAML 文件时使用的默认规模配置
    SCALE_CONFIGS_NEW = {
        "XS": {
            "ohlcv": {"symbols": 5, "rows_per_symbol": 200, "total_rows": 1000},
            "tick": {"symbols": 3, "trades": 500, "quotes": 2500},
            "target_memory": "100KB",
            "description": "Unit tests",
        },
        "S": {
            "ohlcv": {"symbols": 10, "rows_per_symbol": 1000, "total_rows": 10000},
            "tick": {"symbols": 5, "trades": 5000, "quotes": 25000},
            "target_memory": "1MB",
            "description": "Quick validation",
        },
        "M": {
            "ohlcv": {"symbols": 50, "rows_per_symbol": 2000, "total_rows": 100000},
            "tick": {"symbols": 10, "trades": 50000, "quotes": 250000},
            "target_memory": "10MB",
            "description": "Development",
        },
        "L": {
            "ohlcv": {"symbols": 100, "rows_per_symbol": 10000, "total_rows": 1000000},
            "tick": {"symbols": 50, "trades": 500000, "quotes": 2500000},
            "target_memory": "100MB",
            "description": "Standard benchmark",
        },
        "XL": {
            "ohlcv": {"symbols": 500, "rows_per_symbol": 20000, "total_rows": 10000000},
            "tick": {"symbols": 100, "trades": 5000000, "quotes": 25000000},
            "target_memory": "1GB",
            "description": "Scale testing",
        },
        "XXL": {
            "ohlcv": {"symbols": 1000, "rows_per_symbol": 100000, "total_rows": 100000000},
            "tick": {"symbols": 500, "trades": 50000000, "quotes": 250000000},
            "target_memory": "10GB",
            "description": "Production-scale",
        },
    }


def get_scale_config(scale: str) -> dict:
    # 中文说明
    # 获取指定规模级别的配置。
    #
    # 参数：
    #     scale: 规模名称（XS、S、M、L、XL、XXL）
    #
    # 返回值：
    #     包含 ohlcv 和 tick 配置的字典
    """Get configuration for a scale level.

    Args:
        scale: Scale name (XS, S, M, L, XL, XXL)

    Returns:
        Dict with ohlcv and tick configuration
    """
    if scale not in SCALE_CONFIGS_NEW:
        raise ValueError(f"Unknown scale {scale!r}, expected one of {list(SCALE_CONFIGS_NEW)}")
    return SCALE_CONFIGS_NEW[scale]


# 确定当前使用的规模
# BENCHMARK_VERBOSE 控制导入时是否打印信息（默认为 False，使导入过程保持静默）
BENCHMARK_VERBOSE = os.environ.get("BENCHMARK_VERBOSE", "0") == "1"

if BENCHMARK_SCALE and BENCHMARK_SCALE in SCALE_CONFIGS_NEW:
    ACTIVE_SCALE = BENCHMARK_SCALE
    scale_cfg = get_scale_config(BENCHMARK_SCALE)
    N_SYMBOLS = scale_cfg["ohlcv"]["symbols"]
    N_ROWS_PER_SYMBOL = scale_cfg["ohlcv"]["rows_per_symbol"]
    N_TICKS_TRADES = scale_cfg["tick"]["trades"]
    N_TICKS_QUOTES = scale_cfg["tick"]["quotes"]
    TIMING_RUNS = CONFIG.get("execution", {}).get("iterations", {}).get(ACTIVE_SCALE, 3)
else:
    # 默认使用 S 规模，便于快速迭代
    ACTIVE_SCALE = "S"
    scale_cfg = get_scale_config("S")
    N_SYMBOLS = scale_cfg["ohlcv"]["symbols"]
    N_ROWS_PER_SYMBOL = scale_cfg["ohlcv"]["rows_per_symbol"]
    N_TICKS_TRADES = scale_cfg["tick"]["trades"]
    N_TICKS_QUOTES = scale_cfg["tick"]["quotes"]
    TIMING_RUNS = 3

# 数据库连接配置（可通过环境变量覆盖）
# 默认值取自 `docker-compose.yml` 为随附服务设置的值，
# 端口则是它映射到宿主机的端口。如果默认值与仓库中唯一的服务器配置不符，
# 第一个在容器外按照快速入门指南操作的读者就会遇到故障。
# 届时读者看到的会是找不到组织或数据库为空，
# 而不会收到配置错误提示。
DB_CONFIG = {
    "clickhouse": {
        "host": os.environ.get("CLICKHOUSE_HOST", "localhost"),
        "port": int(os.environ.get("CLICKHOUSE_PORT", "8123")),
    },
    "questdb": {
        "host": os.environ.get("QUESTDB_HOST", "localhost"),
        "http_port": int(os.environ.get("QUESTDB_HTTP_PORT", "9000")),
        "ilp_port": int(os.environ.get("QUESTDB_ILP_PORT", "9009")),
        "pg_port": int(os.environ.get("QUESTDB_PG_PORT", "8812")),
    },
    "timescaledb": {
        "host": os.environ.get("TIMESCALE_HOST", "localhost"),
        "port": int(os.environ.get("TIMESCALE_PORT", "5437")),
        "user": os.environ.get("TIMESCALE_USER", "postgres"),
        "password": os.environ.get("TIMESCALE_PASSWORD", "benchmark"),
        "database": os.environ.get("TIMESCALE_DB", "ml4t"),
    },
    "influxdb": {
        "host": os.environ.get("INFLUXDB_HOST", "localhost"),
        "port": int(os.environ.get("INFLUXDB_PORT", "8086")),
        "org": os.environ.get("INFLUXDB_ORG", "ml4t"),
        "token": os.environ.get("INFLUXDB_TOKEN", "benchmark-token"),
        "bucket": os.environ.get("INFLUXDB_BUCKET", "market_data"),
    },
    "postgres": {
        "host": os.environ.get("POSTGRES_HOST", "localhost"),
        "port": int(os.environ.get("POSTGRES_PORT", "5436")),
        "user": os.environ.get("POSTGRES_USER", "postgres"),
        "password": os.environ.get("POSTGRES_PASSWORD", "benchmark"),
        "database": os.environ.get("POSTGRES_DB", "ml4t"),
    },
}

# WAL 刷盘超时时间（秒） - 可针对较慢的系统调整
WAL_FLUSH_TIMEOUT = int(os.environ.get("WAL_FLUSH_TIMEOUT", "3"))

# =============================================================================
# 输出目录
# =============================================================================
# 目录结构：
# .tmp/                  - 临时数据（Git 忽略），每次运行时重新生成
# ../output/benchmark/   - 结果 CSV 文件，供本书制表和引用
# ../figures/            - 本书插图（编号格式：figure_3_N_slug.png）

# 基准测试临时数据（合成的 OHLCV、成交和报价数据）
TMP_DIR = CHAPTER_DIR / ".tmp"
TMP_DIR.mkdir(exist_ok=True)
BENCHMARK_DIR = TMP_DIR  # 基准测试笔记本使用的别名

# 工作图表（临时使用，不作为本书插图）
CHARTS_DIR = TMP_DIR / "charts"
CHARTS_DIR.mkdir(exist_ok=True)

# 本书表格所用的结果（CSV 文件，供正文引用）
RESULTS_DIR = CHAPTER_DIR / "output" / "benchmark"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# =============================================================================
# 数据类
# =============================================================================


@dataclass
class BenchmarkResult:
    # 中文说明
    # 存放基准测试结果的容器。
    """Container for benchmark results."""

    name: str
    operation: str
    time_seconds: float
    size_bytes: int = 0
    rows: int = 0

    @property
    def rows_per_second(self) -> float:
        return self.rows / self.time_seconds if self.time_seconds > 0 else 0

    @property
    def mb_per_second(self) -> float:
        return (self.size_bytes / 1e6) / self.time_seconds if self.time_seconds > 0 else 0


# =============================================================================
# 计时与校验
# =============================================================================


def time_operation(func, n_runs: int = TIMING_RUNS, warmup: bool = True) -> tuple[float, Any]:
    # 中文说明
    # 对函数计时，支持预热和百分位数跟踪。
    #
    # 参数：
    #     func: 待计时的函数
    #     n_runs: 计时运行次数（默认值：TIMING_RUNS）
    #     warmup: 是否在计时前运行一次以预热缓存/JIT 编译器（默认值：True）
    #
    # 返回值：
    #     (mean_time, result): 平均执行时间和最后一次运行的结果。
    """Time a function with warm-up and percentile tracking.

    Args:
        func: Function to time
        n_runs: Number of timing runs (default: TIMING_RUNS)
        warmup: Whether to run once before timing to warm up caches/JIT (default: True)

    Returns:
        (mean_time, result): Mean execution time and the last run's result.
    """
    # 预热运行（不计入耗时）
    if warmup:
        from contextlib import suppress

        with suppress(Exception):  # 预热失败不影响后续计时
            func()

    # 执行计时
    times = []
    result = None
    for _ in range(n_runs):
        start = time.perf_counter()
        result = func()
        elapsed = time.perf_counter() - start
        times.append(elapsed)

    return float(np.mean(np.array(times))), result


# -----------------------------------------------------------------------------
# 计时规则
# -----------------------------------------------------------------------------
# 本章 §2.4 的基准测试对所有格式和引擎采用统一的计时规则。
# 在同一次比较中混用不同规则，会使结果图表失去意义。
# 因此，所有调用点都使用 `time_write` / `time_read`，
# 不向 `time_operation` 传入临时选定的 n_runs/warmup 参数。
#
# 写入 -> 在新建的存储中只执行一次，不预热，
# 并将所有为保证持久性而等待的时间（WAL 刷盘、异步摄取）计入
#             region. Bulk load is a once-per-dataset operation; repeating it
# 要么会在只允许追加的引擎中写入重复行，
# 要么需要清理存储，而清理不属于被计时的操作。
#
# 读取   -> 先预热一次且不计时，再取 TIMING_RUNS 次运行的平均耗时。
# 这些数据是在热缓存下测得的：操作系统的页缓存和各服务器自身的
# 缓冲池都已预热，报告结果时也会注明这一点。客户端
# 无法清空数据库服务器的缓存，因此在客户端执行一次所谓的“冷”读取，
# 对文件格式而言是冷读，对服务器而言却是热读：
# 既算不上统一的冷读，结果也无法比较。热缓存计时会让
# 内存映射格式（Feather）以及所有带缓冲池的引擎显得更快。
# 笔记本在解读结果时会说明这一点。


def time_write(func) -> tuple[float, Any]:
    # 中文说明
    # 按本章的写入规则对批量写入计时：冷启动，仅执行一次。
    #
    # 参数：
    #     func: 写入函数。必须自行创建存储，并计入为保证持久性所需的全部
    #         等待时间，直到数据已持久化且可供查询时，
    #         才结束计时。
    #
    # 返回值：
    #     (time_seconds, result)
    """Time a bulk write under the chapter's write policy: one cold shot.

    Args:
        func: Write function. Must create its own storage and include any
            durability wait, so the timed region ends when the data is durable
            and queryable.

    Returns:
        (time_seconds, result)
    """
    gc.collect()
    return time_operation(func, n_runs=1, warmup=False)


def time_read(func, n_runs: int | None = None) -> tuple[float, Any]:
    # 中文说明
    # 按本章的读取规则对读取、聚合或连接操作计时，取预热后的平均耗时。
    #
    # 参数：
    #     func: 读取函数，必须强制物化其结果。
    #     n_runs: 不计时的预热结束后的计时运行次数（默认值：TIMING_RUNS）。
    #
    # 返回值：
    #     (mean_time_seconds, result)
    """Time a read/aggregation/join under the chapter's read policy: warm mean.

    Args:
        func: Read function, which must force materialization of its result.
        n_runs: Timing runs after the untimed warm-up (default: TIMING_RUNS).

    Returns:
        (mean_time_seconds, result)
    """
    gc.collect()
    return time_operation(func, n_runs=n_runs or TIMING_RUNS, warmup=True)


def wait_until_rows_visible(
    count_func, expected_rows: int, timeout: float = 60.0, poll_seconds: float = 0.05
) -> int:
    # 中文说明
    # 阻塞等待，直到异步摄取数据的引擎报告行数已达到 `expected_rows`。
    #
    # QuestDB（ILP + WAL）和 InfluxDB 都会在写入的行可供查询之前
    # 确认写入。应在写入计时期间调用此函数，将等待持久化的耗时
    # 计入写入时间。这与同步引擎（PostgreSQL/TimescaleDB）的计时口径一致，
    # 因为同步引擎会在写入过程中完成持久化。此函数取代了固定时长的休眠，
    # 后者会低估慢速摄取的耗时，也会高估快速摄取的耗时。
    #
    # 参数：
    #     count_func: 返回当前可见行数的可调用对象。
    #     expected_rows: 需要等到的目标行数。
    #     timeout: 判定失败前最多等待的秒数。
    #     poll_seconds: 两次轮询之间的等待时间。
    #
    # 返回值：
    #     可见行数达到 `expected_rows` 时的实际行数。
    #
    # 抛出异常：
    #     TimeoutError: 等待期间始终未能看到所需的全部行。此函数绝不返回不足的
    #         行数：若摄取尚未完成却未报错，测得的写入时间就会虚低，
    #         后续读取的行数也会出错。
    """Block until an asynchronously-ingesting engine reports `expected_rows`.

    QuestDB (ILP + WAL) and InfluxDB acknowledge a write before the rows are
    queryable. Call this INSIDE the timed write so that their durability cost
    lands on the same side of the timed region as the synchronous engines
    (PostgreSQL/TimescaleDB), which pay it inline. Replaces a fixed sleep, which
    both under-counts slow ingestion and over-counts fast ingestion.

    Args:
        count_func: Callable returning the row count currently visible.
        expected_rows: Row count to wait for.
        timeout: Seconds to wait before failing.
        poll_seconds: Delay between polls.

    Returns:
        The visible row count once it reaches `expected_rows`.

    Raises:
        TimeoutError: If the rows never become visible. Never returns a short
            count: a silently-incomplete ingest would produce a fast, wrong
            write time and a wrong read count downstream.
    """
    deadline = time.perf_counter() + timeout
    visible = 0
    while time.perf_counter() < deadline:
        visible = count_func()
        if visible >= expected_rows:
            return visible
        time.sleep(poll_seconds)
    raise TimeoutError(
        f"Only {visible:,} of {expected_rows:,} rows visible after {timeout:.0f}s; "
        "ingestion did not complete."
    )


def validate_result(
    result: Any, expected_rows: int, operation: str, tolerance: float = 0.0
) -> None:
    # 中文说明
    # 检查基准测试返回的行数是否与查询已知的结果行数一致。
    #
    # 每个参与基准测试的查询都是确定性的，运行前就知道答案，
    # 因此默认要求行数完全一致。哪怕只差一点也属于错误，不能接受，
    # 否则被截断的结果反倒可能在图表上创下最短耗时。
    #
    # 参数：
    #     result: 待校验的结果（DataFrame、列表、含 'dataset' 键的字典或 None）
    #     expected_rows: 预期行数
    #     operation: 用于错误消息的操作名称
    #     tolerance: 允许的相对偏差。取零，除非调用方能说明为何无法
    #         精确确定其查询的结果行数。
    #
    # 抛出异常：
    #     AssertionError: 行数超出允许范围时抛出
    """Check a benchmark result returned the row count the query was known to produce.

    Every benchmarked query is deterministic and its answer is known before it runs,
    so the default is exact. A near miss is a wrong answer, not a tolerable one, and
    a truncated result would otherwise post the fastest time on the chart.

    Args:
        result: Result to validate (DataFrame, list, dict with 'dataset', or None)
        expected_rows: Expected number of rows
        operation: Operation name for error messages
        tolerance: Fractional slack. Zero, unless a caller can say why its query is
            not exactly determined.

    Raises:
        AssertionError: If row count is unreasonable
    """
    if result is None:
        return  # 结果为 None 时跳过校验（可选数据库）

    # 根据结果类型提取行数
    if hasattr(result, "shape"):  # DataFrame
        actual_rows = result.shape[0]
    elif isinstance(result, dict) and "dataset" in result:  # QuestDB 查询结果
        actual_rows = len(result["dataset"])
    elif isinstance(result, list):
        actual_rows = len(result)
    else:
        return  # 类型未知，跳过校验

    # 检查行数是否在允许的偏差范围内
    min_rows = int(expected_rows * (1 - tolerance))
    max_rows = int(expected_rows * (1 + tolerance))

    if not (min_rows <= actual_rows <= max_rows):
        raise AssertionError(
            f"{operation}: Expected {expected_rows:,} rows (±{tolerance:.0%}), got {actual_rows:,}"
        )


# =============================================================================
# 物化辅助函数
# =============================================================================


def force_materialize_polars(df: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame:
    # 中文说明
    # 扫描所有列，强制将 Polars DataFrame 完整物化。
    #
    # 内存映射格式（如 Feather/Arrow IPC）可能只返回句柄，而不加载数据。
    # 此函数通过逐列访问，强制实际读取数据。
    #
    # 参数：
    #     df: Polars DataFrame 或 LazyFrame
    #
    # 返回值：
    #     物化后的 DataFrame，其数据已实际载入内存
    """Force full materialization of a Polars DataFrame by scanning ALL columns.

    Memory-mapped formats (like Feather/Arrow IPC) may return handles without
    loading data. This function forces actual data access by touching every column.

    Args:
        df: Polars DataFrame or LazyFrame

    Returns:
        Materialized DataFrame with data actually loaded into memory
    """
    if isinstance(df, pl.LazyFrame):
        df = df.collect()

    # 访问每一列以强制物化（不限于前 3 个数值列）
    # 这样可确保所有数据都实际载入内存，而非仅建立内存映射
    exprs = []
    for col_name in df.columns:
        dtype = df[col_name].dtype
        if dtype in (pl.Float64, pl.Float32, pl.Int64, pl.Int32, pl.Int16, pl.Int8):
            # 数值类型：求和
            exprs.append(pl.col(col_name).sum().alias(f"{col_name}_sum"))
        elif dtype == pl.String:
            # 字符串类型：对字符串长度求和（强制读取所有字符串数据）
            exprs.append(pl.col(col_name).str.len_bytes().sum().alias(f"{col_name}_len"))
        elif dtype in (pl.Datetime, pl.Date):
            # 日期时间类型：求最小值/最大值（强制读取）
            exprs.append(pl.col(col_name).min().alias(f"{col_name}_min"))
        else:
            # 其他类型：统计非空值的数量（强制读取）
            exprs.append(pl.col(col_name).count().alias(f"{col_name}_count"))

    if exprs:
        _ = df.select(exprs).to_dict()

    return df


def force_materialize_pandas(df: pd.DataFrame) -> pd.DataFrame:
    # 中文说明
    # 扫描所有列，强制将 pandas DataFrame 完整物化。
    #
    # 参数：
    #     df: pandas DataFrame
    #
    # 返回值：
    #     物化后的 DataFrame，其中的所有数据均已访问
    """Force full materialization of a pandas DataFrame by scanning ALL columns.

    Args:
        df: pandas DataFrame

    Returns:
        Materialized DataFrame with all data accessed
    """
    # 强制读取所有列，不限于前 3 个数值列
    result = {}

    # 数值列：求和
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        result["numeric_sums"] = df[numeric_cols].sum().to_dict()

    # 字符串/对象列：计算字符串总长度
    object_cols = df.select_dtypes(include=["object", "string"]).columns
    if len(object_cols) > 0:
        result["string_lens"] = {col: df[col].astype(str).str.len().sum() for col in object_cols}

    # 日期时间列：求最小值
    datetime_cols = df.select_dtypes(include=["datetime64"]).columns
    if len(datetime_cols) > 0:
        result["datetime_mins"] = {col: df[col].min() for col in datetime_cols}

    # 强制求值
    _ = result

    return df


def read_with_materialization(
    read_func,
    path: Path,
    library: str = "polars",
) -> tuple[float, Any]:
    # 中文说明
    # 对读取操作计时，并将强制物化的耗时计入其中。
    #
    # 参数：
    #     read_func: 读取数据的函数（如 pl.read_parquet、pd.read_csv）
    #     path: 文件路径
    #     library: "polars" 或 "pandas"
    #
    # 返回值：
    #     (time_seconds, result): 由读取耗时和 DataFrame 组成的元组
    """Time a read operation with forced materialization.

    Args:
        read_func: Function to read data (e.g., pl.read_parquet, pd.read_csv)
        path: Path to file
        library: "polars" or "pandas"

    Returns:
        (time_seconds, result): Tuple of read time and DataFrame
    """
    gc.collect()

    start = time.perf_counter()
    df = read_func(path)

    # 强制物化
    if library == "polars":
        df = force_materialize_polars(df)
    else:
        df = force_materialize_pandas(df)

    elapsed = time.perf_counter() - start
    return elapsed, df


# =============================================================================
# 内存用量工具
# =============================================================================


def estimate_memory_mb(df: pl.DataFrame | pd.DataFrame) -> float:
    # 中文说明
    # 估算 DataFrame 的内存用量，以 MB 为单位。
    #
    # 参数：
    #     df: Polars 或 pandas DataFrame
    #
    # 返回值：
    #     估算的内存用量，单位为兆字节
    """Estimate memory usage of a DataFrame in MB.

    Args:
        df: Polars or pandas DataFrame

    Returns:
        Estimated memory in megabytes
    """
    if isinstance(df, pl.DataFrame):
        return df.estimated_size("mb")
    else:
        return df.memory_usage(deep=True).sum() / 1_000_000


def get_memory_usage_mb() -> float:
    # 中文说明
    # 获取当前进程的内存用量，以 MB 为单位。
    #
    # 返回值：
    #     内存用量，单位为兆字节
    """Get current process memory usage in MB.

    Returns:
        Memory usage in megabytes
    """
    import psutil

    process = psutil.Process()
    return process.memory_info().rss / 1_000_000


def run_with_gc(func):
    # 中文说明
    # 运行函数，并在运行前后各执行一次垃圾回收。
    #
    # 参数：
    #     func: 待运行的函数
    #
    # 返回值：
    #     函数的运行结果
    """Run function with garbage collection before and after.

    Args:
        func: Function to run

    Returns:
        Function result
    """
    gc.collect()
    result = func()
    gc.collect()
    return result


def save_chart(fig: go.Figure, name: str) -> None:
    # 中文说明
    # 将图表保存为 HTML 文件，不打开浏览器。
    """Save chart to HTML file instead of opening browser."""
    path = CHARTS_DIR / f"{name}.html"
    fig.write_html(str(path), include_plotlyjs="cdn")
    # 显示文字：图表已保存至：`{display_path(path)}`
    print(f"Chart saved: {display_path(path)}")


# =============================================================================
# 数据生成
# =============================================================================


# 美股常规交易时段为美国东部时间 09:30-16:00，包含开盘的第一分钟，
# 即每个交易日有 390 根一分钟 K 线。
SESSION_OPEN_MINUTE = 9 * 60 + 30
SESSION_BARS = 390
SESSION_START_DATE = "2024-01-02"  # 2024 年的第一个工作日


def session_minute_grid(n_rows: int, start_date: str = SESSION_START_DATE) -> np.ndarray:
    # 中文说明
    # 按交易时段生成 `n_rows` 个一分钟 K 线时间戳。
    #
    # K 线覆盖连续工作日的 09:30-16:00，因此时间网格保留了
    # 真实分钟级面板中的隔夜和周末空档。这对基准测试有两方面影响：
    # 按自然日范围查询时，选中的数据占整个面板的比例符合实际情况；
    # 将分钟 K 线重采样为日 K 线时，数据行数也会切实减少，
    # 而不是几乎保持原样。
    #
    # 参数：
    #     n_rows: 要生成的 K 线数量。
    #     start_date: 首个交易时段的日期（若非工作日，则顺延至下一个工作日）。
    #
    # 返回值：
    #     长度为 `n_rows` 的 NumPy datetime64[us] 数组，时间戳严格递增。
    """Build `n_rows` one-minute bar timestamps laid out over trading sessions.

    Bars run 09:30-16:00 on consecutive business days, so the grid carries the
    overnight and weekend gaps a real minute panel has. This matters for the
    benchmarks in two ways: a calendar-day range query selects a realistic
    fraction of the panel, and resampling minute bars to daily bars is a real
    reduction rather than a near-identity.

    Args:
        n_rows: Number of bars to generate.
        start_date: First session date (rolled forward to a business day).

    Returns:
        numpy datetime64[us] array of length `n_rows`, strictly increasing.
    """
    n_sessions = int(np.ceil(n_rows / SESSION_BARS))
    session_days = np.busday_offset(
        np.datetime64(start_date, "D"), np.arange(n_sessions), roll="forward"
    )
    session_open = session_days.astype("datetime64[m]") + np.timedelta64(SESSION_OPEN_MINUTE, "m")
    bar_offsets = np.arange(SESSION_BARS, dtype="timedelta64[m]")
    grid = (session_open[:, np.newaxis] + bar_offsets[np.newaxis, :]).ravel()
    return grid[:n_rows].astype("datetime64[us]")


def generate_ohlcv_data(
    n_symbols: int = N_SYMBOLS,
    n_rows: int = N_ROWS_PER_SYMBOL,
    seed: int = 42,
) -> pl.DataFrame:
    # 中文说明
    # 生成贴近实际的合成 OHLCV 面板数据（完全向量化）。
    #
    # 为 `n_symbols` 个标的创建一分钟 K 线面板，覆盖连续的
    # 常规交易时段（每个时段 390 根 K 线）。数据严格满足以下 OHLCV 约束：
    # H >= max(O,C), L <= min(O,C)。
    #
    # 所有标的共用同一套交易时段时间网格，这正是同步 K 线面板的特点：
    # 在同一交易时段的同一分钟，每个标的都会生成
    # 一根 K 线。共享的时间网格和标的代码列的低基数，
    # 都是 K 线面板本身的特征，并非生成器造成的假象。
    # 这些特征使字典编码和差分编码成为可能，而这两种编码的效果
    # 也是格式比较所衡量的内容之一。
    #
    # 本实现使用 NumPy 数组完成全向量化运算，可在数秒内
    # 生成 10M+ 行数据（XL/XXL 规模所需）。
    #
    # 参数：
    #     n_symbols: 不同标的的数量
    #     n_rows: 每个标的一分钟 K 线的数量
    #     seed: 用于复现结果的随机种子
    #
    # 返回值：
    #     包含以下列的 Polars DataFrame：timestamp, symbol, open, high, low, close, volume, vwap, num_trades
    """Generate realistic synthetic OHLCV panel data (fully vectorized).

    Creates a panel of one-minute bars for `n_symbols` symbols over consecutive
    regular trading sessions (390 bars per session). OHLCV constraints are
    enforced: H >= max(O,C), L <= min(O,C).

    All symbols share one session grid, which is what a synchronized bar panel
    looks like: every symbol prints a bar for the same minute of the same
    session. That shared grid, and the low-cardinality symbol column, are
    genuine properties of bar panels rather than artifacts of the generator, and
    the dictionary/delta encoding they enable is part of what the format
    comparison is measuring.

    This implementation is fully vectorized using numpy arrays, enabling
    generation of 10M+ rows in seconds (required for XL/XXL scales).

    Args:
        n_symbols: Number of unique symbols
        n_rows: Number of one-minute bars per symbol
        seed: Random seed for reproducibility

    Returns:
        Polars DataFrame with columns: timestamp, symbol, open, high, low, close, volume, vwap, num_trades
    """
    np.random.seed(seed)
    total_rows = n_symbols * n_rows

    # 所有标的共用一个按交易时段排列的分钟时间网格（见文档字符串）。
    single_symbol_times = session_minute_grid(n_rows)
    timestamps = np.tile(single_symbol_times, n_symbols)

    # 生成标的代码数组（每个代码重复 n_rows 次）
    symbol_names = np.array([f"SYM_{i:03d}" for i in range(n_symbols)])
    symbols = np.repeat(symbol_names, n_rows)

    # 为每个标的生成基准价格，再广播到所有行
    base_prices = 100 + np.random.randn(n_symbols) * 10  # (n_symbols,)

    # 一次性生成所有行的收益率：(n_symbols, n_rows)
    returns = np.random.randn(n_symbols, n_rows) * 0.001

    # 沿行所在的维度累加，再展平
    cumret = np.cumsum(returns, axis=1)  # (n_symbols, n_rows)
    prices = (base_prices[:, np.newaxis] * np.exp(cumret)).flatten()  # (total_rows,)

    # 为所有行生成 K 线内部的价格噪声
    noise = np.abs(np.random.randn(total_rows)) * 0.002

    # 生成 OHLC 价格
    opens = prices * (1 - noise * 0.5)
    closes = prices * (1 + noise * 0.5)
    highs_raw = prices * (1 + noise)
    lows_raw = prices * (1 - noise)

    # 强制满足 OHLC 约束：H >= max(O,C), L <= min(O,C)
    highs = np.maximum(np.maximum(opens, closes), highs_raw)
    lows = np.minimum(np.minimum(opens, closes), lows_raw)

    # 生成成交量（对数正态分布）
    volumes = np.exp(np.random.randn(total_rows) * 0.5 + 10).astype(np.int64)

    # 用典型价格 (H+L+C)/3 近似 VWAP
    vwap = (highs + lows + closes) / 3

    # 成交笔数（与成交量成正比，并加入噪声）
    num_trades = (volumes / 1000 + np.random.randint(10, 100, total_rows)).astype(np.int32)

    # 直接从 NumPy 数组构建 DataFrame（尽可能使用零拷贝）
    df = pl.DataFrame(
        {
            "timestamp": timestamps,
            "symbol": symbols,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": volumes,
            "vwap": vwap,
            "num_trades": num_trades,
        },
        schema={
            "timestamp": pl.Datetime("us"),
            "symbol": pl.String,
            "open": pl.Float64,
            "high": pl.Float64,
            "low": pl.Float64,
            "close": pl.Float64,
            "volume": pl.Int64,
            "vwap": pl.Float64,
            "num_trades": pl.Int32,
        },
    )

    return df


def generate_tick_data(
    n_trades: int = N_TICKS_TRADES,
    n_quotes: int = N_TICKS_QUOTES,
    n_symbols: int = N_SYMBOLS,
    seed: int = 42,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    # 中文说明
    # 生成贴近实际的合成逐笔数据（完全向量化）。
    #
    # 为贴近真实市场，模拟成交价与报价联动（在买价或卖价附近成交）。
    #
    # 本实现使用 NumPy 数组完成全向量化运算，可在数秒内
    # 生成数百万条逐笔记录（XL/XXL 规模所需）。
    #
    # 参数：
    #     n_trades: 逐笔成交记录总数
    #     n_quotes: 逐笔报价记录总数
    #     n_symbols: 不同标的的数量
    #     seed: 用于复现结果的随机种子
    #
    # 返回值：
    #     (trades_df, quotes_df): 由两个 Polars DataFrame 组成的元组
    """Generate realistic synthetic tick data (fully vectorized).

    Trades are correlated with quotes (occur near bid/ask) for realistic simulation.

    This implementation is fully vectorized using numpy arrays, enabling
    generation of millions of ticks in seconds (required for XL/XXL scales).

    Args:
        n_trades: Total number of trade ticks
        n_quotes: Total number of quote ticks
        n_symbols: Number of unique symbols
        seed: Random seed for reproducibility

    Returns:
        (trades_df, quotes_df): Tuple of Polars DataFrames
    """
    np.random.seed(seed)

    symbol_names = np.array([f"SYM_{i:03d}" for i in range(n_symbols)])
    base_time = np.datetime64("2024-01-01T09:30:00", "us")

    # =========================================================================
    # 报价：全向量化生成
    # =========================================================================

    # 将报价分配给各标的（按权重分配，以体现部分标的更为活跃）
    # 采用指数权重，让排在前面的标的获得更多报价
    weights = np.exp(-np.arange(n_symbols) * 0.1)
    weights = weights / weights.sum()
    quote_symbol_indices = np.random.choice(n_symbols, size=n_quotes, p=weights)
    quote_symbols = symbol_names[quote_symbol_indices]

    # 生成时间戳（间隔 100 微秒）
    quote_timestamps = base_time + (np.arange(n_quotes) * 100).astype("timedelta64[us]")

    # 用随机游走生成各标的的买卖中间价
    # 做法：为每个标的累加随机增量，生成游走路径，再按报价取出对应价格
    quotes_per_symbol = np.bincount(quote_symbol_indices, minlength=n_symbols)
    max_quotes_per_symbol = quotes_per_symbol.max()

    # 一次性生成所有标的的随机游走增量
    base_mids = 150 + np.random.randn(n_symbols) * 20  # 各标的的初始买卖中间价
    walk_increments = np.random.randn(n_symbols, max_quotes_per_symbol) * 0.01
    walk_paths = base_mids[:, np.newaxis] + np.cumsum(walk_increments, axis=1)

    # 对每条报价，从对应标的的随机游走路径中查找相应价格
    # 跟踪报价在各自标的序列中的位置
    symbol_counters = np.zeros(n_symbols, dtype=np.int64)
    mid_prices = np.empty(n_quotes, dtype=np.float64)

    # 利用累计计数进行向量化查找
    for sym_idx in range(n_symbols):
        mask = quote_symbol_indices == sym_idx
        count = mask.sum()
        if count > 0:
            mid_prices[mask] = walk_paths[sym_idx, :count]

    # 生成买卖价差（中间价的 0.01-0.05%）
    spread_pct = 0.0001 + np.abs(np.random.randn(n_quotes)) * 0.0002
    spreads = mid_prices * spread_pct
    bids = mid_prices - spreads / 2
    asks = mid_prices + spreads / 2

    # 生成买卖盘的挂单量（对数正态分布）
    bid_sizes = np.exp(np.random.randn(n_quotes) * 0.3 + 5).astype(np.int64)
    ask_sizes = np.exp(np.random.randn(n_quotes) * 0.3 + 5).astype(np.int64)

    quotes_df = pl.DataFrame(
        {
            "timestamp": quote_timestamps,
            "symbol": quote_symbols,
            "bid": bids,
            "ask": asks,
            "bid_size": bid_sizes,
            "ask_size": ask_sizes,
        },
        schema={
            "timestamp": pl.Datetime("us"),
            "symbol": pl.String,
            "bid": pl.Float64,
            "ask": pl.Float64,
            "bid_size": pl.Int64,
            "ask_size": pl.Int64,
        },
    )

    # =========================================================================
    # 成交：全向量化生成
    # =========================================================================

    # 将成交分配给各标的（分布与报价相同）
    trade_symbol_indices = np.random.choice(n_symbols, size=n_trades, p=weights)
    trade_symbols = symbol_names[trade_symbol_indices]

    # 生成时间戳（间隔 100 微秒，比报价时间戳晚 50us）
    trade_timestamps = base_time + (np.arange(n_trades) * 100 + 50).astype("timedelta64[us]")

    # 生成每笔成交的数量
    trade_sizes = np.exp(np.random.randn(n_trades) * 0.3 + 5).astype(np.int64)

    # 构建初步的成交记录 DataFrame
    trades_prelim = pl.DataFrame(
        {
            "timestamp": trade_timestamps,
            "symbol": trade_symbols,
            "price": np.zeros(n_trades),  # 占位值
            "size": trade_sizes,
        },
        schema={
            "timestamp": pl.Datetime("us"),
            "symbol": pl.String,
            "price": pl.Float64,
            "size": pl.Int64,
        },
    )

    # 使用 ASOF 连接，将每笔成交与截至成交时的最新报价匹配。
    #
    # 指定 `by` 分组后，Polars 无法验证排序状态，因此每次执行此类连接时，
    # 无论数据是否已排序，它都会发出警告。这里的数据在构造时就已有序：
    # 成交时间戳构成严格递增的等差数列，因此在按标的划分的
    # 每个组内也都递增。这里按消息内容仅屏蔽这一条警告，
    # 没有禁用整类警告，因此其他地方若确实存在排序问题，
    # 读者仍会看到相应的警告。
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Sortedness of columns cannot be checked when 'by' groups provided",
            category=UserWarning,
        )
        trades_with_quotes = trades_prelim.join_asof(
            quotes_df.sort(["symbol", "timestamp"]),
            on="timestamp",
            by="symbol",
            strategy="backward",
        )

    # 计算成交价：25% 按卖价成交，25% 按买价成交，50% 按中间价成交
    trade_sides = np.random.rand(n_trades)
    bid_arr = trades_with_quotes["bid"].to_numpy()
    ask_arr = trades_with_quotes["ask"].to_numpy()

    trade_prices = np.where(
        trade_sides < 0.25,
        ask_arr,  # 按卖价买入（25%）
        np.where(
            trade_sides < 0.5,
            bid_arr,  # 按买价卖出（25%）
            (bid_arr + ask_arr) / 2,  # 按中间价成交（50%）
        ),
    )

    # 处理 NaN 价格（首条报价之前的成交）
    trade_prices = np.where(np.isnan(trade_prices), 150.0, trade_prices)

    # 创建最终的成交记录 DataFrame
    trades_df = pl.DataFrame(
        {
            "timestamp": trades_with_quotes["timestamp"],
            "symbol": trades_with_quotes["symbol"],
            "price": trade_prices,
            "size": trades_with_quotes["size"],
        }
    )

    return trades_df, quotes_df


# =============================================================================
# 结果存储
# =============================================================================

# 将 benchmark_type 映射到简明的文件名前缀
BENCHMARK_TYPE_TO_FILENAME = {
    "formats": "file_formats",
    "embedded": "embedded_dbs",
    "pandas_polars": "pandas_polars",
    "servers": "server_dbs",
    # 旧版映射
    "local": "local",
    "server": "server",
}


def save_benchmark_results(
    results: list[BenchmarkResult], benchmark_type: str, scale: str | None = None
) -> Path:
    # 中文说明
    # 将基准测试结果保存为 CSV，供本书出版使用。
    #
    # 结果保存在 output/benchmark/ 中，文件名简明，便于正文引用。
    # 示例：file_formats_l.csv, embedded_dbs_xl.csv
    #
    # 参数：
    #     results: BenchmarkResult 对象列表
    #     benchmark_type: "formats", "embedded", "pandas_polars", "servers"
    #     scale: 规模级别（S、L、XL 等），设为 None 时自动检测
    #
    # 返回值：
    #     已保存的 CSV 文件路径
    """Save benchmark results to CSV for book publication.

    Results are saved to output/benchmark/ with clean filenames for citation in prose.
    Example: file_formats_l.csv, embedded_dbs_xl.csv

    Args:
        results: List of BenchmarkResult objects
        benchmark_type: "formats", "embedded", "pandas_polars", "servers"
        scale: Scale level (S, L, XL, etc.) or None for auto-detect

    Returns:
        Path to saved CSV file
    """
    if scale is None:
        scale = ACTIVE_SCALE

    # 简明的文件名前缀
    filename_prefix = BENCHMARK_TYPE_TO_FILENAME.get(benchmark_type, benchmark_type)

    # 创建存放结果的 DataFrame
    df = pl.DataFrame(
        [
            {
                "benchmark_type": benchmark_type,
                "scale": scale,
                "technology": r.name,
                "operation": r.operation,
                "time_seconds": r.time_seconds,
                "size_mb": r.size_bytes / 1_000_000 if r.size_bytes else None,
                "rows": r.rows if r.rows else None,
                "rows_per_second": r.rows_per_second if r.rows else None,
                "mb_per_second": r.mb_per_second if r.size_bytes else None,
                "timestamp": pd.Timestamp.now().isoformat(),
                "n_symbols": N_SYMBOLS,
                "n_rows_per_symbol": N_ROWS_PER_SYMBOL,
            }
            for r in results
        ]
    )

    # 保存为 CSV（供本书制表和正文引用）
    csv_path = RESULTS_DIR / f"{filename_prefix}_{scale.lower()}.csv"
    df.write_csv(csv_path)

    # 显示文字：📁 结果已保存至：`{display_path(csv_path)}`
    print(f"\n📁 Results saved to: {display_path(csv_path)}")
    return csv_path


# =============================================================================
# 打印配置（仅当 BENCHMARK_VERBOSE=1 或作为主程序运行时）
# =============================================================================


def print_config() -> None:
    # 中文说明
    # 打印当前基准测试配置。
    """Print current benchmark configuration."""
    # 显示文字：📊 规模：`{ACTIVE_SCALE}`（目标内存用量：`{scale_cfg['target_memory']}`）
    print(f"📊 Scale: {ACTIVE_SCALE} ({scale_cfg['target_memory']} target)")
    # 显示文字：OHLCV：`{N_SYMBOLS}` 个标的 × `{N_ROWS_PER_SYMBOL:,}` 行/标的
    print(f"   OHLCV: {N_SYMBOLS} symbols × {N_ROWS_PER_SYMBOL:,} rows/symbol")
    # 显示文字：逐笔数据：`{N_TICKS_TRADES:,}` 笔成交，`{N_TICKS_QUOTES:,}` 条报价
    print(f"   Ticks: {N_TICKS_TRADES:,} trades, {N_TICKS_QUOTES:,} quotes")
    # 显示文字：计时运行次数：`{TIMING_RUNS}`
    print(f"   Timing runs: {TIMING_RUNS}")


# 仅在明确要求时才在导入模块时打印配置
if BENCHMARK_VERBOSE:
    print_config()
