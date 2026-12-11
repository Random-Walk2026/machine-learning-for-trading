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
# <a id="storage-benchmark-database-engines"></a>
#
# # 存储基准测试：数据库引擎
#
# **Docker 镜像**：`benchmark`
#
# > **需要 Docker**：本篇依赖 `benchmark` 环境和数据库服务。运行以下命令：
# > ```bash
# > docker compose --profile benchmark up -d timescaledb clickhouse questdb influxdb
# > docker compose --profile benchmark run --rm benchmark python 02_financial_data_universe/21_storage_benchmark_database.py
# > ```
#
# **主题**：用于金融时间序列且支持查询的数据库。
#
# <a id="database-categories"></a>
#
# ## 数据库分类
#
# | 类别 | 示例 | 特点 |
# |----------|----------|-----------------|
# | **嵌入式** | SQLite、DuckDB、ArcticDB | 进程内运行，无需服务器 |
# | **时间序列服务器** | ClickHouse、QuestDB、TimescaleDB | 面向生产规模，需要 Docker |
# | **通用数据库** | PostgreSQL、InfluxDB | 用于基准比较 |
# | **高频交易专用** | kdb+/PyKX | 交易行业的标准工具 |
#
# <a id="operations-benchmarked"></a>
#
# ## 参与测试的操作
#
# 1. **写入**——批量插入性能。
# 2. **读取**——全表扫描。
# 3. **范围查询**——查询 7 天的时间窗口（回测工作流程）。
# 4. **OHLCV 聚合**——将分钟行情重采样为日行情。
# 5. **ASOF 连接**——将成交与当时对应的报价对齐，这是市场微观结构分析的关键步骤。
#
# <a id="timing-policy"></a>
#
# ## 计时规则
#
# 每个引擎遵循同一套规则。按不同规则测得的结果不能放到同一张图上比较，因此在这里统一说明，并由 `time_write` 和 `time_read` 辅助函数执行，不在每次调用时单独指定参数。
#
# - **写入**（`time_write`）：每次测试新建一张表，不预热，只写一次。每份数据实际只批量加载一次，我们计时的就是这次操作。重复执行会在只追加的引擎中产生重复行，或者需要先清理，而清理本不属于写入操作。
# - **写入柱代表客户端实际付出的时间，不同客户端的工作有差异。** SQLite、DuckDB、ClickHouse 和 kdb+ 可整块接收面板，分别采用 `to_sql`、扫描 Parquet、`insert_df` 和 `set`。PostgreSQL 与 TimescaleDB 必须为 `execute_values` 将每一行构造成 Python 元组，InfluxDB 的行协议则每行要一个 `Point`。构造对象是使用这些接口必付的成本，所以计入写入时间；这三个引擎也分别测量并打印该部分的耗时占比，汇总于图表上方的表格。三个数字只代表*显式*构造行的开销。所有客户端都会进行转换和序列化：`to_sql` 仍要准备和绑定每一行，`insert_df` 仍要序列化数据帧。这些内部步骤无法从外面单独测量，因此没有单独标注占比，并不表示整根柱子的时间都花在引擎内部。每根写入柱都应解读为“经由这个引擎的 Python 客户端写入此面板的总成本”，不能视为引擎自身的摄取速率。
# - **持久化在计时范围内。** PostgreSQL 和 TimescaleDB 同步提交，刷盘成本计入调用耗时。QuestDB（ILP 加 WAL）和 InfluxDB 在数据可查询之前就会确认接收，因此在计时调用*内部*用 `wait_until_rows_visible` 轮询到首次可读为止。一切写入都在同一事件发生时停止计时：数据已持久化，且可读回。
# - **读取、聚合与连接**（`time_read`）：先进行一次不计时的预热，再取 `TIMING_RUNS` 次运行的平均值。**这些都是热缓存结果**，操作系统的页缓存和各服务器的缓冲池都已预热，对有缓存的引擎都有利。客户端不能清空服务端缓存，所以若在这里称作“冷读”，嵌入式引擎是冷的而服务器仍是热的，既不是真正的冷读，也无法比较。统一测量热读切实可行，§2.4 报告这些数据时也明确交代了这一点。
# - **每次读取都精确核对**预期行数。下面的每条查询都具有确定性，在运行前就已知道正确行数，少量偏差也是错误。否则，悄悄截断结果的查询反而会在图上创下最快纪录。
#
# <a id="what-the-size-column-does-and-does-not-mean"></a>
#
# ## 如何解读存储大小一列
#
# 磁盘占用和计时不同，各引擎只暴露自己的统计口径，所以此处**无法**统一测量。大小一列表示“这个引擎报告自己使用了多少空间”，不能在相同口径下据此比较压缩比：
#
# | 引擎 | 数据来源 | 计入的内容 |
# |--------|-------------|--------|
# | SQLite / DuckDB | 文件的磁盘大小 | 数据库文件 |
# | ClickHouse | `system.parts.bytes_on_disk` | **压缩后**的数据分片 |
# | QuestDB | `table_storage().diskSize` | 整张表在磁盘上占用的全部空间 |
# | PostgreSQL / TimescaleDB | `pg_total_relation_size` / `hypertable_size` | 表**加索引**；对于超表还包括所有数据块 |
# | InfluxDB | *未提供* | 客户端 API 不报告单个 bucket 的大小，所以留空，不能记为 0 |
#
# 把 ClickHouse 的压缩数据分片与 PostgreSQL 的表加索引总量相比，不能说明压缩性能。文件格式笔记本 `20_storage_benchmark_file` 才是按同一口径对各候选方案测量大小、可直接横向比较的地方。
#
# <a id="quick-start"></a>
#
# ## 快速开始
#
# ```bash
# # Embedded engines only. DuckDB and SQLite need nothing beyond the base install.
# uv run python 02_financial_data_universe/21_storage_benchmark_database.py
#
# # With the server engines as well, from the host (compose publishes their ports)
# docker compose --profile databases up -d timescaledb postgres clickhouse questdb influxdb
# uv run --extra db-benchmark python 02_financial_data_universe/21_storage_benchmark_database.py
# ```
#
# <!-- ml4t-zh-fence:13a739d12d932c75 -->
# **代码注释（中文对照）**
#
# - 第 1 行：只测嵌入式引擎。DuckDB 和 SQLite 在基础安装之外无需额外组件。
# - 第 4 行：从宿主机运行，一并测试服务端引擎（Compose 会将其端口映射到宿主机）
# <!-- /ml4t-zh-fence -->
#
# `db-benchmark` 可选依赖集也包含 ArcticDB，而 ArcticDB 既不发布 Linux ARM64 的 wheel，也不发布源码分发包。ARM64 上安装就会失败，还轮不到笔记本中的可选导入逻辑跳过它。在该平台应使用前面的 Docker 方案，`benchmark` 镜像提供服务器客户端，同时不含 ArcticDB。
#
# 规模由下方的 `BENCHMARK_SCALE` 参数决定。它不是在此处通过环境变量配置的：参数单元的下一个单元会先将参数写回环境，再由 `utils.storage_benchmarks` 读取。即使在命令前加上 `BENCHMARK_SCALE=...`，也会在任何组件读取之前被覆盖。要调整规模，可改参数单元，或者像 CI 那样用 Papermill 注入参数。
#
# 无论最终哪些引擎有响应，靠近末尾的覆盖情况报告都会列出哪些引擎产生了本页的数据、哪些没有。

# %% [markdown]
# <a id="setup"></a>
#
# ## 环境设置

# %%
# 中文说明
# 存储基准测试：比较适用于金融时间序列的数据库引擎。
"""Storage Benchmark — Database engine comparison for financial time-series."""

import contextlib
import gc
import json
import os
import shutil
import sqlite3
import subprocess
import time as time_module
import urllib.parse
import urllib.request
from datetime import UTC, timedelta
from pathlib import Path

# %% [markdown]
# <a id="declared-parameters"></a>
#
# ### 声明参数
#
# `BENCHMARK_SCALE` 用于选择面板规模。§2.4 引用的是生产运行采用的规模，CI 通过 Papermill 将其改为小规模。每个报告数值的单元都会同时报告生成该数值时使用的规模，因此从本页摘取的数字也自带规模信息。
#
# `RANGE_QUERY_SHARE` 指定范围查询应选取的记录占整个面板的比例。之所以采用比例，是因为面板覆盖的日历跨度会随规模增大。固定的 7 天窗口会选中大面板的五分之一，却会选中小面板的*全部*记录，使图中的范围查询在小规模下悄然变成又一次全表扫描。
#
# `LOG_AXIS_RATIO` 指定子图横轴切换为对数刻度的跨度阈值。判断是否达到阈值时，按本次实际绘制的各条形所代表的数值测量跨度，不沿用以往运行的结果。

# %% tags=["parameters"]
BENCHMARK_SCALE = "L"
RANGE_QUERY_SHARE = 0.2
LOG_AXIS_RATIO = 10.0

# %% [markdown]
# `utils.storage_benchmarks` 在导入时从环境中读取规模，因而要在导入前设置环境变量，不能等到之后再向函数传参。

# %%
os.environ["BENCHMARK_SCALE"] = BENCHMARK_SCALE

import pandas as pd
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from utils.paths import display_path, get_output_dir
from utils.storage_benchmarks import (
    ACTIVE_SCALE,
    BENCHMARK_DIR,
    DB_CONFIG,
    N_ROWS_PER_SYMBOL,
    N_SYMBOLS,
    N_TICKS_QUOTES,
    N_TICKS_TRADES,
    TIMING_RUNS,
    WAL_FLUSH_TIMEOUT,
    BenchmarkResult,
    estimate_memory_mb,
    force_materialize_pandas,
    force_materialize_polars,
    generate_ohlcv_data,
    generate_tick_data,
    get_scale_config,
    save_benchmark_results,
    save_chart,
    time_read,
    time_write,
    validate_result,
    wait_until_rows_visible,
)
from utils.style import COLORS, show_plotly_with_alt

# %%
OUTPUT_DIR = get_output_dir(2, "storage_benchmark")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# <a id="check-available-databases"></a>
#
# ## 检查可用的数据库

# %%
benchmark_status = {
    # 嵌入式数据库（安装了相应包就可使用）
    "SQLite": {"expected": True, "tested": False, "category": "embedded"},
    # 下方直接导入 DuckDB。如果缺失，就抛出异常，避免悄悄降低本次比较的标准。
    "DuckDB": {"expected": True, "tested": False, "category": "embedded"},
    "ArcticDB": {"expected": False, "tested": False, "category": "embedded"},
    # 服务端数据库（需要 Docker）
    "ClickHouse": {"expected": True, "tested": False, "category": "server"},
    "QuestDB": {"expected": True, "tested": False, "category": "server"},
    "TimescaleDB": {"expected": True, "tested": False, "category": "server"},
    "InfluxDB": {"expected": True, "tested": False, "category": "server"},
    "PostgreSQL": {"expected": True, "tested": False, "category": "server"},
    "kdb+/PyKX": {"expected": False, "tested": False, "category": "hft"},
}

print("=" * 70)
# 显示文字：数据库基准测试——规模：`{ACTIVE_SCALE}`
print(f"DATABASE BENCHMARK - Scale: {ACTIVE_SCALE}")
print("=" * 70)

# %% [markdown]
# <a id="which-engines-are-present"></a>
#
# ### 当前有哪些引擎
#
# `benchmark`（ARM64）与 `benchmark-full`（x86）两个镜像都附带 DuckDB，Python 自带 SQLite，因此两者应始终可用；没有 DuckDB 时笔记本会停止，而不会悄悄略过。ArcticDB 只支持 x86，包含在 `benchmark-full` 中；所在环境没有时就如实标注缺席。

# %%
try:
    import duckdb  # noqa: F401
except ImportError as exc:
    raise ImportError(
        "DuckDB is not available in the current image.\n"
        "This notebook runs in the `benchmark` image:\n"
        "  docker compose --profile benchmark run --rm benchmark \\\n"
        "      python 02_financial_data_universe/21_storage_benchmark_database.py"
    ) from exc

# 显示文字：### 嵌入式数据库
print("\n### Embedded Databases")
# 显示文字：[OK] DuckDB：可用
print("[OK] DuckDB: Available")
# 显示文字：[OK] SQLite：可用（内置）
print("[OK] SQLite: Available (built-in)")

# %% [markdown]
# 下方 ArcticDB 的异常处理捕获 `Exception`，而不只捕获 `ImportError`。即使已经安装，如果不能运行，ArcticDB 也可能抛出另一种异常，例如 protobuf 不受支持时抛出 `NotImplementedError`。如果只捕获 `ImportError`，整个笔记本就会停下。可选引擎无论以何种方式不可用，都应允许跳过，没安装只是其中一种情形。

# %%
try:
    import arcticdb as adb

    HAS_ARCTICDB = True
    benchmark_status["ArcticDB"]["expected"] = True
    # 显示文字：[OK] ArcticDB：可用
    print("[OK] ArcticDB: Available")
except Exception as exc:
    HAS_ARCTICDB = False
    # 显示文字：○ ArcticDB：不可用，跳过（`{type(exc).__name__}`：`{exc}`）
    print(f"○ ArcticDB: unavailable, skipping ({type(exc).__name__}: {exc})")

# %%
# === 检查服务端数据库 ===
# 显示文字：### 服务端数据库（需要 Docker）
print("\n### Server Databases (Docker required)")

# ClickHouse
try:
    import clickhouse_connect

    ch_client = clickhouse_connect.get_client(
        host=DB_CONFIG["clickhouse"]["host"], port=DB_CONFIG["clickhouse"]["port"]
    )
    ch_client.query("SELECT 1")
    HAS_CLICKHOUSE = True
    # 显示文字：[OK] ClickHouse：可用
    print("[OK] ClickHouse: Available")
except Exception:
    HAS_CLICKHOUSE = False
    # 显示文字：[FAIL] ClickHouse：不可用（请启动 Docker）
    print("[FAIL] ClickHouse: Not available (start Docker)")

# QuestDB
try:
    urllib.request.urlopen(
        f"http://{DB_CONFIG['questdb']['host']}:{DB_CONFIG['questdb']['http_port']}/exec?query=SELECT%201",
        timeout=2,
    )
    HAS_QUESTDB = True
    # 显示文字：[OK] QuestDB：可用
    print("[OK] QuestDB: Available")
except Exception:
    HAS_QUESTDB = False
    # 显示文字：[FAIL] QuestDB：不可用（请启动 Docker）
    print("[FAIL] QuestDB: Not available (start Docker)")

# %%
# 检查 TimescaleDB 和 InfluxDB 是否可用
try:
    import psycopg2

    ts_conn = psycopg2.connect(
        host=DB_CONFIG["timescaledb"]["host"],
        port=DB_CONFIG["timescaledb"]["port"],
        user=DB_CONFIG["timescaledb"]["user"],
        password=DB_CONFIG["timescaledb"]["password"],
        database=DB_CONFIG["timescaledb"]["database"],
        connect_timeout=2,
    )
    ts_conn.close()
    HAS_TIMESCALEDB = True
    # 显示文字：[OK] TimescaleDB：可用
    print("[OK] TimescaleDB: Available")
except Exception:
    HAS_TIMESCALEDB = False
    # 显示文字：[FAIL] TimescaleDB：不可用（请启动 Docker）
    print("[FAIL] TimescaleDB: Not available (start Docker)")

# InfluxDB
try:
    from influxdb_client import InfluxDBClient

    influx_test = InfluxDBClient(
        url=f"http://{DB_CONFIG['influxdb']['host']}:{DB_CONFIG['influxdb']['port']}",
        token=DB_CONFIG["influxdb"]["token"],
        org=DB_CONFIG["influxdb"]["org"],
        timeout=2000,
    )
    HAS_INFLUXDB = bool(influx_test.ready())
    influx_test.close()
    del influx_test
    if HAS_INFLUXDB:
        # 显示文字：[OK] InfluxDB：可用
        print("[OK] InfluxDB: Available")
    else:
        # 显示文字：[FAIL] InfluxDB：尚未就绪
        print("[FAIL] InfluxDB: Not ready")
except Exception:
    HAS_INFLUXDB = False
    # 显示文字：[FAIL] InfluxDB：不可用（请启动 Docker）
    print("[FAIL] InfluxDB: Not available (start Docker)")

# %%
# 原生 PostgreSQL（独立于 TimescaleDB）
try:
    import psycopg2

    pg_conn_check = psycopg2.connect(
        host=DB_CONFIG["postgres"]["host"],
        port=DB_CONFIG["postgres"]["port"],
        user=DB_CONFIG["postgres"]["user"],
        password=DB_CONFIG["postgres"]["password"],
        database=DB_CONFIG["postgres"]["database"],
        connect_timeout=2,
    )
    pg_conn_check.close()
    HAS_POSTGRES = True
    # 显示文字：[OK] PostgreSQL：可用
    print("[OK] PostgreSQL: Available")
except Exception:
    HAS_POSTGRES = False
    # 显示文字：[FAIL] PostgreSQL：不可用（请启动 Docker）
    print("[FAIL] PostgreSQL: Not available (start Docker)")

# %% [markdown]
# <a id="kdb-via-pykx-in-ipc-mode"></a>
#
# ### 通过 PyKX 以 IPC 模式使用 kdb+
#
# 先查找 q 可执行文件和许可证，*然后*才导入 PyKX，这个顺序至关重要。切勿在无许可证模式下导入 PyKX（`PYKX_UNLICENSED=1`）。一旦这样导入，进程就会进入不正常的状态，之后执行 NumPy 运算竟会出现段错误；实际崩溃发生在 `generate_ohlcv_data` 中，离罪魁祸首的导入语句很远，很容易误判为数据问题。没有许可证就无法测试，所以程序完全不导入 PyKX，跳过 kdb+。

# %%
HAS_PYKX = False
Q_BINARY: Path | None = None

# 在多个位置查找 q 可执行文件（宿主机安装路径或 Docker 挂载点）
Q_BINARY_LOCATIONS = [
    Path.home() / ".kx" / "bin" / "q",  # 标准位置
    Path("/opt/kx/bin/q"),  # 备用系统位置
]
KX_LICENSE_DIRS = [Path.home() / ".pykx", Path.home() / ".kx"]

for q_path in Q_BINARY_LOCATIONS:
    if q_path.exists() and q_path.is_file():
        Q_BINARY = q_path
        break

KX_LICENSE_FILE = next(
    (d / f for d in KX_LICENSE_DIRS for f in ("kc.lic", "k4.lic") if (d / f).exists()), None
)

if Q_BINARY is None or KX_LICENSE_FILE is None:
    # 显示文字：○ PyKX/kdb+：可选组件（未配置），跳过，不报告测试结果
    print("○ PyKX/kdb+: Optional (not configured) — skipping, no result will be claimed")
    if Q_BINARY is None:
        print("    → Get a free personal edition: https://kx.com/kdb-personal-edition-download/")
        # 显示文字：→ 将 q 可执行文件安装到：`{display_path(Q_BINARY_LOCATIONS[0])}`
        print(f"    → Install the q binary to: {display_path(Q_BINARY_LOCATIONS[0])}")
    if KX_LICENSE_FILE is None:
        # 显示文字：→ 将许可证文件（kc.lic）放在：`{display_path(KX_LICENSE_DIRS[0])}`
        print(f"    → Place the licence file (kc.lic) in: {display_path(KX_LICENSE_DIRS[0])}")
else:
    try:
        # q 根据 QLIC 查找许可证，文件仅仅存在于磁盘上并不够。缺少这项配置时，q 进程启动后会因“no license loaded”（未加载许可证）而退出。
        os.environ["QLIC"] = str(KX_LICENSE_FILE.parent)
        import pykx as kx

        HAS_PYKX = True
        benchmark_status["kdb+/PyKX"]["expected"] = True
        # 显示文字：[OK] PyKX/kdb+ `{kx.__version__}`：可用（IPC 模式，许可证 `{display_path(KX_LICENSE_FILE)}`）
        print(
            f"[OK] PyKX/kdb+ {kx.__version__}: Available "
            f"(IPC mode, licence {display_path(KX_LICENSE_FILE)})"
        )
    except Exception as exc:
        # 与 ArcticDB 一样，可选引擎即使存在，也可能不可用。无论抛出什么异常，都不应中止整个测试。
        # 显示文字：○ PyKX/kdb+：不可用，跳过（`{type(exc).__name__}`：`{exc}`）
        print(f"○ PyKX/kdb+: unavailable, skipping ({type(exc).__name__}: {exc})")

# %% [markdown]
# `expected` 标记本章原计划比较的引擎，`available` 标记通过本机可用性检查的引擎。这是两个不同的问题。如果混为一谈，在未启动 Docker 的笔记本电脑上运行，就会报告五项失败。下面的三项计数和末尾的覆盖情况报告都从状态表读出，不是写死的常量；要增加引擎，大部分工作只是扩充这张表。

# %%
AVAILABILITY = {
    "SQLite": True,
    "DuckDB": True,
    "ArcticDB": HAS_ARCTICDB,
    "ClickHouse": HAS_CLICKHOUSE,
    "QuestDB": HAS_QUESTDB,
    "TimescaleDB": HAS_TIMESCALEDB,
    "InfluxDB": HAS_INFLUXDB,
    "PostgreSQL": HAS_POSTGRES,
    "kdb+/PyKX": HAS_PYKX,
}
assert set(AVAILABILITY) == set(benchmark_status), (
    "every engine in the status table needs an availability flag"
)
for _engine, _is_available in AVAILABILITY.items():
    benchmark_status[_engine]["available"] = _is_available

n_embedded = sum(v["available"] for v in benchmark_status.values() if v["category"] == "embedded")
n_servers = sum(v["available"] for v in benchmark_status.values() if v["category"] == "server")
n_hft = sum(v["available"] for v in benchmark_status.values() if v["category"] == "hft")

# 显示文字：[OK] 可用数据库：嵌入式 `{n_embedded}` 个、服务端 `{n_servers}` 个、高频交易专用 `{n_hft}` 个
print(f"\n[OK] {n_embedded} embedded + {n_servers} server + {n_hft} HFT database(s) available")

if n_servers == 0:
    # 显示文字：[WARN] 没有服务端数据库。请启动 Docker 容器：
    print("\n[WARN]  No server databases. Start Docker containers:")
    # 显示文字：启动数据库容器的命令：docker compose --profile benchmark up -d timescaledb clickhouse questdb influxdb postgres
    print(
        "   docker compose --profile benchmark up -d timescaledb clickhouse questdb influxdb postgres"
    )

# %% [markdown]
# <a id="generate-test-data"></a>
#
# ## 生成测试数据

# %%
scale_cfg = get_scale_config(ACTIVE_SCALE)
# 显示文字：内存占用目标：`{scale_cfg['target_memory']}`
print(f"\nTarget: {scale_cfg['target_memory']} in-memory")
# 显示文字：OHLCV：`{N_SYMBOLS}` 个证券 × 每个 `{N_ROWS_PER_SYMBOL:,}` 行
print(f"OHLCV: {N_SYMBOLS} symbols × {N_ROWS_PER_SYMBOL:,} rows/symbol")
# 显示文字：逐笔数据：`{N_TICKS_TRADES:,}` 笔成交，`{N_TICKS_QUOTES:,}` 条报价
print(f"Tick: {N_TICKS_TRADES:,} trades, {N_TICKS_QUOTES:,} quotes")

# 显示文字：=== 生成合成数据 ===
print("\n=== Generating synthetic data ===\n")

# 生成 OHLCV 数据
ohlcv_df = generate_ohlcv_data(n_symbols=N_SYMBOLS, n_rows=N_ROWS_PER_SYMBOL)
total_rows = len(ohlcv_df)
memory_mb = estimate_memory_mb(ohlcv_df)
# 显示文字：OHLCV 数据：`{total_rows:,}` 行（`{memory_mb:.2f}` MB）
print(f"OHLCV data: {total_rows:,} rows ({memory_mb:.2f} MB)")

# 生成用于 ASOF 连接的逐笔数据
trades_df, quotes_df = generate_tick_data(
    n_trades=N_TICKS_TRADES, n_quotes=N_TICKS_QUOTES, n_symbols=N_SYMBOLS
)
# 显示文字：逐笔数据：`{len(trades_df):,}` 笔成交，`{len(quotes_df):,}` 条报价
print(f"Tick data: {len(trades_df):,} trades, {len(quotes_df):,} quotes")

# 生成 pandas 版本（部分工具需要 pandas）
ohlcv_pandas = ohlcv_df.to_pandas()
trades_pandas = trades_df.to_pandas()
quotes_pandas = quotes_df.to_pandas()

# 汇集结果
results: list[BenchmarkResult] = []

# %% [markdown]
# <a id="measuring-the-row-construction-that-is-written-out"></a>
#
# ### 单独测量显式逐行构造对象的成本
#
# PostgreSQL、TimescaleDB 和 InfluxDB 的客户端接口每行都需要一个 Python 对象，构造对象是写入成本的一部分，应算进写入时间。另一方面，构造步骤本身是独立的表达式，因此可以单独计时，下面的辅助函数正是为此而写。测得的只是这三个客户端各自所占时间的下界：客户端接收对象后仍要转换、序列化；直接接收数据帧的客户端也同样有这些开销。本篇并未单独测量这些内部开销。

# %%
client_side_build: dict[str, float] = {}


def measure_row_build(engine: str, build) -> float:
    # 中文说明
    # 单独测量一个引擎在客户端构造各行对象所用的时间。
    """Time an engine's client-side row construction in isolation."""
    gc.collect()
    started = time_module.perf_counter()
    rows = build()
    elapsed = time_module.perf_counter() - started
    del rows
    gc.collect()
    client_side_build[engine] = elapsed
    return elapsed


def report_row_build(engine: str, write_seconds: float) -> None:
    # 中文说明
    # 打印一个引擎在客户端构造各行对象所占的写入时间比例。
    """Print an engine's client-side share of its own write time."""
    build_seconds = client_side_build[engine]
    # 显示文字：客户端构造各行：`{build_seconds:.3f}` 秒，占写入总时间 `{write_seconds:.3f}` 秒的 `{build_seconds / write_seconds:.0%}`
    print(
        f"  Client-side row building: {build_seconds:.3f}s of the {write_seconds:.3f}s "
        f"write ({build_seconds / write_seconds:.0%})"
    )


# %% [markdown]
# <a id="benchmark-windows"></a>
#
# ## 基准测试的时间窗口
#
# 下面所有引擎都复用两个派生量，以便回答*相同*的问题，并用同一个预期行数验证结果：
#
# - **范围查询**取面板开头的一段交易日，这是回测会依次访问的区间。窗口按面板比例确定，而不固定日历天数，因为面板覆盖范围随规模而变化。7 个日历日在大面板里只占五分之一，却会覆盖整个小面板。若范围查询选中每一行，它其实就是换了名字的全表扫描：读者看见两幅子图，却无从知道测的是同一条查询。按比例确定窗口可以在不同规模下保留同样的问题，下面的单元会打印最终实际选中的比例。
# - **聚合**将分钟行情重采样为**日行情**。所有引擎都按日分组；若有的对分钟数据仍按分钟分组，基本就是原样返回，而其余引擎确实缩减了行数，结果便无法比较。

# %%
session_first_ts = (
    ohlcv_df.group_by(pl.col("timestamp").dt.date().alias("session"))
    .agg(pl.col("timestamp").min().alias("first_ts"))
    .sort("session")["first_ts"]
    .to_list()
)
n_sessions = len(session_first_ts)
range_sessions = max(1, round(RANGE_QUERY_SHARE * n_sessions))

range_start = ohlcv_df["timestamp"].min()
if range_sessions < n_sessions:
    range_end = session_first_ts[range_sessions]
else:
    range_end = ohlcv_df["timestamp"].max() + timedelta(minutes=1)

range_expected_rows = ohlcv_df.filter(
    (pl.col("timestamp") >= range_start) & (pl.col("timestamp") < range_end)
).height
range_share = range_expected_rows / total_rows
agg_expected_rows = ohlcv_df.select(
    pl.struct("symbol", pl.col("timestamp").dt.truncate("1d")).n_unique()
).item()

# 显示文字：面板跨越 `{n_sessions}` 个交易日：`{range_start}` → `{ohlcv_df['timestamp'].max()}`
print(f"Panel spans {n_sessions} trading sessions: {range_start} → {ohlcv_df['timestamp'].max()}")
# 显示文字：范围查询：取 `{n_sessions}` 个交易日中的前 `{range_sessions}` 个，`{range_start}` ≤ timestamp < `{range_end}` → `{range_expected_rows:,}` 行（占面板的 `{range_share:.1%}`）
print(
    f"Range query  : first {range_sessions} of {n_sessions} sessions, "
    f"{range_start} ≤ timestamp < {range_end} "
    f"→ {range_expected_rows:,} rows ({range_share:.1%} of panel)"
)
# 显示文字：聚合：分钟行情 → `{agg_expected_rows:,}` 根日线
print(f"Aggregation  : minute bars → {agg_expected_rows:,} daily bars")
if range_sessions >= n_sessions:
    # 显示文字：[WARN] 当前规模下面板长度只够一个窗口，因此范围查询读取所有行，其子图与全表扫描重复。
    print(
        "  [WARN] The panel is only one window wide at this scale, so the range query "
        "reads every row and its chart panel repeats the full scan."
    )

# %% [markdown]
# ---
# <a id="part-1-embedded-databases"></a>
#
# # 第一部分：嵌入式数据库
# ---

# %% [markdown]
# <a id="sqlite-embedded-rdbms"></a>
#
# ## SQLite（嵌入式关系数据库）
#
# SQLite 是嵌入式关系数据库：
# - 符合 ACID 要求，整个数据库保存在一个文件中。
# - 适合事务型工作负载（OLTP）。
# - 对分析查询的优化有限。
# - 无原生 ASOF 连接。

# %%
print("\n" + "=" * 70)
print("SQLITE BENCHMARK")
print("=" * 70)

benchmark_status["SQLite"]["tested"] = True
sqlite_path = BENCHMARK_DIR / f"ohlcv_{ACTIVE_SCALE.lower()}.db"


# 写入
def write_sqlite():
    if sqlite_path.exists():
        sqlite_path.unlink()
    with contextlib.closing(sqlite3.connect(sqlite_path)) as conn:
        ohlcv_pandas.to_sql("ohlcv", conn, if_exists="replace", index=False)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_symbol_timestamp ON ohlcv(symbol, timestamp)")


write_time, _ = time_write(write_sqlite)
sqlite_size = sqlite_path.stat().st_size
results.append(BenchmarkResult("SQLite", "write", write_time, sqlite_size, total_rows))

# %% [markdown]
# <a id="sqlite-read-and-aggregation"></a>
#
# ### SQLite 的读取与聚合


# %%
def read_sqlite():
    with contextlib.closing(sqlite3.connect(sqlite_path)) as conn:
        df = pd.read_sql("SELECT * FROM ohlcv", conn)
    return force_materialize_pandas(df)


read_time, sqlite_result = time_read(read_sqlite)
validate_result(sqlite_result, total_rows, "SQLite read")
results.append(BenchmarkResult("SQLite", "read", read_time, sqlite_size, total_rows))

# %% [markdown]
# <a id="sqlite-range-query"></a>
#
# ### SQLite 范围查询
#
# SQLite 将时间戳存为 ISO-8601 文本，可按字典序排序，因此下面的字符串上下界可利用覆盖索引 `(symbol, timestamp)`。


# %%
SQLITE_TS_FMT = "%Y-%m-%d %H:%M:%S"


def sqlite_range_query():
    with contextlib.closing(sqlite3.connect(sqlite_path)) as conn:
        df = pd.read_sql(
            "SELECT * FROM ohlcv WHERE timestamp >= ? AND timestamp < ?",
            conn,
            params=(range_start.strftime(SQLITE_TS_FMT), range_end.strftime(SQLITE_TS_FMT)),
        )
    return force_materialize_pandas(df)


range_time, sqlite_range = time_read(sqlite_range_query)
validate_result(sqlite_range, range_expected_rows, "SQLite range query")
results.append(BenchmarkResult("SQLite", "range_query", range_time, 0, len(sqlite_range)))

# %% [markdown]
# <a id="sqlite-ohlcv-aggregation"></a>
#
# ### SQLite OHLCV 聚合
#
# 按时间排序后，`open` 是交易时段的第一个价格，`close` 是最后一个价格。取 `MIN(open)` 和 `MAX(close)` 算出的是不同的统计量，不能作为开盘价和收盘价。SQLite 没有 `first`、`last` 聚合函数，因此计算 OHLCV 需要窗口函数。相比原生支持 `first`、`last` 的引擎，这会多花时间，而这一开销也正是回答“用 SQLite 执行此项聚合需要多久”时该计入的成本。


# %%
def sqlite_aggregation():
    with contextlib.closing(sqlite3.connect(sqlite_path)) as conn:
        query = """
            SELECT DISTINCT symbol, date(timestamp) as bar_date,
                   FIRST_VALUE(open) OVER w as open,
                   MAX(high) OVER w as high,
                   MIN(low) OVER w as low,
                   LAST_VALUE(close) OVER w as close,
                   SUM(volume) OVER w as volume
            FROM ohlcv
            WINDOW w AS (
                PARTITION BY symbol, date(timestamp) ORDER BY timestamp
                ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING
            )
        """
        return pd.read_sql(query, conn)


agg_time, agg_result = time_read(sqlite_aggregation)
validate_result(agg_result, agg_expected_rows, "SQLite aggregation")
results.append(BenchmarkResult("SQLite", "aggregation", agg_time, 0, len(agg_result)))

# 显示文字：SQLite：`{sqlite_size / 1000000.0:.1f}` MB
print(f"\nSQLite: {sqlite_size / 1e6:.1f} MB")
# 显示文字：写入：`{write_time:.3f}` 秒（`{total_rows / write_time / 1000000.0:.2f}` 百万行/秒）
print(f"  Write: {write_time:.3f}s ({total_rows / write_time / 1e6:.2f}M rows/s)")
# 显示文字：读取：`{read_time:.3f}` 秒（`{total_rows / read_time / 1000000.0:.2f}` 百万行/秒）
print(f"  Read:  {read_time:.3f}s ({total_rows / read_time / 1e6:.2f}M rows/s)")
# 显示文字：范围查询：`{range_time:.3f}` 秒（`{len(sqlite_range):,}` 行）
print(f"  Range query: {range_time:.3f}s ({len(sqlite_range):,} rows)")
# 显示文字：聚合：`{agg_time:.3f}` 秒（`{len(agg_result):,}` 根日线）
print(f"  Aggregation: {agg_time:.3f}s ({len(agg_result):,} daily bars)")
# 显示文字：说明：无原生 ASOF 连接
print("  Note: No native ASOF join")

# %% [markdown]
# <a id="duckdb-embedded-analytics"></a>
#
# ## DuckDB（嵌入式分析引擎）
#
# DuckDB 专为分析型负载（OLAP）设计：
# - 列式存储，向量化执行。
# - 原生支持 ASOF 连接（v1.1+）。
# - 支持从 Parquet 零拷贝读取。
# - 数据量超过内存时仍可通过外存处理。

# %%
print("\n" + "=" * 70)
print("DUCKDB BENCHMARK")
print("=" * 70)

benchmark_status["DuckDB"]["tested"] = True
duckdb_path = BENCHMARK_DIR / f"ohlcv_{ACTIVE_SCALE.lower()}.duckdb"
parquet_path = BENCHMARK_DIR / f"ohlcv_{ACTIVE_SCALE.lower()}.parquet"

# 保存为 Parquet，采用 DuckDB 推荐的工作方式
ohlcv_df.write_parquet(parquet_path)


# 写入 DuckDB 原生存储
def write_duckdb():
    if duckdb_path.exists():
        duckdb_path.unlink()
    conn = duckdb.connect(str(duckdb_path))
    conn.execute("CREATE TABLE ohlcv AS SELECT * FROM read_parquet(?)", [str(parquet_path)])
    conn.close()


write_time, _ = time_write(write_duckdb)
duckdb_size = duckdb_path.stat().st_size
results.append(BenchmarkResult("DuckDB", "write", write_time, duckdb_size, total_rows))


# 读取
def read_duckdb():
    conn = duckdb.connect(str(duckdb_path), read_only=True)
    df = conn.execute("SELECT * FROM ohlcv").pl()
    conn.close()
    return force_materialize_polars(df)


read_time, duckdb_result = time_read(read_duckdb)
validate_result(duckdb_result, total_rows, "DuckDB read")
results.append(BenchmarkResult("DuckDB", "read", read_time, duckdb_size, total_rows))


# %%
# 范围查询
def duckdb_range_query():
    conn = duckdb.connect(str(duckdb_path), read_only=True)
    df = conn.execute(
        "SELECT * FROM ohlcv WHERE timestamp >= ? AND timestamp < ?", [range_start, range_end]
    ).pl()
    conn.close()
    return force_materialize_polars(df)


range_time, duckdb_range = time_read(duckdb_range_query)
validate_result(duckdb_range, range_expected_rows, "DuckDB range query")
results.append(BenchmarkResult("DuckDB", "range_query", range_time, 0, len(duckdb_range)))


# %%
# 聚合
def duckdb_aggregation():
    conn = duckdb.connect(str(duckdb_path), read_only=True)
    result = conn.execute("""
        SELECT symbol, date_trunc('day', timestamp) as bar_date,
               FIRST(open ORDER BY timestamp) as open, MAX(high) as high,
               MIN(low) as low, LAST(close ORDER BY timestamp) as close,
               SUM(volume) as volume
        FROM ohlcv GROUP BY symbol, bar_date ORDER BY symbol, bar_date
    """).pl()
    conn.close()
    return result


agg_time, agg_result = time_read(duckdb_aggregation)
validate_result(agg_result, agg_expected_rows, "DuckDB aggregation")
results.append(BenchmarkResult("DuckDB", "aggregation", agg_time, 0, len(agg_result)))

# ASOF 连接
trades_path = BENCHMARK_DIR / f"trades_{ACTIVE_SCALE.lower()}.parquet"
quotes_path = BENCHMARK_DIR / f"quotes_{ACTIVE_SCALE.lower()}.parquet"
trades_df.sort(["symbol", "timestamp"]).write_parquet(trades_path)
quotes_df.sort(["symbol", "timestamp"]).write_parquet(quotes_path)


def duckdb_asof():
    conn = duckdb.connect()
    result = conn.execute(f"""
        SELECT t.*, q.bid, q.ask, q.bid_size, q.ask_size
        FROM read_parquet('{trades_path}') t
        ASOF LEFT JOIN read_parquet('{quotes_path}') q
          ON t.symbol = q.symbol AND t.timestamp >= q.timestamp
    """).pl()
    conn.close()
    return result


asof_time, asof_result = time_read(duckdb_asof)
validate_result(asof_result, N_TICKS_TRADES, "DuckDB ASOF join")
results.append(BenchmarkResult("DuckDB", "asof_join", asof_time, 0, len(asof_result)))

# 显示文字：DuckDB：`{duckdb_size / 1000000.0:.1f}` MB
print(f"\nDuckDB: {duckdb_size / 1e6:.1f} MB")
# 显示文字：写入：`{write_time:.3f}` 秒（`{total_rows / write_time / 1000000.0:.2f}` 百万行/秒）
print(f"  Write: {write_time:.3f}s ({total_rows / write_time / 1e6:.2f}M rows/s)")
# 显示文字：读取：`{read_time:.3f}` 秒（`{total_rows / read_time / 1000000.0:.2f}` 百万行/秒）
print(f"  Read:  {read_time:.3f}s ({total_rows / read_time / 1e6:.2f}M rows/s)")
# 显示文字：范围查询：`{range_time:.3f}` 秒（`{len(duckdb_range):,}` 行）
print(f"  Range query: {range_time:.3f}s ({len(duckdb_range):,} rows)")
# 显示文字：聚合：`{agg_time:.3f}` 秒（`{len(agg_result):,}` 根日线）
print(f"  Aggregation: {agg_time:.3f}s ({len(agg_result):,} daily bars)")
# 显示文字：ASOF 连接：`{asof_time:.3f}` 秒（`{N_TICKS_TRADES / asof_time / 1000000.0:.2f}` 百万笔成交/秒）
print(f"  ASOF Join: {asof_time:.3f}s ({N_TICKS_TRADES / asof_time / 1e6:.2f}M trades/s)")

# %% [markdown]
# <a id="arcticdb-versioned-dataframes"></a>
#
# ## ArcticDB（带版本管理的 DataFrame）
#
# ArcticDB 专为带版本的时间序列存储而设计：
# - 堪称“DataFrame 的 Git”，可查看版本历史、回到过去的版本。
# - 针对金融时间序列优化。
# - 本地使用 LMDB 后端，云端支持 S3 和 Azure。
#
# ArcticDB 参加了读取和聚合测试，但未参加范围查询。它的服务端 `date_range` 过滤依赖日期时间*索引*，而规范面板把 `timestamp` 存在普通列中。若要下推过滤条件，就必须改动前面参与写入测试的布局。因此范围查询子图不列 ArcticDB，否则就等于专门为它计入其他引擎无需承担的客户端过滤开销。

# %%
if HAS_ARCTICDB:
    print("\n" + "=" * 70)
    print("ARCTICDB BENCHMARK")
    print("=" * 70)

    benchmark_status["ArcticDB"]["tested"] = True
    arctic_path = BENCHMARK_DIR / f"arctic_{ACTIVE_SCALE.lower()}"

    if arctic_path.exists():
        shutil.rmtree(arctic_path)

    ac = adb.Arctic(f"lmdb://{arctic_path}")
    lib = ac.get_library("benchmark", create_if_missing=True)

    def write_arctic():
        lib.write("ohlcv", ohlcv_pandas, prune_previous_versions=True)

    write_time, _ = time_write(write_arctic)
    arctic_size = sum(f.stat().st_size for f in arctic_path.rglob("*") if f.is_file())
    results.append(BenchmarkResult("ArcticDB", "write", write_time, arctic_size, total_rows))

    def read_arctic():
        df = lib.read("ohlcv").data
        return force_materialize_pandas(df)

    read_time, arctic_result = time_read(read_arctic, n_runs=min(2, TIMING_RUNS))
    validate_result(arctic_result, total_rows, "ArcticDB read")
    results.append(BenchmarkResult("ArcticDB", "read", read_time, arctic_size, total_rows))

    def arctic_aggregation():
        df = lib.read("ohlcv").data
        return (
            df.groupby(["symbol", pd.Grouper(key="timestamp", freq="D")])
            .agg(
                open=("open", "first"),
                high=("high", "max"),
                low=("low", "min"),
                close=("close", "last"),
                volume=("volume", "sum"),
            )
            .reset_index()
        )

    agg_time, agg_result = time_read(arctic_aggregation, n_runs=min(2, TIMING_RUNS))
    validate_result(agg_result, agg_expected_rows, "ArcticDB aggregation")
    results.append(BenchmarkResult("ArcticDB", "aggregation", agg_time, 0, len(agg_result)))

    # 显示文字：ArcticDB：`{arctic_size / 1000000.0:.1f}` MB
    print(f"\nArcticDB: {arctic_size / 1e6:.1f} MB")
    # 显示文字：写入：`{write_time:.3f}` 秒（`{total_rows / write_time / 1000000.0:.2f}` 百万行/秒）
    print(f"  Write: {write_time:.3f}s ({total_rows / write_time / 1e6:.2f}M rows/s)")
    # 显示文字：读取：`{read_time:.3f}` 秒（`{total_rows / read_time / 1000000.0:.2f}` 百万行/秒）
    print(f"  Read:  {read_time:.3f}s ({total_rows / read_time / 1e6:.2f}M rows/s)")
    # 显示文字：聚合：`{agg_time:.3f}` 秒（`{len(agg_result):,}` 根日线）
    print(f"  Aggregation: {agg_time:.3f}s ({len(agg_result):,} daily bars)")
    # 显示文字：说明：已启用版本管理（可回溯历史版本）
    print("  Note: Versioning enabled (time travel supported)")

    shutil.rmtree(arctic_path)
else:
    # 显示文字：已跳过 ArcticDB 基准测试；可通过 benchmark-full 镜像安装（仅支持 x86）。
    print("\nArcticDB benchmark skipped — install via the benchmark-full image (x86 only).")

# %% [markdown]
# ---
# <a id="part-2-server-databases-docker-required"></a>
#
# # 第二部分：服务端数据库（需要 Docker）
# ---

# %% [markdown]
# <a id="clickhouse-olap-analytics"></a>
#
# ## ClickHouse（OLAP 分析）
#
# ClickHouse 的强项包括：
# - 超大规模聚合（每秒数十亿行）。
# - 列式压缩（10–15 倍）。
# - 原生 ASOF JOIN。

# %%
if HAS_CLICKHOUSE:
    print("\n" + "=" * 70)
    print("CLICKHOUSE BENCHMARK")
    print("=" * 70)

    benchmark_status["ClickHouse"]["tested"] = True

    ch_client.command("DROP TABLE IF EXISTS ohlcv_benchmark")
    ch_client.command("""
        CREATE TABLE ohlcv_benchmark (
            timestamp DateTime64(3), symbol String,
            open Float64, high Float64, low Float64, close Float64,
            volume Int64, vwap Float64, num_trades Int32
        ) ENGINE = MergeTree()
        PARTITION BY toYYYYMM(timestamp) ORDER BY (symbol, timestamp)
    """)

    # 写入
    def write_clickhouse():
        ch_client.insert_df("ohlcv_benchmark", ohlcv_pandas)

    ch_write_time, _ = time_write(write_clickhouse)
    ch_size = (
        ch_client.query(
            "SELECT sum(bytes_on_disk) FROM system.parts WHERE table = 'ohlcv_benchmark'"
        ).result_set[0][0]
        or 0
    )
    results.append(BenchmarkResult("ClickHouse", "write", ch_write_time, ch_size, total_rows))

    # 读取
    def read_clickhouse():
        return ch_client.query_df("SELECT * FROM ohlcv_benchmark")

    ch_read_time, ch_result = time_read(read_clickhouse, n_runs=min(3, TIMING_RUNS))
    validate_result(ch_result, total_rows, "ClickHouse read")
    results.append(BenchmarkResult("ClickHouse", "read", ch_read_time, ch_size, total_rows))

# %%
if HAS_CLICKHOUSE:
    # 范围查询
    def clickhouse_range_query():
        return ch_client.query_df(
            "SELECT * FROM ohlcv_benchmark WHERE timestamp >= %(start)s AND timestamp < %(end)s",
            parameters={"start": range_start, "end": range_end},
        )

    ch_range_time, ch_range_result = time_read(clickhouse_range_query, n_runs=min(3, TIMING_RUNS))
    validate_result(ch_range_result, range_expected_rows, "ClickHouse range query")
    results.append(
        BenchmarkResult("ClickHouse", "range_query", ch_range_time, 0, len(ch_range_result))
    )

# %%
if HAS_CLICKHOUSE:
    # 聚合：与其他引擎一样按日分组。
    def clickhouse_ohlcv():
        return ch_client.query_df("""
            SELECT symbol, toStartOfDay(timestamp) as bar_time,
                   argMin(open, timestamp) as open, max(high) as high,
                   min(low) as low, argMax(close, timestamp) as close,
                   sum(volume) as volume
            FROM ohlcv_benchmark GROUP BY symbol, bar_time ORDER BY symbol, bar_time
        """)

    ch_agg_time, ch_agg_result = time_read(clickhouse_ohlcv, n_runs=min(3, TIMING_RUNS))
    validate_result(ch_agg_result, agg_expected_rows, "ClickHouse aggregation")
    results.append(BenchmarkResult("ClickHouse", "aggregation", ch_agg_time, 0, len(ch_agg_result)))

# %%
if HAS_CLICKHOUSE:
    # ASOF 连接
    ch_client.command("DROP TABLE IF EXISTS ch_trades")
    ch_client.command("DROP TABLE IF EXISTS ch_quotes")
    ch_client.command("""
        CREATE TABLE ch_trades (timestamp DateTime64(9), symbol String, price Float64, size Int64)
        ENGINE = MergeTree() ORDER BY (symbol, timestamp)
    """)
    ch_client.command("""
        CREATE TABLE ch_quotes (timestamp DateTime64(9), symbol String, bid Float64, ask Float64, bid_size Int64, ask_size Int64)
        ENGINE = MergeTree() ORDER BY (symbol, timestamp)
    """)

    trades_sorted_pd = (
        trades_df.sort(["symbol", "timestamp"])
        .select(["timestamp", "symbol", "price", "size"])
        .to_pandas()
    )
    quotes_sorted_pd = (
        quotes_df.sort(["symbol", "timestamp"])
        .select(["timestamp", "symbol", "bid", "ask", "bid_size", "ask_size"])
        .to_pandas()
    )
    ch_client.insert_df("ch_trades", trades_sorted_pd)
    ch_client.insert_df("ch_quotes", quotes_sorted_pd)

# %%
if HAS_CLICKHOUSE:

    def clickhouse_asof():
        return ch_client.query_df("""
            SELECT t.timestamp, t.symbol, t.price, t.size, q.bid, q.ask
            FROM ch_trades t ASOF LEFT JOIN ch_quotes q
            ON t.symbol = q.symbol AND t.timestamp >= q.timestamp
        """)

    ch_asof_time, ch_asof_result = time_read(clickhouse_asof, n_runs=min(3, TIMING_RUNS))
    validate_result(ch_asof_result, N_TICKS_TRADES, "ClickHouse ASOF join")
    results.append(BenchmarkResult("ClickHouse", "asof_join", ch_asof_time, 0, len(ch_asof_result)))

    # 显示文字：ClickHouse：`{ch_size / 1000000.0:.1f}` MB
    print(f"\nClickHouse: {ch_size / 1e6:.1f} MB")
    # 显示文字：写入：`{ch_write_time:.3f}` 秒 | 读取：`{ch_read_time:.3f}` 秒
    print(f"  Write: {ch_write_time:.3f}s | Read: {ch_read_time:.3f}s")
    # 显示文字：范围查询：`{ch_range_time:.3f}` 秒（`{len(ch_range_result):,}` 行）
    print(f"  Range query: {ch_range_time:.3f}s ({len(ch_range_result):,} rows)")
    # 显示文字：聚合：`{ch_agg_time:.3f}` 秒（`{len(ch_agg_result):,}` 根日线）
    print(f"  Aggregation: {ch_agg_time:.3f}s ({len(ch_agg_result):,} daily bars)")
    # 显示文字：ASOF 连接：`{ch_asof_time:.3f}` 秒（`{len(ch_asof_result):,}` 行）
    print(f"  ASOF Join: {ch_asof_time:.3f}s ({len(ch_asof_result):,} rows)")

    ch_client.command("DROP TABLE IF EXISTS ohlcv_benchmark")
    ch_client.command("DROP TABLE IF EXISTS ch_trades")
    ch_client.command("DROP TABLE IF EXISTS ch_quotes")
else:
    # 显示文字：⊘ 已跳过 ClickHouse 基准测试
    print("\n⊘ ClickHouse benchmark skipped")

# %% [markdown]
# <a id="questdb-high-throughput-time-series"></a>
#
# ## QuestDB（高吞吐时间序列数据库）
#
# QuestDB 着重优化：
# - 超高吞吐的数据摄取（通过 ILP，每秒超过 100 万行，即 1M+）。
# - 时间序列专用的 SQL 扩展（SAMPLE BY）。
# - 原生 ASOF JOIN。

# %% [markdown]
# QuestDB 通过 ILP 接收数据，在记录可查询前就确认接收。因此在*计时区间内*轮询 WAL 提交状态，使其写入终点与 PostgreSQL 相同，即能把数据读回的时刻。如果在计时结束后才固定等待一段时间，QuestDB 的持久化成本就会完全漏算。
#
# 面板作为一个整体交给 `Sender.dataframe`，所以 QuestDB 不承担每行构造 Python 对象的开销，也没有出现在客户端逐行构造耗时表里。

# %%
if HAS_QUESTDB:
    print("\n" + "=" * 70)
    print("QUESTDB BENCHMARK")
    print("=" * 70)

    benchmark_status["QuestDB"]["tested"] = True
    from questdb.ingress import Sender

    def questdb_query(sql, limit: str | None = None):
        # 中文说明
        # 通过 QuestDB 的 HTTP 端点执行 SQL。
        #
        # 除非明确指定 `limit`，否则 `/exec` 会限制 JSON 结果集的长度，所以下面所有需要完整结果的查询都显式传入这一参数。遗漏时端点只返回截断的一页，测得的是错误答案的耗时，即使很快也没有意义。
        """Run SQL over QuestDB's HTTP endpoint.

        `/exec` caps the JSON result set unless an explicit `limit` is given, so
        every full-result query below passes one. Without it the endpoint
        returns a truncated page: a fast time on a wrong answer.
        """
        url = (
            f"http://{DB_CONFIG['questdb']['host']}:{DB_CONFIG['questdb']['http_port']}"
            f"/exec?query={urllib.parse.quote(sql)}"
        )
        if limit is not None:
            url += f"&limit={limit}"
        response = urllib.request.urlopen(url, timeout=600)
        return json.loads(response.read())

    def questdb_row_count() -> int:
        try:
            payload = questdb_query("SELECT count() FROM ohlcv_benchmark")
        except Exception:
            return 0  # 尚未创建数据表
        dataset = payload.get("dataset") or [[0]]
        return int(dataset[0][0])

    with contextlib.suppress(Exception):
        questdb_query("DROP TABLE IF EXISTS ohlcv_benchmark")

    questdb_query("""
        CREATE TABLE IF NOT EXISTS ohlcv_benchmark (
            timestamp TIMESTAMP, symbol SYMBOL,
            open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE,
            volume LONG, vwap DOUBLE, num_trades INT
        ) timestamp(timestamp) PARTITION BY DAY WAL
    """)

    def write_questdb():
        with Sender.from_conf(
            f"http::addr={DB_CONFIG['questdb']['host']}:{DB_CONFIG['questdb']['http_port']};"
        ) as sender:
            df_insert = ohlcv_pandas.copy()
            df_insert["timestamp"] = pd.to_datetime(df_insert["timestamp"])
            sender.dataframe(
                df_insert, table_name="ohlcv_benchmark", symbols=["symbol"], at="timestamp"
            )
        return wait_until_rows_visible(
            questdb_row_count, total_rows, timeout=max(60.0, WAL_FLUSH_TIMEOUT * 20)
        )

    qdb_write_time, qdb_visible = time_write(write_questdb)
    assert qdb_visible == total_rows, f"QuestDB ingested {qdb_visible:,} of {total_rows:,}"
    qdb_size = int(
        questdb_query(
            "SELECT sum(diskSize) FROM table_storage() WHERE tableName = 'ohlcv_benchmark'"
        )["dataset"][0][0]
        or 0
    )
    results.append(BenchmarkResult("QuestDB", "write", qdb_write_time, qdb_size, total_rows))

# %%
if HAS_QUESTDB:
    # 读取时显式设置上限，以便端点返回整张表，再像处理其他引擎一样验证读取结果。
    def read_questdb():
        # 上限比预期行数多一行；若上限恰好是预期行数，行数过多的错误结果也会被截成“正确”的长度，误通过验证。
        return questdb_query("SELECT * FROM ohlcv_benchmark", limit=f"1,{total_rows + 1}")

    qdb_read_time, qdb_result = time_read(read_questdb, n_runs=min(3, TIMING_RUNS))
    validate_result(qdb_result, total_rows, "QuestDB read")
    results.append(BenchmarkResult("QuestDB", "read", qdb_read_time, qdb_size, total_rows))

    # 范围查询
    def questdb_range_query():
        sql = (
            "SELECT * FROM ohlcv_benchmark "
            f"WHERE timestamp >= '{range_start.isoformat()}' "
            f"AND timestamp < '{range_end.isoformat()}'"
        )
        return questdb_query(sql, limit=f"1,{range_expected_rows + 1}")

    qdb_range_time, qdb_range_result = time_read(questdb_range_query, n_runs=min(3, TIMING_RUNS))
    validate_result(qdb_range_result, range_expected_rows, "QuestDB range query")
    results.append(
        BenchmarkResult(
            "QuestDB", "range_query", qdb_range_time, 0, len(qdb_range_result["dataset"])
        )
    )

    # OHLCV 聚合（SAMPLE BY）：和其他引擎一样按日分组
    def questdb_ohlcv():
        return questdb_query(
            """
            SELECT symbol, timestamp as bar_time,
                   first(open) as open, max(high) as high, min(low) as low,
                   last(close) as close, sum(volume) as volume
            FROM ohlcv_benchmark SAMPLE BY 1d ALIGN TO CALENDAR
            """,
            limit=f"1,{agg_expected_rows + 1}",
        )

    qdb_agg_time, qdb_agg_result = time_read(questdb_ohlcv, n_runs=min(3, TIMING_RUNS))
    validate_result(qdb_agg_result, agg_expected_rows, "QuestDB aggregation")
    qdb_agg_rows = len(qdb_agg_result["dataset"])
    results.append(BenchmarkResult("QuestDB", "aggregation", qdb_agg_time, 0, qdb_agg_rows))

    # 显示文字：QuestDB：`{qdb_size / 1000000.0:.1f}` MB
    print(f"\nQuestDB: {qdb_size / 1e6:.1f} MB")
    # 显示文字：写入（ILP，耗时算到可查询）：`{qdb_write_time:.3f}` 秒 | 读取：`{qdb_read_time:.3f}` 秒
    print(f"  Write (ILP, to queryable): {qdb_write_time:.3f}s | Read: {qdb_read_time:.3f}s")
    # 显示文字：范围查询：`{qdb_range_time:.3f}` 秒（`{len(qdb_range_result['dataset']):,}` 行）
    print(f"  Range query: {qdb_range_time:.3f}s ({len(qdb_range_result['dataset']):,} rows)")
    # 显示文字：OHLCV 聚合：`{qdb_agg_time:.3f}` 秒（`{qdb_agg_rows:,}` 根日线）
    print(f"  OHLCV aggregation: {qdb_agg_time:.3f}s ({qdb_agg_rows:,} daily bars)")

    with contextlib.suppress(Exception):
        questdb_query("DROP TABLE IF EXISTS ohlcv_benchmark")
else:
    # 显示文字：⊘ 已跳过 QuestDB 基准测试
    print("\n⊘ QuestDB benchmark skipped")

# %% [markdown]
# <a id="timescaledb-postgresql--time-series"></a>
#
# ## TimescaleDB（PostgreSQL 加时间序列扩展）
#
# TimescaleDB 将 PostgreSQL 和时间序列优化相结合：
# - 超表（自动分区）。
# - 用 time_bucket() 做聚合。
# - 完整 SQL 支持与关系完整性约束。

# %%
if HAS_TIMESCALEDB:
    print("\n" + "=" * 70)
    print("TIMESCALEDB BENCHMARK")
    print("=" * 70)

    benchmark_status["TimescaleDB"]["tested"] = True
    from psycopg2.extras import execute_values

    conn = psycopg2.connect(
        host=DB_CONFIG["timescaledb"]["host"],
        port=DB_CONFIG["timescaledb"]["port"],
        user=DB_CONFIG["timescaledb"]["user"],
        password=DB_CONFIG["timescaledb"]["password"],
        database=DB_CONFIG["timescaledb"]["database"],
    )
    conn.autocommit = True
    cur = conn.cursor()

    cur.execute("CREATE EXTENSION IF NOT EXISTS timescaledb CASCADE;")
    cur.execute("DROP TABLE IF EXISTS ohlcv_benchmark CASCADE;")
    cur.execute("""
        CREATE TABLE ohlcv_benchmark (
            timestamp TIMESTAMPTZ NOT NULL, symbol TEXT NOT NULL,
            open DOUBLE PRECISION, high DOUBLE PRECISION, low DOUBLE PRECISION,
            close DOUBLE PRECISION, volume BIGINT, vwap DOUBLE PRECISION, num_trades INTEGER
        );
    """)
    cur.execute(
        "SELECT create_hypertable('ohlcv_benchmark', 'timestamp', chunk_time_interval => INTERVAL '1 day');"
    )

# %% [markdown]
# <a id="timescaledb-write"></a>
#
# ### TimescaleDB 写入
#
# `execute_values` 接收由 Python 元组组成的序列，因此在数据进入服务器前，面板必须逐行构造元组。这里使用 `itertuples`，而非 `iterrows`：`iterrows` 会先将每行封装为 Series，再生成逐项相等的元组，成本高出一个数量级。差异来自 pandas 而非数据库，却曾被错误计入这个引擎的写入柱。下面的单元会打印本次构造所花的时间。
#
# 测量大小时使用 `hypertable_size()`，而非 `pg_total_relation_size()`。超表的数据行位于子数据块中，父关系为空；`pg_total_relation_size` 报告的约 16 kB 实际是系统目录开销，并不代表数据量。

# %%
if HAS_TIMESCALEDB:

    def build_timescaledb_rows():
        return [
            (
                r.timestamp,
                r.symbol,
                r.open,
                r.high,
                r.low,
                r.close,
                int(r.volume),
                r.vwap,
                int(r.num_trades),
            )
            for r in ohlcv_pandas.itertuples(index=False)
        ]

    def write_timescaledb():
        execute_values(
            cur,
            """
            INSERT INTO ohlcv_benchmark (timestamp, symbol, open, high, low, close, volume, vwap, num_trades) VALUES %s
        """,
            build_timescaledb_rows(),
        )

    ts_write_time, _ = time_write(write_timescaledb)
    measure_row_build("TimescaleDB", build_timescaledb_rows)
    cur.execute("SELECT hypertable_size('ohlcv_benchmark');")
    ts_size = cur.fetchone()[0]
    results.append(BenchmarkResult("TimescaleDB", "write", ts_write_time, ts_size, total_rows))

# %%
if HAS_TIMESCALEDB:
    # 读取
    def read_timescaledb():
        cur.execute("SELECT * FROM ohlcv_benchmark;")
        return cur.fetchall()

    ts_read_time, ts_result = time_read(read_timescaledb, n_runs=min(3, TIMING_RUNS))
    validate_result(ts_result, total_rows, "TimescaleDB read")
    results.append(BenchmarkResult("TimescaleDB", "read", ts_read_time, ts_size, total_rows))

# %%
if HAS_TIMESCALEDB:
    # 范围查询
    def timescaledb_range_query():
        cur.execute(
            "SELECT * FROM ohlcv_benchmark WHERE timestamp >= %s AND timestamp < %s;",
            (range_start, range_end),
        )
        return cur.fetchall()

    ts_range_time, ts_range_result = time_read(timescaledb_range_query, n_runs=min(3, TIMING_RUNS))
    validate_result(ts_range_result, range_expected_rows, "TimescaleDB range query")
    results.append(
        BenchmarkResult("TimescaleDB", "range_query", ts_range_time, 0, len(ts_range_result))
    )

    # 聚合（time_bucket）：和其他引擎一样按日分组
    def timescaledb_ohlcv():
        cur.execute("""
            SELECT symbol, time_bucket('1 day', timestamp) as bar_time,
                   first(open, timestamp) as open, max(high) as high,
                   min(low) as low, last(close, timestamp) as close, sum(volume) as volume
            FROM ohlcv_benchmark GROUP BY symbol, bar_time ORDER BY symbol, bar_time;
        """)
        return cur.fetchall()

    ts_agg_time, ts_agg_result = time_read(timescaledb_ohlcv, n_runs=min(3, TIMING_RUNS))
    validate_result(ts_agg_result, agg_expected_rows, "TimescaleDB aggregation")
    results.append(
        BenchmarkResult("TimescaleDB", "aggregation", ts_agg_time, 0, len(ts_agg_result))
    )

    # 显示文字：TimescaleDB：`{ts_size / 1000000.0:.1f}` MB
    print(f"\nTimescaleDB: {ts_size / 1e6:.1f} MB")
    # 显示文字：写入：`{ts_write_time:.3f}` 秒 | 读取：`{ts_read_time:.3f}` 秒
    print(f"  Write: {ts_write_time:.3f}s | Read: {ts_read_time:.3f}s")
    report_row_build("TimescaleDB", ts_write_time)
    # 显示文字：范围查询：`{ts_range_time:.3f}` 秒（`{len(ts_range_result):,}` 行）
    print(f"  Range query: {ts_range_time:.3f}s ({len(ts_range_result):,} rows)")
    # 显示文字：OHLCV 聚合：`{ts_agg_time:.3f}` 秒（`{len(ts_agg_result):,}` 根日线）
    print(f"  OHLCV aggregation: {ts_agg_time:.3f}s ({len(ts_agg_result):,} daily bars)")

    cur.execute("DROP TABLE IF EXISTS ohlcv_benchmark CASCADE;")
    cur.close()
    conn.close()
else:
    # 显示文字：⊘ 已跳过 TimescaleDB 基准测试
    print("\n⊘ TimescaleDB benchmark skipped")

# %% [markdown]
# <a id="postgresql-vanilla-rdbms-baseline"></a>
#
# ## PostgreSQL（作为关系型基准的原生 RDBMS）
#
# 原生 PostgreSQL 作为关系数据库基准，采用与 TimescaleDB 相同的 SQL 接口，但没有超表、压缩或时间序列专用函数。两者对照，可以分辨同一引擎上 TimescaleDB 的时间序列扩展带来了什么。

# %%
if HAS_POSTGRES:
    print("\n" + "=" * 70)
    print("POSTGRESQL BENCHMARK")
    print("=" * 70)

    benchmark_status["PostgreSQL"]["tested"] = True
    from psycopg2.extras import execute_values

    pg_conn = psycopg2.connect(
        host=DB_CONFIG["postgres"]["host"],
        port=DB_CONFIG["postgres"]["port"],
        user=DB_CONFIG["postgres"]["user"],
        password=DB_CONFIG["postgres"]["password"],
        database=DB_CONFIG["postgres"]["database"],
    )
    pg_conn.autocommit = True
    pg_cur = pg_conn.cursor()

    pg_cur.execute("DROP TABLE IF EXISTS ohlcv_benchmark CASCADE;")
    pg_cur.execute("""
        CREATE TABLE ohlcv_benchmark (
            timestamp TIMESTAMPTZ NOT NULL, symbol TEXT NOT NULL,
            open DOUBLE PRECISION, high DOUBLE PRECISION, low DOUBLE PRECISION,
            close DOUBLE PRECISION, volume BIGINT, vwap DOUBLE PRECISION, num_trades INTEGER
        );
    """)
    pg_cur.execute("CREATE INDEX idx_pg_symbol_timestamp ON ohlcv_benchmark(symbol, timestamp);")

# %% [markdown]
# <a id="postgresql-write"></a>
#
# ### PostgreSQL 写入
#
# 这里与 TimescaleDB 使用相同的 `execute_values` 接口，每一行都要构造 Python 对象。两处采用相同的构造方式，出于相同的原因单独计时。

# %%
if HAS_POSTGRES:

    def build_postgres_rows():
        return [
            (
                r.timestamp,
                r.symbol,
                r.open,
                r.high,
                r.low,
                r.close,
                int(r.volume),
                r.vwap,
                int(r.num_trades),
            )
            for r in ohlcv_pandas.itertuples(index=False)
        ]

    def write_postgres():
        execute_values(
            pg_cur,
            """
            INSERT INTO ohlcv_benchmark (timestamp, symbol, open, high, low, close, volume, vwap, num_trades) VALUES %s
        """,
            build_postgres_rows(),
        )

    pg_write_time, _ = time_write(write_postgres)
    measure_row_build("PostgreSQL", build_postgres_rows)
    pg_cur.execute("SELECT pg_total_relation_size('ohlcv_benchmark');")
    pg_size = pg_cur.fetchone()[0]
    results.append(BenchmarkResult("PostgreSQL", "write", pg_write_time, pg_size, total_rows))

# %%
if HAS_POSTGRES:
    # 读取
    def read_postgres():
        pg_cur.execute("SELECT * FROM ohlcv_benchmark;")
        return pg_cur.fetchall()

    pg_read_time, pg_result = time_read(read_postgres, n_runs=min(3, TIMING_RUNS))
    validate_result(pg_result, total_rows, "PostgreSQL read")
    results.append(BenchmarkResult("PostgreSQL", "read", pg_read_time, pg_size, total_rows))

# %%
if HAS_POSTGRES:
    # 范围查询
    def postgres_range_query():
        pg_cur.execute(
            "SELECT * FROM ohlcv_benchmark WHERE timestamp >= %s AND timestamp < %s;",
            (range_start, range_end),
        )
        return pg_cur.fetchall()

    pg_range_time, pg_range_result = time_read(postgres_range_query, n_runs=min(3, TIMING_RUNS))
    validate_result(pg_range_result, range_expected_rows, "PostgreSQL range query")
    results.append(
        BenchmarkResult("PostgreSQL", "range_query", pg_range_time, 0, len(pg_range_result))
    )

# %%
if HAS_POSTGRES:
    # 聚合（用 date_trunc 按日截断时间；在没有 TimescaleDB 扩展时模拟 time_bucket）
    def postgres_ohlcv():
        pg_cur.execute("""
            SELECT symbol, date_trunc('day', timestamp) as bar_time,
                   (array_agg(open ORDER BY timestamp))[1] as open,
                   max(high) as high, min(low) as low,
                   (array_agg(close ORDER BY timestamp DESC))[1] as close,
                   sum(volume) as volume
            FROM ohlcv_benchmark GROUP BY symbol, bar_time ORDER BY symbol, bar_time;
        """)
        return pg_cur.fetchall()

    pg_agg_time, pg_agg_result = time_read(postgres_ohlcv, n_runs=min(3, TIMING_RUNS))
    validate_result(pg_agg_result, agg_expected_rows, "PostgreSQL aggregation")
    results.append(BenchmarkResult("PostgreSQL", "aggregation", pg_agg_time, 0, len(pg_agg_result)))

    # 显示文字：PostgreSQL：`{pg_size / 1000000.0:.1f}` MB
    print(f"\nPostgreSQL: {pg_size / 1e6:.1f} MB")
    # 显示文字：写入：`{pg_write_time:.3f}` 秒 | 读取：`{pg_read_time:.3f}` 秒
    print(f"  Write: {pg_write_time:.3f}s | Read: {pg_read_time:.3f}s")
    report_row_build("PostgreSQL", pg_write_time)
    # 显示文字：范围查询：`{pg_range_time:.3f}` 秒（`{len(pg_range_result):,}` 行）
    print(f"  Range query: {pg_range_time:.3f}s ({len(pg_range_result):,} rows)")
    # 显示文字：OHLCV 聚合：`{pg_agg_time:.3f}` 秒（`{len(pg_agg_result):,}` 根日线）
    print(f"  OHLCV aggregation: {pg_agg_time:.3f}s ({len(pg_agg_result):,} daily bars)")

    pg_cur.execute("DROP TABLE IF EXISTS ohlcv_benchmark CASCADE;")
    pg_cur.close()
    pg_conn.close()
else:
    # 显示文字：⊘ 已跳过 PostgreSQL 基准测试
    print("\n⊘ PostgreSQL benchmark skipped")

# %% [markdown]
# <a id="influxdb-time-series-database"></a>
#
# ## InfluxDB（时间序列数据库）
#
# InfluxDB 专为时间序列设计，采用基于标签的数据模型和 Flux 查询语言。这里测试通过 Python 客户端按行协议写入、用 Flux 读取整个 bucket，以及用 `aggregateWindow` 做逐分钟聚合后通过 `pivot` 将字段重新拼回表中的操作。

# %%
if HAS_INFLUXDB:
    print("\n" + "=" * 70)
    print("INFLUXDB BENCHMARK")
    print("=" * 70)

    benchmark_status["InfluxDB"]["tested"] = True
    from influxdb_client import InfluxDBClient, Point, WritePrecision
    from influxdb_client.client.write_api import SYNCHRONOUS

    influx_url = f"http://{DB_CONFIG['influxdb']['host']}:{DB_CONFIG['influxdb']['port']}"
    influx_org = DB_CONFIG["influxdb"]["org"]
    influx_token = DB_CONFIG["influxdb"]["token"]
    influx_bucket = DB_CONFIG["influxdb"]["bucket"]

    # 读取超时时间以毫秒计。L 规模（100 万行，即 1M 行）的 Flux 读取和 aggregate/pivot 查询远超客户端默认时限，这里允许等待数分钟才放弃。
    influx_client = InfluxDBClient(
        url=influx_url, token=influx_token, org=influx_org, timeout=600_000
    )

    # 重新创建 bucket，保证本轮测试从空存储开始
    buckets_api = influx_client.buckets_api()
    existing = buckets_api.find_bucket_by_name(influx_bucket)
    if existing is not None:
        buckets_api.delete_bucket(existing)
    orgs = influx_client.organizations_api().find_organizations()
    org = next((o for o in orgs if o.name == influx_org), None)
    if org is None:
        raise RuntimeError(f"InfluxDB org {influx_org!r} not found on the server")
    buckets_api.create_bucket(bucket_name=influx_bucket, org_id=org.id)
    del buckets_api, existing, orgs, org

# %% [markdown]
# <a id="influxdb-write"></a>
#
# ### InfluxDB 写入
#
# 行协议客户端每行接收一个 `Point` 对象。因此和 PostgreSQL、TimescaleDB 一样，InfluxDB 的写入时间包括逐行构造 Python 对象的成本，并另外对构造步骤计时。轮询到数据首次可查询也在计时区间内，因此各引擎的写入都以记录可读回为终点。若在计时结束后才固定等待，就不会计入 InfluxDB 提前确认接收所省下的那段时间，它因此显得很快。

# %%
if HAS_INFLUXDB and benchmark_status["InfluxDB"]["tested"]:
    INFLUX_BATCH_ROWS = 10_000
    influx_write_api = influx_client.write_api(write_options=SYNCHRONOUS)

    _influx_ts = pd.to_datetime(ohlcv_pandas["timestamp"])
    if _influx_ts.dt.tz is None:
        _influx_ts = _influx_ts.dt.tz_localize("UTC")
    else:
        _influx_ts = _influx_ts.dt.tz_convert("UTC")
    influx_ts_pandas = _influx_ts

    def build_influx_points():
        return [
            Point("ohlcv")
            .tag("symbol", row.symbol)
            .field("open", float(row.open))
            .field("high", float(row.high))
            .field("low", float(row.low))
            .field("close", float(row.close))
            .field("volume", int(row.volume))
            .field("vwap", float(row.vwap))
            .field("num_trades", int(row.num_trades))
            .time(ts, WritePrecision.NS)
            for ts, row in zip(influx_ts_pandas, ohlcv_pandas.itertuples(index=False), strict=True)
        ]

    def write_influxdb():
        points = build_influx_points()
        # 分批处理，使内存用量和请求大小都有界。
        for i in range(0, len(points), INFLUX_BATCH_ROWS):
            influx_write_api.write(
                bucket=influx_bucket, org=influx_org, record=points[i : i + INFLUX_BATCH_ROWS]
            )

    def influx_row_count() -> int:
        count_flux = f"""
        from(bucket: "{influx_bucket}")
          |> range(start: 0)
          |> filter(fn: (r) => r._measurement == "ohlcv" and r._field == "close")
          |> count()
          |> group()
          |> sum()
        """
        try:
            tables = influx_query_api_probe.query(count_flux, org=influx_org)
        except Exception:
            return 0
        return int(sum(r.get_value() for t in tables for r in t.records))

    influx_query_api_probe = influx_client.query_api()

    def write_influxdb_durable():
        write_influxdb()
        return wait_until_rows_visible(
            influx_row_count, total_rows, timeout=max(120.0, WAL_FLUSH_TIMEOUT * 40)
        )

    influx_write_time, influx_visible = time_write(write_influxdb_durable)
    assert influx_visible == total_rows, f"InfluxDB ingested {influx_visible:,} of {total_rows:,}"
    measure_row_build("InfluxDB", build_influx_points)
    # size_bytes=0 -> recorded as empty, not as zero: InfluxDB's client API
    # 该接口不提供每个 bucket 的磁盘占用量，因此大小一列留空，避免误以为这个引擎存储整份面板不占空间。
    results.append(BenchmarkResult("InfluxDB", "write", influx_write_time, 0, total_rows))

# %%
if HAS_INFLUXDB and benchmark_status["InfluxDB"]["tested"]:
    # 读取：将行透视还原，使每个时间戳对应一条包含所有字段的记录
    influx_query_api = influx_client.query_api()

    read_flux = f"""
    from(bucket: "{influx_bucket}")
      |> range(start: 0)
      |> filter(fn: (r) => r._measurement == "ohlcv")
      |> pivot(rowKey:["_time","symbol"], columnKey:["_field"], valueColumn:"_value")
      |> keep(columns:["_time","symbol","open","high","low","close","volume","vwap","num_trades"])
    """

    def read_influxdb():
        tables = influx_query_api.query(read_flux, org=influx_org)
        rows = []
        for table in tables:
            for record in table.records:
                rows.append(record.values)
        return rows

    influx_read_time, influx_result = time_read(read_influxdb, n_runs=min(3, TIMING_RUNS))
    validate_result(influx_result, total_rows, "InfluxDB read")
    results.append(BenchmarkResult("InfluxDB", "read", influx_read_time, 0, total_rows))

# %%
if HAS_INFLUXDB and benchmark_status["InfluxDB"]["tested"]:
    # 范围查询：Flux 的 range() 需要 RFC-3339 格式的上下界。写入面板时已将时间戳本地化为 UTC，这里也将查询边界设为 UTC。
    range_flux = f"""
    from(bucket: "{influx_bucket}")
      |> range(start: {range_start.replace(tzinfo=UTC).isoformat()}, stop: {range_end.replace(tzinfo=UTC).isoformat()})
      |> filter(fn: (r) => r._measurement == "ohlcv")
      |> pivot(rowKey:["_time","symbol"], columnKey:["_field"], valueColumn:"_value")
      |> keep(columns:["_time","symbol","open","high","low","close","volume","vwap","num_trades"])
    """

    def influxdb_range_query():
        tables = influx_query_api.query(range_flux, org=influx_org)
        return [r.values for table in tables for r in table.records]

    influx_range_time, influx_range_result = time_read(
        influxdb_range_query, n_runs=min(3, TIMING_RUNS)
    )
    validate_result(influx_range_result, range_expected_rows, "InfluxDB range query")
    results.append(
        BenchmarkResult("InfluxDB", "range_query", influx_range_time, 0, len(influx_range_result))
    )

# %% [markdown]
# 每个 InfluxDB 句柄一用完就释放，不能留给解释器收尾。客户端会在析构函数中注销会话，解释器退出时，注销操作依赖的模块全局对象可能已被销毁；仍然存活的句柄就会在最后一个单元执行完后向标准错误流打印异常堆栈。
#
# 聚合按日分组，分别对 OHLCV 各字段执行正确的操作（首值、最大、最小、末值、求和），与 TimescaleDB、QuestDB 和 PostgreSQL 的做法一致。若一次性对所有字段都取 `last()`，开盘、最高、最低和成交量都会算错，而且相较于正确执行混合聚合的引擎还会显得虚假地快。

# %%
if HAS_INFLUXDB and benchmark_status["InfluxDB"]["tested"]:
    agg_flux = f"""
    src = from(bucket: "{influx_bucket}")
      |> range(start: 0)
      |> filter(fn: (r) => r._measurement == "ohlcv")
    open_  = src |> filter(fn: (r) => r._field == "open")
                 |> aggregateWindow(every: 1d, fn: first, createEmpty: false)
    high_  = src |> filter(fn: (r) => r._field == "high")
                 |> aggregateWindow(every: 1d, fn: max,   createEmpty: false)
    low_   = src |> filter(fn: (r) => r._field == "low")
                 |> aggregateWindow(every: 1d, fn: min,   createEmpty: false)
    close_ = src |> filter(fn: (r) => r._field == "close")
                 |> aggregateWindow(every: 1d, fn: last,  createEmpty: false)
    vol_   = src |> filter(fn: (r) => r._field == "volume")
                 |> aggregateWindow(every: 1d, fn: sum,   createEmpty: false)
    union(tables: [open_, high_, low_, close_, vol_])
      |> pivot(rowKey:["_time","symbol"], columnKey:["_field"], valueColumn:"_value")
    """

    def influxdb_ohlcv():
        tables = influx_query_api.query(agg_flux, org=influx_org)
        return [r.values for table in tables for r in table.records]

    influx_agg_time, influx_agg_result = time_read(influxdb_ohlcv, n_runs=min(3, TIMING_RUNS))
    validate_result(influx_agg_result, agg_expected_rows, "InfluxDB aggregation")
    results.append(
        BenchmarkResult("InfluxDB", "aggregation", influx_agg_time, 0, len(influx_agg_result))
    )

    print("\nInfluxDB:")
    # 显示文字：写入（耗时算到可查询）：`{influx_write_time:.3f}` 秒 | 读取：`{influx_read_time:.3f}` 秒
    print(f"  Write (to queryable): {influx_write_time:.3f}s | Read: {influx_read_time:.3f}s")
    report_row_build("InfluxDB", influx_write_time)
    # 显示文字：范围查询：`{influx_range_time:.3f}` 秒（`{len(influx_range_result):,}` 行）
    print(f"  Range query: {influx_range_time:.3f}s ({len(influx_range_result):,} rows)")
    # 显示文字：OHLCV 聚合：`{influx_agg_time:.3f}` 秒（`{len(influx_agg_result):,}` 根日线）
    print(f"  OHLCV aggregation: {influx_agg_time:.3f}s ({len(influx_agg_result):,} daily bars)")

    influx_client.close()
    del influx_write_api, influx_query_api, influx_query_api_probe, influx_client
    gc.collect()
else:
    # 显示文字：⊘ 已跳过 InfluxDB 基准测试
    print("\n⊘ InfluxDB benchmark skipped")

# %% [markdown]
# <a id="kdbpykx-hft-industry-standard"></a>
#
# ## kdb+/PyKX（高频交易行业标准）
#
# kdb+ 是高频交易领域的行业标准：
# - 内存列式存储。
# - 原生 ASOF 连接（`aj` 函数）。
# - 使用 q 语言做数组编程。
#
# **配置**：需要位于 `~/.kx/bin/q` 的独立 q 可执行文件，并在 `~/.kx/` 或 `~/.pykx/` 中存放有效许可证。可从 kx.com 获取个人许可证。
#
# 我们使用 IPC 模式连接外部 q 进程，不使用 PyKX 内嵌的 q。这样处理许可证更可靠，也更接近生产环境。

# %% [markdown]
# kdb+ 写入使用 `set` 将按列分文件存放的 splayed table 持久化到磁盘。实际使用 kdb+ 的机构也是这样落表，操作结束时数据已经在磁盘上。过去计时的是 `-8!`，它仅在内存中执行 IPC 序列化，却也被称为写入，而同图其他引擎都将数据写到了磁盘或服务器。两者的工作不同，这正是 kdb+ 一度显得比其他引擎快约四十倍的原因：它根本没执行相同的写入。`.Q.en` 按照 sym 文件将证券代码列枚举化，这是 splayed table 的要求；整个持久化过程都纳入计时。

# %%
if HAS_PYKX:
    print("\n" + "=" * 70)
    # 显示文字：KDB+/PYKX 基准测试（IPC 模式）
    print("KDB+/PYKX BENCHMARK (IPC mode)")
    print("=" * 70)

    # 启动外部 q 进程
    Q_PORT = 5099
    q_proc = None

    try:
        # 显示文字：正在端口 `{Q_PORT}` 启动 q 服务器……
        print(f"Starting q server on port {Q_PORT}...")
        q_proc = subprocess.Popen(
            [str(Q_BINARY), "-p", str(Q_PORT)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        time_module.sleep(1.0)  # 等待 q 启动

        # 检查进程是否成功启动
        if q_proc.poll() is not None:
            stderr = q_proc.stderr.read().decode() if q_proc.stderr else ""
            raise RuntimeError(f"q process failed to start: {stderr}")

        # 通过 IPC 连接
        q = kx.SyncQConnection(port=Q_PORT)
        benchmark_status["kdb+/PyKX"]["tested"] = True
        # 显示文字：已连接 q `{q('.z.K').py()}`（`{q('.z.k').py()}`）
        print(f"Connected to q {q('.z.K').py()} ({q('.z.k').py()})")

        # 通过 IPC 将数据转换为 kdb+ 格式
        kdb_ohlcv = kx.toq(ohlcv_pandas)
        q["ohlcv"] = kdb_ohlcv

        KDB_DIR = BENCHMARK_DIR / f"kdb_{ACTIVE_SCALE.lower()}"
        if KDB_DIR.exists():
            shutil.rmtree(KDB_DIR)
        KDB_DIR.mkdir(parents=True, exist_ok=True)
        # PyKX 将 Python 的 str 转换为 q 的 SYMBOL，因此这里显式以带冒号前缀的 q 符号（`:path）构造文件句柄，不在 q 内拼接路径。
        KDB_DB_HANDLE = kx.SymbolAtom(f":{KDB_DIR}")
        KDB_TBL_HANDLE = kx.SymbolAtom(f":{KDB_DIR}/ohlcv/")

        def write_pykx():
            return q("{[dir;tbl] tbl set .Q.en[dir; ohlcv]}", KDB_DB_HANDLE, KDB_TBL_HANDLE)

        pykx_write_time, _ = time_write(write_pykx)
        pykx_size = sum(f.stat().st_size for f in KDB_DIR.rglob("*") if f.is_file())
        results.append(
            BenchmarkResult("kdb+/PyKX", "write", pykx_write_time, pykx_size, total_rows)
        )

    except Exception as e:
        # 显示文字：⊘ kdb+/PyKX 配置失败：`{e}`
        print(f"\n⊘ kdb+/PyKX setup failed: {e}")
        benchmark_status["kdb+/PyKX"]["tested"] = False

# %%
if HAS_PYKX and benchmark_status["kdb+/PyKX"]["tested"]:
    try:
        # 读取：从磁盘重新载入按列分文件存放的表，并强制将内容实际读出，才能对应其他引擎的全表扫描；不能只反序列化一块从未离开内存的数据。
        def read_pykx():
            return q("{select from get x}", KDB_TBL_HANDLE)

        pykx_read_time, pykx_read_result = time_read(read_pykx)
        validate_result(pykx_read_result.pd(), total_rows, "kdb+ read")
        results.append(BenchmarkResult("kdb+/PyKX", "read", pykx_read_time, pykx_size, total_rows))

        # 范围查询
        def pykx_range_query():
            return q(
                "{[s;e] select from ohlcv where timestamp >= s, timestamp < e}",
                kx.TimestampAtom(range_start),
                kx.TimestampAtom(range_end),
            )

        pykx_range_time, pykx_range_result = time_read(pykx_range_query)
        validate_result(pykx_range_result.pd(), range_expected_rows, "kdb+ range query")
        results.append(
            BenchmarkResult("kdb+/PyKX", "range_query", pykx_range_time, 0, len(pykx_range_result))
        )

    except Exception as e:
        # 显示文字：⊘ kdb+/PyKX 读取失败：`{e}`
        print(f"\n⊘ kdb+/PyKX read failed: {e}")
        benchmark_status["kdb+/PyKX"]["tested"] = False

# %%
if HAS_PYKX and benchmark_status["kdb+/PyKX"]["tested"]:
    try:
        # ASOF 连接（kdb+ 的突出优势）
        kdb_trades = kx.toq(trades_df.to_pandas())
        kdb_quotes = kx.toq(quotes_df.to_pandas())
        q["trades"] = q("`symbol`timestamp xasc", kdb_trades)
        q["quotes"] = q("`symbol`timestamp xasc", kdb_quotes)

        def pykx_asof_join():
            return q("aj[`symbol`timestamp; trades; quotes]")

        pykx_asof_time, pykx_asof_result = time_read(pykx_asof_join)
        validate_result(pykx_asof_result.pd(), N_TICKS_TRADES, "kdb+ ASOF join")
        results.append(
            BenchmarkResult("kdb+/PyKX", "asof_join", pykx_asof_time, 0, len(pykx_asof_result))
        )

        # 聚合：与其他引擎一样按日分组
        def pykx_ohlcv():
            return q(
                "{select o:first open, h:max high, l:min low, c:last close, v:sum volume "
                "by symbol, bar:`date$timestamp from x}",
                kdb_ohlcv,
            )

        pykx_agg_time, pykx_agg_result = time_read(pykx_ohlcv)
        validate_result(pykx_agg_result.pd(), agg_expected_rows, "kdb+ aggregation")
        results.append(
            BenchmarkResult("kdb+/PyKX", "aggregation", pykx_agg_time, 0, len(pykx_agg_result))
        )

        # 显示文字：kdb+/PyKX 的磁盘占用：`{pykx_size / 1000000.0:.1f}` MB
        print(f"\nkdb+/PyKX: {pykx_size / 1e6:.1f} MB")
        # 显示文字：写入（各列分别落盘）：`{pykx_write_time:.3f}` 秒 | 读取：`{pykx_read_time:.3f}` 秒
        print(f"  Write (splayed to disk): {pykx_write_time:.3f}s | Read: {pykx_read_time:.3f}s")
        # 显示文字：范围查询：`{pykx_range_time:.3f}` 秒（`{len(pykx_range_result):,}` 行）
        print(f"  Range query: {pykx_range_time:.3f}s ({len(pykx_range_result):,} rows)")
        # 显示文字：ASOF 连接（aj）：`{pykx_asof_time:.3f}` 秒（`{len(pykx_asof_result):,}` 行）
        print(f"  ASOF Join (aj): {pykx_asof_time:.3f}s ({len(pykx_asof_result):,} rows)")
        # 显示文字：OHLCV 聚合：`{pykx_agg_time:.3f}` 秒（`{len(pykx_agg_result):,}` 根日线）
        print(f"  OHLCV aggregation: {pykx_agg_time:.3f}s ({len(pykx_agg_result):,} daily bars)")

        q.close()

    except Exception as e:
        # 显示文字：⊘ kdb+/PyKX 基准测试失败：`{e}`
        print(f"\n⊘ kdb+/PyKX benchmark failed: {e}")
        benchmark_status["kdb+/PyKX"]["tested"] = False

    finally:
        # 清理 q 进程
        if q_proc and q_proc.poll() is None:
            q_proc.terminate()
            q_proc.wait(timeout=5)
            # 显示文字：q 服务器已停止
            print("q server stopped")
else:
    # 显示文字：⊘ 已跳过 kdb+/PyKX 基准测试
    print("\n⊘ kdb+/PyKX benchmark skipped")

# %% [markdown]
# ---
# <a id="results-summary"></a>
#
# # 结果汇总
# ---

# %%
print("\n" + "=" * 70)
print("DATABASE BENCHMARK RESULTS")
print("=" * 70)

if results:
    results_df = pl.DataFrame(
        [
            {
                "database": r.name,
                "operation": r.operation,
                "time_s": r.time_seconds,
                "size_mb": r.size_bytes / 1e6 if r.size_bytes else None,
                "rows_per_s": r.rows_per_second,
            }
            for r in results
        ]
    )

    # 按操作汇总
    for op in ["write", "read", "range_query", "aggregation", "asof_join"]:
        op_data = results_df.filter(pl.col("operation") == op).sort("time_s")
        if len(op_data) > 0:
            print(f"\n{op.upper().replace('_', ' ')}:")
            print(op_data.select(["database", "time_s"]))

# %% [markdown]
# <a id="the-row-construction-inside-three-of-the-write-bars"></a>
#
# ### 三根写入耗时柱中的逐行构造开销
#
# 这里只列出接口要求每行一个 Python 对象的引擎，也只统计构造这些对象的时间。未上表的引擎不代表写入时间全花在数据库内部；它们的客户端在调用中完成转换，本篇无法单独测量。

# %%
if client_side_build:
    write_times = {r.name: r.time_seconds for r in results if r.operation == "write"}
    print(
        pl.DataFrame(
            [
                {
                    "database": engine,
                    "write_s": write_times[engine],
                    "client_build_s": build_s,
                    "client_share": build_s / write_times[engine],
                }
                for engine, build_s in client_side_build.items()
                if engine in write_times
            ]
        ).sort("client_share", descending=True)
    )
else:
    # 显示文字：此次运行没有引擎通过逐行传入 Python 对象的接口访问服务器，因此没有可单独报告的逐行构造耗时。
    print(
        "No engine on this run reached its server through a per-row Python interface, "
        "so there is no separately timed row construction to report."
    )

# %% [markdown]
# <a id="the-chart"></a>
#
# ### 比较图
#
# 每幅子图中的引擎都遵守开头的同一读取计时规则，图内的柱可以相互比较。各子图按实际绘出的耗时选择自己的横轴刻度。跨度大时采用对数轴，短柱仍然可辨；跨度小时保留线性轴，使柱长与耗时成正比。对数轴上的柱从轴的下界起画，而非从零开始，两倍的差异可能被读成更大的差距。根据本次实测跨度选轴，而不沿用印象中的跨度，可以避免换一组引擎后仍出现这种误读。
#
# 三幅子图的柱数不一定相同，因为各引擎只参与其接口支持的操作。ArcticDB 参与全表扫描，有意不参与范围查询；原生支持 ASOF 连接的引擎本来就只有少数。图的替代文本根据结果计算每幅子图的柱数，因此其描述不会与图像脱节。这一点尤为重要，因为依赖替代文本的读者恰恰无法从图像中发现两者不符。

# %%
if results:
    _panels = [
        ("read", "Full scan", COLORS["blue"]),
        ("range_query", "Range query", COLORS["slate"]),
        ("asof_join", "ASOF join", COLORS["amber"]),
    ]

    fig = make_subplots(
        rows=1,
        cols=len(_panels),
        subplot_titles=[title for _, title, _ in _panels],
        horizontal_spacing=0.12,
    )

    for col, (op, _title, color) in enumerate(_panels, start=1):
        op_data = results_df.filter(pl.col("operation") == op).sort("time_s")
        if len(op_data) == 0:
            continue
        fig.add_trace(
            go.Bar(
                y=op_data["database"].to_list(),
                x=op_data["time_s"].to_list(),
                orientation="h",
                marker_color=color,
                text=[f"{t:.3f}s" for t in op_data["time_s"].to_list()],
                # 使用“auto”让最长柱的标签落在柱内，避免伸到相邻子图的纵轴标签上；短柱的标签仍放在柱外。
                textposition="auto",
                cliponaxis=False,
            ),
            row=1,
            col=col,
        )
        times = op_data["time_s"].to_list()
        spread = max(times) / min(times) if min(times) > 0 else 1.0
        if spread >= LOG_AXIS_RATIO:
            # 显示文字：秒（对数刻度，越低越好）
            fig.update_xaxes(
                title_text="Seconds (log, lower is better)",
                type="log",
                # 每个十倍区间只标一个刻度。默认还标注次刻度，在跨两个数量级的坐标轴上会显示为“5 0.1 2 5 1 2”，即 5 竟然出现在 0.1 左边。
                dtick=1,
                row=1,
                col=col,
            )
        else:
            # 显示文字：秒（越低越好）
            fig.update_xaxes(title_text="Seconds (lower is better)", type="linear", row=1, col=col)

    # 显示文字：各引擎的读取、范围查询与 ASOF 连接耗时
    fig.update_layout(
        title_text="Read, range-query and ASOF-join time by engine",
        height=500,
        # 使用固定宽度：默认约 700 像素，八个引擎及其数值标签会挤在一起。
        width=1050,
        showlegend=False,
        paper_bgcolor=COLORS["bg_light"],
        plot_bgcolor=COLORS["bg_light"],
        # 加宽右边距，避免“X.XXXs”耗时标签被裁切。
        margin=dict(l=90, r=90, t=80, b=50),
    )

    _scale_word = {"S": "Small", "M": "Medium", "L": "Large"}.get(ACTIVE_SCALE, ACTIVE_SCALE)
    # 显示文字：在 `{_scale_word}` 规模面板上热读：`{total_rows:,}` 行，`{n_sessions}` 个交易日，`{len(results_df['database'].unique())}` 个引擎。范围查询覆盖 `{n_sessions}` 个交易日中的前 `{range_sessions}` 个（占面板的 `{range_share:.1%}`）。
    print(
        f"Warm reads on a {_scale_word}-scale panel: {total_rows:,} rows, "
        f"{n_sessions} sessions, {len(results_df['database'].unique())} engines. "
        f"Range query covers the first {range_sessions} of {n_sessions} sessions "
        f"({range_share:.1%} of the panel)."
    )
    # 数量直接从结果统计，不预先写死；见本单元上方的 Markdown 说明。
    _bars = {op: results_df.filter(pl.col("operation") == op).height for op, _title, _c in _panels}
    # 显示文字：三幅水平条形子图分别为“全表扫描”“范围查询”和“ASOF 连接”。每个数据库引擎对应一根柱，最慢的在最上方，最快的在最下方；每根柱上标出以秒计的耗时。各引擎支持的操作不同，子图高度也不同：全表扫描有 `{_bars['read']}` 根柱，范围查询有 `{_bars['range_query']}` 根，ASOF 连接有 `{_bars['asof_join']}` 根，最后一幅只包含原生支持 ASOF 连接的引擎。每幅子图的横轴都表示秒数，各引擎耗时跨度大时取对数刻度，否则取线性刻度，轴标签注明实际用的是哪一种。
    show_plotly_with_alt(
        fig,
        "Three horizontal-bar panels titled Full scan, Range query and ASOF join. Each "
        "has one bar per database engine, ordered with the slowest at the top and the "
        "fastest at the bottom, and every bar is labelled with its time in seconds. Not "
        "every engine answers every operation, so the panels differ in height: the "
        f"full-scan panel has {_bars['read']} bars, the range-query panel "
        f"{_bars['range_query']}, and the ASOF-join panel {_bars['asof_join']}, that "
        "last one holding only the engines with a native ASOF join. Each panel's x-axis "
        "is seconds, logarithmic where the engines span a wide range and linear where "
        "they do not, with the axis label saying which.",
    )

# %%
if results:
    try:
        fig.write_image(
            OUTPUT_DIR / "server_database_comparison.png", width=1200, height=600, scale=2
        )
    except (RuntimeError, OSError) as exc:
        # 有些基准镜像不包含 Kaleido/Chrome，需要明确提示，否则读者无法区分书中图像没有生成和文件写入成功。
        # 显示文字：已跳过 PNG 导出，静态图未写入：`{exc}`
        print(f"PNG export skipped, the static figure was not written: {exc}")
    save_chart(fig, f"database_comparison_{ACTIVE_SCALE.lower()}")
    save_benchmark_results(results, "databases")

# %%
print("\n### BENCHMARK COVERAGE")
tested = [k for k, v in benchmark_status.items() if v["tested"]]
available = [k for k, v in benchmark_status.items() if v["available"]]
# 显示文字：已测试本机可用数据库中的 `{len(tested)}`/`{len(available)}` 个
print(f"Tested: {len(tested)}/{len(available)} databases available on this machine")
# 显示文字：缺席：共 `{len(benchmark_status)}` 个，其中 `{len(benchmark_status) - len(available)}` 个不可用
print(f"Absent: {len(benchmark_status) - len(available)} of {len(benchmark_status)}")
for db in sorted(benchmark_status.keys()):
    entry = benchmark_status[db]
    if entry["tested"]:
        status = "[OK]"
    elif entry["available"]:
        status = "[FAIL]"  # 已通过可用性检查，但随后未完成基准测试
    else:
        status = "absent"  # 本机无法连接，因此没有该引擎的测试结果
    print(f"  {status:<8}{db} ({entry['category']})")

print("\n" + "=" * 70)
# 显示文字：[OK] 数据库基准测试完成！
print("[OK] Database benchmark complete!")
print("=" * 70)

# %% [markdown]
# 按本次实际收集的结果读取每项操作最快的引擎，没有响应的引擎不会列入。

# %%
if results:
    fastest = (
        results_df.drop_nulls("time_s")
        .sort("time_s")
        .group_by("operation", maintain_order=True)
        .first()
        .select(["operation", "database", "time_s"])
    )
    # 显示文字：各项操作最快的引擎（本次运行）：
    print("\nFastest engine per operation (this run):")
    print(fastest)
    # 显示文字：已测试的引擎：`{', '.join(sorted(results_df['database'].unique().to_list()))}`
    print(f"\nEngines benchmarked: {', '.join(sorted(results_df['database'].unique().to_list()))}")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 本节不指定哪个引擎最快。上方列出了本次在你的硬件上完成各项操作最快的引擎，结果可能与我们的不同。以下规律则适用于不同的运行环境。
#
# 1. **存储布局决定扫描成本。** DuckDB 和 ClickHouse 将同一列的数据存放在一起，按批处理。SQLite 和 PostgreSQL 按行存储，即使查询只涉及两个字段，也必须访问一行中的全部九个字段。因此，这两类引擎读取分钟级面板数据的方式不同。解读全表扫描子图时，首先应考虑这种结构差异。
# 2. **范围查询与全表扫描回答的是不同的问题。** 回测需要的是范围查询。上面的查询窗口覆盖面板开头的若干个交易日，定义窗口的单元会打印窗口内的行数占总行数的比例。能够按时间裁剪分区或沿时间有序索引查找的引擎可以跳过窗口外的数据，先扫描再过滤的引擎则必须读取这些数据。只按全表扫描耗时排名会掩盖这一区别。解读图表时要留意窗口覆盖的比例。如果窗口覆盖整个面板，左侧两幅子图测的就是同一条查询。
# 3. **写入速率和持久化开销体现在同一个指标中。** 每次写入都计时到数据可查询为止。通过 ILP 写入 QuestDB 时，引擎会提前返回确认。InfluxDB 也会提前确认。在这两种情况下，从确认到数据可查询之间的等待时间都计入写入耗时。
# 4. **每根写入耗时柱都包含客户端开销，其中三根可以单独量出一部分。** PostgreSQL、TimescaleDB 和 InfluxDB 的接口都要求为每行数据传入一个 Python 对象。构造这些对象的表达式可以单独计时，图上方的表列出了各自的耗时。未列入表中的引擎同样有客户端开销，只是转换发生在执行写入的调用内部，无法单独计时。因此，表中三个数值分别是相应引擎客户端开销的下界，不能据此把引擎分成有、无客户端开销两类。
# 5. **比较的可信度取决于计时规则。** 对每个引擎，写入耗时均取自一次未经预热的写入，读取耗时均取自预热后多次读取的平均值。热读有利于带缓冲池的引擎。缓存为冷时，或通过网络读取时，压缩能给引擎带来更大的优势。选型前，应在自己的数据摄取链路上重新实测。
#
# **kdb+/PyKX** 需要 q 可执行文件和许可证。如果没有配置，本次运行就会跳过它，上面的结果中也不会有它的数据。本章讨论了它的适用场景，本笔记本只报告实际测得的结果。
#
# **接下来**：文件格式（Parquet、Arrow、HDF5）的基准测试见 `20_storage_benchmark_file`。
