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
# <a id="file-format-storage-benchmark"></a>
#
# # 文件格式存储基准测试
#
# **环境**：使用锁定依赖的环境（`uv run`），详见下方的前置条件。
#
# **目的**：在同一份 100 万行（1 M）的 OHLCV 行情面板上，比较 CSV、Parquet、Feather（Arrow IPC）和 HDF5。分别测量写入时间、真正将数据读入内存所需的时间，以及磁盘占用，以便从头到尾复现第 2.4 节所讨论的取舍。
#
# **学习目标**：
# 1. 按第 2.4 节引用的大规模（L）设定，生成可确定性复现的 OHLCV 基准面板（100 个标的 × 10,000 根一分钟行情柱 = 1,000,000 行）。
# 2. 使用同一套事先声明的计时规则测量各格式的读写时间。
# 3. 读取 Feather 和 HDF5 后强制将数据实际载入内存，避免把内存映射或延迟读取误记为瞬时完成。
# 4. 量化列投影的好处（仅读 2 列与读取全部 9 列比较）。
# 5. 用三幅并排的图比较读取时间、写入时间和文件大小。
#
# **对应书中内容**：§2.4——基于文件的存储基准测试。
#
# **前置条件**：锁定的环境已经包含 HDF5 后端 PyTables。在仓库根目录执行 `uv run python 02_financial_data_universe/20_storage_benchmark_file.py` 即可。与 `21_storage_benchmark_database` 不同，本例无需数据库服务。
#
# > **这些数字来自哪个环境？** 第 2.4 节使用的是锁定依赖的环境（运行 `uv sync`，即按 `uv.lock` 安装）。目前，`benchmark` Docker 镜像解析得到的 pandas 版本比 `uv.lock` 锁定的版本*更新*。在新版 pandas 的字符串类型下，PyTables 存储取值种类较少的 `symbol` 列时，每行约多用 8 字节。对完全相同的面板而言，这足以让 HDF5 文件从约 71 MB 增至约 79 MB。CSV、Parquet 和 Feather 不受影响。要复现 §2.4，请在 `uv run` 环境下运行本笔记本。

# %% [markdown]
# <a id="setup"></a>
#
# ## 准备环境

# %%
# 中文说明
# 文件格式存储基准测试：在 L 规模上比较 CSV、Parquet、Feather 和 HDF5。
"""File-format storage benchmark — CSV / Parquet / Feather / HDF5 at L scale."""

import gc
import os
import time

# %% [markdown]
# <a id="declared-parameters"></a>
#
# ### 事先声明的参数
#
# `BENCHMARK_SCALE` 决定面板规模。正式运行采用第 2.4 节引用的规模，持续集成（CI）则通过 Papermill 将其覆盖为小规模。下方的 `ACTIVE_SCALE` 和实际打印的行数可以告诉你，当前页面中的结果出自哪种设定。

# %% tags=["parameters"]
BENCHMARK_SCALE = "L"

# %% [markdown]
# `utils.storage_benchmarks` 在被导入时就从环境中读取规模设置，因此必须先设好环境变量再导入模块；等到调用函数时再传入就晚了。

# %%
os.environ["BENCHMARK_SCALE"] = BENCHMARK_SCALE

import pandas as pd
import plotly.graph_objects as go
import polars as pl

# PyTables 是 HDF5 使用的后端；如果镜像不对，应立即抛出明确错误。
import tables  # noqa: F401
from plotly.subplots import make_subplots

from utils.paths import get_output_dir
from utils.storage_benchmarks import (
    ACTIVE_SCALE,
    BENCHMARK_DIR,
    N_ROWS_PER_SYMBOL,
    N_SYMBOLS,
    BenchmarkResult,
    estimate_memory_mb,
    force_materialize_pandas,
    force_materialize_polars,
    generate_ohlcv_data,
    save_benchmark_results,
    time_read,
    time_write,
    validate_result,
)
from utils.style import COLORS, show_plotly_with_alt

OUTPUT_DIR = get_output_dir(2, "storage_benchmark")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# <a id="timing-policy"></a>
#
# ## 计时规则
#
# 下面每个结果都遵照同一套规则，四种格式一视同仁。若不同对象使用不同的计时方式，数字就没有可比性。因此在此说明规则，无需读者到各个调用点自行推断：
#
# - **写入**（`time_write`）：只测一次，不预热。每份数据集通常只写入一次，测的正是这项操作。
# - **读取**（`time_read`）：先预热一次，不计时；再运行 `TIMING_RUNS` 次并取平均值。**这些数字是在热缓存下测得的。** 文件刚刚写入，又被反复读取，已经驻留在操作系统的页缓存中。
#
# 热缓存符合研究过程中*反复访问*同一数据的实际习惯，但会让内存映射格式显得格外快。Feather 映射到的页已经驻留在内存，因此下方的读取时间接近最佳情况。首次从磁盘冷读文件时，它与 Parquet 的差距会缩小。在网络或对象存储上，压缩格式传输的字节更少，通常反而占优。这正是 §2.4 给出的适用条件：此处排名只针对本地热缓存下的重复读取。

# %% [markdown]
# <a id="1-generate-the-benchmark-panel"></a>
#
# ## 1. 生成基准面板
#
# `generate_ohlcv_data` 通过固定随机种子为每个标的生成随机游走，得到可确定性复现的 OHLCV 面板，避免每次运行使用的数据不同而干扰格式比较。L 规模为 100 个标的 × 10,000 根一分钟行情柱，共 100 万（1 M）行。行情分布在 26 个常规交易时段上，每个完整时段有 390 根行情柱，因此面板具有真实分钟数据中的隔夜和周末间隔。各标的共用相同的交易时段网格，这与同步行情柱面板的结构一致。

# %%
ohlcv_df = generate_ohlcv_data(n_symbols=N_SYMBOLS, n_rows=N_ROWS_PER_SYMBOL)
ohlcv_pandas = ohlcv_df.to_pandas()

panel_summary = pl.DataFrame(
    {
        "field": [
            "scale",
            "symbols",
            "rows per symbol",
            "total rows",
            "in-memory size (Polars, MB)",
            "in-memory size (pandas, MB)",
        ],
        "value": [
            ACTIVE_SCALE,
            f"{N_SYMBOLS:,}",
            f"{N_ROWS_PER_SYMBOL:,}",
            f"{len(ohlcv_df):,}",
            f"{estimate_memory_mb(ohlcv_df):.2f}",
            f"{estimate_memory_mb(ohlcv_pandas):.2f}",
        ],
    }
)
panel_summary

# %%
total_rows = len(ohlcv_df)
results: list[BenchmarkResult] = []

# %% [markdown]
# <a id="2-csv--universal-baseline"></a>
#
# ## 2. CSV：通用基准
#
# CSV 是用作基准的行式格式。人可以直接阅读，文件不压缩，也没有内置的数据模式。其他三种格式都与它对比。

# %%
csv_path = BENCHMARK_DIR / f"ohlcv_{ACTIVE_SCALE.lower()}.csv"

write_time, _ = time_write(lambda: ohlcv_df.write_csv(csv_path))
csv_size = csv_path.stat().st_size
results.append(BenchmarkResult("CSV", "write", write_time, csv_size, total_rows))


def read_csv_materialized() -> pl.DataFrame:
    return force_materialize_polars(pl.read_csv(csv_path))


read_time, csv_result = time_read(read_csv_materialized)
validate_result(csv_result, total_rows, "CSV read")
results.append(BenchmarkResult("CSV", "read", read_time, csv_size, total_rows))


def read_csv_columnar() -> pl.DataFrame:
    return force_materialize_polars(pl.read_csv(csv_path, columns=["close", "volume"]))


columnar_time, _ = time_read(read_csv_columnar)
results.append(BenchmarkResult("CSV", "columnar_read", columnar_time, csv_size, total_rows))

# %% [markdown]
# <a id="3-parquet--compressed-columnar-standard"></a>
#
# ## 3. Parquet：压缩列式存储标准
#
# Parquet 结合行组布局、字典编码和 Snappy 压缩，因此是分析型工作负载的常用选择。做列投影时，每个行组中只需读取所选列对应的数据块。

# %%
parquet_path = BENCHMARK_DIR / f"ohlcv_{ACTIVE_SCALE.lower()}.parquet"

write_time, _ = time_write(lambda: ohlcv_df.write_parquet(parquet_path))
parquet_size = parquet_path.stat().st_size
results.append(BenchmarkResult("Parquet", "write", write_time, parquet_size, total_rows))


def read_parquet_materialized() -> pl.DataFrame:
    return force_materialize_polars(pl.read_parquet(parquet_path))


read_time, parquet_result = time_read(read_parquet_materialized)
validate_result(parquet_result, total_rows, "Parquet read")
results.append(BenchmarkResult("Parquet", "read", read_time, parquet_size, total_rows))


def read_parquet_columnar() -> pl.DataFrame:
    return force_materialize_polars(pl.read_parquet(parquet_path, columns=["close", "volume"]))


columnar_time, _ = time_read(read_parquet_columnar)
results.append(BenchmarkResult("Parquet", "columnar_read", columnar_time, parquet_size, total_rows))

# %% [markdown]
# <a id="4-feather-arrow-ipc--zero-copy-interchange"></a>
#
# ## 4. Feather（Arrow IPC）：零拷贝数据交换
#
# Feather 通过内存映射打开文件。单独调用 `read_ipc` 几乎立即返回，因为此时尚未真正读取数据字节。这里分别记录仅打开文件句柄的时间，以及把所需列实际载入内存的时间。能够与其他格式对比的是后一个数。

# %%
feather_path = BENCHMARK_DIR / f"ohlcv_{ACTIVE_SCALE.lower()}.feather"

write_time, _ = time_write(lambda: ohlcv_df.write_ipc(feather_path))
feather_size = feather_path.stat().st_size
results.append(BenchmarkResult("Feather", "write", write_time, feather_size, total_rows))

gc.collect()
start = time.perf_counter()
_ = pl.read_ipc(feather_path)  # 原始文件句柄：已建立内存映射，数据仍未实际载入
raw_handle_time = time.perf_counter() - start


def read_feather_materialized() -> pl.DataFrame:
    return force_materialize_polars(pl.read_ipc(feather_path))


read_time, feather_result = time_read(read_feather_materialized)
validate_result(feather_result, total_rows, "Feather read")
results.append(BenchmarkResult("Feather", "read", read_time, feather_size, total_rows))


def read_feather_columnar() -> pl.DataFrame:
    return force_materialize_polars(pl.read_ipc(feather_path, columns=["close", "volume"]))


columnar_time, _ = time_read(read_feather_columnar)
results.append(BenchmarkResult("Feather", "columnar_read", columnar_time, feather_size, total_rows))

# %% [markdown]
# <a id="5-hdf5--legacy-scientific-container"></a>
#
# ## 5. HDF5：传统科学数据容器
#
# 一些研究代码库早于 Parquet 出现，至今仍在使用 HDF5。`pandas.HDFStore` 在此采用的 `fixed` 格式不支持列投影。因此，为公平起见，我们把它的选列读取时间记为完整读取时间。

# %%
hdf5_path = BENCHMARK_DIR / f"ohlcv_{ACTIVE_SCALE.lower()}.h5"


def write_hdf5() -> None:
    with pd.HDFStore(hdf5_path, mode="w") as store:
        store["ohlcv"] = ohlcv_pandas


write_time, _ = time_write(write_hdf5)
hdf5_size = hdf5_path.stat().st_size
results.append(BenchmarkResult("HDF5", "write", write_time, hdf5_size, total_rows))


def read_hdf5_materialized() -> pd.DataFrame:
    with pd.HDFStore(hdf5_path, mode="r") as store:
        df = store["ohlcv"]
    return force_materialize_pandas(df)


read_time, hdf5_result = time_read(read_hdf5_materialized)
validate_result(hdf5_result, total_rows, "HDF5 read")
results.append(BenchmarkResult("HDF5", "read", read_time, hdf5_size, total_rows))
# 固定格式 HDF5 不支持列投影。这里填入完整读取时间，使比较图中也能显示该格式相应的值。
results.append(BenchmarkResult("HDF5", "columnar_read", read_time, hdf5_size, total_rows))

# %% [markdown]
# <a id="6-results-summary"></a>
#
# ## 6. 汇总结果

# %%
results_df = pl.DataFrame(
    [
        {
            "format": r.name,
            "operation": r.operation,
            "time_s": r.time_seconds,
            "size_mb": r.size_bytes / 1e6,
            "throughput_M_rows_s": r.rows_per_second / 1e6,
        }
        for r in results
    ]
)

# %%
write_summary = (
    results_df.filter(pl.col("operation") == "write")
    .select(["format", "time_s", "size_mb", "throughput_M_rows_s"])
    .sort("time_s")
)
write_summary

# %%
read_summary = (
    results_df.filter(pl.col("operation") == "read")
    .select(["format", "time_s", "throughput_M_rows_s"])
    .sort("time_s")
)
read_summary

# %%
columnar_summary = (
    results_df.filter(pl.col("operation") == "columnar_read")
    .select(["format", "time_s", "throughput_M_rows_s"])
    .sort("time_s")
)
columnar_summary

# %%
full_read = results_df.filter(pl.col("operation") == "read").select(["format", "time_s"])
col_read = (
    results_df.filter(pl.col("operation") == "columnar_read")
    .select(["format", "time_s"])
    .rename({"time_s": "columnar_time_s"})
)
projection_speedup = (
    full_read.join(col_read, on="format")
    .with_columns(speedup=pl.col("time_s") / pl.col("columnar_time_s"))
    .select(["format", "time_s", "columnar_time_s", "speedup"])
    .sort("speedup", descending=True)
)
projection_speedup

# %% [markdown]
# 仅建立内存映射还不足以使用数据，仍需实际载入。下面列出 `read_ipc` 返回原始句柄的时间，只为显示它与真正读取 Feather 数据的差距；该时间不纳入格式间的比较。

# %%
# 显示文字：Feather 原始文件句柄（已映射，尚未实际载入）：`{raw_handle_time:.4f}` 秒
print(f"Feather raw handle (memory-mapped, not materialized): {raw_handle_time:.4f} s")

# %% [markdown]
# <a id="7-visualisation"></a>
#
# ## 7. 可视化比较

# %%
fig = make_subplots(
    rows=1,
    cols=3,
    subplot_titles=["Read", "Write", "Size"],
    horizontal_spacing=0.12,
)

read_data = results_df.filter(pl.col("operation") == "read").sort("time_s")
write_data = results_df.filter(pl.col("operation") == "write").sort("time_s")
size_data = results_df.filter(pl.col("operation") == "write").sort("size_mb")

fig.add_trace(
    go.Bar(
        y=read_data["format"].to_list(),
        x=read_data["time_s"].to_list(),
        orientation="h",
        marker_color=COLORS["blue"],
        text=[f"{t:.3f}s" for t in read_data["time_s"].to_list()],
        textposition="outside",
        cliponaxis=False,
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Bar(
        y=write_data["format"].to_list(),
        x=write_data["time_s"].to_list(),
        orientation="h",
        marker_color=COLORS["amber"],
        text=[f"{t:.3f}s" for t in write_data["time_s"].to_list()],
        textposition="outside",
        cliponaxis=False,
    ),
    row=1,
    col=2,
)
fig.add_trace(
    go.Bar(
        y=size_data["format"].to_list(),
        x=size_data["size_mb"].to_list(),
        orientation="h",
        marker_color=COLORS["slate"],
        text=[f"{s:.1f} MB" for s in size_data["size_mb"].to_list()],
        textposition="outside",
        cliponaxis=False,
    ),
    row=1,
    col=3,
)

# 显示文字：秒（对数刻度）
fig.update_xaxes(title_text="Seconds (log)", row=1, col=1, type="log")
fig.update_xaxes(title_text="Seconds (log)", row=1, col=2, type="log")
fig.update_xaxes(title_text="MB", row=1, col=3)

_scale_word = {"S": "Small", "M": "Medium", "L": "Large"}.get(ACTIVE_SCALE, ACTIVE_SCALE)
# 显示文字：基准面板：规模 `{_scale_word}`，共 `{total_rows:,}` 行
print(f"Benchmark panel: {_scale_word} scale, {total_rows:,} rows")
# 显示文字：各格式的读取时间、写入时间与文件大小
fig.update_layout(
    title_text="Read time, write time and file size by format",
    height=400,
    showlegend=False,
    paper_bgcolor=COLORS["bg_light"],
    plot_bgcolor=COLORS["bg_light"],
    # 加宽右边距，避免“XX.X MB”或“X.XXs”这样的数值标签被裁掉。
    margin=dict(l=60, r=80, t=70, b=50),
)

# 显示文字：三幅水平条形图中，每种格式各占一个横条。左图与中图分别以对数刻度展示读写时间，每条都标注秒数，耗时最短的排在底部。右图在线性刻度上以 MB 展示文件大小，沿用同样的标注和排序方式。三幅图中的格式次序并不相同。
show_plotly_with_alt(
    fig,
    "Three horizontal-bar panels, one per format in each. The left and middle plot read and "
    "write time on logarithmic axes, each bar labelled with its time in seconds and the "
    "bars sorted shortest at the bottom. The right plots file size in megabytes on a linear "
    "axis, each bar labelled and sorted the same way. The ordering of the formats differs "
    "between the three panels.",
)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# - **建立内存映射与实际读取是两件事。** 获取 Feather 原始句柄几乎可以立即返回，这是因为数据页尚未被访问。首次访问页面时才会付出读取代价。实际将数据载入内存，才把四种格式放到了同一比较基础上；上图画的就是这项测量结果。
# - **没有一种格式在三个维度全部领先。** 读得最快、写得最快、磁盘占用最小的并非同一种格式。应根据实际瓶颈作取舍：面板只写一次、经常读取，与需要通过网络移动文件，是两种不同的使用场景。
# - **列式格式的优势来自列投影，CSV 无法真正跳过前面的字段。** 对 Parquet 和 Feather，只读几列的代价大致随所选列数变化。CSV 几乎得不到这种好处，因为即使只想访问一行中靠后的字段，也要先解析前面的字段。
# - **压缩减小的是磁盘文件。** Parquet 写出的面板大小只是 CSV 的一小部分；但重新读入后，两者对内存的占用相同，因为最终落入了相同的 Arrow 缓冲区。格式选择会影响磁盘和网络开销，不能改变数据已经载入后的内存成本。
# - **HDF5 的固定格式按整块操作。** 可以一次读写整份面板，但不能做列投影。
#
# <a id="format-picks"></a>
#
# ### 怎样选择格式
#
# - **长期保存、云端存储或跨语言使用**：Parquet。
# - **在本地 Python 工具之间交换数据**：Feather。
# - **需要追加数据的传统科学计算 Python 流程**：HDF5。
# - **供人直接检查或少量导出**：CSV。
#
# <a id="cross-references"></a>
#
# ### 相关笔记本
#
# - 针对同一面板比较**数据库引擎**：`21_storage_benchmark_database`。
# - **Parquet 上的日常数据维护**：`19_incremental_updates`。
# - **由库提供的底层存储操作**：`18_data_management`。

# %%
_results_csv = save_benchmark_results(results, "formats")
