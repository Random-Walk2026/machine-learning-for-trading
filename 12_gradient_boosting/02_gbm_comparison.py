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
# <a id="gbm-library-benchmark-sklearn-vs-xgboost-vs-lightgbm-vs-catboost"></a>
#
# # GBM 库基准测试：sklearn、XGBoost、LightGBM 与 CatBoost
#
# **Docker 镜像**：`ml4t-gpu`
#
# **第 12 章 §12.2**：主力模型——梯度提升机
#
# <a id="purpose"></a>
#
# ## 目的
# 在 CPU 和 GPU 上比较四种梯度提升实现，测量预测准确性（IC）、训练用时和内存消耗，为实际选择软件库提供具体数据，避免仅凭经验判断。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
# - 比较 sklearn 的 HistGradientBoosting、XGBoost、LightGBM 和 CatBoost。
# - 在真实金融数据集上测量 GPU 加速比。
# - 理解模型复杂度（轻量、中等、重型预设）如何影响准确性、速度和内存之间的权衡。
# - 演示单调约束和 SHAP 依赖分析。
#
# <a id="cross-references"></a>
#
# ## 交叉参考
# - **§12.2**：库的比较与 GPU 训练。
# - **相关笔记本**：`04_optuna_tuning` 介绍超参数优化。
# - **相关笔记本**：`08_shap_analysis` 介绍 SHAP 基础。

# %%
# 中文说明
# GBM 库基准测试：比较 sklearn、XGBoost、LightGBM 和 CatBoost 的准确性、速度与内存开销。
"""GBM Library Benchmark - compare sklearn, XGBoost, LightGBM and CatBoost on accuracy, speed and memory."""

# 应先导入 torch，再导入 ml4t.diagnostic。ml4t.diagnostic 会通过其依赖间接调用 dlopen，加载系统中较旧的 `libcudart.so.12`，使符号解析优先使用该版本。若在此之后才导入 torch，导入就会失败，报错为 `undefined symbol: cudaGetDriverEntryPointByVersion`。
import gc
import os
import subprocess
import time
import warnings
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import psutil
import torch  # noqa: F401
from IPython.display import Markdown, display
from ml4t.diagnostic.metrics import cross_sectional_ic_series
from sklearn.metrics import ndcg_score

from case_studies.utils.gbm import (
    create_model,
    load_gbm_config,
)

# 在数组上拟合且提供 eval_set 时，LightGBM 会生成并记录特征名。sklearn 对没有列名可比的数组每次预测都会警告。这里只过滤这一条消息，不屏蔽整个警告类别；训练和预测不受影响。
warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names",
    category=UserWarning,
    module="sklearn.utils.validation",
)


def cross_sectional_ic_mean(y_true, y_pred, dates, symbols):
    pred_df = pl.DataFrame({"timestamp": dates, "symbol": symbols, "prediction": y_pred})
    ret_df = pl.DataFrame({"timestamp": dates, "symbol": symbols, "forward_return": y_true})
    ic_per_date = cross_sectional_ic_series(
        pred_df,
        ret_df,
        pred_col="prediction",
        ret_col="forward_return",
        date_col="timestamp",
        entity_col="symbol",
    )
    ic_clean = ic_per_date.drop_nulls("ic")
    return float(ic_clean["ic"].mean()) if ic_clean.height else float("nan")


from utils.modeling import load_modeling_dataset
from utils.paths import get_chapter_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLOR_CYCLER, show_with_alt

# 每个库在 CPU 图和 GPU 图中共用一种颜色。COLOR_CYCLER 的前四种颜色在视觉上易区分；蓝色、蓝灰色和中性色都接近藏青，用于分组柱状图时难以分辨。
LIB_COLORS = {
    "sklearn_hgb": COLOR_CYCLER[0],  # 藏青色
    "xgboost": COLOR_CYCLER[1],  # 金色
    "lightgbm": COLOR_CYCLER[2],  # 铜色
    "catboost": COLOR_CYCLER[3],  # 绿色
}


def report_no_gpu(section: str) -> None:
    # 中文说明
    # 明确提示某 GPU 小节未生成结果，使空白小节的原因清楚。
    """Say a GPU section produced nothing, so an empty section reads as an absence."""
    # 显示文字：**`{section}`**：本次运行未检测到 GPU，因此本节没有结果。其测量内容见上方说明。
    display(
        Markdown(
            f"**{section}**: no GPU was detected in this run, so this "
            "section is empty. The prose above describes what it measures."
        )
    )


# %% [markdown]
# <a id="gpu-detection"></a>
#
# ### 检测 GPU
# 探测 NVIDIA GPU 是否可用，并测试各 GBM 库的 GPU 后端，以确定应纳入哪些基准配置。


# %%
def detect_gpu_capabilities() -> dict[str, Any]:
    # 中文说明
    # 检测各 GBM 库可用的 GPU 后端。
    #
    # 先通过 nvidia-smi 探测 NVIDIA GPU，再用每个库做一次小规模拟合测试。
    """Detect available GPU backends for each GBM library.

    Probes NVIDIA GPU via nvidia-smi, then tests tiny fits for each library.
    """
    caps: dict[str, Any] = {
        "has_nvidia": False,
        "gpu_name": "none",
        "gpu_vram_mb": 0,
        "xgboost_cuda": False,
        "lightgbm_cuda": False,
        "catboost_gpu": False,
    }

    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if out.returncode == 0:
            parts = out.stdout.strip().split(", ")
            caps["has_nvidia"] = True
            caps["gpu_name"] = parts[0]
            caps["gpu_vram_mb"] = int(parts[1]) if len(parts) > 1 else 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    if caps["has_nvidia"]:
        _X = np.random.randn(20, 3).astype(np.float32)
        _y = np.random.randn(20).astype(np.float32)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                import xgboost as xgb

                xgb.XGBRegressor(
                    n_estimators=2, device="cuda", tree_method="hist", verbosity=0
                ).fit(_X, _y)
                caps["xgboost_cuda"] = True
            except Exception:
                pass
            try:
                import lightgbm as lgb

                lgb.LGBMRegressor(n_estimators=2, device="cuda", verbose=-1).fit(_X, _y)
                caps["lightgbm_cuda"] = True
            except Exception:
                pass
            try:
                import catboost as cb

                cb.CatBoostRegressor(
                    iterations=2, task_type="GPU", verbose=0, allow_writing_files=False
                ).fit(_X, _y)
                caps["catboost_gpu"] = True
            except Exception:
                pass

    return caps


# %% tags=["parameters"]
CASE_STUDY = "etfs"
LABEL = "fwd_ret_21d"
# 0 = all symbols
MAX_SYMBOLS = 0
SEED = 42
# 限制并行度以模拟典型读者的机器。所有库均限制为 N_JOBS 个线程，启动脚本时也需要设置相应参数。
# OMP_NUM_THREADS=N_JOBS so sklearn_hgb's OpenMP path is bounded too.
N_JOBS = 8


# %%
set_global_seeds(SEED)
# %%
CHAPTER_DIR = get_chapter_dir(12)
OUTPUT_DIR = CHAPTER_DIR / "output" / "benchmark"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# <a id="1-gpu-detection"></a>
#
# ## 1. 检测 GPU
#
# 探测系统中可用的 GPU。XGBoost 和 LightGBM 直接使用 CUDA，CatBoost 使用自己的 GPU 后端；sklearn 不支持 GPU。

# %%
gpu_caps = detect_gpu_capabilities()

gpu_info = pl.DataFrame([{"capability": k, "value": str(v)} for k, v in gpu_caps.items()])
gpu_info

# %%
HAS_GPU = gpu_caps.get("has_nvidia", False)
GPU_LIBRARIES = []
if HAS_GPU:
    if gpu_caps.get("xgboost_cuda"):
        GPU_LIBRARIES.append("xgboost")
    if gpu_caps.get("lightgbm_cuda"):
        GPU_LIBRARIES.append("lightgbm")
    if gpu_caps.get("catboost_gpu"):
        GPU_LIBRARIES.append("catboost")

# 显示文字：GPU 是否可用：`{HAS_GPU}`
print(f"GPU available: {HAS_GPU}")
if HAS_GPU:
    # 显示文字：GPU 名称：`{gpu_caps.get('gpu_name', 'unknown')}`
    print(f"GPU name: {gpu_caps.get('gpu_name', 'unknown')}")
    # 显示文字：支持 GPU 的库（仅 CUDA）：`{GPU_LIBRARIES}`
    print(f"GPU-capable libraries (CUDA only): {GPU_LIBRARIES}")
else:
    # 显示文字：未检测到 NVIDIA GPU，只执行 CPU 基准
    print("No NVIDIA GPU detected; running the CPU-only benchmark")

# %% [markdown]
# <a id="2-load-benchmark-data"></a>
#
# ## 2. 加载基准数据
#
# 以 ETF 数据集（99 个证券代码、约 251K 行、71 个特征）作为基准。仅取滚动向前验证的一折，避免完整交叉验证的开销，同时保留符合实际的训练/测试时间切分。

# %%
mds = load_modeling_dataset(CASE_STUDY, LABEL, max_symbols=MAX_SYMBOLS)
split = mds.splits[0]  # 只取第一折
df = mds.dataset.to_pandas()
date_col = mds.date_col
FEATURE_COLS = mds.feature_names

train_mask = (df[date_col] >= split["train_start"]) & (df[date_col] <= split["train_end"])
test_mask = (df[date_col] >= split["val_start"]) & (df[date_col] <= split["val_end"])

primary_entity_col = mds.entity_cols[0]

X_train = df.loc[train_mask, FEATURE_COLS].values
y_train = df.loc[train_mask, mds.label_col].values
X_test = df.loc[test_mask, FEATURE_COLS].values
y_test = df.loc[test_mask, mds.label_col].values
dates_train = df.loc[train_mask, date_col].values
symbols_train = df.loc[train_mask, primary_entity_col].values
dates_test = df.loc[test_mask, date_col].values
symbols_test = df.loc[test_mask, primary_entity_col].values

# 删除标签为 NaN 的行
train_valid = np.isfinite(y_train)
test_valid = np.isfinite(y_test)
X_train, y_train = X_train[train_valid], y_train[train_valid]
X_test, y_test = X_test[test_valid], y_test[test_valid]
dates_train, symbols_train = dates_train[train_valid], symbols_train[train_valid]
dates_test, symbols_test = dates_test[test_valid], symbols_test[test_valid]

print(f"Dataset: {CASE_STUDY}")
# 显示文字：训练集：`{len(X_train):,}` 行（`{str(split['train_start'])[:10]}` → `{str(split['train_end'])[:10]}`）
print(
    f"  Train: {len(X_train):,} rows ({str(split['train_start'])[:10]} → {str(split['train_end'])[:10]})"
)
# 显示文字：测试集：`{len(X_test):,}` 行（`{str(split['val_start'])[:10]}` → `{str(split['val_end'])[:10]}`）
print(
    f"  Test:  {len(X_test):,} rows ({str(split['val_start'])[:10]} → {str(split['val_end'])[:10]})"
)
# 显示文字：特征数：`{len(FEATURE_COLS)}`
print(f"  Features: {len(FEATURE_COLS)}")


# %% [markdown]
# <a id="3-benchmark-infrastructure"></a>
#
# ## 3. 基准测试框架
#
# 定义测试网格：4 个库 × 3 种预设 × {CPU, GPU}。用 RSS 差值跟踪内存，即进程在训练前后的常驻内存差。


# %%
def get_rss_mb() -> float:
    # 中文说明
    # 当前进程的 RSS，单位为 MB。
    """Current process RSS in MB."""
    return psutil.Process().memory_info().rss / 1e6


# %%
CPU_LIBRARIES = ["sklearn_hgb", "xgboost", "lightgbm", "catboost"]
PRESET_NAMES = ["light", "medium", "heavy"]

# 构建基准配置网格
benchmark_grid = []
for preset in PRESET_NAMES:
    for lib in CPU_LIBRARIES:
        benchmark_grid.append({"library": lib, "preset": preset, "device": "cpu"})
    if HAS_GPU:
        for lib in GPU_LIBRARIES:
            benchmark_grid.append({"library": lib, "preset": preset, "device": "cuda"})

n_cpu = sum(1 for r in benchmark_grid if r["device"] == "cpu")
n_gpu = sum(1 for r in benchmark_grid if r["device"] == "cuda")
# 显示文字：基准网格：`{len(benchmark_grid)}` 种配置（`{n_cpu}` 个 CPU 配置，`{n_gpu}` 个 GPU 配置）
print(f"Benchmark grid: {len(benchmark_grid)} configurations ({n_cpu} CPU + {n_gpu} GPU)")

# 显示各预设配置
for name in PRESET_NAMES:
    cfg = load_gbm_config(name)
    # 显示文字：`{name:8s}`：`{cfg['n_trees']}` 棵树，深度 `{cfg['max_depth']}`，学习率 `{cfg['lr']}`
    print(f"  {name:8s}: {cfg['n_trees']} trees, depth={cfg['max_depth']}, lr={cfg['lr']}")

# %% [markdown]
# <a id="4-run-benchmark"></a>
#
# ## 4. 运行基准
#
# 各配置均在完整训练集上拟合，在测试集上预测。记录 IC、实际经过的训练时间，以及 RSS 内存差值。

# %%
results = []

for i, run in enumerate(benchmark_grid):
    lib, preset, device = run["library"], run["preset"], run["device"]
    config = load_gbm_config(preset)
    label = f"{lib}/{preset}/{device}"

    # 创建模型，将各库的并行线程数限制为 N_JOBS
    model = create_model(lib, config, device=device)
    if lib in ("xgboost", "lightgbm"):
        model.set_params(n_jobs=N_JOBS)
    elif lib == "catboost":
        model.set_params(thread_count=N_JOBS)
    # sklearn_hgb 遵循运行环境设置的 OMP_NUM_THREADS

    # 测量内存前强制进行垃圾回收
    gc.collect()
    rss_before = get_rss_mb()

    # 训练并计时
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    elapsed = time.perf_counter() - t0

    rss_after = get_rss_mb()
    mem_delta = max(0, rss_after - rss_before)

    # 单独为预测计时，将 IC 计算排除在外以测量纯推理速度。第一次调用用于预热，避免首次预测的内存分配影响计时；第二次调用才计时。吞吐量以行/秒报告。
    _ = model.predict(X_test[: min(1024, len(X_test))])
    t1 = time.perf_counter()
    y_pred_test = model.predict(X_test)
    predict_test_elapsed = time.perf_counter() - t1
    t2 = time.perf_counter()
    y_pred_train = model.predict(X_train)
    predict_train_elapsed = time.perf_counter() - t2

    train_ic = cross_sectional_ic_mean(y_train, y_pred_train, dates_train, symbols_train)
    test_ic = cross_sectional_ic_mean(y_test, y_pred_test, dates_test, symbols_test)

    predict_throughput = (
        len(X_test) / predict_test_elapsed if predict_test_elapsed > 0 else float("nan")
    )

    results.append(
        {
            "library": lib,
            "preset": preset,
            "device": device,
            "test_ic": round(test_ic, 4),
            "train_ic": round(train_ic, 4),
            "time_s": round(elapsed, 2),
            "predict_test_s": round(predict_test_elapsed, 4),
            "predict_train_s": round(predict_train_elapsed, 4),
            "predict_rows_per_s": round(predict_throughput, 0),
            "mem_mb": round(mem_delta, 0),
            "n_trees": config["n_trees"],
        }
    )

    # 显示文字：[`{i + 1:2d}`/`{len(benchmark_grid)}`] `{label:35s}`，IC=`{test_ic:+.4f}`，训练 `{elapsed:6.2f}` 秒，预测 `{predict_test_elapsed:.4f}` 秒（`{predict_throughput / 1000.0:5.1f}` 千行/秒），内存变化 `{mem_delta:5.0f}` MB
    print(
        f"  [{i + 1:2d}/{len(benchmark_grid)}] {label:35s}  IC={test_ic:+.4f}  "
        f"fit={elapsed:6.2f}s  pred={predict_test_elapsed:.4f}s ({predict_throughput / 1e3:5.1f}k rows/s)  {mem_delta:5.0f} MB"
    )

    # 释放模型，避免内存不断累积
    del model
    gc.collect()

# 显示文字：已完成 `{len(results)}` 次基准测试
print(f"\nCompleted {len(results)} benchmark runs")

# %%
# 保存原始基准结果
results_df = pl.DataFrame(results)
benchmark_path = OUTPUT_DIR / "gbm_benchmark.parquet"
results_df.write_parquet(benchmark_path)
# 打印仓库相对路径，避免输出中出现本机或容器的绝对路径，例如 Docker 下的 /app/...。
# 显示文字：基准结果已保存至 `{benchmark_path.relative_to(CHAPTER_DIR.parent)}`
print(f"Saved benchmark results to {benchmark_path.relative_to(CHAPTER_DIR.parent)}")

# %% [markdown]
# <a id="5-accuracy-results-ic"></a>
#
# ## 5. 准确性结果（IC）
#
# 按库、预设和设备列出测试 IC。只看一折，这个量级的差距不足以判定优劣：各结果都没有区间估计，应关注符号和分布范围，不宜按数值排序下结论。

# %%
# IC 透视表：库 × 预设，仅 CPU
ic_cpu = (
    results_df.filter(pl.col("device") == "cpu")
    .pivot(on="library", index="preset", values="test_ic")
    .sort("preset")
)
ic_cpu

# %%
if HAS_GPU:
    # IC 比较：逐库对比 CPU 与 GPU
    ic_device = (
        results_df.filter(pl.col("library").is_in(GPU_LIBRARIES))
        .pivot(on="device", index=["library", "preset"], values="test_ic")
        .sort(["library", "preset"])
    )
    from IPython.display import display

    display(ic_device)

# %% [markdown]
# **解读**：ETF 证券池的一折滚动向前测试中，各库在各预设下的测试 IC 都为负，范围见上表。这不能据以评价整个 GBM 模型家族，它展示的是未经调参、用噪声较多的 ETF 特征回归 21 天收益率这个具体设定的样本外表现。本基准可回答*工程问题*（下方的耗时、内存和 GPU 行为）；准确性应在调好超参数后用多折交叉验证判断（见 `04_optuna_tuning`）。同一库的 CPU 和 GPU 实现可能因浮点精度产生不同预测，GPU 直方图分箱通常使用 FP32。上表 CPU 与 CUDA 列的 IC 不同正反映了这一点，不能据此认为实现出错。

# %% [markdown]
# <a id="6-training-time-results"></a>
#
# ## 6. 训练时间结果
#
# 实际训练耗时反映硬件与算法效率。线程数适中时，LightGBM 的直方图法通常在 CPU 上最快；树数量较大时，CatBoost 和 XGBoost 往往从 GPU 获得最大加速。

# %%
# CPU 耗时透视表：库 × 预设
time_cpu = (
    results_df.filter(pl.col("device") == "cpu")
    .pivot(on="library", index="preset", values="time_s")
    .sort("preset")
)
time_cpu

# %% [markdown]
# **CPU 线程设置。** 所有模型都按 `N_JOBS=8` 构造：XGBoost/LightGBM 用 `n_jobs=8`，CatBoost 用 `thread_count=8`。脚本启动时再设置 `OMP_NUM_THREADS=8`，使 scikit-learn 的 HistGradientBoosting 同样受到限制。八个线程代表典型读者的机器；每棵树的切分决策不依赖线程数，改变的是运行时间。

# %%
if HAS_GPU:
    # GPU 加速比
    cpu_times = results_df.filter(
        (pl.col("device") == "cpu") & pl.col("library").is_in(GPU_LIBRARIES)
    ).select(["library", "preset", "time_s"])

    gpu_times = results_df.filter(pl.col("device") == "cuda").select(
        ["library", "preset", pl.col("time_s").alias("gpu_time_s")]
    )

    speedup = cpu_times.join(gpu_times, on=["library", "preset"]).with_columns(
        speedup=pl.col("time_s") / pl.col("gpu_time_s")
    )
    from IPython.display import display

    display(speedup)

# %% [markdown]
# <a id="7-prediction-speed"></a>
#
# ## 7. 预测速度
#
# 推理延迟在两种生产场景中都重要：滚动向前回测中跨验证折的数百万次预测调用，以及实盘再平衡时的逐行情柱延迟。这里分别报告 CPU 和 GPU 在留出测试集上的 `predict()` 实际耗时，以及换算后的每秒处理行数。

# %%
# CPU 预测耗时透视表：库 × 预设
predict_cpu = (
    results_df.filter(pl.col("device") == "cpu")
    .pivot(on="library", index="preset", values="predict_test_s")
    .sort("preset")
)
predict_cpu

# %%
# 预测吞吐量，单位为行/秒，便于比较不同预设。
throughput_cpu = (
    results_df.filter(pl.col("device") == "cpu")
    .pivot(on="library", index="preset", values="predict_rows_per_s")
    .sort("preset")
)
throughput_cpu

# %%
if not HAS_GPU:
    report_no_gpu("CPU against GPU prediction speed")
else:
    # 提供 GPU 版本的库在预测时的加速比。
    cpu_pred = results_df.filter(
        (pl.col("device") == "cpu") & pl.col("library").is_in(GPU_LIBRARIES)
    ).select(["library", "preset", pl.col("predict_test_s").alias("cpu_predict_s")])
    gpu_pred = results_df.filter(pl.col("device") == "cuda").select(
        ["library", "preset", pl.col("predict_test_s").alias("gpu_predict_s")]
    )
    predict_speedup = cpu_pred.join(gpu_pred, on=["library", "preset"]).with_columns(
        speedup=pl.col("cpu_predict_s") / pl.col("gpu_predict_s")
    )
    from IPython.display import display

    display(predict_speedup)

# %% [markdown]
# **解读**：预测速度取决于树的数量、深度和库的推理实现。CatBoost 使用*对称树（oblivious trees）*，每条预测可化为按位路径查找，因此推理行为确定，树数适中时常常最快。XGBoost 与 LightGBM 遍历非对称树，在 CPU 上的推理成本相近。对典型案例的数据行数，GPU `predict()` 做批量预测通常不值得承担启动开销；上面的推理加速比比 §6 的训练加速比小，批量较小时还可能低于 1 倍。

# %% [markdown]
# <a id="8-memory-results"></a>
#
# ## 8. 内存结果
#
# RSS 差值（`fit` 前后的常驻内存之差）只给出训练内存的粗略下界：原生 C/CUDA 分配、分配器预留的内存，以及测量中途被 `gc` 回收的内存不会清晰反映在差值中。在这些数据规模下，差值主要受分配器和垃圾回收时机影响，未必反映稳定状态的模型大小。多数格子为零，少量非零值也不能稳定地给库或预设排序。这张图只说明“这里的训练可轻松容纳在数百 MB 内”，若要据以选配硬件，应使用专用分析器或峰值 RSS。

# %%
mem_cpu = (
    results_df.filter(pl.col("device") == "cpu")
    .pivot(on="library", index="preset", values="mem_mb")
    .sort("preset")
)
mem_cpu

# %% [markdown]
# <a id="9-visualization"></a>
#
# ## 9. 可视化
#
# 用三幅子图汇总全部配置的准确性、速度和内存。

# %%
cpu_df = results_df.filter(pl.col("device") == "cpu").to_pandas()
lib_order = CPU_LIBRARIES
preset_order = PRESET_NAMES
colors = LIB_COLORS

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# 子图（a）：测试 IC
for lib in lib_order:
    subset = cpu_df[cpu_df["library"] == lib]
    if subset.empty:
        continue
    x = [preset_order.index(p) for p in subset["preset"]]
    axes[0].bar(
        [xi + lib_order.index(lib) * 0.2 for xi in x],
        subset["test_ic"],
        width=0.18,
        label=lib,
        color=colors[lib],
    )
axes[0].set_xticks([i + 0.3 for i in range(len(preset_order))])
axes[0].set_xticklabels(preset_order)
axes[0].set_xlabel("Preset")
# 显示文字：测试 IC（Spearman）
axes[0].set_ylabel("Test IC (Spearman)")
# 显示文字：各预设的测试 IC
axes[0].set_title("Test IC by preset")

# 训练时间，使用对数刻度。
for lib in lib_order:
    subset = cpu_df[cpu_df["library"] == lib]
    if subset.empty:
        continue
    x = [preset_order.index(p) for p in subset["preset"]]
    axes[1].bar(
        [xi + lib_order.index(lib) * 0.2 for xi in x],
        subset["time_s"],
        width=0.18,
        label=lib,
        color=colors[lib],
    )
axes[1].set_xticks([i + 0.3 for i in range(len(preset_order))])
axes[1].set_xticklabels(preset_order)
axes[1].set_xlabel("Preset")
# 显示文字：训练时间（秒，对数刻度）
axes[1].set_ylabel("Training Time (s, log scale)")
axes[1].set_yscale("log")
# 显示文字：各预设的训练时间
axes[1].set_title("Training time by preset")

# 子图（c）：内存
for lib in lib_order:
    subset = cpu_df[cpu_df["library"] == lib]
    if subset.empty:
        continue
    x = [preset_order.index(p) for p in subset["preset"]]
    axes[2].bar(
        [xi + lib_order.index(lib) * 0.2 for xi in x],
        subset["mem_mb"],
        width=0.18,
        label=lib,
        color=colors[lib],
    )
axes[2].set_xticks([i + 0.3 for i in range(len(preset_order))])
axes[2].set_xticklabels(preset_order)
axes[2].set_xlabel("Preset")
# 显示文字：内存变化（MB，RSS）
axes[2].set_ylabel("Memory Delta (MB, RSS)")
# 显示文字：各预设新增的常驻内存
axes[2].set_title("Resident memory added by preset")

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="outside lower center", ncol=4, fontsize=9, frameon=False)
# 显示文字：各库、各预设的准确性、训练时间与内存
fig.suptitle("Accuracy, training time and memory by library and preset", fontsize=12)
# 显示文字：三幅分组柱状图共用预设横轴，每个库一根柱。左图为测试秩 IC，以零为起点；中图在对数刻度上绘制训练秒数；右图显示每次拟合增加的常驻内存，单位为 MB。
show_with_alt(
    fig,
    "Three panels of grouped bars sharing a preset axis, one bar per library. Left: "
    "test rank IC, with the bars measured from zero. Middle: training time in seconds "
    "on a log scale. Right: the resident memory each fit added, in megabytes.",
)

# %%
if not HAS_GPU:
    report_no_gpu("CPU against GPU timing")
else:
    gpu_df = results_df.filter(pl.col("device") == "cuda").to_pandas()
    cpu_gpu_libs = GPU_LIBRARIES
    gpu_colors = LIB_COLORS  # 每个库沿用 CPU 图中的颜色

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # 比较 CPU 和 GPU 的训练时间。
    for lib in cpu_gpu_libs:
        cpu_sub = cpu_df[(cpu_df["library"] == lib)]
        gpu_sub = gpu_df[(gpu_df["library"] == lib)]
        if cpu_sub.empty and gpu_sub.empty:
            continue
        offset = cpu_gpu_libs.index(lib) * 0.25
        if not cpu_sub.empty:
            x = [preset_order.index(p) for p in cpu_sub["preset"]]
            axes[0].bar(
                [xi + offset for xi in x],
                cpu_sub["time_s"].values,
                width=0.12,
                color=gpu_colors[lib],
                alpha=0.4,
                label=f"{lib} CPU",
            )
        if not gpu_sub.empty:
            x = [preset_order.index(p) for p in gpu_sub["preset"]]
            axes[0].bar(
                [xi + offset + 0.12 for xi in x],
                gpu_sub["time_s"].values,
                width=0.12,
                color=gpu_colors[lib],
                label=f"{lib} GPU",
            )
    axes[0].set_xticks([i + 0.25 for i in range(len(preset_order))])
    axes[0].set_xticklabels(preset_order)
    axes[0].set_xlabel("Preset")
    # 显示文字：训练时间（秒，对数刻度）
    axes[0].set_ylabel("Training Time (s, log scale)")
    axes[0].set_yscale("log")
    # 显示文字：训练时间：淡色 CPU 柱与实色 GPU 柱并列
    axes[0].set_title("Training time, CPU faded against GPU solid")
    axes[0].legend(fontsize=7, ncol=2)

    # 子图（b）：GPU 加速比
    speedup_pd = speedup.to_pandas()
    for lib in cpu_gpu_libs:
        sub = speedup_pd[speedup_pd["library"] == lib]
        if sub.empty:
            continue
        x = [preset_order.index(p) for p in sub["preset"]]
        axes[1].bar(
            [xi + cpu_gpu_libs.index(lib) * 0.25 for xi in x],
            sub["speedup"],
            width=0.22,
            label=lib,
            color=gpu_colors[lib],
        )
    axes[1].set_xticks([i + 0.25 for i in range(len(preset_order))])
    axes[1].set_xticklabels(preset_order)
    axes[1].set_xlabel("Preset")
    # 显示文字：加速比（CPU 耗时 / GPU 耗时）
    axes[1].set_ylabel("Speedup (CPU time / GPU time)")
    axes[1].axhline(y=1, color="gray", linestyle="--", linewidth=0.5)
    # 显示文字：CPU 耗时除以 GPU 耗时
    axes[1].set_title("CPU time divided by GPU time")
    axes[1].legend(fontsize=8)

    # 显示文字：各预设的训练时间与 GPU 加速比（`{gpu_caps.get('gpu_name', 'GPU')}`）
    fig.suptitle(
        f"Training time and GPU speedup by preset ({gpu_caps.get('gpu_name', 'GPU')})",
        fontsize=12,
    )
    # 显示文字：两幅子图共用预设横轴。左图按库显示训练耗时，淡色为 CPU，旁边的实色柱为 GPU。右图显示两者之比，虚线位于一，代表两种设备同速。
    show_with_alt(
        fig,
        "Two panels sharing a preset axis. Left: training time per library, the CPU bar "
        "faded and the GPU bar solid beside it. Right: the ratio of the two, against a "
        "dashed line at one where neither device is faster.",
    )

# %% [markdown]
# <a id="10-gpu-speedup-at-scale"></a>
#
# ## 10. 扩大数据规模后的 GPU 加速
#
# 上面的 ETF 基准较小（227K 行训练数据），GPU 启动开销与内核计算时间相当。现在改在美国股票面板（约 5M 行训练数据）上重跑中等预设，展示扩大数据规模的影响。LightGBM 的 CUDA 后端只能进行双精度计算。其文档指出，`gpu_use_dp` 开关仅适用于 OpenCL 实现（`device_type='gpu'`），而 CUDA 实现目前只支持双精度。消费级 GPU 的 FP64 吞吐量仅占 FP32 的一小部分，因此 LightGBM 的 CUDA 路径虽可运行，但从设备获得的提升远小于 XGBoost 或 CatBoost。
#
# > **请在 `ml4t-gpu` Docker 镜像中运行本篇。** 只有该镜像及 `rapids` 提供使用 `-DUSE_CUDA=1` 从源码编译的 LightGBM。本地 `uv` 虚拟环境通过 PyPI 安装的 wheel 只支持 CPU/OpenCL，不含 CUDA 构建。在 `uv` 下，`detect_gpu_capabilities()` 会报告 `lightgbm_cuda=False`，`device=='cuda'` 循环随之跳过 LightGBM，其 GPU 结果行便悄然消失。若上面的检测未同时列出 xgboost、lightgbm、catboost，则不在支持 CUDA-LightGBM 的镜像中；这样的 GPU 数字不能记录为有效结果。

# %%
scale_data_ready = False
if HAS_GPU:
    from utils.modeling import load_modeling_dataset

    try:
        scale_mds = load_modeling_dataset("us_equities_panel", "fwd_ret_1d", max_symbols=0)
    except (FileNotFoundError, ValueError) as exc:
        # 显示文字：**已跳过大规模基准**：该测试要在 `us_equities_panel` 案例上重跑中等预设，本环境无法使用它的数据产物。错误为：`{type(exc).__name__}`：`{str(exc).splitlines()[0][:200]}`。不影响前面的 ETF 基准。
        display(
            Markdown(
                "**Scale benchmark skipped**: it re-runs the medium preset on the "
                "`us_equities_panel` case study, whose artifacts this environment cannot "
                f"use. `{type(exc).__name__}: {str(exc).splitlines()[0][:200]}`. The ETF "
                "benchmark above is unaffected."
            )
        )
    else:
        scale_data_ready = True
        scale_split = scale_mds.splits[0]
        scale_df = scale_mds.dataset.to_pandas()
        scale_date = scale_mds.date_col

        scale_train = (scale_df[scale_date] >= scale_split["train_start"]) & (
            scale_df[scale_date] <= scale_split["train_end"]
        )
        X_scale = scale_df.loc[scale_train, scale_mds.feature_names].values
        y_scale = scale_df.loc[scale_train, scale_mds.label_col].values
        valid_scale = np.isfinite(y_scale)
        X_scale, y_scale = X_scale[valid_scale], y_scale[valid_scale]

        # 显示文字：大规模基准：`{X_scale.shape[0]:,}` 行，`{X_scale.shape[1]}` 个特征
        print(f"Scale benchmark: {X_scale.shape[0]:,} rows and {X_scale.shape[1]} features")

# %%
if not HAS_GPU:
    report_no_gpu("GPU speedup at scale")
elif not scale_data_ready:
    # 显示文字：**没有计时结果**：大规模数据集未加载，无数据可用于基准测试，原因见上一单元。
    display(
        Markdown(
            "**No timings**: the scale dataset did not load, so there is nothing here to "
            "benchmark. The cell above says why."
        )
    )
else:
    scale_results = []
    scale_config = load_gbm_config("medium")
    scale_libs = ["xgboost", "lightgbm", "catboost"]

    for lib in scale_libs:
        for device in ["cpu", "cuda"]:
            if device == "cuda" and lib not in GPU_LIBRARIES:
                continue
            model = create_model(lib, scale_config, device=device)
            if lib in ("xgboost", "lightgbm"):
                model.set_params(n_jobs=N_JOBS)
            elif lib == "catboost":
                model.set_params(thread_count=N_JOBS)
            gc.collect()
            t0 = time.perf_counter()
            model.fit(X_scale, y_scale)
            elapsed = time.perf_counter() - t0
            scale_results.append({"library": lib, "device": device, "time_s": round(elapsed, 2)})
            print(f"  {lib:10s} {device:4s}: {elapsed:7.2f}s")
            del model
            gc.collect()

    scale_df_results = pl.DataFrame(scale_results)
    scale_cpu = scale_df_results.filter(pl.col("device") == "cpu").select(
        ["library", pl.col("time_s").alias("cpu_s")]
    )
    scale_gpu = scale_df_results.filter(pl.col("device") == "cuda").select(
        ["library", pl.col("time_s").alias("gpu_s")]
    )
    scale_speedup = scale_cpu.join(scale_gpu, on="library").with_columns(
        speedup=(pl.col("cpu_s") / pl.col("gpu_s"))
    )
    scale_speedup

# %% [markdown]
# **解读**：若本次生成了上表，其数字只代表本机这次运行。可以推广的是三种库之所以有差异的架构原因：LightGBM 的 CUDA 后端只做双精度运算，消费级 GPU 的 FP64 吞吐量仅是 FP32 的一小部分，所以它从 GPU 受益最少，却又常是三者中 CPU 版本最快的。应把比值当作这种规律的演示，不应直接引用为普遍数字，因为它们会随机器负载、线程数和硬件改变。前面的较小 ETF 面板则展示了另一面：启动开销与内核运行时间相当，排序便不太稳定。
#
# 大规模基准的所有 CPU 配置均以 `N_JOBS` 运行，与 ETF 基准的线程数相同。因此在数据集旁标明的行数下，比较的是限制线程后的执行效率，不是高核心数机器上过度占用线程产生的差别。

# %% [markdown]
# <a id="11-monotonic-constraints-and-shap-dependence"></a>
#
# ## 11. 单调约束与 SHAP 依赖关系
#
# 单调约束要求模型服从指定方向的关系，受约束特征的作用不能反向。这里比较同一特征有无负向单调约束时的 SHAP 依赖图，以展示约束如何在保留总体关系的同时消除虚假的局部反转。

# %%
import lightgbm as lgb
import shap

# 训练无约束模型
lgb_free = lgb.LGBMRegressor(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.1,
    verbose=-1,
    random_state=42,
    n_jobs=N_JOBS,
)
lgb_free.fit(X_train, y_train)

# 找出最重要的特征，用来演示约束
importance = np.array(lgb_free.feature_importances_, dtype=float)
constraint_idx = int(np.argmax(importance))
constraint_feature = FEATURE_COLS[constraint_idx]

# 有约束模型：对最重要的特征施加单调递减约束
mc = [0] * len(FEATURE_COLS)
mc[constraint_idx] = -1
lgb_constrained = lgb.LGBMRegressor(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.1,
    monotone_constraints=mc,
    verbose=-1,
    n_jobs=N_JOBS,
    random_state=42,
)
lgb_constrained.fit(X_train, y_train)

ic_free = cross_sectional_ic_mean(y_test, lgb_free.predict(X_test), dates_test, symbols_test)
ic_con = cross_sectional_ic_mean(y_test, lgb_constrained.predict(X_test), dates_test, symbols_test)
print(f"Feature: {constraint_feature}")
# 显示文字：无约束模型的 IC：`{ic_free:.4f}`
print(f"  Unconstrained IC: {ic_free:.4f}")
# 显示文字：有约束模型的 IC：`{ic_con:.4f}`（monotone=-1）
print(f"  Constrained IC:   {ic_con:.4f}  (monotone=-1)")

# %% [markdown]
# <a id="shap-dependence-constrained-vs-unconstrained"></a>
#
# ### SHAP 依赖关系：有约束与无约束

# %%
X_sample = X_test[:200]

shap_free = shap.TreeExplainer(lgb_free).shap_values(X_sample)
shap_con = shap.TreeExplainer(lgb_constrained).shap_values(X_sample)

fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

axes[0].scatter(
    X_sample[:, constraint_idx],
    shap_free[:, constraint_idx],
    alpha=0.5,
    s=10,
    color=COLOR_CYCLER[0],
)
axes[0].set_xlabel(constraint_feature)
# 显示文字：SHAP 值（对预测的影响）
axes[0].set_ylabel("SHAP value (impact on prediction)")
# 显示文字：无约束模型
axes[0].set_title("Unconstrained model")

axes[1].scatter(
    X_sample[:, constraint_idx],
    shap_con[:, constraint_idx],
    alpha=0.5,
    s=10,
    color=COLOR_CYCLER[2],
)
axes[1].set_xlabel(constraint_feature)
# 显示文字：单调约束为 -1
axes[1].set_title("Monotone -1 constraint")

# 显示文字：SHAP 值与 `{constraint_feature}` 的关系：比较有无约束
fig.suptitle(f"SHAP value against {constraint_feature}, with and without the constraint")
# 显示文字：两幅散点图共用纵轴，在横轴绘出 `{constraint_feature}`，纵轴绘出 SHAP 值。左侧无约束模型的点散布于整个纵轴范围。右侧模型对该特征施加负向单调约束，点集中在靠近上端的狭窄带内。
show_with_alt(
    fig,
    f"Two scatter panels on one vertical scale, SHAP value against {constraint_feature}. "
    "Left, the unconstrained model: points spread over the full height of the axis. "
    "Right, the model fitted with a negative monotone constraint on that feature: the "
    "points sit in a narrow band near the top.",
)

# %% tags=["results"]
_free_span = float(shap_free[:, constraint_idx].max() - shap_free[:, constraint_idx].min())
_con_span = float(shap_con[:, constraint_idx].max() - shap_con[:, constraint_idx].min())
# 显示文字：- 该特征 SHAP 值的范围跨度：无约束 `{_free_span:.4f}`，有约束 `{_con_span:.4f}`。
# - 测试 IC：无约束 `{ic_free:.4f}`，有约束 `{ic_con:.4f}`。
display(
    Markdown(
        f"- Range of this feature's SHAP values: unconstrained {_free_span:.4f}, "
        f"constrained {_con_span:.4f}.\n"
        f"- Test IC: unconstrained {ic_free:.4f}, constrained {ic_con:.4f}."
    )
)

# %% [markdown]
# **如何读图。** 两幅图共用纵轴范围，这是比较的基础。受约束的模型并未把特征贡献弯成下降曲线，而是将它压平；常数也满足非递增约束，这是一种代价很低的满足方式。对实证关系噪声较大的特征施加单调先验，不会迫使模型找到单调信号；它也可以不再利用该特征的变化。上面打印的范围量化了这一点。
#
# 两个测试 IC 很接近。只有一次切分且没有区间估计，不能据此支持或反对施加约束。方向正确时先验值得加入，本篇却无法判明其是否正确；这需要对有无约束的模型分别跨多折评分。

# %% [markdown]
# <a id="12-learning-to-rank-worked-example-lambdamart"></a>
#
# ## 12. 学习排序实例（LambdaMART）
#
# 正文讨论了横截面选股的排序目标。这里用每日的查询组和从前瞻收益率推导的相关性等级标签，实现一套精简的 LambdaMART 流程。

# %%
rank_cols = [date_col, primary_entity_col, *FEATURE_COLS, mds.label_col]
rank_train_df = df.loc[train_mask, rank_cols].copy().sort_values(date_col)
rank_test_df = df.loc[test_mask, rank_cols].copy().sort_values(date_col)
rank_dates_test = rank_test_df[date_col].values
rank_symbols_test = rank_test_df[primary_entity_col].values

train_finite = np.isfinite(rank_train_df[mds.label_col])
test_finite = np.isfinite(rank_test_df[mds.label_col])
rank_train_df = rank_train_df.loc[train_finite].copy()
rank_test_df = rank_test_df.loc[test_finite].copy()

# %%
train_pct = rank_train_df.groupby(date_col)[mds.label_col].rank(method="first", pct=True)
test_pct = rank_test_df.groupby(date_col)[mds.label_col].rank(method="first", pct=True)

rank_train_df["relevance"] = np.minimum((train_pct * 5).astype(int), 4)
rank_test_df["relevance"] = np.minimum((test_pct * 5).astype(int), 4)

X_train_rank = rank_train_df[FEATURE_COLS].values
X_test_rank = rank_test_df[FEATURE_COLS].values
y_train_rel = rank_train_df["relevance"].values
y_test_rel = rank_test_df["relevance"].values
y_train_raw = rank_train_df[mds.label_col].values
y_test_raw = rank_test_df[mds.label_col].values

train_groups = rank_train_df.groupby(date_col).size().to_numpy()
test_groups = rank_test_df.groupby(date_col).size().to_numpy()

# 显示文字：学习排序（LTR）训练集：`{len(X_train_rank):,}` 行，`{len(train_groups):,}` 组
print(f"LTR train rows: {len(X_train_rank):,}, groups: {len(train_groups):,}")
# 显示文字：学习排序（LTR）测试集：`{len(X_test_rank):,}` 行，`{len(test_groups):,}` 组
print(f"LTR test rows:  {len(X_test_rank):,}, groups: {len(test_groups):,}")

# %%
rank_train_set = lgb.Dataset(X_train_rank, label=y_train_rel, group=train_groups)
rank_valid_set = lgb.Dataset(
    X_test_rank, label=y_test_rel, group=test_groups, reference=rank_train_set
)

lambdarank_params = {
    "objective": "lambdarank",
    "metric": "ndcg",
    "ndcg_eval_at": [10],
    "label_gain": [0, 1, 3, 7, 15],
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_data_in_leaf": 50,
    "feature_fraction": 0.8,
    "verbose": -1,
    "seed": 42,
    "num_threads": N_JOBS,
}

lambdarank_model = lgb.train(
    lambdarank_params,
    rank_train_set,
    num_boost_round=200,
    valid_sets=[rank_valid_set],
)
lambdarank_scores = lambdarank_model.predict(X_test_rank)

# 用于比较排序质量的回归基准
regression_model = lgb.train(
    {
        "objective": "regression",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_data_in_leaf": 50,
        "feature_fraction": 0.8,
        "verbose": -1,
        "seed": 42,
        "num_threads": N_JOBS,
    },
    lgb.Dataset(X_train_rank, label=y_train_raw),
    num_boost_round=200,
)
regression_scores = regression_model.predict(X_test_rank)


# %% [markdown]
# <a id="mean-group-ndcg"></a>
#
# ### 各查询组的平均 NDCG
# 在各查询组上计算平均 NDCG@k，以评估学习排序的表现。


# %%
def mean_group_ndcg(
    y_true_rel: np.ndarray, y_score: np.ndarray, groups: np.ndarray, k: int = 10
) -> float:
    offsets = np.cumsum(np.r_[0, groups])
    ndcg_values = []
    for start, end in zip(offsets[:-1], offsets[1:], strict=False):
        if (end - start) < 2:
            continue
        k_eff = min(k, end - start)
        true_group = y_true_rel[start:end].reshape(1, -1)
        score_group = y_score[start:end].reshape(1, -1)
        ndcg_values.append(ndcg_score(true_group, score_group, k=k_eff))
    return float(np.mean(ndcg_values)) if ndcg_values else np.nan


# %%
ltr_summary = pl.DataFrame(
    {
        "model": ["LambdaMART", "GBDT Regression Baseline"],
        "mean_ndcg_at_10": [
            round(mean_group_ndcg(y_test_rel, lambdarank_scores, test_groups), 4),
            round(mean_group_ndcg(y_test_rel, regression_scores, test_groups), 4),
        ],
        "test_ic_vs_raw_return": [
            round(
                cross_sectional_ic_mean(
                    y_test_raw, lambdarank_scores, rank_dates_test, rank_symbols_test
                ),
                4,
            ),
            round(
                cross_sectional_ic_mean(
                    y_test_raw, regression_scores, rank_dates_test, rank_symbols_test
                ),
                4,
            ),
        ],
    }
)
ltr_summary

# %% [markdown]
# **解读**：上表以两个指标评估每种模型。NDCG 列有其局限：LambdaMART 本来就用排序的代理损失训练，再用排序指标评分，因此在该项上占优符合实验设定，不能当成新的发现。IC 列更值得看，因为排序目标并不要求评分与收益大小相关；只看一折，两个指标可能碰巧一致，也可能碰巧不一致。
#
# 要选哪种目标，不是由其中任何一个数字决定。每次再平衡时只选排名前 k 的资产适合学习排序；用信号大小决定仓位则适合回归。无论哪一种，比较都需要多折结果才有意义。

# %% [markdown]
# <a id="13-key-takeaways"></a>
#
# ## 13. 要点
#
# 1. **单折基准不足以按准确性给各库排名。** 在 ETF 的这一折上，每个库的每种预设都得到负的测试 IC，取值范围见上表。这项基准考察的是运行时间、内存和设备行为等工程问题。要按准确性排名，需要使用调过的超参数进行多折交叉验证，见 `04_optuna_tuning`。
#
# 2. **GPU 能带来多大收益取决于库，原因在于架构。** LightGBM 的 CUDA 后端只支持双精度，而消费级 GPU 的 FP64 吞吐量仅为 FP32 的一小部分，因此 LightGBM 从 GPU 获益最少，在 CPU 上却往往最快。表中比值只代表本机的这次运行，可以推广的是各库加速比不同的原因。要运行 LightGBM 的 CUDA 路径，需要使用 `ml4t-gpu` 镜像，本地虚拟环境中的 PyPI wheel 不含 CUDA 构建。
#
# 3. **CPU 与 GPU 实现是相关但不同的估计器。** 以不同精度进行直方图分箱会改变切分点，这些差异沿整个集成模型逐级传递，最终造成的 IC 差异超过舍入误差。不能把在 GPU 上重跑视为复现了 CPU 结果。
#
# 4. **内存图给出的是下界，多数读数为零。** RSS 差值主要受内存分配器和垃圾回收的运行时机影响，也反映不出原生分配或设备端分配的内存。因此，不能用它给各库排名或确定硬件容量。这两项工作应使用专用分析器或峰值 RSS。图中展示了这种低成本测量能捕捉到什么，以及会遗漏什么。
#
# 5. **模型可以通过压平特征的贡献来满足单调约束。** 对于重要性最高的特征，施加约束后，其 SHAP 值收缩到一个窄带内，并未形成向下弯曲的曲线。两个模型的测试 IC 很接近。方向正确时，先验起到正则化作用；方向错误时，它可能让模型悄然弃用一个特征。仅凭一折无法判断属于哪种情况。
#
# 6. **排序目标和回归目标回答不同的问题。** 评分见上表。LambdaMART 使用排序代理目标训练，又用排序指标 NDCG 评分，因此它在 NDCG 上的优势符合实验设定。模型给出的分数是否也与收益大小相关，则是其目标并未要求的。若要在每次再平衡时选择资产，应选排序；若要根据信号幅度确定仓位，应选回归。
#
# **接下来**：`04_optuna_tuning` 介绍贝叶斯超参数优化，`08_shap_analysis` 介绍 SHAP 基础，`11_conformal_gbm` 介绍经过校准的不确定性区间。
