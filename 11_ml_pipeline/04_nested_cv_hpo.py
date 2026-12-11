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

# %% [markdown] tags=[]
# <a id="hyperparameter-selection-and-validation-bias"></a>
#
# # 超参数选择与验证偏差
#
# **Docker 镜像**：`ml4t`
#
# **目的**：系统地为正则化模型选择
# 超参数。本笔记本回答两个问题：
#
# 1. 在 ETF 面板上，正则化强度如何影响岭回归的表现？（alpha 网格分析）
# 2. 与嵌套交叉验证相比，超参数优化（HPO）的选择偏差会使单层交叉验证的估计虚高多少？（Cawley 和 Talbot，2010）
#
# **学习目标**
#
# - 在大跨度的正则化强度范围内考察表现是否稳定
# - 区分稳健的 alpha 平台与由噪声造成的起伏
# - 实现嵌套式向前滚动交叉验证，在内外层正确剔除标签重叠的样本并设置隔离期
# - 量化在同一份数据上优化超参数和报告表现所造成的高估
# - 对超参数搜索应用 3σ 过拟合诊断
#
# **书中对应内容**：第 11.2 节“正则化回归”（嵌套交叉验证与
# 选择偏差）。
#
# **预备知识**
#
# - 第 7 章的 21 日前瞻收益标签，位于 `case_studies/etfs/labels/fwd_ret_21d.parquet`
# - 第 8 章的 ETF 特征，位于 `case_studies/etfs/features/financial.parquet`
# - `02_regularization_paths`（岭回归的系数路径背景）
#
# **后续应用**：第 12 章将同样的嵌套交叉验证方法推广到梯度提升模型
# 维数更高的超参数空间。

# %% [markdown] tags=[]
# <a id="1-setup-and-imports"></a>
#
# ## 1. 准备环境并导入依赖

# %% tags=[]
# 中文说明
# 超参数选择与验证偏差：用嵌套交叉验证评估表现，避免选择偏差。
"""Hyperparameter Selection and Validation Bias - nested CV for unbiased performance evaluation."""

import joblib
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import polars as pl
from matplotlib.colors import LinearSegmentedColormap
from ml4t.diagnostic.splitters import WalkForwardCV
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from utils.modeling import cross_sectional_ic_mean
from utils.paths import display_path, get_case_study_dir, get_chapter_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, ml4t_diverging, show_with_alt

optuna.logging.set_verbosity(optuna.logging.WARNING)

# %% tags=["parameters"]
SEED = 42
RETRAIN = False
MAX_SYMBOLS = 0
N_SPLITS = 5
N_TRIALS = 20
CV_MAX_SPLITS = 0
CV_MAX_TRIALS = 0
ALPHA_GRID_POINTS = 23
TEST_SIZE = 200
ARTIFACT_TAG = ""

# %% tags=[]
# 配置
RANDOM_SEED = SEED
set_global_seeds(SEED)
N_SPLITS_EFFECTIVE = N_SPLITS if CV_MAX_SPLITS <= 0 else min(N_SPLITS, CV_MAX_SPLITS)
N_TRIALS_EFFECTIVE = N_TRIALS if CV_MAX_TRIALS <= 0 else min(N_TRIALS, CV_MAX_TRIALS)

# %% [markdown] tags=[]
# <a id="2-load-etf-features"></a>
#
# ## 2. 载入 ETF 特征
#
# 使用第 8 章预先计算的 ETF 特征和第 7 章的标签。

# %% tags=[]
CASE_DIR = get_case_study_dir("etfs")
FEATURES_PATH = CASE_DIR / "features" / "financial.parquet"
LABELS_PATH = CASE_DIR / "labels" / "fwd_ret_21d.parquet"

assert FEATURES_PATH.exists(), (
    f"Features not found: {FEATURES_PATH}\nRun Ch8 feature engineering first."
)
assert LABELS_PATH.exists(), f"Labels not found: {LABELS_PATH}\nRun Ch7 label engineering first."

features_df = pl.read_parquet(FEATURES_PATH).with_columns(pl.col("timestamp").cast(pl.Date))
labels_df = pl.read_parquet(LABELS_PATH).with_columns(pl.col("timestamp").cast(pl.Date))

# 连接特征与标签
TARGET_COL = "fwd_ret_21d"
ASSET_COL = "symbol"
dataset = features_df.join(labels_df, on=["timestamp", ASSET_COL], how="inner").drop_nulls(
    subset=[TARGET_COL]
)
dataset = dataset.sort(["timestamp", ASSET_COL])

if MAX_SYMBOLS > 0:
    assets = sorted(dataset[ASSET_COL].unique().to_list())[:MAX_SYMBOLS]
    dataset = dataset.filter(pl.col(ASSET_COL).is_in(assets))

# 显示文字：数据集：`{len(dataset):,}` 行
print(f"Dataset: {len(dataset):,} rows")
# 显示文字：资产数：`{dataset[ASSET_COL].n_unique()}`
print(f"Assets: {dataset[ASSET_COL].n_unique()}")
# 显示文字：日期范围：`{dataset['timestamp'].min()}` 至 `{dataset['timestamp'].max()}`
print(f"Date range: {dataset['timestamp'].min()} to {dataset['timestamp'].max()}")

# %% [markdown] tags=[]
# <a id="3-prepare-features-and-target"></a>
#
# ## 3. 准备特征与预测目标
#
# 无法计算的特征以空值表示，任何含有这类空值的行都会被删除。对这些列而言，零都有具体含义：它可以表示 252 日收益为零、波动率为零，或振荡指标处于取值范围的中部。因此，用零填充会向训练集引入虚构的观测值。被删除的行位于少数标的历史记录的开头，当时积累的数据还不足以计算长窗口特征。

# %% tags=[]
meta_cols = {"timestamp", ASSET_COL}
label_cols = {c for c in dataset.columns if c.startswith("fwd_ret")}
feature_cols = [c for c in dataset.columns if c not in meta_cols and c not in label_cols]

df = dataset.select(feature_cols + [TARGET_COL, "timestamp", ASSET_COL]).with_columns(
    [
        pl.when(pl.col(c).is_nan() | pl.col(c).is_infinite())
        .then(None)
        .otherwise(pl.col(c))
        .alias(c)
        for c in feature_cols
    ]
)
rows_before = df.height
df = df.drop_nulls(subset=feature_cols)
# 显示文字：已删除 `{rows_before - df.height:,}` 行特征向量不完整的数据
print(f"Dropped {rows_before - df.height:,} rows with an incomplete feature vector")

X = df.select(feature_cols).to_numpy()
y = df[TARGET_COL].to_numpy()

# 创建以日期时间为索引的 DataFrame，供 WalkForwardCV 使用
dates = df["timestamp"].to_list()
dates_arr = df["timestamp"].to_numpy()
symbols_arr = df[ASSET_COL].to_numpy()
df_for_cv = pd.DataFrame(X, columns=feature_cols)
df_for_cv.index = pd.DatetimeIndex(dates).tz_localize("UTC")


# 显示文字：最终数据集：`{X.shape[0]}` 个样本，`{X.shape[1]}` 个特征
print(f"Final dataset: {X.shape[0]} samples, {X.shape[1]} features")
# 显示文字：预测目标：`{TARGET_COL}`
print(f"Target: {TARGET_COL}")

# %% [markdown] tags=[]
# ---
# <a id="part-a-alpha-grid-analysis"></a>
#
# # A 部分：alpha 网格分析
#
# 优化超参数之前，应先了解表现如何随正则化强度变化。观察这样一张**表现曲面**可以回答：
#
# - 有没有一片表现稳定的平台区域？
# - 表现是否起伏很大，对 alpha 的选择很敏感？
# - 应选择单个 alpha，还是采用多个 alpha 的集成？
#
# 在运行 Optuna 之前，这项分析就能为我们制定超参数搜索策略提供依据。

# %% [markdown] tags=[]
# <a id="4-define-alpha-grid-and-evaluation-function"></a>
#
# ## 4. 定义 alpha 网格与评估函数

# %% tags=[]
ALPHAS = np.logspace(-2, 9, ALPHA_GRID_POINTS)
LABEL_HORIZON = 21  # 标签向前覆盖的交易日数，也就是每次切分所需剔除的重叠期

# %% [markdown] tags=[]
# <a id="evaluate-alpha-grid"></a>
#
# ### 评估 alpha 网格
#
# 在整个 alpha 范围上执行向前滚动交叉验证，返回每个 alpha 在每一折的 IC。


# %% tags=[]
def evaluate_alpha_grid(
    X: np.ndarray,
    y: np.ndarray,
    df_cv: pd.DataFrame,
    alphas: np.ndarray,
    n_splits: int,
    test_size: int,
    label_horizon: int,
) -> pd.DataFrame:
    # 中文说明
    # 对每一折的交叉验证，在一组 alpha 网格上评估岭回归。
    #
    # 返回含有 fold、alpha、ic 三列的 DataFrame。
    """
    Evaluate Ridge regression across a grid of alphas for each CV fold.

    Returns DataFrame with columns: fold, alpha, ic
    """
    results = []

    cv = WalkForwardCV(
        n_splits=n_splits,
        test_size=test_size,
        label_horizon=label_horizon,
        embargo_size=10,
        expanding=True,
    )

    for fold_idx, (train_idx, test_idx) in enumerate(cv.split(df_cv)):
        if len(train_idx) < 10:
            continue

        X_train_raw, X_test_raw = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        # 在折内标准化
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train_raw)
        X_test = scaler.transform(X_test_raw)

        dates_test = dates_arr[test_idx]
        symbols_test = symbols_arr[test_idx]

        # 逐个评估 alpha
        for alpha in alphas:
            model = Ridge(alpha=alpha, random_state=RANDOM_SEED)
            model.fit(X_train, y_train)
            pred = model.predict(X_test)
            ic = cross_sectional_ic_mean(y_test, pred, dates_test, symbols_test)
            results.append({"fold": fold_idx + 1, "alpha": alpha, "ic": ic})

    return pd.DataFrame(results)


# %% [markdown] tags=[]
# <a id="5-run-alpha-grid-analysis"></a>
#
# ## 5. 运行 alpha 网格分析

# %% tags=[]
MODELS_DIR = get_chapter_dir(11) / "models" / "04_nested_cv_hpo"
is_reduced_run = CV_MAX_SPLITS > 0 or CV_MAX_TRIALS > 0 or ALPHA_GRID_POINTS < 23 or MAX_SYMBOLS > 0
if is_reduced_run and not ARTIFACT_TAG:
    ARTIFACT_TAG = "_fast"

GRID_PATH = MODELS_DIR / f"grid_results{ARTIFACT_TAG}.joblib"
CV_PATH = MODELS_DIR / f"cv_results{ARTIFACT_TAG}.joblib"

NEED_GRID = RETRAIN or not GRID_PATH.exists()

if not NEED_GRID:
    grid_results = joblib.load(GRID_PATH)
    cached_alphas = np.sort(grid_results["alpha"].unique())
    if (
        cached_alphas.min() > ALPHAS.min()
        or cached_alphas.max() < ALPHAS.max()
        or len(cached_alphas) < len(ALPHAS)
    ):
        # 显示文字：缓存网格的 alpha 范围较窄，使用扩展的扫描范围重新计算。
        print("Cached grid uses a narrower alpha range; recomputing with expanded sweep.")
        NEED_GRID = True

if NEED_GRID:
    # 显示文字：正在各个交叉验证折上评估 alpha 网格……
    print("Evaluating alpha grid across CV folds...")
    grid_results = evaluate_alpha_grid(
        X, y, df_for_cv, ALPHAS, N_SPLITS_EFFECTIVE, TEST_SIZE, LABEL_HORIZON
    )
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(grid_results, GRID_PATH)

# 透视为“折 × alpha”矩阵
ic_matrix = grid_results.pivot(index="fold", columns="alpha", values="ic")
# 显示文字：网格大小：`{ic_matrix.shape[0]}` 折 × `{ic_matrix.shape[1]}` 个 alpha
print(f"\nGrid shape: {ic_matrix.shape[0]} folds × {ic_matrix.shape[1]} alphas")

# %% [markdown] tags=[]
# <a id="6-visualize-alpha-landscape"></a>
#
# ## 6. 将不同 alpha 的表现可视化

# %% [markdown] tags=[]
# 色标以零为中心向两侧展开，因为零对 IC 有明确意义：正负两侧分别代表排序有帮助或起反作用。色标设为对称，使零两侧相等的距离在视觉上也具有相同权重。

# %% tags=[]
ml4t_div = LinearSegmentedColormap.from_list("ml4t_div", ml4t_diverging())
fig, ax = plt.subplots(figsize=(12, 4))
ic_limit = float(np.nanmax(np.abs(ic_matrix.values)))
im = ax.imshow(
    ic_matrix.values,
    aspect="auto",
    cmap=ml4t_div,
    vmin=-ic_limit,
    vmax=ic_limit,
)
# 使用紧凑的科学记数法标注，隔一个刻度显示一次，让 alpha 网格清晰易读。
tick_idx = list(range(0, len(ic_matrix.columns), 2))
ax.set_xticks(tick_idx)
ax.set_xticklabels(
    [f"{ic_matrix.columns[i]:.0e}" for i in tick_idx], rotation=45, ha="right", fontsize=8
)
ax.set_yticks(range(len(ic_matrix.index)))
ax.set_yticklabels([f"Fold {i}" for i in ic_matrix.index])
# 显示文字：Alpha（按对数等距排列，从 $10^{-2}$ 到 $10^{9}$）
ax.set_xlabel(r"Alpha (log spacing, $10^{-2}$ to $10^{9}$)")
# 显示文字：不同 alpha 在各折的 IC
ax.set_title("IC by alpha and fold")
fig.colorbar(im, ax=ax, label="IC", shrink=0.8)
# 显示文字：信息系数热力图，每行代表一个折，每列代表一个 alpha，使用以零为中心的双色色标。
show_with_alt(
    fig,
    "Heatmap of information coefficient with one row per fold and one column per "
    "alpha, on a scale diverging around zero.",
)

# %% tags=[]
alpha_stats = (
    grid_results.groupby("alpha")
    .agg(
        mean_ic=("ic", "mean"),
        std_ic=("ic", "std"),
        min_ic=("ic", "min"),
        max_ic=("ic", "max"),
    )
    .reset_index()
)

# 绘制平均 IC 及误差带
fig, ax = plt.subplots(figsize=(10, 5))
ax.fill_between(
    alpha_stats["alpha"],
    alpha_stats["mean_ic"] - alpha_stats["std_ic"],
    alpha_stats["mean_ic"] + alpha_stats["std_ic"],
    alpha=0.2,
    color=COLORS["amber"],
)
ax.semilogx(
    alpha_stats["alpha"],
    alpha_stats["mean_ic"],
    "o-",
    color=COLORS["amber"],
    lw=2,
    markersize=6,
)
# 显示文字：Alpha（对数刻度）
ax.set_xlabel("Alpha (log scale)")
# 显示文字：信息系数
ax.set_ylabel("Information Coefficient")
# 显示文字：不同 alpha 的平均 IC 及其在各折之间的离散程度
ax.set_title("Mean IC against alpha, with the spread across folds")
# 显示文字：横轴按对数刻度显示 alpha，纵轴为平均信息系数；阴影覆盖平均值上下各一个标准差。
show_with_alt(
    fig,
    "Mean information coefficient against alpha on a log axis, with a shaded band "
    "one standard deviation wide either side.",
)

# %% [markdown] tags=[]
# <a id="7-stability-analysis"></a>
#
# ## 7. 稳定性分析

# %% tags=[]
alpha_stats["cv"] = alpha_stats["std_ic"] / alpha_stats["mean_ic"].abs()

# 寻找最稳定的区间
best_alpha_idx = alpha_stats["mean_ic"].idxmax()
best_alpha = alpha_stats.loc[best_alpha_idx, "alpha"]
best_ic = alpha_stats.loc[best_alpha_idx, "mean_ic"]
best_std = alpha_stats.loc[best_alpha_idx, "std_ic"]

# 寻找稳定平台（表现达到最佳值 90% 的 alpha）
threshold = best_ic * 0.9 if best_ic > 0 else best_ic * 1.1
stable_alphas = alpha_stats[alpha_stats["mean_ic"] >= threshold]["alpha"]

# 评估稳定性
overall_cv = alpha_stats["cv"].median()
if overall_cv < 0.5:
    stability_label = "stable"
elif overall_cv < 1.0:
    stability_label = "moderate"
else:
    stability_label = "unstable"

# %% tags=[]
stability_df = pl.DataFrame(
    {
        "Metric": [
            "Best alpha",
            "Mean IC",
            "Std IC",
            "Plateau size",
            "Plateau range",
            "Median CV",
            "Stability",
        ],
        "Value": [
            f"{best_alpha:.3f}",
            f"{best_ic:.4f}",
            f"{best_std:.4f}",
            f"{len(stable_alphas)} alphas",
            f"[{stable_alphas.min():.3f}, {stable_alphas.max():.3f}]",
            f"{overall_cv:.2f}",
            stability_label,
        ],
    }
)
stability_df

# %% [markdown] tags=[]
# **如何读表。** 表中三行描述表现随 alpha 变化的形态，另一行说明这些结果有多可信。
#
# 平台的大小和范围表明，得分最高的 alpha 究竟明显优于相邻取值，还是仅以微弱优势居首。如果平台横跨多个数量级，在平台内具体选哪个 alpha 几乎没有影响，挑出精确的最高点也只是在挑选噪声。
#
# 对每个 alpha，先计算各折 IC 的离散程度与平均 IC 绝对值之比，再对所有 alpha 的比率取中位数，就得到变异系数的中位数。如果它大于 1，说明给定 alpha 时各折 IC 的波动幅度超过了平均 IC 本身的大小，依据这些折得到的任何 alpha 排名都不可靠。
#
# 这个比率说明了为什么需要 B 部分。当各折 IC 的波动远大于均值时，在每一折挑选得分最高的 alpha，就会选中恰好迎合该折噪声的取值。将这个得分作为模型表现来报告，衡量的其实是搜索过程。

# %% [markdown] tags=[]
# ---
# <a id="part-b-nested-vs-single-loop-cross-validation"></a>
#
# # B 部分：嵌套交叉验证与单层交叉验证
#
# 了解 alpha 的表现曲面后，再讨论**怎样衡量表现**。若在相同数据上选择超参数并做评估，选择偏差就会使表现估计过于乐观。
#
# **关键认识**：用单层交叉验证选出最佳 alpha，再直接报告它的表现，
# 会导致高估。实际测到的是“调参时拟合测试集拟合得有多好”，而非“方法在新数据上能泛化得多好”。

# %% [markdown] tags=[]
# 一折运行结束时，可能没有任何候选可选。如果该折各验证日的 IC 全都无法定义，例如没有任何一天有足够多标的可定价，所有试验就都会被剪枝，Optuna 没有已完成试验可用于报告最佳参数。这表示流程无法评估该折，并非得分低。因此两套运行程序均保留该折并记为缺失：两种方案要逐折配对比较，只从其中一方删除该折会破坏对齐。


# %% tags=[]
def _selected_alpha(study) -> float:
    # 中文说明
    # 返回最佳已完成试验的 alpha；该折没有已完成试验时返回 NaN。
    """The alpha of the best completed trial, or NaN when the fold produced none."""
    completed = study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,))
    return float(study.best_params["alpha"]) if completed else float("nan")


# %% [markdown] tags=[]
# <a id="8-single-loop-cv-biased"></a>
#
# ## 8. 单层交叉验证（有偏）
#
# 这一做法在同一组切分上完成超参数搜索与评估。由于超参数专门针对测试集优化，结果会过于乐观。


# %% tags=[]
def _make_single_loop_objective(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    dates_test: np.ndarray,
    symbols_test: np.ndarray,
):
    # 中文说明
    # 创建针对测试集优化的目标函数（会产生偏差！）。
    """Create objective function that optimizes on test set (biased!)."""

    def objective(trial):
        alpha = trial.suggest_float("alpha", 0.01, 1e9, log=True)
        model = Ridge(alpha=alpha, random_state=RANDOM_SEED)
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        ic = cross_sectional_ic_mean(y_test, pred, dates_test, symbols_test)
        if np.isnan(ic):
            raise optuna.TrialPruned("no validation date carried a defined IC")
        return ic

    return objective


# %% [markdown] tags=[]
# <a id="single-loop-cv-runner"></a>
#
# ### 单层交叉验证运行程序
#
# 在相同的数据切分上调参与评估，作为有偏基准。


# %% tags=[]
def single_loop_cv(
    X: np.ndarray,
    y: np.ndarray,
    df_cv: pd.DataFrame,
    n_splits: int = 5,
    n_trials: int = 15,
    label_horizon: int = 21,
    test_size: int = 200,
) -> dict:
    # 中文说明
    # 单层交叉验证：在相同的切分上做超参数优化和评估（有偏）。
    #
    # 这是错误的做法：根据最终用于评估的同一个测试集选择超参数。
    """
    Single-loop CV: HPO and evaluation on same splits (BIASED).

    This is the WRONG way - hyperparameters are selected based on
    the same test set used for final evaluation.
    """
    results = {"ic": [], "best_alpha": []}

    cv = WalkForwardCV(
        n_splits=n_splits,
        test_size=test_size,
        label_horizon=label_horizon,
        embargo_size=10,
        expanding=True,
    )

    for fold_idx, (train_idx, test_idx) in enumerate(cv.split(df_cv)):
        if len(train_idx) < 10:
            continue

        X_train_raw, X_test_raw = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        dates_test = dates_arr[test_idx]
        symbols_test = symbols_arr[test_idx]

        # 在折内标准化
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train_raw)
        X_test = scaler.transform(X_test_raw)

        # 在测试集上调参（这正是偏差来源！）
        objective = _make_single_loop_objective(
            X_train, y_train, X_test, y_test, dates_test, symbols_test
        )
        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED),
        )
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

        # 再用最佳参数在同一个测试集上评估
        best_alpha = _selected_alpha(study)
        if np.isnan(best_alpha):
            results["ic"].append(float("nan"))
            results["best_alpha"].append(best_alpha)
            continue
        model = Ridge(alpha=best_alpha, random_state=RANDOM_SEED)
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        ic = cross_sectional_ic_mean(y_test, pred, dates_test, symbols_test)

        results["ic"].append(ic)
        results["best_alpha"].append(best_alpha)

    return results


# %% [markdown] tags=[]
# <a id="9-nested-cv-unbiased"></a>
#
# ## 9. 嵌套交叉验证（避免选择偏差）
#
# 使用**内层循环**优化超参数，使用**外层循环**评估效果。选择超参数的过程永远看不到外层测试集。
#
# **内外两层均使用 WalkForwardCV**，通过清除窗口重叠样本及设置隔离期，保持正确的时间结构。


# %% tags=[]
def _make_nested_objective(
    X_outer_train: np.ndarray,
    y_outer_train: np.ndarray,
    dates_outer_train: np.ndarray,
    symbols_outer_train: np.ndarray,
    df_inner: pd.DataFrame,
    n_inner: int,
    label_horizon: int,
):
    # 中文说明
    # 为嵌套交叉验证的内层循环创建目标函数。
    #
    # 内层使用 WalkForwardCV，在剔除重叠样本和设置隔离期的同时保持时间顺序。
    """
    Create objective function for nested CV inner loop.

    Uses WalkForwardCV for inner loop to maintain proper temporal
    structure with purging and embargo.
    """
    # WalkForwardCV 按交易日数确定窗口大小。这里的面板每个交易日有多行数据，所以内层测试集的大小同样要按交易日数计算。
    inner_sessions = int(pd.DatetimeIndex(df_inner.index).nunique())
    inner_cv = WalkForwardCV(
        n_splits=n_inner,
        test_size=max(label_horizon, inner_sessions // (n_inner + 2)),
        label_horizon=label_horizon,
        embargo_size=label_horizon,  # 内层隔离期也必须考虑标签的前瞻期限
        expanding=True,
    )

    def objective(trial):
        alpha = trial.suggest_float("alpha", 0.01, 1e9, log=True)
        inner_scores = []

        for inner_train_idx, inner_val_idx in inner_cv.split(df_inner):
            if len(inner_train_idx) < 10:
                continue

            X_inner_train = X_outer_train[inner_train_idx]
            X_inner_val = X_outer_train[inner_val_idx]
            y_inner_train = y_outer_train[inner_train_idx]
            y_inner_val = y_outer_train[inner_val_idx]
            dates_inner_val = dates_outer_train[inner_val_idx]
            symbols_inner_val = symbols_outer_train[inner_val_idx]

            # 在内层折内标准化
            inner_scaler = StandardScaler()
            X_inner_train_scaled = inner_scaler.fit_transform(X_inner_train)
            X_inner_val_scaled = inner_scaler.transform(X_inner_val)

            model = Ridge(alpha=alpha, random_state=RANDOM_SEED)
            model.fit(X_inner_train_scaled, y_inner_train)
            pred = model.predict(X_inner_val_scaled)
            ic = cross_sectional_ic_mean(y_inner_val, pred, dates_inner_val, symbols_inner_val)
            if not np.isnan(ic):
                inner_scores.append(ic)

        if not inner_scores:
            raise optuna.TrialPruned("no inner fold carried a defined IC")
        return float(np.mean(inner_scores))

    return objective


# %% [markdown] tags=[]
# <a id="nested-cv-runner"></a>
#
# ### 嵌套交叉验证运行程序
#
# 在内层 WalkForwardCV 循环中调参，确保选择超参数时完全看不到外层测试集。


# %% tags=[]
def nested_cv(
    X: np.ndarray,
    y: np.ndarray,
    df_cv: pd.DataFrame,
    n_outer: int = 5,
    n_inner: int = 3,
    n_trials: int = 15,
    label_horizon: int = 21,
    test_size: int = 200,
) -> dict:
    # 中文说明
    # 嵌套交叉验证：超参数优化与评估隔离（避免选择偏差）。
    #
    # 外层循环：用 WalkForwardCV 按时间做验证。内层循环：只在训练集内部用 WalkForwardCV 调参。
    #
    # 这是正确做法：只用训练数据选择超参数，最后在真正留出的测试数据上评估。
    """
    Nested CV: HPO isolated from evaluation (UNBIASED).

    Outer loop: WalkForwardCV for temporal validation
    Inner loop: WalkForwardCV for HPO (within training data only)

    This is the CORRECT approach - hyperparameters are selected using only
    training data, and final evaluation is on truly held-out test data.
    """
    results = {"ic": [], "best_alpha": []}

    outer_cv = WalkForwardCV(
        n_splits=n_outer,
        test_size=test_size,
        label_horizon=label_horizon,
        embargo_size=10,
        expanding=True,
    )

    for fold_idx, (outer_train_idx, outer_test_idx) in enumerate(outer_cv.split(df_cv)):
        if len(outer_train_idx) < 10:
            continue

        X_outer_train_raw = X[outer_train_idx]
        X_outer_test_raw = X[outer_test_idx]
        y_outer_train = y[outer_train_idx]
        y_outer_test = y[outer_test_idx]
        dates_outer_train = dates_arr[outer_train_idx]
        symbols_outer_train = symbols_arr[outer_train_idx]
        dates_outer_test = dates_arr[outer_test_idx]
        symbols_outer_test = symbols_arr[outer_test_idx]

        # 为 WalkForwardCV 创建内层 DataFrame
        df_inner = df_cv.iloc[outer_train_idx].copy()

        # 内层循环：仅在外层训练数据上调参
        objective = _make_nested_objective(
            X_outer_train_raw,
            y_outer_train,
            dates_outer_train,
            symbols_outer_train,
            df_inner,
            n_inner,
            label_horizon,
        )

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED),
        )
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

        # 用最佳参数在外层评估（避免选择偏差）
        best_alpha = _selected_alpha(study)
        if np.isnan(best_alpha):
            results["ic"].append(float("nan"))
            results["best_alpha"].append(best_alpha)
            continue

        # 为最终评估在外层折中标准化
        outer_scaler = StandardScaler()
        X_outer_train = outer_scaler.fit_transform(X_outer_train_raw)
        X_outer_test = outer_scaler.transform(X_outer_test_raw)

        model = Ridge(alpha=best_alpha, random_state=RANDOM_SEED)
        model.fit(X_outer_train, y_outer_train)
        pred = model.predict(X_outer_test)
        ic = cross_sectional_ic_mean(y_outer_test, pred, dates_outer_test, symbols_outer_test)

        results["ic"].append(ic)
        results["best_alpha"].append(best_alpha)

    return results


# %% [markdown] tags=[]
# <a id="10-run-comparison"></a>
#
# ## 10. 运行对照实验

# %% tags=[]
N_INNER = 3

NEED_CV = RETRAIN or not CV_PATH.exists()

if NEED_CV:
    print("=" * 60)
    # 显示文字：正在运行单层交叉验证（有偏）……
    print("Running Single-Loop CV (BIASED)...")
    print("=" * 60)
    single_results = single_loop_cv(
        X,
        y,
        df_for_cv,
        n_splits=N_SPLITS_EFFECTIVE,
        n_trials=N_TRIALS_EFFECTIVE,
        label_horizon=LABEL_HORIZON,
        test_size=TEST_SIZE,
    )

    print("\n" + "=" * 60)
    # 显示文字：正在运行嵌套交叉验证（避免选择偏差）……
    print("Running Nested CV (UNBIASED)...")
    print("=" * 60)
    nested_results = nested_cv(
        X,
        y,
        df_for_cv,
        n_outer=N_SPLITS_EFFECTIVE,
        n_inner=N_INNER,
        n_trials=N_TRIALS_EFFECTIVE,
        label_horizon=LABEL_HORIZON,
        test_size=TEST_SIZE,
    )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"single_results": single_results, "nested_results": nested_results}, CV_PATH)
    # 显示文字：结果已保存到 `{display_path(CV_PATH)}`
    print(f"Saved results to {display_path(CV_PATH)}")

# %% [markdown] tags=[]
# <a id="load-cached-results"></a>
#
# ### 载入缓存结果
#
# 如已有交叉验证结果缓存，载入后检查是否完整。

# %% tags=[]
if not NEED_CV:
    _cached = joblib.load(CV_PATH)
    single_results = _cached["single_results"]
    nested_results = _cached["nested_results"]
    del _cached
    if (
        len(single_results["ic"]) < N_SPLITS_EFFECTIVE
        or len(nested_results["ic"]) < N_SPLITS_EFFECTIVE
    ):
        # 显示文字：已缓存的交叉验证结果似乎不完整，重新计算。
        print("Cached CV results appear incomplete; recomputing.")
        single_results = single_loop_cv(
            X,
            y,
            df_for_cv,
            n_splits=N_SPLITS_EFFECTIVE,
            n_trials=N_TRIALS_EFFECTIVE,
            label_horizon=LABEL_HORIZON,
            test_size=TEST_SIZE,
        )
        nested_results = nested_cv(
            X,
            y,
            df_for_cv,
            n_outer=N_SPLITS_EFFECTIVE,
            n_inner=N_INNER,
            n_trials=N_TRIALS_EFFECTIVE,
            label_horizon=LABEL_HORIZON,
            test_size=TEST_SIZE,
        )
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump({"single_results": single_results, "nested_results": nested_results}, CV_PATH)

# %% [markdown] tags=[]
# <a id="11-results-analysis"></a>
#
# ## 11. 结果分析


# %% tags=[]
def _alpha_range(results: dict) -> str:
    # 中文说明
    # 报告实际选中 alpha 的范围；若没有选中任何值则作出说明。
    """The span of the alphas actually selected, or a note when none were."""
    chosen = np.asarray(results["best_alpha"], dtype=float)
    if not np.isfinite(chosen).any():
        return "no fold selected one"
    return f"[{np.nanmin(chosen):.2f}, {np.nanmax(chosen):.2f}]"


single_mean_ic = np.nanmean(single_results["ic"])
single_std_ic = np.nanstd(single_results["ic"])
nested_mean_ic = np.nanmean(nested_results["ic"])
nested_std_ic = np.nanstd(nested_results["ic"])

# 计算高估幅度
if nested_mean_ic != 0:
    inflation_pct = (single_mean_ic - nested_mean_ic) / abs(nested_mean_ic) * 100
else:
    inflation_pct = 0.0

comparison_df = pl.DataFrame(
    {
        "Method": ["Single-Loop (Biased)", "Nested (Unbiased)", "Inflation"],
        "Mean IC": [f"{single_mean_ic:.4f}", f"{nested_mean_ic:.4f}", f"{inflation_pct:+.1f}%"],
        "Std IC": [f"{single_std_ic:.4f}", f"{nested_std_ic:.4f}", ""],
        "Alpha Range": [_alpha_range(single_results), _alpha_range(nested_results), ""],
    }
)
comparison_df

# %% [markdown] tags=[]
# **如何读表。** 两种方案采用完全相同的外层切分，唯一区别在于用哪些数据选择 alpha。单层交叉验证在测试折上选出使 IC 最大的 alpha，随后报告的也是同一测试折上的 IC。因此，这个分数回答的是“经过调参，模型能把这个测试折拟合得多好”。嵌套交叉验证在训练窗口内选择 alpha，搜索过程从未用到外层测试折，因此其分数回答的是“整个流程的泛化表现如何”。两种方案的分数之差就是选择偏差，其根源在于搜索过程，而非岭回归本身。
#
# 表中的 alpha 范围列提供了更直接的证据。如果各折选出的 alpha 相差多个数量级，说明搜索追逐的是各折特有的噪声，而非数据的稳定特性。如果所选值集中在一起，说明按内层各折的平均 IC 选择 alpha，找到了各折共同支持的取值区域。在看两种方案各自的平均 IC 之前，先比较它们所选 alpha 的范围。

# %% [markdown] tags=[]
# <a id="validation-overfitting-diagnostic-3σ-heuristic"></a>
#
# ### 验证集过拟合诊断（3σ 启发式规则）
#
# 正文提出一个具体诊断：如果最佳配置的 IC 超过中位数的幅度，大于不同配置间标准差的 3 倍，搜索就可能过度拟合了验证噪声。这里将它用于 A 部分的 alpha 网格，把每个 alpha 的折间平均 IC 作为一次“试验”的取值。

# %% tags=[]
trial_ics = alpha_stats["mean_ic"].values
best_trial_ic = trial_ics.max()
median_trial_ic = np.median(trial_ics)
std_trial_ic = np.std(trial_ics)

gap_sigma = (best_trial_ic - median_trial_ic) / std_trial_ic if std_trial_ic > 0 else 0.0
overfitting_flag = "WARNING: likely overfitting" if gap_sigma > 3.0 else "OK"

diagnostic_df = pl.DataFrame(
    {
        "Metric": ["Best IC", "Median IC", "Std IC", "Gap (σ)", "Overfit flag"],
        "Value": [
            f"{best_trial_ic:.4f}",
            f"{median_trial_ic:.4f}",
            f"{std_trial_ic:.4f}",
            f"{gap_sigma:.1f}σ",
            overfitting_flag,
        ],
    }
)
diagnostic_df

# %% [markdown] tags=[]
# 这一诊断与上文的稳定性分类检验的是两个方向的离散程度，结果可以不同而不矛盾。稳定性关注*固定一个 alpha，不同折之间*的变动，问同一参数设置在不同时间段表现是否一致。三倍标准差差距则*比较不同 alpha* 的折间平均分，问最佳设置是否格外突出。
#
# 不同 alpha 间的表现曲线可以很平滑，同时不同折间的表现仍充满噪声，这恰是要警惕的组合。逐个 alpha 画出的曲线整齐到让人自信地作出选择，每一个点背后的证据却可能都很薄弱。

# %% [markdown] tags=[]
# <a id="12-visualization"></a>
#
# ## 12. 可视化

# %% tags=[]
folds = list(range(1, len(single_results["ic"]) + 1))
x = np.arange(len(folds))
bar_w = 0.35

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# （a）IC 对照
# 显示文字：单层（有偏）
axes[0].bar(
    x - bar_w / 2, single_results["ic"], bar_w, label="Single-Loop (Biased)", color=COLORS["blue"]
)
# 显示文字：嵌套（避免选择偏差）
axes[0].bar(
    x + bar_w / 2, nested_results["ic"], bar_w, label="Nested (Unbiased)", color=COLORS["amber"]
)
axes[0].set_xticks(x)
axes[0].set_xticklabels([f"Fold {f}" for f in folds])
# 显示文字：信息系数
axes[0].set_ylabel("Information Coefficient")
# 显示文字：每一折的 IC：单层与嵌套对照
axes[0].set_title("IC by fold, single-loop against nested")
axes[0].legend(frameon=False)

# （b）alpha 选择
axes[1].semilogy(
    folds, single_results["best_alpha"], "o-", color=COLORS["blue"], label="Single-Loop"
)
axes[1].semilogy(folds, nested_results["best_alpha"], "s-", color=COLORS["amber"], label="Nested")
axes[1].set_xlabel("Fold")
# 显示文字：最佳 alpha（对数刻度）
axes[1].set_ylabel("Best Alpha (log)")
# 显示文字：不同流程在各折选出的 alpha
axes[1].set_title("Alpha chosen in each fold, by procedure")
axes[1].legend(frameon=False)

# 显示文字：逐折对照单层选择与嵌套选择
fig.suptitle("Single-loop and nested selection, fold by fold", fontsize=13)
# 显示文字：两幅图：左图用成对柱形表示每折在单层和嵌套方案下的信息系数；右图以对数坐标绘制两种方案在每折选出的 alpha。
show_with_alt(
    fig,
    "Two panels: paired bars of information coefficient per fold for the single-loop "
    "and nested protocols, and the alpha each protocol selected per fold on a log axis.",
)
# %% [markdown] tags=[]
# 左图展示在同一数据上选参与评分的代价。两根柱不同时，单层的分数总更好看：负值折中较不负，正值折中更高。嵌套方式则显示了选择 alpha 时未见评分折的情况下，流程实际能取得的表现。两柱等高时，本例中两种方案碰巧选出了相同的 alpha。
#
# 差距的根源只有一个，不在右图。单层方法利用稍后用于评分的折选择 alpha，因此分数部分反映的是这一选择对该折的贴合程度。嵌套方法在内层切分中选参，在选参未见过的数据上评分，因此估计的是整个流程的表现，而不是对某个折的拟合程度。
#
# 右图适合配合着看，但它本身不能证明上述因果解释。它展示的是这五个折上的事实：单层选择跨越多个数量级，嵌套选择变化较平缓。不同训练数据产生不同 alpha，本来就是自适应过程的特点，并非缺陷。不论选择是否稳定，嵌套验证都能诚实评估这个过程。反之，即便每次都选同一个 alpha，只要是在评估折上选出，仍会暴露于选择偏差。


# %% [markdown] tags=[]
# <a id="13-key-takeaways"></a>
#
# ## 13. 要点回顾
#
# 1. **报告与评估流程相对应的分数。** 在某批数据行上选了超参数，再用同一批行计算的得分就掺入了搜索效果。嵌套交叉验证将外层测试折完全排除在选参之外，因而能区分两者。上面两个平均 IC 的差值，正是诚实评估在纸面上要付出的分数代价。
#
# 2. **留意所选数值的离散程度。** 当搜索追逐噪声时，选择会在各折间跳动，却没有稳定的数据规律推动这种变化。像图（b）那样画出各折所选 alpha，比比较分数能更快诊断这一现象。
#
# 3. **沿不同方向检验离散程度。** 固定 alpha 看折间变化，与比较各 alpha 的折间均值，回答的是不同问题。某一方向的曲线可能很平滑，另一个方向却由噪声主导。
#
# 4. **在昂贵搜索前先扫一遍宽网格，代价很低。** 将 alpha 跨多个数量级扫描一遍，即可知道是否存在值得深入搜索的平台。
#
# 5. **内外层都要剔除重叠。** 内层切分沿用与外层相同的重叠标签，也需要同样的间隔。如果内层循环悄无声息地没有产生任何折，搜索就没有目标可优化，只会交回采样器碰巧最先试到的值。
#
# **参考文献**：Cawley 和 Talbot（2010）在多种数据集及模型类别中记录了相同的选择偏差
# 机制。

# %% tags=[]
# 显示文字：超参数选择分析已完成
print("Hyperparameter selection analysis complete")
# 显示文字：Alpha 网格：已评估 `{len(ALPHAS)}` 个水平，平均 IC 范围从 `{alpha_stats['mean_ic'].min():.4f}` 至 `{alpha_stats['mean_ic'].max():.4f}`
print(
    f"  Alpha grid: {len(ALPHAS)} levels evaluated, mean IC range "
    f"{alpha_stats['mean_ic'].min():.4f} to {alpha_stats['mean_ic'].max():.4f}"
)
# 显示文字：单层平均 IC：`{single_mean_ic:+.4f}`  |  嵌套平均 IC：`{nested_mean_ic:+.4f}`
print(f"  Single-loop mean IC: {single_mean_ic:+.4f}  |  Nested mean IC: {nested_mean_ic:+.4f}")
# 显示文字：超参数优化引起的高估：`{inflation_pct:+.1f}`%
print(f"  HPO inflation:       {inflation_pct:+.1f}%")
# 显示文字：稳定性标签：`{stability_label}`   |  跨 alpha 差距：`{gap_sigma:.1f}`σ
print(f"  Stability label:     {stability_label}   |  Cross-alpha gap: {gap_sigma:.1f}σ")
