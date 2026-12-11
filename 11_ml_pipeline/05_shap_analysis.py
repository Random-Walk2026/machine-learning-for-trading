# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: tags,-all
#     formats: py:percent,ipynb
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
# <a id="shap-interpretability-for-linear-models"></a>
#
# # 用 SHAP 解释线性模型
#
# **Docker 镜像**：`ml4t`
#
# **目的**：用 SHAP（SHapley Additive exPlanations，Shapley 加性解释）分析在 ETF 面板上训练的岭
# 回归模型。对线性模型，SHAP 值可以精确分解为 $\phi_j = \beta_j \cdot (x_j - \bar{x}_j)$，因此各特征的归因透明且可验证。
#
# 本篇从四个层次解释模型：
#
# 1. **全局特征重要性**：纵观全部预测，哪些特征贡献最大。
# 2. **单次预测的解释**：各特征如何共同产生某一条预测。
# 3. **与决策有关的分析**：比较大幅度预测中，判断*正确*与*错误*的两组 SHAP 归因。
# 4. **稳定性**：跟踪重要性在各折间的变化，并在单折内通过自助法估计主要特征平均 $|\phi_j|$ 的置信区间。
#
# **学习目标**
#
# - 计算并验证岭回归的精确线性 SHAP 值
# - 通过 SHAP 瀑布图分解并解释单次预测
# - 比较高置信度预测中推动正确判断与错误判断的特征
# - 绘制 SHAP 稳定性图，并在折内用自助法构建置信区间
#
# **书中对应内容**：第 11.4 节“用 SHAP 解释模型”。
#
# **预备知识**
#
# - 第 7 章的 21 日前瞻收益标签，位于 `case_studies/etfs/labels/fwd_ret_21d.parquet`
# - 第 8 章的 ETF 特征，位于 `case_studies/etfs/features/financial.parquet`
# - `02_regularization_paths`（岭回归和 LASSO 的背景）
#
# **后续应用**：第 12 章通过 `TreeExplainer` 扩展至树模型，第 13 章
# 使用 KernelSHAP 分析深度学习模型。

# %% [markdown] tags=[]
# <a id="setup"></a>
#
# ## 准备工作

# %% tags=[]
# 中文说明
# 用 SHAP 解释线性模型：将岭回归预测分解成各个特征的贡献。
"""SHAP Interpretability for Linear Models - decompose Ridge predictions into per-feature attributions."""

import joblib
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import shap
from ml4t.diagnostic.metrics import compute_ic_hac_stats, cross_sectional_ic_series
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from utils.cv_splits import generate_cv_splits
from utils.paths import display_path, get_case_study_dir, get_chapter_dir, get_output_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_with_alt

# %% tags=["parameters"]
SEED = 42
MAX_SYMBOLS = 0
MAX_CV_FOLDS = 0
RETRAIN = False
ARTIFACT_TAG = ""

# %% tags=[]
RANDOM_SEED = SEED
LABEL_HORIZON_SESSIONS = (
    21  # 标签向前覆盖的窗口，也是计算 t 统计量必须考虑的重叠期
)
set_global_seeds(SEED)

# %% [markdown] tags=[]
# <a id="load-features-and-labels"></a>
#
# ## 载入特征与标签
#
# 沿用 `02_regularization_paths` 的 ETF 特征（第 8 章）和 21 日前瞻收益（第 7 章），特征涵盖动量、波动率、成交量及跨资产指标。

# %% tags=[]
CASE_DIR = get_case_study_dir("etfs")
FEATURES_PATH = CASE_DIR / "features" / "financial.parquet"
LABELS_PATH = CASE_DIR / "labels" / "fwd_ret_21d.parquet"

assert FEATURES_PATH.exists(), (
    f"Features not found: {FEATURES_PATH}\nRun the Ch8 ETF features notebook first."
)
assert LABELS_PATH.exists(), (
    f"Labels not found: {LABELS_PATH}\nRun the Ch7 ETF labels notebook first."
)

features_df = pl.read_parquet(FEATURES_PATH).with_columns(pl.col("timestamp").cast(pl.Date))
labels_df = pl.read_parquet(LABELS_PATH).with_columns(pl.col("timestamp").cast(pl.Date))

# %% tags=[]
TARGET_COL = "fwd_ret_21d"
ASSET_COL = "symbol"

df = features_df.join(labels_df, on=["timestamp", ASSET_COL], how="inner")

META_COLS = {"timestamp", ASSET_COL, TARGET_COL}
FEATURE_COLS = sorted(c for c in df.columns if c not in META_COLS)

# 删除全部为空值的特征（精简测试资产池中可能出现）
all_null = [c for c in FEATURE_COLS if df[c].null_count() == df.height]
if all_null:
    # 显示文字：删除 `{len(all_null)}` 个全空特征：`{all_null}`
    print(f"Dropping {len(all_null)} all-null features: {all_null}")
    df = df.drop(all_null)
    FEATURE_COLS = [c for c in FEATURE_COLS if c not in all_null]

# 将无穷值和 NaN 转为空值，再删除含空值的行
df = df.with_columns(
    [
        pl.when(pl.col(c).is_nan() | pl.col(c).is_infinite())
        .then(None)
        .otherwise(pl.col(c))
        .alias(c)
        for c in FEATURE_COLS
    ]
)
df = df.drop_nulls(subset=FEATURE_COLS + [TARGET_COL]).sort(["timestamp", ASSET_COL])

if MAX_SYMBOLS > 0:
    assets = df[ASSET_COL].unique().sort().head(MAX_SYMBOLS).to_list()
    df = df.filter(pl.col(ASSET_COL).is_in(assets))

# 显示文字：数据形状：`{df.height:,}` 行 × `{len(FEATURE_COLS)}` 个特征
print(f"Shape: {df.height:,} rows x {len(FEATURE_COLS)} features")
# 显示文字：资产数：`{df[ASSET_COL].n_unique()}`
print(f"Assets: {df[ASSET_COL].n_unique()}")
# 显示文字：日期范围：`{df['timestamp'].min()}` 至 `{df['timestamp'].max()}`
print(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")

# %% [markdown] tags=[]
# <a id="walk-forward-cv-select-last-fold"></a>
#
# ## 向前滚动交叉验证：选取最后一折
#
# SHAP 分析需要一个已训练的模型及其对应测试集。这里使用向前滚动方案的**最后一折**（最近的测试期），该模型训练时可用的数据最多，也提供最贴近实际的样本外评估。

# %% tags=[]
splits = generate_cv_splits(df, case_study_id="etfs", label_buffer="21D", date_col="timestamp")

features_array = df.select(FEATURE_COLS).to_numpy()
target_array = df[TARGET_COL].to_numpy()
dates_np = df["timestamp"].to_numpy()
assets_np = df[ASSET_COL].to_numpy()

cv_splits = []
for s in splits:
    tr_start, tr_end = np.datetime64(s["train_start"]), np.datetime64(s["train_end"])
    te_start, te_end = np.datetime64(s["val_start"]), np.datetime64(s["val_end"])
    train_idx = np.where((dates_np >= tr_start) & (dates_np <= tr_end))[0]
    test_idx = np.where((dates_np >= te_start) & (dates_np <= te_end))[0]
    cv_splits.append((train_idx, test_idx))

if MAX_CV_FOLDS > 0 and len(cv_splits) > MAX_CV_FOLDS:
    cv_splits = cv_splits[:MAX_CV_FOLDS]
    splits = splits[:MAX_CV_FOLDS]

# 使用最后一折
train_idx, test_idx = cv_splits[-1]
last_split = splits[-1]

# 显示文字：最后一折（第 `{len(cv_splits)}` 折）：
print(f"Last fold (fold {len(cv_splits)}):")
# 显示文字：训练：`{last_split['train_start']}` 至 `{last_split['train_end']}`（`{len(train_idx):,}` 个样本）
print(
    f"  Train: {last_split['train_start']} to {last_split['train_end']} ({len(train_idx):,} samples)"
)
# 显示文字：测试：`{last_split['val_start']}` 至 `{last_split['val_end']}`（`{len(test_idx):,}` 个样本）
print(f"  Test:  {last_split['val_start']} to {last_split['val_end']} ({len(test_idx):,} samples)")

# %% [markdown] tags=[]
# <a id="train-ridge-model-and-compute-shap-values"></a>
#
# ## 训练岭回归模型并计算 SHAP 值
#
# 在训练折拟合岭回归，再在测试集计算 SHAP 值。下面单元格有意选用较轻的惩罚，因为重点是展示归因机制。轻惩罚让权重分散到较多特征，便于观察分解。它并非 `02_regularization_paths` 在该面板上为预测选出的最佳强度，因而下文解释的是实际拟合的演示模型，并非准备用于交易的模型。`shap.LinearExplainer` 可以给出线性模型的**精确** SHAP 值，无需近似或抽样。
#
# **SHAP API 的用法**（v0.50+）：创建描述背景分布的 masker，将其传给解释器，再用测试数据调用解释器，返回一个 `Explanation` 对象，其中同时包含 `.values`、`.base_values` 和 `.data`。

# %% tags=[]
MODELS_DIR = get_chapter_dir(11) / "models" / "05_shap_analysis"
is_reduced_run = MAX_SYMBOLS > 0 or MAX_CV_FOLDS > 0
if is_reduced_run and not ARTIFACT_TAG:
    ARTIFACT_TAG = "_fast"

RESULTS_PATH = MODELS_DIR / f"shap_results{ARTIFACT_TAG}.joblib"
NEED_TRAINING = RETRAIN or not RESULTS_PATH.exists()

# %% tags=[]
if NEED_TRAINING:
    scaler = StandardScaler()
    X_train = scaler.fit_transform(features_array[train_idx])
    X_test = scaler.transform(features_array[test_idx])
    y_train = target_array[train_idx]
    y_test = target_array[test_idx]

    model = Ridge(alpha=1.0, random_state=RANDOM_SEED)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    # 显示文字：岭回归已在 `{len(y_train):,}` 个样本上训练，预测 `{len(y_test):,}`。
    print(f"Ridge trained on {len(y_train):,} samples, predicting {len(y_test):,}.")

# %% [markdown] tags=[]
# <a id="shap-computation-last-fold"></a>
#
# ### 计算 SHAP（最后一折）

# %% tags=[]
if NEED_TRAINING:
    # 用整个训练集作为背景，避免默认只取 100 行。给定真正的背景期望时，线性 SHAP 可精确计算；若用子样本，下文与闭式解的核对会在小数点后第二位出现差异，这正是本节关心之处。
    masker = shap.maskers.Independent(X_train, max_samples=len(X_train))
    explainer = shap.LinearExplainer(model, masker)
    explanation = explainer(X_test)
    shap_values = explanation.values
    expected_value = float(explanation.base_values[0])
    # 显示文字：已计算 SHAP 值：`{shap_values.shape}`
    print(f"SHAP values computed: {shap_values.shape}")

# %% [markdown] tags=[]
# <a id="shap-stability-all-folds"></a>
#
# ### 各验证折中的 SHAP 稳定性
#
# 在每一折训练岭回归，计算各特征的平均 |SHAP|，观察模型在不同时间段学到的特征重要性是否一致。

# %% tags=[]
if NEED_TRAINING:
    fold_importance = {}
    for fold_i, (tr_idx, te_idx) in enumerate(cv_splits):
        sc_f = StandardScaler()
        X_tr_f = sc_f.fit_transform(features_array[tr_idx])
        X_te_f = sc_f.transform(features_array[te_idx])
        m_f = Ridge(alpha=1.0, random_state=RANDOM_SEED)
        m_f.fit(X_tr_f, target_array[tr_idx])
        # 与主解释器一样使用完整背景。若用默认的 100 行，即便切分、模型和缩放都相同，图中第 8 折的数据点也不会等于重要性表中该特征的 mean_abs_shap。
        exp_f = shap.LinearExplainer(m_f, shap.maskers.Independent(X_tr_f, max_samples=len(X_tr_f)))
        fold_importance[fold_i + 1] = np.mean(np.abs(exp_f(X_te_f).values), axis=0)
    # 显示文字：已计算 `{len(fold_importance)}` 折上的 SHAP 稳定性。
    print(f"Computed SHAP stability across {len(fold_importance)} folds.")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "scaler": scaler,
            "X_train": X_train,
            "X_test": X_test,
            "y_train": y_train,
            "y_test": y_test,
            "y_pred": y_pred,
            "shap_values": shap_values,
            "expected_value": expected_value,
            # 记录计算这些归因值时使用的背景数据。下文对折数和行数的检查只核对数量，因此，即使缓存使用背景数据的子样本生成，其中的归因值与闭式解相差约 0.01，也能通过这两项检查。
            "background": "full",
            "fold_importance": fold_importance,
        },
        RESULTS_PATH,
    )
    # 显示文字：缓存结果已保存。
    print("Cached results saved.")

# %% [markdown] tags=[]
# <a id="load-cached-results"></a>
#
# ### 载入缓存结果
#
# 若已有预计算产物，恢复全部数组并重建 SHAP `Explanation` 对象。joblib 缓存原始数组，不保存 SHAP 对象本身。

# %% tags=[]
if not NEED_TRAINING:
    _cached = joblib.load(RESULTS_PATH)
    model = _cached["model"]
    scaler = _cached["scaler"]
    X_train = _cached["X_train"]
    X_test = _cached["X_test"]
    y_train = _cached["y_train"]
    y_test = _cached["y_test"]
    y_pred = _cached["y_pred"]
    shap_values = _cached["shap_values"]
    expected_value = _cached["expected_value"]
    fold_importance = _cached.get("fold_importance")
    # 在删除字典前先读出，下文检查缓存有效性时已无法访问 _cached。
    _cached_background = _cached.get("background")
    del _cached

    # 重建 Explanation 对象；joblib 缓存的是数组，而非 SHAP 对象
    explanation = shap.Explanation(
        values=shap_values,
        base_values=np.full(len(shap_values), expected_value),
        data=X_test,
        feature_names=FEATURE_COLS,
    )

# %% [markdown] tags=[]
# <a id="recompute-stale-artifacts"></a>
#
# ### 重新计算过时产物
#
# 若缓存来自折数较少的运行（例如 TEST 模式）或使用了不同版本的数据，就已过时。重新生成特征表或标签表后，测试折的行数会变化，缓存的 `y_pred` 将无法与当前 `test_idx` 对齐。任一条件成立，都应在完整切分上重新拟合，并重算每一折的 SHAP 重要性。

# %% tags=[]
_cache_fold_stale = fold_importance is not None and len(fold_importance) < len(cv_splits)
_cache_data_stale = len(y_pred) != len(test_idx) or X_test.shape[0] != len(test_idx)
_cache_background_stale = not NEED_TRAINING and _cached_background != "full"
if not NEED_TRAINING and (_cache_fold_stale or _cache_data_stale or _cache_background_stale):
    # 显示文字：已缓存的 SHAP 产物过时（折数、数据版本或背景已变），重新计算完整产物。
    print(
        "Cached SHAP artifacts are stale (fold count, data vintage or background "
        "changed); recomputing full artifacts."
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(features_array[train_idx])
    X_test = scaler.transform(features_array[test_idx])
    y_train = target_array[train_idx]
    y_test = target_array[test_idx]

    model = Ridge(alpha=1.0, random_state=RANDOM_SEED)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # 使用与上方 NEED_TRAINING 代码块相同的背景。若采用库默认的 100 行背景数据，此分支算出的归因值与验证单元格核对的闭式解会相差约 0.01。此分支也会写入 shap_arrays.npz。
    masker = shap.maskers.Independent(X_train, max_samples=len(X_train))
    explainer = shap.LinearExplainer(model, masker)
    explanation = explainer(X_test)
    shap_values = explanation.values
    expected_value = float(explanation.base_values[0])

    fold_importance = {}
    for fold_i, (tr_idx, te_idx) in enumerate(cv_splits):
        sc_f = StandardScaler()
        X_tr_f = sc_f.fit_transform(features_array[tr_idx])
        X_te_f = sc_f.transform(features_array[te_idx])
        m_f = Ridge(alpha=1.0, random_state=RANDOM_SEED)
        m_f.fit(X_tr_f, target_array[tr_idx])
        # 与主解释器一样使用完整背景。若用默认的 100 行，即便切分、模型和缩放都相同，图中第 8 折的数据点也不会等于重要性表中该特征的 mean_abs_shap。
        exp_f = shap.LinearExplainer(m_f, shap.maskers.Independent(X_tr_f, max_samples=len(X_tr_f)))
        fold_importance[fold_i + 1] = np.mean(np.abs(exp_f(X_te_f).values), axis=0)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "scaler": scaler,
            "X_train": X_train,
            "X_test": X_test,
            "y_train": y_train,
            "y_test": y_test,
            "y_pred": y_pred,
            "shap_values": shap_values,
            "expected_value": expected_value,
            # 记录计算这些归因值时使用的背景数据。下文对折数和行数的检查只核对数量，因此，即使缓存使用背景数据的子样本生成，其中的归因值与闭式解相差约 0.01，也能通过这两项检查。
            "background": "full",
            "fold_importance": fold_importance,
        },
        RESULTS_PATH,
    )
    # 显示文字：缓存结果已更新。
    print("Cached results updated.")

# %% [markdown] tags=[]
# <a id="persist-shap-arrays-for-downstream-figures"></a>
#
# ### 保存 SHAP 数组以生成下游图表
#
# 将图表背后的数组写入 `output/05_shap_analysis/shap_arrays.npz`，包括 SHAP 值、测试矩阵、预测与实际结果、基准值、特征名及各折的重要性矩阵。书中图 11.3 由此文件生成，因此这里使用普通的 `.npz` 格式，读者无需安装 SHAP 工具链即可通过 `np.load` 打开。

# %% tags=[]
SHAP_ARRAYS_PATH = get_output_dir(11, "05_shap_analysis") / "shap_arrays.npz"
fold_ids_sorted = sorted(fold_importance) if fold_importance is not None else []
fold_importance_matrix = (
    np.array([fold_importance[k] for k in fold_ids_sorted], dtype=np.float32)
    if fold_ids_sorted
    else np.zeros((0, len(FEATURE_COLS)), dtype=np.float32)
)
np.savez(
    SHAP_ARRAYS_PATH,
    shap_values=shap_values.astype(np.float32),
    X_test=X_test.astype(np.float32),
    y_pred=y_pred.astype(np.float32),
    y_test=y_test.astype(np.float32),
    expected_value=np.float32(expected_value),
    feature_names=np.asarray(FEATURE_COLS, dtype=np.str_),
    fold_ids=np.array(fold_ids_sorted, dtype=np.int32),
    fold_importance=fold_importance_matrix,
)
# 显示文字：已将 SHAP 数组保存至 `{display_path(SHAP_ARRAYS_PATH)}`
print(f"Persisted SHAP arrays to {display_path(SHAP_ARRAYS_PATH)}")

# %% tags=[]
dates_test = dates_np[test_idx]
symbols_test = assets_np[test_idx]

pred_df = pl.DataFrame({"timestamp": dates_test, "symbol": symbols_test, "prediction": y_pred})
ret_df = pl.DataFrame({"timestamp": dates_test, "symbol": symbols_test, "forward_return": y_test})
ic_per_date = cross_sectional_ic_series(
    pred_df,
    ret_df,
    pred_col="prediction",
    ret_col="forward_return",
    date_col="timestamp",
    entity_col="symbol",
)
ic_clean = ic_per_date.drop_nans("ic").drop_nulls("ic").sort("timestamp")
ic = float(ic_clean["ic"].mean())
n_periods = ic_clean.height
ic_stats = compute_ic_hac_stats(ic_clean, ic_col="ic", label_horizon=LABEL_HORIZON_SESSIONS)

# 显示文字：测试集：`{len(y_test):,}` 个样本（`{n_periods}` 个日期）
print(f"Test set: {len(y_test):,} samples ({n_periods} dates)")
# 显示文字：IC（逐日横截面 Spearman 相关的日期均值）：`{ic:.4f}`
print(f"IC (cross-sectional Spearman, mean across dates): {ic:.4f}")
# 显示文字：IC 的 HAC 修正 t 统计量：`{ic_stats['t_stat']:.2f}`（p = `{ic_stats['p_value']:.3f}`）
print(f"IC t-stat, HAC:   {ic_stats['t_stat']:.2f}  (p = {ic_stats['p_value']:.3f})")
# 显示文字：IC 的朴素 t 统计量：`{ic_stats['naive_t_stat']:.2f}`（假定各日期相互独立）
print(f"IC t-stat, naive: {ic_stats['naive_t_stat']:.2f}  (treats dates as independent)")
# 显示文字：SHAP 值数组的形状：`{shap_values.shape}`
print(f"SHAP values shape: {shap_values.shape}")

# %% [markdown] tags=[]
# <a id="verify-shap-matches-coefficient-attribution"></a>
#
# ## 验证 SHAP 与系数归因是否一致
#
# 对于线性模型，每个 SHAP 值恰好等于该特征的系数乘以该特征取值与其背景均值之差：
#
# $$\phi_j^{(i)} = \beta_j \cdot \bigl(x_j^{(i)} - \bar{x}_j\bigr)$$
#
# 因此，线性 SHAP 的每项归因都可以手算核对。下面的单元格显示，两种算法的结果在浮点精度范围内一致。这个等式在这里成立，是因为背景采用整个训练集，公式中的 $\bar{x}_j$ 正是库对该背景分布积分时使用的均值。如果对背景取子样本，两种结果就会出现差距：`shap.maskers.Independent` 默认取一百行，在该设置下，两种结果在小数点后第二位就会出现差异。第 12 章将与树模型作对照，树模型的 SHAP 值需要通过算法计算。

# %% tags=[]
coef_attribution = model.coef_ * (X_test - X_train.mean(axis=0))

corr = np.corrcoef(shap_values.ravel(), coef_attribution.ravel())[0, 1]
max_diff = np.max(np.abs(shap_values - coef_attribution))
mean_abs_diff = np.mean(np.abs(shap_values - coef_attribution))

# 显示文字：相关性（SHAP 与系数 × 偏离值）：`{corr:.6f}`
print(f"Correlation (SHAP vs coef*deviation): {corr:.6f}")
# 显示文字：差值绝对值的均值：`{mean_abs_diff:.2e}`
print(f"Mean |difference|: {mean_abs_diff:.2e}")
# 显示文字：差值绝对值的最大值：`{max_diff:.2e}`
print(f"Max |difference|:  {max_diff:.2e}")
# 显示文字：线性 SHAP 的归因可直接核实：其结果与闭式解相符。
print("\nLinear SHAP is transparent: attributions match the closed-form solution.")

# %% [markdown] tags=[]
# <a id="global-feature-importance"></a>
#
# ## 全局特征重要性
#
# 蜂群图用所有测试样本的平均 $|\phi_j|$ 给特征排序。每个点代表一条预测：横坐标表示 SHAP 值，即对预测收益的推动幅度；颜色表示特征取值，红色为高，蓝色为低。因此既可看哪些特征重要，也能看它们怎样影响预测。

# %% tags=[]
# 确保设置特征名；NumPy 数组本身不带列名
explanation.feature_names = FEATURE_COLS

# %% tags=[]
shap.plots.beeswarm(explanation, max_display=20, show=False)
# 显示文字：少数特征承担了大部分归因
plt.title("A handful of features carry most of the attribution")
# 显示文字：SHAP 蜂群图：每个特征一行，按绝对归因均值排序；每个点是一条预测，其位置取决于 SHAP 值，颜色表示特征取值。
show_with_alt(
    plt.gcf(),
    "SHAP beeswarm: one row per feature ordered by mean absolute attribution, one "
    "dot per prediction, positioned by its SHAP value and coloured by feature value.",
)

# %% [markdown] tags=[]
# <a id="mean-shap-by-feature"></a>
#
# ### 各特征的平均 |SHAP|
#
# 条形图提供更简单的概括：对每个特征取 SHAP 值绝对值的均值，即该特征对预测贡献的平均*幅度*。

# %% tags=[]
mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
importance = pl.DataFrame({"feature": FEATURE_COLS, "mean_abs_shap": mean_abs_shap}).sort(
    "mean_abs_shap", descending=True
)
importance.head(15)

# %% [markdown] tags=[]
# <a id="sign-consistency-check"></a>
#
# ### 检查系数符号是否符合预期
#
# 构建经济解释的第一步，是检查模型学到的系数符号是否符合预期。如果动量系数为负，或波动率系数为正，模型就很可能在拟合噪声。

# %% tags=[]
# 主要特征的预期符号（依据因子理论）
EXPECTED_SIGNS = {
    "ret_21d": "+",  # 短期动量
    "ret_63d": "+",  # 中期动量
    "ret_126d": "+",  # 长期动量
    "vol_21d": "-",  # 短期波动率（风险）
    "vol_63d": "-",  # 中期波动率
    "obv_zscore_63d": "+",  # 成交量对趋势的确认
}

coefs = dict(zip(FEATURE_COLS, model.coef_, strict=False))
sign_check = pl.DataFrame(
    [
        {
            "feature": feat,
            "expected": sign,
            "actual": "+" if coefs.get(feat, 0) >= 0 else "-",
            "coefficient": coefs.get(feat, 0),
            "consistent": (sign == "+") == (coefs.get(feat, 0) >= 0),
        }
        for feat, sign in EXPECTED_SIGNS.items()
        if feat in coefs
    ]
)
sign_check

# %% [markdown] tags=[]
# 符号与预期不一致并非一定错误。岭回归会在相关特征之间分摊贡献，如果某个相关特征吸收了它的作用，另一特征的系数可能反转。但若各折持续出现相反符号，就值得调查。

# %% [markdown] tags=[]
# <a id="feature-dependence"></a>
#
# ### 特征依赖关系
#
# 对线性模型，SHAP 依赖图按构造是一条直线（$\phi_j = \beta_j \cdot (x_j - \bar{x}_j)$）。这里先展示基本模式；第 12 章将扩展到树模型，依赖图可呈现阈值效应与非线性交互。
#
# 图中选用的是在本测试折内确有变化、重要性又最高的那个特征。如果某特征在窗口内几乎不变，它的归因也几乎恒定，依赖图就会缩成一个点。

# %% tags=[]
dep_feature = None
for feat in importance["feature"].to_list():
    idx = FEATURE_COLS.index(feat)
    if np.std(X_test[:, idx]) > 1e-8 and np.std(shap_values[:, idx]) > 1e-12:
        dep_feature = feat
        break

if dep_feature is None:
    dep_feature = importance["feature"][0]

top_idx_dep = FEATURE_COLS.index(dep_feature)
color_feature = importance["feature"][1] if len(importance) > 1 else dep_feature
color_idx = FEATURE_COLS.index(color_feature)

shap.plots.scatter(
    explanation[:, top_idx_dep],
    color=explanation[:, color_idx],
    show=False,
)
ax = plt.gca()
# 显示文字：单个特征的 SHAP 值与特征值
ax.set_title("SHAP value against feature value, for one feature")
# 显示文字：绘制某一特征的 SHAP 值相对于自身取值的散点图，用另一个特征着色；散点构成一条直线。
show_with_alt(
    plt.gcf(),
    "Scatter of one feature's SHAP value against its own value, coloured by a "
    "second feature, forming a straight line.",
)

# %% [markdown] tags=[]
# <a id="individual-forecast-explanation"></a>
#
# ## 解释单次预测
#
# SHAP 瀑布图将*一条*预测分解为各个特征的贡献。从期望值（总体平均预测）出发，每个特征按其 SHAP 值将预测向上推（红色）或向下拉（蓝色）。
#
# 这里展示两个案例：一次幅度很大的正预测判断正确，另一次大幅预测判断错误。

# %% tags=[]
# 寻找一个高置信度且预测正确的样本
signed_error = y_pred - y_test
correct_sign = np.sign(y_pred) == np.sign(y_test)

# 幅度很大且正确的正预测
candidates_right = np.where(correct_sign & (y_pred > np.percentile(y_pred, 95)))[0]
example_right = candidates_right[0]

# 幅度很大却错误的正预测
candidates_wrong = np.where(~correct_sign & (y_pred > np.percentile(y_pred, 95)))[0]
example_wrong = candidates_wrong[0] if len(candidates_wrong) > 0 else np.where(~correct_sign)[0][0]

# %% tags=[]
# 显示文字：--- 高置信度且正确的预测 ---
print("--- Correct high-conviction prediction ---")
# 显示文字：预测值：`{y_pred[example_right]:+.4f}`，实际值：`{y_test[example_right]:+.4f}`
print(f"  Predicted: {y_pred[example_right]:+.4f}  Actual: {y_test[example_right]:+.4f}")
# 显示文字：日期：`{dates_np[test_idx[example_right]]}`，资产：`{assets_np[test_idx[example_right]]}`
print(f"  Date: {dates_np[test_idx[example_right]]}  Asset: {assets_np[test_idx[example_right]]}")

fig, ax = plt.subplots(figsize=(8, 6))
shap.plots.waterfall(explanation[example_right], max_display=12, show=False)
# 显示文字：按特征拆解模型一次信心较强且正确的判断
plt.title("A confident call the model got right, feature by feature")
# 显示文字：单条预测的瀑布图：每个特征一条横柱，按贡献大小排序，标签为该特征标准化后的值。降低预测的贡献向左，提高预测的向右。从底部的模型基准值逐步走到顶部的预测收益；主要特征以外的其余特征合并成一根柱，并标明合并的个数。
show_with_alt(
    plt.gcf(),
    "A waterfall for a single prediction: one horizontal bar per feature, ordered by the "
    "size of its contribution and labeled with that feature's standardized value, each "
    "pointing left or right according to whether it lowers or raises the prediction. The "
    "bars run from the model's base value at the bottom to the predicted return at the top, "
    "and the features below the largest few are pooled into one bar labelled with how many "
    "they are.",
)

# %% tags=[]
# 显示文字：--- 高置信度但错误的预测 ---
print("--- Incorrect high-conviction prediction ---")
# 显示文字：预测值：`{y_pred[example_wrong]:+.4f}`，实际值：`{y_test[example_wrong]:+.4f}`
print(f"  Predicted: {y_pred[example_wrong]:+.4f}  Actual: {y_test[example_wrong]:+.4f}")
# 显示文字：日期：`{dates_np[test_idx[example_wrong]]}`，资产：`{assets_np[test_idx[example_wrong]]}`
print(f"  Date: {dates_np[test_idx[example_wrong]]}  Asset: {assets_np[test_idx[example_wrong]]}")

fig, ax = plt.subplots(figsize=(8, 6))
shap.plots.waterfall(explanation[example_wrong], max_display=12, show=False)
# 显示文字：用同样的方法拆解模型一次信心较强但错误的判断
plt.title("A confident call the model got wrong, decomposed the same way")
# 显示文字：单条预测的瀑布图：各特征贡献从基准值开始逐项累积，最终到达预测收益。
show_with_alt(
    plt.gcf(),
    "Waterfall of one prediction: bars for each feature's contribution, running "
    "from the base value to the predicted return.",
)

# %% [markdown] tags=[]
# 瀑布图显示，同一模型可以出于不同原因作出有把握的判断。比较各特征的归因，可以初步了解正确与错误预测的区别；下面再进行系统分析。

# %% [markdown] tags=[]
# <a id="decision-relevant-predictions-right-vs-wrong"></a>
#
# ## 对决策影响大的预测：判断正确与错误
#
# 并非所有预测同等重要。在此组合设定中，预测收益的幅度直接对应仓位大小（$w_i \propto \hat{y}_i$）。因此 $|\hat{y}|$ 较大的预测**对决策影响最大**：它们带来最大的头寸，也对损益影响最大。
#
# 根据下面单元格设置的 $|\hat{y}|$ 最高区间，取置信度最高的预测，拆为两类：
#
# - **正确**：$\text{sign}(\hat{y}) = \text{sign}(y)$，模型信心强且判断正确
# - **错误**：$\text{sign}(\hat{y}) \neq \text{sign}(y)$，模型信心强但判断错误
#
# 对照两组的 SHAP 归因，可以看出哪些特征在影响最大的时刻*系统性地*误导模型。

# %% tags=[]
conviction = np.abs(y_pred)
threshold = np.percentile(conviction, 80)
high_mag_mask = conviction >= threshold

correct_mask = np.sign(y_pred) == np.sign(y_test)
right_mask = high_mag_mask & correct_mask
wrong_mask = high_mag_mask & ~correct_mask

n_high = high_mag_mask.sum()
n_right = right_mask.sum()
n_wrong = wrong_mask.sum()

# 显示文字：大幅度预测（最高 20%）：`{n_high:,}`
print(f"High-magnitude predictions (top 20%): {n_high:,}")
# 显示文字：正确（符号一致）：`{n_right:,}`（`{n_right / n_high:.0%}`）
print(f"  Right (correct sign): {n_right:,} ({n_right / n_high:.0%})")
# 显示文字：错误（符号不一致）：`{n_wrong:,}`（`{n_wrong / n_high:.0%}`）
print(f"  Wrong (incorrect sign): {n_wrong:,} ({n_wrong / n_high:.0%})")
# 显示文字：预测收益绝对值的均值：
print("\nMean |predicted return|:")
print(f"  Right: {np.mean(np.abs(y_pred[right_mask])):.4f}")
print(f"  Wrong: {np.mean(np.abs(y_pred[wrong_mask])):.4f}")
# 显示文字：实际收益均值：
print("Mean actual return:")
print(f"  Right: {np.mean(y_test[right_mask]):+.4f}")
print(f"  Wrong: {np.mean(y_test[wrong_mask]):+.4f}")

# %% [markdown] tags=[]
# 先看正确与错误的数量，再读以下结果。若模型最大的头寸中逾半数判断错误，后续的 SHAP 对比只能用于诊断哪些因素误导了它，不能说明它最有信心时预测能力较强。归因解释模型做了什么，无法证明做得正确；一个信心十足但错误的判断，同样可以有一套清晰的分解。

# %% [markdown] tags=[]
# <a id="shap-profiles-right-vs-wrong"></a>
#
# ### SHAP 归因对照：正确与错误
#
# 分别在两组中计算每个特征的平均 |SHAP|。如果某个特征在错误组中的平均 |SHAP| 明显高于它在正确组中的平均 |SHAP|，就可以考虑改进这个特征：模型在判断错误时很依赖它，却受到了它的误导。

# %% tags=[]
shap_right = shap_values[right_mask]
shap_wrong = shap_values[wrong_mask]

mean_shap_right = np.mean(np.abs(shap_right), axis=0)
mean_shap_wrong = np.mean(np.abs(shap_wrong), axis=0)

comparison = pl.DataFrame(
    {
        "feature": FEATURE_COLS,
        "shap_all": mean_abs_shap,  # 复用上文的全局重要性结果
        "shap_right": mean_shap_right,
        "shap_wrong": mean_shap_wrong,
        "wrong_vs_right": mean_shap_wrong / np.maximum(mean_shap_right, 1e-10),
    }
).sort("wrong_vs_right", descending=True)

# 显示文字：按错误组／正确组的 SHAP 比率给特征排序（比率高表示对错误预测的推动更大）：
print(
    "Features ranked by wrong/right SHAP ratio (high ratio = feature drives more of the wrong predictions):"
)
comparison.head(15)

# %% [markdown] tags=[]
# 比率高于一，表示该特征对错误预测的贡献大于对正确预测的贡献，即模型恰恰在犯错时最倚重它。如果成交量或跨资产特征占据榜首，它们作为独立预测因子可能不可靠；可考虑交互项或第 12 章的非线性模型。

# %% [markdown] tags=[]
# <a id="visualizing-the-difference"></a>
#
# ### 绘出两组差异
#
# 对主要特征，并排比较大幅预测中正确组与错误组的平均 |SHAP|。

# %% tags=[]
top_features = comparison.head(15)["feature"].to_list()
top_idx = [FEATURE_COLS.index(f) for f in top_features]

fig, ax = plt.subplots(figsize=(10, 6))

x = np.arange(len(top_features))
width = 0.35

right_vals = [mean_shap_right[i] for i in top_idx]
wrong_vals = [mean_shap_wrong[i] for i in top_idx]

# 显示文字：判断正确
ax.barh(x + width / 2, right_vals, width, label="Right (correct)", alpha=0.8)
# 显示文字：判断错误
ax.barh(x - width / 2, wrong_vals, width, label="Wrong (incorrect)", alpha=0.8)

ax.set_yticks(x)
ax.set_yticklabels(top_features, fontsize=9)
# 显示文字：SHAP 值绝对值的均值
ax.set_xlabel("Mean |SHAP value|")
# 显示文字：各特征 SHAP 值绝对值的均值：正确与错误判断对比
ax.set_title("Mean absolute SHAP per feature, correct against incorrect calls")
ax.legend(loc="lower right")
ax.invert_yaxis()
# 显示文字：成对水平条形图显示各特征 SHAP 值的平均绝对值，一条对应高置信度正确预测，另一条对应高置信度错误预测。
show_with_alt(
    fig,
    "Paired horizontal bars of mean absolute SHAP per feature, one bar for the "
    "correct high-conviction predictions and one for the incorrect ones.",
)

# %% [markdown] tags=[]
# **解读**：若某特征在“错误”组的柱明显长于“正确”
# 组，说明它是模型高置信度判断时的薄弱环节，模型犯大错时尤其倚重它。可以考虑重新构造这类特征（例如加入交互项），或在第 12 章尝试非线性建模。

# %% [markdown] tags=[]
# <a id="signed-shap-direction-of-influence"></a>
#
# ### 保留符号的 SHAP：影响方向
#
# 平均 |SHAP| 衡量贡献的*幅度*，但*符号*同样重要。一个持续将预测推向错误方向的特征，比一个对称地加入噪声的特征更值得担忧。
#
# 分别计算两组带符号 SHAP 值的均值，检查方向性偏差。

# %% tags=[]
mean_signed_right = np.mean(shap_right, axis=0)
mean_signed_wrong = np.mean(shap_wrong, axis=0)

signed_comparison = pl.DataFrame(
    {
        "feature": FEATURE_COLS,
        "signed_shap_right": mean_signed_right,
        "signed_shap_wrong": mean_signed_wrong,
        "direction_diff": mean_signed_wrong - mean_signed_right,
    }
).sort("direction_diff", descending=True)

# 显示文字：带符号的 SHAP：方向差异最大的一组特征（错误组 − 正确组）：
print("Signed SHAP: features with largest direction difference (wrong - right):")
# 显示文字：正值表示该特征对错误预测的向上推动比对正确预测更大；负值表示相反。
print(
    "Positive = feature pushed wrong predictions UP more than right ones; negative = the reverse."
)
signed_comparison.head(10)

# %% tags=[]
signed_comparison.tail(10)

# %% [markdown] tags=[]
# **解读**：方向差异为较大的正值，意味着该特征对错误
# 预测的向上推动大于对正确预测的推动，说明在最重要的时刻出现了系统性方向偏差。较大的负值表示相反的情形。两种情形都提示，模型信心强时该特征提供的信号并不可靠。

# %% [markdown] tags=[]
# <a id="concentration-risk"></a>
#
# ### 集中度风险
#
# 当某个特征占据总 SHAP 归因的大部分时，预测几乎系于单一输入，以此交易会比较脆弱。下方单元格设定集中度阈值，只要某个特征的贡献份额超过它，就标记对应预测。

# %% tags=[]
total_abs = np.abs(shap_values).sum(axis=1)
max_abs = np.abs(shap_values).max(axis=1)
max_frac = max_abs / np.maximum(total_abs, 1e-10)
concentrated = max_frac > 0.60

# 显示文字：集中度 >60% 的预测：`{concentrated.sum():,}` / `{len(max_frac):,}`（`{concentrated.mean():.1%}`）
print(
    f"Predictions with >60% concentration: {concentrated.sum():,} / {len(max_frac):,} ({concentrated.mean():.1%})"
)
# 显示文字：最大单一特征份额的均值：`{max_frac.mean():.1%}`
print(f"Mean max-feature fraction: {max_frac.mean():.1%}")
print(f"95th percentile: {np.percentile(max_frac, 95):.1%}")

# %% [markdown] tags=[]
# 将标记数与上方打印的平均份额和第 95 百分位份额对照。若阈值从未触发，只能说明它可能不适合这个模型，不能证明风险不存在。如果最大单一特征占比从不接近阈值，模型如何变化，该标记也不会响起。
#
# 这是这组数据和系数的性质，并非惩罚项的保证。岭回归会收缩所有系数、又保留所有特征，因而归因趋于分散，但它并不对单行中某一特征的份额设上限。一个很大的系数仍可能主导某一条预测。
#
# 因此若标记数为零，可以改为汇总贡献最高的若干项，而不是只看第一项；也可与另一个模型的份额分布比较，摆脱固定阈值。还应逐折检查。市场状态突变主导的某一折可能突然出现许多标记，所以这应当是持续运行的诊断。

# %% [markdown] tags=[]
# <a id="example-waterfall-typical-right-vs-typical-wrong"></a>
#
# ### 瀑布图示例：典型的正确与错误预测
#
# 为让比较更具体，在两组中各取大幅预测的*中位数样本*，绘制其 SHAP 瀑布图。

# %% tags=[]
# 在各组内部按预测收益绝对值取中位数
right_indices = np.where(right_mask)[0]
wrong_indices = np.where(wrong_mask)[0]

right_by_mag = right_indices[np.argsort(np.abs(y_pred[right_indices]))]
wrong_by_mag = wrong_indices[np.argsort(np.abs(y_pred[wrong_indices]))]

median_right = right_by_mag[len(right_by_mag) // 2]
median_wrong = wrong_by_mag[len(wrong_by_mag) // 2]

# %% tags=[]
# 显示文字：--- 大幅预测中位样本：正确组 ---
print("--- Median high-magnitude RIGHT prediction ---")
# 显示文字：预测值：`{y_pred[median_right]:+.4f}`，实际值：`{y_test[median_right]:+.4f}`
print(f"  Predicted: {y_pred[median_right]:+.4f}  Actual: {y_test[median_right]:+.4f}")
# 显示文字：资产：`{assets_np[test_idx[median_right]]}`
print(f"  Asset: {assets_np[test_idx[median_right]]}")

fig, ax = plt.subplots(figsize=(8, 6))
shap.plots.waterfall(explanation[median_right], max_display=12, show=False)
# 显示文字：高置信度正确组中位样本的 SHAP 贡献
plt.title("SHAP contributions, median correct high-conviction prediction")
# 显示文字：瀑布图从底部坐标轴的模型基准值走到顶部的预测值。每项特征一根横柱，按贡献大小排列，标签为标准化后的特征值；使预测降低的贡献向左，提高的贡献向右。最长的几根柱是其他柱的数倍，其余特征合并在底部一根柱内。
show_with_alt(
    plt.gcf(),
    "A waterfall running from the model's base value at the bottom axis to this "
    "prediction at the top. One horizontal bar per feature, ordered by the size of its "
    "contribution, each labeled with the feature's standardized value and pointing left for "
    "a contribution that lowers the prediction or right for one that raises it. The largest "
    "few bars are several times the length of the rest, and the remaining features are "
    "pooled into a single bar at the bottom.",
)

# %% tags=[]
# 显示文字：--- 大幅预测中位样本：错误组 ---
print("--- Median high-magnitude WRONG prediction ---")
# 显示文字：预测值：`{y_pred[median_wrong]:+.4f}`，实际值：`{y_test[median_wrong]:+.4f}`
print(f"  Predicted: {y_pred[median_wrong]:+.4f}  Actual: {y_test[median_wrong]:+.4f}")
# 显示文字：资产：`{assets_np[test_idx[median_wrong]]}`
print(f"  Asset: {assets_np[test_idx[median_wrong]]}")

fig, ax = plt.subplots(figsize=(8, 6))
shap.plots.waterfall(explanation[median_wrong], max_display=12, show=False)
# 显示文字：高置信度错误组中位样本的 SHAP 贡献
plt.title("SHAP contributions, median incorrect high-conviction prediction")
# 显示文字：对错误组中位样本绘制相同的瀑布图：从基准值到预测值，每个特征一根柱，按贡献大小排序，方向由符号决定，剩余特征合并在底部。与判断正确的例子一样，预测相对于基准的大部分变化只由少数几个特征解释。
show_with_alt(
    plt.gcf(),
    "The same waterfall for the median incorrect prediction: one bar per feature from the "
    "base value to the prediction, ordered by contribution size, pointing left or right by "
    "sign, with the remaining features pooled into one bar at the bottom. As in the correct "
    "case, a handful of features account for most of the distance travelled.",
)

# %% [markdown] tags=[]
# <a id="shap-stability-across-folds"></a>
#
# ## 各折之间 SHAP 的稳定性
#
# 若模型在每一折都学到不同的特征排名，它就不如重要性稳定的模型可信。在全部 8 个向前滚动折上训练岭回归，跟踪主要特征的平均 |SHAP|，这是重要的验证诊断之一。

# %% tags=[]
if fold_importance is not None:
    top_stab = importance["feature"].head(10).to_list()
    top_stab_idx = [FEATURE_COLS.index(f) for f in top_stab]
    # 5 种容易区分的颜色 × 2 种线型 → 10 种独特组合，线型使灰度打印也能分辨。
    stab_palette = [
        COLORS["blue"],
        COLORS["amber"],
        COLORS["copper"],
        COLORS["positive"],
        COLORS["slate"],
    ]
    linestyles = ["-", "--"]

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, (feat, fi) in enumerate(zip(top_stab, top_stab_idx, strict=True)):
        vals = [fold_importance[k][fi] for k in sorted(fold_importance)]
        ax.plot(
            range(1, len(vals) + 1),
            vals,
            marker="o",
            color=stab_palette[i % len(stab_palette)],
            linestyle=linestyles[i // len(stab_palette)],
            label=feat,
            markersize=4,
        )

    ax.set_xlabel("Fold")
    # 显示文字：测试折上 SHAP 值绝对值的均值
    ax.set_ylabel("Mean |SHAP value| on test fold")
    # 显示文字：各特征 SHAP 值绝对值的逐折均值
    ax.set_title("Mean absolute SHAP per feature, by fold")
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    # 显示文字：每个主要特征一条曲线，跟踪其 SHAP 值平均绝对值在向前滚动各折中的变化。
    show_with_alt(
        fig,
        "One line per leading feature, tracking its mean absolute SHAP value across "
        "the walk-forward folds.",
    )
else:
    # 显示文字：未取得各折重要性（请设 RETRAIN=True 运行）
    print("Fold importance not available (run with RETRAIN=True)")

# %% [markdown] tags=[]
# **解读**：特征重要性若在不同折持续存在，代表模型学到了
# 相对稳定的信号。在某折突然突出、下一折又消失的特征，可能仅拟合了该折的噪声，并非持续的超额收益来源。
#
# > **库说明**：生产环境中，`ml4t.diagnostic.evaluation.compute_shap_importance()`
# > 可以自动汇总各折的 SHAP 结果。
#
# > **扩展**：按市场状态分析 SHAP。先按波动率三分位划分测试数据，
# > 再分别计算各子集中的 SHAP 汇总值。
# > 在能够取得第 7 章状态标签的跨数据集评估笔记本中，
# > 可以看到这种做法。它补全了本章正文中的第四层
# > 经济解释。

# %% [markdown] tags=[]
# <a id="bootstrap-confidence-bands-within-fold"></a>
#
# ## 自助法置信带（折内）
#
# 折间变动混合了两种来源：一是我们关注的*市场状态随时间的变化*，二是*有限样本带来的估计噪声*。在*同一折内*对 SHAP 值做自助重抽样，可以单独考察后一种来源。具体做法是从测试集的交易日中有放回地抽样，每次抽中一个交易日就纳入当天的全部观测行，然后重新计算每个主要特征的平均 $|\phi_j|$，并用重抽样结果的百分位数给出区间。即使某个特征跨折排名靠前，较宽的置信带也表明，我们对它在*这一折*的平均 $|\phi_j|$ 仍有较大的估计不确定性。

# %% tags=[]
N_BOOT = 200
TOP_K_BOOT = 10
top_boot = importance["feature"].head(TOP_K_BOOT).to_list()
top_boot_idx = [FEATURE_COLS.index(f) for f in top_boot]
n_test = shap_values.shape[0]

# 抽样单位应为日期而非单行。同一日期的整个横截面会一起波动，相邻日期的特征窗口也有重叠。若将各行视为独立样本，就会把同一日期当成许多独立观测，得出过窄的区间。
boot_sessions = np.unique(dates_test)
session_rows = [np.flatnonzero(dates_test == d) for d in boot_sessions]
n_sessions = len(boot_sessions)

rng = np.random.default_rng(RANDOM_SEED)
boot_means = np.empty((N_BOOT, TOP_K_BOOT), dtype=float)
for b in range(N_BOOT):
    drawn = rng.integers(0, n_sessions, n_sessions)
    sample = np.concatenate([session_rows[i] for i in drawn])
    boot_means[b] = np.mean(np.abs(shap_values[sample][:, top_boot_idx]), axis=0)

boot_lo = np.percentile(boot_means, 2.5, axis=0)
boot_hi = np.percentile(boot_means, 97.5, axis=0)
boot_med = np.median(boot_means, axis=0)
point_estimate = np.mean(np.abs(shap_values[:, top_boot_idx]), axis=0)

bootstrap_ci = pl.DataFrame(
    {
        "feature": top_boot,
        "mean_abs_shap": point_estimate,
        "boot_p2.5": boot_lo,
        "boot_median": boot_med,
        "boot_p97.5": boot_hi,
        "ci_width": boot_hi - boot_lo,
    }
)
bootstrap_ci

# %% tags=[]
fig, ax = plt.subplots(figsize=(9, 5))
ypos = np.arange(TOP_K_BOOT)
ax.errorbar(
    point_estimate,
    ypos,
    xerr=[point_estimate - boot_lo, boot_hi - point_estimate],
    fmt="o",
    color=COLORS["blue"],
    ecolor=COLORS["amber"],
    elinewidth=2,
    capsize=4,
)
ax.set_yticks(ypos)
ax.set_yticklabels(top_boot)
ax.invert_yaxis()
# 显示文字：SHAP 值的平均绝对值（含 95% 自助法置信区间）
ax.set_xlabel("Mean |SHAP value| (with 95% bootstrap CI)")
# 显示文字：同一折中自助重抽样得到的特征排名
ax.set_title("Feature ranking across bootstrap resamples of one fold")
# 显示文字：主要特征的 SHAP 值绝对值均值，水平误差线表示 95% 自助法区间。
show_with_alt(
    fig,
    "Mean absolute SHAP per leading feature with a 95 percent bootstrap interval "
    "drawn as a horizontal error bar.",
)

# %% tags=[]
lead_col = 0
diff_draws = boot_means[:, lead_col][:, None] - boot_means[:, 1:]
diff_lo = np.percentile(diff_draws, 2.5, axis=0)
diff_hi = np.percentile(diff_draws, 97.5, axis=0)

ranking = pl.DataFrame(
    {
        "against": top_boot[1:],
        "mean_gap": point_estimate[lead_col] - point_estimate[1:],
        "gap_p2.5": diff_lo,
        "gap_p97.5": diff_hi,
        "outranks": diff_lo > 0,
    }
)
# 显示文字：在这一折的 95% 置信水平下，`{top_boot[lead_col]}` 的排名高于其余 `{ranking.height}` 个主要特征中的 `{int(ranking['outranks'].sum())}` 个。
print(
    f"{top_boot[lead_col]} outranks {int(ranking['outranks'].sum())} of "
    f"{ranking.height} other leading features on this fold, at 95%."
)
ranking

# %% [markdown] tags=[]
# **解读**：每个区间描述重新抽取交易日时，该特征自身的平均
# $|\phi_j|$ 会变动多少。它无法直接说明一个特征是否领先另一个。将某个特征的区间与另一特征的点估计比较，混淆了两个不同的量；它们在同一轮重抽样中往往一起变化，抬高一者的日期也可能抬高另一者，这种比较恰恰忽略了决定排名的相关性。
#
# 下面直接回答排名问题：在相同的重抽样日期上，对首位特征与其他各特征的平均 $|\phi_j|$ 之*差*做自助估计。只有差值区间不含零才认定领先。这与上方的跨折稳定性曲线互为补充。

# %% [markdown] tags=[]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **线性 SHAP 可以精确计算。** 对岭回归，SHAP 值等于 $\beta_j \cdot (x_j - \bar{x}_j)$，不需要近似或抽样。因此线性模型适合入门；每当工具链、masker 或库版本变化，都应再次用上面的闭式解核对。
#
# 2. **全局重要性表示影响幅度，不能当成效果证据。** 平均 $|\phi_j|$ 说明特征推动预测多少，不能说明这一推动是否有帮助。排在首位的特征也可能对样本外表现没有贡献，因此还要检查符号并比较方向判断正确组和错误组。
#
# 3. **比较模型判断正确与错误时的归因。** 单看归因分不出二者。信心强却错误的预测，同样可以像信心强且正确的预测那样清晰分解。将高置信度样本按实际结果划分，再按错误组与正确组的归因比率给特征排序，才能从描述模型的行为走向诊断。
#
# 4. **区分两种不稳定性，并逐折检查。** 重要性在折间变化可能反映市场状态；同一折内的重要性存在不确定性则与样本量有关。跨折轨迹回答前者，折内自助区间回答后者。一个特征可能在一项检验中稳健，在另一项中却未过关。
#
# **下一篇**：`06_conformal_prediction` 量化每次预测*有多不确定*，
# 与“什么因素推动本次预测”相辅相成。*第 12 章*通过 `TreeExplainer` 将 SHAP 扩展到梯度提升，届时归因可捕捉系数表无法体现的非线性交互。
