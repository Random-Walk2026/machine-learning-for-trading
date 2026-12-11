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
# <a id="shap-analysis-model-explainability-and-drift-detection"></a>
#
# # SHAP 分析：模型可解释性与漂移检测
#
# **Docker 镜像**：`ml4t`
#
# **第 12 章，第 12.5 节**：用 SHAP 解释模型
#
# <a id="purpose"></a>
#
# ## 目的
# 本笔记本演示如何用 SHAP（SHapley Additive exPlanations，沙普利加性解释）解读梯度提升模型对金融数据的预测。TreeSHAP 能在多项式时间内精确计算沙普利值，使这项分析可以纳入日常模型诊断。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
# - 为 LightGBM 模型计算全局与局部 SHAP 解释
# - 用 SHAP 交互值分析特征间的相互作用
# - 对比 SHAP、PFI 和 MDI 的重要性排名，了解各方法在哪些特征上结论一致
# - 检测不同前向滚动折之间的特征漂移
# - 按 SHAP 选择特征，删减特征后重新训练
#
# <a id="cross-references"></a>
#
# ## 相关内容
# - **第 12.5 节**：SHAP 理论、交互效应分解、漂移监测
# - **第 11.4 节**：SHAP 入门、依赖图
# - **第 23 章**：生产环境监控系统
# - **相关笔记本**：`09_xai_limitations`（解释的不稳定性）、`11_conformal_gbm`（不确定性量化）
#
# <a id="references"></a>
#
# ## 参考文献
# - Lundberg 与 Lee（2017），《A Unified Approach to Interpreting Model Predictions》（解释模型预测的统一方法）
# - Lundberg 等（2020），《From Local Explanations to Global Understanding with Explainable AI for Trees》（通过可解释的树模型从局部解释走向全局理解）

# %% [markdown]
# <a id="1-setup"></a>
#
# ## 1. 准备工作

# %%
# 中文说明
# SHAP 分析：解释梯度提升模型并检测特征漂移。
"""SHAP Analysis - model explainability and feature drift detection for GBMs."""

import warnings
from pathlib import Path

# 先加载 lightgbm，再加载 scikit-learn：整个进程使用最先加载的 OpenMP 运行库。在 macOS ARM64 上，若先加载 sklearn 的运行库，LightGBM 下一次多线程拟合就会触发段错误。
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import shap
from ml4t.diagnostic.metrics import cross_sectional_ic_series
from sklearn.inspection import permutation_importance

from case_studies.utils.analytics import PRIMARY_LABELS, SHORT_NAMES
from utils.modeling import load_modeling_dataset
from utils.paths import get_output_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_with_alt

# 使用数组和 eval_set 拟合时，LightGBM 会记录自动生成的特征名，而预测所用的数组没有可供比较的特征名，因此 sklearn 每次预测都会发出警告。仅过滤这一条消息，保留同类其他警告；拟合与预测均不受影响。
warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names",
    category=UserWarning,
    module="sklearn.utils.validation",
)


def cross_sectional_ic_mean(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    dates: np.ndarray,
    symbols: np.ndarray,
) -> float:
    # 中文说明
    # 逐日计算一折内的横截面 Spearman IC，再取均值。
    """Mean cross-sectional Spearman IC across dates in a fold."""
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
    ic_clean = ic_per_date.drop_nans("ic").drop_nulls("ic")
    return float(ic_clean["ic"].mean()) if ic_clean.height else float("nan")


# %% tags=["parameters"]
# 0 表示使用全部资产。资产数上限既适用于本笔记本的 ETF 数据折，也适用于书中蜂群图的两个子图，后两者各自加载相应案例研究。说明应放在声明的上一行：行末注释若包含 `=`，papermill 的检查器就无法解析该行，参数替换也就不会生效。
MAX_SYMBOLS = 0
SEED = 42
# 路径以仓库根目录为基准，不论内核的工作目录在哪里，产物都会写入本章的输出目录。
OUTPUT_DIR = get_output_dir(12, "shap_analysis")


# %%
set_global_seeds(SEED)
# %% [markdown]
# <a id="2-load-data"></a>
#
# ## 2. 加载数据

# %%
mds = load_modeling_dataset("etfs", "fwd_ret_21d", max_symbols=MAX_SYMBOLS)
df = mds.dataset.to_pandas()
date_col = mds.date_col
FEATURE_COLS = mds.feature_names

# 使用第一个前向滚动折
split = mds.splits[0]
train_mask = (df[date_col] >= split["train_start"]) & (df[date_col] <= split["train_end"])
test_mask = (df[date_col] >= split["val_start"]) & (df[date_col] <= split["val_end"])

X_train = df.loc[train_mask, FEATURE_COLS].values
y_train = df.loc[train_mask, mds.label_col].values
X_test = df.loc[test_mask, FEATURE_COLS].values
y_test = df.loc[test_mask, mds.label_col].values

# 删除标签为 NaN 的样本
train_valid = np.isfinite(y_train)
test_valid = np.isfinite(y_test)
X_train, y_train = X_train[train_valid], y_train[train_valid]
X_test, y_test = X_test[test_valid], y_test[test_valid]

# 保留测试集日期与资产代码，用于漂移分析和横截面 IC 计算
test_entity_col = mds.entity_cols[0]
dates_test = df.loc[test_mask, date_col].values[test_valid]
symbols_test = df.loc[test_mask, test_entity_col].values[test_valid]

# 显示文字：ETF：训练集 `{len(X_train):,}` 条／测试集 `{len(X_test):,}` 条（`{len(FEATURE_COLS)}` 个特征）
print(f"ETFs: {len(X_train):,} train / {len(X_test):,} test ({len(FEATURE_COLS)} features)")

# %% [markdown]
# <a id="3-train-lightgbm-model"></a>
#
# ## 3. 训练 LightGBM 模型

# %%
lgb_params = {
    "n_estimators": 100,
    "max_depth": 4,
    "learning_rate": 0.1,
    "num_leaves": 15,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": SEED,
    "verbose": -1,
}

model = lgb.LGBMRegressor(**lgb_params)
model.fit(X_train, y_train)

# %% [markdown]
# <a id="4-shap-value-computation"></a>
#
# ## 4. 计算 SHAP 值
#
# TreeSHAP 能在 $O(TLD^2)$ 时间内精确计算沙普利值，其中 $T$ 是树的数量，$L$ 是叶子数，$D$ 是树的深度。

# %%
explainer = shap.TreeExplainer(model)
shap_values_test = explainer.shap_values(X_test)

# %% [markdown]
# <a id="5-shap-beeswarm-plot"></a>
#
# ## 5. SHAP 蜂群图
#
# 蜂群图展示测试集中各特征的 SHAP 值分布。每个点代表一个样本，水平位置表示 SHAP 值，颜色表示该特征的原始取值。

# %%
explanation = shap.Explanation(
    values=shap_values_test,
    base_values=np.full(len(shap_values_test), explainer.expected_value),
    data=X_test,
    feature_names=FEATURE_COLS,
)

shap.plots.beeswarm(explanation, max_display=15, show=False)
# 显示文字：SHAP 蜂群图：每行一个特征，按归因绝对值的均值排序。每个观测对应一个点，水平位置取决于其 SHAP 值，颜色取决于该特征本身的取值。
show_with_alt(
    plt.gcf(),
    "SHAP beeswarm: one row per feature ordered by mean absolute attribution, one dot "
    "per observation positioned by its SHAP value and coloured by that feature's own "
    "value.",
)

# %% [markdown]
# **解读**：排在上方的特征对预测的平均贡献较大。颜色梯度可以揭示非线性关系：若高特征值（红点）集中在一侧，而低值（蓝点）集中在另一侧，则该特征与预测之间呈单调关系。

# %% [markdown]
# <a id="6-global-feature-importance"></a>
#
# ## 6. 全局特征重要性
#
# 以 |SHAP| 的均值排序，可以比较各特征在全部预测中的平均贡献幅度。

# %%
mean_abs_shap = np.abs(shap_values_test).mean(axis=0)
importance_df = pl.DataFrame({"feature": FEATURE_COLS, "mean_abs_shap": mean_abs_shap}).sort(
    "mean_abs_shap", descending=True
)
importance_df

# %%
fig, ax = plt.subplots(figsize=(8, 6))
top_n_display = min(15, len(importance_df))
plot_df = importance_df.head(top_n_display)
ax.barh(
    range(top_n_display),
    plot_df["mean_abs_shap"].reverse().to_list(),
    color=COLORS["slate"],
)
ax.set_yticks(range(top_n_display))
ax.set_yticklabels(plot_df["feature"].reverse().to_list())
# 显示文字：|SHAP 值| 的均值
ax.set_xlabel("Mean |SHAP Value|")
# 显示文字：各特征 SHAP 绝对值的均值
ax.set_title("Mean absolute SHAP value by feature")
# 显示文字：水平条表示各特征 SHAP 绝对值的均值，数值从大到小排列。
show_with_alt(
    fig,
    "Horizontal bars of mean absolute SHAP value, one per feature, ordered from the largest down.",
)

# %% [markdown]
# <a id="7-feature-importance-consensus"></a>
#
# ## 7. 各种特征重要性度量的一致性
#
# 将 SHAP、置换特征重要性（PFI）和平均不纯度下降（MDI）的结果进行比较，可以找出在多种方法下都较重要的特征。
#
# | 方法 | 做法 | 特点 |
# |--------|----------|-----------|
# | **MDI** | 根据树的分裂计算 | 速度快，但偏向不同取值较多的特征 |
# | **PFI** | 随机打乱特征 | 与模型无关，衡量打乱特征对实际预测表现的影响 |
# | **SHAP** | 基于博弈论归因 | 具有一致性，可解释单个预测 |

# %%
# MDI：模型内置的特征重要性
mdi_importance = model.feature_importances_

# PFI：置换特征重要性
pfi_result = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=SEED)
pfi_importance = pfi_result.importances_mean

# %%
# 生成排名
rankings = {}
for method_name, values in [
    ("MDI", mdi_importance),
    ("PFI", pfi_importance),
    ("SHAP", mean_abs_shap),
]:
    order = np.argsort(values)[::-1]
    rankings[method_name] = [FEATURE_COLS[i] for i in order]

consensus_df = pl.DataFrame(
    {
        "rank": list(range(1, min(15, len(FEATURE_COLS)) + 1)),
        "MDI": rankings["MDI"][:15],
        "PFI": rankings["PFI"][:15],
        "SHAP": rankings["SHAP"][:15],
    }
)
consensus_df

# %% [markdown]
# **解读**：在三种方法中都名列前茅的特征，其重要性较为稳健。仅在 MDI 中排名靠前通常反映特征的不同取值较多。PFI 能捕捉单看分裂时遗漏的交互效应，SHAP 则可捕捉非线性效应。

# %% [markdown]
# <a id="8-local-explanation"></a>
#
# ## 8. 局部解释
#
# 对于单个预测，SHAP 展示各特征如何使预测偏离期望值（基准值）。

# %%
idx = 0
prediction = model.predict(X_test[idx : idx + 1])[0]
expected_value = explainer.expected_value
shap_vals = shap_values_test[idx]

local_df = pl.DataFrame(
    {
        "feature": FEATURE_COLS,
        "shap_value": shap_vals,
        "feature_value": X_test[idx],
    }
).sort("shap_value", descending=True)

# %% [markdown]
# 下方的瀑布图从基准值出发，逐步叠加各特征的贡献，直到得到最终预测。

# %%
local_df

# %%
# 显示文字：基准值：`{expected_value:.4f}` → 预测值：`{prediction:.4f}`（实际值：`{y_test[idx]:.4f}`）
print(f"Baseline: {expected_value:.4f} → Prediction: {prediction:.4f} (Actual: {y_test[idx]:.4f})")

# %% [markdown]
# <a id="9-dependence-plot"></a>
#
# ## 9. 依赖图
#
# 依赖图展示特征取值与该特征 SHAP 值之间的关系，可用来观察非线性和交互效应。

# %%
top_feat = importance_df["feature"][0]
second_feat = importance_df["feature"][1]
top_idx = FEATURE_COLS.index(top_feat)
second_idx = FEATURE_COLS.index(second_feat)

fig, ax = plt.subplots(figsize=(8, 5))
scatter = ax.scatter(
    X_test[:, top_idx],
    shap_values_test[:, top_idx],
    c=X_test[:, second_idx],
    cmap="RdBu_r",
    s=8,
    alpha=0.6,
)
ax.set_xlabel(top_feat)
# 显示文字：SHAP 值
ax.set_ylabel("SHAP Value")
# 显示文字：SHAP 值随 `{top_feat}` 的变化
ax.set_title(f"SHAP value against {top_feat}")
plt.colorbar(scatter, ax=ax, label=second_feat)
# 显示文字：横轴为 `{top_feat}` 自身的取值，纵轴为该特征的 SHAP 值。每个观测对应一个点，颜色表示 `{second_feat}` 的取值。
show_with_alt(
    fig,
    f"Scatter of the SHAP value for {top_feat} against that feature's own value, one "
    f"point per observation, coloured by {second_feat}.",
)

# %% [markdown]
# **解读**：颜色梯度揭示第二个特征与第一个特征的交互如何改变 SHAP 贡献。在给定第一个特征取值时，如果不同颜色的点在纵向上分开，就说明此处存在交互作用。

# %% [markdown]
# <a id="10-shap-interaction-values"></a>
#
# ## 10. SHAP 交互值
#
# TreeSHAP 将预测分解为主效应与两两交互效应：
#
# $$f(x) = E[f(X)] + \sum_{j} \phi_j^{\text{main}} + \sum_{j < k} \phi_{jk}^{\text{interaction}}$$

# %%
# 在子样本上使用完整模型计算交互值
sample_size = min(200, len(X_test))
TOP_N = min(10, len(FEATURE_COLS))
top_feature_names = importance_df["feature"][:TOP_N].to_list()
top_feature_idxs = [FEATURE_COLS.index(f) for f in top_feature_names]

shap_interaction = explainer.shap_interaction_values(X_test[:sample_size])

# 只选排名靠前的特征进行展示
interaction_top = shap_interaction[:, top_feature_idxs, :][:, :, top_feature_idxs]
mean_interaction = np.abs(interaction_top).mean(axis=0)

# %%
fig, ax = plt.subplots(figsize=(8, 7))
im = ax.imshow(mean_interaction, cmap="YlOrRd", aspect="equal")
ax.set_xticks(range(TOP_N))
ax.set_xticklabels(top_feature_names, rotation=45, ha="right", fontsize=9)
ax.set_yticks(range(TOP_N))
ax.set_yticklabels(top_feature_names, fontsize=9)
# 显示文字：排名靠前的特征间 SHAP 交互值的平均绝对值
ax.set_title("Mean absolute SHAP interaction between the leading features")
# 显示文字：|交互值| 的均值
plt.colorbar(im, ax=ax, label="Mean |Interaction|", shrink=0.8)
# 显示文字：方形热力图显示 SHAP 交互值的平均绝对值。两条坐标轴上均为排名靠前的特征，对角线表示每个特征自身的主效应。
show_with_alt(
    fig,
    "Square heatmap of mean absolute SHAP interaction, the leading features on both "
    "axes, with each feature's main effect on the diagonal.",
)

# %% [markdown]
# **解读**：对角线元素代表主效应，对角线之外的元素衡量两两交互。若非对角线单元格很突出，说明两个特征各自的 SHAP 贡献都取决于对方的取值，提示底层关系可能随市场状态而变。

# %% [markdown]
# <a id="approximate-friedman-h-statistic"></a>
#
# ### 近似 Friedman H 统计量
#
# H 统计量（Friedman 与 Popescu，2008）用交互作用占两个特征联合效应的比例来衡量交互强度，其余部分来自二者的主效应。其取值从零到一。对给定特征集合而言，怎样的数值算有意义是一种约定，本笔记本并未估计这样的阈值。

# %%
main_effects = np.diag(mean_interaction)

# 利用 SHAP 交互值近似 H；基于部分依赖（PD）的定义见 Friedman 与 Popescu（2008）
h_approx_matrix = np.zeros((TOP_N, TOP_N))
for i in range(TOP_N):
    for j in range(i + 1, TOP_N):
        interaction_ij = mean_interaction[i, j] + mean_interaction[j, i]
        total_ij = main_effects[i] + main_effects[j] + interaction_ij
        h_approx_matrix[i, j] = interaction_ij / total_ij if total_ij > 0 else 0
        h_approx_matrix[j, i] = h_approx_matrix[i, j]

# 显示最强的交互效应
strong_pairs = []
for i in range(TOP_N):
    for j in range(i + 1, TOP_N):
        if h_approx_matrix[i, j] > 0.05:
            strong_pairs.append(
                {
                    "feature_1": top_feature_names[i],
                    "feature_2": top_feature_names[j],
                    "H_approx": round(h_approx_matrix[i, j], 3),
                }
            )

if strong_pairs:
    h_strong_df = pl.DataFrame(strong_pairs).sort("H_approx", descending=True)
else:
    h_strong_df = pl.DataFrame(schema={"feature_1": str, "feature_2": str, "H_approx": float})
h_strong_df

# %% [markdown]
# <a id="11-drift-detection-across-walk-forward-folds"></a>
#
# ## 11. 检测不同前向滚动折之间的漂移
#
# 跟踪各特征在不同前向滚动折中的 SHAP 绝对值均值，可能在性能指标变化前就发现机制发生变化。`DRIFT_THRESHOLD` 表示本笔记本将多大的百分比变化标记为值得进一步检查；这是约定值，并非通过测量确定的分界点。

# %%
DRIFT_THRESHOLD = 50  # 百分比变化阈值

fold_importances = []
for fold_idx, split in enumerate(mds.splits):
    fold_train = (df[date_col] >= split["train_start"]) & (df[date_col] <= split["train_end"])
    fold_test = (df[date_col] >= split["val_start"]) & (df[date_col] <= split["val_end"])

    Xtr = df.loc[fold_train, FEATURE_COLS].values
    ytr = df.loc[fold_train, mds.label_col].values
    Xte = df.loc[fold_test, FEATURE_COLS].values

    valid_tr = np.isfinite(ytr)
    Xtr, ytr = Xtr[valid_tr], ytr[valid_tr]

    if len(Xtr) < 100 or len(Xte) < 50:
        continue

    fold_model = lgb.LGBMRegressor(**lgb_params)
    fold_model.fit(Xtr, ytr)

    fold_explainer = shap.TreeExplainer(fold_model)
    fold_shap = fold_explainer.shap_values(Xte)
    fold_importance = np.abs(fold_shap).mean(axis=0)

    fold_importances.append(
        {"fold": fold_idx, **dict(zip(FEATURE_COLS, fold_importance, strict=False))}
    )

fold_imp_df = pl.DataFrame(fold_importances)

# %% [markdown]
# 漂移分析把每一折的特征重要性与第一折作比较。只有分母有实际意义时，百分比变化才有意义。如果某个特征在基准折的 SHAP 绝对值均值接近零，即便绝对变化微不足道，百分比也可能极大。因此，仅当特征在基准折的重要性超过最重要特征的某一小部分时，才将其纳入漂移排名。

# %%
if len(fold_importances) >= 2:
    baseline = {k: v for k, v in fold_importances[0].items() if k != "fold"}
    importance_floor = 0.05 * max(baseline.values())

    drift_records = []
    for feat in FEATURE_COLS:
        base_val = baseline[feat]
        if base_val < importance_floor:
            continue
        values = fold_imp_df[feat].to_list()
        max_change = max(abs(v - base_val) / base_val * 100 for v in values[1:])
        drift_records.append(
            {
                "feature": feat,
                "baseline_shap": round(base_val, 5),
                "max_change_pct": round(max_change, 1),
            }
        )

    drift_df = pl.DataFrame(drift_records).sort("max_change_pct", descending=True)
    drifted_features = drift_df.filter(pl.col("max_change_pct") > DRIFT_THRESHOLD)

# %% [markdown]
# <a id="features-whose-importance-shifts-more-than-drift_threshold-across-folds"></a>
#
# ### 重要性在各折之间的变化超过 `DRIFT_THRESHOLD` 的特征

# %%
if len(fold_importances) < 2:
    drifted_features = pl.DataFrame(
        schema={"feature": str, "baseline_shap": float, "max_change_pct": float}
    )
drifted_features

# %%
# 展示排名靠前的特征在各折中的重要性
if len(fold_importances) >= 2:
    top_drift = drift_df["feature"][:6].to_list()
    fig, ax = plt.subplots(figsize=(10, 5))
    folds = fold_imp_df["fold"].to_list()
    drift_palette = [
        COLORS["blue"],
        COLORS["amber"],
        COLORS["copper"],
        COLORS["positive"],
        COLORS["slate"],
        COLORS["negative"],
    ]
    for i, feat in enumerate(top_drift):
        ax.plot(
            folds,
            fold_imp_df[feat].to_list(),
            marker="o",
            color=drift_palette[i % len(drift_palette)],
            label=feat,
            linewidth=1.5,
        )
    lead_feat = drift_df["feature"][0]
    lead_change = drift_df["max_change_pct"][0]
    # 显示文字：前向滚动折
    ax.set_xlabel("Walk-Forward Fold")
    # 显示文字：|SHAP| 的均值
    ax.set_ylabel("Mean |SHAP|")
    # 显示文字：各前向滚动折的 SHAP 绝对值均值，每条线代表一个特征
    ax.set_title("Mean absolute SHAP by walk-forward fold, one line per feature")
    ax.legend(fontsize=8, ncol=2)
    # 显示文字：横轴为前向滚动折，纵轴为 SHAP 绝对值的均值；每条线代表一个主要特征，显示其归因如何逐折变化。
    show_with_alt(
        fig,
        "Mean absolute SHAP value against walk-forward fold, one line per leading "
        "feature, showing how each feature's attribution moves from fold to fold.",
    )

# %% [markdown]
# **解读**：重要性在各折间变化显著的特征，可能对应取决于市场状态的信号。重要性稳定提示关系较稳健。重要性不断下降是概念漂移的早期警讯，值得在模型性能下降前展开调查。

# %% [markdown]
# <a id="12-shap-based-feature-selection"></a>
#
# ## 12. 基于 SHAP 选择特征
#
# 按 |SHAP| 的均值对特征排序，选取前 $k$ 个重新训练，并在该折的**验证**窗口评估横截面 IC。前面的模型选择已经接触过该窗口。删除噪声特征可减少模型可拟合的干扰因素，本例是否获益要看曲线。


# %%
ranked_features = importance_df["feature"].to_list()
k_values = [5, 10, 15, len(FEATURE_COLS)]

selection_results = []
for k in k_values:
    top_k = ranked_features[:k]
    top_k_idxs = [FEATURE_COLS.index(f) for f in top_k]

    m = lgb.LGBMRegressor(**lgb_params)
    m.fit(X_train[:, top_k_idxs], y_train)
    pred = m.predict(X_test[:, top_k_idxs])
    ic = cross_sectional_ic_mean(y_test, pred, dates_test, symbols_test)
    selection_results.append({"top_k": k, "ic": round(ic, 4), "features_used": len(top_k)})

selection_df = pl.DataFrame(selection_results)
selection_df

# %%
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(
    selection_df["top_k"],
    selection_df["ic"],
    "o-",
    color=COLORS["slate"],
    linewidth=2,
    markersize=8,
)
# NaN 是一种浮点值，并非空值，因此要显式过滤。如果前 k 个全是市场层面的特征，则横截面 IC 无定义，见下文。
defined_ic = selection_df.filter(pl.col("ic").is_not_null() & pl.col("ic").is_not_nan())
best_row = defined_ic.sort("ic", descending=True).row(0, named=True)
# 显示文字：特征数量（按 SHAP 排名前 k）
ax.set_xlabel("Number of Features (Top-k by SHAP)")
# 显示文字：验证集 IC
ax.set_ylabel("Validation IC")
# 显示文字：验证集 IC 随保留的 SHAP 高排名特征数的变化
ax.set_title("Validation IC against the number of SHAP-ranked features kept")
# 显示文字：横轴为所保留的高排名特征数量，纵轴为验证集 IC；每个点对应一种子集大小。
show_with_alt(
    fig,
    "Validation IC against the number of top-ranked features retained, one point per subset size.",
)

# %% [markdown]
# **如何解读结果**：上方 `selection_df` 表列出了精确数值。在这一折，每个按 SHAP 排名选出的子集，验证集 IC 都接近零，且 IC 并不随 $k$ 单调变化。五特征子集是个特例：按 |SHAP| 均值排在前五位的都是市场层面序列（收益率曲线斜率及其 z 分数、市场状态持续时间、经过分数阶差分的 QQQ 与 VNQ 价格），在**同一个日期对每个资产代码的取值都相同**。模型仅依赖这些特征时，每天对横截面中所有资产的预测都一样，所以横截面 IC 无定义（记为 `NaN`）。这提醒我们，横截面信号必须来自*资产之间*有差异的特征，单靠宏观状态无法产生这样的信号。其余能够算出 IC 的子集也都无法与零区分。在全特征验证集 IC 本身都无法与零区分的市场状态下，按 SHAP 排名删减特征没有可以恢复的信号，既不会挽救表现，也不会破坏表现。要判断 SHAP 特征删减是否有益，需要考察全特征 IC 为正的折。`04_optuna_tuning` 通过前向滚动超参数优化，综合多个折的交叉验证结果来回答这个问题。

# %% [markdown]
# <a id="publication-figure-artifact"></a>
#
# ### 出版用图的数据文件
#
# 书中的蜂群图从冻结的数据文件中读取 ETF 和标普 500 期权的精简 SHAP 数组。这样即使修改排版，也无须重新训练 GBM。

# %%
BEESWARM_CASE_STUDIES = ["etfs", "sp500_options"]
MAX_BEESWARM_SAMPLES = 5000


def _build_beeswarm_panel(cs_id: str, label: str) -> dict[str, np.ndarray | str | int]:
    mds_panel = load_modeling_dataset(cs_id, label, max_symbols=MAX_SYMBOLS)
    df_panel = mds_panel.dataset.to_pandas()
    features_panel = mds_panel.feature_names
    split_panel = mds_panel.splits[0]

    train_mask_panel = (df_panel[mds_panel.date_col] >= split_panel["train_start"]) & (
        df_panel[mds_panel.date_col] <= split_panel["train_end"]
    )
    test_mask_panel = (df_panel[mds_panel.date_col] >= split_panel["val_start"]) & (
        df_panel[mds_panel.date_col] <= split_panel["val_end"]
    )

    X_train_panel = df_panel.loc[train_mask_panel, features_panel].values
    y_train_panel = df_panel.loc[train_mask_panel, mds_panel.label_col].values
    X_test_panel = df_panel.loc[test_mask_panel, features_panel].values
    y_test_panel = df_panel.loc[test_mask_panel, mds_panel.label_col].values

    valid_train = np.isfinite(y_train_panel)
    X_train_panel, y_train_panel = X_train_panel[valid_train], y_train_panel[valid_train]
    valid_test = np.isfinite(y_test_panel)
    X_test_panel = X_test_panel[valid_test]

    if len(X_test_panel) > MAX_BEESWARM_SAMPLES:
        rng = np.random.default_rng(SEED)
        idx = rng.choice(len(X_test_panel), MAX_BEESWARM_SAMPLES, replace=False)
        X_test_panel = X_test_panel[idx]

    panel_model = lgb.LGBMRegressor(**lgb_params)
    panel_model.fit(X_train_panel, y_train_panel)
    panel_explainer = shap.TreeExplainer(panel_model)
    panel_shap_values = panel_explainer.shap_values(X_test_panel)

    return {
        "display_name": SHORT_NAMES.get(cs_id, cs_id),
        "feature_names": np.array(features_panel),
        "x_test": X_test_panel.astype(np.float32),
        "shap_values": panel_shap_values.astype(np.float32),
        "n_samples": len(X_test_panel),
    }


def write_figure_12_7_artifact() -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    panels = {}
    panel_ids = []
    skipped = []
    for cs_id in BEESWARM_CASE_STUDIES:
        label = PRIMARY_LABELS.get(cs_id)
        if label is None:
            continue
        try:
            panels[cs_id] = _build_beeswarm_panel(cs_id, label)
        except FileNotFoundError as exc:
            # 书中配图需要全部子图，但只有一个案例研究产物的读者也应能完成本笔记本自身的分析。记录缺少哪个子图，然后继续执行。
            skipped.append(f"{cs_id} ({exc})")
            continue
        panel_ids.append(cs_id)

    if skipped:
        # 显示文字：因缺少必要产物而跳过的蜂群子图：
        print("Beeswarm panels skipped for want of artifacts: " + "; ".join(skipped))

    artifact = OUTPUT_DIR / "figure_12_7_shap_beeswarm.npz"
    payload: dict[str, np.ndarray | str | int] = {"panel_ids": np.array(panel_ids)}
    for cs_id, panel in panels.items():
        for key, value in panel.items():
            payload[f"{cs_id}__{key}"] = value
    np.savez(artifact, **payload)
    return artifact


figure_12_7_artifact = write_figure_12_7_artifact()
# 显示文字：出版用图的数据文件已写入：`{figure_12_7_artifact}`
print(f"Wrote publication figure artifact: {figure_12_7_artifact}")

# %% [markdown]
# <a id="13-key-takeaways"></a>
#
# ## 13. 要点回顾
#
# **全局重要性**：在这一折，SHAP、PFI 和 MDI 的结论只部分一致。三种方法对主要特征的排名一致时，解释对方法选择较为稳健；若排名有分歧，解释就依赖具体方法，将其作为模型推理依据报告时必须注明产生该解释的方法。
#
# **交互效应**：SHAP 交互矩阵显示，预测是否大致能分解为若干主效应（对角线占主导），还是携带信号的是取决于市场状态的特征组合（较强的非对角线元素）。这一折的矩阵是诊断依据。要从中得出结论，应与相邻折的同一矩阵比较，不能只参照事先的预期。
#
# **漂移检测**：针对每个特征，逐折跟踪 |SHAP| 均值，并用相对第 0 折基准的最大百分比变化做汇总。只有在基准折确实重要的特征才报告这个百分比。基准重要性接近零的特征要排除，因为微小的绝对变化除以接近零的分母，也会膨胀成虚假的“漂移”。观察到多大的变化值得采取行动，取决于阈值。`DRIFT_THRESHOLD` 是本笔记本采用的约定，不能直接搬到其他资产范围或特征集合。
#
# **特征选择**：在这一折，各个 SHAP 排名子集的验证集 IC 均接近零，随 $k$ 的变化也不单调。没有哪个子集与全特征基准或零之间存在有意义的差异，因此本例无法展示“IC 在 $k < N$ 时达到峰值”的模式。`04_optuna_tuning` 在全特征 IC 为正的折展示了这种模式。
#
# **下一步**：`09_xai_limitations` 分析解释的不稳定性；`11_conformal_gbm` 展示如何用预测区间量化不确定性。
