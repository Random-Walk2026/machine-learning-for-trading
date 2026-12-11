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
# <a id="grid-search-vs-optuna-hpo-method-comparison"></a>
#
# # 网格搜索与 Optuna：比较超参数优化方法
#
# **Docker 镜像**：`ml4t`
#
# **第 12 章，第 12.4 节**：使用 Optuna 进行高级超参数调优
#
# <a id="purpose"></a>
#
# ## 目的
# 本笔记本在相同的参数评估预算下比较网格搜索与 Optuna 的贝叶斯优化。先考察网格可以穷举的空间，再考察网格无法穷举的连续空间。我们还衡量验证集过拟合：随着试验次数增加，测试集 IC 如何偏离验证集 IC。
#
# <a id="key-insight"></a>
#
# ## 核心认识
# 比较结果取决于搜索空间。在足够小、可以遍历的网格上，采样器没有可利用的优势，穷举必然能找到最优组合。在连续空间中，采样才可能找到离散网格根本表示不了的配置。文中记录的实际耗时来自单次、未经控制的运行，不能用来比较成本。
#
# <a id="cross-references"></a>
#
# ## 相关内容
# - **第 12.4 节**：TPE、剪枝，以及关于验证集过拟合的专栏
# - **相关笔记本**：`04_optuna_tuning`（完整工作流程）、`06_optuna_multi_asset`（多目标优化）
#
# <a id="references"></a>
#
# ## 参考文献
# - Bergstra 与 Bengio（2012），《Random Search for Hyper-Parameter Optimization》（超参数优化中的随机搜索）
# - Akiba 等（2019），《Optuna: A Next-generation HPO Framework》（Optuna：新一代超参数优化框架）

# %% [markdown]
# <a id="1-setup"></a>
#
# ## 1. 准备工作

# %%
# 中文说明
# 网格搜索与 Optuna：比较两种超参数优化方法的收敛情况和最终得分。
"""Grid Search against Optuna - compare HPO methods on convergence and final score."""

import time
import warnings

# 先加载 lightgbm，再加载任何会导入 scikit-learn 的模块，包括 ml4t.diagnostic。整个进程使用最先加载的 OpenMP 运行库；在 macOS ARM64 上，如果先加载 sklearn 的运行库，LightGBM 下一次多线程拟合就会发生段错误。本笔记本拟合时使用 n_jobs=-1。
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import polars as pl
from ml4t.diagnostic.metrics import cross_sectional_ic_series
from optuna.samplers import TPESampler
from sklearn.model_selection import ParameterGrid

# 使用数组和 eval_set 拟合时，LightGBM 会记录自动生成的特征名，而用于预测的数组没有可供比较的特征名，所以 sklearn 每次预测都会发出警告。仅过滤这条消息，保留同类其他警告；拟合和预测均不受影响。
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
    ic_clean = ic_per_date.drop_nans("ic").drop_nulls("ic")
    return float(ic_clean["ic"].mean()) if ic_clean.height else float("nan")


from utils.cv_splits import load_evaluation_config
from utils.modeling import load_modeling_dataset
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_with_alt

optuna.logging.set_verbosity(optuna.logging.WARNING)

# %% [markdown]
# <a id="settings"></a>
#
# ## 参数设置
#
# `PARAM_GRID` 定义搜索空间，两个搜索的评估次数都由它决定。网格搜索采用穷举，因此组合数为 `len(ParameterGrid(PARAM_GRID))`。第 5 节给 Optuna 同样多的试验次数，以保持预算相等。这里特意不再单设试验次数字段，否则调用者可能设置与网格大小不符的预算，无意中破坏比较条件。缩小搜索空间就会同时缩减两种搜索。
#
# `TRIAL_BUDGETS` 是第 8 节检验过拟合时依次使用的试验预算。该节搜索连续空间；网格大小并不限制这个空间，所以直接指定各档预算。
#
# `MAX_SYMBOLS` 限制每次拟合使用的资产数量，缩小规模运行时可设置此项。零表示使用全部资产。

# %% tags=["parameters"]
MAX_SYMBOLS = 0
PARAM_GRID = {
    "n_estimators": [50, 100, 200],
    "learning_rate": [0.01, 0.05, 0.1],
    "max_depth": [3, 5, 7],
    "num_leaves": [15, 31],
}
TRIAL_BUDGETS = [10, 25, 50, 75]
SEED = 42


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

# 测试集采用案例研究在 `setup.yaml` 中指定的留出集。所有前向滚动折都在留出期开始之前结束，因此任何一次搜索都接触不到这些数据。
eval_cfg = load_evaluation_config("etfs")
holdout_start = pd.Timestamp(eval_cfg["holdout_start"])
holdout_end = pd.Timestamp(eval_cfg["holdout_end"])
LABEL_HORIZON = 21  # 按交易日计，与 fwd_ret_21d 一致

# 隔离期：日期 d 的标签要到 LABEL_HORIZON 个交易日后才能确定，所以最后一个可用于验证的日期必须比留出期起点至少早这么多天。对应索引为 -(LABEL_HORIZON + 1)；若使用 -LABEL_HORIZON，标签到期日就会落在留出期的第一天。
pre_holdout_dates = np.sort(df.loc[df[date_col] < holdout_start, date_col].unique())
val_embargo_cutoff = pd.Timestamp(pre_holdout_dates[-(LABEL_HORIZON + 1)])

# 从第 0 折取训练集与验证集，按隔离截止日期截短验证集。
split0 = mds.splits[0]

train_mask = (df[date_col] >= split0["train_start"]) & (df[date_col] <= split0["train_end"])
val_end = min(pd.Timestamp(split0["val_end"]), val_embargo_cutoff)
val_mask = (df[date_col] >= split0["val_start"]) & (df[date_col] <= val_end)
test_mask = (df[date_col] >= holdout_start) & (df[date_col] <= holdout_end)

X_train = df.loc[train_mask, FEATURE_COLS].values
y_train = df.loc[train_mask, mds.label_col].values
X_val = df.loc[val_mask, FEATURE_COLS].values
y_val = df.loc[val_mask, mds.label_col].values
X_test = df.loc[test_mask, FEATURE_COLS].values
y_test = df.loc[test_mask, mds.label_col].values

primary_entity_col = mds.entity_cols[0]
dates_val = df.loc[val_mask, date_col].values
symbols_val = df.loc[val_mask, primary_entity_col].values
dates_test = df.loc[test_mask, date_col].values
symbols_test = df.loc[test_mask, primary_entity_col].values

# 去掉标签为 NaN 的样本
valid = np.isfinite(y_train)
X_train, y_train = X_train[valid], y_train[valid]
valid = np.isfinite(y_val)
X_val, y_val = X_val[valid], y_val[valid]
dates_val, symbols_val = dates_val[valid], symbols_val[valid]
valid = np.isfinite(y_test)
X_test, y_test = X_test[valid], y_test[valid]
dates_test, symbols_test = dates_test[valid], symbols_test[valid]

# 显示文字：ETF：`{len(FEATURE_COLS)}` 个特征
print(f"ETFs: {len(FEATURE_COLS)} features")
# 显示文字：训练集：`{len(X_train):,}`，验证集：`{len(X_val):,}`，测试集（留出集）：`{len(X_test):,}`
print(f"Train: {len(X_train):,}, Val: {len(X_val):,}, Test (holdout): {len(X_test):,}")
# 显示文字：留出窗口：`{holdout_start.date()}` → `{holdout_end.date()}`
print(f"Holdout window: {holdout_start.date()} → {holdout_end.date()}")


# %% [markdown]
# <a id="3-evaluation-functions"></a>
#
# ## 3. 评估函数


# %%
def evaluate_params(params):
    # 中文说明
    # 训练模型，返回验证集 IC。
    """Train model and return validation IC."""
    model = lgb.LGBMRegressor(**params, random_state=SEED, verbose=-1, n_jobs=-1)
    model.fit(X_train, y_train)
    return cross_sectional_ic_mean(y_val, model.predict(X_val), dates_val, symbols_val)


# %% [markdown]
# <a id="4-grid-search"></a>
#
# ## 4. 网格搜索
#
# 参数设置单元的 `PARAM_GRID` 包含四个参数，每个参数只有少数几个候选值，因此可以枚举全部组合。两种搜索的预算都等于组合总数。

# %%
grid = list(ParameterGrid(PARAM_GRID))
N_GRID = len(grid)
# 显示文字：网格搜索：`{N_GRID}` 个组合
print(f"Grid Search: {N_GRID} combinations")

grid_start = time.time()
grid_results = []
for i, params in enumerate(grid):
    ic = evaluate_params(params)
    grid_results.append({"params": params, "ic": ic})
    if (i + 1) % 18 == 0:
        print(f"  {i + 1}/{N_GRID} completed...")

grid_time = time.time() - grid_start
# 只在有限的 IC 值中选择。`max()` 使用 `<` 进行比较，而与 NaN 进行的大小比较结果都为假，因此，按原文的说法，只要列表中有 NaN，函数就会返回首项，即使它并非最佳值，也不会发出警告。
#
# 译注：原文对 NaN 位置的断言有误。对于仅含有限浮点数和 NaN 的非空列表，如果首项是 NaN，后续元素都无法取代它，`max()` 会返回该 NaN。如果首项是有限值，后续遇到的 NaN 不会取代当前最大值，函数仍会返回最大的有限值。
scored = [r for r in grid_results if np.isfinite(r["ic"])]
if not scored:
    raise RuntimeError("No grid configuration produced a finite IC.")
best_grid = max(scored, key=lambda x: x["ic"])
# 显示文字：耗时 `{grid_time:.1f}` 秒，最佳 IC 为 `{best_grid['ic']:.4f}`
print(f"Done in {grid_time:.1f}s, best IC {best_grid['ic']:.4f}")

# %% [markdown]
# <a id="5-optuna-same-budget-same-space"></a>
#
# ## 5. Optuna（相同预算、相同空间）
#
# 在同一个离散类别参数空间中运行 Optuna，使试验次数等于网格的组合数。


# %%
def optuna_objective(trial):
    # 直接使用 `PARAM_GRID` 中的值来生成建议，省去第二份候选值列表。这样两种方法天然使用同一空间，无须依赖两个列表恰好一致。
    params = {name: trial.suggest_categorical(name, values) for name, values in PARAM_GRID.items()}
    return evaluate_params(params)


optuna_start = time.time()
study = optuna.create_study(direction="maximize", sampler=TPESampler(seed=SEED))
study.optimize(optuna_objective, n_trials=N_GRID, show_progress_bar=True)
optuna_time = time.time() - optuna_start

# 显示文字：耗时 `{optuna_time:.1f}` 秒，最佳 IC 为 `{study.best_value:.4f}`
print(f"Done in {optuna_time:.1f}s, best IC {study.best_value:.4f}")

# %% [markdown]
# <a id="same-budget-comparison"></a>
#
# ### 相同预算下的比较

# %%
comparison_df = pl.DataFrame(
    {
        "method": ["Grid Search", "Optuna (Grid Space)"],
        "time_s": [round(grid_time, 1), round(optuna_time, 1)],
        "best_val_ic": [round(best_grid["ic"], 4), round(study.best_value, 4)],
    }
)
comparison_df

# %% [markdown]
# **如何理解这项比较。** 网格搜索评估 `PARAM_GRID` 中的每种组合，因此必然返回该空间的最大值。Optuna 在同一类别空间里获得相同次数的试验，但 TPE 采用有放回抽样，所以试验可能重复，覆盖的不同点会少于试验次数。因此在这里它不可能超过穷举，只有碰巧采到最优点才能打平。这并不能说明两种方法本身的优劣。在可以穷举的小空间里，采样器牺牲了覆盖率，也没有相应的优势可供利用。空间大到无法枚举时，搜索才有发挥的余地，第 6 节考察的正是这种情况。
#
# 实际耗时一列来自共享机器上一次未经控制的测量，而且两种搜索拟合的配置组合不同，各配置的训练成本也不同。这些时间不能作为基准测试，也不足以证明哪种方法成本更低。
#
# 本章的建议依然适用：参数数目 ≤4、每个参数候选值 ≤3 时，网格搜索足以胜任。连续空间使搜索能够到达离散网格无法表示的配置。这是空间的性质，不能据此衡量采样器的表现。

# %% [markdown]
# <a id="6-optuna-with-continuous-space"></a>
#
# ## 6. 使用 Optuna 搜索连续空间
#
# 贝叶斯优化真正的优势在于能够搜索网格无法完整表示的连续超参数空间。


# %%
def optuna_continuous_objective(trial):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 50, 300),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "max_depth": trial.suggest_int("max_depth", 2, 8),
        "num_leaves": trial.suggest_int("num_leaves", 8, 64),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
    }
    return evaluate_params(params)


cont_start = time.time()
study_cont = optuna.create_study(direction="maximize", sampler=TPESampler(seed=SEED))
study_cont.optimize(optuna_continuous_objective, n_trials=N_GRID, show_progress_bar=True)
cont_time = time.time() - cont_start

# 显示文字：耗时 `{cont_time:.1f}` 秒，最佳 IC 为 `{study_cont.best_value:.4f}`
print(f"Done in {cont_time:.1f}s, best IC {study_cont.best_value:.4f}")

# %% [markdown]
# <a id="7-efficiency-how-many-trials-reach-most-of-the-searchs-final-value"></a>
#
# ## 7. 搜索效率：多少次试验能达到最终最佳值的大部分水平

# %%
trials_df = study_cont.trials_dataframe()
best_ic = trials_df["value"].max()
threshold = 0.95 * best_ic if best_ic > 0 else best_ic * 1.05

cummax = trials_df["value"].cummax()
trials_to_95 = int((cummax >= threshold).idxmax()) + 1

# 显示文字：最佳 IC：`{best_ic:.4f}`
print(f"Best IC: {best_ic:.4f}")
print(f"95% threshold: {threshold:.4f}")
# 显示文字：达到最佳值的 95% 所需试验次数：`{trials_to_95}`
print(f"Trials to reach 95% of best: {trials_to_95}")

# %% [markdown]
# <a id="8-validation-overfitting-ic-divergence"></a>
#
# ## 8. 验证集过拟合：两种 IC 的背离
#
# 第 12.4 节关于验证集过拟合的专栏指出，长时间搜索会拟合验证窗口中的噪声。本节逐步增加试验预算，比较搜索取得的最高验证集 IC 与该预算下所选配置的留出集 IC，以衡量这种现象。

# %%
overfit_results = []

for budget in TRIAL_BUDGETS:
    sub_study = optuna.create_study(direction="maximize", sampler=TPESampler(seed=SEED))
    sub_study.optimize(optuna_continuous_objective, n_trials=budget, show_progress_bar=False)

    # 该预算下最佳的验证集 IC
    best_val_ic = sub_study.best_value

    # 训练最佳模型，在测试集上评估
    best_p = {**sub_study.best_params, "random_state": SEED, "verbose": -1, "n_jobs": -1}
    model = lgb.LGBMRegressor(**best_p)
    model.fit(X_train, y_train)
    test_ic = cross_sectional_ic_mean(y_test, model.predict(X_test), dates_test, symbols_test)

    overfit_results.append(
        {"trials": budget, "val_ic": round(best_val_ic, 4), "test_ic": round(test_ic, 4)}
    )
    # 显示文字：预算=`{budget:>3d}`：验证集 IC=`{best_val_ic:.4f}`，测试集 IC=`{test_ic:.4f}`
    print(f"  Budget={budget:>3d}: Val IC={best_val_ic:.4f}, Test IC={test_ic:.4f}")

overfit_df = pl.DataFrame(overfit_results)
overfit_df

# %%
fig, ax = plt.subplots(figsize=(8, 5))
# 显示文字：验证集 IC
ax.plot(
    overfit_df["trials"],
    overfit_df["val_ic"],
    "o-",
    color=COLORS["slate"],
    label="Validation IC",
    linewidth=2,
)
# 显示文字：测试集 IC
ax.plot(
    overfit_df["trials"],
    overfit_df["test_ic"],
    "s--",
    color=COLORS["amber"],
    label="Test IC",
    linewidth=2,
)
# 显示文字：Optuna 试验次数
ax.set_xlabel("Number of Optuna Trials")
# 显示文字：横截面 IC
ax.set_ylabel("Cross-sectional IC")
# 显示文字：不同试验预算下的验证集与留出集 IC
ax.set_title("Validation and holdout IC against the trial budget")
ax.legend()
# 显示文字：两条曲线均以搜索的试验次数为横轴，一条表示各预算下达到的验证集 IC，另一条表示相应预算下所选配置的留出集 IC。
show_with_alt(
    fig,
    "Two lines against the number of trials in the search: the validation IC the search "
    "reached at each budget, and the holdout IC of the configuration it selected there.",
)

# %% [markdown]
# **如何解读这两列，以及为什么只有一列能提供关于预算的信息。** 验证集这一列不可能下降。每档预算都从相同种子开始新的研究，因此更长预算的前一段会按相同顺序重复较短预算的试验，然后才增加新试验。记录的是截至当时的最大值，所以这一列的变化由计算方式决定。留出集这一列则没有这样的约束：它记录该预算下所选配置的样本外 IC，可以上升也可以下降，只有它能提供预算效果的信息。
#
# 按这一机制，超过某一预算之后，额外的试验会进一步拟合验证窗口的噪声，代价体现在样本外表现上。这正是第 12.4 节专栏描述的验证集过拟合，也是为什么试验预算需要选择，而不能一味求大。
#
# 这些预算档位用于诊断，不能作为选择程序。试验只覆盖最小预算及其以上的范围，无法观察更小预算的表现。此外，种子和数据折都保持不变，因此只能看到变化方向，无法估计其不确定范围。两条曲线的相对高度反映的是留出窗口本身的性质，不能据此断言调优有效。第 10 节研究另一个问题：用训练集与验证集合并重新拟合后，两种入选配置的表现有何差异。在同一个空间内调整预算，与比较来自两个空间的入选配置，是两项不同的测量。

# %% [markdown] tags=["results"]
# 在考察的最小预算处，留出集 IC 已经最高，因此本节关注的转折点可能落在预算梯度的下端或更低处，无法在这些档位之间观察到。图中展示了两个准则的背离，不能用来定位转折点。

# %% [markdown]
# <a id="9-visualization"></a>
#
# ## 9. 可视化

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# 左图：方法比较
methods = ["Grid Search", "Optuna\n(Grid Space)", "Optuna\n(Continuous)"]
ics = [best_grid["ic"], study.best_value, study_cont.best_value]
colors = [COLORS["slate"], COLORS["copper"], COLORS["amber"]]

ax1 = axes[0]
bars = ax1.bar(methods, ics, color=colors)
for bar, ic in zip(bars, ics, strict=False):
    ax1.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.001,
        f"{ic:.4f}",
        ha="center",
        fontsize=10,
    )
# 显示文字：验证集 IC
ax1.set_ylabel("Validation IC")
# 显示文字：各搜索方法入选配置的验证集 IC
ax1.set_title("Validation IC of each search's selected configuration")

# 右图：收敛过程
ax2 = axes[1]
ax2.scatter(trials_df["number"], trials_df["value"], s=15, alpha=0.5, color=COLORS["slate"])
# 显示文字：截至当前的最佳值
ax2.plot(trials_df["number"], cummax, color=COLORS["amber"], linewidth=2, label="Best so far")
ax2.axhline(threshold, linestyle="--", color="gray", linewidth=0.8, label="95% threshold")
# 显示文字：试验序号
ax2.set_xlabel("Trial Number")
ax2.set_ylabel("Validation IC")
# 显示文字：逐次试验的验证集 IC 与阈值
ax2.set_title("Validation IC by trial, against the threshold")
ax2.legend(fontsize=9)

# 显示文字：左图用带数值标签的柱子表示各搜索方法所选配置的验证集 IC。右图按试验序号展示每次试验的验证集 IC，实线表示截至当时的最佳值，虚线表示统计达到目标所需试验次数的阈值。
show_with_alt(
    fig,
    "Two panels. Left: one bar per search method, the validation IC of the "
    "configuration it selected, each labelled with its value. Right: every trial's "
    "validation IC against its trial number, with a line tracing the best so far and a "
    "dashed line at the threshold used to count trials.",
)

# %% [markdown]
# <a id="10-final-test-set-evaluation"></a>
#
# ## 10. 最终测试集评估

# %%
X_trainval = np.vstack([X_train, X_val])
y_trainval = np.concatenate([y_train, y_val])

# 网格搜索的最佳配置
grid_model = lgb.LGBMRegressor(**best_grid["params"], random_state=SEED, verbose=-1)
grid_model.fit(X_trainval, y_trainval)
grid_test_ic = cross_sectional_ic_mean(y_test, grid_model.predict(X_test), dates_test, symbols_test)

# Optuna 连续搜索的最佳配置
cont_params = {**study_cont.best_params, "random_state": SEED, "verbose": -1}
cont_model = lgb.LGBMRegressor(**cont_params)
cont_model.fit(X_trainval, y_trainval)
cont_test_ic = cross_sectional_ic_mean(y_test, cont_model.predict(X_test), dates_test, symbols_test)

# %%
final_df = pl.DataFrame(
    {
        "method": ["Grid Search", "Optuna (Continuous)"],
        "test_ic": [round(grid_test_ic, 4), round(cont_test_ic, 4)],
    }
)
final_df

# %% [markdown]
# **解读**：这是本笔记本的核心比较，评估使用案例研究的留出集，本笔记本的任何搜索都无法接触它。比较对象只有两个配置，分别由两种搜索根据验证集选出。无论哪一个样本外得分更高，结论只涉及这两个配置，不能推广到它们各自的搜索空间，因为网格中其余配置从未在留出集上评分。
#
# 请结合前面的预算扫描理解这个结果。前者专门用来回答在同一空间内搜索*多长时间*的问题；这里考察的是入选配置分别来自两个不同的空间。在这个 ETF 预测目标上，IC 信号很弱，两项比较都不足以支持单凭验证集数值作判断。

# %% [markdown] tags=["results"]
# **运行一次本笔记本无法判断网格搜索与 Optuna 的优劣。** 使用较早版本的 ETF 案例产物执行相同代码时，两者的排名恰好相反。这种不稳定性本身就是研究发现：验证集 IC 较低且噪声较大时，搜索方法并不能决定结果。可靠的防线是保留搜索绝对接触不到的留出集，并采用 `04_optuna_tuning` 演示的前向滚动超参数优化。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# <a id="grid-search"></a>
#
# ### 网格搜索
#
# | 优点 | 局限 |
# |------|------|
# | 简单，可复现 | 组合数随维度呈指数增长 |
# | 穷举整个网格 | 只能使用预设的离散值 |
# | 便于并行 | 在表现不佳的区域也会耗费评估次数 |
#
# <a id="optuna-bayesian"></a>
#
# ### Optuna（贝叶斯优化）
#
# | 优点 | 局限 |
# |------|------|
# | 通过 TPE 有针对性地采样 | 设置更复杂 |
# | 支持连续搜索空间 | 结果随随机种子变化 |
# | 可在搜索过程中调整采样 | 需要较多试验才能获得稳定结果 |
#
# <a id="practical-recommendations"></a>
#
# ### 实践建议
#
# 1. **网格搜索**：参数不超过 4 个，且每个参数最多有 3 个候选值时适用。
# 2. **Optuna**：参数超过 4 个或取值范围连续时优先考虑。
# 3. **预算**：GBM 调优常采用 50–100 次试验，但预算本身是需要选择的参数，并无固定默认值。用嵌套验证或前向滚动验证选定预算，然后只在留出集上评分一次。第 8 节查看不同预算下的留出集结果，是为了在事后诊断中*展示*两个准则的背离，不能用它选择预算。
# 4. **始终**：预留一份优化过程完全不接触的测试集。
#
# **下一步**：`04_optuna_tuning` 给出含剪枝和前向滚动超参数优化的完整 Optuna 流程，`06_optuna_multi_asset` 介绍多目标优化。
