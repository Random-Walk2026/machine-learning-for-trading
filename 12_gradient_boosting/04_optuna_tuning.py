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
# <a id="hyperparameter-tuning-with-optuna"></a>
#
# # 使用 Optuna 调整超参数
#
# **Docker 镜像**：`ml4t`
#
# **第 12 章 §12.4**：用 Optuna 进行高级超参数调优
#
# <a id="purpose"></a>
#
# ## 目的
# 本篇在 ETF 案例上演示如何利用 Optuna 的贝叶斯优化框架和 TPE 高效搜索超参数。先在单折上结合剪枝与提前停止做调参，再扩展为跨滚动向前折取平均的超参数优化（HPO），后者是 §12.4 为金融数据推荐的方法。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
# 完成后，你将能够：
# - 使用 Optuna 的“运行时定义”API 调节 LightGBM 超参数。
# - 使用提前停止和 MedianPruner 减少无效计算。
# - 通过对滚动向前评估取平均，实现尊重时间顺序的调参。
# - 解读超参数重要性排名。
# - 在留出数据上比较默认模型和调参模型的表现。
#
# <a id="cross-references"></a>
#
# ## 交叉参考
# - **§12.4**：TPE、剪枝、GBM 调参策略与考虑时间序列的调优。
# - **相关笔记本**：`07_hpo_comparison` 比较网格搜索与 Optuna，`06_optuna_multi_asset` 介绍多目标优化。

# %% [markdown]
# <a id="1-setup"></a>
#
# ## 1. 环境设置

# %%
# 中文说明
# 用 Optuna 调参：基于 TPE 和剪枝优化 GBM。
"""Hyperparameter Tuning with Optuna - TPE-based optimization with pruning for GBMs."""

import time
import warnings
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl

# 在数组上训练且提供 eval_set 时，LightGBM 会记录自动生成的特征名；随后用无列名的数组预测，sklearn 会因无法比较而每次警告。只过滤这一条消息，不屏蔽整个警告类别，拟合与预测均不受影响。
warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names",
    category=UserWarning,
    module="sklearn.utils.validation",
)

import lightgbm as lgb
import optuna
from lightgbm import LGBMRegressor
from ml4t.diagnostic.metrics import cross_sectional_ic_series
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler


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


from utils.cv_splits import load_evaluation_config
from utils.modeling import load_modeling_dataset
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_with_alt

optuna.logging.set_verbosity(optuna.logging.WARNING)

# %% tags=["parameters"]
N_TRIALS = 50
# 0 = all folds for walk-forward HPO
MAX_FOLDS = 0
SEED = 42


# %%
set_global_seeds(SEED)
# %% [markdown]
# <a id="2-load-etf-features"></a>
#
# ## 2. 加载 ETF 特征

# %%
mds = load_modeling_dataset("etfs", "fwd_ret_21d")
df = mds.dataset.to_pandas()
date_col = mds.date_col
FEATURE_COLS = mds.feature_names

n_folds = len(mds.splits)
if MAX_FOLDS > 0:
    n_folds = min(n_folds, MAX_FOLDS)

# 测试集就是案例在 `setup.yaml` 中声明的最终留出集。每个滚动向前折都在留出期开始之前结束，整个搜索过程中均看不到它。
eval_cfg = load_evaluation_config("etfs")
holdout_start = pd.Timestamp(eval_cfg["holdout_start"])
holdout_end = pd.Timestamp(eval_cfg["holdout_end"])
LABEL_HORIZON = 21  # 以交易日计，与 fwd_ret_21d 对应

# 隔离期：日期 d 的标签直到 LABEL_HORIZON 个交易日后才确定，因此最后允许使用的验证日期要比留出期开始日早这么多天。正确的索引为 -(LABEL_HORIZON + 1)；若用 -LABEL_HORIZON，标签终点会落入留出期首日。
pre_holdout_dates = np.sort(df.loc[df[date_col] < holdout_start, date_col].unique())
val_embargo_cutoff = pd.Timestamp(pre_holdout_dates[-(LABEL_HORIZON + 1)])

# 单折演示选用最近的滚动向前折（第 0 折），并按上面的隔离截止日裁去第 0 折验证窗口末端。
split0 = mds.splits[0]

train_mask = (df[date_col] >= split0["train_start"]) & (df[date_col] <= split0["train_end"])
val_end = min(pd.Timestamp(split0["val_end"]), val_embargo_cutoff)
val_mask = (df[date_col] >= split0["val_start"]) & (df[date_col] <= val_end)
test_mask = (df[date_col] >= holdout_start) & (df[date_col] <= holdout_end)

primary_entity_col = mds.entity_cols[0]

X_train = df.loc[train_mask, FEATURE_COLS].values
y_train = df.loc[train_mask, mds.label_col].values
X_val = df.loc[val_mask, FEATURE_COLS].values
y_val = df.loc[val_mask, mds.label_col].values
X_test = df.loc[test_mask, FEATURE_COLS].values
y_test = df.loc[test_mask, mds.label_col].values
dates_val = df.loc[val_mask, date_col].values
symbols_val = df.loc[val_mask, primary_entity_col].values
dates_test = df.loc[test_mask, date_col].values
symbols_test = df.loc[test_mask, primary_entity_col].values

# 剔除标签为 NaN 的行
valid = np.isfinite(y_train)
X_train, y_train = X_train[valid], y_train[valid]
valid = np.isfinite(y_val)
X_val, y_val = X_val[valid], y_val[valid]
dates_val, symbols_val = dates_val[valid], symbols_val[valid]
valid = np.isfinite(y_test)
X_test, y_test = X_test[valid], y_test[valid]
dates_test, symbols_test = dates_test[valid], symbols_test[valid]

# 显示文字：ETF：`{len(FEATURE_COLS)}` 个特征，N_TRIALS 为 `{N_TRIALS}`
print(f"ETFs: {len(FEATURE_COLS)} features, N_TRIALS: {N_TRIALS}")
# 显示文字：训练 `{len(X_train):,}` 行，验证 `{len(X_val):,}` 行，测试（最终留出）`{len(X_test):,}` 行
print(f"Train: {len(X_train):,}, Val: {len(X_val):,}, Test (holdout): {len(X_test):,}")
# 显示文字：留出窗口：`{holdout_start.date()}` → `{holdout_end.date()}`
print(f"Holdout window: {holdout_start.date()} → {holdout_end.date()}")
# 显示文字：可用滚动向前折：`{len(mds.splits)}` 个（使用 `{n_folds}` 个）
print(f"Walk-forward folds available: {len(mds.splits)} (using {n_folds})")


# %% [markdown]
# <a id="3-lightgbm-hyperparameters-what-to-tune"></a>
#
# ## 3. LightGBM 的哪些超参数值得调？
#
# §12.4 详细讨论各参数族及其作用。重要的是，在信噪比较低的环境中，**正则化参数往往对样本外表现影响最大**。
#
# 各参数搜索范围见下方目标函数中对应的 `suggest_*` 调用。表中只解释各参数的作用，避免重复列出可能逐渐与代码不一致的边界。
#
# <a id="structure"></a>
#
# ### 结构
#
# | 参数 | 作用 |
# |-----------|--------|
# | `num_leaves` | 控制树的复杂度；叶子更多，能拟合更多细节，也更早过拟合 |
# | `learning_rate` | 步长；保持较低值，由提前停止选择轮数 |
# | `max_depth` | 对按叶生长再加一层约束 |
# | `min_child_samples` | 叶节点所需的最少行数；数值越大，拟合越平滑 |
#
# <a id="regularization"></a>
#
# ### 正则化
#
# | 参数 | 作用 |
# |-----------|--------|
# | `reg_alpha`（L1） | 对叶节点权重施加 Lasso 惩罚 |
# | `reg_lambda`（L2） | 对叶节点权重施加岭惩罚 |
# | `subsample` | 每棵树的样本行抽样比例 |
# | `colsample_bytree` | 每棵树的特征列抽样比例 |

# %% [markdown]
# <a id="4-define-objective-with-early-stopping-and-pruning"></a>
#
# ## 4. 定义含提前停止与剪枝的目标函数
#
# Optuna 的**运行时定义** API 在目标函数内部动态定义搜索空间。这里加入两种提高效率的机制：
#
# - **提前停止**：LightGBM 监视验证损失，一旦不再改善就停止添加树，因此将 `n_estimators` 设为较高上限，由回调确定实际树数。
# - **剪枝**：Optuna 的 `MedianPruner` 会终止在相同提升步数上验证 IC 低于中位数的试验。现成的 `optuna_integration.LightGBMPruningCallback` 只支持损失类指标（即最小化），因此这里自定义简短回调，每隔 `report_every` 轮提升便报告一次横截面 IC。


# %%
class ICPruningCallback:
    # 中文说明
    # 向 Optuna 的单次试验报告验证 IC 的 LightGBM 回调。
    #
    # 每 `report_every` 轮报告一次，避免每轮预测的高成本。遵循研究的 MAXIMIZE 方向：当试验报告的 IC 低于当前中位数时，`should_prune()` 会触发剪枝。
    """LightGBM callback that reports validation IC to an Optuna trial.

    Reports every `report_every` rounds (predicting after every round is
    expensive). Honors the study's MAXIMIZE direction: `should_prune()` fires
    when the trial's reported IC is below the running median.
    """

    def __init__(self, trial, X_eval, y_eval, dates_eval, symbols_eval, report_every=20):
        self.trial = trial
        self.X_eval = X_eval
        self.y_eval = y_eval
        self.dates_eval = dates_eval
        self.symbols_eval = symbols_eval
        self.report_every = report_every

    def __call__(self, env):
        if (env.iteration + 1) % self.report_every != 0:
            return
        y_pred = env.model.predict(self.X_eval)
        ic = cross_sectional_ic_mean(self.y_eval, y_pred, self.dates_eval, self.symbols_eval)
        if not np.isfinite(ic):
            return
        self.trial.report(ic, step=env.iteration)
        if self.trial.should_prune():
            raise optuna.TrialPruned()


# %%
def objective(trial: optuna.Trial) -> float:
    # 中文说明
    # 含提前停止与基于 IC 剪枝的 Optuna 目标函数。
    """Optuna objective with early stopping and IC-based pruning."""
    params: dict[str, Any] = {
        "n_estimators": 500,  # 这里只是上限，实际轮数由提前停止决定
        "max_depth": trial.suggest_int("max_depth", 2, 8),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 8, 64),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
        "random_state": SEED,
        "verbose": -1,
        "n_jobs": -1,
    }

    callbacks = [
        lgb.early_stopping(50, verbose=False),
        lgb.log_evaluation(period=0),
        ICPruningCallback(trial, X_val, y_val, dates_val, symbols_val, report_every=20),
    ]

    model = LGBMRegressor(**params)
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        callbacks=callbacks,
    )

    y_pred = model.predict(X_val)
    ic = cross_sectional_ic_mean(y_val, y_pred, dates_val, symbols_val)
    if not np.isfinite(ic):
        # 未定义的 IC 不能当作负一；负一表示完美反向排名，是很强的信号。未定义意味着没有一个验证日产生足够多的不同预测值可供排序，因此这次试验没有目标值，应剪枝。
        raise optuna.TrialPruned
    return ic


# %% [markdown]
# <a id="5-run-optimization-study"></a>
#
# ## 5. 运行优化研究
#
# TPE（树结构 Parzen 估计器）分别为表现较好和较差的超参数维护密度估计，将后续评估集中在更有希望的区域。`MedianPruner` 会在各提升步上提前终止表现低于中位数的试验。

# %%
study = optuna.create_study(
    direction="maximize",
    sampler=TPESampler(seed=SEED),
    pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=10),
)

start_time = time.time()
study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=True)
study_time = time.time() - start_time

n_pruned = len([t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED])
n_complete = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])

# 显示文字：最佳试验编号：`{study.best_trial.number}`，IC：`{study.best_value:.4f}`
print(f"Best trial: #{study.best_trial.number}, IC: {study.best_value:.4f}")
# 显示文字：已完成 `{n_complete}` 次，已剪枝 `{n_pruned}` 次（`{100 * n_pruned / N_TRIALS:.0f}`%）
print(f"Completed: {n_complete}, Pruned: {n_pruned} ({100 * n_pruned / N_TRIALS:.0f}%)")
# 显示文字：实际总耗时：`{study_time:.1f}` 秒
print(f"Wall time: {study_time:.1f}s")

# %% [markdown]
# **剪枝效果**：提前终止弱试验，可把计算预算留给更有希望的配置。剪枝率与节省的实际时间取决于信噪比，目标越嘈杂，剪枝可能越激进。

# %% [markdown]
# <a id="6-best-hyperparameters"></a>
#
# ## 6. 最佳超参数

# %%
best_params_df = pl.DataFrame(
    [
        {"parameter": k, "value": f"{v:.4f}" if isinstance(v, float) else str(v)}
        for k, v in study.best_params.items()
    ]
)
best_params_df

# %% [markdown]
# <a id="7-compare-default-vs-tuned-model"></a>
#
# ## 7. 比较默认模型与调参模型

# %%
# 默认 LightGBM
default_model = LGBMRegressor(
    n_estimators=100, max_depth=4, learning_rate=0.1, random_state=SEED, verbose=-1
)
default_model.fit(X_train, y_train)

# 调优后的模型（重新训练，按验证集表现提前停止）
tuned_params: dict[str, Any] = {
    **study.best_params,
    "n_estimators": 500,
    "random_state": SEED,
    "verbose": -1,
    "n_jobs": -1,
}
tuned_model = LGBMRegressor(**tuned_params)
tuned_model.fit(
    X_train,
    y_train,
    eval_set=[(X_val, y_val)],
    callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(period=0)],
)

# %%
comparison = pl.DataFrame(
    {
        "model": ["Default", "Tuned (Optuna)"],
        "val_ic": [
            round(
                cross_sectional_ic_mean(
                    y_val, default_model.predict(X_val), dates_val, symbols_val
                ),
                4,
            ),
            round(
                cross_sectional_ic_mean(y_val, tuned_model.predict(X_val), dates_val, symbols_val),
                4,
            ),
        ],
        "test_ic": [
            round(
                cross_sectional_ic_mean(
                    y_test, default_model.predict(X_test), dates_test, symbols_test
                ),
                4,
            ),
            round(
                cross_sectional_ic_mean(
                    y_test, tuned_model.predict(X_test), dates_test, symbols_test
                ),
                4,
            ),
        ],
        "n_trees": [default_model.n_estimators, tuned_model.best_iteration_],
    }
)
comparison

# %% [markdown]
# **解读**：上表给出比较，最值得注意的是 `n_trees` 列。如果调优配置只提升一轮就停，其预测几乎是平的，所得验证 IC 依赖微小到没有多少实质意义的排名差异。无论这个模型的最终留出结果偏高还是偏低，都不能据此证明调参有效。
#
# 这正是 §12.4 关于验证集过拟合的专栏所说的问题。单个验证窗口几乎无法约束跨八个超参数的搜索，因此胜出的配置在一定程度上迎合了该窗口的噪声，留出表现可能偶然好、也可能偶然差。第 10 节改为跨多个滚动向前折平均目标值来重复搜索，这是能实质改变这个问题且成本最低的改动。

# %% [markdown]
# <a id="8-optimization-history"></a>
#
# ## 8. 优化历史

# %%
trials_df = study.trials_dataframe()
completed = trials_df[trials_df["state"] == "COMPLETE"].copy()

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# 左图：各次试验的散点和截至当时的最佳值
ax1 = axes[0]
ax1.scatter(
    completed["number"], completed["value"], s=20, alpha=0.5, color=COLORS["slate"], label="Trials"
)
best_so_far = completed["value"].cummax()
# 显示文字：截至当前的最佳值
ax1.plot(completed["number"], best_so_far, color=COLORS["amber"], linewidth=2, label="Best so far")
# 显示文字：试验编号
ax1.set_xlabel("Trial Number")
# 显示文字：验证 IC
ax1.set_ylabel("Validation IC")
# 显示文字：各次试验的验证 IC 与截至当时的最佳值
ax1.set_title("Validation IC by trial, with the best so far")
ax1.legend()

# 右图：已剪枝与已完成的试验
ax2 = axes[1]
states = ["Completed", "Pruned"]
counts = [n_complete, n_pruned]
colors = [COLORS["slate"], COLORS["silver_muted"]]
ax2.bar(states, counts, color=colors)
ax2.set_ylabel("Count")
# 显示文字：已完成和已剪枝的试验数
ax2.set_title("Trials completed and pruned")
for i, c in enumerate(counts):
    ax2.text(i, c + 0.5, str(c), ha="center", fontweight="bold")

# 显示文字：两幅子图。左图按试验编号绘制每次试验的验证 IC，并用折线跟踪截至当时达到的最高值。右图两根柱分别是完成和剪枝的试验数，各自标出数量。
show_with_alt(
    fig,
    "Two panels. Left: each trial's validation IC against its trial number, with a line "
    "tracing the best value reached so far. Right: two bars, the number of trials that "
    "completed and the number pruned, each labelled with its count.",
)

# %% [markdown]
# <a id="9-hyperparameter-importance"></a>
#
# ## 9. 超参数重要性

# %%
importance = optuna.importance.get_param_importances(study)

fig, ax = plt.subplots(figsize=(8, 5))
params_sorted = list(importance.keys())
values_sorted = list(importance.values())
ax.barh(params_sorted, values_sorted, color=COLORS["slate"])
# 显示文字：重要性（fANOVA）
ax.set_xlabel("Importance (fANOVA)")
# 显示文字：各超参数对验证目标的重要性
ax.set_title("Hyperparameter importance for the validation objective")
ax.invert_yaxis()
# 显示文字：水平柱状图显示 fANOVA 重要性，每个待调超参数一根柱，按对目标方差的解释占比从大到小排列。
show_with_alt(
    fig,
    "Horizontal bars of fANOVA importance, one per tuned hyperparameter, ordered from "
    "the largest share of the objective's variance down.",
)

# %% [markdown]
# **解读**：fANOVA 按超参数分解验证目标的方差，上图展示本研究中方差贡献有多集中。如果一个参数几乎解释了所有方差，其他参数彼此的排序就主要是噪声。这意味着多数配置很早就停止，叶权重惩罚或抽样比例还没来得及显出影响。这是此次研究的结果，并非普遍规律。信号这么弱，估出来的重要性曲面本身就有噪声，§12.4 的一般建议仍适用：将学习率固定在较低水平，让 Optuna 权衡树结构与正则化。

# %% [markdown]
# <a id="10-time-series-aware-tuning-averaged-walk-forward-hpo"></a>
#
# ## 10. 尊重时间顺序的调优：跨滚动向前折平均的 HPO
#
# 上面的单折搜索可能过拟合某一段市场时期。**跨滚动向前折平均的 HPO** 在多个时间窗口上评估每一次试验，返回平均 IC 作为目标函数。这是 §12.4 推荐用于金融数据的默认方案。
#
# 其计算成本与折数成正比，不过 Optuna 剪枝能提前淘汰较差试验，部分抵消新增成本。


# %%
def prepare_fold_data(fold_idx):
    # 中文说明
    # 为一个滚动向前折准备训练和验证数组。
    """Prepare train/val arrays for a walk-forward fold."""
    split = mds.splits[fold_idx]
    v_end = min(pd.Timestamp(split["val_end"]), val_embargo_cutoff)
    train_m = (df[date_col] >= split["train_start"]) & (df[date_col] <= split["train_end"])
    val_m = (df[date_col] >= split["val_start"]) & (df[date_col] <= v_end)

    X_tr = df.loc[train_m, FEATURE_COLS].values
    y_tr = df.loc[train_m, mds.label_col].values
    X_va = df.loc[val_m, FEATURE_COLS].values
    y_va = df.loc[val_m, mds.label_col].values
    dates_va = df.loc[val_m, date_col].values
    symbols_va = df.loc[val_m, primary_entity_col].values

    v = np.isfinite(y_tr)
    X_tr, y_tr = X_tr[v], y_tr[v]
    v = np.isfinite(y_va)
    X_va, y_va = X_va[v], y_va[v]
    dates_va, symbols_va = dates_va[v], symbols_va[v]
    return X_tr, y_tr, X_va, y_va, dates_va, symbols_va


# 预载所有折的数据，避免重复读写
# %% [markdown]
# 只有某个日期至少有 `IC_MIN_OBS` 只证券具备价格时才计分。若一折的整个验证窗口都达不到这个横截面宽度，那么任何配置都无法在该折计分。这种折在搜索之前就排除，使折集仅由数据决定。于是每次试验都在同样的折上评分，两个目标值才可比较。若某配置无法对其中一折排序，这次试验就没有可用分数，不能只报其余部分。

# %%
IC_MIN_OBS = 10


def fold_is_scorable(dates_va, min_obs=IC_MIN_OBS):
    # 中文说明
    # 检查这一折是否有至少一个验证日具备足够多的证券可供排序。
    """Whether any validation date in this fold carries enough names to rank."""
    per_date = pl.DataFrame({"timestamp": dates_va}).group_by("timestamp").len()
    return bool((per_date["len"] >= min_obs).any())


def widest_cross_section(dates_va, y_hat):
    # 中文说明
    # 任一验证日内各证券预测值的最大跨度。
    #
    # 若为零，说明模型对同一日期的所有证券只给出一个相同数值，横截面没有顺序，Spearman 也无从度量。
    """Largest spread of predictions inside a single validation date.

    Zero means the model returned one number per date, which leaves the
    cross-section with no order and Spearman with nothing to measure.
    """
    per_date = (
        pl.DataFrame({"timestamp": dates_va, "prediction": y_hat})
        .group_by("timestamp")
        .agg((pl.col("prediction").max() - pl.col("prediction").min()).alias("spread"))
    )
    return float(per_date["spread"].max())


all_folds = [prepare_fold_data(i) for i in range(n_folds)]
fold_data = [fold for fold in all_folds if fold_is_scorable(fold[4])]
if len(fold_data) < len(all_folds):
    # 显示文字：共 `{len(all_folds)}` 折，剔除 `{len(all_folds) - len(fold_data)}` 折：这些折没有任何验证日达到 `{IC_MIN_OBS}` 只证券，因此任何配置都不能在其上计分。
    print(
        f"Dropped {len(all_folds) - len(fold_data)} of {len(all_folds)} folds: no "
        f"validation date carries {IC_MIN_OBS} names, so no configuration could be "
        "scored on them."
    )
# 显示文字：在 `{len(fold_data)}` 个滚动向前折上计算平均目标
print(f"Scoring the averaged objective on {len(fold_data)} walk-forward folds")


# %%
def walkforward_objective(trial: optuna.Trial) -> float:
    # 中文说明
    # 滚动向前的平均目标：跨时间折求 IC 均值。
    """Averaged walk-forward objective: mean IC across temporal folds."""
    params: dict[str, Any] = {
        "n_estimators": 500,
        "max_depth": trial.suggest_int("max_depth", 2, 8),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 8, 64),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
        "random_state": SEED,
        "verbose": -1,
        "n_jobs": -1,
    }

    ics = []
    for fold_idx, (X_tr, y_tr, X_va, y_va, dates_va, symbols_va) in enumerate(fold_data):
        model = LGBMRegressor(**params)
        model.fit(
            X_tr,
            y_tr,
            eval_set=[(X_va, y_va)],
            callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(period=0)],
        )
        y_hat = model.predict(X_va)
        ic = cross_sectional_ic_mean(y_va, y_hat, dates_va, symbols_va)
        if not np.isfinite(ic):
            # 各试验必须用相同的折，否则就没有可报告的目标值；若只平均某个配置能够排出顺序的几折，每次试验就有了自己的评分集。记录最大的横截面跨度，以便说明为什么没有结果。
            trial.set_user_attr("unranked_fold", fold_idx)
            trial.set_user_attr("widest_cross_section", widest_cross_section(dates_va, y_hat))
            raise optuna.TrialPruned
        ics.append(ic)

    return float(np.mean(ics))


# %%
wf_study = optuna.create_study(
    direction="maximize",
    sampler=TPESampler(seed=SEED),
)

start_time = time.time()
wf_study.optimize(walkforward_objective, n_trials=N_TRIALS, show_progress_bar=True)
wf_time = time.time() - start_time

# 只要无法对其中一折排序，该试验就会被剪枝。若只用很少的折，一个困难的折占据大部分证据，就可能剪掉全部试验。应把这种结果理解为关于所用切分的信息，而非程序故障。
wf_completed = [
    trial for trial in wf_study.trials if trial.state == optuna.trial.TrialState.COMPLETE
]
unranked = sorted(
    {
        trial.user_attrs["unranked_fold"]
        for trial in wf_study.trials
        if "unranked_fold" in trial.user_attrs
    }
)
# 显示文字：滚动向前 HPO：`{len(wf_study.trials)}` 次试验中有 `{len(wf_completed)}` 次得到评分
print(f"Walk-forward HPO: {len(wf_completed)} of {len(wf_study.trials)} trials scored")
if wf_completed:
    # 显示文字：各折平均 IC 的最高值：`{wf_study.best_value:.4f}`
    print(f"Best mean IC across folds: {wf_study.best_value:.4f}")
else:
    widest = max(
        (
            trial.user_attrs["widest_cross_section"]
            for trial in wf_study.trials
            if "widest_cross_section" in trial.user_attrs
        ),
        default=float("nan"),
    )
    # 显示文字：没有配置能在折 `{unranked}` 中排出顺序，因此所有试验都已剪枝，本次平均目标搜索没有选中配置。该处日期内预测的最大跨度为 `{widest:.2e}`。下面只报告单折搜索结果。
    print(
        f"No configuration ranked fold(s) {unranked}, so every trial was pruned and the "
        f"averaged search selected nothing. Widest spread within a date there: {widest:.2e}. "
        "The comparison below reports the single-fold search alone."
    )
# 显示文字：实际耗时：`{wf_time:.1f}` 秒（单折搜索的 `{wf_time / study_time:.1f}` 倍）
print(f"Wall time: {wf_time:.1f}s ({wf_time / study_time:.1f}x single-fold)")

# %% [markdown]
# <a id="compare-single-fold-vs-walk-forward-tuning"></a>
#
# ### 比较单折调参与滚动向前调参
#
# 关键检验是把两组调好的超参数都放到最终留出的测试折上，比较哪一组的泛化表现更好。

# %%
single_test_ic = cross_sectional_ic_mean(
    y_test, tuned_model.predict(X_test), dates_test, symbols_test
)

rows = {
    "method": ["Single-fold HPO"],
    "best_val_ic": [round(study.best_value, 4)],
    "test_ic": [round(single_test_ic, 4)],
    "wall_time_s": [round(study_time, 1)],
}
if wf_completed:
    wf_params: dict[str, Any] = {
        **wf_study.best_params,
        "n_estimators": 500,
        "random_state": SEED,
        "verbose": -1,
        "n_jobs": -1,
    }
    wf_model = LGBMRegressor(**wf_params)
    wf_model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(period=0)],
    )
    wf_test_ic = cross_sectional_ic_mean(y_test, wf_model.predict(X_test), dates_test, symbols_test)
    rows["method"].append("Walk-forward HPO")
    rows["best_val_ic"].append(round(wf_study.best_value, 4))
    rows["test_ic"].append(round(wf_test_ic, 4))
    rows["wall_time_s"].append(round(wf_time, 1))

tuning_comparison = pl.DataFrame(rows)
tuning_comparison

# %% [markdown]
# **解读**：两个目标值与两个留出结果并不讲同一个故事，弄清原因比单看某个数更重要。横截面 IC 未定义的折，无法说明产生它的超参数好坏，因为近乎常数的预测没有排名可供相关性计算。这里要区分两种情形。若折太窄，任何配置都无法排名，这是数据的性质，应在搜索开始前剔除，以后每次试验使用相同的折。若只是某个具体配置排不出顺序，则是这次试验的性质，应视为无目标值并剪枝。无论哪种都不能按负一计分，否则就往平均数里塞了一个完美反向排名；只有四折时，均值会被推移四分之一。
#
# 拒绝为某一折评分会产生一种值得留意的结果。如果没有任何验证日达到 `IC_MIN_OBS` 只证券，IC 就无法定义，此情形已由搜索前的过滤器排除；另一个原因是每个日期内的预测都完全并列。提前停止能产生后一种情况：若第一轮之后验证损失就不再改善，拟合只得到一棵浅树，同一天内所有证券可能都落进同一个叶子，横截面就无从排序。能否摆脱这种局面，取决于搜索抽取多少种配置。使用全部八折与默认的 `N_TRIALS` 时，会有配置能对每折都给出排名；若两者同时缩减，可能所有试验都被剪枝，此时上方单元会列出无法排序的折，下方比较也只剩一行而非两行。
#
# 剩下的结论正是 §12.4 提醒读者注意的情况。调参模型与默认模型在留出集上的差距很小，而跨折搜索比单折搜索贵许多倍，上方计时行给出了具体倍数。跨折取平均的理由是阻止某一个窗口的噪声单独决定配置，而不是指望它为如此微弱的目标凭空制造信号。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **让数据决定树的数量，让剪枝器分配预算。** 将 `n_estimators` 设得较高，再用 `lgb.early_stopping` 为每种配置确定树的数量。本例通过自定义 IC 回调驱动 `MedianPruner`，在中途检查点终止表现落后的试验。上图给出了因此终止的试验数。
#
# 2. **搜索阶段的评分和最终结果的评估要使用不同的数据。** 测试集是本案例预先指定的留出集。每个滚动向前折都在测试期开始前结束，因此所有试验都未接触测试集。正因为如此，留出集一栏的结果才有解读价值。各配置在这一栏的差距很小，需要仔细比较。
#
# 3. **单个验证窗口会奖励退化模型。** 单折搜索选出的配置在拟合一棵树后就提前停止，预测值几乎没有变化。目标分数确实算得出来，却无法据此判断配置的优劣。跨折评估时，同一类模型在某些折上的 IC 无法定义，从另一面反映了同一个问题。
#
# 4. **分数未定义，既不等于得分差，也不意味着可以缩小评分样本。** 搜索如何处理无法评分的折，会决定它最终选出什么。给该折记最低分，会让采样器在没有测量依据的情况下避开一片参数区域。若只对某个配置能够评分的折取平均，每次试验就会按各自的一组折评分。这样一来，即使模型只在一个容易的折上排得出顺序，在其余折上都预测常数，也会得到奖励。应让所有试验都在同一组折上评分，无法在全部这些折上计分的试验视为没有目标值。
#
# 5. **试验预算本身也是参数，§12.4 给出了取值范围。** 书中建议从几百次这一量级的较低端起步，并指出继续增加试验次数，边际收益会递减，对验证集过拟合的风险则会上升。本次运行的预算由参数单元中的 `N_TRIALS` 指定。为了让笔记本易于运行，这里采用了较小的预算。
#
# **接下来**：`07_hpo_comparison` 比较网格搜索与 Optuna 的效率，`06_optuna_multi_asset` 展示如何围绕 IC 与换手率进行多目标优化。
