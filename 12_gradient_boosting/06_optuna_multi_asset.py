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
# <a id="multi-objective-hpo-and-cross-asset-transfer"></a>
#
# # 多目标超参数优化与跨资产迁移
#
# **Docker 镜像**：`ml4t`
#
# **第 12 章 §12.4**：用 Optuna 进行高级超参数调优
#
# <a id="purpose"></a>
#
# ## 目的
# 演示两种较高级的 HPO 方法：
#
# 1. 用 NSGA-II 进行**多目标优化**，找出 IC 与换手率之间的帕累托前沿，此时不存在唯一“最佳”解。
# 2. **跨资产迁移超参数**，检验在 ETF 上调好的参数能否泛化到加密资产和期货。
#
# <a id="key-insight"></a>
#
# ## 核心认识
# 实践中不能只关心 IC。高换手意味着高交易成本。多目标优化可揭示取舍的边界，让研究者选择兼顾信号质量与实施成本的配置。
#
# <a id="cross-references"></a>
#
# ## 交叉参考
# - **§12.4**：多目标优化，IC 与换手率。
# - **相关笔记本**：`04_optuna_tuning` 为单目标优化，`07_hpo_comparison` 比较网格搜索与 Optuna。
#
# <a id="references"></a>
#
# ## 参考资料
# - Deb 等（2002），《A Fast and Elitist Multi-Objective GA: NSGA-II》。
# - Akiba 等（2019），《Optuna: A Next-generation HPO Framework》。

# %% [markdown]
# <a id="1-setup"></a>
#
# ## 1. 环境设置

# %%
# 中文说明
# 多目标 HPO 与跨资产迁移：演示 NSGA-II 多目标调优与超参数迁移。
"""Multi-Objective HPO and Cross-Asset Transfer - demonstrate NSGA-II multi-objective tuning and hyperparameter transfer."""

import warnings

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from IPython.display import Markdown, display

# 在数组上拟合且指定 eval_set 时，LightGBM 会记录自动生成的特征名；sklearn 使用没有名称可供对比的数组预测时，每次均会警告。仅过滤这一条消息，不屏蔽该类别的其他警告；拟合与预测不受影响。
warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names",
    category=UserWarning,
    module="sklearn.utils.validation",
)

import optuna
from ml4t.diagnostic.metrics import cross_sectional_ic_series
from optuna.samplers import NSGAIISampler, TPESampler

from utils.modeling import load_modeling_dataset
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_with_alt


def cross_sectional_ic_mean(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    dates: np.ndarray,
    symbols: np.ndarray,
) -> float:
    # 中文说明
    # 在一折中逐日期求横截面 Spearman IC，然后取均值。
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
        min_obs=3,
    )
    ic_clean = ic_per_date.drop_nulls("ic")
    return float(ic_clean["ic"].mean()) if ic_clean.height else float("nan")


optuna.logging.set_verbosity(optuna.logging.WARNING)

# %% tags=["parameters"]
N_TRIALS = 50
SEED = 42


# %%
set_global_seeds(SEED)
# %%
ASSET_CONFIGS = [
    ("etfs", "fwd_ret_21d"),
    ("crypto_perps_funding", "fwd_ret_8h"),
    ("cme_futures", "fwd_ret_5d"),
]

# %% [markdown]
# <a id="2-load-features"></a>
#
# ## 2. 加载特征

# %%
datasets = {}

for cs_id, label in ASSET_CONFIGS:
    try:
        mds = load_modeling_dataset(cs_id, label)
        datasets[cs_id] = {"mds": mds, "feature_cols": mds.feature_names}
        # 显示文字：`{cs_id:30s}`：`{len(mds.dataset):>9,}` 行，`{len(mds.feature_names):>3}` 个特征
        print(f"{cs_id:30s}  {len(mds.dataset):>9,} rows  {len(mds.feature_names):>3} features")
    except Exception as e:
        print(f"{cs_id:30s}  SKIPPED: {e}")


# %% [markdown]
# <a id="3-evaluation-metrics"></a>
#
# ## 3. 评估指标
#
# 两个目标：
# 1. **IC（信息系数）**：预测值与收益率之间的 Spearman 相关。
# 2. **换手率**：预测值绝对变化量的均值，用作交易成本的代理。


# %%
def compute_turnover(predictions: np.ndarray) -> float:
    # 中文说明
    # 预测值绝对变化量的平均数（作为交易成本代理）。
    """Average absolute change in predictions (proxy for trading costs)."""
    if len(predictions) < 2:
        return 0.0
    pred_min, pred_max = predictions.min(), predictions.max()
    if pred_max - pred_min < 1e-8:
        return 0.0
    pred_norm = (predictions - pred_min) / (pred_max - pred_min)
    return float(np.mean(np.abs(np.diff(pred_norm))))


# %% [markdown]
# <a id="4-prepare-primary-dataset"></a>
#
# ## 4. 准备主要数据集
#
# 主要在 ETF 上优化；其他数据集用于分析跨资产迁移。

# %%
ASSET_CLASSES = list(datasets.keys())
primary_asset = ASSET_CLASSES[0]
primary_data = datasets[primary_asset]
mds = primary_data["mds"]
feature_cols = primary_data["feature_cols"]

df = mds.dataset.to_pandas()
date_col = mds.date_col
split = mds.splits[0]

train_mask = (df[date_col] >= split["train_start"]) & (df[date_col] <= split["train_end"])
val_mask = (df[date_col] >= split["val_start"]) & (df[date_col] <= split["val_end"])

primary_entity_col = mds.entity_cols[0]

X_train = df.loc[train_mask, feature_cols].values
y_train = df.loc[train_mask, mds.label_col].values
X_val = df.loc[val_mask, feature_cols].values
y_val = df.loc[val_mask, mds.label_col].values
dates_val = df.loc[val_mask, date_col].values
symbols_val = df.loc[val_mask, primary_entity_col].values

# 删除标签为 NaN 的行
valid = np.isfinite(y_train)
X_train, y_train = X_train[valid], y_train[valid]
valid = np.isfinite(y_val)
X_val, y_val = X_val[valid], y_val[valid]
dates_val, symbols_val = dates_val[valid], symbols_val[valid]

# 显示文字：主要资产：`{primary_asset}`
print(f"Primary asset: {primary_asset}")
# 显示文字：训练 `{len(X_train):,}` 行，验证 `{len(X_val):,}` 行，`{len(feature_cols)}` 个特征
print(f"Train: {len(X_train):,}, Val: {len(X_val):,}, Features: {len(feature_cols)}")

# %% [markdown]
# <a id="5-single-objective-optimization-baseline"></a>
#
# ## 5. 单目标优化（基准）
#
# 仅以 IC 为目标的常规优化，为多目标分析提供参照。


# %%
def single_objective(trial: optuna.Trial) -> float:
    # 中文说明
    # 仅优化 IC。
    """Optimize for IC only."""
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 50, 200),
        "max_depth": trial.suggest_int("max_depth", 2, 6),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 8, 32),
        "min_child_samples": trial.suggest_int("min_child_samples", 10, 50),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 1.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 1.0, log=True),
        "random_state": SEED,
        "verbose": -1,
        "n_jobs": -1,
    }
    model = lgb.LGBMRegressor(**params)
    model.fit(X_train, y_train)
    return cross_sectional_ic_mean(y_val, model.predict(X_val), dates_val, symbols_val)


single_study = optuna.create_study(direction="maximize", sampler=TPESampler(seed=SEED))
single_study.optimize(single_objective, n_trials=N_TRIALS, show_progress_bar=True)

# 计算最优单目标配置的换手率
best_single_params = {**single_study.best_params, "random_state": SEED, "verbose": -1}
best_single_model = lgb.LGBMRegressor(**best_single_params)
best_single_model.fit(X_train, y_train)
best_single_pred = best_single_model.predict(X_val)
best_single_turnover = compute_turnover(best_single_pred)

# 显示文字：最佳 IC：`{single_study.best_value:.4f}`，该 IC 对应的换手率：`{best_single_turnover:.4f}`
print(f"Best IC: {single_study.best_value:.4f}, Turnover at best IC: {best_single_turnover:.4f}")

# %% [markdown]
# <a id="6-multi-objective-optimization-with-nsga-ii"></a>
#
# ## 6. 使用 NSGA-II 进行多目标优化
#
# NSGA-II 寻找帕累托前沿，即非支配解的集合。在这一前沿，若改善一个目标，就必然牺牲另一个。


# %%
def multi_objective(trial: optuna.Trial) -> tuple[float, float]:
    # 中文说明
    # 同时优化 IC（最大化）与换手率（最小化）。
    """Optimize for IC (maximize) and Turnover (minimize)."""
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 50, 200),
        "max_depth": trial.suggest_int("max_depth", 2, 6),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 8, 32),
        "min_child_samples": trial.suggest_int("min_child_samples", 10, 50),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 1.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 1.0, log=True),
        "random_state": SEED,
        "verbose": -1,
        "n_jobs": -1,
    }
    model = lgb.LGBMRegressor(**params)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_val)
    return cross_sectional_ic_mean(y_val, y_pred, dates_val, symbols_val), compute_turnover(y_pred)


multi_study = optuna.create_study(
    directions=["maximize", "minimize"],
    sampler=NSGAIISampler(seed=SEED),
)
multi_study.optimize(multi_objective, n_trials=N_TRIALS, show_progress_bar=True)

# 显示文字：找到 `{len(multi_study.best_trials)}` 个帕累托最优解
print(f"Found {len(multi_study.best_trials)} Pareto-optimal solutions")

# %% [markdown]
# <a id="7-pareto-frontier-visualization"></a>
#
# ## 7. 绘制帕累托前沿
#
# 前沿上的点是非支配解：不存在另一个解能在两个目标上同时胜过它。

# %%
trials_df = multi_study.trials_dataframe()
trials_df["ic"] = trials_df["values_0"]
trials_df["turnover"] = trials_df["values_1"]

pareto_trials = [t.number for t in multi_study.best_trials]
trials_df["pareto"] = trials_df["number"].isin(pareto_trials)

non_pareto = trials_df[~trials_df["pareto"]]
pareto_df = trials_df[trials_df["pareto"]].sort_values("turnover")

# %%
fig, ax = plt.subplots(figsize=(9, 6))

# 被支配的解
ax.scatter(
    non_pareto["turnover"],
    non_pareto["ic"],
    s=40,
    alpha=0.35,
    color=COLORS["slate"],
    label="Dominated",
    zorder=2,
)

# 帕累托前沿
ax.plot(
    pareto_df["turnover"],
    pareto_df["ic"],
    "o-",
    color=COLORS["amber"],
    markersize=8,
    linewidth=2,
    label="Pareto Frontier",
    zorder=3,
)

# 最优单目标解
# 显示文字：单目标最佳
ax.scatter(
    [best_single_turnover],
    [single_study.best_value],
    s=150,
    marker="*",
    color=COLORS["negative"],
    label="Single-Obj Best",
    zorder=4,
)

# 显示文字：换手率（经归一化的预测绝对变化均值，越低越好）
ax.set_xlabel("Turnover (normalized mean |Δ prediction|, lower is better)")
# 显示文字：验证 IC（Spearman，越高越好）
ax.set_ylabel("Validation IC (Spearman, higher is better)")
# 显示文字：验证 IC 与换手率的关系及帕累托前沿
ax.set_title("Validation IC against turnover, with the Pareto frontier")
ax.legend(loc="lower right")
# 显示文字：验证 IC 对换手率的散点图，每次试验一个点，将非支配点连成前沿，用星形标出最优单目标解。
show_with_alt(
    fig,
    "Scatter of validation IC against turnover, one point per trial, with the "
    "non-dominated points joined into a frontier and the single-objective best marked "
    "by a star.",
)

# %% [markdown]
# **解读**：帕累托前沿量化了 IC 与换手率之间的权衡。位于前沿右下方的配置受到其他配置支配。前沿的曲率表明，从何处开始，IC 的小幅提升就要以换手率的急剧上升为代价。如果单目标最优解（星形标记）为达到其 IC 水平付出了过高的换手代价，它就可能不在前沿上。

# %% [markdown]
# <a id="8-pareto-frontier-analysis"></a>
#
# ## 8. 帕累托前沿分析

# %%
min_turnover_trial = pareto_df.loc[pareto_df["turnover"].idxmin()]
max_ic_trial = pareto_df.loc[pareto_df["ic"].idxmax()]

extremes_df = pl.DataFrame(
    {
        "solution": ["Lowest Turnover", "Highest IC", "Single-Obj (IC-only)"],
        "ic": [
            round(min_turnover_trial["ic"], 4),
            round(max_ic_trial["ic"], 4),
            round(single_study.best_value, 4),
        ],
        "turnover": [
            round(min_turnover_trial["turnover"], 4),
            round(max_ic_trial["turnover"], 4),
            round(best_single_turnover, 4),
        ],
    }
)
extremes_df

# %% [markdown]
# <a id="9-cross-asset-hyperparameter-transfer"></a>
#
# ## 9. 跨资产迁移超参数
#
# 在 ETF 上调好的超参数是否适用于其他资产类别？取 ETF 上得分最高的配置，使用三者共同具备的特征，在加密资产和期货数据上评分。

# %%
best_params = {**single_study.best_params, "random_state": SEED, "verbose": -1}
transfer_results = {}

for asset_class, data in datasets.items():
    asset_mds = data["mds"]
    feature_cols_asset = data["feature_cols"]

    common_features = [f for f in feature_cols_asset if f in feature_cols]
    if len(common_features) < 5:
        # 显示文字：`{asset_class}`：跳过（只有 `{len(common_features)}` 个共同特征）
        print(f"{asset_class}: Skipping (only {len(common_features)} common features)")
        continue

    df_asset = asset_mds.dataset.to_pandas()
    date_col_asset = asset_mds.date_col
    split_asset = asset_mds.splits[0]

    train_m = (df_asset[date_col_asset] >= split_asset["train_start"]) & (
        df_asset[date_col_asset] <= split_asset["train_end"]
    )
    val_m = (df_asset[date_col_asset] >= split_asset["val_start"]) & (
        df_asset[date_col_asset] <= split_asset["val_end"]
    )

    asset_entity_col = asset_mds.entity_cols[0]

    X_train_asset = df_asset.loc[train_m, common_features].values
    y_train_asset = df_asset.loc[train_m, asset_mds.label_col].values
    X_val_asset = df_asset.loc[val_m, common_features].values
    y_val_asset = df_asset.loc[val_m, asset_mds.label_col].values
    dates_val_asset = df_asset.loc[val_m, date_col_asset].values
    symbols_val_asset = df_asset.loc[val_m, asset_entity_col].values

    v = np.isfinite(y_train_asset)
    X_train_asset, y_train_asset = X_train_asset[v], y_train_asset[v]
    v = np.isfinite(y_val_asset)
    X_val_asset, y_val_asset = X_val_asset[v], y_val_asset[v]
    dates_val_asset, symbols_val_asset = dates_val_asset[v], symbols_val_asset[v]

    if len(X_train_asset) < 100:
        # 显示文字：`{asset_class}`：跳过（只有 `{len(X_train_asset)}` 行训练数据）
        print(f"{asset_class}: Skipping (only {len(X_train_asset)} train rows)")
        continue

    model = lgb.LGBMRegressor(**best_params)
    model.fit(X_train_asset, y_train_asset)
    y_pred = model.predict(X_val_asset)

    transfer_results[asset_class] = {
        "ic": cross_sectional_ic_mean(y_val_asset, y_pred, dates_val_asset, symbols_val_asset),
        "turnover": compute_turnover(y_pred),
        "n_features": len(common_features),
    }

# %%
for asset_class in transfer_results:
    r = transfer_results[asset_class]
    # 显示文字：`{asset_class}`：IC=`{r['ic']:.4f}`（`{r['n_features']}` 个共同特征）
    print(f"{asset_class}: IC={r['ic']:.4f} ({r['n_features']} common features)")

# %% [markdown]
# <a id="10-asset-specific-tuning-comparison"></a>
#
# ## 10. 各资产单独调优的对照
#
# 分别为每一种非主要资产单独调参，与从 ETF 迁移来的参数对照。


# %%
# 用工厂函数避免闭包引用循环变量时发生绑定错误
def make_asset_objective(X_tr_, y_tr_, X_va_, y_va_, dates_va_, symbols_va_):
    # 中文说明
    # 创建 Optuna 目标函数，为特定资产调节 LightGBM。
    """Create an Optuna objective function for asset-specific LightGBM tuning."""

    def _objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 200),
            "max_depth": trial.suggest_int("max_depth", 2, 6),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 8, 32),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 50),
            "random_state": SEED,
            "verbose": -1,
        }
        model = lgb.LGBMRegressor(**params)
        model.fit(X_tr_, y_tr_)
        return cross_sectional_ic_mean(y_va_, model.predict(X_va_), dates_va_, symbols_va_)

    return _objective


# %%
# 逐一对非主要资产调参，并与迁移参数比较
asset_specific_results = {
    primary_asset: {"ic": single_study.best_value, "turnover": best_single_turnover}
}

for asset_class, data in datasets.items():
    if asset_class == primary_asset or asset_class not in transfer_results:
        continue

    asset_mds = data["mds"]
    common_features = [f for f in data["feature_cols"] if f in feature_cols]
    df_asset = asset_mds.dataset.to_pandas()
    date_col_asset = asset_mds.date_col
    split_asset = asset_mds.splits[0]

    train_m = (df_asset[date_col_asset] >= split_asset["train_start"]) & (
        df_asset[date_col_asset] <= split_asset["train_end"]
    )
    val_m = (df_asset[date_col_asset] >= split_asset["val_start"]) & (
        df_asset[date_col_asset] <= split_asset["val_end"]
    )
    asset_entity_col = asset_mds.entity_cols[0]

    X_tr = df_asset.loc[train_m, common_features].values
    y_tr = df_asset.loc[train_m, asset_mds.label_col].values
    X_va = df_asset.loc[val_m, common_features].values
    y_va = df_asset.loc[val_m, asset_mds.label_col].values
    dates_va = df_asset.loc[val_m, date_col_asset].values
    symbols_va = df_asset.loc[val_m, asset_entity_col].values
    v = np.isfinite(y_tr)
    X_tr, y_tr = X_tr[v], y_tr[v]
    v = np.isfinite(y_va)
    X_va, y_va = X_va[v], y_va[v]
    dates_va, symbols_va = dates_va[v], symbols_va[v]

    # 显示文字：正在为 `{asset_class}` 调参……
    print(f"Tuning for {asset_class}...")
    asset_study = optuna.create_study(direction="maximize", sampler=TPESampler(seed=SEED))
    asset_study.optimize(
        make_asset_objective(X_tr, y_tr, X_va, y_va, dates_va, symbols_va),
        n_trials=N_TRIALS // 2,
        show_progress_bar=True,
    )
    best_asset_params = {**asset_study.best_params, "random_state": SEED, "verbose": -1}
    best_model = lgb.LGBMRegressor(**best_asset_params)
    best_model.fit(X_tr, y_tr)
    asset_specific_results[asset_class] = {
        "ic": asset_study.best_value,
        "turnover": compute_turnover(best_model.predict(X_va)),
    }
    # 显示文字：该资产单独调优的 IC：`{asset_study.best_value:.4f}`
    print(f"  Asset-specific IC: {asset_study.best_value:.4f}")

# %% [markdown]
# <a id="11-transfer-analysis-summary"></a>
#
# ## 11. 迁移分析汇总

# %%
transfer_rows = []
for asset_class in ASSET_CLASSES:
    if asset_class not in transfer_results or asset_class not in asset_specific_results:
        continue
    t_ic = transfer_results[asset_class]["ic"]
    s_ic = asset_specific_results[asset_class]["ic"]
    eff = t_ic / s_ic * 100 if s_ic != 0 else 0.0
    transfer_rows.append(
        {
            "symbol": asset_class,
            "transfer_ic": round(t_ic, 4),
            "specific_ic": round(s_ic, 4),
            "difference": round(s_ic - t_ic, 4),
            "transfer_efficiency_pct": round(eff, 1),
        }
    )

transfer_summary = pl.DataFrame(transfer_rows)
transfer_summary

# %% [markdown]
# **解读**：上表量化迁移差距。读表有两点需要留意。ETF 那一行必然相等：把 ETF 上调好的配置应用回 ETF，按定义就是该资产单独调优的情形，效率自然是百分之百，没有额外信息。其次，“效率”是两个很小的数的比值，会放大分母的任何变化；迁移 IC 越过零时比值就变号，这首先反映比值本身的性质，不能直接归因于配置。
#
# 有实际比较意义的行说明，在一个资产类别上调优的配置，并不会将原来的验证 IC 原封不动带到另一类资产上。不同类别的特征分布和信噪比有差异，调好的超参数适应的是原资产的环境。迁移究竟从什么时候起得不偿失，取决于各交易团队的计算预算，无法由本表决定。

# %% [markdown]
# <a id="12-transfer-visualization"></a>
#
# ## 12. 迁移结果可视化

# %%
if len(transfer_rows) < 2:
    # 显示文字：**未绘制迁移图**：至少需要两个资产类别既完成迁移评估、又完成自身搜索；本次满足条件的不到两个。加载表列出可用案例，上面两节的跳过消息说明哪些案例因共同特征过少或训练行数不足而被排除。
    display(
        Markdown(
            "**No transfer chart**: it needs at least two asset classes that finished "
            "both the transfer evaluation and their own search, and this run produced "
            "fewer than two. The load table says which case studies were available, and "
            "the skip lines in the two sections above say which of those were dropped "
            "for too few shared features or too few training rows."
        )
    )
else:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    asset_names = [r["symbol"] for r in transfer_rows]
    transfer_ics = [r["transfer_ic"] for r in transfer_rows]
    specific_ics = [r["specific_ic"] for r in transfer_rows]
    efficiencies = [r["transfer_efficiency_pct"] for r in transfer_rows]

    x = np.arange(len(asset_names))
    width = 0.35

    # 左图：IC 比较
    ax1 = axes[0]
    # 显示文字：ETF 参数（迁移）
    ax1.bar(
        x - width / 2, transfer_ics, width, label="ETF Params (Transfer)", color=COLORS["slate"]
    )
    ax1.bar(x + width / 2, specific_ics, width, label="Asset-Specific", color=COLORS["amber"])
    ax1.set_xticks(x)
    ax1.set_xticklabels(asset_names, rotation=15, ha="right")
    # 显示文字：验证 IC（Spearman）
    ax1.set_ylabel("Validation IC (Spearman)")
    # 显示文字：使用迁移参数和各资产单独调优参数的验证 IC
    ax1.set_title("Validation IC with transferred and asset-specific parameters")
    ax1.legend(fontsize=9)

    # 右图：迁移效率
    ax2 = axes[1]
    ax2.bar(x, efficiencies, color=COLORS["positive"])
    ax2.axhline(100, linestyle="--", color="gray", linewidth=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(asset_names, rotation=15, ha="right")
    # 显示文字：迁移 IC 占各资产单独调优 IC 的百分比
    ax2.set_ylabel("Transfer IC as % of asset-specific IC")
    # 显示文字：迁移 IC 与各资产单独调优 IC 之比
    ax2.set_title("Transferred IC as a share of the asset-specific IC")

    # 显示文字：两幅子图共用资产类别横轴。左图比较验证 IC，每类资产有一对柱，一根采用 ETF 调优参数，另一根采用本资产调优参数。右图以前者占后者的百分比作图，虚线为百分之百，ETF 柱按定义就在该线上。
    show_with_alt(
        fig,
        "Two panels sharing an asset-class axis. Left: paired bars of validation IC, one "
        "for the ETF-tuned parameters and one for parameters tuned on that asset class. "
        "Right: the first as a percentage of the second, against a dashed line at one "
        "hundred percent, where the ETF bar sits by construction.",
    )

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **多目标 HPO 揭示了单目标优化掩盖的权衡。** 单目标优化只给出一个“最佳”解，掩盖了 IC 与换手率之间的权衡。NSGA-II 展示帕累托前沿，使实践者可以根据自己能承受的交易成本选择配置。
#
# 2. **本例中的跨资产迁移效果不稳健。** 将在 ETF 上调好的超参数用于 CME 期货时，验证 IC 降至接近零且略为负值，而专门针对期货调优所得的 IC 明显为正（见迁移表）。加密资产被直接排除，因为 ETF 和加密资产采用不同的特征工程流程，只有 3 个共同特征。这与“一次调参、处处部署”的结论相反：当不同资产类别的特征分布有差异时，必须针对各资产类别分别调优。
#
# 3. **IC 边际提升所需的换手代价越来越高。** 帕累托前沿的曲率表明，要取得最后几个基点的 IC 提升，换手率必须以不成比例的幅度上升，因此扣除交易成本后，这部分提升无利可图。
#
# 4. **调优强度越大，过拟合风险越高。** 增加试验次数和优化目标数量会提高验证集过拟合的风险。前向滚动 HPO（见 `04_optuna_tuning`）通过在按时间划分的样本外折上进行评估来缓解这一风险。
#
# **接下来**：`04_optuna_tuning` 给出了采用前向滚动 HPO 的完整单目标优化流程，`07_hpo_comparison` 比较了网格搜索与 Optuna 的效率。
