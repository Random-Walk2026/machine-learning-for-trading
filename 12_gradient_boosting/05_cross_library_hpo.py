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
# <a id="cross-library-hpo-xgboost-vs-lightgbm-vs-catboost"></a>
#
# # 跨库超参数优化：XGBoost、LightGBM 与 CatBoost
#
# **Docker 镜像**：`ml4t-gpu`
#
# **第 12 章 §12.4**：用 Optuna 进行高级超参数调优
#
# > **推荐使用 GPU**：本篇用 PyTorch/CUDA 训练模型。CPU 也能运行，但训练可能很慢。以下命令可启用 GPU 加速：
# > ```bash
# > docker compose run --rm ml4t-gpu python 12_gradient_boosting/05_cross_library_hpo.py
# > ```
#
# <a id="purpose"></a>
#
# ## 目的
# 在 Chen、Pelger 和 Zhu（2020）的公司特征数据上，用 Optuna 为 XGBoost、LightGBM 和 CatBoost 搜索超参数。每个库的研究都将**损失函数类型纳入超参数**，让搜索决定使用 MSE 还是 MAE，而不预先固定。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
# - 按统一流程使用 Optuna 调节 XGBoost、LightGBM 与 CatBoost。
# - 将损失函数作为正式的超参数。
# - 根据最优配置重建模型，比较最佳验证和测试 IC。
# - 诊断哪些超参数能改善高噪声金融目标的预测。
#
# **前置条件**：需要公司特征数据集及 `data/__init__.py` 中的相应加载器。
#
# <a id="key-concepts"></a>
#
# ## 核心概念
# - 为各库配置 TPE 开始前的预热试验数。
# - 用 MedianPruner 提前终止希望较小的试验。
# - 使用 SQLite 持久化记录便于复现。
# - 将损失函数视为分类超参数。
# - 分析超参数重要性，包括 loss_type。
#
# <a id="cross-references"></a>
#
# ## 交叉参考
# - **§12.4**：GBM 的调参策略与剪枝。
# - **第 20 章**：本篇结果供跨模型综合比较使用。
# - **相关笔记本**：`04_optuna_tuning` 是 ETF 案例，`07_hpo_comparison` 比较网格搜索与 Optuna。

# %% [markdown]
# <a id="1-setup"></a>
#
# ## 1. 环境设置

# %%
# 中文说明
# 跨库超参数优化：在金融数据上用 Optuna 调节 XGBoost、LightGBM 和 CatBoost。
"""Cross-Library HPO: tune XGBoost, LightGBM, and CatBoost with Optuna on financial data."""

# 先导入 torch，再导入 ml4t.diagnostic；后者会间接通过 dlopen 加载较旧的系统 libcudart.so.12。先导入 torch 可让其自带的 CUDA 运行时优先参与符号解析。
import warnings

import catboost as cb
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import optuna
import polars as pl
import torch  # noqa: F401
import xgboost as xgb
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler

from data import load_firm_characteristics
from utils.modeling import cross_sectional_ic_mean
from utils.paths import get_output_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_with_alt

# 使用数组和 eval_set 拟合时，LightGBM 会记录自动生成的特征名，之后用无列名数组预测，sklearn 会因缺少可比名称而每次警告。只过滤这一条消息，不屏蔽整个警告类别；拟合和预测均不受影响。
warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names",
    category=UserWarning,
    module="sklearn.utils.validation",
)
optuna.logging.set_verbosity(optuna.logging.WARNING)

# %% tags=["parameters"]
N_TRIALS = 50
N_WARMUP_TRIALS = 5
EARLY_STOPPING_ROUNDS = 50
# 0 = all libraries, 1-3 = first N only
N_LIBRARIES = 0
SEED = 42


# %%
set_global_seeds(SEED)
# %%
OUTPUT_DIR = get_output_dir(12, "us_firm_characteristics")
CATBOOST_LOG_DIR = OUTPUT_DIR / "catboost_info"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# <a id="device-detection"></a>
#
# ### 检测设备
#
# XGBoost 和 CatBoost 支持 GPU 加速。启动时检测是否可用，不将 `device="cuda"` 写死。

# %%
GPU_AVAILABLE = torch.cuda.is_available()

XGB_DEVICE = "cuda" if GPU_AVAILABLE else "cpu"
CB_TASK_TYPE = "GPU" if GPU_AVAILABLE else "CPU"
# 在 GPU 上，CatBoost 每五轮评估一次 MAE；这个指标不能在设备上计算。显式声明周期可维持原行为，并避免每次拟合都向 stderr 提示。
CB_METRIC_PERIOD = 5 if GPU_AVAILABLE else 1
# 显示文字：GPU 是否可用：`{GPU_AVAILABLE}`（XGB：`{XGB_DEVICE}`，CatBoost：`{CB_TASK_TYPE}`）
print(f"GPU available: {GPU_AVAILABLE} (XGB: {XGB_DEVICE}, CatBoost: {CB_TASK_TYPE})")

# %% [markdown]
# > **可复现性。** 此处用 GPU 加快搜索。GPU 训练不能保证逐位复现：固定随机种子能固定模型的随机选择，却无法固定并行硬件累加浮点值的次序。因此重跑时选出的配置和 IC 总体稳定，不会精确一致到最后一位小数。如果必须完全复现，可在 CPU 上使用确定性设置。`02_gbm_comparison` 测量了 GPU 与 CPU 的预测差异，也完整给出了确定性 CPU 配置。

# %% [markdown]
# <a id="2-load-academic-dataset"></a>
#
# ## 2. 加载学术数据集

# %%
train_df = load_firm_characteristics(split="train")
valid_df = load_firm_characteristics(split="valid")
test_df = load_firm_characteristics(split="test")

# 显示文字：训练：`{len(train_df):,}`（1967–1989），验证：`{len(valid_df):,}`（1990–1999），测试：`{len(test_df):,}`（2000–2016）
print(
    f"Train: {len(train_df):,} (1967-1989), Valid: {len(valid_df):,} (1990-1999), Test: {len(test_df):,} (2000-2016)"
)

# %%
feature_cols = [c for c in train_df.columns if c not in ["timestamp", "ret", "split"]]

X_train = train_df.select(feature_cols).to_numpy()
y_train = train_df["ret"].to_numpy()
X_valid = valid_df.select(feature_cols).to_numpy()
y_valid = valid_df["ret"].to_numpy()
X_test = test_df.select(feature_cols).to_numpy()
y_test = test_df["ret"].to_numpy()

# 使用各观测日期对应的时间戳计算横截面 IC。该数据集中的公司 ID 已匿名化，因此为每一行生成一个实体 ID，使横截面数据能够一对一（1:1）连接。
dates_valid = valid_df["timestamp"].to_numpy()
entities_valid = np.arange(len(y_valid))
dates_test = test_df["timestamp"].to_numpy()
entities_test = np.arange(len(y_test))

# 显示文字：特征数：`{len(feature_cols)}`，各子集形状：`{X_train.shape}` / `{X_valid.shape}` / `{X_test.shape}`
print(f"Features: {len(feature_cols)}, Shapes: {X_train.shape} / {X_valid.shape} / {X_test.shape}")


# %% [markdown]
# <a id="3-study-configuration"></a>
#
# ## 3. 配置优化研究
#
# SQLite 存储可将研究持久化。使用数据库后端也可以在生产环境中支持多个工作进程。真正并行运行时可使用 PostgreSQL/MySQL，使用单个工作进程进行可复现的运行时可使用 SQLite。
#
# 持久化有一个需要留意的问题。启用 `load_if_exists=True` 后，使用已有数据库重新运行笔记本，会向原有研究*追加*新试验，而不会从头开始。这样，每次执行都会增加累计试验数，迄今找到的最佳配置的得分也可能逐步提高。为保证结果可复现，我们在运行开始时删除已有数据库。这样，每次从头执行时，每个库都恰好运行 `N_TRIALS` 次试验，搜索使用预设的随机种子。

# %%
STORAGE_PATH = f"sqlite:///{OUTPUT_DIR / 'hpo_studies.db'}"

# 重置已持久化的研究，使每次完整运行都从头复现（见上文）。
_db_file = OUTPUT_DIR / "hpo_studies.db"
if _db_file.exists():
    _db_file.unlink()


def create_study(study_name: str, direction: str = "maximize") -> optuna.Study:
    # 中文说明
    # 创建或载入使用 TPE 采样器和剪枝的 Optuna 研究。
    """Create or load an Optuna study with TPE sampler and pruning."""
    return optuna.create_study(
        study_name=study_name,
        storage=STORAGE_PATH,
        load_if_exists=True,
        direction=direction,
        sampler=TPESampler(seed=SEED, n_startup_trials=N_WARMUP_TRIALS),
        pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=10),
    )


all_results = []

# %% [markdown]
# <a id="4-objective-functions-with-loss-as-hyperparameter"></a>
#
# ## 4. 在目标函数中将损失作为超参数
#
# 每个库单独建立一项研究，将 `loss_type`（MSE/MAE）作为分类参数，让损失函数由调优决定。


# %%
def make_xgboost_objective():
    # 中文说明
    # 为 XGBoost 创建将损失类型作为超参数的目标函数。
    """Factory for XGBoost objective with loss as hyperparameter."""

    def objective(trial: optuna.Trial) -> float:
        loss_type = trial.suggest_categorical("loss_type", ["mse", "mae"])
        xgb_obj = "reg:squarederror" if loss_type == "mse" else "reg:absoluteerror"

        params = {
            "objective": xgb_obj,
            "n_estimators": trial.suggest_int("n_estimators", 100, 1000),
            "max_depth": trial.suggest_int("max_depth", 2, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 300),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-5, 100.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-5, 100.0, log=True),
            "tree_method": "hist",
            "device": XGB_DEVICE,
            "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
            "random_state": SEED,
            "verbosity": 0,
        }
        model = xgb.XGBRegressor(**params)
        model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], verbose=False)
        return cross_sectional_ic_mean(y_valid, model.predict(X_valid), dates_valid, entities_valid)

    return objective


# %% [markdown]
# <a id="lightgbm-objective-factory"></a>
#
# ### 创建 LightGBM 目标函数


# %%
def make_lightgbm_objective():
    # 中文说明
    # 为 LightGBM 创建将损失类型作为超参数的目标函数。
    """Factory for LightGBM objective with loss as hyperparameter."""

    def objective(trial: optuna.Trial) -> float:
        loss_type = trial.suggest_categorical("loss_type", ["mse", "mae"])
        lgb_obj = "regression" if loss_type == "mse" else "mae"

        params = {
            "objective": lgb_obj,
            "n_estimators": trial.suggest_int("n_estimators", 100, 1000),
            "max_depth": trial.suggest_int("max_depth", 2, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.3, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 8, 128),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 300),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-5, 100.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-5, 100.0, log=True),
            "random_state": SEED,
            "verbose": -1,
        }
        model = lgb.LGBMRegressor(**params)
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_valid, y_valid)],
            callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
        )
        return cross_sectional_ic_mean(y_valid, model.predict(X_valid), dates_valid, entities_valid)

    return objective


# %% [markdown]
# <a id="catboost-objective-factory"></a>
#
# ### 创建 CatBoost 目标函数


# %%
def make_catboost_objective():
    # 中文说明
    # 为 CatBoost 创建将损失类型作为超参数的目标函数。
    """Factory for CatBoost objective with loss as hyperparameter."""

    def objective(trial: optuna.Trial) -> float:
        loss_type = trial.suggest_categorical("loss_type", ["mse", "mae"])
        cb_loss = "RMSE" if loss_type == "mse" else "MAE"

        params = {
            "loss_function": cb_loss,
            "iterations": trial.suggest_int("iterations", 100, 1000),
            "depth": trial.suggest_int("depth", 2, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.3, log=True),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1e-5, 100.0, log=True),
            "random_strength": trial.suggest_float("random_strength", 0.0, 10.0),
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 1.0),
            "task_type": CB_TASK_TYPE,
            "metric_period": CB_METRIC_PERIOD,
            "random_seed": SEED,
            "verbose": False,
            "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
            "train_dir": str(CATBOOST_LOG_DIR),
        }
        model = cb.CatBoostRegressor(**params)
        model.fit(X_train, y_train, eval_set=(X_valid, y_valid), verbose=False)
        return cross_sectional_ic_mean(y_valid, model.predict(X_valid), dates_valid, entities_valid)

    return objective


# %% [markdown]
# <a id="5-model-building-helper"></a>
#
# ## 5. 模型构建辅助函数
#
# 使用共享函数根据 Optuna 试验参数重建并评估模型，优化一节和逐损失分析一节便无需重复约 80 行模型构建代码。


# %%
def build_model(lib_code, params):
    # 中文说明
    # 根据 Optuna 参数和选定库构建模型实例。
    """Build model instance from Optuna params and selected library."""
    loss_type = params.get("loss_type", "mse")
    eval_params = {k: v for k, v in params.items() if k not in ["loss_type"]}

    if lib_code == "xgb":
        xgb_obj = "reg:squarederror" if loss_type == "mse" else "reg:absoluteerror"
        return xgb.XGBRegressor(
            **eval_params,
            objective=xgb_obj,
            tree_method="hist",
            device=XGB_DEVICE,
            early_stopping_rounds=EARLY_STOPPING_ROUNDS,
            random_state=SEED,
            verbosity=0,
        )

    if lib_code == "lgb":
        lgb_obj = "regression" if loss_type == "mse" else "mae"
        return lgb.LGBMRegressor(
            **eval_params,
            objective=lgb_obj,
            random_state=SEED,
            verbose=-1,
        )

    cb_loss = "RMSE" if loss_type == "mse" else "MAE"
    return cb.CatBoostRegressor(
        **eval_params,
        loss_function=cb_loss,
        task_type=CB_TASK_TYPE,
        metric_period=CB_METRIC_PERIOD,
        early_stopping_rounds=EARLY_STOPPING_ROUNDS,
        random_seed=SEED,
        verbose=False,
        train_dir=str(CATBOOST_LOG_DIR),
    )


# %% [markdown]
# <a id="evaluate-best-config-model"></a>
#
# ### 评估最佳配置的模型


# %%
def build_and_evaluate(
    lib_code,
    params,
    X_tr,
    y_tr,
    X_va,
    y_va,
    X_te,
    y_te,
    dates_va,
    entities_va,
    dates_te,
    entities_te,
):
    # 中文说明
    # 用 Optuna 搜索得到的参数拟合模型，返回 (model, valid_ic, test_ic)。
    """Fit model from Optuna params and return (model, valid_ic, test_ic)."""
    model = build_model(lib_code, params)
    if lib_code == "xgb":
        model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    elif lib_code == "lgb":
        model.fit(
            X_tr,
            y_tr,
            eval_set=[(X_va, y_va)],
            callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
        )
    else:
        model.fit(X_tr, y_tr, eval_set=(X_va, y_va), verbose=False)

    valid_ic = cross_sectional_ic_mean(y_va, model.predict(X_va), dates_va, entities_va)
    test_ic = cross_sectional_ic_mean(y_te, model.predict(X_te), dates_te, entities_te)
    return model, valid_ic, test_ic


# %% [markdown]
# <a id="6-run-optimization"></a>
#
# ## 6. 运行优化

# %%
LIBRARY_CONFIGS = [
    ("XGBoost", "academic_xgboost", make_xgboost_objective(), "xgb"),
    ("LightGBM", "academic_lightgbm", make_lightgbm_objective(), "lgb"),
    ("CatBoost", "academic_catboost", make_catboost_objective(), "cb"),
]
if N_LIBRARIES > 0:
    LIBRARY_CONFIGS = LIBRARY_CONFIGS[:N_LIBRARIES]

for lib_name, study_name, objective, lib_code in LIBRARY_CONFIGS:
    # 显示文字：正在优化 `{lib_name}`（`{N_TRIALS}` 次试验）……
    print(f"\nOptimizing {lib_name} ({N_TRIALS} trials)...")

    study = create_study(study_name)
    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=True)

    _, valid_ic, test_ic = build_and_evaluate(
        lib_code,
        study.best_params,
        X_train,
        y_train,
        X_valid,
        y_valid,
        X_test,
        y_test,
        dates_valid,
        entities_valid,
        dates_test,
        entities_test,
    )

    loss_type = study.best_params["loss_type"]
    # 显示文字：最佳配置：验证 IC=`{valid_ic:.4f}`，测试 IC=`{test_ic:.4f}`，损失=`{loss_type.upper()}`
    print(f"  Best: Valid IC={valid_ic:.4f}, Test IC={test_ic:.4f}, Loss={loss_type.upper()}")

    all_results.append(
        {
            "model": lib_name,
            "library": lib_code.upper(),
            "loss_type": loss_type.upper(),
            "valid_ic": round(valid_ic, 4),
            "test_ic": round(test_ic, 4),
            "n_trials": len(study.trials),
        }
    )

# %% [markdown]
# <a id="7-per-loss-analysis"></a>
#
# ## 7. 逐损失分析
#
# 分别取每个库在 MSE 和 MAE 下评分最高的配置，评估选择损失函数是否重要。

# %%
detailed_results = []

for lib_name, study_name, _, lib_code in LIBRARY_CONFIGS:
    study = optuna.load_study(study_name=study_name, storage=STORAGE_PATH)

    loss_results = {"mse": None, "mae": None}
    for trial in study.trials:
        if trial.state == optuna.trial.TrialState.COMPLETE:
            lt = trial.params["loss_type"]
            if loss_results[lt] is None or trial.value > loss_results[lt]["valid_ic"]:
                loss_results[lt] = {"valid_ic": trial.value, "params": trial.params}

    for lt, info in loss_results.items():
        if info is None:
            continue

        _, valid_ic, test_ic = build_and_evaluate(
            lib_code,
            info["params"],
            X_train,
            y_train,
            X_valid,
            y_valid,
            X_test,
            y_test,
            dates_valid,
            entities_valid,
            dates_test,
            entities_test,
        )
        detailed_results.append(
            {
                "model": f"{lib_name}_{lt.upper()}",
                "library": lib_code.upper(),
                "loss_type": lt.upper(),
                "valid_ic": round(valid_ic, 4),
                "test_ic": round(test_ic, 4),
            }
        )

# %% [markdown]
# <a id="8-results-summary"></a>
#
# ## 8. 结果汇总

# %%
results_df = pl.DataFrame(all_results).sort("test_ic", descending=True)
results_df.select(["model", "loss_type", "valid_ic", "test_ic", "n_trials"])

# %%
results_df.write_csv(OUTPUT_DIR / "hpo_gbm_results.csv")

# %%
detailed_df = pl.DataFrame(detailed_results).sort("test_ic", descending=True)
detailed_df.select(["model", "loss_type", "valid_ic", "test_ic"])

# %%
detailed_df.write_csv(OUTPUT_DIR / "hpo_gbm_detailed.csv")

# %% [markdown]
# <a id="9-mse-vs-mae-comparison"></a>
#
# ## 9. MSE 与 MAE 比较

# %%
loss_comparison = []
for lib in detailed_df["library"].unique(maintain_order=True).to_list():
    lib_mse = detailed_df.filter((pl.col("library") == lib) & (pl.col("loss_type") == "MSE"))
    lib_mae = detailed_df.filter((pl.col("library") == lib) & (pl.col("loss_type") == "MAE"))
    if len(lib_mse) > 0 and len(lib_mae) > 0:
        mse_ic = lib_mse["test_ic"][0]
        mae_ic = lib_mae["test_ic"][0]
        loss_comparison.append(
            {
                "library": lib,
                "mse_test_ic": mse_ic,
                "mae_test_ic": mae_ic,
                "difference": round(mae_ic - mse_ic, 4),
                "loss_choice": "MAE" if mae_ic > mse_ic else "MSE",
            }
        )

loss_comparison_df = pl.DataFrame(
    loss_comparison,
    schema={
        "library": pl.Utf8,
        "mse_test_ic": pl.Float64,
        "mae_test_ic": pl.Float64,
        "difference": pl.Float64,
        "loss_choice": pl.Utf8,
    },
)
loss_comparison_df

# %% [markdown]
# 只有两种损失下都至少完成一次试验的库才会在下方展示。搜索次数少时不一定满足这一条件，采样器可能把全部预算给同一种损失。每根柱取搜索在*给定该损失*时找到的最高分配置，再用 2000–2016 年留出窗口计分。因此两根柱不仅损失函数不同，深度、学习率、正则化也各异；采样器分给两类损失的预算也不相等，下方的损失分布会给出差距。两柱之差回答的是各损失下搜索实际走到了什么水平，这正是实践问题；它并非在其余参数严格配平时隔离出的损失函数效应。

# %%
if loss_comparison_df.is_empty():
    # 显示文字：本次运行没有任何库在两种损失下都完成试验，因此画不出 MSE 对 MAE 的柱对。比较至少需要两种损失各有一个配置。
    print(
        "No library completed a trial under both losses in this run, so there is no\n"
        "MSE-against-MAE pair to draw. The comparison needs one configuration of each."
    )
else:
    libs = loss_comparison_df["library"].to_list()
    mse_ics = loss_comparison_df["mse_test_ic"].to_list()
    mae_ics = loss_comparison_df["mae_test_ic"].to_list()

    x = np.arange(len(libs))
    width = 0.38

    fig, ax = plt.subplots(figsize=(8, 5))
    # 显示文字：MSE 损失
    bars_mse = ax.bar(x - width / 2, mse_ics, width, label="MSE loss", color=COLORS["slate"])
    # 显示文字：MAE 损失
    bars_mae = ax.bar(x + width / 2, mae_ics, width, label="MAE loss", color=COLORS["amber"])
    for bars in (bars_mse, bars_mae):
        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.0007,
                f"{bar.get_height():.4f}",
                ha="center",
                fontsize=9,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(libs)
    ax.set_xlabel("Library")
    # 显示文字：留出测试 IC（2000–2016 年）
    ax.set_ylabel("Held-out test IC (2000-2016)")
    ax.legend()
    # 显示文字：各库在 MSE 和 MAE 下最佳配置的留出 IC
    ax.set_title("Held-out IC of each library's best MSE and MAE configuration")
    # 显示文字：分组柱状图展示留出测试信息系数，每个库一对柱，分别为其最佳 MSE 配置和最佳 MAE 配置。
    show_with_alt(
        fig,
        "Grouped bars of held-out test information coefficient, one pair per library, "
        "comparing its best MSE configuration against its best MAE configuration.",
    )

    # 库的数量与平均差距都是运行结果，应在这里报告；若先写入标题，读者还得对照图表核实。
    n_mae = int((loss_comparison_df["loss_choice"] == "MAE").sum())
    mean_gain = float(loss_comparison_df["difference"].mean())
    # 显示文字：在 `{loss_comparison_df.height}` 个库中有 `{n_mae}` 个的 MAE 在留出窗口上取得更高 IC，平均差为 `{mean_gain:+.4f}`。
    print(
        f"MAE scores higher on the held-out window for {n_mae} of "
        f"{loss_comparison_df.height} libraries, by {mean_gain:+.4f} IC on average."
    )

# %% [markdown]
# **如何读图。** 同一库两根柱的差距，体现了凭先验固定损失函数、而不让搜索选择所可能付出的代价。对异常值而言，MAE 比 MSE 更稳健，因此可预期损失选择对厚尾目标有影响。但预期不能代替测量，差距的符号应以实际运行为准。只有把损失列为超参数，才有机会回答这个问题。

# %% [markdown]
# <a id="10-hyperparameter-importance"></a>
#
# ## 10. 超参数重要性

# %%
importance_records = []

for lib_name, study_name, _, _ in LIBRARY_CONFIGS:
    try:
        study = optuna.load_study(study_name=study_name, storage=STORAGE_PATH)
        if len(study.trials) > 1:
            importance = optuna.importance.get_param_importances(study)
            for param, imp in list(importance.items())[:6]:
                importance_records.append(
                    {"model": lib_name, "param": param, "importance": round(imp, 4)}
                )
    except Exception as e:
        # 显示文字：未能分析 `{study_name}`：`{e}`
        print(f"Could not analyze {study_name}: {e}")

importance_df = pl.DataFrame(importance_records)
importance_df

# %% [markdown]
# 逐库按 fANOVA 重要性排序后，损失类型在每幅子图中都居于或接近榜首；MSE/MAE 这一分类开关所解释的验证 IC 方差超过任何一个连续超参数。

# %%
lib_order = [ln for ln, *_ in LIBRARY_CONFIGS]
fig, axes = plt.subplots(1, len(lib_order), figsize=(4.5 * len(lib_order), 5), sharex=False)
if len(lib_order) == 1:
    axes = [axes]

for ax, lib_name in zip(axes, lib_order, strict=False):
    sub = importance_df.filter(pl.col("model") == lib_name).sort("importance")
    params = sub["param"].to_list()
    imps = sub["importance"].to_list()
    bar_colors = [COLORS["amber"] if p == "loss_type" else COLORS["slate"] for p in params]
    ax.barh(params, imps, color=bar_colors)
    for i, imp in enumerate(imps):
        ax.text(imp + 0.01, i, f"{imp:.2f}", va="center", fontsize=8)
    ax.set_xlim(0, 1.05)
    # 显示文字：fANOVA 重要性
    ax.set_xlabel("fANOVA importance")
    ax.set_title(lib_name)

# 显示文字：各超参数的 fANOVA 重要性，每个库一幅子图
fig.suptitle("fANOVA importance by hyperparameter, one panel per library", fontsize=13)
# 显示文字：每个库各有一幅水平柱状图，按 fANOVA 重要性对各超参数排序，用金色标出损失类型这一柱。
show_with_alt(
    fig,
    "One horizontal bar panel per library, ranking its hyperparameters by fANOVA "
    "importance, with the loss-type bar picked out in gold.",
)

# %%
importance_df.write_csv(OUTPUT_DIR / "hpo_gbm_importance.csv")

# %% [markdown]
# <a id="11-optimization-history"></a>
#
# ## 11. 优化历史

# %%
history = {}
best_trials = {}
for lib_name, study_name, _, _ in LIBRARY_CONFIGS:
    study = optuna.load_study(study_name=study_name, storage=STORAGE_PATH)
    best_num = study.best_trial.number
    total = len(study.trials)
    best_trials[lib_name] = best_num

    loss_counts = {"mse": 0, "mae": 0}
    values = []
    for trial in study.trials:
        if trial.state == optuna.trial.TrialState.COMPLETE:
            loss_counts[trial.params["loss_type"]] += 1
        values.append(trial.value if trial.value is not None else np.nan)
    history[lib_name] = np.array(values, dtype=float)

    # 显示文字：`{lib_name}`：第 `{best_num}`/`{total}` 次试验取得最佳，损失=`{study.best_params['loss_type'].upper()}`；试验分布为 MSE=`{loss_counts['mse']}`、MAE=`{loss_counts['mae']}`。
    print(
        f"{lib_name}: best at trial #{best_num}/{total}, "
        f"loss={study.best_params['loss_type'].upper()}, "
        f"distribution: MSE={loss_counts['mse']}, MAE={loss_counts['mae']}"
    )

# %% [markdown]
# 以试验编号为横轴跟踪截至当时的最高验证 IC，可以看出 TPE 在哪些阶段带来改进、哪些阶段停滞。

# %%
palette = [COLORS["slate"], COLORS["amber"], COLORS["copper"]]

fig, ax = plt.subplots(figsize=(9, 5))
for (lib_name, values), color in zip(history.items(), palette, strict=False):
    running_best = np.fmax.accumulate(np.nan_to_num(values, nan=-np.inf))
    running_best[running_best == -np.inf] = np.nan
    trials_axis = np.arange(len(values))
    ax.plot(trials_axis, running_best, color=color, linewidth=2, label=lib_name)

# 显示文字：TPE 预热结束
ax.axvline(N_WARMUP_TRIALS, linestyle="--", color="gray", linewidth=0.8, label="End of TPE warm-up")
# 显示文字：试验编号
ax.set_xlabel("Trial number")
# 显示文字：截至当前的最佳验证 IC
ax.set_ylabel("Best validation IC so far")
ax.legend()
# 显示文字：逐次试验的历史最佳验证 IC，并标出 TPE 预热期
ax.set_title("Best validation IC so far, by trial, against the TPE warm-up")
# 显示文字：横轴为试验编号，纵轴是截至当前找到的最佳验证信息系数，每个库一条线；垂直虚线标出 TPE 预热结束。
show_with_alt(
    fig,
    "Best validation information coefficient found so far against trial number, one "
    "line per library, with a dashed vertical line at the end of the TPE warm-up.",
)
earliest_late_best = min(best_trials.values())
_late = sum(1 for t in best_trials.values() if t > N_WARMUP_TRIALS)
# 显示文字：`{len(best_trials)}` 个库中有 `{_late}` 个在 `{N_WARMUP_TRIALS}` 次预热试验后才找到最佳配置；在这些库中，最早也在第 `{earliest_late_best}` 次试验才找到。
print(
    f"{_late} of {len(best_trials)} libraries found their best configuration after the "
    f"{N_WARMUP_TRIALS}-trial warm-up; the earliest any of them found it was trial "
    f"{earliest_late_best}."
)

# %%
best_overall = results_df.row(0, named=True)
# 显示文字：最佳 GBM：`{best_overall['model']}`（`{best_overall['loss_type']}`），IC=`{best_overall['test_ic']:.4f}`
print(
    f"Best GBM: {best_overall['model']} ({best_overall['loss_type']}) IC={best_overall['test_ic']:.4f}"
)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **损失类型是重要的超参数。** 同时将 MSE 和 MAE 纳入搜索空间，Optuna 就能按库选择较优损失。在本例各研究中，损失类型都是重要性最高的单个超参数；面对这些厚尾收益，三个库均以 MAE 获胜。
# 2. **提前停止控制大范围搜索的成本。** 将 `n_estimators` 的上限设为 1000，提前停止耐心值设为 50，由数据选择树数，避免预算花在已经长得过大的模型上。
# 3. **充分调参比更换库更重要。** 将汇总表里三个库的测试 IC 极差，与损失比较中 MSE 改为 MAE 的差距对照；本例后者较大，仔细搜索损失和深度比更换实现带来的收益更多。
# 4. **这些 GBM 结果将用于第 20 章。** 各库、各损失下的 IC 展示了经调优的表格模型基准，第 20 章在此基础上综合比较不同模型。
#
# **接下来**：`04_optuna_tuning` 演示 ETF 案例中的完整 Optuna 流程，包括滚动向前 HPO 和剪枝效果。
