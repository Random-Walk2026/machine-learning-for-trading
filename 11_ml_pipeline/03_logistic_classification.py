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
# <a id="logistic-regression-for-return-direction-prediction"></a>
#
# # 用逻辑回归预测收益方向
#
# **Docker 镜像**：`ml4t`
#
# **目的**：在 ETF 面板上用逻辑回归预测 21 日前瞻收益的
# 涨跌方向，使用与 `02_regularization_paths` 相同的向前滚动验证折。
#
# **学习目标**
#
# - 将连续的收益标签转换为二元分类目标
# - 在向前滚动折上拟合 L2 和 L1 正则化的逻辑回归
# - 使用准确率、AUC-ROC、精确率和召回率评估分类表现
# - 评估概率校准情况，理解它对仓位大小的重要性
# - 根据 L1 逻辑回归的系数比较特征重要性
#
# **书中对应内容**：第 11.3 节“用逻辑回归预测方向”。
#
# **预备知识**
#
# - 第 7 章的 21 日前瞻收益标签，位于 `case_studies/etfs/labels/fwd_ret_21d.parquet`
# - 第 8 章的 ETF 特征，位于 `case_studies/etfs/features/financial.parquet`
# - `case_studies/etfs/config/setup.yaml` 中的向前滚动交叉验证配置
#
# **后续应用**：`04_nested_cv_hpo`（通过嵌套交叉验证调参）、`06_conformal_prediction`
# （不确定性量化），以及第 12 章（用梯度提升解决同一任务）。

# %% [markdown] tags=[]
# <a id="setup"></a>
#
# ## 准备工作

# %% tags=[]
# 中文说明
# 用逻辑回归预测收益方向：预测涨跌并检验概率校准。
"""Logistic Regression for Return Direction Prediction - classify direction and calibration."""

import hashlib
import inspect
from importlib.metadata import version

import joblib
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import sklearn
from IPython.display import Markdown, display
from matplotlib.patches import Patch
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from utils.cv_splits import generate_cv_splits
from utils.modeling import array_sha256, canonical_sha256, file_sha256
from utils.paths import display_path, get_case_study_dir, get_chapter_dir, get_output_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_with_alt

# %% tags=["parameters"]
SEED = 42
MAX_SYMBOLS = 0
RETRAIN = False

# %% tags=[]
RANDOM_SEED = SEED
LABEL_HORIZON_SESSIONS = 21
OUTER_LABEL_BUFFER = "21D"
L2_C_VALUES = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
L1_C_VALUES = [0.001, 0.01, 0.1, 1.0, 10.0]
MODEL_MAX_ITER = 1000
CACHE_SCHEMA_VERSION = 2
set_global_seeds(SEED)

# %% [markdown] tags=[]
# <a id="load-features-and-labels"></a>
#
# ## 载入特征与标签
#
# 沿用 `02_regularization_paths` 的预计算特征（第 8 章）和 21 日前瞻收益标签（第 7 章），唯一区别是将连续收益转换为涨跌方向的二元目标。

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

# %% [markdown] tags=[]
# <a id="create-binary-direction-target"></a>
#
# ### 创建涨跌方向的二元目标
#
# 将连续的 21 日前瞻收益转换为二元标签：收益为正时取 1（涨），否则取 0（跌）。这样，第 02 本笔记本的回归问题就变成了分类问题。

# %% tags=[]
RETURN_COL = "fwd_ret_21d"
TARGET_COL = "direction"
ASSET_COL = "symbol"

df = features_df.join(labels_df, on=["timestamp", ASSET_COL], how="inner").with_columns(
    (pl.col(RETURN_COL) > 0).cast(pl.Int32).alias(TARGET_COL),
)

META_COLS = {"timestamp", ASSET_COL, RETURN_COL, TARGET_COL}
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
# <a id="class-balance"></a>
#
# ### 类别平衡情况
#
# 如果类别明显失衡，就需要采用分层抽样或重新加权。对于分散投资的 ETF，我们预计，在长期牛市中，21 日收益为正的样本会占多数，但类别失衡的程度适中。

# %% tags=[]
up_count = df.filter(pl.col(TARGET_COL) == 1).height
down_count = df.filter(pl.col(TARGET_COL) == 0).height
print(f"Up (1):   {up_count:>8,}  ({up_count / df.height:.1%})")
print(f"Down (0): {down_count:>8,}  ({down_count / df.height:.1%})")

# %% [markdown] tags=[]
# <a id="walk-forward-cross-validation-setup"></a>
#
# ## 设置向前滚动交叉验证
#
# 沿用 `02_regularization_paths` 使用的、从 `setup.yaml` 读取的向前滚动切分：滚动训练和验证窗口，并留出剔除重叠所需的间隔。

# %% tags=[]
splits = sorted(
    generate_cv_splits(
        df,
        case_study_id="etfs",
        label_buffer=OUTER_LABEL_BUFFER,
        date_col="timestamp",
    ),
    key=lambda split: split["val_start"],
)

features_array = df.select(FEATURE_COLS).to_numpy()
target_array = df[TARGET_COL].to_numpy()
return_array = df[RETURN_COL].to_numpy()
dates_np = df["timestamp"].to_numpy()

cv_splits = []
for s in splits:
    tr_start, tr_end = np.datetime64(s["train_start"]), np.datetime64(s["train_end"])
    te_start, te_end = np.datetime64(s["val_start"]), np.datetime64(s["val_end"])
    train_idx = np.where((dates_np >= tr_start) & (dates_np <= tr_end))[0]
    test_idx = np.where((dates_np >= te_start) & (dates_np <= te_end))[0]
    cv_splits.append((train_idx, test_idx))

train_sizes = [len(tr) for tr, _ in cv_splits]
test_sizes = [len(te) for _, te in cv_splits]
if cv_splits:
    # 显示文字：`{len(cv_splits)}` 个向前滚动折；训练集大小 `{min(train_sizes):,}`–`{max(train_sizes):,}`，验证集大小 `{min(test_sizes):,}`–`{max(test_sizes):,}`
    print(
        f"{len(cv_splits)} walk-forward folds - train size "
        f"{min(train_sizes):,}-{max(train_sizes):,}, validation size "
        f"{min(test_sizes):,}-{max(test_sizes):,}"
    )
else:
    # 显示文字：可用的向前滚动折数为 0：所有候选切分都未达到训练集或验证集的大小门槛
    print("0 walk-forward folds - every candidate split failed the train/validation size gate")

# %% [markdown] tags=[]
# <a id="helper-functions"></a>
#
# ## 辅助函数
#
# <a id="solver-selection"></a>
#
# ### 选择求解器
#
# sklearn 的 `LogisticRegression` 提供多种求解器，分别针对不同的惩罚结构优化：
#
# | 求解器 | L1 | L2 | 弹性网络 | 多项分类 | 适用情形 |
# |------------|----|----|------------|-------------|----------------------------------------------|
# | `lbfgs` | 否 | 是 | 否 | 是 | 默认 L2，快速拟牛顿法 |
# | `liblinear` | 是 | 是 | 否 | 否 | 纯 L1 二分类，坐标下降 |
# | `saga` | 是 | 是 | 是 | 是 | 弹性网络，较大的 $n$、`sample_weight` |
#
# 对 L2 使用 `lbfgs`（快速且数值稳定），对纯 L1 二分类使用 `liblinear`，只有需要弹性网络的混合惩罚时才用 `saga`。


# %% tags=[]
def evaluate_classification(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict:
    # 中文说明
    # 分类指标：准确率、精确率、召回率、F1、AUC-ROC 和对数损失。
    """Classification metrics: accuracy, precision, recall, F1, AUC-ROC, log-loss."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        # 如果某一折的所有标签都属同一类，就无法绘制 ROC 曲线，也没有可比较的对数损失参照。NaN 能表明这一点；若填 0.5，却等于声称实际已完成评估、且模型与抛硬币无异。
        "auc_roc": roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else np.nan,
        "log_loss": log_loss(y_true, y_prob) if len(np.unique(y_true)) > 1 else np.nan,
    }


# %% [markdown] tags=[]
# <a id="logistic-estimator"></a>
#
# ### 逻辑回归估计器
#
# 将各惩罚对应的求解器集中放入一个构造函数，使缓存签名和每个验证折都遵守相同的训练约定。


# %% tags=[]
def build_logistic_model(l1_ratio: float, C: float) -> LogisticRegression:
    # 中文说明
    # 根据惩罚类型构造逻辑回归估计器。
    """Construct the penalty-specific logistic estimator."""
    if l1_ratio == 0.0:
        penalty, solver = "l2", "lbfgs"
        model_kwargs = {}
    elif l1_ratio == 1.0:
        penalty, solver = "l1", "liblinear"
        model_kwargs = {}
    else:
        penalty, solver = "elasticnet", "saga"
        model_kwargs = {"l1_ratio": l1_ratio}
    return LogisticRegression(
        penalty=penalty,
        C=C,
        solver=solver,
        max_iter=MODEL_MAX_ITER,
        random_state=RANDOM_SEED,
        **model_kwargs,
    )


# %% [markdown] tags=[]
# <a id="one-walk-forward-fold"></a>
#
# ### 单个向前滚动折
#
# 每一折只从本折训练行学习预处理参数及模型参数。


# %% tags=[]
def fit_logistic_fold(
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    l1_ratio: float,
    C: float,
) -> tuple[dict, np.ndarray, dict, dict]:
    # 中文说明
    # 按时间顺序拟合并评估单个折。
    """Fit and evaluate one chronological fold."""
    X_tr, X_te = features_array[train_idx], features_array[test_idx]
    y_tr, y_te = target_array[train_idx], target_array[test_idx]

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    model = build_logistic_model(l1_ratio, C)
    model.fit(X_tr_s, y_tr)
    y_pred = model.predict(X_te_s)
    y_prob = model.predict_proba(X_te_s)[:, 1]
    metrics = evaluate_classification(y_te, y_pred, y_prob)
    prediction = {
        "y_true": y_te,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "returns": return_array[test_idx],
    }
    return metrics, model.coef_.ravel().copy(), prediction, {"model": model, "scaler": scaler}


# %% [markdown] tags=[]
# <a id="walk-forward-logistic-cv"></a>
#
# ### 逻辑回归的向前滚动交叉验证
#
# 外层封装收集各折的指标、预测、系数和拟合状态。


# %% tags=[]
def cross_validate_logistic(
    l1_ratio: float = 0.0,
    C: float = 1.0,
) -> tuple[list[dict], list[np.ndarray], list[dict], list[dict]]:
    # 中文说明
    # 在每个向前滚动折上运行逻辑回归。
    """Run logistic regression on every walk-forward fold."""
    results, coefficients, predictions, fold_models = [], [], [], []

    for i, (train_idx, test_idx) in enumerate(cv_splits):
        metrics, coefficient, prediction, fold_model = fit_logistic_fold(
            train_idx,
            test_idx,
            l1_ratio,
            C,
        )
        metrics["fold"] = i + 1
        results.append(metrics)
        coefficients.append(coefficient)
        predictions.append(prediction)
        fold_models.append(fold_model)

    return results, coefficients, predictions, fold_models


# %% [markdown] tags=[]
# <a id="model-cache"></a>
#
# ## 模型缓存
#
# 训练结果缓存至磁盘，后续运行可以跳过拟合。缓存签名同时绑定清洗后的数组、切分状态、模型配置、实现源码和有关库版本。因此，任何影响含义的变化都会真正触发重训，避免无声地复用过期预测。即使哈希相同，也可设置 `RETRAIN = True` 强制重训。


# %% [markdown] tags=[]
# 训练约定用到的三种摘要由 `utils.modeling` 提供，并与其他缓存拟合结果的笔记本共用：各输入文件的内容哈希；同时覆盖数据过滤、标的数限制、行序、特征顺序和清洗方式的数组哈希；以及对嵌套训练约定本身按统一方式计算的哈希。


# %% tags=[]
def assess_cache(cached: dict, expected_signature: dict) -> tuple[list[str], bool]:
    # 中文说明
    # 返回缺失的结果键，并说明训练签名是否匹配。
    """Return missing result keys and whether the training signature matches."""
    required = {"l2_all", "l2_summary", "best_l2_C", "l1_all", "l1_summary", "best_l1_C"}
    return sorted(required - set(cached)), cached.get("input_signature") == expected_signature


# %% [markdown] tags=[]
# 训练约定记录所有可能改变拟合预测的选择。统一格式的摘要使缓存比较既简洁又具有确定性。


# %% tags=[]
RESULTS_DIR = get_output_dir(11, "03_logistic_classification")
RESULTS_PATH = RESULTS_DIR / "cv_results.joblib"
SETUP_PATH = CASE_DIR / "config" / "setup.yaml"
cv_indices = np.concatenate(
    [np.concatenate([train_idx, [-1], test_idx, [-2]]) for train_idx, test_idx in cv_splits]
).astype(np.int64)


# %% [markdown] tags=[]
# 数据与切分约定同时记录声明的配置和实际得到的行，因此能够发现清洗、标的数限制、日历映射或折顺序的变化。


# %% tags=[]
DATA_CONTRACT = {
    "case_study_id": "etfs",
    "date_column": "timestamp",
    "symbol_column": ASSET_COL,
    "return_column": RETURN_COL,
    "target_column": TARGET_COL,
    "target_rule": "direction = int(fwd_ret_21d > 0)",
    "feature_columns": FEATURE_COLS,
    "cleaning": "inner join; drop all-null features; finite-only; drop nulls; sort date-symbol",
    "scaling": "fold-local StandardScaler fit on training rows only",
    "max_symbols": MAX_SYMBOLS,
    "symbol_subset": "sorted unique symbols, first max_symbols; zero means all",
}
SPLIT_CONTRACT = {
    "source_config_sha256": file_sha256(SETUP_PATH),
    "label_buffer": OUTER_LABEL_BUFFER,
    "label_horizon_sessions": LABEL_HORIZON_SESSIONS,
    "direction": "chronological ascending after sort by val_start",
    "resolved_windows": splits,
    "resolved_indices_sha256": array_sha256(cv_indices),
}


# %% [markdown] tags=[]
# 模型约定绑定优化设置、确定性的选择规则、实现源码以及有关依赖的版本。


# %% tags=[]
MODEL_CONTRACT = {
    "l2": {"C": L2_C_VALUES, "l1_ratio": 0.0, "penalty": "l2", "solver": "lbfgs"},
    "l1": {"C": L1_C_VALUES, "l1_ratio": 1.0, "penalty": "l1", "solver": "liblinear"},
    "max_iter": MODEL_MAX_ITER,
    "random_seed": RANDOM_SEED,
    "selection": {
        "metric": "mean fold AUC-ROC",
        "aggregation": "unweighted arithmetic mean across folds",
        "direction": "maximize",
        "tie_break": "smallest C",
    },
}


# %% tags=[]
TRAINING_CONTRACT = {
    "schema_version": CACHE_SCHEMA_VERSION,
    "data": DATA_CONTRACT,
    "splits": SPLIT_CONTRACT,
    "models": MODEL_CONTRACT,
    "implementation": {
        "notebook_source_sha256": file_sha256(
            get_chapter_dir(11) / "03_logistic_classification.py"
        ),
        "splitter_source_sha256": hashlib.sha256(
            inspect.getsource(generate_cv_splits).encode()
        ).hexdigest(),
    },
    "versions": {
        "numpy": np.__version__,
        "polars": pl.__version__,
        "scikit_learn": sklearn.__version__,
        "joblib": joblib.__version__,
        "ml4t_diagnostic": version("ml4t-diagnostic"),
        "exchange_calendars": version("exchange-calendars"),
        "pandas_market_calendars": version("pandas-market-calendars"),
    },
}


# %% [markdown] tags=[]
# 输入哈希将约定绑定到确切的清洗后数组。完整约定保存在缓存内，便于核实每项结果是如何生成的。


# %% tags=[]
TRAINING_CONTRACT_SHA256 = canonical_sha256(TRAINING_CONTRACT)
INPUT_SIGNATURE = {
    "training_contract_sha256": TRAINING_CONTRACT_SHA256,
    "features_sha256": file_sha256(FEATURES_PATH),
    "labels_sha256": file_sha256(LABELS_PATH),
    "features_array_sha256": array_sha256(features_array),
    "target_array_sha256": array_sha256(target_array),
    "return_array_sha256": array_sha256(return_array),
    "dates_sha256": array_sha256(dates_np),
    "training_contract": TRAINING_CONTRACT,
}


# %% tags=[]
NEED_TRAINING = RETRAIN or not RESULTS_PATH.exists()

if not NEED_TRAINING:
    _cached = joblib.load(RESULTS_PATH)
    missing_keys, signature_matches = assess_cache(_cached, INPUT_SIGNATURE)
    NEED_TRAINING = bool(missing_keys or not signature_matches)
    if NEED_TRAINING:
        reason = f"missing keys {missing_keys}" if missing_keys else "training signature changed"
        # 显示文字：忽略过期模型缓存：`{reason}`。
        print(f"Ignoring stale model cache: {reason}.")
    else:
        l2_all = _cached["l2_all"]
        l2_summary = _cached["l2_summary"]
        best_l2_C = _cached["best_l2_C"]
        l1_all = _cached["l1_all"]
        l1_summary = _cached["l1_summary"]
        best_l1_C = _cached["best_l1_C"]
        # 显示文字：L2：`{len(l2_all)}` 个 C 值 | L1：`{len(l1_all)}` 个 C 值
        print(f"  L2: {len(l2_all)} C values | L1: {len(l1_all)} C values")
    del _cached
if NEED_TRAINING:
    # 显示文字：正在训练模型（RETRAIN=True 或找不到缓存）……
    print("Training models (RETRAIN=True or no cache found)...")

# %% [markdown] tags=[]
# <a id="l2-regularized-logistic-regression-ridge"></a>
#
# ## L2 正则化逻辑回归（岭惩罚）
#
# 正则化参数 $C$ 是惩罚强度的*倒数*：较小的 $C$ 表示惩罚较强、模型收缩幅度大；较大的 $C$ 表示模型接近无惩罚状态。下文向大小两个方向跨越多个数量级扫描，因为有效范围取决于本数据集，不能简单照搬其他数据集的选择。

# %% tags=[]
if NEED_TRAINING:
    l2_all = {}
    for C in L2_C_VALUES:
        res, coeffs, preds, models = cross_validate_logistic(l1_ratio=0.0, C=C)
        l2_all[C] = {
            "results": pl.DataFrame(res),
            "coeffs": np.array(coeffs),
            "predictions": preds,
            "models": models,
        }

    l2_summary = pl.DataFrame(
        [
            {
                "C": C,
                "mean_acc": d["results"]["accuracy"].mean(),
                "mean_auc": d["results"]["auc_roc"].mean(),
                "mean_f1": d["results"]["f1"].mean(),
            }
            for C, d in l2_all.items()
        ]
    ).sort(["mean_auc", "C"], descending=[True, False])

    best_l2_C = l2_summary.row(0, named=True)["C"]

# %% tags=[]
# 显示文字：最佳 L2 参数 C：`{best_l2_C}`，AUC：`{l2_summary.filter(pl.col('C') == best_l2_C)['mean_auc'].item():.4f}`
print(
    f"Best L2 C: {best_l2_C}  AUC: {l2_summary.filter(pl.col('C') == best_l2_C)['mean_auc'].item():.4f}"
)
l2_summary

# %% [markdown] tags=[]
# <a id="effect-of-class-weighting"></a>
#
# ### 类别加权的影响
#
# `class_weight='balanced'` 按类别出现频率的倒数缩放各类别的损失贡献。我们在最近的向前滚动折上比较不加权目标与类别平衡目标。训练窗口、正则化强度和判定阈值保持相同，以便单独识别加权效果。

# %% tags=[]
train_idx_cw, test_idx_cw = cv_splits[-1]
scaler_cw = StandardScaler()
X_tr_cw = scaler_cw.fit_transform(features_array[train_idx_cw])
X_te_cw = scaler_cw.transform(features_array[test_idx_cw])
y_tr_cw, y_te_cw = target_array[train_idx_cw], target_array[test_idx_cw]

rows_cw = []
for cw_label, cw_val in [("None", None), ("Balanced", "balanced")]:
    m = LogisticRegression(
        C=best_l2_C,
        solver="lbfgs",
        max_iter=MODEL_MAX_ITER,
        random_state=RANDOM_SEED,
        class_weight=cw_val,
    )
    m.fit(X_tr_cw, y_tr_cw)
    yp = m.predict_proba(X_te_cw)[:, 1]
    rows_cw.append(
        {
            "class_weight": cw_label,
            **evaluate_classification(y_te_cw, (yp >= 0.5).astype(int), yp),
        }
    )

cw_df = pl.DataFrame(rows_cw)
cw_df

# %% [markdown] tags=[]
# 三项指标应结合起来读。召回率和 F1 描述固定阈值下的决策规则，因此类别加权会影响二者。AUC 衡量底层排名，加权对排序影响较小：相同的观测仍大致按原顺序排列。

# %% tags=["results"]
cw_default, cw_balanced = cw_df.iter_rows(named=True)
# 显示文字：使用平衡目标后，多数类召回率从 **`{cw_default['recall']:.3f}`** 变为 **`{cw_balanced['recall']:.3f}`**，F1 从 **`{cw_default['f1']:.3f}`** 变为 **`{cw_balanced['f1']:.3f}`**，而 AUC 仅从 **`{cw_default['auc_roc']:.3f}`** 变为 **`{cw_balanced['auc_roc']:.3f}`**。即使排序区分能力几乎不变，类别加权仍会显著改变拟合出的决策规则。
display(
    Markdown(
        f"The balanced objective changes majority-class recall from "
        f"**{cw_default['recall']:.3f}** to **{cw_balanced['recall']:.3f}** and F1 from "
        f"**{cw_default['f1']:.3f}** to **{cw_balanced['f1']:.3f}**, while AUC moves only "
        f"from **{cw_default['auc_roc']:.3f}** to **{cw_balanced['auc_roc']:.3f}**. "
        "Class weighting therefore changes the fitted decision rule materially even when "
        "rank discrimination changes little."
    )
)

# %% [markdown] tags=[]
# <a id="l1-regularized-logistic-regression-lasso"></a>
#
# ## L1 正则化逻辑回归（LASSO）
#
# L1 正则化将部分系数精确置为零，实现自动特征选择，这与此前第 02 本笔记本中 LASSO 回归的稀疏效果相同。

# %% tags=[]
if NEED_TRAINING:
    l1_all = {}
    for C in L1_C_VALUES:
        res, coeffs, preds, models = cross_validate_logistic(l1_ratio=1.0, C=C)
        l1_all[C] = {
            "results": pl.DataFrame(res),
            "coeffs": np.array(coeffs),
            "predictions": preds,
            "models": models,
        }

    l1_summary = pl.DataFrame(
        [
            {
                "C": C,
                "mean_acc": d["results"]["accuracy"].mean(),
                "mean_auc": d["results"]["auc_roc"].mean(),
                "mean_f1": d["results"]["f1"].mean(),
                "n_nonzero": int((np.abs(d["coeffs"]).mean(axis=0) > 1e-8).sum()),
            }
            for C, d in l1_all.items()
        ]
    ).sort(["mean_auc", "C"], descending=[True, False])

    best_l1_C = l1_summary.row(0, named=True)["C"]

# %% tags=[]
# 显示文字：最佳 L1 参数 C：`{best_l1_C}`，AUC：`{l1_summary.filter(pl.col('C') == best_l1_C)['mean_auc'].item():.4f}`
print(
    f"Best L1 C: {best_l1_C}  AUC: {l1_summary.filter(pl.col('C') == best_l1_C)['mean_auc'].item():.4f}"
)
l1_summary

# %% [markdown] tags=[]
# <a id="save--load-cache"></a>
#
# ### 保存或载入缓存

# %% tags=[]
if NEED_TRAINING:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "input_signature": INPUT_SIGNATURE,
            "l2_all": l2_all,
            "l2_summary": l2_summary,
            "best_l2_C": best_l2_C,
            "l1_all": l1_all,
            "l1_summary": l1_summary,
            "best_l1_C": best_l1_C,
        },
        RESULTS_PATH,
    )
    # 显示文字：结果已保存至 `{display_path(RESULTS_PATH)}`
    print(f"Saved results to {display_path(RESULTS_PATH)}")

# %% [markdown] tags=[]
# <a id="model-comparison"></a>
#
# ## 模型比较
#
# 将所选 L2 和 L1 配置与朴素基准比较。该基准总是预测本折训练集中出现最多的类别。

# %% tags=[]
rows = []
for label, res_df in [
    (f"Logistic L2 (C={best_l2_C})", l2_all[best_l2_C]["results"]),
    (f"Logistic L1 (C={best_l1_C})", l1_all[best_l1_C]["results"]),
]:
    rows.append(
        {
            "Model": label,
            "Accuracy": round(res_df["accuracy"].mean(), 4),
            "AUC-ROC": round(res_df["auc_roc"].mean(), 4),
            "Precision": round(res_df["precision"].mean(), 4),
            "Recall": round(res_df["recall"].mean(), 4),
            "F1": round(res_df["f1"].mean(), 4),
            "Log-Loss": round(res_df["log_loss"].mean(), 4),
        }
    )


# %% [markdown] tags=[]
# 基准也要像模型一样逐折拟合。其预测类别和预测概率都仅从本折训练行得出，不会看到之后用于评分的验证窗口。


# %% tags=[]
baseline_folds = []
for fold, (train_idx, test_idx) in enumerate(cv_splits, start=1):
    train_rate = float(target_array[train_idx].mean())
    majority_class = int(train_rate >= 0.5)
    baseline_pred = np.full(len(test_idx), majority_class, dtype=np.int32)
    baseline_prob = np.full(len(test_idx), train_rate)
    baseline_folds.append(
        {
            "fold": fold,
            **evaluate_classification(target_array[test_idx], baseline_pred, baseline_prob),
        }
    )

baseline_summary = pl.DataFrame(baseline_folds).select(pl.exclude("fold")).mean().row(0, named=True)
rows.append(
    {
        "Model": "Naive (majority class)",
        "Accuracy": round(baseline_summary["accuracy"], 4),
        "AUC-ROC": round(baseline_summary["auc_roc"], 4),
        "Precision": round(baseline_summary["precision"], 4),
        "Recall": round(baseline_summary["recall"], 4),
        "F1": round(baseline_summary["f1"], 4),
        "Log-Loss": round(baseline_summary["log_loss"], 4),
    }
)

comparison = pl.DataFrame(rows)
comparison


# %% [markdown] tags=[]
# 每幅图中的虚线表示多数类基准在该指标上的得分。只有 AUC 的无信息参考值是固定的；准确率和 F1 的参照取决于上涨标签有多常见。


# %% tags=[]
fig, axes = plt.subplots(1, 3, figsize=(14, 4))

model_names = comparison["Model"].to_list()[:2]
x = np.arange(len(model_names))
bar_colors = [COLORS["blue"], COLORS["amber"]]
for ax, metric, title in zip(
    axes,
    ["Accuracy", "AUC-ROC", "F1"],
    ["Accuracy", "AUC-ROC", "F1 Score"],
    strict=False,
):
    vals = comparison[metric].to_list()[:2]
    bars = ax.barh(x, vals, color=bar_colors)
    for bar, val in zip(bars, vals, strict=False):
        ax.text(
            val + max(vals) * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}",
            va="center",
            fontsize=9,
        )
    ax.set_yticks(x)
    ax.set_yticklabels(model_names)
    ax.set_xlabel(metric)
    ax.set_title(title)
    baseline_value = comparison.filter(pl.col("Model") == "Naive (majority class)")[metric].item()
    # 显示文字：朴素基准
    ax.axvline(
        baseline_value,
        ls="--",
        color=COLORS["neutral"],
        alpha=0.7,
        label="Naive baseline",
    )
    ax.set_xlim(0, max(max(vals), baseline_value) * 1.18)
    ax.legend(loc="lower right", fontsize=8)

# 显示文字：各种惩罚的验证指标，与多数类基准对照
fig.suptitle("Validation metrics by penalty, against the majority-class baseline")
# 显示文字：三幅水平条形图分别显示准确率、AUC-ROC 和 F1，每幅都用 L2 与 L1 模型对照代表多数类基准的虚线。
show_with_alt(
    fig,
    "Three horizontal bar panels - accuracy, AUC-ROC and F1 - each showing the L2 "
    "and L1 models against a dashed line for the majority-class baseline.",
)

# %% [markdown] tags=[]
# 这里有两个不同的参照。对 AUC 而言，无信息参照是二分之一，即任何常数得分所得的结果。对准确率而言，参照是多数类占比；在长期扩张期的 ETF 面板上，该占比明显超过二分之一。同一个模型可能超过第一个参照却输给第二个，因此单报准确率不适合作为方向模型的主要结论。

# %% tags=["results"]
l2_row, l1_row, naive_row = comparison.iter_rows(named=True)
# 显示文字：L2 与 L1 在验证集上的 AUC 分别为 **`{l2_row['AUC-ROC']:.3f}`** 和 **`{l1_row['AUC-ROC']:.3f}`**，常数得分的参照为 **0.500**。两者的准确率 **`{l2_row['Accuracy']:.3f}`** 与 **`{l1_row['Accuracy']:.3f}`** 仍低于多数类基准的 **`{naive_row['Accuracy']:.3f}`**。这些特征提供的方向排序能力有限，更换惩罚项并未使分类器在给定判定阈值下的工作点发生实质变化。
display(
    Markdown(
        f"L2 and L1 reach validation AUCs of **{l2_row['AUC-ROC']:.3f}** and "
        f"**{l1_row['AUC-ROC']:.3f}**, respectively, versus **0.500** for a constant "
        f"score. Their accuracies of **{l2_row['Accuracy']:.3f}** and "
        f"**{l1_row['Accuracy']:.3f}** remain below the majority-class baseline of "
        f"**{naive_row['Accuracy']:.3f}**. The features add little directional ranking "
        "power, and changing the penalty does not create a meaningfully different operating point."
    )
)

# %% [markdown] tags=[]
# <a id="detailed-classification-analysis"></a>
#
# ## 分类表现详解
#
# 汇总所选 L2 模型在全部向前滚动折上的验证预测，检查混淆矩阵、ROC 曲线和精确率与召回率的取舍。这样做合理，因为每个折输出的预测都来自其自身的样本外窗口。

# %% tags=[]
best_preds = l2_all[best_l2_C]["predictions"]

all_y_true = np.concatenate([p["y_true"] for p in best_preds])
all_y_prob = np.concatenate([p["y_prob"] for p in best_preds])
all_y_pred = (all_y_prob >= 0.5).astype(int)

# %% [markdown] tags=[]
# <a id="confusion-matrix"></a>
#
# ### 混淆矩阵

# %% tags=[]
cm = confusion_matrix(all_y_true, all_y_pred)
# sklearn 返回的矩阵以行为实际类别、列为预测类别：cm[i, j] = count(y_true=i, y_pred=j)。
pl.DataFrame(
    {
        "Actual": ["Down", "Up"],
        "Predicted Down": [cm[0, 0], cm[1, 0]],
        "Predicted Up": [cm[0, 1], cm[1, 1]],
    }
)

# %% tags=[]
fig, ax = plt.subplots(figsize=(5, 4))
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.set_xticklabels(["Down", "Up"])
ax.set_yticklabels(["Down", "Up"])
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
# 显示文字：默认阈值下的验证集混淆矩阵
ax.set_title("Validation confusion matrix at the default threshold")

for i in range(2):
    for j in range(2):
        ax.text(
            j,
            i,
            f"{cm[i, j]:,}",
            ha="center",
            va="center",
            color="white" if cm[i, j] > cm.max() / 2 else "black",
        )
# 显示文字：二乘二混淆矩阵对照实际与预测的涨跌方向，各单元格标注计数，并以颜色深浅表示大小。
show_with_alt(
    fig,
    "Two-by-two confusion matrix of actual against predicted direction, each cell "
    "labelled with its count and shaded by size.",
)
# %% [markdown] tags=[]
# 默认阈值二分之一只是一种惯例，并非为此任务专门作出的决策。如果模型预测概率大多聚集在基准发生率附近，该阈值会把几乎所有样本分到多数类，所以矩阵明显偏向一侧。阈值实质上代表你对两类错误分别承担何种成本的选择；沿用默认值同样是在作选择。
# %% [markdown] tags=[]
# 混淆矩阵只计数一种具体规则的表现：估计的上涨概率一旦超过二分之一，就预测为上涨。这个阈值是人为选择的，效果也取决于上涨标签本来有多普遍。

# %% tags=["results"]
actual_up_rate = all_y_true.mean()
predicted_up_rate = all_y_pred.mean()
# 显示文字：模型在 **`{predicted_up_rate:.1%}`** 的验证观测上预测上涨，实际上涨比例为 **`{actual_up_rate:.1%}`**。这一失衡解释了假阳性为何多于假阴性。第 11.3 节讨论如何将交易阈值的选择与概率估计分开处理。
display(
    Markdown(
        f"The model predicts Up on **{predicted_up_rate:.1%}** of validation observations "
        f"versus a realized Up rate of **{actual_up_rate:.1%}**. This imbalance explains why "
        "false positives outnumber false negatives. Section 11.3 discusses choosing a trading "
        "threshold separately from estimating probabilities."
    )
)

# %% [markdown] tags=[]
# <a id="roc-curve"></a>
#
# ### ROC 曲线
#
# 让决策阈值从一个极端扫到另一个，绘制假阳性率与真阳性率的对应关系，就得到 ROC 曲线。它描述的是排名能力，涵盖所有阈值。曲线下的面积等于以下概率：随机选一条上涨观测与一条下跌观测，模型给上涨者的得分更高。随机猜测得二分之一。

# %% tags=[]
auc_val = roc_auc_score(all_y_true, all_y_prob)
fpr, tpr, _ = roc_curve(all_y_true, all_y_prob)

fig, ax = plt.subplots(figsize=(6, 5))
# 显示文字：L2 逻辑回归（AUC = `{auc_val:.3f}`）
ax.plot(fpr, tpr, linewidth=2, label=f"Logistic L2 (AUC = {auc_val:.3f})")
ax.plot([0, 1], [0, 1], ls="--", color=COLORS["neutral"], label="Random")
# 显示文字：假阳性率
ax.set_xlabel("False Positive Rate")
# 显示文字：真阳性率
ax.set_ylabel("True Positive Rate")
# 显示文字：验证折上的 ROC 曲线
ax.set_title("ROC curve on the validation folds")
ax.legend(loc="lower right")
# 显示文字：ROC 曲线描绘真阳性率相对假阳性率的变化，与随机排名对应的对角线对照。
show_with_alt(
    fig,
    "ROC curve of true positive rate against false positive rate, drawn against "
    "the diagonal that a random ranking would trace.",
)
# %% [markdown] tags=[]
# 整条曲线仅略高于对角线，曲线下面积也只比二分之一稍大。对于二分类，这表示模型给验证样本排序的能力仅略胜于随机猜测，所有下游指标都应结合这一点解读。
# %% [markdown] tags=[]
# <a id="precision-recall-curve"></a>
#
# ### 精确率–召回率曲线
#
# 类别不平衡或假阳性的代价较高时，精确率–召回率曲线比 ROC 更有解释力。

# %% tags=[]
prec, rec, _ = precision_recall_curve(all_y_true, all_y_prob)
baseline = all_y_true.mean()

fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(rec, prec, linewidth=2, label="Logistic L2")
# 显示文字：基准（`{baseline:.2f}`）
ax.axhline(baseline, ls="--", color=COLORS["neutral"], label=f"Baseline ({baseline:.2f})")
# 显示文字：召回率
ax.set_xlabel("Recall")
# 显示文字：精确率
ax.set_ylabel("Precision")
# 显示文字：验证折上的精确率与召回率
ax.set_title("Precision against recall on the validation folds")
ax.legend()
# 显示文字：绘制精确率随召回率的变化，水平虚线表示实际方向为上涨的样本比例。
show_with_alt(
    fig,
    "Precision against recall, with a dashed horizontal line at the share of "
    "observations whose realized direction is up.",
)

# %% [markdown] tags=[]
# <a id="l1-feature-importance"></a>
#
# ## L1 特征重要性
#
# L1 逻辑回归会将欠重要特征的系数置零。将保留的特征与第 02 本笔记本中的 LASSO 回归结果比较，可看出预测方向时是否仍由同样的信号发挥作用。

# %% tags=[]
l1_coeffs = l1_all[best_l1_C]["coeffs"]  # (n_folds, n_features)
mean_abs = np.abs(l1_coeffs).mean(axis=0)
mean_signed = l1_coeffs.mean(axis=0)

importance = pl.DataFrame(
    {
        "feature": FEATURE_COLS,
        "mean_abs_coeff": mean_abs,
        "mean_signed_coeff": mean_signed,
    }
).sort("mean_abs_coeff", descending=True)

nonzero = importance.filter(pl.col("mean_abs_coeff") > 1e-8)
# 显示文字：非零特征：`{nonzero.height}`/`{len(FEATURE_COLS)}`，C=`{best_l1_C}`
print(f"Non-zero features: {nonzero.height}/{len(FEATURE_COLS)} at C={best_l1_C}")
nonzero.head(15)

# %% tags=[]
top15 = importance.head(15)

fig, ax = plt.subplots(figsize=(8, 5))
colors = [
    COLORS["blue"] if v >= 0 else COLORS["copper"] for v in top15["mean_signed_coeff"].to_list()
]
ax.barh(range(len(top15)), top15["mean_abs_coeff"].to_list(), color=colors)
ax.set_yticks(range(len(top15)))
ax.set_yticklabels(top15["feature"].to_list())
ax.invert_yaxis()
# 显示文字：系数绝对值的均值
ax.set_xlabel("Mean |Coefficient|")
# 显示文字：各特征 L1 系数绝对值的均值，颜色表示符号
ax.set_title("Mean absolute L1 coefficient by feature, colored by sign")
ax.legend(
    handles=[
        Patch(color=COLORS["blue"], label="Positive mean coefficient"),
        Patch(color=COLORS["copper"], label="Negative mean coefficient"),
    ],
    loc="lower right",
)
# 显示文字：水平条形图显示主要特征系数绝对值的均值，着色依据为系数均值的正负号。
show_with_alt(
    fig,
    "Horizontal bars of mean absolute coefficient for the leading features, "
    "coloured by the sign of the mean coefficient.",
)

# %% [markdown] tags=[]
# <a id="probability-calibration"></a>
#
# ## 概率校准
#
# 若分类器给出的概率与实际发生频率吻合，就称它校准良好：在所有被评为某一上涨概率的样本中，实际上涨比例应等于该概率。区分能力与校准是两种不同性质。一个模型可能排得正确，但给出的概率普遍过于自信。一旦依据概率决定仓位大小，而不仅是排序，这个问题就很重要。


# %% tags=[]
cal_fracs, cal_means = calibration_curve(all_y_true, all_y_prob, n_bins=10)

fig, ax = plt.subplots(figsize=(6, 5))
# 显示文字：完全校准
ax.plot([0, 1], [0, 1], ls="--", color=COLORS["neutral"], label="Perfect calibration")
# 显示文字：模型
ax.plot(cal_means, cal_fracs, "o-", linewidth=2, markersize=6, label="Model")
# 显示文字：平均预测概率
ax.set_xlabel("Mean Predicted Probability")
# 显示文字：观测到的正类比例
ax.set_ylabel("Observed Fraction Positive")
# 显示文字：实际发生频率与预测概率
ax.set_title("Observed frequency against predicted probability")
ax.legend()
# 显示文字：可靠性图：按预测概率分成十个箱，将各箱实际上涨比例对平均预测概率作图，与理想校准的对角线比较。
show_with_alt(
    fig,
    "Reliability diagram: observed fraction of up outcomes against mean predicted "
    "probability, in ten bins, against the diagonal of perfect calibration.",
)
# %% [markdown] tags=[]
# 校准良好的模型应该沿对角线分布。本模型的曲线却近乎水平：预测概率从低到高变化时，实际发生频率始终落在狭窄区间，预测值升高几乎不改变实际结果。
#
# 这与 ROC 曲线的结果相呼应。校准曲线平坦且 AUC 接近二分之一，是同一个模型在两个角度下的表现：它的概率难以区分两类观测。两张图都值得看，因为模型可能校准良好却没有辨别信息，也可能给出的概率很鲜明却校准不佳，两种图能发现不同的失效方式。
# %% [markdown] tags=[]
# **解读**：若曲线位于对角线上方，说明模型对上涨的判断偏
# 保守（实际正类比例高于预测概率），位于下方则说明预测过于自信。即使逻辑损失直接优化概率估计，曲线仍可能偏离对角线。依据置信程度决定仓位有无依据，应看实测曲线，不能只看所用模型属于哪一类。

# %% [markdown] tags=[]
# <a id="platt-scaling-correction"></a>
#
# ### 用 Platt 缩放校正概率
#
# `CalibratedClassifierCV(method='sigmoid')` 对模型的原始输出拟合一个逻辑函数，即 Platt 缩放。其内部验证折也必须遵守时间顺序。因此，采用逐步扩大的日期区间，在训练与下一区间之间剔除 21 个交易日的标签重叠，再在最近的外层折上比较原始与校正后的曲线。


# %% [markdown] tags=[]
# 内层校准切分器保证同一时间戳的全部观测同行。对 21 个交易日的前瞻标签，最后一个训练标签必须在首个校准时间戳之前就已完全兑现。


# %% tags=[]
def expanding_calibration_splits(
    dates: np.ndarray,
    n_splits: int = 3,
    gap_sessions: int = LABEL_HORIZON_SESSIONS,
) -> list[tuple[np.ndarray, np.ndarray]]:
    # 中文说明
    # 为 Platt 校准构建按时间扩展的切分。
    """Build expanding chronological splits for Platt calibration."""
    unique_dates = np.unique(dates)
    block_size = max(1, len(unique_dates) // 10)
    starts = np.linspace(int(0.55 * len(unique_dates)), int(0.85 * len(unique_dates)), n_splits)
    splits_out = []
    for start in starts.astype(int):
        validation_dates = unique_dates[start : min(start + block_size, len(unique_dates))]
        train_end = start - gap_sessions
        if train_end <= 0 or not len(validation_dates):
            continue
        train_dates = unique_dates[:train_end]
        label_end = unique_dates[train_end - 1 + gap_sessions]
        if label_end >= validation_dates[0]:
            raise ValueError("Calibration training labels overlap the validation block")
        train_local = np.flatnonzero(np.isin(dates, train_dates))
        validation_local = np.flatnonzero(np.isin(dates, validation_dates))
        splits_out.append((train_local, validation_local))
    return splits_out


# %% tags=[]
tr_last, te_last = cv_splits[-1]
y_te_platt = target_array[te_last]

calibration_cv = expanding_calibration_splits(dates_np[tr_last])
base_model = make_pipeline(
    StandardScaler(),
    LogisticRegression(
        C=best_l2_C,
        solver="lbfgs",
        max_iter=MODEL_MAX_ITER,
        random_state=RANDOM_SEED,
    ),
)
cal_model = CalibratedClassifierCV(base_model, method="sigmoid", cv=calibration_cv)
cal_model.fit(features_array[tr_last], target_array[tr_last])
y_prob_platt = cal_model.predict_proba(features_array[te_last])[:, 1]

# %% [markdown] tags=[]
# 作为对照的未校正模型使用完全相同的行与相同的折内标准化器拟合，唯一区别是其输出没有再经过 sigmoid 校准。


# %% tags=[]
scaler_platt = StandardScaler()
X_tr_platt = scaler_platt.fit_transform(features_array[tr_last])
X_te_platt = scaler_platt.transform(features_array[te_last])
orig_model = LogisticRegression(
    C=best_l2_C,
    solver="lbfgs",
    max_iter=MODEL_MAX_ITER,
    random_state=RANDOM_SEED,
)
orig_model.fit(X_tr_platt, target_array[tr_last])
y_prob_orig = orig_model.predict_proba(X_te_platt)[:, 1]

frac_orig, mean_orig = calibration_curve(y_te_platt, y_prob_orig, n_bins=10)
frac_platt, mean_platt = calibration_curve(y_te_platt, y_prob_platt, n_bins=10)

# %% [markdown] tags=[]
# 两条曲线都来自同一折，因而可以公平比较。校准映射本身也要拟合，因此也可能拟合噪声。图回答的是校正后的曲线实际上是否更靠近对角线。


# %% tags=[]
fig, ax = plt.subplots(figsize=(6, 5))
ax.plot([0, 1], [0, 1], ls="--", color=COLORS["neutral"], label="Perfect")
ax.plot(mean_orig, frac_orig, "o-", label="Original", markersize=5)
ax.plot(mean_platt, frac_platt, "s-", label="Platt-scaled", markersize=5)
# 显示文字：平均预测概率
ax.set_xlabel("Mean Predicted Probability")
# 显示文字：观测到的正类比例
ax.set_ylabel("Observed Fraction Positive")
# 显示文字：Platt 缩放后，实际发生频率与预测概率的关系
ax.set_title("Observed frequency against predicted probability, after Platt scaling")
ax.legend()
# 显示文字：同一折上的两条可靠性曲线，一条来自原始模型，另一条经过 sigmoid 校准，与理想校准的对角线比较。
show_with_alt(
    fig,
    "Two reliability curves on the same fold, one from the raw model and one after "
    "sigmoid calibration, against the diagonal of perfect calibration.",
)

# %% tags=["results"]
orig_log_loss = log_loss(y_te_platt, y_prob_orig)
platt_log_loss = log_loss(y_te_platt, y_prob_platt)
calibration_direction = "improves" if platt_log_loss < orig_log_loss else "worsens"
# 显示文字：在最近的外层折上，sigmoid 校准使对数损失从 **`{orig_log_loss:.4f}`** 变为 **`{platt_log_loss:.4f}`**，变化方向为 **`{calibration_direction}`**。调整后的概率是否能为按置信度确定仓位大小提供依据，仍要看校准曲线。
display(
    Markdown(
        f"On the latest outer fold, sigmoid calibration **{calibration_direction}** "
        f"log-loss from **{orig_log_loss:.4f}** to **{platt_log_loss:.4f}**. The curve "
        "still decides whether the revised probabilities support confidence-based sizing."
    )
)

# %% [markdown] tags=[]
# <a id="hit-rate-by-confidence"></a>
#
# ### 分置信度观察命中率
#
# 如果分类器有信息，预测正确率应随置信度提高；这里用预测概率与中点的距离衡量置信度。将汇总的验证预测按置信度分为五等份，检查准确率是否逐组上升。

# %% tags=[]
confidence = np.abs(all_y_prob - 0.5)
bin_edges = np.quantile(confidence, np.linspace(0, 1, 6))
bin_edges[0] = -0.001  # 包含零值
bin_labels = np.clip(np.digitize(confidence, bin_edges) - 1, 0, 4)

hit_rows = []
for b in range(5):
    mask = bin_labels == b
    if mask.sum() > 0:
        acc = (all_y_pred[mask] == all_y_true[mask]).mean()
        hit_rows.append(
            {
                "quintile": b + 1,
                "confidence": f"{bin_edges[b]:.3f}-{bin_edges[b + 1]:.3f}",
                "n_samples": int(mask.sum()),
                "accuracy": round(acc, 4),
            }
        )

hit_table = pl.DataFrame(hit_rows)
hit_table

# %% [markdown] tags=[]
# 观察准确率能否从最低五分位组到最高组单调上升。这正是把偏离二分之一的距离当作信号强度的条件。若中间各组起伏不定，说明这种顺序可能只在两端可靠。

# %% tags=["results"]
hit_rows_named = list(hit_table.iter_rows(named=True))
lower_accuracies = [row["accuracy"] for row in hit_rows_named[:4]]
top_hit = hit_rows_named[-1]
top_share = top_hit["n_samples"] / hit_table["n_samples"].sum()
# 显示文字：较低的四个置信度五分位组中，准确率在 **`{min(lower_accuracies):.1%}`–`{max(lower_accuracies):.1%}`** 之间，最高置信度组达到 **`{top_hit['accuracy']:.1%}`**。若只对最高组作决策，可保留 **`{top_share:.1%}`** 的观测。这个阈值以较窄的覆盖面换取较高的实际命中率，但较低各组的不规则表现提醒我们，原始概率与中点的距离并不能将信号强度完美排序。
display(
    Markdown(
        f"Accuracy spans **{min(lower_accuracies):.1%}-{max(lower_accuracies):.1%}** across "
        f"the lower four confidence quintiles and reaches **{top_hit['accuracy']:.1%}** in "
        f"the highest-confidence quintile. Restricting decisions to that bucket retains "
        f"**{top_share:.1%}** of observations. The threshold therefore trades breadth for a "
        "higher observed hit rate, but the irregular lower buckets warn against treating raw "
        "probability distance as a perfectly ordered strength signal."
    )
)

# %% [markdown] tags=[]
# <a id="from-probabilities-to-trading-signals"></a>
#
# ### 从概率到交易信号
#
# 同一模型可以产生不同的投资组合，取决于如何将概率转换为仓位。我们在最后一折演示三种常见方法：设定阈值、按概率加权、按排名建仓。

# %% tags=[]
last_prob = l2_all[best_l2_C]["predictions"][-1]["y_prob"]
n_sig = len(last_prob)

# 三种转换方法
thresh_long = last_prob > 0.55
thresh_short = last_prob < 0.45
prob_signal = last_prob - 0.5
ranks = np.argsort(np.argsort(last_prob)) / n_sig
rank_long = ranks >= 0.8
rank_short = ranks < 0.2

# 显示文字：最后一折：`{n_sig:,}` 条预测
print(f"Last fold: {n_sig:,} predictions\n")
# 显示文字：阈值法（0.45/0.55）：`{thresh_long.sum():,}` 个多头、`{thresh_short.sum():,}` 个空头、`{(~thresh_long & ~thresh_short).sum():,}` 个空仓
print(
    f"Threshold (0.45/0.55): {thresh_long.sum():,} long, {thresh_short.sum():,} short, {(~thresh_long & ~thresh_short).sum():,} flat"
)
# 显示文字：排名法（20/20）：`{rank_long.sum():,}` 个多头、`{rank_short.sum():,}` 个空头
print(f"Rank-based (20/20):    {rank_long.sum():,} long, {rank_short.sum():,} short")
# 显示文字：概率加权：全部 `{n_sig:,}` 项权重非零（均值：`{prob_signal.mean():.4f}`）
print(f"Prob-weighted:         all {n_sig:,} have non-zero weight (mean: {prob_signal.mean():.4f})")
overlap = (thresh_long & rank_long).sum()
# 显示文字：阈值法多头与排名法多头的交集：`{overlap}`/`{thresh_long.sum()}`（`{overlap / max(thresh_long.sum(), 1):.0%}`）
print(
    f"\nThreshold-long ∩ rank-long overlap: {overlap}/{thresh_long.sum()} ({overlap / max(thresh_long.sum(), 1):.0%})"
)

# %% [markdown] tags=[]
# 即便预测完全相同，三种方法产生的组合也有明显差异。应根据策略的仓位限制、换手目标、流动性等约束选择。第 17 章将介绍完整框架。

# %% [markdown] tags=[]
# <a id="multinomial-extension-ternary-direction"></a>
#
# ## 多项分类扩展：三档涨跌方向
#
# 涨／跌二分类丢弃了收益幅度信息。将收益按三分位分成低、中、高三档，多项逻辑回归就能在标签中保留顺序结构，并与第 11.3 节的 softmax 表达自然对应。

# %% tags=[]
tr_last, te_last = cv_splits[-1]
y_ret_train = return_array[tr_last]
y_ret_test = return_array[te_last]

tercile_edges = np.quantile(y_ret_train, [1 / 3, 2 / 3])
y_tern_train = np.digitize(y_ret_train, tercile_edges)  # 0=收益率最低组，1=收益率中间组，2=收益率最高组
y_tern_test = np.digitize(y_ret_test, tercile_edges)

scaler_mn = StandardScaler()
X_tr_mn = scaler_mn.fit_transform(features_array[tr_last])
X_te_mn = scaler_mn.transform(features_array[te_last])

model_mn = LogisticRegression(
    solver="lbfgs",
    C=best_l2_C,
    max_iter=MODEL_MAX_ITER,
    random_state=RANDOM_SEED,
)
model_mn.fit(X_tr_mn, y_tern_train)
y_pred_mn = model_mn.predict(X_te_mn)

ternary_report = classification_report(
    y_tern_test,
    y_pred_mn,
    target_names=["Bottom", "Middle", "Top"],
    output_dict=True,
    zero_division=0,
)
pl.DataFrame(
    [
        {"class": name, **ternary_report[name]}
        for name in ["Bottom", "Middle", "Top", "macro avg", "weighted avg"]
    ]
)

# %% [markdown] tags=[]
# 应比较各类的召回率，而非只看总体准确率。三档召回率相等，意味着模型识别极端收益与识别中档同样容易；若不等，说明它在收益分布一端系统性地强于另一端。

# %% tags=["results"]
top_metrics = ternary_report["Top"]
bottom_metrics = ternary_report["Bottom"]
# 显示文字：最近一折的三分类准确率为 **`{ternary_report['accuracy']:.1%}`**，随机猜测的参照为三分之一。最高三分位组召回率为 **`{top_metrics['recall']:.1%}`**，最低组为 **`{bottom_metrics['recall']:.1%}`**。这种不对称表明，普通多项分类损失无法同等地识别两端的极端收益。类别重新加权、有序目标函数或横截面排名映射，可以更直接地反映这一交易目标。
display(
    Markdown(
        f"Latest-fold ternary accuracy is **{ternary_report['accuracy']:.1%}** versus a "
        f"one-third random reference. Top-tercile recall is **{top_metrics['recall']:.1%}** "
        f"and Bottom-tercile recall is **{bottom_metrics['recall']:.1%}**. The asymmetric "
        "errors show that a vanilla multinomial loss does not recover return extremes evenly; "
        "class reweighting, an ordinal objective, or a cross-sectional rank mapping would encode "
        "that trading objective more directly."
    )
)

# %% [markdown] tags=[]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **方向预测**把收益预测转化为二元分类。由于 ETF 的 21 日收益更常为正，多数类基准在准确率上仍是一个不容易超过的参照。
#
# 2. **L2 逻辑回归**保留所有特征，适合许多相互相关的信号各自只贡献少量信息的情形。较强正则化下 L1 能产生稀疏解，但按 AUC 选出的最佳模型仍保留大部分特征。
#
# 3. **AUC-ROC**跨所有概率阈值评估区分能力，比单看准确率更有解释力。本例的 AUC 仍接近常数得分参照，因此这项练习演示的是评估流程，尚不足以说明存在可部署的方向预测优势。
#
# 4. **概率校准**影响仓位大小。可靠性图显示了预测概率与实际发生频率的差距。按时间顺序拟合的 Platt 缩放能重塑概率，却不能保证改善，因此校准效果要在时间上晚于各拟合步骤的数据上评估。
#
# 5. **向前滚动验证不能充当最终留出集。** 这些折用于比较模型和做诊断。要声称某个策略原本能获得多少收益，还须留出一段数据，不让它参与研究过程中的任何选择，包括选择 $C$。
#
# **下一篇**：`04_nested_cv_hpo` 使用 Optuna 优化超参数，并采用适当的嵌套交叉验证
# 控制选择偏差。
