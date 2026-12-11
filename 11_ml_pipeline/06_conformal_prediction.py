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
# <a id="conformal-prediction-for-uncertainty-aware-trading"></a>
#
# # 用保形预测衡量交易预测的不确定性
#
# **Docker 镜像**：`ml4t`
#
# **目的**：为 ETF 面板构建具有有限样本覆盖率
# 保证的预测区间。经典置信区间通常假设残差为高斯分布，保形预测（conformal prediction）只需要可交换性就能成立，自适应变体还可进一步放宽这一要求。
#
# **学习目标**
#
# - 在岭回归基础上实现拆分式保形预测（SC）
# - 用保形化分位数回归（CQR）构建自适应预测区间
# - 在 SC 基础上应用自适应保形推断（ACI），在线应对分布漂移
# - 分别按向前滚动折和已实现波动率三分位组检验覆盖率
# - 把区间宽度映射为仓位大小，为*第 19 章*作准备
#
# **书中对应内容**：第 11.5 节“量化预测不确定性”。
#
# **预备知识**
#
# - 第 7 章的 21 日前瞻收益标签，位于 `case_studies/etfs/labels/fwd_ret_21d.parquet`
# - 第 8 章的 ETF 特征，位于 `case_studies/etfs/features/financial.parquet`
# - `02_regularization_paths`（岭回归）、`05_shap_analysis`（模型可解释性）
#
# **后续应用**：*第 19 章*根据这些区间，在设定仓位时
# 计入预测不确定性。

# %% [markdown] tags=[]
# <a id="setup"></a>
#
# ## 准备工作

# %% tags=[]
# 中文说明
# 用保形预测衡量交易预测的不确定性：生成具有覆盖率保证的预测区间。
"""Conformal Prediction for Uncertainty-Aware Trading - generate prediction intervals with coverage guarantees."""

import hashlib
import inspect

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import sklearn
from IPython.display import Markdown, display
from sklearn.linear_model import QuantileRegressor, Ridge
from sklearn.preprocessing import StandardScaler

from data import load_macro
from utils.cv_splits import generate_cv_splits
from utils.modeling import (
    array_sha256,
    conformal_quantile,
    file_sha256,
    notebook_cache_signature,
)
from utils.paths import display_path, get_case_study_dir, get_chapter_dir, get_output_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_with_alt

# %% tags=["parameters"]
SEED = 42
MAX_SYMBOLS = 0
TRAIN_SUBSAMPLE = 0.25
RETRAIN = False
RIDGE_ALPHA = 1.0
TARGET_COVERAGE = 0.90
MAX_CV_FOLDS = 0
MAX_QR_SAMPLES = 20_000
ARTIFACT_TAG = ""

# %% tags=[]
RANDOM_SEED = SEED
set_global_seeds(SEED)

# %% tags=[]
MODELS_DIR = get_chapter_dir(11) / "models" / "06_conformal_prediction"
is_reduced_run = MAX_SYMBOLS > 0 or MAX_CV_FOLDS > 0
if is_reduced_run and not ARTIFACT_TAG:
    ARTIFACT_TAG = "_fast"

RESULTS_PATH = MODELS_DIR / f"conformal_results{ARTIFACT_TAG}.joblib"

# %% [markdown] tags=[]
# <a id="load-features-and-labels"></a>
#
# ## 载入特征与标签
#
# 载入第 8 章预计算的 ETF 特征和第 7 章的 21 日前瞻收益标签，与第 01–04 本笔记本使用相同的数据基础。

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

features_df = pl.read_parquet(FEATURES_PATH)
labels_df = pl.read_parquet(LABELS_PATH)

# %% tags=[]
TARGET_COL = "fwd_ret_21d"
ASSET_COL = "symbol"

# 从作出决策到标签完全兑现所需的交易日数。ACI 的在线反馈也要滞后相应数量的决策日。
LABEL_HORIZON_SESSIONS = 21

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
# <a id="walk-forward-cross-validation-setup"></a>
#
# ## 设置向前滚动交叉验证
#
# 从 `setup.yaml` 载入统一的向前滚动切分。为执行保形预测，每一折的训练集还要按 80/20 进一步分为模型训练集和校准集。
#
# <a id="subsampled-training-history-train_subsample"></a>
#
# ### 按日期抽取部分训练历史（`TRAIN_SUBSAMPLE`）
#
# 拟合三种保形方法（拆分式保形、CQR 和 ACI）之前，对每折训练历史按日期抽样，保留 `TRAIN_SUBSAMPLE` 参数声明的日期比例。笔记本开头的参数单元格给出本次运行实际采用的值。
#
# **为什么要抽样？** 保形化分位数回归需要求解一个线性规划，其运行时间与训练集大小呈 $O(n^3)$ 关系。若不按日期削减样本，在每个向前滚动折的完整 ETF 训练面板上拟合 CQR 将占去绝大部分时间。为确保公平比较，SC 和 ACI 使用相同的抽样比例，三种方法的训练集规模完全一致。
#
# **如果保留全部训练历史会怎样？** 根据构造，边际覆盖率对模型训练样本量较稳健，因为有效性取决于校准集与待预测数据的可交换性，而非训练集大小。可能有所缩小的是**区间宽度**。随着基础岭回归和分位数回归拟合更准确，下方列出的**三分位组条件覆盖率缺口**也有望收窄。可设置 `papermill -p TRAIN_SUBSAMPLE 1` 重新运行比较。

# %% tags=[]
splits = generate_cv_splits(df, case_study_id="etfs", label_buffer="21D", date_col="timestamp")

features_array = df.select(FEATURE_COLS).to_numpy()
target_array = df[TARGET_COL].to_numpy()
dates_np = df["timestamp"].to_numpy()

dated_splits = []
for s in splits:
    tr_start, tr_end = np.datetime64(s["train_start"]), np.datetime64(s["train_end"])
    te_start, te_end = np.datetime64(s["val_start"]), np.datetime64(s["val_end"])
    train_idx = np.where((dates_np >= tr_start) & (dates_np <= tr_end))[0]
    test_idx = np.where((dates_np >= te_start) & (dates_np <= te_end))[0]
    dated_splits.append((te_start, train_idx, test_idx))

# `generate_cv_splits` 从留出集边界向历史回溯，因此先返回最新的折。ACI 的 alpha 轨迹描述的是随时间变化的过程，所以这里将各折按时间升序排列。
cv_splits = [(tr, te) for _, tr, te in sorted(dated_splits, key=lambda s: s[0])]

if MAX_CV_FOLDS > 0 and len(cv_splits) > MAX_CV_FOLDS:
    cv_splits = cv_splits[:MAX_CV_FOLDS]

# 在每个折内对训练日期抽样。按该折的时间顺序位置设置随机数种子，使每一折的抽样结果都能独立复现，不依赖其之前曾运行多少折。
if TRAIN_SUBSAMPLE < 1.0:
    subsampled = []
    for fold_i, (tr_idx, te_idx) in enumerate(cv_splits):
        rng = np.random.RandomState(RANDOM_SEED + fold_i)
        train_dates = np.unique(dates_np[tr_idx])
        keep = rng.choice(train_dates, size=int(len(train_dates) * TRAIN_SUBSAMPLE), replace=False)
        tr_idx = tr_idx[np.isin(dates_np[tr_idx], keep)]
        subsampled.append((tr_idx, te_idx))
    cv_splits = subsampled

train_sizes = [len(tr) for tr, _ in cv_splits]
test_sizes = [len(te) for _, te in cv_splits]
if cv_splits:
    # 显示文字：`{len(cv_splits)}` 个向前滚动折，训练集大小 `{min(train_sizes):,}`–`{max(train_sizes):,}`，测试集大小 `{min(test_sizes):,}`–`{max(test_sizes):,}`
    print(
        f"{len(cv_splits)} walk-forward folds, train size "
        f"{min(train_sizes):,}–{max(train_sizes):,}, test size "
        f"{min(test_sizes):,}–{max(test_sizes):,}"
    )
else:
    # 显示文字：可用折数为 0：所有候选切分都未达到训练和测试样本量门槛
    print("0 walk-forward folds: every candidate split failed the train/test size gate")

# %% [markdown] tags=[]
# <a id="split-conformal-prediction"></a>
#
# ## 拆分式保形预测
#
# 拆分式保形方法把数据分成三组：
# 1. **训练集**：拟合基础模型
# 2. **校准集**：计算不一致性分数（残差）
# 3. **测试集**：生成预测区间
#
# 对回归任务，不一致性分数为残差的绝对值，即 $s_i = |y_i - \hat{y}_i|$。若要求覆盖水平为 $1 - \alpha$，就将校准分数从小到大排序，取第 $\lceil (n+1)(1-\alpha) \rceil$ 个构造区间。
#
# 只有严格按公式向上取整，才能得到覆盖保证。区间应使用实际观测到的校准分数，即排序后确切位于该名次的值。若分位数函数在相邻分数之间插值，区间就会稍窄；少掉的恰是向上取整为有限样本留出的余量。因此下面通过 `utils.modeling.conformal_quantile` 直接取相应秩。如果指定秩超过校准样本数，该函数返回无界区间：当分数少到不足以保证很高的覆盖率时，明确显示无界比直接拿手头的最大分数更诚实。


# %% tags=[]
def fit_split_conformal(X_train, y_train, X_cal, y_cal, ridge_alpha=RIDGE_ALPHA):
    # 中文说明
    # 拟合岭回归，并在留出的校准集上计算校准分数。
    #
    # 返回包含模型、标准化器及 calibration_scores 的字典。
    """Fit Ridge model and compute calibration scores on held-out set.

    Returns dict with model, scaler, and calibration_scores.
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_cal_scaled = scaler.transform(X_cal)

    model = Ridge(alpha=ridge_alpha, random_state=RANDOM_SEED)
    model.fit(X_train_scaled, y_train)

    y_cal_pred = model.predict(X_cal_scaled)
    cal_scores = np.abs(y_cal - y_cal_pred)
    return {"model": model, "scaler": scaler, "cal_scores": cal_scores}


# %% tags=[]
def predict_split_conformal(state, X, coverage=TARGET_COVERAGE):
    # 中文说明
    # 用已拟合的拆分式保形状态生成预测区间。
    #
    # 返回（y_pred、下界、上界）。
    """Generate prediction intervals from a fitted split-conformal state.

    Returns (y_pred, lower, upper).
    """
    X_scaled = state["scaler"].transform(X)
    y_pred = state["model"].predict(X_scaled)

    q = conformal_quantile(state["cal_scores"], coverage)

    return y_pred, y_pred - q, y_pred + q


# %% [markdown] tags=[]
# <a id="conformalized-quantile-regression-cqr"></a>
#
# ## 保形化分位数回归（CQR）
#
# CQR 能产生**自适应区间**，在波动较大的时期变宽。先分别训练下界与上界分位数回归模型，再以保形校准修正其覆盖偏差。
#
# CQR 的不一致性分数为：$s_i = \max(\hat{q}_{\alpha/2}(x_i) - y_i, \; y_i - \hat{q}_{1-\alpha/2}(x_i))$
#
# QuantileRegressor 的子样本上限（线性规划求解器复杂度为 O(n^3)）


# %% tags=[]
def fit_cqr(X_train, y_train, X_cal, y_cal, coverage=TARGET_COVERAGE):
    # 中文说明
    # 拟合 CQR 分位数模型，计算校准修正量。
    #
    # 返回包含 model_lo、model_hi、标准化器和 cal_adj 的字典。
    """Fit CQR quantile models and compute calibration adjustment.

    Returns dict with model_lo, model_hi, scaler, and cal_adj.
    """
    alpha = (1 - coverage) / 2

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_cal_scaled = scaler.transform(X_cal)

    # 为 QuantileRegressor 抽取子样本（线性规划求解器复杂度为 O(n^3)）
    if len(X_train_scaled) > MAX_QR_SAMPLES:
        rng = np.random.RandomState(RANDOM_SEED)
        idx = rng.choice(len(X_train_scaled), MAX_QR_SAMPLES, replace=False)
        X_qr, y_qr = X_train_scaled[idx], y_train[idx]
    else:
        X_qr, y_qr = X_train_scaled, y_train

    model_lo = QuantileRegressor(quantile=alpha, alpha=0.01, solver="highs")
    model_hi = QuantileRegressor(quantile=1 - alpha, alpha=0.01, solver="highs")
    model_lo.fit(X_qr, y_qr)
    model_hi.fit(X_qr, y_qr)

    # 在校准集上计算 CQR 不一致性分数
    q_lower_cal = model_lo.predict(X_cal_scaled)
    q_upper_cal = model_hi.predict(X_cal_scaled)
    scores = np.maximum(q_lower_cal - y_cal, y_cal - q_upper_cal)

    cal_adj = conformal_quantile(scores, coverage)

    return {"model_lo": model_lo, "model_hi": model_hi, "scaler": scaler, "cal_adj": cal_adj}


# %% tags=[]
def predict_cqr(state, X):
    # 中文说明
    # 生成经过校准的 CQR 预测区间。
    #
    # 返回（y_pred、下界、上界）。
    """Generate calibrated CQR prediction intervals.

    Returns (y_pred, lower, upper).
    """
    X_scaled = state["scaler"].transform(X)
    q_lower = state["model_lo"].predict(X_scaled)
    q_upper = state["model_hi"].predict(X_scaled)
    y_pred = (q_lower + q_upper) / 2
    return y_pred, q_lower - state["cal_adj"], q_upper + state["cal_adj"]


# %% [markdown] tags=[]
# <a id="adaptive-conformal-inference-aci"></a>
#
# ## 自适应保形推断（ACI）
#
# 标准保形预测假设观测之间可交换。数据分布随时间漂移时，这一条件会失效，金融市场正是如此。ACI 通过**在线更新**未覆盖率来应对：
#
# $$\hat{\alpha}_{t+1} = \hat{\alpha}_t + \gamma \cdot (\alpha_{\text{target}} - \mathbf{1}\{y_t \notin C_t\})$$
#
# 其中，$\gamma$ 控制适应速度，步长越大，跟踪结构变化越快，但更新之间的覆盖率更不平稳。$\hat{\alpha}_t$ 是自适应未覆盖率，通过截断使它不碰到零和一，以保持区间有限。$\alpha_{\text{target}}$ 是名义未覆盖率，即 `1 - TARGET_COVERAGE`。下面的 `predict_aci_adaptive` 接受参数 $\gamma$ 并声明其默认值。若落在区间外，指示量为 1，$\hat{\alpha}_t$ 就**下降**；较低的未覆盖率对应更高的残差分位数，所以下一次区间变宽。若落在区间内，则指示量为 0，$\hat{\alpha}_t$ 增大，区间收紧。覆盖不足会使区间加宽，持续覆盖过多则使区间收窄。
#
# ACI 通过 `fit_split_conformal` 复用拆分式保形的基础模型和校准分数，只有预测步骤不同。
#
# <a id="what-online-means-on-a-cross-sectional-panel"></a>
#
# ### 横截面面板上的“在线”指什么
#
# 上述更新式是按一个标量序列写的：先观察 $y_t$，再前进到 $t+1$。这里的测试集是**面板**：每个决策日同时给全部 99 只 ETF 排名，标签是**21 日前瞻收益**。这引出了两条规则，限定了循环在每步能看到什么：
#
# 1. **同一决策日的全部资产共用一个 $\hat{\alpha}_t$。** 在日期 $d$ 对各 ETF 作预测时，没有一只的结果已知。如果同日逐只更新 alpha，就会让一只 ETF 的实际收益决定同一时间戳另一只 ETF 的区间。
# 2. **结果要在决策日后 21 个交易日才能观察。** 日期 $d$ 所标的收益要到 $d + 21$ 才能知道。提前反馈都会造成前视偏差，无论这段循环看起来多么“在线”。
#
# 因此反馈必须*延迟*。在决策日 $d_i$ 先按当前 alpha 构造区间，再使用日期 $d_{i-21}$ 刚刚兑现的结果，以该日期的未覆盖率更新 alpha。每天是一次在线迭代，单观测指示量推广为该日横截面的未覆盖比例。每折前 21 个决策日没有标签兑现，因此始终使用目标 alpha。这段预热是方法在该应用中的真实特性。


# %% tags=[]
def predict_aci_adaptive(
    state,
    X,
    y_true,
    dates,
    coverage=TARGET_COVERAGE,
    gamma=0.01,
    delay_sessions=LABEL_HORIZON_SESSIONS,
):
    # 中文说明
    # 使用按时间戳延迟反馈、在线更新的 alpha 生成 ACI 区间。
    #
    # 复用 fit_split_conformal() 的校准分数。每个决策时间戳只有一个 alpha，各资产均以尚未观察结果的同一状态构造区间；只有标签已完全兑现的时间戳（提前 `delay_sessions`）才能更新 alpha。
    #
    # 返回（y_pred、下界、上界、alpha_history）。
    """Generate ACI intervals with delayed, timestamp-level online alpha updates.

    Uses calibration scores from fit_split_conformal(). One alpha per decision
    timestamp: every asset at a timestamp is priced from the same pre-outcome
    state, and alpha is updated only from timestamps whose labels have resolved
    (`delay_sessions` earlier).

    Returns (y_pred, lower, upper, alpha_history).
    """
    target_alpha = 1 - coverage
    X_scaled = state["scaler"].transform(X)
    y_pred = state["model"].predict(X_scaled)

    lower = np.zeros(len(y_pred))
    upper = np.zeros(len(y_pred))

    decision_dates = np.unique(dates)
    rows_on_date = [np.where(dates == d)[0] for d in decision_dates]

    alpha_t = target_alpha
    alpha_history = [alpha_t]

    for i, rows in enumerate(rows_on_date):
        # 使用当前尚未观察结果的 alpha 为整个横截面计算区间。
        q = conformal_quantile(state["cal_scores"], 1 - alpha_t)
        lower[rows] = y_pred[rows] - q
        upper[rows] = y_pred[rows] + q

        # 反馈在今天获得完整 21 日标签的历史决策日。
        resolved = i - delay_sessions
        if resolved >= 0:
            r = rows_on_date[resolved]
            miss_rate = float(np.mean((y_true[r] < lower[r]) | (y_true[r] > upper[r])))
            alpha_t = float(np.clip(alpha_t + gamma * (target_alpha - miss_rate), 0.001, 0.999))
        alpha_history.append(alpha_t)

    return y_pred, lower, upper, alpha_history


# %% [markdown] tags=[]
# <a id="run-conformal-evaluation"></a>
#
# ## 运行保形预测评估
#
# 在所有向前滚动折评估三种方法（SC、CQR、ACI）。每折内，训练集按 80/20 分成模型训练与校准两个子集。


# %% tags=[]
def run_conformal_evaluation(features, targets, cv_splits, dates, coverage=TARGET_COVERAGE):
    # 中文说明
    # 在各向前滚动折评估 SC、CQR 和 ACI。
    """Evaluate SC, CQR, and ACI across walk-forward folds."""
    results = {
        "sc": {"covered": [], "widths": [], "fold_coverage": []},
        "cqr": {"covered": [], "widths": [], "fold_coverage": []},
        "aci": {"covered": [], "widths": [], "fold_coverage": [], "alpha_histories": []},
        # 在计算 `covered` 的同一次循环内同步记录每条预测的实际收益绝对值，以便
        # 条件覆盖率分析逐行对齐。若在事后根据各折切分重建，折顺序一变，就可能无声错位。
        # from cv_splits afterwards misaligns silently when the fold order changes.
        "vol_proxy": [],
        "fold_stats": [],
    }

    for fold_i, (train_idx, test_idx) in enumerate(cv_splits):
        X_all_train = features[train_idx]
        y_all_train = targets[train_idx]
        X_test = features[test_idx]
        y_test = targets[test_idx]

        # 剔除含 NaN 的行
        valid_train = ~np.isnan(X_all_train).any(axis=1) & ~np.isnan(y_all_train)
        valid_test = ~np.isnan(X_test).any(axis=1) & ~np.isnan(y_test)
        X_all_train, y_all_train = X_all_train[valid_train], y_all_train[valid_train]
        X_test, y_test = X_test[valid_test], y_test[valid_test]

        if len(X_all_train) < 100 or len(X_test) < 20:
            continue

        # 按 80/20 划分训练集和校准集
        n_train = int(len(X_all_train) * 0.8)
        X_train, X_cal = X_all_train[:n_train], X_all_train[n_train:]
        y_train, y_cal = y_all_train[:n_train], y_all_train[n_train:]

        # 拆分式保形预测
        sc_state = fit_split_conformal(X_train, y_train, X_cal, y_cal)
        _, sc_lo, sc_hi = predict_split_conformal(sc_state, X_test, coverage=coverage)
        sc_covered = (y_test >= sc_lo) & (y_test <= sc_hi)
        results["sc"]["covered"].extend(sc_covered.tolist())
        results["sc"]["widths"].extend((sc_hi - sc_lo).tolist())
        results["sc"]["fold_coverage"].append(np.mean(sc_covered))

        # CQR
        cqr_state = fit_cqr(X_train, y_train, X_cal, y_cal, coverage=coverage)
        _, cqr_lo, cqr_hi = predict_cqr(cqr_state, X_test)
        cqr_covered = (y_test >= cqr_lo) & (y_test <= cqr_hi)
        results["cqr"]["covered"].extend(cqr_covered.tolist())
        results["cqr"]["widths"].extend((cqr_hi - cqr_lo).tolist())
        results["cqr"]["fold_coverage"].append(np.mean(cqr_covered))

        # ACI（复用拆分式保形的拟合结果）
        fold_dates = dates[test_idx][valid_test]
        aci_state = fit_split_conformal(X_train, y_train, X_cal, y_cal)
        _, aci_lo, aci_hi, alpha_hist = predict_aci_adaptive(
            aci_state, X_test, y_test, fold_dates, coverage=coverage
        )
        aci_covered = (y_test >= aci_lo) & (y_test <= aci_hi)
        results["aci"]["covered"].extend(aci_covered.tolist())
        results["aci"]["widths"].extend((aci_hi - aci_lo).tolist())
        results["aci"]["fold_coverage"].append(np.mean(aci_covered))
        results["aci"]["alpha_histories"].append(alpha_hist)
        results["vol_proxy"].extend(np.abs(y_test).tolist())
        results["fold_stats"].append(
            {
                "fold": fold_i + 1,
                "start": np.datetime_as_string(fold_dates.min(), unit="D"),
                "end": np.datetime_as_string(fold_dates.max(), unit="D"),
                "sc_width_mean": float(np.mean(sc_hi - sc_lo)),
                "cqr_width_mean": float(np.mean(cqr_hi - cqr_lo)),
                "aci_width_mean": float(np.mean(aci_hi - aci_lo)),
            }
        )

        # 显示文字：第 `{fold_i + 1}` 折：SC=`{np.mean(sc_covered):.1%}`，CQR=`{np.mean(cqr_covered):.1%}`，ACI=`{np.mean(aci_covered):.1%}`
        print(
            f"Fold {fold_i + 1}: SC={np.mean(sc_covered):.1%}, "
            f"CQR={np.mean(cqr_covered):.1%}, ACI={np.mean(aci_covered):.1%}"
        )

    return results


# %% [markdown] tags=[]
# 将拟合结果缓存起来，再次阅读笔记本时便不必在每折重训三种方法。缓存按什么条件失效，决定了这项便利是否会成为风险。若只检查文件存在，修改下方代码后，页面会在新源码下面继续展示旧结果，下游却无法察觉：来源标记把这份 `.py` 与其 `.ipynb` 绑定，而修改并重新运行后，两者的标记都显示为当前版本。因此，缓存签名包含笔记本自身源码、两份输入文件、确切的清洗后数组和会改变拟合的设置；签名不符就重新拟合。


# %% tags=[]
CACHE_SIGNATURE = notebook_cache_signature(
    get_chapter_dir(11) / "06_conformal_prediction.py",
    inputs={
        "features_file": file_sha256(FEATURES_PATH),
        "labels_file": file_sha256(LABELS_PATH),
        "features_array": array_sha256(features_array),
        "target_array": array_sha256(target_array),
        "dates": array_sha256(dates_np),
        "cv_splits": array_sha256(
            np.concatenate([np.concatenate([tr, [-1], te, [-2]]) for tr, te in cv_splits]).astype(
                np.int64
            )
        ),
    },
    settings={
        "seed": SEED,
        "ridge_alpha": RIDGE_ALPHA,
        "target_coverage": TARGET_COVERAGE,
        "max_qr_samples": MAX_QR_SAMPLES,
        # 上方的源码摘要只覆盖本笔记本，不覆盖它导入的模块；若不额外检查，共用的秩选择方法或估计器即使发生变化，签名也不会变，旧结果仍会留在页面上。
        "conformal_quantile_source": hashlib.sha256(
            inspect.getsource(conformal_quantile).encode()
        ).hexdigest(),
        "splitter_source": hashlib.sha256(
            inspect.getsource(generate_cv_splits).encode()
        ).hexdigest(),
        "versions": {
            "numpy": np.__version__,
            "polars": pl.__version__,
            "scikit_learn": sklearn.__version__,
        },
    },
)


# %% tags=[]
def _cache_is_usable(cached: dict) -> tuple[bool, str]:
    # 中文说明
    # 检查载入的缓存是否由当前代码、当前输入及当前规模生成。
    """Whether a loaded cache was produced by this code, on these inputs, at this scale."""
    if cached.get("cache_signature") != CACHE_SIGNATURE:
        return False, "the notebook source, its inputs or its settings changed"
    if len(cached.get("fold_stats", [])) < len(cv_splits):
        return False, "it holds fewer folds than this run evaluates"
    return True, ""


NEED_TRAINING = RETRAIN or not RESULTS_PATH.exists()
if not NEED_TRAINING:
    conformal_results = joblib.load(RESULTS_PATH)
    usable, reason = _cache_is_usable(conformal_results)
    if not usable:
        # 显示文字：重新拟合：`{display_path(RESULTS_PATH)}` 处的缓存已过时，原因是 `{reason}`。
        print(f"Refitting: cached results at {display_path(RESULTS_PATH)} are stale - {reason}.")
        NEED_TRAINING = True

if NEED_TRAINING:
    conformal_results = run_conformal_evaluation(
        features_array, target_array, cv_splits, dates_np, coverage=TARGET_COVERAGE
    )
    conformal_results["cache_signature"] = CACHE_SIGNATURE

# %% [markdown] tags=[]
# <a id="calibration-analysis"></a>
#
# ## 校准分析
#
# 校准良好的保形预测器应当使实际覆盖率接近目标。下面比较三种方法在各折上的结果。


# %% tags=[]
def compute_calibration_metrics(results: dict) -> pl.DataFrame:
    # 中文说明
    # 为每种方法计算校准指标。
    """Compute calibration metrics for each method."""
    rows = []
    for method in ["sc", "cqr", "aci"]:
        data = results[method]
        if not data["covered"]:
            continue
        actual = np.mean(data["covered"])
        fold_coverages = data["fold_coverage"]
        rows.append(
            {
                "method": {"sc": "Split-Conformal", "cqr": "CQR", "aci": "ACI"}[method],
                "actual_coverage": actual,
                # 按配置的目标计算，不能写死为 0.9；否则用其他覆盖水平运行时，仍会报告与 90% 的差距。
                "coverage_gap": actual - TARGET_COVERAGE,
                "mean_width": np.mean(data["widths"]),
                "std_width": np.std(data["widths"]),
                "fold_std": np.std(fold_coverages),
                "n_folds": len(fold_coverages),
                "n_predictions": len(data["covered"]),
            }
        )
    return pl.DataFrame(rows)


calibration_metrics = compute_calibration_metrics(conformal_results)

# %% [markdown] tags=[]
# <a id="calibration-metrics-at-the-target-coverage-level"></a>
#
# ### 目标覆盖水平下的校准指标

# %% tags=[]
calibration_metrics

# %% [markdown] tags=[]
# **如何读表。** 其中四列分别回答不同问题，三种方法在这四列上的次序也不相同。
#
# `coverage_gap` 是与目标值的差距。违反可交换性通常会导致覆盖不足：用非平稳收益做向前滚动验证，恰好无法满足边际覆盖保证所需的这一假设。
#
# `mean_width` 表示为获得覆盖率而付出的区间宽度。拆分式保形在每折内使用固定宽度，无论某观测自身的不确定性高低，都承担相同代价。CQR 为每条观测确定宽度，因此可能用更窄的区间取得同样覆盖。ACI 则在每个决策日统一调整整个横截面的宽度，对之前日期已经实现的结果作出反应。
#
# `std_width` 表示一种方法在多大程度上容许宽度变化，`fold_std` 表示它的覆盖率在各折间有多稳定。两者存在取舍：区间宽度固定，遇到状态变化便无法用宽度吸收冲击，只好让覆盖率波动。
#
# ACI 的反馈按构造会落后 21 个交易日，因为标签要到那时才兑现。因此只有慢于标签期限的漂移才可能被跟踪，调整步长也消除不了这一点。滞后来自交易问题自身。
#
# 在相信三种方法的边际覆盖率之前，应先读下方的条件覆盖率表。边际数值掩盖的失效模式，比三者之间的分数差别更重要。


# %% tags=["results"]
_cal = {row["method"]: row for row in calibration_metrics.iter_rows(named=True)}
_closest = min(_cal.values(), key=lambda r: abs(r["coverage_gap"]))["method"]
_steadiest = min(_cal.values(), key=lambda r: r["fold_std"])["method"]
_widest = max(_cal.values(), key=lambda r: r["mean_width"])["method"]
_cqr, _sc = _cal["CQR"], _cal["Split-Conformal"]
_lines = [
    f"- Closest to the {TARGET_COVERAGE:.0%} target on pooled coverage: **{_closest}**",
    f"- Steadiest coverage from fold to fold: **{_steadiest}**",
    f"- Widest intervals on average: **{_widest}**",
]
if _closest == _steadiest == _widest:
    _lines.append(
        f"- All three are **{_closest}**, which is the trade in one method: it holds "
        "coverage nearest and steadiest by keeping its intervals open."
    )
_covers_more = _cqr["actual_coverage"] > _sc["actual_coverage"]
_is_narrower = _cqr["mean_width"] < _sc["mean_width"]
_verdict = {
    (True, True): "Higher coverage and narrower intervals at once, which is what setting "
    "the width per observation can buy.",
    (True, False): "Higher coverage, but paid for in width, so on this run the per-"
    "observation width is not free.",
    (False, True): "Narrower intervals, but at lower coverage, so on this run the "
    "adaptivity trades coverage away rather than buying it.",
    (False, False): "Lower coverage and wider intervals, so on this run the per-"
    "observation width bought nothing.",
}[(_covers_more, _is_narrower)]
_lines.append(
    f"- CQR reaches {_cqr['actual_coverage']:.1%} coverage at mean width "
    f"{_cqr['mean_width']:.3f}, against split conformal's {_sc['actual_coverage']:.1%} at "
    f"{_sc['mean_width']:.3f}. {_verdict}"
)
display(Markdown("\n".join(_lines)))

# %% [markdown] tags=[]
# <a id="calibration-and-rolling-coverage-figure"></a>
#
# ## 校准与滚动覆盖率图
#
# 图分两部分：一幅将各方法汇总后的覆盖率与目标比较，另一幅按折比较同样三种方法。

# %% tags=[]
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# 图（a）：校准柱形图
methods = calibration_metrics["method"].to_list()
coverages = calibration_metrics["actual_coverage"].to_list()
colors = [COLORS["blue"], COLORS["amber"], COLORS["copper"]]

ax = axes[0]
bars = ax.bar(methods, coverages, color=colors, width=0.5, edgecolor="white")
# 显示文字：目标（`{TARGET_COVERAGE:.0%}`）
ax.axhline(
    y=TARGET_COVERAGE,
    color="gray",
    linestyle="--",
    linewidth=1,
    label=f"Target ({TARGET_COVERAGE:.0%})",
)
# 显示文字：实际覆盖率
ax.set_ylabel("Actual Coverage")
ax.set_ylim(0.8, 1.0)
# 显示文字：各方法汇总后的覆盖率
ax.set_title("Pooled coverage by method")
# 图例置于任何底角都会挡住柱形，难以辨读
ax.legend(loc="upper left")

for bar, cov in zip(bars, coverages, strict=True):
    ax.text(bar.get_x() + bar.get_width() / 2, cov + 0.003, f"{cov:.1%}", ha="center", fontsize=9)

# 图（b）：逐折滚动覆盖率
ax = axes[1]
linestyles = ["-", "--", "-."]
for (method, label, color), ls in zip(
    [
        ("sc", "Split-Conformal", colors[0]),
        ("cqr", "CQR", colors[1]),
        ("aci", "ACI", colors[2]),
    ],
    linestyles,
    strict=True,
):
    fold_cov = conformal_results[method]["fold_coverage"]
    ax.plot(
        range(1, len(fold_cov) + 1),
        fold_cov,
        "o",
        label=label,
        color=color,
        markersize=4,
        linestyle=ls,
    )

ax.axhline(y=TARGET_COVERAGE, color="gray", linestyle="--", linewidth=1)
ax.set_xlabel("Fold")
ax.set_ylabel("Coverage")
ax.set_ylim(0.5, 1.0)
# 显示文字：各折覆盖率
ax.set_title("Coverage by fold")
ax.legend(loc="lower right", fontsize=8)

# 显示文字：保形区间的覆盖率与目标对照：全体汇总及逐折结果
fig.suptitle("Conformal coverage against the target, pooled and by fold")
# 显示文字：左图每种方法一根柱，表示汇总覆盖率，柱上标注具体值，虚线是目标。右图按向前滚动折绘出三种方法的覆盖率，沿用同一条目标线。
show_with_alt(
    fig,
    "Two panels. Left: pooled coverage as a bar per method, labelled with its value, "
    "against a dashed line at the target level. Right: coverage per walk-forward fold "
    "for the same three methods, against the same target line.",
)

# %% [markdown] tags=[]
# <a id="multi-level-calibration"></a>
#
# ## 多目标水平下的校准
#
# 对 `target_levels` 中在单位区间等距设置的九个目标水平，将目标覆盖率与实际覆盖率对照。校准良好的方法应沿对角线变化。

# %% tags=[]
target_levels = np.arange(0.1, 1.0, 0.1)
empirical_coverage = {lvl: [] for lvl in target_levels}

for train_idx, test_idx in cv_splits:
    X_tr_all, y_tr_all = features_array[train_idx], target_array[train_idx]
    X_te, y_te = features_array[test_idx], target_array[test_idx]
    valid_tr = ~np.isnan(X_tr_all).any(axis=1) & ~np.isnan(y_tr_all)
    valid_te = ~np.isnan(X_te).any(axis=1) & ~np.isnan(y_te)
    X_tr_all, y_tr_all = X_tr_all[valid_tr], y_tr_all[valid_tr]
    X_te, y_te = X_te[valid_te], y_te[valid_te]
    if len(X_tr_all) < 100 or len(X_te) < 20:
        continue
    n_tr = int(len(X_tr_all) * 0.8)
    sc_state = fit_split_conformal(
        X_tr_all[:n_tr], y_tr_all[:n_tr], X_tr_all[n_tr:], y_tr_all[n_tr:]
    )
    for lvl in target_levels:
        _, lo, hi = predict_split_conformal(sc_state, X_te, coverage=lvl)
        empirical_coverage[lvl].append(((y_te >= lo) & (y_te <= hi)).mean())

mean_emp = [np.mean(empirical_coverage[lvl]) for lvl in target_levels]

# %% [markdown] tags=[]
# 将多个覆盖水平的校准曲线存至磁盘，下游分析即可直接读取，无需重跑各折。

# %% tags=[]
CALIB_OUTPUT_PATH = get_output_dir(11, "06_conformal_prediction") / "calibration.parquet"
pl.DataFrame(
    {
        "target_coverage": np.asarray(target_levels, dtype=float),
        "empirical_coverage": np.asarray(mean_emp, dtype=float),
    }
).write_parquet(CALIB_OUTPUT_PATH)
# 显示文字：校准曲线已保存至 `{display_path(CALIB_OUTPUT_PATH)}`
print(f"Saved calibration curve to {display_path(CALIB_OUTPUT_PATH)}")

# %% tags=[]
fig, ax = plt.subplots(figsize=(6, 6))
# 显示文字：完全校准
ax.plot([0, 1], [0, 1], ls="--", color="grey", label="Perfect calibration")
ax.plot(target_levels, mean_emp, "o-", markersize=6, lw=2, label="Split-Conformal")
# 显示文字：目标覆盖水平
ax.set_xlabel("Target Coverage Level")
# 显示文字：实际覆盖率
ax.set_ylabel("Empirical Coverage")
# 显示文字：九个目标水平上的实际覆盖率与目标覆盖率
ax.set_title("Empirical against target coverage, across nine levels")
ax.legend()
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
# 显示文字：拆分式保形在九个目标水平上的实际覆盖率与目标值对照，参照线为完全校准的对角线。
show_with_alt(
    fig,
    "Empirical coverage against the requested target level for split conformal, over "
    "nine levels, drawn against the diagonal of perfect calibration.",
)

# %% [markdown] tags=[]
# **如何读图。** 点在对角线上方表示覆盖偏保守，区间宽于达到该目标所需的宽度；点在下方表示覆盖不足。此处曲线位于对角线下方，这正是可以预期的方向：有限样本保证以可交换性为前提，而对非平稳收益做向前滚动验证会破坏它。CQR 和 ACI 尝试应对这一违背，代价则列在上表中。

# %% [markdown] tags=[]
# <a id="aci-adaptation-dynamics"></a>
#
# ## ACI 的动态适应过程
#
# 当 21 个交易日前的标签兑现时，ACI 在本决策日更新一次 $\alpha_t$。如果对应历史区间覆盖不足，$\alpha_t$ 会**下降**，提高残差分位数，使后续区间变宽。若覆盖过多，$\alpha_t$ 则上升，区间收紧。因此，下方轨迹是对滞后 21 个交易日的覆盖率所作的反应，当时实际可用的反馈就只有这么多。

# %% tags=[]
# 显示最后一折的 ACI alpha 历史
if conformal_results["aci"]["alpha_histories"]:
    last_alpha = conformal_results["aci"]["alpha_histories"][-1]

    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(last_alpha, linewidth=0.8, color=COLORS["copper"])
    target_alpha = 1 - TARGET_COVERAGE
    # 显示文字：目标 alpha（`{target_alpha:.2f}`）
    ax.axhline(
        y=target_alpha,
        color="gray",
        linestyle="--",
        label=f"Target alpha ({target_alpha:.2f})",
    )
    # 显示文字：决策日期（折内索引）
    ax.set_xlabel("Decision date (index within fold)")
    # 显示文字：Alpha（未覆盖率）
    ax.set_ylabel("Alpha (miscoverage rate)")
    # 显示文字：同一折各决策日上的自适应 alpha
    ax.set_title("Adaptive alpha across one fold's decision dates")
    ax.legend()
    # 显示文字：最近一折各决策日的 ACI 未覆盖率参数 alpha，虚线为目标未覆盖率。
    show_with_alt(
        fig,
        "The ACI miscoverage rate alpha over the decision dates of the most recent fold, "
        "against a dashed line at the target miscoverage rate.",
    )

    # 显示文字：Alpha 范围：[`{min(last_alpha):.4f}`, `{max(last_alpha):.4f}`]
    print(f"Alpha range: [{min(last_alpha):.4f}, {max(last_alpha):.4f}]")
    # 显示文字：平均 alpha：`{np.mean(last_alpha):.4f}`（目标：`{target_alpha:.2f}`）
    print(f"Mean alpha: {np.mean(last_alpha):.4f} (target: {target_alpha:.2f})")

# %% [markdown] tags=[]
# **如何读图。** 只有当标签刚兑现的历史日期覆盖过多时，轨迹才上升；只有漏得太多时才下降。因此它记录的是该折的实际覆盖情况，滞后一个标签期限。水平和方向含义不同：alpha 会停留在所选校准分位数能够提供目标未覆盖率的位置，无须等于名义 alpha。如果路径离开目标线后长期停在那里，说明要达到所要求的覆盖率，汇总的校准分数需要这么大的调整，并不代表区间此时仍在漏失。

# %% [markdown] tags=[]
# <a id="interval-width-comparison"></a>
#
# ## 比较区间宽度
#
# CQR 应产生**自适应**区间，市况波动时变宽、平静时变窄；拆分式保形在每折内生成固定宽度的区间。

# %% tags=[]
fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)

for ax, (method, label, color) in zip(
    axes,
    [
        ("sc", "Split-Conformal", COLORS["blue"]),
        ("cqr", "CQR", COLORS["amber"]),
        ("aci", "ACI", COLORS["copper"]),
    ],
    strict=True,
):
    widths = conformal_results[method]["widths"]
    edges = np.linspace(min(widths), max(widths), 31)
    ax.hist(widths, bins=edges, color=color, alpha=0.7, edgecolor="white")
    ax.axvline(np.mean(widths), color="black", linestyle="--", linewidth=1)
    # 显示文字：区间宽度
    ax.set_xlabel("Interval Width")
    # 均值和离散程度已列在上方的宽度表中，下面的虚线也标出了均值；标题若再重复数值，读者还得回头逐一核对。
    ax.set_title(label)

# 显示文字：频数
axes[0].set_ylabel("Frequency")
# 显示文字：各方法的区间宽度分布
fig.suptitle("Interval width distribution by method")
# 显示文字：三个直方图分别显示三种方法的预测区间宽度，共用频数纵轴，但各有独立的宽度横轴，每幅以虚线标出自己的平均宽度。
show_with_alt(
    fig,
    "Three histograms of prediction-interval width, one per method, on a shared "
    "vertical scale but each on its own width axis, each with a dashed line at its own "
    "mean width.",
)

# %% [markdown] tags=[]
# **如何读图。** 拆分式保形每折宽度固定，因此只出现少数几个尖峰，整幅图中的离散完全来自折间差异。CQR 和 ACI 为各观测产生可变宽度，分布因而更连续。三幅图没有共用宽度横轴，宜比较各自形状，再从上方宽度表读取绝对水平。

# %% [markdown] tags=[]
# <a id="figure-interval-width-dynamics-with-vix-overlay"></a>
#
# ## 图解区间宽度的变化，并叠加 VIX
#
# CQR 的主要优势是宽度能适应环境。下面沿时间比较各折的平均区间宽度，并叠加 VIX，观察压力期宽度是否扩大。

# %% tags=[]
# 放在同一单元格：若第二纵轴在后面的单元格才建立，内联绘图后端会提前输出一张未完成的图。
fold_stats = conformal_results.get("fold_stats", [])
if fold_stats:
    width_df = pl.DataFrame(fold_stats).sort("fold")
    plot_dates = pd.to_datetime(width_df["end"].to_list())
    sc_width_bps = width_df["sc_width_mean"].to_numpy() * 1e4
    cqr_width_bps = width_df["cqr_width_mean"].to_numpy() * 1e4

    fig, ax1 = plt.subplots(figsize=(11, 5))
    # 两条序列都逐折绘制。以前将拆分式保形画成所有折总平均处的一条水平线，而线是否平坦恰恰是待检验的说法；那样图形无法回答问题，读者只能相信图注。
    # 显示文字：CQR 宽度（折内平均）
    ax1.plot(
        plot_dates, cqr_width_bps, "o-", color=COLORS["amber"], lw=2, label="CQR width (fold mean)"
    )
    # 显示文字：拆分式保形宽度（折内平均）
    ax1.plot(
        plot_dates,
        sc_width_bps,
        "s-",
        color=COLORS["blue"],
        lw=1.5,
        label="Split-conformal width (fold mean)",
    )
    # 显示文字：折结束日期
    ax1.set_xlabel("Fold End Date")
    # 显示文字：区间宽度（基点）
    ax1.set_ylabel("Interval Width (bps)")

    # 获取要叠加的 VIX（若 FRED 不可用，改用收益绝对值作为波动率代理）。
    vol_label = "VIX"
    try:
        vix_df = load_macro(series=["vixcls"]).filter(pl.col("vixcls").is_not_null())
        vix_close = vix_df.to_pandas().set_index("timestamp")["vixcls"]
        vix_close.index = pd.to_datetime(vix_close.index).tz_localize(None)
        if vix_close.empty:
            raise ValueError("no VIX observations in FRED macro panel")
        vol_series = vix_close.reindex(plot_dates, method="ffill")
    except Exception as exc:
        proxy = (
            df.group_by("timestamp")
            .agg(pl.col(TARGET_COL).abs().mean().alias("vol_proxy"))
            .sort("timestamp")
            .to_pandas()
            .set_index("timestamp")["vol_proxy"]
        )
        proxy.index = pd.to_datetime(proxy.index).tz_localize(None)
        vol_series = proxy.reindex(plot_dates, method="ffill")
        vol_label = "Volatility Proxy"
        # 显示文字：VIX 不可用（`{exc}`），改用收益绝对值作为波动率代理。
        print(f"VIX unavailable ({exc}); using |return| volatility proxy.")

    # 将 VIX 叠加到第二纵轴并完成绘图。
    ax2 = ax1.twinx()
    ax2.plot(
        plot_dates, vol_series.values, color=COLORS["neutral"], lw=1.6, alpha=0.75, label=vol_label
    )
    high_vol = vol_series >= vol_series.quantile(0.75)
    ax2.fill_between(
        plot_dates,
        0,
        vol_series.values,
        where=high_vol.values,
        color=COLORS["neutral"],
        alpha=0.12,
        step="mid",
    )
    ax2.set_ylabel(vol_label)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=False)

    # 显示文字：各折区间宽度与叠加的波动率指标
    ax1.set_title("Fold-to-fold interval width against the volatility overlay")
    # 显示文字：左轴绘制 CQR 和拆分式保形的各折平均宽度，横轴是折结束日期。右轴绘制波动率序列，并将最高四分位区间标为阴影。
    show_with_alt(
        fig,
        "Fold-mean interval width for CQR and for split conformal against fold end date "
        "on the left axis, with a volatility series on a right axis and its top quartile "
        "shaded.",
    )

# %% [markdown] tags=[]
# **如何读图。** CQR 按观测设定宽度，因此折内均值可随叠加的波动率序列变化。拆分式保形依据同一岭回归模型的校准残差，在每折取一个固定宽度，所以可变动的余地较少。两条线是否确实朝预期方向分开，要由图来回答。如果宽度能随波动上升，区间才适合辅助仓位配置。如果不能，边际覆盖率看起来很好，区间却可能在最需要时失效。

# %% [markdown] tags=[]
# <a id="conditional-coverage-volatility-stratification"></a>
#
# ## 条件覆盖率：按波动率分层
#
# 边际覆盖率可能掩盖条件覆盖失效。若在高波动时期区间过窄，模型就会恰好在最需要衡量不确定性时覆盖不足。这里按已实现波动的代理（收益绝对值）分为三个等频组，分别计算覆盖率。

# %% tags=[]
# 收益绝对值已在每折的循环内与 `covered` 同时记录，因此逐行对齐。
vol_arr = np.array(conformal_results["vol_proxy"])
n_covered = len(conformal_results["sc"]["covered"])
assert len(vol_arr) == n_covered, (
    f"vol_proxy ({len(vol_arr):,}) and covered ({n_covered:,}) disagree, so the two were "
    "not recorded in the same pass over the folds. The cache signature above should have "
    f"caught that; if this fires, delete {display_path(RESULTS_PATH)} and re-run."
)

# %% tags=[]
tercile_edges = np.quantile(vol_arr, [1 / 3, 2 / 3])
tercile = np.digitize(vol_arr, tercile_edges)  # 0=low, 1=mid, 2=high

rows = []
for method in ["sc", "cqr", "aci"]:
    cov_arr = np.array(conformal_results[method]["covered"])
    label = {"sc": "Split-Conformal", "cqr": "CQR", "aci": "ACI"}[method]
    row = {"Method": label, "Marginal": f"{cov_arr.mean():.1%}"}
    for t, name in enumerate(["Low", "Mid", "High"]):
        mask = tercile == t
        row[name] = f"{cov_arr[mask].mean():.1%}" if mask.sum() > 0 else "N/A"
    rows.append(row)

# 显示文字：按波动率三分位组统计的覆盖率（以收益绝对值为代理）：
print("Coverage by volatility tercile (|return| proxy):\n")
tercile_table = pl.DataFrame(rows)
tercile_table

# %% [markdown] tags=[]
# **解读**：这是本篇最重要的表，它
# 改变了单看边际覆盖率时容易得到的乐观印象。
#
# 每种方法的边际覆盖率都接近目标，按波动率分组后却都在同一处失效：两个较平静组中几乎覆盖所有样本，在高波动组中则远远不足。因此，边际水平接近目标，是因为风险不大时覆盖过多，风险最大时覆盖不足，两者平均后抵消，并非三个组都得到适当照顾。
#
# 自适应方法只能缩小缺口，不能将其消除。相对拆分式保形，CQR 的分位数模型和 ACI 的在线反馈都为高波动组挽回了一些覆盖，代价是其他地方的区间宽度。但三种方法在高波动组中均远低于目标。根源相同：三者的修正都取自跨状态汇总的校准集。波动突升时给出的区间，在很大程度上仍由校准样本中占多数的平静交易日决定。
#
# 第 11.5 节将此列为警示信号之一。波动飙升时覆盖率远低于目标，说明校准分布可能过时或分层不足。正文给出的处理方式是**按市场状态做条件校准**：用决策前已知的市场状态分组校准分数，在各组内部单独计算修正量。
#
# 对第 19 章而言，后果很直接。按区间宽度调仓的策略，恰恰在宽度最不可靠的时候最依赖它。若直接使用这些区间，相对于真实不确定性，策略会在最高波动状态下承担最大的仓位。
#
# **方法说明**：`|return|` 是粗略且受到结果污染的状态代理。它
# 由区间本要覆盖的实际结果构造，因此最高三分位组按定义就更容易选中大残差。这里选它是因为无需额外数据。生产环境的诊断应使用决策时已知的*事前*状态分层，例如过去窗口的已实现波动率或当日 VIX。这项局限不会改变文中发现的方向，具体幅度则不宜照搬。

# %% tags=[]
# 保存结果
if NEED_TRAINING:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(conformal_results, RESULTS_PATH)
    # 显示文字：结果已保存至 `{display_path(RESULTS_PATH)}`
    print(f"Saved results to {display_path(RESULTS_PATH)}")

# %% [markdown] tags=[]
# <a id="bridge-to-position-sizing"></a>
#
# ## 从预测区间到仓位大小
#
# 保形区间可直接换算成仓位：区间越宽表示不确定性越大，仓位相应缩小。这种反比关系预告了第 19 章的完整框架。

# %% tags=[]
# 使用最后一折的 CQR 区间，按宽度的倒数简单配置仓位
cqr_widths = np.array(conformal_results["cqr"]["widths"])
# 避免除以零，以宽度中位数作为基准
median_width = np.median(cqr_widths)
position_weight = median_width / np.maximum(cqr_widths, 1e-10)
position_weight = np.clip(position_weight, 0, 3)  # 将权重上限设为中位基准的 3 倍

fig, ax = plt.subplots(figsize=(8, 4))
ax.scatter(cqr_widths * 1e4, position_weight, alpha=0.1, s=5)
# 显示文字：CQR 区间宽度（基点）
ax.set_xlabel("CQR Interval Width (bps)")
# 显示文字：相对仓位权重
ax.set_ylabel("Relative Position Weight")
# 显示文字：反比于宽度的仓位权重与 CQR 区间宽度
ax.set_title("Inverse-width position weight against CQR interval width")
# 显示文字：基准权重
ax.axhline(y=1.0, color="gray", linestyle="--", linewidth=1, label="Baseline weight")
ax.legend()
# 显示文字：散点图显示相对仓位权重随 CQR 区间宽度（基点）的变化，虚线位于基准权重一。
show_with_alt(
    fig,
    "Scatter of relative position weight against CQR interval width in basis points, "
    "with a dashed line at the baseline weight of one.",
)

# %% [markdown] tags=[]
# 权重等于宽度中位数除以该观测自己的区间宽度，并设置上限，使再窄的区间也不会导致无限大的仓位。图左侧的水平段即上限生效处。区间窄则仓位大，区间宽则减少敞口。第 19 章将结合波动率预测与相关性估计，构建完整的投资组合。

# %% [markdown] tags=[]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **拆分式保形预测**只需很少的假设即可提供有效覆盖，实现也很简单：先拟合模型，在留出的校准集上计算残差，再取相应的分位数作为区间半宽。它只要求校准数据与测试数据具有可交换性，这比假定数据服从高斯分布更宽松。
#
# 2. **CQR** 生成的自适应区间在高波动时期会变宽，因此更适合根据预测的不确定性确定仓位（第 19 章）。代价是需要拟合两个分位数回归模型，而非一个，计算负担更重。
#
# 3. **ACI** 通过在线更新未覆盖率 $\hat{\alpha}_t$ 来应对分布漂移，而“在线”更新必须受交易决策时可用信息的约束。对于面板数据，同一决策时点的所有资产共用一个 $\hat{\alpha}_t$，而且只有等标签兑现后才能使用反馈（本例为 21 个交易日）。这两条规则取决于确定区间时能知道什么：在该时点，任何资产的结果都尚未观测到，而 21 个交易日的标签要到三周后才会出现。若逐行更新，就会用一只 ETF 的已实现收益来确定另一只 ETF 的区间，报告的覆盖率也就使用了该方法在决策时无法获得的信息。
#
# 4. 三种方法的边际覆盖率都接近目标，也都低于目标，因为向前滚动评估破坏了边际覆盖保证所依赖的可交换性。**在这里，边际覆盖率是最不值得关注的数字。** 按波动率分成三个等频组后可以看到，每种方法在平静日几乎覆盖所有观测，在高波动日却严重覆盖不足。即使达到边际覆盖目标，方法仍可能在区间宽度决定仓位的市场状态下系统性地覆盖不足。应始终检查分层覆盖率。解决办法是按市场状态做条件校准，而非改用另一种保形预测方法。
#
# 5. **与投资组合构建的联系**：按宽度倒数确定仓位，便可将预测区间直接换算为仓位大小。区间越宽 → 仓位越小 → 模型不确定时自动降低风险。第 19 章将这一规则与波动率预测结合，形成完整的凯利式仓位配置方法。请记住第 4 点：这条规则继承了条件覆盖不足的问题，因此恰恰在仓位决策最重要时最不可靠。
#
# **下一篇**：`07_case_study_insights` 比较全部九个案例研究中线性模型的表现。
# **书中对应内容**：第 11.5 节讨论保形预测理论及其实际部署。
