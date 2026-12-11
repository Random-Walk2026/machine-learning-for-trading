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
# <a id="regularized-regression-for-return-prediction"></a>
#
# # 用正则化回归预测收益
#
# **第 11 章 | 第 11.2 节**
#
# **Docker 镜像**：`ml4t`
#
# 本篇在 ETF 资产池上比较普通最小二乘（OLS）、岭回归（L2）、LASSO（L1）和弹性网络预测 21 日前瞻收益的表现。所有模型均在同一组向前滚动的折上拟合，这组切分在 `setup.yaml` 中统一定义，由 `generate_cv_splits` 加载。这样，模型间的差异只来自惩罚项。
#
# **学习目标**
#
# - 理解正则化回归中的偏差与方差权衡
# - 在真实金融特征上比较岭回归、LASSO 和弹性网络
# - 分析正则化路径及 LASSO 的特征选择
# - 通过信息系数（IC）评估预测表现
#
# **书中对应内容**
#
# 第 11.2 节“正则化回归”。下一篇 `03_logistic_classification` 将同一套正则化工具应用于涨跌方向预测；`04_nested_cv_hpo` 将 alpha 扫描推广到嵌套交叉验证。
#
# **预备知识**
#
# - 熟悉 OLS，以及偏差与方差之间的权衡。
# - 了解 L1、L2 和弹性网络惩罚的概念。
# - ETF 案例的特征位于 `case_studies/etfs/features/financial.parquet`（第 8 章），标签位于 `case_studies/etfs/labels/fwd_ret_21d.parquet`（第 7 章）。
#
# **后续应用**：第 12 章（梯度提升）、第 16–17 章（回测与组合构建）。

# %% [markdown] tags=[]
# <a id="setup"></a>
#
# ## 准备工作

# %% tags=[]
# 中文说明
# 用正则化回归预测收益：通过向前滚动交叉验证比较岭回归、LASSO 和弹性网络。
"""Regularized Regression for Return Prediction - compare Ridge, LASSO, and Elastic Net via walk-forward CV."""

import joblib
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.colors import ListedColormap
from scipy.stats import spearmanr
from sklearn.linear_model import (
    ElasticNet,
    Lasso,
    LinearRegression,
    Ridge,
    SGDRegressor,
    lasso_path,
)
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

from utils.cv_splits import generate_cv_splits
from utils.modeling import cross_sectional_ic_mean
from utils.paths import get_case_study_dir, get_chapter_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_with_alt

# %% tags=["parameters"]
SEED = 42
MAX_SYMBOLS = 0
RETRAIN = False

# %% tags=[]
RANDOM_SEED = SEED
set_global_seeds(SEED)

# %% [markdown] tags=[]
# <a id="load-features-and-labels"></a>
#
# ## 载入特征与标签
#
# 载入第 8 章预先计算的 ETF 特征，以及第 7 章的 21 日前瞻收益标签。这里不以合成数据兜底；如果缺少文件，请先运行上游笔记本。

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

# 显示文字：形状：`{df.height:,}` 行 × `{len(FEATURE_COLS)}` 个特征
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
# 通过 `generate_cv_splits` 从 `setup.yaml` 加载约定的向前滚动切分，即在滚动的训练和验证窗口间留出剔除重叠所需的间隔。这确保第 11 章各笔记本和案例使用一致的评估方法。

# %% tags=[]
splits = generate_cv_splits(df, case_study_id="etfs", label_buffer="21D", date_col="timestamp")

features_array = df.select(FEATURE_COLS).to_numpy()
target_array = df[TARGET_COL].to_numpy()
dates_np = df["timestamp"].to_numpy()
symbols_np = df[ASSET_COL].to_numpy()

cv_splits = []
for s in splits:
    tr_start, tr_end = np.datetime64(s["train_start"]), np.datetime64(s["train_end"])
    te_start, te_end = np.datetime64(s["val_start"]), np.datetime64(s["val_end"])
    train_idx = np.where((dates_np >= tr_start) & (dates_np <= tr_end))[0]
    test_idx = np.where((dates_np >= te_start) & (dates_np <= te_end))[0]
    if len(train_idx) > 0 and len(test_idx) > 0:
        cv_splits.append((train_idx, test_idx))

train_sizes = [len(tr) for tr, _ in cv_splits]
test_sizes = [len(te) for _, te in cv_splits]
if cv_splits:
    # 显示文字：`{len(cv_splits)}` 个向前滚动折；训练集大小 `{min(train_sizes):,}`–`{max(train_sizes):,}`，测试集大小 `{min(test_sizes):,}`–`{max(test_sizes):,}`
    print(
        f"{len(cv_splits)} walk-forward folds - train size "
        f"{min(train_sizes):,}–{max(train_sizes):,}, test size "
        f"{min(test_sizes):,}–{max(test_sizes):,}"
    )
else:
    # 显示文字：可用的向前滚动折数为 0：所有候选切分都未达到训练集或测试集的大小门槛
    print("0 walk-forward folds - every candidate split failed the train/test size gate")

# %% [markdown] tags=[]
# <a id="helper-functions"></a>
#
# ## 辅助函数
#
# 下文所有模型均按同一种方式评分。在每个验证日给横截面排序，计算该排序与实际前瞻收益之间的相关性，再对有定义的日期取平均。有两类日期算不出这一指标。一是有报价的标的数达不到横截面最低要求，不予评分。二是模型给所有标的的预测完全相同，没有可比较的顺序，Spearman 系数无定义。很强的正则化就会造成后一种情形：alpha 足够高时，所有系数都变为零，模型对所有观测都预测同一常数。
#
# 各处共用的实现是 `utils.modeling.cross_sectional_ic_mean`。须特别注意剔除上述日期，因为只要留下一个无定义值，整条序列的均值就会变为 NaN。


# %% tags=[]
def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    dates: np.ndarray,
    symbols: np.ndarray,
) -> dict:
    # 中文说明
    # 在一个测试折上计算平均横截面 IC、均方根误差（RMSE）和决定系数 R²。
    """Compute mean cross-sectional IC, RMSE, and R-squared on a test fold."""
    ic = cross_sectional_ic_mean(y_true, y_pred, dates, symbols)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return {"ic": ic, "rmse": rmse, "r2": r2}


# %% [markdown] tags=[]
# <a id="winsorization"></a>
#
# ### 缩尾处理
#
# 在训练集上计算特征的第 1 和第 99 百分位，将超出边界的值截到边界，限制极端观测对标准化的影响。若不缩尾，一个离群值就可能抬高 $\sigma_j$，使其他观测都被压缩至接近零。为防止前视偏差，分位数边界只在训练数据上拟合。


# %% tags=[]
def winsorize_train_test(
    X_train: np.ndarray, X_test: np.ndarray, lower: float = 1.0, upper: float = 99.0
) -> tuple[np.ndarray, np.ndarray]:
    # 中文说明
    # 按训练集的百分位截断特征，限制离群值的影响。
    """Clip features at training-set percentiles to limit outlier influence."""
    lo = np.percentile(X_train, lower, axis=0)
    hi = np.percentile(X_train, upper, axis=0)
    return np.clip(X_train, lo, hi), np.clip(X_test, lo, hi)


# %% [markdown] tags=[]
# <a id="walk-forward-cross-validation"></a>
#
# ### 向前滚动交叉验证
# 执行向前滚动交叉验证，每一折独立缩尾、标准化。


# %% tags=[]
def cross_validate(
    model_class, model_params: dict
) -> tuple[list[dict], list[np.ndarray], list[dict]]:
    # 中文说明
    # 在预先计算的切分上运行向前滚动交叉验证。
    #
    # 每折的预处理先缩尾（在训练集上计算第 1／99 百分位），再标准化。返回各折指标、系数数组，以及（模型，标准化器）配对。
    """Run walk-forward CV on pre-computed splits.

    Preprocessing per fold: winsorize (1st/99th on train) → standardize.
    Returns per-fold metrics, coefficient arrays, and (model, scaler) pairs.
    """
    results, coefficients, fold_models = [], [], []

    for i, (train_idx, test_idx) in enumerate(cv_splits):
        X_tr, X_te = features_array[train_idx], features_array[test_idx]
        y_tr, y_te = target_array[train_idx], target_array[test_idx]

        # 先缩尾，再标准化（百分位仅在训练数据上拟合）
        X_tr, X_te = winsorize_train_test(X_tr, X_te)

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)

        model = model_class(**model_params)
        model.fit(X_tr_s, y_tr)

        y_pred = model.predict(X_te_s)
        metrics = evaluate_predictions(y_te, y_pred, dates_np[test_idx], symbols_np[test_idx])
        metrics["fold"] = i + 1
        metrics["train_size"] = len(X_tr)
        metrics["test_size"] = len(X_te)
        results.append(metrics)

        if hasattr(model, "coef_"):
            coefficients.append(model.coef_.ravel().copy())
        fold_models.append({"model": model, "scaler": scaler})

    return results, coefficients, fold_models


# %% [markdown] tags=[]
# <a id="model-cache"></a>
#
# ## 模型缓存
#
# 将训练结果（包括拟合后的模型和标准化器）缓存到磁盘。设置 `RETRAIN = True` 可强制重新训练。

# %% tags=[]
MODELS_DIR = get_chapter_dir(11) / "models" / "02_regularization_paths"
RESULTS_PATH = MODELS_DIR / "cv_results.joblib"
NEED_TRAINING = RETRAIN or not RESULTS_PATH.exists()

if not NEED_TRAINING:
    _cached = joblib.load(RESULTS_PATH)
    ols_df = _cached["ols_df"]
    ols_coeffs = _cached["ols_coeffs"]
    ols_models = _cached["ols_models"]
    ridge_all = _cached["ridge_all"]
    ridge_summary = _cached["ridge_summary"]
    best_ridge_alpha = _cached["best_ridge_alpha"]
    RIDGE_ALPHAS = _cached["RIDGE_ALPHAS"]
    lasso_all = _cached["lasso_all"]
    lasso_summary = _cached["lasso_summary"]
    best_lasso_alpha = _cached["best_lasso_alpha"]
    alpha_max = _cached["alpha_max"]
    LASSO_ALPHAS = _cached["LASSO_ALPHAS"]
    en_all = _cached["en_all"]
    en_summary = _cached["en_summary"]
    best_en_key = _cached.get("best_en_key", en_summary.row(0, named=True)["params"])
    path_alphas = _cached["path_alphas"]
    path_coefs = _cached["path_coefs"]
    loss_comparison = _cached.get("loss_comparison")
    del _cached
    # 显示文字：岭回归：`{len(ridge_all)}` 个 alpha | LASSO：`{len(lasso_all)}` 个 alpha | 弹性网络：`{len(en_all)}` 个混合比例
    print(
        f"  Ridge: {len(ridge_all)} alphas | LASSO: {len(lasso_all)} alphas | EN: {len(en_all)} ratios"
    )
else:
    # 显示文字：正在训练模型（RETRAIN=True 或找不到缓存）……
    print("Training models (RETRAIN=True or no cache found)...")

# %% [markdown] tags=[]
# <a id="ols-baseline"></a>
#
# ## OLS 基准
#
# 普通最小二乘提供不加正则化的参照，供下文各种惩罚方法比较。它使训练折上的平方误差最小，不限制系数大小。在特征很多、彼此相关、信号又弱的情形下，这恰好创造了过拟合的条件。

# %% tags=[]
if NEED_TRAINING:
    res, coeffs, models = cross_validate(LinearRegression, {})
    ols_df = pl.DataFrame(res)
    ols_coeffs = coeffs
    ols_models = models

# %% tags=[]
# 显示文字：OLS：平均 IC 为 `{ols_df['ic'].mean():.4f}`（标准差 `{ols_df['ic'].std():.4f}`）
print(f"OLS - Mean IC: {ols_df['ic'].mean():.4f} (std: {ols_df['ic'].std():.4f})")
ols_df.select("fold", "ic", "rmse", "r2", "train_size", "test_size")

# %% [markdown] tags=[]
# <a id="ridge-regression-l2"></a>
#
# ## 岭回归（L2）
#
# 岭回归将所有系数向零收缩，但不会将某个系数直接置为零。这里从 $10^{-2}$ 到 $10^{9}$ 扫描 23 个对数等距的 $\alpha$ 取值，覆盖从正则化不足（几乎与 OLS 无差别），经过较优范围，到正则化过强（系数被压得接近零）的完整过程。

# %% tags=[]
if NEED_TRAINING:
    RIDGE_ALPHAS = np.logspace(-2, 9, 23)
    ridge_all = {}

    for alpha in RIDGE_ALPHAS:
        res, coeffs, models = cross_validate(Ridge, {"alpha": alpha, "random_state": RANDOM_SEED})
        ridge_all[alpha] = {
            "results": pl.DataFrame(res),
            "coeffs": np.array(coeffs),
            "models": models,
        }

    ridge_summary = pl.DataFrame(
        [
            {"alpha": a, "mean_ic": d["results"]["ic"].mean(), "std_ic": d["results"]["ic"].std()}
            for a, d in ridge_all.items()
        ]
    ).sort("mean_ic", descending=True)

    best_ridge_alpha = ridge_summary.row(0, named=True)["alpha"]

# %% tags=[]
# 显示文字：最佳岭回归 alpha：`{best_ridge_alpha:.2f}`，IC：`{ridge_summary.filter(pl.col('alpha') == best_ridge_alpha)['mean_ic'].item():.4f}`
print(
    f"Best Ridge alpha: {best_ridge_alpha:.2f}  IC: {ridge_summary.filter(pl.col('alpha') == best_ridge_alpha)['mean_ic'].item():.4f}"
)
ridge_summary

# %% [markdown] tags=[]
# 应关注扫描曲线的形态。平坦区间表示惩罚项作用不大；曲线上升表示收缩带来的方差收益大于偏差代价；最右端下降则表示系数已被压得太小，以致模型失去区分排名的能力。转折点在哪里取决于特征包含的信号量，因此新数据集值得扫一次这样宽的区间，而不宜直接沿用旧数据集的 alpha。

# %% [markdown] tags=[]
# <a id="sample-weighting-recency-via-exponential-decay"></a>
#
# ### 样本加权：用指数衰减加重新近观测
#
# 第 11.2 节介绍了样本加权，让模型在保留旧观测的同时更重视新数据。权重随样本年龄呈指数衰减，公式为 $w_t = e^{-\lambda(T - t)}$。最新观测获得完整权重，较老观测逐渐淡出，避免在某个截止日期突然失去全部影响。
#
# 样本年龄应按交易日而非行数计算。这里是面板，每个交易日每只标的贡献一行，同一日期约有一百行。若沿着行号计算年龄，权重衰减速度将比预期快约一百倍，同一天有报价的两只标的还会无缘无故获得不同权重。因此，每一行的年龄由其所属交易日决定。
#
# 下文用半衰期指定衰减速度，即往回多少个交易日后，一条观测只剩今日观测一半的权重。有效样本量将衰减速度转换成判断这一取舍是否划算的量：加权后拟合等价于还剩多少行数据。这里采用 Kish 的公式，
#
# $$N_{\text{eff}} = \frac{\bigl(\sum w_t\bigr)^2}{\sum w_t^2}$$
#
# 而不用 $\sum w_t$，因为只有前一种形式在全部权重乘上同一常数时保持不变。这很重要：拟合前会将权重归一化到均值为一，$\sum w_t$ 因而要么算的是拟合并未使用的权重向量，要么在归一化后每次都报告完整的样本量。我们在最后一折比较一次岭回归拟合加权与不加权的表现。

# %% tags=[]
if NEED_TRAINING:
    # 取最后一折作演示
    tr_last, te_last = cv_splits[-1]
    X_tr_raw, X_te_raw = features_array[tr_last], features_array[te_last]
    X_tr_raw, X_te_raw = winsorize_train_test(X_tr_raw, X_te_raw)
    scaler_sw = StandardScaler()
    X_tr_sw = scaler_sw.fit_transform(X_tr_raw)
    X_te_sw = scaler_sw.transform(X_te_raw)
    y_tr_sw = target_array[tr_last]
    y_te_sw = target_array[te_last]

    # 按交易日计算年龄的指数衰减权重：w_t = exp(-lambda * (T - t))。同一交易日有报价的所有行共享该日权重。
    HALF_LIFE_SESSIONS = 252  # 一个交易年：距今这么久的行，权重减半
    n_train_sw = len(y_tr_sw)
    train_dates_sw = dates_np[tr_last]
    train_sessions_sw = np.unique(train_dates_sw)
    age_in_sessions = (len(train_sessions_sw) - 1) - np.searchsorted(
        train_sessions_sw, train_dates_sw
    )
    lam = np.log(2.0) / HALF_LIFE_SESSIONS
    weights = np.exp(-lam * age_in_sessions)
    # 使用 Kish 公式，而不用 weights.sum()：下面的缩放将每个权重乘以相同常数，Kish 有效样本量保持不变，直接求和则变为 n_train。
    n_eff_sw = float(weights.sum() ** 2 / (weights**2).sum())
    # 拟合前令平均权重为一。sklearn 用 sqrt(w) 缩放各行后不会再归一化；若平均权重远小于一，就会相对于数据项抬高 alpha 的权重。这样，下面的 IC 差别就反映惩罚强度变化，而非是否重视近期数据。
    weights = weights * (n_train_sw / weights.sum())

    dates_te_sw = dates_np[te_last]
    symbols_te_sw = symbols_np[te_last]

    # 不加权的岭回归
    ridge_uw = Ridge(alpha=best_ridge_alpha, random_state=RANDOM_SEED)
    ridge_uw.fit(X_tr_sw, y_tr_sw)
    ic_uw = cross_sectional_ic_mean(y_te_sw, ridge_uw.predict(X_te_sw), dates_te_sw, symbols_te_sw)

    # 加权岭回归
    ridge_w = Ridge(alpha=best_ridge_alpha, random_state=RANDOM_SEED)
    ridge_w.fit(X_tr_sw, y_tr_sw, sample_weight=weights)
    ic_w = cross_sectional_ic_mean(y_te_sw, ridge_w.predict(X_te_sw), dates_te_sw, symbols_te_sw)

    # 保存供缓存使用
    sample_weight_results = {
        "n_train": n_train_sw,
        "n_sessions": len(train_sessions_sw),
        "half_life": HALF_LIFE_SESSIONS,
        "n_eff": n_eff_sw,
        "ic_uw": ic_uw,
        "ic_w": ic_w,
        # 记录计算 n_eff 所用的公式。改用 Kish 公式前写出的缓存也包含所有其他键，但当时存的是权重简单加总。因此只判断键是否存在，无法区分两种算法，旧缓存会被误认作本篇当前的结果。
        "n_eff_kind": "kish",
    }

# %% tags=[]
if not NEED_TRAINING:
    sample_weight_results = joblib.load(RESULTS_PATH).get("sample_weight_results", {})
    # 在开始记录 n_sessions 和 half_life 之前写出的缓存，会令下文触发 KeyError。将其视为不存在，以便读者看到 RETRAIN 提示。
    if (
        not sample_weight_results.keys()
        >= {"n_train", "n_sessions", "half_life", "n_eff", "ic_uw", "ic_w"}
        or sample_weight_results.get("n_eff_kind") != "kish"
    ):
        sample_weight_results = {}

if sample_weight_results:
    # 显示文字：训练行数：`{sample_weight_results['n_train']:,}`
    print(f"Training rows: {sample_weight_results['n_train']:,}")
    # 显示文字：训练交易日数：`{sample_weight_results['n_sessions']:,}`
    print(f"Training sessions: {sample_weight_results['n_sessions']:,}")
    # 显示文字：权重半衰期：`{sample_weight_results['half_life']}` 个交易日
    print(f"Weight half-life: {sample_weight_results['half_life']} sessions")
    # 显示文字：有效样本量：`{sample_weight_results['n_eff']:,.0f}` 行（占该折的 `{sample_weight_results['n_eff'] / sample_weight_results['n_train']:.0%}`）
    print(
        f"Effective sample size: {sample_weight_results['n_eff']:,.0f} rows "
        f"({sample_weight_results['n_eff'] / sample_weight_results['n_train']:.0%} of the fold)"
    )
    # 显示文字：不加权 IC：`{sample_weight_results['ic_uw']:.4f}`
    print(f"IC unweighted: {sample_weight_results['ic_uw']:.4f}")
    # 显示文字：加权 IC：`{sample_weight_results['ic_w']:.4f}`
    print(f"IC weighted:   {sample_weight_results['ic_w']:.4f}")
else:
    # 显示文字：未找到样本加权结果；请设置 RETRAIN=True 生成结果。
    print("Sample weighting results not available - set RETRAIN=True to generate them.")

# %% [markdown] tags=[]
# 比较上面输出的两个 IC。给近期观测更高的权重，是假定与较久以前的市场相比，最近的市场更像接下来一段时间的市场。有效样本量说明了这一假设的代价：权重衰减后，拟合所用的有效样本只相当于训练行数的一部分。如果加权没有带来收益，模型就白白损失了有效样本。仅凭一折无法定论。加权效果随验证折和市场状态而变，发生结构突变后，模型正是靠提高近期数据的权重才能作出响应。这个单元格要说明的是加权如何起作用，以及有效样本量损失了多少。单个窗口内 IC 差值的正负不足以得出结论。所有 sklearn 估计器都提供 `sample_weight` 参数，包括 `03_logistic_classification` 中的逻辑回归模型和第 12 章的梯度提升模型。
#
# > **关于唯一性加权**：正文还讨论了按 $\bar{H}$ 根价格柱计算的唯一性权重，用于修正标签重叠。计算唯一性权重需要第 7 章三重障碍标签的并发结构。ETF 案例采用简单前瞻收益，没有使用三重障碍标签。各案例的运行笔记本（`06_linear.py`）会在适用时采用唯一性加权。

# %% [markdown] tags=[]
# <a id="lasso-regression-l1"></a>
#
# ## LASSO 回归（L1）
#
# LASSO 将部分系数直接压到零，从而自动选择特征。为得到有意义的 alpha 网格，先在第一折训练数据上计算 `alpha_max`，即能使所有系数均为零的最小 alpha。再大就没有扫描价值，因为此后所有模型都是同一个空模型。从该值开始按对数间距向下扫描，直到它的一个很小的比例，此时模型接近无惩罚状态。

# %% tags=[]
if NEED_TRAINING:
    # 用第一折计算 alpha_max
    tr0 = cv_splits[0][0]
    scaler_tmp = StandardScaler()
    X0 = scaler_tmp.fit_transform(features_array[tr0])
    y0 = target_array[tr0]
    alpha_max = float(np.max(np.abs(X0.T @ y0)) / len(y0))
    LASSO_ALPHAS = np.logspace(np.log10(alpha_max), np.log10(0.01 * alpha_max), 10)

    lasso_all = {}
    for alpha in LASSO_ALPHAS:
        res, coeffs, models = cross_validate(
            Lasso, {"alpha": alpha, "random_state": RANDOM_SEED, "max_iter": 5000}
        )
        lasso_all[alpha] = {
            "results": pl.DataFrame(res),
            "coeffs": np.array(coeffs),
            "models": models,
        }

    lasso_summary = pl.DataFrame(
        [
            {
                "alpha": a,
                "mean_ic": d["results"]["ic"].mean(),
                "std_ic": d["results"]["ic"].std(),
                "n_nonzero": int((np.abs(d["coeffs"]).mean(axis=0) > 1e-8).sum())
                if d["coeffs"].size > 0
                else 0,
            }
            for a, d in lasso_all.items()
        ]
    ).sort("mean_ic", descending=True)

    # 若某个 alpha 使全部系数为零，其得分为 NaN：没有可供比较的排序。
    best_lasso_alpha = lasso_summary.filter(pl.col("mean_ic").is_not_nan()).row(0, named=True)[
        "alpha"
    ]

# %% tags=[]
# 显示文字：最佳 LASSO alpha：`{best_lasso_alpha:.6f}`，IC：`{lasso_summary.filter(pl.col('alpha') == best_lasso_alpha)['mean_ic'].item():.4f}`
print(
    f"Best LASSO alpha: {best_lasso_alpha:.6f}  IC: {lasso_summary.filter(pl.col('alpha') == best_lasso_alpha)['mean_ic'].item():.4f}"
)
lasso_summary

# %% [markdown] tags=[]
# LASSO 的 IC 与岭回归相当，同时将相当一部分特征的系数压到零。`n_nonzero` 列显示了稀疏程度与表现之间的取舍：特征太少（$\alpha$ 较大）会遗漏信号，特征太多（$\alpha$ 较小）又会接近 OLS 的过拟合状态。不同折保留下来的特征有所变化，正体现了正文讨论的 LASSO 面对相关输入时的不稳定性。

# %% [markdown] tags=[]
# <a id="lasso-feature-selection-stability"></a>
#
# ### LASSO 特征选择的稳定性
#
# 不同折保留的特征不同，可以用二元热力图呈现这种不稳定。图中时亮时灭的列说明，当特征彼此相关时，LASSO 的选择会对训练窗口敏感。

# %% tags=[]
best_lasso_coeffs = lasso_all[best_lasso_alpha]["coeffs"]  # (n_folds, n_features)
nonzero_mask = (np.abs(best_lasso_coeffs) > 1e-8).astype(int)

# 只显示至少有 2 折系数非零的特征，避免打印时图形过于拥挤
fold_count = nonzero_mask.sum(axis=0)
show_mask = fold_count >= 2
mask_subset = nonzero_mask[:, show_mask]
names_subset = [FEATURE_COLS[i] for i in range(len(FEATURE_COLS)) if show_mask[i]]

cmap_binary = ListedColormap(["white", COLORS["blue"]])  # 白色／深藏青色

fig, ax = plt.subplots(figsize=(12, max(4, len(names_subset) * 0.35)))
ax.imshow(mask_subset.T, aspect="auto", cmap=cmap_binary, interpolation="nearest")
ax.set_xticks(range(mask_subset.shape[0]))
ax.set_xticklabels([f"Fold {i + 1}" for i in range(mask_subset.shape[0])])
ax.set_yticks(range(len(names_subset)))
ax.set_yticklabels(names_subset, fontsize=9)
# 显示文字：LASSO 在各折保留的特征
ax.set_title("Features LASSO retains, by fold")

# 在网格之间添加分隔线
for i in range(mask_subset.shape[1] + 1):
    ax.axhline(i - 0.5, color="lightgray", lw=0.5)
for j in range(mask_subset.shape[0] + 1):
    ax.axvline(j - 0.5, color="lightgray", lw=0.5)
# 显示文字：每行一个特征，每列一个折。如果 LASSO 在该折给特征分配了非零系数，就给对应格子着色。
show_with_alt(
    fig,
    "Grid with one row per feature and one column per fold, filled where LASSO "
    "gave that feature a non-zero coefficient on that fold.",
)

# %% [markdown] tags=[]
# 每折都出现的特征是 LASSO 较稳健的选择。时有时无的特征则不稳定，是否被纳入取决于模型看到哪个训练窗口。这引出了弹性网络：它倾向保留整组相关特征，避免任意从中挑出一个。

# %% [markdown] tags=[]
# <a id="elastic-net-l1--l2"></a>
#
# ## 弹性网络（L1 + L2）
#
# 弹性网络混合两种惩罚，`l1_ratio` 决定混合比例。取一时是 LASSO，取零时是岭回归。将 alpha 固定为 LASSO 扫描选定的数，只改变混合比例，就能单独看清该比例的作用：在给定总惩罚强度下，能够获得多稀疏的模型。

# %% tags=[]
if NEED_TRAINING:
    EN_RATIOS = [0.25, 0.50, 0.75]
    en_all = {}

    for ratio in EN_RATIOS:
        key = f"l1={ratio:.2f}"
        res, coeffs, models = cross_validate(
            ElasticNet,
            {
                "alpha": best_lasso_alpha,
                "l1_ratio": ratio,
                "random_state": RANDOM_SEED,
                "max_iter": 5000,
            },
        )
        en_all[key] = {
            "results": pl.DataFrame(res),
            "coeffs": np.array(coeffs),
            "models": models,
            "alpha": best_lasso_alpha,
            "l1_ratio": ratio,
        }

# %% tags=[]
if NEED_TRAINING:
    en_summary = pl.DataFrame(
        [
            {
                "params": k,
                "mean_ic": d["results"]["ic"].mean(),
                "std_ic": d["results"]["ic"].std(),
                "n_nonzero": int((np.abs(d["coeffs"]).mean(axis=0) > 1e-8).sum())
                if d["coeffs"].size > 0
                else 0,
            }
            for k, d in en_all.items()
        ]
    ).sort("mean_ic", descending=True)

    # 选择最佳弹性网络结果键之前先过滤 NaN
    _en_valid = en_summary.filter(pl.col("mean_ic").is_not_nan())
    best_en_key = (
        _en_valid.row(0, named=True)["params"]
        if _en_valid.height > 0
        else en_summary.row(0, named=True)["params"]
    )

# %% tags=[]
# 显示文字：弹性网络汇总：
print("Elastic Net Summary:")
en_summary

# %% [markdown] tags=[]
# `l1_ratio` 越高，模型越稀疏，也越接近 LASSO；取值越低，保留的特征越多，也越接近岭回归。固定 alpha 使各行差异容易解读，同时也意味着未联合调整混合比例与 alpha。`04_nested_cv_hpo` 演示如何联合优化 $\alpha$ 和 `l1_ratio`。

# %% [markdown] tags=[]
# <a id="loss-function-comparison"></a>
#
# ## 比较损失函数
#
# 正文讨论了均方误差（MSE）、平均绝对误差（MAE）和 Huber 损失。`SGDRegressor` 提供统一接口：三者都接受 L2 惩罚及 `sample_weight`。在相同折上以同一 alpha 拟合，便只有损失函数发生变化。

# %% tags=[]
if NEED_TRAINING:
    # SGDRegressor 对 alpha 的换算不同：为使正则化强度可比，需除以 n_samples
    n_sgd = len(cv_splits[0][0])
    sgd_alpha = best_ridge_alpha / n_sgd

    loss_configs = {
        "MSE (squared)": {"loss": "squared_error", "penalty": "l2", "alpha": sgd_alpha},
        "Huber": {"loss": "huber", "penalty": "l2", "alpha": sgd_alpha},
        "MAE (ε-insensitive)": {"loss": "epsilon_insensitive", "penalty": "l2", "alpha": sgd_alpha},
    }
    loss_results = {}
    for name, params in loss_configs.items():
        res, _, _ = cross_validate(
            SGDRegressor, {**params, "max_iter": 5000, "random_state": RANDOM_SEED}
        )
        loss_results[name] = pl.DataFrame(res)

    loss_comparison = pl.DataFrame(
        [
            {"Loss": name, "Mean IC": df["ic"].mean(), "Std IC": df["ic"].std()}
            for name, df in loss_results.items()
        ]
    ).sort("Mean IC", descending=True)

# %% tags=[]
# 显示文字：损失函数对照（L2 惩罚、相同的 α）：
print("Loss Function Comparison (L2 penalty, same α):")
loss_comparison

# %% [markdown] tags=[]
# 三种损失对大残差赋予的权重不同。平方误差随残差平方增长，因此一个极端收益可能比一百个普通收益更能改变拟合。Huber 对小残差按二次函数计罚，越过阈值后改为线性，故离群值仍有影响，却不再主导。epsilon 不敏感损失完全忽略绝对值小于 epsilon 的残差，区间外线性增加。收益分布的厚尾使这种差别有机会体现在排序指标上，也说明第 12 章的案例流水线为何选用 LightGBM 的 Huber 目标函数。
#
# 此表适合比较次序，不宜直接比较绝对水平。`SGDRegressor` 按学习率计划执行随机梯度下降，因此即使 alpha 相同，它的 IC 也无法直接与上文岭回归的闭式解比较。这里只比较在同一批折上以相同方式拟合的三种损失才有意义。

# %% [markdown] tags=[]
# <a id="lasso-coefficient-path"></a>
#
# ### LASSO 系数路径
#
# 对第一折使用 `sklearn.linear_model.lasso_path`，通过热启动高效计算系数路径，比在每个 alpha 上重新拟合快得多。

# %% tags=[]
if NEED_TRAINING:
    tr0 = cv_splits[0][0]
    scaler_path = StandardScaler()
    X_path = scaler_path.fit_transform(features_array[tr0])
    y_path = target_array[tr0]
    path_alphas, path_coefs, _ = lasso_path(X_path, y_path, n_alphas=80, random_state=RANDOM_SEED)

# %% [markdown] tags=[]
# <a id="save-cache"></a>
#
# ### 保存缓存

# %% tags=[]
if NEED_TRAINING:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "ols_df": ols_df,
            "ols_coeffs": ols_coeffs,
            "ols_models": ols_models,
            "ridge_all": ridge_all,
            "ridge_summary": ridge_summary,
            "best_ridge_alpha": best_ridge_alpha,
            "RIDGE_ALPHAS": RIDGE_ALPHAS,
            "lasso_all": lasso_all,
            "lasso_summary": lasso_summary,
            "best_lasso_alpha": best_lasso_alpha,
            "alpha_max": alpha_max,
            "LASSO_ALPHAS": LASSO_ALPHAS,
            "en_all": en_all,
            "en_summary": en_summary,
            "best_en_key": best_en_key,
            "path_alphas": path_alphas,
            "path_coefs": path_coefs,
            "sample_weight_results": sample_weight_results,
            "loss_comparison": loss_comparison,
        },
        RESULTS_PATH,
    )
    # 显示文字：结果已保存到 `{RESULTS_PATH}`
    print(f"Saved results to {RESULTS_PATH}")

# %% [markdown] tags=[]
# <a id="model-comparison"></a>
#
# ## 模型比较
#
# 每种方法均以各向前滚动折的平均 IC 和 IC 标准差概括。后者说明该结果在多大程度上取决于具体选择的时间折。
#
# 整项比较有一个限制，也正是 `04_nested_cv_hpo` 存在的理由：每个惩罚模型都是在同一组验证折上寻找平均 IC 最大的 alpha，而这里报告的分数，恰好就是那个最高的平均 IC。从扫描结果挑选最大值，本身便引入向上偏差：提高的一部分确实来自惩罚项，另一部分则来自某个 alpha 恰好适合这些折的运气。这里没有另外留出数据区分两者，所以图表比较的是在给定调参预算下各方法的表现，并非对完全未参与选择的数据上表现的估计。`04_nested_cv_hpo` 中的嵌套交叉验证才将两者分开。

# %% tags=[]
selected = {
    "OLS": ols_df,
    "Ridge": ridge_all[best_ridge_alpha]["results"],
    "LASSO": lasso_all[best_lasso_alpha]["results"],
    "Elastic Net": en_all[best_en_key]["results"],
}
model_ics = [frame["ic"].mean() for frame in selected.values()]
model_stds = [frame["ic"].std() for frame in selected.values()]

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.bar(
    np.arange(len(selected)),
    model_ics,
    yerr=model_stds,
    capsize=4,
    color=[COLORS["slate"], COLORS["blue"], COLORS["amber"], COLORS["copper"]],
)
ax.axhline(0, color="gray", lw=0.8)
ax.set_xticks(np.arange(len(selected)))
ax.set_xticklabels(list(selected))
# 显示文字：跨折平均 IC，误差线表示均值上下各 1 个折间标准差
ax.set_ylabel("Mean IC across folds, ±1 standard deviation")
# 显示文字：各方法的折间平均 IC 及一个标准差
ax.set_title("Mean IC across folds by method, with one standard deviation")
# 显示文字：柱形图显示 OLS、岭回归、LASSO 和弹性网络的平均信息系数，每根误差线表示一个标准差。
show_with_alt(
    fig,
    "Bar chart of mean information coefficient for OLS, Ridge, LASSO and Elastic "
    "Net, each with an error bar one standard deviation wide.",
)
# %% [markdown] tags=[]
# 误差线的跨度大于各柱高度之差，也就是说，各方法平均 IC 的差距小于图中误差线所示的波动范围。单凭这一点能得出的结论有限。所有方法都在同一组折上评分，因此各折的数据会带动它们的得分一起升降。即使两种方法各自的折间波动都很大，其中一种仍可能在每一折都领先另一种。不同方法的误差线重叠，并不能判定哪种方法领先。
#
# 要判断一种方法是否领先，应逐折将两种方法的 IC 相减，再看这组配对差值的离散程度。逐折相减可以抵消主导图中误差线的共同折效应。此图展示的是各方法自身得分的折间离散程度，未给出方法之间的配对比较。
# %% [markdown] tags=[]
# <a id="prediction-rank-stability"></a>
#
# ### 预测排名的稳定性
#
# 模型的横截面排序从一折到下一折会变化多少？将两套模型（第 $t$ 折和第 $t+1$ 折）应用到同一个测试集，计算所得排名的 Spearman 秩相关。相关性高表示排名稳定，低则表示模型学到更多仅限于本折的模式。

# %% tags=[]
best_ridge_data = ridge_all[best_ridge_alpha]
rank_corrs = []

for i in range(len(cv_splits) - 1):
    _, te_next = cv_splits[i + 1]
    X_te = features_array[te_next]
    m_curr = best_ridge_data["models"][i]
    m_next = best_ridge_data["models"][i + 1]
    pred_curr = m_curr["model"].predict(m_curr["scaler"].transform(X_te))
    pred_next = m_next["model"].predict(m_next["scaler"].transform(X_te))
    rc, _ = spearmanr(pred_curr, pred_next)
    rank_corrs.append(rc)

rank_corr_df = pl.DataFrame(
    {
        "Fold pair": [f"{i + 1}→{i + 2}" for i in range(len(rank_corrs))],
        "Spearman ρ": [round(rc, 4) for rc in rank_corrs],
    }
)
# 显示文字：平均秩相关：`{np.mean(rank_corrs):.4f}`
print(f"Mean rank correlation: {np.mean(rank_corrs):.4f}")
rank_corr_df

# %% [markdown] tags=[]
# 高秩相关证实岭回归在不同折间给出的横截面排名稳定：无论采用哪一个训练窗口，相同特征仍排在前列。较低值则意味着不稳定，隐含的换手率较高。
#
# > **换手率**：排名稳定性是信号换手的近似指标。换手率指
# > 相邻调仓日之间发生变化的组合比例。各案例的
# > 运行笔记本（`06_linear.py`）在 IC 之外还明确计算换手率；
# > 第 17 章进一步建立考虑换手影响的完整评估框架。
# > `ml4t.diagnostic.signal.compute_turnover()` 提供生产环境使用的实现。

# %% [markdown] tags=[]
# <a id="regularization-paths"></a>
#
# ## 正则化路径
#
# <a id="what-lasso-gives-up-as-the-penalty-rises"></a>
#
# ### 惩罚增强时，LASSO 放弃了什么
#
# 随 $\alpha$ 增大，两件事同时发生：保留下来的特征变少，排序准确性也会变化。将两者对照同一条横轴，可看出从哪里开始，继续删除特征会有明显代价。左右纵轴衡量不同的量，因此标签分别用对应曲线的颜色标出。

# %% tags=[]
alphas_sorted = sorted(ridge_all.keys())
alphas_l = sorted(lasso_all.keys(), reverse=True)
ics_lasso = [lasso_all[a]["results"]["ic"].mean() for a in alphas_l]
nz_lasso = [int((np.abs(lasso_all[a]["coeffs"]).mean(axis=0) > 1e-8).sum()) for a in alphas_l]

fig, ax = plt.subplots(figsize=(9, 5))
ax.semilogx(alphas_l, ics_lasso, "s-", color=COLORS["blue"], lw=2, label="Mean IC")
# 显示文字：α（正则化强度）
ax.set_xlabel("α (regularization strength)")
# 显示文字：各折平均 IC
ax.set_ylabel("Mean IC across folds", color=COLORS["blue"])
ax.tick_params(axis="y", labelcolor=COLORS["blue"])

ax_nz = ax.twinx()
ax_nz.semilogx(alphas_l, nz_lasso, "^--", color=COLORS["amber"], lw=1.5, label="Non-zero features")
# 显示文字：系数非零的特征数
ax_nz.set_ylabel("Features with a non-zero coefficient", color=COLORS["amber"])
ax_nz.tick_params(axis="y", labelcolor=COLORS["amber"])

lines, labels = ax.get_legend_handles_labels()
lines_nz, labels_nz = ax_nz.get_legend_handles_labels()
ax.legend(lines + lines_nz, labels + labels_nz, loc="lower left", frameon=False)
# 显示文字：平均 IC 及保留特征数随 LASSO 惩罚强度的变化
ax.set_title("Mean IC and surviving feature count against LASSO penalty")
# 显示文字：对数横轴为正则化强度，左纵轴显示平均信息系数，右纵轴显示非零系数个数。
show_with_alt(
    fig,
    "Two series against regularization strength on a log axis: mean information "
    "coefficient on the left scale and the count of non-zero coefficients on the right.",
)
# %% [markdown] tags=[]
# 两条曲线在某处开始分离，这正是看点。在一段范围内，特征数下降，平均验证 IC 却没有下降。因此在这个区间，LASSO 得到了更稀疏的模型，观测到的排序准确性并未为此付出代价。
#
# 这不等于被删特征没有用。它们原有的系数非零，也确实作出过贡献。重新拟合后，相关特征接替了这部分作用。图展示可以进行这项取舍，不能由此断定取舍全无代价。
# %% [markdown] tags=[]
# <a id="lasso-coefficient-path-top-10-features"></a>
#
# ### LASSO 系数路径（前 10 个特征）
#
# 从 `lasso_path` 得到的系数路径显示，随着 $\alpha$ 降低，各特征如何依次进入模型。为便于读图，仅突出显示系数绝对值峰值最大的 10 个特征。

# %% tags=[]
peak_coef = np.max(np.abs(path_coefs), axis=1)
top10_idx = np.argsort(peak_coef)[-10:]
top10_names = [FEATURE_COLS[i] for i in top10_idx]

fig, ax = plt.subplots(figsize=(12, 6))

for i in top10_idx:
    ax.semilogx(path_alphas, path_coefs[i], lw=2, label=FEATURE_COLS[i])

for i in range(path_coefs.shape[0]):
    if i not in top10_idx:
        ax.semilogx(path_alphas, path_coefs[i], lw=0.5, color="lightgray", alpha=0.5)

ax.axhline(0, color="gray", lw=0.5)
ax.axvline(
    best_lasso_alpha, ls="--", color="red", alpha=0.5, label=f"Best α={best_lasso_alpha:.4f}"
)
# 显示文字：α（LASSO 正则化强度）
ax.set_xlabel("α (LASSO regularization)")
# 显示文字：系数值（标准化后）
ax.set_ylabel("Coefficient value (standardized)")
# 显示文字：LASSO 系数路径随惩罚强度的变化
ax.set_title("LASSO coefficient paths against penalty")
ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=9)
# 显示文字：对数横轴为 LASSO 惩罚强度，纵轴为系数值。最大的十条路径用彩色，其余为灰色，竖线标出选定的 alpha。彩色路径在不同的惩罚强度下降至零，并非一同消失。
show_with_alt(
    fig,
    "Coefficient values against the LASSO penalty on a log axis. The ten largest paths "
    "are drawn in colour and the rest in grey, with a vertical marker at the selected "
    "alpha. The coloured paths reach zero at different penalties rather than together.",
)

# %% [markdown] tags=[]
# <a id="ridge-ic-and-icir-vs-alpha"></a>
#
# ### 岭回归的 IC 和 ICIR 随 alpha 的变化
#
# 扩展后的 alpha 网格揭示完整的正则化表现：平坦区中岭回归与 OLS 接近，随后在改善区中收缩有效，最后进入过度正则化区，系数被压得过小。

# %% tags=[]
alphas_sorted_full = sorted(ridge_all.keys())
ics_full = np.array([ridge_all[a]["results"]["ic"].mean() for a in alphas_sorted_full])
stds_full = np.array([ridge_all[a]["results"]["ic"].std() for a in alphas_sorted_full])
icirs_full = ics_full / np.where(stds_full > 0, stds_full, np.nan)

ols_ic = ols_df["ic"].mean()
ols_std = ols_df["ic"].std()
ols_icir = ols_ic / ols_std if ols_std > 0 else 0

# %% tags=[]
fig, ax1 = plt.subplots(figsize=(10, 5))

# IC 及 ±1σ 区间
ax1.semilogx(alphas_sorted_full, ics_full, "o-", color=COLORS["blue"], lw=2, ms=4, label="Mean IC")
ax1.fill_between(
    alphas_sorted_full,
    ics_full - stds_full,
    ics_full + stds_full,
    alpha=0.2,
    color=COLORS["blue"],
    label="±1σ",
)
ax1.axhline(ols_ic, ls="--", color="gray", lw=1, label=f"OLS IC ({ols_ic:.4f})")
# 显示文字：α（岭回归正则化强度）
ax1.set_xlabel("α (Ridge regularization strength)")
# 显示文字：平均 IC（8 折）
ax1.set_ylabel("Mean IC (8 folds)", color=COLORS["blue"])
ax1.tick_params(axis="y", labelcolor=COLORS["blue"])

# 在次纵轴上显示 ICIR
ax2 = ax1.twinx()
ax2.semilogx(
    alphas_sorted_full, icirs_full, "s--", color=COLORS["amber"], lw=1.5, ms=4, label="ICIR"
)
ax2.axhline(
    ols_icir, ls=":", color=COLORS["amber"], lw=1, alpha=0.7, label=f"OLS ICIR ({ols_icir:.2f})"
)
ax2.set_ylabel("ICIR (IC / σ_IC)", color=COLORS["amber"])
ax2.tick_params(axis="y", labelcolor=COLORS["amber"])

# 合并图例
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower left", fontsize=9)

# 显示文字：平均 IC 与 ICIR 随岭回归惩罚强度的变化
ax1.set_title("Mean IC and ICIR against Ridge penalty")
# 显示文字：在正则化强度的对数横轴上，同时绘制平均信息系数及其上下一个标准差的区间，以及 IC 的信息比率。
show_with_alt(
    fig,
    "Mean information coefficient with a one-standard-deviation band and the "
    "IC information ratio, both against Ridge regularization strength on a log axis.",
)

# %% [markdown] tags=[]
# <a id="ridge-icicir-statistics"></a>
#
# ### 岭回归 IC／ICIR 统计
#
# 正则化扫描结果的关键统计量。

# %% tags=[]
best_idx = np.argmax(icirs_full)
best_alpha = alphas_sorted_full[best_idx]
best_icir = icirs_full[best_idx]
best_ic = ics_full[best_idx]
best_std = stds_full[best_idx]
n_samples = sum(len(tr) + len(te) for tr, te in cv_splits)

# 显示文字：=== 岭回归 IC／ICIR 统计 ===
print("=== Ridge IC/ICIR Statistics ===")
# 显示文字：Alpha 范围：`{alphas_sorted_full[0]:.0e}` 至 `{alphas_sorted_full[-1]:.0e}`（共 `{len(alphas_sorted_full)}` 个取值）
print(
    f"Alpha range: {alphas_sorted_full[0]:.0e} to {alphas_sorted_full[-1]:.0e} ({len(alphas_sorted_full)} values)"
)
# 显示文字：总样本量：`{df.height:,}`
print(f"Total sample size: {df.height:,}")
# 显示文字：特征数：`{len(FEATURE_COLS)}`
print(f"Features: {len(FEATURE_COLS)}")
# 显示文字：OLS 基准：IC=`{ols_ic:.4f}`，标准差=`{ols_std:.4f}`，ICIR=`{ols_icir:.2f}`
print(f"OLS baseline: IC={ols_ic:.4f}, std={ols_std:.4f}, ICIR={ols_icir:.2f}")
# 显示文字：最佳 ICIR：`{best_icir:.2f}`，对应 α=`{best_alpha:.0e}`
print(f"Best ICIR: {best_icir:.2f} at α={best_alpha:.0e}")
# 显示文字：平均 IC：`{best_ic:.4f}`，IC 标准差：`{best_std:.4f}`
print(f"  Mean IC: {best_ic:.4f}, Std IC: {best_std:.4f}")
# 显示文字：IC 改善：`{(best_ic - ols_ic) / abs(ols_ic) * 100:.0f}`%
print(f"  IC improvement: {(best_ic - ols_ic) / abs(ols_ic) * 100:.0f}%")
# 显示文字：标准差降幅：`{(1 - best_std / ols_std) * 100:.0f}`%
print(f"  Std reduction: {(1 - best_std / ols_std) * 100:.0f}%")
# 显示文字：ICIR 相对 OLS（`{ols_icir:.2f}`）为 `{best_icir / ols_icir:.1f}` 倍
print(f"  ICIR improvement: {best_icir / ols_icir:.1f}x over OLS ({ols_icir:.2f})")

# %% [markdown] tags=[]
# <a id="ridge-coefficient-path"></a>
#
# ### 岭回归的系数路径
#
# 这次从系数而非分数来读同一次扫描。每个 alpha 下，每项特征都保留非零权重；随惩罚增强，这些权重一起向零收缩。与上文的 LASSO 路径不同，后者会逐一将特征排除，且在继续增大惩罚时不再纳入。

# %% tags=[]
fig, ax = plt.subplots(figsize=(10, 6))
for j, feat in enumerate(FEATURE_COLS):
    coefs_by_alpha = [ridge_all[a]["coeffs"].mean(axis=0)[j] for a in alphas_sorted]
    if feat in top10_names:
        ax.semilogx(alphas_sorted, coefs_by_alpha, lw=2, label=feat)
    else:
        ax.semilogx(alphas_sorted, coefs_by_alpha, lw=0.4, color="lightgray", alpha=0.5)
ax.axhline(0, color="gray", lw=0.5)
# 显示文字：α（岭回归正则化强度）
ax.set_xlabel("α (Ridge regularization strength)")
# 显示文字：系数估计（已标准化特征）
ax.set_ylabel("Coefficient value (standardized feature)")
# 显示文字：岭回归系数路径随惩罚强度的变化
ax.set_title("Ridge coefficient paths against penalty")
ax.legend(fontsize=7, loc="lower left", ncol=2, frameon=False)
# 显示文字：在正则化强度的对数横轴上，每条线代表一个特征的系数；惩罚越强，所有曲线越接近零。
show_with_alt(
    fig,
    "Coefficient values against regularization strength on a log axis, one line "
    "per feature, all converging towards zero as the penalty rises.",
)
# %% [markdown] tags=[]
# 对照上面的 LASSO 路径：岭回归将每个系数拉向零，但每个系数都保持非零；LASSO 则会逐个把系数精确置零。这一区别决定选用哪种方法：LASSO 回答要保留哪些特征，岭回归回答保留全部特征时各应赋予多少权重。
# %% [markdown] tags=[]
# 两种系数路径把惩罚项的差异集中展示出来。岭回归削弱每个权重，保留所有特征；LASSO 逐个删除特征，具体删除哪些取决于训练窗口。弹性网络位于两者之间：它可以使某个系数归零，同时又通过 L2 部分让相关特征倾向于成组保留，避免任意只选一个。

# %% [markdown] tags=[]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **通过引入偏差，收缩可以降低方差。** 岭回归把各系数拉向零，代价是在训练折上精度下降，回报则可能体现在下一折。特征多、彼此相关且与目标的关系都很弱时，这项取舍往往值得；扫描 alpha 可以找出收益何时开始消失。
#
# 2. **LASSO 会选择特征**：在选定的 alpha 下，有些系数恰为零，相应特征退出模型。系数路径显示，随着惩罚减弱，其余特征按什么顺序进入；各折的热力图则显示，改变训练窗口后，这种选择能重现多少。
#
# 3. **弹性网络**混合两种惩罚。L1 比例越高，模型越稀疏；应按更看重易于解释，还是希望保留相关特征，来选择适当比例。
#
# 4. **剔除重叠样本的向前滚动交叉验证**是这些数字有意义的前提。普通 K 折会使用测试窗口之后的数据进行训练，再用模型已间接见过的结果评分。对于 21 日前瞻标签，训练和测试的边界必须拉开至少一个标签期限，两侧的数据才真正分离。
#
# **下一篇**：`03_logistic_classification` 讨论方向预测；
# `04_nested_cv_hpo` 介绍用 Optuna 优化超参数。
