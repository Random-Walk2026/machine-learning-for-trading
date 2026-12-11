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
# <a id="feature-drift-detection-for-production-ml-strategies"></a>
#
# # 生产环境中机器学习策略的特征漂移检测
# **Docker 镜像**：`ml4t`
#
# **目的**：演示如何使用 `ml4t.diagnostic.evaluation.drift` 工具包中的 PSI、Wasserstein 距离、域分类器和统一分析函数 `analyze_drift`。我们使用两组真实数据：按市场平静期和承压期划分的 ETF 动量特征，以及涵盖不同市场状态的加密资产永续合约与溢价指数面板。最后，将分析结果封装到设有明确告警阈值的 `ProductionDriftMonitor` 中。
#
# **学习目标**：
# 1. 计算群体稳定性指数（PSI），并解读各分箱对指数的贡献。
# 2. 比较 PSI 与 Wasserstein 距离在解读上的差异。
# 3. 将参考样本和测试样本按行合并，使用域分类器检测多变量漂移。
# 4. 通过 `ProductionDriftMonitor.should_retrain()` 将各方法的漂移得分转化为告警等级和是否重新训练的建议。
#
# **对应章节**：第 19 章第 19.7 节和第 19.8 节。
#
# **前提条件**：掌握第 8 章的特征工程与分布诊断，并已安装 `ml4t-diagnostic`。
#
# 下文各节使用的告警阈值均在参数单元格中声明，运行时会一并打印阈值和各区间的含义。这些阈值仅是惯用的经验值。合适的分界取决于特征自身的分布和每次检查的观测数。未经检验便照搬阈值，要么会频频告警，要么一次也不会告警。
#
# **数据**：真实的 ETF 和加密资产特征面板。ETF 特征（动量、波动率、RSI、成交量比率）来自 `load_etfs`，按日历窗口划分（平静的 2017 年与承压的 2020 年）。加密资产特征（溢价指数、1 小时波动率、成交量比率、24 小时动量）来自 `load_crypto_perps` 与 `load_crypto_premium` 的连接结果，使用逐小时观测，在选定的一个月窗口之间进行比较。

# %%
# 中文说明
# 使用 PSI、Wasserstein 距离和域分类器检测特征漂移。
"""Detect feature drift using PSI, Wasserstein distance, and domain classifiers."""

import time
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
from IPython.display import Markdown, display

# 导入 ml4t-diagnostic 组件
from ml4t.diagnostic.evaluation.drift import (
    DomainClassifierResult,
    DriftSummaryResult,
    PSIResult,
    WassersteinResult,
    analyze_drift,
    compute_psi,
    compute_wasserstein_distance,
)
from plotly.subplots import make_subplots
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from data import load_crypto_perps, load_crypto_premium, load_etfs
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
# 生产环境的默认设置 - Papermill 在 CI 中注入覆盖值
SEED = 42
PSI_WARNING_THRESHOLD = 0.10
PSI_CRITICAL_THRESHOLD = 0.25
DOMAIN_AUC_WARNING_THRESHOLD = 0.60
DOMAIN_AUC_CRITICAL_THRESHOLD = 0.70
DOMAIN_CV_TIME_BLOCKS = 20
LGB_DEVICE = "cpu"

# %% [markdown]
# 各项设置的作用：
#
# - `PSI_WARNING_THRESHOLD` 和 `PSI_CRITICAL_THRESHOLD` 是群体稳定性指数的两个阈值，分别表示单个特征的分布变化已达到需要关注和需要采取行动的程度。
# - `DOMAIN_AUC_WARNING_THRESHOLD` 和 `DOMAIN_AUC_CRITICAL_THRESHOLD` 为多变量检查划定对应的两个告警区间。无漂移时的基准得分为二分之一，因为无法区分两组样本的分类器得分恰好为二分之一。
# - `DOMAIN_CV_TIME_BLOCKS` 指定域分类器在交叉验证时将时间序列划分为多少个连续时间块。按块划分而非随机划分，可避免相邻日期分属训练折和验证折，否则分类器可能靠记住某段时期的特征来区分样本，而非真正检测到漂移。
# - `LGB_DEVICE` 指定域分类器请求使用的 LightGBM 后端。每次拟合后，都会核对提升模型实际使用的后端是否与该值一致。
#
# 这四个阈值均为惯用的经验值。在用它们通知值班人员之前，应选取一段已知是否发生漂移的时期进行校准。

# %%
# 显示文字：PSI       低于 `{PSI_WARNING_THRESHOLD}` 为稳定，从该值至 `{PSI_CRITICAL_THRESHOLD}` 之前为警告，达到或超过后者为严重
# 域 AUC    低于 `{DOMAIN_AUC_WARNING_THRESHOLD}` 表示无法区分，从该值至 `{DOMAIN_AUC_CRITICAL_THRESHOLD}` 之前为警告，达到或超过后者为严重
# 域分类器交叉验证  `{DOMAIN_CV_TIME_BLOCKS}` 个连续时间块
print(
    f"PSI       stable below {PSI_WARNING_THRESHOLD}, "
    f"warning to {PSI_CRITICAL_THRESHOLD}, critical above\n"
    f"Domain AUC no separation below {DOMAIN_AUC_WARNING_THRESHOLD}, "
    f"warning to {DOMAIN_AUC_CRITICAL_THRESHOLD}, critical above\n"
    f"Domain CV  {DOMAIN_CV_TIME_BLOCKS} contiguous time blocks"
)

# %% [markdown]
# 面向读者的标签和表示告警等级的颜色放在 Papermill 参数单元格之外，因为它们是用于展示的常量，不控制实验。

# %%
FEATURE_LABELS = {
    "momentum_20": "20-day momentum",
    "momentum_60": "60-day momentum",
    "volatility_20": "20-day volatility",
    "rsi_14": "14-day RSI",
    "volume_ratio": "Volume ratio",
    "premium_index_close": "Premium index",
    "volatility_1h": "1-hour volatility",
    "mom_24h": "24-hour momentum",
}

ALERT_RANK = {"OK": 0, "WARNING": 1, "CRITICAL": 2}
ALERT_COLORS = {
    "OK": COLORS["positive"],
    "WARNING": COLORS["amber"],
    "CRITICAL": COLORS["negative"],
}

# %% [markdown]
# PSI 和域 AUC 共用一个包含区间左端点的告警辅助函数，以确保得分恰好等于阈值时，两者按同一规则判定。


# %%
def policy_alert_level(
    value: float,
    warning_threshold: float,
    critical_threshold: float,
) -> str:
    # 中文说明
    # 按共用的左端点包含规则将得分映射为告警等级。
    """Map a score to the shared left-inclusive alert policy."""
    if warning_threshold >= critical_threshold:
        raise ValueError("The warning threshold must be below the critical threshold")
    if value >= critical_threshold:
        return "CRITICAL"
    if value >= warning_threshold:
        return "WARNING"
    return "OK"


# %% [markdown]
# 生产监控器取 PSI 和域 AUC 两者中较严重的状态作为综合告警等级。


# %%
def combined_alert_level(
    psi_value: float,
    domain_auc: float,
    psi_warning_threshold: float = PSI_WARNING_THRESHOLD,
    psi_critical_threshold: float = PSI_CRITICAL_THRESHOLD,
    domain_auc_warning_threshold: float = DOMAIN_AUC_WARNING_THRESHOLD,
    domain_auc_critical_threshold: float = DOMAIN_AUC_CRITICAL_THRESHOLD,
) -> str:
    # 中文说明
    # 返回 PSI 和域 AUC 两者中较严重的告警等级。
    """Return the more severe PSI or domain-AUC alert level."""
    psi_level = policy_alert_level(
        psi_value,
        psi_warning_threshold,
        psi_critical_threshold,
    )
    auc_level = policy_alert_level(
        domain_auc,
        domain_auc_warning_threshold,
        domain_auc_critical_threshold,
    )
    return max((psi_level, auc_level), key=ALERT_RANK.__getitem__)


# %% [markdown]
# 重新训练规则统计指定回看窗口内的告警次数，无须连续出现。


# %%
def alert_count_condition(
    statuses: list[str],
    critical_required: int = 2,
    warning_required: int = 3,
) -> tuple[bool, str]:
    # 中文说明
    # 根据给定回看窗口内的状态，判断告警累计次数是否达到所需的 N 次。
    """Evaluate any-N alert counts within the supplied lookback statuses."""
    lookback = len(statuses)
    critical_count = statuses.count("CRITICAL")
    warning_count = statuses.count("WARNING")
    if critical_count >= critical_required:
        return (
            True,
            f"CRITICAL count in last {lookback} checks: {critical_count} "
            f"(requires {critical_required})",
        )
    if warning_count >= warning_required:
        return (
            True,
            f"WARNING count in last {lookback} checks: {warning_count} "
            f"(requires {warning_required})",
        )
    return False, f"Alert counts in last {lookback} checks are below the retraining thresholds"


# %% [markdown]
# 域分类器显式指定所需的 LightGBM 后端，而不直接采用当前安装版本提供的默认后端。如果构建版本不含所请求的树学习器，`fit()` 就会抛出异常。因此，下文的检查并非为了捕捉静默回退。每次检查都会读回提升模型实际保留的设备设置，否则，即使请求值根本没有传入模型，也无迹可查。

# %%
# 显示文字：为 LightGBM `{lgb.__version__}` 请求的设置为 device_type=`{LGB_DEVICE!r}`，下文每次拟合后都会核对该值
print(
    f"LightGBM {lgb.__version__} requested with device_type={LGB_DEVICE!r}; "
    "each fit below is checked against that value"
)

# %% [markdown]
# ---
#
# <a id="part-1-drift-types-and-scope"></a>
#
# ## 第 1 部分：漂移类型与检测范围
#
# <a id="covariate-drift-vs-concept-drift"></a>
#
# ### 协变量漂移与概念漂移
#
# **协变量漂移**：P(X) 发生变化，但 P(Y|X) 保持不变
# - 示例：波动率上升，但信号与收益的关系不变
# - 应对：检查模型表现，再考虑重新校准或重新训练
#
# **概念漂移**：P(Y|X) 发生变化
# - 示例：动量因子失效（市场状态改变）
# - 解决方案：采用新的模型架构或特征集
#
# **先验漂移**：P(Y) 发生变化
# - 示例：市场由牛市转为熊市（收益率分布不同）
# - 解决方案：采用能识别市场状态的模型
#
# 本笔记本**仅衡量协变量漂移**。检测概念漂移需要标签或策略的实际结果，这里两者都未使用。因此，特征分布告警提示我们开展调查，但不足以证明信号与收益之间的关系已经失效。

# %% [markdown]
# 我们构建一个真实的 ETF 特征面板，每行对应一个（标的，交易日）组合，记录 20 日和 60 日动量、20 日收益率波动率、14 日 RSI 和 20 日成交量比率，然后按日历窗口划分面板。对比平静期与承压期（2017 年与 2020 年），可以用真实发生的市场状态转换来检验这些指标，无须人为构造转换。

# %%
set_global_seeds(SEED)

# %% [markdown]
# 验证时，按相对时间分块可将窗口内同一时间戳的所有标的放在同一块中，防止域分类器的交叉验证折之间发生行级数据泄漏。


# %%
def relative_time_blocks(frame: pd.DataFrame) -> np.ndarray:
    # 中文说明
    # 按相对时间将各行归入完整的时间块。
    """Assign rows to complete relative-time blocks."""
    timestamps = pd.to_datetime(frame["timestamp"], utc=True)
    ranks = timestamps.rank(method="dense").to_numpy(dtype=np.int64) - 1
    n_timestamps = int(ranks.max()) + 1
    if n_timestamps < DOMAIN_CV_TIME_BLOCKS:
        raise ValueError("Too few distinct timestamps for blocked domain-classifier CV")
    return np.minimum(
        ranks * DOMAIN_CV_TIME_BLOCKS // n_timestamps,
        DOMAIN_CV_TIME_BLOCKS - 1,
    )


# %% [markdown]
# 拟合辅助函数执行分块五折交叉验证，最后用全部数据行拟合模型。返回任何结果前，它都会核实提升模型实际保留的后端。


# %%
def fit_domain_model(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    features: list[str],
) -> tuple[pd.DataFrame, lgb.LGBMClassifier, list[float], int]:
    # 中文说明
    # 在分块交叉验证的各折上拟合模型，最后用全部数据行拟合最终模型。
    """Fit blocked validation folds and the final all-row model."""
    X = pd.concat([reference[features], current[features]], ignore_index=True)
    y = np.concatenate(
        [np.zeros(len(reference), dtype=np.int8), np.ones(len(current), dtype=np.int8)]
    )
    groups = np.concatenate([relative_time_blocks(reference), relative_time_blocks(current)])
    model = lgb.LGBMClassifier(
        n_estimators=100,
        max_depth=5,
        random_state=SEED,
        device_type=LGB_DEVICE,
        n_jobs=1,
        verbose=-1,
    )
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=False)
    cv_scores = []
    for train_index, validation_index in splitter.split(X, y, groups):
        fold_model = clone(model).fit(X.iloc[train_index], y[train_index])
        fold_device = fold_model.booster_.params.get(
            "device_type", fold_model.booster_.params.get("device")
        )
        if fold_device != LGB_DEVICE:
            raise RuntimeError(
                f"A domain-classifier fold trained on {fold_device or 'unset'}, not {LGB_DEVICE}"
            )
        predictions = fold_model.predict_proba(X.iloc[validation_index])[:, 1]
        cv_scores.append(roc_auc_score(y[validation_index], predictions))
    model.fit(X, y)
    actual_device = model.booster_.params.get("device_type", model.booster_.params.get("device"))
    if actual_device != LGB_DEVICE:
        raise RuntimeError(
            f"LightGBM retained device {actual_device or 'unset'}, not the requested {LGB_DEVICE}"
        )
    # 显示文字：域分类器：LightGBM 后端=`{actual_device!r}`，按块划分为 `{splitter.n_splits}` 折，n_jobs=1
    print(
        f"Domain classifier: LightGBM backend={actual_device!r}, "
        f"{splitter.n_splits} blocked folds, n_jobs=1"
    )
    return X, model, cv_scores, splitter.n_splits


# %% [markdown]
# 解读 AUC 时使用与生产监控器相同的警告阈值和严重告警阈值。


# %%
def domain_auc_interpretation(
    cv_auc: float,
    warning_threshold: float,
    critical_threshold: float,
) -> tuple[str, str]:
    # 中文说明
    # 返回按规则判定的状态和面向读者的 AUC 解读。
    """Return the policy state and reader-facing AUC interpretation."""
    alert_level = policy_alert_level(cv_auc, warning_threshold, critical_threshold)
    if alert_level == "CRITICAL":
        interpretation = (
            "Critical distribution-separation alert from out-of-fold AUC "
            f"({cv_auc:.4f} >= {critical_threshold:.4f})."
        )
    elif alert_level == "WARNING":
        interpretation = (
            "Warning distribution-separation alert from out-of-fold AUC "
            f"({warning_threshold:.4f} <= {cv_auc:.4f} < {critical_threshold:.4f})."
        )
    else:
        interpretation = (
            f"No policy-level separation detected from out-of-fold AUC "
            f"({cv_auc:.4f} < {warning_threshold:.4f})."
        )
    return alert_level, interpretation


# %% [markdown]
# 元数据随结果一同记录分块交叉验证的设计和已核实的后端。


# %%
def domain_result_metadata(
    alert_level: str,
    warning_threshold: float,
    critical_threshold: float,
    cv_folds: int,
) -> dict:
    # 中文说明
    # 构建域分类器的审计元数据。
    """Build the domain-classifier audit metadata."""
    return {
        "auc_basis": "cross-validation mean",
        "alert_level": alert_level,
        "warning_threshold": warning_threshold,
        "critical_threshold": critical_threshold,
        "cv_folds": cv_folds,
        "cv_scheme": "stratified relative-time blocks",
        "cv_time_blocks": DOMAIN_CV_TIME_BLOCKS,
        "device": LGB_DEVICE,
        "lightgbm_version": lgb.__version__,
        "random_state": SEED,
    }


# %% [markdown]
# 结果构建函数保留工具包的结果结构，使用留出数据上的 AUC 作出告警决策。用全部数据行拟合的最终模型仅用于特征排序。


# %%
def build_domain_classifier_result(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    features: list[str],
    model: lgb.LGBMClassifier,
    cv_scores: list[float],
    started: float,
    warning_threshold: float,
    critical_threshold: float,
    cv_folds: int,
) -> DomainClassifierResult:
    # 中文说明
    # 汇总经核查的域分类器结果。
    """Assemble the audited domain-classifier result."""
    cv_auc = float(np.mean(cv_scores))
    importance = pl.DataFrame({"feature": features, "importance": model.feature_importances_}).sort(
        "importance", descending=True
    )
    importance = importance.with_columns(pl.arange(1, len(importance) + 1).alias("rank"))
    alert_level, interpretation = domain_auc_interpretation(
        cv_auc, warning_threshold, critical_threshold
    )
    return DomainClassifierResult(
        auc=cv_auc,
        drifted=alert_level != "OK",
        feature_importances=importance,
        threshold=warning_threshold,
        n_reference=len(reference),
        n_test=len(current),
        n_features=len(features),
        model_type=f"lightgbm-{LGB_DEVICE}",
        cv_auc_mean=cv_auc,
        cv_auc_std=float(np.std(cv_scores)),
        interpretation=interpretation,
        computation_time=time.perf_counter() - started,
        metadata=domain_result_metadata(
            alert_level, warning_threshold, critical_threshold, cv_folds
        ),
    )


# %% [markdown]
# 公开的适配函数先验证特征结构，再执行拟合，成功时返回完整的 `DomainClassifierResult`，失败时抛出异常。


# %%
def domain_classifier(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    features: list[str],
    warning_threshold: float = DOMAIN_AUC_WARNING_THRESHOLD,
    critical_threshold: float = DOMAIN_AUC_CRITICAL_THRESHOLD,
) -> DomainClassifierResult:
    # 中文说明
    # 拟合分类器，并在每折留出的完整相对时间块上评分。
    """Fit the classifier and score folds that hold out complete relative-time blocks."""
    required = {"timestamp", *features}
    if not required.issubset(reference.columns) or not required.issubset(current.columns):
        raise ValueError("Both domains must contain timestamp and every requested feature")
    started = time.perf_counter()
    _, model, cv_scores, cv_folds = fit_domain_model(reference, current, features)
    return build_domain_classifier_result(
        reference,
        current,
        features,
        model,
        cv_scores,
        started,
        warning_threshold,
        critical_threshold,
        cv_folds,
    )


# %% [markdown]
# 汇总函数将经验证的域分类结果加入两种单变量方法的结果中，保留库原有的结果结构。


# %%
def finalize_drift_summary(
    summary: DriftSummaryResult,
    domain: DomainClassifierResult,
) -> DriftSummaryResult:
    # 中文说明
    # 加入域分类结果，完成统一的漂移汇总。
    """Attach the domain result and finalize the unified drift summary."""
    summary.domain_classifier_result = domain
    summary.methods_used.append("domain_classifier")
    summary.multivariate_methods.append("domain_classifier")
    summary.overall_drifted = summary.n_features_drifted > 0 or domain.drifted
    summary.computation_time += domain.computation_time
    summary.interpretation = (
        f"Drift detected in {summary.n_features_drifted}/{summary.n_features} features"
        if summary.overall_drifted
        else f"No drift detected across {summary.n_features} features"
    )
    return summary


# %% [markdown]
# 统一分析函数要求两种单变量方法均执行完毕，采用仅依据参考样本确定的 PSI 设置，并加入按块划分、在折外评估的域分类器。使用单个 CPU 线程并固定随机种子，拟合结果便能精确复现到每一位数字。因此，AUC 若接近任一阈值，反映的是这组样本的特性，而非数值计算的波动。要进一步判断，应换一个窗口检验。


# %%
def checked_drift_analysis(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    features: list[str],
    psi_warning_threshold: float = PSI_WARNING_THRESHOLD,
    psi_critical_threshold: float = PSI_CRITICAL_THRESHOLD,
    domain_auc_warning_threshold: float = DOMAIN_AUC_WARNING_THRESHOLD,
    domain_auc_critical_threshold: float = DOMAIN_AUC_CRITICAL_THRESHOLD,
) -> DriftSummaryResult:
    # 中文说明
    # 运行全部漂移检测方法；若有方法未完成，则报错，不返回不完整的结果。
    """Run all drift methods and fail rather than return a degraded partial result."""

    summary = analyze_drift(
        reference=reference,
        test=current,
        features=features,
        methods=["psi", "wasserstein"],
        consensus_threshold=1.0,
        psi_config={
            "psi_threshold_yellow": psi_warning_threshold,
            "psi_threshold_red": psi_critical_threshold,
        },
        wasserstein_config={"threshold_calibration": False},
    )
    if any(result.n_methods_run != 2 for result in summary.feature_results):
        raise RuntimeError("Drift analysis did not complete all requested methods")
    domain = domain_classifier(
        reference,
        current,
        features,
        warning_threshold=domain_auc_warning_threshold,
        critical_threshold=domain_auc_critical_threshold,
    )
    return finalize_drift_summary(summary, domain)


# %% [markdown]
# 先排序，再按标的分别计算 ETF 特征，因此每个滚动值都只使用当前及此前的观测。


# %%
def etf_feature_panel(prices: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 按标的计算动量、波动率、RSI 和成交量比率特征。
    """Compute per-symbol momentum, volatility, RSI, and volume-ratio features."""

    return (
        prices.sort(["symbol", "timestamp"])
        .with_columns(ret=pl.col("close").pct_change().over("symbol"))
        .with_columns(
            momentum_20=(pl.col("close") / pl.col("close").shift(20) - 1).over("symbol"),
            momentum_60=(pl.col("close") / pl.col("close").shift(60) - 1).over("symbol"),
            volatility_20=pl.col("ret").rolling_std(20).over("symbol"),
            volume_ratio=(pl.col("volume") / pl.col("volume").rolling_mean(20)).over("symbol"),
            _gain=pl.when(pl.col("ret") > 0).then(pl.col("ret")).otherwise(0.0),
            _loss=pl.when(pl.col("ret") < 0).then(-pl.col("ret")).otherwise(0.0),
        )
        .with_columns(
            _avg_gain=pl.col("_gain").rolling_mean(14).over("symbol"),
            _avg_loss=pl.col("_loss").rolling_mean(14).over("symbol"),
        )
        .with_columns(rsi_14=100 - 100 / (1 + pl.col("_avg_gain") / pl.col("_avg_loss")))
        .drop(["_gain", "_loss", "_avg_gain", "_avg_loss"])
    )


# %% [markdown]
# 完整的特征面板只计算一次，随后供各个固定的教学示例窗口复用。

# %%
ETF_FEATURES = ["momentum_20", "momentum_60", "volatility_20", "rsi_14", "volume_ratio"]
etf_panel = etf_feature_panel(load_etfs())

# %% [markdown]
# 选取窗口时保留分块验证所需的时间戳，直到将数据交给诊断函数时才转换为 pandas 格式。


# %%
def etf_window(start: str, end: str, cols: list[str] | None = None) -> pd.DataFrame:
    # 中文说明
    # 按日期窗口截取 ETF 面板，并以 pandas 数据框返回特征。
    """Slice the ETF panel by date window and return a pandas frame of features."""

    cols = cols or ETF_FEATURES
    return (
        etf_panel.filter(
            (pl.col("timestamp") >= pl.lit(start).str.to_date())
            & (pl.col("timestamp") < pl.lit(end).str.to_date())
        )
        .select("timestamp", *cols)
        .drop_nulls()
        .to_pandas()
    )


# %% [markdown]
# 第一次真实数据比较采用固定的市场平静期和承压期窗口。

# %%
# 对比 2017 年平静期基线与 2020 年承压期（新冠疫情）的漂移窗口
baseline_features = etf_window(
    "2017-01-01", "2018-01-01", ["momentum_20", "volatility_20", "rsi_14", "volume_ratio"]
)
covariate_drift_features = etf_window(
    "2020-01-01", "2021-01-01", ["momentum_20", "volatility_20", "rsi_14", "volume_ratio"]
)

# 显示文字：基线（2017）：`{len(baseline_features):,}` 条标的日观测
print(f"Baseline (2017): {len(baseline_features):,} symbol-days")
# 显示文字：漂移   （2020）：`{len(covariate_drift_features):,}` 条标的日观测
print(f"Drift   (2020): {len(covariate_drift_features):,} symbol-days")

# %% [markdown]
# 对比 2017 年和 2020 年，可以看到真实的协变量漂移：20 日收益率波动率约翻了一番，动量分布变宽，而 RSI 和成交量比率的分布仍较接近各自在 2017 年的分布。接下来几节将检验 PSI、Wasserstein 距离和域分类器对这次市场状态转换的量化结果是否一致。

# %% [markdown]
# ---
#
# <a id="part-2-population-stability-index-psi"></a>
#
# ## 第 2 部分：群体稳定性指数（PSI）
#
# PSI 是检测分布偏移的行业标准：
#
# $$PSI = \sum_{i=1}^{n} (p_i^{\text{actual}} - p_i^{\text{expected}}) \cdot \ln\left(\frac{p_i^{\text{actual}}}{p_i^{\text{expected}}}\right)$$
#
# <a id="reading-the-index"></a>
#
# ### 解读指数
#
# PSI 接近零，说明两组样本落入各分箱的比例几乎相同。随着概率质量在分箱之间转移，PSI 会增大。每个分箱的贡献等于占比之差乘以占比之比的对数，因此，一个几乎变空或大量聚集观测的分箱，其贡献远大于占比仅略有变化的分箱。本笔记本使用上方打印的参数划分告警区间。

# %%
# 计算各特征的 PSI
features = ["momentum_20", "volatility_20", "rsi_14", "volume_ratio"]
psi_results = {}

for feature in features:
    result = compute_psi(
        reference=baseline_features[feature].values,
        test=covariate_drift_features[feature].values,
        n_bins=10,
        psi_threshold_yellow=PSI_WARNING_THRESHOLD,
        psi_threshold_red=PSI_CRITICAL_THRESHOLD,
    )
    psi_results[feature] = result

    alert_level = policy_alert_level(
        result.psi,
        PSI_WARNING_THRESHOLD,
        PSI_CRITICAL_THRESHOLD,
    )
    status = {
        "OK": "[OK] Stable",
        "WARNING": "[WARN] Warning",
        "CRITICAL": "[ALERT] Critical",
    }[alert_level]

    print(f"{feature:20} PSI={result.psi:.4f}  {status}")

# %% [markdown]
# PSI 检测到了这些 ETF 特征从 2017 年到 2020 年实际发生的分布偏移。分布位置和离散程度均发生变化的特征应具有最高的 PSI，因此下一张图将逐箱分析 PSI 最高的特征。

# %% [markdown]
# 第一个 PSI 辅助函数使用相同的分位数分箱，为每个分箱成对绘制参考样本和当前样本的柱形。


# %%
def psi_distribution_bars(result: PSIResult, bins: list[int]) -> tuple[go.Bar, go.Bar]:
    # 中文说明
    # 成对绘制参考分布与当前分布的柱形。
    """Build matched reference and current distribution bars."""
    reference_bar = go.Bar(
        x=bins,
        y=result.reference_percents,
        name="Reference",
        marker_color=COLORS["blue"],
        opacity=0.7,
    )
    current_bar = go.Bar(
        x=bins,
        y=result.test_percents,
        name="Current",
        marker_color=COLORS["amber"],
        opacity=0.8,
    )
    return reference_bar, current_bar


# %% [markdown]
# 贡献图辅助函数突出显示对 PSI 的贡献超过各箱平均贡献的分箱。


# %%
def psi_contribution_bar(result: PSIResult, bins: list[int]) -> go.Bar:
    # 中文说明
    # 绘制各分箱对 PSI 的贡献柱状图。
    """Build the per-bin PSI contribution bars."""
    return go.Bar(
        x=bins,
        y=result.bin_psi,
        name="PSI Contribution",
        marker_color=[
            COLORS["negative"] if value > result.psi / len(bins) else COLORS["silver_muted"]
            for value in result.bin_psi
        ],
    )


# %% [markdown]
# 组合图分别展示整体漂移幅度，以及对漂移贡献最大的分箱。


# %%
def plot_psi_breakdown(result: PSIResult, feature_name: str):
    # 中文说明
    # 按分箱展示对 PSI 的贡献。
    """Visualize PSI contribution by bin."""
    feature_label = FEATURE_LABELS.get(feature_name, feature_name)
    fig = make_subplots(
        rows=1, cols=2, subplot_titles=("Distribution Comparison", "PSI Contribution by Bin")
    )
    bins = list(range(len(result.reference_percents)))
    reference_bar, current_bar = psi_distribution_bars(result, bins)
    fig.add_trace(reference_bar, row=1, col=1)
    fig.add_trace(current_bar, row=1, col=1)
    fig.add_trace(psi_contribution_bar(result, bins), row=1, col=2)
    # 显示文字：两组样本中 `{feature_label}` 的分布变化集中在哪些分箱
    fig.update_layout(
        title=f"Where {feature_label} moved between the two samples",
        barmode="group",
        showlegend=True,
        height=430,
    )
    # 显示文字：参考样本分位数分箱
    fig.update_xaxes(title_text="Reference quantile bin", row=1, col=1)
    # 显示文字：观测数占比
    fig.update_yaxes(title_text="Share of observations", tickformat=".0%", row=1, col=1)
    fig.update_xaxes(title_text="Reference quantile bin", row=1, col=2)
    # 显示文字：对 PSI 的贡献
    fig.update_yaxes(title_text="PSI contribution", rangemode="tozero", row=1, col=2)
    return fig


# %% [markdown]
# 对于 PSI 最高的特征，触发告警的变化应集中在少数分箱，而非每个分箱都出现均匀的微小偏差。这种模式通常指向值得调查的市场状态转换，而非常规抽样噪声。

# %%
# 绘制 PSI 最高的特征的分箱图
worst_feature = max(psi_results, key=lambda x: psi_results[x].psi)
fig = plot_psi_breakdown(psi_results[worst_feature], worst_feature)
# 显示文字：图分为两部分：一侧用分组柱状图逐箱对比参考分布和当前分布，另一侧显示各分箱对指数总值的贡献。少数分箱贡献了总值的大部分。
show_plotly_with_alt(
    fig,
    "Two panels: reference and current distributions as grouped bars per bin, and each bin's contribution to the total index. A small number of bins account for most of the total.",
)

# %% [markdown]
# 对比柱形可以确认分布在哪些区间发生了变化。在生产环境中，风险审查会在这一步检验漂移在经济意义上是否无害，还是很可能损害信号的校准效果。

# %% [markdown]
# ---
#
# <a id="part-3-wasserstein-distance"></a>
#
# ## 第 3 部分：Wasserstein 距离
#
# Wasserstein 距离也称推土机距离（EMD），衡量将一个分布转换成另一个分布所需的最小“功”：
#
# $$W_p(P, Q) = \left( \inf_{\gamma \in \Gamma(P,Q)} \int ||x-y||^p d\gamma(x,y) \right)^{1/p}$$
#
# <a id="advantages-over-psi"></a>
#
# ### 相较于 PSI 的优势
# - **连续性**：无须分箱
# - **几何直观**：考虑特征取值的次序
# - **稳健性**：对异常值较不敏感

# %%
# 计算各特征的 Wasserstein 距离
wasserstein_results = {}

for feature in features:
    result = compute_wasserstein_distance(
        reference=baseline_features[feature].values,
        test=covariate_drift_features[feature].values,
        threshold_calibration=False,
    )
    wasserstein_results[feature] = result
    normalized_distance = result.distance / result.reference_stats["std"]

    # 使用 API 返回的漂移状态
    if not result.drifted:
        status = "[OK] No drift"
    else:
        status = "[ALERT] Drift detected"

    print(f"{feature:20} W={result.distance:.4f}  W/ref_sd={normalized_distance:.3f}  {status}")

# %% [markdown]
# Wasserstein 距离无须像直方图那样分箱，并能结合特征的尺度交叉核验漂移。这里特意将阈值设为参考样本标准差的一半，仅作描述之用。若用逐行置换计算 p 值，就会把存在自相关的标的日观测视为相互独立，从而高估精度。

# %% [markdown]
# 下一个辅助函数并排展示直方图和经验累积分布函数（CDF），以便比较。两条 CDF 曲线之间的差距尤其有助于解释，为何整个分布发生偏移时 Wasserstein 距离会增大。


# %%
def empirical_cdf(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # 中文说明
    # 返回排序后的数值及其经验 CDF。
    """Return sorted values and their empirical CDF."""

    sorted_values = np.sort(values)
    cdf = np.arange(1, len(sorted_values) + 1) / len(sorted_values)
    return sorted_values, cdf


# %% [markdown]
# 用于对比的直方图采用相同的分箱边界，以便比较分布位置和离散程度的变化。


# %%
def wasserstein_histograms(reference: np.ndarray, current: np.ndarray) -> tuple[go.Histogram, ...]:
    # 中文说明
    # 绘制分箱一致的概率密度直方图。
    """Build matched probability-density histograms."""
    lower = min(reference.min(), current.min())
    upper = max(reference.max(), current.max())
    bin_size = (upper - lower) / 50
    return (
        go.Histogram(
            x=reference,
            histnorm="probability density",
            xbins=dict(start=lower, end=upper, size=bin_size),
            name="Reference",
            marker_color=COLORS["blue"],
            opacity=0.55,
        ),
        go.Histogram(
            x=current,
            histnorm="probability density",
            xbins=dict(start=lower, end=upper, size=bin_size),
            name="Current",
            marker_color=COLORS["amber"],
            opacity=0.55,
        ),
    )


# %% [markdown]
# 经验 CDF 曲线无须分箱，即可显示两个累积分布在哪些位置出现差异。


# %%
def wasserstein_cdf_traces(reference: np.ndarray, current: np.ndarray) -> tuple[go.Scatter, ...]:
    # 中文说明
    # 绘制参考样本和当前样本的经验 CDF 曲线。
    """Build reference and current empirical-CDF traces."""
    ref_sorted, ref_cdf = empirical_cdf(reference)
    cur_sorted, cur_cdf = empirical_cdf(current)
    return (
        go.Scatter(
            x=ref_sorted,
            y=ref_cdf,
            name="Reference CDF",
            line=dict(color=COLORS["blue"], width=2),
        ),
        go.Scatter(
            x=cur_sorted,
            y=cur_cdf,
            name="Current CDF",
            line=dict(color=COLORS["amber"], width=2),
        ),
    )


# %% [markdown]
# 最终的对比图并排展示分布形状和累积分布，共用一个点明比较重点的标题。


# %%
def plot_wasserstein_comparison(
    reference: np.ndarray, current: np.ndarray, result: WassersteinResult, feature_name: str
):
    # 中文说明
    # 用直方图和 CDF 曲线直观展示 Wasserstein 距离。
    """Visualize Wasserstein distance with histograms and CDFs."""
    feature_label = FEATURE_LABELS.get(feature_name, feature_name)
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Distribution comparison", "Empirical CDF comparison"),
    )
    for trace in wasserstein_histograms(reference, current):
        fig.add_trace(trace, row=1, col=1)
    for trace in wasserstein_cdf_traces(reference, current):
        fig.add_trace(trace, row=1, col=2)
    normalized_distance = result.distance / result.reference_stats["std"]
    # 显示文字：要使 `{feature_label}` 的两个分布吻合，需要搬移多远
    fig.update_layout(
        title=f"How far {feature_label} would have to be moved to match",
        barmode="overlay",
        height=430,
        showlegend=True,
    )
    fig.update_xaxes(title_text=feature_label, row=1, col=1)
    # 显示文字：概率密度
    fig.update_yaxes(title_text="Probability density", rangemode="tozero", row=1, col=1)
    fig.update_xaxes(title_text=feature_label, row=1, col=2)
    # 显示文字：累积概率
    fig.update_yaxes(title_text="Cumulative probability", range=[0, 1], row=1, col=2)
    return fig


# %% [markdown]
# 波动率很适合作为示例，因为其分布的中心和离散程度都发生了变化。如果在密度图和 CDF 图中都能清楚区分两组样本，那么 Wasserstein 距离给出的信号就反映了真实的市场状态变化。

# %%
# 绘图
fig = plot_wasserstein_comparison(
    baseline_features["volatility_20"].values,
    covariate_drift_features["volatility_20"].values,
    wasserstein_results["volatility_20"],
    "volatility_20",
)
# 显示文字：图分为两部分：一侧叠加展示两组样本的直方图，另一侧展示各自的经验累积分布。两条曲线之间的差距就是该指标所报告的距离。
show_plotly_with_alt(
    fig,
    "Two panels: overlaid histograms of the two samples, and their empirical cumulative distributions. The gap between the two curves is the distance the measure reports.",
)

# %% [markdown]
# 波动率对比直观地说明了运输距离的含义：当前样本不仅噪声更大，其分布在大部分支撑集上还向更高的取值偏移。

# %% [markdown]
# ---
#
# <a id="part-4-domain-classifier-drift-detection"></a>
#
# ## 第 4 部分：用域分类器检测漂移
#
# 训练一个分类器来区分参考数据与当前数据。如果分类器的区分能力不优于随机猜测，那么在当前样本量下，检验不拒绝两个联合分布相同的原假设。以当前模型的能力无法区分样本，并不能证明分布未发生变化。
#
# <a id="how-it-works"></a>
#
# ### 工作原理
# 1. 将参考数据标记为 0，将当前数据标记为 1
# 2. 训练分类器（通常采用梯度提升）
# 3. 计算折外 AUC。无法区分两组样本的分类器得分为二分之一，这正是无漂移时的表现。得分高出二分之一越多，说明两组样本在某种特征组合上的差异越大。因此，这种检验能检测到单看任何一个特征都看不出的漂移。

# %%
# 使用域分类器检测多变量漂移。数据框保留原始特征名。
result = domain_classifier(
    reference=baseline_features,
    current=covariate_drift_features,
    features=features,
)

domain_alert_level = policy_alert_level(
    result.auc,
    DOMAIN_AUC_WARNING_THRESHOLD,
    DOMAIN_AUC_CRITICAL_THRESHOLD,
)
# 显示文字：域分类器结果：
print("Domain Classifier Results:")
# 显示文字：交叉验证 AUC：`{result.auc:.4f}` +/- `{result.cv_auc_std:.4f}`
print(f"  Cross-validated AUC: {result.auc:.4f} +/- {result.cv_auc_std:.4f}")
# 显示文字：按规则判定的告警等级：`{domain_alert_level}`
print(f"  Policy alert level: {domain_alert_level}")

domain_status = {
    "OK": "[OK] No policy-level separation (AUC < 0.60)",
    "WARNING": "[WARN] Distribution-separation warning (0.60 <= AUC < 0.70)",
    "CRITICAL": "[ALERT] Critical multivariate separation (AUC >= 0.70)",
}[domain_alert_level]
print(f"\n{domain_status}")

# %% [markdown]
# 域分类器判断完整的特征向量是否像是来自新的市场状态，从而补充单变量指标。告警依据是按时间分块的交叉验证 AUC。用全部数据行拟合的最终模型仅用于对特征重要性排序。这样可以避免将训练集上的拟合效果或相邻的标的日观测误当成模型能在未见数据上区分两组样本的证据。

# %% [markdown]
# 分类器给出的特征重要性表明多变量信号主要来自哪些特征。这有助于风险团队把笼统的漂移告警转化为有明确先后次序的调查清单。


# %%
def plot_domain_classifier_results(result: DomainClassifierResult):
    # 中文说明
    # 展示域分类器的漂移检测结果。
    """Visualize domain classifier drift detection."""

    # 特征重要性 - 来自 polars 数据框
    fi_df = result.feature_importances.sort("importance").with_columns(
        pl.col("feature").replace_strict(FEATURE_LABELS, default=pl.col("feature")).alias("label")
    )

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=fi_df["label"].to_list(),
            x=fi_df["importance"].to_list(),
            orientation="h",
            marker_color=COLORS["blue"],
        )
    )

    top_feature = fi_df.tail(1)["label"][0]
    alert_level = policy_alert_level(
        result.auc,
        DOMAIN_AUC_WARNING_THRESHOLD,
        DOMAIN_AUC_CRITICAL_THRESHOLD,
    )
    # 显示文字：LightGBM 分裂次数
    fig.update_layout(
        title=(
            "Which features let a classifier tell the two samples apart"
            "<br><sup>Split counts from the final all-row domain classifier</sup>"
        ),
        xaxis_title="LightGBM split count",
        yaxis_title="Feature",
        height=400,
        margin=dict(l=120),
    )

    return fig


# %% [markdown]
# 我们预计，排名靠前的特征与 PSI 和 Wasserstein 距离显示变化最大的特征会有重合，但未必完全一致，因为分类器还能捕捉特征之间的交互作用。

# %%
fig = plot_domain_classifier_results(result)
# 显示文字：水平条形图显示域分类器使用各特征进行分裂的次数，从中可以看出分类器依靠哪些特征来区分两组样本。
show_plotly_with_alt(
    fig,
    "A horizontal bar chart of split counts per feature from the domain classifier, showing which features it relied on to separate the two samples.",
)

# %% [markdown]
# 如果图中某个特征占主导，应对漂移时可以从该信号入手。如果重要性较为分散，则提示市场状态可能发生了更广泛的变化，通常有必要扩大审查范围。

# %% [markdown]
# ---
#
# <a id="part-5-unified-drift-analysis"></a>
#
# ## 第 5 部分：统一漂移分析
#
# `analyze_drift()` 函数结合所有方法进行综合分析。

# %%
# 综合漂移分析
drift_summary = checked_drift_analysis(
    reference=baseline_features,
    current=covariate_drift_features,
    features=features,
)

print("=" * 60)
print("COMPREHENSIVE DRIFT ANALYSIS REPORT")
print("=" * 60)
# 显示文字：总体上是否检测到漂移：`{('[ALERT] YES' if drift_summary.overall_drifted else '[OK] NO')}`
print(f"\nOverall Drift Detected: {'[ALERT] YES' if drift_summary.overall_drifted else '[OK] NO'}")
# 显示文字：两种方法一致判定发生漂移的特征：`{drift_summary.drifted_features}`
print(f"Consensus Drifted Features: {drift_summary.drifted_features}")
# 显示文字：使用的方法：`{drift_summary.methods_used}`
print(f"Methods Used: {drift_summary.methods_used}")

# 显示文字：各特征的结果：
print("\nPer-Feature Results:")
for fr in drift_summary.feature_results:
    status = "[ALERT]" if fr.drifted else "[OK]"
    psi_val = f"{fr.psi_result.psi:.4f}" if fr.psi_result else "N/A"
    print(f"  {fr.feature:20} PSI={psi_val:>8} {status}")

if drift_summary.domain_classifier_result:
    domain_result = drift_summary.domain_classifier_result
    domain_level = policy_alert_level(
        domain_result.auc,
        DOMAIN_AUC_WARNING_THRESHOLD,
        DOMAIN_AUC_CRITICAL_THRESHOLD,
    )
    # 显示文字：域分类器 AUC：`{domain_result.auc:.4f}`
    print(f"\nDomain Classifier AUC: {domain_result.auc:.4f}")
    # 显示文字：按规则判定的告警等级：`{domain_level}`
    print(f"Policy alert level: {domain_level}")

# %% [markdown]
# 只有两种单变量方法均检出漂移，统一报告才会标记该特征。多变量告警单独列示。这样可避免对观测间依赖关系敏感的距离阈值在不知不觉中推翻 PSI 给出的稳定结论。

# %% [markdown]
# ---
#
# <a id="part-6-case-study---etf-rotational-momentum"></a>
#
# ## 第 6 部分：案例研究 - ETF 动量轮动
#
# 按季度监测日频股票动量策略的特征漂移。

# %% [markdown]
# <a id="a-real-drift-episode-quarter-by-quarter"></a>
#
# ### 逐季观察一次真实的漂移过程
#
# 以市场表现平常的 2019 年最后一个季度为基线。随后的 2020 年四个季度里，市场经历了暴跌、反弹和部分恢复。逐季观察能看到漂移出现后又部分逆转的过程，而不只是前后两个时点的对比。

# %%
QUARTER_WINDOWS = {
    "Q4_2019": ("2019-10-01", "2020-01-01"),
    "Q1_2020": ("2020-01-01", "2020-04-01"),
    "Q2_2020": ("2020-04-01", "2020-07-01"),
    "Q3_2020": ("2020-07-01", "2020-10-01"),
    "Q4_2020": ("2020-10-01", "2021-01-01"),
}

quarterly_data = {q: etf_window(s, e) for q, (s, e) in QUARTER_WINDOWS.items()}
quarters = ["Q1_2020", "Q2_2020", "Q3_2020", "Q4_2020"]

# %%
# 显示文字：季度数据集（真实 ETF 特征）：
print("Quarterly datasets (real ETF features):")
for q, df in quarterly_data.items():
    print(f"  {q}: {len(df):,} symbol-days")

# %% [markdown]
# 这组数据让监控器经历了市场从平静到暴跌、再到反弹的真实过程。2020 年第 1 季度出现新冠疫情引发的波动率飙升，第 2 季度市场强劲反弹，第 3 至第 4 季度部分恢复常态。目的是检验监控系统能否捕捉到这些转换，以及在分布仍与参考季度不同时，告警是否持续处于较高等级。

# %%
# 跟踪漂移随时间的变化
etf_features = ["momentum_20", "momentum_60", "volatility_20", "rsi_14", "volume_ratio"]
reference = quarterly_data["Q4_2019"]

drift_tracking = []

for quarter in quarters:
    current = quarterly_data[quarter]

    # 计算漂移指标
    summary = checked_drift_analysis(
        reference=reference,
        current=current,
        features=etf_features,
    )

    # 从各特征的结果中提取 PSI 值
    psi_values = [fr.psi_result.psi for fr in summary.feature_results if fr.psi_result]
    avg_psi = np.mean(psi_values) if psi_values else 0
    max_psi = max(psi_values) if psi_values else 0

    # 找出漂移最大的特征
    most_drifted = None
    if psi_values:
        max_idx = np.argmax(psi_values)
        most_drifted = summary.feature_results[max_idx].feature

    drift_tracking.append(
        {
            "quarter": quarter,
            "has_drift": summary.overall_drifted,
            "avg_psi": avg_psi,
            "max_psi": max_psi,
            "domain_auc": summary.domain_classifier_result.auc
            if summary.domain_classifier_result
            else 0.5,
            "most_drifted": most_drifted,
        }
    )

# %%
drift_df = pd.DataFrame(drift_tracking)
drift_df["quarter_label"] = drift_df["quarter"].str.replace("_", " ")
drift_df["feature_label"] = drift_df["most_drifted"].map(FEATURE_LABELS)

# %% [markdown]
# 仪表板汇总了交易团队在日常监控中需要查看的结果。结合平均 PSI、域分类器的折外 AUC、漂移最大的特征以及告警序列，可以判断市场环境是在逐渐偏离参考窗口，还是仅出现了一次偶发异常。

# %%
fig = make_subplots(
    rows=2,
    cols=2,
    subplot_titles=(
        "Average PSI Over Time",
        "Domain Classifier AUC",
        "Maximum feature PSI",
        "Drift Alert Timeline",
    ),
)

# 平均 PSI
_ = fig.add_trace(
    go.Scatter(
        x=drift_df["quarter_label"],
        y=drift_df["avg_psi"],
        mode="lines+markers",
        name="Avg PSI",
        marker=dict(size=10, color=COLORS["blue"]),
    ),
    row=1,
    col=1,
)
_ = fig.add_hline(
    y=PSI_WARNING_THRESHOLD, line_dash="dash", line_color=COLORS["amber"], row=1, col=1
)
_ = fig.add_hline(
    y=PSI_CRITICAL_THRESHOLD, line_dash="dash", line_color=COLORS["negative"], row=1, col=1
)

# %% [markdown]
# 相邻的子图按相同的告警分级规则展示两组样本在多变量层面的可区分程度。

# %%
# 域分类器 AUC
colors = [
    ALERT_COLORS[
        policy_alert_level(
            auc,
            DOMAIN_AUC_WARNING_THRESHOLD,
            DOMAIN_AUC_CRITICAL_THRESHOLD,
        )
    ]
    for auc in drift_df["domain_auc"]
]
_ = fig.add_trace(
    go.Bar(
        x=drift_df["quarter_label"],
        y=drift_df["domain_auc"],
        marker_color=colors,
        name="Domain AUC",
    ),
    row=1,
    col=2,
)
_ = fig.add_hline(
    y=DOMAIN_AUC_WARNING_THRESHOLD,
    line_dash="dash",
    line_color=COLORS["amber"],
    row=1,
    col=2,
)
_ = fig.add_hline(
    y=DOMAIN_AUC_CRITICAL_THRESHOLD,
    line_dash="dash",
    line_color=COLORS["negative"],
    row=1,
    col=2,
)

# %%
# 漂移最大的特征
_ = fig.add_trace(
    go.Scatter(
        x=drift_df["quarter_label"],
        y=drift_df["max_psi"],
        mode="lines+markers",
        name="Max PSI",
        customdata=drift_df["feature_label"],
        hovertemplate=("%{x}<br>Maximum PSI=%{y:.3f}<br>Feature=%{customdata}<extra></extra>"),
        line=dict(color=COLORS["copper"]),
        marker=dict(size=15, color=COLORS["copper"]),
    ),
    row=2,
    col=1,
)

# 告警时间线
alert_colors = [COLORS["positive"] if not d else COLORS["negative"] for d in drift_df["has_drift"]]
_ = fig.add_trace(
    go.Scatter(
        x=drift_df["quarter_label"],
        y=["Drift" if drift else "Stable" for drift in drift_df["has_drift"]],
        mode="markers+text",
        text=["Alert" if drift else "OK" for drift in drift_df["has_drift"]],
        textposition="top center",
        name="Drift Alert",
        marker=dict(size=30, color=alert_colors, symbol="circle"),
    ),
    row=2,
    col=2,
)

# %%
# 显示文字：ETF 特征漂移在 2020 年市场反弹期间达到峰值，到年末仍处于高位
fig.update_layout(
    title="ETF drift peaks during the 2020 rebound and remains elevated at year-end",
    height=650,
    showlegend=False,
)
fig.update_xaxes(title_text="Quarter", row=1, col=1)
# 显示文字：平均 PSI
fig.update_yaxes(title_text="Mean PSI", rangemode="tozero", row=1, col=1)
fig.update_xaxes(title_text="Quarter", row=1, col=2)
# 显示文字：交叉验证 AUC
fig.update_yaxes(title_text="Cross-validated AUC", range=[0, 1], row=1, col=2)
fig.update_xaxes(title_text="Quarter", row=2, col=1)
# 显示文字：最大 PSI
fig.update_yaxes(title_text="Maximum PSI", rangemode="tozero", row=2, col=1)
fig.update_xaxes(title_text="Quarter", row=2, col=2)
# 显示文字：告警状态
fig.update_yaxes(
    title_text="Alert state",
    categoryorder="array",
    categoryarray=["Stable", "Drift"],
    row=2,
    col=2,
)
# 显示文字：四幅子图共用按季度划分的横轴，分别展示平均 PSI、域分类器的交叉验证 AUC、最大 PSI，以及由此得到的告警状态。两幅 PSI 子图中的曲线都在图示的第二个季度达到峰值，随后回落。平均 PSI 始终高于下方两条表示阈值的虚线，最大 PSI 子图则没有绘制阈值线。四个季度的 AUC 柱都高于两条阈值虚线，四个告警标记也都位于漂移状态。
show_plotly_with_alt(
    fig,
    "Four panels sharing a quarterly horizontal axis: mean PSI, cross-validated AUC from the domain classifier, maximum PSI, and the resulting alert state. Both PSI panels peak in the second quarter shown and fall back after it, the mean-PSI series staying above the two dashed thresholds drawn beneath it while the maximum-PSI panel carries no threshold lines at all. The AUC bars clear both of their dashed thresholds in each of the four quarters, and each of the four alert markers sits in the drift state.",
)

# %% [markdown]
# 仪表板将原始漂移数据表转化为告警升级时间线。在指定的回看窗口内，
# 多次告警可以触发风险复核，而重新训练仍要求观察到性能
# 下降。

# %% [markdown]
# ---
#
# <a id="part-7-case-study---crypto-perpetual-premium-rapid-drift"></a>
#
# ## 第 7 部分：案例研究——加密货币永续合约溢价（快速漂移）
#
# 加密货币市场的状态变化很快。这里每次比较都选取一段为期一个月的行情，
# 使用逐小时的特征记录。本例并未模拟每小时或每周一次的
# 监测频率。

# %% [markdown]
# 特征构建函数按交易标的和时间戳将小时级 OHLCV 数据与溢价指数合并，然后
# 在保持观测频率不变的情况下滚动计算输入特征。


# %%
def crypto_feature_panel() -> pl.DataFrame:
    # 中文说明
    # 根据真实 OHLCV 数据和资金费率溢价数据计算加密货币永续合约特征。
    """Compute crypto perp features from real OHLCV and funding-premium data."""

    perp = load_crypto_perps()
    premium = load_crypto_premium().select("timestamp", "symbol", "premium_index_close")
    return (
        perp.sort(["symbol", "timestamp"])
        .with_columns(ret_1h=pl.col("close").pct_change().over("symbol"))
        .with_columns(
            volatility_1h=pl.col("ret_1h").rolling_std(24).over("symbol"),
            volume_ratio=(pl.col("volume") / pl.col("volume").rolling_mean(168)).over("symbol"),
            mom_24h=(pl.col("close") / pl.col("close").shift(24) - 1).over("symbol"),
        )
        .join(premium, on=["timestamp", "symbol"], how="left")
        .sort(["symbol", "timestamp"])
        .with_columns(pl.col("premium_index_close").forward_fill().over("symbol"))
    )


# %%
crypto_features = ["premium_index_close", "volatility_1h", "volume_ratio", "mom_24h"]
crypto_panel = crypto_feature_panel()

# %% [markdown]
# 窗口辅助函数选取指定的一个月行情，仅返回各项特征值均完整的记录。


# %%
def crypto_window(start: str, end: str) -> pd.DataFrame:
    # 中文说明
    # 按日期时间窗口截取加密货币面板数据，并以 pandas 数据框返回特征。
    """Slice the crypto panel by datetime window and return a pandas feature frame."""

    return (
        crypto_panel.filter(
            (pl.col("timestamp") >= pl.lit(start).str.to_datetime(time_zone="UTC"))
            & (pl.col("timestamp") < pl.lit(end).str.to_datetime(time_zone="UTC"))
        )
        .select("timestamp", *crypto_features)
        .drop_nulls()
        .to_pandas()
    )


# %% [markdown]
# <a id="drift-that-arrives-in-days-rather-than-quarters"></a>
#
# ### 几天内就会出现的漂移
#
# ETF 案例中的漂移历经数个季度。加密货币市场的变化更快：基准窗口取自
# 2021 年初一个普通月份，对比窗口依次涵盖另一个牛市月份、随后的一轮上涨、
# 一种大型稳定币的崩盘及其余波。若按季度复核来校准监测器，
# 等到发现中间窗口的变化时，早已错过了应对时机。

# %%
baseline_crypto = crypto_window("2021-01-01", "2021-02-01")
regimes = {
    "Apr 2021 (Bull market)": crypto_window("2021-04-01", "2021-05-01"),
    "Oct 2021 (Bull rally)": crypto_window("2021-10-01", "2021-11-01"),
    "May 2022 (LUNA crisis)": crypto_window("2022-05-01", "2022-06-01"),
    "Sep 2022 (Post-LUNA)": crypto_window("2022-09-01", "2022-10-01"),
}

# 显示文字：基准期（2021 年 1 月）：`{len(baseline_crypto):,}` 条标的小时记录
print(f"Baseline (Jan 2021): {len(baseline_crypto):,} symbol-hours")
for label, df in regimes.items():
    print(f"  {label}: {len(df):,} symbol-hours")

# %% [markdown]
# 加密货币案例将 2021 年初的基准窗口与后来的牛市、危机和危机后窗口
# 进行比较。这些标签只描述各段行情，并不意味着任何窗口在统计上都是
# 稳定的。监测器必须根据数据作出判断。

# %%
# 分析不同市场状态下的漂移
crypto_drift = []

for period, current in regimes.items():
    summary = checked_drift_analysis(
        reference=baseline_crypto,
        current=current,
        features=crypto_features,
    )

    # 按特征提取 PSI
    psi_by_feature = {
        fr.feature: fr.psi_result.psi for fr in summary.feature_results if fr.psi_result
    }

    crypto_drift.append(
        {
            "period": period,
            "has_drift": summary.overall_drifted,
            "domain_auc": summary.domain_classifier_result.auc
            if summary.domain_classifier_result
            else 0.5,
            **{f"psi_{f}": psi_by_feature.get(f, 0) for f in crypto_features},
        }
    )

crypto_drift_df = pd.DataFrame(crypto_drift)

# %% [markdown]
# 色标采用对数刻度。危机窗口中的 PSI 值比告警区间高出几个数量级。
# 如果采用线性刻度，这少数几个单元格就会把所有警告级别的数值都挤到
# 色标底端，使它们看起来毫无差别。

# %%
# 各特征在不同时期的 PSI 热力图
psi_matrix = crypto_drift_df[[f"psi_{f}" for f in crypto_features]].values
log_psi = np.log1p(psi_matrix)
period_labels = [period.split(" (")[0] for period in crypto_drift_df["period"]]
feature_labels = ["Premium index", "1-hour volatility", "Volume ratio", "24-hour momentum"]

fig = make_subplots(
    rows=1,
    cols=2,
    specs=[[{"type": "heatmap"}, {"type": "bar"}]],
    column_widths=[0.72, 0.28],
    subplot_titles=("Feature PSI by market window", "Multivariate separation"),
)
_ = fig.add_trace(
    go.Heatmap(
        z=log_psi.T,
        x=period_labels,
        y=feature_labels,
        colorscale=[
            [0.0, COLORS["bg_light"]],
            [0.35, COLORS["amber"]],
            [1.0, COLORS["negative"]],
        ],
        customdata=psi_matrix.T,
        hovertemplate="%{y}<br>%{x}<br>PSI=%{customdata:.3f}<extra></extra>",
        colorbar=dict(
            title="PSI",
            tickvals=np.log1p([0, 0.1, 0.25, 1, 5, 10]),
            ticktext=["0", "0.10", "0.25", "1", "5", "10"],
        ),
        zmin=0,
        zmax=np.log1p(10),
    ),
    row=1,
    col=1,
)

# %% [markdown]
# 第二幅子图汇总了同样四个窗口中多变量分布的可区分程度。

# %%
_ = fig.add_trace(
    go.Bar(
        x=period_labels,
        y=crypto_drift_df["domain_auc"],
        marker_color=[
            ALERT_COLORS[
                policy_alert_level(
                    value,
                    DOMAIN_AUC_WARNING_THRESHOLD,
                    DOMAIN_AUC_CRITICAL_THRESHOLD,
                )
            ]
            for value in crypto_drift_df["domain_auc"]
        ],
        showlegend=False,
    ),
    row=1,
    col=2,
)
_ = fig.add_hline(
    y=DOMAIN_AUC_WARNING_THRESHOLD,
    line_dash="dash",
    line_color=COLORS["amber"],
    row=1,
    col=2,
)
_ = fig.add_hline(
    y=DOMAIN_AUC_CRITICAL_THRESHOLD,
    line_dash="dash",
    line_color=COLORS["negative"],
    row=1,
    col=2,
)

# %% [markdown]
# 统一的布局使两幅诊断图彼此对齐，同时保留各自的刻度。

# %%
# 显示文字：危机期间及危机过后，溢价指数的漂移最为突出
fig.update_layout(
    title="Premium-index drift dominates the crisis and post-crisis windows",
    height=520,
    margin=dict(l=150, r=40, b=90, t=100),
    showlegend=False,
)
# 显示文字：市场观测窗口
fig.update_xaxes(title_text="Market window", tickangle=0, row=1, col=1)
fig.update_yaxes(title_text="Feature", row=1, col=1)
fig.update_xaxes(title_text="Market window", tickangle=-30, row=1, col=2)
# 显示文字：交叉验证 AUC
fig.update_yaxes(title_text="Cross-validated AUC", range=[0, 1], row=1, col=2)
# 显示文字：两幅子图并排展示相同的市场观测窗口。左图是各项加密货币特征的 PSI 热力图，靠下的两行颜色最深，在较晚的窗口中又以最底行颜色最深。右图用柱形表示各窗口中域分类器的交叉验证 AUC，并用两条虚线标出阈值。第一根柱介于两条虚线之间，其余各柱均高于两条虚线。
show_plotly_with_alt(
    fig,
    "Two panels side by side over the same market windows. On the left a heatmap of PSI by crypto feature, with the two lower feature rows carrying the strongest colour and the bottom row strongest in the later windows; on the right the cross-validated domain AUC per window as bars against two dashed thresholds, the first bar between the two and the rest above both.",
)

# %% [markdown]
# 从热力图上很容易看出各特征变化的先后顺序。我们不必笼统地问是否存在漂移，
# 而能看出哪些输入最先变化，哪些输入同时变得不稳定。

# %% [markdown]
# ---
#
# <a id="part-8-production-monitoring-workflow"></a>
#
# ## 第 8 部分：生产环境中的监测流程
#
# 在生产流水线中实现漂移检测。


# %% [markdown]
# 本节将前面的指标封装为一个监测对象，并明确设定告警阈值。
# 将配置与执行分开，便于查看和调整
# 治理规则。


# %%
@dataclass
class DriftMonitorConfig:
    # 中文说明
    # 生产环境中的漂移监测配置。
    """Configuration for production drift monitoring."""

    feature_columns: list[str]
    psi_warning_threshold: float = PSI_WARNING_THRESHOLD
    psi_critical_threshold: float = PSI_CRITICAL_THRESHOLD
    domain_auc_warning_threshold: float = DOMAIN_AUC_WARNING_THRESHOLD
    domain_auc_critical_threshold: float = DOMAIN_AUC_CRITICAL_THRESHOLD
    min_samples_for_check: int = 100


# %% [markdown]
# 该监测器只保留必要的控制循环：与参考窗口进行比较，记录最重要的诊断结果，
# 并根据近期告警的出现情况判断是否有必要重新训练。


# %%
def summarize_drift_check(
    summary: DriftSummaryResult,
    config: DriftMonitorConfig,
    timestamp: str,
) -> dict:
    # 中文说明
    # 从已完成的漂移分析中提取决策规则所需的字段。
    """Extract the policy-facing fields from a completed drift analysis."""

    psi_by_feature = {
        result.feature: result.psi_result.psi
        for result in summary.feature_results
        if result.psi_result
    }
    max_psi = max(psi_by_feature.values()) if psi_by_feature else 0
    domain_auc = summary.domain_classifier_result.auc if summary.domain_classifier_result else 0.5
    most_drifted = max(psi_by_feature, key=psi_by_feature.get) if psi_by_feature else None
    alert_level = combined_alert_level(
        max_psi,
        domain_auc,
        psi_warning_threshold=config.psi_warning_threshold,
        psi_critical_threshold=config.psi_critical_threshold,
        domain_auc_warning_threshold=config.domain_auc_warning_threshold,
        domain_auc_critical_threshold=config.domain_auc_critical_threshold,
    )
    return {
        "timestamp": timestamp,
        "status": alert_level,
        "max_psi": max_psi,
        "domain_auc": domain_auc,
        "most_drifted_feature": most_drifted,
        "psi_by_feature": psi_by_feature,
    }


# %% [markdown]
# 有状态的监测器保存参考数据和告警历史，上面的辅助函数负责提取结果，
# 使控制循环中的方法保持简洁。


# %%
class ProductionDriftMonitor:
    # 中文说明
    # 漂移监测控制循环的教学实现。
    """Teaching implementation of a drift-monitoring control loop."""

    def __init__(self, reference_df: pd.DataFrame, config: DriftMonitorConfig):
        self.reference_df = reference_df
        self.config = config
        self.drift_history = []

    def check_drift(self, current_df: pd.DataFrame, timestamp: str) -> dict:
        # 中文说明
        # 检查是否存在漂移，若检测到漂移则返回告警。
        """Check for drift and return alert if detected."""
        if len(current_df) < self.config.min_samples_for_check:
            return {"status": "insufficient_data", "samples": len(current_df)}
        summary = checked_drift_analysis(
            reference=self.reference_df,
            current=current_df,
            features=self.config.feature_columns,
            psi_warning_threshold=self.config.psi_warning_threshold,
            psi_critical_threshold=self.config.psi_critical_threshold,
            domain_auc_warning_threshold=self.config.domain_auc_warning_threshold,
            domain_auc_critical_threshold=self.config.domain_auc_critical_threshold,
        )
        result = summarize_drift_check(summary, self.config, timestamp)
        self.drift_history.append(result)
        return result

    def get_dashboard_data(self) -> pd.DataFrame:
        # 中文说明
        # 获取漂移历史，供仪表板绘图使用。
        """Get drift history for dashboard visualization."""
        return pd.DataFrame(self.drift_history)

    def should_retrain(self, performance_degraded: bool, lookback: int = 5) -> tuple[bool, str]:
        # 中文说明
        # 要求性能已经下降，且回看窗口内累计出现足够多次告警。
        """Require performance degradation and enough alerts anywhere in the lookback."""
        if not performance_degraded:
            return False, "No realized-performance degradation supplied"
        if len(self.drift_history) < lookback:
            return False, "Insufficient history"
        recent = self.drift_history[-lookback:]
        return alert_count_condition([record["status"] for record in recent])


# %%
# 用法演示
config = DriftMonitorConfig(
    feature_columns=crypto_features,
    psi_warning_threshold=PSI_WARNING_THRESHOLD,
    psi_critical_threshold=PSI_CRITICAL_THRESHOLD,
    domain_auc_warning_threshold=DOMAIN_AUC_WARNING_THRESHOLD,
    domain_auc_critical_threshold=DOMAIN_AUC_CRITICAL_THRESHOLD,
)

monitor = ProductionDriftMonitor(baseline_crypto, config)

# 对选定的行情窗口运行监测器
# 显示文字：生产环境漂移监测模拟：
print("Production Drift Monitoring Simulation:")
print("=" * 60)

for period, data in regimes.items():
    result = monitor.check_drift(data, period)

    status_emoji = (
        "[ALERT]"
        if result["status"] == "CRITICAL"
        else "[WARN]"
        if result["status"] == "WARNING"
        else "[OK]"
    )
    print(f"\n{status_emoji} {result['timestamp']}")
    print(f"   Status: {result['status']}")
    # 显示文字：最大 PSI：`{result['max_psi']:.4f}`
    print(f"   Max PSI: {result['max_psi']:.4f}")
    # 显示文字：域分类器 AUC：`{result['domain_auc']:.4f}`
    print(f"   Domain AUC: {result['domain_auc']:.4f}")
    # 显示文字：漂移最大的特征：`{result['most_drifted_feature']}`
    print(f"   Most Drifted: {result['most_drifted_feature']}")

# 检查是否需要重新训练
should_retrain, reason = monitor.should_retrain(performance_degraded=False, lookback=4)
print(f"\n{'=' * 60}")
# 显示文字：重新训练建议：`{('YES [RETRAIN]' if should_retrain else 'NO [OK]')}`
print(f"Retraining Recommendation: {'YES [RETRAIN]' if should_retrain else 'NO [OK]'}")
print(f"Reason: {reason}")

# %% [markdown]
# 本模拟演示的是运行中的决策规则，所用阈值未经生产环境调优。
# 最近 `lookback` 次检查中，只要累计出现两次严重告警或三次警告，
# 就满足告警次数条件。选取的行情窗口在日历上并不连续，
# 而重新训练仍要求用标签衡量的性能已经下降。

# %% [markdown]
# ---
#
# <a id="part-9-best-practices-and-recommendations"></a>
#
# ## 第 9 部分：最佳实践与建议
#
# <a id="when-to-use-each-method"></a>
#
# ### 各种方法的适用场景
#
# | 方法 | 最适用的场景 | 局限性 |
# |--------|----------|-------------|
# | **PSI** | 满足监管合规要求、快速检查 | 对分箱方式敏感，忽略取值顺序 |
# | **Wasserstein 距离** | 连续特征，结果易于解释 | 每次只能分析一个特征 |
# | **域分类器** | 多变量漂移、复杂模式 | 需要更多数据，可解释性较弱 |
#
# <a id="demonstration-workflow"></a>
#
# ### 示例流程
#
# 1. **定期复核**：将当前为期一个月的窗口与参考窗口比较。
# 2. **逐小时记录**：每行记录的时间间隔表示输入数据的粒度，并不决定监测频率。
# 3. **警告或严重告警**：调查受影响的特征及策略运行时的市场状态。
# 4. **重新训练决策**：要求回看窗口内累计告警次数达到规定值，且性能已经下降。
#
# <a id="what-goes-wrong"></a>
#
# ### 常见误区
#
# 1. **每次告警都重新训练。** 每次重新训练都用更短、更新的窗口拟合模型，
#    这会增大模型方差，下一次告警也必然来得更早。漂移告警值得调查，
#    但仅凭告警不足以决定重新拟合。
# 2. **把特征漂移当作模型失效。** 输入发生变化，并不意味着输入与结果之间的关系
#    也发生了变化。即使遇到从未见过的分布，模型也可能运行良好；即使输入分布
#    与训练时完全相同，模型也可能失效。后一种情况属于概念漂移，
#    这里的指标都无法检测到它。
# 3. **用过小的样本计算指标并据此告警。** 只用几百行数据计算 PSI，
#    即使没有实际漂移，相邻窗口的 PSI 也会大幅波动。必须同时设定告警阈值
#    和窗口大小。
# 4. **只监测输入，忽略结果。** 漂移在损害性能时才值得关注。
#    如果监测器从不把漂移与性能联系起来，它就像在播报天气，只说环境如何变化。

# %% [markdown]
# <a id="drift-detection-quick-reference"></a>
#
# ### 漂移检测速查表
#
# 两项指标的告警区间由笔记本开头打印的参数确定。
#
# **行动矩阵**
#
# | 漂移状态 | 性能 | 行动 |
# |-------------|-------------|--------|
# | 有漂移 | 正常 | 继续监测，无需重新训练 |
# | 有漂移 | 下降 | 按回看窗口内累计告警是否达到规定次数来决定是否重新训练 |
# | 无漂移 | 下降 | 检查是否存在概念漂移 |
# | 无漂移 | 正常 | 继续监测 |

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结

# %% tags=["results"]
etf_psi_rank = sorted(psi_results.items(), key=lambda item: item[1].psi, reverse=True)
peak_quarter = drift_df.loc[drift_df["avg_psi"].idxmax()]
crypto_psi_columns = [f"psi_{feature}" for feature in crypto_features]
crypto_peak_column = crypto_drift_df[crypto_psi_columns].max().idxmax()
crypto_peak_feature = crypto_peak_column.removeprefix("psi_")
crypto_peak_value = crypto_drift_df[crypto_peak_column].max()
critical_alerts = sum(record["status"] == "CRITICAL" for record in monitor.drift_history)
# 显示文字：在各项 ETF 特征中，**`{etf_psi_rank[0][0]}`** 的 PSI 最大，为 **`{etf_psi_rank[0][1].psi:.2f}`**。在季度面板中，平均 PSI 于 **`{peak_quarter['quarter_label']}`** 达到峰值 **`{peak_quarter['avg_psi']:.2f}`**。在加密货币面板中，单项读数最高的是 **`{crypto_peak_feature}`**，达到 **`{crypto_peak_value:.2f}`**。生产监测器在整个监测期间共发出 **`{critical_alerts}` 次严重告警**。
display(
    Markdown(
        f"Across the ETF features, **{etf_psi_rank[0][0]}** carries the largest PSI at "
        f"**{etf_psi_rank[0][1].psi:.2f}**. Mean PSI across the quarterly panel peaks in "
        f"**{peak_quarter['quarter_label']}** at **{peak_quarter['avg_psi']:.2f}**. On the crypto "
        f"panel the "
        f"largest single reading is **{crypto_peak_feature}** at **{crypto_peak_value:.2f}**. The "
        f"production monitor raised **{critical_alerts} critical alerts** over its history."
    )
)

# %% [markdown]
# 1. **选择有充分依据的参考窗口来衡量漂移。** 这里的每个数值都是比较结果，
#    因而都受基准窗口所含行情的影响。用平静期作基准，会让普通波动看起来也像漂移；
#    若基准窗口涵盖一次危机，下一次危机也会落入参考范围，
#    监测器便不会发出告警。
#
# 2. **既要看指数，也要看各箱的贡献。** PSI 是各箱贡献之和，均匀偏移和某个箱变空
#    都可能产生相同的总值。通常只有后一种情况意味着数据有问题，
#    也只有查看分箱明细才能区分这两种情况。
#
# 3. **逐项检查特征的同时，也要进行多变量检查。** 各特征可能仍在各自的历史范围内，
#    但联合分布已经改变，例如原有的相关性失效，或出现过去从未有过的特征组合。
#    专门训练来区分两组样本的分类器能够发现这类变化，
#    单特征指标则做不到。
#
# 4. **域分类器的交叉验证应按时间块划分各折，避免随机划分。** 时间相邻的记录几乎相同，
#    随机划分会让分类器记住特定时段，即使没有任何漂移也能取得高分。
#    这正是检测到漂移与检测到自相关之间的区别。
#
# 5. **根据所监测市场的变化速度设定监测频率。** 这里的 ETF 行情历经数个季度，
#    加密货币行情却在几天内就发生变化。按月复核能够捕捉前者，
#    但等到发现后者时，早已错过应对时机。
#
# 6. **同时出现漂移和性能下降时才重新训练。** 单有漂移，足以启动调查。
#    若仅凭漂移就重新训练，每次都会缩短训练窗口，提高下次告警的可能性，
#    如此循环往复，起不到控制作用。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 告警阈值采用常见的经验值。这里没有选取一段已知是否发生过漂移的时期来校准阈值，
#   因此这些阈值只体现了惯例如何划界，无法说明这组数据本身支持
#   怎样的界限。
# - 两个面板的窗口都是围绕已知发生过漂移的行情手动选取的。
#   这样选适合演示指标如何工作，却不适合估计指标在常态下触发告警的频率，
#   而设定生产阈值恰恰要以这一频率为依据。
# - 监测漂移时没有同步跟踪模型性能。重新训练规则的第二个条件是性能下降，
#   本笔记本直接传入这一标志，并未实际测量性能，因此从漂移到性能再到决策的流程
#   只作了演示，尚未形成闭环。
# - PSI 取决于分箱方式。这里用参考样本的分位数固定分箱边界，
#   改变箱数会使报告的每个 PSI 值都发生变化。
#
# **下一步**：`08_ml_exit_signals` 将构建分别负责入场和离场的双模型架构，此前
# `02_exit_strategies` 中的离场规则暂时代替了这一架构。
#
# **本书对应章节**：第 19 章，第 19.7 节和第 19.8 节。
