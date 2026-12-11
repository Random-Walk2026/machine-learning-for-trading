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
# <a id="risk-premium-pca-pricing-information-in-latent-factors"></a>
#
# # 风险溢价主成分分析：潜在因子中的定价信息
#
# **Docker 镜像**：`ml4t`
#
# **第 14 章：潜在因子模型**
#
# 主成分分析偏好收益方差大的方向。风险溢价主成分分析（RP-PCA；Lettau 和 Pelger，2020）还会奖励能解释平均收益横截面差异的方向：
#
# $$M_\kappa=\Sigma+\kappa\,\bar r\bar r^{\top}.$$
#
# $M_\kappa$ 的前几个特征向量定义静态因子组合。令 $\kappa=0$，即得到普通的协方差 PCA。取正值时，第一阶段会更加重视那些虽方差不大、却含有定价信息的方向。
#
# **学习目标**
#
# - 根据修改后的协方差矩阵实现 RP-PCA；
# - 区分训练期的均值拟合与评估期的协方差重构；
# - 比较载荷空间，而不依赖任意确定的因子符号；
# - 逐期更新，产生提前一天的因子预测与资产收益预测。
#
# **评估约定**：载荷映射只用时间分割点之前的数据拟合。
# 在每个评估决策时，当前收益及其投影得到的因子已经可见，随后才预测下一期因子溢价。评估窗口供教学演示，既不是为最后测量封存的留出集，也不用于在模型之间作选择。预先指定的预测模型采用 $\kappa=10$。
#
# **资产池局限**：数据取自一组按现状整理的 ETF，因此该
# 面板适合讲解方法，不能支持不受幸存者偏差影响的历史策略结论。只根据训练窗口确定资产资格，且不填补任何缺失收益。
#
# **先修内容**：[`01_pca_equity_sectors`](01_pca_equity_sectors.ipynb) 与
# [`04_ipca`](04_ipca.ipynb)
#
# **书中对应内容**：第 14.5 节“用进阶模型连接经济学与统计学”
#
# **下一篇**：[`06_conditional_autoencoder`](06_conditional_autoencoder.ipynb)
# 使用神经网络取代静态线性载荷映射。

# %% [markdown]
# <a id="1-setup"></a>
#
# ## 1. 准备工作

# %%
# 中文说明
# 估计 RP-PCA 因子，并评估时间对齐正确的逐期向前预测。
"""Estimate RP-PCA factors and evaluate correctly aligned walk-forward forecasts."""

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from ml4t.diagnostic.metrics import cross_sectional_ic_series
from ml4t.diagnostic.metrics.uncertainty import compute_ic_uncertainty
from scipy.linalg import eigh

from data import load_etfs
from utils.reproducibility import set_global_seeds
from utils.style import (
    COLORS,
    FIGSIZE,
    add_message_title,
    ml4t_palette,
    show_with_alt,
    zero_line,
)

# %% tags=["parameters"]
N_FACTORS = 5
KAPPAS = [0.0, 1.0, 5.0, 10.0, 50.0, 100.0, 500.0]
FOCUS_KAPPA = 10.0
TRAIN_FRAC = 0.7
START_DATE = "2006-01-01"
END_DATE = "2024-12-31"
MAX_SYMBOLS = 0
EWMA_HALF_LIFE = 60
N_BOOTSTRAP = 2_000
SEED = 42

set_global_seeds(SEED)

# %% [markdown]
# <a id="2-build-a-balanced-training-defined-panel"></a>
#
# ## 2. 按训练期资格构建平衡面板
#
# 先计算收益、再透视为宽表，以避免把价格缺失误认为零收益。初始宽表保留空值，使资格筛选能区分真正的零收益与基金成立前本来就不存在的观测。

# %%
etf_data = load_etfs(start_date=START_DATE, end_date=END_DATE)
etf_returns = (
    etf_data.sort(["symbol", "timestamp"])
    .with_columns(pl.col("close").pct_change().over("symbol").alias("return"))
    .drop_nulls(subset=["return"])
)
return_wide = etf_returns.pivot(
    on="symbol",
    index="timestamp",
    values="return",
).sort("timestamp")

# %% [markdown]
# 仅当一个标的在每个训练日均有收益观测时才有资格入选，这条规则在评估开始前即已固定。结果选出的 59 只 ETF 碰巧也有完整的评估期历史，下文会核实这一点。


# %%
def training_complete_symbols(
    wide_returns: pl.DataFrame,
    train_end: int,
    max_symbols: int = 0,
) -> list[str]:
    # 中文说明
    # 选取训练历史完整的标的，并按字母顺序稳定排序。
    """Select alphabetically stable symbols with complete training histories."""
    candidates = [column for column in wide_returns.columns if column != "timestamp"]
    null_counts = wide_returns[:train_end].select(candidates).null_count().row(0, named=True)
    eligible = sorted(symbol for symbol, count in null_counts.items() if count == 0)
    return eligible[:max_symbols] if max_symbols > 0 else eligible


# %%
panel_size = return_wide.height
split_index = int(panel_size * TRAIN_FRAC)
symbols = training_complete_symbols(return_wide, split_index, MAX_SYMBOLS)
balanced = return_wide.select(["timestamp", *symbols])
evaluation_nulls = balanced[split_index:].select(symbols).null_count().sum_horizontal().item()
if evaluation_nulls:
    raise ValueError(f"Evaluation panel contains {evaluation_nulls} missing returns")

dates = balanced["timestamp"].to_numpy()
returns = balanced.select(symbols).to_numpy().astype(np.float64)
train_returns = returns[:split_index]
decision_returns = returns[split_index:-1]
target_returns = returns[split_index + 1 :]
decision_timestamps = dates[split_index:-1]

# 显示文字：平衡面板：`{len(returns):,}` 个日期、`{len(symbols)}` 只 ETF，训练期=`{len(train_returns):,}`，逐期决策数=`{len(target_returns):,}`，缺失的评估期收益数=`{evaluation_nulls}`
print(
    f"Balanced panel: {len(returns):,} dates, {len(symbols)} ETFs, "
    f"train={len(train_returns):,}, walk-forward decisions={len(target_returns):,}, "
    f"missing evaluation returns={evaluation_nulls}"
)
# 显示文字：日期范围：`{dates[0]}` 至 `{dates[-1]}`
print(f"Date range: {dates[0]} to {dates[-1]}")

# %% [markdown]
# 一日预测目标的对齐关系是明确的：每个决策日的当前收益用于更新第二阶段历史，下一行才是评估目标。因此，在第一阶段拟合与首次预测目标之间，当前这一行提供了一期的间隔。

# %%
assert len(decision_returns) == len(target_returns) == len(decision_timestamps)
assert np.isfinite(returns).all()

# %% [markdown]
# <a id="3-stage-1-fit-rp-pca"></a>
#
# ## 3. 第一阶段：拟合 RP-PCA
#
# 协方差和均值向量均只在训练窗口中估计。用确定性规则固定特征向量的符号，因为改变符号、或在特征值相同的子空间内旋转，都不会改变拟合出的子空间。


# %%
def fit_rppca(
    training_returns: np.ndarray,
    n_factors: int,
    kappa: float,
) -> dict[str, np.ndarray | float]:
    # 中文说明
    # 将中心化协方差加上经加权的均值向量外积，据此拟合 RP-PCA。
    """Fit RP-PCA from a centered covariance plus a weighted mean outer product."""
    mean_returns = training_returns.mean(axis=0)
    covariance = np.cov(training_returns, rowvar=False)
    pricing_matrix = covariance + kappa * np.outer(mean_returns, mean_returns)
    eigenvalues, eigenvectors = eigh(pricing_matrix)
    order = np.argsort(eigenvalues)[::-1]
    loadings = eigenvectors[:, order[:n_factors]]
    anchors = np.argmax(np.abs(loadings), axis=0)
    signs = np.sign(loadings[anchors, np.arange(n_factors)])
    signs[signs == 0] = 1
    loadings *= signs
    factors = training_returns @ loadings
    factor_sharpes = factors.mean(axis=0) / factors.std(axis=0, ddof=1) * np.sqrt(252)
    return {
        "kappa": kappa,
        "mean_returns": mean_returns,
        "loadings": loadings,
        "factors": factors,
        "eigenvalues": eigenvalues[order],
        "factor_sharpes": factor_sharpes,
    }


# %% [markdown]
# 定价拟合衡量的是载荷子空间对训练期平均收益向量的表达程度。重构占比则衡量，与收益全为零的重构相比，同一子空间在评估期保留了多少原始收益的平方能量。


# %%
def projection_share(values: np.ndarray, loadings: np.ndarray) -> float:
    # 中文说明
    # 返回向量投影后保留的平方模占比。
    """Return the fraction of squared magnitude retained by a projection."""
    projected = values @ loadings @ loadings.T
    denominator = np.mean(values**2)
    return 1.0 - float(np.mean((values - projected) ** 2)) / denominator


# %%
def loading_space_distance(reference: np.ndarray, candidate: np.ndarray) -> tuple[float, float]:
    # 中文说明
    # 返回主角度的最小余弦，以及两个投影矩阵的 Frobenius 距离。
    """Return minimum principal cosine and Frobenius projector distance."""
    principal_cosines = np.linalg.svd(reference.T @ candidate, compute_uv=False)
    reference_projection = reference @ reference.T
    candidate_projection = candidate @ candidate.T
    distance = np.linalg.norm(reference_projection - candidate_projection, ord="fro")
    return float(principal_cosines.min()), float(distance)


# %%
stage1_models = {kappa: fit_rppca(train_returns, N_FACTORS, kappa) for kappa in KAPPAS}
pca_loadings = stage1_models[0.0]["loadings"]
stage1_results = []
for kappa, model in stage1_models.items():
    pricing_share = projection_share(model["mean_returns"][None, :], model["loadings"])
    reconstruction_share = projection_share(returns[split_index:], model["loadings"])
    minimum_cosine, projector_distance = loading_space_distance(
        pca_loadings,
        model["loadings"],
    )
    average_sharpe = float(np.mean(np.abs(model["factor_sharpes"])))
    stage1_results.append(
        {
            "kappa": kappa,
            "pricing_share": pricing_share,
            "reconstruction_share": reconstruction_share,
            "minimum_cosine": minimum_cosine,
            "projector_distance": projector_distance,
            "average_abs_sharpe": average_sharpe,
        }
    )
    # 显示文字：kappa=`{kappa:>5g}`：训练均值拟合度=`{pricing_share:.3f}`，评估期重构度=`{reconstruction_share:.3f}`，最小主角度余弦=`{minimum_cosine:.3f}`，平均 |SR|=`{average_sharpe:.3f}`
    print(
        f"kappa={kappa:>5g}: train mean fit={pricing_share:.3f}, "
        f"evaluation reconstruction={reconstruction_share:.3f}, "
        f"min cosine={minimum_cosine:.3f}, avg |SR|={average_sharpe:.3f}"
    )

# %% [markdown]
# 下面的三幅图直接揭示取舍。增大 $\kappa$，要更充分地表示训练期均值，就必须偏离由高方差主成分主导的空间，这可能牺牲评估期的重构表现。

# %%
kappa_labels = [f"{result['kappa']:g}" for result in stage1_results]
pricing_shares = [result["pricing_share"] for result in stage1_results]
reconstruction_shares = [result["reconstruction_share"] for result in stage1_results]
projector_distances = [result["projector_distance"] for result in stage1_results]
positions = np.arange(len(KAPPAS))

fig, axes = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"], sharex=True, constrained_layout=True)
axes[0].plot(positions, pricing_shares, marker="o", color=COLORS["blue"])
# 显示文字：训练均值拟合度
axes[0].set_ylabel("Training mean fit")
# 显示文字：训练均值拟合度随定价权重的变化
add_message_title(axes[0], "Training mean fit against pricing weight")
axes[1].plot(positions, reconstruction_shares, marker="o", color=COLORS["amber"])
# 显示文字：评估期重构占比
axes[1].set_ylabel("Evaluation reconstruction share")
# 显示文字：定价权重 kappa
axes[1].set_xlabel("Pricing weight kappa")
axes[1].set_xticks(positions, kappa_labels)
# 显示文字：评估期重构占比随定价权重的变化
add_message_title(axes[1], "Evaluation reconstruction share against pricing weight")
# 显示文字：两幅上下排列的图共用定价权重 kappa 的横轴，各取值按等距排列，而非依数值比例排列。上图显示拟合因子能在多大程度上表示训练期均值；下图显示评估期原始收益能量中被还原的份额，未作中心化，以保留均值成分。两幅图的纵轴各自按数据自动缩放，因此下图放大显示的变动远不足一个百分点。
show_with_alt(
    fig,
    "Two stacked panels sharing a horizontal axis of pricing weight kappa, drawn at "
    "equal spacing rather than to scale. The upper plots how well the fitted factors "
    "represent the training mean; the lower plots the share of raw evaluation return "
    "energy they reconstruct, uncentered so the mean component counts. Both vertical "
    "axes are auto-scaled to their own data, so the lower panel magnifies a range of "
    "well under one percentage point.",
)
# 显示文字：扫描不同 kappa 后，评估期重构占比从 `{min(reconstruction_shares):.4f}` 至 `{max(reconstruction_shares):.4f}`；训练均值拟合度从 `{min(pricing_shares):.4f}` 至 `{max(pricing_shares):.4f}`
print(
    f"Evaluation reconstruction share ranges {min(reconstruction_shares):.4f} to "
    f"{max(reconstruction_shares):.4f} across the kappa grid; training mean fit ranges "
    f"{min(pricing_shares):.4f} to {max(pricing_shares):.4f}"
)

fig, ax = plt.subplots(figsize=FIGSIZE["single"], constrained_layout=True)
ax.plot(positions, projector_distances, marker="o", color=COLORS["copper"])
# 显示文字：投影矩阵距离
ax.set_ylabel("Projector distance")
ax.set_xlabel("Pricing weight kappa")
ax.set_xticks(positions, kappa_labels)
# 显示文字：与未加权载荷空间之间的投影矩阵距离
add_message_title(ax, "Projector distance from the unweighted loading space")
# 显示文字：折线图带标记点，显示投影矩阵距离随定价权重 kappa 的变化。kappa 等距排列，并非依实际比例。距离度量的是与 kappa 为零时得到的子空间相比，拟合的载荷子空间旋转了多少。
show_with_alt(
    fig,
    "A marked line of projector distance against pricing weight kappa, with kappa at "
    "equal spacing rather than to scale. The distance measures how far the fitted "
    "loading subspace has rotated away from the one fitted at kappa of zero.",
)

# %% [markdown]
# <a id="4-stage-2-update-before-forecasting"></a>
#
# ## 4. 第二阶段：先更新，再预测
#
# RP-PCA 提供固定的载荷映射与训练期因子历史。在每个评估决策点，把当前已知收益投影到载荷空间，得到最新的已实现因子。第二阶段先将该因子追加到历史，再预测下一个。各预测器均按期更新，没有哪个会事先生成一条不再接收观测的多步路径。


# %%
def expanding_mean_forecast(history: np.ndarray) -> np.ndarray:
    # 中文说明
    # 用不断扩展的历史均值预测下一期因子向量。
    """Forecast the next factor vector with its expanding historical mean."""
    return history.mean(axis=0)


# %%
def ar1_forecast(history: np.ndarray) -> np.ndarray:
    # 中文说明
    # 对各因子分别重新拟合 AR(1)，根据当前已实现值预测。
    """Refit one AR(1) per factor and forecast from the current realization."""
    forecasts = np.empty(history.shape[1])
    for factor in range(history.shape[1]):
        design = np.column_stack([np.ones(len(history) - 1), history[:-1, factor]])
        coefficients = np.linalg.lstsq(design, history[1:, factor], rcond=None)[0]
        forecasts[factor] = coefficients[0] + coefficients[1] * history[-1, factor]
    return forecasts


# %%
def ewma_forecast(
    history: np.ndarray,
    half_life: int = EWMA_HALF_LIFE,
) -> np.ndarray:
    # 中文说明
    # 用已知因子的指数加权均值预测。
    """Forecast with an exponentially weighted mean of available factors."""
    ages = np.arange(len(history) - 1, -1, -1)
    weights = np.exp(-np.log(2) * ages / half_life)
    weights /= weights.sum()
    return weights @ history


# %%
def walk_forward_factor_forecasts(
    training_history: np.ndarray,
    current_factors: np.ndarray,
) -> dict[str, np.ndarray]:
    # 中文说明
    # 将每期当前已经可观测的因子加入历史，再预测下一期因子。
    """Append each observable current factor, then forecast the following factor."""
    forecasters = {
        "Expanding mean": expanding_mean_forecast,
        "AR(1)": ar1_forecast,
        "EWMA": ewma_forecast,
    }
    forecasts = {name: np.empty_like(current_factors) for name in forecasters}
    history = training_history.copy()
    for step, current_factor in enumerate(current_factors):
        history = np.vstack([history, current_factor])
        for name, forecaster in forecasters.items():
            forecasts[name][step] = forecaster(history)
    return forecasts


# %%
focus_model = stage1_models[FOCUS_KAPPA]
current_factors = decision_returns @ focus_model["loadings"]
factor_forecasts = walk_forward_factor_forecasts(
    focus_model["factors"],
    current_factors,
)
for name, values in factor_forecasts.items():
    # 显示文字：`{name}`：形状=`{values.shape}`，第一个预测=`{np.round(values[0], 6).tolist()}`
    print(f"{name}: shape={values.shape}, first forecast={np.round(values[0], 6).tolist()}")

# %% [markdown]
# <a id="5-stage-3-map-and-evaluate-next-day-returns"></a>
#
# ## 5. 第三阶段：映射并评估次日收益
#
# 固定载荷把每个因子溢价预测转为 59 只 ETF 的收益预测。均方误差（MSE）的参照是零收益预测。秩 IC 在每个决策时刻的横截面中计算，然后按时间取均值；Newey–West 推断允许逐日 IC 序列存在序列相关。


# %%
def map_asset_forecasts(factor_predictions: np.ndarray, loadings: np.ndarray) -> np.ndarray:
    # 中文说明
    # 通过固定载荷矩阵映射因子溢价预测。
    """Map factor-premium forecasts through the fixed loading matrix."""
    return factor_predictions @ loadings.T


# %%
def as_long_panel(
    predictions: np.ndarray,
    realized_returns: np.ndarray,
    timestamps: np.ndarray,
) -> pl.DataFrame:
    # 中文说明
    # 创建按决策时刻组织的标准面板，用于计算横截面指标。
    """Create a canonical decision-time panel for cross-sectional metrics."""
    n_periods, n_assets = predictions.shape
    return pl.DataFrame(
        {
            "timestamp": np.repeat(timestamps, n_assets),
            "symbol": np.tile(symbols, n_periods),
            "prediction": predictions.ravel(),
            "forward_return": realized_returns.ravel(),
        }
    )


# %%
def evaluate_forecast(
    name: str,
    predictions: np.ndarray,
    realized_returns: np.ndarray,
    timestamps: np.ndarray,
    seed: int,
) -> dict[str, float | str]:
    # 中文说明
    # 计算以零收益为参照的 MSE，以及逐时点秩 IC 的 HAC 不确定性。
    """Compute zero-benchmark MSE and HAC uncertainty for per-time rank IC."""
    panel = as_long_panel(predictions, realized_returns, timestamps)
    ic_frame = cross_sectional_ic_series(
        panel,
        panel,
        pred_col="prediction",
        ret_col="forward_return",
        date_col="timestamp",
        entity_col="symbol",
    )
    uncertainty = compute_ic_uncertainty(
        ic_frame,
        horizon=1,
        n_boot=N_BOOTSTRAP,
        seed=seed,
    )
    model_mse = float(np.mean((realized_returns - predictions) ** 2))
    zero_mse = float(np.mean(realized_returns**2))
    return {
        "name": name,
        "mse_ratio": model_mse / zero_mse,
        "r2_zero": 1.0 - model_mse / zero_mse,
        "mean_ic": uncertainty["mean_ic"],
        "ci_low": uncertainty["ci_hac_lower"],
        "ci_high": uncertainty["ci_hac_upper"],
        "p_hac": uncertainty["p_hac"],
    }


# %%
forecast_results = []
asset_forecasts = {}
for index, (name, factor_prediction) in enumerate(factor_forecasts.items()):
    predictions = map_asset_forecasts(factor_prediction, focus_model["loadings"])
    asset_forecasts[name] = predictions
    result = evaluate_forecast(
        name,
        predictions,
        target_returns,
        decision_timestamps,
        SEED + index,
    )
    forecast_results.append(result)
    # 显示文字：`{name}`：MSE 比率=`{result['mse_ratio']:.5f}`，IC=`{result['mean_ic']:.4f}` [`{result['ci_low']:.4f}`, `{result['ci_high']:.4f}`]，HAC p 值=`{result['p_hac']:.3f}`
    print(
        f"{name}: MSE ratio={result['mse_ratio']:.5f}, "
        f"IC={result['mean_ic']:.4f} "
        f"[{result['ci_low']:.4f}, {result['ci_high']:.4f}], "
        f"HAC p={result['p_hac']:.3f}"
    )

# %% [markdown]
# 每个区间围绕单个预测器的平均 IC，回答该均值是否与零可区分。它并不回答两个预测器相差多少：三条 IC 序列用的是相同评估日期和收益，因此差值的不确定性取决于两条序列的协方差，要按日配对计算差值，本篇没有做这一计算。即使 IC 在统计上非零，日频预测的平方误差在经济意义上也可能与零收益基准无异。

# %%
names = [result["name"] for result in forecast_results]
mse_ratios = np.array([result["mse_ratio"] for result in forecast_results])
mean_ics = np.array([result["mean_ic"] for result in forecast_results])
ci_low = np.array([result["ci_low"] for result in forecast_results])
ci_high = np.array([result["ci_high"] for result in forecast_results])
colors = ml4t_palette(len(names), categorical=True)

fig, axes = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"], sharex=True, constrained_layout=True)
axes[0].scatter(names, mse_ratios, color=colors, s=55)
zero_line(axes[0], at=1.0)
# 显示文字：相对零收益基准的 MSE 比率
axes[0].set_ylabel("MSE ratio vs zero")
axes[0].set_ylim(min(mse_ratios.min() - 0.004, 0.98), max(mse_ratios.max() + 0.004, 1.01))
# 显示文字：测试 MSE 相对于零收益预测的比率
add_message_title(axes[0], "Test MSE relative to the zero-return forecast")
errors = np.vstack([mean_ics - ci_low, ci_high - mean_ics])
axes[1].errorbar(names, mean_ics, yerr=errors, fmt="o", color=COLORS["blue"], capsize=4)
zero_line(axes[1])
# 显示文字：平均秩 IC
axes[1].set_ylabel("Mean rank IC")
# 显示文字：第二阶段的逐期向前预测器
axes[1].set_xlabel("Walk-forward Stage 2 forecaster")
# 显示文字：平均秩 IC 及其 HAC 区间
add_message_title(axes[1], "Mean rank IC with its HAC interval")
# 显示文字：上下两幅图共用横轴，横轴列出各第二阶段预测器。上图标出各预测器的测试 MSE 与零收益预测的测试 MSE 之比，虚线位于比率 1 处，纵轴仅覆盖该线附近几个百分点的范围。下图用点标出各预测器的平均秩 IC，并附 HAC 区间，虚线位于零处。
show_with_alt(
    fig,
    "Two stacked panels sharing a horizontal axis of Stage 2 forecaster. The upper "
    "marks each forecaster's test MSE as a ratio to the zero-return forecast, against a "
    "dashed line at one, on an axis spanning a few percentage points around that line. "
    "The lower plots each forecaster's mean rank IC as a point with a HAC interval, "
    "against a dashed line at zero.",
)

# %% [markdown]
# <a id="6-takeaways"></a>
#
# ## 6. 要点回顾
#
# 1. **RP-PCA 改变的是第一阶段。** 它使 PCA 载荷空间朝训练期平均收益向量旋转，因子预测和资产收益映射的接口保持不变。
# 2. **定价拟合与协方差拟合是不同的目标。** 本例中，随着 $\kappa$ 增大，对训练期平均收益向量的拟合程度提高，评估期的重构比例则几乎不变。遍历各个定价权重时，并未根据评估结果选择权重。
# 3. **缺失收益不同于零收益。** 仅纳入训练期收益记录完整的 59 只 ETF，便排除了数千个基金成立前的虚假零收益。
# 4. **逐期向前预测时，每期的当前信息只使用一次。** 每次先用当期观测到的因子更新历史，再预测次日的因子溢价。
# 5. **图表说明哪些预测器的平均 IC 显著异于零，却不能判定哪个预测器最佳。** MSE 图的纵轴在基准上下各只覆盖约两个百分点，因此图上可见的差距在数值上很小。IC 图中的每个区间只回答相应预测器的平均 IC 能否与零区分，直接据此给预测器排名容易造成误判。要判断两个预测器的平均 IC 是否有显著差异，需要将两者的 IC 按日配对求差，再估计平均差的置信区间。如果两个预测器各自的区间重叠，仅凭这一点既不能断定差异显著，也不能断定差异不显著。无论本次运行结果如何，这个资产池都经过筛选，据此得出的策略结论无法排除幸存者偏差。
