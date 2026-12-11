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
# <a id="instrumented-pca-conditional-betas-and-factor-forecasts"></a>
#
# # 工具变量主成分分析：条件贝塔与因子预测
#
# **Docker 镜像**：`ml4t`
#
# **第 14 章：潜在因子模型**
#
# 工具变量主成分分析（IPCA）将资产的因子载荷写成收益实现之前已经观察到的资产特征的线性函数：
#
# $$r^e_{i,t+1}=z_{i,t}^{\top}\Gamma f_{t+1}+\varepsilon_{i,t+1}.$$
#
# 本篇使用已知 $\Gamma$ 的合成面板，分别检验两件事。先验证交替最小二乘法（ALS）能否还原载荷*子空间*。再将估计的因子送入本章的三阶段预测流程，且不预先假定因子可以预测。
#
# **学习目标**
#
# - 实现 IPCA 中 ALS 的两个更新步骤；
# - 通过不受旋转影响的子空间指标评估恢复质量；
# - 将真正按时间向前产生的因子预测映射回资产收益；
# - 报告预测不确定性，以及结果对因子个数的敏感程度。
#
# **评估约定**：合成数据中，$t$ 的资产特征只用于生成
# $r_{t+1}$。结构模型使用 349 对训练样本，之后隔离一期，再以 150 对样本评估。评估窗口用于教学演示，既不是为最终测量保留的未触碰数据，也不用于在模型之间作选择。
#
# **先修内容**：[`01_pca_equity_sectors`](01_pca_equity_sectors.ipynb)
#
# **书中对应内容**：第 14.5 节“用进阶模型连接经济学与统计学”
#
# **下一篇**：[`05_rp_pca`](05_rp_pca.ipynb) 将改变第一阶段的目标，
# 让模型更重视市场给予风险补偿的变动方向。

# %% [markdown]
# <a id="1-setup"></a>
#
# ## 1. 准备工作

# %%
# 中文说明
# 恢复 IPCA 载荷子空间，并评估逐期向前的因子预测。
"""Recover an IPCA loading subspace and evaluate walk-forward factor forecasts."""

from datetime import datetime
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch
from ml4t.diagnostic.metrics import cross_sectional_ic_series
from ml4t.diagnostic.metrics.uncertainty import compute_ic_uncertainty
from scipy.linalg import orthogonal_procrustes

from utils.reproducibility import set_global_seeds
from utils.style import (
    COLORS,
    FIGSIZE,
    add_message_title,
    ml4t_diverging,
    ml4t_palette,
    show_with_alt,
    zero_line,
)

# %% tags=["parameters"]
N_PERIODS = 500
N_ASSETS = 100
N_CHARACTERISTICS = 10
N_TRUE_FACTORS = 3
N_IPCA_FACTORS = 3
TRAIN_BOUNDARY = 350
EMBARGO = 1
MAX_ITER = 100
N_BOOTSTRAP = 2_000
EWMA_HALF_LIFE = 12
SEED = 42

set_global_seeds(SEED)

# %% [markdown]
# 这套接口将三项职责分开。第一阶段用 IPCA 估计条件载荷及历史已实现因子。第二阶段只使用每次决策时已有的因子实现值。第三阶段将当前特征与仅在训练期拟合、之后保持固定的载荷映射结合起来。

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single_wide"])
ax.set_xlim(0, 12)
ax.set_ylim(0, 4)
ax.axis("off")

boxes = [
    (0.4, "Stage 1", "Fit Γ and realized\nfactor history", COLORS["silver_muted"]),
    (4.4, "Stage 2", "Forecast next\nfactor premium", COLORS["amber_light"]),
    (8.4, "Stage 3", "Map through\ncurrent betas", COLORS["silver"]),
]
for x_pos, stage, detail, facecolor in boxes:
    patch = FancyBboxPatch(
        (x_pos, 0.9),
        3.2,
        1.7,
        boxstyle="round,pad=0.08",
        facecolor=facecolor,
        edgecolor=COLORS["blue"],
        linewidth=1.2,
    )
    ax.add_patch(patch)
    ax.text(x_pos + 1.6, 1.95, stage, ha="center", weight="semibold", color=COLORS["blue"])
    ax.text(x_pos + 1.6, 1.42, detail, ha="center", fontsize=8.5, color=COLORS["neutral"])
for x_pos in (3.75, 7.75):
    ax.annotate(
        "",
        xy=(x_pos + 0.55, 1.75),
        xytext=(x_pos, 1.75),
        arrowprops={"arrowstyle": "->", "color": COLORS["amber"], "lw": 1.5},
    )
# 显示文字：条件因子模型的三个阶段
add_message_title(ax, "The three stages of a conditional factor model")
# 显示文字：示意图从左至右有三个带标签的方框，由箭头连接。第一阶段拟合载荷矩阵与历史因子实现值；第二阶段预测下一期因子溢价；第三阶段通过当前贝塔将因子预测映射回资产。中间的方框高亮。
show_with_alt(
    fig,
    "A schematic of three labelled boxes left to right joined by arrows. Stage 1 fits "
    "the loading matrix and the realized factor history; Stage 2 forecasts the next "
    "factor premium; Stage 3 maps that forecast back to assets through the current "
    "betas. The middle box is highlighted.",
)

# %% [markdown]
# <a id="2-alternating-least-squares"></a>
#
# ## 2. 交替最小二乘法
#
# 固定 $\Gamma$ 后，每个日期只需求解一个小规模横截面最小二乘问题来计算 $f_{t+1}$。在条件贝塔矩阵接近奇异时，微小的岭惩罚有助于使求解稳定。


# %%
def estimate_factor_history(
    returns: np.ndarray,
    characteristics: np.ndarray,
    gamma: np.ndarray,
) -> np.ndarray:
    # 中文说明
    # 对每个收益横截面估计一个已实现因子向量。
    """Estimate one realized factor vector per return cross-section."""
    n_periods = returns.shape[0]
    n_factors = gamma.shape[1]
    factors = np.empty((n_periods, n_factors))
    ridge = 1e-8 * np.eye(n_factors)
    for period in range(n_periods):
        betas = characteristics[period] @ gamma
        factors[period] = np.linalg.solve(
            betas.T @ betas + ridge,
            betas.T @ returns[period],
        )
    return factors


# %% [markdown]
# 固定因子后，将资产特征与因子的交互项堆叠进同一个合并回归。将所得系数向量重塑，即直接得到 $\Gamma$。


# %%
def update_gamma(
    returns: np.ndarray,
    characteristics: np.ndarray,
    factors: np.ndarray,
) -> np.ndarray:
    # 中文说明
    # 通过一次合并回归更新特征到载荷的映射。
    """Update the characteristic loading map in one pooled regression."""
    n_characteristics = characteristics.shape[2]
    n_factors = factors.shape[1]
    gram = np.zeros((n_characteristics * n_factors,) * 2)
    score = np.zeros(n_characteristics * n_factors)
    for period, factor in enumerate(factors):
        design = np.einsum("nl,k->nlk", characteristics[period], factor).reshape(
            returns.shape[1], -1
        )
        gram += design.T @ design
        score += design.T @ returns[period]
    ridge = 1e-8 * np.eye(gram.shape[0])
    return np.linalg.solve(gram + ridge, score).reshape(n_characteristics, n_factors)


# %% [markdown]
# 对 $\Gamma$ 与因子做相应的可逆旋转，IPCA 的结果不变。将载荷映射正交归一化，并按因子方差给方向排序，可以选择稳定的表示，同时不改变拟合收益。


# %%
def normalize_ipca(
    gamma: np.ndarray,
    factors: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    # 中文说明
    # 选择正交归一并按方差排序的表示。
    """Choose an orthonormal, variance-ordered representation."""
    gamma_orthogonal, transform = np.linalg.qr(gamma)
    factor_history = factors @ transform.T
    covariance = np.atleast_2d(np.cov(factor_history, rowvar=False))
    eigenvalues, rotation = np.linalg.eigh(covariance)
    rotation = rotation[:, np.argsort(eigenvalues)[::-1]]
    gamma_normalized = gamma_orthogonal @ rotation
    factors_normalized = factor_history @ rotation
    anchors = np.argmax(np.abs(gamma_normalized), axis=0)
    signs = np.sign(gamma_normalized[anchors, np.arange(gamma.shape[1])])
    signs[signs == 0] = 1
    return gamma_normalized * signs, factors_normalized * signs


# %% [markdown]
# 先对按特征管理的组合收益执行 PCA 以获得初始值。随后 ALS 交替进行上述两个闭式更新，直至两组估计都趋于稳定。


# %%
def fit_ipca(
    returns: np.ndarray,
    characteristics: np.ndarray,
    n_factors: int,
    max_iter: int = 100,
    tolerance: float = 1e-6,
) -> dict[str, object]:
    # 中文说明
    # 用交替最小二乘法拟合 IPCA。
    """Fit IPCA by alternating least squares."""
    managed = np.einsum("tnl,tn->tl", characteristics, returns) / returns.shape[1]
    eigenvalues, eigenvectors = np.linalg.eigh(managed.T @ managed)
    gamma = eigenvectors[:, np.argsort(eigenvalues)[-n_factors:]]
    previous_factors = np.zeros((returns.shape[0], n_factors))
    converged = False
    for iteration in range(1, max_iter + 1):
        factors = estimate_factor_history(returns, characteristics, gamma)
        updated_gamma = update_gamma(returns, characteristics, factors)
        gamma_delta = np.max(np.abs(updated_gamma - gamma))
        factor_delta = np.max(np.abs(factors - previous_factors))
        gamma, previous_factors = updated_gamma, factors
        if max(gamma_delta, factor_delta) < tolerance:
            converged = True
            break
    factors = estimate_factor_history(returns, characteristics, gamma)
    gamma, factors = normalize_ipca(gamma, factors)
    fitted = np.einsum("tnk,tk->tn", characteristics @ gamma, factors)
    return {
        "gamma": gamma,
        "factors": factors,
        "converged": converged,
        "iterations": iteration,
        "mse": float(np.mean((returns - fitted) ** 2)),
    }


# %% [markdown]
# <a id="3-a-timing-correct-synthetic-panel"></a>
#
# ## 3. 时间对应关系正确的合成面板
#
# 资产特征遵循持续性较强的 AR(1) 过程，并在各横截面内部标准化。与 $z_t$ 配对的收益由 $t+1$ 的独立因子冲击生成，与模型方程完全一致。


# %%
def generate_ipca_panel(seed: int = SEED) -> dict[str, np.ndarray]:
    # 中文说明
    # 生成滞后的资产特征及对应的下一期收益。
    """Generate lagged characteristics and their next-period returns."""
    rng = np.random.default_rng(seed)
    characteristics = np.empty((N_PERIODS, N_ASSETS, N_CHARACTERISTICS))
    characteristics[0] = rng.normal(size=(N_ASSETS, N_CHARACTERISTICS))
    for period in range(1, N_PERIODS):
        innovation = rng.normal(size=(N_ASSETS, N_CHARACTERISTICS))
        characteristics[period] = 0.8 * characteristics[period - 1] + 0.6 * innovation
    means = characteristics.mean(axis=1, keepdims=True)
    scales = characteristics.std(axis=1, keepdims=True)
    characteristics = (characteristics - means) / scales
    true_gamma, _ = np.linalg.qr(rng.normal(size=(N_CHARACTERISTICS, N_TRUE_FACTORS)))
    factor_scales = np.array([0.040, 0.025, 0.015])
    true_factors = rng.normal(size=(N_PERIODS + 1, N_TRUE_FACTORS)) * factor_scales
    betas = characteristics @ true_gamma
    next_returns = np.einsum("tnk,tk->tn", betas, true_factors[1:])
    next_returns += rng.normal(scale=0.010, size=next_returns.shape)
    return {
        "characteristics": characteristics,
        "next_returns": next_returns,
        "true_gamma": true_gamma,
        "true_factors": true_factors,
    }


# %%
panel = generate_ipca_panel()
train_stop = TRAIN_BOUNDARY - EMBARGO
test_start = TRAIN_BOUNDARY

train_characteristics = panel["characteristics"][:train_stop]
train_returns = panel["next_returns"][:train_stop]
embargo_characteristics = panel["characteristics"][train_stop:test_start]
embargo_returns = panel["next_returns"][train_stop:test_start]
test_characteristics = panel["characteristics"][test_start:]
test_returns = panel["next_returns"][test_start:]

# 显示文字：样本对数：训练=`{len(train_returns)}`，隔离=`{len(embargo_returns)}`，评估=`{len(test_returns)}`
print(
    f"Pairs: train={len(train_returns)}, embargo={len(embargo_returns)}, "
    f"evaluation={len(test_returns)}"
)

# %% [markdown]
# <a id="4-stage-1-recover-the-loading-subspace"></a>
#
# ## 4. 第一阶段：恢复载荷子空间
#
# $\Gamma$ 的单个列向量不可识别：旋转或翻转符号都不会改变拟合收益。因此，用主角度的余弦和投影矩阵之间的距离来检验真正可估计的子空间。

# %%
started = perf_counter()
ipca = fit_ipca(
    train_returns,
    train_characteristics,
    n_factors=N_IPCA_FACTORS,
    max_iter=MAX_ITER,
)
elapsed = perf_counter() - started
# 显示文字：ALS：是否收敛=`{ipca['converged']}`，迭代次数=`{ipca['iterations']}`，训练 MSE=`{ipca['mse']:.6f}`，用时=`{elapsed:.2f}` 秒
print(
    f"ALS: converged={ipca['converged']}, iterations={ipca['iterations']}, "
    f"train MSE={ipca['mse']:.6f}, elapsed={elapsed:.2f}s"
)

# %%
true_basis, _ = np.linalg.qr(panel["true_gamma"])
estimated_basis, _ = np.linalg.qr(ipca["gamma"])
principal_cosines = np.linalg.svd(true_basis.T @ estimated_basis, compute_uv=False)
projector_distance = np.linalg.norm(
    true_basis @ true_basis.T - estimated_basis @ estimated_basis.T,
    ord="fro",
)
alignment, _ = orthogonal_procrustes(estimated_basis, true_basis)
aligned_basis = estimated_basis @ alignment
alignment_rmse = float(np.sqrt(np.mean((true_basis - aligned_basis) ** 2)))

# 显示文字：子空间：主角度余弦=`{np.round(principal_cosines, 4).tolist()}`，投影矩阵距离=`{projector_distance:.4f}`，对齐后的 RMSE=`{alignment_rmse:.4f}`
print(
    "Subspace: cosines="
    f"{np.round(principal_cosines, 4).tolist()}, "
    f"projector distance={projector_distance:.4f}, aligned RMSE={alignment_rmse:.4f}"
)

# %% [markdown]
# 下面两幅图使用同一色标。正交对齐后，纵向颜色模式相似，表明恢复了载荷子空间，不能据此声称恢复了人为赋予标签的各个列。

# %%
gamma_cmap = LinearSegmentedColormap.from_list("ml4t_diverging", ml4t_diverging())
limit = float(np.max(np.abs(np.concatenate([true_basis, aligned_basis], axis=1))))
fig, axes = plt.subplots(1, 2, figsize=FIGSIZE["dual_h_tall"], sharey=True)
for ax, basis, label in zip(
    axes,
    (true_basis, aligned_basis),
    ("Known basis", "Estimated basis after alignment"),
    strict=True,
):
    image = ax.imshow(basis, aspect="auto", cmap=gamma_cmap, vmin=-limit, vmax=limit)
    # 显示文字：`{label}` 潜在方向
    ax.set_xlabel(f"{label}\nLatent direction")
    ax.set_xticks(range(N_TRUE_FACTORS), [f"F{k + 1}" for k in range(N_TRUE_FACTORS)])
# 显示文字：特征索引
axes[0].set_ylabel("Characteristic index")
# 显示文字：正交归一化的载荷系数
fig.colorbar(image, ax=axes, label="Orthonormal loading coefficient", shrink=0.82)
# 显示文字：已知与估计的载荷矩阵并排对照
# 显示文字：将估计矩阵与已知基底对齐后展示两者
add_message_title(
    axes[0],
    "Known and estimated loading matrices, side by side",
    subtitle="Both shown after aligning the estimate to the known basis",
)
# 显示文字：两幅热图并排、共用色标，纵轴为特征索引，横轴为潜在方向。左图为生成数据时使用的已知载荷矩阵，右图为对齐后的估计矩阵。共用的色条表示正交归一化载荷系数。
show_with_alt(
    fig,
    "Two heatmaps side by side on one colour scale, characteristic index on the vertical "
    "axis and latent direction on the horizontal. The left is the known loading matrix "
    "the data was generated from; the right is the estimate after alignment. A shared "
    "colour bar gives the orthonormal loading coefficient.",
)
# 显示文字：两个子空间之间主角度余弦的最小值：`{principal_cosines.min():.3f}`
print(f"Minimum principal-angle cosine between the two subspaces: {principal_cosines.min():.3f}")

# %% [markdown]
# <a id="5-stage-2-one-step-factor-forecasts"></a>
#
# ## 5. 第二阶段：一步因子预测
#
# 每次先预测，再将配对的评估期因子追加到历史中。在首次评估决策时，隔离期的收益已经可观察，因此可用来更新因子历史，但绝不进入第一阶段的拟合。


# %%
def constant_factor_forecast(history: np.ndarray) -> np.ndarray:
    # 中文说明
    # 用逐步扩展的历史均值预测各因子。
    """Forecast each factor with its expanding historical mean."""
    return history.mean(axis=0)


# %%
def ar1_factor_forecast(history: np.ndarray) -> np.ndarray:
    # 中文说明
    # 对各因子分别拟合 AR(1)，并从最新实现值出发预测。
    """Fit one AR(1) per factor and forecast from the latest realization."""
    forecasts = np.empty(history.shape[1])
    design = np.column_stack([np.ones(len(history) - 1), history[:-1]])
    for factor in range(history.shape[1]):
        coefficients = np.linalg.lstsq(design[:, [0, factor + 1]], history[1:, factor], rcond=None)[
            0
        ]
        forecasts[factor] = coefficients[0] + coefficients[1] * history[-1, factor]
    return forecasts


# %%
def ewma_factor_forecast(
    history: np.ndarray,
    half_life: int = EWMA_HALF_LIFE,
) -> np.ndarray:
    # 中文说明
    # 用已有因子的指数加权平均值预测。
    """Forecast with an exponentially weighted mean of available factors."""
    ages = np.arange(len(history) - 1, -1, -1)
    weights = np.exp(-np.log(2) * ages / half_life)
    weights /= weights.sum()
    return weights @ history


# %%
def walk_forward_factor_forecasts(
    initial_history: np.ndarray,
    realized_factors: np.ndarray,
) -> dict[str, np.ndarray]:
    # 中文说明
    # 先预测，再观察各期因子实现向量并将其追加至历史记录。
    """Forecast first, then reveal and append each realized factor vector."""
    forecasters = {
        "Expanding mean": constant_factor_forecast,
        "AR(1)": ar1_factor_forecast,
        "EWMA": ewma_factor_forecast,
    }
    predictions = {name: np.empty_like(realized_factors) for name in forecasters}
    history = initial_history.copy()
    for step, realized in enumerate(realized_factors):
        for name, forecaster in forecasters.items():
            predictions[name][step] = forecaster(history)
        history = np.vstack([history, realized])
    return predictions


# %%
embargo_factors = estimate_factor_history(
    embargo_returns,
    embargo_characteristics,
    ipca["gamma"],
)
initial_factor_history = np.vstack([ipca["factors"], embargo_factors])
realized_test_factors = estimate_factor_history(
    test_returns,
    test_characteristics,
    ipca["gamma"],
)
factor_forecasts = walk_forward_factor_forecasts(
    initial_factor_history,
    realized_test_factors,
)

# %% [markdown]
# <a id="6-stage-3-asset-forecasts-and-uncertainty"></a>
#
# ## 6. 第三阶段：资产预测与不确定性
#
# 映射只使用当前特征和仅在训练期拟合的 $\Gamma$。预测指标 $R^2$ 的分母使用经济意义上中性的零收益预测作为基准。横截面 IC 的不确定性采用 Newey–West 标准误，图示区间考虑了时间依赖。


# %%
def map_asset_forecasts(
    characteristics: np.ndarray,
    gamma: np.ndarray,
    factor_forecasts: np.ndarray,
) -> np.ndarray:
    # 中文说明
    # 通过当前的条件贝塔映射因子预测。
    """Map factor forecasts through current conditional betas."""
    return np.einsum("tnk,tk->tn", characteristics @ gamma, factor_forecasts)


# %%
def as_long_panel(values: np.ndarray, value_name: str) -> pl.DataFrame:
    # 中文说明
    # 将“期间 × 资产”矩阵转为标准长表格式。
    """Convert a period-by-asset matrix to the canonical long schema."""
    timestamps = pl.datetime_range(
        datetime(2000, 1, 1),
        datetime(2000, 1, 1) + pl.duration(days=values.shape[0] - 1),
        interval="1d",
        eager=True,
    )
    return pl.DataFrame(
        {
            "timestamp": np.repeat(timestamps.to_numpy(), values.shape[1]),
            "symbol": np.tile([f"A{i:03d}" for i in range(values.shape[1])], values.shape[0]),
            value_name: values.ravel(),
        }
    )


# %%
def evaluate_asset_forecast(
    name: str,
    predictions: np.ndarray,
    realized_returns: np.ndarray,
    seed: int,
) -> dict[str, float | str]:
    # 中文说明
    # 计算相对于零收益基准的误差，以及 IC 经 HAC 修正的不确定性。
    """Compute zero-benchmark error and HAC IC uncertainty."""
    pred_frame = as_long_panel(predictions, "prediction")
    return_frame = as_long_panel(realized_returns, "forward_return")
    ic_frame = cross_sectional_ic_series(
        pred_frame,
        return_frame,
        date_col="timestamp",
        entity_col="symbol",
    )
    uncertainty = compute_ic_uncertainty(
        ic_frame,
        horizon=1,
        n_boot=N_BOOTSTRAP,
        seed=seed,
    )
    mse = float(np.mean((realized_returns - predictions) ** 2))
    zero_mse = float(np.mean(realized_returns**2))
    return {
        "name": name,
        "mse_ratio": mse / zero_mse,
        "r2_zero": 1 - mse / zero_mse,
        "mean_ic": uncertainty["mean_ic"],
        "ci_low": uncertainty["ci_hac_lower"],
        "ci_high": uncertainty["ci_hac_upper"],
        "p_hac": uncertainty["p_hac"],
    }


# %%
forecast_results = []
for index, (name, forecast) in enumerate(factor_forecasts.items()):
    asset_predictions = map_asset_forecasts(
        test_characteristics,
        ipca["gamma"],
        forecast,
    )
    result = evaluate_asset_forecast(name, asset_predictions, test_returns, SEED + index)
    forecast_results.append(result)
    # 显示文字：`{name}`：MSE 比率=`{result['mse_ratio']:.4f}`，IC=`{result['mean_ic']:.4f}` [`{result['ci_low']:.4f}`, `{result['ci_high']:.4f}`]，HAC p 值=`{result['p_hac']:.3f}`
    print(
        f"{name}: MSE ratio={result['mse_ratio']:.4f}, "
        f"IC={result['mean_ic']:.4f} "
        f"[{result['ci_low']:.4f}, {result['ci_high']:.4f}], "
        f"HAC p={result['p_hac']:.3f}"
    )

# %% [markdown]
# 若潜在因子溢价是均值为零的独立抽样，零收益预测按设计就难以超越。IC 区间用于判断，表面上的横截面排名能力是否足以超出时间序列的不确定性。

# %%
names = [result["name"] for result in forecast_results]
ratios = np.array([result["mse_ratio"] for result in forecast_results])
means = np.array([result["mean_ic"] for result in forecast_results])
lower = np.array([result["ci_low"] for result in forecast_results])
upper = np.array([result["ci_high"] for result in forecast_results])
colors = ml4t_palette(len(names), categorical=True)

fig, axes = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"], sharex=True, constrained_layout=True)
axes[0].bar(names, ratios, color=colors)
zero_line(axes[0], at=1.0)
# 显示文字：相对零收益基准的 MSE 比率
axes[0].set_ylabel("MSE ratio vs zero")
# 显示文字：测试 MSE 与零收益预测的 MSE 之比
add_message_title(axes[0], "Test MSE relative to the zero-return forecast")

errors = np.vstack([means - lower, upper - means])
axes[1].errorbar(names, means, yerr=errors, fmt="o", color=COLORS["blue"], capsize=4)
zero_line(axes[1])
# 显示文字：平均秩 IC
axes[1].set_ylabel("Mean rank IC")
# 显示文字：第二阶段的逐期向前预测器
axes[1].set_xlabel("Walk-forward Stage 2 forecaster")
# 显示文字：平均秩 IC 及其 HAC 区间
add_message_title(axes[1], "Mean rank IC with its HAC interval")
# 显示文字：两幅上下排列的图共用横轴，横轴为第二阶段预测器。上图用柱形显示各预测器的测试 MSE 与零收益预测 MSE 的比率，虚线在一。下图用带 HAC 区间的点显示各预测器的平均秩 IC，零处为虚线。
show_with_alt(
    fig,
    "Two stacked panels sharing a horizontal axis of Stage 2 forecaster. The upper is a "
    "bar chart of each forecaster's test MSE as a ratio to the zero-return forecast, "
    "with a dashed line at one. The lower plots each forecaster's mean rank IC as a "
    "point with a HAC interval, against a dashed line at zero.",
)

# %% [markdown]
# <a id="7-factor-count-sensitivity"></a>
#
# ## 7. 对因子个数的敏感性
#
# 这里做的是敏感性分析。每个 $K$ 都在同一训练面板上拟合，并用扩展均值预测器评估；不会使用评估窗口来选择报告的因子个数。


# %%
def evaluate_factor_count(n_factors: int) -> dict[str, float]:
    # 中文说明
    # 对单个 K 拟合模型，评估其扩展均值预测。
    """Fit one K and evaluate its expanding-mean forecast."""
    candidate = fit_ipca(
        train_returns,
        train_characteristics,
        n_factors=n_factors,
        max_iter=MAX_ITER,
    )
    embargo_history = estimate_factor_history(
        embargo_returns, embargo_characteristics, candidate["gamma"]
    )
    initial_history = np.vstack([candidate["factors"], embargo_history])
    realized = estimate_factor_history(test_returns, test_characteristics, candidate["gamma"])
    forecasts = walk_forward_factor_forecasts(initial_history, realized)["Expanding mean"]
    predictions = map_asset_forecasts(test_characteristics, candidate["gamma"], forecasts)
    result = evaluate_asset_forecast(
        f"K={n_factors}", predictions, test_returns, SEED + 100 + n_factors
    )
    return {
        "k": float(n_factors),
        "train_mse": float(candidate["mse"]),
        "mse_ratio": float(result["mse_ratio"]),
        "mean_ic": float(result["mean_ic"]),
        "ci_low": float(result["ci_low"]),
        "ci_high": float(result["ci_high"]),
    }


# %%
k_results = [evaluate_factor_count(n_factors) for n_factors in range(1, 7)]
for result in k_results:
    # 显示文字：K=`{int(result['k'])}`：训练 MSE=`{result['train_mse']:.6f}`，评估 MSE 比率=`{result['mse_ratio']:.4f}`，IC=`{result['mean_ic']:.4f}` [`{result['ci_low']:.4f}`, `{result['ci_high']:.4f}`]
    print(
        f"K={int(result['k'])}: train MSE={result['train_mse']:.6f}, "
        f"evaluation MSE ratio={result['mse_ratio']:.4f}, "
        f"IC={result['mean_ic']:.4f} "
        f"[{result['ci_low']:.4f}, {result['ci_high']:.4f}]"
    )

# %%
k_values = np.array([result["k"] for result in k_results], dtype=int)
train_mse = np.array([result["train_mse"] for result in k_results])
k_ratios = np.array([result["mse_ratio"] for result in k_results])
k_ic = np.array([result["mean_ic"] for result in k_results])
k_low = np.array([result["ci_low"] for result in k_results])
k_high = np.array([result["ci_high"] for result in k_results])

fig, axes = plt.subplots(3, 1, figsize=FIGSIZE["grid_3x2"], sharex=True, constrained_layout=True)
axes[0].plot(k_values, train_mse, marker="o", color=COLORS["blue"])
# 显示文字：训练 MSE
axes[0].set_ylabel("Training MSE")
# 显示文字：训练 MSE 随假设因子个数的变化
add_message_title(axes[0], "Training MSE against assumed factor count")
axes[1].plot(k_values, k_ratios, marker="o", color=COLORS["amber"])
zero_line(axes[1], at=1.0)
# 显示文字：相对零收益基准的 MSE 比率
axes[1].set_ylabel("MSE ratio vs zero")
# 显示文字：相对零收益预测的测试 MSE 随假设因子数的变化
add_message_title(axes[1], "Test MSE relative to zero, against assumed factor count")
axes[2].errorbar(
    k_values,
    k_ic,
    yerr=np.vstack([k_ic - k_low, k_high - k_ic]),
    fmt="o-",
    color=COLORS["copper"],
    capsize=3,
)
zero_line(axes[2])
# 显示文字：平均秩 IC
axes[2].set_ylabel("Mean rank IC")
# 显示文字：假设因子个数 K
axes[2].set_xlabel("Assumed factor count K")
# 显示文字：不同因子个数下的平均秩 IC 及 HAC 区间
add_message_title(axes[2], "Mean rank IC with its HAC interval, by factor count")
# 显示文字：三幅图上下排列，共用横轴，横轴表示假设的因子个数。上图绘制训练 MSE。中图绘制测试 MSE 与零收益预测 MSE 的比率，虚线位于比率等于 1 处。下图用点表示平均秩 IC，并标出各点的 HAC 区间，虚线位于 IC 等于 0 处。
show_with_alt(
    fig,
    "Three stacked panels sharing a horizontal axis of assumed factor count. The top "
    "plots training MSE, the middle test MSE as a ratio to the zero-return forecast "
    "against a dashed line at one, and the bottom mean rank IC as points with HAC "
    "intervals against a dashed line at zero.",
)

# %% [markdown]
# <a id="8-takeaways"></a>
#
# ## 8. 要点回顾
#
# 1. **模型由特征与收益的时间配对定义。** $t$ 的资产特征与 $t+1$ 的收益及因子实现值配对；若先生成同期收益再机械平移，检验的将是另一个数据生成过程。
# 2. **可识别的是载荷子空间。** 其方向的任意命名不可识别。即使发生旋转或符号翻转，主角度与投影距离仍是有效的指标。
# 3. **向前滚动必须先预测，后揭晓。** 评估期的各个因子要等预测完成才追加到历史，边界上隔离一期，则保护结构模型的拟合不受影响。
# 4. **重构良好不能证明具备因子择时能力。** ALS 成功还原了合成结构，但在因子溢价相互独立时，所有第二阶段预测器的表现仍无法与零收益基准区分。
# 5. **敏感性分析并不用于选参。** 扫描 $K$ 的目的，是说明在合理的维数范围内结果如何变化，评估窗口不参与调参。
