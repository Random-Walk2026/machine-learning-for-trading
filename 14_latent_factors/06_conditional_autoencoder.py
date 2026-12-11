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
# <a id="conditional-autoencoders-nonlinear-factor-loadings"></a>
#
# # 条件自编码器：非线性因子载荷
#
# **Docker 镜像**：`ml4t-py312`
#
# **第 14 章：潜在因子模型**
#
# Gu、Kelly 和 Xiu 提出的条件自编码器（CAE）用贝塔神经网络取代 IPCA 中从资产特征到载荷的线性映射：
#
# $$r_{i,t}=g_\theta(z_{i,t-1})^{\top}f_t+\varepsilon_{i,t}.$$
#
# 因子网络从特征管理组合的收益中提取 $f_t$。第一阶段训练模型以重构同期收益。随后，独立的逐期预测模块使用在 $t$ 时已观测到的信息预测 $f_{t+1}$，再通过 $g_\theta(z_{i,t})$ 将该预测映射为对 $r_{i,t+1}$ 的预测。
#
# **学习目标**
#
# - 按 GKX 论文式 16 的横截面联合最小二乘解构造管理组合；
# - 训练 CAE 集成模型，用验证集选定各成员的参数状态，全程不使用测试窗口的状态；
# - 将当前特征和因子与下一交易日的股票收益对齐；
# - 区分重构质量与前瞻预测的秩 IC 和平方误差。
#
# **评估约定**：流动性筛选、收益截断阈值、网络参数和提前停止都只使用训练或验证数据。测试窗口只使用一次，用于演示预测期限为一个交易日的逐期预测。测试窗口不参与选择集成模型、因子个数或第二阶段预测器。
#
# **资产池局限**：源数据包括退市公司，但未记录历史指数成分或每只股票的可投资状态。本篇演示模型的运作机制，并不构成一项历史上可实际投资的策略。
#
# **GPU 说明**：生产配置训练五个成员，每个成员最多训练 200 轮。在 RTX 3090 上，采用提前停止通常可在几分钟内完成训练。
#
# **先修内容**：[`04_ipca`](04_ipca.ipynb) 和 [`05_rp_pca`](05_rp_pca.ipynb)
#
# **书中对应内容**：第 14.6 节（条件自编码器）
#
# **下一篇**：[`07_stochastic_discount_factor`](07_stochastic_discount_factor.ipynb) 直接学习定价对象，不使用三阶段预测模块。

# %% [markdown]
# <a id="1-setup"></a>
#
# ## 1. 准备工作

# %%
# 中文说明
# 训练条件自编码器，并评估下一交易日的因子预测。
"""Train a conditional autoencoder and evaluate next-day factor forecasts."""

from copy import deepcopy
from datetime import timedelta
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.optim as optim
from matplotlib.colors import LinearSegmentedColormap
from ml4t.diagnostic.metrics import cross_sectional_ic_series
from ml4t.diagnostic.metrics.uncertainty import compute_ic_uncertainty
from scipy.stats import spearmanr

from data import load_us_equities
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
TOP_N_STOCKS = 500
N_FACTORS = 5
N_EPOCHS = 200
BATCH_SIZE = 10_000
ENSEMBLE_SIZE = 5
LEARNING_RATE = 0.001
LAMBDA_L1 = 0.0001
EARLY_STOPPING_PATIENCE = 30
RETURN_CLIP_QUANTILES = (0.001, 0.999)
EWMA_HALF_LIFE = 60
N_BOOTSTRAP = 2_000
SEED = 42

# %%
set_global_seeds(SEED)
torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# 显示文字：设备=`{device}`，股票数=`{TOP_N_STOCKS}`，因子数=`{N_FACTORS}`，训练轮数=`{N_EPOCHS}`，集成成员数=`{ENSEMBLE_SIZE}`
print(
    f"Device={device}, stocks={TOP_N_STOCKS}, factors={N_FACTORS}, "
    f"epochs={N_EPOCHS}, ensemble={ENSEMBLE_SIZE}"
)

# %% [markdown]
# <a id="2-point-in-time-panel-construction"></a>
#
# ## 2. 用当时可得信息构建面板
#
# 在拟合模型前先固定日历边界。最后 180 个自然日构成测试窗口，此前的 185 天用于验证，更早的观测用于训练。

# %%
equities_raw = load_us_equities(start_date="2005-01-01", end_date="2018-03-27")
sample_end = equities_raw["timestamp"].max()
train_end = sample_end - timedelta(days=365)
valid_end = sample_end - timedelta(days=180)

# %% [markdown]
# 仅使用验证期开始前的数据估计流动性，以免按全样本选前 500 只股票，让未来的成交量和价格决定历史上的资产池。

# %%
liquidity = (
    equities_raw.filter(pl.col("timestamp") < train_end)
    .group_by("symbol")
    .agg(
        (pl.col("close") * pl.col("volume")).mean().alias("dollar_volume"),
        pl.len().alias("n_days"),
    )
    .filter(pl.col("n_days") >= 252)
    .sort(["dollar_volume", "symbol"], descending=[True, False])
)
selected_symbols = liquidity.head(TOP_N_STOCKS)["symbol"].to_list()
equities = equities_raw.filter(pl.col("symbol").is_in(selected_symbols))
# 显示文字：根据训练期确定的资产池：`{len(selected_symbols)}` 只股票
print(f"Training-defined universe: {len(selected_symbols)} stocks")

# %% [markdown]
# 每个交易日收盘时，可取得五项由价格推导的特征。第一阶段把它们与下一交易日的收益配对，这与后续预测模块使用的信息集一致。

# %%
characteristic_names = ["LME", "Variance", "ST_REV", "r12_2", "AvgRet21"]
feature_panel = (
    equities.sort(["symbol", "timestamp"])
    .with_columns(
        pl.col("adj_close").pct_change().over("symbol").alias("return"),
        (pl.col("close") * pl.col("volume")).alias("dollar_volume"),
    )
    .with_columns(
        pl.when(pl.col("dollar_volume") > 0)
        .then(pl.col("dollar_volume").log())
        .otherwise(None)
        .rolling_mean(21)
        .over("symbol")
        .alias("LME"),
        pl.col("return").rolling_std(21).over("symbol").alias("Variance"),
        pl.col("adj_close").pct_change(21).over("symbol").alias("ST_REV"),
        (
            pl.col("adj_close") / pl.col("adj_close").shift(252)
            - 1
            - pl.col("adj_close").pct_change(21)
        )
        .over("symbol")
        .alias("r12_2"),
        pl.col("return").rolling_mean(21).over("symbol").alias("AvgRet21"),
    )
    .drop_nulls(subset=["return", *characteristic_names])
)

# %% [markdown]
# 各特征在同一时间戳的横截面内排名。随后通过统一的交易日映射，将同一标的的 $z_{i,t-1}$ 与 $r_{i,t}$ 连接。如果中间缺失，则排除该项，不将陈旧特征前推。截断收益用于限制个别公司行动造成的异常，截断上下界均来自训练期收益。

# %%
rank_expressions = [
    (pl.col(name).rank("average").over("timestamp") / pl.len().over("timestamp") - 0.5).alias(name)
    for name in characteristic_names
]
feature_panel = feature_panel.with_columns(rank_expressions)
available_dates = feature_panel["timestamp"].unique().sort().to_list()
lag_pairs = pl.DataFrame(
    {"feature_timestamp": available_dates[:-1], "timestamp": available_dates[1:]}
)
model_panel = (
    feature_panel.select(
        pl.col("timestamp").alias("feature_timestamp"), "symbol", *characteristic_names
    )
    .join(lag_pairs, on="feature_timestamp", how="inner")
    .join(feature_panel.select("timestamp", "symbol", "return"), on=["timestamp", "symbol"])
    .sort(["timestamp", "symbol"])
)
training_returns_raw = model_panel.filter(pl.col("timestamp") < train_end)["return"]
clip_lower = float(training_returns_raw.quantile(RETURN_CLIP_QUANTILES[0]))
clip_upper = float(training_returns_raw.quantile(RETURN_CLIP_QUANTILES[1]))
feature_panel = feature_panel.with_columns(pl.col("return").clip(clip_lower, clip_upper))
model_panel = model_panel.with_columns(pl.col("return").clip(clip_lower, clip_upper))

# %%
splits = {
    "train": model_panel.filter(pl.col("timestamp") < train_end),
    "valid": model_panel.filter(
        (pl.col("timestamp") >= train_end) & (pl.col("timestamp") < valid_end)
    ),
    "test": model_panel.filter(pl.col("timestamp") >= valid_end),
}
for name, frame in splits.items():
    # 显示文字：`{name}`：观测数=`{frame.height:,}`，日期数=`{frame['timestamp'].n_unique()}`，标的数=`{frame['symbol'].n_unique()}`，收益标准差=`{frame['return'].std():.5f}`
    print(
        f"{name}: observations={frame.height:,}, dates={frame['timestamp'].n_unique()}, "
        f"symbols={frame['symbol'].n_unique()}, "
        f"return standard deviation={frame['return'].std():.5f}"
    )
# 显示文字：训练期收益截断边界：[`{clip_lower:.4f}`, `{clip_upper:.4f}`]
print(f"Training return clip: [{clip_lower:.4f}, {clip_upper:.4f}]")

# %% [markdown]
# <a id="3-joint-managed-portfolios"></a>
#
# ## 3. 联合计算特征管理组合
#
# 对每个日期，在滞后的资产特征矩阵中加上一列市场项，联合求解下列横截面方程组：
#
# $$x_t=(Z_t^{\top}Z_t)^{-1}Z_t^{\top}r_t.$$
#
# 联合最小二乘求解很重要：若仅将每个分子除以该特征自身的平方和，就会忽略特征间的相关性。

# %%
portfolio_names = [f"mp_{name}" for name in characteristic_names] + ["mp_market"]


def managed_portfolios(frame: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 对每个时间戳联合计算按特征管理的组合收益向量。
    """Compute the joint characteristic-managed return vector at each timestamp."""
    timestamps = []
    portfolio_rows = []
    for cross_section in frame.sort(["timestamp", "symbol"]).partition_by(
        "timestamp", maintain_order=True
    ):
        characteristics = cross_section.select(characteristic_names).to_numpy()
        design = np.column_stack([characteristics, np.ones(len(cross_section))])
        realized_returns = cross_section["return"].to_numpy()
        coefficients = np.linalg.lstsq(design, realized_returns, rcond=None)[0]
        timestamps.append(cross_section.item(0, "timestamp"))
        portfolio_rows.append(coefficients)
    values = np.asarray(portfolio_rows)
    return pl.DataFrame(
        {"timestamp": timestamps}
        | {name: values[:, index] for index, name in enumerate(portfolio_names)}
    )


# %%
portfolios = {name: managed_portfolios(frame) for name, frame in splits.items()}
model_frames = {
    name: frame.join(portfolios[name], on="timestamp", how="inner").sort(["timestamp", "symbol"])
    for name, frame in splits.items()
}
for name in splits:
    # 显示文字：`{name}` 的管理组合：`{portfolios[name].shape}`
    print(f"{name} managed portfolios: {portfolios[name].shape}")

# %% [markdown]
# <a id="4-cae-architecture"></a>
#
# ## 4. CAE 架构
#
# 贝塔网络将资产特征映射为条件载荷；因子网络将管理组合收益映射为同期因子实现值。两组输出按行计算内积，即可重构观测收益。


# %%
class BetaNetwork(nn.Module):
    # 中文说明
    # 将资产特征映射为非线性因子载荷。
    """Map characteristics to nonlinear factor loadings."""

    def __init__(self, n_characteristics: int, n_factors: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(n_characteristics, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Linear(32, n_factors),
        )

    def forward(self, characteristics: torch.Tensor) -> torch.Tensor:
        return self.network(characteristics)


# %% [markdown]
# 因子网络把联合估计的六个组合收益作为工具变量，提取每个日期的潜在因子实现值。


# %%
class FactorNetwork(nn.Module):
    # 中文说明
    # 将管理组合收益映射为潜在因子实现值。
    """Map managed portfolios to latent factor realizations."""

    def __init__(self, n_instruments: int, n_factors: int):
        super().__init__()
        self.linear = nn.Linear(n_instruments, n_factors, bias=False)

    def forward(self, portfolios: torch.Tensor) -> torch.Tensor:
        return self.linear(portfolios)


# %% [markdown]
# 完整模型通过定价方程中的逐行内积连接两个子网络。


# %%
class ConditionalAutoencoder(nn.Module):
    # 中文说明
    # 对条件贝塔与因子实现值计算内积。
    """Join conditional betas and factor realizations through a dot product."""

    def __init__(self, n_characteristics: int, n_instruments: int, n_factors: int):
        super().__init__()
        self.beta_net = BetaNetwork(n_characteristics, n_factors)
        self.factor_net = FactorNetwork(n_instruments, n_factors)

    def forward(self, characteristics: torch.Tensor, portfolios: torch.Tensor) -> torch.Tensor:
        betas = self.beta_net(characteristics)
        factors = self.factor_net(portfolios)
        return (betas * factors).sum(dim=1)


# %% [markdown]
# <a id="5-train-a-validation-selected-ensemble"></a>
#
# ## 5. 训练通过验证集选择的集成模型
#
# 按贝塔网络权重总数对 L1 正则项归一化，使其大小不会随网络规模机械上升。提前停止会深拷贝验证误差最低时的参数。


# %%
def prepare_tensors(frame: pl.DataFrame) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # 中文说明
    # 将一份长表面板及与其对齐的组合数据传至选定设备。
    """Move one long panel and its aligned portfolios to the selected device."""
    characteristics = torch.tensor(
        frame.select(characteristic_names).to_numpy(), dtype=torch.float32, device=device
    )
    portfolio_values = torch.tensor(
        frame.select(portfolio_names).to_numpy(), dtype=torch.float32, device=device
    )
    realized_returns = torch.tensor(frame["return"].to_numpy(), dtype=torch.float32, device=device)
    return characteristics, portfolio_values, realized_returns


# %% [markdown]
# 归一化稀疏惩罚，让它的尺度不依赖可训练的载荷参数个数。


# %%
def normalized_l1_penalty(model: ConditionalAutoencoder) -> torch.Tensor:
    # 中文说明
    # 返回贝塔网络权重绝对值的均值乘以 lambda。
    """Return the mean absolute beta-network weight multiplied by lambda."""
    weights = [
        parameter.reshape(-1)
        for name, parameter in model.beta_net.named_parameters()
        if "weight" in name
    ]
    return LAMBDA_L1 * torch.cat(weights).abs().mean()


# %% [markdown]
# 小批量更新打乱观测顺序，但保留每行随附的、按时间戳对齐的管理组合向量。


# %%
def train_epoch(
    model: ConditionalAutoencoder,
    optimizer: optim.Optimizer,
    tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> float:
    # 中文说明
    # 打乱顺序并执行一轮收益重构训练。
    """Run one shuffled reconstruction epoch."""
    characteristics, portfolio_values, returns = tensors
    model.train()
    order = torch.randperm(len(returns), device=device)
    losses = []
    for start in range(0, len(returns), BATCH_SIZE):
        index = order[start : start + BATCH_SIZE]
        optimizer.zero_grad()
        prediction = model(characteristics[index], portfolio_values[index])
        mse = nn.functional.mse_loss(prediction, returns[index])
        loss = mse + normalized_l1_penalty(model)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    return float(np.mean(losses))


# %% [markdown]
# 验证阶段只计算不带惩罚项的重构误差，据此选取保存的模型状态。


# %%
def reconstruction_mse(
    model: ConditionalAutoencoder,
    tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> float:
    # 中文说明
    # 在不改变网络状态的前提下计算重构 MSE。
    """Evaluate reconstruction MSE without changing network state."""
    characteristics, portfolio_values, returns = tensors
    model.eval()
    with torch.no_grad():
        prediction = model(characteristics, portfolio_values)
    return float(nn.functional.mse_loss(prediction, returns))


# %% [markdown]
# 各集成成员使用不同且可复现的初始随机种子，训练完成后恢复验证误差最低时深拷贝保存的状态。


# %%
def train_single_model(
    member: int,
    train_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    valid_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> tuple[ConditionalAutoencoder, dict[str, list[float] | int]]:
    # 中文说明
    # 训练一个成员，然后恢复其验证 MSE 最小时的状态。
    """Train one member and restore its minimum-validation-MSE state."""
    torch.manual_seed(SEED + member)
    model = ConditionalAutoencoder(len(characteristic_names), len(portfolio_names), N_FACTORS).to(
        device
    )
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    history: dict[str, list[float] | int] = {"train_loss": [], "valid_mse": [], "best_epoch": 0}
    best_mse = float("inf")
    best_state = deepcopy(model.state_dict())
    patience = 0
    started = perf_counter()
    for epoch in range(1, N_EPOCHS + 1):
        train_loss = train_epoch(model, optimizer, train_tensors)
        valid_mse = reconstruction_mse(model, valid_tensors)
        history["train_loss"].append(train_loss)
        history["valid_mse"].append(valid_mse)
        if valid_mse < best_mse - 1e-9:
            best_mse, best_state, patience = valid_mse, deepcopy(model.state_dict()), 0
            history["best_epoch"] = epoch
        else:
            patience += 1
        if epoch % 20 == 0:
            # 显示文字：成员=`{member}`，轮次=`{epoch:3d}`，训练=`{train_loss:.6f}`，验证=`{valid_mse:.6f}`，耗时=`{perf_counter() - started:.1f}` 秒
            print(
                f"member={member} epoch={epoch:3d} train={train_loss:.6f} "
                f"valid={valid_mse:.6f} elapsed={perf_counter() - started:.1f}s"
            )
        if patience >= EARLY_STOPPING_PATIENCE:
            break
    model.load_state_dict(best_state)
    print(f"member={member} best_epoch={history['best_epoch']} best_valid_mse={best_mse:.6f}")
    return model, history


# %%
train_tensors = prepare_tensors(model_frames["train"])
valid_tensors = prepare_tensors(model_frames["valid"])
models = []
histories = []
for member in range(1, ENSEMBLE_SIZE + 1):
    model, history = train_single_model(member, train_tensors, valid_tensors)
    models.append(model)
    histories.append(history)

# %% [markdown]
# 第一位成员的优化轨迹。根据验证集的重构误差选择检查点，测试 IC 从不参与。

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
# 显示文字：训练目标
ax.plot(histories[0]["train_loss"], color=COLORS["blue"], label="Training objective")
# 显示文字：验证 MSE
ax.plot(histories[0]["valid_mse"], color=COLORS["amber"], label="Validation MSE")
ax.set_xlabel("Epoch")
# 显示文字：收益平方误差
ax.set_ylabel("Return squared error")
ax.legend()
# 显示文字：第一位成员的训练目标与验证 MSE 随轮次的变化
add_message_title(ax, "First member's training objective and validation MSE by epoch")
# 显示文字：折线图以训练轮次为横轴，收益平方误差为共用纵轴。两条曲线在前几轮陡降，之后趋于平坦。验证 MSE 在每一轮都低于训练目标，两者没有交叉。
show_with_alt(
    fig,
    "Line chart of two curves against epoch on a shared return squared error axis. "
    "Both fall steeply over the first several epochs and are close to flat afterwards. "
    "The validation MSE curve lies below the training objective at every epoch and the "
    "two never cross.",
)

# %% [markdown]
# 本例中，验证误差小于训练误差不能说明泛化能力更好。这两个窗口来自不同样本，收益的离散程度也不同（第 2 部分按切分打印）；而且训练目标包含 L1 惩罚，验证 MSE 却没有。

# %% [markdown]
# <a id="6-construct-the-next-day-evaluation-panel"></a>
#
# ## 6. 构建次日预测的评估面板
#
# 将当前收盘时的特征与同一标的在下一个测试交易日的收益连接。最后一个日期没有前瞻标签，因此剔除。

# %%
test_dates = splits["test"]["timestamp"].unique().sort().to_list()
date_pairs = pl.DataFrame({"timestamp": test_dates[:-1], "target_timestamp": test_dates[1:]})
test_features = feature_panel.filter(pl.col("timestamp") >= valid_end)
targets = test_features.select(
    pl.col("timestamp").alias("target_timestamp"),
    "symbol",
    pl.col("return").alias("forward_return"),
)
forecast_frame = (
    test_features.join(date_pairs, on="timestamp", how="inner")
    .join(targets, on=["target_timestamp", "symbol"], how="inner")
    .sort(["timestamp", "symbol"])
)
decision_dates = forecast_frame["timestamp"].unique().sort().to_list()
date_to_period = {timestamp: period for period, timestamp in enumerate(decision_dates)}
observation_periods = np.array(
    [date_to_period[timestamp] for timestamp in forecast_frame["timestamp"].to_list()]
)
# 显示文字：前瞻面板：观测数=`{forecast_frame.height:,}`，decision_dates=`{len(decision_dates)}`，预测期限=1 个交易日
print(
    f"Forward panel: observations={forecast_frame.height:,}, "
    f"decision_dates={len(decision_dates)}, horizon=1 trading day"
)

# %% [markdown]
# <a id="7-walk-forward-factor-premium-forecasts"></a>
#
# ## 7. 逐期预测因子溢价
#
# 所有训练期和验证期的因子在测试期开始前都已可观测。在每个测试决策点，用当前的管理组合向量生成 $f_t$；第二阶段将其追加至历史，再预测 $f_{t+1}$。


# %%
def expanding_mean_forecast(history: np.ndarray) -> np.ndarray:
    # 中文说明
    # 用因子的扩展历史均值预测下一期因子向量。
    """Forecast the next factor vector with its expanding mean."""
    return history.mean(axis=0)


# %% [markdown]
# AR(1) 模块允许各潜在因子溢价取决于其最近的观测实现值。


# %%
def ar1_forecast(history: np.ndarray) -> np.ndarray:
    # 中文说明
    # 分别为各因子重新拟合带截距的 AR(1)。
    """Refit one AR(1) with intercept per factor."""
    forecasts = np.empty(history.shape[1])
    for factor in range(history.shape[1]):
        design = np.column_stack([np.ones(len(history) - 1), history[:-1, factor]])
        coefficients = np.linalg.lstsq(design, history[1:, factor], rcond=None)[0]
        forecasts[factor] = coefficients[0] + coefficients[1] * history[-1, factor]
    return forecasts


# %% [markdown]
# 指数加权均值对近期数据更敏感，较为平滑，同时无须拟合回归系数。


# %%
def ewma_forecast(history: np.ndarray, half_life: int = EWMA_HALF_LIFE) -> np.ndarray:
    # 中文说明
    # 以已有因子的指数加权均值预测下一期。
    """Forecast with an exponentially weighted mean of available factors."""
    ages = np.arange(len(history) - 1, -1, -1)
    weights = np.exp(-np.log(2) * ages / half_life)
    weights /= weights.sum()
    return weights @ history


# %% [markdown]
# 逐期评估在每个决策点只使用那时已有的因子历史，重新拟合或更新各预测模块。


# %%
def walk_forward_forecasts(
    initial_history: np.ndarray,
    current_factors: np.ndarray,
) -> dict[str, np.ndarray]:
    # 中文说明
    # 先将当前因子追加到历史，再预测下一期。
    """Append each current factor before forecasting the following one."""
    forecasters = {
        "Expanding mean": expanding_mean_forecast,
        "AR(1)": ar1_forecast,
        "EWMA": ewma_forecast,
    }
    predictions = {name: np.empty_like(current_factors) for name in forecasters}
    history = initial_history.copy()
    for step, current_factor in enumerate(current_factors):
        history = np.vstack([history, current_factor])
        for name, forecaster in forecasters.items():
            predictions[name][step] = forecaster(history)
    return predictions


# %% [markdown]
# 各成员具有各自的潜在坐标系。因此集成时组合各成员给出的资产收益预测，不直接平均原始因子或贝塔。


# %%
def portfolio_tensor(frame: pl.DataFrame) -> torch.Tensor:
    # 中文说明
    # 将按时间去重的管理组合序列转换成计算设备上的张量。
    """Convert a unique managed-portfolio sequence to a device tensor."""
    return torch.tensor(
        frame.select(portfolio_names).to_numpy(), dtype=torch.float32, device=device
    )


# %%
past_portfolios = pl.concat([portfolios["train"], portfolios["valid"]]).sort("timestamp")
current_portfolios = portfolios["test"].filter(pl.col("timestamp").is_in(decision_dates))
past_portfolio_tensor = portfolio_tensor(past_portfolios)
current_portfolio_tensor = portfolio_tensor(current_portfolios)
forecast_characteristics = torch.tensor(
    forecast_frame.select(characteristic_names).to_numpy(), dtype=torch.float32, device=device
)

member_predictions = {name: [] for name in ("Expanding mean", "AR(1)", "EWMA")}
for model in models:
    model.eval()
    with torch.no_grad():
        initial_factors = model.factor_net(past_portfolio_tensor).cpu().numpy()
        current_factors = model.factor_net(current_portfolio_tensor).cpu().numpy()
        current_betas = model.beta_net(forecast_characteristics).cpu().numpy()
    factor_predictions = walk_forward_forecasts(initial_factors, current_factors)
    for name, period_prediction in factor_predictions.items():
        per_observation = period_prediction[observation_periods]
        member_predictions[name].append((current_betas * per_observation).sum(axis=1))

ensemble_predictions = {
    name: np.mean(predictions, axis=0) for name, predictions in member_predictions.items()
}

# %% [markdown]
# <a id="8-forward-metrics-with-time-series-uncertainty"></a>
#
# ## 8. 考虑时间序列不确定性的前瞻指标
#
# 在每个决策日的横截面内计算秩 IC。MSE 以零收益预测为基准。HAC 区间考虑了日度 IC 序列的时间依赖。

# %% [markdown]
# 评估器先得到逐日横截面 IC 的时间序列，再计算 HAC 不确定性，以免将所有“股票 × 交易日”的数据行视为独立观测。


# %%
def evaluate_forward_prediction(
    name: str,
    prediction: np.ndarray,
    seed: int,
) -> dict[str, float | str]:
    # 中文说明
    # 在已对齐的次日面板上评估一套集成预测。
    """Evaluate one ensemble forecast on the aligned next-day panel."""
    metric_frame = pl.DataFrame(
        {
            "timestamp": forecast_frame["timestamp"],
            "symbol": forecast_frame["symbol"],
            "prediction": prediction,
            "forward_return": forecast_frame["forward_return"],
        }
    )
    ic_frame = cross_sectional_ic_series(
        metric_frame,
        metric_frame,
        pred_col="prediction",
        ret_col="forward_return",
        date_col="timestamp",
        entity_col="symbol",
        min_obs=20,
    )
    uncertainty = compute_ic_uncertainty(ic_frame, horizon=1, n_boot=N_BOOTSTRAP, seed=seed)
    realized = forecast_frame["forward_return"].to_numpy()
    mse_ratio = float(np.mean((realized - prediction) ** 2) / np.mean(realized**2))
    return {
        "name": name,
        "mse_ratio": mse_ratio,
        "mean_ic": uncertainty["mean_ic"],
        "ci_low": uncertainty["ci_hac_lower"],
        "ci_high": uncertainty["ci_hac_upper"],
        "p_hac": uncertainty["p_hac"],
    }


# %%
forecast_results = []
for index, (name, prediction) in enumerate(ensemble_predictions.items()):
    result = evaluate_forward_prediction(name, prediction, SEED + index)
    forecast_results.append(result)
    # 显示文字：`{name}`：MSE 比率=`{result['mse_ratio']:.5f}`，IC=`{result['mean_ic']:.4f}` [`{result['ci_low']:.4f}`, `{result['ci_high']:.4f}`]，HAC p 值=`{result['p_hac']:.3f}`
    print(
        f"{name}: MSE ratio={result['mse_ratio']:.5f}, "
        f"IC={result['mean_ic']:.4f} "
        f"[{result['ci_low']:.4f}, {result['ci_high']:.4f}], "
        f"HAC p={result['p_hac']:.3f}"
    )

# %%
names = [result["name"] for result in forecast_results]
mse_ratios = np.array([result["mse_ratio"] for result in forecast_results])
mean_ics = np.array([result["mean_ic"] for result in forecast_results])
ci_low = np.array([result["ci_low"] for result in forecast_results])
ci_high = np.array([result["ci_high"] for result in forecast_results])
colors = ml4t_palette(len(names), categorical=True)

maximum_mse_deviation = 100 * np.max(np.abs(mse_ratios - 1))
# 显示文字：MSE 比率与零收益预测基准之间的最大偏离：`{maximum_mse_deviation:.2f}`%
print(f"Largest MSE-ratio deviation from the zero-return forecast: {maximum_mse_deviation:.2f}%")

fig, axes = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"], sharex=True, constrained_layout=True)
axes[0].scatter(names, mse_ratios, color=colors, s=55)
zero_line(axes[0], at=1.0)
# 散点图按标记中心计算数据范围，因此位于最大值的点会被坐标轴顶端裁掉半个半径。
axes[0].margins(y=0.2)
# 显示文字：MSE 与零收益预测的比率
axes[0].set_ylabel("MSE ratio vs zero forecast")
# 显示文字：前瞻 MSE 相对于零收益预测的比率
add_message_title(axes[0], "Forward MSE ratio against the zero-return forecast")
axes[1].errorbar(
    names,
    mean_ics,
    yerr=np.vstack([mean_ics - ci_low, ci_high - mean_ics]),
    fmt="o",
    color=COLORS["blue"],
    capsize=4,
)
zero_line(axes[1])
# 显示文字：次日平均秩 IC
axes[1].set_ylabel("Mean next-day rank IC")
# 显示文字：第二阶段的逐期向前预测器
axes[1].set_xlabel("Walk-forward Stage 2 forecaster")
# 显示文字：次日平均秩 IC 及其 95% HAC 区间
add_message_title(axes[1], "Mean next-day rank IC with 95% HAC intervals")
# 显示文字：上下两幅图共用横轴，分别比较三个第二阶段预测器：扩展均值、AR(1) 和指数加权移动平均（EWMA）。上图用点标出各预测器的前瞻 MSE 与零收益预测的比率，虚线在 1.0。三个点距参照线均只有千分之几，纵轴自动缩放后放大了这一差距。下图以点标出次日平均秩 IC 并附 95% HAC 误差线，零线为虚线，各区间均覆盖零。
show_with_alt(
    fig,
    "Two stacked panels sharing an x-axis of three Stage 2 forecasters: expanding mean, "
    "AR(1) and EWMA. The upper panel marks each forecaster's forward MSE ratio against "
    "the zero-return forecast as a single point, with a dashed reference line at 1.0; "
    "all three sit within a few thousandths of that line, which the auto-scaled axis "
    "magnifies to fill the panel. The lower panel marks each mean next-day rank IC with "
    "a 95% HAC error bar against a dashed zero line; every interval spans zero.",
)

# %% [markdown]
# 前瞻检验不足以支持预测能力的主张。上面的 MSE 比率与 HAC 区间表明，各误差比率与零收益预测仅差不到一个百分点，而所有秩 IC 区间均跨过零。CAE 能重构面板，但这些简单的因子溢价预测模块未能识别可靠的次日横截面信号。

# %% [markdown]
# <a id="9-ensemble-and-loading-diagnostics"></a>
#
# ## 9. 集成模型与载荷诊断
#
# 在资产预测结果上取集成平均是有效的，但直接平均不同成员的原始贝塔列并不成立，因为各潜在模型有各自的旋转和尺度。因此，这里比较各成员资产预测的 IC，只选第一位成员的载荷映射，作为代表性坐标系来检查。


# %%
def mean_rank_ic(prediction: np.ndarray) -> float:
    # 中文说明
    # 返回一套资产预测结果按决策日计算的平均 Spearman IC。
    """Return the mean decision-date Spearman IC for one prediction surface."""
    values = []
    realized = forecast_frame["forward_return"].to_numpy()
    for period in range(len(decision_dates)):
        mask = observation_periods == period
        correlation = spearmanr(prediction[mask], realized[mask]).statistic
        if np.isfinite(correlation):
            values.append(correlation)
    return float(np.mean(values))


# %%
member_ics = [mean_rank_ic(prediction) for prediction in member_predictions["Expanding mean"]]
ensemble_ic = mean_rank_ic(ensemble_predictions["Expanding mean"])
# 显示文字：扩展均值法各成员的 IC 范围=[`{min(member_ics):.4f}`, `{max(member_ics):.4f}`]，集成 IC=`{ensemble_ic:.4f}`
print(
    f"Expanding-mean member IC range=[{min(member_ics):.4f}, {max(member_ics):.4f}], "
    f"ensemble IC={ensemble_ic:.4f}"
)

# %%
representative = models[0]
representative.eval()
with torch.no_grad():
    representative_betas = representative.beta_net(forecast_characteristics).cpu().numpy()

characteristic_values = forecast_frame.select(characteristic_names).to_numpy()
loading_correlations = np.empty((len(characteristic_names), N_FACTORS))
for characteristic in range(len(characteristic_names)):
    for factor in range(N_FACTORS):
        loading_correlations[characteristic, factor] = spearmanr(
            characteristic_values[:, characteristic], representative_betas[:, factor]
        ).statistic

loading_min = loading_correlations.min()
loading_max = loading_correlations.max()
# 显示文字：代表性成员的载荷相关系数范围从 `{loading_min:.2f}` 至 `{loading_max:.2f}`
print(f"Representative member's loading correlations span {loading_min:.2f} to {loading_max:.2f}")

# %%
correlation_cmap = LinearSegmentedColormap.from_list("ml4t_diverging", ml4t_diverging())
fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"])
image = ax.imshow(loading_correlations, cmap=correlation_cmap, vmin=-1, vmax=1, aspect="auto")
ax.set_xticks(range(N_FACTORS), [f"F{factor + 1}" for factor in range(N_FACTORS)])
ax.set_yticks(range(len(characteristic_names)), characteristic_names)
# 显示文字：代表性成员的潜在因子
ax.set_xlabel("Representative latent factor")
# 显示文字：当前资产特征的排名
ax.set_ylabel("Current characteristic rank")
for row in range(loading_correlations.shape[0]):
    for column in range(loading_correlations.shape[1]):
        value = loading_correlations[row, column]
        ax.text(
            column,
            row,
            f"{value:.2f}",
            ha="center",
            va="center",
            color="white" if abs(value) > 0.6 else COLORS["neutral"],
        )
# 显示文字：Spearman 相关系数
fig.colorbar(image, ax=ax, label="Spearman correlation")
# 显示文字：资产特征排名与一个成员因子载荷的关系
add_message_title(ax, "Characteristic ranks against one member's factor loadings")
# 显示文字：热图逐格标出五项特征排名（各行依次为 LME、Variance、ST_REV、r12_2、AvgRet21）与某一集成成员五个因子载荷（各列为 F1 至 F5）的 Spearman 相关系数，使用从 -1 到 1 的红绿双色标。ST_REV 与 AvgRet21 两行在各列的数值几乎相同，因为两者衡量同一 21 日收益窗口。
show_with_alt(
    fig,
    "Heatmap of Spearman correlations between five characteristic ranks in rows (LME, "
    "Variance, ST_REV, r12_2, AvgRet21) and one ensemble member's five factor loadings "
    "in columns (F1 to F5), on a red-to-green diverging scale from -1 to 1 with every "
    "cell labeled. The ST_REV and AvgRet21 rows carry nearly the same value in every "
    "column, because both characteristics measure the same 21-day return window.",
)

# %% [markdown]
# <a id="10-takeaways"></a>
#
# ## 10. 要点回顾
#
# 1. **管理组合必须联合求解。** 因子网络接收完整横截面最小二乘的系数，而非单变量边际比率。
# 2. **结构模型的状态均在测试期前确定。** 流动性筛选与收益截断仅用训练集；网络检查点只据验证集重构误差选择。
# 3. **重构与预测是两个任务。** CAE 学习同期条件因子，另一个独立模块预测其下一期实现值。
# 4. **向前预测有明确时序。** 当前管理组合的收益先更新因子历史，随后才预测下个交易日的收益。
# 5. **可直接比较的是集成成员的资产预测。** 不同成员的原始潜在列可能旋转或改变尺度，因此这里平均资产预测，并只在一个代表性成员的坐标系内诊断载荷。
#
# 第 14.6 节给出模型推导。下一篇 [`07_stochastic_discount_factor`](07_stochastic_discount_factor.ipynb) 直接学习定价核，不再预测潜在因子溢价。
