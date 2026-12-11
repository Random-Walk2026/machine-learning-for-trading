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
# <a id="adversarial-stochastic-discount-factors"></a>
#
# # 用对抗训练估计随机贴现因子
#
# **Docker 镜像**：`ml4t-gpu`
#
# **第 14 章：潜在因子模型**
#
# Chen、Pelger 和 Zhu 让配置投资组合权重的网络与寻找矩条件的对抗网络相互博弈，从而学习随机贴现因子（SDF）。本篇使用日频数据实现这一方法的教学变体：
#
# $$M_{t+1}=1-\omega_t^{\top}R^e_{t+1}, \qquad
# F_{t+1}=\omega_t^{\top}R^e_{t+1}.$$
#
# 截至 $t$ 收盘的信息决定权重与工具变量，下一交易日的超额收益确定因子实现值。另一个贝塔网络估计 $E_t[R^e_{i,t+1}F_{t+1}]$，对应论文中资产层面的预测输出。SDF 是本章的一个例外，其架构没有可替换的第二阶段因子溢价预测器。
#
# **学习目标**
#
# - 将 $t$ 的资产特征及宏观状态与 $t+1$ 的超额收益对齐；
# - 实现无条件训练、对抗训练与条件训练三个阶段；
# - 用验证集选择 SDF，并与只执行一次的最终测试评估分离；
# - 区分因子夏普比率、定价误差与资产层面的秩 IC；
# - 解读贝塔网络的预测，并与 SDF 组合权重区分开。
#
# **评估约定**：资产池、收益截断、宏观变量归一化
# 与模型检查点均仅根据训练或验证数据确定。在各切分边界剔除一个收益日期，作为下一交易日标签的隔离期。SDF 和贝塔检查点冻结后才计算最终的测试指标。
#
# **数据局限**：本例并未复现论文使用的月频 CRSP
# 面板。我们使用根据训练期定义的 200 只股票日频资产池，配以少量 FRED 市场观测序列。FRED 数据取自当前快照，并非按历史发布时间存档的数据库；所有序列均延迟一个自然日，且排除事后会修订的低频发布序列。
#
# **原作者与出处**：Chen、Pelger 和 Zhu（2024），《资产定价中的深度学习》（“Deep Learning in Asset
# Pricing”），*Management Science* 70(2)，714-750。参见[论文](https://pubsonline.informs.com/doi/10.1287/mnsc.2023.4695) 和[作者的实证资料页](https://web.stanford.edu/~lych/demo-dlap.html)。
#
# **先修内容**：[`06_conditional_autoencoder`](06_conditional_autoencoder.ipynb)
#
# **书中对应内容**：第 14.7 节“随机贴现因子与
# 监督自编码器模型”

# %% [markdown]
# <a id="1-setup"></a>
#
# ## 1. 准备工作

# %%
# 中文说明
# 估计对抗式随机贴现因子及其资产层面的贝塔网络信号。
"""Estimate an adversarial SDF and its asset-level beta-network signal."""

from copy import deepcopy
from time import perf_counter
from typing import NamedTuple

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.optim as optim
from ml4t.diagnostic.metrics import cross_sectional_ic_series
from ml4t.diagnostic.metrics.uncertainty import compute_ic_uncertainty

from data import load_macro, load_us_equities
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
N_STOCKS = 200
START_DATE = "2000-01-01"
END_DATE = "2018-03-27"
UNCONDITIONAL_EPOCHS = 512
INSTRUMENT_EPOCHS = 64
CONDITIONAL_EPOCHS = 2_048
ADVERSARIAL_ROUNDS = 3
BETA_EPOCHS = 512
EVAL_EVERY = 16
CONDITIONAL_PATIENCE = 20
BETA_PATIENCE = 30
RETURN_CLIP_QUANTILES = (0.001, 0.999)
N_INSTRUMENTS = 8
N_BOOTSTRAP = 2_000
LEARNING_RATE = 0.001
LOSS_SCALE = 10_000.0
SEED = 42

# %%
set_global_seeds(SEED)
torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# 显示文字：设备=`{device}`，股票数=`{N_STOCKS}`，对抗轮数=`{ADVERSARIAL_ROUNDS}`，条件训练轮数=`{CONDITIONAL_EPOCHS}`
print(
    f"Device={device}, stocks={N_STOCKS}, rounds={ADVERSARIAL_ROUNDS}, "
    f"conditional epochs={CONDITIONAL_EPOCHS}"
)

# %% [markdown]
# <a id="2-point-in-time-panel"></a>
#
# ## 2. 使用当时可得信息的面板
#
# 在做任何资产筛选或模型决策前，先根据股票交易日历确定切分日期。在每个边界剔除该日收益，为次日标签留出一期隔离。

# %%
equities_raw = load_us_equities(start_date=START_DATE, end_date=END_DATE)
macro_raw = load_macro()
calendar = equities_raw["timestamp"].unique().sort().to_list()
train_boundary = calendar[int(0.60 * len(calendar))]
test_boundary = calendar[int(0.80 * len(calendar))]
# 显示文字：原始股票数据=`{equities_raw.shape}`，宏观数据=`{macro_raw.shape}`，边界=`{train_boundary}`/`{test_boundary}`
print(
    f"Raw equities={equities_raw.shape}, macro={macro_raw.shape}, "
    f"boundaries={train_boundary}/{test_boundary}"
)

# %% [markdown]
# 资产池根据严格早于第一条边界时已观测的平均成交金额确定，避免用未来交易活跃度决定哪些股票进入历史训练面板。

# %%
liquidity = (
    equities_raw.filter(pl.col("timestamp") < train_boundary)
    .group_by("symbol")
    .agg(
        (pl.col("close") * pl.col("volume")).mean().alias("dollar_volume"),
        pl.len().alias("n_days"),
    )
    .filter(pl.col("n_days") >= 252)
    .sort(["dollar_volume", "symbol"], descending=[True, False])
)
symbols = liquidity.head(N_STOCKS)["symbol"].to_list()
equities = equities_raw.filter(pl.col("symbol").is_in(symbols)).sort(["symbol", "timestamp"])
# 显示文字：根据训练期定义的资产池：`{len(symbols)}` 只股票
print(f"Training-defined universe: {len(symbols)} stocks")

# %% [markdown]
# 八项向后看的特征均仅使用决策日收盘时已有的信息。在当日横截面内分别排名并映射到 $[-0.5,0.5]$，在不拟合全样本标准化器的情况下实现论文采用的稳健横截面归一化思路。

# %%
feature_names = [
    "mom_5d",
    "mom_20d",
    "mom_60d",
    "vol_20d",
    "vol_60d",
    "zscore_20d",
    "volume_ratio",
    "log_dollar_volume",
]
feature_panel = equities.with_columns(
    pl.col("adj_close").pct_change().over("symbol").alias("return"),
    (pl.col("close") * pl.col("volume")).alias("dollar_volume"),
).with_columns(
    pl.col("adj_close").pct_change(5).over("symbol").alias("mom_5d"),
    pl.col("adj_close").pct_change(20).over("symbol").alias("mom_20d"),
    pl.col("adj_close").pct_change(60).over("symbol").alias("mom_60d"),
    pl.col("return").rolling_std(20).over("symbol").alias("vol_20d"),
    pl.col("return").rolling_std(60).over("symbol").alias("vol_60d"),
    (
        (pl.col("adj_close") - pl.col("adj_close").rolling_mean(20).over("symbol"))
        / pl.col("adj_close").rolling_std(20).over("symbol")
    ).alias("zscore_20d"),
    (pl.col("volume") / pl.col("volume").rolling_mean(20).over("symbol")).alias("volume_ratio"),
    pl.when(pl.col("dollar_volume") > 0)
    .then(pl.col("dollar_volume").log())
    .otherwise(None)
    .alias("log_dollar_volume"),
)

# %%
feature_panel = feature_panel.drop_nulls(subset=["return", *feature_names]).with_columns(
    [
        (pl.col(name).rank("average").over("timestamp") / pl.len().over("timestamp") - 0.5).alias(
            name
        )
        for name in feature_names
    ]
)

# %% [markdown]
# 统一的交易日期映射将决策日 $t$ 与收益日 $t+1$ 配对。再按 `symbol` 连接时，某只股票若有日期缺口就丢弃对应观测，以免把过时特征接到之后的收益。

# %%
decision_dates = feature_panel["timestamp"].unique().sort().to_list()
date_map = pl.DataFrame(
    {"decision_timestamp": decision_dates[:-1], "timestamp": decision_dates[1:]}
)
panel = (
    feature_panel.select(pl.col("timestamp").alias("decision_timestamp"), "symbol", *feature_names)
    .join(date_map, on="decision_timestamp", how="inner")
    .join(
        feature_panel.select("timestamp", "symbol", "return"),
        on=["timestamp", "symbol"],
        how="inner",
    )
)

# %% [markdown]
# 宏观状态仅使用日频市场序列。先按源数据的时间顺序向前填充，再将每个观测的可用日期推迟一个自然日，不做反向填充。滞后的联邦基金利率充当简单的日无风险利率代理，用于计算超额收益。

# %%
macro_names = ["dff", "dgs1", "dgs2", "dgs5", "dgs10", "dgs30", "t10y2y", "vixcls"]
macro_source = (
    macro_raw.select("timestamp", *macro_names)
    .sort("timestamp")
    .with_columns([pl.col(name).fill_nan(None).forward_fill() for name in macro_names])
    .with_columns((pl.col("timestamp") + pl.duration(days=1)).alias("available_timestamp"))
    .drop("timestamp")
)
macro_dates = pl.DataFrame({"decision_timestamp": panel["decision_timestamp"].unique().sort()})
macro_panel = macro_dates.join_asof(
    macro_source,
    left_on="decision_timestamp",
    right_on="available_timestamp",
    strategy="backward",
).drop_nulls(subset=macro_names)

# %% [markdown]
# 宏观变量的均值与尺度、收益的截断阈值，均只用训练行估计。按当日有效样本量过滤过稀的早期横截面，不参考后续结果。

# %%
macro_train = macro_panel.filter(pl.col("decision_timestamp") < train_boundary)
macro_means = {name: float(macro_train[name].mean()) for name in macro_names}
macro_stds = {name: max(float(macro_train[name].std()), 1e-8) for name in macro_names}
macro_panel = macro_panel.with_columns(
    (pl.col("dff") / (100.0 * 252.0)).alias("risk_free"),
    *[((pl.col(name) - macro_means[name]) / macro_stds[name]).alias(name) for name in macro_names],
)
panel = panel.join(macro_panel, on="decision_timestamp", how="inner").with_columns(
    (pl.col("return") - pl.col("risk_free")).alias("excess_return")
)
min_assets = int(0.60 * len(symbols))
eligible_dates = (
    panel.group_by("timestamp").len().filter(pl.col("len") >= min_assets).select("timestamp")
)
panel = panel.join(eligible_dates, on="timestamp", how="semi")

# %%
train_returns = panel.filter(pl.col("timestamp") < train_boundary)["excess_return"]
clip_low = float(train_returns.quantile(RETURN_CLIP_QUANTILES[0]))
clip_high = float(train_returns.quantile(RETURN_CLIP_QUANTILES[1]))
panel = panel.with_columns(pl.col("excess_return").clip(clip_low, clip_high))
# 显示文字：训练期超额收益截断边界：[`{clip_low:.4f}`, `{clip_high:.4f}`]
print(f"Training excess-return clip: [{clip_low:.4f}, {clip_high:.4f}]")

# %% [markdown]
# 稠密张量保留一个布尔掩码标记是否有观测。先构建掩码，再将缺失的资产日填为零，保证计算损失与指标时，这些零不会被误当成真实收益。


# %%
class DataSplit(NamedTuple):
    # 中文说明
    # 一段按时间顺序排列的面板。
    """One chronological panel segment."""

    returns: torch.Tensor
    features: torch.Tensor
    macro: torch.Tensor
    mask: torch.Tensor
    dates: list


# %% [markdown]
# 透视辅助函数在各切分中都保留依据训练期确定的标的顺序。


# %%
def pivot_value(frame: pl.DataFrame, value: str, dates: list) -> np.ndarray:
    # 中文说明
    # 将长表中的一列透视为固定的“日期 × 标的”网格。
    """Pivot one long panel column to the fixed date-by-symbol grid."""
    wide = frame.select("timestamp", "symbol", value).pivot(
        on="symbol", index="timestamp", values=value
    )
    wide = pl.DataFrame({"timestamp": dates}).join(wide, on="timestamp", how="left")
    missing = [symbol for symbol in symbols if symbol not in wide.columns]
    if missing:
        wide = wide.with_columns([pl.lit(None).cast(pl.Float64).alias(s) for s in missing])
    return wide.select(symbols).to_numpy().astype(np.float32)


# %% [markdown]
# 剔除边界日期，使验证集与测试集都在一个收益日的隔离期之后开始。这与一期标签期限相等。

# %%
split_frames = {
    "train": panel.filter(pl.col("timestamp") < train_boundary),
    "valid": panel.filter(
        (pl.col("timestamp") > train_boundary) & (pl.col("timestamp") < test_boundary)
    ),
    "test": panel.filter(pl.col("timestamp") > test_boundary),
}


def make_split(name: str, frame: pl.DataFrame) -> DataSplit:
    # 中文说明
    # 将长表中的一个切分转换为带掩码的张量。
    """Convert one long split to masked tensors."""
    dates = frame["timestamp"].unique().sort().to_list()
    returns = pivot_value(frame, "excess_return", dates)
    mask = np.isfinite(returns)
    feature_arrays = [pivot_value(frame, feature, dates) for feature in feature_names]
    features = np.stack(feature_arrays, axis=-1)
    macro = (
        frame.group_by("timestamp")
        .agg([pl.col(column).first() for column in macro_names])
        .sort("timestamp")
        .select(macro_names)
        .to_numpy()
        .astype(np.float32)
    )
    return DataSplit(
        torch.tensor(np.where(mask, returns, 0.0), device=device),
        torch.tensor(np.where(np.isfinite(features), features, 0.0), device=device),
        torch.tensor(macro, device=device),
        torch.tensor(mask, dtype=torch.bool, device=device),
        dates,
    )


# %%
data = {name: make_split(name, frame) for name, frame in split_frames.items()}
for name, split in data.items():
    # 显示文字：`{name}`：观测数=`{int(split.mask.sum()):,}`，日期数=`{len(split.dates)}`，标的数=`{int(split.mask.any(dim=0).sum())}`
    print(
        f"{name}: observations={int(split.mask.sum()):,}, dates={len(split.dates)}, "
        f"symbols={int(split.mask.any(dim=0).sum())}"
    )

# %% [markdown]
# <a id="3-adversarial-networks"></a>
#
# ## 3. 对抗网络
#
# SDF 网络将 LSTM 学到的宏观状态与各资产的特征排名结合。输出有界，再逐日按多空头寸总绝对敞口归一化，可防止个别观测导致因子不稳定，同时保留做多及做空权重。


# %%
class SDFNetwork(nn.Module):
    # 中文说明
    # 将当前信息映射为归一化的 SDF 组合权重。
    """Map current information to normalized SDF portfolio weights."""

    def __init__(self, n_features: int, n_macro: int, state_dim: int = 8):
        super().__init__()
        self.state_dim = state_dim
        self.lstm = nn.LSTM(n_macro, state_dim, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(n_features + state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Tanh(),
        )

    def forward(self, features, macro, mask, state=None):
        macro_state, state = self.lstm(macro.unsqueeze(0), state)
        expanded = macro_state.squeeze(0).unsqueeze(1).expand(-1, features.shape[1], -1)
        raw = self.ffn(torch.cat([features, expanded], dim=-1)).squeeze(-1)
        raw = raw * mask
        gross = raw.abs().sum(dim=1, keepdim=True).clamp(min=1e-6)
        return raw / gross, state


# %% [markdown]
# 对抗网络拥有自己的宏观状态，并输出有界的检验工具变量，寻找定价误差较大的条件组合。


# %%
class MomentNetwork(nn.Module):
    # 中文说明
    # 将当前信息映射为对抗式检验工具变量。
    """Map current information to adversarial test instruments."""

    def __init__(self, n_features: int, n_macro: int, n_instruments: int):
        super().__init__()
        self.lstm = nn.LSTM(n_macro, 16, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(n_features + 16, 32),
            nn.ReLU(),
            nn.Linear(32, n_instruments),
            nn.Tanh(),
        )

    def forward(self, features, macro, state=None):
        macro_state, state = self.lstm(macro.unsqueeze(0), state)
        expanded = macro_state.squeeze(0).unsqueeze(1).expand(-1, features.shape[1], -1)
        instruments = self.ffn(torch.cat([features, expanded], dim=-1))
        return instruments, state


# %% [markdown]
# 按照论文的符号约定，因子等于组合收益，定价核等于一减去该收益。


# %%
def construct_sdf(weights: torch.Tensor, returns: torch.Tensor) -> tuple:
    # 中文说明
    # 返回各日期的因子与定价核。
    """Return the factor and pricing kernel for each date."""
    factor = (weights * returns).sum(dim=1)
    return factor, 1.0 - factor


# %% [markdown]
# 对每只资产与每项工具变量，分别沿时间求定价矩的均值。依据可观测时间加权，避免仅存续很短时间的资产与整段都有观测的资产获得同等影响。


# %%
def pricing_loss(weights, instruments, split: DataSplit) -> tuple:
    # 中文说明
    # 计算无条件或条件定价矩的平方损失。
    """Compute unconditional or conditional squared pricing moments."""
    factor, sdf = construct_sdf(weights, split.returns)
    if instruments is None:
        instruments = torch.ones((*split.returns.shape, 1), device=device)
    sample = sdf[:, None, None] * split.returns[:, :, None] * instruments
    sample = sample * split.mask[:, :, None]
    counts = split.mask.sum(dim=0).clamp(min=1).float()
    moments = sample.sum(dim=0) / counts[:, None]
    availability = counts / counts.max()
    loss = (moments.square() * availability[:, None]).mean()
    return loss, factor, sdf


# %% [markdown]
# 验证阶段从训练期按时间向前传递两个 LSTM 的状态。该辅助函数有意不接收测试数据，后者无法影响对抗训练的检查点选择。


# %%
def evaluate_train_valid(conditional: bool) -> dict[str, float]:
    # 中文说明
    # 保留时序状态，评估训练期与验证期。
    """Evaluate training and validation while preserving temporal state."""
    sdf_net.eval()
    moment_net.eval()
    result = {}
    sdf_state = moment_state = None
    with torch.no_grad():
        for name in ("train", "valid"):
            weights, sdf_state = sdf_net(
                data[name].features, data[name].macro, data[name].mask, sdf_state
            )
            instruments = None
            if conditional:
                instruments, moment_state = moment_net(
                    data[name].features, data[name].macro, moment_state
                )
            loss, factor, _ = pricing_loss(weights, instruments, data[name])
            sharpe = factor.mean() / factor.std().clamp(min=1e-8)
            result[f"loss_{name}"] = float(loss)
            result[f"sharpe_{name}"] = float(sharpe)
    return result


# %% [markdown]
# <a id="4-three-phase-estimation"></a>
#
# ## 4. 三阶段估计
#
# 第一阶段在工具变量为常数的条件下预训练 SDF。定价矩的平方通常很小，因此用科学记数法显示；固定缩放因子只用于调节梯度量级。

# %%
sdf_net = SDFNetwork(len(feature_names), len(macro_names)).to(device)
moment_net = MomentNetwork(len(feature_names), len(macro_names), N_INSTRUMENTS).to(device)
sdf_optimizer = optim.Adam(sdf_net.parameters(), lr=LEARNING_RATE)
history = []
started = perf_counter()

for epoch in range(UNCONDITIONAL_EPOCHS):
    sdf_net.train()
    weights, _ = sdf_net(data["train"].features, data["train"].macro, data["train"].mask)
    loss, _, _ = pricing_loss(weights, None, data["train"])
    sdf_optimizer.zero_grad()
    (LOSS_SCALE * loss).backward()
    torch.nn.utils.clip_grad_norm_(sdf_net.parameters(), 1.0)
    sdf_optimizer.step()
    if (epoch + 1) % EVAL_EVERY == 0 or epoch == 0:
        metrics = evaluate_train_valid(False)
        history.append({"phase": "warmup", "epoch": epoch + 1, **metrics})
        # 显示文字：预训练 `{epoch + 1:4d}`：训练=`{metrics['loss_train']:.3e}`，验证=`{metrics['loss_valid']:.3e}`，验证 SR=`{metrics['sharpe_valid']:.3f}`
        print(
            f"warmup {epoch + 1:4d}: train={metrics['loss_train']:.3e}, "
            f"valid={metrics['loss_valid']:.3e}, valid SR={metrics['sharpe_valid']:.3f}"
        )

# %% [markdown]
# 每一轮对抗训练先冻结 SDF，再调整工具变量，使条件定价误差最大化。


# %%
def train_instruments() -> None:
    # 中文说明
    # 在当前冻结的 SDF 上训练对抗网络。
    """Fit the adversary against the current frozen SDF."""
    sdf_net.eval()
    moment_net.train()
    for parameter in sdf_net.parameters():
        parameter.requires_grad = False
    for parameter in moment_net.parameters():
        parameter.requires_grad = True
    moment_optimizer = optim.Adam(moment_net.parameters(), lr=LEARNING_RATE)
    for _ in range(INSTRUMENT_EPOCHS):
        with torch.no_grad():
            weights, _ = sdf_net(data["train"].features, data["train"].macro, data["train"].mask)
        instruments, _ = moment_net(data["train"].features, data["train"].macro)
        loss, _, _ = pricing_loss(weights, instruments, data["train"])
        moment_optimizer.zero_grad()
        (-LOSS_SCALE * loss).backward()
        torch.nn.utils.clip_grad_norm_(moment_net.parameters(), 1.0)
        moment_optimizer.step()


# %% [markdown]
# 条件训练阶段冻结工具变量，更新 SDF 权重。根据验证期的因子夏普比率选择检查点，并深拷贝保存。


# %%
def train_conditional(adversarial_round, best_score, best_parameters):
    # 中文说明
    # 拟合一轮条件训练，返回验证表现最好的检查点。
    """Fit one conditional phase and return its best validation checkpoint."""
    selected_epoch = 0
    improved = False

    for parameter in sdf_net.parameters():
        parameter.requires_grad = True
    for parameter in moment_net.parameters():
        parameter.requires_grad = False
    sdf_optimizer = optim.Adam(sdf_net.parameters(), lr=LEARNING_RATE)
    stale_evaluations = 0
    for epoch in range(CONDITIONAL_EPOCHS):
        sdf_net.train()
        with torch.no_grad():
            instruments, _ = moment_net(data["train"].features, data["train"].macro)
        weights, _ = sdf_net(data["train"].features, data["train"].macro, data["train"].mask)
        loss, _, _ = pricing_loss(weights, instruments, data["train"])
        sdf_optimizer.zero_grad()
        (LOSS_SCALE * loss).backward()
        torch.nn.utils.clip_grad_norm_(sdf_net.parameters(), 1.0)
        sdf_optimizer.step()
        if (epoch + 1) % EVAL_EVERY:
            continue
        metrics = evaluate_train_valid(True)
        history.append({"phase": f"round {adversarial_round}", "epoch": epoch + 1, **metrics})
        score = metrics["sharpe_valid"]
        if score > best_score:
            best_score = score
            best_parameters = deepcopy(sdf_net.state_dict())
            selected_epoch = epoch + 1
            improved = True
            stale_evaluations = 0
        else:
            stale_evaluations += 1
        if stale_evaluations >= CONDITIONAL_PATIENCE:
            break
    return best_score, best_parameters, selected_epoch, improved, epoch + 1


# %%
best_state = deepcopy(sdf_net.state_dict())
best_valid_sharpe = evaluate_train_valid(False)["sharpe_valid"]
best_round = 0
best_epoch = UNCONDITIONAL_EPOCHS

for adversarial_round in range(1, ADVERSARIAL_ROUNDS + 1):
    train_instruments()
    result = train_conditional(adversarial_round, best_valid_sharpe, best_state)
    best_valid_sharpe, best_state, selected_epoch, improved, epochs_run = result
    if improved:
        best_round, best_epoch = adversarial_round, selected_epoch
    # 显示文字：对抗轮次 `{adversarial_round}`：训练轮数=`{epochs_run}`，最佳验证 SR=`{best_valid_sharpe:.3f}`
    print(
        f"round {adversarial_round}: epochs={epochs_run}, "
        f"best validation SR={best_valid_sharpe:.3f}"
    )

sdf_net.load_state_dict(best_state)
# 显示文字：选定的 SDF 检查点：对抗轮次=`{best_round}`，训练轮次=`{best_epoch}`，验证期日夏普比率=`{best_valid_sharpe:.3f}`，耗时=`{perf_counter() - started:.1f}` 秒
print(
    f"Selected SDF checkpoint: round={best_round}, epoch={best_epoch}, "
    f"validation daily Sharpe={best_valid_sharpe:.3f}, elapsed={perf_counter() - started:.1f}s"
)

# %% [markdown]
# 训练结果展示仅包含训练和验证数据；此时两个网络均尚未接触测试集。

# %%
history_frame = pl.DataFrame(history).with_row_index("evaluation")
fig, axes = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"], sharex=True, constrained_layout=True)
# 显示文字：训练
axes[0].plot(
    history_frame["evaluation"], history_frame["loss_train"], color=COLORS["blue"], label="Train"
)
# 显示文字：验证
axes[0].plot(
    history_frame["evaluation"],
    history_frame["loss_valid"],
    color=COLORS["amber"],
    label="Validation",
)
axes[0].set_yscale("log")
# 显示文字：定价矩平方损失
axes[0].set_ylabel("Squared pricing-moment loss")
axes[0].legend()
# 显示文字：训练及验证期的定价矩平方损失
add_message_title(axes[0], "Train and validation squared pricing-moment loss")
axes[1].plot(history_frame["evaluation"], history_frame["sharpe_valid"], color=COLORS["blue"])
zero_line(axes[1])
# 显示文字：验证评估
axes[1].set_xlabel("Validation evaluation")
# 显示文字：验证期因子夏普比率（日频）
axes[1].set_ylabel("Validation factor Sharpe (daily)")
# 显示文字：各次评估得到的验证期日频因子夏普比率
add_message_title(axes[1], "Daily validation factor Sharpe by evaluation")
# 显示文字：两幅上下排列的图共用验证评估序号这一横轴。上图在对数纵轴上绘制定价矩平方损失，深蓝为训练，琥珀色为验证。每当开始新一轮对抗工具变量学习，两条曲线都会跳到新的水平，共有三个这样的转折点。前两轮训练损失远低于验证，最后一轮两者靠近。下图逐次绘出验证期日夏普比率，以零虚线为参照：开头接近最高值，训练中段一度下滑后恢复，末尾又趋近于零。
show_with_alt(
    fig,
    "Two stacked panels sharing an x-axis of validation-evaluation index. The upper panel "
    "plots the squared pricing-moment loss on a log axis for train (navy) and validation "
    "(amber). Both curves shift level abruptly at the three points where a new adversarial "
    "instrument round begins; train runs well below validation through the first two "
    "rounds and the two converge in the last. The lower panel plots the daily validation "
    "factor Sharpe against a dashed zero line: it starts near its highest value, dips and "
    "recovers through the middle of training, and falls back towards zero by the right "
    "edge.",
)

# %% [markdown]
# <a id="5-frozen-sdf-evaluation"></a>
#
# ## 5. 评估冻结后的 SDF
#
# 现在让选定的 SDF 按顺序运行训练期、验证期和测试期。这是首次访问测试集。因子为 $1-M$，并非 $M-1$。


# %%
def frozen_factor_paths() -> dict[str, np.ndarray]:
    # 中文说明
    # 让冻结的 SDF 依时间顺序运行全部三个区间。
    """Run the frozen SDF sequentially through all three segments."""
    sdf_net.eval()
    state = None
    paths = {}
    with torch.no_grad():
        for name in ("train", "valid", "test"):
            weights, state = sdf_net(data[name].features, data[name].macro, data[name].mask, state)
            factor, _ = construct_sdf(weights, data[name].returns)
            paths[name] = factor.cpu().numpy()
    return paths


# %%
factor_paths = frozen_factor_paths()
factor_metrics = {}
for name, values in factor_paths.items():
    daily_sharpe = float(values.mean() / values.std(ddof=1))
    factor_metrics[name] = {"daily": daily_sharpe, "annual": daily_sharpe * np.sqrt(252)}
    # 显示文字：`{name}`：日夏普比率=`{daily_sharpe:.3f}`，年化值=`{daily_sharpe * np.sqrt(252):.2f}`
    print(f"{name}: daily Sharpe={daily_sharpe:.3f}, annualized={daily_sharpe * np.sqrt(252):.2f}")

# %% [markdown]
# 测试期定价误差按资产汇总 $E[M R^e_i]$。下图依照各资产的定价误差划分十分位组，并显示各组带符号误差的均值。要判断残留的矩条件违背是否集中在少数资产，关心的是误差幅度，因而应看打印的集中度份额，而非带符号的分组均值。

# %%
sdf_net.eval()
state = None
with torch.no_grad():
    for name in ("train", "valid", "test"):
        test_weights, state = sdf_net(data[name].features, data[name].macro, data[name].mask, state)
test_factor, test_sdf = construct_sdf(test_weights, data["test"].returns)
test_counts = data["test"].mask.sum(dim=0).clamp(min=1)
pricing_errors = (
    ((test_sdf[:, None] * data["test"].returns * data["test"].mask).sum(dim=0) / test_counts)
    .cpu()
    .numpy()
)
observed_errors = pricing_errors[data["test"].mask.any(dim=0).cpu().numpy()]
error_groups = np.array_split(np.sort(observed_errors), 10)
decile_means = np.array([group.mean() for group in error_groups])
absolute_errors = np.abs(observed_errors)
top_tenth = int(np.ceil(0.1 * len(absolute_errors)))
concentration = float(np.sort(absolute_errors)[-top_tenth:].sum() / absolute_errors.sum())
# 显示文字：测试定价误差：`{len(observed_errors)}` 只资产，十分位组均值从 `{10000 * decile_means[0]:.1f}` 至 `{10000 * decile_means[-1]:.1f}` 个基点；按绝对误差计，最高十分之一占总量的 `{concentration:.1%}`
print(
    f"Test pricing errors: {len(observed_errors)} assets, decile means "
    f"{10_000 * decile_means[0]:.1f} to {10_000 * decile_means[-1]:.1f} bp; "
    f"the largest tenth by absolute error carries {concentration:.1%} of the total"
)

# %% [markdown]
# <a id="6-beta-network-predictive-head"></a>
#
# ## 6. 用于资产预测的贝塔网络
#
# 贝塔的训练目标是同期对齐的乘积 $R^e_{i,t+1}F_{t+1}$。用训练期因子波动率缩放有助于优化，但不改变资产排名。


# %%
class BetaNetwork(nn.Module):
    # 中文说明
    # 根据当前信息预测收益与因子之间的条件协方差。
    """Predict conditional return-factor covariance from current information."""

    def __init__(self, n_features: int, n_macro: int):
        super().__init__()
        self.lstm = nn.LSTM(n_macro, 8, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(n_features + 8, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, features, macro, state=None):
        macro_state, state = self.lstm(macro.unsqueeze(0), state)
        expanded = macro_state.squeeze(0).unsqueeze(1).expand(-1, features.shape[1], -1)
        prediction = self.ffn(torch.cat([features, expanded], dim=-1)).squeeze(-1)
        return prediction, state


# %% [markdown]
# 选择贝塔网络检查点时，以验证 MSE 最小为准，LSTM 状态从训练期延续至验证期。这一轮选择仍不读取测试数据。


# %%
def beta_loss(prediction, target, mask) -> torch.Tensor:
    # 中文说明
    # 对贝塔目标计算带掩码的均方误差。
    """Masked mean squared error for the beta target."""
    return (prediction[mask] - target[mask]).square().mean()


# %% [markdown]
# 该验证函数只运行训练和验证两段，按时间传递并保留 LSTM 状态。


# %%
def evaluate_beta_train_valid() -> tuple[float, float]:
    # 中文说明
    # 返回训练期和验证期贝塔目标的 MSE，不读取测试集。
    """Return beta-target MSE on train and validation without test access."""
    beta_net.eval()
    with torch.no_grad():
        train_prediction, train_state = beta_net(data["train"].features, data["train"].macro)
        valid_prediction, _ = beta_net(data["valid"].features, data["valid"].macro, train_state)
        train_loss = float(beta_loss(train_prediction, beta_targets["train"], data["train"].mask))
        valid_loss = float(beta_loss(valid_prediction, beta_targets["valid"], data["valid"].mask))
    return train_loss, valid_loss


# %%
factor_scale = max(float(np.std(factor_paths["train"], ddof=1)), 1e-8)
beta_targets = {
    name: data[name].returns
    * torch.tensor(factor_paths[name] / factor_scale, device=device)[:, None]
    for name in data
}
beta_net = BetaNetwork(len(feature_names), len(macro_names)).to(device)
beta_optimizer = optim.Adam(beta_net.parameters(), lr=LEARNING_RATE)
best_beta_state = deepcopy(beta_net.state_dict())
best_beta_valid = float("inf")
best_beta_epoch = 0
beta_history = []
stale = 0

for epoch in range(BETA_EPOCHS):
    beta_net.train()
    prediction, _ = beta_net(data["train"].features, data["train"].macro)
    loss = beta_loss(prediction, beta_targets["train"], data["train"].mask)
    beta_optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(beta_net.parameters(), 1.0)
    beta_optimizer.step()
    if (epoch + 1) % EVAL_EVERY:
        continue
    train_loss, valid_loss = evaluate_beta_train_valid()
    beta_history.append({"epoch": epoch + 1, "train_mse": train_loss, "valid_mse": valid_loss})
    if valid_loss < best_beta_valid:
        best_beta_valid = valid_loss
        best_beta_state = deepcopy(beta_net.state_dict())
        best_beta_epoch = epoch + 1
        stale = 0
    else:
        stale += 1
    if stale >= BETA_PATIENCE:
        break

beta_net.load_state_dict(best_beta_state)
# 显示文字：选定的贝塔检查点：轮次=`{best_beta_epoch}`，验证 MSE=`{best_beta_valid:.6e}`
print(f"Selected beta checkpoint: epoch={best_beta_epoch}, validation MSE={best_beta_valid:.6e}")

# %% [markdown]
# 冻结后的贝塔网络现在首次访问测试集。在每个收益日期单独计算秩 IC，再用 HAC 区间概括。

# %%
beta_net.eval()
state = None
with torch.no_grad():
    for name in ("train", "valid", "test"):
        beta_prediction, state = beta_net(data[name].features, data[name].macro, state)
test_prediction = beta_prediction.cpu().numpy()
test_returns = data["test"].returns.cpu().numpy()
test_mask = data["test"].mask.cpu().numpy()

rows = []
for date_index, timestamp in enumerate(data["test"].dates):
    for symbol_index in np.flatnonzero(test_mask[date_index]):
        rows.append(
            (
                timestamp,
                symbols[symbol_index],
                float(test_prediction[date_index, symbol_index]),
                float(test_returns[date_index, symbol_index]),
            )
        )
metric_frame = pl.DataFrame(
    rows, schema=["timestamp", "symbol", "prediction", "forward_return"], orient="row"
)

# %%
ic_series = cross_sectional_ic_series(
    metric_frame,
    metric_frame,
    pred_col="prediction",
    ret_col="forward_return",
    date_col="timestamp",
    entity_col="symbol",
    min_obs=20,
)
ic_uncertainty = compute_ic_uncertainty(ic_series, horizon=1, n_boot=N_BOOTSTRAP, seed=SEED)
# 显示文字：测试期贝塔 IC=`{ic_uncertainty['mean_ic']:.4f}` [`{ic_uncertainty['ci_hac_lower']:.4f}`, `{ic_uncertainty['ci_hac_upper']:.4f}`]，HAC p 值=`{ic_uncertainty['p_hac']:.3f}`，日期数=`{ic_series.height}`
print(
    f"Test beta IC={ic_uncertainty['mean_ic']:.4f} "
    f"[{ic_uncertainty['ci_hac_lower']:.4f}, {ic_uncertainty['ci_hac_upper']:.4f}], "
    f"HAC p={ic_uncertainty['p_hac']:.3f}, dates={ic_series.height}"
)

# %% [markdown]
# <a id="7-test-diagnostics"></a>
#
# ## 7. 测试期诊断
#
# 因子夏普比率与定价误差衡量学到的定价对象；贝塔秩 IC 衡量资产层面的预测排序。两组诊断彼此无法替代。

# %%
colors = ml4t_palette(3, categorical=True)
beta_history_frame = pl.DataFrame(beta_history)
fig, axes = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"])
names = ["Train", "Validation", "Test"]
annual_sharpes = [factor_metrics[key]["annual"] for key in ("train", "valid", "test")]
axes[0].bar(names, annual_sharpes, color=colors)
zero_line(axes[0])
# 显示文字：年化因子夏普比率
axes[0].set_ylabel("Annualized factor Sharpe")
# 显示文字：各切分的年化因子夏普比率
add_message_title(axes[0], "Annualized factor Sharpe by split")
axes[1].plot(range(1, 11), 10_000 * decile_means, color=COLORS["blue"], marker="o")
zero_line(axes[1])
# 显示文字：按资产定价误差划分的十分位组
axes[1].set_xlabel("Asset pricing-error decile")
# 显示文字：平均定价误差（基点）
axes[1].set_ylabel("Mean pricing error (basis points)")
# 显示文字：各资产十分位组的测试期平均定价误差
add_message_title(axes[1], "Mean test pricing error by asset decile")
# 显示文字：上图以柱形对照训练、验证和测试期的年化因子夏普比率，虚线为零；训练和验证柱明显高于零，测试柱则几乎贴近零而看不清。下图将各资产定价误差分布划成十组，按组以点标出平均误差（基点），连成折线并以零虚线参照。由于分组就是按误差排序，曲线从第一组的负值开始，在中低位组穿越零，第十组达到最大正值。
show_with_alt(
    fig,
    "Two stacked panels. The upper panel is a bar chart of annualized factor Sharpe for "
    "the train, validation and test splits against a dashed zero line; the train and "
    "validation bars stand well above zero and the test bar is too close to zero to see. "
    "The lower panel joins ten markers with a line, plotting the mean pricing error in "
    "basis points inside each decile of the per-asset pricing-error distribution against "
    "a dashed zero line. Because the deciles are ordered by that error, the series rises "
    "from a negative value in the first decile, crosses zero in the low middle deciles, "
    "and reaches its largest positive value in the tenth.",
)

# %%
daily_ics = ic_series["ic"].to_numpy()
fig, axes = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"])
# 显示文字：训练
axes[0].plot(
    beta_history_frame["epoch"],
    beta_history_frame["train_mse"],
    color=COLORS["blue"],
    label="Train",
)
# 显示文字：验证
axes[0].plot(
    beta_history_frame["epoch"],
    beta_history_frame["valid_mse"],
    color=COLORS["amber"],
    label="Validation",
)
axes[0].set_yscale("log")
# 显示文字：贝塔网络训练轮次
axes[0].set_xlabel("Beta-network epoch")
# 显示文字：贝塔目标 MSE
axes[0].set_ylabel("Beta-target MSE")
axes[0].legend()
# 显示文字：贝塔目标 MSE 随贝塔网络训练轮次的变化
add_message_title(axes[0], "Beta-target MSE by beta-network epoch")
axes[1].hist(daily_ics[np.isfinite(daily_ics)], bins=24, color=COLORS["blue"], alpha=0.8)
zero_line(axes[1])
# 显示文字：平均 IC
axes[1].axvline(ic_uncertainty["mean_ic"], color=COLORS["amber"], linewidth=2, label="Mean IC")
# 显示文字：逐日横截面秩 IC
axes[1].set_xlabel("Daily cross-sectional rank IC")
# 显示文字：测试期日期
axes[1].set_ylabel("Test dates")
axes[1].legend()
# 显示文字：测试期不同日期的日度横截面秩 IC
add_message_title(axes[1], "Daily cross-sectional rank IC across test dates")
# 显示文字：两幅图上下排列。上图以对数纵轴显示训练期（深蓝）和验证期（琥珀色）的贝塔目标 MSE 随轮次变化。训练曲线始终平稳下降；验证曲线起初位于其下，在前一百轮中达到峰值，随后回落至训练曲线下方并趋平。下图是测试期日度横截面秩 IC 的直方图，近似对称，中心接近零，约从 -0.6 到 0.6，琥珀色竖线标出均值。
show_with_alt(
    fig,
    "Two stacked panels. The upper panel plots beta-target MSE on a log axis against "
    "beta-network epoch for train (navy) and validation (amber). Train declines smoothly "
    "across the whole range. Validation starts below it, rises to a peak inside the first "
    "hundred epochs, then falls back below train and flattens. The lower panel is a "
    "histogram of the daily cross-sectional rank IC over the test dates: roughly "
    "symmetric, centered near zero, spanning about -0.6 to 0.6, with a vertical amber "
    "line marking the mean.",
)

# %% [markdown]
# 上图中验证 MSE 低于训练 MSE，不能说明网络的泛化能力胜过其训练拟合能力。两条曲线在不同样本上计算同一损失，贝塔目标是收益与因子的乘积，其尺度在不同窗口并不恒定。只有同一条验证曲线内部的变化才能用于选择检查点。

# %% [markdown]
# <a id="8-takeaways"></a>
#
# ## 8. 要点回顾
#
# 1. **SDF 的定义依赖正确的时间对齐。** 当期的资产特征排名和延迟可得的市场状态决定用于下一交易日超额收益的权重。
# 2. **符号至关重要。** 论文将因子定义为 $F=1-M=\omega^\top R^e$；若反转符号，贝塔信号的经济解释也会随之反转。
# 3. **进入测试前结束模型选择。** 验证集用于选择 SDF 与贝塔检查点，两套网络都冻结后才开展最终测试评估。
# 4. **定价与预测回答不同问题。** 因子夏普比率和定价误差用来衡量定价核，日度秩 IC 则衡量贝塔网络为资产排名的表现。
# 5. **这是论文方法的教学改写。** 日频数据、按训练期固定的高流动性资产池、当前快照的 FRED 数据，以及按总敞口归一化的权重，使机制更易检查，却不能复现原论文的月频实验。
#
# 下一篇 [`08_supervised_autoencoder`](08_supervised_autoencoder.ipynb) 回到监督表示学习，直接面向预测目标训练瓶颈层。
