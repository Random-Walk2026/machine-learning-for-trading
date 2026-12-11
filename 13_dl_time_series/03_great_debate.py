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
# <a id="linear-baselines-against-a-transformer"></a>
#
# # 线性基准模型与 Transformer 的比较
#
# **Docker 镜像**：`ml4t-gpu`
#
# 2022 年，Zeng 等人发表了一篇以问题为题的论文，*Are Transformers Effective for Time Series Forecasting?*（《Transformer 能有效预测时间序列吗？》）。他们给出的答案大体是否定的。在九个标准预测基准上，只需一次矩阵乘法的模型就追平或超过了多种据称达到当时最佳水平的 Transformer 架构。这一结果没有表明注意力机制无法用于序列。它表明，此前声称注意力机制有效的论文并未选用足够强的基准进行比较。
#
# 本笔记本在 SPY 日收益率上复现这一比较的设计。我们构建论文中的三种线性模型、一个 Transformer 编码器和两种完全不含参数的预测方法，并一同评分。随后，我们重做原论文的一项诊断实验：打乱每个输入窗口内各交易日的顺序，观察表现是否变差。原论文用这项实验支持其判断，即被测的 Transformer 原本就没有利用时间顺序。
#
# **学习目标**：
#
# - 构建三种 LTSF-Linear 模型：一种将输入窗口直接线性映射为预测值，一种先把窗口分成平滑部分和余项再做映射，还有一种在映射前减去最后一个观测值，映射后再将其加回。
# - 在相同的输入窗口上构建 Transformer 编码器，比较它与单个矩阵在参数量上的差异。
# - 将恒预测为零和重复最后一个观测值这两种方法列入同一张表，让每个训练过的模型都与这两种方法对照，避免只在训练过的模型之间互比。
# - 打乱每个输入窗口内的时间顺序，测量各模型因此损失了多少，以区分哪些模型利用了序列顺序。
#
# **书中对应内容**：第 13 章第 13.4 节（线性基准与 Transformer 的比较）。
# Zeng 等（2022），*Are Transformers Effective for Time Series Forecasting?*
#
# **前置条件**：`01_core_architectures`；通过标准加载器 `load_etfs()` 获取的 ETF 价格数据。

# %%
# 中文说明
# 检验在时间序列预测中，简单线性模型能否优于 Transformer。
"""Test whether simple linear models can outperform Transformers on time series."""

import os
import time
from datetime import datetime

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import plotly.graph_objects as go
import polars as pl
import torch
import torch.nn as nn
from plotly.subplots import make_subplots

from data import load_etfs
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
SEED = 42
LOOKBACK = 96
HORIZON = 24
D_MODEL = 32
N_HEADS = 4
N_LAYERS = 2
EPOCHS = 30
BATCH_SIZE = 32
START_DATE = "2015-01-01"


# %%
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# 显示文字：使用的设备：`{DEVICE}`
print(f"Using device: {DEVICE}")

set_global_seeds(SEED)
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

# %% [markdown]
# <a id="the-data"></a>
#
# ## 数据
#
# 只用一条序列来进行这项比较，即 SPY 的每日收益率。这是刻意的设计：要检验的是单序列预测能力。如果引入多只基金的面板，模型间就会多出另一种差异，即如何处理横截面，而这不在本实验的测量范围内。
#
# 尽管如此，仍会载入五只基金，唯一目的是确定交易日历。保留五只基金均有交易的日期，可以得到统一的日历，无需再解释不同标的留下的缺口，也与本章其他笔记本使用的日历一致。随后从中取出 SPY 这一列。
#
# 与 `02_nbeats_interpretable` 不同，这次预测收益而非价格。收益没有可沿趋势外推的水平，因此不会遇到前篇所测量的问题，即所有测试输入都落在训练范围之外。取而代之的是更难的问题：可预测的信息少之又少。这正是下文的无参数预测难以超越的原因。

# %%
etf_df = load_etfs()

start_dt = datetime.fromisoformat(START_DATE)
SYMBOLS = ["SPY", "QQQ", "IWM", "TLT", "GLD"]

close_wide = (
    etf_df.filter(pl.col("symbol").is_in(SYMBOLS) & (pl.col("timestamp") >= start_dt))
    .pivot(on="symbol", values="close", index="timestamp")
    .drop_nulls()
    .sort("timestamp")
)

feature_cols = [c for c in close_wide.columns if c != "timestamp"]
returns = close_wide.with_columns(
    [pl.col(c).pct_change().alias(c) for c in feature_cols]
).drop_nulls()

series = returns["SPY"].to_numpy().astype(np.float32)
dates = returns["timestamp"].to_numpy()

# 显示文字：全部 `{len(SYMBOLS)}` 只基金共有 `{len(series)}` 个交易日，从 `{dates[0]}` 到 `{dates[-1]}`
print(f"{len(series)} trading days shared by all {len(SYMBOLS)} funds, {dates[0]} to {dates[-1]}")
# 显示文字：SPY 日收益：均值 `{series.mean():+.5f}`，标准差 `{series.std():.5f}`，故均值距零 `{abs(series.mean()) / series.std():.3f}` 个标准差
print(
    f"SPY daily return: mean {series.mean():+.5f}, standard deviation "
    f"{series.std():.5f}, so the mean is {abs(series.mean()) / series.std():.3f} "
    f"standard deviations from zero"
)

# %% [markdown]
# <a id="the-series-the-models-have-to-forecast"></a>
#
# ### 模型要预测的序列
#
# 左图展示收益率序列本身。它没有明显趋势，水平保持在零附近，波动则成簇出现。右图展示自相关：对于每个给定的滞后天数，将各日的收益率与恰好早这么多天的单日收益率配对，计算相关系数。图中还标出了在当前样本量下相关系数与零无法区分的区间，即 $\pm 1.96/\sqrt{n}$。
#
# 结合两幅图，就不难理解本笔记本的实验结果。输出的收益率均值与零的距离仅为一个标准差的一小部分，因此预测零就接近预测均值。如果几乎所有滞后期的自相关系数都落在该区间内，就说明按时间排列的历史收益率与接下来的收益率几乎没有线性关系，而本笔记本的每个模型都要尝试找出这种关系。

# %%
n_lags = 40
centred = series - series.mean()
denom = float((centred**2).sum())
acf = [float((centred[k:] * centred[:-k]).sum()) / denom for k in range(1, n_lags + 1)]
conf = 1.96 / np.sqrt(len(series))

fig_data = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=["SPY daily returns", "Autocorrelation of those returns"],
)
fig_data.add_trace(
    go.Scatter(x=dates, y=series, line=dict(color=COLORS["blue"], width=1), name="Return"),
    row=1,
    col=1,
)
fig_data.add_trace(
    go.Bar(x=list(range(1, n_lags + 1)), y=acf, marker_color=COLORS["slate"], name="ACF"),
    row=1,
    col=2,
)
for sign in (1, -1):
    fig_data.add_hline(y=sign * conf, line_dash="dot", line_color=COLORS["neutral"], row=1, col=2)
# 显示文字：日期
fig_data.update_xaxes(title_text="Date", row=1, col=1)
# 显示文字：滞后期（交易日）
fig_data.update_xaxes(title_text="Lag (trading days)", row=1, col=2)
# 显示文字：每日收益率
fig_data.update_yaxes(title_text="Daily return", row=1, col=1)
# 显示文字：与相应天数前的收益率的相关系数
fig_data.update_yaxes(title_text="Correlation with the return that many days earlier", row=1, col=2)
# 显示文字：拟合任何模型之前，先看序列中有什么可供预测
fig_data.update_layout(
    title="What there is to forecast, before any model is fitted", showlegend=False
)
# 显示文字：两幅图。左图按日期展示 SPY 的日收益率，围绕零上下波动，高波动时段成簇出现。右图展示某天收益与若干天前收益之间的相关系数，滞后期从一天至四十天。点线标出在这个样本量下相关系数无法与零区分的范围。
show_plotly_with_alt(
    fig_data,
    "Two panels. The left plots SPY's daily return against date, centred on zero with "
    "volatility arriving in bursts. The right is a bar chart of the correlation "
    "between a day's return and the return a given number of days earlier, for lags "
    "one to forty, with dotted lines marking the band inside which a correlation is "
    "indistinguishable from zero at this sample size.",
)


# %% [markdown]
# <a id="sequence-builder"></a>
#
# ### 构建序列
#
# 每个输入由连续 `LOOKBACK` 天的日收益构成，预测目标是随后的 `HORIZON` 个收益。与仅以一天为目标的 `01_core_architectures` 不同，这里一次性预测整段路径。下文的线性模型通过一次矩阵乘法就能映射到这段路径，这也使我们有理由把它的参数量与 Transformer 进行比较。


# %%
def create_sequences(data, lookback, horizon):
    # 中文说明
    # 滑动生成单变量预测所需的“历史回看窗口 → 未来预测区间”样本对。
    """Sliding lookback → forecast horizon pairs for univariate forecasting."""
    X, y = [], []
    for i in range(len(data) - lookback - horizon + 1):
        X.append(data[i : i + lookback])
        y.append(data[i + lookback : i + lookback + horizon])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


# %%
X, y = create_sequences(series, LOOKBACK, HORIZON)

n = len(X)
train_target_cutoff = LOOKBACK + int(n * 0.70)
val_target_cutoff = LOOKBACK + int(n * 0.85)
target_start = np.arange(LOOKBACK, len(series) - HORIZON + 1)
target_end = target_start + HORIZON - 1

train_mask = target_end < train_target_cutoff
val_mask = (target_start >= train_target_cutoff) & (target_end < val_target_cutoff)
test_mask = target_start >= val_target_cutoff

X_train, y_train = X[train_mask], y[train_mask]
X_val, y_val = X[val_mask], y[val_mask]
X_test, y_test = X[test_mask], y[test_mask]

# 显示文字：输入序列：`{X.shape}`，目标：`{y.shape}`
print(f"Sequences: {X.shape}, Target: {y.shape}")
# 显示文字：训练集：`{len(X_train)}`，验证集：`{len(X_val)}`，测试集：`{len(X_test)}`
print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

# %% [markdown]
# 截断点定义在原始收益序列上，每个样本按其预测目标所处的日期分配给相应分区。一个目标跨 `HORIZON` 天，凡预测期跨越分区边界的样本都直接舍弃，确保同一目标日期不会出现在两个分区。生产环境所需的滚动前推程序见第 6 章。本篇所有模型面对相同的时间切分，单次按时序切分已足以完成这种比较。

# %% [markdown]
# <a id="model-definitions"></a>
#
# ## 模型定义
#
# <a id="linear-plain"></a>
#
# ### 简单线性模型（Linear）
#
# 最简单的基准只用一次矩阵乘法将回看窗口映射到预测期，不做分解或归一化。


# %%
class Linear(nn.Module):
    # 中文说明
    # 从回看窗口到预测期的普通线性映射，是最简单的基准。
    """Plain linear mapping from lookback to horizon - the simplest baseline."""

    def __init__(self, lookback, horizon):
        super().__init__()
        self.linear = nn.Linear(lookback, horizon)

    def forward(self, x):
        return self.linear(x)


# %% [markdown]
# <a id="d-linear-split-the-window-before-mapping-it"></a>
#
# ### D-Linear：先拆分窗口，再做映射
#
# 先将窗口拆分为平滑部分和余项。平滑部分是移动平均，以每一天周围 `kernel_size` 天的均值替换当天的值；用原窗口减去均值，就得到余项。然后对两部分分别应用独立的线性映射，把两组预测相加。其想法是，外推缓慢的漂移趋势与外推围绕趋势的波动是两回事。每一部分配一个矩阵，模型便可以分别处理。
#
# 为了做完平均后仍保留原窗长度，需要在两端扩展窗口。扩展使用端点值的重复，而非用零填充。用零填充会把两端的均值拉向零，偏偏这两端正是预测最依赖的位置：窗口起点，尤其是最后一天。


# %%
class DLinear(nn.Module):
    # 中文说明
    # 分解线性模型：分别线性映射趋势和余项。
    """Decomposition-Linear: separate linear for trend and remainder."""

    def __init__(self, lookback, horizon, kernel_size=25):
        super().__init__()
        self.lookback = lookback
        self.horizon = horizon
        self.kernel_size = kernel_size
        # 改在 `forward` 中进行填充，采用复制边界值的模式。
        self.avg_pool = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)
        self.linear_trend = nn.Linear(lookback, horizon)
        self.linear_remainder = nn.Linear(lookback, horizon)

    def forward(self, x):
        # x 的形状：（批大小，回看期长度）
        pad = self.kernel_size // 2
        # 复制边界值，让边缘的移动平均使用实际数据，避免为填充而引入虚构的零值样本。
        x_padded = nn.functional.pad(x.unsqueeze(1), (pad, pad), mode="replicate")
        trend = self.avg_pool(x_padded).squeeze(1)[:, : self.lookback]
        remainder = x - trend
        return self.linear_trend(trend) + self.linear_remainder(remainder)


# %% [markdown]
# <a id="n-linear"></a>
#
# ### N-Linear：按末值归一化
#
# 先从输入中减去最后一个值，将结果送入线性层，再加回之前减去的值。


# %%
class NLinear(nn.Module):
    # 中文说明
    # 归一化线性模型：在线性映射前，用最后一个观测值进行归一化。
    """Normalization-Linear: normalize by last value before linear."""

    def __init__(self, lookback, horizon):
        super().__init__()
        self.linear = nn.Linear(lookback, horizon)

    def forward(self, x):
        # x 的形状：（批大小，回看期长度）
        last_val = x[:, -1:]  # （批大小，1）
        x_norm = x - last_val
        forecast = self.linear(x_norm)
        return forecast + last_val


# %% [markdown]
# <a id="the-transformer-as-the-critique-found-it"></a>
#
# ### 原论文所批评的 Transformer
#
# 把窗口中每一天投影为 `D_MODEL` 维向量，即一个词元，再加上学习到的位置向量，使编码器能够区分第 3 天和第 47 天。单凭自注意力无法做到这一点：它把每个词元与其他所有词元比较，却不知道谁先谁后。编码器层计算完成后，预测头将全部 `LOOKBACK` 个词元向量展平成一条长向量，映射为预测结果。
#
# 值得留意这个预测头：大部分参数都用在这里，这也是下方各模型参数量相差如此之多的重要原因。原论文质疑的正是这种设计，模型先花费算力让各位置做注意力运算，最后却依然把所有位置拼接在一起。`04_transformers` 将演示两种改变词元定义的架构，其中一种把连续数日组成一块，另一种把单个特征的整段历史视作一个词元。


# %%
class SimpleTransformer(nn.Module):
    # 中文说明
    # 用于时间序列预测的标准 Transformer 编码器。
    """Vanilla Transformer encoder for time series forecasting."""

    def __init__(self, lookback, horizon, d_model, n_heads, n_layers, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(1, d_model)
        self.pos_encoding = nn.Parameter(torch.randn(1, lookback, d_model) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.head = nn.Linear(lookback * d_model, horizon)

    def forward(self, x):
        # x 的形状：（批大小，回看期长度）
        x = x.unsqueeze(-1)  # （批大小，回看期长度，1）
        x = self.input_proj(x)  # (batch, lookback, d_model)，依次表示批大小、回看窗口长度、模型表示维度。
        x = x + self.pos_encoding
        x = self.encoder(x)
        x = x.flatten(1)  # （批大小，回看期长度 * d_model）
        return self.head(x)


# %% [markdown]
# <a id="training"></a>
#
# ## 训练


# %%
def train_model(model, X_train, y_train, X_val, y_val, epochs, batch_size, lr=1e-3):
    # 中文说明
    # 以 MSE 为损失函数并使用早停，返回（最佳状态下的模型，最佳验证 MSE）。
    """Train with MSE loss + early stopping; returns (best-state model, best val MSE)."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    X_tr = torch.FloatTensor(X_train).to(DEVICE)
    y_tr = torch.FloatTensor(y_train).to(DEVICE)
    X_v = torch.FloatTensor(X_val).to(DEVICE)
    y_v = torch.FloatTensor(y_val).to(DEVICE)
    best_val = float("inf")
    best_state = None
    patience_counter = 0
    for epoch in range(epochs):
        model.train()
        indices = torch.randperm(len(X_tr))
        for i in range(0, len(indices), batch_size):
            idx = indices[i : i + batch_size]
            loss = criterion(model(X_tr[idx]), y_tr[idx])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_v), y_v).item()
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
        if patience_counter >= 5:
            break
    if best_state:
        model.load_state_dict(best_state)
    return model, best_val


# %% [markdown]
# <a id="run-experiments"></a>
#
# ## 运行实验

# %%
model_factories = {
    "Linear": lambda: Linear(LOOKBACK, HORIZON),
    "D-Linear": lambda: DLinear(LOOKBACK, HORIZON),
    "N-Linear": lambda: NLinear(LOOKBACK, HORIZON),
    "Transformer": lambda: SimpleTransformer(LOOKBACK, HORIZON, D_MODEL, N_HEADS, N_LAYERS),
}
models = {}

zero_pred = np.zeros_like(y_test)
repeat_pred = np.repeat(X_test[:, -1:], HORIZON, axis=1)
results = {
    "Zero": {
        "mse": float(np.mean((zero_pred - y_test) ** 2)),
        "mae": float(np.mean(np.abs(zero_pred - y_test))),
        "time": 0.0,
        "params": 0,
    },
    "Closest Repeat": {
        "mse": float(np.mean((repeat_pred - y_test) ** 2)),
        "mae": float(np.mean(np.abs(repeat_pred - y_test))),
        "time": 0.0,
        "params": 0,
    },
}

for name, factory in model_factories.items():
    set_global_seeds(SEED)
    model = factory().to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    # 显示文字：正在训练 `{name}`（`{n_params:,}` 个参数）……
    print(f"\nTraining {name} ({n_params:,} params)...")

    start_time = time.time()
    model, best_val = train_model(model, X_train, y_train, X_val, y_val, EPOCHS, BATCH_SIZE)
    train_time = time.time() - start_time

    model.eval()
    with torch.no_grad():
        pred = model(torch.FloatTensor(X_test).to(DEVICE)).cpu().numpy()

    mse = np.mean((pred - y_test) ** 2)
    mae = np.mean(np.abs(pred - y_test))

    models[name] = model
    results[name] = {"mse": mse, "mae": mae, "time": train_time, "params": n_params}
    # 显示文字：均方误差 MSE=`{mse:.6f}`，平均绝对误差 MAE=`{mae:.6f}`，用时 `{train_time:.1f}` 秒
    print(f"  MSE={mse:.6f}, MAE={mae:.6f}, Time={train_time:.1f}s")

# %% [markdown]
# <a id="results-comparison"></a>
#
# ## 比较结果

# %%
zero_mse = results["Zero"]["mse"]
for result in results.values():
    result["mse_ratio"] = result["mse"] / zero_mse

summary_df = pl.DataFrame(
    [
        {
            "Forecast": name,
            "Parameters": results[name]["params"],
            "Test MSE": results[name]["mse"],
            "MSE / zero forecast": round(results[name]["mse_ratio"], 3),
            "Train seconds": round(results[name]["time"], 1),
        }
        for name in ["Zero", "Closest Repeat", "Linear", "D-Linear", "N-Linear", "Transformer"]
    ]
)
summary_df

# %% [markdown]
# <a id="how-to-read-the-table"></a>
#
# ### 怎样读结果表
#
# 最重要的是 **MSE / 零值预测的 MSE** 一列。如果预测器没有可利用的信息，它可以在所有期限的每一天都预测零。在收益序列上，它是一个很有分量的对手：收益均值接近零，因此这个预测的均方误差基本就是收益本身的方差。如果模型得分大于一，说明它尽管使用了参数，与真实目标的距离却比什么都不说还远。
#
# **重复最近值（Closest Repeat）** 是另一种无参数预测，也是 LTSF 论文使用的基准，即把最后一次观测到的收益延续到整个预测期。在收益序列上，它理应表现较差，原因值得明说：昨天的收益只是来自一个均值几乎为零的分布的一次抽样。重复这个值，相当于凭一次含噪观测就认定整个预测期会走出一条非零路径。因此在本例中，它比预测零更容易战胜。这也揭示出，基准的难度取决于预测对象。把电力需求论文中的基准搬过来，并不会连同该任务里的难度一起搬过来。
#
# **参数量（Parameters）** 一列说明了论证的另一面。无论最终误差如何，各模型为此付出的成本相差很大，线性模型中只有一或两个将窗口映射到预测期的矩阵。

# %%
ordered_models = ["Zero", "Closest Repeat", "Linear", "D-Linear", "N-Linear", "Transformer"]
bar_colors = [
    COLORS["positive"],
    COLORS["neutral"],
    COLORS["blue"],
    COLORS["slate"],
    COLORS["amber"],
    COLORS["copper"],
]
fig = go.Figure(
    go.Bar(
        x=ordered_models,
        y=[results[name]["mse_ratio"] for name in ordered_models],
        marker_color=bar_colors,
        text=[f"{results[name]['mse_ratio']:.2f}x" for name in ordered_models],
        textposition="outside",
        hovertemplate="%{x}<br>MSE relative to zero: %{y:.2f}x<extra></extra>",
    )
)

# 显示文字：所有训练过的模型都与“预测零”比较
# 显示文字：预测方法
# 显示文字：相对于零值预测的测试 MSE
fig.update_layout(
    title="Every trained model, measured against saying nothing",
    xaxis_title="Forecast",
    yaxis_title="Test MSE relative to the zero forecast",
    showlegend=False,
    yaxis_range=[0, max(results[name]["mse_ratio"] for name in ordered_models) * 1.15],
)
fig.add_hline(
    y=1,
    line_dash="dot",
    line_color=COLORS["neutral"],
    annotation_text="zero forecast",
    annotation_position="right",
)
# 显示文字：柱形图展示六种预测，从两种无参数规则，到三个线性模型和一个 Transformer。每根柱表示该方法的测试均方误差为零值预测均方误差的多少倍，点线标出一倍的位置。
show_plotly_with_alt(
    fig,
    "A bar chart of six forecasts, from the two no-parameter rules through the three "
    "linear models to the Transformer, each bar giving its test mean squared error as "
    "a multiple of the zero forecast's, with a dotted line at one.",
)

# %% [markdown]
# <a id="does-any-of-them-use-the-ordering"></a>
#
# ## 这些模型用到了时间顺序吗？
#
# 真正读取序列的模型，在序列的次序被破坏后应当有不同表现。检验方法是将每个测试输入窗口中的日期随机打乱，再运行模型。保持模型权重固定，只改变输入的排列。
#
# 这里测量两个量，因为单看误差不足以回答问题。误差告诉我们打乱顺序平均付出了多少准确度代价；两组预测之间的距离则告诉我们输出本身变没变。即便预测发生很大变化，平均平方误差仍可能原地不动。因此不能因为模型的误差几乎没变，就说它忽略顺序。只有模型给出的*预测*也几乎不动，才说明它在这次检验中几乎没用到顺序。
#
# 这项测试使原论文的批评相当尖锐。Zeng 等人发现，在他们采用的基准上，打乱顺序对 Transformer 的影响很小，却损害了线性模型的表现。这对于完全以建模位置关系为理由引入的注意力层，构成了不利证据。
#
# 这里在另一类序列上做同样诊断，解读时必须考虑数据的差异。原论文中的电力负荷、汇率等基准存在可利用的日度和周度周期，而股票日收益几乎没有什么时序结构可供任何模型利用。因此，在这里打乱顺序影响很小，既可能反映架构特性，也可能反映序列本身。下文会区分这两种解读。

# %%
# 在原始和打乱顺序的测试输入上评估所有模型
X_test_t = torch.FloatTensor(X_test).to(DEVICE)

# 对每个样本分别打乱其时间步顺序
rng = np.random.default_rng(SEED)
X_shuffled = X_test.copy()
for i in range(len(X_shuffled)):
    rng.shuffle(X_shuffled[i])
X_shuffled_t = torch.FloatTensor(X_shuffled).to(DEVICE)

shuffle_results = []
for name, model in models.items():
    model.eval()
    with torch.no_grad():
        pred_orig = model(X_test_t).cpu().numpy()
        pred_shuf = model(X_shuffled_t).cpu().numpy()

    mse_orig = float(np.mean((pred_orig - y_test) ** 2))
    mse_shuf = float(np.mean((pred_shuf - y_test) ** 2))
    # 两组预测之差的均方根，除以原始预测本身的均方根。
    pred_shift = float(
        np.sqrt(np.mean((pred_shuf - pred_orig) ** 2)) / np.sqrt(np.mean(pred_orig**2))
    )
    shuffle_results.append(
        {
            "Model": name,
            "MSE (original)": round(mse_orig, 6),
            "MSE (shuffled)": round(mse_shuf, 6),
            "Delta (%)": round(100 * (mse_shuf - mse_orig) / mse_orig, 1),
            "Prediction shift": round(pred_shift, 3),
        }
    )

shuffle_df = pl.DataFrame(shuffle_results)

fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=["Change in error", "How far the predictions moved"],
)
fig.add_trace(
    go.Bar(
        x=shuffle_df["Model"],
        y=shuffle_df["Delta (%)"],
        marker_color=COLORS["blue"],
        text=[f"{value:+.1f}%" for value in shuffle_df["Delta (%)"]],
        textposition="outside",
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Bar(
        x=shuffle_df["Model"],
        y=shuffle_df["Prediction shift"],
        marker_color=COLORS["amber"],
        text=[f"{value:.3f}" for value in shuffle_df["Prediction shift"]],
        textposition="outside",
    ),
    row=1,
    col=2,
)
fig.add_hline(y=0, line_color=COLORS["neutral"], row=1, col=1)
fig.add_hline(
    y=1.0,
    line_dash="dot",
    line_color=COLORS["neutral"],
    annotation_text="disagreement as large as the forecast",
    annotation_position="bottom right",
    row=1,
    col=2,
)
# 显示文字：测试 MSE 的变化（%）
fig.update_yaxes(title_text="Change in test MSE (%)", row=1, col=1)
# 显示文字：预测偏移量（0 表示没有变化）
fig.update_yaxes(title_text="Prediction shift (0 = unchanged)", row=1, col=2)
# 显示文字：对同一次打乱提出两个不同的问题
fig.update_layout(title="Two different questions about the same shuffle", showlegend=False)
# 显示文字：两幅柱形图展示同样的四个已训练模型。左图是每个输入窗口内各天随机重排后，测试均方误差变化的百分比。右图是各模型的预测偏移量，以原始预测和打乱后的预测之差的均方根，除以原始预测本身的均方根；零表示预测不变。
show_plotly_with_alt(
    fig,
    "Two bar charts over the same four trained models. The left gives the percentage "
    "change in test mean squared error when the days inside every input window are "
    "randomly reordered. The right gives how far each model's predictions moved, as the "
    "root-mean-square gap between its original and shuffled predictions divided by the "
    "root-mean-square size of the originals, with zero meaning unchanged.",
)

# %% [markdown]
# 两幅图回答的问题不同，把这种不同弄清楚正是本节的目的。
#
# **左图只说明平均平方误差变动了多少。** 误差对所有测试窗口求平均，平均值可能掩盖具体变化。两组预测纵然互不相符，与接近零的目标之间仍可能产生相似的平均偏差。因此，左图的柱接近零，只表示打乱顺序后准确度损失很小，不能说明模型给出的预测相同。
#
# **右图检验预测值本身究竟变了没有。** 将各模型在原始顺序与打乱顺序下预测之差的均方根，除以原始预测本身的均方根。零表示在本次测试窗口和这一次打乱中，重排后输出了相同的数字，模型没有利用位置信息。若指标为一，则两组预测之差的均方根与原始预测本身的均方根一样大；若大于一，则差距更大。这个量只衡量变化幅度，不反映预测指向哪一边；即使打乱后的预测只是原预测的某个倍数，也会体现在该指标上。
#
# 刻意采用距离而非相关系数，是因为把原预测乘以二再加一个常数，相关系数仍然为一，但此时模型输出显然依赖位置。相关系数衡量线性关联，却不衡量数值是否一致。要回答“数值是否改变”，需要衡量距离。
#
# 把两图结合起来，与原论文批评所预言的结果对照。它的判断是线性模型依赖位置，而 Transformer 不依赖，因此预期右图会明显不对称：线性模型的柱高，Transformer 的柱接近零。左图中则所有模型的柱都可能很低。如果图中果真如此，说明这些以建模位置关系为全部依据的注意力层，产生的输出却几乎不依赖位置。这一点光看准确度表根本发现不了。
#
# **这个检验有哪些局限？** 左图并未估计不确定性，所以无论柱高还是柱低，都不能据此认定影响确实存在。要估算不确定性，仅仅清点窗口个数并不足够，因为这些窗口相互重叠。相邻样本有 `HORIZON - 1` 个目标日是共享的，因此误差高度相关，有效独立观测数远低于总行数。忽略这一点的检验会给出远窄于证据所支持的置信区间。此外，如果打乱后预测变了但误差没变，说明模型读取了位置，却未从中获益。对股票日收益来说，这正是预期结果，它说明的是序列性质。
#
# 无论数据集为何，一般原则相同：如果某架构声称利用了一种结构，就破坏输入中的该结构，再次评估。只需一次前向传播；任何准确度表都无法代替这项检验。

# %% [markdown]
# <a id="does-a-longer-input-window-help"></a>
#
# ## 延长输入窗口有帮助吗？
#
# Zeng 等人报告，延长输入可使线性模型持续改善，而 Transformer 表现持平甚至变差。这是表明后者未利用新增位置的第二个迹象。这里拟合三种窗口长度。
#
# 所有候选都在**验证集**窗口评分，比较候选方案正是验证集的用途。若在留出的测试期间挑选窗口长度，就已经消耗了这段数据；随后报告的所有测试数字都相当于评估一个曾用该测试集选择的方案。
#
# 为使扫描只改变窗口长度，我们固定两件事。首先，截断点在原收益序列上固定，而不按每种候选各自的序列数比例划分，确保所有候选面对相同目标日期。其次，每个候选都从最长窗口能覆盖的首个训练目标日期开始取训练样本，使三种设置在相同日期上拟合。否则短窗口会拥有更多样本，误差差异也可能仅来自样本量差异。

# %%
lookback_values = [48, 96, 192]
sweep_first_target = max(lookback_values)
lookback_results = []

for lb in lookback_values:
    X_lb, y_lb = create_sequences(series, lb, HORIZON)
    target_start_lb = np.arange(lb, len(series) - HORIZON + 1)
    target_end_lb = target_start_lb + HORIZON - 1
    train_mask_lb = (target_start_lb >= sweep_first_target) & (target_end_lb < train_target_cutoff)
    val_mask_lb = (target_start_lb >= train_target_cutoff) & (target_end_lb < val_target_cutoff)

    X_train_lb, y_train_lb = X_lb[train_mask_lb], y_lb[train_mask_lb]
    X_val_lb, y_val_lb = X_lb[val_mask_lb], y_lb[val_mask_lb]
    zero_val_mse = float(np.mean(y_val_lb**2))

    lb_factories = {
        "Linear": lambda lb=lb: Linear(lb, HORIZON),
        "D-Linear": lambda lb=lb: DLinear(lb, HORIZON),
        "Transformer": lambda lb=lb: SimpleTransformer(lb, HORIZON, D_MODEL, N_HEADS, N_LAYERS),
    }

    for name, factory in lb_factories.items():
        set_global_seeds(SEED)
        model = factory().to(DEVICE)
        model, _ = train_model(
            model,
            X_train_lb,
            y_train_lb,
            X_val_lb,
            y_val_lb,
            EPOCHS,
            BATCH_SIZE,
        )
        model.eval()
        with torch.no_grad():
            pred_lb = model(torch.FloatTensor(X_val_lb).to(DEVICE)).cpu().numpy()
        mse_lb = float(np.mean((pred_lb - y_val_lb) ** 2))
        lookback_results.append(
            {
                "Lookback": lb,
                "Model": name,
                "MSE ratio": mse_lb / zero_val_mse,
            }
        )
    # 显示文字：`{lb}` 天窗口，`{int(train_mask_lb.sum())}` 个训练样本：完成
    print(f"  {lb}-day window, {int(train_mask_lb.sum())} training examples: done")

lookback_df = pl.DataFrame(lookback_results)

fig = go.Figure()
for name, color, dash in [
    ("Linear", COLORS["blue"], "solid"),
    ("D-Linear", COLORS["amber"], "dash"),
    ("Transformer", COLORS["copper"], "solid"),
]:
    subset = lookback_df.filter(pl.col("Model") == name)
    show_text = name == "Transformer"
    fig.add_trace(
        go.Scatter(
            x=subset["Lookback"],
            y=subset["MSE ratio"],
            mode="lines+markers+text" if show_text else "lines+markers",
            name=name,
            line=dict(color=color, dash=dash),
            text=[f"{value:.2f}x" for value in subset["MSE ratio"]] if show_text else None,
            textposition="top center",
            hovertemplate=f"{name}<br>Lookback: %{{x}}<br>Relative MSE: %{{y:.2f}}x<extra></extra>",
        )
    )
fig.add_hline(
    y=1,
    line_dash="dot",
    line_color=COLORS["neutral"],
    annotation_text="zero forecast",
    annotation_position="right",
)
# 显示文字：验证误差与输入窗口长度的关系
# 显示文字：输入窗口长度（交易日）
# 显示文字：相对于零值预测的验证 MSE
fig.update_layout(
    title="Validation error against the length of the input window",
    xaxis_title="Input window (trading days)",
    yaxis_title="Validation MSE relative to the zero forecast",
    xaxis=dict(tickmode="array", tickvals=lookback_values),
)
# 显示文字：三条线分别代表普通线性模型、分解线性模型和 Transformer，横轴为三种设置下的输入窗口长度，纵轴为验证均方误差相对于零值预测的倍数。点线标出一倍的位置。
show_plotly_with_alt(
    fig,
    "Three lines, one each for the plain linear model, the decomposition linear "
    "model and the Transformer, plotting validation mean squared error as a multiple "
    "of the zero forecast's against input window length at three settings, with a "
    "dotted line at one.",
)

# %% [markdown]
# 每条曲线只有三个点，足够看出曲线是否发生变化，却不足以描述架构随窗口长度扩展的规律。原研究在信号强得多的数据上扫描了多得多的设置。这里有意只做一项检查：窗口长度是否依据实测而非习惯选择，检验则在专门留给选择任务的数据分区上进行。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **比较架构时，应把无参数预测列入同一张表。** 两个模型可以排出先后，却可能都不如预测零。在加入第三行之前，排名很容易被当成发现。这就是本篇重现的批评：曾经的 Transformer 论文只与同类模型互比。
# 2. **移用一条基准规则，其难度不会跟着移用。** 对价格水平，重复最近值是很难超过的对手；对收益序列，它却很弱，因为收益只是来自近零均值分布的一次抽样，重复它相当于凭一个噪声很大的数值认定未来整段路径。把其他数据研究中的基准移到自己的数据时，需要重新说明它是否合适。
# 3. **破坏结构以检验模型是否利用了结构。** 若有人说某种架构能利用时间顺序，就把每个输入内部的顺序打乱，再运行一次。只需一次前向传播，也无法从准确度表上直接推出结论。
# 4. **这个检验要评估预测值本身，而不能只看误差。** 平均平方误差可以维持不变，底下的预测值却截然不同。误差的柱接近零，本身回答不了问题。测量打乱前后的预测距离则能直接回答，且必须是距离：任何保持正斜率的仿射缩放都可令相关系数为一，相关系数因此无法说明数值是否有变。
# 5. **在验证分区上选设定，并明确报告这一点。** 此处的窗口扫描属于模型选择。若当作测试结果来报告，就等于把专门留出的数据花在一项曾经用它做出的选择上。
#
# **已知局限。** 这里只有一条序列、一次按时间切分、一个随机种子、一个预测期限，除窗口扫描外没有其他超参数搜索。因此，这里无法对这些架构的一般表现进行排名。股票日收益上具体结果主要取决于序列本身缺少可预测的信息。使用的是原批评所针对的标准 Transformer 编码器，预测头将所有位置展平，并未采用后来回应这一批评的新设计。`04_transformers` 会构建其中两种。此外，表中的训练时间是在共享机器上测得的实际耗时，仅供参考。
#
# **下一篇**：`04_transformers` 构建 PatchTST 和 iTransformer。两者都改变了词元的定义，使注意力机制有更有意义的位置结构可供利用。
