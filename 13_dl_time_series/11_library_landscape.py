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
# <a id="the-same-forecast-written-six-ways"></a>
#
# # 同一个预测任务的六种写法
#
# **Docker 镜像**：`ml4t-gpu`
#
# 本章之前的笔记本都直接基于 PyTorch 编写，包含模型类、训练循环和评估代码。这样适合学习一种架构，却不便于快速试验五种架构。本篇通过几个库编写同一个单变量预测任务，比较的是*使用体验*：需要多少行代码、安装哪些依赖、接口施加哪些限制。
#
# 其中尤其值得理解的是 **sktime**。它提供统一接口 `fit`、`predict` 和 `update`，再把计算委托给 NeuralForecast、PyTorch Forecasting、HuggingFace 或传统方法。因此，从 LSTM 换到 Chronos 或 ARIMA 时，只需更换构造函数，无需重写代码。**Darts** 则采用另一做法，提供自己的 `TimeSeries` 容器和模型实现。
#
# **表格衡量的是实现成本，而非准确度。** 各行采用的目标尺度和测试集并不相同，因此不能跨行解读误差列。表格所在处会说明这一点，表内也用专列标明。之所以加入重复末值的基准，正是为了提供一项口径真正一致的比较。
#
# **学习目标**：
#
# - 分别使用原始框架和封装接口撰写同一预测任务，统计封装实际节省了哪些代码。
# - 阅读比较表，识别哪些列能够跨行比较，哪些列不能。
# - 解释当目标是价格水平而非收益率时，秩相关意味着什么。
# - 判断何时接口的限制值得用减少重复性代码来交换。
#
# **书中对应内容**：第 13 章第 13.7 节，实务框架。
#
# **前置条件**：通过标准加载器 `load_etfs()` 读取的 ETF 价格数据。

# %%
# 中文说明
# 预测库概览：比较直接使用 PyTorch 与使用 sktime 封装接口的预测实现。
"""Library Landscape - compare raw PyTorch vs sktime-wrapped forecasting implementations."""

import logging
import tempfile
import time
import warnings
from datetime import datetime

# pytorch_lightning 会在导入时发出这条提示，下方的 `from darts...` 会触发这一行为。因此需要在导入前安装过滤器，不能等到设置其他过滤器时才处理。
warnings.filterwarnings(
    "ignore",
    message=r".*LeafSpec.*is deprecated",
    module=r".*pytorch_lightning.*",
)

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
import torch
import torch.nn as nn
from darts import TimeSeries
from darts.models import RNNModel
from ml4t.diagnostic.metrics import pooled_ic
from sktime.forecasting.chronos import ChronosForecaster
from sktime.forecasting.patch_tst import PatchTSTForecaster

from data import load_etfs
from utils.reproducibility import set_global_seeds
from utils.style import (  # 导入 COLORS 会启用 ml4t 的 Plotly 模板
    COLORS,
    show_plotly_with_alt,
)

# %% [markdown]
# 下面有三个库会向标准错误输出进度提示：选用了哪种加速器、建议安装日志集成，以及通过 sktime 的 Chronos 封装进入 `transformers` 时出现的一项弃用提示。它们均不表示实际故障，也不是本篇的结果，因此分别在各自命名的日志器中调低输出，而没有设置全局过滤器。这些库实际发出的 warning 仍会出现在渲染结果中。

# %%
logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)
logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)
logging.getLogger("darts").setLevel(logging.ERROR)
logging.getLogger("transformers").setLevel(logging.ERROR)

# %% tags=["parameters"]
SEED = 42
LOOKBACK = 60
HORIZON = 5
HIDDEN_SIZE = 64
EPOCHS = 30
BATCH_SIZE = 32
START_DATE = "2015-01-01"


# %%
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")

set_global_seeds(SEED)

# %% [markdown]
# <a id="data-spy-close-prices"></a>
#
# ## 数据：SPY 收盘价
#
# 只用一个单变量序列，即 SPY 每日收盘价，让每个库看到相同的原始输入。为直接使用 PyTorch 准备 NumPy 序列，同时为 sktime/Darts 准备按工作日索引的 pandas Series。

# %%
etf_df = load_etfs()
start_dt = datetime.fromisoformat(START_DATE)

spy = (
    etf_df.filter((pl.col("symbol") == "SPY") & (pl.col("timestamp") >= start_dt))
    .sort("timestamp")
    .select(["timestamp", "close"])
)

prices = spy["close"].to_numpy().astype(np.float32)
n_seq = len(prices) - LOOKBACK - HORIZON + 1
split_idx = int(n_seq * 0.8)
train_price_end = split_idx + LOOKBACK + HORIZON
price_mean = prices[:train_price_end].mean()
price_std = prices[:train_price_end].std()
prices_norm = (prices - price_mean) / price_std

# 显示文字：SPY：`{len(prices):,}` 个日度观测
print(f"SPY: {len(prices):,} daily observations")

# %% [markdown]
# 上述两步的顺序很重要。*先*在序列样本中固定训练与测试边界，随后仅用截至 `train_price_end` 的价格计算归一化统计量。该索引是任一训练序列的输入窗口加预测期所能到达的最后一个价格位置。如果使用整条序列的均值和标准差进行归一化，测试期的价格水平就会进入训练输入，而任何后续的切分都不会留下这次泄漏的痕迹。

# %% [markdown]
# <a id="pytorch-sequences-normalized"></a>
#
# ### PyTorch 序列（已归一化）


# %%
def create_sequences(data, lookback, horizon):
    # 中文说明
    # 为单变量预测构造（输入，目标）样本对。
    """Create (input, target) pairs for univariate forecasting."""
    X, y = [], []
    for i in range(len(data) - lookback - horizon + 1):
        X.append(data[i : i + lookback])
        y.append(data[i + lookback : i + lookback + horizon].mean())
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


X, y = create_sequences(prices_norm, LOOKBACK, HORIZON)
# 上方已在价格序列中固定 split_idx，使归一化只使用训练数据
X_train, X_test = X[:split_idx], X[split_idx:]
y_train, y_test = y[:split_idx], y[split_idx:]

X_train_t = torch.FloatTensor(X_train).unsqueeze(-1).to(DEVICE)
y_train_t = torch.FloatTensor(y_train).unsqueeze(-1).to(DEVICE)
X_test_t = torch.FloatTensor(X_test).unsqueeze(-1).to(DEVICE)

# 显示文字：序列数：训练集=`{len(X_train):,}`，测试集=`{len(X_test):,}`
print(f"Sequences: train={len(X_train):,}, test={len(X_test):,}")

# %% [markdown]
# <a id="sktime--darts-series-prices-with-datetimeindex"></a>
#
# ### sktime / Darts 序列（带 DatetimeIndex 的价格）

# %%
spy_pd = spy.to_pandas()
spy_series = spy_pd.set_index("timestamp")["close"]
spy_series = spy_series.sort_index()
spy_series.index = pd.DatetimeIndex(spy_series.index)

# 按工作日频率重建索引，用上一有效值填补节假日等造成的缺口。sktime/NeuralForecast 与 Darts 等库要求固定的采样频率。
bday_idx = pd.bdate_range(start=spy_series.index.min(), end=spy_series.index.max(), freq="B")
spy_series = spy_series.reindex(bday_idx).ffill().dropna()
spy_series.index.freq = "B"

sk_split = int(len(spy_series) * 0.8)
y_train_sk = spy_series.iloc[:sk_split]
y_test_sk = spy_series.iloc[sk_split : sk_split + HORIZON]
fh_sk = list(range(1, HORIZON + 1))

# %% [markdown]
# <a id="evaluation-helper"></a>
#
# ### 评估辅助函数
#
# **这里的 IC 与本章其他篇的含义不同。** 笔记本 04 至 10 计算的是*横截面*秩相关，在每个日期比较基金的预测排名与实际排名。此处只有一条序列，没有横截面，函数计算的是预测值与实际值跨时间的秩相关。
#
# 对于价格水平，任何能跟随价格水平变化的预测都能获得接近一的数值，包括直接重复最近观测的预测，下方基准会演示这一点。把 `ic` 列作为排查预测是否荒谬的检查项，判断其他表现则看 MSE。


# %%
def evaluate(y_true, y_pred):
    # 中文说明
    # 计算均方误差（MSE）与 Spearman 秩 IC。
    """Compute MSE and Spearman IC."""
    mse = float(np.mean((y_true - y_pred) ** 2))
    ic = pooled_ic(y_pred, y_true) if len(y_true) > 5 else float("nan")
    return {"mse": round(mse, 6), "ic": round(ic, 4) if np.isfinite(ic) else None}


results = []  # 收集各方法的结果，用于最终比较

# %% [markdown]
# <a id="the-forecast-to-beat"></a>
#
# ### 应当超越的基准预测
#
# 使用任何预测库之前，先用最后一个已观测价格预测未来 `HORIZON` 天的均价。一行代码就能实现，也正是下文每个模型需要超越的基准。在价格水平上它很难超越，因此值得列入表中。
#
# 解读 IC 列同样需要小心。对于具有趋势的价格水平，任何跟随水平波动的预测，与结果的相关性都近乎完美。因此秩相关接近一，更多反映序列性质。基准这一行可以让人直观看到这一点。

# %%
preds_naive = X_test[:, -1]
m_naive = evaluate(y_test, preds_naive)
results.append(
    {
        "Model": "Last value",
        "Library": "None",
        "Lines": "~1",
        "Fit + Predict (s)": 0.0,
        **m_naive,
        "Trainable": False,
        "Target Scale": "normalized",
        "Evaluation Points": len(y_test),
    }
)
# 显示文字：末值基准：MSE=`{m_naive['mse']}`，IC=`{m_naive['ic']}`
print(f"Last-value baseline: MSE={m_naive['mse']}, IC={m_naive['ic']}")

# %% [markdown]
# <a id="part-1-raw-pytorch-lstm"></a>
#
# ## 第 1 部分：直接使用 PyTorch 构建 LSTM
#
# 这是可完全控制实现细节的基准。模型定义、训练循环和评估大约需要 50 行基础代码。


# %%
class LSTMForecaster(nn.Module):
    # 中文说明
    # 用于单变量预测的最简 LSTM。
    """Minimal LSTM for univariate forecasting."""

    def __init__(self, hidden_size, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(1, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


# %%
model = LSTMForecaster(HIDDEN_SIZE).to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.MSELoss()

start = time.time()
for epoch in range(EPOCHS):
    model.train()
    indices = torch.randperm(len(X_train_t))
    epoch_loss, n_batches = 0.0, 0
    for i in range(0, len(X_train_t), BATCH_SIZE):
        batch_idx = indices[i : i + BATCH_SIZE]
        loss = criterion(model(X_train_t[batch_idx]), y_train_t[batch_idx])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
        n_batches += 1
    if (epoch + 1) % 10 == 0:
        # 显示文字：第 `{epoch + 1}`/`{EPOCHS}` 轮：损失=`{epoch_loss / n_batches:.6f}`
        print(f"  Epoch {epoch + 1}/{EPOCHS}: loss={epoch_loss / n_batches:.6f}")
model.eval()
with torch.no_grad():
    preds_pt = model(X_test_t).cpu().numpy().flatten()
pytorch_time = time.time() - start

m = evaluate(y_test, preds_pt)
results.append(
    {
        "Model": "LSTM",
        "Library": "Raw PyTorch",
        "Lines": "~50",
        "Fit + Predict (s)": round(pytorch_time, 1),
        **m,
        "Trainable": True,
        "Target Scale": "normalized",
        "Evaluation Points": len(y_test),
    }
)
# 显示文字：原生 PyTorch LSTM：用时 `{pytorch_time:.1f}` 秒，MSE=`{m['mse']}`，IC=`{m['ic']}`
print(f"Raw PyTorch LSTM: {pytorch_time:.1f}s, MSE={m['mse']}, IC={m['ic']}")
# 显示文字：对照末值基准：相同的 `{len(y_test)}` 个测试点上，MSE=`{m_naive['mse']}`，IC=`{m_naive['ic']}`
print(
    f"  against the last-value baseline: MSE={m_naive['mse']}, IC={m_naive['ic']} "
    f"on the same {len(y_test)} points"
)

# %% [markdown]
# 直接使用 PyTorch 需要定义 LSTM 模型类、训练循环和评估，总共约 50 行。付出编写这些重复性代码的成本，就能完全控制架构和训练过程。
#
# 在把本篇的任何其他数字当作结果之前，请先比较上方打印的两行。它们采用相同尺度和相同测试点，是这里唯一完全同口径的比较，并且基准不需要任何训练。

# %% [markdown]
# <a id="part-2-sktime--neuralforecast-lstm"></a>
#
# ## 第 2 部分：sktime + NeuralForecast LSTM
#
# sktime 封装了 NeuralForecast 的 LSTM。三行调用即可取代 50 行训练循环，底层的循环架构等价。
#
# **依赖说明**：sktime 的神经网络预测器需要 `neuralforecast`，后者依赖 `ray`，此处环境中的 ray 尚无 Python 3.14 wheel 包（[ray-project/ray#56434](https://github.com/ray-project/ray/issues/56434)）。本节因此说明调用方式而不实际运行。另外，较新的 sktime 版本已将封装的 `hidden_size` 参数更名为 `encoder_hidden_size`。

# %% [markdown]
# 在依赖齐全的情况下，调用形式为 `NeuralForecastLSTM(freq=..., input_size=..., max_steps=..., encoder_hidden_size=...)`，然后执行 `fit` 和 `predict`。第 1 部分完整的模型类与训练循环，被一个构造函数取代了。这是使用封装的理由；本环境也揭示了依赖封装的代价：上面的代码在这里完全无法运行。

# %% [markdown]
# <a id="part-3-sktime--pytorch-forecasting-n-beats"></a>
#
# ## 第 3 部分：sktime + PyTorch Forecasting N-BEATS
#
# 通过 sktime 对 PyTorch Forecasting 的封装使用 N-BEATS（第 13.2 节）。外部仍是相同的 `fit()`/`predict()` API，底层架构改变。
#
# **依赖说明**：sktime 的 PyTorch Forecasting 封装需要 `pytorch-forecasting`，作者上一次尝试时还遇到了与 `max_prediction_length` 和 `max_encoder_length` 有关的封装 API 不匹配问题。因此本节只说明调用方法。

# %% [markdown]
# 调用形式为 `PytorchForecastingNBeats(max_prediction_length=...,
# max_encoder_length=..., max_epochs=..., trainer_kwargs=...)`，然后与其他预测器一样执行 `fit` 和 `predict`。这体现了统一接口的作用：把 LSTM 换成 `02_nbeats_interpretable` 中的 N-BEATS，只需更改导入对象和构造函数，数据流程无需改动。
#
# 这也是本篇连续第二个未能实际运行的封装。这个现象本身就有助于了解选择封装的代价。

# %% [markdown]
# <a id="part-4-sktime-patchtst"></a>
#
# ## 第 4 部分：sktime PatchTST
#
# 通过 sktime 对 HuggingFace 的集成使用 PatchTST（第 13.5 节），支持完整训练、微调和零样本三种模式。
#
# **依赖说明**：PatchTST 使用 sktime 的 HuggingFace 后端，无需 `neuralforecast`，因此可在这里的 Python 3.14 环境中运行。首次运行会下载模型文件，并将训练输出写入临时目录。

# %%
forecaster = PatchTSTForecaster(
    fit_strategy="full",
    config={
        "context_length": LOOKBACK,
        "prediction_length": HORIZON,
        "patch_length": 12,
        "num_hidden_layers": 2,
        "d_model": HIDDEN_SIZE,
    },
    training_args={
        "output_dir": tempfile.mkdtemp(prefix="patchtst_"),
        "num_train_epochs": min(EPOCHS, 10),
        "per_device_train_batch_size": BATCH_SIZE,
        "logging_strategy": "no",
    },
)
start = time.time()
forecaster.fit(y_train_sk, fh=fh_sk)
y_pred = forecaster.predict()
t = time.time() - start

m = evaluate(y_test_sk.values, y_pred.values[:HORIZON])
results.append(
    {
        "Model": "PatchTST",
        "Library": "sktime/HuggingFace",
        "Lines": "~8",
        "Fit + Predict (s)": round(t, 1),
        **m,
        "Trainable": True,
        "Target Scale": "raw_price",
        "Evaluation Points": HORIZON,
    }
)
# 显示文字：sktime PatchTST：用时 `{t:.1f}` 秒，MSE=`{m['mse']}`，IC=`{m['ic']}`
print(f"sktime PatchTST: {t:.1f}s, MSE={m['mse']}, IC={m['ic']}")

# %% [markdown]
# 经 HuggingFace 使用 PatchTST 需多做少量配置，例如块大小和训练参数，但仍然沿用 `fit`/`predict` 调用模式。

# %% [markdown]
# <a id="part-5-sktime-chronos-zero-shot-foundation-model"></a>
#
# ## 第 5 部分：sktime Chronos（零样本基础模型）
#
# Chronos（第 13.6 节）**不需要训练**。调用 `fit()` 是为了登记历史数据，所有计算都在 `predict()` 时完成。因此几乎不用编写基础代码，就能快速拿到一个基准，是一种格外简洁的原型开发流程。
#
# **依赖说明**：Chronos 也使用 sktime 的 HuggingFace 后端，可以在当前 Python 3.14 环境运行。首次运行先下载 Chronos 检查点，再生成零样本预测。

# %%
forecaster = ChronosForecaster("amazon/chronos-t5-tiny")
start = time.time()
forecaster.fit(y_train_sk)
y_pred = forecaster.predict(fh=fh_sk)
t = time.time() - start

m = evaluate(y_test_sk.values, y_pred.values)
results.append(
    {
        "Model": "Chronos (tiny)",
        "Library": "sktime/HuggingFace",
        "Lines": "~3",
        "Fit + Predict (s)": round(t, 1),
        **m,
        "Trainable": False,
        "Target Scale": "raw_price",
        "Evaluation Points": HORIZON,
    }
)
# 显示文字：sktime Chronos：用时 `{t:.1f}` 秒（零样本），MSE=`{m['mse']}`，IC=`{m['ic']}`
print(f"sktime Chronos: {t:.1f}s (zero-shot), MSE={m['mse']}, IC={m['ic']}")

# %% [markdown]
# 零样本推理完全省去了训练。准确度取决于目标领域与预训练语料的匹配程度，基础模型的细节见第 13.6 节。

# %% [markdown]
# <a id="part-6-darts-lstm-comparison-point"></a>
#
# ## 第 6 部分：Darts LSTM（另一种参照）
#
# Darts 是一种常用的替代方案，提供自己的 `TimeSeries` 容器与 API，可作为 sktime 生态以外的比较对象。

# %% [markdown]
# Darts 容器有两项细节值得明确说明。第一，需要使用按工作日重新索引的序列，使数据与声明的频率一致。第二，其 `TimeSeries` 默认为 float64。Lightning 训练器的 `accelerator="auto"` 在 Apple Silicon 上选择 MPS 时无法使用该精度，因为 MPS 不支持 float64 张量。转为 float32 后，即可在 CPU、CUDA 和 MPS 上以相同方式运行。

# %%
spy_bday_df = spy_series.reset_index()
spy_bday_df.columns = ["timestamp", "close"]
ts = TimeSeries.from_dataframe(
    spy_bday_df, time_col="timestamp", value_cols="close", freq="B"
).astype(np.float32)
ts_train = ts[:sk_split]
ts_test = ts[sk_split : sk_split + HORIZON]

# 在这里重新设置过滤器，因为从导入单元到本单元之间的某个步骤使 LeafSpec 弃用提示再次出现。过滤器必须在触发警告时仍然生效，仅在初次导入时设置并不足够。
warnings.filterwarnings(
    "ignore",
    message=r".*LeafSpec.*is deprecated",
    module=r".*pytorch_lightning.*",
)

# 省略 output_chunk_length：Darts 的 RNNModel 逐步预测再向前滚动，会覆盖这里传入的任何值。`predict(HORIZON)` 仍会返回 HORIZON 步的结果。
darts_model = RNNModel(
    model="LSTM",
    input_chunk_length=LOOKBACK,
    training_length=LOOKBACK + HORIZON,
    hidden_dim=HIDDEN_SIZE,
    n_epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    random_state=SEED,
    pl_trainer_kwargs={
        "enable_progress_bar": False,
        "enable_model_summary": False,
        "logger": False,
        "accelerator": "auto",
    },
)
start = time.time()
darts_model.fit(ts_train)
y_pred_darts = darts_model.predict(HORIZON)
t = time.time() - start

m = evaluate(ts_test.values().flatten()[:HORIZON], y_pred_darts.values().flatten()[:HORIZON])
results.append(
    {
        "Model": "LSTM",
        "Library": "Darts",
        "Lines": "~10",
        "Fit + Predict (s)": round(t, 1),
        **m,
        "Trainable": True,
        "Target Scale": "raw_price",
        "Evaluation Points": HORIZON,
    }
)
# 显示文字：Darts LSTM：用时 `{t:.1f}` 秒，MSE=`{m['mse']}`，IC=`{m['ic']}`
print(f"Darts LSTM: {t:.1f}s, MSE={m['mse']}, IC={m['ic']}")

# %% [markdown]
# Darts 提供自成体系的生态及自己的 `TimeSeries` 容器，`random_state` 参数保证可复现性，并非所有封装 API 都暴露了这一功能。

# %% [markdown]
# <a id="comparison-table"></a>
#
# ## 比较表
#
# 各行都从 SPY 收盘价出发，表格汇总实际运行成功的方法。在尝试的六个库用法中，本环境可完成原生 PyTorch、sktime 的 PatchTST 和 Chronos，以及 Darts。sktime 的 NeuralForecast 封装在 Python 3.14 中受 `ray` 阻碍，PyTorch Forecasting 封装则遇到上游 API 不匹配。末值基准无需任何库。
#
# **可以跨行比较 `Lines` 和 `Fit + Predict (s)`，不能跨行比较 `mse`。** 原因见 `Target Scale` 和 `Evaluation Points` 两列。原生 PyTorch 与基准针对*归一化后*的目标，在数百个滚动窗口上评分；sktime 和 Darts 则直接预测原始价格水平，只在一次 `HORIZON` 步预测上评分。仅尺度差异就可使数值相差多个数量级。即便尺度匹配，五个评估点也不足以作这种比较。
#
# 真正可比较的一对是末值基准与原生 PyTorch，它们具有相同尺度、相同测试点。这是本篇唯一有证据支持的准确度比较，值得在看其余各行之前先读。

# %%
if results:
    comparison = pl.DataFrame(results)
else:
    comparison = None
    # 显示文字：未收集到结果，请检查各库的安装情况。
    print("No results collected -- check library installations.")

comparison

# %% [markdown]
# <a id="boilerplate-lines-of-code-per-approach"></a>
#
# ### 各方法需要编写多少基础代码
#
# 这张表最能清楚衡量实现成本。原生 PyTorch 需要定义模型类、编写训练循环；每个封装只需构造函数再加上 `fit` 和 `predict`。行数是近似值，但各行计数口径完全一致，误差列却做不到这一点。

# %%
if results:
    _labels = [f"{r['Model']}<br>({r['Library']})" for r in results]
    _lines = [int(str(r["Lines"]).lstrip("~")) for r in results]
    _colors = [
        COLORS["slate"]
        if r["Library"] == "None"
        else COLORS["amber"]
        if "PyTorch" in r["Library"]
        else COLORS["blue"]
        for r in results
    ]
    fig = go.Figure(
        go.Bar(x=_labels, y=_lines, marker_color=_colors, text=_lines, textposition="outside")
    )
    # 显示文字：各方法所需的大致代码行数
    # 显示文字：大致代码行数
    fig.update_layout(
        title="Approximate lines of code per approach",
        yaxis_title="Approximate lines of code",
        showlegend=False,
    )
    # 显示文字：柱形图展示各方法大致需要的代码行数，每根柱标有模型与库名称。原生 PyTorch 为琥珀色，使用库封装的方法为藏青色，无需库的基准为石板灰色。
    show_plotly_with_alt(
        fig,
        "A bar chart of approximate lines of code, one bar per approach, labelled with "
        "the model and the library. The raw PyTorch bar is amber, the library-wrapped "
        "bars navy, and the no-library baseline slate.",
    )

# %% [markdown]
# <a id="when-to-use-each-approach"></a>
#
# ## 何时选用哪种方法
#
# 书中第 13.7 节比较各库的*能力*，如面板支持和基础模型。本表着重于*实现体验*：
#
# | 方法 | 实现成本 | 灵活程度 | 适用情形 |
# |----------|----------------------|-------------|----------|
# | **原生 PyTorch** | 约 50 行，需要完整的基础代码 | 可控制全部细节 | 自定义架构、横截面排序、研究 |
# | **sktime** | 约 3–8 行 | 受 `fit`/`predict` API 限制 | 快速制作原型、切换后端、标准化基准测试 |
# | **Darts** | 约 10 行 | 中等，有自己的 `TimeSeries` 容器 | 概率预测、自包含的生态 |
# | **Chronos / 时间序列基础模型** | 约 3 行，无需训练 | 无（仅零样本） | 快速建立基准、冷启动场景 |
#
# sktime 提供单一接口 `fit`、`predict`、`update`，将计算委托给 NeuralForecast（LSTM、TCN）、PyTorch Forecasting（N-BEATS、TFT）、HuggingFace（PatchTST、Chronos）以及传统方法（ETS、ARIMA）。因此可以在不改数据流程的情况下比较 LSTM、基础模型和 ARIMA。本篇也展示了这层间接调用的代价：有两个后端在本环境中无法安装或调用，后端不可用时，统一接口也帮不上忙。

# %%
if results:
    _libraries = [r for r in results if r["Library"] != "None"]
    # 显示文字：成功运行的库用法：尝试 6 种，完成 `{len(_libraries)}` 种
    print(f"Library approaches that ran: {len(_libraries)} of 6 attempted")
    trainable = [r for r in _libraries if r["Trainable"]]
    zero_shot = [r for r in _libraries if not r["Trainable"]]
    if trainable:
        fastest = min(trainable, key=lambda r: r["Fit + Predict (s)"])
        # 显示文字：拟合加预测用时最短：`{fastest['Model']}`（`{fastest['Library']}`），`{fastest['Fit + Predict (s)']}` 秒
        print(
            f"Fastest to fit and predict: {fastest['Model']} ({fastest['Library']}) "
            f"at {fastest['Fit + Predict (s)']}s"
        )
    if zero_shot:
        # 显示文字：零样本模型：`{len(zero_shot)}`（无需训练）
        print(f"Zero-shot models: {len(zero_shot)} (no training required)")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **表中有两列可以跨行比较，误差列不能。** 一列是代码行数，另一列是实际经过的时间。每行都记录拟合与预测的合计用时，因为这是所有方法共有的计时范围。Chronos 完全不做拟合，拆开计时会使它的拟合单元格为空，整列也难以统一解读。误差不能跨行比较：原生 PyTorch 在较长的滚动测试集上对归一化目标评分，sktime 和 Darts 则对原始价格水平做一次 `HORIZON` 步预测并评分。尺度差异可使误差相差多个数量级，评估样本数的差异则会改变误差估计的方差。表中列出 `Target Scale` 和 `Evaluation Points`，正是为了让这些差异一目了然。
# 2. **应先看末值基准这一行。** 它与原生 PyTorch 使用相同的尺度和测试点，两者可以直接比较，而且末值基准无需训练。当目标是价格水平时，这个基准很难超越。
# 3. **价格水平上的秩相关不能衡量预测能力。** 任何跟随价格水平的预测都能得到接近一的相关系数，末值基准也一样。因此，本篇的 `ic` 列仅用于诊断。多资产笔记本计算*横截面* IC，考察仅靠跟随价格水平无法回答的问题：在同一日期，模型能否正确预测各资产的相对排名。
# 4. **sktime 是统一接口，本身并非模型库。** 同一个 `fit`/`predict` 接口将工作委托给 NeuralForecast、PyTorch Forecasting、HuggingFace 或传统方法，因此可以在不更改数据流程的情况下对 LSTM、Chronos 和 ARIMA 做基准测试。Darts 采用自己的容器和模型，提供自成体系的实现。
# 5. **封装的代价在于接口未开放的部分。** 遇到自定义损失、非标准训练计划或横截面目标时，`fit`/`predict` 接口便难以满足要求。这正是本章其余部分直接使用 PyTorch 的原因。
# 6. **能否安装也是比较的一部分。** 有些封装未能运行。打印出的计数表明本环境中有多少项演示成功完成，上文各节说明了其余演示分别遇到的障碍。
#
# **下一篇**：`12_case_study_insights` 从单序列演示转向全书的案例研究，汇总这些架构在前推验证中的表现。
