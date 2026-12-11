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
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# <a id="core-deep-learning-architectures-for-time-series"></a>
#
# # 时间序列深度学习的核心架构
#
# **Docker 镜像**：`ml4t-gpu`
#
# 四种神经网络读取相同的输入，即一只交易所交易基金最近六十天的日收益率，各自预测该基金次日的收益率。它们的区别仅在于如何处理这个窗口。全连接网络将窗口展平成一个长向量。一维卷积让一个小滤波器沿窗口滑动。LSTM 和 GRU 则逐日遍历窗口，每一步都把更新后的历史摘要传给下一步。本笔记本衡量的正是最后这种处理方式的代价：逐步遍历所需的计算量随窗口变长而增加。这些额外计算能否提高预测精度，是本章后续内容要探讨的问题。
#
# **学习目标**：
# - 在 PyTorch 中构建全连接网络、一维卷积网络、LSTM 和 GRU，让它们使用相同的输入，使架构成为唯一的区别。
# - 对照同一网络在未参与训练的日期上的误差来解读训练损失曲线，避免把训练损失下降误认为预测有所改善。
# - 以毫秒为单位测量每种网络单个训练步的耗时，并对照各自达到的误差水平考察这项成本。
# - 观察这项成本如何随输入窗口变长而变化，理解为什么逐步遍历窗口的网络与一次读取整个窗口的网络有不同的成本增长规律。
#
# **书中对应章节**：第 13 章第 13.1 节（循环网络及其局限）。LSTM 的原始形式见 Hochreiter 和 Schmidhuber（1997）。
#
# **前提条件**：ETF 价格数据（通过标准加载器 `load_etfs()` 获取）。

# %%
# 中文说明
# 核心深度学习架构：比较 MLP、CNN、LSTM 和 GRU 在收益率预测中的表现。
"""Core Deep Learning Architectures - compare MLP, CNN, LSTM, and GRU for return prediction."""

import os

# 在首次调用 CUDA/cuBLAS 前设置，以便使用确定性 GEMM 内核
# （见下文关于可复现性的说明）。此设置不影响 CPU 运行。
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import time
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import torch
import torch.nn as nn
from ml4t.diagnostic.metrics import cross_sectional_ic_series

from data import load_etfs
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

# %% tags=["parameters"]
SEED = 42
LOOKBACK = 60
HORIZON = 1
HIDDEN_SIZE = 64
EPOCHS = 50
BATCH_SIZE = 32
SYMBOLS = ["SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "GLD", "USO"]
START_DATE = "2015-01-01"
LOOKBACKS = [30, 60, 120, 240]
VALIDATION_START = 0.65
TEST_START = 0.80

# %% [markdown]
# <a id="getting-the-same-numbers-twice"></a>
#
# ## 让两次运行得到相同的数值
#
# 仅固定随机种子还不足以让 GPU 训练精确复现。种子固定了随机选择，例如网络从哪些初始权重出发、窗口打乱后的顺序如何。但 GPU 对一批浮点数求和时，会把求和任务分配给数千个核心，再合并各部分结果。同一段代码运行两次，各部分结果到达的顺序可能不同。浮点加法不满足结合律，因此顺序不同，和就会略有差异。经过五十轮训练，这些微小差异最终会使模型出现明显差别。
#
# `torch.use_deterministic_algorithms(True)` 要求 PyTorch 在有固定运算顺序的实现时一律使用该实现，对没有这种实现的运算则拒绝执行。在笔记本开头、首次调用 CUDA 之前设置 `CUBLAS_WORKSPACE_CONFIG`，矩阵乘法才能使用这些固定顺序的实现。`seed_all` 重新确认这两项设置并重设种子。每次构建网络前都立即调用它，因此无论之前运行过什么，四种网络都从同一个随机数流的起点出发。
#
# 这样可以在同一台机器、同一 PyTorch 构建版本上复现数值结果。换用另一块 GPU，数值就会略有不同。计时结果则完全不在这一保证范围内，因为它还取决于机器同时在执行哪些任务。


# %%
def seed_all(seed: int = SEED) -> None:
    # 中文说明
    # 为 Python、NumPy 和 Torch 设置随机种子，并重新启用固定顺序执行。
    """Seed Python/NumPy/Torch and re-assert fixed-order execution."""
    set_global_seeds(seed)
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# %%
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# 显示文字：使用的设备：`{DEVICE}`
print(f"Using device: {DEVICE}")

seed_all(SEED)

# %% [markdown]
# <a id="the-data"></a>
#
# ## 数据
#
# 输入是八只交易所交易基金的每日收盘价，每只基金跟踪的都是一篮子资产，而非单一公司。选择这些基金是为了涵盖差异很大的风险来源，包括美国大盘股、美国小盘股、美国以外的发达市场和新兴市场、美国长期国债、黄金和原油，使下文的结果不至于只反映某一个市场的特性。我们把价格转换为日**收益率**，即收盘价相对前一日收盘价的变化比例。这样做是因为即使各基金的交易价格水平相差很大，其收益率的量级仍大致可比，而用原始价格训练的网络主要学到的会是各基金的价格水平。
#
# 整个样本期始终使用这八只基金。样本期开始时它们均已存在，且在整个期间都有交易，因此没有基金中途进入或退出样本，这里的分析也不依赖于事先知道哪些基金存续了下来。

# %%
EXPOSURE = {
    "SPY": "US large-cap equity",
    "QQQ": "US large-cap growth equity",
    "IWM": "US small-cap equity",
    "EFA": "Developed non-US equity",
    "EEM": "Emerging-market equity",
    "TLT": "Long-dated US Treasuries",
    "GLD": "Gold",
    "USO": "Crude oil",
}

# %%
etf_df = load_etfs()

start_dt = datetime.fromisoformat(START_DATE)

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

# %% [markdown]
# <a id="what-the-eight-funds-look-like"></a>
#
# ### 八只基金的概况
#
# 每只基金占一行，列出其风险敞口，以及样本期内日收益率的年化标准差。年化时，将日标准差乘以 $\sqrt{252}$，即每年交易日数的平方根。值得关注的是这一列数值的差距。原油的日波动幅度是美国长期国债的数倍，而同一个网络以相同方式训练时会同时看到这两类数据。各基金的日期范围和交易日数相同：上面的宽表只保留八只基金均有交易的日期，因此每只基金提供的都是同一组交易日的数据。

# %%
profile = pl.DataFrame(
    {
        "Symbol": SYMBOLS,
        "Exposure": [EXPOSURE[s] for s in SYMBOLS],
        "Annualised volatility (%)": [
            round(float(returns[s].std()) * np.sqrt(252) * 100, 1) for s in SYMBOLS
        ],
    }
)
# 显示文字：共有 `{returns.height}` 个交易日为全部 `{len(SYMBOLS)}` 只基金所共有，日期从 `{returns['timestamp'][0]}` 至 `{returns['timestamp'][-1]}`
print(
    f"{returns.height} trading days shared by all {len(SYMBOLS)} funds, "
    f"{returns['timestamp'][0]} to {returns['timestamp'][-1]}"
)
profile

# %% [markdown]
# <a id="turning-the-return-series-into-training-examples"></a>
#
# ## 将收益率序列转换为训练样本
#
# 一个训练样本由一个**窗口**及其目标构成：窗口包含某只基金过去 `LOOKBACK` 天的日收益率，与之配对的目标是该基金在窗口结束后第 `HORIZON` 天的收益率。将窗口每次向前滑动一天，就能把每只基金的收益率序列转换成数千个相互重叠的样本，再将八只基金的样本堆叠成一个合并样本集。合并是有意为之：用全部八只基金的数据拟合一个网络，而非为每只基金单独拟合网络，这样下文的比较就不会由某只碰巧容易预测的基金决定。
#
# 目标是次日收益率。次日收益率几乎无法预测，而这正是选择它的用意：目标几乎不含信号，本笔记本便可以把注意力放在各种架构的成本上，而不是哪种架构获胜。

# %% [markdown]
# <a id="sliding-one-window-along-one-fund"></a>
#
# ### 沿一只基金的收益率序列滑动窗口
#
# `create_sequences` 接收一只基金的收益率序列，返回堆叠起来的窗口及其对应的目标。窗口 `i` 覆盖从 `i` 到 `i + lookback - 1` 的位置，目标位于 `i + lookback + horizon - 1`，因此任何窗口都不会包含自身的目标。


# %%
def create_sequences(data: np.ndarray, lookback: int, horizon: int):
    # 中文说明
    # 创建单变量输入序列，以预测期末当天的收益率为目标。
    """Create univariate input sequences with next-horizon return targets."""
    X, y = [], []
    for i in range(len(data) - lookback - horizon + 1):
        X.append(data[i : i + lookback])
        y.append(data[i + lookback + horizon - 1])
    return np.array(X), np.array(y)


# %% [markdown]
# <a id="splitting-on-dates-not-on-window-counts"></a>
#
# ### 按日期而非窗口数量划分样本
#
# 三个区间按**日期在样本期中的位置**划分，两个分界点分别位于样本交易日总数的 `VALIDATION_START` 和 `TEST_START` 处。每个样本按目标所在的日期归入相应区间：第一个分界点之前的目标用于训练网络，两个分界点之间的目标在每轮训练结束后用于评估，但从不参与训练，第二个分界点之后的目标只在最后评估一次。本笔记本中的任何决定，无论是权重、停止训练的时点，还是架构的选择，都不使用第三个区间的数据。
#
# 按目标日期定位，而非按窗口总数的比例切分，后面对不同窗口长度的比较才有意义。只有积累了 `lookback` 天的历史数据，才能构成长度为 `lookback` 天的窗口，因此窗口越长，得到的样本越少。如果按固定比例切分*这些样本*，每种窗口长度的验证区间就会落在不同日期，比较的便是不同的市场时期，而非架构。按目标日期为每个样本定位，就能为所有窗口长度统一固定验证和测试日期。
#
# 还需要留出一个间隔。每个样本的目标是窗口结束后第 `HORIZON` 天的单日收益率，因此要在首个验证目标之前留出 `HORIZON` 天，提前结束训练。这样，从首个评估日向前回溯一个预测期，其间没有任何一天参与过网络拟合。调用者还可通过 `first_target_pos` 让每组样本从相同日期开始。比较不同窗口长度时使用这一设置，改变的就只有每个样本能看到的历史长度。


# %%
def create_panel_sequences(
    returns_df: pl.DataFrame,
    symbols: list[str],
    lookback: int,
    horizon: int,
    val_start_fraction: float = VALIDATION_START,
    test_start_fraction: float = TEST_START,
    first_target_pos: int | None = None,
) -> dict[str, np.ndarray]:
    # 中文说明
    # 汇总各基金的窗口，按固定日期划入训练 / 验证 / 测试区间。
    """Pool per-symbol windows into train / validation / test stretches fixed by date."""
    timestamps = returns_df["timestamp"].to_numpy()
    n_days = len(timestamps)
    val_start = int(n_days * val_start_fraction)
    test_start = int(n_days * test_start_fraction)
    earliest = lookback + horizon - 1
    target_pos = np.arange(earliest, n_days)  # 与 create_sequences 逐元素对齐
    selectors = {
        "train": (target_pos >= max(earliest, first_target_pos or earliest))
        & (target_pos < val_start - horizon),
        "val": (target_pos >= val_start) & (target_pos < test_start - horizon),
        "test": target_pos >= test_start,
    }
    if any(sel.sum() == 0 for sel in selectors.values()):
        raise ValueError(f"lookback {lookback}: a stretch came out empty")

    parts: dict[str, list[np.ndarray]] = {
        f"{axis}_{split}": [] for split in selectors for axis in ("X", "y")
    }
    parts |= {"test_dates": [], "test_symbols": []}
    for symbol in symbols:
        X_symbol, y_symbol = create_sequences(returns_df[symbol].to_numpy(), lookback, horizon)
        for split, sel in selectors.items():
            parts[f"X_{split}"].append(X_symbol[sel])
            parts[f"y_{split}"].append(y_symbol[sel])
        parts["test_dates"].append(timestamps[target_pos[selectors["test"]]])
        parts["test_symbols"].append(np.full(int(selectors["test"].sum()), symbol))
    return {name: np.concatenate(chunks) for name, chunks in parts.items()}


# %% [markdown]
# <a id="scoring-a-forecast-the-information-coefficient"></a>
#
# ### 用信息系数评估预测
#
# 平方误差说明预测值与实际收益率相差多远，却不能说明预测是否有用，因为交易者依据排序行动：买入预测表现最好的基金，避开预测表现最差的基金。**信息系数**（IC）直接衡量这种排序。对每个日期，先按预测收益率给八只基金排名，再按实际收益率排名，然后计算两组排名的相关系数，即 Spearman 秩相关系数。预测顺序完全正确时，该系数为 `+1`，顺序完全相反时为 `-1`，预测不含排序信息时为 `0`。本笔记本随后对各测试日的系数取平均。
#
# 有两项设置值得注意。`min_obs=5` 表示八只基金中至少五只有数据时才评估该日期。如果采用库的默认值十，八只基金的面板中所有日期都会被舍弃。如果某一天网络给八只基金预测的数值*完全相同*，预测排名就全部并列，相关系数无从计算，库会返回 `NaN`。计算均值时会排除这些日期，同时单独统计**覆盖情况**。这样就能看出哪个网络经常给出并列预测，而不会让一个仅按碰巧保留下来的日期计算的均值掩盖这一点。排除日期时必须显式检查 `NaN`：polars 将 `NaN` 和 null 视为不同的值，而 `drop_nulls` 会保留 `NaN`，只要留下一个，均值也会变成 `NaN`。


# %%
def cross_sectional_ic(y_true, y_pred, dates, symbols):
    # 中文说明
    # 计算有定义日期上的平均横截面 Spearman IC，并统计日期覆盖情况。
    #
    # 返回一个字典，包含平均 IC（仅对 IC 有定义的日期取平均）、IC 有定义的日期数及总日期数。如果模型在某一天对所有基金给出的预测都并列（秩的方差为零），当天的 IC 就是 `NaN`。计算均值时会排除这些日期（同时过滤 null 和 NaN，因为 polars 的 `drop_nulls` 会保留 NaN）。
    """Mean cross-sectional Spearman IC over defined dates, plus date coverage.

    Returns a dict with the mean IC (over dates where it is defined), and the
    counts of defined vs total dates. A date's IC is `NaN` when the model's
    predictions are tied across all symbols (zero rank variance); those dates are
    excluded from the mean (filtering both null and NaN, since polars `drop_nulls`
    leaves NaN in place).
    """
    pred_df = pl.DataFrame({"timestamp": dates, "symbol": symbols, "prediction": y_pred})
    ret_df = pl.DataFrame({"timestamp": dates, "symbol": symbols, "forward_return": y_true})
    ic_per_date = cross_sectional_ic_series(
        pred_df,
        ret_df,
        pred_col="prediction",
        ret_col="forward_return",
        date_col="timestamp",
        entity_col="symbol",
        min_obs=5,
    )
    defined = ic_per_date.filter(pl.col("ic").is_not_null() & pl.col("ic").is_not_nan())
    n_total = ic_per_date.height
    n_defined = defined.height
    mean_ic = float(defined["ic"].mean()) if n_defined else float("nan")
    return {"ic": mean_ic, "n_defined": n_defined, "n_total": n_total}


# %% [markdown]
# <a id="building-the-three-stretches"></a>
#
# ### 构建三个数据区间
#
# PyTorch 需要形状为 `(examples, time steps, features)` 的张量。这里只有收益率这一个特征，因此在窗口末尾增加一个长度为一的维度。


# %%
def to_tensor(array: np.ndarray) -> torch.Tensor:
    # 中文说明
    # 将一个窗口数组或目标数组移至计算设备。
    """Move one array of windows or targets onto the compute device."""
    return torch.FloatTensor(array).unsqueeze(-1).to(DEVICE)


# %%
splits = create_panel_sequences(returns, SYMBOLS, LOOKBACK, HORIZON)
test_dates, test_symbols = splits["test_dates"], splits["test_symbols"]

X_train_t, y_train_t = to_tensor(splits["X_train"]), to_tensor(splits["y_train"])
X_val_t, y_val_t = to_tensor(splits["X_val"]), to_tensor(splits["y_val"])
X_test_t, y_test_t = to_tensor(splits["X_test"]), to_tensor(splits["y_test"])

# 显示文字：窗口长度为 `{LOOKBACK}` 天，汇总 `{len(SYMBOLS)}` 只基金的窗口后，`{len(splits['X_train']):,}` 个用于训练，`{len(splits['X_val']):,}` 个用于监测验证误差，`{len(splits['X_test']):,}` 个留到最后测试
print(
    f"Windows of {LOOKBACK} days pooled over {len(SYMBOLS)} funds: "
    f"{len(splits['X_train']):,} for training, {len(splits['X_val']):,} for watching, "
    f"{len(splits['X_test']):,} held to the end"
)
# 显示文字：留出集的目标日期从 `{splits['test_dates'].min()}` 至 `{splits['test_dates'].max()}`，训练在每个分界点前 `{HORIZON}` 个交易日停止
print(
    f"Held-back targets run {splits['test_dates'].min()} to {splits['test_dates'].max()}; "
    f"training stops {HORIZON} trading day(s) short of each boundary"
)

# %% [markdown]
# <a id="the-four-networks"></a>
#
# ## 四种网络
#
# 四种网络都接收相同的窗口，输出一个数值。它们处理窗口的方式各不相同，每种方式都体现了对收益率序列中哪些结构有用的不同假设。
#
# 这四种网络的规模**没有**刻意配平。每种架构都采用其常见写法，隐藏单元数设为 `HIDDEN_SIZE`，由此得到的参数量相差数倍。结果中会一并列出参数量，便于对照理解计算成本。如果要让参数量相等，就得把循环网络缩小到实际无人使用的规模，回答的也就不是本章要问的问题了。

# %% [markdown]
# <a id="the-fully-connected-network"></a>
#
# ### 全连接网络
#
# 窗口被展平成一个包含 `lookback` 个数值的向量，再依次通过三个全连接层。展平后，网络不再显式利用这些数值的时间顺序：位置 3 和位置 47 只是两个输入位置，它们之间的任何关系都得由网络从数据中学习。好处是所有输入可以同时使用，因此整个前向传播只需几次矩阵乘法，各时间位置之间无需相互等待。


# %%
class MLPForecaster(nn.Module):
    def __init__(self, lookback: int, hidden_size: int):
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(lookback, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, 1)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.flatten(x)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        return self.fc3(x)


# %% [markdown]
# <a id="the-one-dimensional-convolution"></a>
#
# ### 一维卷积
#
# **卷积**让一个短滤波器沿窗口滑动，并记录它在每个位置的响应。这里的滤波器宽度为三天。所有位置共用同一个滤波器，因此网络在第 5 天学会识别的模式，到第 50 天无需重新学习就能识别。正因如此，对于相同的输入，卷积层的参数量远小于全连接层。各个位置的滤波运算彼此独立，因此可以一次并行完成整个滑动过程。
#
# `padding=1` 在两端各补一个零，使输出与输入等长。这样，以最后一天为中心的滤波器在右侧读到的是补零位置，而非未来收益率，因此不会引入未来信息。不过，以较早日期为中心的滤波器确实可以看到中心之后的日期。这里没有问题，因为整个窗口都早于目标日期。`05_tcn` 构建了严格因果的版本，其中每个位置只能看到它之前的信息。


# %%
class CNNForecaster(nn.Module):
    def __init__(self, lookback: int, hidden_size: int):
        super().__init__()
        self.conv1 = nn.Conv1d(1, hidden_size // 2, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(hidden_size // 2, hidden_size, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(hidden_size, 1)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.pool(x).squeeze(-1)
        return self.fc(x)


# %% [markdown]
# <a id="the-lstm"></a>
#
# ### 长短期记忆网络（LSTM）
#
# **循环**网络逐日遍历窗口，将一个称为隐藏状态的向量从上一步传到下一步。在第 $t$ 天，网络将当天的收益率与第 $t-1$ 天产生的隐藏状态结合，生成新的隐藏状态。处理完最后一天后，从最终状态读出预测值。**长短期记忆**网络（LSTM）是这一思路的标准实现：除了隐藏状态，它还维护第二个向量，即细胞状态，并学习三个小型门控单元，分别决定向细胞状态添加什么、从中擦除什么，以及将其中多少信息输出。正是这些门使它能将信息保留数十个时间步，而普通循环网络在这么长的跨度上会丢失这些信息。
#
# 本笔记本衡量的是这一设计带来的一个后果。第 $t$ 步必须等第 $t-1$ 步完成后才能开始，因此无论有多少硬件可用，一个 $T$ 天的窗口都需要 $T$ 个前后依赖的运算步骤。GPU 的速度优势来自同时执行数千次算术运算，而这种环环相扣的步骤恰恰无法通过并行加速。第 13.1 节从架构上论证了这一点，下文则通过计时来衡量它。


# %%
class LSTMForecaster(nn.Module):
    def __init__(self, hidden_size: int, num_layers: int = 2):
        super().__init__()
        self.lstm = nn.LSTM(1, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        return self.fc(lstm_out[:, -1, :])


# %% [markdown]
# <a id="the-gru"></a>
#
# ### 门控循环单元（GRU）
#
# **门控循环单元**（GRU）是一种更轻量的循环结构。它去掉了独立的细胞状态，将 LSTM 的遗忘门和输入门合并为一个更新门，因此每一步需要学习的权重更少。权重较少通常意味着它比 LSTM 更容易拟合小数据集。不过，它遍历窗口的方式没有改变：仍然逐日处理窗口，因此各步之间仍有同样的依赖关系。


# %%
class GRUForecaster(nn.Module):
    def __init__(self, hidden_size: int, num_layers: int = 2):
        super().__init__()
        self.gru = nn.GRU(1, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        gru_out, _ = self.gru(x)
        return self.fc(gru_out[:, -1, :])


# %% [markdown]
# <a id="training-and-watching-two-losses-at-once"></a>
#
# ## 训练时同时观察两种损失
#
# 遍历所有训练窗口一次称为一个**训练轮次**。下面的循环共运行 `EPOCHS` 轮，每轮都打乱窗口顺序，按 `BATCH_SIZE` 的批大小更新权重。要最小化的是预测值与实际收益率之间的均方误差。
#
# 每轮结束时，还会在从未参与权重更新的验证区间上计算同一种误差。同时记录两种误差，才能读懂损失曲线。只要网络在训练窗口中找到某种结构，训练误差就会下降，而收益率序列中有许多结构只出现在特定的那些日子。容量足够的网络会拟合它们，却丝毫不能因此改善对后续日期的预测。训练误差下降是否有意义，要看验证误差。这里不依据验证误差做任何选择：每种网络都训练完整的 `EPOCHS` 轮，曲线只供解读，不用于调整训练。


# %%
def evaluate_mse(model, X, y) -> float:
    # 中文说明
    # 计算模型在一个区间上的均方误差，不更新权重。
    """Mean squared error of the model on one stretch, with no weight update."""
    model.eval()
    with torch.no_grad():
        return float(nn.functional.mse_loss(model(X), y).item())


# %%
def train_model(model, X_train, y_train, epochs, batch_size, model_name, X_val=None, y_val=None):
    # 中文说明
    # 就地训练模型，并返回每轮的训练损失和验证损失。
    """Train a model in place; return its per-epoch training and validation losses."""
    model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()
    n_samples = len(X_train)
    history: dict[str, list[float]] = {"train": [], "val": []}
    for epoch in range(epochs):
        model.train()
        epoch_loss, n_batches = 0.0, 0
        indices = torch.randperm(n_samples, device=DEVICE)
        for i in range(0, n_samples, batch_size):
            batch_idx = indices[i : i + batch_size]
            optimizer.zero_grad()
            loss = criterion(model(X_train[batch_idx]), y_train[batch_idx])
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1
        train_loss = epoch_loss / n_batches
        history["train"].append(train_loss)
        if X_val is not None:
            history["val"].append(evaluate_mse(model, X_val, y_val))
        if (epoch + 1) % 10 == 0 or epoch == 0:
            tail = f", validation {history['val'][-1]:.6f}" if history["val"] else ""
            # 显示文字：`{model_name}` 轮次 `{epoch + 1}`/`{epochs}`：训练损失 `{train_loss:.6f}``{tail}`
            print(f"{model_name} epoch {epoch + 1}/{epochs}: training {train_loss:.6f}{tail}")
    return history


# %% [markdown]
# <a id="timing-one-training-step"></a>
#
# ### 测量单个训练步的耗时
#
# 总训练时间很难准确衡量一种架构的计算成本。在同一块 GPU 上运行的其他任务都会拉长总耗时。当 `BATCH_SIZE` 为 32 时，每轮训练有相当一部分时间花在 Python 发起计算任务上，而非执行计算本身。这会让一些架构看起来更快，让另一些架构更吃亏，影响程度并不相同。
#
# 这里改用固定的一批 `BENCH_BATCH` 个窗口，对单个训练步计时，其中包括一次前向传播、一次反向传播和一次权重更新。舍弃最初 `warmup` 步的计时，因为首次调用 GPU 内核需要为内存分配和内核编译付出开销，后续调用无需重复承担。随后将该步骤重复 `repeats` 次，报告其中**最快**的一次。取最小值而非均值是有意为之：单步的真实耗时是下限，调度器抢占、其他进程等干扰因素只会使测量值增加。在 GPU 上使用 CUDA 事件而非挂钟计时，因为 GPU 调用在计算完成之前就会将控制权交回 Python，挂钟测到的是任务入队耗时，而非算术运算耗时。
#
# 结果仍然取决于机器。应关注各种架构的耗时排序，以及该排序如何随窗口长度变化，不要把具体的毫秒数当作架构固有的属性。


# %%
BENCH_BATCH = 256


# %%
def benchmark_step(model, x, y, repeats: int = 100, warmup: int = 20) -> float:
    # 中文说明
    # 返回实测的最短单步耗时，结果仍会受机器负载影响。
    """Return the fastest observed step time; the result remains load-sensitive."""
    model.to(DEVICE)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()

    def _one_step() -> None:
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()

    for _ in range(warmup):
        _one_step()

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
        times = []
        for _ in range(repeats):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            _one_step()
            end.record()
            torch.cuda.synchronize()
            times.append(start.elapsed_time(end))
        return min(times)

    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        _one_step()
        times.append((time.perf_counter() - t0) * 1000.0)
    return min(times)


# %% [markdown]
# <a id="running-the-comparison"></a>
#
# ## 运行对比实验
#
# 下面的字典保存的是构造函数，而非已经构建好的模型。每次在循环内重设随机种子后，立即调用相应的构造函数。因此，四种网络的初始权重都从相同种子生成的随机数流中抽取，不会继承先前训练其他架构时留下的状态。

# %%
model_builders = {
    "MLP": lambda: MLPForecaster(LOOKBACK, HIDDEN_SIZE),
    "CNN": lambda: CNNForecaster(LOOKBACK, HIDDEN_SIZE),
    "LSTM": lambda: LSTMForecaster(HIDDEN_SIZE),
    "GRU": lambda: GRUForecaster(HIDDEN_SIZE),
}

results = {}


# %% [markdown]
# <a id="fit-each-architecture-then-score-it-on-the-held-back-stretch"></a>
#
# ### 拟合每种架构，然后在留出集上评估

# %%
for name, build in model_builders.items():
    seed_all(SEED)
    model = build()
    n_params = sum(p.numel() for p in model.parameters())
    # 显示文字：正在训练 `{name}`（`{n_params:,}` 个参数）...
    print(f"\nTraining {name} ({n_params:,} parameters)...")

    history = train_model(model, X_train_t, y_train_t, EPOCHS, BATCH_SIZE, name, X_val_t, y_val_t)

    model.eval()
    with torch.no_grad():
        predictions = model(X_test_t).cpu().numpy().flatten()
        actuals = y_test_t.cpu().numpy().flatten()

    mse = float(np.mean((predictions - actuals) ** 2))
    ic_info = cross_sectional_ic(actuals, predictions, test_dates, test_symbols)

    results[name] = {
        "mse": mse,
        "ic": ic_info["ic"],
        "ic_coverage": (ic_info["n_defined"], ic_info["n_total"]),
        "n_params": n_params,
        "history": history,
    }

# %% [markdown]
# <a id="time-a-step-for-each-architecture"></a>
#
# ### 测量每种架构的单步耗时
#
# 等所有网络都拟合完成后才开始计时，这样基准测试就不会改变后续拟合时的 GPU 状态。每次计时都重设随机种子，使用同一架构新建的网络，而不使用已训练的网络，因为两者在每个训练步中执行的算术运算相同。

# %%
for name, build in model_builders.items():
    seed_all(SEED)
    bench_model = build()
    n_bench = min(BENCH_BATCH, len(X_train_t))
    results[name]["step_ms"] = benchmark_step(bench_model, X_train_t[:n_bench], y_train_t[:n_bench])

# %% [markdown]
# <a id="what-each-architecture-cost-and-what-it-produced"></a>
#
# ## 各种架构的计算成本与预测表现
#
# 每种架构占一行。**参数量**是网络需要学习的权重个数。**单步耗时**是上文测得的单个训练步所用的时间。**测试 MSE** 是最后一个区间上的均方误差，训练时最小化的也是这项指标。**IC** 是前面定义的每日秩相关系数的平均值。**IC 覆盖情况**统计有多少个测试日的 IC 有定义：如果网络对八只基金预测的都是同一个数值，当天就没有可供评估的排序。如果覆盖天数远少于总天数，就说明旁边的均值只基于一部分日期，而哪些日期被纳入，取决于网络自身的表现。
#
# 这两列评估指标回答不同的问题，结论可能不一致。一个网络可能因为每天的预测值都更接近零而取得较低的平方误差，对基金的排序却并不比随机排序更好。另一个网络的排序可能略好，预测值却离实际值更远。应将两列结合起来看。

# %%
comparison_df = pl.DataFrame(
    [
        {
            "Model": name,
            "Parameters": r["n_params"],
            "Step time (ms)": round(r["step_ms"], 3),
            "Test MSE": round(r["mse"], 6),
            "IC": "undefined" if np.isnan(r["ic"]) else f"{r['ic']:.4f}",
            "IC coverage": f"{r['ic_coverage'][0]}/{r['ic_coverage'][1]}",
        }
        for name, r in results.items()
    ]
)
comparison_df

# %% [markdown]
# 无论两列指标最终给出怎样的排序，结果都只来自对一个八只基金面板的一次划分，预测目标又几乎没有信号，因此不足以据此偏好某种架构。次日收益率几乎无法预测，所以最小化平方误差主要靠给出接近均值的预测，而秩相关系数都很小。这些系数之间的差距是否真实存在，本笔记本无法回答：这里只做了一次划分，使用一个随机种子，也没有为任何均值给出区间估计。要确定秩相关系数的差异超出了抽样噪声，就需要重复划分数据，并计算每个均值的标准误。第 6 章的前向滚动评估流程和案例研究笔记本正是为此而设。
#
# 真正提供信息的是成本列，因为它衡量的是架构的特性，而非这个样本的偶然表现：逐日遍历窗口的网络必须完成一些额外计算，而一次读取整个窗口的网络无需承担这部分工作。本笔记本接下来继续考察这一列。

# %% [markdown]
# <a id="reading-the-two-loss-curves"></a>
#
# ### 解读两条损失曲线
#
# 每种架构对应一幅子图，四幅子图的坐标轴范围相同，便于比较曲线高低。每幅子图都以八只基金合并后的次日收益率为目标，展示每轮训练的均方误差。实线表示网络正在最小化的训练误差，虚线表示在验证窗口上计算的同一指标，这些窗口从未参与权重更新。
#
# 曲线可能呈现三种走势，在下图中都能看到。两条线一起下降，说明网络发现的结构在未见过的日期上也成立。两条线都平坦，说明网络没有找到可利用的结构，最终只给出接近均值的预测。对于次日收益率这样的目标，这如实反映了预测能力，算不上失败。实线下降而虚线**上升**，说明网络正在拟合训练日特有的表现。虚线转而向上后，每多训练一轮，预测都会变差，尽管正在最小化的误差仍在下降。正是为了识别这最后一种走势，才值得每轮多做一次前向传播来绘制第二条曲线：单看训练损失，无法将它与第一种走势区分开来。

# %%
fig, axes = plt.subplots(2, 2, figsize=FIGSIZE["grid_2x2"], sharex=True, sharey=True)

for ax, (name, r) in zip(axes.flat, results.items(), strict=True):
    epochs_axis = range(1, len(r["history"]["train"]) + 1)
    # 显示文字：训练
    ax.plot(epochs_axis, r["history"]["train"], color=COLORS["blue"], label="Training")
    # 显示文字：验证
    ax.plot(
        epochs_axis,
        r["history"]["val"],
        color=COLORS["amber"],
        linestyle="--",
        label="Validation",
    )
    ax.set_title(name, loc="left", fontsize="small")

for ax in axes[-1]:
    ax.set_xlabel("Epoch")
for ax in axes[:, 0]:
    # 显示文字：均方误差
    ax.set_ylabel("Mean squared error")
axes.flat[0].legend(frameon=False, fontsize="small")

# 使用整幅图的总标题，因为每幅子图左侧的标题已标明对应的架构。
# 显示文字：各架构每轮的训练误差与验证误差
fig.suptitle(
    "Training and validation error per epoch, by architecture",
    x=0.01,
    ha="left",
    color=COLORS["blue"],
    fontweight="semibold",
)
# 显示文字：四幅子图各对应一种架构，横轴为训练轮次，纵轴为均方误差。各图共用坐标轴范围，以实线表示训练曲线，虚线表示验证曲线，可以看出每种架构的两条曲线从哪一轮开始分离。
show_with_alt(
    fig,
    "Four panels, one per architecture, each plotting mean squared error against "
    "training epoch. Every panel carries a solid training curve and a dashed "
    "validation curve on shared axes, so the epoch at which the two separate is "
    "visible for each architecture.",
)

# %% [markdown]
# <a id="cost-against-error"></a>
#
# ### 计算成本与预测误差
#
# 散点图的横轴是单步训练耗时，纵轴是最后一个时段的预测误差。因此，一个架构对应的点越靠右，就越需要靠较低的纵坐标来证明这份耗时值得。这里采用平方误差，因为每个日期都能计算平方误差，而秩相关系数在某些日期没有定义。

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single"])

for name, r in results.items():
    ax.scatter(r["step_ms"], r["mse"], s=60, color=COLORS["blue"], zorder=5)
    ax.annotate(
        name,
        (r["step_ms"], r["mse"]),
        textcoords="offset points",
        xytext=(0, -14 if name == "LSTM" else 10),
        ha="center",
    )
# 显示文字：单步训练耗时（ms）
ax.set_xlabel("Time for one training step (ms)")
# 显示文字：留出时段的均方误差
ax.set_ylabel("Mean squared error on the held-back stretch")
# 显示文字：在本例中，更高的单步训练成本没有换来更低的误差
# 显示文字：在本机测量一次前向传播、一次反向传播和一次权重更新的总耗时
add_message_title(
    ax,
    "A costlier step buys no lower error here",
    subtitle="One forward pass, backward pass and weight update, timed on this machine",
)
# 显示文字：散点图中有四个带标签的点，每个点代表一种架构。横轴为单步训练耗时，单位为毫秒，纵轴为留出时段的均方误差。
show_with_alt(
    fig,
    "A scatter of four labelled points, one per architecture, with the time for a "
    "single training step in milliseconds across the horizontal axis and mean "
    "squared error on the held-back stretch up the vertical axis.",
)

# %% [markdown]
# 各点在横向上相距较远，在纵向上却很接近。各架构的单步训练成本差异很明显，预测效果的差异则小得多。对于这样一个几乎不可预测的目标，这个结果既在意料之中，也有实际意义：单步耗时高出数倍，总该换来一些好处，但纵轴上看不到相应的误差改善。第 13 章余下的大部分内容都在寻找既能保持预测精度，又无需逐步处理序列的架构。

# %% [markdown]
# <a id="lengthening-the-window"></a>
#
# ## 延长输入窗口
#
# 上面的单步耗时都是在同一窗口长度下测得的。我们想用这些测量结果说明成本如何随窗口延长而变化，只测一种长度无法说明这一点。因此，我们按 `LOOKBACKS` 中的每种长度重新构建全连接网络和 LSTM，并再次计时。
#
# 两者的成本应当以不同的方式增长，原因从代码中就能看出，无需等到测量时才知道。LSTM 对每一天都执行相同的运算，权重完全不取决于窗口长度。延长窗口不会增加参数，却会按比例增加前后相依的计算步数。全连接网络的结构则相反：第一层为每个输入日分配权重，因此延长窗口会增大这一次矩阵乘法的规模，而 GPU 可以把这项计算分摊到各个核心上。下图检验的就是两者的成本是否如各自的结构所预示的那样变化。
#
# 在每种长度下，我们还会拟合这两个网络，并在验证时段评估它们。这样，沿着与成本图相同的窗口长度轴，就能回答第二个问题：增加的历史数据是否有用。两幅子图都不用于选择窗口长度。
#
# 为了在遍历不同窗口长度时只改变一个因素，我们固定了两个条件。按目标日期划分数据已经固定了验证日期。`SWEEP_FIRST_TARGET` 则固定了另一端：对每种长度，都以最长窗口所能对应的最早目标日期作为第一个样本的目标日期。这样，四种长度下的训练日期和样本数都相同。如果不固定这一起点，较短的窗口各自都会多出几百个训练样本，误差差异也就可能归因于样本量不同。

# %%
scaling_architectures = [
    ("MLP", MLPForecaster, lambda lb: {"lookback": lb, "hidden_size": HIDDEN_SIZE}),
    ("LSTM", LSTMForecaster, lambda _lb: {"hidden_size": HIDDEN_SIZE}),
]

scaling_results: dict[tuple[str, int], dict[str, float]] = {}
scaling_batches: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

# %%
SWEEP_FIRST_TARGET = max(LOOKBACKS) + HORIZON - 1

for lb in LOOKBACKS:
    lb_splits = create_panel_sequences(
        returns, SYMBOLS, lb, HORIZON, first_target_pos=SWEEP_FIRST_TARGET
    )
    X_tr, y_tr = to_tensor(lb_splits["X_train"]), to_tensor(lb_splits["y_train"])
    X_va, y_va = to_tensor(lb_splits["X_val"]), to_tensor(lb_splits["y_val"])
    scaling_batches[lb] = (X_tr, y_tr)

    for arch_name, ModelCls, kwargs_for in scaling_architectures:
        seed_all(SEED)
        model = ModelCls(**kwargs_for(lb))
        history = train_model(
            model, X_tr, y_tr, EPOCHS, BATCH_SIZE, f"{arch_name}-{lb}", X_va, y_va
        )
        scaling_results[(arch_name, lb)] = {
            "train_mse": history["train"][-1],
            "val_mse": history["val"][-1],
        }

# %% [markdown]
# <a id="time-a-step-at-each-window-length"></a>
#
# ### 测量各窗口长度下的单步训练耗时
#
# 与之前一样，计时使用重新设置随机种子后初始化的网络，等所有拟合都完成后再统一计时，不穿插在各次拟合之间。

# %%
for lb in LOOKBACKS:
    X_tr, y_tr = scaling_batches[lb]
    for arch_name, ModelCls, kwargs_for in scaling_architectures:
        seed_all(SEED)
        model = ModelCls(**kwargs_for(lb))
        n_bench = min(BENCH_BATCH, len(X_tr))
        scaling_results[(arch_name, lb)]["time"] = benchmark_step(
            model, X_tr[:n_bench], y_tr[:n_bench]
        )

# %%
fig, axes = plt.subplots(1, 2, figsize=FIGSIZE["dual_h_tall"])

for arch, color in (("MLP", COLORS["blue"]), ("LSTM", COLORS["amber"])):
    axes[0].plot(
        LOOKBACKS,
        [scaling_results[(arch, lb)]["time"] for lb in LOOKBACKS],
        "o-",
        color=color,
        label=arch,
    )
    axes[1].plot(
        LOOKBACKS,
        [scaling_results[(arch, lb)]["train_mse"] for lb in LOOKBACKS],
        "o-",
        color=color,
        label=arch,
    )
    axes[1].plot(
        LOOKBACKS,
        [scaling_results[(arch, lb)]["val_mse"] for lb in LOOKBACKS],
        "o--",
        color=color,
    )

# 显示文字：窗口长度（天）
axes[0].set_xlabel("Window length (days)")
# 显示文字：单步训练耗时（ms）
axes[0].set_ylabel("Time for one training step (ms)")
# 显示文字：单步训练耗时随窗口长度的变化
# 显示文字：在本机预热后重复测量，取单步耗时的最小值
add_message_title(
    axes[0],
    "Time for one training step against window length",
    subtitle="Minimum of repeated warmed-up steps, timed on this machine",
)
axes[0].legend(frameon=False, fontsize="small")

axes[1].set_yscale("log")
axes[1].set_xlabel("Window length (days)")
# 显示文字：均方误差（对数刻度）
axes[1].set_ylabel("Mean squared error, log scale")
# 显示文字：各窗口长度下的训练误差和验证误差
# 显示文字：最后一轮训练结束时的误差，实线为训练误差，虚线为验证误差
add_message_title(
    axes[1],
    "Training and validation error at each window length",
    subtitle="Training solid, validation dashed, after the last epoch",
)
axes[1].legend(frameon=False, fontsize="small")

# 显示文字：两幅子图的横轴均为窗口长度，单位为天。左图给出全连接网络和 LSTM 的单步训练耗时。右图采用对数刻度，以实线表示各自的训练误差，以虚线表示验证误差。
show_with_alt(
    fig,
    "Two panels sharing a horizontal axis of window length in days. The left panel "
    "plots the time for one training step for the fully connected network and the "
    "LSTM; the right panel plots each one's training error as a solid line and its "
    "validation error as a dashed line, on a logarithmic scale.",
)

# %% [markdown]
# 这两幅子图把本笔记本的论点呈现在同一张图中，分别展示延长窗口带来的两种影响。
#
# 左图中，在所有测过的窗口长度下，循环网络都比全连接网络慢。循环网络的耗时随窗口延长而上升，全连接网络的耗时却几乎不变。这就是顺序计算的代价：对循环网络而言，更长的窗口意味着更多前后相依的步骤，而对全连接网络而言，只需执行一次规模更大的矩阵乘法，将输入送入输入维度更宽的第一层。
#
# 读图时应关注两条曲线各自的耗时水平和彼此的差距，不必细究斜率。这里每一步只需几毫秒，即使预热后反复测量并取最小值，结果仍会受到本机其他任务的影响。在负载较高的机器上遍历同样的窗口长度，左图的波动会明显增大，两种架构的快慢次序不变，但耗时不再随窗口长度单调变化。
#
# 右图中，每种架构的两条曲线并未一同下降，而是彼此分开。窗口越长，全连接网络的输入位置越多，也就越有能力精确拟合训练日的数据。它的训练误差随之下降，但这种下降本应预示的验证误差改善并未出现。无论窗口多长，循环网络都使用相同的一组权重，模型容量没有增加，两条误差曲线也都保持平坦。两种架构都没能利用额外的历史数据改善预测。训练曲线与验证曲线之间的差距，正是训练误差降幅中未能转化为实际预测改善的部分。只看左图而忽略右图，就会用这部分表面改善来衡量计算成本是否值得。
#
# **这项比较无法证明什么。** 仅对一个包含八只基金的面板按时间顺序做一次划分，无法就哪种架构更善于预测金融数据得出稳健结论。第 6 章介绍了要做出此类判断所需的前向滚动验证流程，案例研究笔记本则实际应用了这一流程。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **使用相同的输入和训练流程比较架构。** 本笔记本对所有架构使用相同的窗口、数据划分、优化器、训练轮数和随机种子，因此结果表中两行之间的差别反映的是架构差异，而非不同实验设置造成的差异。确保这些条件一致占了大部分工作量。省略这一步，不同的架构比较就容易得出相互矛盾的结论。
# 2. **从第一次运行起就同时记录训练误差和验证误差。** 仅凭训练曲线，无法区分网络是在学习规律还是在记忆样本，因为两者看起来都像在进步。要得到第二条曲线，每轮只需多做一次前向传播。
# 3. **按目标日期划分样本，并留出一个预测期的隔离间隔。** 样本的归属取决于目标日期落在哪一段，而非窗口从哪一段开始。输入窗口向前回溯时跨过分界线并不构成泄漏，因为模型做决策时已经掌握了这段历史。真正的泄漏发生在训练目标需要用后续评分日的数据才能确定时，因此在首个验证目标日期之前，训练要留出 `HORIZON` 天的间隔。这两处设置即使选错也不会触发警告：模型照常训练，评分照常算出，结果却会悄然偏乐观。
# 4. **测量单步训练耗时，而非整个训练过程的耗时。** 在共享硬件上，总训练耗时既反映架构本身，也同样反映同时运行的其他任务。预热后多次测量单步耗时并取最小值，既可用于比较架构，也足够稳定，可用于比较不同窗口长度。
# 5. **顺序架构与并行架构的计算成本随窗口长度变化的方式不同，原因就在代码里。** 循环网络每天执行相同的运算，因此窗口越长，前后相依的步骤越多，参数量却不变。对全连接网络而言，更长的窗口会增大第一层的输入维度，对应的是一次规模更大的矩阵乘法。第 13 章后续介绍的架构都试图保留循环网络对序列的建模能力，同时免去逐步计算的代价：N-BEATS 采用分解（`02_nbeats_interpretable`），注意力机制则并行比较每一对位置（`04_transformers`）。
# 6. **更大的模型容量和更多的输入并不意味着更多的信息。** 延长窗口既为全连接网络增加了参数，也让它有更大的空间去拟合训练日的数据，却没有提供更多可供发现的信号，因此两条误差曲线逐渐分开。对于次日收益率这样缺乏规律的目标，恰恰是容量无法随窗口增大的架构，其训练误差才没有给出预测能力有所改善的假象。
#
# **已知局限。** 这里只对八只基金按时间顺序划分了一次，只使用了一个预测期和一个随机种子，也没有搜索超参数。这些结果无法证明哪种架构的预测更好，秩相关系数也太小，无法据此尝试做出判断。耗时取决于本机硬件和所用的 PyTorch 构建版本。更换硬件后，架构的快慢次序以及耗时随窗口长度变化的规律仍然成立，具体的毫秒数则会改变。此外，仅用八只基金计算秩相关系数，衡量得相当粗略：一只基金的排名变动就会使系数大幅变化，因此在取平均值之前，每日数值本身就有很大的噪声。
#
# **下一步**：`02_nbeats_interpretable` 将构建第一种旨在保持预测精度、同时免去逐步计算的架构。
