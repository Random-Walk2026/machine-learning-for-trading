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
# <a id="time-series-foundation-models-applied-to-a-panel-they-never-saw"></a>
#
# # 将时间序列基础模型用于从未见过的面板
#
# **Docker 镜像**：`ml4t-gpu`
#
# 本节此前的所有模型都在这个 ETF 面板上拟合。**时间序列基础模型**的做法不同：先在大型、以非金融数据为主的语料库上预训练，再对新的序列直接预测，无需重新拟合。这是把重塑语言与视觉建模的迁移学习思路用于数字序列。
#
# 这里以零样本模式运行两种模型。亚马逊的 **Chronos** 将序列量化为词元，再用 T5 编码器—解码器处理；IBM Granite 的 **TinyTimeMixer** 是一种小型混合架构，与 `06_tsmixer` 实现的模型同属一族。它们与直接在本面板拟合的 LSTM 和带惩罚线性映射作比较。四者读取同样的数据，即一个特征列中 `CONTEXT_LENGTH` 天的历史；固定输入后，差异在于模型是否在此拟合，以及它原本被要求输出什么。
#
# **这项比较实际问什么？** 零样本模型预测上下文序列本身随后 `PREDICTION_LENGTH` 步的路径，取路径均值作为基金的排名分数。标签则是 `LABEL_HORIZON` 个交易日的远期收益，两种期限未绑定。因此，我们检验的是零样本预测能否帮助给资产排序，而不是能否准确预测标签的收益水平。下方表格中零样本模型对应的 MSE 留空，只报告秩 IC，原因就在这里。
#
# **学习目标**：
#
# - 在不拟合的情况下运行预训练预测器，并准确说明其输入和输出。
# - 说明当预测的是一个量、标签却是另一个量时，二者的秩 IC 比较能证明什么，又有哪些结论超出其能力。
# - 指出限定结果适用范围的设计选择：单一特征、第一代模型、固定预测期限和仅采用零样本推理；把本实验的观察与文献中的发现区分开。
#
# **主要参考研究**：
#
# - Rahimikia 等（2025）：在金融序列上以零样本方式使用时间序列基础模型。
# - DELPHYNE（Ding 等，2025）：来自金融预训练数据的负迁移。
# - Rasul 等（2024），Lag-Llama：概率预测。
#
# **书中对应内容**：第 13 章第 13.6 节，其他架构与基础模型。
#
# **前置条件**：ETF 特征（`case_studies/etfs/`）。

# %%
# 中文说明
# 时间序列基础模型：以针对任务训练的基准评估零样本 Chronos 和 TTM。
"""Time Series Foundation Models - evaluate zero-shot Chronos and TTM against task-specific baselines."""

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import torch
import torch.nn as nn
from chronos import ChronosPipeline
from dl_sequences import load_dl_dataset, train_model
from IPython.display import Markdown, display
from ml4t.diagnostic.metrics import cross_sectional_ic_series
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from tsfm_public.models.tinytimemixer import TinyTimeMixerForPrediction

from utils.reproducibility import set_global_seeds
from utils.style import COLORS, add_message_title, show_with_alt

# %% [markdown]
# 下方三个设置直接决定了实验所比较的对象。
#
# `PREDICTION_LENGTH` 是零样本模型的预测期限。它保持固定，且有意不与标签的期限绑定，因为这里把模型当作排名信号而非标签预测器。下方的设计说明会讨论这样做的代价。
#
# `LABEL_HORIZON` 是从决策日期到标签结果确定所经过的交易日数。ETF 案例的主要标签是这段交易日内的收盘到收盘收益。切分时剔除每个边界之前距该边界不超过一个标签期限的全部样本。
#
# `REQUIRE_FOUNDATION_MODELS` 决定 Chronos 或 TTM 在*运行时*失败的处理方式：True 抛出异常，False 在结果表中保留空值行。它不处理缺少安装包的情况；两个库均在模块加载时导入，因此无论设置为何都必须已经安装。

# %% tags=["parameters"]
SEED = 42
CONTEXT_LENGTH = 60
PREDICTION_LENGTH = 10
LABEL_HORIZON = 21
EPOCHS = 30
BATCH_SIZE = 64
LR = 0.001
INFER_BATCH_SIZE = 1_024
MAX_TRAIN_SAMPLES = None
MAX_VAL_SAMPLES = None
MAX_TEST_SAMPLES = None
CHRONOS_NUM_SAMPLES = 10
REQUIRE_FOUNDATION_MODELS = True

# %%
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# 显示文字：使用的设备：`{DEVICE}`
print(f"Using device: {DEVICE}")

set_global_seeds(SEED)

# 显示文字：上下文长度：`{CONTEXT_LENGTH}`
print(f"Context length: {CONTEXT_LENGTH}")
# 显示文字：预测长度：`{PREDICTION_LENGTH}`
print(f"Prediction length: {PREDICTION_LENGTH}")
print(f"Epochs: {EPOCHS}")

# %% [markdown]
# <a id="data-loading"></a>
#
# ## 载入数据
#
# ETF 特征和标签来自案例研究流程。本篇的每个模型读取相同的单变量上下文，即一个特征列中连续 `CONTEXT_LENGTH` 天的数据。这里选出的八列只用于判断各行是否完整，并不会全部作为模型输入。

# %%
mds = load_dl_dataset("etfs")

FEATURE_COLS = mds.feature_names[:8]
TARGET_COL = mds.label_col

df = mds.dataset.drop_nulls(subset=FEATURE_COLS + [TARGET_COL])
# 显示文字：特征（`{len(FEATURE_COLS)}` 个）：`{FEATURE_COLS}`
print(f"Features ({len(FEATURE_COLS)}): {FEATURE_COLS}")
# 显示文字：目标：`{TARGET_COL}`
print(f"Target: {TARGET_COL}")
# 显示文字：dropna 后的行数：`{len(df):,}`
print(f"Rows after dropna: {len(df):,}")
per_date = df.group_by(mds.date_col).len().sort(mds.date_col)
# 显示文字：`{df[mds.date_col].min()}` 至 `{df[mds.date_col].max()}`，共 `{df[mds.entity_cols[0]].n_unique()}` 只基金；每日基金数为 `{per_date['len'].min()}` 至 `{per_date['len'].max()}` 只，中位数 `{per_date['len'].median():.0f}`
print(
    f"{df[mds.date_col].min()} to {df[mds.date_col].max()}, "
    f"{df[mds.entity_cols[0]].n_unique()} funds; funds per date "
    f"{per_date['len'].min()} to {per_date['len'].max()}, median {per_date['len'].median():.0f}"
)
# 显示文字：标签 `{TARGET_COL}`：均值 `{df[TARGET_COL].mean():+.5f}`，标准差 `{df[TARGET_COL].std():.5f}`
print(
    f"Label {TARGET_COL}: mean {df[TARGET_COL].mean():+.5f}, "
    f"standard deviation {df[TARGET_COL].std():.5f}"
)

# %% [markdown]
# <a id="prepare-univariate-contexts"></a>
#
# ## 准备单变量上下文
#
# 基础模型需要单变量时间序列作为上下文。对每个标的，取第一列特征（通常为收盘收益），构建长度为 `CONTEXT_LENGTH` 的滑动窗口。每个窗口与下一时间步的远期收益标签配对。
#
# **预测期限与目标对齐的设计说明。** 下文的零样本基准预测*第一列特征*未来 `PREDICTION_LENGTH` 步的路径，用其均值作为方向分数，再在横截面上与标签 `TARGET_COL` 比较。所有模型采用相同的预测期限（`PREDICTION_LENGTH = 10`），但它不必与标签期限相同。本例 ETF 案例的标签是多日远期收益。因此这个实验是在*探测方向性信号*：检验零样本基础模型对原始历史数值的预测均值，能否在下次再平衡时给资产排出有用的次序，并与针对任务训练的基准给出的排名比较。若将 `PREDICTION_LENGTH` 与标签期限绑定，再按与真实标签相同的定义聚合预测路径，就可以直接评估基础模型对标签的预测。这个变体留作练习，而且会改变下方的各项数值比较。


# %%
def prepare_univariate_contexts(
    df: pl.DataFrame,
    feature_col: str,
    target_col: str,
    context_length: int,
    date_col: str = "timestamp",
    symbol_col: str = "symbol",
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    # 中文说明
    # 逐个标的生成 `feature_col` 的滑动上下文窗口，并与 `target_col` 配对。
    """Sliding-window contexts of `feature_col` paired with `target_col` per symbol."""
    contexts, targets_list, dates_list, symbols_list = [], [], [], []
    # 要用 sorted() 进一步排序，因为 Polars 的 unique() 不保证顺序。否则即使随机种子不变，不同运行中合并后的行顺序，以及 LSTM 看到的每个小批次都会改变。
    for symbol in sorted(df.select(symbol_col).unique().to_series().to_list()):
        sym_df = df.filter(pl.col(symbol_col) == symbol).sort(date_col)
        if len(sym_df) < context_length + 1:
            continue
        values = sym_df[feature_col].to_numpy().astype(np.float32)
        target_values = sym_df[target_col].to_numpy().astype(np.float32)
        dates = sym_df[date_col].to_numpy()
        for i in range(context_length, len(values)):
            ctx = values[i - context_length : i]
            if not np.isfinite(ctx).all():
                continue
            contexts.append(ctx)
            targets_list.append(target_values[i])
            dates_list.append(dates[i])
            symbols_list.append(symbol)
    return (
        contexts,
        np.array(targets_list, dtype=np.float32),
        np.array(dates_list),
        np.array(symbols_list),
    )


# %%
# 取第一项特征作为单变量上下文序列
CONTEXT_FEATURE = FEATURE_COLS[0]
# 显示文字：单变量上下文特征：`{CONTEXT_FEATURE}`
print(f"Univariate context feature: {CONTEXT_FEATURE}")

contexts, targets, dates_arr, symbols_arr = prepare_univariate_contexts(
    df,
    CONTEXT_FEATURE,
    TARGET_COL,
    CONTEXT_LENGTH,
    date_col=mds.date_col,
    symbol_col=mds.entity_cols[0],
)
# 显示文字：样本总数：`{len(contexts):,}`
print(f"Total samples: {len(contexts):,}")

# %% [markdown]
# <a id="temporal-traintest-split"></a>
#
# ## 按时间划分训练集与测试集
#
# 按日期做 60/20/20 的划分，比例与本节其他笔记本相同，而不做前推验证。基础模型推理成本较高，本篇目的是把零样本模型与专门训练的模型比较，不是要检验表现随时间是否稳定。
#
# 必须按日期而非按行号划分。样本由多个资产合并而成，按位置切片可能切开某日横截面，让同一天同时出现在边界两侧。
#
# 边界前也要留出间隔。标签是 `LABEL_HORIZON` 个交易日的收盘到收盘收益，因此边界前最后这么多个交易日内的样本，其标签值要到下一段才确定。如果不留间隔，LSTM 就会用验证期才实现的目标进行拟合，并由测试期才实现的目标来挑选模型。因此删除这些样本。

# %%
unique_dates = np.sort(np.unique(dates_arr))
train_boundary_idx = int(len(unique_dates) * 0.6)
val_boundary_idx = int(len(unique_dates) * 0.8)
train_end_date = unique_dates[train_boundary_idx]
val_end_date = unique_dates[val_boundary_idx]
train_label_cutoff = unique_dates[train_boundary_idx - LABEL_HORIZON]
val_label_cutoff = unique_dates[val_boundary_idx - LABEL_HORIZON]

train_idx = np.where(dates_arr < train_label_cutoff)[0].tolist()
val_idx = np.where((dates_arr >= train_end_date) & (dates_arr < val_label_cutoff))[0].tolist()
test_idx = np.where(dates_arr >= val_end_date)[0].tolist()

# %% [markdown]
# 下面三个样本上限只供本地反复试验，项目提供的运行设置将其保留为 `None`。使用前应了解其作用：它们保留按标的排序、跨资产合并的索引中的*最后*若干行。如果上限不为 `None`，就会得到任意一部分标的，横截面也可能不完整，进而让每日 IC 受到标的排序影响。`07_mamba_ssm` 和 `08_cnn_image_encoding` 演示了另一种做法：从最近的完整日期截取。

# %%
if MAX_TRAIN_SAMPLES and len(train_idx) > MAX_TRAIN_SAMPLES:
    train_idx = train_idx[-MAX_TRAIN_SAMPLES:]
if MAX_VAL_SAMPLES and len(val_idx) > MAX_VAL_SAMPLES:
    val_idx = val_idx[-MAX_VAL_SAMPLES:]
if MAX_TEST_SAMPLES and len(test_idx) > MAX_TEST_SAMPLES:
    test_idx = test_idx[-MAX_TEST_SAMPLES:]

test_dates = dates_arr[test_idx]
test_symbols = symbols_arr[test_idx]

# 显示文字：训练集：`{len(train_idx):,}`，验证集：`{len(val_idx):,}`，测试集：`{len(test_idx):,}`
print(f"Train: {len(train_idx):,}, Val: {len(val_idx):,}, Test: {len(test_idx):,}")
# 显示文字：在每道边界前剔除 `{LABEL_HORIZON}` 个目标日期：验证集始于 `{train_end_date}`，测试集始于 `{val_end_date}`
print(
    f"Purged {LABEL_HORIZON} target dates before each boundary: "
    f"validation starts {train_end_date}, test starts {val_end_date}"
)


# %% [markdown]
# <a id="cross-sectional-ic-helper"></a>
#
# ### 计算横截面 IC 的辅助函数
#
# 使用本节统一的逐日 Spearman 秩相关，让零样本模型与 LSTM、岭回归基准采用同一评分标准。
#
# 当某天模型对所有基金都预测相同数值时，全部名次并列，无相关性可算，该日 IC 就没有定义。库此时返回 `NaN`，Polars 又将 `NaN` 和 null 当作不同值，仅用 `drop_nulls` 会留下前者，而一个这样的值就会使整个均值变为 `NaN`。这里两者都过滤掉，并在报告各项得分时注明实际用于计算均值的日期数。产生近乎恒定预测的零样本模型，恰恰很可能出现并列。


# %%
def cross_sectional_ic_mean(y_true, y_pred, dates, syms):
    # 中文说明
    # 仅在 IC 有定义的日期计算横截面 Spearman IC，并逐日取平均。
    #
    # 返回均值，以及有定义的日期数和全部日期数。同时过滤 null 和 NaN；Polars 的 `drop_nulls` 会保留 NaN。
    """Mean cross-sectional Spearman IC over the dates where it is defined.

    Returns the mean and the defined/total date counts. Filters both null and NaN,
    since polars `drop_nulls` leaves NaN in place.
    """
    pred_df = pl.DataFrame({"timestamp": dates, "symbol": syms, "prediction": y_pred})
    ret_df = pl.DataFrame({"timestamp": dates, "symbol": syms, "forward_return": y_true})
    ic_per_date = cross_sectional_ic_series(
        pred_df,
        ret_df,
        pred_col="prediction",
        ret_col="forward_return",
        date_col="timestamp",
        entity_col="symbol",
    )
    defined = ic_per_date.filter(pl.col("ic").is_not_null() & pl.col("ic").is_not_nan())
    mean_ic = float(defined["ic"].mean()) if defined.height else float("nan")
    return {"ic": mean_ic, "n_defined": defined.height, "n_total": ic_per_date.height}


# %% [markdown]
# <a id="chronos-zero-shot-forecasting"></a>
#
# ## Chronos 零样本预测
#
# 亚马逊 Chronos 用量化将时间序列表示为离散词元，在多样化的数据集上预训练基于 T5 的编码器—解码器。我们检验这些预训练表示能否迁移到 ETF 收益上。

# %%
CHRONOS_SUCCESS = False
chronos_ic = 0.0
chronos_params = None

try:
    model_size = "small"
    # 显示文字：正在载入 Chronos-`{model_size}`……
    print(f"Loading Chronos-{model_size}...")
    chronos = ChronosPipeline.from_pretrained(
        f"amazon/chronos-t5-{model_size}",
        device_map=str(DEVICE),
        dtype=torch.float32,
    )
    chronos_params = sum(p.numel() for p in chronos.model.parameters())
    # 显示文字：Chronos-`{model_size}` 的参数量：`{chronos_params:,}`
    print(f"Chronos-{model_size} parameters: {chronos_params:,}")
    contexts_test = [contexts[i] for i in test_idx]
    y_test_chronos = targets[test_idx]
    scores = []
    for i in range(0, len(contexts_test), BATCH_SIZE):
        batch = contexts_test[i : i + BATCH_SIZE]
        batch_tensors = [torch.tensor(c) for c in batch]
        forecast = chronos.predict(
            inputs=batch_tensors,
            prediction_length=PREDICTION_LENGTH,
            num_samples=CHRONOS_NUM_SAMPLES,
        )
        scores.extend(forecast.mean(dim=1).mean(dim=1).cpu().tolist())
    scores = np.array(scores)
    chronos_result = cross_sectional_ic_mean(y_test_chronos, scores, test_dates, test_symbols)
    chronos_ic = chronos_result["ic"]
    CHRONOS_SUCCESS = True
    # 显示文字：Chronos 的 IC：`{chronos_ic:.4f}`（`{chronos_result['n_total']}` 个测试日期中有 `{chronos_result['n_defined']}` 个可计算）
    print(
        f"Chronos IC: {chronos_ic:.4f} "
        f"(defined on {chronos_result['n_defined']} of {chronos_result['n_total']} test dates)"
    )
except Exception as e:
    # 显示文字：Chronos 失败：`{e}`
    print(f"Chronos failed: {e}")
    if REQUIRE_FOUNDATION_MODELS:
        raise

# %% [markdown]
# <a id="ttm-tinytimemixer-zero-shot-forecasting"></a>
#
# ## TTM（TinyTimeMixer）零样本预测
#
# IBM Granite 的 TTM 是一种轻量的 MLP-Mixer 架构（1–5M 个参数），专为高效的零样本推理设计。它采用前文笔记本讨论过的 TSMixer 架构，在大规模语料上预训练。

# %%
TTM_SUCCESS = False
ttm_ic = 0.0
ttm_params = None
_ttm_loaded = False

try:
    # 显示文字：正在载入 TTM 模型……
    print("Loading TTM model...")
    ttm = TinyTimeMixerForPrediction.from_pretrained(
        "ibm-granite/granite-timeseries-ttm-v1",
    )
    ttm = ttm.to(DEVICE)
    ttm.eval()
    ttm_context_len = getattr(ttm.config, "context_length", None)
    ttm_pred_len = getattr(ttm.config, "prediction_length", None)
    if ttm_context_len is None or ttm_pred_len is None:
        # 显示文字：警告：未找到 TTM 配置属性（API 可能已变化），改用 512/96。可用的配置键：`{sorted(ttm.config.to_dict().keys())}`
        print(
            "WARNING: TTM config attributes not found (API may have changed); "
            f"falling back to 512/96. Available config keys: "
            f"{sorted(ttm.config.to_dict().keys())}"
        )
    ttm_context_len = ttm_context_len or 512
    ttm_pred_len = ttm_pred_len or 96
    ttm_params = sum(p.numel() for p in ttm.parameters())
    # 显示文字：TTM 参数量：`{ttm_params:,}`
    print(f"TTM parameters: {ttm_params:,}")
    print(f"TTM context_length: {ttm_context_len}, prediction_length: {ttm_pred_len}")
    _ttm_loaded = True
except Exception as e:
    # 显示文字：TTM 失败：`{e}`
    print(f"TTM failed: {e}")
    if REQUIRE_FOUNDATION_MODELS:
        raise

# %%
# 在测试集上运行 TTM 推理
if _ttm_loaded:
    try:
        contexts_test = [contexts[i] for i in test_idx]
        y_test_ttm = targets[test_idx]

        scores = []
        for i in range(0, len(contexts_test), BATCH_SIZE):
            batch = contexts_test[i : i + BATCH_SIZE]

            # 通过填充或截断，将上下文调整为 TTM 要求的长度
            processed = []
            for ctx in batch:
                if len(ctx) < ttm_context_len:
                    padded = np.zeros(ttm_context_len, dtype=np.float32)
                    padded[-len(ctx) :] = ctx
                    processed.append(padded)
                else:
                    processed.append(ctx[-ttm_context_len:])

            batch_arr = np.array(processed)[:, :, np.newaxis]
            batch_tensor = torch.tensor(batch_arr, dtype=torch.float32).to(DEVICE)

            with torch.no_grad():
                output = ttm(batch_tensor)

            forecast = output.prediction_outputs
            forecast_slice = forecast[:, :PREDICTION_LENGTH, :]
            mean_forecast = forecast_slice.mean(dim=(1, 2))
            scores.extend(mean_forecast.cpu().tolist())

        scores = np.array(scores)
        ttm_result = cross_sectional_ic_mean(y_test_ttm, scores, test_dates, test_symbols)
        ttm_ic = ttm_result["ic"]
        TTM_SUCCESS = True
        # 显示文字：TTM 的 IC：`{ttm_ic:.4f}`（`{ttm_result['n_total']}` 个测试日期中有 `{ttm_result['n_defined']}` 个可计算）
        print(
            f"TTM IC: {ttm_ic:.4f} "
            f"(defined on {ttm_result['n_defined']} of {ttm_result['n_total']} test dates)"
        )
    except Exception as e:
        # 显示文字：TTM 推理失败：`{e}`
        print(f"TTM inference failed: {e}")
        if REQUIRE_FOUNDATION_MODELS:
            raise

# %% [markdown]
# <a id="lstm-baseline-task-specific-training"></a>
#
# ## LSTM 基准：针对本任务训练
#
# 在此面板上从零训练一个小型 LSTM，使它读取与零样本模型完全相同的单变量上下文。它为上面的分数提供参照：一边是利用手边数据拟合的数万个权重，另一边是在未包含这组数据的大型语料上拟合的数千万个权重。另外，这个 LSTM 直接以标签作为训练目标。


# %%
class LSTMRegressor(nn.Module):
    # 中文说明
    # 对单变量上下文窗口执行回归的简单 LSTM。
    """Simple LSTM for regression on univariate context windows."""

    def __init__(self, input_size: int = 1, hidden_size: int = 32, n_layers: int = 2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, n_layers, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        _, (h_n, _) = self.lstm(x)
        return self.fc(h_n[-1]).squeeze(-1)


# %%
# 为 LSTM 准备三维数组：（样本数，上下文长度 context_length，1）
X_train_lstm = np.array([contexts[i] for i in train_idx])[:, :, np.newaxis]
y_train_lstm = targets[train_idx]
X_val_lstm = np.array([contexts[i] for i in val_idx])[:, :, np.newaxis]
y_val_lstm = targets[val_idx]
X_test_lstm = np.array([contexts[i] for i in test_idx])[:, :, np.newaxis]
y_test_lstm = targets[test_idx]

lstm = LSTMRegressor(input_size=1, hidden_size=64, n_layers=2).to(DEVICE)
lstm_params = sum(p.numel() for p in lstm.parameters())
# 显示文字：LSTM 参数量：`{lstm_params:,}`
print(f"LSTM parameters: {lstm_params:,}")

history = train_model(
    lstm, X_train_lstm, y_train_lstm, X_val_lstm, y_val_lstm, EPOCHS, LR, BATCH_SIZE, DEVICE
)

# %%
lstm.eval()
with torch.no_grad():
    y_pred_lstm_chunks = []
    for i in range(0, len(X_test_lstm), INFER_BATCH_SIZE):
        X_test_t = torch.FloatTensor(X_test_lstm[i : i + INFER_BATCH_SIZE]).to(DEVICE)
        y_pred_lstm_chunks.append(lstm(X_test_t).cpu().numpy())
    y_pred_lstm = np.concatenate(y_pred_lstm_chunks)

lstm_result = cross_sectional_ic_mean(y_test_lstm, y_pred_lstm, test_dates, test_symbols)
lstm_ic = lstm_result["ic"]
lstm_mse = np.mean((y_pred_lstm - y_test_lstm) ** 2)
# 显示文字：LSTM 测试结果：
print("\nLSTM Test Results:")
print(f"  MSE: {lstm_mse:.6f}")
# 显示文字：Spearman 秩 IC：`{lstm_ic:.4f}`
print(f"  Spearman IC: {lstm_ic:.4f}", end="")
# 显示文字：（`{lstm_result['n_total']}` 个测试日期中有 `{lstm_result['n_defined']}` 个可计算 IC）
print(f"  (defined on {lstm_result['n_defined']} of {lstm_result['n_total']} test dates)")

# %% [markdown]
# <a id="ridge-baseline"></a>
#
# ## 岭回归基准
#
# 将上下文窗口展平为特征向量并拟合岭回归，得到最简单的基准模型。

# %%
X_train_flat = np.array([contexts[i] for i in train_idx])
y_train_ridge = targets[train_idx]
X_test_flat = np.array([contexts[i] for i in test_idx])
y_test_ridge = targets[test_idx]

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_flat)
X_test_scaled = scaler.transform(X_test_flat)

ridge = Ridge(alpha=1.0)
ridge.fit(X_train_scaled, y_train_ridge)
y_pred_ridge = ridge.predict(X_test_scaled)

ridge_mse = np.mean((y_pred_ridge - y_test_ridge) ** 2)
ridge_result = cross_sectional_ic_mean(y_test_ridge, y_pred_ridge, test_dates, test_symbols)
ridge_ic = ridge_result["ic"]

# 显示文字：岭回归测试结果：
print("Ridge Test Results:")
print(f"  MSE: {ridge_mse:.6f}")
# 显示文字：Spearman 秩 IC：`{ridge_ic:.4f}`
print(f"  Spearman IC: {ridge_ic:.4f}", end="")
# 显示文字：（`{ridge_result['n_total']}` 个测试日期中有 `{ridge_result['n_defined']}` 个可计算 IC）
print(f"  (defined on {ridge_result['n_defined']} of {ridge_result['n_total']} test dates)")

# %% [markdown]
# <a id="results-comparison"></a>
#
# ## 结果比较
#
# 将零样本基础模型与利用本领域数据、针对该任务训练的基准模型比较。


# %% [markdown]
# 以下参数量是从内存中的模型对象直接统计的，因此代表实际使用的模型规模。若某个零样本模型载入失败，对应行就没有可报告的参数量。
#
# 零样本模型的 MSE 有意留空。它们预测的是上下文序列未来 `PREDICTION_LENGTH` 步，再以路径均值作为排名分数。如果计算该均值与 `LABEL_HORIZON` 个交易日远期收益之间的平方误差，就等于在比较两个不同的量。


# %%
def _fmt_params(n):
    return f"{n:,}" if n is not None else "not loaded"


PARAM_COUNTS = {
    "Chronos (Zero-Shot)": _fmt_params(chronos_params),
    "TTM (Zero-Shot)": _fmt_params(ttm_params),
    "LSTM (Task-Specific)": f"{lstm_params:,}",
    "Ridge (Task-Specific)": f"{ridge.coef_.size + 1:,}",
}

rows = []
for name, ic_val, mse_val, model_type, available in [
    (
        "Chronos (Zero-Shot)",
        chronos_ic if CHRONOS_SUCCESS else None,
        None,
        "Foundation",
        CHRONOS_SUCCESS,
    ),
    ("TTM (Zero-Shot)", ttm_ic if TTM_SUCCESS else None, None, "Foundation", TTM_SUCCESS),
    ("LSTM (Task-Specific)", lstm_ic, lstm_mse, "Baseline", True),
    ("Ridge (Task-Specific)", ridge_ic, ridge_mse, "Baseline", True),
]:
    rows.append(
        {
            "Model": name,
            "Type": model_type,
            "Spearman IC": ic_val if available else None,
            "MSE": mse_val,
            "Parameters": PARAM_COUNTS[name],
        }
    )

results_df = pl.DataFrame(rows)
results_df

# %% [markdown]
# **测量了什么，这个数字又代表什么？** 表格为每个模型报告一个数，即一次测试切分上的平均横截面秩 IC。表下的句子由这些数字计算生成，而非人工填入。零样本模型的 MSE 有意留空，因为它们预测的是上下文序列且期限固定，与标签期限不同；若对标签计算平方误差，比较的会是两个不同的量。
#
# **以下四项设计选择限定了结果的解释范围**，而已有文献对每一项都有其他做法：
#
# - **所有模型都只用一个特征。** 第一代 Chronos 和 TTM 是单变量模型，为保持输入一致，四种模型都只读取一列。这样对输入的比较公平，但证据范围也较窄。本节其他篇使用八个动量期限构成的面板，这里没有任何模型能读到整组特征。
# - **使用第一代模型。** Chronos-2 和 Moirai-MoE 可接收多变量输入和外生协变量，本篇两者都没有运行。
# - **只做零样本推理。** 其他部署方式包括上下文学习、参数高效微调和测试时集成。所引文献报告，这些方式可缩小差距。
# - **预测收益。** 已发表的负面结果主要集中在收益预测。波动率和风险价值等目标具有更多可迁移的结构，如趋势、波动聚集和均值回归；经过微调的模型在这些目标上表现更好。
#
# 因此稳妥的解读是：在此处采用的具体配置下，这几种零样本模型没能为 ETF 提供有用的排序，与 Rahimikia 等（2025）的结果一致。但仅凭一个面板、一次切分和一个特征，不足以对基础模型在金融数据上的普遍表现下结论。


# %%
def _scored(candidates):
    # 中文说明
    # 保留运行成功且得分有限的（模型名称，IC）对。
    """Keep the (name, IC) pairs that ran and produced a finite score."""
    return [(name, ic) for name, ic, ok in candidates if ok and np.isfinite(ic)]


_zero_shot = _scored([("Chronos", chronos_ic, CHRONOS_SUCCESS), ("TTM", ttm_ic, TTM_SUCCESS)])
_fitted = _scored([("LSTM", lstm_ic, True), ("Ridge", ridge_ic, True)])


def _verdict(zero_shot, fitted):
    # 中文说明
    # 说明两组得分的相对高低。
    """Say how the two groups of scores sit relative to each other."""
    if not zero_shot or not fitted:
        missing = "no zero-shot model" if not zero_shot else "neither fitted model"
        return f"Comparing the groups needs both, and {missing} produced a finite score."
    if min(v for _, v in fitted) > max(v for _, v in zero_shot):
        return "Every model fitted on this panel scores above every zero-shot one."
    if min(v for _, v in zero_shot) > max(v for _, v in fitted):
        return "Every zero-shot model scores above every model fitted on this panel."
    return "The two groups overlap, so neither leads the other outright."


_incomplete = len(_zero_shot) < 2 or len(_fitted) < 2
# 显示文字：本次运行中零样本模型的得分为
# 显示文字：，而在该面板上拟合的模型得分为
# 显示文字：此项比较中至少有一个模型缺失。
# 显示文字：岭回归的拟合是确定性的。LSTM 在 GPU 上采用固定种子训练，不同运行的 IC 仍有轻微波动，因此应关注组间差距，而非小数末位。
display(
    Markdown(
        "On this run the zero-shot models score "
        + (", ".join(f"{n} {v:+.4f}" for n, v in _zero_shot) or "nothing that ran")
        + ", and the models fitted on this panel score "
        + (", ".join(f"{n} {v:+.4f}" for n, v in _fitted) or "nothing that ran")
        + ". "
        + _verdict(_zero_shot, _fitted)
        + (" At least one model is missing from that comparison." if _incomplete else "")
        + " The ridge fit is deterministic; the LSTM is GPU-trained with fixed seeds and"
        " its IC moves slightly between runs, so read the separation rather than the"
        " decimals."
    )
)

# %% [markdown]
# <a id="two-figures"></a>
#
# ## 两幅图
#
# 第一幅图在同一坐标轴上列出所有模型的秩 IC。第二幅图观察得分最高的已拟合模型究竟输出了什么：以实际结果为横轴绘制预测值的散点，并打印两者标准差之比，以量化预测覆盖了标签离散程度的多少。

# %%
available_rows = [r for r in rows if r["Spearman IC"] is not None]
model_names = [r["Model"] for r in available_rows]
ics = [r["Spearman IC"] for r in available_rows]
bar_colors = [
    COLORS["blue"] if r["Type"] == "Foundation" else COLORS["amber"] for r in available_rows
]

fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
ax.barh(model_names, ics, color=bar_colors)
# 显示文字：Spearman 秩 IC（测试集）
ax.set_xlabel("Spearman IC (test)")
ax.axvline(0, color=COLORS["neutral"], linestyle="--", alpha=0.7)
# 显示文字：各模型的平均横截面 Spearman 秩 IC
# 显示文字：ETF 远期收益，单次测试切分（琥珀色表示在本面板拟合，藏青色表示零样本）
add_message_title(
    ax,
    "Mean cross-sectional Spearman IC by model",
    subtitle="ETF forward returns, one test split (amber = fitted on this panel, navy = zero-shot)",
)
# 显示文字：横向柱形图展示各模型的平均横截面 Spearman IC，每根柱代表一个模型，竖直虚线标出零值。在本面板上拟合的模型为琥珀色，零样本模型为藏青色。
show_with_alt(
    fig,
    "A horizontal bar chart of mean cross-sectional Spearman IC, one bar per model, "
    "with a dashed vertical line at zero. Bars for the models fitted on this panel "
    "are amber and the zero-shot bars are navy.",
)

# %%
sample_n = min(500, len(y_test_lstm))
spread_ratio = float(np.std(y_pred_lstm) / np.std(y_test_lstm))
# 显示文字：LSTM 预测离散程度 / 真实结果离散程度：`{spread_ratio:.3f}`（标准差分别为 `{np.std(y_pred_lstm):.5f}` 和 `{np.std(y_test_lstm):.5f}`）
print(
    f"LSTM prediction spread / outcome spread: {spread_ratio:.3f} "
    f"(standard deviations {np.std(y_pred_lstm):.5f} and {np.std(y_test_lstm):.5f})"
)

fig, ax = plt.subplots(figsize=(5.5, 5.5), constrained_layout=True)
ax.scatter(y_test_lstm[:sample_n], y_pred_lstm[:sample_n], alpha=0.3, s=10, color=COLORS["amber"])
# 显示文字：实际远期收益
ax.set_xlabel("Actual forward return")
# 显示文字：预测收益
ax.set_ylabel("Predicted return")
# 两轴使用相同尺度。否则斜率为 1 的线会被画成几乎垂直的带状，图中要展示的预测幅度压缩就看不出来了。
axis_limit = (
    float(max(np.abs(y_test_lstm[:sample_n]).max(), np.abs(y_pred_lstm[:sample_n]).max())) * 1.05
)
ax.set_xlim(-axis_limit, axis_limit)
ax.set_ylim(-axis_limit, axis_limit)
ax.set_aspect("equal")
ax.axline((0, 0), slope=1, color=COLORS["neutral"], linestyle="--", alpha=0.5)
# 显示文字：LSTM 预测与相应实际结果的对照
# 显示文字：抽取的 `{sample_n}` 个测试点，两轴使用相同尺度
add_message_title(
    ax,
    "LSTM predictions against the outcomes they were predicting",
    subtitle=f"{sample_n} sampled test points, both axes on one scale",
)
# 显示文字：正方形散点图展示抽样测试点的预测收益与实际远期收益，两轴采用相同尺度，对角虚线是完全校准的预测所在的位置。点云呈细窄的水平带状：实际结果铺满横轴，预测却挤在零附近的一条窄带中，这正是上方所示标准差之比衡量的现象。
show_with_alt(
    fig,
    "A square scatter of predicted return against actual forward return for a sample "
    "of test points, both axes on the same scale, with a dashed diagonal marking where "
    "a perfectly calibrated prediction would lie. The cloud is a narrow horizontal "
    "band: the outcomes span the full width while the predictions occupy a thin strip "
    "near zero, which is the spread ratio printed above.",
)

# %% [markdown]
# <a id="why-zero-shot-fails-on-finance"></a>
#
# ## 为什么零样本预测在金融领域失效？
#
# 上述结果与近期文献一致。主要发现如下：
#
# - **$R^2$ 为负**：Rahimikia 等（2025）报告，Chronos 和 TimesFM 在标普 500 数据上的 $R^2$ 分别为 $-1.37\%$ 和 $-2.80\%$，表现比直接用均值做预测还差。
# - **负迁移**：DELPHYNE 的结果表明，在预训练中加入金融数据会*损害*模型在通用基准上的表现，而模型在金融任务上仍然失效。
# - **根本原因**：接近零的自相关、厚尾、非平稳性和对抗性动态（模式一旦被利用就会消失），使金融数据与预训练语料在分布上存在根本差异。
# - **预训练语料泄漏**：除了常规时间切分需要防范的泄漏，预训练语料本身也是泄漏渠道。如果时间序列基础模型的预训练数据与评估期重叠，就难以认定评估结果体现了零样本预测能力。
# - **风险预测有所不同**：在所引文献中，时间序列基础模型在波动率和 VaR 预测上取得了较好的结果，因为这些目标具有更强的可迁移结构，如趋势、聚集性和均值回归。
#
# 完整的证据综述见第 13.6 节，其中也讨论了第二代模型（Chronos-2、Moirai-MoE）和效率前沿。

# %% [markdown]
# <a id="the-same-model-through-sktime"></a>
#
# ## 通过 sktime 使用同一模型
#
# 上文直接调用 Chronos。sktime 也把它封装为 `ChronosForecaster`，与库内其他预测器共用相同的 `fit`/`predict` 接口。实际价值在于，在同一条流程中可以互换 Chronos 与传统预测器，无需另写两套脚本。`11_library_landscape` 会实际使用这一接口。
#
# 这里没有演示该接口，因为它回答的是不同的问题。本篇一次在某天的基金横截面上评分，`ChronosForecaster` 则针对单条序列进行拟合与预测。`11_library_landscape` 正是按后一种方式使用它，并与直接调用相同模型的实现并列，以便比较的是实现成本，而非预测结果。
#
# Chronos 使用的 sktime 封装以 HuggingFace 为后端，在这里可以使用。以 `neuralforecast` 为后端的封装则不可用，因为它依赖 `ray`，而后者没有适用于 Python 3.14 的 wheel 包（[ray-project/ray#56434](https://github.com/ray-project/ray/issues/56434)）。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **先弄清预训练模型被要求预测什么。** 这些模型预测上下文序列，而标签是另一个期限上的远期收益。把预测路径变成排名分数是本篇做出的建模选择，不是模型原生提供的输出。报告零样本结果时，应首先说明这一点。
# 2. **参数量来自已载入的模型对象。** 模型卡上常会取整，实际要看的是内存中的参数数目。Chronos-t5-small 的权重远多于两个在此面板拟合的基准，应将这一点与评分并排阅读。
# 3. **输入固定，目标不同。** 四个模型均读取相同的单变量上下文，因此不能将差距归因于能看到的数据不同。两种已拟合模型直接预测标签；零样本模型预测上下文序列，期限与标签不同，再把路径均值用作排名分数。在讨论架构差异之前，应当先把任务差异交代清楚。
# 4. **预训练本身就是信息泄漏渠道。** 通常的时间切分只约束模型在当前实验中*拟合*时能看到什么，无法说明它*预训练*时见过什么。如果预训练语料包含评估期的数据，再严格的样本切分都无法检测这种对零样本论断的破坏。
# 5. **负迁移是文献中报告的发现。** DELPHYNE 发现，向预训练语料加入金融数据，可能降低通用基准表现，却仍然未能解决金融任务。本篇没有检验这一点；它只是帮助理解为何不必对零样本结果感到意外的背景。
#
# **已知局限。** 一个 ETF 面板、一次时间切分、一种标签期限、一个随机种子、一个单变量上下文特征，只做零样本推理，且采用第一代模型。岭回归拟合是确定性的；LSTM 在 GPU 上训练，即使采用相同的软件和 GPU，重复运行的 IC 也会略有变化。
#
# **下一篇**：`10_uncertainty` 将从比较谁的点预测最好，转向评估模型能否说明自己对预测有多大把握。
