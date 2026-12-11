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
# <a id="transformer-architectures-for-time-series"></a>
#
# # 用于时间序列的 Transformer 架构
#
# **Docker 镜像**：`ml4t-gpu`
#
# 在 `03_great_debate` 中，打乱每个输入窗口的日期后，Transformer 的预测几乎不动，而线性模型预测的变化幅度甚至超过了预测值本身的大小。在那个测试集上，该 Transformer 几乎没有使用日期顺序。注意力机制把每个词元与其余词元都作比较，本身没有先后概念，因此*究竟把什么作为词元*决定了注意力能够发现什么。标准设计让一天对应一个词元，于是注意力要寻找的是 60 个几乎可以互换的标量之间的联系。
#
# 这里的两种架构通过改变词元来回应这一问题。**PatchTST** 把连续数天划为一个词元，使每个词元携带一段局部形态，而非单一数字。**iTransformer** 更进一步，将一个特征的整段历史视作一个词元。因此，注意力关联的是不同变量，时间顺序则位于词元内部。两种方法的关键都在于重新选择哪些对象应当相互比较，并不在于扩大 Transformer 的规模。
#
# **学习目标**：
#
# - 构建逐个特征处理的分块 Transformer，解释输入窗口变长时分块如何节省注意力计算。
# - 构建以特征为词元的倒置 Transformer，解释为什么标准设计需要位置编码，而倒置设计不需要。
# - 把两者与同一窗口展平后拟合的岭回归以及恒为零的预测作比较，在有基准参照的前提下判断架构差异。
# - 分别阅读各个头的注意力矩阵，说清楚对于“哪些输入重要”，这些矩阵能说明什么、又有哪些结论无法从中得到。
#
# **书中对应内容**：第 13 章第 13.5 节，现代 Transformer 变体。PatchTST 见 Nie 等（2023）；iTransformer 见 Liu 等（2024）。
#
# **前置条件**：`03_great_debate`；来自 `case_studies/etfs/` 的 ETF 特征。

# %%
# 中文说明
# 在 ETF 收益预测上比较 PatchTST 与 iTransformer。
"""Compare PatchTST and iTransformer on ETF returns."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import plotly.graph_objects as go
import polars as pl
import torch
import torch.nn as nn
from dl_sequences import (
    create_sequences_multi_asset,
    load_dl_dataset,
)
from ml4t.diagnostic.metrics import cross_sectional_ic_series
from plotly.subplots import make_subplots
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from case_studies.config.patchtst.patchtst import PatchTST
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
SEED = 42
LOOKBACK = 60
PATCH_SIZE = 6
D_MODEL = 32
N_HEADS = 2
N_LAYERS = 2
DROPOUT = 0.1
EPOCHS = 30
BATCH_SIZE = 128
LR = 0.0005
LABEL_HORIZON = 21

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
# 这是本章第一篇读取 ETF **案例研究**而非原始价格的笔记本，使用一个含动量特征和远期收益标签的面板。面板由 `case_studies/etfs/` 的流程生成，第 11、12 章对同一目标拟合表格模型时也使用它。因此可以参照那些结果来理解这里的比较。
#
# 八个特征均为历史收益，回看期从一周到一年。它们本身就是值得让 Transformer 相互联系的输入，这也是倒置设计在这里有意义的前提：词元必须代表一个值得比较的对象，例如“这只基金过去 252 天的动量”。标签为未来 21 天的收益，因此是在日频数据上预测月度收益。

# %%
mds = load_dl_dataset("etfs")

FEATURE_COLS = [
    "ret_5d",
    "ret_10d",
    "ret_21d",
    "ret_42d",
    "ret_63d",
    "ret_126d",
    "ret_189d",
    "ret_252d",
]
TARGET_COL = mds.label_col

missing_features = sorted(set(FEATURE_COLS) - set(mds.feature_names))
if missing_features:
    raise ValueError(f"Missing required ETF momentum features: {missing_features}")

df = mds.dataset.drop_nulls(subset=FEATURE_COLS + [TARGET_COL])
# 显示文字：特征：`{FEATURE_COLS}`
print(f"Features: {FEATURE_COLS}")
# 显示文字：目标：`{TARGET_COL}`
print(f"Target: {TARGET_COL}")
# 显示文字：dropna 后的行数：`{len(df):,}`
print(f"Rows after dropna: {len(df):,}")

# %% [markdown]
# <a id="what-is-in-the-panel"></a>
#
# ### 面板中有哪些数据
#
# 每只基金在每个日期占一行，建模前应先了解面板的两个维度：历史可追溯多久，以及任一给定日期有多少只基金报价。基金会陆续成立，因此后一个数字随时间变化。它在此处很重要，因为排名指标按各日期当时存在的基金计算。只有六只基金的一天与有九十只基金的一天在求平均时权重相同，但只用六只标的算出的秩相关噪声大得多。
#
# 表中列出每个输入特征的期限（交易日数）、覆盖情况，以及标签分布的离散程度。各期限在同一输入窗口中从一周跨到一年，因此在特征维度上做注意力时，才有不同尺度可供关联。

# %%
horizon_days = {c: int(c.removeprefix("ret_").removesuffix("d")) for c in FEATURE_COLS}
profile = pl.DataFrame(
    {
        "Feature": FEATURE_COLS,
        "Trailing horizon (days)": [horizon_days[c] for c in FEATURE_COLS],
        "Standard deviation": [round(float(df[c].std()), 4) for c in FEATURE_COLS],
    }
)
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
profile

# %% [markdown]
# <a id="sequence-creation"></a>
#
# ## 创建序列
#
# 两种模型都接收标准的 `(batch, lookback, n_features)` 张量。PatchTST 在模型内部完成分块，包括步幅形成的重叠、各通道独立的嵌入及 RevIN，因此不需要预先分块的输入。iTransformer 将同一张量转置，把每个特征当成一个词元。

# %%
X_reg, y_reg, timestamps, symbols = create_sequences_multi_asset(
    df,
    FEATURE_COLS,
    TARGET_COL,
    LOOKBACK,
    timestamp_col=mds.date_col,
    symbol_col=mds.entity_cols[0],
)
sequence_order = np.lexsort((symbols.astype(str), timestamps))
X_reg = np.nan_to_num(X_reg[sequence_order], nan=0.0, posinf=0.0, neginf=0.0)
y_reg = np.nan_to_num(y_reg[sequence_order], nan=0.0)
timestamps = timestamps[sequence_order]
symbols = symbols[sequence_order]
print(f"Sequences: {X_reg.shape}")

# %% [markdown]
# 按**日期**划分数据，在交易日总数的固定比例处设置边界，每个样本按其日期归入相应分区。标签是未来 21 天的收益，因此，边界前最后 `LABEL_HORIZON` 个交易日的样本都要用到下一分区的数据才能确定标签，这些样本会被剔除。输入窗口则可以、也应当跨过边界向过去回溯，因为模型在决策时可以使用全部历史数据。

# %%
unique_dates = np.sort(np.unique(timestamps))
train_boundary_idx = int(len(unique_dates) * 0.6)
val_boundary_idx = int(len(unique_dates) * 0.8)
train_end_date = unique_dates[train_boundary_idx]
val_end_date = unique_dates[val_boundary_idx]
train_label_cutoff = unique_dates[train_boundary_idx - LABEL_HORIZON]
val_label_cutoff = unique_dates[val_boundary_idx - LABEL_HORIZON]

train_mask = timestamps < train_label_cutoff
val_mask = (timestamps >= train_end_date) & (timestamps < val_label_cutoff)
test_mask = timestamps >= val_end_date

X_train, y_train = X_reg[train_mask], y_reg[train_mask]
X_val, y_val = X_reg[val_mask], y_reg[val_mask]
X_test, y_test = X_reg[test_mask], y_reg[test_mask]
test_dates, test_symbols = timestamps[test_mask], symbols[test_mask]

# 显示文字：训练集：`{len(y_train):,}`，验证集：`{len(y_val):,}`，测试集：`{len(y_test):,}`
print(f"Train: {len(y_train):,}, Val: {len(y_val):,}, Test: {len(y_test):,}")
# 显示文字：在每道边界前剔除 `{LABEL_HORIZON}` 个目标日期：验证集始于 `{train_end_date}`，测试集始于 `{val_end_date}`
print(
    f"Purged {LABEL_HORIZON} target dates before each boundary: "
    f"validation starts {train_end_date}, test starts {val_end_date}"
)


# %% [markdown]
# <a id="scoring-the-information-coefficient"></a>
#
# ### 评分：信息系数
#
# 所有模型采用相同的评分方法。每天按预测值给基金排名，然后按实际收益排名，计算两组排名之间的 Spearman 秩相关系数，最后在日期间取平均。这衡量的是排序是否有用，而横截面策略据以行动的就是排序。另一个问题是预测收益水平与实际收益有多接近，这由平方误差衡量。一个模型在两项指标上的表现可能迥异，所以下文都予以报告。
#
# 辅助函数接受一维数组，使 Transformer 与岭回归基准完全沿用同一套评分流程。
#
# 如果模型对同一天的所有基金给出相同预测，该日 IC 就没有定义：预测排名全部并列，无法计算相关系数。库对此返回 `NaN`，Polars 又将 `NaN` 与 null 视作不同值。因此仅用 `drop_nulls` 会留下前者，一个这样的值就可能导致整个均值为 `NaN`。这里把两者都过滤掉，并在下表报告每个均值实际覆盖多少日期，这样经常预测并列的模型就不会藏在仅用幸存日期算出的平均值背后。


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
# 标签是未来 21 天的收益，因此，边界前最后 21 个交易日的样本，其收益都要到下一分区才能确定。上方打印的就是这次剔除的结果。这样可以避免用验证集所要预测的那些日期的数据来确定训练标签。输入窗口则可以、也应当跨过边界向过去回溯，因为模型在决策时可以使用全部历史数据。
#
# 单次按时间切分是教学上的简化。第 6 章介绍了估计部署表现所需的扩展窗口前推验证流程。

# %% [markdown]
# ## PatchTST
#
# 必须保留原论文中 PatchTST 的三项结构特性，否则就会失去它区别于通用词元 Transformer 的设计：
#
# 1. **各通道独立分块。** 把每个特征通道当作独立的单变量序列，用同一套 Transformer 权重进行处理。编码器内部不混合通道，这是核心的正则化约束。
# 2. **分块重叠。** 步幅小于块长度（通常为 `stride = patch_len / 2`），相邻块共享部分时间步，从而让局部时间上下文跨过块边界。
# 3. **RevIN（可逆实例归一化）。** 在进入主干前，用每个样本各通道自身的均值和标准差归一化，经过预测头后再还原尺度，以减轻分布漂移对模型的影响。
#
# 我们直接使用论文作者的参考实现（`case_studies.config.patchtst.PatchTST`），连接轻量的标量回归头。这与案例研究的流程一致，因此本篇及第 13.9 节的结果使用的是同一个模型。


# %% [markdown]
# ## iTransformer
#
# 另一种回答“什么应当作为词元”的方式，是把一整个**特征**视为词元，而不把单日或连续数天的一块作为词元。八种期限的动量，各自成为一个词元，承载自己完整的 `LOOKBACK` 天历史。注意力关联的因此是不同期限，而非不同时刻。
#
# 这个选择有两个后果。第一，不需要位置编码，因为特征并无天然次序。时间顺序保留在词元内部，由将整段历史映射为向量的投影处理。第二，注意力现在只有八个词元而非六十个，所需矩阵小得多，也更好解释，因为每一行、每一列都对应读者能够识别的特征。


# %%
class iTransformer(nn.Module):
    # 中文说明
    # 配有标量回归适配层的教学规模 iTransformer。
    """Teaching-scale iTransformer with a scalar regression adapter."""

    def __init__(self, lookback, n_features, d_model, n_heads, n_layers, dropout):
        super().__init__()
        self.n_features = n_features
        # 每个特征的完整历史对应一个变量词元。论文刻意省略位置嵌入：时间顺序体现在这层投影的神经元中，而非词元排列中。
        self.input_proj = nn.Linear(lookback, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.token_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))
        self.feature_head = nn.Linear(n_features, 1)

    def forward(self, x):
        # x 的形状：（批大小，回看期长度，特征数 n_features）
        means = x.mean(dim=1, keepdim=True).detach()
        variances = x.var(dim=1, keepdim=True, unbiased=False)
        x = (x - means) / torch.sqrt(variances + 1e-5)
        x = x.permute(0, 2, 1)  # (batch, n_features, lookback)，依次表示批大小、特征数、回看窗口长度。
        x = self.input_proj(x)  # (batch, n_features, d_model)，依次表示批大小、特征数、模型表示维度。
        x = self.encoder(x)
        per_feature = self.token_head(x).squeeze(-1)
        return self.feature_head(per_feature).squeeze(-1)


# %% [markdown]
# <a id="training"></a>
#
# ## 训练
#
# 在验证集上分批执行前向传播，尤其可避免全通道 PatchTST 一次性处理整个验证张量时显存耗尽。测试时也复用同一辅助函数。


# %%
def _chunked_forward(model, X_t, batch_size):
    # 中文说明
    # 在 `X_t` 上分批运行 `model` 并拼接输出。
    """Run `model` over `X_t` in batches and concatenate outputs."""
    out = []
    for i in range(0, len(X_t), batch_size):
        out.append(model(X_t[i : i + batch_size]))
    return torch.cat(out, dim=0)


# %% [markdown]
# <a id="training-loop"></a>
#
# ### 训练循环
#
# 采用 AdamW、余弦学习率调度和梯度裁剪。按验证损失早停，容忍五个轮次不改善。返回前恢复验证损失最低时的权重。训练结束后释放 GPU 显存，避免下一模型的新分配与已不需要的张量累积占用空间。


# %%
def train_model(model, X_tr, y_tr, X_v, y_v, epochs, batch_size, lr):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.MSELoss()
    X_tr_t = torch.FloatTensor(X_tr).to(DEVICE)
    y_tr_t = torch.FloatTensor(y_tr).to(DEVICE)
    X_v_t = torch.FloatTensor(X_v).to(DEVICE)
    y_v_t = torch.FloatTensor(y_v).to(DEVICE)
    best_val, best_state, patience_counter = float("inf"), None, 0
    history = {"train_loss": [], "val_loss": []}
    for epoch in range(epochs):
        model.train()
        indices = torch.randperm(len(X_tr_t))
        epoch_loss, n_seen = 0.0, 0
        for i in range(0, len(indices), batch_size):
            idx = indices[i : i + batch_size]
            loss = criterion(model(X_tr_t[idx]), y_tr_t[idx])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item() * len(idx)
            n_seen += len(idx)
        scheduler.step()
        model.eval()
        with torch.no_grad():
            val_loss = criterion(_chunked_forward(model, X_v_t, batch_size), y_v_t).item()
        avg_train = epoch_loss / n_seen
        history["train_loss"].append(avg_train)
        history["val_loss"].append(val_loss)
        if val_loss < best_val:
            best_val, patience_counter = val_loss, 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
        if (epoch + 1) % 10 == 0:
            # 显示文字：轮次 `{epoch + 1}`：训练损失=`{avg_train:.6f}`，验证损失=`{val_loss:.6f}`
            print(f"  Epoch {epoch + 1}: train={avg_train:.6f}, val={val_loss:.6f}")
        if patience_counter >= 5:
            break
    if best_state:
        model.load_state_dict(best_state)
    del X_tr_t, y_tr_t, X_v_t, y_v_t
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return model, history


# %% [markdown]
# <a id="train-patchtst"></a>
#
# ## 训练 PatchTST

# %%
set_global_seeds(SEED)
patchtst = PatchTST(
    n_features=len(FEATURE_COLS),
    lookback=LOOKBACK,
    patch_size=PATCH_SIZE,
    d_model=D_MODEL,
    n_heads=N_HEADS,
    n_layers=N_LAYERS,
    dropout=DROPOUT,
    revin=True,
).to(DEVICE)
n_params = sum(p.numel() for p in patchtst.parameters())
# 显示文字：PatchTST：回看期=`{LOOKBACK}`，块大小 patch_size=`{PATCH_SIZE}`，步幅=`{PATCH_SIZE // 2}`
print(f"PatchTST: lookback={LOOKBACK}, patch_size={PATCH_SIZE}, stride={PATCH_SIZE // 2}")
print(f"Parameters: {n_params:,}")

patchtst, hist_patch = train_model(patchtst, X_train, y_train, X_val, y_val, EPOCHS, BATCH_SIZE, LR)

# %% [markdown]
# <a id="train-itransformer"></a>
#
# ## 训练 iTransformer

# %%
# 显示文字：iTransformer：`{len(FEATURE_COLS)}` 个特征词元，回看期=`{LOOKBACK}`
print(f"\niTransformer: {len(FEATURE_COLS)} feature tokens, lookback={LOOKBACK}")

set_global_seeds(SEED)
itrans = iTransformer(LOOKBACK, len(FEATURE_COLS), D_MODEL, N_HEADS, N_LAYERS, DROPOUT).to(DEVICE)
n_params_i = sum(p.numel() for p in itrans.parameters())
print(f"Parameters: {n_params_i:,}")

itrans, hist_itrans = train_model(itrans, X_train, y_train, X_val, y_val, EPOCHS, BATCH_SIZE, LR)

# %% [markdown]
# <a id="training-convergence"></a>
#
# ### 训练收敛情况
#
# 比较验证损失曲线，可以看出两种架构从相同数据中学习的速度。PatchTST 以分块替代整段回看窗口中的单个时间步，缩短了序列，可能影响收敛速度。

# %%
fig = go.Figure()
for name, hist in [("PatchTST", hist_patch), ("iTransformer", hist_itrans)]:
    fig.add_trace(
        go.Scatter(
            y=hist["val_loss"], mode="lines", name=f"{name} ({len(hist['val_loss'])} epochs)"
        )
    )

# 显示文字：各轮次的验证误差，曲线长度由早停决定
# 显示文字：验证窗口上的均方误差
fig.update_layout(
    title="Validation error per epoch, with early stopping deciding the length",
    xaxis_title="Epoch",
    yaxis_title="Mean squared error on the validation windows",
)
# 显示文字：两条曲线分别对应两种架构，展示验证均方误差随训练轮次的变化。各曲线止于该模型触发早停的轮次，因此长度不同，图例标出了各自的轮次数。
show_plotly_with_alt(
    fig,
    "Two lines, one per architecture, plotting validation mean squared error against "
    "training epoch. Each line ends where early stopping halted that architecture, so "
    "the lines are of different lengths and the legend names each one's epoch count.",
)

# %% [markdown]
# <a id="evaluation"></a>
#
# ## 评估
#
# 将两种 Transformer 变体与岭回归基准进行比较。岭回归先把回看窗口展平成一个特征向量。

# %%
# Transformer 预测
patchtst.eval()
itrans.eval()


def _predict_chunked(model, X, batch_size=BATCH_SIZE):
    # 中文说明
    # `_chunked_forward` 的 NumPy 数组版本，用于测试阶段的评估器。
    """NumPy-array variant of `_chunked_forward` for the test-time evaluator."""
    model.eval()
    X_t = torch.FloatTensor(X).to(DEVICE)
    with torch.no_grad():
        pred = _chunked_forward(model, X_t, batch_size).cpu().numpy()
    del X_t
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return pred


pred_patch = _predict_chunked(patchtst, X_test)
pred_itrans = _predict_chunked(itrans, X_test)

# %% [markdown]
# 岭回归基准将每个窗口展平为一个长向量，再拟合一个带惩罚项的线性映射。岭回归通过按系数大小施加惩罚来把它们向零收缩，所以对各输入的量纲敏感。因此先做标准化：标准化器仅在训练输入上拟合，然后直接应用于留出的数据，从而不让任何测试统计量进入变换。

# %%
X_flat_train = X_train.reshape(len(X_train), -1)
X_flat_test = X_test.reshape(len(X_test), -1)
ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
ridge.fit(X_flat_train, y_train)
pred_ridge = ridge.predict(X_flat_test)

# %%
# 计算指标。
results = {}
for name, pred in [("PatchTST", pred_patch), ("iTransformer", pred_itrans), ("Ridge", pred_ridge)]:
    mse = np.mean((pred - y_test) ** 2)
    ic = cross_sectional_ic_mean(y_test, pred, test_dates, test_symbols)
    results[name] = {"mse": mse, **ic}

zero_mse = float(np.mean(y_test**2))
for result in results.values():
    result["mse_ratio"] = result["mse"] / zero_mse

summary_df = pl.DataFrame(
    [
        {
            "Model": name,
            "Mean daily rank IC": round(r["ic"], 4),
            "Dates IC defined on": f"{r['n_defined']} of {r['n_total']}",
            "Test MSE": round(float(r["mse"]), 6),
            "MSE / zero forecast": round(float(r["mse_ratio"]), 3),
        }
        for name, r in results.items()
    ]
)
summary_df

# %% [markdown]
# **解读**：横截面 IC 衡量模型能否在每个决策日期给 ETF 排好次序；MSE 衡量其预测收益水平是否校准。因此两个面板可能给出不同判断。这里采用的单次时间切分虽已剔除跨界目标，但其用途是演示架构。正式比较见第 13.9 节的前推验证。

# %%
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=("Cross-sectional rank skill", "Squared error versus zero return"),
)
bar_palette = {
    "PatchTST": COLORS["blue"],
    "iTransformer": COLORS["amber"],
    "Ridge": COLORS["slate"],
}
for name, r in results.items():
    fig.add_trace(
        go.Bar(
            x=[name],
            y=[r["ic"]],
            name=name,
            marker_color=bar_palette.get(name, COLORS["blue"]),
            text=[f"{r['ic']:.3f}"],
            textposition="outside",
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=[name],
            y=[r["mse_ratio"]],
            marker_color=bar_palette.get(name, COLORS["blue"]),
            text=[f"{r['mse_ratio']:.2f}x"],
            textposition="outside",
            showlegend=False,
        ),
        row=1,
        col=2,
    )

# 显示文字：分别评估排序能力与收益水平的校准
fig.update_layout(
    title="Ranking skill and calibration are scored separately",
)
# 显示文字：每日 Spearman 秩 IC 的均值
fig.update_yaxes(title_text="Mean daily Spearman IC", row=1, col=1)
# 显示文字：相对于零值预测的测试 MSE
fig.update_yaxes(title_text="Test MSE relative to zero forecast", row=1, col=2)
fig.add_hline(y=0, line_color=COLORS["neutral"], row=1, col=1)
fig.add_hline(
    y=1,
    line_dash="dot",
    line_color=COLORS["neutral"],
    annotation_text="zero forecast",
    annotation_position="bottom right",
    row=1,
    col=2,
)
# 显示文字：两幅柱形图都列出 PatchTST、iTransformer 和岭回归基准。左图展示各自每日横截面秩相关的平均值，以零线为参照；右图展示各模型测试均方误差为零值预测均方误差的多少倍，点线标出一倍的位置。
show_plotly_with_alt(
    fig,
    "Two bar charts over PatchTST, iTransformer and the ridge baseline. The left gives "
    "each one's mean daily cross-sectional rank correlation with a line at zero; the "
    "right gives its test mean squared error as a multiple of the zero forecast's, "
    "with a dotted line at one.",
)

# %% [markdown]
# 两幅图分别回答两个问题，结论可能不同。在每一天把基金的收益顺序排对，与把收益水平预测准确，是不同的能力。将预测值向零收缩，就可能改善其中一项，而丝毫无助于另一项。
#
# 尤其应看岭回归这个参照。它接收相同窗口，展平成一个长向量，再拟合带有惩罚项的线性映射，其中没有注意力、没有分块也没有词元。两种 Transformer 的特殊设计若带来什么改变，应体现在相对岭回归的差异上，仅仅彼此有所不同无法说明这一点。右图的零值预测对误差指标起着同样的基准作用。

# %% [markdown]
# <a id="what-the-itransformers-attention-looks-like"></a>
#
# ### iTransformer 的注意力是什么样的？
#
# 由于一个词元代表一整个特征，注意力矩阵的两轴都对应特征。第 $i$ 行、第 $j$ 列表示模型在生成特征 $i$ 的输出时，赋予特征 $j$ 多大权重。每一行都经过 softmax，总和为一。因此，合适的参照是 $1/N$，即对各列毫无偏好时每列获得的权重。下方热力图以百分点为单位，绘出实际权重与这一均匀参照的差值。
#
# **每个注意力头单独绘制一个矩阵。** 具有 `N_HEADS` 个头的层分别计算同样数目的注意力模式，再将各头的输出拼接。PyTorch 的 `need_weights=True` *默认*返回各头的均值。但均值并不是任何一个头实际做的事。两个头若分别关注互补的两半特征，平均后就会比各自的分布更平坦，即使没有一个头均匀分配权重，平均矩阵看起来也可能接近均匀。这里用 `average_attn_weights=False` 分别返回各头的矩阵，再据此绘图。

# %% [markdown]
# 使用编码器实际看到的输入：先做实例归一化，再转置使特征成为词元，最后进行投影。这些层将 `norm_first` 设置为 False，因此 `self_attn` 接收的正是尚未再次归一化的投影，本单元传入的也是同一形式。

# %%
itrans.eval()
sample_idx = np.linspace(0, len(X_test) - 1, num=min(512, len(X_test)), dtype=int)
X_sample = torch.FloatTensor(X_test[sample_idx]).to(DEVICE)
with torch.no_grad():
    means = X_sample.mean(dim=1, keepdim=True)
    variances = X_sample.var(dim=1, keepdim=True, unbiased=False)
    x_normalized = (X_sample - means) / torch.sqrt(variances + 1e-5)
    x_proj = itrans.input_proj(x_normalized.permute(0, 2, 1))
    first_layer = itrans.encoder.layers[0]
    _, attn = first_layer.self_attn(
        x_proj, x_proj, x_proj, need_weights=True, average_attn_weights=False
    )
# （批大小，头数，特征数，特征数）→ 仅沿抽样窗口求平均。
per_head_attn = attn.mean(dim=0).cpu().numpy()
uniform_attention = 1 / len(FEATURE_COLS)
head_deviation_pp = 100 * (per_head_attn - uniform_attention)
span = float(np.max(np.abs(head_deviation_pp)))
# 显示文字：`{head_deviation_pp.shape[0]}` 个注意力头，`{len(FEATURE_COLS)}` 个特征词元；均匀权重为 `{100 * uniform_attention:.1f}`%
print(
    f"{head_deviation_pp.shape[0]} heads, {len(FEATURE_COLS)} feature tokens; "
    f"uniform weight is {100 * uniform_attention:.1f}%"
)

# %%
fig = make_subplots(
    rows=1,
    cols=head_deviation_pp.shape[0],
    subplot_titles=[f"Head {h + 1}" for h in range(head_deviation_pp.shape[0])],
    shared_yaxes=True,
)
for h in range(head_deviation_pp.shape[0]):
    fig.add_trace(
        go.Heatmap(
            z=head_deviation_pp[h],
            x=FEATURE_COLS,
            y=FEATURE_COLS,
            zmid=0,
            zmin=-span,
            zmax=span,
            colorscale=[
                [0, COLORS["negative"]],
                [0.5, COLORS["silver"]],
                [1, COLORS["positive"]],
            ],
            showscale=h == head_deviation_pp.shape[0] - 1,
            colorbar_title="Deviation<br>from uniform<br>(pp)",
            hovertemplate=(
                "Query: %{y}<br>Key: %{x}<br>Deviation from uniform: %{z:.2f} pp<extra></extra>"
            ),
        ),
        row=1,
        col=h + 1,
    )
# 显示文字：各注意力头在不同动量期限上的权重相对均匀权重的偏离
fig.update_layout(
    title="Each head's attention over the momentum horizons, against uniform",
    height=460,
)
# 显示文字：键特征
fig.update_xaxes(title_text="Key feature")
# 显示文字：查询特征
fig.update_yaxes(title_text="Query feature", row=1, col=1)
# 显示文字：iTransformer 第一层编码器的每个注意力头对应一张热力图，各图共用同一色阶。横纵轴都代表动量期限。每个格子显示相应查询—键特征对的注意力权重偏离均匀权重多少个百分点。
show_plotly_with_alt(
    fig,
    "One heatmap per attention head of the iTransformer's first encoder layer, on a "
    "shared colour scale. Each cell is how far that query-key feature pair's attention "
    "weight sits from the uniform weight, in percentage points, with the momentum "
    "horizons on both axes.",
)

# %% [markdown]
# 分开阅读各头并比较图案，解读时应限于观察到的图案。将权重集中于不同特征对的头具有不同的关注模式，而接近均匀的头把权重较平均地分给各词元。这些都是对这些窗口上所得矩阵的观察，不能直接推出每个头对最终输出贡献了多少。
#
# 看到两张矩阵相似，就可能认为其中一个头多余，但这个结论并不成立。各头的权重都会乘上**各自**学得的值投影。两个头即使有相同的注意力模式，也可能向输出写入互补内容。要证实某个头贡献很小，应当移除它，再测量预测如何改变。本文没有进行这一检验。
#
# 还有三项限制。这里画的是两个编码层中的**第一层**，不能代表整个模型如何看待各特征。其次，矩阵对抽取的留出窗口取了平均，因此若某个头在不同市场条件下行为不同，图中看到的也是其平均行为。最后，注意力权重并不代表特征重要性。某个特征即使很少受到注意，也可能通过绕开注意力块的残差路径主导输出。因此这些矩阵描述的是内部某一步计算，不能作为特征重要性排名，更不能据以推断因果。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **词元的定义决定注意力能做什么。** 自注意力建立词元之间的联系，除了词元本身携带的信息，它无法自行识别顺序。标准设计以一天为一个词元，交给它的是 60 个可互换的标量。分块把局部形态置入词元；倒置则将一整个变量的历史放进词元。两种架构的关键都是这个选择。
# 2. **分块带来的注意力成本下降与块大小呈平方关系。** 注意力的计算成本随词元数按 $O(L^2)$ 增长。对长度为 $L$ 的窗口，每 `PATCH_SIZE` 天组成一个词元，成本便成为 $O((L/P)^2)$。这让长窗口变得可承受，也是需要控制计算成本时，应先考虑分块再考虑缩短窗口的原因。
# 3. **倒置设计不需要位置编码，这是词元定义的必然结果。** 它的词元代表没有天然次序的特征。时间顺序位于词元内部，交给投影处理。要理解一种架构如何处理位置，应先问它把什么作为词元。
# 4. **逐头读注意力矩阵，并把它视为对计算过程的描述。** PyTorch 默认对各头取平均，而均值并不代表任何一个头。即使单看各头，注意力权重也不是特征重要性，因为残差路径绕过了注意力块。矩阵只说明内部一次计算做了什么。
# 5. **分别评估排序与校准，两者都要与非 Transformer 的基准对照。** 在同一展平窗口上运行的岭回归，能帮助判断复杂架构是否带来了额外收益。只让两种 Transformer 彼此比较回答不了这个问题。
#
# **已知局限。** 此处只用一个 ETF 面板、一次时间切分、一种标签期限和一个随机种子。全程采用教学规模的维度，两种模型都可以在几分钟内训练完毕，均小于原论文的规模。因此不能从本篇对这些架构的一般表现排名。`12_case_study_insights` 才是在多个案例上采用前推验证比较这些模型族的地方。图中提取的是两个编码层中第一层的注意力，并对抽取的留出窗口做了平均。
#
# **下一篇**：`05_tcn` 完全放弃注意力，改用膨胀因果卷积获得较长的感受野。
