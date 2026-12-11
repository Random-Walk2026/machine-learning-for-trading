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
# <a id="from-a-point-forecast-to-an-interval-mc-dropout-deep-ensembles-conformal"></a>
#
# # 从点预测到区间：MC Dropout、深度集成与共形预测
#
# **Docker 镜像**：`ml4t-gpu`
#
# 本章此前的模型每天为每只基金输出一个数，各种比较也都是给这些数排名。但仓位大小不能仅凭预测决定：两只基金若预期收益相同，但预测的可信程度不同，就不应获得相同的风险敞口。本篇要问，网络能否说明它对自己的判断有多大把握，以及这种说明是否有实际意义。
#
# 整个过程分三步，其中第三步最关键。
#
# **蒙特卡洛 Dropout（MC Dropout）**（Gal 和 Ghahramani，2016）在推理时也开启 dropout。让相同输入多次通过网络，以这些输出的离散程度估计不确定性。它不需要额外的训练成本。
#
# **深度集成**（Lakshminarayanan 等，2017）训练若干网络，各成员仅在初始化和样本顺序上有差别，以成员意见的分歧估计不确定性。每增加一个成员，都要付出一次完整训练的成本。
#
# 两者给出的数都有收益率的量纲，但都不直接具有覆盖概率含义。这一点可以从下方经验覆盖率表中看到。**分割共形校准**才将离散程度转换为能对覆盖率作出声明的区间。它依赖可交换性假设，而本实验没有完全满足该假设。下文会在它具体影响结果的地方解释。
#
# **学习目标**：
#
# - 实现两种方法，准确说明各自的离散程度衡量的*究竟是哪一种量*的波动。
# - 阅读经验覆盖率表，说明区间覆盖不足对基于它确定仓位的规则意味着什么。
# - 应用普通和归一化两种分割共形校准，分清哪一种实际使用了模型的不确定性估计。
# - 说明共形方法需要的可交换性假设，并指出本篇两处违反该假设的设计。
#
# **书中对应内容**：第 13 章第 13.8 节，量化预测不确定性。
#
# **前置条件**：ETF 特征（`case_studies/etfs/`）。

# %%
# 中文说明
# 预测不确定性：实现 MC Dropout 和深度集成，估计预测的可信程度。
"""Prediction Uncertainty - implement MC Dropout and Deep Ensembles for confidence estimation."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import plotly.graph_objects as go
import polars as pl
import torch
import torch.nn as nn
from dl_sequences import create_sequences_multi_asset, load_dl_dataset
from ml4t.diagnostic.metrics import cross_sectional_ic_series
from plotly.subplots import make_subplots
from scipy.stats import norm, spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from utils.reproducibility import set_global_seeds
from utils.style import (  # 导入 COLORS 会启用 ml4t 的 Plotly 模板
    COLORS,
    show_plotly_with_alt,
    style_subplot_titles,
)

# %% tags=["parameters"]
SEED = 42
MAX_SYMBOLS = 0
LOOKBACK = 60
LABEL_HORIZON = 21
HIDDEN_SIZE = 32
DROPOUT = 0.2
MC_SAMPLES = 50
N_ENSEMBLE = 5
EPOCHS = 30
BATCH_SIZE = 128
LR = 0.001

# %%
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# 显示文字：使用的设备：`{DEVICE}`
print(f"Using device: {DEVICE}")

set_global_seeds(SEED)
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# %% [markdown]
# <a id="data-loading"></a>
#
# ## 载入数据
#
# 两种方法使用完全相同的数据，即案例流程中的 ETF 特征和远期收益标签。统一载入一次，可以省去拆成两份笔记本时重复载入的工作。

# %%
mds = load_dl_dataset("etfs", max_symbols=MAX_SYMBOLS)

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
# <a id="sequence-creation-and-temporal-split"></a>
#
# ## 构建序列并按时间划分
#
# 划分之前有两项数据整理工作，都会改变模型实际看到的输入。
#
# 特征值中的 NaN 和无穷大都替换为零。特征已经过标准化，NaN 在这里表示序列边界处缺少观测，所以零对应标准化后的均值。另一种选择是按标的用先前观测值向前填充，这也不会泄漏，因为只读取过去。但它会将陈旧的值当作当下的值，对历史收益特征来说，就把收益未知错误地表示为收益未变。下面打印替换数量，以免大量替换悄然发生。
#
# 再将所有行按日期、股票代码依次排序，形成统一顺序。序列生成器按照 DataFrame 返回标的的顺序合并数据，这个顺序在不同运行间不固定，会改变哪些样本一同进入小批次。即使固定随机种子，下面的数字也都会因此改变。

# %%
X, y, timestamps, symbols = create_sequences_multi_asset(
    df,
    FEATURE_COLS,
    TARGET_COL,
    LOOKBACK,
    timestamp_col=mds.date_col,
    symbol_col=mds.entity_cols[0],
)

n_nan = np.isnan(X).sum() + np.isinf(X).sum()

# 统一按日期、股票代码排序，使小批次的组成不再取决于序列生成器合并资产时的偶然顺序。
sequence_order = np.lexsort((symbols.astype(str), timestamps))
X = np.nan_to_num(X[sequence_order], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
y = np.nan_to_num(y[sequence_order], nan=0.0).astype(np.float32)
timestamps = timestamps[sequence_order]
symbols = symbols[sequence_order]

# 显示文字：序列数：`{X.shape[0]:,}`，形状：`{X.shape}`
print(f"Sequences: {X.shape[0]:,}, shape: {X.shape}")
# 显示文字：替换为 0 的 NaN/无穷值数量：`{n_nan:,}`
print(f"NaN/inf values replaced with 0: {n_nan:,}")

# %% [markdown]
# <a id="splitting-by-date-with-a-gap-for-the-label-horizon"></a>
#
# ### 按日期切分，并为标签期限留出间隔
#
# 在总交易日数的固定比例处设置分区边界，根据样本自身的日期决定所在分区。标签为未来 `LABEL_HORIZON` 个交易日的收益。如果样本日期在边界之前，且距边界不超过这么多个交易日，结果要到下一分区才会确定，因此要剔除。
#
# 这里的间隔比前面几篇更重要。验证集除了决定何时早停，还充当下文共形区间的校准集。共形保证要求校准残差与测试残差可交换，而结果延伸到测试期才确定的验证样本不满足这一要求。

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

X_train, y_train = X[train_mask], y[train_mask]
X_val, y_val = X[val_mask], y[val_mask]
X_test, y_test = X[test_mask], y[test_mask]
test_dates, test_symbols = timestamps[test_mask], symbols[test_mask]

# 显示文字：训练集：`{len(X_train):,}`，验证集：`{len(X_val):,}`，测试集：`{len(X_test):,}`
print(f"Train: {len(X_train):,}, Val: {len(X_val):,}, Test: {len(X_test):,}")
# 显示文字：在每道边界前剔除 `{LABEL_HORIZON}` 个目标日期：验证集始于 `{train_end_date}`，测试集始于 `{val_end_date}`
print(
    f"Purged {LABEL_HORIZON} target dates before each boundary: "
    f"validation starts {train_end_date}, test starts {val_end_date}"
)

# %% [markdown]
# **计算横截面 IC 的辅助函数**：下文所有方法都以预测与远期收益之间的逐日 Spearman 秩相关评分，再对测试窗口内的日期取平均。统一定义可保持比较口径一致。
#
# 若某日模型对每只基金给出的预测完全相同，所有名次并列，没有相关性可算，该日 IC 无定义。库会返回 `NaN`，而 Polars 区分 `NaN` 和 null，仅用 `drop_nulls` 会留下前者，单个这样的值即可使整个均值变成 `NaN`。两种情况都过滤，并同时返回实际用于计算均值的日期数。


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
# <a id="ridge-baseline"></a>
#
# ## 岭回归基准
#
# 两种不确定性方法都需要与点预测基准比较。因此只训练一次岭回归，并在全文中复用。

# %%
X_train_flat = X_train.reshape(len(X_train), -1)
X_val_flat = X_val.reshape(len(X_val), -1)
X_test_flat = X_test.reshape(len(X_test), -1)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_flat)
X_test_scaled = scaler.transform(X_test_flat)

ridge = Ridge(alpha=1.0)
ridge.fit(X_train_scaled, y_train)
y_ridge = ridge.predict(X_test_scaled)

ridge_mse = np.mean((y_ridge - y_test) ** 2)
ridge_result = cross_sectional_ic_mean(y_test, y_ridge, test_dates, test_symbols)
ridge_ic = ridge_result["ic"]

# 显示文字：岭回归基准：MSE 为 `{ridge_mse:.6f}`，IC 为 `{ridge_ic:+.4f}`
print(f"Ridge baseline - MSE: {ridge_mse:.6f}, IC: {ridge_ic:+.4f}")
# 显示文字：在 `{ridge_result['n_total']}` 个测试日期中，有 `{ridge_result['n_defined']}` 个日期的 IC 有定义
print(f"IC defined on {ridge_result['n_defined']} of {ridge_result['n_total']} test dates")

# %% [markdown]
# ---
# <a id="part-a-monte-carlo-dropout"></a>
#
# ## A 部分：蒙特卡洛 Dropout
#
# MC Dropout 将 dropout 视为近似贝叶斯推断。让 dropout **在测试时保持开启**，多次前向传播得到一个预测分布，以该分布的离散程度估计模型不确定性。
#
# Gal 和 Ghahramani（2016）的关键发现是：如果在每个权重层之前应用 dropout，这样的神经网络在数学上等价于对深度高斯过程的一种近似。

# %% [markdown]
# <a id="lstm-with-mc-dropout"></a>
#
# ### 带 MC Dropout 的 LSTM
#
# 本模型在两处使用 dropout：
#
# 1. LSTM 层之间（通过参数 `dropout`）。
# 2. 输出头之前（显式使用 `nn.Dropout`）。
#
# 推理时调用 `model.train()`，使两处 dropout 都保持开启，再前向传播 `MC_SAMPLES` 次，生成预测分布。


# %%
class LSTMWithDropout(nn.Module):
    # 中文说明
    # 推理时保持 dropout 开启的 LSTM，用于蒙特卡洛估计。
    """LSTM with dropout that stays active at inference for MC estimation."""

    def __init__(self, input_size, hidden_size=32, n_layers=2, dropout=0.2):
        super().__init__()
        self.dropout_rate = dropout
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        return self.head(lstm_out[:, -1, :]).squeeze(-1)


# %% [markdown]
# <a id="training"></a>
#
# ### 训练


# %%
def train_lstm(
    model: nn.Module,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_v: np.ndarray,
    y_v: np.ndarray,
    epochs: int,
    lr: float,
    batch_size: int,
) -> float:
    # 中文说明
    # 以小批次随机梯度下降和早停训练 LSTM，返回最佳验证损失。
    """Train LSTM with mini-batch SGD and early stopping. Returns best val loss."""
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    X_tr_t = torch.FloatTensor(X_tr).to(DEVICE)
    y_tr_t = torch.FloatTensor(y_tr).to(DEVICE)
    X_v_t = torch.FloatTensor(X_v).to(DEVICE)
    y_v_t = torch.FloatTensor(y_v).to(DEVICE)

    best_val_loss = float("inf")
    best_state = None
    patience = 5
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        indices = torch.randperm(len(X_tr_t))

        for i in range(0, len(indices), batch_size):
            batch_idx = indices[i : i + batch_size]
            optimizer.zero_grad()
            preds = model(X_tr_t[batch_idx])
            loss = criterion(preds, y_tr_t[batch_idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_preds = torch.cat(
                [model(X_v_t[i : i + batch_size]) for i in range(0, len(X_v_t), batch_size)]
            )
            val_loss = criterion(val_preds, y_v_t).item()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"  Epoch {epoch + 1}/{epochs}: val_loss={val_loss:.6f}")

        if patience_counter >= patience:
            # 显示文字：在第 `{epoch + 1}` 轮早停
            print(f"  Early stopping at epoch {epoch + 1}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    return best_val_loss


# %%
mc_model = LSTMWithDropout(
    input_size=len(FEATURE_COLS),
    hidden_size=HIDDEN_SIZE,
    n_layers=2,
    dropout=DROPOUT,
).to(DEVICE)

n_params = sum(p.numel() for p in mc_model.parameters())
# 显示文字：MC Dropout LSTM 参数量：`{n_params:,}`
print(f"MC Dropout LSTM parameters: {n_params:,}")

mc_val_loss = train_lstm(mc_model, X_train, y_train, X_val, y_val, EPOCHS, LR, BATCH_SIZE)
# 显示文字：最佳验证损失：`{mc_val_loss:.6f}`
print(f"Best validation loss: {mc_val_loss:.6f}")

# %% [markdown]
# <a id="mc-inference"></a>
#
# ### 蒙特卡洛推理
#
# 关键步骤是切换至 `model.train()` 使 dropout 保持开启，再执行 `MC_SAMPLES` 次随机前向传播。每次都会抽取不同的神经元子集，相当于近似从模型权重的后验分布中抽样一次。

# %%
X_test_t = torch.FloatTensor(X_test).to(DEVICE)

mc_model.train()  # 保持 dropout 开启
mc_preds = np.zeros((MC_SAMPLES, len(X_test)))

with torch.no_grad():
    for i in range(MC_SAMPLES):
        batches = [
            mc_model(X_test_t[j : j + BATCH_SIZE]).cpu().numpy()
            for j in range(0, len(X_test_t), BATCH_SIZE)
        ]
        mc_preds[i] = np.concatenate(batches)

mc_mean = mc_preds.mean(axis=0)
mc_std = mc_preds.std(axis=0)

mc_mse = np.mean((mc_mean - y_test) ** 2)
mc_result = cross_sectional_ic_mean(y_test, mc_mean, test_dates, test_symbols)
mc_ic = mc_result["ic"]

# 显示文字：MC Dropout（`{MC_SAMPLES}` 次抽样）：MSE 为 `{mc_mse:.6f}`，IC 为 `{mc_ic:+.4f}`
print(f"MC Dropout ({MC_SAMPLES} samples) - MSE: {mc_mse:.6f}, IC: {mc_ic:+.4f}")
# 显示文字：在 `{mc_result['n_total']}` 个测试日期中，有 `{mc_result['n_defined']}` 个日期的 IC 有定义
print(f"IC defined on {mc_result['n_defined']} of {mc_result['n_total']} test dates")
# 显示文字：平均不确定性（标准差）：`{mc_std.mean():.6f}`
print(f"Mean uncertainty (std): {mc_std.mean():.6f}")
# 显示文字：供比较的岭回归基准 IC：`{ridge_ic:+.4f}`
print(f"Ridge baseline IC for reference: {ridge_ic:+.4f}")

# %% [markdown]
# **解读**：对 `MC_SAMPLES` 次随机前向传播结果取平均，得到上方的 MC Dropout 点估计。两个 LSTM 层使用 `DROPOUT` 的 dropout 比率，各次传播的输出高度相关，因此所得分布的绝对离散程度很小。可比较打印的平均标准差与载入数据时打印的标签标准差。在此面板上，MC 均值与岭回归谁的得分更高可能随运行改变，但 dropout 的离散程度相对于收益尺度很小，这一点较稳定。第二个观察才是下文校准检查的重点。

# %% [markdown]
# <a id="calibration-helper"></a>
#
# ### 校准诊断辅助函数
#
# MC Dropout 与深度集成都需要同一项校准诊断：按不确定性的四分位数给预测分组，检查误差是否跟随不确定性上升。这里将其封装为可复用函数。


# %%
def compute_calibration_table(std: np.ndarray, abs_error: np.ndarray) -> tuple[pl.DataFrame, float]:
    # 中文说明
    # 按四分位组计算不确定性的校准情况，返回（结果表，Spearman 相关系数）。
    """Compute uncertainty calibration by quartile. Returns (table, Spearman correlation)."""
    quartile_bounds = np.percentile(std, [25, 50, 75])
    bins = np.digitize(std, quartile_bounds)
    labels = ["Q1 (low)", "Q2", "Q3", "Q4 (high)"]

    rows = []
    for i in range(4):
        mask = bins == i
        if mask.sum() > 0:
            rows.append(
                {
                    "Quartile": labels[i],
                    "Mean Std": round(float(std[mask].mean()), 6),
                    "Mean |Error|": round(float(abs_error[mask].mean()), 6),
                    "Samples": int(mask.sum()),
                }
            )

    corr, _ = spearmanr(std, abs_error)
    table = pl.DataFrame(rows)
    return table, float(corr)


# %% [markdown]
# <a id="calibration-analysis"></a>
#
# ### 校准分析
#
# 若不确定性校准良好，模型表示“我对这项预测没把握”时，实际误差也应相应较大。这里按不确定性将预测划为四分位组，检查误差是否随之改变。

# %%
mc_abs_error = np.abs(mc_mean - y_test)
mc_cal_table, unc_err_corr_mc = compute_calibration_table(mc_std, mc_abs_error)

# 显示文字：MC Dropout：不确定性与误差的 Spearman 秩相关为 `{unc_err_corr_mc:+.3f}`
print(f"MC Dropout - Uncertainty-Error correlation (Spearman): {unc_err_corr_mc:+.3f}")
mc_cal_table

# %% [markdown]
# **解读**：上方的 Spearman 相关系数是主要校准诊断指标，检验模型预测的标准差能否正确排出绝对误差的高低。四分位表将同一个问题具体化：从低标准差组（Q1）走到高标准差组（Q4）时，平均 |误差| 是否单调上升？dropout 只在两层 LSTM 上启用，标准差的绝对差异很小。若相关接近零，说明这点离散性几乎无法告诉我们哪些预测容易失误。表中从 Q1 到 Q4 的 |误差| 梯度直观地呈现了同一项诊断。

# %% [markdown]
# <a id="mc-dropout-visualization"></a>
#
# ### MC Dropout 可视化

# %%
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=(
        "Uncertainty vs Absolute Error",
        "Confidence Interval (100-sample slice)",
    ),
    horizontal_spacing=0.15,
)

# 散点图：不确定性与误差（抽样以提高可读性）
n_scatter = min(2000, len(mc_std))
idx = np.random.choice(len(mc_std), n_scatter, replace=False)
fig.add_trace(
    go.Scattergl(
        x=mc_std[idx],
        y=mc_abs_error[idx],
        mode="markers",
        marker=dict(size=2, opacity=0.3),
        name="Predictions",
    ),
    row=1,
    col=1,
)
# 显示文字：预测不确定性（标准差）
fig.update_xaxes(title_text="Predicted Uncertainty (std)", row=1, col=1)
# 显示文字：绝对误差
fig.update_yaxes(title_text="Absolute Error", row=1, col=1)

# 时间片段：100 个测试点及其置信带
slice_idx = slice(0, 100)
x_range = np.arange(100)
fig.add_trace(
    go.Scatter(
        x=x_range,
        y=mc_mean[slice_idx],
        mode="lines",
        name="MC Mean",
        line=dict(color=COLORS["blue"]),
    ),
    row=1,
    col=2,
)
fig.add_trace(
    go.Scatter(
        x=np.concatenate([x_range, x_range[::-1]]),
        y=np.concatenate(
            [
                mc_mean[slice_idx] + 2 * mc_std[slice_idx],
                (mc_mean[slice_idx] - 2 * mc_std[slice_idx])[::-1],
            ]
        ),
        fill="toself",
        fillcolor=COLORS["blue_light"],
        line=dict(width=0),
        name="95% CI",
    ),
    row=1,
    col=2,
)
fig.add_trace(
    go.Scatter(
        x=x_range,
        y=y_test[slice_idx],
        mode="markers",
        marker=dict(size=3, color=COLORS["copper"]),
        name="Actual",
    ),
    row=1,
    col=2,
)
# 显示文字：测试样本索引
fig.update_xaxes(title_text="Test Sample Index", row=1, col=2)
# 显示文字：远期收益
fig.update_yaxes(title_text="Forward Return", row=1, col=2)
# 显示文字：MC Dropout：比较预测的离散程度、实际误差和收益尺度
fig.update_layout(
    height=400,
    title_text="MC Dropout: predicted spread against error, and against the return scale",
    showlegend=True,
)
style_subplot_titles(fig)
# 显示文字：两幅图。左图以预测标准差为横轴、绝对预测误差为纵轴，每个测试样本对应一个点。右图展示 100 个连续测试点，折线为 MC Dropout 均值，阴影为周围的 95% 区间，标记为实际远期收益。该区间远窄于实际收益围绕预测的分散范围。
show_plotly_with_alt(
    fig,
    "Two panels. The left scatters absolute prediction error against the predicted "
    "standard deviation, one point per test example. The right plots 100 consecutive "
    "test points: the MC Dropout mean as a line, a shaded 95 percent band around it, "
    "and the actual forward returns as markers. The band is far narrower than the "
    "scatter of actual returns around it.",
)

# %% [markdown]
# ---
# <a id="part-b-deep-ensembles"></a>
#
# ## B 部分：深度集成
#
# 深度集成训练 $M$ 个独立初始化的模型，并用它们之间的分歧估计不确定性。MC Dropout 近似的是单个模型内部的权重不确定性，而集成捕捉的是不同损失极小值所产生的**函数多样性**。

# %% [markdown]
# <a id="ensemble-member-architecture"></a>
#
# ### 集成成员的架构
#
# 每个成员都是比 MC Dropout 版本更简单的 LSTM，只在 LSTM 层内使用 dropout，不在输出头额外添加 dropout。预测的多样性源于随机初始化，而非随机正则化。


# %%
class LSTMRegressor(nn.Module):
    # 中文说明
    # 用于集成成员的标准 LSTM 回归器。
    """Standard LSTM regressor for ensemble members."""

    def __init__(self, input_size, hidden_size=32, n_layers=2, dropout=0.1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        return self.head(lstm_out[:, -1, :]).squeeze(-1)


# %% [markdown]
# <a id="training-ensemble-members"></a>
#
# ### 训练集成成员
#
# 每个成员以不同的随机种子初始化权重。训练过程相同，变化的是训练的起点。


# %%
def train_member(
    seed: int,
    member_id: int,
) -> nn.Module:
    # 中文说明
    # 使用给定随机种子训练一个集成成员。
    """Train a single ensemble member with the given seed."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = LSTMRegressor(
        input_size=len(FEATURE_COLS),
        hidden_size=HIDDEN_SIZE,
        n_layers=2,
        dropout=0.1,
    ).to(DEVICE)

    val_loss = train_lstm(model, X_train, y_train, X_val, y_val, EPOCHS, LR, BATCH_SIZE)
    print(f"  Member {member_id}: val_loss={val_loss:.6f}")
    return model


# %%
# 显示文字：正在训练 `{N_ENSEMBLE}` 个集成成员……
print(f"Training {N_ENSEMBLE} ensemble members...")
ensemble = []
for m in range(N_ENSEMBLE):
    seed = SEED + m * 1000
    member = train_member(seed, m)
    ensemble.append(member)

# 显示文字：已成功训练 `{len(ensemble)}` 个成员
print(f"\nTrained {len(ensemble)} members successfully")

# %% [markdown]
# <a id="ensemble-predictions"></a>
#
# ### 集成预测
#
# 各成员独立产生点预测。成员预测的均值作为最终预测，标准差作为不确定性估计。

# %%
member_preds = np.zeros((N_ENSEMBLE, len(X_test)))

for i, model in enumerate(ensemble):
    model.eval()
    with torch.no_grad():
        batches = [
            model(X_test_t[j : j + BATCH_SIZE]).cpu().numpy()
            for j in range(0, len(X_test_t), BATCH_SIZE)
        ]
        member_preds[i] = np.concatenate(batches)

ens_mean = member_preds.mean(axis=0)
ens_std = member_preds.std(axis=0)

ens_mse = np.mean((ens_mean - y_test) ** 2)
ens_result = cross_sectional_ic_mean(y_test, ens_mean, test_dates, test_symbols)
ens_ic = ens_result["ic"]

# 显示文字：深度集成（`{N_ENSEMBLE}` 个成员）：MSE 为 `{ens_mse:.6f}`，IC 为 `{ens_ic:+.4f}`
print(f"Deep Ensemble ({N_ENSEMBLE} members) - MSE: {ens_mse:.6f}, IC: {ens_ic:+.4f}")
# 显示文字：在 `{ens_result['n_total']}` 个测试日期中，有 `{ens_result['n_defined']}` 个日期的 IC 有定义
print(f"IC defined on {ens_result['n_defined']} of {ens_result['n_total']} test dates")
# 显示文字：平均不确定性（标准差）：`{ens_std.mean():.6f}`
print(f"Mean uncertainty (std): {ens_std.mean():.6f}")

# 报告各成员的 IC 供比较
for i in range(N_ENSEMBLE):
    m_ic = cross_sectional_ic_mean(y_test, member_preds[i], test_dates, test_symbols)["ic"]
    # 显示文字：成员 `{i}` 的 IC：`{m_ic:+.4f}`
    print(f"  Member {i} IC: {m_ic:+.4f}")

# %% [markdown]
# **解读**：成员 IC 说明各成员给基金排名的能力。将集成均值的 IC 与各成员 IC 的范围比较，就能判断平均预测改善了多少；当成员误差能够部分抵消时，平均会有帮助。
#
# 不过，这没有检验不确定性估计。IC 是秩统计量，两个成员的得分完全相同，预测值的实际幅度却可能很不相同。集成的不确定性为 `ens_std`，即对每个样本计算各成员预测之间的标准差，上方打印它的均值，下方用直方图展示其分布。这个量是否含有信息，需要通过不确定性与误差的校准诊断判断，而不能仅看成员 IC 的分散程度。

# %% [markdown]
# <a id="calibration-analysis"></a>
#
# ### 校准分析

# %%
ens_abs_error = np.abs(ens_mean - y_test)
ens_cal_table, unc_err_corr_ens = compute_calibration_table(ens_std, ens_abs_error)

# 显示文字：深度集成：不确定性与误差的 Spearman 秩相关为 `{unc_err_corr_ens:+.3f}`
print(f"Deep Ensemble - Uncertainty-Error correlation (Spearman): {unc_err_corr_ens:+.3f}")
# 显示文字：对照上方的 MC Dropout：`{unc_err_corr_mc:+.3f}`
print(f"  vs MC Dropout above: {unc_err_corr_mc:+.3f}")
ens_cal_table

# %% [markdown]
# **解读**：将上方并排列出的两个相关系数直接比较。预期集成相关系数可能更高的理由是，各成员独立进行优化，可以落在不同的最优区域，而 MC Dropout 只对同一个训练好模型的子网络抽样，变化范围更窄。这种预期是否成立，取决于运行结果。
#
# 但任何一个数都不能保证校准有效。预测离散度与绝对误差间的秩相关，只能表明排序携带多少信息，无法回答给定宽度的区间是否真能按声称的频率覆盖真实结果。后一个问题由覆盖率表衡量，也是下文进行分割共形校准的原因。

# %% [markdown]
# <a id="epistemic-vs-aleatoric-decomposition"></a>
#
# ### 将不确定性分为认知与随机两部分
#
# 深度集成的方法自然引出将总预测不确定性拆分为两项：
#
# $$\underbrace{\text{Var}[\hat{y}]}_{\text{total}} = \underbrace{\text{Var}_{\theta}[\mathbb{E}[y \mid x, \theta]]}_{\text{epistemic}} + \underbrace{\mathbb{E}_{\theta}[\text{Var}[y \mid x, \theta]]}_{\text{aleatoric}}$$
#
# - **认知不确定性**（模型不确定性）：各成员均值之间的方差。可以用更多数据降低；成员之所以存在分歧，是因为从有限数据中学到了不同函数。
# - **随机不确定性**（数据不确定性）：各成员内部方差的平均值。这部分不可约，源自数据生成过程固有的噪声。
#
# 对采用 MSE 损失且没有为每个成员配置方差预测头的回归模型，用集成分歧近似认知不确定性。要估计随机不确定性，则需输出异方差。

# %%
# 认知不确定性：各成员均值之间的方差，是当前可以估计的部分
epistemic = ens_std**2

# 预测的总方差
total_var = member_preds.var(axis=0)

# 显示文字：平均认知方差：`{epistemic.mean():.8f}`
print(f"Mean epistemic variance: {epistemic.mean():.8f}")
# 显示文字：平均总方差：`{total_var.mean():.8f}`
print(f"Mean total variance:     {total_var.mean():.8f}")

# %% [markdown]
# **说明**：如果不使用异方差输出头（每个成员同时预测 $\mu$ 和 $\sigma^2$），这里得到的总方差就等于认知方差。在生产模型中，可为每个成员增加方差预测头，以分离数据生成过程本身不可约的随机噪声。完整的方差分解公式见第 13.8 节。

# %% [markdown]
# <a id="ensemble-member-agreement-visualization"></a>
#
# ### 展示集成成员的一致程度

# %%
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=(
        "Member Predictions (50-sample slice)",
        "Ensemble Uncertainty Distribution",
    ),
    horizontal_spacing=0.15,
)

# 选取一段成员预测
slice_range = np.arange(50)
for i in range(N_ENSEMBLE):
    fig.add_trace(
        go.Scatter(
            x=slice_range,
            y=member_preds[i, :50],
            mode="lines",
            name=f"Member {i}",
            opacity=0.5,
            line=dict(width=1),
        ),
        row=1,
        col=1,
    )

fig.add_trace(
    go.Scatter(
        x=slice_range,
        y=ens_mean[:50],
        mode="lines",
        name="Ensemble Mean",
        line=dict(color=COLORS["slate"], width=2),
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=slice_range,
        y=y_test[:50],
        mode="markers",
        name="Actual",
        marker=dict(size=4, color=COLORS["copper"]),
    ),
    row=1,
    col=1,
)
# 显示文字：测试样本索引
fig.update_xaxes(title_text="Test Sample Index", row=1, col=1)
# 显示文字：远期收益
fig.update_yaxes(title_text="Forward Return", row=1, col=1)

# 不确定性分布
fig.add_trace(
    go.Histogram(
        x=ens_std, nbinsx=40, name="Ensemble Std", marker_color=COLORS["blue"], showlegend=False
    ),
    row=1,
    col=2,
)
# 显示文字：集成预测的标准差
fig.update_xaxes(title_text="Ensemble Std Dev", row=1, col=2)
fig.update_yaxes(title_text="Count", row=1, col=2)
# 显示文字：各集成成员的预测及其分歧的分布
fig.update_layout(
    height=400,
    title_text="Individual ensemble members, and the distribution of their disagreement",
)
style_subplot_titles(fig)
# 显示文字：两幅图。左图在一段测试样本上画出每个集成成员的预测，并叠加集成均值。右图是按样本计算出的成员间标准差的直方图。
show_plotly_with_alt(
    fig,
    "Two panels. The left plots each ensemble member's predictions over a slice of "
    "test points, with the ensemble mean drawn over them. The right is a histogram of "
    "the per-example standard deviation across members.",
)

# %% [markdown]
# ---
# <a id="part-c-mc-dropout-vs-deep-ensembles"></a>
#
# ## C 部分：比较 MC Dropout 与深度集成
#
# 现在在同一测试集上直接比较两种不确定性方法，并同时列出不提供不确定性估计的岭回归基准。

# %%
results = pl.DataFrame(
    {
        "Method": ["Ridge (baseline)", "MC Dropout", "Deep Ensemble"],
        "MSE": [ridge_mse, mc_mse, ens_mse],
        "Spearman IC": [ridge_ic, mc_ic, ens_ic],
        "Mean Uncertainty": [float("nan"), mc_std.mean(), ens_std.mean()],
        "Unc-Error Corr": [float("nan"), unc_err_corr_mc, unc_err_corr_ens],
        "Forward Passes": [1, MC_SAMPLES, N_ENSEMBLE],
    }
)
results

# %% [markdown]
# <a id="side-by-side-calibration"></a>
#
# ### 并排比较校准情况

# %%
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=(
        "MC Dropout: Uncertainty vs Error",
        "Deep Ensemble: Uncertainty vs Error",
    ),
    horizontal_spacing=0.15,
)

n_scatter = min(2000, len(mc_std))
idx = np.random.choice(len(mc_std), n_scatter, replace=False)

fig.add_trace(
    go.Scattergl(
        x=mc_std[idx],
        y=mc_abs_error[idx],
        mode="markers",
        marker=dict(size=2, opacity=0.3, color=COLORS["blue"]),
        name="MC Dropout",
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scattergl(
        x=ens_std[idx],
        y=ens_abs_error[idx],
        mode="markers",
        marker=dict(size=2, opacity=0.3, color=COLORS["amber"]),
        name="Deep Ensemble",
    ),
    row=1,
    col=2,
)

# 显示文字：预测不确定性（标准差）
fig.update_xaxes(title_text="Predicted Uncertainty (std)", row=1, col=1)
fig.update_xaxes(title_text="Predicted Uncertainty (std)", row=1, col=2)
# 显示文字：绝对误差
fig.update_yaxes(title_text="Absolute Error", row=1, col=1)
fig.update_yaxes(title_text="Absolute Error", row=1, col=2)
# 显示文字：两种方法的预测不确定性与绝对误差
fig.update_layout(
    height=400,
    title_text="Predicted uncertainty against absolute error, for both methods",
)
style_subplot_titles(fig)
# 显示文字：两幅坐标尺度相同的散点图，横轴是预测标准差，纵轴是绝对误差。左图为 MC Dropout，右图为深度集成。点云的横向分散程度显示各方法给出的不确定性范围。
show_plotly_with_alt(
    fig,
    "Two scatter panels on matching axes, absolute error against predicted standard "
    "deviation. The left panel is MC Dropout, the right the deep ensemble. The "
    "horizontal spread of each cloud shows how much uncertainty each method reports.",
)

# %% [markdown]
# <a id="coverage-probability"></a>
#
# ### 覆盖概率
#
# 另一项互补的校准指标是：真实值落在预测置信区间内的比例是多少？下面采用高斯假设（$\mu \pm z_\alpha \cdot \sigma$），对两种方法在 `nominal_levels` 上计算经验覆盖率。

# %%
nominal_levels = [0.50, 0.80, 0.95]
coverage_rows = []

for level in nominal_levels:
    z = norm.ppf(0.5 + level / 2)

    # MC Dropout 覆盖率
    mc_lower = mc_mean - z * mc_std
    mc_upper = mc_mean + z * mc_std
    mc_cov = np.mean((y_test >= mc_lower) & (y_test <= mc_upper))

    # 深度集成覆盖率
    ens_lower = ens_mean - z * ens_std
    ens_upper = ens_mean + z * ens_std
    ens_cov = np.mean((y_test >= ens_lower) & (y_test <= ens_upper))

    coverage_rows.append(
        {
            "Nominal": f"{level:.0%}",
            "MC Dropout": f"{mc_cov:.1%}",
            "Deep Ensemble": f"{ens_cov:.1%}",
        }
    )

coverage_df = pl.DataFrame(coverage_rows)
coverage_df

# %% [markdown]
# **解读**：在高斯假设下，两种方法都严重低估了不确定性。dropout 预测的绝对离散度非常小，使 MC Dropout 的区间宽度几乎为零，基本覆盖不到实际收益。集成较好一些，因为成员之间的确有分歧，但在所有名义置信水平上得到的区间仍然太窄。多次运行都出现了同样的现象：**原始 LSTM 不确定性估计必须经过事后校准，才适合用于风险管理**。下一节使用分割共形预测，将这些原始离散度转换为可控制经验覆盖率的区间。

# %% [markdown]
# <a id="split-conformal-calibration"></a>
#
# ### 分割共形校准
#
# 分割共形预测（Vovk 等）能将任意点预测器转换成不依赖分布形式的区间估计器。当验证残差与测试残差具有可交换性时，所得测试区间在有限样本下的边际覆盖率至少为 $1-\alpha$。
#
# 这里在留出的验证集上实现两种版本：
#
# - **普通共形预测**：$q_\alpha = \mathrm{Quantile}_{1-\alpha}\big(|y_{\text{val}} - \hat\mu_{\text{val}}|\big)$，测试区间为 $[\hat\mu_{\text{test}} - q_\alpha,\ \hat\mu_{\text{test}} + q_\alpha]$。所有测试点使用相同的宽度。
# - **归一化（局部自适应）共形预测**：$q_\alpha = \mathrm{Quantile}_{1-\alpha}\big(|y_{\text{val}} - \hat\mu_{\text{val}}| / \hat\sigma_{\text{val}}\big)$，测试区间为 $[\hat\mu_{\text{test}} - q_\alpha\,\hat\sigma_{\text{test}},\ \hat\mu_{\text{test}} + q_\alpha\,\hat\sigma_{\text{test}}]$。宽度按模型自身的不确定性估计缩放，因此如果 $\hat\sigma$ 校准良好，模型对预测有把握的位置就会获得更窄的区间。
#
# 我们需要 MC Dropout 和集成模型在验证集上的预测，因此在验证分区上再次执行推理。
#
# **这里有两个原因，使理论保证不能严格成立。** 二者都涉及可交换性，而可交换性正是分割共形方法的核心假设。
#
# 首先，校准集同时也是早停集。下方用于估计分位数的 `X_val` 分区，也正是 `train_lstm` 决定早停时使用的分区，所以模型已经按使这些残差较小的方向筛选过。这会使 $|y_{\text{val}} - \hat\mu_{\text{val}}|$ 向下偏，区间略显乐观。生产流程会在训练之前单独划出专门的校准集；本篇为了沿用同一套训练、验证、测试划分，复用验证集。
#
# 其次，标签彼此重叠。未来 `LABEL_HORIZON` 个交易日的收益与相邻标签共享部分日期，因此同一分区内的残差高度相依，不能视为可交换抽样。估计每个分位数的有效样本量远低于总行数。此前在边界处剔除样本，可避免校准残差延伸到测试期才确定，却没有消除各分区内部的依赖。
#
# 所以，下方的覆盖率反映的是这些区间在本测试集上实际达到的水平，不能当作未来有限样本的覆盖率保证。

# %%
X_val_t = torch.FloatTensor(X_val).to(DEVICE)

mc_model.train()  # 在蒙特卡洛推理时保持 dropout 开启
mc_preds_val = np.zeros((MC_SAMPLES, len(X_val)))

with torch.no_grad():
    for i in range(MC_SAMPLES):
        batches = [
            mc_model(X_val_t[j : j + BATCH_SIZE]).cpu().numpy()
            for j in range(0, len(X_val_t), BATCH_SIZE)
        ]
        mc_preds_val[i] = np.concatenate(batches)

mc_mean_val = mc_preds_val.mean(axis=0)
mc_std_val = mc_preds_val.std(axis=0)
mc_resid_val = np.abs(mc_mean_val - y_val)

member_preds_val = np.zeros((N_ENSEMBLE, len(X_val)))
for i, model in enumerate(ensemble):
    model.eval()
    with torch.no_grad():
        batches = [
            model(X_val_t[j : j + BATCH_SIZE]).cpu().numpy()
            for j in range(0, len(X_val_t), BATCH_SIZE)
        ]
        member_preds_val[i] = np.concatenate(batches)

ens_mean_val = member_preds_val.mean(axis=0)
ens_std_val = member_preds_val.std(axis=0)
ens_resid_val = np.abs(ens_mean_val - y_val)

# 显示文字：验证残差：MC 的平均 |误差| = `{mc_resid_val.mean():.5f}`，集成的平均 |误差| = `{ens_resid_val.mean():.5f}`
print(
    f"Val residuals - MC: mean |error| = {mc_resid_val.mean():.5f}, "
    f"Ensemble: mean |error| = {ens_resid_val.mean():.5f}"
)


# %% [markdown]
# <a id="calibration-plain-and-normalized-conformal-quantiles"></a>
#
# #### 校准：普通和归一化共形分位数
#
# 在归一化版本中，如果模型在验证集上报告的标准差接近零，`eps` 可避免除以零。


# %%
def conformal_quantile(residuals: np.ndarray, alpha: float) -> float:
    # 中文说明
    # 计算 |y − μ| 的有限样本 (1-α)·(n+1)/n 分位数，作为分割共形区间的半宽。
    """Finite-sample (1-α)·(n+1)/n quantile of |y − μ| - split-conformal width."""
    n = len(residuals)
    k = int(np.ceil((1 - alpha) * (n + 1)))
    k = min(k, n)
    return float(np.sort(residuals)[k - 1])


EPS = 1e-8
nominal_levels_conf = [0.50, 0.80, 0.95]
conf_rows = []

# 将 sigma 同比缩放不会改变归一化共形结果。因此，决定它与普通共形有无区别的，是 sigma 的变化幅度，而非绝对大小。解读区间宽度前，先打印该变化幅度，以及 sigma 的最小值距离 EPS 有多近。
for _name, _sd in [("MC Dropout", mc_std_val), ("Deep Ensemble", ens_std_val)]:
    # 显示文字：`{_name}` 验证集 sigma：均值 `{_sd.mean():.3e}`，变异系数 `{_sd.std() / _sd.mean():.3f}`，最小值 `{_sd.min():.3e}`（EPS 为 `{EPS:.0e}`）
    print(
        f"{_name} validation sigma: mean {_sd.mean():.3e}, "
        f"coefficient of variation {_sd.std() / _sd.mean():.3f}, "
        f"minimum {_sd.min():.3e} (EPS is {EPS:.0e})"
    )

for level in nominal_levels_conf:
    alpha = 1 - level

    # 普通共形预测：区间宽度固定
    q_mc_plain = conformal_quantile(mc_resid_val, alpha)
    q_ens_plain = conformal_quantile(ens_resid_val, alpha)

    mc_cov_plain = np.mean((y_test >= mc_mean - q_mc_plain) & (y_test <= mc_mean + q_mc_plain))
    ens_cov_plain = np.mean((y_test >= ens_mean - q_ens_plain) & (y_test <= ens_mean + q_ens_plain))

    # 归一化共形预测：宽度随预测标准差缩放
    q_mc_norm = conformal_quantile(mc_resid_val / (mc_std_val + EPS), alpha)
    q_ens_norm = conformal_quantile(ens_resid_val / (ens_std_val + EPS), alpha)

    mc_lo = mc_mean - q_mc_norm * mc_std
    mc_hi = mc_mean + q_mc_norm * mc_std
    ens_lo = ens_mean - q_ens_norm * ens_std
    ens_hi = ens_mean + q_ens_norm * ens_std

    mc_cov_norm = np.mean((y_test >= mc_lo) & (y_test <= mc_hi))
    ens_cov_norm = np.mean((y_test >= ens_lo) & (y_test <= ens_hi))

    mc_width_norm = float((mc_hi - mc_lo).mean())
    ens_width_norm = float((ens_hi - ens_lo).mean())

    conf_rows.append(
        {
            "Nominal": f"{level:.0%}",
            "MC plain cov": f"{mc_cov_plain:.1%}",
            "MC plain width": f"{2 * q_mc_plain:.5f}",
            "MC norm cov": f"{mc_cov_norm:.1%}",
            "MC norm width": f"{mc_width_norm:.5f}",
            "Ens plain cov": f"{ens_cov_plain:.1%}",
            "Ens plain width": f"{2 * q_ens_plain:.5f}",
            "Ens norm cov": f"{ens_cov_norm:.1%}",
            "Ens norm width": f"{ens_width_norm:.5f}",
        }
    )

conformal_df = pl.DataFrame(conf_rows)
conformal_df

# %% [markdown]
# **如何读表。** 将经验覆盖率与名义置信水平比较，再在相同水平下比较两种方法。
#
# 普通版本完全不用 $\hat\sigma$。它取留出集绝对残差的一个分位数，给每个测试点相同的半宽。因此，其覆盖率反映的是校准程序的效果，无法验证任何一种不确定性估计方法。归一化版本在求分位数之前，先将每个残差除以模型自身的 $\hat\sigma$，到测试时再乘回来。这才是本篇真正用到 MC Dropout 或集成离散度的地方。
#
# $\hat\sigma$ 小本身不是问题。将每个 $\hat\sigma$ 乘以同一常数，所得分位数会相应除以该常数，计算宽度时又会乘回来，区间保持不变。因此归一化版本具有尺度不变性，报告标准差为 $10^{-5}$ 的方法与报告 $10^{-1}$ 的方法处在同等地位。如果 $\hat\sigma$ 完全恒定，得到的宽度与普通共形相同。
#
# 决定结果的是 $\hat\sigma$ 变化有多大，以及变化是否发生在真正容易出错的地方。先看上方打印的变异系数。若 $\hat\sigma$ 几乎不变，归一化版本的作用就与普通共形差不多。若 $\hat\sigma$ 会变、但与误差无关，区间宽度仍会重新分配：部分测试点变窄，部分变宽，却没有把宽度分配到模型真正容易错的地方。在共形假设下，边际覆盖率仍然成立，因为分位数正是按这一目标选取的。受损的是*各个点层面*的覆盖，这恰恰是基于区间确定仓位时需要依赖的特性。证据要看表中的宽度和覆盖率，而非 $\hat\sigma$ 本身的大小。
#
# 当 $\hat\sigma$ 逼近 `EPS` 时，尺度不变性在下限附近确实会失效。打印出的最小值能说明这里是否涉及这种情况。
#
# 边际覆盖率的保证不依赖分布形式（Vovk 等，2005），但需要假设：校准和测试残差必须可交换。正如校准部分前文所述，本例有两处不符。

# %% [markdown]
# <a id="uncertainty-based-prediction-filtering"></a>
#
# ### 依据不确定性筛选预测
#
# 一个实际问题是，移除最不确定的预测，能否提升预测质量？这里剔除不确定性最高的四分位组，将剩余样本的 IC 与完整测试集比较。

# %%
q75_mc = np.percentile(mc_std, 75)
q75_ens = np.percentile(ens_std, 75)

mc_keep = mc_std <= q75_mc
ens_keep = ens_std <= q75_ens

mc_full_result = cross_sectional_ic_mean(y_test, mc_mean, test_dates, test_symbols)
mc_filtered_result = cross_sectional_ic_mean(
    y_test[mc_keep], mc_mean[mc_keep], test_dates[mc_keep], test_symbols[mc_keep]
)
ens_full_result = cross_sectional_ic_mean(y_test, ens_mean, test_dates, test_symbols)
ens_filtered_result = cross_sectional_ic_mean(
    y_test[ens_keep], ens_mean[ens_keep], test_dates[ens_keep], test_symbols[ens_keep]
)

mc_ic_full, ens_ic_full = mc_full_result["ic"], ens_full_result["ic"]
mc_ic_filtered, ens_ic_filtered = mc_filtered_result["ic"], ens_filtered_result["ic"]
# 显示文字：IC 有定义的日期数：MC 在全样本为 `{mc_full_result['n_defined']}`，筛选后为 `{mc_filtered_result['n_defined']}`；集成在全样本为 `{ens_full_result['n_defined']}`，筛选后为 `{ens_filtered_result['n_defined']}`
print(
    f"Dates the IC is defined on - MC {mc_full_result['n_defined']} full, "
    f"{mc_filtered_result['n_defined']} filtered; ensemble "
    f"{ens_full_result['n_defined']} full, {ens_filtered_result['n_defined']} filtered"
)

filter_rows = [
    {
        "Method": "MC Dropout",
        "IC (full)": f"{mc_ic_full:+.4f}",
        "IC (filtered Q1-Q3)": f"{mc_ic_filtered:+.4f}",
        "Samples removed": f"{(~mc_keep).sum():,}",
    },
    {
        "Method": "Deep Ensemble",
        "IC (full)": f"{ens_ic_full:+.4f}",
        "IC (filtered Q1-Q3)": f"{ens_ic_filtered:+.4f}",
        "Samples removed": f"{(~ens_keep).sum():,}",
    },
]

filter_df = pl.DataFrame(filter_rows)
filter_df

# %% [markdown]
# **解读**：筛选表回答的是一个具体问题：排除不确定性最高的四分之一后，IC 是否改善？对于校准良好的方法，预期会改善；但在这样的信噪比下，多次运行得到的实际变化方向与幅度都会波动。重复运行后仍较稳定的是不确定性—误差相关性所反映的结论：与 MC Dropout 的离散度相比，集成成员间的分歧能更可靠地跟踪误差。这个结果支持第 19 章的仓位调整思路，即使敞口随集成不确定性升高而降低。它依赖的是相关性检验所证实的排序，而非筛选表的结果。

# %% [markdown]
# <a id="where-this-connects"></a>
#
# ### 与其他内容的联系
#
# - **一般框架**见第 11.5 节“量化预测不确定性”。该节既介绍用于分类校准的 Platt 缩放和保序回归，也介绍这里使用的不依赖分布形式的区间构造方法。
# - **共形配置**实际用到了这些区间宽度。`case_studies/utils/allocation.py` 中的 `conformal_weighted` 配置器读取 `case_studies/utils/conformal.py` 为每条预测生成的区间宽度。构造方法与本节相同，但处理的是注册表中保存的预测，按每条预测所属的标的和验证折分层，而非只处理一次数据切分。
# - **根据不确定性估计确定仓位**是第 17 章的主题，该章介绍配置器如何将评分转换为权重。第 19.7 节“避免信息泄漏的自适应风险控制”讨论了时点问题。敞口规则若使用了依赖未来信息才能算出的量，就会造成与特征泄漏相同的问题。
# - **应用于其他架构**：这里的方法同样适用于 LSTM 以外的架构。`01_core_architectures` 和 `04_transformers` 中的架构都可使用 dropout，也可用同样的方式构建集成。`09_foundation_models` 中的基础模型更棘手，因为其校准依赖于无法检查的预训练分布。
# - **保存集成成员**：对每个成员调用 `torch.save(model.state_dict(), path)`，重新加载时使用与之匹配的架构。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **MC Dropout 成本低。** 对一个训练好的模型做 $T$ 次前向传播即可。推理时通过 `model.train()` 保持 dropout 开启，无需额外训练。
#
# 2. **深度集成以 $M$ 次训练换取拟合函数的多样性。** 成员之间只有初始化和数据顺序不同，因此它们的分歧可以衡量数据在多大程度上仍容许不同的拟合结果。这种分歧是否比 dropout 预测的离散度更能跟踪误差，要看上方两幅散点图及图旁打印的相关系数，不能预先断定哪一种更好。
#
# 3. **离散度需要经过校准，才能用来构造有覆盖率依据的区间。** 两种方法给出的数值都与标签同量纲，但都不自带覆盖率保证。经验覆盖率表显示了直接用这些离散度构造区间时，实际覆盖率与名义水平之间的差距。这也是本篇引入共形校准的原因。
#
# 4. **分割共形预测可以将离散度转化为对区间覆盖率的声明，前提是一项假设成立。** 用留出残差做校准，要求它们与测试残差可交换。这里有两个因素破坏了这一前提：校准集也用于早停，而重叠的未来收益标签使各分区内部的残差相依。实测覆盖率反映这些区间实际达到的水平，并不构成理论保证。
#
# 5. **归一化版本才真正用上模型的不确定性估计。** 普通共形预测给每个测试点相同的区间宽度，完全不需要 $\hat\sigma$。只有归一化版本使用模型自身的离散度，因此比较这两个版本，才能判断 MC Dropout 或深度集成是否提供了常数宽度以外的信息。
#
# 6. **区分随机不确定性与认知不确定性，需要不同的输出头。** 要将数据噪声与模型不确定性分开，输出头必须同时预测 $\mu$ 和 $\sigma^2$。这里的两种方法都没有这样的输出，因此下文的分解受点预测头表达能力的限制。
#
# **已知局限。** 这里只考察了一个 ETF 面板、一次按时间顺序的切分、一种标签期限、一个随机种子和一种架构，且校准集兼作早停集。每个覆盖率数值都只是该测试集上的一次测量，不构成覆盖率保证。
#
# **下一篇**：`11_library_landscape` 将这些架构接入预测库提供的接口，使切换模型无需重写实现。
