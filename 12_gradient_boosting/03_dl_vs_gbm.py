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
# <a id="deep-learning-vs-gbms-for-tabular-financial-data"></a>
#
# # 用深度学习还是梯度提升机处理金融表格数据？
#
# **Docker 镜像**：`ml4t-gpu`
#
# **第 12 章 §12.3**：适用于表格数据的深度学习方法
#
# <a id="purpose"></a>
#
# ## 目的
# 在 ETF 案例上比较梯度提升机与现代深度学习方案，逐个滚动向前验证折测量秩 IC 和训练时间，用实证结果支撑 §12.3 的选型框架。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
# 完成后，你将能够：
# - 比较 GBM、MLP、TabM 和 TabPFN 在金融表格数据上的表现。
# - 通过多个滚动向前验证折评估模型，避免只使用一次切分。
# - 理解深度学习何时比 GBM 有实际优势。
# - 在选择模型时权衡 IC 与训练时间。
#
# **前置条件**：需要 `case_studies/etfs/features/` 中的案例特征，以及第 11 章准备好的建模产物。
#
# <a id="models-compared"></a>
#
# ## 比较的模型
# 1. **LightGBM**：生产用 GBM 基准。
# 2. **MLP**：PyTorch 神经网络，作为最简基准。
# 3. **TabM**：带秩一适配器的 MLP 集成（Gorishniy 等，ICLR 2025）。
# 4. **TabPFN**：用于小规模表格数据的基础模型，已安装时才评估。
#
# <a id="cross-references"></a>
#
# ## 交叉参考
# - **§12.3**：选型框架与基准讨论。
# - **相关笔记本**：`02_gbm_comparison` 比较 GBM 库，`04_optuna_tuning` 介绍超参数优化（HPO）。

# %% [markdown]
# <a id="1-setup"></a>
#
# ## 1. 环境设置

# %%
# 中文说明
# 深度学习与 GBM：在金融表格数据上比较梯度提升与现代深度学习方法。
"""Deep Learning vs GBMs, compare gradient boosting against modern deep learning for tabular financial data."""

import os
import time
import warnings
from collections import defaultdict
from typing import Any

# 先加载 lightgbm 和 torch，再加载 scikit-learn 和 ml4t.diagnostic。整个进程使用最先加载的 OpenMP 运行时。如果不按上述顺序加载，符号解析时会优先选用旧版 libcudart。
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import torch
from IPython.display import Markdown, display
from ml4t.diagnostic.metrics import cross_sectional_ic_series
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from utils.modeling import load_modeling_dataset
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_with_alt

# 在数组上拟合且提供 eval_set 时，LightGBM 会记录自动生成的特征名，之后每次用没有特征名的数组预测，sklearn 都会因无法比较而警告。仅过滤这条消息，不屏蔽整个警告类别，训练与预测均不受影响。
warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names",
    category=UserWarning,
    module="sklearn.utils.validation",
)


def cross_sectional_ic_mean(y_true, y_pred, dates, symbols):
    pred_df = pl.DataFrame({"timestamp": dates, "symbol": symbols, "prediction": y_pred})
    ret_df = pl.DataFrame({"timestamp": dates, "symbol": symbols, "forward_return": y_true})
    ic_per_date = cross_sectional_ic_series(
        pred_df,
        ret_df,
        pred_col="prediction",
        ret_col="forward_return",
        date_col="timestamp",
        entity_col="symbol",
    )
    ic_clean = ic_per_date.drop_nans("ic").drop_nulls("ic")
    return float(ic_clean["ic"].mean()) if ic_clean.height else float("nan")


# %% tags=["parameters"]
# 0 = all folds
MAX_FOLDS = 0
TABM_EPOCHS = 200
# 0 = all symbols
MAX_SYMBOLS = 0
SEED = 42


# %%
set_global_seeds(SEED)
# %%
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")
if device.type == "cuda":
    print(f"  GPU: {torch.cuda.get_device_name()}")

# %% [markdown]
# <a id="2-load-etf-features"></a>
#
# ## 2. 加载 ETF 特征

# %%
mds = load_modeling_dataset("etfs", "fwd_ret_21d", max_symbols=MAX_SYMBOLS)
df = mds.dataset.to_pandas()
date_col = mds.date_col
FEATURE_COLS = mds.feature_names

n_folds = len(mds.splits)
if MAX_FOLDS > 0:
    n_folds = min(n_folds, MAX_FOLDS)

# 显示文字：ETF：`{len(df):,}` 行，`{len(FEATURE_COLS)}` 个特征，`{n_folds}` 个滚动向前验证折
print(f"ETFs: {len(df):,} rows, {len(FEATURE_COLS)} features, {n_folds} walk-forward folds")


# %% [markdown]
# <a id="3-model-definitions"></a>
#
# ## 3. 模型定义
#
# <a id="tabm-rank-one-adapter-mlp-ensemble"></a>
#
# ### TabM：带秩一适配器的 MLP 集成
#
# TabM（Gorishniy 等，ICLR 2025）训练 $M$ 个 MLP，成员共享权重矩阵，却有各自的秩一适配器。每个线性层的输入与输出均乘以针对各成员的向量；随后的非线性层因而接收到不同的激活前取值，各成员成为输入的不同函数。损失取 $M$ 个成员各自损失的均值，每个成员必须单独拟合目标，会沿不同方向过拟合；预测时再把各自结果取平均。若改为在最后一个非线性层之后放适配器，或者只对平均输出计算一个损失，实际上仍是单个 MLP：$\mathrm{mean}_i(W_i (a_i \odot h)) = \mathrm{mean}_i(W_i
# \mathrm{diag}(a_i)) h$ 只是对同一骨干网络做一次线性读出。这里直接用 PyTorch 实现这一核心思想。


# %% [markdown]
# <a id="tabm-architecture"></a>
#
# ### TabM 架构


# %%
class BatchEnsembleLinear(torch.nn.Module):
    # 中文说明
    # M 个成员共用一个权重矩阵，但使用方式各异。
    #
    # 成员 i 使用自己的秩一适配向量 r_i 和 s_i 以及成员各自的偏置，计算 s_i * (W @ (r_i * x)) + b_i（BatchEnsemble，Wen 等，2020）。适配器放在该线性层的输入和输出上，位于后续非线性变换之前，因此各成员不会退化为同一个等效模型。
    """One shared weight matrix that M members use differently.

    Member i computes s_i * (W @ (r_i * x)) + b_i from per-member rank-one
    adapters r_i and s_i and a per-member bias (BatchEnsemble, Wen et al. 2020).
    The adapters sit on this layer's input and output, before the nonlinearity
    that follows, which is what keeps the members from collapsing into one
    effective model.
    """

    def __init__(self, n_in, n_out, n_members):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.empty(n_out, n_in))
        torch.nn.init.kaiming_uniform_(self.weight, a=5**0.5)
        bound = 1.0 / n_in**0.5
        self.bias = torch.nn.Parameter(torch.empty(n_members, n_out).uniform_(-bound, bound))
        # 用随机正负号初始化，不用接近零的随机小数；接近零的适配器会让成员几乎不激活，最后各成员重新学到相同的共享函数。
        signs = torch.randint(0, 2, (2, n_members, max(n_in, n_out))).float() * 2 - 1
        self.input_adapter = torch.nn.Parameter(signs[0, :, :n_in].clone())
        self.output_adapter = torch.nn.Parameter(signs[1, :, :n_out].clone())

    def forward(self, x):
        # 中文说明
        # 输入形状 (members, batch, n_in)，输出形状 (members, batch, n_out)。
        """(members, batch, n_in) -> (members, batch, n_out)."""
        adapted = x * self.input_adapter.unsqueeze(1)
        return adapted @ self.weight.T * self.output_adapter.unsqueeze(1) + self.bias.unsqueeze(1)


class TabMModel(torch.nn.Module):
    # 中文说明
    # M 个 MLP 共享权重矩阵，通过各自的秩一适配器区分。
    """M MLPs sharing their weight matrices, differing by rank-one adapters."""

    def __init__(self, n_features, hidden_dim=64, n_members=8):
        super().__init__()
        self.n_members: int = int(n_members)
        self.hidden = torch.nn.ModuleList(
            [
                BatchEnsembleLinear(n_features, hidden_dim, self.n_members),
                BatchEnsembleLinear(hidden_dim, hidden_dim, self.n_members),
            ]
        )
        self.head = BatchEnsembleLinear(hidden_dim, 1, self.n_members)

    def forward_members(self, x):
        # 中文说明
        # 从 (batch, n_features) 到 (members, batch, 1)，损失函数读取这样的输出。
        """(batch, n_features) -> (members, batch, 1). What the loss reads."""
        h = x.unsqueeze(0).expand(self.n_members, -1, -1)
        for layer in self.hidden:
            h = torch.relu(layer(h))
        return self.head(h)

    def forward(self, x):
        return self.forward_members(x).mean(dim=0)  # 集成预测值


# %% [markdown]
# <a id="tabm-training"></a>
#
# ### 训练 TabM


# %%
def train_tabm(X_train, y_train, X_val, y_val, n_features, epochs=200, lr=1e-3, device="cpu"):
    # 中文说明
    # 训练 TabM，逐轮跟踪训练与验证 L1/MAE，并恢复验证集表现最佳的检查点。
    """Train TabM with per-epoch train+val L1/MAE tracking; restore best-val checkpoint."""
    torch.manual_seed(SEED)
    if device == "cuda" or (hasattr(device, "type") and device.type == "cuda"):
        torch.cuda.manual_seed_all(SEED)
    model = TabMModel(n_features).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    X_t = torch.tensor(X_train, dtype=torch.float32).to(device)
    y_t = torch.tensor(y_train, dtype=torch.float32).reshape(-1, 1).to(device)
    Xv_t = torch.tensor(X_val, dtype=torch.float32).to(device)
    yv_t = torch.tensor(y_val, dtype=torch.float32).reshape(-1, 1).to(device)

    history = {"train_loss": [], "val_loss": []}
    best_val_loss = float("inf")
    best_state = None

    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()
        members = model.forward_members(X_t)
        # 取 M 个成员各自损失的均值，不对成员平均输出算单一损失。每个成员都必须自行拟合目标，它们的平均结果才有意义。
        train_loss = torch.nn.functional.l1_loss(
            members, y_t.unsqueeze(0).expand(model.n_members, -1, -1)
        )
        train_loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_pred = model(Xv_t)
            val_loss = torch.nn.functional.l1_loss(val_pred, yv_t)

        history["train_loss"].append(train_loss.item())
        history["val_loss"].append(val_loss.item())

        if val_loss.item() < best_val_loss:
            best_val_loss = val_loss.item()
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    history["best_epoch"] = int(np.argmin(history["val_loss"])) + 1
    history["best_val_loss"] = best_val_loss
    return model, history


# %% [markdown]
# <a id="tabm-inference"></a>
#
# ### TabM 推理


# %%
def predict_tabm(model, X_test, device="cpu"):
    # 中文说明
    # 用 TabM 模型生成预测。
    """Generate predictions from TabM model."""
    model.eval()
    with torch.no_grad():
        X_t = torch.tensor(X_test, dtype=torch.float32).to(device)
        return model(X_t).cpu().numpy().ravel()


# %% [markdown]
# <a id="minimal-mlp-baseline-pytorch-gpu"></a>
#
# ### 最简 MLP 基准（PyTorch，GPU）
#
# 使用宽度为 64、32 的两个 ReLU 层、Adam 优化器和 L1（MAE）损失，构成尽可能简单的 MLP。使用 PyTorch 实现，可与 TabM 在同一 GPU 上运行。这就是正文所说的“最简神经网络基准”：参数比 TabM 少，不使用集成，也无特别的架构设计。其验证和提前停止框架与 TabM 相同。


# %%
class TorchMLPModel(torch.nn.Module):
    # 中文说明
    # 用于表格回归的 64-32 ReLU MLP。
    """64-32 ReLU MLP for tabular regression."""

    def __init__(self, n_features: int):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(n_features, 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 32),
            torch.nn.ReLU(),
            torch.nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x)


def train_torch_mlp(
    X_train, y_train, X_val, y_val, n_features, epochs=200, lr=1e-3, patience=20, device="cpu"
):
    # 中文说明
    # 训练 64-32 MLP，逐轮记录验证表现，验证损失不再改善时提前停止。
    """Train a 64-32 MLP with per-epoch val tracking + early stopping on val plateau."""
    torch.manual_seed(SEED)
    if device == "cuda" or (hasattr(device, "type") and device.type == "cuda"):
        torch.cuda.manual_seed_all(SEED)
    model = TorchMLPModel(n_features).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    X_t = torch.tensor(X_train, dtype=torch.float32).to(device)
    y_t = torch.tensor(y_train, dtype=torch.float32).reshape(-1, 1).to(device)
    Xv_t = torch.tensor(X_val, dtype=torch.float32).to(device)
    yv_t = torch.tensor(y_val, dtype=torch.float32).reshape(-1, 1).to(device)

    history = {"train_loss": [], "val_loss": []}
    best_val_loss = float("inf")
    best_state = None
    epochs_since_best = 0

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        pred = model(X_t)
        train_loss = torch.nn.functional.l1_loss(pred, y_t)
        train_loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_pred = model(Xv_t)
            val_loss = torch.nn.functional.l1_loss(val_pred, yv_t)

        history["train_loss"].append(train_loss.item())
        history["val_loss"].append(val_loss.item())

        if val_loss.item() < best_val_loss:
            best_val_loss = val_loss.item()
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            epochs_since_best = 0
        else:
            epochs_since_best += 1
            if epochs_since_best >= patience:
                break

    model.load_state_dict(best_state)
    history["best_epoch"] = int(np.argmin(history["val_loss"])) + 1
    history["best_val_loss"] = best_val_loss
    history["stopped_at"] = epoch + 1
    return model, history


def predict_torch_mlp(model, X_test, device="cpu"):
    model.eval()
    with torch.no_grad():
        X_t = torch.tensor(X_test, dtype=torch.float32).to(device)
        return model(X_t).cpu().numpy().ravel()


# %% [markdown]
# <a id="4-walk-forward-evaluation"></a>
#
# ## 4. 滚动向前评估
#
# 对每种模型使用全部滚动向前验证折，逐折收集 IC 和训练时间。这样遵循 §12.3 强调的时间验证规则：只在金融数据上做一次切分，比较结果不可靠。
#
# 不预先固定训练轮数或树的数量，而是从每折训练窗口末尾按时间划出 `VAL_FRACTION` 的**验证集**，拟合过程中专门用这段留出数据监控：
#
# * **LightGBM**：使用 `eval_set=[(X_val, y_val)]` 和 `lgb.early_stopping(30)`，报告提前停止所选的迭代轮数（`best_iter`）。
# * **MLP**：最简 64-32 ReLU MLP 在本机可用设备上以 PyTorch 运行，训练循环和 TabM 相同，验证损失停滞时允许等待 `patience=20` 轮。
# * **TabM**：逐轮跟踪训练与验证 L1（MAE）损失，预测时恢复验证表现最佳的检查点，逐折报告 `best_epoch`。
#
# 三个可训练的模型都使用 **L1（MAE）**损失。在代码库的 9 个 GBM 案例基准中，以回归为主要任务的 9 个案例里有 8 个在 MAE 下取得最高 IC（见 `12_case_study_insights` §3a）。原因是金融收益厚尾，平方误差会追逐少数大残差，牺牲 IC 所看重的横截面排序。在同一套时间切分上，用 MSE（`regression_l2`）训练 LightGBM 回归器仍能正常拟合，有数十棵树，预测值也不退化；但测试 IC 更低。在第 0 折，MSE 模型的测试 IC 为负，而 MAE 模型为正。因此本篇所有可训练模型都默认使用 MAE。
# * **TabPFN**：零样本预测，无须训练或验证。
#
# 测试切片一直严格留出，提前停止从不接触它，因此报告的 IC 仍是公正的滚动向前估计。

# %%
# 用于神经网络的预处理流程（填补缺失值并缩放）
preprocess = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())


# %% [markdown]
# <a id="tabpfn-evaluation"></a>
#
# ### 评估 TabPFN


# %% [markdown]
# TabPFN 的权重采用受限访问许可证。首次预测需要免费的 Prior Labs 令牌：在 https://ux.priorlabs.ai 注册并接受许可，然后设置 `TABPFN_TOKEN`（见 `.env.example`）。本模型免费供本篇这类研究与评估使用，不提供商业使用权。若缺少软件包或令牌，笔记本会说明情况并跳过；其余三种模型仍可正常比较。

# %%
try:
    from tabpfn import TabPFNRegressor
    from tabpfn.errors import TabPFNError

    TABPFN_AVAILABLE = True
except ImportError:
    TABPFN_AVAILABLE = False
    # 显示文字：未安装 TabPFN，已跳过。安装命令：uv pip install tabpfn
    print("TabPFN not installed, skipping it. Install with: uv pip install tabpfn")


def _eval_tabpfn(
    X_train_scaled, y_train, X_test_scaled, y_test, dates_test, symbols_test, fold_idx
):
    max_samples = min(1000, len(X_train_scaled))
    start = time.time()
    tabpfn = TabPFNRegressor(n_estimators=4)
    tabpfn.fit(X_train_scaled[:max_samples], y_train[:max_samples])
    tabpfn_ic = cross_sectional_ic_mean(
        y_test, tabpfn.predict(X_test_scaled), dates_test, symbols_test
    )
    return f"TabPFN (n={max_samples})", {"ic": tabpfn_ic, "time": time.time() - start}


# %%
LGB_PARAMS: dict[str, Any] = dict(
    n_estimators=500,
    max_depth=4,
    learning_rate=0.05,
    objective="regression_l1",  # 采用 MAE，9 个 GBM 案例中有 8 个在该损失下取得最高 IC（见 12_case_study_insights §3a）
    random_state=SEED,
    verbose=-1,
)
MLP_EPOCHS = 200  # 训练上限；验证表现停滞时提前停止，耐心值为 20 轮


# %% [markdown]
# <a id="fold-data-preparation"></a>
#
# ### 准备各折数据


# %%
VAL_FRACTION = 0.2  # 按时间取训练集末尾 20% 作为验证集


def _get_fold_data(split, val_frac=VAL_FRACTION):
    # 中文说明
    # 从训练窗口中划出时间最靠前的一段作为验证集，让每个模型在拟合时都能用真正留出的数据监控表现。
    #
    # 译注：本句原文写的是 chronologically-leading，即训练窗口的前段。本节前文及上一条注释说明，实际留作验证集的是按时间排序后训练窗口末尾的 20%。
    """Carve a chronologically-leading val slice off the train window so each
    model has a real held-out set to monitor during fitting."""
    train_mask = (df[date_col] >= split["train_start"]) & (df[date_col] <= split["train_end"])
    test_mask = (df[date_col] >= split["val_start"]) & (df[date_col] <= split["val_end"])

    train_df = df.loc[train_mask].sort_values(date_col)
    n_train = len(train_df)
    n_val = max(int(n_train * val_frac), 1)
    inner_df = train_df.iloc[: n_train - n_val]
    val_df = train_df.iloc[n_train - n_val :]

    X_inner = inner_df[FEATURE_COLS].values
    y_inner = inner_df[mds.label_col].values
    X_val = val_df[FEATURE_COLS].values
    y_val = val_df[mds.label_col].values
    X_test = df.loc[test_mask, FEATURE_COLS].values
    y_test = df.loc[test_mask, mds.label_col].values
    dates_test = df.loc[test_mask, date_col].values
    symbols_test = df.loc[test_mask, mds.entity_cols[0]].values

    inner_valid = np.isfinite(y_inner)
    val_valid = np.isfinite(y_val)
    test_valid = np.isfinite(y_test)
    X_inner, y_inner = X_inner[inner_valid], y_inner[inner_valid]
    X_val, y_val = X_val[val_valid], y_val[val_valid]
    X_test, y_test = X_test[test_valid], y_test[test_valid]
    dates_test, symbols_test = dates_test[test_valid], symbols_test[test_valid]
    return X_inner, y_inner, X_val, y_val, X_test, y_test, dates_test, symbols_test


# %%
fold_inputs = []
for fold_idx in range(n_folds):
    split = mds.splits[fold_idx]
    fold_inputs.append((fold_idx, split, *_get_fold_data(split)))


# %%
fold_results = defaultdict(list)
tabm_histories = []  # 每折一个，用于绘制学习曲线

for (
    fold_idx,
    split,
    X_inner,
    y_inner,
    X_val,
    y_val,
    X_test,
    y_test,
    dates_test,
    symbols_test,
) in fold_inputs:
    # 显示文字：第 `{fold_idx + 1}`/`{n_folds}` 折：训练 `{len(X_inner):,}` 行，验证 `{len(X_val):,}` 行，测试 `{len(X_test):,}` 行（`{split['train_start']}` → `{split['val_end']}`）
    print(
        f"\nFold {fold_idx + 1}/{n_folds}: "
        f"{len(X_inner):,} train / {len(X_val):,} val / {len(X_test):,} test  "
        f"({split['train_start']}→{split['val_end']})"
    )

    X_inner_scaled = preprocess.fit_transform(X_inner)
    X_val_scaled = preprocess.transform(X_val)
    X_test_scaled = preprocess.transform(X_test)

    # LightGBM：显式指定验证集并提前停止
    start = time.time()
    lgb_model = lgb.LGBMRegressor(**LGB_PARAMS)
    lgb_model.fit(
        X_inner,
        y_inner,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
    )
    lgb_ic = cross_sectional_ic_mean(y_test, lgb_model.predict(X_test), dates_test, symbols_test)
    fold_results["LightGBM"].append(
        {
            "ic": lgb_ic,
            "time": time.time() - start,
            "best_iter": int(lgb_model.best_iteration_ or LGB_PARAMS["n_estimators"]),
        }
    )

    # MLP：GPU 上的 torch 实现，沿用 TabM 的验证与提前停止框架
    start = time.time()
    mlp_model, mlp_history = train_torch_mlp(
        X_inner_scaled,
        y_inner,
        X_val_scaled,
        y_val,
        n_features=len(FEATURE_COLS),
        epochs=MLP_EPOCHS,
        device=device,
    )
    mlp_ic = cross_sectional_ic_mean(
        y_test,
        predict_torch_mlp(mlp_model, X_test_scaled, device=device),
        dates_test,
        symbols_test,
    )
    fold_results["MLP (64-32)"].append(
        {"ic": mlp_ic, "time": time.time() - start, "best_epoch": mlp_history["best_epoch"]}
    )

    # TabM：逐轮跟踪验证损失，恢复最佳检查点
    start = time.time()
    tabm, history = train_tabm(
        X_inner_scaled,
        y_inner,
        X_val_scaled,
        y_val,
        n_features=len(FEATURE_COLS),
        epochs=TABM_EPOCHS,
        device=device,
    )
    tabm_ic = cross_sectional_ic_mean(
        y_test, predict_tabm(tabm, X_test_scaled, device=device), dates_test, symbols_test
    )
    fold_results["TabM (8-member)"].append(
        {"ic": tabm_ic, "time": time.time() - start, "best_epoch": history["best_epoch"]}
    )
    tabm_histories.append(history)

    # TabPFN：零样本模式，无须训练或验证
    if TABPFN_AVAILABLE:
        try:
            tabpfn_name, tabpfn_result = _eval_tabpfn(
                X_inner_scaled, y_inner, X_test_scaled, y_test, dates_test, symbols_test, fold_idx
            )
            if tabpfn_name and tabpfn_result:
                fold_results[tabpfn_name].append(tabpfn_result)
        except TabPFNError as exc:
            TABPFN_AVAILABLE = False
            print(
                "\nTabPFN skipped, it needs a free Prior Labs token to download "
                "its model weights:\n"
                "  1. Register at https://ux.priorlabs.ai and accept the license\n"
                "  2. Copy your API key from https://ux.priorlabs.ai/account\n"
                "  3. Set TABPFN_TOKEN in your .env (see .env.example)\n"
                f"  (reason: {type(exc).__name__})\n"
                "The GBM / MLP / TabM comparison below is unaffected."
            )

    for model_name in fold_results:
        r = fold_results[model_name][-1] if fold_results[model_name] else None
        if r and len(fold_results[model_name]) == fold_idx + 1:
            extra = ""
            if "best_iter" in r:
                extra = f"  best_iter={r['best_iter']}"
            elif "best_epoch" in r:
                extra = f"  best_epoch={r['best_epoch']}"
            # 显示文字：`{model_name:<20s}`，IC=`{r['ic']:+.4f}`（`{r['time']:.1f}` 秒）`{extra}`
            print(f"  {model_name:<20s} IC={r['ic']:+.4f}  ({r['time']:.1f}s){extra}")


# %% [markdown]
# <a id="5-results-summary"></a>
#
# ## 5. 结果汇总

# %%
summary_rows = []
for model_name, folds in fold_results.items():
    ics = [f["ic"] for f in folds]
    times = [f["time"] for f in folds]
    row = {
        "model": model_name,
        "mean_ic": round(np.mean(ics), 4),
        "std_ic": round(np.std(ics), 4),
        "mean_time_s": round(np.mean(times), 2),
        "n_folds": len(folds),
    }
    # 对适用的模型报告提前停止信号确定的平均停止点
    if folds and "best_iter" in folds[0]:
        row["mean_best_iter"] = int(np.mean([f["best_iter"] for f in folds]))
    elif folds and "best_epoch" in folds[0]:
        row["mean_best_epoch"] = int(np.mean([f["best_epoch"] for f in folds]))
    summary_rows.append(row)

results_df = pl.DataFrame(summary_rows).sort("mean_ic", descending=True)
results_df

# %% [markdown]
# <a id="6-visualization"></a>
#
# ## 6. 可视化

# %%
models = results_df["model"].to_list()
mean_ics = results_df["mean_ic"].to_list()
std_ics = results_df["std_ic"].to_list()
mean_times = results_df["mean_time_s"].to_list()

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# IC 比较
ax1 = axes[0]
bars1 = ax1.bar(range(len(models)), mean_ics, yerr=std_ics, capsize=4, color=COLORS["blue"])
ax1.set_xticks(range(len(models)))
ax1.set_xticklabels(models, rotation=15, ha="right")
# 显示文字：秩 IC（均值 ± 标准差）
ax1.set_ylabel("Rank IC (mean ± std)")
# 显示文字：各模型的平均秩 IC，误差棒表示一个标准差
ax1.set_title("Mean rank IC by model, one standard deviation shown")
ax1.axhline(0, color="gray", linewidth=0.5)

# 训练时间比较
ax2 = axes[1]
bars2 = ax2.bar(range(len(models)), mean_times, color=COLORS["blue_light"])
ax2.set_xticks(range(len(models)))
ax2.set_xticklabels(models, rotation=15, ha="right")
# 显示文字：训练时间（秒）
ax2.set_ylabel("Training Time (seconds)")
# 显示文字：每折平均训练时间
ax2.set_title("Mean training time per fold")

# 显示文字：两幅柱状图共用模型横轴。左图是各模型跨滚动向前折的平均秩 IC，每个已评估模型一根柱，误差棒向两侧各延伸一个标准差，并标出零线。右图为每折平均训练时间，以秒计。
show_with_alt(
    fig,
    "Two bar panels sharing a model axis. Left: mean rank IC across the walk-forward "
    "folds, one bar per model evaluated, with an error bar one standard deviation either "
    "side and a line at zero. Right: mean training time per fold in seconds.",
)

# %% [markdown]
# <a id="learning-curves-where-the-models-actually-stop"></a>
#
# ### 学习曲线：模型实际上在哪里停止
#
# 上面的 IC 表看不出各模型*何时*收敛。从每折训练窗口末尾留出验证切片，可以观察三方面证据：TabM 各轮训练/验证 L1（MAE）曲线，表明验证损失多快趋平或反弹；LightGBM 每折的 `best_iter`，即提前停止选中的迭代；TabM 每折的 `best_epoch`，即最终用于预测的检查点。对 21 天前瞻收益这种高噪声目标，验证损失往往在几十个训练轮次或几百棵树内就趋平，余下的计划轮数只会浪费计算，甚至进一步过拟合。

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

# 子图 A：叠加各折的 TabM 逐轮训练与验证 L1 损失
ax_lc = axes[0]
for fold_idx, history in enumerate(tabm_histories):
    epochs_axis = np.arange(1, len(history["train_loss"]) + 1)
    # 显示文字：TabM 训练集
    ax_lc.plot(
        epochs_axis,
        history["train_loss"],
        color=COLORS["blue"],
        alpha=0.35,
        linewidth=1,
        label="TabM train" if fold_idx == 0 else None,
    )
    # 显示文字：TabM 验证集
    ax_lc.plot(
        epochs_axis,
        history["val_loss"],
        color=COLORS["amber"],
        alpha=0.7,
        linewidth=1.2,
        label="TabM val" if fold_idx == 0 else None,
    )
    ax_lc.axvline(history["best_epoch"], color=COLORS["amber"], alpha=0.15, linewidth=0.8)

ax_lc.set_xlabel("Epoch")
# 显示文字：L1（MAE）损失
ax_lc.set_ylabel("L1 (MAE) loss")
# 显示文字：TabM 各轮的训练与验证损失，每折各一条线
ax_lc.set_title("TabM train and validation loss by epoch, one line per fold")
ax_lc.legend(fontsize=8, loc="upper right")

# 各模型在每折实际选定的停止轮次。
ax_stop = axes[1]
lgb_best_iters = [r["best_iter"] for r in fold_results["LightGBM"]]
tabm_best_epochs = [r["best_epoch"] for r in fold_results["TabM (8-member)"]]
fold_axis = np.arange(1, n_folds + 1)
# 显示文字：LightGBM 最佳迭代 best_iter（上限 `{LGB_PARAMS['n_estimators']}`）
ax_stop.plot(
    fold_axis,
    lgb_best_iters,
    "o-",
    color=COLORS["blue"],
    label=f"LightGBM best_iter (cap {LGB_PARAMS['n_estimators']})",
)
# 显示文字：TabM 最佳训练轮 best_epoch（上限 `{TABM_EPOCHS}`）
ax_stop.plot(
    fold_axis,
    tabm_best_epochs,
    "s-",
    color=COLORS["amber"],
    label=f"TabM best_epoch (cap {TABM_EPOCHS})",
)
ax_stop.axhline(LGB_PARAMS["n_estimators"], color=COLORS["blue"], linestyle=":", alpha=0.4)
ax_stop.axhline(TABM_EPOCHS, color=COLORS["amber"], linestyle=":", alpha=0.4)
# 显示文字：滚动向前验证折
ax_stop.set_xlabel("Walk-forward fold")
# 显示文字：停止点
ax_stop.set_ylabel("Stopping point")
# 显示文字：各折选择的停止点，与各自上限比较
ax_stop.set_title("Selected stopping point per fold, against each cap")
ax_stop.set_xticks(fold_axis)
ax_stop.legend(fontsize=8, loc="best")

# 显示文字：两幅子图。左图是 TabM 的逐轮 L1 损失，每折各有一条灰色训练线和一条琥珀色验证线，浅色垂线标出选中的训练轮，均在较早阶段。最初几轮不稳定后，训练线下降，而大多数验证线转为上升。右图分别显示各模型在每折的停止点，用点线标出对应模型的轮数上限。
show_with_alt(
    fig,
    "Two panels. Left: TabM's L1 loss against epoch, a grey line per fold for training and "
    "an amber line per fold for validation, with a faint vertical line at each fold's "
    "selected epoch, all of them at low epoch; the training lines descend after an "
    "unsettled first few epochs while most validation lines turn upward. Right: the "
    "stopping point each model reached on each fold, against a dotted "
    "line at that model's cap.",
)

# %% [markdown]
# 模型在相同的验证折上评分，真正可比较的是各折内的配对差，而不是两条误差棒是否重叠。

# %% tags=["results"]
_fold_ic = {
    name: np.array([fold["ic"] for fold in folds]) for name, folds in fold_results.items() if folds
}
_baseline = "LightGBM"
_lines = []
for _name, _ics in _fold_ic.items():
    if _name == _baseline or len(_ics) != len(_fold_ic[_baseline]):
        continue
    _diff = _fold_ic[_baseline] - _ics
    _lines.append(
        f"- {_baseline} minus {_name}, per fold: mean {_diff.mean():+.4f}, "
        f"standard deviation {_diff.std(ddof=1):.4f}, ahead on "
        f"{int((_diff > 0).sum())} of {len(_diff)} folds."
    )
display(Markdown("\n".join(_lines)))

# %% [markdown]
# **如何读图。** 图上的误差棒反映各模型跨折的离散程度，彼此大幅重叠。但这无法判定模型是否有差异，因为三种模型都在相同的折上评估，同一折对一个模型的影响多半也作用于其他模型。应关注每折内的配对差值。
#
# 上面的结果单元列出了配对差的均值、跨折离散程度和符号一致的频率。它描述八个配对差，不是一次统计检验。跨折离散程度并非差值均值的不确定性，也不能直接转成置信区间，因为这些折来自相邻且重叠的训练窗口，并非独立抽样。描述统计能说明的是差异能否维持同一方向，以及它的大小相对于折间波动如何。
#
# 耗时子图则无需做这种检验。LightGBM 各折的训练用时只是 TabM 的一小部分，且每折都远在树数量上限之前就停止。这个差距大到硬件与负载的变化不足以颠倒结论。如果两个模型的准确性差异还在噪声范围内，拟合成本低一个数量级的模型才更能负担频繁重新训练。

# %% [markdown]
# <a id="7-when-to-use-deep-learning"></a>
#
# ## 7. 何时采用深度学习
#
# §12.3 给出了选型框架。本篇为其中“高噪声横截面收益预测”这一情形提供证据。按把握从高到低，本次运行表明：
#
# - **成本差距明显。** LightGBM 每折拟合用时仅为 TabM 的一小部分，每折都远在树数预算用尽前停下。这个差距大到硬件与负载都不足以颠倒结果，也直接决定能以多高频率重新拟合。
# - **只有配对看，准确性差异才有意义。** 结果单元给出各折差值及其符号保持一致的次数，应看这些数值而不是柱高，并将其当作描述而非定论。
# - **最简 MLP 提供下限参照。** 它用于展示在金融表格数据上单靠模型容量能做到什么，并不是为夺冠而设；这是 §12.3 展开讨论的前提。
# - **有受限权重使用权限时，TabPFN 可作为调参前成本可控的一次试探。** 若缺少令牌，笔记本会说明，并照常评估其他三种模型。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **在相同验证折上评分，并在折内作差。** 本篇各模型使用完全相同的滚动向前折，因此主导每个模型误差棒的折间波动大多共有，在配对作差时会抵消。若只比较各自的边际离散程度，很容易把一个噪声很大的比较误读成确定排名。若要进一步为配对差加上置信区间，须处理折在时间上的重叠，本篇没有尝试。
# 2. **对于厚尾目标，损失函数会实质改变结果。** L1 按误差大小线性计价，平方误差则可能让少数极端月份左右拟合。对 21 天收益率，这决定模型主要拟合横截面还是横截面的尾部。
# 3. **让数据选择迭代次数。** 这里两类模型都用训练窗口中按时间留出的切片决定何时停止，停止点子图显示所选轮数比上限低多少。未经实测就固定的训练轮数或树数，只是一个无人验证的超参数。
# 4. **准确性差异未超出噪声时，重新拟合的成本就成了实际选择依据。** 这属于运行上的理由，不是显著性结论，依据在训练耗时图中。
#
# **接下来**：`04_optuna_tuning` 介绍贝叶斯超参数优化。
