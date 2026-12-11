# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: tags,-all
#     formats: py:percent,ipynb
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
# <a id="deepm-regime-robust-deep-portfolio-management"></a>
#
# # DeePM：对市场状态变化稳健的深度组合管理
#
# **Docker 镜像**：`ml4t-gpu`
#
# 本篇实现 Wood、Roberts 和 Zohren（2026）提出的 DeePM 框架，端到端训练力求在不同市场状态中保持稳健的组合策略。主要创新是 SoftMin 目标：除整体平均表现外，它还对任意滚动窗口内的差表现施加惩罚。
#
# **学习目标**：
# - 构建包含 FiLM 条件调节、变量选择和 LSTM 主干的 DeePM 策略
# - 根据资产类别分组构建宏观图先验
# - 实现基于 SoftMin 的稳健夏普目标
# - 使用向前验证与提前停止进行训练
# - 将完整 DeePM 与去除 SoftMin 的消融版本，以及等权和波动率倒数两种非深度学习基准比较
# - 比较市场危机与平静状态下的表现
#
# **书中对应内容**：第 17 章第 17.8 节“用深度学习构建投资组合”
#
# **先修内容**：`11_dl_portfolio_allocation`（可微分夏普比率的概念）

# %% [markdown]
# <a id="1-setup"></a>
#
# ## 1. 准备工作

# %%
# 中文说明
# DeePM：按时间顺序评估对市场状态变化稳健的组合管理策略。
"""DeePM: regime-robust portfolio management with chronological evaluation."""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import torch
from deepm.configs import FeatureConfig, ModelConfig, TrainingConfig
from deepm.dataset import DeepmWindowDataset, build_static_metadata
from deepm.features import build_feature_panel
from deepm.graph import adjacency_to_attn_mask, build_macro_adjacency
from deepm.inference import infer_risk_weights_rolling
from deepm.model import DeepmPolicy
from deepm.train import train_model
from matplotlib.colors import ListedColormap
from matplotlib.ticker import PercentFormatter
from ml4t.diagnostic.evaluation.portfolio_analysis import annual_volatility, max_drawdown
from ml4t.diagnostic.metrics import sharpe_ratio
from torch.utils.data import DataLoader

from data import load_etfs
from utils.paths import get_output_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_with_alt

# %% tags=["parameters"]
# 生产配置默认值；在持续集成测试中由 Papermill 覆盖
MAX_SYMBOLS = 0
MAX_ITERS = 500
SEQ_LEN = 84
D_MODEL = 64
SEED = 42
DEVICE = "auto"
TRADING_DAYS = 252  # 每年的交易日数，下方全部年化统计均依此换算

# %% [markdown]
# <a id="determinism"></a>
#
# ### 确保确定性
#
# 相同代码两次运行要得到相同权重，须固定所有随机来源。`set_global_seeds` 覆盖 Python、NumPy 和 Torch；下方 cuDNN 选项及 cuBLAS 工作区变量约束 GPU 内核。否则内核会根据运行计时选择算法，不同次运行结果可能变化。

# %%
if DEVICE == "auto":
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")

set_global_seeds(SEED)
torch.use_deterministic_algorithms(True, warn_only=True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

# %% [markdown]
# <a id="2-etf-universe-with-asset-class-groups"></a>
#
# ## 2. 带资产类别分组的 ETF 资产池
#
# DeePM 使用**宏观图先验**：允许同一类别内的资产相互关注，并限制跨类别的注意力。这样直接将经济结构写入模型，无需模型从数据中自行发现分组。

# %%
US_EQUITY = ["SPY", "QQQ", "IWM", "VTV", "VUG", "MDY"]
INTL_EQUITY = ["EFA", "EEM", "VEA", "VWO"]
FIXED_INCOME = ["AGG", "TLT", "LQD", "HYG", "TIP", "SHY", "IEF"]
ALTERNATIVES = ["GLD", "SLV", "VNQ", "DBC"]
SECTORS = ["XLF", "XLE", "XLK", "XLV", "XLI", "XLU", "XLP", "XLY"]

# %%
# 带分组标签的资产池
ASSET_GROUPS = {}
ASSET_GROUPS.update({symbol: "us_equity" for symbol in US_EQUITY})
ASSET_GROUPS.update({symbol: "intl_equity" for symbol in INTL_EQUITY})
ASSET_GROUPS.update({symbol: "fixed_income" for symbol in FIXED_INCOME})
ASSET_GROUPS.update({symbol: "alternatives" for symbol in ALTERNATIVES})
ASSET_GROUPS.update({symbol: "sectors" for symbol in SECTORS})

UNIVERSE = list(ASSET_GROUPS.keys())
if MAX_SYMBOLS > 0:
    UNIVERSE = UNIVERSE[:MAX_SYMBOLS]
    ASSET_GROUPS = {k: v for k, v in ASSET_GROUPS.items() if k in UNIVERSE}

N_ASSETS = len(UNIVERSE)
N_GROUPS = len(set(ASSET_GROUPS.values()))
# 显示文字：资产池：`{N_ASSETS}` 只 ETF，分属 `{N_GROUPS}` 个资产类别组
print(f"Universe: {N_ASSETS} ETFs across {N_GROUPS} asset-class groups")

# %% [markdown]
# <a id="3-load-prices-and-build-feature-panel"></a>
#
# ## 3. 读取价格并构建特征面板
#
# DeePM 的特征全部由日收盘价计算：
# - 按波动率归一化的多期限收益
# - 二次归一化的多尺度 MACD 信号
# - 对数价格的 z 分数
# - 用滚动中位数和中位数绝对偏差（MAD）进行稳健截断

# %%
# 载入 ETF（读写接口用 Polars，下游处理用 pandas）
etf_data = load_etfs()
etf_filtered = etf_data.filter(pl.col("symbol").is_in(UNIVERSE))

prices = (
    etf_filtered.select(["timestamp", "symbol", "close"])
    .pivot(on="symbol", index="timestamp", values="close")
    .sort("timestamp")
    .to_pandas()
    .set_index("timestamp")
)
prices = prices[[c for c in UNIVERSE if c in prices.columns]]
prices.index = pd.to_datetime(prices.index)

# 每个日期至少需有 80% 的资产有数据
coverage_threshold = max(1, int(prices.shape[1] * 0.8))
prices = prices.dropna(thresh=coverage_threshold)
N_ASSETS = prices.shape[1]
UNIVERSE = list(prices.columns)
ASSET_GROUPS = {k: v for k, v in ASSET_GROUPS.items() if k in UNIVERSE}

# 显示文字：价格面板：`{prices.shape[0]}` 个日期 × `{prices.shape[1]}` 只资产
print(f"Price panel: {prices.shape[0]} dates × {prices.shape[1]} assets")

# %%
feat_cfg = FeatureConfig(
    vol_span=63,
    ret_horizons=(1, 21, 63, 252),
    macd_pairs=((8, 24), (16, 48), (32, 96)),
    zscore_windows=(21, 252),
    clip_window=252,
    include_existence=True,
)

panel = build_feature_panel(prices, feat_cfg)
# 显示文字：特征面板：T=`{len(panel.dates)}`，N=`{len(panel.assets)}`，F=`{len(panel.feature_names)}`
print(f"Feature panel: T={len(panel.dates)}, N={len(panel.assets)}, F={len(panel.feature_names)}")
# 显示文字：特征：`{panel.feature_names}`
print(f"Features: {panel.feature_names}")

# %% [markdown]
# <a id="4-macro-graph-prior"></a>
#
# ## 4. 宏观图先验
#
# 每个资产类别组内部的所有资产两两连接，构成完全子图。另为以下具备经济依据的关系添加跨组边：
# - 美国股票 ↔ 行业板块（行业板块是美国股票的子集）
# - 固定收益 ↔ 另类资产（避险资金转移联系）

# %%
cross_edges = [
    ("us_equity", "sectors"),
    ("fixed_income", "alternatives"),
]

macro_graph = build_macro_adjacency(
    assets=panel.assets,
    asset_to_group=ASSET_GROUPS,
    cross_group_edges=cross_edges,
)

attn_mask = adjacency_to_attn_mask(macro_graph.adjacency)
attn_mask_tensor = torch.from_numpy(attn_mask)

# 显示文字：图：`{N_ASSETS ** 2}` 条可能的边中保留 `{macro_graph.adjacency.sum()}` 条
print(f"Graph: {macro_graph.adjacency.sum()} edges (of {N_ASSETS**2} possible)")
print(f"Groups: {sorted(set(macro_graph.groups))}")

# %%
# 绘制邻接矩阵
fig, ax = plt.subplots(figsize=(8, 7))
graph_density = float(macro_graph.adjacency.mean())
im = ax.imshow(
    macro_graph.adjacency.astype(float),
    cmap=ListedColormap([COLORS["silver_muted"], COLORS["blue"]]),
    aspect="equal",
)
ax.set_xticks(range(N_ASSETS))
ax.set_xticklabels(panel.assets, rotation=90, fontsize=7)
ax.set_yticks(range(N_ASSETS))
ax.set_yticklabels(panel.assets, fontsize=7)
# 显示文字：宏观先验保留全部可能注意力连接中的 `{graph_density:.0%}`。
print(f"The macro prior keeps {graph_density:.0%} of the possible attention links.")
# 显示文字：逐项资产查看宏观先验允许的注意力连接
ax.set_title("Attention links the macro prior permits, asset by asset")
# 显示文字：宏观注意力先验的二元矩阵，两轴均为资产。允许注意力连接的格子着色，不允许的留白。沿资产类别分组可见成块的填色区域。
show_with_alt(
    fig,
    "Binary matrix of the macro attention prior, assets on both axes, filled where an attention link is permitted and blank where the prior blocks it, with filled blocks along the asset-class groupings.",
)

# %% [markdown]
# <a id="5-trainvalidationtest-split-and-datasets"></a>
#
# ## 5. 切分训练、验证和测试集并构建数据集

# %%
dates = panel.dates
n_dates = len(dates)

train_end_date = dates[int(n_dates * 0.6)]
val_end_date = dates[int(n_dates * 0.8)]

# 显示文字：训练：`{train_end_date:%Y-%m-%d}` 之前
print(f"Train: before {train_end_date:%Y-%m-%d}")
# 显示文字：验证：从 `{train_end_date:%Y-%m-%d}` 到 `{val_end_date:%Y-%m-%d}` 之前
print(f"Val:   {train_end_date:%Y-%m-%d} to before {val_end_date:%Y-%m-%d}")
# 显示文字：测试：`{val_end_date:%Y-%m-%d}` 至 `{dates[-1]:%Y-%m-%d}`
print(f"Test:  {val_end_date:%Y-%m-%d} to {dates[-1]:%Y-%m-%d}")

# %%
train_ds = DeepmWindowDataset(panel, seq_len=SEQ_LEN, end_date=train_end_date)
val_ds = DeepmWindowDataset(
    panel, seq_len=SEQ_LEN, start_date=train_end_date, end_date=val_end_date
)
test_ds = DeepmWindowDataset(panel, seq_len=SEQ_LEN, start_date=val_end_date)

assert train_ds.start_indices[-1] + SEQ_LEN <= val_ds.start_indices[0]
assert val_ds.start_indices[-1] + SEQ_LEN <= test_ds.start_indices[0]

train_endpoints = train_ds.start_indices + SEQ_LEN - 1
val_endpoints = val_ds.start_indices + SEQ_LEN - 1
test_endpoints = test_ds.start_indices + SEQ_LEN - 1
assert dates[train_endpoints].max() < train_end_date
assert dates[val_endpoints].min() >= train_end_date
assert dates[val_endpoints].max() < val_end_date
assert dates[test_endpoints].min() >= val_end_date
assert dates[test_endpoints].max() < dates[-1]

# 显示文字：训练窗口数：`{len(train_ds)}`，验证：`{len(val_ds)}`，测试：`{len(test_ds)}`
print(f"Train windows: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")
# 显示文字：验证集去重后的决策终点数：`{len(val_endpoints)}`（`{dates[val_endpoints[0]]:%Y-%m-%d}` 至 `{dates[val_endpoints[-1]]:%Y-%m-%d}`）
print(
    f"Unique validation endpoints: {len(val_endpoints)} "
    f"({dates[val_endpoints[0]]:%Y-%m-%d} to {dates[val_endpoints[-1]]:%Y-%m-%d})"
)

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, drop_last=True)
val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)
test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)

# %% [markdown]
# <a id="6-static-metadata"></a>
#
# ## 6. 静态元数据
#
# 上下文编码器使用的逐资产元数据包括资产编号、分组编号和交易成本估计。

# %%
# 各资产类别的粗略成本估计（单边基点）
COST_BPS = {a: 5.0 for a in UNIVERSE}  # 流动性较好的 ETF：约 5 个基点
for a in ["SLV", "DBC", "EEM", "VWO", "HYG", "EMB"]:
    if a in COST_BPS:
        COST_BPS[a] = 10.0  # 流动性较弱的资产：约 10 个基点

static_meta = build_static_metadata(
    panel.assets,
    asset_to_group=ASSET_GROUPS,
    asset_to_cost_bps=COST_BPS,
)

# 显示文字：资产编号：`{static_meta.asset_ids.shape}`
print(f"Asset IDs: {static_meta.asset_ids.shape}")
# 显示文字：分组编号：`{static_meta.group_ids.shape}`
print(f"Group IDs: {static_meta.group_ids.shape}")
# 显示文字：成本：`{static_meta.costs.shape}`
print(f"Costs: {static_meta.costs.shape}")

# %% [markdown]
# <a id="7-model-configuration"></a>
#
# ## 7. 模型配置
#
# 教学示例使用较小规模的模型（`d_model=64`，论文使用 128）。架构仍包含全部 DeePM 组件：FiLM 条件调节、V-VSN 变量选择、LSTM 主干、带定向延迟的横截面注意力，以及宏观图注意力。

# %%
model_cfg = ModelConfig(
    d_model=D_MODEL,
    n_heads=4,
    dropout=0.3,
    lstm_layers=1,
    temporal_mha_layers=1,
    cross_attention_heads=4,
    cross_attention_lag=1,
    macro_gnn_heads=4,
    asset_embedding_dim=16,
    group_embedding_dim=8,
    use_group_embedding=True,
    use_cost_in_context=True,
    vvsn_hidden_dim=64,
    adapter_hidden_mult=2,
)

model = DeepmPolicy(
    n_assets=N_ASSETS,
    n_features=len(panel.feature_names),
    n_groups=N_GROUPS,
    adjacency_mask=attn_mask_tensor,
    cfg=model_cfg,
)
model.to(DEVICE)

# 保存初始权重。第 9 节的消融模型在本模型训练完毕后才构造，此时随机数流已向前推进。如果直接新建模型，两者会从不同权重起步，比较就同时改变了两件事。
initial_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

n_params = sum(p.numel() for p in model.parameters())
# 显示文字：DeePM 参数：`{n_params:,}`
print(f"DeePM parameters: {n_params:,}")

# %% [markdown]
# <a id="8-training-with-softmin-robust-objective"></a>
#
# ## 8. 用 SoftMin 稳健目标训练
#
# 核心损失在最大化汇总夏普比率的同时，使用 SoftMin 惩罚滚动窗口中最差的夏普表现：
#
# $$\mathcal{L}(\theta) = -\text{SR}_{\text{pool}} - \lambda \cdot \text{SoftMin}_\tau(\{SR_b\})$$
#
# 模型据此学习跨状态稳健性，不必显式识别或标注市场状态。


# %%
train_cfg = TrainingConfig(
    seq_len=SEQ_LEN,
    burn_in=21,
    batch_size=32,
    learning_rate=1e-4,
    weight_decay=1e-4,
    max_grad_norm=1.0,
    gamma_cost=0.5,
    softmin_tau=0.2,
    softmin_lambda=0.1,
    max_iters=MAX_ITERS,
    eval_every=25,
    metric_ema_alpha=0.45,
    metric_min_delta=0.001,
    early_stopping_patience=50,
    early_stopping_burn_in_iters=50,
    device=DEVICE,
)

# 显示文字：最多训练 `{MAX_ITERS}` 次迭代……
print(f"Training for up to {MAX_ITERS} iterations...")
# 显示文字：SoftMin 温度 tau=`{train_cfg.softmin_tau}` 控制对最弱滚动窗口的聚焦程度；温度越小，惩罚越集中在少数窗口上。
print(
    f"SoftMin temperature tau={train_cfg.softmin_tau} sets how sharply the penalty focuses on "
    "the weakest rolling window; a smaller value concentrates it on fewer windows."
)
# 显示文字：SoftMin 权重 lambda=`{train_cfg.softmin_lambda}` 决定该项相对于同一目标中要最大化的汇总夏普比率有多大权重。
print(
    f"SoftMin weight lambda={train_cfg.softmin_lambda} sets how much that penalty counts "
    "against the pooled Sharpe ratio the loss also maximizes."
)
# 显示文字：换手权重 gamma_cost=`{train_cfg.gamma_cost}` 缩放损失中因调整持仓、按资产分别计收的成本。
print(
    f"Turnover weight gamma_cost={train_cfg.gamma_cost} scales the per-asset cost schedule "
    "the loss charges for changing weights."
)

# %%
best_state, history = train_model(
    model,
    train_loader=train_loader,
    val_loader=val_loader,
    static_meta=static_meta,
    cfg=train_cfg,
)

history_steps = list(history.steps)
history_train_objective = list(history.train_objective)
history_train_sharpe = list(history.train_sharpe_pool)
history_val_sharpe = list(history.val_sharpe_pool)

# 显示文字：训练完成：`{len(history_steps)}` 个评估点
print(f"Training complete: {len(history_steps)} evaluation points")
if not best_state:
    raise RuntimeError("Training kept no checkpoint; every evaluation produced a NaN objective.")
valid_sharpes = [s for s in history_val_sharpe if not np.isnan(s)]
if valid_sharpes:
    # 显示文字：最佳验证夏普比率：`{max(valid_sharpes):.3f}`
    print(f"Best validation Sharpe: {max(valid_sharpes):.3f}")

# %% [markdown]
# <a id="training-diagnostics"></a>
#
# ### 训练诊断

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

ax = axes[0]
# 显示文字：训练目标
ax.plot(
    history_steps,
    history_train_objective,
    label="Train objective",
    color=COLORS["blue"],
    alpha=0.8,
)
ax.set_xlabel("Iteration")
# 显示文字：目标值（越高越好）
ax.set_ylabel("Objective (higher = better)")
# 显示文字：各次迭代的训练目标
ax.set_title("Training objective by iteration")
ax.legend()

ax = axes[1]
# 显示文字：训练夏普比率
ax.plot(
    history_steps,
    history_train_sharpe,
    label="Train Sharpe",
    color=COLORS["blue"],
    alpha=0.8,
)
# 显示文字：验证夏普比率
ax.plot(
    history_steps,
    history_val_sharpe,
    label="Validation Sharpe",
    color=COLORS["amber"],
    alpha=0.8,
)
ax.axhline(0, color=COLORS["neutral"], linestyle="--", linewidth=0.5)
ax.set_xlabel("Iteration")
# 显示文字：汇总夏普比率
ax.set_ylabel("Pooled Sharpe")
# 显示文字：各次迭代的训练与验证汇总夏普比率
ax.set_title("Training and validation pooled Sharpe by iteration")
ax.legend()

# 显示文字：两幅图均以训练迭代次数为横轴：左图为训练目标，右图为训练和验证汇总夏普比率，零处为参照线。
show_with_alt(
    fig,
    "Two panels against training iteration: the training objective on the left and the training and validation pooled Sharpe on the right, with a reference line at zero.",
)

# %% [markdown]
# 左图是损失取负号前的目标，因此越高越好，训练理应带来上升趋势。它是在每次评估的小批量上记录，并非整个训练窗口的数值，因此各点会波动；要看趋势，不必对一次下降过度解读。
#
# 右图用来决定何时停止。训练夏普可能继续上升而验证夏普已经走平，因此保留验证峰值对应的检查点，不能简单选最后一次迭代。

# %% [markdown]
# <a id="9-ablation-study"></a>
#
# ## 9. 消融实验
#
# 通过一项消融实验单独考察 SoftMin 惩罚的贡献，再将两个 DeePM 版本与两种非深度学习基准比较：
#
# 1. **完整 DeePM**：SoftMin + 宏观图 + 全部组件
# 2. **无 SoftMin**：架构相同，用普通夏普损失（$\lambda = 0$）训练
# 3. **等权**：$w_i = 1/N$，每日再平衡
# 4. **波动率倒数加权**：$w_i \propto 1/\sigma_i^{21d}$，每日再平衡
#
# 本例没有分别移除 FiLM、V-VSN 或定向延迟来做逐组件消融。相关实验见本章引用的 Wood、Roberts 和 Zohren（2026）。

# %% [markdown]
# <a id="train-the-no-softmin-ablation"></a>
#
# ### 训练无 SoftMin 的消融版本

# %%
model_no_softmin = DeepmPolicy(
    n_assets=N_ASSETS,
    n_features=len(panel.feature_names),
    n_groups=N_GROUPS,
    adjacency_mask=attn_mask_tensor,
    cfg=model_cfg,
)
# 从与完整模型相同的初始权重开始，使两次运行唯一区别是损失中是否包含 SoftMin 项。
model_no_softmin.load_state_dict(initial_state)
model_no_softmin.to(DEVICE)

nosm_cfg = TrainingConfig(
    seq_len=SEQ_LEN,
    burn_in=21,
    batch_size=32,
    learning_rate=1e-4,
    weight_decay=1e-4,
    max_grad_norm=1.0,
    gamma_cost=0.5,
    softmin_tau=0.2,
    softmin_lambda=0.0,  # 不使用 SoftMin 惩罚
    max_iters=MAX_ITERS,
    eval_every=25,
    early_stopping_patience=50,
    early_stopping_burn_in_iters=50,
    device=DEVICE,
)

# %%
# 显示文字：正在训练无 SoftMin 的消融模型……
print("Training the no-SoftMin ablation...")
best_state_nosm, history_nosm = train_model(
    model_no_softmin,
    train_loader=train_loader,
    val_loader=val_loader,
    static_meta=static_meta,
    cfg=nosm_cfg,
)
if not best_state_nosm:
    raise RuntimeError(
        "The ablation kept no checkpoint; every evaluation produced a NaN objective."
    )

# %% [markdown]
# <a id="compute-test-period-returns-for-all-models"></a>
#
# ### 计算所有模型的测试期收益

# %%
# 载入最佳模型状态
model.load_state_dict(best_state)
model_no_softmin.load_state_dict(best_state_nosm)

# 在完整面板上滚动窗口推断（稍后提取测试期）
risk_signals_deepm = infer_risk_weights_rolling(
    model,
    panel,
    static_meta=static_meta,
    seq_len=SEQ_LEN,
    batch_size=256,
    device=DEVICE,
)

risk_signals_nosm = infer_risk_weights_rolling(
    model_no_softmin,
    panel,
    static_meta=static_meta,
    seq_len=SEQ_LEN,
    batch_size=256,
    device=DEVICE,
)

# %% [markdown]
# <a id="compute-net-returns-and-baselines"></a>
#
# ### 计算净收益与基准

# %%
# 原始前瞻收益
raw_returns = prices.pct_change(fill_method=None).shift(-1)

# 将策略输出转换为与损失函数一致、按波动率缩放的目标权重。
vol_scale = pd.DataFrame(panel.vol_scale, index=panel.dates, columns=panel.assets)
risk_weights_deepm = risk_signals_deepm * vol_scale
risk_weights_nosm = risk_signals_nosm * vol_scale

# 测试期掩码
test_start = val_end_date
test_mask = (raw_returns.index >= test_start) & (raw_returns.index < raw_returns.index[-1])

# %% [markdown]
# <a id="common-net-return-function"></a>
#
# ### 公用的净收益计算函数
#
# 将每个目标权重向量归一化，应用相应前瞻收益，再对每种配置方法收取同一套逐资产单边成本。


# %%
# DeePM 收益（风险加权，按资产等权汇总）
def portfolio_returns_from_weights(weights_df, returns_df, mask, cost_bps):
    # 中文说明
    # 根据目标权重和各资产的单边成本计算净收益。
    """Compute net returns from target weights and per-asset one-way costs."""
    w = weights_df.loc[mask]
    r = returns_df.loc[mask]
    # 对齐各列
    common = w.columns.intersection(r.columns)
    w, r = w[common], r[common]
    w = w.where(r.notna(), 0.0).fillna(0.0)
    r = r.fillna(0.0)
    # 每个时间步分别归一化权重（绝对值之和为 1）
    w_abs = w.abs()
    w_norm = w.div(w_abs.sum(axis=1).clip(lower=1e-8), axis=0)
    gross = (w_norm * r).sum(axis=1)
    prior = w_norm.shift(1).fillna(0.0)
    turnover = (w_norm - prior).abs()
    cost_rates = pd.Series(cost_bps, dtype=float).reindex(common).fillna(0.0) / 10_000.0
    costs = turnover.mul(cost_rates, axis=1).sum(axis=1)
    return gross - costs


# %% [markdown]
# <a id="held-out-allocator-returns"></a>
#
# ### 各配置方法的留出期收益
#
# 对两种学习型策略和两种启发式基准均使用上述公用函数。

# %%
deepm_returns = portfolio_returns_from_weights(risk_weights_deepm, raw_returns, test_mask, COST_BPS)
nosm_returns = portfolio_returns_from_weights(risk_weights_nosm, raw_returns, test_mask, COST_BPS)

# 等权基准
ew_weights = pd.DataFrame(
    1.0 / len(raw_returns.columns), index=raw_returns.index, columns=raw_returns.columns
)
ew_returns = portfolio_returns_from_weights(ew_weights, raw_returns, test_mask, COST_BPS)
ew_returns.name = "EqualWeight"

# 波动率倒数加权基准
vol_21 = prices.pct_change().rolling(21, min_periods=5).std()
inv_vol = 1.0 / vol_21.clip(lower=1e-6)
iv_weights = inv_vol.div(inv_vol.sum(axis=1), axis=0)
iv_returns = portfolio_returns_from_weights(iv_weights, raw_returns, test_mask, COST_BPS)
iv_returns.name = "InvVol"

# %% [markdown]
# <a id="10-performance-comparison"></a>
#
# ## 10. 绩效对照


# %%
def compute_perf_metrics(r, name):
    # 中文说明
    # 从收益序列计算绩效指标。
    #
    # 收益列是日收益算术均值的年化值，并非复合增长率；它是旁边夏普比率的分子，二者适合一起阅读。
    """Performance metrics from a return series.

    The return column is the arithmetic daily mean annualized, not a compounded growth
    rate: it is the numerator of the Sharpe ratio beside it, so the two are read together.
    """
    r = r.dropna()
    if len(r) < 10:
        return {"Method": name, "Ann. Mean Return": "N/A", "Sharpe": "N/A", "Max DD": "N/A"}
    return {
        "Method": name,
        "Ann. Mean Return": f"{r.mean() * TRADING_DAYS:.1%}",
        "Ann. Vol": f"{annual_volatility(r.to_numpy(), TRADING_DAYS):.1%}",
        "Sharpe": f"{sharpe_ratio(r.to_numpy(), periods_per_year=TRADING_DAYS):.2f}",
        "Max DD": f"{max_drawdown(r.to_numpy()):.1%}",
    }


results = pd.DataFrame(
    [
        compute_perf_metrics(deepm_returns, "DeePM (full)"),
        compute_perf_metrics(nosm_returns, "DeePM (no SoftMin)"),
        compute_perf_metrics(ew_returns, "Equal Weight"),
        compute_perf_metrics(iv_returns, "Inverse Volatility"),
    ]
)
results

# %% [markdown]
# **观察结果**：本表是主要的留出期比较。选取验证检查点时，
# 按时间顺序每个窗口只取一个终点，留出评估中每个日期也只用一次。SoftMin 与无 SoftMin 的消融仅使用一个种子，因此观测差距只对本次运行提供证据，不能视作 SoftMin 总体效应的估计。

# %%
fig, ax = plt.subplots(figsize=(10, 5))
method_returns = {
    "DeePM (full)": deepm_returns,
    "DeePM (no SoftMin)": nosm_returns,
    "Equal Weight": ew_returns,
    "Inverse Volatility": iv_returns,
}
method_colors = {
    "DeePM (full)": COLORS["blue"],
    "DeePM (no SoftMin)": COLORS["copper"],
    "Equal Weight": COLORS["amber"],
    "Inverse Volatility": COLORS["positive"],
}
for label, r in method_returns.items():
    cum = (1 + r.dropna()).cumprod()
    ax.plot(cum.index, cum.values, label=label, color=method_colors[label])

# 显示文字：日期
ax.set_xlabel("Date")
# 显示文字：累计收益
ax.set_ylabel("Cumulative Return")
# 显示文字：四种配置方法的留出期增长路径，扣除指定成本
ax.set_title("Held-out growth of four allocators, net of the cost schedule")
ax.legend()
# 显示文字：四条留出期累计收益曲线分别对应完整 DeePM 策略、无 SoftMin 的消融版本、等权与波动率倒数加权，均已扣除逐资产成本。
show_with_alt(
    fig,
    "Four cumulative return paths over the holdout for the full DeePM policy, the no-SoftMin ablation, equal weight and inverse volatility, net of the per-asset cost schedule.",
)

# %% [markdown]
# **交易含义**：终值、夏普与回撤应结合阅读。单一随机种子产生的
# 路径可以启发一个关于稳健性的假设，却不能证明 SoftMin 在不同种子或市场样本上总会占优。

# %% [markdown]
# <a id="11-regime-sliced-evaluation"></a>
#
# ## 11. 按市场状态分组评估
#
# SoftMin 的出发点是缩小危机与平静期的表现差距。我们按已实现波动率切分测试期，检验跨市场状态的稳健性。

# %%
# 使用 SPY 的滚动 21 日已实现波动率作为市场状态指标
spy_vol = prices["SPY"].pct_change().rolling(21).std() * np.sqrt(TRADING_DAYS)
spy_vol_test = spy_vol.loc[test_mask].dropna()
vol_median = spy_vol_test.median()

calm_mask = spy_vol_test <= vol_median
crisis_mask = spy_vol_test > vol_median

# 显示文字：状态切分：`{calm_mask.sum()}` 个平静日，`{crisis_mask.sum()}` 个危机日
print(f"Regime split: {calm_mask.sum()} calm days, {crisis_mask.sum()} crisis days")
# 显示文字：波动率阈值（SPY 的 21 日年化波动率）：`{vol_median:.1%}`
print(f"Volatility threshold (SPY 21d annualized): {vol_median:.1%}")


def regime_sharpe(r, mask):
    # 中文说明
    # 计算掩码选中的日期上的年化夏普比率。
    """Annualized Sharpe on masked days."""
    rm = r.reindex(mask.index)[mask]
    if len(rm) < 10:
        return float("nan")
    return sharpe_ratio(rm.to_numpy(), periods_per_year=TRADING_DAYS)


regime_results = pd.DataFrame(
    [
        {
            "Method": name,
            "Calm Sharpe": f"{regime_sharpe(r, calm_mask):.2f}",
            "Crisis Sharpe": f"{regime_sharpe(r, crisis_mask):.2f}",
            "Gap": f"{regime_sharpe(r, calm_mask) - regime_sharpe(r, crisis_mask):.2f}",
        }
        for name, r in method_returns.items()
    ]
)
regime_results

# %% [markdown]
# 解读差距列时应对照 SoftMin 真正优化的目标。其惩罚项推动最弱*训练*窗口的夏普比率上升；这些窗口是训练期内的连续时间块，与 SPY 的波动率无关。这里的切分是在事后对留出集做的诊断。因此，两个版本间危机与平静的表现差距无论扩大还是缩小，都不违背目标函数；仅凭一个种子的方向也不能估计 SoftMin 效应。这列检验的是：改善最弱训练窗口后，策略能否在留出期波动较高的那一半日期同样取得夏普表现。

# %% [markdown]
# <a id="12-drawdown-analysis"></a>
#
# ## 12. 回撤分析

# %% [markdown]
# <a id="drawdown-helper"></a>
#
# ### 计算回撤的辅助函数
#
# 将收益序列转换为回撤序列（每个时点的净值除以截至该时点的净值峰值，再减一）。


# %%
def _drawdown_series(r):
    cum = (1 + r.dropna()).cumprod()
    return cum / cum.cummax() - 1


# %% [markdown]
# <a id="persist-drawdown-panel"></a>
#
# ### 保存回撤面板
#
# 保存图形的源数据，使书籍仓库的发布脚本（`~/ml4t/book/17_portfolio_construction/figures/scripts/generate_figure_17_9_deepm_drawdowns.py`）无须重跑本笔记本就能渲染图 17.9。

# %%
dd_deepm = _drawdown_series(deepm_returns)
dd_nosm = _drawdown_series(nosm_returns)
dd_ew = _drawdown_series(ew_returns)

drawdowns_index = dd_deepm.index.union(dd_nosm.index).union(dd_ew.index).union(spy_vol_test.index)
drawdowns_panel = pd.DataFrame(
    {
        "deepm_full_dd": dd_deepm.reindex(drawdowns_index),
        "no_softmin_dd": dd_nosm.reindex(drawdowns_index),
        "equal_weight_dd": dd_ew.reindex(drawdowns_index),
        "spy_vol_21d_ann": spy_vol_test.reindex(drawdowns_index),
    },
    index=drawdowns_index,
)
drawdowns_panel.index.name = "timestamp"
drawdowns_panel = drawdowns_panel.reset_index()
drawdowns_panel["vol_median"] = float(vol_median)

drawdowns_path = get_output_dir(17, "deepm_regime_robust") / "drawdowns.parquet"
pl.from_pandas(drawdowns_panel).write_parquet(drawdowns_path)
# 显示文字：已将 `{drawdowns_panel.shape[0]:,}` 行写入 `{drawdowns_path.parent.name}`/`{drawdowns_path.name}`
print(
    f"Wrote {drawdowns_panel.shape[0]:,} rows to {drawdowns_path.parent.name}/{drawdowns_path.name}"
)

# %% [markdown]
# <a id="drawdown-and-volatility-plot"></a>
#
# ### 绘制回撤与波动率

# %%
fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
plt.close(fig)

ax = axes[0]
for dd, label, linestyle, linewidth in [
    (dd_deepm, "DeePM (full)", "-", 1.6),
    (dd_nosm, "DeePM (no SoftMin)", "--", 1.4),
    (dd_ew, "Equal Weight", ":", 1.6),
]:
    ax.plot(
        dd.index,
        dd.values,
        label=label,
        color=method_colors[label],
        linestyle=linestyle,
        linewidth=linewidth,
    )
ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
# 显示文字：回撤
ax.set_ylabel("Drawdown")
# 显示文字：最深的留出期回撤：完整 DeePM 为 `{dd_deepm.min():.1%}`，无 SoftMin 为 `{dd_nosm.min():.1%}`，等权为 `{dd_ew.min():.1%}`
print(
    f"Deepest held-out drawdown: full DeePM {dd_deepm.min():.1%}, "
    f"no-SoftMin ablation {dd_nosm.min():.1%}, equal weight {dd_ew.min():.1%}"
)
# 显示文字：两个 DeePM 版本与等权组合的回撤路径
ax.set_title("Underwater paths of the two DeePM variants and equal weight")
ax.legend()

# %%
ax = axes[1]
# 显示文字：SPY 波动率（21 日年化）
ax.fill_between(
    spy_vol_test.index,
    0,
    spy_vol_test.values,
    color=COLORS["blue"],
    alpha=0.3,
    label="SPY Vol (21d ann.)",
)
# 显示文字：中位数：`{vol_median:.0%}`
ax.axhline(
    vol_median,
    color=COLORS["amber"],
    linestyle="--",
    linewidth=0.8,
    label=f"Median: {vol_median:.0%}",
)
ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
# 显示文字：波动率
ax.set_ylabel("Volatility")
# 显示文字：日期
ax.set_xlabel("Date")
# 显示文字：SPY 的回溯年化波动率及其留出期中位数
ax.set_title("SPY trailing annualized volatility, with its holdout median")
ax.legend()

# 绘图对象创建后先关闭，防止内联后端在负责填充两个面板的单元格之间提前显示半成品；最后显式显示才会出现在页面上。
# 显示文字：两幅图共用日期轴。上图为两个 DeePM 版本与等权组合的回撤曲线，下图以填色显示 SPY 的回溯年化波动率，虚线表示其中位数。
show_with_alt(
    fig,
    "Two stacked panels sharing a date axis: underwater curves for the two DeePM variants and equal weight on top, and SPY's trailing annualized volatility below, filled, with a dashed line at its median.",
)

# %% [markdown]
# **交易含义**：如果配置容量受到投资人承受能力与风险预算限制，那么
# 回撤的形态与期末夏普比率同样重要。

# %% [markdown] tags=["results"]
# <a id="what-this-run-produced"></a>
#
# ### 本次运行的结果
#
# 在同一留出期比较四种配置方法：完整的 DeePM 策略、架构相同但训练时去掉 SoftMin 项的策略，以及两种无须拟合的配置方法。三张表给出了结果。
#
# 留出期表比较总体表现，收益已按训练损失中使用的逐资产费率扣除成本。市场状态表以 SPY 历史滚动波动率的中位数为界，将同一组收益按日期分成两组，分别报告夏普比率。
#
# 解读差距列时，应把它视为诊断指标。SoftMin 奖励夏普比率最低的训练窗口中的夏普比率改善，这些窗口是训练期内的连续时间块。它既不使用 SPY 波动率，也不对这两种市场状态之间的表现差距施加惩罚。因此，即使策略的目标函数值有所改善，表中的差距也可能扩大。该列检验的是，提高最弱训练窗口的夏普比率后，所得策略是否碰巧也能在留出期波动较高的那一半日期保持表现。这正是该方法值得研究的问题，但超出了目标函数直接优化的范围。回撤面板展示了两张表背后的回撤路径。
#
# 这些结果中的每个已拟合策略都只用一个随机种子训练了一次。即使两个网络只相差一个损失项，它们也可能因与该项无关的原因而产生不同结果。要区分这两种来源，需要用多个种子重复训练。本笔记本说明了这一机制对一个已拟合策略产生了怎样的影响，尚不能确定其效应大小。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **SoftMin 针对表现最弱的窗口**：在留出期总表与分状态表中同时比较完整模型和无 SoftMin 两行。这个单种子消融是诊断，无法估计跨种子的平均效应。
# 2. **宏观图先验限制跨资产注意力**：只允许资产类别内部及有经济依据的跨类连接。这将结构写入模型，免去从数据中学习分组的要求；相对完全自由学习的注意力矩阵，这一先验实际约束了多少，本篇未作检验。
# 3. **在训练中用可微换手惩罚计入成本**（$\gamma_{\text{cost}}$ 随其他训练设置一并打印，用于调整逐资产成本表的权重）。留出评估时按完整的逐资产单边基点费率，对归一化目标权重的变化计费，包括初次建仓。
# 4. **一次消融识别一种机制。** 保持架构、数据和种子固定，仅关闭 SoftMin 惩罚，可将这两行之间的实验差异关联到该项变动。如果要对 FiLM、变量选择模块或定向延迟作同样分析，各需要独立训练一次；Wood、Roberts 和 Zohren（2026）报告了这些实验。
#
# **下一章**：第 18 章将此处按资产固定的费率替换为随
# 订单大小、买卖价差和市场冲击变化的成本模型，从而判断这类换手水平是否负担得起。第 20 章比较配置方法在不同案例中的表现（[`05_portfolio_allocation`](../20_strategy_synthesis/05_portfolio_allocation.ipynb)）。
#
# **书中对应内容**：第 17.8 节详细讨论 DeePM 框架，包括
# SoftMin 稳健目标及其与适应市场状态的联系。
