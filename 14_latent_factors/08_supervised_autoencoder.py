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
# <a id="supervised-autoencoders-prediction-shaped-representations"></a>
#
# # 监督自编码器：面向预测任务学习表示
#
# **Docker 镜像**：`ml4t-gpu`
#
# **第 14 章：潜在因子模型**
#
# 监督自编码器（SAE）既重构输入，也用前瞻标签通过预测头训练同一个瓶颈表示。与条件自编码器不同，这里的潜在表示没有“先建结构因子模型，再独立预测溢价”的结构，主预测头直接估计收益方向：
#
# $$\mathcal L=\operatorname{MSE}(x,\hat x)
# +\tfrac12\operatorname{BCE}(y,\hat y_{aux})
# +\operatorname{BCE}(y,\hat y_{main}).$$
#
# 本篇将 Jane Street 市场预测竞赛冠军方案的架构改写为美国股票日频任务，同时预测五个期限。
#
# **学习目标**
#
# - 按全市场交易日历精确构造前瞻标签，排除标的缺失导致的过时配对；
# - 在每个验证边界按最长 40 日标签期限剔除重叠；
# - 再设一道 40 个交易日的隔离期，将测试窗口独立留出；
# - 不利用测试反馈，训练多任务 SAE 并恢复验证选中的检查点；
# - 按预测期限报告 AUC 及通过移动区块估计的不确定性。
#
# **评估约定**：在第一个验证折开始前就固定高流动性
# 资产池。各验证折采用扩展训练窗口，并在训练和验证之间剔除 40 个交易日。最后一批验证标签在单独设置的 40 个交易日测试隔离期开始前结束。最后一个验证检查点固定后，测试集只评估一次。
#
# **资产池局限**：原数据包括退市公司，但在训练期选定并固定的
# 高流动性资产池不能完整重现历史上每一时点的可投资性。本篇演示预测机制，不能据此评价某一交易策略。
#
# **原作者与出处**：Yirun Zhang，Jane Street Market Prediction 竞赛冠军
# 方案，“Supervised Autoencoder with MLP”（《结合多层感知机的监督自编码器》，2021）。本例为教学用途以 PyTorch 改写，没有复现竞赛的专有数据。
#
# **先修内容**：[`07_stochastic_discount_factor`](07_stochastic_discount_factor.ipynb)
#
# **书中对应内容**：第 14.7 节“随机贴现因子与
# 监督自编码器模型”

# %% [markdown]
# <a id="1-setup"></a>
#
# ## 1. 准备工作

# %%
# 中文说明
# 在切分边界剔除重叠，并用验证集选择监督自编码器的训练结果。
"""Train a purged, validation-selected supervised autoencoder."""

from copy import deepcopy
from datetime import date
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from data import load_us_equities
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

# %% tags=["parameters"]
N_STOCKS = 300
N_EPOCHS = 25
BATCH_SIZE = 8_192
N_SPLITS = 3
VALIDATION_DATES = 252
TEST_DATES = 252
MAX_HORIZON = 40
UNIVERSE_END = "2013-01-01"
EARLY_STOPPING_PATIENCE = 5
N_BOOTSTRAP = 500
START_DATE = "1995-01-01"
END_DATE = "2018-12-31"
SEED = 42

# %%
set_global_seeds(SEED)
torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
# 显示文字：设备=`{device}`，股票数=`{N_STOCKS}`，折数=`{N_SPLITS}`，训练轮数=`{N_EPOCHS}`
print(f"Device={device}, stocks={N_STOCKS}, folds={N_SPLITS}, epochs={N_EPOCHS}")

# %% [markdown]
# <a id="2-point-in-time-feature-and-label-panel"></a>
#
# ## 2. 使用当时可得特征与正确前瞻标签的面板
#
# 留出的测试决策日取最后 252 个仍能在原始数据范围内得到完整 40 日标签的日期。在第一折验证开始前完成资产池选择，验证期与测试期的成分不会影响入选资格。

# %%
equities_raw = load_us_equities(start_date=START_DATE, end_date=END_DATE)
calendar = equities_raw["timestamp"].unique().sort().to_list()
test_start_index = len(calendar) - TEST_DATES - MAX_HORIZON
test_decision_dates = calendar[test_start_index : test_start_index + TEST_DATES]
test_start = test_decision_dates[0]
selection_end_index = test_start_index - MAX_HORIZON
selection_end = calendar[selection_end_index]
universe_end = date.fromisoformat(UNIVERSE_END)
# 显示文字：原始数据=`{equities_raw.shape}`，测试决策日=`{test_decision_dates[0]}` 至 `{test_decision_dates[-1]}`，选模用的标签在 `{selection_end}` 前结束，资产池在 `{universe_end}` 前固定
print(
    f"Raw={equities_raw.shape}, test decisions={test_decision_dates[0]}.."
    f"{test_decision_dates[-1]}, selection labels end before {selection_end}, "
    f"universe fixed before {universe_end}"
)

# %% [markdown]
# 流动性使用训练期成交金额，不使用全样本的原始成交量。

# %%
liquidity = (
    equities_raw.filter(pl.col("timestamp") < universe_end)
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
# 显示文字：按训练期定义的资产池：`{len(symbols)}` 只股票
print(f"Training-defined universe: {len(symbols)} stocks")

# %% [markdown]
# 十七项回溯的价格和成交量特征只使用截至决策日收盘的信息。按日期在横截面内排名，将各特征分别映射至 $[-0.5,0.5]$，无需拟合全局标准化器。

# %%
feature_names = [
    "mom_5d",
    "mom_10d",
    "mom_20d",
    "mom_40d",
    "mom_60d",
    "vol_5d",
    "vol_10d",
    "vol_20d",
    "vol_60d",
    "zscore_10d",
    "zscore_20d",
    "zscore_60d",
    "volume_ratio_10d",
    "volume_ratio_20d",
    "log_dollar_volume",
    "price_to_high_20d",
    "price_to_low_20d",
]
features = equities.with_columns(
    pl.col("adj_close").pct_change().over("symbol").alias("return"),
    (pl.col("close") * pl.col("volume")).alias("dollar_volume"),
).with_columns(
    *[
        pl.col("adj_close").pct_change(h).over("symbol").alias(f"mom_{h}d")
        for h in (5, 10, 20, 40, 60)
    ],
    *[pl.col("return").rolling_std(h).over("symbol").alias(f"vol_{h}d") for h in (5, 10, 20, 60)],
)

# %% [markdown]
# 加入价格位置和交易活跃度指标，补全回溯特征集。

# %%
features = features.with_columns(
    *[
        (
            (pl.col("adj_close") - pl.col("adj_close").rolling_mean(h).over("symbol"))
            / pl.col("adj_close").rolling_std(h).over("symbol")
        ).alias(f"zscore_{h}d")
        for h in (10, 20, 60)
    ],
    *[
        (pl.col("volume") / pl.col("volume").rolling_mean(h).over("symbol")).alias(
            f"volume_ratio_{h}d"
        )
        for h in (10, 20)
    ],
    pl.when(pl.col("dollar_volume") > 0)
    .then(pl.col("dollar_volume").log())
    .otherwise(None)
    .alias("log_dollar_volume"),
    (pl.col("adj_close") / pl.col("adj_close").rolling_max(20).over("symbol")).alias(
        "price_to_high_20d"
    ),
    (pl.col("adj_close") / pl.col("adj_close").rolling_min(20).over("symbol")).alias(
        "price_to_low_20d"
    ),
)

# %%
features = features.drop_nulls(subset=feature_names).with_columns(
    [
        (pl.col(name).rank("average").over("timestamp") / pl.len().over("timestamp") - 0.5).alias(
            name
        )
        for name in feature_names
    ]
)

# %% [markdown]
# 每个预测期限均使用全市场股票交易日历。仅当同一标的在指定目标日期确有价格时，该前瞻标签才存在。


# %%
def attach_forward_return(frame: pl.DataFrame, horizon: int) -> pl.DataFrame:
    # 中文说明
    # 将一列严格按全市场交易日历中的目标日期计算的前瞻收益率连接到决策面板。
    """Join one exact global-date forward return to the decision panel."""
    mapping = pl.DataFrame(
        {"timestamp": calendar[:-horizon], "target_timestamp": calendar[horizon:]}
    )
    target = equities.select(
        pl.col("timestamp").alias("target_timestamp"),
        "symbol",
        pl.col("adj_close").alias("target_close"),
    )
    name = f"fwd_ret_{horizon}d"
    return (
        frame.join(mapping, on="timestamp", how="inner")
        .join(target, on=["target_timestamp", "symbol"], how="inner")
        .with_columns((pl.col("target_close") / pl.col("adj_close") - 1).alias(name))
        .drop("target_timestamp", "target_close")
    )


# %%
horizons = [1, 5, 10, 20, 40]
target_names = [f"fwd_ret_{horizon}d" for horizon in horizons]
panel = features.select("timestamp", "symbol", "adj_close", *feature_names)
for horizon in horizons:
    panel = attach_forward_return(panel, horizon)
panel = panel.sort(["timestamp", "symbol"])
# 显示文字：模型面板=`{panel.height:,}` 行，日期数=`{panel['timestamp'].n_unique()}`，标的数=`{panel['symbol'].n_unique()}`
print(
    f"Model panel={panel.height:,} rows, dates={panel['timestamp'].n_unique()}, "
    f"symbols={panel['symbol'].n_unique()}"
)

# %% [markdown]
# <a id="3-purged-expanding-validation"></a>
#
# ## 3. 留出净化间隔的扩展窗口验证
#
# 用于验证选模的日历在测试窗口前 40 个交易日结束。在这一日历范围内，各折的训练和验证之间再间隔 40 个交易日，等于最长标签期限。

# %%
selection_dates = (
    panel.filter(pl.col("timestamp") < selection_end)["timestamp"].unique().sort().to_list()
)


def expanding_splits(dates: list, n_splits: int) -> list[tuple[list, list]]:
    # 中文说明
    # 返回扩展训练集与固定宽度验证集的日期列表。
    """Return expanding train and fixed-width validation date lists."""
    width = min(VALIDATION_DATES, len(dates) // (n_splits + 1))
    first_validation = len(dates) - n_splits * width
    result = []
    for fold in range(n_splits):
        valid_start = first_validation + fold * width
        train_end = valid_start - MAX_HORIZON
        result.append((dates[:train_end], dates[valid_start : valid_start + width]))
    return result


# %%
cv_splits = expanding_splits(selection_dates, N_SPLITS)
assert universe_end < cv_splits[0][1][0], "Universe selection must precede every validation fold"
for fold, (train_dates, valid_dates) in enumerate(cv_splits, start=1):
    # 显示文字：第 `{fold}` 折：训练=`{train_dates[0]}` 至 `{train_dates[-1]}`（`{len(train_dates)}` 个日期），验证=`{valid_dates[0]}` 至 `{valid_dates[-1]}`（`{len(valid_dates)}` 个日期）
    print(
        f"fold {fold}: train={train_dates[0]}..{train_dates[-1]} ({len(train_dates)} dates), "
        f"valid={valid_dates[0]}..{valid_dates[-1]} ({len(valid_dates)} dates)"
    )
# 显示文字：测试隔离期：`{MAX_HORIZON}` 个日期；测试开始于 `{test_start}`
print(f"test embargo: {MAX_HORIZON} dates; test starts {test_start}")

# %% [markdown]
# 数组保留标识各行的键，便于最后计算不确定性。二元标签只表示收益方向，收益幅度从不进入输入或样本权重。

# %%
X = torch.tensor(panel.select(feature_names).to_numpy(), dtype=torch.float32)
y = torch.tensor((panel.select(target_names).to_numpy() > 0).astype(np.float32))
row_dates = np.array(panel["timestamp"].to_list())


def indices_for_dates(dates: list) -> np.ndarray:
    # 中文说明
    # 返回给定一组决策日期对应的行索引。
    """Return row indices for a set of decision dates."""
    return np.flatnonzero(np.isin(row_dates, np.asarray(dates)))


# %% [markdown]
# <a id="4-multi-task-architecture"></a>
#
# ## 4. 多任务架构


# %%
class GaussianNoise(nn.Module):
    # 中文说明
    # 仅在训练期间加入高斯噪声。
    """Add Gaussian noise only during training."""

    def __init__(self, standard_deviation: float):
        super().__init__()
        self.standard_deviation = standard_deviation

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if self.training:
            return inputs + torch.randn_like(inputs) * self.standard_deviation
        return inputs


# %% [markdown]
# 编码器的输出分别进入解码器、辅助分类器与主分类器，主分类器还通过跳跃连接接收归一化输入。分类器的原始分数（logits）与 `BCEWithLogitsLoss` 配套使用，以提高数值稳定性。


# %%
class SupervisedAutoencoder(nn.Module):
    # 中文说明
    # 具有辅助分类头和主分类头的紧凑型监督自编码器。
    """Compact supervised autoencoder with auxiliary and main heads."""

    def __init__(self, n_features: int, n_targets: int):
        super().__init__()
        self.input_bn = nn.BatchNorm1d(n_features)
        self.noise = GaussianNoise(0.035)
        self.encoder = nn.Sequential(nn.Linear(n_features, 64), nn.BatchNorm1d(64), nn.SiLU())
        self.decoder = nn.Sequential(nn.Dropout(0.05), nn.Linear(64, n_features))
        self.auxiliary = nn.Sequential(
            nn.Linear(n_features, 64), nn.SiLU(), nn.Linear(64, n_targets)
        )
        self.main = nn.Sequential(
            nn.BatchNorm1d(n_features + 64),
            nn.Dropout(0.10),
            nn.Linear(n_features + 64, 256),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(256, 128),
            nn.SiLU(),
            nn.Dropout(0.20),
            nn.Linear(128, n_targets),
        )

    def forward(self, inputs: torch.Tensor) -> tuple:
        normalized = self.input_bn(inputs)
        encoded = self.encoder(self.noise(normalized))
        decoded = self.decoder(encoded)
        auxiliary_logits = self.auxiliary(decoded)
        main_logits = self.main(torch.cat([normalized, encoded], dim=1))
        return decoded, auxiliary_logits, main_logits


# %% [markdown]
# <a id="5-validation-selected-training"></a>
#
# ## 5. 用验证集选择模型


# %%
def make_loader(indices: np.ndarray, shuffle: bool) -> DataLoader:
    # 中文说明
    # 按行索引构建一个特征和标签加载器。
    """Build one feature/label loader from row indices."""
    index = torch.tensor(indices, dtype=torch.long)
    return DataLoader(TensorDataset(X[index], y[index]), batch_size=BATCH_SIZE, shuffle=shuffle)


# %%
def train_epoch(model, loader, optimizer, mse, bce) -> float:
    # 中文说明
    # 在重构损失和分类损失的共同作用下更新一轮。
    """Update one epoch under the reconstruction and classification losses."""
    model.train()
    losses = []
    for features_batch, labels_batch in loader:
        features_batch = features_batch.to(device)
        labels_batch = labels_batch.to(device)
        decoded, auxiliary, main = model(features_batch)
        loss = (
            mse(decoded, features_batch)
            + 0.5 * bce(auxiliary, labels_batch)
            + bce(main, labels_batch)
        )
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
    return float(np.mean(losses))


# %%
def evaluate(model, loader, mse, bce) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    # 中文说明
    # 返回总损失、各预测期限的 AUC、预测概率和标签。
    """Return total loss, per-horizon AUC, probabilities, and labels."""
    model.eval()
    losses, probabilities, labels = [], [], []
    with torch.no_grad():
        for features_batch, labels_batch in loader:
            features_batch = features_batch.to(device)
            labels_batch = labels_batch.to(device)
            decoded, auxiliary, main = model(features_batch)
            loss = (
                mse(decoded, features_batch)
                + 0.5 * bce(auxiliary, labels_batch)
                + bce(main, labels_batch)
            )
            losses.append(float(loss.detach()))
            probabilities.append(torch.sigmoid(main).cpu().numpy())
            labels.append(labels_batch.cpu().numpy())
    probability = np.vstack(probabilities)
    label = np.vstack(labels)
    auc = np.array([roc_auc_score(label[:, i], probability[:, i]) for i in range(label.shape[1])])
    return float(np.mean(losses)), auc, probability, label


# %% [markdown]
# 每一折都用独立保存、不会随训练继续改变的副本，恢复验证 AUC 最佳的检查点。


# %%
def fit_fold(
    fold: int, train_dates: list, valid_dates: list
) -> tuple[nn.Module, int, np.ndarray, list]:
    # 中文说明
    # 拟合一个已剔除重叠的折，恢复验证集选定的检查点。
    """Fit one purged fold and restore its validation-selected checkpoint."""
    set_global_seeds(SEED + fold)
    train_loader = make_loader(indices_for_dates(train_dates), shuffle=True)
    valid_loader = make_loader(indices_for_dates(valid_dates), shuffle=False)
    model = SupervisedAutoencoder(len(feature_names), len(horizons)).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    best_state = deepcopy(model.state_dict())
    best_auc, best_epoch, stale, history = -np.inf, 0, 0, []
    for epoch in range(N_EPOCHS):
        train_loss = train_epoch(model, train_loader, optimizer, mse, bce)
        valid_loss, valid_auc, _, _ = evaluate(model, valid_loader, mse, bce)
        mean_auc = float(valid_auc.mean())
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "valid_loss": valid_loss,
                "valid_auc": mean_auc,
            }
        )
        if mean_auc > best_auc:
            best_auc, best_state, best_epoch, stale = (
                mean_auc,
                deepcopy(model.state_dict()),
                epoch + 1,
                0,
            )
        else:
            stale += 1
        if stale >= EARLY_STOPPING_PATIENCE:
            break
    model.load_state_dict(best_state)
    _, valid_auc, _, _ = evaluate(model, valid_loader, mse, bce)
    return model, best_epoch, valid_auc, history


# %%
mse = nn.MSELoss()
bce = nn.BCEWithLogitsLoss()
fold_records = []
fold_models = []
started = perf_counter()

for fold, (train_dates, valid_dates) in enumerate(cv_splits, start=1):
    model, best_epoch, valid_auc, history = fit_fold(fold, train_dates, valid_dates)
    record = {
        "fold": fold,
        "best_epoch": best_epoch,
        "mean_auc": float(valid_auc.mean()),
        "auc": valid_auc,
        "history": history,
    }
    fold_models.append(model)
    fold_records.append(record)
    # 显示文字：第 `{fold}` 折：轮次=`{record['best_epoch']}`，平均验证 AUC=`{record['mean_auc']:.4f}`
    print(
        f"fold {fold}: epoch={record['best_epoch']}, mean validation AUC={record['mean_auc']:.4f}"
    )

# 显示文字：验证完成，用时 `{perf_counter() - started:.1f}` 秒
print(f"Validation completed in {perf_counter() - started:.1f}s")

# %% [markdown]
# <a id="6-once-only-test-evaluation"></a>
#
# ## 6. 只运行一次的测试评估
#
# 最后一个扩展窗口折拥有最多训练历史。恢复该折在验证期选定的检查点并冻结，随后在留出测试窗口上评估。

# %%
final_model = fold_models[-1]
test_indices = indices_for_dates(test_decision_dates)
test_loader = make_loader(test_indices, shuffle=False)
test_loss, test_auc, test_probability, test_label = evaluate(final_model, test_loader, mse, bce)
# 显示文字：测试观测数=`{len(test_indices):,}`，损失=`{test_loss:.4f}`
print(f"Test observations={len(test_indices):,}, loss={test_loss:.4f}")
for horizon, auc in zip(horizons, test_auc, strict=True):
    # 显示文字：`{horizon:2d}` 日测试 AUC=`{auc:.4f}`
    print(f"{horizon:2d}-day test AUC={auc:.4f}")

# %% [markdown]
# 移动区块自助法每次重抽连续 40 个交易日的区块，以免在估计不确定性时错误地将重叠标签或相邻决策视为独立。


# %%
def block_bootstrap_auc(probability, label, dates, block_length, n_boot, seed) -> np.ndarray:
    # 中文说明
    # 重抽连续日期区块，返回各轮自助抽样得到的 AUC。
    """Return bootstrap AUC draws by resampling contiguous date blocks."""
    unique_dates = np.unique(dates)
    rows = {date: np.flatnonzero(dates == date) for date in unique_dates}
    rng = np.random.default_rng(seed)
    draws = np.empty((n_boot, label.shape[1]))
    starts = np.arange(max(1, len(unique_dates) - block_length + 1))
    for draw in range(n_boot):
        sampled_dates = []
        while len(sampled_dates) < len(unique_dates):
            start = int(rng.choice(starts))
            sampled_dates.extend(unique_dates[start : start + block_length])
        sampled_rows = np.concatenate([rows[date] for date in sampled_dates[: len(unique_dates)]])
        for target in range(label.shape[1]):
            draws[draw, target] = roc_auc_score(
                label[sampled_rows, target], probability[sampled_rows, target]
            )
    return draws


# %%
test_row_dates = row_dates[test_indices]
auc_draws = block_bootstrap_auc(
    test_probability, test_label, test_row_dates, MAX_HORIZON, N_BOOTSTRAP, SEED
)
auc_low, auc_high = np.quantile(auc_draws, [0.025, 0.975], axis=0)
for horizon, auc, low, high in zip(horizons, test_auc, auc_low, auc_high, strict=True):
    # 显示文字：`{horizon:2d}` 日 AUC=`{auc:.4f}` [`{low:.4f}`, `{high:.4f}`]
    print(f"{horizon:2d}-day AUC={auc:.4f} [{low:.4f}, {high:.4f}]")

# %% [markdown]
# <a id="7-diagnostics"></a>
#
# ## 7. 诊断

# %%
latest_history = pl.DataFrame(fold_records[-1]["history"])
selected_epoch = fold_records[-1]["best_epoch"]
fig, axes = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"], sharex=True, constrained_layout=True)
axes[0].plot(latest_history["epoch"], latest_history["train_loss"], color=COLORS["blue"])
# 显示文字：训练期多任务损失
axes[0].set_ylabel("Training multi-task loss")
# 显示文字：最后一折的训练多任务损失随轮次的变化
add_message_title(axes[0], "Training multi-task loss by epoch, final fold")
axes[1].plot(latest_history["epoch"], latest_history["valid_auc"], color=COLORS["amber"])
axes[1].axhline(0.5, color=COLORS["neutral"], linestyle="--", linewidth=1)
axes[1].axvline(
    selected_epoch, color=COLORS["neutral"], linestyle=":", linewidth=1.5, label="Checkpoint"
)
axes[1].set_xlabel("Epoch")
# 显示文字：验证集平均 AUC
axes[1].set_ylabel("Validation mean AUC")
axes[1].legend()
# 显示文字：最后一折的平均验证 AUC 随轮次的变化
add_message_title(axes[1], "Validation mean AUC by epoch, final fold")
# 显示文字：最后一折的两幅图共用训练轮次横轴。上图的多任务训练损失在最初几轮陡降，此后缓慢下降。下图为平均验证 AUC，以 0.5 虚线参照；最初几轮从参照水平向上爬，之后在附近很窄的区间内起伏，高出参照的幅度远不足 0.02。竖向点线标出选中检查点的轮次。
show_with_alt(
    fig,
    "Two stacked panels sharing an epoch axis for the last validation fold. The upper "
    "panel plots the training multi-task loss, which drops steeply over the first few "
    "epochs and then declines slowly. The lower panel plots the validation mean AUC "
    "against a dashed reference at 0.5; it climbs off that reference in the early epochs "
    "and then wanders inside a narrow band close to it, well under 0.02 above the "
    "reference. A dotted vertical line marks the selected checkpoint epoch.",
)

# %%
fold_auc = np.array([record["mean_auc"] for record in fold_records])
fig, axes = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"])
bars = axes[0].bar(np.arange(len(fold_auc)), fold_auc, color=COLORS["blue"])
axes[0].bar_label(
    bars,
    labels=[f"Fold {i}\n{auc:.3f}" for i, auc in enumerate(fold_auc, start=1)],
    label_type="center",
    color="white",
)
axes[0].tick_params(axis="x", bottom=False, labelbottom=False)
axes[0].axhline(0.5, color=COLORS["neutral"], linestyle="--", linewidth=1)
# 显示文字：验证集平均 AUC
axes[0].set_ylabel("Validation mean AUC")
# 显示文字：各折平均验证 AUC
add_message_title(axes[0], "Validation mean AUC by fold")
positions = np.arange(len(horizons))
axes[1].vlines(positions, auc_low, auc_high, color=COLORS["neutral"], linewidth=2)
axes[1].scatter(positions, test_auc, color=COLORS["blue"], s=45, zorder=3)
axes[1].axhline(0.5, color=COLORS["neutral"], linestyle="--", linewidth=1)
axes[1].set_xticks(positions, [f"{h}d" for h in horizons])
# 显示文字：前瞻收益期限
axes[1].set_xlabel("Forward-return horizon")
# 显示文字：测试 AUC
axes[1].set_ylabel("Test AUC")
# 显示文字：各期限测试 AUC 及 95% 区块自助置信区间
add_message_title(axes[1], "Test AUC by horizon with 95% block-bootstrap intervals")
# 显示文字：两幅图上下排列。上图显示各扩展折的平均验证 AUC，各柱标注折号与具体数值，0.5 处为虚线。柱从零画起，高出参照线的部分只是顶端的一小截。下图用点标出各收益期限的测试 AUC，并给出 95% 区块自助区间，同样以 0.5 为参照；各个点均高于 0.5，区间随期限变长而变宽。
show_with_alt(
    fig,
    "Two stacked panels. The upper panel is a bar chart of validation mean AUC for each "
    "expanding fold, each bar labeled with its fold number and value, against a dashed "
    "reference at 0.5. The bars start at zero, so the distance from that reference is a "
    "thin sliver at the top of each bar. The lower panel plots the test AUC for each "
    "forward-return horizon as a point with a vertical 95% block-bootstrap interval, "
    "against the same dashed 0.5 reference; every point sits above 0.5 and the intervals "
    "widen with the horizon.",
)

# %% [markdown]
# 重构误差用于检查瓶颈层保留了哪些按日排名的输入，不能证明模型有预测力。逐日排名将所有特征映射至同一数值范围，才可共用坐标轴；但分布并不一定相同。相同特征值使用平均名次，仍保留并列。有些特征如价格与最高价之比，在某个交易日会有许多股票同时达到最大值，比没有并列的特征分布更集中。取值集中时可供重构的变异也少。因此，较矮的柱只表示误差较小，未必表示保留得更好，比较时应选分布形态相近的特征。

# %%
final_model.eval()
with torch.no_grad():
    test_features = X[test_indices].to(device)
    decoded, _, _ = final_model(test_features)
reconstruction_error = ((decoded.cpu().numpy() - test_features.cpu().numpy()) ** 2).mean(axis=0)
order = np.argsort(reconstruction_error)
scaled_error = reconstruction_error * 1e4
fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"])
ax.barh(np.array(feature_names)[order], scaled_error[order], color=COLORS["blue"])
# 显示文字：测试重构 MSE（$\times 10^{-4}$）
ax.set_xlabel(r"Test reconstruction MSE ($\times 10^{-4}$)")
# 显示文字：按日期排名的输入特征
ax.set_ylabel("Date-ranked input characteristic")
# 显示文字：各输入特征的测试重构 MSE
add_message_title(ax, "Test reconstruction MSE by input characteristic")
# 显示文字：`{len(feature_names)}` 个特征的重构 MSE：`{scaled_error.min():.2f}` 至 `{scaled_error.max():.2f}`（× 1e-4），比率 `{scaled_error.max() / scaled_error.min():.2f}`
print(
    f"Reconstruction MSE across {len(feature_names)} characteristics: "
    f"{scaled_error.min():.2f} to {scaled_error.max():.2f} (x 1e-4), "
    f"ratio {scaled_error.max() / scaled_error.min():.2f}"
)
# 显示文字：水平条形图显示各项按日排名特征的测试重构 MSE，误差最大的排在最上。每根柱都从零开始，长度相近，最长也不到最短的两倍，因此没有几个明显离群的长柱。波动率和 z 分数特征位于误差较大的一端，价格与最高价、最低价之比位于误差较小的一端。
show_with_alt(
    fig,
    "Horizontal bar chart of test reconstruction MSE for each date-ranked input "
    "characteristic, sorted with the largest error at the top. The bars start at zero "
    "and span a narrow range: the largest is under twice the smallest, so the chart is a "
    "block of similar lengths rather than a few outliers. The volatility and z-score "
    "features sit at the high-error end and the price-to-high and price-to-low ratios at "
    "the low-error end.",
)

# %% [markdown]
# <a id="8-takeaways"></a>
#
# ## 8. 要点回顾
#
# 1. **监督目标会改变潜在表示。** 重构约束编码器，两个分类头则共同推动它学习与未来方向有关的表示。
# 2. **使用全市场交易日历可明确标签时序。** 40 日标签必须使用未来确切的第四十个交易日，排除标的存在日期缺口的观测。
# 3. **两道隔离保护测试集。** 各验证折都剔除重叠，最后一个验证标签也会在测试价格窗口开始之前完全兑现。
# 4. **检查点副本必须不随训练变化。** 深拷贝才能恢复验证 AUC 真正最大时的状态，避免恢复成被最后一轮训练修改过的张量。
# 5. **AUC 的不确定性需要考虑观测依赖。** 各测试期限均附 40 个交易日一块的区块自助区间；重构误差用于诊断模型，不能作为预测能力的证据。
#
# 本章最后一篇 [`09_case_study_insights`](09_case_study_insights.ipynb) 将上述潜在模型的认识与登记库中各案例的实证结果对照。
