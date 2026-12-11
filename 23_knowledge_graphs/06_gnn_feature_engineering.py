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
# <a id="gnn-feature-engineering-for-hybrid-models"></a>
#
# # 用图神经网络为混合模型构建特征
#
# **第 23 章：金融人工智能中的知识图谱**
#
# **Docker 镜像**：`ml4t-gpu`
#
# 本篇检验图嵌入能否为基于表格特征的横截面模型提供额外信息。先在目标期开始前的相关网络上训练图注意力自编码器，再对同一组留出股票，比较纯表格岭回归模型与加入图嵌入的混合岭回归模型。
#
# **学习目标**
#
# - 构建相关网络时不使用目标窗口的数据。
# - 通过训练学习图嵌入，区分它与未经训练的随机投影。
# - 在划分评估边界时，正确处理投资范围选择、标准化与标签。
# - 使用各折的配对结果，将一次消融实验的结论与对 GNN 的一般性判断区分开来。
#
# **先修内容**
#
# - 熟悉相关矩阵、岭回归和横截面验证。
# - 可通过 `ML4T_DATA_PATH` 取得已冻结的 NASDAQ Data Link Wiki Prices 数据集。
# - 正式执行需要在支持 CUDA 的 GPU 上运行 `ml4t-gpu` Docker 服务。
#
# **教材对应内容**：第 23 章第 23.5 节

# %%
# 中文说明
# 训练图嵌入，检验其对横截面预测的增量价值。
"""Train graph embeddings and test their incremental cross-sectional value."""

from __future__ import annotations

from datetime import date

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import torch
from scipy import stats
from sklearn.model_selection import KFold
from torch import nn

from data import load_us_equities
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_with_alt

# %% tags=["parameters"]
N_ASSETS = 200
LOOKBACK_DAYS = 504
TARGET_HORIZON = 21
CORRELATION_THRESHOLD = 0.5
EMBEDDING_DIM = 4
GNN_EPOCHS = 250
SEED = 42

# %%
set_global_seeds(SEED)
if not torch.cuda.is_available():
    raise RuntimeError("This production notebook requires a CUDA-capable GPU")
DEVICE = torch.device("cuda")

print("Configuration:")
# 显示文字：资产数：`{N_ASSETS}`
print(f"  Assets: {N_ASSETS}")
# 显示文字：相关性回看窗口：`{LOOKBACK_DAYS}` 个交易日
print(f"  Correlation lookback: {LOOKBACK_DAYS} trading days")
# 显示文字：目标期限：`{TARGET_HORIZON}` 个交易日
print(f"  Target horizon: {TARGET_HORIZON} trading days")
# 显示文字：相关系数阈值：`{CORRELATION_THRESHOLD}`
print(f"  Correlation threshold: {CORRELATION_THRESHOLD}")
# 显示文字：图编码器设备：`{DEVICE}`
print(f"  Graph encoder device: {DEVICE}")

# %% [markdown]
# <a id="1-define-the-information-boundary"></a>
#
# ## 1. 界定信息边界
#
# 最后 21 个交易日形成一个前瞻收益窗口。流动性排名、因子构建与相关图只使用 `feature_as_of` 当日及以前可得的观测。随后，评估组只保留已排名、且在目标窗口两端均有数据的股票。该完整观测筛选适合在留出股票上作一次比较，不应视为历史时点上可投资股票范围的规则，也不是沿时间推进的回测。

# %%
prices = load_us_equities(start_date="2015-01-01")
if prices.schema["timestamp"] == pl.Datetime:
    prices = prices.with_columns(pl.col("timestamp").dt.date())

prices = prices.with_columns((pl.col("adj_close") * pl.col("adj_volume")).alias("dollar_volume"))
trading_dates = prices["timestamp"].unique().sort().to_list()

required_dates = LOOKBACK_DAYS + TARGET_HORIZON + 1
if len(trading_dates) < required_dates:
    raise ValueError(f"Need at least {required_dates} trading dates, found {len(trading_dates)}")

feature_as_of = trading_dates[-TARGET_HORIZON - 1]
evaluation_end = trading_dates[-1]
universe_start = trading_dates[-TARGET_HORIZON - LOOKBACK_DAYS - 1]

# 显示文字：已载入 `{prices['symbol'].n_unique():,}` 个代码的 `{prices.height:,}` 行数据
print(f"Loaded {prices.height:,} rows for {prices['symbol'].n_unique():,} symbols")
# 显示文字：特征截至日期：`{feature_as_of}`
print(f"Feature as-of date: {feature_as_of}")
# 显示文字：目标窗口：`{trading_dates[-TARGET_HORIZON]}` 至 `{evaluation_end}`
print(f"Target window: {trading_dates[-TARGET_HORIZON]} to {evaluation_end}")

# %%
universe_history = prices.filter(
    pl.col("timestamp").is_between(universe_start, feature_as_of, closed="both")
)
liquidity_ranking = (
    universe_history.group_by("symbol")
    .agg(
        pl.col("dollar_volume").mean().alias("average_dollar_volume"),
        pl.col("adj_close").count().alias("observations"),
        pl.col("timestamp").max().alias("last_observation"),
    )
    .filter(
        (pl.col("observations") >= LOOKBACK_DAYS) & (pl.col("last_observation") == feature_as_of)
    )
    .sort("average_dollar_volume", descending=True)
)

# %% [markdown]
# 要求两个端点都有观测，以形成这组回顾性评估样本。因为连接操作不保证输入顺序，所以连接后重新排序，保留目标期前的流动性排名。

# %%
endpoint_complete_symbols = (
    prices.filter(pl.col("timestamp").is_in([feature_as_of, evaluation_end]))
    .group_by("symbol")
    .agg(pl.col("timestamp").n_unique().alias("endpoint_count"))
    .filter(pl.col("endpoint_count") == 2)
    .select("symbol")
)
universe = (
    liquidity_ranking.join(endpoint_complete_symbols, on="symbol", how="inner")
    .sort("average_dollar_volume", descending=True)
    .head(N_ASSETS)
)

selected_symbols = universe["symbol"].to_list()
if len(selected_symbols) != N_ASSETS:
    raise ValueError(
        f"Requested {N_ASSETS} endpoint-complete eligible symbols, found {len(selected_symbols)}"
    )

selected_prices = prices.filter(pl.col("symbol").is_in(selected_symbols))
# 显示文字：根据截至 `{feature_as_of}` 的数据排序，选出 `{len(selected_symbols)}` 只有完整端点观测的股票
print(
    f"Selected {len(selected_symbols)} endpoint-complete symbols "
    f"ranked using data through {feature_as_of}"
)
# 显示文字：按目标期前流动性排名靠前的证券代码：`{selected_symbols[:10]}`
print(f"Leading symbols by pre-target liquidity: {selected_symbols[:10]}")

# %% [markdown]
# <a id="2-build-the-pre-target-correlation-graph"></a>
#
# ## 2. 构建目标期前的相关图
#
# 以相关系数绝对值决定邻接关系，因此强负相关与强正相关都能产生一条边。该图是特征日已经可用的输入，不使用目标窗口内的任何收益率。

# %%
returns = (
    selected_prices.filter(pl.col("timestamp") <= feature_as_of)
    .sort(["symbol", "timestamp"])
    .with_columns(
        (pl.col("adj_close") / pl.col("adj_close").shift(1).over("symbol") - 1).alias("return")
    )
)
returns_wide = (
    returns.pivot(on="symbol", index="timestamp", values="return")
    .sort("timestamp")
    .tail(LOOKBACK_DAYS)
)

symbol_order = [column for column in returns_wide.columns if column != "timestamp"]
returns_matrix = returns_wide.select(symbol_order).to_numpy()
column_means = np.nanmean(returns_matrix, axis=0)
returns_matrix = np.where(np.isnan(returns_matrix), column_means, returns_matrix)

correlation_matrix = np.corrcoef(returns_matrix.T)
adjacency = (np.abs(correlation_matrix) > CORRELATION_THRESHOLD).astype(np.float32)
np.fill_diagonal(adjacency, 0)

n_edges = int(adjacency.sum() // 2)
possible_edges = len(symbol_order) * (len(symbol_order) - 1) / 2
graph_density = n_edges / possible_edges
degrees = adjacency.sum(axis=1)
corr_values = correlation_matrix[np.triu_indices(len(symbol_order), k=1)]

isolated_nodes = int((degrees == 0).sum())
# 显示文字：收益率矩阵：`{returns_matrix.shape}`
print(f"Returns matrix: {returns_matrix.shape}")
# 显示文字：图：`{n_edges:,}` 条边，密度 `{graph_density:.2%}`
print(f"Graph: {n_edges:,} edges, {graph_density:.2%} density")
# 显示文字：节点度数的中位数：`{np.median(degrees):.0f}`
print(f"Median degree: {np.median(degrees):.0f}")
# 显示文字：没有连接边的股票：`{len(symbol_order)}` 只中的 `{isolated_nodes}` 只（`{isolated_nodes / len(symbol_order):.0%}`）
print(
    f"Stocks with no edge: {isolated_nodes} of {len(symbol_order)} "
    f"({isolated_nodes / len(symbol_order):.0%})"
)

# %% [markdown]
# <a id="3-construct-node-features-and-the-forward-target"></a>
#
# ## 3. 构建节点特征与前瞻目标
#
# 每个节点加入截至特征日计算的动量、波动率、均值回归和趋势特征。目标为从特征日收盘至 21 个交易日评估窗口末日收盘的收益率。

# %% [markdown]
# 用一个辅助函数集中处理目标期前的八项变换，使其信息边界清楚可见。


# %%
def build_node_feature_row(history: pl.DataFrame, symbol: str) -> list[float]:
    # 中文说明
    # 用截至组合形成时可获得的观测计算单只股票的特征。
    """Compute one stock's features from observations available by formation."""
    closes = history["adj_close"].to_numpy()
    return_values = (
        history.with_columns(
            (pl.col("adj_close") / pl.col("adj_close").shift(1) - 1).alias("return")
        )["return"]
        .drop_nulls()
        .to_numpy()
    )

    if len(closes) < 126 or len(return_values) < 63:
        raise ValueError(f"Insufficient feature history for {symbol}")

    moving_average_20 = np.mean(closes[-20:])
    moving_average_50 = np.mean(closes[-50:])
    return [
        closes[-1] / closes[-21] - 1,
        closes[-1] / closes[-63] - 1,
        closes[-1] / closes[-126] - 1,
        np.std(return_values[-21:]) * np.sqrt(252),
        np.std(return_values[-63:]) * np.sqrt(252),
        (closes[-1] - moving_average_20) / (np.std(closes[-20:]) + 1e-8),
        np.polyfit(np.arange(20), return_values[-20:], 1)[0] * 252,
        moving_average_20 / moving_average_50,
    ]


# %% [markdown]
# 前瞻目标只取明确列出的两个端点，从不进入图表示的训练。


# %%
def compute_forward_return(
    symbol_prices: pl.DataFrame,
    feature_date: date,
    target_end: date,
) -> float:
    # 中文说明
    # 计算跨越目标期限的收盘至收盘收益率。
    """Compute the close-to-close return across the target horizon."""
    start_close = symbol_prices.filter(pl.col("timestamp") == feature_date)["adj_close"]
    end_close = symbol_prices.filter(pl.col("timestamp") == target_end)["adj_close"]
    if len(start_close) != 1 or len(end_close) != 1:
        raise ValueError("Missing target-window endpoint")
    return float(end_close[0] / start_close[0] - 1)


# %% [markdown]
# 按证券代码顺序分别调用这两个辅助函数，使图的行、表格特征和前瞻标签始终对齐。

# %%
feature_rows: list[list[float]] = []
target_values: list[float] = []

for symbol in symbol_order:
    symbol_prices = selected_prices.filter(pl.col("symbol") == symbol).sort("timestamp")
    history = symbol_prices.filter(pl.col("timestamp") <= feature_as_of)
    feature_rows.append(build_node_feature_row(history, symbol))
    target_values.append(compute_forward_return(symbol_prices, feature_as_of, evaluation_end))

node_features = np.nan_to_num(np.asarray(feature_rows), nan=0.0, posinf=0.0, neginf=0.0)
target = np.asarray(target_values)
feature_names = [
    "mom_1m",
    "mom_3m",
    "mom_6m",
    "vol_1m",
    "vol_3m",
    "price_zscore",
    "return_trend",
    "ma_ratio",
]

# 显示文字：节点特征矩阵：`{node_features.shape}`
print(f"Node feature matrix: {node_features.shape}")
# 显示文字：目标值范围：[`{target.min():.3f}`, `{target.max():.3f}`]
print(f"Target range: [{target.min():.3f}, {target.max():.3f}]")

# %% [markdown]
# <a id="4-train-graph-embeddings-inside-each-fold"></a>
#
# ## 4. 在每一折内部训练图嵌入
#
# 对这个 200 节点的教学示例，稠密图注意力自编码器已足够，而且无需其他图库即可直接在 CUDA 上运行。在每一折中：
#
# 1. 特征标准化仅用训练股票拟合。
# 2. 编码器只在训练节点诱导的子图上训练，不使用收益标签。
# 3. 用训练好的编码器映射完整的目标期前图，进行直推式推断（transductive inference）。
# 4. 岭回归模型在完全相同的训练股票上拟合，再预测完全相同的留出股票。
#
# 直推式推断可以使用所有股票在目标期开始前的特征与边。但训练中绝不使用任何留出股票的前瞻收益标签。

# %% [markdown]
# 标准化器提供其学得的矩统计量，以便独立检验特征与嵌入各自的信息边界。


# %%
def fit_train_scaler(
    values: np.ndarray,
    train_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # 中文说明
    # 只根据训练行学习均值、尺度，再用它们标准化全部行。
    """Standardize all rows using moments learned from training rows only."""
    train_mean = values[train_indices].mean(axis=0)
    train_scale = values[train_indices].std(axis=0) + 1e-8
    return (values - train_mean) / train_scale, train_mean, train_scale


# %%
class DenseGATAutoencoder(nn.Module):
    # 中文说明
    # 单头图注意力编码器，同时重建特征与边。
    """Single-head graph-attention encoder with feature and edge reconstruction."""

    def __init__(self, input_dim: int, embedding_dim: int):
        super().__init__()
        self.projection = nn.Linear(input_dim, embedding_dim, bias=False)
        self.attention_source = nn.Parameter(torch.empty(embedding_dim))
        self.attention_target = nn.Parameter(torch.empty(embedding_dim))
        self.decoder = nn.Linear(embedding_dim, input_dim)
        self.activation = nn.LeakyReLU(negative_slope=0.2)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.projection.weight)
        nn.init.xavier_uniform_(self.decoder.weight)
        nn.init.zeros_(self.decoder.bias)
        nn.init.normal_(self.attention_source, std=0.1)
        nn.init.normal_(self.attention_target, std=0.1)

    def encode(self, features: torch.Tensor, graph: torch.Tensor) -> torch.Tensor:
        projected = self.projection(features)
        source_scores = projected @ self.attention_source
        target_scores = projected @ self.attention_target
        attention_logits = self.activation(source_scores[:, None] + target_scores[None, :])
        mask = graph.bool() | torch.eye(graph.shape[0], device=graph.device, dtype=torch.bool)
        attention_logits = attention_logits.masked_fill(
            ~mask, torch.finfo(attention_logits.dtype).min
        )
        attention = torch.softmax(attention_logits, dim=1)
        return attention @ projected

    def forward(
        self, features: torch.Tensor, graph: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        embeddings = self.encode(features, graph)
        reconstructed_features = self.decoder(embeddings)
        edge_logits = embeddings @ embeddings.T
        return reconstructed_features, edge_logits


# %% [markdown]
# 边与非边的不平衡程度从训练节点诱导的邻接矩阵获得。因此生成的损失对象不会查看任何留出节点或留出边。


# %%
def build_graph_losses(
    train_graph: torch.Tensor,
) -> tuple[torch.Tensor, nn.BCEWithLogitsLoss, nn.MSELoss]:
    # 中文说明
    # 为一个训练子图构建特征重建损失与边重建损失。
    """Build feature and edge reconstruction losses for one training subgraph."""
    edge_target = train_graph.clone()
    edge_target.fill_diagonal_(1)
    positive_edges = edge_target.sum().clamp_min(1)
    negative_edges = edge_target.numel() - positive_edges
    edge_loss = nn.BCEWithLogitsLoss(pos_weight=negative_edges / positive_edges)
    return edge_target, edge_loss, nn.MSELoss()


# %% [markdown]
# 每一折都在本折诱导的子图上从头训练编码器，再将学得的权重应用于完整的目标期前图，进行直推式推断。


# %%
def fit_graph_embeddings(
    features: np.ndarray,
    graph: np.ndarray,
    train_indices: np.ndarray,
    fold_seed: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    # 中文说明
    # 拟合本折自己的图自编码器，返回标准化后的特征与图嵌入。
    """Fit a fold-local graph autoencoder and return scaled features and embeddings."""
    scaled_features, _, _ = fit_train_scaler(features, train_indices)

    torch.manual_seed(fold_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(fold_seed)

    feature_tensor = torch.tensor(scaled_features, dtype=torch.float32, device=DEVICE)
    graph_tensor = torch.tensor(graph, dtype=torch.float32, device=DEVICE)
    train_tensor = torch.tensor(train_indices, dtype=torch.long, device=DEVICE)
    train_features = feature_tensor[train_tensor]
    train_graph = graph_tensor[train_tensor][:, train_tensor]

    model = DenseGATAutoencoder(features.shape[1], EMBEDDING_DIM).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)
    edge_target, edge_loss_fn, feature_loss_fn = build_graph_losses(train_graph)

    final_loss = float("nan")
    model.train()
    for _ in range(GNN_EPOCHS):
        optimizer.zero_grad()
        reconstructed_features, edge_logits = model(train_features, train_graph)
        loss = feature_loss_fn(reconstructed_features, train_features)
        loss = loss + 0.1 * edge_loss_fn(edge_logits, edge_target)
        loss.backward()
        optimizer.step()
        final_loss = float(loss.detach().cpu())

    model.eval()
    with torch.no_grad():
        embeddings = model.encode(feature_tensor, graph_tensor).cpu().numpy()

    return scaled_features, embeddings, final_loss


# %% [markdown]
# 用 Spearman IC 衡量各个留出股票折内预测排序与真实排序的一致程度。


# %%
def compute_ic(predictions: np.ndarray, actuals: np.ndarray) -> float:
    # 中文说明
    # 返回横截面 Spearman 秩相关系数。
    """Return cross-sectional Spearman rank correlation."""
    if len(predictions) < 10:
        raise ValueError("Information coefficient requires at least 10 observations")
    result = stats.spearmanr(predictions, actuals)
    return float(result.statistic)


# %% [markdown]
# 岭回归只在训练折内估计目标均值与模型权重。


# %%
def ridge_predict(
    train_features: np.ndarray,
    train_target: np.ndarray,
    test_features: np.ndarray,
    penalty: float = 0.1,
) -> tuple[np.ndarray, np.ndarray]:
    # 中文说明
    # 拟合岭回归，对均值项不施加惩罚，然后对留出观测作预测。
    """Fit ridge with an unpenalized mean and predict held-out observations."""
    target_mean = train_target.mean()
    gram = train_features.T @ train_features
    weights = np.linalg.solve(
        gram + penalty * np.eye(train_features.shape[1]),
        train_features.T @ (train_target - target_mean),
    )
    return target_mean + test_features @ weights, weights


# %% [markdown]
# 单折评估将可独立测试的标准化、图训练、岭回归与 IC 计算组合起来，保留各步骤原有的数值定义。


# %%
def evaluate_fold(
    fold: int,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
) -> dict[str, float | int]:
    # 中文说明
    # 在一折留出股票上评估表格模型与混合模型。
    """Evaluate tabular and hybrid models on one held-out-stock fold."""
    scaled_features, embeddings, graph_loss = fit_graph_embeddings(
        node_features,
        adjacency,
        train_idx,
        SEED + fold,
    )
    scaled_embeddings, _, _ = fit_train_scaler(embeddings, train_idx)
    hybrid_features = np.column_stack([scaled_features, scaled_embeddings])

    tabular_prediction, _ = ridge_predict(
        scaled_features[train_idx], target[train_idx], scaled_features[test_idx]
    )
    hybrid_prediction, _ = ridge_predict(
        hybrid_features[train_idx], target[train_idx], hybrid_features[test_idx]
    )
    tabular_ic = compute_ic(tabular_prediction, target[test_idx])
    hybrid_ic = compute_ic(hybrid_prediction, target[test_idx])
    return {
        "fold": fold,
        "held_out_stocks": len(test_idx),
        "tabular_ic": tabular_ic,
        "hybrid_ic": hybrid_ic,
        "hybrid_minus_tabular": hybrid_ic - tabular_ic,
        "graph_training_loss": graph_loss,
    }


# %% [markdown]
# <a id="5-paired-held-out-stock-ablation"></a>
#
# ## 5. 在留出股票上作配对消融

# %%
splitter = KFold(n_splits=5, shuffle=True, random_state=SEED)
fold_rows: list[dict[str, float | int]] = []

for fold, (train_idx, test_idx) in enumerate(splitter.split(node_features), start=1):
    fold_row = evaluate_fold(fold, train_idx, test_idx)
    fold_rows.append(fold_row)
    # 显示文字：第 `{fold}` 折：表格模型 IC=`{fold_row['tabular_ic']:+.3f}`，混合模型 IC=`{fold_row['hybrid_ic']:+.3f}`，差值=`{fold_row['hybrid_minus_tabular']:+.3f}`，图模型损失=`{fold_row['graph_training_loss']:.4f}`
    print(
        f"Fold {fold}: tabular IC={fold_row['tabular_ic']:+.3f}, "
        f"hybrid IC={fold_row['hybrid_ic']:+.3f}, "
        f"delta={fold_row['hybrid_minus_tabular']:+.3f}, "
        f"graph loss={fold_row['graph_training_loss']:.4f}"
    )

fold_results = pl.DataFrame(fold_rows)
tabular_ic_mean = float(fold_results["tabular_ic"].mean())
hybrid_ic_mean = float(fold_results["hybrid_ic"].mean())
mean_ic_delta = float(fold_results["hybrid_minus_tabular"].mean())

# 离散程度仅供描述。这些折共享部分训练股票，且在同一收益窗口内对彼此相关的股票评分，因此不能视为相互独立的重复试验。
fold_deltas = fold_results["hybrid_minus_tabular"].to_numpy()
delta_sd = float(np.std(fold_deltas, ddof=1))
folds_favouring_hybrid = int((fold_deltas > 0).sum())
largest_adverse = float(fold_deltas.min())
largest_favourable = float(fold_deltas.max())

# 显示文字：表格模型平均 IC：`{tabular_ic_mean:+.3f}`
print(f"\nMean tabular IC: {tabular_ic_mean:+.3f}")
# 显示文字：混合模型平均 IC：`{hybrid_ic_mean:+.3f}`
print(f"Mean hybrid IC: {hybrid_ic_mean:+.3f}")
# 显示文字：配对差值均值：`{mean_ic_delta:+.3f}`
print(f"Mean paired delta: {mean_ic_delta:+.3f}")
# 显示文字：各折差值的离散程度：标准差 `{delta_sd:.3f}`，范围 `{largest_adverse:+.3f}` 至 `{largest_favourable:+.3f}`
print(
    f"Per-fold delta spread: sd {delta_sd:.3f}, range {largest_adverse:+.3f} to "
    f"{largest_favourable:+.3f}"
)
# 显示文字：混合模型占优的折数：`{len(fold_deltas)}` 折中有 `{folds_favouring_hybrid}` 折；差值均值距离零 `{abs(mean_ic_delta) / delta_sd:.2f}` 个标准差
print(
    f"Folds favouring the hybrid: {folds_favouring_hybrid} of {len(fold_deltas)}; "
    f"the mean is {abs(mean_ic_delta) / delta_sd:.2f} standard deviations from zero"
)
fold_results

# %% [markdown]
# 五折划分的是股票，并未划分时间。各折的 IC 描述同一前瞻收益窗口内不同留出股票子集的稳定性。配对差值只回答一个狭窄的问题：这些训练出来的图嵌入是否改善了这个模型在这批样本上的表现。它不能证明 GNN 普遍改善或损害股票预测。
#
# 只看均值同样会误读结果。各折差值的方向不一致，负面变化最大的一折，其幅度比其余折合计还大，而均值只占折间差异的一小部分。如果只展示均值，读者可能把一个略小于零的数字误认为存在微弱负面效应。实际实验甚至无法确定效应方向，因此这里在均值旁打印离散程度，图中也分别绘出五条线，不用一个汇总标记代替。
#
# 这里的分散程度只有描述意义，没有被转换成置信结论。这些折共享训练股票，还在同一收益窗口对相互关联的股票评分；若把五个配对差值当成独立重复试验，反而会低估不确定性。

# %% [markdown]
# 各折的直接标签之间保留最小垂直间距。两个混合模型 IC 值十分接近时，用引导线表示标签究竟对应哪个端点。


# %%
def spread_label_positions(values: np.ndarray, minimum_gap: float) -> np.ndarray:
    # 中文说明
    # 在维持原有纵向顺序的同时，拉开排好序的标签位置。
    """Spread sorted label positions while preserving their vertical order."""
    positions = values.astype(float).copy()
    order = np.argsort(positions)
    for rank in range(1, len(order)):
        lower = order[rank - 1]
        current = order[rank]
        positions[current] = max(positions[current], positions[lower] + minimum_gap)
    return positions


# %% [markdown]
# 第一个绘图单元绘出每折的配对结果，并为混合模型端点加上防止重叠的直接标签。

# %%
tabular_fold_ic = fold_results["tabular_ic"].to_numpy()
hybrid_fold_ic = fold_results["hybrid_ic"].to_numpy()
hybrid_label_y = spread_label_positions(hybrid_fold_ic, minimum_gap=0.018)

fig, ax = plt.subplots(figsize=(8.5, 5.2), layout="constrained")
for fold_index, (tabular_ic, hybrid_ic, label_y) in enumerate(
    zip(tabular_fold_ic, hybrid_fold_ic, hybrid_label_y, strict=True), start=1
):
    ax.plot(
        [0, 1],
        [tabular_ic, hybrid_ic],
        color=COLORS["neutral"],
        alpha=0.55,
        linewidth=1.2,
    )
    ax.scatter(
        [0, 1],
        [tabular_ic, hybrid_ic],
        color=[COLORS["blue"], COLORS["amber"]],
        s=45,
        zorder=3,
    )
    ax.annotate(
        f"F{fold_index}",
        xy=(1, hybrid_ic),
        xytext=(1.04, label_y),
        textcoords="data",
        arrowprops={"arrowstyle": "-", "color": COLORS["neutral"], "linewidth": 0.7},
        annotation_clip=False,
        fontsize=8,
        color=COLORS["neutral"],
        va="center",
    )
plt.close(fig)

# %% [markdown]
# 第二个绘图单元添加各折均值、参考线、结果注释和面向读者的标签。

# %%
# 显示文字：各折均值
ax.scatter(
    [0, 1],
    [tabular_ic_mean, hybrid_ic_mean],
    marker="D",
    s=95,
    color=[COLORS["blue"], COLORS["amber"]],
    edgecolor="white",
    linewidth=0.8,
    zorder=4,
    label="Fold mean",
)
ax.axhline(0, color=COLORS["neutral"], linewidth=0.8)
ax.set_xticks([0, 1], ["Tabular", "Tabular + graph embeddings"])
# 显示文字：留出股票 IC（Spearman）
ax.set_ylabel("Held-out-stock IC (Spearman)")
# 显示文字：留出股票 IC：表格特征与表格加图嵌入的对照
ax.set_title("Held-out-stock IC, tabular against tabular plus graph")
# 显示文字：配对差值均值 `{mean_ic_delta:+.3f}`，各折范围 `{largest_adverse:+.3f}` 至 `{largest_favourable:+.3f}`
ax.text(
    0.02,
    0.02,
    f"Mean paired delta {mean_ic_delta:+.3f}, fold spread {largest_adverse:+.3f} "
    f"to {largest_favourable:+.3f}",
    transform=ax.transAxes,
    color=COLORS["neutral"],
)
ax.legend(frameon=False, loc="upper left")
# 显示文字：两列坡度图，左列为表格模型，右列为表格加图嵌入的模型，每折以一条线连接两端。`{len(fold_deltas)}` 条线中，有 `{folds_favouring_hybrid}` 条右端更高，`{len(fold_deltas) - folds_favouring_hybrid}` 条更低。单折最大差距为 `{abs(largest_adverse):.3f}` 个 IC 单位，出现在一条向下的线上。两个彼此很近的菱形表示各折均值。
show_with_alt(
    fig,
    f"A slope chart with two columns, tabular on the left and tabular plus graph "
    f"embeddings on the right, joined by one line per fold. "
    f"{folds_favouring_hybrid} of {len(fold_deltas)} lines end higher on the right "
    f"and {len(fold_deltas) - folds_favouring_hybrid} end lower, the widest single "
    f"gap being {abs(largest_adverse):.3f} of IC on a line that ends lower. The two "
    f"diamonds mark the fold means, which sit close together.",
)

# %% [markdown]
# <a id="6-inspect-the-graph-input"></a>
#
# ## 6. 检查图输入
#
# 展示分布比画出 200 个节点交缠成团的网络更易阅读。左图显示哪些相关系数越过建边阈值，右图显示这些边在不同股票间的分布有多不均匀。
#
# 节点度数直方图的左尾揭示了这次消融的一个效果上限。一只股票若没有边，就没有邻居可供聚合，它的图嵌入只包含经编码器变换的自身特征。因此混合模型并未看到超出表格模型原始信息以外的东西。上面打印的数值说明有多大比例的股票处于这种情况，而阈值决定了这个比例。提高阈值会孤立更多股票，降低阈值又会让边不再代表强联动。

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
axes[0].hist(corr_values, bins=35, color=COLORS["blue"], alpha=0.85)
axes[0].axvline(CORRELATION_THRESHOLD, color=COLORS["amber"], linestyle="--", linewidth=1.5)
axes[0].axvline(-CORRELATION_THRESHOLD, color=COLORS["amber"], linestyle="--", linewidth=1.5)
# 显示文字：两两收益相关系数
axes[0].set_xlabel("Pairwise return correlation")
# 显示文字：股票配对数
axes[0].set_ylabel("Stock pairs")
# 显示文字：只有强联动才形成一条边
axes[0].set_title("Only strong co-movement becomes an edge")

axes[1].hist(degrees, bins=25, color=COLORS["blue"], alpha=0.85)
axes[1].axvline(np.median(degrees), color=COLORS["amber"], linestyle="--", linewidth=1.5)
# 显示文字：节点度数
axes[1].set_xlabel("Node degree")
axes[1].set_ylabel("Stocks")
# 显示文字：投资范围内各股票的连接程度不一
axes[1].set_title("Connectivity varies across the universe")
# 显示文字：用于训练编码器的相关图
fig.suptitle("The correlation graph the encoder is trained on")
# 显示文字：两张直方图。左图对 `{len(corr_values):,}` 个两两收益相关系数分箱，两条虚线位于正、负 `{CORRELATION_THRESHOLD:.2f}` 的建边阈值处，标出被保留为边的两端尾部。右图对 `{len(degrees)}` 只股票的节点度数分箱，虚线位于中位数 `{np.median(degrees):.0f}`。
show_with_alt(
    fig,
    f"Two histograms. The left one bins the {len(corr_values):,} pairwise return "
    f"correlations, with dashed lines at plus and minus the "
    f"{CORRELATION_THRESHOLD:.2f} edge threshold marking the tails that become "
    f"edges. The right one bins node degree across {len(degrees)} stocks, with a "
    f"dashed line at the median of {np.median(degrees):.0f}.",
)

# %% [markdown]
# <a id="7-verification-and-chapter-impact-summary"></a>
#
# ## 7. 验证与对教材结论的影响

# %%
assert universe["last_observation"].max() == feature_as_of
assert set(selected_symbols).issubset(set(endpoint_complete_symbols["symbol"].to_list()))
assert returns_wide["timestamp"].max() == feature_as_of
assert np.isfinite(node_features).all()
assert np.isfinite(target).all()
assert fold_results["held_out_stocks"].sum() == len(symbol_order)
assert fold_results["fold"].n_unique() == 5

results = pl.DataFrame(
    {
        "metric": [
            "feature as-of",
            "target end",
            "assets",
            "graph edges",
            "graph density",
            "graph encoder device",
            "mean tabular IC",
            "mean hybrid IC",
            "mean paired IC delta",
        ],
        "value": [
            str(feature_as_of),
            str(evaluation_end),
            str(len(symbol_order)),
            str(n_edges),
            f"{graph_density:.2%}",
            str(DEVICE),
            f"{tabular_ic_mean:+.4f}",
            f"{hybrid_ic_mean:+.4f}",
            f"{mean_ic_delta:+.4f}",
        ],
    }
)
results

# %% [markdown]
# 已定稿的教材正文引用了较早版本的结果：当时使用全样本流动性选择股票、在交叉验证前先标准化，并把随机初始化的投影当作 GNN 嵌入。那些数字与本次修正实验不可直接比较，应明确记录为教材与代码之间的差异。
#
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **表示需要经过训练**：随机图投影不能当作学得的 GNN 嵌入。
# 2. **在折内拟合预处理**：即使只是横截面标准化，也可能泄露留出数据。
# 3. **按目标期前的信息选取投资范围**：不能让未来流动性决定今天哪些资产可投资。
# 4. **报告各折差值的分布，不能只报均值**：本例各折符号不同，均值只占折间离散程度的一小部分。即使仅就本样本，实验也无法确定效应方向。离散程度仅供描述，共享训练股票的折不能作为相互独立的重复试验。
# 5. **限定消融结论的范围**：一个目标窗口内的五个股票折，不能说明 GNN 在其他市场和时期是否有用。
