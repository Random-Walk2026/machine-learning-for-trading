# 中文说明
# 第 13 章笔记本使用的多资产深度学习工具。
#
# 本模块提供以下标准函数：
# - 通过 load_modeling_dataset() 载入案例数据（第 11 章及后续章节共用的 API）。
# - 为 RNN、Transformer、CNN 等模型构建序列。
# - 使用早停法训练模型（多篇笔记本共用）。
# - 按时间构建交叉验证折。
# - 输出标准格式的预测结果。
#
# 使用示例：
#     from dl_sequences import (
#         # 载入数据（对 utils/modeling.py 的轻量封装）
#         load_dl_dataset,
#         # 创建序列
#         create_sequences_multi_asset,
#         create_patched_sequences_multi_asset,
#         # 训练模型
#         train_model,
#         # 交叉验证
#         create_sequence_folds,
#         create_expanding_folds,
#         create_train_val_split,
#         # 预测
#         make_predictions_df,
#         save_predictions,
#     )
#
# 数据集标识：
#     可以使用标准案例 ID（etfs、crypto_perps_funding）或简短别名（crypto、etf）。
#     映射关系见 DATASET_ALIASES。
"""Multi-asset DL utilities for Chapter 13 notebooks.

This module provides canonical functions for:
- Loading case study data via load_modeling_dataset() (the shared Ch11+ API)
- Creating sequences for RNN/Transformer/CNN models
- Training models with early stopping (shared across notebooks)
- Creating time-based cross-validation folds
- Standardized prediction output

Usage:
    from dl_sequences import (
        # Data loading (thin wrapper around utils/modeling.py)
        load_dl_dataset,
        # Sequence creation
        create_sequences_multi_asset,
        create_patched_sequences_multi_asset,
        # Training
        train_model,
        # Cross-validation
        create_sequence_folds,
        create_expanding_folds,
        create_train_val_split,
        # Predictions
        make_predictions_df,
        save_predictions,
    )

Dataset IDs:
    Use canonical case study IDs (etfs, crypto_perps_funding) or short aliases (crypto, etf).
    See DATASET_ALIASES for the mapping.
"""

from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from utils.modeling import ModelingDataset, load_modeling_dataset
from utils.paths import get_case_study_dir

# =============================================================================
# 数据集配置
# =============================================================================

# 标准案例 ID（与 case_studies/ 下的目录名一致）
CANONICAL_DATASET_IDS = {
    "etfs",
    "crypto_perps_funding",
    "nasdaq100_microstructure",
    "cme_futures",
    "us_equities_panel",
    "us_firm_characteristics",
    "fx_pairs",
    "sp500_options",
    "sp500_equity_option_analytics",
}

# 将简短别名和向后兼容的旧 ID 映射为标准 ID
DATASET_ALIASES = {
    # 简短别名
    "crypto": "crypto_perps_funding",
    "etf": "etfs",
    "algoseek": "nasdaq100_microstructure",
    "futures": "cme_futures",
    "wiki": "us_equities_panel",
    "fx": "fx_pairs",
    # 为向后兼容而保留的旧 ID
    "crypto_premium": "crypto_perps_funding",
    "etf_momentum": "etfs",
    "nasdaq100_reversal": "nasdaq100_microstructure",
    "futures_carry": "cme_futures",
    "us_factors": "us_equities_panel",
    "fx_momentum": "fx_pairs",
}

# 各数据集的默认主标签
DEFAULT_LABELS = {
    "etfs": "fwd_ret_21d",
    "crypto_perps_funding": "fwd_ret_8h",
    "nasdaq100_microstructure": "fwd_ret_15m",
    "cme_futures": "fwd_ret_5d",
    "us_equities_panel": "fwd_ret_1d",
    "us_firm_characteristics": "fwd_ret_1m",
    "fx_pairs": "fwd_ret_1d",
    "sp500_options": "fwd_ret_dh_10d",
    "sp500_equity_option_analytics": "fwd_ret_5d",
}


def resolve_dataset_id(dataset: str) -> str:
    # 中文说明
    # 将数据集名称解析为标准案例 ID。
    #
    # 参数：
    #     dataset：标准 ID（如 'crypto_perps_funding'）、简短别名（如 'crypto'），或用于向后兼容的旧 ID（如 'crypto_premium'）。
    #
    # 返回值：
    #     标准案例 ID。
    """Resolve a dataset name to its canonical case study ID.

    Args:
        dataset: Canonical ID (e.g., 'crypto_perps_funding'),
                 short alias (e.g., 'crypto'), or
                 old ID (e.g., 'crypto_premium') for backward compatibility.

    Returns:
        Canonical case study ID
    """
    if dataset in CANONICAL_DATASET_IDS:
        return dataset
    if dataset in DATASET_ALIASES:
        return DATASET_ALIASES[dataset]
    raise ValueError(
        f"Unknown dataset: {dataset!r}. "
        f"Valid IDs: {sorted(CANONICAL_DATASET_IDS)}. "
        f"Valid aliases: {sorted(DATASET_ALIASES.keys())}"
    )


# =============================================================================
# 数据载入（委托给 utils/modeling.py）
# =============================================================================


def load_dl_dataset(
    dataset: str,
    label: str | None = None,
    max_symbols: int = 0,
) -> ModelingDataset:
    # 中文说明
    # 为深度学习笔记本载入建模数据集。
    #
    # 对 load_modeling_dataset() 的轻量封装，提供以下功能：
    # - 解析简短别名（如 'crypto' → 'crypto_perps_funding'）。
    # - 未指定标签时采用主标签。
    #
    # 参数：
    #     dataset：数据集名称（标准 ID 或别名）。
    #     label：标签文件的文件名主体（如 'fwd_ret_8h'）。None 表示使用主标签。
    #     max_symbols：为加快开发而限制标的数，0 表示全部。
    #
    # 返回值：
    #     ModelingDataset，含 .dataset、.feature_names、.label_col、
    #     .date_col、.entity_cols、.splits 等属性。
    """Load a modeling dataset for DL notebooks.

    Thin wrapper around load_modeling_dataset() that:
    - Resolves short aliases (e.g., 'crypto' → 'crypto_perps_funding')
    - Defaults to the primary label if none specified

    Args:
        dataset: Dataset name (canonical ID or alias)
        label: Label file stem (e.g., 'fwd_ret_8h'). None = primary label.
        max_symbols: Universe reduction for fast development. 0 = all.

    Returns:
        ModelingDataset with .dataset, .feature_names, .label_col,
        .date_col, .entity_cols, .splits, etc.
    """
    dataset_id = resolve_dataset_id(dataset)
    if label is None:
        label = DEFAULT_LABELS[dataset_id]

    mds = load_modeling_dataset(dataset_id, label, max_symbols=max_symbols)

    n_entities = mds.dataset[mds.entity_cols[0]].n_unique() if mds.entity_cols else 0
    # 显示文字：已载入 `{dataset_id}`：`{len(mds.dataset):,}` 行，`{len(mds.feature_names)}` 个特征，`{n_entities}` 个实体，标签=`{mds.label_col}`
    print(
        f"Loaded {dataset_id}: {len(mds.dataset):,} rows, "
        f"{len(mds.feature_names)} features, "
        f"{n_entities} entities, label={mds.label_col}"
    )
    return mds


# =============================================================================
# 为 RNN、Transformer 等模型创建序列
# =============================================================================


def create_sequences_multi_asset(
    df: pl.DataFrame,
    feature_cols: list[str],
    target_col: str,
    lookback: int,
    timestamp_col: str = "timestamp",
    symbol_col: str = "symbol",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # 中文说明
    # 为多资产学习创建序列，并保留标的身份。
    #
    # 分别为每个标的创建滑动窗口序列，再把它们合并，同时保留标识。每个窗口包含截至目标所在日期那一行（含该行）的 `lookback` 行。
    #
    # 参数：
    #     df：包含特征、目标、标准时间列和资产列的 DataFrame。
    #     feature_cols：特征列名列表。
    #     target_col：目标列名。
    #     lookback：每个序列包含的时间步数。
    #     timestamp_col：日期或时间戳列名。
    #     symbol_col：资产列名。
    #
    # 返回值：
    #     元组 (X, y, timestamps, symbols)，其中：
    #     - X：形状为 (n_samples, lookback, n_features) 的 np.ndarray。
    #     - y：形状为 (n_samples,) 的 np.ndarray。
    #     - timestamps：包含每个样本时间戳的 np.ndarray。
    #     - symbols：包含每个样本标的名称的 np.ndarray。
    """Create sequences WITH symbol tracking for multi-asset learning.

    Creates sliding window sequences from each symbol independently,
    then pools them together while preserving symbol identity. Each window is the
    `lookback` rows ending on the row the target is dated, inclusive.

    Args:
        df: DataFrame with features, target, canonical time column, and asset
        feature_cols: List of feature column names
        target_col: Name of target column
        lookback: Number of timesteps in each sequence
        timestamp_col: Name of date/timestamp column
        symbol_col: Name of asset column

    Returns:
        Tuple of (X, y, timestamps, symbols):
        - X: np.ndarray of shape (n_samples, lookback, n_features)
        - y: np.ndarray of shape (n_samples,)
        - timestamps: np.ndarray of timestamps for each sample
        - symbols: np.ndarray of symbol names for each sample
    """
    X_list: list[np.ndarray] = []
    y_list: list[float] = []
    dates_list: list[Any] = []
    symbols_list: list[str] = []

    # 还要用 sorted()，因为 Polars 的 unique() 不保证排序，各次运行返回顺序不同。合并后的行顺序因而不同，进而改变小批次的样本组成，即使所有种子都固定，训练也无法复现。
    symbols = sorted(df.select(symbol_col).unique().to_series().to_list())

    for symbol in symbols:
        sym_df = df.filter(pl.col(symbol_col) == symbol).sort(timestamp_col)

        # 一个窗口含 lookback 行：从第 0 行到第 lookback - 1 行，窗口终点为第 lookback - 1 行。
        if len(sym_df) < lookback:
            continue

        features = sym_df.select(feature_cols).to_numpy()
        targets = sym_df[target_col].to_numpy()
        timestamps = sym_df[timestamp_col].to_numpy()

        # 窗口结束于目标所在行，包含该行。`targets[i]` 是以 i 为日期的远期收益，因此形成预测时，i 时刻的特征已经可知；比较时用的其他模型也使用这些特征：下方岭回归将同一窗口展平，表格模型以第 i 行为输入行，Darts 预测器则以截至 i 的序列为条件。若用 [i - lookback, i) 作为窗口，就变成用截至上一期的特征去预测以 i 为日期的收益。
        for i in range(lookback - 1, len(features)):
            X_list.append(features[i - lookback + 1 : i + 1])
            y_list.append(float(targets[i]))
            dates_list.append(timestamps[i])
            symbols_list.append(symbol)

    if not X_list:
        raise ValueError(f"No sequences created. Check lookback={lookback} vs data size.")

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.float32)
    timestamps_arr = np.array(dates_list)
    symbols_arr = np.array(symbols_list)

    return X, y, timestamps_arr, symbols_arr


def create_patched_sequences_multi_asset(
    df: pl.DataFrame,
    feature_cols: list[str],
    target_col: str,
    lookback: int,
    patch_size: int,
    timestamp_col: str = "timestamp",
    symbol_col: str = "symbol",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # 中文说明
    # 为 Transformer 模型创建分块序列。
    #
    # 分块将连续的时间步组合成词元，作为 Transformer 输入。
    #
    # 参数：
    #     df：包含特征、目标、标准时间列和资产列的 DataFrame。
    #     feature_cols：特征列名列表。
    #     target_col：目标列名。
    #     lookback：每个序列包含的时间步数。
    #     patch_size：每个分块的大小（必须能够整除 lookback）。
    #     timestamp_col：日期或时间戳列名。
    #     symbol_col：资产列名。
    #
    # 返回值：
    #     元组 (X, y, timestamps, symbols)，其中：
    #     - X：形状为 (n_samples, n_patches, patch_size * n_features) 的 np.ndarray。
    #     - y、timestamps、symbols：含义同 create_sequences_multi_asset。
    """Create patched sequences for Transformer models.

    Patching groups consecutive timesteps into tokens for Transformer input.

    Args:
        df: DataFrame with features, target, canonical time column, and asset
        feature_cols: List of feature column names
        target_col: Name of target column
        lookback: Number of timesteps in each sequence
        patch_size: Size of each patch (must divide lookback evenly)
        timestamp_col: Name of date/timestamp column
        symbol_col: Name of asset column

    Returns:
        Tuple of (X, y, timestamps, symbols):
        - X: np.ndarray of shape (n_samples, n_patches, patch_size * n_features)
        - y, timestamps, symbols: as in create_sequences_multi_asset
    """
    if lookback % patch_size != 0:
        raise ValueError(f"lookback ({lookback}) must be divisible by patch_size ({patch_size})")

    X_list: list[np.ndarray] = []
    y_list: list[float] = []
    dates_list: list[Any] = []
    symbols_list: list[str] = []

    symbols = df.select(symbol_col).unique().to_series().to_list()
    n_patches = lookback // patch_size

    for symbol in symbols:
        sym_df = df.filter(pl.col(symbol_col) == symbol).sort(timestamp_col)

        # 一个窗口含 lookback 行：从第 0 行到第 lookback - 1 行，窗口终点为第 lookback - 1 行。
        if len(sym_df) < lookback:
            continue

        features = sym_df.select(feature_cols).to_numpy()
        targets = sym_df[target_col].to_numpy()
        timestamps = sym_df[timestamp_col].to_numpy()

        # 与 create_sequences_multi_asset 的对齐方式一致，窗口结束于第 i 行。
        for i in range(lookback - 1, len(features)):
            seq = features[i - lookback + 1 : i + 1]
            patched = seq.reshape(n_patches, patch_size * len(feature_cols))
            X_list.append(patched)
            y_list.append(float(targets[i]))
            dates_list.append(timestamps[i])
            symbols_list.append(symbol)

    if not X_list:
        raise ValueError(f"No sequences created. Check lookback={lookback} vs data size.")

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.float32)
    timestamps_arr = np.array(dates_list)
    symbols_arr = np.array(symbols_list)

    return X, y, timestamps_arr, symbols_arr


# =============================================================================
# 交叉验证
# =============================================================================


def create_sequence_folds(
    timestamps: np.ndarray,
    mds: ModelingDataset,
) -> list[dict[str, Any]]:
    # 中文说明
    # 按 setup.yaml 的划分为序列数据创建交叉验证折。
    #
    # 使用 create_sequences_multi_asset() 返回的时间戳，将 mds.splits 中的前推验证边界映射到序列数据，确保第 13 章的深度学习模型与第 11、12 章采用完全相同的折边界。
    #
    # 参数：
    #     timestamps：由 create_sequences_multi_asset() 返回的时间戳数组。
    #     mds：ModelingDataset，.splits 含每一折的日期边界。
    #
    # 返回值：
    #     由各折字典构成的列表，每个字典包含 'fold_id'、'train_indices'、'test_indices'。
    """Create CV folds for sequence data using setup.yaml splits.

    Maps walk-forward fold boundaries (from mds.splits) to sequence data
    using the timestamps from create_sequences_multi_asset(). Ensures
    Ch13 DL models use the SAME fold boundaries as Ch11/Ch12.

    Args:
        timestamps: Array of timestamps from create_sequences_multi_asset()
        mds: ModelingDataset with .splits containing fold date boundaries

    Returns:
        List of fold dicts with 'fold_id', 'train_indices', 'test_indices'
    """
    import pandas as pd

    seq_timestamps = pd.to_datetime(timestamps)
    if seq_timestamps.tz is not None:
        seq_timestamps = seq_timestamps.tz_localize(None)

    folds = []
    for split in mds.splits:
        fold_id = split["fold"]
        train_end = pd.Timestamp(split["train_end"])
        val_start = pd.Timestamp(split["val_start"])
        val_end = pd.Timestamp(split["val_end"])
        # 统一时区处理方式，与序列中的时间戳保持一致
        if train_end.tz is not None:
            train_end = train_end.tz_localize(None)
            val_start = val_start.tz_localize(None)
            val_end = val_end.tz_localize(None)

        train_mask = seq_timestamps <= train_end
        test_mask = (seq_timestamps >= val_start) & (seq_timestamps <= val_end)

        train_indices = np.where(train_mask)[0].tolist()
        test_indices = np.where(test_mask)[0].tolist()

        if len(train_indices) < 100 or len(test_indices) < 50:
            continue

        folds.append(
            {
                "fold_id": fold_id,
                "train_indices": train_indices,
                "test_indices": test_indices,
                "train_end": train_end,
                "test_start": val_start,
                "test_end": val_end,
            }
        )

    return folds


def create_expanding_folds(
    n_samples: int,
    n_folds: int = 5,
    min_train_size: int = 100,
) -> list[dict[str, Any]]:
    # 中文说明
    # 创建按时间顺序扩展窗口的简单验证折。
    #
    # 用于不要求逐折精确匹配的快速实验。若结果需要与第 16 章兼容，应使用 create_sequence_folds()。
    #
    # 参数：
    #     n_samples：样本总数。
    #     n_folds：要创建的折数。
    #     min_train_size：最小训练集规模。
    #
    # 返回值：
    #     由各折字典构成的列表，每个字典包含 'fold_id'、'train_indices'、'test_indices'。
    """Create simple time-based expanding window folds.

    For quick experiments where exact fold matching is not required.
    Use create_sequence_folds() for Ch16-compatible results.

    Args:
        n_samples: Total number of samples
        n_folds: Number of folds to create
        min_train_size: Minimum training set size

    Returns:
        List of fold dicts with 'fold_id', 'train_indices', 'test_indices'
    """
    fold_size = n_samples // (n_folds + 1)

    folds = []
    for i in range(n_folds):
        train_end = fold_size * (i + 1)
        test_start = train_end
        test_end = min(train_end + fold_size, n_samples)

        if train_end < min_train_size or test_end <= test_start:
            continue

        folds.append(
            {
                "fold_id": i,
                "train_indices": list(range(train_end)),
                "test_indices": list(range(test_start, test_end)),
            }
        )

    return folds


def create_train_val_split(
    train_indices: list[int],
    val_ratio: float = 0.2,
) -> tuple[list[int], list[int]]:
    # 中文说明
    # 按时间将训练索引分为训练与验证两部分。
    """Split training indices into train/validation (temporal split)."""
    n = len(train_indices)
    val_size = int(n * val_ratio)
    train_end = n - val_size
    return train_indices[:train_end], train_indices[train_end:]


# =============================================================================
# 预测输出
# =============================================================================


def make_predictions_df(
    timestamps: np.ndarray,
    symbols: np.ndarray,
    y_true: np.ndarray,
    y_score: np.ndarray,
    fold_id: int,
    model_id: str,
    horizon: str,
    dataset: str,
    time_col: str = "timestamp",
    asset_col: str = "symbol",
) -> pl.DataFrame:
    # 中文说明
    # 创建标准格式的预测结果 DataFrame。
    """Create standardized predictions DataFrame."""
    dataset_id = resolve_dataset_id(dataset)

    n = len(timestamps)
    return pl.DataFrame(
        {
            time_col: timestamps,
            asset_col: symbols,
            "y_true": y_true.astype(np.float64),
            "y_score": y_score.astype(np.float64),
            "fold_id": [fold_id] * n,
            "model_id": [model_id] * n,
            "horizon": [horizon] * n,
            "dataset": [dataset_id] * n,
        }
    )


def save_predictions(preds: pl.DataFrame, dataset: str, model_id: str) -> Path:
    # 中文说明
    # 将预测保存到案例的 models/deep_learning 目录。
    #
    # 路径：case_studies/{dataset_id}/models/deep_learning/{model_id}_predictions.parquet
    #
    # 参数：
    #     preds：预测结果 DataFrame。
    #     dataset：数据集名称（标准 ID 或别名）。
    #     model_id：模型标识。
    #
    # 返回值：
    #     已保存文件的路径。
    """Save predictions to case study models/deep_learning directory.

    Path: case_studies/{dataset_id}/models/deep_learning/{model_id}_predictions.parquet

    Args:
        preds: Predictions DataFrame
        dataset: Dataset name (canonical ID or alias)
        model_id: Model identifier

    Returns:
        Path to saved file
    """
    dataset_id = resolve_dataset_id(dataset)
    case_dir = get_case_study_dir(dataset_id)
    output_dir = case_dir / "models" / "deep_learning"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / f"{model_id}_predictions.parquet"
    preds.write_parquet(output_path)
    # 显示文字：已将 `{len(preds):,}` 条预测保存到 `{output_path}`
    print(f"Saved {len(preds):,} predictions to {output_path}")

    return output_path


def validate_predictions(
    preds: pl.DataFrame,
    require_multi_symbol: bool = True,
    time_col: str = "timestamp",
    asset_col: str = "symbol",
) -> None:
    # 中文说明
    # 校验预测结果 DataFrame 的表结构和内容。
    """Validate prediction DataFrame schema and content."""
    required = {
        time_col,
        asset_col,
        "y_true",
        "y_score",
        "fold_id",
        "model_id",
        "horizon",
        "dataset",
    }
    missing = required - set(preds.columns)
    if missing:
        raise AssertionError(f"Missing columns: {missing}")

    n_symbols = preds[asset_col].n_unique()
    n_folds = preds["fold_id"].n_unique()

    if require_multi_symbol and n_symbols <= 1:
        raise AssertionError(f"Must have multiple symbols, got {n_symbols}")

    if n_folds < 1:
        raise AssertionError("Must have at least one fold")

    null_counts = preds.select(list(required)).null_count()
    total_nulls = null_counts.sum_horizontal().item()
    if total_nulls > 0:
        raise AssertionError(f"Found {total_nulls} null values in required columns")

    datasets = preds["dataset"].unique().to_list()
    for ds in datasets:
        if ds not in CANONICAL_DATASET_IDS:
            # 显示文字：警告：数据集 ID 不是标准形式：`{ds}`
            print(f"Warning: Non-canonical dataset ID: {ds}")

    # 显示文字：校验完成：`{len(preds):,}` 行，`{n_symbols}` 个标的，`{n_folds}` 个验证折
    print(f"Validated: {len(preds):,} rows, {n_symbols} symbols, {n_folds} folds")


def get_output_path(dataset: str, model_id: str) -> Path:
    # 中文说明
    # 获取预测结果的标准输出路径。
    """Get canonical output path for predictions."""
    dataset_id = resolve_dataset_id(dataset)
    case_dir = get_case_study_dir(dataset_id, create=False)
    return case_dir / "models" / "deep_learning" / f"{model_id}_predictions.parquet"


def load_predictions(dataset: str, model_id: str) -> pl.DataFrame:
    # 中文说明
    # 从标准位置载入预测结果。
    """Load predictions from canonical location."""
    path = get_output_path(dataset, model_id)
    if not path.exists():
        raise FileNotFoundError(f"Predictions not found: {path}")
    return pl.read_parquet(path)


# =============================================================================
# 训练。
# =============================================================================


def train_model(
    model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int,
    lr: float,
    batch_size: int,
    device,
    weight_decay: float = 0.0,
    patience: int = 5,
    log_interval: int = 5,
) -> dict[str, list[float]]:
    # 中文说明
    # 使用早停法训练 PyTorch 模型。
    #
    # 采用 AdamW 优化器（weight_decay=0 时等价于 Adam），并进行梯度裁剪。原地更新模型：返回前通过 load_state_dict 载入最佳权重。
    #
    # 参数：
    #     model：要训练的 PyTorch nn.Module。
    #     X_train、y_train：训练数组（NumPy）。
    #     X_val、y_val：验证数组（NumPy）。
    #     epochs：最大训练轮次。
    #     lr：学习率。
    #     batch_size：小批次大小。
    #     device：计算使用的 torch.device。
    #     weight_decay：AdamW 的权重衰减系数（默认 0，等价于普通 Adam）。
    #     patience：早停容忍轮数，即允许多少轮没有改善。
    #     log_interval：每 N 轮打印一次进度。
    #
    # 返回值：
    #     字典，含 'train_loss' 与 'val_loss' 两个列表，记录每轮的平均损失。
    """Train a PyTorch model with early stopping.

    Uses AdamW optimizer (equivalent to Adam when weight_decay=0) with
    gradient clipping. The model is modified in-place: best weights are
    loaded via load_state_dict before returning.

    Args:
        model: PyTorch nn.Module to train
        X_train, y_train: Training arrays (numpy)
        X_val, y_val: Validation arrays (numpy)
        epochs: Maximum training epochs
        lr: Learning rate
        batch_size: Mini-batch size
        device: torch.device for computation
        weight_decay: AdamW weight decay (default 0 = plain Adam behavior)
        patience: Early stopping patience (epochs without improvement)
        log_interval: Print progress every N epochs

    Returns:
        Dict with 'train_loss' and 'val_loss' lists (per-epoch averages)
    """
    import torch
    import torch.nn as nn

    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    X_train_t = torch.FloatTensor(X_train).to(device)
    y_train_t = torch.FloatTensor(y_train).to(device)
    X_val_t = torch.FloatTensor(X_val).to(device)
    y_val_t = torch.FloatTensor(y_val).to(device)

    best_val_loss = float("inf")
    best_state = None
    patience_counter = 0
    history = {"train_loss": [], "val_loss": []}

    for epoch in range(epochs):
        model.train()
        indices = torch.randperm(len(X_train_t))
        epoch_loss = 0.0
        n_batches = 0

        for i in range(0, len(indices), batch_size):
            batch_idx = indices[i : i + batch_size]
            optimizer.zero_grad()
            preds = model(X_train_t[batch_idx])
            loss = criterion(preds, y_train_t[batch_idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1

        avg_train = epoch_loss / max(n_batches, 1)
        history["train_loss"].append(avg_train)

        model.eval()
        with torch.no_grad():
            val_sum = 0.0
            val_count = 0
            for i in range(0, len(X_val_t), batch_size):
                xb = X_val_t[i : i + batch_size]
                yb = y_val_t[i : i + batch_size]
                val_preds = model(xb)
                batch_loss = criterion(val_preds, yb).item()
                n_batch = len(xb)
                val_sum += batch_loss * n_batch
                val_count += n_batch
            val_loss = val_sum / max(val_count, 1)
            history["val_loss"].append(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if (epoch + 1) % log_interval == 0 or epoch == 0:
            print(f"  Epoch {epoch + 1}/{epochs}: val_loss={val_loss:.6f}")

        if patience_counter >= patience:
            # 显示文字：在第 `{epoch + 1}` 轮早停
            print(f"  Early stopping at epoch {epoch + 1}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    return history
