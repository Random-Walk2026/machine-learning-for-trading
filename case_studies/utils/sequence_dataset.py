# 中文说明
# 供 PyTorch 深度学习案例研究共用的惰性序列数据集。
"""Shared lazy sequence datasets for PyTorch deep-learning case studies."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import polars as pl
import torch
from torch.utils.data import Dataset, default_collate

_SEQUENCE_PERIOD_COL = "__sequence_period__"
_SEQUENCE_PERIOD_CACHE_ATTR = "ml4t_sequence_period_cache"

# 序列窗口按面板的预期观测日历构建，
# 不按各标的自身的数据行顺序构建。即使某个标的在某个交易日没有报价，
# 窗口中也会保留对应的单元格。该单元格没有特征值，并标记为
# 未观测。若删除该单元格，由 `lookback` 个观测值组成的窗口
# 即使实际跨度超过 `lookback` 个日历周期，也会被当作连续窗口，
# 从而在不知不觉中改变模型学到的每个预测期限的时间尺度。例如，
# 在预测五天后的目标时，模型以为输入覆盖五天，
# 实际却覆盖了八天。
OBSERVED_FEATURE = "__observed__"
STALENESS_FEATURE = "__periods_since_observation__"
GAP_MASK_FEATURES: tuple[str, str] = (OBSERVED_FEATURE, STALENESS_FEATURE)

# 窗口筛选阈值来自实测。在九个面板中，
# 有八个面板的标的按 60 期窗口内已观测单元格占比排序后，
# 中位数为 100%，分布的左尾很薄。在观测最密集的四个面板中，0.90 是该占比的
# 第十百分位数，以此为下限可保留其中 93-100% 的窗口。连续缺失上限
# 能区分六次分散的缺失和一次连续六期的中断，单凭占比无法区分两者。
# 回看期为 60 时，占比下限 0.90 已将连续缺失限制在
# 六期以内，因此将上限设为 5 只会剔除一次连续缺失六期的情形。分布及其生成脚本
# 见 agents 仓库中的 work/2026-09-08-sequence-gap-policy/。
DEFAULT_MIN_OBSERVED_FRACTION = 0.90
DEFAULT_MAX_CONSECUTIVE_GAP = 5
GAP_POLICY_ID = "calendar_grid_observation_mask/min_observed=0.90,max_gap=5/v1"


@dataclass(slots=True)
class SequenceStore:
    # 中文说明
    # 每折的序列存储，底层使用按标的组织的标准化数组。
    """Per-fold sequence store backed by normalized per-symbol arrays."""

    features: list[np.ndarray]
    targets: list[np.ndarray]
    timestamps: list[np.ndarray]
    entities: list[str]
    symbol_idx: np.ndarray
    end_idx: np.ndarray
    lookback: int
    feature_mean: np.ndarray | None = None
    feature_scale: np.ndarray | None = None

    @property
    def n_sequences(self) -> int:
        return int(len(self.symbol_idx))

    @property
    def n_symbols(self) -> int:
        return int(len(self.entities))


# 一折的特征存储最多可占用的空闲显存比例。训练还需要为模型、
# 梯度和一个批次的激活值留出显存，显卡也要与本机运行的其他任务共享。
# 在这里的各项内存分配中，只有特征存储大到足以决定整折数据能否放入显存，
# 因此只给它分配空闲显存中的一小部分。如果放不下，
# 这一折就由主机按索引批量取数。
DEVICE_STORE_MAX_FREE_FRACTION = 0.4


@dataclass(slots=True)
class GatheredBatch:
    # 中文说明
    # ``FoldSequenceDataset.__getitems__`` 通过一次索引取数组装出的批次。
    #
    # torch 的映射式数据获取器会将 ``__getitems__`` 的返回值直接传给
    # ``collate_fn``，因此组装好的批次用此对象封装传递，下面的批次整理函数
    # 会原样返回 ``payload``。文档规定的返回格式是由各序列样本组成的列表，
    # 但这样一来，批量取数原本要消除的逐序列 Python 操作
    # 又会回到批次整理步骤中。
    """A batch ``FoldSequenceDataset.__getitems__`` assembled in one gather.

    torch's map-style fetcher passes whatever ``__getitems__`` returns straight to
    ``collate_fn``, so the assembled batch travels in this wrapper and the collate
    functions below hand ``payload`` back untouched. Returning a list of per-sequence
    samples is the documented shape, and it puts back into the collate step the
    per-sequence Python work that the batch gather exists to remove.
    """

    payload: tuple


def _device_available_bytes(device: torch.device) -> int:
    # 中文说明
    # 当前进程在 ``device`` 上仍可分配的字节数。
    #
    # ``mem_get_info`` 报告驱动程序可用的空闲显存，其中不包括 torch 的
    # 缓存分配器已为本进程保留的内存块。这些内存块可以复用。如果不将其计入，
    # 即使刚刚释放了上一折的存储，当前折也会高估显存占用，
    # 并在本次运行的剩余阶段回退到主机上取数。
    """Bytes this process can still allocate on ``device``.

    ``mem_get_info`` reports what the driver has free, which excludes the blocks torch's
    caching allocator already holds for this process. Those are reusable, so a fold that
    has just released its predecessor's store would otherwise read the card as fuller
    than it is and fall back to the host for the rest of the run.
    """

    free, _total = torch.cuda.mem_get_info(device)
    reusable = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    return int(free) + int(reusable)


def _resolve_gather_device(store: SequenceStore, device: torch.device | str | None) -> torch.device:
    # 中文说明
    # 比较本折扁平存储所需的空间与显卡可用显存，决定存储位置。
    """Decide where this fold's flat store lives, by measuring it against the card."""

    if device is None:
        return torch.device("cpu")
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        return torch.device("cpu")
    if not store.features:
        return device
    rows = sum(len(feats) for feats in store.features)
    sample = store.features[0]
    # 无论特征采用何种类型，目标列均为 float32，因为 __getitem__ 会将其转换为该类型。
    needed = rows * (int(sample.shape[1]) * sample.dtype.itemsize + 4)
    if needed > DEVICE_STORE_MAX_FREE_FRACTION * _device_available_bytes(device):
        return torch.device("cpu")
    return device


def _flatten_store(store: SequenceStore, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    # 中文说明
    # 将各标的的数组分别拼接成一个特征张量和一个目标张量。
    #
    # 使用 CUDA 设备时，每个标的的数据都直接复制到显卡上，因此主机始终无需保存
    # 本折数据的第二份副本。在主机上执行拼接则需要保留这样一份副本，
    # 这是回退到主机执行向量化索引取数的代价。
    """Concatenate the per-symbol arrays into one feature and one target tensor.

    On a CUDA device each symbol is copied straight to the card, so the host never holds
    a second copy of the fold. The host path concatenates, which does hold one: that is
    what the fallback's vectorized gather costs.
    """

    if not store.features:
        return (
            torch.zeros((0, 0), dtype=torch.float32, device=device),
            torch.zeros(0, dtype=torch.float32, device=device),
        )

    if device.type == "cpu":
        features = torch.from_numpy(np.concatenate(store.features))
        targets = torch.from_numpy(np.concatenate(store.targets)).to(torch.float32)
        return features, targets

    total = int(sum(len(feats) for feats in store.features))
    width = int(store.features[0].shape[1])
    features = torch.empty(
        (total, width), dtype=torch.from_numpy(store.features[0][:0]).dtype, device=device
    )
    targets = torch.empty(total, dtype=torch.float32, device=device)
    start = 0
    for feats, tgts in zip(store.features, store.targets, strict=True):
        stop = start + len(feats)
        features[start:stop] = torch.from_numpy(feats)
        targets[start:stop] = torch.from_numpy(tgts).to(torch.float32)
        start = stop
    return features, targets


class FoldSequenceDataset(Dataset):
    # 中文说明
    # 按批次提取回看窗口的映射式数据集。
    #
    # 实际取数由 ``__getitems__`` 方法完成（注意名称使用复数）。torch 的
    # 映射式数据获取器将采样器选出的整个索引列表传给该方法，
    # 再将返回值直接交给 ``collate_fn``，因此一次带步长的索引取数就取代了
    # 对每个序列分别进行的 Python 调用。每个批次包含哪些索引、索引按什么顺序排列，
    # 仍由采样器决定，因此所得批次与使用 ``__getitem__`` 时完全相同，
    # 顺序和值都一致。
    #
    # 本折的特征存放在一个形状为 ``(total_rows, n_features)`` 的扁平张量中，
    # 每个标的都有一个行偏移量。因此，一个窗口对应一段连续的行，一批窗口只需
    # 一次索引操作即可取出。``device`` 决定张量存放的位置。使用 CUDA 设备时，
    # 索引取数在显卡上执行，模型读取批次时，数据已经在显卡上。
    # 其他情况下则在主机上取数，同样省去了逐序列的 Python 调用。
    # 这里在初始化本折时比较存储所需空间与空闲显存，选定设备。
    # 如果靠尝试分配并捕获失败来选择设备，本折的初始化就会半途而止，
    # 显存也会出现碎片。
    #
    # ``__getitem__`` 保持原样，仍从存储中读取各标的的数组。测试时以它的结果为基准，
    # 检验批量索引取数的结果。
    """Map-style dataset gathering lookback windows one batch at a time.

    ``__getitems__`` (note the plural) is the method that carries the work. torch's
    map-style fetcher calls it with the whole index list the sampler chose and hands
    whatever it returns straight to ``collate_fn``, so one strided gather replaces one
    Python call per sequence. The sampler still decides which indices land in which
    batch and in what order, so the batches are the ones ``__getitem__`` would have
    produced, in the same order and with the same values.

    The fold's features are held as one flat ``(total_rows, n_features)`` tensor with a
    row offset per symbol, which makes a window a contiguous row range and a batch of
    windows a single index. ``device`` decides where that tensor lives. On a CUDA device
    the gather runs on the card and the batch is already there when the model reads it;
    otherwise it runs on the host, which still removes the per-sequence Python call. The
    choice is made here, at fold setup, by measuring the store against what the card has
    free - not by attempting the allocation and catching the failure, which would leave
    the fold half set up and the card fragmented.

    ``__getitem__`` is unchanged and still reads the store's per-symbol arrays. It is the
    reference the batch gather is tested against.
    """

    def __init__(
        self,
        store: SequenceStore,
        *,
        include_metadata: bool = False,
        device: torch.device | str | None = None,
    ) -> None:
        self.store = store
        self.include_metadata = include_metadata

        self._symbol_idx = np.asarray(store.symbol_idx, dtype=np.int64)
        self._end_idx = np.asarray(store.end_idx, dtype=np.int64)
        lengths = np.asarray([len(feats) for feats in store.features], dtype=np.int64)
        self._row_offset = np.concatenate(([0], np.cumsum(lengths)[:-1])).astype(np.int64)
        # 各序列的目标值在扁平存储中所在的行。其窗口由该行之前的 ``lookback``
        # 行组成，即 __getitem__ 取出的切片 [end - lookback, end)。
        self._target_row = self._row_offset[self._symbol_idx] + self._end_idx

        gather_device = _resolve_gather_device(store, device)
        self._features, self._targets = _flatten_store(store, gather_device)
        self._target_row_t = torch.as_tensor(self._target_row, device=gather_device)
        self._window_offsets = torch.arange(
            -store.lookback, 0, dtype=torch.long, device=gather_device
        )
        # 只有评估数据集会返回这些元数据，而一折的时间戳列就占几十兆字节，
        # 因此训练数据集不会为自己从不读取的数据构建扁平副本。
        self._entities = np.asarray(store.entities, dtype="U64") if include_metadata else None
        self._timestamps = (
            np.concatenate(store.timestamps)
            if include_metadata and store.timestamps
            else np.zeros(0, dtype="datetime64[ns]")
        )

    @property
    def gather_device(self) -> torch.device:
        # 中文说明
        # 批量取数时生成批次的设备，也是批次生成后所在的设备。
        """Where a gathered batch is produced, and so where it already lives."""

        return self._features.device

    @property
    def returns_device_tensors(self) -> bool:
        # 中文说明
        # 返回的批次是否已位于主机以外的设备上。这决定了 ``pin_memory`` 的设置。
        """Whether batches arrive off the host. This is what decides ``pin_memory``."""

        return self._features.device.type != "cpu"

    def __len__(self) -> int:
        return self.store.n_sequences

    def __getitem__(self, idx: int):
        symbol_id = int(self.store.symbol_idx[idx])
        end_idx = int(self.store.end_idx[idx])
        features = self.store.features[symbol_id]
        window = torch.from_numpy(features[end_idx - self.store.lookback : end_idx])
        target = torch.tensor(self.store.targets[symbol_id][end_idx], dtype=torch.float32)
        if not self.include_metadata:
            return window, target
        timestamp = self.store.timestamps[symbol_id][end_idx]
        entity = self.store.entities[symbol_id]
        return window, target, timestamp, entity

    def __getitems__(self, indices) -> GatheredBatch:
        device = self._features.device
        rows = self._target_row_t[torch.as_tensor(indices, dtype=torch.long, device=device)]
        X = self._features[rows.unsqueeze(1) + self._window_offsets]
        y = self._targets[rows]
        if not self.include_metadata:
            return GatheredBatch((X, y))
        host_idx = np.asarray(indices, dtype=np.int64)
        timestamps = self._timestamps[self._target_row[host_idx]]
        entities = self._entities[self._symbol_idx[host_idx]]
        return GatheredBatch((X, y, timestamps, entities))


def collate_sequences(batch):
    # 中文说明
    # 整理训练批次，若批次已在取数时组装好，则直接返回。
    """Collate training batches, handing a pre-gathered batch straight back."""

    if isinstance(batch, GatheredBatch):
        return batch.payload
    return default_collate(batch)


def collate_with_metadata(batch):
    # 中文说明
    # 整理评估批次，同时保留时间戳和实体。
    """Collate evaluation batches while preserving timestamps/entities."""

    if isinstance(batch, GatheredBatch):
        return batch.payload
    X = torch.stack([item[0] for item in batch])
    y = torch.stack([item[1] for item in batch])
    timestamps = np.asarray([item[2] for item in batch])
    entities = np.asarray([item[3] for item in batch], dtype="U64")
    return X, y, timestamps, entities


def materialize_store_metadata(store: SequenceStore) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # 中文说明
    # 按数据集中的顺序返回目标值、时间戳和实体。
    """Return targets, timestamps, and entities in dataset order."""

    y_parts: list[np.ndarray] = []
    ts_parts: list[np.ndarray] = []
    entity_parts: list[np.ndarray] = []
    for symbol_id, end_idx in zip(store.symbol_idx, store.end_idx, strict=True):
        y_parts.append(np.asarray([store.targets[int(symbol_id)][int(end_idx)]], dtype=np.float32))
        ts_parts.append(np.asarray([store.timestamps[int(symbol_id)][int(end_idx)]]))
        entity_parts.append(np.asarray([store.entities[int(symbol_id)]], dtype="U64"))

    if not y_parts:
        empty_f = np.array([], dtype=np.float32)
        empty_u = np.array([], dtype="U64")
        empty_t = np.array([], dtype="datetime64[ns]")
        return empty_f, empty_t, empty_u

    return np.concatenate(y_parts), np.concatenate(ts_parts), np.concatenate(entity_parts)


def materialize_sequences(
    store: SequenceStore,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # 中文说明
    # 将 SequenceStore 实体化为内存连续的 NumPy 数组。
    #
    # 返回 (X, y, timestamps, entities)，其中：
    # - X：形状为 (n_sequences, lookback, n_features)，类型为 float32
    # - y：形状为 (n_sequences,)，类型为 float32
    # - timestamps：形状为 (n_sequences,)
    # - entities：形状为 (n_sequences,)，数据类型为 U64
    """Materialize a SequenceStore into contiguous numpy arrays.

    Returns (X, y, timestamps, entities) where:
    - X: shape (n_sequences, lookback, n_features), float32
    - y: shape (n_sequences,), float32
    - timestamps: shape (n_sequences,)
    - entities: shape (n_sequences,), dtype U64
    """
    n_seq = store.n_sequences
    if n_seq == 0:
        n_feat = store.features[0].shape[1] if store.features else 0
        return (
            np.empty((0, store.lookback, n_feat), dtype=np.float32),
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype="datetime64[ns]"),
            np.empty(0, dtype="U64"),
        )

    n_features = store.features[0].shape[1]
    X = np.empty((n_seq, store.lookback, n_features), dtype=np.float32)
    y = np.empty(n_seq, dtype=np.float32)
    ts_dtype = store.timestamps[0].dtype if store.timestamps else "datetime64[ns]"
    timestamps = np.empty(n_seq, dtype=ts_dtype)
    entities = np.empty(n_seq, dtype="U64")

    for i, (sid, eidx) in enumerate(zip(store.symbol_idx, store.end_idx, strict=True)):
        sid, eidx = int(sid), int(eidx)
        X[i] = store.features[sid][eidx - store.lookback : eidx]
        y[i] = store.targets[sid][eidx]
        timestamps[i] = store.timestamps[sid][eidx]
        entities[i] = store.entities[sid]

    return X, y, timestamps, entities


def _sample_sequence_positions(
    counts: np.ndarray,
    max_sequences: int,
    stride: int = 0,
) -> list[np.ndarray | None]:
    # 中文说明
    # 对序列端点采样，同时保持对所有标的的覆盖。
    #
    # ``stride`` 指定端点的采样间隔，端点数量随之确定，这正是
    # ``modeling.dl.train_sequence_stride_horizons`` 声明的规则。步长按标的分别应用，
    # 计数单位是该标的的有效端点，而非面板行。若某标的缺少行情柱，
    # 就没有窗口以缺口中的位置为端点。因此，在按标的建立的索引上，等间隔选取有效端点
    # 是最接近按时间等间隔采样的做法。凡是有有效端点的标的，至少都会保留
    # 第一个有效端点，因此按步长采样不会从标的池中剔除任何标的。
    #
    # 另一种方式是使用 ``max_sequences``。它固定总数，再据此推算间隔，
    # 因此长度不同的两折会得到不同的采样间隔。这是固定采样预算的代价。
    """Sample sequence endpoints while preserving full symbol coverage.

    ``stride`` spaces the endpoints and lets the count follow, which is what
    ``modeling.dl.train_sequence_stride_horizons`` declares. It is applied per symbol and
    counts valid endpoints of that symbol, not panel rows: a symbol that is missing bars has
    no window ending in the gap, so spacing its endpoints is the closest thing to spacing them
    in time that a per-symbol index supports. Every symbol with any valid endpoint keeps at
    least its first, so striding never drops a symbol from the universe.

    ``max_sequences`` is the other form. It fixes the total and derives the spacing from it, so
    two folds of different length get different spacing; that is the price of a fixed budget.
    """

    sampled_positions: list[np.ndarray | None] = [None] * len(counts)
    if stride > 1:
        for idx, n_seq in enumerate(counts):
            if n_seq > stride:
                sampled_positions[idx] = np.arange(0, int(n_seq), stride, dtype=np.int64)
            elif n_seq > 1:
                sampled_positions[idx] = np.zeros(1, dtype=np.int64)
        return sampled_positions
    if max_sequences <= 0 or int(counts.sum()) <= max_sequences:
        return sampled_positions

    active_symbols = np.flatnonzero(counts > 0)
    n_active_symbols = len(active_symbols)
    if max_sequences < n_active_symbols:
        raise ValueError(
            f"max_sequences={max_sequences:,} is smaller than the symbol count "
            f"({n_active_symbols:,}); cannot preserve full universe coverage"
        )

    alloc = np.zeros(len(counts), dtype=np.int64)
    alloc[active_symbols] = 1
    remaining = max_sequences - n_active_symbols
    extra_capacity = np.maximum(counts - alloc, 0)

    if remaining > 0 and extra_capacity.sum() > 0:
        weighted_extra = np.floor(extra_capacity / extra_capacity.sum() * remaining).astype(
            np.int64
        )
        weighted_extra = np.minimum(weighted_extra, extra_capacity)
        alloc += weighted_extra
        remaining -= int(weighted_extra.sum())

    while remaining > 0:
        spare = counts - alloc
        available = np.flatnonzero(spare > 0)
        if len(available) == 0:
            break
        step = min(remaining, len(available))
        alloc[available[:step]] += 1
        remaining -= step

    for idx, n_seq in enumerate(counts):
        take = int(min(alloc[idx], n_seq))
        if take >= n_seq:
            continue
        offsets = (np.arange(take, dtype=np.int64) * n_seq) // take
        sampled_positions[idx] = offsets

    return sampled_positions


def _period_timestamp_grid(sorted_df: pd.DataFrame, *, date_col: str) -> tuple[int, np.ndarray]:
    # 中文说明
    # 返回覆盖面板中每个周期的 ``(first_period, timestamps)``。
    #
    # 索引方式为 ``timestamps[period - first_period]``。即使某个周期内所有标的都没有
    # 数据行，也会为该周期保留一个单元格。对于采样间隔固定的面板，周期编号
    # 按采样间隔生成，与实际观测到的行无关。因此，如果整个面板都缺少某根行情柱，
    # 编号中就会留下缺口，而单个标的的窗口可能跨过该缺口。
    # 这些缺失周期的时间戳根据面板自身的周期间隔重建。
    # 如果查找时改用下一个有数据的周期，
    # 相邻两个单元格就会得到相同的时间戳，导致窗口自身的
    # 时间轴不再严格递增。
    """Return ``(first_period, timestamps)`` covering every period in the panel.

    Indexing is ``timestamps[period - first_period]``. Periods no symbol has a
    row for still get a cell, because for a fixed-cadence panel the period
    numbers are generated from the cadence rather than from the observed rows,
    so a bar the whole panel is missing leaves a hole in the numbering that a
    per-symbol window can span. Their timestamp is reconstructed from the
    panel's own period spacing; a lookup that fell through to the next present
    period instead would put the same timestamp on two adjacent cells and make
    a window's own time axis non-monotonic.
    """

    pairs = sorted_df[[_SEQUENCE_PERIOD_COL, date_col]].drop_duplicates(
        subset=[_SEQUENCE_PERIOD_COL]
    )
    pairs = pairs.sort_values(_SEQUENCE_PERIOD_COL, kind="stable")
    periods = pairs[_SEQUENCE_PERIOD_COL].to_numpy(dtype=np.int64)
    stamps = pairs[date_col].to_numpy(dtype="datetime64[ns]").astype("int64")
    first = int(periods[0])
    span = int(periods[-1]) - first + 1
    grid = np.full(span, np.iinfo(np.int64).min, dtype=np.int64)
    grid[periods - first] = stamps
    missing = grid == np.iinfo(np.int64).min
    if missing.any():
        step_periods = np.diff(periods)
        step_time = np.diff(stamps)
        cadence = int(np.median(step_time[step_periods == 1])) if (step_periods == 1).any() else 0
        if cadence <= 0:
            cadence = int(np.median(step_time // np.maximum(step_periods, 1)))
        positions = np.arange(span, dtype=np.int64)
        anchor = np.maximum.accumulate(np.where(~missing, positions, -1))
        grid[missing] = grid[anchor[missing]] + (positions[missing] - anchor[missing]) * cadence
    return first, grid.astype("datetime64[ns]")


def _build_symbol_arrays(
    fold_df: pd.DataFrame,
    *,
    feature_names: list[str],
    label_col: str,
    date_col: str,
    entity_col: str,
    lookback: int,
    min_observed_fraction: float = DEFAULT_MIN_OBSERVED_FRACTION,
    max_consecutive_gap: int = DEFAULT_MAX_CONSECUTIVE_GAP,
    emit_gap_mask: bool = True,
    min_end_timestamp: pd.Timestamp | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[str], list[np.ndarray]]:
    # 中文说明
    # 将一折的数据框转换为各标的的日历网格数组和序列端点。
    #
    # 每个标的从首行到末行的数据都按面板的预期观测周期排列，
    # 因此，数组索引上的运算就是以日历周期为单位的运算。
    # 标的没有数据行的周期仍保留对应的单元格，其中
    # 特征值缺失，``observed`` 标志为零，并记录距该标的上次
    # 实际观测经过的周期数。窗口须同时满足以下条件才合格：
    # 端点处有实际观测且目标值有限，窗口内实际观测单元格的占比至少为
    # ``min_observed_fraction``，且任意连续缺失的单元格数
    # 均不超过 ``max_consecutive_gap``。
    #
    # ``min_end_timestamp`` 限定窗口可预测的目标。验证数据框
    # 包含本折边界之前用于补足历史的行，以便首个验证窗口拥有完整的输入历史。
    # 如果没有这个限制，这些历史行本身也会成为预测对象，
    # 从而为训练期的目标输出验证预测结果。
    # 这里显式执行边界限制，因为保留多少历史行只取决于
    # 需要覆盖多长的日历区间，不能据此确定
    # 预测从何时开始。
    """Convert a fold dataframe into per-symbol calendar-grid arrays and endpoints.

    Each symbol is laid out on the panel's expected observation periods between
    its first and last row, so index arithmetic on the arrays is arithmetic in
    calendar periods. Periods the symbol has no row for are present as cells
    with missing features, an ``observed`` flag of zero, and the number of
    periods since its last real observation. A window is eligible when it ends
    on a real observation with a finite target, at least
    ``min_observed_fraction`` of its cells are real, and no run of consecutive
    missing cells exceeds ``max_consecutive_gap``.

    ``min_end_timestamp`` bounds which targets a window may predict. The
    validation frame carries priming rows from before the fold boundary so the
    first validation window has a full input history; without this bound those
    priming rows would themselves be predicted, emitting validation predictions
    for training-period targets. The boundary is enforced here rather than left
    to the size of the priming tail, which is sized for calendar coverage and
    is not a statement about where predictions begin.
    """

    if fold_df.empty:
        return [], [], [], [], []

    features_list: list[np.ndarray] = []
    targets_list: list[np.ndarray] = []
    timestamps_list: list[np.ndarray] = []
    entities: list[str] = []
    valid_positions_list: list[np.ndarray] = []

    sorted_df = fold_df.sort_values([entity_col, date_col], kind="stable")
    # 一次性将日期列转换为不带时区的 datetime64[ns]。带时区的 pandas
    # 日期时间值（例如加密货币数据中的 Datetime[ms, UTC]）经 `.to_numpy()` 转换后，
    # 会得到元素为 pd.Timestamp 的 object 数组。该数组传入 polars 后类型为 Object，
    # 行编码流程无法处理这种类型的键（group_by/sort/join），
    # 会因 "Unsupported in row encoding" 错误而中止。IC 和下游的
    # 排序操作只需要唯一的日期键，时区仅作为附加信息。
    date_col_dtype = sorted_df[date_col].dtype
    if hasattr(date_col_dtype, "tz") and date_col_dtype.tz is not None:
        sorted_df = sorted_df.assign(**{date_col: sorted_df[date_col].dt.tz_convert(None)})

    # 插入的单元格也需要时间戳，因为存储中的时间戳数组
    # 按网格位置索引。时间戳取自面板自身的周期与时间戳对应关系，
    # 不使用插值。这样，插入的单元格对应的就是它所代表的交易时段，
    # 不会落在面板的非交易日。
    panel_first_period, panel_timestamps = _period_timestamp_grid(sorted_df, date_col=date_col)

    n_features = len(feature_names)
    n_mask = len(GAP_MASK_FEATURES) if emit_gap_mask else 0

    for symbol, sym_df in sorted_df.groupby(entity_col, sort=False):
        periods = sym_df[_SEQUENCE_PERIOD_COL].to_numpy(dtype=np.int64)
        if len(periods) == 0:
            continue
        first_period = int(periods[0])
        span = int(periods[-1]) - first_period + 1
        if span < lookback + 1:
            continue
        grid_index = periods - first_period

        observed = np.zeros(span, dtype=bool)
        observed[grid_index] = True

        feats = np.full((span, n_features + n_mask), np.nan, dtype=np.float32)
        if n_features:
            raw = sym_df[feature_names].to_numpy(dtype=np.float32, copy=True)
            # 在标准化完成之前保留缺失值。若在这里填充，
            # 原始尺度上的 0.0 就会进入 _compute_feature_stats 的计算，而它并非
            # 该特征在原始尺度上的均值。对于条件波动率这样严格为正的特征，
            # 零比观测到的最小值还低。因此，若某标的没有基于模型的估计值，
            # 模型就会将它视为整个面板中波动最小的标的，
            # 而非波动水平居中的标的。出于同样的原因，
            # 无穷值也按缺失值处理。如果 np.nan_to_num 的 posinf 使用
            # 默认值，正无穷就会被替换为 float32 的最大值，导致所有其他标的
            # 所用的该特征的均值和标准差严重失真。
            raw[~np.isfinite(raw)] = np.nan
            feats[grid_index, :n_features] = raw

        # 距上次实际观测经过的周期数。网格从该标的的首次观测开始，
        # 因此每个单元格都能确定这个值。
        positions = np.arange(span, dtype=np.int64)
        last_observed = np.maximum.accumulate(np.where(observed, positions, -1))
        staleness = positions - last_observed
        if n_mask:
            # 将计数截断在窗口允许的上限。合格窗口中不会出现
            # 更长的连续缺失。若保留超出上限的计数，某个连续五千个交易时段
            # 没有报价的标的就可能在 _compute_feature_stats 中决定
            # 所有其他标的这一通道的尺度。
            feats[:, n_features] = observed.astype(np.float32)
            feats[:, n_features + 1] = np.minimum(staleness, max_consecutive_gap).astype(np.float32)

        targets = np.full(span, np.nan, dtype=np.float32)
        targets[grid_index] = sym_df[label_col].to_numpy(dtype=np.float32)

        # 显式转换为 datetime64[ns]，以确保下游的 concat/np.asarray
        # 不会回退到 object 类型。
        timestamps = panel_timestamps[first_period - panel_first_period + positions]

        gap_bound = min(max_consecutive_gap, lookback)
        candidate_positions = np.arange(lookback, span, dtype=np.int32)
        # 模型读取的窗口为 [end - lookback, end)，目标值位于 end。
        observed_prefix = np.concatenate(([0], np.cumsum(observed, dtype=np.int64)))
        observed_in_window = (
            observed_prefix[candidate_positions] - observed_prefix[candidate_positions - lookback]
        )
        enough_observed = observed_in_window >= np.ceil(min_observed_fraction * lookback)

        # [s, e) 内存在长度超过上限的连续缺失段，当且仅当
        # [s + max_consecutive_gap, e) 中存在某个单元格，截至该格已有至少
        # max_consecutive_gap + 1 个单元格连续缺失。
        run_too_long = staleness >= gap_bound + 1
        run_prefix = np.concatenate(([0], np.cumsum(run_too_long, dtype=np.int64)))
        gap_within_bound = (
            run_prefix[candidate_positions] - run_prefix[candidate_positions - lookback + gap_bound]
        ) == 0

        ends_on_observation = observed[candidate_positions]
        target_is_finite = np.isfinite(targets[candidate_positions])
        eligible = ends_on_observation & target_is_finite & enough_observed & gap_within_bound
        if min_end_timestamp is not None:
            boundary = pd.Timestamp(min_end_timestamp)
            if boundary.tz is not None:
                boundary = boundary.tz_localize(None)
            eligible &= timestamps[candidate_positions] >= boundary.to_datetime64()
        valid_positions = candidate_positions[eligible]

        features_list.append(feats)
        targets_list.append(targets)
        timestamps_list.append(timestamps)
        entities.append(str(symbol))
        valid_positions_list.append(valid_positions)

    return (
        features_list,
        targets_list,
        timestamps_list,
        entities,
        valid_positions_list,
    )


def _compute_feature_stats(
    features_list: list[np.ndarray], *, n_passthrough: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    # 中文说明
    # 不拼接数组，直接在所有原始训练行上计算各特征的均值和标准差。
    #
    # 最后 ``n_passthrough`` 个通道保留原有尺度，返回的均值为零，
    # 缩放因子为一。这些通道分别表示观测掩码和距上次观测的周期数，
    # 二者的取值范围都已固定。如果进行标准化，
    # 表示“此单元格没有观测”的数值就会取决于本折数据恰好缺失了多少，
    # 因此，同样的缺失在观测密集的折和观测稀疏的折中，
    # 传给模型的数值会不同。
    """Compute mean/std across raw training rows without concatenating arrays.

    The last ``n_passthrough`` channels are left on their own scale, reported as
    a mean of zero and a scale of one. They are the observation mask and the
    staleness count, which already occupy fixed ranges. Standardizing them would
    tie the value that means "this cell was never observed" to how much of the
    fold happened to be missing, so the same absence would reach the model as a
    different number in a dense fold than in a sparse one.
    """

    if not features_list:
        raise ValueError("No feature arrays available to compute scaling statistics")

    n_features = features_list[0].shape[1]
    sum_x = np.zeros(n_features, dtype=np.float64)
    sum_x2 = np.zeros(n_features, dtype=np.float64)
    n_rows = np.zeros(n_features, dtype=np.int64)

    for feats in features_list:
        observed = np.isfinite(feats)
        values = np.where(observed, feats, 0.0).astype(np.float64)
        sum_x += values.sum(axis=0, dtype=np.float64)
        sum_x2 += np.square(values).sum(axis=0, dtype=np.float64)
        n_rows += observed.sum(axis=0, dtype=np.int64)

    denominator = np.maximum(n_rows, 1)
    means = sum_x / denominator
    variances = np.maximum(sum_x2 / denominator - np.square(means), 0.0)
    stds = np.sqrt(variances)
    stds[stds == 0] = 1.0
    # 训练期间从未观测到的特征，标准化后在所有位置都取零，
    # 与标准化后填充缺失值所得的结果相同。
    means[n_rows == 0] = 0.0
    if n_passthrough:
        means[-n_passthrough:] = 0.0
        stds[-n_passthrough:] = 1.0
    return means.astype(np.float32), stds.astype(np.float32)


def _normalize_feature_arrays(
    features_list: list[np.ndarray],
    means: np.ndarray,
    stds: np.ndarray,
) -> None:
    # 中文说明
    # 就地标准化特征数组。
    """Normalize feature arrays in place."""

    for feats in features_list:
        feats -= means
        feats /= stds
        # 数组现已按训练数据的尺度标准化，0.0 表示训练集中
        # 已观测行的均值，因此缺少观测的行会被视为处于
        # 平均水平，而非取极端值。线性模型和表格模型以另一种方式达到
        # 同样的目的：先用 SimpleImputer 以训练集的中位数填充缺失值，
        # 再用填充后的数据拟合 StandardScaler。
        # 因此，标准化后的数值有所不同，但这些方法都用反映特征中心水平的值
        # 填充缺失值，而不是直接填入原始尺度上的零。
        np.nan_to_num(feats, copy=False, nan=0.0, posinf=0.0, neginf=0.0)


def _build_sequence_index(
    valid_positions_list: list[np.ndarray],
    entities: list[str],
    max_sequences: int,
    stride: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    # 中文说明
    # 为序列存储构建扁平的标的索引和端点位置索引。
    """Build flat symbol/end-position indices for a sequence store."""

    counts = np.asarray([len(positions) for positions in valid_positions_list], dtype=np.int64)
    sampled_offsets = _sample_sequence_positions(counts, max_sequences, stride)
    symbol_parts: list[np.ndarray] = []
    end_parts: list[np.ndarray] = []

    for symbol_id, (entity, valid_positions, offsets) in enumerate(
        zip(entities, valid_positions_list, sampled_offsets, strict=True)
    ):
        del entity  # symbol_id 列表已记录实体的顺序
        positions = valid_positions
        if offsets is not None:
            positions = positions[offsets]
        positions = positions.astype(np.int32, copy=False)
        symbol_parts.append(np.full(len(positions), symbol_id, dtype=np.int32))
        end_parts.append(positions)

    symbol_idx = np.concatenate(symbol_parts) if symbol_parts else np.array([], dtype=np.int32)
    end_idx = np.concatenate(end_parts) if end_parts else np.array([], dtype=np.int32)
    return symbol_idx, end_idx


def _sequence_period_numbers(
    timestamps: pd.Series,
    *,
    calendar_id: str | None = None,
) -> np.ndarray:
    # 中文说明
    # 将时间戳映射到连续编号的预期观测周期。
    """Map timestamps to consecutive expected observation periods."""

    values = pd.DatetimeIndex(pd.to_datetime(timestamps)).as_unit("ns")
    unique = values.dropna().unique().sort_values()
    if len(unique) < 2:
        return np.zeros(len(values), dtype=np.int64)

    diffs = np.diff(unique.asi8)
    median_days = float(np.median(diffs)) / float(pd.Timedelta(days=1).value)
    intraday = unique.normalize().nunique() < len(unique)
    trades_on_weekends = bool(np.any(unique.dayofweek >= 5))

    if intraday:
        positive_diffs = diffs[diffs > 0]
        cadence_ns = int(pd.Series(positive_diffs).mode().iloc[0])
        if trades_on_weekends:
            return ((values.asi8 - unique[0].value) // cadence_ns).astype(np.int64)

        if calendar_id:
            import pandas_market_calendars as mcal

            calendar = mcal.get_calendar(calendar_id)
            schedule = calendar.schedule(
                start_date=(unique.min() - pd.Timedelta(days=7)).date(),
                end_date=(unique.max() + pd.Timedelta(days=7)).date(),
            )
            cadence = pd.Timedelta(cadence_ns, unit="ns")
            if values.tz is None:
                instant_candidates = (
                    values.tz_localize(calendar.tz).tz_convert("UTC"),
                    values.tz_localize("UTC"),
                )
            else:
                instant_candidates = (values.tz_convert("UTC"),)

            best_positions = np.full(len(values), -1, dtype=np.int64)
            for instants in instant_candidates:
                for closed, force_close in (("left", False), ("right", True)):
                    expected = mcal.date_range(
                        schedule,
                        frequency=cadence,
                        closed=closed,
                        force_close=force_close,
                    )
                    positions = expected.get_indexer(instants)
                    if np.count_nonzero(positions >= 0) > np.count_nonzero(best_positions >= 0):
                        best_positions = positions
            if np.all(best_positions >= 0):
                return best_positions.astype(np.int64)

        normalized = values.normalize()
        slot = (values.asi8 - normalized.asi8) // cadence_ns
        first_slot = int(slot.min())
        slots_per_session = int(slot.max() - first_slot + 1)
        session_number = np.busday_count(
            np.datetime64("1970-01-01", "D"),
            normalized.to_numpy(dtype="datetime64[D]"),
        )
        return (session_number * slots_per_session + slot - first_slot).astype(np.int64)

    if median_days >= 20:
        return (values.year * 12 + values.month).astype(np.int64)

    if median_days >= 4:
        return (values.to_period("W").asi8 - values.to_period("W").asi8.min()).astype(np.int64)

    if calendar_id:
        import pandas_market_calendars as mcal

        calendar = mcal.get_calendar(calendar_id)
        sessions = calendar.valid_days(
            start_date=unique.min().normalize(),
            end_date=unique.max().normalize(),
        ).tz_localize(None)
        positions = sessions.get_indexer(values.normalize().tz_localize(None))
        if np.all(positions >= 0):
            return positions.astype(np.int64)

    return unique.get_indexer(values).astype(np.int64)


def _build_val_df_with_priming(
    full_val_source: pd.DataFrame,
    *,
    entity_col: str,
    date_col: str,
    val_start: pd.Timestamp,
    lookback: int,
    min_observed_fraction: float = DEFAULT_MIN_OBSERVED_FRACTION,
) -> pd.DataFrame:
    # 中文说明
    # 对每个标的，保留验证期之前用于补足历史的行以及验证期内的所有行。
    #
    # 验证期之前的行提供预测首个验证目标所需的输入窗口。
    # 这些行的标签不会作为验证目标输出，因为每个标的的序列位置
    # 都从其网格内的索引 `lookback` 开始，
    # 而保留的历史尾段长度使首个目标落在 val_start。
    #
    # 历史尾段按观测数计量，窗口则按日历周期数计量。
    # 报价稀疏的标的需要保留更多历史观测，才能填满窗口。
    # 取 `lookback` 个观测总能覆盖至少 `lookback` 个周期，
    # 因此无论报价是否稀疏，首个窗口都会存在。但其中大部分单元格可能是
    # 补入的，导致它无法通过观测占比检验，而同一标的在历史数据更充足的
    # 生产环境中却能通过检验。按观测占比确定历史尾段的长度，
    # 就能消除首个验证窗口与后续各窗口之间的
    # 这一差异。
    """Per-symbol, keep the pre-validation priming rows plus all validation rows.

    Pre-validation rows provide the input window for the first validation
    target prediction; their labels are not emitted as val targets because
    sequence positions start at index `lookback` within each symbol's grid,
    and the priming tail is sized so the first target falls at val_start.

    The tail is counted in observations but the window is counted in calendar
    periods, and a sparsely quoted symbol needs more of the former to fill the
    latter. Taking `lookback` observations always spans at least `lookback`
    periods, so the first window exists either way - but it can be mostly
    inserted cells and fail the observed-fraction test that the same symbol
    passes in production, where more history is available. Sizing the tail by
    the fraction removes that difference between the first validation window
    and every later one.
    """
    priming_rows = int(np.ceil(lookback / max(min_observed_fraction, 1e-9)))
    pieces: list[pd.DataFrame] = []
    for _, sym_df in full_val_source.groupby(entity_col, sort=False):
        sym_df = sym_df.sort_values(date_col, kind="stable")
        is_val = sym_df[date_col] >= val_start
        context_tail = sym_df.loc[~is_val].tail(priming_rows)
        val_part = sym_df.loc[is_val]
        if context_tail.empty and val_part.empty:
            continue
        pieces.append(pd.concat([context_tail, val_part], ignore_index=True))
    if not pieces:
        return full_val_source.iloc[0:0].copy()
    return pd.concat(pieces, ignore_index=True)


def _ensure_sequence_periods(
    dataset_pd: pd.DataFrame,
    *,
    date_col: str,
    calendar_id: str | None,
) -> None:
    cache_key = (
        date_col,
        calendar_id,
        len(dataset_pd),
        dataset_pd[date_col].iloc[0] if len(dataset_pd) else None,
        dataset_pd[date_col].iloc[-1] if len(dataset_pd) else None,
    )
    if (
        _SEQUENCE_PERIOD_COL not in dataset_pd.columns
        or dataset_pd.attrs.get(_SEQUENCE_PERIOD_CACHE_ATTR) != cache_key
    ):
        dataset_pd[_SEQUENCE_PERIOD_COL] = _sequence_period_numbers(
            dataset_pd[date_col],
            calendar_id=calendar_id,
        )
        dataset_pd.attrs[_SEQUENCE_PERIOD_CACHE_ATTR] = cache_key


def _coerce_boundary(value: pd.Timestamp | str, series: pd.Series) -> pd.Timestamp:
    boundary = pd.Timestamp(value)
    col_tz = getattr(series.dtype, "tz", None)
    if col_tz is not None and boundary.tz is None:
        return boundary.tz_localize(col_tz)
    if col_tz is None and boundary.tz is not None:
        return boundary.tz_localize(None)
    return boundary


def sequence_validation_keys(
    dataset_pd: pd.DataFrame,
    splits: list[dict],
    *,
    label_col: str,
    date_col: str,
    entity_col: str,
    lookback: int,
    calendar_id: str | None = None,
    max_predict_sequences: int = 0,
    min_observed_fraction: float = DEFAULT_MIN_OBSERVED_FRACTION,
    max_consecutive_gap: int = DEFAULT_MAX_CONSECUTIVE_GAP,
) -> pl.DataFrame:
    # 中文说明
    # 返回与序列模型可预测的验证样本精确对应的键。
    #
    # ``max_predict_sequences`` 限制每折抽取的窗口数，采用与训练时
    # ``max_train_sequences`` 相同的等间距采样规则，
    # 并同样保证覆盖所有标的。该值必须与同一折中传给
    # :func:`prepare_fold_sequence_stores` 的值一致，因为校验已发布的预测结果时，
    # 以这些键为准。
    """Return the exact validation keys a sequence model may predict.

    ``max_predict_sequences`` caps the windows drawn per fold, using the same
    even-spacing rule and full-symbol-coverage guarantee that
    ``max_train_sequences`` applies to training. It must match what
    :func:`prepare_fold_sequence_stores` is given for the same fold, because these
    keys are the contract the published predictions are checked against.
    """
    _ensure_sequence_periods(dataset_pd, date_col=date_col, calendar_id=calendar_id)
    use_cols = [date_col, entity_col, label_col, _SEQUENCE_PERIOD_COL]
    frames: list[pl.DataFrame] = []
    for split in splits:
        val_start = _coerce_boundary(split["val_start"], dataset_pd[date_col])
        val_end = _coerce_boundary(split["val_end"], dataset_pd[date_col])
        val_mask = dataset_pd[date_col].between(val_start, val_end, inclusive="both")
        source = dataset_pd.loc[(dataset_pd[date_col] < val_start) | val_mask, use_cols]
        val_df = _build_val_df_with_priming(
            source,
            entity_col=entity_col,
            date_col=date_col,
            val_start=val_start,
            lookback=lookback,
            min_observed_fraction=min_observed_fraction,
        )
        _, _, timestamps, entities, valid_positions = _build_symbol_arrays(
            val_df,
            feature_names=[],
            label_col=label_col,
            date_col=date_col,
            entity_col=entity_col,
            lookback=lookback,
            min_observed_fraction=min_observed_fraction,
            max_consecutive_gap=max_consecutive_gap,
            emit_gap_mask=False,
            min_end_timestamp=val_start,
        )
        sampled = _sample_sequence_positions(
            np.asarray([len(positions) for positions in valid_positions], dtype=np.int64),
            max_predict_sequences,
        )
        rows = [
            {
                "symbol": entities[symbol_id],
                "timestamp": pd.Timestamp(timestamps[symbol_id][position]),
                "fold": int(split["fold"]),
            }
            for symbol_id, positions in enumerate(valid_positions)
            for position in (
                positions if sampled[symbol_id] is None else positions[sampled[symbol_id]]
            )
        ]
        if rows:
            frames.append(pl.from_dicts(rows))
    if not frames:
        return pl.DataFrame(
            schema={"symbol": pl.String, "timestamp": pl.Datetime("ns"), "fold": pl.Int64}
        )
    expected = pl.concat(frames).sort("symbol", "timestamp", "fold")
    if expected.n_unique(["symbol", "timestamp", "fold"]) != expected.height:
        raise ValueError("sequence request produced duplicate expected prediction keys")
    return expected


def prepare_fold_sequence_stores(
    dataset_pd: pd.DataFrame,
    *,
    train_mask: pd.Series,
    val_mask: pd.Series,
    feature_names: list[str],
    label_col: str,
    date_col: str,
    entity_col: str,
    lookback: int,
    max_train_sequences: int = 0,
    max_predict_sequences: int = 0,
    train_sequence_stride: int = 0,
    temporal_by_fold=None,
    temporal_keys: list[str] | None = None,
    temporal_feature_names: list[str] | None = None,
    fold_id: int | None = None,
    val_start: pd.Timestamp | str | None = None,
    calendar_id: str | None = None,
    min_observed_fraction: float = DEFAULT_MIN_OBSERVED_FRACTION,
    max_consecutive_gap: int = DEFAULT_MAX_CONSECUTIVE_GAP,
) -> tuple[SequenceStore, SequenceStore, dict[str, int]]:
    # 中文说明
    # 为一折构建标准化的训练和验证序列存储。
    #
    # 提供 ``val_start`` 时，每个标的的验证序列使用该标的在
    # 验证期之前的最后 ``lookback`` 个可观测行，以及验证期内的
    # 各行。这些数据包括训练期结束后的标签缓冲期。
    # 跨越缺失的预期观测周期的窗口会被排除。
    #
    # 当 ``val_start`` 为 None 时，验证序列从验证切片内的
    # ``lookback`` 位置开始，因此每折验证期的前
    # ``lookback`` 个交易日都会被舍弃。调用方应传入
    # ``val_start``，使验证窗口与生产环境中的窗口对齐。
    """Build normalized train/validation sequence stores for a fold.

    When ``val_start`` is provided, validation sequences use each symbol's
    last ``lookback`` observable rows before validation plus its validation
    rows. This includes a label-buffer period after the training endpoint.
    Windows that cross a missing expected observation period are excluded.

    When ``val_start`` is None, val sequences start at position
    ``lookback`` within the val slice, which discards the first
    ``lookback`` trading days of each val fold. Callers should pass
    ``val_start`` so the val window aligns with production.
    """

    _ensure_sequence_periods(dataset_pd, date_col=date_col, calendar_id=calendar_id)
    feature_names = [name for name in feature_names if name not in GAP_MASK_FEATURES]
    use_cols = [date_col, entity_col, label_col, _SEQUENCE_PERIOD_COL, *feature_names]
    val_start_ts: pd.Timestamp | None
    if val_start is None:
        val_start_ts = None
    else:
        val_start_ts = _coerce_boundary(val_start, dataset_pd[date_col])

    if (
        temporal_by_fold is not None
        and temporal_keys
        and temporal_feature_names
        and fold_id is not None
    ):
        from utils.modeling import replace_temporal_columns

        train_df = replace_temporal_columns(
            dataset_pd,
            train_mask,
            temporal_by_fold,
            temporal_keys,
            temporal_feature_names,
            fold_id,
        )[use_cols].copy()

        if val_start_ts is not None:
            context_mask = dataset_pd[date_col] < val_start_ts
            full_val_source = replace_temporal_columns(
                dataset_pd,
                context_mask | val_mask,
                temporal_by_fold,
                temporal_keys,
                temporal_feature_names,
                fold_id,
            )[use_cols]
            val_df = _build_val_df_with_priming(
                full_val_source,
                entity_col=entity_col,
                date_col=date_col,
                val_start=val_start_ts,
                lookback=lookback,
                min_observed_fraction=min_observed_fraction,
            ).copy()
        else:
            val_df = replace_temporal_columns(
                dataset_pd,
                val_mask,
                temporal_by_fold,
                temporal_keys,
                temporal_feature_names,
                fold_id,
            )[use_cols].copy()
    else:
        train_df = dataset_pd.loc[train_mask, use_cols].copy()

        if val_start_ts is not None:
            context_mask = dataset_pd[date_col] < val_start_ts
            full_val_source = dataset_pd.loc[context_mask | val_mask, use_cols]
            val_df = _build_val_df_with_priming(
                full_val_source,
                entity_col=entity_col,
                date_col=date_col,
                val_start=val_start_ts,
                lookback=lookback,
            ).copy()
        else:
            val_df = dataset_pd.loc[val_mask, use_cols].copy()

    train_features, train_targets, train_timestamps, train_entities, train_positions = (
        _build_symbol_arrays(
            train_df,
            feature_names=feature_names,
            label_col=label_col,
            date_col=date_col,
            entity_col=entity_col,
            lookback=lookback,
            min_observed_fraction=min_observed_fraction,
            max_consecutive_gap=max_consecutive_gap,
        )
    )
    val_features, val_targets, val_timestamps, val_entities, val_positions = _build_symbol_arrays(
        val_df,
        feature_names=feature_names,
        label_col=label_col,
        date_col=date_col,
        entity_col=entity_col,
        lookback=lookback,
        min_observed_fraction=min_observed_fraction,
        max_consecutive_gap=max_consecutive_gap,
        min_end_timestamp=val_start_ts,
    )

    if not train_features or not val_features:
        empty = SequenceStore(
            [], [], [], [], np.array([], dtype=np.int32), np.array([], dtype=np.int32), lookback
        )
        return (
            empty,
            empty,
            {
                "train_symbols": len(train_entities),
                "val_symbols": len(val_entities),
                "train_sequences": 0,
                "val_sequences": 0,
            },
        )

    means, stds = _compute_feature_stats(train_features, n_passthrough=len(GAP_MASK_FEATURES))
    _normalize_feature_arrays(train_features, means, stds)
    _normalize_feature_arrays(val_features, means, stds)

    train_symbol_idx, train_end_idx = _build_sequence_index(
        train_positions, train_entities, max_train_sequences, train_sequence_stride
    )
    val_symbol_idx, val_end_idx = _build_sequence_index(
        val_positions, val_entities, max_predict_sequences
    )

    train_store = SequenceStore(
        features=train_features,
        targets=train_targets,
        timestamps=train_timestamps,
        entities=train_entities,
        symbol_idx=train_symbol_idx,
        end_idx=train_end_idx,
        lookback=lookback,
        feature_mean=means.copy(),
        feature_scale=stds.copy(),
    )
    val_store = SequenceStore(
        features=val_features,
        targets=val_targets,
        timestamps=val_timestamps,
        entities=val_entities,
        symbol_idx=val_symbol_idx,
        end_idx=val_end_idx,
        lookback=lookback,
        feature_mean=means.copy(),
        feature_scale=stds.copy(),
    )

    return (
        train_store,
        val_store,
        {
            "train_symbols": train_store.n_symbols,
            "val_symbols": val_store.n_symbols,
            "train_sequences": train_store.n_sequences,
            "val_sequences": val_store.n_sequences,
        },
    )
