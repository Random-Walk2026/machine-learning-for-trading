# 中文说明
# 第 15 章笔记本与案例研究中的双重机器学习（DML）共用的因果推断工具。
#
# 提供以下函数：
# - block_permute()：保留自相关性的分块置换
# - manual_dml_timeseries()：设有隔离期的向前滚动 DML
# - run_dml_analysis()：完整的 DML 流程（朴素估计 + DML + 反驳检验）
#
# 教学笔记本（02-04, 07）和案例研究 09_causal_dml.py 使用这些函数。
"""Shared causal inference utilities for Ch15 notebooks and case study DML.

Provides:
- block_permute(): Block permutation preserving autocorrelation
- manual_dml_timeseries(): Walk-forward DML with embargo
- run_dml_analysis(): Full DML pipeline (naive + DML + refutation)

Used by teaching notebooks (02-04, 07) and case study 09_causal_dml.py.
"""

from __future__ import annotations

import os

# HistGradientBoostingRegressor 使用 OMP 并行构建直方图，
# 跨线程的浮点归约顺序不确定，因此只有固定线程数，
# 安慰剂循环的结果才能逐位复现。
#
# 仅在此处设置 OMP_NUM_THREADS 无法做到这一点。每个笔记本都先导入
# case_studies.research（并通过它导入 sklearn），再导入本模块，因此执行到这一行时，OpenMP 和
# OpenBLAS 运行时都已读取该变量。用 threadpoolctl 实测，
# 按笔记本的导入顺序，即使 os.environ 显示为 1，openmp 线程池仍有 16 个线程，openblas
# 线程池仍有 24 个。保留这项环境变量设置，是因为先导入本模块时它确实有效，
# 但真正能确保线程限制生效的是下方的 DML_THREAD_LIMIT。该限制会记入解析后的规格，
# 因此线程数不同的两次运行不能共用同一标识。
os.environ.setdefault("OMP_NUM_THREADS", "1")

# 此处采用固定值。若使用 -1 这类由主机决定实际线程数的值，线程数就会因机器而异，
# 结果标识也无法在不同读者的硬件上保持一致。
DML_THREAD_LIMIT = 1
# 2026-09-10 版本 1 -> 2：分块置换反驳检验从比较原始效应
# 改为比较 HAC t 统计量。这会改变一个已登记的值，
# 因此运行标识也必须改变。因果分析记录没有迁移途径，所以每个案例研究的每条
# 因果分析记录都要重新拟合，不能只换一个键。这是有意承担的代价：
# 已存储的 refutation_p 若按原始效应计算，就会使检验过于宽松，始终偏向
# "Passes"。两种结果之间无法通过算术运算换算，
# 因为从未记录过 t 统计量尺度上的抽样值。
CAUSAL_RUNNER_VERSION = 2

import importlib.metadata
import json
import platform
import re
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from statsmodels.regression.linear_model import OLS
from threadpoolctl import threadpool_limits

from utils.modeling import RANDOM_SEED, seed_everything

if TYPE_CHECKING:
    from case_studies.research.workspace import Study


from case_studies.utils.preview_fields import DML_PREVIEW_FIELDS as _DML_PREVIEW_FIELDS
from case_studies.utils.warning_policy import warn_the_reader


@dataclass(frozen=True)
class DMLResearchContext:
    analysis: pd.DataFrame
    treatment_col: str
    outcome_col: str
    confounder_cols: tuple[str, ...]
    time_col: str
    entity_col: str
    n_folds: int
    embargo: int
    n_placebo: int
    block_size: int
    seed: int
    horizon: int
    expected_step: pd.Timedelta
    nuisance_params: dict[str, Any]
    runtime_provenance: dict[str, Any]


def observation_step(frame: Any, date_col: str = "timestamp") -> pd.Timedelta:
    # 中文说明
    # 测量 *frame* 中相邻决策时点的间隔。
    #
    # 将 ``date_col`` 的值去重并排序，返回相邻值之间最常见的间隔，
    # 即面板实际记录观测值的时间步长。交易时段之间、
    # 周末和节假日都会出现较长间隔。取众数而非
    # 最小值或均值，即可排除这些间隔的影响。
    #
    # 接受 Polars 或 pandas 数据框，也接受任何可通过
    # ``__getitem__`` 访问该列的对象。
    """Measure the spacing between consecutive decision times in *frame*.

    Returns the most common gap between distinct sorted values of ``date_col``,
    which is the observation grid the panel is actually recorded on. Sessions,
    weekends and holidays introduce larger gaps; taking the mode rather than the
    minimum or the mean makes those irrelevant.

    Accepts a Polars or pandas frame, or anything exposing the column through
    ``__getitem__``.
    """
    column = frame[date_col]
    values = pd.Series(column.to_list() if hasattr(column, "to_list") else list(column))
    stamps = pd.to_datetime(values).drop_duplicates().sort_values()
    if len(stamps) < 2:
        raise ValueError(f"{date_col!r} has fewer than two distinct values; no grid to measure")
    gaps = stamps.diff().dropna()
    return pd.Timedelta(gaps.mode().iloc[0])


def embargo_from_buffer(
    label_buffer: str,
    *,
    periods_per_year: int | None = None,
    observed_step: str | pd.Timedelta | None = None,
) -> int:
    # 中文说明
    # 将标签缓冲期字符串转换为隔离期所含的整数周期数。
    #
    # 隔离期以*观测周期*计数，因此要把一段时长
    # 换算为周期数，必须知道每个观测周期有多长。传入
    # ``observed_step``（在待分析的数据框上调用 :func:`observation_step`
    # 即可得到），便可准确换算出覆盖整个缓冲期所需的
    # 周期数，向上取整，至少为一。
    #
    # 如果不传入 ``observed_step``，换算就会按时间单位对 K 线时长采用固定假设，
    # 仅在相应假设成立时才正确：
    #
    # - D：每 ``value`` 天计一个周期，适用于日频观测网格
    # - H/h：一天所含的 ``value`` 小时 K 线数，因此对于 8 小时 K 线，"8H" 对应
    #   一天的隔离期
    # - M：若 ``periods_per_year=12``，则为 ``value`` 个月度分组，否则为
    #   ``value`` 个月 x 21 个交易日
    # - T/min：15 分钟内包含的 ``value`` 分钟时段数，这假定
    #   面板按 15 分钟 K 线记录
    #
    # 最后一个假设尤其容易出问题：换算结果偏差的倍数恰好是
    # 假定 K 线时长与实际时长之比，而结果本身
    # 看不出这一偏差。无论面板的记录频率如何，"15min" 缓冲期都会被换算为一个周期，
    # 因此在一分钟观测网格上，十五分钟标签对应的隔离期
    # 只有一分钟。对任何日内面板都应传入 ``observed_step``，
    # 因为声明的 K 线时长可能与实际数据文件不符。
    #
    # 按月计的缓冲期没有固定时长，传入 ``observed_step`` 时会被拒绝；
    # 应使用 ``periods_per_year`` 分支处理。
    """Convert a label buffer string to an integer embargo period count.

    The embargo is counted in *observation periods*, so converting a duration
    into one requires knowing how long an observation period is. Pass
    ``observed_step`` — from :func:`observation_step` on the frame being
    analysed — and the conversion is exact: the number of periods spanning the
    buffer, rounded up, at least one.

    Without ``observed_step`` the conversion falls back to a fixed assumption
    about bar size per unit, which is correct only when that assumption holds:

    - D: one period per ``value`` days, correct on a daily grid
    - H/h: the number of ``value``-hour bars in one day, so "8H" gives a
      one-day embargo on 8-hour bars
    - M: ``value`` monthly groups when ``periods_per_year=12``, else
      ``value`` months x 21 trading days
    - T/min: the number of ``value``-minute spans in 15 minutes, which assumes
      the panel is recorded in 15-minute bars

    That last assumption is the one that bites, because it is wrong by exactly
    the ratio between the assumed bar and the real one, and nothing in the result
    shows it. A "15min" buffer resolves to a single period whatever the panel is
    recorded at, so on a one-minute grid it yields a one-minute embargo against a
    fifteen-minute label. Pass ``observed_step`` on any sub-daily panel rather
    than relying on the declared bar size, which can disagree with the artifacts.

    A month buffer has no fixed length and is rejected when ``observed_step`` is
    supplied; use the ``periods_per_year`` branch for it.
    """
    import math
    import re

    if observed_step is not None:
        step = pd.Timedelta(observed_step)
        if step <= pd.Timedelta(0):
            raise ValueError(f"observed_step must be positive, got {observed_step!r}")
        # pandas 已弃用表示小时的大写别名，但在 setup.yaml 中手工编写的
        # 缓冲期设置仍在使用它。
        normalized = re.sub(r"(?<=\d)H\b", "h", label_buffer.strip())
        if re.match(r"\d+\s*M\b", normalized):
            raise ValueError(
                f"A month buffer ({label_buffer!r}) has no fixed length, so it cannot be "
                f"divided by an observation step. Use the periods_per_year branch by "
                f"omitting observed_step."
            )
        span = pd.Timedelta(normalized)
        # 将下限设为一个周期，是为了让短于一根 K 线的缓冲期仍能
        # 隔离标签确定时所在的那根 K 线。零长度缓冲期则不同：
        # 它表示标签在本行时间戳对应的时刻就已确定，因此
        # 没有需要隔离的观测，设置下限反倒会凭空产生案例研究
        # 未要求的间隔。下方的 `periods_per_year` 分支对同一声明返回零，
        # 两种换算必须一致。
        if span == pd.Timedelta(0):
            return 0
        return max(1, math.ceil(span / step))

    match = re.match(r"(\d+)(D|H|h|M|T|min)", label_buffer.strip())
    if not match:
        raise ValueError(f"Cannot parse label_buffer: {label_buffer}")
    value, unit = int(match.group(1)), match.group(2)
    # 下方按单位换算的表达式中有以输入值为除数的运算，且所有表达式都会立即求值，
    # 所以此前输入值为零时，任何单位都会触发异常，包括 D 分支；若能执行到该分支，
    # 它本应原样返回零。若结果在本行时间戳对应的时刻就已确定，
    # 案例研究声明的正是零，例如 us_firm_characteristics 中的
    # `labels.horizons`。
    if value == 0:
        return 0
    return {
        "D": value,
        "H": max(1, 24 // value),
        "h": max(1, 24 // value),
        "M": value if periods_per_year == 12 else value * 21,
        "T": max(1, value // 15),
        "min": max(1, value // 15),
    }[unit]


# 分段边界应对应观测序列中真正的缺口，而非日历上
# 规律出现的间隔。此前只要间隔偏离常规步长就切分，导致日频序列
# 每逢周末便被切断，每段只剩五行，容不下两个有实际意义的块，
# 随后短段处理逻辑又将这些行打乱。把容差设为四个
# 步长，日频序列就能跨过周末（三个步长）和长周末（四个步长），
# 同时仍能识别真正的缺口。
GAP_TOLERANCE_CADENCES = 4


def block_permute(
    arr: np.ndarray,
    block_size: int,
    rng: np.random.Generator | None = None,
    groups: np.ndarray | None = None,
    units: np.ndarray | None = None,
    expected_step: str | pd.Timedelta | None = None,
    gap_tolerance: str | pd.Timedelta | None = None,
) -> np.ndarray:
    # 中文说明
    # 以块为单位置换数组，保留自相关结构。
    #
    # 这对时间序列数据的反驳检验至关重要。逐项随机置换
    # 会破坏自相关性，使安慰剂检验过于容易通过。
    #
    # 参数
    # ----------
    # arr : 类数组对象
    #     待置换的数组。
    # block_size : int
    #     置换时保持完整的块的大小。
    # rng : np.random.Generator，可选
    #     用于复现结果的随机数生成器。
    # groups : 类数组对象，可选
    #     每行对应的决策时点，按时间排序。对于单条时间序列，用它
    #     验证每行是否对应一个独立的决策时点。
    # units : 类数组对象，可选
    #     每行所属的面板实体。与 ``groups`` 一起传入时，处理变量在
    #     每个实体内部按块置换，因此 ``block_size`` 计量的是该实体
    #     排序后的决策时点数，而非展平后的面板行数。
    #
    # 返回值
    # -------
    # np.ndarray
    #     经分块置换的数组。
    """Permute array in blocks to preserve autocorrelation structure.

    Essential for refutation tests on time series data. Random permutation
    destroys autocorrelation, making placebo tests too easy to pass.

    Parameters
    ----------
    arr : array-like
        Array to permute.
    block_size : int
        Size of blocks to preserve.
    rng : np.random.Generator, optional
        Random number generator for reproducibility.
    groups : array-like, optional
        Ordered decision time for each row. For a single time series, this
        validates that each row is one decision time.
    units : array-like, optional
        Panel entity for each row. When supplied with ``groups``, treatment is
        block-permuted within each entity, so ``block_size`` counts that
        entity's ordered decision times rather than flattened panel rows.

    Returns
    -------
    np.ndarray
        Block-permuted array.
    """
    arr = np.asarray(arr)
    if rng is None:
        rng = np.random.default_rng()

    segments = _permutation_segments(len(arr), groups, units, expected_step, gap_tolerance)
    result = np.array(arr, copy=True)
    for idx in segments:
        result[idx] = _permute_one_segment(arr[idx], block_size, rng)
    return result


def _permutation_segments(
    n: int,
    groups: np.ndarray | None,
    units: np.ndarray | None,
    expected_step: str | pd.Timedelta | None,
    gap_tolerance: str | pd.Timedelta | None,
) -> list[np.ndarray]:
    # 中文说明
    # 确定分块置换可以在其内部重排数据行的各个最大连续区段。
    #
    # 同一实体的一串连续决策时点构成一个区段。块不会跨越
    # 区段边界，因为边界两侧的行在时间序列中并不相邻：它们
    # 或者属于不同实体，或者属于同一实体但中间有缺口。
    #
    # 序列的切分位置统一由此处确定。``block_permute`` 在这些区段内置换，
    # ``_immobile_masks`` 则统计其中无法移动的行，因此
    # 两者的分段方式始终一致。
    """The maximal stretches of rows a block permutation may reorder within.

    One entity's uninterrupted run of decision times is one segment. Blocks never cross
    a segment boundary, because the rows on either side are not adjacent in time - they
    belong to different entities, or to the same entity either side of a gap.

    This is the single definition of where the series is cut. ``block_permute`` permutes
    within these segments and ``_immobile_masks`` counts what they leave standing, so
    the two can never disagree about the segmentation.
    """
    if units is not None:
        if groups is None:
            raise ValueError("groups are required when units are supplied")
        group_arr = np.asarray(groups)
        unit_arr = np.asarray(units)
        if len(group_arr) != n or len(unit_arr) != n:
            raise ValueError("groups and units must have the same length as arr")
        segments: list[np.ndarray] = []
        for unit in pd.unique(unit_arr):
            idx = np.flatnonzero(unit_arr == unit)
            unit_groups = group_arr[idx]
            if len(unit_groups) > 1 and np.any(unit_groups[1:] <= unit_groups[:-1]):
                raise ValueError("groups must be strictly increasing within each unit")
            segments.extend(
                idx[bounds]
                for bounds in _contiguous_runs(unit_groups, expected_step, gap_tolerance)
            )
        return segments

    if groups is not None:
        group_arr = np.asarray(groups)
        if len(group_arr) != n:
            raise ValueError("groups must have the same length as arr")
        if len(np.unique(group_arr)) != n:
            raise ValueError("units are required when decision times contain multiple rows")
        if n > 1 and np.any(group_arr[1:] <= group_arr[:-1]):
            raise ValueError("groups must be strictly increasing")
        positions = np.arange(n)
        return [
            positions[bounds]
            for bounds in _contiguous_runs(group_arr, expected_step, gap_tolerance)
        ]

    return [np.arange(n)]


def _contiguous_runs(
    group_arr: np.ndarray,
    expected_step: str | pd.Timedelta | None,
    gap_tolerance: str | pd.Timedelta | None,
) -> list[slice]:
    # 中文说明
    # 对于单个实体已排好时间顺序的决策时点，在相邻间隔超过容差处切分。
    """Split one entity's ordered decision times wherever the gap exceeds the tolerance."""
    n = len(group_arr)
    if expected_step is None or n <= 1:
        return [slice(0, n)]
    cadence = pd.Timedelta(expected_step)
    tolerance = (
        pd.Timedelta(gap_tolerance)
        if gap_tolerance is not None
        else GAP_TOLERANCE_CADENCES * cadence
    )
    timestamps = pd.to_datetime(group_arr, utc=True)
    steps = np.asarray(timestamps[1:] - timestamps[:-1])
    boundaries = np.flatnonzero(steps > tolerance) + 1
    if not boundaries.size:
        return [slice(0, n)]
    starts = np.r_[0, boundaries]
    stops = np.r_[boundaries, n]
    return [slice(int(a), int(b)) for a, b in zip(starts, stops, strict=True)]


def _permute_one_segment(
    values: np.ndarray, block_size: int, rng: np.random.Generator
) -> np.ndarray:
    # 中文说明
    # 在一个连续区段内，以整块为单位重新排序。
    """Reorder whole blocks within one uninterrupted stretch."""
    n = len(values)
    n_blocks = n // block_size
    if n_blocks < 2:
        # 区段容不下两个块，因此按当前块大小无法置换。
        # 原样返回该区段，可以保留调用方要求的依赖结构；
        # 打乱区段则恰好会破坏这种结构。旧实现 `rng.permutation(arr)`
        # 就曾这样打乱日频序列中每个以周末为界的区段。
        # 若一次调用完全没有产生置换，由
        # `_assert_placebo_permutation_possible` 检出，无须在此处理：在面板内，
        # 某个较短实体的序列保持原样、其他实体的序列发生置换，是正确的行为。
        return np.array(values, copy=True)

    pieces = [
        values[idx * block_size : (idx + 1) * block_size] for idx in rng.permutation(n_blocks)
    ]

    # 末尾不足一个整块的行保持原位。这是分块置换本身的
    # 性质，与数据无关：无论区段有多长，只要长度不是块大小的整数倍，
    # 就会出现这种情况。
    remainder_start = n_blocks * block_size
    if remainder_start < n:
        pieces.append(values[remainder_start:])

    return np.concatenate(pieces)


def _immobile_masks(
    n: int, block_size: int, segments: list[np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    # 中文说明
    # 找出任何一次抽样都无法移动的行，并按两种互不相关的原因分别标记。
    #
    # 第一个掩码标记所在区段短到容不下两个块的行。由于区段长度
    # 相对于块大小不足，这些行被固定在原位，在每次安慰剂抽样中都保留观测值。
    # 如果这类行占比很大，反驳检验就无法提供有意义的信息，
    # 因此有必要提醒调用方。
    #
    # 第二个掩码标记区段长度不是块大小整数倍时，
    # 末尾不足一块的行。这些行也始终不动，但这是分块置换本身的性质，
    # 无论如何选择间隔容差都无法消除，为了移动这些行而缩小块大小
    # 也不合适。因此只报告这类行，不发出警告。
    """Which rows no draw can move, split by the two unrelated reasons.

    The first mask is rows in a segment too short to hold two blocks. Those are frozen
    because of how the data is shaped against the block size, they carry their observed
    values into every placebo, and a large share of them makes the refutation
    uninformative - which is worth telling the caller about.

    The second is the trailing remainder of a segment whose length is not a multiple of
    the block size. Those rows also never move, but for a reason intrinsic to block
    permutation that no choice of gap tolerance can remove, and shrinking the block size
    to chase them is the wrong response. They are reported, not warned about.
    """
    short = np.zeros(n, dtype=bool)
    remainder = np.zeros(n, dtype=bool)
    for idx in segments:
        n_blocks = len(idx) // block_size
        if n_blocks < 2:
            short[idx] = True
        elif n_blocks * block_size < len(idx):
            remainder[idx[n_blocks * block_size :]] = True
    return short, remainder


def _walk_forward_indices(
    n_rows: int,
    n_folds: int,
    embargo: int,
    groups: np.ndarray | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    # 中文说明
    # 以数据行或同一决策时点的完整分组为单位，构建扩展窗口交叉验证折。
    """Build expanding-window folds in rows or complete decision-time groups."""
    if groups is None:
        fold_size = n_rows // (n_folds + 1)
        if fold_size == 0:
            raise ValueError(
                f"{n_folds}-fold walk-forward needs at least {n_folds + 1} rows, got {n_rows}."
            )
        folds = []
        for fold in range(n_folds):
            train_end = (fold + 1) * fold_size
            test_start = train_end + embargo
            test_end = min(test_start + fold_size, n_rows)
            folds.append((np.arange(0, train_end), np.arange(test_start, test_end)))
        return folds

    group_arr = np.asarray(groups)
    if len(group_arr) != n_rows:
        raise ValueError("groups must have the same length as the input arrays")
    group_starts = np.flatnonzero(np.r_[True, group_arr[1:] != group_arr[:-1]])
    ordered_groups = group_arr[group_starts]
    if len(np.unique(ordered_groups)) != len(ordered_groups) or (
        len(ordered_groups) > 1 and np.any(ordered_groups[1:] < ordered_groups[:-1])
    ):
        raise ValueError("groups must be sorted and contiguous")

    # 每折的宽度为 `len(ordered_groups) // (n_folds + 1)` 个决策时点。由于使用整数除法，
    # 只要面板中完整决策时点的数量少于折数，
    # 宽度就为 0。此时所有训练切片和测试切片都为空，后续会跳过每一折，
    # 最终基于零个观测返回 NaN 估计值，却不抛出异常。调用方检查的是
    # 行数（`(n_folds + 1) * 50 + n_folds * embargo`），横截面很宽的面板
    # 只用少数几个日期就能达到要求。对 us_firm_characteristics/09_causal_dml 设置 10,000 行上限后实测：
    # 8,180 行，4 个完整的月度决策时点，
    # 5 折，`4 // 6 == 0`，完整摘要照常打印，DML 效应为 nan。
    #
    # 折划分对数量的要求针对的是决策时点，因此统一在这里检查，
    # 也就是实际构建折划分的地方，无须各调用方分别检查。
    fold_size = len(ordered_groups) // (n_folds + 1)
    if fold_size == 0:
        raise ValueError(
            f"{n_folds}-fold walk-forward needs at least {n_folds + 1} complete decision "
            f"times, got {len(ordered_groups)}. On a panel the fold geometry is sized in "
            f"decision times, not rows, so a row-count minimum does not constrain it."
        )
    folds = []
    for fold in range(n_folds):
        train_end = (fold + 1) * fold_size
        test_start = train_end + embargo
        test_end = min(test_start + fold_size, len(ordered_groups))
        train_groups = ordered_groups[:train_end]
        test_groups = ordered_groups[test_start:test_end]
        folds.append(
            (
                np.flatnonzero(np.isin(group_arr, train_groups)),
                np.flatnonzero(np.isin(group_arr, test_groups)),
            )
        )
    return folds


def manual_dml_timeseries(
    Y: np.ndarray,
    T: np.ndarray,
    X: np.ndarray,
    n_folds: int = 5,
    embargo: int = 21,
    model_y=None,
    model_t=None,
    return_residuals: bool = False,
    hac_maxlags: int | None = None,
    horizon: int | None = None,
    groups: np.ndarray | None = None,
    thread_limit: int = DML_THREAD_LIMIT,
) -> dict:
    # 中文说明
    # 对时序数据执行设有隔离期的向前滚动 DML。
    #
    # 遵循 Chernozhukov et al. (2017) 和 de Prado (2018) 的方法：
    # 1. 按时间顺序将数据划分为 K 折（不随机划分）
    # 2. 每一折都用较早的数据训练，在较晚的数据上预测
    # 3. 在训练集与测试集之间设置隔离期，防止自相关导致信息泄漏
    # 4. 使用 HAC 标准误考虑残差自相关
    #
    # 参数
    # ----------
    # Y : 数组
    #     结果变量。
    # T : 数组
    #     处理变量。
    # X : 数组
    #     混杂变量矩阵。
    # n_folds : int
    #     按时间划分的折数。
    # embargo : int
    #     训练集与测试集之间相隔的周期数。
    # model_y, model_t : sklearn 估计器，可选
    #     分别估计 E[Y|X] 和 E[T|X] 的辅助模型。
    # return_residuals : bool
    #     若为 True，则在结果字典中包含残差数组。
    # hac_maxlags : int 或 None
    #     HAC（Newey-West）带宽。若已指定，直接采用该值。若为 None，则
    #     根据 `horizon` 确定（见下文）。
    # horizon : int 或 None
    #     以观测周期数表示的标签期限。相互重叠的 h 期远期收益率
    #     会产生 MA(h-1) 结构，因此 HAC 带宽必须满足
    #     L >= h - 1。当 `hac_maxlags` 为 None 时，若给定 `horizon`，
    #     带宽取 `max(horizon - 1, cube-root-of-n)`，否则
    #     仅采用立方根法则。对于期限
    #     >= ~10 个周期的重叠标签，应传入此参数，否则会低估标准误，
    #     高估 t 统计量。
    # groups : 类数组对象或 None
    #     每个观测所属的决策时点分组，按时间排序。对于面板数据，
    #     应传入时间戳列，使折划分和隔离期均以同一决策时点的完整分组
    #     为单位，避免任意按行切分。
    #
    # 返回值
    # -------
    # dict
    #     键包括 theta, se_iid, se_hac, t_stat_iid, t_stat_hac, p_value_hac,
    #     n_obs, n_periods, hac_maxlags, covariance_type。若 return_residuals 为真，
    #     还包括 Y_res, T_res。
    #
    #     若传入 groups，`covariance_type` 为 "driscoll_kraay"；
    #     若未传入，则为 "newey_west"；若稳健协方差估计未能给出可用结果，
    #     则为 "failed"。取值为 "failed" 时，`se_hac`、
    #     `t_stat_hac` 和 `p_value_hac` 均为 NaN，`hac_maxlags` 为 0，
    #     `se_iid` 仍以自己的字段名保存 HC0 标准误。
    #     此处有意返回 NaN：如果回退到 HC0，却以
    #     `se_hac` 的名义返回，就会报告比正确值更小的标准误和 p 值，
    #     而任何不读取
    #     `covariance_type` 的调用方都会误以为这是稳健估计结果。
    """Walk-forward DML with embargo for temporal data.

    Follows Chernozhukov et al. (2017) and de Prado (2018):
    1. Split data into K temporal folds (not random)
    2. For each fold, train on earlier data, predict on later
    3. Embargo gap between train and test prevents autocorrelation leakage
    4. HAC standard errors account for residual autocorrelation

    Parameters
    ----------
    Y : array
        Outcome variable.
    T : array
        Treatment variable.
    X : array
        Confounder matrix.
    n_folds : int
        Number of temporal folds.
    embargo : int
        Gap periods between train and test sets.
    model_y, model_t : sklearn estimator, optional
        Nuisance models for E[Y|X] and E[T|X].
    return_residuals : bool
        If True, include residual arrays in result dict.
    hac_maxlags : int or None
        HAC (Newey-West) bandwidth. If given, used verbatim. If None, resolved
        from `horizon` (see below).
    horizon : int or None
        Label horizon in observation periods. Overlapping h-period forward
        returns induce MA(h-1) structure, so the HAC bandwidth must satisfy
        L >= h - 1. When `hac_maxlags` is None, the bandwidth is
        `max(horizon - 1, cube-root-of-n)` if `horizon` is given, else the
        cube-root rule alone. Pass this for any overlapping label of horizon
        >= ~10 periods, or the standard error is understated and the
        t-statistic overstated.
    groups : array-like or None
        Ordered decision-time group for each observation. For panel data,
        supply the timestamp column so folds and embargoes operate on complete
        decision times rather than arbitrary rows.

    Returns
    -------
    dict
        Keys: theta, se_iid, se_hac, t_stat_iid, t_stat_hac, p_value_hac,
        n_obs, n_periods, hac_maxlags, covariance_type. If return_residuals:
        also Y_res, T_res.

        `covariance_type` is "driscoll_kraay" when groups were supplied,
        "newey_west" when they were not, and "failed" when the robust
        covariance did not produce a usable one. On "failed", `se_hac`,
        `t_stat_hac` and `p_value_hac` are NaN and `hac_maxlags` is 0;
        `se_iid` still carries the HC0 standard error under its own name.
        The NaN is deliberate: a fallback that returns HC0 under the name
        `se_hac` reports a smaller standard error and a smaller p-value than
        the correct one, and every caller that does not read
        `covariance_type` takes it for a robust result.
    """
    # 在实际拟合辅助模型的位置固定线程数，这样限制对所有调用方都生效，
    # 包括 run_dml_analysis、直接调用它的六个案例研究 DML 阶段，以及
    # 自行调用本函数并使用默认 HistGradientBoostingRegressor 的
    # 第 15 章笔记本。模块级通过 setdefault 对 OMP_NUM_THREADS 的设置
    # 对这些调用方都不起作用，因为 sklearn 已先行导入。
    with threadpool_limits(limits=thread_limit):
        seed_everything(RANDOM_SEED)

        n = len(Y)

        # 初始化残差数组
        Y_res = np.full(n, np.nan)
        T_res = np.full(n, np.nan)

        folds = _walk_forward_indices(n, n_folds, embargo, groups=groups)

        for train_idx, test_idx in folds:
            if len(test_idx) == 0:
                continue

            if len(train_idx) < 50 or len(test_idx) < 10:
                continue

            # 在训练数据上拟合辅助模型（先克隆模型，避免修改原对象）
            from sklearn.base import clone

            _default_y = HistGradientBoostingRegressor(max_iter=50, max_depth=3, random_state=42)
            _default_t = HistGradientBoostingRegressor(max_iter=50, max_depth=3, random_state=42)
            my = clone(model_y) if model_y is not None else _default_y
            mt = clone(model_t) if model_t is not None else _default_t

            my.fit(X[train_idx], Y[train_idx])
            mt.fit(X[train_idx], T[train_idx])

            Y_res[test_idx] = Y[test_idx] - my.predict(X[test_idx])
            T_res[test_idx] = T[test_idx] - mt.predict(X[test_idx])

        # 剔除没有残差的观测
        valid = ~np.isnan(Y_res) & ~np.isnan(T_res)
        Y_v = Y_res[valid]
        T_v = T_res[valid]
        n_valid = len(Y_v)
        valid_groups = np.asarray(groups)[valid] if groups is not None else None
        n_periods = len(np.unique(valid_groups)) if valid_groups is not None else n_valid

        empty = {
            "theta": np.nan,
            "se_iid": np.nan,
            "se_hac": np.nan,
            "t_stat_iid": np.nan,
            "t_stat_hac": np.nan,
            "p_value_hac": np.nan,
            "n_obs": n_valid,
            "n_periods": n_periods,
            "hac_maxlags": 0,
            # 此分支没有执行任何估计，因此填入原本要运行的估计器名称，
            # 会误报估计成功。现在整个字典都满足同一条件：
            # 当且仅当 `se_hac` 不是稳健标准误时，
            # `covariance_type == "failed"` 成立。
            "covariance_type": "failed",
        }
        if n_valid < 50:
            if return_residuals:
                empty["Y_res"] = Y_res
                empty["T_res"] = T_res
            return empty

        # 最终阶段：Y_res = alpha + theta * T_res + epsilon
        # 必须包含截距项：当各折使用的训练数据不同时（扩展窗口），
        # 交叉拟合残差的均值可能不为零。
        if hac_maxlags is None:
            auto = max(1, int(n_periods ** (1 / 3)))
            # 相互重叠的 h 期标签要求 L >= h-1。立方根法则不考虑期限，
            # 对长周期重叠收益率选取的滞后阶数不足。
            hac_maxlags = max(horizon - 1, auto) if horizon else auto
            hac_maxlags = min(hac_maxlags, max(1, n_periods // 2))

        T_const = sm.add_constant(T_v)
        ols_iid = OLS(Y_v, T_const).fit()
        theta = ols_iid.params[1]

        # HC0 标准误
        se_iid = np.sqrt(ols_iid.cov_HC0[1, 1])

        # 采用随观测频率调整的带宽，计算对序列相关稳健的标准误。
        # 多行面板数据共享同一决策时点，因此常规的逐行 Newey-West 估计会将
        # 横截面观测当作额外的时间周期，从而低估风险。
        # Driscoll-Kraay 按决策时点汇总得分，对一般形式的
        # 横截面依赖仍然稳健。
        #
        # 读者和注册表查询都靠 `covariance_type` 字段判断
        # `se_hac` 的含义，因此应根据实际估计结果为该字段赋值，不能只看原定分支。
        # 以前在函数末尾无条件设置该字段，
        # 导致即使运行回退到 HC0，也仍然报告 Driscoll-Kraay
        # 估计成功，而且 `se_hac` 仍有数值，其初值来自 `se_iid`。
        # 对于重叠的面板标签，HC0 恰恰是这套流程要替换的估计器，
        # 因此这种回退会以稳健估计的名义低估标准误，
        # 让结果显得更显著。
        covariance_type = "driscoll_kraay" if groups is not None else "newey_west"
        se_hac = np.nan
        if valid_groups is not None and n_periods < 2:
            # 只有一个决策时点时，按组求和的 HAC 无法给出有效估计：只有一个组
            # 得分，没有可估计的滞后结构。statsmodels 对此不会抛出异常，
            # 而会返回一个仅处于舍入误差量级的方差。在 `origin/main` 上对
            # 本函数进行端到端实测，60 行数据，n_periods = 1，结果如下：
            # se_iid = 0.1237, se_hac = 3.69e-16, t_stat_hac = 2.28e15,
            # p_value_hac = 2.80e-16, covariance_type = "driscoll_kraay"，而且
            # 这些结果全部通过了 `register_causal_run` 的有限值检查。上方的
            # `n_valid >= 50` 检查无法防止这种情况，因为六十个实体
            # 共用一个时间戳也能满足条件。至少有两个周期，
            # 带宽上限才与样本一致：即使样本中没有任何滞后，`max(1, n_periods // 2)`
            # 也会将带宽设为至少一阶滞后。
            covariance_type = "failed"
            warn_the_reader(
                f"Driscoll-Kraay needs at least two decision times; got {n_periods} over "
                f"{n_valid} rows. Reporting se_hac, t_stat_hac and p_value_hac as NaN; "
                f"se_iid carries the HC0 standard error under its own name.",
                source="manual_dml_timeseries",
                key=("dk_periods", n_periods, n_valid),
                category=RuntimeWarning,
            )
        else:
            try:
                if valid_groups is not None:
                    time_codes = pd.factorize(valid_groups, sort=False)[0]
                    robust = ols_iid.get_robustcov_results(
                        cov_type="hac-groupsum",
                        time=time_codes,
                        maxlags=hac_maxlags,
                        use_correction="hac",
                        df_correction=False,
                    )
                else:
                    robust = ols_iid.get_robustcov_results(
                        cov_type="HAC",
                        maxlags=hac_maxlags,
                        use_correction=True,
                    )
                cov = robust.cov_params()
                variance = cov.iloc[1, 1] if hasattr(cov, "iloc") else cov[1, 1]
                if not np.isfinite(variance) or variance <= 0:
                    # 在此抛出异常，交给下方的异常处理程序，而不直接返回。这样，
                    # 协方差估计返回不可用结果但未抛出异常时，
                    # 报告方式与其抛出异常时一致。否则估计器名称
                    # 会显示为 driscoll_kraay，而 se_hac 却为 NaN。
                    raise ValueError(
                        f"robust covariance produced a non-positive variance: {variance!r}"
                    )
                se_hac = np.sqrt(variance)
            except (np.linalg.LinAlgError, ValueError) as exc:
                # 仅捕获这两类异常，因为 `except Exception` 还会吞掉这几行中的所有编程
                # 错误，并悄然回退到 HC0。拟合遇到奇异或病态问题时会抛出这两类
                # 异常；此处出现的其他异常都意味着本函数有缺陷，
                # 应继续向上传播。
                covariance_type = "failed"
                warn_the_reader(
                    f"robust covariance failed ({type(exc).__name__}: {exc}). Reporting "
                    f"se_hac, t_stat_hac and p_value_hac as NaN; se_iid carries the HC0 "
                    f"standard error under its own name.",
                    source="manual_dml_timeseries",
                    key=("dk_failed", type(exc).__name__, str(exc)),
                    category=RuntimeWarning,
                )

        if covariance_type == "failed":
            # 虽然已经算出了带宽，但并未实际使用。
            hac_maxlags = 0

        t_stat_hac = theta / se_hac if se_hac > 0 else np.nan
        p_value_hac = (
            2 * stats.t.sf(abs(t_stat_hac), df=max(n_periods - 2, 1))
            if not np.isnan(t_stat_hac)
            else np.nan
        )

        result = {
            "theta": theta,
            "se_iid": se_iid,
            "se_hac": se_hac,
            "t_stat_iid": theta / se_iid if se_iid > 0 else np.nan,
            "t_stat_hac": t_stat_hac,
            "p_value_hac": p_value_hac,
            "n_obs": n_valid,
            "n_periods": n_periods,
            "hac_maxlags": hac_maxlags,
            "covariance_type": covariance_type,
        }

        if return_residuals:
            result["Y_res"] = Y_res
            result["T_res"] = T_res

        return result


REFUTATION_ALPHA = 0.05


def _placebo_is_unchanged(original: np.ndarray, permuted: np.ndarray) -> bool:
    # 中文说明
    # 判断一次安慰剂抽样得到的处理变量是否与原始观测相同。
    #
    # 对于 ``np.array_equal``，只要任一数组在某处含有 NaN，就会判定两个数组不同。因此，
    # 对于未经解析器的 ``drop_nulls()`` 处理的数据框（案例研究笔记本
    # 直接传给 ``run_dml_analysis`` 的所有数据框都是如此），每次恒等置换
    # 都会被误报为实际改变了顺序的置换。应比较非空位置的值，
    # 并要求空值位置一致。
    """Whether a placebo draw returned the observed treatment.

    ``np.array_equal`` calls two arrays different wherever either holds a NaN, so a
    frame the resolver's ``drop_nulls()`` never touched - which is every frame the
    case-study notebooks pass to ``run_dml_analysis`` directly - would report every
    identity draw as a real permutation. Compare the non-null positions and require
    the null positions to agree.
    """
    return not _placebo_moved_mask(original, permuted).any()


def _placebo_moved_fraction(original: np.ndarray, permuted: np.ndarray) -> float:
    # 中文说明
    # 本次抽样实际移动的行占可比行的比例。
    #
    # 这里有意与 `_placebo_moved_mask` 分开。后者判断的是“这两个序列是否相同”，
    # 所以只要空值位置不同，就把所有行都算作已移动。
    # 如果此处沿用这一约定，一次抽样只要移动了一个缺失值，
    # 就会把原本固定不动的面板报告为已全部置换。任一侧为空值的行
    # 都无法比较，因此既不计入分子，也不计入分母。
    """The share of comparable rows this draw actually moved.

    Separate from `_placebo_moved_mask` on purpose. That one answers "are these the same
    series at all", so a disagreement in null positions means every row counts as moved;
    here that convention would report a frozen panel as fully permuted the moment one
    draw shifted a missing value. Rows that are null on either side are simply not
    comparable, so they are left out of both the count and the denominator.
    """
    original = np.asarray(original)
    permuted = np.asarray(permuted)
    if original.shape != permuted.shape:
        return 0.0
    if not np.issubdtype(original.dtype, np.floating):
        comparable = np.ones(original.shape, dtype=bool)
    else:
        comparable = ~np.isnan(original) & ~np.isnan(permuted)
    if not comparable.any():
        return 0.0
    return float(np.mean(original[comparable] != permuted[comparable]))


def _placebo_moved_mask(original: np.ndarray, permuted: np.ndarray) -> np.ndarray:
    # 中文说明
    # 标记置换实际移动了哪些可比行。
    #
    # 行值发生变化时为 ``True``，保持原样时为 ``False``。原始值
    # 缺失的行始终不可比，因此标记为未移动，
    # 不据此判断是否发生了置换。若形状或空值位置不匹配，说明两者
    # 根本不是同一序列，因此所有行都算作已移动。
    """Which comparable rows the permutation actually moved.

    ``True`` where the row differs, ``False`` where it sits still. Rows whose original
    value is missing are never comparable, so they are reported as unmoved rather than
    counted as evidence either way. A shape or null-position mismatch means the two are
    not the same series at all, so every row counts as moved.
    """
    original = np.asarray(original)
    permuted = np.asarray(permuted)
    if original.shape != permuted.shape:
        return np.ones(original.shape, dtype=bool)
    if not np.issubdtype(original.dtype, np.floating):
        return original != permuted
    missing = np.isnan(original)
    if not np.array_equal(missing, np.isnan(permuted)):
        return np.ones(original.shape, dtype=bool)
    moved = np.zeros(original.shape, dtype=bool)
    moved[~missing] = original[~missing] != permuted[~missing]
    return moved


# 成功的安慰剂抽样次数低于此阈值时，不计算置换检验：
# 加一校正使经验 p 值最低为 1/(n+1)，因此抽样少于十次时，无论数据如何
# 都不可能通过检验，此时报告数值并无检验依据。未计算检验时，
# `refutation` 保持为空，`refutation_p` 在注册表中记为 NULL，
# 如实表示缺少测量结果。
MIN_PLACEBO_DRAWS = 10


def placebo_request_is_on_the_boundary(n_placebo: int) -> bool:
    # 中文说明
    # 一次抽样失败会不会导致整个反驳检验都无法给出结果？
    #
    # 运行时不强制执行这项限制，之前尝试强制执行的经历值得记录。为检验
    # 块跨度和置换可行性的逻辑，tests/test_causal_adapter.py 中有九项测试刻意只请求两到六次抽样，
    # 以免为根本不会读取的反驳检验结果付出计算成本。
    # 一概拒绝小规模请求，会让这九项测试全部因一个与其目的无关的条件而失败。
    # 这个边界约束的是*显式声明的规模缩减*，即指定如何降低实际运行成本的配置，
    # 并非每一次函数调用。
    #
    # 零表示“不做反驳检验”，与“执行反驳检验，但抽样次数太少，
    # 无法得出结论”含义不同。
    """Would one failed draw take the whole refutation with it?

    This is not enforced at run time, and the attempt to do so is worth recording. Nine
    tests in tests/test_causal_adapter.py request two to six draws on purpose, to
    exercise the block-span and permutation-feasibility logic without paying for a
    refutation they never read; refusing every small request turned all nine red for a
    property they are not about. The boundary is a property of a *declared reduction* -
    a config that says how a real run should be made cheap - not of every call.

    Zero means "do not refute", which is a different statement from "refute with too
    few draws to say anything".
    """
    return 0 < n_placebo < MIN_PLACEBO_DRAWS + PLACEBO_REQUEST_MARGIN


# 余量要足以避免一次抽样失败就导致整个检验无法给出结果。这里有意只留很小的余量：
# 每次安慰剂抽样都要完整地重新拟合辅助模型，因此只取能避免单次失败
# 触及边界的最小余量，不额外预留宽裕空间。
PLACEBO_REQUEST_MARGIN = 5


def _assert_placebo_permutation_possible(
    unchanged_draws: int, n_draws: int, block_size: int, short_segment_fraction: float = 0.0
) -> None:
    # 中文说明
    # 如果每次安慰剂抽样得到的处理变量都与原始观测相同，反驳检验就无法衡量任何效应。
    #
    # 若某个区段容不下两个指定大小的块，``block_permute`` 就会将其原样保留。
    # 对于面板中某个序列较短的实体，这样处理是正确的。如果
    # *每个*区段都如此，例如块比最长的连续观测区段还长，
    # 那么“置换后”的处理变量就是原始处理变量，
    # 每次安慰剂效应都等于观测效应，反驳检验会报告 p = 1，
    # 看起来仿佛正常运行过。此时应报错，避免发布这样的结果。
    #
    # 这项检查针对整组抽样。``rng.permutation(n_blocks)``
    # 有可能碰巧返回恒等置换：两个块时概率为二分之一，三个块时为
    # 六分之一。因此，只要有一次抽样保持原样就报错，会中止本来具备置换条件的
    # 运行，还会在错误消息中对数据作出不实判断。要检查的结构性条件是
    # 所有抽样都保持原样；对于可以置换的序列，随着抽样次数增加，
    # 发生这种情况的概率会下降。
    """A refutation whose every placebo equals the observed treatment measures nothing.

    ``block_permute`` leaves a segment intact when it cannot hold two blocks of the
    requested size, which is the right thing to do to one short unit in a panel. If it
    happens to *every* segment - the block is larger than the longest uninterrupted
    stretch of observations - then the "permuted" treatment is the observed treatment,
    every placebo effect equals the observed effect, and the refutation reports p = 1
    while looking like it ran. Fail instead of publishing that.

    The test is over the whole set of draws, not each one. ``rng.permutation(n_blocks)``
    can return the identity by chance - one time in two at two blocks, one in six at
    three - so failing on a single unchanged draw aborts runs that are structurally
    fine, with a message asserting something false about the data. Every draw coming
    back unchanged is the structural condition; the chance of that happening to a
    series that can be permuted falls off as the draws multiply.
    """
    if n_draws and unchanged_draws == n_draws:
        raise ValueError(
            f"block permutation with block_size={block_size} left the treatment "
            f"unchanged on all {n_draws} placebo draws: no uninterrupted segment of "
            "the series holds two blocks of that size. Either the block size exceeds "
            "the data's contiguous runs or the gap tolerance is splitting the series "
            "too finely."
        )
    if n_draws and short_segment_fraction > 0:
        # `.1%` 会把低于 0.05% 的任何比例都舍入为 "0.0%"，于是警告就成了“无法移动
        # 0.0% 的处理变量行”。这句话一边发出警告，一边又告诉读者没有问题，
        # 久而久之只会让人忽略警告。用两位有效数字
        # 显示占比，即便实际固定不动的行所占比例极小，读者也能看出
        # 这是一个很小的比例，而非零。
        share = f"{short_segment_fraction:.2%} of"
        if short_segment_fraction < 0.0001:
            share = f"a {short_segment_fraction:.2e} fraction of"
        warn_the_reader(
            f"block permutation with block_size={block_size} cannot move "
            f"{share} the treatment rows: they sit in segments "
            "too short to hold two blocks, so the placebo distribution holds them at "
            "their observed values and the refutation p-value is biased toward 1. Read "
            "placebo_frozen_fraction alongside the p-value, and lower block_size or "
            "widen gap_tolerance if the frozen share is large.",
            source="block_permutation",
            key=("frozen_blocks", block_size, share),
            stacklevel=4,
        )


def empirical_permutation_p(placebo_effects: np.ndarray, observed_effect: float) -> float:
    # 中文说明
    # 分块置换反驳检验的双侧蒙特卡洛 p 值。
    #
    # 观测统计量本身也是置换分布可能产生的一个抽样值，
    # 因此分子中的计数和分母都要加一校正
    # (Davison and Hinkley 1997; Phipson and Smyth 2010)。没有这项校正时，
    # 如果所有安慰剂效应都没有达到观测效应，运行就会报告 ``p = 0.000``，
    # 而任何有限次置换都无法支持这一结论。进行 ``n`` 次安慰剂抽样时，
    # 检验能报告的最小 p 值为 ``1 / (n + 1)``。
    #
    # 统计量由调用方选择，本函数不作限制，但
    # `run_dml_analysis` 传入的是 t 统计量而非原始效应，两者有实质区别：
    # 置换后的处理变量无法再由控制变量预测，因而
    # ``var(T_res)``（第二阶段估计量的整个分母）会增大，根据计算公式，每个安慰剂
    # theta 都会向零收缩。因此，比较 theta 所用的分布
    # 比它本应代表的零假设分布更窄。
    #
    # 参数
    # ----------
    # placebo_effects : np.ndarray
    #     每次成功的安慰剂置换所得的统计量。
    # observed_effect : float
    #     用未经置换的数据计算的同一统计量。
    #
    # 返回值
    # -------
    # float
    #     置换分布中统计量绝对值大于或等于观测统计量绝对值的
    #     比例，取值范围为 ``(0, 1]``。
    """Two-sided Monte Carlo p-value for the block-permutation refutation.

    The observed statistic is itself one draw the permutation distribution can
    produce, so both the count and the denominator take the plus-one correction
    (Davison and Hinkley 1997; Phipson and Smyth 2010). Without it, a run in
    which no placebo reaches the observed effect reports ``p = 0.000`` - a claim
    no finite number of permutations can support. With ``n`` placebo draws the
    smallest p-value the test can report is ``1 / (n + 1)``.

    The statistic is the caller's choice and this function does not care which, but
    `run_dml_analysis` passes t-statistics rather than raw effects, and the difference is
    not cosmetic: a permuted treatment is no longer predictable from the controls, so
    ``var(T_res)`` - the second stage's whole denominator - inflates, and every placebo
    theta is shrunk toward zero by arithmetic. Comparing thetas therefore measures a
    narrower distribution than the null it stands for.

    Parameters
    ----------
    placebo_effects : np.ndarray
        The statistic from each successful placebo permutation.
    observed_effect : float
        The same statistic computed on the unpermuted data.

    Returns
    -------
    float
        The fraction of the permutation distribution at least as extreme as the
        observed value in absolute value, in ``(0, 1]``.
    """
    placebo = np.asarray(placebo_effects, dtype=float)
    # 比较双方的值都必须有限，这两项检查都有实际必要：无论哪一侧出现 NaN，
    # 都会在不报错的情况下使结果向同一方向偏移，即显得更显著。
    #
    # 对任意 x，`np.abs(x) >= abs(nan)` 均为 False，因此观测统计量非有限时，
    # 没有一个安慰剂统计量会被计为极端值，函数返回 1/(n+1)，即该检验能产生的
    # 最小 p 值。移除 `run_dml_analysis` 自身的检查后，通过它实测了 24 次
    # 抽样，仅观测数据拟合时的协方差估计失败，结果为 empirical_p = 0.04，
    # `classify_refutation` 对一个未定义的观测统计量给出了 "Passes" 的结论。
    # 该检查只对 `run_dml_analysis` 生效；`15_causal_estimation/03_econml_dml.py` 和
    # `04_dml_crypto_regime.py` 直接调用本函数，不受该检查保护。
    #
    # `placebo` 中的 NaN 在比较时同样会得到 False，被算作“非极端值”，
    # 从而使分子偏小。两个笔记本都已只向数组追加有限的
    # 抽样值，因此现有调用方不会触发此异常。保留这项检查，是因为
    # 构建数组的调用方负责过滤，一旦忘记过滤，错误就会悄然发生。
    if not np.isfinite(observed_effect):
        raise ValueError(
            f"empirical_permutation_p needs a finite observed statistic, got "
            f"{observed_effect!r}. Every comparison against it is False, so the p-value "
            f"would be 1/(n+1) - the most significant value the test can report - with "
            f"nothing to say it was not measured."
        )
    if placebo.size and not np.isfinite(placebo).all():
        raise ValueError(
            f"empirical_permutation_p needs finite placebo draws, got "
            f"{int((~np.isfinite(placebo)).sum())} non-finite of {placebo.size}. They "
            f"count as not extreme and shrink the p-value. Drop the failed draws and "
            f"report how many there were."
        )
    at_least_as_extreme = int(np.sum(np.abs(placebo) >= abs(observed_effect)))
    return (1.0 + at_least_as_extreme) / (1.0 + placebo.size)


def classify_refutation(empirical_p: float, n_successful: int | None = None) -> str:
    # 中文说明
    # 在 5 % 显著性水平下判定检验通过、未通过，或因抽样次数太少而无法判断。
    #
    # 如果安慰剂检验的经验 p 值低于 5 %（多数安慰剂运行都无法通过置换重现观测效应），
    # 则返回 "Passes"，否则返回 "Fails"。
    #
    # 第三种结果是 "Underpowered"。只要成功抽样次数少到不可能得到 "Passes"，
    # 这就是如实反映检验能力的答案。加一校正使报告的 p 值下限为
    # ``1 / (n + 1)``。因此，成功抽样次数为 19 或更少时，检验能给出的最小
    # p 值也已达到或超过 5 %。若此时仍只允许通过和未通过两种结论，无论数据如何都会报告 "Fails"，
    # 这一结论从计算方式上就站不住脚，与另一端的 ``p = 0.000`` 同理。
    # 预览模式抽样十次，因此这种情况在预览中很常见，
    # 并非特例。
    #
    # ``n_successful`` 是可选参数，这样只有 p 值的调用方仍可得到二选一的结果。
    # 只要知道抽样次数，就应传入该参数。
    """Pass, fail, or too few draws to tell, at the 5 % level.

    Returns "Passes" if the empirical placebo p-value is below 5 % (the observed effect
    cannot be reproduced by permutation in most placebo runs), and "Fails" otherwise.

    "Underpowered" is the third answer, and it is the honest one whenever the number of
    successful draws puts "Passes" out of reach. The plus-one correction floors the
    reported p-value at ``1 / (n + 1)``, so at 19 successful draws or fewer the smallest
    value the test can produce is already at or above 5 % and "Fails" would be published
    whatever the data said - untrue by construction in the same way ``p = 0.000`` was at
    the other end. The preview tier runs ten draws, so this is the ordinary case there,
    not an exotic one.

    ``n_successful`` is optional so that a caller holding only a p-value keeps the
    two-way answer; pass it wherever the draw count is known.
    """
    if n_successful is not None and 1.0 / (n_successful + 1) >= REFUTATION_ALPHA:
        return "Underpowered"
    return "Passes" if empirical_p < REFUTATION_ALPHA else "Fails"


def _resolve_panel_columns(
    df: pd.DataFrame,
    time_col: str | None,
    entity_col: str | None,
) -> tuple[str | None, str | None]:
    # 中文说明
    # 识别采用标准命名的面板列，同时保留对单序列输入的支持。
    """Resolve canonical panel columns while preserving single-series inputs."""
    if time_col is None and "timestamp" in df.columns:
        time_col = "timestamp"
    if entity_col is None:
        entity_col = next((name for name in ("symbol", "product") if name in df.columns), None)
    if entity_col is not None and time_col is None:
        raise ValueError("time_col is required when an entity column is present")
    if time_col is not None and df[time_col].duplicated().any() and entity_col is None:
        raise ValueError("entity_col is required when decision times contain multiple rows")
    return time_col, entity_col


def run_dml_analysis(
    df: pd.DataFrame,
    treatment_col: str,
    outcome_col: str,
    confounder_cols: list[str],
    n_folds: int = 5,
    embargo: int = 21,
    n_placebo: int = 100,
    block_size: int = 21,
    seed: int = 42,
    hac_maxlags: int | None = None,
    horizon: int | None = None,
    time_col: str | None = None,
    entity_col: str | None = None,
    model_y=None,
    model_t=None,
    expected_step: str | pd.Timedelta | None = None,
    thread_limit: int = DML_THREAD_LIMIT,
) -> dict:
    # 中文说明
    # 完整的 DML 分析流程：朴素 OLS、DML 和反驳检验。
    #
    # 参数
    # ----------
    # df : pd.DataFrame
    #     按时间排序的分析数据集。
    # treatment_col : str
    #     处理变量的列名。
    # outcome_col : str
    #     结果变量的列名。
    # confounder_cols : list[str]
    #     混杂变量的列名。
    # n_folds : int
    #     前向交叉验证的折数。
    # embargo : int
    #     训练集与测试集之间间隔的期数。
    # n_placebo : int
    #     分块置换的重复次数。
    # block_size : int
    #     置换检验的块大小。
    # seed : int
    #     随机种子。
    # hac_maxlags : int or None
    #     传给第二阶段的 HAC 带宽。若为 None，则根据
    #     `horizon` 确定。
    # horizon : int or None
    #     以观测期数表示的标签期限，传给第二阶段的 HAC 回归，
    #     使 Newey-West 带宽满足 L >= horizon - 1。
    #     对于重叠标签（horizon >= ~10），应传入此参数。它表示结果变量的
    #     期限，通过
    #     `resolve_label_horizon(case_study_id, label, setup)` 读取。交叉验证的
    #     缓冲期约束的是另一个量，可能更长。当
    #     `horizon` 和 `hac_maxlags` 均为 None 时，带宽按不考虑期限的
    #     立方根规则计算，并发出警告。
    # time_col : str or None
    #     已排序的决策时间列。省略时根据标准列名 ``timestamp``
    #     推断。面板数据必须提供此列，以便交叉拟合、隔离期和
    #     安慰剂置换块都能保留每个决策时点的全部观测。
    # entity_col : str or None
    #     面板实体列。省略时根据标准列名 ``symbol`` 或 ``product``
    #     推断。对于未采用标准列名的面板，应与 ``time_col`` 一同提供，
    #     以便在各实体自身的历史序列内置换安慰剂块。
    #
    # 返回值
    # -------
    # dict
    #     完整结果，包含以下键：naive_effect、naive_n_obs、dml_result、
    #     confounding_bias、confounding_bias_pct、refutation（z_score、
    #     empirical_p、placebo_mean、placebo_std、placebo_effects、
    #     refutation_class）、p_value_hac、hac_maxlags 和 n_obs。
    """Full DML analysis pipeline: naive OLS, DML, and refutation tests.

    Parameters
    ----------
    df : pd.DataFrame
        Analysis dataset sorted by time.
    treatment_col : str
        Treatment variable column name.
    outcome_col : str
        Outcome variable column name.
    confounder_cols : list[str]
        Confounder column names.
    n_folds : int
        Number of walk-forward CV folds.
    embargo : int
        Gap periods between train and test.
    n_placebo : int
        Number of block permutation replications.
    block_size : int
        Block size for permutation test.
    seed : int
        Random seed.
    hac_maxlags : int or None
        HAC bandwidth passed through to the second stage. If None, resolved
        from `horizon`.
    horizon : int or None
        Label horizon in observation periods, forwarded to the second-stage
        HAC regression so the Newey-West bandwidth satisfies L >= horizon - 1.
        Pass it for overlapping labels (horizon >= ~10). It is the outcome
        horizon, read with
        `resolve_label_horizon(case_study_id, label, setup)`, and not the CV
        buffer, which bounds a different quantity and can be longer. When both
        `horizon` and `hac_maxlags` are None, the bandwidth falls back to the
        horizon-blind cube-root rule and a warning is emitted.
    time_col : str or None
        Ordered decision-time column. Inferred from canonical ``timestamp``
        when omitted. Required for panel data so cross-fitting, embargoes, and
        placebo blocks keep each decision time intact.
    entity_col : str or None
        Panel entity column. Inferred from canonical ``symbol`` or ``product``
        when omitted. Supply with ``time_col`` for non-canonical panels so
        placebo blocks are permuted within entity histories.

    Returns
    -------
    dict
        Comprehensive results with keys: naive_effect, naive_n_obs, dml_result,
        confounding_bias, confounding_bias_pct, refutation (z_score,
        empirical_p, placebo_mean, placebo_std, placebo_effects,
        refutation_class), p_value_hac, hac_maxlags, and n_obs.
    """
    # 除 manual_dml_timeseries 内部外，此处也限制线程数。下方用于比较的朴素 OLS
    # 会在该调用返回后运行 np.linalg.lstsq，而当设计矩阵的行数多于列数时，LAPACK 的 dgelsd 会调用
    # 多线程 BLAS。因此，若不在此处限制线程数，naive_effect 以及根据它与固定线程数下所得 theta 的差值
    # 计算的 confounding_bias_pct 都会随当前线程池大小而变化，尽管规格中记录的是
    # deterministic_reduction: True。内层上下文可以安全嵌套，
    # 也仍然适用于直接使用 manual_dml_timeseries 的调用方。
    with threadpool_limits(limits=thread_limit):
        # 校验输入
        time_col, entity_col = _resolve_panel_columns(df, time_col, entity_col)
        n = len(df)
        min_rows = (n_folds + 1) * 50 + n_folds * embargo
        if n < min_rows:
            raise ValueError(
                f"Need at least {min_rows} rows for {n_folds}-fold CV with embargo={embargo}, got {n}"
            )
        if df[treatment_col].std() < 1e-10:
            raise ValueError(f"Treatment '{treatment_col}' has near-zero variance")
        if df[outcome_col].std() < 1e-10:
            raise ValueError(f"Outcome '{outcome_col}' has near-zero variance")

        if hac_maxlags is None and horizon is None:
            warn_the_reader(
                "no horizon or hac_maxlags given; the second-stage HAC bandwidth falls "
                "back to the horizon-blind cube-root rule, which under-lags overlapping "
                "labels of horizon >= ~10 and overstates the t-statistic. Pass the outcome "
                "horizon in observation periods: read the horizon with "
                "resolve_label_horizon(case_study_id, label, setup) - not the CV buffer, "
                "which can be longer - and convert it against the panel's own cadence. "
                "embargo_from_buffer without observed_step applies per-unit defaults "
                "instead, which read 24H as one period on an eight-hour panel.",
                source="run_dml_analysis",
                key=("hac_fallback", treatment_col, outcome_col),
            )

        _dml_started_at = datetime.now(UTC).isoformat()
        _dml_t0 = time.perf_counter()

        rng = np.random.default_rng(seed)

        T = df[treatment_col].values
        Y = df[outcome_col].values
        X = df[confounder_cols].values
        groups = df[time_col].values if time_col is not None else None
        units = df[entity_col].values if entity_col is not None else None

        # DML 估计
        dml = manual_dml_timeseries(
            Y,
            T,
            X,
            n_folds=n_folds,
            embargo=embargo,
            return_residuals=True,
            hac_maxlags=hac_maxlags,
            horizon=horizon,
            groups=groups,
            model_y=model_y,
            model_t=model_t,
            thread_limit=thread_limit,
        )

        # 在与第二阶段完全相同的样本上比较调整后的估计值和朴素 OLS 估计值。
        # 前向验证中较早的日期没有折外残差，
        # 不能只将这些日期纳入比较的一方。
        valid = np.isfinite(dml["Y_res"]) & np.isfinite(dml["T_res"])
        naive_n_obs = int(valid.sum())
        T_const = np.column_stack([np.ones(naive_n_obs), T[valid]])
        naive_coef = np.linalg.lstsq(T_const, Y[valid], rcond=None)[0]
        naive_effect = naive_coef[1]

        # 混杂偏差
        dml_effect = dml["theta"]
        bias = naive_effect - dml_effect
        bias_pct = bias / abs(dml_effect) * 100 if dml_effect != 0 else 0.0

        # 分块置换反驳检验
        placebo_effects = []
        placebo_t_stats = []
        placebo_n_obs = []
        unchanged_draws = 0
        moved_fractions: list[float] = []
        # 哪些行在任何一次抽样中都不可能移动，取决于分段方式和块大小，
        # 因此直接根据这两者计算，无需从各次抽样碰巧产生的结果中
        # 推断。行始终不动有两个互不相关的原因，其中只有一个
        # 值得警告，见 `_immobile_masks`。
        short_frozen, remainder_frozen = _immobile_masks(
            len(T),
            block_size,
            _permutation_segments(len(T), groups, units, expected_step, None),
        )
        for _ in range(n_placebo):
            T_perm = block_permute(
                T,
                block_size,
                rng=rng,
                groups=groups,
                units=units,
                expected_step=expected_step,
            )
            moved_fractions.append(_placebo_moved_fraction(T, T_perm))
            unchanged_draws += _placebo_is_unchanged(T, T_perm)
            perm_result = manual_dml_timeseries(
                Y,
                T_perm,
                X,
                n_folds=n_folds,
                embargo=embargo,
                hac_maxlags=hac_maxlags,
                horizon=horizon,
                groups=groups,
                model_y=model_y,
                model_t=model_t,
                thread_limit=thread_limit,
            )
            if not np.isnan(perm_result["theta"]) and np.isfinite(perm_result["t_stat_hac"]):
                if perm_result["n_obs"] != dml["n_obs"]:
                    raise RuntimeError(
                        "Observed and placebo DML statistics use different second-stage samples"
                    )
                placebo_effects.append(perm_result["theta"])
                placebo_t_stats.append(float(perm_result["t_stat_hac"]))
                placebo_n_obs.append(int(perm_result["n_obs"]))

        frozen_fraction = float(short_frozen.mean()) if short_frozen.size else 0.0
        remainder_fraction = float(remainder_frozen.mean()) if remainder_frozen.size else 0.0
        _assert_placebo_permutation_possible(
            unchanged_draws, n_placebo, block_size, frozen_fraction
        )

        refutation = {}
        observed_t = float(dml["t_stat_hac"])
        if not np.isfinite(observed_t):
            # 抽样本身没有问题，问题出在用来与抽样结果比较的观测统计量上。
            # `empirical_permutation_p` 统计安慰剂统计量至少与观测统计量一样极端的次数，
            # 而任何与 NaN 的 `>=` 比较都得到 False。因此，比较会返回
            # 该检验能产生的最小 p 值 1/(n+1)，并根据一个未定义的观测统计量
            # 报告 "Passes"。置换 p 值是此字典中唯一不属于诊断指标的数值，
            # 因此应暂不给出结论，而非给结论加上限定说明：
            # `refutation` 保持为空，调用方已经能在抽样次数过少时处理这种返回形式，
            # 而拟合结果中的
            # `covariance_type` 可区分这两种情况。
            #
            # `run_resolved_causal_request` 在走到这一步之前就会拒绝此次运行。直接调用
            # `run_dml_analysis` 的第 15 章笔记本没有这项检查，而原本会读取
            # 检验结论的正是这些笔记本。
            warn_the_reader(
                f"the observed t-statistic is not finite "
                f"(covariance_type={dml.get('covariance_type')!r}), so the "
                f"{len(placebo_t_stats)} placebo draws have nothing to be compared "
                f"against. Reporting no refutation rather than a verdict computed "
                f"against NaN.",
                source="run_dml_analysis",
                key=("nonfinite_t", dml.get("covariance_type"), len(placebo_t_stats)),
                category=RuntimeWarning,
            )
        elif len(placebo_effects) >= MIN_PLACEBO_DRAWS:
            # 检验针对的是 t 统计量，而非 theta。两者有实质区别：
            # 在以往记录的每一次运行中，比较 theta 值都使这项反驳检验
            # 过于容易判为显著。
            #
            # DML 的第二阶段以结果变量的残差为因变量、处理变量的残差为自变量进行回归，
            # 因此估计量的整个分母就是 var(T_res)。置换处理变量也会打破它与
            # 控制变量之间的联系：第一阶段无法再预测它，其残差几乎保留了它的全部方差，
            # 因此安慰剂估计量所除以的数远大于观测估计量的
            # 分母。单从计算上看，无论处理变量与结果变量之间是否真的存在对应关系，
            # 安慰剂 theta 都会比观测 theta 小。
            # 因此，置换分布比它应当代表的零假设分布更窄，
            # 观测效应相对于这一分布显得极端的频率也就高于应有水平。
            # 这一偏差始终朝着 "Passes" 的方向，
            # 因此不能将任何已存储的这类数值当作可靠证据。
            #
            # 以下是在合成面板上的测量结果。该面板在构造时就将 theta 精确设为零，
            # 因此每一次拒绝零假设都是假阳性，无需另作解释：
            #
            # var(T_res)/var(T)     观测值 0.100   安慰剂均值 1.132   -> 11.4x
            # 安慰剂 theta 标准差 / 观测 se_hac                             0.167
            # 按原始效应计算的经验 p 值                                    0.0164
            # 按 t 统计量计算的经验 p 值                                   0.5902
            # 安慰剂 t 统计量分布                        均值 0.017，标准差 1.069
            #
            # 在完全不同的数据集 crypto_perps_funding 面板上，同一比值测得为 10.9x。
            # t 统计量能抵消分母的影响：
            # 每次抽样都用该次的标准误对估计值作标准化，剩下的就是
            # 反驳检验要考察的对应关系。无需专门调参，其零假设分布就以零为中心，
            # 标准差为一，这正是置换检验应有的
            # 校准结果。
            #
            # 此字典仍保留 `placebo_effects`，但已没有笔记本用它绘图。绘制置换分布的三个
            # 笔记本都读取 `placebo_t_stats`，因为检验结论就是在这个尺度上
            # 作出的。保留效应值是因为读者可以在效应尺度上将它们与估计值直接比较。
            # 因此，每条记录都包含这两个量，注册表的模式也作了相应规定。
            # `placebo_t_stats` 是 `empirical_p`、
            # `z_score`、`placebo_mean` 和 `placebo_std` 所描述的统计量。`refutation_statistic` 指明
            # 字典所用的尺度，供持有拟合结果的调用方读取。此字段未登记，
            # `CausalResult.metrics` 也不提供它。因此，读取已存储记录时，
            # 读者是根据 `refutation_placebo_t_json` 是否为
            # 非 NULL 来判断 p 值源自哪一种比较的。
            placebo_arr = np.array(placebo_effects)
            placebo_t_arr = np.array(placebo_t_stats)
            p_mean = float(np.mean(placebo_t_arr))
            p_std = float(np.std(placebo_t_arr))
            z = (observed_t - p_mean) / p_std if p_std > 0 else np.inf
            emp_p = empirical_permutation_p(placebo_t_arr, observed_t)
            ref_class = classify_refutation(emp_p, len(placebo_t_stats))
            refutation = {
                "refutation_statistic": "t_stat_hac",
                "z_score": z,
                "empirical_p": emp_p,
                "placebo_mean": p_mean,
                "placebo_std": p_std,
                "observed_t_stat": observed_t,
                "placebo_effect_mean": float(np.mean(placebo_arr)),
                "placebo_effect_std": float(np.std(placebo_arr)),
                "n_successful": len(placebo_t_stats),
                "placebo_frozen_fraction": frozen_fraction,
                "placebo_remainder_fraction": remainder_fraction,
                "placebo_moved_fraction": float(np.mean(moved_fractions))
                if moved_fractions
                else 0.0,
                "n_folds": n_folds,
                "placebo_n_obs": placebo_n_obs,
                "placebo_effects": placebo_effects,
                "placebo_t_stats": placebo_t_stats,
                "refutation_class": ref_class,
            }

        return {
            "naive_effect": naive_effect,
            "naive_n_obs": naive_n_obs,
            "dml_result": dml,
            "confounding_bias": bias,
            "confounding_bias_pct": bias_pct,
            "refutation": refutation,
            "p_value_hac": dml.get("p_value_hac", np.nan),
            "hac_maxlags": dml.get("hac_maxlags", 0),
            "n_obs": len(df),
            "started_at": _dml_started_at,
            "elapsed_s": time.perf_counter() - _dml_t0,
        }


def format_dml_summary(results: dict) -> str:
    # 中文说明
    # 格式化 DML 分析结果以供显示。
    """Format DML analysis results for display."""
    dml = results["dml_result"]
    p_hac = results.get("p_value_hac", dml.get("p_value_hac", np.nan))
    hac_lags = results.get("hac_maxlags", dml.get("hac_maxlags", "?"))
    lines = [
        "=" * 60,
        "DML ANALYSIS SUMMARY",
        "=" * 60,
        f"Analysis rows: {results['n_obs']:,}",
        f"Second-stage rows: {dml.get('n_obs', results['n_obs']):,}",
        f"Second-stage decision times: {dml.get('n_periods', results['n_obs']):,}",
        f"Covariance: {dml.get('covariance_type', 'newey_west').replace('_', '-').title()}",
        (
            "HAC bandwidth: not applied; the robust covariance did not produce a "
            "usable estimate and SE (HAC) below is NaN"
            if dml.get("covariance_type") == "failed"
            else f"HAC bandwidth: {hac_lags} lags (max of horizon-1 and cube-root)"
        ),
        "",
        f"Naive OLS rows:    {results.get('naive_n_obs', results['n_obs']):,}",
        f"Naive OLS effect:  {results['naive_effect']:.6f}",
        f"DML effect:        {dml['theta']:.6f}",
        f"  SE (IID):        {dml['se_iid']:.6f}",
        f"  SE (HAC):        {dml['se_hac']:.6f}",
        f"  t-stat (HAC):    {dml['t_stat_hac']:.2f}",
        f"  p-value (HAC):   {p_hac:.4f}",
        "",
        f"Confounding bias:  {results['confounding_bias']:.6f} ({results['confounding_bias_pct']:+.1f}%)",
    ]

    ref = results.get("refutation", {})
    if ref:
        ref_class = ref.get("refutation_class", classify_refutation(ref["empirical_p"]))
        lines += [
            "",
            "Refutation (block permutation, on the HAC t-statistic):",
            f"  Observed t:   {ref.get('observed_t_stat', float('nan')):+.2f}",
            f"  Placebo t:    mean {ref['placebo_mean']:+.2f}, sd {ref['placebo_std']:.2f}",
            f"  Z-score:      {ref['z_score']:.2f}",
            f"  Empirical p:  {ref['empirical_p']:.4f}",
            f"  Classification: {ref_class}",
            f"  Placebos:     {ref['n_successful']}",
        ]

    lines.append("=" * 60)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 面向读者的因果分析请求适配器
# ---------------------------------------------------------------------------


def _causal_source_identity() -> dict[str, int]:
    # 中文说明
    # 返回影响结果的因果分析实现所声明的版本号。
    """Return the declared version of the result-affecting causal implementation."""
    return {"causal_runner": CAUSAL_RUNNER_VERSION}


def _causal_runtime_identity() -> dict[str, str]:
    return {
        "numpy": importlib.metadata.version("numpy"),
        "scikit-learn": importlib.metadata.version("scikit-learn"),
        "statsmodels": importlib.metadata.version("statsmodels"),
    }


def _causal_runtime_provenance(study: Study, *, notebook: str | None = None) -> dict[str, Any]:
    record: dict[str, Any] = {
        "entry_point": "case_studies.utils.causal",
        "packages": _causal_runtime_identity(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "source_commit": study.manifest.get("baseline_source_commit", "unknown"),
    }
    # `notebook_path` 指明哪个笔记本生成了这条记录，`entry_point` 指明运行了哪个模块。
    # 两者回答的问题不同，而共享模块本来就是合理的：所有因果分析笔记本都调用
    # 这个模块，因此 `entry_point` 无法也不应指明笔记本名称。两个字段都列在
    # `registry/specs.py:_V2_PROVENANCE_FIELDS` 中，因此均不参与生成因果运行标识。
    # 调用方未指定笔记本时，省略笔记本字段：名称写错比不写更糟。
    if notebook:
        record["notebook_path"] = notebook
    return record


def _whole_timestamp_tail(
    frame,
    *,
    timestamp: str,
    entity: str,
    max_rows: int,
):
    import polars as pl

    ordered = frame.sort([timestamp, entity])
    if max_rows <= 0 or ordered.height <= max_rows:
        return ordered
    counts = ordered.group_by(timestamp).len().sort(timestamp)
    counts = counts.with_columns(pl.col("len").reverse().cum_sum().reverse().alias("suffix_n"))
    keep = counts.filter(pl.col("suffix_n") <= max_rows).select(timestamp)
    if keep.is_empty():
        raise ValueError("max_samples is smaller than the final timestamp panel")
    return ordered.join(keep, on=timestamp, how="semi").sort([timestamp, entity])


def _observed_cadence(frame, timestamp: str) -> pd.Timedelta:
    values = pd.DatetimeIndex(frame.get_column(timestamp).unique().sort().to_list())
    if len(values) < 2:
        raise ValueError("causal analysis needs at least two decision timestamps")
    differences = pd.Series(values[1:] - values[:-1])
    cadence = differences.mode().iloc[0]
    if cadence <= pd.Timedelta(0):
        raise ValueError("causal observation cadence must be positive")
    return pd.Timedelta(cadence)


def _treatment_persistence_steps(setup: dict[str, Any], treatment: str) -> int | None:
    # 中文说明
    # 从 `features.windows` 读取处理变量自身的构造窗口所跨的 K 线数。
    #
    # 无论标签期限多长，14 天 z 分数在整个窗口内都存在自相关。因此，
    # 如果安慰剂置换所用的块短于该窗口，就会破坏置换本应保留的
    # 依赖关系。`setup.yaml`
    # 已为每个窗口作了唯一声明，以输出列名的后缀为键，
    # 因此直接从那里读取窗口长度，无需解析
    # 列名。如果登记表没有为此处理变量声明窗口，则返回 None。
    # 调用方会如实记录这一情况。
    """Bars the treatment's own construction window spans, from `features.windows`.

    A 14-day z-score is autocorrelated over its whole window whatever the label
    horizon is, so a placebo that permutes in blocks shorter than that window
    destroys the dependence the permutation exists to preserve. `setup.yaml`
    already declares every window once, keyed by the suffix the emitted column
    carries, so the number is read from there rather than parsed out of the
    column name. Returns None when the register declares no window for this
    treatment, which the caller records rather than papers over.
    """
    # 优先采用因果分析配置块中的显式声明。下方的特征登记表只能给出以列名后缀为键的
    # 特征族中各列的窗口，而九个处理变量中有八个不符合该条件：
    # cme 的 `carry_pct` 没有对应的 `carry` 族，etfs 的 `skip_recent_6_1` 所属特征族
    # 只配置了一个整数，us_firm 和 us_equities_panel 则根本没有声明窗口。若要强行让
    # 登记表涵盖它们，就得重命名特征代码按名称读取的键。
    # 窗口声明放在 `treatment` 和 `confounders` 旁边，读者会在那里查找处理变量的定义，
    # 也可以在声明旁记录窗口长度的推导依据。
    declared = (setup.get("causal") or {}).get("treatment_window")
    if declared is not None:
        return max(1, int(declared))
    windows = (setup.get("features") or {}).get("windows") or {}
    for family, suffixes in windows.items():
        prefix = f"{family}_"
        if not treatment.startswith(prefix):
            continue
        # 只有以后缀为键的映射才能说明*这一列*使用哪个窗口。
        # 对于采用其他列命名方式的特征族，登记表还会用单个整数或
        # K 线数量列表来配置窗口（如 etfs 的 `skip_recent: 21` 和
        # `momentum: [5, 10, 21, ...]`）。如果猜测处理变量是用哪个元素
        # 构造的，就可能得到一个看似合理、实际却错误的
        # 块大小。遇到这些情况时返回 None，由调用方发出警告。
        if not isinstance(suffixes, dict):
            continue
        declared = suffixes.get(treatment[len(prefix) :])
        if declared is not None:
            return max(1, int(declared))
    return None


def _resolve_nuisance_params(config: dict[str, Any], overrides: dict[str, Any], seed: int):
    configured = dict(config.get("params") or {})
    supplied = dict(overrides.get("nuisance_params") or {})
    estimator = HistGradientBoostingRegressor(random_state=seed)
    unknown = (set(configured) | set(supplied)) - set(estimator.get_params(deep=True))
    if unknown:
        raise ValueError(f"unsupported DML nuisance parameters: {sorted(unknown)}")
    estimator.set_params(**configured, **supplied)
    return estimator.get_params(deep=True)


# 一个日历月有 28 到 31 天，因此无论样本跨越哪些月份，月频面板中观测间隔的众数都落在这个
# 范围内，而日频、小时频或分钟频面板的间隔众数都不可能落在其中。
# 这就是全部判据：只有面板按月观测时，才能把 `1M` 的声明换算成
# 观测期数。
_MONTHLY_CADENCE = (pd.Timedelta(days=27), pd.Timedelta(days=32))
_MONTH_DECLARATION = re.compile(r"^(\d+)\s*M$")


def _declared_steps(declaration: str, cadence: pd.Timedelta, *, field: str) -> tuple[int, str]:
    # 中文说明
    # 声明的时长所跨的观测期数及其记录方式。
    #
    # 缓冲期和期限均在 ``setup.yaml`` 中手动填写为时长字符串，下文
    # 使用这两个量时，都以面板自身的观测期数计量。多数时间单位长度固定，
    # 可用声明的时长除以实测观测间隔。月份的长度不固定：`pd.Timedelta` 会直接拒绝 ``1M``，
    # 因为一月和二月长度不同，没有一个换算结果
    # 能同时适用于这两个月。
    #
    # 在月频面板上没有歧义：一个月就是一个观测期。因此，只要确认面板确实按月记录，
    # 观测期数就是声明的月数。
    # 对于其他频率的面板，无法按声明准确换算，此时会抛出异常。
    # 若代入一个名义月长，误差就等于面板上实际月长与名义月长之差，
    # 而结果并不会显露这个误差。
    #
    # **声明的时长为零时，返回零**，不设一个观测期的下限。这意味着区间在该行自身的
    # 时间戳处即已结束。``us_firm_characteristics`` 声明
    # ``labels.horizons: 0D``，因为收益在该时点已实现。若设下限，
    # 就会凭空引入案例研究从未声明过的一个观测期的重叠。这个下限适用于
    # 时长非零但短于一根 K 线的区间，因为该区间确实占用了其结束时所在 K 线的一部分。
    # :func:`embargo_from_buffer` 出于同样的原因作了相同区分，
    # 两者对同一声明必须给出一致的结果。
    #
    # 返回观测期数以及解析后的规格所记录的字符串。对于固定时长，该字符串为
    # ``str(pd.Timedelta(...))``，与规格历来记录的形式一致，
    # 因此，只要案例研究的缓冲期可用 Timedelta 表示，就会保留
    # 已发布的运行标识。
    """Observations a declared duration spans, and how to record it.

    Buffers and horizons are hand-authored in ``setup.yaml`` as duration strings, and every
    use of them below is a count of the panel's own observations. Most units are fixed spans
    and divide by the measured cadence. A month is not: `pd.Timedelta` refuses ``1M``
    outright, because January and February are different lengths and there is no answer that
    is right for both.

    On a monthly panel there is no ambiguity to resolve - one month is one observation - so
    the count is the declared number, once the panel has been shown to be recorded in months.
    On any other panel the declaration cannot be honoured at all and this raises rather than
    substituting a nominal month, which would be wrong by however far that panel's month
    differs from the nominal one and would not show in the result.

    **A zero-length declaration answers zero**, and is not floored to one. It says the span
    is closed on the row's own timestamp - ``us_firm_characteristics`` declares
    ``labels.horizons: 0D`` because the return is already realised there - and a floor turns
    that statement into a one-observation overlap the case study never declared. The floor
    belongs on a span that is nonzero but shorter than a bar, which does reach into the bar
    it resolves inside. :func:`embargo_from_buffer` draws the same line for the same reason,
    and the two must not disagree about one declaration.

    Returns the count and the string the resolved spec records. That string is
    ``str(pd.Timedelta(...))`` wherever the duration is fixed, which is what the spec has
    always carried, so a case study whose buffer is expressible as a Timedelta keeps the
    identity it already published.
    """
    # pandas 已弃用表示小时的大写别名，缓冲期声明仍在使用它。
    text = re.sub(r"(?<=\d)H\b", "h", declaration.strip())
    month = _MONTH_DECLARATION.match(text)
    if month is None:
        span = pd.Timedelta(text)
        if span == pd.Timedelta(0):
            return 0, str(span)
        return max(1, int(np.ceil(span / cadence))), str(span)
    low, high = _MONTHLY_CADENCE
    if not low <= cadence <= high:
        raise ValueError(
            f"{field} is declared as {declaration!r}, a calendar month, but this panel is "
            f"recorded at {cadence}. A month has no fixed length, so it can be counted in "
            "observations only on a panel whose observations are months. Declare the span in "
            "days on a panel recorded in days."
        )
    return int(month.group(1)), text


def resolve_causal_request(study: Study, request: dict[str, Any]):
    import polars as pl
    import yaml

    from case_studies.research.contracts import ExecutionTier
    from case_studies.research.identity import ResolvedSpec
    from case_studies.utils.artifact_digest import value_digest
    from utils.artifact_specs import resolve_label_horizon
    from utils.modeling import load_configs, load_modeling_dataset

    tier = ExecutionTier(request["execution_tier"])
    reductions = dict(request["preview_reductions"])
    unknown_reductions = set(reductions) - _DML_PREVIEW_FIELDS
    if unknown_reductions:
        raise ValueError(f"unsupported DML preview reductions: {sorted(unknown_reductions)}")
    # 必须声明每个字段，仅提供一个非空字典还不够。此路径不再回退到共享
    # 预设的 max_samples，因此预览若省略该字段，就会在不作提示的情况下选取全部
    # 样本。这样的预览没有样本数上限，与预览模式的用途相悖。
    if tier is ExecutionTier.PREVIEW:
        missing_reductions = _DML_PREVIEW_FIELDS - set(reductions)
        if missing_reductions:
            raise ValueError(
                "preview causal requests must declare every reduction; missing "
                f"{sorted(missing_reductions)}"
            )
    allowed_overrides = {"nuisance_params"}
    unknown_overrides = set(request["overrides"]) - allowed_overrides
    if unknown_overrides:
        raise ValueError(f"unsupported DML overrides: {sorted(unknown_overrides)}")

    study.require_writable()
    study.activate(tier)
    label_ref = study.labels.get(request["label"], execution_tier=tier)
    # 此次调整只把读取配置的步骤从加载数据之后移到了之前。估计目标所需的列恰好是
    # 处理变量、混杂变量、结果变量和两个连接键。加载器会自行添加后三列，
    # 因此此处提供的名称全部来自 setup.yaml，这段代码不依赖
    # 面板数据。旧做法是先加载数据，再从生成的数据框中选列，
    # 此时加载每一列的开销都已发生。在 us_equities_panel/fwd_ret_1d 上的测量结果如下：
    # 2026-09-11，加载时选列返回的数据形状为 9,973,233 x 7，占用 0.441 GiB，进程峰值内存为
    # 4.93 GiB。不选列的连接结果有 74 列，仅数值数据块就占 5.39 GiB
    # （根据三个数据产物的模式计算得出，未实际加载。当时有笔记本正在运行，剩余内存不足以同时加载它，
    # 所以最后这个数值是算出来的，前两个内存数值则是实测的）。
    # `study.activate` 仍先于这两个步骤执行，因为它负责确定下文读取的 `study.root`。
    setup = yaml.safe_load((study.root / "config" / "setup.yaml").read_text()) or {}
    causal = setup.get("causal") or {}
    treatment = str(causal["treatment"])
    confounders = tuple(str(value) for value in causal["confounders"])
    mds = load_modeling_dataset(
        study.case_study,
        label_ref.name,
        max_symbols=int(reductions.get("max_symbols", 0)),
        columns=[treatment, *confounders],
    )
    if mds.date_col != "timestamp" or not mds.entity_cols:
        raise ValueError("DML runner requires timestamp and an entity key")
    if mds.entity_cols[0] not in {"product", "symbol"}:
        raise ValueError(f"DML runner does not support entity key {mds.entity_cols[0]!r}")
    configs = {
        config["config_name"]: config
        for config in load_configs(
            study.case_study, label_ref.name, "causal_dml", case_dir=study.root
        )
    }
    try:
        config = configs[request["config_name"]]
    except KeyError as error:
        raise ValueError(f"unknown DML configuration {request['config_name']!r}") from error
    seed = int(config.get("seed", RANDOM_SEED))
    n_folds = int(reductions.get("n_folds", config.get("n_folds", 5)))
    n_placebo = int(reductions.get("n_placebo", config.get("n_placebo", 100)))
    # 共享预设仍声明 max_samples，供尚未迁移到此路径的案例研究 DML 阶段
    # 读取并用作默认值。此路径忽略该设置：正式运行使用声明的全部样本，
    # 只有通过 preview_reductions 才能缩减规模，
    # 而 research/causal.py 会拒绝正式请求使用这一设置。因此，共享
    # 预设无法限制正式样本数，解析后的规格记录为 max_samples: 0。
    max_samples = int(reductions.get("max_samples", 0))
    if n_folds < 2 or n_placebo < 0 or max_samples < 0:
        raise ValueError("DML folds, placebos, and sample cap are invalid")

    columns = [mds.date_col, mds.entity_cols[0], treatment, mds.label_col, *confounders]
    missing = sorted(set(columns) - set(mds.dataset.columns))
    if missing:
        raise ValueError(f"DML analysis columns are missing: {missing}")
    holdout = pd.Timestamp(setup["evaluation"]["holdout_start"], tz="UTC")
    # 这里有两个不同的量，过去却共用一个名字。缓冲让每折的训练行与验证标签保持距离，并限定留出期之前的窗口；结果变量的预测跨度表示一个结果要经过多久才会确定，正是它令相邻结果重叠，因此 Newey–West 带宽必须覆盖该跨度。`resolve_label_horizon` 读取后者，其文档字符串也说明后者可能短于前者。在这里的大多数案例中两者一致，但只是配置碰巧相同，并非定义上就相同。因此若按缓冲推导带宽，即便得到正确结果，也只是巧合。
    buffer_declaration = str(mds.label_buffer)
    horizon_declaration = str(
        resolve_label_horizon(study.case_study, label_ref.name, setup) or mds.label_buffer
    )
    date_dtype = mds.dataset.schema[mds.date_col]
    # 确定截点时按观测期数回退。缓冲期所描述的期限
    # 按面板自身的观测期数计量，因此，只要日历不连续，直接按日历时间减去
    # 缓冲期就会得到另一种结果。在每周五个交易日的情况下，21D 的
    # 日历缓冲期约为十五个交易日，这会导致保留下来的最后几行
    # 直到留出集内才实现收益，却没有任何提示。两种计算方式
    # 只在观测连续的面板上才一致，因此以往检查过的那些面板
    # 都没有暴露出这个问题。
    #
    # 因此，必须在确定截点之前测量观测间隔，并且只使用留出期之前的观测。`_observed_cadence` 取相邻观测间隔的众数。如果把留出期内的观测也纳入计算，那么当面板的观测间隔在留出期边界前后发生变化时，原本不参与分析的数据行就会影响缓冲期和隔离期长度的确定。
    entity_col = mds.entity_cols[0]
    populated = mds.dataset.select(columns).drop_nulls()
    pre_holdout = populated.filter(
        pl.col(mds.date_col) < pl.lit(holdout.to_pydatetime()).cast(date_dtype, strict=False)
    ).select(entity_col, mds.date_col)
    if pre_holdout.is_empty():
        raise ValueError("DML request resolved an empty pre-holdout analysis frame")
    cadence = _observed_cadence(pre_holdout, mds.date_col)
    buffer_steps, _ = _declared_steps(buffer_declaration, cadence, field="labels.buffer")
    if buffer_steps < 1:
        # 下方的隔离操作在每个实体内回退 `buffer_steps` 个观测期，因此当
        # 缓冲期为零时，就没有可回退到的行，各实体的截点也会悄然
        # 变为空值。调用方最终只看到“留出集之前的分析数据框为空”，
        # 既看不到相关声明，也看不到原因。目前没有案例研究声明零缓冲期。如果某个
        # 面板的标签确实不需要间隔，就应在此处明确指出，免得
        # 下游接连出现三次失败才发现。
        raise ValueError(
            f"labels.buffer is declared as {buffer_declaration!r}, which spans no "
            "observations, so there is no gap to seal a fold's training rows against its "
            "validation labels. The DML resolver requires a buffer of at least one "
            "observation."
        )
    outcome_horizon_steps, outcome_horizon_label = _declared_steps(
        horizon_declaration, cadence, field="labels.horizons"
    )
    # 下方的隔离操作和安慰剂置换块都使用缓冲期，依据是缓冲期是两个量中
    # 较长的一个。但没有机制保证这一点：两个值均在 setup.yaml 中手动填写，
    # `resolve_label_horizon` 也只说结果期限*可能*较短。如果案例研究
    # 声明的结果期限长于缓冲期，置换块就会短于它本应保留的依赖关系的
    # 持续时间，隔离操作也会使部分结果延伸到
    # 留出集内，两种情况都不会给出提示。
    #
    # 按观测期数而非时长比较，因为下文正是按期数使用这两个量，
    # 而日历月也只能参与这种比较：`1M` 没有固定时长，
    # 所以 `pd.Timedelta` 会直接拒绝它。
    if outcome_horizon_steps > buffer_steps:
        raise ValueError(
            f"outcome horizon {horizon_declaration} spans {outcome_horizon_steps} observations "
            f"and the CV buffer {buffer_declaration} spans {buffer_steps} for "
            f"{label_ref.name!r}. The buffer bounds the pre-holdout window and sizes the "
            "placebo block, so it cannot be shorter than the outcome it is holding clear. "
            "Raise labels.buffer (or labels.variant_buffers) in setup.yaml, or correct "
            "labels.horizons."
        )
    # 回退时在每个实体内计数，而非按整个面板中互不相同的
    # 时间戳计数。标签按该实体自身的观测逐期推进，因此，如果面板中的
    # 某个产品在最后几个交易日有观测缺失，按全局时间戳回退时，
    # 实际回退的该产品观测数就会少于缓冲期指定的数量，导致其最后几行的结果
    # 直到留出集内才确定。只有当每个实体在每个交易日都有交易时，按整个面板计数
    # 才是正确的。这取决于数据本身，函数并不保证这一点。
    #
    # 随后按各实体自身的截点进行隔离，无需将各截点合并为整个面板的统一边界。
    # 如果取最早的截点并应用于全部实体，那么只要有一个
    # 实体的历史记录较早结束，例如一家公司退市或一份合约停止交易，
    # 它就会将边界拉回自己的退出日期，使其他所有实体在没有任何提示的情况下
    # 都只保留面板中较早的一段数据。
    #
    # 如果某实体在留出集之前的观测数不超过 `buffer_steps`，
    # 就没有任何一行的结果能在留出集开始前确定，因此该实体不提供截点，
    # 也不纳入分析。
    per_entity = (
        pre_holdout.unique()
        .sort(entity_col, mds.date_col)
        .group_by(entity_col)
        .agg(
            pl.col(mds.date_col).len().alias("observations"),
            pl.col(mds.date_col).alias("timestamps"),
        )
        .filter(pl.col("observations") > buffer_steps)
        .with_columns(
            pl.col("timestamps")
            .list.get(pl.col("observations") - buffer_steps)
            .alias("entity_cutoff")
        )
    )
    if per_entity.is_empty():
        raise ValueError(
            f"no entity holds more than {buffer_steps} observations before "
            f"{holdout.date()}, so none can absorb the buffer and leave anything to analyse"
        )
    analysis = (
        populated.join(per_entity.select(entity_col, "entity_cutoff"), on=entity_col, how="inner")
        .filter(pl.col(mds.date_col) < pl.col("entity_cutoff"))
        .select(columns)
    )
    if analysis.is_empty():
        raise ValueError("DML request resolved an empty pre-holdout analysis frame")
    # 估计目标只记录一个边界。按实体分别隔离时，能如实概括这些边界的单个值是
    # 其中最宽松的截点：每个实体都只保留自身截点之前的行，且所有实体的
    # 截点都不晚于这个值。
    endpoint_cutoff = pd.Timestamp(per_entity.get_column("entity_cutoff").max())
    analysis = _whole_timestamp_tail(
        analysis,
        timestamp=mds.date_col,
        entity=mds.entity_cols[0],
        max_rows=max_samples,
    )
    if analysis.is_empty():
        raise ValueError("DML request resolved an empty pre-holdout analysis frame")
    # 上文用留出集之前的观测测得了观测间隔，因此隔离期也按这个间隔
    # 换算，无需假设 K 线长度。如果此处仍采用默认换算，
    # 那么对于实际观测间隔与声明间隔不同的面板，隔离期就会按
    # 两者的比值被低估，尽管用同一实测间隔算出的
    # 结果期限仍然正确。按月声明的缓冲期没有固定长度，
    # 仍使用日历换算分支。
    try:
        embargo = embargo_from_buffer(mds.label_buffer, observed_step=cadence)
    except ValueError:
        # 日历换算分支需要 `periods_per_year` 才能将按月声明的缓冲期换算为
        # 观测期数。过去省略它时，月频面板上的 `1M` 会被换算为二十一个观测期，
        # 相当于在按月观测的面板上套用了每月的交易日数。
        # 这样算出的隔离期是声明长度的二十一倍，甚至比它所适用的多数
        # 样本本身还长。
        embargo = embargo_from_buffer(
            mds.label_buffer,
            periods_per_year=int(setup["evaluation"]["periods_per_year"]),
        )
    # 安慰剂置换必须保留的序列依赖来自两个不同的时间尺度，置换块取两者中
    # 较长的一个：重叠标签的跨度是标签期限，处理变量的依赖跨度则来自其自身的
    # 构造窗口。如果只按标签期限确定块大小，就会对一列以 126 个交易日为窗口计算的动量
    # 按每块 21 个交易日进行置换。这已足够接近独立打乱各观测，
    # 以至于所得 p 值不能按其表面含义解读。
    treatment_window_steps = _treatment_persistence_steps(setup, treatment)
    if treatment_window_steps is None:
        # 正式运行遇到这种情况会直接报错。如果只发出警告，仍会登记一个
        # 反驳检验力度不及表面所示的结果，而下游无法将它与
        # 按正确块大小得出的结果区分开来。
        #
        # 预览模式保留警告。该模式用于缩小规模运行，结果用后即可丢弃。因此，
        # 如果让预览失败，就会阻塞每个尚未声明窗口的案例研究的 CI，
        # 却保护不了任何已登记的数值。
        if tier is not ExecutionTier.PREVIEW:
            raise ValueError(
                f"{study.case_study}: no construction window is declared for treatment "
                f"{treatment!r}, so the placebo block would span only the label buffer "
                f"({buffer_steps} bars). Set `causal.treatment_window` in setup.yaml to the "
                "number of bars the treatment's own construction spans, read off the code "
                "that builds the column rather than its name. A canonical refutation will "
                "not be registered against a block that cannot be shown to span the "
                "treatment. One bar is a valid answer for a column built from quantities "
                "carrying the row's own timestamp, and is how it is said."
            )
        warn_the_reader(
            f"{study.case_study}: no construction window is declared for treatment "
            f"{treatment!r}, so the placebo block spans only the label buffer "
            f"({buffer_steps} bars). If the treatment is a rolling statistic, set "
            "`causal.treatment_window` in setup.yaml so the block can span it.",
            source="resolve_placebo_block_size",
            key=("no_treatment_window", study.case_study, treatment),
        )
    block_size = max(buffer_steps, treatment_window_steps or 1)
    block_size_basis = (
        "treatment_window" if block_size == treatment_window_steps else "label_buffer"
    )
    nuisance_params = _resolve_nuisance_params(config, request["overrides"], seed)
    key_frame = analysis.select(mds.entity_cols[0], mds.date_col)
    if key_frame.n_unique([mds.entity_cols[0], mds.date_col]) != key_frame.height:
        raise ValueError("DML analysis keys are not unique")

    computation = {
        "label_artifact": {"digest": label_ref.digest, "name": label_ref.name},
        "feature_artifacts": mds.input_lineage["artifacts"],
        # 这里记录面板自身的特征列表，而非加载时选出的列。上方只请求加载
        # 估计目标要读取的七列。如果在这里也只记录这七列，即使读取的数据产物和计算出的
        # 估计值都相同，此次改动也会使运行标识发生变化，
        # 导致其他案例研究中所有已登记的因果运行都要重新分配标识。
        # `panel_feature_names` 就是加载时不筛选列所会报告的特征列表。
        "feature_names": list(mds.panel_feature_names or mds.feature_names),
        "estimand": {
            "method": "walk_forward_dml",
            "outcome": mds.label_col,
            "treatment": treatment,
            "confounders": list(confounders),
            "treatment_observed_at": "decision_timestamp",
            "outcome_horizon": outcome_horizon_label,
            "holdout_endpoint_cutoff": endpoint_cutoff.isoformat(),
        },
        "cv": {
            "n_folds": n_folds,
            "embargo_periods": embargo,
            "fold_unit": "complete_timestamp_panel",
        },
        "model": {
            "class": "sklearn.ensemble.HistGradientBoostingRegressor",
            "implementation": "scikit-learn",
            "nuisance_params": nuisance_params,
        },
        "numerics": {
            "thread_limit": DML_THREAD_LIMIT,
            "deterministic_reduction": True,
        },
        "refutation": {
            "method": "within_symbol_contiguous_block_permutation",
            "n_placebo": n_placebo,
            "block_size": block_size,
            "block_size_basis": block_size_basis,
            "label_buffer_steps": buffer_steps,
            # 这是确定第二阶段 HAC 带宽所依据的量。在处理变量窗口的相关改动中，
            # 这个量被移除了，现在将其恢复。直到 e71730e4（含）都还在输出它，随后
            # 在 e5604dff 中由 label_buffer_steps 取代。这并非重命名，因为两者是不同的
            # 量：缓冲期是交叉验证的隔离间隔，声明时有意将它设得比所隔离的结果期限
            # 更长。现在同时记录两者，因为笔记本在比较置换块大小与带宽时，
            # 需要说明所指的是哪个时间尺度。在 crypto_perps_funding 上，两者恰好
            # 都等于 1，因此当时的替换看起来没有影响。
            "label_horizon_steps": outcome_horizon_steps,
            "treatment_window_steps": treatment_window_steps,
            "seed": seed,
            "temporal_gap_policy": "reset",
            "observation_cadence": str(cadence),
        },
        "analysis_population": {
            "key_digest": value_digest(key_frame, (mds.entity_cols[0], mds.date_col)),
            "n_rows": analysis.height,
            "n_timestamps": analysis.get_column(mds.date_col).n_unique(),
            "max_samples": max_samples,
        },
        "input_data_spec": mds.input_lineage,
        "source_identity": _causal_source_identity(),
        "runtime_identity": _causal_runtime_identity(),
    }
    if tier is ExecutionTier.PREVIEW:
        computation["preview_reductions"] = reductions
    provenance = _causal_runtime_provenance(study, notebook=request.get("notebook"))
    spec = ResolvedSpec.create(
        family="causal_dml",
        label=label_ref.name,
        seed=seed,
        computation=computation,
        provenance=provenance,
        config_name=config["config_name"],
        execution_tier=tier.value,
    ).as_dict()
    context = DMLResearchContext(
        analysis=analysis.to_pandas(),
        treatment_col=treatment,
        outcome_col=mds.label_col,
        confounder_cols=confounders,
        time_col=mds.date_col,
        entity_col=mds.entity_cols[0],
        n_folds=n_folds,
        embargo=embargo,
        n_placebo=n_placebo,
        # 块大小取缓冲期与处理变量构造窗口中较长的一个；
        # 带宽则依据结果期限确定。分块是为了保留置换时必须维持的
        # 依赖关系，这种依赖有两个来源：
        # 标签覆盖的时段相互重叠，各折因此用缓冲期隔开训练数据与验证标签；
        # 缓冲长度衡量的就是这一间隔。处理变量自身的滚动窗口也会在整个窗口跨度内引入
        # 依赖。带宽用于校正结果重叠的影响，
        # 而单个结果延伸多远正是由结果期限决定的。Newey-West 估计值
        # 并不随带宽单调变化，因此若依据错误的量确定带宽，
        # 就无法预知误差方向。
        #
        # 此处的数值与上方规格登记的数值相同。相关数值只推导一次，
        # 再分别传给规格和分析，因为如果规格记录的块大小与分析实际使用的不符，
        # 就比只保留其中任一数值更糟。
        block_size=block_size,
        seed=seed,
        horizon=outcome_horizon_steps,
        expected_step=cadence,
        nuisance_params=nuisance_params,
        runtime_provenance=provenance,
    )
    return spec, context


def _frozen_fraction(refutation: dict) -> float | None:
    # 中文说明
    # 分块置换无法移动的处理变量观测行所占的比例，或 None。
    #
    # `run_dml_analysis` 在每次拟合时计算该比例，并提醒读者必须将它与
    # p 值结合解读。如果片段短到容不下两个块，其中各行就会保留观测值，
    # 从而使安慰剂分布产生偏差，使 p 值趋向 p = 1。如果反驳检验中
    # 成功的安慰剂置换次数过少，就会返回空字典，没有比例可供记录。此时应记为 None，
    # 而非 0.0，因为零表示置换移动了每一行。
    """The share of treatment rows block permutation could not move, or None.

    `run_dml_analysis` computes it on every fit and warns that it must be read alongside
    the p-value: rows in segments too short to hold two blocks keep their observed values,
    so the placebo distribution is biased toward p = 1. A refutation that produced too few
    successful placebos returns an empty dict and there is no fraction to record - None,
    not 0.0, because zero is the claim that permutation moved every row.
    """
    value = refutation.get("placebo_frozen_fraction")
    return float(value) if value is not None else None


def _placebo_draws_json(refutation: dict) -> str | None:
    # 中文说明
    # 将用于计算 ``refutation_p`` 的安慰剂抽样结果序列化。没有抽样结果时返回 None。
    #
    # ``causal_runs`` 过去只存储两个标量：p 值和成功抽样次数。
    # 因此，每个因果分析笔记本绘制置换分布图时，都无法从注册表取得绘图数据。
    # 各笔记本通过 ``ref.get("placebo_effects", [])`` 从内存中的结果读取抽样值。
    # 只有执行拟合的那次运行才会填入这些值，后续每次读取时它们都是空的，
    # 于是绘图条件未满足，图中一片空白，正文却仍在描述这幅图。
    #
    # 这些抽样结果是证伪检验结论的依据，而非诊断过程中附带产生的数据。
    # 单凭 p 值无法判断这些置换抽样值究竟能否支持拒绝原假设。
    # 置换分布则让读者看到，实际观测到的效应与噪声产生的效应相比处于什么位置。
    """Serialize the placebo draws behind ``refutation_p``, or None when there are none.

    ``causal_runs`` stored only the scalars - the p-value and the successful draw count -
    so the permutation-distribution figure every causal notebook draws had no source in
    the registry. Each notebook read ``ref.get("placebo_effects", [])`` from an in-memory
    result, which is populated on the run that fits and empty on every reader afterwards,
    so the figure rendered blank behind its guard while the prose described it.

    The draws are the evidence for the refutation verdict, not a diagnostic byproduct: a
    p-value cannot say whether the draws could have rejected at all, and the distribution
    is what shows a reader the observed effect against what noise produces.
    """
    draws = refutation.get("placebo_effects")
    if not draws:
        return None
    return json.dumps([float(value) for value in draws])


def _placebo_t_stats_json(refutation: dict) -> str | None:
    # 中文说明
    # 将安慰剂 t 统计量序列化。没有这些统计量时返回 None。
    #
    # 自改用 t 统计量以来，``refutation_p`` 就是根据这些抽样值计算的。
    # 上面序列化的 theta 值仍值得保存，因为读者需要查看效应的大小。
    # 但用 theta 值绘制的图已无法展示计算 p 值所用的分布，
    # 因为置换处理变量会增大 ``var(T_res)``，
    # 从而使每个安慰剂 theta 值在计算中向零收缩。这两个量分别存入两列。
    # 如果一行只有 theta 值而没有 t 统计量，就说明其 p 值是在修正前计算的，
    # 让读者能辨认出这一点很重要。
    """Serialize the placebo t-statistics, or None when there are none.

    These are the draws ``refutation_p`` is computed on since the t-statistic
    correction. The thetas serialized above are still worth storing - a
    reader wants the effect scale - but a figure drawn from them no longer shows the
    distribution the p-value came from, because permuting the treatment inflates
    ``var(T_res)`` and shrinks every placebo theta toward zero by arithmetic. Two
    quantities, two columns; a row carrying thetas and no t-statistics is one whose
    p-value predates the correction, and that is worth being able to see.
    """
    draws = refutation.get("placebo_t_stats")
    if not draws:
        return None
    return json.dumps([float(value) for value in draws])


def run_resolved_causal_request(
    study: Study,
    spec: dict[str, Any],
    context: DMLResearchContext,
    *,
    supersedes: str | None = None,
):
    import math

    from case_studies.research.causal import CausalResult
    from case_studies.utils.registry.registration import (
        check_causal_supersedes,
        declare_causal_supersedes,
    )
    from case_studies.utils.registry.registration import register_causal_run as register_record
    from case_studies.utils.registry.specs import canonical_json, training_hash_from_spec

    causal_hash = training_hash_from_spec(spec)
    try:
        cached = CausalResult.open(
            study,
            causal_hash,
            include_preview=spec["execution_tier"] == "preview",
        )
    except KeyError:
        cached = None
    if cached is not None:
        if training_hash_from_spec(cached.spec) != causal_hash:
            raise ValueError(f"causal cache conflicts with {causal_hash}")
        if not cached.complete:
            # 如果返回这条缓存记录，第一次不完整的拟合就会成为最后一次拟合：
            # 后续每次运行都会读取这条记录，缺失的部分再也不会重新计算。
            # 指出具体缺少哪一部分，才能区分“删除这条记录并重新拟合”和“注册表已损坏”
            # 这两种情况。通常的原因是，证伪检验中大多数安慰剂样本的
            # 重新拟合都失败了。
            raise ValueError(
                f"causal row {causal_hash} is registered but incomplete - "
                f"n_obs={cached.metrics.get('n_obs')}, "
                f"effect={cached.metrics.get('dml_effect')}, "
                f"refutation_p={cached.metrics.get('refutation_p')}, "
                f"successful_placebos={cached.metrics.get('refutation_n_successful')}. "
                "Delete the row and re-run; serving it would leave the gap permanent."
            )
        if supersedes is not None:
            # 即使不重新拟合，也必须写入替代声明，因为修复依靠的正是这一步。
            # 如果注册表已有两个尚未声明替代关系的标识，它会提示作者重新注册较新的标识，
            # 并指明它替代的旧标识。这样做会产生相同的 causal_hash，
            # 因此会命中缓存并跳过拟合。如果在这里直接返回而不写入，
            # 替代声明就会悄然丢失，标签仍无法解析，
            # 笔记本却会报告成功。
            # register_causal_run 只填充该列一次，
            # 并校验传入的值。
            declare_causal_supersedes(
                study.case_study,
                causal_hash,
                supersedes_hash=supersedes,
                label=context.outcome_col,
                tier=str(spec["execution_tier"]),
                case_dir=study.storage_root(spec["execution_tier"]),
            )
        return cached

    # 应在拟合前检查，不能等到拟合后。注册表中可能已有该标签的当前标识，
    # 而本次运行未声明替代它，这种情况下注册表会拒绝写入。现在检查，
    # 只需读取一次就能指出应声明的哈希值。如果等到写入时才检查，就得先完成拟合和
    # 每一次安慰剂重新拟合。对于这种规模的面板，这意味着花上一小时，
    # 才得知注册表在第一折开始前就能指出的问题。
    #
    # 出现这种状态的原因已经改变，此处原先的说法已不准确：
    # “每次编辑此模块后都会出现这种状态，因为规格中含有整个文件的哈希值”。
    # `_causal_source_identity` 已不再对模块求哈希，而是返回声明的
    # `CAUSAL_RUNNER_VERSION`，因此仅编辑此文件不会改变任何标识。
    # 只有手动调高这个整数才会改变标识，届时所有案例研究中经解析器执行的
    # 每次拟合都会同时更换标识，所以拟合前的检查比过去更重要。
    # `tests/test_causal_prefit_supersedes_check.py` 确保这项检查与写入时的规则一致，
    # 检查直接调用该规则，无需重新实现。
    check_causal_supersedes(
        study.case_study,
        causal_hash,
        label=context.outcome_col,
        tier=str(spec["execution_tier"]),
        supersedes_hash=supersedes,
        case_dir=study.storage_root(spec["execution_tier"]),
    )
    nuisance_y = HistGradientBoostingRegressor(**context.nuisance_params)
    nuisance_t = HistGradientBoostingRegressor(**context.nuisance_params)
    thread_limit = int(
        spec["computation"].get("numerics", {}).get("thread_limit", DML_THREAD_LIMIT)
    )
    results = run_dml_analysis(
        context.analysis,
        context.treatment_col,
        context.outcome_col,
        list(context.confounder_cols),
        n_folds=context.n_folds,
        embargo=context.embargo,
        n_placebo=context.n_placebo,
        block_size=context.block_size,
        seed=context.seed,
        horizon=context.horizon,
        time_col=context.time_col,
        entity_col=context.entity_col,
        model_y=nuisance_y,
        model_t=nuisance_t,
        expected_step=context.expected_step,
        thread_limit=thread_limit,
    )
    dml = results["dml_result"]
    if not all(math.isfinite(float(dml[name])) for name in ("theta", "se_hac")):
        raise ValueError("DML fit did not produce a finite effect and HAC standard error")
    refutation = results.get("refutation", {})
    refutation_p = refutation.get("empirical_p")
    refutation_n = refutation.get("n_successful")
    case_dir = study.storage_root(spec["execution_tier"])
    register_record(
        study.case_study,
        causal_hash,
        # 本次运行替代的标识，取自笔记本的 SUPERSEDES_CAUSAL。使用此文件的新版本
        # 重新拟合，会为同一标签生成第二个规范标识，而读取时每个标签必须恰好解析为
        # 一个标识。如果没有替代声明，register_record 就会
        # 拒绝第二个标识。
        supersedes_hash=supersedes,
        label=context.outcome_col,
        treatment=context.treatment_col,
        confounders_json=json.dumps(list(context.confounder_cols)),
        embargo=context.embargo,
        n_folds=context.n_folds,
        n_obs=int(dml["n_obs"]),
        dml_effect=float(dml["theta"]),
        dml_se_hac=float(dml["se_hac"]),
        # 记录该标准误来自哪个估计量。由于上面的 isfinite 检查，
        # 这条路径只会注册稳健标准误，但原先的记录无法说明用的是两个估计量中的哪一个。
        # 通过检查不能代替记录估计量。
        covariance_type=str(dml["covariance_type"]),
        p_value_hac=float(results["p_value_hac"]),
        naive_effect=float(results["naive_effect"]),
        confounding_bias_pct=float(results["confounding_bias_pct"]),
        refutation_p=float(refutation_p) if refutation_p is not None else None,
        refutation_n_successful=int(refutation_n) if refutation_n is not None else None,
        refutation_placebo_json=_placebo_draws_json(refutation),
        refutation_placebo_t_json=_placebo_t_stats_json(refutation),
        # 处理变量各行中，置换无法移动的行所占的比例。运行器会提醒读者
        # 结合 p 值解读这一比例，但只有实际执行拟合时才会发出警告。
        # 在这条路径中，上面的分支一旦命中缓存便直接返回，不执行拟合，也不触发警告。
        # 把这一比例写入注册表后，从缓存中也能查到这个数值，
        # 而新运行的拟合原先只在 stdout 中给出它。
        refutation_frozen_fraction=_frozen_fraction(refutation),
        spec_json=canonical_json(spec),
        # `causal_runs.notebook` 用于标明哪份笔记本生成了这条记录，但这条路径过去
        # 写入的是模块名。`spec_json.provenance.entry_point` 已经包含这个模块名，
        # 而且所有因果分析笔记本都共用它。`us_firm_characteristics` 就体现了这一后果：
        # 直接调用 `register_causal_run` 写入的三条记录归在 `09_causal_dml` 下，
        # 经此路径写入的三条归在 `case_studies.utils.causal` 下，同一份笔记本的记录
        # 被分成了两组。请求未指定笔记本时填 NULL，因为填错名称比留空更糟。
        # 这是独立的列，不属于规格，因此不会改变 `causal_hash`。
        notebook=(spec.get("provenance") or {}).get("notebook_path"),
        started_at=results.get("started_at"),
        elapsed_s=results.get("elapsed_s"),
        case_dir=case_dir,
    )
    return CausalResult.open(
        study,
        causal_hash,
        include_preview=spec["execution_tier"] == "preview",
    )


# ---------------------------------------------------------------------------
# 注册表集成
# ---------------------------------------------------------------------------


def register_causal_run(
    case_study_id: str,
    label: str,
    results: dict,
    predictions=None,
    *,
    treatment_col: str = "",
    confounder_cols: list[str] | None = None,
    n_folds: int = 5,
    embargo: int = 0,
    time_col: str | None = None,
    block_size: int | None = None,
    n_placebo: int | None = None,
    seed: int | None = None,
    horizon: int | None = None,
    max_samples: int | None = None,
    max_symbols: int | None = None,
    development_end: str | None = None,
    config_name: str = "dml",
    notebook: str = "causal_dml",
    case_dir=None,
    started_at: str | None = None,
    elapsed_s: float | None = None,
    supersedes_hash: str | None = None,
) -> str:
    # 中文说明
    # 在专用的 `causal_runs` 表中注册一次因果 DML 运行。
    #
    # 因果 DML 估计的是处理效应，而非横截面得分，因此其运行记录
    # 单独存表，与预测模型族使用的 `training_runs`、
    # `prediction_sets` 和 `prediction_metrics` 分开。
    # 为保持向后兼容，函数仍接受 `predictions` 参数（逐行残差 + ATE），
    # 但不再持久化保存它：下游没有代码读取它，
    # 而重新生成诊断结果的标准做法是重新运行
    # 案例研究笔记本。
    """Register a causal DML run in the dedicated `causal_runs` table.

    Causal DML estimates a treatment effect rather than a cross-sectional
    score, so it lives in its own table, distinct from `training_runs`,
    `prediction_sets`, and `prediction_metrics` which serve predictive
    families. The `predictions` argument (per-row residuals + ATE) is
    accepted for backward compatibility but no longer persisted: it has
    no downstream readers, and re-running the case study notebook is the
    canonical way to regenerate diagnostics.
    """
    import json

    # 为注册辅助函数设置别名，以免遮蔽此包装函数自身的名称。
    # 否则，如果日后重构时将这条导入语句移到模块级，
    # 下面的调用就会陷入无限递归。
    from case_studies.utils.registry.registration import (
        register_causal_run as _register_causal_run,
    )
    from case_studies.utils.registry.specs import (
        build_training_spec,
        canonical_json,
        training_hash_from_spec,
    )

    dml_result = results.get("dml_result", {})
    ref = results.get("refutation", {})

    causal_params = {"treatment": treatment_col, "embargo": embargo}
    if confounder_cols:
        causal_params["confounders"] = confounder_cols
    if time_col is not None:
        causal_params["time_col"] = time_col
    if block_size is not None:
        causal_params["block_size"] = block_size
    if n_placebo is not None:
        causal_params["n_placebo"] = n_placebo
    if seed is not None:
        causal_params["seed"] = seed
    if horizon is not None:
        causal_params["horizon"] = horizon
    if max_samples is not None:
        causal_params["max_samples"] = max_samples
    if max_symbols is not None:
        causal_params["max_symbols"] = max_symbols
    if development_end is not None:
        causal_params["development_end"] = development_end

    # 注意：此规格不含 `identity_version`，而 `current_causal_identities` 会跳过
    # 所有缺少该字段的记录。因此，经此包装函数注册的运行虽然会写入
    # `causal_runs`，却无法解析：返回的标签当前标识集合为空，
    # 读取它的笔记本既不显示结果，也不报错。
    #
    # 仅在此处标注版本 3 无法解决问题：如果载荷不是 `ml4t.resolved-spec/v1`，
    # `project_training_identity` 就会拒绝版本 3 的标识，而只有
    # `resolve_causal_request` 才能生成这种载荷。需要逐一修改笔记本，让它们改用解析器。
    # `tests/test_causal_rows_are_resolvable.py` 列出了尚待修改的笔记本。
    #
    # 2026-08-25 对九个注册表的实测结果：crypto 有 2/2 条记录可见，cme 为 6/6，
    # fx 为 3/3，均由解析器写入。us_firm 为 0/3，etfs 为 0/1，均由包装函数写入。
    # sp500_options 唯一的一条记录确实可见，但它是在该笔记本改用此包装函数之前写入的，
    # 所以它记录的是笔记本已不再使用的路径。笔记本下次运行时，
    # 注册的记录将不可见。共有五份笔记本调用此函数，
    # 不要在前两份完成迁移后就删除它。

    # 当 `case_studies/config/dml/` 中只有一个文件时，此处直接写死了预设名称。
    # 如果沿用这种做法，声明了其他预设的案例研究就会在规格中记录一个实际未使用的
    # 配置名，任何使用方都无法按名称选出这次运行。默认值使所有仍使用
    # 共享预设的案例研究都能保留原有标识。
    spec = build_training_spec(
        "causal_dml",
        config_name,
        label,
        n_folds=n_folds,
        causal_params=causal_params,
    )
    causal_hash = training_hash_from_spec(spec)

    # 未知的 p 值保留为 NULL，不要在没有提示的情况下将其强制转换为
    # 1.0。HAC p 值因下溢而恰好等于 0.0，表示结果高度显著，
    # 使用 ``or 1.0`` 会使其含义完全相反。
    p_value_hac = results.get("p_value_hac")
    refutation_p = ref.get("empirical_p")
    refutation_n = ref.get("n_successful")

    _register_causal_run(
        case_study_id,
        causal_hash,
        label=label,
        treatment=treatment_col,
        confounders_json=json.dumps(confounder_cols or []),
        embargo=embargo,
        n_folds=n_folds,
        n_obs=int(dml_result.get("n_obs", 0)),
        dml_effect=float(dml_result.get("theta", 0.0)),
        dml_se_hac=float(dml_result.get("se_hac", 0.0)),
        covariance_type=(
            str(dml_result["covariance_type"]) if "covariance_type" in dml_result else None
        ),
        p_value_hac=float(p_value_hac) if p_value_hac is not None else None,
        naive_effect=float(results.get("naive_effect", 0.0)),
        confounding_bias_pct=float(results.get("confounding_bias_pct", 0.0)),
        refutation_p=float(refutation_p) if refutation_p is not None else None,
        refutation_n_successful=int(refutation_n) if refutation_n is not None else None,
        refutation_placebo_json=_placebo_draws_json(ref),
        refutation_placebo_t_json=_placebo_t_stats_json(ref),
        refutation_frozen_fraction=_frozen_fraction(ref),
        spec_json=canonical_json(spec),
        notebook=notebook,
        started_at=started_at or results.get("started_at"),
        elapsed_s=elapsed_s if elapsed_s is not None else results.get("elapsed_s"),
        # 本次运行替代的因果标识。重新拟合会为同一标签生成第二个规范
        # 标识，而 `CausalResult.one` 必须将每个标签解析为恰好一个标识，
        # 因此在此明确声明替代关系链，无需根据 `created_at` 推断。
        # 各笔记本将自己的 SUPERSEDES_CAUSAL 参数传递到这里。
        supersedes_hash=supersedes_hash,
        case_dir=case_dir,
    )

    p_hac_display = f"{float(p_value_hac):.4f}" if p_value_hac is not None else "n/a"
    print(f"  -> registered causal_dml (causal_hash={causal_hash}, p_hac={p_hac_display})")
    return causal_hash
