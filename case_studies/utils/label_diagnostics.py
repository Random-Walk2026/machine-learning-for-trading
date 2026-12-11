# 中文说明
# 各案例研究共用的重叠标签面板诊断。
#
# 这里的两个统计量回答同一个问题：每根 K 线都有一个标签，其预测期跨越多根 K 线，这样的标签究竟包含多少独立信息？计算时稍有疏忽，两者都会因同样的三种做法而出错：只用单个实体计算而不使用整个面板，忽略重叠窗口的并发性，或把数据框的行序误当成计算预测期所用的网格。
#
# 第三种错误正是两个函数都接受 `bar_col` 的原因。诊断数据框通常只包含标签非空的行。如果因服务中断、交易所跳过一次结算或某个标的尚未上市而缺少一根 K 线，保留下来的行就会挤在一起，掩盖缺口。此时，按保留行的顺序计数会把缺口两侧的两行当作相邻行。这样一来，本无交集的窗口看起来有了重叠，而网格上相距 `lag` 的窗口对也会与相距更远的窗口对合并计算。`bar_col` 指定记录每行网格位置的列。标签的预测期按这个网格计量，调用方用生成标签时的数据框，在删除任何行之前构建网格。计算只用到同一实体内的位置差，因此网格原点可任意选取。
"""Panel diagnostics for overlapping labels, shared across the case studies.

Both statistics here answer the same question - how much independent information a
per-bar label with a multi-bar horizon actually carries - and both are wrong in the
same three ways when computed carelessly: on one entity rather than the panel, with
the concurrency of overlapping windows ignored, or with the frame's row order
mistaken for the grid the horizon is counted in.

The third is why both take `bar_col`. A diagnostics frame usually holds only rows
with a non-null label, and where a bar is missing - an outage, a settlement an
exchange skipped, a symbol that had not listed - the surviving rows close over the
hole. Counting positions among survivors then makes the two rows either side of a
hole adjacent, so windows that share nothing appear to overlap and windows `lag`
apart on the grid are pooled with windows further apart. `bar_col` names each row's
position on the grid the label's horizon is measured in, which the caller builds
from the frame the label was built on, before any row was dropped. Only differences
within an entity are read, so any affine origin will do.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from ml4t.engineer.labeling import calculate_label_uniqueness


def panel_autocorrelation(
    frame: pl.DataFrame,
    column: str,
    *,
    max_lag: int,
    bar_col: str,
    entity_col: str = "symbol",
) -> np.ndarray:
    # 中文说明
    # 汇集各实体的数据，计算 *column* 在滞后阶数 1..max_lag 下的自相关系数。
    #
    # 只有当两行属于同一实体，且它们的 `bar_col` 位置之差恰好等于滞后阶数时，才保留这对观测。因此，没有观测对横跨两个实体，也没有观测对跨过网格中的缺口。合并计算前，先在每个实体内减去该列的均值。若省略这一步，而面板中各实体的均值水平不同，就会把实体间的水平差异误判为持续性。即使序列在每个实体内都取常数，谈不上自相关，计算结果也会是 1.0。
    #
    # 单个实体的估计结果只反映该实体的情况。它与面板估计结果的差异，在最关键的滞后阶数上最大，即滞后阶数等于标签预测期时。若某个滞后阶数没有符合条件的观测对，就将结果记为 NaN，而不删除该项。这样，返回的数组始终有 `max_lag` 个元素，用它绘图时，滞后轴上的位置也始终与实际阶数对应。
    """Autocorrelation of *column* at lags 1..max_lag, pooled across entities.

    A pair is kept only if both rows belong to the same entity and their `bar_col`
    positions differ by exactly the lag, so no pair spans two entities and none
    spans a hole in the grid. The column is demeaned within its entity before
    pooling: without the demeaning a panel whose entities sit at different levels
    reports that level dispersion as persistence, and a series that is constant
    inside every entity - so with no autocorrelation to speak of - would come back
    at 1.0.

    A single-entity estimate is a claim about that entity, and the two disagree
    most at the lag that matters - the label horizon. A lag with no surviving pair
    is reported as NaN rather than dropped, so the returned array always has
    `max_lag` entries and the lag axis of a figure drawn from it stays honest.
    """
    centred = frame.select(
        entity_col,
        pl.col(bar_col).alias("_bar"),
        (pl.col(column) - pl.col(column).mean().over(entity_col)).alias("_centred"),
    )
    out = []
    for lag in range(1, max_lag + 1):
        lagged = centred.select(
            entity_col,
            (pl.col("_bar") - lag).alias("_bar"),
            pl.col("_centred").alias("_lagged"),
        )
        pairs = centred.join(lagged, on=[entity_col, "_bar"], how="inner")
        value = pairs.select(pl.corr("_centred", "_lagged")).item() if pairs.height else None
        out.append(np.nan if value is None else value)
    return np.array(out, dtype=float)


def effective_sample_size(
    frame: pl.DataFrame,
    *,
    bar_col: str,
    horizon: int | None = None,
    horizon_col: str | None = None,
    entity_col: str = "symbol",
) -> tuple[int, float]:
    # 中文说明
    # 对于每根 K 线采样一次、预测期为 *horizon* 根 K 线的标签，返回 (rows, N_eff)。
    #
    # 如果各行的窗口长度不尽相同，就传入 ``horizon_col`` 而非 ``horizon``。例如，事件标签要等到触及障碍或合约到期时才确定。该列保存每行的窗口长度，单位与 ``bar_col`` 相同。传入单个 ``horizon`` 对应各行取值相同的特例。若用窗口长度的中位数代替各行的实际长度，算出的就是一个实际各行都没有的标签的重叠程度。
    #
    # ``N_eff`` 是第 7.2 节中各标签平均唯一性之和：每行按其前瞻窗口中未被其他并发标签覆盖的部分所占的比例加权。并发性取决于同一实体的窗口如何重叠，因此要在每个实体自己的网格位置上计算权重，再将权重求和。起点位于缺口之后的窗口与缺口之前的窗口没有并发区间。
    #
    # **一个标签占用的是 ``horizon`` 个收益区间，而非 ``horizon + 1`` 根 K 线。** 第 *i* 根 K 线上的标签为 $P_{i+h}/P_i - 1$，因此它用到第 $i{+}1 \ldots i{+}h$ 根 K 线对应的收益率，共 *h* 个。第 *i+1* 根 K 线上的标签与它共享其中的 $h-1$ 个，这就是审计记录中打印的重叠区间数。如果传入 K 线闭区间 ``[i, i+h]``，就会把作为起点的 K 线也算进去，使每个标签横跨 ``h+1`` 个单位。这样，即使相邻标签没有任何共同的收益区间，看起来也会共享一个区间。
    #
    # 预测期为一个交易日的情形足以判明哪种算法正确：相邻的一日远期收益率取自互不重叠的收益区间，彼此完全独立，因此每个权重都必须为 1，``N_eff`` 必须等于 ``N``。采用 K 线闭区间时，此处返回的却是 ``N/2``。在没有缺口的网格上，平均唯一性收敛到 ``1/h``，因此 ``N_eff`` 趋于 ``N/h``，即该阶段的标准所引用的参考值。在有缺口的网格上，结果高于该参考值，因为缺口会让重叠提前结束。
    #
    # *frame* 应只包含标签非空的行，因此每行都有完整的前瞻窗口，尽管最后几个窗口的终点 K 线本身并不在 *frame* 中。因此，窗口终点不设上限，并发数数组也延伸至最后一个窗口的终点之后。若截断数组，恰好会缩短最后这几个窗口。
    """Return (rows, N_eff) for a label sampled every bar over *horizon* bars.

    Pass ``horizon_col`` instead of ``horizon`` where the window is not the same length
    for every row - an event label that resolves when a barrier is hit or when a contract
    expires. The column holds each row's window in the same units as ``bar_col``, and a
    single ``horizon`` is the special case where every row carries the same value. A
    median window standing in for a variable one prices the overlap of a label none of
    the rows has.

    ``N_eff`` is Chapter 7.2's average-uniqueness sum: each row is weighted by the
    share of its forward window no concurrent label also spans. Concurrency is a
    property of one entity's overlapping windows, so the weights are computed per
    entity and summed, over the entity's own grid positions - a window that starts
    on the far side of a hole is concurrent with nothing on the near side.

    **What a label occupies is ``horizon`` return intervals, not ``horizon + 1``
    bars.** The label at bar *i* is $P_{i+h}/P_i - 1$, so it consumes the returns
    realised over bars $i{+}1 \\ldots i{+}h$ - *h* of them - and the label at *i+1*
    shares $h-1$ of those, which is the overlap the audit record prints. Passing a
    closed bar interval ``[i, i+h]`` instead counts the anchor bar as consumed and
    makes every label span ``h+1`` units, so consecutive labels appear to share one
    interval even when they share none.

    The one-session horizon is the case that settles it: consecutive one-day
    forward returns are built from disjoint returns and are fully independent, so
    every weight must be 1 and ``N_eff`` must equal ``N``. The closed-bar form
    returns ``N/2`` there. On a gapless grid average uniqueness converges to
    ``1/h``, so ``N_eff`` tends to ``N/h`` - the reference value the stage standard
    cites - and a grid with holes sits above it, because a hole ends an overlap
    early.

    *frame* is expected to hold only rows with a non-null label, so every row has a
    complete forward window even though the bars closing the last few are not
    themselves rows of *frame*; the endpoints are left uncapped and the concurrency
    array extended past the last window's end rather than truncated, which would
    shorten exactly those windows.
    """
    if (horizon is None) == (horizon_col is None):
        raise ValueError("pass exactly one of horizon and horizon_col")
    # `maintain_order=True` 使求和结果可以复现。浮点数加法不满足结合律，而 polars 不保证各组的返回顺序，因此对同一个数据框求和两次，结果的最低几位可能不同。按整数打印时，两次结果可能恰好落在舍入边界的两侧：在输入完全相同且标签摘要值未变的情况下，sp500_options 的 fwd_ret_10d 在一次运行中报告的 N_eff 为 39,746，下一次则为 39,747。
    rows, weight = 0, 0.0
    for _, group in frame.group_by([entity_col], maintain_order=True):
        bars = group[bar_col].to_numpy()
        order = np.argsort(bars)
        events = bars[order] - bars.min()
        windows = horizon if horizon_col is None else group[horizon_col].to_numpy()[order]
        ends = events + windows - 1
        weights = calculate_label_uniqueness(events, ends, n_bars=int(ends.max()) + 1)
        rows += group.height
        weight += float(weights.sum())
    return rows, weight
