# 中文说明
# 九个 ``01_feasibility_analysis`` 笔记本共用的诊断函数。
#
# 这里的每个辅助函数都回答本阶段对每个案例研究提出的一个问题，
# 所用方法也适用于面板数据。数据加载、绘图和结果解读仍由笔记本负责。
# 有些统计量要正确计算，所需代码就会超出单个单元格的合理长度，
# 这些计算放在这里。
"""Diagnostics shared by the nine ``01_feasibility_analysis`` notebooks.

Each helper here answers a question the stage asks of every case study, in a form
that survives being applied to a panel. The notebooks keep the loading, the
figures and the interpretation; what lives here is the statistic whose correct
version is longer than a cell should be.
"""

from __future__ import annotations

import numpy as np
import polars as pl

__all__ = ["cross_sectional_persistence", "exceedance_curve", "fold_timeline", "panel_acf"]


def fold_timeline(ax, splits: list[dict], *, holdout: tuple[str, str]) -> None:
    # 中文说明
    # 根据调用方已有的边界，在 ``ax`` 上绘制前向滚动验证的各折。
    #
    # :func:`ml4t.diagnostic.visualization.cv_plots.plot_cv_folds` 接受一个划分器，
    # 并用它重新划分传入的时间轴，因此图中展示的是第二次计算的结果，
    # 可能与笔记本报告的划分不一致。在一条截断至最后一个验证日期的时间轴上，
    # 两者就差了十一天。本函数直接绘制已有的边界，
    # 因此图中各折与实际划分始终一致。
    #
    # 参数
    # ----------
    # splits
    #     由 ``utils.cv_splits.generate_cv_splits`` 返回，每折包含 ``fold``、
    #     ``train_start``、``train_end``、``val_start``、``val_end``。
    #     按划分器返回的顺序传入即可。绘图时，最早的一折排在首行，
    #     使各行按时间顺序向前推进。``train_end`` 与
    #     ``val_start`` 之间是清除间隔，图中也按此标出。
    #
    #     每行使用划分器给出的 ``fold`` 作为标签。划分器按时间先后为各折编号，
    #     因此各行的编号随时间递增。后续每个阶段都在表中显示同一编号，
    #     并以它为键。如果按行的位置重新编号，图中的“第 0 折”
    #     就会与案例研究其余部分报告的“第 0 折”对应不同的划分。
    #
    #     调用方在文字说明中应根据自己拿到的划分确定编号方向，不宜照搬此处的表述。
    #     在 `ml4t-diagnostic` 0.1.4 之前，这句话把方向写反了，
    #     所有沿用这段文档字符串措辞的笔记本也都把方向写反了。
    # holdout
    #     留出集的起止日期，其范围以各折后方的底色标出。
    """Draw walk-forward folds on ``ax`` from the boundaries a caller already has.

    :func:`ml4t.diagnostic.visualization.cv_plots.plot_cv_folds` takes a splitter and
    re-splits whatever timeline it is handed, so the picture it draws is a second
    computation that can disagree with the one the notebook reports - it did, by
    eleven days, on a timeline truncated at the last validation date. This draws the
    boundaries themselves, so the figure and the folds cannot come apart.

    Parameters
    ----------
    splits
        As returned by ``utils.cv_splits.generate_cv_splits``: ``fold``,
        ``train_start``, ``train_end``, ``val_start``, ``val_end`` per fold. Pass
        them in the order the splitter returned; the rows are drawn earliest-first
        here so the picture runs forward in time. The span between ``train_end``
        and ``val_start`` is the purge gap and is drawn as such.

        Each row is labelled with the splitter's own ``fold``, which numbers folds
        chronologically, so the labels count up as the rows move forward. Every
        later stage prints and keys its tables on that same number, so relabelling
        the rows by position would make this figure's "Fold 0" a different fold
        from the one the rest of the case study reports.

        A caller's prose should derive the direction from the splits it holds
        rather than restate it from here. This sentence was the opposite until
        `ml4t-diagnostic` 0.1.4, and every notebook that took its wording from this
        docstring inherited the reversal.
    holdout
        Start and end of the holdout, shaded behind the folds.
    """
    from matplotlib.patches import Patch

    from utils.style import COLORS

    bands = [
        ("train_start", "train_end", COLORS["blue"]),
        ("val_start", "val_end", COLORS["amber"]),
    ]
    splits = sorted(splits, key=lambda split: split["train_start"])
    for row, split in enumerate(splits):
        for lo, hi, color in bands:
            ax.barh(row, split[hi] - split[lo], left=split[lo], height=0.62, color=color)
        ax.barh(
            row,
            split["val_start"] - split["train_end"],
            left=split["train_end"],
            height=0.62,
            color=COLORS["silver_muted"],
        )
    ax.axvspan(*(np.datetime64(d) for d in holdout), color=COLORS["copper"], alpha=0.25)
    ax.set_yticks(range(len(splits)), [f"Fold {s['fold']}" for s in splits])
    ax.invert_yaxis()
    ax.legend(
        handles=[
            Patch(color=COLORS["blue"], label="training"),
            Patch(color=COLORS["silver_muted"], label="purge gap"),
            Patch(color=COLORS["amber"], label="validation"),
            Patch(color=COLORS["copper"], alpha=0.25, label="holdout"),
        ],
        frameon=False,
        fontsize=8,
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
    )


def panel_acf(
    frame: pl.DataFrame,
    *,
    entity_col: str,
    value_col: str,
    max_lags: int,
    min_obs: int = 30,
    period_col: str | None = None,
) -> pl.DataFrame:
    # 中文说明
    # 分别计算面板序列中各实体的自相关，再跨实体汇总。
    #
    # 如果把堆叠起来的面板当作单一序列计算自相关函数（ACF），
    # 每当一个实体的最后一条观测与下一个实体的首条观测相接时，
    # 计算就会混入横截面上的依赖关系。本函数分别计算每个实体的 ACF，
    # 返回各滞后阶数上的跨实体均值，以及各实体曲线在该阶数上的第 10 和第 90 百分位数，
    # 并提供两个参考量，供解读曲线时使用。
    #
    # 对单个实体采用的估计方法与
    # :func:`ml4t.diagnostic.evaluation.autocorrelation.compute_acf` 相同，
    # ``tests/test_feasibility_helpers.py`` 检验两者在无缺口序列上的结果是否一致。
    # 这里直接计算，是因为库中的估计器无法妥善处理缺口：
    # ``missing="drop"`` 会把缺口合拢，
    # ``missing="conservative"`` 虽保留缺口，却会按缺口造成的观测对损失比例
    # 缩减每个系数。在一个缺失 20% 时期的面板上，后一种处理方式
    # 把本为 0.60 的一阶自相关估成了 0.48。
    #
    # 参数
    # ----------
    # frame
    #     长格式面板，每个实体每期一行，数据频率已与要考察的
    #     自相关频率一致。
    # entity_col, value_col
    #     实体标识符，以及要与自身历史值计算相关性的序列。
    # max_lags
    #     返回的最高滞后阶数。观测数少于 ``max_lags + 1`` 的
    #     实体会被跳过。
    # min_obs
    #     一个实体要参与曲线计算所需的最少观测数。
    # period_col
    #     整数时期索引，按给定频率每期递增一步，在单个实体内唯一。
    #     只要实体可能缺少某一期，就应提供此索引。这样，每个实体的序列
    #     都会排在各自连续的时期网格上，计算自相关时保留原有缺口，
    #     因此曲线在滞后 *k* 阶处配对的是相隔 *k* 期的观测。
    #     缺少此索引时，各行被视为连续时期，跨过缺失时期的观测对
    #     就会被计入过短的滞后阶数。在 ``us_equities_panel`` 的开发窗口内，
    #     每一万对观测中有一对因此被归错阶数。在日内面板上，
    #     或当所考察的量仅在部分时期有定义时，这一比例要高得多。
    #
    # 返回值
    # -------
    # pl.DataFrame
    #     包含以下列：``lag``、``acf``、``acf_p10``、``acf_p90``、``band``、``pooled_se``、
    #     ``n_entities``、``obs_per_entity``、``n_dropped``。
    #
    #     ``band`` 为 ``1.96 / sqrt(T)``，其中 ``T`` 为各实体序列的平均长度。
    #     它是 *单个* 实体自相关曲线的白噪声参考界限，适用于日频面板，
    #     在日内面板上却没有参考价值：为了避免跨交易时段合并观测，
    #     每个实体只包含几十个观测值，画出的参考带比估计值的幅度还宽。
    #     ``pooled_se`` 是图中所绘统计量本身（即跨实体均值）的标准误，
    #     在日内面板上仍然适用。
    #     ``obs_per_entity`` 是计算参考带所用的实体序列平均长度。
    #
    #     ``n_entities`` **按滞后阶数分别统计**。观测稀疏的实体在滞后
    #     1 阶时可能有观测对，在滞后 12 阶时却没有。只要在某一阶有观测对，
    #     该实体就参与该阶的计算，不会从整条曲线中剔除。如果计数随阶数变化，
    #     就表明各阶均值所依据的实体集合不同，这一列能反映这种变化。
    #     ``n_dropped`` 统计在所有滞后阶数上都未参与计算的实体数。
    #     常数序列就属于这种情况，因为其自相关没有定义。
    """Within-entity autocorrelation of a panel series, pooled across entities.

    A single-series ACF over a stacked panel measures dependence across the
    cross-section wherever one entity's last observation meets the next entity's
    first. This computes the ACF separately per entity and returns the cross-entity
    mean at each lag, with the 10th and 90th percentiles of the per-entity curves
    and two references for reading it.

    The per-entity estimator is the one
    :func:`ml4t.diagnostic.evaluation.autocorrelation.compute_acf` uses, and
    ``tests/test_feasibility_helpers.py`` pins the two together on a series with no
    gaps. It is computed here rather than called because the library's estimator has
    no gap-aware form: its ``missing="drop"`` closes the gaps and its
    ``missing="conservative"`` keeps them but shrinks every coefficient by the share
    of pairs the gaps removed, which on a panel with 20% of periods missing reported
    0.48 for a first-order autocorrelation of 0.60.

    Parameters
    ----------
    frame
        Long panel with one row per entity and period, already at the cadence the
        autocorrelation should be read at.
    entity_col, value_col
        Entity identifier and the series to correlate with its own past.
    max_lags
        Highest lag returned. Entities with fewer than ``max_lags + 1``
        observations are skipped.
    min_obs
        Minimum observations an entity needs to contribute a curve.
    period_col
        Integer period index, one step per period of the cadence, unique within an
        entity. Supply it wherever an entity can be missing a period. Each entity's
        series is then laid out on its own dense period grid and correlated with the
        gaps in place, so a curve reported at lag *k* pairs observations *k* periods
        apart. Without it the rows are taken as consecutive, and a pair straddling a
        missing period is counted at too short a lag. On the ``us_equities_panel``
        development window that mislabels one pair in ten thousand; on an intraday
        panel, or a carrier defined on only some periods, it is far higher.

    Returns
    -------
    pl.DataFrame
        Columns ``lag``, ``acf``, ``acf_p10``, ``acf_p90``, ``band``, ``pooled_se``,
        ``n_entities``, ``obs_per_entity``, ``n_dropped``.

        ``band`` is ``1.96 / sqrt(T)`` for the mean entity length ``T``: the white
        noise reference for *one* entity's curve, which is the right reference for a
        daily panel and useless on an intraday one, where the entity that avoids
        pooling across session boundaries carries a few dozen observations and the
        band is drawn wider than the estimate. ``pooled_se`` is the standard error of
        the plotted quantity itself, the cross-entity mean, and stays usable there.
        ``obs_per_entity`` is the mean entity length the band is built from.

        ``n_entities`` is counted **per lag**. A sparse entity can have pairs at lag
        1 and none at lag 12, and it contributes wherever it has them rather than
        being dropped from the whole curve; where the count moves across lags, the
        mean at each lag is over a different set and the column says so.
        ``n_dropped`` counts the entities that contributed at no lag at all, which is
        what a constant series does - it has no autocorrelation to report.
    """
    curves: list[np.ndarray] = []
    lengths: list[int] = []
    dropped = 0
    for block in frame.partition_by(entity_col, maintain_order=True):
        series = _entity_series(block, value_col=value_col, period_col=period_col)
        observed = int(np.count_nonzero(~np.isnan(series)))
        if observed < max(min_obs, max_lags + 1):
            continue
        curve = _lag_exact_acf(series, max_lags)
        # 方差为零的实体在任何滞后阶数上都没有可报告的自相关值。若用简单平均汇总，
        # 该实体的 NaN 就会传播到每一阶，使整张图一片空白，却不引发任何异常。
        # 在 10,587 家公司中，就有一家公司造成了这种情况。
        if not np.any(np.isfinite(curve[1:])):
            dropped += 1
            continue
        curves.append(curve)
        lengths.append(observed)

    if not curves:
        raise ValueError(f"no {entity_col} carries {min_obs} observations of {value_col}")

    stacked = np.vstack(curves)
    finite = np.isfinite(stacked)
    obs_per_entity = float(np.mean(lengths))

    def per_lag(reduce) -> np.ndarray:
        out = np.full(max_lags + 1, np.nan)
        for lag in range(max_lags + 1):
            column = stacked[finite[:, lag], lag]
            if column.size:
                out[lag] = reduce(column)
        return out

    return pl.DataFrame(
        {
            "lag": np.arange(max_lags + 1),
            "acf": per_lag(np.mean),
            "acf_p10": per_lag(lambda c: np.percentile(c, 10)),
            "acf_p90": per_lag(lambda c: np.percentile(c, 90)),
            "band": np.full(max_lags + 1, 1.96 / np.sqrt(obs_per_entity)),
            "pooled_se": per_lag(
                lambda c: c.std(ddof=1) / np.sqrt(c.size) if c.size > 1 else np.nan
            ),
            "n_entities": finite.sum(axis=0),
            "obs_per_entity": np.full(max_lags + 1, obs_per_entity),
            "n_dropped": np.full(max_lags + 1, dropped),
        }
    )


def _lag_exact_acf(series: np.ndarray, max_lags: int) -> np.ndarray:
    # 中文说明
    # 计算单个序列的自相关，按观测所在的时期位置配对，而非按行配对。
    #
    # ``series`` 每期对应一个元素，实体在该期没有观测值时用 NaN 表示。
    # 在每个滞后阶数上，只对实际存在的观测对求和，再除以这些观测对的数量，
    # 因此缺口只会使涉及缺失值的观测对无法参与计算，其余观测对不受影响。
    # 用 ``(T - lag) / T`` 作衰减因子，再除以整个序列的方差，
    # 也是 ``statsmodels`` 的做法，因此对于无缺口的序列，本函数与
    # :func:`ml4t.diagnostic.evaluation.autocorrelation.compute_acf`
    # 给出的结果一致。
    #
    # 常数序列的自相关没有定义，返回值全部为 NaN。
    """Autocorrelation of one series, pairing observations by position, not by row.

    ``series`` is laid out one element per period, NaN where the entity has none.
    At each lag the sum runs over the pairs that exist and is divided by how many
    there are, so a gap costs the pairs it straddles and nothing else. The
    ``(T - lag) / T`` taper and the division by the whole-series variance are what
    ``statsmodels`` applies, which is what makes this equal
    :func:`ml4t.diagnostic.evaluation.autocorrelation.compute_acf` on a series with
    no gaps.

    Returns all-NaN for a constant series, which has no autocorrelation.
    """
    observed = ~np.isnan(series)
    n_observed = int(np.count_nonzero(observed))
    total = float(len(series))
    out = np.full(max_lags + 1, np.nan)
    if n_observed == 0 or total <= max_lags:
        return out

    centred = np.where(observed, series - series[observed].mean(), 0.0)
    variance = float(np.dot(centred, centred) / n_observed)
    if variance <= 0.0:
        return out

    out[0] = 1.0
    for lag in range(1, max_lags + 1):
        pairs = observed[:-lag] & observed[lag:]
        n_pairs = int(np.count_nonzero(pairs))
        if n_pairs == 0:
            continue
        cross = float(np.dot(centred[:-lag], centred[lag:]))
        out[lag] = (cross / n_pairs) * ((total - lag) / total) / variance
    return out


def _entity_series(
    block: pl.DataFrame,
    *,
    value_col: str,
    period_col: str | None,
) -> np.ndarray:
    # 中文说明
    # 返回单个实体的观测值，有时期索引时按该实体自身的连续时期网格排列。
    #
    # 未提供 ``period_col`` 时，各行被视为连续时期，空值会被删除，
    # 从而合拢缺口。提供该索引时，缺失时期的空位会保留。
    """One entity's values, on its own dense period grid when it has one.

    Without ``period_col`` the rows are taken as consecutive and nulls are dropped,
    which closes the gaps. With it, a missing period stays a hole.
    """
    if period_col is None:
        return block[value_col].drop_nulls().to_numpy().astype(float)

    periods = block[period_col].to_numpy().astype(np.int64)
    values = block[value_col].cast(pl.Float64).to_numpy()
    order = np.argsort(periods, kind="mergesort")
    periods, values = periods[order], values[order]

    grid = np.full(int(periods[-1] - periods[0]) + 1, np.nan)
    grid[periods - periods[0]] = values
    # 将序列裁至首末观测值之间：首尾缺口不参与任何配对，
    # 保留它们只会拉长 T，使每个系数都受到不必要的衰减。
    observed = np.flatnonzero(~np.isnan(grid))
    if observed.size == 0:
        return np.empty(0)
    return grid[observed[0] : observed[-1] + 1]


def cross_sectional_persistence(
    frame: pl.DataFrame,
    *,
    time_col: str,
    entity_col: str,
    value_col: str,
    max_lags: int,
    min_entities: int = 20,
) -> pl.DataFrame:
    # 中文说明
    # 衡量经过给定期数后，各实体之间的相对排序保留了多少。
    #
    # 本函数与 :func:`panel_acf` 配套，适用于在实体间轮动、
    # 而非按单个实体的序列交易的策略。``panel_acf`` 考察实体能否维持自身的水平，
    # 为此需要连续的序列，因此一个实体若停止报价一周，就完全无法参与计算。
    # 当成分实体发生更替时，统计量便只涵盖那些与进出成分名单的实体
    # 最不相似的实体。本函数在每一期内按 ``value_col`` 排名，
    # 再对两期都出现的实体，计算本期排名与 ``lag`` 期后排名的相关性。
    # 这正是策略为调仓付出成本时所关心的量，
    # 没有任何实体会被完全排除在计算之外。
    #
    # 参数
    # ----------
    # frame
    #     长格式面板，每个实体每期一行，数据频率与重新排名的频率一致。
    #     对于定期重新排名的策略，各期对应其决策日期。
    # time_col, entity_col, value_col
    #     时期、实体标识符，以及用作排序依据的量。
    # max_lags
    #     返回的最高滞后阶数，以 ``time_col`` 的时期为单位。
    # min_entities
    #     两个时期要参与计算，至少需要共有的实体数。
    #
    # 返回值
    # -------
    # pl.DataFrame
    #     包含以下列：``lag``、``rho``、``rho_p10``、``rho_p90``、``band``、``n_pairs``。
    #     ``band`` 是相关性参考界限：当共有实体数等于其中位数时，
    #     两个互不相关的排序所得的相关系数每二十次会有一次超出这一界限。
    """How much of an ordering across entities survives a given number of periods.

    The companion to :func:`panel_acf`, for a strategy that trades a rotation rather
    than a per-entity series. ``panel_acf`` asks whether an entity holds its own
    level and needs an uninterrupted series to do it, so an entity that stops
    quoting for a week cannot contribute at all; where membership turns over, that
    restricts the statistic to the entities least like the ones the turnover is
    about. This ranks ``value_col`` inside each period and correlates the ranking
    with the ranking ``lag`` periods later over the entities present in both, which
    is the quantity a rebalance pays for and which no entity is excluded from.

    Parameters
    ----------
    frame
        Long panel, one row per entity and period, at the cadence the ordering is
        rebuilt on - decision dates for a strategy that re-ranks on a schedule.
    time_col, entity_col, value_col
        Period, entity identifier, and the quantity the ordering is built from.
    max_lags
        Highest lag returned, counted in periods of ``time_col``.
    min_entities
        Fewest entities a pair of periods needs in common to contribute.

    Returns
    -------
    pl.DataFrame
        Columns ``lag``, ``rho``, ``rho_p10``, ``rho_p90``, ``band``, ``n_pairs``.
        ``band`` is the correlation a pair of unrelated orderings of the median
        overlap would exceed one time in twenty.
    """
    periods = frame[time_col].unique().sort().to_list()
    ranks = {
        period: dict(
            zip(
                block[entity_col].to_list(),
                block[value_col].rank().to_list(),
                strict=True,
            )
        )
        for period, block in zip(
            periods,
            frame.sort(time_col).partition_by(time_col, maintain_order=True),
            strict=True,
        )
    }

    rows, overlaps = [], []
    for lag in range(1, max_lags + 1):
        correlations = []
        for start, end in zip(periods, periods[lag:], strict=False):
            first, second = ranks[start], ranks[end]
            shared = first.keys() & second.keys()
            if len(shared) < min_entities:
                continue
            order = sorted(shared)
            left = np.array([first[e] for e in order])
            right = np.array([second[e] for e in order])
            # 在共有实体中重新排名：一个实体在某期全部实体中的名次，
            # 与它在两期共有实体中的名次并不等同。
            left = np.argsort(np.argsort(left))
            right = np.argsort(np.argsort(right))
            correlations.append(float(np.corrcoef(left, right)[0, 1]))
            overlaps.append(len(shared))
        if not correlations:
            continue
        curve = np.array(correlations)
        rows.append(
            {
                "lag": lag,
                "rho": float(curve.mean()),
                "rho_p10": float(np.percentile(curve, 10)),
                "rho_p90": float(np.percentile(curve, 90)),
                "n_pairs": len(curve),
            }
        )

    if not rows:
        raise ValueError(f"no pair of {time_col} values shares {min_entities} {entity_col} values")

    return pl.DataFrame(rows).with_columns(
        pl.lit(1.96 / np.sqrt(float(np.median(overlaps)))).alias("band")
    )


def exceedance_curve(values: np.ndarray, n_points: int = 400) -> tuple[np.ndarray, np.ndarray]:
    # 中文说明
    # 返回各幅度值，以及 ``values`` 中超过每个幅度值的比例。
    #
    # 这是 ``|return|`` 的生存函数，抽取其中的 ``n_points`` 个分位点，
    # 使数百万行的面板也能绘成一条曲线，而不会密集成一片栅格。
    # 对照成本线，即可读出变动幅度足以覆盖往返交易成本的比例。
    #
    # 返回值
    # -------
    # 由 ndarray 组成的元组
    #     按升序排列的幅度值，以及样本中大于或等于各幅度值的比例。
    """Magnitudes and the fraction of ``values`` that exceeds each of them.

    The survival function of ``|return|``, thinned to ``n_points`` quantiles so a
    multi-million-row panel draws as a curve rather than a raster. Read against a
    cost line it gives the fraction of moves that clears the round trip.

    Returns
    -------
    tuple of ndarray
        Magnitudes, ascending, and the fraction of the sample at or above each.
    """
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        raise ValueError("no finite values to build an exceedance curve from")
    finite.sort()
    if finite.size > n_points:
        take = np.unique(np.linspace(0, finite.size - 1, n_points).astype(int))
        magnitudes = finite[take]
        fraction = 1.0 - take / finite.size
    else:
        magnitudes = finite
        fraction = 1.0 - np.arange(finite.size) / finite.size
    return magnitudes, fraction
