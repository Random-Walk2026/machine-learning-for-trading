# 中文说明
# ``03_financial_features`` 阶段共用的特征构造、审计和绘图工具。
#
# 本阶段将特征矩阵写入 ``features/financial.parquet``，供后续各阶段读取。
# 九个案例研究共用以下三项内容，因此将它们集中在这里，
# 无需在九个笔记本中分别维护：
#
# * **特征规格登记表**：每个特征族占一行，记录笔记本声明的回看期
#   和信息滞后期。时序图据此绘制，
#   预热审计也以此为依据执行断言检查；
# * 过去在笔记本之间反复复制的**特征构造原语**：
#   横截面百分位、回看窗口内的动量 / 波动率 / 风险调整收益计算模块，
#   以及采用统一分母下限的滚动 z 分数；
# * 本阶段向读者展示的**六幅图**。
#
# 这里的每个滚动原语都使用以当前计算行结束的回看窗口，
# 每个横截面统计量都只使用同一决策时点的数据。
# 本模块不跨日期拟合任何参数。
"""Shared construction, auditing and figures for the ``03_financial_features`` stage.

The stage writes ``features/financial.parquet``, the matrix every later stage reads.
Three things are shared across the nine case studies and live here rather than in
nine notebooks:

* the **feature-specification register** - one row per family, carrying the lookback
  and the information lag the notebook claims, which the timing figure draws and the
  warmup audit asserts against;
* the **construction primitives** that were copied between notebooks - the
  cross-sectional percentile, the trailing momentum / volatility / risk-adjusted
  block, and the rolling z-score with one denominator guard;
* the **six figures** the stage shows the reader.

Every rolling primitive here reads a trailing window that ends at the row it is
computed for, and every cross-sectional statistic is taken within one decision
timestamp. Nothing in this module fits a parameter across dates.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fnmatch import fnmatch

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.figure import Figure
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage, set_link_color_palette
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr

from utils.style import COLOR_CYCLER, COLORS, FIGSIZE, add_message_title, show_with_alt

__all__ = [
    "FeatureFamily",
    "QuantileProfile",
    "assert_values_agree",
    "assign_families",
    "cross_sectional_percentile",
    "drawdown_block",
    "families_from_config",
    "family_coverage",
    "has_value",
    "plot_coverage_through_time",
    "plot_cross_sectional_dispersion",
    "plot_feature_distributions",
    "plot_persistence",
    "plot_redundancy_clusters",
    "momentum_volatility_block",
    "plot_timing_contract",
    "quantile_profile",
    "register_frame",
    "relative_volume_block",
    "rolling_zscore",
    "trailing_return",
    "trailing_sharpe",
    "trailing_volatility",
    "warmup_audit",
]

# 本阶段的所有比率都采用同一分母下限。此前九个笔记本采用了五种不同的分母保护方式，
# 导致原本相同的特征无法比较。
EPS = 1e-8


# ---------------------------------------------------------------------------
# 特征规格登记表
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FeatureFamily:
    # 中文说明
    # 特征规格登记表中的一行。
    #
    # ``lookback`` 表示从决策时点往前数，该特征族最长的窗口跨越多少根 K 线，
    # 也是预热审计对各列要求的最少 K 线数。
    # ``lookback`` 和 ``lag`` 都以案例研究自身数据频率下的 K 线为单位，
    # 因此，时序图和预热审计读取的数值
    # 与特征构造代码使用的数值一致。
    #
    # ``role`` 区分*信号*和*状态*变量。根据策略假设，信号用于给资产排序，
    # 状态变量则描述解读信号时所处的环境。
    # 这一区分决定了后续阶段如何使用特征。笔记本必须记录这一判断，
    # 因为任何断言都无法反推出它。
    """One row of the feature-specification register.

    ``lookback`` is the number of bars the family's longest window spans, counted back
    from the decision timestamp, and it is the floor the warmup audit holds each column
    to. ``lookback`` and ``lag`` are counted in bars of the case study's own frequency,
    so that the timing figure and the warmup audit read the same numbers the
    construction code used.

    ``role`` separates a *signal* - something the thesis says ranks assets against
    each other - from a *state* variable, which describes the environment a signal
    is read in. The distinction decides how a feature is used downstream, and it is
    a judgement the notebook has to record because no assertion can recover it.
    """

    name: str
    pattern: str
    role: str
    hypothesis: str
    inputs: str
    lookback: int
    lag: int
    frame: str
    representation: str
    failure_mode: str

    def matches(self, column: str) -> bool:
        # 中文说明
        # 当 *column* 匹配该特征族以 ``|`` 分隔的任一模式时，返回 True。
        """True when *column* matches any of the family's ``|``-separated patterns."""
        return any(fnmatch(column, p) for p in self.pattern.split("|"))


def assign_families(
    columns: Iterable[str],
    families: Sequence[FeatureFamily],
    *,
    strict: bool = True,
) -> dict[str, str]:
    # 中文说明
    # 将每一列映射到登记表中第一个模式与之匹配的特征族。
    #
    # 启用 ``strict`` 时，如果某列不匹配任何特征族，就抛出异常：
    # 写入矩阵的特征如果没有对应的登记行，就没有人声明过它的时序约定。
    """Map each column to the first register family whose pattern matches it.

    With ``strict`` set, a column no family claims raises: a feature written to the
    matrix without a register row is a feature whose timing contract nobody stated.
    """
    assignment: dict[str, str] = {}
    unclaimed: list[str] = []
    for column in columns:
        for family in families:
            if family.matches(column):
                assignment[column] = family.name
                break
        else:
            unclaimed.append(column)
    if unclaimed and strict:
        raise AssertionError(
            f"{len(unclaimed)} columns have no register row: {sorted(unclaimed)[:12]}"
        )
    return assignment


def register_frame(
    families: Sequence[FeatureFamily],
    columns: Sequence[str] | None = None,
) -> pl.DataFrame:
    # 中文说明
    # 以表格形式展示登记信息，并列出每个特征族的实际列数。
    """Render the register as a table, with the realized column count per family."""
    counts: dict[str, int] = dict.fromkeys((f.name for f in families), 0)
    if columns is not None:
        for _, name in assign_families(columns, families).items():
            counts[name] += 1
    return pl.DataFrame(
        [
            {
                "family": f.name,
                "columns": counts[f.name],
                "role": f.role,
                "driver hypothesis": f.hypothesis,
                "inputs": f.inputs,
                "lookback (bars)": f.lookback,
                "lag (bars)": f.lag,
                "frame": f.frame,
                "representation": f.representation,
                "failure mode": f.failure_mode,
            }
            for f in families
        ]
    )


def families_from_config(setup: Mapping) -> list[FeatureFamily]:
    # 中文说明
    # 从 ``config/setup.yaml::features.families`` 读取登记表。
    #
    # 与标签名称和留出集边界一样，登记表也应放在配置中，而非笔记本中。
    # 原因在于，它明确规定了案例研究的特征集*究竟包含什么*。
    # 如果这项定义只存在于笔记本中，测试、后续阶段以及任何想了解变更的人
    # 都无法从配置中读取它。
    """Read the register out of ``config/setup.yaml::features.families``.

    The register belongs in the configuration rather than in the notebook, for the
    same reason the label name and the holdout boundary do: it is the statement of
    what a case study's feature set *is*, and a statement only the notebook holds
    cannot be read by a test, by a later stage, or by anyone asking what changed.
    """
    return [FeatureFamily(**row) for row in setup["features"]["families"]]


# ---------------------------------------------------------------------------
# 特征构造原语
# ---------------------------------------------------------------------------


def momentum_volatility_block(
    df: pl.DataFrame,
    *,
    entity: str | Sequence[str],
    price: str = "close",
    log_return: str = "log_return",
    return_windows: Sequence[int],
    volatility_windows: Sequence[int],
    periods_per_year: float = 252.0,
    return_prefix: str = "ret",
    time: str = "timestamp",
) -> pl.DataFrame:
    # 中文说明
    # 按实体计算回看窗口内的收益率、波动率和风险调整收益率。
    #
    # 三个案例研究计算这组特征的代码逐字相同，第四个也几乎相同，但这些案例一共采用了五种不同的分母保护规则。所有窗口都向后回看，所有统计量都在单个实体内计算，因此移位取到的是“该实体的上一根 K 线”，绝不会是“文件中的上一行”。
    #
    # 这里只生成各案例研究中列名已经一致的三个特征族。在此基础上构造的派生列包括跳过最近一段时间的动量、加速度和波动率比率，各案例研究对它们的命名不同。更改已写入的列名会改变所有后续阶段使用的数据模式。
    """Trailing returns, volatility and risk-adjusted returns, over one entity.

    Three case studies computed this block character for character and a fourth
    almost did, with five different denominator guards between them. Every window
    is trailing and every statistic is taken within one entity, so a shift means
    "the previous bar for this entity" and never "the previous row in the file".

    Only the three families whose column names already agree across the case studies
    are produced here. The derived columns built on top of them - skip-recent
    momentum, acceleration, volatility ratios - are named differently in each case
    study, and renaming a written column is a schema change for every later stage.
    """
    keys = [entity] if isinstance(entity, str) else list(entity)
    df = df.sort([*keys, time])
    if log_return not in df.columns:
        df = df.with_columns(pl.col(price).log().diff().over(keys).alias(log_return))
    return df.with_columns(
        [trailing_return(price, w, keys).alias(f"{return_prefix}_{w}d") for w in return_windows]
        + [
            trailing_volatility(log_return, w, keys, periods_per_year=periods_per_year).alias(
                f"vol_{w}d"
            )
            for w in volatility_windows
        ]
        + [
            trailing_sharpe(log_return, w, keys, periods_per_year=periods_per_year).alias(
                f"sharpe_{w}d"
            )
            for w in return_windows
        ]
    )


def drawdown_block(
    df: pl.DataFrame,
    *,
    entity: str | Sequence[str],
    price: str = "close",
    windows: Sequence[int],
) -> pl.DataFrame:
    # 中文说明
    # 分别计算当前价格较各回看窗口峰值的跌幅。
    #
    # 这里计算的是*当前*回撤，即当前价格相对窗口内最高收盘价的跌幅，
    # 而非窗口内从峰值到谷底的最大跌幅。
    # 两者是不同的统计量，此前各案例研究却使用了相同的列名；
    # 这里将它们分别命名。
    """Distance below the trailing peak, per window.

    This is the *current* drawdown - where price sits now relative to the highest
    close of the window - and not the worst peak-to-trough decline inside it. The
    two are different statistics and shipped under one column name across the case
    studies; they are named apart here.
    """
    keys = [entity] if isinstance(entity, str) else list(entity)
    peak = {w: pl.col(price).rolling_max(w).over(keys) for w in windows}
    return df.with_columns(
        ((pl.col(price) - peak[w]) / peak[w].clip(lower_bound=EPS)).alias(f"max_dd_{w}d")
        for w in windows
    )


def relative_volume_block(
    df: pl.DataFrame,
    *,
    entity: str | Sequence[str],
    volume: str = "volume",
    windows: Sequence[int],
    clip_quantiles: tuple[float, float] = (0.01, 0.99),
    time: str = "timestamp",
) -> pl.DataFrame:
    # 中文说明
    # 计算成交量与其自身回看均值之比，并在每个决策日期内对该比值做缩尾处理。
    #
    # 指数调仓会使某个实体的成交量比自身均值高出若干个数量级。按**同一日期内**计算的百分位数限制极端比值，可以避免它拉大模型看到的数值范围，整个过程只读取当日的横截面来确定界限。若用整列数据拟合缩尾界限，就会用到其他日期的成交量。
    """Volume against its own trailing mean, clipped within the decision date.

    An index rebalance puts one entity's volume orders of magnitude above its own
    average. Clipping at percentiles taken **within the date** removes that from the
    scale a model sees while reading no other date's volume - which a clip fitted
    over the whole column would.
    """
    return clip_within_date(
        trailing_volume_ratio(df, entity=entity, volume=volume, windows=windows),
        columns=[f"vol_ratio_{w}d" for w in windows],
        quantiles=clip_quantiles,
        time=time,
    )


def trailing_volume_ratio(
    df: pl.DataFrame,
    *,
    entity: str | Sequence[str],
    volume: str = "volume",
    windows: Sequence[int],
) -> pl.DataFrame:
    # 中文说明
    # 按实体计算成交量与其自身回看均值之比，保留比值的原始幅度。
    #
    # 这一步与缩尾处理分开，因为两者需要的数据行不同。回看均值取自实体的完整交易历史，必须读取它有交易的每一根 K 线，包括后续资格筛选会剔除的 K 线。如果先筛选再计算，刚取得资格的实体在第一年就会用短短几天的数据计算均值。对中途失去资格、后来重新入选的实体，这样做还会把空档前后的数据放在一起求均值。
    """Volume over its own trailing mean, per entity, unclipped.

    Separate from the clip because the two need different row sets. The trailing
    mean is a property of the entity's whole history and has to read every bar it
    traded, including bars a downstream eligibility gate will drop; taking it after
    the gate makes a newly eligible entity's first year read a mean of a few days,
    and lets an entity that re-enters after a gap average across the gap.
    """
    keys = [entity] if isinstance(entity, str) else list(entity)
    return df.with_columns(
        (pl.col(volume) / pl.col(volume).rolling_mean(w).over(keys).clip(lower_bound=EPS)).alias(
            f"vol_ratio_{w}d"
        )
        for w in windows
    )


def clip_within_date(
    df: pl.DataFrame,
    *,
    columns: Sequence[str],
    quantiles: tuple[float, float] = (0.01, 0.99),
    time: str = "timestamp",
) -> pl.DataFrame:
    # 中文说明
    # 按每个决策日期内计算的分位数对 *columns* 做缩尾处理。
    #
    # 上下限由单个横截面决定，因此不读取其他日期的数据。
    # 与所有在同一日期内计算的统计量一样，上下限必须仅根据当日实际可交易的行计算。
    """Winsorize *columns* at quantiles taken within each decision date.

    The bounds are a property of one cross-section, so they read no other date -
    and, like any within-date statistic, they must be taken over the rows that are
    actually tradable on that date.
    """
    lo, hi = quantiles
    return df.with_columns(
        pl.col(c)
        .clip(pl.col(c).quantile(lo).over(time), pl.col(c).quantile(hi).over(time))
        .alias(c)
        for c in columns
    )


def contiguous_run(step: str, over: str | Sequence[str], *, size=1) -> pl.Expr:
    # 中文说明
    # 按 *step* 排序，给每个实体的各段连续记录编号。
    #
    # *step* 是交易时段序号或时间戳，*size* 是相邻两次观测在这一坐标上的间距：
    # 以交易时段编号时为 ``1``，以 K 线时间计时则为 ``timedelta``。
    # 如果同一实体的上一行与当前行不恰好相隔一步，当前行就开启一个新段。
    # 随后按 ``[*over, "run"]`` 分组移位或构造滚动窗口时，
    # 计数单位就是步数，而非行数。遇到停牌、数据供应商服务中断或交易所重新分配证券代码时，
    # 操作不会返回跨越缺口的数值，而是返回空值，
    # 并在缺口之后重新预热。
    """Number each unbroken stretch of an entity's rows, in *step* order.

    *step* is a session counter or a timestamp, and *size* the distance between two
    consecutive observations on it: ``1`` for a session number, a ``timedelta`` for a
    bar clock. A row whose predecessor in the same entity is not exactly one step back
    starts a new run. A shift or a rolling window taken over ``[*over, "run"]`` then
    counts steps rather than rows: across a halt, a vendor outage or a ticker the
    exchange reassigned it returns nothing instead of a value spanning the gap, and it
    warms up again after it.
    """
    partition = [over] if isinstance(over, str) else list(over)
    broken = (pl.col(step).diff().over(partition, order_by=step) != size).fill_null(False)
    return broken.cum_sum().over(partition, order_by=step).cast(pl.UInt32).alias("run")


def cross_sectional_percentile(column: str, over: str | Sequence[str]) -> pl.Expr:
    # 中文说明
    # *column* 在每个决策时点的百分位位置，取值范围为 (0, 100)。
    #
    # 分母中的 ``+ 1`` 使排名最高的资产也不会落在上界，
    # 因此映射得到的是百分位，而非排名除以最大排名。
    # 分组键是决策时间戳。如果案例研究中同一实体在同一日期有多个金融工具，
    # 则将时间戳和区分工具的第二个键组合起来分组。
    """Percentile position of *column* within each decision timestamp, in (0, 100).

    The ``+ 1`` in the denominator is what keeps the top asset off the boundary, so
    the mapping is a percentile rather than a rank divided by its own maximum. The
    partition is the decision timestamp - and, where a case study carries several
    instruments per entity-date, the timestamp together with that second key.
    """
    partition = [over] if isinstance(over, str) else list(over)
    return (
        pl.col(column).rank(method="min").over(partition)
        / (pl.col(column).count().over(partition) + 1)
        * 100
    ).alias(f"{column}_pct")


def rolling_zscore(column: str, window: int, over: str | Sequence[str]) -> pl.Expr:
    # 中文说明
    # 在单个实体内，根据 *column* 自身的回看窗口 *window* 对其进行标准化。
    #
    # 这是一个回看统计量：每一行的均值和标准差都根据截至该行的历史数据计算，
    # 因此无需使用整个样本估计任何参数，
    # 也没有需要隔离的样本边界。
    """Standardize *column* against its own trailing *window*, within one entity.

    This is a trailing statistic: the mean and standard deviation at each row are
    computed from that row's own history, so nothing is estimated across the sample
    and there is no boundary to seal.
    """
    partition = [over] if isinstance(over, str) else list(over)
    mean = pl.col(column).rolling_mean(window).over(partition)
    std = pl.col(column).rolling_std(window).over(partition)
    return ((pl.col(column) - mean) / std.clip(lower_bound=EPS)).alias(f"{column}_z{window}")


def trailing_return(price: str, window: int, over: str | Sequence[str]) -> pl.Expr:
    # 中文说明
    # 单个实体过去 *window* 根 K 线期间的简单收益率。
    """Simple return over the trailing *window* bars, within one entity."""
    partition = [over] if isinstance(over, str) else list(over)
    past = pl.col(price).shift(window).over(partition)
    return (pl.col(price) / past.clip(lower_bound=EPS) - 1).alias(f"ret_{window}")


def trailing_volatility(
    log_return: str,
    window: int,
    over: str | Sequence[str],
    *,
    periods_per_year: float = 252.0,
) -> pl.Expr:
    # 中文说明
    # 过去 *window* 根 K 线的收盘到收盘收益率的年化波动率。
    """Annualized close-to-close volatility over the trailing *window* bars."""
    partition = [over] if isinstance(over, str) else list(over)
    return (
        pl.col(log_return).rolling_std(window).over(partition) * np.sqrt(periods_per_year)
    ).alias(f"vol_{window}")


def trailing_sharpe(
    log_return: str,
    window: int,
    over: str | Sequence[str],
    *,
    periods_per_year: float = 252.0,
) -> pl.Expr:
    # 中文说明
    # 年化回看夏普比率：用平均对数收益率除以对数收益率的标准差，再做年化。
    #
    # 分子和分母都按单期计算，年化时采用常规的时间平方根因子，
    # 因此结果符合夏普比率的惯用尺度，
    # 同一特征族的不同窗口也可以相互比较。
    #
    # 此前有四个案例研究用滚动**总和**除以单期标准差，
    # 再乘以 ``sqrt(periods_per_year / window)``。
    # 这样得到的均值与标准差之比被放大了 ``sqrt(window)`` 倍，
    # 一年期窗口下约为 16 倍，这就是此前给出的一年期数值会超过 50 的原因。
    """Annualized trailing Sharpe ratio: mean log return over its own dispersion.

    Both terms are per period and the annualization is the usual root-time factor,
    so the result is on the scale a Sharpe ratio is read on and horizons of one
    family are comparable.

    Four case studies previously divided the rolling **sum** by the per-period
    standard deviation and scaled by ``sqrt(periods_per_year / window)``. That is
    a mean/std ratio inflated by ``sqrt(window)`` - a factor of about 16 at a
    one-year window - which is why the shipped one-year values ranged past 50.
    """
    partition = [over] if isinstance(over, str) else list(over)
    mean = pl.col(log_return).rolling_mean(window).over(partition)
    std = pl.col(log_return).rolling_std(window).over(partition)
    return (mean / std.clip(lower_bound=EPS) * np.sqrt(periods_per_year)).alias(f"sharpe_{window}")


# ---------------------------------------------------------------------------
# 预热审计
# ---------------------------------------------------------------------------


def has_value(dtype: pl.DataType, column: str) -> pl.Expr:
    # 中文说明
    # 列中含有数值的位置返回 True，即该位置既不是 null，也不是 NaN。
    #
    # Polars 将 NaN 视为一个值，因此 ``is_not_null()`` 对它返回 True。
    # 各特征函数在起始预热段使用的缺失值并不一致：
    # Polars 自带的 ``rolling_mean`` 返回 null，``ml4t.engineer.features.momentum``
    # 则返回 NaN。把 NaN 算作有值会导致两类错误：对任何用 NaN 表示预热的列，``warmup_audit``
    # 都会把第一根 K 线视为已有值，从而对预热正确的列误触发前视偏差断言。
    # fx_pairs 中的 ``rsi_14d`` 就遇到过这种情况。
    # 此外，``family_coverage`` 会把整段没有数值的数据画成完全覆盖，
    # 而且不会报错。
    #
    # 笔记本不应为了让辅助函数计数而先统一数据框的缺失值表示，
    # 因此两个辅助函数都采用此判断，无需事先调用 ``fill_nan(None)``。
    """True where the column holds a number: neither null nor NaN.

    Polars counts NaN as a value, so ``is_not_null()`` is True for it, and the
    feature calls do not agree on which one a warm-up head is written with -
    polars' own ``rolling_mean`` emits null, ``ml4t.engineer.features.momentum``
    emits NaN. Reading a NaN as covered breaks both directions: ``warmup_audit``
    takes the first bar as populated for any NaN-warmup column and raises the
    look-ahead assertion on a column that is correctly warmed up, which is what
    ``rsi_14d`` did in fx_pairs, and ``family_coverage`` draws a stretch holding
    no values as fully covered, which is silent.

    A notebook should not have to normalize its frame before a helper can count
    it, so both helpers apply this rather than expecting a ``fill_nan(None)``.
    """
    populated = pl.col(column).is_not_null()
    if dtype.is_float():
        populated = populated & pl.col(column).is_not_nan()
    return populated


def warmup_audit(
    df: pl.DataFrame,
    expected: Mapping[str, int],
    *,
    entity: str | Sequence[str],
    time: str = "timestamp",
) -> pl.DataFrame:
    # 中文说明
    # 断言每一列开头的空值与其声明的回看期相符。
    #
    # 对于 *expected* 中的每一列，在各实体内从头计数，找出该列最早在第几根 K 线上有值，
    # 并与声明的预热 K 线数比较。
    # 如果某列有值的时间**早于**其回看期允许的时间，
    # 说明它读取了当时不可见的行，因此检查会抛出异常，而不只是报告结果。
    #
    # 这里不把 NaN 算作有效值，见 :func:`has_value`。
    #
    # 返回逐列统计结果，供笔记本展示。
    """Assert that every column's leading nulls match its declared lookback.

    For each column in *expected*, the first bar at which it can hold a value is
    counted within each entity and compared with the declared number of warmup
    bars. A column that is populated **earlier** than its lookback allows is
    reading rows it cannot see, so the check raises rather than reporting.

    A NaN is not a value here: see :func:`has_value`.

    Returns the per-column census so the notebook can show it.
    """
    keys = [entity] if isinstance(entity, str) else list(entity)
    ranked = df.sort([*keys, time]).with_columns(pl.col(time).cum_count().over(keys).alias("_bar"))
    schema = ranked.schema
    rows = []
    for column, bars in expected.items():
        observed = ranked.filter(has_value(schema[column], column))["_bar"].min()
        observed = None if observed is None else int(observed)
        rows.append(
            {
                "column": column,
                "declared warmup (bars)": int(bars),
                "first populated bar": observed,
                "populated": observed is not None,
            }
        )
    census = pl.DataFrame(rows)
    early = census.filter(
        pl.col("populated") & (pl.col("first populated bar") < pl.col("declared warmup (bars)"))
    )
    if early.height:
        raise AssertionError(
            "columns populated from fewer bars than their window spans, so the window "
            f"produced a value it cannot have: {early['column'].to_list()}"
        )
    empty = census.filter(~pl.col("populated"))
    if empty.height:
        raise AssertionError(f"columns are null everywhere: {empty['column'].to_list()}")
    return census


def assert_values_agree(
    full: pl.DataFrame,
    withheld: pl.DataFrame,
    *,
    columns: Sequence[str],
    keys: Sequence[str],
) -> pl.DataFrame:
    # 中文说明
    # 断言两次构造在相同的行上得到相同的特征值。
    #
    # *full* 是用全部数据构建、随后仅保留边界之前各行的面板；
    # *withheld* 是仅用这些行构建的面板。回看统计量只读取截至当前行的历史，
    # 同一日期内的统计量只读取当前时点的数据，
    # 因此去掉后续行不会改变这两类统计量。
    # 用整列拟合的参数则不同：截短列会改变参数，
    # 从而改变应用了该参数的每一行的结果。
    #
    # 这项检查一次就能测试整个构造过程，无需依赖任何人记得标记哪些变换执行了拟合。
    # 返回逐列比较结果。
    """Assert two builds of the same rows produced the same feature values.

    *full* is the panel built from everything and then cut back to the rows before
    the boundary; *withheld* is the panel built from those rows alone. A trailing
    statistic reads only its own row's history and a within-date statistic reads only
    its own timestamp, so both are unchanged by the later rows being absent. A
    parameter fitted over a whole column is not: truncating the column moves the
    parameter, and with it every row it was applied to.

    This tests the whole construction at once and does not depend on anyone having
    remembered to flag the transform that fits. Returns the per-column comparison.
    """
    order = list(keys)
    a_frame, b_frame = full.sort(order), withheld.sort(order)
    if a_frame.height != b_frame.height:
        raise AssertionError(
            f"withholding later rows changed the row count ({a_frame.height} -> "
            f"{b_frame.height}), so the row set itself depends on rows after the boundary"
        )
    rows = []
    for column in columns:
        a = a_frame[column].cast(pl.Float64).to_numpy()
        b = b_frame[column].cast(pl.Float64).to_numpy()
        missing_a, missing_b = np.isnan(a), np.isnan(b)
        # 一边有值、另一边为空，是这类错误最明显的表现，
        # 而跳过 NaN 求最大值恰好会掩盖它。
        both = missing_a & missing_b
        gap = np.where(both, 0.0, np.abs(a - b))
        gap = np.where(missing_a ^ missing_b, np.inf, gap)
        rows.append(
            {
                "column": column,
                "rows compared": int(a.size),
                "null only on one side": int((missing_a ^ missing_b).sum()),
                "max abs difference": float(gap.max()) if gap.size else 0.0,
            }
        )
    census = pl.DataFrame(rows)
    moved = census.filter(
        (pl.col("max abs difference") > 1e-12) | (pl.col("null only on one side") > 0)
    )
    if moved.height:
        raise AssertionError(
            "these features move when later rows are withheld, so their transform was "
            f"fitted across the sample: {moved['column'].to_list()}"
        )
    return census


def family_coverage(
    df: pl.DataFrame,
    assignment: Mapping[str, str],
    *,
    time: str = "timestamp",
    every: str | None = None,
) -> pl.DataFrame:
    # 中文说明
    # 在每个决策时点，统计各特征族中有值的列所占的比例。
    #
    # 这里不把 NaN 算作有效值，见 :func:`has_value`。如果把 NaN 计入覆盖范围，
    # 起始预热段或库函数用 NaN 填充的任何一段数据，
    # 都会被画成表示高覆盖率的线。
    #
    # 当面板中的决策时点多到图表无法逐一区分时，
    # *every* 用于对时间轴分桶（如 ``"1mo"``）。
    """Share of a family's columns holding a value, per decision timestamp.

    A NaN is not a value here: see :func:`has_value`. Counting one as covered
    draws a warm-up head, or any stretch a library call filled with NaN, as a
    dense line.

    *every* buckets the time axis (``"1mo"``) where the panel has more decision
    timestamps than a chart can resolve.
    """
    frame = df
    if every is not None:
        frame = frame.with_columns(pl.col(time).dt.truncate(every).alias(time))
    schema = frame.schema
    families: dict[str, list[str]] = {}
    for column, family in assignment.items():
        families.setdefault(family, []).append(column)
    aggs = [
        pl.mean_horizontal([has_value(schema[c], c) for c in cols]).mean().alias(family)
        for family, cols in families.items()
    ]
    return frame.group_by(time).agg(aggs).sort(time)


@dataclass(frozen=True)
class QuantileProfile:
    # 中文说明
    # 逐个决策时点统计按特征划分的各分位组的收益。
    """What each quantile of a feature earned, one decision time at a time."""

    means: list[float]
    medians: list[float]
    monotonicity: float
    spread: float
    periods_used: int
    periods_available: int


def quantile_profile(
    frame: pl.DataFrame,
    feature: str,
    label: str,
    *,
    date_col: str,
    n_quantiles: int = 5,
    min_cross_section: int | None = None,
    demean_within_date: bool = False,
) -> QuantileProfile | None:
    # 中文说明
    # 按特征分位组计算标签的均值和中位数，再分别对各决策时点的结果取平均。
    #
    # 按特征排序，再观察各分位组随后取得的收益，就能看出秩相关系数背后的收益分布形态。
    # 分位组分析与秩相关分析必须采用相同的推断单位，
    # 否则两者即便看似一致，回答的也是不同的问题。
    # 因此，这里的两项统计都分两步计算：先在同一决策时点、同一分位组的资产间汇总，
    # 再对各决策时点的结果取平均。无论有多少资产有报价，
    # 每个决策时点都只计一次。这与每个决策时点都调仓的组合获取收益的方式一致，
    # 也是信息系数原本就采用的衡量方式。
    #
    # 这个函数要避免的错误，就是把所有行混在一起求一个均值。这种错误不易察觉：
    # 得到的分位组收益曲线看起来一样，实际却按各时点恰好有报价的资产数量加权，
    # 而没有给各时点相同的权重。
    #
    # 分位组在各决策时点内分别划定，因此高分位表示“相对于同时有报价的其他资产较高”，
    # 而非“相对于整个历史样本较高”。如果对合并后的样本划分分位组，
    # 当整个市场的特征值都处于高位时，该时期的所有资产都可能进入最高分位组，
    # 这样就把随时间发生的变动混入了本应只比较资产间差异的诊断中。
    #
    # 只有在某个决策时点至少有 *min_cross_section* 项资产有报价
    # （未指定时取分位组数），且特征至少有 *n_quantiles* 个不同取值，
    # 才纳入该时点。只有两个取值的特征无法分成五组；
    # 强行分组会从相同取值中间切开，此时分组反映的是数据行的排列顺序，而非特征值。
    #
    # 如果各分位组都获得了当期的市场收益，而多空组合只能赚取组间收益差，
    # 就设置 *demean_within_date*。这样会在划分分位组之前，
    # 先从每个标签值中减去该决策时点的标签均值。
    #
    # 如果没有数据达到最低要求，或保留下来的行未能覆盖全部 *n_quantiles* 个分位组，
    # 则返回 ``None``。两种情况都表示没有可供解读的分位组收益曲线，并不表示曲线平坦。
    """Average and median label by feature quantile, averaged over decision times.

    Sorting on a feature and reading what each quantile went on to earn is the
    shape behind a rank correlation, and the two have to be built on the same
    inferential unit or they answer different questions while appearing to agree.
    Both averages here are therefore taken twice: first across the assets in one
    quantile at one decision time, and then across decision times. Every decision
    time counts once however many assets it quoted, which is what a portfolio
    rebalanced at every decision time earns and what the information coefficient
    already measures.

    Pooling every row into one average instead is the failure this exists to
    prevent, and it is silent: the profile comes out looking the same, weighted by
    how many assets happened to be quoted rather than by time.

    Quantiles are assigned inside each decision time, so a quantile means "high
    relative to the assets quoted alongside it" rather than "high relative to the
    whole history". Cutting the pooled sample instead lets a period when the whole
    market sat high place all of its assets in the top quantile, which mixes
    movement over time into a diagnostic that is meant to be purely across assets.

    A decision time enters only when it quotes at least *min_cross_section* assets
    (the number of quantiles, where none is given) and at least *n_quantiles*
    distinct feature values. A feature taking two values cannot be split five ways,
    and forcing it produces boundaries that fall inside a tie, where the split
    reports the order the rows sit in rather than the feature.

    Set *demean_within_date* where every quantile earns whatever the market earned
    that period and the difference between quantiles is the only quantity a
    long-short book collects: the label is then taken relative to its own decision
    time's average before the quantiles are formed.

    Returns ``None`` where nothing survives the floor, or where the surviving rows
    do not fill all *n_quantiles* quantiles - both mean the feature has no profile
    to read, not that its profile is flat.
    """
    valid = frame.select(date_col, feature, label).drop_nulls()
    periods_available = valid[date_col].n_unique()
    floor = max(min_cross_section or n_quantiles, n_quantiles)
    valid = valid.filter(
        (pl.len().over(date_col) >= floor)
        & (pl.col(feature).n_unique().over(date_col) >= n_quantiles)
    )
    periods_used = valid[date_col].n_unique()
    if not valid.height:
        return None

    scored = label
    if demean_within_date:
        scored = "_excess"
        valid = valid.with_columns(
            (pl.col(label) - pl.col(label).mean().over(date_col)).alias(scored)
        )

    # 在此处局部导入。`test-unit` 特意为本模块的绘图测试构建了一个精简环境：
    # 其注释说明，所需导入的库只有 matplotlib 和 hmmlearn，
    # 这里不会引入任何 `ml4t-*` 包，因此每次提交时都能快速完成这项检查。
    # 如果在模块顶层导入 `ml4t.diagnostic`，这项任务就会在收集测试用例时失败，
    # 此前确实发生过这种情况。
    from ml4t.diagnostic.signal import quantize_factor

    binned = quantize_factor(valid, n_quantiles=n_quantiles, factor_col=feature, date_col=date_col)
    profile = (
        binned.group_by([date_col, "quantile"])
        .agg(
            pl.col(scored).mean().alias("_mean"),
            pl.col(scored).median().alias("_median"),
        )
        .group_by("quantile")
        .agg(
            pl.col("_mean").mean().alias("mean"),
            pl.col("_median").mean().alias("median"),
        )
        .sort("quantile")
    )
    means = profile["mean"].to_list()
    medians = profile["median"].to_list()
    if len(means) < n_quantiles or any(value is None for value in means):
        return None

    return QuantileProfile(
        means=[float(value) for value in means],
        medians=[float(value) for value in medians],
        monotonicity=float(spearmanr(range(len(means)), means).statistic),
        spread=float(means[-1] - means[0]),
        periods_used=int(periods_used),
        periods_available=int(periods_available),
    )


# ---------------------------------------------------------------------------
# 六幅图
# ---------------------------------------------------------------------------


def _cycle(n: int) -> list[tuple[str, str]]:
    # 中文说明
    # 为每条序列分配颜色和线型，即使序列数超过颜色数，仍能区分。
    #
    # 每用完一轮调色板才切换一次线型，因此前六条序列单凭颜色就能区分；
    # 从第七条开始，才需要借助虚线将其与前面
    # 相隔六条的同色序列区分开来。
    #
    # 以前每*五条*就切换一次线型。``COLOR_CYCLER`` 的第六种颜色是 ``slate``，
    # 也是一种藏蓝色，因此第一条和第六条如果都用实线，看上去就像同一条线，
    # 辅助函数只能靠线型将它们区分开来。现在调色板以 ``recede`` 结尾，
    # 无论在彩色还是灰度下都能与藏蓝色区分，因此不再需要原来的变通办法，
    # 先前为此牺牲的颜色与线型组合也可以使用了。
    """Colour and line style per series, so more series than hues stay separable.

    The style turns over once per full pass through the palette, so the first six
    series are told apart by hue alone and only a seventh onwards needs a dash to
    part it from the series six earlier.

    It used to turn over every *five*. ``COLOR_CYCLER``'s sixth entry was ``slate``,
    a second navy, so a solid first and a solid sixth series were one line, and
    parting them by style was the only lever this helper had. The palette now ends
    in ``recede``, which is a hue away from navy in colour and in gray, so the
    workaround is gone and with it the combinations it cost.
    """
    styles = ["-", "--", ":", "-."]
    hues = len(COLOR_CYCLER)
    return [(COLOR_CYCLER[i % hues], styles[(i // hues) % len(styles)]) for i in range(n)]


def plot_coverage_through_time(
    coverage: pl.DataFrame,
    *,
    time: str = "timestamp",
    warmup_boundary: object | None = None,
    title: str,
    alt: str,
    subtitle: str | None = None,
) -> None:
    # 中文说明
    # F1. 各特征族的非空值占比随日期的变化，图中标出预热结束的位置。
    """F1. Non-null share per family against date, with the warmup boundary drawn."""
    families = [c for c in coverage.columns if c != time]
    fig, ax = plt.subplots(figsize=FIGSIZE["single"], layout="tight")
    x = coverage[time].to_list()
    for (color, style), family in zip(_cycle(len(families)), families, strict=False):
        ax.plot(x, coverage[family].to_list(), label=family, color=color, ls=style, linewidth=1.1)
    if warmup_boundary is not None:
        ax.axvline(warmup_boundary, color=COLORS["neutral"], linestyle="--", linewidth=1)
        # 显示文字：预热结束
        ax.annotate(
            "warmup ends",
            xy=(warmup_boundary, 1.0),
            xytext=(4, -9),
            textcoords="offset points",
            fontsize=7,
            color=COLORS["neutral"],
        )
    # 按数据范围设定坐标轴下限，不强制从零开始。如果矩阵各处的非空值占比都是 99%，
    # 在 0-1 的坐标轴上就只会显示为顶部的一条平线，掩盖这幅图唯一要展示的信息：
    # 某个特征族究竟在哪些日期覆盖不足，以及不足的程度。
    minima = [coverage[f].min() for f in families]
    lowest = min([float(v) for v in minima if v is not None], default=1.0)
    # 与下限一样，顶部留白也随数据范围调整，原因相同。
    # 阶段 03 的笔记本传入的是应用空值处理策略之前的面板，因此每个特征族的覆盖率都从零开始，
    # 坐标轴覆盖整个单位区间。如果将上限固定为 1.0005，高覆盖率区段离顶部就只有千分之零点五，
    # 曲线会被坐标轴边框遮住。这一段恰好体现了图要说明的现象：
    # 各特征族达到完全覆盖后，覆盖率就不再下降。
    # 因此必须能看清曲线，使它与边框区分开来。
    ax.set_ylim(
        min(lowest - 0.02 * (1 - lowest) - 0.002, 0.999),
        1.0 + max(0.0005, 0.03 * (1 - lowest)),
    )
    # 显示文字：非空值占比
    ax.set_ylabel("non-null share")
    ax.legend(fontsize=6, ncol=3, frameon=False, loc="lower right")
    add_message_title(ax, title, subtitle=subtitle)
    fig.tight_layout()
    show_with_alt(fig, alt)


def plot_feature_distributions(
    df: pl.DataFrame,
    columns: Sequence[str],
    *,
    title: str,
    alt: str,
    subtitle: str | None = None,
    bins: int = 60,
    ncols: int = 3,
    clip_quantiles: tuple[float, float] | None = (0.005, 0.995),
) -> None:
    # 中文说明
    # F2. 主要信号族的分布组图，每个特征占一幅子图。
    #
    # 仅在绘图时截去分布尾部，以免单个离群值压缩分布主体，
    # 使读者难以判断其形状。
    """F2. Small multiples of the primary signal family, one panel per feature.

    The tails are clipped for display only, so that one outlier cannot compress the
    body of a distribution the reader is being asked to judge the shape of.
    """
    columns = list(columns)
    nrows = int(np.ceil(len(columns) / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(FIGSIZE["grid_2x3"][0], 1.55 * nrows + 0.85),
        squeeze=False,
        layout="tight",
    )
    flat = axes.ravel()
    for ax, column in zip(flat, columns, strict=False):
        values = df[column].cast(pl.Float64).drop_nulls().drop_nans().to_numpy()
        if clip_quantiles is not None and values.size:
            lo, hi = np.quantile(values, clip_quantiles)
            values = values[(values >= lo) & (values <= hi)]
        ax.hist(values, bins=bins, color=COLORS["blue"], edgecolor="none")
        ax.set_xlabel(column, fontsize=7, color=COLORS["neutral"], labelpad=1)
        ax.tick_params(labelsize=6)
        ax.set_yticks([])
    for ax in flat[len(columns) :]:
        ax.set_visible(False)
    # 网格中没有一个坐标区适合放整幅图的结论性标题，因此在图形层面为标题预留一条空间；
    # 使用 `add_message_title` 会把标题放在左上角的子图上方。
    height = 1.55 * nrows + 0.85
    band = 1.0 - 0.78 / height
    fig.tight_layout(rect=(0, 0, 1, band))
    fig.text(
        0.01,
        band + 0.18 / height,
        title,
        ha="left",
        va="bottom",
        color=COLORS["blue"],
        fontweight="semibold",
        fontsize=11,
    )
    if subtitle:
        fig.text(0.01, band, subtitle, ha="left", va="bottom", fontsize=8, color=COLORS["neutral"])
    show_with_alt(fig, alt)


def plot_cross_sectional_dispersion(
    df: pl.DataFrame,
    column: str,
    *,
    time: str = "timestamp",
    title: str,
    alt: str,
    subtitle: str | None = None,
    every: str | None = None,
) -> None:
    # 中文说明
    # F3. 各决策日期 *column* 的第 10-90 百分位区间及其中位数。
    """F3. Per decision date, the 10th-90th percentile band of *column* with its median."""
    # 先在各决策日期内计算分位数，再对这一时期内各日期的分位数取平均。
    # 如果先将时间戳截断到月，再将整月数据合并起来取分位数，
    # 衡量的就是一个月内所有实体逐日观测值的分散程度。这与策略实际用于排序的
    # 单日横截面分散程度不同，而且范围总是更宽。
    daily = (
        df.group_by(time)
        .agg(
            pl.col(column).quantile(0.10).alias("p10"),
            pl.col(column).median().alias("p50"),
            pl.col(column).quantile(0.90).alias("p90"),
        )
        .sort(time)
        .drop_nulls()
    )
    band = daily
    if every is not None:
        band = (
            daily.with_columns(pl.col(time).dt.truncate(every).alias(time))
            .group_by(time)
            .agg(pl.col("p10").mean(), pl.col("p50").mean(), pl.col("p90").mean())
            .sort(time)
        )
    fig, ax = plt.subplots(figsize=FIGSIZE["single"], layout="tight")
    x = band[time].to_list()
    ax.fill_between(
        x,
        band["p10"].to_list(),
        band["p90"].to_list(),
        color=COLORS["blue"],
        alpha=0.20,
        linewidth=0,
        label="10th-90th percentile",
    )
    # 显示文字：中位数
    ax.plot(x, band["p50"].to_list(), color=COLORS["blue"], linewidth=1.2, label="median")
    ax.set_ylabel(column)
    ax.legend(fontsize=7, frameon=False)
    add_message_title(ax, title, subtitle=subtitle)
    fig.tight_layout()
    show_with_alt(fig, alt)


def plot_timing_contract(
    families: Sequence[FeatureFamily],
    *,
    bar_unit: str,
    title: str,
    alt: str,
    subtitle: str | None = None,
) -> None:
    # 中文说明
    # F4. 在同一时间轴上绘出登记表中的回看期和信息滞后期。
    #
    # 时间从左向右推进，终点是零点处的决策时刻。每个特征族的横条
    # 覆盖它读取的窗口；横条右端到零点的间隔
    # 表示该输入数据要经过多久才可获知。
    """F4. The register's lookback and information lag, drawn on a shared axis.

    Time runs left to right and ends at the decision timestamp at zero. A family's
    bar spans the window it reads; a gap between the bar's right edge and zero is
    the lag with which that input becomes knowable.
    """
    families = list(families)
    fig, ax = plt.subplots(
        figsize=(FIGSIZE["single"][0], max(2.0, 0.32 * len(families) + 1.0)), layout="tight"
    )
    for i, family in enumerate(reversed(families)):
        start = -(family.lookback + family.lag)
        ax.barh(
            i,
            width=family.lookback,
            left=start,
            height=0.55,
            color=COLORS["blue"],
            edgecolor="none",
        )
        if family.lag:
            # 用斜线标记，不填充底色。如果用实心横条覆盖滞后期，就会让人以为
            # 该特征族读到了一直延伸至决策时刻的数据，这与滞后的含义恰好相反。
            ax.barh(
                i,
                width=family.lag,
                left=-family.lag,
                height=0.55,
                facecolor="none",
                edgecolor=COLORS["amber"],
                hatch="////",
                linewidth=0.8,
                label="_nolegend_",
            )
    ax.set_yticks(range(len(families)))
    ax.set_yticklabels([f.name for f in reversed(families)], fontsize=7)
    ax.axvline(0, color=COLORS["negative"], linewidth=1)
    # 显示文字：决策时点之前的时间（`{bar_unit}`）
    ax.set_xlabel(f"{bar_unit} before the decision timestamp")
    legend = None
    if any(f.lag for f in families):
        # 显示文字：已发布但尚不可用
        ax.barh(
            0,
            width=0,
            left=0,
            facecolor="none",
            edgecolor=COLORS["amber"],
            hatch="////",
            linewidth=0.8,
            label="published but not yet available",
        )
        # 将图例放在坐标区下方，并归整幅图管理。以前放在坐标区内的左下角时，
        # 图例会压在最后一个特征族的横条上。登记表声明的特征族每增加一个，
        # 坐标区就增加一行，因此案例声明的特征族越多，
        # 最底行与图例重叠的部分就越多。
        # us_firm_characteristics 和 cme_futures 都有八个特征族，图例项横穿 `interaction`
        # 横条，还碰到了下方的刻度标签。坐标区的四个角都无法保证避开重叠：
        # 滞后期横条可以延伸到任何一个角，因为这幅图要展示的，
        # 正是哪些特征族存在滞后，以及滞后有多长。
        legend = fig.legend(
            *ax.get_legend_handles_labels(),
            fontsize=7,
            frameon=False,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.0),
        )
    # 在最底行下方为“决策”标签单独留出一条空间，
    # 并将标签锚定在坐标区底边，不再沿用先前估定的数据坐标。
    # 原来标签放在 -0.45 处，落入了高度为 0.55 的最底行横条，
    # 遮住最后一个特征族的回看期及标示滞后期的斜线，
    # 与前面几行代码中的图例在同一角落造成的遮挡相同。标签伸入横条的程度
    # 随特征族数量而变，因为特征族数量决定了坐标区的高度，
    # 也就决定了 7pt 相当于多少个数据单位。
    ax.set_ylim(-1.0, len(families) - 0.5)
    ax.annotate(
        "decision",
        xy=(0, 0),
        xycoords=ax.get_xaxis_transform(),
        xytext=(-3, 3),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=7,
        color=COLORS["negative"],
    )
    add_message_title(ax, title, subtitle=subtitle)
    # 绘制图例后再测量它需要的空间，不根据图例项数估算，
    # 这样长标签不会被裁切，短标签也不会留下一条多余的空白。
    # `plot_persistence` 也以同样的方式为图例预留空间。
    if legend is not None:
        fig.canvas.draw()
        strip = legend.get_window_extent(fig.canvas.get_renderer()).transformed(
            fig.transFigure.inverted()
        )
        fig.tight_layout(rect=(0.0, strip.height + 0.02, 1.0, 1.0))
    else:
        fig.tight_layout()
    show_with_alt(fig, alt)


def plot_redundancy_clusters(
    df: pl.DataFrame,
    columns: Sequence[str],
    *,
    cut: float = 0.7,
    title: str,
    alt: str,
    subtitle: str | None = None,
    max_rows: int = 200_000,
    seed: int = 42,
) -> dict[str, int]:
    # 中文说明
    # F5. 按距离 :math:`1 - |\rho|` 进行层次聚类，并标出切分阈值。
    #
    # 返回每一列所属的簇，调用方笔记本据此说明其矩阵包含多少种不同的排序。
    # 后续阶段均不读取该结果：``05_evaluation`` 中的特征筛选每次只检验一列，
    # 而唯一会从每个簇中选取一个代表特征的案例研究，也是利用自身各折的信息系数（IC）
    # 另行聚类，并不使用这棵树。
    """F5. Hierarchical clustering on distance :math:`1 - |\\rho|`, with the cut drawn.

    Returns the cluster each column falls in, which the calling notebook uses to state
    how many distinct orderings its matrix carries. Nothing downstream reads it: the
    feature screens in ``05_evaluation`` test one column at a time, and the one case
    study that does pick a representative per cluster builds its own clusters from its
    own fold ICs rather than from this tree.
    """
    columns = list(columns)
    frame = df.select(columns)
    if frame.height > max_rows:
        # 这里按位置抽样：`sample` 抽取的是行的位置，因此用哪些行计算相关性
        # 取决于 `df` 的行序。所有调用方都是阶段 03 的笔记本，传入的标准面板
        # 都已按案例研究的键排序。正是这一点保证了结果可复现，单靠随机种子并不够。
        # 如果调用方直接传入无序的 `group_by` 所生成的数据框，
        # 即使种子相同，每次运行也会得到不同的聚类切分结果。
        # 下文的 `_bootstrap_median_interval` 在对输入排序之前就遇到过这个问题。
        frame = frame.sample(max_rows, seed=seed)
    # 先转为秩，再计算相关性，因此距离基于 Spearman 秩相关系数。这幅图要判断的是
    # 两个特征是否给出相同的*排序*。对原始值计算 Pearson 相关系数回答的问题更窄：
    # 它会漏掉单调但非线性的关系，导致两个可互换的特征被分到不同的簇，
    # 从而高估报告的簇数。
    ranked = frame.with_columns(pl.col(c).rank().alias(c) for c in columns)
    matrix = ranked.to_numpy().astype(float)
    corr = np.ma.corrcoef(np.ma.masked_invalid(matrix), rowvar=False).filled(0.0)
    corr = np.clip(np.nan_to_num(corr, nan=0.0), -1.0, 1.0)
    distance = 1.0 - np.abs(corr)
    np.fill_diagonal(distance, 0.0)
    distance = (distance + distance.T) / 2.0
    tree = linkage(squareform(distance, checks=False), method="average")
    height = 1.0 - cut
    labels = fcluster(tree, t=height, criterion="distance")

    fig, ax = plt.subplots(
        figsize=(FIGSIZE["single"][0], max(2.4, 0.13 * len(columns) + 1.2)), layout="tight"
    )
    # 只用五种颜色，因为第六种 `slate` 也是藏蓝色，
    # 用它绘制的簇与用 `blue` 绘制的簇无法区分。切分阈值以上的连线只是背景，
    # 仅表示“这两个簇最终会合并”，因此用浅石板灰色淡化。
    # 以前这些连线使用 `neutral`，即 #334155。在相同线宽下，它与 `blue` 和 `slate`
    # 看上去都是同样的深蓝灰色，三者难以区分，
    # 使图中本应展示的簇结构无法辨认。
    set_link_color_palette([c for c, _ in _cycle(5)])
    dendrogram(
        tree,
        labels=columns,
        orientation="left",
        color_threshold=height,
        above_threshold_color=COLORS["recede"],
        ax=ax,
    )
    ax.axvline(height, color=COLORS["amber"], linestyle="--", linewidth=1)
    ax.set_xlabel(r"distance $1 - |\rho_s|$")
    ax.tick_params(axis="y", labelsize=6)
    add_message_title(ax, title, subtitle=subtitle)
    fig.tight_layout()
    show_with_alt(fig, alt)
    set_link_color_palette(None)
    return dict(zip(columns, (int(v) for v in labels), strict=True))


def _bootstrap_median_interval(
    values: np.ndarray, *, seed: int, draws: int = 500, level: float = 0.95
) -> tuple[float, float]:
    # 中文说明
    # 以实体为单位重采样，用自助法的百分位数构造 *values* 中位数的区间。
    #
    # 先对 *values* 排序。输入顺序不会影响中位数，但 ``rng.choice`` 按索引抽样，
    # 因此，同一批实体如果排列顺序不同，即使种子相同，
    # 得到的重采样样本和区间也会不同。调用方从 ``group_by`` 的结果中读取数值，
    # 而 Polars 不保证其行序。因此即使输入逐字节相同，多次运行画出的区间带也会移动：
    # 种子固定了抽样过程，却没有固定输入顺序
    # （#329, #333）。
    """Percentile bootstrap interval for the median of *values*, resampling entities.

    *values* is sorted first. The median does not care what order it arrives in, but
    ``rng.choice`` draws by index, so the same entities in a different order give the
    same seed a different resample and a different interval. The callers read their
    values out of a ``group_by``, whose row order Polars does not guarantee, so the
    ribbon moved between runs on byte-identical input - a seed that fixed the sampling
    and not the ordering (#329, #333).
    """
    if values.size < 3:
        return float("nan"), float("nan")
    values = np.sort(values)
    rng = np.random.default_rng(seed)
    medians = np.median(rng.choice(values, size=(draws, values.size), replace=True), axis=1)
    lo, hi = np.quantile(medians, [(1 - level) / 2, (1 + level) / 2])
    return float(lo), float(hi)


def plot_persistence(
    df: pl.DataFrame,
    columns: Sequence[str],
    *,
    entity: str | Sequence[str],
    time: str = "timestamp",
    max_lag: int,
    decision_dates: Sequence,
    title: str,
    alt: str,
    subtitle: str | None = None,
    seed: int = 42,
) -> Figure | None:
    # 中文说明
    # F6. 特征自相关及其自助法区间，以及排名稳定性。
    #
    # 左图展示特征值本身的自相关。对每个实体，选取恰好相隔 *k* 期的决策日期对，
    # 据此估计自相关，再取各实体估计值的中位数，
    # 并展示以实体为单位重采样得到的自助法百分位区间。滞后范围至少覆盖一个决策周期：
    # 如果特征值在下次调仓前就已衰减，那么无论它在计算当天的预测能力有多强，
    # 都无法支持这样的调仓频率。
    #
    # 右图考察的是排序的持续性，按日期而非按实体计算。
    # ``decision_dates`` 给出策略的调仓日程，对其中每对相邻日期计算一次横截面秩相关系数，
    # 再取所有日期对的中位数。
    #
    # 两幅子图都使用 *df* 中的全部实体。早期版本只从中抽取 40 个，
    # 因此读者看到的数字并不代表笔记本刚刚描述的资产总体。
    # 而且抽样基于未经排序的 ``unique()`` 结果，导致每次运行甚至都不是同样的 40 个实体。
    """F6. Feature autocorrelation with bootstrap intervals, plus rank stability.

    The left panel is the autocorrelation of the feature itself, estimated per entity
    on pairs of decision dates exactly *k* apart, summarized by the median over
    entities and shown with a percentile bootstrap interval over entities. It runs to
    at least one decision cycle: a feature whose value has decayed before the next
    rebalance cannot support that cadence, however well it predicts the day it is
    computed.

    The right panel asks the same question of the ordering rather than the level, and
    is per date rather than per entity: one cross-sectional rank correlation for each
    consecutive pair in ``decision_dates`` - the schedule the strategy rebalances on -
    summarized by the median over those pairs.

    Both panels read every entity in *df*. An earlier version sampled 40 of them,
    which put a number in front of the reader that was not the universe the notebook
    had just described - and sampled an unsorted ``unique()``, so it was not even the
    same 40 across runs.
    """
    keys = [entity] if isinstance(entity, str) else list(entity)
    columns = list(columns)
    frame = df.select([*keys, time, *columns]).sort([*keys, time])

    lags = np.unique(np.linspace(1, max_lag, min(max_lag, 24)).astype(int))
    # 滞后期按面板的决策日期计数，而非按每个实体自身的数据行计数。
    # 如果按行位置截取单个实体的数据，“21 根 K 线前”就变成了“21 行前”，
    # 对应的日期因实体而异，还会跨过该实体缺席的任何时段。
    # 经过资格筛选后，这样跨过的时段可能长达数月或数年。
    dates = frame[time].unique().sort()
    # 下方的两个滞后日期映射都由 Python 对象构建，再传给
    # `replace_strict`。该方法根据传入的值确定输出类型，不沿用被替换列的类型。
    # Python 的 `datetime` 使用微秒精度，因此，只要面板时间戳采用其他精度，
    # 返回的新列就会因类型为 `datetime[us]` 而与原列不匹配，
    # 导致后续连接直接失败：
    #
    # SchemaError: `_then`: datetime[us, UTC] 与 `_then`: datetime[ms, UTC] 不匹配
    #
    # Binance 的时间戳精确到毫秒，因此整个 crypto_perps_funding 流水线都使用
    # `datetime[ms]`，原先根本无法为它绘制这幅图。其笔记本只对传入此处的数据框
    # 做了类型转换，这解决了一个调用方的问题，但下一个调用方仍会碰到辅助函数的缺陷。
    # 将返回类型固定为该列自身的数据类型，就能解决所有面板的这一问题，
    # 无论其时间戳采用何种精度。
    when = frame.schema[time]
    acf: dict[str, list[float]] = {c: [] for c in columns}
    lower: dict[str, list[float]] = {c: [] for c in columns}
    upper: dict[str, list[float]] = {c: [] for c in columns}
    counts: list[int] = []
    for lag in lags:
        back = dict(zip(dates[lag:].to_list(), dates[: -int(lag)].to_list(), strict=True))
        pairs = frame.with_columns(
            pl.col(time).replace_strict(back, default=None, return_dtype=when).alias("_then")
        ).join(
            frame.select(
                *keys,
                pl.col(time).alias("_then"),
                *[pl.col(c).alias(f"_{c}_then") for c in columns],
            ),
            on=[*keys, "_then"],
            how="inner",
        )
        # 先为每个实体单独估计，再取各实体估计值的中位数。把所有实体在各日期的配对观测
        # 合在一起计算单一相关系数，衡量的是另一件事：只要两只 ETF 的特征值处于不同水平，
        # 即使两者各自的特征值都没有持续性，合并后的配对观测也会呈现相关性。
        # 因此，即便特征完全没有时间持续性，
        # 合并计算的相关系数仍然会很高。
        per_entity = (
            pairs.group_by(keys)
            .agg(
                pl.len().alias("_pairs"),
                *[pl.corr(pl.col(c), pl.col(f"_{c}_then")).alias(c) for c in columns],
            )
            .filter(pl.col("_pairs") > 10)
        )
        counts.append(per_entity.height)
        for column in columns:
            rho = per_entity[column].drop_nulls().drop_nans().to_numpy()
            acf[column].append(float(np.median(rho)) if rho.size else np.nan)
            lower[column], upper[column] = (
                bound + [value]
                for bound, value in zip(
                    (lower[column], upper[column]),
                    _bootstrap_median_interval(rho, seed=seed),
                    strict=True,
                )
            )
    acf["_n"] = counts

    width, height = FIGSIZE["dual_h_tall"]
    # 左图包含完整的滞后期坐标轴和正文解读的所有曲线；右图则在 0-1 的坐标轴上
    # 为每个特征绘制一根横条。两列等宽会压缩承载主要信息的左图，
    # 还会在两幅子图之间留下一条空白。
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(width, height + 0.5), gridspec_kw={"width_ratios": [2, 1]}, layout="tight"
    )
    # 为每条曲线在各个滞后期绘制区间。围绕零线绘制统一宽度的区间，表示的是
    # 白噪声显著性带，其统计含义不同，也得不到当前估计量的支持：
    # 图中画的是各 ETF 估计值的中位数，因此应以 ETF 为单位进行自助重采样来衡量其不确定性，
    # 并将区间画在中位数周围。
    for (color, style), column in zip(_cycle(len(columns)), columns, strict=False):
        left.fill_between(lags, lower[column], upper[column], color=color, alpha=0.18, linewidth=0)
        left.plot(lags, acf[column], label=column, color=color, ls=style, linewidth=1.2, ms=2.5)
    left.axhline(0, color=COLORS["neutral"], linewidth=0.8)
    # 显示文字：滞后期（K 线数）
    left.set_xlabel("lag (bars)")
    left.set_ylabel("autocorrelation")
    # 图例放在绘图区下方。持续性强的特征曲线占据上半部，
    # 衰减的特征曲线占据左下部，因此图例放在绘图区内的任何位置，
    # 都可能遮住曲线或 y 轴标签，具体取决于数据。
    # 调用方不应为每份笔记本单独调整图例位置。
    #
    # 图例属于整张图，而非左侧子图。`tight_layout` 会将每个绘图区
    # 与其附属元素一起排版。列有特征名称的图例若在子图下方居中，
    # 宽度会远超子图。此前，整列的宽度因此由图例决定，
    # 列内的绘图区只能缩到剩余空间里。用四个与
    # `premium_vol_ratio_7d_30d` 等长的名称实测，滞后期子图附带图例时占整图宽度的 27%，
    # 不附带时占 42%。整图级图例不参与子图排版，
    # 因此只需在下方的 `rect` 中为它预留一次空间。

    # 对每一对相邻决策日期计算一个横截面秩相关系数，
    # 再取这些系数的中位数。如果把所有实体在各日期的观测行合在一起计算一个相关系数，
    # 衡量的就是实体相对于整个面板的排名稳定性。只要实体之间存在差异，
    # 这种稳定性就会很高。此外，在实体内部按行移位，
    # 还会悄然跨过该实体没有观测记录的日期。
    #
    # 日期按策略的实际调仓日程配对，间隔的交易日数并不固定。
    # 采用 `monthly_month_end` 时，相邻决策之间的交易日数各不相同，
    # 因此用固定滞后期计算相关性，配对的会是策略从不比较的日期。
    # 滞后一个交易日衡量的是按月调仓者并不关心的排名稳定性，
    # 而且由于排名逐日变化极小，结果会显得过于乐观。
    schedule = sorted(decision_dates)
    step = dict(zip(schedule[1:], schedule[:-1], strict=True))
    stability = []
    for column in columns:
        ranked = frame.select(
            time, *keys, pl.col(column).rank().over(time).alias("_r")
        ).drop_nulls()
        joined = (
            ranked.with_columns(
                pl.col(time).replace_strict(step, default=None, return_dtype=when).alias("_prev")
            )
            .join(
                ranked.select(*keys, pl.col(time).alias("_prev"), pl.col("_r").alias("_r_prev")),
                on=[*keys, "_prev"],
                how="inner",
            )
            .group_by(time)
            .agg(pl.corr(pl.col("_r"), pl.col("_r_prev"), method="spearman").alias("rho"))
        )
        rho = joined["rho"].drop_nulls().drop_nans()
        stability.append(float(rho.median()) if rho.len() else np.nan)
    right.barh(range(len(columns)), stability, color=COLORS["blue"], height=0.6)
    right.set_yticks(range(len(columns)))
    right.set_yticklabels(columns, fontsize=6)
    # 特征名称放在外侧。`width_ratios` 分配的是各绘图区的宽度，而非整图宽度。
    # 这些标签画在右侧子图的绘图区之外。如果放在内侧，
    # 它们就会占用两幅子图之间的空隙，`tight_layout` 只能
    # 缩窄两幅子图来腾出空间。这里的特征名称最长可达 `premium_vol_ratio_7d_30d`，
    # 以致正文据以解读四条曲线的自相关子图只占整图宽度的
    # 约三分之一。放在外侧时，名称会伸入右边距，
    # 那里没有其他元素占用空间。
    right.yaxis.set_ticks_position("right")
    right.yaxis.set_label_position("right")
    # 坐标轴下限随数据调整，绝不在零处截断。负值表示两次调仓之间
    # 排名发生反转，这是这幅子图最值得关注的现象，
    # 而把坐标轴下限固定在零恰好会将其隐藏。
    lowest = float(np.nanmin(stability))
    right.set_xlim(min(lowest, 0.0) - 0.08, 1.0)
    right.axvline(0, color=COLORS["neutral"], linewidth=0.8)
    # 标签分行显示，锚定在子图右边缘，而非在子图下方居中。
    # 单行居中时，标签比子图宽，会伸出整张图的右边缘，
    # 导致阶段 03 每次绘图时都在单词中间截断，只显示到“consecutive rebala”。
    # 超出多少取决于特征名称的长度，因为这些名称用作子图的 y 轴刻度标签，
    # 决定了剩余宽度。锚定右边缘后，标签会向两幅子图之间的空隙延伸，
    # 各案例研究的标签都能在这段空隙中放下。
    # 显示文字：秩相关系数，
    # 相邻两次调仓之间
    right.set_xlabel("rank correlation,\nconsecutive rebalances", fontsize=8, ha="right", x=1.0)
    add_message_title(left, title, subtitle=subtitle)
    # 先绘制图例，测量其尺寸，再为它预留所需的条带空间。
    # 如果仅按图例行数估算，一份笔记本的图下方会多出一条空白，
    # 另一份的图例却会被截断，因为图例高度取决于特征名称。
    legend = fig.legend(
        *left.get_legend_handles_labels(),
        fontsize=6,
        ncol=min(3, len(columns)),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        frameon=False,
    )
    fig.canvas.draw()
    strip = legend.get_window_extent(fig.canvas.get_renderer()).transformed(
        fig.transFigure.inverted()
    )
    fig.tight_layout(rect=(0.0, strip.height + 0.02, 1.0, 1.0))
    show_with_alt(fig, alt)
    return None
