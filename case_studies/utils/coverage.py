# 中文说明
# 以声明的验证集划分为基准，检查绝对覆盖情况。
#
# 在引入本模块之前，流水线已有三项覆盖检查，都是将一个结果与*同组结果*进行比较：``full_coverage_prediction_sql`` 保留 ``ic_n_days`` 等于同一 ``(split, family, label)`` 组内最大值的行；周期计数将一次回测的观测数与另一次回测的观测数进行比较；``rank_returns_on_common_support`` 则取两个结果所覆盖周期的交集。相对检查发现不了对所有同组结果影响相同的故障。如果某一折已经过时、验证边界没有对齐，或回测上游的连接操作丢掉了整个窗口，所有候选结果都会缺少相同的交易时段，彼此仍然一致，三项检查也就全部通过。
#
# 本模块改以**声明**为比较基准：折的边界取自 ``setup.yaml``，边界内的交易时段取自标签文件中实际存在的记录。这是绝对基准，因此即使所有同组结果都犯了同样的错，检查也会失败。
#
# 以下三个条件必须全部满足：
#
# 1. 实际出现的折与声明的折完全一致，且每一折的时间戳都落在该折
#    声明的窗口内；
# 2. 声明的每一折中，每个交易时段都至少有一个预测；
# 3. 声明的各折覆盖整个声明窗口。
#
# **无法执行的检查绝不能显示为已通过。** 这里的每个入口函数在声明或标签文件不可用时都会抛出异常，而不会返回空报告。2026-08-23 实际观察到了另一种做法的后果：一次注册表查询在文件缺失时返回 ``[]``，使“写到了别处”和“什么也没写”产生了相同的查询结果，基于该结果的断言因此整整一天都报错了故障原因。
#
# 覆盖完整与是否交易是两回事。一个月内始终空仓的配置器可以覆盖完整且没有任何头寸；空仓日的收益观测值为零，仍应计入观测。一个几乎不交易的策略是否值得报告，是另一个需要单独回答的问题。
"""Absolute coverage checks against the declared validation geometry.

The pipeline already had three coverage guards before this module, and all three
compare a result against its *peers*: ``full_coverage_prediction_sql`` keeps rows whose
``ic_n_days`` equals the maximum for the same ``(split, family, label)``, the period
counts compare one backtest's observation count against another's, and
``rank_returns_on_common_support`` intersects the periods two results share. A relative
guard cannot see a failure that moves every peer the same way. When a fold is stale,
when a validation boundary does not line up, or when a join upstream of the backtest
drops a whole window, every candidate loses the same sessions, they all still agree
with each other, and all three guards pass.

This module compares against the **declaration** instead: the fold boundaries in
``setup.yaml``, and the sessions that actually exist in the label artifact inside them.
That is an absolute reference, so it fails when every peer is wrong together.

Three conditions, all required:

1. the folds present are the folds declared, and each one's timestamps lie inside its
   declared window;
2. every session inside a declared fold carries at least one prediction;
3. the declared folds account for the whole declared window.

**A check that cannot run must never look like a check that passed.** Every entry point
here raises when the declaration or the label artifact is unavailable, rather than
returning an empty report. The alternative was measured on 2026-08-23: a registry query
that returned ``[]`` for a missing file made "wrote somewhere else" and "wrote nothing"
the same observation, and the assertion on top of it reported the wrong defect for a
day.

Coverage is not trading. An allocator that holds nothing for a month has complete
coverage and no positions; a flat day is an observation of zero, not an abstention.
Whether a strategy that barely trades is worth reporting is a separate question with a
separate answer.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import polars as pl
from ml4t.diagnostic.splitters.calendar import TradingCalendar

from case_studies.utils.notebook_contracts import _first_present, _is_finite

__all__ = [
    "CoverageError",
    "absent_calendar_sessions",
    "assert_sessions_complete",
    "CoverageGap",
    "CoverageReport",
    "declared_sessions",
    "check_prediction_coverage",
    "check_backtest_input_coverage",
    "CrossSectionReport",
    "declared_cross_section",
    "check_prediction_cross_section",
    "feature_panel_keys",
    "BACKTEST_COVERAGE_MINIMUM",
]

_TIME_ALIASES = ("timestamp", "date", "datetime", "ts")
_SCORE_ALIASES = ("prediction", "y_score", "y_pred", "score", "signal", "weight")


class CoverageError(RuntimeError):
    # 中文说明
    # 覆盖不完整或根本无法评估覆盖情况时抛出此异常。
    """Raised when coverage is incomplete, or when it cannot be evaluated at all."""


@dataclass(frozen=True)
class CoverageGap:
    # 中文说明
    # 实际观测到的交易时段与声明不符的一种情形。
    """One way the observed sessions depart from the declared ones."""

    kind: str
    fold: int | None
    detail: str
    n: int

    def __str__(self) -> str:
        where = "window" if self.fold is None else f"fold {self.fold}"
        return f"[{self.kind}] {where}: {self.detail}"


@dataclass(frozen=True)
class CoverageReport:
    case_study: str
    label: str
    split: str
    source: str
    declared_folds: int
    expected_sessions: int
    observed_sessions: int
    gaps: tuple[CoverageGap, ...]

    @property
    def complete(self) -> bool:
        return not self.gaps

    def summary(self) -> str:
        head = (
            f"{self.case_study}/{self.label}/{self.split} {self.source}: "
            f"{self.observed_sessions} of {self.expected_sessions} declared sessions "
            f"across {self.declared_folds} folds"
        )
        if self.complete:
            return f"{head} - complete"
        return "\n".join([f"{head} - INCOMPLETE"] + [f"  {gap}" for gap in self.gaps])

    def raise_if_incomplete(self) -> None:
        if not self.complete:
            raise CoverageError(self.summary())


def absent_calendar_sessions(
    session_dates: Iterable[date],
    *,
    calendar: str,
    known_absent: Iterable[date] = (),
) -> list[date]:
    # 中文说明
    # 在 *session_dates* 的首末日期之间，交易所实际开市、但未列入 *session_dates*，也未在 *known_absent* 中声明缺失的交易时段。
    #
    # 面板通常按相反的方向检查：逐一核对面板中的日期，确认交易所当天是否开市，并将落在休市日的记录作为异常成交记录剔除。这种检查方向发现不了这里的问题。如果交易所实际开市，而存档中没有当天的任何记录，就没有可供检查的行，因此不会抛出异常，所有查询都会成功，但整整一天的数据行就这样消失了。之所以发现 `us_equities_panel` 缺了一个交易时段，是因为对一个无关数量的两次计数恰好相差一；这类缺陷只有靠这样的不一致才会自行显现。
    #
    # 这个问题之所以重要，是因为下游的每个滚动窗口都按顺序读取输入，并把相邻元素视为相邻交易时段。方差递推、分数阶差分卷积和滚动平均都会把跨越缺失交易时段的价格变化当作一天的变动。
    #
    # *known_absent* 用于声明已知缺失，而非屏蔽检查：调用方列出已确认在上游缺失的交易时段，函数会返回其余所有缺失时段，供调用方据此拒绝该面板。
    #
    # 如果某个日期按交易日历映射到的结算日就是当天，就将其算作交易时段。这既是 :meth:`TradingCalendar.get_sessions` 采用的规则，也是过滤异常成交记录时采用的规则，因此两个方向的检查对交易时段的认定必然一致。对这段时间内的每个自然日应用该规则，就能列出交易所实际开市的所有时段，而不只是对存档中碰巧存在的日期进行分类。
    #
    # 参数：
    #     session_dates: 面板的交易时段索引。顺序和重复项均不影响结果。
    #     calendar: 交易所日历名称，由 ``config/setup.yaml`` 中的 ``evaluation.calendar``
    #         指定。
    #     known_absent: 已确认在上游缺失的交易时段。
    #
    # 返回值：
    #     未声明的缺失交易时段，按时间从早到晚排列。面板完整时为空。
    """Sessions the exchange held between the first and last of *session_dates*, that are not
    in *session_dates* and are not declared in *known_absent*.

    A panel is normally checked the other way round: each date it carries is asked whether the
    exchange was open, and the dates that fail are dropped as stray prints. That direction
    cannot see this one. A session the exchange held and the archive never printed leaves no
    row to test, so nothing raises, every query succeeds, and one day's rows are simply gone.
    `us_equities_panel`'s single missing session was found by two counts of an unrelated
    quantity differing by one, which is the only way a defect of this shape surfaces on its own.

    It matters because every rolling window downstream reads its input in order and treats
    consecutive elements as consecutive sessions. A variance recursion, a fractional-difference
    convolution and a rolling average all price the gap across a missing session as one day's
    move.

    *known_absent* is the declaration, not a suppression: a caller states the sessions it has
    established are missing upstream, and anything else is returned for the caller to refuse.

    A date counts as a session when it settles itself, which is the rule
    :meth:`TradingCalendar.get_sessions` applies and the same one a stray-print filter uses -
    so the two directions cannot disagree about what a session is. Running it over every
    calendar day of the span enumerates what the exchange held, rather than classifying only
    the dates the archive happens to carry.

    Args:
        session_dates: The panel's session index. Order and duplicates do not matter.
        calendar: Exchange calendar name, as ``config/setup.yaml``'s ``evaluation.calendar``
            gives it.
        known_absent: Sessions already established as missing upstream.

    Returns:
        The undeclared absent sessions, earliest first. Empty when the panel is complete.
    """
    present = {d.date() if isinstance(d, datetime) else d for d in session_dates}
    if not present:
        return []

    span = pd.date_range(str(min(present)), str(max(present)), freq="D", tz="UTC")
    settling = TradingCalendar(calendar).get_sessions(pd.DatetimeIndex(span))
    held = set(pd.DatetimeIndex(settling.to_numpy()).date) & set(span.date)
    declared = {d.date() if isinstance(d, datetime) else d for d in known_absent}
    return sorted(held - present - declared)


def assert_sessions_complete(
    session_dates: Iterable[date],
    *,
    calendar: str,
    known_absent: Iterable[date] = (),
    source: str,
) -> list[date]:
    # 中文说明
    # 如果索引中缺少交易所实际开市的某个时段，且该缺失未经声明，则拒绝该索引。
    #
    # 此函数负责对 :func:`absent_calendar_sessions` 发现的缺口执行拒绝操作。这样，解释缺口为何重要的消息只需编写一次，无须复制到每个构建索引的笔记本中。
    #
    # 返回落在该索引自身时间范围内、已声明缺失的交易时段，供调用方打印它明确允许的缺失项。如果调用方不允许任何缺失，则得到空列表。
    #
    # :raises CoverageError: 存在 *known_absent* 未列出的缺失交易时段时抛出。
    """Refuse a session index missing a session the exchange held and nobody declared.

    The refusing half of :func:`absent_calendar_sessions`, so the message that explains why a
    gap matters is written once rather than pasted into each notebook that builds an index.

    Returns the declared absences that fall inside this index's own span, so a caller can print
    what it deliberately tolerated. A caller that tolerates nothing gets an empty list.

    :raises CoverageError: on any absent session that *known_absent* does not name.
    """
    undeclared = absent_calendar_sessions(
        session_dates, calendar=calendar, known_absent=known_absent
    )
    if undeclared:
        shown = ", ".join(str(d) for d in undeclared[:10])
        more = "" if len(undeclared) <= 10 else f" (and {len(undeclared) - 10} more)"
        raise CoverageError(
            f"{source}: {len(undeclared)} {calendar} session(s) the exchange held that this "
            f"panel does not carry and nothing declared: {shown}{more}. A rolling window reads "
            "its input in order and treats consecutive elements as consecutive sessions, so a "
            "missing session is priced as though the gap across it were one period's move. "
            "Establish whether the session is absent upstream or dropped in a join, then either "
            "fix the join or declare the session."
        )
    present = {d.date() if isinstance(d, datetime) else d for d in session_dates}
    if not present:
        return []
    first, last = min(present), max(present)
    return sorted(
        d
        for d in (x.date() if isinstance(x, datetime) else x for x in known_absent)
        if first <= d <= last
    )


def _as_date(value) -> date:
    return value if isinstance(value, date) else value.date()


def _normalize_time(series: pl.Series) -> pl.Series:
    # 中文说明
    # 将时间列转换为比较双方共用的表示形式。
    #
    # 本仓库中，声明与数据框的时间表示确实不同：``crypto_perps_funding/labels/fwd_ret_8h.parquet`` 使用 ``Datetime('ms', 'UTC')``，预测诊断数据使用 ``Datetime('ms', None)``，而 ``backtest_loaders.normalize_prediction_columns`` 会在数据框进入回测前移除时区，并将 ``Date`` 转换为 ``Datetime``。带时区的值与不带时区的值永远不相等，因此直接比较原始对象会把正确的预测集报告为 100% 缺失。这里沿用 ``backtest_loaders.py`` 的做法，无须另设一套约定，检查行为也就与流水线自身一致。
    """Put a time column into the one representation both sides are compared in.

    The declaration and the frame genuinely disagree in this repo:
    ``crypto_perps_funding/labels/fwd_ret_8h.parquet`` carries ``Datetime('ms', 'UTC')``
    while the prediction diagnostics carry ``Datetime('ms', None)``, and
    ``backtest_loaders.normalize_prediction_columns`` strips the zone and casts ``Date``
    to ``Datetime`` before the backtest ever sees the frame. A tz-aware value never
    equals a naive one, so comparing them as raw objects reports a correct prediction
    set as 100% missing. This mirrors ``backtest_loaders.py`` rather than inventing a
    second convention, so the gate agrees with what the pipeline itself does.
    """
    dtype = series.dtype
    if dtype == pl.Date:
        return series.cast(pl.Datetime("us"))
    if dtype in (pl.String, pl.Utf8):
        return series.str.to_datetime().cast(pl.Datetime("us"))
    if isinstance(dtype, pl.Datetime):
        if dtype.time_zone:
            series = series.dt.replace_time_zone(None)
        return series.cast(pl.Datetime("us"))
    return series


def _time_column(columns: list[str]) -> str:
    column = _first_present(columns, _TIME_ALIASES)
    if column is None:
        raise CoverageError(
            f"no time column among {_TIME_ALIASES} in columns {sorted(columns)}; "
            "coverage cannot be evaluated"
        )
    return column


_FOLD_ALIASES = ("fold_id", "fold")


def _resolve_fold_column(columns: list[str], fold_column) -> str | None:
    # 中文说明
    # 按流水线使用的两种名称查找折编号列。
    #
    # 线性模型和 GBM 的处理流程写入的列名是 ``fold``（见 ``prediction_folds/fold_*.parquet``，``deep_learning.py`` 在发布时也会将 ``fold_id`` 重命名为 ``fold``），直到数据进入回测时，``backtest_loaders`` 才将其改回 ``fold_id``。因此，只查找 ``fold_id`` 曾导致一半产物在生成端悄无声息地跳过条件 (1)，而文档字符串恰恰要求调用方在生成端执行检查。本模块原本就是为了防止“无法执行的检查显示为已通过”，这个问题却出现在模块自身。
    """Find the fold column under either name the pipeline uses.

    The linear and GBM path writes ``fold`` (``prediction_folds/fold_*.parquet``,
    ``deep_learning.py`` renames ``fold_id`` to ``fold`` on publish) and
    ``backtest_loaders`` renames it back to ``fold_id`` only on the way into the
    backtest. A ``fold_id``-only lookup therefore skipped condition (1) in silence on
    half the artifacts, at the producer site the docstring sends callers to - which is
    the "a check that cannot run must not read as a pass" failure this module exists to
    prevent, in the module itself.
    """
    if fold_column is None:
        return None
    names = (fold_column,) if isinstance(fold_column, str) else tuple(fold_column)
    for name in names:
        if name in columns:
            return name
    return None


def _label_artifact(case_study: str, label: str, case_dir: Path | None) -> Path:
    if case_dir is None:
        from utils.paths import get_case_study_dir

        case_dir = get_case_study_dir(case_study)
    path = Path(case_dir) / "labels" / f"{label}.parquet"
    if not path.exists():
        raise CoverageError(
            f"label artifact {path} does not exist; the session axis is undefined and "
            "coverage cannot be evaluated"
        )
    return path


def _declared_windows(
    case_study: str, label: str, split: str
) -> list[tuple[int | None, date, date]]:
    # 中文说明
    # ``split`` 中为各折声明的窗口，按时间从早到晚排列。
    """The declared per-fold windows for ``split``, oldest first."""
    from case_studies.utils.cv_window import canonical_window, fold_boundaries

    if split == "holdout":
        window = canonical_window(case_study, label, split="holdout")
        if window is None:
            raise CoverageError(
                f"{case_study}/{label}: no holdout window configured; coverage cannot be evaluated"
            )
        return [(None, _as_date(window[0]), _as_date(window[1]))]

    folds = fold_boundaries(case_study, label)
    if not folds:
        raise CoverageError(
            f"{case_study}/{label}: no CV fold boundaries derivable from setup.yaml; "
            "coverage cannot be evaluated"
        )
    windows = [(int(f["fold"]), _as_date(f["val_start"]), _as_date(f["val_end"])) for f in folds]
    return sorted(windows, key=lambda w: w[1])


def _session_axis(case_study: str, label: str, case_dir: Path | None) -> pl.Series:
    # 中文说明
    # 该案例研究能够作出预测的所有时间戳，按时间从早到晚排列。
    """Every timestamp the case study could have predicted, oldest first."""
    path = _label_artifact(case_study, label, case_dir)
    columns = pl.scan_parquet(path).collect_schema().names()
    time_col = _time_column(columns)
    if label not in columns:
        raise CoverageError(f"{path} has no column named {label!r}; coverage cannot be evaluated")

    axis = (
        pl.scan_parquet(path)
        .filter(pl.col(label).is_not_null())
        .select(pl.col(time_col))
        .unique()
        .sort(time_col)
        .collect()
        .get_column(time_col)
    )
    if axis.is_empty():
        raise CoverageError(
            f"{path} carries no non-null {label!r}; the session axis is empty and "
            "coverage cannot be evaluated"
        )
    return _normalize_time(axis)


def _sealed(case_study: str, label: str, axis: pl.Series) -> pl.Series:
    # 中文说明
    # 根据结果期限，剔除验证集中需要与留出集隔离的交易时段。
    #
    # 声明的 ``val_end`` 是一个日历日期，而隔离范围由标签自身的结果期限决定，该期限可能短于一天。因此，对于每 8 小时观测一次的案例研究，最后一折会在一天之内结束，按日期划定的窗口最多会多声明一个采样间隔。这里直接调用折生成器使用的 ``_purge_holdout_touching_validation``，无须重新推导规则。这样，预期范围与实际生成的折天然一致，无须另行实现来保证一致。
    """Drop the sessions the outcome-horizon seal removes from validation.

    The declared ``val_end`` is a calendar date and the seal is sized in the label's own
    horizon, which can be shorter than a day. On an 8-hourly case study the last fold
    therefore ends mid-date, and a date-granular window over-declares by up to one
    cadence. Rather than re-derive the rule, this calls the same
    ``_purge_holdout_touching_validation`` the fold generator calls, so the expectation
    agrees with the folds by construction instead of by reimplementation.
    """
    import numpy as np
    import pandas as pd

    from case_studies.utils.cv_window import _holdout_window, _load_setup_yaml
    from utils.artifact_specs import resolve_label_horizon, resolve_market_semantics
    from utils.cv_splits import (
        _map_calendar_id,
        _purge_holdout_touching_validation,
        normalize_label_buffer,
    )

    holdout = _holdout_window(case_study)
    if holdout is None:
        return axis
    setup = _load_setup_yaml(case_study)
    horizon = resolve_label_horizon(case_study, label, setup)
    if not horizon:
        return axis
    # generate_cv_splits 在调用清除函数前会映射日历标识并对缓冲期做规范化处理。对于采用 24/7 日历且期限格式为 NdD 的案例研究，如果在这里传入原始值，清除函数就会走另一条分支，计算出的预期范围也就无法像所声称的那样与生成的各折天然一致。
    calendar = _map_calendar_id(resolve_market_semantics(case_study, setup).get("calendar"))

    stamps = pd.DatetimeIndex(axis.to_list())
    kept = _purge_holdout_touching_validation(
        np.arange(len(stamps)),
        stamps,
        holdout_start=str(holdout[0]),
        outcome_horizon=normalize_label_buffer(str(horizon)),
        calendar_id=calendar,
    )
    return axis.gather(kept.tolist())


def declared_sessions(
    case_study: str,
    label: str,
    *,
    split: str = "validation",
    case_dir: Path | None = None,
    decision_axis: pl.Series | None = None,
) -> dict[int | None, list]:
    # 中文说明
    # 每个已声明的折所包含的交易时段，以折编号为键（留出集的键为 ``None``）。
    #
    # 交易时段是按案例研究自身的采样频率，在标签文件中存在且标签非空的时间戳。时间轴取自案例研究实际用于交易的数据，而非合成日历，因此同一套方法无须修改，就能用于日频股票、每 8 小时采样的永续合约，以及使用分钟线的市场微观结构研究。
    #
    # ``decision_axis`` 将时间轴限制为模型实际能够作出决策的时点。如果特征面板的时间覆盖范围小于标签文件，调用方就必须传入此参数。只要输入数据源中断，两者就会不一致：只凭价格就能计算远期收益率，因此它仍然存在，但依赖中断数据源的所有特征都会缺失，导致标签文件声明了一些任何模型都不具备预测条件的交易时段。``crypto_perps_funding`` 就有两处这样的缺口：溢价指数数据源从 2021-08-27 起中断了 57 天；精简的 CI 面板从 2022-11-02 起又缺少 31 天，而完整的标的范围可以用另一份合约覆盖这段时间。如果不限制时间轴，检查就会因为模型未在缺乏输入的时点作出预测而将其报告为覆盖不完整。
    #
    # 该参数只会缩小范围：标签文件中没有的时间戳，即使出现在面板中，也不会被算作交易时段。
    #
    # 当 ``split='validation'`` 时，会先将时间轴与留出集隔离，因此最后一折无须预测结果落入留出集的交易时段。
    """Sessions each declared fold contains, keyed by fold id (``None`` for holdout).

    A session is a timestamp that exists in the label artifact with a non-null label, at
    the case study's own cadence. Reading the axis from the data the case study actually
    trades, rather than from a synthetic calendar, is what makes this work unchanged for
    daily equities, 8-hourly perpetuals and minute-bar microstructure.

    ``decision_axis`` narrows that to the moments a model could actually have decided at,
    and a caller with a feature panel narrower than its label file has to pass it. The two
    differ whenever an input feed has an outage: a forward return is computed from prices
    alone and survives it, while every feature built on the missing feed does not, so the
    label artifact declares sessions no model was ever in a position to predict.
    ``crypto_perps_funding`` has two - the premium-index feed is out for 57 days from
    2021-08-27, and the reduced CI panel loses a further 31 days from 2022-11-02 that the
    full universe covers from another contract. Without this the gate reports a model
    incomplete for not predicting where it was blind.

    It narrows and never widens: a timestamp absent from the label artifact is not made a
    session by appearing in the panel.

    For ``split='validation'`` the axis is sealed against the holdout first, so the last
    fold is not expected to predict a session whose outcome lands inside it.
    """
    windows = _declared_windows(case_study, label, split)
    axis = _session_axis(case_study, label, case_dir)
    if split != "holdout":
        axis = _sealed(case_study, label, axis)
    if decision_axis is not None:
        observable = _normalize_time(decision_axis.unique())
        axis = axis.filter(axis.is_in(observable.implode()))
        if axis.is_empty():
            raise CoverageError(
                f"{case_study}/{label}: the decision axis and the label artifact share no "
                "timestamp, so no session could be declared"
            )

    axis_dates = axis.dt.date() if axis.dtype != pl.Date else axis
    frame = pl.DataFrame({"session": axis, "on": axis_dates})

    sessions: dict[int | None, list] = {}
    for fold, start, end in windows:
        inside = frame.filter(pl.col("on").is_between(start, end))
        sessions[fold] = inside.get_column("session").to_list()
    return sessions


def _reject_label_mismatch(
    frame: pl.DataFrame, *, case_study: str, label: str, split: str, source: str
) -> None:
    # 中文说明
    # 拒绝使用与生成数据框时不同的标签来检查该数据框。
    #
    # 声明时间轴的范围由标签自身的结果期限决定。因此，如果传入案例研究的主标签，却提交某个标签变体的预测，就会出现一个很小、看似合理但完全虚假的缺口。在 ``crypto_perps_funding`` 中实测，8 小时标签声明了 2,189 个验证时段，24 小时标签则声明了 2,187 个，因为在 24 小时期限下，2023-12-31 00:00 所作决策的结果要到留出期内才会实现，因此该时点被剔除。所以，用 8 小时标签检查 24 小时产物，恰好会报出两个缺失时段，尽管数据本身没有问题。
    #
    # 仅凭时间戳，只能识别一个方向上的不匹配：声明的期限较短时，观测数据框中的时点构成声明时点的真子集，这里的任何条件都无法将其与真实缺口区分开。因此，数据框自身有 ``label`` 列时，就用该列识别不匹配；没有该列时，则静默跳过这项检查，不在缺乏依据时作出断言。
    """Refuse to check a frame against a label it was not produced under.

    The declared axis is sized by the label's own outcome horizon, so passing the
    case study's primary label while handing in a variant's predictions produces a
    small, plausible, entirely spurious gap. Measured in ``crypto_perps_funding``:
    the 8-hour label declares 2,189 validation sessions and the 24-hour label 2,187,
    because a decision at 2023-12-31 00:00 realizes inside the holdout under a
    24-hour horizon and is purged. Checking a 24-hour artifact against the 8-hour
    label therefore reports exactly two missing sessions and nothing is wrong.

    The mismatch is only visible in one direction from the timestamps themselves - a
    shorter declared horizon makes the observed frame a strict subset, which no
    condition here can distinguish from a genuine gap. So it is caught from the
    frame's own ``label`` column where one exists, and the check is silently skipped
    where it does not rather than being asserted on absent evidence.
    """
    if "label" not in frame.columns:
        return
    present = frame.get_column("label").unique().drop_nulls().to_list()
    if not present or present == [label]:
        return
    raise CoverageError(
        f"{case_study}/{label}/{split} {source}: the frame carries label(s) "
        f"{sorted(str(v) for v in present)}, not {label!r}. The declared session axis "
        "is sized by the label's outcome horizon, so checking one label's predictions "
        "against another's declaration reports a gap that is not there. Pass the label "
        "the frame was produced under."
    )


def _coverage(
    frame: pl.DataFrame,
    *,
    case_study: str,
    label: str,
    split: str,
    source: str,
    case_dir: Path | None,
    fold_column: tuple[str, ...] | str | None,
    decision_axis: pl.Series | None = None,
    folds: Sequence[int] | None = None,
) -> CoverageReport:
    if frame.is_empty():
        raise CoverageError(
            f"{case_study}/{label}/{split} {source}: frame is empty; a check that cannot "
            "run must not read as a pass"
        )

    _reject_label_mismatch(frame, case_study=case_study, label=label, split=split, source=source)

    time_col = _time_column(frame.columns)
    windows = _declared_windows(case_study, label, split)
    expected = declared_sessions(
        case_study, label, split=split, case_dir=case_dir, decision_axis=decision_axis
    )
    if folds is not None:
        # 缩小范围的运行只拟合它声明的折，如果按全部折来衡量，就会把范围缩小本身报告为缺口。在这里而非调用方缩小范围，可以让以下每个条件都继续以声明为基准：窗口仍取自 setup.yaml，数据框中出现但不属于该子集的折，仍会因未经声明而被拒绝。
        keep = {int(fold) for fold in folds}
        if not keep:
            raise CoverageError(
                f"{case_study}/{label}/{split}: an empty fold subset asks for no coverage at all"
            )
        declared_ids = {fold for fold, _, _ in windows if fold is not None}
        unknown = sorted(keep - declared_ids)
        if unknown:
            raise CoverageError(
                f"{case_study}/{label}/{split}: folds {unknown} are not declared in setup.yaml, "
                f"which declares {sorted(declared_ids)}; a subset can only narrow"
            )
        windows = [window for window in windows if window[0] in keep]
        expected = {fold: sessions for fold, sessions in expected.items() if fold in keep}

    observed = _normalize_time(frame.select(pl.col(time_col)).unique().get_column(time_col))
    observed_set = set(observed.to_list())

    resolved_fold = _resolve_fold_column(frame.columns, fold_column)
    if fold_column is not None and resolved_fold is None and split != "holdout":
        raise CoverageError(
            f"{case_study}/{label}/{split} {source}: no fold column among "
            f"{_FOLD_ALIASES} in columns {sorted(frame.columns)}. The fold checks cannot "
            "run, and a check that cannot run must not read as a pass; pass "
            "fold_column=None to ask for session coverage only."
        )

    gaps: list[CoverageGap] = []

    # (1) 实际出现的折与声明的折完全一致。
    if resolved_fold and split != "holdout":
        declared_ids = {fold for fold, _, _ in windows if fold is not None}
        present_ids = set(frame.get_column(resolved_fold).unique().to_list())
        for missing in sorted(declared_ids - present_ids):
            gaps.append(
                CoverageGap(
                    "missing_fold",
                    missing,
                    "declared in setup.yaml, absent from the frame",
                    0,
                )
            )
        for extra in sorted(present_ids - declared_ids):
            gaps.append(
                CoverageGap(
                    "undeclared_fold",
                    extra,
                    "present in the frame, not declared in setup.yaml - a stale fold",
                    0,
                )
            )
        bounds = {fold: (start, end) for fold, start, end in windows if fold is not None}
        for fold in sorted(declared_ids & present_ids):
            start, end = bounds[fold]
            stamps = _normalize_time(
                frame.filter(pl.col(resolved_fold) == fold).get_column(time_col).unique()
            )
            if stamps.is_empty():
                continue
            as_dates = stamps.dt.date() if stamps.dtype != pl.Date else stamps
            outside = int((~as_dates.is_between(start, end)).sum())
            if outside:
                gaps.append(
                    CoverageGap(
                        "out_of_window",
                        fold,
                        f"{outside} timestamps outside the declared [{start}, {end}]",
                        outside,
                    )
                )

    # (2) 声明的每一折中，每个交易时段都至少有一行数据。在预测流程中，`check_prediction_coverage` 已剔除没有评分的行，因此其中每一行都代表一个预测；回测输入数据框则无须包含预测。
    expected_total = 0
    for fold, sessions in expected.items():
        expected_total += len(sessions)
        missing = [s for s in sessions if s not in observed_set]
        if missing:
            gaps.append(
                CoverageGap(
                    "missing_sessions",
                    fold,
                    f"{len(missing)} of {len(sessions)} declared sessions absent, "
                    f"first {missing[0]}, last {missing[-1]}",
                    len(missing),
                )
            )

    # (3) 声明的各折覆盖整个声明窗口。
    if split != "holdout" and len(windows) > 1:
        for (_, _, end), (next_fold, next_start, _) in zip(windows, windows[1:]):
            if next_start <= end:
                continue
            unaccounted = [
                s
                for s in _sessions_between(
                    case_study, label, end, next_start, case_dir, decision_axis
                )
            ]
            if unaccounted:
                gaps.append(
                    CoverageGap(
                        "unaccounted_window",
                        next_fold,
                        f"{len(unaccounted)} sessions between {end} and {next_start} "
                        "belong to no declared fold",
                        len(unaccounted),
                    )
                )

    # (4) 每个观测时点都必须落在某个已声明的窗口内。条件 (1) 会逐折检查这一点，但仅适用于存在折编号列的验证集。如果没有这项检查，即使留出集数据框含有验证期或留出期之后的交易时段，也会被报告为完整；observed_sessions 还会将声明从未要求的数据行计入，因此即便数据框有多余的记录，摘要也可能显示“N 个中有 N 个”。
    declared_all = {session for sessions in expected.values() for session in sessions}
    extras = sorted(observed_set - declared_all)
    if extras:
        gaps.append(
            CoverageGap(
                "out_of_window",
                None,
                f"{len(extras)} timestamps belong to no declared {split} window, "
                f"first {extras[0]}, last {extras[-1]}",
                len(extras),
            )
        )

    return CoverageReport(
        case_study=case_study,
        label=label,
        split=split,
        source=source,
        declared_folds=len(windows),
        expected_sessions=expected_total,
        observed_sessions=len(observed_set),
        gaps=tuple(gaps),
    )


def _sessions_between(
    case_study: str,
    label: str,
    after: date,
    before: date,
    case_dir: Path | None,
    decision_axis: pl.Series | None = None,
) -> list:
    # 中文说明
    # 取标签文件自身时间轴上介于两个日期之间的交易时段，不含两端日期。
    #
    # ``decision_axis`` 对这些时段和各折预期时段的限制方式相同，原因也相同：如果数据源在两折之间中断，标签文件仍会包含一些任何模型都无法作出决策的时段。若检查将这些时段报告为未被任何折覆盖，就把数据源的问题误当成了折划分的问题。
    """Sessions strictly between two dates, from the label artifact's own axis.

    ``decision_axis`` narrows it the same way it narrows the per-fold expectation, and for the
    same reason: a feed outage between two folds leaves the label artifact carrying sessions no
    model could have decided at, and reporting them as unaccounted for is the gate answering a
    question about the feed as though it were about the folds.
    """
    axis = _sealed(case_study, label, _session_axis(case_study, label, case_dir))
    if decision_axis is not None:
        observable = _normalize_time(decision_axis.unique())
        axis = axis.filter(axis.is_in(observable.implode()))
    as_dates = axis.dt.date() if axis.dtype != pl.Date else axis
    keep = (as_dates > after) & (as_dates < before)
    return axis.filter(keep).to_list()


def _scored_rows(frame: pl.DataFrame, *, case_study: str, label: str, split: str) -> pl.DataFrame:
    # 中文说明
    # 在预测数据框中只保留实际有评分的行。
    #
    # 只要某个交易时段有对应的数据行，``_coverage`` 就将其计为已观测。在预测流程中，这不符合本模块的约定：过去，即使数据框根本没有评分列，或所有评分均为空，也会被视为包含一整套实际上从未作出的决策。
    #
    # 除了空值，还需考虑其他情况。NaN 和无穷值虽然非空，却无法用于有效排名，因此只含这些值的交易时段与只含空值的时段一样，都没有任何决策。``_is_finite`` 采用的判定标准与 IC 序列已使用的标准相同；对于非浮点列，只需判断值是否非空。
    """Restrict a prediction frame to the rows that actually carry a score.

    ``_coverage`` counts a session as observed when a row exists for it. On the
    prediction path that is not what the module promises: a frame with no score column
    at all, or one whose scores are all null, described a complete set of decisions
    that were never made.

    Null is not the whole of it. NaN and infinity are non-null and rank against nothing,
    so a session holding only those is as empty of decisions as one holding only nulls -
    ``_is_finite`` is the same reading the IC series already applies, and on a non-float
    column being non-null is the whole of the condition.
    """
    score_col = _first_present(frame.columns, _SCORE_ALIASES)
    if score_col is None:
        raise CoverageError(
            f"{case_study}/{label}/{split} predictions: no prediction column among "
            f"{_SCORE_ALIASES} in columns {sorted(frame.columns)}. A frame with no score "
            "is not a prediction set, and a check that cannot run must not read as a pass."
        )
    scored = frame.filter(_is_finite(frame.schema[score_col], score_col))
    if scored.is_empty():
        raise CoverageError(
            f"{case_study}/{label}/{split} predictions: no finite value in {score_col!r} across "
            f"{frame.height} rows; the frame carries sessions but no predictions."
        )
    return scored


def check_prediction_coverage(
    predictions: pl.DataFrame,
    case_study: str,
    label: str,
    *,
    split: str = "validation",
    case_dir: Path | None = None,
    fold_column: tuple[str, ...] | str | None = _FOLD_ALIASES,
    raise_on_gap: bool = True,
    decision_axis: pl.Series | None = None,
    folds: Sequence[int] | None = None,
) -> CoverageReport:
    # 中文说明
    # 断言预测集覆盖声明的验证集划分。
    #
    # 在生成预测的位置调用此函数，且应在任何下游环节读取预测之前调用。设置 ``raise_on_gap=False`` 会返回报告，供笔记本在因检查失败而停止前先显示报告。
    #
    # 这里按模块文档字符串的表述解释条件 (2)：每个交易时段都要有一个**预测**，仅有一行数据还不够。数据框必须包含评分列，并且要在检查覆盖范围前剔除评分为空的行。因此，即使数据框中每个声明的交易时段都有时间戳，只要没有可用评分，就会报告缺口，而不会报告 ``complete``。这项要求放在此处而非 ``_coverage`` 中，是因为 ``check_backtest_input_coverage`` 也使用该辅助函数，而回测输入数据框无须包含评分列。
    """Assert a prediction set covers the declared validation geometry.

    Call this where the predictions are produced, before anything downstream reads
    them. ``raise_on_gap=False`` returns the report for a notebook that wants to
    display it before failing.

    Condition (2) is read here as the module docstring states it - a session carries a
    **prediction**, not merely a row. The score column is required and rows with a null
    score are dropped before the geometry is measured, so a frame carrying a timestamp
    for every declared session and no usable score reports the gap rather than
    ``complete``. The requirement sits here and not in ``_coverage`` because
    ``check_backtest_input_coverage`` shares that helper and a backtest input frame is
    not required to carry a score column.
    """
    scored = _scored_rows(predictions, case_study=case_study, label=label, split=split)
    report = _coverage(
        scored,
        case_study=case_study,
        label=label,
        split=split,
        source="predictions",
        case_dir=case_dir,
        fold_column=fold_column,
        decision_axis=decision_axis,
        folds=folds,
    )
    if raise_on_gap:
        report.raise_if_incomplete()
    return report


def check_backtest_input_coverage(
    signals: pl.DataFrame,
    case_study: str,
    label: str,
    *,
    split: str = "validation",
    case_dir: Path | None = None,
    fold_column: tuple[str, ...] | str | None = _FOLD_ALIASES,
    raise_on_gap: bool = True,
    decision_axis: pl.Series | None = None,
) -> CoverageReport:
    # 中文说明
    # 断言即将送入回测的数据框仍覆盖声明的范围。
    #
    # 此检查独立于 ``check_prediction_coverage``，因为完整的预测集在送入回测的途中可能变得不完整。在 ``crypto_perps_funding`` 中实际观察到，与保形预测区间宽度做内连接时，整整一折被悄然丢弃，因为 ``backtest_runner`` 会丢弃不支持的*时间戳*，只有遇到不支持的*标的代码*时才会抛出异常（``backtest_runner.py:2239``）。检查输出也发现不了这个问题：由于空仓日的收益观测值为零，回测仍报告了完整的收益率序列。
    """Assert the frame a backtest is about to consume still covers the declaration.

    Separate from ``check_prediction_coverage`` because a complete prediction set can
    be reduced to a partial one on the way in. Measured in ``crypto_perps_funding``: an
    inner join against conformal widths dropped an entire fold in silence, because
    ``backtest_runner`` drops unsupported *timestamps* while raising on unsupported
    *symbols* (``backtest_runner.py:2239``). Checking the output would not have found
    it - the backtest reported a full set of returns, because a flat day is an
    observation of zero.
    """
    report = _coverage(
        signals,
        case_study=case_study,
        label=label,
        split=split,
        source="backtest input",
        case_dir=case_dir,
        fold_column=fold_column,
        decision_axis=decision_axis,
    )
    if raise_on_gap:
        report.raise_if_incomplete()
    return report


# ---------------------------------------------------------------------------
# 上述交易时段检查无法检验的横截面
# ---------------------------------------------------------------------------
#
# 本模块开头的条件 (1)-(3) 都针对时间轴：有哪些折、各折内有哪些交易时段，以及各折是否覆盖整个窗口。一个模型族即使只对一半标的评分，只要这些标的在每个时段都有评分，就能满足全部三个条件。这种情况确实发生过：如果某个标的在一折内的 K 线数少于 `lookback + 1`，`case_studies/utils/sequence_dataset.py:215` 就会将它直接从该折中剔除，而 `:233` 会剔除前置窗口跨越时段缺口的每个端点。2026-09-07 实测，`deep_learning` 模型族在 `sp500_equity_option_analytics` 的 529 个标的中有 258 个从未评分，在 `sp500_options` 的 522 个标的中有 288 个从未评分，但其交易时段覆盖完整，与同组结果比较的所有检查也都认定其一致。
#
# 这个错误之所以没有被发现，是因为训练标识中的 `expected_prediction_keys` 记录了模型*声明*要交付的内容，而完整性检查以这份声明为基准核对实际交付结果。一个模型族在缩小标的范围的同时也缩小了自己的声明范围，因而按自身的标准来看覆盖完整，随后又与那些没有缩小范围的模型族一起参与排名。
#
# 这里改以标签所声明的范围为比较基准：在每个声明的交易时段，凡是标签非空的实体，都应有一个对应的预测。

_ENTITY_ALIASES = ("symbol", "product", "asset", "ticker", "pair", "instrument")


def _entity_column(columns: list[str], *, where: str) -> str:
    column = _first_present(columns, _ENTITY_ALIASES)
    if column is None:
        raise CoverageError(
            f"no entity column among {_ENTITY_ALIASES} in {where} columns {sorted(columns)}; "
            "the cross-section cannot be evaluated"
        )
    return column


@dataclass(frozen=True)
class CrossSectionReport:
    # 中文说明
    # 衡量结果实际覆盖了所声明的 ``(entity, session)`` 网格中的多少组合。
    #
    # 这里使用两个分母，因为一个模型族没有交付任何预测，与它没有收到任何输入，会产生同样的缺口，却是两种不同的故障。``expected`` 是标签声明的组合数。``achievable`` 是其中调用方的输入面板实际覆盖的组合数；未提供面板时，其值为 ``None``。
    #
    # 在 ``sp500_equity_option_analytics`` 中实测，声明的 248,460 个组合中有 53,712 个（21.6%）虽有标签，却在 ``features/financial.parquet`` 中没有对应行。每个模型族都恰好缺少这些组合，因此，如果检查只用标签声明的组合数作分母，五个模型族都会因自身并未造成的缺口而被拒绝。真正值得关注的是 ``deep_learning`` 自身额外缺少的 68,564 个组合和 ``latent_factors`` 自身额外缺少的 16,979 个组合，却只得到了与不可避免的基础缺口相同的权重。
    """How much of the declared ``(entity, session)`` grid a result actually carries.

    Two denominators, because a family that delivered nothing and a family that was
    handed nothing produce the same shortfall and are different defects. ``expected`` is
    what the label declares. ``achievable`` is the part of that a caller's input panel
    actually reaches, and is ``None`` when no panel was supplied.

    Measured in ``sp500_equity_option_analytics``: 53,712 of 248,460 declared pairs
    (21.6%) carry a label and no row in ``features/financial.parquet``. Every family
    misses exactly those, so a gate denominated on the label alone refuses all five for
    a shortfall none of them caused - while ``deep_learning``'s own further 68,564 and
    ``latent_factors``' own further 16,979, which are the real findings, get no more
    weight than the floor.
    """

    case_study: str
    label: str
    split: str
    source: str
    expected: int
    delivered: int
    achievable: int | None
    delivered_achievable: int | None
    never_scored: tuple[str, ...]
    partially_scored: tuple[str, ...]
    entities_declared: int
    per_fold: tuple[tuple[int | None, int, int], ...]

    @property
    def coverage(self) -> float:
        # 中文说明
        # 实际交付的组合占标签所声明组合的比例。标签声明的总数如实反映了应覆盖的范围，也是报告采用的分母。
        """Share of what the label declares. The honest denominator, and the reported one."""
        return self.delivered / self.expected if self.expected else 0.0

    @property
    def achievable_coverage(self) -> float | None:
        # 中文说明
        # 输入面板实际提供的组合中已交付预测的比例；未提供面板时为 ``None``。
        """Share of what the input panel actually offered, or ``None`` if none was given."""
        if self.achievable is None:
            return None
        return self.delivered_achievable / self.achievable if self.achievable else 0.0

    @property
    def accountable_coverage(self) -> float:
        # 中文说明
        # 检查应以模型自身造成的缺口为拒绝依据，输入数据的缺口不应归责于模型。
        #
        # 未提供面板时回退到 :attr:`coverage`，因此，即使调用方无法指明可实现的组合集合，也仍须按标签声明的范围接受检查。
        """What a gate should refuse on: the model's own shortfall, not its input's.

        Falls back to :attr:`coverage` when no panel was supplied, so a caller that
        cannot name the achievable set is held to the label rather than to nothing.
        """
        narrowed = self.achievable_coverage
        return self.coverage if narrowed is None else narrowed

    @property
    def missing(self) -> int:
        return self.expected - self.delivered

    @property
    def complete(self) -> bool:
        return self.missing == 0

    def summary(self) -> str:
        head = (
            f"{self.case_study}/{self.label}/{self.split} {self.source}: "
            f"{self.delivered} of {self.expected} declared (entity, session) pairs "
            f"({self.coverage:.1%}) across {self.entities_declared} entities"
        )
        if self.achievable is not None:
            head += (
                f"; of the {self.achievable} its input panel offered it carries "
                f"{self.delivered_achievable} ({self.accountable_coverage:.1%})"
            )
        if self.complete:
            return f"{head} - complete"
        lines = [f"{head} - {self.missing} missing"]
        if self.never_scored:
            shown = ", ".join(self.never_scored[:10])
            more = f" (+{len(self.never_scored) - 10} more)" if len(self.never_scored) > 10 else ""
            lines.append(f"  never scored ({len(self.never_scored)}): {shown}{more}")
        if self.partially_scored:
            lines.append(f"  scored in part ({len(self.partially_scored)} entities)")
        for fold, delivered, expected in self.per_fold:
            if delivered < expected:
                where = "window" if fold is None else f"fold {fold}"
                lines.append(f"  {where}: {delivered} of {expected}")
        return "\n".join(lines)

    def raise_if_below(self, minimum: float) -> None:
        if self.accountable_coverage < minimum:
            raise CoverageError(
                f"coverage {self.accountable_coverage:.1%} is below {minimum:.1%}\n{self.summary()}"
            )


# 同一进程每检查一个预测集，都会请求一次相同的横截面，而结果只取决于案例研究、标签、数据划分和注册表目录，与被检查的成员无关。`undercovered_prediction_members` 会遍历每个当前生效的成员，因此 nasdaq100_microstructure 曾将同一个含 9.6M 行的数据框重建了 784 次：实测每次重建耗时 5.9 s，读取 parquet 文件耗时 0.14 s，连接操作耗时 1.3 s。该函数在一轮扫描开始前共耗时 8,608 s，其中重建就占了 4,600 s。缓存以解析后的目录为键，而不直接使用传入的目录参数，这样 `None` 和指向该目录的显式路径就能共用一个条目。
#
# 只缓存满足 `decision_axis is None` 的调用：Series 不可哈希，而且调用方一旦缩小时间轴，每次调用所查询的范围就可能不同。缓存条目保存数据框本身。这样做是安全的，因为使用它的各处都只做过滤、连接或列选择，而这些操作都会返回新的数据框。标签文件已由前面的阶段写入，运行期间不会改写，因此同一进程内无须让缓存失效；`declared_cross_section.cache_clear()` 是为会写入标签文件的测试准备的。
_CROSS_SECTION_CACHE: dict[tuple[str, str, str, str], pl.DataFrame] = {}


# 缓存输入面板中互不重复的 `(entity, session)` 键。下方的 `check_prediction_cross_section` 以 `id(input_panel)` 为缓存键，条目中还保留对该数据框的引用，确保条目存在期间该 id 不会被复用。在此处声明缓存，以便一次调用即可清空两份缓存。
#
# 这里有意不把案例研究、标签、数据划分或折用作缓存键，因为缓存的内容只取决于面板本身。如果条目依赖声明的横截面，就必须列出所有会缩小该横截面的因素，而这份清单能否完整，全靠人能否记全。参见使用处的注释。
_PANEL_KEYS_CACHE: dict[int, tuple[pl.DataFrame, pl.DataFrame]] = {}


def _clear_cross_section_cache() -> None:
    # 中文说明
    # 清空两份缓存，供在同一进程内重写标签文件的测试使用。
    """Drop both memos. For a test that rewrites a label artifact inside one process."""
    _CROSS_SECTION_CACHE.clear()
    _PANEL_KEYS_CACHE.clear()


def declared_cross_section(
    case_study: str,
    label: str,
    *,
    split: str = "validation",
    case_dir: Path | None = None,
    decision_axis: pl.Series | None = None,
) -> pl.DataFrame:
    # 中文说明
    # 案例研究应为之提供预测的每个 ``(fold, entity, session)`` 组合。
    #
    # 交易时段取自 ``declared_sessions``，因此这里直接沿用留出集隔离规则、折边界，以及 ``decision_axis`` 对时间轴施加的任何限制，无须重新推导。实体取自标签文件在这些交易时段的记录：标签非空的实体，就是模型具备条件对其排名的实体。
    #
    # 返回的列为 ``fold``、``entity`` 和 ``session``。实体列需要统一命名，因为两侧的列名不同：``cme_futures`` 的标签以 ``product`` 为键，预测面板则以 ``symbol`` 为键，按原列名比较会把每一行都报告为缺失。
    """Every ``(fold, entity, session)`` the case study owes a prediction for.

    The sessions come from ``declared_sessions``, so the seal, the fold boundaries and
    any ``decision_axis`` narrowing apply here unchanged rather than being re-derived.
    The entities come from the label artifact at those sessions: an entity carrying a
    non-null label is one a model was in a position to rank.

    Returned columns are ``fold``, ``entity`` and ``session``. The entity column is
    renamed because the two sides disagree - ``cme_futures`` keys its labels by
    ``product`` and its prediction panels by ``symbol``, so comparing by the source
    name would report every row missing.
    """
    key = (case_study, label, split, str(_label_artifact(case_study, label, case_dir)))
    if decision_axis is None and key in _CROSS_SECTION_CACHE:
        return _CROSS_SECTION_CACHE[key]

    sessions = declared_sessions(
        case_study, label, split=split, case_dir=case_dir, decision_axis=decision_axis
    )
    path = _label_artifact(case_study, label, case_dir)
    columns = pl.scan_parquet(path).collect_schema().names()
    time_col = _time_column(columns)
    entity_col = _entity_column(columns, where=f"label artifact {path.name}")
    if label not in columns:
        raise CoverageError(f"{path} has no column named {label!r}; the cross-section is undefined")

    panel = (
        pl.scan_parquet(path)
        .filter(pl.col(label).is_not_null())
        .select(
            pl.col(entity_col).cast(pl.String).alias("entity"),
            pl.col(time_col).alias("session"),
        )
        .unique()
        .collect()
    )
    panel = panel.with_columns(_normalize_time(panel.get_column("session")).alias("session"))

    parts = [
        panel.filter(pl.col("session").is_in(pl.Series(values).implode())).with_columns(
            pl.lit(fold, dtype=pl.Int64).alias("fold")
        )
        for fold, values in sessions.items()
        if values
    ]
    if not parts:
        raise CoverageError(
            f"{case_study}/{label}/{split}: no declared fold carries a session, so the "
            "cross-section is empty and coverage cannot be evaluated"
        )
    result = pl.concat(parts).select("fold", "entity", "session")
    if decision_axis is None:
        _CROSS_SECTION_CACHE[key] = result
    return result


def check_prediction_cross_section(
    predictions: pl.DataFrame,
    case_study: str,
    label: str,
    *,
    split: str = "validation",
    source: str = "predictions",
    case_dir: Path | None = None,
    decision_axis: pl.Series | None = None,
    input_panel: pl.DataFrame | None = None,
    folds: Collection[int] | None = None,
    eligible_entities: Mapping[int, Collection[str]] | None = None,
    minimum: float | None = None,
) -> CrossSectionReport:
    # 中文说明
    # 以标签声明的 ``(entity, session)`` 网格为基准，衡量预测集的覆盖情况。
    #
    # ``input_panel`` 是该阶段拟合时使用的数据框，可以是特征面板，也可以是合并后的设计矩阵。提供该数据框后，就能将缺口分为从上游继承的部分和该阶段自身造成的部分，随后用 ``minimum`` 检查后者对应的覆盖率。只要数据框包含实体列和时间列即可，函数仅读取其中不重复的键。
    #
    # 覆盖率低于 ``minimum`` 时会抛出异常。默认情况下，函数返回报告，由调用方判断，因为仅凭这个数值无法区分合理的缺口（如预热窗口，或某个模型族确实无法交易的一组标的）与缺陷造成的缺口。
    #
    # 一个实体在所有折中都缺失，与另一个实体仅在最初几周缺失，会产生相同的百分比，却属于不同的故障，因此分别报告 ``never_scored`` 和 ``partially_scored``。
    #
    # ``eligible_entities`` 将每一折的*标的*轴限制为本次运行的面板构建器会接纳的实体。上文缩小折范围时，有意保留了面板的标的范围，因为如果模型族在实际运行的折内丢失了标的，这些缺失仍应归责于它。这条原则仍然适用。它只遗漏了一种情况：如果构建器在拟合开始前就排除了某个实体，模型就从未收到过该标的，也谈不上丢失它；将其计为模型的缺失，就是按模型不可能达到的总量来考核它。目前只有 ``latent_factors/pca`` 属于这种情况（``latent_factors.panel.PERSISTENT_PANEL_MODELS``）。接纳的实体集合来自 ``eligible_persistent_entities``，即构建器自身调用的同一个函数，因此两处的结果不会偏离。对于已接纳的实体，仍要求覆盖全部交易时段，所以只要某个成员对其包含的实体漏掉一个时段，检查仍会失败。
    #
    # ``folds`` 表示本次运行被要求生成预测的折，不能从案例研究本身推导出来：``declared_sessions`` 从配置中读取折窗口，而无论实际运行使用了哪些折，配置都会列出全部已配置的折。这样一来，只拟合了部分折的运行也要为从未要求它生成预测的折负责；无论实际覆盖多完整，显示的覆盖率都是已拟合折数与已配置折数之比。传入本次运行声明的折，就只在这些折内衡量缺口；标的范围不变，因此模型族在实际运行的折内丢失的标的仍会计入其缺口。
    """Measure a prediction set against the ``(entity, session)`` grid the label declares.

    ``input_panel`` is the frame the stage was fitted on - a feature panel, a merged
    design matrix. Supplying it splits the shortfall into the part the stage inherited
    and the part it caused, and ``minimum`` is then applied to the latter. Any frame
    carrying an entity and a time column will do; only its distinct keys are read.

    ``minimum`` raises when coverage falls below it; the default returns the report and
    leaves the judgement to the caller, because the legitimate reasons for a shortfall
    (a warm-up window, a universe a family genuinely cannot trade) are not distinguishable
    from the defective ones by the number alone.

    An entity absent from every fold and one missing its first weeks produce the same
    percentage and are different failures, so ``never_scored`` and ``partially_scored``
    are reported apart.

    ``eligible_entities`` narrows the *symbol* axis, per fold, to the entities the run's
    own panel builder would have admitted. The fold narrowing above deliberately leaves the
    symbol axis on the panel, because a family that lost names inside the folds it ran must
    still be charged for them - that stays true. This is the one case it does not cover: a
    model whose builder refuses an entity before the fit sees it never lost that name, it
    was never offered it, and charging it is charging it for a denominator it cannot reach.
    Only ``latent_factors/pca`` is in that position today
    (``latent_factors.panel.PERSISTENT_PANEL_MODELS``), and the admitted set comes from
    ``eligible_persistent_entities``, the same function the builder itself calls, so the
    two cannot drift apart. Sessions stay fully charged inside the admitted entities, so a
    member short a session for an entity it does carry still fails.

    ``folds`` is the fold axis the run was asked to produce, and it is not derivable from
    the case study: ``declared_sessions`` reads the fold windows from the configuration,
    which lists every configured fold whatever the run did. A run that fitted a subset is
    then charged for folds it was never asked to produce, and reads at the ratio of the two
    counts however complete it is. Pass the folds the run declares and the shortfall is
    measured inside them; the symbol axis is untouched, so a family that lost names within
    the folds it ran is still charged for them.
    """
    scored = _scored_rows(predictions, case_study=case_study, label=label, split=split)
    entity_col = _entity_column(scored.columns, where=f"{source} frame")
    time_col = _time_column(scored.columns)
    got = scored.select(
        pl.col(entity_col).cast(pl.String).alias("entity"),
        pl.col(time_col).alias("session"),
    ).unique()
    got = got.with_columns(_normalize_time(got.get_column("session")).alias("session"))

    want = declared_cross_section(
        case_study, label, split=split, case_dir=case_dir, decision_axis=decision_axis
    )
    if folds is not None:
        kept = sorted(folds)
        want = want.filter(pl.col("fold").is_in(pl.Series(kept, dtype=pl.Int64).implode()))
        if want.is_empty():
            raise CoverageError(
                f"{case_study}/{label}/{split}: the run declares fold(s) {kept} and the "
                "configuration declares none of them, so the cross-section is empty and "
                "coverage cannot be evaluated"
            )
    if eligible_entities is not None:
        admitted = pl.DataFrame(
            [
                {"fold": int(fold), "entity": str(entity)}
                for fold, entities in eligible_entities.items()
                for entity in entities
            ],
            schema={"fold": pl.Int64, "entity": pl.String},
        )
        if admitted.is_empty():
            raise CoverageError(
                f"{case_study}/{label}/{split}: the run's panel builder admitted no entity "
                "in any declared fold, so the cross-section is empty and coverage cannot be "
                "evaluated"
            )
        want = want.join(admitted, on=["fold", "entity"], how="semi")
        if want.is_empty():
            raise CoverageError(
                f"{case_study}/{label}/{split}: no entity the run's panel builder admitted "
                "appears in the declared cross-section, so coverage cannot be evaluated"
            )
    delivered = want.join(got, on=["entity", "session"], how="semi")
    missing = want.join(got, on=["entity", "session"], how="anti")

    achievable = delivered_achievable = None
    if input_panel is not None:
        # `offered` 是面板中互不重复的 `(entity, session)` 键。调用方遍历所有当前生效的成员时，会为每个成员重建一次这个键集：在 nasdaq100_microstructure 上实测，对含 16.9M 行的面板去重耗时 1.26 s，而读取成员自身的预测只需 0.14 s。因此缓存 `offered`，但不缓存 `reachable`，后者是将 `want` 限定在这些键之内得到的结果。
        #
        # **缓存只保存不受范围缩减影响的内容。** `offered` 仅取决于 `input_panel`。旧版本缓存的是从 `want` 派生的 `reachable`，缓存键靠手动枚举 `want` 的输入构成。如果清单漏掉了某个缩小范围的参数，调用就会读到按更大范围构建的缓存条目，仍用本次调用刚刚排除的范围作分母来评估成员。代码逻辑正确，算出的数值却错了，也没有抛出异常。`eligible_entities` 遇到的正是这个问题，而这份清单是否完整，全靠人能否记全 `want` 的所有依赖。只以面板为键，今后无论谁添加什么参数，都不会导致这个缓存条目过时。
        #
        # 连接操作则要对每个成员执行一次，用同样的方法测得每次耗时 1.07 s。这是保证缓存条目不会失效的代价，
        # 但只有调用方能处理的成员才会产生这笔开销，无须为每个已发布的成员都付出这笔代价。
        # 参见 `prediction_members_in_force` 的
        # `candidates`，正是它限定了成员范围，使这笔开销可以承受。
        #
        # 缓存键保存 `id(input_panel)`，缓存条目持有对该数据帧的引用，因此只要条目仍然存在，
        # 这个 id 就不会被另一个面板复用。存活对象的 id 彼此唯一，
        # 而这条引用使该对象保持存活。
        cached = _PANEL_KEYS_CACHE.get(id(input_panel))
        if cached is not None and cached[0] is input_panel:
            offered = cached[1]
        else:
            # `feature_panel_keys` 返回的已经是两个标准列；如果调用方传入原始面板，
            # 则会从中识别这两列。没有这个分支，标准格式反而是唯一会导致检查失败的格式，
            # 因为 "entity" 不在面板允许使用的原始
            # 列名之中。
            if {"entity", "session"} <= set(input_panel.columns):
                panel_entity, panel_time = "entity", "session"
            else:
                panel_entity = _entity_column(input_panel.columns, where="input panel")
                panel_time = _time_column(input_panel.columns)
            offered = input_panel.select(
                pl.col(panel_entity).cast(pl.String).alias("entity"),
                pl.col(panel_time).alias("session"),
            ).unique()
            offered = offered.with_columns(
                _normalize_time(offered.get_column("session")).alias("session")
            )
            _PANEL_KEYS_CACHE[id(input_panel)] = (input_panel, offered)
        reachable = want.join(offered, on=["entity", "session"], how="semi")
        achievable = reachable.height
        delivered_achievable = reachable.join(got, on=["entity", "session"], how="semi").height

    scored_entities = set(delivered.get_column("entity").unique().to_list())
    missing_entities = set(missing.get_column("entity").unique().to_list())
    per_fold = tuple(
        (
            None if row["fold"] is None else int(row["fold"]),
            int(row["delivered"]),
            int(row["expected"]),
        )
        for row in want.group_by("fold")
        .agg(expected=pl.len())
        .join(delivered.group_by("fold").agg(delivered=pl.len()), on="fold", how="left")
        .with_columns(pl.col("delivered").fill_null(0))
        .sort("fold", nulls_last=True)
        .iter_rows(named=True)
    )

    report = CrossSectionReport(
        case_study=case_study,
        label=label,
        split=split,
        source=source,
        expected=want.height,
        delivered=delivered.height,
        achievable=achievable,
        delivered_achievable=delivered_achievable,
        never_scored=tuple(sorted(missing_entities - scored_entities)),
        partially_scored=tuple(sorted(missing_entities & scored_entities)),
        entities_declared=want.get_column("entity").n_unique(),
        per_fold=per_fold,
    )
    if minimum is not None:
        report.raise_if_below(minimum)
    return report


# : 预测集要进入回测，必须覆盖的可预测横截面比例。
# : 模型对收到的数据中 98% 给出了评分，缺口来自预热期或休市日；如果只对
# : 三分之二给出了评分，说明模型漏掉了一整组标的。将它与覆盖完整的同类模型一起排名，
# : 相当于比较两个不同的实验。2026-09-08 对七个案例的实测结果显示，
# : linear、gbm 和 tabular_dl 在每个案例中都达到 100%，因此该阈值不会排除任何
# : 覆盖完整的结果，也没有为了让已知有缺陷的模型族通过而调整过。
BACKTEST_COVERAGE_MINIMUM = 0.98


def feature_panel_keys(case_dir: Path | str) -> pl.DataFrame | None:
    # 中文说明
    # 案例的建模面板提供给模型的所有 ``(entity, session)`` 组合。
    #
    # 这些组合决定了各模型族共同的覆盖上限：如果某个组合有标签却没有对应的特征行，
    # 任何模型都无法给它评分。把这种缺口归到模型头上，会掩盖哪些模型族漏掉了
    # 实际收到的数据行。如果案例没有
    # ``features/financial.parquet``，则返回 ``None``，此时调用方只能以标签为基准
    # 衡量覆盖率。
    #
    # **只使用金融特征面板，不对 ``features/`` 下的各面板取交集。**
    # ``load_modeling_dataset`` 构建数据集时扫描 ``features/financial.parquet``，
    # 以它为左表，与 ``features/model_based.parquet`` 做左连接（见 ``utils/modeling.py`` 中的
    # 两处 ``how="left"`` 连接）。因此，无论模型衍生特征面板中有没有对应行，金融特征面板中的键
    # 都会保留。没有对应行时，模型衍生特征列取空值，各模型族都会填补这些空值。
    # 这些行属于数据集，每个模型族都需要为它们评分。
    #
    # 因此，对两个面板取交集会剔除模型实际收到的键，而且这些键会从分母中扣除：
    # 如果某个模型族漏掉的恰好是
    # ``model_based`` 缺少的那些行，其覆盖率就会显示为完整。以下是 2026-09-09 对已登记面板的实测结果，
    # 最后一列表示取交集时剔除的键占金融特征面板全部键的比例：
    #
    #     案例                            金融特征    model_based   交集           剔除比例
    #     sp500_equity_option_analytics     481,184       480,938        378,789      21.28%
    #     crypto_perps_funding               99,877        98,741         92,125       7.76%
    #     etfs                              404,500       470,662        404,500       0.00%
    #
    # 要查出哪些模型族只对横截面的三分之二给出了评分，就不能用一个比模型族实际收到的
    # 标的范围小 21% 的范围来衡量覆盖率。
    """The ``(entity, session)`` pairs the case study's modeling panel offers a model.

    This is the ceiling the model families share: a pair carrying a label but no feature
    row is one no model was in a position to score, and charging it to the models hides
    the families that lost rows they were given. Returns ``None`` when the case study has
    no ``features/financial.parquet``, which leaves the caller measuring against the
    label alone.

    **The financial panel alone, not an intersection across ``features/``.**
    ``load_modeling_dataset`` builds the dataset by scanning ``features/financial.parquet``
    and LEFT-joining ``features/model_based.parquet`` onto it (``utils/modeling.py``, the
    two ``how="left"`` joins), so a key the financial panel carries survives whether or not
    the model-based panel has a row for it - with null model-based columns, which every
    family imputes. Those rows are in the dataset and every family is asked to score them.

    Intersecting the two panels therefore removes keys the models were handed, and it
    removes them from the DENOMINATOR: a family that dropped exactly the rows
    ``model_based`` lacks reads as complete. Measured 2026-09-09 on the registered panels,
    as the share of financial keys the intersection discards:

        case study                      financial   model_based   intersection   discarded
        sp500_equity_option_analytics     481,184       480,938        378,789      21.28%
        crypto_perps_funding               99,877        98,741         92,125       7.76%
        etfs                              404,500       470,662        404,500       0.00%

    A guard that exists to catch a family scoring two thirds of its cross-section cannot
    be measured against a universe 21% narrower than the one the family was given.
    """
    path = Path(case_dir) / "features" / "financial.parquet"
    if not path.is_file():
        return None
    names = pl.scan_parquet(path).collect_schema().names()
    entity = _first_present(names, _ENTITY_ALIASES)
    time_col = _first_present(names, _TIME_ALIASES)
    if entity is None or time_col is None:
        return None
    offered = (
        pl.scan_parquet(path)
        .select(
            pl.col(entity).cast(pl.String).alias("entity"),
            pl.col(time_col).alias("session"),
        )
        .unique()
        .collect()
    )
    return offered.with_columns(_normalize_time(offered.get_column("session")).alias("session"))
