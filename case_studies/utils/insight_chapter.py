# 中文说明
# 为第11–15章的案例分析笔记本汇总多个案例研究的结果。
#
# 在 `model_analysis` 的单案例辅助函数之上加一层简单封装，用于汇总 N 个案例研究的结果，并提供这些章节使用的绘图函数。
#
# 这些章节对九个案例研究都问同一个问题：哪个配置排名第一，它在各折上的表现如何？因此，流程始终是*只筛选一次，再从结果推导*——`collect_rank1_per_cs` 为每个案例研究选出最佳配置，后续步骤都使用它返回的数据框，以免各自筛选得出不同答案。
#
# 筛选时只比较具有可比性的配置。在三折上评估的配置与在六折上评估的配置，其 IC 不可直接比较。因此，先将候选范围限定为覆盖所有声明折且评估天数相同的配置，再从中选出按日汇总 IC 最高的配置。
#
# 用法::
#
#     from case_studies.utils.insight_chapter import (
#         collect_rank1_per_cs,
#         collect_fold_ic_per_cs,
#         plot_cross_cs_forest,
#     )
#     from case_studies.utils.analytics import CASE_STUDY_IDS
#
#     rank1 = collect_rank1_per_cs(CASE_STUDY_IDS, family="linear")
#     folds = collect_fold_ic_per_cs(rank1)
#     plot_cross_cs_forest(rank1, family="linear",
#                          title="线性模型：各案例研究排名第 1 的配置（主标签）")
"""Cross-case-study aggregation for chapter insight notebooks (Ch11–Ch15).

Wraps the per-case-study helpers in `model_analysis` with a thin "collect across
N case studies" layer plus the plotters the insight chapters draw.

The chapters ask one question of nine case studies: which configuration ranked
first, and how did it behave across folds? So the flow is always *select once,
then derive* — `collect_rank1_per_cs` picks the winning configuration per case
study, and everything else takes that frame rather than running its own
selection and risking a different answer.

Selection compares only what is comparable. A configuration evaluated on three
folds and one evaluated on six do not have comparable ICs, so candidates are
first restricted to those covering every declared fold and the same number of
days; only then does the highest daily-pooled IC win.

Usage::

    from case_studies.utils.insight_chapter import (
        collect_rank1_per_cs,
        collect_fold_ic_per_cs,
        plot_cross_cs_forest,
    )
    from case_studies.utils.analytics import CASE_STUDY_IDS

    rank1 = collect_rank1_per_cs(CASE_STUDY_IDS, family="linear")
    folds = collect_fold_ic_per_cs(rank1)
    plot_cross_cs_forest(rank1, family="linear",
                         title="Linear: rank-1 per case study (primary label)")
"""

from __future__ import annotations

import contextlib
import json
import math
import sqlite3
from collections.abc import Callable, Iterable
from functools import lru_cache

import polars as pl

# ml4t.diagnostic 通过 dlopen 加载 cudart。先加载 torch，使其自带的 CUDA 运行时优先生效。case_studies/utils/model_analysis.py 也采用这一做法。
import torch  # noqa: F401

from case_studies.research.population import retired_prediction_hashes
from case_studies.utils.analytics import PRIMARY_LABELS, SHORT_NAMES
from case_studies.utils.booster_paths import booster_dir
from case_studies.utils.conformal import (
    sizing_conformal_lag,
    walk_forward_conformal_coverage,
)
from case_studies.utils.cv_window import (
    IntradayFoldBoundaryError,
    modeling_fold_boundaries,
)
from case_studies.utils.gbm_importance import top_features_by_gain
from case_studies.utils.registry.specs import declared_fold_count
from utils.paths import get_case_study_dir

LabelResolver = Callable[[str], str | None]


class RegistrySelectionError(ValueError):
    # 中文说明
    # 无法在注册表的候选配置之间进行可比的评估以选出第一名时，抛出此异常。
    """Raised when registry candidates cannot support a comparable rank-one selection."""


class IncomparableFoldGeometryError(RegistrySelectionError):
    # 中文说明
    # 两个候选配置覆盖的折数都达到声明值，但覆盖的折不同时，抛出此异常。
    #
    # 这与“没有候选配置达到声明的折数”不同。后一种情况说明案例研究缺少完整的候选配置，因此可以不将它列入表格。如果两种折组合都达到声明的折数却彼此不一致，就根本无法对该注册表中的候选配置排名，因此所有调用方都会报告此异常，而不会跳过该案例研究。
    """Raised when two candidates each cover the declared fold count, but different folds.

    Distinct from "nothing reaches the declared count", which is a case study with no
    complete candidate and is a reason to leave it out of a table. Two disagreeing
    full-length geometries are a registry that cannot be ranked at all, so every caller
    surfaces it rather than skipping the case study.
    """


def compare_ic_on_shared_timestamps(
    left: pl.DataFrame,
    right: pl.DataFrame,
) -> dict[str, float | int]:
    # 中文说明
    # 取两个 IC 序列中完全匹配的评估时间戳，分别计算各序列在这些时间戳上的均值。
    """Average two IC series over their exact evaluation-timestamp intersection."""
    required = {"date", "ic"}
    for name, frame in (("left", left), ("right", right)):
        missing = required - set(frame.columns)
        if missing:
            raise RegistrySelectionError(f"{name} daily IC is missing {sorted(missing)}")

    def _daily(frame: pl.DataFrame, value_name: str) -> pl.DataFrame:
        return (
            frame.select("date", "ic")
            .drop_nulls()
            .with_columns(pl.col("date").cast(pl.Datetime("ns")))
            .filter(pl.col("ic").is_finite())
            .group_by("date")
            .agg(pl.col("ic").mean().alias(value_name))
        )

    shared = _daily(left, "left_ic").join(_daily(right, "right_ic"), on="date", how="inner")
    if shared.is_empty():
        raise RegistrySelectionError("IC series have no shared evaluation timestamps")
    return {
        "left_ic": float(shared["left_ic"].mean()),
        "right_ic": float(shared["right_ic"].mean()),
        "n_timestamps": shared.height,
    }


def _resolve_label(case_study: str, label_resolver: LabelResolver | None) -> str:
    if label_resolver is None:
        return PRIMARY_LABELS[case_study]
    out = label_resolver(case_study)
    return out if out is not None else PRIMARY_LABELS[case_study]


def select_rank1(
    metrics: pl.DataFrame,
    folds: pl.DataFrame,
    *,
    expected_fold_ids: Iterable[int],
) -> dict:
    # 中文说明
    # 从可比较的配置中选出最佳配置。
    #
    # 候选配置必须为每个声明的折报告有限的 IC 值，且覆盖天数与覆盖天数最多的候选配置相同，才具有可比性。如果候选配置评估所用的折或日期不同，按 IC 排名就会偏向评估窗口短的配置，而非表现更好的模型。
    """Select the best configuration among those that are comparable.

    A candidate is comparable when it reports every declared fold with a finite
    IC and covers the same number of days as the best-covered candidate. Ranking
    IC across candidates that saw different folds or different days would reward
    a short evaluation window rather than a better model.
    """
    metric_columns = {
        "prediction_hash",
        "training_hash",
        "config_name",
        "ic_mean_daily",
        "ic_n_days",
        "ic_se_hac",
        "ic_ci_lo",
        "ic_ci_hi",
        "ic_t_hac",
        "ic_p_hac",
        "ic_hac_lag",
    }
    fold_columns = {"prediction_hash", "fold_id", "ic"}
    missing_metrics = metric_columns - set(metrics.columns)
    missing_folds = fold_columns - set(folds.columns)
    if missing_metrics or missing_folds:
        raise RegistrySelectionError(
            f"missing selection columns: metrics={sorted(missing_metrics)}, "
            f"folds={sorted(missing_folds)}"
        )
    if metrics.is_empty():
        raise RegistrySelectionError("no registry candidates")

    expected = set(expected_fold_ids)
    if not expected:
        raise RegistrySelectionError("expected fold set is empty")

    eligible: list[dict] = []
    finite_columns = [
        "ic_mean_daily",
        "ic_n_days",
        "ic_se_hac",
        "ic_ci_lo",
        "ic_ci_hi",
        "ic_t_hac",
        "ic_p_hac",
        "ic_hac_lag",
    ]
    for row in metrics.iter_rows(named=True):
        prediction_hash = row["prediction_hash"]
        if any(
            row[column] is None or not math.isfinite(float(row[column]))
            for column in finite_columns
        ):
            continue
        if float(row["ic_n_days"]) <= 0:
            continue

        candidate_folds = folds.filter(pl.col("prediction_hash") == prediction_hash)
        fold_ids = candidate_folds["fold_id"].to_list()
        if len(fold_ids) != len(set(fold_ids)) or set(fold_ids) != expected:
            continue
        if any(value is None or not math.isfinite(float(value)) for value in candidate_folds["ic"]):
            continue
        eligible.append(row)

    if not eligible:
        raise RegistrySelectionError("no finite candidate covers every declared fold")
    full_days = max(float(row["ic_n_days"]) for row in eligible)
    comparable = [row for row in eligible if float(row["ic_n_days"]) == full_days]
    return max(comparable, key=lambda row: float(row["ic_mean_daily"]))


def resolve_expected_fold_ids(folds: pl.DataFrame, n_folds: int) -> tuple[int, ...]:
    # 中文说明
    # 从候选配置中确定具备可比性的配置必须报告哪些折 ID。
    #
    # 这只判断同一（案例研究、模型族、标签）组内的候选配置是否可比。至于该组是否覆盖案例研究的整个折网格，则由 `canonical_fold_ids` 判断，并通过所选行的 ``n_folds_canonical`` 和 ``covers_fold_grid`` 两列记录。
    #
    # 目前使用的两种规格格式都没有声明一次运行具体使用了*哪些*折。Identity v3 将折数嵌套在 ``computation.expected_prediction_keys`` 下，v2 格式则将 ``n_folds`` 放在顶层。`declared_fold_count` 可以读取这两种格式，但两者都不含折 ID 列表。过去所有调用方都用 ``range(n_folds)`` 代替该列表，这只在 ID 从零开始连续编号时才正确。现有数据中有一组不符合这一假设：``us_equities_panel/deep_learning/fwd_ret_5d`` 声明使用四折，其全部 30 个预测集报告的折 ID 都是 0、5、10 和 15。结果，所有候选配置都未通过比对，`select_rank1` 因而抛出了异常，而在这些记录出现之前，它曾从该案例研究中成功选出配置。
    #
    # **这些都是标准折 ID。此次运行抽取了部分折，并未重新编号。**
    # ``us_equities_panel/12_dl_weekly`` 设置 ``MAX_FOLDS = 4``，从案例研究的十六个建模折中等间隔抽取四个，并保留各折的标准 ID。因此，在这里比较折数相当于用运行自身来检验自身：运行声明的是它所抽取的子样本大小，自然能通过自己的检验。因此，完整性要对照整个折网格来衡量，不由本函数判定。
    #
    # 折 ID 取自达到声明折数的候选配置：凡恰好报告 ``n_folds`` 个不同折的配置，都必须报告同一组折，筛选时就以这组折为准。报告折数较少的配置仍会被排除，因为评估期越短，评估越容易。同一组内，如果两种折组合都达到声明的折数却彼此不一致，它们也不可比，此时会抛出异常，而不会以出现次数较多的组合为准。
    """The fold ids a comparable candidate has to report, read off the candidates.

    This answers comparability within one (case study, family, label) group and nothing
    else. Whether that group covers the case study's whole fold grid is a different
    question, answered by `canonical_fold_ids` and carried on the selected row as
    ``n_folds_canonical`` and ``covers_fold_grid``.

    Neither live spec shape declares *which* folds a run used. Identity v3 nests a fold
    count under ``computation.expected_prediction_keys`` and the v2 shape carries
    ``n_folds`` at the top level; `declared_fold_count` reads both and there is no
    fold-id list in either. Every caller used to substitute ``range(n_folds)``, which is
    right only where the ids run contiguously from zero, and one live group breaks it:
    ``us_equities_panel/deep_learning/fwd_ret_5d`` declares four folds and all 30 of its
    prediction sets report 0, 5, 10 and 15, so every candidate failed the comparison and
    `select_rank1` raised on a case study it had selected from before those rows existed.

    **Those ids are canonical and the run is a subsample, not a renumbering.**
    ``us_equities_panel/12_dl_weekly`` sets ``MAX_FOLDS = 4`` and takes four of the case
    study's sixteen modelling folds evenly spaced, keeping each one's canonical id. So a
    count comparison is self-referential here: the run declares the size of the subsample
    it chose and passes its own test. That is why completeness is measured against the
    grid instead, and why this function does not decide it.

    The ids come from the candidates that reach the declared count: those reporting
    exactly ``n_folds`` distinct folds must agree on which ones, and the agreed set is
    what the gate compares against. A candidate reporting fewer is still refused - a
    shorter evaluation is an easier one. Two disagreeing full-length geometries in one
    group are not comparable to each other either, so that raises rather than letting the
    more numerous one define the standard.
    """
    if n_folds <= 0:
        raise RegistrySelectionError("n_folds is not declared")
    if folds.is_empty() or "fold_id" not in folds.columns:
        raise RegistrySelectionError("no fold rows to resolve the declared fold ids from")
    per_candidate = (
        folds.select("prediction_hash", "fold_id")
        .unique()
        .group_by("prediction_hash")
        .agg(pl.col("fold_id").sort())
    )
    full_length = {
        tuple(int(fold_id) for fold_id in ids)
        for ids in per_candidate["fold_id"].to_list()
        if len(ids) == n_folds
    }
    if not full_length:
        raise RegistrySelectionError(f"no candidate reports all {n_folds} declared folds")
    if len(full_length) > 1:
        raise IncomparableFoldGeometryError(
            f"candidates disagree on which {n_folds} folds they cover: {sorted(full_length)}"
        )
    return next(iter(full_length))


@lru_cache(maxsize=256)
def canonical_fold_ids(case_study: str, label: str) -> tuple[int, ...] | None:
    # 中文说明
    # 返回该案例研究中指定标签的完整建模折网格，或 ``None``。
    #
    # ``None`` 表示无法在此推导出折网格，只有两种情况会得到这一结果。第一种是折边界包含日内时刻，目前涉及两个日内案例研究。`modeling_fold_boundaries` 将折边界交给 `fold_boundary_date` 处理，后者拒绝包含日内时刻的时间戳，因为“读取该时间戳的区间以日为单位，截断时间戳会移动折边界”。全部 105 个（案例研究、模型族、标签）组中，有 28 个属于这种情况，均来自采用八小时间隔的 `crypto_perps_funding`，以及采用五分钟、十五分钟和六十分钟间隔的 `nasdaq100_microstructure`。第二种是磁盘上没有标签数据，此时 `modeling_fold_boundaries` 直接返回 ``None``。Git 会忽略 `case_studies/*/labels`，而面向读者的资源包仅包含 `run_log/`，因此，下载产物后直接运行案例分析笔记本而不进行训练的读者，会对所有标签得到这一结果，并不限于日内标签。
    #
    # 对调用方而言，两种情况都表示尚未衡量完整性，这与经过衡量后确认某组完整不同。为区分二者，所选行将 ``n_folds_canonical`` 记为空值，而非数值。输出排除清单的程序必须说明有多少个单元格从未经过衡量，否则读者会把“无排除项”理解为“已检查所有单元格”。
    #
    # 配置错误会直接报出。遇到配置偏离预期的情况，例如标签有 Parquet 文件却未声明缓冲区，或其 Parquet 文件既没有 ``timestamp`` 也没有 ``date``，`_derive_modeling_splits` 会有意抛出 `ValueError`。`cv_window` 明确规定此时必须报错。如果在这里捕获该异常，``None`` 就会多出第三种含义，汇总统计时该单元格会被归入专为日内案例研究设置的规则之下，却没有任何提示。
    """The case study's whole modelling fold grid for one label, or ``None``.

    ``None`` means the grid is not derivable here, and there are exactly two ways to get
    it. The first is boundaries carrying a time of day, which today means the two intraday
    case studies: `modeling_fold_boundaries` runs its boundaries through `fold_boundary_date`,
    which refuses a timestamp carrying a time of day - "the spans that read it are daily,
    so truncating it would move the fold". That is 28 of the corpus's 105 (case study,
    family, label) groups, all of them `crypto_perps_funding` at eight-hourly and
    `nasdaq100_microstructure` at five, fifteen and sixty minutes. The second is the label
    surface not being on disk, where `modeling_fold_boundaries` returns ``None`` outright:
    `case_studies/*/labels` is gitignored and the reader bundle ships `run_log/` alone, so
    a reader who downloaded artifacts to run the insight chapters without training gets
    this for every label, not just the intraday ones.

    Both are the same answer to the caller - completeness was not measured, which is not
    the same as a group measured and found complete - and the selected rows keep that apart
    from a measurement by carrying ``n_folds_canonical`` as null rather than as a number.
    A consumer that prints an exclusion list has to say how many cells were never measured,
    or its "none" reads as "every cell was checked".

    A misconfiguration is not swallowed. `_derive_modeling_splits` raises `ValueError`
    deliberately for config drift - a label with a parquet but no declared buffer, or one
    whose parquet carries neither ``timestamp`` nor ``date`` - and `cv_window` states that
    as a loud-fail contract. Caught here it would arrive as a third meaning of ``None`` and
    the cell would sit in a census under the rule written for the intraday case studies with
    nothing printed.
    """
    try:
        boundaries = modeling_fold_boundaries(case_study, label)
    except IntradayFoldBoundaryError:
        return None
    if not boundaries:
        return None
    return tuple(sorted(int(boundary["fold"]) for boundary in boundaries))


def _fold_grid_columns(
    case_study: str, label: str, expected_fold_ids: tuple[int, ...]
) -> dict[str, int | bool | None]:
    # 中文说明
    # 所选候选配置实际评估了该案例研究折网格中的多少个折。
    #
    # 每个选中的行都记录这一信息，以便下游程序在声称覆盖完整时有据可查。`13_dl_time_series/12_case_study_insights` 的预测期限图就必须考虑这一点：它为每个案例研究绘制一条连接不同标签的线，共用“日均 IC”轴。``us_equities_panel/fwd_ret_5d`` 是按周五重采样的面板，仅在十六折中的四折上进行了评估。如果将它与日频 ``fwd_ret_1d`` 的数据点相连，图中就会把两个不同的量画成同一个量随预测期限的变化。
    """How much of the case study's fold grid the selected candidate actually scored.

    Carried on every selected row so a consumer that claims completeness can honour it.
    `13_dl_time_series/12_case_study_insights`'s horizon figure is the one that has to:
    it draws a line per case study across labels against a shared "average daily IC"
    axis, and ``us_equities_panel/fwd_ret_5d`` is a Friday-resampled panel scored on four
    of sixteen folds, so joining it to the daily ``fwd_ret_1d`` point would draw two
    different quantities as one moving with horizon.
    """
    canonical = canonical_fold_ids(case_study, label)
    return {
        "n_folds_scored": len(expected_fold_ids),
        "n_folds_canonical": len(canonical) if canonical is not None else None,
        "covers_fold_grid": (
            None if canonical is None else set(expected_fold_ids) == set(canonical)
        ),
    }


def _raw_primary_candidates(
    case_study: str, family: str, label: str
) -> tuple[pl.DataFrame, pl.DataFrame, int]:
    # 中文说明
    # 指定（案例研究、模型族、标签）组合的候选记录，已剔除停用的版本。
    #
    # 此查询有两项关键处理，直到 2026-09-18 才加入。
    #
    # 查询同时选取 ``auc_*`` 和 ``ic_*`` 列。它们位于 ``prediction_metrics`` 的同一行，各章也都要输出相应的值：第 11 章的表 11.6 有“原生 AUC”列，第 12 章的表 12.4 有“分类器 -> AUC”列。此前查询只列出了全部七个 IC 列，却未列出五个 AUC 列中的任何一个，因此两个笔记本都无法复现本章已发表的表格。
    #
    # 查询会剔除已被重新拟合结果取代的版本。注册表保留每一代版本，因为被取代版本的记录本身也是证据。替代关系记录在上一层的 ``official_populations`` 中，因此直接连接 ``training_runs`` 和 ``prediction_metrics`` 会让历史版本与当前版本一同参与排名。这种错误会造成系统性偏差：旧版本往往*正是因为*样本时间跨度短或覆盖面窄才被重新拟合，而这类样本更容易取得好成绩，因此旧记录的排名容易靠前。2026-09-18 对 ``cme_futures`` 的测量表明，已停用的深度学习版本只覆盖了 38,262 个已声明（实体、交易时段）对中的 27,326 个，即 71.4%，其排名却高于取代它的完整重拟合版本。
    """Candidate rows for one (case study, family, label), retired generations removed.

    Two things about this query are load-bearing and were both absent until 2026-09-18.

    It selects the ``auc_*`` columns beside the ``ic_*`` ones. They sit in the same
    ``prediction_metrics`` row and the chapters print them: Chapter 11's Table 11.6 has a
    "Native AUC" column and Chapter 12's Table 12.4 a "Classifier -> AUC" column, and
    neither notebook could reproduce its own published table because the query named the
    seven IC columns and none of the five AUC ones.

    It drops the generations a refit has retired. A registry keeps every generation - the
    record of what was superseded is evidence - and supersession is recorded one layer up,
    in ``official_populations``, so a reader that joins ``training_runs`` to
    ``prediction_metrics`` directly ranks history along with the present. That is not a
    neutral error: a superseded generation is often the one that was refitted *because* it
    was short or narrow, and a shorter or narrower sample is an easier one, so the stale
    rows run toward the top of the ranking. Measured on ``cme_futures`` 2026-09-18, the
    retired deep-learning generation covers 27,326 of 38,262 declared (entity, session)
    pairs, 71.4%, and outranked the complete refit that replaced it.
    """
    db_path = get_case_study_dir(case_study) / "run_log" / "registry.db"
    if not db_path.exists():
        return pl.DataFrame(), pl.DataFrame(), 0
    uri = f"file:{db_path}?mode=ro"
    with sqlite3.connect(uri, uri=True) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute(
            """
            SELECT p.prediction_hash, t.training_hash, t.family, t.config_name, t.label,
                   p.checkpoint_value, p.checkpoint_kind, t.git_commit, t.spec_json,
                   t.created_at AS training_created_at, pm.computed_at,
                   pm.ic_mean, pm.ic_std, pm.ic_mean_daily, pm.ic_n_days,
                   pm.ic_se_hac, pm.ic_ci_lo, pm.ic_ci_hi, pm.ic_t_hac,
                   pm.ic_p_hac, pm.ic_hac_lag,
                   pm.auc_mean_daily, pm.auc_se_hac, pm.auc_ci_lo, pm.auc_ci_hi,
                   pm.auc_n_days
            FROM training_runs t
            JOIN prediction_sets p ON p.training_hash = t.training_hash
            JOIN prediction_metrics pm ON pm.prediction_hash = p.prediction_hash
            WHERE t.family = ? AND t.label = ? AND p.split = 'validation'
            """,
            (family, label),
        ).fetchall()
        fold_rows = db.execute(
            """
            SELECT p.prediction_hash, fm.fold_id, fm.ic
            FROM training_runs t
            JOIN prediction_sets p ON p.training_hash = t.training_hash
            JOIN fold_metrics fm ON fm.prediction_hash = p.prediction_hash
            WHERE t.family = ? AND t.label = ? AND p.split = 'validation'
            """,
            (family, label),
        ).fetchall()
        retired = retired_prediction_hashes(db)
    rows = [row for row in rows if row["prediction_hash"] not in retired]
    # 折数据框只保留指标数据框中已有的预测集，这与剔除已停用预测集是两个不同的筛选条件。指标查询连接 `prediction_metrics`，折查询则不连接该表。两张表通过不同的调用写入，先调用 `register_prediction_set`，再调用 `register_fold_metrics`。因此，如果预测集的注册过程在两次调用之间中断，或注册时使用 `metrics=None`，它就会有折记录却没有指标记录。这样的预测集无法参与排名，以前却仍会传给 `resolve_expected_fold_ids`。其中只要有一个预测集的折数齐全但编号不同，就会触发 `IncomparableFoldGeometryError`，导致整章因一个 `select_rank1` 根本不可能选中的候选配置而停止运行。之所以在这里统一筛选，是因为接收此数据框的三个收集函数都用它来确定折组合，而此前只有一个会做这项检查。`collect_checkpoint_fold_trajectories` 是第四个需要确定折组合的函数，它不接收此数据框，而是自行查询注册表，并在函数内应用相同的两个筛选条件。
    rankable = {row["prediction_hash"] for row in rows}
    fold_rows = [
        row
        for row in fold_rows
        if row["prediction_hash"] not in retired and row["prediction_hash"] in rankable
    ]
    if not rows:
        return pl.DataFrame(), pl.DataFrame(), 0
    metrics = pl.DataFrame([dict(row) for row in rows], infer_schema_length=None)
    fold_metrics = pl.DataFrame([dict(row) for row in fold_rows], infer_schema_length=None)
    declared_folds = []
    for spec_json in metrics["spec_json"].drop_nulls().to_list():
        with contextlib.suppress(json.JSONDecodeError, TypeError, ValueError):
            value = declared_fold_count(json.loads(spec_json))
            if value > 0:
                declared_folds.append(value)
    return metrics, fold_metrics, max(declared_folds, default=0)


def collect_rank1_per_cs(
    case_studies: Iterable[str],
    family: str,
    label_resolver: LabelResolver | None = None,
) -> pl.DataFrame:
    # 中文说明
    # 各案例研究中按日汇总 IC 排名第一的配置。
    #
    # 如果某个案例研究在注册表中没有该模型族的记录，结果中就不包含该案例研究对应的行，也不会抛出异常。其他所有收集函数都接收此处返回的数据框。
    """Rank-one configuration per case study, by daily-pooled IC.

    A case study with no registry rows for this family is left out of the
    result, so an absent case study shows up as a missing row rather than an
    exception. Every other collector takes the frame this returns.
    """
    rows = []
    for case_study in case_studies:
        label = _resolve_label(case_study, label_resolver)
        metrics, folds, n_folds = _raw_primary_candidates(case_study, family, label)
        if metrics.is_empty():
            continue
        if n_folds <= 0:
            raise RegistrySelectionError(f"{case_study}/{family}/{label}: n_folds is not declared")
        try:
            expected_fold_ids = resolve_expected_fold_ids(folds, n_folds)
            row = select_rank1(metrics, folds, expected_fold_ids=expected_fold_ids)
        except IncomparableFoldGeometryError as exc:
            raise IncomparableFoldGeometryError(f"{case_study}/{family}/{label}: {exc}") from exc
        except RegistrySelectionError as exc:
            raise RegistrySelectionError(f"{case_study}/{family}/{label}: {exc}") from exc
        row.update(
            case_study=case_study,
            short_name=SHORT_NAMES.get(case_study, case_study),
            **_fold_grid_columns(case_study, label, expected_fold_ids),
        )
        rows.append(row)
    return pl.DataFrame(rows, infer_schema_length=None) if rows else pl.DataFrame()


def collect_fold_ic_per_cs(rank1: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # `collect_rank1_per_cs` 所选各配置在每一折上的 IC。
    """Per-fold IC for each configuration `collect_rank1_per_cs` selected."""
    rows = []
    for selected in rank1.iter_rows(named=True):
        db_path = get_case_study_dir(selected["case_study"]) / "run_log" / "registry.db"
        uri = f"file:{db_path}?mode=ro"
        with sqlite3.connect(uri, uri=True) as db:
            db.row_factory = sqlite3.Row
            fold_rows = db.execute(
                """
                SELECT fold_id, ic, ic_std, n_entities, rmse, mae
                FROM fold_metrics WHERE prediction_hash = ? ORDER BY fold_id
                """,
                (selected["prediction_hash"],),
            ).fetchall()
        for fold in fold_rows:
            rows.append(
                {
                    "case_study": selected["case_study"],
                    "short_name": selected["short_name"],
                    "family": selected["family"],
                    "config_name": selected["config_name"],
                    "label": selected["label"],
                    "prediction_hash": selected["prediction_hash"],
                    **dict(fold),
                }
            )
    return pl.DataFrame(rows, infer_schema_length=None) if rows else pl.DataFrame()


def collect_checkpoint_fold_trajectories(rank1: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 每次入选的训练运行在各检查点上逐折计算的 IC。
    """Per-fold IC at every checkpoint of each selected training run."""
    rows = []
    for selected in rank1.iter_rows(named=True):
        spec = json.loads(selected["spec_json"])
        n_folds = declared_fold_count(spec)
        if n_folds <= 0:
            raise RegistrySelectionError(
                f"{selected['case_study']}/{selected['training_hash']}: n_folds is not declared"
            )
        db_path = get_case_study_dir(selected["case_study"]) / "run_log" / "registry.db"
        uri = f"file:{db_path}?mode=ro"
        with sqlite3.connect(uri, uri=True) as db:
            db.row_factory = sqlite3.Row
            # 这里连接 `prediction_metrics` 并滤除已停用的哈希值，原因与 `_raw_primary_candidates` 执行这两项操作相同。这是第四处需要确定折组合的地方。只有折记录而没有指标记录的检查点无法参与排名，却仍可能在这里决定比较标准；同一 `training_hash` 下已停用的版本也有同样的问题。第 13 章选出第一名后立即调用这个收集函数，因此如果缺少这次连接，即使前一个单元格已通过筛选修复，下一单元格仍会中止整章运行，报错称折组合不一致，却没有指出问题出在一条多余的注册记录上。2026-09-19 对全部九个标准注册表的检查表明，没有缺少指标的验证预测集，也没有重复的 (training_hash,
            # checkpoint_value) 组合，因此目前没有数据会触发这一问题。
            checkpoint_rows = db.execute(
                """
                SELECT p.prediction_hash, p.checkpoint_value, fm.fold_id, fm.ic
                FROM prediction_sets p
                JOIN fold_metrics fm ON fm.prediction_hash = p.prediction_hash
                JOIN prediction_metrics pm ON pm.prediction_hash = p.prediction_hash
                WHERE p.training_hash = ? AND p.split = 'validation'
                ORDER BY p.checkpoint_value, fm.fold_id
                """,
                (selected["training_hash"],),
            ).fetchall()
            retired = retired_prediction_hashes(db)
        checkpoint_rows = [r for r in checkpoint_rows if r["prediction_hash"] not in retired]
        checkpoints = pl.DataFrame([dict(row) for row in checkpoint_rows], infer_schema_length=None)
        if checkpoints.is_empty():
            raise RegistrySelectionError(
                f"{selected['case_study']}/{selected['training_hash']}: no checkpoint folds"
            )
        try:
            expected_folds = set(resolve_expected_fold_ids(checkpoints, n_folds))
        except IncomparableFoldGeometryError as exc:
            raise IncomparableFoldGeometryError(
                f"{selected['case_study']}/{selected['training_hash']}: {exc}"
            ) from exc
        except RegistrySelectionError as exc:
            raise RegistrySelectionError(
                f"{selected['case_study']}/{selected['training_hash']}: {exc}"
            ) from exc
        for checkpoint in checkpoints["checkpoint_value"].unique().sort().to_list():
            current = checkpoints.filter(pl.col("checkpoint_value") == checkpoint)
            fold_ids = current["fold_id"].to_list()
            if len(fold_ids) != len(set(fold_ids)) or set(fold_ids) != expected_folds:
                raise RegistrySelectionError(
                    f"{selected['case_study']}/{selected['training_hash']}/{checkpoint}: "
                    "checkpoint fold coverage is incomplete or duplicate"
                )
            if any(value is None or not math.isfinite(float(value)) for value in current["ic"]):
                raise RegistrySelectionError(
                    f"{selected['case_study']}/{selected['training_hash']}/{checkpoint}: "
                    "checkpoint IC is non-finite"
                )
            for row in current.iter_rows(named=True):
                rows.append(
                    {
                        "case_study": selected["case_study"],
                        "short_name": selected["short_name"],
                        "config_name": selected["config_name"],
                        "training_hash": selected["training_hash"],
                        **row,
                    }
                )
    return pl.DataFrame(rows, infer_schema_length=None) if rows else pl.DataFrame()


def conformal_coverage_for_selected_prediction(
    selected: dict,
    *,
    levels: tuple[float, ...] = (0.80, 0.90, 0.95),
    embargo_steps: int | None = None,
) -> pl.DataFrame:
    # 中文说明
    # 针对选定的那一份预测产物，计算仓位配置所用区间宽度的实际覆盖率。
    #
    # 覆盖率使用 `conformal_weighted` 配置仓位时采用的估计器测量。参见 :func:`~case_studies.utils.conformal.walk_forward_conformal_coverage`，其中也说明了为何该数值可用于诊断残差的离散程度，却不能提供覆盖率保证。
    #
    # ``embargo_steps`` 的默认值由 :func:`~case_studies.utils.conformal.sizing_conformal_lag` 根据该行的案例研究和标签确定。
    # 如果所选行含有标签，就从该行读取，否则从训练规格读取。`us_equities_panel/15_model_analysis` 将标签附加到返回的数据框，而未附加到传入的行上，两处所指的标签相同。
    """Realised coverage of the sizing widths, for one exact selected prediction artifact.

    Measured on the estimator `conformal_weighted` allocates with - see
    :func:`~case_studies.utils.conformal.walk_forward_conformal_coverage`, which also states
    why the figure is a diagnostic of residual dispersion rather than a guarantee.

    ``embargo_steps`` defaults to :func:`~case_studies.utils.conformal.sizing_conformal_lag`
    for this row's case study and label.
    The label is taken from the selected row where it carries one and from the training spec
    otherwise - `us_equities_panel/15_model_analysis` attaches it to the returned frame rather
    than to the row it passes, and both know the same label.
    """
    required = {
        "case_study",
        "family",
        "config_name",
        "prediction_hash",
        "spec_json",
    }
    missing = required - set(selected)
    if missing:
        raise RegistrySelectionError(f"selected row missing conformal fields: {sorted(missing)}")

    spec = json.loads(selected["spec_json"])
    n_folds = declared_fold_count(spec)
    if n_folds < 2:
        raise RegistrySelectionError(
            f"{selected['case_study']}/{selected['prediction_hash']}: "
            "conformal coverage requires at least two declared folds"
        )

    prediction_path = (
        get_case_study_dir(selected["case_study"])
        / "run_log"
        / "predictions"
        / selected["prediction_hash"]
        / "predictions.parquet"
    )
    if not prediction_path.exists():
        raise RegistrySelectionError(f"missing prediction artifact: {prediction_path}")
    predictions = pl.read_parquet(prediction_path)
    required_columns = {"timestamp", "y_true", "y_score", "fold_id"}
    legacy_columns = {"actual": "y_true", "prediction": "y_score", "fold": "fold_id"}
    present_legacy = {
        legacy: canonical
        for legacy, canonical in legacy_columns.items()
        if legacy in predictions.columns and canonical not in predictions.columns
    }
    if present_legacy:
        predictions = predictions.rename(present_legacy)
    missing_columns = required_columns - set(predictions.columns)
    if missing_columns:
        raise RegistrySelectionError(
            f"{selected['case_study']}/{selected['prediction_hash']}: "
            f"prediction artifact missing {sorted(missing_columns)}"
        )
    usable = predictions.drop_nulls(required_columns)
    for column in ("y_true", "y_score"):
        usable = usable.filter(pl.col(column).cast(pl.Float64, strict=False).is_finite())
    # 预测产物必须包含规格中声明的每一折。这里核对折数，而不与 ``range(n_folds)`` 比对，因为每次运行都可以自行给折编号。现有的一项参数扫描就是如此：``us_equities_panel/deep_learning/fwd_ret_5d`` 声明使用四折，写入的编号为 0、5、10 和 15。
    #
    # 具体的折组合可以查到：``fold_metrics`` 以 ``prediction_hash`` 为键，记录了此次运行评估的折 ID。这里仅使用折数，因为下游计算完全不依赖 ID 的取值。`walk_forward_widths` 选取 ``fold_id`` 并将其原样传至输出。先后顺序由根据不重复的时间戳构建的 ``step`` 索引决定，因此即使给所有折重新编号，也不会改变任何区间宽度。真正会破坏校准的是缺折，而核对折数就能发现这种情况。
    fold_ids = sorted(usable["fold_id"].unique().to_list())
    if len(fold_ids) != n_folds:
        raise RegistrySelectionError(
            f"{selected['case_study']}/{selected['prediction_hash']}: "
            f"expected {n_folds} declared folds, observed {fold_ids}"
        )
    if embargo_steps is None:
        label = selected.get("label") or spec.get("label")
        if not label:
            raise RegistrySelectionError(
                f"{selected['case_study']}/{selected['prediction_hash']}: neither the selected "
                "row nor its training spec names a label, so no reviewed conformal embargo "
                "can be resolved"
            )
        embargo_steps = sizing_conformal_lag(selected["case_study"], label)
    try:
        coverage_rows = walk_forward_conformal_coverage(
            predictions, levels=levels, embargo_steps=embargo_steps
        )
    except ValueError as error:
        raise RegistrySelectionError(
            f"{selected['case_study']}/{selected['prediction_hash']}: {error}"
        ) from error
    rows = [
        {
            "case_study": selected["case_study"],
            "family": selected["family"],
            "config_name": selected["config_name"],
            "prediction_hash": selected["prediction_hash"],
            **row,
        }
        for row in coverage_rows
    ]
    return pl.DataFrame(rows)


def collect_grid_per_cs(
    case_studies: Iterable[str],
    family: str,
    label_resolver: LabelResolver | None = None,
    config_parser: Callable[[str], dict] | None = None,
) -> pl.DataFrame:
    # 中文说明
    # 各案例研究中每个配置的最佳检查点。
    #
    # `collect_rank1_per_cs` 为每个案例研究保留一行，这里则保留整个配置网格，以便各章展示最佳配置是从怎样的表现分布中选出的。
    """Best checkpoint of every configuration, per case study.

    `collect_rank1_per_cs` keeps one row per case study; this keeps the whole
    grid, so a chapter can show the spread the winner came from.
    """
    rows = []
    for case_study in case_studies:
        label = _resolve_label(case_study, label_resolver)
        metrics, folds, n_folds = _raw_primary_candidates(case_study, family, label)
        if metrics.is_empty() or n_folds <= 0:
            continue
        # 在整个组内统一确定一次折组合。否则，如果某配置下所有候选项的评估期都偏短，该配置就会自行定出标准，并与评估完整的配置一同排名。
        try:
            expected_fold_ids = resolve_expected_fold_ids(folds, n_folds)
        except IncomparableFoldGeometryError as exc:
            raise IncomparableFoldGeometryError(f"{case_study}/{family}/{label}: {exc}") from exc
        except RegistrySelectionError:
            continue
        selected = []
        # `Series.unique` 不保证顺序，因此此前 `dl_grid` 的行顺序及后续所有分组的顺序都取决于这个循环。排序后，数据框的顺序就完全由注册表内容决定。
        for config_name in sorted(metrics["config_name"].unique().to_list()):
            config_metrics = metrics.filter(pl.col("config_name") == config_name)
            try:
                selected.append(
                    select_rank1(config_metrics, folds, expected_fold_ids=expected_fold_ids)
                )
            except RegistrySelectionError:
                continue
        if not selected:
            continue
        full_days = max(float(row["ic_n_days"]) for row in selected)
        # 此结果在循环中保持不变，而且计算有开销，因为需要读取标签 Parquet 文件的时间列。
        grid_columns = _fold_grid_columns(case_study, label, expected_fold_ids)
        for selected_row in selected:
            if float(selected_row["ic_n_days"]) != full_days:
                continue
            row = {
                **selected_row,
                "case_study": case_study,
                "short_name": SHORT_NAMES.get(case_study, case_study),
                **grid_columns,
            }
            if config_parser is not None:
                row.update(config_parser(row["config_name"]))
            rows.append(row)
    return pl.DataFrame(rows, infer_schema_length=None) if rows else pl.DataFrame()


def collect_multi_label_per_cs(
    case_studies: Iterable[str],
    family: str,
    labels: list[str] | Callable[[str], list[str]],
) -> pl.DataFrame:
    # 中文说明
    # 每个案例研究在各标签上排名第一的配置。
    #
    # `labels` 可以是所有案例研究共用的列表。如果各案例研究的标签集不同，也可以传入可调用对象 `case_study -> list[label]`。
    """Rank-one configuration per case study and label.

    `labels` is either one list applied to every case study, or a callable
    `case_study -> list[label]` where the label sets differ.
    """
    rows = []
    for case_study in case_studies:
        case_labels = labels(case_study) if callable(labels) else labels
        for label in case_labels:
            metrics, folds, n_folds = _raw_primary_candidates(case_study, family, label)
            if metrics.is_empty():
                continue
            if n_folds <= 0:
                raise RegistrySelectionError(
                    f"{case_study}/{family}/{label}: n_folds is not declared"
                )
            try:
                expected_fold_ids = resolve_expected_fold_ids(folds, n_folds)
                selected = select_rank1(metrics, folds, expected_fold_ids=expected_fold_ids)
            except IncomparableFoldGeometryError as exc:
                raise IncomparableFoldGeometryError(
                    f"{case_study}/{family}/{label}: {exc}"
                ) from exc
            except RegistrySelectionError as exc:
                raise RegistrySelectionError(f"{case_study}/{family}/{label}: {exc}") from exc
            selected.update(
                case_study=case_study,
                short_name=SHORT_NAMES.get(case_study, case_study),
                **_fold_grid_columns(case_study, label, expected_fold_ids),
            )
            rows.append(selected)
    return pl.DataFrame(rows, infer_schema_length=None) if rows else pl.DataFrame()


def collect_gbm_checkpoint_trajectories(rank1: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 每次入选的 GBM 训练运行的学习曲线。
    """Learning curve for each selected GBM training run."""
    from case_studies.utils.registry import get_training_dir

    frames = []
    for row in rank1.iter_rows(named=True):
        spec = json.loads(row["spec_json"])
        path = get_training_dir(row["case_study"], spec) / "learning_curves.parquet"
        if not path.exists():
            raise RegistrySelectionError(f"missing learning curve for {row['training_hash']}")
        curve = pl.read_parquet(path).filter(pl.col("config") == row["config_name"])
        if curve.is_empty() or "iteration" not in curve.columns:
            raise RegistrySelectionError(f"incomplete learning curve for {row['training_hash']}")
        trajectory = (
            curve.group_by("iteration")
            .agg(
                pl.col("ic_mean").mean().alias("ic_mean"),
                pl.col("ic_std").mean().alias("ic_std"),
            )
            .sort("iteration")
            .with_columns(
                pl.lit(row["case_study"]).alias("case_study"),
                pl.lit(row["short_name"]).alias("short_name"),
                pl.lit(row["config_name"]).alias("config_name"),
                pl.lit(row["training_hash"]).alias("training_hash"),
            )
        )
        frames.append(trajectory)
    return pl.concat(frames, how="diagonal_relaxed") if frames else pl.DataFrame()


def load_gbm_feature_importance(
    case_study: str,
    training_hash: str,
    config_name: str,
    *,
    top_n: int,
    num_iteration: int | None = None,
) -> pl.DataFrame:
    # 中文说明
    # 根据所选 GBM 训练运行的标识，加载其提升模型的特征重要性。
    #
    # 训练时会保存每一轮提升的结果，而配置是在训练轨迹上的某个检查点选出的。将该检查点的轮数作为 `num_iteration` 传入，就会仅用前面相应数量的树计算特征重要性，这些树构成的正是实际选中的模型。保留 None 则读取整个提升模型。
    """Load booster importance from one selected GBM training identity.

    Training saves every boosting round, while a configuration is selected at one
    checkpoint along that trajectory. Pass that checkpoint as `num_iteration` and
    the importance is measured over the first that many trees, which is the model
    the selection actually chose; leave it None to read the whole booster.
    """
    import lightgbm as lgb

    case_dir = get_case_study_dir(case_study)
    run_booster_dir = booster_dir(case_dir, training_hash)
    if run_booster_dir is None:
        return pl.DataFrame()

    rows = []
    for booster_file in sorted(run_booster_dir.glob("*.txt")):
        fold_text = booster_file.stem.split("fold")[-1].lstrip("_")
        with contextlib.suppress(ValueError):
            fold_id = int(fold_text)
            model = lgb.Booster(model_file=str(booster_file))
            if num_iteration is not None and num_iteration < model.num_trees():
                model = lgb.Booster(model_str=model.model_to_string(num_iteration=num_iteration))
            rows.extend(
                {
                    "config_name": config_name,
                    "training_hash": training_hash,
                    "fold_id": fold_id,
                    "feature": feature,
                    "importance": float(importance),
                }
                for feature, importance in zip(
                    model.feature_name(),
                    model.feature_importance(importance_type="gain"),
                    strict=False,
                )
            )
    if not rows:
        return pl.DataFrame()
    result = pl.DataFrame(rows).with_columns(
        fold_max=pl.col("importance").max().over(["config_name", "fold_id"])
    )
    if result.filter(pl.col("fold_max") <= 0).height:
        raise RegistrySelectionError(f"{case_study}/{training_hash}: zero feature importance")
    result = result.with_columns(importance_norm=pl.col("importance") / pl.col("fold_max")).drop(
        "fold_max"
    )
    return result.filter(pl.col("feature").is_in(top_features_by_gain(result, top_n)))


def plot_cross_cs_forest(
    df: pl.DataFrame,
    family: str,
    title: str,
    *,
    sort_by: str = "ic_mean_daily",
    figsize: tuple[float, float] | None = None,
    sig_t: float = 2.0,
):
    # 中文说明
    # 各案例研究排名第 1 的配置的按日汇总 IC ± HAC 95% 置信区间森林图。
    #
    # 标记样式表示 HAC 置信区间是否排除零：
    #   - 实心圆：|t_hac| > sig_t（可与零区分）
    #   - 空心圆：  |t_hac| ≤ sig_t（区间包含零）
    #
    # 纵轴按 `sort_by` 升序排列，因此最大值位于顶部。
    #
    # 返回 (fig, ax)。
    """Forest of rank-1 daily-pooled IC ± HAC 95% CI per case study.

    Marker style encodes whether the HAC CI excludes zero:
      - filled circle: |t_hac| > sig_t (distinguishable from zero)
      - open circle:  |t_hac| ≤ sig_t (overlaps zero)

    Y-axis order is ascending by `sort_by`, so the largest value sits at top.

    Returns (fig, ax).
    """
    import matplotlib.pyplot as plt
    import numpy as np

    from utils.style import COLORS

    if df.is_empty():
        fig, ax = plt.subplots(figsize=(7, 2.5))
        # 显示文字：注册表中没有 `{family}` 的运行记录
        ax.text(0.5, 0.5, f"No {family} runs in registry", ha="center", va="center")
        ax.set_title(title)
        ax.set_axis_off()
        return fig, ax

    d = df.sort(sort_by, descending=False, nulls_last=False).to_pandas()
    n = len(d)
    if figsize is None:
        figsize = (7.5, max(2.5, 0.45 * n + 1.2))
    fig, ax = plt.subplots(figsize=figsize, layout="tight")
    y = np.arange(n)
    ic = d["ic_mean_daily"].to_numpy()
    lo = d["ic_ci_lo"].to_numpy()
    hi = d["ic_ci_hi"].to_numpy()
    t_hac = d["ic_t_hac"].to_numpy() if "ic_t_hac" in d.columns else np.full(n, np.nan)

    ax.errorbar(
        ic,
        y,
        xerr=[ic - lo, hi - ic],
        fmt="none",
        color=COLORS["neutral"],
        lw=1.0,
        capsize=3,
    )
    t_arr = np.asarray(t_hac, dtype=float)
    sig = (np.abs(t_arr) > sig_t) & ~np.isnan(t_arr)
    if sig.any():
        ax.scatter(
            ic[sig],
            y[sig],
            s=60,
            marker="o",
            facecolor=COLORS["blue"],
            edgecolor=COLORS["blue"],
            zorder=3,
            label=f"|t_hac| > {sig_t:g}",
        )
    if (~sig).any():
        ax.scatter(
            ic[~sig],
            y[~sig],
            s=60,
            marker="o",
            facecolor="white",
            edgecolor=COLORS["blue"],
            zorder=3,
            label=f"|t_hac| ≤ {sig_t:g}",
        )

    ax.axvline(0, color=COLORS["neutral"], lw=0.7, linestyle="--")
    ax.set_yticks(y)
    ax.set_yticklabels(d["short_name"].tolist())
    # 显示文字：按日汇总 IC（HAC 95% 置信区间）
    ax.set_xlabel("Daily-pooled IC (HAC 95% CI)")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    if fig.get_layout_engine() is None:
        fig.tight_layout()
    return fig, ax


def plot_per_fold_violin(
    fold_df: pl.DataFrame,
    order: list[str],
    *,
    title: str,
    figsize: tuple[float, float] | None = None,
    jitter_color: str = "#3B82F6",
):
    # 中文说明
    # 用叠加散点的箱线图展示各案例研究的逐折 IC。
    #
    # `fold_df` 必须包含 `short_name` 和 `ic` 列。`order` 指定案例研究的显示顺序（左 → 右）。`fold_df` 中没有的案例研究将被跳过。
    """Box-plus-scatter of per-fold IC across case studies.

    `fold_df` must carry columns `short_name` and `ic`. `order` is the CS
    display order (left → right). CSs absent from `fold_df` are skipped.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    present = [c for c in order if c in fold_df["short_name"].unique().to_list()]
    if not present:
        fig, ax = plt.subplots(figsize=(7, 2.5))
        # 显示文字：没有逐折 IC 数据
        ax.text(0.5, 0.5, "No fold IC data", ha="center", va="center")
        ax.set_axis_off()
        return fig, ax

    if figsize is None:
        figsize = (max(6.5, 1.0 * len(present) + 2), 4.5)
    fig, ax = plt.subplots(figsize=figsize, layout="tight")
    data = [fold_df.filter(pl.col("short_name") == cs)["ic"].to_numpy() for cs in present]
    positions = np.arange(len(present))
    ax.boxplot(data, positions=positions, widths=0.55, showfliers=True)
    for i, arr in enumerate(data):
        if len(arr):
            ax.scatter(np.full(len(arr), i), arr, alpha=0.5, s=14, color=jitter_color)
    ax.axhline(0, color="gray", linewidth=0.7, linestyle="--")
    ax.set_xticks(positions)
    ax.set_xticklabels(present, rotation=30, ha="right")
    # 显示文字：各折的 Spearman IC
    ax.set_ylabel("Per-fold Spearman IC")
    ax.set_title(title)
    if fig.get_layout_engine() is None:
        fig.tight_layout()
    return fig, ax


def _rank1_full_coverage_hash(case_study: str, label: str) -> str | None:
    # 中文说明
    # 未丢弃任何折且日均 IC 最高的线性配置的验证集 prediction_hash。
    #
    # 筛选时会考虑覆盖情况：如果某个配置的拟合路径在某一折上全部归零，该折的 IC 就为 NULL，该配置的日 IC 也就只在较少的天数上汇总。因此，简单地取 ``MAX(ic_mean_daily)``，可能会让只在不可比的子集上评估的配置排在首位。所以，只有 fold_metrics 中各折 IC 均不为 NULL 的配置才参与排名。如果注册表中没有该标签覆盖完整的线性配置记录，则返回 None。
    """Validation prediction_hash of the highest daily-IC linear config with NO dropped fold.

    Selection is coverage-aware: a configuration whose path zeroes out on some
    fold leaves that fold's IC NULL and pools its daily IC over fewer days,
    which can make a naive ``MAX(ic_mean_daily)`` crown a config scored on a
    non-comparable subset. We therefore rank only among configs whose
    fold_metrics carry no NULL IC. Returns None if the registry has no
    full-coverage linear row for that label.
    """
    db_path = get_case_study_dir(case_study) / "run_log" / "registry.db"
    if not db_path.exists():
        return None
    with sqlite3.connect(db_path) as db:
        rows = db.execute(
            """
            SELECT p.prediction_hash, pm.ic_mean_daily, pm.ic_n_days,
                   (SELECT COUNT(*) FROM fold_metrics fm
                    WHERE fm.prediction_hash = p.prediction_hash AND fm.ic IS NULL) AS n_null
            FROM training_runs t
            JOIN prediction_sets p ON p.training_hash = t.training_hash AND p.split = 'validation'
            JOIN prediction_metrics pm ON pm.prediction_hash = p.prediction_hash
            WHERE t.family = 'linear' AND t.label = ? AND pm.ic_mean_daily IS NOT NULL
            """,
            (label,),
        ).fetchall()
    full = [r for r in rows if r[2] is not None and r[3] == 0]
    if not full:
        return None
    max_n_days = max(r[2] for r in full)
    full = [r for r in full if r[2] == max_n_days]
    full.sort(key=lambda r: -r[1])
    return full[0][0]


def plot_rolling_daily_ic(
    case_studies: Iterable[str],
    *,
    window: int = 63,
    label_resolver: LabelResolver | None = None,
    common_window: bool = True,
    title: str = "Persistence of linear ranking signal (rolling daily IC)",
    figsize: tuple[float, float] = (10, 4),
    colors: list[str] | None = None,
    selected_prediction_hashes: dict[str, str] | None = None,
):
    # 中文说明
    # 用日 IC 滚动均值图展示各案例研究中排名第 1 的线性拟合模型的信号持续性。
    #
    # 对每个案例研究，先选取满足覆盖要求、排名第 1 的线性配置（未丢弃任何折且日均 IC 最高），再从 ``daily_metrics.parquet`` 加载其逐日 IC 序列。对同一自然日内重叠的折取 IC 均值，然后绘制 ``window`` 日滚动均值（63 个交易日 ≈ 三个交易月）。
    #
    # 各案例研究的验证窗口不同，只有验证期有重叠时才能共用日历时间轴。设置 ``common_window=True`` 时，各序列会截取至所有输入案例研究的时间跨度交集，因此只应传入窗口有重叠的案例研究（例如在 2016–2023 年间有重叠的 ``etfs`` 和 ``fx_pairs``）。没有日 IC 序列的案例研究将被跳过。
    #
    # 返回 (fig, ax)。
    """Rolling-mean daily-IC persistence chart for the rank-1 linear fit per case study.

    For each case study, take the coverage-aware rank-1 linear configuration
    (highest daily IC with no dropped fold), load its per-day IC series from
    ``daily_metrics.parquet``, average across overlapping folds per calendar
    day, and plot a ``window``-day rolling mean (63 ≈ three trading months).

    Case studies cover different validation windows, so they cannot share a
    calendar axis unless their periods overlap. With ``common_window=True``
    the series are clipped to the intersection of all input case studies'
    spans — pass only case studies whose windows overlap (e.g. ``etfs`` and
    ``fx_pairs`` over 2016–2023). Case studies without a daily-IC series are
    skipped.

    Returns (fig, ax).
    """
    import matplotlib.pyplot as plt

    from case_studies.utils.model_analysis import load_daily_metrics_series

    if colors is None:
        from utils.style import COLORS

        colors = [COLORS["blue"], COLORS["amber"], COLORS["copper"], COLORS["slate"]]

    series: dict[str, pl.DataFrame] = {}
    for cs in case_studies:
        label = _resolve_label(cs, label_resolver)
        h = (
            selected_prediction_hashes.get(cs)
            if selected_prediction_hashes is not None
            else _rank1_full_coverage_hash(cs, label)
        )
        if h is None:
            continue
        d = load_daily_metrics_series(cs, h)
        if d.is_empty() or "date" not in d.columns:
            continue
        roll = (
            d.group_by("date")
            .agg(pl.col("ic").mean())
            .sort("date")
            .with_columns(
                pl.col("ic").rolling_mean(window_size=window, min_periods=window).alias("roll")
            )
            .drop_nulls("roll")
        )
        if not roll.is_empty():
            series[cs] = roll

    fig, ax = plt.subplots(figsize=figsize, layout="tight")
    if not series:
        # 显示文字：没有可用的日 IC 序列
        ax.text(0.5, 0.5, "No daily-IC series available", ha="center", va="center")
        ax.set_axis_off()
        return fig, ax

    lo = max(s["date"].min() for s in series.values()) if common_window else None
    hi = min(s["date"].max() for s in series.values()) if common_window else None
    for idx, (cs, roll) in enumerate(series.items()):
        sub = roll
        if common_window:
            sub = roll.filter((pl.col("date") >= lo) & (pl.col("date") <= hi))
        ax.plot(
            sub["date"].to_numpy(),
            sub["roll"].to_numpy(),
            color=colors[idx % len(colors)],
            linewidth=1.6,
            label=SHORT_NAMES.get(cs, cs),
        )
    from utils.style import COLORS

    ax.axhline(0, color=COLORS["neutral"], linewidth=0.8, linestyle="--")
    # 显示文字：日 IC 的 `{window}` 日滚动均值
    ax.set_ylabel(f"{window}-day rolling daily IC")
    # 显示文字：验证日期
    ax.set_xlabel("Validation date")
    ax.set_title(title)
    ax.legend(loc="upper right", frameon=False)
    if fig.get_layout_engine() is None:
        fig.tight_layout()
    return fig, ax


# 各章案例分析笔记本共用的预测期限 → 交易日数映射。
HORIZON_DAYS: dict[str, float] = {
    "fwd_ret_5m": 5 / (6.5 * 60),
    "fwd_ret_15m": 15 / (6.5 * 60),
    "fwd_ret_60m": 60 / (6.5 * 60),
    "fwd_ret_8h": 1.0 / 3,
    "fwd_ret_24h": 1.0,
    "fwd_ret_1d": 1.0,
    "fwd_ret_5d": 5.0,
    "fwd_ret_10d": 10.0,
    "fwd_ret_21d": 21.0,
    "fwd_ret_1m": 21.0,
    "fwd_ret_3m": 63.0,
    "fwd_ret_1m_win": 21.0,
    "fwd_ret_risk_adj_5d": 5.0,
}


def plot_multi_label_horizon(
    horizon_df: pl.DataFrame,
    *,
    title: str,
    min_labels_per_cs: int = 2,
    figsize: tuple[float, float] = (10, 5),
    palette: list[str] | None = None,
):
    # 中文说明
    # 预测期限分面图，展示各案例研究的按日汇总 IC 随预测期限（以交易日计）的变化。
    #
    # `horizon_df` 必须包含 `short_name`、`label`、`ic_mean_daily`、`ic_ci_lo`、`ic_ci_hi`。如果某个案例研究可映射的预测期限少于 `min_labels_per_cs` 个，图中就不显示该案例研究（这反映的是实际覆盖情况，并非缺陷）。
    """Faceted horizon plot: daily-pooled IC vs trading-day horizon per CS.

    `horizon_df` must carry `short_name`, `label`, `ic_mean_daily`, `ic_ci_lo`,
    `ic_ci_hi`. CSs with fewer than `min_labels_per_cs` mapped horizons are
    omitted from the figure (a coverage fact, not a defect).
    """
    import matplotlib.pyplot as plt

    plot_df = horizon_df.with_columns(
        horizon_days=pl.col("label").replace_strict(HORIZON_DAYS, default=None).cast(pl.Float64),
    ).filter(pl.col("horizon_days").is_not_null())
    multi_cs = (
        plot_df.group_by("short_name")
        .len()
        .filter(pl.col("len") >= min_labels_per_cs)["short_name"]
        .to_list()
    )
    plot_df = plot_df.filter(pl.col("short_name").is_in(multi_cs))
    if plot_df.is_empty():
        fig, ax = plt.subplots(figsize=(7, 2.5))
        # 显示文字：没有覆盖多个预测期限的数据
        ax.text(0.5, 0.5, "No multi-horizon coverage", ha="center", va="center")
        ax.set_axis_off()
        return fig, ax

    fig, ax = plt.subplots(figsize=figsize, layout="tight")
    if palette is None:
        from utils.style import COLORS

        palette = [
            COLORS["blue"],
            COLORS["amber"],
            COLORS["copper"],
            COLORS["positive"],
            COLORS["negative"],
            COLORS["neutral"],
            COLORS["slate"],
            COLORS["amber_light"],
        ]
    cs_sorted = sorted(plot_df["short_name"].unique().to_list())
    markers = ["o", "s", "D", "^", "v", "P", "X", "*"]
    linestyles = ["-", "--", "-.", ":", "-", "--", "-.", ":"]
    for idx, cs in enumerate(cs_sorted):
        # 按 (horizon_days, label) 排序。HORIZON_DAYS 会将多个标签映射到同一个值：fwd_ret_1d 和 fwd_ret_24h 映射到 1.0，fwd_ret_5d 和 fwd_ret_risk_adj_5d 映射到 5.0，fwd_ret_21d、fwd_ret_1m 和 fwd_ret_1m_win 映射到 21.0。因此，如果一个案例研究同时包含一对映射值相同的标签，同一横坐标上就会有两个点，并列时的排序决定折线先连到哪一个。这种并列确实存在：2026-09-19 的检查发现，在 deep_learning 的汇总结果中，SP500 Eq+Opt 同时包含 fwd_ret_5d 和 fwd_ret_risk_adj_5d；在 gbm、linear 和 tabular_dl 的汇总结果中，US Firms 还各有一组并列标签 fwd_ret_1m 和 fwd_ret_1m_win。过去仅按预测期限排序，绘制顺序因而取决于数据框的行序。目前它恰好与显式排序一致，因此固定顺序不会改变任何已提交的图。
        sub = plot_df.filter(pl.col("short_name") == cs).sort(["horizon_days", "label"])
        if sub.height < 2:
            continue
        x = sub["horizon_days"].to_numpy()
        ic = sub["ic_mean_daily"].to_numpy()
        lo = sub["ic_ci_lo"].to_numpy()
        hi = sub["ic_ci_hi"].to_numpy()
        color = palette[idx % len(palette)]
        ax.fill_between(x, lo, hi, color=color, alpha=0.12)
        ax.plot(
            x,
            ic,
            marker=markers[idx % len(markers)],
            linestyle=linestyles[idx % len(linestyles)],
            color=color,
            label=cs,
            linewidth=1.6,
            markersize=6,
            alpha=0.9,
        )
    ax.set_xscale("log")
    # 显示文字：预测期限（交易日，对数刻度）
    ax.set_xlabel("Horizon (trading days, log scale)")
    # 显示文字：按日汇总 IC（HAC 95 % 置信带）
    ax.set_ylabel("Daily-pooled IC (HAC 95 % CI band)")
    ax.axhline(0, color="gray", linewidth=0.7, linestyle="--")
    ax.set_title(title)
    ax.legend(loc="best", frameon=False, fontsize=8, ncol=2)
    if fig.get_layout_engine() is None:
        fig.tight_layout()
    return fig, ax


def parse_gbm_config(config: str) -> dict:
    # 中文说明
    # 将 GBM 的 `config_name` 解析为 profile / loss / leaves / objective_kind。
    #
    # 示例
    # --------
    # >>> parse_gbm_config("leaves_31_huber")
    # {"profile": "leaves_31", "loss": "huber", "leaves": 31, "objective_kind": "regression"}
    # >>> parse_gbm_config("default_binary")
    # {"profile": "default", "loss": "binary", "leaves": None, "objective_kind": "classification"}
    """Decode a GBM `config_name` into profile / loss / leaves / objective_kind.

    Examples
    --------
    >>> parse_gbm_config("leaves_31_huber")
    {"profile": "leaves_31", "loss": "huber", "leaves": 31, "objective_kind": "regression"}
    >>> parse_gbm_config("default_binary")
    {"profile": "default", "loss": "binary", "leaves": None, "objective_kind": "classification"}
    """
    out = {"profile": config, "loss": "unknown", "leaves": None, "objective_kind": "regression"}
    parts = config.rsplit("_", 1)
    if len(parts) == 2 and parts[1] in ("mse", "mae", "huber"):
        out["profile"], out["loss"] = parts
    elif config.endswith("_binary"):
        out["loss"] = "binary"
        out["objective_kind"] = "classification"
        out["profile"] = config.removesuffix("_binary")
    if "leaves_" in out["profile"]:
        with contextlib.suppress(ValueError, IndexError):
            out["leaves"] = int(out["profile"].split("_")[1])
    return out


SYMMETRY_TABLE_SCHEMA: dict[str, pl.DataType] = {
    "short_name": pl.Utf8,
    "reg_label": pl.Utf8,
    "dir_label": pl.Utf8,
    "cls_config": pl.Utf8,
    "cls_score_ic": pl.Float64,
    "cls_score_ic_lo": pl.Float64,
    "cls_score_ic_hi": pl.Float64,
    "cls_score_ic_t": pl.Float64,
    "cls_score_auc": pl.Float64,
    "cls_score_auc_lo": pl.Float64,
    "cls_score_auc_hi": pl.Float64,
    "reg_config": pl.Utf8,
    "reg_score_auc": pl.Float64,
    "n_b": pl.Int64,
    "n_b_days": pl.Int64,
}
"""The columns of the Chapter 11 and 12 symmetry tables, declared once.

A full schema and not ``schema_overrides``: `discover_symmetry_pairs` can legitimately
return nothing - every declared pair skipped, or a registry with no classification runs
for this family - and a frame built from an empty list with partial overrides has no
string columns at all, so selecting ``short_name`` raises ``ColumnNotFoundError`` and the
skip reasons, which on that path are the entire output, never reach the reader.

Shared rather than written out in each notebook because two copies of a column list drift,
and because a test can only pin the contract if there is one thing to pin. Chapter 11
carries ``n_b_days`` and Chapter 12 does not; both tolerate the extra column in an empty
frame, which is cheaper than two schemas.
"""


# 回归标签与用于对其评分的二元方向标签之间的配对关系由程序自动查找，无须在每个绘制交叉评估结果的章节中手动维护一份字面量。手写列表即使少了条目也不会提示：如果从一章的副本中删除 `us_firm_characteristics: [("fwd_ret_1m", "fwd_class_1m")]`，却保留另一章中的条目，那么一章会发布四行，另一章只发布三行，两章却都会报告已覆盖各自列表中的全部条目。手写列表无法指出自身缺少什么，因此这里自动查找配对，并列出跳过的项。


def _binary_label_domain(case_study: str, label: str) -> set[int] | None:
    # 中文说明
    # 返回指定标签数据中的不同取值，文件不存在时返回 None。
    """Distinct values of one label surface, or None when the file is absent."""
    path = get_case_study_dir(case_study) / "labels" / f"{label}.parquet"
    if not path.is_file():
        return None
    values = pl.scan_parquet(path).select(pl.col(label)).unique().collect().to_series().drop_nulls()
    return {int(value) for value in values.to_list()}


def _declared_classification_pairs(case_study: str) -> dict[str, str]:
    # 中文说明
    # ``{direction_label: regression_label}`` 映射，按 ``setup.yaml`` 中的声明确定。
    #
    # 直接从 ``labels.classification_eval_label`` 读取映射，不根据标签名称推断。使用命名规则会在九个案例研究中的两个上出错：加密货币案例将 ``fwd_dir_8h`` 和 ``fwd_dir_8h_3c`` 都映射到 ``fwd_ret_8h``。如果根据回归标签的后缀构造方向标签名，就永远找不到那个三分类标签，也无法报告已跳过它。本函数正是为了避免这一问题。
    """``{direction_label: regression_label}`` as ``setup.yaml`` declares it.

    Read from ``labels.classification_eval_label`` rather than inferred from the label
    names. Two of the nine case studies would be got wrong by a naming rule: crypto maps
    both ``fwd_dir_8h`` and ``fwd_dir_8h_3c`` onto ``fwd_ret_8h``, so a rule that builds
    the direction name from the regression suffix never sees the ternary one and cannot
    report skipping it, which is the failure this whole function exists to avoid.
    """
    import yaml

    setup_path = get_case_study_dir(case_study) / "config" / "setup.yaml"
    if not setup_path.is_file():
        return {}
    with setup_path.open() as handle:
        setup = yaml.safe_load(handle)
    labels = (setup or {}).get("labels") or {}
    declared = labels.get("classification_eval_label") or {}
    return {str(k): str(v) for k, v in declared.items()}


def discover_symmetry_pairs(
    case_studies: Iterable[str], family: str
) -> tuple[dict[str, list[tuple[str, str]]], list[str]]:
    # 中文说明
    # 根据声明，为每个案例研究找出回归标签与二元方向标签的配对。
    #
    # 一对标签须同时满足以下条件才符合要求：``setup.yaml`` 声明了方向标签的 ``classification_eval_label``，该模型族已为两个标签注册验证集预测结果，且方向标签本身的数据取值为二元。三分类方向标签需要使用多分类 AUC，超出了本次比较的范围，因此通过检查标签的实际取值来识别并跳过它，而不是直接从列表中省略它。
    #
    # 返回 ``(pairs, skipped)``。每个已声明但不符合条件的候选配对都会列入 ``skipped``，并注明原因。这样，如果比较未能覆盖全部案例研究，就会说明缺少哪些案例及其原因，而不会只统计实际纳入的案例便报告覆盖完整。
    """Regression and binary-direction label pairs, per case study, from the declaration.

    A pair qualifies when ``setup.yaml`` declares the direction label's
    ``classification_eval_label``, this family has registered validation predictions for
    both labels, and the direction label's own surface is binary. A ternary direction
    label would need a multi-class AUC and is out of scope for this comparison, so it is
    skipped by measuring its domain rather than by being left out of a list.

    Returns ``(pairs, skipped)``. Every declared candidate that does not qualify appears
    in ``skipped`` with its reason, so a comparison that covers fewer case studies than
    the corpus says which ones and why instead of reporting a full count of itself.
    """
    pairs: dict[str, list[tuple[str, str]]] = {}
    skipped: list[str] = []
    for case_study in case_studies:
        declared = _declared_classification_pairs(case_study)
        if not declared:
            continue
        db_path = get_case_study_dir(case_study) / "run_log" / "registry.db"
        if not db_path.is_file():
            continue
        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as db:
            registered = {
                row[0]
                for row in db.execute(
                    "SELECT DISTINCT t.label FROM training_runs t "
                    "JOIN prediction_sets p ON p.training_hash = t.training_hash "
                    "WHERE t.family = ? AND p.split = 'validation'",
                    (family,),
                )
            }
        found: list[tuple[str, str]] = []
        for direction, regression in sorted(declared.items()):
            if direction not in registered or regression not in registered:
                # 该模型族在这里没有对两个标签中的某一个运行模型，这不属于缺陷，无须单列说明。只有当该模型族确实对某个已声明配对的两个标签都运行过模型，配对却仍不符合条件时，才需要列出这一跳过项。
                continue
            domain = _binary_label_domain(case_study, direction)
            if domain is None:
                skipped.append(f"{case_study}/{direction}: no label surface on disk")
            elif not domain.issubset({0, 1}):
                skipped.append(
                    f"{case_study}/{direction}: domain {sorted(domain)} is not binary, "
                    "a multi-class AUC is out of scope here"
                )
            else:
                found.append((regression, direction))
        if found:
            pairs[case_study] = found
    return pairs, skipped
