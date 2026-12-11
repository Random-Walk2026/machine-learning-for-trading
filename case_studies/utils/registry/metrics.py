# 中文说明
# 计算预测和回测指标。
"""Metric computation for predictions and backtests."""

from __future__ import annotations

import logging
import math
from typing import Any

logger = logging.getLogger(__name__)


def compute_prediction_fold_metrics(
    predictions,
    *,
    y_true_col: str = "y_true",
    y_score_col: str = "y_score",
    fold_col: str = "fold_id",
    date_col: str = "timestamp",
    entity_col: str = "symbol",
    task_type: str = "regression",
    class_values: list | None = None,
    eval_col: str | None = None,
    label: str | None = None,
    label_buffer: str | None = None,
    direction_labels=None,
    direction_col: str | None = None,
) -> tuple[dict[str, float], dict[int, dict[str, float]]]:
    # 中文说明
    # 从预测数据框计算标准化指标。
    #
    # 根据给定的 ``task_type`` 决定计算哪些指标。
    #
    # ``label_buffer`` 为案例在 ``setup.yaml`` 中声明的持有期。对日内标签，用它除以预测时间戳的步长来设置 HAC 带宽，因为仅从标签名称看不出重叠的程度。若没有该值，就退回到解析名称来确定预测跨度，这会把以分钟计的标签误读为月度标签。
    #
    # 若 ``task_type="classification"``，必须提供 ``eval_col``，并指向派生该二元或多类别标签所依据的连续收益列。IC 针对连续收益计算；AUC、log_loss、准确率等针对二元 ``y_true_col`` 计算。若对二元标签计算 IC，其数值退化为 ``2·(AUC − 0.5)``，不能解释为与收益的有效 Spearman 秩相关。
    #
    # 返回 (headline_metrics, fold_metrics)：
    # - headline_metrics：跨所有折汇总的指标。
    # - fold_metrics：以 fold_id 为键的逐折细分指标。
    #
    # 评分恒定的折不会产生横截面 IC。汇总指标 ``ic_mean`` / ``ic_std`` / ``ic_t`` / ``pct_positive`` 只基于实际产生 IC 的折计算，``n_folds_ic`` 给出有效折数，可与 ``n_folds`` 对照。若少于两折的 IC 有定义，或折间没有离散度，``ic_t`` 为 None。按折计算的 ``ic_t`` 是诊断量；用于统计推断的是下方在逐日 IC 序列上计算的 ``ic_t_hac`` 及其置信区间。
    #
    # 回归指标：ic、ic_std、rmse、mae、n_entities。
    # 分类指标：ic、ic_std、auc_roc、log_loss、brier_score、accuracy、balanced_accuracy、auc_pr、n_entities。
    """Compute standardized metrics from a predictions DataFrame.

    Uses the provided ``task_type`` to decide which metrics to compute.

    ``label_buffer`` is the holding period the case study declares in ``setup.yaml``.
    Divided by the step of the prediction timestamps, it sets the HAC bandwidth for a
    sub-daily label, whose overlap the label name alone cannot express. Without it the
    horizon falls back to parsing the name, which reads a minute label as a monthly one.

    For ``task_type="classification"``, ``eval_col`` must be provided and must
    name a column holding the continuous return that the binary/categorical
    label was derived from. IC is computed against that continuous return;
    AUC, log_loss, accuracy, etc. are computed against the binary ``y_true_col``.
    Computing IC against a binary label collapses to ``2·(AUC − 0.5)`` and is
    not a valid Spearman rank correlation against returns.

    Returns (headline_metrics, fold_metrics) where:
    - headline_metrics: aggregated across all folds
    - fold_metrics: per-fold breakdown keyed by fold_id

    Folds whose scores are constant produce no cross-sectional IC. Headline
    ``ic_mean`` / ``ic_std`` / ``ic_t`` / ``pct_positive`` are computed over the
    folds that did produce one, and ``n_folds_ic`` reports how many that was
    against ``n_folds``. ``ic_t`` is None when fewer than two folds have a defined
    IC or the folds show no dispersion. The fold-based ``ic_t`` is a diagnostic:
    the inferential statistic is ``ic_t_hac``, computed below on the daily IC
    series with its confidence interval.

    Regression metrics: ic, ic_std, rmse, mae, n_entities
    Classification metrics: ic, ic_std, auc_roc, log_loss, brier_score,
        accuracy, balanced_accuracy, auc_pr, n_entities
    """
    import numpy as np
    import polars as pl
    from ml4t.diagnostic.metrics import (
        compute_auc_uncertainty,
        compute_ic_uncertainty,
        cross_sectional_auc_series,
        cross_sectional_ic,
        cross_sectional_ic_series,
    )

    from case_studies.utils.notebook_contracts import defined_ic
    from utils.modeling import compute_classification_metrics

    if not isinstance(predictions, pl.DataFrame):
        predictions = pl.from_pandas(predictions)

    if class_values is None:
        class_values = []

    is_classification = task_type == "classification"
    if is_classification:
        if not eval_col:
            raise ValueError(
                "compute_prediction_fold_metrics(task_type='classification') requires "
                "eval_col — the continuous return column to compute IC against. "
                "Computing IC vs the binary label is 2·(AUC − 0.5) in disguise."
            )
        if eval_col not in predictions.columns:
            raise KeyError(
                f"eval_col {eval_col!r} not present in predictions DataFrame "
                f"(columns: {predictions.columns}). The caller must materialize the "
                f"continuous-return column on every prediction row before registering."
            )
        ic_target_col = eval_col
    else:
        ic_target_col = y_true_col

    folds = sorted(predictions[fold_col].unique().drop_nulls().to_list())
    fold_results = {}

    for fold_id in folds:
        fold_preds = predictions.filter(pl.col(fold_col) == fold_id)

        # 逐日横截面 IC：直接传入 polars 数据框，避免来回转换为 numpy。
        _entity = entity_col if entity_col and entity_col in fold_preds.columns else None
        ic_result = cross_sectional_ic(
            fold_preds,
            fold_preds,
            pred_col=y_score_col,
            ret_col=ic_target_col,
            date_col=date_col,
            entity_col=_entity,
            method="spearman",
            min_obs=5,
        )

        yt_fold = fold_preds[y_true_col].to_numpy().astype(float)
        yp_fold = fold_preds[y_score_col].to_numpy().astype(float)
        valid_all = ~(np.isnan(yt_fold) | np.isnan(yp_fold))

        fold_m: dict[str, float] = {
            "ic": ic_result["ic_mean"],
            "ic_std": ic_result["ic_std"],
            "n_entities": int(fold_preds[entity_col].n_unique())
            if entity_col in fold_preds.columns
            else 0,
        }

        if not is_classification:
            fold_m["rmse"] = (
                float(np.sqrt(np.mean((yt_fold[valid_all] - yp_fold[valid_all]) ** 2)))
                if valid_all.any()
                else 0.0
            )
            fold_m["mae"] = (
                float(np.mean(np.abs(yt_fold[valid_all] - yp_fold[valid_all])))
                if valid_all.any()
                else 0.0
            )
        else:
            # 分类指标：针对二元 y_true 计算 AUC/log_loss/accuracy。
            cls_m = compute_classification_metrics(yt_fold, yp_fold, class_values)
            # 对多类别有序标签（如 {-1, 0, 1}），compute_classification_metrics 不会直接产生单一的 auc_roc。将类别归并为“上涨与非上涨”来派生该指标，这也是 §6b 对称比较面板自然采用的方向信号。结果以 auc_roc 保存，无论原标签为二元还是 3 类，对称面板都只须查询登记库。
            if len(class_values) > 2 and "auc_roc" not in cls_m:
                from sklearn.metrics import roc_auc_score

                yb01 = (yt_fold[valid_all] > 0).astype(int)
                yp_v = yp_fold[valid_all]
                if 0 < yb01.sum() < len(yb01):
                    cls_m["auc_roc"] = float(roc_auc_score(yb01, yp_v))
            fold_m.update(cls_m)

        fold_results[fold_id] = fold_m

    # 仅对产生了*有定义*的 IC 的折计算汇总指标。
    #
    # 一折内评分恒定时，横截面秩相关没有定义，`cross_sectional_ic` 会为这一折返回 NaN。最初发现问题，是某一 L1 配置在一折中把所有系数收缩到了零。直接使用 `np.mean`/`np.std` 聚合会把 NaN 传到所有汇总值；又因为 `np.nan > 0` 是 False，`ic_t` 的保护判断最终会填入哨兵值 `0.0`。保存的 `ic_t = 0.0` 会被解读为“这个 IC 与零无法区分”，这是一个有含义的结论，而“无法计算”并不等于该结论。因此只汇总有定义的折，用 `n_folds_ic` 计数并列在 `n_folds` 旁以显示覆盖不全，同时对不存在的 t 统计量返回 None（SQL NULL）。
    #
    # `ic_std` 沿用“未定义时记 0.0”的约定。`case_studies/utils/gbm.py` 中的 `_verify_cached_config` 会通过 `float()` 读取存储值，若为 NULL 会抛异常。
    fold_ics = [fm["ic"] for fm in fold_results.values()]
    defined_ics = [float(ic) for ic in fold_ics if ic is not None and np.isfinite(ic)]
    n_ic = len(defined_ics)
    ic_dispersion = float(np.std(defined_ics)) if n_ic > 1 else 0.0
    headline: dict[str, float | str | None] = {
        "ic_mean": float(np.mean(defined_ics)) if n_ic else None,
        "ic_std": ic_dispersion,
        "ic_t": float(np.mean(defined_ics) / (ic_dispersion / np.sqrt(n_ic)))
        if n_ic > 1 and ic_dispersion > 0
        else None,
        "n_folds": len(folds),
        "n_folds_ic": n_ic,
        "pct_positive": float(np.mean([ic > 0 for ic in defined_ics])) if n_ic else None,
        "task_type": "classification" if task_type == "classification" else "regression",
    }

    # 汇总分类指标，即跨折取平均。
    if task_type == "classification":
        cls_metric_names = [
            "auc_roc",
            "auc_pr",
            "log_loss",
            "brier_score",
            "accuracy",
            "balanced_accuracy",
        ]
        for m_name in cls_metric_names:
            vals = [fm[m_name] for fm in fold_results.values() if m_name in fm]
            if vals:
                headline[m_name] = float(np.mean(vals))

    # ---- 按日汇总的不确定性（HAC 与块自助法）-----------------
    # 观测单位是日期。将各折所有样本外日期合并成一个序列，计算 HAC 标准误及平稳块自助法置信区间。`model_analysis` 笔记本使用这些结果报告汇总 IC/AUC 及相应置信区间。
    horizon = horizon_in_observations(
        label_buffer, predictions[date_col] if date_col in predictions.columns else None
    )
    if horizon is None:
        horizon = _infer_horizon_from_label(label)
    _entity = entity_col if entity_col and entity_col in predictions.columns else None

    daily_ic = cross_sectional_ic_series(
        predictions,
        predictions,
        pred_col=y_score_col,
        ret_col=ic_target_col,
        date_col=date_col,
        entity_col=_entity,
        method="spearman",
        min_obs=5,
    )
    defined_daily_ic = defined_ic(daily_ic) if isinstance(daily_ic, pl.DataFrame) else None
    if defined_daily_ic is not None and defined_daily_ic.height >= 3:
        ic_unc = compute_ic_uncertainty(
            defined_daily_ic.select("ic"),
            horizon=int(max(1, horizon)),
            n_boot=1000,
        )
        headline.update(
            {
                "ic_mean_daily": ic_unc["mean_ic"],
                "ic_std_daily": ic_unc["std_ic"],
                "ic_n_days": float(ic_unc["n_days"]),
                "ic_pct_positive": ic_unc["pct_positive"],
                "ic_se_naive": ic_unc["se_naive"],
                "ic_naive_lo": ic_unc["ci_naive_lower"],
                "ic_naive_hi": ic_unc["ci_naive_upper"],
                "ic_se_hac": ic_unc["se_hac"],
                "ic_ci_lo": ic_unc["ci_hac_lower"],
                "ic_ci_hi": ic_unc["ci_hac_upper"],
                "ic_t_hac": ic_unc["t_hac"],
                "ic_p_hac": ic_unc["p_hac"],
                "ic_hac_lag": float(ic_unc["hac_lag"]),
                "ic_boot_lo": ic_unc["ci_boot_lower"],
                "ic_boot_hi": ic_unc["ci_boot_upper"],
                "ic_boot_block": ic_unc["boot_block_size"],
            }
        )

    if is_classification:
        # 标签为二元 0/1 时，计算逐日 AUC 及其不确定性。
        unique_classes = predictions[y_true_col].drop_nulls().unique().sort().to_list()
        if set(int(v) for v in unique_classes) <= {0, 1} and len(unique_classes) == 2:
            daily_auc = cross_sectional_auc_series(
                predictions,
                predictions,
                pred_col=y_score_col,
                label_col=y_true_col,
                date_col=date_col,
                entity_col=_entity,
                min_obs=5,
            )
            if isinstance(daily_auc, pl.DataFrame) and daily_auc.drop_nulls("auc").height >= 3:
                auc_unc = compute_auc_uncertainty(
                    daily_auc.drop_nulls("auc").select("auc"),
                    horizon=int(max(1, horizon)),
                    n_boot=1000,
                )
                headline.update(
                    {
                        "auc_mean_daily": auc_unc["mean_auc"],
                        "auc_std_daily": auc_unc["std_auc"],
                        "auc_n_days": float(auc_unc["n_days"]),
                        "auc_pct_above_null": auc_unc["pct_above_null"],
                        "auc_se_naive": auc_unc["se_naive"],
                        "auc_naive_lo": auc_unc["ci_naive_lower"],
                        "auc_naive_hi": auc_unc["ci_naive_upper"],
                        "auc_se_hac": auc_unc["se_hac"],
                        "auc_ci_lo": auc_unc["ci_hac_lower"],
                        "auc_ci_hi": auc_unc["ci_hac_upper"],
                        "auc_t_hac": auc_unc["t_hac"],
                        "auc_p_hac": auc_unc["p_hac"],
                        "auc_hac_lag": float(auc_unc["hac_lag"]),
                        "auc_boot_lo": auc_unc["ci_boot_lower"],
                        "auc_boot_hi": auc_unc["ci_boot_upper"],
                        "auc_boot_block": auc_unc["boot_block_size"],
                    }
                )

    # 这与上方分类路径对称。对分类模型，使用其标签所基于的连续收益计算 IC；对回归模型，用自身收益派生的方向标签计算 AUC。两个方向的补充评估都是可选的：九个案例中有五个根本没有声明分类标签。两者都不负责选模，选模标准仍是验证回测的夏普比率。
    if not is_classification and direction_labels is not None and direction_col:
        # 这里的失败一律不应中止运行。运行自身的指标已在上方计算，当前只是辅助解读；相邻标签出现意外的模式差异，不应导致整次运行丢失。
        #
        # 但失败必须记录在读者看得到的地方。过去它只会发到 `logger.warning`，进入运行成功后测试框架便删除的 papermill 日志。数据行上的 `direction_label` 却留下 NULL，与“此标签未声明配套方向标签”完全一样，而 `fwd_ret_24h` 在每个模型族中都会合理出现后者。两种相反的含义用了同一表示，掩盖了真实结果：`crypto_perps_funding` 中每次 `deep_learning` 运行都在此因时间单位不匹配而抛异常；修复联接后发现在 21 个显著预测集中有 20 个*低于* 0.5，且置信区间均排除 0.5。
        #
        # 因此在缺失值旁写入原因。成功路径上也显式清除原因，避免已存错误在成因消失后仍残留：能完成计算的行写入明确的 NULL，覆盖前一次尝试留下的内容，无须人工作额外清理。
        try:
            computed = compute_cross_sectional_direction_auc(
                predictions,
                direction_labels,
                y_score_col=y_score_col,
                direction_col=direction_col,
                date_col=date_col,
                entity_col=_entity,
                horizon=int(max(1, horizon)),
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("direction AUC against %s not computed: %s", direction_col, exc)
            # 这段文字是指标行里的诊断信息，所以只保留识别故障所需的类型和首行。polars 模式错误在这之后往往还带有数百字符的数据框细节，那是日志的内容。
            detail = " ".join(str(exc).split())
            headline["direction_label_error"] = f"{type(exc).__name__}: {detail}"[:300]
        else:
            headline.update(computed)
            # 返回空结果是第三种状态，过去它和抛异常一样容易被忽略。联接后数据太少、标签退化，或不足三个日期能定义 AUC 时，本函数主动放弃计算，不抛异常；三者都会留下同样的 NULL。但执行至此表示确实声明并请求了配套方向标签，因此“拒绝计算”与“不存在”是不同结论，值得写入记录。
            headline["direction_label_error"] = (
                None
                if computed
                else (
                    "not computable: fewer than 100 joined rows, a degenerate direction "
                    "label, or fewer than 3 dates carrying a defined AUC"
                )
            )

    return headline, fold_results


# 大小写很重要：`M` 表示月，`min` 表示分钟。混淆二者曾让一个 15 分钟标签的 HAC 带宽变成 314 阶滞后。这里有意不接受单独的 `m`，因为只有这个标记两义并存，且九个案例的声明都没有使用它。拒绝该形式不会带来代价，还能从源头消除歧义。
_SUB_DAILY_UNITS = {
    "min": 60.0,
    "mins": 60.0,
    "minute": 60.0,
    "minutes": 60.0,
    "T": 60.0,
    "h": 3600.0,
    "H": 3600.0,
    "hour": 3600.0,
    "hours": 3600.0,
}


def _duration_seconds(text: str | None) -> float | None:
    # 中文说明
    # 将已声明的时长（如 ``15min``、``60_minute`` 或 ``8H``）解析为秒数。
    #
    # 只能解析日内单位。对于交易日历而言，一天、一周或一个月都没有固定的秒数；避免把它们当成固定时长，正是设置此辅助函数的目的。
    """Seconds in a declared duration such as ``15min``, ``60_minute`` or ``8H``.

    Only sub-daily units resolve. A day, a week or a month has no fixed length in
    seconds on a trading calendar, and treating one as though it did is the mistake
    this helper exists to avoid making.
    """
    if not text:
        return None
    import re

    match = re.fullmatch(r"\s*(\d+)\s*[_-]?\s*([A-Za-z]+)\s*", str(text))
    if match is None:
        return None
    unit = match.group(2)
    seconds = _SUB_DAILY_UNITS.get(unit) or _SUB_DAILY_UNITS.get(unit.lower())
    if seconds is None:
        return None
    return int(match.group(1)) * seconds


def _observation_step_seconds(dates: Any) -> float | None:
    # 中文说明
    # IC 序列中相邻观测的间隔秒数。
    #
    # 每个不同的决策时间戳对应一个 IC，滞后阶数就是以这个序列的步长表示的。应从时间戳本身测量步长，因为它未必与声明相符：nasdaq100 声明每 15 分钟调仓，但登记预测采用的是构造特征时的一分钟网格。
    #
    # 取正间隔的众数。隔夜和周末的交易时段间隔不是网格步长；若将其纳入平均，会抬高步长估计，从而缩小所有由此计算的滞后阶数。
    """Seconds between one observation of the IC series and the next.

    The series is one IC per distinct decision timestamp, so its step is the thing a
    lag count is expressed in. It is measured from the timestamps themselves rather
    than taken from a declaration, because the two need not agree: nasdaq100 declares
    a 15-minute rebalance cadence and registers predictions on the one-minute grid the
    features are built on.

    The modal positive gap, not the mean: an overnight or weekend gap between sessions
    is not a step of the grid, and averaging it in would inflate the step and shrink
    every lag that follows from it.
    """
    import polars as pl

    if dates is None or not isinstance(dates, pl.Series):
        return None
    stamps = dates.drop_nulls().unique().sort()
    if stamps.len() < 3:
        return None
    if stamps.dtype == pl.Date:
        stamps = stamps.cast(pl.Datetime("us"))
    if stamps.dtype.base_type() != pl.Datetime:
        return None
    gaps = stamps.diff().drop_nulls().dt.total_microseconds()
    gaps = gaps.filter(gaps > 0)
    if gaps.is_empty():
        return None
    return float(gaps.mode().min()) / 1e6


def horizon_in_observations(label_buffer: str | None, dates: Any) -> int | None:
    # 中文说明
    # 确定日内标签的持有期覆盖多少个 IC 观测。
    #
    # 仅凭名称无法区分：``fwd_ret_15m`` 是十五分钟，``fwd_ret_1m`` 是一个月，形式却都是一个数值后跟 ``m``。若把前者读作月，就会把十五分钟标签换算为 315，进而设定 HAC 带宽为 314 阶滞后。案例声明的缓冲可以消歧，即 ``15min`` 对 ``1M``。将缓冲时长除以待计算滞后的序列步长，即可得到 ``compute_ic_uncertainty`` 所需的重叠期数。
    #
    # 除非缓冲为日内单位，否则返回 ``None``，把日、周、月标签都留给 :func:`_infer_horizon_from_label`。交易日历中的一天、一周、一个月没有固定秒数；本函数不持有交易日历，无法对它们作同样的除法。
    """How many IC observations a sub-daily label's holding period covers.

    A label name cannot say this. ``fwd_ret_15m`` is fifteen minutes and ``fwd_ret_1m``
    is one month, and both parse as a number followed by ``m``; reading the first as
    months resolved a fifteen-minute label to 315 and set the HAC bandwidth to 314 lags.
    What disambiguates them is the buffer the case study declares - ``15min`` against
    ``1M``. Dividing it by the step of the series the lag count applies to turns a
    duration into the overlap ``compute_ic_uncertainty`` expects.

    Returns ``None`` unless the buffer is sub-daily, which leaves every daily, weekly and
    monthly label to :func:`_infer_horizon_from_label`. A day, a week and a month have no
    fixed length in seconds on a trading calendar, so the same division cannot be made
    for them without a calendar this function does not have.
    """
    buffer_s = _duration_seconds(label_buffer)
    step_s = _observation_step_seconds(dates)
    if buffer_s is None or step_s is None or step_s <= 0:
        return None
    return max(1, math.ceil(buffer_s / step_s))


def _infer_horizon_from_label(label: str | None) -> int:
    # 中文说明
    # 根据标签名，按标签的步长单位解析前瞻收益期限。
    #
    # `fwd_ret_5d` → 5，`fwd_dir_21d` → 21，`fwd_class_1m` → 21，`fwd_carry_8h` → 1（一根 8h K 线）。标签缺失时默认为 1。调用方应始终传入 `label=`，让 HAC 滞后阶数与 horizon-1 相符。
    #
    # 有些实际使用的标签不含 `<number><unit>` 形式的标记。`ret_to_expiry`（标普 500 期权，持有至到期）按 `buffer: 35D` 的设置约有 35 个交易日的重叠；若将它解析为 1，就会在不报错的情况下让 HAC 滞后阶数过低（第 13 章 §13.9 曾出现这一问题）。这里按名称单独解析。遇到*其他*无法解析的标签则发出警告，保守地回退为 1；调用方应在调用处明确传入跨度。
    """Resolve forward-return horizon (in label-step units) from a label name.

    `fwd_ret_5d` -> 5, `fwd_dir_21d` -> 21, `fwd_class_1m` -> 21,
    `fwd_carry_8h` -> 1 (one 8h bar). Defaults to 1 when label is missing.
    Callers should always pass `label=` so the HAC lag matches horizon-1.

    Some deployed labels carry no `<number><unit>` token. `ret_to_expiry`
    (S&P 500 options, hold-to-expiry) overlaps ~35 trading days per its
    `buffer: 35D` setup — resolving it to 1 silently under-lags the HAC
    bandwidth (this was the Ch13 §13.9 exposure). It is resolved by name here.
    Any *other* non-parsing label triggers a warning and a conservative
    fallback of 1; the caller should pass an explicit horizon at the call site.
    """
    if not label:
        return 1
    import re

    s = label.lower()
    # 为名称中不含 <number><unit> 标记的标签按名指定跨度。
    if "to_expiry" in s:
        return 35
    m = re.search(r"(\d+)\s*([dhwm])", s)
    if not m:
        import warnings

        warnings.warn(
            f"_infer_horizon_from_label: label {label!r} has no <number><unit> "
            "token and is not a named horizon; defaulting to horizon=1, which "
            "under-lags the HAC bandwidth for any overlapping label. Pass an "
            "explicit horizon at the call site.",
            stacklevel=2,
        )
        return 1
    n = int(m.group(1))
    unit = m.group(2)
    if unit == "d":
        return n
    if unit == "h":
        return max(1, n // 8)
    if unit == "w":
        return n * 5
    if unit == "m":
        return n * 21
    return n


def compute_backtest_fold_metrics(
    daily_returns,
    case_study_id: str,
    label: str = "",
    *,
    periods_per_year: int = 0,
) -> dict[int, dict[str, float]]:
    # 中文说明
    # 在各折边界处切分日收益，逐折计算回测指标。
    #
    # 使用 setup.yaml 的评估配置确定各折边界，再在各折的收益切片上计算 PortfolioAnalysis 指标。
    #
    # 参数
    # ----------
    # daily_returns : pl.DataFrame
    #     [timestamp, daily_return]，完整的回测收益序列。
    # case_study_id : str
    #     用于加载 setup.yaml 的案例标识。
    # label : str
    #     标签名，例如 "fwd_ret_21d"，用来计算确定折边界所需的标签缓冲。
    # periods_per_year : int
    #     年化因子。若为 0，则根据数据频率自动推断。
    #
    # 返回
    # -------
    # dict[int, dict[str, float]]
    #     {fold_id: {metric: value, ...}, ...}
    """Compute per-fold backtest metrics by slicing daily returns at fold boundaries.

    Uses the evaluation config from setup.yaml to determine fold boundaries,
    then computes PortfolioAnalysis metrics on each fold's return slice.

    Parameters
    ----------
    daily_returns : pl.DataFrame
        [timestamp, daily_return] — full backtest return series.
    case_study_id : str
        Case study identifier for loading setup.yaml.
    label : str
        Label name (e.g., "fwd_ret_21d") — used to compute label buffer
        for fold boundary calculation.
    periods_per_year : int
        Annualization factor. If 0, auto-detected from data frequency.

    Returns
    -------
    dict[int, dict[str, float]]
        {fold_id: {metric: value, ...}, ...}
    """
    import re

    import polars as pl

    from case_studies.utils.backtest_runner import compute_portfolio_metrics
    from case_studies.utils.cv_window import fold_boundaries

    if not isinstance(daily_returns, pl.DataFrame):
        daily_returns = pl.from_pandas(daily_returns)

    # 确定 periods_per_year 时，依次采用 daily_returns 网格声明的惯例、交易所日历、数据的实测频率。三者中只有 `evaluation.periods_per_year` 能区分真正的月度序列（us_firm，12）与按月调仓、每日盯市的策略（etfs，252）。省略该参数的调用方（仓库中为 `BacktestExplorer.backfill_fold_metrics`）会采用与 `run_backtest` 相同的核对逻辑，避免回填时把已抽稀的时间网格仍按声明的日频年化。
    if periods_per_year == 0 or periods_per_year is None:
        try:
            from case_studies.utils.backtest_runner import reconcile_periods_per_year
            from case_studies.utils.uncertainty import periods_per_year_from_setup

            declared = int(periods_per_year_from_setup(case_study_id))
            periods_per_year = (
                reconcile_periods_per_year(declared, daily_returns, case_study=case_study_id)
                if declared
                else 0
            )
        except (KeyError, FileNotFoundError, ImportError):
            periods_per_year = 0
    if periods_per_year == 0 or periods_per_year is None:
        # 尝试根据 setup.yaml 中的配置，通过 exchange_calendars 获取交易日历。
        try:
            from case_studies.utils.backtest_runner import calendar_periods_per_year
            from utils.cv_splits import load_evaluation_config

            eval_cfg = load_evaluation_config(case_study_id)
            calendar = eval_cfg.get("calendar", "NYSE")
            periods_per_year = calendar_periods_per_year(calendar)
        except (KeyError, FileNotFoundError, ImportError):
            # 回退路径：根据数据频率估计。
            n_obs = len(daily_returns)
            if n_obs > 1:
                ts = daily_returns["timestamp"].unique().sort()
                span_days = (
                    (ts[-1] - ts[0]).total_seconds() / 86400
                    if hasattr(ts[-1] - ts[0], "total_seconds")
                    else float(
                        (ts[-1] - ts[0]).cast(pl.Duration("ms")).dt.total_milliseconds() / 86400000
                    )
                )
                span_years = span_days / 365.25
                obs_per_year = n_obs / span_years if span_years > 0.01 else 252
                if obs_per_year > 350:
                    periods_per_year = 365
                elif obs_per_year > 200:
                    periods_per_year = 252
                elif obs_per_year > 40:
                    periods_per_year = 52
                elif obs_per_year > 8:
                    periods_per_year = 12
                else:
                    periods_per_year = max(1, int(obs_per_year))
            else:
                periods_per_year = 252

    # 从标签名推断标签缓冲，例如 "fwd_ret_21d" → "21D"。
    label_buffer = "0D"
    if label:
        m = re.search(r"(\d+)[dD]", label)
        if m:
            label_buffer = f"{m.group(1)}D"
        elif "8h" in label.lower():
            label_buffer = "1D"

    # 从建模数据集推导折边界，与 canonical_window 使用同一来源。避免把只含验证期的 daily_returns 传给前向滚动划分器，因为当 train_size 大于验证窗口长度时将失败，例如在 8Y 验证窗口上设置 10Y 的 train_size。
    splits = fold_boundaries(case_study_id, label)
    if not splits:
        logger.warning(
            "Cannot load fold boundaries for %s/%s — skipping fold metrics", case_study_id, label
        )
        return {}

    fold_results: dict[int, dict[str, float]] = {}

    # 将时间戳转换为 Date，以便按统一类型与折边界比较。
    ts_dtype = daily_returns["timestamp"].dtype
    if ts_dtype != pl.Date:
        daily_returns = daily_returns.with_columns(pl.col("timestamp").cast(pl.Date))

    # 在切分前先从整段序列判断账户何时破产。破产后才开始的一折全部为零，单看这个切片，与策略整个期间没有交易无法区分：在它上面调用 `compute_portfolio_metrics` 会报告 `ruin=0`、夏普比率为 0、没有回撤，仿佛账户已不存在的这段时间表现毫无异常。实际发生破产的那一折能自行识别，之后的各折需要告知此事。
    from case_studies.utils.backtest_runner import first_ruin_index

    ruin_index = first_ruin_index(daily_returns["daily_return"].to_numpy())
    ruin_date = None if ruin_index is None else daily_returns["timestamp"].to_list()[ruin_index]

    for split in splits:
        fold_id = split["fold"]
        val_start = str(split["val_start"])[:10]  # "YYYY-MM-DD"（年-月-日）
        val_end = str(split["val_end"])[:10]

        from datetime import date as date_cls

        start_date = date_cls.fromisoformat(val_start)
        end_date = date_cls.fromisoformat(val_end)

        mask = (daily_returns["timestamp"] >= start_date) & (daily_returns["timestamp"] <= end_date)

        fold_returns = daily_returns.filter(mask)

        if len(fold_returns) < 5:
            logger.debug("Fold %d has only %d returns — skipping", fold_id, len(fold_returns))
            continue

        returns_arr = fold_returns["daily_return"].to_numpy()
        fold_metrics = compute_portfolio_metrics(returns_arr, periods_per_year=periods_per_year)
        if ruin_date is not None and start_date > ruin_date:
            from case_studies.utils.backtest_runner import _apply_ruin_semantics

            # 这一折开始时账户已经破产。应报告破产本身，同时传递其在完整路径上的索引，以使各折记录与总体记录对事件位置说法一致。
            fold_metrics = _apply_ruin_semantics(fold_metrics, ruin_index)

        # 添加交叉验证折的元数据。
        fold_metrics["n_days"] = len(fold_returns)

        fold_results[fold_id] = fold_metrics

    return fold_results


def compute_classification_metrics_from_predictions(
    predictions,
    *,
    y_true_col: str = "actual",
    y_score_col: str = "prediction",
    fold_col: str = "fold",
    eval_col: str | None = None,
    label: str | None = None,
    date_col: str = "timestamp",
    entity_col: str = "symbol",
    class_values: list | None = None,
) -> tuple[dict[str, float], dict[int, dict[str, float]]]:
    # 中文说明
    # 为现有预测数据框计算分类指标（AUC/log_loss/brier/accuracy）。
    #
    # 这是 :func:`compute_prediction_fold_metrics` 的薄包装，固定使用 ``task_type="classification"``；若未提供 ``class_values``，则根据 ``y_true_col`` 的唯一值自动推导。它确保笔记本和回填登记库 AUC 的脚本走同一路径：未来登记分类预测集的训练运行会通过 ``compute_prediction_fold_metrics`` 填入 ``auc_roc``，而对既有预测集的回填则通过本函数填入 ``auc_roc``。两条路径的底层指标函数均为 ``compute_classification_metrics``。
    #
    # 若预测 Parquet 缺失 ``eval_col``（连续收益），无法计算与收益的 IC，仅返回分类指标（AUC/log_loss 等）。汇总 IC 字段用 0.0 / NaN 填充，以保持模式稳定。
    #
    # 返回 (headline_metrics, fold_metrics)。
    """Compute classification metrics (AUC/log_loss/brier/accuracy) for an
    existing predictions DataFrame.

    This is a thin wrapper around :func:`compute_prediction_fold_metrics`
    pinned to ``task_type="classification"`` that auto-derives
    ``class_values`` from the unique values of ``y_true_col`` when not
    provided. It exists so notebooks and the registry-AUC backfill script
    invoke the same code path: a future training run that registers a
    classification pred-set populates ``auc_roc`` via
    ``compute_prediction_fold_metrics``; a backfill of pre-existing
    pred-sets populates ``auc_roc`` via this function — the same metric
    function (``compute_classification_metrics``) underlies both.

    When ``eval_col`` (continuous return) is missing from the predictions
    parquet, IC-vs-returns cannot be computed; only the classification
    metrics (AUC/log_loss/etc.) are returned. The headline IC fields are
    populated as 0.0 / NaN to keep the schema stable.

    Returns (headline_metrics, fold_metrics).
    """
    import polars as pl

    if not isinstance(predictions, pl.DataFrame):
        predictions = pl.from_pandas(predictions)

    if class_values is None:
        class_values = (
            predictions[y_true_col].drop_nulls().unique().sort().cast(pl.Float64).to_list()
        )
        # 当浮点数均为整数值时转成 int（以 float32 存储类别标签时很常见）。这样能保留 `compute_classification_metrics` 所用的 {-1, 0, 1} 三状态次序。
        if all(float(v).is_integer() for v in class_values):
            class_values = [int(v) for v in class_values]

    # 若缺少 eval_col，就退回以 y_true 为 IC 目标。用二元标签计算的 ic 没有实际意义，但上游函数仍可生成分类指标。汇总 IC 将退化为 2*(AUC-0.5)，因此缺少 eval_col 时，下游会丢弃 IC 字段，只保存 AUC 系列指标。
    have_eval = eval_col and eval_col in predictions.columns
    if have_eval:
        return compute_prediction_fold_metrics(
            predictions,
            y_true_col=y_true_col,
            y_score_col=y_score_col,
            fold_col=fold_col,
            date_col=date_col,
            entity_col=entity_col,
            task_type="classification",
            class_values=class_values,
            eval_col=eval_col,
            label=label,
        )

    # 没有 eval_col 时，直接逐折计算分类指标。
    import numpy as np

    from utils.modeling import compute_classification_metrics

    folds = sorted(predictions[fold_col].unique().drop_nulls().to_list())
    fold_results: dict[int, dict[str, float]] = {}
    for fold_id in folds:
        fold_preds = predictions.filter(pl.col(fold_col) == fold_id)
        yt = fold_preds[y_true_col].to_numpy().astype(float)
        yp = fold_preds[y_score_col].to_numpy().astype(float)
        cls_m = compute_classification_metrics(yt, yp, class_values)
        # 对多类别有序标签（例如 {-1, 0, 1}），compute_classification_metrics 不会产生一个统一的 auc_roc。将其归并为“上涨与非上涨”，即 §6b 对称比较面板自然采用的方向信号，据此计算并以 auc_roc 持久化。
        if len(class_values) > 2 and "auc_roc" not in cls_m:
            from sklearn.metrics import roc_auc_score

            valid = np.isfinite(yt) & np.isfinite(yp)
            yb01 = (yt[valid] > 0).astype(int)
            if 0 < yb01.sum() < len(yb01):
                cls_m["auc_roc"] = float(roc_auc_score(yb01, yp[valid]))
        fold_results[fold_id] = cls_m

    # 汇总指标 = 对所有折均已算出的每项指标取跨折平均值。
    headline: dict[str, float] = {"task_type": "classification"}
    if fold_results:
        keys = set().union(*(fm.keys() for fm in fold_results.values()))
        for k in keys:
            vals = [fm[k] for fm in fold_results.values() if k in fm]
            if vals:
                headline[k] = float(np.mean(vals))

    return headline, fold_results


_CLOCK_UNIT_NS = {"ms": 1_000_000, "us": 1_000, "ns": 1}


def _cast_to_label_clock(frame, date_col: str, target):
    # 中文说明
    # 将预测时间戳对齐标签的时间表示；若转换会截断精度，则拒绝。
    #
    # 只处理预测一侧。标签面板是基准，因为 `value_digest` 对时间单位敏感。若以不同单位重写预测数据框，就无法复现其自身规格中记录的 `expected_prediction_keys.digest`，因此 `registry/store.py::_timestamps_as_utc` 只规范化时区、有意保留时间单位。在读取时转换没有额外代价，也不会改变任何已存字节。
    #
    # polars 缩小单位精度时并不提示，因此要在这里检查标签确实无法表示的精度，避免等到联接悄然少匹配若干行后才发现。
    """Put a prediction stamp on the label's clock, refusing a cast that would truncate.

    Only ever applied to the prediction side. The label panel is authoritative because
    `value_digest` is time-unit sensitive: a prediction frame rewritten to a different unit
    no longer reproduces the `expected_prediction_keys.digest` its own spec records, which is
    why `registry/store.py::_timestamps_as_utc` normalised the zone and deliberately left the
    unit. Casting at read time costs nothing and changes no stored bytes.

    A narrowing cast is silent in polars, so precision that the label genuinely cannot hold is
    checked here rather than discovered as a join that quietly matches fewer rows.
    """
    import polars as pl

    source_unit = getattr(frame.schema[date_col], "time_unit", None)
    target_unit = getattr(target, "time_unit", None)
    source_ns = _CLOCK_UNIT_NS.get(source_unit or "", 0)
    target_ns = _CLOCK_UNIT_NS.get(target_unit or "", 0)

    if source_ns and target_ns and source_ns < target_ns:
        remainder = target_ns // source_ns
        lost = frame.select(
            (pl.col(date_col).dt.timestamp(source_unit) % remainder != 0).sum()
        ).item()
        if lost:
            raise ValueError(
                f"cannot put {date_col!r} on the label's clock without losing precision: "
                f"{lost:,} of {frame.height:,} prediction stamps carry sub-{target_unit} "
                f"detail that {target_unit!r} cannot hold. The label panel is the authority "
                "on the decision clock, so this is a producer that is stamping finer than "
                "the panel it is scored against."
            )
    return frame.with_columns(pl.col(date_col).cast(target))


def compute_cross_sectional_direction_auc(
    predictions,
    direction_labels,
    *,
    y_score_col: str = "y_score",
    direction_col: str,
    date_col: str = "timestamp",
    entity_col: str | None = "symbol",
    horizon: int = 1,
    min_obs: int = 5,
    n_boot: int = 1000,
) -> dict[str, float]:
    # 中文说明
    # 按日期计算回归评分相对于配套方向标签的 AUC。
    #
    # 这与 ``compute_prediction_fold_metrics`` 已为分类模型实现的评估方向相对称：分类模型以生成其标签的连续收益计算 IC；此处则以从*本模型的*收益派生的方向标签计算回归模型的 AUC。如此一来，同一预测跨度上的回归模型与分类模型便可在两种指标上对照。
    #
    # **AUC 与 IC 一样，按各日横截面先计算再取平均。** 将所有 ``(entity, date)`` 行合并为一条 ROC 衡量的是另一件事：若某日大部分品种上涨，不论高评分在当天的秩次如何，它都更可能对应正收益。合并计算就会把上涨基准概率的变化当成模型的功劳。对同时存有两者的分类记录实测，在每月横截面较为均衡的 ``us_firm_characteristics`` 中，两者相差不超过 0.0002。到了 ``sp500_equity_option_analytics``，合并计算为 0.5308，而横截面计算为 0.5063；高出 0.5 的幅度分别为 0.0308 和 0.0063，前者夸大为约五倍。
    #
    # 将评分当作排序信号，值越高意味着“越有可能上涨”。多于两个类别时，以 ``> 0`` 将标签合并成上涨与非上涨，这与分类路径对有序面板采用的惯例一致。
    #
    # 返回 ``auc_*`` 指标组，键名与分类路径一致，并用 ``direction_label`` 指明计算所用的配套方向标签。两种任务因此写入相同列，查询方无需知道正在读取哪一种。如果联接结果太小、标签退化，或不足三个日期的 AUC 有定义，则返回 ``{}``；“无法计算”不代表一个数值。
    """AUC of a regression score against the sibling direction label, per date.

    The mirror of what ``compute_prediction_fold_metrics`` already does for a classification
    model, which is scored by IC against the continuous return its label was cut from. Here a
    regression model is scored by AUC against the direction label cut from *its* return, so a
    regression and a classification model on the same horizon can be compared on both metrics.

    **The AUC is cross-sectional, computed within each date and then averaged**, exactly as IC
    is. Pooling every ``(entity, date)`` row into one ROC instead measures something else: on a
    date when most of the cross-section moved up, a high score is more likely to sit on a
    positive outcome whatever its rank within that date, so the pooled figure pays the model
    for the base rate moving. Measured on the classification rows that carry both, the two
    agree to 0.0002 in ``us_firm_characteristics``, whose monthly cross-section is close to
    balanced, and diverge in ``sp500_equity_option_analytics`` to 0.5308 pooled against 0.5063
    cross-sectional - an edge above one half of 0.0308 against 0.0063, five times over.

    The score is used as a ranking signal: higher implies "more likely up". A label with more
    than two levels is collapsed to up against not-up on ``> 0``, which is the same convention
    the classification path already applies to an ordinal panel.

    Returns the ``auc_*`` block keyed exactly as the classification path writes it, plus
    ``direction_label`` naming the sibling it scored against, so both
    task types populate the same columns and a query does not have to know which it is reading.
    Returns ``{}`` when the join is too small, the label is degenerate, or fewer than three
    dates carry a defined AUC - "not computable" is not a value.
    """
    import polars as pl
    from ml4t.diagnostic.metrics import compute_auc_uncertainty, cross_sectional_auc_series

    if not isinstance(predictions, pl.DataFrame):
        predictions = pl.from_pandas(predictions)
    if not isinstance(direction_labels, pl.DataFrame):
        direction_labels = pl.from_pandas(direction_labels)

    join_keys = [date_col] + ([entity_col] if entity_col else [])
    missing = [k for k in (*join_keys, direction_col) if k not in direction_labels.columns]
    if missing:
        raise KeyError(f"direction label frame is missing {missing}")
    if y_score_col not in predictions.columns:
        raise KeyError(f"predictions are missing {y_score_col!r}")

    left = predictions.select([*join_keys, y_score_col])
    right = direction_labels.select([*join_keys, direction_col])
    # 标签 Parquet 以日历日期为键，预测却标记为 `datetime[ms]`，polars 会直接拒绝两者联接，不会自动强制转换。将预测时间戳缩减到日期，避免虚构标签本身没有的精度；这只适用于标签为日频或更低频，而这也正是两者类型会不同的情况。对于日内标签，两侧均为 Datetime，无须做这种转换。
    left_dt, right_dt = left.schema[date_col], right.schema[date_col]
    if left_dt != right_dt:
        if right_dt == pl.Date and left_dt in (
            pl.Datetime,
            *(pl.Datetime(u) for u in ("ms", "us", "ns")),
        ):
            left = left.with_columns(pl.col(date_col).cast(pl.Date))
        elif left_dt == pl.Date:
            right = right.with_columns(pl.col(date_col).cast(pl.Date))
        elif isinstance(left_dt, pl.Datetime) and isinstance(right_dt, pl.Datetime):
            # 仅时间单位或时区不同的两个 Datetime 仍可表示同一时刻。过去正是此情形导致指标完全丢失：`deep_learning` 和 `latent_factors` 通过 `flush_fold_predictions` 写入登记库，其日期来自 numpy 的 `datetime64` 数组，故产物采用 `us`，而标签面板采用 `ms`。七个案例中有 1,548 份产物处在这一单位差异的另一侧。
            #
            # 以标签为准，读取时把预测转换到标签一侧。`value_digest` 对时间单位敏感，重写预测数据框的单位会改变 `computation.expected_prediction_keys.digest`，产物遂无法复现它自身规格记录的摘要。因此 `registry/store.py::_timestamps_as_utc` 修正了时区，并明文说明保留单位不动。只有在读取时才可转换。
            #
            # 这里经检查确认转换无损。在 `crypto_perps_funding` 的全部 200 个 `us` 产物中，没有任何行含小于毫秒的时间分量，缩减到标签单位不会改变任何时刻。如果时间戳确有高于标签的精度，则是另一类问题。下方 `assert_no_precision_loss` 会拒绝这种转换，以免无声截断。
            left = _cast_to_label_clock(left, date_col, right_dt)
        else:
            raise TypeError(
                f"cannot align join key {date_col!r}: predictions are {left_dt}, "
                f"direction label {direction_col!r} is {right_dt}"
            )

    joined = left.join(right, on=join_keys, how="inner")
    # 联接结果为空表示键不匹配；标签不存在则是另一种情况，二者必须区分。`us_firm_characteristics` 的预测记录将实体密集地重编号为 1..2712，而其标签 Parquet 保存真实 permno，因此两边键的类型相同，却没有一个重合值。若安静地返回 `{}`，就会被读作“本案例未声明方向标签”，并不属实。应表明两侧各是什么，由调用方记录。
    if joined.height == 0:
        raise ValueError(
            f"no rows join predictions to {direction_col!r} on {join_keys}: "
            f"{predictions.height:,} prediction rows and {direction_labels.height:,} label "
            f"rows share no key. The prediction entity id is probably not the label's."
        )
    if joined.height < 100:
        return {}

    joined = joined.filter(
        pl.col(y_score_col).is_finite() & pl.col(direction_col).is_not_null()
    ).with_columns((pl.col(direction_col) > 0).cast(pl.Int8).alias("__up"))
    if joined.height < 100:
        return {}
    positives = int(joined.get_column("__up").sum())
    if positives == 0 or positives == joined.height:
        return {}

    daily = cross_sectional_auc_series(
        joined,
        joined,
        pred_col=y_score_col,
        label_col="__up",
        date_col=date_col,
        entity_col=entity_col,
        min_obs=min_obs,
    )
    if not isinstance(daily, pl.DataFrame) or daily.drop_nulls("auc").height < 3:
        return {}

    unc = compute_auc_uncertainty(
        daily.drop_nulls("auc").select("auc"), horizon=int(max(1, horizon)), n_boot=n_boot
    )
    return {
        "auc_mean_daily": unc["mean_auc"],
        "auc_std_daily": unc["std_auc"],
        "auc_n_days": float(unc["n_days"]),
        "auc_pct_above_null": unc["pct_above_null"],
        "auc_se_naive": unc["se_naive"],
        "auc_naive_lo": unc["ci_naive_lower"],
        "auc_naive_hi": unc["ci_naive_upper"],
        "auc_se_hac": unc["se_hac"],
        "auc_ci_lo": unc["ci_hac_lower"],
        "auc_ci_hi": unc["ci_hac_upper"],
        "auc_t_hac": unc["t_hac"],
        "auc_p_hac": unc["p_hac"],
        "auc_hac_lag": float(unc["hac_lag"]),
        "auc_boot_lo": unc["ci_boot_lower"],
        "auc_boot_hi": unc["ci_boot_upper"],
        "auc_boot_block": unc["boot_block_size"],
        "direction_label": direction_col,
    }


def compute_fold_metrics_from_predictions(
    all_predictions,
    best_config: str,
    best_epoch: int,
    date_col: str = "timestamp",
    entity_col: str = "symbol",
    eval_col: str | None = None,
):
    # 中文说明
    # 从已登记的预测表计算逐折横截面 IC。
    #
    # 先筛出最佳的 (config, epoch)，再按 fold_id 分组，返回列为 [fold_id, ic_mean, n_test, n_entities] 的 polars 数据框。
    #
    # deep_learning / tabular_dl / darts_forecasting 运行器用它在交叉验证结束时汇编 fold_metrics 摘要。
    """Compute per-fold cross-sectional IC from a registered predictions table.

    Filters to the best (config, epoch) and groups by fold_id, returning a
    polars DataFrame with [fold_id, ic_mean, n_test, n_entities].

    Used by deep_learning / tabular_dl / darts_forecasting runners to assemble
    a fold_metrics summary at the end of CV.
    """
    import polars as pl
    from ml4t.diagnostic.metrics import cross_sectional_ic

    if all_predictions.height == 0 or best_config is None:
        return pl.DataFrame()

    best_preds = all_predictions.filter(
        (pl.col("config") == best_config) & (pl.col("epoch") == best_epoch)
    )
    if best_preds.height == 0:
        return pl.DataFrame()

    actual_col = eval_col if eval_col and eval_col in best_preds.columns else "y_true"
    rows = []
    for fold_id in sorted(best_preds["fold_id"].unique().to_list()):
        fold_df = best_preds.filter(pl.col("fold_id") == fold_id)
        _entity = entity_col if entity_col and entity_col in fold_df.columns else None
        result = cross_sectional_ic(
            fold_df,
            fold_df,
            pred_col="y_score",
            ret_col=actual_col,
            date_col=date_col,
            entity_col=_entity,
            method="spearman",
            min_obs=5,
        )
        rows.append(
            {
                "fold_id": fold_id,
                "ic_mean": result["ic_mean"],
                "n_test": fold_df.height,
                "n_entities": (
                    fold_df[entity_col].n_unique() if entity_col in fold_df.columns else 0
                ),
            }
        )
    return pl.DataFrame(rows) if rows else pl.DataFrame()
