# 中文说明
# 为每个预测计算用于确定头寸大小的共形区间宽度。
#
# 验证集的宽度遵循 ``walk_forward_v3`` 约定，各折采用同一规则：在时间戳 ``t``，某一实体所用的宽度以该实体在 ``t - h`` 及之前的全部残差校准。其中，``h`` 是以预测数据步数计的**头寸规模校准滞后期**，取自 :func:`sizing_conformal_lag`，绝不直接取自 :data:`HOLDOUT_CONFORMAL_EMBARGO_STEPS`。先前各折的残差和当前折中已经历时段的残差均可用于校准。若某实体的合格残差少于 ``min_calibration_n`` 个，则使用汇总所有实体的合格残差所得的宽度。这样，配置头寸时就不会悄然剔除未经校准的实体，从而改变已选定的标的组合。
#
# ``h`` 在两方面都至关重要。设标签本身的期限为 ``k``，则 ``t'`` 时刻的残差要经过 ``(t', t'+k]`` 才能确定。因此，如果不设滞后期，满足 ``t' + k > t`` 的残差就会把决策之后的信息带入该次头寸规模决策。原先只使用先前各折的规则在每个折的边界都会引入这种信息，并非只在留出集边界如此。设定滞后期后，最早一折也无须全程放弃交易：预热期过后，就能用本折已积累的历史数据校准。对于两折划分，这意味着损失的只是预热期，而非一半评估期。``h`` 取 ``max(1, k)``：其中 ``k`` 排除了尚未实现的残差，下限则排除了当前决策自身的残差，因为无论期限多长，决策时都还无法获得这一残差。
#
# **滞后期不同于留出集隔离期，两张表回答的是不同的问题。**
# :data:`HOLDOUT_CONFORMAL_EMBARGO_STEPS` 记录残差向未来延伸多远，这决定了校准残差是否会跨越验证集与留出集的边界而造成信息泄漏。对于零期限标签，该值为零。确定头寸大小所用的滞后期关注的是选择头寸时已知哪些信息，因此无论期限多长，滞后期都至少为一步。对于期限为一步或更长的所有标签，两者均相等，因此在声明零期限标签之前，一张表就能兼顾两种用途。:func:`sizing_conformal_lag` 说明了其中的理由。
#
# **这里既不承诺覆盖率，也不依赖覆盖率保证。** 分割共形预测的有限样本覆盖率要求校准分数与测试分数具有可交换性，而收益率残差具有异方差性，且依赖于市场状态，因此不满足这一条件。配置器用共形分位数代替波动率估计值，按不确定性的倒数确定头寸大小。下游流程不读取区间或覆盖水平。
#
# 存储位置与 ``predictions.parquet`` 相同，都在同一个预测哈希目录中。
# 写入时按 alpha 值合并：新 alpha 对应的行会追加到已有的 ``conformal_widths.parquet`` 中（相同 alpha 对应的行会被替换），因此一个文件可保存多个 alpha 的结果。无论源文件 predictions.parquet 使用 ``product`` 还是 ``stock_id``，输出都使用 ``symbol`` 作为实体列，与 ``backtest_loaders.load_predictions_for_backtest`` 的列名规范一致。
"""Per-prediction conformal widths for position sizing.

Validation widths follow the ``walk_forward_v3`` contract, which is one rule for
every fold: the width used at timestamp ``t`` for an entity is calibrated on every
residual for that entity at or before ``t - h``, where ``h`` is the **sizing calibration
lag** in prediction data steps - :func:`sizing_conformal_lag`, never
:data:`HOLDOUT_CONFORMAL_EMBARGO_STEPS` directly. Residuals from earlier folds and from the
current fold's own elapsed history are both eligible. An entity with fewer than
``min_calibration_n`` eligible residuals receives a pooled width from every entity's
eligible residuals, so allocation never changes the selected basket by silently dropping an
uncalibrated entity.

``h`` is load-bearing in both directions. Writing the label's own horizon as ``k``, a
residual at ``t'`` realizes over ``(t', t'+k]``, so without a lag one with ``t' + k > t``
carries information from after the decision it sizes - which the prior-fold-only rule this
replaces did at every fold boundary, not just at the holdout. With a lag, the earliest fold
no longer has to abstain: it calibrates on its own elapsed history after a warm-up rather
than sitting out entirely, which on a two-fold split is the difference between forfeiting
half the evaluation period and forfeiting a warm-up. ``h`` is ``max(1, k)``: the ``k`` term
keeps an unrealized residual out, and the floor keeps out the residual of the decision
itself, which no horizon makes available.

**The lag is not the holdout embargo, and the two tables answer different questions.**
:data:`HOLDOUT_CONFORMAL_EMBARGO_STEPS` records how far a residual reaches forward, which is
what decides whether a calibration residual leaks across the validation/holdout boundary; it
is zero for a zero-horizon label. The sizing lag asks what was known when the position was
chosen and is therefore at least one step whatever the horizon. They coincide for every
label with a horizon of a step or more, which is why one table served both until a
zero-horizon label was declared. :func:`sizing_conformal_lag` states the argument.

**No coverage guarantee is claimed or consumed.** Split conformal's finite-sample coverage
requires the calibration and test scores to be exchangeable, and return residuals are
heteroskedastic and regime-dependent, so they are not. What the allocator does with these
widths is inverse-uncertainty sizing with a conformal quantile standing in for a
volatility estimate; nothing downstream reads an interval or a coverage level.

Storage: alongside ``predictions.parquet`` in the same prediction-hash directory.
Writes are alpha-aware: a new alpha is appended to any existing
``conformal_widths.parquet`` (rows for the same alpha are replaced), so the
single artifact can carry multiple alphas. The output always uses ``symbol``
as the entity column (matching ``backtest_loaders.load_predictions_for_backtest``'s
normalization), regardless of whether the source predictions.parquet uses
``product`` or ``stock_id``.
"""

from __future__ import annotations

import copy
import math
import os
import uuid
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from utils.paths import get_case_study_dir

ID_COLS: tuple[str, ...] = ("symbol", "product")

# 旧列名 → 规范列名的重命名映射。旧版预测 Parquet 文件（统一 IC 之前）使用 {fold, prediction, actual}，新版使用 {fold_id, y_score, y_true}。
_LEGACY_RENAME: dict[str, str] = {
    "fold": "fold_id",
    "prediction": "y_score",
    "actual": "y_true",
}

DEFAULT_ALPHA: float = 0.20
DEFAULT_MIN_CALIBRATION_N: int = 30
# `walk_forward_v3` 自提交 `ee67b3b8` 引入以来就要求至少滞后一步。因此，凡标有此版本的数据产物，在校准用于确定某次头寸大小的区间宽度时，都没有用到该次决策自身的残差，无须重新生成。为这一滞后期命名（`sizing_conformal_lag`）后，调用方传入 `label` 时为零期限标签取得的数值发生了变化，已存数据产物的约定所提供的保证仍然相同。只有校准规则本身发生变化才应提升版本号。这样做的代价很高，九个案例研究中所有已存宽度都会失效，每个使用这些宽度的回测也都会改变标识。
CALIBRATION_VERSION: str = "walk_forward_v3"
POOLED_FALLBACK: str = "pooled_prior_oos"

HOLDOUT_CONFORMAL_EMBARGO_STEPS: dict[str, int] = {
    "etfs/fwd_ret_21d": 21,
    "etfs/fwd_ret_5d": 5,
    "cme_futures/fwd_ret_5d": 5,
    "cme_futures/fwd_ret_21d": 21,
    "fx_pairs/fwd_ret_1d": 1,
    "fx_pairs/fwd_ret_5d": 5,
    "fx_pairs/fwd_ret_21d": 21,
    "crypto_perps_funding/fwd_ret_24h": 3,
    "crypto_perps_funding/fwd_ret_8h": 1,
    "crypto_perps_funding/fwd_dir_8h": 1,
    "crypto_perps_funding/fwd_dir_8h_3c": 1,
    # 以分钟计数，因为该面板的时间步长是一分钟。这三项原先取标签期限除以 15 分钟的决策间隔，得到 (1, 4, 1)。预测面板并不遵循这一频率：在已登记的预测集上测量，四个标签各自相邻预测时间戳的间隔众数都是 0:01:00（fwd_ret_15m 的 79,082 个间隔中有 78,829 个，fwd_ret_5m 的 81,612 个中有 81,359 个，fwd_ret_60m 的 67,697 个中有 67,444 个，其余为隔夜或周末间隔）。`compute_conformal_widths` 的文档将 `h` 定义为“以预测数据步数计”的滞后期，并根据该预测文件构建索引。因此，取值为 1 时只隔离了一分钟，而标签向未来延伸了 16 分钟。
    #
    # 各项均取对应标签的 `labels.buffer`，本案例将其设为标签期限再加一根 K 线：入场价采用决策后第一根 K 线的成交量加权平均价（VWAP），因此 t 时刻的标签会用到 t+H+1 时刻的报价。如果只取标签期限，那么在使用宽度时，每个校准残差的最后一根 K 线都还未走完。
    "nasdaq100_microstructure/fwd_ret_15m": 16,
    "nasdaq100_microstructure/fwd_ret_60m": 61,
    "nasdaq100_microstructure/fwd_ret_5m": 6,
    # 该标签已在 labels.variants 中声明，variant_buffers.fwd_dir_15m = 16min。在此表尚未收录它时，已有 18 次登记的训练运行使用了它。
    "nasdaq100_microstructure/fwd_dir_15m": 16,
    "sp500_equity_option_analytics/fwd_ret_5d": 5,
    "sp500_equity_option_analytics/fwd_ret_risk_adj_5d": 5,
    # 本案例声明 conformal_weighted 配置器时，表中加入了以下三项，因为该配置器会为每个已声明的标签确定头寸大小，而非只处理主标签。每项均取 labels.horizons 中对应标签自身的期限，单位为交易日，也是该面板的步长。十个交易日的收益率需要隔离十个交易日，校准残差才不会与留出集重叠。方向标签取相应收益率的符号，因此两者向未来延伸的时间完全相同。
    "sp500_equity_option_analytics/fwd_ret_10d": 10,
    "sp500_equity_option_analytics/fwd_dir_5d": 5,
    "sp500_equity_option_analytics/fwd_dir_10d": 10,
    # ret_to_expiry 没有固定期限：每行代表一个持有至自身到期日的 30 天期平值跨式期权组合，因此交易日 t 的残差要到该合约到期时才能确定，并非统一经过固定步数后就能确定。上限为 labels.buffer = 35D，即筛选允许的最长剩余到期天数（DTE，实测最大值 dte_calendar = 35）。五个日历周恰有 25 个工作日，纽约证券交易所（NYSE）的休市日只会减少其中的交易日数。预测面板中每个标的每个交易日占一行，因此 25 个交易日是紧上界，标签面板上的实测最大值也为 25 步（中位数为 21）。若按中位数设置隔离期，期限最长的四分之一校准残差仍要到留出集窗口内才能确定。
    "sp500_options/ret_to_expiry": 25,
    "us_equities_panel/fwd_ret_5d": 5,
    "us_equities_panel/fwd_ret_1d": 1,
    "us_equities_panel/fwd_ret_21d": 21,
    # 取零，因为标签期限为零。us_firm_characteristics 按取得收益的月份标记每行日期，其 setup.yaml 中的 `labels.horizons` 将三个标签的期限均声明为 `0D`。因此，观测时收益已经实现，没有残差会延伸到留出集窗口内。这些项原先取 1，这并非对该表的保守解读：表里记录的是标签期限，取值超过期限，会为了防范该标签不可能造成的泄漏而丢弃最后一个月的校准数据。
    "us_firm_characteristics/fwd_ret_1m_win": 0,
    "us_firm_characteristics/fwd_ret_1m": 0,
    "us_firm_characteristics/fwd_class_1m": 0,
}


def walk_forward_conformal_coverage(
    predictions: pl.DataFrame,
    *,
    embargo_steps: int,
    levels: tuple[float, ...] = (0.80, 0.90, 0.95),
    min_calibration_n: int = DEFAULT_MIN_CALIBRATION_N,
) -> list[dict[str, float | int]]:
    # 中文说明
    # 在各个名义覆盖水平下，计算用于确定头寸大小的区间宽度的实际覆盖率。
    #
    # 估计器为 :func:`walk_forward_widths`，也是 `conformal_weighted` 配置头寸的依据：按实体分别估计，样本不足时改用汇总估计；校准使用截至 ``t - embargo_steps`` 已知的全部残差，并以 ``interpolation="higher"`` 取分位数。若某次决策的绝对残差不超过配置器为该次决策确定头寸大小时所用宽度的一半，就计为覆盖。
    #
    # 原实现衡量的是另一种估计器，却将结果输出为策略的覆盖率。它汇总所有实体，只计算一个分位数，在最早一折上将其固定，不设隔离期，并使用精确的次序统计量。这些差别中影响最大的是跨实体汇总：将波动率不同的合约汇总后得到的分位数，并不是决定任何单一头寸大小的量。`compute_conformal_weights` 在每个时间戳分别对多头侧和空头侧的 ``1/width`` 归一化，因此只有各实体宽度在横截面上的差异会影响投资组合，而汇总恰好消除了这一维度的差异。
    #
    # ``embargo_steps`` 是以预测数据步数计的校准滞后期，应取 :func:`sizing_conformal_lag` 的返回值，而非留出集隔离表中的值。两者回答的问题不同，在零期限标签上取值也不同。
    #
    # **这是对残差离散程度的诊断，并非覆盖率保证。** 分割共形预测的有限样本覆盖率要求校准分数与测试分数具有可交换性，而收益率残差具有异方差性，且依赖于市场状态。头寸配置流程不读取区间或覆盖水平，宽度在这里代替波动率估计值。
    #
    # 每个覆盖水平返回一行，包含 ``nominal_level``、``empirical_coverage``、``mean_interval_width_frac_std``、``n_test`` 和 ``n_uncalibrated``。最后一项统计未满足预热要求的决策：对于这些决策，配置器会按汇总宽度确定头寸大小，或者根本不配置头寸，任何覆盖率数字都不能描述这些决策的覆盖情况。
    """Realised coverage of the widths that size positions, at each nominal level.

    The estimator is :func:`walk_forward_widths`, the one `conformal_weighted` allocates on:
    per entity with a pooled fallback, calibrated on everything known at ``t - embargo_steps``,
    quantile taken at ``interpolation="higher"``. A decision is covered when its absolute
    residual is inside the half-width the allocator would have sized it with.

    What this replaced measured a different estimator - one pooled quantile over every entity,
    fixed on the earliest fold, no embargo, exact order statistic - and printed it as the
    strategy's coverage. Pooling was the largest of those differences: a pooled quantile over
    contracts with different volatilities is not the quantity that sizes any single position,
    and `compute_conformal_weights` normalizes ``1/width`` within each side at each timestamp,
    so only the cross-sectional dispersion of the per-entity widths reaches the portfolio -
    the axis pooling removes.

    ``embargo_steps`` is the calibration lag in prediction data steps, and it is
    :func:`sizing_conformal_lag`'s answer rather than the holdout table's - the two ask
    different questions and disagree on a zero-horizon label.

    **This is a diagnostic of residual dispersion, not a guarantee.** Split conformal's
    finite-sample coverage requires the calibration and test scores to be exchangeable, and
    return residuals are heteroskedastic and regime-dependent. Nothing in the allocation path
    reads an interval or a coverage level; the width stands in for a volatility estimate.

    Returns one row per level with ``nominal_level``, ``empirical_coverage``,
    ``mean_interval_width_frac_std``, ``n_test`` and ``n_uncalibrated`` - the decisions that
    cleared no warm-up, which are the ones the allocator sizes from a pooled width or not at
    all, and which no coverage figure describes.
    """
    if embargo_steps < 1:
        raise ValueError(
            f"embargo_steps={embargo_steps} would measure a width calibrated on the residual "
            "of the decision it sizes; see sizing_conformal_lag"
        )

    renames = {
        legacy: canonical
        for legacy, canonical in _LEGACY_RENAME.items()
        if legacy in predictions.columns and canonical not in predictions.columns
    }
    if renames:
        predictions = predictions.rename(renames)

    id_col = _detect_id_col(predictions.columns)
    if id_col != "symbol":
        predictions = predictions.rename({id_col: "symbol"})
    id_col = "symbol"

    required = {"timestamp", id_col, "fold_id", "y_true", "y_score"}
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(f"prediction artifact missing {sorted(missing)}")
    predictions = predictions.drop_nulls(required)
    if predictions.is_empty():
        raise ValueError("prediction artifact has no finite predictions")
    for column in ("y_true", "y_score"):
        if not np.isfinite(predictions[column].to_numpy()).all():
            raise ValueError(f"prediction artifact has non-finite {column} values")

    measured = predictions.with_columns(
        abs_resid=(pl.col("y_true") - pl.col("y_score")).abs()
    ).select("timestamp", id_col, "y_true", "abs_resid")

    rows: list[dict[str, float | int]] = []
    for level in levels:
        if not 0 < level < 1:
            raise ValueError(f"invalid conformal level: {level}")
        widths = walk_forward_widths(
            predictions,
            id_col=id_col,
            alpha=1.0 - level,
            min_calibration_n=min_calibration_n,
            embargo_steps=embargo_steps,
            context=f"conformal coverage at level {level}",
        )
        covered = measured.join(
            widths.select("timestamp", id_col, "width"), on=["timestamp", id_col], how="left"
        )
        sized = covered.drop_nulls("width")
        if sized.is_empty():
            raise ValueError(f"no decision at level {level} carries a calibrated width")
        # 以评估这些宽度时所对照的实际结果的标准差作为尺度，使收益率量级不同的交易策略族仍可相互比较。标准差按已确定头寸大小的那些行计算，而非在某个校准窗口内计算，因为这些宽度并非基于同一个窗口校准。
        scale = float(sized["y_true"].std() or 0.0)
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("conformal coverage target scale is invalid")
        rows.append(
            {
                "nominal_level": float(level),
                "empirical_coverage": float(
                    (sized["abs_resid"] <= sized["width"] / 2.0).mean() or 0.0
                ),
                "mean_interval_width_frac_std": float(sized["width"].mean()) / scale,
                "n_test": int(sized.height),
                "n_uncalibrated": int(covered.height - sized.height),
            }
        )
    return rows


def holdout_conformal_embargo_steps(case_study: str, label: str) -> int:
    # 中文说明
    # 返回经核定的标签期限，以预测数据步数计。
    """Return the reviewed label horizon in prediction data steps."""
    key = f"{case_study}/{label}"
    try:
        return HOLDOUT_CONFORMAL_EMBARGO_STEPS[key]
    except KeyError as error:
        raise KeyError(
            f"No conformal holdout embargo is defined for {key}; add a reviewed data-step value"
        ) from error


def sizing_conformal_lag(case_study: str, label: str) -> int:
    # 中文说明
    # 用于确定头寸大小的宽度所必须采用的校准滞后期，以数据步数计。
    #
    # 这与 :data:`HOLDOUT_CONFORMAL_EMBARGO_STEPS` 回答的问题不同。正是因为直接用其中一个值代替另一个值，才把决策自身的残差纳入了该次决策所用的宽度。
    #
    # 该表记录残差**向未来**延伸多远：``t'`` 时刻的残差要经过 ``(t', t'+h]`` 才能确定，因此在验证集与留出集的边界处，满足 ``t' + h > t`` 的残差含有 ``t`` 之后的信息。零期限标签不会延伸到未来，核定的表项为 0。`us_firm_characteristics` 按取得收益的月份标记每行日期，``labels.horizons`` 将其三个标签的期限均声明为 ``0D``。
    #
    # 头寸规模滞后期关注的是选择头寸时哪些信息**已知**，这是另一个问题。赚取 ``t`` 月收益的头寸是在 ``t-1`` 月末选定的，回测将其权重应用于 ``t`` 时刻的 ``y_true``。因此，无论标签期限多长，确定该头寸大小时都还无法获得 ``t`` 时刻的残差。所以，即便留出集隔离期为零，滞后期也至少为一步，其余情况下则等于标签期限。对于期限为一步或更长的所有标签，两者均相等，因此在声明零期限标签之前，一张表就能兼顾两种用途。
    """The calibration lag a width used to size a position must carry, in data steps.

    Not the same question :data:`HOLDOUT_CONFORMAL_EMBARGO_STEPS` answers, and reading one off
    the other is what put a decision's own residual into its width.

    The table records how far a residual reaches **forward**: a residual at ``t'`` resolves over
    ``(t', t'+h]``, so at the validation/holdout boundary a residual with ``t' + h > t`` carries
    information from after ``t``. For a zero-horizon label nothing reaches forward and the
    reviewed entry is 0 - `us_firm_characteristics` dates each row by the month the return was
    earned, and ``labels.horizons`` declares ``0D`` for all three of its labels.

    A sizing lag asks what was **known** when the position was chosen, which is a different
    thing. The position that earns month ``t``'s return was selected at the end of ``t-1``, and
    the backtest applies its weights to ``y_true`` at ``t``; the residual at ``t`` is therefore
    not available to size it, whatever the horizon. So the lag is at least one step even where
    the holdout embargo is zero, and equals the horizon everywhere else - the two coincide for
    every label with a horizon of one step or more, which is why one table served both until a
    zero-horizon label was declared.
    """
    return max(1, holdout_conformal_embargo_steps(case_study, label))


def ensure_conformal_calibration_identity(
    strategy_spec: dict[str, Any],
    *,
    holdout_embargo_steps: int | None = None,
) -> dict[str, Any]:
    # 中文说明
    # 返回一份策略规格，其中的共形头寸配置带有完整标识。
    #
    # 仅在留出集运行中，``holdout_embargo_steps`` 除了写入宽度文件，还应记入这份规格。宽度是回测的输入，而隔离期决定宽度，因此省略隔离期会让两种不同的校准共用同一标识。即使更改隔离期并重新运行，哈希值也不会变化。注册表随后会拒绝覆盖已登记的运行。这一问题会以注册冲突的形式暴露出来，不会悄然产生错误数值。正确的行为是让不同的校准对应不同的哈希值，把隔离期记入规格就能做到这一点。
    #
    # 隔离期记在 ``input_identity`` 下。规格本来就在这里记录回测实际使用、但并非由回测声明的输入的摘要值，例如价格数据框和资金费率。宽度也是这样的输入，而隔离期决定宽度。这里特意不把隔离期写入头寸配置块，因为留出集重放靠这个块来匹配相应的验证运行，两者执行的是同一策略。此前将隔离期写入该块，导致每份留出集规格都与相应验证运行的规格不同，``select_holdout_self_backtest`` 因而无法匹配。也不能将隔离期作为 ``backtest_config`` 中的一个配置节。该模式是封闭的，新增配置节会因名称不在允许范围内而被拒绝。
    #
    # 仅在留出集执行路径上传入该参数。隔离期适用于验证集到留出集的边界，在验证集内部没有意义。将它加入验证规格，会改变所有已登记的共形回测哈希值，只为记录一个对这些回测毫无影响的参数。
    """Return a spec whose conformal allocation carries its full identity.

    ``holdout_embargo_steps`` belongs here rather than only in the widths artifact, and
    only for a holdout run. The widths are an input to the backtest and the embargo decides
    them, so a spec that omits it gives two different calibrations one identity: change the
    embargo, re-run, and the hash does not move. The registry then refuses to overwrite the
    registered run - which is how the state announces itself, and the announcement is a
    conflict rather than a number, so nothing is silently wrong. But the correct behaviour
    is a different hash for a different calibration, which is what recording it gives.

    It is recorded under ``input_identity``, which is where the specification already
    records the digests of things a backtest consumed rather than declared - the price
    frame, the funding rates. The widths are one of those, and the embargo is what decides
    them. It is deliberately not in the allocation block: that block is what a holdout
    replay is matched to its validation carrier by, and the two run the same strategy, so
    putting it there made every holdout spec differ from its own carrier and
    ``select_holdout_self_backtest`` stopped matching. It is not a ``backtest_config``
    section either - that schema is closed, and adding one is rejected by name.

    Pass it only on the holdout path. The embargo applies at the validation-to-holdout
    boundary and has no meaning within validation, so adding it to a validation spec would
    change every registered conformal hash to record something that did not affect it.
    """
    spec = copy.deepcopy(strategy_spec)
    strategy = spec.get("strategy")
    if not isinstance(strategy, dict):
        return spec
    allocation = strategy.get("allocation")
    if not isinstance(allocation, dict) or allocation.get("method") != "conformal_weighted":
        return spec

    requested = allocation.get("calibration_version")
    if requested not in (None, CALIBRATION_VERSION):
        raise ValueError(
            f"Unsupported conformal calibration_version={requested!r}; "
            f"expected {CALIBRATION_VERSION!r}"
        )
    allocation["calibration_version"] = CALIBRATION_VERSION
    allocation.setdefault("min_calibration_n", DEFAULT_MIN_CALIBRATION_N)
    allocation.setdefault("sparse_fallback", POOLED_FALLBACK)
    if holdout_embargo_steps is not None:
        identity = spec.setdefault("input_identity", {})
        identity["conformal_holdout_embargo_steps"] = int(holdout_embargo_steps)
    return spec


def _detect_id_col(columns: list[str]) -> str:
    for c in ID_COLS:
        if c in columns:
            return c
    raise ValueError(
        f"predictions.parquet has no canonical entity column "
        f"(expected one of {ID_COLS}); found {columns}"
    )


def _predictions_dir(
    case_study: str,
    prediction_hash: str,
    *,
    case_dir: Path | None = None,
) -> Path:
    resolved_case_dir = case_dir or get_case_study_dir(case_study)
    return resolved_case_dir / "run_log" / "predictions" / prediction_hash


def _write_widths(
    path: Path,
    new_widths: pl.DataFrame,
    alpha: float,
    *,
    immutable: bool = False,
) -> None:
    # 中文说明
    # 将宽度保存到 ``path``，按 alpha 合并。
    #
    # 如果 ``path`` 已存在，则删除 ``alpha`` 相同的行，并用 ``new_widths`` 替换，保留其他 alpha 对应的行。这样，一个文件就能保存多个 alpha 的结果，符合 ``load_conformal_widths`` 按 ``alpha`` 筛选时的预期。
    """Persist widths to ``path``, merging by alpha.

    If ``path`` already exists, rows with the same ``alpha`` are dropped and
    replaced by ``new_widths``; rows with other alphas are preserved. This
    keeps a single file able to carry multiple alphas, which matches what
    ``load_conformal_widths`` expects when filtering on ``alpha``.
    """
    merged = new_widths
    if path.exists():
        # 允许其他并发工作进程尚未写完文件。并行扫描时，如果两个工作进程都通过 load_conformal_widths() 自动生成宽度，就可能同时写入同一 prediction_hash。若已有文件无法读取，则按“没有历史宽度”处理并覆盖。
        try:
            existing = pl.read_parquet(path)
        except (pl.exceptions.ComputeError, pl.exceptions.NoDataError, OSError, EOFError):
            if immutable:
                raise ValueError(f"locked conformal artifact is unreadable: {path}") from None
            # 并发写入尚未完成时，零字节文件或缺少魔数字节的文件除可能触发 ComputeError 外，还可能触发 NoDataError/OSError。任何无法读取的文件都按“没有历史宽度”处理。
            existing = None
        if existing is not None:
            # 遇到已被取代的文件时，写入程序会将其替换，而不会拒绝写入。下面两处原先都会无条件拒绝写入，并提示调用方先为文件创建快照，再手动删除文件。结果是，每条仍保有过时文件的运行流程都需要人工干预，之后才能使用修正后的校准。2026-08-30，这一问题导致 us_firm_characteristics 的整个共形处理阶段停摆：全部 52 次回测、11 个成本水平中的全部 11 个均受影响，包括规范的第 1 名方案。恢复运行需要手动移动文件十一次。替换旧文件本就是修正校准后的预期结果，因此由写入程序执行。
            #
            # `immutable` 必须保留原有行为：锁定的文件由摘要值固定，悄然重写文件会破坏锁定机制所要维持的摘要绑定。
            legacy = "calibration_version" not in existing.columns
            versions = set() if legacy else set(existing["calibration_version"].unique().to_list())
            superseded = legacy or (versions and versions != {CALIBRATION_VERSION})
            if superseded and immutable:
                raise ValueError(
                    f"locked conformal artifact at {path} holds a superseded calibration "
                    f"{sorted(versions) or 'with no version column'}; it cannot be rewritten "
                    "in place because the lock pins it by digest"
                )
            if superseded:
                existing = None
        if existing is not None:
            # 这里可以直接判断 alpha 浮点值是否相等：写入和读回的类型都是 Float64，比较双方经 Parquet 写入再读回后均逐位不变。
            same_alpha = existing.filter(pl.col("alpha") == alpha)
            if immutable and not same_alpha.is_empty():
                from case_studies.utils.artifact_digest import value_digest

                if value_digest(same_alpha) != value_digest(new_widths):
                    raise ValueError(f"locked conformal artifact conflicts with {path}")
                return
            keep = existing.filter(pl.col("alpha") != alpha)
            merged = pl.concat([keep, new_widths], how="diagonal_relaxed")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        merged.write_parquet(temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _expanding_calibration(frame: pl.DataFrame, *, alpha: float) -> pl.DataFrame:
    # 中文说明
    # 对每个网格步，计算截至该步（含该步）的全部残差的分位数和数量。
    #
    # ``frame`` 中每个不同的 ``step`` 对应一行，记录调用方在该步已经掌握的信息。隔离期由读取此表的 as-of 连接施加，并非在这里施加，因此同一构造方法既适用于单个实体的残差，也适用于汇总后的残差。
    """Per grid step: the quantile and count of every residual up to and including it.

    One row per distinct ``step`` in ``frame``, carrying what a caller standing at that
    step already knows. The embargo is applied by the as-of join that reads this table,
    not here, so the same construction serves the per-entity and the pooled pool.
    """
    ordered = frame.sort("step")
    window = max(ordered.height, 1)
    return (
        ordered.with_columns(
            cal_q=pl.col("abs_resid").rolling_quantile(
                quantile=1.0 - alpha,
                window_size=window,
                min_samples=1,
                interpolation="higher",
            ),
            cal_n=pl.int_range(1, pl.len() + 1, dtype=pl.UInt32),
        )
        .group_by("step", maintain_order=True)
        .agg(cal_q=pl.col("cal_q").last(), cal_n=pl.col("cal_n").last())
        .with_columns(pl.col("step").cast(pl.Int64))
    )


def walk_forward_widths(
    preds: pl.DataFrame,
    *,
    id_col: str,
    alpha: float,
    min_calibration_n: int,
    embargo_steps: int,
    context: str,
) -> pl.DataFrame:
    # 中文说明
    # 计算 ``walk_forward_v3`` 规则能够校准的每个（时间戳，实体）组合的宽度。
    #
    # ``preds`` 使用规范列名，``id_col`` 指定其中的实体列。从磁盘读取预测文件、检查数据和重命名列均由调用方负责。将宽度计算独立出来后，笔记本输出的覆盖率便可根据这些宽度衡量，无须另建一个遵循不同规则的估计器。
    #
    # 返回 ``[timestamp, <id_col>, fold_id, width, alpha, calibration_n, calibration_scope,
    # calibration_version]``，每个满足预热要求的决策对应一行。
    """The width at every (timestamp, entity) the ``walk_forward_v3`` rule can calibrate.

    ``preds`` carries canonical column names and ``id_col`` names its entity column; everything
    that reads a prediction artifact from disk, checks it and renames it belongs to the caller.
    Splitting it out is what lets the coverage a notebook prints be measured on these widths
    rather than on a second estimator built to different rules.

    Returns ``[timestamp, <id_col>, fold_id, width, alpha, calibration_n, calibration_scope,
    calibration_version]``, one row per decision that clears the warm-up.
    """
    preds = preds.filter(
        pl.col("y_true").is_not_null() & pl.col("y_score").is_not_null()
    ).with_columns(abs_resid=(pl.col("y_true") - pl.col("y_score")).abs())
    if preds.is_empty():
        raise ValueError(f"{context}: no residuals to calibrate on")

    # 隔离期以数据步数计，因此按时间戳在预测集自身时间网格中的位置施加，而不按日历计算。网格中的缺口意味着数据缺失，“回退 h 步”指的是沿数据步回退，直接跨过这些缺口。
    grid = preds.select("timestamp").unique().sort("timestamp").with_row_index("step")
    preds = preds.join(grid, on="timestamp", how="inner")

    # 实体字面量沿用源列的 dtype，而不让 polars 根据 Python 值推断类型。`join_asof` 会比较 `by` 列的 dtype，类型不匹配时会抛出异常。对于以整数标识符为键的面板（如 us_firm_characteristics 中的 permno），未注明类型的字面量会被推断为 Int32，而对应列的类型为 UInt32。
    entity_dtype = preds.schema[id_col]
    per_entity = pl.concat(
        [
            _expanding_calibration(group, alpha=alpha).with_columns(
                pl.lit(entity, dtype=entity_dtype).alias(id_col)
            )
            for (entity,), group in preds.group_by([id_col], maintain_order=True)
        ]
    )
    pooled = _expanding_calibration(preds, alpha=alpha)

    targets = (
        preds.select("timestamp", id_col, "fold_id", "step")
        .unique()
        .with_columns(known_by=pl.col("step").cast(pl.Int64) - embargo_steps)
        # 既要保证整体有序，也要保证每个实体内部有序：一旦指定 `by` 分组，join_asof 就无法验证排序，而未排序的组会匹配到错误的行，却不报错。
        .sort(id_col, "known_by")
    )
    # 无论调用方如何处理，每次调用 `join_asof` 时只要传入 `by=`，polars 都会发出“指定 'by' 分组时无法检查列是否有序”的警告。它说明的是 polars 的验证能力，并非当前数据框的排序状况：上方已直接对连接两侧排序，带 `by=` 的连接按复合键排序，汇总后的连接按 `step` 排序，相关注释已说明原因。实测表明，有 `by=` 时会发出警告，没有时则不会；对连接键调用 `set_sorted()` 也无法消除警告，因此无论排序多么正确，警告都会出现。只在这里屏蔽该警告；若将其加入笔记本的警告策略，它在所有位置都会被隐藏，包括它确实能提示问题的地方。
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Sortedness of columns cannot be checked",
            category=UserWarning,
        )
        resolved = (
            targets.join_asof(
                per_entity.sort("step").rename(
                    {"cal_q": "entity_q", "cal_n": "entity_n", "step": "entity_step"}
                ),
                left_on="known_by",
                right_on="entity_step",
                by=id_col,
                strategy="backward",
            )
            .sort("known_by")
            .join_asof(
                pooled.sort("step").rename(
                    {"cal_q": "pooled_q", "cal_n": "pooled_n", "step": "pooled_step"}
                ),
                left_on="known_by",
                right_on="pooled_step",
                strategy="backward",
            )
        )

    enough_own = pl.col("entity_n") >= min_calibration_n
    enough_pooled = pl.col("pooled_n") >= min_calibration_n
    widths = (
        resolved.with_columns(
            width=pl.when(enough_own)
            .then(2.0 * pl.col("entity_q"))
            .when(enough_pooled)
            .then(2.0 * pl.col("pooled_q"))
            .otherwise(None),
            calibration_n=pl.when(enough_own)
            .then(pl.col("entity_n"))
            .otherwise(pl.col("pooled_n")),
            calibration_scope=pl.when(enough_own)
            .then(pl.lit("symbol"))
            .otherwise(pl.lit("pooled")),
        )
        .drop_nulls("width")
        .with_columns(
            alpha=pl.lit(alpha, dtype=pl.Float64),
            calibration_version=pl.lit(CALIBRATION_VERSION),
        )
        .select(
            "timestamp",
            id_col,
            "fold_id",
            "width",
            "alpha",
            "calibration_n",
            "calibration_scope",
            "calibration_version",
        )
        .sort("timestamp", id_col)
    )

    if widths.is_empty():
        raise ValueError(
            f"{context}: no decision clears a warm-up of "
            f"min_calibration_n={min_calibration_n} residuals plus an embargo of "
            f"{embargo_steps} steps"
        )
    return widths


def compute_conformal_widths(
    case_study: str,
    prediction_hash: str,
    *,
    alpha: float = DEFAULT_ALPHA,
    min_calibration_n: int = DEFAULT_MIN_CALIBRATION_N,
    write: bool = True,
    case_dir: Path | None = None,
    label: str | None = None,
    embargo_steps: int | None = None,
) -> pl.DataFrame:
    # 中文说明
    # 用逐步扩展的校准样本前推计算共形区间宽度，并可选择保存结果。
    #
    # 每个能够校准宽度的（时间戳，实体）组合返回一行，列为 ``[timestamp, <id_col>, fold_id, width, alpha,
    # calibration_n, calibration_scope, calibration_version]``。
    #
    # 各折采用同一校准规则：实体 ``s`` 在时间戳 ``t`` 所用的宽度，是对该实体在 ``t − h`` 及之前的全部残差的绝对值 ``|y_true − y_score|`` 计算所得的 ``2·q_{1-α}``。其中，``h`` 是以预测数据步数计的头寸规模校准滞后期。先前各折的残差和当前折中已经历时段的残差均可用于校准，因此最早一折也能在预热期过后开始交易，无须全程放弃交易。
    #
    # ``h`` 是头寸规模校准滞后期。对于期限为一步或更长的所有标签，其值与 :func:`compute_holdout_conformal_widths` 在验证集与留出集边界处采用的值相同：``t'`` 时刻的残差取决于 ``(t', t'+h]`` 内实现的收益率，因此满足 ``t' + h > t`` 的残差含有决策之后的信息。对于零期限标签，滞后期比边界隔离期多一步：尽管标签不会延伸到未来，但选择 ``t`` 时刻的头寸时，``t`` 时刻的残差仍未知。可直接传入 ``embargo_steps``，也可传入 ``label`` 以使用 :func:`sizing_conformal_lag` 的返回值。
    #
    # 实体自身的合格残差少于 ``min_calibration_n`` 个时，使用汇总所有实体的合格残差所得的分位数。这样，配置头寸时就不会悄然剔除未经校准的实体，从而改变已选定的标的组合。
    #
    # 写入时按 alpha 值合并（见模块文档字符串）：同一预测哈希下已有的 ``conformal_widths.parquet`` 会保留其他 alpha 对应的行，当前 ``alpha`` 对应的行则会被替换。
    #
    # 以下情况会抛出 ``ValueError``：既未提供 ``embargo_steps``，也未提供隔离期已经核定的 ``label``；``embargo_steps`` 小于一步；或没有任何（时间戳，实体）组合满足预热要求。
    #
    # 该滞后期的下限为一步，它与 :data:`HOLDOUT_CONFORMAL_EMBARGO_STEPS` 记录的量不同，见 :func:`sizing_conformal_lag`。在两者可能不同的情况下，请传入该函数的返回值，而非表中的值。
    """Compute and optionally persist expanding walk-forward conformal widths.

    Returns one row per (timestamp, entity) for which a width could be
    calibrated: columns ``[timestamp, <id_col>, fold_id, width, alpha,
    calibration_n, calibration_scope, calibration_version]``.

    Calibration rule, one rule for every fold: the width used at timestamp
    ``t`` for entity ``s`` is ``2·q_{1-α}`` of ``|y_true − y_score|`` over
    every residual for ``s`` at timestamps at or before ``t − h``, where ``h``
    is the sizing calibration lag in prediction data steps. Residuals from earlier
    folds and from the current fold's own elapsed history are both eligible,
    which is what lets the earliest fold trade after a warm-up instead of
    sitting out entirely.

    ``h`` is the sizing calibration lag. It is the same number
    :func:`compute_holdout_conformal_widths` applies at the validation/holdout boundary for
    every label whose horizon is a step or more - a residual at ``t'`` depends on the return
    realized over ``(t', t'+h]``, so one with ``t' + h > t`` carries information from after
    the decision - and it is one step larger for a zero-horizon label, where nothing reaches
    forward but the residual at ``t`` is still not known when the position for ``t`` is
    chosen. Pass ``embargo_steps`` directly or pass ``label`` to take
    :func:`sizing_conformal_lag`'s answer.

    Entities with fewer than ``min_calibration_n`` eligible residuals of their
    own use a pooled quantile over every entity's eligible residuals, so
    allocation never changes the selected basket by silently dropping an
    uncalibrated entity.

    Writes are alpha-aware (see module docstring): an existing
    ``conformal_widths.parquet`` for the same prediction hash retains rows
    at other alphas; rows at this ``alpha`` are replaced.

    Raises ``ValueError`` when neither ``embargo_steps`` nor a ``label`` with a
    reviewed embargo is given, when ``embargo_steps`` is below one, or when no
    (timestamp, entity) pair clears the warm-up.

    One step is the floor and it is not the same quantity
    :data:`HOLDOUT_CONFORMAL_EMBARGO_STEPS` records - see :func:`sizing_conformal_lag`. Pass
    that function's answer rather than the table's where the two can differ.
    """
    pred_dir = _predictions_dir(case_study, prediction_hash, case_dir=case_dir)
    pred_path = pred_dir / "predictions.parquet"
    if not pred_path.exists():
        raise FileNotFoundError(f"predictions.parquet not found: {pred_path}")

    if embargo_steps is None:
        if label is None:
            raise ValueError(
                f"{case_study}/{prediction_hash}: conformal calibration needs the label "
                "horizon as an embargo - pass embargo_steps, or label to look up the "
                "reviewed value"
            )
        # 这里使用确定头寸大小所需的滞后期，不查留出集隔离表：对于零期限标签，两者取值不同，而此估计器用于确定头寸大小。
        embargo_steps = sizing_conformal_lag(case_study, label)
    if embargo_steps < 1:
        raise ValueError(
            f"{case_study}/{prediction_hash}: embargo_steps={embargo_steps} would calibrate "
            "on a residual that is not yet realized at the decision it sizes"
        )

    preds = pl.read_parquet(pred_path)
    legacy_present = {k: v for k, v in _LEGACY_RENAME.items() if k in preds.columns}
    if legacy_present:
        preds = preds.rename(legacy_present)
    src_id_col = _detect_id_col(preds.columns)
    # 按规范使用 "symbol" 作为输出宽度的键，与 backtest_loaders 的列名规范一致。
    if src_id_col != "symbol":
        preds = preds.rename({src_id_col: "symbol"})
    id_col = "symbol"

    required = {"timestamp", id_col, "y_true", "y_score", "fold_id"}
    missing = required - set(preds.columns)
    if missing:
        raise ValueError(
            f"{case_study}/{prediction_hash}: predictions.parquet missing "
            f"columns {sorted(missing)}; got {preds.columns}"
        )

    widths = walk_forward_widths(
        preds,
        id_col=id_col,
        alpha=alpha,
        min_calibration_n=min_calibration_n,
        embargo_steps=embargo_steps,
        context=f"{case_study}/{prediction_hash}",
    )

    if write:
        # `pred_dir` 沿用读取预测数据时通过 `case_dir` 指定的替代目录。如果重新计算目录时忽略这一设置，宽度就会写入无关的运行日志。
        _write_widths(pred_dir / "conformal_widths.parquet", widths, alpha)

    return widths


def compute_holdout_conformal_widths(
    case_study: str,
    val_prediction_hash: str,
    holdout_prediction_hash: str,
    *,
    alpha: float = DEFAULT_ALPHA,
    min_calibration_n: int = DEFAULT_MIN_CALIBRATION_N,
    embargo_steps: int = 0,
    write: bool = True,
    immutable: bool = False,
) -> pl.DataFrame:
    # 中文说明
    # 按标的跨折汇总残差，为留出集窗口计算分割共形区间宽度。
    #
    # 校准集包含验证预测集的全部验证残差，在每个标的内跨折汇总。预测集包含留出集预测 Parquet 文件中的每个（时间戳，标的）组合。
    #
    # 每个标的汇总计算所得的 q_{1-α}(|y_true - y_score|) 应用于该标的整个留出集窗口。验证残差少于 ``min_calibration_n`` 个的标的，使用施加隔离期后汇总全部剩余验证残差所得的宽度。
    #
    # ``embargo_steps`` 从校准集中剔除验证集末尾 ``embargo_steps`` 个不同时间戳对应的数据。当标签的远期收益率期限 ``h`` 非零时，必须进行这一步。验证集时间戳 ``t`` 的残差取决于 ``(t, t+h]`` 内实现的收益率。如果 ``t+h`` 落在留出集窗口内，该残差就会将留出期的价格信息泄漏到校准过程中。将此参数设为以数据步数表示的标签期限。例如，按交易日采样时，``fwd_ret_21d`` 取 ``21``；使用每 8 小时采样一次的加密资产数据时，``fwd_ret_24h`` 取 ``3``；使用 15 分钟 K 线时，``fwd_ret_15m`` 取 ``1``。
    #
    # 输出模式与 ``compute_conformal_widths`` 的验证集输出一致：
    # ``[timestamp, symbol, fold_id, width, alpha, calibration_n]``，其中 ``fold_id = -1`` 是表示“留出集，不分折”的哨兵值。此外还有两列只有此函数才能提供的溯源信息。
    #
    # ``calibration_source`` 记录 ``val_prediction_hash``，``calibration_embargo_steps`` 记录 ``embargo_steps``。这两个值都是此函数的参数，以前却都没有写入文件，因此无法从文件判断宽度由哪组验证预测校准，也无法判断采用了什么隔离期。*任何*用验证集校准的宽度文件都具有 ``fold_id = -1`` 和当前的 ``calibration_version`` 这两个标记。即使宽度来自其他模型，或者模型正确但隔离期不同，也能通过 ``case_studies/research/strategy.py`` 中留出集防护逻辑当时能做的全部标记检查。写入这两项溯源信息后，直接查看文件即可确定校准来源和隔离期，无须追溯写入文件的那次调用。
    """Pooled per-symbol split-conformal widths for the holdout window.

    Calibration set: all validation residuals for the val prediction set,
    pooled across folds within each symbol. Prediction set: every
    (timestamp, symbol) pair in the holdout predictions parquet.

    Per-symbol pooled q_{1-α}(|y_true - y_score|) is broadcast across the
    holdout window for that symbol. Symbols with fewer than
    ``min_calibration_n`` validation residuals receive the pooled width from
    all embargoed validation residuals.

    ``embargo_steps`` drops the trailing ``embargo_steps`` distinct val
    timestamps from the calibration set. Required when the label has a
    non-zero forward-return horizon ``h``: a residual at val timestamp ``t``
    depends on returns realized over ``(t, t+h]``; if ``t+h`` falls inside
    the holdout window, the residual leaks holdout-period price information
    into the calibration. Set this to the label's horizon expressed in
    data-step units — e.g. ``21`` for ``fwd_ret_21d`` on a daily trading
    calendar; ``3`` for ``fwd_ret_24h`` on 8-hourly crypto data; ``1`` for
    ``fwd_ret_15m`` on 15-minute bars.

    Output schema matches ``compute_conformal_widths``'s val output:
    ``[timestamp, symbol, fold_id, width, alpha, calibration_n]`` with
    ``fold_id = -1`` as a sentinel meaning "holdout, no fold partition", plus
    two provenance columns this function alone can supply.

    ``calibration_source`` records ``val_prediction_hash`` and
    ``calibration_embargo_steps`` records ``embargo_steps``. Both are arguments
    here and neither was written, so the artifact could not say which validation
    prediction calibrated it or under what embargo - and ``fold_id = -1`` plus a
    current ``calibration_version`` are true of *any* validation-calibrated
    widths file. Widths taken from a different model, or from the right model
    under a different embargo, satisfied every marker the holdout guard in
    ``case_studies/research/strategy.py`` could check. Stamping the two makes the
    question answerable from the file rather than from the call that wrote it.
    """
    val_dir = _predictions_dir(case_study, val_prediction_hash)
    val_path = val_dir / "predictions.parquet"
    if not val_path.exists():
        raise FileNotFoundError(f"val predictions.parquet not found: {val_path}")

    val_preds = pl.read_parquet(val_path)
    legacy_val = {k: v for k, v in _LEGACY_RENAME.items() if k in val_preds.columns}
    if legacy_val:
        val_preds = val_preds.rename(legacy_val)
    src_id_val = _detect_id_col(val_preds.columns)
    if src_id_val != "symbol":
        val_preds = val_preds.rename({src_id_val: "symbol"})

    required = {"timestamp", "symbol", "y_true", "y_score"}
    missing = required - set(val_preds.columns)
    if missing:
        raise ValueError(
            f"{case_study}/{val_prediction_hash}: val predictions.parquet missing "
            f"columns {sorted(missing)}; got {val_preds.columns}"
        )

    val_preds = val_preds.filter(
        pl.col("y_true").is_not_null() & pl.col("y_score").is_not_null()
    ).with_columns(abs_resid=(pl.col("y_true") - pl.col("y_score")).abs())

    if embargo_steps > 0:
        unique_ts = sorted(val_preds.select("timestamp").unique().to_series().to_list())
        if len(unique_ts) <= embargo_steps:
            raise ValueError(
                f"{case_study}/{val_prediction_hash}: embargo_steps={embargo_steps} "
                f">= n_val_timestamps={len(unique_ts)}; no calibration data left "
                f"after embargo"
            )
        cutoff_ts = unique_ts[-embargo_steps - 1]
        val_preds = val_preds.filter(pl.col("timestamp") <= cutoff_ts)

    per_symbol_widths = (
        val_preds.group_by("symbol")
        .agg(
            q=pl.col("abs_resid").quantile(1.0 - alpha, interpolation="higher"),
            calibration_n=pl.len(),
        )
        .filter(pl.col("calibration_n") >= min_calibration_n)
        .with_columns(
            width=2.0 * pl.col("q"),
            alpha=pl.lit(alpha, dtype=pl.Float64),
            calibration_scope=pl.lit("symbol"),
            calibration_version=pl.lit(CALIBRATION_VERSION),
        )
        .select(
            "symbol",
            "width",
            "alpha",
            "calibration_n",
            "calibration_scope",
            "calibration_version",
        )
    )

    if val_preds.height < min_calibration_n:
        raise ValueError(
            f"{case_study}/{val_prediction_hash}: only {val_preds.height} embargoed "
            f"validation residuals; need at least {min_calibration_n}"
        )

    ho_dir = _predictions_dir(case_study, holdout_prediction_hash)
    ho_path = ho_dir / "predictions.parquet"
    if not ho_path.exists():
        raise FileNotFoundError(f"holdout predictions.parquet not found: {ho_path}")

    ho_preds = pl.read_parquet(ho_path)
    legacy_ho = {k: v for k, v in _LEGACY_RENAME.items() if k in ho_preds.columns}
    if legacy_ho:
        ho_preds = ho_preds.rename(legacy_ho)
    src_id_ho = _detect_id_col(ho_preds.columns)
    if src_id_ho != "symbol":
        ho_preds = ho_preds.rename({src_id_ho: "symbol"})

    ho_required = {"timestamp", "symbol"}
    ho_missing = ho_required - set(ho_preds.columns)
    if ho_missing:
        raise ValueError(
            f"{case_study}/{holdout_prediction_hash}: holdout predictions.parquet "
            f"missing columns {sorted(ho_missing)}; got {ho_preds.columns}"
        )

    ho_keys = ho_preds.select("timestamp", "symbol").unique()
    missing_symbols = (
        ho_keys.select("symbol")
        .unique()
        .join(per_symbol_widths.select("symbol"), on="symbol", how="anti")
    )
    if not missing_symbols.is_empty():
        pooled_q = val_preds["abs_resid"].quantile(1.0 - alpha, interpolation="higher")
        if pooled_q is None:
            raise ValueError(
                f"{case_study}/{val_prediction_hash}: holdout pooled quantile is undefined"
            )
        pooled = missing_symbols.with_columns(
            width=pl.lit(2.0 * float(pooled_q), dtype=pl.Float64),
            alpha=pl.lit(alpha, dtype=pl.Float64),
            calibration_n=pl.lit(val_preds.height, dtype=pl.UInt32),
            calibration_scope=pl.lit("pooled"),
            calibration_version=pl.lit(CALIBRATION_VERSION),
        ).select(per_symbol_widths.columns)
        per_symbol_widths = pl.concat([per_symbol_widths, pooled], how="vertical_relaxed")

    widths = (
        ho_keys.join(per_symbol_widths, on="symbol", how="inner")
        .with_columns(
            fold_id=pl.lit(-1, dtype=pl.Int64),
            calibration_source=pl.lit(val_prediction_hash, dtype=pl.Utf8),
            calibration_embargo_steps=pl.lit(int(embargo_steps), dtype=pl.Int64),
        )
        .select(
            "timestamp",
            "symbol",
            "fold_id",
            "width",
            "alpha",
            "calibration_n",
            "calibration_scope",
            "calibration_version",
            "calibration_source",
            "calibration_embargo_steps",
        )
        .sort("timestamp", "symbol")
    )

    if widths.is_empty():
        raise ValueError(
            f"{case_study}/{holdout_prediction_hash}: pooled-width join with "
            f"holdout predictions produced no rows. Holdout symbol set may not "
            f"overlap with val-calibrated symbols."
        )

    if write:
        out = ho_dir / "conformal_widths.parquet"
        _write_widths(out, widths, alpha, immutable=immutable)

    return widths


def load_conformal_widths(
    case_study: str,
    prediction_hash: str,
    *,
    alpha: float | None = None,
    min_calibration_n: int = DEFAULT_MIN_CALIBRATION_N,
    calibration_version: str = CALIBRATION_VERSION,
    label: str | None = None,
    embargo_steps: int | None = None,
) -> pl.DataFrame:
    # 中文说明
    # 加载已保存的宽度。若指定 alpha，则只保留该值对应的行。
    #
    # 如果缺少 ``conformal_widths.parquet``，就通过 ``compute_conformal_widths`` 自动生成，使 conformal_weighted 配置器能够在标准参数扫描中完成整个流程，无须单独执行宽度初始化步骤。自动生成时只计算默认 alpha 对应的宽度。如果调用方要在新的预测集上使用非默认 alpha，应预先计算相应的宽度。
    """Load persisted widths. Filters to a specific alpha if supplied.

    Auto-generates ``conformal_widths.parquet`` via ``compute_conformal_widths``
    when missing so the conformal_weighted allocator works end-to-end inside the
    canonical sweep without a separate widths-bootstrap step. Only the default
    alpha is computed on auto-generation; callers asking for a non-default alpha
    on a fresh prediction set should compute widths up-front.
    """
    path = _predictions_dir(case_study, prediction_hash) / "conformal_widths.parquet"

    def _generate() -> None:
        compute_conformal_widths(
            case_study,
            prediction_hash,
            min_calibration_n=min_calibration_n,
            label=label,
            embargo_steps=embargo_steps,
        )

    if not path.exists():
        _generate()
    df = pl.read_parquet(path)

    # 如果文件只含已被取代的校准结果，就重新生成文件，而不会拒绝加载。
    # 以前只有文件不存在时才会自动生成，因此，如果某条执行流程在校准规则修正前
    # 就已经计算过宽度，它就会一直卡在这里：读取时报错
    # "找不到 calibration_version=... 对应的宽度"，写入时又不允许混用版本，
    # 只有手动移走文件才能继续。这个循环已经出现过好几次。
    # 每次调用方需要的都是重新生成文件，而且这样做是安全的，
    # 因为宽度是根据预测集计算的，预测集本身没有变化，
    # 变的只是利用该预测集进行校准的规则。
    #
    # 仅在请求当前版本时才重新生成。调用方指定旧版本时，查询的是历史结果，
    # 若没有对应的宽度，就如实告知结果为空。
    stale = (
        "calibration_version" not in df.columns
        or df.filter(pl.col("calibration_version") == calibration_version).is_empty()
    )
    if stale and calibration_version == CALIBRATION_VERSION:
        _generate()
        df = pl.read_parquet(path)

    if "calibration_version" not in df.columns:
        raise ValueError(
            f"Legacy conformal artifact at {path}; preserve and regenerate it before use"
        )
    df = df.filter(pl.col("calibration_version") == calibration_version)
    if df.is_empty():
        raise ValueError(f"No widths for calibration_version={calibration_version!r} in {path}")
    if alpha is not None:
        available = sorted(set(df["alpha"].to_list()))
        df = df.filter(pl.col("alpha") == alpha)
        if df.is_empty():
            raise ValueError(f"No widths at alpha={alpha} in {path}; available alphas: {available}")
    return df


def coverage_summary(case_study: str, prediction_hash: str, *, alpha: float | None = None) -> dict:
    # 中文说明
    # 按折诊断覆盖率和宽度的离散程度（无副作用）。
    """Per-fold coverage and width-dispersion diagnostics (no side effects)."""
    pred_dir = _predictions_dir(case_study, prediction_hash)
    preds = pl.read_parquet(pred_dir / "predictions.parquet")
    src_id_col = _detect_id_col(preds.columns)
    # 宽度文件始终使用标准列名 "symbol"（见 compute_conformal_widths）。
    widths = load_conformal_widths(case_study, prediction_hash, alpha=alpha)
    id_col = "symbol"

    n_total = preds[src_id_col].n_unique()
    folds = sorted(widths["fold_id"].unique().to_list())
    by_fold = []
    for k in folds:
        wk = widths.filter(pl.col("fold_id") == k).select(id_col, "width").unique()
        n_with = wk.height
        w_min = float(wk["width"].min()) if n_with else float("nan")
        w_max = float(wk["width"].max()) if n_with else float("nan")
        by_fold.append(
            {
                "fold_id": k,
                "n_with_width": n_with,
                "n_total": n_total,
                "frac_covered": n_with / n_total if n_total else 0.0,
                "mean_width": float(wk["width"].mean()) if n_with else float("nan"),
                "median_width": float(wk["width"].median()) if n_with else float("nan"),
                "width_p10": float(wk["width"].quantile(0.10)) if n_with else float("nan"),
                "width_p90": float(wk["width"].quantile(0.90)) if n_with else float("nan"),
                "max_min_ratio": (w_max / max(w_min, 1e-12)) if n_with else float("nan"),
            }
        )
    return {
        "case_study": case_study,
        "prediction_hash": prediction_hash,
        "id_col": id_col,
        "n_entities": n_total,
        "n_folds_with_widths": len(folds),
        "by_fold": by_fold,
    }
