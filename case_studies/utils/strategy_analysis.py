# 中文说明
# 策略分析图表辅助函数与评估记录写入器。
#
# 与 ``BacktestExplorer`` 配套，为各案例的 ``strategy_analysis.py`` 笔记本生成图形及结构化产物。
#
# 用法示例::
#
#     from case_studies.utils.strategy_analysis import (
#         plot_sharpe_waterfall,
#         plot_concentration_curve,
#         plot_equity_drawdown,
#         load_holdout_metrics,
#         write_strategy_assessment,
#         load_strategy_assessment,
#     )
"""Strategy analysis figure helpers and assessment writer.

Companion to ``BacktestExplorer`` - produces the figures and structured
artifacts for each case study's ``strategy_analysis.py`` notebook.

Usage::

    from case_studies.utils.strategy_analysis import (
        plot_sharpe_waterfall,
        plot_concentration_curve,
        plot_equity_drawdown,
        load_holdout_metrics,
        write_strategy_assessment,
        load_strategy_assessment,
    )
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from case_studies.utils.carrier_pins import CARRIER_PINS
from case_studies.utils.notebook_contracts import (
    degenerate_prediction_sql,
    full_coverage_prediction_sql,
)
from case_studies.utils.uncertainty import STAGE_SEQUENCE
from case_studies.utils.warning_policy import warn_the_reader

# ---------------------------------------------------------------------------
# 解析标准第 1 名配置（LABEL_RESTRICTIONS-aware，即遵循标签限制）
# ---------------------------------------------------------------------------
#
# 各案例可作为已登记策略依据的标签白名单。目前只有 sp500_options 例外，仅允许 ret_to_expiry。四个旧诊断变体 fwd_ret_5d、fwd_ret_10d、fwd_ret_dh_5d、fwd_ret_dh_10d 已于 2026-05-17 从参数扫描和登记库移除：它们曾走向量化回测路径，把 5 日或 10 日前瞻收益当作日收益，导致夏普比率夸大到不可信的水平，例如 fwd_ret_10d 的仓位配置夏普比率约 6.5。ret_to_expiry 走持有至到期（HTM）、按日盯市（MTM）的分批建仓路径，是本例唯一具有可信成本模型的标签。此处是代码库内唯一的定义，``tests/test_carrier_routing_contract.py`` 会读取每个模块进行验证；已退役的 ``20_strategy_synthesis/holdout.py`` 曾另存一份，仅靠注释提醒同步，后来两份发生偏离。
LABEL_RESTRICTIONS: dict[str, frozenset[str]] = {
    "sp500_options": frozenset({"ret_to_expiry"}),
}


# 为每个案例固定标准交易范围：将 case_study 映射到 strategy.signal.universe_filter 的指定值，只有采用该值的配置才有资格登记为第 1 名。sp500_options 只交易流动性较好的期权子集（半价差处于最低五分位组的期权）。在全体期权上交易时，往返交易的价差成本会耗尽方差风险溢价带来的优势，因此第 1 名的筛选排除使用全体期权的记录（完整期权范围仅保留用于第 18 章的 htm_cost_cascade 比较，绝不作为实际部署的策略配置）。若不固定这一条件，标准参数扫描（例如 2026-05-31 推出的 L1 网格）所登记的、基于完整期权范围的资金配置回测就可能凭原始夏普比率入选第 1 名，使基于流动性子集的留出回测失去对应的验证配置。此处是该条件的唯一定义。留出阶段通过 :func:`selectable_validation_candidates` 应用它，无须重复编写筛选条件。
#
# nasdaq100_microstructure 在另一个股票池上也采用相同安排。它的 ``setup.yaml`` 声明 ``backtest.sweep.universe_filter: cost_feasible``，并注明“全股票池变体不参与标准第 1 名／候选组／DSR 筛选，只在 17_costs.py 的全量与筛选后结果比较中出现”。此前并无机制执行它：扫描的第 2 遍会登记全股票池参照组，使 ``17_costs`` 可以评估筛选对成本的影响，而解析器却把它们和筛选后记录一起按原始夏普排序。此条目使配置声明真正生效。
#
# 添加前于 2026-09-13 实测：登记库有 96 条全股票池信号记录，是否过滤都选出同一第 1 名，即用 `fwd_dir_15m` 标签的 `gbm/default_multiclass`，属于满足成本门槛的槽位配置，夏普比率为 2.416。因此当前发布指标均未改变。应趁此补上缺口，不必等到全股票池记录获胜、影响章节结论后再处理。
#
# ``test_declared_canonical_universe_is_pinned`` 断言两处保持一致：若案例声明了此键却未出现在本表，说明声明并未得到执行。
UNIVERSE_RESTRICTIONS: dict[str, str] = {
    "nasdaq100_microstructure": "cost_feasible",
    "sp500_options": "liquid",
}


# 策略所依托配置的选择由维护者在 ``carrier_pins`` 中控制，并且仅使用验证期信息。修正后的标普 500 期权策略采用流动性子集内、跨阶段排名第 1 的配置。另有两条备选分配记录的夏普与它完全相同，确定性的同分规则会优先保留更简单的等权基准规格。


def _ruined(returns) -> bool:
    # 中文说明
    # 该收益路径是否曾使账户净值降至零或穿过零。
    """Whether this return path took its account through zero equity anywhere."""
    from case_studies.utils.backtest_runner import first_ruin_index

    return first_ruin_index(returns) is not None


def rank_returns_on_common_support(
    returns_by_hash: dict[str, pl.DataFrame], *, periods_per_year: int
) -> pl.DataFrame:
    # 中文说明
    # 先把所有收益序列截取到完全相同的时间戳交集，再对回测排序。
    """Rank backtests after restricting every return series to exact common support."""
    if not returns_by_hash:
        raise ValueError("No return series supplied for common-support ranking")

    normalized: dict[str, pl.DataFrame] = {}
    common_timestamps: set[Any] | None = None
    for backtest_hash, frame in returns_by_hash.items():
        return_col = next(
            (name for name in ("daily_return", "return", "returns") if name in frame.columns),
            None,
        )
        if "timestamp" not in frame.columns or return_col is None:
            raise ValueError(
                f"{backtest_hash}: expected timestamp plus a return column; got {frame.columns}"
            )
        selected = (
            frame.select("timestamp", pl.col(return_col).alias("daily_return"))
            .with_columns(pl.col("timestamp").cast(pl.Datetime("ns")))
            .sort("timestamp")
        )
        if selected["timestamp"].n_unique() != selected.height:
            raise ValueError(f"{backtest_hash}: duplicate timestamps in daily returns")
        normalized[backtest_hash] = selected
        timestamps = set(selected["timestamp"].to_list())
        common_timestamps = (
            timestamps if common_timestamps is None else common_timestamps & timestamps
        )

    if common_timestamps is None or len(common_timestamps) < 2:
        raise ValueError("Backtest candidates have fewer than two common timestamps")

    from case_studies.utils.backtest_runner import compute_portfolio_metrics

    common = sorted(common_timestamps)
    common_frame = pl.DataFrame({"timestamp": common}, schema={"timestamp": pl.Datetime("ns")})
    common_ns = common_frame["timestamp"].cast(pl.Int64).to_list()
    rows: list[dict[str, Any]] = []
    for backtest_hash, frame in normalized.items():
        aligned = frame.join(common_frame, on="timestamp", how="inner").sort("timestamp")
        if aligned["timestamp"].cast(pl.Int64).to_list() != common_ns:
            raise ValueError(f"{backtest_hash}: failed exact common-support alignment")
        metrics = compute_portfolio_metrics(
            aligned["daily_return"].to_numpy(),
            periods_per_year=periods_per_year,
            uncertainty=False,
            trim_leading_zeros=False,
        )
        # 若账户破产而被引擎停止，按设计不计算夏普比率。均值与离散程度的比率描述的是仍在延续的过程。候选仍保留在表内，让调用者知道它参与了比较，但排在每个仍有偿付能力的候选之后。
        #
        # 检查是否破产要看*完整*收益序列。共同时间戳的交集可能在账户损失殆尽之前已经结束；若只截取破产前数月，会使本不应排名的策略仅凭比较窗口碰巧有利，就排在仍有偿付能力、但夏普比率为负的候选之前。
        #
        # 这里使用 None。指标中的 NaN 在 Polars 降序排序时排在首位，恰恰会影响当前这次排序。
        sharpe = metrics["sharpe"]
        if _ruined(frame["daily_return"].to_numpy()) or (sharpe is not None and math.isnan(sharpe)):
            sharpe = None
        rows.append(
            {
                "backtest_hash": backtest_hash,
                "sharpe": None if sharpe is None else float(sharpe),
                "n_periods": aligned.height,
                "start": common[0],
                "end": common[-1],
            }
        )
    return pl.DataFrame(rows).sort("sharpe", descending=True, nulls_last=True)


def rank_backtests_on_common_support(
    case_study: str, backtest_hashes: list[str], *, periods_per_year: int
) -> pl.DataFrame:
    # 中文说明
    # 读取已登记的收益序列，并按其时间戳的精确交集进行排名。
    """Load registered returns and rank them on their exact timestamp intersection."""
    from utils.paths import get_case_study_dir

    backtest_root = get_case_study_dir(case_study) / "run_log" / "backtest"
    returns_by_hash: dict[str, pl.DataFrame] = {}
    for backtest_hash in backtest_hashes:
        path = backtest_root / backtest_hash / "daily_returns.parquet"
        if not path.exists():
            raise FileNotFoundError(f"Missing registered return artifact: {path}")
        returns_by_hash[backtest_hash] = pl.read_parquet(path)
    return rank_returns_on_common_support(returns_by_hash, periods_per_year=periods_per_year)


@dataclass(frozen=True)
class HoldoutSelfBacktest:
    # 中文说明
    # 查找某次验证运行对应的留出重放后得到的结果。
    #
    # ``select_holdout_self_backtest`` 返回哈希或 ``None``。``None`` 可能代表四种不同状态：验证回测未登记、其预测集未登记、所选配置完全没有留出预测集，或已有留出回测却没有一项准确重放验证策略。若策略分析笔记本遇到 ``None`` 一律抛错，读者就不知属于哪种情形。四者中最常见的是留出阶段尚未运行，对于按顺序学习的读者，这完全正常。
    #
    # ``reason`` 是供渲染页面展示的一句话，点明所查的验证运行，告诉读者查询本身有效，无须将未找到结果误解为出错。
    #
    # ``training_hash`` 是产生已返回留出结果的训练身份，因为仅凭一个哈希无法回答最重要的问题。查询按声明的配置及三个后置条件匹配，所有条件都不检查时间先后。返回哈希只能说明“已登记的留出运行确实重拟合了你所查的配置”，不能证明“当初使用留出期时，这个配置正排名第一”。当窗口用过之后候选集继续增长，两种说法就可能分离。
    #
    # 具体的缺口是：此前无论此查询还是 `18_holdout_predictions`，都不能表达“该配置有留出结果，但生成它的版本已无法复现”。笔记本会推导今天应执行的重拟合并比较；有了这里返回的身份，调用者也能比较，而无须盲目信任哈希。
    #
    # 这里有意返回登记的身份而不判断该代次是否已被替换。判定需要先做排序，而本查询就在 `resolve_canonical_rank1_lineage` 内部被调用；若在此重新排序，便会重新进入同一调用链。
    """The outcome of looking for a validation run's holdout replay.

    ``select_holdout_self_backtest`` answers with a hash or with ``None``, and ``None``
    covers four different states of the registry: the validation backtest is not
    registered, its prediction set is not, no holdout prediction set exists for the
    configuration at all, or holdout backtests exist and none replays the validation
    strategy. A strategy-analysis notebook that raises on ``None`` therefore tells its
    reader nothing about which, and the most common of the four - the holdout stage has
    simply not been run yet - is a normal state for anyone working the notebooks in
    order rather than a defect.

    ``reason`` is a sentence for the rendered page. It names the validation run that was
    searched for, so a reader can see the search was well formed and is not being told
    that something went wrong.

    ``training_hash`` is the identity that produced the holdout being returned, and it is
    here because a hash alone cannot answer the question that matters. The lookup matches
    on the declared configuration plus three post-conditions, and none of them reads a
    clock: a returned hash says "a registered holdout is a valid refit of the configuration
    you asked about", never "the holdout was taken while that configuration was rank-1".
    Those separate whenever the field kept growing after the window was spent.

    The gap that makes concrete: neither this
    lookup nor `18_holdout_predictions` could express *a holdout exists for this
    configuration, produced by a generation that is no longer reproducible*. The notebook
    derives the refit it would perform and compares; with the identity returned here, a
    caller can make that comparison too instead of taking the hash on trust.

    It is the registered identity and not a verdict on purpose. Deciding whether a
    generation is superseded needs the ranking, and this lookup is called from inside
    `resolve_canonical_rank1_lineage` - resolving the ranking here would re-enter it.
    """

    backtest_hash: str | None
    reason: str | None = None
    training_hash: str | None = None
    """The training identity behind the returned holdout, or None when nothing was found."""

    @property
    def found(self) -> bool:
        return self.backtest_hash is not None


HoldoutRefitStatus = Literal["refit", "not_out_of_sample", "unattributable"]


def holdout_refit_status(training_spec_json: str | None) -> HoldoutRefitStatus:
    # 中文说明
    # 训练运行自身的规格对拟合方式作出的说明。
    #
    # 应区分三种状态。信息来自训练规格，而非预测集的划分，因为预测划分只表示预测落在哪些日期，不能说明拟合看过什么。在验证折拟合的模型也可以对留出窗口发布预测，这恰是留出评估应排除的错误。
    #
    # ``refit``
    #     运行的交叉验证声明了留出折，属于留出评估。
    # ``not_out_of_sample``
    #     运行记录了交叉验证划分，但其声明的并非留出折。**这是对记录内容的说明，不能当作对实际拟合过程的判定。** 已于 2026-09-12 删除的 `20_strategy_synthesis/holdout.py::generate_holdout` 曾真正按留出折重拟合，却把所得预测登记在*验证*训练身份下，其交叉验证字段为 ``validation``，这些行目前仍在库中。因此这种状态既可能是将验证拟合的模型发布至留出窗口，也可能是真实重拟合却登记在错误身份下，登记库无法区分。不论哪一种，均不能将它报告为留出结果，只有操作者才能查明实情。
    # ``unattributable``
    #     运行未记录交叉验证划分，无法判断属于哪一种情况。
    #
    # 后两种状态本身都不构成删除授权，这是需要纠正的地方：非留出折声明无法证明从未进行过留出评估。它们能支持的是点名具体记录并拒绝报告。此前笔记本使用二值判断过滤，这些行即使本应触发拒绝，也会连同后续检查一起被漏掉。
    """What a training run's own specification says about how it was fitted.

    Three answers, not two, and the third is why this exists. Read from the training
    specification rather than from the prediction set's split, because the split says where
    the predictions land and says nothing about what the model saw while fitting - a model
    fitted on the validation folds can publish predictions over the holdout window, and that
    is exactly the mistake the holdout exists to rule out.

    ``refit``
        The run's CV declares the holdout fold. This is a holdout evaluation.
    ``not_out_of_sample``
        The run records a CV split and it is not the holdout. **This is a statement about
        the record, not a finding about the fit.** The retired
        `20_strategy_synthesis/holdout.py::generate_holdout`, deleted on 2026-09-12,
        genuinely refit on a holdout
        fold and then registered the predictions under the *validation* training identity,
        whose CV says ``validation`` - and the rows it wrote are still in the registries -
        so a row answering this way is either a validation-fitted model published over the
        holdout window or a real refit filed under the wrong identity, and the registry
        cannot tell them apart. Either way it may not be reported as a holdout result, and
        either way only an operator can say which it is.
    ``unattributable``
        The run records no CV split, so nothing can be concluded either way.

    Neither of the last two authorizes a deletion on its own, which is the correction to
    make about this function: a non-holdout CV declaration does not establish that no
    holdout evaluation occurred. What they authorize is a refusal that names the row, which
    is what nothing did before - the notebooks filtered on the two-valued predicate and
    these rows were invisible to the refusal and to everything after it.
    """
    if not training_spec_json:
        return "unattributable"
    try:
        cv = (json.loads(training_spec_json).get("computation") or {}).get("cv") or {}
    except (TypeError, ValueError):
        return "unattributable"
    split = cv.get("split")
    if split is None:
        return "unattributable"
    return "refit" if split == "holdout" else "not_out_of_sample"


def training_run_fitted_for_the_holdout(training_spec_json: str | None) -> bool:
    # 中文说明
    # 当训练运行自身的交叉验证声明留出折时返回 True。
    #
    # 这能区分真正重拟合与仅把验证期拟合的模型放到较晚窗口评分。参见 :func:`holdout_refit_status`；本函数是它的二值读法：无法证明已重拟合即返回 False。作为沿革查找的默认值，这是合理的；用来决定删除什么则不合理。
    """True when a training run's own CV declares the holdout fold.

    This is what separates a refit from a validation-fitted model scored on a later
    window. See :func:`holdout_refit_status`, of which this is the two-valued reading: a
    run that cannot be shown to have been refitted answers False, which is the right
    default for a lineage lookup and the wrong one for deciding what to delete.
    """
    return holdout_refit_status(training_spec_json) == "refit"


def registered_holdout_generations(case_dir: str | Path) -> list[dict[str, Any]]:
    # 中文说明
    # 列出登记库中的全部留出预测集，以及各自规格的说明。
    #
    # 此处统一实现。此前 `etfs/18_holdout_predictions`、`sp500_options/16_holdout_predictions` 和 `us_firm_characteristics/15_holdout_predictions` 曾各复制一份，后来已出现差异：其中两份按 `registry/maintenance.py` 从模式推导的级联规则删除，第三份则手写子表清单；若登记库含有 `cohort_metrics.leader_hash` 行，后者会中止。
    #
    # ``status`` 是对各集背后的训练运行调用 :func:`holdout_refit_status` 所得状态。``checkpoint`` 是身份的一部分：一次训练会为每个声明的检查点发布一组预测；从一个检查点改选另一个，就是在同一窗口评估不同配置。若身份只取训练哈希，两者会被误认作同一代并允许同时保留。
    """Every holdout prediction set in a registry, with what its specification says.

    One implementation. This was copied into `etfs/18_holdout_predictions`,
    `sp500_options/16_holdout_predictions` and
    `us_firm_characteristics/15_holdout_predictions`, and the copies had already drifted:
    two of them delete through the schema-derived cascade in `registry/maintenance.py` and
    the third listed the child tables by hand, which is the version that aborts on a
    registry holding a `cohort_metrics.leader_hash` row.

    ``status`` is :func:`holdout_refit_status` on the training run behind each set.
    ``checkpoint`` is part of the identity rather than a detail of it: one training run
    publishes one prediction set per declared checkpoint, and moving the selection from one
    checkpoint to another is a different configuration evaluated on the same window.
    Identity on the training hash alone would read that as the same generation and let both
    stand.
    """
    import sqlite3

    db_path = Path(case_dir) / "run_log" / "registry.db"
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
        rows = conn.execute(
            """
            SELECT p.prediction_hash, p.training_hash, p.checkpoint_kind, p.checkpoint_value,
                   t.config_name, t.spec_json
            FROM prediction_sets p
            JOIN training_runs t ON t.training_hash = p.training_hash
            WHERE p.split = 'holdout'
            ORDER BY p.prediction_hash
            """
        ).fetchall()
    return [
        {
            "prediction_hash": prediction_hash,
            "training_hash": training_hash,
            "checkpoint": (checkpoint_kind, checkpoint_value),
            "config_name": config_name,
            "status": holdout_refit_status(training_spec_json),
            "refitted": holdout_refit_status(training_spec_json) == "refit",
        }
        for (
            prediction_hash,
            training_hash,
            checkpoint_kind,
            checkpoint_value,
            config_name,
            training_spec_json,
        ) in rows
    ]


@dataclass(frozen=True)
class HoldoutGenerationsToRetire:
    # 中文说明
    # 一次留出运行在其窗口上查到的已有登记记录分为三组。
    #
    # 之所以要分组，是因为各组适用的规则不同。旧代码只处理第一组：它按 ``refitted`` 筛选已登记的代次，因此凡是未被判定为重拟合的记录，都不会触发拒绝，也不会进入随后的删除步骤。没有任何环节负责移除这类记录。2026-08-30 手动删除 `us_firm_characteristics` 的一条过时记录时，留下的说明就指出了这一点：下一个执行到这个阶段的案例同样会多出第二代记录，而整个流程依旧不会给出提示。
    """What a holdout run finds already registered against its window, in three buckets.

    Splitting them is the point. The rule that governs each is different, and the code this
    replaces had only the first bucket - it filtered the registered generations on
    ``refitted``, so a row that was NOT a refit was invisible to the refusal and invisible
    to the deletion that follows it. Nothing owned removing one, and the note written when a
    stale `us_firm_characteristics` row was removed by hand on 2026-08-30 said exactly that:
    the next case study to reach the stage would accumulate the same second generation and
    the same silence.
    """

    superseded: tuple[dict[str, Any], ...]
    """Refits of a *different* configuration on the same window.

    A second holdout evaluation, and replacing one is a research decision rather than
    maintenance: deleting the rows does not undo having observed them. Whoever owns the
    sweep decides, which is what the notebooks' ``REPLACE_HOLDOUT`` switch is for.
    """

    not_out_of_sample: tuple[dict[str, Any], ...]
    """Rows whose training run records a CV split that is not the holdout.

    Two different things produce this record and it cannot separate them. One is a
    validation-fitted model publishing over the holdout window, the defect `29f13165`
    fixed, which is not a holdout evaluation at all. The other is a genuine refit filed
    under the validation training identity, which is what the retired
    `20_strategy_synthesis/holdout.py::generate_holdout`, deleted on 2026-09-12, did -
    it built a holdout fold,
    trained on it, then registered the predictions against `candidate["training_hash"]`.
    Removing it removed the producer; the rows it already wrote are why this bucket stays.

    So this bucket is refused rather than deleted. A row in it may not be reported as a
    holdout result, because on the first reading nothing out of sample was measured and on
    the second the identity is wrong; but deleting it automatically would, on the second
    reading, destroy a real evaluation on the strength of a record that is known to be
    unreliable for exactly this distinction.
    """

    unattributable: tuple[dict[str, Any], ...]
    """Rows whose training run records no CV split, so neither can be concluded.

    Refused, and with no way past: a missing specification is not evidence that a run was
    not refitted, and there is nothing recorded to adjudicate from.
    """


def holdout_generations_to_retire(
    case_dir: str | Path,
    *,
    this_generation: tuple[str, tuple[Any, Any]],
) -> HoldoutGenerationsToRetire:
    # 中文说明
    # 按实际适用的规则，划分留出窗口已登记的结果。
    #
    # ``this_generation`` 是即将登记的运行的 ``(training_hash, (checkpoint_kind, checkpoint_value))``；与它相同的代次就是本次运行，不进入任何一组。
    """Divide what is already registered against the holdout window by what governs it.

    ``this_generation`` is ``(training_hash, (checkpoint_kind, checkpoint_value))`` for the
    run about to be registered; a generation equal to it is this run and is in no bucket.
    """
    superseded, not_out_of_sample, unattributable = [], [], []
    for row in registered_holdout_generations(case_dir):
        if (row["training_hash"], row["checkpoint"]) == this_generation:
            continue
        if row["status"] == "refit":
            superseded.append(row)
        elif row["status"] == "not_out_of_sample":
            not_out_of_sample.append(row)
        else:
            unattributable.append(row)
    return HoldoutGenerationsToRetire(
        superseded=tuple(superseded),
        not_out_of_sample=tuple(not_out_of_sample),
        unattributable=tuple(unattributable),
    )


class HoldoutWindowSpent(RuntimeError):
    # 中文说明
    # 拒绝对案例仍称作“未见数据”的窗口进行第二次评估。
    """A second evaluation of a window this case study reports as unseen was refused."""


def refuse_a_second_look(
    retire: HoldoutGenerationsToRetire,
    *,
    this_configuration: str,
    this_training_hash: str,
    checkpoint: tuple[Any, Any],
    retiring: Sequence[str] = (),
) -> tuple[dict[str, Any], ...]:
    # 中文说明
    # 默认拒绝再次评估已使用的留出窗口，除非明确点名将要替代的记录。
    #
    # 覆盖拒绝须逐代次指定。若只用一个布尔开关，很容易一次开启后长期不关，使保护形同虚设。明确点名预测集，意味着每次覆盖都是针对某个需要先行核查的窗口。``retiring`` 是操作者接受停用的预测哈希序列，只有与实际登记状况完全相符才继续。
    #
    # 返回将停用的行，使调用者可在渲染页面中列出。若刻意进行第二次查看，读者应在页面看到说明；若仅出现在启动命令中，登记库表面可能只显示窗口的一次评估，读者无法知道实际发生过两次。
    #
    # 只有 ``superseded`` 状态允许显式替代。另两组无法靠点名哈希作决定：
    #
    # * ``unattributable``：训练没有记录交叉验证划分，无法确认是否曾为留出期重拟合。点名它就等于断言一个登记库并未记载的事实。
    # * ``not_out_of_sample``：可能是验证期拟合的模型被发布至留出窗口，也可能是重拟合错登为验证身份，两者无法区分。强行覆盖所允许的就不只是第二次查看，还会允许将一个可能从未真正样本外的结果报告为样本外结果。
    """Refuse a second evaluation of a spent holdout window, unless it is named.

    The default is refusal, and the override is per generation rather than per run. A
    boolean would be set once and left set, and the guard would then be decorative; naming
    the prediction set means each override is a statement about one window that somebody had
    to look up. ``retiring`` is a sequence of prediction hashes the operator accepts
    retiring, and the run proceeds only when it names exactly what is registered.

    Returns the rows being retired, so the caller can put them in the render. A second look
    that proceeds deliberately has to say so where a reader sees it, not only in the launch
    line - the registry would otherwise show one evaluation of the window and a reader would
    have no way to learn there had been two.

    Only ``superseded`` is overridable. The other two buckets are not a decision anybody can
    make by naming a hash:

    * ``unattributable`` - the training runs record no CV split, so whether they were
      refitted for the holdout cannot be established either way. Naming one asserts a fact
      the registry does not hold.
    * ``not_out_of_sample`` - the row is either a validation-fitted model published over the
      window or a refit filed under its validation identity, and the registry cannot tell
      those apart. An override here would not authorize a second look; it would authorize
      reporting something that may never have been out of sample.
    """
    if retire.unattributable:
        raise HoldoutWindowSpent(
            "the holdout window carries prediction sets whose training runs record no CV "
            "split, so whether they were refitted for the holdout cannot be established: "
            + ", ".join(
                f"{row['prediction_hash']} (training {row['training_hash']})"
                for row in retire.unattributable
            )
            + ". Establish what produced them before registering another evaluation on the "
            "same window. This is not what `retiring` is for: naming one of these would "
            "assert something the registry does not record."
        )
    if retire.not_out_of_sample:
        raise HoldoutWindowSpent(
            "the holdout window carries prediction sets whose training runs declare a CV "
            "split other than the holdout: "
            + ", ".join(
                f"{row['prediction_hash']} ({row['config_name']}, training {row['training_hash']})"
                for row in retire.not_out_of_sample
            )
            + ". Each is either a validation-fitted model published over the window, which "
            "is not an out-of-sample result, or a refit registered under its validation "
            "training identity, and the registry cannot tell those apart. Resolve it "
            "through the registry's own lifecycle, which records that the row was retired."
        )

    registered = {row["prediction_hash"] for row in retire.superseded}
    named = dict.fromkeys(retiring)

    unknown = [hash_ for hash_ in named if hash_ not in registered]
    if unknown:
        raise HoldoutWindowSpent(
            f"the run authorizes retiring {', '.join(unknown)}, which this window does not "
            "carry. An override that names something absent is either aimed at another case "
            "study or has outlived the generation it was written for, and either way it "
            "would sit in the launch line authorizing whatever arrives next. Registered "
            "here: " + (", ".join(sorted(registered)) or "nothing") + "."
        )

    unnamed = [row for row in retire.superseded if row["prediction_hash"] not in named]
    if unnamed:
        kind, value = checkpoint
        raise HoldoutWindowSpent(
            "the holdout window already carries a refit of a different configuration: "
            + ", ".join(
                f"{row['prediction_hash']} ({row['config_name']}, training {row['training_hash']})"
                for row in unnamed
            )
            + f". This run would evaluate {this_configuration} (training "
            f"{this_training_hash}, checkpoint {kind}={value}) on the same window, which "
            "would be a second configuration measured on a period this case study reports "
            "as unseen. Deleting the earlier rows does not undo having observed their "
            "result - the selection that produced this configuration may have been informed "
            "by the earlier holdout number, and no deletion reaches that. To take the second "
            "look deliberately, name what is being retired: "
            "RETIRE_HOLDOUT_GENERATIONS:json="
            + json.dumps(sorted(row["prediction_hash"] for row in unnamed))
            + ". The run then records it where a reader sees it."
        )
    return retire.superseded


# 这里列出留出重拟合允许改变的全部字段。其余一切都须与验证运行相同，因为留出的定义是把*这个配置*在较晚窗口重拟合，不能仅因另一运行同名就视为同一配置。
#
# cv                        定义重拟合的划分、各折、身份和请求
# expected_prediction_keys  由各折的划分推导，故随 cv 改变
# input_data_spec           含逐折划分及相应指纹。其中的 `artifacts` 仍通过顶层重复保存的 `feature_artifacts` 核验。
# runtime_identity          实际运行环境
# source_identity           执行该运行的笔记本与提交
# model.effective_params_by_fold   以折号为键，而重拟合会重新编折号
#
# 有意列出排除字段而非允许字段。将来新增字段默认也参加比较，规格越丰富检查就越完整，避免新字段在不知情时被忽略。
# 此处仅列出因分折之外的原因而可能有别的字段：请求的交叉验证规格、输入来源及两项身份标记。由分折推导的字段另从 `FOLD_DERIVED_FIELDS` 读取，该声明列出留出重拟合必须重新计算的字段。
_REFIT_MAY_CHANGE = frozenset({"cv", "input_data_spec", "runtime_identity", "source_identity"})


def _refit_comparable(training_spec_json: str | None) -> dict | None:
    # 中文说明
    # 将训练规格缩减至重拟合必须保留的一组属性。
    #
    # 跳过分折派生字段时直接读取留出推导程序用来写出它们的同一元组。此前手动同步的清单只覆盖三项中的两项，还比较了 `macro_context.resolved_fold_digest`。`_resolved_macro_digest` 根据 `case.splits` 计算该摘要，所以正确重拟合时它本就应改变；唯一一次到达该检查的留出运行，竟因改变了本来就必须改变的字段而遭拒。
    #
    # 仅排除指定子字段，绝不排除整个容器。`macro_context` 下另外五项是宏观*配置*：`series`、`policy`、`alignment`、`availability_lag_days`、`version`。若其中任何一项改变，就不再是此规格的重拟合。
    """A training specification reduced to what a refit must preserve.

    The fold-derived fields are skipped by reading the same tuple the holdout deriver writes
    them from, rather than by a list kept in step with it by hand. The hand-kept list matched
    two of the three and compared `macro_context.resolved_fold_digest`, which
    `_resolved_macro_digest` computes over `case.splits` - so it differs whenever a refit is
    correct, and the one holdout that reached this check was rejected for changing a field it
    was required to change.

    Scoped to the named subfield, never to its container: the other five entries under
    `macro_context` are the macro *configuration* - `series`, `policy`, `alignment`,
    `availability_lag_days`, `version` - and a run that differs in any of them is not a refit
    of this specification at all.
    """
    if not training_spec_json:
        return None
    # 将导入放在函数内，因为 `case_studies.research` 导入时会连带载入工作区，而本模块也会由没有打开研究的笔记本调用。
    from case_studies.research.holdout import FOLD_DERIVED_FIELDS

    computation = dict(json.loads(training_spec_json).get("computation") or {})
    for key in _REFIT_MAY_CHANGE:
        computation.pop(key, None)
    for container, field in FOLD_DERIVED_FIELDS:
        if container == "computation":
            computation.pop(field, None)
            continue
        nested = dict(computation.get(container) or {})
        if nested:
            nested.pop(field, None)
            computation[container] = nested
    return computation


def is_refit_of(holdout_spec_json: str | None, validation_spec_json: str | None) -> bool:
    # 中文说明
    # 当留出训练运行确实使用验证运行自身的配置重新拟合时，返回 True。
    #
    # SQL 查询可以按模型家族、配置名、标签和检查点筛选，但这四项不足以唯一确定配置。它们构成一个可跨代复用的*名称*：研究所用的特征改变后再重新拟合，新旧运行的这四项取值仍然相同。对当前登记库的统计显示，fx_pairs 有 144 个配置组横跨多个特征产物代次，etfs 有 10 个。因此，在这两个案例中，若仅凭上述四项粗筛，就可能查到用该研究已不再发布的特征拟合的留出结果，并将其误报为所选策略配置的结果。
    #
    # 比较训练规格可以堵住这个缺口。特征产物摘要能识别过时的代次，但检查还涵盖模型超参数、特征名称、任务和抽样方式。这些内容都必须一致，因为其中任何一项有别，留出运行就不再是对所选配置的重拟合。
    #
    # 运行没有登记训练规格时，返回 False。此时无法证明它是一次重拟合，认定留出结果的来源不能靠假设。
    """True when a holdout training run is the validation run's own configuration refitted.

    Family, configuration name, label and checkpoint are what the queries can filter on in
    SQL, and they are not enough to identify a configuration. They are a *name*, and a name is
    reused across generations: refit a study after its features change and the new runs carry
    the same four values as the old ones. Measured on the current registries, fx_pairs has 144
    configuration groups spanning more than one feature-artifact generation and etfs has 10 -
    so on those two case studies the coarse filter alone can return a holdout fitted on
    features the study no longer publishes, and report it as the selected carrier's.

    Comparing the specifications closes that. The feature artifact digests are the field that
    catches the stale generation, but the comparison is deliberately not limited to them: model
    hyperparameters, feature names, the task and the sampling all have to agree too, because a
    holdout that differs in any of them is not a refit of what was selected.

    A run with no recorded specification answers False. It cannot be shown to be a refit, and
    the holdout lineage is not a place to assume.
    """
    holdout = _refit_comparable(holdout_spec_json)
    validation = _refit_comparable(validation_spec_json)
    if holdout is None or validation is None:
        return False
    return holdout == validation


def resolve_holdout_self_backtest(
    case_study: str,
    val_backtest_hash: str,
    *,
    labels: Sequence[str] | None = None,
    admitted: frozenset[str] | None = None,
) -> HoldoutSelfBacktest:
    # 中文说明
    # 查找某次验证策略对应的留出重放；找不到时解释原因。
    #
    # 这是 :func:`_resolve_holdout_self_backtest` 的轻量封装，每种“未找到”结果都先经过 :func:`_refuse_a_selection_disagreement`。若调用者选择的配置与留出笔记本实际运行的配置不一致，应告知这一点，避免误报为尚未生成留出结果。
    #
    # ``labels`` 与 ``admitted`` 是调用者自己限定的筛选范围，诊断时必须保留。预览中仅在部分标签或冻结候选集内选出的配置，可能完全符合该范围。若拿它与不限范围的解析结果比较，就会因为没有回答一个从未被提出的问题而错误拒绝。
    """Find the holdout replay of a validation run's strategy, or say why there is none.

    A thin wrapper over :func:`_resolve_holdout_self_backtest`: every "not found" answer
    goes through :func:`_refuse_a_selection_disagreement` first, so a caller that selected
    a different carrier than the holdout notebooks ran is told that rather than being told
    the holdout has not been produced.

    ``labels`` and ``admitted`` are the caller's own selection scope, and they are carried
    into that diagnosis rather than dropped. A carrier chosen from a preview's label subset
    or from a frozen candidate set is a correct answer within its scope, and comparing it
    against an unrestricted resolution would reject it for disagreeing with a question it
    was never asked.
    """
    found = _resolve_holdout_self_backtest(case_study, val_backtest_hash)
    if found.backtest_hash is None:
        _refuse_a_selection_disagreement(
            case_study, val_backtest_hash, labels=labels, admitted=admitted
        )
    return found


def _resolve_holdout_self_backtest(
    case_study: str,
    val_backtest_hash: str,
) -> HoldoutSelfBacktest:
    # 中文说明
    # 查找准确重放某一验证策略的留出回测，或说明为何找不到。
    #
    # 这是底层查询。调用者应通过 :func:`resolve_holdout_self_backtest`，它会在任何“未找到”的回答上补充筛选结果是否不一致的诊断。
    #
    # 此处是第 6 节留出环节的标准 ``val_rank1_self`` 沿革锚点，即按验证期第 1 名策略在留出预测集上重放得到的回测。按策略规格匹配，而非在共享 ``training_hash`` 的候选中取留出夏普比率最高者，可避免误选额外实验的分配器，尤其是 ``conformal_weighted``：它们共享留出预测集，却偏离验证第 1 名的分配器。若无此保护，某个变体可能只因留出夏普更高而悄悄顶替锚点，随后按标准沿革的留出哈希登记的 ``backtest_paired_metrics`` 中 ``val_rank1_self`` 配对就永远无法找到。
    #
    # 检查点是模型配置的一部分。因此，除了 ``training_hash``，重放还要锁定验证预测集自己的 ``checkpoint_value`` 及 ``checkpoint_kind``。一个训练模型为每个声明的检查点登记一组预测，各组的策略规格又相同，仅凭 ``training_hash`` 便会留下几个无法区分的留出候选。若按留出夏普选其中之一（旧版 ``ORDER BY bm.sharpe DESC`` 正是这样做），就等于看过留出结果再选择配置，这是 ``reference/CASE_STUDY_PIPELINE.md`` 第 6 节明文禁止的。
    #
    # 若锁定沿革后仍有歧义，就抛错，不从中任选。
    """Find the holdout backtest that replays a validation run's strategy, or say why not.

    The lookup itself. Callers go through :func:`resolve_holdout_self_backtest`, which adds
    the selection-disagreement diagnosis to every "not found" answer.

    This is the canonical ``val_rank1_self`` lineage anchor for the section 6 holdout
    closure: the holdout backtest produced by replaying the validation rank-1 strategy on
    the holdout prediction set. Matching by strategy spec, rather than by taking the
    highest holdout Sharpe among candidates sharing the ``training_hash``, keeps the
    lookup robust against experimental side-channel allocators - ``conformal_weighted``
    most of all - that share the holdout prediction set but diverge from the validation
    rank-1's allocator. Without that guard an allocator variant whose holdout Sharpe
    happens to be higher silently displaces the anchor, and the
    ``backtest_paired_metrics`` ``val_rank1_self`` pair, written against the canonical
    lineage's holdout hash, is then never found.

    The checkpoint is part of the model configuration, so the replay is pinned to the
    validation prediction set's own ``checkpoint_value`` and ``checkpoint_kind`` as well
    as its ``training_hash``. One trained model registers one prediction set per declared
    checkpoint and the strategy spec is identical across them, so ``training_hash`` alone
    leaves several indistinguishable holdout candidates. Resolving those by holdout
    Sharpe - which an earlier ``ORDER BY bm.sharpe DESC`` did - reads the holdout to
    choose among configurations, which ``reference/CASE_STUDY_PIPELINE.md`` section 6
    forbids outright.

    Raises when the pinned lineage is still ambiguous, rather than picking one.
    """
    import sqlite3

    from utils.paths import get_case_study_dir

    db_path = get_case_study_dir(case_study) / "run_log" / "registry.db"
    with sqlite3.connect(str(db_path)) as db:
        row = db.execute(
            "SELECT prediction_hash, spec_json FROM backtest_runs WHERE backtest_hash = ?",
            (val_backtest_hash,),
        ).fetchone()
        if row is None:
            return HoldoutSelfBacktest(
                None,
                f"the selected validation backtest {val_backtest_hash} is not registered in "
                f"{case_study}'s run log, so there is nothing to look for a holdout replay of",
            )
        val_pred_hash, val_spec_json = row
        val_strategy = json.loads(val_spec_json).get("strategy", {})

        train_row = db.execute(
            """
            SELECT training_hash, checkpoint_value, checkpoint_kind
            FROM prediction_sets WHERE prediction_hash = ?
            """,
            (val_pred_hash,),
        ).fetchone()
        if train_row is None:
            return HoldoutSelfBacktest(
                None,
                f"the selected validation backtest {val_backtest_hash} names prediction set "
                f"{val_pred_hash}, which is not registered, so the configuration to replay "
                "cannot be identified",
            )
        training_hash, checkpoint_value, checkpoint_kind = train_row

        val_train_row = db.execute(
            "SELECT family, config_name, label, spec_json FROM training_runs "
            "WHERE training_hash = ?",
            (training_hash,),
        ).fetchone()
        configuration = val_train_row[:3] if val_train_row is not None else None
        val_training_spec_json = val_train_row[3] if val_train_row is not None else None
        if configuration is None:
            return HoldoutSelfBacktest(
                None,
                f"the training run {training_hash} behind validation backtest "
                f"{val_backtest_hash} is not registered, so the configuration to look for a "
                "holdout refit of cannot be named",
            )

        # ``IS`` 是 SQLite 可安全处理空值的相等比较。没有检查点维度的配置两边都存 NULL，也应能匹配；``=`` 却会把它排除。
        #
        # 按声明的配置连接。正确生成的留出预测具有新的训练身份，因为它在留出折上重新拟合同一配置，而交叉验证时间区间参与决定身份。所以若只按验证训练哈希匹配，最多只能找到用原验证模型直接给留出期评分的结果，这正是留出期要避免的错误。
        candidates = db.execute(
            """
            SELECT b.backtest_hash, b.spec_json, t.training_hash, t.spec_json
            FROM backtest_runs b
            JOIN prediction_sets p ON b.prediction_hash = p.prediction_hash
            JOIN training_runs t ON t.training_hash = p.training_hash
            WHERE p.split = 'holdout'
              AND p.checkpoint_value IS ?
              AND p.checkpoint_kind IS ?
              AND t.family = ?
              AND t.config_name = ?
              AND t.label = ?
            ORDER BY b.backtest_hash
            """,
            (checkpoint_value, checkpoint_kind, *configuration),
        ).fetchall()

    checkpoint = f"checkpoint {checkpoint_kind}={checkpoint_value}"
    if not candidates:
        return HoldoutSelfBacktest(
            None,
            f"no holdout backtest is registered for the configuration behind validation run "
            f"{val_backtest_hash} ({configuration[0]}/{configuration[1]} on "
            f"{configuration[2]}, {checkpoint}), so the holdout has not been evaluated for "
            "this case study",
        )

    # 需要三个条件，上方 SQL 均无法表达。首先，策略规格必须来自验证运行，保证锚点确实重放所选策略，而非另一个共享留出预测的分配器。其次，背后的训练必须已针对留出期重拟合，因为验证折上拟合的模型也能对留出窗口发布预测，接受这样的结果正好违反留出目的。最后，必须重拟合*本规格*而非仅同名的配置。见 `is_refit_of`，它能防止把基于退役特征代次的留出运行报告为所选配置自己的结果。
    matched = sorted(
        {
            (bh, holdout_training_hash)
            for bh, spec_json, holdout_training_hash, training_spec_json in candidates
            if json.loads(spec_json).get("strategy", {}) == val_strategy
            and training_run_fitted_for_the_holdout(training_spec_json)
            and is_refit_of(training_spec_json, val_training_spec_json)
        }
    )
    if not matched:
        return HoldoutSelfBacktest(
            None,
            f"{len(candidates)} holdout backtests are registered for "
            f"{configuration[0]}/{configuration[1]} on {configuration[2]} ({checkpoint}), and "
            "none of them replays that run's strategy from a run refitted for the holdout "
            "under the same specification, so the anchor is not a replay of what was "
            "selected",
        )
    if len(matched) > 1:
        raise ValueError(
            f"holdout replay for {val_backtest_hash} is ambiguous: "
            f"{[bh for bh, _ in matched]} are all "
            f"{configuration[0]}/{configuration[1]} on {configuration[2]}, refitted for the "
            f"holdout at {checkpoint}, with one strategy spec"
        )
    backtest_hash, holdout_training_hash = matched[0]
    return HoldoutSelfBacktest(backtest_hash, training_hash=holdout_training_hash)


def _refuse_a_selection_disagreement(
    case_study: str,
    val_backtest_hash: str,
    *,
    labels: Sequence[str] | None = None,
    admitted: frozenset[str] | None = None,
) -> None:
    # 中文说明
    # 若调用者未找到留出结果，实际却有*另一种*配置已取得该结果，就抛出异常。
    #
    # 策略分析笔记本若直接按候选各自的夏普列排序，可能选中与 `resolve_solvent_carrier` 不同的配置。不同策略估值的时间段不相同，其各自历史上的夏普比率不可直接比较，直接排名会奖励恰好拥有最有利窗口的候选。cme_futures 在 2026-08-30 重建的 992 项信号、120 项分配、28 项 risk_overlay 回测中，原始指标选中 fwd_ret_21d 上的 latent_factors/sdf，夏普比率 1.274。解析器则选中 fwd_ret_5d 上的 gbm/leaves_31_mse，未经对齐时为 1.236，在各候选均有估值的 1,270 个交易日上比较则为 1.294。
    #
    # 这种差异曾导致不报错却误导人的结果。`17_holdout_predictions` 和 `18_holdout_backtest` 通过 `resolve_solvent_carrier` 选择配置，另一笔记本却索取它们从未运行的配置的留出重放，收到 None 后打印“尚未生成”，尽管真正的留出结果已经在库中。读者因此误以为没有进行留出运行。
    #
    # 只在这一明确情形抛错：被查询的是一个*已登记*且不是标准胜出者的哈希，而标准配置确有留出重放。若案例确实尚未运行留出阶段，照常报告“尚未生成”，因为对按顺序学习的人这很正常。未登记的哈希也保留原答复：运行日志从未见过它，更可能是写死后失效的常数，并非从候选池选出的配置。若解析器本身也得不到答案（例如登记库为空或没有第 1 名），同样保留原结果，避免把缺少留出误报为解析器错误。
    """Raise when a *different* carrier has the holdout the caller could not find.

    A strategy-analysis notebook that ranks its pool's Sharpe column directly can select a
    different configuration than `resolve_solvent_carrier` does - a Sharpe computed over a
    configuration's own available history is not comparable across configurations that
    priced different spans, so the raw ranking rewards whichever candidate had the most
    forgiving window. Measured on cme_futures (992 signal / 120 allocation / 28 risk_overlay
    backtests, rebuilt 2026-08-30): the raw column answered latent_factors/sdf on
    fwd_ret_21d at 1.274, the resolver gbm/leaves_31_mse on fwd_ret_5d at 1.236 raw and
    1.294 once compared over the 1,270 sessions they all price.

    The failure that followed was silent and read as the wrong thing. `17_holdout_predictions`
    and `18_holdout_backtest` resolve through `resolve_solvent_carrier`, so the notebook then
    asked for the holdout replay of a configuration those notebooks never ran, got None, and
    printed "not produced yet" while the holdout sat in the registry. A reader concluded the
    holdout had not been run.

    Only that exact shape raises: a *registered* hash other than the canonical one was asked
    about, and the canonical carrier has a replay. A case study whose holdout stage genuinely
    has not run reports "not produced yet" as before, which is a normal state for anyone
    working the notebooks in order. An unregistered hash keeps its own answer, which is more
    useful than this one - a hash the run log has never seen is a stale constant rather than
    a carrier chosen from a pool. And a resolver that cannot answer - an empty registry, a
    case study with no rank-1 - leaves the original answer standing rather than turning a
    missing holdout into a resolver error.
    """
    import sqlite3

    from utils.paths import get_case_study_dir

    # 只有实际登记的哈希才能算作一次*选择*。若调用者点名运行日志从未见过的回测，`_resolve_holdout_self_backtest` 已准确告知这个事实。这种情况下，更有用的诊断是一个过时的硬编码哈希，而非从候选池选中了另一项配置。
    try:
        db_path = get_case_study_dir(case_study) / "run_log" / "registry.db"
        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as db:
            registered = db.execute(
                "SELECT 1 FROM backtest_runs WHERE backtest_hash = ?", (val_backtest_hash,)
            ).fetchone()
    except sqlite3.Error:
        return
    if registered is None:
        return

    try:
        canonical = resolve_canonical_rank1_lineage(case_study, admitted=admitted, labels=labels)
    except Exception:  # noqa: BLE001 - this diagnoses; it must never replace the real answer
        return
    canonical_hash = canonical.get("val_backtest_hash")
    if not canonical_hash or canonical_hash == val_backtest_hash:
        return
    if canonical.get("holdout_backtest_hash") is None:
        return
    raise RuntimeError(
        f"{case_study}: no holdout replays validation backtest {val_backtest_hash}, but "
        f"{canonical['holdout_backtest_hash']} replays {canonical_hash} - "
        f"{canonical.get('family')}/{canonical.get('config_name')} on "
        f"{canonical.get('label')}, which is what `resolve_solvent_carrier` selects and what "
        "the holdout notebooks ran. This is a selection disagreement, not a missing holdout: "
        "the caller ranked its own pool and chose a different carrier. Resolve the carrier "
        "through `resolve_solvent_carrier`, which re-ranks candidates on exact common "
        "timestamp support and applies LABEL_RESTRICTIONS, UNIVERSE_RESTRICTIONS and "
        "CARRIER_PINS."
    )


def select_holdout_self_backtest(
    case_study: str,
    val_backtest_hash: str,
    *,
    labels: Sequence[str] | None = None,
    admitted: frozenset[str] | None = None,
) -> str | None:
    # 中文说明
    # 若恰好有一个留出重放，返回其哈希，否则返回 ``None``。
    #
    # 为只需要哈希的调用路径保留。若笔记本须告诉读者缺少什么，应使用带有原因的 ``resolve_holdout_self_backtest``。
    """The holdout replay's hash, or ``None`` when there is not exactly one.

    Kept for callers that only need the hash. A notebook that has to tell its reader
    what is missing wants ``resolve_holdout_self_backtest``, which carries the reason.
    """
    return resolve_holdout_self_backtest(
        case_study, val_backtest_hash, labels=labels, admitted=admitted
    ).backtest_hash


class NoSelectableCandidates(RuntimeError):
    # 中文说明
    # 该案例当前没有发布任何可入选的配置。
    #
    # `selectable_validation_candidates` 遇到空候选池时都抛出这种异常。这样，只想知道*有没有*可选配置的调用者可以明确回答“没有”，不必顺带吞掉无关故障。它继承 ``RuntimeError``，与选择器此前抛出的异常兼容，只打印拒绝信息而不单独分支的旧调用无需改动。
    #
    # `has_holdout_predictions` 正需要这种区分：它报告当前前 N 名是否已有对应留出预测。已经初始化的库若没有合格验证回测，是正常的“尚未”，非程序错误。此前它捕获 `ValueError`，因为那是它自己构造候选池时的异常；改走标准选择器后异常类型变了。旧 `20_strategy_synthesis/00_holdout_predictions.py` 把调用放在生成循环处理器之外，曾导致一个未运行的案例阻止其后的所有案例继续。虽然这本笔记本已随第 20 章旧留出生成流程退役，仍应区分尚未就绪和失败。
    """The case study currently publishes no configuration that may be selected.

    Every refusal `selectable_validation_candidates` raises for an empty pool is this
    type, so a caller asking *whether* a selection exists can answer "no" without
    swallowing an unrelated failure. It subclasses ``RuntimeError`` because that is what
    the selector raised before the type existed, and every caller that reports the refusal
    rather than branching on it keeps working unchanged.

    `has_holdout_predictions` is the caller that needs the distinction: it reports whether
    a holdout already covers the current top-N, and an initialised registry with no
    eligible validation backtest is a legitimate "not yet", not an error. It used to catch
    `ValueError`, which is what the pool it built itself raised; routing it through the
    canonical selector changed the type under it. The caller that made this matter was
    `20_strategy_synthesis/00_holdout_predictions.py`, which put the call outside its
    generation loop's handler, so one un-run case study stopped every case study after
    it. That notebook is retired with the rest of Chapter 20's holdout generation; the
    distinction stays because a "not yet" reported as a failure is wrong wherever it is
    read.
    """


SELECTION_STAGES: tuple[str, ...] = ("signal", "allocation", "risk_overlay")
"""The pool a configuration is selected from.

``reference/CASE_STUDY_PIPELINE.md`` section 5: the selected configuration is the
highest validation backtest Sharpe across these three stages, exactly.
``cost_sensitivity`` is a perturbation analysis rather than an alternative strategy and
is excluded; the ``benchmark`` family is excluded separately, below.
"""


def selectable_validation_candidates(
    case_study: str,
    *,
    admitted: frozenset[str] | None = None,
    labels: Sequence[str] | None = None,
    families: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    # 中文说明
    # 列出当前案例有资格入选的全部验证回测，夏普比率高者在前。
    #
    # 应使用唯一实现，因为以前有两条留出选择路径。现已退役的 ``20_strategy_synthesis/holdout.py::select_best_models`` 逐阶段从 ``BacktestExplorer.best`` 构建候选池，本函数的调用者则在 SQL 中建池，仅靠注释维持一致。两者的资格条件不同：一个检查预测侧成员资格，另一个在连接两侧排除退役成员，排序也不同，因此可能为唯一一次留出评估选择不同配置。2026-09-07 对 ``fx_pairs`` 实测：``deep_learning/tcn`` 在 ``fwd_ret_21d`` 上有两项回测的夏普同为 0.2639142245820113，``select_best_models`` 选中 ``9402978117e9``，这里则选中 ``56070f34dff1``。它们是同一模型的两种策略规格，而留出阶段要精确重放策略规格。
    #
    # 按下列顺序判定资格：
    #
    # * 阶段池（:data:`SELECTION_STAGES`）仅取 ``split='validation'``，夏普非空，``family != 'benchmark'``，且不含退化预测集。
    # * 应用 ``LABEL_RESTRICTIONS`` 与 ``UNIVERSE_RESTRICTIONS``；若维护者已记录 ``CARRIER_PINS``，则直接用明确固定的配置取代排名。
    # * ``families`` 与 ``labels`` 是调用者自行缩窄的范围。``labels`` 替代预设标签限制，使预览能在自己限定的范围内解析。
    # * **发布资格**：仅当生产方当前发布的总体仍列出该身份时，该身份才可入选。按成员类型分别查询，连接两侧都要检查。
    # * **扫描明确拒绝的项目**：若扫描实测预测集覆盖的横截面不足以覆盖特征面板所提供的范围，就排除它。读取库中登记的测量，避免再付一次扫描启动成本；两套逻辑曾令解析器采用较宽松的标准。没有记录并不等于已获准，尚未被测量的成员没有行，维持原状。
    #
    # 发布资格问的是“是否属于已发布成员”，它不等价于“不在退役集合中”。从未被任何总体列入的预测也从未被任何总体停用，因此退役排除法会放行，成员资格法会拒绝；实验性、未公开的结果正是这样混入过排名。:func:`published_members_at` 已减去退役成员，因此成员资格检验不会更宽松。若登记库未声明某类总体，会返回 ``None``，该类不加限制；测试夹具及该机制出现之前的旧登记库均属这种情况。
    #
    # 若提供 ``admitted``，就在此限定整个候选集，不能只在获胜后检查它；参见 :func:`resolve_canonical_rank1_lineage`。共同时间戳上的重新排序取决于完整候选范围，而非只取决于最后胜出的一行。
    #
    # 每个候选为字典，含 ``backtest_hash``、``prediction_hash``、``stage``、``training_hash``、``family``、``config_name``、``label``、``sharpe``、``spec_json``。先按夏普降序，同分时纯信号规格排在带仓位配置块的规格之前，最后按 ``backtest_hash`` 升序。这给出全序，两个调用者用同一登记库必然得到相同排名。
    """Every validation backtest this case study may select from, best Sharpe first.

    One implementation, because holdout selection had two. The retired
    ``20_strategy_synthesis/holdout.py::select_best_models`` built its own pool out of
    ``BacktestExplorer.best`` per stage and this function's caller built one in SQL, and
    the two were held together by a comment. They applied
    different eligibility filters - membership on the prediction side there, a
    retired-set exclusion on both sides here - and different orderings, so they could
    name different configurations for the single holdout use. Measured on ``fx_pairs``
    2026-09-07: ``deep_learning/tcn`` on ``fwd_ret_21d`` has two backtests tied at Sharpe
    0.2639142245820113, and ``select_best_models`` answered ``9402978117e9`` while this
    path answered ``56070f34dff1``. Same model, two strategy specifications, and the
    holdout replays the specification exactly.

    Eligibility, in the order it is applied:

    * the stage pool (:data:`SELECTION_STAGES`) on ``split='validation'``, non-null
      Sharpe, ``family != 'benchmark'``, and no degenerate prediction set;
    * ``LABEL_RESTRICTIONS`` and ``UNIVERSE_RESTRICTIONS``, or a ``CARRIER_PINS`` entry
      where the owner has recorded one, which supersedes the ranking entirely;
    * ``families`` and ``labels``, the caller's own narrowing - ``labels`` replaces the
      declared restriction rather than adding to it, so a preview that narrowed its pool
      resolves inside the pool it narrowed to;
    * **publication**: an identity is selectable only where the population its producer
      publishes still lists it, asked per member kind and on both sides of the join.
    * **what the sweep refused**: a prediction set a sweep measured and dropped for covering
      less than the cross-section its feature panels offered it. Read from the registry
      rather than recomputed, because the check costs what the sweep's startup costs and
      because two implementations of one rule is what let this resolver be the looser of the
      two. Absence is not admission: a member no sweep has measured has no row and is left
      where it is.

    Publication is the membership question, not the exclusion one, and the two are not
    the same set. A prediction that no population ever listed was retired by nobody, so
    an exclusion set admits it and a membership set does not - which is how an
    experimental result its case study never published reaches a ranking.
    :func:`published_members_at` already subtracts what is retired, so membership is
    never the weaker test; where a registry declares no population of a kind it answers
    ``None`` and that kind places no constraint, which is the state of a fixture or of a
    registry written before the mechanism existed.

    ``admitted``, when given, is applied here rather than checked against the winner
    afterwards - see :func:`resolve_canonical_rank1_lineage`, whose common-support
    re-ranking is decided by the whole field and not only by the row that wins.

    Each candidate is a dict with ``backtest_hash``, ``prediction_hash``, ``stage``,
    ``training_hash``, ``family``, ``config_name``, ``label``, ``sharpe`` and
    ``spec_json``. Ordering is Sharpe descending, then the signal-only specification
    ahead of one carrying an allocation block, then ``backtest_hash`` ascending - a total
    order, so two callers ranking the same registry cannot disagree.
    """
    import sqlite3

    from case_studies.research.population import published_members_at
    from case_studies.utils.notebook_contracts import (
        predictions_the_sweep_refused,
    )
    from utils.paths import get_case_study_dir

    case_dir = get_case_study_dir(case_study)
    db_path = case_dir / "run_log" / "registry.db"
    label_filter = tuple(labels) if labels is not None else LABEL_RESTRICTIONS.get(case_study)
    universe_pin = UNIVERSE_RESTRICTIONS.get(case_study)
    carrier_pin = CARRIER_PINS.get(case_study)
    columns = (
        "backtest_hash",
        "prediction_hash",
        "stage",
        "training_hash",
        "family",
        "config_name",
        "label",
        "sharpe",
        "spec_json",
    )

    base_select = """
        SELECT b.backtest_hash, b.prediction_hash, b.stage,
               t.training_hash, t.family, t.config_name, t.label,
               bm.sharpe, b.spec_json
        FROM backtest_runs b
        JOIN backtest_metrics bm ON bm.backtest_hash = b.backtest_hash
        JOIN prediction_sets p ON p.prediction_hash = b.prediction_hash
        JOIN training_runs t ON t.training_hash = p.training_hash
        JOIN prediction_metrics pm ON pm.prediction_hash = p.prediction_hash
    """
    # 若某个回测的夏普比率只覆盖比同类更少的决策日，实际衡量的是不同样本，不能和它们一起排名（`reference/CASE_STUDY_PIPELINE.md` 第 10 节）。`select_best_models` 经 `BacktestExplorer.best` 执行了这道检查，但本解析器原本没有，这也是两条路径候选池不同的原因之一。合并实现时选用较严格的方法。2026-09-07 在九个正式登记库实测：从 etfs 的 2,038 条参与排名记录中排除 18 条，其他案例没有排除任何记录，各案例第 1 名均未改变。
    #
    # 未沿用探索器的另一项要求 `num_trades > 0`。它不属于选择规则，持仓为零的时期也是一次零收益观测，并非弃权；在九个登记库里这条规则均未排除任何记录。
    #
    # 最大值应在*已发布总体内部*计算。门槛保留 `ic_n_days` 等于相应 `(split, family, label)` 组内最大值的记录。若在整表求最大，一组已停用的预测可能因为测过更长窗口而定下更高门槛，使同一标签及家族当前生效的每条记录都被 SQL 排除。事后再筛发布资格也无法挽回，因为查询根本没有返回它们。`BacktestExplorer.best` 正因如此将总体直接传入查询；合并选择器时若漏掉，会使那个重拟合后折数改变的案例出现回归。
    published_predictions = published_members_at(case_dir, member_kind="prediction")
    if published_predictions is not None and not published_predictions:
        raise NoSelectableCandidates(
            f"{case_study} declares prediction populations and publishes no prediction "
            "identities, so there is nothing it may select. Re-run the stage that publishes "
            "them rather than ranking over an empty population."
        )
    coverage_params: tuple = ()
    if published_predictions is None:
        coverage_bar = full_coverage_prediction_sql("p", "t", "pm")
    else:
        coverage_bar = full_coverage_prediction_sql(
            "p", "t", "pm", population_subquery="SELECT value FROM json_each(?)"
        )
        coverage_params = (json.dumps(sorted(published_predictions)),)

    if carrier_pin:
        # 事先记录并固定的策略配置：直接解析到指定验证回测，无须按跨阶段最大夏普取第 1 名。维护者的明确指定属于验证阶段选择；当前沿革究竟采用哪一项，待所有模型生产任务完成后再决定。
        val_sql = base_select + (
            " WHERE b.backtest_hash LIKE ?"
            " AND p.split = 'validation'"
            " AND bm.sharpe IS NOT NULL"
            + degenerate_prediction_sql("p.prediction_hash")
            + coverage_bar
            + " ORDER BY bm.sharpe DESC, b.backtest_hash ASC"
        )
        params: tuple = (carrier_pin + "%",) + coverage_params
    else:
        stages = ",".join("?" for _ in SELECTION_STAGES)
        val_sql = base_select + (
            f" WHERE b.stage IN ({stages})"
            " AND p.split = 'validation'"
            " AND bm.sharpe IS NOT NULL"
            " AND t.family != 'benchmark'"
            + degenerate_prediction_sql("p.prediction_hash")
            + coverage_bar
        )
        params = tuple(SELECTION_STAGES) + coverage_params
        if label_filter:
            placeholders = ",".join("?" for _ in label_filter)
            val_sql += f" AND t.label IN ({placeholders})"
            params += tuple(label_filter)
        if families:
            placeholders = ",".join("?" for _ in families)
            val_sql += f" AND t.family IN ({placeholders})"
            params += tuple(families)
        if universe_pin:
            val_sql += " AND json_extract(b.spec_json, '$.strategy.signal.universe_filter') = ?"
            params += (universe_pin,)
        # 同分处理：若多行的夏普比率完全相同，优先选择纯信号规格（无仓位配置块）。例如，等权基准的等权选择与仓位配置阶段的 equal_weight 重跑使用同一组预测，两者在经济上等价。留出回测按这一纯信号规格重放，因此标准配置沿革的验证结果可与其留出结果合并分析。最后以 ``backtest_hash`` 为排序键，使排序结果确定。
        val_sql += (
            " ORDER BY bm.sharpe DESC,"
            " (json_extract(b.spec_json, '$.strategy.allocation') IS NULL) DESC,"
            " b.backtest_hash ASC"
        )

    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        rows = db.execute(val_sql, params).fetchall()
    finally:
        db.close()
    candidates = [dict(zip(columns, row, strict=True)) for row in rows]

    # 被替换的代次仍可能内部完整，在身份模式版本上仍标作 `current`，也仍能排名。`identity_status` 只说明登记库认识这条记录，不能说明生产者当前仍发布它；后者要从总体沿革读取。若不作此检验，可能从退役代次解析到策略配置。fx_pairs 曾重建仓位配置阶段，却仍把旧 conformal-v2 回测排在首位，所有下游笔记本随后都因无法复现而拒绝它，没有选到实际生效的代次。
    #
    # 连接两侧都要查，因为退役代次可从任一侧进入排名。回测侧较直观，预测侧曾长期漏检：若重拟合并未改变任何数值（只重标、换键或复现输入），就会以新身份发布逐值相同的预测，新旧记录的夏普连最后一位都相同。完全同分时，ORDER BY 可能返回任一行，实际曾恰好返回退役项。对 sp500_equity_option_analytics 实测：三项候选夏普同为 1.965796084396144，解析器选中了已被替代代次的训练，随后整套 17 点成本曲面都登记在其上。
    #
    # 要记住同分*按构造必然出现*：只要重拟合不改数值，任何曾替换过总体的研究路径都会暴露于这个问题。没有同分时看不见缺陷，有同分时却悄悄返回错误结果，故能长期不被发现。
    #
    # 两种成员类型都须按*名称*分别询问，不可全局判断。“曾被某人停用且当前任何总体都未列出”乍看等价，实则不然。一个身份可以合法出现在多个名称下，而缩减运行或预览可将自身冻结快照永久保持生效。
    ranked = len(candidates)
    published_backtests = published_members_at(case_dir, member_kind="backtest")
    if published_backtests is not None and not published_backtests:
        raise NoSelectableCandidates(
            f"{case_study} declares backtest populations and publishes no backtest "
            "identities, so there is nothing it may select. Re-run the stage that publishes "
            "them rather than ranking over an empty population."
        )
    for key, published in (
        ("backtest_hash", published_backtests),
        ("prediction_hash", published_predictions),
    ):
        if published is None:
            continue
        candidates = [row for row in candidates if row[key] in published]

    # 这里处理扫描实际测量后因覆盖不足而拒绝的预测集。上面的 `full_coverage_prediction_sql` 是这条查询能表达的门槛，它只统计决策日数。即使某个模型家族每天只给标的池中的一半标的评分，它的决策日数也能与覆盖全部标的的家族持平，从而与它们一同参与排名。扫描则逐一对照提供给每个成员的特征面板，剔除覆盖不足的成员。在扫描开始记录这一结果之前，两项规则给出的结果有出入，解析器采用的标准较宽。2026-09-13 在 nasdaq100_microstructure 上实测发现，固定标签后选中的预测集覆盖率为 67.4%，IC 为 -0.00125，而扫描早已停止对它进行回测。
    #
    # 只排除扫描*明确记录*为覆盖不足的成员。从未测量的成员没有记录，维持原状。因此，记录机制出现之前执行扫描的旧登记库仍保留原有候选池，这种库不会仅因没有测量记录便被整个清空。
    refused = predictions_the_sweep_refused(case_dir)
    if refused:
        before_refusals = len(candidates)
        candidates = [row for row in candidates if row["prediction_hash"] not in refused]
        if before_refusals and not candidates:
            named = "; ".join(
                f"{member} {reason.splitlines()[0]}" for member, reason in sorted(refused.items())
            )
            raise NoSelectableCandidates(
                f"Every one of the {before_refusals} live validation backtests for "
                f"{case_study} stands on a prediction set the sweep measured and dropped for "
                f"covering less than the cross-section its feature panels offered it: {named}. "
                "Selecting one of these would carry the case study on a prediction the sweep "
                "will not backtest. Re-run the fitting stages rather than ranking them."
            )

    if admitted is not None:
        admitted_before = len(candidates)
        candidates = [row for row in candidates if row["backtest_hash"] in admitted]
        if admitted_before and not candidates:
            raise NoSelectableCandidates(
                f"None of the {admitted_before} live validation backtests for {case_study} "
                f"is among the {len(admitted)} the frozen candidate set admits. The set and "
                "the registry describe different sweeps; re-freeze the set rather than "
                "selecting outside it."
            )
    if ranked and not candidates:
        raise NoSelectableCandidates(
            f"Every one of the {ranked} ranked validation backtests for {case_study} belongs "
            "to a superseded generation or to none the case study publishes, on the backtest "
            "side or the prediction side. The stages have been rebuilt and nothing was "
            "re-registered under a name still in force, so there is no configuration this "
            "case study currently publishes. Re-run the validation stages rather than "
            "selecting a retired one."
        )
    if not candidates:
        # 明确指出哪项限制清空了集合。固定配置特别容易悄悄造成完全空集：它用回测哈希前缀匹配，而哈希包括整套策略规格，重建扫描就会生成新哈希。因此按旧库指定的前缀可能一个都匹配不到，这也是笔记本中第一个触及该问题的单元。以前只报告标签过滤，会把读者误引向并非原因的 LABEL_RESTRICTIONS。
        if carrier_pin:
            raise NoSelectableCandidates(
                f"Carrier pin {carrier_pin!r} for {case_study} matches no validation "
                f"backtest in {db_path}. A pin is a backtest-hash prefix and every "
                "hash changes when the sweep is rebuilt, so a pin outlives at most "
                "one rebuild. Re-derive it from the current registry, or remove the "
                "entry from CARRIER_PINS to select by validation Sharpe."
            )
        raise NoSelectableCandidates(
            f"No validation rank-1 candidate for {case_study} (label_filter={label_filter})"
        )

    return _rank_on_common_support_where_a_conformal_candidate_is_present(case_study, candidates)


def _rank_on_common_support_where_a_conformal_candidate_is_present(
    case_study: str, candidates: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    # 中文说明
    # 需要时，在各候选精确共有的时间戳上重新排序。
    #
    # 各种保形校准都会暂时空仓，版本差别仅在持续多久。``walk_forward_v2`` 使用更早完整折来校准，而最早一折之前无折可用，因此会空过整折。``walk_forward_v3`` 改用该折内部已经历的历史校准，把空仓缩短至预热期，例如 8 小时时间网格上三个决策，但没有完全消除。候选若前 N 次决策没有持仓，就记录 N 个严格为零的收益，而其他分配器按完整区间衡量，所以两种版本均需对齐共同观察区间后再排名。
    #
    # 此前按版本判断同时决定两个问题，两处均错。用作触发器时，它会对全为 v3 的候选集关闭依然需要的对齐；用作资格条件时，只要有一个 v2，它又会排除其他 v3 保形候选，实际把现行结果移除了而未予对齐。现直接检查候选集中是否存在保形配置，两处都不再依据版本号。
    #
    # 逻辑放在共享候选集内部，因为影响的是整个顺序。此前仅 ``resolve_canonical_rank1_lineage`` 应用重排，``select_best_models`` 仍按登记夏普读取同一批候选。含保形候选时，两者的资格一致却可能选中不同配置；退化时回退到第 2、第 3 名，它们又按和第 1 名不同的标准排序。
    #
    # 各候选保留登记的 ``sharpe``，并添加 ``comparison_sharpe``，即在所有候选都有估值的时间戳上计算的夏普。报告筛选所依据指标时若有 ``comparison_sharpe`` 应读它；问登记库原来存的是什么则读 ``sharpe``。
    #
    # ``comparison_sharpe`` 有两种情况下均为 ``None``。``comparison_ruined`` 区分二者，因为处理方式正好相反：
    #
    # ``comparison_ruined is None``
    #     未做重新排序，即候选池没有保形候选。此时仅有登记的 ``sharpe``，调用者应使用它。
    # ``comparison_ruined is True``
    #     已重新排序，但 :func:`rank_returns_on_common_support` 未能为该候选给出夏普。生产方有意将两种状态均记为 ``None``：收益路径因破产被停止，或收益序列退化导致夏普为 NaN。共同后果是没有可用于排名的数字。字段名源自实际遇到的情况：``us_firm_characteristics`` 的 46 条都是从收益路径确认、净值穿零的真实破产，并非来自登记库某个状态列。**禁止在这里回退使用登记的 ``sharpe``，正是破产规则的目的。** 那个数值基于已经不存在的账户余额，沿用就会把破产路径当成仍能偿付的策略参与比较。保留候选行但排在所有未破产者之后，读者能看到它确实比较过，也知道它未获选。
    #
    # 以前会把这个 ``None`` 强制转为浮点数，在唯一同时含有保形和破产候选的案例触发 ``TypeError:
    # float() argument must be a string or a real number, not 'NoneType'``：``us_firm_characteristics`` 的 2,516 项候选中有 46 项，在全体共同估值的 109 个月份（2006-12-29 至 2015-12-31）没有可用夏普。崩溃至少显露了问题；它掩盖的错误回退才更危险。
    """Re-order the field on exact common timestamp support, when one is needed.

    Every conformal calibration abstains, and the version decides only for how long.
    ``walk_forward_v2`` sits out the earliest fold entirely, because it calibrates from
    whole earlier folds and the earliest has none. ``walk_forward_v3`` calibrates from the
    fold's own elapsed history, which shortens the abstention to a warm-up - three
    decisions on an 8-hourly grid - and does not remove it. A candidate that holds nothing
    for its first N decisions books N returns of exactly zero and is ranked against
    allocators measured over the full span, so the field has to be re-ranked on common
    support either way.

    Reading the version to decide decided two things and was right about neither. As the
    trigger it switched the alignment off for a field of v3 candidates, which still need
    it. As the eligibility test it discarded every v3 conformal candidate from a field that
    also held a v2 one, which removes a live result from the comparison rather than
    aligning it. The version is read by neither: the property that matters is that a
    conformal candidate is present, and it is asked directly.

    This sits inside the shared field rather than in one caller, and that is the point. It
    changes the order, not just the winner: when it lived in ``resolve_canonical_rank1_lineage``
    alone, ``select_best_models`` read the same candidates in stored-Sharpe order, so on a
    case study with a conformal candidate the two agreed on eligibility and could still
    name different configurations - and the degeneracy fallback's rank-2 and rank-3 were
    ordered by a criterion the rank-1 was not.

    Each candidate keeps its registered ``sharpe`` and gains ``comparison_sharpe``, the
    Sharpe over the timestamps every candidate prices. Callers reporting the selection's
    Sharpe want ``comparison_sharpe`` where it is set; callers reporting what the registry
    stored want ``sharpe``.

    ``comparison_sharpe`` is ``None`` in two different states, and ``comparison_ruined``
    separates them, because the correct handling is opposite in each:

    ``comparison_ruined is None``
        No re-ranking ran - there was no conformal candidate in the field - so the
        registered ``sharpe`` is the only Sharpe there is and is what a caller should read.
    ``comparison_ruined is True``
        Re-ranking ran and :func:`rank_returns_on_common_support` returned no Sharpe for
        this candidate. That producer folds two states into one ``None`` deliberately - a
        path stopped at ruin, and a degenerate series whose Sharpe is NaN - because the
        consequence is the same: there is no number to rank on. The name follows the case
        that occurs; on ``us_firm_characteristics`` all 46 are genuine ruin, equity through
        zero, read off the return paths rather than off any registry column. **Falling back to the
        registered ``sharpe`` here is what the ruin rule exists to prevent**: that number
        is computed on a balance that no longer exists, and reading it lets a bankrupt
        path compare as a solvent one. The candidate stays on the frame, ordered below
        every solvent one, so a caller can see it was compared and not selected.

    Coercing that ``None`` to a float is what this used to do, and it raised ``TypeError:
    float() argument must be a string or a real number, not 'NoneType'`` on the one case
    study whose field holds a conformal candidate and ruined candidates at once
    (``us_firm_characteristics``: 46 of 2,516 candidates carry no Sharpe over the 109
    monthly periods, 2006-12-29 to 2015-12-31, that every candidate prices). The crash was
    the honest half of the behaviour; the fallback it hid is the dangerous half.
    """

    def _is_conformal(row: dict[str, Any]) -> bool:
        strategy = json.loads(row["spec_json"]).get("strategy", {})
        allocation = strategy.get("allocation") or {}
        return allocation.get("method") == "conformal_weighted"

    if not any(_is_conformal(row) for row in candidates):
        return [
            {
                **row,
                "comparison_sharpe": None,
                "comparison_n_periods": None,
                "comparison_ruined": None,
            }
            for row in candidates
        ]

    from case_studies.utils.uncertainty import periods_per_year_from_setup

    common_ranking = rank_backtests_on_common_support(
        case_study,
        [row["backtest_hash"] for row in candidates],
        periods_per_year=int(periods_per_year_from_setup(case_study)),
    )
    rank_rows = {row["backtest_hash"]: row for row in common_ranking.iter_rows(named=True)}
    comparison_n_periods = int(common_ranking["n_periods"][0])
    if any(
        rank_rows[row["backtest_hash"]]["n_periods"] != comparison_n_periods for row in candidates
    ):
        raise RuntimeError("Common-support ranking produced unequal n_periods")
    by_hash = {row["backtest_hash"]: row for row in candidates}

    def _compared(backtest_hash: str) -> dict[str, Any]:
        # None 是生产方对因破产而中止路径的明确返回值，不是待插补的缺失值。保留 None 并附标记，使调用者既不能把它当数字，也无须猜测是哪一种 None。
        sharpe = rank_rows[backtest_hash]["sharpe"]
        return {
            **by_hash[backtest_hash],
            "comparison_sharpe": None if sharpe is None else float(sharpe),
            "comparison_ruined": sharpe is None,
            "comparison_n_periods": comparison_n_periods,
            "comparison_start": rank_rows[backtest_hash]["start"],
            "comparison_end": rank_rows[backtest_hash]["end"],
        }

    return [_compared(backtest_hash) for backtest_hash in common_ranking["backtest_hash"].to_list()]


def resolve_canonical_rank1_lineage(
    case_study: str,
    *,
    admitted: frozenset[str] | None = None,
    labels: Sequence[str] | None = None,
) -> dict[str, Any]:
    # 中文说明
    # 解析案例在验证期的标准第 1 名及其对应的留出结果。
    #
    # 在 stage IN (signal, allocation, risk_overlay) 范围内跨阶段选择验证第 1 名，若已定义 LABEL_RESTRICTIONS 则施加限制。只要存在任何校准版本的保形候选，就在精确共同时间戳上重新排列所有候选（无论本身是否保形），因为保形分配器会在校准前空仓并计零收益。
    #
    # 旧文档曾误称按第 1 名验证训练哈希匹配留出结果。实际 `_resolve_holdout_self_backtest` 以声明的配置连接，即检查点、家族、配置名、标签。正确的留出结果在留出折上重新拟合，必然具有新的训练身份；按验证身份反而只能找到直接拿验证模型给留出评分的情况。随后还有三个后置条件：策略规格与验证运行相同，训练确实针对留出期重拟合，且相对验证训练规格满足 `is_refit_of`。最后一项能排除使用退役特征代次的留出。旧说明容易令审计者误以为仅做名称匹配，实际检验严格得多。
    #
    # 各 strategy_analysis 笔记本都应使用此函数。写死的哈希每次重建扫描都会失效，忘记应用 LABEL_RESTRICTIONS 的查询还会把诊断标签误报为第一，例如 sp500_options 的 fwd_ret_10d 夏普约 9.7。
    #
    # 若提供 ``admitted``，它是案例冻结的可选回测哈希集合，即 ``CandidateSet`` 的成员。必须在排名前应用，不能只在排名后检查赢家。保形分支把每条序列缩到所有候选共同的时间戳；即使某个候选永远不会胜出，它仍影响交集范围，也就可能改变哪个合格候选获胜。事后检查可能通过，答案却已被原本不合格的行改变。默认 None 让整个登记库进入候选范围，适用于不冻结集合的案例。
    #
    # 返回字典，含 ``val_backtest_hash``、``val_prediction_hash``、``val_stage``、``val_sharpe``、``training_hash``、``family``、``config_name``、``label``、``holdout_backtest_hash``、``holdout_prediction_hash``、``holdout_sharpe``。尚未有匹配留出记录时，留出相关字段为 None。
    """Resolve the canonical val rank-1 + matching holdout for a case study.

    Cross-stage validation rank-1 is selected over stage IN (signal,
    allocation, risk_overlay) with LABEL_RESTRICTIONS applied where defined.
    When a conformal candidate is present at any calibration version, every
    candidate - conformal or not - is re-ranked on exact common timestamp
    support, because a conformal allocator abstains until it is calibrated and
    books zeros over the abstention.

    The holdout is NOT matched on the rank-1's training hash, which is what this
    sentence used to say. `_resolve_holdout_self_backtest` joins on the declared
    configuration - checkpoint, family, config name, label - because a correctly
    produced holdout carries a new training identity refitted on the holdout fold,
    so matching on the validation identity could only ever find a holdout scored
    from the validation-fitted model. Three post-conditions then bind it: the
    strategy spec must equal the validation run's, the training run must be fitted
    for the holdout, and `is_refit_of` must hold against the validation training
    spec, which is what rejects a holdout fitted on a superseded feature
    generation. The old sentence made the check read as a name match, which is
    weaker than what runs and is the reading an auditor would act on.

    Use this in every strategy_analysis notebook rather than hardcoding hashes -
    hardcoded hashes go stale every time the sweep is rebuilt, and queries that
    forget LABEL_RESTRICTIONS surface the diagnostic-variant rows (sp500_options'
    fwd_ret_10d Sharpe ≈ 9.7) as bogus rank-1 candidates.

    ``admitted``, when given, is the set of backtest hashes a case study has frozen as
    the field this selection may choose from - a ``CandidateSet``'s members. It is applied
    to the candidates BEFORE the ranking, not checked against the winner afterwards,
    because the two are not the same test whenever the conformal branch is taken: the
    common-support ranking restricts every series to the timestamps they all share, so a
    candidate that is never going to win still decides how far the intersection reaches
    and therefore which admitted candidate does. Checking membership after the fact passes
    while the answer has already been changed by a row that was never eligible. Default
    None keeps the whole registry in the field, which is what every case study that
    freezes no set wants.

    Returns a dict with keys ``val_backtest_hash``, ``val_prediction_hash``,
    ``val_stage``, ``val_sharpe``, ``training_hash``, ``family``,
    ``config_name``, ``label``, ``holdout_backtest_hash``,
    ``holdout_prediction_hash``, ``holdout_sharpe`` (holdout fields are
    None when no matching holdout row exists yet).
    """
    import sqlite3

    from utils.paths import get_case_study_dir

    db_path = get_case_study_dir(case_study) / "run_log" / "registry.db"
    # `labels` 会覆盖模块级限制。预览运行用 PREVIEW_LABELS 缩小候选池，旧解析器却不知道这项限制，因此可能在候选池排除的标签上选定配置。这样选出的配置确实不在池中，笔记本便报告找不到它。默认采用已声明的限制，适用于所有标准运行。候选池由 `selectable_validation_candidates` 提供，所有调用共用这一排名，因此为唯一一次留出评估选定的配置是一致的。
    candidates = selectable_validation_candidates(case_study, admitted=admitted, labels=labels)
    val = candidates[0]
    # 候选范围已按最终顺序排列，包括在共同时间戳上的重排，所以直接读取第 1 名，无须重算。只有运行重排时才填入 `comparison_sharpe`，它是各候选都能估值的时间戳上的夏普，也是唯一可用于横向比较的夏普。
    # 若第 1 名已经破产，就没有可报告的夏普，不能借用登记值。排名将空值放在最后，因此仅有两种可能：全体候选都因破产被停止，或 CARRIER_PINS 将范围缩小到某个已破产的候选。应修复扫描或重新确定固定配置，本函数不能替代这项选择，所以在此拒绝，避免报告依据已不存在的余额算出的夏普。
    if val.get("comparison_ruined"):
        raise NoSelectableCandidates(
            f"The rank-1 validation candidate for {case_study} ({val['backtest_hash']}) was "
            "stopped at ruin, so it carries no Sharpe over the common support and nothing "
            "measured downstream of it would mean anything. Its registered Sharpe of "
            f"{float(val['sharpe']):.4f} is computed on a balance that no longer exists. "
            "Ruined candidates sort below every solvent one, so reaching this means the whole "
            "field was ruined, or a CARRIER_PINS entry narrowed it to one that was. Fix the "
            "sweep, or re-derive the pin, rather than selecting a bankrupt path."
        )
    val_sharpe = (
        float(val["comparison_sharpe"])
        if val["comparison_sharpe"] is not None
        else float(val["sharpe"])
    )
    comparison_n_periods: int | None = val["comparison_n_periods"]
    comparison_start = val.get("comparison_start")
    comparison_end = val.get("comparison_end")

    val_bh = val["backtest_hash"]
    val_ph = val["prediction_hash"]
    val_stage = val["stage"]
    train_h = val["training_hash"]
    family = val["family"]
    config_name = val["config_name"]
    label = val["label"]

    # 按策略规格将留出回测与验证第 1 名匹配，防止同一留出预测集上附加实验的分配器（如 conformal_weighted）挤走标准沿革。这里直接用底层查询；`_refuse_a_selection_disagreement` 会调用本函数获取标准配置，若此处又走诊断封装，便会递归进入自身，每次加深一层且重新解析整套排名，直至达到递归限制，诊断还会在数百次读库后吞掉 RecursionError。本路径本身就是标准选择，不可能与自己不一致，因此没有需要说明的选择分歧。
    ho_bh = _resolve_holdout_self_backtest(case_study, val_bh).backtest_hash
    ho_ph: str | None = None
    ho_sharpe: float | None = None
    if ho_bh is not None:
        db = sqlite3.connect(str(db_path))
        try:
            ho_row = db.execute(
                """
                SELECT b.prediction_hash, bm.sharpe
                FROM backtest_runs b
                LEFT JOIN backtest_metrics bm ON bm.backtest_hash = b.backtest_hash
                WHERE b.backtest_hash = ?
                """,
                (ho_bh,),
            ).fetchone()
        finally:
            db.close()
        if ho_row is not None:
            ho_ph, ho_sharpe = ho_row

    return {
        "val_backtest_hash": val_bh,
        "val_prediction_hash": val_ph,
        "val_stage": val_stage,
        "val_sharpe": val_sharpe,
        "comparison_n_periods": comparison_n_periods,
        "comparison_start": comparison_start,
        "comparison_end": comparison_end,
        "training_hash": train_h,
        "family": family,
        "config_name": config_name,
        "label": label,
        "holdout_backtest_hash": ho_bh,
        "holdout_prediction_hash": ho_ph,
        "holdout_sharpe": ho_sharpe,
    }


def allocation_method_of(case_study: str, backtest_hash: str | None) -> str:
    # 中文说明
    # 从回测自身的规格读取它声明的分配方法。
    #
    # 页面并列展示分配器名称与夏普时，二者必须来自同一行。`BacktestExplorer.compare_allocators` 返回的是各分配器在不同配置上的*平均*夏普排名，并不能保证首位就是单行最高夏普使用的分配器。扫描会对每个预测和每个分配器改变集中度，均值与最大值自然可能不同。2026-09-07 对各案例分配阶段领先行实测：`etfs` 把 `risk_parity` 写在 0.8769 旁，实际产生这个数字的是 `hrp`；`sp500_equity_option_analytics` 把 `mvo_ledoit_wolf` 写在 2.0408 旁，实际也来自 `hrp`。其余四个案例吻合。
    #
    # 仅将比较缩到该行自己的预测，仍不能彻底解决，因为在同一预测内均值与最大值也可能由不同分配器产生。读取规格可直接确定：每行只有一个分配器。
    #
    # 请对仓位配置阶段的行调用。此阶段若没有配置块，代表重新运行的等权基准；等权也是一种分配决策（``reference/CASE_STUDY_PIPELINE.md`` 第 12 节），因此应明确标示。风险控制阶段也可能无配置块，但含义完全不同，若在此调用会被错误命名。
    #
    # 策略块通过 ``strategy_view`` 读取，不直接索引 ``spec["strategy"]``，从而与 ``compare_allocators`` 对支持哪些规格格式采用一致约定。
    """The allocation method one backtest declares, read from its own specification.

    A page that prints an allocator's name beside a Sharpe has to take both from one row.
    `BacktestExplorer.compare_allocators` cannot supply the pair: it ranks allocators by
    their MEAN Sharpe across the configurations each was run on, so the allocator it puts
    first is routinely not the one on the single highest-Sharpe row - the sweeps vary
    concentration per prediction and per allocator, and mean and maximum then disagree.
    Measured on the production registries 2026-09-07, on each case study's leading
    allocation-stage row: `etfs` printed `risk_parity` beside a Sharpe of 0.8769 that `hrp`
    produced, and `sp500_equity_option_analytics` printed `mvo_ledoit_wolf` beside 2.0408,
    also `hrp`. The other four agreed.

    Scoping the comparison to that row's own prediction narrows the disagreement and does
    not close it, because mean and maximum still differ within one prediction. Reading the
    specification closes it: there is exactly one allocator on the row.

    Ask this of an allocation-stage row. A row there with no allocation block is the
    equal-weight baseline re-run, and equal weight is an allocation decision
    (``reference/CASE_STUDY_PIPELINE.md`` section 12), so it is named rather than left
    blank. A risk-overlay row can also carry no allocation block, meaning something else
    entirely, and this would misname it.

    The strategy block is read through ``strategy_view`` rather than by indexing
    ``spec["strategy"]``, so this and ``compare_allocators`` cannot come to disagree about
    which specification shapes carry one.
    """
    import sqlite3

    from case_studies.utils.backtest_presets import strategy_view
    from utils.paths import get_case_study_dir

    if not backtest_hash:
        return ""
    db_path = get_case_study_dir(case_study) / "run_log" / "registry.db"
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as db:
        row = db.execute(
            "SELECT spec_json FROM backtest_runs WHERE backtest_hash = ?", (backtest_hash,)
        ).fetchone()
    if row is None or not row[0]:
        return ""
    allocation = strategy_view(json.loads(row[0])).get("allocation") or {}
    return allocation.get("method") or "equal_weight"


INSOLVENT_MAX_DRAWDOWN = -1.0
"""Drawdown at or past which a run's equity reached zero.

A long-short book with no margin call keeps compounding through zero, so every
metric a run reports after that point is arithmetic on a balance that no longer
exists - including a Sharpe high enough to top a ranking.
"""


def resolve_solvent_carrier(
    case_study: str,
    *,
    require_solvent: bool = True,
    admitted: frozenset[str] | None = None,
    labels: Sequence[str] | None = None,
) -> dict[str, Any]:
    # 中文说明
    # 取得下游笔记本应运行的配置，以及它的规格和回撤。
    #
    # 成本敏感性、留出预测及留出回测都要使用案例实际报告的配置，即 ``resolve_canonical_rank1_lineage`` 选出的验证第 1 名。让各笔记本独立按登记库排名，分歧已经实际发生：标准解析器会在精确共同时间戳上重新排列严格保形候选，并执行 LABEL_RESTRICTIONS、UNIVERSE_RESTRICTIONS 与 CARRIER_PINS，而简单夏普排名都不执行。一旦二者不一致，成本曲线就会描述章节未报告的策略，策略分析笔记本也查不到其所选配置的成本行。
    #
    # 偿付能力在此而非在标准解析器内部检查，因为两者回答不同问题：解析器确定本案例所讨论的配置，此处确认该配置是否仍有可衡量的表现。破产或未经测量的配置会抛错，有意不递补第二名；否则下游又会运行章节从未报告的配置，重现本函数想解决的分歧。若第 1 名已破产，是否顺延选择由维护者决定，应修复扫描或明确固定配置。
    #
    # ``labels`` 按照 ``LABEL_RESTRICTIONS`` 的方式缩窄候选池，并取代后者。预览笔记本用 ``PREVIEW_LABELS`` 限制自己的候选池，旧解析器却只读取模块级限制，导致可能选中池外标签。此时表面看似缺失结果，其实是两方回答了不同问题。应向两者传入相同限制。
    #
    # 返回 ``resolve_canonical_rank1_lineage`` 的字典，并补上验证第 1 名的 ``spec_json`` 及 ``max_drawdown``。
    """The configuration downstream notebooks run, with its spec and drawdown.

    Cost sensitivity, holdout prediction and holdout backtest all have to run the
    configuration the case study reports, and that configuration is
    ``resolve_canonical_rank1_lineage``'s validation rank-1. Each notebook ranking
    the registry for itself is a standing divergence class rather than a
    hypothetical one: the canonical resolver re-ranks strict-conformal
    candidates on exact common timestamp support and applies LABEL_RESTRICTIONS,
    UNIVERSE_RESTRICTIONS and CARRIER_PINS, and a plain Sharpe ranking beside it
    does none of those. When the two disagree, the cost curve describes a strategy
    the chapter does not report and the strategy-analysis notebook finds no cost
    rows for the carrier it selected.

    Solvency is checked here rather than inside the canonical resolver because the
    two questions are different: the resolver decides which configuration the case
    study is about, and this decides whether that configuration is one anything can
    be measured on. An insolvent or unmeasured carrier raises. It deliberately does
    not fall through to the runner-up - that would hand downstream notebooks a
    configuration the chapter does not report, which is the divergence this
    function exists to close. Selecting past a bankrupt rank-1 is a decision for
    whoever owns the sweep, taken by fixing the sweep or pinning a carrier.

    ``labels`` narrows the candidate pool the same way ``LABEL_RESTRICTIONS`` does and
    replaces it. A notebook run under preview restricts its own pool with ``PREVIEW_LABELS``
    while this resolver read only the module-level restriction, so it could resolve a
    carrier on a label the pool excludes - and the carrier is then simply not found in the
    pool, which reads as a missing result rather than as two different questions. Pass the
    same restriction to both.

    Returns ``resolve_canonical_rank1_lineage``'s dict with ``spec_json`` and
    ``max_drawdown`` for the validation rank-1 added.
    """
    import sqlite3

    from utils.paths import get_case_study_dir

    lineage = resolve_canonical_rank1_lineage(case_study, admitted=admitted, labels=labels)
    backtest_hash = lineage["val_backtest_hash"]

    db_path = get_case_study_dir(case_study) / "run_log" / "registry.db"
    db = sqlite3.connect(str(db_path))
    try:
        row = db.execute(
            """
            SELECT b.spec_json, bm.max_drawdown
            FROM backtest_runs b
            LEFT JOIN backtest_metrics bm ON bm.backtest_hash = b.backtest_hash
            WHERE b.backtest_hash = ?
            """,
            (backtest_hash,),
        ).fetchone()
    finally:
        db.close()
    if row is None:
        raise RuntimeError(
            f"Canonical rank-1 {backtest_hash} for {case_study} is not in backtest_runs "
            f"of {db_path}. The resolver and this lookup read the same registry, so this "
            "means the registry changed under the process."
        )
    spec_json, max_drawdown = row

    if require_solvent:
        if max_drawdown is None:
            raise RuntimeError(
                f"Canonical rank-1 {backtest_hash} for {case_study} has no recorded "
                "max_drawdown, so it cannot be shown to have survived. Re-run the backtest "
                "so its metrics are registered, rather than sweeping a run whose equity path "
                "is unknown."
            )
        if max_drawdown <= INSOLVENT_MAX_DRAWDOWN:
            raise RuntimeError(
                f"Canonical rank-1 {backtest_hash} for {case_study} reached zero equity "
                f"(max_drawdown={max_drawdown:.4f}). Its Sharpe of {lineage['val_sharpe']:.3f} "
                "is computed on a balance that no longer exists, so nothing measured "
                "downstream of it means anything. Fix the sweep, or pin a carrier in "
                "CARRIER_PINS, rather than selecting past this row silently."
            )

    _assert_carrier_calibration_is_current(case_study, backtest_hash, spec_json)

    return {**lineage, "spec_json": spec_json, "max_drawdown": max_drawdown}


def _assert_carrier_calibration_is_current(
    case_study: str, backtest_hash: str, spec_json: str | None
) -> None:
    # 中文说明
    # 拒绝代码已无法执行其保形校准约定的配置。
    #
    # 选择按夏普排名，不关心校准版本；按照退役约定拟合的回测，在约定更正后仍可能入选。下游 ``run_backtest`` 会直接拒绝非当前的 ``calibration_version``，因此最先看到的症状可能是整整一个阶段都因排名第一的配置失败。2026-08-30，``us_firm_characteristics`` 的 52 项保形回测全属退役版本，11 档成本有 11 档全部失败。v3 重拟合碰巧凭表现胜出，因此错误配置实际未被沿用；若没有胜出，原先没有任何防线。
    #
    # 这里抛错，不悄悄跳过。若在解析器内直接排除退役行，会不声不响地改变七个案例报告的配置。选择应由扫描维护者通过按当前校准重新运行阶段作出，不能靠没人看见的过滤器代劳。
    """Refuse a carrier whose conformal calibration the code will not run.

    Selection ranks on Sharpe and knows nothing about calibration versions, so a
    backtest fitted under a retired contract stays selectable after the contract is
    corrected. Nothing downstream can execute it - ``run_backtest`` refuses a
    non-current ``calibration_version`` outright - so the first sign is a whole stage
    failing on a configuration that ranked first. On ``us_firm_characteristics``,
    2026-08-30, all 52 conformal backtests were the retired version and 11 of 11 cost
    levels died; the v3 refit happened to win on merit, so the wrong carrier was never
    actually carried, but nothing would have caught it if it had not.

    This raises rather than selecting past the row. Excluding retired rows inside the
    resolver would change which configuration seven case studies report, silently, and
    that is a decision for whoever owns the sweep - taken by re-running the stage under
    the current calibration, not by a filter nobody sees.
    """
    import json

    from case_studies.utils.conformal import CALIBRATION_VERSION

    if not spec_json:
        return
    try:
        allocation = (json.loads(spec_json).get("strategy") or {}).get("allocation") or {}
    except (TypeError, ValueError):
        return
    recorded = allocation.get("calibration_version")
    if recorded is None or recorded == CALIBRATION_VERSION:
        return
    raise RuntimeError(
        f"Canonical rank-1 {backtest_hash} for {case_study} was fitted under conformal "
        f"calibration {recorded!r}, and the current contract is {CALIBRATION_VERSION!r}. "
        "Nothing downstream can execute it. Re-run the allocation stage so the sweep "
        "holds current-calibration candidates, rather than measuring costs or a holdout "
        "on a configuration that cannot be reproduced."
    )


# ---------------------------------------------------------------------------
# 各主线章节共用的置信区间与淘汰条件辅助函数（三态约定）
# ---------------------------------------------------------------------------

CIStatus = Literal["excludes_zero_strong", "straddles_zero", "no_data"]
GateStatus = Literal["pass", "fail", "no_data"]


def _missing(x: float | None) -> bool:
    # 中文说明
    # 当区间界限或估计量不含可用信息时返回 True。
    #
    # 无法计算配对自助法时会出现 NaN，例如 ``backtest_paired_metrics`` 中缺少配对记录。它必须与 ``None`` 完全同样处理：与 NaN 的比较均为 False，不设保护便会悄悄落入 ``pass``。
    """True when a bound/estimate carries no information.

    NaN reaches these gates whenever a paired bootstrap could not be computed
    (no pair row in ``backtest_paired_metrics``). It must be treated exactly
    like ``None``: every comparison against NaN is False, so an unguarded NaN
    silently falls through to ``pass``.
    """
    return x is None or not np.isfinite(x)


def ci_status(lo: float | None, hi: float | None) -> CIStatus:
    # 中文说明
    # 主线第 3、6、7 节统一采用的三级置信区间判断。
    #
    # `no_data` 仅表示缺少置信区间边界（上游未运行自助法或登记库为 NULL），不能把它解释为效应可信度低。
    """Three-tier CI continuum used uniformly across spine §3 / §6 / §7.

    `no_data` is reserved for missing CI bounds (upstream bootstrap not run
    or registry NULLs); it is *not* a low-credibility classification.
    """
    if _missing(lo) or _missing(hi):
        return "no_data"
    if lo > 0 or hi < 0:
        return "excludes_zero_strong"
    return "straddles_zero"


def gate1_validation_sharpe_geq_zero(sharpe_ci_lo: float | None) -> GateStatus:
    # 中文说明
    # 淘汰条件 1：验证期全时段夏普比率的置信区间下界须 ≥ 0。
    #
    # 若缺少下界则返回 ``no_data``。
    """Kill gate 1: validation full-period Sharpe CI lower bound ≥ 0.

    Returns ``no_data`` when the CI lower bound is missing.
    """
    if _missing(sharpe_ci_lo):
        return "no_data"
    return "pass" if sharpe_ci_lo >= 0 else "fail"


def gate2_holdout_diff_not_excludes_zero_negatively(
    diff_ci_status: CIStatus, sharpe_diff: float | None
) -> GateStatus:
    # 中文说明
    # 淘汰条件 2：留出期策略相对等权基准的夏普差值区间，不得在负侧排除零。
    #
    # 通过：差值区间没有明显排除零，或在正侧明确排除零。失败：区间明确排除零且点估计为负。若差值区间状态为 ``no_data`` 或缺少 ``sharpe_diff``，则记为 ``no_data``。
    """Kill gate 2: holdout strategy-vs-EW Sharpe-diff CI does not exclude
    zero on the negative side.

    Pass: diff CI does not strongly exclude zero, OR strongly excludes zero
    on the positive side. Fail: diff CI strongly excludes zero AND the
    point estimate is negative. ``no_data`` when the diff CI status is
    ``no_data`` or ``sharpe_diff`` is missing.
    """
    if diff_ci_status == "no_data" or _missing(sharpe_diff):
        return "no_data"
    if diff_ci_status == "excludes_zero_strong" and sharpe_diff < 0:
        return "fail"
    return "pass"


def fmt_gate(status: GateStatus) -> str:
    # 中文说明
    # 为打印的淘汰条件摘要生成状态显示文字。
    """Display label for a gate status in printed kill-gate summaries."""
    return {"pass": "PASS", "fail": "FAIL", "no_data": "NO DATA"}[status]


def gate_passes(status: GateStatus) -> bool | None:
    # 中文说明
    # 可序列化为 JSON：通过为 True，失败为 False，no_data 为 None。在 ``strategy_assessment.json`` 中取代 ``bool(gate_pass)``，避免置信区间缺失时被悄悄强制转换为 True。
    """JSON-serializable view: True for pass, False for fail, None for
    no_data. Replaces ``bool(gate_pass)`` in ``strategy_assessment.json``
    so missing-CI cases are not silently coerced to True.
    """
    return {"pass": True, "fail": False, "no_data": None}[status]


# ---------------------------------------------------------------------------
# 留出期指标加载器
# ---------------------------------------------------------------------------


def load_holdout_metrics(case_study: str) -> dict[str, Any]:
    # 中文说明
    # 从登记库读取留出预测与留出回测指标。
    #
    # 返回字典，键为 available、holdout_sharpe、holdout_ic、holdout_cagr、holdout_maxdd、family、config_name、label。如果没有留出数据，各项均为 None。
    """Load holdout prediction + backtest metrics from the registry.

    Returns dict with keys: available, holdout_sharpe, holdout_ic,
    holdout_cagr, holdout_maxdd, family, config_name, label.
    All values are None if no holdout data exists.
    """
    import sqlite3

    from utils.paths import get_case_study_dir

    db_path = get_case_study_dir(case_study) / "run_log" / "registry.db"
    result: dict[str, Any] = {
        "available": False,
        "holdout_sharpe": None,
        "holdout_ic": None,
        "holdout_cagr": None,
        "holdout_maxdd": None,
        "family": None,
        "config_name": None,
        "label": None,
    }
    if not db_path.exists():
        return result

    db = sqlite3.connect(str(db_path))
    try:
        row = db.execute(
            """
            SELECT tr.family, tr.config_name, tr.label,
                   pm.ic_mean,
                   bm.sharpe, bm.cagr, bm.max_drawdown
            FROM prediction_sets ps
            JOIN training_runs tr ON ps.training_hash = tr.training_hash
            LEFT JOIN prediction_metrics pm
                ON ps.prediction_hash = pm.prediction_hash
            LEFT JOIN backtest_runs br
                ON ps.prediction_hash = br.prediction_hash AND br.stage = 'signal'
            LEFT JOIN backtest_metrics bm
                ON br.backtest_hash = bm.backtest_hash
            WHERE ps.split = 'holdout'
            ORDER BY bm.sharpe DESC NULLS LAST, pm.ic_mean DESC NULLS LAST
            LIMIT 1
            """,
        ).fetchone()
        if row:
            holdout_sharpe, holdout_cagr, holdout_maxdd = row[4], row[5], row[6]
            available = (
                holdout_sharpe is not None
                and holdout_cagr is not None
                and holdout_maxdd is not None
            )
            result.update(
                available=available,
                family=row[0],
                config_name=row[1],
                label=row[2],
                holdout_ic=row[3],
                holdout_sharpe=holdout_sharpe,
                holdout_cagr=holdout_cagr,
                holdout_maxdd=holdout_maxdd,
            )
    finally:
        db.close()
    return result


# ---------------------------------------------------------------------------
# 图 1：IC 与信号阶段夏普比率的关系
# ---------------------------------------------------------------------------


def plot_sharpe_waterfall(
    lineage: dict[str, dict],
    *,
    ax: plt.Axes | None = None,
    ci_lo: dict[str, float] | None = None,
    ci_hi: dict[str, float] | None = None,
) -> plt.Figure:
    # 中文说明
    # 锁定配置沿革的瀑布图：信号 → 仓位配置 → 成本 → 风险。
    #
    # 参数
    # ----------
    # lineage : dict
    #     来自 ``BacktestExplorer.champion_lineage()``。
    # ax : plt.Axes，可选
    # ci_lo, ci_hi : dict，可选
    #     按阶段名称索引的分块自助法 95% 置信区间下界和上界。提供这两个参数时，会在各阶段的条形上绘制非对称误差线。
    #
    # 返回值
    # -------
    # plt.Figure
    """Locked lineage waterfall: signal -> allocation -> cost -> risk.

    Parameters
    ----------
    lineage : dict
        From ``BacktestExplorer.champion_lineage()``.
    ax : plt.Axes, optional
    ci_lo, ci_hi : dict, optional
        Block-bootstrap 95% CI bounds keyed by stage name. When supplied,
        plotted as asymmetric error bars on each stage's bar.

    Returns
    -------
    plt.Figure
    """
    stage_order = list(STAGE_SEQUENCE)
    stage_labels = {
        "signal": "Signal",
        "allocation": "Allocation",
        "cost_sensitivity": "Costs",
        "risk_overlay": "Risk Overlay",
    }

    stages: list[str] = []
    stage_keys: list[str] = []
    sharpes: list[float] = []
    annotations: list[str] = []

    for s in stage_order:
        if s not in lineage:
            continue
        info = lineage[s]
        stages.append(stage_labels[s])
        stage_keys.append(s)
        sharpes.append(info["sharpe"])

        if s == "signal":
            method = info.get("signal_method", "")
            top_k = info.get("top_k", "")
            annotations.append(f"{method}\nk={top_k}" if top_k else method)
        elif s == "allocation":
            annotations.append(info.get("allocator", ""))
        elif s == "cost_sensitivity":
            cost = info.get("cost_bps", "?")
            annotations.append(f"{cost} bps")
        elif s == "risk_overlay":
            annotations.append(info.get("risk_name", ""))

    if not stages:
        fig, ax = plt.subplots()
        # 显示文字：无配置沿革数据
        ax.text(0.5, 0.5, "No lineage data", ha="center", va="center")
        return fig

    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 5))
    else:
        fig = ax.figure

    x = np.arange(len(stages))
    colors: list[str] = []
    for i in range(len(sharpes)):
        if i == 0:
            colors.append("#2196F3")
        elif sharpes[i] >= sharpes[i - 1]:
            colors.append("#4CAF50")
        else:
            colors.append("#F44336")

    bars = ax.bar(x, sharpes, color=colors, width=0.6, edgecolor="white", linewidth=0.5)

    # 记录哪些置信区间确实包围点估计，使下文数值标签锚定在条形上缘，防止错误依赖已过时、低于条形顶端的 ``ci_hi``。
    ci_brackets_point: set[int] = set()
    skipped_ci_stages: list[str] = []
    if ci_lo is not None and ci_hi is not None:
        err_lo = []
        err_hi = []
        valid_idx = []
        valid_centers = []
        for i, k in enumerate(stage_keys):
            lo = ci_lo.get(k)
            hi = ci_hi.get(k)
            if lo is None or hi is None:
                continue
            # 稳健性处理：旧引擎运行产生的过时区间可能已不再包围当前点估计。跳过这些区间以免 matplotlib 抛错，但要记录过时状态，让读者从笔记本输出看到数据质量问题，而非只能猜测为何误差线消失。
            if lo > sharpes[i] or hi < sharpes[i]:
                skipped_ci_stages.append(k)
                continue
            ci_brackets_point.add(i)
            valid_idx.append(i)
            err_lo.append(sharpes[i] - lo)
            err_hi.append(hi - sharpes[i])
            valid_centers.append(sharpes[i])
        if valid_idx:
            ax.errorbar(
                np.array(valid_idx),
                np.array(valid_centers),
                yerr=np.array([err_lo, err_hi]),
                fmt="none",
                ecolor="#333333",
                elinewidth=1.2,
                capsize=4,
                zorder=4,
            )
        if skipped_ci_stages:
            warn_the_reader(
                f"dropped CIs not bracketing the point estimate for "
                f"stages={skipped_ci_stages}; rerun uncertainty backfill to refresh.",
                source="plot_sharpe_waterfall",
                key=("waterfall_ci", tuple(skipped_ci_stages)),
            )

    # 数值标签始终置于上缘之上，避免与置信区间误差线重叠
    for i, (bar, val) in enumerate(zip(bars, sharpes, strict=False)):
        # 仅当置信区间确实包围点估计时才用 ci_hi 作为锚点（参见上方 ci_brackets_point）。否则过时的 ``ci_hi`` 可能低于 ``val``，把标签拉进条形。
        if i in ci_brackets_point:
            top = ci_hi[stage_keys[i]]
        else:
            top = max(val, 0)
        offset = max(abs(top) * 0.04, 0.02)
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            top + offset,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    for i in range(1, len(sharpes)):
        delta = sharpes[i] - sharpes[i - 1]
        color = "#4CAF50" if delta >= 0 else "#F44336"
        sign = "+" if delta >= 0 else ""
        anchor = max(sharpes[i], sharpes[i - 1])
        offset = max(abs(anchor) * 0.12, 0.08)
        ax.annotate(
            f"{sign}{delta:.3f}",
            xy=(i - 0.5, anchor + offset),
            ha="center",
            fontsize=9,
            color=color,
            fontweight="bold",
        )

    for i, ann in enumerate(annotations):
        if ann:
            ax.text(
                i,
                -0.03,
                ann,
                ha="center",
                va="top",
                fontsize=8,
                color="gray",
                transform=ax.get_xaxis_transform(),
            )

    ax.axhline(0, color="#9E9E9E", linewidth=0.8, linestyle="--", zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels(stages)
    # 显示文字：夏普比率
    ax.set_ylabel("Sharpe Ratio")
    # 显示文字：配置沿革：各研究阶段的夏普比率
    ax.set_title("Lineage: Sharpe Through Pipeline Stages")

    # 对称留白既容纳正负区间，也容纳超出条形顶端的误差线。
    if ci_lo and ci_hi:
        lo_extents = [ci_lo[k] for k in stage_keys if k in ci_lo and ci_lo[k] is not None]
        hi_extents = [ci_hi[k] for k in stage_keys if k in ci_hi and ci_hi[k] is not None]
        all_lo = list(sharpes) + lo_extents
        all_hi = list(sharpes) + hi_extents
    else:
        all_lo = list(sharpes)
        all_hi = list(sharpes)
    lo_lim = min(all_lo + [0])
    hi_lim = max(all_hi + [0])
    span = hi_lim - lo_lim
    pad = max(span * 0.18, 0.15)
    ax.set_ylim(lo_lim - pad, hi_lim + pad)

    return fig


# ---------------------------------------------------------------------------
# 图 3：集中度曲线（top_k 分析）
# ---------------------------------------------------------------------------


def plot_concentration_curve(
    conc_df: pl.DataFrame,
    *,
    ax: plt.Axes | None = None,
) -> plt.Figure:
    # 中文说明
    # 用夏普比率对 top_k 作图，分析集中度。
    #
    # 参数
    # ----------
    # conc_df : pl.DataFrame
    #     来自 ``BacktestExplorer.concentration_curve()``。
    # ax : plt.Axes，可选
    #
    # 返回值
    # -------
    # plt.Figure
    """Sharpe vs top_k for concentration analysis.

    Parameters
    ----------
    conc_df : pl.DataFrame
        From ``BacktestExplorer.concentration_curve()``.
    ax : plt.Axes, optional

    Returns
    -------
    plt.Figure
    """
    if conc_df.is_empty():
        fig, ax = plt.subplots()
        # 显示文字：无集中度数据
        ax.text(0.5, 0.5, "No concentration data", ha="center", va="center")
        return fig

    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 5))
    else:
        fig = ax.figure

    # 各 top_k 值下的最佳分配器
    best_per_k = conc_df.sort("sharpe", descending=True).group_by("top_k").first().sort("top_k")

    top_k = best_per_k["top_k"].to_numpy()
    sharpe = best_per_k["sharpe"].to_numpy()
    max_dd = best_per_k["max_drawdown"].to_numpy()
    allocators = best_per_k["allocator"].to_list()

    # 夏普比率曲线
    # 显示文字：夏普比率
    ax.plot(top_k, sharpe, "o-", color="#2196F3", linewidth=2, markersize=8, label="Sharpe")

    # 在每个点标出最佳分配器
    for k, s, a in zip(top_k, sharpe, allocators, strict=False):
        ax.annotate(
            a.replace("_", " "),
            (k, s),
            textcoords="offset points",
            xytext=(0, 10),
            fontsize=7,
            ha="center",
            alpha=0.7,
        )

    # 标出最优点
    best_idx = np.argmax(sharpe)
    # 显示文字：最优 k=`{top_k[best_idx]}`
    ax.scatter(
        [top_k[best_idx]],
        [sharpe[best_idx]],
        s=150,
        c="#FF9800",
        zorder=5,
        edgecolors="black",
        linewidths=1,
        label=f"Optimal k={top_k[best_idx]}",
    )

    # 最大回撤使用副坐标轴
    ax2 = ax.twinx()
    # 显示文字：最大回撤
    ax2.plot(top_k, max_dd, "s--", color="#F44336", alpha=0.6, markersize=6, label="Max DD")
    # 显示文字：最大回撤
    ax2.set_ylabel("Max Drawdown", color="#F44336")
    ax2.tick_params(axis="y", labelcolor="#F44336")

    # 显示文字：排名前 K 的标的（组合集中度）
    ax.set_xlabel("Top K (Portfolio Concentration)")
    ax.set_ylabel("Sharpe Ratio")
    # 显示文字：集中度分析：夏普比率与组合所持标的数量的关系
    ax.set_title("Concentration Analysis: Sharpe vs Portfolio Size")
    ax.legend(loc="upper left", frameon=False)
    ax2.legend(loc="upper right", frameon=False)

    return fig


# ---------------------------------------------------------------------------
# 图 4：成本衰减曲线
# ---------------------------------------------------------------------------


def plot_equity_drawdown(
    daily_returns_path: Path,
    *,
    comparison_path: Path | None = None,
    labels: tuple[str, str] = ("Strategy", "Comparison"),
    ax: tuple[plt.Axes, plt.Axes] | None = None,
) -> plt.Figure:
    # 中文说明
    # 两幅图：上方为累计收益，下方为回撤。
    #
    # 参数
    # ----------
    # daily_returns_path : Path
    #     含 ``timestamp`` 和 ``daily_return`` 两列的 Parquet 文件。
    # comparison_path : Path，可选
    #     叠加显示的第二条收益序列，例如扣费前与扣费后。
    # labels : tuple[str, str]
    #     主序列及比较序列的标签。
    # ax : tuple[plt.Axes, plt.Axes]，可选
    #
    # 返回值
    # -------
    # plt.Figure
    """2-panel figure: cumulative return (top) + drawdown (bottom).

    Parameters
    ----------
    daily_returns_path : Path
        Parquet file with ``timestamp`` and ``daily_return`` columns.
    comparison_path : Path, optional
        Second return series for overlay (e.g. pre-cost vs post-cost).
    labels : tuple[str, str]
        Labels for primary and comparison series.
    ax : tuple[plt.Axes, plt.Axes], optional

    Returns
    -------
    plt.Figure
    """
    if ax is None:
        fig, (ax_eq, ax_dd) = plt.subplots(
            2, 1, figsize=(12, 7), sharex=True, height_ratios=[2, 1], layout="tight"
        )
    else:
        ax_eq, ax_dd = ax
        fig = ax_eq.figure

    def _load_and_compute(path: Path):
        df = pl.read_parquet(path).sort("timestamp")
        dates = df["timestamp"].to_numpy()
        rets = df["daily_return"].to_numpy()
        cum = np.cumprod(1 + rets)
        running_max = np.maximum.accumulate(cum)
        dd = cum / running_max - 1
        return dates, cum, dd

    dates, cum, dd = _load_and_compute(daily_returns_path)

    ax_eq.plot(dates, cum, color="#2196F3", linewidth=1.5, label=labels[0])
    ax_dd.fill_between(dates, dd, 0, color="#F44336", alpha=0.3)
    ax_dd.plot(dates, dd, color="#F44336", linewidth=0.8, label=labels[0])

    if comparison_path is not None and comparison_path.exists():
        dates2, cum2, dd2 = _load_and_compute(comparison_path)
        ax_eq.plot(dates2, cum2, color="#FF9800", linewidth=1.2, alpha=0.7, label=labels[1])
        ax_dd.plot(dates2, dd2, color="#FF9800", linewidth=0.8, alpha=0.7, label=labels[1])

    # 标注最严重的回撤
    worst_idx = np.argmin(dd)
    # 显示文字：最大回撤：`{dd[worst_idx]:.1%}`
    ax_dd.annotate(
        f"Max DD: {dd[worst_idx]:.1%}",
        xy=(dates[worst_idx], dd[worst_idx]),
        textcoords="offset points",
        xytext=(20, -10),
        fontsize=9,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#F44336"),
        color="#F44336",
    )

    # 显示文字：累计收益
    ax_eq.set_ylabel("Cumulative Return")
    # 显示文字：净值曲线与回撤走势
    ax_eq.set_title("Equity Curve and Drawdown Profile")
    ax_eq.legend(loc="upper left", frameon=False)

    # 显示文字：回撤
    ax_dd.set_ylabel("Drawdown")
    # 显示文字：日期
    ax_dd.set_xlabel("Date")
    ax_dd.legend(loc="lower left", frameon=False)

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 图 6：留出结果对比（成对哑铃图）
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 评估记录的写入与读取
# ---------------------------------------------------------------------------


def write_strategy_assessment(case_study: str, assessment: dict) -> Path:
    # 中文说明
    # 将 strategy_assessment.json 写入案例结果目录。
    #
    # 参数
    # ----------
    # case_study : str
    #     案例标识。
    # assessment : dict
    #     包含第一轮研究流程结果的评估字典。
    #
    # 返回值
    # -------
    # Path
    #     已写入文件的路径。
    """Write strategy_assessment.json to case study results directory.

    Parameters
    ----------
    case_study : str
        Case study ID.
    assessment : dict
        Assessment dictionary with first-pass pipeline outcome.

    Returns
    -------
    Path
        Path to written file.
    """
    from utils.paths import get_case_study_dir

    results_dir = get_case_study_dir(case_study) / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    assessment["generated_at"] = datetime.now(tz=UTC).isoformat()

    path = results_dir / "strategy_assessment.json"
    path.write_text(json.dumps(assessment, indent=2, default=str))
    return path


def load_strategy_assessment(
    case_study: str,
    *,
    verify_against_registry: bool = True,
) -> dict[str, Any]:
    # 中文说明
    # 加载某个案例的 strategy_assessment.json。
    #
    # 评估 JSON 是汇总缓存，登记库是唯一权威来源；JSON 不能取代登记库。默认 ``verify_against_registry`` 为 True，此时会核查评估中的 ``champion`` 对应的训练运行是否仍在库内；若缺失，就记录数据过时警示。无论是否过时，函数均返回 JSON，由调用者决定如何处理旧评估。
    #
    # 参数
    # ----------
    # case_study : str
    # verify_against_registry : bool，默认为 True
    #     为 True 时，若评估中的领先配置已不在 ``training_runs`` 中，则记录警示。典型原因是重新执行训练扫描生成了新哈希，却没有同步刷新评估 JSON。
    #
    # 返回值
    # -------
    # dict
    #     评估字典，若找不到则为空字典。
    """Load strategy_assessment.json for a case study.

    The assessment JSON is a cached aggregate; the registry is the SSoT
    (registry only, never JSONs). When
    ``verify_against_registry`` is True (default), this function checks that
    the assessment's ``champion`` still exists as a training run in the
    registry and emits a stale-data warning if not. The function returns the
    JSON either way; callers must decide how to treat a stale assessment.

    Parameters
    ----------
    case_study : str
    verify_against_registry : bool, default True
        When True, log a warning if the assessment's champion config no
        longer exists in ``training_runs`` (typical cause: training sweep
        rerun produced new hashes, assessment JSON not refreshed).

    Returns
    -------
    dict
        Assessment dictionary, or empty dict if not found.
    """
    import sqlite3

    from utils.paths import get_case_study_dir

    path = get_case_study_dir(case_study) / "results" / "strategy_assessment.json"
    if not path.exists():
        return {}
    assessment = json.loads(path.read_text())

    if verify_against_registry and assessment:
        champion_source = assessment.get("champion", {}).get("source", "")
        primary_label = assessment.get("primary_label", "")
        if champion_source and "/" in champion_source and primary_label:
            family, config_name = champion_source.split("/", 1)
            db_path = get_case_study_dir(case_study) / "run_log" / "registry.db"
            if db_path.exists():
                con = sqlite3.connect(str(db_path))
                n = con.execute(
                    "SELECT COUNT(*) FROM training_runs "
                    "WHERE family = ? AND config_name = ? AND label = ?",
                    (family, config_name, primary_label),
                ).fetchone()[0]
                con.close()
                if n == 0:
                    warn_the_reader(
                        f"strategy_assessment.json for '{case_study}' is STALE: "
                        f"champion {champion_source}/{primary_label} is not in the "
                        f"registry. Regenerate by running "
                        f"case_studies/{case_study}/*_strategy_analysis.py.",
                        source="load_assessment",
                        key=("stale_assessment", case_study, champion_source, primary_label),
                    )
    return assessment


def load_all_assessments(
    case_studies: list[str] | None = None,
) -> dict[str, dict]:
    # 中文说明
    # 载入所有案例的策略评估。
    #
    # 方便第 20 章进行汇总。
    #
    # 返回值
    # -------
    # dict[str, dict]
    #     各项以案例标识为键。
    """Load strategy assessments for all case studies.

    Convenience for Ch20 aggregation.

    Returns
    -------
    dict[str, dict]
        Keyed by case study ID.
    """
    if case_studies is None:
        case_studies = [
            "etfs",
            "crypto_perps_funding",
            "nasdaq100_microstructure",
            "sp500_equity_option_analytics",
            "us_firm_characteristics",
            "fx_pairs",
            "cme_futures",
            "sp500_options",
            "us_equities_panel",
        ]

    results = {}
    for cs in case_studies:
        v = load_strategy_assessment(cs)
        if v:
            results[cs] = v
    return results


# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------


def compute_cost_bps(setup: dict) -> float:
    # 中文说明
    # 从案例的 setup.yaml 读取以基点表示的单边成本。
    #
    # 按以下顺序确定：
    #
    # 1. ``costs.per_leg_cost_bps_range``：取声明区间的平均值。
    # 2. ``costs.fee_schedule`` 加 ``costs.cost_tiers``：按各费率档权重平均吃单方与挂单方手续费，适用于加密货币等分档结构。
    # 3. ``costs.fee_schedule`` 仅有 taker_bps/maker_bps 时，取简单平均。
    # 4. 最后才显式回退为 ``10.0``。
    #
    # 以 setup.yaml 的声明为准。只有未声明任何费用结构时才取回退值 10.0，应将其标为 setup.yaml 的配置缺口，不能自行默认为 10 个基点。
    #
    # 加密货币案例当前采用优先级 3。此前 `cost_tiers` 曾给出按档位加权约 3.47 个基点的成本，但该块在提交 `2b3bff1a`（清理 setup.yaml 读取逻辑）时被移除；主流币与其他币的分类目前只在 YAML 行内注释里，已非结构化数据。清理后，汇总采用 (taker+maker)/2 = 3.0 个基点是有意的。如果将来要恢复按档位加权，必须在 setup.yaml 中重新加入 `cost_tiers`。
    """Per-leg cost in bps from a case-study setup.yaml.

    Precedence:
    1. ``costs.per_leg_cost_bps_range`` - average of the declared range.
    2. ``costs.fee_schedule`` + ``costs.cost_tiers`` - tier-weighted average
       of taker/maker fees (tiered structures e.g. crypto).
    3. ``costs.fee_schedule`` with only taker_bps/maker_bps - simple average.
    4. Fallback ``10.0`` - explicit last resort.

    setup.yaml is authoritative. The fallback (10.0) is hit only when the
    case study does not declare any cost structure; flag such a case study
    as a setup.yaml gap rather than silently assuming 10 bps.

    Note on crypto (precedence 3 today): the `cost_tiers` block that
    formerly produced a tier-weighted ~3.47 bps was removed in commit
    `2b3bff1a` (setup.yaml reader-cleanup pass) - the majors/alts
    breakdown lives in the inline YAML comment now, not as machine-
    readable data. The simple (taker+maker)/2 = 3.0 bps headline is
    intentional under the post-cleanup config; if a future revision
    wants to recover the tier-weighted average it must reintroduce
    `cost_tiers` to setup.yaml.
    """
    costs = setup.get("costs", {}) or {}
    cost_range = costs.get("per_leg_cost_bps_range")
    if cost_range:
        return sum(cost_range) / len(cost_range)

    fee_schedule = costs.get("fee_schedule", {}) or {}
    cost_tiers = costs.get("cost_tiers", {}) or {}
    if cost_tiers:
        weighted_sum = 0.0
        total_symbols = 0
        for tier in cost_tiers.values():
            tier_fee = tier.get("fee_bps")
            tier_symbols = tier.get("symbols") or []
            if tier_fee is None or not tier_symbols:
                continue
            weighted_sum += tier_fee * len(tier_symbols)
            total_symbols += len(tier_symbols)
        if total_symbols:
            return weighted_sum / total_symbols

    taker = fee_schedule.get("taker_bps")
    maker = fee_schedule.get("maker_bps")
    if taker is not None and maker is not None:
        return (taker + maker) / 2
    if taker is not None:
        return taker
    if maker is not None:
        return maker

    return 10.0


def compute_search_risk_table(explorer) -> pl.DataFrame:
    # 中文说明
    # 构建供展示的搜索风险汇总表。
    #
    # 参数
    # ----------
    # explorer : BacktestExplorer
    #
    # 返回值
    # -------
    # pl.DataFrame
    #     供展示的单列表。
    """Build search-risk summary table for display.

    Parameters
    ----------
    explorer : BacktestExplorer

    Returns
    -------
    pl.DataFrame
        Single-column table for display.
    """
    ctx = explorer.search_context("signal")
    if not ctx:
        return pl.DataFrame()

    dsr = explorer.deflated_sharpe(stage="signal", top_n=1)
    dsr_pval = None
    dsr_sig = None
    if not dsr.is_empty() and "dsr_pvalue" in dsr.columns:
        row = dsr.row(0, named=True)
        dsr_pval = row.get("dsr_pvalue")
        dsr_sig = row.get("significant")

    rows = [
        {"metric": "Total signal backtests", "value": f"{ctx['total']:,}"},
        {"metric": "Champion Sharpe", "value": f"{ctx['champion_sharpe']:.3f}"},
        {"metric": "Median Sharpe", "value": f"{ctx['median_sharpe']:.3f}"},
        {"metric": "90th percentile Sharpe", "value": f"{ctx['p90_sharpe']:.3f}"},
        {"metric": "Champion percentile", "value": f"{ctx['champion_percentile']:.1f}%"},
        {"metric": "% positive Sharpe", "value": f"{ctx['pct_positive']:.1f}%"},
    ]
    if dsr_pval is not None:
        rows.append({"metric": "DSR p-value", "value": f"{dsr_pval:.4f}"})
        rows.append({"metric": "DSR significant", "value": "Yes" if dsr_sig else "No"})

    return pl.DataFrame(rows)


def compute_operating_profile(lineage: dict, setup: dict) -> pl.DataFrame:
    # 中文说明
    # 为部署备忘录生成运行概况表。
    #
    # 参数
    # ----------
    # lineage : dict
    #     来自 ``champion_lineage()``。
    # setup : dict
    #     已载入的 setup.yaml。
    #
    # 返回值
    # -------
    # pl.DataFrame
    """Build operating profile table for deployment memo.

    Parameters
    ----------
    lineage : dict
        From ``champion_lineage()``.
    setup : dict
        Loaded setup.yaml.

    Returns
    -------
    pl.DataFrame
    """
    # 从配置沿革与设置中提取
    cadence = setup.get("evaluation_protocol", {}).get("rebalance_frequency", "monthly")
    top_k = None
    allocator = None
    worst_dd = None

    if "allocation" in lineage:
        top_k = lineage["allocation"].get("top_k")
        allocator = lineage["allocation"].get("allocator")

    # 找出所有阶段中最严重的回撤
    for stage_data in lineage.values():
        dd = stage_data.get("max_drawdown")
        if dd is not None and (worst_dd is None or dd < worst_dd):
            worst_dd = dd

    cost_model = setup.get("cost_model", {})
    cost_bps = cost_model.get("per_leg_cost_bps", None)

    rows = [
        {"property": "Trading cadence", "value": cadence},
        {"property": "Portfolio concentration (top_k)", "value": str(top_k) if top_k else "-"},
        {"property": "Allocator", "value": (allocator or "-").replace("_", " ")},
        {"property": "Cost assumption", "value": f"{cost_bps} bps/leg" if cost_bps else "-"},
        {"property": "Worst drawdown", "value": f"{worst_dd:.1%}" if worst_dd else "-"},
    ]

    return pl.DataFrame(rows)


def classify_holdout_degradation(
    val_sharpe: float | None,
    hold_sharpe: float | None,
) -> str:
    # 中文说明
    # 对留出期表现退化的类型分类。
    #
    # 可能返回 proportional、signal_lost、sign_flip、degenerate 或 evidence_gap。
    """Classify holdout degradation type.

    Returns one of: proportional, signal_lost, sign_flip,
    degenerate, evidence_gap.
    """
    if val_sharpe is None or hold_sharpe is None:
        return "evidence_gap"
    if hold_sharpe < -0.1:
        return "sign_flip"
    if abs(hold_sharpe) < 0.05:
        return "signal_lost"
    if val_sharpe > 0 and hold_sharpe > 0:
        ratio = hold_sharpe / val_sharpe
        if ratio > 0.5:
            return "proportional"
        return "signal_lost"
    return "degenerate"


def rank_one(frame: pl.DataFrame, *, by: str, name: str) -> pl.DataFrame:
    # 中文说明
    # 从 *frame* 取 *by* 指标最高的行，用 *name* 打破平局。
    #
    # 只按一个键执行 ``sort(by, descending=True).head(1)`` 会在同分时沿用输入行顺序，因此返回哪行不完全取决于数据。这类缺陷看似已有排序保障，实则仍留有一个未确定的维度。
    #
    # 完全同分确实会发生。2026-09-11 在九个现行登记库实测，有 14 对“案例、阶段”至少存在一项完全重复的夏普比率，单值最多重复 6 次；crypto_perps_funding 的信号阶段有两行同为最高。若两种风险控制从未触发，它们就会逐值复现基准，这正是产生同分的一种机制。
    #
    # 使用名称作为次要键在没有同分时不影响结果，只有首键相同才会查看次键。
    #
    # 使用 ``nulls_last``，因为 Polars 在 ``descending=True`` 时默认把空值排在最前面。缺少 *by* 的行本会被误报为冠军。当前正式库没有空夏普，不改变已发布结果；但表由连接生成，且读取结果的代码本来就防范 ``max_drawdown`` 为空，因此仍需对齐处理。
    """The top row of *frame* by *by*, with *name* deciding a tie.

    A one-key ``sort(by, descending=True).head(1)`` hands a tie to whatever order the frame
    arrived in, so the row it returns is not a function of the data - the class of defect
    where a visible precaution (the sort) leaves one dimension of the answer free.

    Exact ties in these quantities are not hypothetical. Measured across the nine live
    registries on 2026-09-11, 14 (case study, stage) pairs hold at least one exactly repeated
    Sharpe, with multiplicity up to 6, and crypto_perps_funding's signal stage holds two rows
    tied at the maximum. Two risk overlays that never trigger book the baseline exactly, which
    is the mechanism that produces them.

    Breaking on the name costs nothing when there is no tie: the second key is only consulted
    where the first is equal.

    ``nulls_last`` because polars puts nulls FIRST under ``descending=True``, so a row with no
    value for *by* would win the ranking and be reported as the best of them. No live registry
    holds a null Sharpe today, so this changes no current result; it is here because the frame
    is built by a join and the code reading the result already guards a null ``max_drawdown``.
    """
    return frame.sort([by, name], descending=[True, False], nulls_last=True).head(1)


def build_all_synthesis(
    case_studies: list[str],
    explorers: dict,
    configs: dict[str, dict],
    ic_df: pl.DataFrame,
    bt_df: pl.DataFrame,
    holdout_df: pl.DataFrame,
    assessments: dict[str, dict],
    display_names: dict[str, str],
    asset_class_map: dict[str, str],
    freq_map: dict[str, str],
    pin_cost_risk_to_spine: frozenset[str] = frozenset(),
    allow_missing_spine: bool = False,
) -> dict[str, dict]:
    # 中文说明
    # 为 all_synthesis.json 构建逐案例的综合结果字典。
    #
    # 逐案例查询登记库和 setup.yaml。返回字典以 case_study_id 为键，包含 meta、pipeline_summary、strategy_assessment、selection_flow 及 variant_analysis。
    #
    # ``pin_cost_risk_to_spine`` 列出哪些案例的 cost_sensitivity 与 risk_overlay 指标必须限于主线实际采用的预测。nasdaq 属于此列：其满足成本条件的集成配置承载主要成本与风险指标；全股票池扫描行仅用于第 18／19 章演示成本如何使策略失效，不能混入跨案例比较。
    #
    # ``allow_missing_spine`` 仅用于放宽测试条件：为 True 时，若某个固定配置在孤立的测试库中不存在，导致无法解析主线（例如配置是经独立渠道登记的），便把成本和风险标为不适用，不抛错。正式调用保持 False，确保确实缺少主线配置时会明确失败。
    """Build per-case-study synthesis dict for all_synthesis.json.

    Queries registry and setup.yaml for each case study. Returns a dict
    keyed by case_study_id with meta, pipeline_summary, strategy_assessment,
    selection_flow, and variant_analysis.

    ``pin_cost_risk_to_spine`` lists case studies whose cost_sensitivity and
    risk_overlay numbers must be scoped to the spine (carrier) prediction
    rather than pooled across the whole registry. nasdaq belongs here: its
    cost-feasible ensemble carrier carries the headline cost/risk numbers,
    while the full-universe sweep rows are the Ch18/Ch19 cost-defeat
    demonstration and must not leak into the cross-case comparison.

    ``allow_missing_spine`` is a test-only relaxation: when True, a pinned
    case study whose spine cannot be resolved (its carrier is registered
    out-of-band and absent from an isolated test registry) is reported with
    cost/risk marked not-applicable instead of raising. Production callers
    leave this False so a genuinely missing carrier still fails loudly.
    """
    import contextlib

    from utils.paths import get_case_study_dir

    synthesis_dict = {}

    for cs in case_studies:
        explorer = explorers.get(cs)
        if explorer is None:
            continue
        setup = configs.get(cs, {})
        case_dir = get_case_study_dir(cs)
        display = display_names.get(cs, cs)

        # --- 元数据 ---
        universe = setup.get("universe", {})
        n_assets = universe.get("n_assets", 0) or len(universe.get("symbols", []))
        cost_bps = compute_cost_bps(setup)
        labels_cfg = setup.get("labels", {})

        # 日期范围取自主标签文件，该文件不存在就报告空值。以前取 `glob("*.parquet")[0]`，会从未排序目录任挑一个文件；扔进目录的任意文件都可能决定答案。若误选期限不同的标签变体，就会报告与案例实际结果不符的日期范围。
        date_start, date_end = "", ""
        primary_label = labels_cfg.get("primary", "")
        if primary_label:
            for labels_subdir in ["labels", "data/labels"]:
                label_file = case_dir / labels_subdir / f"{primary_label}.parquet"
                if not label_file.exists():
                    continue
                try:
                    lf = pl.scan_parquet(label_file)
                    cols = lf.collect_schema().names()
                    ts_col = (
                        "timestamp" if "timestamp" in cols else "date" if "date" in cols else None
                    )
                    if ts_col:
                        ts_df = lf.select(ts_col).collect()
                        if not ts_df.is_empty():
                            date_start = str(ts_df[ts_col].min())[:10]
                            date_end = str(ts_df[ts_col].max())[:10]
                except Exception:
                    pass
                if date_start:
                    break

        meta = {
            "case_study_id": cs,
            "asset_class": asset_class_map.get(cs, "unknown"),
            "frequency": freq_map.get(cs, "daily"),
            "universe_size": n_assets,
            "date_range": [date_start, date_end],
            "primary_label": labels_cfg.get("primary", ""),
            "cadence": setup.get("decision", {}).get("cadence", ""),
            "cost_bps": cost_bps,
            "calendar": setup.get("decision", {}).get("calendar", ""),
            "timestamp": datetime.now(UTC).isoformat(),
        }

        # --- 模型：每个家族的最高 IC ---
        models_dict = {}
        cs_ic = ic_df.filter(pl.col("case_study") == display)
        if not cs_ic.is_empty():
            for row in cs_ic.iter_rows(named=True):
                models_dict[row["family"]] = {
                    "best_model": row.get("source", row["family"]),
                    "ic_mean": round(row["ic_best"], 4) if row["ic_best"] is not None else None,
                    "ic_mean_daily": (
                        round(row["ic_best_daily"], 4)
                        if row.get("ic_best_daily") is not None
                        else None
                    ),
                    "ic_std": None,
                    "n_folds": row.get("n_predictions", 0),
                }

        # --- 回测：领先的等权基准 ---
        cs_bt = bt_df.filter(pl.col("case_study") == display)
        backtest_dict: dict[str, Any] = {}
        if not cs_bt.is_empty():
            r = cs_bt.row(0, named=True)
            backtest_dict = {
                "selection_stage": "signal",
                "best_source": r.get("best_source", ""),
                "spine_prediction_hash": r.get("spine_prediction_hash"),
                "ml_sharpe": round(r["signal_sharpe"], 4)
                if r["signal_sharpe"] is not None
                else None,
                "ew_sharpe": None,
                "ml_beats_ew": None,
                "max_dd": None,
                "total_return": None,
                "positive_sharpe": r["signal_sharpe"] is not None and r["signal_sharpe"] > 0,
            }

            # 添加留出期字段
            cs_ho = (
                holdout_df.filter(pl.col("cs_id") == cs)
                if not holdout_df.is_empty()
                else pl.DataFrame()
            )
            if not cs_ho.is_empty():
                ho = cs_ho.row(0, named=True)
                backtest_dict.update(
                    {
                        "holdout_available": True,
                        "holdout_best_source": f"{ho.get('family', '')}/{ho.get('config', '')}",
                        "holdout_ml_sharpe": round(ho["holdout_sharpe"], 4)
                        if ho["holdout_sharpe"] is not None
                        else None,
                        "holdout_positive_sharpe": ho["holdout_sharpe"] is not None
                        and ho["holdout_sharpe"] > 0,
                    }
                )
            else:
                backtest_dict.update(
                    {
                        "holdout_available": False,
                        "holdout_best_source": None,
                        "holdout_ml_sharpe": None,
                        "holdout_positive_sharpe": None,
                    }
                )

        # --- 仓位配置 ---
        # 若 bt_df 中有主线第 1 名的 prediction_hash，就以它限定查询。否则，按分配器方法汇总最大值时会把全库每个预测混在一起，图 20.7 可能与第 20 章正文表 20.5–20.7 使用不同预测。
        cs_bt_row = bt_df.filter(pl.col("case_study") == display)
        spine_pred = None
        if not cs_bt_row.is_empty() and "spine_prediction_hash" in cs_bt_row.columns:
            spine_pred = cs_bt_row["spine_prediction_hash"][0]
        # 只看仓位配置阶段。图 20.14／表 20.6 固定信号，专门研究分配器这一层；风险控制（第 19 章）是下游环节，在第 20.7 节单独说明。若在这里纳入风险控制后的夏普，会把控制层的贡献归给分配器，还会和第 20.7 节重复计入。这与“仓位配置阶段夏普”的图注，以及 05_portfolio_allocation 固定主线后仅计算分配的做法一致。
        alloc_comp = explorer.compare_allocators(
            prediction_hash=spine_pred,
            stages=("allocation",),
        )
        alloc_dict: dict[str, Any] = {
            "best_allocator": "",
            "best_sharpe": None,
            "allocator_comparison": {},
        }
        if not alloc_comp.is_empty():
            # compare_allocators 按 avg_sharpe 排序，但热力图与正文要报告 best_sharpe 最高的分配器，因此这里显式重排。
            #
            _top = rank_one(alloc_comp, by="best_sharpe", name="allocator")
            alloc_dict["best_allocator"] = _top["allocator"][0]
            alloc_dict["best_sharpe"] = round(float(_top["best_sharpe"][0]), 4)
            for row in alloc_comp.iter_rows(named=True):
                alloc_dict["allocator_comparison"][row["allocator"]] = round(
                    float(row["best_sharpe"]), 4
                )

        # --- 成本 ---
        # 指定了主线的案例必须在该主线预测上计算成本和风险。此处若回退至 None，就会把全股票池的记录混入，正是固定主线要防止的成本失效演示数据混入。应明确报错。
        skip_cost_risk = False
        if cs in pin_cost_risk_to_spine and spine_pred is None:
            if not allow_missing_spine:
                raise ValueError(
                    f"{cs!r} is pinned to the spine prediction for cost/risk, but no "
                    f"spine_prediction_hash resolved (empty backtest row or missing "
                    f"column); refusing to silently pool full-universe cost/risk rows."
                )
            # 测试模式的例外：固定配置有时经其他路径登记（如 nasdaq 满足成本条件的集成），因此孤立测试库没有可供解析主线的配置行。将成本和风险标为不适用，避免汇集全股票池记录。这与正式模式（allow_missing_spine=False）直接报错要防止的问题相同。
            skip_cost_risk = True
        cost_risk_pred = spine_pred if cs in pin_cost_risk_to_spine else None
        cost_df = (
            pl.DataFrame()
            if skip_cost_risk
            else explorer.cost_sensitivity(prediction_hash=cost_risk_pred)
        )
        costs_dict: dict[str, Any] = {
            "actual_bps": cost_bps,
            "breakeven_bps": None,
            "survives_costs": None,
            "gross_sharpe_at_zero": None,
            "net_sharpe_at_actual": None,
            "capacity_usd_10pct": None,
        }
        if not cost_df.is_empty():
            # 零成本包络线：尚未计费时能达到的最佳夏普，是成本分解中的毛值，与 ``net_sharpe_at_actual`` 相对，二者使用同一成本扫描与查询范围。两者都对各配置取最大值，因此按设计 gross >= net：增加成本只会降低每项配置的夏普。
            zero_rows = cost_df.filter(pl.col("cost_bps") == 0)
            if not zero_rows.is_empty():
                costs_dict["gross_sharpe_at_zero"] = round(float(zero_rows["sharpe"].max()), 4)

            available = sorted(cost_df["cost_bps"].unique().to_list())
            match_bps = None
            for lvl in available:
                if lvl >= cost_bps:
                    match_bps = lvl
                    break
            if match_bps is None and available:
                match_bps = available[-1]

            if match_bps is not None:
                matched = cost_df.filter(pl.col("cost_bps") == match_bps)
                if not matched.is_empty():
                    net_sr = float(matched["sharpe"].max())
                    costs_dict["net_sharpe_at_actual"] = round(net_sr, 4)
                    costs_dict["survives_costs"] = net_sr > 0

            best_per_cost = (
                cost_df.group_by("cost_bps").agg(sharpe=pl.col("sharpe").max()).sort("cost_bps")
            )
            for row in best_per_cost.iter_rows(named=True):
                if row["sharpe"] is not None and row["sharpe"] <= 0:
                    costs_dict["breakeven_bps"] = row["cost_bps"]
                    break
            else:
                if not best_per_cost.is_empty():
                    costs_dict["breakeven_bps"] = float(best_per_cost["cost_bps"].max()) + 10

        # --- 风险 ---
        risk_df = (
            pl.DataFrame()
            if skip_cost_risk
            else explorer.risk_impact(prediction_hash=cost_risk_pred)
        )
        risk_dict: dict[str, Any] = {
            "best_overlay": "none",
            "baseline_sharpe": 0,
            "baseline_max_dd": 0,
            "managed_sharpe": None,
            "managed_max_dd": None,
            "overlay_sharpe_delta": None,
            "worst_drawdown_pct": 0,
            "var_95": 0,
            "cvar_95": 0,
            "overlay_count": 0,
        }
        if not risk_df.is_empty():
            if "baseline_sharpe" in risk_df.columns:
                bs = risk_df["baseline_sharpe"].drop_nulls()
                if len(bs) > 0:
                    risk_dict["baseline_sharpe"] = round(float(bs[0]), 4)

            best_risk = rank_one(risk_df, by="sharpe", name="risk_name")
            risk_dict["best_overlay"] = best_risk["risk_name"][0]
            risk_dict["managed_sharpe"] = round(float(best_risk["sharpe"][0]), 4)
            risk_dict["managed_max_dd"] = round(float(best_risk["max_drawdown"][0] or 0), 4)
            risk_dict["overlay_sharpe_delta"] = round(
                risk_dict["managed_sharpe"] - risk_dict["baseline_sharpe"], 4
            )
            risk_dict["overlay_count"] = len(risk_df)

        # --- 标签（来自 setup.yaml）---
        labels_dict = {
            "primary": labels_cfg.get("primary", ""),
            "variants": labels_cfg.get("variants", []),
            "n_obs": 0,
            "mean": 0,
            "std": 0,
            "hit_rate": 0,
        }

        # --- 特征（从特征目录计数）---
        n_financial = 0
        n_temporal = 0
        for feat_subdir in ["features", "data/features"]:
            feat_dir = case_dir / feat_subdir
            if feat_dir.exists():
                fin_path = feat_dir / "financial.parquet"
                if fin_path.exists():
                    with contextlib.suppress(Exception):
                        n_financial = len(pl.read_parquet_schema(fin_path)) - 2
                temp_path = feat_dir / "model_based.parquet"
                if temp_path.exists():
                    with contextlib.suppress(Exception):
                        n_temporal = len(pl.read_parquet_schema(temp_path)) - 2
                if n_financial > 0:
                    break

        features_dict = {
            "financial": n_financial,
            "temporal": n_temporal,
            "total": n_financial + n_temporal,
            "passed_eval": n_financial + n_temporal,
            "top_3_by_ic": [],
        }

        # --- selection_flow（筛选流程）---
        best_model_source = backtest_dict.get("best_source", "")
        selection_flow = {
            "validation_selected_label": labels_cfg.get("primary", ""),
            "selection_origin": None,
            "selected_model_id": best_model_source.split("/")[-1] if best_model_source else "",
        }

        # --- 策略评估 ---
        cs_assessment = assessments.get(cs, {})

        # --- 汇整 ---
        synthesis_dict[cs] = {
            "meta": meta,
            "pipeline_summary": {
                "labels": labels_dict,
                "features": features_dict,
                "models": models_dict,
                "backtest": backtest_dict,
                "allocation": alloc_dict,
                "costs": costs_dict,
                "risk": risk_dict,
            },
            "strategy_assessment": cs_assessment if cs_assessment else None,
            "selection_flow": selection_flow,
            "variant_analysis": {},
            "signal_sweep": {},
            "next_steps": [],
            "key_findings": [],
        }

    return synthesis_dict


def _family_color_map() -> dict[str, str]:
    # 中文说明
    # 各模型家族统一采用的颜色映射。
    """Consistent color map for model families."""
    return {
        "linear": "#4CAF50",
        "gbm": "#FF9800",
        "tabular_dl": "#2196F3",
        "deep_learning": "#9C27B0",
        "latent_factors": "#E91E63",
        "causal_dml": "#795548",
    }
