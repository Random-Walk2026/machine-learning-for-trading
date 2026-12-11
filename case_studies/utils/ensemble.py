# 中文说明
# 对同一模型族已注册的预测集取均值，构建集成预测。
#
# 如果案例研究得出的教训是，在同一模型族内挑选成员只是在挑选噪声，就需要一个无需挑选成员的对象：用族内所有成员共同生成一份排序，
# 再将其注册为独立的预测集。这样，回测、分组分析和留出集评估都能像读取单个模型的预测一样读取它。
#
# ``nasdaq100_microstructure`` 正是得出这一结论的案例研究，本模块也正是为它而设。该案例选用正则化 LightGBM 各配置的平均预测作为主要信号载体，
# 但仓库里原先没有任何代码生成这份预测：有三个笔记本读取 ``family == 'ensemble'`` 的记录，却没有一个笔记本写入这种记录，所有注册表中这类记录的行数都是零。
#
# 成员集合由已注册的记录确定，从不手工列举，因此不会因清单过时而与案例中实际拟合的配置脱节。
"""Mean-forecast ensembles over a family's registered prediction sets.

A case study whose lesson is that selection within a family is noise needs an
object that does not select: one ordering built from every member of the family,
registered as a prediction set of its own so that the backtest stage, the
cohort work and the holdout all read it the same way they read a model.

``nasdaq100_microstructure`` is the case study with that lesson and the one this
module exists for. Its featured carrier is the mean forecast of the regularized
LightGBM configurations, and nothing in the repository produced it: three
notebooks read ``family == 'ensemble'``, no notebook wrote it, and every
registry in the fleet held zero rows of it.

The member set is resolved from what is registered, never listed by hand, so it
cannot go stale against the configurations a case study actually fitted.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import polars as pl

# 当预设未声明 `num_leaves` 时，使用 LightGBM 自身的默认值。
# 这里直接写明该值，不在运行时从库中读取：成员集合是集成定义的一部分，
# 因此，如果库的默认值改变，差异就必须在这里显现，
# 以免同名集成的成员在不知不觉中发生变化。
LIGHTGBM_DEFAULT_NUM_LEAVES = 31

# 这是预测数据的标准列结构，`normalize_prediction_columns` 会据此统一各模型族数据框的列名：
# gbm 写入时已经使用这些列名，序列模型族写入的则是 `fold`/`prediction`/`actual`。
# 如果按一个模型族的列名构建集成，就无法用同一套列名同时读取该集成和另一个模型族的预测。
KEY_COLUMNS = ("fold_id", "symbol", "timestamp")
SCORE_COLUMN = "y_score"
TRUTH_COLUMN = "y_true"


def member_num_leaves(config_name: str) -> int:
    # 中文说明
    # LightGBM 预设在训练时使用的 `num_leaves` 值，可以是显式指定的值，也可以是默认值。
    """The `num_leaves` a LightGBM preset trains at, explicit or defaulted."""
    from case_studies.utils.registry.specs import load_preset

    preset = load_preset("gbm", config_name)
    params = preset.get("params") or {}
    declared = params.get("num_leaves")
    return int(declared) if declared is not None else LIGHTGBM_DEFAULT_NUM_LEAVES


def admissible_prediction_hashes(case_dir: Path) -> set[str]:
    # 中文说明
    # 在预测目录层面，本案例研究的某个阶段可以使用的预测标识。
    #
    # 预测集必须完整，其标识仍能被当前模式识别，而且所属群体的已退役代次未将其列为成员。这是 `14_backtest.py` 应用的*第一道*筛选条件。单用这一条件得到的范围比参数扫描实际使用的候选池更广：
    # 笔记本随后通过 `prediction_members_in_force`，根据注册表中各群体发布的成员以及横截面覆盖情况进一步筛选。该函数需要研究实例已打开，因此无法在这里与前一道筛选组合使用。
    # 在 2026-09-13 的 nasdaq 运行中，两者分别包含 784 行和 162 行。
    #
    # 因此，这里给出的只是最低准入条件，并非参数扫描的完整规则。调用方如果直接用这些结果求平均、排序或发布预测，就可能用到参数扫描已经排除的行。
    # 正因如此，`14_backtest.py` 中的集成会传入自己的 `SWEPT_POOL`。此默认值供无需与任何参数扫描保持一致的调用方使用。
    """The catalog-level prediction identities a stage of this case study may consume.

    Complete, under an identity this schema still recognises, and not listed by a
    retired generation of its own population. That is the *first* of the filters
    `14_backtest.py` applies, and on its own it is wider than the pool the sweep
    runs: the notebook then narrows on what the registry's populations publish and
    on cross-sectional coverage, through `prediction_members_in_force`, which needs
    an open study and so cannot be composed here. On the 2026-09-13 nasdaq run the
    two differed by 784 rows against 162.

    So this is a floor, not the sweep's rule, and a caller that averages, ranks or
    publishes over the result is consuming rows the sweep may have refused. The
    ensemble in `14_backtest.py` passes its own `SWEPT_POOL` for exactly that
    reason; this default stands for callers with no sweep to agree with.
    """
    from case_studies.research import prediction_rows_at, superseded_members_at

    retired = superseded_members_at(case_dir)
    catalog = prediction_rows_at(case_dir)
    return set(
        catalog.filter(pl.col("complete") & ~pl.col("prediction_hash").is_in(list(retired)))
        .get_column("prediction_hash")
        .to_list()
    )


def resolve_members(
    case_dir: Path,
    *,
    label: str,
    family: str = "gbm",
    split: str = "validation",
    max_num_leaves: int | None = None,
    admissible: set[str] | None = None,
) -> pl.DataFrame:
    # 中文说明
    # 各个合格配置的预测集，每个配置一行。
    #
    # 在符合准入条件的行中，取每个配置的**最后一个**检查点。任何其他选法，例如取验证指标最优的检查点，都会在随后用于评估集成的同一窗口上做选择，而构建集成正是为了避免这种做法。
    #
    # ``admissible`` 在应用最后一个检查点规则之前先限定候选范围，默认使用 :func:`admissible_prediction_hashes`。这道筛选实际上不可省略：重新拟合后，注册表仍会保留已退役代次的行，而配置名称只能标识配置本身，无法区分其代次。
    # 如果把两个代次放在一起按名称分组，就会选中检查点值较大的那一行。因此，如果重新拟合缩短了训练过程，集成就会纳入已退役代次的预测，下游却看不出异常：成员列表中的配置名称是对的，对应的预测却是错的。
    #
    # 这道筛选是必要条件，却不是充分条件。它可以排除注册表中已退役的代次，但同一配置也可能有两个代次同时有效：各群体独立命名，因此，以另一个名称发布第二次训练运行的结果，不会使任何已有代次退役。
    # 检查点编号无法用来在两者间取舍。它标记的是训练进度，无法标记代次先后：如果重新拟合缩短了训练过程，*较早*的代次反而具有较大的检查点值，而两次运行如果采用相同的训练安排，检查点值就会相同，无法分出先后。
    # 因此，如果一个配置对应多个仍然有效的 ``training_hash``，这里就会抛出异常，列出这些标识，以免按没有实际意义的顺序做决定。悄无声息地选定一个代次，与把已退役的预测纳入平均值存在同样的缺陷：造成问题的注册表状态都被掩盖了。
    #
    # 返回 ``config_name``、``training_hash``、``prediction_hash``、
    # ``checkpoint_value``、``num_leaves`` 列，按 ``config_name`` 排序，从而使多次调用得到的成员列表保持一致，注册的规格也随之保持一致。
    """The prediction set of each qualifying configuration, one row per configuration.

    Takes each configuration's **last** checkpoint among the admissible rows. Any
    other choice - the checkpoint with the best validation metric, say - would
    select on the window the ensemble is then measured on, which is the thing the
    ensemble exists to avoid doing.

    ``admissible`` restricts the candidates before the last-checkpoint rule is
    applied, and defaults to :func:`admissible_prediction_hashes`. It is not
    optional in effect: the registry keeps a retired generation's rows after a
    refit, and a configuration name identifies a configuration rather than a
    generation of it. Grouping by name over both generations picks whichever row
    carries the larger checkpoint, so a refit that shortened a run would put the
    retired generation's forecast into the ensemble and nothing downstream would
    show it - the member list would name the right configuration and hold the
    wrong prediction.

    That filter is necessary and not sufficient. It removes a generation the
    registry has retired, and two generations of one configuration can both be
    live: populations are named independently, so a second training run published
    under a second name retires nothing. The checkpoint number cannot arbitrate
    between them. It is a training coordinate, not a generation one - a refit that
    shortened a run leaves the *older* generation carrying the larger value, and
    two runs of the same schedule carry the same value and tie. So a configuration
    that resolves to more than one live ``training_hash`` raises here and names
    them, rather than being decided by an ordering that means nothing. Deciding it
    silently is the same defect as averaging a retired forecast, with the registry
    state that produced it left invisible.

    Returns columns ``config_name``, ``training_hash``, ``prediction_hash``,
    ``checkpoint_value``, ``num_leaves``, ordered by ``config_name`` so the member
    list is stable across calls and so the registered spec is too.
    """
    if admissible is None:
        admissible = admissible_prediction_hashes(case_dir)
    db = sqlite3.connect(f"file:{case_dir / 'run_log' / 'registry.db'}?mode=ro", uri=True)
    try:
        rows = db.execute(
            """
            SELECT t.config_name, t.training_hash, p.prediction_hash, p.checkpoint_value
            FROM prediction_sets p
            JOIN training_runs t ON t.training_hash = p.training_hash
            WHERE t.family = ? AND t.label = ? AND p.split = ?
            """,
            (family, label, split),
        ).fetchall()
    finally:
        db.close()
    if not rows:
        msg = (
            f"no {family} prediction sets for {label!r} at split {split!r} in "
            f"{case_dir}; the ensemble has nothing to average"
        )
        raise ValueError(msg)
    offered = len(rows)
    rows = [row for row in rows if row[2] in admissible]
    if not rows:
        msg = (
            f"all {offered} {family} prediction sets for {label!r} at split {split!r} are "
            "incomplete or belong to a retired generation, so none may enter an ensemble"
        )
        raise ValueError(msg)

    frame = pl.DataFrame(
        rows,
        schema={
            "config_name": pl.String,
            "training_hash": pl.String,
            "prediction_hash": pl.String,
            "checkpoint_value": pl.Int64,
        },
        orient="row",
    )
    frame = frame.with_columns(
        pl.col("config_name")
        .map_elements(member_num_leaves, return_dtype=pl.Int64)
        .alias("num_leaves")
    )
    if max_num_leaves is not None:
        frame = frame.filter(pl.col("num_leaves") <= int(max_num_leaves))
        if frame.is_empty():
            msg = (
                f"every {family} configuration for {label!r} trains at more than "
                f"{max_num_leaves} leaves, so the ensemble has no members"
            )
            raise ValueError(msg)
    ambiguous = (
        frame.group_by("config_name")
        .agg(pl.col("training_hash").unique().alias("training_hashes"))
        .filter(pl.col("training_hashes").list.len() > 1)
        .sort("config_name")
    )
    if not ambiguous.is_empty():
        named = "; ".join(
            f"{row['config_name']} -> {sorted(row['training_hashes'])}"
            for row in ambiguous.iter_rows(named=True)
        )
        msg = (
            f"{ambiguous.height} {family} configuration(s) for {label!r} resolve to more "
            f"than one live training run, so which generation the ensemble averages is "
            f"undecided: {named}. Retire the generation that is no longer current, or pass "
            "an `admissible` set that holds one of them"
        )
        raise ValueError(msg)
    return (
        frame.sort("config_name", "checkpoint_value")
        .group_by("config_name", maintain_order=True)
        .last()
        .sort("config_name")
    )


def mean_forecast(case_study: str, prediction_hashes: list[str]) -> pl.DataFrame:
    # 中文说明
    # 对每个键分别计算各成员预测的平均值，生成一个预测数据框。
    #
    # 所有成员必须覆盖完全相同的键。如果某个成员只覆盖其中一部分，那么在它缺失的行上，参与平均的预测就会更少。这样一来，尽管报告的成员数只有一个，各行实际参与集成的成员数却不尽相同。
    # 只要键不一致，就在这里抛出异常，不填补或丢弃数据，也不让表连接决定结果。
    #
    # 计算时依次将每个成员的预测加到累计值上，无需先堆叠再分组。本案例共有十二个成员，每个成员有五百万到七百万行。如果仅仅为了做加法就把它们堆叠起来，所得数据框会比笔记本中最大的其他对象还大一个数量级。
    # 前面的键检查保证了可以按位置求和：两个数据框只要包含完全相同的键，并按相同的键排序，各行就一一对应。
    """Average the members' forecasts per key into one prediction frame.

    Every member must cover exactly the same keys. A member covering a subset
    would average over fewer forecasts on the rows it misses, so the result would
    be an ensemble of one width on some rows and another width on others while
    reporting a single member count. A disagreement raises here rather than being
    filled, dropped, or left to a join to decide.

    The members are summed one at a time into a running total rather than stacked
    and grouped. On this case study a member carries five to seven million rows
    and there are twelve of them, so the stacked frame would be the largest
    object in the notebook by an order of magnitude for the sake of an addition.
    Summing positionally is what the key check above licenses: two frames sorted
    by the same keys and carrying the same keys are row-aligned.
    """
    from case_studies.utils.backtest_runner import normalize_prediction_columns
    from case_studies.utils.registry import read_predictions

    if len(prediction_hashes) < 2:
        msg = f"a mean forecast needs at least two members, got {len(prediction_hashes)}"
        raise ValueError(msg)

    total: pl.DataFrame | None = None
    for p_hash in prediction_hashes:
        frame = normalize_prediction_columns(read_predictions(case_study, p_hash))
        missing = [c for c in (*KEY_COLUMNS, SCORE_COLUMN, TRUTH_COLUMN) if c not in frame.columns]
        if missing:
            msg = f"prediction set {p_hash} is missing {missing}; columns: {frame.columns}"
            raise ValueError(msg)
        frame = frame.select(*KEY_COLUMNS, TRUTH_COLUMN, SCORE_COLUMN).sort(KEY_COLUMNS)
        if frame.select(KEY_COLUMNS).is_duplicated().any():
            msg = f"prediction set {p_hash} carries duplicate {list(KEY_COLUMNS)} keys"
            raise ValueError(msg)
        if total is None:
            total = frame
            continue
        if frame.height != total.height or not frame.select(KEY_COLUMNS).equals(
            total.select(KEY_COLUMNS)
        ):
            msg = (
                f"member {p_hash} covers {frame.height} keys against {total.height} for "
                f"{prediction_hashes[0]}; the members of a mean forecast must cover the "
                "same rows"
            )
            raise ValueError(msg)
        total = total.with_columns(
            (pl.col(SCORE_COLUMN) + frame.get_column(SCORE_COLUMN)).alias(SCORE_COLUMN)
        )

    assert total is not None
    return total.with_columns(pl.col(SCORE_COLUMN) / len(prediction_hashes))


def ensemble_training_spec(
    member_spec_json: str,
    *,
    members: pl.DataFrame,
    method: str,
    config_name: str,
    provenance: dict[str, Any],
) -> dict:
    # 中文说明
    # 根据一个成员解析后的训练规格构建集成的训练规格。
    #
    # 集成本身不拟合任何数据：它没有自己的模型、训练轮次或数据折。它沿用各成员的输入，其标识也必须由这些输入确定，包括相同的特征、相同的折划分方案、相同的标签产物和相同的预期键。
    # 直接从一个成员取得这些输入，而不另行构建，才能保证集成与该成员一致；:func:`mean_forecast` 中对成员键的检查则保证其他每个成员都与该成员一致。
    #
    # 模型配置块由成员列表本身取代，列表用预测哈希标识各成员。这样，由不同成员组成的两个集成就有不同的标识。重新拟合一个成员会改变它的哈希，集成的哈希也随之改变，这与其他所有模型族已有的行为一致。
    """Build the ensemble's training spec from one member's resolved spec.

    The ensemble is fitted on nothing: it has no model, no epochs and no folds of
    its own. What it does have is the members' inputs, and those are what its
    identity has to be keyed on - the same features, the same fold plan, the same
    label artifact, the same expected keys. Deriving them from a member rather
    than rebuilding them is what guarantees the two agree, and the member key
    check in :func:`mean_forecast` is what guarantees every member agrees with
    that one.

    What replaces the model block is the member list itself, by prediction hash.
    Two ensembles over different members are then different identities, and
    re-running a member's fit moves its hash and so moves the ensemble's, which
    is the behaviour every other family already has.
    """
    member = json.loads(member_spec_json)
    computation = dict(member["computation"])
    for key in ("model", "checkpoint_schedule", "runtime_identity", "source_identity"):
        computation.pop(key, None)
    computation["ensemble"] = {
        "method": method,
        "member_family": "gbm",
        "n_members": int(members.height),
        "members": [
            {
                "config_name": row["config_name"],
                "prediction_hash": row["prediction_hash"],
                "checkpoint_value": row["checkpoint_value"],
                "num_leaves": row["num_leaves"],
            }
            for row in members.sort("config_name").iter_rows(named=True)
        ],
    }
    computation["source_identity"] = {"ensemble_builder": 1}
    return {
        "identity_version": member["identity_version"],
        "resolved_spec_schema": member["resolved_spec_schema"],
        "family": "ensemble",
        "label": member["label"],
        "seed": member["seed"],
        "config_name": config_name,
        "execution_tier": member["execution_tier"],
        "computation": computation,
        "provenance": provenance,
    }


def load_ensemble_declaration(case_study: str) -> dict | None:
    # 中文说明
    # 返回案例研究的 setup.yaml 中的顶层 ``ensemble`` 配置块。
    #
    # 如果案例研究未声明该配置块，则返回 ``None``。除 ``nasdaq100_microstructure`` 外，所有案例研究都属于这种情况。
    # 在这里统一检查必需的键，无需每次使用时再检查；否则，某个键一旦拼错，就会采用默认值，从而以声明的名称构建出一个不同的集成。
    """Return the top-level ``ensemble`` block from a case study's setup.yaml.

    ``None`` when the case study declares none, which is every case study but
    ``nasdaq100_microstructure``. Required keys are checked here rather than at
    each use: a typo in one of them would otherwise resolve to a default and
    build a different ensemble under the declared name.
    """
    from case_studies.utils.sweep_config import _load_setup

    block = (_load_setup(case_study) or {}).get("ensemble")
    if block is None:
        return None
    required = (
        "member_family",
        "max_num_leaves",
        "method",
        "config_name",
        "checkpoint",
        "featured_scheme",
        "universe_filter",
    )
    missing = [k for k in required if block.get(k) is None]
    if missing:
        msg = (
            f"the `ensemble` block in case_studies/{case_study}/config/setup.yaml is "
            f"missing {missing}; every key is part of what the ensemble is, so none of "
            "them has a default"
        )
        raise KeyError(msg)
    if str(block["method"]) != "mean_forecast":
        msg = f"unsupported ensemble method {block['method']!r}; only mean_forecast exists"
        raise ValueError(msg)
    if str(block["checkpoint"]) != "last":
        msg = (
            f"unsupported ensemble checkpoint rule {block['checkpoint']!r}; only `last` "
            "exists, because any other rule selects on the validation window"
        )
        raise ValueError(msg)
    return dict(block)


def rekey_holdout_spec(study, spec: dict[str, Any], *, validation_spec: dict[str, Any]) -> None:
    # 中文说明
    # 拒绝该操作，并说明集成的留出集预测应如何生成。
    #
    # ``build_holdout_training_spec`` 通过模型适配器注册表将调用分派到这里。注册本模块，是为了让拒绝操作的消息指明具体的模型族，而不是笼统地提示“不支持的模型适配器”。
    # 拒绝操作符合当前的实际情况：集成本身不经过拟合，因此这里没有可以改用留出折标识的拟合结果。集成的留出集预测是各成员在*留出集*上的预测的平均值，并非重新拟合本规格所描述的任何对象所得的结果。
    #
    # 要生成该预测，必须通过每个成员所属模型族的钩子，为其重新确定标识并重新拟合，然后对预测取平均。这意味着，同一个窗口上需要十二个训练标识和一个集成标识，而 `18_holdout_predictions` 的文档说明该窗口只使用一个配置。
    # 这项工作需要一个独立阶段，单个钩子无法完成，而这个阶段尚未实现。
    """Refuse, naming what an ensemble holdout would have to be.

    ``build_holdout_training_spec`` dispatches here through the model adapter
    registry, and this module is registered so the refusal names the family rather
    than reading as "unsupported model adapter". The refusal is the honest answer
    today: an ensemble is not fitted, so there is nothing here to re-key onto the
    holdout fold, and the holdout forecast is the mean of the members' *holdout*
    forecasts rather than a re-fit of anything this spec describes.

    Producing it needs each member re-keyed and re-fitted through its own family's
    hook and then averaged, which is twelve training identities and one ensemble
    identity over a window `18_holdout_predictions` documents as carrying one
    configuration. That is a stage, not a hook, and it is not written.
    """
    members = (validation_spec.get("computation", {}).get("ensemble") or {}).get("members") or []
    msg = (
        "an ensemble has no fit to re-key onto the holdout fold. Its holdout forecast is the "
        f"mean of its {len(members)} members' holdout forecasts, so each member has to be "
        "re-keyed and re-fitted through its own family's hook and the results averaged under a "
        "new ensemble identity. No stage does that yet, and this hook cannot: it is handed one "
        "specification and returns one. If the ensemble has been selected as the carrier, the "
        "holdout stage is what needs writing, not this function."
    )
    raise NotImplementedError(msg)
