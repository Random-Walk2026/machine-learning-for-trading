# 中文说明
# 为留出集遴选候选项的范围，所有读取方都以同一种方式构建它。
#
# 一个案例研究中的五个笔记本必须对“这次可以从哪些候选项中选择”给出同一个答案：
# 一个阶段冻结候选范围，四个下游阶段读取冻结的集合；如果读者使用的是没有
# ``run_log`` 的干净克隆，就现场重建该集合。此前，每个笔记本
# 都各自实现了这套构建逻辑，实现在两处存在分歧，改变了
# 已发表的数值：
#
# - **冻结时涵盖所有已声明的标签，回退重建时却只涵盖一个。** 因此，如果某个案例
#   研究选中了变体标签，从冻结集合得到的就是该标签，回退重建得到的却是主标签。
#   读者看到哪个标签，取决于其注册库中是否存在
#   ``candidate_sets``。
# - **下游使用的是主标签，而非胜出项的标签。** 遴选涵盖所有标签，
#   随后的窗口加载、调度计划抽稀和分析却都以 ``labels.primary`` 为准。
#   胜出的可能是 10 天预测或分类任务，却按 5 天回归任务的约定进行评估，
#   渲染后的笔记本报告的标签与实际选中的标签也不一致。
#
# 统一候选范围的构建逻辑，并从选中项读取标签，就解决了这两个问题。
"""The field a holdout selection is made over, built one way for every reader of it.

Five notebooks in a case study need the same answer to "what may this selection choose
from": the stage that freezes the field, and the four downstream stages that read the
frozen set - or, in a clean clone that has no ``run_log``, rebuild it live. Each of them
had its own copy of the construction, and the copies disagreed in two ways that changed
published numbers:

- **The freeze spanned every declared label and the fallbacks spanned one.** So a case
  study whose selection is a variant label got that label from the frozen set and the
  primary from the fallback, and which one a reader saw depended on whether
  ``candidate_sets`` existed in their registry.
- **The label used downstream was the primary, not the winner's.** The selection ranged
  over every label while the window loading, schedule thinning and analysis that followed
  it were all keyed to ``labels.primary``. A 10-day or classification winner was evaluated
  under a 5-day regression contract, and the rendered notebook reported one label while
  selecting another.

Both are closed by having one construction and reading the label off the selection.
"""

from __future__ import annotations

import hashlib
import sqlite3
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import polars as pl

from .comparison import CandidateSet, binding_table
from .configs import sweep_labels
from .population import OfficialPopulation

if TYPE_CHECKING:
    from .results import Result
    from .workspace import Study

# : 参与留出集遴选的各个验证阶段。如果配置和风险控制带来的改进都不足以抵偿其复杂性，
# : 基线本身就可能胜出，因此三个阶段都纳入候选范围。
FIELD_STAGES: tuple[str, ...] = ("signal", "allocation", "risk_overlay")

# : 所有已声明的标签都必须到达的阶段。每个标签都要通过等权回测建立基线，
# : 因此，只要这个阶段缺少某个标签，就说明运行尚未完成。
# : 到达这一阶段只是最低要求，不能据此判定运行已经完成。与后续各阶段一样，
# : 是否完成基线扫描要根据其计划判断。
COVERAGE_STAGE: str = "signal"


@dataclass(frozen=True)
class SelectionField:
    # 中文说明
    # 留出集遴选可选的候选项，以及最终选中的结果。
    """What a holdout selection may choose from, and what it chose."""

    name: str
    members: tuple[str, ...]
    selected: Result
    label: str
    source: str
    candidate_set: CandidateSet | None

    @property
    def frozen(self) -> bool:
        # 中文说明
        # 结果是否来自已记录的候选集，而非现场排名。
        """Whether this came from a recorded candidate set rather than a live ranking."""
        return self.candidate_set is not None


def _recorded_set_count(registry: Any, name: str) -> int:
    # 中文说明
    # 此注册库记录了 ``name`` 的多少个代次；没有记录时为 0。
    #
    # 直接查询数据库，不根据异常推断。``CandidateSet.one`` 会在两种无关的情况下
    # 引发 ``ValueError``：该名称无法解析到任何尚未被取代的集合，或能解析到多个
    # 这样的集合。只有前者表示“此注册库没有冻结的遴选结果”。如果一并捕获这两种异常，
    # 遇到指向不明确的集合时，程序就会悄然转入现场排名流程。这种歧义源于重新拟合后
    # 有两代集合同时有效，需要人工判定
    # 哪一代取代哪一代。
    """How many generations of ``name`` this registry records, 0 where it records none.

    Asked of the database rather than inferred from an exception. ``CandidateSet.one``
    raises ``ValueError`` for two unrelated conditions - the name resolves to no
    unsuperseded set, and it resolves to several - and only the first means "this registry
    has no frozen selection". Catching both would send an AMBIGUOUS set, which is a refit
    that left two generations live and needs a person to say which supersedes which,
    silently down the live-ranking path.
    """
    try:
        with sqlite3.connect(f"file:{registry}?mode=ro", uri=True) as db:
            # 一个代次对应一次名称绑定，而非一条标识记录：如果并集等于其中一个输入集合，
            # 同一集合就有多个名称。因此，按名称统计 `candidate_sets` 的行数，
            # 可能会对已绑定且可解析的名称返回 0。`binding_table` 给出此注册库
            # 存储绑定关系的表名。查询只读取 `name` 列，因此对于建于其余列引入之前的
            # 注册库，也能给出结果。
            return int(
                db.execute(
                    f"SELECT COUNT(*) FROM {binding_table(db)} WHERE name = ?",  # noqa: S608
                    (name,),
                ).fetchone()[0]
            )
    except sqlite3.OperationalError as error:
        # 只有两种情况表示“此注册库没有记录任何代次”，也只有这两种情况可以返回 0：
        # 一是没有 `candidate_sets` 表，说明注册库早于这类集合；
        # 二是没有可打开的文件，说明读者使用的是干净克隆。
        # `sqlite3` 通过同一异常类型报告的其他情况都是暂时的，无法据此判断库中有什么。
        # 最典型的是并发写入进程持有锁，读者恰好在笔记本冻结集合时就会遇到这种情况。
        # 此时返回 0 会使读取方转而现场重建，进而对冻结集合排除在外的候选范围进行排名，
        # 输出却丝毫没有表明跳过了一次遴选。这里应当抛出异常：
        # 调用方遇到锁可以重试，
        # 却无法从一个悄然出错的候选范围中恢复。
        message = str(error)
        if "no such table" in message or "unable to open database file" in message:
            return 0
        raise


# : 各阶段的扫描分别将计划执行的回测发布到哪个集合中。
#:
# : 这里也包括基线。此前省略基线，是因为认为只要满足覆盖要求，即每个已声明的标签都有一条
# : 可排名的记录，就足以判定扫描已完成。这种判断有两处错误。首先，基线网格由预测与入场方案
# : 交叉组成，所以与其他扫描一样，中断后留下的记录看起来仍然完整：
# : 阶段存在，每个留下的预测都有全套记录，
# : 却没有参照值可供核对总数。其次，如果网格后来发生变化，例如撤掉一种入场方案，
# : 或重新拟合预测集合，旧网格仍会留下可排名的记录。
# : 这些记录因而仍有资格入选，甚至可能胜出，尽管当前没有任何计划包含它们。一条可排名的记录
# : 能证明扫描已经开始，覆盖检查至今也正是为此而设。它不能证明扫描已经完成，
# : 只有计划能回答这个问题。
PLAN_STAGE_KEYS: Mapping[str, str] = {
    "signal": "baseline",
    "allocation": "allocation",
    "risk_overlay": "risk",
}


def predictions_identity(prediction_hashes: Collection[str] | None) -> str:
    # 中文说明
    # 标识当前所有有效预测集的简短、稳定的名称。
    #
    # 下文的计划名称包含这个标识，用来记录扫描是针对哪一代预测池制定计划的。
    # 它过去也用作查找键，因为当时认为判断相等比推断更可靠：将计划成员与当前预测比较，
    # 能发现重新拟合时移除的预测，却发现不了新增的预测，
    # 因为扫描运行前，依赖新预测的回测尚不存在。
    # 就这个比较方向而言，确实如此。反过来，哪些有效预测没有对应的计划回测，
    # 从同样两个集合就能直接得出，
    # 而这才是需要回答的问题。因此，查找时不再要求标识相等，
    # 改由 :func:`_plan_in_force` 检查覆盖情况。
    #
    # 无论增加还是移除预测，整个集合的摘要都会变化；两者都没发生时，摘要也可能变化。
    # 摘要根据 ``prediction_members_in_force`` 的输出计算，其筛选逻辑在代码库中实现，
    # 因此即使预测、回测和网格全都未变，修正筛选代码也会改变摘要。
    #
    # ``None`` 表示案例研究没有声明预测集合，因此计划无从落后于某一代预测池，
    # 对该名称下的每个计划只需检查完整性。
    """A short, stable name for the set of prediction sets in force.

    The plan names below carry it as a record of which generation of the pool a sweep planned
    for. It was the lookup key too, on the reading that an equality is stronger than an
    inference: comparing a plan's members against the current predictions catches a prediction
    a refit removed and cannot see one it added, because the backtests that would ride a new
    prediction do not exist until the sweep runs. That is true of that direction. The other
    direction - which predictions in force have no planned backtest - is readable straight off
    the same two sets, and it is the one that answers the question. So the equality is gone
    from the lookup and :func:`_plan_in_force` asks the covering question instead.

    A digest of the whole set moves on either, and on neither: it is computed from the output
    of ``prediction_members_in_force``, whose screen is repo code, so correcting that code
    moves the digest with no prediction, backtest or grid having changed at all.

    ``None`` means the case study declares no prediction populations, so there is no generation
    for a plan to be behind, and every plan under that name is asked completeness only.
    """
    if prediction_hashes is None:
        return "unrestricted"
    return members_digest(prediction_hashes)


def members_digest(hashes: Collection[str]) -> str:
    # 中文说明
    # 一组已注册标识的简短、稳定的名称，与标识顺序无关。
    """A short, stable name for a set of registered identities, order-independent."""
    return hashlib.sha256("\n".join(sorted(hashes)).encode()).hexdigest()[:12]


def sweep_plan_name(case_study: str, label: str, stage: str, predictions: str) -> str:
    # 中文说明
    # 扫描用来发布计划回测的正式集合。
    #
    # 名称在此统一构建，无需在各个调用点分别拼装。冻结候选范围的笔记本与现场重建
    # 候选范围的四个笔记本必须使用相同的集合名称；如果在五处分别实现命名约定，
    # 其中一处就可能与其余各处不一致。
    #
    # ``predictions`` 是对扫描制定计划时所依据的集合调用 :func:`predictions_identity` 得到的值，
    # 因此名称记录了制定该计划时所针对的预测池代次。
    # 它只用于记录，**不是查找键**：:func:`_plan_in_force` 根据
    # ``(case_study, stage, label)`` 找到某阶段的计划，再检查它是否覆盖当前有效的预测。
    #
    # 这个值过去是查找键，正因如此，即使数据丝毫未动，一次改动也会使计划失效。
    # 有效集合由代码库中的 ``prediction_members_in_force`` 计算，其横截面筛选逻辑会读取
    # 产物和特征面板，因此修正这段代码会使所有案例研究的所有计划同时更换查找键。
    # 2026-09-14 的提交 ``dd44ff59`` 缩小了持久面板模型计算分母时的取值范围，
    # 使 ``sp500_equity_option_analytics`` 此前一直排除的三个
    # ``latent_factors/pca`` 成员得以纳入。这三个预测集
    # 于 2026-09-06 注册，此后从未改变；扫描、扫描记录和网格也都没有变化。
    # 但该案例研究的十五个计划在同一天全部无法查到，``15_portfolio_management`` 在开始任何拟合之前
    # 就拒绝继续。这是六天内第二次出现这种情况，距离上一次通过重新运行扫描“修复”问题
    # 仅过去三天。
    """The official population a sweep publishes its planned backtests under.

    Owned here rather than built at each call site. The freeze and the four notebooks that
    rebuild the field live have to name the same populations, and a convention spelled out in
    five places is a convention that can differ in one of them.

    ``predictions`` is :func:`predictions_identity` of the populations the sweep planned
    against, so the name records which generation of the prediction pool this plan was built
    for. It is a record and **not a lookup key**: :func:`_plan_in_force` finds a stage's plan
    by ``(case_study, stage, label)`` and then asks whether it covers the predictions in force.

    It used to be the lookup key, and that is what made a plan expire on a change that moved
    no data. The in-force set is computed by repo code - ``prediction_members_in_force``, whose
    cross-sectional screen reads the artifacts and the feature panels - so a correction to that
    code re-keys every plan in every case study at once. ``dd44ff59`` on 2026-09-14 narrowed
    the denominator for persistent-panel models and admitted the three
    ``latent_factors/pca`` members ``sp500_equity_option_analytics`` had been dropping. Those
    three prediction sets were registered 2026-09-06 and never changed; nothing about the
    sweep, its rows or its grid moved. All fifteen of that case study's plans went unfindable
    the same day, and ``15_portfolio_management`` refused before any fit for the second time in
    six days, three days after re-running the sweep had "fixed" it.
    """
    return f"{case_study}-{PLAN_STAGE_KEYS[stage]}-{label}-{predictions}"


def _is_plan_name(name: str, prefix: str) -> bool:
    # 中文说明
    # 判断 ``name`` 是否为以 ``prefix`` 为前缀发布的计划，而非该计划的一条记录。
    #
    # 计划名称为 ``{prefix}{predictions}``，后面不再含有 ``-``；引用它的执行尝试和
    # 完成凭证分别在名称后追加 ``-g<generation>-attempt-N`` 和
    # ``-g<generation>-swept-N``。案例研究的标识和标签使用下划线，因此该分隔符
    # 没有歧义。
    """Whether ``name`` is a plan published under ``prefix``, rather than one of its records.

    A plan is ``{prefix}{predictions}`` and carries no further ``-``; the attempts and
    attestations that reference it extend it with ``-g<generation>-attempt-N`` and
    ``-g<generation>-swept-N``. Case-study ids and labels use underscores, so the separator is
    unambiguous.
    """
    return name.startswith(prefix) and "-" not in name[len(prefix) :]


def _plan_names_in_force(study: Study, case_study: str, label: str, stage: str) -> list[str]:
    # 中文说明
    # 该标签在此阶段记录的所有计划，按发布时间从新到旧排列。
    #
    # 查找时不匹配名称中的预测部分。计划是针对哪一代预测池制定的，要看计划内容，
    # 由 :func:`_plan_in_force` 对照当前有效的预测池来判断。
    # 此前将这个标识纳入查找条件，导致预测池无论出于什么原因发生变化，
    # 计划都会立即变得无法查找。
    #
    # **返回所有计划，而非仅返回最新计划。** 看似应在多个计划中按新旧取舍，实际并非如此，
    # 因为 ``create`` 对相同的成员集合是幂等的：预测池从 A 变为 B 再回到 A 时，
    # 返回的是 A *已有的*集合，保留其原始
    # ``created_at``。此时最新的名称属于 B，但 B 的网格没有回测当前预测池。
    # 结果，真正覆盖当前预测池的扫描反而被判为缺少预测。重新运行也无济于事，
    # 因为再运行一次仍会复用 A 的快照及其时间戳。
    # 因此调用方逐一检查，取第一个满足条件的计划；只有所有计划都不满足条件时，
    # 才按新旧顺序决定报告哪一次失败。
    """Every plan recorded for this stage of this label, most recently published first.

    The predictions component of the name is not matched on. Which generation of the
    prediction pool a plan was built for is a question about that plan's contents, answered by
    :func:`_plan_in_force` against the pool in force now; matching it into the lookup instead
    is what made a plan unfindable the moment the pool moved for any reason at all.

    **All of them are returned, not the most recent.** Recency looks like the right tiebreak
    and is not, because ``create`` is idempotent on membership: a pool that moves from A to B
    and back to A is answered with A's *existing* population, which keeps its original
    ``created_at``. The most recent name is then B's, whose grid does not price the pool, and
    the sweep that actually covers the pool in force is rejected as missing predictions - by a
    re-run that cannot help, because running it again reuses A's snapshot and its timestamp
    again. So the caller asks each in turn and takes the first that answers, and recency
    decides only which failure is reported when none does.
    """
    db_path = study.root / "run_log" / "registry.db"
    prefix = f"{case_study}-{PLAN_STAGE_KEYS[stage]}-{label}-"
    try:
        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=120.0) as db:
            db.execute("PRAGMA busy_timeout = 60000")
            rows = db.execute(
                "SELECT name, MAX(created_at) FROM official_populations "
                "WHERE name LIKE ? ESCAPE '\\' GROUP BY name ORDER BY 2 DESC",
                (prefix.replace("_", r"\_").replace("%", r"\%") + "%",),
            ).fetchall()
    except sqlite3.OperationalError as exc:
        if "no such table" in str(exc):
            return []
        raise
    return [name for name, _created_at in rows if _is_plan_name(name, prefix)]


def _in_force_for_label(study: Study, in_force: Collection[str], label: str) -> set[str]:
    # 中文说明
    # 针对 ``label`` 的计划原本可以回测的有效预测集。
    #
    # 笔记本向下游传递的预测池涵盖所有已声明的标签。``prediction_members_in_force``
    # 向注册库查询已发布的内容，再加以筛选；这两个步骤都不知道即将运行的扫描针对
    # 哪个标签。计划按 (stage, label) 单独制定，如果要求某个计划覆盖整个预测池，
    # 就等于要求它负责四个从未要求它扫描的标签。例如，在
    # ``sp500_equity_option_analytics`` 中，``fwd_ret_5d`` 基线计划的 684 个回测覆盖了
    # 807 个有效成员中的 228 个，其余 579 个属于另外四个标签。
    #
    # 如果注册库无法将某个成员归入任何标签，该成员仍然保留，不会在缩小范围时
    # 被排除。它没有 ``prediction_sets`` 记录，因此既未被扫描过，也无法被扫描。
    # 在这里丢弃它，就会掩盖最需要报告的情况。这也符合
    # ``coverage.py`` 自身的规则：无法评估就记为覆盖不足，不能算作通过。
    """The prediction sets in force that a plan for ``label`` could have priced.

    The pool a notebook hands down spans every declared label - ``prediction_members_in_force``
    asks the registry what is published and screens it, and neither step knows which label the
    sweep about to run is for. A plan is per (stage, label), so charging it against the whole
    pool charges it for four labels it was never asked to sweep: on
    ``sp500_equity_option_analytics`` the ``fwd_ret_5d`` baseline plan prices 684 backtests over
    228 of the 807 members in force, and the other 579 belong to the other four labels.

    A member the registry cannot place under any label stays in, rather than being narrowed
    away. It has no ``prediction_sets`` row, so nothing has swept it and nothing can, and
    dropping it here would turn the one state that most needs reporting into silence - the same
    rule ``coverage.py`` states about itself: what cannot be evaluated is short, not passed.
    """
    wanted = sorted(set(in_force))
    if not wanted:
        return set()
    db_path = study.root / "run_log" / "registry.db"
    placed: set[str] = set()
    matching: set[str] = set()
    try:
        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=120.0) as db:
            db.execute("PRAGMA busy_timeout = 60000")
            placeholders = ",".join("?" * len(wanted))
            for member, member_label in db.execute(
                f"SELECT p.prediction_hash, t.label FROM prediction_sets p "  # noqa: S608
                f"JOIN training_runs t ON t.training_hash = p.training_hash "
                f"WHERE p.prediction_hash IN ({placeholders})",
                wanted,
            ):
                placed.add(member)
                if member_label == label:
                    matching.add(member)
    except sqlite3.OperationalError as exc:
        if "no such table" not in str(exc):
            raise
    return matching | (set(wanted) - placed)


def _plan_predictions(study: Study, members: Collection[str]) -> set[str]:
    # 中文说明
    # 从注册库读取计划中的回测所依赖的预测集。
    #
    # 不在计划中另存这份清单，这样它就不会与成员记录不一致：查询前已要求计划完整，
    # 因此每个成员都有一条 ``backtest_runs`` 记录，连接操作可以匹配所有成员。
    # 另存一份清单就等于把同一事实声明两遍，
    # 此前固定层级与标签限制正是这样在一个又一个维度上逐渐偏离的。
    """The prediction sets a plan's backtests ride, read from the registry.

    Not stored on the plan, because it cannot then disagree with the members: a plan is
    required complete before this is asked, so every member has a ``backtest_runs`` row and
    the join is total. A second recorded list would be a second declaration of one fact, which
    is how the rung pin and the label restriction drifted apart one dimension at a time.
    """
    if not members:
        return set()
    db_path = study.root / "run_log" / "registry.db"
    wanted = sorted(set(members))
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=120.0) as db:
        db.execute("PRAGMA busy_timeout = 60000")
        placeholders = ",".join("?" * len(wanted))
        return {
            row[0]
            for row in db.execute(
                f"SELECT DISTINCT prediction_hash FROM backtest_runs "  # noqa: S608
                f"WHERE backtest_hash IN ({placeholders})",
                wanted,
            )
        }


# : 各阶段的网格由哪些阶段推导而来，按上游在前的顺序排列。
#:
# : 配置网格由基线扫描中排名靠前的配置与各配置器、集中度交叉组成；
# : 风险网格则从基线和配置阶段的记录中选出一个配置，用于施加风险控制。
# : 因此，上游网格一旦改变，下游本应生成的网格也随之改变，
# : 下文的标识包含这一信息。
UPSTREAM_STAGES: Mapping[str, tuple[str, ...]] = {
    "signal": (),
    "allocation": ("signal",),
    "risk_overlay": ("signal", "allocation"),
}


def sweep_generation(plan_hash: str, upstream: Sequence[str] = ()) -> str:
    # 中文说明
    # 已记录的执行尝试针对哪个网格，以及该网格由哪些上游网格推导而来。
    #
    # 计划名称标明制定计划时所依据的预测，却不标明网格：当扫描声明的配置改变时，
    # 例如增加配置器或撤销调度计划，新计划会沿用原名称并取代旧计划。
    # 如果只按计划名称给尝试编号，两个网格的尝试就会共用一套编号，
    # 旧网格上成功的那次尝试就会成为尚未运行的新网格名下
    # 最近的一次尝试记录。按代次给尝试命名，每一代就会从头编号，
    # 尚未执行的新网格也就没有尝试记录，不会继承旧记录。
    #
    # **使用计划自身的标识，而非其成员的摘要。** 网格由 A 变为 B 再变回 A 时，
    # 会发布第三个集合。由于参与哈希计算的快照包含 ``supersedes``，
    # 它的哈希值与第一个 A 不同，因此重新出现的网格会从头编号，
    # 不会继承原来 A 留下的尝试记录。成员摘要无法区分这两代 A，
    # 如果在发布计划与开启执行尝试之间发生中断，
    # 原来 A 的完成凭证就会被当成新一代的凭证。
    #
    # **``upstream`` 包含推导出此网格的各个计划的标识。** 下游计划的完整性和完成凭证，
    # 都是相对于运行时的上游网格而言的；上游网格一旦被取代，两者就都不能说明现状。
    # 例如，配置计划以晋级的十个配置为基础，即使基线扫描重跑后选出另一组十个配置，
    # 原配置计划仍会显示完整。将上游标识纳入计算，就能把下游完成凭证绑定到特定的上游
    # 代次。一旦上游计划被取代，依赖它的网格就没有有效的完成凭证，
    # 直到该网格自身的扫描重新运行。
    """Which grid, derived from which upstream grids, a recorded attempt was an attempt at.

    The plan name carries the predictions it was planned against, and not the grid: a sweep
    whose declared configurations change - an allocator added, a schedule withdrawn - supersedes
    the plan under the same name. Attempts numbered by plan name alone would then span the two
    grids, and the previous grid's successful attempt would be the latest one on record for a
    grid that has not run. Naming the attempts after the generation makes each one start its own
    numbering, so an unexecuted new grid has no attempts rather than an inherited one.

    **The plan's own identity, not a digest of its members.** A grid that changes from A to B
    and back to A publishes a third population, and its hash differs from the first A's because
    ``supersedes`` is inside the hashed snapshot - so the returning grid starts fresh numbering
    rather than inheriting the attempts the original A left. A member digest cannot tell the two
    A generations apart, and an interruption between publishing the plan and opening its attempt
    would then let the original A's attestation stand for the new one.

    **``upstream`` is the identities of the plans this grid was derived from.** A downstream plan
    is complete and attested against the grid that was upstream when it ran, and neither says
    anything once that upstream grid is superseded: the allocation plan built on ten advancing
    configurations stays complete after the baseline sweep re-runs and advances a different ten.
    Folding the upstream identities in makes the downstream attestation belong to one upstream
    generation, so superseding an upstream plan leaves the dependent grid unattested until its
    own sweep re-runs.
    """
    return members_digest((plan_hash, *upstream))


def sweep_attempt_name(plan_name: str, generation: str, attempt: int) -> str:
    # 中文说明
    # 扫描开始执行计划时发布的集合，每次执行尝试发布一次。
    """The population a sweep publishes when it starts executing its plan, once per attempt."""
    return f"{plan_name}-g{generation}-attempt-{attempt}"


def sweep_attestation_name(plan_name: str, generation: str, attempt: int) -> str:
    # 中文说明
    # 一次执行尝试顺利完成、没有任何失败时，扫描所发布的集合。
    #
    # 单凭计划无法判定这一点。计划在扫描运行*之前*发布，因此即使运行中断，
    # 也会留下一个可明确看出尚有缺项的计划，而不会让上一代计划继续生效。
    # 随后再检查计划成员是否完整。但即使某个成员执行失败，计划仍可能完整：
    # 如果失败是因为已注册的产物与当前有效的预测窗口不一致，对应的记录仍是一项
    # 已注册且内部完整的回测，而 ``require_complete`` 检查的是成员是否完整，
    # 并不检查这次运行是否成功。扫描遇到这种失败时会抛出异常，但这只会终止
    # *当次*进程，后续读取方并不会得知失败。冻结步骤恰好就是后续读取方，
    # 位于另一个笔记本中，而且通常运行在另一个进程里。
    #
    # **每次尝试都有各自的完成凭证，读取方要求最近一次尝试必须有
    # 凭证。** 如果每个计划只有一份凭证，一经写入就无法失效：扫描曾成功一次，
    # 后来重跑完全相同的网格时失败了，过期产物引发的正是这种情况，
    # 但首次运行的凭证仍然有效，冻结步骤就会凭它接受失败的尝试。
    # 为尝试编号，就能回答“这项扫描最近一次运行是否完成”，
    # 这才是真正需要回答的问题。每个名称都只使用一次，因此任何尝试或
    # 完成凭证都无需声明它取代了哪条记录。
    """The population a sweep publishes when that attempt finished with no failure.

    The plan alone cannot say this. It is published *before* the sweep runs, so that an
    interruption leaves a plan that is visibly short rather than a previous generation still
    in force, and completeness is then asked of its members. But a member can fail to execute
    and still leave the plan complete: where the failure is a registered artifact that
    disagrees with the prediction window in force, the row is a registered, internally whole
    backtest, and ``require_complete`` is answering a question about the member rather than
    about the run. The sweep raises on such a failure, which stops *that* process and tells a
    later reader nothing - and the freeze is a later reader, in another notebook and usually
    another process.

    **The attestation is per attempt, and the reader requires the latest attempt to carry
    one.** A single attestation keyed on the plan would be indelible: a sweep that succeeded
    once, then failed on a re-run of the identical grid - which is exactly the stale-artifact
    case - would leave the first run's attestation standing, and the freeze would accept the
    failed attempt on the strength of it. Numbering the attempts makes "did the last run of
    this sweep finish" answerable, which is the actual question. Each name is used once, so no
    attempt or attestation ever needs a supersedes declaration.
    """
    return f"{plan_name}-g{generation}-swept-{attempt}"


def _attempts(names: Collection[str], plan_name: str, generation: str) -> list[int]:
    # 中文说明
    # 此注册库为 ``plan_name`` 的这一代记录的执行尝试编号。
    """The attempt numbers this registry records for this generation of ``plan_name``."""
    prefix = f"{plan_name}-g{generation}-attempt-"
    found = []
    for name in names:
        if name.startswith(prefix):
            suffix = name[len(prefix) :]
            if suffix.isdigit():
                found.append(int(suffix))
    return sorted(found)


def open_sweep_attempt(study: Study, plan: OfficialPopulation, upstream: Sequence[str] = ()) -> int:
    # 中文说明
    # 记录本次运行即将执行 ``plan``，并返回此次尝试的编号。
    #
    # 在计划发布后立即调用，且早于任何成员的执行。这样，即使运行中途终止，
    # 也会留下一条没有完成凭证的尝试记录。记录包含计划自身的成员，并按顺序排列，
    # 因此既可按标识查找，也能说明这次尝试执行了哪些成员。
    #
    # ``upstream`` 是 :func:`upstream_plan_hashes` 为本次扫描返回的值。调用方已持有该值，
    # 因为在进行任何排名之前，它就必须先确认这些上游计划满足要求。
    """Record that this run is about to execute ``plan``, and return the attempt number.

    Called immediately after the plan is published and before any member executes, so that a
    run which dies part-way leaves an attempt with no attestation behind it. The members are
    the plan's own, sorted, so the record is addressable and carries what was attempted.

    ``upstream`` is what :func:`upstream_plan_hashes` returned for this sweep, and the caller
    has it because it had to require those plans before it could rank anything.
    """
    names = _population_names(study) or set()
    generation = sweep_generation(plan.hash, upstream)
    attempt = (max(_attempts(names, plan.name, generation), default=0)) + 1
    OfficialPopulation.create(
        study,
        name=sweep_attempt_name(plan.name, generation, attempt),
        member_kind="backtest",
        members=sorted(set(plan.members)),
    )
    return attempt


def attest_sweep(
    study: Study, plan: OfficialPopulation, attempt: int, upstream: Sequence[str] = ()
) -> OfficialPopulation:
    # 中文说明
    # 记录 ``plan`` 的第 ``attempt`` 次尝试已完整执行，没有任何失败。
    #
    # 扫描笔记本遇到任何失败都会抛出异常，只有通过这一步才会调用此函数，
    # 所以能执行到这里本身就说明了要记录的事实。各处统一调用此函数，无需分别拼装名称，
    # 原因与在这里统一定义 :func:`sweep_plan_name` 相同：三个笔记本各自发布计划，冻结步骤读取
    # 这三个计划；在四处分别实现同一命名约定，其中一处就可能有所不同。
    """Record that attempt ``attempt`` of ``plan`` executed in full, with no failure.

    Called by a sweep notebook after it has raised on any failure, so reaching it is the
    statement being recorded. One call rather than a name built at each site, for the reason
    :func:`sweep_plan_name` is owned here: three notebooks publish plans and the freeze reads
    all three, and a convention spelled out in four places can differ in one of them.
    """
    return OfficialPopulation.create(
        study,
        name=sweep_attestation_name(plan.name, sweep_generation(plan.hash, upstream), attempt),
        member_kind="backtest",
        members=sorted(set(plan.members)),
    )


def _attested(names: set[str] | None, plan: OfficialPopulation, upstream: Sequence[str]) -> bool:
    # 中文说明
    # 针对该计划网格的最近一次已记录尝试是否顺利完成，且没有任何失败。
    #
    # 没有尝试记录不能算作成功。引入尝试记录之前就已登记的计划都没有这类记录，
    # 而这些计划的扫描恰恰从未记录过运行结果。检查针对的是某一代网格，
    # 它从特定代次的上游网格推导而来，
    # 见 :func:`sweep_generation`。
    """Whether the latest recorded attempt at this plan's grid finished without a failure.

    An absent attempt is not a success. Plans recorded before attempts existed have none, and
    their sweeps are exactly the runs whose outcome was never written down. The question is
    asked of one generation of the grid, derived from one generation of the grids upstream of
    it: see :func:`sweep_generation`.
    """
    if names is None:
        return False
    generation = sweep_generation(plan.hash, upstream)
    attempts = _attempts(names, plan.name, generation)
    if not attempts:
        return False
    return sweep_attestation_name(plan.name, generation, attempts[-1]) in names


def _population_names(study: Study) -> set[str] | None:
    # 中文说明
    # 此注册库记录的所有正式集合的名称；没有对应表时返回 ``None``。
    #
    # ``None`` 表示注册库早于正式集合机制。只有在这种情况下，计划缺失才不能
    # 说明任何问题。读取时发生的其他错误都会向上传播：
    # 等待锁超时不能说明该案例研究没有发布计划。
    """Every official population name this registry records, or ``None`` where it has no table.

    ``None`` is the registry that predates official populations, which is the one state in
    which an absent plan is not evidence of anything. Any other failure to read propagates:
    a lock timeout is not a case study that publishes no plans.
    """
    # 采用与此注册库其他所有读取方相同的超时设置。现在构建候选范围时，
    # 每个 (label, stage) 组合都要读取一次，以前则是每个标签读取一次，因此读取时
    # 更有可能遇到另一个进程中的扫描正在写入并持有锁。
    # 如果使用 SQLite 默认的五秒超时，重建就会中止，而无法继续等待。
    # 如果等待确实超时，异常仍会向上传播：注册库被锁定，不能说明该案例研究
    # 没有发布计划。
    try:
        with sqlite3.connect(
            f"file:{study.root / 'run_log' / 'registry.db'}?mode=ro", uri=True, timeout=120.0
        ) as db:
            db.execute("PRAGMA busy_timeout = 60000")
            return {row[0] for row in db.execute("SELECT name FROM official_populations")}
    except sqlite3.OperationalError as exc:
        if "no such table" in str(exc):
            return None
        raise


def publishes_sweep_plans(study: Study, case_study: str) -> bool:
    # 中文说明
    # 此注册库是否记录过该案例研究在任一代次的扫描计划。
    #
    # 这可以区分两类案例研究：一类的扫描会发布计划，另一类的扫描早于计划机制。
    # 对于前者，如果按当前预测所对应的名称找不到计划，就表示扫描还没有针对这些预测
    # 运行，因而无法构建候选范围。对于后者，本就没有计划可查，因此各阶段整体纳入，
    # 从而保留这些案例研究发表时的
    # 候选范围。
    #
    # 这里查询整个命名空间，无需另行声明，因为案例研究一旦发布过计划就无法撤回这一事实：
    # 旧代次始终可以按名称读取。
    """Whether this registry records any sweep plan for this case study, under any generation.

    What separates a case study whose sweeps publish plans from one whose sweeps predate them.
    For the first, a plan absent under the name the current predictions imply means the sweep
    has not run against them, and the field cannot be built. For the second there is nothing to
    look up and the stages are admitted whole, which is the field those case studies were
    published with.

    Asked of the whole name space rather than declared, because a case study that has published
    a plan cannot un-publish one: the old generations stay readable by name forever.
    """
    names = _population_names(study)
    if names is None:
        return False
    prefixes = tuple(f"{case_study}-{key}-" for key in PLAN_STAGE_KEYS.values())
    return any(name.startswith(prefixes) for name in names)


def _upstream_hashes(
    study: Study, case_study: str, label: str, stage: str, in_force: frozenset[str] | None
) -> tuple[str, ...]:
    # 中文说明
    # 推导出本阶段网格的各个计划的标识，按上游在前的顺序排列。
    #
    # 要求先核验这些计划，可以防止下游扫描对尚未完成的上游扫描结果进行排名。
    # 这种情况确实发生过：该案例研究曾在基线扫描仍在运行时就发布了配置计划和风险计划，
    # 两者选出的十个晋级配置中，有三个并不在基线扫描完成后选出的
    # 十个配置之列。
    #
    # 通过 :func:`_plan_in_force` 读取计划，因此每个上游计划也必须完整，
    # 并具有与其自身上游相符的完成凭证。递归一直持续到基线，
    # 因为基线没有上游。
    #
    # 如果某个上游计划缺失，这里只是不加入相应的标识，不会抛出异常。案例研究是否
    # 允许缺少上游计划，要根据候选范围判断。:func:`planned_backtests` 已在构成候选范围的
    # 每个阶段做出判断，也会检查扫描笔记本在排名前必须核验的两个阶段。
    # 如果这里也抛出异常，就无法单独查询某一阶段，
    # 而 ``unfinished_sweep_plans`` 正是通过单独查询来逐阶段报告结果的。
    """The identities of the plans this stage's grid was derived from, upstream first.

    Requiring them is what makes a downstream sweep unable to rank an upstream sweep that has
    not finished. That is not hypothetical: this case study's allocation and risk plans were
    once published while its baseline sweep was still running, and three of the ten
    configurations they advanced were not the ten the finished baseline gives.

    Reads through :func:`_plan_in_force`, so each upstream plan is required complete and
    attested against its own upstream in turn, and the recursion ends at the baseline, which
    has none.

    An upstream plan that is absent contributes nothing rather than raising here. Whether a
    case study is allowed to have one absent is a question about the field, and
    :func:`planned_backtests` already answers it at every stage the field is built from - and
    at the two stages a sweep notebook requires before it ranks. Raising here as well would
    make a single stage unaskable in isolation, which is how ``unfinished_sweep_plans`` reports
    per stage.
    """
    hashes: list[str] = []
    for upstream in UPSTREAM_STAGES.get(stage, ()):
        plan = _plan_in_force(study, case_study, label, upstream, in_force)
        if plan is not None:
            hashes.append(plan.hash)
    return tuple(hashes)


def _plan_in_force(
    study: Study, case_study: str, label: str, stage: str, in_force: frozenset[str] | None
) -> OfficialPopulation | None:
    # 中文说明
    # 本阶段当前有效的计划，要求计划完整、具有完成凭证，并覆盖当前预测池。
    #
    # 如果该标签在此阶段从未记录过计划，则返回 ``None``。计划缺失与计划为空有别：
    # ``create`` 会拒绝空成员列表，因此已记录的计划总会纳入一些成员。
    # 缺失也有别于无法读取或指向不明确。如果一个名称解析到两个当前有效的标识，
    # 说明版本沿革已出现分叉，需要人工处理。无论把读取失败还是歧义误判为缺失，
    # 都会导致成员筛选失效，把历史记录也纳入候选范围。
    #
    # 返回已记录计划的成员之前，必须先确认计划完整。计划在扫描执行*之前*发布，
    # 因此扫描中断后留下的恰好是当前有效但不完整的计划；如果按它筛选，
    # 就只会对网格中已经完成的部分进行排名。冻结步骤通过 :func:`unfinished_sweep_plans`
    # 做同样的检查，并在这种情况下拒绝冻结。现场重建也必须得出相同结论，否则，
    # 读者在扫描中途重建候选范围时，就会得到冻结步骤原本会拒绝给出的
    # 遴选结果。
    #
    # 完整性是必要条件，但并不充分，因此还需要完成凭证。见
    # :func:`sweep_attestation_name`：如果某个成员因为已注册的产物来自不同的预测窗口而执行失败，
    # 计划仍然完整，而且只有当次运行知道发生了失败。
    #
    # **计划还必须描述当前有效的预测池，这一点要根据计划内容判断，
    # 不能只看名称。** 此前名称包含 :func:`predictions_identity`，查找时要求该值完全相等。
    # 之所以如此，是因为曾尝试从成员一侧推断，即检查每个计划成员是否仍依赖有效的预测；
    # 这能发现预测池中已移除的预测，却看不到新增的预测，
    # “因为依赖新预测的回测在扫描运行之前并不存在”。
    # 就这个比较方向而言，确实如此；但同样两个集合也可以反向比较。
    # 这里两个方向都检查，
    # 并分别列出各自发现的预测：
    #
    # * ``in_force - planned`` 找出**没有**计划回测的预测。还没有任何回测
    #   评估过它们，因此网格确实有缺项。只对基线做这项检查：只有这个阶段的网格
    #   直接取自预测池，配置和风险阶段则只回测各自上游选出的配置。
    #   例如，在 ``sp500_equity_option_analytics`` 的方向标签上，六十个配置只有十个晋级。
    #   如果要求这些阶段覆盖整个预测池，即使整个流程完全按声明执行，
    #   也会报出五十个未覆盖项。
    # * ``planned - in_force`` 找出此网格回测过、但预测池后来已移除的预测。
    #   每个阶段都要检查这一项，因为移除预测会改变下一阶段选取晋级配置所依据的排名：
    #   如果十个晋级配置中去掉一个，原先排在第十一的配置现在就应晋级。
    #   然而，配置计划仍然完整，仍有对应于未变的基线计划哈希值的完成凭证，却只回测了剩下的九个。
    #   如果缩小成员范围，只对这九个配置进行排名，发布的网格就不再符合规则。
    #
    # 因此，核验计划时依据的是规则本身，即计划回测的预测是否恰好是该标签的预测池今天允许纳入的预测，
    # 而非要求摘要与同一规则在过去某天生成的摘要相等。两者有实质区别：
    # 摘要根据 ``prediction_members_in_force`` 计算，其筛选逻辑在代码库中实现，
    # 因此只要修正这段代码，即使其他一切都没有改变，摘要也会变化。
    # 一个案例研究的十五个计划曾因此在一个下午全部失效，见 :func:`sweep_plan_name`。
    # 这也是分别报告两类检查结果的原因：一种需要运行扫描，另一种需要重新推导该阶段的网格。
    """The plan in force for this stage, complete, attested and covering the current pool.

    ``None`` where no plan is recorded for this stage of this label at all. Absent is distinct
    from empty: ``create`` refuses an empty member list, so a recorded plan always admits
    something. It is also distinct from unreadable and from ambiguous - a name resolving to two
    current identities is a forked lineage that needs a person, and reading either of those as
    absence would drop the membership filter and admit historical rows.

    A recorded plan is required to be complete before its members are handed back. Plans are
    published *before* their sweep executes, so a current-but-incomplete plan is exactly what
    an interruption leaves, and filtering to it would rank the part of the grid that finished.
    The freeze asks the same question through :func:`unfinished_sweep_plans` and declines; a
    live rebuild has to reach the same answer, or a reader rebuilding the field mid-sweep gets
    a selection the freeze would have refused to make.

    Completeness is necessary and not sufficient, so the attestation is required too. See
    :func:`sweep_attestation_name`: a member that failed against a registered artifact from a
    different prediction window leaves the plan complete, and only the run knows it failed.

    **And it has to describe the pool in force, which is asked of the plan's contents rather
    than of its name.** The name used to carry :func:`predictions_identity` and the lookup used
    to be an equality on it, because the member-side inference that was tried - does every
    planned member still ride a prediction in force - catches a prediction the pool lost and
    cannot see one it gained, "because the backtests that would ride a new prediction do not
    exist until the sweep runs". That is true of that direction, and the other direction is
    readable off the same two sets. Both are asked here, and each names what it found:

    * ``in_force - planned`` is the predictions that have **no** planned backtest. Nothing has
      priced them, so the grid really is short. Asked of the baseline only: it is the one stage
      whose grid is drawn from the pool, while allocation and risk price the configurations
      their upstream advanced - ten of sixty on ``sp500_equity_option_analytics``'s direction
      labels - and charging those against the pool reports fifty uncovered on a chain doing
      exactly what it declares.
    * ``planned - in_force`` is the predictions this grid priced that the pool has since lost.
      Asked of every stage, because a removal moves the ranking the stage after it advances
      from: drop one of ten advancing configurations and the eleventh should now advance, while
      the allocation plan is still complete, still attested against an unchanged baseline plan
      hash, and prices nine. Narrowing the members and ranking the nine would publish a grid
      the rule no longer specifies.

    So what the plan is held to is the rule - does it price exactly the predictions this label's
    pool admits today - rather than an equality against the digest that rule produced on some
    earlier day. The difference is not cosmetic: the digest is computed from
    ``prediction_members_in_force``, whose screen is repo code, so it moves when that code is
    corrected and nothing else has changed at all. That is what retired all fifteen of one case
    study's plans in one afternoon - see :func:`sweep_plan_name` - and it is also why the two
    findings are reported separately: one is a sweep to run and the other is a stage to re-derive.
    """
    recorded = _plan_names_in_force(study, case_study, label, stage)
    if not recorded:
        return None
    first_failure: _PlanDoesNotCover | None = None
    for name in recorded:
        try:
            return _plan_under_name(study, name, case_study, label, stage, in_force)
        except _PlanDoesNotCover as exc:
            # 只捕获这一种异常。计划不完整或缺少完成证明，并不表示它针对另一个预测池，
            # 而是表示有一次扫描必须报告。跳过它就会让旧计划代它通过检查。
            # 这种情况确实可能发生：计划名称取决于整个预测池的哈希值，覆盖情况却按标签检查，
            # 因此，只要一个标签的预测发生变化，预测未变的每个*其他*标签
            # 也都会得到新的计划名称。如果这些新扫描中有一次中断，
            # 它的前一个计划恰好覆盖完全相同的预测，
            # 因而会通过检查。
            if first_failure is None:
                first_failure = exc
    assert first_failure is not None
    raise first_failure


def _plan_under_name(
    study: Study,
    name: str,
    case_study: str,
    label: str,
    stage: str,
    in_force: frozenset[str] | None,
) -> OfficialPopulation | None:
    # 中文说明
    # 检查一个已记录的计划是否满足 :func:`_plan_in_force` 列出的全部条件。
    """One recorded plan, held to every condition :func:`_plan_in_force` documents."""
    names = _population_names(study)
    if names is None:
        return None
    plan = OfficialPopulation.one(study, name=name)
    plan.require_complete()
    upstream = _upstream_hashes(study, case_study, label, stage, in_force)
    if not _attested(names, plan, upstream):
        raise ValueError(
            f"sweep plan {name} is complete but records no attestation for the grid it now "
            "describes, so the run that filled it either reported failures, did not finish, "
            "or ran against an upstream grid that has since been superseded; re-run that sweep"
        )
    if in_force is not None:
        wanted = _in_force_for_label(study, in_force, label)
        planned = _plan_predictions(study, plan.members)
        # 如果某个阶段的网格取自预测池，就必须对池中的所有预测进行回测。只有基线阶段如此，
        # 后续两个阶段只回测各自上游选出的配置。
        if not UPSTREAM_STAGES.get(stage, ()):
            _refuse(
                sorted(wanted - planned),
                f"sweep plan {name} prices {len(plan.members)} backtests and none of them "
                f"rides {{count}} of the {len(wanted)} {label} prediction sets in force: "
                "{listed}. This grid was not asked to include them, so ranking what it does "
                "hold would rank a grid the pool no longer describes. Whether some earlier run "
                f"priced them is a separate question - what is missing is a {stage!r} plan "
                f"covering the pool in force. Run the {stage!r} sweep for {label}.",
            )
        # 这项检查适用于每个阶段，包括链中更上层的阶段。一个预测退出预测池，
        # 就会改变下一阶段据以筛选配置的排名：如果十个入选配置中有一个被移除，
        # 原先排第十一的配置现在就应入选。但由于上游计划的标识没有变化，
        # 下游计划仍然完整，其完成证明也仍然有效。
        _refuse(
            sorted(planned - wanted),
            f"sweep plan {name} prices {{count}} {label} prediction sets the pool no longer "
            "admits: {listed}. What the rule selects from has changed under this grid, so "
            f"ranking the members that are left would publish a {stage!r} grid the rule no "
            f"longer specifies - and any stage derived from it advanced from a ranking that "
            f"has moved. Re-run the {stage!r} sweep for {label}.",
        )
    return plan


class _PlanDoesNotCover(RuntimeError):
    # 中文说明
    # 此计划的网格与当前生效的预测池所包含的预测不同。
    #
    # 为这种失败单设异常类型，因为只有它反映的是查了*哪个*计划，
    # 而非该计划对应的扫描出了什么问题。另一个已记录的计划可能覆盖预测池，
    # 因此 :func:`_plan_in_force` 会继续查找。完整性和完成证明则不同：
    # 只要有一项未通过，就需要重新运行扫描，必须报告，不能跳过。
    # 该异常继承 ``RuntimeError``，这样，捕获此类异常的 :func:`unfinished_sweep_plans`
    # 就能继续原样报告它。
    """This plan's grid and the pool in force do not describe the same predictions.

    Its own type, because it is the one failure that says something about *which* plan was
    asked rather than about the sweep behind it: another recorded plan may cover the pool, and
    :func:`_plan_in_force` goes on to ask. Completeness and attestation are not like that - a
    plan failing either is a sweep to re-run, and it has to be reported rather than fallen
    past. A ``RuntimeError`` so that :func:`unfinished_sweep_plans`, which catches that, keeps
    reporting it unchanged.
    """


def _refuse(missing: Sequence[str], template: str) -> None:
    # 中文说明
    # 按 ``template`` 抛出异常，最多列出 ``missing`` 中的五项；若没有缺失项，则直接返回。
    """Raise ``template`` naming up to five of ``missing``, or return where there are none."""
    if not missing:
        return
    listed = ", ".join(missing[:5])
    if len(missing) > 5:
        listed += f" (+{len(missing) - 5} more)"
    raise _PlanDoesNotCover(template.format(count=len(missing), listed=listed))


def _plan_members(
    study: Study, case_study: str, label: str, stage: str, in_force: frozenset[str] | None
) -> set[str] | None:
    # 中文说明
    # 返回当前生效计划纳入的回测；若没有计划记录，则返回 ``None``。
    #
    # 返回全部成员。:func:`_plan_in_force` 已经检查过，计划回测的每个预测
    # 都必须仍在池中，因此无需缩小范围。如果计划包含预测池已经移除的成员，
    # 检查时就会抛出异常，不会在这里悄悄将其剔除。
    # 最初的做法就是剔除这些成员，但这样做是错的：调用方拿到的网格
    # 已不符合规则，却收不到任何提示。
    """The backtests the plan in force admits, or ``None`` where no plan is recorded.

    The members are handed back whole. :func:`_plan_in_force` has already required that every
    prediction this plan priced is still in the pool, so there is nothing to narrow: a plan
    carrying a member the pool dropped raises there rather than being quietly trimmed here.
    Trimming was the first shape of this and it is the wrong one - it hands a caller a grid the
    rule no longer specifies while reporting nothing.
    """
    plan = _plan_in_force(study, case_study, label, stage, in_force)
    return None if plan is None else set(plan.members)


def upstream_plan_hashes(
    study: Study,
    *,
    case_study: str,
    label: str,
    stage: str,
    prediction_hashes: Collection[str] | None,
) -> tuple[str, ...]:
    # 中文说明
    # 返回扫描笔记本传给 :func:`open_sweep_attempt` 和 :func:`attest_sweep` 的上游计划哈希值。
    #
    # 调用此函数也就执行了前置检查：本阶段网格所依赖的每次上游扫描都必须
    # 针对当前生效的预测集发布计划、完成计划中的全部回测，并记录完成证明，
    # 否则就会抛出异常。如果扫描在调用此函数之前就开始排名，参与排名的记录
    # 可能不属于任何当前生效的上游计划。
    """What a sweep notebook passes to :func:`open_sweep_attempt` and :func:`attest_sweep`.

    Calling it is also the requirement: it raises unless every upstream sweep this grid is
    derived from has published a plan against the prediction sets in force, filled it, and
    attested it. A sweep that ranks before calling it is ranking rows that no current upstream
    plan need contain.
    """
    return _upstream_hashes(study, case_study, label, stage, _in_force(prediction_hashes))


def _in_force(prediction_hashes: Collection[str] | None) -> frozenset[str] | None:
    # 中文说明
    # 返回计划必须覆盖的预测池；若案例研究未声明预测池，则返回 ``None``。
    """The prediction pool a plan has to cover, or ``None`` where the case study declares none."""
    return None if prediction_hashes is None else frozenset(prediction_hashes)


def planned_backtests(
    study: Study,
    *,
    case_study: str,
    label: str,
    stage: str,
    prediction_hashes: Collection[str] | None,
) -> set[str] | None:
    # 中文说明
    # 返回某阶段计划纳入的回测，供调用方对该阶段的记录排名。
    #
    # 如果案例研究的所有阶段都没有计划记录，则返回 ``None``。这样，引入计划之前的
    # 案例研究就能保留发布时的候选范围。如果案例研究已有计划记录，却缺少当前计划，
    # 就表示从未针对这个标签和阶段运行过扫描。对其历史记录排名，等于对一个从未声明过的
    # 网格排名，因此会抛出异常。如果计划存在，却未覆盖当前生效的预测池，
    # :func:`_plan_in_force` 会抛出异常，列出未覆盖的成员。
    """The backtests a stage's plan admits, for a caller that ranks that stage's rows.

    ``None`` where this case study records no plan for any stage, which is how the case studies
    that predate plans keep the field they were published with. Where it records plans and this
    one is absent, the sweep has never run for this label and stage and ranking its historical
    rows would rank a grid nothing declared, so it raises. A plan that exists but does not
    cover the pool in force raises from :func:`_plan_in_force`, naming the members it misses.
    """
    in_force = _in_force(prediction_hashes)
    members = _plan_members(study, case_study, label, stage, in_force)
    if members is None and publishes_sweep_plans(study, case_study):
        raise RuntimeError(
            f"{case_study} publishes sweep plans, and none is recorded for {label} "
            f"at the {stage!r} stage under any generation of the prediction pool. "
            "That sweep has not been run, so the rows this stage does have "
            "belong to another generation. Run the sweep for this label."
        )
    return members


def unfinished_sweep_plans(
    study: Study,
    *,
    case_study: str,
    labels: Sequence[str],
    prediction_hashes: Collection[str] | None = None,
    stages: Sequence[str] = tuple(PLAN_STAGE_KEYS),
) -> list[str]:
    # 中文说明
    # 列出已声明标签中缺失或未执行完毕的扫描计划，每个计划一行。
    #
    # 扫描笔记本在注册任何回测之前，先计算所有拟注册回测的标识，
    # 再将这份清单发布为正式集合。这里逐一检查每个计划，确认其成员
    # 是否全部存在且完整。关于扫描是否完成，这是注册库唯一能切实回答的问题。
    #
    # 之所以这样检查，是因为其他办法都行不通。扫描中断后留下的记录，
    # 看起来与规模较小但已完成的扫描完全一样：该阶段有记录，留下的每种模型
    # 配置都有完整记录，只是总行数较少，却没有参照值可供比较。
    # 是否有该阶段的记录、行数和配置数，这些判据都试过，每一种都会把中断的
    # 扫描当作已完成。计划提供的正是这些判据缺少的参照。
    #
    # **检查每个已声明的标签，而非根据现有记录推断出的标签子集。** 早期版本
    # 只等待那些在基线之后的阶段已有记录的标签，因此无论哪个标签先运行，
    # 都可能在其余标签尚未启动时就封存候选范围。仅凭注册库无法区分这两种状态，
    # 而一旦根据先运行的标签冻结集合，其余标签就会被永久排除。
    # 这里没有哪个标签原本就不打算继续扫描：如果入选配置少于声明的数量，
    # 配置分配笔记本就会抛出异常，因此没有让某个标签止步于基线阶段的执行路径。
    # 如果将来增加这样的路径，就必须公布这项决定，
    # 因为仅凭现有记录无法将它与尚未启动的运行区分开来。
    #
    # **计划实际使用了哪些预测，要从计划成员中读取，而非通过匹配计划名称来判断。**
    # 名称包含 :func:`predictions_identity`，过去查找计划时也会匹配这一部分。
    # 因此，如果扫描未针对当前生效的预测池运行，就无法按所查名称找到计划，
    # 而计划缺失已有相应的处理逻辑。这回答了原来的问题，却也对另一种情况
    # 给出了同样的答案：只要预测池因任何原因发生变化，哪怕只是修正了计算
    # 预测池的筛选逻辑，即使扫描、记录和网格都没有变化，所有计划也都会显示为缺失。
    # 现在 :func:`_plan_in_force` 根据计划内容检查覆盖情况，
    # 报告具体遗漏的成员，而不再报告整个计划缺失。
    #
    # 计划缺失和计划不完整有意采用相同的报告方式。从未写入计划，说明扫描
    # 要么尚未运行，要么运行于开始记录计划之前。两种情况下，
    # 扫描结果都不能封存到不可变集合中。
    #
    # 这里还会捕获 ``OperationalError``，因为早于正式集合机制的注册库没有相应的表可查，
    # 这种情况表示计划缺失，并非计划损坏。
    # 捕获 ``RuntimeError`` 则是因为预测池未被覆盖时会抛出这种异常。
    """Which of the declared labels' sweep plans are absent or not fully executed, one line each.

    A sweep notebook computes every backtest identity it intends to register before it
    registers any of them, and publishes that list as an official population. This asks each
    plan whether every member is present and complete, and that is the only question about a
    sweep's completion the registry can actually answer.

    It is asked because none of the alternatives work. An interrupted sweep leaves rows that
    look exactly like a smaller finished one: the stage is present, the surviving model
    configurations are each fully represented, and the row count is simply lower with nothing
    to compare it against. Stage presence, row counts and configuration counts were each tried
    and each accepts an interruption as complete. The plan is the comparison they lacked.

    **Every declared label is asked, not a subset inferred from the rows.** An earlier version
    waited only on labels that already had rows past their baseline, so that whichever label
    ran first could seal the field while the rest had not started - the two states are
    identical in the registry, and a set frozen in the first one locks the others out
    permanently. A label whose sweep is genuinely not intended does not exist here: the
    allocation notebook raises rather than advancing fewer configurations than it declared, so
    there is no path that stops a label at its baseline. Should one ever be added, it has to
    publish that decision, because nothing in the rows distinguishes it from an unstarted run.

    **Which predictions a plan ran against is read from its members, not matched into its
    name.** The name carries :func:`predictions_identity` and it used to be part of the lookup,
    so a sweep that had not run against the pool in force was absent under the name being
    looked up - and absent was already handled. That answered the question, and it answered a
    second one the same way: a pool that moved for any reason at all, including a correction to
    the screen that computes it, made every plan absent with no sweep, row or grid having
    changed. :func:`_plan_in_force` asks the covering question of the plan's contents instead,
    and reports the members it misses rather than the plan being gone.

    Absent and incomplete are reported the same way on purpose. A plan that was never written
    is a sweep that either has not run or ran before plans were recorded, and neither is a
    sweep whose results may be sealed into an immutable set.

    ``OperationalError`` is caught alongside the rest because a registry that predates official
    populations has no table to query, which is an absent plan and not a broken one.
    ``RuntimeError`` is caught because that is what an uncovered pool raises.
    """
    in_force = _in_force(prediction_hashes)
    predictions = predictions_identity(prediction_hashes)
    unfinished: list[str] = []
    for label in labels:
        for stage in stages:
            # 如果现在运行扫描，就会用这个名称发布计划。因此，即使计划缺失，报告中也有
            # 可供查找的具体名称，而不是 `None`。
            recorded = _plan_names_in_force(study, case_study, label, stage)
            name = (
                recorded[0] if recorded else sweep_plan_name(case_study, label, stage, predictions)
            )
            try:
                if _plan_in_force(study, case_study, label, stage, in_force) is None:
                    raise KeyError(
                        f"no sweep plan is recorded for {label} at the {stage!r} stage "
                        "under any generation of the prediction pool"
                    )
            except (
                KeyError,
                ValueError,
                RuntimeError,
                sqlite3.OperationalError,
            ) as exc:
                unfinished.append(f"{label} {stage} ({name}): {exc}")
    return unfinished


def _complete_only(study: Study, rows: pl.DataFrame, *, planned: bool) -> pl.DataFrame:
    # 中文说明
    # 返回回测已完整注册的记录；对于不完整的回测，按规则拒绝处理，避免绕过它们直接排名。
    #
    # 过去只有实时排名才检查完整性，而且是在候选范围构建之后。检查时，覆盖统计
    # 已经结束，冻结流程也已将该记录纳入候选。因此，如果某个标签唯一的基线记录
    # 只写了一半，它仍会计入覆盖统计，随后却从排名中消失。读者在全新克隆的副本中
    # 走实时排名流程，就可能选出冻结流程拒绝的配置。
    # ``CandidateSet.create`` 会拒绝不完整的成员，因此冻结流程得出的判断相同；
    # 现在两条流程也在同一步作出这一判断。
    #
    # 如果成员由计划确定，只要有成员不完整，就必须停止。计划在扫描运行前就已发布，
    # 而且在采用计划时已经要求它完整。因此，如果某个成员现在不完整，就表示注册库
    # 已不再包含计划所列的全部内容。对其余成员排名，就会发布一个扫描从未完成的网格。
    # 如果成员并非由计划确定，也就是案例研究早于计划机制，则剔除不完整的成员。
    # 实时排名一直如此处理；现在的变化是将剔除操作移到覆盖统计之前，
    # 而不再等到统计之后。
    """The rows whose backtest is registered whole, refusing rather than ranking around the rest.

    Completeness used to be applied after the field was built, by the live ranking alone. That
    put it after the coverage check and after the freeze had already accepted the row, so a
    label whose only baseline was half-written counted towards coverage and then vanished from
    the ranking - and a reader's clean clone, which takes the live path, could select a
    configuration the frozen path had refused. ``CandidateSet.create`` refuses partial members,
    so the freeze reaches the same answer; the two paths now reach it at the same point.

    Where a plan decided the membership, incomplete is a hard stop: the plan was published
    before its sweep ran and required complete on the way in, so a member that is not complete
    now means the registry no longer holds what the plan says it does, and ranking the rest
    would publish a grid the sweep never finished. Where no plan did - the case studies that
    predate them - the member is dropped, which is what the live ranking always did with it;
    what changes is that it is dropped before the coverage tally rather than after.
    """
    if rows.is_empty():
        return rows
    incomplete: list[str] = []
    for member_hash in rows["backtest_hash"].to_list():
        reason = study.results.open(member_hash).completeness()
        if reason is not None:
            incomplete.append(f"{member_hash} ({reason})")
    if not incomplete:
        return rows
    if planned:
        raise RuntimeError(
            "a sweep plan admits validation backtests that are registered but not complete, "
            "so the registry no longer holds the grid the plan describes and the field cannot "
            "be built until that sweep is re-run: " + "; ".join(incomplete[:5])
        )
    dropped = {entry.split(" ", 1)[0] for entry in incomplete}
    return rows.filter(~pl.col("backtest_hash").is_in(list(dropped)))


def resolve_field_members(
    study: Study,
    *,
    case_study: str,
    prediction_hashes: Any,
    resolve_best_backtest_runs: Any,
    stages: tuple[str, ...] = FIELD_STAGES,
    coverage_stage: str = COVERAGE_STAGE,
) -> pl.DataFrame:
    # 中文说明
    # 返回所有已声明标签在候选范围所涵盖阶段中的全部合格验证回测。
    #
    # **每个已声明的标签都采用等权重回测**，因此各标签之间可以比较。
    # 如果某个已声明的标签没有基线记录，就表示运行尚未完成。该名称对应的集合
    # 不可更改，因此此时冻结，就会发布一个再也无法添加成员的候选范围。
    #
    # **仅凭某阶段的记录无法判断它是否完成，基线阶段也不例外。** 每次扫描都会
    # 规划一个网格：预测与入场方案的组合、配置与 top-k 取值及分配器的组合，或一个
    # 入选配置与各项风险控制措施的组合。运行中断后留下的记录，无论怎么看都像一个
    # 规模较小但已完成的网格：该阶段有记录，留下的每种配置也都有完整记录。
    # 是否有该阶段的记录、行数和配置数，这些判据都试过，每一种都会把中断当作完成。
    # 覆盖检查能发现完全没有基线记录的标签，
    # 却无法判断基线扫描是否中途停止。
    #
    # 能回答这个问题的是计划本身。扫描笔记本在执行前算出每个预期回测的标识，
    # 并将清单发布为正式集合。因此，判断是否完成，是对已记录的计划调用
    # ``require_complete``，而非根据注册库中碰巧存在的记录推断。
    # 这项检查应在冻结候选范围时执行，因为冻结不可逆。
    # 本函数负责构建候选范围，由调用方决定能否将其封存。
    #
    # **只要有计划记录，成员资格就由计划决定，而且计划必须完整。**
    # 如果只检查计划是否完整，计划就成了摆设：即使网格已被取代，例如撤销了某个
    # 入场方案、撤销了某个分配器或删除了某个 top-k 取值，旧网格留下的记录所用的
    # 预测仍可能有效。这些记录因而仍有资格入选，甚至可能胜出，尽管没有任何现行计划
    # 包含它们。将每个阶段限定为其计划中的成员，发布的候选范围才是扫描实际声明的网格。
    # 要求计划完整，也能防止在扫描途中重建候选范围时只对已完成的那部分网格排名。
    # 对于没有计划记录的阶段，可以整阶段纳入，这使早于计划机制的案例研究能够保留
    # 发布时的候选范围。是否这样处理，取决于注册库是否曾为该案例研究记录过计划，
    # 而非眼前这个计划是否恰好缺失。如果曾记录过计划，缺少当前计划就表示对应的扫描
    # 尚未针对当前生效的预测运行。如果仍然构建候选范围，每位实时重建它的读者
    # 都会得到与冻结集合不同的成员。因此，
    # 函数会抛出异常。
    #
    # **检查计划时，以它现在描述的网格为准，而非它运行时描述的网格。**
    # 完成证明按代次命名，而代次包含各上游计划的标识。因此，如果基线扫描重新运行，
    # 选出了不同的十个配置，那么基于原先十个配置构建的分配计划与风险计划就失去了
    # 适用的完成证明，直到各自的扫描重新运行。否则，它们会一直被视为完整且已有证明。
    # 本案例研究就曾处于这种状态：分配计划与风险计划发布时，
    # 为它们提供配置的基线扫描还要一个小时才结束。
    #
    # 在上述处理之前，先剔除没有夏普比率的记录。筛选按验证回测的夏普比率排名，
    # 所以这些记录按规则就没有资格入选。如果保留，它们会先计入覆盖统计，随后
    # ``best_validation_sharpe`` 会因为集合中存在无法排名的成员而拒绝整个冻结集合。
    # 对于已注册但不完整的成员，:func:`_complete_only`
    # 也在同一步处理，原因相同：过去这两类记录都是在覆盖统计之后才处理，
    # 所以即使某个标签唯一的基线记录无法排名或只写了一半，它也能通过覆盖检查，
    # 随后却从候选范围中消失。
    """Every eligible validation backtest across the declared labels and the field's stages.

    **Every declared label is backtested equal-weight**, and that is what makes the labels
    comparable, so a declared label with no baseline rows means the run is unfinished. The
    set is immutable under its name, so freezing there publishes a field nothing can add to.

    **Whether a stage is finished is not readable from its rows, the baseline included.** Each
    sweep plans a grid - predictions by entry scheme, configurations by top-k by allocator, one
    carrier by risk control - and an interrupted run leaves rows that look like a smaller
    finished grid from every angle: the stage is present, and each surviving configuration is
    fully represented. Presence, row counts and configuration counts were all tried and each of
    them accepts an interruption as complete. Coverage catches a label with no baseline at all
    and says nothing about a baseline that stopped part-way.

    What answers it is the plan itself. The sweep notebooks compute every expected backtest
    identity before executing, and publish that list as an official population, so completion
    is ``require_complete`` on a recorded plan rather than an inference from what happens to be
    in the registry. That check belongs where the field is frozen, since it is the freeze that
    is irreversible; this function builds the field and the caller decides whether it may be
    sealed.

    **Where a plan is recorded, it also decides membership, and it has to be complete.**
    Checking a plan only for completeness left it decorative: a superseded grid - an entry
    scheme withdrawn, an allocator withdrawn, a top-k level dropped - leaves rows whose
    predictions are still current, so they stayed eligible and could win the selection even
    though no current plan contains them. Restricting each stage to its plan's members makes
    the published field the grid the sweep actually declared, and requiring the plan complete
    keeps a rebuild run mid-sweep from ranking the half of the grid that finished. A stage with
    no recorded plan is admitted whole, which is how the case studies that predate plans keep
    the field they were published with - and that is decided by whether this registry has ever
    recorded a plan for this case study, not by whether this one happens to be missing. Where it
    has, an absent plan is a sweep that has not run against the predictions in force, and
    building the field anyway would hand every reader who rebuilds it live a different
    membership from the one that was frozen. It raises instead.

    **A plan is asked about the grid it describes now, not the grid it described when it ran.**
    Its attestation is named after a generation that carries the identities of the plans
    upstream of it, so a baseline sweep that re-runs and advances a different ten configurations
    leaves the allocation and risk plans built on the previous ten unattested until their own
    sweeps re-run. Without that they stay complete and attested indefinitely, which is the state
    this case study was actually in: its allocation and risk plans were published an hour before
    the baseline sweep that feeds them finished.

    Rows with no Sharpe are dropped before any of this. They are ineligible by
    construction, since the selection ranks on validation backtest Sharpe, and leaving them
    in makes them count towards coverage and then fails the whole frozen set later, when
    ``best_validation_sharpe`` rejects it for holding a member it cannot rank. Members that are
    registered but not complete are settled at the same point, by :func:`_complete_only`, and
    for the same reason: both used to be handled after the coverage tally, so a label whose only
    baseline was unrankable or half-written satisfied coverage and then left the field.
    """
    labels = sweep_labels(study)
    frames: list[pl.DataFrame] = []
    reached: dict[str, set[str]] = {label: set() for label in labels}
    for label in labels:
        for stage in stages:
            rows = resolve_best_backtest_runs(
                case_study,
                label,
                split="validation",
                stage=stage,
                top_n=9999,
                prediction_hashes=prediction_hashes,
            )
            if "sharpe" in rows.columns:
                rows = rows.filter(pl.col("sharpe").is_not_null())
            admitted: set[str] | None = None
            if stage in PLAN_STAGE_KEYS:
                admitted = planned_backtests(
                    study,
                    case_study=case_study,
                    label=label,
                    stage=stage,
                    prediction_hashes=prediction_hashes,
                )
                if admitted is not None:
                    rows = rows.filter(pl.col("backtest_hash").is_in(list(admitted)))
            rows = _complete_only(study, rows, planned=admitted is not None)
            if rows.is_empty():
                continue
            reached[label].add(stage)
            frames.append(rows)

    uncovered = [label for label in labels if coverage_stage not in reached[label]]
    if uncovered:
        raise RuntimeError(
            f"the holdout field cannot be frozen while these declared labels have no rankable "
            f"validation backtests at the {coverage_stage!r} stage: {uncovered}. Every declared "
            "label is backtested equal-weight, so an absent one means the run is unfinished, and "
            "the set is immutable under its name, so no later run could add it."
        )

    if not frames:
        raise RuntimeError(
            "the holdout field cannot be frozen: no declared label has a rankable validation "
            "backtest at any stage."
        )
    return pl.concat(frames, how="diagonal_relaxed").unique("backtest_hash")


def label_of(study: Study, result: Result) -> str:
    # 中文说明
    # 从回测对应的训练运行中读取拟合时使用的标签。
    #
    # 筛选涵盖所有已声明的标签，因此后续阶段必须使用胜出配置的标签。
    # 绝不能直接取 ``labels.primary``；它只有在碰巧与胜出配置的标签相同
    # 时才是正确的。
    #
    # 读取的是 ``result.root`` 下的注册库，而非 ``study.root`` 下的注册库：结果保存了
    # 实际解析该结果时使用的根目录。对于预览研究，它是 ``.preview/<case>``；对于
    # 已发布的基线，它是发布版本的根目录。读取 ``study.root`` 会在主注册库中查找一个
    # 只存在于预览注册库的哈希值，结果对上一行刚刚排过名的回测抛出“此注册库中没有标签”
    # 的错误。对于主工作区中的结果，
    # 两者是同一路径。
    """The label a backtest was fitted against, read from its training run.

    The selection ranges over every declared label, so the label the stages after it must
    use is a property of what won - never ``labels.primary``, which is only the winner's
    label by coincidence.

    The registry read is ``result.root``, not ``study.root``: the result carries the root it
    was actually resolved from, which under a preview study is ``.preview/<case>`` and under
    a released baseline is the release root. Reading ``study.root`` asked the canonical
    registry about a hash that only the preview one holds, and raised "has no label in this
    registry" about a backtest the line above had just ranked. For a canonical workspace
    result the two are the same path.
    """
    registry = result.root / "run_log" / "registry.db"
    with sqlite3.connect(f"file:{registry}?mode=ro", uri=True) as db:
        row = db.execute(
            """
            SELECT t.label
            FROM backtest_runs b
            JOIN prediction_sets p ON p.prediction_hash = b.prediction_hash
            JOIN training_runs t ON t.training_hash = p.training_hash
            WHERE b.backtest_hash = ?
            """,
            (result.hash,),
        ).fetchone()
    if row is None or not row[0]:
        raise RuntimeError(
            f"backtest {result.hash} has no label in this registry, so the stages after the "
            "selection have no label contract to run under"
        )
    return str(row[0])


def open_selection_field(
    study: Study,
    *,
    case_study: str,
    name: str,
    prediction_hashes: Any,
    resolve_best_backtest_runs: Any,
    stages: tuple[str, ...] = FIELD_STAGES,
) -> SelectionField:
    # 中文说明
    # 如果有冻结记录，就返回冻结的候选范围；否则，按同一规则实时重建候选范围。
    #
    # 读取已记录的集合更可靠：集合不可更改，因此不会随上游变化。重建则是实时
    # 应用同一规则，无法察觉数据是否已发生变化。返回的对象会标明实际采用的方式。
    # 现在，两种方式都涵盖所有已声明的标签。过去只有冻结流程如此，
    # 因此读者在全新克隆的副本中可能选出与已发布结果不同的配置。
    """The frozen field where one is recorded, the same field rebuilt live where none is.

    Reading the recorded set is the stronger path: it is immutable, so it cannot follow an
    upstream change. Rebuilding is the same rule applied live and cannot notice that
    something moved. Which one ran is on the returned object, and both now span every
    declared label - previously only the frozen path did, so a reader's clean clone could
    select a different configuration from the published one.
    """
    registry = study.root / "run_log" / "registry.db"
    if _recorded_set_count(registry, name):
        candidates = CandidateSet.one(study, name=name)
        if candidates.member_kind != "backtest":
            raise RuntimeError(
                f"candidate set {candidates.hash} holds {candidates.member_kind} members; "
                "the holdout selection requires backtests"
            )
        selected = candidates.best_validation_sharpe()
        return SelectionField(
            name=name,
            members=tuple(candidates.members),
            selected=selected,
            label=label_of(study, selected),
            source=f"frozen candidate set {candidates.hash} ({len(candidates.members)} members)",
            candidate_set=candidates,
        )

    live = resolve_field_members(
        study,
        case_study=case_study,
        prediction_hashes=prediction_hashes,
        resolve_best_backtest_runs=resolve_best_backtest_runs,
        stages=stages,
    )
    # 候选项如果没有已注册的夏普比率，就无法排名，因而没有资格入选。
    # `completeness()` 检测不到这一点，因为只要指标记录存在，回测就算完整，
    # 无论该记录是否包含夏普比率。Polars 降序排序时将空值排在最前，因此如果不做这项筛选，
    # 夏普比率为空的记录就会排在所有具有实际数值的记录之前并被选中。
    # 现在由 `resolve_field_members` 在覆盖检查前检查完整性，
    # 这样，实时构建与冻结得到的候选集合就完全相同，
    # 不会因为实时流程悄悄剔除成员而出现差异。
    rankable = live.filter(pl.col("sharpe").is_not_null())
    complete: list[Result] = [
        study.results.open(row["backtest_hash"])
        for row in rankable.sort("sharpe", "backtest_hash", descending=[True, False]).iter_rows(
            named=True
        )
    ]
    if not complete:
        raise RuntimeError(
            f"no candidate set {name!r} in this registry and none of the {live.height} "
            "eligible validation backtests carries a Sharpe, so there is no selection to "
            "carry forward"
        )
    selected = complete[0]
    return SelectionField(
        name=name,
        members=tuple(member.hash for member in complete),
        selected=selected,
        label=label_of(study, selected),
        source=(
            f"live ranking of {len(complete)} complete validation backtests "
            f"(no {name!r} in this registry)"
        ),
        candidate_set=None,
    )
