from __future__ import annotations

import json
import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from case_studies.utils.registry.specs import canonical_json, compute_hash
from case_studies.utils.registry.store import _open_registry, _utc_now

from .contracts import ExecutionTier
from .results import Result

if TYPE_CHECKING:
    import polars as pl

    from .workspace import Study


def _connect(case_dir: Path) -> sqlite3.Connection:
    # 中文说明
    # 打开一个案例研究的注册库供读取，超时设置与其他读取方一致。
    #
    # 多个笔记本、回填任务和脚本会同时写入注册库。因此，如果读取操作采用 SQLite 默认的五秒超时，即使是正常的锁竞争，也会触发 ``database is locked`` 错误。正因如此，``_open_registry`` 将驱动端超时设为 120s，服务端超时设为 60s。这里的读取面临同样的竞争，也需要同样的等待时间。这里不能直接调用 ``_open_registry``，因为它会执行定义数据库结构的 DDL，在全新克隆中创建本次读取原本要查询的表。
    """Open one case study's registry for reading, with the timeouts every other reader uses.

    A registry is written by notebooks, backfills and scripts that run at the same time, so a
    read that takes SQLite's five-second default raises ``database is locked`` under nothing
    worse than ordinary contention. ``_open_registry`` sets 120s on the driver and 60s
    server-side for exactly that reason; a read here has the same contention and needs the same
    patience. It cannot call ``_open_registry`` itself, which runs the schema DDL and would
    create the tables a clean clone is being asked about.
    """
    db = sqlite3.connect(str(case_dir / "run_log" / "registry.db"), timeout=120.0)
    db.execute("PRAGMA busy_timeout = 60000")
    return db


def retired_prediction_hashes(connection: sqlite3.Connection) -> set[str]:
    # 中文说明
    # 后续正式总体已停用的预测标识。
    #
    # 使用修正后的输入重新拟合，会产生新的预测标识，并发布接替上一代的新快照，但不会覆盖旧快照。已停用的一代仍保留在 ``training_runs`` 和 ``prediction_sets`` 中，因为哪些结果被取代的记录是可供查证的依据，不是应当清理的杂项。取代关系记录在上一层的 ``official_populations`` 中，因此，直接将 ``training_runs`` 与 ``prediction_metrics`` 连接起来的读取方无法区分已停用的一代与现行的一代，研究中本来只有一条现行记录，它却会读到两行。
    #
    # 单看数值也无法区分这两行。如果重新拟合只改变所声明的输入产物，例如把一个特征族从参与拟合的集合移到不变量集合，标识就会改变，计算过程却不变，因此两行的指标逐位相同。无论用 ``max``、``first`` 还是 ``ORDER BY created_at``，选中的都是任意一行，看起来却像是选对了。
    #
    # **是否停用要按总体名称分别判断**，再由 :func:`_retired` 汇总结果。:func:`superseded_members` 也调用这个函数。一个名称代表一个发布方对一个问题的回答；当发布某个成员的名称不再列出它时，该成员才算停用。同一名称下逐个比较成员，因此，如果重新拟合改变了十个标识中的三个，就只停用这三个。
    #
    # 截至 2026-10-16，这个函数采用的是全局判断：某个发布方已停用，而且没有任何现行快照列出，才算停用。这一判断有误，原因见 :func:`superseded_members` 在 2026-08-25 的记录。同一个标识完全可以列在多个名称下，以无关名称冻结的快照仍会列出原发布方已经取代的一代。2026-10-16，在 tabular_dl 重新拟合后对 ``fx_pairs`` 实测，全局判断返回了 180 个已停用的哈希值，按名称判断则返回 252 个。漏掉的 72 个属于已被取代的那一代 TabM，``13_backtest`` 在九月冻结的案例级快照 ``fx_pairs:validation-predictions`` 仍列有这 72 个标识。这里所有读取方都把那一代当作现行结果参与排名，第 12 章中 fx_pairs 的 TabM 单元格用的就是已停用的那一代。
    #
    # 从未列入任何总体的哈希值不算已停用，因为没有发布方声明将它停用，而且注册库中可能存有研究从未以任何名称发布过的结果。
    #
    # 如果注册库没有 ``official_populations`` 表，就返回空集。全新克隆正是这种情况：Git 会忽略 ``run_log/``，因此克隆中没有已发布的记录。如果表存在，却缺少汇总所需的列，则抛出异常，而不报告“没有成员被停用”。无法读取版本沿革和版本沿革为空是两种不同的结果，只有后一种结果可以放心用于排名。
    """Prediction identities a later official population has retired.

    A refit under a corrected input produces new prediction identities and publishes a
    snapshot that supersedes the previous one, rather than replacing it: the retired
    generation stays in ``training_runs`` and ``prediction_sets`` because the record of
    what was superseded is evidence, not litter. Supersession is recorded one layer up,
    in ``official_populations``, so a reader that joins ``training_runs`` to
    ``prediction_metrics`` directly cannot tell a retired generation from a live one and
    sees two rows where the study has one.

    It cannot tell them apart on the numbers either. A refit that changes only a declared
    input artifact - moving a feature family from the fitted set into the invariants, say -
    changes the identity without changing the computation, so both rows carry bit-identical
    metrics. Any ``max``, ``first`` or ``ORDER BY created_at`` picks arbitrarily and looks
    like it worked.

    **The question is asked per population name**, and reduced by :func:`_retired`, which
    :func:`superseded_members` also calls - a name is one publisher's answer to one
    question, and a member is retired when the name that published it has moved past it.
    Within a name the comparison is member-wise, so a refit that moves three of ten
    identities retires three.

    Asking it globally instead - retired by someone, listed by nobody in force - is the
    form this function carried until 2026-10-16, and it is wrong for the reason
    :func:`superseded_members` records from 2026-08-25: the same identity is legitimately
    listed under several names, and a snapshot frozen under an unrelated name goes on
    listing a generation its own publisher has replaced. Measured on ``fx_pairs`` on
    2026-10-16, after the tabular_dl refit: the global form returned 180 retired hashes
    and the per-name form 252, and the 72 it missed were the superseded TabM generation,
    still listed by the case-wide ``fx_pairs:validation-predictions`` snapshot that
    ``13_backtest`` froze in September. Every reader here ranked that generation as
    current, and the chapter-12 TabM cell for fx_pairs was the retired one.

    A hash in no population at all is not retired: nothing has declared it so, and a
    registry may hold results a study never published under a name.

    Returns an empty set when the registry has no ``official_populations`` table, which is
    what a clean clone has - ``run_log/`` is gitignored, so nothing has been published
    there. A table that exists but lacks a column the reduction needs raises instead of
    reporting nothing retired, because an unreadable lineage and an empty one are
    different answers and only one of them is safe to rank on.
    """
    declared = connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'official_populations'"
    ).fetchone()
    if not declared:
        return set()

    rows: list[tuple[str, str, str | None]] = []
    members: dict[str, set[str]] = {}
    for population_hash, name, supersedes, member_kind, snapshot_json in connection.execute(
        "SELECT population_hash, name, supersedes_hash, member_kind, snapshot_json "
        "FROM official_populations"
    ):
        if member_kind != "prediction":
            continue
        rows.append((population_hash, name, supersedes))
        members[population_hash] = set(json.loads(snapshot_json)["members"])
    return set(_retired(rows, members))


SUPERSEDES_LIVE = "live"
"""A declaration that names the lineage's live generation rather than a hash.

A ``SUPERSEDES_*`` hash is a committed constant that has to equal a value the registry moves on
every publish, and the two sides cannot both be kept. Measured over the committed corpus on
2026-09-11: of 48 declared literals, 6 named the generation ``create`` would accept, 19 named the
one it had already replaced, 8 named a generation no lineage holds, and 5 named a hash that
cannot be placed at all. So the hash pins which generation was replaced in 6 cases out of 48,
and in the other 19 it is a value ``create`` refuses - at the freeze, after the fit.

``"live"`` states the thing the declaration is actually for: *this run intends to extend the
lineage published under this name*. That is a property of the run, so it does not go stale, and
it is the only part of the declaration ``create`` cannot work out for itself - the resolvers are
already called with ``name=``, and the predecessor's hash is a lookup under that name. The
record of which generation was replaced is written by ``create`` into
``official_populations.supersedes_hash`` and ``candidate_set_names.supersedes_hash``, which is
where a reader looks for a lineage anyway; it was never recoverable from the source.

It does not weaken any refusal. A lineage this run does not name is still refused when its
membership moves, which is the guard's whole job, and on a clean clone ``"live"`` resolves to
nothing at all because there is no generation under the name - so a reader still publishes
generation one. What it removes is the case where the author named the lineage, meant to extend
it, and was refused for quoting a hash that had moved underneath them.

A hash remains valid and is still the stronger statement where an author genuinely knows which
generation they are replacing. ``scripts/check_supersedes_literals.py`` reports one that has
drifted and names ``"live"`` as the repair.
"""


def research_name(case_study_id: str, suffix: str, *, scope: str = "") -> str:
    # 中文说明
    # 为一个发布产物命名；运行范围缩小时，整条链上的名称一并隔离。
    #
    # 缩小目录范围的运行不得使用正式名称发布，因为同一名称下发布的总体不可变，部分快照会被当成完整的正式快照冻结下来。只隔离某个阶段*写入*的内容还不够。如果后续阶段按正式名称查找上游总体，它就会读入完整总体，基于完整总体计算，再以分配给它的隔离名称冻结结果。这样一来，名称表示范围已缩小，内容却仍是完整的，比单独弄错名称或内容更糟。如果工作区里没有正式总体，同一次运行反而会抛出异常，因此恰恰在总体已经存在的地方，这个缺陷才察觉不到。
    #
    # 写入阶段和读取阶段都用相同的作用域调用此函数，因此只需设置一个参数，就能隔离链中的所有名称。未指定作用域时，结果与正式名称逐字节相同，因此可以为缩小范围的运行单独配置作用域，无须变动任何已发布的总体。
    #
    # 一个作用域标识整条链的一次运行，而非链中的某个笔记本。如果每个阶段各用一个作用域，各阶段除了与正式名称隔离，也会彼此隔离。这样，第二个阶段查找上游总体时，使用的名称在第一个阶段根本没有写入。一次缩小范围的运行中，所有笔记本都使用同一作用域。
    """Name one published artifact, isolated as a whole chain when a run is narrowed.

    A run that narrows the catalog must not publish under the canonical name, because a
    population is immutable per name and a partial snapshot would be frozen as the real
    one. Isolating only what a stage *writes* is not enough. A later stage that resolves
    its upstream by the canonical name reads the full population, computes over it, and
    freezes that under the isolated name it was given - so the name says narrowed and the
    contents are not, which is worse than either being wrong on its own. In a workspace
    that does not hold the canonical populations the same run raises instead, so the
    defect is invisible exactly where the populations already exist.

    Both the writing stage and the reading stage call this with the same scope, so one
    knob isolates every name in the chain. With no scope the result is byte-identical to
    the canonical name, which is what lets a narrowed run be configured without moving
    any published population.

    A scope names one run of the chain, not one notebook in it. Giving each stage its own
    scope isolates each stage from every other stage as well as from the canonical names,
    so the second stage looks for an upstream population under a name the first stage
    never wrote. Every notebook in one narrowed run takes the same scope.
    """
    return f"{scope}:{suffix}" if scope else f"{case_study_id}:{suffix}"


def _preview_is_active(study: Study) -> bool:
    # 中文说明
    # 根据研究本身判断它是否处于预览模式，而非仅凭环境判断。
    #
    # 执行层级取决于研究以何种方式打开，由 `Study` 保存。此前的所有版本都改为读取 `ML4T_OUTPUT_DIR`，而 `Study.activate` 设置这个环境变量后从不清除。它回答的是“这个进程中是否有任何预览处于活动状态”，而非“这项研究是否处于预览模式”。只要一个进程持有两项研究，这两个问题的答案就可能不同，而且两种方向的误判都发生过。
    #
    # 读取环境变量时如果不限定作用域，只要此前打开过预览，随后运行的正式研究就拿不到已声明的哈希值，仅仅因为它排在后面运行。笔记本随后会重新拟合所有内容，却在注册时因未指明前代而失败；声明原本正是为了避免这笔开销。把读取范围限定在研究自己的输出根目录解决了这个问题，却引出了相反的问题：如果一项正式研究共用该输出根目录且稍后激活，它就会清除 `.preview` 标记，导致预览研究被识别为正式研究，其运行也因此遭到拒绝。
    #
    # 这两种读取方式都无法处理第三种情况。如果案例研究生成的目录不是符号链接，`open_study` 就会通过 `Study.open` 返回一项隔离的研究；每次 CI 检出和每个全新克隆都是如此。此前 `Study.open` 一律按正式层级激活研究，因此隔离的预览研究也被标记为正式研究，在 CI 实际测试的那一条路径上，`_refuse_preview_activation` 从未执行。无论怎样限定环境变量的读取范围，都无法处理这种情况，因为要读取的标记从未写入。
    #
    # 单看字段也不够，因为每次调用 `activate` 都可以指定层级。每个模型适配器打开一项研究，然后激活本次运行所要求的层级，因此，以正式层级打开的研究此刻也可能正在以预览模式写入。字段说明研究是按什么层级打开的，当前活动的输出根目录则说明它正按什么层级写入。只要有一项指向预览，就判为预览；比较根目录时使用本研究自己的预览目录，以免另一项研究的激活状态干扰判断。
    """Whether this study is a preview, asked of the study rather than of the environment.

    The tier is a property of how the study was opened, and `Study` holds it. Every earlier
    version of this read `ML4T_OUTPUT_DIR` instead, which `Study.activate` stamps and never
    clears, and that answers a different question: "is a preview active anywhere in this
    process", not "is this study a preview". The two diverge whenever one process holds two
    studies, and they diverged in both directions.

    Reading the environment unscoped withheld the declared hash from a canonical study that
    merely ran second, after any preview had been opened. The notebook then refits everything
    and dies at registration for naming no predecessor - the expense the declaration exists to
    prevent. Scoping the read to the study's own output root fixed that and opened the reverse:
    a canonical study sharing that output root and activating later cleared the `.preview`
    stamp, so the preview read as canonical and had its run refused.

    Neither reading could reach the third case at all. `open_study` returns an isolated study
    through `Study.open` when the case study's generated directories are not symlinks, which is
    every CI checkout and every clean clone, and `Study.open` activated as canonical - so an
    isolated preview was stamped canonical and `_refuse_preview_activation` never ran on the
    one path CI exercises. No amount of scoping an environment read reaches that, because the
    marker it would scope was never written.

    The field is not the whole answer, because `activate` takes a tier per call: every model
    adapter opens one study and activates whichever tier the run asked for, so a study opened
    canonical can be writing as a preview right now. The field answers what the study was
    opened for; the active output root answers what it is writing as. It is a preview if
    either says so, and the root is compared against this study's own preview directory so a
    second study's activation cannot answer for this one.
    """
    if study.execution_tier is ExecutionTier.PREVIEW:
        return True
    active = os.environ.get("ML4T_OUTPUT_DIR")
    if not active or study.output_root is None:
        return False
    return Path(active).resolve() == (Path(study.output_root) / ".preview").resolve()


def _refuse_preview_activation(study: Study) -> None:
    # 中文说明
    # 无论当前激活哪个层级，总体都会写入正式注册库。
    #
    # 这种行为本身是正确的，因为总体按定义就是正式的。但这意味着，预览运行一旦执行到这里，就会写入共享注册库，而非自己的工作区。下面的成员检查发现不了这个问题：总体快照是在拟合成员*之前*创建的，因此每次查找都找不到结果，每个成员都会通过检查。2026-08-16，一次预览笔记本测试就这样在 etfs 正式注册库中留下了一个含 28 个成员的总体。下一次正式运行遭到拒绝，因为同名总体已经存在，成员却不同。
    #
    # 调用方也会执行这项检查。这里再检查一次，即使调用方忘记检查也能拦住。
    """A population is written to the canonical registry whatever tier is active.

    That is correct - a population is canonical by definition - but it means a preview run that
    reaches this code writes into the shared registry rather than its own workspace. The member
    check below cannot catch it: a population is snapshotted *before* its members are fitted, so
    every lookup misses and every member passes. On 2026-08-16 a preview notebook test left a
    28-member population in the canonical etfs registry that way, and the next canonical run was
    refused because a population of that name already existed with different members.

    Callers guard this too. This is the guard that does not depend on remembering.
    """
    if _preview_is_active(study):
        raise ValueError(
            "a preview run cannot create an official population: it would be written to the "
            "canonical registry"
        )


@dataclass(frozen=True)
class OfficialPopulation:
    study: Study
    hash: str
    name: str
    member_kind: str
    members: tuple[str, ...]
    supersedes: str | None

    @classmethod
    def create(
        cls,
        study: Study,
        *,
        name: str,
        member_kind: str,
        members: list[str] | tuple[str, ...],
        supersedes: str | None = None,
    ) -> OfficialPopulation:
        study.require_writable()
        _refuse_preview_activation(study)
        if member_kind not in {"training", "prediction", "backtest"}:
            raise ValueError("official population member_kind is not supported")
        normalized = tuple(dict.fromkeys(str(member) for member in members))
        if not normalized or len(normalized) != len(members):
            raise ValueError("official population members must be non-empty and unique")
        for member_hash in normalized:
            try:
                result = Result.open(study, member_hash, include_preview=True)
            except KeyError:
                continue
            if result.kind != member_kind:
                raise ValueError(
                    f"official population member {member_hash} has kind {result.kind}, "
                    f"not {member_kind}"
                )
            if result.execution_tier == "preview":
                raise ValueError(
                    f"preview result {member_hash} cannot enter an official population"
                )
            if (
                member_kind == "backtest"
                and (result.spec().get("decision_artifact") or {}).get("canonical") is False
            ):
                raise ValueError(
                    f"exploratory decision backtest {member_hash} cannot enter an official population"
                )
        snapshot = {
            "schema_version": 1,
            "name": name,
            "member_kind": member_kind,
            "members": list(normalized),
            "supersedes": supersedes,
        }
        population_hash = compute_hash(canonical_json(snapshot))
        db = _open_registry(study.root)
        try:
            latest = db.execute(
                "SELECT population_hash, snapshot_json FROM official_populations WHERE name = ? "
                "ORDER BY created_at DESC LIMIT 1",
                (name,),
            ).fetchone()
            if latest is not None:
                if latest[0] == population_hash:
                    return cls.open(study, population_hash)
                # 总体是以某个名称发布的标识列表。`supersedes` 记录该列表的版本沿革，与列表一起存储，但单独占一列。由于参与哈希计算的快照中也包含这个字段，第二代快照的哈希值取决于它取代了哪一代。因此，原样重跑生成它的笔记本时，同样的成员会算出不同的哈希值，看起来像是总体发生了变化。每个发布第二代快照的笔记本都声明 `SUPERSEDES_POPULATION = ""`，并在文字说明中称这是第一代；这就是读者看到的故障表现。按成员匹配后，只要重现了已发布的列表，无论调用方声称取代的是哪一代，都无须执行写入。只有列表确实不同时，才需要下面的检查。
                published = json.loads(latest[1])
                same_list = published.get("members") == list(normalized)
                if same_list and published.get("member_kind") == member_kind:
                    return cls.open(study, latest[0])
                if supersedes != latest[0]:
                    raise ValueError(
                        f"a changed population named {name!r} must explicitly supersedes "
                        f"{latest[0]}"
                    )
            elif supersedes is not None:
                raise ValueError("first population version cannot supersede another snapshot")
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                "INSERT INTO official_populations "
                "(population_hash, name, member_kind, snapshot_json, supersedes_hash, created_at) "
                "VALUES (?,?,?,?,?,?)",
                (
                    population_hash,
                    name,
                    member_kind,
                    canonical_json(snapshot),
                    supersedes,
                    _utc_now(),
                ),
            )
            db.executemany(
                "INSERT INTO official_population_members "
                "(population_hash, member_hash, ordinal) VALUES (?,?,?)",
                [
                    (population_hash, member_hash, ordinal)
                    for ordinal, member_hash in enumerate(normalized)
                ],
            )
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()
        return cls(study, population_hash, name, member_kind, normalized, supersedes)

    @classmethod
    def one(cls, study: Study, *, name: str) -> OfficialPopulation:
        # 中文说明
        # 按名称查找当前有效的不可变总体，无须传递哈希值。
        #
        # 同一名称下，每一代都会留存一份快照。修正估计器参数后，按相同配置重新拟合会产生不同的预测标识，因此第二次运行的结果接替第一次的结果，但不会覆盖它。此前每份快照仍可通过哈希值读取，这正是记录版本沿革的价值。不过，按名称查询的调用方要找的是现行的一代，也就是链中唯一尚未被其他快照取代的快照。如果同一名称下有两份这样的快照，就说明链已分叉，选哪一份都没有充分依据。
        """Resolve the current immutable population by name, without a hash handoff.

        A name accumulates a snapshot per generation: refitting the same configurations under a
        corrected estimator parameter produces different prediction identities, so the second run
        supersedes the first rather than replacing it. Every earlier snapshot stays readable by
        hash, which is what makes the lineage worth writing down, but a caller asking by name
        wants the generation in force. That is the one snapshot in the chain that nothing
        supersedes; two of those under a single name means the chain forked and no answer is
        defensible.
        """
        with _connect(study.root) as db:
            rows = db.execute(
                "SELECT population_hash, supersedes_hash FROM official_populations "
                "WHERE name = ? ORDER BY population_hash",
                (name,),
            ).fetchall()
        superseded = {row[1] for row in rows if row[1] is not None}
        current = [row[0] for row in rows if row[0] not in superseded]
        if len(current) != 1:
            raise ValueError(
                f"official population name {name!r} resolved to {len(current)} current "
                f"identities among {len(rows)} snapshots"
            )
        return cls.open(study, current[0])

    @classmethod
    def open(cls, study: Study, population_hash: str) -> OfficialPopulation:
        with _connect(study.root) as db:
            row = db.execute(
                "SELECT name, member_kind, snapshot_json, supersedes_hash "
                "FROM official_populations WHERE population_hash = ?",
                (population_hash,),
            ).fetchone()
        if row is None:
            raise KeyError(f"unknown official population {population_hash!r}")
        snapshot = json.loads(row[2])
        return cls(
            study,
            population_hash,
            row[0],
            row[1],
            tuple(snapshot["members"]),
            row[3],
        )

    def require_complete(self) -> tuple[str, ...]:
        # 中文说明
        # 检查每个成员是否已注册、类型是否与声明一致、结果是否完整。如有检查失败，抛出异常并列出失败项。
        #
        # 通过 ``study.results`` 打开成员，而不直接调用 ``Result.open``。两者最终调用的是同一个方法，因为 ``ResultStore.open`` 会将调用转发给它。使用统一入口后，如果调用方替换了结果存储，就像字段构建测试所做的那样，在这里也会得到与其他地方一致的结果。
        """Every member registered, of the declared kind, and whole. Raises naming the failures.

        Members are opened through ``study.results`` rather than ``Result.open`` directly. The
        two are the same call - ``ResultStore.open`` forwards to it - and having one way in
        means a caller that substitutes the store, as the field construction's tests do, gets
        the same answer here that it gets everywhere else.
        """
        failures = []
        for member_hash in self.members:
            try:
                result = self.study.results.open(member_hash)
            except KeyError:
                failures.append(f"{member_hash}:missing")
                continue
            if result.kind != self.member_kind:
                failures.append(f"{member_hash}:kind={result.kind}")
            elif not result.complete:
                failures.append(f"{member_hash}:partial")
        if failures:
            raise ValueError(
                f"official population {self.hash} is incomplete: {', '.join(failures)}"
            )
        return self.members


def population_supersedes(study: Study, *, name: str, declared: str | None) -> str | None:
    # 中文说明
    # 判断是否可以将声明的总体哈希值传给 :meth:`OfficialPopulation.create`。
    #
    # 如果笔记本在发布总体后又更改了某个训练标识，就必须指明要取代的快照，否则 ``create`` 会拒绝写入。指定的哈希值写在已提交的源码中，因此同一条声明必须适用于笔记本自身无法区分的三种情况。无条件传入该值，在其中两种情况下都会出错。
    #
    # - **全新克隆。** Git 会忽略 ``run_log/``，因此读者一开始拿到的是空注册库，甚至常常连 ``official_populations`` 表都没有。这时抛出的是 ``OperationalError`` 而非 ``ValueError``。如果首个版本声称要取代某个快照，``create`` 就会拒绝它，因此必须省略声明的哈希值，让读者此次运行发布第一代。对作者以外的人来说，这是常见情况。
    # - **原样重跑。** 现行的一代就是这条声明生成的那一代，即 ``current.supersedes == declared``。传入该哈希值会重新算出相同的快照，因此笔记本能找到自己已经发布的总体，无须再写入一个新总体。
    # - **重新拟合。** 声明指定的是当前链端的快照本身，即 ``current.hash == declared``。传入该哈希值，就会发布接替当前链端的下一代。
    #
    # 在这三种情况下，声明 :data:`SUPERSEDES_LIVE` 都会按当前链端解析，因此这种写法不会过期。另两个匹配分支引用的都是一个会随注册库更新而变化的值。全新克隆的处理不受影响：前面的查找失败，不传入任何哈希值，因此读者仍会发布第一代。
    #
    # 其他值一律不传。随后 ``create`` 会拒绝写入，并指出所需的哈希值，比让本函数猜测更准确。两个匹配条件缺一不可：如果只检查第一个条件，作者持有第一代并声明它以发布第二代时，哈希值就不会传入。如果只检查是否已有某一代，则会错误处理全新克隆中的第二次运行，因为第 1 次运行写入的那一代自身的 ``supersedes`` 为 ``None``，此时再传入哈希值，就会写入本来无意发布的新一代。
    #
    # 缩小范围的运行也会执行到这里，无须特殊处理。调用方自行选择的 ``POPULATION_NAME`` 名下没有前代，因此查找失败，也就不传入哈希值。预览运行同理，其隔离注册库中也没有以此名称发布的任何一代。
    """Decide whether a declared population hash may be offered to :meth:`OfficialPopulation.create`.

    A notebook that has published a population and then moved a training identity has to name the
    snapshot it replaces, or ``create`` refuses the write. The hash it names is committed source,
    so the same declaration has to be right in three situations the notebook cannot tell apart on
    its own, and offering it unconditionally is wrong in two of them.

    - **A clean clone.** ``run_log/`` is gitignored, so a reader starts with an empty registry -
      often with no ``official_populations`` table at all, which raises ``OperationalError``
      rather than ``ValueError``. ``create`` refuses a first version that claims to supersede
      something, so the declared hash must be withheld and the reader's run publishes generation
      one. This is the ordinary case for anyone who is not the author.
    - **The re-run.** The generation in force is the one this declaration produced, which is
      ``current.supersedes == declared``. Offering the hash recomputes the same snapshot, so the
      notebook resolves to the population it published instead of writing a new one.
    - **The refit.** The declaration names the tip itself, ``current.hash == declared``, and
      offering it publishes the next generation over that tip.

    A declaration of :data:`SUPERSEDES_LIVE` resolves to the tip in every one of those three, and
    is the form that does not decay: the other two arms are a quotation of a value the registry
    moves. The clean-clone case is unchanged by it - the lookup above fails and nothing is
    offered - so the reader still publishes generation one.

    Anything else is withheld, and ``create`` then refuses and names the hash it requires - a
    better answer than this function guessing. Note that the two matching conditions are both
    needed: testing only the first withholds the hash from an author holding generation one who
    declares it in order to publish generation two, and testing only whether any generation exists
    gets the second run on a clean clone wrong, because run 1 writes a generation whose own
    ``supersedes`` is ``None`` and offering the hash again there writes a generation nobody asked
    for.

    A narrowed run passes here too and needs no special case: a caller-chosen ``POPULATION_NAME``
    has no prior generation, so the lookup fails and the hash is withheld. So does a preview,
    whose isolated registry holds no generation under this name either.
    """
    if not declared:
        return None
    if _preview_is_active(study):
        # 在查询注册库之前就作出判断，因为在维护者的工作树中，预览读取的是正式注册库。如果先查库，就会查到确实存在的一代，本函数随即传入其哈希值，`run_model_population` 则会在首次拟合之前直接拒绝运行，提示“预览总体不能取代快照”。预览从不创建正式总体，因此也就没有它要取代的快照；这一判断与磁盘上的内容无关。
        return None
    try:
        current = OfficialPopulation.one(study, name=name)
    except (ValueError, KeyError):
        # 此名称下没有任何一代：查询未返回现行快照时，`one` 会抛出 `ValueError`；表中没有指定哈希值时，`open` 会抛出 `KeyError`。
        return None
    except sqlite3.OperationalError as error:
        if "no such table" not in str(error):
            # 锁等待超时、I/O 错误和只迁移了一半的数据库结构，都不能证明从未发布过任何内容。忽略这些错误会导致哈希值未被传入，笔记本随即付出完整重新拟合的代价，最后 `create` 又会因未指明前代而拒绝写入。这里采用与 `_lineage` 相同的规则。
            raise
        return None
    if declared == SUPERSEDES_LIVE:
        # 版本链已有明确的名称，因此可以按名称查找前代，无须直接引用其哈希值。参见 `SUPERSEDES_LIVE`：只有这个分支的判断不会因注册库发布新版本而失效。前面已对全新克隆和预览运行作了处理，不会为它们传入哈希值；其余情况才会执行到这里。
        return current.hash
    return declared if declared in (current.supersedes, current.hash) else None


def supersedes_for_run(
    study: Study,
    *,
    population_name: str,
    declared: str | None,
    execution_tier: str,
) -> str | None:
    # 中文说明
    # 确定模型执行时应传入的 ``supersedes`` 哈希值。
    #
    # 笔记本在参数单元格中用字面量声明已发布的总体取代了哪一代。可以直接填写前代的哈希值，也可以用 :data:`SUPERSEDES_LIVE` 指定版本链上现行的一代，无须直接引用其哈希值。这样，原样运行已提交的 ``.py`` 文件，就会重新算出已有记录的总体。该字面量能否传入，由 :func:`population_supersedes` 判断。本函数是模型执行时调用该判断的入口，补充了判断时原本无法获知的唯一信息，即计划在哪个层级执行本次运行。
    #
    # 预览运行会随工作区一同丢弃，没有需要延续的版本链；如果预览运行携带哈希值，``run_model_population`` 就会拒绝它。在这里作出判断，笔记本就无须检查层级，因为阶段规范禁止笔记本根据 ``EXECUTION_TIER`` 选择执行分支。同时也省去了一次注定查不到结果的注册库读取。
    """Resolve the ``supersedes`` hash a model-execution run should pass.

    Notebooks declare what their published population replaced as a literal in the parameter
    cell - either the predecessor's hash, or :data:`SUPERSEDES_LIVE` to name the lineage's live
    generation without quoting it - so that running the committed ``.py`` as it stands recomputes
    the population on record. Whether that literal may be offered is
    :func:`population_supersedes`' decision, and this
    function is the model-execution entry point to it: it adds the one thing that decision cannot
    see, which is the tier the run was planned in.

    A preview run is discarded with its workspace, has no lineage to extend, and
    ``run_model_population`` refuses one that carries a hash. Answering that here keeps the tier
    check out of the notebooks - the stage spec forbids a notebook branching on
    ``EXECUTION_TIER`` - and avoids a registry read that could only return nothing.
    """
    if execution_tier != "canonical":
        return None
    return population_supersedes(study, name=population_name, declared=declared)


def _lineage(
    case_dir: Path, member_kind: str
) -> tuple[list[tuple[str, str, str | None]], dict[str, set[str]]]:
    # 中文说明
    # 一个注册库中总体的版本沿革，包括各代快照以及每一代列出的成员。
    #
    # 打开注册库时采用与 ``_open_registry`` 相同的超时设置，因为多个写入方并发访问注册库是常态。否则，哪怕只是短暂的锁占用也会立即引发异常，而调用方会把这里的任何失败都解读为“没有成员被停用”。整个模块要防止的正是这种不声不响的误判。如果直接通过 ``_open_registry`` 打开，就会顺带创建数据库及其表结构；发布根目录原本就可能不存在，对它执行读取时不应产生这种副作用。
    #
    # 缺少文件或表表示从未写入过任何一代，此时返回空结果。这是读者刚克隆仓库时的正常状态。其他所有 ``OperationalError`` 都会向上传播，因为锁等待超时、I/O 错误或未完成的数据库结构迁移，都不能证明没有成员被停用。
    """One registry's population lineage: its generations, and what each one lists.

    Opened with the timeouts ``_open_registry`` applies, because concurrent writers are the
    expected case for a registry and a momentary lock would otherwise raise instantly - and the
    caller turns any failure here into "nothing is retired", which is the silent wrong answer
    this whole module exists to prevent. Opening through ``_open_registry`` itself would create
    the database and its schema as a side effect, which is wrong for a read against a release
    root that may legitimately not exist.

    A missing file or a missing table means no generation was ever written and is answered with
    nothing, which is the ordinary state of a reader's clean clone. Every other
    ``OperationalError`` propagates: a lock timeout, an I/O error and a half-migrated schema are
    not evidence that nothing has been retired.
    """
    db_path = case_dir / "run_log" / "registry.db"
    if not db_path.exists():
        return [], {}
    db = _connect(case_dir)
    try:
        try:
            rows = db.execute(
                "SELECT population_hash, name, supersedes_hash FROM official_populations "
                "WHERE member_kind = ?",
                (member_kind,),
            ).fetchall()
        except sqlite3.OperationalError as error:
            if "no such table" not in str(error):
                raise
            return [], {}
        members: dict[str, set[str]] = {}
        for population_hash, member_hash in db.execute(
            "SELECT population_hash, member_hash FROM official_population_members"
        ):
            members.setdefault(population_hash, set()).add(member_hash)
    finally:
        db.close()
    return rows, members


@dataclass(frozen=True)
class RetirementSplit:
    # 中文说明
    # 将候选索引分为两部分，分别列出发布方仍在发布的条目和已停用的条目。
    #
    # 两部分都保留原索引的全部列，因此可以报告已停用条目的明细，包括所属模型族、配置，以及如果参加扫描会采用的 IC 值，而不只是给出一个无从核查的数量。
    """A candidate index divided into what its publishers still stand behind and what they do not.

    Both sides carry every column of the index they came from, so the retired side is
    reportable - which family, which configuration, what IC it would have swept on - rather
    than a count with no way to check it.
    """

    live: pl.DataFrame
    retired: pl.DataFrame


def split_retired_members(
    study: Study,
    index: pl.DataFrame,
    *,
    member_kind: str = "prediction",
    column: str = "prediction_hash",
) -> RetirementSplit:
    # 中文说明
    # 根据各标识是否已被其发布方停用，划分候选索引。
    #
    # 扫描从注册库目录中选取候选项，而目录不记录版本沿革。重新拟合后，上一代仍然完整，在未改变的数据库结构版本下仍标为当前，与取代它的新一代无从区分。在两代结果中一起筛选并不会报错。参与排名的行数会翻倍，如果某个已停用标识排在现行标识之前，它就会占据后者的名额，并进入后续每个阶段。
    #
    # 判断依据是 ``superseded_members``，它作用于索引，而不并入构建索引的查询。在这里判断，笔记本才能分别打印这两部分。如果在加载器内过滤，行会被提前丢弃，来不及说明删掉了哪些行以及为什么删。这里要防止的正是索引在两次运行之间悄然缩小。
    #
    # 同一总体名称下按成员逐个判断是否停用，因此，如果重新拟合改变了十个标识中的三个，就停用这三个，其余七个仍然有效。如果整个版本链中都没有取代关系，例如刚克隆仓库，或研究恰好只发布了一代，那么就没有成员被停用，索引会完整保留。
    """Divide a candidate index on whether each identity's publisher has moved past it.

    A sweep builds its candidates from the registry catalog, and the catalog does not carry
    lineage: a refit leaves the previous generation complete, current under an unmoved schema
    version, and indistinguishable from the generation that replaced it. Selecting over both
    does not fail. It ranks twice as many rows, and a retired identity that outranks a live
    one takes its slot and is carried into every stage downstream.

    The predicate is ``superseded_members``, applied to the index rather than folded into the
    query that built it. Keeping it here is what lets the notebook print the two halves: a
    filter inside the loader would drop the rows before anything could say which ones or why,
    and an index that silently shrinks between runs is the failure this exists to prevent.

    Retirement is member-wise within a population name, so a refit that moved three of ten
    identities retires three and leaves seven live. With no supersession edge anywhere -
    a clean clone, or a study that has published exactly one generation - nothing is retired
    and the index passes through whole.
    """
    import polars as pl

    if column not in index.columns:
        carried = (
            "no columns at all, so it is an empty result rather than a mis-shaped one"
            if not index.columns
            else f"{sorted(index.columns)}"
        )
        raise ValueError(
            f"candidate index has no {column!r} column, so retirement cannot be decided on it; "
            f"it carries {carried}"
        )
    retired = superseded_members(study, member_kind=member_kind)
    if not retired:
        return RetirementSplit(live=index, retired=index.clear())
    is_retired = pl.col(column).is_in(list(retired))
    return RetirementSplit(live=index.filter(~is_retired), retired=index.filter(is_retired))


def _membership_root(study: Study) -> Path:
    # 中文说明
    # 查找相应的注册库，以其中的总体判断本研究正在读取的行是否属于已发布总体。
    #
    # 无论以哪个层级打开研究，``study.root`` 都指向已发布的案例目录。``activate`` 将此后的所有路径查找重定向到 ``.preview/<case>``，并有意让 ``root`` 保持原位。因此，预览时如果从这里查询成员资格，实际问的是正式注册库：本次运行刚刚拟合出的预测是否已发布？答案总是否定的。2026-09-05 对 etfs 冒烟测试流程实测，预览工作区有 247 个预测集，却没有一个与发布版的已发布集合匹配。从 ``13_model_analysis`` 开始，每个阶段都拒绝执行，提示“没有已发布的结果可供扫描”或“没有现行预测集”。六个笔记本的问题都出于同一个原因。
    #
    # 在预览根目录查询则返回 ``None``，因为预览没有声明任何总体，也不能声明。总体按定义就是正式的，:func:`_refuse_preview_activation` 因而会阻止缩小范围的运行发布总体。文档约定 ``None`` 表示“无法在这里查询成员资格”，因此调用方改用按停用情况排除的划分方式，索引得以完整保留。测试夹具注册库也会得到相同结果。对于既未被发布、也未被停用的行，只有这个答案符合实情。
    #
    # 正式层级不受影响：``storage_root(CANONICAL)`` 就是 ``study.root``。
    """The registry whose populations answer for the rows this study is reading.

    ``study.root`` is the released case directory whatever tier the study was opened for -
    ``activate`` redirects every later path lookup into ``.preview/<case>`` and deliberately
    leaves ``root`` where it is. Asking membership of it under a preview therefore asks the
    CANONICAL registry whether the predictions this run has just fitted are published, and they
    never are: measured on the etfs smoke chain 2026-09-05, a preview workspace holding 247
    prediction sets scored zero against the release's published set, and every stage from
    ``13_model_analysis`` on refused with "nothing published to sweep" or "no live prediction
    sets". Six notebooks, one cause.

    A preview root answers ``None`` instead, because it declares no populations and cannot:
    :func:`_refuse_preview_activation` stops a reduced run from publishing one, on the grounds
    that a population is canonical by definition. ``None`` is the documented "membership cannot
    be asked here" case, so the caller falls back to the exclusion split and the index passes
    through - the same answer a fixture registry gets, and the only honest one for rows nothing
    has published or retired.

    Canonical is untouched: ``storage_root(CANONICAL)`` is ``study.root``.
    """
    if _preview_is_active(study) and not study.read_only:
        return study.storage_root(ExecutionTier.PREVIEW)
    return study.root


def split_unpublished_members(
    study: Study,
    index: pl.DataFrame,
    *,
    member_kind: str = "prediction",
    column: str = "prediction_hash",
) -> RetirementSplit:
    # 中文说明
    # 根据案例研究是否发布了各个标识，划分候选索引。
    #
    # :func:`split_retired_members` 采用排除法，判断标识是否已被其发布方停用。这是两种判断中较宽松的一种。“未停用”比“已发布”多出一类标识，即从未列入任何总体的标识，例如实验性拟合的结果、一次性运行的结果，或笔记本声明总体之前写入的记录。由于没有发布方将它们停用，按排除法筛选就会保留它们。对筛选结果扫描排名时，其中某项便可能被带入后续每个阶段，仿佛它也是案例研究发布的结果。2026-08-30 对 etfs 注册库实测，682 个验证预测集中，134 个已被取代，498 个已发布，剩余 50 个按排除法算作现行，却从未列入任何总体。
    #
    # 因此，先通过 :func:`published_members_at` 查询成员资格，只有无法查询时才采用排除法。如果注册库没有声明任何总体，例如测试夹具，或引入这一机制之前编写的研究，``published_members_at`` 就会返回 ``None``。此时根本无法判断成员资格；如果把范围缩小为空集，就会拒绝所有候选项，因此改用排除法划分，索引和以前一样完整保留。
    #
    # 两种路径均返回 :class:`RetirementSplit`，因此调用方仍可打印两部分结果。按成员资格划分时，``retired`` 部分包含所有未发布条目，范围比已停用条目更大，也涵盖从未列入任何总体的行。这部分的名称取自调用方对它的处理方式，即将其排除并报告。
    """Divide a candidate index on whether its case study publishes each identity.

    :func:`split_retired_members` asks the exclusion question - has this identity's publisher
    moved past it - and that is the weaker of the two. "Not retired" and "published" differ by
    the identities no population ever listed: an experimental fit, a one-off, a row written
    before its notebook declared a population. Nobody retired them, so an exclusion set admits
    them, and a sweep ranking over that set can carry one into every stage downstream as though
    it were what the case study publishes. Measured on the etfs registry 2026-08-30: of 682
    validation prediction sets, 134 are superseded and 498 are published, leaving 50 that are
    live by exclusion and listed by no population at all.

    So membership is asked first, through :func:`published_members_at`, and the exclusion
    question is the fallback rather than the answer. ``published_members_at`` returns ``None``
    where the registry declares no populations - a fixture, or a study written before the
    mechanism - and there membership cannot be asked at all; narrowing to nothing would refuse
    every candidate, so the exclusion split stands in and the index passes through as before.

    The return shape is :class:`RetirementSplit` either way, so a caller goes on printing both
    halves. On the membership path the ``retired`` side is everything not published, which is
    the superset that includes the never-listed rows - named for what the caller does with it,
    which is to exclude and report it.
    """
    import polars as pl

    if column not in index.columns:
        carried = (
            "no columns at all, so it is an empty result rather than a mis-shaped one"
            if not index.columns
            else f"{sorted(index.columns)}"
        )
        raise ValueError(
            f"candidate index has no {column!r} column, so membership cannot be decided on it; "
            f"it carries {carried}"
        )
    published = published_members_at(_membership_root(study), member_kind=member_kind)
    if published is None:
        return split_retired_members(study, index, member_kind=member_kind, column=column)
    is_published = pl.col(column).is_in(list(published))
    return RetirementSplit(live=index.filter(is_published), retired=index.filter(~is_published))


def superseded_members(study: Study, *, member_kind: str = "prediction") -> frozenset[str]:
    # 中文说明
    # 已被各自的发布者淘汰的标识。
    #
    # 下游阶段向注册表查询应当使用哪些结果。看似显然的答案是：选取所有状态为 ``complete``
    # 且 ``identity_status`` 为 ``"current"`` 的行。但这并没有回答问题。
    # ``identity_status`` 由 ``identity_version`` 推导而来
    # （见 ``catalog.py``），后者是写入该行时所用的模式版本号。它只说明
    # 注册表仍能识别这一行。至于该行是否就是其生成者当前发布的结果，它并不能说明，
    # 因为这取决于集合的版本沿革，而版本沿革记录在另一张表中。
    #
    # 在模型笔记本重新拟合之前，这两种判断是一致的。重新拟合后，笔记本以同一名称发布第二代集合，
    # 第一代的成员则留在注册表中。这些成员仍然完整，而且模式版本未变，因此仍被标为当前有效。
    # 只按目录筛选的阶段会把两代成员都纳入扫描。扫描不会失败，而是会顺利扫过两倍规模的集合，
    # 把已淘汰的一代固化到它发布的所有结果中。此后，每个下游阶段继承的集合都混合了
    # 同一个问题的两个答案。这比拒绝执行更糟，因为整个运行过程看起来毫无异常。
    #
    # 因此，应当查询版本沿革。**要按名称分别判断，名称正是判断的关键。**
    # 一个名称对应一个发布者对一个问题的回答，该名称下的代际链记录了发布者如何修订答案。
    # 当发布某个成员的名称下已有后续版本不再包含它时，该成员就被淘汰。在各名称内部，
    # 比较按成员逐一进行，不按整代进行：如果一次重新拟合改变了十个标识中的三个，
    # 就只有这三个被淘汰，其余七个仍是该名称下发布的成员。
    #
    # 改为在全局范围内判断，即要求“有发布者已将其淘汰，且没有任何现行版本列出它”，
    # 看似等价，实际并不等价，因为同一标识完全可以列在多个名称下。缩小范围的运行或预览运行
    # 会按运行当天的目录内容冻结自己的快照，该快照此后一直在自己的名称下有效。
    # 2026-08-25 对 ``fx_pairs`` 的实测表明，重新拟合 ``tabular_dl`` 淘汰了 72 个
    # 预测集，而前一天冻结的 ``fx_pairs:preflight-baselines`` 仍列出了全部 72 个。
    # 因此，全局判断返回的淘汰集合为空，扫描就会遍及两代成员，效果与完全没有检查一样。
    # 一个无关名称下的陈旧快照不能让另一个名称下已被取代的一代重新生效。
    #
    # 两个注册表都要读取，顺序与 :class:`PredictionCatalog` 叠加它们的顺序相同。工作区中的研究
    # 也会提供工作区注册表中没有的已发布行，这些行的版本沿革保存在发布版注册表中，而 ``Study.open``
    # 从不复制该注册表。在这种情况下，仅读取 ``study.root`` 会得到空的淘汰集合，因为工作区的
    # ``official_populations`` 表在创建时虽然结构完整，却没有数据。这样一来，过滤器又因另一种原因
    # 失去了作用。集合以内容哈希寻址，因此两个注册表中看到的同一代就是同一代，合并时应当取并集，
    # 无需规定谁优先。
    #
    # 取并集时也必须纳入 ``supersedes`` 边。两个根目录记录不一致是常见情形：作者把工作区注册表
    # 复制到发布根目录后再重新拟合，发布根目录中的 A 代仍是尚未被取代的末端版本，
    # 工作区中记录的却是 A -> B。**过时的根目录不能作为 A 仍在发布的独立证据。**
    # 它只是同一条按内容寻址的版本链的旧副本。取代关系是单调的，边只会添加，从不撤回，
    # 所以一个哈希只要在任一根目录中已被取代，就应视为已被取代。如果对每个根目录分别判定
    # 末端版本，并保留任一根目录中的末端版本，滞后的根目录就能否决它所记录的每个名称下的淘汰结果。
    # 每次发布后都会立即出现这种状态，而目录会继续把 A 代的行叠加到该工作区中。
    """Identities whose own publisher has moved past them.

    A downstream stage asks the registry which results it should consume, and the obvious
    answer - every row that is ``complete`` and whose ``identity_status`` is ``"current"`` -
    does not answer it. ``identity_status`` is derived from ``identity_version``
    (``catalog.py``), which is the schema number the row was written under. It says the
    registry still understands the row. It says nothing about whether the row is the one its
    producer publishes, because that is a property of the population lineage and is recorded
    in a different table.

    The two agree until a model notebook refits. Then the notebook publishes a second
    generation under the same name, the first generation's members stay in the registry -
    complete, and current under a schema version that has not moved - and a stage selecting on
    the catalog alone sweeps both. It does not fail: it succeeds over twice the population,
    freezes the retired generation into whatever it publishes, and everything downstream
    inherits a set that mixes two answers to the same question. That is worse than a refusal,
    because nothing about the run looks wrong.

    So ask the lineage instead. **The question is asked per name, and the name is the whole
    point.** A name is one publisher's answer to one question, and its chain of generations is
    that publisher changing its mind; a member is retired when the name that published it has
    moved past it. Within a name, the comparison is member-wise rather than whole-generation:
    a refit that moves three of ten identities retires three, and the seven that did not move
    are still what that name publishes.

    Asking it globally instead - "retired by someone, and listed by nobody in force" - is the
    version that looks equivalent and is not, because the same identity is legitimately listed
    under several names. A narrowed or preview run freezes its own snapshot of whatever the
    catalog held on the day it ran, and that snapshot stays in force under its own name
    forever. Measured on ``fx_pairs`` 2026-08-25: refitting ``tabular_dl`` retired 72
    prediction sets, and ``fx_pairs:preflight-baselines``, frozen the day before, still listed
    all 72 - so the global form returned nothing retired and the sweep would have run over both
    generations exactly as if the check were absent. A stale snapshot under an unrelated name
    cannot un-retire another name's superseded generation.

    Both registries are read, in the order :class:`PredictionCatalog` overlays them. A workspace
    study offers released rows the workspace registry does not hold, and their lineage lives in
    the released registry - which ``Study.open`` never copies. Reading only ``study.root`` there
    returns nothing retired, because the workspace's ``official_populations`` table is created
    schema-complete and empty, and the filter is a no-op again by a different route. A population
    hash is content-addressed, so the same generation seen in both is the same generation and the
    merge is a union rather than a precedence rule.

    That union covers the ``supersedes`` edges too, and it has to. The two roots disagree in the
    ordinary case rather than the exotic one: an author who copies a workspace registry into the
    release root and then refits leaves the release root holding generation A as an unsuperseded
    tip while the workspace holds A -> B. **A stale root is not independent evidence that A is
    still published.** It is an older copy of the same content-addressed chain, and supersession
    is monotone - an edge is only ever added, never retracted - so a hash superseded in either
    root is superseded. Deciding tip-ness per root and keeping any root's tip alive instead lets
    the lagging root veto every retirement it knows a name for, which is the state right after
    every release, and the catalog goes on overlaying generation A's rows into that workspace.
    """
    rows: list[tuple[str, str, str | None]] = []
    members: dict[str, set[str]] = {}
    roots = [study.release_case_root]
    if not study.read_only and study.root != study.release_case_root:
        roots.append(study.root)
    seen_populations: set[str] = set()
    for root in roots:
        root_rows, root_members = _lineage(root, member_kind)
        for row in root_rows:
            if row[0] in seen_populations:
                continue
            seen_populations.add(row[0])
            rows.append(row)
        for population_hash, member_hashes in root_members.items():
            members.setdefault(population_hash, set()).update(member_hashes)
    return _retired(rows, members)


def _retired(
    rows: list[tuple[str, str, str | None]], members: dict[str, set[str]]
) -> frozenset[str]:
    # 中文说明
    # 根据一个或多个注册表的版本沿革，求出已被各自发布者淘汰的成员。
    #
    # 这段逻辑从 :func:`superseded_members` 中提取出来，使按根目录查询的调用方也能使用同一套
    # 计算逻辑，无需另写一份。下面按名称逐个比较成员的逻辑，在另写时很容易出错。
    # 上面的模块文档字符串说明了为什么全局比较和整代比较看似等价，实际却都不等价。
    # 因此，这段逻辑只保留一份实现。
    """Reduce one or more registries' lineage to the members their publishers have moved past.

    Split out from :func:`superseded_members` so the root-based caller reaches the same
    reduction rather than a second copy of it. The per-name, member-wise comparison below is
    the part that is easy to restate wrongly - the module docstring above says why the global
    form and the whole-generation form both look equivalent and are not - so there is exactly
    one implementation of it.
    """
    if not any(row[2] is not None for row in rows):
        return frozenset()

    by_name: dict[str, list[tuple[str, str | None]]] = {}
    for population_hash, name, supersedes in rows:
        by_name.setdefault(name, []).append((population_hash, supersedes))

    retired: set[str] = set()
    for generations in by_name.values():
        superseded = {supersedes for _, supersedes in generations if supersedes is not None}
        if not superseded:
            continue
        # 该名称下仍然有效的各代集合。通常只有一代，版本链分叉时则会有多代。
        # 取并集是保守的判断：只要任一现存的末端版本仍列出某个成员，该成员就不算淘汰，
        # 因此分叉最多只会导致少报已淘汰的成员。
        in_force: set[str] = set()
        for population_hash, _ in generations:
            if population_hash not in superseded:
                in_force |= members.get(population_hash, set())
        for population_hash in superseded:
            retired |= members.get(population_hash, set()) - in_force
    return frozenset(retired)


def published_population_names_at(
    case_dir: str | Path, *, member_kind: str = "prediction"
) -> frozenset[str]:
    # 中文说明
    # 该注册表曾经发布过的所有集合名称，无论对应的集合仍然有效还是已被取代。
    #
    # 当名称无法解析时，读取方需要先查明这一点，才能理解原因。如果结果为空，说明注册表根本
    # 没有声明过集合，例如它是测试夹具，或是在集合机制引入之前写入的注册表。此时，
    # 比较只能以目录的准入条件为依据。这个依据较弱，但可以明确说明。如果结果非空，说明
    # 注册表确实声明过集合，而某个名称在*这个*注册表中解析不到任何结果，意味着版本链已断裂，
    # 而不是缺少集合机制。
    #
    # 如果两种情况都只回答“名称无法解析”，就无法区分它们，而两者要求的处理方式恰好相反：
    # 前者应继续执行并说明依据，后者应拒绝执行。
    """Every population name this registry has ever published, in force or superseded.

    The question a reader needs before it can interpret a name that will not resolve. An empty
    answer means the registry does not declare populations at all - a fixture, or a registry
    written before the mechanism existed - and a comparison there rests on catalog
    admissibility, which is a weaker claim but a statable one. A non-empty answer means the
    registry does declare them, and a name that resolves to nothing in *that* registry is a
    broken lineage rather than an absent mechanism.

    Answering both with "the name did not resolve" is what makes the two indistinguishable, and
    they call for opposite responses: proceed and say so, or refuse.
    """
    rows, _ = _lineage(Path(case_dir), member_kind)
    return frozenset(name for _, name, _ in rows)


def published_members_at(
    case_dir: str | Path, *, member_kind: str = "prediction"
) -> frozenset[str] | None:
    # 中文说明
    # 该注册表中各集合名称下当前仍然有效的成员。
    #
    # 这是从正面判定成员资格的函数，与 :func:`superseded_members_at` 对应。“未淘汰”和“已发布”
    # 是两个不同的集合，只有后者能回答*哪些结果可以报告*。如果一个预测从未被任何集合列出，
    # 也就没有发布者将其淘汰，因此按排除条件筛选会接纳它，按成员资格筛选则不会。
    # 读取方若对按排除条件筛出的结果进行排名，就可能选出案例研究从未发布过的实验结果。
    #
    # 如果注册表根本没有声明过集合，就返回 ``None``，例如注册表是测试夹具，或是在该机制引入前
    # 写入的。这与空集合不同：它表示无法在这里判断成员资格，调用方应退回到目录的准入条件，
    # 并说明所用依据，而不应把每次查询的结果都缩减为空。
    #
    # 版本链分叉后会留下多个末端版本。与 :func:`_retired` 一样，这里对各末端版本的成员取并集，
    # 因此分叉最多只会导致多接纳成员，绝不会悄无声息地丢掉仍然有效的成员。
    #
    # 随后还必须从并集中减去已淘汰的成员。各名称彼此独立，因此下游集合（如回测集或候选集）
    # 可能仍列出某个预测，即使生成它的*模型*集合后来已通过重新拟合将它淘汰。如果只取并集，
    # 这个预测只要还列在下游集合中，其标识就会在自身发布者已将它淘汰后重新生效，而这正是
    # :func:`superseded_members` 要防止的误判。要回答“能否报告这个结果”，必须同时满足两个条件：
    # 至少有一个末端版本列出它，并且没有任何发布者将它淘汰。
    """The members every population name in this registry currently stands behind.

    The positive counterpart to :func:`superseded_members_at`. "Not retired" and "published"
    are different sets, and only the second answers *which results may be reported*: a
    prediction that no population ever listed has not been retired by anyone, so an exclusion
    set admits it while a membership set does not. A reader that ranks over the exclusion set
    can therefore surface an experimental result its case study never published.

    ``None`` when the registry declares no populations at all - a fixture, or one written
    before the mechanism existed. That is not an empty population: it means membership cannot
    be asked here, and a caller should fall back to catalog admissibility and say so, rather
    than narrow every query to nothing.

    A forked chain leaves more than one tip standing; the union is taken across tips, matching
    :func:`_retired`, so a fork can only over-admit and never silently drop a live member.

    The union is then reduced by what is retired, and it has to be: names are independent, so
    a downstream population - a backtest set, a candidate set - can go on listing a prediction
    that the *model* population which produced it has since refit past. Taking the union alone
    would let that downstream listing restore an identity its own publisher retired, which is
    precisely the reading :func:`superseded_members` exists to prevent. Listed by some tip and
    retired by nobody is the conjunction that answers "may this be reported".
    """
    rows, members = _lineage(Path(case_dir), member_kind)
    if not rows:
        return None
    by_name: dict[str, list[tuple[str, str | None]]] = {}
    for population_hash, name, supersedes in rows:
        by_name.setdefault(name, []).append((population_hash, supersedes))
    published: set[str] = set()
    for generations in by_name.values():
        superseded = {s for _, s in generations if s is not None}
        for population_hash, _ in generations:
            if population_hash not in superseded:
                published |= members.get(population_hash, set())
    return frozenset(published - _retired(rows, members))


def superseded_members_at(
    case_dir: str | Path, *, member_kind: str = "prediction"
) -> frozenset[str]:
    # 中文说明
    # 适用于调用方已解析的案例目录的 :func:`superseded_members`。
    #
    # 通过 ``prediction_rows_at`` 读取数据行的下游笔记本有意不打开 ``Study``，因为
    # ``Study.open`` 的每条分支最终都会调用 ``activate()``，使笔记本后续操作转而使用激活时
    # 选定的注册表。如果在这里通过 ``Study`` 查询版本沿革，就会再次触发这一行为，
    # 查询针对的注册表也会与待筛选行所在的注册表不同。这样一来，淘汰集合与目录从一开始就
    # 不对应，连接两者也就失去了意义。
    #
    # 这里只使用一个根目录，因为调用方已明确指定它。:func:`superseded_members` 对发布根目录和
    # 工作区根目录中的记录取并集，因为 ``Study`` 本就叠加这两处的记录，而且哈希只要在任一处
    # 被取代，就应视为已被取代。调用方若只解析了一个目录，查询针对的就是该目录的注册表，
    # 与 ``prediction_rows_at`` 读取的是同一个注册表。
    """:func:`superseded_members` for a case directory the caller has already resolved.

    A downstream notebook that read its rows through ``prediction_rows_at`` has deliberately
    not opened a ``Study``: every ``Study.open`` branch ends in ``activate()``, which re-points
    the rest of the notebook at whichever registry the activation selected. Asking the lineage
    question through a ``Study`` here would reintroduce exactly that, and would answer for a
    different registry than the rows being filtered - so the retired set and the catalog would
    disagree by construction and the join would be meaningless.

    One root, because the caller named it. :func:`superseded_members` unions the release and
    workspace roots because a ``Study`` legitimately overlays both and a hash superseded in
    either is superseded; a caller who resolved a single directory is asking about that
    directory's registry, which is the same one ``prediction_rows_at`` reads.
    """
    rows, members = _lineage(Path(case_dir), member_kind)
    return _retired(rows, members)
