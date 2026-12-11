from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable
from contextlib import closing
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import polars as pl

from case_studies.utils.registry.specs import canonical_json, compute_hash
from case_studies.utils.registry.store import _git_hash, _open_registry, _utc_now

from .population import SUPERSEDES_LIVE, _refuse_preview_activation
from .results import Result

if TYPE_CHECKING:
    from .workspace import Study


def binding_table(db: sqlite3.Connection) -> str:
    # 中文说明
    # 注册库中记录候选集名称绑定的表。
    #
    # 自名称绑定移出标识记录后，以写入方式打开过的注册库使用 ``candidate_set_names``，
    # 其余注册库使用 ``candidate_sets``。读者克隆的所有注册库，以及旧版本写入的所有注册库，
    # 都属于后一种情况。回退到旧表时，每个标识只解析出一个名称，
    # 因为这类注册库历来只保存这种一对一的绑定。
    """The table this registry records candidate-set name bindings in.

    ``candidate_set_names`` where the registry has been opened for writing since bindings moved
    off the identity row, and ``candidate_sets`` where it has not - which is every registry a
    reader clones and every one an older version wrote. The fallback resolves one name per
    identity, the only bindings such a registry ever held.
    """
    exists = db.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'candidate_set_names'"
    ).fetchone()
    return "candidate_set_names" if exists is not None else "candidate_sets"


def name_bindings(db: sqlite3.Connection, name: str) -> list[tuple[str, str | None]]:
    # 中文说明
    # 名称 ``name`` 下记录的所有 ``(set_hash, supersedes_hash)``。
    #
    # 名称与候选集绑定，本身不构成候选集标识的一部分。``candidate_set_names``
    # 为每个 ``(name, set_hash)`` 保存一行，因此同一个集合可以有多个名称。
    # 当并集恰好等于其中一个输入集合时，就必须支持这一点。一个名称也可以指向
    # 最初以另一个名称写入的集合。
    #
    # 在该表出现之前写入的注册库将绑定保存在 ``candidate_sets.name`` 中，
    # 每个标识对应一个名称。在此读取这个字段，:meth:`CandidateSet.one` 就能在此后从未经写入方打开的
    # 注册库中解析名称。读者克隆的所有注册库都属于这种情况。
    """Every ``(set_hash, supersedes_hash)`` recorded under ``name``.

    A name is a binding onto a candidate set, not part of its identity. ``candidate_set_names``
    holds one row per ``(name, set_hash)``, so one set can carry several names - a union that
    turns out to equal one of its inputs is the case that forces this - and a name can point at
    a set first written under a different one.

    Registries written before that table existed keep the binding in ``candidate_sets.name``,
    one name per identity. Reading it here is what lets :meth:`CandidateSet.one` resolve against
    a registry no writer has opened since, which is every registry a reader clones.
    """
    table = binding_table(db)
    return db.execute(
        f"SELECT set_hash, supersedes_hash FROM {table} WHERE name = ?",  # noqa: S608 - fixed set
        (name,),
    ).fetchall()


def _live_heads(bindings: list[tuple[str, str | None]]) -> list[tuple[str, str | None]]:
    # 中文说明
    # 同一名称下所有尚未被后续版本取代的版本。
    """The generations of one name that no later generation replaces."""
    replaced = {supersedes for _, supersedes in bindings if supersedes is not None}
    return [binding for binding in bindings if binding[0] not in replaced]


def _unsuperseded_hash(db: sqlite3.Connection, name: str) -> str | None:
    # 中文说明
    # 如果 ``name`` 下恰好有一个版本尚未被后续版本取代，则返回该版本的标识。
    """The one generation of ``name`` that no later generation replaces, if it is unique."""
    heads = _live_heads(name_bindings(db, name))
    return heads[0][0] if len(heads) == 1 else None


def _comparable_protocol_value(field: str, value):
    # 中文说明
    # 将一个协议字段转换为可比较的形式，以便比较两个生成方对该字段的表述。
    #
    # 只有 `feature_artifacts` 需要这一处理，原因见
    # :func:`case_studies.research.results.normalized_feature_artifacts`：六个生成方写入映射，
    # 而潜变量适配器写入列表，导致使用完全相同的文件拟合的两个成员
    # 被判定为不兼容。其余字段仍与以前一样，
    # 按原值精确比较。
    """One protocol field rendered so two producers' statements of it can be compared.

    Only `feature_artifacts` needs it, and why is in
    :func:`case_studies.research.results.normalized_feature_artifacts`: six producers write a
    mapping and the latent adapter writes a list, so two members fitted on identical files
    declared themselves incompatible. Every other field is compared
    exactly, as before.
    """
    if field != "feature_artifacts":
        return value
    from .results import normalized_feature_artifacts

    return normalized_feature_artifacts(value)


def candidate_set_supersedes(study: Study, *, name: str, declared: str | None) -> str | None:
    # 中文说明
    # 判断能否将声明中指定的候选集版本传给 :meth:`CandidateSet.create`。
    #
    # 这与 :func:`case_studies.research.population.population_supersedes` 对正式总体所做的判断相同，
    # 只是对象换成了候选集。之所以需要这一判断，是因为声明写在已提交的源码中，
    # 必须能正确处理以下三种情况，而笔记本无法区分它们：
    #
    # - **全新克隆。** Git 会忽略 ``run_log/``，因此读者最初面对的是一个空注册库，
    #   往往连 ``candidate_sets`` 表都没有，此时会抛出 ``OperationalError``，
    #   而非 ``ValueError``。``create`` 不接受声称要取代其他版本的首个版本，
    #   所以此时不能传入声明中的哈希值，读者运行笔记本后就会发布第一代。
    #   **除作者外，其他人通常遇到的就是这种情况**。如果无条件传入哈希值，
    #   已发布的笔记本就无法在其目标读者那里运行。
    # - **重新运行。** 当前生效的版本正是这条声明生成的版本，因此
    #   ``current.supersedes == declared``。传入哈希值会解析到已发布的集合，
    #   不会写入新集合。
    # - **重新拟合。** 声明指定的就是当前最新版本，传入它就会发布下一代，
    #   取代这个版本。
    #
    # 将声明写为 :data:`case_studies.research.population.SUPERSEDES_LIVE`，在这三种情况下都会按当前最新版本解析，
    # 这种写法不会随版本更迭而失效。相较于正式总体的处理流程，这一点对候选集更重要：
    # 候选集的哈希值由成员和比较契约计算得出，与被取代的版本无关。
    # 因此，重新运行时如果集合没有变化，已有的名称绑定就能给出结果，根本不会读取声明。
    # 只有成员发生变化的那次运行才会读取声明，
    # 而那次运行只接受当前最新版本。
    #
    # 其他值一律不传。随后 ``create`` 会拒绝操作，并指出所需的哈希值。
    # 这比让本函数猜测更能说明问题。
    #
    # ``CandidateSet.create`` 已经接受并校验 ``supersedes``，此前缺少共享实现的是传值前的这一步判断。
    # 因此，凡是声明版本沿革的笔记本，要么自行解析版本，要么根本不解析。
    # 仅 ``crypto_perps_funding`` 中就有四个笔记本属于后一种情况，
    # 读者首次运行时就会中断。
    """Whether a declared candidate-set generation may be offered to :meth:`CandidateSet.create`.

    The same decision :func:`case_studies.research.population.population_supersedes` makes for an
    official population, applied to a candidate set. It exists because the declaration is
    committed source that has to be right in three situations the notebook cannot tell apart:

    - **A clean clone.** ``run_log/`` is gitignored, so a reader starts with an empty registry -
      often with no ``candidate_sets`` table at all, which raises ``OperationalError`` rather
      than ``ValueError``. ``create`` refuses a first generation that claims to supersede
      something, so the declared hash must be withheld and the reader's run publishes generation
      one. **This is the ordinary case for anyone who is not the author**, and offering the hash
      unconditionally is what stops a published notebook running for the people it is published
      for.
    - **The re-run.** The generation in force is the one this declaration produced, so
      ``current.supersedes == declared``, and offering the hash resolves to the set already
      published rather than writing a new one.
    - **The refit.** The declaration names the tip itself, and offering it publishes the next
      generation over that tip.

    A declaration of :data:`case_studies.research.population.SUPERSEDES_LIVE` resolves to the tip
    in all three and is the form that does not decay. It matters more here than on the population
    path: a candidate set's hash is computed from its members and its contract, not from what it
    supersedes, so an unchanged re-run is answered by the existing name binding and the
    declaration is never read at all. The only run that reads it is the one whose membership
    moved, and that run accepts the tip and nothing else.

    Anything else is withheld, and ``create`` then refuses and names the hash it requires, which
    is a better answer than this function guessing.

    ``CandidateSet.create`` already takes and enforces ``supersedes``; what had no shared
    implementation is this decision, so every notebook that declares a lineage either resolved it
    itself or - four in ``crypto_perps_funding`` alone - did not resolve it and would have stopped
    on a reader's first run.
    """
    if not declared:
        return None
    try:
        current = CandidateSet.one(study, name=name)
    except (ValueError, KeyError, sqlite3.OperationalError):
        # 此名称下没有任何版本，或者表根本不存在：名称未能解析到唯一一个尚未被取代的版本时，`one` 会抛出 `ValueError`；
        # 表中找不到指定哈希值时，`open` 会抛出 `KeyError`；
        # 全新克隆中则没有可供这两者读取的 `candidate_sets` 表。
        return None
    if declared == SUPERSEDES_LIVE:
        # 此分支与 `population_supersedes` 中的对应分支相同，理由相同，对前面两种情况的理解也相同：
        # 全新克隆和名称尚未绑定这两种情况都已返回
        # None，因此执行到这里时，已有一个版本可供扩展。见 `SUPERSEDES_LIVE`。
        return current.hash
    if declared in (current.supersedes, current.hash):
        return declared
    return None


def _candidate_set_root(study: Study) -> Path:
    # 中文说明
    # 当前执行层级用来读写候选集的注册库。
    #
    # 无论哪个层级处于活动状态，``Study`` 的 ``root`` 都指向正式案例目录，所以过去即使在预览运行中，
    # 这里的每一次读写也都访问共享注册库。于是，预览运行解析出的是*正式*成员，
    # 每个成员的 ``execution_tier`` 值都是 ``canonical``，
    # 因而通过了 :meth:`CandidateSet.create` 的成员检查。接着，``create`` 打开正式注册库并写入记录。
    # 下游流程无法将该记录与正式运行写入的记录区分开来。
    #
    # 这确实发生过。``crypto_perps_funding/19_strategy_analysis`` 的一次预览运行失败，
    # 报错为 ``a changed candidate set named 'crypto-final-selection' must explicitly
    # supersedes a840029e01ed``。``a840029e01ed`` 并不在预览工作区中，而是位于
    # 加密货币案例的正式注册库中，由该案例的正式流程写入。当时抛出异常，
    # 仅仅是因为该名称已有绑定。如果名称尚未绑定，例如注册库刚刚重置，
    # 同一个调用就会执行写入。2026-09-06 上午，六个案例中有五个正处于这种状态。
    # 暴露问题的那次失败，恰好发生在可以安全阻止写入的情形下。
    #
    # 对于正式层级，:meth:`Study.storage_root` 返回正式案例目录，
    # 所以正式运行解析出的路径与之前完全相同。
    """The registry a candidate set is read from and written to, for the tier that is running.

    A ``Study``'s ``root`` is the canonical case directory whatever tier is active, so every
    read and every write here addressed the shared registry even under a preview. A preview
    then resolved *canonical* members - so each one's ``execution_tier`` reads ``canonical``
    and the member check in :meth:`CandidateSet.create` passes - and ``create`` opened the
    canonical registry and wrote to it. Nothing downstream distinguishes that row from one a
    canonical run wrote.

    That is not hypothetical. A preview of ``crypto_perps_funding/19_strategy_analysis``
    failed with ``a changed candidate set named 'crypto-final-selection' must explicitly
    supersedes a840029e01ed``, and ``a840029e01ed`` is not in the preview workspace: it is in
    the canonical crypto registry, written by that case study's canonical chain. It raised
    only because the name was already bound. With the name unbound - a freshly reset registry,
    which is the state five of six case studies were in on the morning of 2026-09-06 - the
    same call reaches the write. The failure that exposed this is the case where it is safe.

    :meth:`Study.storage_root` returns the canonical case directory for the canonical tier, so
    a canonical run resolves to exactly the path it resolved before.
    """
    return study.storage_root(study.execution_tier)


@dataclass(frozen=True)
class CandidateSet:
    study: Study
    hash: str
    name: str
    member_kind: str
    members: tuple[str, ...]
    comparison_contract: dict[str, Any]
    supersedes: str | None = None

    @classmethod
    def create(
        cls,
        study: Study,
        name: str,
        members: Iterable[Result],
        *,
        comparison_contract: dict[str, Any] | None = None,
        supersedes: str | None = None,
    ) -> CandidateSet:
        study.require_writable()
        # `OfficialPopulation.create` 会在这里拒绝预览运行，而本方法此前不会，尽管两者
        # 都要在正式注册库中执行相同的激活操作。下方的层级检查拒绝的是预览成员，
        # 检查的对象不同，而且在这种情况下会通过：预览运行中解析出来的都是正式成员，
        # 所以每个成员的层级值都是
        # `canonical`。`_refuse_preview_activation` 这个名称所指的就是激活操作，
        # 而本方法执行的正是这一操作。
        _refuse_preview_activation(study)
        study.activate()
        resolved = tuple(members)
        if not resolved:
            raise ValueError("candidate set requires at least one member")
        if any(member.study != study for member in resolved):
            raise ValueError("candidate set member belongs to another study")
        kinds = {member.kind for member in resolved}
        if len(kinds) != 1 or kinds.pop() not in {"prediction", "backtest"}:
            raise ValueError("candidate set members must share prediction or backtest kind")
        member_kind = resolved[0].kind
        if any(member.execution_tier == "preview" for member in resolved):
            raise ValueError("preview results cannot enter a canonical candidate set")
        partial = [
            (member.hash, reason)
            for member in resolved
            if (reason := member.completeness()) is not None
        ]
        if partial:
            detail = "; ".join(f"{member_hash}: {reason}" for member_hash, reason in partial)
            raise ValueError(f"partial results cannot enter a candidate set - {detail}")
        if member_kind == "backtest" and any(
            (member.spec().get("decision_artifact") or {}).get("canonical") is False
            for member in resolved
        ):
            raise ValueError("exploratory decision backtests cannot enter a candidate set")
        ordered = tuple(sorted(resolved, key=lambda member: member.hash))
        protocols = [member.protocol() for member in ordered]
        if any(protocol["split"] != "validation" for protocol in protocols):
            raise ValueError("canonical candidate sets require validation results")

        contract = dict(comparison_contract or {})
        comparable_fields = set(contract.get("comparable_fields") or [])
        base = protocols[0]
        for protocol in protocols[1:]:
            differences = {
                key
                for key in base
                if _comparable_protocol_value(key, base.get(key))
                != _comparable_protocol_value(key, protocol.get(key))
            }
            undeclared = differences - comparable_fields
            if undeclared:
                raise ValueError(
                    f"candidate set contains protocol-incompatible results: {sorted(undeclared)}"
                )
        # 比较时使用规范化的值，存储时保留原值。`common_protocol` 参与 `set_hash` 的计算，
        # 所以在这里改写表示形式，会改变五个含有候选集的案例中全部 37 个候选集的键，
        # 却不会改变任何结果。兼容性是在上面的比较中判定的，
        # 此前出错的正是这个判断。
        common_protocol = {
            key: value for key, value in base.items() if key not in comparable_fields
        }
        supplied_protocol = contract.get("protocol")
        if supplied_protocol is not None and supplied_protocol != common_protocol:
            raise ValueError("comparison contract protocol does not match its members")
        contract["protocol"] = common_protocol
        contract["comparable_fields"] = sorted(comparable_fields)
        member_hashes = tuple(member.hash for member in ordered)
        if len(set(member_hashes)) != len(member_hashes):
            raise ValueError("candidate set members must be unique")
        set_hash = compute_hash(
            canonical_json(
                {
                    "member_kind": member_kind,
                    "members": member_hashes,
                    "comparison_contract": contract,
                }
            )
        )
        db = _open_registry(_candidate_set_root(study))
        try:
            existing = db.execute(
                "SELECT member_kind, comparison_contract_json FROM candidate_sets WHERE set_hash = ?",
                (set_hash,),
            ).fetchone()
            expected = (member_kind, canonical_json(contract))
            if existing is not None and existing != expected:
                raise ValueError(f"immutable candidate-set conflict for {set_hash}")

            # 标识记录和名称绑定的写入条件不同，因此要分别判断。
            # 已存储的集合无需重复写入，但如果名称尚未绑定到该集合，仍须写入绑定。
            # 此前两者都只按标识来判断，导致用第二个名称请求同一集合时，
            # 调用会返回已存储的集合，却没有建立任何新绑定。
            # 于是，调用方持有的对象带有一个注册库中没有的名称，下次调用
            # `one(name=...)` 就会抛出异常，且没有任何线索指向原因。
            bound = db.execute(
                "SELECT supersedes_hash FROM candidate_set_names WHERE name = ? AND set_hash = ?",
                (name, set_hash),
            ).fetchone()
            if bound is None:
                # 候选集是派生出来的，因此只要注册库或准入规则发生变化，
                # 重新运行冻结候选集的阶段，就会在同一名称下生成第二个集合。
                # 如果两个版本同时生效，该名称就无法唯一解析，所有读取它的调用都会抛出异常，
                # 因此变更后的集合必须指明它取代哪个版本。出于同样的原因，
                # OfficialPopulation.create 也遵循这一契约。
                head = _unsuperseded_hash(db, name)
                if head is not None and supersedes != head:
                    raise ValueError(
                        f"a changed candidate set named {name!r} must explicitly supersedes {head}"
                    )
                if head is None and supersedes is not None:
                    raise ValueError("first candidate set version cannot supersede another set")
            else:
                supersedes = bound[0]

            if existing is None:
                # `candidate_sets.name` 和 `.supersedes_hash` 记录该标识
                # 首次写入时的绑定。解析名称时读取的是 `candidate_set_names`；保留这两列，
                # 是为了兼容早于该表的注册库和读取程序。
                db.execute(
                    "INSERT INTO candidate_sets "
                    "(set_hash, name, member_kind, comparison_contract_json, created_at, "
                    "git_commit, supersedes_hash) VALUES (?,?,?,?,?,?,?)",
                    (
                        set_hash,
                        name,
                        member_kind,
                        expected[1],
                        _utc_now(),
                        _git_hash(),
                        supersedes,
                    ),
                )
                db.executemany(
                    "INSERT INTO candidate_set_members (set_hash, member_hash, ordinal) "
                    "VALUES (?,?,?)",
                    [(set_hash, value, ordinal) for ordinal, value in enumerate(member_hashes)],
                )
            if bound is None:
                db.execute(
                    "INSERT INTO candidate_set_names "
                    "(name, set_hash, supersedes_hash, created_at, git_commit) VALUES (?,?,?,?,?)",
                    (name, set_hash, supersedes, _utc_now(), _git_hash()),
                )
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()
        return cls(study, set_hash, name, member_kind, member_hashes, contract, supersedes)

    @classmethod
    def one(cls, study: Study, *, name: str) -> CandidateSet:
        # 中文说明
        # 按名称解析出集合中尚未被取代的那个版本。
        #
        # 早期版本仍可按哈希值读取，这正是记录版本沿革的意义：
        # 即使某项结果所关联的集合已被取代，仍能追溯到
        # 产生该结果的那次比较。
        #
        # 一个集合可以有多个名称，因此这里按名称解析，而非按标识解析：
        # 如果两个名称对应相同的成员，它们都能解析到同一个集合；
        # 取代其中一个名称下的版本，不会使另一个名称下的版本失效。
        """Resolve the generation of a named set that nothing supersedes.

        Earlier generations stay readable by hash, which is what makes recording the lineage
        worth anything: a result registered against a superseded set can still be traced to
        the comparison it was made in.

        One set can carry several names, so this resolves the name rather than the identity:
        two names for the same members each resolve to it, and superseding one does not retire
        the other.
        """
        with closing(sqlite3.connect(_candidate_set_root(study) / "run_log" / "registry.db")) as db:
            bindings = name_bindings(db, name)
            heads = _live_heads(bindings)
            if len(heads) != 1:
                # 只统计尚未被取代的版本，不能直接统计行数。一个名称的每一代都对应一条绑定，
                # 统计全部绑定会把已被取代的版本也算作有效标识，
                # 导致原本可以唯一解析的名称被误报为有歧义。这里要查绑定，不能去数 `candidate_sets` 的记录行，
                # 原因恰好相反：如果某个名称指向最初以另一个名称写入的集合，
                # 它就没有自己的标识记录，按行统计会得到零。
                raise ValueError(
                    f"candidate set name {name!r} resolved to {len(heads)} unsuperseded identities"
                )
            head, supersedes = heads[0]
        identity = cls.open(study, head)
        # 使用调用方请求的绑定，而非该标识首次写入时的绑定。
        # `open` 按哈希值查找，无法得知调用方指的是集合的哪个名称。因此，如果并集与某个输入集合的成员完全相同，
        # 直接返回的并集就会带有该输入集合的名称。
        return replace(identity, name=name, supersedes=supersedes)

    @classmethod
    def open(cls, study: Study, set_hash: str) -> CandidateSet:
        # 中文说明
        # 按标识读取一个候选集。
        #
        # ``name`` 是该标识首次写入时绑定的名称。按哈希值打开集合时，无法判断
        # 调用方指的是它的哪个名称，因此使用注册库在标识记录中保存的名称。
        # 如果需要按指定名称读取，请使用 :meth:`one`。
        """Read one candidate set by identity.

        ``name`` is the binding the identity was first written under. A set opened by hash has
        no way to say which of its names the caller meant, and this is the one the registry
        records on the identity row; :meth:`one` is the way in when the name is what matters.
        """
        db_path = _candidate_set_root(study) / "run_log" / "registry.db"
        with closing(sqlite3.connect(db_path)) as db:
            row = db.execute(
                "SELECT name, member_kind, comparison_contract_json, supersedes_hash "
                "FROM candidate_sets WHERE set_hash = ?",
                (set_hash,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown candidate set {set_hash!r}")
            members = tuple(
                value[0]
                for value in db.execute(
                    "SELECT member_hash FROM candidate_set_members WHERE set_hash = ? "
                    "ORDER BY ordinal",
                    (set_hash,),
                ).fetchall()
            )
        return cls(study, set_hash, row[0], row[1], members, json.loads(row[2]), row[3])

    def extend(
        self, name: str, members: Iterable[Result], *, supersedes: str | None = None
    ) -> CandidateSet:
        # 中文说明
        # 以 *name* 为名称创建新集合，其中包含当前集合的成员以及 *members* 中的成员。
        #
        # *supersedes* 指明新版本将取代 *name* 下的哪一代。只要该名称下已有版本记录，就必须提供此参数；
        # 否则，``create`` 会拒绝在仍然生效的名称下写入变更后的集合。
        # 扩展集合时恰好会遇到这种情况：上游结果变化后重新运行该阶段，
        # 会在同一名称下产生不同的成员。如果无法传入被取代版本的哈希值，
        # 笔记本就无法给出所需的值。
        """A new set holding this one's members and *members*, under *name*.

        *supersedes* names the generation of *name* this one retires, and is required
        whenever one is already recorded - ``create`` refuses a changed set under a live
        name without it. An extension is exactly where that happens: re-running the stage
        after upstream results moved produces different members under the same name, and
        without a way to pass the retired hash the notebook has no answer to give.
        """
        existing = [Result.open(self.study, member_hash) for member_hash in self.members]
        return self.create(
            self.study,
            name,
            [*existing, *members],
            comparison_contract=self.comparison_contract,
            supersedes=supersedes,
        )

    def best_validation_sharpe(self) -> Result:
        # 中文说明
        # 按确定性规则从这个不可变的回测集合中选出一个成员。
        """Select deterministically within this immutable backtest set."""
        hashes = self._ranked_validation_hashes()
        return Result.open(self.study, hashes[0])

    def ranked_validation_sharpe(self, *, limit: int | None = None) -> tuple[Result, ...]:
        # 中文说明
        # 返回按验证集夏普比率排序的完整成员，比率相同时按标识排序。
        """Return complete members ordered by validation Sharpe and identity tie-break."""
        if limit is not None and limit < 1:
            raise ValueError("validation Sharpe ranking limit must be positive")
        hashes = self._ranked_validation_hashes()
        selected = hashes[:limit] if limit is not None else hashes
        return tuple(Result.open(self.study, result_hash) for result_hash in selected)

    def _ranked_validation_hashes(self) -> tuple[str, ...]:
        # 中文说明
        # 按验证集夏普比率对该集合的成员排序，比率相同时按标识排序。
        #
        # 过去，夏普比率为空只有一种含义：此次运行未做测量。因此，
        # 下方的行数检查只要拒绝整个集合，就已经处理得当。
        # 引入破产终止机制后，空值有了第二种含义：如果一条路径的账户权益降至零，
        # 就会有意将 sharpe、sortino、calmar、omega、stability
        # 和 tail_ratio 记为空值，因为引入这一机制正是为了防止破产路径参与排名。
        # 于是，原本用于保护这种情况的机制，
        # 反而触发了对整个集合的拒绝。
        #
        # `ruin` 列可以区分这两种情况。除了排在末尾，破产成员还必须通过筛选：
        # 下方的检查会核对行数和成员数，因此只要筛掉一个成员，
        # 整个集合仍会像以前一样被拒绝。
        #
        # * ``ruin = 1.0`` - 已破产。排在最后，不领先于任何成员，`best_validation_sharpe` 永远不会选中它。
        #   这不会使整个集合失去资格：如果一次参数扫描中有一个成员破产，
        #   其余十一个成员仍有偿付能力，那么对这十一个成员的排名依然有效。
        # * 夏普比率为空，没有破产标记 - 未测量。与以前一样，拒绝该集合。
        #
        # 引入破产终止机制前写入的注册库根本没有 `ruin` 列，这并不等于其中没有破产成员。
        # 对于这类注册库，仍然只需检查夏普比率是否为空，
        # 因为写入这些记录时，用的就是这条规则。
        #
        # `cme_futures/research_workflow.py` 中的 `rank_by_validation_sharpe` 在预览流程中也使用
        # 同一条规则，两处必须始终保持一致。
        """Order this set's members by validation Sharpe, ties broken by identity.

        A null Sharpe used to mean one thing - the run was not measured - and the
        height check below refusing the whole set was the whole of the right answer.
        The ruin stop gave it a second meaning: a path
        whose equity reaches zero registers sharpe, sortino, calmar, omega, stability
        and tail_ratio as null on purpose, because ranking a bankrupt path is what
        that issue exists to prevent. So the refusal began firing on the case it was
        built to protect.

        The `ruin` column separates the two, and a ruined member has to survive the
        filter rather than merely sort late: the check below counts rows against
        members, so a member dropped by the filter rejects the set exactly as before.

        * ``ruin = 1.0`` - bankrupt. Last, ahead of nothing, never selected by
          `best_validation_sharpe`. It does not disqualify the set: a sweep with one
          bankrupt member and eleven solvent ones has a good ranking of the eleven.
        * null Sharpe, no ruin flag - not measured. Refused, as before.

        A registry written before the ruin stop has no `ruin` column at all, which is not the
        same as having no bankrupt member; there the null test stands as the whole
        rule, which is what it was when those rows were written.

        `rank_by_validation_sharpe` in `cme_futures/research_workflow.py` applies this
        same rule on the preview path, and the two have to keep agreeing.
        """
        if self.member_kind != "backtest":
            raise ValueError("validation Sharpe ranking requires backtest members")
        table = self.study.backtests.table()
        ruined = (
            (pl.col("ruin") == 1.0).fill_null(False) if "ruin" in table.columns else pl.lit(False)  # noqa: FBT003
        )
        rows = (
            table.filter(
                pl.col("backtest_hash").is_in(self.members)
                & (pl.col("split") == "validation")
                & (pl.col("execution_tier") == "canonical")
                & pl.col("stage").is_in(["signal", "allocation", "risk_overlay"])
                & (pl.col("sharpe").is_not_null() | ruined)
            )
            .with_columns(ruined.alias("_ruined"))
            .sort(
                "_ruined",
                "sharpe",
                "backtest_hash",
                descending=[False, True, False],
                nulls_last=True,
            )
        )
        if rows.height != len(self.members):
            raise ValueError("candidate set contains an ineligible selection member")
        if rows.height and bool(rows.get_column("_ruined").all()):
            # 只有当前面还有具备偿付能力的成员时，把破产成员排在最后才能防止它被选中。
            # `best_validation_sharpe` 会无条件选取排在首位的成员，
            # 因此，如果集合中的成员全部破产，返回的也会是一个破产成员。
            # 这正是破产终止机制要防止的结果，却会因修复这一问题的改动而出现。
            # 此时没有可选的成员。
            raise ValueError("candidate set has no solvent member to select")
        if any(not Result.open(self.study, member_hash).complete for member_hash in self.members):
            raise ValueError("candidate set contains an incomplete selection member")
        return tuple(rows.get_column("backtest_hash"))
