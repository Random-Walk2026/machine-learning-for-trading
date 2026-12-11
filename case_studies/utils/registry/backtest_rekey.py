# 中文说明
# 哪些位置保存了回测地址，这些地址还能解析吗？
#
# 换键会更改 ``backtest_runs.backtest_hash``，无需重新计算任何结果，因此不能靠重现某个数值来验收。
# 验收时需要同时核对注册表和文件系统，
# 回答两个问题：
#
# 1. 迁移前可以解析的每个引用，迁移后是否仍能解析？
# 2. 每一行是否都有对应的产物目录，每个产物目录是否也都有对应的行？
#
# 两个问题都要检查，第二个问题还要从两个方向分别计数。
# 2026-09-14 的换键在有 37,484 个失效引用的情况下仍顺利提交，因为
# ``PRAGMA foreign_key_check`` 如实反映的是列级外键状况，而保存回测地址的十处位置中，有四处没有外键，
# 其中两处还是 JSON 文档，任何列级检查都看不到文档内部的引用。
# 随后的恢复操作还原了注册表，却让所有产物目录保留了更改后的名称。
# 所有只检查数据库的办法都显示回滚已完成。实际上，2,365 行没有对应目录，
# 另有 2,365 个目录没有对应行。两边数量相等，说明原因是重命名而非数据丢失，
# 但当时没有任何检查核对这一点。
#
# 因此，这里的位置清单是*推导*出来的，并非预先写定。:func:`hash_bearing_sites` 读取数据库结构，
# 逐一检查每个文本列是否包含已注册的地址，因此也能覆盖本模块编写完成后新增的表。
# 固定清单做不到这一点。
#
# 读取注册表时始终使用只读模式，因为这些文件由多个流程共享，而且本检查运行时还有两条风险处理流程在写入。
"""What holds a backtest address, and does it still resolve.

A re-key moves ``backtest_runs.backtest_hash`` without recomputing anything, so its
acceptance test is not a number to replay. It is two questions asked of the registry and
the filesystem together:

1. Does every reference that resolved before the migration still resolve after it?
2. Does every row have an artifact directory, and every artifact directory a row?

Both have to be asked, and the second has to be counted in both directions. The
2026-09-14 re-key committed clean over 37,484 broken references because
``PRAGMA foreign_key_check`` is telling the truth about columns and four of the ten sites
holding a backtest address carry no foreign key, two of them being JSON documents that no
column-level check can see. Its restore then put the registries back and left every
artifact directory renamed, which read as a completed rollback under every check that
looked only at the database: 2,365 rows with no directory and 2,365 directories with no
row, a symmetry that says rename rather than loss and that nothing was asking about.

So the site list here is *derived*, not written down. :func:`hash_bearing_sites` reads the
schema and asks every text column whether it holds a registered address, which covers a
table added after this module was written. A list cannot.

Reading a registry is always read-only: these files are shared, and two risk lanes write
them while this runs.
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

# 读取数据库结构的函数直接导入，以免复制后两份实现逐渐不一致。`fold_renumbering`
# 是包中已有的同类迁移。
from .fold_renumbering import _table_columns, _tables
from .specs import (
    _DEFAULT_ELIDED_CONFIG_KEYS,
    _hashable_strategy_spec,
    _is_engine_default,
    backtest_hash_from_hashable,
    backtest_hash_from_parts,
)

__all__ = [
    "Bijection",
    "DanglingCount",
    "HashSite",
    "Merge",
    "RekeyPlan",
    "Row",
    "dangling_references",
    "declared_identities",
    "directory_bijection",
    "hash_bearing_sites",
    "open_readonly",
    "plan_backtest_rekey",
    "prove_merge",
    "pre_elision_hash",
    "read_rows",
    "referential_regressions",
    "registered_addresses",
]

# : 这组注册表声明的每个标识符都由十二个十六进制字符组成。长度至关重要：
# : ``cohort_metrics.member_digest`` 是对成员地址计算的 sha256 摘要，因此，
# : 若匹配模式接受 12 *到* 64 个字符，就会把这个派生值当作引用，并将其误报为悬空引用。
# : 按照下方的边界规则，连续六十四个十六进制字符中匹配不到十二个字符的标记，
# : 因而可以区分这两类值。
IDENTITY_WIDTH = 12

_IDENTITY_TOKEN = re.compile(rf"(?<![0-9a-f])[0-9a-f]{{{IDENTITY_WIDTH}}}(?![0-9a-f])")

# : 这些列用于*声明*标识符，而非引用标识符。这里的值本身
# : 不是引用，因此不会悬空。
_DECLARING_COLUMNS: tuple[tuple[str, str], ...] = (
    ("backtest_runs", "backtest_hash"),
    ("training_runs", "training_hash"),
    ("prediction_sets", "prediction_hash"),
    ("candidate_sets", "set_hash"),
    ("official_populations", "population_hash"),
    ("decision_artifacts", "decision_hash"),
    ("causal_runs", "causal_hash"),
)

# : 有些列包含形似哈希值、却并非注册表标识符的文本，因此其中某个标记
# : 无法解析，本身并不能说明问题。``official_populations.name`` 既包含生成该群体所依据的
# : 预测哈希，也包含 git 提交前缀（``g`` 后跟十二个十六进制字符）。
# : 这些列和其他列一样照常报告，因为判定依据是每列计数的变化量。
# : 只要多计的数量恒定，就不会掩盖新失效的引用；若排除某一列，
# : 该位置就会脱离监测。

# : 名称不是回测地址的产物子目录。隔离目录被有意排除在一一对应检查之外，
# : 因为它是合并发生地址碰撞的行后留下的目录，
# : 将其计入会把这次合并误报为迁移故障。
QUARANTINE_DIRNAME = ".quarantine"

# : 两份产物仍可视为同一结果时允许的差异。浮点数求和不满足结合律，
# : 因此同一计算按不同顺序归约，结果可能相差一两个末位单位（ulp）。
# : 在九个注册表中，量级为 0.05 的数值上观测到的差异为 5.6e-17。
# : 这些容差足以容纳这种差异，又远小于不同运行之间的实际差异：
# : 测得的最小实际差异出现在收益率上，为 0.4。
_ARTIFACT_ATOL = 1e-12
_ARTIFACT_RTOL = 1e-9


@contextmanager
def open_readonly(registry: Path | str) -> Iterator[sqlite3.Connection]:
    # 中文说明
    # 以只读模式打开注册表，并在退出时关闭。
    #
    # 这里使用上下文管理器，而不直接返回连接，因为 ``sqlite3.Connection.__exit__``
    # 只会结束事务，句柄仍保持打开。这些注册表由多个流程共享，其中两个正在被写入，
    # 因此扫描全部九个注册表时，不能让十八个文件描述符及其 WAL 映射一直处于打开状态，
    # 等到垃圾回收器来清理。
    """Open a registry for reading and nothing else, and close it on the way out.

    A context manager rather than a bare connection because ``sqlite3.Connection.__exit__``
    ends the transaction and leaves the handle open. These registries are shared and two of
    them are under live writes, so a scan over the nine must not leave eighteen descriptors
    and their WAL mappings open until the garbage collector gets to them.
    """
    db = sqlite3.connect(f"file:{Path(registry)}?mode=ro", uri=True)
    try:
        yield db
    finally:
        db.close()


def declared_identities(db: sqlite3.Connection) -> dict[str, set[str]]:
    # 中文说明
    # 按所属表列出注册表声明的所有标识符。
    #
    # 如果当前注册表中缺少某张表，就为该表返回空集，不抛出异常，因为
    # 这九个标准注册表是在数月间陆续创建的，并非每个都包含全部表。
    """Every identity the registry declares, by the table that owns it.

    A table absent from this registry contributes an empty set rather than raising, because
    the nine canonical registries were created over months and do not all carry every table.
    """
    owned: dict[str, set[str]] = {}
    present = set(_tables(db))
    for table, column in _DECLARING_COLUMNS:
        if table not in present or column not in _table_columns(db, table):
            owned[table] = set()
            continue
        owned[table] = {
            str(row[0]) for row in db.execute(f'SELECT "{column}" FROM "{table}"') if row[0]
        }
    return owned


def registered_addresses(db: sqlite3.Connection) -> set[str]:
    # 中文说明
    # ``backtest_runs`` 当前保存的地址。
    """The addresses ``backtest_runs`` currently holds."""
    return declared_identities(db)["backtest_runs"]


@dataclass(frozen=True)
class HashSite:
    # 中文说明
    # 一个至少保存了一个已注册回测地址的 ``(table, column)`` 组合。
    """One ``(table, column)`` that holds at least one registered backtest address."""

    table: str
    column: str
    # : 仅由地址本身构成的值
    bare: int
    # : 内容为文档的值，其中嵌入的地址无法通过列级改写来更新
    embedded: int

    @property
    def total(self) -> int:
        return self.bare + self.embedded

    @property
    def is_document(self) -> bool:
        return self.embedded > 0


def hash_bearing_sites(
    db: sqlite3.Connection, addresses: Iterable[str] | None = None
) -> list[HashSite]:
    # 中文说明
    # 通过查询找出所有包含已注册回测地址的列，无需预列清单。
    #
    # *addresses* 默认为 ``backtest_runs`` 声明的全部地址。可以传入另一个集合，
    # 只检查某个子集，例如仅检查一次迁移计划移动的那些行的地址。
    #
    # 声明地址的列本身不在检查范围内：``backtest_runs.backtest_hash`` 存放的是
    # 地址本身，而非对地址的引用。
    """Every column holding a registered backtest address, found by asking rather than listing.

    *addresses* defaults to what ``backtest_runs`` declares. Pass a different set to ask the
    question of a subset, such as only the rows a migration plans to move.

    The declaring column itself is excluded: ``backtest_runs.backtest_hash`` is where an
    address lives, not a reference to one.
    """
    wanted = set(addresses) if addresses is not None else registered_addresses(db)
    if not wanted:
        return []
    declared = set(_DECLARING_COLUMNS)
    sites: list[HashSite] = []
    for table in _tables(db):
        for column in _table_columns(db, table):
            if (table, column) in declared:
                continue
            bare = embedded = 0
            for (value,) in _text_values(db, table, column):
                if value in wanted:
                    bare += 1
                elif len(value) > IDENTITY_WIDTH and set(_IDENTITY_TOKEN.findall(value)) & wanted:
                    embedded += 1
            if bare or embedded:
                sites.append(HashSite(table=table, column=column, bare=bare, embedded=embedded))
    return sites


@dataclass(frozen=True)
class DanglingCount:
    # 中文说明
    # 一列中有多少个值引用了注册表中不存在的标识符。
    """How many values in one column name an identity the registry does not hold."""

    table: str
    column: str
    count: int


def dangling_references(db: sqlite3.Connection) -> dict[tuple[str, str], int]:
    # 中文说明
    # 逐列统计有多少个值引用了所有声明表中都不存在的标识符。
    #
    # 检查依据是实际值，而非数据库结构，因为保存回测地址的十处位置中有两处是
    # JSON 文档，而且 2026-09-14 那次运行漏掉的四处全都没有外键。
    #
    # **按标记计数，不按行计数。** 文档中失效引用每*出现一次*就计一次，
    # 因此，同一地址被引用两次就计两次。若按行计数，无论一个成员还是四十个成员
    # 的引用悬空，都只计一次。这样一来，如果某个快照已经含有悬空引用，迁移又使其中
    # 三十九个引用失效，计数也完全不会改变。这个盲点只会出现在本检查专为其设置的
    # 那两列中，其他列不受影响。之所以按出现次数计数而不对地址去重，是因为
    # 计算差值时前后采用相同的计数方法，而且快照中重复出现的成员本身
    # 也是一个必须保持可解析的引用。
    #
    # **只有计数的变化量才有意义。** 按设计，正常的注册表也会有悬空引用：
    # 被取代的一代群体会保留旧成员列表作为历史记录，而在扫描完成前就已发布的群体
    # 会引用尚不存在的成员。因此，迁移需要回答的是某列的计数是否有所增加，
    # 这正是
    # :func:`referential_regressions` 所检查的。
    """Per column, how many values name an identity no declaring table holds.

    By value rather than by schema, because two of the ten sites a backtest address reaches
    are JSON documents and none of the four the 2026-09-14 run missed carries a foreign key.

    **Tokens, not rows.** A document contributes one count per broken *occurrence* inside
    it, so an address named twice counts twice. Per row it would contribute one whether one
    member dangled or forty, so a migration that broke thirty-nine more references inside a
    snapshot that already dangled would move no count at all - in the two columns this check
    exists to cover, and nowhere else. Occurrences rather than distinct addresses because
    both sides of the delta are counted the same way, and a repeated member in a snapshot is
    itself a reference that has to keep resolving.

    **The number is only meaningful as a delta.** A healthy registry dangles by design: a
    superseded population generation keeps its old member list as history, and a population
    published before its sweep finishes names members that do not exist yet. So the question
    a migration has to answer is whether a count went up, which is
    :func:`referential_regressions`.
    """
    known: set[str] = set()
    for owned in declared_identities(db).values():
        known |= owned
    declared = set(_DECLARING_COLUMNS)
    counts: dict[tuple[str, str], int] = {}
    for table in _tables(db):
        for column in _table_columns(db, table):
            if (table, column) in declared:
                continue
            dangling = 0
            for (value,) in _text_values(db, table, column):
                if len(value) == IDENTITY_WIDTH:
                    if _IDENTITY_TOKEN.fullmatch(value) and value not in known:
                        dangling += 1
                else:
                    dangling += sum(
                        1 for token in _IDENTITY_TOKEN.findall(value) if token not in known
                    )
            if dangling:
                counts[(table, column)] = dangling
    return counts


def referential_regressions(
    before: dict[tuple[str, str], int], after: dict[tuple[str, str], int]
) -> dict[tuple[str, str], tuple[int, int]]:
    # 中文说明
    # 以 ``{site: (before, after)}`` 的形式给出迁移后悬空引用增多的列。
    #
    # 结果为空表示之前可以解析的引用现在仍然都能解析。迁移必须保持这一点，
    # 而不要求悬空引用的绝对数量为零。
    """The columns that dangle more after than before, as ``{site: (before, after)}``.

    Empty means no reference that resolved before fails to resolve now. That, and not an
    absolute count of zero, is what a migration has to hold.
    """
    return {
        site: (before.get(site, 0), count)
        for site, count in after.items()
        if count > before.get(site, 0)
    }


@dataclass(frozen=True)
class Bijection:
    # 中文说明
    # ``backtest_runs`` 和 ``run_log/backtest/`` 对应的地址集合是否相同。
    """Whether ``backtest_runs`` and ``run_log/backtest/`` name the same set of addresses."""

    rows: int
    directories: int
    rows_without_directory: tuple[str, ...]
    directories_without_row: tuple[str, ...]

    @property
    def exact(self) -> bool:
        return not self.rows_without_directory and not self.directories_without_row


def directory_bijection(case_dir: Path | str, *, registry: Path | str | None = None) -> Bijection:
    # 中文说明
    # 从两个方向分别统计没有对应产物目录的行数，以及没有对应行的目录数。
    #
    # 只朝一个方向计数，正是 2026-09-15 的故障未被发现的原因：注册表
    # 通过了 ``integrity_check``，悬空成员数为零，但每个产物目录的名称
    # 都找不到对应的行。两边计数相等也表明原因是重命名，而非数据丢失，
    # 因此即使两项计数均为零，也要同时报告。
    """Count rows with no artifact directory and directories with no row, both ways.

    Counting one direction is what made the 2026-09-15 breakage invisible: the registries
    passed ``integrity_check`` with zero dangling members while every artifact directory sat
    under a name no row claimed. The symmetry of the two counts is also what said the cause
    was a rename and not data loss, so both numbers are reported even when both are zero.
    """
    root = Path(case_dir)
    db_path = Path(registry) if registry is not None else root / "run_log" / "registry.db"
    with open_readonly(db_path) as db:
        rows = registered_addresses(db)
    backtests = root / "run_log" / "backtest"
    directories = (
        {
            entry.name
            for entry in backtests.iterdir()
            if entry.is_dir() and not entry.name.startswith(".")
        }
        if backtests.exists()
        else set()
    )
    return Bijection(
        rows=len(rows),
        directories=len(directories),
        rows_without_directory=tuple(sorted(rows - directories)),
        directories_without_row=tuple(sorted(directories - rows)),
    )


def _text_values(db: sqlite3.Connection, table: str, column: str) -> list[tuple[str]]:
    # 中文说明
    # 返回一列中所有非 null 的字符串；如果无法读取该列，则返回空列表。
    """Every non-null string in one column, or nothing when the column cannot be read."""
    try:
        return [
            (row[0],)
            for row in db.execute(f'SELECT "{column}" FROM "{table}" WHERE "{column}" IS NOT NULL')
            if isinstance(row[0], str)
        ]
    except sqlite3.Error:
        return []


# --------------------------------------------------------------------------------------
# 规划换键
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Row:
    # 中文说明
    # ``backtest_runs`` 中的一行，包含其存储地址和根据该行计算出的地址。
    """One ``backtest_runs`` row, with the address it is stored under and the one it computes."""

    address: str
    computed: str
    prediction_hash: str
    created_at: str
    stage: str | None
    digests: dict[str, str]
    spec: dict

    @property
    def moved(self) -> bool:
        return self.computed != self.address


@dataclass(frozen=True)
class Merge:
    # 中文说明
    # 计算出同一地址的两行或多行，以及能否合并这些行。
    #
    # 能否合并完全取决于 ``proved``。只有当两行在当前哈希算法下具有相同的
    # 策略规格时，才会出现目标地址被占用的情况。对省略默认键的验证表明，策略规格未变，
    # 变的是哈希算法，因此目标地址已被占用应当意味着已有记录与另一条记录逐字节相同。
    # 如果事实并非如此，就有两个真正不同的结果对应同一地址，
    # 这需要审视哈希算法，不由本次迁移裁决。
    """Two or more rows computing one address, and whether they may be merged.

    ``proved`` is the whole gate. A target is occupied only when two rows carry the same
    spec under today's hasher, and the elision proof says the spec did not move and the
    hasher did, so an occupied target should mean the incumbent is a byte-identical twin.
    Where that is not true, two genuinely different results are claiming one address, which
    is a question about the hasher and not a case this migration decides.
    """

    target: str
    survivor: str
    retired: tuple[str, ...]
    proved: bool
    reason: str


@dataclass(frozen=True)
class RekeyPlan:
    # 中文说明
    # 换键会对一个注册表做哪些改动，以及是否允许执行。
    """What a re-key would do to one registry, and whether it may run at all."""

    case_study: str
    rows: int
    reachable: int
    # : 对每个迁移后保留且地址发生变化的行，记录其原地址 -> 该行计算出的地址
    mapping: dict[str, str]
    merges: tuple[Merge, ...]
    # : 无论用当前哈希算法还是用省略默认键之前的算法都无法得到的地址
    unexplained: tuple[str, ...]
    # : 换键将读取或写入、但已在当前注册表中充当其他类型标识符的地址，
    # : 既包括将腾出的旧地址，也包括将生成的新地址
    namespace_clashes: tuple[str, ...] = ()

    @property
    def moved(self) -> int:
        return self.rows - self.reachable

    @property
    def occupied(self) -> int:
        return len(self.merges)

    @property
    def refusals(self) -> tuple[str, ...]:
        # 中文说明
        # 当前注册表无法迁移的原因，每个不同的原因占一行。
        #
        # 按原因分组，不逐项列出碰撞：``sp500_equity_option_analytics`` 因同一原因被拒绝
        # 134 次，``us_firm_characteristics`` 被拒绝 81 次。215 行相同的信息
        # 会淹没那个拒绝原因可能不同的注册表。
        """Why this registry cannot be migrated, one line per distinct reason.

        Grouped rather than listed per collision: ``sp500_equity_option_analytics`` refuses
        134 times for one reason and ``us_firm_characteristics`` 81 times, and 215 identical
        lines bury the one registry whose refusal might be different.
        """
        by_reason: dict[str, list[str]] = {}
        for merge in self.merges:
            if not merge.proved:
                by_reason.setdefault(merge.reason, []).append(merge.target)
        reasons = [
            f"{len(targets)} collisions refused, {reason}, first at "
            f"{', '.join(sorted(targets)[:2])}"
            for reason, targets in sorted(by_reason.items())
        ]
        if self.unexplained:
            reasons.append(
                f"{len(self.unexplained)} rows are stored at an address neither today's hasher "
                f"nor the pre-elision one computes, first {self.unexplained[0]}"
            )
        if self.namespace_clashes:
            reasons.append(
                f"{len(self.namespace_clashes)} addresses the re-key would move from or onto "
                f"are already an identity of another kind here, first "
                f"{self.namespace_clashes[0]}"
            )
        return tuple(reasons)

    @property
    def skipped(self) -> bool:
        # 中文说明
        # 只要有一项被拒绝，就跳过整个注册表，不做部分迁移。
        """A registry with any refusal is skipped whole, not migrated in part."""
        return bool(self.refusals)


def pre_elision_hash(prediction_hash: str, spec: dict) -> str:
    # 中文说明
    # 取引擎默认值的键仍参与哈希计算时，根据 *spec* 算出的地址。
    #
    # ``_DEFAULT_ELIDED_CONFIG_KEYS`` 只会移除取值等于引擎默认值的键，
    # 因此只需把被移除的那些键加回当前参与哈希计算的数据，就能还原修复前的输入。
    # 用这种方法对地址发生变化的 6,841 行重新计算哈希，全部 6,841 行都重现了原先存储的地址，
    # 这表明策略规格未变，变的是哈希算法。
    """The address *spec* computed before the engine-default keys stopped being hashed.

    ``_DEFAULT_ELIDED_CONFIG_KEYS`` only ever removes keys whose value equals the engine
    default, so the pre-fix view is today's view with exactly those keys put back. Re-hashing
    the 6,841 moved rows this way reproduces the stored address for 6,841 of them, which is
    what says the spec did not move and the hasher did.
    """
    hashable = _hashable_strategy_spec(spec)
    stored_config = spec.get("backtest_config")
    hashable_config = hashable.get("backtest_config")
    if isinstance(stored_config, dict) and isinstance(hashable_config, dict):
        for (section, key), default in _DEFAULT_ELIDED_CONFIG_KEYS:
            block = stored_config.get(section)
            if isinstance(block, dict) and key in block and _is_engine_default(block[key], default):
                hashable_config.setdefault(section, {})[key] = block[key]
    return backtest_hash_from_hashable(
        prediction_hash, hashable, identity_version=spec.get("identity_version")
    )


def read_rows(db: sqlite3.Connection) -> list[Row]:
    # 中文说明
    # 返回 ``backtest_runs`` 的每一行，以及按当前算法根据该行保存的策略规格算出的地址。
    """Every ``backtest_runs`` row, with the address its own stored spec computes today."""
    db.row_factory = sqlite3.Row
    rows: list[Row] = []
    for record in db.execute(
        "SELECT backtest_hash, prediction_hash, spec_json, stage, created_at, "
        "artifact_digests_json FROM backtest_runs"
    ):
        spec = json.loads(record["spec_json"]) if record["spec_json"] else {}
        digests = (
            json.loads(record["artifact_digests_json"]) if record["artifact_digests_json"] else {}
        )
        rows.append(
            Row(
                address=record["backtest_hash"],
                computed=backtest_hash_from_parts(record["prediction_hash"], spec),
                prediction_hash=record["prediction_hash"],
                created_at=record["created_at"],
                stage=record["stage"],
                digests=digests,
                spec=spec,
            )
        )
    return rows


def _frames_agree(left: Path, right: Path) -> bool | None:
    # 中文说明
    # 判断两个产物文件中的数值是否相同。无法读取时返回 ``None``。
    #
    # 不能只比较数值：null 始终作为 null 比较，不能当作数字。
    #
    # 这里不宜按字节比较。在 ``us_firm_characteristics`` 中，81 对发生碰撞的记录里，
    # 有 47 对仅在浮点数的最后一个比特上存在差异。110 个值中有 4 个出现了
    # 0.05365977120707852 与 ...854 这样的差别，因为浮点数求和的结果会随归约顺序
    # 而变化。这是同一结果写了两次，按摘要比较却会判定为两个不同结果。
    # 非数值列仍须完全匹配：无论权重有多接近，只要证券代码或时间戳不同，
    # 就属于不同的运行。
    """Whether two artifact files hold the same numbers. ``None`` when they cannot be read.

    Not by value alone: a null is compared as a null and never as a number.

    Bytes are the wrong unit here. In ``us_firm_characteristics`` 47 of the 81 colliding
    pairs differ only in the last bit of a float - 0.05365977120707852 against ...854, on 4
    of 110 values - because a float sum lands differently depending on the order it is
    reduced in. That is the same result written twice, and a digest comparison calls it two
    results. Non-numeric columns still have to match exactly: a different symbol or a
    different timestamp is a different run, however close the weights are.
    """
    try:
        import polars as pl

        first, second = pl.read_parquet(left), pl.read_parquet(right)
    except Exception:
        return None
    if first.schema != second.schema or first.height != second.height:
        return False
    for column, dtype in first.schema.items():
        a, b = first[column], second[column]
        if dtype.is_float():
            # 先单独检查 null。`null - 0.49` 的结果是 null，`null > tolerance` 的结果也是
            # null，而 `.any()` 会跳过 null，因此仅做容差检查会把一边缺值、
            # 另一边有值判为一致，漏掉最明显的差异。
            missing = a.is_null()
            if not missing.equals(b.is_null()):
                return False
            gap = (a - b).abs()
            tolerance = _ARTIFACT_ATOL + _ARTIFACT_RTOL * b.abs()
            # 比较结果恰好只在两边都为 null 的位置上为 null，而上方的检查已确认这些位置一致。
            # 其余位置的比较结果都能判定是否一致。
            if bool((gap > tolerance).fill_null(False).any()):
                return False
        elif not a.equals(b):
            return False
    return True


def _artifacts_agree(members: list[Row], artifact_root: Path) -> tuple[bool, str]:
    # 中文说明
    # 按实际值而非摘要，比较每个成员记录的每一项产物。
    """Compare every recorded artifact of every member by value, not by digest."""
    first = members[0]
    for name in sorted(first.digests):
        reference = artifact_root / first.address / name
        for member in members[1:]:
            verdict = _frames_agree(reference, artifact_root / member.address / name)
            if verdict is None:
                return False, f"the colliding rows hold different artifacts ({name} unreadable)"
            if not verdict:
                return False, f"the colliding rows hold different numbers in {name}"
    return True, ""


def prove_merge(members: list[Row], *, artifact_root: Path | None = None) -> tuple[bool, str]:
    # 中文说明
    # 判断这些行是否是在两个地址下保存的同一结果。
    #
    # 两个相互独立的相等条件必须同时满足，两项都要比较完整内容，不能只数键的个数。
    # ``us_firm_characteristics`` 记录两个产物摘要，而其他注册表记录六个，
    # 因此，假定有六个摘要的检查会让前者未经实际验证便通过。
    #
    # 摘要完全一致即可确认结果相同。如果摘要不同且提供了 *artifact_root*，就按文件中的实际值
    # 进行比较，因为仅凭摘要无法区分一个比特的浮点噪声和真正不同的结果，
    # 而在这九个注册表中，两种情况都出现过。如果没有提供 *artifact_root*，摘要不同就拒绝合并。
    # 这是保守的判定方式，也是调用方未提供产物目录树时得到的结果。
    """Whether these rows are the same result under two addresses.

    Two independent equalities, both required, and both compared whole rather than by a
    count of keys: ``us_firm_characteristics`` records two artifact digests where the other
    registries record six, so a check that asserted six would pass it vacuously.

    Identical digests settle it. When they differ and *artifact_root* is given, the files are
    compared by value, because a digest cannot tell one-bit float noise from a different
    result and both appear in the nine. Without *artifact_root* a digest difference refuses,
    which is the conservative reading and what a caller with no artifact tree gets.
    """
    first = members[0]
    if not first.digests or any(not member.digests for member in members):
        return False, "a row in the collision records no artifact digests"
    if any(set(member.digests) != set(first.digests) for member in members):
        return False, "the colliding rows record different artifact names"
    reference = _hashable_strategy_spec(first.spec)
    if any(_hashable_strategy_spec(member.spec) != reference for member in members[1:]):
        return False, "the colliding rows hold different specs after the elided keys are stripped"
    if any(member.digests != first.digests for member in members):
        if artifact_root is None:
            return False, "the colliding rows hold different artifacts"
        agree, reason = _artifacts_agree(members, artifact_root)
        if not agree:
            return False, reason
    return True, ""


def _touched_addresses(mapping: Mapping[str, str], merges: Iterable[Merge]) -> set[str]:
    # 中文说明
    # 换键时读取或写入的所有地址，包括改写前后的地址。
    """Every address the re-key reads from or writes to, both sides of the rewrite."""
    touched = set(mapping) | set(mapping.values())
    for merge in merges:
        if merge.proved:
            touched.add(merge.target)
            touched.update(merge.retired)
    return touched


def plan_backtest_rekey(case_dir: Path | str, *, registry: Path | str | None = None) -> RekeyPlan:
    # 中文说明
    # 对每一行分类，逐一验证每起碰撞能否合并，验证不通过就拒绝合并。整个过程不写入数据。
    #
    # 发生碰撞时，保留 ``created_at`` 最早的行，因为
    # ``candidate_set_members``、``official_population_members`` 和各引用表都已经指向这一行，
    # 而且已发布的结果也可追溯到这一行的 ``notebook`` 和 ``git_commit``。
    # 要保留的行并不固定在碰撞的某一侧。在
    # ``nasdaq100_microstructure`` 的 106 对记录中，全部 106 对都是较晚的那行已占据目标地址；
    # 而在此处拒绝迁移的两个注册表中，占据目标地址的都是较早的那行。因此，
    # 保留规则只看 ``created_at``，与行恰好存放在哪个地址无关。
    #
    # 如果换键的*源地址*或*目标地址*已经是其他类型的标识符，就拒绝迁移整个
    # 注册表。``official_population_members.member_hash`` 可以保存多种类型的标识符：
    # 在 ``etfs``、``nasdaq100_microstructure`` 和
    # ``us_firm_characteristics`` 中，它保存预测哈希；在 ``crypto_perps_funding`` 中，它同时保存 4,882 个回测地址和 777 个预测哈希。
    # 换键通过匹配已存储的值来改写引用位置，
    # 即 ``SET col = new WHERE col = old``。
    #
    # 源地址与目标地址都要检查，两者冲突时的后果不同。如果*腾出的地址*同时也是
    # 预测哈希，错误就会悄然发生：改写会把一个预测引用变成
    # 回测引用，下游流程无从察觉。如果*新生成的地址*同时也是
    # 预测哈希，两类标识符就会共用一个值，导致下次迁移时
    # 读到的是别名，无法确定实际引用。
    #
    # 目前，这九个注册表中用于声明其他标识符的六个命名空间均与回测地址互不重叠，
    # 源地址与目标地址都没有冲突。这里每次运行都会重新检查，因为
    # 换键会生成上次扫描时尚不存在的地址，而且有两条流程正在写入这些注册表。
    """Classify every row, and prove or refuse every collision. Writes nothing.

    The survivor of a collision is the earliest ``created_at`` row: it is the one
    ``candidate_set_members``, ``official_population_members`` and the reference tables
    already point at, and the one whose ``notebook`` and ``git_commit`` the published
    results trace to. Which side of the collision it sits on is not fixed - in
    ``nasdaq100_microstructure`` the row already at the target address is the later one in
    106 of 106 pairs, and in the two registries this refuses it is the earlier one - so the
    rule is stated over ``created_at`` and never over which address a row happens to hold.

    An address the re-key would move *from* or *onto* that is already an identity of some
    other kind refuses the registry. ``official_population_members.member_hash`` is
    polymorphic - it holds prediction hashes in ``etfs``, ``nasdaq100_microstructure`` and
    ``us_firm_characteristics``, and 4,882 backtest addresses beside 777 prediction hashes
    in ``crypto_perps_funding`` - and a re-key rewrites a reference site by matching the
    stored value, ``SET col = new WHERE col = old``.

    Both sides are checked, and they fail differently. A *vacated* address that is also a
    prediction hash is the silent one: the rewrite converts a prediction reference into a
    backtest reference and nothing downstream can tell. A *minted* address that is also a
    prediction hash leaves two kinds of identity sharing one value, so the next migration
    reads an alias rather than a reference.

    All six declaring namespaces are disjoint from backtest addresses in the nine registries
    today and neither side clashes. This measures it per run rather than carrying that
    forward: the re-key mints addresses that did not exist when the scan ran, and two lanes
    write these registries live.
    """
    root = Path(case_dir)
    db_path = Path(registry) if registry is not None else root / "run_log" / "registry.db"
    with open_readonly(db_path) as db:
        rows = read_rows(db)
        owned = declared_identities(db)
    foreign = set().union(
        *(taken for table, taken in owned.items() if table != "backtest_runs"), set()
    )

    unexplained = tuple(
        sorted(
            row.address
            for row in rows
            if row.moved and pre_elision_hash(row.prediction_hash, row.spec) != row.address
        )
    )

    by_target: dict[str, list[Row]] = {}
    for row in rows:
        by_target.setdefault(row.computed, []).append(row)

    mapping: dict[str, str] = {}
    merges: list[Merge] = []
    for target, members in sorted(by_target.items()):
        if len(members) == 1:
            row = members[0]
            if row.moved:
                mapping[row.address] = target
            continue
        ordered = sorted(members, key=lambda member: (member.created_at, member.address))
        survivor, retired = ordered[0], ordered[1:]
        proved, reason = prove_merge(ordered, artifact_root=root / "run_log" / "backtest")
        merges.append(
            Merge(
                target=target,
                survivor=survivor.address,
                retired=tuple(member.address for member in retired),
                proved=proved,
                reason=reason,
            )
        )
        if proved and survivor.address != target:
            mapping[survivor.address] = target

    return RekeyPlan(
        case_study=root.name,
        rows=len(rows),
        reachable=sum(1 for row in rows if not row.moved),
        mapping=mapping,
        merges=tuple(merges),
        unexplained=unexplained,
        namespace_clashes=tuple(sorted(_touched_addresses(mapping, merges) & foreign)),
    )
