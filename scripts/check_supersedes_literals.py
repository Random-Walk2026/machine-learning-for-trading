#!/usr/bin/env python3
# 中文说明
# 检查已提交的每个 supersedes 字面量是否仍指向现行代次。
#
# 笔记本发布正式总体后，如果更改了训练标识，就必须指明要替代的快照，否则 ``OfficialPopulation.create`` 会拒绝写入。这个哈希值写在已提交的源码中，因此，只要注册表中的最新代次发生变化，而字面量没有随之更新，它就会过时。重置、重新拟合或其他人推进运行链，都可能导致这种情况。
#
# **生产链运行前的任何试运行都无法发现这个问题。** 预览根本不会解析 supersedes 哈希：对于 ``canonical`` 以外的任何层级，``supersedes_for_run`` 都返回 ``None``。这项保护是合理的：预览会随工作区一同丢弃，没有需要延续的谱系，``run_model_population`` 也会拒绝携带哈希的预览。因此，通过冒烟测试并不能说明字面量有效。2026-09-06，十二个 ``sp500_options`` 笔记本通过了冒烟测试，十五分钟后，其中三个却因十一个过时的字面量在实际运行链中失败。
#
# CI 也查不出这个问题，因此除了测试，还需要这个脚本：Git 会忽略 ``run_log/``，也不跟踪任何注册表，检出的代码没有可供核对的记录。这个脚本在注册表所在的环境中运行，时机是运行链进入队列之前。
#
# **以哈希而非总体名称为查找键，是有意为之。** 只有部分笔记本用 ``POPULATION_NAME or "a-literal"`` 构造名称，其余笔记本使用基于标签集的 f 字符串或模块常量。按名称扫描无法静态读取这些名称，会跳过它们并报告通过。在编写本脚本所针对的源码集中，这意味着 17 个字面量漏查了 8 个，6 个过时的字面量中就漏了 3 个。在 ``official_populations`` 中查找声明的哈希，再根据该哈希所属的名称解析谱系，就能查全。不要为了简化代码而改回按名称查找。
#
# **检查两类谱系，读取所有声明名称。** 脚本会在 ``official_populations`` 和 ``candidate_set_names`` 中查找哈希。这两张表的结构和解析规则相同：如果声明的哈希指向最新一代或它所替代的上一代，``candidate_set_supersedes`` 就会提供该哈希，``population_supersedes`` 也是如此。脚本还会读取每个 ``SUPERSEDES_*`` 常量，而非只读清单上的两个：源码集中有 24 个不同的名称，其中候选集常量的值是以集合名称为键的 ``dict``，而非字符串。
#
# **真正会让一次拟合白费的是缺失的声明**，任何字面量检查都看不到它。``us_equities_panel/06_linear`` 带着 ``SUPERSEDES_SETS = {}`` 运行。由于没有可分类的条目，所有字面量检查都通过了。经过 78 分钟的冷启动拟合，64 种配置累计登记了 19.2 h 的拟合时间，最终却在注册时被拒绝：``a changed candidate set named
# 'us-equities-fwd-ret-1d-linear-v1' must explicitly supersedes 454f73021f33``。因此，除了逐个检查字面量，还要逐个检查现行代次：如果候选集已有最新一代，而案例研究中没有任何声明通过名称或哈希指明它，脚本就会报告该候选集，并给出应粘贴的哈希。
#
# 这里的判断条件是检查时是否已有最新一代，而非源码中是否出现了某个名称。在有代次可供替代之前，不作声明才是正确的：如果首个版本声称要替代已有版本，``create`` 会拒绝它。因此，按源码中的名称判断，会让 ``06_linear`` 在原本正确的那次运行中检查失败。默认只报告缺失的声明，仅在启用 ``--require-declarations`` 时才将其视为致命错误，因为声明是在启动时在工作树中解析的，无须在运行前提交：``main`` 上的笔记本预期只指明它已经替代的代次。
#
# 用法::
#
#     python scripts/check_supersedes_literals.py                    # 检查所有案例研究
#     python scripts/check_supersedes_literals.py --case-study etfs  # 检查一个案例研究
#     python scripts/check_supersedes_literals.py --json             # 输出机器可读格式
#     python scripts/check_supersedes_literals.py --case-study etfs --require-declarations
#
# **落后一代的字面量应判为拒绝，不能判为通过。** 当声明的哈希指向最新一代，或指向最新一代替代的上一代时，解析器都会提供该哈希。第二个分支曾使脚本报告“live：指向 X 的最新一代所替代的代次，重新运行会解析到最新一代”。这种解读只适用于成员不变的重跑，其他运行一概不适用：``create`` 只接受最新一代，因此，成员发生变化的运行会在冻结时被拒绝。2026-09-11，脚本判定为有效的 25 个字面量中，有 19 个属于这种情况，包括 ``us_equities_panel/06_linear`` 中刚耗费了 78 分钟冷启动拟合的那两个。``tests/test_supersedes_declares_intent.py`` 已通过 ``OfficialPopulation.create`` 和 ``CandidateSet.create`` 端到端复现了这一结果。现在，这些字面量会被标记为 ``behind``，与 ``stale`` 一样会导致拒绝。
#
# **脚本给出的修复值是 ``"live"``，绝不会是当前哈希。** 粘贴最新一代的哈希，只在冻结该谱系的程序下次发布前有效。自 #944 以来，这些字面量一直在重复这个循环。``SUPERSEDES_LIVE`` 指明的是谱系，不写死其中某一代的哈希，运行时才根据注册表解析。因此，携带它的声明会被标记为 ``intent``，也不再有会过时的值。在读者全新克隆的仓库中，这样写同样正确：其中还没有任何代次，解析器不会传出哈希。
#
# **过时的字面量何时会造成损失、何时不会，决定了脚本应拒绝哪些情况。** ``OfficialPopulation.create`` 只在成员列表发生变化时才读取声明的前代。成员不变时，重跑会按成员匹配，直接返回已发布的总体，根本不会读取该声明。因此，过时的字面量是潜在故障，不一定会导致失败。只有成员发生变化的运行才会触发故障，而这恰恰是将运行链加入队列所要执行的重新拟合，等到被拒绝时，拟合成本已经付出。因此，脚本会拒绝运行，而非仅发出警告，也允许通过专用选项豁免这项拒绝。
#
# 如果字面量已经失效或落后一代，因而在冻结时被拒绝，并且注册表能指出它本应指向的最新一代，退出状态就是 1。对于 `unresolved`，即哈希不属于任何谱系，且不执行笔记本就无法读取其总体名称，脚本只报告，绝不阻断运行：在这种情况下拒绝运行，就等于把无法确定的事当作定论。对于磁盘上没有注册表的案例研究，脚本也只报告，不判为失败；读者克隆的仓库就属于这种情况。如果已知本次运行的成员不变，``--allow-stale-supersedes`` 可豁免这项拒绝。
"""Every committed supersedes literal still names a live generation.

A notebook that has published an official population and then moved a training identity has
to name the snapshot it replaces, or ``OfficialPopulation.create`` refuses the write. That
hash is committed source, so it goes stale whenever the registry tip moves without the
literal moving with it - a reset, a refit, a chain someone else advanced.

**Nothing that runs before a production chain can catch that.** A preview never resolves a
supersedes hash at all: ``supersedes_for_run`` returns ``None`` for any tier but
``canonical``, and that guard is correct - a preview is discarded with its workspace, has no
lineage to extend, and ``run_model_population`` refuses one that carries a hash. So a smoke
pass says nothing about the literals, and on 2026-09-06 twelve ``sp500_options`` notebooks
passed smoke and three failed the real chain fifteen minutes later on eleven stale literals.

CI cannot catch it either, and that is why this is a script rather than only a test:
``run_log/`` is gitignored and no registry is tracked, so a checkout has nothing to check
against. This runs where the registries live, before a chain is queued.

**It is keyed on the hash, not on the population name, and that is not incidental.** Only
some notebooks build their name as ``POPULATION_NAME or "a-literal"``; the rest use an
f-string over the label set or a module constant. A name-keyed scan cannot read those
statically - it skips them and reports green, which on the corpus this was written against
meant missing 8 of 17 literals including 3 of the 6 stale ones. Looking the declared hash up
in ``official_populations`` and resolving the lineage of whatever name owns it reads all of
them. Do not simplify this back to a name lookup.

**Two lineages, and every declaration name.** A hash is looked up in ``official_populations``
and in ``candidate_set_names``, which have the same shape and the same resolver rule -
``candidate_set_supersedes`` offers a declared hash when it is the head or what the head
replaced, exactly as ``population_supersedes`` does. And every ``SUPERSEDES_*`` constant is
read, not a list of two: the corpus holds 24 distinct names, and the candidate-set ones hold a
``dict`` keyed by set name rather than a string.

**The declaration that is ABSENT is the one that costs a fit**, and no literal check can see
it. ``us_equities_panel/06_linear`` ran with ``SUPERSEDES_SETS = {}`` - nothing to classify, so
every literal passed - and was refused at registration after 78 minutes of cold fit and 19.2 h
of registered fit over 64 configs: ``a changed candidate set named
'us-equities-fwd-ret-1d-linear-v1' must explicitly supersedes 454f73021f33``. So the check runs
per LIVE GENERATION as well as per literal: a candidate set with a head that no declaration in
the case study names, by name or by hash, is reported with the hash to paste.

The condition there is a head existing at check time, never a name appearing in source.
Declaring nothing is correct until a generation exists to supersede - ``create`` refuses a
first version that claims to replace one - so a rule keyed on the source would have failed
``06_linear`` on the run where it was right. Reported by default and fatal only under
``--require-declarations``, because the declaration is resolved in the worktree at launch
rather than committed ahead of the run: a notebook on ``main`` is expected to name only what
it has already replaced.

Usage::

    python scripts/check_supersedes_literals.py                    # every case study
    python scripts/check_supersedes_literals.py --case-study etfs  # one
    python scripts/check_supersedes_literals.py --json             # machine-readable
    python scripts/check_supersedes_literals.py --case-study etfs --require-declarations

**A literal one generation behind is a refusal, not a pass.** The resolvers offer a declared
hash when it is the tip OR when it is what the tip replaced, and the second arm made this script
report "live: names what the tip of X replaced; a re-run resolves to it". That reading is true of
an unchanged re-run and false of every other run: ``create`` accepts the tip and nothing else,
so the run whose membership MOVES is refused at the freeze. On 2026-09-11 that was 19 of the 25
literals this script called live, including the two in ``us_equities_panel/06_linear`` that had
just cost 78 minutes of cold fitting - reproduced end to end against ``OfficialPopulation.create``
and ``CandidateSet.create`` in ``tests/test_supersedes_declares_intent.py``. They are reported
``behind`` and refuse exactly as ``stale`` does.

**The repair this prints is ``"live"``, never the current hash.** Pasting the tip is correct
until the next publish of whatever freezes that lineage, which is the loop these literals have
been in since #944. ``SUPERSEDES_LIVE`` names the lineage rather than quoting a generation of it
and is resolved against the registry at run time, so a declaration that carries it is reported
``intent`` and has nothing left to go stale - and it is right on a reader's clean clone, where
there is no generation and the resolvers withhold it.

**What a stale literal does and does not cost, because the difference decides what this
refuses.** ``OfficialPopulation.create`` reads the declared predecessor only when the member
list has moved: an unchanged re-run matches on members and returns the published population
without ever looking at it. So a stale literal is a latent fault, not a certain failure - it
fires on the run whose membership changes, which is the refit a chain is queued for, and
which is exactly the run that has already paid for its fit by the time it is refused. That
is why this refuses rather than warns, and why the refusal is waivable by name.

Exit status is 1 when a literal is refused at the freeze - dead, or one generation behind -
AND the registry can name the head it should have named. `unresolved` - the hash is in no lineage and the notebook's population name cannot be
read without executing it - is reported and never blocks: refusing there would be the check
asserting knowledge it does not have. A case study with no registry on disk is reported and
does not fail either; that is a reader's clone. ``--allow-stale-supersedes`` waives the
refusal for a run whose membership is known to be unchanged.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sqlite3
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from case_studies.research.population import SUPERSEDES_LIVE  # noqa: E402
from case_studies.utils.registry.store import current_causal_identities  # noqa: E402
from scripts.registry_store_root import registry_store_root  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]

# 用抽象语法树（AST）读取声明，不用模式匹配。正则表达式必须猜测类型注解和引号的写法，而已提交的源码中两者都有变化：`cme_futures/09_dl_lstm.py` 使用 `str | None` 注解，`fx_pairs/11_causal_dml.py` 则用圆括号包住 JSON，分两行书写。模式只要漏掉其中一种写法，就会把声明视为缺失，什么也不报告。这样一来，脚本原本要防止的漏报，反而出现在脚本自身。
_POPULATION_NAME = "SUPERSEDES_POPULATION"
_CAUSAL_NAME = "SUPERSEDES_CAUSAL"
_SUPERSEDES_PREFIX = "SUPERSEDES"

# 读取每个 `SUPERSEDES_*` 常量，不限于最初在这里列出的两个。已提交的源码使用了 24 个不同的名称，包括 `SUPERSEDES_SETS`、`SUPERSEDES_CANDIDATE_SETS`、`SUPERSEDES_MODEL_POPULATION`、`SUPERSEDES_COST_BACKTESTS` 及另外 20 个。正因为只读取其中两个，`us_equities_panel` 才会在 2026-09-11 报告“已声明 0 个字面量，过时 0 个”，尽管 `06_linear.py:124` 声明了两个有效的字面量。按前缀匹配，无须维护名称清单，第 25 个名称一写入就能被识别。
#
# 只有一条谱系时，值为字符串；同一笔记本冻结多条谱系时，值为 `dict[name, hash]`。字典不属于 `ast.Constant`，所以旧的读取逻辑会跳过源码集中所有取值为字典的声明，无论它们叫什么。


def _declared_literals(source: str) -> dict[str, str | dict[str, str]]:
    # 中文说明
    # 获取赋给每个 ``SUPERSEDES*`` 名称的值，适用于各种赋值形式。
    """The value assigned to each ``SUPERSEDES*`` name, whatever the assignment shape."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return {}
    found: dict[str, str | dict[str, str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.AnnAssign):
            targets = [node.target]
        elif isinstance(node, ast.Assign):
            targets = node.targets
        else:
            continue
        for target in targets:
            if not isinstance(target, ast.Name) or not target.id.startswith(_SUPERSEDES_PREFIX):
                continue
            try:
                value = ast.literal_eval(node.value)
            except (ValueError, SyntaxError):
                # 该值在运行时构造，此处无法读取。调用方会如实报告，不作猜测，`_population_name` 的处理方式相同。
                continue
            if isinstance(value, str) or (
                isinstance(value, dict)
                and all(isinstance(k, str) and isinstance(v, str) for k, v in value.items())
            ):
                found[target.id] = value
    return found


def _declared_pairs(value: str | dict[str, str]) -> list[tuple[str | None, str]]:
    # 中文说明
    # 声明对应的 ``(lineage name, hash)``，其中字典直接给出各条谱系的名称。
    """``(lineage name, hash)`` for a declaration, where a dict states its own names."""
    if isinstance(value, dict):
        return [(name, h) for name, h in value.items() if h]
    return [(None, value)] if value else []


# 脚本可能给出的所有判定结果。只在一处定义，因为源码扫描原先另存了一份允许状态清单，两者后来失去同步：#944 新增了 `undeclared`，却一直没有同步到测试中。没有注册表时测试会跳过，因此 CI 的设计使它无法发现这种偏差，而在唯一实际运行扫描的机器上，断言检查的仍是两个发布版本之前的状态集合。
STATUSES = (
    "live",  # 声明指向最新一代，重新拟合后发布的新一代将替代它
    "intent",  # SUPERSEDES_LIVE：声明指明谱系，具体代次通过查找确定
    "behind",  # 指向最新一代所替代的上一代，成员变更时会被拒绝
    "stale",  # 谱系已有代次，但声明未指向其中任何一代，会被拒绝
    "superseded",  # 仅适用于因果标识：该标识已不是当前标识，原样重跑时允许保留它。
    "undeclared",  # 案例研究中没有任何声明指向的现行代次
    "unresolved",  # 不属于任何谱系，此处无法判断是已经失效，还是尚待首次发布
    "forked",  # 有两代都未被替代，没有依据判定哪一代有效
    "no-registry",  # 读者克隆的仓库
)


@dataclass
class Finding:
    case_study: str
    notebook: str
    declared: str
    status: str
    detail: str
    parameter: str = _POPULATION_NAME
    # 能够确定时，应粘贴的值为最新一代的哈希；如果确实是第一代，则为 ""。None 表示无法确定，作者需要自行核查。
    remedy: str | None = None
    # 按标签声明因果哈希时，该哈希对应的标签。修复时必须只替换映射中该标签对应的条目，
    # 不能替换整个声明：如果笔记本针对多个标签进行拟合，`supersedes_for` 会拒绝
    # 单独传入的哈希值。
    label: str | None = None

    @property
    def refused_at_the_freeze(self) -> bool:
        # 中文说明
        # 当本次运行改变成员时，``create`` 是否会拒绝这条声明。
        #
        # 有两种状态会导致拒绝。正因为只检查 ``stale``，源码集中 25 个被判为 ``live`` 的字面量里，有 19 个被误报为通过，而这 19 个实际上都会被拒绝。常见的是 ``behind``：字面量指向最新一代所替代的上一代，解析器会提供这个哈希，但 ``create`` 随后会拒绝它，因为它只接受最新一代。
        """Whether ``create`` refuses this declaration on the run that moves its members.

        Two statuses do, and reading only ``stale`` is how 19 of the corpus's 25 ``live``
        verdicts were reported green while every one of them was a refusal. ``behind`` is the
        common one: the literal names the generation the tip replaced, which the resolver offers
        and ``create`` then rejects because it accepts the tip and nothing else.
        """
        return self.status in ("stale", "behind")


def _intent_finding(case_study: str, notebook: str, parameter: str, name: str | None) -> Finding:
    # 中文说明
    # 指明现行代次、不写死哈希的声明。
    #
    # 这里没有要分类的哈希，也没有会过时的值。脚本仍会报告这种声明，因为如果一个名称在输出中完全没有出现，看起来就像从未有人声明过它，而本脚本的目的正是让缺失的声明显现出来。
    """A declaration that names the live generation instead of quoting a hash.

    Nothing to classify and nothing that can decay. It is reported rather than dropped because
    a name that appears nowhere in the output reads as a name nobody declared, which is the
    absence this script exists to make visible.
    """
    return Finding(
        case_study,
        notebook,
        SUPERSEDES_LIVE,
        "intent",
        f"names the live generation of {name!r} rather than a hash; nothing here goes stale"
        if name
        else "names the live generation of whatever lineage this notebook publishes under, "
        "rather than a hash; nothing here goes stale",
        parameter,
        label=name,
    )


_POPULATION_NAME_ASSIGN = re.compile(
    r'^population_name\s*=\s*POPULATION_NAME\s*or\s*"([^"]+)"', re.M
)


def _population_name(source: str) -> str | None:
    # 中文说明
    # 如果笔记本用字面量给出了默认总体名称，则读取该名称。
    #
    # 这里有意只处理部分写法。大多数笔记本写作 `POPULATION_NAME or "a-literal"`，但有些使用基于标签集的 f 字符串或模块常量构造名称，不执行笔记本就无法读取。调用方必须把 `None` 理解为“未知”，绝不能理解为“不存在任何代次”。正是后一种误读，让按名称扫描悄无声息地漏掉了三分之一的源码。
    """The default population name, where the notebook states one as a literal.

    Deliberately partial. Most notebooks write `POPULATION_NAME or "a-literal"`, but some
    build the name from an f-string over the label set or a module constant, and those
    cannot be read without executing the notebook. A caller must treat `None` as "unknown",
    never as "no generation exists" - reading it that way is how a name-keyed scan silently
    skips a third of the corpus.
    """
    match = _POPULATION_NAME_ASSIGN.search(source)
    return match.group(1) if match else None


def _registry_for(case_study: str, artifacts_root: Path) -> Path:
    return artifacts_root / case_study / "run_log" / "registry.db"


# 声明的哈希可能位于这两张谱系表中的任意一张。两张表的结构相同，都记录名称、哈希及其所替代的哈希。`candidate_set_supersedes` 对候选集的判断，与 `population_supersedes` 对总体的判断一致：如果声明的哈希指向最新一代或它所替代的上一代，就提供该哈希，否则不传出（`case_studies/research/comparison.py:112-123`）。因此，两者共用同一个分类器，唯一区别在于读取哪张表。
_LINEAGES: tuple[tuple[str, str], ...] = (
    ("official_populations", "population_hash"),
    ("candidate_set_names", "set_hash"),
)


def _current_generation(
    db: sqlite3.Connection,
    name: str,
    *,
    table: str = "official_populations",
    hash_column: str = "population_hash",
) -> tuple[str, str | None] | None:
    # 中文说明
    # *name* 名下当前生效的快照，即没有被其他快照替代的那个快照。
    #
    # 规则与 ``OfficialPopulation.one`` 和 ``CandidateSet.one`` 相同。如果出现分叉，即有两个快照都未被替代，就没有依据在二者之间作出选择，因此直接报告分叉。
    """The snapshot in force under *name*: the one nothing supersedes.

    The same rule as ``OfficialPopulation.one`` and ``CandidateSet.one``. A fork - two
    snapshots nothing supersedes - has no defensible answer and is reported rather than
    picked between.
    """
    rows = db.execute(
        f"SELECT {hash_column}, supersedes_hash FROM {table} WHERE name = ?",  # noqa: S608
        (name,),
    ).fetchall()
    if not rows:
        return None
    superseded = {row[1] for row in rows if row[1] is not None}
    heads = [row for row in rows if row[0] not in superseded]
    if len(heads) != 1:
        raise ValueError(f"{len(heads)} current snapshots among {len(rows)} under {name!r}")
    return heads[0]


def _owning_lineage(db: sqlite3.Connection, declared: str) -> tuple[str, str, str] | None:
    # 中文说明
    # 包含 *declared* 的谱系所对应的 ``(table, hash column, name)``。
    #
    # 整个脚本都遵循按哈希而非名称查找的规则：声明的变量名无法说明它属于哪条谱系。在已提交的源码中，同一文件使用两个不同的 ``SUPERSEDES_*`` 名称分别声明总体哈希和候选集哈希。
    """``(table, hash column, name)`` for whichever lineage holds *declared*.

    Keyed on the hash rather than the name, which is the rule this whole script is built on:
    the declaration's variable name does not say which lineage it belongs to, and on the
    committed corpus the same file declares a population hash and a candidate-set hash under
    two different ``SUPERSEDES_*`` names.
    """
    for table, hash_column in _LINEAGES:
        try:
            row = db.execute(
                f"SELECT name FROM {table} WHERE {hash_column} = ?",  # noqa: S608
                (declared,),
            ).fetchone()
        except sqlite3.OperationalError as exc:
            if "no such table" not in str(exc):
                raise
            continue
        if row is not None:
            return table, hash_column, row[0]
    return None


def _declared_causal_hashes(literal: str) -> list[tuple[str, str | None]]:
    # 中文说明
    # ``SUPERSEDES_CAUSAL`` 声明中每个哈希对应的 ``(hash, label)``。
    #
    # 按标签作出的声明会指明标签，因此声明过时后，可以给出应粘贴的标识。单独一个哈希不含标签，只能在运行时确定标签。
    """``(hash, label)`` for each hash a ``SUPERSEDES_CAUSAL`` declaration names.

    A per-label declaration names its label, which is what lets a stale one be answered with
    the identity to paste. A bare hash does not, and the label is only knowable from the run.
    """
    text = literal.strip()
    if not text:
        return []
    if text.startswith("{"):
        try:
            mapping = json.loads(text)
        except json.JSONDecodeError:
            # 遇到这种情况，`supersedes_for` 会在拟合前抛出异常，此处无须解析。
            return []
        return [(str(v), str(k)) for k, v in mapping.items() if v]
    return [(text, None)]


def _causal_remedy(db: sqlite3.Connection, label: str | None) -> str | None:
    # 中文说明
    # 标签已知时，过时的因果声明应指向的标识。
    #
    # 只有恰好存在一个当前标识时，才值得将其输出。没有当前标识或存在多个时，都无法给出答案，靠猜测只会让作者粘贴错误的哈希。
    """The identity a stale causal declaration should name, where the label is known.

    Exactly one current identity is an answer worth printing. None, or more than one, is not,
    and guessing between them is how an author is sent to paste the wrong hash.
    """
    if not label:
        return None
    try:
        current = list(current_causal_identities(db, label=label))
    except sqlite3.OperationalError:
        return None
    return current[0] if len(current) == 1 else None


def _check_causal(case_study: str, notebook: Path, registry: Path, literal: str) -> list[Finding]:
    # 中文说明
    # 对 ``SUPERSEDES_CAUSAL`` 声明指向的每个哈希进行分类。
    #
    # 这里只有一种判定会导致失败，其适用范围比乍看起来更窄。当哈希是该标签的当前标识时，``causal_supersedes`` 会提供它，否则不传出。不传出本身未必有错。笔记本如果已发布后继标识，此后又未作修改，声明中仍然是前一个标识。解析器不传出这个哈希，运行器会解析到已缓存的后继标识，一切照常。让作者“修复”这个字面量，会使他们转而声明后继标识的哈希，而该后继标识已经将原声明中的标识记为前代。
    #
    # 无论按上述哪种情况理解，注册表从未收录的哈希都不可能正确。此时没有可解析到的标识，也没有缓存结果，所以在完成 DML 拟合和所有安慰剂检验的重新拟合后，写入会被拒绝。这是脚本唯一判为失败的因果状态。
    #
    # 标识是否仍然有效，由解析器 ``current_causal_identities`` 自身判断，此处不通过扫描 supersedes 列来推断。解析器还会排除标识版本过时的行，以及来自非规范层级的行。若另写一套逻辑时忽略其中任一条件，就会放行一个随后不会被规范层级的笔记本传出的哈希。
    """Classify each hash a ``SUPERSEDES_CAUSAL`` declaration names.

    Only one verdict here is a failure, and the boundary is narrower than it first looks.
    ``causal_supersedes`` offers the hash when it is a CURRENT identity for the label and
    withholds it otherwise - and withholding is not automatically wrong. A notebook that
    already published its successor and was left unchanged still declares the predecessor;
    the hash is withheld, the runner resolves to the cached successor, and nothing fails.
    Telling that author to "fix" the literal would send them to declare a hash that already
    records theirs as its predecessor.

    What cannot be right in any of those readings is a hash the registry has never held.
    There is nothing to resolve to and nothing cached, so the write is refused after the DML
    fit and every placebo refit. That is the only causal status this script fails on.

    Currency comes from ``current_causal_identities``, the resolver itself, rather than from
    a supersedes-column scan here: it also excludes rows carrying an outdated identity
    version and rows from a non-canonical tier, and a reimplementation that ignored either
    would approve a hash the canonical notebook then withholds.
    """
    findings: list[Finding] = []
    for declared, declared_label in _declared_causal_hashes(literal):
        if not registry.exists():
            findings.append(
                Finding(
                    case_study,
                    notebook.name,
                    declared,
                    "no-registry",
                    "no registry on disk; a clone withholds this and publishes on its own",
                    _CAUSAL_NAME,
                )
            )
            continue
        db = sqlite3.connect(f"file:{registry}?mode=ro", uri=True)
        try:
            rows = db.execute(
                "SELECT label FROM causal_runs WHERE causal_hash = ?", (declared,)
            ).fetchall()
            if not rows:
                # 与总体的检查逻辑一样，仅凭哈希不存在还不能判错。如果 `causal_runs` 为空或刚刚重置，解析器不会传出该哈希，注册步骤会接受首个标识，此处拒绝就会拦下有效的首次运行。只有当声明指明的标签已经有当前标识时，这条声明才有错，而仅含哈希的声明并未指明标签。
                current_for_label = (
                    set(current_causal_identities(db, label=declared_label))
                    if declared_label
                    else set()
                )
                if current_for_label:
                    findings.append(
                        Finding(
                            case_study,
                            notebook.name,
                            declared,
                            "stale",
                            f"no causal run with this hash exists, and {declared_label!r} "
                            f"already resolves to {sorted(current_for_label)[0]}; the write "
                            "is refused after the fit and every placebo refit",
                            _CAUSAL_NAME,
                            _causal_remedy(db, declared_label),
                            declared_label,
                        )
                    )
                else:
                    findings.append(
                        Finding(
                            case_study,
                            notebook.name,
                            declared,
                            "unresolved",
                            "no causal run with this hash exists, and no current identity was "
                            "found for the label it is declared under - so it is either dead "
                            "or waiting for a first publication, and which cannot be told "
                            "from here",
                            _CAUSAL_NAME,
                            None,
                            declared_label,
                        )
                    )
                continue
            label = rows[0][0]
            current = set(current_causal_identities(db, label=label))
        except sqlite3.OperationalError as exc:
            if "no such table" not in str(exc):
                raise
            findings.append(
                Finding(case_study, notebook.name, declared, "no-registry", str(exc), _CAUSAL_NAME)
            )
            continue
        finally:
            db.close()

        if declared in current:
            status, detail = "live", f"a current causal identity for {label!r}"
        else:
            # 只报告，不判为失败。见文档字符串：成功替代前代后，原样重跑时恰好就会出现这种情况，而且结果正确。
            status, detail = (
                "superseded",
                f"no longer current for {label!r}; correct for an unchanged re-run, which "
                "resolves to the cached successor, and wrong only if this run publishes a "
                "new identity",
            )
        findings.append(Finding(case_study, notebook.name, declared, status, detail, _CAUSAL_NAME))
    return findings


def _check_lineage_literal(
    case_study: str,
    notebook: Path,
    registry: Path,
    parameter: str,
    pairs: list[tuple[str | None, str]],
) -> list[Finding]:
    # 中文说明
    # 根据收录该哈希的谱系表，对声明的哈希进行分类。
    #
    # 这里将总体分类器应用于其他各个 ``SUPERSEDES_*`` 名称。由于解析规则相同，判定结果也是同样的三种：若哈希指向最新一代，新发布的代次会替代它；若哈希指向最新一代所替代的上一代，则解析到最新一代；其他哈希一律不传出，等到拟合成本已经付出，``create`` 就会拒绝写入。
    #
    # 取值为字典的声明直接给出谱系名称，比总体检查逻辑能读到的信息更充分。即使哈希不属于任何谱系，仍可根据名称判断是否已有可供替代的代次。因此，遇到失效的哈希时，可以给出应粘贴的最新一代哈希，无须将其报告为无法解析。
    """Classify a declared hash against whichever lineage table holds it.

    This is the population classifier applied to every other ``SUPERSEDES_*`` name, and the
    verdicts are the same three because the resolver is the same: a hash that names the head
    publishes over it, a hash that names what the head replaced resolves to the head, and
    anything else is withheld and refused by ``create`` after the fit is paid for.

    A dict-valued declaration states the lineage name itself, which is strictly more than the
    population path can read: when the hash is in no lineage at all, the name still says
    whether a generation exists to supersede, so a dead hash can be answered with the head to
    paste instead of being reported as unresolved.
    """
    findings: list[Finding] = []
    if not registry.exists():
        return [
            Finding(
                case_study,
                notebook.name,
                declared,
                "no-registry",
                "no registry on disk; a clone publishes generation one and withholds this",
                parameter,
                label=name,
            )
            for name, declared in pairs
        ]

    db = sqlite3.connect(f"file:{registry}?mode=ro", uri=True)
    try:
        for name, declared in pairs:
            if declared == SUPERSEDES_LIVE:
                findings.append(_intent_finding(case_study, notebook.name, parameter, name))
                continue
            owner = _owning_lineage(db, declared)
            if owner is None:
                # 仅凭哈希不存在还不能判错：如果注册表刚重置，或读者的注册表为空，解析器不会传出该哈希，`create` 会发布第一代。只有当声明指明的名称下已经存在某一代时，这条声明才有错。
                head = None
                if name:
                    for table, hash_column in _LINEAGES:
                        try:
                            head = _current_generation(
                                db, name, table=table, hash_column=hash_column
                            )
                        except sqlite3.OperationalError:
                            continue
                        except ValueError as exc:
                            findings.append(
                                Finding(
                                    case_study,
                                    notebook.name,
                                    declared,
                                    "forked",
                                    str(exc),
                                    parameter,
                                    label=name,
                                )
                            )
                            head = None
                            break
                        if head is not None:
                            break
                if head is not None:
                    tip, tip_supersedes = head
                    findings.append(
                        Finding(
                            case_study,
                            notebook.name,
                            declared,
                            "stale",
                            f"{name!r} is at {tip} (superseding {tip_supersedes}) and this "
                            "hash is in no lineage the registry holds",
                            parameter,
                            SUPERSEDES_LIVE,
                            name,
                        )
                    )
                else:
                    findings.append(
                        Finding(
                            case_study,
                            notebook.name,
                            declared,
                            "unresolved",
                            "this hash is in no lineage the registry holds, and no generation "
                            f"was found under {name!r}"
                            if name
                            else "this hash is in no lineage the registry holds, and the "
                            "declaration states no name to look one up under",
                            parameter,
                            label=name,
                        )
                    )
                continue

            table, hash_column, owner_name = owner
            try:
                head = _current_generation(db, owner_name, table=table, hash_column=hash_column)
            except ValueError as exc:
                findings.append(
                    Finding(
                        case_study,
                        notebook.name,
                        declared,
                        "forked",
                        str(exc),
                        parameter,
                        label=name,
                    )
                )
                continue
            assert head is not None  # 刚刚查到的哈希至少有它自身对应的那一行记录
            tip, tip_supersedes = head
            remedy = None
            if declared == tip:
                status, detail = (
                    "live",
                    f"names the tip of {owner_name!r}; a refit publishes over it",
                )
            elif declared == tip_supersedes:
                status, detail = (
                    "behind",
                    f"{owner_name!r} is at {tip} and this names the generation {tip} replaced. "
                    "An unchanged re-run resolves to the tip and is fine; the run that MOVES "
                    "its members is refused at the freeze, because create accepts the tip and "
                    "nothing else",
                )
                remedy = SUPERSEDES_LIVE
            else:
                status, detail = (
                    "stale",
                    f"{owner_name!r} is at {tip} (superseding {tip_supersedes}); this literal "
                    "is neither",
                )
                remedy = SUPERSEDES_LIVE
            findings.append(
                Finding(
                    case_study, notebook.name, declared, status, detail, parameter, remedy, name
                )
            )
    finally:
        db.close()
    return findings


# 识别会冻结候选集的笔记本。只有这类笔记本需要作出声明：使用 `CandidateSet.one` 读取候选集的笔记本会直接得到当前生效的代次，不会替代任何一代。
_FREEZES = re.compile(r"candidate_set_supersedes|CandidateSet\.create|\.freeze\(")

# 将可能用于命名谱系的 f 字符串表示为 SQL LIKE 模式。`f"us-equities-{label}-linear-v1"` 会转换为 `us-equities-%-linear-v1`。这样，静态读取源码就能列举笔记本将要冻结的集合，无须执行笔记本。仅凭字典的键做不到这一点，因为缺失的声明恰恰就是字典里没有的条目。
_MIN_TEMPLATE_LITERAL = 8


def _freeze_templates(source: str) -> set[str]:
    # 中文说明
    # 为 *source* 中能够读出的谱系名称构造式生成 LIKE 模式。
    #
    # 对于无法有效区分名称的模板，直接丢弃，不作猜测。`f"{a}-{b}"` 会转换为 `%-%`，匹配表中的所有名称，结果会把整个注册表都归到同一个笔记本名下。因此，模式必须包含实质性的字面文本，且不能以通配符开头。
    """LIKE patterns for the lineage names *source* builds, where they can be read.

    Degenerate templates are dropped rather than guessed at. `f"{a}-{b}"` becomes `%-%` and
    matches every name in the table, which would attribute the whole registry to one notebook;
    so a pattern needs real literal text and must not open with a wildcard.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set()
    patterns: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.JoinedStr):
            continue
        pattern = ""
        literal_chars = 0
        for part in node.values:
            if isinstance(part, ast.Constant) and isinstance(part.value, str):
                pattern += part.value.replace("%", r"\%").replace("_", r"\_")
                literal_chars += len(part.value)
            else:
                pattern += "%"
        if (
            literal_chars >= _MIN_TEMPLATE_LITERAL
            and "%" in pattern
            and not pattern.startswith("%")
        ):
            patterns.add(pattern)
    return patterns


def _undeclared_heads(case_study: str, registry: Path, notebooks: list[Path]) -> list[Finding]:
    # 中文说明
    # 本案例研究中没有任何声明覆盖的候选集现行代次。
    #
    # 这部分检查针对会让一次拟合白费的声明缺失，单靠检查字面量是否过时无法发现它。2026-09-10，`us_equities_panel` 声明了 `SUPERSEDES_SETS = {}`。由于没有可分类的条目，所有字面量检查都通过了。随后，`06_linear` 进行了 78 分钟的冷启动拟合，64 种配置累计登记了 19.2 h 的拟合时间，最终却在注册时被拒绝，报错为 `a changed candidate set named
    # 'us-equities-fwd-ret-1d-linear-v1' must explicitly supersedes 454f73021f33`。
    #
    # 检查时要看该名称下此刻是否已有现行代次。仅凭名称出现在源码中，不足以认定缺少声明。若即将创建第一代，检查就不应报告缺少声明。在那次运行之前，`fwd_ret_5d` 和 `fwd_ret_21d` 都没有任何代次，不为它们作声明是正确的。如果首个版本声称要替代已有版本，`create` 会拒绝它。现在它们都有了现行代次，除非作出相应声明，否则下次改变其成员的运行就会被拒绝。
    #
    # 声明可以通过名称或哈希覆盖某个集合。字符串形式的声明没有指明集合，只能根据哈希确定其归属。脚本在其他地方也按哈希查找，原因相同。
    #
    # **这两种方式都无法确定标量 ``SUPERSEDES_LIVE`` 的归属。** 它既不指明名称，本身也不是哈希，因此通过这种标量声明的集合，在检查时看起来就像从未被声明过。``sp500_options/13_portfolio_management`` 就使用了三个标量参数，没有使用映射。笔记本中的哪个标量覆盖它所冻结的哪个集合，取决于调用处与该标量一同传入的 ``name=``，静态读取无法还原这种对应关系。因此，检查仍会报告这样的现行代次，因为臆断它已被覆盖会漏掉导致拟合白费的情形。不过，报告会说明已发现哨兵值，不会断言没有任何声明指向该代次。映射条目无须这样处理：键本身就是名称，因此 ``{"the-set": "live"}`` 能按名称覆盖对应集合。
    """Live candidate-set generations that no declaration in this case study covers.

    This is the half that costs a fit, and it is not a stale-literal check. `us_equities_panel`
    on 2026-09-10 declared `SUPERSEDES_SETS = {}` - nothing to classify, so every literal check
    passes - and `06_linear` then ran 78 minutes of cold fit, 19.2 h of registered fit over 64
    configs, and was refused at registration with `a changed candidate set named
    'us-equities-fwd-ret-1d-linear-v1' must explicitly supersedes 454f73021f33`.

    The condition is a live head existing NOW, not a name appearing in source. A first
    generation must not be reported: before that run `fwd_ret_5d` and `fwd_ret_21d` had no
    generation and declaring nothing for them was correct, and `create` refuses a first version
    that claims to replace one. They have heads now, so the next run that moves their members
    is refused unless they are declared.

    Coverage is by name OR by hash, because a string-valued declaration names no set and only
    its hash can place it - the same reason this script keys on hashes everywhere else.

    **A scalar ``SUPERSEDES_LIVE`` cannot be placed by either.** It states no name, and it is
    not a hash, so a set declared through one - ``sp500_options/13_portfolio_management`` uses
    three scalar parameters rather than a mapping - reads here as declared nowhere. Which of a
    notebook's scalars covers which of the sets it freezes is decided at the call site, by the
    ``name=`` each is passed, and no static reader can recover that. So such a head is still
    reported, because inventing the coverage would let the expensive case through, but the
    report says a sentinel was found rather than claiming nothing declares it. A mapping entry
    needs none of this: its key IS the name, so ``{"the-set": "live"}`` covers by name.
    """
    if not registry.exists():
        return []
    db = sqlite3.connect(f"file:{registry}?mode=ro", uri=True)
    try:
        try:
            rows = db.execute(
                "SELECT name, set_hash, supersedes_hash FROM candidate_set_names"
            ).fetchall()
        except sqlite3.OperationalError as exc:
            if "no such table" not in str(exc):
                raise
            return []

        by_name: dict[str, list[tuple[str, str | None]]] = {}
        for name, set_hash, supersedes in rows:
            by_name.setdefault(name, []).append((set_hash, supersedes))
        heads: dict[str, tuple[str, str | None]] = {}
        for name, generations in by_name.items():
            superseded = {s for _, s in generations if s}
            live = [g for g in generations if g[0] not in superseded]
            if len(live) == 1:
                heads[name] = live[0]

        declared_names: set[str] = set()
        declared_hashes: set[str] = set()
        owners: dict[str, list[str]] = {}
        # 含有标量哨兵值的笔记本。该值表达替代意图，但未给出名称。
        sentinel_scalars: dict[str, list[str]] = {}
        for notebook in notebooks:
            source = notebook.read_text(encoding="utf-8", errors="ignore")
            for parameter, value in _declared_literals(source).items():
                if value == SUPERSEDES_LIVE:
                    sentinel_scalars.setdefault(notebook.name, []).append(parameter)
                for lineage_name, declared in _declared_pairs(value):
                    if lineage_name:
                        declared_names.add(lineage_name)
                    declared_hashes.add(declared)
            if not _FREEZES.search(source):
                continue
            for pattern in _freeze_templates(source):
                for name in heads:
                    if db.execute("SELECT ? LIKE ? ESCAPE '\\'", (name, pattern)).fetchone()[0]:
                        owners.setdefault(name, []).append(notebook.name)

        findings: list[Finding] = []
        for name, (tip, tip_supersedes) in sorted(heads.items()):
            if name in declared_names or tip in declared_hashes:
                continue
            if tip_supersedes and tip_supersedes in declared_hashes:
                continue
            attributed = sorted(set(owners.get(name, [])))
            # 归属信息仅作注释，绝不作为查找键。即使没有笔记本给出某个名称的模板，它仍可能对应一个未被任何声明指明的现行代次。`cme_futures` 的十一个名称就全部直接写成了字面量。将这样的代次列在案例研究名下，比因为无法确定归属而略去它更有用。
            if len(attributed) == 1:
                notebook_name, where = attributed[0], f"{attributed[0]} freezes it"
            else:
                notebook_name = _UNATTRIBUTED
                where = (
                    f"frozen by one of {attributed}"
                    if attributed
                    else "no notebook states this name as a readable template"
                )
            scalars = sorted({p for nb in attributed for p in sentinel_scalars.get(nb, [])})
            if scalars:
                # 已发现哨兵值，但无法确定其归属。应如实说明这一点：说“没有任何声明指向它”并不属实，而直接视为已覆盖，又会放过本项检查原本要发现的情况。
                detail = (
                    f"{name!r} is live at {tip} and no declaration in this case study names it "
                    f"or its hash; {where}, and that notebook declares {', '.join(scalars)} = "
                    f'"{SUPERSEDES_LIVE}" - a scalar sentinel states no name, so which set it '
                    "covers is decided at the call site and cannot be read here. Confirm it is "
                    "passed with this set's name; the next run that moves the members of an "
                    "undeclared set is refused at the freeze, after the fit"
                )
            else:
                detail = (
                    f"{name!r} is live at {tip} and no SUPERSEDES_* declaration in this case "
                    f"study names it or its hash; {where}. The next run that moves its "
                    "members is refused at the freeze, after the fit"
                )
            findings.append(
                Finding(
                    case_study,
                    notebook_name,
                    tip,
                    "undeclared",
                    detail,
                    "SUPERSEDES_SETS",
                    SUPERSEDES_LIVE,
                    name,
                )
            )
        return findings
    finally:
        db.close()


def check_case_study(case_study: str, *, repo_root: Path, artifacts_root: Path) -> list[Finding]:
    findings: list[Finding] = []
    registry = _registry_for(case_study, artifacts_root)
    notebooks = sorted((repo_root / "case_studies" / case_study).glob("[0-9]*.py"))
    findings.extend(_undeclared_heads(case_study, registry, notebooks))

    for notebook in notebooks:
        declared_by_name = _declared_literals(notebook.read_text(encoding="utf-8", errors="ignore"))
        causal = declared_by_name.get(_CAUSAL_NAME, "")
        if causal and isinstance(causal, str):
            findings.extend(_check_causal(case_study, notebook, registry, causal))

        # 其他各个 `SUPERSEDES_*` 名称都由共用的谱系分类器处理。总体声明在下方保留单独的分支，因为查不到哈希时，它还可以借助 `_population_name` 从源码中读取名称。
        for parameter, value in sorted(declared_by_name.items()):
            if parameter in (_CAUSAL_NAME, _POPULATION_NAME):
                continue
            pairs = _declared_pairs(value)
            if pairs:
                findings.extend(
                    _check_lineage_literal(case_study, notebook, registry, parameter, pairs)
                )

        declared = declared_by_name.get(_POPULATION_NAME, "")
        if not declared or not isinstance(declared, str):
            continue

        if declared == SUPERSEDES_LIVE:
            # 这是脚本唯一无须读取名称的总体声明。其他总体判定都需要 `_population_name`，而该函数有意只处理部分写法：用 f 字符串或模块常量构造的名称，不执行笔记本就无法读取，因此源码集中有五个字面量无法解析。哨兵值会在运行时根据调用处已有的名称进行解析，所以这里无须查找，也没有会失去同步的值。
            findings.append(_intent_finding(case_study, notebook.name, _POPULATION_NAME, None))
            continue

        if not registry.exists():
            findings.append(
                Finding(
                    case_study,
                    notebook.name,
                    declared,
                    "no-registry",
                    "no registry on disk; a clone publishes generation one and withholds this",
                )
            )
            continue

        db = sqlite3.connect(f"file:{registry}?mode=ro", uri=True)
        try:
            row = db.execute(
                "SELECT name FROM official_populations WHERE population_hash = ?", (declared,)
            ).fetchone()
            if row is None:
                # 仅凭哈希不存在还不能判错。`population_supersedes` 不会传出无法确定归属的哈希，随后 `create` 会发布第一代。对于刚重置或刚初始化的注册表，这样做完全正确，因此在此处判为失败会拦下本可成功的运行。只有当这个笔记本发布时所用的名称下已经存在某一代时，声明才有错。要作出判断，必须知道名称；如果名称来自 f 字符串或模块常量，此处就无法读取，只能如实报告无法解析。
                statically_named = _population_name(
                    notebook.read_text(encoding="utf-8", errors="ignore")
                )
                head = None
                if statically_named:
                    try:
                        head = _current_generation(db, statically_named)
                    except ValueError as exc:
                        findings.append(
                            Finding(case_study, notebook.name, declared, "forked", str(exc))
                        )
                        continue
                if head is not None:
                    tip, tip_supersedes = head
                    findings.append(
                        Finding(
                            case_study,
                            notebook.name,
                            declared,
                            "stale",
                            f"{statically_named!r} is at {tip} (superseding {tip_supersedes}) "
                            "and this hash is in no lineage the registry holds",
                            _POPULATION_NAME,
                            SUPERSEDES_LIVE,
                        )
                    )
                else:
                    findings.append(
                        Finding(
                            case_study,
                            notebook.name,
                            declared,
                            "unresolved",
                            "this hash is in no lineage the registry holds, and no generation "
                            "was found under the name this notebook publishes under - so it "
                            "is either dead or waiting for a first publication, and which one "
                            "cannot be told from here",
                        )
                    )
                continue
            name = row[0]
            try:
                head = _current_generation(db, name)
            except ValueError as exc:
                findings.append(
                    Finding(
                        case_study, notebook.name, declared, "forked", str(exc), _POPULATION_NAME
                    )
                )
                continue
        except sqlite3.OperationalError as exc:
            # 注册表早于该表建立时，同样按读者克隆仓库的情况处理，不能判定字面量过时。其他异常，如锁超时或 I/O 错误，也不能作为判断依据。
            if "no such table" not in str(exc):
                raise
            findings.append(Finding(case_study, notebook.name, declared, "no-registry", f"{exc}"))
            continue
        finally:
            db.close()

        assert head is not None  # 刚刚查到的哈希至少有它自身对应的那一行记录
        tip, tip_supersedes = head
        remedy = None
        if declared == tip:
            status, detail = "live", f"names the tip of {name!r}; a refit publishes over it"
        elif declared == tip_supersedes:
            status, detail = (
                "behind",
                f"{name!r} is at {tip} and this names the generation {tip} replaced. An "
                "unchanged re-run resolves to the tip and is fine; the run that MOVES its "
                "members is refused at the freeze, because create accepts the tip and nothing "
                "else",
            )
            remedy = SUPERSEDES_LIVE
        else:
            status, detail = (
                "stale",
                f"{name!r} is at {tip} (superseding {tip_supersedes}); this literal is neither",
            )
            remedy = SUPERSEDES_LIVE
        findings.append(
            Finding(case_study, notebook.name, declared, status, detail, _POPULATION_NAME, remedy)
        )

    return findings


def check_all(*, repo_root: Path, artifacts_root: Path, only: str | None = None) -> list[Finding]:
    case_studies = (
        [only]
        if only
        else sorted(p.name for p in (repo_root / "case_studies").iterdir() if p.is_dir())
    )
    findings: list[Finding] = []
    for case_study in case_studies:
        if not (repo_root / "case_studies" / case_study).is_dir():
            continue
        findings.extend(
            check_case_study(case_study, repo_root=repo_root, artifacts_root=artifacts_root)
        )
    return findings


def default_artifacts_root() -> Path:
    # 中文说明
    # 从已解析出实际路径的 ``run_log`` 推导注册表真正所在的目录树。
    #
    # 绝不使用固定的绝对路径，也不使用未经路径解析的检出目录。直到 2026-10-19，这里仍硬编码为 ``~/ml4t/artifacts/case_studies``，而该目录早在 2026-09-24 整合存储时就已删除。因此，脚本每次运行都对全部九个案例研究报告 ``no registry on disk``，最后却给出了它本来要检查的那行结论：``0 live generation(s) declared nowhere``。有关这造成的代价，以及为何要推导根目录而非直接指定，见 :mod:`scripts.registry_store_root`。
    """The tree the registries actually live in, derived from a RESOLVED ``run_log``.

    Never a fixed absolute path, and never the unresolved checkout. This was a hardcoded
    ``~/ml4t/artifacts/case_studies`` until 2026-10-19, which the 2026-09-24 storage
    consolidation had deleted, so every run of this script reported ``no registry on disk``
    for all nine case studies and signed off with the one line it exists to print:
    ``0 live generation(s) declared nowhere``. What that cost, and why the root is derived
    rather than chosen: :mod:`scripts.registry_store_root`.
    """
    return registry_store_root(REPO_ROOT)


def undeclared_fix(finding: Finding) -> str:
    # 中文说明
    # 如何为已经运行过的笔记本补上缺失的代次声明。
    #
    # 这里给出启动时传参的写法，无须修改源码。编辑笔记本的 SUPERSEDES_* 映射也能作出相同的声明，但凡是已运行过且会冻结代次的笔记本，都已带有运行戳记。编辑后会返回 STALE，必须完整重新渲染。以冻结十二个现行代次的五个 `us_equities_panel` 笔记本计，成本共为 44.15 h。
    #
    # 使用 `:json=`，不要使用 `-p`。Papermill 的 `-p` 只支持标量：`_resolve_type` 返回 True/False/None/int/float，其他情况则原样返回字符串。因此，`-p SUPERSEDES_SETS
    # '{"x": "live"}'` 注入的是 str，`SUPERSEDES_SETS.get(...)` 会在拟合结束后的冻结阶段抛出 AttributeError，结果比原想避免的重新渲染更糟。`nb-run.sh` 的 `KEY:json=VALUE` 会传入一个仅含一个键的 YAML 文档（`papermill -y`），接收端得到的是映射。该参数列在 `notebook_provenance.PRODUCTION_SAFE_PARAMETERS` 中，因此携带它的运行仍会正常发布，不会转到临时副本。
    """How to declare an undeclared generation, for a notebook that has already run.

    The launch-time form, not the source edit. Editing the notebook's SUPERSEDES_* mapping
    declares the same thing, but every freezing notebook that has run is stamped, so the
    edit returns STALE and owes a full re-render - costed at 44.15 h across the five
    `us_equities_panel` notebooks that freeze the twelve live generations.

    `:json=` and not `-p`. Papermill's `-p` is scalar-only: `_resolve_type` returns
    True/False/None/int/float and otherwise the bare string, so `-p SUPERSEDES_SETS
    '{"x": "live"}'` injects a str and `SUPERSEDES_SETS.get(...)` raises AttributeError at
    the freeze, after the fit - strictly worse than the re-render it was meant to avoid.
    `nb-run.sh`'s `KEY:json=VALUE` passes a one-key YAML document (`papermill -y`), which
    arrives as a mapping. The parameter is on `notebook_provenance.PRODUCTION_SAFE_PARAMETERS`,
    so a run carrying it still publishes rather than going to a scratch copy.
    """
    declaration = json.dumps({finding.label: finding.remedy})
    return (
        f"fix: pass {finding.parameter}:json='{declaration}' to nb-run.sh when you launch "
        f"{finding.notebook.removesuffix('.py')}, adding it to any parameters the launch "
        "already carries. Editing the notebook's SUPERSEDES_* mapping declares the same "
        "thing, but the paired .ipynb is stamped, so the edit returns STALE and owes a "
        "full re-render; only edit the source for a notebook that has not run yet."
    )


# `_undeclared_heads` 无法确定某一代属于哪个笔记本时记录的值。
_UNATTRIBUTED = "-"


def launch_parameters(notebook_findings: Sequence[Finding]) -> list[str]:
    # 中文说明
    # 以 `nb-run.sh` 接受的格式列出单次启动一个笔记本所需的全部参数。
    #
    # 只要笔记本需要修复多个条目，逐项给出的修复命令就不正确，而大多数需要修复的笔记本
    # 都有两个条目要处理。Papermill 注入参数时会替换笔记本中该参数的原有绑定，
    # 因此，若启动时传入 `SUPERSEDES_SETS:json='{"a": "live"}'`，笔记本声明的其余键就会全部丢失。
    # 这些键都会变成未声明状态，等同一次拟合完成后，仍会在这次修复原本要顺利通过的
    # 冻结环节遭到拒绝。
    #
    # 2026-09-14 对 `us_equities_panel` 的检查结果显示，`07_gbm` 需要修复六个 `SUPERSEDES_SETS`
    # 条目（两个落后一代，四个未声明），还要修复标量 `SUPERSEDES_POPULATION`。
    # `08_tabular_dl`、`09_dl_nlinear`、`10_dl_lstm`、`13a_pca` 和 `13b_ipca` 则各有两个条目要修复。
    # 逐字照用只含一个键的命令，会使每个笔记本最终都只收到一个键。
    #
    # 出于同样的原因，映射要包含笔记本声明的所有键，不能只包含被拒绝的键。
    # 对于已经指向当前代的键，`"live"` 同样是正确的值，因为它会解析为谱系的最新一代，
    # 也就是该键已经指向的那一代。
    #
    # `SUPERSEDES_CAUSAL` 不在此列。`causal_supersedes` 仅在声明值是当前有效的因果标识时才传递该值。
    # 哨兵值永远不属于这类标识，因此始终不会被传递。
    """Every parameter ONE launch of one notebook needs, spelled as `nb-run.sh` takes them.

    Per-finding fix lines are wrong for any notebook that owes more than one entry, and
    most that owe any owe two. Papermill injects a parameter by REPLACING the notebook's
    binding, so a launch carrying `SUPERSEDES_SETS:json='{"a": "live"}'` drops every other
    key the notebook declared, and each of those becomes undeclared - refused at the same
    freeze the fix was meant to clear, after the same fit.

    Measured against `us_equities_panel` on 2026-09-14: `07_gbm` owes six `SUPERSEDES_SETS`
    entries (two behind, four undeclared) plus the scalar `SUPERSEDES_POPULATION`, and
    `08_tabular_dl`, `09_dl_nlinear`, `10_dl_lstm`, `13a_pca` and `13b_ipca` owe two each.
    Following the one-key lines literally leaves every one of them carrying a single key.

    A mapping carries every key the notebook declares, not only the refused ones, for the
    same reason. `"live"` is the right value for a key that is already current too: it
    resolves to the tip, which is what that key already names.

    `SUPERSEDES_CAUSAL` is excluded. `causal_supersedes` offers a declaration only when it
    is a current causal identity, so the sentinel is never one and is always withheld.
    """
    by_parameter: dict[str, list[Finding]] = {}
    for finding in notebook_findings:
        if finding.parameter == _CAUSAL_NAME or finding.status in {"unresolved", "no-registry"}:
            continue
        by_parameter.setdefault(finding.parameter, []).append(finding)
    parameters = []
    for parameter, group in sorted(by_parameter.items()):
        labelled = sorted({f.label for f in group if f.label})
        if labelled:
            mapping = json.dumps({label: SUPERSEDES_LIVE for label in labelled})
            parameters.append(f"{parameter}:json='{mapping}'")
        else:
            parameters.append(f"{parameter}={SUPERSEDES_LIVE}")
    return parameters


def launch_line(case_study: str, notebook: str, parameters: Sequence[str]) -> str:
    return f"  nb-run.sh {case_study} {notebook.removesuffix('.py')} " + " ".join(parameters)


def _print_launch_lines(findings: Sequence[Finding], stream) -> None:
    # 中文说明
    # 在逐项列出检查详情后，为每个需要修复声明的笔记本打印一条可直接运行的命令。
    #
    # 每项检查的输出说明单个条目出了什么问题。这里给出实际要输入的命令，
    # 不能直接拼接各项输出。一个笔记本有多个条目需要修复时，必须把它们放在同一个映射中，
    # 因为 papermill 会替换笔记本中该参数的原有绑定，不会将新条目合并进去。
    # 实测情况见 `launch_parameters`。
    """One runnable command per notebook that owes anything, after the per-finding detail.

    The per-finding lines say what is wrong with one entry. This says what to type, and it
    is not the concatenation of those lines: a notebook owing several entries needs them in
    ONE mapping, because papermill replaces the notebook's binding rather than merging into
    it. `launch_parameters` explains the measurement.
    """
    owing: dict[tuple[str, str], list[Finding]] = {}
    for finding in findings:
        if finding.notebook == _UNATTRIBUTED:
            # `_undeclared_heads` 无法确定哪个笔记本冻结了某一代时，就会写入这个值。
            # 此时无法指明该启动哪个笔记本。如果把这类检查结果汇总成一条命令，
            # 就会把不同笔记本的条目放进同一个映射中。每项检查的详情仍会打印，
            # 省略的只有启动命令。
            continue
        owing.setdefault((finding.case_study, finding.notebook), []).append(finding)
    lines = []
    for (case_study, notebook), group in sorted(owing.items()):
        if not any(f.refused_at_the_freeze or f.status == "undeclared" for f in group):
            continue
        parameters = launch_parameters(group)
        if parameters:
            lines.append(launch_line(case_study, notebook, parameters))
    if not lines:
        return
    print(
        "\nThe launch each of these needs. Every entry a notebook declares is in its "
        "mapping, not only the refused ones: papermill REPLACES the binding rather than "
        "merging into it, so a mapping carrying one key makes every other key undeclared "
        "and refused at the same freeze.\n",
        file=stream,
    )
    for line in lines:
        print(line, file=stream)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--case-study", default=None, help="check one instead of all")
    parser.add_argument(
        "--notebook",
        default=None,
        help=(
            "the stem of the notebook being launched. Every finding is still reported; only "
            "this notebook's decide the exit status. A run reads its own SUPERSEDES_* values "
            "and no others, so a sibling's refused literal cannot refuse it - and the waiver "
            "that clears the false refusal also switches off the true one. Requires "
            "--case-study."
        ),
    )
    parser.add_argument(
        "--artifacts-root",
        type=Path,
        default=default_artifacts_root(),
        help="where the per-case-study run_log/ directories live",
    )
    parser.add_argument("--json", action="store_true", help="emit findings as JSON")
    parser.add_argument(
        "--require-declarations",
        action="store_true",
        help=(
            "exit non-zero when a live candidate-set generation is declared nowhere. Off by "
            "default and meant for the launch of the case study being queued: the declaration "
            "is resolved in the worktree at launch, not committed ahead of the run, so a "
            "notebook on main is expected to name only what it has already replaced."
        ),
    )
    parser.add_argument(
        "--allow-stale-supersedes",
        action="store_true",
        help=(
            "report stale literals without failing. For a run whose membership is unchanged, "
            "where the literal is never read. Deliberately not a general --force: one gate, "
            "named after what it waives."
        ),
    )
    args = parser.parse_args(argv)

    if args.notebook and not args.case_study:
        parser.error("--notebook scopes within one case study; pass --case-study too")

    findings = check_all(
        repo_root=REPO_ROOT, artifacts_root=args.artifacts_root, only=args.case_study
    )

    if args.notebook:
        # 如果案例研究中没有对应的文件，就拒绝给定的文件主名，以免检查范围落空。否则，
        # 一个拼写错误就会让所有检查结果都不再导致失败，脚本也会错误地报告检查通过。
        # 这正是本检查器要发现的缺陷。
        directory = REPO_ROOT / "case_studies" / args.case_study
        if not (directory / f"{args.notebook}.py").is_file():
            parser.error(f"no case_studies/{args.case_study}/{args.notebook}.py to scope to")

    if args.json:
        print(json.dumps([asdict(f) for f in findings], indent=1))
    else:
        for finding in findings:
            print(
                f"{finding.status.upper():<11} {finding.case_study}/{finding.notebook}  "
                f"{finding.declared}"
            )
            print(f"            {finding.detail}")
        undeclared_count = sum(f.status == "undeclared" for f in findings)
        checked = len(findings) - undeclared_count
        refused = sum(f.refused_at_the_freeze for f in findings)
        behind = sum(f.status == "behind" for f in findings)
        # 显示文字：已声明 `{checked}` 个字面量，冻结时拒绝 `{refused}` 个（其中 `{behind}` 个落后一代），有 `{undeclared_count}` 个当前有效的代未在任何地方声明
        print(
            f"\n{checked} declared literal(s); {refused} refused at the freeze "
            f"({behind} of them one generation behind); "
            f"{undeclared_count} live generation(s) declared nowhere"
        )

    refused = [f for f in findings if f.refused_at_the_freeze]
    if args.notebook:
        # 无论是否指定笔记本，所有问题都会报告，缩小的只是决定退出状态的范围。同一案例中其他笔记本被拒绝的字面量
        # 确实有问题：冻结相应成员的那次运行会因此失败。将运行链加入队列的人此时修复它无需额外开销，
        # 如果不报告，就会错过唯一能以低成本修复的时机。
        # 这个问题只是不影响当前笔记本的运行。
        stale = [f for f in refused if f.notebook == f"{args.notebook}.py"]
        siblings = [f for f in refused if f not in stale]
    else:
        stale, siblings = refused, []
    unresolved = [f for f in findings if f.status == "unresolved"]
    undeclared = [f for f in findings if f.status == "undeclared"]

    if siblings:
        print(
            f"\n{len(siblings)} refused literal(s) elsewhere in {args.case_study}. This run "
            f"reads only {args.notebook}'s own declarations, so this does not block this run - "
            "it blocks the run that freezes each of these, after that run's fit:\n",
            file=sys.stderr,
        )
        for finding in siblings:
            print(f"  {finding.notebook}  {finding.declared}  ({finding.status})", file=sys.stderr)

    if undeclared:
        # 这种情况代价高昂。过期的字面量至少能让读者知道某条谱系存在，
        # 而缺少声明看起来像是“没有要检查的内容”，每项字面量检查也都会通过。
        # `us_equities_panel/06_linear` 就是这样到了注册环节才遇到问题，此时登记在案的拟合耗时
        # 已达 19.2 h。
        print(
            f"\n{len(undeclared)} live candidate-set generation(s) that no declaration names. "
            "Each is refused at the freeze - after the fit - on the next run that moves its "
            "members:\n",
            file=sys.stderr,
        )
        for finding in undeclared:
            print(
                f"  {finding.case_study}: {finding.label}\n"
                f"      {finding.detail}\n"
                f"      {undeclared_fix(finding)}",
                file=sys.stderr,
            )

    for finding in unresolved:
        # 只发出警告，绝不阻止运行。如果仅凭“无法解析”就拒绝运行，
        # 检查器就等于在证据不足时断定声明有误。
        print(
            f"\nUNRESOLVED case_studies/{finding.case_study}/{finding.notebook}\n"
            f"      {finding.parameter} = {finding.declared!r}\n"
            f"      {finding.detail}",
            file=sys.stderr,
        )

    # 在第一次提前返回之前打印启动命令，这样每条拒绝运行的路径都会说明该输入什么。
    # `--require-declarations` 分支会在下面两行处返回，以前返回时没有打印命令。
    # 恰恰是这条路径最需要给出命令，因为它会阻止整条运行链。
    # 下方处理被拒字面量的代码块把命令放在最后打印，这样最便于阅读，但只有在
    # 存在被拒字面量且未传入 `--allow-stale-supersedes` 时才会执行到那里，
    # 而 `--require-declarations` 分支在此之前就已返回。其他需要给出命令的路径都在这里打印，
    # 包括仅对未声明项发出警告的路径。此时没有任何运行被拒绝，正是读者可以
    # 以很低的成本着手修复的时候。
    returns_above_the_stale_block = bool(undeclared) and args.require_declarations
    stale_block_prints_them = (
        bool(stale) and not args.allow_stale_supersedes and not returns_above_the_stale_block
    )
    launch_printed = False
    if (undeclared or stale) and not stale_block_prints_them:
        _print_launch_lines(findings, sys.stderr)
        launch_printed = True

    if undeclared and args.require_declarations:
        print(
            "\nRefusing because --require-declarations was passed.",
            file=sys.stderr,
        )
        return 1

    if stale and not args.allow_stale_supersedes:
        # 这条消息写给即将把运行链加入队列的人，因为只有此时修复才无需额外开销。
        # 修改字面量会使配对的 .ipynb 过期，而唯一获准的提交方式会清除其中的输出。
        # 这样就会丢失一份仍然有效的渲染结果，除非本来就要重新运行。
        # 对即将把运行链加入队列的人来说，正是如此。
        print(
            "\nA refused literal does not make any committed output wrong, and it does not "
            "fail every run: an unchanged re-run returns the published population without "
            "ever reading it. It fails the run whose membership MOVES - which is the refit "
            "you are about to queue - after that run has paid for its fit:\n",
            file=sys.stderr,
        )
        for finding in stale:
            if finding.remedy and finding.label:
                # 按标签给出的声明是一个映射，而这个笔记本会对多个标签分别拟合，
                # 所以 `supersedes_for` 会拒绝单独传入的哈希值。如果用建议的修复值替换整条声明，
                # 反而会导致这条消息原本要挽救的那次运行失败。
                fix = (
                    f"replace the {finding.label!r} entry in the mapping with "
                    f'"{finding.remedy}", leaving the other entries as they are'
                )
            elif finding.remedy:
                fix = f'set it to "{finding.remedy}"'
            else:
                fix = "look up the current identity for the label this notebook fits"
            reading = "is dead" if finding.status == "stale" else "is one generation behind"
            print(
                f"  case_studies/{finding.case_study}/{finding.notebook}\n"
                f"      {finding.parameter} = {finding.declared!r} {reading}\n"
                f"      {finding.detail}\n"
                f"      fix: {fix}",
                file=sys.stderr,
            )
        if any(f.parameter != _CAUSAL_NAME for f in stale):
            # 这条提示仅适用于谱系声明。`causal_supersedes` 根据
            # `current_causal_identities` 解析声明值，只有当该值是其中一个当前有效的因果标识时才传递它。
            # 哨兵值永远不属于这些标识，因此始终不会被传递。如果读者把哨兵值粘贴到因果声明中，
            # 运行就会在完成 DML 拟合和全部安慰剂检验的重新拟合后遭到拒绝。
            # 这正是这条消息要避免的开销。
            print(
                '\nFor the population and candidate-set declarations, paste "live" rather '
                "than the hash. A hash is a quotation of a value the registry moves on every "
                "publish, so pasting the current one buys you until the next run of whatever "
                'freezes it; "live" names the lineage instead and is resolved against the '
                "registry at run time, so it is correct for a clean clone too.",
                file=sys.stderr,
            )
        if any(f.parameter == _CAUSAL_NAME for f in stale):
            print(
                f"\n{_CAUSAL_NAME} takes no sentinel: `causal_supersedes` offers a declaration "
                "only when it is a current identity for the label, so paste the hash named "
                "above.",
                file=sys.stderr,
            )
        if not launch_printed:
            _print_launch_lines(findings, sys.stderr)
        print(
            "\nFix it now - you are about to pay for the run that re-renders the notebook "
            "you have to clear. If you know this run's membership is unchanged, so the "
            "literal is never read, pass --allow-stale-supersedes.",
            file=sys.stderr,
        )
        return 1
    if stale:
        print(
            f"\n{len(stale)} refused literal(s) allowed by --allow-stale-supersedes.",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
