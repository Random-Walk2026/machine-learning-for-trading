# 中文说明
# 用六种谱系结构检验 `superseded_members`。简单的测试夹具覆盖不到这些结构。
#
# `test_population_supersedes.py` 的单元测试自行构造总体。这个函数先后有五种错误实现通过了测试：三种返回空集，一种将过多成员判为退役，一种系统性地漏掉应退役的成员。每种错误都是借助真实登记库或在审查中发现的，没有一种仅靠这套单元测试就能发现。因此，本文件专门复现那些登记库的谱系结构。对每种结构，测试都会构造相应的谱系，而非只保留从某台机器读出的计数：
#
# | 结构 | 实测位置与日期 | 退役数 | 可检出的问题 |
# |---|---|---:|---|
# | `transitive_closure` | `etfs` 2026-08-25 | 30 | 同一名称下有四代。找到第一条替代关系就停止的实现会漏报。 |
# | `independent_chains` | `us_firm_characteristics` 2026-08-25 | 135 | 四条单跳链的计数不均（30/3/30/72）。只检查一条链就停止的实现会漏掉其余各链，将过多成员判为退役的实现也不可能碰巧得到正确总数。 |
# | `doubled_catalog` | `sp500_equity_option_analytics` 2026-08-25 | 123 | 目录同时保留了两代：915 条预测记录 = 792 条有效记录 + 123 条退役记录，两组没有重叠。 |
# | `edge_outlives_rows` | `crypto_perps_funding` 2026-08-25 | 400 | 重新拟合时删除了 A 代在 `prediction_sets` 中的行，只留下 `official_population_members` 中的记录。因此，从 `prediction_sets` 读取替代关系的实现会在这里返回空集，在其他结构上则都能得出正确结果。 |
# | `dead_name_in_force` | `cme_futures` 2026-08-25 | 656 | 一个仍有效的总体列出了已退役成员。两次更名留下的四个旧名称各自仍然有效，共列出 `linear` 和 `gbm` 在后续重新拟合时已经淘汰的 178 个标识。按全局规则，只有曾被某处退役且未被任何有效总体列出的标识才算退役，因此这 178 个标识都会被移出退役集合。逐名称判断则会保留它们的退役状态。 |
# | `re_listed_generation` | `nasdaq100_microstructure` 2026-08-27 | 150 | 一代虽被替代，却没有成员退役。`linear-validation-v1` 从 16 个成员扩至 61 个，并再次列出原先全部 16 个。这 16 个成员所属的旧代已被替代，但它们仍在发布。只有 `gbm-validation-v1` 有成员退役（150 个中的 150 个）。比较整代而不逐个比较成员的实现会得到 166。 |
#
# **为何要构造这些结构，而非直接读取。** 最初的六项断言直接检查 `~/ml4t/artifacts` 下的正式登记库。这些登记库由各方共享，内容可变，每次重新训练前都会重置。只要有人重训，计数断言就会失败，久而久之，每个智能体都把 `test-unit` 失败当成环境问题。这样的习惯会让真正的缺陷漏过。这种变化已经实际发生：2026-09-03 实测时，`cme_futures` 和 `crypto_perps_funding` **一条替代关系都没有**。它们的运行日志已重置，每个总体都是尚未被替代的谱系末端，`superseded_members` 在这两个登记库上正确地返回空集。六种结构中已有两种从测试所读取的登记库中消失，相关断言早在有人察觉之前就已失去检验该函数的作用。自行构造的结构由构造方式固定，在没有 `~/ml4t/artifacts` 的 CI 运行器上也能测试，并能保持实测时的形态。
#
# **为何自行构造的结构能检出此前夹具放过的错误。** 原测试构造的是*简单*总体：一个名称、一条替代关系。在这种情况下，错误实现与正确实现给出相同的结果。能让结果出现差异的是谱系结构，下面复现的正是这些结构。`test_every_wrong_form_is_separated_by_some_shape` 将四种错误判断规则写成可执行函数，并要求测试逐一检出。这样，测试就直接验证了各结构的辨别能力：删除一种结构，测试就会指出哪条错误规则失去了覆盖。
"""`superseded_members` against six lineage shapes a simple fixture does not reach.

The unit suite in `test_population_supersedes.py` builds its own populations, and five
successive forms of this function passed it while being wrong - three returning an empty
set, one over-retiring, one under-retiring systematically. Every one was caught by a real
registry or by review, none by the unit suite alone. So the shapes those registries had
are what this file is for, and each is kept here as a lineage it builds rather than as a
number read off a machine:

| shape | measured on | retires | what it catches |
|---|---|---:|---|
| `transitive_closure` | `etfs` 2026-08-25 | 30 | Four generations under one name. A form that finds the first edge and stops under-reports. |
| `independent_chains` | `us_firm_characteristics` 2026-08-25 | 135 | Four single-hop chains with uneven counts (30/3/30/72), so a form that stops at one chain misses the rest and an over-retiring form cannot coincidentally match. |
| `doubled_catalog` | `sp500_equity_option_analytics` 2026-08-25 | 123 | A doubled catalog: 915 prediction rows = 792 live + 123 retired, zero overlap. |
| `edge_outlives_rows` | `crypto_perps_funding` 2026-08-25 | 400 | The refit deleted generation A's `prediction_sets` rows and only the `official_population_members` record survives, so a form reading supersession out of `prediction_sets` returns empty here and correct on the others. |
| `dead_name_in_force` | `cme_futures` 2026-08-25 | 656 | A live population lists retired members. Four dead names left by two renames are in force under their own names and hold 178 identities that `linear` and `gbm` have refit past, so the global reading - retired by someone, listed by nobody in force - un-retires all 178 and the per-name reading does not. |
| `re_listed_generation` | `nasdaq100_microstructure` 2026-08-27 | 150 | A superseded generation that retires nothing. `linear-validation-v1` grew 16 members to 61 and re-listed all 16, so those 16 are superseded and still published; only `gbm-validation-v1` retires (150 of 150). A form comparing whole generations rather than members returns 166. |

**Why the shapes are built rather than read.** These were six assertions against the
canonical registries under `~/ml4t/artifacts`, which are shared, mutable and reset before
every retrain, so each count went red the moment anyone retrained and every agent learned to
read a red `test-unit` as environmental. That is the habit that lets a real failure through.
It is not a hypothetical drift either: measured 2026-09-03, `cme_futures` and
`crypto_perps_funding` hold **no supersedes edge at all** - their run logs were reset, every
population is an unsuperseded tip, and `superseded_members` correctly returns nothing there.
Two of the six shapes had ceased to exist in the registries the file was reading, so those
assertions had stopped testing the function some time before anyone noticed. A shape that is
built is fixed by construction, runs on a CI runner that has no `~/ml4t/artifacts`, and stays
the shape it was measured as.

**Why a built shape is not the fixture that let five wrong forms through.** That suite built
*simple* populations - one name, one edge - and the wrong forms agree with the right one
there. What separates them is structure, and structure is what is transcribed below.
`test_every_wrong_form_is_separated_by_some_shape` holds the four wrong readings as
executable functions and requires each to be caught, so the discriminating power is asserted
rather than asserted-about: delete a shape and that test says which reading stops being
covered.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path

import pytest

from case_studies.research.population import superseded_members, superseded_members_at


@dataclass(frozen=True)
class Generation:
    # 中文说明
    # 一个已发布世代：名称、所列成员，以及它替代了哪一代。
    """One published generation: what it is called, what it lists, what it replaced."""

    name: str
    population_hash: str
    supersedes_hash: str | None
    members: tuple[str, ...]


@dataclass(frozen=True)
class Shape:
    # 中文说明
    # 一条谱系，以及它必须得出的答案。
    #
    # ``registered`` 表示 ``prediction_sets`` 持有的内容。它不能直接取所有成员的并集，因重新拟合可能删除上一代的记录行、只保留成员登记；这正是 ``edge_outlives_rows`` 的全部特点。
    """A lineage, and the answer it must produce.

    ``registered`` is what ``prediction_sets`` holds. It is not the union of the members:
    a refit may delete the rows of the generation it replaced and keep only the membership
    record, which is the whole of ``edge_outlives_rows``.
    """

    why: str
    generations: tuple[Generation, ...]
    retired: frozenset[str]
    registered: frozenset[str]


def _ids(prefix: str, count: int, *, start: int = 0) -> tuple[str, ...]:
    # 中文说明
    # 生成 ``count`` 个各不相同且跨运行稳定的十二字符成员哈希。
    """``count`` distinct twelve-character member hashes, stable across runs."""
    return tuple(f"{prefix}{index:08d}" for index in range(start, start + count))


def _chain(name: str, generations: list[tuple[str, tuple[str, ...]]]) -> list[Generation]:
    # 中文说明
    # 同一名称的历代记录，每一代都取代前一代。
    """A single name's generations, each superseding the one before it."""
    built: list[Generation] = []
    previous: str | None = None
    for population_hash, members in generations:
        built.append(Generation(name, population_hash, previous, members))
        previous = population_hash
    return built


def _shape_transitive_closure() -> Shape:
    # 中文说明
    # `etfs`：一个名称、四代，每一代都完全取代上一代。
    """`etfs`: one name, four generations, each replacing the last outright."""
    a, b, c, d = (_ids("e", 10, start=index * 10) for index in range(4))
    generations = _chain(
        "etfs-gbm-validation-v1",
        [("e0000000a", a), ("e0000000b", b), ("e0000000c", c), ("e0000000d", d)],
    )
    return Shape(
        why="a form that follows one edge and stops reports 10 of the 30",
        generations=tuple(generations),
        retired=frozenset(a + b + c),
        registered=frozenset(a + b + c + d),
    )


def _shape_independent_chains() -> Shape:
    # 中文说明
    # `us_firm_characteristics`：四个名称，各有一条替代关系，成员数不相等。
    """`us_firm_characteristics`: four names, one edge each, uneven counts."""
    generations: list[Generation] = []
    retired: set[str] = set()
    registered: set[str] = set()
    for index, (family, count) in enumerate(
        [("cae", 30), ("ipca", 3), ("sae", 30), ("tabular_dl", 72)]
    ):
        old = _ids(f"u{index}o", count)
        new = _ids(f"u{index}n", count)
        generations += _chain(
            f"us_firm_characteristics-{family}-validation-v1",
            [(f"u{index}0000000", old), (f"u{index}1000000", new)],
        )
        retired |= set(old)
        registered |= set(old) | set(new)
    return Shape(
        why="a form that stops at the first chain reports at most 72 of the 135",
        generations=tuple(generations),
        retired=frozenset(retired),
        registered=frozenset(registered),
    )


def _shape_doubled_catalog() -> Shape:
    # 中文说明
    # `sp500_equity_option_analytics`：两代的记录都完整，且在目录中仍为当前记录。
    """`sp500_equity_option_analytics`: both generations complete and current."""
    old = _ids("s0", 123)
    new = _ids("s1", 792)
    generations = _chain(
        "sp500_equity_option_analytics-sdf-validation-v1",
        [("s000000000", old), ("s100000000", new)],
    )
    return Shape(
        why="915 catalog rows are 792 live plus 123 retired, and a sweep on the catalog "
        "alone takes both",
        generations=tuple(generations),
        retired=frozenset(old),
        registered=frozenset(old) | frozenset(new),
    )


def _shape_edge_outlives_rows() -> Shape:
    # 中文说明
    # `crypto_perps_funding`：重新拟合删除了旧行，但保留替代关系。
    """`crypto_perps_funding`: the refit deleted the rows and kept the edge."""
    old = _ids("c0", 400)
    new = _ids("c1", 400)
    generations = _chain(
        "crypto_perps_funding-gbm-validation-v1",
        [("c000000000", old), ("c100000000", new)],
    )
    return Shape(
        why="nothing of generation A is left in prediction_sets, so a form reading "
        "supersession out of the rows returns nothing retired",
        generations=tuple(generations),
        retired=frozenset(old),
        registered=frozenset(new),
    )


def _shape_dead_name_in_force() -> Shape:
    # 中文说明
    # `cme_futures`：两次更名后留下四个仍生效的名称，依然列出已退役的标识。
    #
    # 旧名称从未被取代，因为单纯更名不会建立替代关系。它们因此仍认可发布当日所列成员，其中就包括 `linear` 和 `gbm` 后来重新拟合时已经淘汰的 178 个标识。
    """`cme_futures`: two renames left four names in force listing retired identities.

    The dead names were never superseded - a rename does not supersede anything - so they
    stand behind the members they listed on the day they were published, including the 178
    that `linear` and `gbm` have since refit past.
    """
    linear_old, linear_new = _ids("m0o", 328), _ids("m0n", 328)
    gbm_old, gbm_new = _ids("m1o", 328), _ids("m1n", 328)
    generations = _chain(
        "cme_futures-linear-validation-v1",
        [("m000000000", linear_old), ("m010000000", linear_new)],
    ) + _chain(
        "cme_futures-gbm-validation-v1",
        [("m100000000", gbm_old), ("m110000000", gbm_new)],
    )
    # 四个遗留下来的名称仍有效，共列出 178 个已退役标识。
    leftovers = [
        ("cme_futures-linear-validation-v0", "m200000000", linear_old[:50]),
        ("cme_futures-linear-preflight-v1", "m210000000", linear_old[50:89]),
        ("cme_futures-gbm-validation-v0", "m300000000", gbm_old[:50]),
        ("cme_futures-gbm-preflight-v1", "m310000000", gbm_old[50:89]),
    ]
    generations += [
        Generation(name, population_hash, None, members)
        for name, population_hash, members in leftovers
    ]
    return Shape(
        why="the global reading un-retires the 178 identities a dead name still lists",
        generations=tuple(generations),
        retired=frozenset(linear_old + gbm_old),
        registered=frozenset(linear_old + linear_new + gbm_old + gbm_new),
    )


def _shape_re_listed_generation() -> Shape:
    # 中文说明
    # `nasdaq100_microstructure`：一条替代关系使其成员全部退役，另一条则没有成员退役。
    """`nasdaq100_microstructure`: one edge retires everything, the other nothing."""
    gbm_old = _ids("n0o", 150)
    gbm_new = _ids("n0n", 500)
    linear_old = _ids("n1o", 16)
    linear_new = linear_old + _ids("n1n", 45)
    generations = _chain(
        "nasdaq100_microstructure-gbm-validation-v1",
        [("n000000000", gbm_old), ("n010000000", gbm_new)],
    ) + _chain(
        "nasdaq100_microstructure-linear-validation-v1",
        [("n100000000", linear_old), ("n110000000", linear_new)],
    )
    return Shape(
        why="retiring superseded generations wholesale reports 166, which retires 16 "
        "identities linear-validation-v1 still publishes",
        generations=tuple(generations),
        retired=frozenset(gbm_old),
        registered=frozenset(gbm_old + gbm_new + linear_new),
    )


SHAPES: dict[str, Shape] = {
    "transitive_closure": _shape_transitive_closure(),
    "independent_chains": _shape_independent_chains(),
    "doubled_catalog": _shape_doubled_catalog(),
    "edge_outlives_rows": _shape_edge_outlives_rows(),
    "dead_name_in_force": _shape_dead_name_in_force(),
    "re_listed_generation": _shape_re_listed_generation(),
}

# 保留登记库实测得到的计数，因为文档字符串中的表格记录了每种结构的定义。如果修改结构却没有同步更新相应表格行，这里就会失败，防止测试悄悄变成测量别的结构。
RETIRED_PREDICTIONS = {
    "transitive_closure": 30,
    "independent_chains": 135,
    "doubled_catalog": 123,
    "edge_outlives_rows": 400,
    "dead_name_in_force": 656,
    "re_listed_generation": 150,
}


def _write_registry(root: Path, shape: Shape) -> Path:
    # 中文说明
    # 按读取方查询的模式，将 `shape` 写入 `root` 下的登记库。
    """Write `shape` into a registry at `root`, in the schema the readers query."""
    run_log = root / "run_log"
    run_log.mkdir(parents=True, exist_ok=True)
    db_path = run_log / "registry.db"
    with sqlite3.connect(db_path) as db:
        db.executescript(
            """
            CREATE TABLE official_populations (
                population_hash  TEXT PRIMARY KEY,
                name             TEXT NOT NULL,
                member_kind      TEXT NOT NULL,
                snapshot_json    TEXT NOT NULL,
                supersedes_hash  TEXT REFERENCES official_populations(population_hash),
                created_at       TEXT NOT NULL
            );
            CREATE TABLE official_population_members (
                population_hash TEXT NOT NULL REFERENCES official_populations(population_hash),
                member_hash     TEXT NOT NULL,
                ordinal         INTEGER NOT NULL,
                PRIMARY KEY (population_hash, ordinal),
                UNIQUE (population_hash, member_hash)
            );
            CREATE TABLE prediction_sets (
                prediction_hash     TEXT PRIMARY KEY,
                training_hash       TEXT NOT NULL,
                checkpoint_value    INTEGER,
                checkpoint_kind     TEXT,
                split               TEXT NOT NULL,
                created_at          TEXT NOT NULL
            );
            """
        )
        for generation in shape.generations:
            db.execute(
                "INSERT INTO official_populations VALUES (?, ?, 'prediction', '{}', ?, "
                "'2026-08-25T00:00:00')",
                (generation.population_hash, generation.name, generation.supersedes_hash),
            )
            db.executemany(
                "INSERT INTO official_population_members VALUES (?, ?, ?)",
                [
                    (generation.population_hash, member, ordinal)
                    for ordinal, member in enumerate(generation.members)
                ],
            )
        db.executemany(
            "INSERT INTO prediction_sets VALUES (?, 't', NULL, NULL, 'validation', "
            "'2026-08-25T00:00:00')",
            [(member,) for member in sorted(shape.registered)],
        )
    return root


@pytest.fixture
def registry(request: pytest.FixtureRequest, tmp_path: Path) -> Path:
    # 中文说明
    # 获取测试参数中所指结构的案例目录。
    """The case directory for the shape named by the test's parameter."""
    return _write_registry(tmp_path / request.param, SHAPES[request.param])


class _SingleRootStudy:
    # 中文说明
    # 构造 `superseded_members` 需要的对象，并指向同一个登记库根目录。
    #
    # 生产案例没有单独的工作区：`study.root` 与 `study.release_case_root` 是同一目录。这些登记库所使用的就是这种配置。
    """The shape `superseded_members` needs, pointed at one registry root.

    A production case study has no workspace: `study.root` and `study.release_case_root`
    are the same directory, which is the configuration these registries are in.
    """

    read_only = False

    def __init__(self, root: Path) -> None:
        self.root = root

    @property
    def release_case_root(self) -> Path:
        return self.root


# 将四种错误的判断规则写成可执行函数，以便实际检验某种谱系结构能否检出对应的错误，而不只是把这一点写在注释里。每个函数接受的谱系都采用 `_lineage` 返回的格式。


def _by_name(
    rows: list[tuple[str, str, str | None]],
) -> dict[str, list[tuple[str, str | None]]]:
    grouped: dict[str, list[tuple[str, str | None]]] = {}
    for population_hash, name, supersedes in rows:
        grouped.setdefault(name, []).append((population_hash, supersedes))
    return grouped


def _wrong_one_edge_only(rows, members) -> frozenset[str]:
    # 中文说明
    # 仅退役被最新一代直接替代的那一代。
    """Retire only the generation the tip directly replaced."""
    retired: set[str] = set()
    for generations in _by_name(rows).values():
        superseded = {s for _, s in generations if s is not None}
        for population_hash, supersedes in generations:
            if population_hash not in superseded and supersedes is not None:
                retired |= members.get(supersedes, set())
    return frozenset(retired)


def _wrong_first_chain_only(rows, members) -> frozenset[str]:
    # 中文说明
    # 得出一个名称的结果后就停止。
    """Answer for one name and stop."""
    for name in sorted(_by_name(rows)):
        answer = _wrong_whole_generation(
            [row for row in rows if row[1] == name],
            members,
        )
        if answer:
            return answer
    return frozenset()


def _wrong_global(rows, members) -> frozenset[str]:
    # 中文说明
    # 同时跨所有名称判断：某处曾将其退役，且没有任何仍有效的总体列出它。
    """Retired by someone, and listed by nobody in force - across all names at once."""
    superseded = {row[2] for row in rows if row[2] is not None}
    in_force = {row[0] for row in rows if row[0] not in superseded}
    listed = set().union(*(members.get(h, set()) for h in in_force)) if in_force else set()
    retired_somewhere = (
        set().union(*(members.get(h, set()) for h in superseded)) if superseded else set()
    )
    return frozenset(retired_somewhere - listed)


def _wrong_whole_generation(rows, members) -> frozenset[str]:
    # 中文说明
    # 被替代世代的每个成员都予以退役，不理会新一代是否再次列出它。
    """Retire every member of a superseded generation, re-listed or not."""
    superseded = {row[2] for row in rows if row[2] is not None}
    return frozenset(
        set().union(*(members.get(h, set()) for h in superseded)) if superseded else set()
    )


def _wrong_from_prediction_rows(rows, members, registered: frozenset[str]) -> frozenset[str]:
    # 中文说明
    # 从数据行推导替代关系，忽略成员登记记录。
    """Derive supersession from the rows rather than from the membership record."""
    return frozenset(_wrong_whole_generation(rows, members) & registered)


# 为每条错误规则指定专门用于检出它的那种结构。显式命名能确保各结构都有实际作用：若把 `re_listed_generation` 简化得失去了原有特点，比较整代的那行测试就会失败，其他结构不会悄悄补上这项覆盖。
WRONG_FORMS = {
    "one edge only": (_wrong_one_edge_only, "transitive_closure"),
    "first chain only": (_wrong_first_chain_only, "independent_chains"),
    "global reading": (_wrong_global, "dead_name_in_force"),
    "whole generation": (_wrong_whole_generation, "re_listed_generation"),
}


def _lineage_of(shape: Shape) -> tuple[list[tuple[str, str, str | None]], dict[str, set[str]]]:
    rows = [(g.population_hash, g.name, g.supersedes_hash) for g in shape.generations]
    members = {g.population_hash: set(g.members) for g in shape.generations}
    return rows, members


@pytest.mark.parametrize("registry", sorted(SHAPES), indirect=True)
def test_retired_prediction_count(registry: Path) -> None:
    # 中文说明
    # 得到的退役集合必须与该结构的实测集合完全相同。
    #
    # 既检查标识也检查数量：如果只看数量，错误地退役了额外成员的实现可能碰巧总数一致。设置 `independent_chains` 正是为排除这种巧合。
    """The retired set is exactly the one the shape was measured to have.

    Both the identities and the count: a count alone is satisfied by an over-retiring form
    that happens to land on the same total, which is the coincidence
    `independent_chains` exists to rule out.
    """
    shape = SHAPES[registry.name]
    retired = superseded_members(_SingleRootStudy(registry), member_kind="prediction")
    assert retired == shape.retired
    assert len(retired) == RETIRED_PREDICTIONS[registry.name]


@pytest.mark.parametrize("registry", sorted(SHAPES), indirect=True)
def test_retired_members_were_registered_and_are_not_still_published(registry: Path) -> None:
    # 中文说明
    # 对每一种结构都检验这些计数背后的不变量。
    #
    # 退役涉及登记库所知道的标识；某名称仍在发布的成员不能计入该名称的退役集合。由于有 `dead_name_in_force`，后一条要针对*发布名称*自身的世代来判断。如果对所有仍有效的总体一起判断，那么更名后遗留的总体确实还列着已退役标识，这正是本函数要排除的错误判断。
    """The invariant behind the counts, asserted on every shape.

    Retirement is a claim about identities the registry knows, and nothing a name still
    stands behind may be in it. `dead_name_in_force` is why the second half is stated
    against the generations of the *publishing* name rather than against every population
    in force: a population left over by a rename does list retired identities, and that is
    the reading this function exists to refuse.
    """
    shape = SHAPES[registry.name]
    rows, members = _lineage_of(shape)
    retired = superseded_members(_SingleRootStudy(registry), member_kind="prediction")

    every_member = set().union(*members.values())
    assert retired <= every_member

    for generations in _by_name(rows).values():
        superseded = {s for _, s in generations if s is not None}
        published = set().union(
            *(members[h] for h, _ in generations if h not in superseded),
            set(),
        )
        assert not (published & retired & set().union(*(members[h] for h in superseded), set())), (
            "a name is listing identities it also retired, which no reading of the lineage allows"
        )


@pytest.mark.parametrize(
    ("form", "wrong", "shape_name"), [(k, *v) for k, v in sorted(WRONG_FORMS.items())]
)
def test_a_named_shape_separates_each_wrong_form(form: str, wrong, shape_name: str) -> None:
    # 中文说明
    # 每条错误规则都应由专为检出它而设置的结构揭露。
    #
    # 直接读取真实谱系时天然保留其辨别力，自行构造的谱系则必须验证这一点。若编辑时把结构简化，这里会指出哪项错误判断不再能被检出，避免因另一种结构恰好也覆盖了它，六项测试竟然全部通过。
    """Each wrong reading is caught, by the shape that is here to catch it.

    This is what a built lineage has to earn that a read one had for free. Flattening a
    shape while editing it shows up here as the reading it was carrying, rather than as
    six tests that still pass because another shape happens to cover it.
    """
    shape = SHAPES[shape_name]
    assert wrong(*_lineage_of(shape)) != shape.retired, (
        f"{shape_name} no longer distinguishes the {form!r} reading from the right one"
    )


def test_the_prediction_row_reading_is_separated_by_the_deleted_generation() -> None:
    # 中文说明
    # `edge_outlives_rows` 是唯一一种数据行与成员登记记录不一致的结构。
    #
    # 从 `prediction_sets` 推导替代关系的实现只会在该结构中返回空退役集，在所有其他结构中都正确。这是唯一必须围绕删除事件而非仅围绕谱系搭建测试结构的错误规则。
    """`edge_outlives_rows` is the only shape where the rows and the record disagree.

    A form deriving supersession from `prediction_sets` returns nothing retired there and
    is right everywhere else, so it is the one wrong reading that needs a shape built
    around a deletion rather than around a lineage.
    """
    shape = SHAPES["edge_outlives_rows"]
    rows, members = _lineage_of(shape)
    assert _wrong_from_prediction_rows(rows, members, shape.registered) == frozenset()
    assert shape.retired


def test_a_retired_generation_and_the_live_catalog_do_not_overlap() -> None:
    # 中文说明
    # 从目录一侧观察，两代并存时会看到什么。
    #
    # `doubled_catalog` 将两代都保留为完整且当前的数据行，因此回测扫描的数目是两代之和。验证互不相交，而非只检查总数，才能说明退役集合恰好是完整的一代，并非任意子集。
    #
    # 只要 `retired <= registered`，单凭计数就能推出 `len(registered - retired) == len(registered) - len(retired)`。对任意子集这都成立，断言不可能失败，所以没有检验作用。值得验证的是，该名称仍在发布的成员没有一个同时被它退役。
    """What the doubling looks like from the catalog's side.

    `doubled_catalog` holds both generations as complete, current rows, so the count a
    backtest would sweep is the sum. Asserting the disjointness rather than the totals is
    what says the retired set is a clean second generation and not an arbitrary subset.

    `len(registered - retired) == len(registered) - len(retired)` follows from
    `retired <= registered` by counting alone: it holds for any subset whatsoever and
    cannot fail, so it asserts nothing. What is worth checking is that nothing this name
    still publishes is also something it retired.
    """
    shape = SHAPES["doubled_catalog"]
    rows, members = _lineage_of(shape)
    retired = shape.retired

    assert retired
    assert retired <= shape.registered
    assert len(shape.registered) == 915
    superseded = {row[2] for row in rows if row[2] is not None}
    in_force = {row[0] for row in rows if row[0] not in superseded}
    live = set().union(*(members[h] for h in in_force))
    assert len(live) == 792
    assert not (live & retired)


def test_an_edge_outlives_the_rows_it_retired(tmp_path: Path) -> None:
    # 中文说明
    # `edge_outlives_rows`：重新拟合删除了旧行，却保留了成员记录。
    #
    # `prediction_sets` 中已经没有 A 代的任何行，只有 `official_population_members` 依然列出它，因而历史替代关系仍可追溯。从预测行推导替代关系的实现仅会在这里返回空集，在其他结构中都正确。本用例就是为了检出这个错误。
    """`edge_outlives_rows`: the refit deleted the rows and kept the membership record.

    Nothing of generation A is left in `prediction_sets`; only
    `official_population_members` still lists it, which is what keeps the edge readable as
    history. A form that derives supersession from the prediction rows returns empty here
    and correct everywhere else, which is the failure this case exists to catch.
    """
    shape = SHAPES["edge_outlives_rows"]
    root = _write_registry(tmp_path / "edge_outlives_rows", shape)
    retired = superseded_members(_SingleRootStudy(root), member_kind="prediction")
    assert retired
    with sqlite3.connect(root / "run_log" / "registry.db") as db:
        registered = {row[0] for row in db.execute("SELECT prediction_hash FROM prediction_sets")}
    assert not (retired & registered)


def test_a_dead_name_still_in_force_does_not_un_retire_what_it_lists(tmp_path: Path) -> None:
    # 中文说明
    # `dead_name_in_force` 用一个足以让全局规则失败的谱系来检验逐名称规则。
    #
    # `linear` 和 `gbm` 在现名之前使用过旧名称，而旧名称从未被取代。更名会使其继续生效，仍列出生产者随后重新拟合时已淘汰的成员。因此两条规则从构造上就会不同，差别恰好是下方断言的重叠部分：发布这些标识的名称已将其退役，另一个尚未被取代的总体却仍列出它们。
    #
    # 断言只要求重叠非空，因为重叠规模取决于拟合了多少配置，重新运行后可能变化。这种结构要验证的，是旧名称确实还列有已退役成员。
    """`dead_name_in_force` measures the per-name rule against a lineage that defeats the global one.

    `linear` and `gbm` were published under earlier names before the current one, and those
    earlier names were never superseded - a rename leaves them in force, listing members
    their producer has since refit past. So the two readings disagree by construction, and
    the disagreement is exactly the overlap asserted below: identities that are retired
    under the name that published them and listed by a population nothing supersedes.

    The assertion is on the overlap being non-empty, not on its size, because the size is a
    property of how many configurations were fitted and would move under a re-run; that a
    dead name lists retired members at all is the property this shape contributes.
    """
    shape = SHAPES["dead_name_in_force"]
    root = _write_registry(tmp_path / "dead_name_in_force", shape)
    rows, members = _lineage_of(shape)
    retired = superseded_members(_SingleRootStudy(root), member_kind="prediction")
    assert retired

    superseded = {row[2] for row in rows if row[2] is not None}
    in_force = {row[0] for row in rows if row[0] not in superseded}
    listed_by_something_in_force = set().union(*(members[h] for h in in_force))

    # 全局规则只保留所有生效总体都不再列出的标识。`superseded_members` 返回逐名称规则的结果，此处两者不同。
    assert _wrong_global(rows, members) < retired, "no live population lists a retired identity"

    un_retired = retired & listed_by_something_in_force
    assert len(un_retired) == 178
    holders = {name for h, name, _ in rows if h in in_force and members[h] & un_retired}
    assert holders, "the overlap has no holder, so this shape no longer tests the rule"
    assert all(
        name not in ("cme_futures-linear-validation-v1", "cme_futures-gbm-validation-v1")
        for name in holders
    ), "a name is listing identities it also retired, which no reading of the lineage allows"


def test_a_superseded_generation_whose_members_are_all_re_listed_retires_none(
    tmp_path: Path,
) -> None:
    # 中文说明
    # 用于区分逐成员比较和整代比较的案例。
    #
    # `re_listed_generation` 有两条替代关系。`gbm-validation-v1` 用完全不重叠的 500 个成员替换 150 个旧成员，因此全部 150 个均退役。`linear-validation-v1` 从 16 个成员扩至 61 个，保留了原先全部 16 个，所以被替代的那一代没有任何成员退役。
    # - 该名称取代了那个*快照*，但仍继续发布其中的那些标识。
    #
    # 如果把被替代世代的成员整体退役，这里就会返回 166。
    """The case that separates member-wise comparison from whole-generation comparison.

    `re_listed_generation` carries two supersedes edges. `gbm-validation-v1` replaced 150
    members with a disjoint 500 and retires all 150. `linear-validation-v1` grew 16 members
    to 61 and kept every one of the 16, so its superseded generation retires nothing at all
    - the name moved past that *snapshot*, not past those identities.

    A form that retires a superseded generation wholesale returns 166 here.
    """
    shape = SHAPES["re_listed_generation"]
    root = _write_registry(tmp_path / "re_listed_generation", shape)
    rows, members = _lineage_of(shape)
    retired = superseded_members(_SingleRootStudy(root), member_kind="prediction")
    assert len(retired) == 150

    superseded = {row[2] for row in rows if row[2] is not None}
    assert len(superseded) == 2, "both names must have refit for this case to be the one described"
    wholesale = _wrong_whole_generation(rows, members)
    assert len(wholesale) == 166
    assert retired < wholesale, (
        "retiring superseded generations wholesale would retire 16 identities that "
        "linear-validation-v1 still publishes"
    )


@pytest.mark.parametrize("registry", sorted(SHAPES), indirect=True)
def test_superseded_members_at_answers_for_the_root_it_is_given(registry: Path) -> None:
    # 中文说明
    # 当笔记本只持有目录、没有研究对象时，使用按根目录查询的形式。
    #
    # `14_backtest` 特意通过 `prediction_rows_at(CASE_DIR)` 读取目录，避免运行 `Study.open`，也避免 `activate()` 在执行途中将笔记本指向别处。如果在这里通过研究对象查询谱系，答案将来自激活操作所选的登记库，退役集合与它要筛选的目录就可能来自不同的库。指定同一根目录，同一种归约就应得到同一结果。
    """The root-based form a notebook uses when it holds a directory and no study.

    `14_backtest` reads its catalog through `prediction_rows_at(CASE_DIR)` precisely so that
    no `Study.open` runs and no `activate()` re-points the notebook mid-run. Asking the
    lineage question through a study there would answer for whichever registry the activation
    selected, so the retired set and the catalog it filters could describe different
    registries. Same reduction, same answer, one named root.
    """
    assert superseded_members_at(registry, member_kind="prediction") == superseded_members(
        _SingleRootStudy(registry), member_kind="prediction"
    )


def test_superseded_members_at_is_empty_for_a_root_holding_no_registry(tmp_path: Path) -> None:
    # 中文说明
    # 读者的新克隆里没有登记库，属于正常状态。
    #
    # 需要区分“从未写入任何世代”和“查询无法读取”。前者应返回空结果，后者必须抛错：如果吞掉读取错误，看上去就与筛选后无退役成员完全相同，所有已退役行都会被悄悄接纳。
    """A reader's clean clone has no registry, and that is not an error.

    The distinction that matters is between "no generation was ever written" and "the query
    could not read". The first is answered with nothing; the second must raise, because a
    swallowed failure here is indistinguishable from a clean filter and would silently admit
    every retired row.
    """
    assert superseded_members_at(tmp_path, member_kind="prediction") == frozenset()
