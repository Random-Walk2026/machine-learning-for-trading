# 中文说明
# 以可检查的形式表达 ``overrides.yaml`` 中 ``skip: true`` 所声称成立的条件。
#
# ``skip_reason`` 是文字说明，而文字说明本身不会让测试失败。无论理由成立、已经过时，还是从未成立，测试套件都会通过。因此，即使跳过的理由有误，相应的笔记本也会一直被排除在 CI 之外，且没有任何提示。撰写本文时，这份文件里有三条理由有误：一条提到的测试夹具几个月前就已就位，一条描述的拒绝执行异常并不会由笔记本抛出，还有一条跳过了一个能通过测试的笔记本。
#
# 因此，每个跳过项都在文字说明旁声明其理由所依赖的条件：
#
#     15_causal_estimation/10_case_study_insights:
#       skip: true
#       skip_reason: "..."
#       skip_blocker:
#         absent_fixture_path: futures/market/contract_definitions.parquet
#
# 条件仍成立时，``blocker_unmet_reason`` 返回跳过的理由；条件一旦失效，就返回 ``None``。只有在它返回理由时才会跳过测试。因此，只要夹具里有了相应文件、镜像里有了相应模块，或注册表里有了可选的候选项，跳过项就会自动失效，无须编辑任何文件。``tests/test_skip_blockers.py`` 会在发现失效的声明时让构建失败，这样就能通过测试失败看到跳过项已失效，不会悄无声息地留下测试缺口。
#
# 这与 ``tests/awaiting_rebuild.py`` 使用的是同一套机制，只是检查的注册表不同。后者以 ``ML4T_ARTIFACT_ROOT`` 为准，检查的是维护者自己的产物。``overrides.yaml`` 在 ``case_studies/sp500_options/11_model_analysis`` 条目下记录了为何不宜用它判断与 CI 夹具有关的跳过条件：在任何运行过模型的工作站上，根据维护者的注册表检查都会显示条件已满足，而作业实际使用的夹具里却仍然空空如也。这里的所有检查都以夹具为准：检查文件时使用 ``ML4T_DATA_PATH``，检查注册表时使用已填入初始数据的 ``ML4T_OUTPUT_DIR``。只有当 ``ML4T_DATA_PATH`` 指向 ``ml4t/third-edition-test-data`` 的检出副本时，它才代表夹具。在这台工作站上，它指向维护者的完整数据集，其中包含三条声明指出夹具所缺少的原始抓包文件。因此，如果数据根目录不属于该检出副本，就会抛出 ``NotTheFixture``，而不会据此判断夹具的内容。
#
# **条件必须反映夹具本身的属性，而不能反映作业正在构建的工作区的属性。**
# 系统在笔记本测试运行时才检查阻塞条件，而 ``cs-*`` 作业会在同一个工作区中依次运行案例研究的各个阶段，因此到了后面的阶段，前面各阶段注册的内容都已存在。最初的版本为 fx_pairs 的留出集笔记本声明了 ``no_canonical_selection``。检查正确识别出这些笔记本单独运行时会拒绝执行，但在作业中，前面的阶段会注册一个在验证中排名第 1 的可选候选项。于是阻塞条件在作业中途失效，跳过被解除，三个笔记本全都因最初的理由中指出的情况而失败：夹具没有提供所需的候选集。夹具始终不包含某个指定名称的集合或总体，这是稳定的条件，而“注册表当前能解析出什么”则会变化。
#
# 有两类条件无法在运行过程中判定，声明会明确说明这一点：
# ``external``（运行器缺少某项服务、凭据或设备）和
# ``fixture_shortfall``（精简后的数据集无法包含笔记本所需的内容）。``test_skip_blockers.py`` 会检查这两类声明：``external`` 不得列入每次提交都运行的测试层级，``fixture_shortfall`` 则必须注明上一次通过运行笔记本确认其理由的日期。
"""The condition a ``skip: true`` in ``overrides.yaml`` is claiming, in checkable form.

A ``skip_reason`` is prose, and prose does not fail. The suite is green whether the reason is
sound, stale, or was never true, so the notebook behind a wrong reason stays out of CI with
nothing to say so. Three of the reasons on this file were wrong when this was written: one
named a fixture that has been present for months, one described a refusal the notebook does
not raise, and one covered a notebook that passes.

So every skip declares the condition its reason rests on, beside the prose:

    15_causal_estimation/10_case_study_insights:
      skip: true
      skip_reason: "..."
      skip_blocker:
        absent_fixture_path: futures/market/contract_definitions.parquet

``blocker_unmet_reason`` returns a reason while the condition still holds and ``None`` once it
has expired. The skip is honoured only while it returns a reason, so a fixture that grows the
file, an image that gains the module, or a registry that gains a selectable candidate retires
the skip with no edit to any file - and ``tests/test_skip_blockers.py`` fails the build on a
declaration that has expired, so the retirement is a red test rather than a quiet gap.

This is ``tests/awaiting_rebuild.py``'s mechanism pointed at a different registry. That one
measures against ``ML4T_ARTIFACT_ROOT``, the maintainer's own artifacts; ``overrides.yaml``
records at ``case_studies/sp500_options/11_model_analysis`` why that is the wrong instrument
for a skip about the CI fixture - a condition over the maintainer's registry reads as satisfied
on any workstation that has run the models while the fixture the job runs against still holds
nothing. Everything here is measured against the fixture: ``ML4T_DATA_PATH`` for files and the
seeded ``ML4T_OUTPUT_DIR`` for registries. ``ML4T_DATA_PATH`` is only the fixture where it
resolves to a checkout of ``ml4t/third-edition-test-data``; it is the maintainer's full dataset
on this workstation, which carries the raw captures three declarations say the fixture lacks, so
a root that is not that checkout raises ``NotTheFixture`` rather than answering for it.

**A condition has to be a property of the FIXTURE, not of the workspace the job is building.**
The blocker is evaluated at the moment the notebook's test runs, and a ``cs-*`` job runs a case
study's stages in order into one workspace, so anything the earlier stages register is there by
the time a late stage is reached. The first version of this declared
``no_canonical_selection`` for the fx_pairs holdout notebooks; their standalone refusal was
measured correctly, but in the job the stages above them register a selectable validation
rank-1, the blocker expired mid-job, the skip lifted, and all three failed on the condition
their ORIGINAL reason had named - a candidate set the fixture does not ship. A named set or
population the fixture never carries is stable in a way "what the registry currently resolves"
is not.

Two kinds cannot be decided from inside the run and say so rather than pretending:
``external`` (a service, credential or device the runner does not have) and
``fixture_shortfall`` (a reduction that cannot carry what the notebook needs). Both are
inspected by ``test_skip_blockers.py`` - ``external`` must be off the per-commit tier, and
``fixture_shortfall`` must carry the date its reason was last confirmed by running the
notebook.
"""

from __future__ import annotations

import os
import sqlite3
import subprocess
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any

DECIDABLE_KINDS = (
    "absent_fixture_path",
    "no_canonical_selection",
    "absent_population",
    "absent_candidate_set",
)
UNDECIDABLE_KINDS = ("external", "fixture_shortfall")
KINDS = DECIDABLE_KINDS + UNDECIDABLE_KINDS


class UndecidableHere(Exception):
    # 中文说明
    # 阻塞条件确实存在，但无法在当前进程中判断。
    """The blocker is real but cannot be evaluated in this process."""


class NotTheFixture(UndecidableHere):
    # 中文说明
    # 已解析出数据根目录，但它并非声明所指的 CI 夹具。
    #
    # 这种情况与 ``UndecidableHere`` 的其他情况分开，因为两者需要不同的处理方式：“夹具已就位，但初始化时没有生成注册表”意味着检查所依赖的对象发生了静默故障，应当明确报错；而“这台机器上存放的是另一个数据集”并非故障，只需报告这一情况。
    """A data root resolved, but it is not the CI fixture the declaration is about.

    Distinct from the rest of ``UndecidableHere`` because the two want different
    handling: "the fixture is here and the seeding produced no registry" is a silent
    failure of the thing the guard measures against and should be loud, while "this
    machine holds a different dataset" is not a fault at all and should report.
    """


def declared_kind(declaration: dict) -> str:
    # 中文说明
    # 返回声明指定的唯一类型；如果没有指定或指定了多个类型，则抛出异常。
    """The single kind a declaration names, or raise."""
    named = [kind for kind in KINDS if kind in declaration]
    if len(named) != 1:
        raise ValueError(
            f"skip_blocker must name exactly one of {', '.join(KINDS)}; got {sorted(declaration)}"
        )
    return named[0]


# : CI 夹具检出自此仓库。所有挂载该夹具的地方都使用
# : ``actions/checkout`` 按 ``ref: ci`` 检出（见 ``.github/workflows/*.yml``，此配置由
# : ``tests/test_ci_records_the_fixture_it_read.py`` 锁定），且 ``ML4T_DATA_PATH`` 指向
# : 该检出副本的 ``data/``。其他数据根目录均不属于此仓库的检出副本。
_FIXTURE_REPO = "third-edition-test-data"


def _checkout_remote(directory: Path) -> str | None:
    # 中文说明
    # 返回 *directory* 所在检出副本的 ``origin`` URL；若目录不在检出副本中或没有该 URL，则返回 None。
    #
    # ``git config`` 会从 *directory* 向上查找，因此无论传入数据根目录，还是其上层的检出副本根目录，都能查询该 URL。
    """``origin``'s URL for the checkout *directory* is inside, or None for neither.

    ``git config`` walks up from *directory*, so this answers for the data root as well
    as for the checkout root above it.
    """
    try:
        completed = subprocess.run(
            ["git", "-C", str(directory), "config", "--get", "remote.origin.url"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.strip() or None


def is_ci_fixture(root: Path) -> bool:
    # 中文说明
    # 判断 *root* 是否为 CI 夹具的数据目录树，而非其他数据根目录。
    """Whether *root* is the CI fixture's data tree rather than some other data root."""
    return _FIXTURE_REPO in (_checkout_remote(root) or "")


def _fixture_root() -> Path | None:
    # 中文说明
    # 返回 CI 夹具的数据目录树；若当前进程未解析出数据根目录，则返回 None。
    #
    # 如果解析出的数据根目录不属于夹具，则抛出 ``NotTheFixture``。条件必须反映夹具本身的属性，而 ``_resolve_data_path`` 返回的是当前机器上实际可用的数据路径。在维护者的工作站上，该路径指向完整数据集，其中包含夹具有意省略的原始抓包文件和合约定义。因此，以它为准进行检查，曾将三条仍然有效的声明误判为已失效。这与本模块文档字符串中弃用 ``ML4T_ARTIFACT_ROOT`` 的原因相同，只是同样的错误发生在下一层的检查中。
    """The CI fixture's data tree, or None when this process resolved no data root.

    Raises ``NotTheFixture`` when a data root resolves and is not the fixture. A
    condition has to be a property of the fixture, and ``_resolve_data_path`` returns
    whatever this machine has: on the maintainer's workstation it is the full dataset,
    which carries the raw captures and contract definitions the fixture deliberately
    does not, so measuring against it called three live declarations expired. That is
    the same failure ``ML4T_ARTIFACT_ROOT`` is rejected for in this module's docstring,
    one instrument down.
    """
    from tests.conftest import _resolve_data_path

    root = _resolve_data_path()
    if root is None:
        return None
    if not is_ci_fixture(root):
        raise NotTheFixture(
            f"{root} is a data root but not a checkout of {_FIXTURE_REPO}, so a file "
            "under it says nothing about what the CI fixture ships"
        )
    return root


def _fixture_registry(case_study: str) -> Path | None:
    # 中文说明
    # 返回 CI 作业实际读取的注册表，而非维护者自己的注册表。
    """The registry the CI job actually reads, not the maintainer's."""
    output_dir = os.environ.get("ML4T_OUTPUT_DIR")
    if not output_dir:
        return None
    db = Path(output_dir) / case_study / "run_log" / "registry.db"
    return db if db.is_file() else None


def _distinct(db: Path, table: str, column: str) -> set[str] | None:
    # 中文说明
    # 返回 ``column`` 列中不重复的值；若表不存在、无从读取，则返回 None。
    """``column``'s distinct values, or None when the table is not there to read."""
    try:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    except sqlite3.OperationalError:
        return None
    try:
        if not con.execute(
            "select 1 from sqlite_master where type = 'table' and name = ?", (table,)
        ).fetchone():
            return None
        return {str(row[0]) for row in con.execute(f"select distinct {column} from {table}")}
    except sqlite3.DatabaseError:
        # 当前数据库模式无法读取的注册表，笔记本同样无法读取。
        return None
    finally:
        con.close()


def _names(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    return [str(name) for name in value]


def blocker_unmet_reason(declaration: dict) -> str | None:
    # 中文说明
    # 返回仍应跳过测试的理由；一旦跳过条件失效，就返回 ``None``。
    #
    # 如果判断条件所需的资源在当前进程中不可用，例如夹具根目录尚未填入数据，或应含有初始数据的注册表尚未构建，则抛出 ``UndecidableHere``。由调用方决定此时是“仍然跳过”（运行笔记本时）还是“不报告任何结果”（运行防护测试时）。两者都不能将其解读为“阻塞条件已消失”。
    """Why the skip still applies, or ``None`` once its condition has expired.

    Raises ``UndecidableHere`` when the condition needs something this process does not have -
    a fixture root that is not populated, or a seeded registry that has not been built. The
    caller decides whether that means "honour the skip" (a notebook run) or "report nothing"
    (the guard test), and neither is allowed to read it as "the blocker is gone".
    """
    kind = declared_kind(declaration)

    if kind == "absent_fixture_path":
        root = _fixture_root()
        if root is None:
            raise UndecidableHere("no ML4T_DATA_PATH to measure against")
        relative = str(declaration[kind])
        # 这里使用通配模式，因为条件通常是“没有符合这种模式的文件”，而非“这个确切路径不存在”。两者的区别会影响判断：IEX 笔记本通过 `load_iex_hist(get_raw_files=True)` 读取 `iex/deep/*.pcap.gz`，所以如果声明指定的是笔记本从不打开的 `raw/` 目录，即使抓包文件已经就位，检查仍会判定所需文件缺失。
        if any(char in relative for char in "*?["):
            if not any(root.glob(relative)):
                return f"the CI fixture carries no file matching {relative}"
            return None
        if not (root / relative).exists():
            return f"the CI fixture carries no {relative}"
        return None

    if kind == "no_canonical_selection":
        case_study = declaration[kind]["of"]
        if _fixture_registry(case_study) is None:
            raise UndecidableHere(f"no seeded registry for {case_study}")
        from case_studies.utils import strategy_analysis

        try:
            strategy_analysis.resolve_canonical_rank1_lineage(case_study)
        except strategy_analysis.NoSelectableCandidates as refusal:
            return f"the fixture registry has no selectable {case_study} candidate: {refusal}"
        return None

    if kind == "absent_population":
        spec = declaration[kind]
        case_study = spec["of"]
        db = _fixture_registry(case_study)
        if db is None:
            raise UndecidableHere(f"no seeded registry for {case_study}")
        wanted = _names(spec["names"])
        present = _distinct(db, "official_populations", "name") or set()
        absent = [name for name in wanted if name not in present]
        if absent:
            return (
                f"the fixture registry has no official population named "
                f"{', '.join(repr(name) for name in absent)}"
            )
        return None

    if kind == "absent_candidate_set":
        spec = declaration[kind]
        case_study = spec["of"]
        db = _fixture_registry(case_study)
        if db is None:
            raise UndecidableHere(f"no seeded registry for {case_study}")
        wanted = _names(spec["names"])
        present = _distinct(db, "candidate_sets", "name") or set()
        absent = [name for name in wanted if name not in present]
        if absent:
            return (
                f"the fixture registry ships no candidate set named "
                f"{', '.join(repr(name) for name in absent)}"
            )
        return None

    if kind == "external":
        return f"the runner has no {declaration[kind]}"

    if kind == "fixture_shortfall":
        spec = declaration[kind]
        return f"{spec['note']} (last confirmed by running it on {spec['verified']})"

    raise AssertionError(f"unreachable kind {kind!r}")


def confirmation_age_days(declaration: dict, *, today: date | None = None) -> int | None:
    # 中文说明
    # 返回距上次确认 ``fixture_shortfall`` 已过的天数；其他类型返回 None。
    """How long ago a ``fixture_shortfall`` was last confirmed, or None for other kinds."""
    if declared_kind(declaration) != "fixture_shortfall":
        return None
    verified = declaration["fixture_shortfall"]["verified"]
    if not isinstance(verified, date):
        verified = date.fromisoformat(str(verified))
    return ((today or date.today()) - verified).days


def skip_declarations(overrides: dict) -> dict[str, dict]:
    # 中文说明
    # 返回所有标有 ``skip: true`` 的条目，键与 ``get_overrides`` 为这些条目使用的键相同。
    """Every ``skip: true`` row, keyed the way ``get_overrides`` keys them."""
    return {
        key: value
        for key, value in overrides.items()
        if isinstance(value, dict) and value.get("skip") is True
    }


def per_commit_tier(row: dict) -> bool:
    # 中文说明
    # 判断该条目在未被跳过的情况下是否会随每次提交的测试套件一起运行。
    """Whether this row would run in the per-commit suite if it were not skipped."""
    return str(row.get("tier", "per_commit")) == "per_commit"


def unknown_keys(declaration: dict, kind: str) -> Sequence[str]:
    return sorted(set(declaration) - {kind})


def honoured_skip_reason(overrides: dict) -> str | None:
    # 中文说明
    # 返回跳过此笔记本的理由；若已无须跳过，则返回 ``None``。
    #
    # 声明的阻塞条件一旦失效，跳过项也随之失效，笔记本便会恢复运行，无须编辑任何文件。这与 ``awaiting_rebuild`` 的自动失效机制相同。如果在当前环境中无法检查条件（没有夹具根目录，或没有已填入初始数据的注册表），则仍然跳过：无法检查一个条件，并不能证明它已经消失。
    """The reason to skip this notebook, or ``None`` when the skip no longer applies.

    A declared blocker that has expired stops the skip applying, so the notebook runs again
    with no edit to any file - the same self-retiring contract ``awaiting_rebuild`` has. When
    the condition cannot be measured here (no fixture root, no seeded registry), the skip is
    honoured: an unmeasurable condition is not evidence that it has gone.
    """
    if not overrides.get("skip"):
        return None
    reason = overrides.get("skip_reason", "marked skip in overrides")
    declaration = overrides.get("skip_blocker")
    if not declaration:
        return reason
    try:
        if blocker_unmet_reason(declaration) is None:
            return None
    except UndecidableHere:
        return reason
    return reason
