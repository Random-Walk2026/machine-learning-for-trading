# 中文说明
# 检查已提交代码中的 supersedes 字面值是否仍指向有效世代。
#
# 生产链运行前，现有流程无法发现这类过期字面值。对于 `canonical` 之外的层级，`supersedes_for_run` 都返回 `None`，因此预览从不解析 supersedes 哈希，也就不会触发登记时的谱系校验。这个保护本身是合理的：预览随工作区一起被丢弃，没有谱系要延续。2026-09-06，十二份 `sp500_options` 笔记本均通过冒烟测试，十五分钟后其中三份却在实际运行链中因十一个过期字面值失败。
#
# **CI 也无法直接看到这些问题，因此测试明确针对这一限制设计。** `run_log/` 会被 Git 忽略，仓库也没有跟踪登记库，刚检出的工作树无从核对。如果这里只扫描实际文件集，所有 CI 作业就永远跳过，正好重演“把缺少证据误当成通过”的原始缺陷。因此，判定逻辑在测试自行构造的登记库上验证，可在所有环境执行；扫描实际文件集另设测试，没有可读登记库时会明确报告跳过。
"""The check that a committed supersedes literal still names a live generation.

Nothing that runs before a production chain can see a stale one. `supersedes_for_run`
returns `None` for any tier but `canonical`, so a preview never resolves a supersedes hash
and never reaches the lineage check registration enforces - and that guard is right: a
preview is discarded with its workspace and has no lineage to extend. On 2026-09-06 twelve
`sp500_options` notebooks passed smoke and three failed the real chain fifteen minutes later
on eleven stale literals.

**CI cannot see it either, and these tests are built around that rather than pretending
otherwise.** `run_log/` is gitignored and no registry is tracked, so a checkout has nothing
to check against. A corpus scan here would skip on every CI run forever, which is the same
absence-reading-as-a-pass that the defect itself is made of. So the logic is tested against
registries these tests build, which runs everywhere, and the corpus scan is a separate test
that skips out loud when there is no registry to read.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from case_studies.research.population import SUPERSEDES_LIVE
from case_studies.utils.registry.specs import IDENTITY_VERSION
from scripts import check_supersedes_literals
from scripts.check_supersedes_literals import STATUSES, check_all, check_case_study

_SCHEMA = """
CREATE TABLE causal_runs (
    causal_hash TEXT PRIMARY KEY,
    label TEXT,
    spec_json TEXT,
    supersedes_hash TEXT
);
CREATE TABLE official_populations (
    population_hash TEXT PRIMARY KEY,
    name TEXT,
    member_kind TEXT,
    snapshot_json TEXT,
    supersedes_hash TEXT,
    created_at TEXT
);
"""


def _registry(root: Path, case_study: str, generations: list[tuple[str, str, str | None]]) -> None:
    # 中文说明
    # `generations` 的元素为（哈希、名称、supersedes_hash），从最早的开始排列。
    """`generations` is (hash, name, supersedes_hash), oldest first."""
    run_log = root / case_study / "run_log"
    run_log.mkdir(parents=True)
    db = sqlite3.connect(run_log / "registry.db")
    db.executescript(_SCHEMA)
    db.executemany(
        "INSERT INTO official_populations VALUES (?, ?, 'prediction', '{}', ?, '2026-01-01')",
        [(h, n, s) for h, n, s in generations],
    )
    db.commit()
    db.close()


def _notebook(repo: Path, case_study: str, stem: str, declared: str, name: str) -> None:
    directory = repo / "case_studies" / case_study
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{stem}.py").write_text(
        '# %% tags=["parameters"]\n'
        f'SUPERSEDES_POPULATION: str = "{declared}"\n'
        "\n# %%\n"
        f'population_name = POPULATION_NAME or "{name}"\n'
    )


@pytest.fixture
def tree(tmp_path: Path) -> tuple[Path, Path]:
    repo, artifacts = tmp_path / "repo", tmp_path / "artifacts"
    (repo / "case_studies").mkdir(parents=True)
    artifacts.mkdir()
    return repo, artifacts


def test_a_literal_naming_the_tip_is_live(tree):
    # 中文说明
    # 重新拟合：声明当前末端代，就能在它之上发布下一代。
    """The refit: declaring the tip publishes the next generation over it."""
    repo, artifacts = tree
    _notebook(repo, "etfs", "07_gbm", "aaaa", "etfs-gbm-v1")
    _registry(artifacts, "etfs", [("aaaa", "etfs-gbm-v1", None)])

    findings = check_case_study("etfs", repo_root=repo, artifacts_root=artifacts)

    assert [f.status for f in findings] == ["live"]


def test_a_literal_naming_what_the_tip_replaced_refuses_the_freeze(tree):
    # 中文说明
    # 直到 2026-09-11 该状态都被报告为 `live`，实际文件集中 25 项中的 19 项处于此状态。
    #
    # `population_supersedes` 提供一个等于 `current.supersedes` 的哈希。这曾使该情形看似正常：相同成员重新运行时会解析为已发布的世代，一切照常。其余运行都会失败。`create` 仅接受谱系末端，因此一旦成员变化，运行就会在拟合后的冻结阶段遭拒，而排队启动整条处理链往往恰是为这种变化。`tests/test_supersedes_declares_intent.py` 端到端检验了这种拒绝。
    """Reported `live` until 2026-09-11, and it is the state 19 of the corpus's 25 were in.

    `population_supersedes` offers a hash that equals `current.supersedes`, which is why this
    read as fine: the unchanged re-run resolves to the published generation and nothing fails.
    Every other run does fail. `create` accepts the tip and nothing else, so the run whose
    membership moves is refused at the freeze, after the fit - which is the run a chain is
    queued for. `tests/test_supersedes_declares_intent.py` is that refusal end to end.
    """
    repo, artifacts = tree
    _notebook(repo, "etfs", "07_gbm", "aaaa", "etfs-gbm-v1")
    _registry(artifacts, "etfs", [("aaaa", "etfs-gbm-v1", None), ("bbbb", "etfs-gbm-v1", "aaaa")])

    findings = check_case_study("etfs", repo_root=repo, artifacts_root=artifacts)

    assert [f.status for f in findings] == ["behind"]
    assert findings[0].refused_at_the_freeze
    assert "bbbb" in findings[0].detail


def test_a_sentinel_declaration_is_reported_and_never_refuses(tree):
    # 中文说明
    # `SUPERSEDES_LIVE` 指明整条谱系，没有指定其中某一代，所以无须分类，也不会过时。仍应打印它，因为输出中完全不出现的名称会让人以为根本无人声明。
    """`SUPERSEDES_LIVE` names the lineage rather than a generation of it, so there is nothing
    to classify and nothing that can go stale. It is still printed: a name that appears nowhere
    in the output reads as a name nobody declared."""
    repo, artifacts = tree
    _notebook(repo, "etfs", "07_gbm", SUPERSEDES_LIVE, "etfs-gbm-v1")
    _registry(artifacts, "etfs", [("aaaa", "etfs-gbm-v1", None), ("bbbb", "etfs-gbm-v1", "aaaa")])

    findings = check_case_study("etfs", repo_root=repo, artifacts_root=artifacts)

    assert [f.status for f in findings] == ["intent"]
    assert not findings[0].refused_at_the_freeze
    assert _exit_status(repo, artifacts) == 0


def test_a_literal_two_generations_behind_is_stale(tree):
    # 中文说明
    # 失败情形：既不是当前末端，也不是被当前末端取代的那一代。
    """The failure: neither the tip nor what the tip replaced."""
    repo, artifacts = tree
    _notebook(repo, "etfs", "07_gbm", "aaaa", "etfs-gbm-v1")
    _registry(
        artifacts,
        "etfs",
        [
            ("aaaa", "etfs-gbm-v1", None),
            ("bbbb", "etfs-gbm-v1", "aaaa"),
            ("cccc", "etfs-gbm-v1", "bbbb"),
        ],
    )

    findings = check_case_study("etfs", repo_root=repo, artifacts_root=artifacts)

    assert findings[0].refused_at_the_freeze
    assert "cccc" in findings[0].detail


def test_a_literal_naming_a_hash_the_registry_lost_is_stale(tree):
    # 中文说明
    # 重置之后留下的情形，也是全部六个实际案例的共同形态。
    """What a reset leaves behind, and the shape all six live cases take."""
    repo, artifacts = tree
    _notebook(repo, "etfs", "07_gbm", "gone", "etfs-gbm-v1")
    _registry(artifacts, "etfs", [("aaaa", "etfs-gbm-v1", None)])

    findings = check_case_study("etfs", repo_root=repo, artifacts_root=artifacts)

    assert findings[0].refused_at_the_freeze
    assert "no lineage the registry holds" in findings[0].detail


def test_the_check_is_keyed_on_the_hash_not_the_population_name(tree):
    # 中文说明
    # 这里明确验证不能只按名称查找，防止后续简化又退回旧做法。
    #
    # 只有部分笔记本以 `POPULATION_NAME or "a-literal"` 方式构造名称；其余使用 f-string 或模块常量，静态读取无法解析。以名称为键的扫描会跳过这些情况并报告通过。在实际文件集中，17 个字面值里有 8 个被跳过，其中包括 6 个过期值中的 3 个。改以哈希为键，就能检查名称无法静态读取的笔记本。
    """The reason this is not a name lookup, pinned so it cannot be simplified back.

    Only some notebooks build their name as `POPULATION_NAME or "a-literal"`; the rest use an
    f-string or a module constant, which no static read resolves. A name-keyed scan skips
    those and reports green - on the real corpus that was 8 of 17 literals, including 3 of
    the 6 stale ones. Keying on the hash reads a notebook whose name is unreadable.
    """
    repo, artifacts = tree
    directory = repo / "case_studies" / "fx_pairs"
    directory.mkdir(parents=True)
    (directory / "08_tabular_dl.py").write_text(
        'SUPERSEDES_POPULATION: str = "gone"\n'
        'population_name = POPULATION_NAME or f"{CASE_STUDY_ID}:{label}:tabular_dl"\n'
    )
    _registry(artifacts, "fx_pairs", [("aaaa", "fx:whatever:tabular_dl", None)])

    findings = check_case_study("fx_pairs", repo_root=repo, artifacts_root=artifacts)

    assert len(findings) == 1, "a notebook whose population name is an f-string was skipped"
    # 应归为 `unresolved`（无法解析），不能断定为 `stale`（已过期）。当名称无法读取、且任何谱系中都没有该哈希时，它可能是已失效的字面值，也可能正等待首次发布。此处无法区分，但必须确保这条声明确实被读取。
    assert findings[0].status == "unresolved"


def test_an_empty_registry_does_not_make_every_declaration_stale(tree):
    # 中文说明
    # 重置过的登记库会发布第一代；若在此拒绝，就会阻止有效运行。
    #
    # `population_supersedes` 不会提供无法归入谱系的哈希，随后 `create` 会在没有前代的情况下发布第一代。因此，只有当笔记本用于发布的名称下*已经*存在世代时，缺少哈希才是错误。不能只因刚创建了登记库，就让检查从通过变成阻止运行。
    """A reset registry publishes generation one; failing there would block valid runs.

    `population_supersedes` withholds a hash it cannot place and `create` then publishes the
    first generation without a predecessor. So an absent hash is only wrong when a generation
    ALREADY exists under the name this notebook publishes under - merely creating the
    registry must not flip this check from passing to blocking.
    """
    repo, artifacts = tree
    _notebook(repo, "etfs", "07_gbm", "aaaa", "etfs-gbm-v1")
    _registry(artifacts, "etfs", [])

    findings = check_case_study("etfs", repo_root=repo, artifacts_root=artifacts)

    assert not any(f.refused_at_the_freeze for f in findings), (
        "an empty registry was read as staleness"
    )
    assert findings[0].status == "unresolved"


def test_an_empty_literal_is_not_a_finding(tree):
    # 中文说明
    # 大多数笔记本从未取代过任何世代，这是正常情况。
    """Most notebooks have never superseded anything. That is the ordinary state."""
    repo, artifacts = tree
    _notebook(repo, "etfs", "06_linear", "", "etfs-linear-v1")
    _registry(artifacts, "etfs", [("aaaa", "etfs-linear-v1", None)])

    assert check_case_study("etfs", repo_root=repo, artifacts_root=artifacts) == []


def test_no_registry_is_reported_and_does_not_fail(tree):
    # 中文说明
    # 读者克隆的仓库。`run_log/` 被 Git 忽略，所以在其他机器上这很常见。
    """A reader's clone. `run_log/` is gitignored, so this is the ordinary case off-machine."""
    repo, artifacts = tree
    _notebook(repo, "etfs", "07_gbm", "aaaa", "etfs-gbm-v1")

    findings = check_case_study("etfs", repo_root=repo, artifacts_root=artifacts)

    assert [f.status for f in findings] == ["no-registry"]
    assert not any(f.refused_at_the_freeze for f in findings)


def test_a_forked_lineage_is_reported_rather_than_guessed_at(tree):
    # 中文说明
    # 如果存在两个都没有后继的快照，就无法合理地判定哪一个是唯一末端。
    """Two snapshots nothing supersedes has no defensible answer."""
    repo, artifacts = tree
    _notebook(repo, "etfs", "07_gbm", "aaaa", "etfs-gbm-v1")
    _registry(artifacts, "etfs", [("aaaa", "etfs-gbm-v1", None), ("bbbb", "etfs-gbm-v1", None)])

    findings = check_case_study("etfs", repo_root=repo, artifacts_root=artifacts)

    assert [f.status for f in findings] == ["forked"]


def test_exit_status_is_one_when_anything_is_refused_at_the_freeze(tree):
    # 中文说明
    # 检查的调用约定：排队步骤读取状态，不解析说明文字。
    """The gate's contract: a queueing step reads the status, not the prose."""
    from scripts.check_supersedes_literals import main

    repo, artifacts = tree
    _notebook(repo, "etfs", "07_gbm", "gone", "etfs-gbm-v1")
    _registry(artifacts, "etfs", [("aaaa", "etfs-gbm-v1", None)])

    import scripts.check_supersedes_literals as module

    original = module.REPO_ROOT
    module.REPO_ROOT = repo
    try:
        assert main(["--artifacts-root", str(artifacts)]) == 1
        _notebook(repo, "etfs", "07_gbm", "aaaa", "etfs-gbm-v1")
        assert main(["--artifacts-root", str(artifacts)]) == 0
    finally:
        module.REPO_ROOT = original


def test_the_scan_reads_the_real_corpus_without_falling_over():
    # 中文说明
    # 在真实登记库上运行扫描器；合成夹具无法代替这项检查。
    #
    # 此处有意不要求整个实际文件集没有问题。编写时有 27 个字面值会在冻结阶段遭拒，其中 8 个已失效、19 个落后一代。保留它们是权衡后的决定：编辑其中一个会使配对的 `.ipynb` 过期，而获准提交这类改动的唯一方式会清空笔记本输出。在状态已为 `done` 的案例中，这会丢失真实渲染结果，而缺陷只有到笔记本再次执行才会触发；届时同一次运行自然会恢复渲染。因此，实际文件集由 `scripts/check_supersedes_literals.py` 在排队时拒绝有问题的处理链来促成修正，避免长期保留一个大家习惯忽略的红色测试。
    #
    # 这里要确保真实数据扫描能运行，而且每项发现都有已知分类。即使某扫描器遇到真实库模式就崩溃、或者擅自返回新状态，上面的合成测试也可能全部通过，但这里会失败。
    """The scanner against real registries, which the synthetic fixtures cannot stand in for.

    It deliberately does NOT assert the corpus is clean. 27 literals are refused at the freeze
    as this is written - 8 dead and 19 one generation behind - and leaving them is the decision
    rather than an oversight: editing one makes the paired `.ipynb` stale, and the only
    sanctioned way to commit that drops its outputs. That
    costs a live render in a `done` case study for a fault that bites nothing until those
    notebooks next execute - at which point the run restores the render for free. So the
    corpus is corrected by `scripts/check_supersedes_literals.py` refusing the chain at
    queue time, not by a red test somebody learns to scroll past.

    What this pins is that the scan runs on real data and every finding is classified. A
    scanner that crashed on a real schema, or invented a status, would pass every synthetic
    test above and fail here.
    """
    repo_root = Path(__file__).resolve().parents[1]
    artifacts_root = Path.home() / "ml4t" / "artifacts" / "case_studies"
    if not artifacts_root.is_dir():
        pytest.skip(f"no registries at {artifacts_root}; run_log/ is gitignored")

    findings = check_all(repo_root=repo_root, artifacts_root=artifacts_root)
    if not any(f.status != "no-registry" for f in findings):
        pytest.skip("registries present but none holds an official_populations table")

    # 可接受状态直接向脚本查询，不在这里重复维护。此前写在这一行的字面值集合已经过时过：检查器引入 `_undeclared_heads` 时新增了 `undeclared`，几个月后到 #983 才加入此处的允许列表。过期原本就很难察觉，因为缺少 `run_log/` 时会跳过此测试，即所有 CI 运行全都跳过。重复维护的第二份状态清单于是只在一台机器上被核对。
    unclassified = [f for f in findings if f.status not in STATUSES]
    assert not unclassified, f"unrecognised status: {unclassified}"
    assert all(f.detail for f in findings), "a finding with no explanation is not usable"


def _causal_notebook(repo: Path, case_study: str, stem: str, declared: str) -> None:
    # 中文说明
    # 单个哈希用双引号书写；JSON 映射只能在外层使用单引号。
    """A bare hash is written double-quoted; a JSON map can only be single-quoted."""
    directory = repo / "case_studies" / case_study
    directory.mkdir(parents=True, exist_ok=True)
    line = (
        f"SUPERSEDES_CAUSAL: str = '{declared}'"
        if declared.startswith("{")
        else f'SUPERSEDES_CAUSAL: str = "{declared}"'
    )
    (directory / f"{stem}.py").write_text(line + "\n")


def _causal_rows(
    root: Path,
    case_study: str,
    rows: list[tuple[str, str, str | None]],
    *,
    identity_version: int = IDENTITY_VERSION,
    tier: str = "canonical",
) -> None:
    # 中文说明
    # `rows` 的元素为（哈希、标签、supersedes_hash）。
    #
    # `spec_json` 有实际作用：`current_causal_identities` 会从其中读取 `identity_version` 和 `execution_tier`，任一值错误都排除相应行。若夹具省略它，即使检查器忽略了这两项也能通过测试。
    """`rows` is (hash, label, supersedes_hash).

    `spec_json` is not decoration: `current_causal_identities` reads `identity_version` and
    `execution_tier` out of it and excludes a row carrying either wrong. A fixture without it
    would let this test pass against a checker that ignores both.
    """
    db = sqlite3.connect(root / case_study / "run_log" / "registry.db")
    db.executemany(
        "INSERT INTO causal_runs VALUES (?, ?, ?, ?)",
        [
            (
                h,
                label,
                json.dumps({"identity_version": identity_version, "execution_tier": tier}),
                sup,
            )
            for h, label, sup in rows
        ],
    )
    db.commit()
    db.close()


def test_a_current_causal_identity_is_live(tree):
    repo, artifacts = tree
    _causal_notebook(repo, "etfs", "12_causal_dml", "aaaa")
    _registry(artifacts, "etfs", [])
    _causal_rows(artifacts, "etfs", [("aaaa", "fwd_ret_21d", None)])

    findings = check_case_study("etfs", repo_root=repo, artifacts_root=artifacts)

    assert [f.status for f in findings] == ["live"]


def test_a_retired_causal_identity_is_reported_but_does_not_fail(tree):
    # 中文说明
    # 暂不提供哈希并不总是错误，这个案例可证明这一点。
    #
    # 笔记本若已发布后继代、源码却保持不变，就仍声明前代。`causal_supersedes` 暂不提供这个哈希，运行器随后解析到缓存中的后继代，执行正常。如果此处报错，就会让作者声明一个已将作者所声明世代记作前代的哈希。
    """Withheld is not automatically wrong, and this is the case that proves it.

    A notebook that already published its successor and was left unchanged still declares
    the predecessor. `causal_supersedes` withholds it, the runner resolves to the cached
    successor, and nothing fails. Failing here would send that author to declare a hash
    which already records theirs as its own predecessor.
    """
    repo, artifacts = tree
    _causal_notebook(repo, "etfs", "12_causal_dml", "aaaa")
    _registry(artifacts, "etfs", [])
    _causal_rows(
        artifacts, "etfs", [("aaaa", "fwd_ret_21d", None), ("bbbb", "fwd_ret_21d", "aaaa")]
    )

    findings = check_case_study("etfs", repo_root=repo, artifacts_root=artifacts)

    assert findings[0].status == "superseded"
    assert not findings[0].refused_at_the_freeze, (
        "an unchanged re-run must not be reported as a failure"
    )


def test_a_bare_causal_hash_the_registry_lost_is_unresolved(tree):
    # 中文说明
    # 单独声明哈希没有指明标签，因此检查器无法判定属于哪种情形。
    #
    # `etfs/12_causal_dml` 就是此例：这一哈希已找不到，但没有标签时，无法区分已失效的字面值与等待首次发布的字面值。拒绝会阻止有效的首次运行。
    """A bare declaration names no label, so the checker cannot say which it is.

    `etfs/12_causal_dml` is this shape: the hash is gone, but without the label there is no
    way to tell a dead literal from one waiting on a first publication, and refusing would
    block a valid first run.
    """
    repo, artifacts = tree
    _causal_notebook(repo, "etfs", "12_causal_dml", "gone")
    _registry(artifacts, "etfs", [])
    _causal_rows(artifacts, "etfs", [("aaaa", "fwd_ret_21d", None)])

    findings = check_case_study("etfs", repo_root=repo, artifacts_root=artifacts)

    assert findings[0].status == "unresolved"
    assert not findings[0].refused_at_the_freeze


def test_a_per_label_causal_hash_is_stale_when_that_label_already_resolves(tree):
    # 中文说明
    # 可以确切判断的情况：已给出标签，而且该标签已经有当前有效的标识。
    """The case that IS provable: the label is named and already has a current identity."""
    repo, artifacts = tree
    _causal_notebook(repo, "etfs", "12_causal_dml", '{"fwd_ret_21d": "gone"}')
    _registry(artifacts, "etfs", [])
    _causal_rows(artifacts, "etfs", [("aaaa", "fwd_ret_21d", None)])

    findings = check_case_study("etfs", repo_root=repo, artifacts_root=artifacts)

    assert findings[0].refused_at_the_freeze
    assert "placebo refit" in findings[0].detail
    assert findings[0].label == "fwd_ret_21d"
    assert findings[0].remedy == "aaaa"


def test_an_empty_causal_table_does_not_make_a_declaration_stale(tree):
    # 中文说明
    # 重置过的登记库会接受第一个标识；拒绝会阻碍一次有效运行。
    """A reset registry accepts the first identity; refusing would block a valid run."""
    repo, artifacts = tree
    _causal_notebook(repo, "etfs", "12_causal_dml", '{"fwd_ret_21d": "gone"}')
    _registry(artifacts, "etfs", [])

    findings = check_case_study("etfs", repo_root=repo, artifacts_root=artifacts)

    assert [f.status for f in findings] == ["unresolved"]


def test_a_per_label_causal_declaration_is_read(tree):
    # 中文说明
    # 同时拟合多个标签的笔记本声明一个 JSON 对象，不能只给出单个哈希。
    """A notebook fitting several labels declares a JSON object, not a bare hash."""
    repo, artifacts = tree
    _causal_notebook(repo, "etfs", "12_causal_dml", '{"fwd_ret_21d": "aaaa", "fwd_ret_5d": "gone"}')
    _registry(artifacts, "etfs", [])
    _causal_rows(artifacts, "etfs", [("aaaa", "fwd_ret_21d", None)])

    findings = check_case_study("etfs", repo_root=repo, artifacts_root=artifacts)

    assert len(findings) == 2, "a per-label declaration must be read for every label it names"
    # `fwd_ret_5d` 完全没有行，所以其缺失的哈希属于无法解析，不能认定为已过期。
    assert sorted(f.status for f in findings) == ["live", "unresolved"]


def test_an_outdated_identity_version_is_not_current(tree):
    # 中文说明
    # `current_causal_identities` 会排除它，因此若批准就属于误报通过。
    """`current_causal_identities` excludes it, so approving it would be a false green."""
    repo, artifacts = tree
    _causal_notebook(repo, "etfs", "12_causal_dml", "aaaa")
    _registry(artifacts, "etfs", [])
    _causal_rows(
        artifacts, "etfs", [("aaaa", "fwd_ret_21d", None)], identity_version=IDENTITY_VERSION - 1
    )

    findings = check_case_study("etfs", repo_root=repo, artifacts_root=artifacts)

    assert findings[0].status == "superseded", "an outdated identity was treated as current"


def test_a_preview_tier_row_is_not_current(tree):
    # 中文说明
    # 解析器使用的另一种过滤条件，也是错误批准失效哈希的另一条路径。
    """The other filter the resolver applies, and the other way to approve a dead hash."""
    repo, artifacts = tree
    _causal_notebook(repo, "etfs", "12_causal_dml", "aaaa")
    _registry(artifacts, "etfs", [])
    _causal_rows(artifacts, "etfs", [("aaaa", "fwd_ret_21d", None)], tier="preview")

    findings = check_case_study("etfs", repo_root=repo, artifacts_root=artifacts)

    assert findings[0].status == "superseded", "a preview row was treated as canonical"


def test_an_annotation_of_str_or_none_is_read(tree):
    # 中文说明
    # `cme_futures/09_dl_lstm.py` 写作 `str | None`，只匹配 `: str =` 的模式会漏掉它。
    """`cme_futures/09_dl_lstm.py` writes `str | None`; a `: str =` pattern misses it."""
    repo, artifacts = tree
    directory = repo / "case_studies" / "cme_futures"
    directory.mkdir(parents=True)
    (directory / "09_dl_lstm.py").write_text(
        'SUPERSEDES_POPULATION: str | None = "gone"\n'
        'population_name = POPULATION_NAME or "cme-lstm-v1"\n'
    )
    _registry(artifacts, "cme_futures", [("aaaa", "cme-lstm-v1", None)])

    findings = check_case_study("cme_futures", repo_root=repo, artifacts_root=artifacts)

    assert len(findings) == 1, "a `str | None` annotation was skipped"
    assert findings[0].refused_at_the_freeze


def test_a_parenthesised_multiline_declaration_is_read(tree):
    # 中文说明
    # `fx_pairs/11_causal_dml.py` 把 JSON 放在括号内并跨两行书写。
    """`fx_pairs/11_causal_dml.py` wraps its JSON in parentheses across two lines."""
    repo, artifacts = tree
    directory = repo / "case_studies" / "fx_pairs"
    directory.mkdir(parents=True)
    (directory / "11_causal_dml.py").write_text(
        'SUPERSEDES_CAUSAL: str = (\n    \'{"fwd_ret_1d": "aaaa", "fwd_ret_5d": "gone"}\'\n)\n'
    )
    _registry(artifacts, "fx_pairs", [])
    _causal_rows(artifacts, "fx_pairs", [("aaaa", "fwd_ret_1d", None)])

    findings = check_case_study("fx_pairs", repo_root=repo, artifacts_root=artifacts)

    assert len(findings) == 2, "a parenthesised multi-line declaration was skipped"
    assert sorted(f.status for f in findings) == ["live", "unresolved"]


def _exit_status(repo: Path, artifacts: Path, *argv: str) -> int:
    import scripts.check_supersedes_literals as module

    original = module.REPO_ROOT
    module.REPO_ROOT = repo
    try:
        return module.main(["--artifacts-root", str(artifacts), *argv])
    finally:
        module.REPO_ROOT = original


def test_the_named_flag_waives_a_stale_literal(tree):
    # 中文说明
    # 用于成员不变、根本不会读取该字面值的运行。
    #
    # 按具体豁免事项命名，不使用 `--force`。通用强制开关很容易被用于绕过脚本里所有检查，使原本会阻断运行的门禁形同一条普通警告。
    """For a run whose membership is unchanged, where the literal is never read.

    Named after what it waives rather than `--force`, because a general force flag becomes
    the way people get past every check in the script and the gate turns into a warning
    wearing a different hat.
    """
    repo, artifacts = tree
    _notebook(repo, "etfs", "07_gbm", "gone", "etfs-gbm-v1")
    _registry(artifacts, "etfs", [("aaaa", "etfs-gbm-v1", None)])

    assert _exit_status(repo, artifacts) == 1
    assert _exit_status(repo, artifacts, "--allow-stale-supersedes") == 0


def test_an_unresolved_declaration_never_blocks(tree):
    # 中文说明
    # 仅凭“我无法解析它”就拒绝，等于声称掌握了检查器并不知道的信息。
    """Refusing on "I could not resolve this" asserts knowledge the checker does not have."""
    repo, artifacts = tree
    directory = repo / "case_studies" / "fx_pairs"
    directory.mkdir(parents=True)
    (directory / "08_tabular_dl.py").write_text(
        'SUPERSEDES_POPULATION: str = "gone"\n'
        'population_name = POPULATION_NAME or f"{CASE_STUDY_ID}:tabular_dl"\n'
    )
    _registry(artifacts, "fx_pairs", [("aaaa", "some-other-name", None)])

    findings = check_case_study("fx_pairs", repo_root=repo, artifacts_root=artifacts)

    assert [f.status for f in findings] == ["unresolved"]
    assert _exit_status(repo, artifacts) == 0


def test_a_refused_finding_is_repaired_with_the_sentinel_not_the_current_hash(tree):
    # 中文说明
    # 提示必须说明如何修复，而且下一次发布后修复仍须有效。
    #
    # 粘贴 `aaaa` 只会在下一次冻结这条谱系之前有效，这正是这些字面值反复过期的原因。当前末端仍会出现在 `detail` 里，读者若想知道要替换的是哪一代，仍然可以查看。
    """The message has to say what the fix is, and the fix has to survive the next publish.

    Pasting `aaaa` is correct until whatever freezes this lineage runs again, which is the loop
    these literals have been in. The head still appears in `detail`, so a reader who wants to
    know which generation they are replacing can see it.
    """
    repo, artifacts = tree
    _notebook(repo, "etfs", "07_gbm", "gone", "etfs-gbm-v1")
    _registry(artifacts, "etfs", [("aaaa", "etfs-gbm-v1", None)])

    findings = check_case_study("etfs", repo_root=repo, artifacts_root=artifacts)

    assert findings[0].remedy == SUPERSEDES_LIVE
    assert "aaaa" in findings[0].detail


def test_a_per_label_causal_remedy_names_that_labels_current_identity(tree):
    # 中文说明
    # 按标签的声明指明了自己的标签，因此能够给出准确答案。
    """A per-label declaration knows its label, so the answer can be exact."""
    repo, artifacts = tree
    _causal_notebook(repo, "etfs", "12_causal_dml", '{"fwd_ret_21d": "gone"}')
    _registry(artifacts, "etfs", [])
    _causal_rows(artifacts, "etfs", [("bbbb", "fwd_ret_21d", None)])

    findings = check_case_study("etfs", repo_root=repo, artifacts_root=artifacts)

    assert findings[0].refused_at_the_freeze
    assert findings[0].remedy == "bbbb"


def test_a_causal_repair_is_never_the_sentinel(capsys, tree):
    # 中文说明
    # `causal_supersedes` 不接受哨兵值，所以不能把这种建议用于因果模型的检查结果。
    #
    # 只有声明为该标签的当前标识时，它才会提供该声明（`current_causal_identities`），而 `"live"` 绝不满足这一条件。因此若笼统建议读者“粘贴 live”，此值就会被扣下，运行将在 DML 拟合及所有安慰剂重拟合之后遭拒。提示正是为了避免这种额外成本。
    """`causal_supersedes` takes no sentinel, so the advice must not reach a causal finding.

    It offers a declaration only when it is a current identity for the label
    (`current_causal_identities`), and `"live"` never is - so a reader who followed a blanket
    "paste live" would be withheld and refused after the DML fit and every placebo refit,
    which is the expense this message exists to prevent.
    """
    repo, artifacts = tree
    _causal_notebook(repo, "etfs", "12_causal_dml", '{"fwd_ret_21d": "gone"}')
    _registry(artifacts, "etfs", [])
    _causal_rows(artifacts, "etfs", [("bbbb", "fwd_ret_21d", None)])

    assert _exit_status(repo, artifacts) == 1
    message = capsys.readouterr().err

    assert "takes no sentinel" in message
    assert '"bbbb"' in message
    assert '"live"' not in message.lower().replace("takes no sentinel", "")


def test_a_lineage_repair_still_gets_the_sentinel_advice(capsys, tree):
    # 中文说明
    # 对照用例：将建议排除在因果路径之外后，在适用的路径上它仍应存在。
    """The control: the advice has to survive being scoped away from the causal path."""
    repo, artifacts = tree
    _notebook(repo, "etfs", "07_gbm", "gone", "etfs-gbm-v1")
    _registry(artifacts, "etfs", [("aaaa", "etfs-gbm-v1", None)])

    assert _exit_status(repo, artifacts) == 1
    message = capsys.readouterr().err

    assert 'paste "live"' in message.lower()
    assert "takes no sentinel" not in message


def test_a_multi_label_repair_says_which_entry_to_replace(capsys, tree):
    # 中文说明
    # 若对映射直接照做“设置为 <hash>”，反而会破坏这条提示本要挽救的运行。
    #
    # 对拟合多个标签的笔记本，`supersedes_for` 会拒绝单独的哈希，因此说明应点名映射内要修改的条目，而不能让人替换整项声明。
    """Following "set it to <hash>" on a mapping would break the run this message saves.

    `supersedes_for` rejects a bare hash from a notebook that fits several labels, so the
    instruction has to name the entry rather than the declaration.
    """
    repo, artifacts = tree
    _causal_notebook(repo, "etfs", "12_causal_dml", '{"fwd_ret_21d": "gone"}')
    _registry(artifacts, "etfs", [])
    _causal_rows(artifacts, "etfs", [("aaaa", "fwd_ret_21d", None)])

    assert _exit_status(repo, artifacts) == 1
    message = capsys.readouterr().err

    assert "replace the 'fwd_ret_21d' entry in the mapping" in message
    assert "leaving the other entries as they are" in message


def _symlinked_tree(tmp_path: Path) -> tuple[Path, Path]:
    # 中文说明
    # 一个 `--case-study` 工作树，仅有一个有效候选集，没有任何代码声明它。
    #
    # 这是本脚本每次生产运行的结构，也是促成这两个测试的那次实际运行的情形：`case_studies/<cs>/run_log` 是指向存储区的符号链接；笔记本以自己明确写出的名称冻结集合；它的 `SUPERSEDES_SETS` 却是空映射，成员一旦变化，`CandidateSet.create` 就会拒绝。
    """A `--case-study` worktree with one live candidate set and nothing declaring it.

    The shape every production run of this script has, and the shape of the run that paid for
    these two tests: `case_studies/<cs>/run_log` is a symlink out to the store, the notebook
    freezes a set whose name it states, and its `SUPERSEDES_SETS` is the empty mapping that
    `CandidateSet.create` refuses once the members move.
    """
    repo, store = tmp_path / "repo", tmp_path / "store"
    _registry(store, "etfs", [("aaaa", "etfs-gbm-v1", None)])
    db = sqlite3.connect(store / "etfs" / "run_log" / "registry.db")
    db.execute(
        "CREATE TABLE candidate_set_names "
        "(name TEXT, set_hash TEXT, supersedes_hash TEXT, created_at TEXT, git_commit TEXT)"
    )
    db.execute(
        "INSERT INTO candidate_set_names VALUES ('etfs-gbm-v1', 'aaaa', NULL, '2026-01-01', 'abc')"
    )
    db.commit()
    db.close()
    directory = repo / "case_studies" / "etfs"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "07_gbm.py").write_text(
        '# %% tags=["parameters"]\n'
        "SUPERSEDES_SETS: dict = {}\n"
        "\n# %%\n"
        'set_name = f"etfs-gbm-v1"\n'
        "study.predictions.freeze(rows, name=set_name, "
        "supersedes=candidate_set_supersedes(study, name=set_name, declared=SUPERSEDES_SETS.get(set_name, '')))\n"
    )
    (directory / "run_log").symlink_to(store / "etfs" / "run_log")
    return repo, store


def test_the_default_root_follows_a_symlinked_run_log(tmp_path, monkeypatch):
    # 中文说明
    # 根目录应从登记库实际所在的位置推导，不能采用事先选定的路径。
    """The root is derived from where a registry IS, never from a path chosen in advance."""
    repo, store = _symlinked_tree(tmp_path)
    monkeypatch.setattr(check_supersedes_literals, "REPO_ROOT", repo)

    assert check_supersedes_literals.default_artifacts_root() == store.resolve()


def test_a_default_root_that_does_not_exist_reads_as_a_clean_scan(tmp_path, monkeypatch):
    # 中文说明
    # 复现 2026-10-19 漏检时缺陷造成的真实情形。
    #
    # 旧默认值是固定路径 `~/ml4t/artifacts/case_studies`，但 2026-09-24 的存储整合已将它删除。此后各案例均报告 `no-registry`，扫描却以没有未声明的世代为由通过。`us_equities_panel/08_tabular_dl` 用了 13 小时 49 分钟拟合 48 折，最后在冻结时因两条候选集谱系而遭拒。只要把根目录指向实际存储，本来就能在同一工作树中找出这两条谱系。
    """The 2026-10-19 miss, as the defect itself produced it.

    The default was a fixed `~/ml4t/artifacts/case_studies`, which the 2026-09-24 storage
    consolidation deleted. Every case study then reported `no-registry` and the scan signed
    off with no undeclared generation - and `us_equities_panel/08_tabular_dl` fitted 48 folds
    over 13 h 49 m before being refused at the freeze for the two candidate-set lineages this
    same tree names when the root points at the store.
    """
    repo, store = _symlinked_tree(tmp_path)
    monkeypatch.setattr(check_supersedes_literals, "REPO_ROOT", repo)

    deleted_root = tmp_path / "ml4t" / "artifacts" / "case_studies"
    assert not deleted_root.exists()
    blind = check_all(repo_root=repo, artifacts_root=deleted_root)
    # 甚至连 `no-registry` 都没有：该状态针对每个已声明的字面值，完全没有声明的笔记本自然也没有这种状态。只有检查未声明谱系末端的环节可能给出提示，但登记库不可读时它会提前返回。结果扫描悄无声息，而非显式给出错误结论，这也就是连续三周都没人发现的原因。
    assert blind == []

    seeing = check_all(
        repo_root=repo, artifacts_root=check_supersedes_literals.default_artifacts_root()
    )
    assert any(f.status == "undeclared" and f.label == "etfs-gbm-v1" for f in seeing)
