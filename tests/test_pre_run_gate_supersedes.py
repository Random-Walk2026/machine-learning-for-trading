# 中文说明
# 运行前检查必须核查本次运行将写入的注册库，并在注册库不存在时明确报告。
#
# `check_supersedes_declarations` 原先使用检查器自身默认的产物根目录
# `~/ml4t/artifacts/case_studies`。在标准检出目录中，Git 忽略的 `run_log/`
# 符号链接只指向这个位置。测试套件和所有重定向输出的运行都通过 `ML4T_OUTPUT_DIR`
# 确定输出位置，此时检查器读取的注册库与本次运行实际登记结果的注册库不同。
# 如果默认位置为空，检查器就根本读不到注册库。
# 后一种情况代价高昂：`check_case_study` 将注册库缺失记为
# `no-registry`，这不属于 `stale`，于是运行前检查对一项从未执行的核查
# 报告了“没有失效的声明”。
"""The pre-run gate must check the registry the run will write, and say so when there is none.

`check_supersedes_declarations` used the checker's own default artifacts root,
`~/ml4t/artifacts/case_studies`, which is where a standard checkout's gitignored `run_log/`
symlink points and nowhere else. Under `ML4T_OUTPUT_DIR` - which is how the test suite and
any redirected run resolve their outputs - that reads a different registry than the one the
run registers into, and when the default location holds nothing it reads no registry at all.
The second case is the expensive one: `check_case_study` records a missing registry as a
`no-registry` finding, which is not `stale`, so the gate reported "no dead declaration" for
a check that never ran.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from scripts import pre_run_gate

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

CASE_STUDY = "redirected_case_study"
NOTEBOOK = "06_linear"


def _registry(root: Path, generations: list[tuple[str, str, str | None]]) -> None:
    # 中文说明
    # `generations` 中的每一项都是 (hash, name, supersedes_hash)，按从旧到新的顺序排列。
    """`generations` is (hash, name, supersedes_hash), oldest first."""
    run_log = root / CASE_STUDY / "run_log"
    run_log.mkdir(parents=True)
    db = sqlite3.connect(run_log / "registry.db")
    db.executescript(_SCHEMA)
    db.executemany(
        "INSERT INTO official_populations VALUES (?, ?, 'prediction', '{}', ?, '2026-01-01')",
        generations,
    )
    db.commit()
    db.close()


def _notebook(repo: Path, declared: str) -> None:
    directory = repo / "case_studies" / CASE_STUDY
    directory.mkdir(parents=True)
    (directory / f"{NOTEBOOK}.py").write_text(
        '# %% tags=["parameters"]\n'
        f'SUPERSEDES_POPULATION: str = "{declared}"\n'
        "\n# %%\n"
        'population_name = POPULATION_NAME or "universe"\n'
    )


@pytest.fixture
def redirected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    repo, artifacts = tmp_path / "repo", tmp_path / "artifacts"
    (repo / "case_studies").mkdir(parents=True)
    artifacts.mkdir()
    monkeypatch.setattr(pre_run_gate, "REPO_ROOT", repo)
    monkeypatch.setenv("ML4T_OUTPUT_DIR", str(artifacts))
    return repo, artifacts


def _run(case_study: str = CASE_STUDY, notebook: str | None = NOTEBOOK):
    report = pre_run_gate.Report(case_study=case_study, family="linear", label="fwd_1d")
    pre_run_gate.check_supersedes_declarations(report, case_study, notebook)
    assert len(report.checks) == 1
    return report.checks[0]


def test_a_stale_literal_in_the_redirected_registry_is_found(redirected):
    # 中文说明
    # `gen1` 比当前版本早两代，因此当前版本已不再提供它。
    # 只有重定向后的注册库保存了这条版本链，默认产物根目录中没有它的记录。
    """`gen1` is two generations back, so the head no longer offers it. Only the
    redirected registry holds that chain; the default artifacts root knows nothing of it."""
    repo, artifacts = redirected
    _registry(
        artifacts,
        [
            ("gen1", "universe", None),
            ("gen2", "universe", "gen1"),
            ("gen3", "universe", "gen2"),
        ],
    )
    _notebook(repo, declared="gen1")

    check = _run()

    assert not check.passed
    assert "gen1" in check.detail


def test_a_live_literal_in_the_redirected_registry_passes(redirected):
    # 中文说明
    # 作为对照，在相同配置下，声明指向最新一代时，检查会报告通过。
    """The control: the same wiring reports green when the declaration names the head."""
    repo, artifacts = redirected
    _registry(
        artifacts,
        [
            ("gen1", "universe", None),
            ("gen2", "universe", "gen1"),
            ("gen3", "universe", "gen2"),
        ],
    )
    _notebook(repo, declared="gen3")

    check = _run()

    assert check.passed
    assert "no refused declaration" in check.detail


def test_a_literal_one_generation_behind_the_head_is_refused(redirected):
    # 中文说明
    # 运行前检查过去会判定这种情况通过，结果白白耗费了一次拟合。
    #
    # `population_supersedes` 会返回与 `current.supersedes` 相等的已声明哈希值，因此
    # 比最新版本早一代的字面量也能解析出结果，但 `create` 随后会拒绝它，
    # 因为它只接受最新一代。只检查 `is_stale` 会让处于这种状态的声明全部通过：
    # 截至 2026-09-11，全部 48 项声明中有 19 项属于这种情况，其中就包括
    # `us_equities_panel/06_linear` 中刚刚耗费了 78 分钟冷启动拟合时间的那两项。
    """The verdict this gate used to report green, and the one that cost the fit.

    `population_supersedes` offers a declared hash that equals `current.supersedes`, so a
    literal one generation back resolves to something - and `create` then rejects it, because
    it accepts the tip and nothing else. Reading only `is_stale` passed every declaration in
    this state: 19 of the corpus's 48 on 2026-09-11, including the two in
    `us_equities_panel/06_linear` that had just cost 78 minutes of cold fitting.
    """
    repo, artifacts = redirected
    _registry(
        artifacts,
        [
            ("gen1", "universe", None),
            ("gen2", "universe", "gen1"),
            ("gen3", "universe", "gen2"),
        ],
    )
    _notebook(repo, declared="gen2")

    check = _run()

    assert not check.passed
    assert "gen2" in check.detail
    assert "'live'" in check.detail, "the repair has to be the sentinel, not the moving head"


def test_no_registry_is_reported_rather_than_passed(redirected):
    # 中文说明
    # 检查器没有可读的注册库时，不得报告检查通过。
    """A checker with nothing to read must not report the green it did not earn."""
    repo, artifacts = redirected
    _notebook(repo, declared="gen1")

    check = _run()

    assert not check.passed
    assert "no registry" in check.detail
