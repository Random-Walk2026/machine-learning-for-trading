# 中文说明
# 启动检查必须只根据本次运行实际读取的声明决定是否拒绝启动，不能以同级笔记本的声明为依据。
#
# `nb-run.sh` 调用此检查器时只传入 `--case-study`，因此过去，案例研究中提交的每个字面量
# 都会影响每个笔记本启动时的退出状态。2026-09-11，这项检查拒绝启动
# `fx_pairs/13_backtest`。该笔记本自身的两项声明刚刚统一改为哨兵值，
# 也不读取其他声明，拒绝理由却是它从不涉及的七个同级笔记本中有八个字面量未通过检查。
# 当时唯一能通过检查的办法是设置 `NB_RUN_ALLOW_STALE_SUPERSEDES=1`，但这也会
# 关闭对该笔记本自身声明的检查。如果消除误拒的标志也会一并禁用有根据的拒绝，
# 这种启动检查就会让操作者学会使用该标志，结果该案例研究的每一次运行
# 都要依赖这个标志。
#
# 同级笔记本中过时的字面量仍值得明确指出：它会阻止负责冻结相应代次的那次运行，
# 而将运行链加入队列的操作者是唯一能顺手修复它而不增加成本的人。因此仍要
# 报告该字面量，只有决定退出状态时才限定范围。
"""The launch gate must refuse on the declarations the run reads, not on its siblings'.

`nb-run.sh` calls this checker with `--case-study` alone, so every literal the case study
commits decided the exit status of every notebook's launch. On 2026-09-11 that refused
`fx_pairs/13_backtest` - whose own two declarations had just been swept to the sentinel and
which reads nothing else - by naming eight refused literals in seven sibling notebooks it
never touches. The only way through was `NB_RUN_ALLOW_STALE_SUPERSEDES=1`, which also
switches off the check on the notebook's OWN declarations. A gate whose false refusals are
cleared by a flag that disables the true ones teaches the flag, and the flag is then
load-bearing for every run of that case study.

A sibling's stale literal is still worth saying out loud - it refuses the run that freezes
it, and the operator queueing a chain is the one person for whom fixing it is free - so it
is reported, and only the exit status is scoped.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from scripts import check_supersedes_literals as checker

_SCHEMA = """
CREATE TABLE official_populations (
    population_hash TEXT PRIMARY KEY,
    name TEXT,
    member_kind TEXT,
    snapshot_json TEXT,
    supersedes_hash TEXT,
    created_at TEXT
);
"""

CASE_STUDY = "scoped_case_study"


@pytest.fixture
def corpus(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    # 中文说明
    # 一个案例研究，一条包含两代的现行谱系，以及两个笔记本。
    """One case study, one live lineage two generations deep, and two notebooks."""
    repo, artifacts = tmp_path / "repo", tmp_path / "artifacts"
    directory = repo / "case_studies" / CASE_STUDY
    directory.mkdir(parents=True)
    run_log = artifacts / CASE_STUDY / "run_log"
    run_log.mkdir(parents=True)

    db = sqlite3.connect(run_log / "registry.db")
    db.executescript(_SCHEMA)
    db.executemany(
        "INSERT INTO official_populations VALUES (?, ?, 'prediction', '{}', ?, '2026-01-01')",
        [("gen1", "universe", None), ("gen2", "universe", "gen1")],
    )
    db.commit()
    db.close()

    monkeypatch.setattr(checker, "REPO_ROOT", repo)
    return repo, artifacts


def _notebook(repo: Path, stem: str, declared: str) -> None:
    (repo / "case_studies" / CASE_STUDY / f"{stem}.py").write_text(
        '# %% tags=["parameters"]\n'
        f'SUPERSEDES_POPULATION: str = "{declared}"\n'
        "\n# %%\n"
        'population_name = POPULATION_NAME or "universe"\n'
    )


def _run(artifacts: Path, *extra: str) -> int:
    return checker.main(["--case-study", CASE_STUDY, "--artifacts-root", str(artifacts), *extra])


def test_a_siblings_stale_literal_does_not_refuse_this_notebook(corpus, capsys):
    # 中文说明
    # 复现问题。`06_clean` 指向当前代次，`07_stale` 指向被当前代次
    # 取代的上一代。启动 `06_clean` 时，不得因为 `07_stale` 的声明而拒绝启动，
    # 因为 `06_clean` 从不读取该声明。
    """The reproduction. `06_clean` names the head; `07_stale` names the generation it
    replaced. Launching `06_clean` must not be refused for `07_stale`'s declaration, which
    `06_clean` never reads."""
    repo, artifacts = corpus
    _notebook(repo, "06_clean", declared="live")
    _notebook(repo, "07_stale", declared="gen1")

    assert _run(artifacts, "--notebook", "06_clean") == 0

    err = capsys.readouterr().err
    assert "07_stale" in err, "the sibling is still reported, just not fatal"
    assert "does not block this run" in err


def test_the_notebooks_own_stale_literal_still_refuses(corpus):
    # 中文说明
    # 反向自测。限定范围后，启动检查仍须能拒绝启动：如果同一个
    # 字面量出现在即将启动的笔记本中，检查仍会以非零状态退出。
    """The negative selftest. Scoping must not make the gate unable to refuse: the same
    literal, in the notebook being launched, still exits non-zero."""
    repo, artifacts = corpus
    _notebook(repo, "06_clean", declared="live")
    _notebook(repo, "07_stale", declared="gen1")

    assert _run(artifacts, "--notebook", "07_stale") == 1


def test_without_the_flag_every_notebook_still_decides(corpus):
    # 中文说明
    # 对范围控制本身做对照测试。只传入 `--case-study` 时，仍会检查全部笔记本，
    # 扫描和 CI 都依赖这一行为。因此，限定范围是启动流程显式请求的行为，
    # 检查器本身的语义并未改变。
    """The control for the control. `--case-study` alone keeps the corpus-wide behaviour the
    scan and CI depend on, so scoping is something the launch path asks for rather than a
    change to what the checker means."""
    repo, artifacts = corpus
    _notebook(repo, "06_clean", declared="live")
    _notebook(repo, "07_stale", declared="gen1")

    assert _run(artifacts) == 1


def test_a_clean_case_study_passes_either_way(corpus):
    # 中文说明
    # 如果任何地方都没有拒绝启动的理由，限定范围与不限定范围的结果就必须一致，否则范围限定
    # 除了缩小范围，还改变了其他行为。
    """No refusal anywhere: scoped and unscoped must agree, or the scoping is doing something
    besides narrowing."""
    repo, artifacts = corpus
    _notebook(repo, "06_clean", declared="live")
    _notebook(repo, "07_also_clean", declared="live")

    assert _run(artifacts) == 0
    assert _run(artifacts, "--notebook", "06_clean") == 0


def test_an_unknown_notebook_refuses_rather_than_passing_vacuously(corpus):
    # 中文说明
    # 文件主名拼错时，不得将其理解为“没有需要检查的内容”。将范围限定为案例研究中
    # 不存在的笔记本，会使所有检查结果都无法阻止启动。这正是整个检查器要捕捉的缺陷：
    # 检查看似执行了，实际却悄无声息地跳过了所有对象。
    """A typo'd stem must not read as "nothing to check". Scoping to a notebook the case study
    does not hold leaves every finding non-fatal, which is the shape of the defect this whole
    checker exists to catch: a check that silently applies to nothing."""
    repo, artifacts = corpus
    _notebook(repo, "06_clean", declared="live")
    _notebook(repo, "07_stale", declared="gen1")

    with pytest.raises(SystemExit) as exit_info:
        _run(artifacts, "--notebook", "99_not_here")
    assert exit_info.value.code == 2
