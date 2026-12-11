# 中文说明
# 项目中各处安装的 ruff 必须是同一版本。
#
# ruff 有三处独立安装：`uv run ruff` 使用 dev 可选依赖组中的版本，pre-commit 钩子使用自己的版本，CI 的 `lint` 作业则使用 `uvx ruff@<version>`。只有这项测试确保三者版本一致。版本不同时，它们会把同一段代码格式化成不同的样子：0.15.14 改写了 `21_rl_execution_hedging/07_backtest_with_impact.py` 中一条已提交的多行 `assert ..., (...)`，而 0.15.8 的钩子又将其改了回去。
#
# 这会影响实际工作流程。按照 `notebooks/TEACHING_WORKER.md` 的要求，执行者先格式化 `.py`，再运行 `jupytext --sync`，然后执行笔记本并提交。jupytext 会将 `.py` 源码嵌入 `.ipynb`，因此，如果钩子在提交时又把格式改回去，刚执行完的笔记本就成了基于旧版源码的渲染结果，无法通过笔记本同步检查。执行者于是不得不对原本没有问题的笔记本重新同步、重新执行并重新写入标记。如果与 CI 固定的版本不一致，即使贡献者自己的 ruff 判定格式无误，`lint` 作业也会因此失败。
"""Every ruff in the project is one version.

There are three separate installs: `uv run ruff` from the dev extra, the pre-commit
hook, and `uvx ruff@<version>` in the `lint` CI job. Nothing but this test makes them
agree, and when they differ they format the same code differently - 0.15.14 rewrote a
committed multi-line `assert ..., (...)` in
`21_rl_execution_hedging/07_backtest_with_impact.py` and the 0.15.8 hook rewrote it
back.

That is not cosmetic. `notebooks/TEACHING_WORKER.md` has a worker format the `.py`,
`jupytext --sync`, execute, then commit; jupytext embeds the `.py` source in the
`.ipynb`, so the hook's counter-reformat at commit time makes the freshly executed
notebook a stale render of its own source and the notebook-sync gate rejects it. The
worker then re-syncs, re-executes and re-stamps a notebook nothing was wrong with.
Against the CI pin the same disagreement is a red `lint` job on formatting the
contributor's own ruff called clean.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
RUFF_PRE_COMMIT = "https://github.com/astral-sh/ruff-pre-commit"


def _pyproject_ruff_pin() -> str:
    # 中文说明
    # dev 可选依赖组固定的确切版本，例如 "0.15.14"。
    """The exact version the dev extra pins, e.g. "0.15.14"."""
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    dev = pyproject["project"]["optional-dependencies"]["dev"]
    pins = [
        match.group(1)
        for spec in dev
        if (match := re.fullmatch(r"ruff==([0-9][^\s;]*)", spec.strip()))
    ]

    assert pins, f"the dev extra must pin ruff exactly (`ruff==X.Y.Z`); found {dev}"
    return pins[0]


def _pre_commit_ruff_rev() -> str:
    # 中文说明
    # ruff 钩子的修订版本号，已去掉开头的 `v`。
    """The rev of the ruff hook, with the leading `v` stripped."""
    config = yaml.safe_load((REPO_ROOT / ".pre-commit-config.yaml").read_text())
    revs = [repo["rev"] for repo in config["repos"] if repo.get("repo") == RUFF_PRE_COMMIT]

    assert len(revs) == 1, f"expected exactly one {RUFF_PRE_COMMIT} entry, found {revs}"
    return revs[0].lstrip("v")


def _workflow_ruff_pins() -> set[str]:
    # 中文说明
    # `lint` 作业通过 `uvx ruff@<version>` 固定的所有版本。
    """Every version the `lint` job pins through `uvx ruff@<version>`."""
    workflow = (REPO_ROOT / ".github" / "workflows" / "test.yml").read_text()
    pins = set(re.findall(r"uvx\s+ruff@([0-9][^\s]*)", workflow))

    assert pins, "the lint job must pin ruff explicitly (`uvx ruff@X.Y.Z`)"
    return pins


def test_pre_commit_ruff_matches_the_project_pin() -> None:
    assert _pre_commit_ruff_rev() == _pyproject_ruff_pin(), (
        "the ruff pre-commit hook and the project's ruff pin are different versions, "
        "so `uv run ruff format` and `pre-commit run ruff-format` disagree; "
        "bump both together"
    )


def test_ci_ruff_matches_the_project_pin() -> None:
    # 中文说明
    # 这是第三处安装。如果它的版本不一致，PR 检查就会报红。
    """A third install, and the one whose disagreement shows up as a red PR."""
    assert _workflow_ruff_pins() == {_pyproject_ruff_pin()}, (
        "the `uvx ruff@...` pins in .github/workflows/test.yml and the project's ruff "
        "pin are different versions, so the lint job rejects formatting a contributor's "
        "own ruff calls clean; bump them together"
    )


def test_the_lock_resolves_the_pinned_ruff() -> None:
    # 中文说明
    # 固定版本后，如果没有据此重新生成锁文件，实际安装的就会是其他版本。
    """A pin the lock has not been regenerated against installs some other version."""
    pin = _pyproject_ruff_pin()
    lock = (REPO_ROOT / "uv.lock").read_text()

    assert f'name = "ruff"\nversion = "{pin}"' in lock, (
        f"uv.lock does not resolve ruff {pin}; run `uv lock` after changing the pin"
    )
