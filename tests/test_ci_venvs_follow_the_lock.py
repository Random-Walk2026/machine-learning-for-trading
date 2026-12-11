# 中文说明
# CI 作业的环境由 `uv.lock` 决定，不应随当天发布的版本而变。
#
# `.github/workflows/test.yml` 中有三个作业刻意使用 `uv pip install` 构建小型虚拟环境，而不去同步整个项目。`guards` 和 `test-unit` 用于快速把关，完整同步的开销会超过检查本身。只要*列表*中只写包名，*版本*仍取自锁文件，这样取舍就很合理。
#
# 但实际使用的版本并非取自锁文件。`test-unit` 安装的是 `"ml4t-diagnostic>=0.1.2"`。2026-09-05 发布的 `ml4t-diagnostic` 0.1.4 中，`WalkForwardCV` 按从早到晚的顺序返回各折。下次运行时，作业装上了这个版本，`generate_cv_splits` 对每个案例研究的配置都抛出了异常。尽管仓库中的提交毫无变化，`main` 及从它切出的每个分支都未能通过 `test-unit` 这项必需检查。`uv.lock` 自始至终写的都是 0.1.2，而负责检验仓库的作业却没有在仓库声明的环境中进行检验。
#
# 这与 `check_env_matches_lock.py` 针对的是同一类问题：当初正是因为 Docker 镜像以同样的方式偏离了锁文件，才有了这个脚本。修复方法与 `envs/ml4t/Dockerfile` 已经采用的方法相同：将锁文件导出为一份所有版本均已固定的 requirements 文件，交给 `uv` 作为约束文件。
#
# 因此，这里的断言检验的是工作流应遵守的约定，而非其具体写法。工作流中的每次 `uv pip install` 都必须受锁文件约束。命令列出的包都不能带版本号，因为一旦在两处指定版本，两者就可能开始分歧。列出的每个包也都必须确实存在于锁文件中，因为约束文件无法约束未列入其中的包，该包的版本因而会在没有提示的情况下失去锁定。
"""A CI job's environment is decided by `uv.lock`, not by whatever released today.

Three jobs in `.github/workflows/test.yml` build a small venv with `uv pip install`
rather than syncing the project, deliberately: `guards` and `test-unit` are fast
gates and a full sync would cost more than the checks they run. That is a
reasonable trade as long as the *list* is names and the *versions* still come from
the lock.

They did not. `test-unit` installed `"ml4t-diagnostic>=0.1.2"`, and on 2026-09-05
`ml4t-diagnostic` 0.1.4 shipped with `WalkForwardCV` returning folds oldest-first.
The next run picked it up, `generate_cv_splits` raised on every case study's
configuration, and `test-unit` - a required check - went red on `main` and on every
branch cut from it with no commit in the repository having changed. `uv.lock` said
0.1.2 throughout, and the job that was measuring the repository was not measuring
the environment the repository declares.

That is the same shape as `check_env_matches_lock.py`, which exists because the
Docker image drifted off the lock the same way. The fix is the same one
`envs/ml4t/Dockerfile` already uses: export the lock as a fully-pinned requirements
file and hand it to `uv` as a constraint.

So this asserts the contract rather than the text. Every `uv pip install` in the
workflow constrains against the lock; no package it names carries a version, because
naming one is how the two sources of truth start to disagree; and every package it
names is actually in the lock, because a constraint file that does not mention a
package does not constrain it and the pin would be silently absent.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
WORKFLOW = REPO_ROOT / ".github/workflows/test.yml"
LOCK = REPO_ROOT / "uv.lock"

# uv 本身和项目本身。`uv` 是安装工具，并非依赖项；`ml4t` 就是本仓库，锁文件不固定它的版本。
NOT_LOCKED = frozenset({"uv", "ml4t"})


def _install_commands() -> list[str]:
    # 中文说明
    # 工作流中的每次 `uv pip install` 调用，续行已合并。
    """Each `uv pip install` invocation in the workflow, line continuations joined."""
    text = WORKFLOW.read_text(encoding="utf-8").replace("\\\n", " ")
    return [line.strip() for line in text.splitlines() if "uv pip install" in line]


def _named_packages(command: str) -> list[str]:
    # 中文说明
    # 安装命令中的包参数，已去除选项及其值。
    """The package arguments of an install command, options and their values removed."""
    tokens = command.split("uv pip install", 1)[1].split()
    packages: list[str] = []
    skip = False
    for token in tokens:
        if skip:
            skip = False
            continue
        if token.startswith("-"):
            skip = "=" not in token
            continue
        packages.append(token.strip("\"'"))
    return packages


def _locked_names() -> set[str]:
    lock = tomllib.loads(LOCK.read_text(encoding="utf-8"))
    return {p["name"].lower().replace("_", "-") for p in lock["package"]}


def test_the_workflow_still_builds_venvs_by_hand():
    # 中文说明
    # 这是这些测试的前提。如果这些作业将来改为同步整个项目，就删除此文件。
    """The premise. If these jobs ever sync the project instead, delete this file."""
    assert _install_commands(), (
        "no `uv pip install` left in test.yml - if the fast gates now sync the "
        "project, this whole contract is moot and the file should go"
    )


def test_every_hand_built_venv_is_constrained_by_the_lock():
    for command in _install_commands():
        assert "--constraint" in command, (
            "an unconstrained `uv pip install` resolves to whatever released today, "
            "so an external publish decides what a required check measures:\n"
            f"  {command.strip()}"
        )


def test_no_installed_package_carries_a_version():
    # 中文说明
    # 在工作流中指定版本，就多了一个版本依据，而最终应以锁文件为准。
    #
    # `jupytext==1.19.3` 曾与 `"ml4t-diagnostic>=0.1.2"` 并列出现，两种写法都不该出现在这里：前者重复了锁文件的版本，锁文件更新后它就会悄然过时；后者只设下限，允许安装任何更新的版本。
    """A version in the workflow is a second source of truth, and it loses.

    `jupytext==1.19.3` sat beside `"ml4t-diagnostic>=0.1.2"` and both were wrong to
    be there: one duplicated the lock and would silently go stale against it, the
    other was a floor that let anything newer in.
    """
    offenders = [
        pkg
        for command in _install_commands()
        for pkg in _named_packages(command)
        if re.search(r"[=<>~!]", pkg)
    ]

    assert not offenders, (
        f"{offenders} pin or bound a version in the workflow; uv.lock decides these. "
        "Name the package and let the constraint file pin it."
    )


def test_every_installed_package_is_in_the_lock():
    # 中文说明
    # 约束文件只能约束其中列出的包。
    #
    # 如果安装锁文件中没有的包，即使作业现在看起来已锁定版本，同样的缺陷也会在这个包上悄然重现。
    """A constraint file only constrains what it mentions.

    Installing a package the lock has never heard of reintroduces the defect for
    that one package, silently, in a job that now looks pinned.
    """
    locked = _locked_names()
    missing = sorted(
        {
            pkg.lower().replace("_", "-")
            for command in _install_commands()
            for pkg in _named_packages(command)
        }
        - locked
        - NOT_LOCKED
    )

    assert not missing, (
        f"{missing} are installed in CI but absent from uv.lock, so the constraint "
        "file cannot pin them and they resolve freely. Add them to the project's "
        "dependencies, or drop them."
    )
