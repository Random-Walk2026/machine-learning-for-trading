#!/usr/bin/env python3
# 中文说明
# 如果环境中已安装的发行包与 uv.lock 不符，则检查失败。
#
# 每章和每个案例研究的任务都在 `ml4t/ml4t:latest` 容器中运行。镜像按锁文件构建，但锁文件一经更新，镜像就可能在没有提示的情况下偏离它。2026-07-16 构建的镜像包含 `ml4t-models==0.1.0a4`，而 pyproject 在 2026-07-21 将要求改为 `>=0.1.0a6`。于是公开 CI 有十一天使用的依赖组合与仓库声明不一致。`0.1.0a4` 的 IPCA 求解器确实有缺陷，笔记本报错的表现却像是数值计算问题，结果团队围绕笔记本本身排查了四轮。
#
# 此前没有检查会比较两者，本脚本直接在目标环境内进行比较，无须联网。凡已安装且由锁文件指定版本的发行包，都应使用相应的锁定版本。
#
# 这项检查防范一种常见误判：开发机和 CI 用同一份代码、同一份数据得出不同结果时，硬件不同和依赖组合不同可能产生完全相同的症状，但其中只有依赖版本易于核查。
#
# ## 显式声明例外
#
# `envs/ml4t/Dockerfile` 从 CUDA 索引构建 torch 软件栈，没有使用锁文件中的构建，因此按设计这些发行包的构建版本更新。在此列出它们，是因为 LightGBM 4.7 的 nvlink 构建失败就源于未声明的例外：当时 `lightgbm` 被排除在由锁文件导出的约束之外，随后以浮动的 `>=4.6` 安装，最终升级到了一个无法构建的版本。因此这里刻意要求检查 LightGBM。Dockerfile 现在将它固定为锁文件中的精确版本，本检查负责核实这一要求。
#
# 对于 `[tool.uv] override-dependencies` 中列出的发行包，按覆盖规则中的版本约束进行检查。覆盖规则表示 uv 可以要求与依赖关系图原有要求不同的版本，而普通的 pip 安装无法复现这种行为。
#
# 用法：
#     python .github/scripts/check_env_matches_lock.py [--lock uv.lock] [--pyproject pyproject.toml]
"""Fail when the environment's installed distributions do not match uv.lock.

`ml4t/ml4t:latest` is the container every chapter and case-study job runs in. It
is built from the lock and drifts from it silently the moment the lock moves: the
image built 2026-07-16 carried `ml4t-models==0.1.0a4` while pyproject moved to
`>=0.1.0a6` on 2026-07-21, so for eleven days public CI ran a dependency set the
repository did not declare. `0.1.0a4`'s IPCA solver was genuinely broken, and the
notebook that failed on it read as a numerical problem, which cost four rounds of
investigation aimed at the notebook.

Nothing compared the two. This does, from inside the environment, with no network:
every installed distribution the lock pins must be at the locked version.

The general trap it closes: when a dev machine and CI disagree on the same code
and data, "different hardware" and "different dependency set" produce identical
symptoms, and only one of them is cheap to check.

## The carve-out is declared, not implicit

`envs/ml4t/Dockerfile` builds the torch stack from the CUDA index rather than from
the lock, so those distributions are a newer build than the lock's by design. They
are named here because an undeclared carve-out is what the LightGBM 4.7 nvlink
failure cost: `lightgbm` was excluded from the lock-derived constraint and then
installed as a floating `>=4.6`, which drifted to a version that could not build.
It is deliberately NOT exempt here - the Dockerfile now pins it to the lock's exact
version, and this check is what holds that.

A distribution `[tool.uv] override-dependencies` names is held to that override's
specifier rather than to the lock, because an override is uv asserting a version
against what the dependency graph asks for and a pip install cannot reproduce it.

Usage:
    python .github/scripts/check_env_matches_lock.py [--lock uv.lock] [--pyproject pyproject.toml]
"""

from __future__ import annotations

import argparse
import sys
import tomllib
from importlib.metadata import distributions
from pathlib import Path

from packaging.requirements import Requirement
from packaging.version import Version

REPO_ROOT = Path(__file__).resolve().parents[2]

# 镜像刻意采用锁文件以外版本的发行包，以及分别这样做的原因。此处列名意味着目标环境本就不应使用锁文件中的版本。见 envs/ml4t/Dockerfile：它从 download.pytorch.org 安装 torch 的 cu128 构建，其余包的版本由该 wheel 自身的严格约束选定。
DECLARED_OFF_LOCK = {
    "torch": "built from the cu128 index, newer than the lock's generic build",
    "torchvision": "pinned by the cu128 torch wheel",
    "torchaudio": "pinned by the cu128 torch wheel",
    "triton": "pinned by the cu128 torch wheel",
    "setuptools": "held below 82 by the cu128 torch wheel",
    "pip": "the environment's own installer, from the interpreter, not resolved by the project",
}
# torch 构建严格锁定的 CUDA 运行时 wheel 包，按包名前缀识别。
DECLARED_OFF_LOCK_PREFIXES = ("nvidia-",)


def overridden_dependencies(pyproject_path: Path) -> dict[str, Requirement]:
    # 中文说明
    # `[tool.uv] override-dependencies` 强制锁文件按覆盖规则解析的发行包。
    #
    # uv 的覆盖规则指定的版本可以与依赖关系图的要求冲突，pip 没有等价机制。这里设置 `protobuf>=5.0`，因为 protobuf 4.x 在 Python 3.14 上存在 C 扩展元类缺陷。锁文件据此解析为 protobuf 7.35.0，而 `opentelemetry-proto` 要求 `<7.0`。在镜像中用 pip 安装会解析为 6.33.6，对于 pip 来说这是正确结果。
    #
    # 因此，有覆盖规则的发行包应满足该规则。如果直接免检，protobuf 4.x 也会通过，而设置这条规则恰恰是为了排除该版本。
    """Distributions `[tool.uv] override-dependencies` forces the lock to resolve.

    An override is uv asserting a version against what the dependency graph asks
    for, and pip has no equivalent: `protobuf>=5.0` is overridden here because
    protobuf 4.x has a C-extension metaclass bug on Python 3.14, and the lock then
    resolves protobuf 7.35.0 while `opentelemetry-proto` requires `<7.0`. A pip
    install into the image resolves 6.33.6 and is right to.

    So an overridden distribution is held to the override rather than to the lock.
    It is not exempt from checking: exempting it outright would let protobuf 4.x
    through, which is the version the override exists to keep out.
    """
    if not pyproject_path.is_file():
        return {}
    project = tomllib.loads(pyproject_path.read_text())
    overrides = (project.get("tool", {}).get("uv", {}) or {}).get("override-dependencies", [])
    parsed = [Requirement(spec) for spec in overrides]
    return {canonical(requirement.name): requirement for requirement in parsed}


def canonical(name: str) -> str:
    # 中文说明
    # 按 PEP 503 规范化名称，使发行包名称的比较不受大小写和分隔符写法影响。
    """PEP 503 normalization: distribution names compare case- and separator-insensitively."""
    return name.lower().replace("_", "-").replace(".", "-")


def locked_versions(lock_path: Path) -> dict[str, str]:
    # 中文说明
    # 以 {canonical name: version} 形式返回 uv.lock 解析的所有包。
    """{canonical name: version} for every package uv.lock resolves."""
    lock = tomllib.loads(lock_path.read_text())
    return {
        canonical(package["name"]): package["version"]
        for package in lock.get("package", [])
        if "version" in package
    }


def installed_versions() -> dict[str, str]:
    # 中文说明
    # 以 {canonical name: version} 形式返回当前环境中所有可导入的发行包。
    """{canonical name: version} for every distribution importable here."""
    found: dict[str, str] = {}
    for dist in distributions():
        name = dist.metadata["Name"]
        if name and dist.version:
            found.setdefault(canonical(name), dist.version)
    return found


def is_declared_off_lock(name: str, overridden: dict[str, Requirement] | None = None) -> bool:
    # 中文说明
    # 判断这个发行包是否需要按锁文件以外的依据比对。
    """Whether this distribution is compared against something other than the lock."""
    return (
        name in DECLARED_OFF_LOCK
        or name in (overridden or {})
        or name.startswith(DECLARED_OFF_LOCK_PREFIXES)
    )


def drift(
    locked: dict[str, str],
    installed: dict[str, str],
    overridden: dict[str, Requirement] | None = None,
) -> list[tuple[str, str, str]]:
    # 中文说明
    # 对每个不符的发行包，返回（名称、要求满足的版本、已安装版本）。
    #
    # 只比较既有版本要求、又实际安装的发行包。锁文件也会解析其他平台或可选功能专用的包，当前环境原本就无须安装它们。镜像为了控制体积而有意少装一些包，并不构成版本偏移。若对已锁定的包安装了*不同版本*，CI 的结果才无法可靠归因于当前提交。
    #
    # 有覆盖规则的发行包按其覆盖规则的版本约束进行比较，因为仓库对它实际声明的是这项要求。见 :func:`overridden_dependencies`。
    """(name, what is required, installed version) for every distribution that disagrees.

    Only distributions that are both required and installed are compared. The lock
    resolves platform- and extra-specific packages this environment is not meant to
    carry, and an image that deliberately installs less than the lock is a size
    decision rather than drift; installing a *different version* of something that
    is pinned is what makes a CI result unattributable.

    An overridden distribution is compared against the override's specifier instead
    of the lock's version, because that is what the repository actually declares
    for it - see :func:`overridden_dependencies`.
    """
    overridden = overridden or {}
    mismatched = [
        (name, locked[name], version)
        for name, version in installed.items()
        if name in locked and not is_declared_off_lock(name, overridden) and locked[name] != version
    ]
    mismatched += [
        (name, str(requirement.specifier), installed[name])
        for name, requirement in overridden.items()
        if name in installed
        and not requirement.specifier.contains(Version(installed[name]), prereleases=True)
    ]
    return sorted(mismatched)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, default=REPO_ROOT / "uv.lock")
    parser.add_argument("--pyproject", type=Path, default=REPO_ROOT / "pyproject.toml")
    args = parser.parse_args()

    if not args.lock.is_file():
        print(f"no lock file at {args.lock}", file=sys.stderr)
        return 2

    locked = locked_versions(args.lock)
    installed = installed_versions()
    overridden = overridden_dependencies(args.pyproject)
    mismatched = drift(locked, installed, overridden)
    compared = sum(
        1 for name in installed if name in locked and not is_declared_off_lock(name, overridden)
    )

    # 显示文字：`{args.lock}` 解析出 `{len(locked)}` 个包，当前环境共安装了 `{len(installed)}` 个包
    print(f"{args.lock} resolves {len(locked)} packages; {len(installed)} are installed here")
    # 显示文字：已比较 `{compared}` 个，另有显式声明的 `{len(DECLARED_OFF_LOCK)}` 个包及 nvidia-* 采用锁文件以外的版本
    print(f"compared {compared}, off-lock by declaration {len(DECLARED_OFF_LOCK)} + nvidia-*")
    for name, requirement in sorted(overridden.items()):
        state = installed.get(name, "not installed")
        # 显示文字：按 pyproject 的覆盖规则检查：`{requirement}`（`{state}`）
        print(f"held to pyproject's override instead of the lock: {requirement} ({state})")

    if not mismatched:
        # 显示文字：参与比较的 `{compared}` 个发行包均为锁定版本，另有 `{len(overridden)}` 个的版本符合覆盖规则。未参与比较的是上文声明可采用锁文件外版本的包，以及锁文件未指定版本的包。
        print(
            f"all {compared} compared distributions are at their locked version, and "
            f"{len(overridden)} at a version their override allows. Not compared: the "
            "declared off-lock names above, and anything the lock does not pin."
        )
        return 0

    # 显示文字：已安装的发行包中有 `{len(mismatched)}` 个与声明不符：
    print(f"\n{len(mismatched)} installed distributions do not match what is declared:")
    for name, want, have in mismatched:
        # 显示文字：`{name}` 要求 `{want}`，已安装 `{have}`
        print(f"  {name}: {want} required, installed {have}")
    # 显示文字：此环境与仓库声明的环境不同，在这里测得的结果无法作为本次提交的验证依据。请重新构建镜像，或在 DECLARED_OFF_LOCK 中声明差异并注明原因。
    print(
        "\nThis environment is not the one the repository declares, so a result "
        "measured in it is not evidence about this commit. Rebuild the image, or "
        "declare the difference in DECLARED_OFF_LOCK with the reason."
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
