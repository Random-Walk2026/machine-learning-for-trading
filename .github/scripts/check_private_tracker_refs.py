#!/usr/bin/env python3
# 中文说明
# 受 Git 跟踪的任何文件如提及私有问题跟踪库，就让检查失败。
#
# 本仓库的部分开发工作在一个私有仓库中跟踪。过去，注释、文档字符串、测试消息和笔记本单元格会引用那里的问题编号，公开仓库的读者因而会遇到无法打开的引用。原先有 263 行含有这类引用，后来已改写为直接说明缺陷。
#
# 不检查单独的 `#N`。在 GitHub 上，它指向当前仓库自己的问题单或拉取请求，而绝大多数此类编号确实如此。
#
# 使用 `git grep` 对受版本控制的文件树进行静态检查，只需标准库，无须联网或加载数据。`--selftest` 用来确认匹配模式仍能抓到曾经泄漏过的引用形式。
"""Fail if any tracked file names the private issue tracker.

Work on this repository is tracked partly in a private repository. Its issue numbers
used to be cited in comments, docstrings, test messages and notebook cells, where a
reader of the public repository meets a reference they cannot open. 263 lines carried
one before they were rewritten to describe the defect instead.

A bare `#N` is not checked: on GitHub it resolves to this repository's own issues and
pull requests, which is what most of them are.

Static check over the tracked tree with `git grep` - no imports beyond the standard
library, no network, no data. `--selftest` proves the pattern still catches the shapes
that leaked.
"""

from __future__ import annotations

import re
import subprocess
import sys

# 在运行时拼接模式，避免本文件匹配到自己。
PRIVATE_REPO = "agent" + "-workspace"
PATTERN = re.escape(PRIVATE_REPO)


def find_references() -> list[str]:
    # 中文说明
    # 对每一行提及私有跟踪库的受控文件内容，返回 `path:line: text`。
    """Return `path:line: text` for every tracked line that names the private tracker."""
    result = subprocess.run(
        ["git", "grep", "-n", "-I", "-E", PATTERN],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode not in (0, 1):
        raise RuntimeError(f"git grep failed: {result.stderr.strip()}")
    return [line for line in result.stdout.splitlines() if line]


def selftest() -> int:
    leaked = [
        f"# Fixed under ml4t/{PRIVATE_REPO}#1077.",
        f"    the {PRIVATE_REPO} #218 horizon",
        f'"fixture feeds). `ml4t/{PRIVATE_REPO}#1019`."',
        f"https://github.com/ml4t/{PRIVATE_REPO}/issues/920",
    ]
    clean = [
        "# Fixed in public PR #1209.",
        "# agent workspace settings live elsewhere",
    ]
    missed = [s for s in leaked if not re.search(PATTERN, s)]
    flagged = [s for s in clean if re.search(PATTERN, s)]
    for s in missed:
        # 显示文字：自检：未检出本应拦截的引用形式：`{s!r}`
        print(f"selftest: a leaked shape is not caught: {s!r}")
    for s in flagged:
        # 显示文字：自检：误报了一行无问题的文本：`{s!r}`
        print(f"selftest: a clean line is flagged: {s!r}")
    if missed or flagged:
        return 1
    # 显示文字：自检：检出 `{len(leaked)}` 种不当引用形式，`{len(clean)}` 行正常文本通过检查
    print(f"selftest: {len(leaked)} leaked shapes caught, {len(clean)} clean lines pass")
    return 0


def main() -> int:
    if "--selftest" in sys.argv[1:]:
        return selftest()
    hits = find_references()
    if not hits:
        # 显示文字：未发现对私有问题跟踪库的引用
        print("private tracker references: none")
        return 0
    # 显示文字：有 `{len(hits)}` 行受版本控制的文本提及私有问题跟踪库。公开仓库的读者无法访问该库，请直接说明缺陷。
    print(
        f"{len(hits)} tracked line(s) name the private tracker. A public reader cannot open "
        "it: describe the defect instead of citing its number.\n"
    )
    for hit in hits:
        print(f"  {hit[:200]}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
