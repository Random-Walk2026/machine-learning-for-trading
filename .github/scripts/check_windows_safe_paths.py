#!/usr/bin/env python3
# 中文说明
# 如果受 Git 跟踪的任何路径无法在 Windows 上创建，检查就会失败。
#
# Windows 上的 Git 会拒绝检出带有 NTFS 保留字符的路径。因此，只要一个文件名不合法，整个仓库就无法在该平台正常克隆并检出。下面的文件就曾触发这个问题：
#
#     data/factors/aqr/source/ESG_efficient_frontier_portfolios_vF.xlsx?sc_lang=en
#
# 读者在问题 #433 中报告了故障。AQR 下载工具把 URL 的查询字符串 `?sc_lang=en` 也写进了文件名，导致所有 Windows 读者看到下面的错误，完全无法检出工作树：
#
#     error: invalid path 'data/factors/aqr/source/ESG_..._vF.xlsx?sc_lang=en'
#
# 对 `git ls-files` 的结果进行静态检查，无须导入项目模块、联网或读取数据。
"""Fail if any tracked path cannot exist on Windows.

Git on Windows refuses to check out a path containing a character NTFS reserves,
so a single bad filename makes the whole repository unclonable there - not the
one file, the clone. That is what happened with

    data/factors/aqr/source/ESG_efficient_frontier_portfolios_vF.xlsx?sc_lang=en

which reached readers as issue #433: the `?sc_lang=en` is a URL query string that
the AQR downloader carried into the filename. Every Windows reader hit

    error: invalid path 'data/factors/aqr/source/ESG_..._vF.xlsx?sc_lang=en'

and could not check the tree out at all.

Static check over `git ls-files` - no imports, no network, no data.
"""

from __future__ import annotations

import re
import subprocess
import sys
from collections import defaultdict

# NTFS 保留的字符。此处省略反斜杠和正斜杠，因为 Git 已用 `/` 作为路径分隔符，并拒绝文件名中的 `\`。
RESERVED_CHARS = set('<>:"|?*') | {chr(c) for c in range(32)}

# 保留设备名，无论是否带扩展名，也无论字母大小写。
RESERVED_NAMES = (
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)

_RESERVED_CHAR_RE = re.compile(f"[{re.escape(''.join(sorted(RESERVED_CHARS)))}]")


def tracked_paths() -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", "-z"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return [p for p in out.split("\0") if p]


def check(paths: list[str]) -> list[str]:
    # 中文说明
    # 每条不合规路径返回一行易读的失败原因。
    """Return one human-readable failure line per offending path."""
    failures: list[str] = []
    lowered: dict[str, list[str]] = defaultdict(list)

    for path in paths:
        lowered[path.lower()].append(path)

        for segment in path.split("/"):
            bad = sorted({m.group() for m in _RESERVED_CHAR_RE.finditer(segment)})
            if bad:
                shown = ", ".join(repr(c) for c in bad)
                failures.append(f"{path}\n    reserved character(s) on Windows: {shown}")

            # `NUL.txt` 和 `NUL` 都是保留名称，判断依据是扩展名前的主名。
            if segment.split(".")[0].upper() in RESERVED_NAMES:
                failures.append(f"{path}\n    reserved device name on Windows: {segment!r}")

            # Windows 会自动剥除这些尾随字符，实际检出的名称因而会变。
            if segment != segment.rstrip(" .") and segment not in (".", ".."):
                failures.append(f"{path}\n    trailing space or dot: {segment!r}")

    # Windows 文件系统不区分大小写。仅字母大小写不同的两条路径会在检出时发生冲突，其中一个文件会被另一个悄然覆盖。
    for group in lowered.values():
        if len(group) > 1:
            failures.append(
                "case-insensitive collision on Windows:\n    " + "\n    ".join(sorted(group))
            )

    return failures


def main() -> int:
    failures = check(tracked_paths())
    if failures:
        print("Tracked paths that break `git clone` on Windows:\n", file=sys.stderr)
        for failure in failures:
            print(f"  {failure}", file=sys.stderr)
        print(
            f"\n{len(failures)} problem(s). Rename with `git mv`; a path like this makes the "
            "whole repository unclonable on Windows, not just the file.",
            file=sys.stderr,
        )
        return 1

    # 显示文字：检查通过：受 Git 跟踪的所有路径在 Windows 上均合法。
    print("OK: all tracked paths are valid on Windows.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
