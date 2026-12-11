# 中文说明
# 从已提交的笔记本中移除单元格元数据中的空 ``"tags": []``。
#
# Papermill 会给它执行的每个单元格写入一个空的 ``tags`` 列表。本仓库的笔记本通过 jupytext 配对，并设置了 ``cell_metadata_filter: "tags,-all"``，因此 ``tags`` 是一个*受跟踪*的键。如果 ``.ipynb`` 有空列表，而 ``.py`` 没有，配对文件之间就存在实际差异。
#
# 如果 ``.ipynb`` 比配对的 ``.py`` 更新且内容不同，JupyterLab 的 jupytext 内容管理器会拒绝打开笔记本，读者看到的是 ``File Load Error`` 对话框。公开问题 #372 因此将故障描述为“笔记本已损坏”。实际上内容完好，只有元数据失去同步。
#
# 空标签列表不携带信息，可以无损移除。非空标签（``parameters``、``injected-parameters``）有实际用途，必须保留。
#
# 少数 ``.py`` 文件也有同一遗留标记（``# %% tags=[]``），源自 ``jupytext --sync`` 的传播。这些配对文件**彼此一致**，能够正常加载，所以这里会跳过它们。只清理 ``.ipynb`` 一侧才会破坏配对关系。检查所要求的是配对一致，遗留字段可以存在。保持配对的 ``.py`` 原样还能使这些笔记本的来源记录继续有效，因为检查要对 ``.py`` 的 Git 对象计算哈希。这也是本工具从不编辑 ``.py`` 的原因。
#
# 与 ``sanitize_notebook_paths.py`` 一样，脚本直接编辑原始 ``.ipynb`` 文本。仓库中有些文件即使没有修改内容，重新序列化 JSON 也会得到不同的字节，产生大片无关差异。直接编辑文本可以把差异限制在删除的行上。
#
# 重复运行结果相同，第二次运行不会再修改文件。配套测试（``tests/test_notebook_output_hygiene.py``）一旦发现残留的空标签，就会使 CI 失败。
#
# 用法：
#     uv run python .github/scripts/strip_empty_cell_tags.py            # 就地改写
#     uv run python .github/scripts/strip_empty_cell_tags.py a.ipynb    # 处理指定笔记本
#     uv run python .github/scripts/strip_empty_cell_tags.py --check    # 仅报告，仍需清理时以状态码 1 退出
"""Strip empty ``"tags": []`` cell metadata from committed notebooks.

Papermill stamps every cell it executes with an empty ``tags`` list. Our
notebooks are jupytext-paired with ``cell_metadata_filter: "tags,-all"``, so
``tags`` is a *tracked* key: an empty list in the ``.ipynb`` that the ``.py``
does not carry counts as a real difference between the pair.

JupyterLab's jupytext contents manager refuses to open a paired notebook whose
``.ipynb`` is newer than its ``.py`` and disagrees with it, so readers get a
``File Load Error`` dialog instead of a notebook (reported as "corrupted
notebooks" in public issue #372). The content is fine; only the metadata is out
of sync.

Empty tag lists carry no information, so removing them is lossless. Non-empty
tags (``parameters``, ``injected-parameters``) are load-bearing and preserved.

A handful of ``.py`` files carry the same fossil (``# %% tags=[]``) because a
``jupytext --sync`` propagated it. Those pairs *agree*, so they load fine and are
NOT part of this bug; stripping only the ``.ipynb`` side would be what breaks
them. They are skipped: the invariant is that the pair agrees, not that the
fossil is gone. Leaving their ``.py`` untouched also keeps the provenance stamps
of those notebooks valid (the gate hashes the ``.py`` blob), which is why this
tool never edits a ``.py``.

Like ``sanitize_notebook_paths.py`` this edits the raw ``.ipynb`` text rather
than reserializing the JSON: a no-op round-trip is *not* byte-identical for
every notebook in this repo, so reserializing would produce large spurious
diffs. Editing the text keeps the diff to the removed lines.

Idempotent: running twice is a no-op. A companion test
(``tests/test_notebook_output_hygiene.py``) fails CI if any empty tag survives.

Usage:
    uv run python .github/scripts/strip_empty_cell_tags.py            # rewrite in place
    uv run python .github/scripts/strip_empty_cell_tags.py a.ipynb    # selected notebooks
    uv run python .github/scripts/strip_empty_cell_tags.py --check    # report only, exit 1 if dirty
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from sanitize_notebook_paths import REPO_ROOT, _iter_notebooks

# 根据 ``tags`` 是否为单元格元数据对象中的最后一个键，序列化后有两种写法。两种都要完整移除，匹配还应包括逗号，以保证周围的 JSON 仍然合法。
#
# 位于对象中间：  "tags": [],          -> 删除本行
# 最后一个键：    ...,\n   "tags": []  -> 删除本行及前面的逗号
#
# ``\[\]`` 只会匹配**空**列表，因此不会触及跨行书写的非空标签区块（"tags": [\n "parameters"\n ]）。
PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r'[ \t]*"tags": \[\],\n'), ""),
    (re.compile(r',\n[ \t]*"tags": \[\]\n'), "\n"),
    (re.compile(r'[ \t]*"tags": \[\]\n'), ""),
]


def strip_text(text: str) -> tuple[str, int]:
    n = 0
    for pat, new in PATTERNS:
        text, k = pat.subn(new, text)
        n += k
    return text, n


def paired_py_has_fossil(nb: Path) -> bool:
    # 中文说明
    # 如果配对的 .py 文件本身也有 `tags=[]` 标记，则返回 True。
    #
    # 此时两侧内容相符，笔记本能够加载。只清理一侧会破坏配对关系。详见模块文档字符串。
    """True if this notebook's paired .py carries `tags=[]` markers of its own.

    Both sides then agree and the notebook loads; stripping one side would break
    the pair. See module docstring.
    """
    py = nb.with_suffix(".py")
    return py.exists() and "tags=[]" in py.read_text(encoding="utf-8", errors="replace")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="report only; exit 1 if any found")
    ap.add_argument("paths", nargs="*", type=Path, help="notebooks to inspect (default: all)")
    args = ap.parse_args()

    notebooks = (
        [path.resolve().with_suffix(".ipynb") for path in args.paths]
        if args.paths
        else _iter_notebooks()
    )

    dirty: list[tuple[Path, int]] = []
    skipped = 0
    for nb in notebooks:
        if not nb.exists():
            raise SystemExit(f"notebook not found: {nb}")
        if paired_py_has_fossil(nb):
            skipped += 1
            continue
        raw = nb.read_text(encoding="utf-8")
        new, n = strip_text(raw)
        if n:
            dirty.append((nb.relative_to(REPO_ROOT), n))
            if not args.check:
                nb.write_text(new, encoding="utf-8")

    note = f" ({skipped} skipped: paired .py carries the same markers)" if skipped else ""
    if not dirty:
        # 显示文字：检查通过：所有笔记本均无空单元格标签`{note}`
        print(f"clean: no empty cell tags in any notebook{note}")
        return 0

    verb = "would strip" if args.check else "stripped"
    total = sum(n for _, n in dirty)
    # 显示文字：`{verb}` `{len(dirty)}` 本笔记本中的 `{total}` 个空标签列表`{note}`：
    print(f"{verb} {total} empty tag list(s) across {len(dirty)} notebook(s){note}:")
    for rel, n in dirty:
        print(f"  {n:4d}  {rel}")
    return 1 if args.check else 0


if __name__ == "__main__":
    sys.exit(main())
