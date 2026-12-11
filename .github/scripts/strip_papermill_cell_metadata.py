# 中文说明
# 从已提交的笔记本中移除各单元格的 ``papermill`` 执行元数据。
#
# Papermill 会为每个已执行的单元格记录运行时间等信息::
#
#     "papermill": {"duration": 0.0077, "end_time": "...", "exception": false,
#                   "start_time": "...", "status": "completed"}
#
# 仓库里的 jupytext 配置不统一。没有设置 ``cell_metadata_filter`` 的 173 本笔记本在配对格式之间往返转换时，会把这个区块写入配对的 ``.py``。已提交的 ``.py`` 不含它，因而配对内容不一致。JupyterLab 的 jupytext 内容管理器随即拒绝打开笔记本，读者会看到 ``File Load Error`` 对话框（公开问题 #372 的原因 B）。
#
# 与 ``strip_empty_cell_tags.py`` 处理的空 ``tags: []`` 字段一样，这是遗留的元数据，不过这里涉及另一个键，它被跟踪的原因也不同。过去一次执行的耗时对读者没有帮助，可以无损移除。
#
# **笔记本级别**的 ``metadata.papermill`` 会保留，仅移除单元格级别的区块。``notebook_provenance.py`` 已经改为由执行器声明参数，不再根据遗留字段 ``metadata.papermill.parameters`` 判断是生产运行还是 TEST 运行。不过该工具在写入执行记录时仍会重写这个键，如果这里也改写它，就会有两个工具争相修改同一个值。
#
# ``strip_empty_cell_tags.py`` 直接编辑原始文本，而本工具重新序列化 JSON，因为用正则表达式匹配嵌套对象容易出错。只有在无改动的往返序列化能逐字节还原文件时，这种做法才安全；本仓库中并非每本笔记本都满足这一条件。脚本先逐文件检查，如果重新序列化会引入无关的差异，就跳过该文件并发出提示。
#
# 仅处理配对内容**确实不一致**的笔记本。这里的大多数笔记本虽然带有该遗留字段，但它们的 ``cell_metadata_filter`` 已在往返转换时排除了它，所以能够正常打开。改写其中 300 多本会造成大量改动，却不能改善阅读体验。要求是配对内容一致，遗留字段本身是否存在并不影响检查。
#
# 重复运行结果相同。由 ``tests/test_notebook_output_hygiene.py`` 提供测试保障。
#
# 用法：
#     uv run python .github/scripts/strip_papermill_cell_metadata.py            # 就地改写
#     uv run python .github/scripts/strip_papermill_cell_metadata.py a.ipynb    # 处理指定笔记本
#     uv run python .github/scripts/strip_papermill_cell_metadata.py --check    # 仅报告，有待清理的文件时以状态码 1 退出
"""Strip per-cell ``papermill`` execution metadata from committed notebooks.

Papermill records timing on every cell it executes::

    "papermill": {"duration": 0.0077, "end_time": "...", "exception": false,
                  "start_time": "...", "status": "completed"}

Notebooks whose jupytext config does not set a ``cell_metadata_filter`` (173 of
them here — the repo is inconsistent) round-trip that block into the paired
``.py``. The committed ``.py`` does not carry it, so the pair disagrees and
JupyterLab's jupytext contents manager refuses to open the notebook: the reader
gets a ``File Load Error`` dialog instead (public issue #372, cause B).

This is the same class as the empty ``tags: []`` fossil handled by
``strip_empty_cell_tags.py``, but a different key and a different reason for
being tracked. Timing of a past run carries no information for a reader, so
removing it is lossless.

**Notebook-level** ``metadata.papermill`` is NOT touched; only per-cell blocks are
removed. ``notebook_provenance.py`` no longer decides production-vs-TEST from
``metadata.papermill.parameters`` — that key is a fossil, and the executor now
declares the parameters instead — but it does rewrite the key when it stamps, and
rewriting it here as well would mean two tools racing over one value.

Unlike ``strip_empty_cell_tags.py`` this reserializes the JSON rather than
editing raw text, because the block is nested and regex-matching nested objects
is fragile. That is safe only where a no-op round-trip is byte-identical (not
true for every notebook in this repo), so each file is checked first and skipped
with a warning if reserializing would introduce unrelated diff noise.

Only notebooks whose pair **actually disagrees** are touched. Most notebooks here
carry this fossil harmlessly: their ``cell_metadata_filter`` already excludes it
from the round-trip, so they open fine, and rewriting 300+ of them would be a
large diff with no reader benefit. The invariant is that the pair agrees, not
that the fossil is gone.

Idempotent. Guarded by ``tests/test_notebook_output_hygiene.py``.

Usage:
    uv run python .github/scripts/strip_papermill_cell_metadata.py            # rewrite in place
    uv run python .github/scripts/strip_papermill_cell_metadata.py a.ipynb    # selected notebooks
    uv run python .github/scripts/strip_papermill_cell_metadata.py --check    # report only, exit 1 if dirty
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from check_notebook_pair_sync import _tracked_notebooks, pair_diff
from sanitize_notebook_paths import REPO_ROOT


def _dump(nb: dict) -> str:
    return json.dumps(nb, indent=1, ensure_ascii=False) + "\n"


def roundtrip_is_lossless(raw: str) -> bool:
    # 中文说明
    # 若重新序列化这本笔记本只会改变要移除的内容，则返回 True。
    """True if reserializing this notebook changes nothing but what we remove."""
    return _dump(json.loads(raw)) == raw


def strip_cell_papermill(raw: str) -> tuple[str, int]:
    # 中文说明
    # 移除单元格级别的 papermill 区块，返回（new_text, cells_changed）。
    """Remove per-cell papermill blocks. Returns (new_text, cells_changed)."""
    nb = json.loads(raw)
    n = 0
    for cell in nb.get("cells", []):
        if "papermill" in cell.get("metadata", {}):
            del cell["metadata"]["papermill"]
            n += 1
    return (_dump(nb) if n else raw), n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="report only; exit 1 if any found")
    ap.add_argument("paths", nargs="*", type=Path, help="notebooks to inspect (default: all)")
    args = ap.parse_args()

    notebooks = (
        [path.resolve().with_suffix(".ipynb") for path in args.paths]
        if args.paths
        else _tracked_notebooks()
    )

    dirty: list[tuple[Path, int]] = []
    unsafe: list[Path] = []
    for nb_path in notebooks:
        if not nb_path.exists():
            raise SystemExit(f"notebook not found: {nb_path}")
        if not pair_diff(nb_path):
            continue  # 配对文件已一致，遗留字段在这里没有影响
        raw = nb_path.read_text(encoding="utf-8")
        new, n = strip_cell_papermill(raw)
        if not n:
            continue
        if not roundtrip_is_lossless(raw):
            unsafe.append(nb_path.relative_to(REPO_ROOT))
            continue
        dirty.append((nb_path.relative_to(REPO_ROOT), n))
        if not args.check:
            nb_path.write_text(new, encoding="utf-8")

    for rel in unsafe:
        # 显示文字：已跳过（重新序列化会引入无关差异）：`{rel}`
        print(f"SKIPPED (reserializing would add unrelated diff noise): {rel}")

    if not dirty:
        # 显示文字：检查通过：所有笔记本均无单元格级别的 papermill 元数据
        print("clean: no per-cell papermill metadata in any notebook")
        return 1 if unsafe else 0

    verb = "would strip" if args.check else "stripped"
    total = sum(n for _, n in dirty)
    # 显示文字：`{verb}` `{len(dirty)}` 本笔记本中共 `{total}` 个单元格的 papermill 元数据：
    print(f"{verb} per-cell papermill from {total} cell(s) across {len(dirty)} notebook(s):")
    for rel, n in dirty:
        print(f"  {n:4d}  {rel}")
    return 1 if (args.check or unsafe) else 0


if __name__ == "__main__":
    sys.exit(main())
