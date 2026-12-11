# 中文说明
# 从 Jupytext .py 源文件同步与之配对的 Jupyter 笔记本（.ipynb）。
#
# 仓库以 Jupytext 百分号格式存储笔记本，以 `.py` 文件
# 为准，`.ipynb` 则由它生成。如果审阅者打开
# 一个 `.ipynb`，发现其内容相对于 `.py` 已经过时，就可以运行此脚本，
# 根据各自配对的 `.py` 重新生成每个 `.ipynb`。
#
# 用法（在仓库根目录下运行）：
#     uv run python scripts/sync_notebooks.py            # 正向同步（.py → .ipynb）
#     uv run python scripts/sync_notebooks.py --check    # 仅报告差异
#     uv run python scripts/sync_notebooks.py --safe-only  # 仅同步只涉及文档的差异
#     uv run python scripts/sync_notebooks.py 19_risk_management   # 仅处理一个目录
#
# 脚本根据内容检测差异，直接比较 `.py` 和 `.ipynb` 的代码单元格，
# 不依赖文件系统记录的修改时间（执行 `git clone` / `git checkout` 后，
# 这些时间并不确定）。
"""Sync paired Jupyter notebooks (.ipynb) from their Jupytext .py sources.

The repository stores notebooks in Jupytext percent format: the `.py` file is
the source of truth, the `.ipynb` is a generated artifact. If a reviewer opens
an `.ipynb` and finds it out of date relative to the `.py`, they can run this
script to regenerate every `.ipynb` from its paired `.py`.

Usage (from the repo root):
    uv run python scripts/sync_notebooks.py            # forward sync (.py → .ipynb)
    uv run python scripts/sync_notebooks.py --check    # report drift only
    uv run python scripts/sync_notebooks.py --safe-only  # sync only doc-only drift
    uv run python scripts/sync_notebooks.py 19_risk_management   # one directory

Drift detection is content-based — `.py` and `.ipynb` code cells are compared
directly rather than relying on filesystem mtimes (which are non-deterministic
after `git clone` / `git checkout`).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
EXCLUDE_PARTS = {".venv", ".git", "__pycache__", "archive", "_archive", "node_modules"}


def _is_jupytext_paired_py(py: Path) -> bool:
    # 中文说明
    # 启发式判断：Jupytext 百分号格式的 `.py` 文件包含 Jupytext 头部块
    # （`# ---` ... `jupytext:` ... `# ---`），或至少包含一个 `# %%` 单元格标记。
    """Heuristic: a Jupytext percent `.py` has either a Jupytext header block
    (`# ---` ... `jupytext:` ... `# ---`) or at least one `# %%` cell marker.
    """
    try:
        with py.open("r", encoding="utf-8") as f:
            head = f.read(4096)
    except (OSError, UnicodeDecodeError):
        return False
    return "# %%" in head or "jupytext:" in head


def find_paired(root: Path) -> list[tuple[Path, Path]]:
    pairs: list[tuple[Path, Path]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in EXCLUDE_PARTS]
        for name in filenames:
            if not name.endswith(".py"):
                continue
            py = Path(dirpath) / name
            ipynb = py.with_suffix(".ipynb")
            if not ipynb.exists():
                continue
            if not _is_jupytext_paired_py(py):
                continue
            pairs.append((py, ipynb))
    return pairs


def ipynb_code_cells(ipynb: Path) -> list[str]:
    # 中文说明
    # 从 .ipynb 提取代码单元格的源码，跳过 Papermill 注入的单元格。
    #
    # 使用 `-p` 运行时，Papermill 会在开头插入一个 `injected-parameters` 单元格
    # （标签存储在单元格元数据中）。该单元格由运行过程生成，不属于作者编写的内容，
    # 因此在与 .py 比较之前先将其排除。
    """Code-cell sources from the .ipynb, skipping Papermill-injected cells.

    Papermill prepends an `injected-parameters` cell (tag stored in cell
    metadata) when run with `-p`. It's a runtime artifact, not authorial
    content, so we exclude it before comparing against the .py.
    """
    nb = json.loads(ipynb.read_text(encoding="utf-8"))
    cells: list[str] = []
    for c in nb.get("cells", []):
        if c.get("cell_type") != "code":
            continue
        tags = (c.get("metadata") or {}).get("tags") or []
        if "injected-parameters" in tags:
            continue
        cells.append("".join(c.get("source", [])))
    return cells


def py_code_cells(py: Path) -> list[str]:
    # 中文说明
    # 从 Jupytext 百分号格式的 .py 文件中提取代码单元格。
    #
    # 各单元格以 `# %%` 标记分隔。只要标记行中不含
    # `[markdown]` 或 `[raw]`，该单元格就算作代码单元格。
    """Extract code cells from a Jupytext percent .py file.

    Cells are delimited by `# %%` markers. A cell counts as "code" unless its
    marker line includes `[markdown]` or `[raw]`.
    """
    cells: list[str] = []
    current: list[str] = []
    in_code = False
    for raw in py.read_text(encoding="utf-8").splitlines():
        if raw.startswith("# %%"):
            if in_code and current:
                cells.append("\n".join(current).strip())
            current = []
            in_code = "[markdown]" not in raw and "[raw]" not in raw
            continue
        if in_code:
            current.append(raw)
    if in_code and current:
        cells.append("\n".join(current).strip())
    return [c for c in cells if c]


def ipynb_markdown_cells(ipynb: Path) -> list[str]:
    nb = json.loads(ipynb.read_text(encoding="utf-8"))
    return [
        "".join(c.get("source", []))
        for c in nb.get("cells", [])
        if c.get("cell_type") == "markdown"
    ]


def py_markdown_cells(py: Path) -> list[str]:
    # 中文说明
    # 从 Jupytext 百分号格式的 `.py` 文件中提取 Markdown 单元格正文，并去掉注释前缀。
    #
    # Jupytext 写入 Markdown 单元格时，先写 `# %% [markdown]` 标记，随后为每行
    # 加上 `# ` 前缀（正文中的空行只写一个 `#`）。去掉这个前缀后，
    # 就可以将文本与 `.ipynb` 自身的 Markdown 源文本进行比较。
    """Markdown-cell bodies from a Jupytext percent `.py`, with the comment prefix removed.

    Jupytext writes a markdown cell as a `# %% [markdown]` marker followed by lines each
    prefixed `# ` (a blank line in the prose is a bare `#`). Stripping that prefix is what
    makes the text comparable to the `.ipynb`'s own markdown source.
    """
    cells: list[str] = []
    current: list[str] = []
    in_markdown = False
    for raw in py.read_text(encoding="utf-8").splitlines():
        if raw.startswith("# %%"):
            if in_markdown and current:
                cells.append("\n".join(current))
            current = []
            in_markdown = "[markdown]" in raw
            continue
        if in_markdown:
            current.append(raw[2:] if raw.startswith("# ") else raw.lstrip("#"))
    if in_markdown and current:
        cells.append("\n".join(current))
    return cells


def _normalized(cells: list[str]) -> list[str]:
    # 中文说明
    # 仅移除单元格末尾的换行符，并跳过移除后为空的单元格。
    #
    # 这里不使用 `strip()`：行首缩进可以形成代码块，行末的两个空格可以在 Markdown 中产生
    # 硬换行。去掉其中任何一种空白，都会掩盖一处会影响读者所见内容的改动。
    # 带有 `# ` 前缀的 Jupytext 文本与 `.ipynb` 的源文本列表只在末尾的换行符上
    # 存在差异，因此这里只移除末尾的换行符。
    """Drop only the cell-terminating newline, and skip cells that are empty after that.

    Not `strip()`: leading indentation makes a code block, and two trailing spaces make a
    markdown hard break, so trimming either hides a change that alters what the reader
    sees. Jupytext's `# ` prefix and the `.ipynb`'s source list disagree about the final
    newline and about nothing else, so that is all this removes.
    """
    return [t for c in cells if (t := c.rstrip("\r\n"))]


def prose_drift(py: Path, ipynb: Path) -> bool:
    # 中文说明
    # 如果配对文件中的 Markdown 单元格不一致，则返回 True。
    #
    # `code_drift` 只比较代码单元格，因此过去无法检测到只涉及正文的改动：
    # 工具会打印 `Nothing to sync`，而 `.ipynb` 仍保留旧文本。下文的 `doc_only`
    # 类别正是为这种情况设置的，但此前没有任何文件对会被归入该类别，
    # 因为只要代码一致，`classify` 就会返回 `None`。
    """True if the pair's markdown cells disagree.

    `code_drift` compares code cells only, so a change confined to prose was invisible:
    the tool printed `Nothing to sync` and the `.ipynb` kept the old text. The `doc_only`
    category below was written for exactly this case and nothing could reach it, because
    `classify` returned `None` whenever the code matched.
    """
    return _normalized(py_markdown_cells(py)) != _normalized(ipynb_markdown_cells(ipynb))


def code_drift(py: Path, ipynb: Path) -> bool:
    # 中文说明
    # 如果 .py 中的代码单元格与 .ipynb 内嵌的代码单元格不一致，则返回 True。
    #
    # 比较时忽略两个文件中的空单元格。笔记本执行到中途停止时，papermill 会注入一个空的
    # "papermill-error-cell" 占位单元格，
    # 我们不希望将其标记为作者改动造成的差异。
    """True if the .py's code cells don't match the .ipynb's embedded code cells.

    Empty cells are ignored on both sides — papermill injects an empty
    "papermill-error-cell" placeholder when execution stops mid-notebook, and
    we don't want to flag that as authorial drift.
    """
    py_cells = [c.strip() for c in py_code_cells(py) if c.strip()]
    nb_cells = [c.strip() for c in ipynb_code_cells(ipynb) if c.strip()]
    return py_cells != nb_cells


def has_outputs(ipynb: Path) -> bool:
    nb = json.loads(ipynb.read_text(encoding="utf-8"))
    return any(c.get("cell_type") == "code" and c.get("outputs") for c in nb.get("cells", []))


@dataclass
class Drift:
    py: Path
    ipynb: Path
    direction: str  # "py_newer" | "ipynb_newer"
    code_diff: bool
    outputs: bool

    @property
    def category(self) -> str:
        if not self.code_diff:
            return "doc_only"
        if self.outputs:
            return "code_drift_with_outputs"
        return "code_drift_no_outputs"


def classify(py: Path, ipynb: Path) -> Drift | None:
    # 中文说明
    # 根据内容分类。
    #
    # 是否存在差异完全取决于单元格源内容的比较结果。文件修改时间并不可靠
    # （执行 `git checkout` 时，两个文件会在同一时间段内写入，先后顺序并不确定，
    # 而且即使作者没有改动内容，运行 papermill 也会更新 `.ipynb` 的修改时间）。
    # 代码一致时，无论两个文件的修改时间孰先孰后，都返回 None。
    # 代码不同时，修改时间可作为判断同步方向的线索。
    """Content-based classification.

    Drift is determined entirely by source-cell comparison; mtimes are not
    trusted (fresh `git checkout` writes both files at the same time in
    non-deterministic order, and papermill execution bumps `.ipynb` mtime
    without authorial change). When code matches, return None regardless of
    mtime ordering. When code differs, mtime becomes a hint for direction.
    """
    cd = code_drift(py, ipynb)
    if not cd and not prose_drift(py, ipynb):
        return None

    py_mt = py.stat().st_mtime
    nb_mt = ipynb.stat().st_mtime
    direction = "ipynb_newer" if nb_mt > py_mt else "py_newer"

    return Drift(
        py=py,
        ipynb=ipynb,
        direction=direction,
        code_diff=cd,
        outputs=has_outputs(ipynb),
    )


def sync_one(py: Path) -> tuple[bool, str]:
    # 单元格结构匹配时，--update 会保留单元格已有的输出。
    # 无法保留时，则重新生成整个笔记本。
    result = subprocess.run(
        ["uv", "run", "jupytext", "--update", "--to", "ipynb", str(py)],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return False, (result.stderr or result.stdout).strip()

    # Jupytext 有时会判定 .ipynb 已同步，因此不会改动该文件。
    # 将 .ipynb 的修改时间更新为与 .py 相同的时间，
    # 以便后续检查修改时间时能识别出两者已同步。
    ipynb = py.with_suffix(".ipynb")
    if ipynb.exists() and ipynb.stat().st_mtime < py.stat().st_mtime:
        py_mt = py.stat().st_mtime
        os.utime(ipynb, (py_mt, py_mt))
    return True, (result.stderr or result.stdout).strip()


def print_group(label: str, drifts: list[Drift]) -> None:
    if not drifts:
        return
    print(f"\n  {label} ({len(drifts)}):")
    for d in drifts:
        arrow = "←" if d.direction == "ipynb_newer" else "→"
        print(f"    {d.py.relative_to(REPO_ROOT)}  [.py {arrow} .ipynb]")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path",
        nargs="?",
        default=str(REPO_ROOT),
        help="Directory (or single .py / .ipynb file) to scan. Default: repo root.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Report drift but do not regenerate.",
    )
    parser.add_argument(
        "--safe-only",
        action="store_true",
        help="Sync only doc-only drift (preserves outputs); skip code-drift entries.",
    )
    args = parser.parse_args()

    target = Path(args.path).resolve()
    if not target.exists():
        print(f"error: {target} does not exist", file=sys.stderr)
        return 2

    if target.is_file():
        py = target.with_suffix(".py")
        ipynb = target.with_suffix(".ipynb")
        if not (py.exists() and ipynb.exists()):
            print(f"error: {target} has no paired .py/.ipynb sibling.", file=sys.stderr)
            return 2
        if not _is_jupytext_paired_py(py):
            print(
                f"error: {py} is not a Jupytext-paired percent script.",
                file=sys.stderr,
            )
            return 2
        pairs = [(py, ipynb)]
    else:
        pairs = find_paired(target)

    if not pairs:
        # 显示文字：在 `{target}` 下未找到配对的 .py/.ipynb 文件。
        print(f"No paired .py/.ipynb pairs found under {target}.")
        return 0

    drifts = [d for d in (classify(py, ipynb) for py, ipynb in pairs) if d is not None]
    py_newer = [d for d in drifts if d.direction == "py_newer"]
    ipynb_newer_drift = [d for d in drifts if d.direction == "ipynb_newer"]
    # 显示文字：共找到 `{len(pairs)}` 对笔记本文件，其中 `{len(drifts)}` 对存在差异（`{len(py_newer)}` 对的 .py 较新，`{len(ipynb_newer_drift)}` 对的 .ipynb 较新）。
    print(
        f"Found {len(pairs)} paired notebook(s); {len(drifts)} with drift "
        f"({len(py_newer)} .py-newer, {len(ipynb_newer_drift)} .ipynb-newer)."
    )

    code_drift_with_outputs = [d for d in py_newer if d.category == "code_drift_with_outputs"]
    code_drift_no_outputs = [d for d in py_newer if d.category == "code_drift_no_outputs"]
    doc_only = [d for d in py_newer if d.category == "doc_only"]

    if args.check:
        print_group("CODE-DRIFT, outputs likely stale (rerun needed)", code_drift_with_outputs)
        print_group("CODE-DRIFT, no outputs (safe to sync forward)", code_drift_no_outputs)
        print_group("DOC-ONLY (safe to sync forward)", doc_only)
        print_group(
            "REVERSE drift (.ipynb newer than .py — manual review!)",
            ipynb_newer_drift,
        )
        return 1 if drifts else 0

    # 同步模式。默认对所有 py_newer 条目执行正向同步（.py → .ipynb）。
    # 如果 .ipynb 比 .py 新，则拒绝覆盖，以免丢失所做的修改。
    if ipynb_newer_drift:
        # 显示文字：警告：以下文件对中的 .ipynb 比 .py 新：
        print("\nWARNING: .ipynb is newer than .py for the following files:")
        for d in ipynb_newer_drift:
            print(f"  {d.py.relative_to(REPO_ROOT)}")
        print(
            "Sync forward would overwrite these. Resolve manually "
            "(`jupytext --to py <file>.ipynb` to pull notebook edits into .py "
            "after reviewing the diff).",
        )

    if args.safe_only:
        # 只同步不会使已提交的输出失效的正向差异，
        # 包括仅文档有改动（输出仍与代码一致），以及代码有差异但没有输出
        # （没有会失效的输出）。跳过代码有差异且带有输出的条目，以及存在反向差异的条目。
        targets = [d for d in py_newer if d.category in ("doc_only", "code_drift_no_outputs")]
        skipped = len(py_newer) - len(targets)
        if skipped:
            # 显示文字：--safe-only：跳过 `{skipped}` 个代码有差异且带有输出的文件。
            print(f"--safe-only: skipping {skipped} code-drift-with-outputs file(s).")
    else:
        targets = py_newer

    if not targets:
        # 显示文字：无需同步。
        print("Nothing to sync.")
        return 0 if not ipynb_newer_drift else 1

    failures = 0
    for d in targets:
        ok, msg = sync_one(d.py)
        status = "OK   " if ok else "FAIL "
        print(f"  {status} {d.py.relative_to(REPO_ROOT)}")
        if not ok:
            failures += 1
            print(f"        {msg}")

    if failures:
        print(f"\n{failures} file(s) failed to sync.", file=sys.stderr)
        return 1
    # 显示文字：已同步 `{len(targets)}` 个笔记本。
    print(f"\nSynced {len(targets)} notebook(s).")
    return 1 if ipynb_newer_drift else 0


if __name__ == "__main__":
    sys.exit(main())
