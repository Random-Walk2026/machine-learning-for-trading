# 中文说明
# 为笔记本补上缺失的 Papermill 参数单元格。
#
# 跳过已有 `# %% tags=["parameters"]` 单元格的笔记本。
# 对于缺少参数单元格的笔记本，在第一个代码单元格之后插入一个空参数单元格
# （如果能识别出导入语句，则插在导入语句之后）。
#
# 用法：
#     uv run python tests/add_missing_parameters_cells.py [--dry-run]
"""Add missing Papermill parameters cells to notebooks.

Notebooks that already have a `# %% tags=["parameters"]` cell are skipped.
For notebooks without one, this inserts an empty parameters cell after the
first code cell (or after imports if detectable).

Usage:
    uv run python tests/add_missing_parameters_cells.py [--dry-run]
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
DRY_RUN = "--dry-run" in sys.argv

# 参数单元格模板
PARAMS_CELL = """
# %% tags=["parameters"]
# Production defaults — Papermill injects overrides for CI
"""


def find_notebooks() -> list[Path]:
    # 中文说明
    # 查找所有缺少参数单元格的 Jupytext 笔记本。
    """Find all Jupytext notebooks missing a parameters cell."""
    notebooks = []
    for d in sorted(REPO_ROOT.glob("[0-9]*_*")):
        notebooks.extend(sorted(d.glob("**/*.py")))
    for d in sorted((REPO_ROOT / "case_studies").glob("*")):
        if d.is_dir() and d.name not in ("utils", "__pycache__"):
            notebooks.extend(sorted(d.glob("**/*.py")))

    missing = []
    for nb in notebooks:
        content = nb.read_text()
        if "# %%" not in content:
            continue
        if 'tags=["parameters"]' in content or "tags=['parameters']" in content:
            continue
        missing.append(nb)
    return missing


def add_parameters_cell(nb_path: Path) -> bool:
    # 中文说明
    # 在第一个代码单元格之后插入参数单元格。
    #
    # 做法：找到第一个 `# %%` 代码单元格（跳过 Markdown 单元格和文件头），
    # 在其后插入参数单元格。如果第一个代码单元格含有导入语句，
    # 则将参数单元格放在导入语句块之后。
    """Insert a parameters cell after the first code cell.

    Strategy: find the first `# %%` code cell (not markdown, not the header)
    and insert the parameters cell after it. If the first code cell has imports,
    the parameters cell goes after the import block.
    """
    content = nb_path.read_text()
    lines = content.split("\n")

    # 确定插入位置：第一个代码单元格之后
    # 跳过文件头（---/jupyter 元数据）和 Markdown 单元格
    in_header = False
    found_first_code = False
    insert_after = None

    for i, line in enumerate(lines):
        stripped = line.strip()

        # 跟踪当前位置是否在 Jupytext 文件头内
        if i == 0 and stripped == "# ---":
            in_header = True
            continue
        if in_header:
            if stripped == "# ---":
                in_header = False
            continue

        # 已找到代码单元格
        if stripped == "# %%" and not found_first_code:
            found_first_code = True
            # 向后查找此单元格的结束位置（下一个 # %% 或文件末尾）
            for j in range(i + 1, len(lines)):
                if lines[j].strip().startswith("# %%"):
                    insert_after = j
                    break
            else:
                insert_after = len(lines)
            break

    if insert_after is None:
        return False

    # 插入参数单元格
    new_lines = (
        lines[:insert_after] + PARAMS_CELL.rstrip().split("\n") + [""] + lines[insert_after:]
    )
    new_content = "\n".join(new_lines)

    if not DRY_RUN:
        nb_path.write_text(new_content)
    return True


def main():
    missing = find_notebooks()
    # 显示文字：找到 `{len(missing)}` 个缺少参数单元格的笔记本
    print(f"Found {len(missing)} notebooks missing parameters cell")
    if DRY_RUN:
        # 显示文字：（试运行——不做更改）
        print("(dry run — no changes)")

    modified = 0
    for nb in missing:
        rel = nb.relative_to(REPO_ROOT)
        ok = add_parameters_cell(nb)
        status = "ADDED" if ok else "SKIPPED"
        if ok:
            modified += 1
        print(f"  {status}: {rel}")

    print(f"\nModified: {modified}/{len(missing)}")


if __name__ == "__main__":
    main()
