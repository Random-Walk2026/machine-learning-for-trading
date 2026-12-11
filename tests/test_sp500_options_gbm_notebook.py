# 中文说明
# 对标普 500 期权 GBM 笔记本进行笔记本层面的检查。
#
# 同目录下的 `tests/test_sp500_options_linear_fold_alignment.py` 解释了为何要用共享研究实现
# 测试笔记本自身的行为，而不使用从源码中解析出的私有副本。
# 在无法纳入共享测试的检查中，本文件负责 `07_gbm` 的部分：
# 笔记本必须遵守笔记本规范 T6 条款规定的单元格行数限制，
# 说明文字也不得断言重新运行笔记本就可能推翻的结果。
#
# 下列过时结论并非假设的例子。每一条都曾发表在笔记本的结论中，
# 而首次使用重建后的注册表运行笔记本时，
# 结论正上方的图就与这些说法一一相悖。
"""Notebook-level checks on the S&P 500 options GBM notebook.

The sibling `tests/test_sp500_options_linear_fold_alignment.py` explains why the notebook's own
behaviours are tested against the shared research implementation rather than against private
copies parsed out of the source. This file is the `07_gbm` half of what has no shared home: the
notebook must stay inside the cell-length limit clause T6 of the notebook standard sets, and its
prose must not assert a result that re-executing it can falsify.

The stale claims listed below are not hypothetical. Every one of them was published in the
notebook's conclusion and contradicted by the figure directly above it the first time the
notebook was executed against the rebuilt registry.
"""

from __future__ import annotations

from pathlib import Path

NOTEBOOK = Path("case_studies/sp500_options/07_gbm.py")

# T6：“目标为 15-30 行，硬性上限为 40 行。”超过上限的单元格应在步骤的自然分界处拆分。
MAX_CELL_LINES = 40

# 这些说法所断言的结果都与实际运行生成的图不符。采用 Huber 损失的配置与采用绝对误差的配置在图中交错分布，两组完全没有分开，而且有两种 Huber 配置的最终值低于零。在训练过程的前五分之一达到峰值的配置有十种，而非十二种。
STALE_CLAIMS = (
    "in the predicted order, and almost without overlap",
    "Every Huber configuration\n# ends on the right side of it",
    "Absolute error sits between them",
    "Twelve of the fifteen",
    "bar stands above the line at the left of the ranking",
    "the amber absolute-error lines cross back and forth near it",
)


def _code_cells() -> list[tuple[int, int]]:
    # 中文说明
    # 配套脚本中每个代码单元格的（起始行号，从 1 开始计数，正文行数）。
    """(1-based start line, body line count) for every code cell in the paired script."""
    lines = NOTEBOOK.read_text().splitlines()
    markers = [index for index, line in enumerate(lines) if line.startswith("# %%")]
    markers.append(len(lines))
    return [
        (start + 1, end - start - 1)
        for start, end in zip(markers, markers[1:], strict=False)
        if "[markdown]" not in lines[start]
    ]


def test_no_code_cell_exceeds_the_standards_hard_maximum() -> None:
    oversized = [(line, count) for line, count in _code_cells() if count > MAX_CELL_LINES]
    assert oversized == [], (
        f"cells over {MAX_CELL_LINES} lines at (line, length): {oversized}. "
        "Split at a load/transform/compute/visualize seam with a markdown transition."
    )


def test_prose_states_method_rather_than_a_result_a_rerun_would_falsify() -> None:
    source = NOTEBOOK.read_text()
    present = [claim for claim in STALE_CLAIMS if claim in source]
    assert present == [], f"prose asserts an outcome that a re-run can falsify: {present}"
