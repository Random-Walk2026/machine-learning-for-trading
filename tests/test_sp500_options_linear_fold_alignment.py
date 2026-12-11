# 中文说明
# 对标普 500 期权线性模型笔记本进行笔记本层面的检查。
#
# 本文件过去通过解析笔记本源码加载十七个私有辅助函数，并逐一测试，
# 涵盖交叉验证折的对齐、留出集封存、预测键约定、IC 不确定性、
# 缓存验证和工作区隔离。这些辅助函数都是单个笔记本内的副本。
# `06_linear` 现在调用共享研究 API，副本已移除，
# 相应行为由以下测试直接针对实际运行的实现进行验证：
#
#     工作区隔离、符号链接和重新生成规则                 tests/test_research_workspace.py
#     各折的区间划分、顺序、禁隔期和留出集封存           tests/test_cv_splits.py
#     时序折验证和预留的预热期                           tests/test_cv_splits.py
#     各折的准备和流式处理                               tests/test_folds.py
#     缓存结果和检查点组装                               tests/test_cv_cached_results.py
#     训练与预测的标识                                   tests/test_fold_resolution.py
#     IC、AUC 及其不确定性                               tests/test_registry_metrics.py
#
# 即使共享实现出了问题，只测试笔记本中的规则私有副本也无法检出故障，
# 因此这里不再重复那些测试。
#
# 剩下的是笔记本本身特有、无法纳入共享测试的检查：
# 它必须遵守笔记本规范 T6 条款规定的单元格行数限制，
# 说明文字也不得断言重新运行笔记本就可能推翻的结果。
"""Notebook-level checks on the S&P 500 options linear notebook.

This file used to load seventeen private helper functions out of the notebook by parsing its
source, and exercise each one: fold alignment, holdout sealing, prediction-key contracts, IC
uncertainty, cache validation and workspace isolation. Those helpers were copies living inside
one notebook. `06_linear` now goes through the shared research API, the copies are gone, and the
behaviours are tested against the implementation that actually runs:

    workspace isolation, symlink and regeneration rules  tests/test_research_workspace.py
    fold geometry, ordering, embargo, holdout sealing    tests/test_cv_splits.py
    temporal fold validation and warmup allowance        tests/test_cv_splits.py
    fold preparation and streaming                       tests/test_folds.py
    cached results and checkpoint assembly               tests/test_cv_cached_results.py
    training and prediction identity                     tests/test_fold_resolution.py
    IC, AUC and their uncertainty                        tests/test_registry_metrics.py

Testing a notebook's private copy of a rule cannot fail when the shared implementation breaks,
which is the reason those tests are not reproduced here.

What remains is the part that is about this notebook as an artifact and has no shared home: it
must stay inside the cell-length limit clause T6 of the notebook standard sets, and it must not
carry result claims in its prose that a re-run can falsify.
"""

from __future__ import annotations

from pathlib import Path

NOTEBOOK = Path("case_studies/sp500_options/06_linear.py")

# T6：“目标为 15-30 行，硬性上限为 40 行。”超过上限的单元格应在步骤的自然分界处拆分。
MAX_CELL_LINES = 40

# 这些说明文字直接断言结果，而没有描述方法。本案例研究中的每个数值都会随重新运行而变化，
# 因此，只要重新执行笔记本，写明具体数值的句子就会出错。
STALE_CLAIMS = (
    "linear signal here is faint",
    "best config barely clears zero",
    "declines monotonically",
    "aggressive L1 selection is worst",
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
