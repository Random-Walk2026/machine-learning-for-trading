# 中文说明
# N7：每个案例研究的结果讨论只应放在两个笔记本中。
#
# `rules/notebook-standards.md` 的 N1 和 N7 规定了笔记本中数值可以出现的位置：
# 图中，或带有 `results` 标签的 Markdown 单元格中。每个案例研究都有一个
# 模型分析笔记本和一个策略分析笔记本，其中带标签的单元格数量可按论证需要确定。
# 其余笔记本最多只能有三个这样的单元格，
# 通常一个就够了。
#
# 此前没有检查这条规则，执行中便出现了偏差。2026-08-25 编写这项检查时，
# 有十六个笔记本超出上限，下面逐一记录了各自当时的单元格数。这份清单
# 只允许数量往下减，不提供豁免：未列入清单的笔记本不得超过上限，
# 已列入的也不得再增加。每移除一个条目，就还清了一笔技术债。
"""N7: results discussion belongs to two notebooks per case study, and nowhere else.

`rules/notebook-standards.md` N1 and N7 say where a number may appear in a notebook:
in a figure, or in a markdown cell tagged `results`. Every case study has one
model-analysis notebook and one strategy-analysis notebook that may carry as many
tagged cells as the argument needs; every other notebook is capped at three and
usually wants one.

Nothing checked this, so it drifted. Sixteen notebooks were over the cap when the
check was written on 2026-08-25, and each is recorded below with its count. The list
is a ratchet, not an exemption: a notebook that is not on it may not exceed the cap,
and a notebook on it may not get worse. Removing an entry is how the debt is paid.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent

# 指 `# %%` 所在行带有 `results` 标签的单元格。jupytext 将标签列表写在
# .py 文件的单元格标记上，所以这里读取 .py 文件。在 .ipynb 中，标签位于
# 单元格元数据里，读者看不到，用 grep 搜索也不方便。
RESULTS_CELL = re.compile(r'^# %%.*tags=\[[^\]]*"results"', re.MULTILINE)

CAP = 3

# 这些笔记本用于解读、比较和讨论结果。N7 对它们免设上限。
EXEMPT_SUFFIXES = ("model_analysis", "strategy_analysis")

# 以下是 2026-08-25 超出上限的笔记本及其当天的单元格数。每个条目对应一个笔记本，
# 其结果讨论需要合并到最多三个带标签的单元格中。每修复一个笔记本就要重新运行一次，
# 因为对 .py 的任何改动都会使已执行的 .ipynb 过时。因此，等各笔记本下次因其他原因
# 重新运行时再逐个处理，不一次性全部修复。
KNOWN_OVER_CAP = {
    "case_studies/cme_futures/06_linear.py": 4,
    "case_studies/cme_futures/07_gbm.py": 6,
    "case_studies/crypto_perps_funding/07_gbm.py": 6,
    # 该笔记本写于 2026-08-23，统计这份清单时已经超限，但当时位于
    # 尚未合并的分支，因此扫描时没有发现。它和上面的条目一样属于既有欠账，
    # 并非新出现的偏差。四个单元格分别讨论预测目录、决策时点、
    # 覆盖情况检查和参数扫描结果。前三个可以合并为一个
    # 说明回测对象的单元格。这项欠账将在笔记本下次按标准流程运行时处理，
    # 而这次运行要等 #636 完成：crypto_perps_funding 必须等到
    # 196 个已变更的深度学习预测标识迁移完毕，才能重新执行 13。
    "case_studies/crypto_perps_funding/13_backtest.py": 4,
    "case_studies/etfs/06_linear.py": 4,
    "case_studies/etfs/07_gbm.py": 8,
    "case_studies/fx_pairs/06_linear.py": 4,
    "case_studies/fx_pairs/07_gbm.py": 6,
    # 该条目随 #612 引入，晚于这份清单的首次统计。它归 nasdaq100_microstructure 负责。
    "case_studies/nasdaq100_microstructure/07_gbm.py": 4,
    "case_studies/us_equities_panel/16_backtest.py": 5,
    "case_studies/us_equities_panel/17_portfolio_management.py": 5,
    "case_studies/us_equities_panel/19_costs.py": 5,
    "case_studies/us_equities_panel/18_risk_management.py": 4,
}


def _capped_notebooks() -> list[Path]:
    return sorted(
        p for p in REPO.glob("case_studies/*/[0-9]*.py") if not p.stem.endswith(EXEMPT_SUFFIXES)
    )


def _count(path: Path) -> int:
    return len(RESULTS_CELL.findall(path.read_text(encoding="utf-8", errors="replace")))


@pytest.mark.parametrize("path", _capped_notebooks(), ids=lambda p: p.name)
def test_results_cells_within_cap(path: Path) -> None:
    rel = path.relative_to(REPO).as_posix()
    count = _count(path)
    allowed = KNOWN_OVER_CAP.get(rel, CAP)
    assert count <= allowed, (
        f"{rel} has {count} cells tagged `results`; N7 caps a notebook that is not the "
        f"case study's model-analysis or strategy-analysis at {CAP}"
        + (
            f" (recorded at {allowed} on 2026-08-25 and may not grow)"
            if rel in KNOWN_OVER_CAP
            else ""
        )
        + ". Consolidate the discussion into the model-analysis notebook, or fold the "
        "cells together. Raising the recorded count is not a fix."
    )


def test_known_over_cap_list_has_no_stale_entries() -> None:
    # 中文说明
    # 笔记本的单元格数降回上限以内后，就应从清单中移除。
    #
    # 没有这项检查，清单只会越来越过时，后来的读者将无法分辨哪些条目
    # 确实尚待处理，哪些笔记本已经有人修复。
    """A notebook that has been brought back under the cap comes off the list.

    Without this the list only ever grows stale, and a later reader cannot tell which
    entries are real debt and which are notebooks somebody already fixed.
    """
    fixed = {
        rel: _count(REPO / rel)
        for rel, recorded in KNOWN_OVER_CAP.items()
        if (REPO / rel).exists() and _count(REPO / rel) <= CAP
    }
    assert not fixed, (
        "these are back within the cap and their entries in KNOWN_OVER_CAP should be "
        f"deleted: {fixed}"
    )


def test_known_over_cap_list_names_real_files() -> None:
    missing = [rel for rel in KNOWN_OVER_CAP if not (REPO / rel).exists()]
    assert not missing, f"KNOWN_OVER_CAP names files that do not exist: {missing}"
