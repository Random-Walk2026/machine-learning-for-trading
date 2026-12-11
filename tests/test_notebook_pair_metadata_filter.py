# 中文说明
# 配对的笔记本必须过滤掉 papermill 的单元格元数据，避免将其写入对应的 ``.py`` 文件。
#
# Papermill 会为它执行的每个单元格加上 ``metadata.papermill`` 标记。如果
# jupytext 文件头中没有 ``cell_metadata_filter: tags,-all``，下次运行 ``jupytext --sync`` 时，
# 这个标记就会在往返同步时写回 ``.py``，导致配对文件与已提交的版本不一致。
# JupyterLab 的内容管理器随后会拒绝打开笔记本，报出
# ``File Load Error``（公开问题 #372）。
#
# 只有重新执行笔记本时，这个缺陷才会显现：如果已提交的 ``.py`` 文件
# 内嵌了这些标记，它就与配对的 ``.ipynb`` 一致，笔记本也能正常打开。阶段
# 01-05 中有五个笔记本一直处于这种状态。如果把全部 44 个笔记本都重新执行一遍，每个笔记本的变更
# 都会让工作树无法通过 ``notebook-sync`` 提交前检查。
#
# 此前没有任何检查核对文件头，因此手动编辑笔记本时可能删掉这项设置，
# 用早于这项约定的模板添加笔记本时也可能漏掉它。
#
# 这项检查覆盖案例研究中的所有配对笔记本。在修复阶段 06+ 的笔记本时，发现有 113 个
# 笔记本缺少 ``cell_metadata_filter``，还有五个源文件内嵌了标记。
# 如果测试范围仍限于阶段 01-05，下游笔记本在生产环境中执行之前，
# 仍可能再次出现同样的故障。
"""A paired notebook must filter papermill's cell metadata out of its ``.py``.

Papermill stamps ``metadata.papermill`` on every cell it executes. Without
``cell_metadata_filter: tags,-all`` in the jupytext header that stamp round-trips
into the ``.py`` on the next ``jupytext --sync``, so the pair disagrees with what
is committed and JupyterLab's contents manager refuses to open the notebook with a
``File Load Error`` (public #372).

The defect is invisible until something re-executes: a committed pair whose ``.py``
carries the markers inline agrees with its ``.ipynb`` and opens fine. Five stage
01-05 notebooks sat in that state, and a sweep that re-executes all 44 would have
turned every one of them into a tree the ``notebook-sync`` pre-commit gate refuses.

Nothing checked the header, which is why it could be dropped by editing a notebook
by hand or by adding one from a template that predates the convention.

The guard covers every paired case-study notebook. The stage 06+ repair found 113
notebooks without ``cell_metadata_filter`` and five sources with inline markers.
Leaving the test scoped to stages 01-05 would let the same failure recur on the
downstream notebooks before their production execution.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
REQUIRED_FILTER = "tags,-all"


def _paired_notebooks() -> list[Path]:
    # 中文说明
    # ``case_studies`` 下所有具有配对 ``.py`` 源文件的 ``.ipynb`` 文件。
    """Every ``.ipynb`` under ``case_studies`` with a paired ``.py`` source."""
    return sorted(
        nb
        for nb in (REPO_ROOT / "case_studies").glob("*/*.ipynb")
        if nb.with_suffix(".py").exists()
    )


@pytest.mark.parametrize("notebook", _paired_notebooks(), ids=lambda p: p.stem)
def test_the_jupytext_header_filters_cell_metadata(notebook: Path) -> None:
    metadata = json.loads(notebook.read_text())["metadata"]
    jupytext = metadata.get("jupytext", {})
    assert jupytext.get("cell_metadata_filter") == REQUIRED_FILTER, (
        f"{notebook.relative_to(REPO_ROOT)} has no cell_metadata_filter, so the next "
        f"production run writes papermill's cell metadata back into its .py and the "
        f"pair stops opening in JupyterLab"
    )


@pytest.mark.parametrize("notebook", _paired_notebooks(), ids=lambda p: p.stem)
def test_the_paired_py_carries_no_papermill_marker(notebook: Path) -> None:
    # 中文说明
    # 从配对的另一份文件检查过滤器要防止的状态。
    #
    # 如果 ``.py`` 的单元格标记中带有 ``papermill={...}``，说明这对文件已经
    # 往返同步过一次。笔记本现在能打开，下次运行却会失去同步。陷阱就在这里：
    # 如果有人后来补回了文件头，却没有清除先前运行留下的元数据，
    # 上面的文件头检查仍会通过。
    """The state the filter prevents, read from the other side of the pair.

    A ``.py`` carrying ``papermill={...}`` on its cell markers is a pair that already
    round-tripped once. It opens today and desyncs on the next run, which is the
    trap: the header check above would pass on a file someone has since re-added the
    header to without stripping what the earlier runs left behind.
    """
    source = notebook.with_suffix(".py").read_text()
    assert "papermill={" not in source, (
        f"{notebook.with_suffix('.py').relative_to(REPO_ROOT)} carries inline papermill "
        f"cell metadata from an earlier run; strip it and re-execute"
    )
