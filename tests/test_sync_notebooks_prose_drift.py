# 中文说明
# `sync_notebooks.py` 必须能够发现只涉及正文的修改，也要能够发现代码改动。
#
# 旧工具只比较代码单元格。如果在 `.py` 文件中编辑了 Markdown 单元格，`.ipynb` 会留着旧文本，工具却打印 `Nothing to sync`，最终提交的一对文件正文不一致。在 `nasdaq100_microstructure` 实测，给 `16_costs` 和 `17_risk_management` 重新编号改变了三个 `.py` 文件中的正文，工具却只报告两个文件。
#
# 当初正是为这种情况设置了 `doc_only` 类别，但代码相同时 `classify` 总会返回 `None`，所以这个类别永远不会出现。
"""`sync_notebooks.py` must see a change confined to prose, not only to code.

The tool compared code cells alone, so editing a markdown cell in the `.py` left the
`.ipynb` holding the old text while the tool printed `Nothing to sync` and the pair was
committed divergent. Measured on `nasdaq100_microstructure`: renumbering `16_costs` and
`17_risk_management` changed prose in three `.py` files and the tool reported two.

The `doc_only` category was written for this case and was unreachable, because `classify`
returned `None` whenever the code matched.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

spec = importlib.util.spec_from_file_location(
    "_sync_notebooks_under_test", REPO_ROOT / "scripts" / "sync_notebooks.py"
)
sn = importlib.util.module_from_spec(spec)
# `Drift` 是数据类，`dataclasses` 通过 `sys.modules[cls.__module__]` 解析它的类型注解。按文件路径加载模块时，必须先登记模块再执行它，该查找才能成功。
sys.modules[spec.name] = sn
spec.loader.exec_module(sn)

CODE = "x = 1"
PROSE = "The holdout is resolved in 17 and read in 18."


def _pair(tmp_path: Path, py_prose: str, nb_prose: str) -> tuple[Path, Path]:
    py = tmp_path / "12_causal_dml.py"
    py.write_text(
        f"# %% [markdown]\n# {py_prose}\n\n# %%\n{CODE}\n",
        encoding="utf-8",
    )
    ipynb = tmp_path / "12_causal_dml.ipynb"
    ipynb.write_text(
        json.dumps(
            {
                "cells": [
                    {"cell_type": "markdown", "metadata": {}, "source": [nb_prose]},
                    {
                        "cell_type": "code",
                        "metadata": {},
                        "source": [CODE],
                        "outputs": [],
                        "execution_count": 1,
                    },
                ],
                "metadata": {},
                "nbformat": 4,
                "nbformat_minor": 5,
            }
        ),
        encoding="utf-8",
    )
    return py, ipynb


def test_a_pair_whose_prose_agrees_is_not_drift(tmp_path):
    py, ipynb = _pair(tmp_path, PROSE, PROSE)
    assert sn.classify(py, ipynb) is None


def test_prose_only_drift_is_reported(tmp_path):
    py, ipynb = _pair(tmp_path, "The holdout is resolved in 19 and read in 20.", PROSE)
    drift = sn.classify(py, ipynb)
    assert drift is not None, "a markdown-only change was invisible to the tool"
    assert drift.code_diff is False
    assert drift.category == "doc_only"


def test_doc_only_drift_is_safe_to_sync_forward(tmp_path):
    # 中文说明
    # `--safe-only` 早已将 `doc_only` 列为可以处理的类别，只是分类逻辑从来不会产生这一结果。
    """`--safe-only` already listed `doc_only` as a target; nothing could produce one."""
    py, ipynb = _pair(tmp_path, "Renumbered: 19 and 20.", PROSE)
    assert sn.classify(py, ipynb).category in ("doc_only", "code_drift_no_outputs")


@pytest.mark.parametrize("marker", ["# %% [markdown]", '# %% [markdown] tags=["intro"]'])
def test_the_comment_prefix_is_stripped_before_comparing(tmp_path, marker):
    # 中文说明
    # `.py` 中的 Markdown 单元格以注释前缀开头，`.ipynb` 中的对应文字没有此前缀。若比较前不去掉 `# `，就会误报仓库中每一对文件都不同步。
    """A `.py` markdown cell is comment-prefixed and the `.ipynb`'s is not. Comparing the
    two without stripping `# ` would report every pair in the repo as drifted."""
    py = tmp_path / "n.py"
    py.write_text(f"{marker}\n# Line one.\n#\n# Line two.\n", encoding="utf-8")
    assert sn.py_markdown_cells(py) == ["Line one.\n\nLine two."]


def test_code_drift_still_wins_its_own_category(tmp_path):
    py, ipynb = _pair(tmp_path, PROSE, PROSE)
    py.write_text(f"# %% [markdown]\n# {PROSE}\n\n# %%\nx = 2\n", encoding="utf-8")
    drift = sn.classify(py, ipynb)
    assert drift.code_diff is True
    assert drift.category == "code_drift_no_outputs"


def test_leading_indentation_is_not_trimmed_away(tmp_path):
    # 中文说明
    # Markdown 中行首四个空格可以形成代码块。如果去掉它们，配对文件中的一侧可能显示为普通段落，另一侧却渲染为代码块，而工具仍然无法发现差异。
    """Four leading spaces make a markdown code block. Trimming them would let the pair
    diverge between prose and a rendered code block with nothing reported."""
    py, ipynb = _pair(tmp_path, "    uv run pytest", "uv run pytest")
    assert sn.classify(py, ipynb) is not None


def test_a_markdown_hard_break_is_not_trimmed_away(tmp_path):
    # 中文说明
    # 行尾的两个空格表示强制换行，去掉它们就会使前后两行连成一行。
    """Two trailing spaces are a hard line break; without them the lines run together."""
    py, ipynb = _pair(tmp_path, "first  \nsecond", "first\nsecond")
    assert sn.classify(py, ipynb) is not None


def test_only_the_terminating_newline_is_normalized(tmp_path):
    py, ipynb = _pair(tmp_path, PROSE + "\n", PROSE)
    assert sn.classify(py, ipynb) is None
