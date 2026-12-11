# 中文说明
# 这个笔记本参数指明重新拟合时要停用哪个因果标识。
#
# `_enforce_causal_supersedes` 拒绝为同一标签注册第二个当前有效的标识，而且直到写入时才拒绝，此时 DML 拟合和每一次安慰剂检验的重新拟合都已付出成本。笔记本只有声明前任标识才能满足这项写入要求，因此必须定义该参数，将它传给请求，并在拟合开始前拒绝指向笔记本拟合范围之外的声明。
"""The notebook parameter that says which causal identity a refit retires.

`_enforce_causal_supersedes` refuses to register a second current identity for a
label, and refuses at write time - after the DML fit and every placebo refit have
been paid for. The only way a notebook can satisfy that refusal is to declare the
predecessor, so the parameter has to exist, reach the request, and reject a
declaration that names nothing the notebook fits before the fit starts.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from case_studies.research import supersedes_for

REPO = Path(__file__).resolve().parent.parent

# 所有发起因果请求的笔记本。此处的笔记本如果缺少该参数，就无法满足写入时的要求，已经完成的拟合也会因此白费。
CAUSAL_NOTEBOOKS = [
    "case_studies/cme_futures/11_causal_dml.py",
    "case_studies/crypto_perps_funding/11_causal_dml.py",
    "case_studies/etfs/12_causal_dml.py",
    "case_studies/nasdaq100_microstructure/12_causal_dml.py",
    "case_studies/fx_pairs/11_causal_dml.py",
    "case_studies/sp500_options/10_causal_dml.py",
    "case_studies/us_equities_panel/14_causal_dml.py",
    # 编号比其余八个低一号：这个案例研究没有阶段 04 的笔记本，因此其因果分析笔记本的编号是 09，而不是 11。
    "case_studies/us_firm_characteristics/09_causal_dml.py",
]

# 还有一个笔记本 sp500_equity_option_analytics/12 在未声明该参数的情况下发起因果请求，因此无法满足写入时的要求。它由一个活跃分支维护，同一补丁会在该分支上应用。添加参数时，应在同一次提交中将其路径加入上面的列表。nasdaq100_microstructure/12 已于 2026-09-02 从本备注中移除。


class TestTheDeclarationParser:
    def test_an_empty_declaration_retires_nothing(self) -> None:
        assert supersedes_for("", "fwd_ret_5d") is None
        assert supersedes_for(None, "fwd_ret_5d") is None
        assert supersedes_for("   ", "fwd_ret_5d") is None

    def test_a_bare_hash_is_the_single_label_form(self) -> None:
        assert supersedes_for("ab12cd34", "fwd_ret_5d", labels=["fwd_ret_5d"]) == "ab12cd34"

    def test_a_bare_hash_is_refused_when_the_notebook_fits_several(self) -> None:
        # 单个哈希值无法指明三个标识中要停用哪一个，靠猜测会停用错误的标识。
        with pytest.raises(ValueError, match="bare hash"):
            supersedes_for("ab12cd34", "a", labels=["a", "b", "c"])

    def test_a_mapping_selects_this_label(self) -> None:
        text = '{"a": "hash_a", "b": "hash_b"}'
        assert supersedes_for(text, "a", labels=["a", "b"]) == "hash_a"
        assert supersedes_for(text, "b", labels=["a", "b"]) == "hash_b"

    def test_a_label_absent_from_the_mapping_retires_nothing(self) -> None:
        assert supersedes_for('{"a": "hash_a"}', "b", labels=["a", "b"]) is None

    def test_a_label_the_notebook_does_not_fit_is_a_typo_not_a_no_op(self) -> None:
        # 如果默默忽略这个错误，本次运行就会先付出拟合成本，随后又因原本打算停用的标识而在注册时失败。
        with pytest.raises(ValueError, match="does not fit"):
            supersedes_for('{"typo": "hash"}', "a", labels=["a", "b"])

    def test_malformed_json_names_itself(self) -> None:
        with pytest.raises(ValueError, match="not valid JSON"):
            supersedes_for('{"a": ', "a", labels=["a"])


@pytest.mark.parametrize("path", CAUSAL_NOTEBOOKS)
def test_the_notebook_declares_the_parameter(path: str) -> None:
    source = (REPO / path).read_text()
    assert "SUPERSEDES_CAUSAL" in source, f"{path} cannot answer the write-time refusal"


# 笔记本可通过两种调用形式执行写入，各自接受相应的关键字参数。
# `study.causal(supersedes=...)` 是请求路径，`register_causal_run(
# supersedes_hash=...)` is the direct one, and it is the function that actually
# 执行拒绝操作的正是这个函数，它在内部调用 `_enforce_causal_supersedes`。使用直接路径的笔记本同样能完全满足这项写入要求，因此在这里强制使用请求路径，会使原本正确的笔记本无法通过测试。
_SUPERSEDES_CALLS = {"causal": "supersedes", "register_causal_run": "supersedes_hash"}


def _call_name(node: ast.Call) -> str | None:
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    if isinstance(node.func, ast.Name):
        return node.func.id
    return None


@pytest.mark.parametrize("path", CAUSAL_NOTEBOOKS)
def test_the_parameter_reaches_the_request(path: str) -> None:
    # 中文说明
    # 声明了参数却不传递，等同于没有声明。
    """Declaring it and not passing it is the same as not declaring it."""
    source = (REPO / path).read_text()
    tree = ast.parse(source)
    passed = [
        keyword
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and _call_name(node) in _SUPERSEDES_CALLS
        for keyword in node.keywords
        if keyword.arg == _SUPERSEDES_CALLS[_call_name(node)]
    ]
    assert passed, (
        f"{path} declares SUPERSEDES_CAUSAL but nothing takes it: no study.causal() call "
        "with supersedes= and no register_causal_run() call with supersedes_hash="
    )


@pytest.mark.parametrize("path", CAUSAL_NOTEBOOKS)
def test_the_parameter_is_in_the_parameters_cell(path: str) -> None:
    # 中文说明
    # Papermill 只能覆盖带有相应标签的单元格中定义的变量。参数若定义在别处，就是常量。
    """Papermill only overrides names in the tagged cell; elsewhere it is a constant."""
    source = (REPO / path).read_text()
    cells = source.split("\n# %%")
    tagged = [cell for cell in cells if cell.startswith(' tags=["parameters"]')]
    assert tagged, f"{path} has no parameters cell"
    assert any("SUPERSEDES_CAUSAL" in cell for cell in tagged), (
        f"{path} declares SUPERSEDES_CAUSAL outside the parameters cell, so papermill "
        "cannot set it and the declaration can never be supplied"
    )
