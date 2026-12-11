# 中文说明
# 这个笔记本参数指定重新拟合时取代哪个模型集合快照。
#
# 如果某个名称下已有一份成员列表，`OfficialPopulation.create` 就会拒绝以该名称发布变更后的列表，除非本次运行指明要取代的快照。见 `case_studies/research/
# population.py:246`，`a changed population named ... must explicitly supersedes ...`。
#
# 这次拒绝的代价很低，也正因为如此，人们很容易搁置它。
# `run_model_population` 在拟合任何模型之前就会创建模型集合：`execution.py:584` 和 `:596` 两处都是先生成快照，再调用 `run_official_model_subset`。因此，缺少该参数的笔记本几秒内就会失败，无须等到整轮扫描结束。但运行也无法继续：一旦成员列表发生变化，就必须有人修改笔记本才能发布，而笔记本的修改要通过来源追溯检查，不能在提示符下临时完成。
#
# `create` 首先匹配成员列表，因此如果重新运行时发布的列表逐字节相同，无论 `supersedes` 取何值，都会返回现有模型集合。每次原样重跑时，这个参数都派不上用场，可一旦运行扩大或缩小了列表，它就是发布的唯一途径。重写代码时，恰恰容易删掉这类参数，却没意识到关键操作依赖它。
#
# 要让被拒的发布得以继续，唯一的办法是提供一个 papermill 可以设置的参数。因此，这里检查三个必须同时成立的条件：参数名存在，参数位于 papermill 可以设置它的带标签单元格中，而且参数确实传入了调用。只满足其中任何一项都不起作用。
#
# 这个问题发现于 `origin/rescue/nasdaq100-07-gbm-rewrite-main`：该分支重写了 `07_gbm`，删掉了前一版已有的参数，而注册表中已经有两个名为 `nasdaq100_microstructure-gbm-validation-v1` 的模型集合。
"""The notebook parameter that says which population snapshot a refit retires.

`OfficialPopulation.create` refuses to publish a changed list under a name that already
has one unless the run names the snapshot it supersedes - `case_studies/research/
population.py:246`, `a changed population named ... must explicitly supersedes ...`.

The refusal is cheap, and that is what makes it easy to leave unanswered.
`run_model_population` creates the population before it fits anything - `execution.py:584`
and `:596` both snapshot, then call `run_official_model_subset` - so a notebook missing the
parameter fails in seconds rather than after the sweep. What it cannot do is proceed: the
run that changes the member list cannot publish until someone edits the notebook, and a
notebook is edited under a provenance gate rather than at a prompt.

`create` matches on the member list first, so a re-run publishing a byte-identical list
returns the existing population whatever `supersedes` says. The parameter is dead weight on
every re-run and the only way through on the one that widens or narrows the list - which is
exactly the shape of thing a rewrite drops without noticing it was load-bearing.

The only way to answer the refusal is a papermill-settable parameter, so this checks the
three things that have to hold together: the name exists, it is in the tagged cell where
papermill can set it, and it reaches the call. Any one of them alone is inert.

Found on `origin/rescue/nasdaq100-07-gbm-rewrite-main`, a rewrite of `07_gbm` that dropped
the parameter its predecessor carried, against a registry that already holds two
populations named `nasdaq100_microstructure-gbm-validation-v1`.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent

# 此列表记录调用发布操作时未提供该参数的笔记本。目前列表为空，测试也会核查是否应当如此：`test_every_exemption_is_still_earned` 断言每个条目仍有保留的必要，因此必须在添加参数的同一次修改中删除相应的豁免，不能让过期条目无人过问。`crypto_perps_funding/06_linear.py` 曾是唯一的条目，其豁免于同日在 stefan-jansen/machine-learning-for-trading#721 中移除。
KNOWN_UNDECLARED: set[str] = set()


def _publishes_a_population(source: str) -> bool:
    return any(
        isinstance(node, ast.Call) and _call_name(node) == "run_model_population"
        for node in ast.walk(ast.parse(source))
    )


def _call_name(node: ast.Call) -> str | None:
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    if isinstance(node.func, ast.Name):
        return node.func.id
    return None


def _discover() -> list[str]:
    # 中文说明
    # 所有会发布模型集合的案例研究笔记本。
    #
    # 这里自动查找这些笔记本：新增一个会发布模型集合的笔记本，正是这项检查需要覆盖的情况，硬编码的列表会漏掉它。查找范围仅限于带编号的笔记本，以免纳入定义该调用的 `case_studies/research/execution.py`。
    """Every case-study notebook that publishes a population.

    Discovered rather than listed: a new notebook that publishes one is exactly the case
    this guards, and a hardcoded list would not see it. Restricted to the numbered notebooks
    so `case_studies/research/execution.py`, which defines the call, is not swept up.
    """
    found = []
    for path in sorted((REPO / "case_studies").glob("*/[0-9]*.py")):
        if _publishes_a_population(path.read_text()):
            found.append(str(path.relative_to(REPO)))
    return found


NOTEBOOKS = _discover()
GUARDED = [path for path in NOTEBOOKS if path not in KNOWN_UNDECLARED]


def test_the_corpus_publishes_populations_at_all():
    # 中文说明
    # 缺少这项检查时，即使列表为空，下面的参数化检查也可能通过。
    """Without this the parametrized checks below can pass on an empty list."""
    assert len(NOTEBOOKS) > 10, f"only {len(NOTEBOOKS)} publishing notebooks discovered"
    assert GUARDED


@pytest.mark.parametrize("path", GUARDED)
def test_the_parameter_is_in_the_parameters_cell(path: str):
    # 中文说明
    # Papermill 只能覆盖带标签单元格中的变量值；在其他位置，该变量相当于常量。
    """Papermill only overrides names in the tagged cell; elsewhere it is a constant."""
    cells = (REPO / path).read_text().split("\n# %%")
    tagged = [cell for cell in cells if cell.startswith(' tags=["parameters"]')]
    assert tagged, f"{path} has no parameters cell"
    assert any("SUPERSEDES_POPULATION" in cell for cell in tagged), (
        f"{path} publishes a population without a SUPERSEDES_POPULATION parameter papermill "
        "can set, so a second run cannot answer the publish-time refusal"
    )


@pytest.mark.parametrize("path", GUARDED)
def test_the_parameter_reaches_the_publish(path: str):
    # 中文说明
    # 声明参数却不传递它，等同于没有声明。
    """Declaring it and not passing it is the same as not declaring it."""
    tree = ast.parse((REPO / path).read_text())
    passed = [
        keyword
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and _call_name(node) == "run_model_population"
        for keyword in node.keywords
        if keyword.arg == "supersedes"
    ]
    assert passed, (
        f"{path} declares SUPERSEDES_POPULATION but no run_model_population() call takes it "
        "as supersedes="
    )


@pytest.mark.parametrize("path", sorted(KNOWN_UNDECLARED))
def test_every_exemption_is_still_earned(path: str):
    # 中文说明
    # 如果笔记本现在已经声明该参数，继续豁免它就会掩盖下一次回归。
    """An exemption for a notebook that now declares it hides the next regression."""
    assert path in NOTEBOOKS, f"{path} no longer publishes a population; drop the exemption"
    assert "SUPERSEDES_POPULATION" not in (REPO / path).read_text(), (
        f"{path} now declares SUPERSEDES_POPULATION; remove it from KNOWN_UNDECLARED so the "
        "check guards it"
    )
