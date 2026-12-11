# 中文说明
# 缩小案例研究的运行规模后，各阶段仍须覆盖同一组标的。
#
# `tests/overrides.yaml` 将 `MAX_SYMBOLS: 5` 注入 `nasdaq100_microstructure` 的
# 01-05 阶段，使流水线在 CI 中以较小规模运行。各阶段必须选中相同的五个标的，
# 否则标签和财务特征会覆盖一组标的，时序特征却覆盖另一组。
# 只被一方选中的标的在联接后会得到空值特征，
# 整个过程不会报错，却会给出错误结果。
#
# 在规则统一之前，用这组测试数据实测发现，`02_labels` 和
# `03_financial_features` 通过加载器使用固定种子随机抽样，选出
# {AAPL, AMD, CMCSA, CSCO, SIRI}，而 `04_model_based_features` 选取观测次数最多的五个标的，
# 即 {AAPL, AMD, AMZN, FB, TSLA}。五个标的中有三个完全没有
# 时序特征。
#
# 现在各阶段统一使用一条规则（`utils.data_quality.top_entities`），
# `tests/test_data_quality.py` 无需数据即可验证其行为，`04` 和 `05` 也调用这条规则，
# 不再自行排序。直到 2026-09-05，这两个阶段才开始使用这条规则。此前的问题出在生产环境的
# 面板数据中，测试数据没有暴露它：在整个窗口内都有报价的标的都对齐到同一个补齐后的
# 分钟网格上，因此有 115 个标的的行数相同，按行数降序排序只会得到分组操作返回的顺序。
# 用相同的代码和数据运行同一套缩减版 04 配置两次，分别选出了 {AAPL, MSFT, TSLA} 和
# {AMZN, FB, GOOG}。测试数据一直没有暴露这个问题，因为取前五个时，
# 分界处恰好没有并列。
#
# 因此，这里检查两个笔记本都没有自行编写可能导致结果不稳定的筛选表达式，
# 并检查覆盖配置注入的标的数量是否仍然一致。两项检查都不需要数据。
# 原先需要借助测试数据检查是否有并列项分居分界线两侧；随着相关表达式移除，
# 这项检查也一并移除了。
"""Every stage of a reduced case-study run covers the same symbols.

`tests/overrides.yaml` injects `MAX_SYMBOLS: 5` into `nasdaq100_microstructure`
stages 01-05 so the pipeline runs small under CI. The stages have to agree on
which five, or the labels and financial features cover one set while the temporal
features cover another, and a symbol only one side chose joins to null features -
a wrong answer that runs clean rather than a failure.

Measured on this fixture before the rules were unified: `02_labels` and
`03_financial_features` reduced through the loader to a seeded random sample,
{AAPL, AMD, CMCSA, CSCO, SIRI}, while `04_model_based_features` took the five
most-observed, {AAPL, AMD, AMZN, FB, TSLA}. Three of five had no temporal
features at all.

The rules are one rule now (`utils.data_quality.top_entities`), which
`tests/test_data_quality.py` pins without data, and `04` and `05` reach it rather
than sorting for themselves. They did not until 2026-09-05, and the production
panel is where that mattered rather than the fixture: every name quoting the whole
window sits on the same padded minute grid, so 115 symbols tie at one row count and
a descending sort over them returns the group-by's order. Two runs of the same
reduced 04 configuration, same code, same data, chose {AAPL, MSFT, TSLA} and
{AMZN, FB, GOOG}. The fixture never showed it because its cut at five happened to
be clear.

So what is checked here is that neither notebook has an expression of its own to be
unstable with, and that the sizes the overrides inject still agree. Neither needs
data. The fixture-backed check that no tie straddled the cut is gone with the
expression that needed it.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).parent.parent
CASE_STUDY = "nasdaq100_microstructure"
REDUCED_STAGES = ("02_labels", "03_financial_features", "04_model_based_features", "05_evaluation")


def _injected_max_symbols(stage: str) -> int | None:
    overrides = yaml.safe_load((REPO_ROOT / "tests" / "overrides.yaml").read_text()) or {}
    entry = overrides.get(f"case_studies/{CASE_STUDY}/{stage}") or {}
    value = (entry.get("parameters") or {}).get("MAX_SYMBOLS")
    return int(value) if value else None


def test_the_overrides_still_reduce_these_stages() -> None:
    # 中文说明
    # 确保以下测试的前提成立：如果没有注入参数，这些断言就检验不了任何东西。
    """Guards the tests below: with no injection they would assert nothing."""
    injected = {stage: _injected_max_symbols(stage) for stage in REDUCED_STAGES}
    assert all(injected.values()), f"no MAX_SYMBOLS injected for {injected}"


def test_every_reduced_stage_is_given_the_same_size() -> None:
    # 中文说明
    # 数量相同还不足以说明选中了同一组标的，但数量不同就足以说明所选标的不一致。
    """Equal counts are not sufficient, but unequal ones are already a split."""
    sizes = {_injected_max_symbols(stage) for stage in REDUCED_STAGES}
    assert len(sizes) == 1, f"stages 02-05 are reduced to different sizes: {sizes}"


@pytest.mark.parametrize("stage", ("04_model_based_features", "05_evaluation"))
def test_a_reducing_stage_reaches_the_shared_rule(stage: str) -> None:
    # 中文说明
    # 02 和 03 通过加载器缩减标的范围，04 和 05 则自行筛选。
    #
    # 这里要检验的就是各阶段是否采用*相同的筛选方式*。判断依据是它们调用了哪个
    # 函数，而不是某组测试数据中各标的恰好有多少行。
    """02 and 03 reduce through the loader; 04 and 05 reduce for themselves.

    Whether they reduce the *same way* is the whole question, and it is answered by which
    function they call rather than by what a particular fixture's row counts happen to be.
    """
    source = (REPO_ROOT / "case_studies" / CASE_STUDY / f"{stage}.py").read_text()
    assert "top_entities" in source, f"{stage} does not reach utils.data_quality.top_entities"


@pytest.mark.parametrize("stage", ("04_model_based_features", "05_evaluation"))
def test_a_reducing_stage_has_no_expression_of_its_own(stage: str) -> None:
    # 中文说明
    # 此前结果不稳定的正是在本地先计数再截取的写法，因此测试禁止这种写法。
    #
    # 匹配针对解析后的源码，而非源码文本：只要在同一表达式中，`group_by(...)` 之后的
    # 任意位置出现 `head(...)`，无论计数部分如何写，都属于沿实体维度缩减数据。
    # 只有 `top_entities` 中可以出现这样的调用链。
    """A local count-and-take is the shape that was unstable, so it is the shape refused.

    Matched on the parsed source rather than on text: `group_by(...)` followed anywhere in
    the same expression by `head(...)` is a reduction of the entity axis whatever it spells
    the count. `top_entities` is the only place that chain may live.
    """
    import ast

    tree = ast.parse((REPO_ROOT / "case_studies" / CASE_STUDY / f"{stage}.py").read_text())
    offenders = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        chain, cursor = [], node
        while isinstance(cursor, ast.Call) and isinstance(cursor.func, ast.Attribute):
            chain.append(cursor.func.attr)
            cursor = cursor.func.value
        if "head" in chain and "group_by" in chain and "sort" in chain:
            offenders.append((node.lineno, ".".join(reversed(chain))))
    assert offenders == [], (
        f"{stage} reduces its entity axis with an expression of its own: {offenders}. "
        "Every reduction goes through utils.data_quality.top_entities, which breaks the "
        "row-count tie on the entity name; an untied sort returns the group-by's order and "
        "picked two different universes on two runs of the same configuration."
    )
