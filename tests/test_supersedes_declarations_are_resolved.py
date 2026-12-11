# 中文说明
# 声明的 supersedes 值必须经过解析器才能传给注册表，绝不能原样传入。
#
# `OfficialPopulation.create` 在谱系的两端都有拒绝写入的条件。成员列表发生变化却没有指明前任版本时，它会拒绝写入，见 `case_studies/research/population.py` 中的 `a changed
# population named ... must explicitly supersedes ...`。如果*首个*版本指明了前任版本，它同样会拒绝写入：`first population version cannot supersede another snapshot`。笔记本通过设置 `SUPERSEDES_*` 参数来满足第一项要求，但同一处修改又会触发第二项拒绝条件，因为 Git 会忽略 `run_log/`，每位读者最初拿到的都是空注册表。作者运行时发布了第二代版本，读者在克隆的仓库中运行时却会在发布这一步失败。
#
# `population_supersedes`、`candidate_set_supersedes`、`causal_supersedes` 和 `supersedes_for_run` 就是用来判断这种情况的。只要传入声明会遭拒，它们就不会传递该声明。因此，只有经过解析才能正确使用声明，而 `SUPERSEDES_LIVE` 使解析成为必经步骤：字符串 `"live"` 不是哈希值，只要注册表中已有版本，原样传入就会遭拒。
#
# 这项检查所预防的错误曾以这样的形式出现：2026-10-15，etfs、cme_futures、crypto_perps_funding 和 sp500_equity_option_analytics 的四个 `08_tabular_dl` 笔记本都把参数直接传给了发布调用。它们当时没有出问题，仅仅是因为声明值为空。修正后的 TabM 集成模型为每个训练标识重新生成了键，四个笔记本都即将填入哈希值，以满足此前导致发布遭拒的要求。代码库中的其他笔记本都已通过解析器传递声明，因此本测试检查的是调用结构上的差异，而非声明值。
"""A declared supersedes value reaches the registry through a resolver, never raw.

`OfficialPopulation.create` refuses both ends of the lineage. It refuses a changed member
list that names no predecessor - `case_studies/research/population.py`, `a changed
population named ... must explicitly supersedes ...` - and it refuses a *first* generation
that names one: `first population version cannot supersede another snapshot`. A notebook
answers the first refusal by setting its `SUPERSEDES_*` parameter, and that same edit walks
into the second, because `run_log/` is gitignored and every reader starts with an empty
registry. The author's run publishes generation two; the reader's clone dies on the publish.

`population_supersedes`, `candidate_set_supersedes`, `causal_supersedes` and
`supersedes_for_run` exist to decide that, and they withhold the declaration wherever
offering it would be refused. So the declaration is only ever correct when it is resolved,
and `SUPERSEDES_LIVE` makes resolution mandatory rather than optional: the string `"live"`
is not a hash, so passing it raw is refused against any registry that holds a generation.

The error this prevents, in the shape it arose: on 2026-10-15 the four `08_tabular_dl`
notebooks for etfs, cme_futures, crypto_perps_funding and sp500_equity_option_analytics
passed their parameter straight into the publish call. All four were harmless only because
their declared value was empty, and all four were about to be given a hash to answer a
refusal after the corrected TabM ensemble re-keyed every training identity. Every other
notebook in the corpus already routed its declaration through a resolver, so the structural
difference, not the value, is what this test reads.
"""

from __future__ import annotations

import ast
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CASE_STUDIES = REPO / "case_studies"

RESOLVERS = frozenset(
    {
        "population_supersedes",
        "candidate_set_supersedes",
        "causal_supersedes",
        "supersedes_for_run",
    }
)

# 发布调用通过这个关键字参数接收解析后的值。`declared=` 是解析器自身的参数，因此名称只要传到了这个参数，就已经进入了解析过程。
PUBLISH_KEYWORDS = frozenset({"supersedes"})


def _declared_supersedes(tree: ast.Module) -> set[str]:
    # 中文说明
    # 默认值为非空字符串的模块级 `SUPERSEDES_*` 名称。
    """Module-level `SUPERSEDES_*` names whose default is a non-empty string."""
    declared: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.AnnAssign):
            targets = [node.target]
            value = node.value
        elif isinstance(node, ast.Assign):
            targets = node.targets
            value = node.value
        else:
            continue
        if value is None:
            continue
        # 非空字面量，或对 SUPERSEDES_LIVE 常量的引用。在读者的注册表上调用 `create` 时，无论是哪一种值，原样传入都会遭拒。
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            non_empty = value.value != ""
        elif isinstance(value, ast.Name):
            non_empty = value.id == "SUPERSEDES_LIVE"
        else:
            non_empty = False
        if not non_empty:
            continue
        for target in targets:
            if isinstance(target, ast.Name) and target.id.startswith("SUPERSEDES_"):
                declared.add(target.id)
    return declared


def _names_in(node: ast.AST) -> set[str]:
    return {child.id for child in ast.walk(node) if isinstance(child, ast.Name)}


def _raw_publishes(tree: ast.Module, declared: set[str]) -> list[tuple[str, int]]:
    # 中文说明
    # 直接使用已声明名称、未经解析器处理的发布调用。
    """Publish calls taking a declared name without a resolver between them."""
    findings: list[tuple[str, int]] = []
    for call in (n for n in ast.walk(tree) if isinstance(n, ast.Call)):
        func = call.func
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
        if name in RESOLVERS:
            continue
        for keyword in call.keywords:
            if keyword.arg not in PUBLISH_KEYWORDS or keyword.value is None:
                continue
            used = _names_in(keyword.value) & declared
            if not used:
                continue
            # 只要实参表达式中有一处调用了解析器，就视为已经解析。这既涵盖 `supersedes=resolver(...)`，也涵盖遍历多条谱系的字典推导式。
            resolved = any(
                (
                    inner.func.attr
                    if isinstance(inner.func, ast.Attribute)
                    else getattr(inner.func, "id", "")
                )
                in RESOLVERS
                for inner in ast.walk(keyword.value)
                if isinstance(inner, ast.Call)
            )
            if not resolved:
                findings.append((sorted(used)[0], keyword.value.lineno))
    return findings


def _notebook_sources() -> list[Path]:
    return sorted(
        path for path in CASE_STUDIES.glob("*/[0-9]*.py") if not path.name.startswith("_")
    )


def test_every_declared_supersedes_is_resolved_before_the_publish() -> None:
    offenders: dict[str, list[tuple[str, int]]] = {}
    scanned = 0
    for path in _notebook_sources():
        tree = ast.parse(path.read_text())
        declared = _declared_supersedes(tree)
        if not declared:
            continue
        scanned += 1
        findings = _raw_publishes(tree, declared)
        if findings:
            offenders[str(path.relative_to(REPO))] = findings
    assert scanned >= 20, (
        f"only {scanned} notebooks declare a non-empty supersedes value; the scan found "
        "nothing to check and would pass vacuously"
    )
    assert not offenders, (
        "a declared supersedes value reaches the publish unresolved, which refuses a "
        f"reader's clean clone after the fit: {offenders}"
    )


def test_the_unresolved_shape_is_detected() -> None:
    # 中文说明
    # 反向自测：必须拒绝这条规则禁止的调用形式。
    #
    # 这里直接编写示例源码，没有从笔记本中摘取，因为现有代码中找不到违规实例。也正因如此，单凭测试全部通过，还无法判断检查是否有效。
    """The negative selftest: the shape this rule forbids has to be refused.

    Written as source rather than taken from a notebook, because the corpus holds no
    violation to point at - which is the thing that makes an all-pass result uninformative
    on its own.
    """
    offending = ast.parse(
        "SUPERSEDES_POPULATION: str = '33cefe348c67'\n"
        "population = plan.create_population(\n"
        "    name=population_name, supersedes=SUPERSEDES_POPULATION or None\n"
        ")\n"
    )
    declared = _declared_supersedes(offending)
    assert declared == {"SUPERSEDES_POPULATION"}
    assert _raw_publishes(offending, declared) == [("SUPERSEDES_POPULATION", 3)]

    resolved = ast.parse(
        "SUPERSEDES_POPULATION: str = SUPERSEDES_LIVE\n"
        "population = plan.create_population(\n"
        "    name=population_name,\n"
        "    supersedes=population_supersedes(\n"
        "        study, name=population_name, declared=SUPERSEDES_POPULATION\n"
        "    ),\n"
        ")\n"
    )
    declared = _declared_supersedes(resolved)
    assert declared == {"SUPERSEDES_POPULATION"}
    assert _raw_publishes(resolved, declared) == []

    # 只有默认值为空时，直接传递才无害。所有从未发布过第二代版本的笔记本都是这样写的。
    empty = ast.parse(
        "SUPERSEDES_POPULATION: str = ''\n"
        "population = plan.create_population(\n"
        "    name=population_name, supersedes=SUPERSEDES_POPULATION or None\n"
        ")\n"
    )
    assert _declared_supersedes(empty) == set()
