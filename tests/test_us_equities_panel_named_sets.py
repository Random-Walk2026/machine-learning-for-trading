# 中文说明
# `15` 和 `16` 按名称打开的每个集合，都必须由某本建模笔记本预先冻结。
#
# `15_model_analysis` 和 `16_backtest` 不会直接读取整个注册表。它们列出候选集的名称，再通过 `CandidateSet.one` 打开相应集合，目的是让策略链使用显式清单，不受注册表中碰巧有哪些行影响。一方笔记本用字符串字面量列出名称，另一方在 `study.predictions.freeze` 调用中也用字符串字面量生成集合，两者缺乏直接关联，于是可能出现有调用方索取、却没有任何生产方写入的名称。
#
# 这种情形确实发生过。`eb7ac4e2` 依据 README 的流水线表，将 `15` 从两个不透明的哈希改为使用命名集合，表中为每个模型族列有一个阶段。`06_linear` 和 `07_gbm` 发布的是整个*候选总体*，从未调用 `freeze`，因此其中四个名称无人生成：`us-equities-fwd-ret-1d-linear-v1`、`-gbm-v1`，以及二者对应的两个 `-diagnostics-v1` 名称。`12_dl_weekly` 则根本不发布任何内容，所以它的两个候选集名也有相同问题。第三个周频名称是正式总体 `us-equities-weekly-checkpoints-v1`，由 `15` 通过 `OfficialPopulation.one` 打开，不属本测试范围。
#
# 两本笔记本的失败方式不同，使得问题一直未被察觉。`15` 在 `CandidateSet.one` 找不到某名称时会报错。`16` 不会对照各模型总体检查完整性，只打开交给它的那些名称，因此漏列一个名称会悄然缩短策略链。README 突出展示的是 5 日 GBM 的策略谱系，而引入本测试前，`16` 根本没有列出任何 5 日 GBM 集合。
#
# 测试读取源码而不执行笔记本。冻结集合的调用只在未经缩减的标准 CUDA 运行中触发，这类生产运行耗时数小时，缩减运行无法到达这些调用。
"""Every named set `15` and `16` open must be frozen by a modelling notebook.

`15_model_analysis` and `16_backtest` do not read the registry. They name candidate sets
and open them with `CandidateSet.one`, which exists so the strategy chain is an explicit
list rather than whatever rows happen to be present. The names are string literals in one
notebook and the `study.predictions.freeze` calls that create them are string literals in
another, so nothing connects them and a name can be requested that nothing writes.

That is what happened. `eb7ac4e2` moved `15` from two opaque hashes onto named sets by
transcribing the README's pipeline table, which lists a stage per family. `06_linear` and
`07_gbm` publish a *population* and never call `freeze`, so four of the names it wrote -
`us-equities-fwd-ret-1d-linear-v1`, `-gbm-v1`, and their two `-diagnostics-v1`
counterparts - were produced by nobody. `12_dl_weekly` publishes nothing at all, so its
two candidate-set names are in the same state (a third weekly name, the official
population `us-equities-weekly-checkpoints-v1`, is opened by `15` through
`OfficialPopulation.one` and is not covered here).

The two notebooks fail differently, which is why this went unnoticed. `15` raises when
`CandidateSet.one` cannot find a name. `16` has no completeness check against the model
populations: it opens the names it was given, so a missing name is a silently narrower
strategy chain. The README's headline result is a 5-day GBM lineage, and before this test
`16` named no 5-day GBM set at all.

These tests read source rather than executing: the freeze calls fire only on an
unnarrowed canonical CUDA run, which is a production run costing hours, so there is no
reduced execution that reaches them.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

CASE_DIR = Path("case_studies/us_equities_panel")

# 按名称打开集合的笔记本，以及它们用来打开集合的参数列表。
CONSUMERS = {
    "15_model_analysis.py": ["PREDICTION_SET_NAMES", "DIAGNOSTIC_SET_NAMES"],
    "16_backtest.py": ["PREDICTION_SET_NAMES"],
}

# 冻结命名集合的笔记本。这里没有列入 `12_dl_weekly`，因为它不冻结任何集合，也没有流程要求它冻结。它的预测仅对应周五的决策日期，不属于策略链的候选项。详见下文的处置说明。
PRODUCERS = [
    "06_linear.py",
    "07_gbm.py",
    "08_tabular_dl.py",
    "09_dl_nlinear.py",
    "10_dl_lstm.py",
    "11_dl_tsmixer.py",
    "13a_pca.py",
    "13b_ipca.py",
]

# 对 `12_dl_weekly` 的处理已确定：它会运行并登记结果，但不会命名任何供策略链打开的集合。它的 `fwd_ret_5d` 预测只在周五评分，因此若与同标签下的日频模型族排名，比较的是不同决策日期上的序列。于是 `15` 与 `16` 均未列出 `-weekly-` 集合，此处没有待办项。
PENDING_WEEKLY: set[str] = set()


def _literal_string_list(path: Path, name: str) -> list[str]:
    # 中文说明
    # 返回赋给模块级列表参数的字符串字面量。
    """Return the string literals assigned to a module-level list parameter."""
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
        if name not in targets:
            continue
        if not isinstance(node.value, ast.List):
            pytest.fail(f"{path.name}: {name} is not a list literal")
        return [e.value for e in node.value.elts if isinstance(e, ast.Constant)]
    pytest.fail(f"{path.name}: no assignment to {name}")


def _frozen_names(path: Path) -> set[str]:
    # 中文说明
    # 传给 `study.predictions.freeze(..., name=...)` 的名称，其中的 f-string 已解析。
    #
    # 生产方用 `f"us-equities-{label_name}-linear-v1"` 构造名称，其中 `label_name` 是把标签中的下划线换成连字符后得到的。要针对声明的三个标签分别展开这个表达式。如果生产方只拟合一个标签，消费方却列出三个，这正是此处必须能发现的缺陷。
    #
    # 生产方可以先把这个 f-string 赋给局部变量，再传入该变量。同一名称还要传给 `candidate_set_supersedes` 时，代码就是这样做的。在两个调用处重复写字面量，容易使两处名称逐渐失去一致性。因此，遇到单独的 `ast.Name` 时，应先根据模块内的赋值尝试解析它。
    #
    # **凡是仍无法解析的调用，都要让测试失败，不能让它悄然返回空结果。** 如果遇到解析器不认识的写法就返回空集，消费方列出的每个名称都会显得从未被冻结。这样一来，一处调用未能解析，看起来却像缺了十六个生产方。加入这个分支之前，`name=<local>` 调用产生的正是这种结果。
    """Names passed to `study.predictions.freeze(..., name=...)`, f-strings resolved.

    The producers build the name as `f"us-equities-{label_name}-linear-v1"`, where
    `label_name` is a label with underscores replaced by dashes. Expanding that against
    the three declared labels is the point: a producer that fits one label while the
    consumer names three is exactly the defect, and it has to be visible here.

    A producer may bind that f-string to a local first and pass the local, which is what
    happens where the same name is also handed to `candidate_set_supersedes` - repeating
    the literal at both call sites is how the two drift apart. So a bare `ast.Name` is
    resolved against the module's assignments before it is given up on.

    **Anything still unresolved fails the test rather than contributing nothing.** Returning
    an empty set for a form the parser does not recognise makes every consumer name look
    unfrozen, which reads as sixteen missing producers rather than as one unparsed call -
    and that is exactly what a `name=<local>` call produced before this branch.
    """
    labels = ["fwd-ret-1d", "fwd-ret-5d", "fwd-ret-21d"]
    source = path.read_text()
    names: set[str] = set()
    tree = ast.parse(source)

    bindings: dict[str, ast.expr] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    bindings[target.id] = node.value

    def resolve(value: ast.expr, origin: str) -> None:
        if isinstance(value, ast.Name):
            bound = bindings.get(value.id)
            if bound is None:
                pytest.fail(f"{path.name}: freeze name {value.id!r} is never assigned")
            resolve(bound, f"{origin} via {value.id}")
            return
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            names.add(value.value)
            return
        if isinstance(value, ast.JoinedStr):
            template = "".join(
                part.value if isinstance(part, ast.Constant) else "{}" for part in value.values
            )
            if template.count("{}") != 1:
                pytest.fail(f"{path.name}: cannot resolve freeze name {template!r}")
            names.update(template.format(label) for label in labels)
            return
        pytest.fail(f"{path.name}: cannot resolve the freeze name at {origin}")

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not (isinstance(func, ast.Attribute) and func.attr == "freeze"):
            continue
        for keyword in node.keywords:
            if keyword.arg == "name":
                resolve(keyword.value, f"line {keyword.value.lineno}")
    return names


@pytest.fixture(scope="module")
def produced() -> set[str]:
    names: set[str] = set()
    for stem in PRODUCERS:
        names |= _frozen_names(CASE_DIR / stem)
    return names


@pytest.mark.parametrize(
    ("consumer", "parameter"),
    [(nb, param) for nb, params in CONSUMERS.items() for param in params],
)
def test_every_named_set_is_frozen_by_a_producer(
    consumer: str, parameter: str, produced: set[str]
) -> None:
    requested = _literal_string_list(CASE_DIR / consumer, parameter)
    assert requested, f"{consumer}: {parameter} is empty"
    missing = sorted(set(requested) - produced - PENDING_WEEKLY)
    assert not missing, (
        f"{consumer} opens {parameter} entries that no notebook freezes: {missing}. "
        "Either a producer is missing its `study.predictions.freeze` call, or the name "
        "is stale and should come out of the list."
    )


# 每个生产方拟合的标签数决定消费方可列出多少个预测期限。`06_linear` 和 `07_gbm` 接收 `LABELS` 参数并遍历，因此会拟合全部声明标签。其余生产方各自读取 `PRIMARY_LABEL or setup["labels"]["primary"]`，仅拟合一个标签；`13a_pca`/`13b_ipca` 拟合 `config/training/{label}.yaml` 中声明了 `latent_factors` 的标签，即仅主标签。若命名了生产方从不到达的预测期限，`15` 会报错，而 `16` 会悄然缩短策略链；反过来，生产方拟合了无人引用的期限，这次拟合便被浪费。
ALL_HORIZONS = {"1d", "5d", "21d"}
PRIMARY_HORIZON = {"1d"}
EXPECTED_HORIZONS = {
    "linear": ALL_HORIZONS,
    "gbm": ALL_HORIZONS,
    "tabular-dl": PRIMARY_HORIZON,
    "nlinear": PRIMARY_HORIZON,
    "lstm": PRIMARY_HORIZON,
    "tsmixer": PRIMARY_HORIZON,
    "pca": PRIMARY_HORIZON,
    "ipca": PRIMARY_HORIZON,
}


def test_producers_cover_every_label_the_consumers_ask_for() -> None:
    # 中文说明
    # 对每个模型族，必须完整且仅列出其生产方实际拟合的那些预测期限。
    #
    # 较隐蔽的一种缺陷是：`06` 在同一候选总体中拟合全部三个声明标签，若消费方只列出 1 日集合，就会丢掉已拟合内容的三分之二，而且 `16` 不会报错。反向错误代价更大：若消费方列出根本无人冻结的期限，`CandidateSet.one` 会在一个必须先于所有回测运行的阶段的首个单元就报错。
    """A family must be named at exactly the horizons its producer fits.

    The narrower version of this defect: `06` fits all three declared labels in one
    population, so a consumer naming only the 1-day set drops two thirds of what was
    fitted, and drops it silently in `16`. The reverse costs more - a consumer naming a
    horizon nothing freezes makes `CandidateSet.one` raise at the first cell of a stage
    that has to run before any backtest exists.
    """
    # 逐个列表检查。旧缺陷是 `16` 未列出任何 5 日 GBM 集合，而 `15` 列出一个；若只检查两个消费方清单的并集，就发现不了。
    for consumer, parameters in CONSUMERS.items():
        for parameter in parameters:
            requested = set(_literal_string_list(CASE_DIR / consumer, parameter))

            by_family: dict[str, set[str]] = {}
            for name in requested - PENDING_WEEKLY:
                match = re.fullmatch(r"us-equities-fwd-ret-(\d+d)-(.+?)(-diagnostics)?-v1", name)
                assert match, f"{consumer}: unrecognised set name shape: {name}"
                horizon, family, diagnostics = match.groups()
                by_family.setdefault(f"{family}{diagnostics or ''}", set()).add(horizon)

            unknown = sorted(
                family
                for family in by_family
                if family.removesuffix("-diagnostics") not in EXPECTED_HORIZONS
            )
            assert not unknown, (
                f"{consumer}: no declared horizon coverage for {unknown}. Add an "
                "EXPECTED_HORIZONS entry saying how many labels the producer fits."
            )

            for family in sorted(by_family):
                expected = EXPECTED_HORIZONS[family.removesuffix("-diagnostics")]
                assert by_family[family] == expected, (
                    f"{consumer} {parameter}: {family} is fitted at {sorted(expected)} "
                    f"but named at {sorted(by_family[family])}"
                )


def test_diagnostic_sets_are_bounded() -> None:
    # 中文说明
    # `15` 会把每张诊断数据表都放入内存并逐对计算相关性。
    #
    # 成本随诊断成员数的平方增长，因此诊断集必须从每个模型族中取一个有界子集。`06` 声明了十六项配置，`07` 声明了十五项，而每项配置又有多个检查点。如果把完整网格直接当作自身的诊断集，`15` 就无法在这张面板上运行。
    """`15` holds every diagnostic frame in memory and correlates them pairwise.

    Cost is quadratic in diagnostic members, so a diagnostic set must be a bounded subset
    of its family rather than the whole grid. `06` declares sixteen configurations and
    `07` declares fifteen at several checkpoints each; naming the full set as its own
    diagnostic set is what makes `15` unrunnable on this panel.
    """
    for stem in ("06_linear.py", "07_gbm.py", "08_tabular_dl.py"):
        declared = _literal_string_list(CASE_DIR / stem, "DIAGNOSTIC_CONFIG_NAMES")
        assert declared, f"{stem}: DIAGNOSTIC_CONFIG_NAMES is empty"
        assert len(declared) <= 3, (
            f"{stem}: {len(declared)} diagnostic configurations. `15` correlates these "
            "pairwise across every declared label; keep the subset small."
        )


# 列出策略链未命名的模型族，以及每个模型族可缺席的唯一理由。这里分别使用两个常量，因为消除条目的方式不同：待生成的集合一旦运行生成，就应删去待办条目；范围裁定导致的排除则不会由运行自动消失。若把两种情况合并，全量回测结束后清理列表时，就可能把已裁定排除的模型族重新纳入，或漏掉生产方刚刚完成的模型族。
#
# 把理由直接存入条目的值中；条目移位时，其上方的注释不会自动跟着移动。

# 只接受对研究范围作出的正式裁定。AGENTS.md 明确规定，仅因计算成本高不足以排除。按此规则排除的笔记本仍要保留正确且已提交的源代码，清除运行输出，读者仍可运行。因此下列名称从策略链中排除，但仍存在于仓库内。
EXCLUDED_BY_RULING = {
    "tsmixer": (
        "dropped by Stefan 2026-09-12, agents 30d3766bf: 60-80 h of GPU for a third "
        "deep-learning architecture on the primary label, where nlinear and lstm cost about "
        "50 between them and 08_tabular_dl already covers a third branch of the literature. "
        "11_dl_tsmixer.py stays in the repo and registers nothing."
    ),
}

# 尚未运行的生产方。若没有任何程序冻结某名称，`CandidateSet.one` 就会报错，因此一个必须在集合生成之前运行的阶段不能列出这些名称。每个条目都表示当前策略链比案例预期狭窄，因而都只是暂时的；一旦生成相应集合，该次运行就应删除条目。
PENDING_PRODUCTION: dict[str, str] = {}

# 这是 `15` 按名称打开的第三份清单。`OFFICIAL_POPULATION_NAMES` 保存的是检查点总体，因此不含预测期限，其形状为 `us-equities-{family}-checkpoints-v1`。和另外两份清单一样，应检查所涵盖的模型族：若名称无人发布，`OfficialPopulation.one` 就会报错；在此之前，它是唯一完全没人检查的消费方清单。
POPULATION_CONSUMERS = {"15_model_analysis.py": ["OFFICIAL_POPULATION_NAMES"]}

SET_NAME = re.compile(r"us-equities-fwd-ret-(\d+d)-(.+?)(-diagnostics)?-v1")
POPULATION_NAME = re.compile(r"us-equities-(.+?)-checkpoints-v1")


def _families_named(consumer: str, parameter: str, pattern: re.Pattern[str]) -> set[str]:
    # 中文说明
    # 返回某份消费方清单列出的模型族，去掉所有 `-diagnostics` 后缀。
    """The model families a consumer list names, with any `-diagnostics` suffix removed."""
    families = set()
    for name in set(_literal_string_list(CASE_DIR / consumer, parameter)) - PENDING_WEEKLY:
        match = pattern.fullmatch(name)
        assert match, f"{consumer} {parameter}: unrecognised name shape: {name}"
        families.add(match.group(2) if pattern is SET_NAME else match.group(1))
    return families


def _all_consumer_lists() -> list[tuple[str, str, re.Pattern[str]]]:
    lists = [(nb, param, SET_NAME) for nb, params in CONSUMERS.items() for param in params]
    lists += [
        (nb, param, POPULATION_NAME)
        for nb, params in POPULATION_CONSUMERS.items()
        for param in params
    ]
    return lists


def test_the_chain_names_every_family_no_declaration_excuses() -> None:
    # 中文说明
    # 消费方清单中缺席的模型族，必须说明原因。
    #
    # `test_producers_cover_every_label_the_consumers_ask_for` 仅根据*已经出现*的名称生成模型族表，完全缺席的模型族不会被检查；即使从 `16_backtest` 删除五个模型族，测试也会通过。这与本模块最初要修复的缺陷恰为相反方向的同一盲点。中间阶段运行尤其容易踩中：`16` 可以只列出碰巧已生成的集合，发布一个比预期更窄的比较，却始终不触发任何失败。
    """A family missing from a consumer list has to say why it is missing.

    `test_producers_cover_every_label_the_consumers_ask_for` builds its family table from the
    names that are PRESENT, so it says nothing about a family that is absent altogether -
    dropping five families from `16_backtest` passes it green. That is the same blind spot in
    the other direction from the one this module was written for, and it is the one an interim
    run would walk into: `16` can be narrowed to the sets that happen to exist, publish a
    narrower comparison than the case study intends, and never fail anything.
    """
    excused = set(EXCLUDED_BY_RULING) | set(PENDING_PRODUCTION)
    for consumer, parameter, pattern in _all_consumer_lists():
        missing = sorted(
            set(EXPECTED_HORIZONS) - excused - _families_named(consumer, parameter, pattern)
        )
        assert not missing, (
            f"{consumer} {parameter} names no set for {missing}. Either the family belongs in "
            "the list, or say why it is absent: EXCLUDED_BY_RULING for a scope ruling, "
            "PENDING_PRODUCTION for a producer that has not run yet."
        )


def test_an_excused_family_is_not_also_named() -> None:
    # 中文说明
    # 如果已经说明某个模型族可以缺席，却又在清单中列出它，这项豁免声明就毫无作用。
    """Excusing a family and naming it anyway is a declaration nobody reads."""
    excused = set(EXCLUDED_BY_RULING) | set(PENDING_PRODUCTION)
    for consumer, parameter, pattern in _all_consumer_lists():
        named = sorted(excused & _families_named(consumer, parameter, pattern))
        assert not named, (
            f"{consumer} {parameter} names {named}, which EXCLUDED_BY_RULING or "
            "PENDING_PRODUCTION says is absent. Remove the name or remove the entry."
        )


def test_every_producer_this_module_names_still_exists() -> None:
    # 中文说明
    # `_frozen_names` 会读取每个生产方，因此一旦文件被删除，测试就因找不到文件而失败。
    #
    # 在这里加入检查，可将测试夹具中的 `FileNotFoundError` 转为一条可读说明，明确哪本笔记本消失了、还有什么仍在引用它。
    """`_frozen_names` reads each producer, so a deleted one fails as a missing file.

    Checking it here turns `FileNotFoundError` inside a fixture into a sentence saying which
    notebook went and what still refers to it.
    """
    missing = sorted(stem for stem in PRODUCERS if not (CASE_DIR / stem).exists())
    assert not missing, f"PRODUCERS names notebooks that are not in the repo: {missing}"


def test_a_ruled_exclusion_still_describes_this_case_study(produced: set[str]) -> None:
    # 中文说明
    # 范围裁定只从策略链排除模型族，不能据此删除笔记本。
    #
    # 仓库中没有其他检查能强制保证此事。登记行将笔记本保持在 `ready` 状态，而 `register.sh check` 只把该行与 main 上的记录对照，并不检查文件是否还在。如果生产方已被删除而排除条目仍在，看起来就会像一次普通的范围排除。创建这个常量的裁定明确禁止这种状态。
    """A ruling excludes a family from the chain; it does not delete the notebook.

    Nothing else in the repo asserts that. The register row keeps the notebook at `ready`,
    and `register.sh check` compares a row against main rather than asking whether the file
    is there, so an exclusion left standing over a deleted producer would read as an
    ordinary exclusion. That state is what the ruling that created this constant forbids.
    """
    for family, reason in EXCLUDED_BY_RULING.items():
        assert reason.strip(), f"EXCLUDED_BY_RULING[{family!r}] has no reason recorded"
        assert family in EXPECTED_HORIZONS, (
            f"EXCLUDED_BY_RULING names {family!r}, which this case study has no producer for. "
            "An exclusion is a statement about a family that exists."
        )
        frozen = {name for name in produced if SET_NAME.fullmatch(name)}
        families = {SET_NAME.fullmatch(name).group(2) for name in frozen}
        assert family in families, (
            f"EXCLUDED_BY_RULING names {family!r} but no notebook in PRODUCERS freezes a "
            f"{family} set any more. A ruling excludes a family from the strategy chain and "
            "leaves the notebook in the repo, so the producer going missing is a separate "
            "change that has to be made deliberately."
        )
