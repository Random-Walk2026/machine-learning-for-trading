# 中文说明
# 预检器读取每一项 ``SUPERSEDES_*`` 声明，也读取每一条当前有效的谱系。
#
# ``scripts/check_supersedes_literals.py`` 用于在任务链排队之前，找出注册表会在写入时拒绝的声明，因为等到写入时，拟合成本早已付出。它原先只读取 ``SUPERSEDES_POPULATION`` 和 ``SUPERSEDES_CAUSAL`` 这两个名称，而且只读取值为字符串的声明。
#
# 对照已提交的代码，这两项限制都有问题。``case_studies/`` 中有 24 个不同的 ``SUPERSEDES_*`` 名称。候选集声明的值是以集合名称为键的 ``dict``，而字典不属于 ``ast.Constant``，所以无论叫什么名称，所有候选集声明都会被漏掉。2026-09-11，检查器对 ``us_equities_panel`` 报告“已声明的字面量有 0 个，过期的有 0 个”，而 ``06_linear.py`` 实际声明了两个当前有效的字面量。
#
# 代价更高的是声明缺失的情况。``us_equities_panel/06_linear`` 运行时使用了 ``SUPERSEDES_SETS = {}``，字面量检查因此没有可供分类的条目。经过 78 分钟的冷启动拟合、在 64 种配置下累计登记了 19.2 h 的拟合耗时之后，这次运行却在注册时被拒绝：``a changed candidate set named 'us-equities-fwd-ret-1d-linear-v1' must explicitly supersedes
# 454f73021f33``。因此，要让检查值回成本，就得逐一检查当前有效的版本，而不能只逐一检查字面量。
"""The pre-flight checker reads every ``SUPERSEDES_*`` declaration, and every live lineage.

``scripts/check_supersedes_literals.py`` exists to catch, before a chain is queued, a
declaration that the registry will refuse at write time - after the fit is paid for. It read
two names, ``SUPERSEDES_POPULATION`` and ``SUPERSEDES_CAUSAL``, and only string-valued ones.

Both halves of that were wrong against the committed corpus. There are 24 distinct
``SUPERSEDES_*`` names in ``case_studies/``, the candidate-set ones hold a ``dict`` keyed by
set name, and a dict is not an ``ast.Constant`` - so every candidate-set declaration was
invisible whatever it was called. On 2026-09-11 the checker reported "0 declared literal(s);
0 stale" for ``us_equities_panel`` while ``06_linear.py`` declared two live ones.

The costlier half is the declaration that is ABSENT. ``us_equities_panel/06_linear`` ran with
``SUPERSEDES_SETS = {}``, which gives a literal check nothing to classify, and was refused at
registration after 78 minutes of cold fit and 19.2 h of registered fit across 64 configs:
``a changed candidate set named 'us-equities-fwd-ret-1d-linear-v1' must explicitly supersedes
454f73021f33``. So the check that pays for itself is per live generation, not per literal.
"""

from __future__ import annotations

import importlib.util
import sqlite3
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent

_spec = importlib.util.spec_from_file_location(
    "check_supersedes_literals", REPO / "scripts" / "check_supersedes_literals.py"
)
assert _spec and _spec.loader
checker = importlib.util.module_from_spec(_spec)
sys.modules["check_supersedes_literals"] = checker
_spec.loader.exec_module(checker)

SUPERSEDES_LIVE = checker.SUPERSEDES_LIVE


def _registry(tmp_path: Path, rows: list[tuple[str, str, str | None]]) -> Path:
    # 中文说明
    # 一个仅包含检查器所读取的候选集谱系表的注册表。
    """A registry holding just the candidate-set lineage table the checker reads."""
    path = tmp_path / "case_studies" / "demo" / "run_log" / "registry.db"
    path.parent.mkdir(parents=True)
    db = sqlite3.connect(path)
    db.execute(
        "CREATE TABLE candidate_set_names (name TEXT NOT NULL, set_hash TEXT NOT NULL, "
        "supersedes_hash TEXT, created_at TEXT NOT NULL, git_commit TEXT, "
        "PRIMARY KEY (name, set_hash))"
    )
    db.executemany(
        "INSERT INTO candidate_set_names VALUES (?, ?, ?, '2026-01-01T00:00:00Z', NULL)", rows
    )
    db.commit()
    db.close()
    return path


FREEZING_NOTEBOOK = """
from case_studies.research.comparison import candidate_set_supersedes

SUPERSEDES_SETS: dict = {}

for label_name in LABELS:
    full_set_name = f"demo-{label_name}-linear-v1"
    candidate_set_supersedes(study, name=full_set_name, declared=SUPERSEDES_SETS.get(full_set_name, ""))
"""


# --- 读取声明 ----------------------------------------------------------


def test_a_dict_valued_declaration_is_read_whatever_it_is_called() -> None:
    # 中文说明
    # 旧读取器漏掉的声明形式：值不是 ast.Constant，名称也不在它识别的两个名称之中。
    """The shape the old reader dropped: not an ast.Constant, and not one of two names."""
    declared = checker._declared_literals(
        'SUPERSEDES_SETS: dict = {"a-v1": "1111"}\n'
        'SUPERSEDES_CANDIDATE_SETS: dict[str, str] = {"b-v1": "2222"}\n'
        'SUPERSEDES_COST_BACKTESTS: str = "3333"\n'
    )
    assert declared["SUPERSEDES_SETS"] == {"a-v1": "1111"}
    assert declared["SUPERSEDES_CANDIDATE_SETS"] == {"b-v1": "2222"}
    assert declared["SUPERSEDES_COST_BACKTESTS"] == "3333"


def test_a_declaration_built_at_runtime_is_skipped_not_guessed() -> None:
    # 中文说明
    # `literal_eval` 失败时，将该名称报告为缺失，不采纳只读出一部分的结果。
    """`literal_eval` fails and the name is reported absent rather than half-read."""
    assert checker._declared_literals("SUPERSEDES_SETS = {NAME: resolve(NAME)}") == {}


def test_a_dict_states_its_own_lineage_names() -> None:
    assert checker._declared_pairs({"a-v1": "1111", "b-v1": ""}) == [("a-v1", "1111")]
    assert checker._declared_pairs("3333") == [(None, "3333")]
    assert checker._declared_pairs("") == []


# --- 对声明的哈希值进行分类 ------------------------------------------------------


@pytest.mark.parametrize(
    ("declared", "status"),
    [
        # 如果哈希值指向当前版本或被当前版本取代的上一版本，`candidate_set_supersedes` 就会返回该哈希值（research/comparison.py），但 `create` 只接受当前版本的哈希值。因此第二种情况归为 `behind`：原样重跑时没有问题，但如果运行改变了集合成员，就会被拒绝。凡是会遭拒的声明，都应改用哨兵值来修复，不能直接填入当前版本的哈希值，因为下次发布时当前版本还会变。
        ("55d6", "live"),
        ("454f", "behind"),
        ("dead", "stale"),
        (SUPERSEDES_LIVE, "intent"),
    ],
)
def test_a_candidate_set_literal_is_classified_by_the_resolvers_own_rule(
    tmp_path: Path, declared: str, status: str
) -> None:
    registry = _registry(
        tmp_path, [("demo-linear-v1", "454f", None), ("demo-linear-v1", "55d6", "454f")]
    )
    findings = checker._check_lineage_literal(
        "demo", Path("06_linear.py"), registry, "SUPERSEDES_SETS", [("demo-linear-v1", declared)]
    )
    assert [f.status for f in findings] == [status]
    assert findings[0].refused_at_the_freeze == (status in ("behind", "stale"))
    if findings[0].refused_at_the_freeze:
        assert findings[0].remedy == SUPERSEDES_LIVE
        assert "55d6" in findings[0].detail


def test_a_dead_hash_is_answered_with_the_head_because_the_dict_names_the_lineage(
    tmp_path: Path,
) -> None:
    # 中文说明
    # 这里比总体的处理路径多做了一步：即使哈希值已经找不到，键仍能指出该查哪条谱系。
    #
    # `fx_pairs/14_portfolio_management.py` 声明了三个这样的哈希值。它们都来自注册表重建之前，不属于表中现存的任何谱系，但每个条目都指明了一个确有当前版本的集合，因此可以打印修复办法，而不必报告为无法解析。
    """More than the population path can do: the key says where to look when the hash is gone.

    `fx_pairs/14_portfolio_management.py` declares three of these - hashes from before a
    registry rebuild, in no lineage the table holds - and each names a set that does have a
    live head, so the repair is printable instead of being reported as unresolvable.
    """
    registry = _registry(tmp_path, [("demo-linear-v1", "77ab", None)])
    findings = checker._check_lineage_literal(
        "demo", Path("06_linear.py"), registry, "SUPERSEDES_SETS", [("demo-linear-v1", "gone")]
    )
    assert findings[0].status == "stale"
    assert findings[0].remedy == SUPERSEDES_LIVE
    assert "77ab" in findings[0].detail


# --- 缺失的声明 ----------------------------------------------------------


def test_a_live_generation_that_nothing_declares_is_reported(tmp_path: Path) -> None:
    # 中文说明
    # 这种情况会白费一次拟合。映射为空时，字面量检查没有可读的条目。
    """The half that costs a fit. An empty mapping gives a literal check nothing to read."""
    registry = _registry(tmp_path, [("demo-fwd_ret_5d-linear-v1", "e7b7", None)])
    notebook = tmp_path / "06_linear.py"
    notebook.write_text(FREEZING_NOTEBOOK)

    findings = checker._undeclared_heads("demo", registry, [notebook])

    assert [f.status for f in findings] == ["undeclared"]
    assert findings[0].label == "demo-fwd_ret_5d-linear-v1"
    assert findings[0].remedy == SUPERSEDES_LIVE
    assert "e7b7" in findings[0].detail
    # 通过 f-string 模板确定集合归属。字典未列出该集合时，只有模板能给出集合名称，因为缺失条目的名称自然不会出现在键中。
    assert findings[0].notebook == "06_linear.py"


SCALAR_SENTINEL_NOTEBOOK = """
from case_studies.research.comparison import candidate_set_supersedes

SUPERSEDES_BASELINE_CANDIDATES: str = "live"

for label_name in LABELS:
    full_set_name = f"demo-{label_name}-linear-v1"
    candidate_set_supersedes(study, name=full_set_name, declared=SUPERSEDES_BASELINE_CANDIDATES)
"""


def test_a_scalar_sentinel_is_reported_as_unplaceable_not_as_absent(tmp_path: Path) -> None:
    # 中文说明
    # 标量 `"live"` 表达了意图，却没有指明名称。把它解读为已覆盖，或解读为没有声明，都不正确。
    #
    # `sp500_options/13_portfolio_management` 通过三个标量参数声明候选集，没有使用映射。这种声明既不是名称也不是哈希值，单凭它无法确定覆盖范围。笔记本中的哪个标量与哪个集合的 `name=` 一起传入，要看调用处。
    #
    # 若将其视为已覆盖，就会漏掉这项检查专门要捕捉的高成本情形，即拟合结束后才在冻结时遭拒。而笔记本明明有声明，报告却写“本案例研究中没有任何 SUPERSEDES_* 声明指明它的名称或哈希值”，也不符合事实。因此仍要报告当前版本，并在报告中说明实际找到了什么。
    """A scalar `"live"` states intent without stating a name, and both readings are wrong.

    `sp500_options/13_portfolio_management` declares its candidate sets through three scalar
    parameters rather than a mapping. Such a declaration is neither a name nor a hash, so
    coverage cannot be resolved from it: which of a notebook's scalars is passed with which
    set's `name=` is decided at the call site.

    Treating it as coverage would let the case this check exists for through - the expensive
    one, refused at the freeze after the fit. Reporting "no SUPERSEDES_* declaration in this
    case study names it or its hash" is simply false when the notebook declares one. So the
    head is still reported and the report says what was found.
    """
    registry = _registry(tmp_path, [("demo-fwd_ret_5d-linear-v1", "e7b7", None)])
    notebook = tmp_path / "13_portfolio_management.py"
    notebook.write_text(SCALAR_SENTINEL_NOTEBOOK)

    findings = checker._undeclared_heads("demo", registry, [notebook])

    assert [f.status for f in findings] == ["undeclared"]
    assert "SUPERSEDES_BASELINE_CANDIDATES" in findings[0].detail
    assert "cannot be read here" in findings[0].detail
    assert "no SUPERSEDES_* declaration" not in findings[0].detail


def test_a_mapping_entry_naming_the_sentinel_is_coverage(tmp_path: Path) -> None:
    # 中文说明
    # 这是上一个测试的对照情形：键本身就是集合名称，无须推断。
    """The control for the test above: a key IS the name, so nothing has to be inferred."""
    registry = _registry(tmp_path, [("demo-fwd_ret_5d-linear-v1", "e7b7", None)])
    notebook = tmp_path / "06_linear.py"
    notebook.write_text(
        FREEZING_NOTEBOOK.replace(
            "SUPERSEDES_SETS: dict = {}",
            'SUPERSEDES_SETS: dict = {"demo-fwd_ret_5d-linear-v1": "live"}',
        )
    )

    assert checker._undeclared_heads("demo", registry, [notebook]) == []


def test_a_name_with_no_generation_is_not_reported(tmp_path: Path) -> None:
    # 中文说明
    # 这是边界情形。在有版本可供取代之前，不作任何声明才是正确的。
    #
    # `create` 会拒绝声称要取代已有版本的首个版本。因此，如果规则仅以名称是否出现在源码中为依据，就会把 06_linear 原本正确的那次运行判为失败。
    """The boundary. Declaring nothing is CORRECT until a generation exists to supersede.

    `create` refuses a first version that claims to replace one, so a rule keyed on the name
    appearing in source would have failed 06_linear on the run where it was right.
    """
    registry = _registry(tmp_path, [("demo-fwd_ret_1d-linear-v1", "454f", None)])
    notebook = tmp_path / "06_linear.py"
    notebook.write_text(FREEZING_NOTEBOOK)

    reported = {f.label for f in checker._undeclared_heads("demo", registry, [notebook])}
    assert reported == {"demo-fwd_ret_1d-linear-v1"}
    assert "demo-fwd_ret_5d-linear-v1" not in reported


def test_a_declared_generation_is_not_reported(tmp_path: Path) -> None:
    registry = _registry(tmp_path, [("demo-fwd_ret_5d-linear-v1", "e7b7", None)])
    notebook = tmp_path / "06_linear.py"
    notebook.write_text(
        FREEZING_NOTEBOOK.replace(
            "SUPERSEDES_SETS: dict = {}",
            'SUPERSEDES_SETS: dict = {"demo-fwd_ret_5d-linear-v1": "e7b7"}',
        )
    )
    assert checker._undeclared_heads("demo", registry, [notebook]) == []


def test_a_string_declaration_covers_its_lineage_by_hash(tmp_path: Path) -> None:
    # 中文说明
    # 字符串没有指明集合名称，只能根据其中的哈希值确定它属于哪条谱系，这正是此处以哈希值为依据的原因。
    """A string names no set, so only its hash can place it - the reason this keys on hashes."""
    registry = _registry(tmp_path, [("demo-fwd_ret_5d-linear-v1", "e7b7", None)])
    notebook = tmp_path / "06_linear.py"
    notebook.write_text(FREEZING_NOTEBOOK + '\nSUPERSEDES_CANDIDATES: str = "e7b7"\n')
    assert checker._undeclared_heads("demo", registry, [notebook]) == []


def test_a_notebook_that_only_reads_a_set_is_not_named_as_its_owner(tmp_path: Path) -> None:
    # 中文说明
    # 只读方取得当时生效的版本，不取代任何版本。
    """A reader is handed whatever generation is in force and supersedes nothing."""
    registry = _registry(tmp_path, [("demo-fwd_ret_5d-linear-v1", "e7b7", None)])
    reader = tmp_path / "19_strategy_analysis.py"
    reader.write_text('x = CandidateSet.one(study, name=f"demo-{label}-linear-v1")\n')

    findings = checker._undeclared_heads("demo", registry, [reader])

    assert [f.status for f in findings] == ["undeclared"]
    assert findings[0].notebook == "-"
    assert "no notebook states this name as a readable template" in findings[0].detail


# --- 退化的模板 ----------------------------------------------------------


def test_a_template_with_no_literal_text_is_dropped() -> None:
    # 中文说明
    # `f"{a}-{b}"` 会变成 `%-%`，导致整个注册表都被归到同一个笔记本名下。
    """`f"{a}-{b}"` becomes `%-%` and would attribute the whole registry to one notebook."""
    assert checker._freeze_templates('x = f"{a}-{b}"') == set()
    assert checker._freeze_templates('x = f"{a}-linear-v1"') == set()
    assert checker._freeze_templates('x = f"demo-{a}-linear-v1"') == {"demo-%-linear-v1"}
