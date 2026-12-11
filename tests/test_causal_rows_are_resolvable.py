# 中文说明
# 一条读取方无法解析的因果分析记录，比没有记录更糟。
#
# `current_causal_identities` 会跳过规格中未包含当前标识版本的所有记录。
# `CausalResult.one` 解析的是筛选后得到的集合，双标识检查
# 也以这个集合为依据。缺少该版本的记录虽然已注册并留在表中，却无法回答任何查询。
#
# 写入因果分析记录有两条路径。`resolve_causal_request` 会生成带有版本信息的 `ml4t.resolved-spec/v1`
# 载荷。`case_studies/utils/causal.py` 中的轻量封装函数 `register_causal_run`
# 不生成这种载荷，也无法让它直接使用该版本，因为没有这种载荷时，`project_training_identity`
# 会拒绝版本 3。因此，只要笔记本调用了 `register_causal_run`，
# 无论传入的结果叫什么，它注册的记录对所有读取方都不可见。
#
# 2026-08-25 对各案例注册库的核查结果如下：crypto 有 2/2 条记录可见，cme 有 6/6 条，fx 有
# 3/3 条，均由解析器写入。us_firm_characteristics 有 0/3 条可见，其记录均由封装函数写入。
# etfs 唯一的一条记录由封装函数写入，其笔记本随后已完成转换，因此
# 下次运行时会注册一条可解析的记录。nasdaq100_microstructure 当时尚未注册任何记录，
# 若按当时的代码首次运行，就会注册一条不可见的记录。sp500_equity_option_analytics 于
# 2026-08-26 通过封装函数注册了一条记录，又于 2026-08-31 通过解析器写入了替代记录。
# 封装函数写入的旧记录仍滞留在表中，未被标记为已取代，因为读取方无法解析的记录
# 无法被指定为前序记录。
#
# nasdaq100_microstructure 于 2026-09-02 从名单中移除，当时它还没有注册过任何
# 因果分析记录。因此，它是唯一一个从未产生过不可见记录的案例，无须保留这种
# 滞留记录。转换也改变了估计所用的数据量：此前笔记本手动将上限设为 50,000 行，
# 现在则使用解析器接纳的全部 12,099,438 行。
#
# sp500_options 于 2026-08-27 从名单中移除。上文曾说它在改用封装函数，
# 但已提交的笔记本从来没有这样做过。`10_causal_dml` 使用
# `study.causal(...).resolve().run()`，没有任何地方调用 `register_causal_run`，所以
# 它在被列入名单时就已完成转换。它注册的两条记录均由解析器写入，
# 两条都可见。
#
# 这项检查识别的是 `register_causal_run`，不依赖特定的调用写法。
# 早期版本匹配的是字面文本 `results = run_dml_analysis(`。笔记本只要把结果赋给其他变量，
# 或直接在表达式中拟合、只单独调用注册函数，就能绕过检查，写出
# 这项测试旨在防止的那种记录。
"""A causal row a reader cannot resolve is worse than no causal row.

`current_causal_identities` skips any row whose spec does not carry the current identity
version, and that set is what `CausalResult.one` resolves and what the two-identities check
is computed from. A row without it is registered, sits in the table, and answers nothing.

Two paths write causal rows. `resolve_causal_request` produces an `ml4t.resolved-spec/v1`
payload carrying the version; the thin wrapper `register_causal_run` in
`case_studies/utils/causal.py` does not, and cannot be made to - `project_training_identity`
refuses version 3 without that payload. So a notebook that reaches `register_causal_run`
registers something no reader sees, whatever it names the result it passes in.

Measured against the fleet registries on 2026-08-25: crypto 2/2 rows visible, cme 6/6, fx
3/3, all written by the resolver. us_firm_characteristics 0/3, written by the wrapper;
etfs' one row was written by the wrapper and its notebook has since been converted, so its
next run registers a resolvable one. nasdaq100_microstructure has registered nothing yet and
would register an invisible row on its first run. sp500_equity_option_analytics registered
one through the wrapper on 2026-08-26 and replaced it through the resolver on 2026-08-31;
the wrapper row is still in its table, stranded rather than superseded, because a row no
reader resolves cannot be named as a predecessor.

nasdaq100_microstructure came off the list on 2026-09-02, before it had ever registered a
causal row - so it is the one case study that never had an invisible row to strand rather
than one living with one. Converting it also takes its estimate from the 50,000-row cap
the notebook applied by hand to the 12,099,438 rows the resolver admits.

sp500_options came off the list on 2026-08-27. The note above had it moving to the wrapper,
which was never true of the committed notebook: `10_causal_dml` goes through
`study.causal(...).resolve().run()` and reaches `register_causal_run` nowhere, so it was
already converted when it was listed. Its two registered rows are both resolver-written and
both visible.

The guard keys on `register_causal_run` rather than on any particular call spelling. An
earlier version matched the literal `results = run_dml_analysis(`, which a notebook slips
past by assigning to another name or by fitting inline and only registering - exactly the
row this test exists to prevent.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent

# 这些笔记本仍在自行构建规格，尚未使用 `resolve_causal_request`。
# 笔记本完成转换后应删除对应条目。若已转换的笔记本
# 仍列在这里，下面的测试就会失败。
# 自 nasdaq100_microstructure/12 完成转换以来，名单一直为空。这意味着整个笔记本集合中
# 已没有任何笔记本能写入无法解析的因果分析记录。因此，下面的检查现在用于
# 防止笔记本重新使用封装函数，已无须跟踪迁移进度。
UNCONVERTED: set[str] = set()

WRAPPER = "register_causal_run"


def _reaches_the_wrapper(source: str) -> bool:
    # 中文说明
    # 如果此模块导入或调用了不带版本信息的注册封装函数，则返回 True。
    #
    # 两种写法都算。这五个笔记本使用的是从 `case_studies.utils.causal`
    # 导入函数的写法。通过属性调用（`causal.register_causal_run(...)`）也能调用同一个
    # 函数，无须在导入语句中写出函数名。使用 `import ... as` 指定别名也会被检测到，因为
    # `alias.name` 保存的是导入时的原名，而非绑定的别名。
    """True when this module imports or calls the unversioned registration wrapper.

    Both spellings count. An import from `case_studies.utils.causal` is the one the five
    notebooks use; an attribute call (`causal.register_causal_run(...)`) reaches the same
    function without an import naming it. An `import ... as` alias is still caught, because
    `alias.name` is what was imported, not what it was bound to.
    """
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if (node.module or "").endswith("causal") and any(
                alias.name == WRAPPER for alias in node.names
            ):
                return True
        elif isinstance(node, ast.Call):
            func = node.func
            name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
            if name == WRAPPER:
                return True
    return False


def _direct_callers(root: Path) -> set[str]:
    # 中文说明
    # `root` 下所有导入或调用该封装函数的带编号案例研究笔记本。
    """Every numbered case-study notebook under `root` that reaches the wrapper."""
    return {
        p.relative_to(root).as_posix()
        for p in sorted(root.glob("case_studies/*/[0-9]*.py"))
        if _reaches_the_wrapper(p.read_text(encoding="utf-8"))
    }


def _unlisted(root: Path, allowlist: set[str]) -> set[str]:
    return _direct_callers(root) - allowlist


def _stale(root: Path, allowlist: set[str]) -> set[str]:
    return allowlist - _direct_callers(root)


def test_no_new_notebook_registers_an_unresolvable_causal_row() -> None:
    new = _unlisted(REPO, UNCONVERTED)
    assert not new, (
        f"{sorted(new)} reach register_causal_run, so the rows they register carry no "
        "identity version and no reader resolves them. Route the notebook through "
        "resolve_causal_request / run_resolved_causal_request, as crypto_perps_funding, "
        "cme_futures and fx_pairs do."
    )


def test_a_converted_notebook_comes_off_the_list() -> None:
    stale = _stale(REPO, UNCONVERTED)
    assert not stale, f"these no longer reach the wrapper and should be removed: {sorted(stale)}"


def _write(root: Path, rel: str, source: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")


CONVERTED = """
from case_studies.utils.causal import resolve_causal_request, run_resolved_causal_request

result = run_resolved_causal_request(study, resolve_causal_request(study, request))
"""

# 先前的正则表达式漏掉了这种写法：结果变量不叫 `results`，
# 注册函数也是单独调用的，其返回值没有赋给变量。
OFFENDER = """
from case_studies.utils.causal import register_causal_run, run_dml_analysis

outcome = run_dml_analysis(frame, treatment="t", outcome="y")
register_causal_run("some_case_study", outcome, notebook="06_causal")
"""


@pytest.fixture
def fleet(tmp_path: Path) -> Path:
    # 中文说明
    # 一个微型仓库，含两个笔记本，一个已完成转换，另一个调用封装函数。
    """A miniature repo: one converted notebook, one wrapper caller."""
    _write(tmp_path, "case_studies/converted_study/11_causal_dml.py", CONVERTED)
    _write(tmp_path, "case_studies/legacy_study/12_causal_dml.py", OFFENDER)
    return tmp_path


def test_the_guard_passes_when_the_allowlist_describes_the_tree(fleet: Path) -> None:
    allowlist = {"case_studies/legacy_study/12_causal_dml.py"}
    assert not _unlisted(fleet, allowlist)
    assert not _stale(fleet, allowlist)


def test_a_new_offender_fails_the_guard(fleet: Path) -> None:
    # 中文说明
    # 第六个违规笔记本：它未被列入允许名单，使用的正是正则表达式漏掉的写法。
    """The sixth offender: a notebook nobody allowlisted, in the spelling the regex missed."""
    _write(fleet, "case_studies/new_study/09_causal_dml.py", OFFENDER)
    allowlist = {"case_studies/legacy_study/12_causal_dml.py"}
    assert _unlisted(fleet, allowlist) == {"case_studies/new_study/09_causal_dml.py"}


def test_an_offender_reaching_the_wrapper_by_attribute_fails_the_guard(fleet: Path) -> None:
    _write(
        fleet,
        "case_studies/new_study/09_causal_dml.py",
        "from case_studies.utils import causal\n\ncausal.register_causal_run('x', {})\n",
    )
    assert _unlisted(fleet, set()) >= {"case_studies/new_study/09_causal_dml.py"}


def test_a_stale_allowlist_entry_fails_the_guard(fleet: Path) -> None:
    # 中文说明
    # 笔记本完成转换后若仍留在名单上，检查就必须失败，否则名单永远不会缩短。
    """Converting a notebook and leaving it on the list has to fail, or the list never shrinks."""
    _write(fleet, "case_studies/legacy_study/12_causal_dml.py", CONVERTED)
    allowlist = {"case_studies/legacy_study/12_causal_dml.py"}
    assert _stale(fleet, allowlist) == allowlist


def test_a_resolver_routed_notebook_is_not_flagged(fleet: Path) -> None:
    assert "case_studies/converted_study/11_causal_dml.py" not in _direct_callers(fleet)
