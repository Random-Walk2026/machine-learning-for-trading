# 中文说明
# 每个风险叠加层笔记本都必须采用启动器传入的宽度。
#
# 本测试与 `test_allocation_width_is_overridable.py` 对应，检查的是后一个阶段。此前缺少这项测试，
# 因此它所检查的实现差异在阶段 06 重建后仍然存在。每个案例研究都声明了
# `backtest.sweep.top_n_predictions.risk_overlay: 1`，所以发布版本的设计是每个标签选一个
# 父配置，各笔记本选取的数量也都一致。但这个数量的来源并不一致。四个笔记本
# 通过 `TOP_N_COMBOS` 读取声明值。`cme_futures`、`crypto_perps_funding` 和
# `fx_pairs` 则把同一个 1 写死在选择逻辑中，分别使用 `rank_by_validation_sharpe(...)[0]`、
# `CandidateSet.one(...).best_validation_sharpe()`、`min(eligible, key=...)`。
# `us_equities_panel` 虽读取了声明值，却没有绑定参数。用更大的宽度启动时，
# 这四个笔记本的退出码均为 0，登记的仍是按声明宽度生成的那些行，只打印了一行提示
# `Passed unknown parameter: TOP_N_COMBOS`。这一情况于 2026-09-20 测得。此前的周末扫描中，
# 风险阶段各任务报告的宽度为 999，实际运行宽度却是 1。
#
# 本测试出于相同的原因沿用配置阶段测试的三项断言，并额外加入一项，专门检查
# 本阶段出现的故障：笔记本读取了声明的宽度，但传入的覆盖值
# 没有作用到这条语句。
#
# `sp500_options` 可获豁免，是否符合条件可以直接判定，无需按名单放行：它
# 既未声明头寸级风控措施，也未声明投资组合级风控措施，因此其风险管理笔记本
# 不登记任何结果，也就没有需要由宽度决定大小的网格。一旦这个条件不再成立，
# `test_the_exemption_is_earned` 就会失败。这项阴性对照确保豁免始终有据可依。
"""Every risk-overlay notebook has to honour a width the launcher passes.

The sibling of `test_allocation_width_is_overridable.py`, one stage later, and its absence is
why the divergence it checks survived the stage-06 rebuild. Every case study declares
`backtest.sweep.top_n_predictions.risk_overlay: 1`, so one parent per label is the shipped
design and the notebooks agreed on the answer. They did not agree on where it came from. Four
read the declaration through `TOP_N_COMBOS`; `cme_futures`, `crypto_perps_funding` and
`fx_pairs` spelled the same 1 as a literal - `rank_by_validation_sharpe(...)[0]`,
`CandidateSet.one(...).best_validation_sharpe()`, `min(eligible, key=...)` - and
`us_equities_panel` read the declaration but bound no parameter. A launch at a wider width
exited 0 on all four, registered the rows the declared width produces, and printed one advisory
`Passed unknown parameter: TOP_N_COMBOS` line. Measured 2026-09-20, after a weekend sweep whose
risk lanes ran at width 1 while reporting 999.

The assertions are the allocation test's three, for the same reasons, plus the one that names
this stage's own failure: a notebook that reads the declared width without the override
reaching that statement.

`sp500_options` is exempt, and the exemption is decidable rather than a name in a list: it
declares no position-level and no portfolio-level risk controls, so its risk notebook registers
nothing and there is no grid for a width to size. `test_the_exemption_is_earned` fails if that
stops being true, which is the negative control that keeps the exemption honest.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from case_studies.utils.sweep_config import (
    get_portfolio_risk_controls,
    get_position_risk_controls,
    get_top_n_predictions,
)
from tests.pm_helpers import (
    PARAMETERS_CELL_MARKER,
    _papermill_visible,
    _percent_cell_bounds,
    parameters_cell_names,
)

CASE_STUDIES = Path(__file__).resolve().parents[1] / "case_studies"
WIDTH_PARAMETER = "TOP_N_COMBOS"
DECLARED_WIDTH_HELPER = "get_top_n_predictions"


def _declares_no_controls(case_study: str) -> bool:
    return not get_position_risk_controls(case_study) and not get_portfolio_risk_controls(
        case_study
    )


def _risk_notebooks() -> list[Path]:
    return sorted(
        path
        for path in CASE_STUDIES.glob("*/*_risk_management.py")
        if not _declares_no_controls(path.parent.name)
    )


def _parameter_cell_spans(source: str) -> list[tuple[int, int]]:
    return [
        (lo, hi)
        for header, lo, hi in _percent_cell_bounds(source)
        if PARAMETERS_CELL_MARKER in header
    ]


def _depends_on_the_override(tree: ast.Module, call: ast.Call) -> bool:
    # 中文说明
    # `TOP_N_COMBOS` 是否作用于读取声明宽度的语句。
    """Whether `TOP_N_COMBOS` reaches the statement that reads the declared width."""
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            child.parent = node  # type: ignore[attr-defined]

    def mentions(node: ast.AST | None) -> bool:
        return node is not None and any(
            isinstance(name, ast.Name) and name.id == WIDTH_PARAMETER for name in ast.walk(node)
        )

    current: ast.AST | None = call
    while current is not None:
        if isinstance(current, ast.If) and mentions(current.test):
            return True
        if isinstance(current, (ast.Assign, ast.AnnAssign)) and mentions(current.value):
            return True
        if isinstance(current, ast.IfExp) and mentions(current.test):
            return True
        current = getattr(current, "parent", None)
    return False


def test_every_case_study_has_a_risk_notebook_to_check() -> None:
    # 中文说明
    # 以下检查都针对 glob 匹配到的文件，因此匹配结果为空时，所有检查都会直接通过。
    """The glob is the subject of everything below, so an empty one would pass it all."""
    found = {path.parent.name for path in CASE_STUDIES.glob("*/*_risk_management.py")}
    expected = {path.name for path in CASE_STUDIES.iterdir() if (path / "config").is_dir()}
    assert found == expected, f"risk notebooks missing for {sorted(expected - found)}"


def test_the_exemption_is_earned() -> None:
    # 中文说明
    # 只有在 `sp500_options` 完全没有声明风控措施时，上述检查才会跳过它。
    """`sp500_options` is skipped above only while it declares no risk controls at all."""
    exempt = {
        path.parent.name
        for path in CASE_STUDIES.glob("*/*_risk_management.py")
        if _declares_no_controls(path.parent.name)
    }
    assert exempt == {"sp500_options"}, (
        f"the set of case studies declaring no risk controls moved to {sorted(exempt)}; a new "
        "member needs its own reasoning and a departing one needs the width parameter"
    )
    assert get_top_n_predictions("sp500_options", "risk_overlay") >= 1, (
        "sp500_options still declares a risk_overlay width, so the declaration and the empty "
        "control set disagree about whether this stage sweeps anything"
    )


def test_every_case_study_declares_one_parent_per_label() -> None:
    # 中文说明
    # 这是发布版本采用的宽度，正因如此，笔记本中写死的 `1` 无法从结果中察觉。
    """The shipped width, which is what makes a literal `1` in a notebook invisible."""
    declared = {
        path.parent.name: get_top_n_predictions(path.parent.name, "risk_overlay")
        for path in CASE_STUDIES.glob("*/*_risk_management.py")
    }
    assert set(declared.values()) == {1}, (
        f"the declared risk-overlay widths are no longer uniform: {declared}. That is allowed, "
        "but this test's premise - that a hardcoded 1 agrees with every declaration and so "
        "cannot be caught by comparing results - no longer holds."
    )


@pytest.mark.parametrize("notebook", _risk_notebooks(), ids=lambda p: f"{p.parent.name}/{p.stem}")
def test_the_parameters_cell_binds_the_width(notebook: Path) -> None:
    assert WIDTH_PARAMETER in parameters_cell_names(notebook), (
        f"{notebook.parent.name}/{notebook.name} does not bind {WIDTH_PARAMETER} in its "
        "parameters cell, so papermill drops an override and the overlay grid sits on the "
        "number setup.yaml declares while the run exits 0"
    )


@pytest.mark.parametrize("notebook", _risk_notebooks(), ids=lambda p: f"{p.parent.name}/{p.stem}")
def test_papermill_can_see_the_width(notebook: Path) -> None:
    # 中文说明
    # 这样，`Passed unknown parameter` 就只提示真正未知的参数，不会对实际已生效的参数名误报。
    """So `Passed unknown parameter` stays a true signal, not one fired on a honoured name."""
    assert notebook.with_suffix(".ipynb").exists(), f"{notebook} has no paired notebook"
    visible = _papermill_visible(notebook)
    assert visible is not None, (
        f"papermill could not inspect {notebook.with_suffix('.ipynb').name} at all, which is a "
        "malformed or unreadable notebook rather than a missing parameter"
    )
    assert WIDTH_PARAMETER in visible, (
        f"papermill's inspector cannot see {WIDTH_PARAMETER} in {notebook.parent.name}/"
        f"{notebook.name}; it splits the parameters cell on '=' line by line, so a PEP 604 "
        "annotation or a trailing comment containing '=' hides a name that is bound in plain "
        "Python, and every run that passes the width is told it was unknown"
    )


@pytest.mark.parametrize("notebook", _risk_notebooks(), ids=lambda p: f"{p.parent.name}/{p.stem}")
def test_the_declared_width_is_only_a_fallback(notebook: Path) -> None:
    source = notebook.read_text(encoding="utf-8")
    spans = _parameter_cell_spans(source)
    assert spans, f"{notebook} has no parameters cell"
    tree = ast.parse(source, filename=str(notebook))
    reads_outside_the_cell = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Name)
        and node.id == WIDTH_PARAMETER
        and isinstance(node.ctx, ast.Load)
        and not any(lo <= node.lineno <= hi for lo, hi in spans)
    ]
    assert reads_outside_the_cell, (
        f"{notebook.parent.name}/{notebook.name} binds {WIDTH_PARAMETER} and never reads it, "
        "so an override is accepted and discarded"
    )
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == DECLARED_WIDTH_HELPER
    ]
    assert calls, f"{notebook} never reads the declared width, so nothing sets a default"
    for call in calls:
        assert _depends_on_the_override(tree, call), (
            f"{notebook.parent.name}/{notebook.name} reads the declared width at line "
            f"{call.lineno} without {WIDTH_PARAMETER} reaching that statement, so an override "
            "is accepted and the overlay grid sits on the declared number"
        )
