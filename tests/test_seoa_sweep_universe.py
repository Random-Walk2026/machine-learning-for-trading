# 中文说明
# seoa 的 CI 标的池必须能运行案例声明的整个参数网格，而且验证这一点的检查不能受 papermill 参数控制。
#
# `cs-sp500_equity_option_analytics` 显示通过，`14_backtest` 却没有扫描任何参数组合。这是两个参数共同造成的。`MAX_SYMBOLS: 3` 使所有已声明的 `k` 值都不可行，因此 `get_entry_schemes_for` 返回 `[]`，实际扫描的网格为 `6 predictions x 0 schemes`。`TOP_K: 1` 使程序进入 `if TOP_K:` 分支，而可行性检查位于这一条件判断的另一分支，所以没有任何提示。下游分析随后汇总了夹具中已有的 52 次回测，而这项作业显示通过，正是据以宣布案例完成的七项条件之一。
#
# 测试锁定了两项要求，因为只满足其中一项仍可能发生同样的故障：标的池必须能运行整个网格，而且任何参数都不能绕过可行性检查。
"""The seoa CI universe must realize the grid the case study declares, and the check that
says so must not sit behind a papermill parameter.

`cs-sp500_equity_option_analytics` was green while `14_backtest` swept nothing. Two
parameters did it between them. `MAX_SYMBOLS: 3` left no declared `k` realizable, so
`get_entry_schemes_for` returned `[]` and the sweep ran a `6 predictions x 0 schemes`
grid. `TOP_K: 1` took the `if TOP_K:` branch, which is where the feasibility check lived,
so nothing said so. The analysis downstream then summarised 52 backtests the fixture
already shipped, and the job's green tick was one of the seven conditions the case study
was declared complete against.

Both halves are pinned, because either alone leaves the failure reachable: a universe that
realizes the grid, and a check that no parameter can route around.
"""

from __future__ import annotations

import ast
from pathlib import Path

import yaml

from case_studies.utils.sweep_config import get_entry_schemes_for, get_top_k_values_for, load_sweep
from tests.pm_helpers import invocations_for

CASE_STUDY = "sp500_equity_option_analytics"
REPO_ROOT = Path(__file__).parent.parent
NOTEBOOK = REPO_ROOT / "case_studies" / CASE_STUDY / "14_backtest.py"
SWEEPING_NOTEBOOK = f"case_studies/{CASE_STUDY}/14_backtest"
# seoa 没有声明 `backtest.long_short`，`get_backtest_config` 将其解析为 False。
LONG_SHORT = False


def _max_symbols() -> int:
    # 中文说明
    # 参数扫描笔记本每次运行时获得的标的池。
    #
    # 通过 `invocations_for` 读取，而不直接从 `parameters` 块读取。现在，笔记本会针对每个已声明的标签各运行一次。只有各次运行的标的数量上限相同，本文件要检验的问题——CI 标的池能否运行整个网格——对每个标签才是同一个问题。断言这些上限相等，才能用一个数表示它们。
    """The universe every run of the sweeping notebook is given.

    Read through `invocations_for` rather than off a `parameters` block: the notebook
    runs once per declared label now, and this file's question - can the CI universe
    realize the grid - is the same for each of them only while they agree. Asserting
    that they do is what keeps this a single number.
    """
    overrides = yaml.safe_load((REPO_ROOT / "tests" / "overrides.yaml").read_text())
    caps = {
        run.parameters["MAX_SYMBOLS"]
        for run in invocations_for(overrides[SWEEPING_NOTEBOOK], key=SWEEPING_NOTEBOOK)
    }
    assert len(caps) == 1, f"{SWEEPING_NOTEBOOK}: runs disagree on MAX_SYMBOLS: {sorted(caps)}"
    return caps.pop()


def _declared_labels() -> list[str]:
    return sorted(load_sweep(CASE_STUDY).get("top_k_grid") or {})


def test_the_ci_universe_realizes_every_declared_concentration():
    # 中文说明
    # 不能只满足一种配置。标的池如果只支持 `ew_top5`，仍然只能运行三分之一的网格。
    #
    # 在 `MAX_SYMBOLS: 3` 时测试会失败（没有可行方案），取值为 6 时也会失败（三种方案中只有一种可行）。
    """Not just one. A universe admitting `ew_top5` alone still runs a third of the grid.

    Fails at `MAX_SYMBOLS: 3` (no scheme at all) and at 6 (one of three).
    """
    max_symbols = _max_symbols()
    grid = load_sweep(CASE_STUDY)["top_k_grid"]
    shortfalls = {}
    for label in _declared_labels():
        declared = [int(k) for k in grid[label]]
        realized = get_top_k_values_for(CASE_STUDY, label, max_symbols)
        missing = sorted(set(declared) - set(int(k) for k in realized))
        if missing:
            shortfalls[label] = missing
    assert not shortfalls, (
        f"MAX_SYMBOLS={max_symbols} cannot realize every declared k: {shortfalls}. "
        f"The fixture would assert a grid it does not run."
    )


def test_every_declared_label_admits_an_entry_scheme():
    max_symbols = _max_symbols()
    starved = [
        label
        for label in _declared_labels()
        if not get_entry_schemes_for(CASE_STUDY, label, max_symbols, long_short=LONG_SHORT)
    ]
    assert not starved, f"MAX_SYMBOLS={max_symbols} leaves no entry scheme for {starved}"


def test_a_universe_below_the_smallest_declared_k_realizes_nothing():
    # 中文说明
    # 前提是，筛选确实会使网格变空，因此上面的测试有可能失败。
    """The premise: the filter is what empties the grid, so the test above can fail."""
    label = _declared_labels()[0]
    smallest = min(int(k) for k in load_sweep(CASE_STUDY)["top_k_grid"][label])
    assert get_entry_schemes_for(CASE_STUDY, label, smallest, long_short=LONG_SHORT) == []
    assert get_entry_schemes_for(CASE_STUDY, label, smallest + 1, long_short=LONG_SHORT) != []


def test_the_feasibility_check_is_not_behind_a_parameter():
    # 中文说明
    # 如果网格不可行，`get_top_k_values_for` 就会抛出异常，因此调用它本身就是在做检查。
    #
    # 此前，这个调用位于 `if TOP_K:` 的 `else` 分支中，因此传入 TOP_K 既会跳过它原本要提供的默认值，也会跳过检查。该测试在修复前的笔记本上会失败。
    """`get_top_k_values_for` raises on an unrealizable grid, so calling it IS the check.

    It used to sit in the `else` of `if TOP_K:`, which meant supplying TOP_K skipped the
    check as well as the default it was there to provide. Fails on the pre-fix notebook.
    """
    tree = ast.parse(NOTEBOOK.read_text())

    calls_under_parameter_branch = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.If):
            continue
        names = {n.id for n in ast.walk(node.test) if isinstance(n, ast.Name)}
        if "TOP_K" not in names:
            continue
        for inner in ast.walk(node):
            if (
                isinstance(inner, ast.Call)
                and isinstance(inner.func, ast.Name)
                and inner.func.id == "get_top_k_values_for"
            ):
                calls_under_parameter_branch.append(node.lineno)

    assert not calls_under_parameter_branch, (
        f"{NOTEBOOK.name} calls get_top_k_values_for inside a branch on TOP_K "
        f"(line {calls_under_parameter_branch}). Supplying TOP_K then skips the "
        f"feasibility check, which is how an empty sweep grid stayed silent."
    )

    called_somewhere = any(
        isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "get_top_k_values_for"
        for n in ast.walk(tree)
    )
    assert called_somewhere, f"{NOTEBOOK.name} never calls get_top_k_values_for at all"
