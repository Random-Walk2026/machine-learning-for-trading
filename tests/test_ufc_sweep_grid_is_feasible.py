# 中文说明
# us_firm_characteristics 的参数扫描必须有可扫描的方案，读取程序也必须能处理
# 查不到任何结果的情况。
#
# 从 #828 到 #847，`main` 上的 `cs-us_firm_characteristics` 检查一直未通过。四个笔记本
# 运行失败，报错提到了一个 polars 数据类型和两个缺失的上游结果，
# 但都没有指出真正的缺陷。`11_backtest` 中的参数扫描一直在运行一个
# `19 predictions x 0 schemes` 网格：`get_entry_schemes_for` 会剔除当前横截面无法满足的每个已声明的 `k` 值，
# CI 的标的池中只有五个标的，而 `backtest.sweep.top_k_grid` 中的每个取值
# 都至少需要十个标的。因此，扫描耗时零秒，报告零次失败，却没有注册任何结果；
# 后续各节读取的注册表中，从未写入过这次运行的结果。
#
# 这里验证两项条件，因为只验证其中任意一项，仍有可能出现上述故障。
"""The us_firm_characteristics sweep must have something to sweep, and its reader must
survive finding nothing.

`cs-us_firm_characteristics` was red on `main` from #828 until #847. Four notebooks
failed, and the reported errors named a polars dtype and two missing upstream results,
none of which was the defect. The sweep in `11_backtest` had been running a
`19 predictions x 0 schemes` grid: `get_entry_schemes_for` drops every declared `k` that
the cross-section cannot realize, the CI universe was five symbols, and every member of
`backtest.sweep.top_k_grid` needs at least ten. The sweep therefore registered nothing,
in zero seconds, reporting zero failures, and each later section read a registry that run
had never written to.

Two things are pinned here, because either one alone leaves the failure reachable.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import polars as pl
import pytest
import yaml

from case_studies.utils.backtest_explorer import BacktestExplorer
from case_studies.utils.registry.store import _open_registry
from case_studies.utils.sweep_config import get_entry_schemes_for, load_sweep
from tests.pm_helpers import invocations_for

CASE_STUDY = "us_firm_characteristics"
REPO_ROOT = Path(__file__).parent.parent
SWEEPING_NOTEBOOK = f"case_studies/{CASE_STUDY}/11_backtest"


def _overrides() -> dict:
    return yaml.safe_load((REPO_ROOT / "tests" / "overrides.yaml").read_text())


def _declared_labels() -> list[str]:
    return sorted(load_sweep(CASE_STUDY).get("top_k_grid") or {})


# ---------------------------------------------------------------------------
# 1. 配置的标的池必须能支持至少一种入场方案。
# ---------------------------------------------------------------------------


def test_the_ci_universe_admits_an_entry_scheme_for_every_declared_label():
    # 中文说明
    # CI 运行参数扫描时使用的参数必须能保留至少一种可行方案。
    #
    # 在 #1075 之前的代码中，失败的正是这条断言：当 `MAX_SYMBOLS: 5` 而
    # `top_k_grid` 为 [5, 10, 20, 50] 时，每个标签的可行方案数都是零。
    #
    # 按每次调用读取参数，而非只读取一个 `parameters` 块。现在，笔记本针对每个声明的标签各运行
    # 一次，每次都有各自的 `LABEL` 和标的池规模上限。因此，要回答“本次运行能否实现某一持仓集中度”，
    # 就要检查这次运行实际收到的标签和上限组合。
    # `tests/test_invocation_fanout.py` 负责确保这些运行与声明的标签相符；
    # 这里直接使用给定的运行，逐一检查其可行性。
    """The parameters CI runs the sweep under must leave at least one scheme standing.

    This is the assertion that fails on the pre-#1075 tree: `MAX_SYMBOLS: 5` against a
    `top_k_grid` of [5, 10, 20, 50] yields zero schemes for every label.

    Read per invocation rather than off one `parameters` block. The notebook now runs
    once per declared label, each with its own `LABEL` and its own universe cap, so the
    question this asks - can THIS run realize a concentration - is asked of the pair the
    run is actually given. `tests/test_invocation_fanout.py` is what holds those runs to
    the declared labels; here they are taken as given and each is checked.
    """
    runs = invocations_for(_overrides()[SWEEPING_NOTEBOOK], key=SWEEPING_NOTEBOOK)
    assert _declared_labels(), "no top_k_grid declared; this test is guarding nothing"
    starved = {}
    for run in runs:
        label = run.parameters.get("LABEL") or _declared_labels()[0]
        max_symbols = run.parameters["MAX_SYMBOLS"]
        if not get_entry_schemes_for(CASE_STUDY, label, max_symbols, long_short=True):
            starved[label] = max_symbols
    assert not starved, (
        f"no feasible entry scheme for {sorted(starved)} at the universe cap each run "
        f"declares ({starved}). The sweep would register nothing and every section after "
        f"it would read an empty registry."
    )


def test_a_universe_below_the_smallest_declared_k_is_what_empties_the_grid():
    # 中文说明
    # 上一个测试的前提是，网格本身已有配置，是筛选过程可能将其清空。
    #
    # 若不验证这个前提，看起来就可能像是提高 MAX_SYMBOLS 修复了一个其实从未声明过的网格，
    # 第一个测试也就会因为错误的原因而通过。
    """The premise of the test above: the filter, not the grid, is what can empty it.

    Without this, raising MAX_SYMBOLS could look like a fix for a grid that was simply
    never declared, and the first test would pass for the wrong reason.
    """
    label = _declared_labels()[0]
    smallest_k = min(int(k) for k in load_sweep(CASE_STUDY)["top_k_grid"][label])
    # 多空策略的多头和空头持仓必须互不重叠，因此标的池至少要有 2k 个标的。
    assert get_entry_schemes_for(CASE_STUDY, label, 2 * smallest_k - 1, long_short=True) == []
    assert get_entry_schemes_for(CASE_STUDY, label, 2 * smallest_k, long_short=True) != []


# ---------------------------------------------------------------------------
# 2. 读取空注册表时，不能因数据类型而失败。
# ---------------------------------------------------------------------------


@pytest.fixture
def empty_case_dir(tmp_path: Path) -> Path:
    # 中文说明
    # 一个由实际的注册表打开函数完成迁移的真实注册表，其中没有任何回测运行记录。
    """A real registry, migrated by the real opener, holding no backtest runs."""
    case_dir = tmp_path / CASE_STUDY
    (case_dir / "run_log").mkdir(parents=True)
    conn = _open_registry(case_dir)
    try:
        assert conn.execute("SELECT COUNT(*) FROM backtest_runs").fetchone()[0] == 0
    finally:
        conn.close()
    return case_dir


def test_the_positional_read_the_notebooks_used_raises_on_an_empty_registry():
    # 中文说明
    # 这就是需要 `specs()` 的原因。polars 将空列的类型推断为 Null，而 json_path_match
    # 要求 String 类型，因此原先自行编写的读取逻辑会在扫描之后隔了几个单元格才抛出异常。
    """Why `specs()` exists. polars types an empty column as Null, and json_path_match
    demands String, so the old hand-rolled read raised several cells after the sweep."""
    rows: list[tuple[str, str]] = []
    frame = pl.DataFrame(rows, schema=["backtest_hash", "spec_json"], orient="row")
    assert frame["spec_json"].dtype == pl.Null
    with pytest.raises(Exception, match="dtype"):
        frame.with_columns(pl.col("spec_json").str.json_path_match("$.strategy.signal.top_k"))


def test_specs_returns_string_columns_when_no_run_matches(empty_case_dir: Path):
    specs = BacktestExplorer(CASE_STUDY, case_dir=empty_case_dir).specs("signal")
    assert specs.is_empty()
    assert specs.schema["backtest_hash"] == pl.Utf8
    assert specs.schema["stage"] == pl.Utf8
    assert specs.schema["spec_json"] == pl.Utf8


def test_the_notebooks_json_extraction_survives_an_empty_specs_read(empty_case_dir: Path):
    # 中文说明
    # 在空数据上执行 `11_backtest` 和 `12_portfolio_management` 使用的两个表达式。
    """The two expressions `11_backtest` and `12_portfolio_management` apply, on nothing."""
    specs = BacktestExplorer(CASE_STUDY, case_dir=empty_case_dir).specs(["signal", "allocation"])
    out = specs.with_columns(
        allocator=pl.col("spec_json").str.json_path_match("$.strategy.allocation.method"),
        names_per_side=pl.col("spec_json")
        .str.json_path_match("$.strategy.signal.top_k")
        .cast(pl.Int64),
    ).drop("spec_json")
    assert out.is_empty()
    assert out.schema["names_per_side"] == pl.Int64


def test_specs_reads_back_the_spec_of_a_registered_run(empty_case_dir: Path):
    # 中文说明
    # 检验有记录时的读取行为，避免实现仅靠始终返回空数据框就通过空数据框测试。
    """The populated path, so the empty-frame tests cannot pass by returning empty always."""
    conn = sqlite3.connect(str(empty_case_dir / "run_log" / "registry.db"))
    try:
        conn.execute(
            "INSERT INTO backtest_runs "
            "(backtest_hash, prediction_hash, stage, spec_json, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                "abc123",
                "pred1",
                "signal",
                '{"strategy": {"signal": {"top_k": 7}}}',
                "2026-09-07T00:00:00Z",
            ),
        )
        conn.commit()
    finally:
        conn.close()

    specs = BacktestExplorer(CASE_STUDY, case_dir=empty_case_dir).specs("signal")
    assert specs.height == 1
    assert specs["backtest_hash"][0] == "abc123"
    names = specs.with_columns(
        names_per_side=pl.col("spec_json")
        .str.json_path_match("$.strategy.signal.top_k")
        .cast(pl.Int64)
    )["names_per_side"][0]
    assert names == 7


def test_specs_does_not_return_a_stage_it_was_not_asked_for(empty_case_dir: Path):
    conn = sqlite3.connect(str(empty_case_dir / "run_log" / "registry.db"))
    try:
        conn.executemany(
            "INSERT INTO backtest_runs "
            "(backtest_hash, prediction_hash, stage, spec_json, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            [
                ("s1", "p1", "signal", "{}", "2026-09-07T00:00:00Z"),
                ("a1", "p1", "allocation", "{}", "2026-09-07T00:00:00Z"),
                ("h1", "p1", "holdout", "{}", "2026-09-07T00:00:00Z"),
            ],
        )
        conn.commit()
    finally:
        conn.close()

    explorer = BacktestExplorer(CASE_STUDY, case_dir=empty_case_dir)
    assert sorted(explorer.specs("signal")["backtest_hash"].to_list()) == ["s1"]
    assert sorted(explorer.specs(["signal", "allocation"])["stage"].to_list()) == [
        "allocation",
        "signal",
    ]
