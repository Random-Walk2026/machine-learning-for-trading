# 中文说明
# `signal_passes.baseline_schemes` 必须列出已声明网格能生成的方案。
#
# 合并 #1050 时，`cs-nasdaq100_microstructure` 任务失败。`14_backtest` 抛出了以下错误：
#
#     backtest.sweep.signal_passes.baseline_schemes names ['ew_top10', 'ew_top20'], which
#     get_entry_schemes_for does not produce for fwd_ret_15m
#
# 随后，15、16 和 17 也因缺少 14 未能登记的记录而失败。配置本身是正确的。`get_entry_schemes_for` 会剔除选股数量超出当前横截面容量的方案。多空组合每侧选 k 个标的，共需 2k 个不同标的。测试数据只交易十二个标的，因此可以实现 `ew_top5`，却无法实现 `ew_top10` 和 `ew_top20`。以 n_assets=12 和 long_short=True 调用该函数，能准确复现那次运行的方案列表。横截面较窄时，这些方案按设计就不会出现。笔记本的检查读取了 `MAX_ENTRY_SCHEMES`，这是另一项限制方案数量的设置，测试配置没有设置它，因此检查误报了一个并不存在的拼写错误。
#
# 现在，笔记本会解除可行性限制，调用 `get_entry_schemes_for` 查询网格声明了哪些方案，再据此核对名称。这里分别检验两项要求：方案名称必须已声明，横截面较窄时仍须剔除不可行的方案。若缺少第二项，即使函数完全停止过滤，第一项检查也会通过。
"""`signal_passes.baseline_schemes` must name arms the declared grids produce.

`cs-nasdaq100_microstructure` was red on the merge of #1050. `14_backtest` raised

    backtest.sweep.signal_passes.baseline_schemes names ['ew_top10', 'ew_top20'], which
    get_entry_schemes_for does not produce for fwd_ret_15m

and 15, 16 and 17 then failed for want of the rows 14 never registered. The config was
correct. `get_entry_schemes_for` drops every concentration the cross-section cannot realize,
and a long-short selection needs 2k distinct names: the fixture trades twelve symbols, so
`ew_top5` is realizable there and neither `ew_top10` nor `ew_top20` is. Calling the function
at n_assets=12 with long_short=True reproduces that run's arm list exactly. The names went
missing on a narrow run by construction. The notebook's check read `MAX_ENTRY_SCHEMES`, a
different reduction that the fixture leaves unset, and so reported a typo that was not there.

The notebook now asks `get_entry_schemes_for` what the grids declare, with the feasibility
rule lifted, and compares the names against that. Both halves of the separation are pinned
here: a name must be declared, and a narrow cross-section must still drop names. Without the
second, the first would pass against a function that had stopped filtering at all.
"""

from __future__ import annotations

import pytest

from case_studies.utils.sweep_config import get_entry_schemes_for, load_sweep

CASE_STUDY = "nasdaq100_microstructure"

# 这是 `14_backtest` 查询网格声明了哪些方案时传入的值，此时无需考虑给定面板实际能交易哪些方案。该值必须始终大于 setup.yaml 中各网格声明的最大单侧选股数量。
NO_FEASIBILITY_LIMIT = 1_000_000


def _labels() -> list[str]:
    return sorted(load_sweep(CASE_STUDY).get("top_k_grid") or {})


def _declared_names(label: str, long_short: bool) -> set[str]:
    return {
        s["name"]
        for s in get_entry_schemes_for(
            CASE_STUDY,
            label,
            NO_FEASIBILITY_LIMIT,
            long_short=long_short,
            ranked_width=NO_FEASIBILITY_LIMIT,
        )
    }


@pytest.mark.parametrize("label", _labels())
@pytest.mark.parametrize("long_short", [False, True])
def test_baseline_and_reference_schemes_are_names_the_grids_produce(
    label: str, long_short: bool
) -> None:
    passes = load_sweep(CASE_STUDY).get("signal_passes") or {}
    if not passes:
        pytest.skip(f"{CASE_STUDY} declares no backtest.sweep.signal_passes")

    declared = _declared_names(label, long_short)
    for key in ("baseline_schemes", "reference_schemes"):
        named = [str(n) for n in (passes.get(key) or [])]
        assert named, f"signal_passes.{key} is empty, so that pass would sweep nothing"
        missing = [n for n in named if n not in declared]
        assert not missing, (
            f"signal_passes.{key} names {missing} for {label}, which the declared "
            f"top_k/percentile/quantile grids do not produce at any cross-section width. "
            f"Names they do produce: {sorted(declared)[:8]}"
        )


def test_a_narrow_cross_section_still_drops_concentrations() -> None:
    # 中文说明
    # 这是对照测试。如果可行性规则不再过滤方案，上面的测试就不可能失败。
    """The control. If feasibility stopped filtering, the test above could not fail."""
    label = _labels()[0]
    declared_k = sorted(int(k) for k in load_sweep(CASE_STUDY)["top_k_grid"][label])
    assert len(declared_k) > 1, "needs at least two concentrations to have one to drop"

    # 横截面足以满足单侧选股数量最少的方案，但不足以满足单侧选股数量最多的方案。
    width = declared_k[-1]
    narrow = {
        s["name"]
        for s in get_entry_schemes_for(
            CASE_STUDY, label, width, long_short=False, ranked_width=width
        )
    }
    assert f"ew_top{declared_k[0]}" in narrow
    assert f"ew_top{declared_k[-1]}" not in narrow


def test_the_ci_fixture_width_is_what_made_the_job_red() -> None:
    # 中文说明
    # 按当时的横截面宽度重现那次失败的运行。
    #
    # 除了重现这次故障，测试还验证了导致故障的机制。用十二个标的构建多空组合时，三个已声明的方案中，只有每侧选取标的数最少的方案可行，另外两个都无法实现。如果测试数据的横截面变宽，这项测试就会指出这一变化。无论宽度是否变化，笔记本都能继续正常运行。
    """The run that failed, replayed at its own width.

    Pins the mechanism rather than the incident: twelve symbols long-short realizes the
    smallest declared concentration and neither of the other two. If the fixture widens,
    this is the test that says so, and the notebook keeps working either way.
    """
    fixture_n_assets = 12  # tests/overrides.yaml 中的 nasdaq100_microstructure/14_backtest 条目
    label = "fwd_ret_15m"
    at_fixture_width = {
        s["name"]
        for s in get_entry_schemes_for(
            CASE_STUDY,
            label,
            fixture_n_assets,
            long_short=True,
            ranked_width=fixture_n_assets,
        )
    }
    declared = _declared_names(label, long_short=True)

    assert "ew_top5" in at_fixture_width
    assert {"ew_top10", "ew_top20"}.isdisjoint(at_fixture_width)
    assert {"ew_top5", "ew_top10", "ew_top20"} <= declared
