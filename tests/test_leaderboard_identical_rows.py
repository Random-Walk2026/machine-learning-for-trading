# 中文说明
# 排行榜中，如果某一行的每一列都与上方某行相同，就不能把它算作第二个结果。
#
# 如果规格新增了某项配置从未设置过的字段，该配置仍保留原有结果：回测标识变了，
# 数值并未改变。`best` 会对注册表中所有代次的结果统一排名，
# 因此两行都会参与排名，一张十行的表可能只显示五种配置。
#
# 2026-09-14 的统计显示，`us_firm_characteristics` 的 240 种配置方案中有 80 种资产配置方案重复记录了两次，
# 2,276 种信号配置中有 912 种重复记录了两次。`etfs` 的 1,767 种配置中有 424 种重复，`crypto_perps_funding` 的
# 2,109 种配置中有 273 种重复。其中一对记录的规格仅在 `account.lock_notional_update_mode` 和
# `position_sizing.share_rounding` 两个字段上有差异，都是规格模式将原先隐含的默认值显式写出的结果。
#
# 这条规则刻意将去重范围限制在解决问题所需的最小范围内，测试也明确了规则的两个方面：
# 如果除 `backtest_hash` 外各列均相同，就删除重复行；
# 只要调用方能看到的任一处有差异，就保留该行。
"""A leaderboard row identical to one above it in every column is not a second result.

A configuration keeps its results when a spec field is added that it never set: the
backtest identity is new, the numbers are not. `best` ranks over every generation in
the registry, so both rows compete and a ten-row table can show five configurations.

Measured 2026-09-14: `us_firm_characteristics` holds 80 of 240 allocation configurations
and 912 of 2,276 signal configurations twice, `etfs` 424 of 1,767, `crypto_perps_funding`
273 of 2,109. One pair's specs differ in `account.lock_notional_update_mode` and
`position_sizing.share_rounding` alone, both implicit defaults the schema made explicit.

The rule is deliberately the narrowest one that fixes it, and these tests pin both
halves: a row identical in every column but `backtest_hash` is dropped, and a row that
differs anywhere a caller can see is kept.
"""

from __future__ import annotations

import polars as pl

from case_studies.utils.backtest_explorer import _drop_rows_a_reader_cannot_tell_apart


def _frame(rows: list[dict]) -> pl.DataFrame:
    return pl.DataFrame(rows)


BASE = {
    "backtest_hash": "aaaa",
    "prediction_hash": "p1",
    "source": "gbm/leaves_31_huber",
    "sharpe": 3.5829,
    "top_k": 20,
}


def test_a_re_keyed_identity_collapses_to_one_row() -> None:
    df = _frame([BASE, {**BASE, "backtest_hash": "bbbb"}])
    out = _drop_rows_a_reader_cannot_tell_apart(df)
    assert out.height == 1
    assert out["backtest_hash"].to_list() == ["aaaa"], "the first row under the query order wins"


def test_a_row_differing_anywhere_visible_is_kept() -> None:
    # 中文说明
    # 这是阴性对照。没有它，即使规则把所有行都合并成一行，也可能通过测试。
    """The negative control. Without it the rule could collapse everything and still pass."""
    cases = [
        ("sharpe", 3.5828),
        ("top_k", 50),
        ("source", "gbm/leaves_31_mae"),
        ("prediction_hash", "p2"),
    ]
    for column, other in cases:
        df = _frame([BASE, {**BASE, "backtest_hash": "bbbb", column: other}])
        out = _drop_rows_a_reader_cannot_tell_apart(df)
        assert out.height == 2, f"rows differing in {column} are two results"


def test_a_float_difference_below_display_precision_is_still_a_difference() -> None:
    # 中文说明
    # 实测有四对记录的数值要到小数点后第六位之后才显出差异，因此不会合并。
    #
    # 规则按实际数值判断，不取决于显示格式。因此，即使一对记录在表中打印出来完全相同，
    # 仍按两行计算。这是保守的处理方式：
    # 只要数值有差异，该函数就绝不会删除相应的行。
    """Four of the measured pairs agree only past the sixth decimal; they are not collapsed.

    The rule keys on the value, not on how it renders, so a pair the table would print
    identically still counts as two rows. That is the conservative direction: this
    function never removes a row whose numbers differ.
    """
    df = _frame([BASE, {**BASE, "backtest_hash": "bbbb", "sharpe": 3.5829000001}])
    assert _drop_rows_a_reader_cannot_tell_apart(df).height == 2


def test_nulls_compare_equal_so_a_re_keyed_row_with_missing_metrics_collapses() -> None:
    row = {**BASE, "sharpe": None}
    df = _frame([row, {**row, "backtest_hash": "bbbb"}])
    assert _drop_rows_a_reader_cannot_tell_apart(df).height == 1


def test_order_is_preserved() -> None:
    rows = [
        {**BASE, "backtest_hash": "aaaa", "sharpe": 3.6},
        {**BASE, "backtest_hash": "bbbb", "sharpe": 3.6},
        {**BASE, "backtest_hash": "cccc", "sharpe": 3.4},
    ]
    out = _drop_rows_a_reader_cannot_tell_apart(_frame(rows))
    assert out["sharpe"].to_list() == [3.6, 3.4]
    assert out["backtest_hash"].to_list() == ["aaaa", "cccc"]
