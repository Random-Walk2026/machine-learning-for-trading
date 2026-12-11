# 中文说明
# 报告的第一名应由数据决定，与输入数据框的行序无关。
#
# 这类问题的特点是，设置随机种子、排序等显式预防措施只固定了一方面的随机性，另一方面仍不确定。这里采用的措施是 `sort(by,
# descending=True)`，但它没有规定并列时的顺序：`head(1)` 会返回碰巧排在最前面的那一行。因此，即使各次运行算出的数值完全相同，案例研究报告的资产配置方法或风险叠加策略也会随运行而变化。
#
# 这些指标出现完全相同的值，是实际观测到的现象。2026-09-11，在九个正在使用的登记表中，有 14 个（案例研究，阶段）组合至少出现过一个完全重复的夏普比率，同一数值最多出现 6 次，还有一个阶段有两行并列最高。
"""The reported winner is a function of the data, not of how the frame arrived.

This is the class where a visible precaution - a seed, a sort - pins one
dimension of randomness and leaves another free. Here the precaution is `sort(by,
descending=True)`, and what it leaves free is the tie: `head(1)` then returns whichever tied
row happened to come first, so the allocator or overlay a case study reports moves between
runs that computed identical numbers.

Exact ties in these quantities are measured, not hypothetical: across the nine live registries
on 2026-09-11, 14 (case study, stage) pairs hold at least one exactly repeated Sharpe, with
multiplicity up to 6, and one stage holds two rows tied at the maximum.
"""

from __future__ import annotations

import itertools

import polars as pl

from case_studies.utils.strategy_analysis import rank_one


def _tied_at_the_top() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "risk_name": ["trailing_stop", "daily_loss", "max_drawdown"],
            "sharpe": [1.25, 1.25, 0.80],
        }
    )


def test_a_tie_at_the_top_resolves_the_same_way_from_every_row_order():
    # 中文说明
    # 对于存在并列的数据框，无论怎样重排行，报告的第一名都相同。
    """Every permutation of a tied frame reports the same winner."""
    frame = _tied_at_the_top()
    winners = {
        rank_one(frame[list(order)], by="sharpe", name="risk_name")["risk_name"][0]
        for order in itertools.permutations(range(frame.height))
    }
    assert winners == {"daily_loss"}


def test_the_one_key_sort_this_replaced_does_not_survive_the_same_permutations():
    # 中文说明
    # 对照测试：如果不按名称打破并列，结果就会随行序变化，这正是缺陷所在。
    #
    # 如果只断言修复后的结果，那么即使数据框从未出现并列，测试也照样会通过；而这里要验证的是，这个数据框确实存在并列。
    """The control: without the named tiebreak the answer moves, which is the defect.

    Asserting the fix alone would pass just as well against a frame that never ties, and the
    point is that this frame does.
    """
    frame = _tied_at_the_top()
    winners = {
        frame[list(order)].sort("sharpe", descending=True).head(1)["risk_name"][0]
        for order in itertools.permutations(range(frame.height))
    }
    assert winners == {"trailing_stop", "daily_loss"}


def test_an_untied_frame_reports_the_largest_and_the_tiebreak_changes_nothing():
    frame = pl.DataFrame(
        {"allocator": ["hrp", "mean_variance", "equal_weight"], "best_sharpe": [0.9, 1.4, 0.3]}
    )
    for order in itertools.permutations(range(frame.height)):
        top = rank_one(frame[list(order)], by="best_sharpe", name="allocator")
        assert top["allocator"][0] == "mean_variance"
        assert top["best_sharpe"][0] == 1.4


def test_nulls_in_the_ranked_column_do_not_win():
    # 中文说明
    # 在 descending=True 时，polars 会把空值排在最前面，因此按默认行为会将一个空值报告为第一名。
    #
    # 目前正在使用的登记表中没有夏普比率为空的记录，因此这项测试约定的是应有的行为，并非修正现有数值。数据框由连接操作生成，而读取结果的代码已经对 max_drawdown 为空的情况做了防护。
    """polars sorts nulls FIRST under descending=True, so the default would report one.

    No live registry holds a null Sharpe today, so this is a contract rather than a repair of
    a current number - the frame is built by a join, and the code reading the result already
    guards a null max_drawdown.
    """
    frame = pl.DataFrame(
        {"risk_name": ["a", "b", "c"], "sharpe": [None, 0.5, 0.4]},
        schema={"risk_name": pl.String, "sharpe": pl.Float64},
    )
    assert rank_one(frame, by="sharpe", name="risk_name")["risk_name"][0] == "b"
