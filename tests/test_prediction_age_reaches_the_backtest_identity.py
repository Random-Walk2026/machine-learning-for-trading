# 中文说明
# 限制预测值的最大时龄会改变回测结果，因此也必须改变回测标识。
#
# `17_costs.py` 通过向后查找的 as-of 连接，将分钟级预测对齐到较粗粒度的 K 线上。
# 这种连接只在某个标的的预测序列开始*之前*产生空值，因此删除空值只会裁掉序列前端：
# 在该标的的预测序列*结束*后，每根 K 线都会沿用最后一个评分，
# 一直到面板数据结束。对这个注册库的 `fwd_dir_15m` 预测进行测量发现，
# 113 个标的中有 11 个的预测序列在样本期中途结束，连接所匹配到的最旧预测已过去
# 252 个交易日，相当于整个面板的跨度。
#
# 限制预测时龄纠正了回测使用的数据，却既不改变 `prediction_hash`，
# 也不改变策略规格。因此，如果不作声明，设限和不设限的两次运行会得到相同的哈希值，
# 第二次运行拿到的是第一次的结果。这与 MAX_SYMBOLS 缺陷完全相同，
# 只是发生在另一个层面：那里缩减的是价格面板，这里缩减的是对齐后的预测。
# 两种情况下，调用方都必须先声明自己做了什么，
# 再计算哈希值。
#
# `prediction_age_declaration` 构建声明，
# `build_backtest_spec(prediction_age=...)` 将其放入 `strategy.signal`，后者整体参与
# 哈希计算。如果调用方不作声明，生成的规格便与引入该参数前相同，
# 因此每个已登记的回测都保留写入时的标识。
# 前两个测试分别验证了这两方面的行为。
"""A bound on prediction age changes the result, so it has to change the identity.

`17_costs.py` aligns minute predictions onto coarser bars with a
backward as-of join. That join produces a null only *before* a symbol's series begins, so
dropping nulls trims the leading edge and nothing else: every bar after a symbol's series
*ends* reuses its last score for as long as the panel runs. Measured on this registry's
`fwd_dir_15m` predictions, eleven of 113 symbols stop mid-sample and the oldest match the
join produced was 252 sessions - the whole panel.

Bounding that age fixes what the backtest is computed from and touches neither
`prediction_hash` nor the strategy spec, so without a declaration a bounded run and an
unbounded one hash alike and the second is served the first's result. That is
the MAX_SYMBOLS defect exactly, one level over: there the reduction was the price panel,
here it is the aligned predictions, and in both the caller has to declare what it did before
it hashes.

`prediction_age_declaration` builds the declaration and
`build_backtest_spec(prediction_age=...)` puts it in `strategy.signal`, which is hashed
whole. A caller that declares nothing produces the spec it produced before the parameter
existed, which is what leaves every registered backtest at the identity it was written
under - the first two tests hold both halves of that.
"""

from __future__ import annotations

from copy import deepcopy

import polars as pl
import pytest

from case_studies.utils.backtest_loaders import get_backtest_config
from case_studies.utils.backtest_presets import build_backtest_spec, prediction_age_declaration
from case_studies.utils.registry.specs import backtest_hash_from_parts

CASE_STUDY = "nasdaq100_microstructure"


def _prices() -> pl.DataFrame:
    timestamps = pl.datetime_range(
        pl.datetime(2020, 6, 30), pl.datetime(2020, 7, 30), "1d", eager=True
    )
    return pl.DataFrame(
        {"timestamp": timestamps, "symbol": "AAPL", "close": 100.0},
    )


def _spec(**kwargs) -> dict:
    config = get_backtest_config(CASE_STUDY)
    base = dict(
        prices=_prices(),
        prediction_hash="p" * 12,
        initial_cash=1_000_000.0,
        signal={"method": "equal_weight_top_k", "top_k": 5},
        chapter="ch18",
        label=config.primary_label,
    )
    return build_backtest_spec(CASE_STUDY, config, **deepcopy(base), **kwargs)


def _hash(spec: dict) -> str:
    return backtest_hash_from_parts("p" * 12, spec)


def _declaration(*, dropped: int = 19_667, kept: int = 283_974, symbols: int = 12) -> dict:
    return prediction_age_declaration(
        max_age_sessions=1, dropped=dropped, kept=kept, symbols_dropped=symbols
    )


def test_a_cadence_that_drops_nothing_hashes_exactly_as_it_did_before() -> None:
    # 中文说明
    # 这里验证兼容性，也说明为什么只有实际丢弃了数据行才写入这个键。
    """The compatibility half, and why the key is emitted only when it is earned."""
    without = _spec()
    explicit_none = _spec(prediction_age=None)

    assert "prediction_age" not in without["strategy"]["signal"]
    assert _hash(without) == _hash(explicit_none)


def test_a_bound_that_drops_rows_gets_an_identity_of_its_own() -> None:
    # 中文说明
    # 这里验证原有缺陷。如果不区分标识，已有相应记录的注册库就无法感知这项修复。
    #
    # `prediction_hash` 标识整个预测集，无法标识本次运行实际使用的子集，
    # 而过滤对齐后的数据帧也不会改变策略规格。因此，利用缓存重新运行一个已经扫描过的时间频率时，
    # 返回的仍是未设限的数值，而且不会有任何提示。
    """The defect. Without this the fix is invisible to a registry that already holds a row.

    `prediction_hash` names the prediction set, not the subset of it this run was computed
    from, and the strategy spec is untouched by a filter on the aligned frame. So a warm
    re-run of an already-swept cadence returns the unbounded numbers and nothing says so.
    """
    assert _hash(_spec()) != _hash(_spec(prediction_age=_declaration()))


def test_two_different_drops_are_two_identities() -> None:
    # 中文说明
    # 声明中既包含上限，也包含计数。
    #
    # 两次运行可以声明相同的容许时龄，却使用不同的数据行计算：每次重新拟合都会改变
    # 所用的预测集；即使上限相同，如果标的更早退出投资范围，得到的也是不同的投资组合。
    # 只包含 `max_age_sessions` 的声明会把这些运行归到同一标识下，
    # 这正是引入这个键要防止的故障，
    # 并非程度较轻的变体。
    """The counts are in the declaration, not only the bound.

    Two runs can declare the same tolerance and be computed from different rows: the
    prediction set behind them moves on every refit, and a universe that left earlier is a
    different portfolio at the same bound. A declaration carrying only `max_age_sessions`
    would collapse those into one identity, which is the failure this whole key exists to
    prevent rather than a smaller version of it.
    """
    thirty_minute = _spec(prediction_age=_declaration(dropped=19_667, kept=283_974))
    four_hour = _spec(prediction_age=_declaration(dropped=3_593, kept=51_762))

    assert _hash(thirty_minute) != _hash(four_hour)


def test_a_bound_that_removed_nothing_cannot_be_declared() -> None:
    # 中文说明
    # 如果为没有起作用的上限作出声明，就会在运行本身毫无变化的情况下为它换一个标识。
    #
    # 拒绝这种声明，从设计上保证了上述兼容性，无须调用方特意记住这条规则：
    # 规格中无法表达“设置了上限，但丢弃了零行”。
    """A declaration for a bound that did nothing would re-key a run for no change in it.

    The refusal is what keeps the compatibility half above true by construction rather than
    by the caller remembering: there is no way to spell "bounded, dropped zero" in a spec.
    """
    with pytest.raises(ValueError, match="removed rows"):
        prediction_age_declaration(max_age_sessions=1, dropped=0, kept=283_974, symbols_dropped=0)


def test_the_declaration_reaches_the_hashed_block_rather_than_sitting_beside_it() -> None:
    # 中文说明
    # 整个机制取决于声明写入的位置，因此要通过断言验证这个位置，不能想当然。
    #
    # `strategy.signal` 整体参与哈希计算。如果把键写在 `_hashable_strategy_spec`
    # 会剔除的位置，或写在 `strategy` 之外，看起来虽然有了声明，标识却不会发生变化，
    # 与原本要修复的缺陷毫无区别。
    """Where it lands is the whole mechanism, so it is asserted rather than assumed.

    `strategy.signal` is hashed whole. A key written anywhere `_hashable_strategy_spec`
    strips, or outside `strategy`, would read as a declaration and change no identity - which
    is indistinguishable from the defect it is meant to close.
    """
    spec = _spec(prediction_age=_declaration())

    assert spec["strategy"]["signal"]["prediction_age"] == {
        "max_age_sessions": 1,
        "dropped": 19_667,
        "kept": 283_974,
        "symbols_dropped": 12,
    }
