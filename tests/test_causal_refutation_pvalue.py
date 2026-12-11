# 中文说明
# 分块置换证伪检验所依赖的两个性质。
#
# 这两个性质曾同时遭到破坏，导致检验很容易通过，
# 却能给出本不可能得到的结果：`block_size` 取自 `embargo_periods`，因此在常见的
# `embargo_periods = 1` 设置下，所谓的“分块”置换退化为独立同分布的随机打乱，
# 破坏的恰恰是安慰剂置换本应保留的序列依赖性。另外，计算 p 值时
# 遗漏了加一校正，因此当所有安慰剂效应都未达到观测效应时，
# 运行竟报告了 `p = 0.000`。
"""The two properties the block-permutation refutation rests on.

Both were broken together, and the pair is what made the test easy to pass and
its result impossible: `block_size` was taken from `embargo_periods`, so at the
common `embargo_periods = 1` the "block" permutation was an iid shuffle that
destroys exactly the serial dependence the placebo is supposed to keep; and the
p-value omitted the plus-one correction, so a run in which no placebo reached
the observed effect published `p = 0.000`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from case_studies.utils.causal import (
    REFUTATION_ALPHA,
    block_permute,
    classify_refutation,
    empirical_permutation_p,
)


class TestEmpiricalPermutationP:
    def test_no_placebo_reaches_the_effect_reports_the_resolution_not_zero(self) -> None:
        # 中文说明
        # 100 次置换无法证实 p = 0，但可以证实 p <= 1/101。
        """100 permutations cannot establish p = 0; they can establish p <= 1/101."""
        placebo = np.full(100, 0.01)

        p = empirical_permutation_p(placebo, observed_effect=5.0)

        assert p == pytest.approx(1.0 / 101.0)
        assert p > 0.0

    def test_the_floor_is_set_by_how_many_permutations_were_run(self) -> None:
        few = empirical_permutation_p(np.full(10, 0.01), observed_effect=5.0)
        many = empirical_permutation_p(np.full(1000, 0.01), observed_effect=5.0)

        assert few == pytest.approx(1.0 / 11.0)
        assert many == pytest.approx(1.0 / 1001.0)
        assert many < few

    def test_every_placebo_reaching_the_effect_reports_one(self) -> None:
        # 中文说明
        # 每次置换都能重现的效应不能作为证据。
        """An effect the permutation reproduces every time is not evidence."""
        assert empirical_permutation_p(np.full(20, 1.0), observed_effect=0.5) == 1.0

    def test_the_count_is_two_sided(self) -> None:
        # 中文说明
        # 绝对值相同的负安慰剂效应和正安慰剂效应同样极端。
        """A negative placebo of the same magnitude is as extreme as a positive one."""
        placebo = np.array([-2.0, -2.0, 0.0, 0.0])

        assert empirical_permutation_p(placebo, observed_effect=1.0) == pytest.approx(3.0 / 5.0)
        assert empirical_permutation_p(placebo, observed_effect=-1.0) == pytest.approx(3.0 / 5.0)

    def test_the_fraction_is_otherwise_the_plain_one(self) -> None:
        # 中文说明
        # 远离边界时，与直接计算比例相比，唯一的差别就是这项校正。
        """Away from the boundary the correction is the only difference."""
        placebo = np.array([3.0, 3.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

        assert empirical_permutation_p(placebo, observed_effect=1.0) == pytest.approx(4.0 / 10.0)


class TestBlockSizePreservesDependence:
    # 中文说明
    # 为什么按一期隔离期设置 block_size 会使证伪检验失去意义。
    """Why taking block_size from a unit embargo emptied the refutation."""

    @staticmethod
    def _one_symbol(n: int = 24):
        dates = pd.to_datetime([f"2024-01-{d + 1:02d}" for d in range(n)]).to_numpy()
        units = np.array(["BTC"] * n)
        return np.arange(n, dtype=float), dates, units

    def test_block_size_one_leaves_no_contiguous_pair(self) -> None:
        # 中文说明
        # 退化情形：当 block_size = 1 时，置换就是独立同分布的随机打乱。
        """The degenerate case: block_size = 1 is an iid shuffle."""
        arr, dates, units = self._one_symbol()

        permuted = block_permute(
            arr,
            block_size=1,
            rng=np.random.default_rng(0),
            groups=dates,
            units=units,
            expected_step="1D",
        )

        adjacent = np.sum(np.diff(permuted) == 1.0)
        assert sorted(permuted) == sorted(arr)
        assert adjacent <= 2, "a unit block size left the series essentially in order"

    def test_a_horizon_sized_block_keeps_the_series_locally_intact(self) -> None:
        # 中文说明
        # 置换的目的是打乱块的位置，同时保留局部结构。
        """What the permutation is for: shuffle position, keep local structure."""
        arr, dates, units = self._one_symbol()
        block = 6

        permuted = block_permute(
            arr,
            block_size=block,
            rng=np.random.default_rng(0),
            groups=dates,
            units=units,
            expected_step="1D",
        )

        adjacent = np.sum(np.diff(permuted) == 1.0)
        assert sorted(permuted) == sorted(arr)
        # 共四块，每块六个元素：每六步中有五步仍按原顺序相邻。
        assert adjacent >= len(arr) - len(arr) // block - 1


class TestUnderpoweredRefutation:
    # 中文说明
    # 加一校正为 p 值设定了下限，因此抽样次数太少就无法拒绝原假设。
    """The plus-one correction floors the p-value, so few draws cannot reject."""

    def test_nineteen_draws_cannot_reach_the_alpha_the_classifier_tests(self) -> None:
        # 19 次抽样能产生的最极端结果是，没有一个安慰剂效应达到观测效应。
        # 即便如此，报告的 p 值也恰好等于阈值，并未低于阈值。
        strongest = empirical_permutation_p(np.zeros(19), observed_effect=1.0)

        assert strongest == 1 / 20
        assert not strongest < REFUTATION_ALPHA

    def test_a_draw_count_that_cannot_reject_is_reported_as_underpowered(self) -> None:
        # 按照检验的设计，在这里给出 "Fails" 就不符合事实，因为无论数据如何，
        # 都不可能得出 "Passes"。这与取值范围另一端出现 p = 0.000 是同一种缺陷。
        assert classify_refutation(1 / 20, n_successful=19) == "Underpowered"
        assert classify_refutation(1.0, n_successful=10) == "Underpowered"

    def test_twenty_draws_are_enough_to_answer(self) -> None:
        assert classify_refutation(1 / 21, n_successful=20) == "Passes"
        assert classify_refutation(0.9, n_successful=20) == "Fails"

    def test_a_caller_without_the_draw_count_keeps_the_two_way_answer(self) -> None:
        assert classify_refutation(0.01) == "Passes"
        assert classify_refutation(0.9) == "Fails"


# ---------------------------------------------------------------------------
# 运行请求的抽样次数相对于检验所需次数的余量。
# ---------------------------------------------------------------------------


def test_the_boundary_is_where_one_failed_draw_costs_the_whole_test() -> None:
    from case_studies.utils.causal import (
        MIN_PLACEBO_DRAWS,
        PLACEBO_REQUEST_MARGIN,
        placebo_request_is_on_the_boundary,
    )

    assert placebo_request_is_on_the_boundary(MIN_PLACEBO_DRAWS)
    assert not placebo_request_is_on_the_boundary(0)
    assert not placebo_request_is_on_the_boundary(MIN_PLACEBO_DRAWS + PLACEBO_REQUEST_MARGIN)
    assert not placebo_request_is_on_the_boundary(100)


def test_every_declared_test_reduction_can_produce_a_refutation() -> None:
    # 中文说明
    # 这个缺陷可以在测试规模缩减配置文件所设定的环境中触发。
    #
    # 如果只锁定常量，`tests/overrides.yaml` 中的配置仍可能逐渐退回到
    # 边界值，而它当初正是这样落到边界上的。
    """The reduction file is the environment this defect was reachable in.

    Pinning the constant alone would leave `tests/overrides.yaml` free to drift back
    onto the boundary, which is exactly how it got there.
    """
    import math

    import yaml

    from case_studies.utils.causal import (
        MIN_PLACEBO_DRAWS,
        PLACEBO_REQUEST_MARGIN,
        placebo_request_is_on_the_boundary,
    )

    overrides = yaml.safe_load((Path(__file__).resolve().parent / "overrides.yaml").read_text())

    def walk(node):
        # 匹配时忽略大小写，并按后缀查找，因为同一个量有三种声明名称：
        # PREVIEW_REDUCTIONS 中的 `n_placebo`，以及尚未迁移的阶段所用的两个 Papermill
        # 参数 `N_PLACEBO` 和 `PREVIEW_N_PLACEBO`。
        # 如果只匹配小写键，就只能找到两处声明，还会漏掉九处；
        # 漏掉的声明中，有五处请求的抽样次数连检验的最低要求都达不到。
        #
        # 这里特意不匹配 N_PLACEBO_PERMUTATIONS：第 15 章的笔记本
        # 自行执行置换循环，从不使用 run_dml_analysis 的阈值，
        # 因此这里检查的边界不适用于它们。
        if isinstance(node, dict):
            for key, value in node.items():
                lowered = str(key).lower()
                if lowered == "n_placebo" or lowered.endswith("_n_placebo"):
                    yield int(value)
                yield from walk(value)
        elif isinstance(node, list):
            for value in node:
                yield from walk(value)

    declared = sorted(set(walk(overrides)))
    assert declared, "no n_placebo reduction is declared, so this test measures nothing"
    on_the_boundary = [value for value in declared if placebo_request_is_on_the_boundary(value)]
    assert not on_the_boundary, (
        f"these declared reductions request {on_the_boundary} placebo draws, and the "
        f"permutation test needs {MIN_PLACEBO_DRAWS} successful ones. One failed draw "
        "then produces no refutation at all, silently - and a notebook reading the "
        f"p-value with a default publishes a number no test computed. Ask for at least "
        f"{MIN_PLACEBO_DRAWS + PLACEBO_REQUEST_MARGIN}, or 0 to declare no refutation."
    )

    # 超过边界就会计算证伪检验结果，但这比能够作出判定的要求低。
    # 加一校正将经验 p 值的下限设为 1/(n+1)，因此要得到低于 alpha 的 p 值，
    # 需要 ceil(1/alpha) 次成功抽样；当 alpha = 0.05 时，需要二十次。
    # 少于这个次数，无论数据如何，classify_refutation 都会返回 "Underpowered"。
    # 有九处声明的次数取值为 5、10 或 15，没有一处可能通过检验。
    # 这里保留的余量相同：即使一次抽样失败，仍能作出判定。
    answerable = math.ceil(1.0 / REFUTATION_ALPHA)
    unanswerable = [value for value in declared if 0 < value < answerable + PLACEBO_REQUEST_MARGIN]
    assert not unanswerable, (
        f"these declared reductions request {unanswerable} placebo draws. The smallest "
        f"p-value attainable at n draws is 1/(n+1), so below {answerable} the refutation "
        f"cannot reach alpha = {REFUTATION_ALPHA} and the verdict is 'Underpowered' by "
        f"construction - the draws are paid for and answer nothing. Ask for at least "
        f"{answerable + PLACEBO_REQUEST_MARGIN}, or 0 to declare no refutation."
    )
