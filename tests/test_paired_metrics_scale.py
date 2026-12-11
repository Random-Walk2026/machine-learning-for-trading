# 中文说明
# 配对自助法的年化尺度由案例研究决定，不能取自固定默认值。
"""The paired-bootstrap scale comes from the case study, not from a default."""

from __future__ import annotations

import inspect

import pytest

from case_studies.utils.paired_metrics import _min_paired_n, populate_paired_metrics
from case_studies.utils.uncertainty import periods_per_year_from_setup

# 这些案例声明的年周期数不同于旧默认值假定的 252。这里若新增一个声明了不同周期数的案例，即使不将其列入清单，第一项测试也能覆盖它。
NON_DAILY = ("us_firm_characteristics", "crypto_perps_funding")


def test_annualization_defaults_to_the_case_study_declaration() -> None:
    # 中文说明
    # 省略年化尺度时，必须使用该案例研究自身的尺度，不能沿用其他案例的尺度。
    #
    # `populate_paired_metrics` 原先接受 `freq: str = "daily"`，并将其换算为 252。对于按日频数据年化的六个案例研究，这个数值是正确的；对其余案例则会出错，而且没有任何提示。在月频案例中，它写入的每个夏普比率差值及其区间都乘上了 sqrt(252)，而本应乘以 sqrt(12)。
    #
    # 这里的断言检查函数签名，因为调用函数需要注册库中已有数据。只有将默认值设为 `None`，才能在省略参数时读取案例自身的声明；使用字面量作为默认值就会重新引入这一缺陷。
    """Omitting the scale must give the case study its own, not somebody else's.

    `populate_paired_metrics` took `freq: str = "daily"` and resolved it to 252.
    That is right for the six case studies that annualize daily and wrong for the
    rest, silently: on a monthly case study every Sharpe difference and interval it
    wrote was scaled by sqrt(252) instead of sqrt(12).

    The signature is what this asserts, because calling the function needs a
    populated registry. A default of `None` is what routes the omitted case to the
    declaration; a literal default is what reintroduces the defect.
    """
    signature = inspect.signature(populate_paired_metrics)
    assert "freq" not in signature.parameters, (
        "`freq` names a cadence that only gets converted back to a number, and its "
        "literal default is what gave non-daily case studies the wrong scale"
    )
    parameter = signature.parameters["periods_per_year"]
    assert parameter.default is None, (
        "the default must be None so the case study's own "
        "evaluation.periods_per_year is read; a literal here is the old defect"
    )


@pytest.mark.parametrize("case_study", NON_DAILY)
def test_the_declaration_these_case_studies_rely_on_is_not_daily(case_study: str) -> None:
    # 中文说明
    # 验证测试的前提：如果这些案例的年周期数变成 252，上面的测试就什么也证明不了。
    """Guards the premise: if these became 252 the test above would prove nothing."""
    assert periods_per_year_from_setup(case_study) != 252


def test_the_minimum_length_rule_admits_a_twelve_month_holdout() -> None:
    # 中文说明
    # 月频留出集按设计就只有十二个观测值，不应被视为长度不足的序列。
    #
    # `_min_paired_n(252)` 返回 21，因此在旧默认值下，两组留出集配对都被跳过，表中缺了相应的行，却没有任何记录说明此事。这是缺陷的另一面：数值完全缺失，而非年化尺度有误。
    """A monthly holdout is twelve observations by design, not a short series.

    `_min_paired_n(252)` returns 21, so under the old default both holdout pairs
    were skipped and the table was missing rows with nothing recording it. That is
    the half of the defect where the numbers are absent rather than mis-scaled.
    """
    assert _min_paired_n(periods_per_year_from_setup("us_firm_characteristics")) <= 12
    assert _min_paired_n(252) == 21
