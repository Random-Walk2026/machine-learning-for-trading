# 中文说明
# 以月为单位声明的缓冲期必须按月计数。
#
# `resolve_causal_request` 将声明的交叉验证缓冲期和结果期限换算成
# 面板自身的观测期数，因为每个实体的隔离区间、安慰剂检验的分块长度和
# HAC 带宽都以观测期数为单位。以前的换算方法是将
# `pd.Timedelta(declaration)` 除以实测的观测间隔，但对于
# `us_firm_characteristics`，根本执行不到除法这一步：pandas 会直接拒绝 `1M`，因为一月和二月的
# 天数不同，不存在对两个月都正确的单一时长。笔记本在第一个解析请求的单元格
# 就报错了，尚未进行任何拟合。
#
# 只有当一个观测期就是一个月时，才能把月数当作观测期数，因此要实际检查面板，
# 不能想当然。其余单位表示的时长都是固定的，仍沿用原来的除法，
# 因此四个已转换的案例研究都能沿用各自已发布的标识。
"""A buffer declared in months has to be counted in months.

`resolve_causal_request` converts the declared CV buffer and outcome horizon into counts of
the panel's own observations, because that is what the per-entity seal, the placebo block and
the HAC bandwidth are all denominated in. It did the conversion by dividing
`pd.Timedelta(declaration)` by the measured cadence, which cannot be reached at all for
`us_firm_characteristics`: pandas refuses `1M` outright, since January and February are
different lengths and no single answer is right for both. The notebook failed on its first
cell that resolves a request, before any fit.

Counting months as observations is only valid where an observation is a month, so the panel
is checked rather than assumed. Every other unit is a fixed span and keeps the division it
already had, which is what leaves the four converted case studies on the identities they
have published.
"""

from __future__ import annotations

import pandas as pd
import pytest

from case_studies.utils.causal import _declared_steps

MONTHLY = pd.Timedelta(days=30)
DAILY = pd.Timedelta(days=1)
EIGHT_HOURLY = pd.Timedelta(hours=8)


class TestACalendarMonth:
    def test_one_month_is_one_observation_on_a_monthly_panel(self) -> None:
        assert _declared_steps("1M", MONTHLY, field="labels.buffer") == (1, "1M")

    @pytest.mark.parametrize("cadence", [pd.Timedelta(days=28), pd.Timedelta(days=31)])
    def test_the_month_the_sample_lands_on_does_not_change_the_count(self, cadence) -> None:
        # 月度面板中，观测间隔的众数取决于样本中最常见的月份长度，
        # 因此如果检查要求间隔必须恰好等于某个固定时长，能否通过就取决于样本覆盖的日历月份。
        assert _declared_steps("3M", cadence, field="labels.buffer")[0] == 3

    def test_a_daily_panel_cannot_honour_a_month(self) -> None:
        # 另一种做法是用名义上的一个月代替实际月份，但面板中该月与三十天相差多少，
        # 换算就会偏差多少，而结果中看不出这一误差。
        with pytest.raises(ValueError, match="only on a panel whose observations are months"):
            _declared_steps("1M", DAILY, field="labels.buffer")


class TestAFixedDuration:
    @pytest.mark.parametrize(
        ("declaration", "cadence", "steps"),
        [
            ("5D", DAILY, 5),
            ("21D", DAILY, 21),
            ("1D", DAILY, 1),
            ("8H", EIGHT_HOURLY, 1),
        ],
    )
    def test_the_count_is_the_span_over_the_cadence(self, declaration, cadence, steps) -> None:
        assert _declared_steps(declaration, cadence, field="labels.buffer")[0] == steps

    @pytest.mark.parametrize("cadence", [DAILY, MONTHLY, EIGHT_HOURLY])
    def test_a_zero_span_is_zero_observations_and_is_not_floored(self, cadence) -> None:
        # 中文说明
        # `us_firm_characteristics` 声明 `labels.horizons: 0D`，这里的期限确实为零。
        #
        # 在每行记录的时间戳上，该行的收益已经实现，因此任意两个标签的期限都
        # 没有重叠。若将期限抬高到一个观测期，就会记录案例研究从未声明过的重叠，
        # 而 `estimand.outcome_horizon` 参与哈希计算，因此标识中体现的也会是这个错误值。
        # 只有时长非零但短于一根 K 线时，才应将下限设为一个观测期，因为这段时间确实
        # 延伸到了其终点所在的那根 K 线内；`embargo_from_buffer` 也采用同样的划分标准。
        """`us_firm_characteristics` declares `labels.horizons: 0D` and means it.

        The return is already realised on the timestamp its row carries, so no two labels
        overlap. Flooring that to one observation records an overlap the case study never
        declared, and `estimand.outcome_horizon` is hashed, so the false value is what the
        identity carries. The floor belongs on a span that is nonzero but shorter than a
        bar, which does reach into the bar it resolves inside; `embargo_from_buffer` draws
        the line in the same place.
        """
        assert _declared_steps("0D", cadence, field="labels.horizons")[0] == 0

    def test_a_span_shorter_than_a_bar_is_still_floored(self) -> None:
        # 这里紧接着用断言检验该界线另一侧的情形，这样修改其中任何一种情形的断言时，
        # 都要同时读到另一种情形。
        assert _declared_steps("1min", DAILY, field="labels.horizons")[0] == 1

    def test_the_recorded_string_is_the_one_the_published_specs_carry(self) -> None:
        # `estimand.outcome_horizon` 参与因果标识的哈希计算，因此这个字符串不能
        # 随意更改：一旦改动，每个已转换的案例研究都会为同一次未发生变化的拟合
        # 生成第二个标识。
        assert _declared_steps("5D", DAILY, field="labels.horizons")[1] == "5 days 00:00:00"

    def test_the_deprecated_uppercase_hour_alias_still_parses(self) -> None:
        assert _declared_steps("8H", EIGHT_HOURLY, field="labels.buffer") == (
            1,
            "0 days 08:00:00",
        )

    def test_a_span_shorter_than_a_bar_still_covers_the_bar_it_resolves_inside(self) -> None:
        assert _declared_steps("15min", pd.Timedelta(days=1), field="labels.buffer")[0] == 1
