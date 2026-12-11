# 中文说明
# 纳斯达克案例第 1 名档位的固定筛选条件指定了一个标签，该标签就是案例研究声明的标签。
#
# 固定筛选条件将范围限定在成本可行的候选集合内，该集合涵盖全部四个已声明的标签。如果没有
# 标签条件，`ORDER BY sharpe DESC LIMIT 1` 就会在这些标签之间择优。按 2026-09-14 的数据，
# 它会选中夏普比率为 +2.416 的 `fwd_dir_15m`，高于主标签的最佳值 +2.300。这样，第 1 名
# 档位就会落在该案例并未重点展示的标签上，而输出对此毫无提示。
#
# 过去，这个标签条件之所以关键，原因涉及的范围较小：固定筛选条件还指定了
# `family == "ensemble"`，而 `14_backtest` 为每个标签登记一个集成模型。匹配的三行
# 分别为 +0.566（`fwd_ret_15m`）、+0.215（`fwd_ret_5m`）和 -0.268（`fwd_ret_60m`）。如今已移除模型家族
# 条件，标签的筛选范围便从三个集成模型扩大到整次扫描中所有成本可行的候选项，
# 而标签选择所决定的夏普比率差距也从 0.351 变为 0.116。
#
# 这里验证两件事，其中第二件如果没有测试，很容易逐渐失准：首先，固定筛选条件
# 确实包含标签；其次，这个标签就是 `config/setup.yaml::labels.primary`。
# 如果把筛选标签写成字面量，与它必须匹配的声明值分开维护，
# 声明值一变，两者就容易出现偏差。
"""The nasdaq rank-1 rung pin names a label, and that label is the one the case study declares.

The pin restricts to the cost-feasible universe, which spans all four declared labels. Without
the label clause `ORDER BY sharpe DESC LIMIT 1` picks among them, and on 2026-09-14 it would
have picked `fwd_dir_15m` at +2.416 over the primary label's best at +2.300 - moving the rank-1
rung onto a label this case study is not featured on, with nothing in the output saying so.

The clause used to be load-bearing for a narrower reason: the pin also named
`family == "ensemble"`, `14_backtest` registers one ensemble per label, and the three matched
rows were +0.566 (`fwd_ret_15m`), +0.215 (`fwd_ret_5m`) and -0.268 (`fwd_ret_60m`). The family
clause is gone, so the pool the label discriminates over is now the whole cost-feasible sweep
rather than three ensembles, and the margin it decides is 0.116 Sharpe rather than 0.351.

Two things are asserted here, and the second is the one that rots without a test: that the pin
carries a label at all, and that the label it carries is `config/setup.yaml::labels.primary`.
A pin written as a literal beside a declaration it must equal is the shape that drifts when
the declaration moves.
"""

from __future__ import annotations

import polars as pl
import pytest
import yaml

from case_studies.utils.paired_metrics import RUNG_PINS
from utils.paths import get_case_study_dir

PINNED_WITH_A_LABEL = ("nasdaq100_microstructure",)


def declared_primary_label(case_study: str) -> str:
    setup = yaml.safe_load((get_case_study_dir(case_study) / "config" / "setup.yaml").read_text())
    return setup["labels"]["primary"]


@pytest.mark.parametrize("case_study", PINNED_WITH_A_LABEL)
def test_the_pin_names_a_label(case_study):
    pin = RUNG_PINS[case_study]
    assert "label" in pin, (
        f"{case_study}'s rung pin has no label, so one ensemble per label matches it and the "
        "sort decides which anchors the rank-1 rung"
    )


@pytest.mark.parametrize("case_study", PINNED_WITH_A_LABEL)
def test_the_pinned_label_is_the_declared_primary(case_study):
    assert RUNG_PINS[case_study]["label"] == declared_primary_label(case_study)


@pytest.mark.parametrize("case_study", PINNED_WITH_A_LABEL)
def test_the_predicate_and_its_mirror_agree(case_study):
    # 中文说明
    # Polars 谓词及其对应的普通键必须选出相同的结果。
    #
    # 这些键供无法接受表达式的 SQL 路径使用，因此，如果只修正谓词而不同步修正
    # 对应的键，同一名称下就会出现两种选择结果。对于每个标签各占一行的数据框，
    # 谓词必须恰好保留对应键所指定的那一行。
    """The polars predicate and the plain keys beside it must select the same thing.

    The keys exist for the SQL paths that cannot take an expression, so a predicate corrected
    without its mirror leaves two selections under one name. Applied to a frame holding one row
    per label, the predicate must keep exactly the row the mirror names.
    """
    pin = RUNG_PINS[case_study]
    # 各行设置了不同的模型家族，这样，如果谓词仍限定某个家族，保留的行就会少于
    # 对应键指定的行，避免测试因数据框中所有行的家族都相同而误通过。
    frame = pl.DataFrame(
        {
            "label": ["fwd_ret_5m", "fwd_ret_15m", "fwd_ret_60m", "fwd_dir_15m"],
            "family": ["ensemble", "deep_learning", "gbm", "gbm"],
            "universe_filter": [pin["universe_filter"]] * 4,
            "exit_at_max_days": [None] * 4,
        }
    )
    kept = frame.filter(pin["predicate"])
    assert kept.height == 1, f"the predicate matched {kept.height} of 4 labels, not 1"
    assert kept["label"][0] == pin["label"]
