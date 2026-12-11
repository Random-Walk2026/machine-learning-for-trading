# 中文说明
# 各层级的筛选条件只定义一次，每个条件选中的行都与其镜像键指定的完全一致。
#
# `18_strategy_analysis` 自行推导组群和配对指标所需的输入，不依赖
# `20_strategy_synthesis`，因此同一套固定筛选条件过去写了两遍：一份是章节使用的
# `_CLUSTER_RUNG_RESTRICTIONS`，另一份是案例研究笔记本使用的 `RUNG_PINS`。
# 两者都会写入 `backtest_paired_metrics`。同一套筛选条件的两份定义会悄然产生偏差，
# 而输出看不出这种偏差：条件设错不会报错，只会选中另一个载体，
# 并以同样肯定的方式报告结果。
#
# 本文件过去会解析章节中的字面量，并将其与另一份定义进行比较，以确保两份定义一致。
# 现在章节直接导入 `RUNG_PINS`，因此测试检查的是章节是否仍在导入它，
# 以及是否又出现了另一份字面量定义。这项检查严格强于旧版：旧版只能在有人引入分歧后
# 才发现问题。
#
# 真值表仍然保留，因为筛选条件还有一处重复，无法通过导入来消除：
# 每个条目除了表达式本身，还保存了普通的 `universe_filter` / `exit_at_max_days` / `label` 值，
# 供无法接收 Polars 表达式的 SQL 路径使用。这两种表示可能不一致，
# 因此比较的是它们实际选中的行，而不只是检查定义。
"""The rung pins are defined once, and each pin selects exactly what its mirror keys say.

`18_strategy_analysis` derives its own cohort and paired-metric inputs rather than depending on
`20_strategy_synthesis`, so the pinned selection used to be written down twice: once as
`_CLUSTER_RUNG_RESTRICTIONS` for the chapter, once as `RUNG_PINS` for the case-study notebooks.
Both write `backtest_paired_metrics`. Two definitions of one selection drift silently and the
drift is invisible in output - a wrong pin does not fail, it selects a different carrier and
reports it with equal confidence.

This file used to pin the duplication by parsing the chapter's literal and comparing it. The
chapter imports `RUNG_PINS` now, so what is checked is that it still does and that no rival
literal has reappeared. That is strictly stronger: the earlier version could only notice a
divergence after someone introduced one.

The truth table stays, because the other half of a pin is still duplicated in a way no import
removes: each entry carries plain `universe_filter` / `exit_at_max_days` / `label` values for
the SQL paths that cannot take a polars expression, beside the expression itself. Those two
halves can disagree, so they are compared by selection rather than by inspection.
"""

from __future__ import annotations

import ast
from pathlib import Path

import polars as pl
import pytest

from case_studies.utils.paired_metrics import RUNG_PINS

CH20 = Path(__file__).resolve().parents[1] / "20_strategy_synthesis" / "01_aggregate_synthesis.py"


def test_chapter_20_imports_the_pins_rather_than_restating_them() -> None:
    source = CH20.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(CH20))

    imported = any(
        isinstance(node, ast.ImportFrom)
        and node.module == "case_studies.utils.paired_metrics"
        and any(alias.name == "RUNG_PINS" for alias in node.names)
        for node in ast.walk(tree)
    )
    assert imported, (
        f"{CH20.name} no longer imports RUNG_PINS from paired_metrics. If it has gone back to "
        "defining its own table, the two will drift and each will overwrite the other's "
        "backtest_paired_metrics rows with a differently-selected lineage."
    )

    # 导入后再用同名赋值覆盖它，仍然是重复定义，只是两份定义用了同一个名字。
    rival = [
        node
        for node in tree.body
        if (isinstance(node, ast.AnnAssign) and getattr(node.target, "id", None) == "RUNG_PINS")
        or (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "RUNG_PINS" for t in node.targets)
        )
    ]
    assert not rival, f"{CH20.name} imports RUNG_PINS and then reassigns it"


# 这里列出筛选条件能区分的所有组合。`exit_at_max_days` 同时取空值和非空值，
# 因为 sp500_options 根据它是否为空来筛选。`universe_filter` 包含筛选条件指定的两个值，
# 还包含层级 1 和层级 2 共用的 "full"。`label` 区分 nasdaq 在成本可行范围内进行参数扫描时
# 涉及的四个标签。表中也包含 `family`，这样一来，如果某个条件按其标量表示无法表达的列
# 进一步筛选，下面的超集检查就应当发现。
_TRUTH_TABLE = pl.DataFrame(
    [
        {"universe_filter": uf, "family": fam, "exit_at_max_days": exit_days, "label": label}
        for uf in ("full", "liquid", "cost_feasible", None)
        for fam in ("ensemble", "linear", None)
        for exit_days in (None, 5)
        for label in ("fwd_ret_5m", "fwd_ret_15m", "fwd_ret_60m", "ret_to_expiry", None)
    ],
    schema={
        "universe_filter": pl.String,
        "family": pl.String,
        "exit_at_max_days": pl.Int64,
        "label": pl.String,
    },
)


@pytest.mark.parametrize("case_study", sorted(RUNG_PINS))
def test_the_predicate_agrees_with_its_scalar_mirror(case_study: str) -> None:
    # 中文说明
    # 表达式和与它并列保存的普通值必须选中相同的行。
    #
    # 如果只比较两者引用的列或包含的字面量，即使谓词选中的是恰好相反的集合，也能通过检查。
    # 因此，要对筛选条件能区分的每一种组合分别求值，再比较结果。
    # 这能发现筛选条件声明了某个键、谓词却漏掉它的问题。实际发生的正是这种错误：
    # nasdaq 的谓词匹配了三个标签，而其标量表示只指定了一个。
    """The expression and the plain values beside it must select the same rows.

    Comparing the columns they mention or the literals they contain would pass on a predicate
    that picks the opposite set, so they are compared by evaluating both over every combination
    the pins can tell apart. A pin omitting a key it declares is the failure this catches - and
    it is the one that was live: nasdaq's predicate matched three labels while its scalar half
    named one.
    """
    pin = RUNG_PINS[case_study]

    # 只考虑谓词实际约束的列。标量键指向谓词忽略的列，并不意味着两者不一致：
    # `exit_at_max_days: None` 对 sp500_options 表示“必须为空”，
    # 因为其谓词明确规定了这一点；对 nasdaq100 则表示“不适用”，因为其股票没有到期日。
    # 字典无法区分这两种含义，因此由谓词确定哪些列在检查范围内，
    # 并且只在这些列上核对镜像条件。
    constrained = set(pin["predicate"].meta.root_names())

    mirror = pl.lit(True)
    if "universe_filter" in constrained and "universe_filter" in pin:
        mirror = mirror & (pl.col("universe_filter") == pin["universe_filter"])
    if "label" in constrained and "label" in pin:
        mirror = mirror & (pl.col("label") == pin["label"])
    if "exit_at_max_days" in constrained and pin.get("exit_at_max_days", "unset") is None:
        mirror = mirror & pl.col("exit_at_max_days").is_null()

    by_predicate = _TRUTH_TABLE.select(pin["predicate"].alias("hit"))["hit"]
    by_mirror = _TRUTH_TABLE.select(mirror.alias("hit"))["hit"]

    # 谓词可以在镜像条件所能表达的范围内进一步筛选，因此镜像条件选中的行集必须是谓词所选行集的
    # 超集，方向不能颠倒。目前没有筛选条件利用这一余地：过去只有 nasdaq 的
    # `family` 子句用到它，而该子句已被移除。
    escaped = _TRUTH_TABLE.filter(by_predicate.fill_null(False) & ~by_mirror.fill_null(False))
    assert escaped.is_empty(), (
        f"{case_study}: the predicate selects rows its scalar half excludes\n{escaped}"
    )
    assert by_predicate.fill_null(False).any(), (
        f"{case_study}: the pin matches no row in the truth table, so the check above is vacuous"
    )
    # 镜像条件本身也必须有实际约束：如果标量部分没有施加任何限制，
    # 那么无论谓词是什么，超集检查都能通过。
    assert not by_mirror.fill_null(False).all(), (
        f"{case_study}: the scalar half excludes no row, so it constrains nothing"
    )
