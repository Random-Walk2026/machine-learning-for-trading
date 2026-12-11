# 中文说明
# 在指定成员集合范围内读取基线时，如果结果为空，必须说明问题所在，不能因除以零而报错。
#
# `sp500_equity_option_analytics/14_backtest` 根据注册库中各成员集合发布的预测集限定基线读取范围。读取结果为空时，接下来使用它的是以下表达式：
#
#     100 * all_baselines.filter(pl.col("sharpe") > 0).height / len(all_baselines)
#
# 因此运行以 `ZeroDivisionError: division by zero` 失败，看起来像是分析代码有缺陷。实际原因是，这些集合已生效，共有 30 个已注册成员，但没有一个成员有信号回测。夹具只生成到阶段 08，而模型笔记本在阶段 06 和 07 声明的成员集合没有经过任何回测。
#
# 这里从笔记本中直接提取并执行拒绝继续运行的代码，而不另写一份相同逻辑。因此，如果笔记本不再包含这段代码，测试就无法通过。
"""An empty population-scoped baseline read must say what is wrong, not divide by zero.

`sp500_equity_option_analytics/14_backtest` scopes its baseline read by the prediction
sets the registry's populations publish. When that read comes back empty the next thing
to touch it is

    100 * all_baselines.filter(pl.col("sharpe") > 0).height / len(all_baselines)

so the run failed as `ZeroDivisionError: division by zero`, which reads like a defect in
the analysis. It was not: the populations were in force with 30 registered members, none
of which carried a signal backtest, because the fixture had been generated through stage
08 and nothing backtests a population the model notebooks declare at stage 06 and 07.

The refusal is lifted out of the notebook and executed here, rather than restated, so this
cannot pass against a notebook that no longer carries it.
"""

from __future__ import annotations

import ast
from pathlib import Path

import polars as pl
import pytest

NOTEBOOK = (
    Path(__file__).parent.parent
    / "case_studies"
    / "sp500_equity_option_analytics"
    / "14_backtest.py"
)
GUARD_TEST = "CURRENT_MEMBERS is not None and all_baselines.is_empty()"


def _lift_guard(source: str) -> str:
    # 中文说明
    # 根据判断条件定位笔记本自身用于拒绝继续运行的代码块，返回其源码。
    """The notebook's own refusal block, as source, found by what it tests."""
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.If) and ast.unparse(node.test) == GUARD_TEST:
            return ast.unparse(node)
    raise AssertionError(
        f"no top-level `if {GUARD_TEST}:` in {NOTEBOOK.name}; the baseline read is "
        f"unguarded and an empty population-scoped read will divide by zero"
    )


class _Explorer:
    # 中文说明
    # 只提供拒绝逻辑用到的信息：注册库中的信号回测记录数。
    """Only what the refusal uses: the count of signal rows in the registry."""

    def __init__(self, signal_rows: int) -> None:
        self._rows = signal_rows

    def specs(self, stages):  # noqa: ARG002 - the guard passes "signal"
        return pl.DataFrame(
            {"backtest_hash": [f"b{i}" for i in range(self._rows)]},
            schema={"backtest_hash": pl.Utf8},
        )


def _run_guard(*, members, baselines_height: int, signal_rows: int, populations):
    namespace = {
        "CURRENT_MEMBERS": members,
        "CURRENT_POPULATIONS": populations,
        "all_baselines": pl.DataFrame(
            {"sharpe": [0.1] * baselines_height}, schema={"sharpe": pl.Float64}
        ),
        "explorer": _Explorer(signal_rows),
        "pl": pl,
    }
    exec(_lift_guard(NOTEBOOK.read_text()), namespace)  # noqa: S102


def test_the_notebook_carries_the_guard():
    # 中文说明
    # 修复前的笔记本没有这样的代码块，因此该测试会失败。
    """Fails on the pre-fix notebook, where no such block exists."""
    assert GUARD_TEST in _lift_guard(NOTEBOOK.read_text())


def test_a_population_whose_members_have_no_backtest_is_refused():
    with pytest.raises(RuntimeError) as excinfo:
        _run_guard(
            members=frozenset(f"m{i}" for i in range(30)),
            baselines_height=0,
            signal_rows=52,
            populations=["seoa-gbm-validation-v1", "seoa-linear-validation-v1"],
        )
    message = str(excinfo.value)
    # 下一位读到这条消息的人需要知道读取范围、成员数量，以及注册库并非空库。
    assert "30" in message, message
    assert "52" in message, message
    assert "seoa-gbm-validation-v1" in message, message
    assert "seoa-linear-validation-v1" in message, message


def test_the_refusal_does_not_degrade_to_a_pass():
    # 中文说明
    # 限定范围后若读取结果为空，必须中止笔记本，不能将其作为结果汇总。
    """An empty scoped read must stop the notebook, not be summarised as a result."""
    with pytest.raises(RuntimeError):
        _run_guard(
            members=frozenset({"m0"}),
            baselines_height=0,
            signal_rows=1,
            populations=["p"],
        )


def test_a_populated_read_is_not_refused():
    # 中文说明
    # 前提是，只有读取结果为空才会触发保护检查，成员集合本身的存在不会触发它。
    """The premise: the guard fires on emptiness, not on the population existing."""
    _run_guard(
        members=frozenset({"m0"}),
        baselines_height=3,
        signal_rows=52,
        populations=["p"],
    )


def test_an_unscoped_read_is_not_refused():
    # 中文说明
    # 没有成员集合就不做筛选，这是测试夹具或全新克隆的仓库可能具有的状态，并非故障。
    """No populations means no filter, which is a fixture or a clean clone, not a fault."""
    _run_guard(members=None, baselines_height=0, signal_rows=52, populations=[])
