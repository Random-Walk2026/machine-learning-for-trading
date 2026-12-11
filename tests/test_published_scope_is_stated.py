# 中文说明
# 发布数值时，发布者必须说明计算该数值时使用的数据范围。
#
# ``populate_paired_metrics`` 和 ``compute_and_register`` 各写入一张表，
# 策略分析笔记本会将表中的数据作为自身的结果输出。这两个函数有三个关键字参数，
# 决定了这些数值涵盖登记库中的哪些行：
#
# * ``prediction_hashes`` — 案例研究仍然认可的预测总体，
# * ``carrier`` — 案例研究报告的策略谱系，而非按原始夏普比率重新排名后选出的谱系，
# * ``replace_all`` — 本次写入的是完整快照，还是在现有内容上追加数据。
#
# 过去每个参数都是可选的，默认取最大范围，因此省略参数也能通过类型检查、
# 正常运行并得出看似合理的数值。但只要登记库含有笔记本未报告的内容，
# 这些数值就会出错。下面的测试调用这两个生成结果的函数，
# 并断言未声明范围的调用根本无法执行。
"""What a published number is computed over has to be stated by its publisher.

``populate_paired_metrics`` and ``compute_and_register`` each write a table that a
strategy-analysis notebook prints as its own result. Three of their keyword arguments
decide which registry rows those numbers cover:

* ``prediction_hashes`` — the population the case study still stands behind,
* ``carrier`` — the lineage the case study reports, rather than a raw-Sharpe re-rank,
* ``replace_all`` — whether the write is a snapshot or an addition to what is there.

Each one used to be optional with the widest possible scope as its default, so omitting
it type-checked, ran, and produced plausible numbers that were wrong exactly when the
registry held something the notebook does not report. The tests below drive the two
producers and assert that a call which states no scope does not run at all.
"""

from __future__ import annotations

import polars as pl
import pytest

from case_studies.utils import cohort_metrics, paired_metrics
from case_studies.utils.uncertainty import STAGE_SEQUENCE


class _Explorer:
    # 中文说明
    # ``BacktestExplorer`` 的最简替身，用于记录每次查询指定的范围。
    """Minimal ``BacktestExplorer`` stand-in that records the scope it was queried under."""

    def __init__(self) -> None:
        self.scopes: list[object] = []

    def best(self, **kwargs):
        self.scopes.append(kwargs.get("prediction_hashes"))
        return pl.DataFrame(
            {
                "backtest_hash": ["bt_leader"],
                "prediction_hash": ["pred_leader"],
                "label": ["fwd_ret_5d"],
                "sharpe": [1.0],
            }
        )

    def champion_lineage(self, prediction_hash):
        blocks = {
            "signal": {"signal": {"method": "top_k"}},
            "allocation": {"allocation": {"method": "risk_parity"}},
            "risk_overlay": {"risk": {"name": "trailing_5pct"}},
            "cost_sensitivity": {"costs": {"commission_bps": 5}},
        }
        lineage: dict = {}
        carried: dict = {}
        for stage in STAGE_SEQUENCE:
            carried = {**carried, **blocks[stage]}
            lineage[stage] = {"backtest_hash": f"bt_{stage}", "_strategy": dict(carried)}
        return lineage


@pytest.fixture
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    # 中文说明
    # 让生成结果的函数不访问真实登记库；此处验证的是调用方式，而非计算结果。
    """Keep the producer off the real registry; this is about the call, not the numbers."""
    monkeypatch.setattr(paired_metrics, "_populate_pair", lambda *a, **k: {"kind": a[3]})
    monkeypatch.setattr(paired_metrics, "_aligned_returns", lambda cs, h: None)
    monkeypatch.setattr(paired_metrics, "_val_rank1_carrier", lambda *a, **k: None)
    monkeypatch.setattr(paired_metrics, "_holdout_lineage_for", lambda *a, **k: None)
    monkeypatch.setattr(paired_metrics, "_benchmark_returns_from_artifact", lambda *a, **k: None)
    monkeypatch.setattr(paired_metrics, "register_paired_metrics", lambda *a, **k: None)
    monkeypatch.setattr(paired_metrics, "_drop_retired_generations", lambda cs, df: df)


def test_the_paired_producer_will_not_run_without_a_stated_scope(offline: None) -> None:
    # 中文说明
    # 三个参数全部省略时，调用必须失败，不能退回到使用整个登记库。
    #
    # 修复前，这次调用会返回完整的配对记录列表：每个范围参数都默认取最大范围，
    # 因此笔记本只要漏掉一个参数，发布的数值就会把它未报告的行也纳入计算，
    # 而且没有任何地方会指出这一点。
    """Omitting all three has to fail, not fall back to the whole registry.

    Pre-fix this call returned a full list of pair rows: every scope argument defaulted
    to the widest reading, so a notebook that forgot one published a number computed
    over rows it does not report and nothing anywhere said so.
    """
    with pytest.raises(TypeError) as excinfo:
        paired_metrics.populate_paired_metrics(
            "unit_cs", _Explorer(), periods_per_year=252, verbose=False
        )

    message = str(excinfo.value)
    for name in ("prediction_hashes", "carrier", "replace_all"):
        assert name in message, f"{name} is a scope the caller has to state"


def test_the_cohort_producer_will_not_run_without_a_stated_scope() -> None:
    # 中文说明
    # ``compute_and_register`` 根据给定总体计算 K，因此必须向它提供一个总体。
    #
    # 修复前，此调用会返回一个计数字典，其中的计数涵盖登记库中的所有预测集，
    # 包括已退役的各代预测集。笔记本在计数下方输出的折减夏普比率，
    # 因此也针对案例研究从未报告过的试验作了调整。
    """``compute_and_register`` computes K over its population, so it must be given one.

    Pre-fix this returned a populated count dict computed over every prediction set in
    the registry, retired generations included, and the deflated Sharpe that a notebook
    prints below it was adjusted for trials the case study never reported.
    """
    with pytest.raises(TypeError) as excinfo:
        cohort_metrics.compute_and_register("unit_cs", verbose=False)

    assert "prediction_hashes" in str(excinfo.value)


def test_the_whole_registry_is_reachable_only_by_naming_it(offline: None) -> None:
    # 中文说明
    # 哨兵值不能只是给原来的默认值换个名字：它必须传递到查询环节，让查询读取整个登记库。
    #
    # 此测试验证了上述两个测试的前提。如果明确请求整个登记库却不能像以前一样
    # 读到全部记录，那么将参数改为必填就会改变现有调用方实际计算的内容，
    # 而不只是改变它们声明范围的方式。
    """The sentinel is not a rename of the default: it has to reach the query as the wide read.

    Guards the premise of the two tests above. If asking for the whole registry did not
    still produce the whole-registry read, making the argument required would have
    changed what the surviving callers compute rather than only how they say it.
    """
    from case_studies.utils.uncertainty import ENTIRE_REGISTRY, NO_CARRIER

    explorer = _Explorer()
    paired_metrics.populate_paired_metrics(
        "unit_cs",
        explorer,
        periods_per_year=252,
        verbose=False,
        prediction_hashes=ENTIRE_REGISTRY,
        carrier=NO_CARRIER,
        replace_all=False,
    )
    assert explorer.scopes and all(scope is None for scope in explorer.scopes)

    scoped = _Explorer()
    paired_metrics.populate_paired_metrics(
        "unit_cs",
        scoped,
        periods_per_year=252,
        verbose=False,
        prediction_hashes=["pred_leader"],
        carrier=NO_CARRIER,
        replace_all=False,
    )
    assert scoped.scopes and all(scope == ["pred_leader"] for scope in scoped.scopes)


@pytest.mark.parametrize("omitted", ["prediction_hashes", "carrier", "replace_all"])
def test_each_scope_is_required_on_its_own(offline: None, omitted: str) -> None:
    # 中文说明
    # 即使已指定三个参数中的两个，第三个仍不可省略。
    """Naming two of the three does not excuse the third."""
    from case_studies.utils.uncertainty import ENTIRE_REGISTRY, NO_CARRIER

    stated = {
        "prediction_hashes": ENTIRE_REGISTRY,
        "carrier": NO_CARRIER,
        "replace_all": False,
    }
    del stated[omitted]

    with pytest.raises(TypeError, match=omitted):
        paired_metrics.populate_paired_metrics(
            "unit_cs", _Explorer(), periods_per_year=252, verbose=False, **stated
        )
