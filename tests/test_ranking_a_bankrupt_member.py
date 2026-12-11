# 中文说明
# 破产的回测排在末位；若有回测缺少应有的测量结果，整组排名仍会被拒绝。
#
# 对于账户净值已降至零的路径，破产停机机制会有意将 `sharpe` 记为空值，因为破产路径不应产生可用于排名的夏普比率。`rank_by_validation_sharpe` 过去将空的夏普比率一律解读为“未测量”，因而拒绝为整组回测排名。这样一来，一轮参数扫描中即使有多个未破产的成员，只要有一个成员破产，最终就没有任何成员获得排名。CI 运行 34157373964 中观察到了这一问题：可行性问题修复后，参数扫描得以登记实际发生交易的回测，cme_futures 的 14_portfolio_management、15_risk_management、16_costs 和 19_strategy_analysis 都因排名被拒绝而失败。
"""A bankrupt backtest ranks last; an unmeasured one still refuses the ranking.

The ruin stop registers `sharpe` as null for a
path whose equity reached zero, on purpose - a bankrupt path must not produce a
rankable Sharpe. `rank_by_validation_sharpe` read a null Sharpe as "not measured"
and refused the whole ranking, so a sweep with one bankrupt member and several
solvent ones ranked nothing at all. Measured on CI run 34157373964, where
cme_futures 14_portfolio_management, 15_risk_management, 16_costs and
19_strategy_analysis all failed at that refusal once the feasibility fix let the sweep register
backtests that trade.
"""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl
import pytest

from case_studies.cme_futures.research_workflow import rank_by_validation_sharpe


@dataclass(frozen=True)
class _Result:
    hash: str


class _Backtests:
    def __init__(self, table: pl.DataFrame) -> None:
        self._table = table

    def table(self, *, include_preview: bool = False) -> pl.DataFrame:
        return self._table


class _Study:
    def __init__(self, table: pl.DataFrame) -> None:
        self.backtests = _Backtests(table)


def _table(rows: list[tuple[str, float | None, float | None]], *, with_ruin: bool = True):
    data = {
        "backtest_hash": [r[0] for r in rows],
        "sharpe": [r[1] for r in rows],
    }
    if with_ruin:
        data["ruin"] = [r[2] for r in rows]
    return pl.DataFrame(data, schema_overrides={"sharpe": pl.Float64, "ruin": pl.Float64})


def _rank(rows, hashes, *, with_ruin=True):
    study = _Study(_table(rows, with_ruin=with_ruin))
    return [r.hash for r in rank_by_validation_sharpe(study, [_Result(h) for h in hashes])]


def test_a_bankrupt_member_ranks_last_instead_of_refusing_the_set() -> None:
    # 中文说明
    # 一个成员破产，另外两个未破产，三个成员都应获得排名，不应报错。
    """One ruined member and two solvent ones is a ranking of three, not an error."""
    rows = [("solid", 1.2, 0.0), ("broke", None, 1.0), ("better", 2.0, 0.0)]
    assert _rank(rows, ["solid", "broke", "better"]) == ["better", "solid", "broke"]


def test_the_bankrupt_member_is_never_the_selection() -> None:
    # 中文说明
    # `best_validation_sharpe` 选取排名首位的成员，因此防止选中破产成员，全靠把它排在末位。
    """`best_validation_sharpe` takes the head, so last is the whole protection."""
    rows = [("broke", None, 1.0), ("thin", -0.4, 0.0)]
    assert _rank(rows, ["broke", "thin"])[0] == "thin"


def test_several_bankrupt_members_keep_a_deterministic_order() -> None:
    # 中文说明
    # 无法按夏普比率排名的成员之间按标识符打破平局，与可排名成员之间的处理方式相同。
    """Ties among the unrankable break on identity, as they do among the rankable."""
    rows = [("b", None, 1.0), ("a", None, 1.0), ("live", 0.1, 0.0)]
    assert _rank(rows, ["b", "a", "live"]) == ["live", "a", "b"]


def test_a_null_sharpe_without_the_ruin_flag_still_refuses() -> None:
    # 中文说明
    # 未测量是夏普比率为空的另一个原因，这种回测仍属于异常运行。
    """That is the other reason a Sharpe is null, and it is still a broken run."""
    rows = [("measured", 0.5, 0.0), ("unmeasured", None, 0.0)]
    with pytest.raises(ValueError, match="no validation Sharpe recorded"):
        _rank(rows, ["measured", "unmeasured"])


def test_a_null_ruin_flag_is_not_a_bankruptcy() -> None:
    # 中文说明
    # 该列为空表示回测发生在开始记录这项指标之前，不能据此认定回测未破产。
    """Null in that column means the run predates the measurement, not that it survived."""
    rows = [("measured", 0.5, None), ("unmeasured", None, None)]
    with pytest.raises(ValueError, match="no validation Sharpe recorded"):
        _rank(rows, ["measured", "unmeasured"])


def test_a_registry_without_the_column_keeps_the_old_rule() -> None:
    # 中文说明
    # 这份登记表写于引入破产停机机制之前，根本没有 `ruin` 列，因此夏普比率为空只有一种含义。
    """Written before the ruin stop: no `ruin` column at all, so a null Sharpe means one thing."""
    rows = [("measured", 0.5, None), ("unmeasured", None, None)]
    with pytest.raises(ValueError, match="no validation Sharpe recorded"):
        _rank(rows, ["measured", "unmeasured"], with_ruin=False)


def test_an_all_solvent_ranking_is_unchanged() -> None:
    # 中文说明
    # 在所有成员均未破产这一常见情形下，排序结果必须与引入破产标记列之前完全相同。
    """The common case has to sort exactly as it did before the ruin column existed."""
    rows = [("mid", 1.0, 0.0), ("top", 3.0, 0.0), ("low", -1.0, 0.0)]
    assert _rank(rows, ["mid", "top", "low"]) == ["top", "mid", "low"]
