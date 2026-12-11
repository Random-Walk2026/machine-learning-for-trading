# 中文说明
# 删除订单时，移除的是订单的剩余股数，而非最初提交的股数。
#
# `03_market_microstructure/03_itch_lob_analysis` 根据新增和移除消息自行计算订单流不平衡。ITCH 的 `D` 消息不含股数，因此必须推算删除的股数。如果直接取订单新增时的股数，那么凡是先前已经部分成交或部分撤单的订单，其已移除的股数都会被重复计算，从而夸大不平衡计算中买卖两侧的数量。
#
# CI 测试夹具无法覆盖这种情形：其中删除、撤单和成交消息的订单引用号互不重叠，因此夹具中没有任何订单先被部分移除、随后又被删除。为此，测试直接从笔记本源码中提取函数，并用确实覆盖该情形的数据框运行它。
"""A delete removes what is left of an order, not what the order was added with.

`03_market_microstructure/03_itch_lob_analysis` builds order flow imbalance by hand from
add and removal messages. ITCH `D` messages carry no share count, so their size has to be
derived. Deriving it as the original add double counts any order that was partially filled
or cancelled first, which inflates both sides of the imbalance.

The CI fixture cannot exercise this: its delete, cancel and execute reference numbers are
disjoint, so no fixture order is ever partially removed and then deleted. The function is
therefore read out of the notebook source and driven with frames that do cover it.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import polars as pl
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = REPO_ROOT / "03_market_microstructure" / "03_itch_lob_analysis.py"


@pytest.fixture(scope="module")
def enrich_removals() -> Any:
    # 中文说明
    # 直接从笔记本随附的源码中编译出其自身的 `_enrich_removals` 函数。
    """The notebook's own `_enrich_removals`, compiled out of the source it ships."""
    tree = ast.parse(NOTEBOOK.read_text(encoding="utf-8"))
    functions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_enrich_removals"
    ]
    assert functions, f"_enrich_removals is no longer defined in {NOTEBOOK}"
    namespace: dict[str, Any] = {"pl": pl}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(NOTEBOOK), "exec"), namespace)
    return namespace["_enrich_removals"]


def _registry() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "order_reference_number": pl.Series([1, 2, 3], dtype=pl.UInt64),
            "side": ["B", "S", "B"],
            "shares": pl.Series([500, 300, 100], dtype=pl.UInt32),
        }
    )


def _removals(rows: list[tuple[int, int, int | None, str]]) -> pl.DataFrame:
    timestamps, refs, removed, events = zip(*rows)
    return pl.DataFrame(
        {
            "timestamp": pl.Series(timestamps, dtype=pl.Int64),
            "order_reference_number": pl.Series(refs, dtype=pl.UInt64),
            "shares_removed": pl.Series(removed, dtype=pl.Int64),
            "event_type": list(events),
        }
    )


def _removed_per_order(enriched: pl.DataFrame) -> dict[int, int]:
    totals = enriched.group_by("order_reference_number").agg(pl.col("shares_removed").sum())
    return dict(zip(*totals.to_dict(as_series=False).values()))


def test_a_partially_filled_order_does_not_remove_more_than_it_added(enrich_removals) -> None:
    enriched = enrich_removals(
        _removals(
            [
                (10, 1, 300, "execute"),
                (20, 1, None, "delete"),
                (30, 2, None, "delete"),
                (15, 3, 40, "cancel"),
                (25, 3, 60, "execute"),
            ]
        ),
        _registry(),
    )
    # 订单 1 最初提交了 500 股，已成交 300 股，因此删除时移除剩余的 200 股。
    # 如果按最初的股数计算删除量，就会从一笔 500 股的订单中累计移除 800 股。
    assert _removed_per_order(enriched) == {1: 500, 2: 300, 3: 100}
    delete = enriched.filter(
        (pl.col("order_reference_number") == 1) & (pl.col("event_type") == "delete")
    )
    assert delete["shares_removed"].to_list() == [200]


def test_a_delete_only_frame_is_sized_from_the_registry(enrich_removals) -> None:
    # 中文说明
    # 如果没有载入任何撤单或成交消息，数据框中就根本没有 `shares_removed` 这一列。
    """`shares_removed` is absent entirely when no cancel or execution was loaded."""
    enriched = enrich_removals(
        pl.DataFrame(
            {
                "timestamp": pl.Series([30], dtype=pl.Int64),
                "order_reference_number": pl.Series([2], dtype=pl.UInt64),
                "event_type": ["delete"],
            }
        ),
        _registry(),
    )
    assert enriched["shares_removed"].to_list() == [300]


def test_a_delete_sorts_after_a_partial_that_shares_its_timestamp(enrich_removals) -> None:
    # 中文说明
    # 即使时间戳相同，也必须先计入成交股数，再确定随后删除的股数。
    """Tied timestamps must not let the delete be sized before the fill it follows."""
    enriched = enrich_removals(
        _removals([(10, 1, None, "delete"), (10, 1, 300, "execute")]),
        _registry(),
    )
    assert _removed_per_order(enriched) == {1: 500}


def test_removals_exceeding_the_add_leave_the_delete_at_zero(enrich_removals) -> None:
    enriched = enrich_removals(
        _removals([(10, 3, 150, "execute"), (20, 3, None, "delete")]),
        _registry(),
    )
    assert _removed_per_order(enriched) == {3: 150}
