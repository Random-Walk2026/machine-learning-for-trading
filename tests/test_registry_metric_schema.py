# 中文说明
# 指标表的结构不得取决于此前写入了哪些数据。
#
# ``_upsert_wide_metrics`` 首次遇到未知指标名时会添加一列。
# 这使案例能够登记自己的辅助指标，也导致不同注册库的表结构出现差异：
# 从未登记过回测的注册库中，``backtest_metrics`` 有 22 列，登记过回测的则有 37 列。
# 每个读取置信带的笔记本都会抛出以下错误：
#
#     OperationalError: no such column: m.sharpe_ci95_lo
#
# 出错的恰恰是重置后刚创建的注册库，而重建正是从这里开始的。
# 现在，打开注册库时就会声明指标生成程序输出的全部列。如果生成程序新增了声明未覆盖的键，
# 这些测试就会失败。
"""A metric table's shape must not depend on what has been written into it.

``_upsert_wide_metrics`` adds a column the first time it sees a metric name it does not know.
That is what lets a case study register its own aux metrics, and it is also how the schema came
to differ between registries: ``backtest_metrics`` had 22 columns where no backtest had ever been
registered and 37 where one had. Every notebook that reads a confidence band raised

    OperationalError: no such column: m.sharpe_ci95_lo

against exactly the registries a reset had just created - which is where a rebuild starts. The
column set the producers emit is now declared when the registry is opened, and these tests fail
if a producer grows a key the declaration does not cover.
"""

from __future__ import annotations

import sqlite3

import numpy as np
import pytest

from case_studies.utils.registry.store import _open_registry

METRIC_TABLES = ("backtest_metrics", "backtest_fold_metrics", "prediction_metrics")


@pytest.fixture
def registry(tmp_path):
    db = _open_registry(tmp_path)
    yield db
    db.close()


def _columns(db: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in db.execute(f"PRAGMA table_info({table})").fetchall()}


class TestAnEmptyRegistryHasItsFullShape:
    @pytest.mark.parametrize(
        ("table", "band"),
        [
            ("backtest_metrics", "sharpe_ci95_lo"),
            ("backtest_fold_metrics", "sharpe_ci95_lo"),
            ("prediction_metrics", "ic_ci_lo"),
        ],
    )
    def test_a_band_column_exists_before_anything_is_written(self, registry, table, band):
        assert registry.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0
        assert band in _columns(registry, table)

    def test_the_query_that_failed_on_a_reset_registry_runs(self, registry):
        # 中文说明
        # 在空注册库上执行与每个 NN_backtest 笔记本中查询领先者时结构相同的查询。
        """The shape of the leader query in every NN_backtest notebook, against an empty registry."""
        registry.execute(
            """
            SELECT m.sharpe, m.sharpe_ci95_lo, m.sharpe_ci95_hi, m.psr_pvalue
            FROM backtest_metrics m
            JOIN backtest_runs b ON b.backtest_hash = m.backtest_hash
            WHERE b.stage = 'signal'
            """
        ).fetchall()

    def test_reopening_a_registry_declares_nothing_twice(self, tmp_path):
        first = _open_registry(tmp_path)
        shape = {table: _columns(first, table) for table in METRIC_TABLES}
        first.close()

        second = _open_registry(tmp_path)
        try:
            assert {table: _columns(second, table) for table in METRIC_TABLES} == shape
        finally:
            second.close()


class TestTheDeclarationCoversWhatTheProducersEmit:
    # 中文说明
    # 声明复制了指标生成程序输出的键，没有这项测试，声明即使过时也不会被发现。
    """The declaration is a copy of a producer's keys, so it goes stale silently without this."""

    def test_backtest_uncertainty_keys_are_all_declared(self, registry):
        from case_studies.utils.uncertainty import compute_backtest_uncertainty

        generator = np.random.default_rng(0)
        produced = compute_backtest_uncertainty(
            generator.normal(scale=0.01, size=500), periods_per_year=252, n_boot=50
        )

        assert produced, "the producer returned nothing, so this test would pass vacuously"
        for table in ("backtest_metrics", "backtest_fold_metrics"):
            assert set(produced) <= _columns(registry, table), (
                f"{table} cannot hold {sorted(set(produced) - _columns(registry, table))}; add "
                "them to _DECLARED_METRIC_COLUMNS in case_studies/utils/registry/store.py"
            )

    def test_the_ic_and_auc_blocks_are_all_declared(self, registry):
        # 中文说明
        # 从源码中读取这些键，因为实际生成它们需要一组拟合后得到的预测。
        """Read the keys out of the source, because producing them needs a fitted prediction set."""
        import ast
        import inspect

        from case_studies.utils.registry import metrics

        emitted = {
            key.value
            for node in ast.walk(ast.parse(inspect.getsource(metrics)))
            if isinstance(node, ast.Dict)
            for key in node.keys
            if isinstance(key, ast.Constant)
            and isinstance(key.value, str)
            and key.value.startswith(("ic_", "auc_"))
        }

        assert len(emitted) > 20, f"only found {len(emitted)} keys; the scan stopped working"
        assert emitted <= _columns(registry, "prediction_metrics"), (
            "prediction_metrics cannot hold "
            f"{sorted(emitted - _columns(registry, 'prediction_metrics'))}"
        )


def test_an_unknown_metric_is_still_added_on_write(registry):
    # 中文说明
    # 保留自动添加列的功能，因为案例自有的辅助指标不在任何声明中。
    """The auto-add stays: a case study's own aux metric is not part of any declaration."""
    from case_studies.utils.registry.store import _upsert_wide_metrics

    # 这里测试的是 ALTER 操作，而非引用完整性。如果构建实际插入操作所需的 run -> prediction
    # -> training 链，测到的反而是测试夹具。
    registry.execute("PRAGMA foreign_keys=OFF")
    _upsert_wide_metrics(
        registry, "backtest_metrics", {"backtest_hash": "bt1"}, {"cumulative_hedge_cost": 12.5}
    )

    assert registry.execute(
        "SELECT cumulative_hedge_cost FROM backtest_metrics WHERE backtest_hash = 'bt1'"
    ).fetchone() == (12.5,)
