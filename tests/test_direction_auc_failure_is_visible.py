# 中文说明
# direction_label 为 NULL 时，要能分辨它属于哪一种 NULL。
#
# 过去，这一列用相同的值表达了两种截然不同的含义。`fwd_ret_24h` 没有声明配套的方向
# 标签，因此它的 NULL 表示“没有可供评分的标签”，这对每个模型族都成立。
# `crypto_perps_funding` 中的每次 `deep_learning` 运行也都写入了 NULL，但在这里，NULL 表示“已声明
# 配套标签，按该标签评分时却抛出了异常”。几个月来，120 个预测集中的 120 个都是如此，
# 唯一的痕迹是 `logger.warning` 写入 papermill 日志的一条警告，而运行成功后，测试框架就会删除该日志。
#
# 这种歧义影响了对结果的解读：修复连接后才发现，21 个结果显著的预测集中，有 20 个的 AUC
# *低于* 0.5，且置信区间不包含 0.5。空白让读者以为没有结果，
# 实际结果却是“这个模型把下跌排在了更高的位置”。
#
# 共有三种状态，下面的测试逐一验证：计算成功、因无法计算而跳过、抛出异常。
"""A NULL direction_label says which kind of NULL it is.

The column carried two opposite claims behind one face. `fwd_ret_24h` declares no direction
sibling, so its NULL means "there is nothing to score against" - correct, in every family.
Every `deep_learning` run in `crypto_perps_funding` also wrote NULL, and there it meant "a
sibling is declared and scoring against it raised". 120 of 120 sets, for months, with the
only trace a `logger.warning` into a papermill log the harness deletes when the run succeeds.

The ambiguity was not cosmetic: once the join was repaired, 20 of the 21 significant sets
turned out to sit *below* 0.5 with confidence intervals excluding it. A blank told a reader
nothing was there when the answer was "this model ranks down-moves higher".

Three states, and the tests below pin each: computed, declined, raised.
"""

from __future__ import annotations

import datetime as dt

import polars as pl
import pytest

from case_studies.utils.registry.metrics import compute_prediction_fold_metrics

_SYMBOLS = ("BTC", "ETH", "SOL", "ADA", "DOT", "AVAX", "LINK", "XRP")


def _panel(n: int) -> tuple[list[dt.datetime], list[str]]:
    start = dt.datetime(2024, 1, 1)
    stamps = [start + dt.timedelta(hours=8 * i) for i in range(n)]
    return (
        [s for s in stamps for _ in _SYMBOLS],
        [sym for _ in stamps for sym in _SYMBOLS],
    )


def _predictions(n: int = 200, unit: str = "ms") -> pl.DataFrame:
    stamps, symbols = _panel(n)
    width = len(_SYMBOLS)
    return pl.DataFrame(
        {
            "timestamp": stamps,
            "symbol": symbols,
            "fold_id": [0] * (n * width),
            "y_true": [(j - width / 2) / width for _ in range(n) for j in range(width)],
            "y_score": [j / width for _ in range(n) for j in range(width)],
        }
    ).with_columns(pl.col("timestamp").cast(pl.Datetime(unit, "UTC")))


def _direction(n: int = 200, unit: str = "ms") -> pl.DataFrame:
    stamps, symbols = _panel(n)
    width = len(_SYMBOLS)
    return pl.DataFrame(
        {
            "timestamp": stamps,
            "symbol": symbols,
            "fwd_dir_8h": [1 if j >= width // 2 else 0 for _ in range(n) for j in range(width)],
        }
    ).with_columns(pl.col("timestamp").cast(pl.Datetime(unit, "UTC")))


def _headline(predictions, direction_labels, direction_col):
    headline, _ = compute_prediction_fold_metrics(
        predictions,
        direction_labels=direction_labels,
        direction_col=direction_col,
        task_type="regression",
    )
    return headline


def test_a_computed_direction_auc_records_no_error():
    headline = _headline(_predictions(), _direction(), "fwd_dir_8h")

    assert headline["direction_label"] == "fwd_dir_8h"
    assert headline["direction_label_error"] is None


def test_a_raising_join_records_why():
    # 中文说明
    # 正是这种情况掩盖了 120 次运行中的问题：已声明配套方向标签，按该标签评分时却抛出了异常。
    """The shape that hid 120 runs: a sibling declared, and scoring against it raised."""
    unjoinable = _direction().with_columns(pl.col("timestamp").dt.strftime("%Y-%m-%dT%H:%M:%S"))

    headline = _headline(_predictions(), unjoinable, "fwd_dir_8h")

    assert "direction_label" not in headline, "a failed run must not claim a direction label"
    assert "cannot align join key" in headline["direction_label_error"]
    assert headline["direction_label_error"].startswith("TypeError: ")


def test_a_declined_computation_is_distinguishable_from_a_raise():
    # 中文说明
    # 第三种状态：已声明标签，可以连接，但无法计算。以前这种情况也不会给出提示。
    """The third state: declared, joinable, and not computable. Also formerly silent."""
    headline = _headline(_predictions(n=4), _direction(n=4), "fwd_dir_8h")

    assert "direction_label" not in headline
    assert "not computable" in headline["direction_label_error"]


def test_no_declared_sibling_writes_no_error_at_all():
    # 中文说明
    # `fwd_ret_24h` 对应的 NULL。没有请求计算方向指标，自然也就没有计算失败。
    """`fwd_ret_24h`'s NULL. Nothing was asked for, so nothing failed."""
    headline = _headline(_predictions(), None, None)

    assert "direction_label" not in headline
    assert "direction_label_error" not in headline


def test_the_error_is_bounded():
    # 中文说明
    # 指标表中的一行并非日志，而一条 polars 表结构错误消息就可长达数百个字符。
    """A metrics row is not a log; a polars schema error runs to hundreds of characters."""
    unjoinable = _direction().with_columns(pl.col("timestamp").dt.strftime("%Y-%m-%dT%H:%M:%S"))

    message = _headline(_predictions(), unjoinable, "fwd_dir_8h")["direction_label_error"]

    assert len(message) <= 300
    assert "\n" not in message, "a newline in a metrics cell reads as a broken row"


def test_the_column_is_declared_text_not_inferred():
    # 中文说明
    # 新建注册库时，必须由 DDL 指定该列的类型，不能根据最先写入的值推断。
    #
    # `_upsert_wide_metrics` 会自动添加未知的指标列，并根据 None 推断出 REAL 类型，
    # 而正常运行时写入的恰好就是 None。因此，如果不显式声明该列，
    # 之后的每条消息都会被写入一个数值列。
    """A fresh registry must type it from the DDL, not from whichever value lands first.

    `_upsert_wide_metrics` auto-adds an unknown metric column and infers REAL from a None -
    which is exactly what a healthy run writes - so leaving it undeclared would put every
    later message in a numeric column.
    """
    import sqlite3

    from case_studies.utils.registry.store import REGISTRY_SCHEMA_SQL

    db = sqlite3.connect(":memory:")
    db.executescript(REGISTRY_SCHEMA_SQL)
    types = {
        row[1]: (row[2] or "").upper()
        for row in db.execute("PRAGMA table_info(prediction_metrics)")
    }

    assert types.get("direction_label_error") == "TEXT"


def test_an_existing_registry_gains_the_column():
    # 中文说明
    # 这是针对已有注册库的迁移测试。
    """The migration half, for the registries that already exist."""
    import sqlite3

    from case_studies.utils.registry.store import REGISTRY_SCHEMA_SQL, _migrate_registry

    db = sqlite3.connect(":memory:")
    db.executescript(REGISTRY_SCHEMA_SQL)
    # 按当时的方式构建一个早于该列的注册库，而不是现在再把列删掉：
    # 执行 DROP COLUMN 时，SQLite 会重新解析已存储的 CREATE 语句，因此
    # 删除列无法准确模拟从未有过该列的情况。
    db.execute("DROP TABLE prediction_metrics")
    db.execute(
        "CREATE TABLE prediction_metrics ("
        "  prediction_hash TEXT PRIMARY KEY, computed_at TEXT NOT NULL,"
        "  ic_mean REAL, task_type TEXT, direction_label TEXT)"
    )
    assert "direction_label_error" not in {
        r[1] for r in db.execute("PRAGMA table_info(prediction_metrics)")
    }

    _migrate_registry(db)

    types = {
        row[1]: (row[2] or "").upper()
        for row in db.execute("PRAGMA table_info(prediction_metrics)")
    }
    assert types.get("direction_label_error") == "TEXT"


@pytest.mark.parametrize("unit", ["ms", "us"])
def test_both_clocks_reach_a_computed_value(unit: str):
    # 中文说明
    # 分别用两种时间单位验证修复后的连接，确保同一错误不会悄然重现。
    """The repaired join, from both sides, so this cannot silently regress into the error."""
    headline = _headline(_predictions(unit=unit), _direction(), "fwd_dir_8h")

    assert headline["direction_label"] == "fwd_dir_8h"
    assert headline["direction_label_error"] is None
