# 中文说明
# 如果一个折的每日 IC 相互抵消，这仍是有效的模型结果；如果一个折的预测值恒定，则不构成有效结果。
#
# `degenerate_prediction_sql` 会将预测集排除在所有回测和排行榜之外，因此它采用的判断条件决定了一个真实模型是否可能在没有提示的情况下被剔除。它读取 `fold_metrics.ic`，该字段是这一折中各横截面 Spearman IC 的均值（`case_studies/utils/registry/metrics.py:121`）。均值接近零有两种可能，仅凭均值无法区分：一种是每个横截面都没有给出有效排序，另一种是有些横截面的正向排序效果好，有些横截面的反向排序效果好，两者相互抵消。只有第一种情况属于退化。
#
# 离散程度可以区分这两种情况，因此该子句同时检查 `ic_std` 和 `ic`。这些测试夹具并列呈现了两种成因，数值量级取自注册库：那一对极小非零值取自 `nasdaq100_microstructure` 的 LASSO 配置，正负抵消那条记录的 `ic_std` 则取自真实折中该指标取值范围的低端。
"""A fold whose daily ICs cancel is a result; a fold whose predictions are constant is not.

`degenerate_prediction_sql` excludes a prediction set from every backtest and leaderboard,
so what it tests decides whether a real model can be silently dropped. It reads
`fold_metrics.ic`, which is the MEAN of the fold's per-cross-section Spearman ICs
(`case_studies/utils/registry/metrics.py:121`). A mean near zero has two causes that the
mean alone cannot tell apart: every cross-section ranked nothing, or the cross-sections
ranked well in both directions and cancelled. Only the first is degenerate.

The two cases separate on dispersion, so the clause tests `ic_std` alongside `ic`. These
fixtures are the two causes side by side, at magnitudes taken from the registries: the
denormal pair from `nasdaq100_microstructure`'s LASSO configurations, the cancelling row's
`ic_std` from the low end of what real folds carry.
"""

from __future__ import annotations

import sqlite3

import pytest

from case_studies.utils.notebook_contracts import degenerate_prediction_sql

# 每种情形各取一个折，列出其 `ic` 和 `ic_std`。
CONSTANT_NULL = ("p_null", None, None)
CONSTANT_DENORMAL = ("p_denormal", 2.0048e-16, 1.9524e-17)
CANCELLING = ("p_cancelling", 3.0e-18, 0.104)
ORDINARY = ("p_ordinary", 0.0091, 0.187)


@pytest.fixture
def registry() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE fold_metrics (prediction_hash TEXT, ic REAL, ic_std REAL)")
    conn.executemany(
        "INSERT INTO fold_metrics VALUES (?, ?, ?)",
        [CONSTANT_NULL, CONSTANT_DENORMAL, CANCELLING, ORDINARY],
    )
    conn.commit()
    return conn


def admitted(conn: sqlite3.Connection) -> set[str]:
    # 中文说明
    # 按调用方的实际用法执行该子句，返回筛选后仍可选择的预测集。
    """The prediction sets the clause leaves selectable, through the clause as callers use it."""
    sql = (
        "SELECT DISTINCT prediction_hash FROM fold_metrics p WHERE 1=1"
        + degenerate_prediction_sql()
    )
    return {row[0] for row in conn.execute(sql)}


def test_constant_folds_are_excluded_in_both_stored_shapes(registry: sqlite3.Connection) -> None:
    # 中文说明
    # IC 为 NULL 和 IC 为极小非零值，是同一缺陷的两种存储形式。
    """A NULL IC and a denormal IC are the same defect stored two ways."""
    assert CONSTANT_NULL[0] not in admitted(registry)
    assert CONSTANT_DENORMAL[0] not in admitted(registry)


def test_a_cancelling_fold_is_not_excluded(registry: sqlite3.Connection) -> None:
    # 中文说明
    # 此测试防止以下问题再次出现：`ic` 为 3e-18，低于任何只针对均值设定的阈值。
    #
    # 其 `ic_std` 为 0.104，表明各横截面给出了有效排序，只是方向不一致。这是有效的模型结果。如果只检查 `abs(ic)` 而不检查 `ic_std`，就会将其剔除。
    """The regression this guards: an `ic` of 3e-18 is below any threshold on the mean alone.

    Its `ic_std` of 0.104 says the cross-sections ranked and disagreed, which is a model
    result. Testing `abs(ic)` without `ic_std` drops it.
    """
    assert CANCELLING[0] in admitted(registry)


def test_an_ordinary_fold_is_not_excluded(registry: sqlite3.Connection) -> None:
    assert ORDINARY[0] in admitted(registry)
