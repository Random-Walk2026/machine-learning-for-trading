# 中文说明
# 被排除的预测既不能决定覆盖天数门槛，也不能导致其所属模型族被删除。
#
# `load_model_ic` 仅保留 `ic_n_days` 等于所属
# `(split, family, label)` 分组最大值的行，随后 `load_best_ic_per_family` 在每个模型族中
# 仅保留 IC 最高的一行。调用方如需排除某些行（通常是因为相应版本已退役，而
# 指标目录不记录版本沿革），就不能等到上述任一步骤完成后再排除：
#
# * 在应用覆盖天数门槛后才排除行，最大值仍由本应排除的行决定。如果退役版本
#   恰好覆盖的天数最多，该模型族中所有仍有效的行就都低于门槛，
#   还没执行排除操作，模型族就已经没有有效行了。
# * 等到每个模型族只剩一行时，所有次优结果都已被丢弃。此时排除族内第一名，
#   就会删除整个模型族，无法回退到其余运行中的最佳结果。
#
# 没有要排除的行时，两种写法看起来都正确。一旦出错，后果也相同：调用方
# 按名称查找模型族时，会因为结果中根本没有该族而触发 `KeyError`。
# 这些测试在磁盘上构建注册库，而不替换加载器，因为第一种问题取决于 SQL 的行为，
# 替换加载器就测试不到它。
"""An excluded prediction must not set the coverage bar, or delete its family.

`load_model_ic` keeps only the rows whose `ic_n_days` equals the maximum for their
`(split, family, label)`, and `load_best_ic_per_family` then reduces each family to its
highest-IC row. A caller that has to drop rows - retirement is the usual reason, because the
metrics catalog carries no lineage - cannot do it at either point afterwards:

* Dropping after the coverage bar leaves the excluded row setting the maximum. If the retired
  generation happens to hold the highest coverage, every live row of that family is already
  below the bar and the family is empty before the exclusion is even applied.
* Dropping after the per-family reduction has already discarded every runner-up, so excluding
  a family's leader removes the family rather than falling back to its best remaining run.

Both spellings look correct while nothing is excluded, and both fail in the same direction: a
caller that looks its families up by name raises `KeyError` on a family that is simply absent.
These build a registry on disk rather than patching the loader, because the first of the two is
a property of the SQL and a patched loader cannot exercise it.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from case_studies.utils import analytics

_SCHEMA = """
CREATE TABLE training_runs (
    training_hash TEXT PRIMARY KEY, family TEXT, config_name TEXT, label TEXT
);
CREATE TABLE prediction_sets (
    prediction_hash TEXT PRIMARY KEY, training_hash TEXT, split TEXT, checkpoint_value INTEGER
);
CREATE TABLE prediction_metrics (
    prediction_hash TEXT PRIMARY KEY, ic_mean REAL, ic_mean_daily REAL, ic_std REAL,
    ic_n_days INTEGER
);
CREATE TABLE fold_metrics (prediction_hash TEXT, fold INTEGER, ic REAL);
"""

# (prediction_hash, family, config_name, ic, ic_n_days)，依次表示预测哈希、模型家族、配置名、信息系数、可计算信息系数的天数。
_ROWS = [
    ("lin_hi", "linear", "ridge_hi", 0.05, 1000),
    ("lin_lo", "linear", "ridge_lo", 0.04, 1000),
    ("gbm_hi", "gbm", "leaves_hi", 0.08, 1000),
    ("gbm_lo", "gbm", "leaves_lo", 0.06, 1000),
]


def _write(db_path: Path, rows: list[tuple]) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as db:
        db.executescript(_SCHEMA)
        for phash, family, config, ic, n_days in rows:
            db.execute(
                "INSERT INTO training_runs VALUES (?, ?, ?, ?)",
                (f"t_{phash}", family, config, "fwd_ret_21d"),
            )
            db.execute(
                "INSERT INTO prediction_sets VALUES (?, ?, 'validation', NULL)",
                (phash, f"t_{phash}"),
            )
            db.execute(
                "INSERT INTO prediction_metrics VALUES (?, ?, ?, 0.1, ?)",
                (phash, ic, ic, n_days),
            )
            db.execute("INSERT INTO fold_metrics VALUES (?, 0, ?)", (phash, ic))


@pytest.fixture
def registry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # 中文说明
    # 用 ``rows`` 构建 etfs 注册库，并让加载器指向该库。
    """Build an etfs registry from ``rows`` and point the loaders at it."""

    def build(rows: list[tuple] = _ROWS) -> None:
        _write(tmp_path / "etfs" / "run_log" / "registry.db", rows)
        monkeypatch.setattr(
            analytics, "registry_path", lambda cs: tmp_path / cs / "run_log" / "registry.db"
        )
        monkeypatch.setitem(analytics.PRIMARY_LABELS, "etfs", "fwd_ret_21d")

    return build


def _leaders(**kwargs) -> dict[str, str]:
    result = analytics.load_best_ic_per_family(["linear", "gbm"], case_studies=["etfs"], **kwargs)
    if result.is_empty():
        return {}
    return dict(zip(result["family"], result["config_name"], strict=True))


def test_without_an_exclusion_each_family_reports_its_leader(registry) -> None:
    registry()
    assert _leaders() == {"linear": "ridge_hi", "gbm": "leaves_hi"}


def test_excluding_a_leader_falls_back_to_the_family_runner_up(registry) -> None:
    registry()
    # 如果等到数据帧返回后再过滤，两个模型族都不会留下。
    assert _leaders(exclude_prediction_hashes=["lin_hi", "gbm_hi"]) == {
        "linear": "ridge_lo",
        "gbm": "leaves_lo",
    }


def test_an_excluded_row_does_not_set_the_coverage_bar(registry) -> None:
    # 中文说明
    # 查询后过滤无法处理的情形。
    #
    # `lin_hi` 的评分天数多于同族其他行，因此只有它达到
    # 覆盖天数门槛。排除它后，门槛必须降至其余线性模型行所能达到的天数。
    # 如果等到查询返回结果后再排除，`linear` 将没有任何结果，
    # 因为原来的门槛已经筛掉了 `lin_lo`。
    """The case a post-query filter cannot reach.

    `lin_hi` is scored over more days than the rest of its family, so it alone clears the
    coverage bar. Excluding it has to lower the bar to what the surviving linear rows reach;
    an exclusion applied to the query's result would instead return nothing for `linear`,
    because the bar had already removed `lin_lo`.
    """
    registry(
        [
            ("lin_hi", "linear", "ridge_hi", 0.05, 1200),
            ("lin_lo", "linear", "ridge_lo", 0.04, 1000),
            ("gbm_hi", "gbm", "leaves_hi", 0.08, 1000),
        ]
    )
    assert _leaders() == {"linear": "ridge_hi", "gbm": "leaves_hi"}
    assert _leaders(exclude_prediction_hashes=["lin_hi"]) == {
        "linear": "ridge_lo",
        "gbm": "leaves_hi",
    }


def test_the_bar_is_recomputed_per_family_not_globally(registry) -> None:
    # 中文说明
    # 排除一个模型族中覆盖天数较多的行，不得改变另一个模型族的门槛。
    """Excluding one family's high-coverage row must not move another family's bar."""
    registry(
        [
            ("lin_hi", "linear", "ridge_hi", 0.05, 1200),
            ("lin_lo", "linear", "ridge_lo", 0.04, 1000),
            ("gbm_hi", "gbm", "leaves_hi", 0.08, 1000),
            ("gbm_lo", "gbm", "leaves_lo", 0.06, 900),
        ]
    )
    result = _leaders(exclude_prediction_hashes=["lin_hi"])
    # gbm_lo 仍低于 gbm 自身的 1000 天门槛，必须继续排除。
    assert result == {"linear": "ridge_lo", "gbm": "leaves_hi"}


def test_excluding_every_row_of_one_family_drops_only_that_family(registry) -> None:
    registry()
    assert _leaders(exclude_prediction_hashes=["lin_hi", "lin_lo"]) == {"gbm": "leaves_hi"}


def test_excluding_everything_returns_an_empty_frame(registry) -> None:
    registry()
    assert _leaders(exclude_prediction_hashes=["lin_hi", "lin_lo", "gbm_hi", "gbm_lo"]) == {}


def test_an_empty_exclusion_is_not_read_as_no_filter(registry) -> None:
    # `[]` 的真值为假，因此如果按真值分支，而不判断 `is None`，
    # 这里就会跳过过滤，碰巧得到正确结果。本测试固定了空列表的预期行为，以免
    # 日后将默认值改为非空列表时，行为变化却无人察觉。
    registry()
    assert _leaders(exclude_prediction_hashes=[]) == {"linear": "ridge_hi", "gbm": "leaves_hi"}
