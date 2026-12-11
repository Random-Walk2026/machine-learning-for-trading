# 中文说明
# 排名第 1 的候选方案解析器需要对齐哪些候选方案，又可以剔除哪些候选方案。
#
# 共形配置器在获得残差之前无法确定任何仓位大小，因此它在预热期内保持空仓，并将这段时间的收益率记为恰好为零。随后，它与按全时段衡量的配置器一起参与排名，这就成了两个不同样本之间的比较。为解决这个问题，`resolve_canonical_rank1_lineage` 对所有候选方案的时间戳取精确交集，并在该交集上重新排名。
#
# 过去，触发逻辑会读取校准版本，并据此做出两个决定。这些测试明确了两项要求：如果候选集合中唯一的共形方案使用当前版本，也必须触发对齐；如果集合中有多个版本，也不能因为旧版本的存在而剔除当前版本的候选方案。
"""Which candidates the rank-1 resolver aligns, and which it is allowed to drop.

A conformal allocator cannot size anything until it has residuals, so it holds nothing
over its warm-up and books that stretch as returns of exactly zero. It is then ranked
against allocators measured over the full span, and the comparison is between two
different samples. `resolve_canonical_rank1_lineage` answers that by re-ranking every
candidate on their exact timestamp intersection.

The trigger for that used to read the calibration version, and decided two things with it.
These tests pin both halves: the alignment has to fire for a field whose only conformal
candidate is the current version, and a mixed field must not lose its current-version
candidates to the older one's presence.
"""

from __future__ import annotations

import datetime as dt
import json
import sqlite3
from pathlib import Path

import polars as pl
import pytest

import case_studies.utils.uncertainty as uncertainty
import utils.paths as paths
from case_studies.utils.strategy_analysis import (
    NoSelectableCandidates,
    resolve_canonical_rank1_lineage,
    selectable_validation_candidates,
)

CASE_STUDY = "fixture_conformal"
SESSIONS = [dt.datetime(2024, 1, 1) + dt.timedelta(days=i) for i in range(40)]

# 在整个时段内，普通配置器是表现更好的策略，但在两个候选方案共同覆盖的时段内，它的表现更差：它表现最好的十个交易日恰好是共形配置器没有参与的交易日。因此，两种排名的结果不同，从返回的候选方案就可以看出采用了哪种排名。在共有的三十个交易日中，普通配置器的平均收益率为 0.005，各期收益率与均值相差 0.015；共形配置器的平均收益率为 0.02，各期收益率与均值相差 0.01。
PLAIN_RETURNS = [0.05] * 10 + [0.02, -0.01] * 15
CONFORMAL_RETURNS = [0.03, 0.01] * 15


def _spec(method: str | None, version: str | None = None) -> str:
    if method is None:
        return json.dumps({"strategy": {"signal": {"method": "equal_weight_top_k"}}})
    allocation: dict = {"method": method}
    if version is not None:
        allocation["calibration_version"] = version
    return json.dumps(
        {
            "strategy": {"signal": {"method": "equal_weight_top_k"}},
            "allocation": allocation,
            "strategy_allocation": None,
        }
        | {"strategy": {"signal": {"method": "equal_weight_top_k"}, "allocation": allocation}}
    )


def _returns(values: list[float]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "timestamp": SESSIONS[len(SESSIONS) - len(values) :],
            "returns": values,
        }
    )


@pytest.fixture
def case_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / CASE_STUDY
    (root / "run_log").mkdir(parents=True)
    monkeypatch.setattr(paths, "get_case_study_dir", lambda cs, **kw: root)
    monkeypatch.setattr(uncertainty, "periods_per_year_from_setup", lambda cs: 365)
    with sqlite3.connect(root / "run_log" / "registry.db") as db:
        db.executescript(
            """
            CREATE TABLE training_runs (
                training_hash TEXT PRIMARY KEY, family TEXT, config_name TEXT, label TEXT,
                spec_json TEXT
            );
            CREATE TABLE prediction_sets (
                prediction_hash TEXT PRIMARY KEY, training_hash TEXT, split TEXT,
                checkpoint_value REAL, checkpoint_kind TEXT
            );
            CREATE TABLE backtest_runs (
                backtest_hash TEXT PRIMARY KEY, prediction_hash TEXT, stage TEXT, spec_json TEXT
            );
            CREATE TABLE backtest_metrics (backtest_hash TEXT PRIMARY KEY, sharpe REAL);
            CREATE TABLE fold_metrics (prediction_hash TEXT, ic REAL, ic_std REAL);
            CREATE TABLE prediction_metrics (
                prediction_hash TEXT PRIMARY KEY, ic_mean REAL, ic_n_days REAL
            );
            -- The spec is what separates a refit from a validation-fitted model scored on
            -- a later window, so the holdout lineage resolver reads it. This fixture has no
            -- holdout at all: 'train' declares the validation CV, and its presence is what
            -- makes the resolver's answer here "no holdout" rather than a missing column.
            INSERT INTO training_runs VALUES (
                'train', 'gbm', 'cfg', 'fwd_ret_1d',
                '{"computation": {"cv": {"split": "validation"}}}'
            );
            INSERT INTO prediction_sets VALUES ('pred', 'train', 'validation', NULL, NULL);
            INSERT INTO fold_metrics (prediction_hash, ic) VALUES ('pred', 0.02);
            INSERT INTO prediction_metrics VALUES ('pred', 0.02, 250);
            """
        )
    return root


def _add(root: Path, backtest_hash: str, spec: str, sharpe: float, values: list[float]) -> None:
    with sqlite3.connect(root / "run_log" / "registry.db") as db:
        db.execute(
            "INSERT INTO backtest_runs VALUES (?, 'pred', 'allocation', ?)",
            (backtest_hash, spec),
        )
        db.execute("INSERT INTO backtest_metrics VALUES (?, ?)", (backtest_hash, sharpe))
    out = root / "run_log" / "backtest" / backtest_hash
    out.mkdir(parents=True)
    _returns(values).write_parquet(out / "daily_returns.parquet")


def test_a_current_version_conformal_field_is_still_aligned(case_dir: Path) -> None:
    # 中文说明
    # 即使没有任何 v2 候选方案，也必须触发对齐。
    #
    # v3 只是将不持仓的时段缩短到预热期，并未取消这段时间。因此，它的收益率序列仍短于候选集合覆盖的时段，按全时段夏普比率排名仍是在比较两个不同的样本。
    """No v2 candidate anywhere, and the alignment still has to fire.

    v3 shortens the abstention to a warm-up rather than removing it, so its return series
    is still shorter than the field's and the whole-span Sharpe still compares two samples.
    """
    _add(case_dir, "bt_plain", _spec(None), sharpe=9.0, values=PLAIN_RETURNS)
    _add(
        case_dir,
        "bt_conformal_v3",
        _spec("conformal_weighted", "walk_forward_v3"),
        sharpe=1.0,
        values=CONFORMAL_RETURNS,
    )

    lineage = resolve_canonical_rank1_lineage(CASE_STUDY)

    # 按两者共同覆盖的 30 个交易日排名，共形配置器胜出；按已存储的全时段夏普比率排名，则是普通配置器胜出。正是因为做了对齐，得到的才是前一种结果。
    assert lineage["val_backtest_hash"] == "bt_conformal_v3"
    assert lineage["comparison_n_periods"] == 30


def test_a_current_version_candidate_survives_an_older_one_in_the_same_field(
    case_dir: Path,
) -> None:
    # 中文说明
    # 不能因为旧版本的存在而剔除较新版本的候选方案。
    """The older version's presence must not remove the newer version's candidates."""
    _add(case_dir, "bt_plain", _spec(None), sharpe=0.5, values=PLAIN_RETURNS)
    _add(
        case_dir,
        "bt_conformal_v2",
        _spec("conformal_weighted", "walk_forward_v2"),
        sharpe=0.6,
        values=CONFORMAL_RETURNS,
    )
    _add(
        case_dir,
        "bt_conformal_v3",
        _spec("conformal_weighted", "walk_forward_v3"),
        sharpe=9.0,
        values=[v * 2 for v in CONFORMAL_RETURNS],
    )

    lineage = resolve_canonical_rank1_lineage(CASE_STUDY)

    assert lineage["val_backtest_hash"] == "bt_conformal_v3"


# 这条收益率路径会使账户权益归零。`first_ruin_index` 读取的是权益曲线，因此只要有一期收益率为 -100%，无论此后发生什么，都已破产，引擎会将余下各期的收益率记为零。这里有意给它登记了较高的夏普比率，因为本测试要捕捉的缺陷就是回退到这个已存储的数值。如果破产候选方案存储的夏普比率很低，即使实现有误，它也会因为这个低值而通过测试。
RUINED_RETURNS = [0.05] * 10 + [-1.0] + [0.0] * 19


def test_a_ruined_candidate_is_compared_without_a_sharpe(case_dir: Path) -> None:
    # 中文说明
    # 该候选方案保留在数据帧中，没有夏普比率，同时标明此处的 None 具体表示什么。
    #
    # 对于因破产而终止的路径，`rank_returns_on_common_support` 有意返回 None。用 `float()` 强制转换这个值曾引发 TypeError，导致整个解析器失败。排名本身在两种情况下都没有问题，因为空值排在最后。
    """It stays on the frame, carries no Sharpe, and says which kind of None that is.

    `rank_returns_on_common_support` returns None for a path stopped at ruin, deliberately.
    Coercing it with `float()` raised TypeError and took the whole resolver down; the
    ranking is fine either way, because nulls sort last.
    """
    _add(case_dir, "bt_plain", _spec(None), sharpe=0.5, values=PLAIN_RETURNS)
    _add(
        case_dir,
        "bt_conformal_v3",
        _spec("conformal_weighted", "walk_forward_v3"),
        sharpe=0.6,
        values=CONFORMAL_RETURNS,
    )
    _add(case_dir, "bt_ruined", _spec(None), sharpe=9.0, values=RUINED_RETURNS)

    field = selectable_validation_candidates(CASE_STUDY)

    by_hash = {row["backtest_hash"]: row for row in field}
    assert set(by_hash) == {"bt_plain", "bt_conformal_v3", "bt_ruined"}

    ruined = by_hash["bt_ruined"]
    assert ruined["comparison_sharpe"] is None
    assert ruined["comparison_ruined"] is True
    # 已存储的夏普比率 9.0 在所有候选方案中最高，但仍不决定排名。
    assert field[-1]["backtest_hash"] == "bt_ruined"
    for solvent in ("bt_plain", "bt_conformal_v3"):
        assert by_hash[solvent]["comparison_ruined"] is False
        assert by_hash[solvent]["comparison_sharpe"] is not None


def test_a_field_that_was_never_re_ranked_reports_a_third_state(case_dir: Path) -> None:
    # 中文说明
    # 没有共形候选方案，因此从未评估是否破产，这与 False 的含义不同。
    #
    # 这里的 `comparison_sharpe` 也是 None。仅读取该字段的调用方无法将这种情况与候选方案已破产区分开来，而两者需要相反的处理：在这里，登记的夏普比率是唯一可用的夏普比率。
    """No conformal candidate, so ruin was never assessed - which is not the same as False.

    `comparison_sharpe` is None here too. A caller reading only that field cannot tell this
    apart from a ruined candidate, and the two want opposite handling: here the registered
    Sharpe is the only one there is.
    """
    _add(case_dir, "bt_plain", _spec(None), sharpe=0.5, values=PLAIN_RETURNS)
    _add(case_dir, "bt_other", _spec(None), sharpe=0.4, values=CONFORMAL_RETURNS)

    field = selectable_validation_candidates(CASE_STUDY)

    assert [row["comparison_ruined"] for row in field] == [None, None]
    assert all(row["comparison_sharpe"] is None for row in field)
    assert resolve_canonical_rank1_lineage(CASE_STUDY)["val_sharpe"] == pytest.approx(0.5)


def test_the_resolver_refuses_a_ruined_rank_1_rather_than_borrowing_its_stored_sharpe(
    case_dir: Path,
) -> None:
    # 中文说明
    # 如果所有候选方案都已破产，就无从选择，也不能拿已存储的夏普比率来替代。
    #
    # 空值排在最后，因此如果排名第 1 的方案已经破产，就意味着所有候选方案都已破产。若回退到登记的夏普比率，就会选出一个配置，而它报告的数值是基于已不存在的账户余额计算的。
    """Every candidate ruined is not a selection, and the stored Sharpe must not stand in.

    Nulls sort last, so a ruined rank-1 means the whole field is ruined. Falling back to the
    registered Sharpe would answer with a configuration whose reported number is computed on
    a balance that no longer exists.
    """
    _add(
        case_dir,
        "bt_conformal_v3",
        _spec("conformal_weighted", "walk_forward_v3"),
        sharpe=0.6,
        values=[0.02] * 5 + [-1.0] + [0.0] * 24,
    )
    _add(case_dir, "bt_ruined", _spec(None), sharpe=9.0, values=RUINED_RETURNS)

    with pytest.raises(NoSelectableCandidates, match="stopped at ruin"):
        resolve_canonical_rank1_lineage(CASE_STUDY)
