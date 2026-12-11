# 中文说明
# 如果注册库中已有某个因果运行的哈希值，就不能将其报告为“未知”。
#
# `Result.open` 查询 `training_runs`、`prediction_sets` 和 `backtest_runs`，随后
# 抛出 `KeyError: Unknown result hash`。因果运行记录保存在同一注册库文件的 `causal_runs` 表中，
# 因此，会话在检查某个哈希值能否迁移时，得到的答复是记录不存在，
# 而那条记录就在同一个数据库里。唯独这个答复会让人误判实际情况。
# 这一点很重要，因为 `migrate_equivalent_training_identity` 也不处理因果运行记录，
# 所以如实的答复是“记录存在，模型会重新拟合”。
"""A causal hash must not come back as "unknown" from a registry that holds it.

`Result.open` consults `training_runs`, `prediction_sets` and `backtest_runs`, and then
raises `KeyError: Unknown result hash`. Causal runs live in `causal_runs` in the same
registry file, so a session checking whether a hash can be migrated was told the row did
not exist - about a row sitting in the same database. That is the one answer that leads
away from the truth, and it mattered because `migrate_equivalent_training_identity` does
not reach causal rows either, so the honest answer is "it exists and it will refit".
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from case_studies.research.results import Result
from case_studies.utils.registry.registration import register_causal_run

SPEC = '{"family":"causal_dml","identity_version":3}'


def _register(case_dir, causal_hash: str) -> None:
    register_causal_run(
        "test_case",
        causal_hash,
        label="fwd_ret_5d",
        treatment="ivrv_spread",
        confounders_json='["rv_20"]',
        embargo=10,
        n_folds=5,
        n_obs=100,
        dml_effect=-0.02,
        dml_se_hac=0.02,
        p_value_hac=0.25,
        naive_effect=-0.02,
        confounding_bias_pct=-0.5,
        refutation_p=0.25,
        refutation_n_successful=10,
        spec_json=SPEC,
        notebook="12_causal_dml",
        started_at="first",
        elapsed_s=1.0,
        case_dir=case_dir,
    )


def _study(case_dir):
    return SimpleNamespace(
        root=case_dir,
        output_root=None,
        release_case_root=case_dir,
        read_only=False,
        case_study="test_case",
    )


def test_a_causal_hash_is_named_rather_than_called_unknown(tmp_path) -> None:
    case_dir = tmp_path / "test_case"
    _register(case_dir, "ca6a93f0d776")

    with pytest.raises(KeyError) as excinfo:
        Result.open(_study(case_dir), "ca6a93f0d776")

    message = str(excinfo.value)
    assert "Unknown result hash" not in message
    assert "causal run" in message
    # 读者不仅需要知道当前调用行不通，还需要知道哪种调用能成功。
    assert "CausalResult.open" in message
    # 读者还需要知道这意味着要付出什么代价，这正是错误答复代价高昂的原因。
    assert "migrate_equivalent_training_identity" in message


def test_a_hash_in_no_table_is_still_unknown(tmp_path) -> None:
    # 中文说明
    # 检查因果运行时，不能把每个未查到的哈希值都认定为因果运行的哈希值。
    """The causal check must not turn every miss into a causal claim."""
    case_dir = tmp_path / "test_case"
    _register(case_dir, "ca6a93f0d776")

    with pytest.raises(KeyError, match="Unknown result hash"):
        Result.open(_study(case_dir), "deadbeefdead")


def test_a_registry_with_no_causal_table_is_still_unknown(tmp_path) -> None:
    # 中文说明
    # 在首次因果运行之前就已完成初始化的发布版本没有 `causal_runs` 表，而在 SELECT 语句中引用不存在的表
    # 会报错，而非返回空结果。
    """A release seeded before any causal run has no `causal_runs`, and naming an absent
    table in a SELECT is an error rather than an empty result."""
    case_dir = tmp_path / "test_case"
    (case_dir / "run_log").mkdir(parents=True)
    import sqlite3

    with sqlite3.connect(case_dir / "run_log" / "registry.db") as db:
        db.execute("CREATE TABLE training_runs (training_hash TEXT)")

    with pytest.raises(KeyError, match="Unknown result hash"):
        Result.open(_study(case_dir), "deadbeefdead")
