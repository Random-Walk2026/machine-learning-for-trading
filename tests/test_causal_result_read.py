# 中文说明
# 即使注册库是在添加该列之前写入的，也必须能从中读取因果分析结果。
#
# `refutation_n_successful` 是在一次迁移中加入的。`CausalResult.open` 特意通过普通连接读取数据，
# 不使用会执行迁移的打开函数，因为调用方只要求查看注册库，
# 而改写注册库结构就成了写操作。因此，以前只要查询无条件引用该列，
# 在任何尚未迁移的注册库上都会引发 OperationalError。
# `run_resolved_causal_request` 中的缓存检查只捕获 KeyError，因此这个错误未被捕获，
# 原本会触发数据库迁移的注册写入操作也就没有执行，
# 下一次尝试仍以同样的方式失败。
"""Reading a causal result must survive a registry written before the column existed.

`refutation_n_successful` arrived with a migration. `CausalResult.open` reads through a
plain connection rather than the migrating opener - on purpose, since a read that
rewrites the schema of a registry it was only asked to look at is a write - so naming the
column unconditionally raised OperationalError on every pre-migration registry. The cache
probe in `run_resolved_causal_request` catches only KeyError, so that error escaped past
the probe, the registering write that would have migrated the database never ran, and the
next attempt failed the same way.
"""

from __future__ import annotations

import sqlite3
from types import SimpleNamespace

import pytest

from case_studies.research.causal import CausalResult
from case_studies.utils.registry.registration import register_causal_run

SPEC = '{"family":"causal_dml","identity_version":3}'


def _register(case_dir, *, refutation_p, n_successful) -> None:
    register_causal_run(
        "test_case",
        "causal_read",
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
        refutation_p=refutation_p,
        refutation_n_successful=n_successful,
        spec_json=SPEC,
        notebook="12_causal_dml",
        started_at="first",
        elapsed_s=1.0,
        case_dir=case_dir,
    )


def _study(case_dir):
    # 在发布版注册库之上打开工作区时，`CausalResult.open` 会读取 `release_case_root`，以便回退到发布版
    # 注册库。让它指向同一目录，就表示“没有单独的发布版”，
    # tmp_path 注册库正属于这种情况。
    return SimpleNamespace(root=case_dir, output_root=None, release_case_root=case_dir)


def _drop_the_column(case_dir) -> None:
    with sqlite3.connect(case_dir / "run_log" / "registry.db") as db:
        db.execute("ALTER TABLE causal_runs DROP COLUMN refutation_n_successful")


def test_a_registry_without_the_draw_count_can_still_be_read(tmp_path) -> None:
    case_dir = tmp_path / "test_case"
    _register(case_dir, refutation_p=1 / 11, n_successful=10)
    _drop_the_column(case_dir)

    result = CausalResult.open(_study(case_dir), "causal_read")

    assert result.metrics["refutation_p"] == pytest.approx(1 / 11)
    assert result.metrics["refutation_n_successful"] is None


def test_an_unknown_draw_count_yields_no_verdict(tmp_path) -> None:
    # 中文说明
    # 对于 0.09 的 p 值，单看阈值会判为“未通过”，而在仅抽样十次的情况下则应判为“检验功效不足”。
    # 抽样次数未知时，读取方无法区分这两种情况。此时报告前一种判定，
    # 正是统一推导分类结果所要防止的错误。
    """A p-value of 0.09 is "Fails" under a bare threshold and "Underpowered" under ten
    draws. With the count unknown the reader cannot tell which, and reporting the first is
    exactly the mistake deriving the class centrally exists to prevent."""
    case_dir = tmp_path / "test_case"
    _register(case_dir, refutation_p=1 / 11, n_successful=10)
    _drop_the_column(case_dir)

    result = CausalResult.open(_study(case_dir), "causal_read")

    assert result.metrics["refutation_class"] is None


def test_a_known_draw_count_still_yields_its_verdict(tmp_path) -> None:
    case_dir = tmp_path / "test_case"
    _register(case_dir, refutation_p=1 / 11, n_successful=10)

    result = CausalResult.open(_study(case_dir), "causal_read")

    assert result.metrics["refutation_n_successful"] == 10
    assert result.metrics["refutation_class"] == "Underpowered"


def test_a_null_draw_count_in_a_present_column_also_yields_no_verdict(tmp_path) -> None:
    # 中文说明
    # 列存在且值为 NULL 与列不存在是两种不同的状态，只有前一种状态
    # 能单独检验分类逻辑。删除该列后，上述两项测试都会在读取时失败，
    # 因此两者都无法判断判定规则是否已修复。
    """The column present and NULL is a different state from the column absent, and only
    this one isolates the classification. With the column dropped both tests above fail on
    the read, so neither of them can tell whether the verdict rule was fixed."""
    case_dir = tmp_path / "test_case"
    _register(case_dir, refutation_p=1 / 11, n_successful=10)
    with sqlite3.connect(case_dir / "run_log" / "registry.db") as db:
        db.execute("UPDATE causal_runs SET refutation_n_successful = NULL")

    result = CausalResult.open(_study(case_dir), "causal_read")

    assert result.metrics["refutation_n_successful"] is None
    assert result.metrics["refutation_class"] is None
