# 中文说明
# 安慰剂置换的冻结比例会保存在产物中，读者因此可以复现这一数值。
#
# `run_dml_analysis` 计算 `placebo_frozen_fraction`，并提醒读者必须结合 p 值来解读它。
# `causal_runs` 原先没有保存该指标的列，因此，笔记本从注册表读回结果时，
# 无法报告自身警告中提到的数值，而重新运行时正是靠读回结果来复现原结果的。
#
# 这个缺口恰恰在最要紧的时候看不出来。重新运行时若命中缓存，就不会执行拟合，
# 因而也不会触发警告：首次运行的标准输出中有这项诊断信息，读者复现的结果中却没有。
# 所谓冻结抽样，是指块长到置换无法移动数据行的情况，因此冻结比例会随块大小增加而上升。
# #623 将所有案例的块大小都调大了，调整后的大小是原来的 12x 到 50x。
#
# 冻结比例是一项指标，不参与确定运行标识。`causal_hash` 来自 `spec_json`，
# 因此新增这一列不会改变任何哈希值，也不会使任何已注册的行失效。
# 添加 `refutation_n_successful` 和 `refutation_placebo_json` 时采用了同样的权衡。
"""The placebo frozen fraction survives into the artifact, so a reader can regenerate it.

`run_dml_analysis` computes `placebo_frozen_fraction` and warns that it must be read
alongside the p-value. `causal_runs` had no column for it, so a notebook that reads its
result back from the registry - which is what makes a re-run reproduce - could not report
the number its own warning names.

The gap is invisible exactly when it matters. On a cache-hit re-run the fit does not
execute, so the warning does not fire either: the diagnostic was present in a fresh run's
stdout and absent from what a reader regenerates. A frozen draw is one where the block is
long enough that permutation cannot move the rows, so the fraction rises with block size,
and #623 multiplied block sizes across the fleet by between 12x and 50x.

It is a metric and not part of the identity. `causal_hash` comes from `spec_json`, so the
column moves no hash and invalidates no registered row - the same trade
`refutation_n_successful` and `refutation_placebo_json` were added under.
"""

from __future__ import annotations

import sqlite3
from types import SimpleNamespace

import pytest

from case_studies.research.causal import CausalResult
from case_studies.utils import causal
from case_studies.utils.registry.registration import register_causal_run

FROZEN = 0.023


def _results(frozen_fraction: float | None) -> dict:
    refutation = {"empirical_p": 0.1, "n_successful": 40}
    if frozen_fraction is not None:
        refutation["placebo_frozen_fraction"] = frozen_fraction
    return {
        "dml_result": {"theta": 0.02, "se_hac": 0.01, "n_obs": 120},
        "p_value_hac": 0.04,
        "naive_effect": 0.03,
        "confounding_bias_pct": 50.0,
        "refutation": refutation,
    }


def _study(case_dir):
    return SimpleNamespace(root=case_dir, output_root=None, release_case_root=case_dir)


def _register(case_dir, frozen_fraction: float | None) -> str:
    return causal.register_causal_run(
        "test_case",
        "fwd_ret_5d",
        _results(frozen_fraction),
        treatment_col="ivrv_spread",
        confounder_cols=["rv_20"],
        n_folds=5,
        embargo=10,
        block_size=126,
        n_placebo=40,
        case_dir=case_dir,
    )


def test_a_registered_run_carries_the_number_its_own_warning_names(tmp_path) -> None:
    # 中文说明
    # 这里检验整条链路：`run_dml_analysis` 返回的数值会写入记录，读回记录时也会报告该值。
    # 读回时命中缓存，不执行拟合，因此也不会发出警告。
    """The whole chain: what `run_dml_analysis` returns reaches the row, and reading the
    row back - which is a cache hit, with no fit and therefore no warning - reports it."""
    case_dir = tmp_path / "test_case"
    causal_hash = _register(case_dir, FROZEN)

    result = CausalResult.open(_study(case_dir), causal_hash)

    assert result.metrics["placebo_frozen_fraction"] == pytest.approx(FROZEN)


def test_a_run_that_computed_no_fraction_reads_back_as_none(tmp_path) -> None:
    # 中文说明
    # 如果成功的安慰剂抽样次数太少，反驳检验就返回空字典。
    # 缺失的诊断指标读回时必须仍为缺失值，不能读作零，
    # 因为零表示置换移动了每一行。
    """A refutation that produced too few successful placebos returns an empty dict, and
    an absent diagnostic must read as absent rather than as zero - zero is the claim that
    permutation moved every row."""
    case_dir = tmp_path / "test_case"
    causal_hash = _register(case_dir, None)

    assert (
        CausalResult.open(_study(case_dir), causal_hash).metrics["placebo_frozen_fraction"] is None
    )


def test_a_registry_written_before_the_column_existed_can_still_be_read(tmp_path) -> None:
    # 中文说明
    # `CausalResult.open` 有意通过普通连接读取数据，不使用会执行迁移的打开方式，
    # 因此无条件引用该列会使每个尚未迁移的注册表都引发 OperationalError。
    # `refutation_n_successful` 以前就引发过一次这样的故障。
    """`CausalResult.open` reads through a plain connection rather than the migrating
    opener, on purpose, so naming the column unconditionally raises OperationalError on
    every pre-migration registry - the failure `refutation_n_successful` already caused
    once."""
    case_dir = tmp_path / "test_case"
    causal_hash = _register(case_dir, FROZEN)
    with sqlite3.connect(case_dir / "run_log" / "registry.db") as db:
        db.execute("ALTER TABLE causal_runs DROP COLUMN refutation_frozen_fraction")

    result = CausalResult.open(_study(case_dir), causal_hash)

    assert result.metrics["placebo_frozen_fraction"] is None
    assert result.metrics["refutation_p"] == pytest.approx(0.1)


def _register_immutable(case_dir, frozen_fraction: float | None, started_at: str) -> None:
    # 中文说明
    # 这是一条标识版本为 3 的记录，属于不可变记录。`causal.py` 中的包装函数
    # 注册的规格不含版本号，而冲突检查由 `SUPPORTED_IDENTITY_VERSIONS` 启用，
    # 因此必须在这里检验不可变性约定。
    """An identity-version-3 row, which is the immutable kind. The wrapper in `causal.py`
    registers specs that carry no version, and `SUPPORTED_IDENTITY_VERSIONS` is what turns
    the conflict check on, so the immutability contract has to be exercised here."""
    register_causal_run(
        "test_case",
        "causal_immutable",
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
        refutation_p=0.1,
        refutation_n_successful=40,
        refutation_frozen_fraction=frozen_fraction,
        spec_json='{"family":"causal_dml","identity_version":3}',
        notebook="12_causal_dml",
        started_at=started_at,
        elapsed_s=1.0,
        case_dir=case_dir,
    )


def test_filling_the_column_on_an_existing_row_is_not_a_conflict(tmp_path) -> None:
    # 中文说明
    # 在该列创建之前注册的记录，其列值为 NULL。重新注册时，如果重新计算了冻结比例，
    # 就会填入该值。若把这视为违反不可变性的冲突，迁移就会导致
    # 完全相同的结果无法重新注册。
    """A row registered before the column existed carries NULL, and a re-registration that
    recomputes the fraction fills it. Treating that as an immutability conflict would make
    the migration break re-registration of results that are identical."""
    case_dir = tmp_path / "test_case"
    _register_immutable(case_dir, None, "first")
    _register_immutable(case_dir, FROZEN, "second")

    assert CausalResult.open(_study(case_dir), "causal_immutable").metrics[
        "placebo_frozen_fraction"
    ] == pytest.approx(FROZEN)


def test_a_stored_fraction_that_changes_is_still_a_conflict(tmp_path) -> None:
    # 中文说明
    # 填补 NULL 是在补上表结构原有的缺项。更改已存储的值则意味着另一次运行
    # 试图使用一个不可变的标识，仍须拒绝，并在消息中指明
    # 将被更改的列名。
    """Filling a NULL is a schema gap closing. A stored value moving is a different run
    claiming an identity that is immutable, and must still be refused - by name, so the
    message says which column would change."""
    case_dir = tmp_path / "test_case"
    _register_immutable(case_dir, FROZEN, "first")
    with pytest.raises(ValueError, match="refutation_frozen_fraction"):
        _register_immutable(case_dir, FROZEN * 2, "second")
