# 中文说明
# 因果分析结果注册的幂等性约定。
"""Idempotence contract for causal-result registration."""

from __future__ import annotations

import sqlite3

import pytest

from case_studies.utils.causal import REFUTATION_ALPHA, classify_refutation
from case_studies.utils.registry.registration import register_causal_run

# 只有规格中的 identity_version 受支持，记录才会进入不可变注册流程；
# 缺少这样的规格，register_causal_run 就可以任意覆盖记录，不可变性测试也就
# 证明不了什么。
IMMUTABLE_SPEC = '{"family":"causal_dml","identity_version":3}'


def _register(case_dir, *, effect: float, started_at: str, elapsed_s: float) -> None:
    register_causal_run(
        "test_case",
        "causal123",
        label="fwd_ret_5d",
        treatment="ivrv_spread",
        confounders_json='["rv_20"]',
        embargo=10,
        n_folds=5,
        n_obs=100,
        dml_effect=effect,
        dml_se_hac=0.02,
        p_value_hac=0.25,
        naive_effect=-0.02,
        confounding_bias_pct=-0.5,
        refutation_p=0.01,
        spec_json='{"family":"causal_dml"}',
        notebook="12_causal_dml",
        started_at=started_at,
        elapsed_s=elapsed_s,
        case_dir=case_dir,
    )


def _row(case_dir) -> tuple:
    with sqlite3.connect(case_dir / "run_log" / "registry.db") as db:
        return db.execute(
            "SELECT dml_effect, started_at, elapsed_s, git_commit, created_at "
            "FROM causal_runs WHERE causal_hash='causal123'"
        ).fetchone()


def test_identical_causal_result_does_not_refresh_execution_provenance(tmp_path) -> None:
    case_dir = tmp_path / "test_case"
    _register(case_dir, effect=-0.0228, started_at="first", elapsed_s=10.0)
    first = _row(case_dir)

    _register(case_dir, effect=-0.0228, started_at="second", elapsed_s=20.0)
    assert _row(case_dir) == first

    _register(case_dir, effect=-0.0230, started_at="third", elapsed_s=30.0)
    changed = _row(case_dir)
    assert changed[0:3] == (-0.0230, "third", 30.0)
    assert changed[4] == first[4]


def _causal_hash(case_dir, **identity) -> str:
    # 中文说明
    # 注册一个因果分析结果，并返回由其规格生成的哈希值。
    """Register one causal result and return the hash its specification produced."""
    from case_studies.utils.causal import register_causal_run as register_with_spec

    results = {
        "dml_result": {
            "theta": -0.02,
            "se_hac": 0.01,
            "n_obs": 100,
            "covariance_type": "HAC",
        },
        "refutation": {"empirical_p": 0.01},
        "p_value_hac": 0.25,
        "naive_effect": -0.03,
        "confounding_bias_pct": -0.5,
    }
    return register_with_spec(
        case_study_id="test_case",
        label="fwd_ret_5d",
        results=results,
        treatment_col="ivrv_spread",
        confounder_cols=["rv_20"],
        n_folds=5,
        embargo=10,
        case_dir=case_dir,
        **identity,
    )


def test_registration_writes_a_registry_file(tmp_path) -> None:
    # 中文说明
    # 这是旧参数测试中唯一未被替代测试保留的断言。
    #
    # 参数测试比较的是哈希值，而即使什么也没写入磁盘，两个哈希值也可能不同。
    # 这条断言确认注册操作确实写入了磁盘。
    """The only assertion the superseded knob test carried that its replacement does not.

    A knob test compares hashes, and two hashes can differ with nothing written to disk.
    This is what says a registration actually landed.
    """
    case_dir = tmp_path / "test_case"
    _causal_hash(case_dir, block_size=20, n_placebo=200, seed=42, horizon=10)
    assert (case_dir / "run_log" / "registry.db").is_file()


def _register_immutable(case_dir, **overrides) -> None:
    # 中文说明
    # 通过不可变注册流程进行注册，上面的 `_register` 不会进入这一流程。
    # `register_causal_run` 只在规格包含它能识别的
    # `identity_version` 时才强制执行不可变性，因此缺少这类版本的规格会被接受，记录也会被静默
    # 覆盖。使用这种规格构建的测试，无论检查做了什么，甚至什么都没做，都会
    # 通过。凡是要断言应当报告冲突，或断言某种情况下确实不应报告冲突，
    # 都必须经过这里。
    """Registers through the immutable path, which `_register` above does not reach.
    `register_causal_run` enforces immutability only when the spec carries an
    `identity_version` it recognises, so a spec without one is accepted and silently
    overwritten. A test built on such a spec passes whatever the check does, including
    nothing. Every assertion about a conflict, or about a conflict correctly not being
    raised, has to come through here."""
    fields = dict(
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
        refutation_p=1 / 11,
        refutation_n_successful=10,
        spec_json=IMMUTABLE_SPEC,
        notebook="12_causal_dml",
        started_at="first",
        elapsed_s=1.0,
        case_dir=case_dir,
    )
    fields.update(overrides)
    register_causal_run("test_case", "causal_immutable", **fields)


def _stored(case_dir, column: str):
    with sqlite3.connect(case_dir / "run_log" / "registry.db") as db:
        return db.execute(
            f"SELECT {column} FROM causal_runs WHERE causal_hash='causal_immutable'"
        ).fetchone()[0]


def test_the_draw_count_is_persisted_so_the_verdict_can_be_recomputed(tmp_path) -> None:
    # 中文说明
    # 只拿到 `refutation_p` 的读者无法区分两种运行：一种未通过检验，另一种的
    # 抽样次数根本不足以拒绝原假设。加一校正将 p 值的下限设为
    # 1 / (n + 1)，因此抽样十次的预览运行最低只能报告 0.09。如果仅按
    # 阈值判断，就会把它当作数据从未支持的判定再次发布。只有保存抽样次数，
    # 每位读者才能按同一规则得出相同的判定。
    """A reader holding only `refutation_p` cannot tell a run that failed from one whose
    draws could never have rejected. The plus-one correction floors the p-value at
    1 / (n + 1), so a preview run of ten draws reports 0.09 at best and any bare
    threshold republishes it as a verdict the data never supported. Persisting the count
    is what lets every reader reach the same verdict from the same rule."""
    case_dir = tmp_path / "test_case"
    _register_immutable(case_dir)

    assert _stored(case_dir, "refutation_n_successful") == 10
    assert classify_refutation(_stored(case_dir, "refutation_p"), 10) == "Underpowered"
    # 如果没有抽样次数，读者就会对同一个 p 值应用这条只有两种判定结果的规则。
    assert (_stored(case_dir, "refutation_p") < REFUTATION_ALPHA) is False


def test_filling_a_column_that_did_not_exist_yet_is_not_a_conflict(tmp_path) -> None:
    # 中文说明
    # 在添加 `refutation_n_successful` 之前写入的记录，其对应列为 NULL。重新注册
    # 完全相同的结果时，补记抽样次数不能被视为结果
    # 发生了变化。如果升级后连未变的结果都无法重新注册，就和
    # 一个数值都没变却强制重新拟合的修复犯了同样的错误。
    """Rows written before `refutation_n_successful` existed carry NULL there. Recording
    the count on a re-registration of the identical result must not read as the result
    having changed: an upgrade that breaks re-registration of unchanged results is the
    same shape as a fix that forces a refit without moving a number."""
    case_dir = tmp_path / "test_case"
    _register_immutable(case_dir)
    with sqlite3.connect(case_dir / "run_log" / "registry.db") as db:
        db.execute("UPDATE causal_runs SET refutation_n_successful = NULL")

    _register_immutable(case_dir, refutation_n_successful=100, started_at="second")

    assert _stored(case_dir, "refutation_n_successful") == 100


def test_a_value_that_actually_changes_is_still_a_conflict(tmp_path) -> None:
    case_dir = tmp_path / "test_case"
    _register_immutable(case_dir)

    try:
        _register_immutable(case_dir, dml_effect=-0.9999)
    except ValueError as error:
        assert "dml_effect" in str(error)
    else:
        raise AssertionError("a changed effect must not be accepted onto an immutable row")


def test_a_registry_written_before_the_draw_count_existed_gains_the_column(tmp_path) -> None:
    case_dir = tmp_path / "test_case"
    _register_immutable(case_dir)
    db_path = case_dir / "run_log" / "registry.db"
    with sqlite3.connect(db_path) as db:
        db.execute("ALTER TABLE causal_runs DROP COLUMN refutation_n_successful")

    _register_immutable(case_dir, started_at="second")

    with sqlite3.connect(db_path) as db:
        assert "refutation_n_successful" in {
            row[1] for row in db.execute("PRAGMA table_info(causal_runs)").fetchall()
        }


def test_a_nullable_column_gaining_a_value_is_still_a_conflict(tmp_path) -> None:
    # 中文说明
    # 只要证伪检验中成功的安慰剂抽样次数太少，`refutation_p` 就为 NULL，
    # 所以此处存储的 NULL 表示“这次运行无法作出判定”，而非“注册表
    # 没有地方存这个值”。后续运行如果得出了 p 值，结果就已经改变。只有
    # 迁移时新增的列才允许在值为 NULL 时回填。如果把这一规则扩大到所有允许 NULL 的列，
    # 就会把已改变的结果写入不可变记录。
    """`refutation_p` is NULL whenever the refutation produced too few successful
    placebos, so a stored NULL there means "this run could not answer", not "the registry
    had nowhere to put it". A later run that does produce a p-value has changed. Only a
    column a migration added may be filled on NULL; widening that to every nullable column
    writes a changed result onto an immutable row."""
    case_dir = tmp_path / "test_case"
    _register_immutable(case_dir, refutation_p=None)

    try:
        _register_immutable(case_dir, refutation_p=0.01, started_at="second")
    except ValueError as error:
        assert "refutation_p" in str(error)
    else:
        raise AssertionError("a refutation p-value appearing where there was none is a change")


def test_a_migrated_column_that_changes_from_a_stored_value_names_itself(tmp_path) -> None:
    # 中文说明
    # 回填针对的是 NULL，而非整列。如果迁移新增的列已有存储值，
    # 而新值与它不同，无论是记录方式改变导致计数变化，还是
    # 重新注册时在原本存有数字的位置传入 None，都是真实差异。
    # 如果按列名将它排除在错误消息之外，抛出的异常就不会指明任何冲突字段。
    # 这种没有指出字段的消息，本文件此前已经针对 NULL 的情形修复过一次。
    """The backfill exists for NULL, not for the column. A migrated column whose stored
    value is present and different - a recording convention that changes the count, or a
    re-registration passing None where a number was stored - is a real difference, and
    excluding it from the message by name raises naming nothing. That empty message is
    what this file already fixed once from the NULL side."""
    case_dir = tmp_path / "test_case"
    _register_immutable(case_dir, refutation_n_successful=1000)

    try:
        _register_immutable(case_dir, refutation_n_successful=998, started_at="second")
    except ValueError as error:
        assert "refutation_n_successful" in str(error), f"the conflict named nothing: {error}"
    else:
        raise AssertionError("a changed draw count on an immutable row must not be accepted")


_RESULTS = {
    "dml_result": {"n_obs": 100, "theta": -0.0008, "se_hac": 0.01},
    "refutation": {"empirical_p": 0.4},
    "p_value_hac": 0.3,
    "naive_effect": -0.0042,
    "confounding_bias_pct": -450.0,
}

_BASE = {
    "label": "fwd_ret_1m",
    "treatment_col": "r12_2",
    "confounder_cols": ["Beta", "IdioVol"],
    "n_folds": 5,
    "embargo": 1,
    "time_col": "timestamp",
    "block_size": 1,
    "n_placebo": 100,
    "seed": 42,
    "horizon": 0,
    "max_samples": 250_000,
    "max_symbols": 0,
    "development_end": "2015-12-01",
    "config_name": "dml_250k",
}

# 每个会改变估计结果的参数各占一项，取值与基准值
# 不同。如果标识漏掉了某个这样的参数，两个不同的估计结果就会共用一个
# causal_hash，注册时便会进入 ON CONFLICT DO UPDATE 分支，导致
# 第二次运行的结果就地覆盖第一次的结果，而不是另存一条记录。
_VARIANTS = {
    "label": "fwd_class_1m",
    "treatment_col": "ST_REV",
    "confounder_cols": ["Beta", "IdioVol", "LME"],
    "n_folds": 3,
    "embargo": 2,
    "block_size": 3,
    "n_placebo": 50,
    "seed": 7,
    "horizon": 1,
    "max_samples": 50_000,
    "max_symbols": 5,
    "development_end": "2014-12-01",
    "config_name": "dml",
}


def _causal_hash(case_dir, **overrides) -> str:
    from case_studies.utils.causal import register_causal_run as register

    return register("test_case", results=_RESULTS, case_dir=case_dir, **{**_BASE, **overrides})


def test_identical_arguments_reproduce_the_causal_hash(tmp_path) -> None:
    case_dir = tmp_path / "test_case"
    assert _causal_hash(case_dir) == _causal_hash(case_dir)


@pytest.mark.parametrize("knob", sorted(_VARIANTS))
def test_every_knob_that_changes_the_estimate_changes_the_causal_hash(tmp_path, knob) -> None:
    case_dir = tmp_path / "test_case"
    baseline = _causal_hash(case_dir)
    assert _causal_hash(case_dir, **{knob: _VARIANTS[knob]}) != baseline, (
        f"{knob} is outside the causal identity"
    )


def test_registering_under_two_identities_keeps_both_rows(tmp_path) -> None:
    case_dir = tmp_path / "test_case"
    wide = _causal_hash(case_dir)
    narrow = _causal_hash(case_dir, max_samples=50_000)

    with sqlite3.connect(case_dir / "run_log" / "registry.db") as db:
        stored = {row[0] for row in db.execute("SELECT causal_hash FROM causal_runs")}
    assert stored == {wide, narrow}


def _wrapper_hash(case_dir, **knobs) -> str:
    # 中文说明
    # 通过供笔记本调用的封装函数注册，并返回该函数计算出的标识。
    """Register through the notebook-facing wrapper and return the identity it computed."""
    from case_studies.utils.causal import register_causal_run as wrapper

    results = {
        "dml_result": {"n_obs": 100, "theta": -0.0228, "se_hac": 0.02},
        "p_value_hac": 0.25,
        "naive_effect": -0.02,
        "confounding_bias_pct": -0.5,
        "refutation": {"empirical_p": 0.01},
    }
    return wrapper(
        "test_case",
        "fwd_ret_5d",
        results,
        treatment_col="mom_skip",
        confounder_cols=["vol_21"],
        n_folds=5,
        embargo=10,
        case_dir=case_dir,
        **knobs,
    )


def test_entity_cap_is_part_of_the_causal_identity(tmp_path) -> None:
    # 中文说明
    # 将面板缩减到 N 个实体后，得到的是不同的估计结果，并非对同一估计的重复运行。
    """A panel thinned to N entities is a different estimate, not the same one re-run."""
    case_dir = tmp_path / "test_case"
    full = _wrapper_hash(case_dir, max_symbols=0)
    reduced = _wrapper_hash(case_dir, max_symbols=5)
    assert full != reduced


def test_wrapper_writes_the_registry_where_it_was_told(tmp_path) -> None:
    # 中文说明
    # 封装函数曾接收 `case_dir` 却未将其传下去，结果回退到了实际的案例目录。
    """The wrapper accepted `case_dir` and dropped it, falling back to the real case directory."""
    case_dir = tmp_path / "test_case"
    _wrapper_hash(case_dir)
    assert (case_dir / "run_log" / "registry.db").is_file()
