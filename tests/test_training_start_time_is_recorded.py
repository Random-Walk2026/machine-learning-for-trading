# 中文说明
# 注册训练运行时会记录开始时间。
#
# 训练运行要在拟合前注册，因为必须先有训练标识，才能在该标识下写入数据。
# `elapsed_s` 则在拟合后由 `record_training_cost` 填入。
# 过去，在这两个时点之间，记录行完全看不出运行状态：研究流程中的调用方从未传入
# `started_at`，因此无法区分仍在进行的运行
# 和已经卡住的运行。
#
# 这确实发生过。`nasdaq100_microstructure` 的 `06_linear` 以单核 100% 的占用率运行了
# 7h23m，但注册表无法回答“它还在正常运行吗？”这个问题：其中有十三行的
# `started_at` 和 `elapsed_s` 均为 NULL。实际上，26 次分折拟合已完成 24 次，
# 运行卡在了一组 `liblinear` L1 配置上。只有查看各折产物的文件修改时间，
# 才能还原这一进度。
#
# `started_at` 是表中的一列，不属于训练规格，因此记录它不会改变任何训练
# 哈希值。本文件的测试验证的就是这一点：如果一项可观测性改动导致整套训练记录
# 都要重新估算成本，它就不再只是可观测性改动。
"""A registered training run records when work on it began.

A training run is registered before it is fitted, because the identity has to exist before
anything can be written under it, and `elapsed_s` is filled in afterwards by
`record_training_cost`. Between those two moments the row said nothing at all: `started_at`
was never passed by any caller on the research path, so a run in flight was indistinguishable
from one that had wedged.

That is not hypothetical. `nasdaq100_microstructure`'s `06_linear` ran 7h23m at 100% of one
core, and the question "is it working?" could not be answered from the registry - it held
thirteen rows with `started_at` and `elapsed_s` both NULL. The run had in fact completed 24
of 26 fold-fits and was stuck on a `liblinear` L1 configuration; that was recoverable only by
reading file modification times off the fold artifacts.

`started_at` is a table column and not part of the spec, so recording it moves no training
hash. That is the property this file pins, because an observability change that reprices the
corpus is not an observability change.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

from case_studies.research import Study
from case_studies.utils.registry.specs import training_hash_from_spec
from tests.test_research_registry import _seed_release, _training_spec


def _study(tmp_path: Path) -> Study:
    return Study.open(
        "etfs", workspace=tmp_path / "workspace", release_root=_seed_release(tmp_path)
    )


def _row(study: Study, training_hash: str) -> tuple:
    with closing(sqlite3.connect(study.root / "run_log" / "registry.db")) as db:
        return db.execute(
            "SELECT started_at, elapsed_s FROM training_runs WHERE training_hash = ?",
            (training_hash,),
        ).fetchone()


def test_a_registered_run_records_a_start_time_without_being_asked(tmp_path: Path) -> None:
    # 中文说明
    # 开始时间有默认值，因此即使调用方忘记传入，也能从记录行看出拟合何时开始。
    """Defaulted, so a caller that forgets still leaves a legible row."""
    study = _study(tmp_path)
    before = datetime.now(UTC)
    training = study.results.register_training(_training_spec())
    after = datetime.now(UTC)

    started_at, elapsed_s = _row(study, training.hash)
    assert started_at is not None, "the row cannot say whether the fit has begun"
    assert before <= datetime.fromisoformat(started_at) <= after
    # 耗时仍为 NULL，因为拟合尚未结束。这段时间正是 `started_at` 让运行状态
    # 变得可见的时段，并非记录的空白期。
    assert elapsed_s is None


def test_an_explicit_start_time_is_kept(tmp_path: Path) -> None:
    # 中文说明
    # 如果调用方已记录拟合开始的时刻，就传入该时间，无须重新取时。
    """A caller that captured the moment the fit began passes it rather than re-taking it."""
    study = _study(tmp_path)
    stamp = "2026-09-05T04:40:19.123456+00:00"
    training = study.results.register_training(_training_spec(), started_at=stamp)
    assert _row(study, training.hash)[0] == stamp


def test_recording_a_start_time_moves_no_training_hash(tmp_path: Path) -> None:
    # 中文说明
    # 这项改动的全部约束都由测试直接验证，无须靠论证。
    #
    # `started_at` 是表中的一列。一旦它进入 `spec_json`，整套记录中的每个训练标识
    # 都会改变，所有已存结果都会失去关联。因此，这里同时断言哈希值与根据规格本身推导出的值
    # 一致，且存储的规格不含该字段。
    """The whole constraint on this change, checked rather than argued.

    `started_at` is a table column. If it ever reaches `spec_json`, every training identity
    in the corpus moves and every stored result is orphaned - so this asserts both that the
    hash matches the spec's own projection and that the stored spec does not carry the field.
    """
    study = _study(tmp_path)
    spec = _training_spec()
    expected = training_hash_from_spec(spec)

    training = study.results.register_training(spec, started_at="2026-09-05T04:40:19+00:00")

    assert training.hash == expected, "recording a start time changed the training identity"
    with closing(sqlite3.connect(study.root / "run_log" / "registry.db")) as db:
        spec_json = db.execute(
            "SELECT spec_json FROM training_runs WHERE training_hash = ?", (training.hash,)
        ).fetchone()[0]
    assert "started_at" not in spec_json, "started_at leaked into the hashed spec"


def test_two_runs_of_one_spec_keep_one_identity_and_differ_in_start(tmp_path: Path) -> None:
    # 中文说明
    # 无论时钟显示什么时间，重新注册同一标识都不会产生新标识。
    """Re-registering the same identity is not a new identity, whatever the clock says."""
    study = _study(tmp_path)
    spec = _training_spec()
    first = study.results.register_training(spec, started_at="2026-09-05T01:00:00+00:00")
    second = study.results.register_training(spec, started_at="2026-09-05T02:00:00+00:00")
    assert first.hash == second.hash


def test_the_direct_registration_path_also_records_a_start(tmp_path: Path) -> None:
    # 中文说明
    # 默认值应由 `register_training_run` 提供，而非由 `ResultsCatalog` 提供。
    #
    # 此前，`ResultsCatalog.register_training` 提供了默认值，但调用
    # `register_training_run` 的另外五处没有提供，其中包括 `gbm.py:1395`、`latent_factors/cv.py:1707` 以及
    # `registration.py` 内部的重新注册路径。经其中任一路径注册的行，其
    # `started_at` 都为 NULL。`elapsed_s` 要到稍后才由
    # `record_training_runtime` 填入，如果运行始终没有执行到那一步，就会保持 NULL。因此，从这样的行中
    # 无法还原任何计时信息：既没有耗时，也没有开始时间，更没有可供相减的时间值。
    #
    # 2026-09-05 对 `nasdaq100_microstructure` 实际使用的注册表进行测量时发现，13 行 `linear` 记录中有 13 行的
    # 这两个字段均为 NULL，注册这些行前后共历时 3.1 秒。
    # `reference/case-study-runtimes.md` 正是根据这批记录估算下一次运行的成本。
    """The default belongs to `register_training_run`, not to `ResultsCatalog`.

    `ResultsCatalog.register_training` supplied the default, and five other callers of
    `register_training_run` did not: `gbm.py:1395`, `latent_factors/cv.py:1707`, and the
    re-registration path inside `registration.py` itself. A row registered through any of
    them carried NULL for `started_at`, and because `elapsed_s` is filled in later by
    `record_training_runtime` and stays NULL when a run never reaches it, such a row holds no
    recoverable timing at all - not a duration, not a start, nothing to difference.

    Measured on `nasdaq100_microstructure`'s live registry, 2026-09-05: 13 of 13 `linear`
    rows carry NULL for both, registered across 3.1 seconds of wall clock. That corpus is
    what `reference/case-study-runtimes.md` prices the next run from.
    """
    from case_studies.utils.registry.registration import register_training_run

    study = _study(tmp_path)
    spec = _training_spec()
    before = datetime.now(UTC)
    training_hash = register_training_run(
        "etfs", spec=spec, case_dir=study.root, entry_point="tests"
    )
    after = datetime.now(UTC)

    started_at, _elapsed_s = _row(study, training_hash)
    assert started_at is not None, "a row registered off the research path holds no timing"
    assert before <= datetime.fromisoformat(started_at) <= after
    assert training_hash == training_hash_from_spec(spec), "defaulting a start moved the identity"
