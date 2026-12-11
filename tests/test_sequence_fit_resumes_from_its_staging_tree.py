# 中文说明
# 序列模型拟合中断后，恢复时只重新拟合尚未完成的折。
#
# 保留暂存目录树（`tests/test_killed_sequence_run_keeps_its_checkpoints.py`）让中断拟合的检查点得以保留，却没有任何流程会读取它们：重建流程校验声明的完整折列表，因此会拒绝十六折中仅包含十四折的目录树，而拟合流程又要求 `run_dl_cv` 拟合每一折。因此，一次运行即使在全部 16 折中的第 15 折被终止，恢复时仍要付出拟合全部十六折的代价。
#
# 这里用测试固定三项行为，只有三项都成立，恢复运行才是安全的：
#
# - 只有某一折的每个已声明检查点都通过与转正时完全相同的检查，该折才算已拟合，这样恢复运行就绝不会复用严格校验器会拒绝的折
# - 只有当没有正在运行的进程持有暂存目录树的锁时，才能接管该目录树，因为同一训练哈希对应的两个任务可以同时运行，交错写入会让已损坏的目录树通过校验并转正
# - 恢复运行必须从转正后的目录树重建并发布所有已声明折的预测结果，不能只发布本次实际拟合的那部分折的结果
"""An interrupted sequence fit refits the folds it is missing, and only those.

Keeping the staging tree (`tests/test_killed_sequence_run_keeps_its_checkpoints.py`)
made an interrupted fit's checkpoints survive, but nothing read them: the
reconstruction path validates the full declared fold list and refuses a tree holding
fourteen of sixteen, and the fit path asked `run_dl_cv` for every fold. So a run
killed in fold 15 of 16 still paid for all sixteen.

Three properties are pinned here, because the resume is only safe if all three hold:

- a fold counts as already fitted only when every declared checkpoint for it passes
  exactly the check the promote applies, so a resume can never adopt a fold the
  strict validator would reject
- a staging tree is adopted only when no live run holds its claim, because two runs
  of one training hash can be in flight at once and interleaving them promotes a
  tree that is corrupt and validates
- a resumed run publishes the full declared population, reconstructed from the
  promoted tree, not the subset of folds it happened to fit
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from torch import nn  # noqa: E402

from case_studies.utils.deep_model_state import (  # noqa: E402
    checkpoint_sidecar,
    complete_deep_checkpoint_folds,
    deep_checkpoint_path,
    validate_deep_checkpoint_population,
    write_deep_checkpoint,
)

REPO = Path(__file__).resolve().parents[1]
DEEP_LEARNING = REPO / "case_studies" / "utils" / "deep_learning.py"

CONFIG = "lstm_h64"
ARCHITECTURE = "lstm"
CHECKPOINTS = (5, 10)


def _write_fold(root: Path, fold: int, checkpoints=CHECKPOINTS) -> None:
    for checkpoint in checkpoints:
        write_deep_checkpoint(
            deep_checkpoint_path(root, CONFIG, fold, checkpoint),
            model=nn.Linear(2, 1),
            architecture=ARCHITECTURE,
            model_kwargs={"in_features": 2},
            preprocessing={},
            metadata={
                "config_name": CONFIG,
                "fold": fold,
                "checkpoint_kind": "epoch",
                "checkpoint_value": checkpoint,
            },
        )


def _complete(root: Path, fold_ids=(0, 1, 2, 3)) -> tuple[int, ...]:
    return complete_deep_checkpoint_folds(
        root,
        config_name=CONFIG,
        fold_ids=fold_ids,
        checkpoints=CHECKPOINTS,
        architecture=ARCHITECTURE,
    )


def test_a_half_written_fold_is_not_complete(tmp_path: Path) -> None:
    # 中文说明
    # 运行中断时正在拟合的那一折只保存了部分检查点，必须重新拟合。
    """The fold a run died inside holds some of its checkpoints, and must be refit."""
    for fold in (0, 1):
        _write_fold(tmp_path, fold)
    _write_fold(tmp_path, 2, checkpoints=(5,))

    assert _complete(tmp_path) == (0, 1)


def test_a_corrupt_checkpoint_disqualifies_its_fold(tmp_path: Path) -> None:
    # 中文说明
    # 如果检查点的摘要与其伴随文件中的记录不符，就不能将其视为已拟合状态，因此要重新拟合该折。
    """A digest that does not match its sidecar is not fitted state, so the fold refits."""
    for fold in (0, 1):
        _write_fold(tmp_path, fold)
    victim = deep_checkpoint_path(tmp_path, CONFIG, 1, 10)
    victim.write_bytes(victim.read_bytes() + b"trailing")

    assert _complete(tmp_path) == (0,)


def test_a_foreign_architecture_disqualifies_its_fold(tmp_path: Path) -> None:
    # 中文说明
    # 其他架构的检查点确实存在，也可以加载，但本次恢复运行无法复用它们。
    """Checkpoints from another architecture are present, loadable and useless here."""
    _write_fold(tmp_path, 0)
    write_deep_checkpoint(
        deep_checkpoint_path(tmp_path, CONFIG, 1, 5),
        model=nn.Linear(2, 1),
        architecture="gru",
        model_kwargs={"in_features": 2},
        preprocessing={},
        metadata={
            "config_name": CONFIG,
            "fold": 1,
            "checkpoint_kind": "epoch",
            "checkpoint_value": 5,
        },
    )

    assert _complete(tmp_path) == (0,)


def test_refitting_only_the_named_gaps_promotes(tmp_path: Path) -> None:
    # 中文说明
    # 在目录树上端到端测试整个恢复流程：报告已完成的折，重新拟合未完成的折，再将目录树转正。
    #
    # 报告与严格校验器的判定必须一致。报告未列出的折会在恢复时重新拟合。拟合完毕后，待转正的目录树必须与运行未中断时生成的目录树一致，既无缺项，也无残留。
    """The whole resume, end to end on the tree: report, refit the gaps, promote.

    The report and the strict validator must not disagree. A fold the report skips is
    a fold the resume refits, and once it has, the tree the promote sees must be the
    one an uninterrupted run would have produced - no gaps and no leftovers.
    """
    declared = (0, 1, 2, 3, 4)
    for fold in (0, 1, 2, 3):
        _write_fold(tmp_path, fold)
    _write_fold(tmp_path, 4, checkpoints=(5,))

    already = _complete(tmp_path, fold_ids=declared)
    assert already == (0, 1, 2, 3)

    with pytest.raises(ValueError, match="incomplete"):
        validate_deep_checkpoint_population(
            tmp_path,
            config_name=CONFIG,
            fold_ids=declared,
            checkpoints=CHECKPOINTS,
            architecture=ARCHITECTURE,
        )

    # 恢复拟合时，先清除未完成折的残留文件，再重新拟合这些折，将结果写入同一目录树。
    # 清理并非只为保持目录整洁。`write_deep_checkpoint` 写入的检查点不可更改，内容冲突时会抛出异常，而重新拟合所得的权重与中断时的权重不同。因此，若保留第 4 折的 `epoch_0005.pt`，恢复运行付出重新拟合的计算成本后，就会在重新拟合阶段失败，根本到不了转正阶段。
    from case_studies.utils.deep_learning import _clear_partial_folds

    gaps = [fold for fold in declared if fold not in already]
    assert _clear_partial_folds(tmp_path, CONFIG, gaps) == 2  # .pt 文件及其伴随文件
    for fold in gaps:
        _write_fold(tmp_path, fold)

    assert _complete(tmp_path, fold_ids=declared) == declared
    validate_deep_checkpoint_population(
        tmp_path,
        config_name=CONFIG,
        fold_ids=declared,
        checkpoints=CHECKPOINTS,
        architecture=ARCHITECTURE,
    )


def test_a_declared_checkpoint_that_was_never_written_disqualifies_its_fold(
    tmp_path: Path,
) -> None:
    # 中文说明
    # 在一种检查点保存计划下已完整的折，换成更长的保存计划后就不再完整。
    """A fold complete under one schedule is not complete under a longer one."""
    _write_fold(tmp_path, 0)

    assert (
        complete_deep_checkpoint_folds(
            tmp_path,
            config_name=CONFIG,
            fold_ids=(0,),
            checkpoints=(5, 10, 15),
            architecture=ARCHITECTURE,
        )
        == ()
    )


def test_a_missing_sidecar_disqualifies_its_fold(tmp_path: Path) -> None:
    # 中文说明
    # 仅有检查点文件还不足以构成已拟合状态，`load_deep_checkpoint` 需要检查点文件及其伴随文件。
    """The checkpoint file alone is not fitted state; `load_deep_checkpoint` needs both."""
    _write_fold(tmp_path, 0)
    checkpoint_sidecar(deep_checkpoint_path(tmp_path, CONFIG, 0, 10)).unlink()

    assert _complete(tmp_path, fold_ids=(0,)) == ()


def test_an_empty_tree_names_no_folds(tmp_path: Path) -> None:
    # 中文说明
    # 全新运行会报告没有可复用的折，而不会抛出异常。
    """A fresh attempt reports nothing to reuse rather than raising."""
    assert _complete(tmp_path) == ()


class TestStagingClaim:
    # 中文说明
    # 只有创建目录树的运行已经结束，其他运行才能接管它。
    """A tree is adopted only when the run that made it is gone."""

    @staticmethod
    def _claim(train_dir: Path):
        from case_studies.utils.deep_learning import _claim_staging_tree

        return _claim_staging_tree(train_dir)

    def test_a_fresh_train_dir_gets_a_new_tree(self, tmp_path: Path) -> None:
        staging, handle = self._claim(tmp_path)
        try:
            assert staging.is_dir()
            assert staging.name.startswith(".models.") and staging.name.endswith(".tmp")
        finally:
            handle.close()

    def test_an_unheld_tree_is_adopted(self, tmp_path: Path) -> None:
        # 中文说明
        # 这是崩溃的运行留下的目录树：进程已经退出，锁也已释放。
        """This is the crashed run's tree: the process is gone, so the lock is free."""
        dead = tmp_path / ".models.deadbeef.tmp"
        dead.mkdir()
        (tmp_path / f"{dead.name}.lock").touch()

        staging, handle = self._claim(tmp_path)
        try:
            assert staging == dead
        finally:
            handle.close()

    def test_a_held_tree_is_left_alone(self, tmp_path: Path) -> None:
        # 中文说明
        # 训练哈希相同的第二次运行不得向第一次运行的目录树写入数据。
        """A second run of the same training hash must not write into the first one's tree."""
        first, first_handle = self._claim(tmp_path)
        try:
            second, second_handle = self._claim(tmp_path)
            try:
                assert second != first
                assert second.is_dir()
            finally:
                second_handle.close()
        finally:
            first_handle.close()

    def test_a_released_tree_becomes_adoptable(self, tmp_path: Path) -> None:
        # 中文说明
        # 运行进程终止时，内核会代它关闭持锁句柄。
        """Closing the claim is what a dead run's kernel does for it."""
        first, first_handle = self._claim(tmp_path)
        first_handle.close()

        second, second_handle = self._claim(tmp_path)
        try:
            assert second == first
        finally:
            second_handle.close()

    def test_a_tree_with_no_lock_file_is_still_adoptable(self, tmp_path: Path) -> None:
        # 中文说明
        # 本次改动之前遗留的无主目录树没有锁文件，这也是最常见的情况。
        """Trees orphaned before this change carry no lock file, and are the common case."""
        orphan = tmp_path / ".models.0123456789abcdef.tmp"
        orphan.mkdir()

        staging, handle = self._claim(tmp_path)
        try:
            assert staging == orphan
        finally:
            handle.close()


def _fit_branch() -> ast.AST:
    # 中文说明
    # `run_resolved_request` 区分热启动和冷启动时的 `else` 分支。
    """The `else` branch of `run_resolved_request`'s warm/cold split."""
    tree = ast.parse(DEEP_LEARNING.read_text())
    function = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "run_resolved_request"
    )
    branch = next(
        node
        for node in ast.walk(function)
        if isinstance(node, ast.If)
        and isinstance(node.test, ast.Name)
        and node.test.id == "reused_fitted_state"
    )
    return ast.Module(body=branch.orelse, type_ignores=[])


def test_the_fit_asks_for_the_missing_folds_only() -> None:
    # 中文说明
    # 有了 `selected_folds`，恢复运行只需付出拟合缺失折的成本，无须重新拟合所有折。
    """`selected_folds` is what makes a resume cost the missing folds rather than all."""
    call = next(
        node
        for node in ast.walk(_fit_branch())
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "run_dl_cv"
    )
    keywords = {kw.arg for kw in call.keywords}
    assert "already_fitted_folds" in keywords, (
        "the staged fit must say which folds are already on disk, "
        "or a resumed run refits every one of them"
    )
    assert "checkpoint_root" in keywords


def test_a_resumed_run_reconstructs_the_full_population() -> None:
    # 中文说明
    # `run_dl_cv` 的结果仅涵盖本次拟合的折，直接发布会缩小结果的覆盖范围。
    #
    # 恢复运行必须重新发布所有已声明折的预测结果，这正是 `_reconstruct_sequence_predictions` 从转正后的目录树重建并返回的内容。
    """`run_dl_cv`'s result covers the folds it fitted; publishing that would be narrower.

    A resumed run must republish the whole declared population, which is what
    `_reconstruct_sequence_predictions` returns from the promoted tree.
    """
    names = {
        node.func.id
        for node in ast.walk(_fit_branch())
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert "_reconstruct_sequence_predictions" in names, (
        "a resumed run must rebuild predictions from the promoted tree, "
        "not publish the subset of folds it fitted"
    )


def test_a_partial_fold_is_cleared_before_it_is_refit() -> None:
    # 中文说明
    # 如果不先清理，重新拟合就会因不可变检查点发生冲突而终止。
    """Without the clear, the refit hits the immutable-checkpoint conflict and dies."""
    names = {
        node.func.id
        for node in ast.walk(_fit_branch())
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert "_clear_partial_folds" in names


def test_the_clear_never_touches_a_complete_fold(tmp_path: Path) -> None:
    # 中文说明
    # 清理函数按传入的折列表操作，调用方只传入未完成的折。
    """It takes the fold list it is given, and the caller gives it the gaps only."""
    for fold in (0, 1):
        _write_fold(tmp_path, fold)
    _write_fold(tmp_path, 2, checkpoints=(5,))
    from case_studies.utils.deep_learning import _clear_partial_folds

    assert _clear_partial_folds(tmp_path, CONFIG, [2]) == 2  # .pt 文件及其伴随文件
    assert _complete(tmp_path) == (0, 1)
    assert not (tmp_path / CONFIG / "fold_02").exists()


def test_the_handler_still_deletes_nothing() -> None:
    # 中文说明
    # 如果失败处理流程又开始删除目录树，恢复机制就失去了意义。
    """The resume is worth nothing if the failure path goes back to deleting the tree."""
    handler = next(
        node for node in ast.walk(_fit_branch()) if isinstance(node, ast.Try) and node.handlers
    ).handlers[0]
    destructive = {"rmtree", "unlink", "rmdir", "remove"}
    called = {
        node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
        for node in ast.walk(handler)
        if isinstance(node, ast.Call)
    }
    assert not (called & destructive), f"the failure handler deletes: {called & destructive}"


def test_the_lock_file_outlives_a_failed_promote() -> None:
    # 中文说明
    # 目录树仍可被接管时删除锁文件，会破坏独占机制。
    #
    # 后续运行会在同一路径创建新文件，用 flock 锁住这个新文件，而正在运行的进程持有的是原文件的锁。这样，后续运行就会接管另一个进程正在写入的目录树。
    """Removing the lock while the tree is still adoptable breaks the claim.

    A later run would create a fresh file at the same path, flock that instead of the
    one the live run holds, and adopt a tree another run is writing into.
    """
    branch = _fit_branch()
    try_node = next(node for node in ast.walk(branch) if isinstance(node, ast.Try))
    unlinks_in_finally = [
        node
        for node in ast.walk(ast.Module(body=try_node.finalbody, type_ignores=[]))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "unlink"
    ]
    assert not unlinks_in_finally, (
        "the lock file must be removed only after the promote succeeded, "
        "not in the finally that also runs on failure"
    )


def _function(path: Path, name: str) -> ast.FunctionDef:
    return next(
        node
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, ast.FunctionDef) and node.name == name
    )


def test_the_fold_filter_runs_before_the_darts_dispatch() -> None:
    # 中文说明
    # 执行顺序决定了 Darts 能否恢复运行。
    #
    # `run_dl_cv` 将任务交给 `run_darts_cv` 后便返回，因此在 Darts 配置下，写在这次分派之后的折筛选逻辑永远不会执行。这样本应复用的折会被重新拟合，为其中任一折写入第一个检查点时便会触发不可变检查点冲突。
    """Order decides whether a Darts resume works at all.

    `run_dl_cv` dispatches to `run_darts_cv` and returns, so a fold filter below that
    dispatch never runs for a Darts config. The adopted folds would be refit, and the
    first checkpoint written for one raises the immutable-checkpoint conflict.
    """
    body = _function(DEEP_LEARNING, "run_dl_cv")
    dispatch = min(
        node.lineno
        for node in ast.walk(body)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "run_darts_cv"
    )
    filtered = min(
        node.lineno
        for node in ast.walk(body)
        if isinstance(node, ast.Name) and node.id == "already_fitted_folds"
    )
    assert filtered < dispatch, (
        "the already-fitted folds must be removed from `splits` before either backend "
        f"is dispatched (filter at line {filtered}, run_darts_cv at {dispatch})"
    )


def _validation_fold_ids(path: Path, function: str, validator: str) -> str:
    # 中文说明
    # 调用目录树校验器时使用的 `fold_ids=` 表达式。
    """The `fold_ids=` expression the tree validator is called with."""
    call = next(
        node
        for node in ast.walk(_function(path, function))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == validator
    )
    return next(ast.unparse(kw.value) for kw in call.keywords if kw.arg == "fold_ids")


def test_the_native_path_expects_the_folds_it_adopted() -> None:
    # 中文说明
    # 原生流程中的两项检查使用同一个折集合，原因在于分片文件。
    #
    # 原生流程恢复运行时从 `save_dir/_incremental` 读取检查点指标，复用折的分片仍保存在那里：每一折开始拟合时，`clear_fold_predictions` 只删除匹配该折 `(config, fold)` 通配模式的文件，因此只有重新拟合的折会失去自己的旧分片。于是，两项检查都包含复用的折。逐检查点比较覆盖范围时若不计入这些折，就会跳过所有检查点，使聚合步骤无结果可组装。校验暂存目录树时若不计入这些折，就会把它们视为未声明的产物。
    """One set, not two, on the native path - and the reason is the shards.

    A native resume reads its checkpoint metrics from `save_dir/_incremental`, and the
    adopted folds' shards are still there: `clear_fold_predictions` drops one
    `(config, fold)` glob at that fold's start, so only a refit fold loses its own. So
    the adopted folds appear in both populations - the per-checkpoint coverage
    comparison, which would otherwise skip every checkpoint and leave the aggregation
    with nothing to assemble, and the staging-tree validation, which would otherwise
    call them undeclared artifacts.
    """
    body = _function(DEEP_LEARNING, "run_dl_cv")
    seed = next(
        node.value
        for node in ast.walk(body)
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id == "expected_fold_ids"
    )
    assert "adopted" in ast.unparse(seed), (
        f"expected_fold_ids must start from the adopted folds, got {ast.unparse(seed)}"
    )

    fold_ids = _validation_fold_ids(
        DEEP_LEARNING, "run_dl_cv", "validate_deep_checkpoint_population"
    )
    assert "adopted" in fold_ids


def test_the_darts_path_keeps_the_two_populations_apart() -> None:
    # 中文说明
    # Darts 流程从内存中的切片聚合结果，因此两项检查所用的折集合确实不同。
    #
    # `cfg_slices` 只保存本次运行生成的预测，因此，如果在覆盖范围比较中要求包含复用的折，就会跳过所有检查点，导致 `assemble_cv_result` 抛出异常。目录树中仍保存着这些折，所以校验目录树时仍须将它们计入预期集合。
    """The Darts path aggregates from in-memory slices, so the sets genuinely differ.

    `cfg_slices` holds only what this run predicted, so expecting the adopted folds in
    the coverage comparison skips every checkpoint and `assemble_cv_result` raises. The
    tree validation still has to expect them, because the tree holds them.
    """
    darts = REPO / "case_studies" / "utils" / "darts_forecasting.py"
    signature = _function(darts, "run_darts_cv").args
    names = {arg.arg for arg in signature.args + signature.kwonlyargs}
    assert "already_fitted_folds" in names

    fold_ids = _validation_fold_ids(darts, "run_darts_cv", "validate_darts_checkpoint_population")
    assert "already_fitted_folds" in fold_ids, (
        f"the Darts tree validation must expect the adopted folds, got fold_ids={fold_ids}"
    )

    expected = next(
        node
        for node in ast.walk(_function(darts, "run_darts_cv"))
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "expected_fold_ids"
            for target in node.targets
        )
    )
    assert "already_fitted_folds" not in ast.unparse(expected.value), (
        "expected_fold_ids drives the per-checkpoint coverage comparison, and the Darts "
        "path predicts nothing for an adopted fold"
    )


class TestPrunedShardsForceARefit:
    # 中文说明
    # 如果某一折的预测分片已不存在，原生流程就不能复用该折。
    """A fold whose prediction shards have gone cannot be adopted on the native path."""

    @staticmethod
    def _shards(tmp_path: Path, folds, epochs=(5, 10)) -> Path:
        from case_studies.utils.registry.store import incremental_shard_path

        incr = tmp_path / "_incremental"
        incr.mkdir(parents=True, exist_ok=True)
        for fold in folds:
            for epoch in epochs:
                # 文件由生成它的组件命名，确保测试使用的文件布局始终与实际布局一致。
                incremental_shard_path(incr, CONFIG, fold, epoch).write_bytes(b"")
        return tmp_path

    def test_a_fold_with_shards_stays_adopted(self, tmp_path: Path) -> None:
        from case_studies.utils.deep_learning import _folds_with_prediction_shards

        self._shards(tmp_path, (0, 1, 2))
        kept = _folds_with_prediction_shards(tmp_path, [{"config_name": CONFIG}], {0, 1, 2})
        assert kept == {0, 1, 2}

    def test_a_fold_whose_shards_were_pruned_is_refit(self, tmp_path: Path) -> None:
        # 中文说明
        # 如果仍然复用该折，每个检查点的覆盖范围都会缺少一折，最终无结果可组装。
        """Adopting it anyway leaves every checkpoint short and nothing to assemble."""
        from case_studies.utils.deep_learning import _folds_with_prediction_shards

        self._shards(tmp_path, (0, 2))
        kept = _folds_with_prediction_shards(tmp_path, [{"config_name": CONFIG}], {0, 1, 2})
        assert kept == {0, 2}

    def test_a_missing_incremental_directory_adopts_nothing(self, tmp_path: Path) -> None:
        from case_studies.utils.deep_learning import _folds_with_prediction_shards

        assert _folds_with_prediction_shards(tmp_path, [{"config_name": CONFIG}], {0, 1}) == set()
        assert _folds_with_prediction_shards(None, [{"config_name": CONFIG}], {0, 1}) == set()


def test_the_native_resume_checks_its_shards_before_adopting() -> None:
    # 中文说明
    # 缺少这项检查，恢复运行会在重新拟合其他折之后，到聚合阶段才失败。
    """Without this the resume fails at aggregation, after refitting the other folds."""
    names = {
        node.func.id
        for node in ast.walk(_function(DEEP_LEARNING, "run_dl_cv"))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert "_folds_with_prediction_shards" in names
