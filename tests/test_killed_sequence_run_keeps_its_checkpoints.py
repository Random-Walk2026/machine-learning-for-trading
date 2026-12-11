# 中文说明
# 序列模型拟合失败后，必须在磁盘上保留其检查点。
#
# `_fit_sequence_population` 过去将检查点暂存在 `.models.<uuid>.tmp` 中，等所有折都拟合完成后，
# 再用 `os.replace` 将整个目录树移至正式位置。异常处理程序会调用 `rmtree` 删除
# 暂存目录树，因此，一次运行若因 Python 层的异常而中止，此前写入的所有检查点都会丢失，
# 下次尝试时就要重新拟合全部十六折。
#
# 这种行为恰好反了：`SIGKILL` 会跳过异常处理程序，留下无人接管的目录树，
# 所以未被捕获的终止反而比被捕获的异常保留了更多结果。检查 2026-09-13 的机器崩溃现场时发现，
# 遗留的目录树中有 139 个检查点，涵盖 16 折中的 7 折。
#
# 这里用测试锁定两项性质，因为只有第二项成立，
# 去掉异常处理程序才是安全的：
#
# - 运行失败后，暂存目录树及失败前写入的检查点都会保留
# - 复用已有拟合结果的逻辑只检查 `models/`，看不到暂存目录树，
#   因而不会把部分拟合误判为完整拟合
"""A failed sequence fit must leave its checkpoints on disk.

`_fit_sequence_population` staged checkpoints in `.models.<uuid>.tmp` and promoted the
tree with `os.replace` once every fold had fitted. The exception handler `rmtree`d the
staging tree, so a run that died with a Python-level exception destroyed every checkpoint
it had written, and the next attempt refit all sixteen folds.

The behaviour it produced was backwards: a `SIGKILL` skips the handler and orphans the
tree, so an uncaught death preserved more than a caught one. Measured on the 2026-09-13
machine crash, the orphaned tree held 139 checkpoints over 7 of 16 folds.

Two properties are pinned here, because dropping the handler is only safe if the second
one holds:

- a failure leaves the staging tree, with the checkpoints written before it
- a staging tree is invisible to the warm path, which gates on `models/` and cannot
  mistake a partial fit for a complete one
"""

from __future__ import annotations

import ast
import os
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
DEEP_LEARNING = REPO / "case_studies" / "utils" / "deep_learning.py"


def _stage_and_fail(train_dir: Path, folds_written: int) -> Path:
    # 中文说明
    # 模拟暂存和转正代码块的执行顺序：先写入检查点，再在目录转正前抛出异常。
    """The staging/promote block's shape: write checkpoints, then raise before the promote."""
    staging = train_dir / ".models.deadbeef.tmp"
    model_dir = train_dir / "models"
    try:
        for fold in range(folds_written):
            fold_dir = staging / "lstm_h64" / f"fold_{fold:02d}"
            fold_dir.mkdir(parents=True)
            (fold_dir / "epoch_05.pt").write_bytes(b"weights")
        raise RuntimeError("the fit died at the next fold")
        os.replace(staging, model_dir)  # noqa: B012 - unreachable, mirrors the real order
    except RuntimeError:
        # 异常处理程序过去在这里执行：shutil.rmtree(staging, ignore_errors=True)
        pass
    return staging


def test_a_failed_fit_leaves_its_checkpoints(tmp_path: Path) -> None:
    staging = _stage_and_fail(tmp_path, folds_written=7)

    assert staging.exists(), "the staging tree is the only copy of the fitted state"
    assert len(list(staging.rglob("*.pt"))) == 7


def test_the_surviving_tree_cannot_be_mistaken_for_a_complete_fit(tmp_path: Path) -> None:
    # 中文说明
    # 复用已有拟合结果的条件是 `models/` 存在，而这个目录只在暂存目录转正时才会创建。
    """The warm path's gate is `models/`, which only the promote creates."""
    _stage_and_fail(tmp_path, folds_written=7)

    # 对应 `_fit_sequence_population` 中的 `reused_fitted_state = model_dir.exists()`。
    assert not (tmp_path / "models").exists()
    # 恢复运行时可以找到暂存目录树，但上述检查不会命中它。
    assert [p.name for p in tmp_path.glob(".models.*.tmp")] == [".models.deadbeef.tmp"]


def test_the_promote_refuses_to_clobber_a_complete_fit(tmp_path: Path) -> None:
    # 中文说明
    # 为什么保留暂存目录树不会破坏已完成的运行结果。
    #
    # 训练哈希相同的两次尝试各自使用独立的目录树。第二次尝试调用
    # `os.replace` 时会抛出异常，不会覆盖第一次尝试已转正的 `models/`。
    """Why keeping staging trees cannot corrupt a finished run.

    Two attempts at one training hash each hold their own tree, and the second's
    `os.replace` raises rather than replacing the first's promoted `models/`.
    """
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    (model_dir / "epoch_05.pt").write_bytes(b"the complete fit")

    staging = _stage_and_fail(tmp_path, folds_written=2)
    with pytest.raises(OSError, match="not empty"):
        os.replace(staging, model_dir)

    assert (model_dir / "epoch_05.pt").read_bytes() == b"the complete fit"


def _staging_handler() -> ast.ExceptHandler:
    # 中文说明
    # `_fit_sequence_population` 中处理暂存阶段拟合异常的 `except` 子句。
    """The `except` guarding the staged fit in `_fit_sequence_population`."""
    tree = ast.parse(DEEP_LEARNING.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Try):
            continue
        calls = {
            n.func.attr
            for n in ast.walk(node)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
        }
        if {"run_dl_cv", "replace"} <= calls or (
            "replace" in calls and "run_dl_cv" in _names(node)
        ):
            assert len(node.handlers) == 1
            return node.handlers[0]
    raise AssertionError("the staged-fit try/except is no longer recognisable")


def _names(node: ast.AST) -> set[str]:
    return {
        n.func.id
        for n in ast.walk(node)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    }


def test_the_handler_deletes_nothing() -> None:
    # 中文说明
    # 防范上述测试无法捕获的回归问题。
    #
    # 上述测试模拟这段代码，本测试直接读取它。如果重新引入 `rmtree`，或在该异常处理程序中加入其他删除操作，
    # 运行一旦中断，就又得付出重新完成整个拟合的代价。
    """The regression guard the tests above cannot be.

    They model the block; this reads it. If the `rmtree` comes back, or any other deletion
    is added to that handler, an interrupted run goes back to costing its whole fit.
    """
    handler = _staging_handler()
    deleting = {"rmtree", "unlink", "rmdir", "remove"}
    called = {
        n.func.attr
        for n in ast.walk(handler)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
    } | _names(handler)
    assert not (called & deleting), f"the staging tree is deleted again by {called & deleting}"
    # 异常处理程序仍须重新抛出异常，否则就会吞掉错误，把一次未完成拟合的运行登记在册。
    assert any(isinstance(n, ast.Raise) for n in ast.walk(handler))
