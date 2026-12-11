# 中文说明
# 使用研究 API 的笔记本必须能使用已填充数据的注册库。
#
# 两个缺陷一个藏在另一个后面，两个都没有显现出来。
#
# 数据填充程序自行维护了一份只含九张表的注册库 DDL，其文档字符串声称这份 DDL 与 `REGISTRY_SCHEMA_SQL`“完全一致”。没有任何检查验证这一说法，两者已经相差十三张表和两列。
#
# 仅修复这一处并未改变测试套件的实际执行路径，因为 `conftest` 会在 `seed_results` 运行前从 `test-data` 复制一个注册库，随后 `_seed_registry_db` 只检查五列就判定“模式已完全更新”，并提前返回。随附的九个注册库都具备这五列，却都缺少同样的十三张表，因此修正后的 DDL 从未执行。
#
# **因此，这些测试针对的是复制过来的注册库，而非新建的注册库。** 向空目录填充数据的测试，无论使用有缺陷的填充程序还是修复后的版本，都会通过。正因如此，第一次修复明明没有奏效，测试却显示它已生效。
"""A seeded registry must be usable by a notebook on the research API.

Two defects, one behind the other, both invisible.

The seeder wrote its own nine-table copy of the registry DDL under a docstring
promising it matched `REGISTRY_SCHEMA_SQL` "exactly". Nothing checked that promise and
it had drifted by thirteen tables and two columns.

Fixing that alone changed nothing on the path the suite takes, because `conftest` copies
a registry out of `test-data` before `seed_results` runs, and `_seed_registry_db` then
returned early on a five-column "fully current schema" check. All nine shipped
registries satisfy those five columns while missing the same thirteen tables, so the
corrected DDL was never reached.

**These tests therefore exercise the copied registry, not a fresh one.** A test that
seeds into an empty directory passes against both the broken and the fixed seeder, which
is how the first fix was measured as working when it was not.
"""

from __future__ import annotations

import re
import shutil
import sqlite3
from pathlib import Path

import pytest

from case_studies.research.catalog import _frame, _registry_rows
from case_studies.utils.registry.specs import IDENTITY_VERSION
from case_studies.utils.registry.store import REGISTRY_SCHEMA_SQL
from tests.fixtures.seed_results import seed_results

CASE_STUDY = "fx_pairs"


@pytest.fixture(scope="module")
def seeded(tmp_path_factory, intermediates_dir) -> Path:
    # 中文说明
    # 复现 conftest 的执行顺序：先复制随附的中间产物，再填充数据。
    #
    # 中间产物的根目录取自 ``conftest`` 自身的测试夹具，而不是此处的常量。本模块以前硬编码了 ``~/ml4t/test-data/intermediates``。这是工作站上检出数据的位置，但运行器从不会在那里查找，因为 CI 会将 test-data 检出到工作区下。因此，每个 CI 作业都会跳过这里的所有测试。这个文件本以“无法运行的检查不能算作通过”为前提，结果却因为六项测试全部跳过而显示为通过。
    """Reproduce conftest's order: copy the shipped intermediates, then seed.

    The intermediates root comes from ``conftest``'s own fixture rather than from a
    constant here. This module used to hard-code ``~/ml4t/test-data/intermediates``,
    which is where the checkout sits on a workstation and nowhere a runner ever looks:
    CI checks test-data out under the workspace. Every test here therefore skipped in
    every CI job, and a file whose own premise is that a check which cannot run must
    not read as a pass was reading as a pass on the strength of six skips.
    """
    if intermediates_dir is None:
        pytest.skip("no test-data intermediates on this checkout")
    src = intermediates_dir / CASE_STUDY
    if not (src / "run_log" / "registry.db").is_file():
        pytest.skip(f"no shipped registry at {src}")
    root = tmp_path_factory.mktemp("seed893")
    shutil.copytree(src, root / CASE_STUDY)
    seed_results(root, [CASE_STUDY])
    return root / CASE_STUDY


def test_the_shipped_registry_is_the_one_under_test(seeded: Path) -> None:
    # 中文说明
    # 先验证检查本身的前提：如果受测对象不再是复制过来的注册库，其余测试就什么也证明不了。
    """Guard the guard: if this stops being the copied registry, the rest proves nothing."""
    with sqlite3.connect(seeded / "run_log" / "registry.db") as db:
        n_folds = db.execute("SELECT COUNT(*) FROM fold_metrics").fetchone()[0]
    # 通过 fold_metrics 可以区分这两个注册库。随附的 fx_pairs 注册库有 2099 行，而从头填充时每个预测恰好写入两行，总共只有几十行。training_runs 的行数无法区分两者，随附的注册库在该表中有 19 行，因此这里选择能区分两者的表来做断言。
    assert n_folds > 1000, (
        f"only {n_folds} fold_metrics rows: this is a freshly seeded registry, not the "
        "one shipped in test-data, so these tests are measuring the wrong path"
    )


def test_seeded_predictions_are_usable_by_the_research_catalog(seeded: Path) -> None:
    # 中文说明
    # 重建后的笔记本运行到第一个可执行单元格时出现的端到端故障表现。
    """The end-to-end symptom a rebuilt notebook hits at its first executable cell."""
    frame = _frame(_registry_rows(seeded, "workspace"))
    assert frame.height > 0, "the registry resolved no prediction rows at all"
    assert frame["identity_status"].unique().to_list() == ["current"]
    assert frame.filter(frame["complete"]).height == frame.height, (
        "every row must be complete; a partial row is what made the catalog look empty"
    )


def test_the_registry_carries_every_canonical_table(seeded: Path) -> None:
    # 中文说明
    # 问题源于数据库模式偏离了规范，因此断言检查整个模式，而非单独一列。
    """Drift caused this, so the assertion is on the schema, not on one column."""
    expected = set(re.findall(r"CREATE TABLE IF NOT EXISTS (\w+)", REGISTRY_SCHEMA_SQL))
    with sqlite3.connect(seeded / "run_log" / "registry.db") as db:
        actual = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert expected <= actual, f"missing: {sorted(expected - actual)}"


def test_training_runs_follow_the_current_identity_version(seeded: Path) -> None:
    # 中文说明
    # 直接读取版本常量，测试夹具在下次版本号递增时就仍能正常工作。
    """Reading the constant is what makes the fixture survive the next bump."""
    with sqlite3.connect(seeded / "run_log" / "registry.db") as db:
        versions = {r[0] for r in db.execute("SELECT identity_version FROM training_runs")}
    assert versions == {IDENTITY_VERSION}


def test_declining_the_preview_tier_suppresses_the_injection(tmp_path) -> None:
    # 中文说明
    # 传入 `research_preview=False` 必须能阻止注入执行层级，仅能接受这个参数还不够。
    #
    # 此测试只验证辅助函数约定的行为。无论那两处读取 `overrides["research_preview"]` 的调用是否存在，测试都会通过。测试最初写成时就是如此，尽管当时的名称声称调用处也得到了验证。这正是本分支要消除的那种空有形式的测试。两处调用都只用一行透传参数，其效果体现为 fx_pairs 的笔记本 13-16 能够执行。如果不运行笔记本，就没有可以用断言验证这一效果的切入点。
    #
    # 对于同时声明 `EXECUTION_TIER` 和 `WORKSPACE` 的任何笔记本，测试框架都会注入预览层级。同时声明这两个参数意味着“此笔记本可以缩小规模独立运行”。在指定层级写入数据的笔记本符合这一条件，但只在该层级读取数据的笔记本并不符合：只有生成数据的笔记本已将结果写入同一工作区，读取数据的笔记本才能独立运行，而逐个测试笔记本的套件每次都只运行一个笔记本。如果不能选择退出预览层级，这类笔记本就会筛选根本没有任何程序写入的预览行，并停在第一个单元格。
    """`research_preview=False` must suppress the tier injection, not merely be accepted.

    This covers the helper contract only. It passes with or without the two call sites
    that read `overrides["research_preview"]`, which was true when it was first written
    under a name claiming otherwise - the same vacuity this branch exists to remove. The
    call sites are a one-line pass-through whose effect shows up as fx_pairs 13-16
    executing; there is no seam to assert it at without running a notebook.

    The harness injects the preview tier for any notebook declaring both
    `EXECUTION_TIER` and `WORKSPACE`. That pair means "this runs self-contained at
    reduced scale", which is true of a notebook that WRITES at the tier it is handed
    and false of one that only READS at it: the reader is self-contained only if its
    producer ran into the same workspace, and the per-notebook suite runs each
    notebook alone. Without the opt-out such a notebook filters for preview rows
    nothing wrote and stops at its first cell.
    """
    from tests.pm_helpers import injected_parameters

    py_path = tmp_path / "13_backtest.py"
    py_path.write_text(
        '# %% tags=["parameters"]\n'
        'CASE_STUDY_ID = "fx_pairs"\n'
        'EXECUTION_TIER = "canonical"\n'
        'WORKSPACE: str = ""\n'
        "\n"
        "# %%\n"
        "print(EXECUTION_TIER)\n"
    )

    injected = injected_parameters(py_path, {}, tmp_path, research_preview=True)
    assert injected["EXECUTION_TIER"] == "preview", (
        "the pair must still opt a producer into the preview tier; if this stops "
        "holding, the opt-out below is measuring nothing"
    )

    declined = injected_parameters(py_path, {}, tmp_path, research_preview=False) or {}
    assert "EXECUTION_TIER" not in declined, "declining must leave the declared tier alone"
    # 但退出预览层级时绝不能同时放弃工作区隔离。将 WORKSPACE 留空会使 open_study 沿 workspace=None 分支进入 Study.regenerate。这是就地生成生产数据的路径，在维护者的工作树中会直接写入已发布的注册库。2026-08-24 实测发现，一次测试运行向真实的 fx_pairs 注册库写入了 13 个正式总体、1 个候选集和 269 次回测记录，还将一个尚不完整的总体冻结了。测试框架必须完全无法进入这条路径。
    assert declined.get("WORKSPACE") == str(tmp_path.resolve()), (
        "declining the preview tier must still isolate the workspace, or the run writes "
        "to the maintainer's published artifacts"
    )


def test_every_prediction_has_a_coverage_row(seeded: Path) -> None:
    # 中文说明
    # 检查行数，因为 `INSERT OR IGNORE` 会静默忽略违反约束的插入操作。
    #
    # `prediction_coverage.artifact_digest` 定义为 `TEXT NOT NULL`。早期版本的填充程序在这里插入 NULL，打算稍后补齐。由于使用了 `INSERT OR IGNORE`，每一行都被丢弃，却没有报错。上面的目录测试仍然通过，因为它只检查已有行，并不检查共有多少行。
    """The count, because `INSERT OR IGNORE` turns a constraint violation into silence.

    `prediction_coverage.artifact_digest` is `TEXT NOT NULL`. An earlier version of the
    seeder inserted NULL there intending to fill it later; under `INSERT OR IGNORE` every
    row was dropped without error, and the catalog test above still passed because it
    asserts on the rows that exist rather than on how many there are.
    """
    with sqlite3.connect(seeded / "run_log" / "registry.db") as db:
        n_pred = db.execute("SELECT COUNT(*) FROM prediction_sets").fetchone()[0]
        n_cov = db.execute("SELECT COUNT(*) FROM prediction_coverage").fetchone()[0]
    assert n_pred > 0
    assert n_cov == n_pred, f"{n_pred} predictions but {n_cov} coverage rows"


def test_recorded_artifact_digests_match_the_artifacts(seeded: Path) -> None:
    # 中文说明
    # `PredictionResult.complete` 的检查比目录中的 `complete` 列更严格。
    #
    # 目录只读取 `coverage.status`，而 `results.py:419-423` 还会核对 Parquet 文件的 `value_digest` 是否与记录的摘要一致。`value_digest` 生成的摘要有 16 个字符，测试夹具过去却记录了一个用 `_make_hash` 造出的 12 字符值，因此填充生成的预测没有一个能通过更严格的检查。一个总体可以根据目录顺利冻结，随后却无法通过自身的 `require_complete` 检查。
    """`PredictionResult.complete` is stricter than the catalog's `complete` column.

    The catalog reads `coverage.status` and stops; `results.py:419-423` additionally
    verifies `value_digest` of the parquet against the recorded digest. The fixture used to
    record a fabricated 12-character `_make_hash` value where `value_digest` produces 16, so
    no seeded prediction could satisfy the stricter check and a population would freeze
    cleanly from the catalog and then fail its own `require_complete`.
    """
    import polars as pl

    from case_studies.utils.artifact_digest import value_digest

    with sqlite3.connect(seeded / "run_log" / "registry.db") as db:
        rows = db.execute(
            "SELECT prediction_hash, artifact_digest FROM prediction_coverage"
        ).fetchall()

    checked = 0
    for p_hash, recorded in rows:
        artifact = seeded / "run_log" / "predictions" / p_hash / "predictions.parquet"
        if not artifact.is_file():
            continue
        assert recorded, f"{p_hash} has an artifact but no recorded digest"
        assert value_digest(pl.read_parquet(artifact)) == recorded, (
            f"{p_hash}: recorded {recorded!r} does not describe the artifact on disk"
        )
        checked += 1
    assert checked > 0, "no seeded prediction had an artifact to check"


def test_seeded_fold_ids_match_the_declared_fold_count(seeded: Path) -> None:
    # 中文说明
    # 合成的面板必须列出其所属训练运行声明的所有折。
    #
    # `insight_chapter.load_selected_predictions` 从训练规格中读取折数，如果产物 `fold` 列中的折编号与 `range(n_folds)` 不完全一致，就会拒绝该产物。填充程序却不分情况，为每个哈希值都写入两折网格。733 个 etfs 预测中有 732 个声明了八折，因此这一做法对它们都是错的。只要采样器把其中一个抽到可供选择的位置，`13_dl_time_series/12_case_study_insights` 就会运行失败。
    """A fabricated panel has to enumerate the folds its own training run declares.

    `insight_chapter.load_selected_predictions` reads the fold count off the training spec
    and refuses an artifact whose `fold` column is not exactly `range(n_folds)`. The seeder
    wrote a two-fold grid for every hash regardless, which is wrong for 732 of the 733 etfs
    predictions (they declare eight) and took `13_dl_time_series/12_case_study_insights`
    down the moment the sampler drew one of them into a selectable position.
    """
    import json as _json

    import polars as pl

    from case_studies.utils.registry.specs import declared_fold_count

    with sqlite3.connect(seeded / "run_log" / "registry.db") as db:
        rows = db.execute(
            "SELECT ps.prediction_hash, t.spec_json FROM prediction_sets ps "
            "JOIN training_runs t ON ps.training_hash = t.training_hash"
        ).fetchall()

    checked = 0
    for p_hash, spec_json in rows:
        artifact = seeded / "run_log" / "predictions" / p_hash / "predictions.parquet"
        if not artifact.is_file() or not spec_json:
            continue
        declared = declared_fold_count(_json.loads(spec_json))
        if declared <= 0:
            continue
        observed = sorted(pl.read_parquet(artifact)["fold"].unique().to_list())
        assert observed == list(range(declared)), (
            f"{p_hash}: declares {declared} folds, artifact carries {observed}"
        )
        checked += 1
    assert checked > 0, "no seeded prediction declared a fold count to check"
