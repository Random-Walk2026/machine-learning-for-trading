# 中文说明
# 预览运行不得向正式注册表查询自身的拟合结果是否已发布。
#
# `Study.activate` 将所有写入定向到 `.preview/<case>`，并特意让 `study.root` 继续指向已发布的案例目录。于是 `split_unpublished_members` 会到正式注册表中查询仅存在于工作区的哈希值。这样的查询必然返回空结果。2026-09-05，冒烟测试流程运行到 etfs 的六个笔记本（13、14、15、16、17 和 20）时，它们正是因为这个空结果而拒绝继续运行：预览工作区注册了 247 个预测集，但没有任何已发布的集合列出其中任何一个，因而提示“没有已发布的预测集可供扫描”。
#
# 这个问题出现在维护者的运行路径上，CI 中不会出现。当案例研究的生成目录不是符号链接时，`open_study` 会返回一个隔离的研究实例，其根目录就是工作区。每次 CI 检出和每个全新克隆都属于这种情况。用 `new-worktree.sh --case-study` 创建的工作树会将这些目录设为符号链接，因此会走重新生成路径，其根目录仍指向正式案例目录。每次冒烟测试走的都是这条路径。
"""A preview run must not be asked whether the canonical registry publishes its own fits.

`Study.activate` sends every write into `.preview/<case>` and deliberately leaves `study.root`
on the released case directory, so `split_unpublished_members` asked the CANONICAL registry
about hashes that only exist in the workspace. The answer is empty by construction, and empty
is what six etfs notebooks - 13, 14, 15, 16, 17 and 20 - refused on when the smoke chain reached
them on 2026-09-05: 247 prediction sets registered in the preview workspace, none of them
listed by any released population, "nothing published to sweep".

It bites on the maintainer path rather than in CI. `open_study` returns an isolated study, whose
root IS the workspace, when the case study's generated directories are not symlinks - every CI
checkout and every clean clone. A worktree built by `new-worktree.sh --case-study` symlinks them,
so it takes the regeneration path, where root stays canonical. That is the path every smoke run
executes on.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import polars as pl

from case_studies.research.contracts import ExecutionTier
from case_studies.research.population import split_unpublished_members
from case_studies.research.workspace import Study
from case_studies.utils.registry.store import _open_registry

RELEASED = ["released_a", "released_b"]
FITTED_IN_PREVIEW = ["preview_x", "preview_y"]


def _publish(case_dir: Path, members: list[str]) -> None:
    # 中文说明
    # 向注册表写入一代集合，其成员为 ``members`` 中所列各项。
    """Give a registry one population generation listing ``members``."""
    _open_registry(case_dir).close()
    db = sqlite3.connect(case_dir / "run_log" / "registry.db")
    db.execute(
        "INSERT INTO official_populations "
        "(population_hash, name, member_kind, snapshot_json, supersedes_hash, created_at) "
        "VALUES (?,?,?,?,?,?)",
        ("gen1", "etfs:models", "prediction", "{}", None, "2026-09-05T00:00:00Z"),
    )
    db.executemany(
        "INSERT INTO official_population_members (population_hash, member_hash, ordinal) "
        "VALUES (?,?,?)",
        [("gen1", m, i) for i, m in enumerate(members)],
    )
    db.commit()
    db.close()


def _study(tmp_path: Path, tier: ExecutionTier) -> Study:
    # 中文说明
    # `open_study` 在重新生成路径上构建的结构：根目录指向正式案例目录，写入则落在别处。
    """The shape `open_study` builds on the regeneration path: root canonical, writes elsewhere."""
    release_case = tmp_path / "release" / "etfs"
    (release_case / "run_log").mkdir(parents=True)
    _publish(release_case, RELEASED)

    output_root = tmp_path / "workspace"
    preview_case = output_root / ".preview" / "etfs"
    preview_case.mkdir(parents=True)
    _open_registry(preview_case).close()

    return Study(
        case_study="etfs",
        root=release_case,
        release_root=tmp_path / "release",
        output_root=output_root,
        read_only=False,
        manifest={"schema_version": 1, "case_study": "etfs"},
        execution_tier=tier,
    )


def test_a_preview_keeps_the_predictions_it_just_fitted(tmp_path: Path) -> None:
    # 中文说明
    # 预览注册表没有声明任何集合，因此无法查询成员资格，也就不会过滤掉任何项。修复前，这里会返回空的 `live`，笔记本随即拒绝继续运行。
    """The preview registry declares no population, so membership cannot be asked and nothing
    is filtered. Before the fix this returned an empty `live` and the notebook refused."""
    study = _study(tmp_path, ExecutionTier.PREVIEW)
    index = pl.DataFrame({"prediction_hash": FITTED_IN_PREVIEW})

    split = split_unpublished_members(study, index)

    assert split.live["prediction_hash"].to_list() == FITTED_IN_PREVIEW
    assert split.retired.height == 0


def test_the_canonical_tier_still_filters_to_what_is_published(tmp_path: Path) -> None:
    # 中文说明
    # 阴性对照。如果修复只是停止查询，测试就可能在没有实际检验成员筛选的情况下通过：已发布版本的注册表公布了两个哈希值，仍须排除其余所有哈希值。
    """The negative control. If the fix had simply stopped asking, this would pass vacuously:
    the released registry publishes two hashes and must still exclude everything else."""
    study = _study(tmp_path, ExecutionTier.CANONICAL)
    index = pl.DataFrame({"prediction_hash": [*RELEASED, "never_published"]})

    split = split_unpublished_members(study, index)

    assert split.live["prediction_hash"].to_list() == RELEASED
    assert split.retired["prediction_hash"].to_list() == ["never_published"]
