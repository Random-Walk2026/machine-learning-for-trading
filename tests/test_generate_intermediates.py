# 中文说明
# tests/generate_intermediates.py 判定一个工作单元已完成的条件。
#
# 这个脚本以前会在两种情况下误报成功，使过期的测试夹具看起来像是
# 刚刚生成的：
#
# - 如果流水线中的某个阶段（01-05）在 ``tests/overrides.yaml`` 中标为 ``skip``，
#   该案例研究的所有后续阶段也会被跳过。由于跳过不计为失败，
#   即使这些阶段什么都没生成，运行仍会以状态码 0 退出；
# - 如果 ``--case-studies`` 的值没有匹配任何案例研究，它就不会出现在 ``results`` 中，
#   失败计数因而仍为零，即使拼错名称，运行也会显示成功。
#
# 生成器和限时 CI 作业读取同一个 ``skip`` 键，却需要不同的处理方式：
# CI 作业要控制运行时间，生成器则要生成该作业所需的产物。
# ``--ignore-skips`` 提供了后一种处理方式。
"""What tests/generate_intermediates.py treats as a completed unit of work.

Two ways this script used to report success it had not earned, both of which left
a stale fixture looking freshly built:

- a pipeline stage (01-05) marked ``skip`` in ``tests/overrides.yaml`` cascaded to
  every later stage of that case study, and skips were not counted as failures, so
  the run exited 0 having generated nothing for those stages;
- a ``--case-studies`` value naming nothing never entered ``results``, so the
  failure count stayed zero and a typo produced a green run.

The generator and the timed CI job read the same ``skip`` key and want different
answers from it: the job is protecting a time budget, generation is producing the
artifact that job consumes. ``--ignore-skips`` is that second answer.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.generate_intermediates import (  # noqa: E402
    CASE_STUDIES,
    FAILED,
    INCOMPLETE,
    NOT_RUN,
    OK,
    SKIPPED,
    exit_code,
    resolve_case_studies,
    seed_configs,
)

# --- 请求的案例名称 ---------------------------------------------------------


def test_resolve_case_studies_returns_the_request_when_every_name_is_known() -> None:
    assert resolve_case_studies(["etfs", "cme_futures"]) == ["etfs", "cme_futures"]


def test_resolve_case_studies_rejects_a_name_that_matches_nothing() -> None:
    with pytest.raises(ValueError, match="cme_future"):
        resolve_case_studies(["etfs", "cme_future"])


def test_resolve_case_studies_names_the_supported_list_in_the_error() -> None:
    with pytest.raises(ValueError, match="us_equities_panel"):
        resolve_case_studies(["typo"])


# --- 退出状态 -------------------------------------------------------------


def test_a_run_where_everything_ran_exits_zero() -> None:
    assert exit_code({"etfs::01_x": OK, "etfs::02_y": OK}) == 0


def test_a_stage_skipped_above_the_pipeline_does_not_fail_the_run() -> None:
    # 中文说明
    # 阶段 17 是使用留出集的笔记本，跳过它不会妨碍生成其他产物。
    """Stage 17 is a holdout notebook: skipping it leaves nothing else unbuilt."""
    assert exit_code({"etfs::01_x": OK, "etfs::17_holdout": SKIPPED}) == 0


def test_a_failed_stage_exits_nonzero() -> None:
    assert exit_code({"etfs::01_x": FAILED, "etfs::02_y": NOT_RUN}) == 1


def test_an_incomplete_unit_exits_nonzero() -> None:
    # 中文说明
    # 本文件要防止的回归问题是把连带跳过后续阶段的运行误判为成功。
    """The regression this file exists for: a cascading skip is not a success."""
    assert exit_code({"cme::04_model_based_features": INCOMPLETE, "cme::05_eval": NOT_RUN}) == 1


def test_stages_not_run_behind_an_incomplete_one_do_not_by_themselves_fail() -> None:
    assert exit_code({"etfs::05_eval": NOT_RUN}) == 0


# --- 配置初始化范围 ----------------------------------------------------


def test_seed_configs_writes_only_the_case_studies_it_was_given(tmp_path: Path) -> None:
    # 中文说明
    # 只重新生成指定案例的数据时，不得改写其余八个案例研究的配置。
    """A scoped regeneration must not rewrite eight other case studies' configs."""
    seed_configs(tmp_path, ["cme_futures"])

    seeded = {p.name for p in tmp_path.iterdir() if p.is_dir()}
    assert "cme_futures" in seeded
    assert seeded & set(CASE_STUDIES) == {"cme_futures"}


def test_seed_configs_defaults_to_every_case_study(tmp_path: Path) -> None:
    seed_configs(tmp_path)

    seeded = {p.name for p in tmp_path.iterdir() if p.is_dir()}
    assert set(CASE_STUDIES) <= seeded


def test_seed_configs_refreshes_shared_presets_over_an_existing_tree(tmp_path: Path) -> None:
    # 中文说明
    # 案例研究的配置初始化后，它引用的每个预设都必须能按名称找到。
    #
    # 以前只有满足 ``not dst.exists()`` 才会复制共享预设，因此只会在尚无
    # ``config/`` 的目录树中复制一次，此后不再复制。首次生成后添加或修改的预设
    # 始终未能同步到测试夹具。尽管相应文件自首次发布起就已在仓库中，引用它的笔记本
    # 仍会报错 ``Preset not found``。sp500_options/06_linear 在 2026-09-06
    # 就是这样运行失败的。
    #
    # 本测试检验的是初始化应达到的结果：在已有过期 ``config/`` 的目录树上
    # 重新初始化配置，然后检查已初始化案例研究的训练菜单所引用的每个预设
    # 是否都存在。沿用旧的复制条件会导致测试失败，任何遗漏预设的实现
    # 也无法通过这项测试。
    """Every preset a seeded case study names has to resolve after seeding.

    The shared preset copy used to be guarded on ``not dst.exists()``, so it ran once
    on a tree that had no ``config/`` and never again. A preset added or edited after
    that first generation never reached the fixture, and the notebook that named it
    failed with ``Preset not found`` against a file that had been in the repo since the
    initial release - which is how sp500_options/06_linear went down on 2026-09-06.

    Written against the contract rather than the copy: seed over a tree that already
    holds a stale ``config/``, then require that every preset named by a seeded case
    study's training menus exists. That fails on the old guard and cannot be satisfied
    by any implementation that leaves a preset behind.
    """
    stale = tmp_path / "config" / "lasso"
    stale.mkdir(parents=True)
    (stale / "lasso_a0.1.yaml").write_text("stale: true\n")

    seed_configs(tmp_path, ["sp500_options"])

    named: set[str] = set()
    for menu in (tmp_path / "sp500_options" / "config" / "training").glob("*.yaml"):
        for line in menu.read_text().splitlines():
            entry = line.strip()
            if entry.startswith("- "):
                named.add(entry[2:].strip().strip("\"'"))

    assert named, "no presets named by sp500_options' training menus"
    available = {p.stem for p in (tmp_path / "config").rglob("*.yaml")}
    assert named <= available, f"presets named but not seeded: {sorted(named - available)}"
    assert "stale" not in (stale / "lasso_a0.1.yaml").read_text()
