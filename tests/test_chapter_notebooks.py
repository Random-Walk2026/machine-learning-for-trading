# 中文说明
# 通过 Papermill 注入参数，测试各章的教学笔记本。
#
# 旧的 TEST=1 环境变量会使代码走不同的执行路径，
# 本模块改用 Papermill 向笔记本注入适合中等规模运行的参数覆盖值。
# 每次执行的代码路径都相同，只有运行规模不同。
#
# 设置 ML4T_OUTPUT_DIR 后，如果它指向的目录中包含由
# generate_intermediates.py 预先生成的中间产物，依赖案例研究产物
# （标签、特征、预测结果）的章节笔记本就能找到它们。在 CI 中，测试开始前会将
# 中间产物从 test-data 仓库复制到 ML4T_OUTPUT_DIR。
#
# 用法：
#     # 所有章节
#     pytest tests/test_chapter_notebooks.py -v
#
#     # 指定章节
#     pytest tests/test_chapter_notebooks.py -v -k "ch05"
#
#     # 指定笔记本
#     pytest tests/test_chapter_notebooks.py -v -k "tailgan"
"""Test chapter teaching notebooks via Papermill parameter injection.

Instead of the legacy TEST=1 environment variable (which creates divergent code paths),
this module uses Papermill to inject medium-scale parameter overrides into notebooks.
The same code path always runs; only the scale differs.

When ML4T_OUTPUT_DIR is set and contains pre-generated intermediates (from
generate_intermediates.py), chapter notebooks that depend on case study artifacts
(labels, features, predictions) will find them. This is seeded in CI by copying
intermediates from the test-data repo into ML4T_OUTPUT_DIR before running tests.

Usage:
    # All chapters
    pytest tests/test_chapter_notebooks.py -v

    # Specific chapter
    pytest tests/test_chapter_notebooks.py -v -k "ch05"

    # Specific notebook
    pytest tests/test_chapter_notebooks.py -v -k "tailgan"
"""

from pathlib import Path

import pytest

from tests.pm_helpers import (
    collect_chapter_notebooks,
    current_test_tier,
    get_overrides,
    get_tier,
    gpu_skip_reason,
    missing_required_env,
    run_notebook,
    sole_invocation,
)
from tests.skip_blockers import honoured_skip_reason

REPO_ROOT = Path(__file__).parent.parent

# 收集所有章节的教学笔记本（Ch01-Ch26）
CHAPTER_RANGE = range(1, 27)
CHAPTER_NOTEBOOKS = collect_chapter_notebooks(REPO_ROOT, CHAPTER_RANGE)

# 同时收集各数据集的数据集卡片笔记本（data/*/dataset_card.py、data/*/*/dataset_card.py）
for notebook in sorted(REPO_ROOT.glob("data/**/dataset_card.py")):
    CHAPTER_NOTEBOOKS.append(notebook)

# 显示文字：找到 `{len(CHAPTER_NOTEBOOKS)}` 个待测试的章节笔记本
print(f"Found {len(CHAPTER_NOTEBOOKS)} chapter notebooks to test")


@pytest.mark.parametrize(
    "notebook_path",
    CHAPTER_NOTEBOOKS,
    ids=lambda p: p.relative_to(REPO_ROOT).as_posix().replace("/", "::"),
)
def test_chapter_notebook(notebook_path, populated_data_dir, seeded_output_dir):
    # 中文说明
    # 通过 Papermill 执行章节笔记本，使用适合中等规模运行的参数覆盖值。
    #
    # 每个笔记本均使用以下设置运行：
    # - 生产环境的默认值（读者看到的设置）
    # - 由 Papermill 从 tests/overrides.yaml 注入的参数覆盖值（中等规模）
    # - ML4T_OUTPUT_DIR 指向预先填充的输出目录（含案例研究配置）
    # - MPLBACKEND=Agg，PLOTLY_RENDERER=json（无界面渲染）
    #
    # 标记（在收集测试时通过 conftest.py 添加）：
    # - ``pytest -m gpu`` — 只运行需要 GPU 的笔记本
    # - ``pytest -m "not gpu"`` — 只运行仅使用 CPU 的笔记本
    """Execute a chapter notebook via Papermill with medium-scale overrides.

    Each notebook runs with:
    - Production defaults (what readers see)
    - Papermill-injected overrides from tests/overrides.yaml (medium scale)
    - ML4T_OUTPUT_DIR set to seeded output dir (has case study configs)
    - MPLBACKEND=Agg, PLOTLY_RENDERER=json (headless rendering)

    Markers (applied at collection time via conftest.py):
    - ``pytest -m gpu`` — run only GPU-requiring notebooks
    - ``pytest -m "not gpu"`` — run only CPU notebooks
    """
    rel_path = notebook_path.relative_to(REPO_ROOT).with_suffix("")
    overrides = get_overrides(str(rel_path))

    # 按测试层级选择笔记本：如果笔记本的层级与当前运行的层级不符，就跳过。
    # 默认层级为 per_commit。weekly/on_demand 层级的笔记本需要由各自的专用
    # 工作流显式设置 ML4T_TEST_TIER。
    nb_tier = get_tier(overrides)
    run_tier = current_test_tier()
    if nb_tier != run_tier:
        pytest.skip(f"Tier {nb_tier} — current run tier is {run_tier}")

    # 如果覆盖配置指定跳过（例如缺少测试数据），就跳过。只有在跳过理由所依据的条件
    # 仍然成立时，才会跳过。因此，一旦测试夹具补充了所需文件，或镜像中新增了所需模块，
    # 就会自动停止跳过，无需修改此处。若跳过声明已经过期，tests/test_skip_blockers.py
    # 会使构建失败。
    if reason := honoured_skip_reason(overrides):
        pytest.skip(f"Skipped: {reason}")

    # 笔记本运行所必需的凭据（如 EDGAR_IDENTITY）。
    if absent := missing_required_env(overrides):
        pytest.skip(f"Requires {', '.join(absent)} (unset in this environment)")

    # 检查能否导入所需模块（如 gensim、signatory、duckdb）
    requires = overrides.get("requires_import")
    if requires:
        pkg = requires if isinstance(requires, str) else requires[0]
        try:
            __import__(pkg)
        except ImportError:
            pytest.skip(f"Requires {pkg} (not installed in this Docker image)")

    # 检查 GPU 要求
    reason = gpu_skip_reason(overrides)
    if reason:
        pytest.skip(reason)

    timeout = overrides.get("timeout", 300)
    # 每个章节笔记本只运行一次。如果某个配置项声明了多次调用，`sole_invocation` 会抛出异常，
    # 不会悄悄取第一项。只执行五次调用中的一次就报告笔记本已得到测试，
    # 正是这套配置语法要防止的问题。
    parameters = sole_invocation(overrides, key=str(rel_path)).parameters

    # 数据层笔记本需要从各自所在的目录运行（以便找到 config.yaml）
    notebook_cwd = notebook_path.parent if "data/" in str(rel_path) else None

    result = run_notebook(
        py_path=notebook_path,
        parameters=parameters,
        timeout=timeout,
        output_dir=seeded_output_dir,
        data_dir=populated_data_dir,
        cwd=notebook_cwd,
    )

    if result["status"] == "error":
        pytest.fail(
            f"\n{'=' * 70}\n"
            f"Notebook failed: {rel_path}\n"
            f"{'=' * 70}\n"
            f"Error: {result['error']}\n"
            f"{'=' * 70}\n"
        )
