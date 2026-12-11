# 中文说明
# 测试需要 Docker 环境（py312、neo4j、benchmark）的笔记本。
#
# 测试方式与 test_chapter_notebooks.py 相同，也遵循相同的跳过声明。
#
# 此前，这个测试会忽略跳过声明。当时的理由是，跳过意味着缺少某个模块（signatory、gensim、esig、tfcausalimpact、Neo4j），而镜像提供了该模块，因此只有照常运行，测试才能覆盖这些笔记本。这个前提现已不再成立。如今，依赖项由镜像提供的笔记本都带有 ``docker_env`` 和 ``requires_import``，没有 ``skip``。overrides.yaml 中其余的每条 ``skip: true`` 都声明了 ``skip_blocker``，指明涉及的测试夹具、登记表或外部条件。镜像不会补齐声明所指的测试夹具缺口、登记候选集或接入 CUDA 设备。因此，忽略跳过声明并没有让这些笔记本在问题已解决的条件下运行。问题仍然存在，运行得到的也正是声明中预见的失败。
#
# 遵循跳过声明不会损失测试覆盖，因为 ``honoured_skip_reason`` 只在阻塞条件仍然成立时才遵循该声明。一旦测试夹具补齐了文件，或镜像新增了相应模块，跳过声明就会自动失效，这里无须修改。遇到已失效的声明，``tests/test_skip_blockers.py`` 会让构建失败。
#
# 用法：
#     # Py312 笔记本（signatory、gensim、esig、tfcausalimpact、torch 的 CUDA 缺陷）
#     python -m pytest tests/test_docker_notebooks.py -v -k "03_sigcwgan or ..."
#
#     # Neo4j 笔记本
#     python -m pytest tests/test_docker_notebooks.py -v -k "08_8k_event_extraction or ..."
#
#     # 基准测试笔记本
#     python -m pytest tests/test_docker_notebooks.py -v -k "18_storage_benchmark_database or ..."
"""Test notebooks that require Docker environments (py312, neo4j, benchmark).

Same as test_chapter_notebooks.py, and it honours the same skip declarations.

It used to ignore them. The reason it gave was that a skip meant a missing module
(signatory, gensim, esig, tfcausalimpact, Neo4j) and the image supplies it, so
running anyway was how those notebooks got covered at all. That premise has
expired: a notebook whose dependency lives in an image now carries ``docker_env``
and ``requires_import`` with no ``skip``, and every remaining ``skip: true`` in
overrides.yaml declares a ``skip_blocker`` naming a fixture, registry or external
condition. An image does not grow the fixture a shortfall names, register a
candidate set, or attach a CUDA device, so ignoring the skip did not run those
notebooks under a cured condition - it ran them under a condition still true and
collected the failure the declaration predicted.

Honouring the skip is not a coverage loss, because ``honoured_skip_reason``
honours it only while its blocker still holds. A fixture that grows the file or an
image that gains the module retires the skip with no edit here, and
``tests/test_skip_blockers.py`` fails the build on a declaration that has expired.

Usage:
    # Py312 notebooks (signatory, gensim, esig, tfcausalimpact, torch CUDA bug)
    python -m pytest tests/test_docker_notebooks.py -v -k "03_sigcwgan or ..."

    # Neo4j notebooks
    python -m pytest tests/test_docker_notebooks.py -v -k "08_8k_event_extraction or ..."

    # Benchmark notebooks
    python -m pytest tests/test_docker_notebooks.py -v -k "18_storage_benchmark_database or ..."
"""

from pathlib import Path

import pytest

from tests.pm_helpers import (
    check_kernel_routing,
    collect_chapter_notebooks,
    current_test_tier,
    get_overrides,
    get_tier,
    gpu_skip_reason,
    run_notebook,
)
from tests.skip_blockers import honoured_skip_reason

REPO_ROOT = Path(__file__).parent.parent

# 收集所有章节（Ch01-Ch26）的教学笔记本以及数据层的笔记本
CHAPTER_RANGE = range(1, 27)
CHAPTER_NOTEBOOKS = collect_chapter_notebooks(REPO_ROOT, CHAPTER_RANGE)
for notebook in sorted(REPO_ROOT.glob("data/**/dataset_card.py")):
    CHAPTER_NOTEBOOKS.append(notebook)


@pytest.mark.parametrize(
    "notebook_path",
    CHAPTER_NOTEBOOKS,
    ids=lambda p: p.relative_to(REPO_ROOT).as_posix().replace("/", "::"),
)
def test_docker_notebook(notebook_path, populated_data_dir, seeded_output_dir):
    # 中文说明
    # 通过 Papermill 执行笔记本，忽略跳过标志。
    #
    # 与 test_chapter_notebook() 相同，但不遵循 overrides.yaml 中的 'skip' 键。这样，基于 Docker 的 CI 作业就能运行那些在 uv 原生环境中因缺少模块而被跳过的笔记本。
    #
    # 仍然遵循与 GPU 有关的跳过条件（Docker CI 运行器没有 GPU）。
    """Execute a notebook via Papermill, ignoring skip flags.

    Identical to test_chapter_notebook() but does NOT honor the 'skip' key
    in overrides.yaml. This allows Docker-based CI jobs to run notebooks
    that are skipped in the uv-native environment due to missing modules.

    GPU skips are still honored (Docker CI runners have no GPU).
    """
    rel_path = notebook_path.relative_to(REPO_ROOT).with_suffix("")
    overrides = get_overrides(str(rel_path))

    # 仍按测试层级分派运行。Docker 测试通常属于 per_commit 层级，但这里与 uv 原生运行器一样，由环境变量决定运行哪个层级。
    nb_tier = get_tier(overrides)
    run_tier = current_test_tier()
    if nb_tier != run_tier:
        pytest.skip(f"Tier {nb_tier} — current run tier is {run_tier}")

    # 只有在跳过理由所依据的阻塞条件仍然成立时，才遵循跳过声明。因此，条件一旦解除，笔记本就不会被漏掉，仍会像以前一样在这里运行。有关为何不再适合默认忽略跳过声明，请参见模块文档字符串。
    if reason := honoured_skip_reason(overrides):
        pytest.skip(f"Skipped: {reason}")

    # 仍需检查 GPU 要求（CI 运行器没有 GPU）
    reason = gpu_skip_reason(overrides)
    if reason:
        pytest.skip(reason)

    timeout = overrides.get("timeout", 300)
    parameters = overrides.get("parameters", {})

    # 某些 py312 笔记本需要使用与运行 pytest 时不同的虚拟环境。内核路由出错意味着镜像已过时或覆盖配置有拼写错误。如果此时跳过测试，作业即使从未运行该笔记本也能通过。
    routing = check_kernel_routing(overrides)
    if routing.problem:
        pytest.fail(f"{rel_path}: {routing.problem}")

    result = run_notebook(
        py_path=notebook_path,
        parameters=parameters,
        timeout=timeout,
        output_dir=seeded_output_dir,
        data_dir=populated_data_dir,
        kernel_python=routing.python,
        kernel_launcher=routing.launcher,
        research_preview=True,
    )

    if result["status"] == "error":
        pytest.fail(
            f"\n{'=' * 70}\n"
            f"Notebook failed: {rel_path}\n"
            f"{'=' * 70}\n"
            f"Error: {result['error']}\n"
            f"{'=' * 70}\n"
        )
