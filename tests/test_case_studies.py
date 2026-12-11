# 中文说明
# 通过 Papermill 注入参数，测试案例研究流水线中的笔记本。
#
# 每个案例研究笔记本独立运行，使用预先生成并存储在测试数据仓库中的中间产物
# （标签、特征、预测结果和注册表）。
# 某个笔记本失败不会导致后续笔记本被连带跳过。
#
# 流水线阶段由系统自动发现：案例研究目录中所有匹配 [0-9][0-9]_*.py 的文件
# 都被视为流水线的一个阶段。
#
# 用法：
#     # 所有案例研究
#     pytest tests/test_case_studies.py -v
#
#     # 指定案例研究
#     pytest tests/test_case_studies.py -v -k "etfs"
#
#     # 指定阶段
#     pytest tests/test_case_studies.py -v -k "03_features"
"""Test case study pipeline notebooks via Papermill parameter injection.

Each case study notebook runs independently against pre-generated intermediates
(labels, features, predictions, registries) stored in the test-data repo.
A failure in one notebook does NOT cascade to skip later notebooks.

Stages are auto-discovered: any [0-9][0-9]_*.py file in a case study
directory is treated as a pipeline stage.

Usage:
    # All case studies
    pytest tests/test_case_studies.py -v

    # Specific case study
    pytest tests/test_case_studies.py -v -k "etfs"

    # Specific stage
    pytest tests/test_case_studies.py -v -k "03_features"
"""

from pathlib import Path

import pytest

from tests.awaiting_rebuild import unmet_reason
from tests.pm_helpers import (
    STAGE_RE,
    current_test_tier,
    get_overrides,
    get_tier,
    gpu_skip_reason,
    invocations_for,
    missing_required_env,
    run_notebook,
    stage_sort_key,
)
from tests.skip_blockers import honoured_skip_reason

REPO_ROOT = Path(__file__).parent.parent

# 在本次 pytest 会话中已完成的阶段，以 `(case_study, stage)` 表示。这个集合定义在模块级，
# 因为它记录的是会话内共享的工作区状态。每个 xdist 工作进程有自己的工作区，
# 因此会跳过依赖于本进程未运行阶段的测试，不会读取其他工作进程的注册表。
_STAGES_RUN_HERE: set[tuple[str, str]] = set()


def _required_stages(overrides: dict) -> list[str]:
    # 中文说明
    # 从 `requires_stage` 获取本笔记本要求在同一工作区内先行运行的阶段。
    #
    # 该键既接受单个名称，也接受名称列表，因此读取两个上游层级数据的笔记本
    # 无需再用第二个键。
    """Stages this notebook needs to have run in the same workspace, from `requires_stage`.

    Accepts one name or a list, so a notebook that reads two upstream tiers does not need a
    second key.
    """
    declared = overrides.get("requires_stage")
    if not declared:
        return []
    return [declared] if isinstance(declared, str) else list(declared)


# 所有案例研究
CASE_STUDIES = [
    "etfs",
    "crypto_perps_funding",
    "nasdaq100_microstructure",
    "sp500_equity_option_analytics",
    "us_firm_characteristics",
    "fx_pairs",
    "cme_futures",
    "sp500_options",
    "us_equities_panel",
]


def _collect_case_study_tests():
    # 中文说明
    # 将案例研究流水线的各次运行收集为 (case_study, stage, path, invocation) 元组。
    #
    # 自动查找每个案例研究目录中匹配 ^\d{2}[a-z]?_ 的文件，
    # 并按数字顺序排序。跳过辅助文件（以 _ 开头）。
    #
    # 默认每个笔记本运行一次。如果 `tests/overrides.yaml` 在
    # `invocations` 下声明了多次调用，每次调用就各自构成一项测试，有独立的超时限制，
    # 单独判定通过或失败，且测试 ID 中包含调用 ID，因此可以看出具体是哪次运行失败。
    # 有三个案例研究将标签作为参数，并声明了多个标签。如果一条测试链只覆盖五个标签中的一个，
    # 它就无法对其余四个标签作出任何断言。
    #
    # 在这里展开各次调用，是因为如果在一项测试内部循环执行，
    # 整个笔记本就只能共用一个超时限制和一个测试结果。无论哪次运行失败，
    # 五个标签的运行结果都只会报告为一行。
    #
    # 仍以阶段为第一排序键：阶段 14 的所有调用都执行完毕后，才会执行阶段 15 的任何调用。
    # 每个标签的测试链都需要这个顺序，因为 `15_portfolio_management`
    # 选取的是 `14_backtest` 为同一标签登记的结果。按阶段排序
    # 可以同时满足所有标签的要求，无需逐条测试链安排顺序。
    """Collect case study pipeline runs as (case_study, stage, path, invocation) tuples.

    Auto-discovers files matching ^\\d{2}[a-z]?_ in each case study directory,
    sorted numerically. Skips helper files (starting with _).

    One notebook is one run unless `tests/overrides.yaml` declares several under
    `invocations`, in which case each becomes its own test - its own timeout, its own
    pass or fail, and its id in the test id, so a failure names the run. Three case
    studies take their label as a parameter and declare more than one, and a chain that
    exercises one label of five asserts nothing about the other four.

    The expansion happens here rather than inside the test because a loop inside one
    test would give the whole notebook one timeout and one verdict, and would report
    five label runs as a single line whichever of them failed.

    Ordering stays stage-major: every invocation of stage 14 runs before any invocation
    of stage 15. That is what a per-label chain needs - `15_portfolio_management`
    selects what `14_backtest` registered for its own label - and the stage-major order
    satisfies it for every label at once rather than per chain.
    """
    tests = []
    for cs in CASE_STUDIES:
        cs_dir = REPO_ROOT / "case_studies" / cs
        if not cs_dir.exists():
            continue

        for notebook in sorted(cs_dir.glob("[0-9][0-9]*.py"), key=stage_sort_key):
            if notebook.name.startswith("_"):
                continue
            if not STAGE_RE.match(notebook.name):
                continue
            stage = notebook.stem  # 例如 "06_linear" 或 "11a_pca"
            key = str(notebook.relative_to(REPO_ROOT).with_suffix(""))
            for invocation in invocations_for(get_overrides(key), key=key):
                tests.append((cs, stage, notebook, invocation))

    return tests


CASE_STUDY_TESTS = _collect_case_study_tests()

# 这里显式构造测试 ID，因为 pytest 会将 Path 显示为 `notebook_path146`，
# 将 NamedTuple 显示为 `invocation7`。这些编号表示收集顺序中的位置，
# 添加笔记本后就会变化。cs-* 作业使用 `-k <case study>` 匹配这个字符串，
# 以选中作业矩阵中的对应单元。
CASE_STUDY_IDS = [
    f"{cs}-{stage}" + (f"-{run.id}" if run.id else "") for cs, stage, _, run in CASE_STUDY_TESTS
]

# 显示文字：找到 `{len(CASE_STUDY_TESTS)}` 次待测试的案例研究流水线运行
print(f"Found {len(CASE_STUDY_TESTS)} case study pipeline runs to test")


@pytest.mark.parametrize(
    "case_study,stage,notebook_path,invocation",
    CASE_STUDY_TESTS,
    ids=CASE_STUDY_IDS,
)
def test_case_study_pipeline(
    case_study, stage, notebook_path, invocation, populated_data_dir, seeded_output_dir
):
    # 中文说明
    # 通过 Papermill 执行案例研究流水线的一个阶段。
    #
    # 各笔记本独立运行，所用的中间产物（标签、特征、
    # 预测结果和注册表）均在测试数据仓库中预先生成。
    #
    # 有一个明确声明的例外。预览层级的下游阶段按执行层级选取输入，
    # 而预填的注册表中没有预览记录。`tests/conftest.py` 记载了有意将预览根目录
    # 留空的原因：实测发现，预填该目录会使 `14_backtest` 拒绝对任何记录排名。
    # 因此，这些阶段只读取先前的笔记本在同一工作区内登记的内容。
    # 如果笔记本声明了 `requires_stage`，而所需阶段尚未在此运行，
    # 则跳过该笔记本，不将其判为失败。
    """Execute a case study pipeline stage via Papermill.

    Each notebook runs independently — intermediates (labels, features,
    predictions, registries) are pre-generated in the test-data repo.

    With one declared exception. A preview downstream stage selects its inputs by execution
    tier, and the seeded registry holds no preview rows: `tests/conftest.py` records why the
    preview root is deliberately left empty, having measured that seeding it makes
    `14_backtest` refuse to rank anything. So those stages read only what an earlier
    notebook registered in the same workspace, and a notebook that declares
    `requires_stage` is skipped rather than failed when that stage has not run here.
    """
    # 检查是否应跳过整个案例研究（例如 "case_studies/nasdaq100_microstructure"）
    cs_key = f"case_studies/{case_study}"
    cs_overrides = get_overrides(cs_key)
    if cs_reason := honoured_skip_reason(cs_overrides):
        pytest.skip(f"Skipped: {cs_reason}")

    rel_path = notebook_path.relative_to(REPO_ROOT).with_suffix("")
    overrides = get_overrides(str(rel_path))

    # 按层级分派：若笔记本的层级与当前运行层级不匹配，则跳过。
    nb_tier = get_tier(overrides)
    run_tier = current_test_tier()
    if nb_tier != run_tier:
        pytest.skip(f"Tier {nb_tier} — current run tier is {run_tier}")

    # 如果覆盖配置要求跳过，则跳过。只有当跳过理由所依据的条件仍然成立时，
    # 这项配置才生效，详见 tests/skip_blockers.py。因此，一旦测试夹具的注册表中
    # 出现可选的候选记录，就不再跳过该测试。
    if reason := honoured_skip_reason(overrides):
        pytest.skip(f"Skipped: {reason}")

    # 重建过程尚未生成的输入。与 `skip` 不同，每次运行时都会对照注册表检查该条件。
    # 输入一旦存在，跳过条件就立即失效，因此不会在理由消失后继续跳过测试。
    # 如果声明在其理由消失后仍然保留，tests/test_awaiting_rebuild.py 会使构建失败。
    if declaration := overrides.get("awaiting_rebuild"):
        if reason := unmet_reason(declaration):
            pytest.skip(f"{reason} (#{declaration['issue']})")

    # 该阶段的输入仅存在于当前工作区。参见文档字符串：实测表明，预填
    # 预览根目录带来的问题大于补齐输入的好处，因此这里显式声明这项依赖，
    # 而不消除它。按顺序完整运行时，依赖自然得到满足，运行不受影响。
    # 如果只运行部分测试，或将测试分派给工作区彼此独立的工作进程，则会在此跳过，
    # 并指出缺少哪个前置阶段，以免执行了几个单元格后才因输入被拒绝而失败，
    # 让人误以为流水线出了故障。
    for prerequisite in _required_stages(overrides):
        if (case_study, prerequisite) not in _STAGES_RUN_HERE:
            pytest.skip(
                f"Requires {case_study}::{prerequisite} in the same workspace, which has "
                f"not run in this session. It registers the preview-tier rows this stage "
                f"selects, and the seeded registry holds none by design."
            )

    # 笔记本运行所必需的凭据。
    if absent := missing_required_env(overrides):
        pytest.skip(f"Requires {', '.join(absent)} (unset in this environment)")

    # 检查能否导入所需的包（例如 gensim、signatory、duckdb）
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

    result = run_notebook(
        py_path=notebook_path,
        parameters=invocation.parameters,
        timeout=timeout,
        output_dir=seeded_output_dir,
        data_dir=populated_data_dir,
        research_preview=overrides.get("research_preview", True),
    )

    if result["status"] != "error":
        # 以阶段为键，而不以单次调用为键，`requires_stage` 也按阶段读取。
        # 这样做足以满足要求，并非近似处理：测试以阶段为第一排序键收集，
        # 因此在使用数据的阶段开始任何一次调用前，生成数据的阶段已完成全部调用，
        # 而 `test_a_required_stage_offers_every_invocation_its_dependant_declares` 确保
        # 这两个阶段展开后的调用具有相同的一组 ID。如果前置条件必须指定某一次运行，
        # 就需要更细的记录，但目前没有这样的声明。
        _STAGES_RUN_HERE.add((case_study, stage))

    if result["status"] == "error":
        named = stage if invocation.id is None else f"{stage}[{invocation.id}]"
        pytest.fail(
            f"\n{'=' * 70}\n"
            f"Pipeline failed: {case_study}::{named}\n"
            f"{'=' * 70}\n"
            f"Error: {result['error']}\n"
            f"{'=' * 70}\n"
        )


# 自定义测试 ID
def pytest_collection_modifyitems(items):
    # 中文说明
    # 为案例研究测试设置易读的测试 ID。
    """Set readable test IDs for case study tests."""
    for item in items:
        if "test_case_study_pipeline" in item.name and hasattr(item, "callspec"):
            cs = item.callspec.params.get("case_study", "")
            stage = item.callspec.params.get("stage", "")
            item._nodeid = f"{item.parent.nodeid}::{cs}::{stage}"
