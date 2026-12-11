# 中文说明
# 如果某个阶段所需的输入只能来自同一个工作区，就要声明这一依赖。缺少输入时跳过这个阶段。
#
# `tests/test_case_studies.py` 称，每份笔记本都“可以使用预先生成的中间产物独立运行”。这一说法不适用于预览层级的下游阶段。它们按执行层级筛选输入，而 `backtest_runs` 本身没有独立的层级：回测继承其预测集背后的训练运行的层级。另外，预先填入的每条记录都是 `canonical`。因此，刚初始化的注册库里没有预览层级的记录；这些阶段只能解析到先前笔记本在同一工作区登记的结果。
#
# 最容易想到的办法是也给预览根目录预填数据。这个办法试过，又被撤回了。`tests/conftest.py` 解释了原因。预填记录会与预览运行实际拟合的预测落入同一 `(split, family, label)` 覆盖组，但前者只有 60 个日期，后者有 447-483 个日期，前者无法胜出。结果是 `full_coverage_prediction_sql` 两者都不接纳，`14_backtest` 因而拒绝对任何结果排名。
#
# 所以这里选择显式声明依赖。按顺序完整运行可以满足依赖，不受影响。若只运行某一部分，或用 xdist 将任务分给具有独立工作区的不同进程，则明确指出缺少哪个先决条件并跳过。这样就不至于执行了好几格之后才报错，让人误以为整条流水线出了故障。
"""A stage whose inputs exist only in this workspace declares that, and skips rather than fails.

`tests/test_case_studies.py` says each notebook "runs independently against pre-generated
intermediates". For the preview downstream stages that is not true. They select their inputs
by execution tier, `backtest_runs` has no tier of its own - a backtest inherits the tier of
the training run behind its prediction set - and every seeded row is `canonical`. So a
freshly seeded registry holds no preview rows and those stages resolve only what an earlier
notebook registered in the same workspace.

Seeding the preview root is the obvious fix and it was tried and reverted: `tests/conftest.py`
records that the seeded rows land in the same `(split, family, label)` coverage group as the
predictions a preview run actually fits, cannot win it - 60 dates against 447-483 - and so
`full_coverage_prediction_sql` admits neither and `14_backtest` refuses to rank anything.

So the dependency is declared instead. A full in-order run satisfies it and is unaffected;
a focused run, or one distributed across xdist workers with separate workspaces, skips with
the prerequisite named rather than failing several cells in on a refusal that reads like a
broken pipeline.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.pm_helpers import get_overrides  # noqa: E402
from tests.test_case_studies import _required_stages  # noqa: E402


def test_no_declaration_means_no_prerequisite() -> None:
    assert _required_stages({}) == []
    assert _required_stages({"requires_stage": None}) == []


def test_one_name_or_a_list_both_work() -> None:
    # 中文说明
    # 一个阶段即使读取两个上游层级的数据，也无需另设第二个键。
    """A stage reading two upstream tiers should not need a second key."""
    assert _required_stages({"requires_stage": "13_backtest"}) == ["13_backtest"]
    assert _required_stages({"requires_stage": ["06_linear", "13_backtest"]}) == [
        "06_linear",
        "13_backtest",
    ]


def test_the_declared_preview_chain_is_ordered() -> None:
    # 中文说明
    # 每项声明所指向的阶段，其排序必须早于当前阶段。
    #
    # 排在后面的先决条件永远无法满足。参数化测试按编号顺序执行，此时阶段跟踪器还没有那条完成记录。即使整套运行，这份笔记本也会次次被跳过，导致该阶段从未真正接受检验，却无人察觉。
    """Each declaration names a stage that sorts before it.

    A prerequisite that sorts later can never be satisfied: the parametrization runs in
    numeric order, so the stage tracker would not hold it yet and the notebook would skip on
    every run including the full one - a stage silently never exercised.
    """
    declared = {
        "case_studies/crypto_perps_funding/13_backtest": "06_linear",
        "case_studies/crypto_perps_funding/14_portfolio_management": "13_backtest",
    }
    for key, expected in declared.items():
        overrides = get_overrides(key)
        required = _required_stages(overrides)
        assert required == [expected], f"{key} declares {required}, expected [{expected}]"
        stage = key.rsplit("/", 1)[1]
        for prerequisite in required:
            assert prerequisite < stage, (
                f"{key} requires {prerequisite}, which sorts after it, so the tracker can "
                "never hold it and the stage would skip on every run"
            )


def test_a_stage_that_reads_the_registry_under_preview_declares_its_producer() -> None:
    # 中文说明
    # 从整套笔记本检查这项约束，以免新加入的预览阶段漏报先决条件。
    #
    # `tests/test_case_studies.py` 称，各笔记本“可以使用预先生成的中间产物独立运行”，但这里的阶段并非如此。它们按执行层级解析输入，而 `tests/conftest.py` 记载了预览根目录刻意不预填数据，因为预填会导致真实预测所在的覆盖组无法得到可用记录。因此，这些阶段只能读取较早的笔记本在同一工作区登记的内容，必须声明依赖。
    #
    # 从源码识别哪些笔记本具有这一特征，避免另外维护一张会过时的表。问题记录起初只提到一份这样的笔记本，但 2026-09-09 的复现找到了十九份，其中十六份单独运行会失败。
    #
    # 具有这一特征却没有声明，在这里即判为失败。反向条件不作检查，因为它本身不是缺陷。例如，`fx_pairs/13_backtest` 虽然按层级筛选，却能单独运行，因此不声明依赖是正确的。给它额外加一项依赖，反而会跳过一个本来运行得起来的阶段。
    """The fleet-wide statement, so a new preview stage cannot omit its prerequisite.

    `tests/test_case_studies.py` says each notebook "runs independently against pre-generated
    intermediates", and for these stages that is not true: they resolve their inputs by
    execution tier, and `tests/conftest.py` records that the preview root is deliberately left
    unseeded because seeding it starves the coverage group the real predictions land in. So
    they read only what an earlier notebook registered in the same workspace, and the
    dependency has to be declared.

    Which notebooks have that shape is read off the source rather than kept as a list, because
    a list is what went stale: this issue recorded one such notebook and a reproduction on
    2026-09-09 found nineteen, of which sixteen failed standalone.

    A shape without a declaration is a failure here. The reverse is not checked, because it is
    not a defect: `fx_pairs/13_backtest` carries the tier filter and passes standalone, so it
    correctly declares nothing, and declaring one for it would skip a stage that runs.
    """
    import re
    from pathlib import Path

    import yaml

    from utils.paths import REPO_ROOT

    entries = yaml.safe_load((Path(REPO_ROOT) / "tests/overrides.yaml").read_text())
    # 2026-09-09 复现了以下拒绝情形，单独运行失败的每份笔记本各对应一项。凡是通过其中一个解析入口取得预览层级记录的笔记本，都具有此处要识别的特征。
    resolvers = re.compile(
        r"preview_prediction_candidates\s*\(|preview_baseline_candidates\s*\(|"
        r'execution_tier"\]\s*==\s*"preview"|execution_tier"\)\s*==\s*"preview"|'
        r"\.backtests\.table\(\s*include_preview"
    )
    # 已于 2026-09-09 验证可独立运行：空工作区也能通过，因此不需要先决条件。
    runs_standalone = {"case_studies/fx_pairs/13_backtest"}

    undeclared = []
    for path in sorted((Path(REPO_ROOT) / "case_studies").glob("*/[0-9]*.py")):
        if path.name.startswith("_"):
            continue
        if not resolvers.search(path.read_text()):
            continue
        key = f"case_studies/{path.parent.name}/{path.stem}"
        if key in runs_standalone:
            continue
        entry = entries.get(key)
        if not isinstance(entry, dict) or not entry.get("requires_stage"):
            undeclared.append(key)
    assert not undeclared, (
        "these resolve inputs from the same workspace and declare no requires_stage, so a "
        f"focused or xdist-distributed run fails rather than skips: {undeclared}"
    )
