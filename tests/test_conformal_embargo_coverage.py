# 中文说明
# 共形预测案例研究可使用的每个标签都需要一个经过审核的隔离期。
#
# `holdout_conformal_embargo_steps` 遇到未知的 `case_study/label` 会直接拒绝，不会猜测隔离期，而调用它的笔记本接受 `LABEL` 作为参数。因此，如果案例研究声明了 `conformal_weighted` 配置器，又声明了一个没有对应条目的标签变体，首次运行该变体时就会抛出 `KeyError`。错误不会在导入时或 CI 中出现，而会在生产运行中途出现。
#
# 这里检查的是案例与标签的配对是否有对应条目。条目的值已经过审核，因此测试只断言条目存在，不断言它应取什么值。
"""Every label a conformal case study can be run on needs a reviewed embargo.

`holdout_conformal_embargo_steps` refuses an unknown `case_study/label` rather
than guessing, and the notebooks that reach it take `LABEL` as a parameter. So a
case study that declares a `conformal_weighted` allocator and a label variant
with no entry raises `KeyError` the first time anyone runs that variant - not at
import, not in CI, but partway through a production run.

The pairing is what this checks: entries are reviewed values, so the test asserts
one exists, never what it should be.
"""

from __future__ import annotations

import pytest
import yaml

from case_studies.utils.conformal import HOLDOUT_CONFORMAL_EMBARGO_STEPS
from utils.paths import REPO_ROOT

SETUPS = sorted((REPO_ROOT / "case_studies").glob("*/config/setup.yaml"))


def _allocator_methods(node):
    # 中文说明
    # 收集所有声明的配置器方法，无论它们在何处声明。
    #
    # 目前这个键位于 `backtest.sweep.allocators`。遍历配置查找该键，而不写死路径，可以避免某个案例研究把它嵌套在别处时，解析结果悄然变成没有配置器。否则，本应失败的检查就会被跳过。
    """Collect allocator methods wherever they are declared.

    The key sits at `backtest.sweep.allocators` today. Walking for it rather
    than naming the path keeps a case study that nests it elsewhere from
    silently reporting no allocators, which would skip its check instead of
    failing it.
    """
    found = set()
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "allocators" and isinstance(value, list):
                found |= {a.get("method") for a in value if isinstance(a, dict)}
            found |= _allocator_methods(value)
    elif isinstance(node, list):
        for value in node:
            found |= _allocator_methods(value)
    return found


def _declared(setup_path):
    setup = yaml.safe_load(setup_path.read_text())
    labels = setup.get("labels") or {}
    declared = [labels.get("primary"), *(labels.get("variants") or [])]
    return [label for label in declared if label], _allocator_methods(setup)


def test_case_studies_are_discovered():
    # 中文说明
    # 如果 glob 模式没有匹配到任何文件，下面所有参数化用例就都没有实际检查对象。
    """A glob that collects nothing makes every parametrized case below vacuous."""
    assert SETUPS, "no case-study setup.yaml files discovered"


def test_the_conformal_allocator_is_actually_detected():
    # 中文说明
    # 所有用例都跳过与所有用例都通过，从整体结果上看没有区别。
    #
    # 这个模块的第一个版本读取了不存在的路径 `backtest.rebalance.allocators`，导致九个案例研究全部跳过，测试套件却显示通过。这里的断言确保解析过程仍能找到触发检查所依据的声明。
    """Every case skipping is indistinguishable from every case passing.

    The first version of this module read `backtest.rebalance.allocators`, a path
    that does not exist, so all nine case studies skipped and the suite reported
    green. This asserts the parse still finds the declaration it is keyed on.
    """
    conformal = [p.parts[-3] for p in SETUPS if "conformal_weighted" in _declared(p)[1]]
    assert conformal, "no case study parsed as declaring a conformal_weighted allocator"


@pytest.mark.parametrize("setup_path", SETUPS, ids=lambda p: p.parts[-3])
def test_every_conformal_label_has_a_reviewed_embargo(setup_path):
    case_study = setup_path.parts[-3]
    labels, methods = _declared(setup_path)
    if "conformal_weighted" not in methods:
        pytest.skip(f"{case_study} declares no conformal allocator")
    missing = [
        label for label in labels if f"{case_study}/{label}" not in HOLDOUT_CONFORMAL_EMBARGO_STEPS
    ]
    assert not missing, (
        f"{case_study} declares a conformal_weighted allocator and the label(s) {missing}, "
        f"which have no HOLDOUT_CONFORMAL_EMBARGO_STEPS entry; add a reviewed data-step value"
    )
