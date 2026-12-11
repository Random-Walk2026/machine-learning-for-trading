# 中文说明
# 检查因等待重建而跳过测试的声明，防止测试被永久跳过。
#
# 任何跳过机制都有悄然变成常态的风险：只因没人删除声明，整套测试中就有三分之一
# 一直被跳过。这些测试能让这个问题显现出来。
#
# 若注册表已经满足某条声明的条件，就应判定测试失败，而非仅发出警告。
# 这意味着输入已存在，笔记本本可运行，跳过声明却令它得不到测试。
"""Guard the awaiting-rebuild skips so they cannot become permanent.

The risk with any skip mechanism is that it quietly becomes the state of the world: a third of
the suite skipping because nobody removed the declarations. These tests make that visible.

A declaration whose condition the registry already satisfies is a failure, not a warning. It
means the input exists, the notebook could run, and the skip is now hiding it.
"""

from __future__ import annotations

import pytest
import yaml

from tests.awaiting_rebuild import unmet_reason
from tests.pm_helpers import OVERRIDES_PATH


def _declarations() -> dict[str, dict]:
    overrides = yaml.safe_load(OVERRIDES_PATH.read_text()) or {}
    return {
        key: value["awaiting_rebuild"]
        for key, value in overrides.items()
        if isinstance(value, dict) and value.get("awaiting_rebuild")
    }


def test_every_declaration_is_well_formed():
    # 中文说明
    # `needs.of` 是必填项，`needs` 必须指明可检查的对象。
    """`needs.of` is required and `needs` must name something checkable."""
    for key, declaration in _declarations().items():
        needs = declaration.get("needs")
        assert isinstance(needs, dict), f"{key}: awaiting_rebuild.needs must be a mapping"
        assert needs.get("of"), f"{key}: awaiting_rebuild.needs.of must name a case study"
        assert needs.keys() & {"family", "backtest_stage", "populations", "registry"}, (
            f"{key}: needs must name a family, a backtest_stage, populations, or registry"
        )
        assert declaration.get("issue"), (
            f"{key}: awaiting_rebuild.issue must name the issue tracking the missing input, "
            "so an untracked skip cannot be added"
        )


@pytest.mark.parametrize("key", sorted(_declarations()))
def test_declaration_has_not_outlived_its_reason(key):
    # 中文说明
    # 声明的输入仍然缺失。
    #
    # 一旦重建生成该输入，这项测试就会失败，提示应删除相应声明。此前被跳过的
    # 测试随后便会自动运行，无需作其他修改。
    """The declared input is still missing.

    When the rebuild produces it this fails, which is the signal to delete the declaration. The
    test the skip was covering then runs on its own, with no other edit.
    """
    reason = unmet_reason(_declarations()[key])
    assert reason is not None, (
        f"{key}: the input this skip waits for now exists in the registry. Delete the "
        f"awaiting_rebuild block from tests/overrides.yaml; the notebook's own test runs again."
    )


def test_skips_stay_a_minority():
    # 中文说明
    # 限制整套测试中可同时等待重建的测试数量。
    #
    # 这项上限检查不能替代上面对每条声明的检查，后者才负责提示清除失效声明。
    # 如果新增声明的速度超过重建使其失效的速度，这项检查就能发现问题，
    # 无需等到整套测试中有三分之一都在等待重建。
    """A ceiling on how much of the suite may be waiting at once.

    Not a substitute for the per-declaration check above, which is what actually retires them.
    This catches the failure mode where declarations accumulate faster than the rebuild retires
    them, before it reaches a third of the suite.
    """
    overrides = yaml.safe_load(OVERRIDES_PATH.read_text()) or {}
    waiting = len(_declarations())
    assert waiting <= 40, (
        f"{waiting} notebooks are awaiting the rebuild out of {len(overrides)} declared. "
        "The rebuild is meant to retire these, not accumulate them."
    )
