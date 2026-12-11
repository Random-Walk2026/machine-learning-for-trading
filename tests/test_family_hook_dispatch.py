# 中文说明
# 包若未导出某个模型族的钩子，它就起不到钩子的作用，而 `getattr` 的查找也只会静默地表明这一点。
#
# `case_studies.research.models._family_module` 返回的是该模型族的包，因此，在子模块中定义却未从 `__init__.py` 导出的函数，查找结果为 `None`。随后，各调用方都在没有提示导出问题的情况下退回到各自的缺省行为：`_holdout_training_floor` 不返回训练下限，`_rekey_holdout_spec` 则抛出 `NotImplementedError`。这两种表现看起来都像是“这个模型族没有实现该功能”，实际却是导出缺陷。此前就有一次，遗漏 `holdout_training_floor` 导出的代码正是这样发布出去的。
#
# 只有按照生产环境的方式查找钩子，才能区分这两种情况，因此这里会导入实际的包，而不只是针对 `__all__` 编写断言。这也意味着测试需要建模环境：`case_studies.utils.latent_factors` 有意在模块作用域导入 torch，因此本文件在 `test-unit-image` 中运行，并与 `test-unit` 隔离。
"""A model-family hook the package does not export is not a hook, and `getattr` says so silently.

`case_studies.research.models._family_module` returns the family's PACKAGE, so a function
defined in a submodule and left out of `__init__.py` resolves to `None`. Every caller then
degrades quietly: `_holdout_training_floor` returns no floor, `_rekey_holdout_spec` raises
`NotImplementedError`. Both read as "this family does not implement it" rather than as the
export bug they are, and that is exactly how the missing `holdout_training_floor` export
shipped once already.

Resolving the way production resolves is the only check that can tell those two apart, which
is why this imports the real packages instead of asserting against `__all__`. It therefore
needs the modelling environment: `case_studies.utils.latent_factors` imports torch at module
scope on purpose, so this file runs in `test-unit-image` and is quarantined out of `test-unit`.
"""

from __future__ import annotations

import pytest

# 列出 `_family_module` 可查询的所有模型族，以及分派逻辑会调用的各族钩子。
FAMILY_HOOKS = {
    "latent_factors": ("rekey_holdout_spec", "holdout_training_floor"),
    "linear": ("rekey_holdout_spec",),
    "deep_learning": ("rekey_holdout_spec",),
    "tabular_dl": ("rekey_holdout_spec",),
}


@pytest.mark.parametrize("family", sorted(FAMILY_HOOKS))
def test_every_family_hook_is_reachable_through_the_dispatch_that_calls_it(family: str) -> None:
    from case_studies.research.models import _family_module

    module = _family_module(family)
    for hook in FAMILY_HOOKS[family]:
        assert callable(getattr(module, hook, None)), (
            f"{family}.{hook} is defined in a submodule but not exported from the package "
            f"`_family_module` returns, so the dispatch cannot see it"
        )
