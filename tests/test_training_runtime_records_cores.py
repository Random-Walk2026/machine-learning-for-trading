# 中文说明
# 每条已登记的训练记录都必须说明该次运行使用了多少机器资源。
#
# 如果没有任何记录包含 `cores_used`，`pre_run_gate.py` 中“运行报告了所用机器资源量”这一检查就会失败。只有在传入 `elapsed_s` 的同时传入 `cpu_s`，才会得到 `cores_used`（`utils/runtime.py:122-124`）。仅凭实际经过的时间无法推算所用核心数：用一个核运行一小时和用二十个核运行一小时，耗时完全相同。
#
# 有三个适配器记录了 `elapsed_s`，却没有记录 `cpu_s`，因此 tabular_dl、deep_learning 和 latent_factors 的记录始终无法通过这项检查，而 linear 和 gbm 的记录总能通过。
#
# 本模块检验这项约定本身，导入的最重依赖是只使用标准库的 `utils.runtime`，因此它可以在未安装 torch 的 `test-unit` 作业中运行。TabM 辅助函数自身的测试需要 `tabular_dl`，因而也需要 torch，所以放在 `test_tabular_dl_runtime.py` 中，与该适配器的其他测试放在一起。
"""A registered training row has to say how much of the machine it used.

`pre_run_gate.py` fails "the run reports how much of the machine it used" when no
row carries `cores_used`, and `cores_used` appears only when `cpu_s` is passed
alongside `elapsed_s` (`utils/runtime.py:122-124`). Wall time alone cannot
recover it: an hour on one core and an hour on twenty are indistinguishable.

Three adapters recorded `elapsed_s` without `cpu_s`, so tabular_dl, deep_learning
and latent_factors rows could never clear that check while linear and gbm always
did.

This module holds the contract itself and imports nothing heavier than
`utils.runtime`, which is stdlib-only, so it runs in the torch-free `test-unit`
job. The TabM helper's own test needs `tabular_dl`, and therefore torch, so it
lives in `test_tabular_dl_runtime.py` beside the rest of that adapter's tests.
"""

from __future__ import annotations

import pytest

from case_studies.utils.runtime import resource_measurement


def test_cores_used_needs_cpu_seconds():
    # 中文说明
    # 将检查所需的输入明确写成约定，而不假定它自然成立。
    """The gate's input, stated as a contract rather than assumed."""
    assert "cores_used" not in resource_measurement(elapsed_s=10.0)
    measured = resource_measurement(elapsed_s=10.0, cpu_s=40.0)
    assert measured["cores_used"] == pytest.approx(4.0)


def test_a_zero_length_run_reports_no_cores_rather_than_dividing():
    measured = resource_measurement(elapsed_s=0.0, cpu_s=5.0)
    assert measured["cores_used"] == 0.0
