# 中文说明
# 规格声明的设备必须是拟合所必需的设备，缺少它时必须拒绝运行。
#
# 解析模型请求时，会验证 ``device`` 的值是否为 ``cpu`` 或 ``cuda``，但刻意
# 不检查设备是否可用，因此只有 CPU 的机器也能解析声明使用 ``cuda`` 的可移植规格。
# ``tests/test_latent_factors_no_leak.py`` 验证了这一部分。设备也是训练标识的组成部分：
# 它会写入 ``params["runtime"]["device"]``，设备改变时训练哈希值也随之改变。
# 因此，执行时必须遵守规格：若规格声明使用 ``cuda``，拟合就必须在没有 CUDA
# 的机器上拒绝运行，不能悄悄用 CPU 算出结果，却把结果记在代表 CUDA 训练的
# 哈希值下。
#
# 这项要求由三处检查强制落实，每个模型家族一处，此前三处都没有测试。原有测试
# 覆盖了预期的解析行为，却没有覆盖执行时的强制检查。这样一来，即使删掉检查
# 或把条件写反，也不会有任何测试失败。
"""The device a spec declares must be the device the fit refuses to run without.

Resolving a model request validates that ``device`` is one of ``cpu`` or ``cuda`` and
deliberately does NOT check availability, so a CPU machine can resolve a portable spec that
declares ``cuda``. ``tests/test_latent_factors_no_leak.py`` pins that half. Device is
identity-bearing - it reaches ``params["runtime"]["device"]`` and moves the training hash -
so the spec has to mean something at execution: a fit under a spec saying ``cuda`` must
refuse on a machine with no CUDA rather than quietly produce CPU numbers under a hash that
claims otherwise.

Three guards enforce that, one per family, and none of them had a test. The intended-behavior
half was covered and the enforcement half was not, which is the shape that lets a guard be
deleted or inverted without anything going red.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")


@pytest.fixture
def no_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    # 中文说明
    # 无论本机实际配有什么硬件，都报告 CUDA 不可用。
    #
    # 这里直接替换 ``torch.cuda.is_available``，而不通过 ``CUDA_VISIBLE_DEVICES`` 控制，
    # 因为开发机配有一块 RTX 3090，而 CI 运行器没有 GPU。测试必须在两种环境中
    # 验证同一项行为。
    """Report no CUDA regardless of what this machine actually has.

    Patched at ``torch.cuda.is_available`` rather than through ``CUDA_VISIBLE_DEVICES``
    because the developer box has an RTX 3090 and the CI runners have none, so the test must
    assert the same thing on both.
    """
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def test_sequence_runtime_refuses_a_cuda_spec_without_cuda(no_cuda: None) -> None:
    from case_studies.utils.deep_learning import _sequence_runtime_spec

    with pytest.raises(RuntimeError, match="CUDA is unavailable"):
        _sequence_runtime_spec("cuda", seed=42, num_threads=1)

    # 检查前会将 "gpu" 规范化为 "cuda"，因此使用别名也无法绕过检查。
    with pytest.raises(RuntimeError, match="CUDA is unavailable"):
        _sequence_runtime_spec("gpu", seed=42, num_threads=1)

    # 声明使用 cpu 的规格不受影响：这项检查只针对本机无法满足的设备声明。
    assert _sequence_runtime_spec("cpu", seed=42, num_threads=1)["device"] == "cpu"


def test_the_latent_and_deep_learning_guards_are_present_and_ordered(no_cuda: None) -> None:
    # 中文说明
    # 另外两处检查位于调用链深处，没有已完成拟合的研究就无法触及。
    #
    # 因此，这里验证的是无需拟合就能确认的行为：两处检查都仍然存在，并且都在
    # 使用设备之前执行。要通过实际调用触发它们，必须让
    # ``reconstruct_locked_request`` 执行到运行时代码块，这需要一个可写的研究、
    # 一次规范的激活操作，以及已加载的案例研究上下文。这套测试环境值得搭建，
    # 但应在能够执行拟合的会话中搭建。
    """The other two guards sit too deep in their call paths to reach without a fitted study.

    So this pins what can be pinned without one: that each still exists, and that it runs
    before the device is used rather than after. Reaching them properly needs
    ``reconstruct_locked_request`` driven to its runtime block, which needs a writable study,
    a canonical activation and a loaded case-study context - worth building, and not from a
    session that cannot run a fit.
    """
    import inspect

    from case_studies.utils import deep_learning
    from case_studies.utils.latent_factors import adapter

    latent = inspect.getsource(adapter.reconstruct_locked_request)
    guard = 'if device == "cuda" and not torch.cuda.is_available():'
    assert guard in latent, (
        "the locked latent-factor runtime no longer refuses an unavailable CUDA; if the check "
        "moved, move this assertion to wherever it now lives"
    )
    assert latent.index(guard) < latent.index("case.device = device"), (
        "the latent guard now runs after the device is assigned, so a spec declaring cuda "
        "would be applied before being checked"
    )

    source = inspect.getsource(deep_learning)
    assert 'if device.startswith("cuda") and not torch.cuda.is_available():' in source, (
        "the deep-learning fit no longer refuses an unavailable CUDA"
    )
