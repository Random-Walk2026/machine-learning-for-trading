# 中文说明
# SAE 之所以能按小批量拟合，是因为运行器指定了批量大小，而不是因为库指定了它。
#
# ``SAEConfig.batch_size`` 默认为 ``None``，训练循环会将其解释为用一个批次
# 容纳整个训练窗口。对于日频股票面板，这意味着一次梯度更新就要处理约二十五万行，
# 足以耗尽一张 24 GB 显卡的显存，因此 SAE 根本无法以生产环境的宽度运行。
# 这从来不是出于对梯度估计的考虑：``run_cae_fold`` 一直都传入
# ``batch_size``，而与它对应的 ``run_sae_fold`` 是两者中唯一
# 没有传入批量大小的运行器。
#
# 这些测试检查实际传到模型的值，而不只检查调用时有没有写关键字参数，
# 因为从调用处看，参数被接收后又被丢弃，与正常传递并无区别。
"""The SAE fits in minibatches because a runner declares the size, not because a library does.

``SAEConfig.batch_size`` defaults to ``None``, and the training loop reads that as a single
batch holding the entire training window. On a daily equity panel that is roughly a quarter of
a million rows in one gradient step, which exhausts a 24 GB card - so the SAE could not be run
at production width at all. It was never a decision about gradient estimation: ``run_cae_fold``
has always carried ``batch_size``, and ``run_sae_fold``, its sibling, was the one member of the
pair that passed nothing.

These pin the value reaching the model rather than the presence of a keyword, because a
parameter that is accepted and dropped on the floor looks identical from the call site.
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from case_studies.utils.latent_factors import sae
from case_studies.utils.latent_factors.library_bridge import SAEConfig


def test_the_runner_declares_a_batch_size_rather_than_inheriting_none() -> None:
    # 中文说明
    # 两个运行器都接受这一参数，而且都不会把取值交给库决定。
    """Both members of the pair take the parameter, and neither leaves it to the library."""
    sae_default = inspect.signature(sae.run_sae_fold).parameters["batch_size"].default
    assert isinstance(sae_default, int) and sae_default > 0

    from case_studies.utils.latent_factors import cae

    cae_default = inspect.signature(cae.run_cae_fold).parameters["batch_size"].default
    assert sae_default == cae_default, "the pair should agree unless a case study overrides"

    # 这里覆盖的是库自身的默认值。如果该默认值有一天不再是 None，
    # 就应重新审视这项测试，而不是默默沿用它。
    assert SAEConfig.batch_size is None or SAEConfig().batch_size is None


def test_the_declared_batch_size_reaches_the_model(monkeypatch: pytest.MonkeyPatch) -> None:
    # 中文说明
    # 从调用处看，参数被接收却从未继续传递，与正常传递并无区别。
    """A parameter accepted and never forwarded looks the same from the call site."""
    from case_studies.utils.latent_factors import library_bridge

    seen: dict = {}

    class _Spy:
        def __init__(self, config):
            seen["batch_size"] = config.batch_size

    monkeypatch.setattr(library_bridge, "SAEModel", _Spy)
    monkeypatch.setattr(
        library_bridge,
        "_run_checkpointed_signal_pipeline",
        lambda **kw: {"checkpoint_predictions": {}},
    )

    rng = np.random.default_rng(0)
    chars = rng.normal(size=(4, 6, 3)).astype(np.float32)
    rets = rng.normal(size=(4, 6)).astype(np.float32)

    # 通过适配器调用的运行器 `run_sae_fold` 进入，而不直接调用桥接层。
    # 本文件要防范的回归问题发生在桥接层的上一层，即运行器没有继续传递这个值，
    # 因此从桥接层开始的测试无法发现它。
    sae.run_sae_fold(chars, rets, chars, rets, 5, batch_size=4096)

    assert seen["batch_size"] == 4096
