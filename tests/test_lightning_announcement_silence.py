# 中文说明
# 每个 Lightning 训练器的例行提示都不得出现在执行后的笔记本中。
#
# Darts 按检查点分段运行时，每推进一个检查点就会创建一个 Lightning 训练器。每个训练器
# 都会报告加速器、TPU 数量、可见的 CUDA 设备，显示一则日志服务
# 广告，并说明 `fit` 停止的原因。八折、每折一百个训练轮次、每五轮推进一次，
# 就会产生一百六十组提示。它们会作为输出条目出现在笔记本中，
# 穿插在各项结果之间。
#
# `_trainer_kwargs` 已经关闭了进度条和实验日志记录器。这些提示是
# Lightning 自身日志记录器产生的 `rank_zero_info` 记录，两个开关都管不到它们，因此
# 关闭两者后提示仍会出现。`tests/test_notebook_output_volume.py` 限制最终的输出量，本测试则检查产生这些输出的源头。
#
# 本测试实际调用 `logging`，而非仅读取设置的日志级别，因为真正起作用的是实际生效的级别：
# 只要子日志记录器向上传递记录，父日志记录器上的处理器仍会将其输出。
# 如果只对 `getLevel()` 的返回值作断言，即使配置仍会输出提示，测试也可能通过。
"""Lightning's per-trainer banners must not reach the executed notebook.

A checkpointed Darts run builds one Lightning trainer per checkpoint increment, and each one
announces the accelerator, the TPU count, the visible CUDA devices, a logging-service
advertisement and the reason `fit` stopped. At eight folds and a hundred epochs in five-epoch
steps that is a hundred and sixty announcements, and they land in the notebook as output entries
between the results.

`_trainer_kwargs` already turns off the progress bar and the experiment logger. These are
`rank_zero_info` records on Lightning's own loggers, which neither switch reaches, so they
survived both. `tests/test_notebook_output_volume.py` caps the consequence; this pins the cause.

The test drives real `logging` calls rather than reading the level back, because the level that
matters is the effective one - a handler on a parent logger still emits a record the child would
have passed on. Asserting `getLevel()` would pass on a configuration that still prints.
"""

from __future__ import annotations

import logging

import pytest

from case_studies.utils.darts_forecasting import (
    _LIGHTNING_ANNOUNCEMENT_LOGGERS,
    _trainer_kwargs,
    silence_lightning_announcements,
)


@pytest.fixture(autouse=True)
def _restore_levels():
    saved = {name: logging.getLogger(name).level for name in _LIGHTNING_ANNOUNCEMENT_LOGGERS}
    yield
    for name, level in saved.items():
        logging.getLogger(name).setLevel(level)


@pytest.mark.parametrize("name", _LIGHTNING_ANNOUNCEMENT_LOGGERS)
def test_an_announcement_is_dropped(name: str, caplog: pytest.LogCaptureFixture) -> None:
    logging.getLogger(name).setLevel(logging.INFO)
    silence_lightning_announcements()
    with caplog.at_level(logging.DEBUG):
        logging.getLogger(name).info("GPU available: True (cuda), used: True")
    assert not caplog.records


@pytest.mark.parametrize("name", _LIGHTNING_ANNOUNCEMENT_LOGGERS)
def test_a_real_warning_still_gets_through(name: str, caplog: pytest.LogCaptureFixture) -> None:
    # 中文说明
    # 屏蔽例行提示时，仍须让 Lightning 在出现问题时发出警告。
    """Silencing the banners must not silence Lightning telling us something is wrong."""
    silence_lightning_announcements()
    with caplog.at_level(logging.DEBUG):
        logging.getLogger(name).warning("checkpoint directory is not empty")
    assert [record.getMessage() for record in caplog.records] == [
        "checkpoint directory is not empty"
    ]


def test_building_trainer_kwargs_silences_them() -> None:
    # 中文说明
    # 屏蔽例行提示随训练器配置一同生效，无须再次调用。
    #
    # 本模块的每个 Darts 入口都会经过 `_trainer_kwargs`，因此调用方不会在
    # 创建训练器时忘记屏蔽这些提示。
    """The suppression travels with the trainer configuration rather than needing a second call.

    Every Darts entry point in this module goes through `_trainer_kwargs`, so a caller cannot
    build a trainer and forget to silence it.
    """
    for name in _LIGHTNING_ANNOUNCEMENT_LOGGERS:
        logging.getLogger(name).setLevel(logging.INFO)

    kwargs = _trainer_kwargs("cpu")

    assert kwargs["enable_model_summary"] is False
    assert all(
        logging.getLogger(name).level == logging.WARNING for name in _LIGHTNING_ANNOUNCEMENT_LOGGERS
    )
