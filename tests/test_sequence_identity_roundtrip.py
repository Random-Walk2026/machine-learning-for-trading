# 中文说明
# 笔记本查找序列模型拟合结果时使用的标识，必须与 ``run_dl_cv`` 注册该结果时使用的标识一致。
#
# ``run_dl_cv`` 通过 ``sequence_identity_params`` 构造每个注册标识。笔记本要找到已有的拟合结果，就必须构造相同的标识。唯一可靠的做法是调用同一个函数。手工抄写字段也能奏效，但只要新增一个字段，这种做法就会失效。``darts_forecasting.py`` 直接指出了这一点：“只要有一个字段只出现在一方，查找就永远找不到注册记录。”
#
# 这种情况确实发生过。PR #620 将 ``device`` 纳入标识，而两个 etfs 笔记本手工构造查找规格时遗漏了它。后果不只是缓存未命中、需要重新拟合：训练按配置完成，结果以包含设备信息的哈希值注册，但训练后重建时仍然什么也找不到，并报错“训练已完成，但已注册的检查点不完整”。
#
# 这些测试明确规定了构造函数的契约，即哪些字段参与构成标识、哪些不参与。这样，只要改变某个字段的这一属性，失败就会出现在这里，而不会等到生产环境运行笔记本时才暴露。
#
# 这些测试有意**不**对 ``etfs/09_dl_lstm`` 和 ``10_dl_tsmixer`` 当前传入的参数作任何断言。如果在这里抄写这两处调用，再与构造函数的结果比较，就等于拿本文件和自身比较。无论笔记本怎么改，测试都会通过，自然无法发现它看似要检查的偏差。验证这两处调用能否找到注册记录的测试，应放在将它们改为使用 ``sequence_identity_params`` 的那次提交中。这样，测试通过是因为笔记本改了，而不是因为测试里的字面量改了。
"""What a notebook looks a sequence fit up with must equal what ``run_dl_cv`` registers it under.

``run_dl_cv`` builds every registration identity through ``sequence_identity_params``. A notebook
that wants to find an existing fit has to build the same identity, and the only safe way to do
that is to call the same function. Transcribing its fields instead works until one is added -
``darts_forecasting.py`` says so directly: "any field in one and not the other means the lookup
can never find the registration".

That happened. PR #620 made ``device`` identity-bearing, and two etfs notebooks hand-rolled their
lookup spec without it. The failure is not a cache miss costing a refit: the config trains,
registers under the device-qualified hash, and the post-training rebuild still finds nothing and
raises "Training completed but registered checkpoints are incomplete".

These tests pin the builder's contract - which fields are identity-bearing and which are not - so
that changing one fails here rather than in a production notebook run.

They deliberately do **not** assert anything about what ``etfs/09_dl_lstm`` and ``10_dl_tsmixer``
currently pass. A test comparing the builder against a transcription of those call sites written
here would compare this file to itself: it stays green whatever the notebooks do, so it cannot
detect the drift it appears to be about. The check that those call sites reach the registration
belongs in the commit that converts them onto ``sequence_identity_params``, where it goes green
because the notebook changed rather than because the literal did.
"""

from __future__ import annotations

from typing import Any

import pytest

from case_studies.utils.deep_learning import sequence_identity_params

INPUT_DATA_SPEC = {"features": "abc123", "labels": "def456"}

TORCH_CONFIG: dict[str, Any] = {
    "family": "deep_learning",
    "config_name": "lstm_h64",
    "architecture": "lstm",
    "batch_size": 512,
    "params": {"lookback": 60, "hidden_size": 64},
}

DARTS_CONFIG: dict[str, Any] = {
    "family": "deep_learning",
    "config_name": "tsmixer",
    "architecture": "tsmixer",
    "params": {"lookback": 60},
}


def _canonical(config: dict[str, Any], device: str = "cuda") -> dict[str, Any]:
    params = sequence_identity_params(
        config,
        identity_params={"n_epochs": 20},
        input_data_spec=INPUT_DATA_SPEC,
        label_col="fwd_ret_21d",
        case_study="etfs",
        max_train_sequences=0,
        device=device,
    )
    assert params is not None
    return params


def test_the_device_is_part_of_the_identity() -> None:
    # 中文说明
    # 同一配置在 CPU 上和 GPU 上的拟合是两次不同的拟合。
    #
    # 两者使用的计算内核不同，归约顺序不同，非确定性特征也不同。如果共用一个哈希值，一次已完成的 CPU 运行就会让完成状态检查判定 GPU 拟合也已完成，从而跳过 GPU 拟合，并将结果注册到实际并未使用的设备名下。
    """A CPU fit and a GPU fit of one configuration are not the same fit.

    Different kernels, different reduction orders, a different nondeterminism profile. If they
    shared a hash, a completed CPU run would satisfy the already-complete check that skips a GPU
    fit and the result would be registered under a device it did not have.
    """
    assert _canonical(TORCH_CONFIG, device="cpu") != _canonical(TORCH_CONFIG, device="cuda")
    assert _canonical(TORCH_CONFIG, device="cpu")["device"] == "cpu"
    assert _canonical(TORCH_CONFIG, device="gpu")["device"] == "cuda"


def test_the_device_index_is_not_part_of_the_identity() -> None:
    # 中文说明
    # 就数值结果的计算来源而言，``cuda:0`` 和 ``cuda:1`` 表示的是同一类设备。
    """``cuda:0`` and ``cuda:1`` make the same claim about what the numbers came from."""
    assert _canonical(TORCH_CONFIG, device="cuda:0") == _canonical(TORCH_CONFIG, device="cuda:1")


@pytest.mark.parametrize("config", [TORCH_CONFIG, DARTS_CONFIG], ids=["torch", "darts"])
def test_the_builder_is_the_only_thing_that_reproduces_itself(config: dict[str, Any]) -> None:
    # 中文说明
    # 在两个后端上，用相同参数调用两次构造函数，两次结果都一致。
    #
    # 如果没有这项检查，即使构造函数本身的结果不稳定，上述测试也可能通过。这样一来，所有查找都会失效，受影响的不只是手工构造的查找。
    """Called twice with the same arguments it agrees with itself, on both backends.

    Without this the tests above could pass on a builder that was simply unstable, which would
    break every lookup rather than only the hand-rolled ones.
    """
    assert _canonical(config) == _canonical(config)
    assert "device" in _canonical(config)


def test_an_undeclared_stride_writes_no_key_so_no_registered_run_rekeys() -> None:
    # 中文说明
    # `computation` 作为一个整体计算哈希值，因此新增一个键，即使其值为零，也会改变每个哈希值。
    #
    # 只有 nasdaq100_microstructure 声明了窗口步长。如果给其余八个未声明步长的案例研究写入 `train_sequence_stride: 0`，以往注册的每次序列模型运行都会因为一个它们都不用的字段而改变标识键。`reference/operating-rules.md` 将此称为在这里可能犯下的代价最高的错误。
    """`computation` is hashed whole, so a new key written as zero moves every hash.

    Only nasdaq100_microstructure declares a window stride. Writing
    `train_sequence_stride: 0` for the eight case studies that do not would re-key every
    sequence run ever registered, for a field none of them uses - the mistake
    `reference/operating-rules.md` calls the most expensive one available here.
    """
    assert "train_sequence_stride" not in _canonical(TORCH_CONFIG)
    assert "train_sequence_stride" not in _canonical(DARTS_CONFIG)


def test_a_declared_stride_is_part_of_the_identity() -> None:
    # 中文说明
    # 间隔选取窗口和连续选取窗口得到的是不同的拟合结果。
    #
    # 两者使用的训练集不同，因此不能共用同一个 training_hash。已声明的训练序列数上限之所以计入标识，依据的也是这个道理。
    """A fit that spaced its windows and one that did not are different fits.

    They see different training sets, so they must not share a training_hash - the same
    argument the declared cap already rests on.
    """
    for config in (TORCH_CONFIG, DARTS_CONFIG):
        strided = sequence_identity_params(
            config,
            identity_params={"n_epochs": 20},
            input_data_spec=INPUT_DATA_SPEC,
            label_col="fwd_ret_21d",
            case_study="etfs",
            max_train_sequences=0,
            train_sequence_stride=15,
            device="cuda",
        )
        assert strided is not None
        assert strided["train_sequence_stride"] == 15
        assert strided != _canonical(config)
