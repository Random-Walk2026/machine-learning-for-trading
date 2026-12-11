# 中文说明
# 各序列模型族在哪种设备上训练由什么决定，以及运行时会记录什么。
#
# 计算序列模型运行的规格哈希时，设备是输入之一（见 ``deep_learning.py`` 中的运行时规格），因此不能根据碰巧可用的硬件来推断设备。如果一次运行请求使用 GPU，却悄然改在 CPU 上重新训练，结果就会登记在与实际运行不符的标识下。这条规则还有另一项要求：必须明确写下设备需求。如果案例研究没有声明 ``modeling.dl`` 配置节，笔记本却默认使用 ``gpu``，就等于强加了无人选定的硬件要求。``cs-nasdaq100_microstructure`` 正是因此在 CPU 运行器上测试失败，尽管配置里根本没有提及设备。
"""What decides which device the sequence families train on, and what is recorded.

The device is a spec-hash input for a sequence run (``deep_learning.py``'s runtime spec),
so it cannot be inferred from whatever hardware happens to be present: a run that asked
for a GPU and silently retrained on CPU would register under an identity it did not have.
The other half of that rule is that the requirement has to be written down somewhere. A
notebook that defaults to ``gpu`` when its case study declares no ``modeling.dl`` section
imposes a hardware requirement nobody chose, which is how ``cs-nasdaq100_microstructure``
went red on a CPU runner while the config said nothing about a device at all.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import yaml

from case_studies.utils.deep_learning import resolve_dl_device, sequence_identity_params
from case_studies.utils.registry import build_training_spec, training_hash_from_spec
from tests.pm_helpers import get_overrides

REPO_ROOT = Path(__file__).resolve().parents[1]

NASDAQ_DL_NOTEBOOKS = ("08_dl_nlinear", "09_dl_lstm", "10_dl_tcn", "11_dl_patchtst")
SP500_OPTIONS_DL_NOTEBOOKS = ("08_tabular_dl", "09_deep_learning", "09a_lstm", "09b_patchtst")
DL_NOTEBOOKS = tuple(
    (case_study, notebook)
    for case_study, notebooks in (
        ("nasdaq100_microstructure", NASDAQ_DL_NOTEBOOKS),
        ("sp500_options", SP500_OPTIONS_DL_NOTEBOOKS),
    )
    for notebook in notebooks
)


@pytest.fixture
def no_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def test_an_undeclared_device_is_refused_rather_than_defaulted_to_gpu() -> None:
    with pytest.raises(ValueError, match="modeling.dl.device must be declared"):
        resolve_dl_device(None)
    with pytest.raises(ValueError, match="modeling.dl.device must be declared"):
        resolve_dl_device({})


def test_a_declared_gpu_with_no_cuda_present_stops_the_run(no_cuda: None) -> None:
    with pytest.raises(RuntimeError, match="modeling.dl.device requests a GPU"):
        resolve_dl_device({"device": "gpu"})


def test_an_explicit_cpu_request_overrides_the_declared_gpu(no_cuda: None) -> None:
    assert resolve_dl_device({"device": "gpu"}, "cpu") == "cpu"
    assert resolve_dl_device({"device": "cpu"}) == "cpu"


def test_an_override_asking_for_an_absent_gpu_stops_the_run(no_cuda: None) -> None:
    with pytest.raises(RuntimeError, match="the DEVICE override requests a GPU"):
        resolve_dl_device({"device": "cpu"}, "gpu")


def test_an_unrecognised_device_names_where_it_came_from() -> None:
    with pytest.raises(ValueError, match="unsupported sequence device 'mps'"):
        resolve_dl_device({"device": "mps"})
    with pytest.raises(ValueError, match=r"unsupported sequence device 'tpu' \(from the DEVICE"):
        resolve_dl_device({"device": "cpu"}, "tpu")


def _declared_dl_config(case_study: str) -> dict | None:
    setup_path = REPO_ROOT / "case_studies" / case_study / "config" / "setup.yaml"
    setup = yaml.safe_load(setup_path.read_text()) or {}
    return (setup.get("modeling") or {}).get("dl")


def test_nasdaq_declares_the_gpu_its_production_runs_use(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 中文说明
    # 没有覆盖设置，因此这里只读取设备声明。
    #
    # 测试将 CUDA 强制设为可用，因为断言检查的是案例研究请求的设备，而非测试运行器实际配备的硬件。
    """No override, so this reads the declaration and nothing else.

    CUDA is forced present because the assertion is about what the case study asks for,
    not about the hardware under the test runner.
    """
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert resolve_dl_device(_declared_dl_config("nasdaq100_microstructure")) == "cuda"


def test_sp500_options_declares_the_gpu_its_production_runs_use(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 中文说明
    # sp500_options 的四个深度学习笔记本读取同一项声明，无需各读一个常量。
    #
    # 过去，每个笔记本都各自保存一份 ``PUBLISHED_DEVICE = "cuda"``。同一设备抄写四遍，只要其中一处单独改动，四者就不再一致。这种分歧不会触发报错，而会导致 `09a_lstm` 将拟合结果写入 `09_deep_learning` 在另一台设备上建立的结果集合，使用的运行标识却不属于该集合。
    """The four sp500_options DL notebooks read one declaration instead of four constants.

    Each of them carried its own ``PUBLISHED_DEVICE = "cuda"``. Four transcriptions of one
    device agree until one of them moves, and the disagreement would not show up as an
    error: it would show up as `09a_lstm` fitting into a population `09_deep_learning`
    opened on another device, under identities the population does not hold.
    """
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert resolve_dl_device(_declared_dl_config("sp500_options")) == "cuda"


@pytest.mark.parametrize(("case_study", "notebook"), DL_NOTEBOOKS, ids=lambda value: str(value))
def test_every_dl_notebook_runs_as_the_ci_harness_configures_it(
    case_study: str, notebook: str, no_cuda: None
) -> None:
    # 中文说明
    # 在 CPU 运行器上，每个笔记本要么将训练设备解析为 CPU，要么声明需要 GPU。
    #
    # 如果没有可见的 CUDA 设备，``gpu: true`` 会让测试框架跳过该笔记本，因此这也是一种可接受的结果。不能接受的情况是，测试框架在 CPU 运行器上启动了笔记本，笔记本随后却因一项从未声明的设备要求而拒绝运行。
    """On a CPU runner each notebook either resolves to CPU or declares it needs a GPU.

    ``gpu: true`` makes the harness skip the notebook where no CUDA device is visible, so
    that is the other admissible answer. What is not admissible is a notebook the harness
    runs on a CPU runner that then refuses the device it was never told to want.
    """
    overrides = get_overrides(f"case_studies/{case_study}/{notebook}")
    declared = _declared_dl_config(case_study)
    requested = (overrides.get("parameters") or {}).get("DEVICE", "")

    if overrides.get("gpu"):
        pytest.skip(f"{notebook} declares gpu: true and is skipped where CUDA is absent")
    assert resolve_dl_device(declared, requested) == "cpu"


def _training_hash(device: str) -> str:
    # 中文说明
    # `run_dl_cv` 登记在 `device` 上完成的一次 nlinear 拟合时会使用的哈希值。
    """The hash `run_dl_cv` would register one nlinear fit under, on `device`."""
    spec = build_training_spec(
        "deep_learning",
        "nlinear",
        "fwd_ret_15m",
        n_folds=2,
        n_epochs=1,
        extra_params=sequence_identity_params(
            {"config_name": "nlinear", "params": {"architecture": "nlinear", "lookback": 5}},
            identity_params=None,
            input_data_spec={"labels": "abc", "features": "def"},
            label_col="fwd_ret_15m",
            case_study="nasdaq100_microstructure",
            max_train_sequences=0,
            device=device,
        ),
    )
    return training_hash_from_spec(spec)


def test_a_cpu_fit_and_a_gpu_fit_of_one_config_are_not_the_same_run() -> None:
    # 中文说明
    # 训练哈希的计算必须包含设备，否则设备检查就起不到保护作用。
    #
    # 如果某个配置的训练哈希已有完成记录，`run_dl_cv` 就会跳过该配置。如果不同设备共用一个哈希，一次 CPU 运行就能通过完成性检查，原本应在 GPU 上进行的拟合便会被跳过。结果会标上一个训练时从未使用过的设备，这正是设备检查要阻止的替代行为。
    """The device has to reach the training hash, or the guard defends nothing.

    `run_dl_cv` skips a config whose training hash is already complete. Sharing a hash
    across devices means a CPU run satisfies the check that would otherwise fit on GPU,
    and the result carries a device it was never trained on - the exact substitution the
    device guard exists to refuse.
    """
    assert _training_hash("cpu") != _training_hash("gpu")


def test_the_cuda_device_index_is_not_part_of_the_run_identity() -> None:
    # 中文说明
    # 说明计算结果的来源，无需指明运行时具体用了哪块 GPU。
    """Which GPU it ran on is not a claim about where the numbers came from."""
    assert _training_hash("cuda:0") == _training_hash("cuda:1") == _training_hash("gpu")


def test_a_darts_config_gets_the_device_alongside_its_own_identity_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 中文说明
    # 两个后端都由同一个函数确定运行标识，因此 darts 分支也包含设备信息。
    #
    # `run_dl_cv` 判断某个 darts 配置是否已经完成训练，`run_darts_cv` 决定以哪个标识登记结果。过去，两处各自实现了同一条规则，只有规则不变，两者才能保持一致。如果只在一处加入 `device`，查询就永远找不到登记记录，于是每次调用都会从头拟合，并将结果写入一个从未被查询的哈希值下。测试使用桩函数替代 `darts_training_identity`，因为实际函数会对一个本测试用不到的市场数据文件计算哈希。
    """One function answers for both backends, so the darts branch carries it too.

    `run_dl_cv` decides whether a darts config is already complete and `run_darts_cv`
    decides what it registers under. They were two transcriptions of one rule and stayed
    equal only while the rule did not change; adding `device` to one alone would mean the
    lookup could never find the registration, so every invocation refits from scratch and
    writes to a hash nobody queries. `darts_training_identity` is stubbed because the real
    one hashes a market data file this test has no need of.
    """
    from case_studies.utils import darts_forecasting

    monkeypatch.setattr(
        darts_forecasting,
        "darts_training_identity",
        lambda *_args, **_kwargs: {"input_chunk_length": 24, "output_chunk_length": 1},
    )
    config = {
        "config_name": "tsmixer",
        "library": "darts",
        "params": {"architecture": "tsmixer"},
    }
    resolved = sequence_identity_params(
        config,
        identity_params=None,
        input_data_spec={"labels": "abc"},
        label_col="fwd_ret_15m",
        case_study="nasdaq100_microstructure",
        max_train_sequences=0,
        device="cpu",
    )
    assert resolved["input_chunk_length"] == 24, "the darts branch was not taken"
    assert resolved["device"] == "cpu"
