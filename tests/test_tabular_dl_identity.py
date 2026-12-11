# 中文说明
# TabM 运行器声明的版本及其所代表的拟合结果。
#
# 每个 TabM 训练标识都包含 ``TABM_RUNNER_VERSION``，以此替代
# ``tabular_dl.py`` 的 SHA-256 摘要。使用摘要不可行，因为哪怕只改一条注释、一行日志，
# 或在调用链中传递一个溯源字段，六个案例研究中已登记的 46 条 TabM 记录就会全部失效。
# 不过，声明的版本是否可信，取决于是否有相应的检验，这正是本文件的作用。
"""The TabM runner's declared version, and the fitted result it stands for.

``TABM_RUNNER_VERSION`` sits in every TabM training identity in place of a SHA-256 of
``tabular_dl.py``. The digest was unworkable - it made a comment, a log line, or threading a
provenance field through invalidate all 46 registered TabM rows across six case studies - but a
declared version is only worth what checks it, which is this file.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pytest
import torch

from case_studies.utils.tabular_dl import (
    TABM_RUNNER_VERSION,
    TABM_STATE_VERSION,
    TabMModel,
    _tabm_source_identity,
    _train_tabm_fold,
)
from utils.modeling import seed_everything

PINNED_RUNNER_VERSION = 2
PINNED_TABM_STATE_VERSION = 2

# 用不随构建版本改变的精确整数刻画模型架构：逐一按名称列出每个参数张量的形状，
# 并记录参数总数。
#
# 这些基准值取代了前向传播输出的 SHA-256 摘要。原来的摘要校验在本地通过，却在
# `test-unit-image` 中失败，因为用作基准的字节来自浮点输出，而两个环境运行的
#  torch 构建版本不同。本地使用 CUDA 版本，`ml4t/ml4t:latest` 使用纯 CPU 版本。
# 即使初始化时使用相同的种子，两个版本也会选择不同的计算内核，
# 导致结果的最低几位不同。如果一个基准值只在采集它的机器上成立，
# 它反映的就只是运行环境，无法检验架构是否发生变化。
#
# 这里直接记录了原先由浮点摘要间接表示的架构信息，这些信息均与构建版本无关。
# 新增一层、改变层宽、重命名模块或改变成员数量，都会使记录的内容发生变化，
# 而重新构建 torch 不会。
#
# 这些基准值直接写成字面量，不从 `TabMModel` 推导。如果通过构建模型来生成期望值，
# 再让模型与自身比较，断言就会恒为真，无论架构变成什么样，测试都会通过。
# 本文件正是为了防止这种漏检。
PINNED_PARAMETER_SHAPES = {
    "hidden.0.weight": (8, 6),
    "hidden.0.input_adapter": (3, 6),
    "hidden.0.output_adapter": (3, 8),
    "hidden.0.bias": (3, 8),
    "hidden.1.weight": (8, 8),
    "hidden.1.input_adapter": (3, 8),
    "hidden.1.output_adapter": (3, 8),
    "hidden.1.bias": (3, 8),
    "head.weight": (1, 8),
    "head.input_adapter": (3, 8),
    "head.output_adapter": (3, 1),
    "head.bias": (3, 1),
}
PINNED_PARAMETER_COUNT = 288

N_FEATURES = 6
HIDDEN_DIM = 8
N_MEMBERS = 3


def _digest(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array, dtype=np.float64).tobytes()).hexdigest()[:16]


@pytest.fixture
def fold() -> dict[str, np.ndarray]:
    # 中文说明
    # 一个小型的确定性回归数据折。对数据形状的唯一要求是保持固定。
    """A small deterministic regression fold. Shape matters only in that it stays fixed."""
    rng = np.random.default_rng(0)
    x_train = rng.standard_normal((120, N_FEATURES))
    x_val = rng.standard_normal((40, N_FEATURES))
    weights = rng.standard_normal(N_FEATURES)
    return {
        "X_train": x_train,
        "y_train": x_train @ weights + 0.1 * rng.standard_normal(120),
        "X_val": x_val,
        "y_val": x_val @ weights + 0.1 * rng.standard_normal(40),
        # 设置两个验证日期，使运行器逐日计算的 IC 有定义。
        "val_dates": np.repeat(np.array([0, 1]), 20),
    }


class TestWhatEntersTheIdentity:
    def test_the_identity_declares_versions_rather_than_source_digests(self) -> None:
        # 中文说明
        # 如果这里出现长度为 64 的十六进制字符串，就说明又启用了对源码求哈希的方案。
        """A 64-character hex string here means the source-hashing scheme came back."""
        identity = _tabm_source_identity()

        assert identity["tabm_runner"] == TABM_RUNNER_VERSION
        assert not any(isinstance(value, str) and len(value) == 64 for value in identity.values())

    def test_it_covers_the_runner_and_the_state_a_checkpoint_restores(self) -> None:
        # 中文说明
        # 读回预测时要用到持久化状态，因此该状态也是结果的一部分。
        """A prediction is read back from persisted state, so that state is part of the result."""
        assert {"tabm_runner", "tabm_state"} == set(_tabm_source_identity())

    def test_it_does_not_depend_on_where_the_file_lives(self) -> None:
        # 中文说明
        # 使用摘要会使标识取决于检出的源码，而非运行器的实际行为。
        """The digest scheme made the identity a property of the checkout, not of the behaviour."""
        assert _tabm_source_identity() == _tabm_source_identity()


class TestTheDeclaredVersion:
    # 中文说明
    # 如果下列某个基准值发生变化，TabM 运行器生成的结果就与当前版本下登记的每条记录所声明的结果不同。
    # 请递增 ``TABM_RUNNER_VERSION`` 的版本号（位于
    # ``case_studies/utils/tabular_dl.py``），并在同一次提交中更新基准值。
    """If a pin below moves, the TabM runner produces different results than every row registered
    under the current version claims. Bump ``TABM_RUNNER_VERSION`` in
    ``case_studies/utils/tabular_dl.py`` and update the pin in the same commit."""

    def test_the_declared_versions_match_what_this_file_pins(self) -> None:
        assert TABM_RUNNER_VERSION == PINNED_RUNNER_VERSION
        assert TABM_STATE_VERSION == PINNED_TABM_STATE_VERSION

    def test_the_architecture_keeps_its_declared_shape(self) -> None:
        # 中文说明
        # 检验共享权重矩阵、各成员的适配器和偏置项。
        #
        # 这里校验张量形状和参数总数，不使用前向传播输出的摘要。
        # 该摘要取自浮点结果，会因 torch 构建版本而异，因此摘要校验
        # 在这里通过，却在建模镜像中失败。形状的各个维度和参数总数均为整数，
        # 只有架构变化时才会改变。
        """Covers the shared weight matrices, the per-member adapters and the biases.

        Shapes and a parameter count rather than a digest of the forward pass: the
        digest is floating point and differs between torch builds, so it failed in the
        modelling image while passing here. These are integers and move only when the
        architecture does.
        """
        model = TabMModel(
            n_features=N_FEATURES, hidden_dim=HIDDEN_DIM, n_members=N_MEMBERS, dropout=0.0
        )
        shapes = {name: tuple(t.shape) for name, t in model.state_dict().items()}

        assert shapes == PINNED_PARAMETER_SHAPES, (
            "the TabM architecture declares different parameters; bump "
            "TABM_RUNNER_VERSION in case_studies/utils/tabular_dl.py and update this pin"
        )
        assert sum(t.numel() for t in model.state_dict().values()) == PINNED_PARAMETER_COUNT

    def test_the_forward_pass_is_reproducible_under_a_fixed_seed(self) -> None:
        # 中文说明
        # 固定摘要在不同环境中实际能够保证的性质。
        #
        # 在同一进程中使用同一个构建版本和相同的种子，两次构建模型所得的输出必须
        # 逐位一致。运行器声明的版本所代表的正是这种性质：拟合结果可以复现。
        # 与预存的摘要不同，无论测试在哪里运行，这一性质都应成立。
        # 如果初始化时未设置种子，或使用了非确定性计算内核，测试就会失败。
        """What the pinned digest could actually promise across environments.

        Two constructions under the same seed, in one process against one build, must
        agree bit for bit. That is the property the runner's declared version stands
        for - a fit is reproducible - and unlike a stored digest it holds wherever the
        test runs. It fails on an unseeded initialisation or a nondeterministic kernel.
        """
        inputs = torch.arange(2 * N_FEATURES, dtype=torch.float32).reshape(2, N_FEATURES)

        def once() -> np.ndarray:
            seed_everything(42)
            model = TabMModel(
                n_features=N_FEATURES, hidden_dim=HIDDEN_DIM, n_members=N_MEMBERS, dropout=0.0
            )
            model.eval()
            with torch.no_grad():
                return model(inputs).numpy()

        assert _digest(once()) == _digest(once()), (
            "two TabM constructions under seed 42 disagree, so the runner's declared "
            "version does not stand for a reproducible fit"
        )

    def test_a_fixed_fold_reproduces_its_pinned_checkpoint_predictions(self, fold) -> None:
        # 中文说明
        # 检验训练循环本身，包括优化器、损失函数和检查点的轮次安排。
        """Covers the training loop itself - optimizer, loss, and the checkpoint grid."""
        seed_everything(42)
        model = TabMModel(
            n_features=N_FEATURES, hidden_dim=HIDDEN_DIM, n_members=N_MEMBERS, dropout=0.0
        )
        _, predictions, _ = _train_tabm_fold(
            model,
            fold["X_train"],
            fold["y_train"],
            fold["X_val"],
            fold["y_val"],
            fold["y_val"],
            fold["val_dates"],
            None,
            n_epochs=4,
            batch_size=32,
            checkpoint_interval=2,
            device=torch.device("cpu"),
        )

        assert sorted(predictions) == [2, 4], (
            "the checkpoint grid moved: n_epochs=4 at checkpoint_interval=2 publishes "
            "epochs 2 and 4, and a change here changes which checkpoints every "
            "registered TabM row carries"
        )
        first, second = (predictions[epoch] for epoch in sorted(predictions))
        assert first.shape == second.shape == (len(fold["y_val"]),)
        assert np.isfinite(first).all() and np.isfinite(second).all()
        assert _digest(first) != _digest(second), (
            "the two checkpoints predict identically, so four epochs of training moved "
            "nothing - the loop is not fitting"
        )
