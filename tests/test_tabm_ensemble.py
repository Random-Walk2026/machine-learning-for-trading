# 中文说明
# TabM 应当是集成模型，而原先发布的类在代数上等价于单个多层感知机（MLP）。
#
# 仓库中的两份 TabM 实现都将秩一适配器放在最后一次非线性变换**之后**，先平均输出，再针对平均值计算一项训练损失。给定共享主干的输出 ``h``，成员 ``i`` 计算 ``W_i @ (a_i * h)``，整个集成的均值因此等于 ``mean_i(W_i @ diag(a_i)) @ h + mean_i(b_i)``。也就是说，模型只有一个主干，输出等价于对该主干做一次线性读出。第 12 章描述了各成员会“向不同方向过拟合”，通过求平均来抵消各自的误差。只有一个有效成员时，这两种性质都不会出现。
#
# 已有的标识测试只核对参数名称、形状和数量，退化后的架构在这些方面都能满足要求。这里通过模型行为检验那些特征看不出的差异。即使将来有实现通过其他方式引入了同一缺陷，也能用这些测试判断，因为它们不依赖具体属性名称。
"""TabM has to be an ensemble, and the class that shipped was algebraically one MLP.

Both copies of TabM in this repository put their rank-one adapters *after* the last
nonlinearity and trained a single loss on the already-averaged output. Member ``i``
computed ``W_i @ (a_i * h)`` from the shared trunk output ``h``, so the ensemble mean was
``mean_i(W_i @ diag(a_i)) @ h + mean_i(b_i)``: one linear readout of one trunk. Chapter 12
describes members that "overfit in different directions" and an average that cancels
their errors, and neither property is available to a model with one effective member.

The existing identity tests pin parameter names, shapes and counts, all of which the
collapsed architecture satisfied. These pin what those pins could not see, and they are
written as properties of the model's behaviour rather than of its attribute names, so
they still decide the question for an implementation that reaches the defect another way.
"""

from __future__ import annotations

# ruff: noqa: E402  # pytest.importorskip must run before the torch-backed imports
import numpy as np
import pytest

pytest.importorskip("torch")

import torch

from case_studies.utils.tabular_dl import TabMModel, _train_tabm_fold

# 令 n_members 远大于 hidden_dim，下方的秩检验才有判别力。不管退化的集成声称有多少成员，它的成员输出最多只能张成 hidden_dim 个维度。
N_FEATURES = 6
HIDDEN_DIM = 4
N_MEMBERS = 12
N_INPUTS = 200


class _CollapsedTabM(torch.nn.Module):
    # 中文说明
    # 在这里保留过去发布的错误架构，用以证明秩检验遇到它时确实会失败。
    #
    # 如果没有这个反例，下方的测试只是在断言某个整数足够大，无法证明不正确的实现会把这个数变小。
    """The architecture that shipped, kept so the rank test can be shown to fail on it.

    Without it, the test below would assert that some integer is large and prove nothing
    about whether a wrong implementation would make it small.
    """

    def __init__(self) -> None:
        super().__init__()
        self.backbone = torch.nn.Sequential(
            torch.nn.Linear(N_FEATURES, HIDDEN_DIM),
            torch.nn.ReLU(),
            torch.nn.Linear(HIDDEN_DIM, HIDDEN_DIM),
            torch.nn.ReLU(),
        )
        self.adapters = torch.nn.Parameter(torch.randn(N_MEMBERS, HIDDEN_DIM) * 0.1)
        self.heads = torch.nn.ModuleList([torch.nn.Linear(HIDDEN_DIM, 1) for _ in range(N_MEMBERS)])

    def forward_members(self, x: torch.Tensor) -> torch.Tensor:
        h = self.backbone(x)
        return torch.stack(
            [self.heads[i](h * self.adapters[i].unsqueeze(0)) for i in range(N_MEMBERS)], dim=0
        )


def _member_output_rank(model: torch.nn.Module) -> tuple[int, np.ndarray]:
    # 中文说明
    # 对固定的一组输入样本，计算 k 个成员的输出实际张成的空间维数。
    #
    # 若各成员的输出都是对同一个宽度为 ``HIDDEN_DIM`` 的共享向量 ``h`` 作仿射读出，则这个矩阵的每一列都处在主干激活值的列空间中。不论 k 多大，矩阵秩最多都是 ``HIDDEN_DIM``。如果各成员代表不同的函数，这里的秩就是 k。
    """The dimension the k member outputs actually span, over a fixed input sample.

    If every member is an affine readout of one shared vector ``h`` of width
    ``HIDDEN_DIM``, every column of this matrix lies in the column space of that trunk's
    activations and the rank is at most ``HIDDEN_DIM``, whatever k is. If the members are
    different functions, the rank is k.
    """
    torch.manual_seed(1)
    inputs = torch.randn(N_INPUTS, N_FEATURES)
    with torch.no_grad():
        members = model.forward_members(inputs).squeeze(-1).T.numpy()
    centered = members - members.mean(axis=0, keepdims=True)
    singular = np.linalg.svd(centered, compute_uv=False)
    return int(np.linalg.matrix_rank(centered, tol=1e-6 * singular[0])), singular


class TestTheEnsembleDoesNotCollapse:
    def test_the_members_are_not_affine_readouts_of_one_shared_vector(self) -> None:
        # 中文说明
        # 用秩来量化本文件希望防止的缺陷。
        #
        # 2026-10-15 实测，这里的 12 个成员对应的矩阵秩为 12；旧架构的秩为 4，而且其第四个奇异值已低至 7.9e-07。
        """The defect this file exists to prevent, as a rank.

        Measured 2026-10-15: rank 12 of 12 members here against rank 4 for the
        architecture that shipped, whose fourth singular value is already 7.9e-07.
        """
        torch.manual_seed(0)
        model = TabMModel(
            n_features=N_FEATURES, hidden_dim=HIDDEN_DIM, n_members=N_MEMBERS, dropout=0.0
        ).eval()

        rank, singular = _member_output_rank(model)

        assert rank > HIDDEN_DIM, (
            f"the {N_MEMBERS} member outputs span only {rank} dimensions against a hidden "
            f"width of {HIDDEN_DIM}, so every member is an affine readout of one shared "
            f"vector and the ensemble has one effective member "
            f"(singular values {np.array2string(singular[:6], precision=3)})"
        )
        assert rank == N_MEMBERS

    def test_the_architecture_that_shipped_fails_that_rank_test(self) -> None:
        # 中文说明
        # 反例自检，确认上面的断言确实能区分正确与错误实现。
        """The negative selftest: the assertion above is decidable, not decorative."""
        torch.manual_seed(0)

        rank, _ = _member_output_rank(_CollapsedTabM().eval())

        assert rank <= HIDDEN_DIM, (
            f"the collapsed reference model spans {rank} dimensions, more than its hidden "
            f"width of {HIDDEN_DIM}; it no longer reproduces the defect and the test above "
            "is no longer shown to catch anything"
        )


class TestEveryMemberIsTrained:
    def test_each_member_is_a_working_model_rather_than_a_term_in_an_average(self) -> None:
        # 中文说明
        # 只对平均输出计算一个损失，无法把各个成员分别训练好。
        #
        # 每个成员预测目标值的效果都应与集成整体大致相当，这才符合“k 个共享权重的模型”的含义。在这一折上，2026-10-15 的实测结果是：分别计算成员损失再取平均时，表现最差的成员误差约为集成误差的 1.5 倍；先平均输出再算单个损失时，该比值为 36 倍。两种方式下，集成本身的误差却十分接近，分别为 0.0357 和 0.0331，所以笔记本报告的每个主要指标都看不出模型已经退化。
        """One loss on the averaged output leaves the individual members unfit.

        Each member must predict the target about as well as the ensemble does, which is
        what "k models that share their weights" means. Measured 2026-10-15 on this fold:
        the worst member is 1.5x the ensemble's error under the mean of the per-member
        losses, and 36x under one loss on the averaged output. The ensemble's own error is
        nearly identical either way, 0.0357 against 0.0331, which is why the collapse was
        invisible in every headline number the notebooks report.
        """
        rng = np.random.default_rng(0)
        x_train = rng.standard_normal((256, N_FEATURES))
        weights = rng.standard_normal(N_FEATURES)
        y_train = x_train @ weights + 0.1 * rng.standard_normal(256)
        x_val = rng.standard_normal((64, N_FEATURES))
        y_val = x_val @ weights + 0.1 * rng.standard_normal(64)

        torch.manual_seed(0)
        model = TabMModel(n_features=N_FEATURES, hidden_dim=32, n_members=3, dropout=0.0)
        _train_tabm_fold(
            model,
            x_train,
            y_train,
            x_val,
            y_val,
            y_val,
            np.repeat(np.array([0, 1]), 32),
            None,
            n_epochs=60,
            batch_size=64,
            checkpoint_interval=60,
            device=torch.device("cpu"),
        )

        model.eval()
        targets = torch.tensor(y_val, dtype=torch.float32)
        with torch.no_grad():
            inputs = torch.tensor(x_val, dtype=torch.float32)
            member_errors = ((model.forward_members(inputs).squeeze(-1) - targets) ** 2).mean(dim=1)
            ensemble_error = float(((model(inputs) - targets) ** 2).mean())

        worst = float(member_errors.max())
        assert worst < 4.0 * ensemble_error, (
            f"the worst member's error is {worst:.4f} against the ensemble's "
            f"{ensemble_error:.4f}, so the loss is fitting the average rather than the "
            "members and no member is a model in its own right"
        )
