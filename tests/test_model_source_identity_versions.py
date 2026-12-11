# 中文说明
# 为过去通过源文件哈希标识实现的模型族声明具有语义的实现版本号。
"""Semantic implementation versions for model families that used to hash source files."""

# ruff: noqa: E402  # pytest.importorskip must run before the torch-backed imports

from __future__ import annotations

from copy import deepcopy

import pytest

pytest.importorskip("torch")

from case_studies.utils import causal, deep_learning, tabular_dl
from case_studies.utils.latent_factors import adapter as latent_adapter
from case_studies.utils.registry import training_hash_from_spec

PINNED_SEQUENCE_RUNNER = 1
# #767 (174154ad) 修正了序列处理流程中填补缺失特征的位置，版本号自此为 2。自 #857 起，版本号为 3：序列窗口按面板预期的时间周期排列，不再按各标的自身的数据行顺序排列；缺失的周期保留其位置，并由两个已声明的特征描述；窗口是否合格改由两个可度量的界限判定，取代了此前未明确声明的零容忍规则。窗口的内容和窗口集合都发生了变化。测试中锁定的版本号有意随实现版本更新，目的是让每次升级都成为需要明确记录的决定，而非阻止升级。
PINNED_SEQUENCE_PREPARATION = 3
PINNED_SEQUENCE_STATE = 1
# TabM 集成模型修正后，两个版本号均为 2。原先发布的类在 `forward` 中对各成员输出头的结果取平均，相当于对线性映射再做一次线性映射，因此 k 个成员等效于一个输出头，拟合过程无法区分任何成员。忠实于原设计的模型在每个线性层中为各成员分别设置秩一适配器，并优化 k 个成员损失的平均值。因此，每次 TabM 拟合执行的计算都与原先不同，状态布局也发生了变化。原先输出头合并为一个的实现所产生的拟合结果无法迁移，需重新拟合。
PINNED_TABM_RUNNER = 2
PINNED_TABM_STATE = 2
PINNED_LATENT_ADAPTER = 1
# 2026-09-10，版本号 1 -> 2：分块置换反驳检验改为比较 HAC t 统计量，而非原始效应估计值。置换处理变量会打破它与控制变量的关联，使 var(T_res) 增大，单从计算上就会把每个安慰剂效应都压向零。因此，原先的置换分布比它所代表的零假设分布更窄，偏差只朝一个方向，即偏向“通过”。refutation_p 是登记在册的值，因此这项变更必须改变运行标识。因果模型记录没有迁移途径，需重新拟合。
PINNED_CAUSAL_RUNNER = 2


def _training_spec(source_identity: dict) -> dict:
    return {
        "identity_version": 3,
        "resolved_spec_schema": "ml4t.resolved-spec/v1",
        "execution_tier": "canonical",
        "family": "fixture",
        "label": "target",
        "seed": 42,
        "computation": {"source_identity": source_identity},
        "provenance": {},
    }


def test_sequence_identity_is_declared_and_architecture_scoped() -> None:
    assert deep_learning.SEQUENCE_RUNNER_VERSION == PINNED_SEQUENCE_RUNNER
    assert deep_learning.SEQUENCE_PREPARATION_VERSION == PINNED_SEQUENCE_PREPARATION
    assert deep_learning.SEQUENCE_STATE_VERSION == PINNED_SEQUENCE_STATE

    nlinear = deep_learning._sequence_source_identity(
        {"library": "pytorch", "params": {"architecture": "nlinear"}}
    )
    lstm = deep_learning._sequence_source_identity(
        {"library": "pytorch", "params": {"architecture": "lstm"}}
    )
    darts = deep_learning._sequence_source_identity(
        {"library": "darts", "params": {"architecture": "tsmixer"}}
    )

    # 这里直接写出字面值，不引用上面锁定的版本号：重复写出本身就是保护机制。升级时必须同时修改两处，因此单独编辑其中一处的无关改动无法顺带升级版本。
    assert nlinear == {
        "sequence_runner": 1,
        "sequence_preparation": 3,
        "sequence_state": 1,
        "backend": "pytorch/v1",
        "architecture": "nlinear/v1",
    }
    assert nlinear != lstm
    assert nlinear != darts


def test_sequence_identity_rejects_an_unversioned_architecture() -> None:
    with pytest.raises(ValueError, match="implementation version"):
        deep_learning._sequence_source_identity(
            {"library": "pytorch", "params": {"architecture": "unknown"}}
        )


def test_tabm_identity_is_declared() -> None:
    assert tabular_dl.TABM_RUNNER_VERSION == PINNED_TABM_RUNNER
    assert tabular_dl.TABM_STATE_VERSION == PINNED_TABM_STATE
    assert tabular_dl._tabm_source_identity() == {
        "tabm_runner": 2,
        "tabm_state": 2,
    }


# `sae` 的版本号是 2 而非 1：`run_sae_fold_with_library` 遗漏了 `batch_size`，库在缺少该值时会把整个面板作为一个批次，因此修复前的拟合结果来自不同的计算。版本号声明在 `case_studies/utils/latent_factors/versions.py` 中，使用已解析规格的注册流程和旧版注册流程都会读取这个文件。这项测试锁定两条流程所声明的版本号。
PINNED_LATENT_MODELS = {"pca": 1, "ipca": 1, "cae": 1, "sae": 2, "sdf": 1}


@pytest.mark.parametrize("model", ["pca", "ipca", "cae", "sae", "sdf"])
def test_latent_identity_is_declared_and_model_scoped(model: str) -> None:
    assert latent_adapter.LATENT_ADAPTER_VERSION == PINNED_LATENT_ADAPTER
    version = PINNED_LATENT_MODELS[model]
    assert latent_adapter._source_identity(model) == {
        "latent_adapter": 1,
        "latent_model": f"{model}/v{version}",
    }


def test_causal_identity_is_declared() -> None:
    assert causal.CAUSAL_RUNNER_VERSION == PINNED_CAUSAL_RUNNER
    assert causal._causal_source_identity() == {"causal_runner": 2}


@pytest.mark.parametrize(
    "identity",
    [
        lambda: deep_learning._sequence_source_identity(
            {"library": "pytorch", "params": {"architecture": "nlinear"}}
        ),
        tabular_dl._tabm_source_identity,
        lambda: latent_adapter._source_identity("pca"),
        causal._causal_source_identity,
    ],
)
def test_a_declared_version_change_moves_the_training_hash(identity) -> None:
    original = identity()
    changed = deepcopy(original)
    first = next(iter(changed))
    changed[first] = int(changed[first]) + 1

    assert training_hash_from_spec(_training_spec(original)) != training_hash_from_spec(
        _training_spec(changed)
    )


def test_active_source_identities_contain_no_file_digests() -> None:
    identities = [
        deep_learning._sequence_source_identity(
            {"library": "pytorch", "params": {"architecture": "nlinear"}}
        ),
        tabular_dl._tabm_source_identity(),
        latent_adapter._source_identity("pca"),
        causal._causal_source_identity(),
    ]
    assert not any(
        isinstance(value, str) and len(value) == 64
        for identity in identities
        for value in identity.values()
    )
