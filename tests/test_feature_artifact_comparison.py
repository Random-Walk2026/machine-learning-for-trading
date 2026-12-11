# 中文说明
# 两个成员若用相同的文件拟合，比较时就应判定二者的拟合文件相同。
#
# `Result.protocol()` 从 `computation` 中读取 `feature_artifacts`。只要成员在某个未经调用方声明为可比的协议字段上取值不同，`CandidateSet.create` 就会拒绝该集合。七个生成方中，有六个使用 `mds.input_lineage["artifacts"]` 构造该字段，其形式为 `{role: {"sha256": <hex>, "size": <int>}}` 映射。潜因子适配器则使用 `case.input_data_spec["files"]`，即由 `{"role": ..., "sha256": "sha256:<hex>"}` 组成的列表。
#
# 两种写法表达的是同一件事。2026-09-07 在 `etfs` 注册表上核对了针对 `fwd_ret_21d` 的一次潜因子模型运行和一次线性模型运行：二者的三个角色相同，都是 financial、label、model_based，对应的三个 sha256 值也相同。区别在于，一种表示带有前缀但不含文件大小，另一种含有文件大小但没有前缀。尽管如此，跨这两个模型族的候选集仍因 `feature_artifacts` 字段而被拒绝。唯一的绕过方法是将该字段声明为可比，但这样一来，对于所有原本可以正常比较的成员，这项检查也都失效了。
"""Two members fitted on identical files compare as fitted on identical files.

`Result.protocol()` reads `feature_artifacts` out of `computation`, and `CandidateSet.create`
refuses any set whose members differ on a protocol field the caller did not declare comparable.
Six of the seven producers build that field from `mds.input_lineage["artifacts"]`, a mapping of
`{role: {"sha256": <hex>, "size": <int>}}`; the latent adapter builds it from
`case.input_data_spec["files"]`, a list of `{"role": ..., "sha256": "sha256:<hex>"}`.

They are the same statement in different words. Measured on the `etfs` registry 2026-09-07, one
latent-factor run and one linear run at `fwd_ret_21d`: the same three roles - financial, label,
model_based - carrying the same three sha256 values, one rendered with a prefix and no size and
the other with a size and no prefix. A candidate set spanning both families nonetheless refused
on `feature_artifacts`, and the only way past it was to declare that field comparable, which
silences the check for every member it could legitimately compare.

"""

from __future__ import annotations

import pytest

from case_studies.research.comparison import _comparable_protocol_value
from case_studies.research.results import normalized_feature_artifacts

FINANCIAL = "75e4fd36a901a3b74ac85a584051ca903f295c8ba3a363c1e865fa784e83d5e0"
LABEL = "e24ffc0f5d050f6cdb7f748d1a8d070af197d0631fec94c43c0f60dc3bdfdfc6"
MODEL_BASED = "ea4b1074a15d6d5bf4b8b49ff36171d52c9864f946c42737319c96455bd832b4"

# 两者均原样取自模块文档字符串中提到的那两次 etfs 运行。
STANDARD = {
    "financial": {"sha256": FINANCIAL, "size": 146686000},
    "label": {"sha256": LABEL, "size": 3817233},
    "model_based": {"sha256": MODEL_BASED, "size": 3790152},
}
LATENT = [
    {"role": "financial", "sha256": f"sha256:{FINANCIAL}"},
    {"role": "label", "sha256": f"sha256:{LABEL}"},
    {"role": "model_based", "sha256": f"sha256:{MODEL_BASED}"},
]


def test_the_two_producer_shapes_state_the_same_inputs() -> None:
    # 中文说明
    # 将核对结果写成断言：角色相同，内容相同，只是有两种表示形式。
    """The finding, as an assertion: same roles, same content, two renderings."""
    assert normalized_feature_artifacts(STANDARD) == normalized_feature_artifacts(LATENT)
    assert normalized_feature_artifacts(LATENT) == {
        "financial": FINANCIAL,
        "label": LABEL,
        "model_based": MODEL_BASED,
    }


def test_a_different_file_still_differs() -> None:
    # 中文说明
    # 对照测试。规范化表示形式时，不能把输入本身的变化也一并抹去。
    """The control. Normalizing the rendering must not normalize away a changed input."""
    moved = [
        {"role": "financial", "sha256": f"sha256:{FINANCIAL}"},
        {"role": "label", "sha256": f"sha256:{LABEL}"},
        {"role": "model_based", "sha256": "sha256:" + "0" * 64},
    ]
    assert normalized_feature_artifacts(STANDARD) != normalized_feature_artifacts(moved)


def test_a_missing_role_still_differs() -> None:
    # 中文说明
    # 成员在拟合时若未使用基于模型生成的制品，其协议就不同。
    """A member fitted without the model-based artifact is not the same protocol."""
    assert normalized_feature_artifacts(STANDARD) != normalized_feature_artifacts(LATENT[:2])


def test_an_unrecognized_shape_is_compared_exactly() -> None:
    # 中文说明
    # 不得将无法识别的表示形式归并为一个与任何输入都相等的值。
    """An unfamiliar rendering must not collapse to something that equals everything."""
    assert normalized_feature_artifacts("opaque") == "opaque"
    assert normalized_feature_artifacts(None) is None
    assert normalized_feature_artifacts(["a", "b"]) == ["a", "b"]


class TestOnlyFeatureArtifactsIsNormalized:
    # 中文说明
    # 其余协议字段仍按原值精确比较。
    """Every other protocol field is compared exactly, as it was."""

    def test_feature_artifacts_goes_through_the_normalizer(self) -> None:
        assert _comparable_protocol_value("feature_artifacts", LATENT) == (
            _comparable_protocol_value("feature_artifacts", STANDARD)
        )

    @pytest.mark.parametrize("field", ["label_artifact", "cv", "split", "execution_tier"])
    def test_other_fields_are_untouched(self, field: str) -> None:
        assert _comparable_protocol_value(field, STANDARD) == STANDARD
        assert _comparable_protocol_value(field, LATENT) == LATENT
        # 在其他字段中，同一内容的两种表示形式仍会被判为不同，因此这里的处理不会擅自放宽其他字段的比较条件。
        assert _comparable_protocol_value(field, STANDARD) != _comparable_protocol_value(
            field, LATENT
        )


# ---------------------------------------------------------------------------
# 这项处理所保证的端到端比较契约
# ---------------------------------------------------------------------------


def test_a_mixed_set_is_created_without_declaring_the_field_comparable(tmp_path) -> None:
    # 中文说明
    # 潜因子适配器所用数据格式造成的后果，以及它迫使调用方采用的变通办法。
    #
    # 此前，要构建跨这两个模型族的集合，唯一的办法是将 `feature_artifacts` 声明为可比。这样会对集合中的每个成员都停用该项检查，连原本可以比较输入的成员也不例外。不得同时将 `cv` 声明为可比，因为筛选依据是验证集回测的最高夏普比率，而只有 `cv` 字段会检查参与排名的两个数值是否是在相同的交叉验证折上测得的。
    """The consequence of the latent adapter's shape, and the workaround it forced.

    Before this, the only way to build a set spanning both families was to declare
    `feature_artifacts` comparable - which silences the check for every member in the set,
    including the ones whose inputs it could have compared. `cv` must not be declared
    alongside it, because since selection is best validation backtest Sharpe, `cv` is the only
    field checking that two ranked numbers were measured on the same folds.
    """
    import polars as pl

    from case_studies.research import CandidateSet
    from tests.test_research_registry import _predictions, _study, _training_spec

    study = _study(tmp_path)
    frame = _predictions()
    expected = frame.select("symbol", "timestamp", "fold_id")

    members = []
    for artifacts, config in ((STANDARD, "ridge_a"), (LATENT, "ridge_b")):
        training = study.results.register_training(
            _training_spec(feature_artifacts=artifacts, config_name=config)
        )
        members.append(
            study.results.publish_predictions(
                training,
                checkpoint_kind="final",
                checkpoint_value=None,
                split="validation",
                predictions=frame.with_columns(
                    (pl.col("y_score") + len(members) * 0.1).alias("y_score")
                ),
                expected_keys=expected,
            )
        )

    protocols = [member.protocol()["feature_artifacts"] for member in members]
    assert protocols[0] != protocols[1], "the two renderings must still be stored as written"

    candidate_set = CandidateSet.create(study, "mixed-families", members)
    assert set(candidate_set.members) == {member.hash for member in members}
    assert candidate_set.comparison_contract["comparable_fields"] == []

    # 比较时使用规范化形式，存储时保留原样。契约中的协议参与计算 `set_hash`，因此要保留成员实际写入的表示形式。如果改写它，五个包含候选集的案例研究中，全部 37 个候选集的键都会改变，却不会改变任何比较结果。
    assert candidate_set.comparison_contract["protocol"]["feature_artifacts"] in protocols


def test_a_set_whose_members_read_different_files_is_still_refused(tmp_path) -> None:
    # 中文说明
    # 对照测试：规范化表示形式不能让已经改变的输入通过检查。
    """The control: normalizing the rendering must not wave through a changed input."""
    import polars as pl
    import pytest as _pytest

    from case_studies.research import CandidateSet
    from tests.test_research_registry import _predictions, _study, _training_spec

    study = _study(tmp_path)
    frame = _predictions()
    expected = frame.select("symbol", "timestamp", "fold_id")
    moved = [{**item} for item in LATENT]
    moved[2] = {"role": "model_based", "sha256": "sha256:" + "0" * 64}

    members = []
    for artifacts, config in ((STANDARD, "ridge_a"), (moved, "ridge_b")):
        training = study.results.register_training(
            _training_spec(feature_artifacts=artifacts, config_name=config)
        )
        members.append(
            study.results.publish_predictions(
                training,
                checkpoint_kind="final",
                checkpoint_value=None,
                split="validation",
                predictions=frame.with_columns(
                    (pl.col("y_score") + len(members) * 0.1).alias("y_score")
                ),
                expected_keys=expected,
            )
        )

    with _pytest.raises(ValueError, match="feature_artifacts"):
        CandidateSet.create(study, "mixed-inputs", members)
