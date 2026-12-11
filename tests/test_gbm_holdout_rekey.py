# 中文说明
# 将 GBM 训练规格从按验证折索引改为按派生的留出集折索引。
#
# 缺少这一步，GBM 模型族就根本无法生成留出集预测：参与筛选排名的训练规格包含一份预测资格清单和一组参数，两者描述的都是验证折，而 `reconstruct_locked_request` 会先按留出集折核验这两项，核验通过后才构建请求。
"""Re-keying a GBM training spec from the validation folds to the derived holdout fold.

Without this the GBM family cannot produce a holdout prediction at all: the spec that
selection ranked carries an eligibility manifest and a parameter set describing the
validation folds, and `reconstruct_locked_request` checks both against the holdout fold
before it will build a request.
"""

from __future__ import annotations

from datetime import date
from types import SimpleNamespace
from typing import Any

import polars as pl
import pytest

from case_studies.utils import gbm

VALIDATION_CV = {
    "folds": [
        {
            "fold": "0",
            "train_start": "2005-01-31T00:00:00",
            "train_end": "2014-12-31T00:00:00",
            "val_start": "2015-01-30T00:00:00",
            "val_end": "2015-12-31T00:00:00",
        },
        {
            "fold": "1",
            "train_start": "2005-01-31T00:00:00",
            "train_end": "2013-12-31T00:00:00",
            "val_start": "2014-01-31T00:00:00",
            "val_end": "2014-12-31T00:00:00",
        },
    ],
    "identity": "validation_identity",
    "request": {"source": "case_study_default"},
}

HOLDOUT_CV = {
    "folds": [
        {
            "fold": "2",
            "train_start": "2005-01-31T00:00:00",
            "train_end": "2015-12-31T00:00:00",
            "val_start": "2016-01-29T00:00:00",
            "val_end": "2016-12-30T00:00:00",
        }
    ],
    "identity": "holdout_identity",
    "split": "holdout",
    "request": {"source": "case_study_holdout"},
}

BASE_PARAMS = {
    "objective": "regression",
    "num_leaves": 63,
    "learning_rate": 0.05,
    "verbosity": -1,
    "metric": "None",
}


def _dataset() -> pl.DataFrame:
    timestamps = pl.datetime_range(
        pl.datetime(2005, 1, 31),
        pl.datetime(2016, 12, 30),
        interval="1mo",
        eager=True,
    )
    return pl.DataFrame(
        {
            "timestamp": [t for t in timestamps for _ in ("A", "B")],
            "symbol": ["A", "B"] * len(timestamps),
            "feature": [0.1] * (2 * len(timestamps)),
            "fwd_ret_1m": [0.01, -0.01] * len(timestamps),
        }
    )


@pytest.fixture
def study(monkeypatch: pytest.MonkeyPatch) -> Any:
    dataset = _dataset()
    mds = SimpleNamespace(
        dataset=dataset,
        date_col="timestamp",
        entity_cols=["symbol"],
        label_col="fwd_ret_1m",
        feature_names=["feature"],
        task_type="regression",
        class_values=[],
        eval_label_col=None,
        temporal_by_fold=None,
        temporal_keys=None,
        temporal_feature_names=None,
    )
    monkeypatch.setattr("utils.modeling.load_modeling_dataset", lambda *a, **k: mds)
    # `locked_holdout_split` 由标准时间窗口限定。测试夹具中的案例没有 setup.yaml，因此在这里声明该窗口，避免测试在重新设键前就失败。
    monkeypatch.setattr(
        "case_studies.utils.cv_window.canonical_window",
        lambda *a, **k: (date(2016, 1, 29), date(2016, 12, 30)),
    )
    return SimpleNamespace(
        case_study="fixture_case_study",
        labels=SimpleNamespace(get=lambda name, **_: SimpleNamespace(name=name)),
    )


def _spec(params_by_fold: dict[str, dict[str, Any]], **model_extra: Any) -> dict[str, Any]:
    return {
        "label": "fwd_ret_1m",
        "computation": {
            "cv": HOLDOUT_CV,
            "expected_prediction_keys": {
                "digest": "the_validation_digest",
                "n_rows": 48,
                "n_folds": 2,
            },
            "model": {
                "class": "lightgbm.Booster",
                "implementation": "lightgbm",
                "effective_params_by_fold": params_by_fold,
                "huber_alpha_scale": None,
                "max_iterations": 500,
                **model_extra,
            },
        },
    }


def _validation_spec() -> dict[str, Any]:
    return {"computation": {"cv": VALIDATION_CV}}


def test_manifest_and_parameters_are_rekeyed_to_the_holdout_fold(study: Any) -> None:
    spec = _spec({"0": dict(BASE_PARAMS), "1": dict(BASE_PARAMS)})
    gbm.rekey_holdout_spec(study, spec, validation_spec=_validation_spec())

    computation = spec["computation"]
    manifest = computation["expected_prediction_keys"]
    assert manifest["n_folds"] == 1
    assert manifest["digest"] != "the_validation_digest"
    # 留出集窗口截至 2016-12-30，因此 12 月的月末日期落在窗口之外：2016 年的十二个月末日期中有十一个落在窗口内，每个日期对应两个代码。
    assert manifest["n_rows"] == 22
    assert computation["model"]["effective_params_by_fold"] == {"2": BASE_PARAMS}


def test_parameters_that_vary_for_no_known_reason_are_refused(study: Any) -> None:
    # 中文说明
    # 直接沿用某一折的参数值，会使实际评估的配置从未参与过排名。
    """Carrying one fold's values forward would evaluate a configuration nobody ranked."""
    spec = _spec({"0": dict(BASE_PARAMS), "1": {**BASE_PARAMS, "num_leaves": 31}})
    with pytest.raises(ValueError, match=r"differ across the recorded folds in \['num_leaves'\]"):
        gbm.rekey_holdout_spec(study, spec, validation_spec=_validation_spec())


def test_a_varying_huber_delta_needs_the_scale_that_derives_it(study: Any) -> None:
    # 中文说明
    # `alpha` 是唯一按折单独确定的参数，且只能根据已声明的缩放系数推导。
    #
    # 缺少缩放系数，就没有规则可用来得出留出集折的 delta，因此根本无法为训练规格重新设键。如果悄悄复用某个验证折的 delta，就会用错误的训练标签来确定 Huber 损失的转折阈值。
    """`alpha` is the one parameter resolved per fold, and only from a declared scale.

    Without the scale there is no rule that produces the holdout fold's delta, so the spec
    cannot be re-keyed at all - and silently reusing a validation fold's delta would size the
    Huber transition against the wrong training labels.
    """
    varying = {
        "0": {**BASE_PARAMS, "objective": "huber", "alpha": 0.031},
        "1": {**BASE_PARAMS, "objective": "huber", "alpha": 0.029},
    }
    with pytest.raises(ValueError, match="no huber_alpha_scale"):
        gbm.rekey_holdout_spec(study, _spec(varying), validation_spec=_validation_spec())


def test_parameters_keyed_to_folds_the_validation_cv_never_declared_are_refused(
    study: Any,
) -> None:
    # 中文说明
    # 已经重新设过键的训练规格，不得再根据其自身的输出重新设键。
    """A spec already re-keyed once must not be re-keyed again from its own output."""
    spec = _spec({"7": dict(BASE_PARAMS)})
    with pytest.raises(ValueError, match=r"records parameters for folds \['7'\]"):
        gbm.rekey_holdout_spec(study, spec, validation_spec=_validation_spec())


def test_the_huber_delta_is_rederived_from_the_holdout_folds_own_labels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 中文说明
    # `alpha` 是训练标签的标准差乘以缩放系数所得的值，因此会随折变化。
    #
    # 计算时通过 `training_labels_for_split` 读取训练标签，请求规划器也是根据同样选出的标签推导阈值。如果改在准备各折数据时读取标签，标签就会被转换为 LightGBM 使用的 float32，而 delta 要量化到十二位有效数字，远超 float32 的有效精度。因此，两条路径会根据完全相同的标签得出不同的 alpha，使同一份已声明的配置产生两个训练标识。下面的标签就是这种情况：以 float32 计算其标准差，量化后的结果完全不同。
    """`alpha` is a scaled standard deviation of the training labels, so it moves per fold.

    It is read through `training_labels_for_split`, the same selection the request planner
    derives its own thresholds from. Reading the labels through fold preparation instead
    would cast them to LightGBM's float32, and the delta is quantized to twelve significant
    digits - far past where float32 stops carrying information - so the two paths resolve
    different alphas from identical labels and give one declared configuration two
    training identities. The labels below are the case: their float32 standard deviation
    quantizes to something else entirely.
    """
    import numpy as np

    from case_studies.utils.derived_params import quantize_derived

    timestamps = pl.datetime_range(
        pl.datetime(2005, 1, 31), pl.datetime(2016, 12, 30), interval="1mo", eager=True
    )
    rng = np.random.default_rng(0)
    values = rng.normal(0.0, 0.03, size=2 * len(timestamps))
    dataset = pl.DataFrame(
        {
            "timestamp": [t for t in timestamps for _ in ("A", "B")],
            "symbol": ["A", "B"] * len(timestamps),
            "feature": [0.1] * (2 * len(timestamps)),
            "fwd_ret_1m": values,
        }
    )
    mds = SimpleNamespace(
        dataset=dataset,
        date_col="timestamp",
        entity_cols=["symbol"],
        label_col="fwd_ret_1m",
        feature_names=["feature"],
        task_type="regression",
        class_values=[],
        eval_label_col=None,
        temporal_by_fold=None,
        temporal_keys=None,
        temporal_feature_names=None,
    )
    monkeypatch.setattr("utils.modeling.load_modeling_dataset", lambda *a, **k: mds)
    monkeypatch.setattr(
        "case_studies.utils.cv_window.canonical_window",
        lambda *a, **k: (date(2016, 1, 29), date(2016, 12, 30)),
    )
    study = SimpleNamespace(
        case_study="fixture_case_study",
        labels=SimpleNamespace(get=lambda name, **_: SimpleNamespace(name=name)),
    )

    huber = {**BASE_PARAMS, "objective": "huber"}
    spec = _spec(
        {"0": {**huber, "alpha": 0.031}, "1": {**huber, "alpha": 0.029}},
        huber_alpha_scale=1.0,
    )
    gbm.rekey_holdout_spec(study, spec, validation_spec=_validation_spec())

    train = dataset.filter(pl.col("timestamp") <= pl.datetime(2015, 12, 31))
    expected = quantize_derived(float(np.nanstd(train["fwd_ret_1m"].to_numpy())))
    resolved = spec["computation"]["model"]["effective_params_by_fold"]["2"]["alpha"]
    assert resolved == expected
    float32_delta = quantize_derived(
        float(np.nanstd(train["fwd_ret_1m"].to_numpy().astype(np.float32)))
    )
    assert resolved != float32_delta, "the two paths must be distinguishable here"


# --- 留出集检查数据覆盖情况，不要求折边界兼容 ------------------------
#
# `#676` 为 GBM 模型族添加了重新设键的钩子，上面的用例覆盖的就是这个钩子。这项改动没有改变锁定请求的重建流程对阶段 04 按折生成的产物所做的检查。该流程检查的仍是兼容性，即产物是否声明了一个边界与当前折一致的折。对于留出集，产物不可能满足这一条件。留出集折是在阶段 04 运行后才推导出来的，而重建产物以声明这个折，就会改变筛选时所依据的 sha256。因此，凡是以 GBM 为载体且使用按折生成的模型特征的案例，都会拒绝在自己的留出集折上重新拟合，并报错“custom CV is incompatible with fold-scoped temporal features”。这一问题已在 etfs 案例中实测，该案例的载体是 `gbm/default_mae`。
#
# `latent_factors/adapter.py` 在这里已经走数据覆盖检查分支。本测试根据重建流程实际调用的函数，断言 GBM 路径也走这个分支。函数本身的行为已由 `test_holdout_cv_derivation.py` 测试，此处不再重复。


class _Reached(Exception):
    # 中文说明
    # 由替代检查函数的桩抛出，使测试在目标调用处结束。
    """Raised by the stubbed check, so the test ends at the call it is about."""


def _fold_scoped_mds(dataset: pl.DataFrame) -> Any:
    return SimpleNamespace(
        dataset=dataset,
        date_col="timestamp",
        entity_cols=["symbol"],
        label_col="fwd_ret_1m",
        feature_names=["feature"],
        task_type="regression",
        class_values=[],
        eval_label_col=None,
        temporal_by_fold=dataset.select("timestamp", "symbol"),
        temporal_keys=["symbol"],
        temporal_feature_names=["temporal_feature"],
        # 保留此属性，是为了在撤销修复后让测试因下方的断言而失败，而非因属性缺失而失败。产物声明了验证折，却没有声明派生的留出集折，这正是缺陷所在。
        temporal_artifact_splits=VALIDATION_CV["folds"],
    )


def test_the_locked_gbm_holdout_asks_coverage_not_compatibility(
    study: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(
        "case_studies.research.cv.require_fold_scoped_temporal_compatibility",
        lambda *a, **k: calls.append("compatibility"),
    )
    monkeypatch.setattr(
        "case_studies.utils.gbm.require_fold_scoped_temporal_compatibility",
        lambda *a, **k: calls.append("compatibility"),
    )

    def _coverage(*_a: Any, **_k: Any) -> None:
        calls.append("coverage")
        raise _Reached

    monkeypatch.setattr(
        "case_studies.utils.gbm.require_fold_scoped_temporal_holdout_coverage", _coverage
    )
    mds = _fold_scoped_mds(_dataset())
    mds.input_lineage = {"artifacts": {"features": "feat_digest"}}
    monkeypatch.setattr("utils.modeling.load_modeling_dataset", lambda *a, **k: mds)
    label_ref = SimpleNamespace(
        name="fwd_ret_1m",
        digest="label_digest",
        definition=SimpleNamespace(continuous_eval_label=None),
    )

    # 这里复现了前置步骤，没有用桩替代：下列字段中的任何一项不符合要求，重建流程都会拒绝请求，因此要使用相同的辅助函数来构建这些字段，调用才能到达本测试所针对的分支。
    interval = 500
    schedule = [
        {"kind": "iteration", "value": value}
        for value in gbm.gbm_checkpoint_iterations(
            {"max_iterations": 500, "checkpoint_interval": interval}
        )
    ]
    spec = _spec({"2": dict(BASE_PARAMS)})
    spec["seed"] = gbm.RANDOM_SEED
    computation = spec["computation"]
    computation["sampling"] = {"train_sample_frac": 1.0, "max_symbols": 0}
    computation["checkpoint_schedule"] = schedule
    computation["label_artifact"] = {"digest": "label_digest", "name": "fwd_ret_1m"}
    computation["feature_artifacts"] = mds.input_lineage["artifacts"]
    computation["feature_names"] = ["feature"]
    computation["input_data_spec"] = mds.input_lineage
    computation["source_identity"] = gbm._gbm_source_identity()
    computation["runtime_identity"] = gbm._gbm_runtime_identity()
    computation["task"] = {"type": "regression", "class_values": [], "continuous_eval_label": None}

    writable_study = SimpleNamespace(
        case_study="fixture_case_study",
        require_writable=lambda: None,
        activate=lambda _tier: None,
        labels=SimpleNamespace(get=lambda name, **_: label_ref),
    )

    with pytest.raises(_Reached):
        gbm.reconstruct_locked_request(
            writable_study, spec, checkpoint_kind="iteration", checkpoint_value=500
        )

    assert calls == ["coverage"]
