# 中文说明
# 序列模型和 TabM 的留出集钩子必须调用生成验证键的规则，不能自行重写这套规则。
#
# `validate_locked_expected_keys` 将规格中列明合格预测键的清单与生成该清单的规则进行比对。因此，如果钩子用自己复制的规则计算清单，生成的留出集就能成功注册并通过校验，错误却恰好出在没有检查覆盖的地方：校验结果和被校验的值源自同一个错误，自然会一致。
#
# 因此，下面检验结果是否相等的测试只是较弱的一部分。关键的另一部分会替换共享的键生成函数，让它返回一个明显不同的数据框，并要求钩子的结果随之改变。如果钩子自行重写了规则，它就会忽略这次替换，继续返回原本正确的结果，这正是本文件要捕获的缺陷。
#
# 之所以需要这些钩子，是因为 `sp500_options`。将该案例的标签缓冲期修正为按日历时间计算后，选中的配置从 `linear/lasso_f0.7` 变成了 `deep_learning/patchtst`。在此之前，还没有任何案例要求序列模型家族生成留出集预测。
"""The sequence and TabM holdout hooks must CALL the validation key rule, not restate it.

`validate_locked_expected_keys` compares a spec's eligibility manifest against the rule that
wrote it. So a hook that computes the manifest by its own copy of the rule produces a holdout
that registers, validates, and is wrong exactly where nothing looks - the check and the value
agree because they came from the same mistake.

The equality tests below are therefore the weaker half. The half that matters replaces the
shared key function with one returning a recognisably different frame and requires the hook's
answer to change with it: a hook that had restated the rule would ignore the replacement and
keep returning the right answer, which is the failure this file exists to catch.

`sp500_options` is why these hooks exist. Correcting its label buffer to calendar time moved
the selected configuration from `linear/lasso_f0.7` to `deep_learning/patchtst`, and until
then no case study had ever asked a sequence family for a holdout.
"""

from __future__ import annotations

from datetime import date, datetime
from types import SimpleNamespace
from typing import Any

import polars as pl
import pytest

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
    "calendar": None,
    "request": {"source": "case_study_holdout"},
}


def _dataset() -> pl.DataFrame:
    timestamps = pl.datetime_range(
        pl.datetime(2005, 1, 31), pl.datetime(2016, 12, 30), interval="1mo", eager=True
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
    mds = SimpleNamespace(
        dataset=_dataset(),
        date_col="timestamp",
        entity_cols=["symbol"],
        label_col="fwd_ret_1m",
        feature_names=["feature"],
        task_type="regression",
        class_values=[],
        eval_label_col=None,
        temporal_by_fold=None,
        # 这里使用空列表而非 None：传给 Darts 键构建器的始终是 `list(mds.temporal_keys)`，因此它在生产环境中绝不会收到 None。
        temporal_keys=[],
        temporal_feature_names=[],
        input_lineage={"artifacts": []},
    )
    monkeypatch.setattr("utils.modeling.load_modeling_dataset", lambda *a, **k: mds)
    monkeypatch.setattr(
        "case_studies.utils.cv_window.canonical_window",
        lambda *a, **k: (date(2016, 1, 29), date(2016, 12, 30)),
    )
    return SimpleNamespace(
        case_study="fixture_case_study",
        labels=SimpleNamespace(get=lambda name, **_: SimpleNamespace(name=name, digest="d")),
    )


def _sequence_spec(library: str = "pytorch", architecture: str = "patchtst") -> dict[str, Any]:
    return {
        "family": "deep_learning",
        "label": "fwd_ret_1m",
        "seed": 42,
        "config_name": "patchtst",
        "computation": {
            "cv": HOLDOUT_CV,
            "expected_prediction_keys": {
                "digest": "the_validation_digest",
                "n_rows": 48,
                "n_folds": 2,
            },
            "model": {
                "class": architecture,
                "implementation": library,
                "objective": "regression",
                "params": {
                    "architecture": architecture,
                    "lookback": 3,
                    "batch_size": 32,
                    "checkpoint_interval": 5,
                    "n_epochs": 10,
                },
            },
            "preprocessing": {"class": "fold_train_standardization", "calendar_id": "NYSE"},
        },
    }


def _tabm_spec() -> dict[str, Any]:
    return {
        "family": "tabular_dl",
        "label": "fwd_ret_1m",
        "computation": {
            "cv": HOLDOUT_CV,
            "expected_prediction_keys": {
                "digest": "the_validation_digest",
                "n_rows": 48,
                "n_folds": 2,
            },
            "model": {
                "class": "TabMModel",
                "implementation": "pytorch",
                "objective": "regression",
                "params": {},
            },
        },
    }


def _marker_frame() -> pl.DataFrame:
    # 中文说明
    # 实际推导不会返回这样的数据框，因此可通过其摘要识别来源。
    """A frame no real derivation would return, so its digest identifies its source."""
    return pl.DataFrame(
        {"symbol": ["Z"], "timestamp": [datetime(2016, 6, 30)], "fold": [2]},
        schema={"symbol": pl.String, "timestamp": pl.Datetime, "fold": pl.Int64},
    )


def test_the_sequence_hook_writes_a_one_fold_manifest(study: Any) -> None:
    from case_studies.utils import deep_learning

    spec = _sequence_spec()
    deep_learning.rekey_holdout_spec(study, spec, validation_spec={"computation": {"cv": {}}})

    manifest = spec["computation"]["expected_prediction_keys"]
    assert manifest["n_folds"] == 1
    assert manifest["digest"] != "the_validation_digest"
    assert manifest["n_rows"] > 0


def test_the_sequence_hook_takes_its_keys_from_sequence_validation_keys(
    study: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 中文说明
    # 替换规则后，钩子的返回结果必须随之改变。
    """Replace the rule and the hook's answer has to move with it."""
    from case_studies.utils import deep_learning

    marker = _marker_frame()
    monkeypatch.setattr(deep_learning, "sequence_validation_keys", lambda *a, **k: marker)

    spec = _sequence_spec()
    deep_learning.rekey_holdout_spec(study, spec, validation_spec={"computation": {"cv": {}}})

    from case_studies.utils.artifact_digest import value_digest

    assert spec["computation"]["expected_prediction_keys"] == {
        "digest": value_digest(marker, ("symbol", "timestamp", "fold")),
        "n_rows": 1,
        "n_folds": 1,
    }


def test_the_darts_branch_takes_its_keys_from_darts_validation_keys(
    study: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 中文说明
    # 即便随附的配置都未用到这个分支，它也必须遵循同一规则。
    """The branch no shipped configuration exercises is held to the same rule."""
    from case_studies.utils import darts_forecasting, deep_learning

    marker = _marker_frame()
    monkeypatch.setattr(darts_forecasting, "darts_validation_keys", lambda *a, **k: marker)

    spec = _sequence_spec(library="darts", architecture="tsmixer")
    deep_learning.rekey_holdout_spec(study, spec, validation_spec={"computation": {"cv": {}}})

    from case_studies.utils.artifact_digest import value_digest

    assert spec["computation"]["expected_prediction_keys"]["digest"] == value_digest(
        marker, ("symbol", "timestamp", "fold")
    )


def test_the_tabm_hook_takes_its_keys_from_tabm_expected_keys(
    study: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 中文说明
    # 即便还没有案例选用这个模型家族进行留出集评估，它也必须遵循同一规则。
    """The family no case study has selected for a holdout is held to the same rule."""
    from case_studies.utils import tabular_dl

    marker = _marker_frame()
    monkeypatch.setattr(tabular_dl, "_tabm_expected_keys", lambda *a, **k: marker)

    spec = _tabm_spec()
    tabular_dl.rekey_holdout_spec(study, spec, validation_spec={"computation": {"cv": {}}})

    from case_studies.utils.artifact_digest import value_digest

    assert spec["computation"]["expected_prediction_keys"] == {
        "digest": value_digest(marker, ("symbol", "timestamp", "fold")),
        "n_rows": 1,
        "n_folds": 1,
    }


def test_the_tabm_hook_rekeys_class_weights_from_the_function_that_wrote_them(
    study: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 中文说明
    # 分类任务的规格还有第二个以折为键的字段，它的键也必须随之更新。
    #
    # 如果 `task.imbalance.effective_class_weights_by_fold` 仍以验证折为键，`validate_locked_holdout_keying` 就会拒绝该规格。因此，若钩子只更新 `expected_prediction_keys` 的键，生成的规格虽可注册，却会在重建时失败。这些权重来自 `_tabm_class_weights_by_fold`，也就是原先写入验证折权重的函数。此处替换该函数，正是为了验证钩子确实从它取得权重，而没有自行重写同一规则。
    """A classification spec carries a second fold-keyed field, and it has to move too.

    `validate_locked_holdout_keying` refuses a spec whose
    `task.imbalance.effective_class_weights_by_fold` is still keyed to the validation folds, so
    a hook that re-keys only `expected_prediction_keys` produces a spec that registers and then
    fails at reconstruction. The weights come from `_tabm_class_weights_by_fold` - the function
    that wrote the validation ones - rather than from a second statement of the same rule, which
    is what this replaces it to prove.
    """
    from case_studies.utils import tabular_dl

    monkeypatch.setattr(tabular_dl, "_tabm_expected_keys", lambda *a, **k: _marker_frame())
    monkeypatch.setattr(tabular_dl, "_tabm_class_weights_by_fold", lambda *a, **k: {2: (0.25, 4.0)})

    spec = _tabm_spec()
    spec["computation"]["task"] = {
        "type": "classification",
        "imbalance": {
            "method": "balanced",
            "effective_class_weights_by_fold": {"0": [1.0, 1.0], "1": [2.0, 0.5]},
        },
    }
    tabular_dl.rekey_holdout_spec(study, spec, validation_spec={"computation": {"cv": {}}})

    assert spec["computation"]["task"]["imbalance"]["effective_class_weights_by_fold"] == {
        "2": [0.25, 4.0]
    }


def test_a_regression_spec_keeps_no_class_weights_to_rekey(
    study: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 中文说明
    # 在常见的回归任务中，不得给规格添加该模型家族从未写入的字段。
    """The common case must not acquire a field the family never wrote."""
    from case_studies.utils import tabular_dl

    monkeypatch.setattr(tabular_dl, "_tabm_expected_keys", lambda *a, **k: _marker_frame())

    spec = _tabm_spec()
    tabular_dl.rekey_holdout_spec(study, spec, validation_spec={"computation": {"cv": {}}})

    assert "task" not in spec["computation"]
