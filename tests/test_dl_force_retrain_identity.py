# 中文说明
# 强制重新训练时，必须清除即将用于重新登记结果的训练哈希下的记录。
#
# ``run_dl_cv`` 为每个配置构建一次训练规格，将调用方的 ``identity_params`` 纳入其中，并以由此确定的标识登记结果。过去，它的 ``force_retrain`` 分支会自行重新构建规格，却漏掉 ``extra_params``，于是它要求 ``clear_prediction_sets`` 清除的哈希下从来没有登记过任何记录。
#
# 后续流程无法区分“什么都没清除”和“本来就没有东西需要清除”：``clear_prediction_sets`` 返回的是计数，返回零也很平常。因此，即使一次运行没有使任何过时的预测失效，只是在旧预测旁边登记了新结果，看起来也与清除旧预测后重新训练完全一样。
#
# 此前，这项测试以严格的 ``xfail`` 模式运行，修复要等到一批运行标识变更时再一并实施，以便共同承担重新拟合的成本。将训练设备纳入运行标识正是这样一次变更，因此该分支现在直接复用已经构建的规格，这项测试对此进行断言。
"""Forced retraining must clear the training hash it re-registers under.

``run_dl_cv`` builds each config's training spec once, folding in the caller's
``identity_params``, and registers results under that identity. Its
``force_retrain`` branch used to rebuild the spec on its own and omit
``extra_params``, so it asked ``clear_prediction_sets`` to remove a hash nothing
was ever registered under.

Nothing downstream distinguishes "cleared nothing" from "there was nothing to
clear": ``clear_prediction_sets`` returns a count, and a zero is unremarkable.
A run that invalidates none of its stale predictions and then registers
alongside them therefore looks exactly like a clean retrain.

This ran as a strict ``xfail`` while the fix waited on an identity batch to pay
for the refit. Putting the training device into the run identity is that batch,
so the branch now reuses the spec it already built and this asserts it.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

import case_studies.utils.registry as registry
from case_studies.utils import deep_learning

IDENTITY_PARAMS = {"feature_names": ["feature", "temporal_feature"]}


def _hash(spec: dict) -> str:
    return str(sorted(spec.items()))


def test_force_retrain_clears_the_hash_it_registers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built: list[dict] = []
    cleared: list[str] = []

    def build_spec(family, config_name, label, **kwargs):
        spec = {
            "family": family,
            "config_name": config_name,
            "label": label,
            "n_folds": kwargs.get("n_folds"),
            "n_epochs": kwargs.get("n_epochs"),
            "extra_params": str(kwargs.get("extra_params")),
        }
        built.append(spec)
        return spec

    def clear(_case_study, training_hash, *, split):
        cleared.append(training_hash)
        return {"prediction_sets": 0}

    monkeypatch.setattr(registry, "build_training_spec", build_spec)
    monkeypatch.setattr(registry, "training_hash_from_spec", _hash)
    monkeypatch.setattr(registry, "clear_prediction_sets", clear)

    config = {
        "family": "deep_learning",
        "config_name": "model",
        "n_epochs": 2,
        "params": {"architecture": "lstm", "lookback": 2},
    }
    # 无法在空面板数据上训练。程序会在解析测试夹具中的案例研究时抛出异常，而这一步在清除操作之后。下面的断言检查程序是否确实执行到了这一步，而不单凭出现异常就认定该分支已经执行。
    with pytest.raises(KeyError):
        deep_learning.run_dl_cv(
            pd.DataFrame(),
            [{"fold": 0}],
            configs=[config],
            n_features=len(IDENTITY_PARAMS["feature_names"]),
            feature_names=list(IDENTITY_PARAMS["feature_names"]),
            label_col="target",
            date_col="timestamp",
            entity_col="symbol",
            device="cpu",
            register=True,
            force_retrain=True,
            case_study="example",
            save_dir=tmp_path,
            identity_params=dict(IDENTITY_PARAMS),
        )

    identity_qualified = [_hash(spec) for spec in built if spec["extra_params"] != "None"]
    assert identity_qualified, (
        "the run never built a spec carrying identity_params, so it stopped before the code "
        f"under test; specs built: {built}"
    )
    assert cleared, (
        "force_retrain never called clear_prediction_sets, so it stopped before the code under "
        f"test; specs built: {built}"
    )
    assert cleared[0] in identity_qualified, (
        "forced retraining cleared a hash the run does not register under, so the stale "
        f"predictions survive it: cleared {cleared[0]!r}, registers under {identity_qualified!r}"
    )
