# 中文说明
# 每份配置目录都注明各配置拟合的模型。
#
# 在所有案例研究已发布的配置目录中，每一行 GBM 和 TabM 配置的 `model_class` 都是空白。25 个 LightGBM 预设中有 0 个声明了该字段，4 个 TabM 预设中也有 0 个，而 11 个岭回归预设中有 11 个都声明了它。`CATALOG_COLUMNS` 要求包含这一列，因此笔记本展示目录时，读者看到的是空字段。
#
# 每个预设声明的值，就是运行时记入 `computation.model.class` 的字符串。测试直接从运行器读取该值，避免在这里重复写一遍。这样，目录和注册表指向同一对象。如果运行器更改了记录的值，测试就会失败，直到预设也相应更新。
#
# 这些测试与 `test_research_configs.py` 分开存放，因为它们要从 `case_studies.utils.gbm` 和 `case_studies.utils.tabular_dl` 导入这些常量，而这两个模块在模块作用域就会用到 torch 和 lightgbm。该文件在 `test-unit` 中运行，其中两个库都没有安装。
"""Every configuration catalog names the model it fits.

`model_class` was blank on every GBM and every TabM row of every published catalog, in
every case study: 0 of 25 LightGBM presets and 0 of 4 TabM presets declared it, against
11 of 11 for ridge. `CATALOG_COLUMNS` asks for the column, so a notebook rendering the
catalog printed an empty field to the reader.

The value each preset declares is the string the run records as
`computation.model.class`, read off the runner rather than repeated here, so the catalog
and the registry name the same object and a change to what a runner records fails until
the presets follow it.

These live apart from `test_research_configs.py` because they import
`case_studies.utils.gbm` and `case_studies.utils.tabular_dl` for those constants, and both
reach torch and lightgbm at module scope. That file runs in `test-unit`, which has neither.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from case_studies.research import Study, load_model_configs

_GBM_CASE_STUDIES = (
    "cme_futures",
    "crypto_perps_funding",
    "etfs",
    "fx_pairs",
    "nasdaq100_microstructure",
    "sp500_equity_option_analytics",
    "sp500_options",
    "us_equities_panel",
    "us_firm_characteristics",
)
_TABULAR_DL_CASE_STUDIES = tuple(
    case_study for case_study in _GBM_CASE_STUDIES if case_study != "nasdaq100_microstructure"
)


@pytest.mark.parametrize("case_study", _GBM_CASE_STUDIES)
def test_every_gbm_configuration_names_the_model_the_run_records(case_study: str) -> None:
    # 中文说明
    # 目录和注册表必须指向同一对象。
    #
    # 在每个案例研究中，每一行 GBM 配置的 `model_class` 都是空白。因此，已发布的配置表显示的是空列，而对于表中描述的运行，`computation.model.class` 记录的却是 ``lightgbm.Booster``。直接从运行器读取常量，而不在这里重复写出字符串，才能让两者保持关联。如果运行器更改了记录的值，这项测试就会失败，直到预设也相应更新。
    """The catalog and the registry must name the same object.

    `model_class` was blank on every GBM row in every case study, so a published configuration
    table printed an empty column while `computation.model.class` recorded
    ``lightgbm.Booster`` for the run that table describes. Reading the constant off the runner
    rather than repeating the string here is what makes this couple: a change to what the
    runner records fails this until the presets follow it.
    """
    from case_studies.utils.gbm import GBM_MODEL_CLASS

    catalog = load_model_configs(Study.open(case_study), "gbm")
    assert catalog.height > 0
    assert catalog.get_column("model_class").to_list() == [GBM_MODEL_CLASS] * catalog.height


@pytest.mark.parametrize("case_study", _TABULAR_DL_CASE_STUDIES)
def test_every_tabm_configuration_names_the_model_the_run_records(case_study: str) -> None:
    from case_studies.utils.tabular_dl import TABM_MODEL_CLASS

    catalog = load_model_configs(Study.open(case_study), "tabular_dl")
    assert catalog.height > 0
    assert catalog.get_column("model_class").to_list() == [TABM_MODEL_CLASS] * catalog.height


def test_the_tabular_dl_family_fits_two_models_and_the_catalog_separates_them() -> None:
    # 中文说明
    # `model_class` 能区分 `tabular_dl` 内部的不同模型，因此修复办法是声明该字段，而不是删除这一列。
    #
    # `tabpfn` 属于同一模型族，但该预设使用另一种模型进行拟合。`_run_tabpfn_fold` 会构建一个 `TabPFNRegressor`，而 `_resolve_tabm_config` 在标准执行路径上拒绝该预设，正是因为它不是 TabM。目前没有训练菜单声明这个预设，因此这一列留空就掩盖了目录中其他字段都无法体现的差异。
    """`model_class` carries a real distinction inside `tabular_dl`, which is why declaring it
    is the fix and dropping the column is not.

    `tabpfn` is a preset in the same family fitted by a different model - `_run_tabpfn_fold`
    builds a `TabPFNRegressor`, and `_resolve_tabm_config` refuses it on the canonical path
    precisely because it is not TabM. No training menu declares it today, so a blank column
    hid a difference nothing else in the catalog shows.
    """
    from case_studies.utils.tabular_dl import TABM_MODEL_CLASS, TABPFN_MODEL_CLASS

    assert TABPFN_MODEL_CLASS != TABM_MODEL_CLASS
    preset_dir = Path(__file__).resolve().parents[1] / "case_studies" / "config" / "tabm"
    declared = {
        path.stem: (yaml.safe_load(path.read_text()) or {}).get("model_class")
        for path in sorted(preset_dir.glob("*.yaml"))
    }
    assert declared.pop("tabpfn") == TABPFN_MODEL_CLASS
    assert set(declared.values()) == {TABM_MODEL_CLASS}


def test_declaring_the_model_class_moves_no_training_identity() -> None:
    # 中文说明
    # 配置目录中的这一列向读者说明预设对应的模型。实际运行拟合了什么模型，不能以这一列为凭。
    #
    # `computation` 整体参与哈希计算，因此如果这个键进入其中，所有注册表中已登记的 GBM 和 TabM 运行都会获得新的标识，分别涉及 268 次和 54 次运行。两个运行器各自从预设中读取一组固定的字段，两组都不含 `model_class`，所以这 268 次和 54 次运行都保留原有标识。
    #
    # 这项测试要防范的是字段放错层级。即使取值正确，放错层级也会出问题。预设中 `params` 下的所有内容都会传给估计器：`gbm.py` 将 `dict(config["params"])` 直接传给 `lgb.train`，`tabular_dl.py` 则将其中的参数展开到 `computation.model.params` 中。因此，如果将 `model_class` 的声明下移一层，既会改变运行标识，也会把它作为未知参数传给 LightGBM。
    """A catalog column is a statement to the reader, not a declaration of what was fitted.

    `computation` is hashed whole, so a key that reached it would reprice every registered GBM
    and TabM row in every registry - 268 and 54 runs across the fleet. Both runners read a
    fixed set of fields off the preset, and `model_class` is on neither list, so the 268 and
    the 54 keep their identities.

    The failure mode this pins is the placement, not the value. Everything under a preset's
    `params` reaches the estimator - `gbm.py` takes `dict(config["params"])` straight to
    `lgb.train`, and `tabular_dl.py` spreads it into `computation.model.params` - so
    `model_class` declared one level lower would both change the identity and be handed to
    LightGBM as an unknown parameter.
    """
    from case_studies.utils.tabular_dl import _build_tabm_training_spec

    config_root = Path(__file__).resolve().parents[1] / "case_studies" / "config"
    presets = sorted((config_root / "lgb").glob("*.yaml")) + sorted(
        (config_root / "tabm").glob("*.yaml")
    )
    assert len(presets) == 29
    for path in presets:
        preset = yaml.safe_load(path.read_text())
        assert preset["model_class"], path
        assert "model_class" not in (preset.get("params") or {}), path

    def _spec(config: dict) -> dict:
        return _build_tabm_training_spec(
            config,
            label_col="fwd_ret_21d",
            n_folds=3,
            feature_names=["a", "b"],
            eval_label_col=None,
            task_type="regression",
            class_values=None,
            runtime_spec={"device": "cpu", "num_threads": 1, "seed": 42},
            seed=42,
        )

    declared = yaml.safe_load((config_root / "tabm" / "tabm_s.yaml").read_text())
    declared["config_name"] = "tabm_s"
    undeclared = {key: value for key, value in declared.items() if key != "model_class"}
    assert _spec(declared) == _spec(undeclared)
