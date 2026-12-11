# 中文说明
# 共享模型请求接口的行为约定。
#
# 在 `case_studies.research.configs` 出现前，三个案例各自实现了这些行为，彼此存在差异。其中两个版本遇到配置名拼错时会悄悄减少拟合的候选数，第一个测试针对这个问题。
"""Contracts for the shared model-request interface.

These are the behaviours three case studies had implemented differently in private copies before
`case_studies.research.configs` existed. Two of those copies fitted a smaller population without
complaining when a configuration name was mistyped, which is the first test here.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import polars as pl
import pytest
import yaml

from case_studies.research import (
    Study,
    declared_labels,
    load_model_configs,
    model_requests,
    narrows_declared_catalog,
    run_model_population,
    sweep_labels,
)


@pytest.fixture(scope="module")
def study() -> Study:
    return Study.open("etfs")


def test_unknown_configuration_name_raises(study: Study) -> None:
    # 中文说明
    # 配置名拼错时必须报错，防止无声缩减候选集合。
    """A mistyped configuration must fail, not silently shrink the population."""
    with pytest.raises(ValueError, match="not declared"):
        load_model_configs(
            study,
            "linear",
            labels=["fwd_ret_21d"],
            config_names=["ols", "ridge_a1e6"],
        )


def test_selection_returns_exactly_the_named_configurations(study: Study) -> None:
    selected = load_model_configs(
        study,
        "linear",
        labels=["fwd_ret_21d"],
        config_names=["ols", "ridge_a1000000.0"],
    )
    assert selected.get_column("config_name").to_list() == ["ols", "ridge_a1000000.0"]


def test_catalog_exposes_the_estimator_and_its_parameters(study: Study) -> None:
    # 中文说明
    # 读者能看到 Ridge(alpha=...)，了解预设背后的具体模型。
    """The reader sees Ridge(alpha=...), not an opaque preset name."""
    catalog = load_model_configs(study, "linear", labels=["fwd_ret_21d"])
    row = catalog.filter(pl.col("config_name") == "ridge_a1000000.0").row(0, named=True)
    assert row["model_class"] == "Ridge"
    assert row["params"] == "alpha=1000000.0"
    assert catalog.filter(pl.col("config_name") == "ols").row(0, named=True)["params"] == "defaults"


def test_labels_default_to_every_menu_declaring_the_family(study: Study) -> None:
    # 中文说明
    # 候选集合由训练菜单决定，避免在旁边另设常量。
    """The population follows the training menus rather than a constant beside them."""
    labels = declared_labels(study, "linear")
    assert set(labels) == {"fwd_ret_21d", "fwd_ret_5d"}
    everything = load_model_configs(study, "linear")
    assert set(everything.get_column("label").unique()) == set(labels)


def test_a_family_no_menu_declares_raises(study: Study) -> None:
    with pytest.raises(ValueError, match="declares"):
        declared_labels(study, "not_a_family")


def test_requests_carry_only_the_identity_columns(study: Study) -> None:
    # 中文说明
    # model_class 和 params 用于向读者展示；传给 study.model 会报错。
    """model_class and params are for the reader; passing them to study.model would raise."""
    catalog = load_model_configs(
        study,
        "linear",
        labels=["fwd_ret_21d"],
        config_names=["ols"],
    )
    (request,) = model_requests(study, catalog, execution_tier="canonical")
    assert (request.family, request.label, request.config_name) == ("linear", "fwd_ret_21d", "ols")


def test_population_refuses_to_mix_execution_tiers(study: Study) -> None:
    catalog = load_model_configs(
        study,
        "linear",
        labels=["fwd_ret_21d"],
        config_names=["ols", "ridge_a1000000.0"],
    )
    canonical = model_requests(study, catalog[:1], execution_tier="canonical")
    preview = model_requests(
        study,
        catalog[1:],
        execution_tier="preview",
        preview_reductions={"max_folds": 1},
    )
    with pytest.raises(ValueError, match="mix execution tiers"):
        run_model_population(study, [*canonical, *preview], population_name="mixed")


def test_a_preview_cannot_supersede_a_snapshot(study: Study) -> None:
    # 中文说明
    # 预览候选集合会随工作区一并丢弃，因此没有可供延续的谱系。
    """A preview population is discarded with its workspace, so it has no lineage to extend."""
    catalog = load_model_configs(study, "linear", labels=["fwd_ret_21d"], config_names=["ols"])
    preview = model_requests(
        study,
        catalog,
        execution_tier="preview",
        preview_reductions={"max_folds": 1},
    )
    with pytest.raises(ValueError, match="cannot supersede"):
        run_model_population(
            study, preview, population_name="linear-preview", supersedes="6f061b802c3f"
        )


@pytest.mark.parametrize(
    "case_study",
    [
        "cme_futures",
        "crypto_perps_funding",
        "etfs",
        "fx_pairs",
        "nasdaq100_microstructure",
        "sp500_equity_option_analytics",
        "sp500_options",
        "us_equities_panel",
        "us_firm_characteristics",
    ],
)
@pytest.mark.parametrize("family", ["linear", "gbm", "tabular_dl", "deep_learning"])
def test_declared_labels_never_leaves_the_sweep(case_study: str, family: str) -> None:
    # 中文说明
    # 扫描未拟合的标签不应传入拟合所有已声明标签的笔记本。
    #
    # `config/setup.yaml` 指定扫描的标签，训练菜单指定各标签要拟合什么。`sp500_options` 保留了四个固定跨度标签的完整菜单；它们由 `02_labels` 写给诊断笔记本，已由 `setup.yaml` 从扫描中移除。若仅从菜单推导默认项，将拟合 140 个而非 28 个线性配置，还会把四个范围外标签发布到 `12_backtest` 从中选择的集合中。
    """A label the sweep does not fit must not reach a notebook that fits every declared label.

    `config/setup.yaml` says which labels the sweep fits; a training menu says what to fit for a
    label. `sp500_options` keeps full menus for four fixed-horizon labels that `02_labels` writes
    for the diagnostic notebooks and that `setup.yaml` dropped from the sweep, so a menu-driven
    default would fit 140 linear configurations instead of 28 and publish four out-of-sweep
    labels into the population `12_backtest` selects over.
    """
    opened = Study.open(case_study)
    in_sweep = set(sweep_labels(opened))
    try:
        labels = declared_labels(opened, family)
    except ValueError:
        return  # 扫描中的标签均未声明该族，这是有效结果
    assert set(labels) <= in_sweep, (
        f"{case_study} {family}: declared_labels returned labels outside the sweep: "
        f"{sorted(set(labels) - in_sweep)}"
    )
    assert labels, f"{case_study} {family}: declared_labels returned nothing"


def test_sp500_options_fits_only_the_label_its_sweep_declares() -> None:
    # 中文说明
    # 将最初迫使我们引入这项规则的情形固定为测试，免得菜单编辑后问题悄然复发。
    """The case that forced the rule, pinned so a menu edit cannot quietly restore it."""
    opened = Study.open("sp500_options")
    assert sweep_labels(opened) == ("ret_to_expiry",)
    assert declared_labels(opened, "linear") == ("ret_to_expiry",)
    assert load_model_configs(opened, "linear").height == 28
    assert set(load_model_configs(opened, "gbm").get_column("label")) == {"ret_to_expiry"}


def test_narrows_declared_catalog_catches_an_equal_sized_other_population() -> None:
    # 中文说明
    # 正式目录与另一套目录可能行数相同。
    #
    # `sp500_options` 的四个扫描外菜单都恰好包含正式菜单的 28 种线性配置。只比较计数会让 `LABELS=["fwd_ret_5d"]` 通过，从而允许按正式集合名称发布完全不同的成员。
    """Row counts are not enough to tell the canonical catalog from a different one.

    `sp500_options` keeps four out-of-sweep menus with exactly the 28 linear configurations the
    canonical menu has, so a count comparison passes `LABELS=["fwd_ret_5d"]` through and lets a
    run publish an entirely different member set under the canonical population name.
    """
    opened = Study.open("sp500_options")
    complete = load_model_configs(opened, "linear")
    other = load_model_configs(opened, "linear", labels=["fwd_ret_5d"])
    assert other.height == complete.height, "the fixture for this test needs equal sizes"
    assert not narrows_declared_catalog(opened, "linear", complete)
    assert narrows_declared_catalog(opened, "linear", other)


def test_narrows_declared_catalog_catches_a_configuration_subset() -> None:
    opened = Study.open("etfs")
    complete = load_model_configs(opened, "linear")
    subset = load_model_configs(opened, "linear", config_names=["ols"])
    assert not narrows_declared_catalog(opened, "linear", complete)
    assert narrows_declared_catalog(opened, "linear", subset)


def test_the_catalog_follows_the_study_not_the_output_root(tmp_path, monkeypatch) -> None:
    # 中文说明
    # 在研究对象打开后才设置 ML4T_OUTPUT_DIR，不应改变它读取的菜单。
    #
    # 不指定工作区的 `Study.open(case_study)` 打开只读发布版本，并由 `activate()` 清除 ML4T_OUTPUT_DIR 标记。若后来重新设定该变量，例如自动使用的 `restore_output_root` 夹具在每项测试结束后恢复会话的预置根目录，原实现就会把 `load_model_configs` 重定向到该目录的 `<case_study>/config`。预置目录采用 `tests/preset_patches.py` 缩减后的菜单，每个参与扫描的族仅两个配置；因此模块级研究对象在首个测试读到完整目录，随后都只读到两行。通过 `study.root` 读取才能让答案由研究对象自身决定。
    """An ML4T_OUTPUT_DIR installed after the study was opened cannot change its menus.

    `Study.open(case_study)` with no workspace is a read-only release, and `activate()`
    clears ML4T_OUTPUT_DIR to say so. Anything that re-installs the variable afterwards -
    in the test corpus, the autouse `restore_output_root` fixture putting the session's
    seeded root back after each test - used to redirect `load_model_configs` at that root's
    `<case_study>/config`. The seeded root holds `tests/preset_patches.py`'s trimmed menus,
    two configurations per sweep family instead of the menu's full width, so a module-scoped
    study read the full catalog in the first test of a file and a two-row one in every test
    after it. Reading through `study.root` makes the answer a property of the study.
    """
    opened = Study.open("etfs")
    expected = load_model_configs(opened, "linear", labels=["fwd_ret_21d"])

    decoy = tmp_path / "decoy"
    shutil.copytree(
        Path(opened.root) / "config",
        decoy / "etfs" / "config",
    )
    shutil.copytree(Path(opened.root).parent / "config", decoy / "config")
    menu = decoy / "etfs" / "config" / "training" / "fwd_ret_21d.yaml"
    trimmed = yaml.safe_load(menu.read_text())
    trimmed["linear"] = trimmed["linear"][:2]
    menu.write_text(yaml.safe_dump(trimmed))
    assert len(trimmed["linear"]) < expected.height, "the decoy must be narrower than the menu"

    monkeypatch.setenv("ML4T_OUTPUT_DIR", str(decoy))
    after = load_model_configs(opened, "linear", labels=["fwd_ret_21d"])
    assert after.get_column("config_name").to_list() == expected.get_column("config_name").to_list()
