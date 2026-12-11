# 中文说明
# GBM 特征重要性加载器查找 LightGBM 提升模型的位置。
#
# 这里直接导入 `case_studies.utils.booster_paths`，不导入调用它的两个模块。为处理加载顺序引起的竞态条件，这两个模块都会在模块作用域内导入 lightgbm 和 torch，而 `test-unit` 两者都不安装。因此，在这里导入任一模块，都曾导致必须通过的作业在收集测试时失败。
"""Where the GBM importance loaders look for LightGBM boosters.

Imports `case_studies.utils.booster_paths` rather than the two modules that
call it. Both of those import lightgbm and torch at module scope for a load-
order race, and `test-unit` installs neither, so importing either one here
failed the required job at collection.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from case_studies.utils.booster_paths import BOOSTER_LAYOUTS, booster_dir


@pytest.mark.parametrize("parts", BOOSTER_LAYOUTS)
def test_every_declared_layout_is_found(tmp_path: Path, parts: tuple[str, ...]) -> None:
    # 中文说明
    # 表中每种目录布局都必须能定位到模型，这样新增的布局即使无效也不会被忽略。
    """Each layout in the table resolves, so adding one cannot silently do nothing."""
    t_hash = "abc123"
    target = tmp_path.joinpath("run_log", parts[0], t_hash, *parts[1:])
    target.mkdir(parents=True)
    (target / "fold_0.txt").write_text("")

    assert booster_dir(tmp_path, t_hash) == target


def test_the_current_trainer_layout_wins_over_an_older_one(tmp_path: Path) -> None:
    # 中文说明
    # 当一个案例同时包含两种目录布局时，加载器选用训练器当前写入的布局。
    #
    # 只有两种布局并存时，查找顺序才有影响，这正是迁移进行到一半时的情形。`nasdaq100_microstructure` 的全部 50 次 GBM 运行使用的都是 `run_log/training/{hash}/models/boosters`。
    """A case study holding both gets the one the trainer writes today.

    The order matters only where both exist, which is what a migration looks like
    half way through. `run_log/training/{hash}/models/boosters` is what
    `nasdaq100_microstructure` carries on all 50 of its gbm runs.
    """
    t_hash = "abc123"
    current = tmp_path / "run_log" / "training" / t_hash / "models" / "boosters"
    older = tmp_path / "run_log" / "training" / t_hash / "boosters"
    for d in (current, older):
        d.mkdir(parents=True)
        (d / "fold_0.txt").write_text("")

    assert booster_dir(tmp_path, t_hash) == current


def test_absent_boosters_return_none(tmp_path: Path) -> None:
    # 中文说明
    # 调用方将此状态解读为“该模型族不输出特征重要性”。
    #
    # 路径错误也会产生同一状态，所以上面的测试会核验布局表，而不直接假定它正确。在 `nasdaq100_microstructure` 中，50 次 GBM 运行都已保存提升模型，但加载器每次都返回 `None`。结果，`13_model_analysis` 用相关性这一备用指标绘制了特征图，正文描述的却是基于增益的特征重要性。
    """The state the caller reads as "this family emits no importances".

    It is also the state a wrong path produces, which is why the layout table is
    checked above rather than trusted: on `nasdaq100_microstructure` the loader
    returned `None` for every one of 50 gbm runs that had saved its boosters, and
    `13_model_analysis` drew its feature figure from the correlation fallback while
    its prose described gain-based importance.
    """
    (tmp_path / "run_log" / "training" / "abc123").mkdir(parents=True)

    assert booster_dir(tmp_path, "abc123") is None


def test_recurrence_counts_folds_not_rows(capsys, tmp_path, monkeypatch) -> None:
    # 中文说明
    # 一个特征即使在多种配置下都排进同一折的前五名，也不足以认定它是持续出现的特征。
    #
    # `importance_df` 为每个（配置、折、特征）组合保存一行。按行计数时，一折中得分最高的五条原始记录可能只是五种配置都选中了同一个特征。共有两折时，“出现的折数占比 >= 75%”的门槛是 1.5 折，于是仅在同一折中出现两种配置，就足以越过本应表示“在多数折中出现”的门槛。
    #
    # 这里，`one_fold_hog` 在第 0 折的全部三种配置下都排第一，在第 1 折却没有出现。`steady` 在两折中都排第二。只有 `steady` 是持续出现的特征。
    """A feature in one fold's top five, under many configs, is not persistent.

    `importance_df` carries one row per (config, fold, feature). Counting those rows
    let a fold's five highest raw rows be five configs agreeing on one feature, and
    with two folds the ">= 75% of folds" bar is 1.5 - so two configs inside a single
    fold cleared a threshold that is supposed to mean "in most folds".

    `one_fold_hog` here is top in fold 0 under all three configs and absent from fold
    1; `steady` is second in both folds. Only `steady` is persistent.
    """
    import matplotlib

    matplotlib.use("Agg")
    import polars as pl

    from case_studies.utils.model_viz import plot_feature_importance_heatmap

    rows = []
    for config in ("a", "b", "c"):
        rows += [
            {
                "config_name": config,
                "fold_id": 0,
                "feature": "one_fold_hog",
                "importance_norm": 1.0,
            },
            {"config_name": config, "fold_id": 0, "feature": "steady", "importance_norm": 0.9},
            {"config_name": config, "fold_id": 0, "feature": "filler0", "importance_norm": 0.1},
            {"config_name": config, "fold_id": 1, "feature": "steady", "importance_norm": 0.9},
            {"config_name": config, "fold_id": 1, "feature": "filler1", "importance_norm": 0.1},
        ]

    plot_feature_importance_heatmap(pl.DataFrame(rows), top_n=5)
    printed = capsys.readouterr().out

    assert "Persistent features" in printed, printed
    assert "steady" in printed, printed
    assert "one_fold_hog" not in printed, printed
