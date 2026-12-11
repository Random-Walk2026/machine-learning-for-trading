import numpy as np
import polars as pl
import pytest

from case_studies.utils.model_analysis import (
    best_model_per_family_fast,
    load_daily_metrics_series,
    load_fold_metrics_from_registry,
    load_gbm_feature_importance,
    load_metrics_from_registry,
    load_predictions,
    prediction_correlation_matrix,
)
from case_studies.utils.model_viz import _sorted_fold_columns
from case_studies.utils.registry import (
    register_fold_metrics,
    register_prediction_set,
    register_training_run,
)


def test_best_model_per_family_uses_daily_cross_sectional_ic() -> None:
    metrics = pl.DataFrame(
        {
            "family": ["linear", "linear", "gbm"],
            "config_name": ["pooled_leader", "daily_leader", "gbm_daily"],
            "ic_mean": [0.30, 0.10, 0.20],
            "ic_mean_daily": [0.05, 0.15, 0.12],
            "ic_n_days": [500, 500, 500],
        }
    )

    selected = best_model_per_family_fast(metrics)

    assert selected.filter(pl.col("family") == "linear")["config_name"].item() == "daily_leader"


def test_best_model_per_family_rejects_a_partially_covered_representative() -> None:
    # 中文说明
    # 短窗口的得分更高，但它不能代表整个模型族。
    """A short window scores higher and must not represent the family."""
    metrics = pl.DataFrame(
        {
            "family": ["gbm", "gbm"],
            "config_name": ["short_window", "full_window"],
            "ic_mean_daily": [0.40, 0.12],
            "ic_n_days": [40, 500],
        }
    )

    selected = best_model_per_family_fast(metrics)

    assert selected.height == 1
    assert selected["config_name"].item() == "full_window"
    # 如果没有覆盖期条件，仅按得分就会选中只覆盖 40 天的那一行。
    assert (
        best_model_per_family_fast(metrics, require_full_coverage=False)["config_name"].item()
        == "short_window"
    )


def test_best_model_per_family_compares_coverage_within_a_label() -> None:
    # 中文说明
    # 即使不同标签的历史长度不同，每个标签内部的覆盖期仍可相互比较。
    """Labels with different histories stay comparable within themselves."""
    metrics = pl.DataFrame(
        {
            "family": ["gbm", "gbm", "gbm", "gbm"],
            "label": ["fwd_ret_1d", "fwd_ret_1d", "fwd_ret_60d", "fwd_ret_60d"],
            "config_name": ["short_1d", "full_1d", "short_60d", "full_60d"],
            "ic_mean_daily": [0.40, 0.12, 0.50, 0.09],
            "ic_n_days": [40, 500, 30, 120],
        }
    )

    eligible = best_model_per_family_fast(metrics, require_full_coverage=True)

    # 每个模型族返回一行，该行选自完整覆盖自身标签历史的候选记录，
    # 而不以历史较长的标签为准。
    assert eligible["config_name"].item() in {"full_1d", "full_60d"}


def test_best_model_per_family_refuses_to_drop_a_family_with_no_coverage() -> None:
    # 中文说明
    # 如果某个模型族的覆盖天数全部为空，就必须停止比较，不能悄然略过该模型族。
    """A family whose coverage is all null must stop the comparison, not vanish."""
    metrics = pl.DataFrame(
        {
            "family": ["gbm", "gbm", "linear"],
            "config_name": ["full", "short", "uncounted"],
            "ic_mean_daily": [0.10, 0.40, 0.90],
            "ic_n_days": [500, 40, None],
        }
    )

    with pytest.raises(ValueError, match="linear"):
        best_model_per_family_fast(metrics)


def test_best_model_per_family_names_the_label_whose_coverage_is_missing() -> None:
    # 中文说明
    # 同一模型族可能在一个标签下保留下来，在另一个标签下却消失，因此要逐组检查。
    """A family survives on one label while another vanishes; check at group level."""
    metrics = pl.DataFrame(
        {
            "family": ["gbm", "gbm"],
            "label": ["fwd_ret_1d", "fwd_ret_60d"],
            "config_name": ["backfilled", "uncounted"],
            "ic_mean_daily": [0.10, 0.90],
            "ic_n_days": [500, None],
        }
    )

    with pytest.raises(ValueError, match="gbm/fwd_ret_60d"):
        best_model_per_family_fast(metrics)


def test_best_model_per_family_refuses_to_compare_without_a_coverage_column() -> None:
    metrics = pl.DataFrame(
        {
            "family": ["gbm"],
            "config_name": ["only"],
            "ic_mean_daily": [0.1],
        }
    )

    with pytest.raises(ValueError, match="ic_n_days"):
        best_model_per_family_fast(metrics)


def test_best_model_per_family_breaks_exact_ties_deterministically() -> None:
    # 中文说明
    # 得分相同时，不能由行的先后顺序决定选取结果。
    """Identical scores must not resolve on row order."""
    rows = {
        "family": ["gbm", "gbm"],
        "config_name": ["b_config", "a_config"],
        "prediction_hash": ["bbb", "aaa"],
        "ic_mean_daily": [0.2, 0.2],
        "ic_n_days": [500, 500],
    }
    forward = best_model_per_family_fast(pl.DataFrame(rows))
    reversed_rows = {k: list(reversed(v)) for k, v in rows.items()}
    backward = best_model_per_family_fast(pl.DataFrame(reversed_rows))

    assert forward["prediction_hash"].item() == "aaa"
    assert backward["prediction_hash"].item() == "aaa"


def test_registry_loader_exposes_daily_ic_as_selection_metric(tmp_path, monkeypatch) -> None:
    for config_name, fold_ic, daily_ic in (
        ("fold_winner", 0.30, 0.05),
        ("daily_winner", 0.10, 0.15),
    ):
        training_hash = register_training_run(
            "test",
            {
                "family": "latent_factors",
                "label": "fwd_ret_5d",
                "config_name": config_name,
                "params": {},
                "seed": 42,
            },
            case_dir=tmp_path,
        )
        register_prediction_set(
            "test",
            training_hash,
            checkpoint_value=1,
            split="validation",
            metrics={"ic_mean": fold_ic, "ic_mean_daily": daily_ic, "ic_std": 0.01},
            case_dir=tmp_path,
        )

    monkeypatch.setattr("case_studies.utils.model_analysis.get_case_study_dir", lambda _: tmp_path)
    metrics = load_metrics_from_registry("test", families=["latent_factors"])

    assert metrics["config_name"].to_list() == ["daily_winner", "fold_winner"]
    assert metrics["ic_mean"].to_list() == [0.15, 0.05]


def test_registry_loaders_preserve_exact_prediction_identity(tmp_path, monkeypatch) -> None:
    prediction_hashes = []
    for variant, daily_ic in (("old_input", 0.20), ("current_input", 0.10)):
        training_hash = register_training_run(
            "test",
            {
                "family": "deep_learning",
                "label": "fwd_ret_5d",
                "config_name": "same_display_config",
                "params": {"input_lineage": variant},
                "seed": 42,
            },
            case_dir=tmp_path,
        )
        prediction_hashes.append(
            register_prediction_set(
                "test",
                training_hash,
                checkpoint_value=5,
                checkpoint_kind="epoch",
                split="validation",
                predictions=pl.DataFrame(
                    {
                        "timestamp": ["2020-01-01"] * 5 + ["2020-01-02"] * 5,
                        "symbol": ["A", "B", "C", "D", "E"] * 2,
                        "y_true": list(range(5)) * 2,
                        "y_score": [daily_ic + rank for rank in range(5)] * 2,
                    }
                ),
                metrics={"ic_mean": daily_ic, "ic_mean_daily": daily_ic, "ic_std": 0.01},
                case_dir=tmp_path,
            )
        )
        register_fold_metrics(
            "test",
            prediction_hashes[-1],
            {0: {"ic": daily_ic}, 1: {"ic": daily_ic}},
            case_dir=tmp_path,
        )

    monkeypatch.setattr("case_studies.utils.model_analysis.get_case_study_dir", lambda _: tmp_path)
    metrics = load_metrics_from_registry("test", families=["deep_learning"])
    folds = load_fold_metrics_from_registry("test", families=["deep_learning"])
    exact = load_predictions("test", prediction_hash=prediction_hashes[1])

    assert metrics.height == 2
    assert set(metrics["prediction_hash"].to_list()) == set(prediction_hashes)
    assert metrics["ic_mean"].to_list() == [0.20, 0.10]
    assert set(folds["prediction_hash"].to_list()) == set(prediction_hashes)
    assert exact["prediction_hash"].unique().to_list() == [prediction_hashes[1]]


def test_daily_metrics_series_computes_missing_derived_artifact(tmp_path, monkeypatch) -> None:
    predictions = pl.DataFrame(
        {
            "timestamp": ["2026-01-02 09:30"] * 5 + ["2026-01-02 10:00"] * 5,
            "symbol": ["A", "B", "C", "D", "E"] * 2,
            "fold_id": [0] * 10,
            "y_true": list(range(5)) * 2,
            "y_score": list(range(5)) + list(reversed(range(5))),
        }
    ).with_columns(pl.col("timestamp").str.to_datetime())
    monkeypatch.setattr("case_studies.utils.model_analysis.get_case_study_dir", lambda _: tmp_path)
    monkeypatch.setattr(
        "case_studies.utils.model_analysis.load_predictions",
        lambda *_args, **_kwargs: predictions,
    )

    result = load_daily_metrics_series("test", "prediction-a").sort("date")

    assert result["date"].n_unique() == 2
    assert result["ic"].to_list() == [1.0, -1.0]


def test_prediction_correlation_averages_daily_cross_sectional_spearman() -> None:
    rows = []
    scores = {
        "2020-01-02": ([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]),
        "2020-01-03": ([100.0, 200.0, 300.0], [3.0, 2.0, 1.0]),
    }
    for timestamp, (left, right) in scores.items():
        for family, values in (("left", left), ("right", right)):
            rows.extend(
                {
                    "timestamp": timestamp,
                    "symbol": symbol,
                    "family": family,
                    "config_name": "model",
                    "checkpoint_value": 1,
                    "y_score": value,
                }
                for symbol, value in zip(["A", "B", "C"], values, strict=True)
            )
    predictions = pl.DataFrame(rows).with_columns(pl.col("timestamp").str.to_date())
    models = [
        {"family": "left", "config_name": "model", "checkpoint": 1},
        {"family": "right", "config_name": "model", "checkpoint": 1},
    ]

    matrix, labels = prediction_correlation_matrix(predictions, models=models)

    assert labels == ["left/model", "right/model"]
    assert np.isclose(matrix[0, 1], 0.0, atol=1e-12)


def test_fold_columns_are_sorted_numerically() -> None:
    assert _sorted_fold_columns(["10", "2", "1", "0"]) == ["0", "1", "2", "10"]


def _write_booster(booster_dir, fold: int) -> None:
    import lightgbm as lgb

    booster_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(fold)
    x = rng.normal(size=(200, 2))
    y = 3.0 * x[:, 0] + 0.1 * x[:, 1] + rng.normal(scale=0.01, size=200)
    model = lgb.LGBMRegressor(n_estimators=5, num_leaves=4, min_child_samples=5, verbose=-1)
    model.fit(x, y, feature_name=["strong", "weak"])
    model.booster_.save_model(str(booster_dir / f"fold_{fold}.txt"))


def _write_dead_booster(booster_dir, fold: int) -> None:
    # 中文说明
    # 这一折的提升模型不做任何分裂，目标值恒定时就会出现这种情况。
    #
    # 此时每个特征的增益都是 0.0，因此加载器按折归一化时会出现
    # 零除以零。这是构造排名规则必须能处理的 NaN 的唯一方式，
    # 真实数据折也会出现这种情况：折内目标值的方差为零，
    # 或 `min_child_samples` 大于该折的行数。
    """A fold whose booster makes no split, which is what a constant target produces.

    Every feature then carries gain 0.0, so the loader's per-fold normalisation divides
    zero by zero. This is the only way to build the NaN the ranking rule has to survive,
    and it is a state a real fold reaches - a target with no variance inside the fold,
    or `min_child_samples` above the fold's row count.
    """
    import lightgbm as lgb

    booster_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(100 + fold)
    x = rng.normal(size=(200, 2))
    y = np.full(200, 3.0)
    model = lgb.LGBMRegressor(n_estimators=5, num_leaves=4, min_child_samples=5, verbose=-1)
    model.fit(x, y, feature_name=["strong", "weak"])
    assert model.booster_.feature_importance("split").sum() == 0, "fixture must make no split"
    model.booster_.save_model(str(booster_dir / f"fold_{fold}.txt"))


def _register_gbm(tmp_path, config_name: str) -> str:
    return register_training_run(
        "test",
        {
            "family": "gbm",
            "label": "fwd_ret_5d",
            "config_name": config_name,
            "params": {},
            "seed": 42,
        },
        case_dir=tmp_path,
    )


def test_gbm_importance_reads_the_boosters_the_training_stage_writes(tmp_path, monkeypatch) -> None:
    # 中文说明
    # 提升模型存放在每次运行自己的 `models` 目录下。
    #
    # 加载器过去只在该目录旁边和再上一级的位置查找，因此每个案例
    # 都转而使用特征与预测值的相关性作为备用指标。尽管提升模型就保存在磁盘上，
    # 最终发布的却是这个较弱的指标。
    """Boosters live under the run's own `models` directory.

    The loader used to look only beside it and one level up, so every case study
    fell through to the feature-prediction correlation fallback and published the
    weaker instrument while the boosters sat on disk.
    """
    pytest.importorskip("lightgbm")
    training_hash = _register_gbm(tmp_path, "probe_config")
    booster_dir = tmp_path / "run_log" / "training" / training_hash / "models" / "boosters"
    _write_booster(booster_dir, fold=0)
    _write_booster(booster_dir, fold=1)
    monkeypatch.setattr("case_studies.utils.model_analysis.get_case_study_dir", lambda _: tmp_path)

    result = load_gbm_feature_importance("test", label="fwd_ret_5d", top_n=2)

    assert result is not None
    assert sorted(result["fold_id"].unique().to_list()) == [0, 1]
    assert result["config_name"].unique().to_list() == ["probe_config"]
    ordered = (
        result.group_by("feature")
        .agg(pl.col("importance_norm").mean())
        .sort("importance_norm", descending=True)["feature"]
        .to_list()
    )
    # 目标值主要由 "strong" 决定，"weak" 的系数仅为 0.1，因此在五棵各有四个叶节点的树中，
    # 提升模型从未用 "weak" 分裂。"strong" 有 15 次分裂，增益为 5402.9，"weak" 则有 0 次分裂，
    # 增益为 0.0。因此图中不显示 "weak"，下一个测试验证的正是这一点。
    # 本用例关注的是从哪个目录读取提升模型。
    assert ordered == ["strong"]


def test_a_feature_no_booster_split_on_is_not_charted(tmp_path, monkeypatch) -> None:
    # 中文说明
    # 加载器沿用第 12 章的排名规则，不直接截取原始排序结果。
    #
    # 当且仅当没有任何一棵树使用某个特征分裂时，该特征的增益为零。本测试就有一个这样的特征：
    # `_write_booster` 用五棵各有四个叶节点的树拟合 `3.0 * strong + 0.1 * weak`，因此
    # `weak` 在每一折的分裂次数都是 0，增益都是 0.0。加载器过去仍将它传给绘图程序，
    # 因为 `sort("mean_imp", descending=True).head(top_n)` 会让
    # 零增益特征与其他特征一起参与排名，而且 Polars 的排序不稳定。因此，即使反复加载同一组
    # 提升模型，并列为零的特征中究竟哪些会出现在图里，也会随之变化。
    """The loader shares Chapter 12's ranking rule rather than cutting on a raw sort.

    Gain is zero exactly when no tree split on the feature, and this fixture has one:
    `_write_booster` fits `3.0 * strong + 0.1 * weak` with five trees of four leaves, so
    `weak` takes 0 splits and 0.0 gain in every fold. The loader used to pass it to the
    figure anyway, because `sort("mean_imp", descending=True).head(top_n)` ranks a
    zero-gain feature like any other and polars' sort is not stable, so which members of
    the tied zero block were charted also moved between loads of the same boosters.
    """
    pytest.importorskip("lightgbm")
    training_hash = _register_gbm(tmp_path, "probe_config")
    booster_dir = tmp_path / "run_log" / "training" / training_hash / "models" / "boosters"
    _write_booster(booster_dir, fold=0)
    _write_booster(booster_dir, fold=1)
    monkeypatch.setattr("case_studies.utils.model_analysis.get_case_study_dir", lambda _: tmp_path)

    charted = load_gbm_feature_importance("test", label="fwd_ret_5d", top_n=2)["feature"]
    assert charted.unique().to_list() == ["strong"]

    # 规则的另一半要求每次加载都以同样的方式截取一组并列特征，这一点无法
    # 在这里验证，本测试也未作验证。去掉 `weak` 后，测试数据只剩一个特征，
    # 而 `top_n` 为 2，因此既没有需要打破的平局，截取边界也不会落在并列组内。
    # 即使循环重复测试，无论采用什么并列处理规则，甚至完全没有规则，都能通过。
    # 为触发这种情况而构造两个汇总增益恰好相等的真实提升模型，
    # 不如直接采用以下测试：
    # `tests/test_gbm_importance.py::test_a_tie_block_straddling_the_cut_is_resolved_the_same_way_every_time`。


def test_a_fold_that_made_no_split_is_dropped_rather_than_poisoning_the_others(
    tmp_path, monkeypatch
) -> None:
    # 中文说明
    # 不能让一个未发生分裂的数据折决定整张图的结果。
    #
    # 该折提升模型的所有特征增益都是 0.0，因此用折内最大增益归一化后，
    # 每个特征的结果都是 NaN。排名规则求均值时，NaN 会传播到结果中，
    # 而 Polars 对 `NaN > 0` 返回 True，并将 NaN 排在所有浮点数之上。因此，若不剔除该折，
    # 图中就会把按字母顺序排在最前面的 `top_n` 个特征名当作增益排名展示，
    # 而被排除的恰恰是树在分裂时唯一用过的特征 `strong`。加载器会
    # 汇总案例中的所有配置，因此它会剔除该折，用其余数据排名，
    # 而不会像 `insight_chapter` 的单配置加载器那样
    # 拒绝整次运行。
    """One dead fold must not decide the whole figure.

    Its booster has gain 0.0 everywhere, so normalising by the fold's own maximum gives
    NaN for every feature in it. NaN propagates through the mean the ranking rule takes,
    polars answers True to `NaN > 0` and sorts NaN above every float, so without the drop
    the chart becomes the alphabetically first `top_n` names presented as a gain ranking -
    and `strong`, the only feature any tree split on, is the one excluded. The loader
    pools every configuration in the case study, so it drops the fold and ranks the rest
    rather than refusing the run the way `insight_chapter`'s single-configuration loader
    does.
    """
    pytest.importorskip("lightgbm")
    training_hash = _register_gbm(tmp_path, "probe_config")
    booster_dir = tmp_path / "run_log" / "training" / training_hash / "models" / "boosters"
    _write_booster(booster_dir, fold=0)
    _write_dead_booster(booster_dir, fold=1)
    monkeypatch.setattr("case_studies.utils.model_analysis.get_case_study_dir", lambda _: tmp_path)

    result = load_gbm_feature_importance("test", label="fwd_ret_5d", top_n=2)

    assert result is not None
    assert not result["importance_norm"].is_nan().any()
    assert result["fold_id"].unique().to_list() == [0], "the dead fold contributes nothing"
    assert result["feature"].unique().to_list() == ["strong"]


def test_a_run_whose_every_fold_is_dead_returns_none(tmp_path, monkeypatch) -> None:
    # 中文说明
    # 返回 None，以免调用方把空数据框绘成一张没有任何条形的图。
    """Rather than an empty frame the caller would chart as a figure with no bars."""
    pytest.importorskip("lightgbm")
    training_hash = _register_gbm(tmp_path, "probe_config")
    booster_dir = tmp_path / "run_log" / "training" / training_hash / "models" / "boosters"
    _write_dead_booster(booster_dir, fold=0)
    monkeypatch.setattr("case_studies.utils.model_analysis.get_case_study_dir", lambda _: tmp_path)

    assert load_gbm_feature_importance("test", label="fwd_ret_5d", top_n=2) is None


def test_gbm_importance_still_reads_the_older_booster_layouts(tmp_path, monkeypatch) -> None:
    # 中文说明
    # 提升模型迁移存储位置之前写入的运行日志仍可正常使用。
    """Run logs written before boosters moved keep working."""
    pytest.importorskip("lightgbm")
    beside = _register_gbm(tmp_path, "beside_config")
    one_up = _register_gbm(tmp_path, "one_up_config")
    _write_booster(tmp_path / "run_log" / "training" / beside / "boosters", fold=0)
    _write_booster(tmp_path / "run_log" / "models" / one_up / "boosters", fold=0)
    monkeypatch.setattr("case_studies.utils.model_analysis.get_case_study_dir", lambda _: tmp_path)

    result = load_gbm_feature_importance("test", label="fwd_ret_5d", top_n=2)

    assert result is not None
    assert sorted(result["config_name"].unique().to_list()) == ["beside_config", "one_up_config"]


def test_gbm_importance_returns_none_when_no_booster_layout_is_present(
    tmp_path, monkeypatch
) -> None:
    # 中文说明
    # 已登记的运行记录存在，但对应的提升模型不存在，因此调用方会执行备用逻辑。
    #
    # 如果没有这项测试，即使加载器完全忽略文件系统，
    # 上面的两项测试也会通过。
    """The registered run exists but its boosters do not, so the caller's fallback runs.

    Without this the two tests above would pass against a loader that ignored the
    filesystem entirely.
    """
    pytest.importorskip("lightgbm")
    _register_gbm(tmp_path, "no_boosters")
    monkeypatch.setattr("case_studies.utils.model_analysis.get_case_study_dir", lambda _: tmp_path)

    assert load_gbm_feature_importance("test", label="fwd_ret_5d", top_n=2) is None
