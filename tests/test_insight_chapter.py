# 中文说明
# 跨案例研究分析中各项诊断的行为测试。
"""Behavioral tests for cross-case-study insight diagnostics."""

from __future__ import annotations

import json

import polars as pl
import pytest

from case_studies.utils import insight_chapter
from case_studies.utils.conformal import (
    holdout_conformal_embargo_steps,
    walk_forward_conformal_coverage,
)


def test_compare_ic_uses_only_shared_intraday_timestamps() -> None:
    left = pl.DataFrame(
        {
            "date": ["2026-01-02 09:30", "2026-01-02 10:00", "2026-01-03 09:30"],
            "ic": [0.9, 0.2, 0.4],
        }
    ).with_columns(pl.col("date").str.to_datetime().cast(pl.Datetime("ms")))
    right = pl.DataFrame(
        {
            "date": ["2026-01-02 10:00", "2026-01-03 09:30", "2026-01-03 10:00"],
            "ic": [0.1, 0.3, -0.9],
        }
    ).with_columns(pl.col("date").str.to_datetime().cast(pl.Datetime("us")))

    result = insight_chapter.compare_ic_on_shared_timestamps(left, right)

    assert result == {
        "left_ic": pytest.approx(0.3),
        "right_ic": pytest.approx(0.2),
        "n_timestamps": 2,
    }


def _write_prediction_panel(
    prediction_dir, residuals: dict[str, list[float]], *, fold_ids: list[int] | None = None
):
    # 中文说明
    # 每个（日期，证券代码）组合占一行，`y_true - y_score` 的值恰好等于 `residuals` 指定的残差。
    """One row per (day, symbol), with `y_true - y_score` exactly as `residuals` says."""
    lengths = {len(values) for values in residuals.values()}
    assert len(lengths) == 1
    steps = lengths.pop()
    days = [f"2020-{1 + step // 28:02d}-{1 + step % 28:02d}" for step in range(steps)]
    scores = [float(step) / steps for step in range(steps)]
    folds = fold_ids or [1 if step < steps // 2 else 0 for step in range(steps)]
    pl.DataFrame(
        {
            "timestamp": [day for day in days for _ in residuals],
            "symbol": [symbol for _ in days for symbol in residuals],
            "y_true": [
                scores[step] + residuals[symbol][step]
                for step in range(steps)
                for symbol in residuals
            ],
            "y_score": [scores[step] for step in range(steps) for _ in residuals],
            "fold_id": [folds[step] for step in range(steps) for _ in residuals],
        }
    ).write_parquet(prediction_dir / "predictions.parquet")


def _selected(prediction_hash: str, spec: dict, *, label: str = "fwd_ret_5d") -> dict:
    return {
        "case_study": "probe",
        "family": "gbm",
        "config_name": "probe-config",
        "label": label,
        "prediction_hash": prediction_hash,
        "spec_json": json.dumps(spec),
    }


_TWO_FOLD_SPEC = {"computation": {"expected_prediction_keys": {"n_folds": 2}}}
_FOUR_FOLD_SPEC = {"computation": {"expected_prediction_keys": {"n_folds": 4}}}


def test_selected_prediction_conformal_coverage_measures_the_sizing_widths(
    tmp_path, monkeypatch
) -> None:
    # 中文说明
    # 本章报告的是 `conformal_weighted` 分配仓位时所用估计器的覆盖率。
    #
    # 测试在同一产物上用 `walk_forward_conformal_coverage` 的结果作对照，
    # 以确保两处衡量的是同一个量。过去，本章会另行运行一个估计器，
    # 将各证券的数据合并，固定使用最早一折做校准，也不设隔离期，
    # 然后将它的覆盖率作为策略的覆盖率输出。
    """The chapter reports the estimator `conformal_weighted` allocates with.

    Asserted against `walk_forward_conformal_coverage` on the same artifact, because what this
    pins is that the two are one measurement: the chapter used to run a second estimator -
    pooled across symbols, fixed on the earliest fold, unembargoed - and print its coverage as
    the strategy's.
    """
    case_dir = tmp_path / "case_studies" / "probe"
    prediction_dir = case_dir / "run_log" / "predictions" / "prediction-a"
    prediction_dir.mkdir(parents=True)
    _write_prediction_panel(prediction_dir, {"CALM": [0.1] * 80, "WILD": [10.0] * 80})
    monkeypatch.setattr(insight_chapter, "get_case_study_dir", lambda _case_study: case_dir)

    result = insight_chapter.conformal_coverage_for_selected_prediction(
        _selected("prediction-a", _TWO_FOLD_SPEC), levels=(0.80,), embargo_steps=1
    )
    expected = walk_forward_conformal_coverage(
        pl.read_parquet(prediction_dir / "predictions.parquet"), levels=(0.80,), embargo_steps=1
    )

    assert result.height == 1
    assert result.row(0, named=True) == {
        "case_study": "probe",
        "family": "gbm",
        "config_name": "probe-config",
        "prediction_hash": "prediction-a",
        **expected[0],
    }


def test_selected_prediction_conformal_coverage_defaults_to_the_reviewed_horizon(
    tmp_path, monkeypatch
) -> None:
    # 中文说明
    # 隔离期由该行自身的标签决定，因此图中结果与区间宽度所采用的残差时间跨度必然一致。
    # 正因如此，必须能从所选行中取得 `label`。
    """The row's own label decides the embargo, so the figure and the widths cannot disagree
    about how far a residual reaches. `label` is required of the selected row for that reason.
    """
    case_dir = tmp_path / "case_studies" / "etfs"
    prediction_dir = case_dir / "run_log" / "predictions" / "prediction-a"
    prediction_dir.mkdir(parents=True)
    _write_prediction_panel(prediction_dir, {"CALM": [0.1] * 80, "WILD": [10.0] * 80})
    monkeypatch.setattr(insight_chapter, "get_case_study_dir", lambda _case_study: case_dir)

    row = _selected("prediction-a", _TWO_FOLD_SPEC)
    row["case_study"] = "etfs"
    defaulted = insight_chapter.conformal_coverage_for_selected_prediction(row, levels=(0.80,))
    explicit = insight_chapter.conformal_coverage_for_selected_prediction(
        row, levels=(0.80,), embargo_steps=holdout_conformal_embargo_steps("etfs", "fwd_ret_5d")
    )
    assert defaulted.equals(explicit)

    # 如果行中没有 `label`，就从训练规格读取，那里指定的是同一个标签。
    # `us_equities_panel/15_model_analysis` 构造的正是这样的行：它将标签添加到
    # 此函数返回的数据框中，而传入的字典中没有标签。
    unlabelled = {key: value for key, value in row.items() if key != "label"}
    unlabelled["spec_json"] = json.dumps({**_TWO_FOLD_SPEC, "label": "fwd_ret_5d"})
    assert insight_chapter.conformal_coverage_for_selected_prediction(
        unlabelled, levels=(0.80,)
    ).equals(explicit)

    with pytest.raises(insight_chapter.RegistrySelectionError, match="names a label"):
        insight_chapter.conformal_coverage_for_selected_prediction(
            unlabelled | {"spec_json": json.dumps(_TWO_FOLD_SPEC)}, levels=(0.80,)
        )


def test_selected_prediction_conformal_coverage_takes_a_non_contiguous_geometry(
    tmp_path, monkeypatch
) -> None:
    # 中文说明
    # 一次运行可以任意为各折编号，实际使用的一组参数扫描就采用了非连续编号。
    #
    # ``us_equities_panel/deep_learning/fwd_ret_5d`` 声明了四折，写入的编号为 0、5、10
    # 和 15。检查的条件是声明的每一折都出现，不要求编号从零开始连续递增。
    # 过去，与 ``range(n_folds)`` 对比会直接拒绝这份产物，
    # 正是这一点导致第 13 章执行中止。
    """A run may number its folds any way it likes, and one live sweep does.

    ``us_equities_panel/deep_learning/fwd_ret_5d`` declares four folds and writes 0, 5, 10
    and 15. The check is that every declared fold is present, not that the ids count from
    zero: comparing against ``range(n_folds)`` refused the artifact outright and is what
    stopped Chapter 13 executing.
    """
    case_dir = tmp_path / "case_studies" / "probe"
    prediction_dir = case_dir / "run_log" / "predictions" / "prediction-a"
    prediction_dir.mkdir(parents=True)
    stride_five = [(step // 20) * 5 for step in range(80)]
    assert sorted(set(stride_five)) == [0, 5, 10, 15]
    _write_prediction_panel(
        prediction_dir, {"CALM": [0.1] * 80, "WILD": [10.0] * 80}, fold_ids=stride_five
    )
    monkeypatch.setattr(insight_chapter, "get_case_study_dir", lambda _case_study: case_dir)

    result = insight_chapter.conformal_coverage_for_selected_prediction(
        _selected("prediction-a", _FOUR_FOLD_SPEC), levels=(0.80,), embargo_steps=1
    )

    assert result.height == 1


def test_selected_prediction_conformal_coverage_still_refuses_a_missing_fold(
    tmp_path, monkeypatch
) -> None:
    # 中文说明
    # 声明了四折，实际只有三折，编号不连续。检查失败的原因是缺了一折。
    """Three of the four declared folds, non-contiguous. A missing fold is the failure."""
    case_dir = tmp_path / "case_studies" / "probe"
    prediction_dir = case_dir / "run_log" / "predictions" / "prediction-a"
    prediction_dir.mkdir(parents=True)
    short = [(step // 27) * 5 for step in range(80)]
    assert sorted(set(short)) == [0, 5, 10]
    _write_prediction_panel(
        prediction_dir, {"CALM": [0.1] * 80, "WILD": [10.0] * 80}, fold_ids=short
    )
    monkeypatch.setattr(insight_chapter, "get_case_study_dir", lambda _case_study: case_dir)

    with pytest.raises(insight_chapter.RegistrySelectionError, match="expected 4 declared folds"):
        insight_chapter.conformal_coverage_for_selected_prediction(
            _selected("prediction-a", _FOUR_FOLD_SPEC), levels=(0.80,), embargo_steps=1
        )


def test_selected_prediction_conformal_coverage_rejects_all_null_declared_fold(
    tmp_path, monkeypatch
) -> None:
    case_dir = tmp_path / "case_studies" / "probe"
    prediction_dir = case_dir / "run_log" / "predictions" / "prediction-a"
    prediction_dir.mkdir(parents=True)
    pl.DataFrame(
        {
            "timestamp": ["2019-01-02"] * 40 + ["2020-01-02"] * 40,
            "symbol": ["AAA"] * 80,
            "y_true": [0.1] * 40 + [None] * 40,
            "y_score": [0.0] * 40 + [None] * 40,
            "fold_id": [0] * 40 + [1] * 40,
        }
    ).write_parquet(prediction_dir / "predictions.parquet")
    monkeypatch.setattr(insight_chapter, "get_case_study_dir", lambda _case_study: case_dir)

    with pytest.raises(insight_chapter.RegistrySelectionError, match=r"observed \[0\]"):
        insight_chapter.conformal_coverage_for_selected_prediction(
            _selected("prediction-a", _TWO_FOLD_SPEC), levels=(0.80,), embargo_steps=1
        )


def test_selected_prediction_conformal_coverage_rejects_non_finite_rows(
    tmp_path, monkeypatch
) -> None:
    case_dir = tmp_path / "case_studies" / "probe"
    prediction_dir = case_dir / "run_log" / "predictions" / "prediction-a"
    prediction_dir.mkdir(parents=True)
    pl.DataFrame(
        {
            "timestamp": ["2019-01-02"] * 40 + ["2020-01-02"] * 40,
            "symbol": ["AAA"] * 80,
            "y_true": [0.1] * 80,
            "y_score": [0.0] * 79 + [float("inf")],
            "fold_id": [0] * 40 + [1] * 40,
        }
    ).write_parquet(prediction_dir / "predictions.parquet")
    monkeypatch.setattr(insight_chapter, "get_case_study_dir", lambda _case_study: case_dir)

    with pytest.raises(insight_chapter.RegistrySelectionError, match="non-finite y_score"):
        insight_chapter.conformal_coverage_for_selected_prediction(
            _selected("prediction-a", _TWO_FOLD_SPEC), levels=(0.80,), embargo_steps=1
        )


def test_selected_prediction_conformal_coverage_reads_the_legacy_spec_shape(
    tmp_path, monkeypatch
) -> None:
    # 中文说明
    # 两种规格结构都在使用，而且目前仍会写入旧结构。
    #
    # `build_training_spec` 将 `n_folds` 放在顶层，完全不生成 `computation`
    # 键。`run_dl_cv` 仍在使用它，LEGACY_IDENTITY_VERSION 也仍然
    # 受支持。过去只读取 identity-v3 中的位置，对每一条这样的记录都得出 0，
    # 以至于一条声明了五折的记录会触发“至少需要声明两折”的错误。
    # 12_case_study_insights 只容许“少于 30 行”这一种情况，因此整章执行中止，
    # 未能降级运行。
    """Two spec shapes are live, and the older one is still written.

    `build_training_spec` puts `n_folds` at the top level and emits no `computation`
    key at all; `run_dl_cv` still uses it and LEGACY_IDENTITY_VERSION is still
    supported. Reading only the identity-v3 location answered 0 for every such row, so
    a row declaring five folds raised "requires at least two declared folds" and
    12_case_study_insights, which tolerates only "fewer than 30 rows", aborted the
    chapter rather than degrading.
    """
    case_dir = tmp_path / "case_studies" / "probe"
    prediction_dir = case_dir / "run_log" / "predictions" / "prediction-legacy"
    prediction_dir.mkdir(parents=True)
    _write_prediction_panel(prediction_dir, {"CALM": [0.1] * 80, "WILD": [10.0] * 80})
    monkeypatch.setattr(insight_chapter, "get_case_study_dir", lambda _case_study: case_dir)

    legacy = insight_chapter.conformal_coverage_for_selected_prediction(
        _selected("prediction-legacy", {"family": "deep_learning", "n_folds": 2}),
        levels=(0.80,),
        embargo_steps=1,
    )

    assert legacy["nominal_level"].to_list() == [0.80]


def test_selected_prediction_conformal_coverage_still_rejects_a_single_fold(
    tmp_path, monkeypatch
) -> None:
    # 中文说明
    # 回退逻辑仍须拒绝确实只有一折的情况，不能让它通过。
    """The fallback must not turn the real one-fold refusal into a pass."""
    case_dir = tmp_path / "case_studies" / "probe"
    (case_dir / "run_log" / "predictions" / "prediction-one").mkdir(parents=True)
    monkeypatch.setattr(insight_chapter, "get_case_study_dir", lambda _case_study: case_dir)

    with pytest.raises(insight_chapter.RegistrySelectionError, match="at least two declared folds"):
        insight_chapter.conformal_coverage_for_selected_prediction(
            _selected("prediction-one", {"family": "deep_learning", "n_folds": 1}),
            levels=(0.80,),
            embargo_steps=1,
        )


def _write_booster(booster_dir, *, fold: int) -> None:
    # 中文说明
    # 使用真实的双特征 LightGBM 提升模型，让加载器解析与流水线实际写入的相同的模型格式。
    #
    # `weak` 虽弱，模型却确实用它做了分裂：它在两折上的增益分别为 287 和 160，而 `strong` 分别为 9,125 和
    # 7,312。过去，`weak` 的系数为 0.1，模型训练五轮，
    # 其增益恰好为零，因此下面的排序断言实际上包含了一个提升模型
    # 从未用过的特征。现在 `top_features_by_gain` 会剔除这类特征，
    # 这才使原来的断言失败。
    """A real two-feature LightGBM booster, so the loader parses what the pipeline writes.

    `weak` is weak but genuinely split on - 287 and 160 gain against `strong`'s 9,125 and
    7,312 on the two folds. It used to carry a coefficient of 0.1 over five rounds, which
    left its gain at exactly zero, so the ordering asserted below was over a feature the
    booster had never used. `top_features_by_gain` now drops those, which is what turned
    that into a failure.
    """
    import lightgbm as lgb
    import numpy as np

    booster_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(fold)
    x = rng.normal(size=(200, 2))
    y = 3.0 * x[:, 0] + 0.6 * x[:, 1] + rng.normal(scale=0.01, size=200)
    model = lgb.LGBMRegressor(n_estimators=30, num_leaves=4, min_child_samples=5, verbose=-1)
    model.fit(x, y, feature_name=["strong", "weak"])
    model.booster_.save_model(str(booster_dir / f"fold_{fold}.txt"))


def test_gbm_feature_importance_reads_the_boosters_the_training_stage_writes(
    tmp_path, monkeypatch
) -> None:
    # 中文说明
    # 提升模型保存在每次运行自己的 `models` 目录下。
    #
    # 过去，加载器只在该目录的同级和再上一级查找，因此每个案例研究
    # 都返回空数据框，依赖这些数据框的各节没有发布任何内容，
    # 但所有检查仍然通过。
    """Boosters live under the run's own `models` directory.

    The loader used to look only beside it and one level up, so every case study
    returned an empty frame and the sections built on it published nothing while
    every check still passed.
    """
    case_dir = tmp_path / "case_studies" / "probe"
    training_dir = case_dir / "run_log" / "training" / "hash-a"
    _write_booster(training_dir / "models" / "boosters", fold=0)
    _write_booster(training_dir / "models" / "boosters", fold=1)
    monkeypatch.setattr(insight_chapter, "get_case_study_dir", lambda _case_study: case_dir)

    result = insight_chapter.load_gbm_feature_importance("probe", "hash-a", "probe-config", top_n=2)

    assert sorted(result["fold_id"].unique().to_list()) == [0, 1]
    ordered = (
        result.group_by("feature")
        .agg(pl.col("importance_norm").mean())
        .sort("importance_norm", descending=True)["feature"]
        .to_list()
    )
    assert ordered == ["strong", "weak"]


def test_gbm_feature_importance_still_reads_the_older_layouts(tmp_path, monkeypatch) -> None:
    # 中文说明
    # 提升模型更改存放位置之前写入的运行日志仍可使用。
    """Run logs written before boosters moved keep working."""
    case_dir = tmp_path / "case_studies" / "probe"
    _write_booster(case_dir / "run_log" / "training" / "hash-b" / "boosters", fold=0)
    monkeypatch.setattr(insight_chapter, "get_case_study_dir", lambda _case_study: case_dir)

    result = insight_chapter.load_gbm_feature_importance("probe", "hash-b", "probe-config", top_n=2)

    assert result.height > 0


def test_gbm_feature_importance_measures_only_the_selected_checkpoint(
    tmp_path, monkeypatch
) -> None:
    # 中文说明
    # 特征重要性应对应选中的模型，不能一概按所有已保存的轮次计算。
    #
    # 训练会保存所有提升轮次，而一个配置是在这条训练轨迹上的某个检查点
    # 被选中的。这里拟合的提升模型在最初几轮使用
    # `early` 分裂，后续轮次才使用 `late`，因此两种计算方式会得到不同结果。
    """Importance belongs to the model the selection chose, not to every saved round.

    Training saves all boosting rounds; a configuration is selected at one checkpoint
    along that trajectory. The booster here is fitted so that the first rounds split on
    `early` and later rounds split on `late`, which makes the two readings disagree.
    """
    import lightgbm as lgb
    import numpy as np

    rng = np.random.default_rng(0)
    early = rng.normal(size=400)
    late = rng.normal(size=400)
    # 单靠 `early` 就能解释信号。`late` 只能解释最初几轮拟合信号后
    # 剩余的部分，因此到后期才被提升模型采用。
    y = 5.0 * early + 0.05 * late
    model = lgb.LGBMRegressor(
        n_estimators=200, learning_rate=0.5, num_leaves=4, min_child_samples=5, verbose=-1
    )
    model.fit(np.column_stack([early, late]), y, feature_name=["early", "late"])
    booster_dir = tmp_path / "case_studies" / "probe" / "run_log" / "training" / "h" / "models"
    booster_dir = booster_dir / "boosters"
    booster_dir.mkdir(parents=True)
    model.booster_.save_model(str(booster_dir / "fold_0.txt"))
    monkeypatch.setattr(
        insight_chapter, "get_case_study_dir", lambda _cs: tmp_path / "case_studies" / "probe"
    )

    def gain(num_iteration):
        frame = insight_chapter.load_gbm_feature_importance(
            "probe", "h", "probe-config", top_n=2, num_iteration=num_iteration
        )
        return dict(frame.group_by("feature").agg(pl.col("importance").mean()).iter_rows())

    first_three = gain(3)
    everything = gain(None)

    # 到第三轮为止，没有一棵树使用 `late` 做过分裂，因此它的增益为零，
    # 不会进入特征排名。若计入整个提升模型，它就会入榜。
    # 这最清楚地体现了本测试要检验的差异。
    assert "late" not in first_three
    assert everything["late"] > 0
    assert insight_chapter.load_gbm_feature_importance(
        "probe", "h", "probe-config", top_n=2, num_iteration=10_000
    ).equals(insight_chapter.load_gbm_feature_importance("probe", "h", "probe-config", top_n=2))
