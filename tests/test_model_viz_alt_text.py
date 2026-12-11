# 中文说明
# 每张模型分析图在发布时都附有通过计算生成的替代文本。
#
# `case_studies/utils/model_viz.py` 为七个案例研究绘制模型分析图。此前，每张图都调用 ``fig.show()``，生成的 ``<img>`` 没有替代文本，因此这七份笔记本发布的图都无法由屏幕阅读器描述。
#
# 这些测试分别检查两件事，其中第二项最重要：
#
# 1. 每个辅助函数都会发布替代文本。
# 2. 替代文本**根据刚刚绘制的数据生成**，而非固定语句。每项测试都会改变输入，并要求替代文本随之变化。套用固定字符串可以通过 (1)，却无法通过 (2)。这正是需要防范的问题，因为错误的图表描述比缺少描述更糟。
"""Every model-analysis figure publishes alt text, and that text is computed.

`case_studies/utils/model_viz.py` renders the model-analysis figures for seven case
studies. It called ``fig.show()`` for every one of them, which emits an ``<img>`` with
no alternative text, so all seven notebooks published figures a screen reader cannot
describe.

These tests assert two separate things, and the second is the one that matters:

1. Every helper publishes alt text at all.
2. The alt text is **derived from the data just plotted**, not a fixed sentence. Each
   test changes the input and requires the alt text to change with it. A canned string
   would pass (1) and fail (2), which is the failure mode worth protecting against -
   a wrong figure description is a worse defect than a missing one.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from case_studies.utils import model_viz


@pytest.fixture
def captured(monkeypatch) -> list[str]:
    # 中文说明
    # 记录辅助函数所发布的每张图的替代文本，并关闭该图。
    """Record the alt text of every figure a helper publishes, and close the figure."""
    import matplotlib.pyplot as plt

    alts: list[str] = []

    def _record(fig: object, alt: str) -> None:
        alts.append(alt)
        plt.close(fig)  # type: ignore[arg-type]

    monkeypatch.setattr(model_viz, "show_with_alt", _record)
    return alts


def _fold_ic(scale: float = 1.0) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "model_label": ["linear/a", "linear/a", "gbm/b", "gbm/b"],
            "fold_id": [0, 1, 0, 1],
            "ic_mean": [0.01 * scale, 0.03 * scale, 0.02 * scale, 0.04 * scale],
        }
    )


def test_fold_heatmap_publishes_alt_carrying_the_plotted_range(captured):
    model_viz.plot_fold_heatmap(_fold_ic())

    assert len(captured) == 1
    alt = captured[0]
    assert "Heatmap" in alt
    assert "2 models" in alt and "2 validation folds" in alt
    # 实际绘制的矩阵中的最小值和最大值。
    assert "+0.010" in alt and "+0.040" in alt


def test_fold_heatmap_alt_tracks_the_data(captured):
    model_viz.plot_fold_heatmap(_fold_ic(scale=1.0))
    model_viz.plot_fold_heatmap(_fold_ic(scale=10.0))

    assert len(captured) == 2
    assert captured[0] != captured[1], "alt text is fixed prose, not computed from the data"
    assert "+0.400" in captured[1]


def test_fold_boxplot_publishes_alt(captured):
    model_viz.plot_fold_boxplot(_fold_ic())

    assert len(captured) == 1
    assert "Box plot" in captured[0]
    assert "2 model families" in captured[0]
    assert "2 folds" in captured[0]


def test_correlation_matrix_alt_reports_the_off_diagonal(captured):
    corr = np.array([[1.0, 0.42, 0.10], [0.42, 1.0, 0.80], [0.10, 0.80, 1.0]])
    model_viz.plot_correlation_matrix(corr, ["linear/a", "gbm/b", "dl/c"])

    assert len(captured) == 1
    alt = captured[0]
    assert "3 models" in alt
    assert "3 distinct off-diagonal" in alt
    assert "0.10 to 0.80" in alt
    assert "0.44" in alt  # 0.42、0.10、0.80 的均值


def test_bucket_monotonicity_alt_names_the_unconditional_mean(captured):
    buckets = {
        "gbm/b": pl.DataFrame({"bucket": [1, 2, 3], "mean_return": [-0.002, 0.0, 0.003]}),
    }
    model_viz.plot_bucket_monotonicity(buckets, n_buckets=3, unconditional_mean=0.0005)

    assert len(captured) == 1
    alt = captured[0]
    assert "3 buckets" in alt
    assert "-0.0020 to +0.0030" in alt
    assert "+0.0005" in alt


def test_bucket_monotonicity_omits_the_mean_clause_when_absent(captured):
    buckets = {"gbm/b": pl.DataFrame({"bucket": [1, 2], "mean_return": [-0.001, 0.001]})}
    model_viz.plot_bucket_monotonicity(buckets, n_buckets=2)

    assert "unconditional mean" not in captured[0]


def test_hac_leaderboard_alt_counts_intervals_excluding_zero(captured):
    metrics = pl.DataFrame(
        {
            "family": ["gbm", "linear", "dl"],
            "config_name": ["a", "b", "c"],
            "ic_mean_daily": [0.05, 0.02, -0.01],
            "ic_ci_lo": [0.03, -0.01, -0.04],
            "ic_ci_hi": [0.07, 0.05, 0.02],
        }
    )
    model_viz.plot_hac_ci_leaderboard(metrics)

    alt = captured[0]
    assert "3 model configurations" in alt
    # 只有第一个区间 (0.03, 0.07) 不包含零。
    assert "1 of the 3 intervals drawn exclude zero" in alt
    assert "-0.0100 to +0.0500" in alt


def test_label_horizon_forest_alt_counts_missing_pairs(captured):
    metrics = pl.DataFrame(
        {
            "family": ["gbm", "linear"],
            "label": ["fwd_ret_1d", "fwd_ret_1d"],
            "ic_mean_daily": [0.04, 0.01],
            "ic_ci_lo": [0.02, -0.02],
            "ic_ci_hi": [0.06, 0.04],
        }
    )
    model_viz.plot_label_horizon_forest(
        metrics, families=["gbm", "linear", "dl"], labels=["fwd_ret_1d"]
    )

    alt = captured[0]
    # 三个模型族 x 一个标签 = 三个图格，但只有两个有运行记录。
    assert "2 of the 3 family-label pairs have a run" in alt
    assert "1 of the drawn intervals exclude zero" in alt


def test_rolling_daily_ic_alt_reports_the_window_and_span(captured):
    n = 40
    daily = pl.DataFrame(
        {
            "fold_id": [0] * n,
            "date": pl.date_range(
                pl.date(2024, 1, 1), pl.date(2024, 2, 9), interval="1d", eager=True
            ),
            "ic": np.linspace(-0.05, 0.05, n),
            "n_obs": [100] * n,
        }
    )
    model_viz.plot_rolling_daily_ic(daily, window=10)

    alt = captured[0]
    assert "40 days" in alt
    assert "-0.050 to +0.050" in alt
    assert "10-day rolling mean" in alt


def test_regime_bars_publishes_alt_naming_both_regimes(captured):
    regime = pl.DataFrame(
        {
            "regime": ["low_vol", "high_vol", "low_vol", "high_vol"],
            "family": ["gbm", "gbm", "linear", "linear"],
            "ic_mean": [0.03, -0.01, 0.02, 0.00],
            "ic_std": [0.01, 0.01, 0.01, 0.01],
            "n_periods": [100, 100, 100, 100],
        }
    )
    model_viz.plot_regime_bars(regime)

    alt = captured[0]
    assert "2 model families" in alt
    assert "high vol" in alt and "low vol" in alt
    assert "-0.010 to +0.030" in alt


def test_learning_curves_alt_counts_panels_and_configs(captured):
    cp = pl.DataFrame(
        {
            "family": ["gbm", "gbm", "gbm", "gbm"],
            "config_name": ["a", "a", "b", "b"],
            "checkpoint_value": [10, 20, 10, 20],
            "ic_mean_daily": [0.01, 0.02, 0.00, 0.03],
        }
    )
    model_viz.plot_learning_curves(cp, ["gbm"])

    alt = captured[0]
    assert "1 stacked line chart" in alt or "1 stacked line charts" in alt
    assert "2 configurations" in alt
    assert "+0.000 to +0.030" in alt


def test_cv_timeline_alt_reports_the_span_and_holdout(captured):
    import datetime as dt

    folds = pl.DataFrame(
        {
            "fold_id": [0, 1],
            "val_start": [dt.datetime(2024, 1, 1), dt.datetime(2024, 3, 1)],
            "val_end": [dt.datetime(2024, 2, 29), dt.datetime(2024, 4, 30)],
        }
    )
    model_viz.plot_cv_timeline(folds, n_splits=2, holdout_start="2024-05-01")

    alt = captured[0]
    assert "2 walk-forward validation windows" in alt
    assert "2024-01-01" in alt and "2024-04-30" in alt
    assert "2024-05-01" in alt


def test_cv_timeline_omits_the_holdout_clause_when_absent(captured):
    import datetime as dt

    folds = pl.DataFrame(
        {
            "fold_id": [0],
            "val_start": [dt.datetime(2024, 1, 1)],
            "val_end": [dt.datetime(2024, 2, 29)],
        }
    )
    model_viz.plot_cv_timeline(folds, n_splits=1)

    assert "holdout" not in captured[0]


def test_feature_importance_alt_counts_rows_shown_not_rows_available(captured):
    rows = []
    for feature_i in range(20):
        for fold in range(3):
            rows.append(
                {
                    "feature": f"f{feature_i:02d}",
                    "fold_id": fold,
                    "importance_norm": feature_i / 20.0,
                }
            )
    importance = pl.DataFrame(rows)
    model_viz.plot_feature_importance_heatmap(importance, top_n=5)

    alt = captured[0]
    # 共有 20 个特征，图中绘制的是排名前 5 的特征，替代文本也必须写明是 5 个。
    assert "5 features" in alt
    assert "3 folds" in alt
    assert "0.75 to 0.95" in alt


# ---------------------------------------------------------------------------
# 首次添加替代文本时引入的回归问题。这三个缺陷都源自通过计算生成图表描述：有的计数与实际绘制的内容不符，有的对绘图代码根本不会用到的数组执行了归约运算。
# ---------------------------------------------------------------------------


def test_rolling_daily_ic_returns_when_every_day_is_undefined(captured):
    # 中文说明
    # 即使数据框已通过前面的行数检查，`defined_ic` 仍可能将其过滤为空。
    """`defined_ic` can empty a frame that passed the height guard above it."""
    n = 12
    daily = pl.DataFrame(
        {
            "fold_id": [0] * n,
            "date": pl.date_range(
                pl.date(2024, 1, 1), pl.date(2024, 1, 12), interval="1d", eager=True
            ),
            "ic": [None] * n,
            "n_obs": [100] * n,
        },
        schema_overrides={"ic": pl.Float64},
    )

    # 对空日期数组执行归约运算会抛出异常。添加替代文本之前的版本会绘制一张空图，因此在这里抛出异常会导致笔记本单元格出现回归问题。
    model_viz.plot_rolling_daily_ic(daily, window=5)

    assert captured == []


def test_hac_leaderboard_does_not_count_an_interval_it_did_not_draw(captured):
    # 中文说明
    # 绘图循环会跳过置信区间有效但缺少点估计的行。
    """A row with a valid CI and no point estimate is skipped by the drawing loop."""
    metrics = pl.DataFrame(
        {
            "family": ["gbm", "linear"],
            "config_name": ["a", "b"],
            "ic_mean_daily": [0.05, None],
            "ic_ci_lo": [0.03, 0.01],
            "ic_ci_hi": [0.07, 0.09],
        },
        schema_overrides={"ic_mean_daily": pl.Float64},
    )
    model_viz.plot_hac_ci_leaderboard(metrics)

    # 两行的区间端点都是有限值，但只有第一行的区间被绘出。
    assert "1 of the 1 intervals drawn exclude zero" in captured[0]


def test_learning_curves_counts_only_configs_in_the_plotted_families(captured):
    # 中文说明
    # `cp_data` 可能包含调用方未要求绘制的模型族。
    """`cp_data` may carry families the caller did not ask to plot."""
    cp = pl.DataFrame(
        {
            "family": ["gbm", "gbm", "linear", "linear"],
            "config_name": ["a", "a", "b", "b"],
            "checkpoint_value": [10, 20, 10, 20],
            "ic_mean_daily": [0.01, 0.02, 0.30, 0.40],
        }
    )
    model_viz.plot_learning_curves(cp, ["gbm"])

    alt = captured[0]
    # 只绘制了一个子图和一种配置。`linear` 存在于数据框中，但未出现在图上。
    assert "1 configurations" in alt
    assert "+0.010 to +0.020" in alt
    assert "0.400" not in alt


def test_no_helper_still_calls_fig_show():
    # 中文说明
    # 缺陷源于调用 `fig.show()`，新增的辅助函数不得再次引入这一问题。
    """The defect was `fig.show()`; a new helper must not reintroduce it."""
    from pathlib import Path

    source = Path(model_viz.__file__).read_text()
    assert "fig.show()" not in source


def test_span_describes_only_finite_values():
    assert model_viz._span([np.nan, 0.5, np.inf, -0.25]) == "-0.250 to +0.500"
    assert model_viz._span([np.nan, np.nan]) == "no finite values"
    assert model_viz._span([0.25]) == "+0.250"
