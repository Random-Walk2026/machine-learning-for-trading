# 中文说明
# 测试 ``case_studies/utils/feasibility.py`` 中第 01 阶段的辅助函数。
#
# 第 01 阶段的每个笔记本都依据 ``panel_acf`` 绘制 F4，因此这个函数只要有一处缺陷，就会同时影响九幅图。这里检验三个问题：缺口应计入哪个滞后阶数、一个取值恒定的实体会怎样影响汇总曲线，以及参考带为日内面板数据提供了什么参照。
"""Tests for the stage-01 helpers in ``case_studies/utils/feasibility.py``.

``panel_acf`` is what every stage-01 notebook draws F4 from, so a defect in it is
a defect in nine figures at once. Three are pinned here: the lag a gap is reported
at, what one constant entity does to the pooled curve, and the reference the band
gives an intraday panel.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from case_studies.utils.feasibility import panel_acf

PHI = 0.6
N_ENTITIES = 40
N_PERIODS = 400
MAX_LAGS = 5


def _ar1(rng: np.random.Generator, n: int, phi: float = PHI) -> np.ndarray:
    values = np.zeros(n)
    for i in range(1, n):
        values[i] = phi * values[i - 1] + rng.normal()
    return values


def _panel(rng: np.random.Generator) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "symbol": np.repeat([f"S{i}" for i in range(N_ENTITIES)], N_PERIODS),
            "period": np.tile(np.arange(N_PERIODS), N_ENTITIES),
            "value": np.concatenate([_ar1(rng, N_PERIODS) for _ in range(N_ENTITIES)]),
        }
    )


class TestGapsAreReportedAtTheRightLag:
    # 中文说明
    # 在构造滞后项之前删除空值，会把原本应保留的时间缺口合拢。
    """Dropping nulls before lagging closes the gap instead of preserving it."""

    def test_a_gapped_panel_recovers_the_ungapped_autocorrelation(self):
        rng = np.random.default_rng(0)
        panel = _panel(rng)

        dense = panel_acf(
            panel,
            entity_col="symbol",
            value_col="value",
            max_lags=MAX_LAGS,
            period_col="period",
        )
        # 对每个实体独立地随机删去五分之一的观测期。
        gapped = panel.filter(pl.Series(rng.random(panel.height) > 0.2))

        exact = panel_acf(
            gapped,
            entity_col="symbol",
            value_col="value",
            max_lags=MAX_LAGS,
            period_col="period",
        )
        compacted = panel_acf(gapped, entity_col="symbol", value_col="value", max_lags=MAX_LAGS)

        truth = dense["acf"].to_numpy()
        # 按时期配对可以还原无缺口时的曲线，按行配对则不能，因为跨越缺口的观测对会被计入小一阶的滞后项。
        assert np.abs(exact["acf"].to_numpy()[1] - truth[1]) < 0.03
        assert compacted["acf"].to_numpy()[1] < truth[1] - 0.03

    def test_a_single_gap_is_charged_to_the_lag_it_spans(self):
        # 中文说明
        # 只有一个实体，缺失一期，选取的滞后阶数使结果可以直接用算术算出。
        """One entity, one missing period, at a lag where the answer is arithmetic."""
        values = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0], dtype=float)
        periods = np.arange(len(values))
        keep = periods != 3  # 原先正负交替的序列现在变成了 ... 1, -1, 1, 1, -1 ...

        frame = pl.DataFrame(
            {
                "symbol": ["A"] * int(keep.sum()),
                "period": periods[keep],
                "value": values[keep],
            }
        )

        exact = panel_acf(
            frame,
            entity_col="symbol",
            value_col="value",
            max_lags=2,
            min_obs=5,
            period_col="period",
        )
        compacted = panel_acf(frame, entity_col="symbol", value_col="value", max_lags=2, min_obs=5)

        # 剩余观测中，每一对相隔一期的值仍然正负交替，因此滞后 1 期的配对相关系数为 -1。有偏 ACF 估计量在这八期跨度上应用衰减因子 (T - lag) / T，得到 -7/8。
        assert exact["acf"][1] == pytest.approx(-7 / 8)
        # 压紧序列后，原本跨越缺口的那对观测被当作滞后 1 期的同号观测对，使相关系数大幅偏离，变为 -0.607。
        assert compacted["acf"][1] > exact["acf"][1] + 0.25

    def test_period_col_does_not_change_a_panel_with_no_gaps(self):
        rng = np.random.default_rng(1)
        panel = _panel(rng)

        with_periods = panel_acf(
            panel,
            entity_col="symbol",
            value_col="value",
            max_lags=MAX_LAGS,
            period_col="period",
        )
        without = panel_acf(panel, entity_col="symbol", value_col="value", max_lags=MAX_LAGS)

        np.testing.assert_allclose(
            with_periods["acf"].to_numpy(), without["acf"].to_numpy(), rtol=1e-12
        )


class TestEstimatorMatchesTheLibrary:
    # 中文说明
    # 各实体采用的估计量与库中的相同，这里自行计算只是为了识别时间缺口。
    """The per-entity estimator is the library's, computed here only to see gaps."""

    def test_agrees_with_compute_acf_on_a_series_with_no_gaps(self):
        from ml4t.diagnostic.evaluation.autocorrelation import compute_acf

        rng = np.random.default_rng(2)
        series = _ar1(rng, 500)
        frame = pl.DataFrame({"symbol": ["A"] * 500, "period": np.arange(500), "value": series})

        ours = panel_acf(
            frame, entity_col="symbol", value_col="value", max_lags=10, period_col="period"
        )["acf"].to_numpy()
        theirs = np.asarray(compute_acf(series, nlags=10).values)[:11]

        np.testing.assert_allclose(ours, theirs, rtol=1e-10, atol=1e-12)


class TestOneConstantEntity:
    # 中文说明
    # 过去，只要有一个实体的方差为零，各个滞后阶数的汇总估计值就都会变成 NaN。
    """A zero-variance entity used to turn every pooled lag into NaN."""

    def test_a_constant_entity_is_dropped_and_counted(self):
        rng = np.random.default_rng(3)
        panel = _panel(rng)
        constant = pl.DataFrame(
            {
                "symbol": ["FLAT"] * N_PERIODS,
                "period": np.arange(N_PERIODS),
                "value": np.zeros(N_PERIODS),
            }
        )

        result = panel_acf(
            pl.concat([panel, constant]),
            entity_col="symbol",
            value_col="value",
            max_lags=MAX_LAGS,
            period_col="period",
        )

        assert np.all(np.isfinite(result["acf"].to_numpy())), "one flat entity nulled the curve"
        assert result["n_dropped"][0] == 1
        assert result["n_entities"][0] == N_ENTITIES

    def test_an_entity_with_no_values_at_all_is_skipped(self):
        # 中文说明
        # 取值全为空的实体没有可用的时期网格，跳过它时不得抛出异常。
        """An all-null entity has no period grid, and must not raise on the way out."""
        rng = np.random.default_rng(6)
        panel = _panel(rng)
        empty = pl.DataFrame(
            {
                "symbol": ["GONE"] * N_PERIODS,
                "period": np.arange(N_PERIODS),
                "value": np.full(N_PERIODS, None, dtype=object),
            },
            schema={"symbol": pl.String, "period": pl.Int64, "value": pl.Float64},
        )

        result = panel_acf(
            pl.concat([panel, empty]),
            entity_col="symbol",
            value_col="value",
            max_lags=MAX_LAGS,
            period_col="period",
        )

        assert result["n_entities"][1] == N_ENTITIES
        assert np.all(np.isfinite(result["acf"].to_numpy()))

    def test_an_entity_short_of_pairs_at_one_lag_still_counts_at_the_others(self):
        # 中文说明
        # 如果在所有滞后阶数上都剔除这个实体，就会丢掉原本完全有效的估计值。
        """Dropping it from every lag would discard estimates that are perfectly good."""
        rng = np.random.default_rng(7)
        panel = _panel(rng)
        # 观测期为 0, 1, 100, 101, 200, 201, ...：相隔 1 期的观测对很多，相隔 3 期的观测对一个也没有。
        periods = np.concatenate([[100 * k, 100 * k + 1] for k in range(60)])
        sparse = pl.DataFrame(
            {
                "symbol": ["SPARSE"] * periods.size,
                "period": periods,
                "value": _ar1(rng, periods.size),
            }
        )

        result = panel_acf(
            pl.concat([panel, sparse]),
            entity_col="symbol",
            value_col="value",
            max_lags=MAX_LAGS,
            period_col="period",
        )

        assert result["n_entities"][1] == N_ENTITIES + 1, "it has lag-1 pairs"
        assert result["n_entities"][3] == N_ENTITIES, "it has no lag-3 pairs"
        assert result["n_dropped"][0] == 0, "it contributed somewhere, so it is not dropped"

    def test_every_entity_constant_is_an_error_not_a_blank_figure(self):
        frame = pl.DataFrame(
            {
                "symbol": ["A"] * 100 + ["B"] * 100,
                "period": np.tile(np.arange(100), 2),
                "value": np.zeros(200),
            }
        )

        with pytest.raises(ValueError, match="observations"):
            panel_acf(
                frame,
                entity_col="symbol",
                value_col="value",
                max_lags=MAX_LAGS,
                period_col="period",
            )


class TestTheBandAnIntradayPanelCanUse:
    # 中文说明
    # `band` 为单个实体的曲线提供参照，`pooled_se` 则为均值提供参照。
    """`band` is the reference for one entity's curve; `pooled_se` for the mean."""

    def test_pooled_se_is_the_error_of_the_plotted_quantity(self):
        rng = np.random.default_rng(4)
        panel = _panel(rng)

        result = panel_acf(
            panel,
            entity_col="symbol",
            value_col="value",
            max_lags=MAX_LAGS,
            period_col="period",
        )

        # 单个实体的参考带半宽为 1.96/sqrt(T)，而 40 个实体均值的标准误要小得多。对于各实体观测序列都很短的情形，这一区别正是关键所在。
        assert result["band"][0] == pytest.approx(1.96 / np.sqrt(N_PERIODS))
        assert result["obs_per_entity"][0] == pytest.approx(N_PERIODS)
        assert float(result["pooled_se"][1]) < float(result["band"][1]) / 5

    def test_short_entities_make_the_band_useless_but_not_the_pooled_se(self):
        # 中文说明
        # 日内数据的难处在于，每个实体只有 25 个观测值，参考带半宽为 0.39，估计值落在带内。
        """The intraday bind: 25 observations per entity, band 0.39, estimate inside it."""
        rng = np.random.default_rng(5)
        per_entity, n_entities = 25, 300
        frame = pl.DataFrame(
            {
                "symbol": np.repeat([f"B{i}" for i in range(n_entities)], per_entity),
                "period": np.tile(np.arange(per_entity), n_entities),
                "value": np.concatenate([_ar1(rng, per_entity) for _ in range(n_entities)]),
            }
        )

        result = panel_acf(
            frame,
            entity_col="symbol",
            value_col="value",
            max_lags=4,
            min_obs=20,
            period_col="period",
        )

        band = float(result["band"][1])
        pooled = float(result["pooled_se"][1])
        assert band > 0.3, "the per-entity band should be wide here, that is the problem"
        assert pooled < band / 5, "the pooled standard error has to stay usable"
        # 汇总标准误确实可用：AR(1) 信号的大小是它的许多倍。
        assert float(result["acf"][1]) > 4 * pooled
