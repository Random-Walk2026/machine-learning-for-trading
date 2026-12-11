# 中文说明
# 日内标签的重叠长度以测量它的序列步长为单位。
#
# ``compute_ic_uncertainty(horizon=...)`` 以 IC 序列的观测数为单位设置 HAC 带宽和自助法分块长度，
# 而该序列在每个不同的预测时间戳上恰有一个 IC。
# 这里先后出现了两个问题：
#
# * 最初从标签名解析预测期限，而分钟和月的单位缩写都是 ``m``。
#   ``fwd_ret_1m`` 表示一个月，因此 ``m`` 被解析为 21 个交易日。
#   ``fwd_ret_15m`` 表示十五分钟，却被解析为 315，导致计算每个 nasdaq100 信息系数的标准误时都用了 314 阶滞后，
#   自助法也用了包含 315 个观测值的块。
# * 第一次修复将声明的缓冲时长除以 ``decision.bar_frequency``。这个值是调仓间隔，
#   并非序列步长：nasdaq100 每 15 分钟调仓一次，却在构建特征所用的一分钟网格上登记预测。
#   这种修复会使原本过宽的置信带变得过窄，
#   因为 60 分钟标签在一分钟序列中覆盖 60 个观测值，而非 4 个。
#
# 因此，除数直接从时间戳测得。这些测试确保除数始终按此方式确定，
# 同时确保八个日频、周频和月频案例沿用原有的标签名解析方式。
"""A sub-daily label's overlap is counted in the steps of the series it is measured on.

``compute_ic_uncertainty(horizon=...)`` sets the HAC bandwidth and the bootstrap block in
observations of the IC series, and that series is one IC per distinct prediction timestamp.
Two things went wrong there in turn:

* The horizon was parsed off the label name, and ``m`` is the unit letter for both minutes
  and months. ``fwd_ret_1m`` is one month, so ``m`` resolved to 21 trading days;
  ``fwd_ret_15m`` is fifteen minutes and resolved to 315, putting a 314-lag standard error
  and a 315-observation bootstrap block on every nasdaq100 information coefficient.
* The first repair divided the declared buffer by ``decision.bar_frequency``. That is the
  rebalance cadence, not the step of the series: nasdaq100 rebalances every 15 minutes and
  registers predictions on the one-minute grid its features are built on. It would have
  turned bands that were far too wide into bands that were too narrow - a 60-minute label
  overlaps 60 observations of a one-minute series, not 4.

So the divisor is measured from the timestamps themselves. These tests hold it there, and
hold the eight daily, weekly and monthly case studies to the name parse they already had.
"""

from __future__ import annotations

import datetime
from pathlib import Path

import polars as pl
import pytest
import yaml

from case_studies.utils.registry.metrics import (
    _duration_seconds,
    _infer_horizon_from_label,
    _observation_step_seconds,
    compute_prediction_fold_metrics,
    horizon_in_observations,
)

MINUTE = datetime.timedelta(minutes=1)
REPO_ROOT = Path(__file__).resolve().parents[1]


def declared_buffer(case_study: str, label: str) -> str:
    # 中文说明
    # 从仓库自带的 setup.yaml 中读取缓冲时长。
    #
    # 这里不调用 ``_declared_label_buffer``，因为它通过 ``get_case_study_dir`` 解析案例目录，
    # 因此会采用 ``ML4T_OUTPUT_DIR`` 指定的位置。``test.yml`` 中的每个作业
    # 都将其设为不含 ``config/`` 的临时目录。如果使用这个重定向路径，
    # 断言能否通过就会取决于输出碰巧指向哪里，
    # 而非案例实际声明的缓冲时长。
    """Read the buffer out of the repo's own setup.yaml.

    Not through ``_declared_label_buffer``, which resolves the case-study directory via
    ``get_case_study_dir`` and therefore follows ``ML4T_OUTPUT_DIR``. Every job in
    ``test.yml`` sets that to a scratch directory holding no ``config/``, so going through
    the redirect would make these assertions pass or fail on where the output happens to
    be pointed rather than on what the case study declares.
    """
    setup = yaml.safe_load(
        (REPO_ROOT / "case_studies" / case_study / "config" / "setup.yaml").read_text()
    )
    labels = setup["labels"]
    if labels.get("primary") == label:
        return str(labels["buffer"])
    return str(labels["variant_buffers"][label])


def _grid(step: datetime.timedelta, n: int) -> pl.Series:
    start = datetime.datetime(2020, 1, 2, 14, 30)
    return pl.Series("timestamp", [start + step * i for i in range(n)])


class TestTheHorizonIsCountedInTheSeriesOwnStep:
    @pytest.mark.parametrize(
        ("buffer", "step_minutes", "expected"),
        [
            # nasdaq100 的实际登记方式：在一分钟网格上登记预测。
            ("5min", 1, 5),
            ("15min", 1, 15),
            ("60min", 1, 60),
            # 假设将预测降采样到决策时间网格，标签仍与上面相同。
            ("5min", 15, 1),
            ("15min", 15, 1),
            ("60min", 15, 4),
            # 在半小时频率的序列上使用一小时缓冲时长。
            ("1H", 30, 2),
        ],
    )
    def test_the_overlap_follows_the_timestamps(self, buffer, step_minutes, expected):
        dates = _grid(MINUTE * step_minutes, 200)
        assert horizon_in_observations(buffer, dates) == expected

    def test_a_buffer_shorter_than_one_step_still_overlaps_one_observation(self):
        assert horizon_in_observations("5min", _grid(MINUTE * 15, 100)) == 1

    def test_the_name_parse_read_fifteen_minutes_as_fifteen_months(self):
        # 中文说明
        # 保留对旧缺陷的测试，以免重新启用已被替换的回退逻辑。
        """The defect this replaces, kept so the fallback is never wired back in."""
        assert _infer_horizon_from_label("fwd_ret_15m") == 315
        assert horizon_in_observations("15min", _grid(MINUTE, 200)) == 15


class TestTheStepIsMeasuredNotAssumed:
    def test_the_modal_gap_wins_over_the_session_break(self):
        # 中文说明
        # 隔夜间隔不属于网格的正常步长，不得使测得的步长变大。
        """An overnight gap is not a step of the grid, and must not enlarge it."""
        session = [datetime.datetime(2020, 1, 2, 14, 30) + MINUTE * i for i in range(60)]
        session += [datetime.datetime(2020, 1, 3, 14, 30) + MINUTE * i for i in range(60)]
        assert _observation_step_seconds(pl.Series("timestamp", session)) == 60.0

    def test_repeated_timestamps_are_one_observation(self):
        # 中文说明
        # 每个决策时点的横截面中，每个实体各占一行，并非整个横截面只有一行。
        """A cross-section has one row per entity per decision time, not one row."""
        stamps = _grid(MINUTE * 15, 40).to_list()
        panel = pl.Series("timestamp", [stamp for stamp in stamps for _ in range(50)])
        assert _observation_step_seconds(panel) == 900.0

    @pytest.mark.parametrize(
        "dates",
        [None, pl.Series("timestamp", [1, 2, 3]), pl.Series("timestamp", ["a", "b", "c"])],
    )
    def test_something_that_is_not_a_timestamp_column_resolves_nothing(self, dates):
        assert _observation_step_seconds(dates) is None

    def test_a_series_too_short_to_have_a_step_resolves_nothing(self):
        assert _observation_step_seconds(_grid(MINUTE, 2)) is None


class TestEveryDailyAndSlowerLabelKeepsTheNameParse:
    @pytest.mark.parametrize(
        ("case_study", "label"),
        [
            ("etfs", "fwd_ret_21d"),
            ("cme_futures", "fwd_ret_5d"),
            ("fx_pairs", "fwd_ret_1d"),
            ("sp500_options", "ret_to_expiry"),
            ("us_equities_panel", "fwd_ret_21d"),
            ("us_firm_characteristics", "fwd_ret_1m"),
        ],
    )
    def test_a_declared_buffer_the_calendar_decides_resolves_nothing(self, case_study, label):
        # 中文说明
        # 一天、一周和一个月都没有固定时长，因此无法用除法换算。
        """A day, a week and a month have no fixed length, so no division can be made."""
        buffer = declared_buffer(case_study, label)
        assert horizon_in_observations(buffer, _grid(datetime.timedelta(days=1), 200)) is None

    @pytest.mark.parametrize(
        ("label", "expected"),
        [("fwd_ret_8h", 1), ("fwd_ret_24h", 3), ("fwd_dir_8h", 1)],
    )
    def test_crypto_is_sub_daily_too_and_keeps_the_overlap_it_already_had(self, label, expected):
        # 中文说明
        # 另一个日内案例的资金费结算周期为 8 小时，因此网格间隔也是 8 小时。
        """The other sub-daily case study: 8-hour funding periods, so the grid is 8-hourly."""
        buffer = declared_buffer("crypto_perps_funding", label)
        grid = _grid(datetime.timedelta(hours=8), 200)
        assert horizon_in_observations(buffer, grid) == expected == _infer_horizon_from_label(label)

    @pytest.mark.parametrize("text", ["21D", "1M", "1W", "", None, "expiry"])
    def test_a_calendar_duration_does_not_parse_to_seconds(self, text):
        assert _duration_seconds(text) is None

    @pytest.mark.parametrize(
        ("text", "expected"), [("15min", 900.0), ("60_minute", 3600.0), ("8H", 28800.0)]
    )
    def test_a_sub_daily_duration_does(self, text, expected):
        assert _duration_seconds(text) == expected


def _panel(step: datetime.timedelta, n_steps: int, n_entities: int = 20) -> pl.DataFrame:
    # 中文说明
    # 合成横截面数据：每个实体在每个决策时点都有一个评分。
    """A synthetic cross-section: every entity scored at every decision time."""
    import numpy as np

    stamps = _grid(step, n_steps).to_list()
    generator = np.random.default_rng(0)
    rows = n_steps * n_entities
    return pl.DataFrame(
        {
            "timestamp": [stamp for stamp in stamps for _ in range(n_entities)],
            "symbol": [f"S{i:02d}" for _ in stamps for i in range(n_entities)],
            "fold_id": [0] * rows,
            "y_true": generator.normal(size=rows),
            "y_score": generator.normal(size=rows),
        }
    )


class TestTheHorizonReachesTheUncertaintyCall:
    # 中文说明
    # 通过返回结果检验参数是否传递到位，而不依赖源码的写法。
    """The wiring, measured on what comes back rather than on the shape of the source."""

    def test_a_declared_buffer_sets_the_hac_lag_and_the_bootstrap_block(self):
        panel = _panel(MINUTE, 400)
        declared, _ = compute_prediction_fold_metrics(
            panel, label="fwd_ret_15m", label_buffer="15min"
        )
        assert declared["ic_hac_lag"] == 14
        assert declared["ic_boot_block"] >= 15

    def test_without_the_declaration_the_name_parse_is_what_lands(self):
        panel = _panel(MINUTE, 400)
        parsed, _ = compute_prediction_fold_metrics(panel, label="fwd_ret_15m")
        declared, _ = compute_prediction_fold_metrics(
            panel, label="fwd_ret_15m", label_buffer="15min"
        )
        assert parsed["ic_hac_lag"] > declared["ic_hac_lag"], (
            "the name parse resolves fifteen minutes as fifteen months, so it must "
            "produce the larger bandwidth the declaration corrects"
        )

    def test_the_same_label_on_a_coarser_grid_overlaps_fewer_observations(self):
        fine, _ = compute_prediction_fold_metrics(
            _panel(MINUTE, 400), label="fwd_ret_60m", label_buffer="60min"
        )
        coarse, _ = compute_prediction_fold_metrics(
            _panel(MINUTE * 15, 400), label="fwd_ret_60m", label_buffer="60min"
        )
        assert fine["ic_hac_lag"] == 59
        assert coarse["ic_hac_lag"] < fine["ic_hac_lag"]
