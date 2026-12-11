# 中文说明
# 使用留出集时，线性模型族对按折生成的时序特征产物有何要求。
#
# `crypto_perps_funding` 和 `sp500_options` 中排名第 1 的都是线性模型，但两者在这里都拒绝了
# 各自的留出集重拟合，提示“自定义交叉验证与按折生成的时序特征不兼容”。
# 原来的检查要确认阶段 04 的产物是否声明了一个时间边界与留出集一致的折。
# 这样的声明不可能存在，因为留出折是在阶段 04 运行完毕后才推导出来的。特征按
# (entity, date) 连接，因此能够核实、也真正重要的问题是：
# 产物中的数据行是否覆盖本次运行用于训练和评估的日期。
"""What the linear family asks of a fold-scoped temporal artifact at the holdout.

`crypto_perps_funding` and `sp500_options` both carry a linear rank-1 and both refused their
own holdout refit here, with "custom CV is incompatible with fold-scoped temporal features".
The check was asking whether the stage-04 artifact declares a fold with the holdout's geometry.
It never does: the holdout fold is derived after stage 04 ran. The features are joined by
(entity, date), so the question that can be answered - and the one that matters - is whether
the artifact holds rows spanning the dates the run trains and evaluates on.
"""

from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace
from typing import Any

import polars as pl
import pytest

from case_studies.utils.linear import _require_holdout_temporal_features

TIMESTAMPS = pl.datetime_range(
    pl.datetime(2020, 1, 1), pl.datetime(2024, 12, 31), interval="1mo", eager=True
)

# 产物自身声明的都是验证折。没有任何一个折所声明的边界
# 与留出集的边界一致，这正是关键所在。因此，留出集的数据行归在某个折 ID 下，
# 而产物从未声明过该折的时间边界。
HOLDOUT_FOLD_ID = 2

HOLDOUT_SPLIT = {
    "fold": HOLDOUT_FOLD_ID,
    "train_start": "2020-01-01T00:00:00",
    "train_end": "2023-11-01T00:00:00",
    "val_start": "2024-01-01T00:00:00",
    "val_end": "2024-12-01T00:00:00",
}


def _mds(temporal_dates: pl.Series) -> Any:
    # 中文说明
    # 仅包含该检查读取的五个字段。
    """The five fields the check reads, and nothing else."""
    return SimpleNamespace(
        dataset=pl.DataFrame({"timestamp": TIMESTAMPS}),
        date_col="timestamp",
        temporal_by_fold=pl.DataFrame(
            {
                "fold": [HOLDOUT_FOLD_ID] * len(temporal_dates),
                "timestamp": temporal_dates,
            }
        ),
        temporal_keys=("symbol", "timestamp"),
        temporal_feature_names=("kalman_trend", "arima_forecast"),
        # 这里有意只声明验证折，不声明留出折的时间边界。
        # 兼容性检查会读取这项声明并拒绝继续，覆盖范围检查则不会读取它。
        temporal_artifact_splits=[
            {
                "fold": 0,
                "train_start": "2020-01-01T00:00:00",
                "train_end": "2021-12-01T00:00:00",
                "val_start": "2022-01-01T00:00:00",
                "val_end": "2022-12-01T00:00:00",
            },
            {
                "fold": 1,
                "train_start": "2020-01-01T00:00:00",
                "train_end": "2022-12-01T00:00:00",
                "val_start": "2023-01-01T00:00:00",
                "val_end": "2023-12-01T00:00:00",
            },
        ],
    )


def test_a_holdout_fold_the_artifact_never_declares_is_accepted_when_its_rows_cover_it() -> None:
    # 中文说明
    # 曾使两条流程受阻的拒绝条件：产物无法声明留出折的时间边界，却已有覆盖该折的数据行。
    """The refusal that blocked two lanes: geometry the artifact cannot declare, rows it has."""
    _require_holdout_temporal_features(_mds(TIMESTAMPS), dict(HOLDOUT_SPLIT))


def test_an_artifact_that_stops_before_the_holdout_window_is_refused() -> None:
    # 中文说明
    # 应当拒绝的情形：覆盖范围检查有实质要求，并非绕过原有检查的手段。
    #
    # 如果数据行覆盖整个训练窗口，却完全没有覆盖评估窗口，留出集模型就会
    # 用实际特征拟合，却在特征全为空值的数据上评分。
    """The failure direction: coverage is a real check, not a way past the previous one.

    Rows through the training window and nothing over the evaluation window is exactly the
    state that would fit the holdout model on real features and then score it on nulls.
    """
    short = TIMESTAMPS.filter(TIMESTAMPS.lt(datetime(2023, 12, 1)))
    with pytest.raises(ValueError, match="not covered by the fold-scoped temporal artifact"):
        _require_holdout_temporal_features(_mds(short), dict(HOLDOUT_SPLIT))


def test_the_refusal_does_not_tell_a_reader_to_regenerate_stage_04() -> None:
    # 中文说明
    # 旧提示要求在锁定前先于阶段 04 生成留出折。
    #
    # 这恰恰是此处不该采取的操作：它会改变当初进行选择时所依据的摘要值，
    # 换来的却只是一项本检查根本不会读取的声明。拒绝继续时，如果建议的补救措施
    # 本身就会引入缺陷，还不如只报告拒绝。
    """The old message said to generate the holdout fold in stage 04 before locking.

    That is the one action that is wrong here: it moves a digest the
    selection was made under, and buys a declaration this check does not read. A refusal whose
    suggested remedy is a defect is worse than a bare refusal.
    """
    short = TIMESTAMPS.filter(TIMESTAMPS.lt(datetime(2023, 12, 1)))
    with pytest.raises(ValueError) as raised:
        _require_holdout_temporal_features(_mds(short), dict(HOLDOUT_SPLIT))
    assert "do NOT regenerate the artifact" in str(raised.value)


def test_a_case_study_without_fold_scoped_temporal_features_is_untouched() -> None:
    mds = _mds(TIMESTAMPS)
    mds.temporal_by_fold = None
    _require_holdout_temporal_features(mds, dict(HOLDOUT_SPLIT))
