# 中文说明
# 标签缓冲期是一段时长，仅凭时长无法判断它按什么单位计数。
#
# 在股票日频面板中，`21D` 表示 21 个交易日。如果从留出集边界只减去 21 个自然日，
# 就会造成约六个交易日的数据泄漏。`sp500_options` 为
# `ret_to_expiry` 声明的 `35D` 确实是按自然日计算的期权剩余到期时间。如果按 35 个交易日计算，
# 就会剔除约七周的数据，而正确值是五周。实际使用中两种含义都存在，却都没有明确声明，
# 因此各调用方只能自行猜测，
# 无论选哪种解释，都会算错其中一类标签。
"""A label buffer is a duration, and the duration alone does not say what it counts.

`21D` on a daily equity panel means 21 sessions; subtracting 21 calendar days from the
holdout boundary leaks about six sessions into it. `sp500_options` declares `35D` for
`ret_to_expiry`, a genuine calendar horizon to option expiry; counting 35 sessions there
trims about seven weeks where five is correct. Both readings were live and neither was
declared, so every consumer guessed independently and each guess was wrong for one class
of label.
"""

from __future__ import annotations

import pytest

from utils.artifact_specs import DEFAULT_LABEL_BUFFER_UNIT, resolve_label_buffer_unit
from utils.cv_splits import _horizon_for_config, _purge_holdout_touching_validation


def test_the_default_is_sessions_because_that_is_what_a_D_buffer_already_meant() -> None:
    assert DEFAULT_LABEL_BUFFER_UNIT == "sessions"
    assert resolve_label_buffer_unit("etfs", "fwd_ret_21d", {"labels": {}}) == "sessions"


def test_setup_declares_the_unit_for_the_primary_label() -> None:
    setup = {"labels": {"primary": "ret_to_expiry", "buffer": "35D", "buffer_unit": "calendar"}}

    assert resolve_label_buffer_unit("sp500_options", "ret_to_expiry", setup) == "calendar"


def test_setup_declares_the_unit_per_variant() -> None:
    setup = {
        "labels": {
            "primary": "fwd_ret_5d",
            "variants": ["ret_to_expiry"],
            "variant_buffer_units": {"ret_to_expiry": "calendar"},
        }
    }

    assert resolve_label_buffer_unit("sp500_options", "fwd_ret_5d", setup) == "sessions"
    assert resolve_label_buffer_unit("sp500_options", "ret_to_expiry", setup) == "calendar"


def test_an_unknown_unit_is_refused_rather_than_read_as_the_default() -> None:
    setup = {"labels": {"primary": "ret_to_expiry", "buffer": "35D", "buffer_unit": "days"}}

    with pytest.raises(ValueError, match="buffer_unit is 'days'"):
        resolve_label_buffer_unit("sp500_options", "ret_to_expiry", setup)


def test_a_session_buffer_is_counted_and_a_calendar_one_is_not() -> None:
    # 中文说明
    # 传入整数时，划分器会按交易日计数；传入字符串时，它表示一段时长。
    """The int is what makes the splitter count sessions; the string is a duration."""
    assert _horizon_for_config("35D", calendar_id="NYSE", buffer_unit="sessions") == 35
    assert _horizon_for_config("35D", calendar_id="NYSE", buffer_unit="calendar") == "35D"


def test_without_a_calendar_there_are_no_sessions_to_count() -> None:
    assert _horizon_for_config("8h", calendar_id=None, buffer_unit="sessions") == "8h"
    assert _horizon_for_config("1D", calendar_id=None, buffer_unit="sessions") == "1D"


def test_the_purge_reads_the_same_declaration_as_the_fold_geometry() -> None:
    # 中文说明
    # 如果把按自然日定义的期限当作交易日数来清除样本，就会误删标签窗口根本未触及留出集的决策样本。
    """A calendar horizon purged as sessions removes decisions the label never reaches."""
    import numpy as np
    import pandas as pd

    sessions = pd.bdate_range("2020-11-02", "2021-01-29")
    val_idx = np.arange(len(sessions))
    boundary = "2021-01-01"

    as_sessions = _purge_holdout_touching_validation(
        val_idx,
        sessions,
        holdout_start=boundary,
        outcome_horizon="35D",
        calendar_id="NYSE",
        buffer_unit="sessions",
    )
    as_calendar = _purge_holdout_touching_validation(
        val_idx,
        sessions,
        holdout_start=boundary,
        outcome_horizon="35D",
        calendar_id="NYSE",
        buffer_unit="calendar",
    )

    assert len(as_sessions) < len(as_calendar)
    assert sessions[as_calendar[-1]] < pd.Timestamp(boundary) - pd.Timedelta("35D")
