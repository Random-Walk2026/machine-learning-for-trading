# 中文说明
# utils.modeling 中共用的横截面 IC 适配器的行为。
#
# 这些测试锁定了缺陷（#493）：如果某一天的预测值全部并列，
# 当天的 Spearman 相关系数就没有定义。ml4t-diagnostic 0.1.1 将其报告为 NaN，0.1.2 则报告为 null，
# 而 polars 的 `drop_nulls` 只移除后者。只要留下一个 NaN，整个序列的均值
# 就会变成 NaN，导致笔记本将其主要指标报告为 `nan`，
# 或任意选出一个模型，而整个过程都不会报错。
"""Behavior of the shared cross-sectional IC adapter in utils.modeling.

The defect these pin (#493): a date whose predictions all tie has an undefined
Spearman coefficient. ml4t-diagnostic 0.1.1 reports it as NaN and 0.1.2 as null,
and in polars `drop_nulls` removes only the second. One survivor turns the mean
of the entire series into NaN, so a notebook reports `nan` for its headline
metric, or selects an arbitrary model, with no error anywhere.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from utils.modeling import cross_sectional_ic_mean

N_ENTITIES = 12


def _date_block(day: str, predictions: np.ndarray, returns: np.ndarray):
    entities = np.array([f"S{i}" for i in range(len(predictions))])
    dates = np.array([day] * len(predictions))
    return dates, entities, predictions, returns


def _concat(*blocks):
    return tuple(np.concatenate(parts) for parts in zip(*blocks, strict=True))


def _ranked_block(day: str, *, tied: bool):
    ordered = np.arange(N_ENTITIES, dtype=float)
    predictions = np.full(N_ENTITIES, 0.5) if tied else ordered / 10.0
    returns = (ordered % 5) / 100.0
    return _date_block(day, predictions, returns)


def test_the_tied_date_really_is_undefined() -> None:
    # 中文说明
    # 下一个测试依赖这一前提：对于预测值全部并列的日期，该库无法计算 IC。
    #
    # 如果不检查这一前提，一旦某个版本的库开始给这些日期计算 IC，
    # 检验均值是否受污染的测试就会因错误的原因而通过，失去检验作用。
    """The case the next test relies on: the library cannot score a tied date.

    Without this, a library version that started scoring tied dates would make
    the poisoning test pass for the wrong reason and stop measuring anything.
    """
    import polars as pl
    from ml4t.diagnostic.metrics import cross_sectional_ic_series

    dates, entities, predictions, returns = _ranked_block("2020-01-02", tied=True)
    ic = cross_sectional_ic_series(
        pl.DataFrame({"timestamp": dates, "symbol": entities, "prediction": predictions}),
        pl.DataFrame({"timestamp": dates, "symbol": entities, "forward_return": returns}),
        pred_col="prediction",
        ret_col="forward_return",
        date_col="timestamp",
        entity_col="symbol",
        min_obs=10,
    )
    undefined = ic["ic"].null_count() + int(ic["ic"].is_nan().fill_null(False).sum())
    assert undefined == ic.height


def test_a_tied_date_does_not_poison_the_mean() -> None:
    # 中文说明
    # 如果某一天的 IC 未定义，就必须在计算均值时剔除该日，避免未定义值传播到均值中。
    """One undefined date must be dropped, not propagated into the average."""
    defined_only = _ranked_block("2020-01-01", tied=False)
    with_a_tied_date = _concat(defined_only, _ranked_block("2020-01-02", tied=True))

    dates, entities, predictions, returns = defined_only
    one_date = cross_sectional_ic_mean(returns, predictions, dates, entities)

    dates, entities, predictions, returns = with_a_tied_date
    two_dates = cross_sectional_ic_mean(returns, predictions, dates, entities)

    assert math.isfinite(two_dates)
    assert two_dates == pytest.approx(one_date)


def test_every_date_undefined_returns_nan_not_zero() -> None:
    # 中文说明
    # 始终预测同一个常数的模型没有可定义的 IC，NaN 正是用来表示这一点的。
    """A model that predicts one constant has no IC, and NaN is what says so."""
    dates, entities, predictions, returns = _concat(
        _ranked_block("2020-01-01", tied=True),
        _ranked_block("2020-01-02", tied=True),
    )

    assert math.isnan(cross_sectional_ic_mean(returns, predictions, dates, entities))


def test_min_obs_excludes_a_thin_cross_section() -> None:
    # 中文说明
    # 某日的观测数低于 min_obs 时，就不计算该日的 IC，因此各日观测数都不足的面板没有一天能算出 IC。
    """Below min_obs a date is not scored, so a thin panel scores no dates."""
    thin = 4
    ordered = np.arange(thin, dtype=float)
    dates, entities, predictions, returns = _date_block(
        "2020-01-01", ordered / 10.0, (ordered % 3) / 100.0
    )

    assert math.isnan(cross_sectional_ic_mean(returns, predictions, dates, entities, min_obs=10))
    assert math.isfinite(
        cross_sectional_ic_mean(returns, predictions, dates, entities, min_obs=thin)
    )


def test_a_nan_from_a_pre_0_1_2_library_is_still_filtered(monkeypatch) -> None:
    # 中文说明
    # 0.1.1 将某日未定义的 IC 报告为 NaN，而 `drop_nulls` 不会移除 NaN。
    #
    # pyproject 将最低版本设为 0.1.2，该版本改为报告 null。因此，如果不模拟
    # 旧版库，防护逻辑中处理 NaN 的分支就始终得不到检验。
    """0.1.1 reported an undefined date as NaN, and `drop_nulls` does not remove NaN.

    pyproject pins the 0.1.2 floor, which reports null instead, so without
    simulating the older library the NaN half of the guard is never exercised.
    """
    import polars as pl
    from ml4t.diagnostic import metrics as diagnostic_metrics

    def old_library_series(*_args, **_kwargs):
        return pl.DataFrame(
            {
                "timestamp": ["2020-01-01", "2020-01-02", "2020-01-03"],
                "n_obs": [N_ENTITIES] * 3,
                "ic": [0.2, float("nan"), -0.4],
            }
        )

    monkeypatch.setattr(diagnostic_metrics, "cross_sectional_ic_series", old_library_series)

    # 前提条件：对该数据框仅剔除 null 再求均值，结果确实为 NaN。
    assert math.isnan(old_library_series().drop_nulls("ic")["ic"].mean())

    dates, entities, predictions, returns = _ranked_block("2020-01-01", tied=False)
    assert cross_sectional_ic_mean(returns, predictions, dates, entities) == pytest.approx(-0.1)
