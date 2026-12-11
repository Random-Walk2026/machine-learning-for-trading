# 中文说明
# 唯一的留出重训区间由哪些信息推导而来，以及推导过程会拒绝哪些输入。
#
# 留出集只评估一次，因此评估区间不能作为由笔记本自行选择的参数。这里的每个边界都依据已有声明确定：留出窗口来自案例自身的 ``evaluation`` 区块，训练起点来自模型选择所用的那组折，两者之间的间隔来自标签声明的缓冲期。
#
# 凡是待检验的值来自已有声明，这些测试都尽可能采用真实案例。如果测试夹具自行声明留出窗口，读取该夹具的推导过程自然会得到与之相符的结果。这样的测试即使遇到错误实现也会通过。
"""What the one holdout retraining interval is derived from, and what it refuses.

The holdout is evaluated once, so the interval it is evaluated over cannot be a parameter a
notebook chooses. Every boundary here comes from something already declared: the window from
the case study's own ``evaluation`` block, the training start from the fold set the selection
was made over, and the gap between them from the label's declared buffer.

These tests are written against real case studies rather than a fixture wherever the value
under test is a declared one. A fixture that declares its own holdout window would agree with
a derivation that read the fixture, which is the shape of test that passes on wrong code.
"""

from __future__ import annotations

from copy import deepcopy
from datetime import date, datetime
from typing import Any

import pandas as pd
import polars as pl
import pytest

from case_studies.research.holdout import build_holdout_cv
from utils.artifact_specs import load_setup_config

# generate_cv_splits 按从新到旧的顺序返回各折，陷阱就在这个顺序上。第 0 折的 train_start 是所有折中最晚的，因此直接读取 folds[0] 会让留出重训用上最短的历史，而它本应用上最长的历史。
FOLDS = [
    {
        "fold": 0,
        "train_start": "2005-03-31",
        "train_end": "2014-12-31",
        "val_start": "2015-02-27",
        "val_end": "2015-12-31",
    },
    {
        "fold": 1,
        "train_start": "2004-04-30",
        "train_end": "2014-02-28",
        "val_start": "2014-03-31",
        "val_end": "2015-01-30",
    },
    {
        "fold": 2,
        "train_start": "2003-05-30",
        "train_end": "2013-03-28",
        "val_start": "2013-04-30",
        "val_end": "2014-02-28",
    },
]


def _validation_spec(label: str = "fwd_ret_1m", folds: list[dict] | None = None) -> dict[str, Any]:
    return {
        "label": label,
        "family": "linear",
        "config_name": "ridge",
        "execution_tier": "canonical",
        "identity_version": 3,
        "resolved_spec_schema": "ml4t.resolved-spec/v1",
        "seed": 7,
        "computation": {
            "model": {"kind": "ridge"},
            "cv": {
                "identity": "validation-cv-identity",
                "request": {"source": "case_study_default"},
                "folds": deepcopy(folds if folds is not None else FOLDS),
            },
        },
    }


# 使用真实观测网格：基于交易日历的案例每周五个交易日，us_firm_characteristics 则取各月末。缓冲按网格计数，正是此处使正确封存区别于按日历缩短的封存。
SESSIONS = pd.bdate_range("2004-01-01", "2026-12-31")
MONTH_ENDS = pd.date_range("2004-01-31", "2026-12-31", freq="ME")


def _fold(cv: dict[str, Any]) -> dict[str, Any]:
    assert len(cv["folds"]) == 1, "a holdout is evaluated once, over one interval"
    return cv["folds"][0]


def test_the_evaluation_interval_is_the_case_studys_own_declared_holdout_window() -> None:
    setup = load_setup_config("us_firm_characteristics")
    declared = setup["evaluation"]

    fold = _fold(
        build_holdout_cv(
            _validation_spec(), case_study="us_firm_characteristics", timeline=MONTH_ENDS
        )
    )

    assert pd.Timestamp(fold["val_start"]) == pd.Timestamp(declared["holdout_start"])
    assert pd.Timestamp(fold["val_end"]) == pd.Timestamp(declared["holdout_end"])


def test_training_starts_at_the_earliest_fold_not_the_first_one_in_the_list() -> None:
    fold = _fold(
        build_holdout_cv(
            _validation_spec(), case_study="us_firm_characteristics", timeline=MONTH_ENDS
        )
    )

    earliest = min(pd.Timestamp(entry["train_start"]) for entry in FOLDS)
    assert pd.Timestamp(fold["train_start"]) == earliest
    # 核心断言：第 0 折的训练起点较晚，若根据清单位置而非实际边界取值，就会选错。
    assert pd.Timestamp(FOLDS[0]["train_start"]) > earliest
    assert pd.Timestamp(fold["train_start"]) != pd.Timestamp(FOLDS[0]["train_start"])


def test_the_buffer_is_counted_in_observations_not_calendar_time() -> None:
    # 中文说明
    # 将促使函数改写的原缺陷固化为行为检查。
    #
    # etfs 声明 `21D` 缓冲，每周五个交易日。直接减去 `pd.Timedelta("21 days")` 只留下约十五个交易日，缩短窗口又不容易察觉。`utils/cv_splits.py` 已将 D 缓冲换算为交易日，因果解析器也按观测计数；这里是同一封存的第三种构造，必须与前两者一致。
    """The defect this function was rewritten to remove, pinned as a property.

    etfs declares a `21D` buffer and trades a five-session week. Subtracting `pd.Timedelta("21
    days")` leaves about fifteen sessions - short, and short in the direction that looks fine,
    which is why `utils/cv_splits.py` already converts D-buffers to trading days and the causal
    resolver already counts observations. This is the third construction of the same seal and it
    has to agree with the other two.
    """
    cv = build_holdout_cv(_validation_spec("fwd_ret_21d"), case_study="etfs", timeline=SESSIONS)
    fold = _fold(cv)

    train_end = pd.Timestamp(fold["train_end"])
    val_start = pd.Timestamp(fold["val_start"])
    excluded = [d for d in SESSIONS if train_end < d < val_start]

    assert cv["request"]["label_buffer_steps"] == 21
    assert len(excluded) == 21, "the seal must span 21 observations, not 21 calendar days"
    assert train_end < val_start

    # 明确列出直接按日历减法会得到的结果，区分两种做法。
    calendar_end = val_start - pd.Timedelta(load_setup_config("etfs")["labels"]["buffer"])
    assert train_end < calendar_end, (
        "a calendar-day subtraction lands later than the observation count, which is exactly the "
        "under-buffering that puts the last training label inside the holdout"
    )


def test_a_month_buffer_on_a_monthly_panel_is_one_observation() -> None:
    # 中文说明
    # 相反方向的错误：按单位的默认换算把 `1M` 当作 21 个观测。
    #
    # `embargo_from_buffer` 拒绝直接用月份除以观测步长，另一分支使用 periods_per_year。若在这里回退到按单位的默认值，us_firm_characteristics 的月度面板会被封存 21 个月，而它自身的因果笔记本将相同缓冲解析为 1。
    """The mirror failure: per-unit defaults read `1M` as 21 observations.

    `embargo_from_buffer` refuses to divide a month by an observation step, and its other branch
    takes periods_per_year. Falling through to the per-unit default there makes the seal 21 months
    long on us_firm_characteristics, whose panel is monthly and whose own causal notebook resolves
    the same buffer to 1.
    """
    cv = build_holdout_cv(
        _validation_spec(), case_study="us_firm_characteristics", timeline=MONTH_ENDS
    )
    fold = _fold(cv)

    assert cv["request"]["label_buffer_steps"] == 1
    assert cv["request"]["periods_per_year"] == 12
    excluded = [
        d
        for d in MONTH_ENDS
        if pd.Timestamp(fold["train_end"]) < d < pd.Timestamp(fold["val_start"])
    ]
    assert len(excluded) == 1


def test_a_buffer_shorter_than_the_outcome_horizon_is_refused_as_a_leak(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from case_studies.research import holdout as module

    monkeypatch.setattr(
        "utils.artifact_specs.resolve_label_buffer", lambda *a, **k: "5D", raising=True
    )
    monkeypatch.setattr(
        "utils.artifact_specs.resolve_label_horizon", lambda *a, **k: "21D", raising=True
    )
    assert module.build_holdout_cv is build_holdout_cv

    with pytest.raises(ValueError, match="shorter than the outcome horizon"):
        build_holdout_cv(_validation_spec("fwd_ret_21d"), case_study="etfs", timeline=SESSIONS)


def test_a_case_study_with_no_declared_holdout_window_is_refused_by_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "case_studies.utils.cv_window.canonical_window", lambda *a, **k: None, raising=True
    )

    with pytest.raises(ValueError, match="declares no holdout window"):
        build_holdout_cv(
            _validation_spec(), case_study="us_firm_characteristics", timeline=MONTH_ENDS
        )


def test_an_empty_training_interval_is_refused_rather_than_produced() -> None:
    # 各折起点均晚于留出缓冲边界，因而没有历史可供重训。
    late = [
        {**fold, "train_start": "2015-12-30", "train_end": "2015-12-31"} for fold in deepcopy(FOLDS)
    ]

    with pytest.raises(ValueError, match="holdout training interval is empty"):
        build_holdout_cv(
            _validation_spec(folds=late),
            case_study="us_firm_characteristics",
            timeline=MONTH_ENDS,
        )


def test_a_spec_with_no_resolved_folds_is_refused() -> None:
    spec = _validation_spec()
    spec["computation"]["cv"]["folds"] = []

    with pytest.raises(ValueError, match="no resolved validation folds"):
        build_holdout_cv(spec, case_study="us_firm_characteristics", timeline=MONTH_ENDS)


def test_folds_missing_a_boundary_are_named_rather_than_read_as_none() -> None:
    spec = _validation_spec()
    del spec["computation"]["cv"]["folds"][1]["train_start"]

    with pytest.raises(ValueError, match=r"missing boundaries: \['train_start'\]"):
        build_holdout_cv(spec, case_study="us_firm_characteristics", timeline=MONTH_ENDS)


def test_the_derived_interval_is_a_new_one_and_not_the_validation_interval() -> None:
    # 中文说明
    # 若所得区间与验证期区间相同，便不能视为留出重训。
    #
    # 训练标识包含交叉验证区块。若推导原样返回验证期区间，留出运行就会登记在验证训练哈希下，复用登记库中原模型，实际并未重拟合。下游只见 ``split='holdout'``，无法察觉所用模型是在参考其评判折的情况下选出的。因此要明确断言训练标识发生改变。
    """The derivation is only a retrain if the interval it produces is a different interval.

    The training identity is computed over the CV block, so a derivation that returned the
    validation interval unchanged would register the holdout under the validation training hash
    and serve the already-fitted model from the registry. The refit would not happen, and
    nothing downstream would say so - the prediction set would carry ``split='holdout'`` and a
    model chosen while looking at the folds it is being judged against. Asserting that the
    identity moves is what makes that failure loud.
    """
    validation = _validation_spec()
    holdout_cv = build_holdout_cv(
        validation, case_study="us_firm_characteristics", timeline=MONTH_ENDS
    )

    assert holdout_cv["split"] == "holdout"
    assert holdout_cv["identity"] != validation["computation"]["cv"]["identity"]
    assert holdout_cv["folds"] != validation["computation"]["cv"]["folds"]


class _TemporalStub:
    # 中文说明
    # 仅提供 ``_require_holdout_temporal_features`` 实际读取的字段。
    #
    # 检查的是日期覆盖：产物是否含有本次运行训练与评估日期的行。因此替身需提供行本身，不能只有声明的折边界。`temporal_rows` 将折 ID 映射到产物在该折实际拥有的时间戳。
    """The fields ``_require_holdout_temporal_features`` reads, and nothing else.

    The check asks COVERAGE - does the artifact hold rows spanning the dates this run trains
    and evaluates on - so the stub carries the rows themselves rather than only the declared
    fold boundaries. `temporal_rows` maps a fold id to the timestamps the artifact holds for it.
    """

    def __init__(
        self,
        artifact_splits: list[dict[str, Any]] | None,
        temporal_rows: dict[int, list[Any]] | None = None,
    ) -> None:
        rows = temporal_rows or {}
        self.dataset = pl.DataFrame({"timestamp": _MONTH_ENDS_DT})
        self.date_col = "timestamp"
        self.temporal_by_fold = (
            pl.DataFrame(
                {
                    "fold": [fold for fold, dates in rows.items() for _ in dates],
                    "timestamp": [value for dates in rows.values() for value in dates],
                },
                schema={"fold": pl.Int64, "timestamp": pl.Datetime("us")},
            )
            if artifact_splits is not None
            else None
        )
        self.temporal_keys = ("symbol", "timestamp") if artifact_splits is not None else ()
        self.temporal_feature_names = ("kalman_trend", "arima_forecast") if artifact_splits else ()
        self.temporal_artifact_splits = artifact_splits or []


_MONTH_ENDS_DT = pl.datetime_range(
    pl.datetime(2010, 1, 31), pl.datetime(2021, 12, 31), interval="1mo", eager=True
)


_VALIDATION_FOLD_0 = {
    "fold": 0,
    "train_start": "2010-01-31",
    "train_end": "2014-12-31",
    "val_start": "2015-01-31",
    "val_end": "2015-12-31",
}


def test_a_holdout_reusing_a_validation_fold_id_is_refused_on_that_folds_rows() -> None:
    # 中文说明
    # 隐蔽情形：`locked_holdout_split` 默认用折 ID 0，而第 0 折确实存在。
    #
    # 连接按折生成的时序特征时就会成功，但实际接入验证折 0 的训练窗口拟合的特征，而该窗口比留出区间早数年结束。程序不报错，却用错误版本的特征计算留出成绩。
    #
    # 按实际行检查覆盖可检出该问题：第 0 折的记录止于 2015 年，留出评估覆盖 2020–2021 年，产物没有评估需要的记录。
    """The silent case: `locked_holdout_split` defaults the fold id to 0, and fold 0 exists.

    The join against fold-scoped temporal features would then succeed against features fitted
    on validation fold 0's training window, which ends years before the holdout interval
    starts. Nothing raises, and the holdout number is computed from the wrong feature vintage.

    Coverage catches it on the rows rather than on the declared boundaries: fold 0's rows stop
    in 2015 and the holdout is evaluated over 2020-2021, so the artifact does not hold what the
    run would be scored on.
    """
    from case_studies.utils.linear import _require_holdout_temporal_features

    holdout = dict(_VALIDATION_FOLD_0)
    holdout.update(
        train_start="2010-01-31",
        train_end="2019-12-31",
        val_start="2020-01-31",
        val_end="2021-12-31",
    )
    fold_0_rows = [
        value for value in _MONTH_ENDS_DT if value <= datetime.fromisoformat("2015-12-31")
    ]

    with pytest.raises(ValueError, match="not covered by the fold-scoped temporal artifact"):
        _require_holdout_temporal_features(
            _TemporalStub([_VALIDATION_FOLD_0], {0: fold_0_rows}), holdout
        )


def test_a_holdout_fold_absent_from_the_artifact_is_refused() -> None:
    # 中文说明
    # 相反情形：全新折 ID 什么也连接不到，模型会用全空特征拟合。
    """The other direction: a fresh id joins nothing and the model fits on all-null features."""
    from case_studies.utils.linear import _require_holdout_temporal_features

    holdout = dict(_VALIDATION_FOLD_0, fold=8, val_start="2020-01-31", val_end="2021-12-31")
    fold_0_rows = [
        value for value in _MONTH_ENDS_DT if value <= datetime.fromisoformat("2015-12-31")
    ]

    with pytest.raises(ValueError, match="not covered by the fold-scoped temporal artifact"):
        _require_holdout_temporal_features(
            _TemporalStub([_VALIDATION_FOLD_0], {0: fold_0_rows}), holdout
        )


def test_a_case_study_without_fold_scoped_temporal_features_is_not_refused() -> None:
    # 中文说明
    # 前两个拒绝测试的反向对照：不适用该约束的案例不能被阻塞，否则保护会一概拒绝所有留出运行。
    """The failure direction of the two above: the check must not block a case study it
    does not apply to, or it would refuse every holdout rather than the unsafe ones."""
    from case_studies.utils.linear import _require_holdout_temporal_features

    holdout = dict(_VALIDATION_FOLD_0, fold=8, val_start="2020-01-31", val_end="2021-12-31")

    _require_holdout_temporal_features(_TemporalStub(None), holdout)


def test_the_gap_is_the_case_studys_widest_buffer_whatever_label_is_selected() -> None:
    # 中文说明
    # 每个折只有一套边界，只有采用最宽的缓冲期才安全。
    #
    # 按折保存的时序特征产物为每个折 ID 记录一套边界。在折内拟合的特征，其 `train_end` 决定了拟合时能看到哪个日期为止的信息。如果按 fx_pairs 主标签的 `1D` 缓冲期构建折，再将这个折交给 `fwd_ret_21d` 模型，模型训练行中的特征就会用到超出该模型自身 `train_end` 二十个交易日的数据。这正是设置缓冲期要防止的泄漏，只是这次泄漏来自特征而非标签。
    #
    # fx_pairs 可以区分这两种推导方法。它的主标签声明 `1D`，一个变体标签声明 `21D`。只读取当前所选标签的实现会在这里返回 1，读取整个案例配置的实现则会返回 21。
    """One fold, one geometry, and the only safe one is the widest.

    The fold-scoped temporal artifact carries a single set of boundaries per fold id, and a
    fold-fitted feature's `train_end` is what that feature knows. A fold built on fx_pairs'
    primary `1D` buffer and then handed to a `fwd_ret_21d` model would give that model training
    rows whose features were fitted twenty sessions past its own `train_end` - the leak the
    buffer exists to prevent, arriving through the feature rather than the label.

    fx_pairs is the discriminating case: its primary declares `1D` and a variant declares `21D`,
    so a derivation that read the selected label would return 1 here and a derivation that reads
    the case study would return 21.
    """
    for label in ("fwd_ret_1d", "fwd_ret_5d", "fwd_ret_21d"):
        cv = build_holdout_cv(_validation_spec(label), case_study="fx_pairs", timeline=SESSIONS)
        assert cv["request"]["label_buffer"] == "21D", label
        assert cv["request"]["label_buffer_label"] == "fwd_ret_21d", label
        assert cv["request"]["label_buffer_steps"] == 21, label

    # 因此所有标签应得到同一边界，这个共用折才能安全使用。
    boundaries = {
        _fold(build_holdout_cv(_validation_spec(label), case_study="fx_pairs", timeline=SESSIONS))[
            "train_end"
        ]
        for label in ("fwd_ret_1d", "fwd_ret_5d", "fwd_ret_21d")
    }
    assert len(boundaries) == 1


def test_no_case_study_declares_an_outcome_horizon_its_widest_buffer_cannot_cover() -> None:
    # 中文说明
    # 跨度检查读取所选标签，增大缓冲只会让这个约束更易满足。
    #
    # 取案例所有标签缓冲期的最大值，必然至少达到各标签自身的要求。拒绝逻辑原本就将每个标签与这一要求比较。这里在九个案例上全面断言，因为此检查是防止间隔太短导致留出泄漏的关口。
    """The horizon check reads the selected label, so widening the buffer can only relax it.

    Taking the maximum over a case study's labels returns at least each label's own buffer, and
    the refusal already compared every label against that. Asserted across the nine rather than
    argued, because the refusal is what stands between a short gap and a leaked holdout.
    """
    from case_studies.research.holdout import widest_label_buffer
    from utils.artifact_specs import resolve_label_horizon
    from utils.cv_splits import normalize_label_buffer

    case_studies = [
        "fx_pairs",
        "cme_futures",
        "crypto_perps_funding",
        "etfs",
        "sp500_options",
        "us_firm_characteristics",
        "sp500_equity_option_analytics",
        "nasdaq100_microstructure",
        "us_equities_panel",
    ]
    for case_study in case_studies:
        setup = load_setup_config(case_study)
        buffer, _ = widest_label_buffer(case_study, setup)
        widest = pd.Timedelta(normalize_label_buffer(buffer))
        labels = setup["labels"]
        for label in [labels["primary"], *labels.get("variants", [])]:
            horizon = resolve_label_horizon(case_study, label, setup)
            if not horizon:
                continue
            assert pd.Timedelta(normalize_label_buffer(horizon)) <= widest, (
                f"{case_study}/{label} declares an outcome horizon longer than the widest "
                "buffer any of its labels declares, so its last training label resolves "
                "inside the holdout"
            )


def test_a_midnight_boundary_is_written_as_a_date_because_the_panel_carries_dates() -> None:
    # 中文说明
    # `2023-11-29T00:00:00` 无法直接读回 `Date` 列，Polars 会返回空值。
    #
    # 各日频面板以 `Date` 存日期，输出带时分秒的字符串会让实际消费端无法读取推导出的折，而错误消息只报“locked holdout CV contains an invalid boundary”，未提示格式原因。
    """`2023-11-29T00:00:00` cannot be read back into a `Date` column - Polars returns null.

    Every daily panel stores its dates as `Date`, so a datetime rendering made the derived
    fold unreadable by the consumer it was written for, and the refusal named the symptom
    ("locked holdout CV contains an invalid boundary") rather than the format.
    """
    fold = _fold(build_holdout_cv(_validation_spec(), case_study="fx_pairs", timeline=SESSIONS))

    for name in ("train_start", "train_end", "val_start", "val_end"):
        assert "T" not in fold[name], (
            f"{name}={fold[name]!r} carries a time of day that a daily panel cannot represent"
        )
        assert pd.Timestamp(fold[name]).time() == pd.Timestamp("00:00:00").time()


def _daily_panel() -> Any:
    import polars as pl

    dates = pd.date_range("2011-01-04", "2025-12-31", freq="B")
    return pl.DataFrame({"timestamp": [d.date() for d in dates], "symbol": ["EURUSD"] * len(dates)})


def _holdout_spec(**boundaries: str) -> dict[str, Any]:
    return {
        "label": "fwd_ret_1d",
        "computation": {
            "cv": {
                "split": "holdout",
                "folds": [{"fold": 8, **boundaries}],
            }
        },
    }


@pytest.mark.parametrize(
    "rendering",
    [
        pytest.param(
            {
                "train_start": "2011-01-04",
                "train_end": "2023-11-29",
                "val_start": "2024-01-01",
                "val_end": "2025-12-31",
            },
            id="date",
        ),
        pytest.param(
            {
                "train_start": "2011-01-04T00:00:00",
                "train_end": "2023-11-29T00:00:00",
                "val_start": "2024-01-01T00:00:00",
                "val_end": "2025-12-31T00:00:00",
            },
            id="datetime",
        ),
    ],
)
def test_the_consumer_reads_either_rendering_of_the_same_midnight_boundary(
    rendering: dict[str, str],
) -> None:
    # 中文说明
    # 两种形式都是 ISO 字符串，但 `strict=False` 的类型转换将其中一种读成空值。
    #
    # 该空值与从未记录过的边界无法区分，所以实际是格式不同，却报“invalid boundary”。显式解析可兼容生产端的不同输出形式。
    """Both are ISO strings, and a `strict=False` cast read one of them as null.

    That null was indistinguishable from a boundary that was never recorded, so the
    refusal said "invalid boundary" for what was a disagreement about format. Parsing
    makes the consumer robust to whichever rendering a producer sends.
    """
    from case_studies.research.models import locked_holdout_split

    resolved = locked_holdout_split(
        _holdout_spec(**rendering), _daily_panel(), "timestamp", "fx_pairs"
    )
    fold = resolved["folds"][0] if "folds" in resolved else resolved

    assert pd.Timestamp(fold["train_end"]) == pd.Timestamp("2023-11-29")
    assert pd.Timestamp(fold["val_start"]) == pd.Timestamp("2024-01-01")


def test_a_boundary_that_is_not_a_date_at_all_is_named_rather_than_read_as_none() -> None:
    from case_studies.research.models import locked_holdout_split

    with pytest.raises(ValueError, match="not an ISO date or datetime"):
        locked_holdout_split(
            _holdout_spec(
                train_start="the beginning",
                train_end="2023-11-29",
                val_start="2024-01-01",
                val_end="2025-12-31",
            ),
            _daily_panel(),
            "timestamp",
            "fx_pairs",
        )


def _intraday_panel(tz: str | None) -> Any:
    import polars as pl

    stamps = pd.date_range("2022-01-01 00:00", "2025-12-31 23:00", freq="h", tz=tz)
    return pl.DataFrame(
        {"timestamp": stamps.to_pydatetime().tolist(), "symbol": ["BTCUSDT"] * len(stamps)}
    )


@pytest.mark.parametrize("tz", [None, "UTC"], ids=["naive", "aware"])
def test_a_date_only_val_end_covers_the_whole_final_session_on_an_intraday_panel(
    tz: str | None,
) -> None:
    # 中文说明
    # 当比较上界取结束日期的零点时，`timestamp <= val_end` 会丢掉末交易日的全部日内柱。
    #
    # 若配置只写结束日期，则应包含整天。日频面板的柱在零点，两种理解恰好一致；只有日内面板会出问题。上次漏检使 nasdaq100_microstructure 损失 38,610 行。
    """`timestamp <= val_end` at midnight drops every bar of the last session.

    A configured end date means the whole of that date. On a daily panel the bar sits at
    midnight and the two readings agree, which is why this only shows on an intraday
    panel - and it cost nasdaq100_microstructure 38,610 rows the last time it was missed.
    """
    from case_studies.research.models import locked_holdout_split

    panel = _intraday_panel(tz)
    resolved = locked_holdout_split(
        _holdout_spec(
            train_start="2022-01-01T00:00:00",
            train_end="2023-12-30T23:00:00",
            val_start="2024-01-01",
            val_end="2025-12-31",
        ),
        panel,
        "timestamp",
        "fx_pairs",
    )
    fold = resolved["folds"][0] if "folds" in resolved else resolved
    val_end = pd.Timestamp(fold["val_end"])

    assert val_end > pd.Timestamp("2025-12-31 23:00", tz=tz), (
        f"val_end={val_end} excludes the final session's own bars"
    )


# --- 覆盖范围：推导出的留出折确实能够满足的检查 ---
#
# 上面的两种拒绝适用于验证折，其划分已由阶段 04 产物记录。对留出折却形成循环：折是在加锁时推导，产物原本没有声明它；若为声明它而重建产物，会改变锁所固定、也是作选择时所用的 sha256。于是所有使用潜在因子或折内特征的留出运行都会被拒绝。
#
# `require_fold_scoped_temporal_holdout_coverage` 改问一个数据能回答的问题：产物中的行是否覆盖这个折的训练与评估日期？下面既验证覆盖充分时会接受，也验证它不弱于取代的折 ID 检查。


# 全部使用 `declared_folds=[]`。这与现有磁盘上按折产物相同，没有声明折划分，因而需要覆盖检查。若有声明，还能断言估计器的 `train_end` 早于评估窗口起点；该项由 tests/test_temporal_fold_declaration.py 检验。


def _coverage_split(**overrides: Any) -> dict[str, Any]:
    return {
        "fold": 2,
        "train_start": "2017-01-05T00:00:00",
        "train_end": "2020-12-16T00:00:00",
        "val_start": "2021-01-01T00:00:00",
        "val_end": "2021-12-31T00:00:00",
        **overrides,
    }


def test_a_covered_holdout_fold_is_accepted_and_a_gap_in_it_is_not() -> None:
    # 中文说明
    # 用同一产物覆盖可以接受的情况及四种覆盖不足的情形。
    """The accept case and the four ways coverage fails, on one artifact."""
    import polars as pl

    from case_studies.research.cv import require_fold_scoped_temporal_holdout_coverage

    split = _coverage_split()
    dates = [date(2019, 1, 2), date(2021, 1, 4), date(2021, 12, 30)]
    artifact = pl.DataFrame({"fold": [2, 2, 2], "timestamp": dates})
    source = pl.Series("timestamp", dates)

    require_fold_scoped_temporal_holdout_coverage(
        split, artifact, source_timeline=source, declared_folds=[]
    )

    # val_end 若晚于最后交易日，只是日历造成。所需终点是窗口内最后一个来源观测，不必恰好等于日历边界。
    require_fold_scoped_temporal_holdout_coverage(
        _coverage_split(val_end="2022-01-01T00:00:00"),
        artifact,
        source_timeline=source,
        declared_folds=[],
    )

    with pytest.raises(ValueError, match="temporal date coverage"):
        require_fold_scoped_temporal_holdout_coverage(
            split, artifact.head(2), source_timeline=source, declared_folds=[]
        )
    with pytest.raises(ValueError, match="no holdout fold"):
        require_fold_scoped_temporal_holdout_coverage(
            split,
            artifact.with_columns(pl.lit(1).alias("fold")),
            source_timeline=source,
            declared_folds=[],
        )
    with pytest.raises(ValueError, match="no requested training rows"):
        require_fold_scoped_temporal_holdout_coverage(
            split, artifact.tail(2), source_timeline=source, declared_folds=[]
        )
    with pytest.raises(ValueError, match="no observations in the holdout evaluation window"):
        require_fold_scoped_temporal_holdout_coverage(
            split, artifact, source_timeline=source.head(1), declared_folds=[]
        )


def test_a_hole_in_the_middle_of_a_covered_range_is_still_a_gap() -> None:
    # 中文说明
    # 仅覆盖两个端点还不够。连接按日期进行，窗口内部若有日期缺口，对应观测行连接得到的特征值就会为空。
    """Endpoints alone are not coverage: the join is per date, so an interior hole nulls rows."""
    import polars as pl

    from case_studies.research.cv import require_fold_scoped_temporal_holdout_coverage

    source = pl.Series("timestamp", pl.date_range(date(2021, 1, 1), date(2021, 1, 20), eager=True))
    split = _coverage_split(
        train_start="2021-01-01T00:00:00",
        train_end="2021-01-10T00:00:00",
        val_start="2021-01-11T00:00:00",
        val_end="2021-01-20T00:00:00",
    )
    missing = source.filter(~source.is_in([date(2021, 1, 5), date(2021, 1, 15)]))
    artifact = pl.DataFrame({"fold": [2] * missing.len(), "timestamp": missing})

    with pytest.raises(ValueError, match="temporal date coverage"):
        require_fold_scoped_temporal_holdout_coverage(
            split, artifact, source_timeline=source, declared_folds=[]
        )


def test_an_artifact_one_session_short_of_the_window_end_is_refused() -> None:
    # 中文说明
    # 最难察觉的情形：其他检查均通过，实际留出评估期却变短。
    """The quiet one: everything else passes and the holdout evaluates a shorter period."""
    import polars as pl

    from case_studies.research.cv import require_fold_scoped_temporal_holdout_coverage

    source = pl.Series("timestamp", pl.date_range(date(2021, 1, 1), date(2021, 1, 21), eager=True))
    split = _coverage_split(
        train_start="2021-01-01T00:00:00",
        train_end="2021-01-01T00:00:00",
        val_start="2021-01-02T00:00:00",
        val_end="2021-01-21T00:00:00",
    )
    short = source.filter(source != date(2021, 1, 21))
    artifact = pl.DataFrame({"fold": [2] * short.len(), "timestamp": short})

    with pytest.raises(ValueError, match="evaluation endpoint"):
        require_fold_scoped_temporal_holdout_coverage(
            split, artifact, source_timeline=source, declared_folds=[]
        )


def test_coverage_refuses_both_cases_the_fold_id_check_refuses() -> None:
    # 中文说明
    # 留出路径上，覆盖检查取代了 ID 检查，因此不能比原检查宽松。
    #
    # `_VALIDATION_FOLD_0` 对应两种情况：留出折复用验证折 ID，连接到留出窗口前数年拟合的特征；或者用了产物从未记录的新 ID，完全连不到特征。这里均依据真实数据覆盖拒绝，因而也能接受确实具备所需特征的折。
    """Coverage replaces the id check on the holdout path, so it must not be weaker than it.

    The two cases are `_VALIDATION_FOLD_0`'s: a holdout fold that reuses a validation fold's id
    (which joins features fitted years before the holdout window), and one with a fresh id the
    artifact never recorded (which joins nothing). Both are refused here on the data rather than
    on the label, which is why the same check can also pass a fold the artifact does cover.
    """
    import polars as pl

    from case_studies.research.cv import require_fold_scoped_temporal_holdout_coverage

    fold_0_dates = pl.date_range(date(2010, 1, 31), date(2015, 12, 31), "1mo", eager=True)
    artifact = pl.DataFrame({"fold": [0] * fold_0_dates.len(), "timestamp": fold_0_dates})
    source = pl.Series(
        "timestamp", pl.date_range(date(2010, 1, 31), date(2021, 12, 31), "1mo", eager=True)
    )
    holdout = {
        "train_start": "2010-01-31T00:00:00",
        "train_end": "2019-12-31T00:00:00",
        "val_start": "2020-01-31T00:00:00",
        "val_end": "2021-12-31T00:00:00",
    }

    # 复用 ID：虽有行，却在 2015 年截止，既没覆盖训练末段，也没覆盖评估窗口。
    with pytest.raises(ValueError, match=r"fold 0 train: temporal date coverage 72/120"):
        require_fold_scoped_temporal_holdout_coverage(
            {**holdout, "fold": 0}, artifact, source_timeline=source, declared_folds=[]
        )

    # 全新 ID：没有任何行可连接。
    with pytest.raises(ValueError, match="no holdout fold 8"):
        require_fold_scoped_temporal_holdout_coverage(
            {**holdout, "fold": 8}, artifact, source_timeline=source, declared_folds=[]
        )


# --- 训练起点下限：“最长历史”取决于特征可得性 ---
#
# build_holdout_cv 将留出训练起点设在最早验证折的起点，使最终拟合获得尽可能长的历史。但若配置使用按折生成的模型特征，生产者那一折以前根本没有特征历史，再往前训练只会拟合空列，与参与排名的估计器不同。因此需以特征生产窗口约束最早起点。


def test_a_floor_later_than_the_earliest_fold_moves_the_training_start() -> None:
    earliest = min(pd.Timestamp(entry["train_start"]) for entry in FOLDS)
    floor = earliest + pd.Timedelta(days=400)

    cv = build_holdout_cv(
        _validation_spec(),
        case_study="us_firm_characteristics",
        timeline=MONTH_ENDS,
        train_start_floor=floor,
    )
    fold = _fold(cv)

    assert pd.Timestamp(fold["train_start"]) == floor
    assert pd.Timestamp(fold["train_start"]) > earliest
    # 记录该值，方便读者从锁定规格中看出窗口来自生产者。
    assert cv["request"]["train_start_floor"] == floor.date().isoformat()


def test_a_floor_earlier_than_the_earliest_fold_changes_nothing_at_all() -> None:
    # 中文说明
    # 同时检查标识：无需截断的规格，其哈希应与改动前相同。
    """Including the identity: a spec that needed no clamp must hash as it did before this."""
    earliest = min(pd.Timestamp(entry["train_start"]) for entry in FOLDS)
    unclamped = build_holdout_cv(
        _validation_spec(), case_study="us_firm_characteristics", timeline=MONTH_ENDS
    )
    clamped = build_holdout_cv(
        _validation_spec(),
        case_study="us_firm_characteristics",
        timeline=MONTH_ENDS,
        train_start_floor=earliest - pd.Timedelta(days=400),
    )

    assert _fold(clamped) == _fold(unclamped)
    assert clamped["identity"] == unclamped["identity"]
    assert "train_start_floor" not in clamped["request"]
    assert "train_start_floor" not in unclamped["request"]


def test_a_floor_that_swallows_the_training_interval_is_refused_not_silently_empty() -> None:
    fold = _fold(
        build_holdout_cv(
            _validation_spec(), case_study="us_firm_characteristics", timeline=MONTH_ENDS
        )
    )
    with pytest.raises(ValueError, match="holdout training interval is empty"):
        build_holdout_cv(
            _validation_spec(),
            case_study="us_firm_characteristics",
            timeline=MONTH_ENDS,
            train_start_floor=pd.Timestamp(fold["train_end"]) + pd.Timedelta(days=1),
        )


def test_a_reduced_fold_list_numbers_the_holdout_over_a_fold_that_still_exists() -> None:
    # 中文说明
    # 留出 ID 在传入的折 ID 集合之后取下一号，故生产者必须传入完整集合。
    #
    # `04_model_based_features` 每折写一行，并接受 `MAX_FOLDS` 参数来缩短精简运行所遍历的列表。若从截短的列表推导留出折，会误用某个正式验证折已占用的 ID，在消费者视作验证数据的 ID 下写入留出日期的行。模式和行数均不变，不会报错，却发生了泄漏。
    #
    # 这里陈述生产者必须满足的性质，但不能直接使笔记本失败。因此笔记本用完整的 `raw_folds` 集合推导几何划分，而实际检验还需运行缩减的阶段 04。当前 `tests/overrides.yaml` 未给 `fx_pairs/04_model_based_features` 声明 `MAX_FOLDS`，故没有缩减运行覆盖此处。
    """The id is one past the folds it is GIVEN, so a producer must hand it the complete set.

    `04_model_based_features` writes one row per fold and takes a `MAX_FOLDS` parameter that
    truncates the list a reduced run iterates. Deriving the holdout fold from the truncated
    list numbers it with an id a canonical validation fold owns, and the artifact then carries
    holdout-dated rows under a fold id every consumer joins as validation data. Nothing raises:
    the row counts and the schema are unchanged, and the leak is silent.

    This states the property that obliges the producer. It cannot fail on the notebook, which
    is why the notebook derives its geometry from the complete `raw_folds` set and why the
    executable check belongs in a reduced run of stage 04 - `tests/overrides.yaml` declares no
    `MAX_FOLDS` for `fx_pairs/04_model_based_features` today, so no reduced run exercises it.
    """
    canonical_ids = {int(entry["fold"]) for entry in FOLDS}
    reduced = deepcopy(FOLDS[:2])

    complete_id = int(
        _fold(
            build_holdout_cv(
                _validation_spec(), case_study="us_firm_characteristics", timeline=MONTH_ENDS
            )
        )["fold"]
    )
    reduced_id = int(
        _fold(
            build_holdout_cv(
                _validation_spec(folds=reduced),
                case_study="us_firm_characteristics",
                timeline=MONTH_ENDS,
            )
        )["fold"]
    )

    assert complete_id == max(canonical_ids) + 1
    assert complete_id not in canonical_ids
    # 直接重现风险：截短的列表会产生仍被某个已省略验证折占用的 ID。
    assert reduced_id in canonical_ids


# crypto_perps_funding 自身网格使用带时区的 8 小时结算时点，与各日内案例面板一致。测试现场构造，便于在新克隆仓库运行。
SETTLEMENTS = pd.date_range("2020-01-01 08:00", "2025-12-31 08:00", freq="8h", tz="UTC")

CRYPTO_FOLDS = [
    {
        "fold": 0,
        "train_start": "2021-01-01 00:00:00+00:00",
        "train_end": "2022-12-31 08:00:00+00:00",
        "val_start": "2023-01-01 00:00:00+00:00",
        "val_end": "2023-12-31 08:00:00+00:00",
    },
    {
        "fold": 1,
        "train_start": "2020-01-02 00:00:00+00:00",
        "train_end": "2021-12-31 08:00:00+00:00",
        "val_start": "2022-01-01 00:00:00+00:00",
        "val_end": "2022-12-31 16:00:00+00:00",
    },
]


def test_an_intraday_panel_derives_its_holdout_rather_than_raising_on_the_comparison() -> None:
    # 中文说明
    # 边界只含日期，观测则是带时区的具体时刻。
    #
    # `evaluation.holdout_start` 是日期，解析后无时区；日内面板有时区，pandas 不会猜测时区来比较两者。原推导在开始计算前就抛出 `Cannot compare tz-naive and tz-aware timestamps`，所有带时区的案例都无法构造留出折。日频案例的面板无时区，故没有暴露这一问题。
    """The boundaries are dates and the observations are tz-aware moments.

    `evaluation.holdout_start` is a date, so it parses tz-naive; an intraday panel carries
    tz-aware stamps, and pandas refuses to compare the two rather than assuming a zone. The
    derivation raised `Cannot compare tz-naive and tz-aware timestamps` before it computed
    anything, which is why no tz-aware case study could produce a holdout fold at all. Every
    daily case study escaped it because its panel is tz-naive.
    """
    declared = load_setup_config("crypto_perps_funding")["evaluation"]

    cv = build_holdout_cv(
        _validation_spec(label="fwd_ret_8h", folds=CRYPTO_FOLDS),
        case_study="crypto_perps_funding",
        timeline=SETTLEMENTS,
        label="fwd_ret_8h",
    )
    fold = _fold(cv)

    assert pd.Timestamp(fold["val_start"]).date() == pd.Timestamp(declared["holdout_start"]).date()
    # 已声明终点是日期，面板每八小时一次，因此区间应收在当天最后的结算时点，否则午夜之后的两次结算都会从留出评估窗口中丢失。
    assert pd.Timestamp(fold["val_end"]) == SETTLEMENTS[-1]
    assert pd.Timestamp(fold["val_end"]).date() == pd.Timestamp(declared["holdout_end"]).date()
    # 使用全案例最宽的缓冲：fwd_ret_24h 为 24H，即三次结算。按面板观测计数，因此边界是实际结算时点。
    assert cv["request"]["label_buffer_steps"] == 3
    train_end = pd.Timestamp(fold["train_end"])
    assert train_end.tzinfo is not None
    pre_holdout = SETTLEMENTS[SETTLEMENTS.to_series().lt(pd.Timestamp("2024-01-01", tz="UTC"))]
    assert train_end == pre_holdout[-4]
    assert fold["fold"] == max(entry["fold"] for entry in CRYPTO_FOLDS) + 1


def test_a_tz_naive_panel_hashes_exactly_as_it_did_before_the_zone_was_resolved() -> None:
    # 中文说明
    # 已经取得的两把锁基于日频面板推导，不能因日内修正而改变。
    #
    # `research_locks` 在 fx_pairs 和 sp500_equity_option_analytics 中各有一行 LOCKED 记录，每行固定了经此推导产生的 `holdout_training_hash`。影响无时区面板的更改会令两把锁失效，而系统没有释放途径：若 lock_hash 不同，`lock()` 会报错，也没有解锁操作。
    """The two locks already taken were derived on daily panels and must not move.

    `research_locks` holds one LOCKED row in fx_pairs and one in
    sp500_equity_option_analytics, each pinning a `holdout_training_hash` computed from this
    derivation. A change that reached a tz-naive panel would invalidate both, and there is no
    release path - `lock()` raises on a different lock_hash and no unlock exists.
    """
    cv = build_holdout_cv(
        _validation_spec(), case_study="us_firm_characteristics", timeline=MONTH_ENDS
    )

    assert _fold(cv) == {
        "fold": 3,
        "train_start": "2003-05-30",
        "train_end": "2015-11-30",
        "val_start": "2016-01-01",
        "val_end": "2016-12-31",
    }
    # 两把锁固定的是标识本身，因此直接断言标识。预期值取自时区问题解决之前的推导结果。
    assert cv["identity"] == "d4175e174c170bb8"


def test_a_daily_panel_still_closes_its_holdout_on_the_declared_date() -> None:
    # 中文说明
    # 只有日内面板扩大末日的覆盖范围，两把仍有效的锁都依赖这一约束。
    #
    # 对日频面板，配置末日的最后一个观测就位于零点，因此边界不变，折的表示与过去完全一致。
    """The widening is intraday-only, and the two live locks depend on that.

    A daily panel's last observation of the declared end date is midnight of it, so the
    boundary does not move and the fold renders exactly as it did.
    """
    cv = build_holdout_cv(
        _validation_spec(), case_study="us_firm_characteristics", timeline=MONTH_ENDS
    )

    assert _fold(cv)["val_end"] == "2016-12-31"
    assert cv["identity"] == "d4175e174c170bb8"
