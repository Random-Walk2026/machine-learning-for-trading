# 中文说明
# utils/cv_splits.py 的滚动向前划分测试。
#
# 检验从第 11 章起每条流水线所依赖的以下不变量：
#
# - 仅做时长和日历的规范化处理（使用正则表达式，与外部环境隔离）。
# - load_evaluation_config 读取 setup.yaml 的 ``evaluation`` 配置块，并合并 market_data 定义的日历语义。
# - generate_cv_splits 生成 n_splits 折，确保时间顺序正确、按向后方向构造滚动窗口、保留隔离间隔（label_buffer），且不跨越 holdout_start 的边界。
# - 对使用交易日历的案例，make_walk_forward_config 将 label_horizon 以整数形式返回，单位为交易日；对 24/7 交易的加密货币，则返回 Timedelta。
#
# 以 etfs 和 crypto_perps_funding 的实际 setup.yaml 文件为基准，因此也能检验这些配置是否退化。如果 n_splits / train_size / val_size 的值顺序发生变化，测试会在参数扫描浪费 GPU 时间前发现问题。
"""Tests for utils/cv_splits.py — walk-forward split generation.

Pins the invariants that every Ch11+ pipeline depends on:

- Pure duration/calendar normalization (regex-based, hermetic).
- load_evaluation_config reads setup.yaml's ``evaluation`` block and merges
  the market_data semantics calendar.
- generate_cv_splits produces n_splits folds with the correct chronology,
  backward walk-forward direction, embargo gap (label_buffer), and respects
  the holdout_start boundary.
- make_walk_forward_config returns int label_horizon for calendar-aware
  case studies (trading days) and Timedelta for 24/7 crypto.

Uses the real etfs and crypto_perps_funding setup.yaml files as ground
truth so the tests double as regression guards on those configs — if the
n_splits / train_size / val_size values are reordered, these tests will
flag it before a sweep wastes GPU time.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import polars as pl
import pytest
import yaml

from utils.cv_splits import (
    _assert_chronological,
    _map_calendar_id,
    _normalize_duration,
    earliest_train_start,
    generate_cv_splits,
    load_evaluation_config,
    make_walk_forward_config,
    make_wf_config,
    most_recent_split,
    normalize_label_buffer,
    select_folds,
)
from utils.modeling import validate_temporal_fold_coverage, validate_temporal_split_geometry

# -----------------------------------------------------------------------------
# 纯函数：_map_calendar_id
# -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "setup_name, expected",
    [
        (None, None),
        ("NYSE", "NYSE"),
        ("CME", "CME_Equity"),
        ("FX", "CME_FX"),
        ("crypto", None),  # 24/7 → 关闭按日历划分的功能
        ("LSE", "LSE"),  # 未知值 → 原样传递
    ],
)
def test_map_calendar_id(setup_name, expected) -> None:
    assert _map_calendar_id(setup_name) == expected


# -----------------------------------------------------------------------------
# 纯函数：_normalize_duration（剥离 ISO 8601 格式标记并统一单位别名）
# -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw, normalized",
    [
        ("P5Y", "5YE"),
        ("P1Y", "1YE"),
        ("1Y", "1YE"),
        ("PT8H", "8h"),
        ("8H", "8h"),  # 将 H 转成 h，以兼容 pd.Timedelta
        ("21D", "21D"),
        ("15T", "15min"),  # T 是 pandas 旧版表示分钟的别名
    ],
)
def test_normalize_duration(raw, normalized) -> None:
    assert _normalize_duration(raw) == normalized


# -----------------------------------------------------------------------------
# 纯函数：normalize_label_buffer（沿用规范化处理，并将 M 换算为天）
# -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw, normalized",
    [
        ("21D", "21D"),
        ("PT8H", "8h"),
        ("1M", "30D"),  # 月 → 30 天（pd.Timedelta 不接受原始单位 M）
        ("3M", "90D"),
        ("P6M", "180D"),
    ],
)
def test_normalize_label_buffer(raw, normalized) -> None:
    assert normalize_label_buffer(raw) == normalized


# -----------------------------------------------------------------------------
# load_evaluation_config
# -----------------------------------------------------------------------------


def test_load_evaluation_config_etfs_keys_and_values() -> None:
    # 中文说明
    # etfs 的基准配置为 NYSE 日历、10Y 训练、1Y 验证、8 折、向后构造。
    """etfs is NYSE / 10Y train / 1Y val / 8 splits / backward (ground truth)."""
    cfg = load_evaluation_config("etfs")
    assert cfg["n_splits"] == 8
    assert cfg["train_size"] == "10Y"
    assert cfg["val_size"] == "1Y"
    assert cfg["holdout_start"] == "2024-01-01"
    assert cfg["holdout_end"] == "2025-12-31"
    assert cfg["calendar"] == "NYSE"


def test_load_evaluation_config_crypto_keeps_24_7_calendar() -> None:
    # 中文说明
    # 加密货币配置指定 calendar: crypto（24/7），返回的配置中应保留此项。
    """crypto sets calendar: crypto (24/7); preserved in the returned config."""
    cfg = load_evaluation_config("crypto_perps_funding")
    assert cfg["calendar"] == "crypto"


def test_load_evaluation_config_raises_on_missing_section(tmp_path, monkeypatch) -> None:
    # 中文说明
    # setup.yaml 缺少 ``evaluation`` 部分时，会抛出 KeyError。
    #
    # 通过 ML4T_OUTPUT_DIR 模拟案例目录。后备路径会重新读取源文件，同样找不到虚构的 ID，因此外层检查会抛出异常。
    """A setup.yaml without an ``evaluation`` section raises KeyError.

    We spoof the case-study dir via ML4T_OUTPUT_DIR. The fallback path
    (re-read from source) won't find the fake id either, so the outer
    check raises.
    """
    cs_id = "_cv_splits_test_missing_evaluation"
    monkeypatch.setenv("ML4T_OUTPUT_DIR", str(tmp_path))

    cfg_dir = tmp_path / cs_id / "config"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "setup.yaml").write_text(yaml.safe_dump({"labels": {"primary": "x"}}))

    with pytest.raises(KeyError, match="evaluation"):
        load_evaluation_config(cs_id)


# -----------------------------------------------------------------------------
# generate_cv_splits — 使用 etfs 的真实配置（NYSE，10Y/1Y，8 折，向后构造）
# -----------------------------------------------------------------------------


@pytest.fixture(scope="module")
def etfs_daily_frame() -> pl.DataFrame:
    # 中文说明
    # 约 24 年的工作日，其中含有封存留出期内的日期。
    """~24 years of business days, including dates inside the sealed holdout."""
    ts = pd.date_range("1999-01-01", "2024-01-31", freq="B")
    return pl.DataFrame({"timestamp": pl.Series(ts)})


@pytest.fixture(scope="module")
def etfs_splits(etfs_daily_frame) -> list[dict]:
    return generate_cv_splits(etfs_daily_frame, case_study_id="etfs", label_buffer="21D")


def test_generate_cv_splits_etfs_returns_n_splits_folds(etfs_splits) -> None:
    assert len(etfs_splits) == 8


def test_generate_cv_splits_etfs_fold_ids_are_0_through_n_minus_1(etfs_splits) -> None:
    assert [s["fold"] for s in etfs_splits] == list(range(len(etfs_splits)))


def test_generate_cv_splits_etfs_folds_have_required_keys(etfs_splits) -> None:
    required = {"fold", "train_start", "train_end", "val_start", "val_end"}
    for s in etfs_splits:
        assert required <= set(s)


def test_generate_cv_splits_etfs_intra_fold_chronology(etfs_splits) -> None:
    # 中文说明
    # 每一折内部均满足 train_start ≤ train_end < val_start ≤ val_end。
    """Within each fold: train_start ≤ train_end < val_start ≤ val_end."""
    for s in etfs_splits:
        assert s["train_start"] <= s["train_end"]
        assert s["train_end"] < s["val_start"]
        assert s["val_start"] <= s["val_end"]


def test_generate_cv_splits_etfs_backward_walk_forward(etfs_splits) -> None:
    # 中文说明
    # fold_direction=backward 从留出期边界向过去构造各折，再按正向时间顺序输出。
    """fold_direction=backward builds from the holdout boundary and emits forward."""
    for i in range(len(etfs_splits) - 1):
        assert etfs_splits[i]["val_start"] < etfs_splits[i + 1]["val_start"]


def test_generate_cv_splits_etfs_embargo_respects_label_buffer(etfs_splits) -> None:
    # 中文说明
    # train_end 与 val_start 之间的隔离间隔应覆盖标签的 21 个交易日预测期。在 NYSE 上，这大约是 29–32 个日历日；适当放宽下界，避免节假日间距变化使测试偶发失败。
    """The gap between train_end and val_start covers the 21-trading-day label
    horizon. On NYSE that is roughly 29-32 calendar days; allow a generous
    lower bound to avoid flaking on holiday spacing.
    """
    for s in etfs_splits:
        gap = s["val_start"] - s["train_end"]
        assert gap >= pd.Timedelta(days=21), s  # 至少 21 个日历日


def test_generate_cv_splits_etfs_val_before_holdout(etfs_splits, etfs_daily_frame) -> None:
    # 中文说明
    # 每一个跨度为 21 个交易日的验证标签都必须在留出期之前结束。
    """Every 21-session validation label ends before the holdout."""
    holdout_start = pd.Timestamp("2024-01-01")
    timestamps = etfs_daily_frame.select("timestamp").to_series().to_pandas()
    holdout_pos = int(pd.DatetimeIndex(timestamps).searchsorted(holdout_start, side="left"))
    for s in etfs_splits:
        val_end_pos = int(pd.DatetimeIndex(timestamps).searchsorted(s["val_end"], side="left"))
        assert val_end_pos + 21 < holdout_pos, s


def test_generate_cv_splits_etfs_label_outcome_ends_before_holdout(
    etfs_daily_frame, etfs_splits
) -> None:
    # 中文说明
    # 最后一次验证决策对应的 21 个交易日结果也不能延伸到留出期。
    """The last validation decision's 21-session outcome must remain pre-holdout."""
    dates = etfs_daily_frame["timestamp"].to_list()
    date_index = {timestamp: index for index, timestamp in enumerate(dates)}
    holdout_start = pd.Timestamp("2024-01-01")

    for split in etfs_splits:
        exit_timestamp = dates[date_index[split["val_end"]] + 21]
        assert exit_timestamp < holdout_start, split


def test_generate_cv_splits_etfs_train_size_10y(etfs_splits) -> None:
    # 中文说明
    # 10Y train_size — 实际跨度应约为 10 年（日历对齐允许相差 ±2 个月）。
    """10Y train_size — span should be ~10 years (±2 months for calendar alignment)."""
    for s in etfs_splits:
        span = s["train_end"] - s["train_start"]
        assert pd.Timedelta(days=365 * 10 - 60) <= span <= pd.Timedelta(days=365 * 10 + 60), s


def test_generate_cv_splits_etfs_val_size_1y(etfs_splits) -> None:
    # 中文说明
    # 1Y val_size — 实际跨度应约为 1 年。
    """1Y val_size — span should be ~1 year."""
    for s in etfs_splits:
        span = s["val_end"] - s["val_start"]
        assert pd.Timedelta(days=330) <= span <= pd.Timedelta(days=380), s


# -----------------------------------------------------------------------------
# generate_cv_splits — 加密货币（24/7，日历映射后 calendar=None）
# -----------------------------------------------------------------------------


def test_generate_cv_splits_crypto_respects_8h_buffer_and_no_calendar() -> None:
    ts = pd.date_range("2019-01-01", "2023-12-31", freq="8h")
    df = pl.DataFrame({"timestamp": pl.Series(ts)})
    splits = generate_cv_splits(df, case_study_id="crypto_perps_funding", label_buffer="8H")
    assert len(splits) == 2
    for s in splits:
        # 8h 缓冲意味着 val_start ≥ train_end + 8h（步长为 8 小时价格柱，因此实际间距可能略长）。
        gap = s["val_start"] - s["train_end"]
        assert gap >= pd.Timedelta(hours=8), s
        assert s["val_end"] + pd.Timedelta(hours=8) < pd.Timestamp("2024-01-01"), s


def test_generate_cv_splits_crypto_purges_variant_endpoint_at_holdout() -> None:
    ts = pd.date_range("2019-01-01", "2023-12-31 16:00", freq="8h")
    df = pl.DataFrame({"timestamp": pl.Series(ts)})

    splits = generate_cv_splits(
        df,
        case_study_id="crypto_perps_funding",
        label_buffer="24H",
    )

    # 清除重叠发生在留出期边界，因此影响的是时间上最后一折。请根据边界找到它，不要依赖列表位置。
    latest = most_recent_split(splits)
    assert latest["val_end"] == pd.Timestamp("2023-12-30 16:00")
    assert latest["val_end"] + pd.Timedelta(hours=24) < pd.Timestamp("2024-01-01")


# -----------------------------------------------------------------------------
# generate_cv_splits — 不同类型的输入 DataFrame
# -----------------------------------------------------------------------------


def test_generate_cv_splits_accepts_pandas_dataframe() -> None:
    # 中文说明
    # 输入 pl.DataFrame 和 pd.DataFrame 应得到相同的划分。
    """Both pl.DataFrame and pd.DataFrame inputs produce identical splits."""
    ts = pd.date_range("1999-01-01", "2023-12-31", freq="B")
    pdf = pd.DataFrame({"timestamp": ts})
    pldf = pl.DataFrame({"timestamp": pl.Series(ts)})

    pd_splits = generate_cv_splits(pdf, case_study_id="etfs", label_buffer="21D")
    pl_splits = generate_cv_splits(pldf, case_study_id="etfs", label_buffer="21D")
    assert pd_splits == pl_splits


# -----------------------------------------------------------------------------
# generate_cv_splits — 旧版 cv_config 字典处理路径
# -----------------------------------------------------------------------------


def test_generate_cv_splits_cv_config_passthrough_of_precomputed_splits() -> None:
    # 中文说明
    # 如果 cv_config 已经带有 ``splits`` 列表，直接原样返回。
    """If cv_config already carries a ``splits`` list, return it unchanged."""
    precomputed = [
        {
            "fold": 0,
            "train_start": "2020-01-01",
            "train_end": "2022-12-31",
            "val_start": "2023-01-01",
            "val_end": "2023-12-31",
        }
    ]
    df = pl.DataFrame({"timestamp": pl.Series(pd.date_range("2020", "2023", freq="D"))})
    out = generate_cv_splits(df, cv_config={"splits": precomputed})
    assert out is precomputed or out == precomputed


def test_generate_cv_splits_cv_config_accepts_legacy_alias_keys() -> None:
    # 中文说明
    # 必须支持旧键 test_size / test_start / test_end。
    #
    # 旧流水线使用这些别名保存 cv_config.json；加载器必须继续接受它们，以便正确重现存档运行。
    """Legacy keys test_size / test_start / test_end must be accepted.

    Old pipeline persisted cv_config.json with these aliases; the loader
    must still accept them so archived runs replay correctly.
    """
    cv = {
        "n_splits": 2,
        "train_size": "5Y",
        "test_size": "1Y",
        "test_start": "2023-01-01",
        "test_end": "2023-12-31",
        "calendar": "NYSE",
    }
    ts = pd.date_range("2010-01-01", "2023-12-31", freq="B")
    df = pl.DataFrame({"timestamp": pl.Series(ts)})
    splits = generate_cv_splits(df, cv_config=cv, label_buffer="5D")
    assert len(splits) == 2
    for s in splits:
        assert s["train_end"] < s["val_start"]


def test_generate_cv_splits_cv_config_with_val_size_key_also_works() -> None:
    # 中文说明
    # 较新的流水线保存 val_size / holdout_start，同样需要支持。
    """Newer pipelines persist val_size / holdout_start — also supported."""
    cv = {
        "n_splits": 2,
        "train_size": "5Y",
        "val_size": "1Y",
        "holdout_start": "2023-01-01",
        "holdout_end": "2023-12-31",
        "calendar": "NYSE",
    }
    ts = pd.date_range("2010-01-01", "2023-12-31", freq="B")
    df = pl.DataFrame({"timestamp": pl.Series(ts)})
    splits = generate_cv_splits(df, cv_config=cv, label_buffer="5D")
    assert len(splits) == 2


# -----------------------------------------------------------------------------
# generate_cv_splits — 异常处理路径
# -----------------------------------------------------------------------------


def test_generate_cv_splits_raises_without_any_config_source() -> None:
    df = pl.DataFrame({"timestamp": pl.Series(pd.date_range("2020", "2023", freq="D"))})
    with pytest.raises(ValueError, match="case_study_id"):
        generate_cv_splits(df)


def test_generate_cv_splits_raises_on_empty_dataset() -> None:
    df = pl.DataFrame({"timestamp": pl.Series([], dtype=pl.Datetime)})
    with pytest.raises(ValueError, match="No timestamps"):
        generate_cv_splits(df, case_study_id="etfs", label_buffer="21D")


# -----------------------------------------------------------------------------
# 按折生成的时序产物对齐
# -----------------------------------------------------------------------------


@pytest.fixture
def backward_temporal_fixture() -> tuple[pl.DataFrame, pl.DataFrame, list[dict]]:
    dates = pd.date_range("2017-01-02", "2020-12-31", freq="B")
    dataset = pl.DataFrame({"timestamp": dates, "symbol": ["A"] * len(dates)})
    splits = [
        {
            "fold": 0,
            "train_start": pd.Timestamp("2018-01-01"),
            "train_end": pd.Timestamp("2019-12-31"),
            "val_start": pd.Timestamp("2020-01-01"),
            "val_end": pd.Timestamp("2020-12-31"),
        },
        {
            "fold": 1,
            "train_start": pd.Timestamp("2017-01-01"),
            "train_end": pd.Timestamp("2018-12-31"),
            "val_start": pd.Timestamp("2019-01-01"),
            "val_end": pd.Timestamp("2019-12-31"),
        },
    ]
    forward_numbered = pl.concat(
        [
            pl.DataFrame(
                {
                    "timestamp": pd.date_range("2017-01-02", "2019-12-31", freq="B"),
                    "fold": 0,
                }
            ),
            pl.DataFrame(
                {
                    "timestamp": pd.date_range("2018-01-01", "2020-12-31", freq="B"),
                    "fold": 1,
                }
            ),
        ]
    ).with_row_index("value")
    return dataset, forward_numbered, splits


def test_temporal_fold_validation_rejects_forward_numbering(backward_temporal_fixture) -> None:
    dataset, temporal, splits = backward_temporal_fixture

    with pytest.raises(ValueError, match=r"fold 0 validation.*0/.*0\.0%"):
        validate_temporal_fold_coverage(dataset, temporal, splits, date_col="timestamp")


def test_temporal_fold_metadata_remap_restores_coverage(backward_temporal_fixture) -> None:
    dataset, temporal, splits = backward_temporal_fixture
    values_before = temporal["value"].sort().to_list()
    remapped = temporal.with_columns((1 - pl.col("fold")).alias("fold"))

    validate_temporal_fold_coverage(dataset, remapped, splits, date_col="timestamp")

    assert remapped["value"].sort().to_list() == values_before


def test_custom_cv_cannot_reuse_temporal_features_from_different_geometry() -> None:
    canonical = [
        {
            "fold": 0,
            "train_start": "2018-01-01",
            "train_end": "2019-12-31",
            "val_start": "2020-01-01",
            "val_end": "2020-12-31",
        }
    ]
    requested = [{**canonical[0], "val_start": "2019-07-01"}]
    temporal = pl.DataFrame({"fold": [0], "timestamp": [pd.Timestamp("2020-01-01")]})

    with pytest.raises(ValueError, match=r"fold 0 differs in \['val_start'\]"):
        validate_temporal_split_geometry(requested, canonical, temporal)


def test_custom_cv_can_select_exact_fitted_temporal_fold_geometry() -> None:
    canonical = [
        {
            "fold": fold,
            "train_start": f"{2018 + fold}-01-01",
            "train_end": f"{2019 + fold}-12-31",
            "val_start": f"{2020 + fold}-01-01",
            "val_end": f"{2020 + fold}-12-31",
        }
        for fold in (0, 1)
    ]
    temporal = pl.DataFrame(
        {"fold": [0, 1], "timestamp": [pd.Timestamp("2020-01-01"), pd.Timestamp("2021-01-01")]}
    )

    validate_temporal_split_geometry([canonical[1]], canonical, temporal)


@pytest.fixture
def warmup_temporal_fixture() -> tuple[pl.DataFrame, list[dict]]:
    # 中文说明
    # 构造一折数据，可从头部裁去部分产物以模拟预热期。
    """One fold whose artifact can be trimmed to simulate a burn-in prefix."""
    dates = pd.date_range("2018-01-01", "2020-12-31", freq="B")
    dataset = pl.DataFrame({"timestamp": dates, "symbol": ["A"] * len(dates)})
    splits = [
        {
            "fold": 0,
            "train_start": pd.Timestamp("2018-01-01"),
            "train_end": pd.Timestamp("2019-12-31"),
            "val_start": pd.Timestamp("2020-01-01"),
            "val_end": pd.Timestamp("2020-12-31"),
        }
    ]
    return dataset, splits


def _temporal_from(dates: pd.DatetimeIndex) -> pl.DataFrame:
    return pl.DataFrame({"timestamp": dates, "fold": 0})


def test_temporal_warmup_prefix_within_bound_is_excused(warmup_temporal_fixture) -> None:
    dataset, splits = warmup_temporal_fixture
    dates = pd.DatetimeIndex(dataset["timestamp"].to_pandas())
    train = dates[dates <= pd.Timestamp("2019-12-31")]
    # 训练窗口开头有 8% 不可用，与滚动计算的预热期类似。
    trimmed = dates[dates >= train[int(len(train) * 0.08)]]

    validate_temporal_fold_coverage(dataset, _temporal_from(trimmed), splits, date_col="timestamp")


def test_temporal_warmup_prefix_beyond_bound_still_fails(warmup_temporal_fixture) -> None:
    dataset, splits = warmup_temporal_fixture
    dates = pd.DatetimeIndex(dataset["timestamp"].to_pandas())
    train = dates[dates <= pd.Timestamp("2019-12-31")]
    # 折发生错移时呈现的情形：开头的缺口占到训练窗口的一半以上。
    trimmed = dates[dates >= train[int(len(train) * 0.5)]]

    with pytest.raises(ValueError, match=r"fold 0 train: temporal date coverage"):
        validate_temporal_fold_coverage(
            dataset, _temporal_from(trimmed), splits, date_col="timestamp"
        )


def test_temporal_warmup_allowance_does_not_apply_to_validation(warmup_temporal_fixture) -> None:
    dataset, splits = warmup_temporal_fixture
    dates = pd.DatetimeIndex(dataset["timestamp"].to_pandas())
    val = dates[dates >= pd.Timestamp("2020-01-01")]
    # 窗口开头缺少 8%：训练集可容许，验证集则必须报错。
    keep = dates[(dates < pd.Timestamp("2020-01-01")) | (dates >= val[int(len(val) * 0.08)])]

    with pytest.raises(ValueError, match=r"fold 0 validation: temporal date coverage"):
        validate_temporal_fold_coverage(dataset, _temporal_from(keep), splits, date_col="timestamp")


def test_temporal_interior_gap_is_not_excused(warmup_temporal_fixture) -> None:
    dataset, splits = warmup_temporal_fixture
    dates = pd.DatetimeIndex(dataset["timestamp"].to_pandas())
    train = dates[dates <= pd.Timestamp("2019-12-31")]
    gap = train[int(len(train) * 0.3) : int(len(train) * 0.5)]
    keep = dates[~dates.isin(gap)]

    with pytest.raises(ValueError, match=r"fold 0 train: temporal date coverage"):
        validate_temporal_fold_coverage(dataset, _temporal_from(keep), splits, date_col="timestamp")


def test_sp500_options_temporal_producer_takes_its_windows_from_generate_cv_splits() -> None:
    # 中文说明
    # 笔记本从划分器读取各折的时间窗口，写出时没有折列。
    #
    # 以前每折各拟合一套参数，并把折 ID 标在每一行；本测试当时要求使用划分器给出的 ID，不能根据日历年份推导。现在改为按计划重新拟合，所以每只证券每个交易日只有一个值，不再有折列。但 F 节仍按各折的验证窗口评分，这些窗口仍必须取自 `generate_cv_splits`，不能以年份代替。
    """The notebook reads fold windows from the splitter, and writes no fold column.

    It used to fit one parameter set per fold and stamp the fold id on every row, and this
    test held it to using the splitter's ids rather than deriving them from a calendar year.
    It now fits on a refit schedule instead, so there is one value per symbol and session and
    no fold column at all - but section F still scores over the folds' validation windows, so
    those windows still have to come from `generate_cv_splits` and not from a year.
    """
    source = Path("case_studies/sp500_options/04_model_based_features.py").read_text()

    assert "generate_cv_splits(" in source
    assert '_fold["val_start"]' in source and '_fold["val_end"]' in source
    assert "first_test_year" not in source
    # 产物不再按折拆分。写出时如果再次出现 `fold` 键，就意味着重新引入了逐折设计。
    assert 'keys=["timestamp", "symbol"],' in source


# -----------------------------------------------------------------------------
# make_walk_forward_config
# -----------------------------------------------------------------------------


def test_make_walk_forward_config_nyse_label_horizon_is_int_trading_days() -> None:
    # 中文说明
    # 对使用 NYSE 日历、缓冲以 D 为单位的案例，label_horizon 传入整数，使库按交易日计数，不按日历日计数。
    """NYSE case study with a D-unit buffer passes label_horizon as int so
    the library counts trading days instead of calendar days.
    """
    cfg = make_walk_forward_config("etfs", label_horizon="21D")
    assert isinstance(cfg.label_horizon, int)
    assert cfg.label_horizon == 21
    assert cfg.calendar_id == "NYSE"
    assert cfg.n_splits == 8
    assert cfg.train_size == "10YE"
    assert cfg.test_size == "1YE"  # val_size → test_size 别名
    assert cfg.fold_direction == "backward"


def test_make_walk_forward_config_crypto_label_horizon_is_timedelta() -> None:
    # 中文说明
    # 24/7 加密货币：calendar_id=None → 预测期仍为字符串或 Timedelta。
    """24/7 crypto: calendar_id=None → horizon stays as string/Timedelta."""
    cfg = make_walk_forward_config("crypto_perps_funding", label_horizon="8H")
    assert cfg.calendar_id is None
    # 库可以将其转换为 Timedelta；对于没有日历的案例，绝不能转换成整数。
    assert not isinstance(cfg.label_horizon, int)


def test_make_walk_forward_config_holdout_dates_round_trip() -> None:
    # 中文说明
    # setup.yaml 中的 holdout_start / holdout_end 应分别传入 test_start / test_end。
    """holdout_start / holdout_end from setup.yaml flow through to test_start / test_end."""
    cfg = make_walk_forward_config("etfs", label_horizon="21D")
    # 库将这些值存为日期对象
    assert str(cfg.test_start) == "2024-01-01"
    assert str(cfg.test_end) == "2025-12-31"


def test_make_wf_config_is_alias_of_make_walk_forward_config() -> None:
    # 中文说明
    # 用于向后兼容的别名应委托给同一实现，并得到完全相同的输出。
    """Backward-compat alias should delegate with identical output."""
    a = make_walk_forward_config("etfs", label_horizon="21D")
    b = make_wf_config("etfs", label_horizon="21D")
    assert a.model_dump() == b.model_dump()


# -----------------------------------------------------------------------------
# 折的排列顺序，以及不依赖该顺序的访问方法
# -----------------------------------------------------------------------------


def test_generate_cv_splits_returns_folds_oldest_first(etfs_splits) -> None:
    # 中文说明
    # 从 ml4t-diagnostic 0.1.4 起，折 0 对应最早的验证窗口。
    """Fold 0 validates earliest, from ml4t-diagnostic 0.1.4 on."""
    val_starts = [s["val_start"] for s in etfs_splits]
    assert val_starts == sorted(val_starts)
    assert etfs_splits[0]["val_end"] < etfs_splits[-1]["val_end"]


def test_fold_0_carries_the_earliest_train_start(etfs_splits) -> None:
    # 中文说明
    # 排列顺序已变，因此同一索引位置取到的折也发生了变化。
    """The order changed, so the fold that indexing lands on changed with it."""
    assert etfs_splits[0]["train_start"] < etfs_splits[-1]["train_start"]
    assert etfs_splits[0]["train_start"] == earliest_train_start(etfs_splits)


def test_a_descending_fold_list_is_refused_rather_than_returned() -> None:
    # 中文说明
    # 库中 fold_direction 若发生变化，应该在这里检出，避免散落在四十处调用点才失败。
    """A library change to fold_direction must fail here, not at forty call sites."""
    descending = [
        {"fold": 0, "val_start": pd.Timestamp("2021-01-01"), "val_end": pd.Timestamp("2021-12-31")},
        {"fold": 1, "val_start": pd.Timestamp("2020-01-01"), "val_end": pd.Timestamp("2020-12-31")},
    ]
    with pytest.raises(RuntimeError, match="not ordered oldest first"):
        _assert_chronological(descending)

    # 仅反转列表，折 0 依然对应最新窗口。所有连接都按 ID 进行，因此需要同时调整 ID 与位置。
    with pytest.raises(RuntimeError, match="fold ids"):
        _assert_chronological(list(reversed(descending)))

    _assert_chronological([{**split, "fold": i} for i, split in enumerate(reversed(descending))])


def test_a_precomputed_split_set_is_held_to_the_same_order() -> None:
    # 中文说明
    # 调用者无法判断列表是由哪条路径生成的，两条路径都必须遵守同一约定。
    #
    # 在 0.1.4 版本中，生成路径按从旧到新的顺序输出。直到 2026-09-07，本说明仍把两份已提交配置的情况写反了：us_firm_characteristics/config/cv_config.json 在 #791 中重新编号，早已采用这一顺序；fx_pairs/config/cv_config.json 才是仍然从新到旧、会被拒绝的配置。下面的测试直接读取这两个文件。
    """A caller cannot tell which path produced its list, so both owe the contract.

    Under 0.1.4 the generated path emits oldest first. This docstring named the two
    committed configs the wrong way round until 2026-09-07:
    us_firm_characteristics/config/cv_config.json is the one that already runs in
    that order, renumbered by #791; fx_pairs/config/cv_config.json is the one still
    running newest first and refused. The test below reads both files rather than
    describing them.
    """
    df = pl.DataFrame({"timestamp": pd.date_range("2010-01-01", "2020-01-01", freq="B")})
    descending = {
        "splits": [
            {"fold": 0, "val_start": "2016-11-15", "val_end": "2017-11-15"},
            {"fold": 1, "val_start": "2015-10-28", "val_end": "2016-10-28"},
        ]
    }
    with pytest.raises(RuntimeError, match="not ordered oldest first"):
        generate_cv_splits(df, cv_config=descending)

    # 反转列表不足以解决问题：折 0 仍指向最新窗口，而所有下游连接都按 ID 进行。
    reversed_only = {"splits": list(reversed(descending["splits"]))}
    with pytest.raises(RuntimeError, match="fold ids"):
        generate_cv_splits(df, cv_config=reversed_only)

    renumbered = {
        "splits": [{**split, "fold": i} for i, split in enumerate(reversed(descending["splits"]))]
    }
    assert [s["fold"] for s in generate_cv_splits(df, cv_config=renumbered)] == [0, 1]


# 此处列出仍按从新到旧顺序运行的已提交配置，每项附有决定该如何处理的议题。理想的稳定状态是空列表：`us_firm_characteristics` 在 #791 中退出，`fx_pairs` 在 #1073 中退出。两者都通过给文件重新编号并重新运行来解决，没有重映射按旧编号登记的行。
CV_CONFIGS_PENDING_RENUMBER: dict[str, str] = {}


def _committed_cv_configs() -> dict[str, dict]:
    # 中文说明
    # 所有包含预计算划分的已提交 `cv_config.json`。
    #
    # `us_equities_panel` 的配置只有滚动向前参数，没有 `splits` 列表，因此走生成路径，无须满足此处针对预先划分配置的检查。
    """Every committed `cv_config.json` that carries precomputed splits.

    `us_equities_panel`'s carries walk-forward parameters and no `splits` list, so it
    goes through the generated path and owes nothing here.
    """
    import json

    from utils import CASE_STUDIES_DIR

    found = {}
    for path in sorted(CASE_STUDIES_DIR.glob("*/config/cv_config.json")):
        config = json.loads(path.read_text())
        if "splits" in config:
            found[path.parents[1].name] = config
    return found


@pytest.mark.parametrize("case_study", sorted(_committed_cv_configs()))
def test_a_committed_cv_config_is_ascending_or_is_a_declared_exception(case_study: str) -> None:
    # 中文说明
    # 从已提交的实际文件中核验顺序约定。
    #
    # 从编写之日起直到 2026-09-07，`_assert_chronological` 的文档字符串一直把这两者写反，却没有测试失败。唯一会把已提交配置交给生成器的测试是下方的 `test_fx_materialized_folds_...`。只要缺少生产标签产物就会跳过，而所有 CI 作业都缺少该产物。只有在 `--case-study` 工作树中才生效的检查无法保护 CI。
    #
    # 本测试可在任何环境中运行：预计算路径在访问数据集之前就返回了，不需要任何产物。它能检出两个方向的错误。如果已列为例外的配置变成升序，测试会失败，因此重新编号时必须同时移除例外；而一个原本升序的配置若退回降序，同样会失败，不会悄然退化。
    """The ordering contract, read off the committed files rather than described.

    `_assert_chronological`'s docstring named these two the wrong way round from the
    day it was written until 2026-09-07, and nothing failed, because the only test
    that fed a committed config to the generator - `test_fx_materialized_folds_...`
    below - skips wherever the production label artifact is absent, which is every
    CI job. A guard that fires only in a `--case-study` worktree is not one CI has.

    This runs anywhere: the precomputed path returns before it looks at a dataset,
    so no artifact is needed. It fails in both directions. A config that becomes
    ascending while still listed as an exception fails, so the renumbering cannot
    land without the exception being removed; and a config that regresses to
    descending fails, so the state cannot drift back silently.
    """
    config = _committed_cv_configs()[case_study]
    frame = pl.DataFrame({"timestamp": []})

    if case_study in CV_CONFIGS_PENDING_RENUMBER:
        with pytest.raises(RuntimeError, match="not ordered oldest first"):
            generate_cv_splits(frame, cv_config=config)
        return

    splits = generate_cv_splits(frame, cv_config=config)
    val_starts = [str(split["val_start"]) for split in splits]
    assert val_starts == sorted(val_starts), case_study
    assert [split["fold"] for split in splits] == list(range(len(splits))), case_study


def test_every_declared_exception_is_a_config_that_exists() -> None:
    # 中文说明
    # 对应文件已经消失的例外实际上不会再排除任何文件，却容易让人误以为仍有文件需要豁免。上面的文档字符串就是这样变得过时的。
    """An exception naming a file that is gone stops excluding anything and starts
    hiding that nothing is excluded, which is how the docstring above went stale."""
    assert set(CV_CONFIGS_PENDING_RENUMBER) <= set(_committed_cv_configs())


def test_fx_materialized_folds_match_the_canonical_label_clock() -> None:
    import json

    from utils import CASE_STUDIES_DIR
    from utils.artifact_specs import load_label_spec, resolve_storage_path
    from utils.modeling import resolve_label_buffer, resolve_label_horizon

    case_study = "fx_pairs"
    label = "fwd_ret_1d"
    source_case_dir = CASE_STUDIES_DIR / case_study
    setup = yaml.safe_load((source_case_dir / "config" / "setup.yaml").read_text())
    label_path = resolve_storage_path(
        case_study,
        load_label_spec(case_study, label),
        f"labels/{label}.parquet",
    )
    if not label_path.exists():
        pytest.skip("Production FX label artifact is not available")
    labels = pl.read_parquet(label_path)
    canonical = generate_cv_splits(
        labels,
        case_study_id=case_study,
        label_buffer=resolve_label_buffer(case_study, label, setup),
        outcome_horizon=resolve_label_horizon(case_study, label, setup),
    )
    materialized = generate_cv_splits(
        labels,
        cv_config=json.loads((source_case_dir / "config" / "cv_config.json").read_text()),
        label_buffer=resolve_label_buffer(case_study, label, setup),
    )

    boundary_keys = ("fold", "train_start", "train_end", "val_start", "val_end")

    def normalized(splits):
        return [
            {
                key: split[key] if key == "fold" else pd.Timestamp(split[key])
                for key in boundary_keys
            }
            for split in splits
        ]

    assert normalized(materialized) == normalized(canonical)


def test_the_order_check_reads_a_stored_config_spelling() -> None:
    # 中文说明
    # 旧配置使用 test_start，而生成路径在同一位置使用 val_start。
    """A legacy config writes test_start where the generated path writes val_start."""
    _assert_chronological(
        [
            {"fold": 0, "test_start": pd.Timestamp("2019-01-01")},
            {"fold": 1, "test_start": pd.Timestamp("2020-01-01")},
        ]
    )
    with pytest.raises(RuntimeError):
        _assert_chronological(
            [
                {"fold": 0, "test_start": pd.Timestamp("2020-01-01")},
                {"fold": 1, "test_start": pd.Timestamp("2019-01-01")},
            ]
        )


def test_most_recent_split_reads_the_boundaries_not_the_position() -> None:
    # 中文说明
    # 同样的折按三种顺序传入，结果应一致；splits[0] 和 splits[-1] 却会随排列而变化。
    """Same folds, three orders, one answer - unlike splits[0] and splits[-1]."""
    folds = [
        {
            "fold": 0,
            "val_end": pd.Timestamp("2023-11-29"),
            "train_start": pd.Timestamp("2013-01-17"),
        },
        {
            "fold": 1,
            "val_end": pd.Timestamp("2022-12-28"),
            "train_start": pd.Timestamp("2012-01-18"),
        },
        {
            "fold": 2,
            "val_end": pd.Timestamp("2016-12-23"),
            "train_start": pd.Timestamp("2006-01-13"),
        },
    ]
    for ordering in (folds, list(reversed(folds)), [folds[1], folds[2], folds[0]]):
        assert most_recent_split(ordering)["fold"] == 0
        assert earliest_train_start(ordering) == pd.Timestamp("2006-01-13")


def test_the_accessors_refuse_an_empty_fold_set() -> None:
    with pytest.raises(ValueError, match="No splits"):
        most_recent_split([])
    with pytest.raises(ValueError, match="No splits"):
        earliest_train_start([])


# ---------------------------------------------------------------------------
# 缩减运行范围时，应明确指出要保留的折（#1076）。
# ---------------------------------------------------------------------------


def _fold_set(ids: list[int]) -> list[dict]:
    # 中文说明
    # 各折都带有 *ID*，每折验证一年，ID 最小的折最早验证。
    """Folds carrying *ids*, one year of validation each, oldest id validating first."""
    return [
        {
            "fold": fold_id,
            "train_start": pd.Timestamp(f"{2011 + fold_id}-01-03"),
            "train_end": pd.Timestamp(f"{2015 + fold_id}-12-31"),
            "val_start": pd.Timestamp(f"{2016 + fold_id}-01-04"),
            "val_end": pd.Timestamp(f"{2017 + fold_id}-01-03"),
        }
        for fold_id in ids
    ]


def test_a_reduction_reads_the_fold_id_and_not_the_list_position() -> None:
    # 中文说明
    # 无论以何种顺序提供折集合，都应选回同样的两折。
    #
    # 从列表头部切片做不到这一点：反转列表后，它会返回最后两个 ID。
    """The same two folds come back whatever order the set is handed over in.

    A head slice cannot do this: on the reversed set it returns the last two ids.
    """
    ascending = _fold_set([0, 1, 2, 3])
    reversed_set = list(reversed(ascending))
    for ordering in (ascending, reversed_set, [ascending[3], ascending[1], ascending[0]]):
        assert {split["fold"] for split in select_folds(ordering, [0, 1])} == {0, 1}

    # 已被替换的列表头部切片，在同一组折上原本会返回的结果。
    assert {split["fold"] for split in reversed_set[:2]} == {3, 2}


def test_a_reduction_keeps_the_order_the_fold_set_was_given_in() -> None:
    # 中文说明
    # 选择操作只筛选、不重新排序。调用者负责保证时间顺序。
    """Selection filters; it does not reorder. Chronology is the caller's contract."""
    ascending = _fold_set([0, 1, 2, 3])
    assert [split["fold"] for split in select_folds(ascending, [2, 0])] == [0, 2]
    assert [split["fold"] for split in select_folds(list(reversed(ascending)), [0, 2])] == [2, 0]


def test_a_reduction_refuses_an_id_the_fold_set_does_not_carry() -> None:
    # 中文说明
    # 如果集合不完整，应当在此失败，避免悄悄按照较小的实验范围报告结果。
    #
    # 指定数量与明确指定折 ID 在此出现差别：对以折 2 开头的集合取 ``splits[:2]``，会得到两折，却把它们称为最初的两折。
    """A partial set fails here rather than quietly reporting a smaller experiment.

    This is where a count and a declaration part company: ``splits[:2]`` on a set
    that starts at fold 2 returns two folds and calls them the first two.
    """
    partial = _fold_set([2, 3, 4])
    with pytest.raises(ValueError, match=r"names \[0, 1\]"):
        select_folds(partial, range(2))
    assert [split["fold"] for split in partial[:2]] == [2, 3]


def test_a_reduction_that_keeps_no_fold_is_refused() -> None:
    with pytest.raises(ValueError, match="no fold ids"):
        select_folds(_fold_set([0, 1]), [])


def test_the_harness_count_and_the_selection_mean_the_same_folds() -> None:
    # 中文说明
    # 在测试框架边界的两侧，``MAX_FOLDS = n`` 都表示折 0..n-1。
    #
    # 对所有接受 ``PREVIEW_REDUCTIONS`` 的笔记本，``tests/pm_helpers.py`` 会把数量转换成 ID；三份直接读取 ``MAX_FOLDS`` 的笔记本则把 ``range(MAX_FOLDS)`` 传给 :func:`select_folds`。如果任一侧改成取最近的 n 折，同一次预览运行中的建模阶段和评估阶段就会分别使用样本两端。
    """``MAX_FOLDS = n`` means folds 0..n-1 on both sides of the harness boundary.

    ``tests/pm_helpers.py`` translates the count into ids for every notebook that
    takes ``PREVIEW_REDUCTIONS``; the three notebooks that read ``MAX_FOLDS``
    directly pass ``range(MAX_FOLDS)`` to :func:`select_folds`. If either side is
    ever changed to mean the most recent n instead, one preview run would reduce
    its model stages and its evaluation stages to opposite ends of the sample.
    """
    from tests.pm_helpers import PREVIEW_TRANSLATED_PARAMETERS

    key, cast, _aliases = PREVIEW_TRANSLATED_PARAMETERS["MAX_FOLDS"]
    assert key == "folds"
    assert cast(3) == [0, 1, 2]

    folds = _fold_set([0, 1, 2, 3])
    assert select_folds(folds, cast(3)) == select_folds(folds, range(3))


# --- 检查所有调用点以及辅助函数 -------------------------------------------------
#
# #845 替换了搜索 `splits[...]` 所能找到的五处头部切片，却漏了两处，因为 `fx_pairs/04_model_based_features.py` 和 `us_equities_panel/04_model_based_features.py` 都把这个列表叫作 `folds`。上面五个测试确认了 `select_folds` 的行为，但都发现不了这两个遗漏。

_FOLD_SET_NAMES = frozenset({"splits", "folds", "raw_folds", "cv_splits", "fold_set"})

# 这里列出虽对折列表切片、却并非缩小折数的情况。每项给出文件、源代码行，以及切片为何是在读取结构而不是保留指定数量的折。
_NOT_A_REDUCTION = {
    # 用 `zip(folds, folds[1:])` 成对遍历相邻的折。切片是配对中偏移一位的那一半，因此本来就包含第一折之外的所有折，无须声明保留数量。
    ("case_studies/etfs/11a_pca.py", "folds[1:]"),
}


def _sliced_fold_sets(source: str) -> list[tuple[int, str]]:
    # 中文说明
    # 找出*源代码*中的每个 `<fold set>[<slice>]` 表达式，返回（行号，文本）。
    """Every `<fold set>[<slice>]` expression in *source*, as (lineno, text)."""
    import ast

    hits: list[tuple[int, str]] = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Subscript) or not isinstance(node.slice, ast.Slice):
            continue
        target = node.value
        name = (
            target.id
            if isinstance(target, ast.Name)
            else target.attr
            if isinstance(target, ast.Attribute)
            else None
        )
        if name in _FOLD_SET_NAMES:
            hits.append((node.lineno, ast.unparse(node)))
    return hits


def test_no_case_study_reduces_a_fold_set_by_slicing_it() -> None:
    # 中文说明
    # 缩减范围应点明保留的折 ID，头部切片只能说明保留几折。
    #
    # 取最早还是最近的窗口是两种不同的实验，而切片没有记下是哪一种。因此，在 ml4t-diagnostic 0.1.4 中，代码完全没改，同一条表达式却改变了含义（#1076）。替代方法是 `select_folds`；这里的检查可以发现任何变量名下新出现的此类切片。
    """A reduction names the fold ids it keeps; a head slice names only how many.

    The two readings - the earliest windows or the most recent ones - are different
    experiments, and the slice records neither, so the same expression changed meaning
    at ml4t-diagnostic 0.1.4 without its code changing (#1076). `select_folds` is the
    replacement; this is the check that finds a new one under any variable name.
    """
    repo_root = Path(__file__).resolve().parents[1]
    offenders: list[str] = []
    for directory in ("case_studies", "utils"):
        for path in sorted((repo_root / directory).rglob("*.py")):
            rel = path.relative_to(repo_root).as_posix()
            for lineno, text in _sliced_fold_sets(path.read_text(encoding="utf-8")):
                if (rel, text) in _NOT_A_REDUCTION:
                    continue
                offenders.append(f"{rel}:{lineno}  {text}")

    assert not offenders, (
        "these reduce a fold set by slicing an ordered list:\n  "
        + "\n  ".join(offenders)
        + "\n\nUse `select_folds(splits, fold_ids)`, which names the folds it keeps and "
        "refuses an id the set does not carry. A slice that is reading structure rather "
        "than reducing belongs in `_NOT_A_REDUCTION` with the reason."
    )


def test_a_reduction_reads_the_fold_id_whichever_way_a_window_is_spelled() -> None:
    # 中文说明
    # #845 漏掉的两份笔记本构造的折字典结构不同。
    #
    # `fx_pairs/04_model_based_features` 用 `val_start`/`val_end` 命名窗口边界，并添加交易日计数；`us_equities_panel/04_model_based_features` 对同一窗口使用 `test_start`/`test_end`。`tests/overrides.yaml` 对这两份笔记本都没有覆盖，因为它没有给任何笔记本设置 `MAX_FOLDS`，所以这里直接检查两者现在所调用的折筛选操作。
    """The two notebooks #845 missed build differently-shaped fold dicts.

    `fx_pairs/04_model_based_features` names its window `val_start`/`val_end` and adds
    session counts; `us_equities_panel/04_model_based_features` names the same window
    `test_start`/`test_end`. Neither is exercised by `tests/overrides.yaml`, which sets
    `MAX_FOLDS` for no notebook, so the reduction each one now calls is checked here.
    """
    fx_pairs_shaped = [
        {
            "fold": i,
            "train_start": date(2016 + i, 1, 1),
            "train_end": date(2018 + i, 1, 1),
            "val_start": date(2018 + i, 1, 2),
            "val_end": date(2019 + i, 1, 1),
            "n_train": 500,
            "n_val": 250,
        }
        for i in range(4)
    ]
    uep_shaped = [
        {
            "fold": i,
            "train_start": date(2016 + i, 1, 1),
            "train_end": date(2018 + i, 1, 1),
            "test_start": date(2018 + i, 1, 2),
            "test_end": date(2019 + i, 1, 1),
        }
        for i in range(4)
    ]

    for folds in (fx_pairs_shaped, uep_shaped):
        kept = select_folds(folds, range(2))
        assert [f["fold"] for f in kept] == [0, 1]
        # 取最早的窗口，这与两份笔记本对 MAX_FOLDS 保留范围的说明相符。
        assert kept[0]["train_start"] == date(2016, 1, 1)
        # 集合中不存在的 ID 应被拒绝，不能悄悄跳过。
        with pytest.raises(ValueError, match="does not carry"):
            select_folds(folds, range(9))
