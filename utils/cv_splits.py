# 中文说明
# 为案例研究流水线生成交叉验证划分。
#
# 从 ``setup.yaml`` 读取 ``evaluation`` 配置节，
# 调用 ml4t-diagnostic 的 ``WalkForwardCV`` 生成滚动向前验证的日期边界。
# 所有案例研究（第 11 章起）使用的交叉验证划分
# 均以此为准。
#
# 用法：
#     from utils.cv_splits import generate_cv_splits, load_evaluation_config, make_walk_forward_config
#
#     # 按日期边界划分
#     splits = generate_cv_splits(dataset, case_study_id="etfs", label_buffer="21D")
#     for split in splits:
#         train_mask = (df[date_col] >= split["train_start"]) & (df[date_col] <= split["train_end"])
#         val_mask   = (df[date_col] >= split["val_start"])   & (df[date_col] <= split["val_end"])
#
#     # 用于库集成的 WalkForwardConfig
#     config = make_walk_forward_config("etfs", label_horizon="21D")
#
# 设计决策：
#     - 由 ml4t-diagnostic 的 WalkForwardCV 生成各折
#     - 按交易日历（NYSE、CME 等）划分，取代有误的 ppd 算法
#     - 按去重后的日期操作（可正确处理面板数据）
#     - 使用滚动训练窗口（遵循配置中的 train_size）
#     - 从留出集边界逐步向前回推
#     - 调用时传入 label_buffer（取决于标签，而非配置）
"""Cross-validation split generation for case study pipelines.

Reads the ``evaluation`` section from ``setup.yaml`` and generates
walk-forward date boundaries by delegating to ml4t-diagnostic's
``WalkForwardCV``. This is the single source of truth for CV splits
used by all case studies (Ch11+).

Usage:
    from utils.cv_splits import generate_cv_splits, load_evaluation_config, make_walk_forward_config

    # Date-boundary splits
    splits = generate_cv_splits(dataset, case_study_id="etfs", label_buffer="21D")
    for split in splits:
        train_mask = (df[date_col] >= split["train_start"]) & (df[date_col] <= split["train_end"])
        val_mask   = (df[date_col] >= split["val_start"])   & (df[date_col] <= split["val_end"])

    # WalkForwardConfig for library integration
    config = make_walk_forward_config("etfs", label_horizon="21D")

Design decisions:
    - Delegates fold generation to ml4t-diagnostic's WalkForwardCV
    - Calendar-aware splitting (NYSE, CME, etc.) replaces broken ppd arithmetic
    - Operates on unique dates (handles panel data correctly)
    - Rolling training windows (respects train_size from config)
    - Backward stepping from holdout boundary
    - label_buffer is provided at call time (depends on label, not config)
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import polars as pl
import yaml

from utils.artifact_specs import (
    DEFAULT_LABEL_BUFFER_UNIT,
    LABEL_BUFFER_UNITS,
    resolve_market_semantics,
)
from utils.paths import get_case_study_dir

if TYPE_CHECKING:
    from ml4t.diagnostic.splitters.config import WalkForwardConfig


# ---------------------------------------------------------------------------
# 日历名称映射：setup.yaml → pandas_market_calendars 的交易所名称
# ---------------------------------------------------------------------------
_CALENDAR_MAP: dict[str, str | None] = {
    "NYSE": "NYSE",
    "CME": "CME_Equity",
    "FX": "CME_FX",
    "crypto": None,  # 24/7 全天候交易，无交易日历
}


def _map_calendar_id(calendar: str | None) -> str | None:
    # 中文说明
    # 将 setup.yaml 中的日历名称映射为 pandas_market_calendars 的交易所名称。
    #
    # 对于 24/7 全天候交易的市场（加密货币），返回 None 以禁用按交易日历划分的功能。
    # 未识别的名称原样传递（若名称无效，库会报错）。
    """Map setup.yaml calendar name to pandas_market_calendars exchange name.

    Returns None for 24/7 markets (crypto) to disable calendar-aware splitting.
    Unknown names are passed through unchanged (will error in the library if invalid).
    """
    if calendar is None:
        return None
    return _CALENDAR_MAP.get(calendar, calendar)


def _normalize_duration(s: str) -> str:
    # 中文说明
    # 去除 ISO 8601 前缀（P、PT），并将单位别名规范化。
    #
    # 示例：P5Y → 5YE，P1Y → 1YE，PT8H → 8h，21D → 21D（不变）。
    """Strip ISO 8601 prefix (P, PT) and normalize unit aliases.

    Examples: P5Y → 5YE, P1Y → 1YE, PT8H → 8h, 21D → 21D (unchanged).
    """
    s = re.sub(r"^P?T?", "", s)
    s = re.sub(r"(\d+)H$", r"\1h", s)
    s = re.sub(r"(\d+)T$", r"\1min", s)
    s = re.sub(r"(\d+)Y$", r"\1YE", s)
    return s


def normalize_label_buffer(s: str) -> str:
    # 中文说明
    # 将标签缓冲期规范化，使其与 pd.Timedelta 兼容。
    #
    # 去除 ISO 前缀，统一单位，并将以月为单位的时长
    # 换算为天数，因为 pd.Timedelta 不接受有歧义的 'M'。
    """Normalize label buffer for pd.Timedelta compatibility.

    Strips ISO prefix, normalizes units, and converts month-based
    durations to day equivalents since pd.Timedelta rejects 'M' as ambiguous.
    """
    s = _normalize_duration(s)
    m = re.match(r"^(\d+)M$", s)
    if m:
        return f"{int(m.group(1)) * 30}D"
    return s


def _horizon_for_config(
    normalized_buffer: str,
    *,
    calendar_id: str | None,
    buffer_unit: str,
) -> int | str:
    # 中文说明
    # 将规范化后的缓冲期转换为划分器应采用的计量形式。
    #
    # 将以 ``D`` 为单位的缓冲期按 ``int`` 传入，库就会按**交易日**计数。
    # 这适用于按交易日排列的面板数据：若将 "21D" 解释为 ``pd.Timedelta("21 days")``，则仅约合 15
    # 个交易日，而留出集边界处的缓冲期不足会造成数据泄漏。对于按自然日确定的期限，
    # 例如 ``sp500_options`` 中距期权到期的 35 天，这种计数方式并不适用：
    # 按 35 个交易日计数会多剔除约两周的数据。
    #
    # 仅凭时长无法区分这两种含义，因此由标签声明计量方式，见
    # ``utils.artifact_specs.resolve_label_buffer_unit``。没有交易日历就无从计算交易日数，
    # 只能按时长本身解读。
    """Turn a normalized buffer into what the splitter should count.

    A ``D`` buffer is passed as an ``int`` so the library counts **sessions**, which is
    right for a session-gridded panel: "21D" as ``pd.Timedelta("21 days")`` is about 15
    sessions, and under-buffering the holdout boundary leaks. It is wrong for a
    calendar-anchored horizon such as ``sp500_options``' 35 days to option expiry, where
    counting 35 sessions over-trims by about two weeks.

    The duration cannot say which it is, so the label declares it -
    ``utils.artifact_specs.resolve_label_buffer_unit``. Without a calendar there are no
    sessions to count and the duration is the only reading available.
    """
    if buffer_unit not in LABEL_BUFFER_UNITS:
        raise ValueError(f"buffer_unit is {buffer_unit!r}, not one of {list(LABEL_BUFFER_UNITS)}")
    if buffer_unit != "sessions" or calendar_id is None:
        return normalized_buffer
    d_match = re.match(r"^(\d+)D$", normalized_buffer)
    return int(d_match.group(1)) if d_match else normalized_buffer


def _purge_holdout_touching_validation(
    val_idx: np.ndarray,
    timestamps: pd.DatetimeIndex,
    *,
    holdout_start: str | None,
    outcome_horizon: str,
    calendar_id: str | None,
    buffer_unit: str = DEFAULT_LABEL_BUFFER_UNIT,
) -> np.ndarray:
    # 中文说明
    # 排除标签终点到达或越过留出集起点的验证信号。
    #
    # ``buffer_unit`` 决定如何解读 ``outcome_horizon``，与确定各折边界时的规则相同：
    # 从边界所在位置向前回数交易日，或直接从边界日期
    # 减去一段日历时长。若将按自然日确定的期限解读为交易日数，
    # 剔除的范围就会超出标签实际覆盖的范围。
    """Exclude validation signals whose label endpoint reaches the holdout.

    ``buffer_unit`` decides how ``outcome_horizon`` is read, the same way it decides it
    for the fold geometry: sessions counted back from the boundary's position, or a
    calendar duration subtracted from the boundary itself. A calendar-anchored horizon
    read as sessions purges further than the label reaches.
    """
    if not holdout_start or outcome_horizon in {"", "0D", "0H"}:
        return val_idx

    boundary = pd.Timestamp(holdout_start)
    if timestamps.tz is not None:
        boundary = (
            boundary.tz_localize(timestamps.tz)
            if boundary.tzinfo is None
            else boundary.tz_convert(timestamps.tz)
        )
    elif boundary.tzinfo is not None:
        boundary = boundary.tz_localize(None)

    trading_day_match = re.fullmatch(r"(\d+)D", outcome_horizon)
    if calendar_id is not None and trading_day_match and buffer_unit == "sessions":
        horizon = int(trading_day_match.group(1))
        holdout_pos = int(timestamps.searchsorted(boundary, side="left"))
        return val_idx[val_idx < holdout_pos - horizon]

    cutoff = boundary - pd.Timedelta(outcome_horizon)
    return val_idx[timestamps[val_idx] < cutoff]


def load_evaluation_config(case_study_id: str) -> dict[str, Any]:
    # 中文说明
    # 从 setup.yaml 读取 evaluation 配置节。
    #
    # 参数
    # ----------
    # case_study_id : str
    #     案例研究标识符（例如 "etfs"、"crypto_perps_funding"）。
    #
    # 返回值
    # -------
    # dict
    #     评估配置，包含以下键：n_splits、train_size、val_size、
    #     holdout_start、holdout_end、calendar。
    """Read the evaluation section from setup.yaml.

    Parameters
    ----------
    case_study_id : str
        Case study identifier (e.g., "etfs", "crypto_perps_funding").

    Returns
    -------
    dict
        Evaluation config with keys: n_splits, train_size, val_size,
        holdout_start, holdout_end, calendar.
    """
    import os

    setup_path = get_case_study_dir(case_study_id) / "config" / "setup.yaml"
    setup: dict[str, Any] = {}
    if setup_path.exists():
        with open(setup_path) as f:
            setup = yaml.safe_load(f) or {}
    if "evaluation" not in setup:
        # 使用 ML4T_OUTPUT_DIR 隔离输出时，重定向后的 setup.yaml 可能
        # 不存在，或缺少人工维护的配置节。此时改用源文件。
        test_output = os.environ.get("ML4T_OUTPUT_DIR")
        if test_output:
            from utils import CASE_STUDIES_DIR

            source_path = CASE_STUDIES_DIR / case_study_id / "config" / "setup.yaml"
            if source_path.exists():
                with open(source_path) as f:
                    setup = yaml.safe_load(f) or {}
    if "evaluation" not in setup:
        raise KeyError(
            f"No 'evaluation' section in {setup_path}. "
            f"Expected keys: n_splits, train_size, val_size, holdout_start, holdout_end, calendar."
        )
    evaluation = dict(setup["evaluation"])
    market_semantics = resolve_market_semantics(case_study_id, setup)
    if market_semantics.get("calendar") and not evaluation.get("calendar"):
        evaluation["calendar"] = market_semantics["calendar"]
    return evaluation


def make_walk_forward_config(
    case_study_id: str,
    label_horizon: str = "0D",
    date_col: str = "timestamp",
    *,
    buffer_unit: str = DEFAULT_LABEL_BUFFER_UNIT,
) -> WalkForwardConfig:
    # 中文说明
    # 根据案例研究的 setup.yaml 创建 WalkForwardConfig。
    #
    # 利用 ml4t-diagnostic 库内置的别名，将 setup.yaml 的 evaluation 配置节
    # 映射到该库的 WalkForwardConfig
    # （val_size→test_size、holdout_start→test_start 等）。
    #
    # 参数
    # ----------
    # case_study_id : str
    #     案例研究标识符（例如 "etfs"）。
    # label_horizon : str，默认值为 "0D"
    #     以时长字符串表示的标签缓冲期（例如 fwd_ret_21d 对应 "21D"）。
    # date_col : str，默认值为 "timestamp"
    #     数据集的时间戳列名。
    #
    # 返回值
    # -------
    # WalkForwardConfig
    #     已按该案例研究的滚动向前验证方案配置。
    """Create a WalkForwardConfig from a case study's setup.yaml.

    Bridges the setup.yaml evaluation section to the ml4t-diagnostic
    library's WalkForwardConfig, using its built-in aliases
    (val_size→test_size, holdout_start→test_start, etc.).

    Parameters
    ----------
    case_study_id : str
        Case study identifier (e.g., "etfs").
    label_horizon : str, default "0D"
        Label buffer as duration string (e.g., "21D" for fwd_ret_21d).
    date_col : str, default "timestamp"
        Timestamp column name for the dataset.

    Returns
    -------
    WalkForwardConfig
        Configured for the case study's walk-forward protocol.
    """
    from ml4t.diagnostic.splitters import WalkForwardConfig

    eval_config = load_evaluation_config(case_study_id)
    calendar_id = _map_calendar_id(eval_config.get("calendar"))
    normalized_horizon = _horizon_for_config(
        normalize_label_buffer(label_horizon), calendar_id=calendar_id, buffer_unit=buffer_unit
    )

    return WalkForwardConfig(
        n_splits=eval_config["n_splits"],
        train_size=_normalize_duration(str(eval_config["train_size"])),
        val_size=_normalize_duration(str(eval_config["val_size"])),
        holdout_start=eval_config.get("holdout_start"),
        holdout_end=eval_config.get("holdout_end"),
        label_horizon=normalized_horizon,
        calendar_id=calendar_id,
        timestamp_col=date_col,
        fold_direction="backward",
    )


def make_wf_config(
    case_study_id: str,
    label_horizon: str = "0D",
    date_col: str = "timestamp",
    *,
    buffer_unit: str = DEFAULT_LABEL_BUFFER_UNIT,
) -> WalkForwardConfig:
    # 中文说明
    # make_walk_forward_config 的向后兼容别名。
    """Backward-compatible alias for make_walk_forward_config."""
    return make_walk_forward_config(
        case_study_id=case_study_id,
        label_horizon=label_horizon,
        date_col=date_col,
        buffer_unit=buffer_unit,
    )


def generate_cv_splits(
    dataset: pl.DataFrame | pd.DataFrame,
    case_study_id: str | None = None,
    setup_path: Path | None = None,
    label_buffer: str = "0D",
    outcome_horizon: str | None = None,
    date_col: str = "timestamp",
    *,
    buffer_unit: str = DEFAULT_LABEL_BUFFER_UNIT,
    cv_config: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    # 中文说明
    # 根据评估配置生成滚动向前验证的日期划分。
    #
    # 调用 ml4t-diagnostic 的 ``WalkForwardCV`` 按交易日历生成各折。
    # 从 ``setup.yaml`` 读取 ``evaluation`` 配置节
    # （通过 ``case_study_id`` 或 ``setup_path`` 定位文件）。
    #
    # 参数
    # ----------
    # dataset : pl.DataFrame 或 pd.DataFrame
    #     包含日期或时间戳列的数据集。仅用于提取不重复的
    #     时间戳，无需使用完整的面板数据行。
    # case_study_id : str，可选
    #     案例研究标识符，用于定位 setup.yaml。
    # setup_path : Path，可选
    #     setup.yaml 的显式路径，优先于 case_study_id。
    # label_buffer : str，默认值为 "0D"
    #     train_end 与 val_start 之间的间隔，长度与标签期限一致。
    #     具体取值由训练所用的标签决定（例如 fwd_ret_21d 对应 "21D"）。
    # outcome_horizon : str，可选
    #     未来结果的观察期限，用于确保验证标签的终点在留出集开始之前。该期限可能
    #     短于训练集与验证集之间出于审慎考虑而设置的缓冲期。
    # date_col : str，默认值为 "timestamp"
    #     日期或时间戳列的名称。
    # cv_config : dict，可选
    #     直接传入 cv_config 字典（例如来自 cv_config.json）。
    #     若提供此参数，则忽略 case_study_id 和 setup_path。
    #
    # 返回值
    # -------
    # list[dict]
    #     各折的划分字典，键为 ``fold``、``train_start``、``train_end``、
    #     ``val_start``、``val_end``，**按时间从早到晚排列**。第 0 折
    #     在最早的窗口上验证，其 ``train_start`` 也最早。
    #     列表的最后一项是最近的一折。返回列表前会通过断言检查顺序，
    #     因此顺序不会悄然改变。
    #
    #     仅在确实需要按上述顺序取某个位置时才使用索引。要找出“最近的一折”
    #     和“留出集之前的全部可用历史数据”，请分别调用
    #     :func:`most_recent_split` 和 :func:`earliest_train_start`。它们读取的是
    #     日期边界，而非列表位置，因此无论列表如何排序，都能得到正确结果。
    #     此前排序方式改变时，这两个函数的行为也没有改变。
    """Generate walk-forward date splits from evaluation config.

    Delegates to ml4t-diagnostic's ``WalkForwardCV`` for calendar-aware
    fold generation. Reads the ``evaluation`` section from ``setup.yaml``
    (via ``case_study_id`` or ``setup_path``).

    Parameters
    ----------
    dataset : pl.DataFrame or pd.DataFrame
        Dataset with a date/timestamp column. Only used to extract unique
        timestamps -- the full panel rows are not needed.
    case_study_id : str, optional
        Case study identifier. Used to locate setup.yaml.
    setup_path : Path, optional
        Explicit path to setup.yaml. Takes precedence over case_study_id.
    label_buffer : str, default "0D"
        Gap between train_end and val_start sized to the label horizon.
        Determined by the label being trained on (e.g., "21D" for fwd_ret_21d).
    outcome_horizon : str, optional
        Forward-outcome horizon used to seal validation before holdout. This may
        be shorter than a deliberately conservative train-to-validation buffer.
    date_col : str, default "timestamp"
        Name of the date/timestamp column.
    cv_config : dict, optional
        Pass a cv_config dict directly (e.g. from cv_config.json).
        If provided, case_study_id and setup_path are ignored.

    Returns
    -------
    list[dict]
        Split dicts with keys ``fold``, ``train_start``, ``train_end``,
        ``val_start``, ``val_end``, **ordered oldest first**. Fold 0 validates
        on the earliest window and carries the earliest ``train_start``; the
        last element is the most recent fold. The order is asserted before the
        list is returned, so it cannot change silently.

        Index it only when you mean a position in that order. For "the most
        recent fold" and "everything available before the holdout", call
        :func:`most_recent_split` and :func:`earliest_train_start`, which read
        the boundaries rather than the position and are correct whatever order
        the list is in - they did not change when the order did.
    """
    from ml4t.diagnostic.splitters import WalkForwardCV
    from ml4t.diagnostic.splitters.config import WalkForwardConfig as LibWalkForwardConfig

    # 旧版处理路径使用预先计算并显式列出的划分。这些划分遵循与动态生成的划分相同的约定，
    # 因为调用方无法判断列表来自哪条路径，
    # 而且在两种情况下都会以相同方式解读第 0 折。
    if cv_config is not None and "splits" in cv_config:
        precomputed = cv_config["splits"]
        _assert_chronological(precomputed, source="the precomputed splits in cv_config")
        return precomputed

    # 规范化标签缓冲期（去除 ISO 前缀，换算 M → 天数）
    label_buffer = normalize_label_buffer(label_buffer)
    outcome_horizon = normalize_label_buffer(outcome_horizon or label_buffer)

    # 加载评估配置
    if cv_config is not None:
        # 旧版 cv_config 字典
        test_size_key = "val_size" if "val_size" in cv_config else "test_size"
        holdout_start_key = "holdout_start" if "holdout_start" in cv_config else "test_start"
        holdout_end_key = "holdout_end" if "holdout_end" in cv_config else "test_end"
        eval_config = {
            "n_splits": cv_config["n_splits"],
            "train_size": str(cv_config["train_size"]),
            "val_size": str(cv_config[test_size_key]),
            "holdout_start": cv_config.get(holdout_start_key),
            "holdout_end": cv_config.get(holdout_end_key),
            "calendar": cv_config.get("calendar"),
            "step_size": cv_config.get("step_size"),
            "expanding": bool(cv_config.get("expanding", False)),
        }
    elif setup_path is not None:
        with open(setup_path) as f:
            setup = yaml.safe_load(f)
        eval_config = dict(setup["evaluation"])
    elif case_study_id is not None:
        eval_config = load_evaluation_config(case_study_id)
    else:
        raise ValueError("Provide either case_study_id, setup_path, or cv_config")

    # 将日历名称映射为库使用的交易所名称
    calendar_id = _map_calendar_id(eval_config.get("calendar"))

    # 有交易日历且缓冲期以 D 为单位时，以 int 类型传入 label_horizon，
    # 使库按交易日而非自然日解读该值。这样可纠正缓冲期不足的问题：
    # "21D" → pd.Timedelta("21 days") → ~15 个交易日，
    # 少于原本需要的 21 个交易日。
    label_horizon = _horizon_for_config(
        label_buffer, calendar_id=calendar_id, buffer_unit=buffer_unit
    )

    # 构建 WalkForwardConfig（库中的 Pydantic 模型）
    config = LibWalkForwardConfig(
        n_splits=eval_config["n_splits"],
        train_size=_normalize_duration(str(eval_config["train_size"])),
        val_size=_normalize_duration(str(eval_config["val_size"])),
        holdout_start=eval_config.get("holdout_start"),
        holdout_end=eval_config.get("holdout_end"),
        label_horizon=label_horizon,
        calendar_id=calendar_id,
        fold_direction="backward",
        step_size=eval_config.get("step_size"),
    )

    # 从数据集中提取不重复的时间戳并排序
    if isinstance(dataset, pl.DataFrame):
        unique_ts = dataset.select(date_col).unique().sort(date_col).to_series().to_pandas()
    else:
        unique_ts = pd.Series(sorted(dataset[date_col].dropna().unique()))

    if len(unique_ts) == 0:
        raise ValueError("No timestamps found in dataset")

    # 为划分器构建以 DatetimeIndex 为索引的单列 DataFrame
    ts_index = pd.DatetimeIndex(unique_ts)
    input_tz_naive = ts_index.tz is None
    if input_tz_naive:
        ts_index = ts_index.tz_localize("UTC")
    ts_df = pd.DataFrame(
        {"_dummy": np.zeros(len(ts_index), dtype=np.int8)},
        index=ts_index,
    )

    # 根据已确定的滚动窗口或扩展窗口模式创建 WalkForwardCV。
    cv = WalkForwardCV(config=config)
    cv.expanding = bool(eval_config.get("expanding", False))

    # 生成划分并提取日期边界。
    # 使边界时间戳与输入数据同样带有或不带时区信息，以便比较。
    def _ts(idx):
        t = ts_index[idx]
        return t.tz_localize(None) if input_tz_naive else t

    splits = []
    for fold_i, (train_idx, val_idx) in enumerate(cv.split(ts_df)):
        val_idx = _purge_holdout_touching_validation(
            val_idx,
            ts_index,
            holdout_start=eval_config.get("holdout_start"),
            outcome_horizon=outcome_horizon,
            calendar_id=calendar_id,
            buffer_unit=buffer_unit,
        )
        if len(val_idx) == 0:
            raise ValueError(
                f"Fold {fold_i} has no validation timestamps after purging labels that "
                "touch the holdout boundary"
            )
        splits.append(
            {
                "fold": fold_i,
                "train_start": _ts(train_idx[0]),
                "train_end": _ts(train_idx[-1]),
                "val_start": _ts(val_idx[0]),
                "val_end": _ts(val_idx[-1]),
            }
        )

    _assert_chronological(splits)
    return splits


def _assert_chronological(
    splits: list[dict[str, Any]],
    source: str = "generate_cv_splits",
) -> None:
    # 中文说明
    # 若各折未按时间从早到晚排列，则报错。
    #
    # ``ml4t-diagnostic`` 0.1.4 从留出测试集的边界向前回推，
    # 构建验证窗口，再按时间顺序输出构建好的各折。因此，
    # 第 0 折在最早的窗口上验证，折编号随时间递增。
    # 此前所有版本都按相反顺序输出相同的窗口。大约有
    # 四十处调用依赖这一顺序：有些按索引取折，有些把折编号
    # 写入产物，供后续阶段按编号读回。若库再次颠倒顺序，
    # 这些调用仍会正常运行，但所指的时间顺序会在不知不觉中反转。
    # 这项检查会让程序在出现这种情况时立即报错。
    #
    # 这项检查也适用于显式列出划分的 ``cv_config``。调用方无法
    # 判断列表来自哪条路径。如果已保存的折集合仍按从晚到早排列，
    # 编号 0 就对应最新窗口，而现在动态生成的划分都将编号 0
    # 分配给最早的窗口。按编号连接时，这两种含义就会混在一起。
    # 仓库中有两份已提交的配置包含预先计算的划分，直到 2026-09-07，
    # 这里对两者编号顺序的描述都是反的。现在两者均按从早到晚排列，
    # 也都与各自案例研究中已登记的记录一致：
    # ``us_firm_characteristics/config/cv_config.json`` 的折在 #791 中重新编号，
    # 做法是重新运行案例研究，而非迁移已有数据行。
    # ``fx_pairs/config/cv_config.json`` 原先按从晚到早排列，从验证起点为
    # 2023-01-03 的第 0 折回溯至验证起点为 2016-01-05 的第 7 折。直到 #1073
    # 为其重新编号，这里的检查才予以通过。这次不必重新运行案例研究：已登记的 148 份训练规格
    # 本就是由 0.1.4 的生成器写入的，编号按时间递增。因此，已提交的文件只是一份过时的记录，
    # 并未用作输入。没有笔记本读取它，因为 ``generate_cv_splits``
    # 只在调用方显式传入 ``cv_config=`` 时才使用预先计算的划分。
    # ``us_equities_panel`` 的配置完全没有 ``splits`` 列表，而是动态生成划分，
    # 因此不涉及这个问题。
    #
    # ``tests/test_cv_splits.py`` 直接对已提交的文件执行断言，检查上述状态。
    # 这样就有了可执行的检查，无需依赖可能过时的注释，
    # 这段注释就曾经过时。
    """Fail if the folds are not ordered oldest first.

    ``ml4t-diagnostic`` 0.1.4 constructs the backward validation windows from the
    held-out test boundary and then emits the completed folds chronologically, so
    fold 0 validates on the earliest window and the fold id increases with time.
    Every earlier release emitted the same windows in the opposite order. Roughly
    forty call sites read that order - some by indexing, some by writing the fold
    id into an artifact a later stage reads back by id - and a library change that
    reversed it again would leave all of them running while quietly meaning the
    opposite. This turns that into an immediate failure.

    It applies to a ``cv_config`` carrying explicit splits too. A caller cannot
    tell which path produced its list, so a stored fold set that still runs newest
    first hands fold id 0 to the latest window while everything built through the
    generated path now hands it to the earliest, and the two meanings meet in a
    join. Two committed configs carry precomputed splits, and this named them the
    wrong way round until 2026-09-07. Both now run oldest first and both agree with
    what their case study has registered:
    ``us_firm_characteristics/config/cv_config.json`` was renumbered by #791, which
    re-ran the case study rather than migrating its rows.
    ``fx_pairs/config/cv_config.json`` ran newest first, fold 0 validating from
    2023-01-03 down to fold 7 at 2016-01-05, and was refused here until #1073
    renumbered it. That one cost no re-run: its 148 registered training specs were
    already written by 0.1.4's generator and carry ascending ids, so the committed
    file was a stale record rather than an input - no notebook reads it, because
    ``generate_cv_splits`` takes the precomputed path only for a caller that passes
    ``cv_config=`` explicitly. ``us_equities_panel``'s config carries no ``splits``
    list at all and goes through the generated path, so it is not in question.

    ``tests/test_cv_splits.py`` asserts that state directly on the committed files,
    so it is executable rather than a comment that can go stale the way this one
    did.
    """
    val_starts = [_split_value(s, "val_start", "test_start") for s in splits]
    if any(later <= earlier for earlier, later in zip(val_starts, val_starts[1:], strict=False)):
        raise RuntimeError(
            f"{source} produced folds that are not ordered oldest first: "
            f"val_starts {[str(v) for v in val_starts]}. Fold 0 is read as the "
            "earliest fold everywhere, and stage-04 artifacts carry these ids, so a "
            "descending set joins each fold against the wrong end of the sample. "
            "Renumber the source rather than reversing it at the call site."
        )
    # 除了顺序，还要检查编号。将降序列表反转后，列表虽然从早到晚排列，
    # 第 0 折却仍对应最新窗口，而所有连接都以编号为依据。
    ids = [s["fold"] for s in splits]
    if ids != list(range(len(splits))):
        raise RuntimeError(
            f"{source} produced fold ids {ids} against list positions "
            f"{list(range(len(splits)))}. The list runs oldest first, so fold 0 is "
            "the earliest fold and the ids have to follow the positions - a "
            "downstream artifact is joined on the id, never on the position."
        )


def _split_value(split: dict[str, Any], *names: str) -> Any:
    # 中文说明
    # 按给定顺序读取划分中第一个有值的键，以便兼容已保存配置中的键名写法。
    """Read the first key a split carries, so a stored config's spelling still resolves."""
    for name in names:
        if split.get(name) is not None:
            return split[name]
    raise KeyError(f"split carries none of {names}: {sorted(split)}")


def most_recent_split(splits: Sequence[dict[str, Any]]) -> dict[str, Any]:
    # 中文说明
    # 验证窗口结束时间最晚的一折。
    #
    # 根据窗口边界而非列表位置取折，因此无论该折位于列表哪一端，
    # 结果都正确。调用方需要“最近的一折”时，应使用此函数。
    # 以 ``last_fold`` 命名的 ``splits[-1]`` 取到的是*最早*的一折。
    """The fold whose validation window ends last.

    Reads the boundaries rather than a list position, so it is correct whichever
    end of the list that fold sits at. Use it wherever a caller means "the latest
    fold" - ``splits[-1]`` under the name ``last_fold`` takes the *earliest* one.
    """
    if not splits:
        raise ValueError("No splits to choose from")
    return max(splits, key=lambda s: pd.Timestamp(s["val_end"]))


def earliest_train_start(splits: Sequence[dict[str, Any]]) -> pd.Timestamp:
    # 中文说明
    # 所有折中最早的训练起点，即“全部可用历史数据”的起点。
    #
    # 为留出集评估重新训练模型时，要使用留出集边界之前的全部历史数据，
    # 起点应取所有折的 ``min(train_start)``，不能只看某一折的
    # 起点。如果只读取某一折的 ``train_start``，重新训练的窗口就会短于应有长度，
    # 无论这一折位于列表的哪一端。
    """The earliest training start across the folds - "everything available".

    A holdout retrain trains on the whole history before the holdout boundary,
    which is ``min(train_start)`` over the fold set and never one fold's own
    start. Reading a single fold's ``train_start`` hands the retrain a shorter
    window than it should have, whichever end of the list that fold sits at.
    """
    if not splits:
        raise ValueError("No splits to choose from")
    return min(pd.Timestamp(s["train_start"]) for s in splits)


def select_folds(
    splits: Sequence[dict[str, Any]],
    fold_ids: Iterable[int],
) -> list[dict[str, Any]]:
    # 中文说明
    # 选取编号在 *fold_ids* 中的折，并保持它们在 *splits* 中的顺序。
    #
    # 缩减折集合时，必须指明保留**哪些**折。只从有序列表的一端取指定数量的折，
    # 无法说明这一点：在 ml4t-diagnostic 0.1.4 之前，``splits[:2]`` 保留最近的两折，
    # 从该版本起则保留最早的两折。这两种含义都没有明确记录，
    # 于是相同的代码悄然变成了另一个实验。
    # 有三个案例研究曾以这种方式缩减折集合（#1076）。
    #
    # 明确指定编号，也便于对照窗口核查缩减结果：
    # 读者可以拿 ``[0, 1]`` 与各折的窗口表核对，但如果不知道列表由哪个版本生成，
    # 就无从核对 ``[:2]`` 选了哪些折。
    #
    # 各模型系列已对预览运行中用于缩减折集合的 ``folds`` 键采用同一约定
    # （``case_studies/utils/linear.py`` 和
    # ``case_studies/utils/gbm.py`` 都按编号筛选，遇到折集合中不存在的编号
    # 就会报错）。``MAX_FOLDS = n`` 是按数量表达这一约定的形式。
    # 对于每个接受 ``PREVIEW_REDUCTIONS`` 的笔记本，测试框架都在
    # ``tests/pm_helpers.py::PREVIEW_TRANSLATED_PARAMETERS`` 中将数量转换为编号：
    # ``list(range(n))``，即最早的 n 折。直接读取 ``MAX_FOLDS`` 的笔记本
    # 会在此处传入 ``range(MAX_FOLDS)``，含义相同。
    #
    # 异常
    # ------
    # ValueError
    #     当 *fold_ids* 为空或指定了折集合中不存在的编号时抛出。
    #     如果实际保留的折数少于要求却不报错，缩减后的实验就会与保留了全部指定折的实验
    #     以同一名称报告结果。
    """The folds carrying *fold_ids*, in the order they appear in *splits*.

    A reduction has to say **which** folds it keeps. A count off one end of an
    ordered list does not: ``splits[:2]`` kept the two most recent folds before
    ml4t-diagnostic 0.1.4 and keeps the two earliest after it, and neither reading
    is written down anywhere, so the same code silently became a different
    experiment. Three case studies reduced their fold set that way (#1076).

    Naming the ids is also what makes the reduction checkable against the windows:
    a reader can hold ``[0, 1]`` against the fold table, and cannot hold ``[:2]``
    against anything without knowing which release produced the list.

    This is the same contract the model families already apply to the ``folds``
    key of a preview reduction (``case_studies/utils/linear.py`` and
    ``case_studies/utils/gbm.py`` both filter by id and refuse an id the fold set
    does not carry). ``MAX_FOLDS = n`` is the count form of it, and
    ``tests/pm_helpers.py::PREVIEW_TRANSLATED_PARAMETERS`` is where the harness
    turns that count into ids for every notebook that takes ``PREVIEW_REDUCTIONS``:
    ``list(range(n))``, the earliest n. A notebook that reads ``MAX_FOLDS``
    directly passes ``range(MAX_FOLDS)`` here and means the same thing by it.

    Raises
    ------
    ValueError
        If *fold_ids* is empty, or names an id the fold set does not carry. A
        reduction that silently keeps fewer folds than it asked for reports under
        the same name as one that got what it asked for.
    """
    requested = [int(fold_id) for fold_id in fold_ids]
    if not requested:
        raise ValueError("select_folds was given no fold ids; a reduction has to keep some fold")
    available = {int(_split_value(s, "fold")): s for s in splits}
    missing = sorted(set(requested) - set(available))
    if missing:
        raise ValueError(
            f"fold reduction names {missing}, which the fold set does not carry - "
            f"it has {sorted(available)}. Reduce to ids that exist rather than to a "
            "count, so a set with fewer folds than expected fails here instead of "
            "reporting a smaller experiment under the same name."
        )
    wanted = set(requested)
    return [s for s in splits if int(_split_value(s, "fold")) in wanted]
