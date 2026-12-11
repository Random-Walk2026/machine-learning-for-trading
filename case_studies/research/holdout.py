from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from datetime import time as dt_time
from typing import Any

import pandas as pd
import polars as pl

_FOLD_FIELDS = ("fold", "train_start", "train_end", "val_start", "val_end")


def _validation_folds(validation_spec: Mapping[str, Any]) -> list[dict[str, Any]]:
    computation = validation_spec.get("computation")
    if not isinstance(computation, dict):
        raise ValueError("holdout CV derivation requires a current resolved training specification")
    cv = computation.get("cv")
    if not isinstance(cv, dict):
        raise ValueError("selected training specification has no resolved CV interval")
    folds = cv.get("folds")
    if not isinstance(folds, list) or not folds:
        raise ValueError("selected training specification has no resolved validation folds")
    missing = {name for fold in folds for name in _FOLD_FIELDS if name not in fold}
    if missing:
        raise ValueError(f"validation folds are missing boundaries: {sorted(missing)}")
    return [dict(fold) for fold in folds]


def widest_label_buffer(case_study: str, setup: Mapping[str, Any]) -> tuple[str, str]:
    # 中文说明
    # 返回该案例所有标签声明的最长缓冲期，并指出它属于哪个标签。
    #
    # 留出集本身只对应一折。按折生成的时序产物在每个折编号下仅有一组时间边界，而按折拟合的特征能够使用到哪些信息，取决于该特征的 ``train_end``。之后无论使用哪个标签训练模型，都必须采用同一组分折边界。因此，需要确定的是采用哪个标签的缓冲期。
    #
    # 应取最长缓冲期。较短的缓冲期会带来泄漏风险。例如，以一天缓冲期建立一折，再用它训练预测期为二十一个交易日的模型，模型就会读到这样的训练行：其特征估计已经使用了该模型自身 ``train_end`` 之后二十个交易日的数据。这正是设置缓冲期所要防止的泄漏，只是这一次信息从特征进入，而非从标签进入。采用最长缓冲期会让较短预测期的模型多隔开一段时间。这是较为保守的代价；在实测案例中，不过是数千个交易日中的二十天。
    #
    # 标签取自 ``labels.primary`` 和 ``labels.variants``，再通过 :func:`utils.artifact_specs.resolve_label_buffer` 解析。因此，如果某个标签有自身的规格产物，仍优先采用该规格，不会被通用配置块覆盖。
    """Return the widest buffer any of a case study's labels declares, and whose it is.

    The holdout fold is one fold. A fold-scoped temporal artifact carries a single set of
    boundaries per fold id, and a fold-fitted feature's ``train_end`` is what that feature
    knows, so the fold's geometry has to be the same whichever label a model is later fitted
    on. That leaves one question: which buffer.

    It is the widest, and the narrow ones are unsafe rather than merely tighter. A fold built
    on a one-day buffer and handed to a twenty-one-day model gives that model training rows
    whose features were fitted on data twenty sessions past its own ``train_end`` - the leak
    the buffer exists to prevent, arriving through the feature instead of the label. The
    widest buffer costs the shorter-horizon models a longer gap than they need, which is the
    conservative direction and, on the case studies measured, twenty sessions out of thousands.

    Labels are read from ``labels.primary`` and ``labels.variants`` and resolved through
    :func:`utils.artifact_specs.resolve_label_buffer`, so a label carrying its own spec
    artifact still wins over the setup block.
    """
    from utils.artifact_specs import resolve_label_buffer, resolve_label_buffer_unit
    from utils.cv_splits import normalize_label_buffer

    labels = setup.get("labels") or {}
    names = [str(labels["primary"])] if labels.get("primary") else []
    names += [str(name) for name in (labels.get("variants") or [])]
    if not names:
        raise ValueError(f"{case_study} declares no labels, so no holdout buffer can be derived")

    widest: tuple[pd.Timedelta, str, str] | None = None
    units: dict[str, str] = {}
    for name in names:
        buffer = resolve_label_buffer(case_study, name, setup)
        if not buffer:
            continue
        units[name] = resolve_label_buffer_unit(case_study, name, setup)
        span = pd.Timedelta(normalize_label_buffer(buffer))
        if widest is None or span > widest[0]:
            widest = (span, str(buffer), name)
    # 比较声明的持续时间时，先将其表示为时间差，再确定哪一个“最长”。只有各标签以同一口径计时，这种比较才成立。21 个交易日和 21 个日历日跨度不同；若两者都按普通时间差读取，就会被判为相等，留出集将随碰巧排在最前面的标签而锁定。遇到混合声明应直接拒绝。当前没有案例这样混用；将来如果出现，应先转换到共同的时间轴再比较。
    if len(set(units.values())) > 1:
        by_unit = {
            unit: sorted(n for n, u in units.items() if u == unit) for unit in set(units.values())
        }
        raise ValueError(
            f"{case_study} declares buffers in more than one unit ({by_unit}), and the "
            "widest buffer is chosen by comparing them as durations, which a session "
            "count and a calendar span cannot be compared as. Declare one unit for the "
            "case study, or give the holdout seal an explicit buffer."
        )
    if widest is None:
        raise ValueError(
            f"{case_study} declares labels {names} and a buffer for none of them, so the gap "
            "sealing holdout training from the holdout window cannot be derived"
        )
    return widest[1], widest[2]


def _boundary_iso(moment: pd.Timestamp) -> str:
    # 中文说明
    # 按相应数据面板自身的日期表示方式输出分折边界。
    #
    # 零点的边界在日频面板中表示一个日期。写成 `2023-11-29T00:00:00` 会让读取方以为面板还区分日内时刻，但实际并不区分。所有日频面板都将日期存为 `Date`；当 Polars 尝试把完整的 ISO 日期时间读入 `Date` 时，会返回空值，不会直接截断。这使目标程序无法读回专门写给它的边界。若原数据确有日内时刻，仍会保留。例如 `crypto_perps_funding` 和 `nasdaq100_microstructure` 都是日内面板，边界并非零点。
    """Render a fold boundary the way the panel it describes carries its dates.

    A midnight boundary is a date, and writing it as `2023-11-29T00:00:00` says the panel
    has a time of day that it does not. Every daily panel stores its dates as `Date`, and
    Polars reads a full ISO datetime into `Date` as null rather than truncating it, so the
    datetime rendering could not be read back by the consumer it was written for. The time
    is kept when there is one - `crypto_perps_funding` and `nasdaq100_microstructure` are
    intraday and their boundaries are not midnight.
    """
    if moment.time() == dt_time(0, 0):
        return moment.date().isoformat()
    return moment.isoformat()


def _on_panel_clock(moment: pd.Timestamp, zone: Any) -> pd.Timestamp:
    # 中文说明
    # 按面板记录观测时所用的时区读取边界。
    #
    # ``evaluation.holdout_start`` 是日期，只有明确它属于哪个时区，才能把它对应到一个时刻。折边界则是从面板中取得的实际时刻，在日内面板中带有时区。pandas 不会擅自选择时区来比较两者，推导尚未开始计算就会报错 ``Cannot compare tz-naive and tz-aware timestamps``（无法比较无时区和有时区的时间戳）。各日频案例的面板都不带时区，因而没暴露这个问题；首次出问题的是 ``crypto_perps_funding``。
    #
    # 这里要为原本没有时区的日期指定本地时区，而非先把它理解为某个别处的时刻再转换。窗口使用案例实际交易的日历，因此 2024-01-01 应指该交易日历上的当地零点，不能先取 UTC 零点再换算到当地。
    """Read a boundary on the clock the panel keeps its own observations on.

    ``evaluation.holdout_start`` is a date, and a date is not a moment until something says
    which clock it is read on. The fold boundaries are moments, taken from the panel, so an
    intraday panel carries them tz-aware; pandas then refuses to compare the two rather than
    assuming a zone, and the derivation raises ``Cannot compare tz-naive and tz-aware
    timestamps`` before it computes anything. Every daily case study escaped it because its
    panel is tz-naive, which is why this surfaced first on ``crypto_perps_funding``.

    Localizing rather than converting is what keeps the declaration meaning what it says: the
    window is declared in the calendar the case study trades on, so 2024-01-01 is midnight on
    that calendar and not midnight UTC shifted into it.
    """
    if zone is None or moment.tzinfo is not None:
        return moment
    return moment.tz_localize(zone)


def build_holdout_cv(
    validation_spec: Mapping[str, Any],
    *,
    case_study: str,
    timeline: Sequence[Any],
    label: str | None = None,
    train_start_floor: Any | None = None,
) -> dict[str, Any]:
    # 中文说明
    # 推导唯一的留出集交叉验证区间，以便重新拟合验证阶段所选出的配置。
    #
    # 留出窗口已经固定。它取自案例自身 ``setup.yaml`` 声明的 ``evaluation.holdout_start`` 和 ``evaluation.holdout_end``，此处通过 :func:`case_studies.utils.cv_window.canonical_window` 读取，确保推导所得窗口与回测实际裁取的窗口相同。执行时，:func:`case_studies.research.models.locked_holdout_split` 还会再查一次。
    #
    # 训练区间取这个窗口之前所有可用历史，即在全部验证折中取 ``min(train_start)``，不能随便使用某一折的开始时间。:func:`utils.cv_splits.earliest_train_start` 从各折的窗口读取这一值，因此这里直接调用它。ml4t-diagnostic 0.1.4 更改过分折排列顺序；复用这个函数仍能得到正确的最早起点，直接按列表下标取折则会在没有提示的情况下取到另一折。
    #
    # ``train_start_floor`` 给训练起点设置下界，因为“全部可用历史”取决于**特征数据实际覆盖的范围**。如果配置使用按折生成的模型特征，该折的生成窗口之前并没有这些特征。阶段 04 针对每一折按滚动窗口产生特征。例如在sp500_equity_option_analytics中，此处请求 2017-01-05 至 2020-12-16 的数据，产物的留出折却始于 2019-01-02，977 个训练日期中只有 495 个有特征。若用全是空值的特征列拟合其余 482 天，就改变了当初参加排名的配置：当时每一验证折都有完整的三年特征，因此这样做会在留出集上评估一个无人选中的估计器。将起点收紧至生产方实际覆盖的窗口，正是贯彻“使用全部可用数据”的规则。没有分折专属特征的模型族不提供下界，不受影响。
    #
    # 训练在留出集开始之前提前一个标签缓冲期结束，沿用构建验证折时的缓冲期。这样，最后一个训练标签的结果窗口才不会延伸到留出集，否则就会使用本应评估模型的期间来训练它。缓冲期必须显式声明：案例没有声明时，程序无从确定间隔；默认取零会引入泄漏。
    """Derive the one holdout CV interval that retrains the selected validation configuration.

    The holdout window is not a choice. It is ``evaluation.holdout_start`` and
    ``evaluation.holdout_end`` from the case study's own ``setup.yaml``, read here through
    :func:`case_studies.utils.cv_window.canonical_window` so this derivation and the window a
    backtest is sliced to cannot disagree.
    :func:`case_studies.research.models.locked_holdout_split` checks it again at execution.

    The training interval is the whole history available before that window, which is
    ``min(train_start)`` across the validation folds and never one fold's own start.
    :func:`utils.cv_splits.earliest_train_start` reads it from the windows, and this calls
    it rather than repeating it - a read that stays correct across the fold-order change in
    ml4t-diagnostic 0.1.4, where indexing the list would have silently changed which fold it
    landed on.

    ``train_start_floor`` bounds that below, and exists because "the whole history available"
    is a claim about the FEATURES, not about the calendar. A configuration fitted on fold-scoped
    model-based features has no history before the fold that produced them: stage 04 emits each
    fold over a rolling window, so on sp500_equity_option_analytics the deriver asks for
    2017-01-05..2020-12-16 and the artifact's holdout fold begins 2019-01-02, leaving 495 of 977
    training dates covered. Fitting the other 482 on null columns is not the configuration that
    was ranked - every validation fold saw a fully populated three-year window - so the holdout
    would evaluate an estimator nobody selected. Clamping to the producer's geometry applies the
    same rule correctly rather than contradicting it: take everything available, where available
    is what the features actually span. Families with no fold-scoped features supply no floor and
    are unaffected.

    Training ends one label buffer before the holdout opens, using the same buffer the
    validation folds were built with. That gap is what stops the last training label's outcome
    window from reaching into the holdout, which would train the holdout model on the period it
    is meant to be judged against. The buffer is required rather than defaulted: a case study
    that declares none has no basis for a gap, and a zero gap here is a leak rather than a
    conservative choice.
    """
    from case_studies.utils.artifact_digest import value_digest
    from case_studies.utils.causal import embargo_from_buffer, observation_step
    from case_studies.utils.cv_window import canonical_window
    from utils.artifact_specs import (
        load_setup_config,
        resolve_label_horizon,
    )
    from utils.cv_splits import earliest_train_start, normalize_label_buffer

    resolved_label = str(label if label is not None else validation_spec.get("label") or "")
    if not resolved_label:
        raise ValueError("holdout CV derivation requires the label the selection was made on")

    window = canonical_window(case_study, resolved_label, split="holdout")
    if window is None:
        raise ValueError(
            f"{case_study} declares no holdout window for {resolved_label!r}; "
            "evaluation.holdout_start and evaluation.holdout_end must both be set in "
            "config/setup.yaml before the holdout can be derived"
        )
    holdout_start, holdout_end = window

    folds = _validation_folds(validation_spec)
    validation_cv = dict(validation_spec["computation"]["cv"])
    observations = sorted({pd.Timestamp(str(value)) for value in timeline})
    if len(observations) < 2:
        raise ValueError("holdout CV derivation needs at least two observations to measure cadence")
    # 后续所有边界都要与这些观测比较，因此时间基准由观测本身决定。这里一次确定，避免每次比较时各自处理。如果传进来的分折和窗口使用不同的时间基准，就必须在同一处对齐，否则四处调用位置都得分别记得处理。
    panel_zone = observations[0].tz
    train_start = _on_panel_clock(earliest_train_start(folds), panel_zone)
    floor_applied = None
    if train_start_floor is not None:
        floor = _on_panel_clock(pd.Timestamp(train_start_floor), panel_zone)
        if floor > train_start:
            # 收紧起点会改变训练区间，必须将改动记下来。这样，阅读规格的人能看见窗口来自特征生产方，也能了解采用这个窗口的原因。
            floor_applied = _boundary_iso(floor)
            train_start = floor

    # 两个解析器都会回退到setup.yaml自身的标签配置块。若没有传入该配置，对于不带独立规格产物的标签，两者都会返回 None；九个案例的主标签都属于这种情况。因此，传入案例配置才使缓冲期可以解析出来。
    setup = load_setup_config(case_study)
    # 使用整个案例的最长缓冲期。按折生成的时序产物只含一个留出折，所有标签的留出模型都在这一折的特征上拟合，所以其边界不能因所选标签而变。选最长缓冲期才能确保每一个标签都没有泄漏。`widest_label_buffer` 给出了这一做法的理由。下面仍会依所选标签核对预测期限；按这种构造方式，该检查应当成立。
    buffer, buffer_label = widest_label_buffer(case_study, setup)
    holdout_open = _on_panel_clock(pd.Timestamp(holdout_start), panel_zone)
    holdout_close = _on_panel_clock(pd.Timestamp(holdout_end), panel_zone)
    # `evaluation.holdout_end` 声明的是一个日期。在日内面板上，它表示当天的完整交易时段。按普通方式解析会得到当天零点，而下游窗口全部使用 `timestamp <= val_end` 筛选，最后一个交易时段便会因落在边界之后而被排除在留出评估区间外。`utils/modeling.py::_inclusive_end_of` 使用纳秒级的哨兵值表达同一规则；这里改用面板中实际存在的一条观测，这也与 `train_end` 的表示方式一致。这样读者看到的折两端都是真实的结算时点。
    #
    # 日频面板天然不受影响：该日的最后一条观测本身就在零点，所以扩展边界的条件不会触发，输出的边界也不变。这点很重要，因为该值属于参与哈希计算的折规格；一旦移动，每次留出集重新拟合登记的训练标识都会改变。
    within_close = [value for value in observations if value.date() <= holdout_close.date()]
    if within_close and within_close[-1] > holdout_close:
        holdout_close = within_close[-1]

    # 缓冲期按**观测数**计算，沿面板自身的观测日期回退，不能直接减去一段日历时间。`utils/cv_splits.py` 已记录过这个错误：将 "21D" 解释为 pd.Timedelta，得到的是约 15 个交易日，而非 21 个。按日历时间相减会使最后一个训练标签的结果在留出期内才确定。这样算出的间隔偏短，既不报错，表面上又看不出问题。`generate_cv_splits` 正因如此将以 D 表示的缓冲期换算为交易日，因果解析器也出于同一原因按观测数计数。这里是第三处构造同一隔离边界的地方，结果必须与前两处一致。
    # 换算依据是面板自身的观测频率。未提供 observed_step 时，embargo_from_buffer 默认采用日频网格，将 "1M" 解释为 21 条观测。这对日频面板是正确的，但在 us_firm_characteristics 的月频面板上，一个月就是一条观测，算出的缓冲期是正确长度的 21 倍。AGENTS.md 记录了方向相反的错误：“在八小时面板上把 24H 算作一个周期”。
    cadence = observation_step(pd.DataFrame({"timestamp": observations}))
    # 每个月的长度不同，不能用单次观测的时间步长去除，embargo_from_buffer遇到这种情况会拒绝换算。它的另一条分支接受periods_per_year，这里依据同一条实际时间线将其数出来。如果退回到各单位的默认频率，就会把月频面板上的“1M”换算为 21 条观测，而实际上只有一条。
    span_years = (observations[-1] - observations[0]).days / 365.25
    periods_per_year = max(1, round(len(observations) / span_years)) if span_years > 0 else 1
    try:
        buffer_steps = embargo_from_buffer(buffer, observed_step=cadence)
    except ValueError:
        buffer_steps = embargo_from_buffer(buffer, periods_per_year=periods_per_year)
    if buffer_steps < 1:
        raise ValueError(f"label buffer {buffer!r} leaves no gap before the holdout window")

    # 声明的预测期限可以为零。例如，us_firm_characteristics将每一行标记为该收益实际发生的月份，所以期限为“0D”。此时在观测时点结果已经实现，缓冲期无需覆盖尚未发生的收益。embargo_from_buffer会用该值作除数，因此不应把零传给它，不能指望先调用再丢弃结果。
    horizon = resolve_label_horizon(case_study, resolved_label, setup)
    if horizon and pd.Timedelta(normalize_label_buffer(horizon)) > pd.Timedelta(0):
        try:
            horizon_steps = embargo_from_buffer(horizon, observed_step=cadence)
        except ValueError:
            horizon_steps = embargo_from_buffer(horizon, periods_per_year=periods_per_year)
        if buffer_steps < horizon_steps:
            raise ValueError(
                f"label buffer {buffer!r} is {buffer_steps} observations, shorter than the "
                f"outcome horizon {horizon!r} at {horizon_steps}, so the last training label "
                "resolves inside the holdout window"
            )

    pre_holdout = [value for value in observations if value < holdout_open]
    if len(pre_holdout) <= buffer_steps:
        raise ValueError(
            f"{case_study} has {len(pre_holdout)} observations before the holdout opens, which "
            f"cannot absorb a {buffer_steps}-observation buffer"
        )
    # 缓冲期表示必须从训练中排除的观测数量。因此，最后一条保留的观测，还要比这个区间的起点再往前一步。`pre_holdout[-buffer_steps]` 指向的是第一条被排除的观测。
    train_end = pre_holdout[-(buffer_steps + 1)]
    if train_end <= train_start:
        raise ValueError(
            f"{case_study} holdout training interval is empty: history starts "
            f"{train_start.date()} and the buffered boundary is {train_end.date()}"
        )

    fold = {
        "fold": max(int(entry["fold"]) for entry in folds) + 1,
        "train_start": _boundary_iso(train_start),
        "train_end": _boundary_iso(train_end),
        "val_start": _boundary_iso(holdout_open),
        "val_end": _boundary_iso(holdout_close),
    }
    identity = value_digest(pl.DataFrame([fold]))
    if identity == validation_cv.get("identity"):
        raise ValueError("derived holdout CV is identical to the selected validation CV")
    return {
        "folds": [fold],
        "identity": identity,
        "split": "holdout",
        "request": {
            "source": "case_study_holdout",
            "label_buffer": str(buffer),
            "label_buffer_label": buffer_label,
            "label_buffer_steps": buffer_steps,
            "observation_cadence": str(cadence),
            "periods_per_year": periods_per_year,
            "holdout_window": [str(holdout_start), str(holdout_end)],
            # 只有实际移动了边界才写入此项。无需收紧起点的规格仍得到与引入该字段前相同的哈希，已登记的标识不会随之改变。
            **({"train_start_floor": floor_applied} if floor_applied else {}),
        },
    }


def build_holdout_training_spec(
    study: Any,
    validation_spec: Mapping[str, Any],
    *,
    timeline: Sequence[Any],
    case_study: str | None = None,
) -> dict[str, Any]:
    # 中文说明
    # 将一份验证训练规格改为以推导出的留出折为键。
    #
    # 三个步骤必须一起完成，并保持这一顺序：先从案例声明的窗口推导留出区间，再依据模型族的特征实际覆盖范围约束训练起点，最后针对新折重新计算解析器曾按验证折推导的字段。每一步都有自己的拒绝条件。只做其中两步，可能生成一份看似齐全却拟合了错误估计器的规格：例如，符合条件样本的清单仍描述验证折，或一半训练窗口没有特征。为此将三步封装为一次调用，避免由调用方自行拼装。
    #
    # 这里的留出拟合只负责执行计算。研究者可以自行决定一项案例运行几次；留出笔记本可以像其他阶段那样重跑。若发现结果有误，可以删除并重新生成，无须把这次计算视为已经耗尽、不可重来的机会。
    #
    # 返回新规格；原 ``validation_spec`` 不会被修改。
    """Re-key one validation training specification onto the derived holdout fold.

    Three steps have to happen together and in this order, and each of them already refuses
    on its own terms: derive the holdout interval from the case study's declared window,
    bound its training start at whatever the family's features actually reach, and recompute
    the fields the resolver derived per validation fold. Doing two of the three produces a
    specification that looks complete and fits the wrong estimator - a manifest describing
    the validation folds, or a training window half of which has no features - so they are
    one call rather than three a caller assembles.

    A holdout fit is a computation and nothing more. How many times a case study runs one is
    the reader's business, not this module's: the holdout notebooks re-run like any other
    stage, and a result that turns out to be wrong is deleted and produced again rather than
    treated as spent.

    Returns a new specification; ``validation_spec`` is not modified.
    """
    holdout_spec = deepcopy(dict(validation_spec))
    holdout_spec["computation"]["cv"] = build_holdout_cv(
        validation_spec,
        case_study=str(case_study if case_study is not None else study.case_study),
        timeline=timeline,
        train_start_floor=_holdout_training_floor(study, validation_spec),
    )
    _rekey_holdout_spec(study, holdout_spec, dict(validation_spec))
    return holdout_spec


# 这些字段由解析器在运行时根据数据**逐折**推导。它们原本描述**验证**折集，而 `validate_locked_model_run` 要求将它们改为以**留出**折为键：`validate_locked_expected_keys` 在缺少 `expected_prediction_keys` 时抛出“no eligibility manifest”（缺少符合条件样本清单），清单描述其他数据框时则抛出“eligibility mismatch”（清单与样本不符）。原样沿用和直接丢弃均不正确：前者表面有值、内容却错，后者显式缺字段，最终生成的训练规格都无法执行。
#
# 下方的 `_rekey_holdout_spec` 重新计算这些字段。各模型族都依自己的规则和自身训练行推导，故按模型族分派。`CVSpec` 虽然保存 `holdout_start`/`holdout_end`，但 `resolve()` 会将它们作为隔离**验证集**的边界传给 `generate_cv_splits`。这条路径筛选出的是验证折，不能生成留出折，因此要在此处另行推导。
#
# 这项声明是公开的，因为 `utils/strategy_analysis._refit_comparable` 会读取它。该函数判断某次留出运行是否为验证运行的重新拟合，必须精确跳过这里列出的字段，多一个或少一个都不对。此前这项规则有两份声明，手写的豁免清单只覆盖这三个字段中的两个。结果，这里要求 `macro_context.resolved_fold_digest` 必须改变，另一处却要求它不得改变。尽管特征产物、特征名称和标签产物均与验证运行完全相同，cme_futures的留出运行 `723a305604bb` 仍被自身的来源链检查拒绝，原因正是这一处冲突。
# .
#
# 每项都是（所在映射，字段名）。“computation” 表示计算映射本身；其他值指明计算映射内部的某个子映射。
FOLD_DERIVED_FIELDS = (
    ("computation", "expected_prediction_keys"),
    ("model", "effective_params_by_fold"),
    ("macro_context", "resolved_fold_digest"),
)


def _holdout_training_floor(study: Any, validation_spec: Mapping[str, Any]) -> Any | None:
    # 中文说明
    # 向模型族询问其特征能够追溯到的最早时间；如果没有下界，则返回 None。
    #
    # 与 ``_rekey_holdout_spec`` 一样，通过 ``_family_module`` 分派。对于大多数模型族，没有下界是正常的：如果配置所用的特征定义在整个面板上，就没有必要额外设限。返回 None 会让时间边界完全沿用原有推导。只有使用折内专属特征的模型族才能提供下界，因为只有它知道这些特征保存在哪份产物中。
    """Ask the family how far back its features actually reach, or None if nothing bounds it.

    Dispatches through ``_family_module`` exactly as ``_rekey_holdout_spec`` does. Absence is the
    answer for most families and is not an error: a configuration whose features are defined over
    the whole panel has no floor, and returning None leaves the derivation exactly as it was.
    Only a family whose features are fold-scoped can answer, because only it knows which artifact
    holds them.
    """
    from .models import _family_module

    hook = getattr(_family_module(validation_spec.get("family")), "holdout_training_floor", None)
    return None if hook is None else hook(study, validation_spec=validation_spec)


def _rekey_holdout_spec(study: Any, spec: dict[str, Any], validation_spec: dict[str, Any]) -> None:
    # 中文说明
    # 为留出折重新计算由分折推导的字段；不能完成时，明确指出拒绝操作的是哪个模型族。
    #
    # 各字段均由各模型族依据自身规则和训练行推导，所以这里沿用 ``reconstruct_locked_request`` 与 ``validate_locked_run`` 的做法，通过 ``_family_module`` 分派。尚未实现该钩子的模型族仍会拒绝该操作，但只代表自己，不再替所有模型族一起拒绝。
    """Recompute the fold-derived fields for the holdout fold, or refuse with the family named.

    The fields are family-specific - each family derives them with its own rule, from its own
    training rows - so this dispatches through ``_family_module`` exactly as
    ``reconstruct_locked_request`` and ``validate_locked_run`` already do. A family that has not
    implemented the hook still refuses, but it now refuses for itself rather than on behalf of
    every family at once.
    """
    from .models import _family_module

    family = spec.get("family")
    module = _family_module(family)
    hook = getattr(module, "rekey_holdout_spec", None)
    if hook is None:
        raise NotImplementedError(
            f"the {family!r} family cannot yet re-key a validation training spec to the holdout "
            "fold, so no holdout fit can be built for it. Implementing it means recomputing this "
            "family's fold-derived fields against the derived holdout fold - the eligibility "
            "manifest from the dataset, and any parameter the family resolves from a fold's own "
            "training rows - by the same rule that produced the recorded validation values. See "
            "`rekey_holdout_spec` in case_studies/utils/linear.py."
        )
    hook(study, spec, validation_spec=validation_spec)
    _require_holdout_keyed_fields(spec)


def _require_holdout_keyed_fields(spec: dict[str, Any]) -> None:
    # 中文说明
    # 核对重新生成标识后的各个字段确实描述留出折。
    #
    # 若钩子返回时没有重算，或对着错误的数据划分重算，字段照样可能看似齐全，训练标识也照样能按这些错误值登记。因此这里直接检查结构：必须恰好只有一折，且与推导出的留出集交叉验证所指名的那一折一致。
    """Check the re-keyed fields describe the holdout fold, not the validation folds.

    A hook that returned without recomputing, or that recomputed against the wrong split, leaves
    fields that look present and are wrong, and a training identity registers over them either
    way. So the shape is checked here rather than trusted: exactly one fold, and it is the fold
    the derived holdout CV names.
    """
    computation = spec["computation"]
    cv = computation.get("cv")
    if not isinstance(cv, dict):
        raise ValueError("holdout spec has no resolved CV")
    # `locked_holdout_split` 接受两种结构：显式列出一个折，或使用扁平格式，直接在交叉验证记录本身保存这一折的边界。
    folds = cv.get("folds")
    if folds is None:
        fold_id = str(int(cv.get("fold", 0)))
    elif isinstance(folds, list) and len(folds) == 1:
        fold_id = str(int(folds[0]["fold"]))
    else:
        raise ValueError("holdout spec must carry exactly one resolved fold")

    manifest = computation.get("expected_prediction_keys")
    if not isinstance(manifest, dict) or manifest.get("n_folds") != 1:
        raise ValueError(f"holdout eligibility manifest was not re-keyed to one fold: {manifest!r}")

    model = computation.get("model")
    if isinstance(model, dict) and "effective_params_by_fold" in model:
        keys = set(model["effective_params_by_fold"])
        if keys != {fold_id}:
            raise ValueError(
                f"holdout parameters are keyed to {sorted(keys)}, not the holdout fold "
                f"{fold_id!r}; they still describe the validation folds"
            )

    task = computation.get("task")
    if isinstance(task, dict):
        imbalance = task.get("imbalance")
        if isinstance(imbalance, dict) and "effective_class_weights_by_fold" in imbalance:
            keys = set(imbalance["effective_class_weights_by_fold"])
            if keys != {fold_id}:
                raise ValueError(
                    f"holdout class weights are keyed to {sorted(keys)}, not the holdout fold "
                    f"{fold_id!r}"
                )
