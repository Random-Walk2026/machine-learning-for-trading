# 中文说明
# 第 16-20 章参数化回测的统一扫描配置。
#
# 第 16-19 章的扫描网格（入场方案、资产配置器、成本网格和风险控制）
# 由各案例研究分别在自己的 ``config/setup.yaml`` 文件的 ``backtest.sweep`` 下声明。
# ``load_sweep(case_study)`` 和 ``*_for`` / ``get_*``
# 辅助函数读取该配置块，生成符合调度器所需结构的配置字典。
# 该配置块是必需的，没有隐式回退机制，缺失时会抛出
# ``KeyError``。
#
# 用法：
#     from case_studies.utils.sweep_config import (
#         get_entry_schemes_for, get_top_k_values_for,
#         get_allocators, get_cost_grid_bps,
#         get_position_risk_controls, get_portfolio_risk_controls,
#     )
#
#     schemes = get_entry_schemes_for(
#         "us_firm_characteristics", label="fwd_ret_1m",
#         n_assets=2500, long_short=True,
#     )
"""Central sweep configuration for Ch16-20 parametric backtesting.

The Ch16-19 sweep grid (entry schemes, allocators, cost grid, risk controls)
is declared per-case-study under ``backtest.sweep`` in each case study's
``config/setup.yaml``. ``load_sweep(case_study)`` and the ``*_for`` / ``get_*``
helpers read that block and synthesize dispatcher-shaped config dicts. No
implicit fallback — the block is required, and ``KeyError`` is raised when
missing.

Usage:
    from case_studies.utils.sweep_config import (
        get_entry_schemes_for, get_top_k_values_for,
        get_allocators, get_cost_grid_bps,
        get_position_risk_controls, get_portfolio_risk_controls,
    )

    schemes = get_entry_schemes_for(
        "us_firm_characteristics", label="fwd_ret_1m",
        n_assets=2500, long_short=True,
    )
"""

from __future__ import annotations

import polars as pl
import yaml

from case_studies.utils.warning_policy import warn_the_reader

# ---------------------------------------------------------------------------
# 用 MAE/MFE 校准的风险控制（第 19 章）
# ---------------------------------------------------------------------------


def calibrate_trailing_stops(
    prices: pl.DataFrame,
    horizons: list[int] | None = None,
    percentiles: tuple[float, ...] = (10, 25),
    asset_col: str = "symbol",
    time_col: str = "timestamp",
    price_col: str = "close",
) -> list[dict]:
    # 中文说明
    # 根据 MAE 百分位数计算各案例研究的跟踪止损阈值。
    #
    # 使用 ml4t-diagnostic 的 excursion 模块分析不同持仓期限内
    # 价格的典型回撤幅度，然后将 MAE 百分位数
    # 转换为跟踪止损阈值。
    #
    # 参数：
    #     prices: 长格式 DataFrame，至少包含 [timestamp, symbol, close] 这几列。
    #     horizons: 待分析的持仓期限，以 K 线根数计。日线数据默认使用 [10, 20, 40]。
    #     percentiles: 用于确定止损阈值的 MAE 百分位数。默认值 (10, 25) 分别对应
    #         较紧和适中的止损阈值。
    #     asset_col: 资产标识符列名。
    #     time_col: 时间戳列名。
    #     price_col: 收盘价列名。
    #
    # 返回值：
    #     风险控制字典列表，字典结构与 setup.yaml 中声明的
    #     ``backtest.sweep.risk_controls.position`` 条目相同。
    #     名称如 ``trailing_mae_p10_h20``（持仓期限为 20 根 K 线时
    #     MAE 的第 10 百分位数）。
    """Compute case-study-specific trailing stop thresholds from MAE percentiles.

    Uses the ml4t-diagnostic excursion module to analyze how far prices
    typically draw down over various holding horizons, then converts
    MAE percentiles into trailing stop thresholds.

    Args:
        prices: Long-format DataFrame with [timestamp, symbol, close] (at minimum).
        horizons: Bar horizons to analyze. Default uses [10, 20, 40] for daily data.
        percentiles: MAE percentiles to convert to stops. Default (10, 25) gives
            tight and moderate thresholds.
        asset_col: Name of the asset identifier column.
        time_col: Name of the timestamp column.
        price_col: Name of the close price column.

    Returns:
        List of risk control dicts in the same shape as the declared
        ``backtest.sweep.risk_controls.position`` entries in setup.yaml,
        with names like ``trailing_mae_p10_h20`` (10th percentile MAE at
        20-bar horizon).
    """
    import numpy as np
    from ml4t.diagnostic.evaluation.excursion import analyze_excursions

    if horizons is None:
        horizons = [10, 20, 40]

    # 汇总所有资产的数据，刻画整个资产池的价格偏移特征
    # 键：(horizon, percentile) → 各资产的 MAE 值列表
    symbols = prices[asset_col].unique().to_list()
    mae_by_hp: dict[tuple[int, float], list[float]] = {
        (h, p): [] for h in horizons for p in percentiles
    }

    for sym in symbols:
        sym_prices = (
            prices.filter(pl.col(asset_col) == sym)
            .sort(time_col)
            .get_column(price_col)
            .drop_nulls()
        )
        if len(sym_prices) < max(horizons) + 10:
            continue

        result = analyze_excursions(
            sym_prices,
            horizons=horizons,
            percentiles=list(percentiles),
        )

        for h in horizons:
            if h not in result.statistics:
                continue
            stats = result.statistics[h]
            for p in percentiles:
                val = stats.mae_percentiles.get(p)
                if val is not None and not np.isnan(val):
                    mae_by_hp[(h, p)].append(abs(val))

    # 根据汇总的 MAE 百分位数生成校准后的跟踪止损配置
    controls: list[dict] = []
    seen_thresholds: set[float] = set()

    for h in horizons:
        for p in percentiles:
            vals = mae_by_hp[(h, p)]
            if not vals:
                continue
            # 取所有资产的中位数，得到适用于整个资产池的稳健阈值
            threshold = float(np.median(vals))
            threshold = round(threshold, 3)
            if threshold <= 0 or threshold in seen_thresholds:
                continue
            seen_thresholds.add(threshold)
            pct_str = f"{threshold * 100:.1f}".replace(".", "p")
            controls.append(
                {
                    "name": f"trailing_mae_p{int(p)}_h{h}_{pct_str}pct",
                    "type": "trailing_stop",
                    "threshold": threshold,
                    "calibration": {"horizon": h, "percentile": p, "source": "mae"},
                }
            )

    # 按阈值排序，使扫描顺序一目了然
    controls.sort(key=lambda c: c["threshold"])
    return controls


# ---------------------------------------------------------------------------
# 按案例配置文件加载参数扫描（setup.yaml-driven，第 16–19 章）
# ---------------------------------------------------------------------------


def load_sweep(case_study: str) -> dict:
    # 中文说明
    # 返回案例研究的 setup.yaml 中的 ``backtest.sweep`` 配置块。
    #
    # 各案例研究通过该配置块声明第 16-19 章的扫描网格（信号选择、资产配置器、
    # 成本网格和风险控制）。缺少该配置块时抛出 ``KeyError``，
    # 不会回退到模块级常量。配置结构见
    # ``case_studies/us_firm_characteristics/config/setup.yaml``。
    """Return the ``backtest.sweep`` block from a case study's setup.yaml.

    The block declares the Ch16-19 sweep grid (signal selection, allocators,
    cost grid, risk controls) per-case-study. Raises ``KeyError`` if missing —
    there is no fallback to module-level constants. See
    ``case_studies/us_firm_characteristics/config/setup.yaml`` for the schema.
    """
    setup_path = _setup_path(case_study)
    setup = yaml.safe_load(setup_path.read_text())
    sweep = (setup.get("backtest") or {}).get("sweep")
    if sweep is None:
        raise KeyError(
            f"backtest.sweep missing from case_studies/{case_study}/config/"
            "setup.yaml — the Ch16-19 sweep grid must be declared explicitly. "
            "See case_studies/us_firm_characteristics/config/setup.yaml for "
            "the schema."
        )
    return sweep


def _setup_path(case_study: str):
    # 通过 get_case_study_dir 解析路径，确保从与模型阶段相同的位置读取 setup.yaml：
    # 生产环境下从源码树读取，若已设置 ML4T_OUTPUT_DIR，则从该目录读取
    # （适用于测试和 create_experiment 工作流，读者在该工作流中编辑
    # 独立实验副本里的 backtest.sweep/costs/execution）。
    from utils.paths import get_case_study_dir

    # create=False：读取配置时绝不能创建案例研究目录。
    # 如果读取配置时顺带在 ML4T_OUTPUT_DIR 下执行 mkdir，
    # create_experiment 就会误以为实验已经存在。
    return get_case_study_dir(case_study, create=False) / "config" / "setup.yaml"


def _load_setup(case_study: str) -> dict:
    return yaml.safe_load(_setup_path(case_study).read_text())


def get_declared_long_short(case_study: str) -> bool:
    # 中文说明
    # 判断案例研究声明的选择模式是否为横截面多空模式。
    #
    # 委托 ``get_backtest_config`` 从
    # ``mapping.position_state_space`` 读取选择模式。选择模式并非由
    # ``account.allow_short_selling`` 决定：该账户标志表示执行权限，
    # 两者可以不同。``sp500_options`` 因卖出跨式组合而启用该权限，
    # 但其状态空间为 ``short_straddle_hedged``，只做单边空头，
    # 不构建横截面空头子组合，因此其回测传入
    # ``long_short: False``。若根据账户标志确定持仓集中度网格的范围，
    # 就会将一个在运行时并不减半的上限减半。
    """Whether a case study's declared selection mode is cross-sectional long-short.

    Delegates to ``get_backtest_config``, which reads it off
    ``mapping.position_state_space``. That is the selection mode, not
    ``account.allow_short_selling``: the account flag is an execution permission, and
    the two come apart. ``sp500_options`` sets the permission because it sells
    straddles, but its state space is ``short_straddle_hedged`` - a one-sided short
    that builds no cross-sectional short sleeve, and its backtest passes
    ``long_short: False`` accordingly. Sizing its concentration grid off the account
    flag would halve a ceiling that nothing halves at run time.
    """
    from case_studies.utils.backtest_loaders import get_backtest_config

    return bool(get_backtest_config(case_study).long_short)


def get_execution_defaults(case_study: str) -> dict:
    # 中文说明
    # 返回 setup.yaml 中的 ``execution:`` 配置块。
    #
    # 该配置块是引擎级默认值 ``initial_cash``、
    # ``share_type``、``allocator_lookback`` 的唯一来源。缺失时抛出 ``KeyError``。
    # 第 16-19 章的笔记本不得自行声明局部 INITIAL_CASH 常量。
    """Return the ``execution:`` block from setup.yaml.

    Single source of truth for engine-level defaults — ``initial_cash``,
    ``share_type``, ``allocator_lookback``. Raises ``KeyError`` if missing;
    the Ch16-19 notebooks must not declare local INITIAL_CASH constants.
    """
    setup = _load_setup(case_study)
    block = setup.get("execution")
    if block is None:
        raise KeyError(
            f"execution: block missing from case_studies/{case_study}/config/"
            "setup.yaml — must declare initial_cash, share_type, allocator_lookback."
        )
    return block


def get_allocator_lookback(case_study: str) -> int:
    # 中文说明
    # 返回案例研究为基于统计矩的资产配置器设定的回看窗口（以标的资产的 K 线根数计）。
    #
    # 该值读取自 ``setup.yaml::execution.allocator_lookback``，统一应用于
    # inverse_vol、risk_parity、hrp 和 mvo_ledoit_wolf，以便在相同窗口下
    # 比较各配置方法。K 线根数按配置器实际使用的价格 DataFrame 计算
    # （即使按月调仓，价格通常仍为日频）。
    """Return the CS-level lookback (bars-of-underlying) for moment-based allocators.

    Read from ``setup.yaml::execution.allocator_lookback``. Applied uniformly
    to inverse_vol, risk_parity, hrp, mvo_ledoit_wolf so allocators compete
    on method, not on window choice. Bars count on the price DataFrame the
    allocator consumes (typically daily even when rebalance is monthly).
    """
    exec_block = get_execution_defaults(case_study)
    lb = exec_block.get("allocator_lookback")
    if lb is None:
        raise KeyError(
            f"execution.allocator_lookback missing from case_studies/{case_study}/"
            "config/setup.yaml — required for moment-based allocators."
        )
    return int(lb)


_STAGE_DEFAULTS = {
    "signal": 0,  # 0 = 全部预测（等权重基准）
    "allocation": 10,  # 按基准夏普比率排名前 10 的模型配置
    "cost_sensitivity": 1,  # 每个标签下 {signal+allocation} 中排名第 1 的组合
    "risk_overlay": 1,  # 每个标签下 {signal+allocation} 中排名第 1 的组合
}

_DEFAULT_CHECKPOINTS_PER_CONFIG = 1


def get_top_n_predictions(case_study: str, stage: str) -> int:
    # 中文说明
    # 返回应从上游阶段选取排名前多少的预测结果，供 ``stage`` 使用。
    #
    # 读取 ``backtest.sweep.top_n_predictions[stage]``，缺失时使用安全的默认值。
    # ``stage`` 的取值为 ``signal | allocation | cost_sensitivity | risk_overlay`` 之一。
    # 遇到未知阶段名时抛出 ``ValueError`` 而非 ``KeyError``，以便通过堆栈跟踪
    # 明确区分查询时拼错名称和 YAML 缺少键这两种情况。
    #
    # 对于 ``allocation``，计数单位是*模型配置*，即一个 ``(family,
    # config_name)`` 对，而非单个预测结果。每个入选配置提供的检查点数
    # 见 ``get_checkpoints_per_config``。
    """Return the top-N predictions to feed into ``stage`` from the upstream stage.

    Reads ``backtest.sweep.top_n_predictions[stage]`` with safe fallbacks.
    ``stage`` is one of ``signal | allocation | cost_sensitivity | risk_overlay``.
    Unknown stage names raise ``ValueError`` rather than ``KeyError`` so the stack
    trace clearly distinguishes a typo'd lookup from a missing key in the YAML.

    For ``allocation`` the unit counted is a *model config* — one ``(family,
    config_name)`` pair — not a prediction. See ``get_checkpoints_per_config``
    for how many checkpoints each advancing config contributes.
    """
    if stage not in _STAGE_DEFAULTS:
        raise ValueError(f"unknown stage {stage!r}; expected one of {sorted(_STAGE_DEFAULTS)}")
    block = load_sweep(case_study).get("top_n_predictions") or {}
    return int(block.get(stage, _STAGE_DEFAULTS[stage]))


def top_n_cap(top_n: int) -> int | None:
    # 中文说明
    # 返回 ``top_n`` 指定的数量上限；若要求选取全部候选项，则返回 ``None``。
    #
    # 在 ``top_n_predictions`` 中，``0`` 表示“全部”。``_STAGE_DEFAULTS["signal"]``
    # 的值为 0，随附的每份 ``setup.yaml`` 都在“所有信号预测”的注释下
    # 声明 ``signal: 0``。四个信号阶段笔记本都按此解释，只有满足
    # ``if TOP_N_PREDICTIONS > 0`` 时才截取结果。
    #
    # 配置阶段原先没有沿用这一解释，因此到了下一阶段，同一个数的含义恰好相反：
    # ``0`` 被传给 SQL 的 ``LIMIT 0`` 和 ``.head(0)``，结果一项也没选中。
    # 统一从这里取得上限，可使同一个数在各阶段含义一致。宽度为负是调用方错误，
    # 不能作为“全部”的另一种写法，因为 SQLite 的 ``LIMIT -1`` 表示不限数量，
    # 否则运算产生的负宽度就可能被当作不限数量而放行。
    """Return the cap ``top_n`` asks for, or ``None`` when it asks for every candidate.

    ``0`` is how ``top_n_predictions`` spells "all of them". ``_STAGE_DEFAULTS["signal"]``
    is 0, every shipped ``setup.yaml`` declares ``signal: 0`` under the comment "all signal
    predictions", and the four signal-stage notebooks read it that way, each guarding its
    truncation with ``if TOP_N_PREDICTIONS > 0``.

    The allocation stage had no such reading, so the same number meant the opposite one stage
    later: ``0`` reached a SQL ``LIMIT 0`` and a ``.head(0)`` and selected nothing. Taking the
    cap from here keeps one number meaning one thing at every stage. A negative width is a
    caller error rather than a second spelling of "all", because SQLite's ``LIMIT -1`` means
    no limit and a width arithmetic produced would otherwise pass through as one.
    """
    width = int(top_n)
    if width < 0:
        raise ValueError(f"top_n must be 0 (every candidate) or positive, got {top_n!r}")
    return width or None


def get_checkpoints_per_config(case_study: str) -> int:
    # 中文说明
    # 返回每个入选模型配置提供的检查点数。
    #
    # 读取 ``backtest.sweep.checkpoints_per_config``。默认值为 1，表示每个配置
    # 仅以其最佳检查点进入资产配置扫描，因此即使某个模型扫描了大量检查点，
    # 也不会挤占其他模型族的名额。
    """Return how many checkpoints each advancing model config contributes.

    Reads ``backtest.sweep.checkpoints_per_config``. The default of 1 means a
    config enters the allocation sweep through its single best checkpoint, so
    a long checkpoint sweep of one model cannot crowd out other model families.
    """
    value = load_sweep(case_study).get("checkpoints_per_config")
    if value is None:
        return _DEFAULT_CHECKPOINTS_PER_CONFIG
    return int(value)


def get_expensive_allocators_skip(case_study: str) -> bool:
    # 中文说明
    # 返回第 17 章是否应跳过 MVO/HRP（日内数据可通过此选项跳过计算）。
    """Return whether MVO/HRP should be skipped at Ch17 (intraday escape hatch)."""
    return bool(load_sweep(case_study).get("expensive_allocators_skip", False))


def get_cost_grid_half_spread_usd(case_study: str) -> list[float]:
    # 中文说明
    # 返回按股计费的成本方案扫描所用的半价差网格（美元/股）。
    #
    # 对于声明使用 ``per_share_plus_spread`` 成本模型的案例研究
    # （etfs、nasdaq100_microstructure），第 18 章的成本敏感性分析使用此网格。
    # 缺少该键时返回空列表，表示以基点（bps）计的网格是该案例研究
    # 唯一的成本维度。
    """Return the half-spread (USD per share) grid for per-share cost-regime sweep.

    Used by Ch18 cost sensitivity for CSes whose declared cost model is
    ``per_share_plus_spread`` (etfs, nasdaq100_microstructure). Returns an
    empty list when the key is absent — the bps grid is the only cost
    dimension for that CS.
    """
    block = load_sweep(case_study).get("cost_grid_half_spread_usd")
    if block is None:
        return []
    return [float(v) for v in block]


def get_per_share_commission(case_study: str, default: float = 0.0035) -> float:
    # 中文说明
    # 返回 ``costs.per_share`` 指定的每股佣金（美元/股）。
    #
    # 此函数是第 18 章配套的按股计费方案获取每股佣金的唯一来源。
    # 对于主要成本模型以基点计费的案例研究（如 sp500_equity_option_analytics），
    # 可能没有 ``costs.per_share`` 键，此时返回 ``default``（IBKR Pro Tiered
    # 最高档费率，每股 $0.0035）。此函数取代了成本分析笔记本中各处自行使用
    # ``open(setup.yaml)["costs"]["per_share"]`` 读取配置的做法。
    """Return the per-share commission (USD/share) from ``costs.per_share``.

    Single source of truth for the per-share companion cost regime in Ch18.
    For CSes whose headline cost model is bps (e.g. sp500_equity_option_analytics)
    the ``costs.per_share`` key may be absent; ``default`` (IBKR Pro Tiered top
    tier, $0.0035/share) is returned in that case. Replaces ad-hoc
    ``open(setup.yaml)["costs"]["per_share"]`` reads in cost notebooks.
    """
    costs = _load_setup(case_study).get("costs") or {}
    return float(costs.get("per_share", default))


def get_cadence_sweep(case_study: str) -> list[str]:
    # 中文说明
    # 返回第 18 章“调仓频率 × 成本”热力图所用的备选调仓频率列表。
    #
    # 从 setup.yaml 的 ``backtest.sweep.cadence_sweep`` 读取。研究调仓频率
    # 敏感性的案例（nasdaq100_microstructure）使用该列表。
    # 缺少该键时返回空列表，表示该案例研究不扫描调仓频率。
    # 列表中的标记采用引擎定义的频率名称（例如
    # ``15_minute``、``1_hour``）。
    """Return the alternative-cadence list for the Ch18 cadence × cost heatmap.

    Read from ``backtest.sweep.cadence_sweep`` in setup.yaml. Used by CSes
    that explore rebalance-cadence sensitivity (nasdaq100_microstructure).
    Returns an empty list when the key is absent — the CS does not run a
    cadence sweep. Tokens are the engine's cadence vocabulary (e.g.
    ``15_minute``, ``1_hour``).
    """
    block = load_sweep(case_study).get("cadence_sweep")
    if block is None:
        return []
    return [str(c) for c in block]


# --- 按日历单位解析资产配置器的回看窗口 ---------------------------

# setup.yaml 的资产配置器条目中可识别的日历单位标记。
# 从标记的数字前缀读取倍数（例如 ``3M`` → 3 × 月）。
_CALENDAR_UNITS_PER_YEAR = {
    "Y": 1,
    "M": 12,
    "W": 52,
    "D": None,  # 对该单位使用 periods_per_year 单独处理（适用于日内频率）
}


def _resolve_calendar_lookback(value, periods_per_year: float) -> int:
    # 中文说明
    # 将 ``"3M"``/``"6M"``/``"1Y"`` 这样的标记换算为标的资产的 K 线根数。
    #
    # ``periods_per_year`` 表示**价格数据每年的 K 线根数**
    # （并非夏普比率的年化因子；多数案例研究中二者恰好相同，
    # 因为标的价格为日频时，二者都等于 252）。资产配置器使用
    # 原始 ``prices`` DataFrame，其行频率取决于价格数据的频率，
    # 而非调仓频率。滚动波动率窗口的长度也按该表的
    # 行数计算。
    #
    # 以下案例中，这两种定义给出的数值不同：
    #   - crypto_perps_funding：``evaluation.periods_per_year=365`` 是按日频折算的
    #     年化因子，但标的数据每 8 小时一根 K 线
    #     （每年 1095 根）。将来可通过 ``evaluation.bars_per_year`` 字段
    #     为各案例研究单独覆盖该值。在此之前，标的数据不是日频时，
    #     宜在 setup.yaml 中直接填写 K 线根数。
    #   - nasdaq100_microstructure：情况相同（标的数据为日内频率）。
    #
    # 整数值原样传递（旧式写法 ``vol_window: 63``）。
    """Translate a ``"3M"``/``"6M"``/``"1Y"`` token into bars-of-underlying.

    ``periods_per_year`` is interpreted as the **price-data bars per year**
    (not the Sharpe-annualization factor — for most CSes the two coincide
    because both equal 252 when underlying prices are daily). The allocator
    consumes the raw ``prices`` DataFrame whose row cadence is the price
    cadence, not the rebalance cadence; rolling-vol windows are measured in
    those rows.

    Cases where the two definitions diverge:
      - crypto_perps_funding: ``evaluation.periods_per_year=365`` is the
        daily-equivalent annualization factor, but the underlying data is
        8-hourly (1095 bars/yr). Override per-CS via a future
        ``evaluation.bars_per_year`` field; until then prefer literal bars
        in setup.yaml for non-daily-underlying CSes.
      - nasdaq100_microstructure: same situation (intraday underlying).

    Integer values pass through unchanged (legacy ``vol_window: 63``).
    """
    if isinstance(value, (int, float)):
        return int(value)
    if not isinstance(value, str):
        raise TypeError(
            f"lookback must be int or calendar string, got {type(value).__name__}: {value!r}"
        )
    token = value.strip().upper()
    if not token:
        raise ValueError(f"empty lookback string: {value!r}")
    unit = token[-1]
    if unit not in _CALENDAR_UNITS_PER_YEAR:
        raise ValueError(
            f"unsupported lookback unit {unit!r} in {value!r}; expected one of Y/M/W/D"
        )
    try:
        n = int(token[:-1])
    except ValueError as exc:
        raise ValueError(f"cannot parse lookback prefix in {value!r}") from exc
    units_per_year = _CALENDAR_UNITS_PER_YEAR[unit]
    if units_per_year is None:
        # D → 直接使用 periods_per_year（假设 ppy 按日 K 线计数；
        # 使用日内数据但仍按日盯市估值的案例研究保留 ppy=252）
        bars_per_unit = periods_per_year / 252.0
        return max(1, int(round(n * bars_per_unit)))
    bars_per_unit = periods_per_year / units_per_year
    return max(1, int(round(n * bars_per_unit)))


def _periods_per_year_for(case_study: str) -> float:
    setup = _load_setup(case_study)
    ppy = (setup.get("evaluation") or {}).get("periods_per_year")
    if ppy is None:
        raise KeyError(
            f"evaluation.periods_per_year missing from case_studies/{case_study}/"
            "config/setup.yaml — required for calendar-aware allocator lookbacks."
        )
    return float(ppy)


# 宽度解析器在确定宽度前读取的已登记预测集数量。
# 各预测集的宽度一致时，读取一个就够了；宽度不一致时，只读一个就发现不了差异。
_RANKED_WIDTH_SAMPLE = 8


def ranked_cross_section_width(
    case_study: str, label: str, *, split: str = "validation"
) -> int | None:
    # 中文说明
    # 入场方案扫描将要排序的预测结果中，不重复的标的代码数。
    #
    # 若尚未为 ``(label, split)`` 登记任何预测集、已登记预测集对应的
    # 数据文件缺失，或抽样预测集的宽度不一致，则返回 ``None``。
    # 尚未运行模型阶段的案例研究没有可供排序的横截面，
    # 凭空指定宽度会导致配置本无问题的扫描
    # 遭到拒绝。
    #
    # 从登记表抽样，与专门查询某个调用方实际扫描的候选总体，是两回事。
    # 例如，`cme_futures/13_backtest` 会选择正式版或预览版候选项，
    # 若从无关预测集取宽度，就可能剔除对实际扫描的候选项
    # 可行的持仓集中度。因此，只有当样本一致时，解析器才给出宽度：
    # 最多抽取八个已登记的预测集，它们报告的宽度须全部相同。
    # 否则返回 ``None``，沿用调用方自己的数值。
    # 若调用方已知其候选总体，可直接传入 ``ranked_width``，
    # 完全跳过这一过程。
    #
    # 样本宽度一致是实测中的常态。2026-09-07，在 etfs、
    # us_firm_characteristics、sp500_equity_option_analytics 和 us_equities_panel 中，
    # 对每个标签各测量六个已登记预测集，每个标签都只有一种宽度，
    # 四个案例的宽度分别为 99、3,708、549 和 3,147。
    #
    # 这里统计整个窗口内的不重复标的代码数，与调用方从价格面板中取数的口径一致，
    # 因此 ``get_entry_schemes_for`` 比较的是两项同口径的测量值。
    # 实际限制单次排名规模的是当日横截面，其宽度更小：
    # etfs 为 88，而整个窗口为 99；us_firm_characteristics 为 2,032，
    # 而整个窗口为 3,708。若将规则改为按当日横截面判断，
    # 当前可行的持仓集中度就会改变。是否修改规则需要另行决定；
    # 本函数只确定规则从哪个集合取数。
    """Distinct symbols in the predictions an entry-scheme sweep will rank.

    ``None`` when nothing is registered yet for ``(label, split)``, when the
    artifacts behind the registered sets are missing, or when the sampled sets do
    not agree on a width. A case study whose model stages have not run has no
    ranked cross-section, and inventing one would refuse a sweep that has not
    been set up wrong.

    The registry is sampled rather than asked about the population a particular
    caller is sweeping, and those are different questions: `cme_futures/13_backtest`
    selects official or preview candidates, and a width taken from an unrelated
    set could remove a concentration that is feasible for the ones actually being
    swept. So the resolver only speaks when the sample is unanimous - up to eight
    registered sets, all reporting the same width - and otherwise returns ``None``
    and leaves the caller's own number standing. A caller that knows its
    population passes ``ranked_width`` and skips this entirely.

    Unanimity is the common case, not a hope: measured 2026-09-07 over six
    registered sets per label in etfs, us_firm_characteristics,
    sp500_equity_option_analytics and us_equities_panel, every label had exactly
    one width - 99, 3,708, 549 and 3,147 respectively.

    Distinct symbols over the window, which is the same count the callers take
    off the price panel, so the comparison in ``get_entry_schemes_for`` is between
    two measurements of the same kind. The number that literally bounds a ranking
    is the per-date cross-section, which is smaller - 88 against 99 for etfs,
    2,032 against 3,708 for us_firm_characteristics - and moving the rule onto it
    would change which concentrations are feasible today. That is a separate
    decision about the rule; this function is about which set the rule reads.
    """
    import sqlite3

    from case_studies.utils.registry.store import _case_dir, _registry_db_path, _run_log_dir

    case_dir = _case_dir(case_study)
    db_path = _registry_db_path(case_dir)
    if not db_path.is_file():
        return None
    try:
        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as db:
            rows = db.execute(
                """
                SELECT p.prediction_hash
                FROM prediction_sets p
                JOIN training_runs t ON t.training_hash = p.training_hash
                WHERE t.label = ? AND p.split = ?
                LIMIT ?
                """,
                (label, split, _RANKED_WIDTH_SAMPLE),
            ).fetchall()
    except sqlite3.Error:
        return None

    widths: set[int] = set()
    for (prediction_hash,) in rows:
        artifact = _run_log_dir(case_dir) / "predictions" / prediction_hash / "predictions.parquet"
        if not artifact.is_file():
            continue
        try:
            widths.add(
                int(pl.scan_parquet(artifact).select(pl.col("symbol").n_unique()).collect().item())
            )
        except (pl.exceptions.PolarsError, OSError, ValueError):
            return None
    if not widths:
        return None
    if len(widths) > 1:
        warn_the_reader(
            f"{case_study}/{label}: registered prediction sets disagree on the ranked "
            f"cross-section ({sorted(widths)}), so the entry-scheme feasibility rule falls "
            "back to the caller's price-panel width. Pass ranked_width= with the width of "
            "the population actually being swept.",
            source="ranked_width_from_registry",
            key=(case_study, label, tuple(sorted(widths))),
        )
        return None
    return widths.pop()


def get_entry_schemes_for(
    case_study: str,
    label: str,
    n_assets: int,
    long_short: bool,
    *,
    ranked_width: int | None = None,
) -> list[dict]:
    # 中文说明
    # 根据 setup.yaml 为 ``(case_study, label)`` 生成第 16 章的入场方案。
    #
    #  按标签读取 ``backtest.sweep.{top_k_grid, percentile_grid, quantile_grid}``，
    #  为每个（参数轴 × 取值）组合生成一个方案字典，并根据
    #  ``n_assets`` 筛选可行方案。输出字典符合
    #  ``Ch16 backtest notebooks`` 所需的结构，每个（参数轴，取值）对应一个方案。
    #
    #  分位数组合方案（``quintile_long_short`` / ``decile_long_short``）
    #  均设为 ``long_short=True``，不受 ``long_short`` 参数影响，
    #  因为这两种方案本身就是多空策略。``long_short`` 只控制
    #  top-k 和百分位数方案的持仓方向。
    #
    #  如果案例研究声明了 ``backtest.sweep.signal_nasdaq100`` 配置块
    #  （nasdaq100 v4 的持仓槽位机制扫描），则追加由该配置块生成的方案。
    #  参数的笛卡尔积见 ``get_signal_nasdaq100_schemes_for``。
    #
    #  ``n_assets`` 是价格面板的宽度。按排名选择标的时，起限制作用的是
    #  预测横截面的宽度。两者的统计口径不同：每个调用方都从加载的面板中
    #  测得 ``n_assets``，而排名仅涵盖拟合阶段实际评分的标的。
    #  ``ranked_width`` 就是后一个宽度。调用方未提供时，从登记表解析，
    #  下文的可行性规则取两个宽度中
    #  较小的一个。
    #
    #  目前这两个宽度在 `main` 上一致，因此现在没有问题，
    #  检查也就不会遇到本应触发它的情形。
    # 凡是缩小拟合阶段覆盖范围却不缩小面板的改动，
    #  例如新增预览档、为每个笔记本单独设置
    #  ``max_symbols``，或引入只对部分标的评分的模型族，都会重现同一故障：
    #  十二次回测都报告了夏普比率，却没有一笔交易，
    #  四个笔记本直到根因之后的几个下游阶段才报错。
    """Synthesize Ch16 entry schemes for ``(case_study, label)`` from setup.yaml.

     Reads ``backtest.sweep.{top_k_grid, percentile_grid, quantile_grid}``
     keyed by label, produces one scheme dict per (axis × value), filtered for
     feasibility against ``n_assets``. Output dicts match the shape consumed
     by ``Ch16 backtest notebooks`` (one scheme per (axis, value)).

     Quantile schemes (``quintile_long_short`` / ``decile_long_short``) carry
     ``long_short=True`` regardless of the ``long_short`` argument — they are
     inherently long-short by construction. ``long_short`` controls only the
     sign of top-k / percentile schemes.

     When the case study declares a ``backtest.sweep.signal_nasdaq100`` block
     (the nasdaq100 v4 slot-mechanism sweep), schemes from that block are
     appended — see ``get_signal_nasdaq100_schemes_for`` for the cross-product.

     ``n_assets`` is the width of the price panel. What bounds a ranked selection
     is the prediction cross-section, and the two are not the same number: every
     caller measures ``n_assets`` off the panel it loaded, while the ranking runs
     over whatever the fitting stages scored. ``ranked_width`` is that second
     number, resolved from the registry when the caller does not supply it, and
     the feasibility rule below applies to the narrower of the two.

     They agree on `main` today, which is why nothing is currently wrong and why
     the check could not fire on the condition it exists to catch
    . Any change that narrows the fitting stages
     without narrowing the panel - a new preview tier, a per-notebook
     ``max_symbols``, a family that scores a subset - reproduces the same
     failure: twelve backtests with a Sharpe, zero trades, and
     four notebooks failing several stages downstream of the cause.
    """
    sweep = load_sweep(case_study)
    schemes: list[dict] = []
    if ranked_width is None:
        ranked_width = ranked_cross_section_width(case_study, label)
    tradeable = n_assets if ranked_width is None else min(n_assets, ranked_width)

    top_k_by_label = sweep.get("top_k_grid") or {}
    pct_by_label = sweep.get("percentile_grid") or {}
    qnt_by_label = sweep.get("quantile_grid") or {}

    # 严格校验标签。如果 YAML 声明了三个网格中的任意一个，
    # 但所有网格都没有该标签，则抛出异常。若静默返回空方案列表，
    # 即使 papermill 的 LABEL 参数拼写有误，也只会登记零次回测，
    # 而不发出警告（第 16 章/13 的方案遍历循环没有
    # else 子句）。保留了“完全没有 backtest.sweep 配置块”的旧处理路径：
    # 当三个网格均为空或缺失时，继续执行并返回 []
    # （显式选用旧辅助函数 ``get_entry_schemes(...)`` 的调用方
    # 仍可正常工作）。
    any_grid_declared = (
        "top_k_grid" in sweep or "percentile_grid" in sweep or "quantile_grid" in sweep
    )
    label_known = label in top_k_by_label or label in pct_by_label or label in qnt_by_label
    if any_grid_declared and not label_known:
        raise KeyError(
            f"label {label!r} not declared in any of backtest.sweep.{{top_k_grid, "
            f"percentile_grid, quantile_grid}} for case_studies/{case_study}/"
            f"config/setup.yaml; known labels: top_k={sorted(top_k_by_label)}, "
            f"pct={sorted(pct_by_label)}, qnt={sorted(qnt_by_label)}"
        )

    declared_top_k = [int(k) for k in top_k_by_label.get(label, [])]
    top_k_schemes: list[dict] = []
    for k in declared_top_k:
        # k == tradeable 时会持有整个横截面，得到的是等权基准，而非基于预测的
        # 投资组合。将其排除，以与 get_top_k_values_for 保持一致。
        if k >= tradeable:
            continue
        # 多头和空头选中的标的不能重叠。保留已声明的网格，
        # 只排除当前横截面无法实现的取值。
        if long_short and 2 * k > tradeable:
            continue
        top_k_schemes.append(
            {
                "name": f"ew_top{k}",
                "method": "equal_weight_top_k",
                "top_k": k,
                "long_short": long_short,
            }
        )
    # 在此处抛出异常，不留给调用方的空列表检查，因为只有
    # 当前作用域同时掌握这两个数值。若调用方报告 `n_assets`，
    # 给出的便是检查中未使用的数值，最初的故障正是这样表现的。
    # 若价格面板本身太窄（`tradeable == n_assets`），
    # 则留给调用方的空列表检查，因为它能为这种情况报告正确的数值。
    if declared_top_k and not top_k_schemes and tradeable < n_assets:
        raise ValueError(
            f"no concentration declared for {case_study}/{label} can be realized: "
            f"backtest.sweep.top_k_grid declares {sorted(declared_top_k)}, and the "
            f"predictions this sweep ranks carry {tradeable} symbols against a price "
            f"panel of {n_assets}. Every k is at or above the ranked cross-section, so "
            "each would hold all of it rather than select from it, and every backtest "
            "in the sweep would record num_trades = 0 while still reporting a Sharpe. "
            "Narrow the price panel and the fitting stages together, or declare a "
            "smaller concentration."
        )
    schemes.extend(top_k_schemes)

    for p in pct_by_label.get(label, []):
        p = float(p)
        schemes.append(
            {
                "name": f"cs_pct{int(p)}",
                "method": "cross_sectional_percentile",
                "percentile": p,
                "long_short": long_short,
            }
        )

    for n_q in qnt_by_label.get(label, []):
        n_q = int(n_q)
        if n_q == 5:
            name, method = "quintile_ls", "quintile_long_short"
        elif n_q == 10:
            name, method = "decile_ls", "decile_long_short"
        else:
            raise ValueError(
                f"quantile_grid only supports n_quantiles ∈ {{5, 10}}; "
                f"got {n_q} for label {label!r} in case_studies/{case_study}/"
                f"config/setup.yaml. The backtest dispatcher has no method for "
                f"q{n_q}_long_short."
            )
        if n_assets < 2 * n_q:
            continue
        schemes.append(
            {
                "name": name,
                "method": method,
                "n_quantiles": n_q,
                "long_short": True,
            }
        )

    # nasdaq100 v4 持仓槽位机制：存在相应配置块时追加其方案。
    if "signal_nasdaq100" in sweep:
        schemes.extend(get_signal_nasdaq100_schemes_for(case_study, label, n_assets))

    return schemes


def get_signal_nasdaq100_schemes_for(
    case_study: str,
    label: str,
    n_assets: int,
) -> list[dict]:
    # 中文说明
    # 将 ``backtest.sweep.signal_nasdaq100`` 配置块展开为入场方案。
    #
    # 配置块结构（除特别注明外，所有键均为必填项）::
    #
    #     signal_nasdaq100:
    #       selection_method: [slot_persistent_signal_exit, eq_w_topk]
    #       long_q: [0.90, 0.95, 0.99]      # 仅用于槽位机制：入场分位数
    #       direction: [long_only, long_short]
    #       max_slots: [5, 10, 20]           # 仅用于槽位机制：同时持有的标的数上限
    #       hold_bars: [8, 16, 32]           # 仅用于槽位机制：持仓期限的硬上限
    #       exit_signal_q: [null, 0.30, ...] # 仅用于槽位机制：继续持仓的阈值，null 表示禁用
    #       pred_freshness_max_min: 14       # 仅用于槽位机制：向过去匹配时允许的最大时间差
    #       bars_per_day_grid: [14]          # 仅用于槽位机制：执行频率
    #       top_k_grid: [5, 10, 20]          # 仅用于 eq_w_topk：持有排名前 k 的标的
    #       lookback_days: 21                # 仅用于槽位机制：滚动窗口长度
    #
    # 槽位机制只支持单一方向（槽位组合不能同时持有多头和空头头寸），
    # 因此剔除槽位机制 × long_short 的组合。
    # eq_w_topk 通过标准的 long_short 参数轴支持两种方向。
    #
    # 每个方案的 ``name`` 根据其在笛卡尔积中的坐标生成，
    # 便于区分登记表中的记录。``selection_method_config`` 的各键
    # 被展开到方案字典的顶层，以便 14_backtest.py 中现有的循环
    # 将它们原样传给 ``run_backtest``。
    """Expand the ``backtest.sweep.signal_nasdaq100`` block into entry schemes.

    Block shape (all keys required unless noted)::

        signal_nasdaq100:
          selection_method: [slot_persistent_signal_exit, eq_w_topk]
          long_q: [0.90, 0.95, 0.99]      # slot only — entry quantile
          direction: [long_only, long_short]
          max_slots: [5, 10, 20]           # slot only — concurrent holdings
          hold_bars: [8, 16, 32]           # slot only — max-hold backstop
          exit_signal_q: [null, 0.30, ...] # slot only — stay threshold, null disables
          pred_freshness_max_min: 14       # slot only — backward-asof tolerance
          bars_per_day_grid: [14]          # slot only — execution cadence
          top_k_grid: [5, 10, 20]          # eq_w_topk only — top-k holdings
          lookback_days: 21                # slot only — rolling window depth

    Slot mechanism is single-direction (the slot book cannot be both long
    and short simultaneously); slot × long_short combinations are dropped.
    eq_w_topk supports both directions via the canonical long_short axis.

    Schemes carry a ``name`` derived from the cross-product coordinates so
    the registry rows are distinguishable. ``selection_method_config`` keys
    are flattened into the scheme dict so the existing 14_backtest.py loop
    passes them through to ``run_backtest`` unchanged.
    """
    sweep = load_sweep(case_study)
    block = sweep.get("signal_nasdaq100")
    if block is None:
        msg = (
            f"backtest.sweep.signal_nasdaq100 missing from "
            f"case_studies/{case_study}/config/setup.yaml"
        )
        raise KeyError(msg)

    methods = list(block.get("selection_method", []))
    if not methods:
        msg = (
            f"signal_nasdaq100.selection_method must list at least one method "
            f"for case_studies/{case_study}"
        )
        raise ValueError(msg)
    long_qs = [float(v) for v in block.get("long_q", [])]
    directions = list(block.get("direction", []))
    max_slots_grid = [int(v) for v in block.get("max_slots", [])]
    hold_bars_grid = [int(v) for v in block.get("hold_bars", [])]
    # 允许 exit_signal_q 取标量或 `null`（如 ``exit_signal_q: null``），
    # 以免在远离配置读取处抛出原因不明的 ``list(None)`` TypeError。
    raw_exit = block.get("exit_signal_q", [None])
    exit_qs = list(raw_exit) if isinstance(raw_exit, list) else [raw_exit]
    pred_freshness = block.get("pred_freshness_max_min")
    bpd_grid = [int(v) for v in block.get("bars_per_day_grid", [])]
    top_k_grid = [int(v) for v in block.get("top_k_grid", [])]
    lookback_days = int(block.get("lookback_days", 21))

    # 遇到未知方向、必填键缺失或拼写错误时，明确报错。
    # 否则，YAML 中的拼写错误（如 ``max_slot:`` 或 ``bars_per_day:``）会使
    # 相应网格为空，导致笛卡尔积在没有提示的情况下生成零个方案，
    # 最终登记零次回测。这正是严格的标签校验
    # 要防止的故障。
    _allowed_dirs = {"long_only", "short_only", "long_short"}
    bad_dirs = [d for d in directions if d not in _allowed_dirs]
    if bad_dirs:
        msg = (
            f"signal_nasdaq100.direction has unknown value(s) {bad_dirs} for "
            f"case_studies/{case_study}; allowed: {sorted(_allowed_dirs)}"
        )
        raise ValueError(msg)
    _required: dict[str, list] = {"direction": directions}
    if "slot_persistent_signal_exit" in methods:
        _required.update(
            long_q=long_qs,
            max_slots=max_slots_grid,
            hold_bars=hold_bars_grid,
            bars_per_day_grid=bpd_grid,
        )
    if "eq_w_topk" in methods:
        _required["top_k_grid"] = top_k_grid
    missing = sorted(k for k, v in _required.items() if not v)
    if missing:
        msg = (
            f"signal_nasdaq100 is missing/empty required key(s) {missing} for "
            f"case_studies/{case_study} given selection_method={methods}; "
            f"check for a YAML typo in the sweep block."
        )
        raise ValueError(msg)

    schemes: list[dict] = []
    for method in methods:
        n_before = len(schemes)
        if method == "slot_persistent_signal_exit":
            for long_q in long_qs:
                for direction in directions:
                    # 槽位组合在设计上只能持有单一方向的头寸：
                    # 支持 long_only/short_only，剔除 long_short。
                    if direction not in ("long_only", "short_only"):
                        continue
                    for max_slots in max_slots_grid:
                        if max_slots >= n_assets:
                            continue
                        for hold_bars in hold_bars_grid:
                            for exit_q in exit_qs:
                                exit_q_norm = None if exit_q is None else float(exit_q)
                                if exit_q_norm is not None and exit_q_norm >= long_q:
                                    continue
                                for bpd in bpd_grid:
                                    eq_tag = (
                                        "noexit"
                                        if exit_q_norm is None
                                        else f"q{int(exit_q_norm * 100):02d}"
                                    )
                                    name = (
                                        f"slot_{direction[0]}_lq{int(long_q * 100):02d}"
                                        f"_s{max_slots}_h{hold_bars}_{eq_tag}_b{bpd}"
                                    )
                                    schemes.append(
                                        {
                                            "name": name,
                                            "method": "slot_persistent_signal_exit",
                                            "long_q": long_q,
                                            "lookback_days": lookback_days,
                                            "bars_per_day": bpd,
                                            "max_slots": max_slots,
                                            "hold_bars": hold_bars,
                                            "exit_signal_q": exit_q_norm,
                                            "pred_freshness_max_min": pred_freshness,
                                            "direction": direction,
                                            "long_short": False,
                                        }
                                    )
        elif method == "eq_w_topk":
            for direction in directions:
                ls = direction == "long_short"
                for top_k in top_k_grid:
                    # 此处也必须采用与 `get_top_k_values_for` 相同的上限：
                    # 本分支根据自身的 `direction` 参数轴设置 `long_short`，
                    # 因此落在 `(n_assets // 2, n_assets)` 内的 `k`
                    # 会以 `ewtopk_ls_k<k>` 登记，实际运行时却被限制为资产数的一半。
                    # 每个方案都有自己的 `direction`，因此应使用该值，
                    # 而非案例研究声明的模式。
                    if top_k >= n_assets or (ls and 2 * top_k > n_assets):
                        continue
                    dtag = "ls" if ls else direction[0]
                    schemes.append(
                        {
                            "name": f"ewtopk_{dtag}_k{top_k}",
                            "method": "equal_weight_top_k",
                            "top_k": top_k,
                            "long_short": ls,
                            "direction": "long_only" if ls else direction,
                        }
                    )
        else:
            msg = (
                f"signal_nasdaq100.selection_method has unknown method "
                f"{method!r} for case_studies/{case_study}; supported: "
                f"slot_persistent_signal_exit, eq_w_topk"
            )
            raise ValueError(msg)
        # 若请求的方法展开后没有生成任何方案，就出现了这项校验要捕获的无提示零结果故障
        # （例如，仅含槽位机制的配置块指定了
        # direction=[long_short]，而槽位机制会排除这一方向；又如，所有网格取值都
        # 因 max_slots/top_k >= n_assets 而被过滤掉）。此时应明确报错。
        if len(schemes) == n_before:
            msg = (
                f"signal_nasdaq100 method {method!r} produced zero schemes for "
                f"case_studies/{case_study} (n_assets={n_assets}); every grid "
                f"combination was filtered out — check direction/max_slots/top_k."
            )
            raise ValueError(msg)
    return schemes


def get_top_k_values_for(
    case_study: str,
    label: str,
    n_assets: int,
    *,
    long_short: bool | None = None,
    ranked_width: int | None = None,
) -> list[int]:
    # 中文说明
    # 返回第 17 章针对 ``(case_study, label)`` 使用的 top-K 网格。
    #
    #  过滤掉 k >= n_assets 的取值（持有所有标的得到的是等权基准，
    #  而非基于预测的投资组合）。若未声明
    #  ``backtest.sweep.top_k_grid[label]``，则抛出 ``KeyError``；若过滤后网格为空，
    #  则抛出 ``ValueError``。
    #
    #  多空策略在多头和空头两侧各选 ``k`` 个标的，因此每侧的上限是资产池的一半，
    #  而非整个资产池。设置 ``long_short`` 时，``signals.py`` 会将 ``eff_k``
    #  的上限设为 ``n_assets // 2``，而 ``top_k`` 在
    #  ``plan_backtests(signal=...)`` 中参与确定回测标识。因此，半开区间
    #  ``(n_assets // 2, n_assets)`` 内的 ``k`` 会通过此过滤，
    #  以声明的 ``k`` 登记，却按截到上限后的值运行。两个这样的取值会登记为不同标识，
    #  但得到的权重序列逐字节相同。``get_entry_schemes_for`` 自从接受
    #  ``long_short`` 参数起就排除了这一区间。本函数处理同一网格的另一半，
    #  必须与之保持一致。
    #
    #  ``long_short`` 默认为案例研究声明的选择模式，即
    #  ``get_backtest_config`` 从 ``mapping.position_state_space`` 读取的模式。各调用方已将其
    #  作为 ``bt_config.long_short`` 传给 ``get_entry_schemes_for``。
    #  这里不取 ``account.allow_short_selling``，因为它表示执行权限；
    #  ``sp500_options`` 拥有该权限，选取标的时却只做多。显式传参可覆盖默认模式。
    #
    #  空网格绝不是有效结果：调用方通过乘法计算扫描规模，
    #  因此没有可选的持仓集中度就意味着零次回测。扫描循环随后会结束，
    #  虽未登记任何记录，却仍报告
    #  已完成。只有下游的风险叠加笔记本会发现问题，
    #  却将其归因于操作者没有运行本阶段。应在此处
    #  抛出异常，因为在这里仍能看到真正原因：资产池上限小于
    #  声明的最小 k。
    #
    #  ``ranked_width`` 是预测横截面的宽度，未提供时从登记表解析。
    #  过滤时取该宽度与 ``n_assets`` 中较小的一个，
    #  原因见 ``get_entry_schemes_for``。
    # 这两个函数各自处理同一网格的一半，
    #  必须采用相同的过滤方式，否则扫描与其流程衔接测试会对
    #  哪些持仓集中度可用得出不同结论。
    """Return the top-K grid for ``(case_study, label)`` used by Ch17.

     Filters out k >= n_assets (holding everything is the equal-weight
     benchmark, not a prediction-based portfolio). Raises ``KeyError`` if
     ``backtest.sweep.top_k_grid[label]`` is not declared, and ``ValueError``
     when the filter empties the grid.

     A long-short strategy takes ``k`` names on each side, so its ceiling is half
     the universe, not all of it. ``signals.py`` clamps ``eff_k`` to
     ``n_assets // 2`` when ``long_short`` is set, and ``top_k`` is identity-bearing
     through ``plan_backtests(signal=...)`` - so a ``k`` in the half-open interval
     ``(n_assets // 2, n_assets)`` passes this filter, registers under the declared
     ``k``, and runs at the clamped one. Two such values register distinct identities
     over a byte-identical weight series. ``get_entry_schemes_for`` has excluded that
     interval since it took a ``long_short`` argument; this function is the other half
     of the same grid and has to agree with it.

     ``long_short`` defaults to the case study's declared selection mode - the same
     ``mapping.position_state_space`` that ``get_backtest_config`` reads, which is what
     every caller already passes to ``get_entry_schemes_for`` as ``bt_config.long_short``.
     Not ``account.allow_short_selling``: that is an execution permission, and
     ``sp500_options`` holds it while selecting long-only. Pass it explicitly to override.

     An empty grid is never a legitimate result: the caller multiplies it into
     a sweep size, so zero concentrations means zero backtests, and the sweep
     loop then completes without registering anything while still reporting
     itself done. The downstream risk-overlay notebook is the only thing that
     notices, and it blames the operator for not having run this stage. Raise
     here instead, where the cause - a universe cap smaller than the smallest
     declared k - is still visible.

     ``ranked_width`` is the prediction cross-section, resolved from the registry
     when not supplied, and the filter runs against the narrower of it and
     ``n_assets`` for the reason given under ``get_entry_schemes_for``
    . The two functions are halves of one grid and
     have to filter it the same way or a sweep and its plumbing test disagree
     about which concentrations exist.
    """
    sweep = load_sweep(case_study)
    grid = (sweep.get("top_k_grid") or {}).get(label)
    if grid is None:
        raise KeyError(
            f"backtest.sweep.top_k_grid[{label!r}] not declared in "
            f"case_studies/{case_study}/config/setup.yaml"
        )
    if long_short is None:
        long_short = get_declared_long_short(case_study)
    if ranked_width is None:
        ranked_width = ranked_cross_section_width(case_study, label)
    tradeable = n_assets if ranked_width is None else min(n_assets, ranked_width)
    ceiling = tradeable // 2 if long_short else tradeable
    values = [
        int(k) for k in grid if int(k) < tradeable and not (long_short and 2 * int(k) > tradeable)
    ]
    if not values:
        smallest = min(int(k) for k in grid)
        # 资产池需容纳的标的数在两种情况下不同。
        # 多空策略在每侧各选 `k` 个标的，因此需要 `2k` 个。在这种情况下，
        # 若提示读者“将 MAX_SYMBOLS 提高到 k 以上”，给出的上限可能仍不足以
        # 解决问题，更糟的是，测试数据可能根本达不到该上限。
        needed = (
            f"at least {2 * smallest} names for the smallest declared k of {smallest} "
            f"({smallest} long and {smallest} short)"
            if long_short
            else f"more than {smallest} names for the smallest declared k"
        )
        side = f"long-short ceiling ({ceiling})" if long_short else "universe"
        raise ValueError(
            f"top_k_grid[{label!r}] = {list(grid)} is empty after filtering against "
            f"{tradeable} tradeable names for case_studies/{case_study} (price panel "
            f"{n_assets}, ranked cross-section {ranked_width}): every declared k holds "
            f"the whole {side}. A cross-sectional sweep here needs {needed}. Raise the "
            f"universe cap (MAX_SYMBOLS) if the panel has them, widen the panel if it "
            f"does not, or declare a smaller k."
        )
    return values


_MOMENT_ALLOCATORS = {"inverse_vol", "risk_parity", "hrp", "mvo_ledoit_wolf", "mvo"}
_LOOKBACK_KEYS = ("vol_window", "lookback")


def get_allocators(case_study: str) -> list[dict]:
    # 中文说明
    # 返回第 17 章的资产配置器配置（回看窗口由 setup.yaml 提供）。
    #
    # 每个字典都符合
    # ``case_studies.utils.backtest_runner._apply_allocation`` 所需的结构：
    # ``{"method": str, ...kwargs}``。常用的关键字参数包括 ``vol_window``、
    # ``lookback`` 和 ``max_weight``。
    #
    # 基于统计矩的配置器（inverse_vol、risk_parity、hrp、mvo_ledoit_wolf）
    # 从案例研究级的 ``execution.allocator_lookback`` 获取
    # ``vol_window``/``lookback``，统一窗口使不同配置方法
    # 具有可比性。需要覆盖默认值时，单个条目仍可使用日历字符串
    # （``"3M"``/``"6M"``）作为备选写法，但标准做法是
    # 使用案例研究级的回看窗口。
    #
    # setup.yaml 中的 ``name`` 键只是供人阅读的元数据。
    # 此处会将其移除，以确保调度器收到的配置结构稳定，
    # 且资产配置阶段的登记哈希值可复现。
    """Return the Ch17 allocator configs (lookback-injected from setup.yaml).

    Each dict matches the shape consumed by
    ``case_studies.utils.backtest_runner._apply_allocation``:
    ``{"method": str, ...kwargs}``. Common kwargs: ``vol_window``,
    ``lookback``, ``max_weight``.

    Moment-based allocators (inverse_vol, risk_parity, hrp, mvo_ledoit_wolf)
    receive ``vol_window``/``lookback`` from the CS-level
    ``execution.allocator_lookback`` — a single window keeps allocators
    comparable. Calendar-string fallback (``"3M"``/``"6M"``) is still
    supported on individual entries when an override is needed, but the
    standard path is the CS-level lookback.

    The ``name`` key in setup.yaml is human-readable metadata only; it is
    stripped here so the dispatcher sees a stable spec shape and the
    allocation-stage registry hash is reproducible.
    """
    raw = load_sweep(case_study).get("allocators") or []
    cs_lookback = None
    if any(a.get("method") in _MOMENT_ALLOCATORS for a in raw):
        cs_lookback = get_allocator_lookback(case_study)
    ppy = _periods_per_year_for(case_study) if _needs_calendar_resolve(raw) else None
    resolved = []
    for entry in raw:
        out = {k: v for k, v in entry.items() if k != "name"}
        # 对于条目中未显式指定回看窗口的基于统计矩的资产配置器，
        # 填入案例研究级的回看窗口。
        if out.get("method") in _MOMENT_ALLOCATORS and cs_lookback is not None:
            if out["method"] in {"mvo", "mvo_ledoit_wolf"}:
                out.setdefault("lookback", cs_lookback)
            else:
                out.setdefault("vol_window", cs_lookback)
        # 根据 ppy 换算以日历字符串指定的覆盖值（如 ``"3M"``）。
        for key in _LOOKBACK_KEYS:
            if key in out and isinstance(out[key], str):
                if ppy is None:
                    raise RuntimeError("calendar lookback resolution requires periods_per_year")
                out[key] = _resolve_calendar_lookback(out[key], ppy)
        resolved.append(out)
    return resolved


def _needs_calendar_resolve(allocators: list[dict]) -> bool:
    return any(isinstance(a.get(k), str) for a in allocators for k in _LOOKBACK_KEYS)


def get_allocator_label(alloc: dict) -> str:
    # 中文说明
    # 返回资产配置器字典中供人阅读的标签（``alloc['method']``）。
    """Return a human-readable label for an allocator dict (``alloc['method']``)."""
    return str(alloc.get("method", "unknown"))


def get_cost_grid_bps(case_study: str) -> list[float]:
    # 中文说明
    # 返回第 18 章的成本扫描网格（以基点计，佣金 + 滑点合计）。
    """Return the Ch18 cost-sweep grid (bps; commission + slippage combined)."""
    return [float(c) for c in (load_sweep(case_study).get("cost_grid_bps") or [])]


def get_htm_cost_cascade(case_study: str) -> dict:
    # 中文说明
    # 返回第 18 章的 HTM 分级成本配置块（仅用于 sp500_options）。
    #
    # 该配置按层级运行 O'Donovan & Yu (2025) 的持有至到期成本分析：
    # 仅在入场时按半价差的一定比例计入成本，还可将分析范围限定为
    # 流动性较好的标的子集（第 3 级）。若缺少该配置块，则抛出 ``KeyError``。
    # 采用标准基点计费方案的案例研究应改为调用
    # :func:`get_cost_grid_bps`。
    """Return the Ch18 HTM cost-cascade block (sp500_options only).

    The cascade dispatches the O'Donovan & Yu (2025) hold-to-expiry cost
    analysis: entry-only half-spread fractions, optionally restricted to a
    liquid-universe subset (rung-3). Raises ``KeyError`` if the block is
    missing — case studies that use the standard bps regime should call
    :func:`get_cost_grid_bps` instead.
    """
    block = load_sweep(case_study).get("htm_cost_cascade")
    if block is None:
        raise KeyError(
            f"backtest.sweep.htm_cost_cascade missing from "
            f"case_studies/{case_study}/config/setup.yaml — only the "
            f"HTM-cascade case studies (sp500_options) declare this block."
        )
    return block


def get_universe_filters_for(case_study: str) -> list[str | None]:
    # 中文说明
    # 返回参数扫描中 ``strategy.signal.universe_filter`` 这一维度的取值列表。
    #
    # ``None`` 表示完整资产池（不做筛选，等同于
    # ``apply_universe_filter`` 原样返回预测结果）。其他值会原样传给
    # ``backtest_runner.py`` 中的 ``apply_universe_filter``，
    # 由该函数在每个再平衡日按配置中声明的条件限定资产池。
    # 该函数支持两个名称：``"liquid"``（sp500_options 中
    # 买卖价差的一半处于最低分位组的标的子集）和 ``"cost_feasible"``
    # （nasdaq100_microstructure 在 ``setup.yaml::universe.cost_feasible`` 下
    # 为各数据划分固定的标的代码列表）。其他任何值都会触发异常。
    #
    # 取值来自 ``setup.yaml`` 中的 ``backtest.sweep.universe_filter``，
    # 这是一个标量，将标准参数扫描限定在一个资产池内。对于
    # sp500_options，该值为 ``"liquid"``（计入成本后，持有至到期的
    # 跨式策略仅在这个资产池中具有经济可行性）。其他案例均未设置该键，
    # 因此返回 ``[None]``。``"full"`` 和 ``"none"`` 均归一化为 ``None``，
    # 以保持引入资产池维度前的登记记录的哈希值稳定（这些记录的配置中
    # 没有 ``signal.universe_filter``）。
    #
    # 注意：``backtest.sweep.htm_cost_cascade.universes`` 是第18章专用的独立配置块，
    # ``15_costs.py`` 通过 ``get_htm_cost_cascade`` 直接读取它。
    # 该维度用于比较完整资产池与高流动性资产池的成本，
    # 不参与标准的 rank-1 参数扫描。
    """Return the list of ``strategy.signal.universe_filter`` axis values to sweep.

    ``None`` represents the full universe (no filter applied, equivalent to
    ``apply_universe_filter`` returning predictions unchanged). Other values
    are passed through to ``apply_universe_filter`` in ``backtest_runner.py``
    where they drive a spec-declared universe restriction at the
    rebalance-date grain. Two names are supported there: ``"liquid"`` (the
    sp500_options bottom-quantile half-spread subset) and ``"cost_feasible"``
    (the nasdaq100_microstructure frozen per-split symbol list under
    ``setup.yaml::universe.cost_feasible``); anything else raises.

    Sourced from ``backtest.sweep.universe_filter`` in ``setup.yaml``: a
    single scalar value pinning the canonical sweep to one universe. For
    sp500_options this is ``"liquid"`` (the only economic universe for the
    HTM straddle strategy after costs); absent everywhere else, which
    yields ``[None]``. ``"full"`` and ``"none"`` are normalized to ``None``
    so pre-universe-axis registry rows (which carry no
    ``signal.universe_filter`` in their spec) remain hash-stable.

    Note: ``backtest.sweep.htm_cost_cascade.universes`` is a separate
    Ch18-only block consumed directly by ``15_costs.py`` via
    ``get_htm_cost_cascade``; it is the cost-comparison axis (full vs
    liquid) and does NOT participate in the canonical rank-1 sweep.
    """
    sweep = load_sweep(case_study)
    uf = sweep.get("universe_filter")
    if uf is not None:
        return [(None if str(uf).lower() in ("full", "none") else str(uf))]
    return [None]


def get_position_risk_controls(case_study: str) -> list[dict]:
    # 中文说明
    # 返回第19章的头寸级风险控制措施（仅适用于使用回测引擎的案例研究）。
    """Return the Ch19 position-level risk controls (engine case studies only)."""
    risk = load_sweep(case_study).get("risk_controls") or {}
    return list(risk.get("position") or [])


def get_portfolio_risk_controls(case_study: str) -> list[dict]:
    # 中文说明
    # 返回第19章的投资组合级风险控制措施（适用于所有案例研究）。
    """Return the Ch19 portfolio-level risk controls (all case studies)."""
    risk = load_sweep(case_study).get("risk_controls") or {}
    return list(risk.get("portfolio") or [])


def get_signal_passes_for(case_study: str) -> dict | None:
    # 中文说明
    # 返回为信号阶段声明的两轮扫描计划，未声明时返回 ``None``。
    #
    # ``setup.yaml`` 中的 ``backtest.sweep.signal_passes`` 结构如下::
    #
    #     signal_passes:
    #       baseline_schemes: [ew_top5, ew_top10, ew_top20]
    #       baseline_universe: cost_feasible
    #       mechanism_top_n: 8
    #       reference_schemes: [ew_top5, ew_top10, ew_top20]
    #       reference_universe: full
    #
    # 第 1 轮针对每个符合条件的预测结果，在 ``baseline_universe`` 上运行
    # ``baseline_schemes``。第 2 轮选取第 1 轮中夏普比率最高的 ``mechanism_top_n`` 个预测结果，
    # 对每个结果在 ``baseline_universe`` 上运行所有剩余的入场方案，
    # 并在 ``reference_universe`` 上运行 ``reference_schemes``。
    #
    # 案例研究若未声明此配置块，函数就返回 ``None``，并用一轮扫描遍历
    # 完整的参数笛卡尔积。除 ``nasdaq100_microstructure`` 外，所有案例研究
    # 都采用这种方式。
    #
    # 资产池名称的归一化方式与 ``get_universe_filters_for`` 相同：
    # ``full`` 和 ``none`` 均转为 ``None``，因为在配置中显式写入 ``None``
    # 与省略该键含义不同，而引入资产池维度之前登记的每条记录
    # 都省略了该键。
    #
    # 如果配置块存在却无法使用，函数会抛出异常，以免返回一个悄然跳过所有组合的
    # 扫描计划。若 ``baseline_schemes`` 为空，第 1 轮就没有任何方案可供运行，
    # 也没有结果可供排名，传给第 2 轮的候选集便为空。
    # 这样一来，扫描会报告已完成，却没有登记任何记录。
    """Return the declared two-pass plan for the signal stage, or ``None``.

    Shape, from ``backtest.sweep.signal_passes`` in ``setup.yaml``::

        signal_passes:
          baseline_schemes: [ew_top5, ew_top10, ew_top20]
          baseline_universe: cost_feasible
          mechanism_top_n: 8
          reference_schemes: [ew_top5, ew_top10, ew_top20]
          reference_universe: full

    Pass 1 runs ``baseline_schemes`` on ``baseline_universe`` over every
    admissible prediction. Pass 2 runs every remaining entry scheme on
    ``baseline_universe``, plus ``reference_schemes`` on ``reference_universe``,
    over the ``mechanism_top_n`` predictions with the highest pass-1 Sharpe.

    A case study that declares no block gets ``None`` and its sweep is the
    single pass over the full cross-product, which is what every case study
    other than ``nasdaq100_microstructure`` runs.

    Universe names are normalized the way ``get_universe_filters_for``
    normalizes them: ``full`` and ``none`` become ``None``, because a ``None``
    written into a spec is not the same thing as an absent key and every row
    registered before the universe axis existed carries the absent one.

    Raises on a block that is present but unusable, rather than returning a
    plan that quietly sweeps nothing: an empty ``baseline_schemes`` would run
    pass 1 over zero arms, rank nothing, and hand pass 2 an empty selection,
    which reports a completed sweep and registers no rows.
    """
    sweep = load_sweep(case_study)
    block = sweep.get("signal_passes")
    if block is None:
        return None

    def _universe(key: str) -> str | None:
        raw = block.get(key)
        if raw is None:
            return None
        return None if str(raw).lower() in ("full", "none") else str(raw)

    baseline = [str(x) for x in (block.get("baseline_schemes") or [])]
    reference = [str(x) for x in (block.get("reference_schemes") or [])]
    top_n = int(block.get("mechanism_top_n") or 0)
    if not baseline or top_n <= 0:
        msg = (
            f"backtest.sweep.signal_passes for {case_study} declares "
            f"baseline_schemes={baseline} and mechanism_top_n={top_n}; both must be "
            "non-empty or the sweep ranks nothing and pass 2 selects nothing. Remove "
            "the block to sweep the full cross-product instead."
        )
        raise ValueError(msg)
    return {
        "baseline_schemes": baseline,
        "baseline_universe": _universe("baseline_universe"),
        "mechanism_top_n": top_n,
        "reference_schemes": reference,
        "reference_universe": _universe("reference_universe"),
    }
