from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import polars as pl
import yaml

from case_studies.utils.backtest_loaders import (
    VECTORIZED_CASE_STUDIES,
    declared_rebalance_step,
    declares_rebalance_step,
)
from case_studies.utils.backtest_loaders import BacktestConfig as CaseStudyBacktestConfig
from utils.paths import get_case_study_dir

try:
    from ml4t.backtest import BacktestConfig as EngineBacktestConfig
except (ImportError, ModuleNotFoundError):  # pragma: no cover - import depends on env
    EngineBacktestConfig = None


# 标记指定信号在哪根 K 线上成交，不指定使用该 K 线上的哪个价格。
# 这里映射到 "next_bar" 的条目都在决策 K 线的下一根 K 线上成交，
# 具体使用哪个价格取决于数据集。`NEXT_SESSION_CLOSE` 对应 `sp500_options`，
# 其 AlgoSeek 期权链每天只为每份合约提供一次收盘报价，
# 没有开盘价，因此下一根 K 线上唯一可用的价格就是收盘价。
_EXECUTION_MODE_BY_DELAY = {
    "NEXT_BAR_OPEN": "next_bar",
    "NEXT_SESSION_CLOSE": "next_bar",
    "MONDAY_OPEN": "next_bar",
    "1_BAR": "next_bar",
    "AT_FUNDING_TIMESTAMP": "same_bar",
}


def traded_universe_declaration(prices: pl.DataFrame) -> dict[str, Any]:
    # 中文说明
    # 描述一次回测可以持有的标的集合，供调用方写入回测规格。
    #
    # ``MAX_SYMBOLS`` 只缩小价格面板。在引擎执行路径中，
    # 这会限制回测可交易的标的，因为引擎无法为没有价格的标的撮合成交。
    # 在向量化执行路径中，这不会限制交易范围，因为 ``gross_ret = weight * y_true``
    # 根据预测计算，而 ``prices`` 只提供调仓日历。
    # 在两条路径中，缩小范围这一变化此前都没有反映在 ``backtest_hash`` 中，因此使用同一组预测时，
    # 缩小范围的回测与全范围回测得到相同的哈希值，后一次回测直接取用了前一次的结果。
    # 2026-08-24 在 us_firm_characteristics/11_backtest 上的实测结果显示，
    # 对 8 组预测 x 4 种方案，分别采用 300 个和 3,708 个标的时，全部 32 项回测的夏普比率、
    # 复合年增长率和回撤均逐比特一致。
    #
    # 声明保存排序后标的代码列表的摘要，而非列表长度，
    # 因为 ``{A, B}`` 和 ``{A, C}`` 虽然各含两个标的，却是两个不同的投资组合。
    # 声明写入整体参与哈希计算的 ``strategy.signal``，因此作出声明的调用方拥有独立的回测标识，
    # 既不会取用全标的范围的结果记录，其记录也不会被全范围回测取用。
    # ``run_backtest`` 通过 ``apply_traded_universe`` 读回声明，用摘要核对传入的面板，
    # 并将预测限制在该面板的标的范围内，确保两条执行路径实际交易的标的
    # 都与回测标识所指的范围一致。
    #
    # 仅在有意缩小面板时调用此函数。如果调用方未作声明，
    # 生成的规格与引入该键之前逐字节一致，因此所有已登记的回测
    # 都保留写入时的标识。
    """Describe the symbol set a run can hold, for the caller to put in its spec.

    ``MAX_SYMBOLS`` reduces the price panel and nothing else. On the engine path that
    bounds what the run can trade, because the engine cannot fill an unpriced name; on
    the vectorized path it bounds nothing, because ``gross_ret = weight * y_true`` is
    computed from the predictions and ``prices`` supplies only the rebalance calendar.
    Either way the reduction never reached ``backtest_hash``, so a reduced run and a
    full run over the same predictions hashed alike and the second was served the
    first's result. Measured on us_firm_characteristics/11_backtest, 2026-08-24: 8
    predictions x 4 schemes at 300 symbols and at 3,708 gave bit-identical Sharpe, CAGR
    and drawdown across all 32 backtests.

    The declaration carries a digest of the sorted symbol list rather than its length,
    because ``{A, B}`` and ``{A, C}`` are two symbols each and two different portfolios.
    It goes in ``strategy.signal``, which is hashed whole, so a caller that declares one
    gets an identity of its own and can neither be served nor serve a full-universe row.
    ``run_backtest`` reads it back through ``apply_traded_universe``: it checks the panel
    it was handed against this digest and narrows the predictions to it, so the run
    trades what its identity says on both paths.

    Call it only when the panel was deliberately reduced. A caller that declares nothing
    produces byte-identical specs to before this key existed, which is what leaves every
    registered backtest at the identity it was written under.
    """
    from case_studies.utils.registry.specs import canonical_json, compute_hash

    if "symbol" not in prices.columns:
        raise ValueError(
            "traded_universe_declaration needs a 'symbol' column on the price panel; "
            f"got columns={list(prices.columns)}"
        )
    symbols = sorted(prices.get_column("symbol").drop_nulls().unique().to_list())
    if not symbols:
        raise ValueError("traded_universe_declaration was handed an empty price panel")
    return {
        "n_symbols": len(symbols),
        "digest": compute_hash(canonical_json({"symbols": symbols})),
    }


def prediction_age_declaration(
    *, max_age_sessions: int, dropped: int, kept: int, symbols_dropped: int
) -> dict[str, Any]:
    # 中文说明
    # 描述实际剔除了数据行的预测时龄上限，供调用方写入回测规格。
    #
    # 此函数与 :func:`traded_universe_declaration` 配套，用于解决同一缺陷。
    # 通过向后匹配的 as-of 连接将预测对齐到粒度更粗的 K 线时，即使某个标的的预测序列已经结束，
    # 只要面板还在延续，就会一直沿用该标的的最后一个评分。限制评分的时龄会改变
    # 回测所用的数据，但 ``prediction_hash`` 和策略规格仍完全相同，
    # 因此设定上限与不设上限的回测得到相同的哈希值，后一次回测取用了前一次的结果。
    # 在 `nasdaq100_microstructure/17_costs` 上实测，按 30 分钟频率对齐后，
    # 该上限从 303,641 行中剔除了 19,667 行。
    #
    # 声明既包含上限，也包含计数，因为两次回测即使声明相同的上限，也可能剔除不同的行：
    # 每次重新拟合都会改变所用的预测集，即使容许的时龄相同，
    # 标的更早退出的回测也会得到不同的投资组合。
    #
    # 只在上限确实剔除了数据行时才作声明。如果没有剔除任何行，调用方传入 ``None``，
    # 生成的规格与引入该键之前逐字节一致，因此所有已登记的回测
    # 都保留写入时的标识。
    """Describe a prediction-age bound that removed rows, for the caller to put in its spec.

    The sibling of :func:`traded_universe_declaration`, and the same defect it exists for.
    Aligning predictions onto a coarser bar with a backward as-of join reuses a symbol's last
    score for as long as the panel runs after its series ends, and bounding that age changes
    what the backtest is computed from while ``prediction_hash`` and the strategy spec stay
    identical - so a run with the bound and a run without it hash alike, and the second is
    served the first's result. Measured on `nasdaq100_microstructure/17_costs`: the bound
    removes 19,667 of 303,641 aligned rows at 30-minute cadence.

    Carries the counts and not only the bound, because two runs can declare the same bound
    and drop different rows: the prediction set behind them moves on every refit, and a run
    whose universe left earlier is a different portfolio at the same tolerance.

    Declare it only when the bound actually removed something. A caller that drops nothing
    passes ``None`` and produces byte-identical specs to before this key existed, which is
    what leaves every registered backtest at the identity it was written under.
    """
    if dropped <= 0:
        raise ValueError(
            "prediction_age_declaration is for a bound that removed rows; a bound that "
            "removed none must declare nothing, so the run keeps the identity it had."
        )
    return {
        "max_age_sessions": int(max_age_sessions),
        "dropped": int(dropped),
        "kept": int(kept),
        "symbols_dropped": int(symbols_dropped),
    }


def resolve_execution_mode(fill_timing: str):
    # 中文说明
    # 将 fill_timing 字符串映射为 ExecutionMode 枚举值。
    #
    # 遇到未知标记时抛出 ValueError，避免静默降级。
    """Map fill_timing string to ExecutionMode enum.

    Raises ValueError for unknown tokens instead of silently degrading.
    """
    from ml4t.backtest import ExecutionMode

    token = fill_timing.upper().replace(" ", "_")
    mode_str = _EXECUTION_MODE_BY_DELAY.get(token)
    if mode_str is None:
        raise ValueError(
            f"Unknown execution delay '{fill_timing}'. "
            f"Known values: {sorted(_EXECUTION_MODE_BY_DELAY.keys())}"
        )
    return ExecutionMode.NEXT_BAR if mode_str == "next_bar" else ExecutionMode.SAME_BAR


def preset_path(case_study: str) -> Path:
    # 中文说明
    # 受版本控制的回测预设文件的路径。
    #
    # 始终从源码仓库读取（绝不从 ML4T_OUTPUT_DIR 读取），因为
    # config/backtest/base.yaml 是已提交到仓库的源文件，不是运行时数据。
    """Path to the source-controlled backtest preset.

    Always reads from the source repo (never ML4T_OUTPUT_DIR), since
    config/backtest/base.yaml is checked-in source, not runtime data.
    """
    from utils.paths import get_case_study_source_dir

    return get_case_study_source_dir(case_study) / "config" / "backtest" / "base.yaml"


def load_backtest_preset(case_study: str) -> dict[str, Any]:
    path = preset_path(case_study)
    with path.open() as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise TypeError(f"Backtest preset at {path} must be a mapping")
    return data


def _infer_data_frequency(cadence: str) -> str:
    token = cadence.lower()
    if "15" in token:
        return "15m"
    if "30" in token:
        return "30m"
    if "1_hour" in token or "hourly" in token or token == "1h":
        return "1h"
    if "8_hour" in token or "funding" in token:
        return "irregular"
    return "daily"


def _build_feed_spec(
    case_study: str,
    prices: pl.DataFrame,
    case_config: CaseStudyBacktestConfig,
) -> dict[str, Any]:
    columns = set(prices.columns)
    feed = {
        "timestamp_col": "timestamp",
        "entity_col": "symbol",
        "open_col": "open" if "open" in columns else None,
        "high_col": "high" if "high" in columns else None,
        "low_col": "low" if "low" in columns else None,
        "close_col": "close" if "close" in columns else None,
        "price_col": "price" if "price" in columns else ("close" if "close" in columns else None),
        "volume_col": "volume" if "volume" in columns else None,
        "bid_col": "bid" if "bid" in columns else None,
        "ask_col": "ask" if "ask" in columns else None,
        "mid_col": "mid" if "mid" in columns else None,
        "calendar": case_config.calendar,
        "data_frequency": _infer_data_frequency(case_config.cadence),
        "timezone": "UTC",
    }
    if case_study in {"sp500_options", "sp500_equity_option_analytics"}:
        feed["bar_type"] = "quote"
    return {k: v for k, v in feed.items() if v is not None}


def build_resolved_backtest_config(
    case_study: str,
    case_config: CaseStudyBacktestConfig,
    strategy_spec: dict[str, Any],
    *,
    prices: pl.DataFrame,
    initial_cash: float,
) -> EngineBacktestConfig:
    if EngineBacktestConfig is None:  # pragma: no cover - import depends on env
        raise ImportError("ml4t-backtest is required for backtest preset resolution")

    preset = deepcopy(load_backtest_preset(case_study))
    preset.setdefault("account", {})
    preset.setdefault("execution", {})
    preset.setdefault("commission", {})
    preset.setdefault("slippage", {})
    preset.setdefault("cash", {})
    preset.setdefault("calendar", {})
    preset.setdefault("position_sizing", {})

    fill_timing = strategy_spec.get("execution", {}).get(
        "fill_timing"
    ) or case_config.execution_delay.upper().replace(" ", "_")
    execution_mode = _EXECUTION_MODE_BY_DELAY.get(fill_timing, "next_bar")
    signal_spec = strategy_spec.get("signal", {})
    signal_direction = str(signal_spec.get("direction", "long_only")).strip().lower()
    allow_short = bool(signal_spec.get("long_short", case_config.long_short)) or (
        signal_direction == "short_only"
    )

    preset["account"]["allow_short_selling"] = allow_short
    preset["execution"]["execution_mode"] = execution_mode
    preset["cash"]["initial"] = float(initial_cash)

    costs = strategy_spec.get("costs", {})
    cost_model = costs.get("model", "percentage")

    if cost_model == "percentage":
        commission_bps = float(costs.get("commission_bps", case_config.commission_bps))
        slippage_bps = float(costs.get("slippage_bps", case_config.slippage_bps))
        preset["commission"]["model"] = "percentage"
        preset["commission"]["rate"] = commission_bps / 10_000.0
        preset["slippage"]["model"] = "percentage"
        preset["slippage"]["rate"] = slippage_bps / 10_000.0
    elif cost_model == "per_share_plus_spread":
        # 按 IB 模式模拟实际股票交易成本：按股收取佣金，按整数股确定头寸，
        # 滑点取买卖价差的一半，以美元/股计。各标的的价差
        # 可直接提供（通过 setup.yaml 中的 asset_spreads 字典），也可通过
        # 保存报价数据测算结果的 Parquet 文件（asset_spreads_source）提供。
        preset["commission"]["model"] = "per_share"
        preset["commission"]["per_share"] = float(costs["per_share"])
        preset["commission"]["minimum"] = float(costs.get("minimum", 0.35))

        # 当 execution_price 为 quote_side 时，成交价已包含
        # 相对于中间价的半个买卖价差（FillEngine 通过 broker.QUOTE_SIDE
        # 为 BUY 返回卖价，为 SELL 返回买价）。若在此基础上再将同一个
        # 实测半价差计入滑点层，就会把价差计算两次。
        # 此时应将滑点层设为零，
        # 每股佣金仍单独计收。
        execution_price = preset.get("execution", {}).get("execution_price")
        if execution_price == "quote_side":
            preset["slippage"]["model"] = "percentage"
            preset["slippage"]["rate"] = 0.0
        else:
            preset["slippage"]["model"] = "spread"
            preset["slippage"]["spread_convention"] = costs.get("spread_convention", "half_spread")

            spread_by_asset: dict[str, float] = {}
            asset_spreads_source = costs.get("asset_spreads_source")
            if asset_spreads_source:
                spreads_path = get_case_study_dir(case_study, create=False) / asset_spreads_source
                spread_col = costs.get("asset_spreads_column", "median_half_spread_usd")
                spreads_df = pl.read_parquet(spreads_path)
                spread_by_asset = dict(
                    zip(
                        spreads_df["symbol"].to_list(),
                        [float(x) for x in spreads_df[spread_col].to_list()],
                    )
                )
            elif "asset_spreads" in costs:
                spread_by_asset = {str(k): float(v) for k, v in costs["asset_spreads"].items()}
            if spread_by_asset:
                preset["slippage"]["spread_by_asset"] = spread_by_asset
            if "default_half_spread_usd" in costs:
                preset["slippage"]["spread"] = float(costs["default_half_spread_usd"])
    else:
        raise ValueError(
            f"Unknown costs.model {cost_model!r}. Supported: 'percentage', 'per_share_plus_spread'."
        )

    # 股数类型由 case_config 从 setup.yaml::execution.share_type 取得，
    # 各成本模型的分支均不硬编码该值。当 case_config.share_type 为默认占位值时，
    # 使用预设 JSON 中的值（如有）。
    share_type = getattr(case_config, "share_type", None)
    if share_type:
        preset["position_sizing"]["share_type"] = share_type

    preset["calendar"]["calendar"] = case_config.calendar
    preset["calendar"].setdefault("data_frequency", _infer_data_frequency(case_config.cadence))
    derived_feed = _build_feed_spec(case_study, prices, case_config)
    explicit_feed = preset.get("feed", {})
    preset["feed"] = {
        **derived_feed,
        **{k: v for k, v in explicit_feed.items() if v is not None},
    }

    metadata = dict(preset.get("metadata", {}))
    metadata.update(
        {
            "case_study": case_study,
            "chapter": strategy_spec.get("chapter"),
            "cadence": strategy_spec.get("execution", {}).get("cadence", case_config.cadence),
            "fill_timing": fill_timing,
            "preset_path": str(preset_path(case_study)),
            "signal_direction": signal_direction,
        }
    )
    preset["metadata"] = metadata

    return EngineBacktestConfig.from_dict(preset, preset_name=preset_path(case_study).stem)


def _serialize_backtest_config(config: EngineBacktestConfig | dict[str, Any]) -> dict[str, Any]:
    if hasattr(config, "to_dict"):
        return dict(config.to_dict())
    return dict(config)


def runtime_backtest_config(spec: dict[str, Any]) -> EngineBacktestConfig:
    if EngineBacktestConfig is None:  # pragma: no cover - import depends on env
        raise ImportError("ml4t-backtest is required for backtest config resolution")
    runtime = EngineBacktestConfig.from_dict(spec["backtest_config"])
    spec["_runtime_backtest_config"] = runtime
    return runtime


# 需要强制按交易时段筛选的日历（剔除交易时段以外的 K 线，
# 例如 CME 的周六 K 线）。规则与 backtest_runner._run_engine 中的一致，
# 在构建规格时应用，以使规划阶段的哈希值与登记的哈希值一致。
SESSION_ENFORCED_CALENDARS = frozenset({"CME", "us_futures"})


def apply_calendar_session_enforcement(config: EngineBacktestConfig, calendar: str | None) -> None:
    # 中文说明
    # 当 ``calendar`` 要求强制按交易时段筛选时，在 ``config`` 中设置 ``enforce_sessions=True``。
    #
    # 若不这样设置，``ensure_backtest_spec`` 在规划阶段生成的规格会包含
    # ``enforce_sessions=False``，而 ``_run_engine`` 随后会在同一运行时配置中
    # 将该值改为 ``True``，导致 ``_runtime_backtest_config`` 的哈希值
    # 不再稳定。
    """Set ``enforce_sessions=True`` on ``config`` when ``calendar`` requires it.

    Without this, ``ensure_backtest_spec`` would produce a plan-time spec
    with ``enforce_sessions=False`` while ``_run_engine`` later mutates the
    same runtime to ``True``, breaking ``_runtime_backtest_config`` hash
    stability.
    """
    if calendar in SESSION_ENFORCED_CALENDARS:
        config.enforce_sessions = True


def serializable_backtest_spec(spec: dict[str, Any]) -> dict[str, Any]:
    clean = deepcopy(spec)
    clean.pop("_runtime_backtest_config", None)
    if "backtest_config" in clean:
        clean["backtest_config"] = _serialize_backtest_config(clean["backtest_config"])
    return clean


def is_backtest_spec(spec: dict[str, Any]) -> bool:
    # 中文说明
    # 如果 ``spec`` 采用规范格式（包含 ``strategy`` + ``backtest_config``），则返回 True。
    """Return True if ``spec`` is in canonical form (has ``strategy`` + ``backtest_config``)."""
    return spec.get("version") == 2 and "strategy" in spec and "backtest_config" in spec


def ensure_backtest_spec(
    case_study: str,
    case_config: CaseStudyBacktestConfig,
    strategy_spec: dict[str, Any],
    *,
    prices: pl.DataFrame,
    prediction_hash: str,
    initial_cash: float,
    traded_universe: dict[str, Any] | None = None,
) -> dict[str, Any]:
    # 中文说明
    # 将 ``strategy_spec`` 转换为规范的回测规格格式。
    #
    # 此操作具有幂等性：如果 ``strategy_spec`` 已采用规范格式，
    # 则刷新 ``_runtime_backtest_config`` 后返回该规格。否则，将扁平的 strategy_spec
    # （包含 ``signal`` / ``execution`` / ``costs`` 等块）映射到
    # 规范结构中，即 ``strategy.{signal, rebalance, allocation, risk}``
    # 加上已解析的 ``backtest_config`` 块。
    #
    # 调仓阈值（``min_weight_change``、``min_trade_value``）
    # 始终填入 ``strategy.rebalance``。优先取 ``execution.*`` 中的值，
    # 缺失时取自 ``case_config``，后者从
    # ``setup.yaml::backtest.rebalance.default`` 读取这些值。
    #
    # ``traded_universe`` 与 ``build_backtest_spec`` 接受的声明相同，
    # 用途和规则也相同：有意缩小价格面板时，通过 ``traded_universe_declaration`` 构建声明，
    # 并将其写入 ``strategy.signal``。该块整体参与哈希计算，
    # 因此范围缩小会反映在 ``backtest_hash`` 中，使其区别于
    # 使用同一组预测的全范围回测。无论是沿用已有规格，
    # 还是从扁平规格映射而来，都只在调用方作出声明时才写入该字段，
    # 因此所有现有调用点生成的规格都与此前逐字节一致，已登记回测的标识也都保持不变。
    # 传入此处的声明会覆盖从待规范化规格继承的声明，因为本次回测的交易范围
    # 由传入的面板决定。随后，``apply_traded_universe`` 会在回测执行器中用面板核对该声明。
    """Normalize ``strategy_spec`` to the canonical backtest spec form.

    Idempotent: if ``strategy_spec`` is already canonical, it is returned with
    a refreshed ``_runtime_backtest_config``. Otherwise, a flat strategy_spec
    (with ``signal`` / ``execution`` / ``costs`` / etc. blocks) is projected
    into the canonical envelope: ``strategy.{signal, rebalance, allocation, risk}``
    plus a resolved ``backtest_config`` block.

    Rebalance thresholds (``min_weight_change``, ``min_trade_value``) are
    always populated in ``strategy.rebalance`` — taken from ``execution.*``
    when present, otherwise from ``case_config`` (which sources them from
    ``setup.yaml::backtest.rebalance.default``).

    ``traded_universe`` is the same declaration ``build_backtest_spec`` takes, for the
    same reason and with the same rule: build it with ``traded_universe_declaration``
    when the price panel was deliberately reduced, and it lands in ``strategy.signal``,
    which is hashed whole, so the reduction reaches ``backtest_hash`` instead of hashing
    like the full run over the same predictions. It is
    written only when a caller declares one, on both the carried-forward and the projected
    path, so every existing call site produces byte-identical specs and no registered
    backtest re-keys. A declaration handed here overwrites one inherited from the spec
    being normalized, because the panel this run was given is the universe it trades;
    ``apply_traded_universe`` then checks that claim against the panel in the runner.
    """
    if is_backtest_spec(strategy_spec):
        spec = deepcopy(strategy_spec)
        if case_study == "sp500_options":
            spec.setdefault("strategy", {}).setdefault("signal", {}).setdefault(
                "schedule_contract", SP500_OPTIONS_SCHEDULE_CONTRACT
            )
        spec.setdefault(
            "chapter", spec.get("backtest_config", {}).get("metadata", {}).get("chapter")
        )
        # 确保已填入调仓阈值，否则，若规格缺少这些阈值，
        # 访问 `rebalance_spec["min_weight_change"]` 时就会抛出 KeyError。
        rb = spec.setdefault("strategy", {}).setdefault("rebalance", {})
        rb.setdefault("min_weight_change", float(getattr(case_config, "min_weight_change", 0.005)))
        rb.setdefault("min_trade_value", float(getattr(case_config, "min_trade_value", 100.0)))
        if traded_universe is not None:
            spec["strategy"].setdefault("signal", {})["traded_universe"] = deepcopy(traded_universe)
        if "backtest_config" in spec:
            # 始终用调用方传入的参数覆盖 metadata.prediction_hash，
            # 因为规格可能克隆自另一次回测
            # （例如，第 20 章的留出集回测复用验证集上排名第 1 的规格，并传入
            # 新的留出集 pred_hash），而下游要确定所用的数据划分，
            # 就需要元数据准确反映实际参与回测的
            # 预测集。
            metadata = spec["backtest_config"].setdefault("metadata", {})
            metadata["prediction_hash"] = prediction_hash
            runtime = EngineBacktestConfig.from_dict(spec["backtest_config"])
            # 这里只在日历强制按交易时段筛选时才会实际修改 ``runtime``。
            # 对于其他日历，依次调用 from_dict/to_dict 只会悄然重新序列化配置。
            # 如果某个案例的字典结构与数据类的默认结构不同，重新序列化就可能改变其哈希值
            # （例如执行 None→0 规范化、丢弃未知键等）。
            # 因此只在确有需要的案例中
            # 覆盖 ``backtest_config``。
            if case_config.calendar in SESSION_ENFORCED_CALENDARS:
                apply_calendar_session_enforcement(runtime, case_config.calendar)
                # 重新序列化，使规范格式的 ``backtest_config`` 与运行时配置一致。
                # 将原始元数据合并回数据类的序列化结果，并以原始值为准，
                # 从而保留调用方提供的每个元数据键
                # （数据类通常采用固定的字段结构，
                # 会丢弃未知键）。
                original_metadata = dict(metadata)
                rebuilt = runtime.to_dict()
                rebuilt_metadata = dict(rebuilt.get("metadata") or {})
                rebuilt_metadata.update(original_metadata)
                rebuilt["metadata"] = rebuilt_metadata
                spec["backtest_config"] = rebuilt
            spec["_runtime_backtest_config"] = runtime
        return spec

    execution = deepcopy(strategy_spec.get("execution", {}))
    rebalance = {
        "mode": execution.get("mode", "engine"),
        "cadence": execution.get("cadence", case_config.cadence),
        "min_weight_change": float(
            execution["min_weight_change"]
            if "min_weight_change" in execution
            else getattr(case_config, "min_weight_change", 0.005)
        ),
        "min_trade_value": float(
            execution["min_trade_value"]
            if "min_trade_value" in execution
            else getattr(case_config, "min_trade_value", 100.0)
        ),
    }
    if "step" in execution:
        rebalance["step"] = int(execution["step"])
    strategy = {
        "signal": deepcopy(strategy_spec.get("signal", {})),
        "rebalance": rebalance,
    }
    if case_study == "sp500_options":
        strategy["signal"].setdefault("schedule_contract", SP500_OPTIONS_SCHEDULE_CONTRACT)
    if traded_universe is not None:
        strategy["signal"]["traded_universe"] = deepcopy(traded_universe)
    if "allocation" in strategy_spec:
        strategy["allocation"] = deepcopy(strategy_spec["allocation"])
    if "risk" in strategy_spec:
        strategy["risk"] = deepcopy(strategy_spec["risk"])

    resolved_config = build_resolved_backtest_config(
        case_study,
        case_config,
        strategy_spec,
        prices=prices,
        initial_cash=initial_cash,
    )
    resolved_config.metadata["prediction_hash"] = prediction_hash
    apply_calendar_session_enforcement(resolved_config, case_config.calendar)
    resolved_config_dict = resolved_config.to_dict()

    return {
        "version": 2,
        "chapter": strategy_spec.get("chapter"),
        "preset_id": f"{case_study}:base",
        "strategy": strategy,
        "backtest_config": resolved_config_dict,
        "_runtime_backtest_config": resolved_config,
    }


_COST_PASSTHROUGH_KEYS = (
    "model",
    "per_share",
    "minimum",
    "max_pct",
    "asset_spreads_source",
    "asset_spreads_column",
    "asset_spreads",
    "default_half_spread_usd",
    "spread_convention",
)

SP500_OPTIONS_SCHEDULE_CONTRACT = "last_available_session_per_iso_week_v1"


def _costs_block_from_case_config(
    case_config: CaseStudyBacktestConfig,
) -> dict[str, Any]:
    # 中文说明
    # 根据案例配置构建 strategy_spec.costs 块。
    #
    # 对于百分比模型（默认），以基点形式输出成本。对于
    # per_share_plus_spread 模型，传递 setup.yaml 中的完整成本配置，
    # 以便 build_resolved_backtest_config 选择相应的处理分支。
    """Build the strategy_spec.costs block from the case config.

    For the percentage model (default), emit the bps form. For the
    per_share_plus_spread model, forward the full costs schema from setup.yaml
    so build_resolved_backtest_config can dispatch.
    """
    raw_costs = getattr(case_config, "raw_costs", None) or {}
    cost_model = raw_costs.get("model", "percentage")
    if cost_model == "per_share_plus_spread":
        return {key: deepcopy(raw_costs[key]) for key in _COST_PASSTHROUGH_KEYS if key in raw_costs}
    return {
        "commission_bps": case_config.commission_bps,
        "slippage_bps": case_config.slippage_bps,
    }


def build_backtest_spec(
    case_study: str,
    case_config: CaseStudyBacktestConfig,
    *,
    prices: pl.DataFrame,
    prediction_hash: str,
    initial_cash: float,
    signal: dict[str, Any],
    allocation: dict[str, Any] | None = None,
    risk: dict[str, Any] | None = None,
    costs: dict[str, Any] | None = None,
    chapter: str | None = None,
    execution_mode: str | None = None,
    min_weight_change: float | None = None,
    min_trade_value: float | None = None,
    label: str | None = None,
    traded_universe: dict[str, Any] | None = None,
    prediction_age: dict[str, Any] | None = None,
) -> dict[str, Any]:
    # 如果案例按标签声明了决策频率，构建规格时就必须指定对应的标签。
    # 如果在这里默认使用案例级频率，规格就会落在错误的时间网格上，却仍会被当作正确规格登记。
    # 引入这个参数正是为了避免这种错误，因此缺少标签时会拒绝调用，
    # 不会回退到默认频率。未声明频率覆盖值的案例不受影响。
    if getattr(case_config, "cadence_by_label", None) and not label:
        raise ValueError(
            f"{case_study} declares decision.cadence_by_label "
            f"({sorted(case_config.cadence_by_label)}) so build_backtest_spec needs a non-empty "
            "label=; "
            "pass the label this spec is being built for."
        )
    # 对于调仓步长，同样拒绝缺少标签的调用，原因更为直接：下方代码只有在能根据标签确定步长时
    # 才会写入步长，而 `run_backtest` 会把已声明的步长写入它收到的任何规格。
    # 因此，在此处不传标签并非只是让规格落在错误的时间网格上，
    # 而是会使规格的哈希值对应一个从未有回测登记过的标识。如果调用方
    # 预先计算该哈希值来判断哪些回测可以跳过，就会查不到任何已登记的记录。
    # 在 us_firm_characteristics 上实测，2,276 条已登记的基线记录中，有 2,276 条
    # 未被 `11_backtest` 自身的跳过检查识别。
    if declares_rebalance_step(case_study) and not label:
        raise ValueError(
            f"{case_study} declares labels.rebalance_step, which is part of the backtest "
            "identity, so build_backtest_spec needs a non-empty label=; pass the label this "
            "spec is being built for. Without it the spec hashes to an identity no run "
            "registers."
        )
    resolved_signal = deepcopy(signal)
    if case_study == "sp500_options":
        resolved_signal.setdefault("schedule_contract", SP500_OPTIONS_SCHEDULE_CONTRACT)
    # 缩小范围后的回测所交易的标的集合来自 `traded_universe_declaration`。将它放入
    # 信号块，是因为整个信号块都参与哈希计算，这样范围的变化就能反映在
    # `backtest_hash` 中，无需在另一处同步维护。只有调用方作出声明时
    # 才写入该集合，与上文 `cadence` 和 `step` 遵循的规则一致。因此，全范围回测
    # 生成的规格与引入此参数之前逐字节一致，所有已登记的回测
    # 也都保留写入时的标识。
    if traded_universe is not None:
        resolved_signal["traded_universe"] = deepcopy(traded_universe)
    # 预测时龄上限来自 `prediction_age_declaration`，按相同条件写入同一个块，
    # 理由也相同：该上限会改变回测所用的数据，却不会改变
    # `prediction_hash`。因此，如果不写入上限，对同一组预测设定和不设定上限的回测
    # 就会得到相同的哈希值，后一次回测会取用前一次的结果。
    if prediction_age is not None:
        resolved_signal["prediction_age"] = deepcopy(prediction_age)

    strategy_spec: dict[str, Any] = {
        "signal": resolved_signal,
        "execution": {
            # 使用 `VECTORIZED_CASE_STUDIES`，避免重复维护同一集合。
            # 此前这里也显式列出了集合成员，而两份列表由不同的代码读取：
            # 这里的列表决定 `backtest_runner` 选择哪个执行分支，常量则决定
            # 四个风险管理笔记本中的 `IS_VECTORIZED`。如果只在其中一处添加案例，
            # 笔记本就会进入错误的分支，而且不会抛出异常。
            "mode": (
                execution_mode
                if execution_mode is not None
                else "vectorized"
                if case_study in VECTORIZED_CASE_STUDIES
                else "engine"
            ),
            "engine_preset": "realistic",
            # 如果案例按标签声明了频率，就使用对应标签的频率。如果调用方未传入标签，
            # 或标签没有对应的覆盖值，`cadence_for` 就返回案例的默认频率。因此，
            # 未作声明的案例所生成的规格与引入此参数之前逐字节一致。
            "cadence": case_config.cadence_for(label),
            # 步长与频率共同决定在哪些时间点交易，因此两者都应计入回测标识。
            # 只有案例声明了步长时才会写入，
            # 因此未声明步长的案例所生成的规格
            # 与引入该键之前逐字节一致，这与上文
            # `cadence_for` 遵循的规则相同。
            **(
                {"step": _step}
                if (_step := declared_rebalance_step(case_study, label)) is not None
                else {}
            ),
            "fill_timing": case_config.execution_delay.upper().replace(" ", "_"),
            "min_weight_change": (
                min_weight_change
                if min_weight_change is not None
                else getattr(case_config, "min_weight_change", 0.005)
            ),
            "min_trade_value": (
                min_trade_value
                if min_trade_value is not None
                else getattr(case_config, "min_trade_value", 100.0)
            ),
        },
        "costs": (
            deepcopy(costs) if costs is not None else _costs_block_from_case_config(case_config)
        ),
    }
    if chapter is not None:
        strategy_spec["chapter"] = chapter
    if allocation is not None:
        strategy_spec["allocation"] = deepcopy(allocation)
    if risk is not None:
        strategy_spec["risk"] = deepcopy(risk)
    return ensure_backtest_spec(
        case_study,
        case_config,
        strategy_spec,
        prices=prices,
        prediction_hash=prediction_hash,
        initial_cash=initial_cash,
    )


def clone_backtest_spec(spec: dict[str, Any]) -> dict[str, Any]:
    cloned = serializable_backtest_spec(spec)
    if is_backtest_spec(cloned):
        cloned["_runtime_backtest_config"] = EngineBacktestConfig.from_dict(
            cloned["backtest_config"]
        )
    return cloned


def set_backtest_costs_bps(
    spec: dict[str, Any],
    *,
    commission_bps: float,
    slippage_bps: float,
) -> dict[str, Any]:
    if not is_backtest_spec(spec):
        updated = deepcopy(spec)
        updated["costs"] = {
            "commission_bps": commission_bps,
            "slippage_bps": slippage_bps,
        }
        return updated

    updated = deepcopy(spec)
    bt_cfg = updated["backtest_config"]
    bt_cfg["commission"] = {
        "model": "percentage",
        "rate": commission_bps / 10_000.0,
    }
    bt_cfg["slippage"] = {
        "model": "percentage",
        "rate": slippage_bps / 10_000.0,
    }
    updated["_runtime_backtest_config"] = EngineBacktestConfig.from_dict(bt_cfg)
    return updated


def set_backtest_costs_per_share(
    spec: dict[str, Any],
    *,
    per_share: float,
    default_half_spread_usd: float,
    asset_spreads: dict[str, float] | None = None,
    spread_convention: str = "half_spread",
    minimum: float = 0.0,
) -> dict[str, Any]:
    # 中文说明
    # 修改规格，使用每股佣金 + 价差滑点。
    #
    # 将引擎的佣金模型和滑点模型从 `percentage` 分别切换为
    # `per_share` / `spread`。即使规格原本使用百分比模型，也可以安全调用，
    # 原有的费率字段会被替换。对于数据集支持这种计费方式的案例
    # （即有价格数据且按整数股确定头寸的案例），成本敏感性扫描
    # 使用此函数，在按基点计费的方案之外，也遍历
    # 每股佣金加价差的方案。
    #
    # `minimum` 是每笔订单的最低佣金，以美元计，默认值为
    # `0.0`（不设下限）。传入 `minimum=0.35` 即可与 `build_resolved_backtest_config`
    # 采用的 IBKR Pro 每笔订单最低佣金保持一致。
    """Mutate spec to use per-share commission + spread slippage.

    Switches the engine commission/slippage models from `percentage` to
    `per_share` / `spread`. Safe to call on a spec that originally used the
    percentage model — the previous rate fields are replaced. Used by the
    cost-sensitivity sweep to walk the per-share+spread regime alongside
    the bps regime for case studies whose dataset supports it (those with
    prices and integer-share semantics).

    `minimum` is the per-order commission floor in dollars and defaults to
    `0.0` (no floor). Pass `minimum=0.35` to match the IBKR Pro per-order
    floor used by `build_resolved_backtest_config`.
    """
    if not is_backtest_spec(spec):
        updated = deepcopy(spec)
        updated["costs"] = {
            "model": "per_share_plus_spread",
            "per_share": float(per_share),
            "default_half_spread_usd": float(default_half_spread_usd),
            "asset_spreads": dict(asset_spreads or {}),
            "spread_convention": spread_convention,
            "minimum": float(minimum),
        }
        return updated

    updated = deepcopy(spec)
    bt_cfg = updated["backtest_config"]
    bt_cfg["commission"] = {
        "model": "per_share",
        "rate": 0.0,
        "per_share": float(per_share),
        "minimum": float(minimum),
        "per_trade": 0.0,
    }
    bt_cfg["slippage"] = {
        "model": "spread",
        "rate": 0.0,
        "spread": float(default_half_spread_usd),
        "spread_convention": spread_convention,
    }
    if asset_spreads:
        bt_cfg["slippage"]["spread_by_asset"] = {str(k): float(v) for k, v in asset_spreads.items()}
    bt_cfg.setdefault("position_sizing", {})["share_type"] = "integer"
    updated["_runtime_backtest_config"] = EngineBacktestConfig.from_dict(bt_cfg)
    return updated


def strategy_view(spec: dict[str, Any]) -> dict[str, Any]:
    return spec["strategy"] if is_backtest_spec(spec) else spec


def cost_view(spec: dict[str, Any]) -> dict[str, Any]:
    if not is_backtest_spec(spec):
        return spec.get("costs", {})
    cfg = spec.get("backtest_config", {})
    commission = cfg.get("commission", {})
    slippage = cfg.get("slippage", {})
    return {
        "commission_bps": round(float(commission.get("rate", 0.0)) * 10_000.0, 10),
        "slippage_bps": round(float(slippage.get("rate", 0.0)) * 10_000.0, 10),
    }
