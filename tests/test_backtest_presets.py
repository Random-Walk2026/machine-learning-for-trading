from __future__ import annotations

from datetime import datetime

import polars as pl

from case_studies.utils.backtest_loaders import get_backtest_config, load_backtest_prices
from case_studies.utils.backtest_presets import (
    SP500_OPTIONS_SCHEDULE_CONTRACT,
    cost_view,
    ensure_backtest_spec,
    is_backtest_spec,
    load_backtest_preset,
    strategy_view,
)
from case_studies.utils.backtest_runner import normalize_prediction_columns
from case_studies.utils.registry.specs import backtest_hash_from_parts
from case_studies.utils.registry.store import _infer_stage


def test_etf_backtest_base_preset_exists() -> None:
    preset = load_backtest_preset("etfs")
    assert preset["calendar"]["calendar"] == "NYSE"
    assert preset["commission"]["rate"] == 0.0006
    assert preset["slippage"]["rate"] == 0.0004


def test_ensure_backtest_spec_builds_composite_spec() -> None:
    bt = get_backtest_config("etfs")
    prices = load_backtest_prices("etfs", max_symbols=2)
    legacy_spec = {
        "chapter": "ch18",
        "signal": {"method": "equal_weight_top_k", "top_k": 10, "long_short": False},
        "execution": {
            "mode": "engine",
            "engine_preset": "realistic",
            "cadence": bt.cadence,
            "fill_timing": bt.execution_delay.upper(),
        },
        "costs": {"commission_bps": 6.0, "slippage_bps": 4.0},
        "allocation": {"method": "risk_parity", "top_k": 10},
    }
    spec = ensure_backtest_spec(
        "etfs",
        bt,
        legacy_spec,
        prices=prices,
        prediction_hash="pred123",
        initial_cash=1_000_000.0,
    )

    assert is_backtest_spec(spec)
    assert spec["strategy"]["signal"]["method"] == "equal_weight_top_k"
    assert spec["strategy"]["allocation"]["method"] == "risk_parity"
    assert spec["strategy"]["rebalance"]["cadence"] == bt.cadence
    assert spec["backtest_config"]["commission"]["rate"] == 0.0006
    assert spec["backtest_config"]["slippage"]["rate"] == 0.0004
    assert spec["backtest_config"]["metadata"]["prediction_hash"] == "pred123"
    assert cost_view(spec) == {"commission_bps": 6.0, "slippage_bps": 4.0}


def test_backtest_hash_changes_with_resolved_config() -> None:
    bt = get_backtest_config("etfs")
    prices = load_backtest_prices("etfs", max_symbols=2)
    base = {
        "signal": {"method": "equal_weight_top_k", "top_k": 10, "long_short": False},
        "execution": {
            "mode": "engine",
            "engine_preset": "realistic",
            "cadence": bt.cadence,
            "fill_timing": bt.execution_delay.upper(),
        },
        "costs": {"commission_bps": 6.0, "slippage_bps": 4.0},
    }
    cheap = ensure_backtest_spec(
        "etfs",
        bt,
        base,
        prices=prices,
        prediction_hash="pred123",
        initial_cash=1_000_000.0,
    )
    expensive = ensure_backtest_spec(
        "etfs",
        bt,
        {**base, "costs": {"commission_bps": 10.0, "slippage_bps": 4.0}},
        prices=prices,
        prediction_hash="pred123",
        initial_cash=1_000_000.0,
    )

    assert backtest_hash_from_parts("pred123", cheap) != backtest_hash_from_parts(
        "pred123", expensive
    )


def test_stage_inference_supports_v2_specs() -> None:
    spec = {
        "version": 2,
        "chapter": "ch19",
        "strategy": {
            "signal": {"method": "equal_weight_top_k", "top_k": 10},
            "rebalance": {"mode": "engine", "cadence": "monthly_month_end"},
            "risk": {"name": "trailing", "position_rules": [{"type": "trailing_stop"}]},
        },
        "backtest_config": {"commission": {"rate": 0.0006}, "slippage": {"rate": 0.0004}},
    }
    assert _infer_stage(spec) == "risk_overlay"
    assert strategy_view(spec)["risk"]["name"] == "trailing"


def test_microstructure_preset_auto_loads_quote_columns() -> None:
    prices = load_backtest_prices("nasdaq100_microstructure", max_symbols=2)

    assert "bid_open" in prices.columns
    assert "ask_open" in prices.columns


def test_sp500_options_short_only_engine_spec_preserves_explicit_feed() -> None:
    bt = get_backtest_config("sp500_options")
    prices = load_backtest_prices("sp500_options", max_symbols=2)
    legacy_spec = {
        "chapter": "ch16",
        "signal": {
            "method": "score_weighted_top_k",
            "top_k": 10,
            "long_short": False,
            "direction": "short_only",
        },
        "execution": {
            "mode": "engine",
            "engine_preset": "realistic",
            "cadence": bt.cadence,
            "fill_timing": bt.execution_delay.upper(),
        },
        "costs": {"commission_bps": bt.commission_bps, "slippage_bps": bt.slippage_bps},
    }
    spec = ensure_backtest_spec(
        "sp500_options",
        bt,
        legacy_spec,
        prices=prices,
        prediction_hash="pred123",
        initial_cash=1_000_000.0,
    )

    cfg = spec["backtest_config"]
    assert spec["strategy"]["rebalance"]["mode"] == "engine"
    assert spec["strategy"]["signal"]["schedule_contract"] == SP500_OPTIONS_SCHEDULE_CONTRACT
    assert cfg["account"]["allow_short_selling"] is True
    assert cfg["execution"]["execution_price"] == "quote_side"
    assert cfg["execution"]["mark_price"] == "price"
    assert cfg["feed"]["price_col"] == "instr_mid"
    assert cfg["feed"]["bid_col"] == "instr_bid"
    assert cfg["feed"]["ask_col"] == "instr_ask"


def test_ensure_backtest_spec_pins_enforce_sessions_for_cme_calendar() -> None:
    # 中文说明
    # 使用 CME 交易日历的回测规格必须在构建时设置 enforce_sessions=True。
    #
    # 回归问题：如果不这样设置，ensure_backtest_spec 生成的运行时配置中 enforce_sessions=False，而 _run_engine 随后又会将其改为 True，导致制定执行计划时和引擎运行后的哈希值不一致（verify 会报告 "0/N in_registry"）。BacktestConfig.to_dict() 不会序列化 enforce_sessions；哈希计算通过规格中的 ``_runtime_backtest_config`` 纳入该值（canonical_json 使用 default=str 获取数据类的 repr 表示），因此真正影响哈希值的是运行时配置，这里验证的也正是它。
    #
    # 此处还验证 NYSE 投影分支不会触发重新序列化，从而保留原有的 ``backtest_config`` 字典及其元数据。
    """CME-calendar specs must set enforce_sessions=True at construction time.

    Regression: without this, ensure_backtest_spec emits a runtime with
    enforce_sessions=False, but _run_engine later mutates it to True, so the
    plan-time and post-engine hashes diverge (verify fires "0/N in_registry").
    BacktestConfig.to_dict() does NOT serialize enforce_sessions; the hash
    picks it up through ``_runtime_backtest_config`` in the spec (canonical_json
    uses default=str on the dataclass repr), so the runtime is the load-bearing
    surface and what we pin here.

    Also pins that the NYSE projection branch does NOT trip the re-serialize
    path — its original ``backtest_config`` dict and metadata are preserved.
    """
    bt_cme = get_backtest_config("cme_futures")
    prices_cme = load_backtest_prices("cme_futures", max_symbols=2)

    canonical_cme = {
        "version": 2,
        "chapter": "ch18",
        "strategy": {
            "signal": {"method": "equal_weight_top_k", "top_k": 5, "long_short": True},
            "rebalance": {"mode": "engine", "cadence": bt_cme.cadence},
        },
        "backtest_config": {
            "commission": {"rate": 0.0},
            "slippage": {"rate": 0.0},
            "metadata": {"chapter": "ch18", "extra": "preserved"},
        },
    }
    spec_cme = ensure_backtest_spec(
        "cme_futures",
        bt_cme,
        canonical_cme,
        prices=prices_cme,
        prediction_hash="pred_cme",
        initial_cash=1_000_000.0,
    )
    assert spec_cme["_runtime_backtest_config"].enforce_sessions is True
    # 重新序列化后必须保留调用方提供的元数据键。
    assert spec_cme["backtest_config"]["metadata"]["extra"] == "preserved"
    assert spec_cme["backtest_config"]["metadata"]["prediction_hash"] == "pred_cme"

    # NYSE 回测规格（etfs）不得触发投影时的重新序列化，
    # 原有的 backtest_config 字典应原样保留。
    bt_etf = get_backtest_config("etfs")
    prices_etf = load_backtest_prices("etfs", max_symbols=2)
    canonical_etf = {
        "version": 2,
        "chapter": "ch18",
        "strategy": {
            "signal": {"method": "equal_weight_top_k", "top_k": 10, "long_short": False},
            "rebalance": {"mode": "engine", "cadence": bt_etf.cadence},
        },
        "backtest_config": {
            "commission": {"rate": 0.0006},
            "slippage": {"rate": 0.0004},
            "metadata": {"chapter": "ch18", "extra": "preserved"},
        },
    }
    spec_etf = ensure_backtest_spec(
        "etfs",
        bt_etf,
        canonical_etf,
        prices=prices_etf,
        prediction_hash="pred_etf",
        initial_cash=1_000_000.0,
    )
    assert spec_etf["_runtime_backtest_config"].enforce_sessions is False
    # 原字典得以保留（没有重新序列化），
    # 其中的键与调用方传入的键完全一致。
    assert set(spec_etf["backtest_config"].keys()) == {"commission", "slippage", "metadata"}
    assert spec_etf["backtest_config"]["metadata"]["extra"] == "preserved"
    assert spec_etf["backtest_config"]["metadata"]["prediction_hash"] == "pred_etf"


def test_normalize_prediction_columns_maps_causal_and_legacy_fields() -> None:
    df = pl.DataFrame(
        {
            "timestamp": [datetime(2024, 1, 2)],
            "symbol": ["AAPL"],
            "fold": [0],
            "actual": [0.01],
            "prediction": [0.02],
        }
    )

    normalized = normalize_prediction_columns(df)

    assert "y_score" in normalized.columns
    assert "y_true" in normalized.columns
    assert "fold_id" in normalized.columns
    assert normalized["y_score"].to_list() == [0.02]
    assert normalized["y_true"].to_list() == [0.01]


def test_cost_sensitivity_on_a_risk_overlay_carrier_is_not_read_as_risk_overlay() -> None:
    # 中文说明
    # 即使基础策略带有风险叠加规则，ch18 的成本回测也仍归入成本阶段。
    #
    # 成本敏感性分析使用风险阶段胜出的策略，因此，只要回测先评估风险再评估成本，每条成本记录都会带有风险配置块。如果在读取显式的 ``chapter`` 标签前就根据该配置块推断阶段，恰恰是真正的成本敏感性回测无法归入 ``cost_sensitivity``。在 sp500_equity_option_analytics 上的实测结果是：以 ``trailing_5pct`` 为基础策略，在成本曲面上评估了 17 个点，全部 17 条记录都被登记为 ``risk_overlay``。标签表明调用方正在执行哪项分析，风险配置块只说明策略包含什么，因此应先读取标签。
    """A ch18 cost run keeps its stage when its carrier carries an overlay.

    Cost sensitivity runs on the winner of the risk stage, so once the backtest sequence
    puts risk before costs every cost row carries a risk block. Inferring from that block
    before reading the explicit ``chapter`` tag made ``cost_sensitivity`` unreachable for
    exactly the runs that are cost sensitivity: measured on sp500_equity_option_analytics, a
    17-point cost surface over a ``trailing_5pct`` carrier registered all 17 rows as
    ``risk_overlay``. The tag states what the caller is doing; the risk block only says what
    the strategy contains, so the tag is read first.
    """
    spec = {
        "version": 2,
        "chapter": "ch18",
        "strategy": {
            "signal": {"method": "equal_weight_top_k", "top_k": 5},
            "rebalance": {"mode": "engine", "cadence": "weekly_friday_close"},
            "allocation": {"method": "mvo_ledoit_wolf", "top_k": 5},
            "risk": {"name": "trailing_5pct", "position_rules": [{"type": "trailing_stop"}]},
        },
        "backtest_config": {"commission": {"rate": 0.0025}, "slippage": {"rate": 0.0025}},
    }
    assert _infer_stage(spec) == "cost_sensitivity"


def test_risk_overlay_without_a_cost_tag_is_still_a_risk_overlay() -> None:
    # 中文说明
    # 调整判断顺序后仍须能识别风险阶段：没有 ch18 标签时，仍归为 risk_overlay。
    """The reorder must not swallow the risk stage: no ch18 tag, still risk_overlay."""
    spec = {
        "version": 2,
        "chapter": "ch19",
        "strategy": {
            "signal": {"method": "equal_weight_top_k", "top_k": 5},
            "allocation": {"method": "mvo_ledoit_wolf", "top_k": 5},
            "risk": {"name": "trailing_5pct", "position_rules": [{"type": "trailing_stop"}]},
        },
        "backtest_config": {"commission": {"rate": 0.0006}, "slippage": {"rate": 0.0004}},
    }
    assert _infer_stage(spec) == "risk_overlay"
