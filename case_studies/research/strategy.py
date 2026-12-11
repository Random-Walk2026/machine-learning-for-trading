from __future__ import annotations

import json
import re
import sqlite3
from contextlib import closing
from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta
from typing import TYPE_CHECKING, Any, Literal

import polars as pl

from case_studies.utils.artifact_digest import value_digest
from case_studies.utils.backtest_loaders import (
    get_backtest_config,
    load_backtest_prices_for,
    load_contract_specs_from_yaml,
    load_futures_market_contract,
)
from case_studies.utils.backtest_presets import (
    build_backtest_spec,
    serializable_backtest_spec,
    strategy_view,
)
from case_studies.utils.backtest_runner import precompute_weights, run_backtest
from case_studies.utils.conformal import (
    CALIBRATION_VERSION,
    DEFAULT_ALPHA,
    HOLDOUT_CONFORMAL_EMBARGO_STEPS,
    ensure_conformal_calibration_identity,
)
from case_studies.utils.registry import backtest_hash_from_parts, canonical_json, compute_hash
from case_studies.utils.sweep_config import get_allocator_lookback

from .contracts import ExecutionTier
from .results import BacktestResult, PredictionResult, Result

if TYPE_CHECKING:
    from .decisions import DecisionArtifact
    from .workspace import Study


_MOMENT_ALLOCATORS = {"inverse_vol", "risk_parity", "hrp", "mvo", "mvo_ledoit_wolf"}


def _cadence_delta(value: str) -> timedelta:
    match = re.fullmatch(r"([1-9][0-9]*)(us|ms|s|m|h|d|w)", value.strip().lower())
    if match is None:
        raise ValueError(f"decision cadence must be a compact duration such as '8h', got {value!r}")
    amount = int(match.group(1))
    unit = match.group(2)
    keyword = {
        "us": "microseconds",
        "ms": "milliseconds",
        "s": "seconds",
        "m": "minutes",
        "h": "hours",
        "d": "days",
        "w": "weeks",
    }[unit]
    return timedelta(**{keyword: amount})


def _last_at_or_before(timestamps: pl.Series, moment: object) -> object | None:
    # 中文说明
    # 观测时间网格上某一时点正在生效的权重记录。
    """The weight row in force at a moment on the observation grid."""
    earlier = timestamps.filter(timestamps <= moment)
    return earlier[-1] if earlier.len() else None


def apply_state_transition_policy(
    weights: pl.DataFrame,
    *,
    policy: dict[str, str],
    cadence: str | None,
    price_keys: pl.DataFrame | None = None,
    timeline: pl.DataFrame | None = None,
) -> pl.DataFrame:
    # 中文说明
    # 保留目标权重，并让分折边界和时间断点处的状态重置能实际执行。
    #
    # `cadence` 描述的是制定策略时所依据的时间轴，也就是观测时间网格。对于决策产物，观测网格和权重表的时间戳一致，因此 `timeline` 默认采用权重表自身的时间戳。对于生成的权重，两者并不一致，因为 `precompute_weights` 只保留互不重叠的调仓时点。举例来说，如果声明的观测间隔为 8h，标签的 `rebalance_step` 为 3，权重就会每隔 24h 才有一行。若按权重表判断，每次正常调仓都会被误认为时间断点。在这种情况下，调用方应明确传入观测时间轴。
    """Preserve targets while making fold and temporal state resets executable.

    `cadence` describes the timeline the policy is written against - the observation grid, not
    the weight frame. For a decision artifact the two coincide, so `timeline` defaults to the
    weights' own timestamps. For generated weights they do not: `precompute_weights` thins to
    the non-overlapping rebalance schedule, so a label with `rebalance_step` 3 yields weights
    24h apart under a declared 8h cadence and every ordinary rebalance would read as a gap.
    Callers in that position pass the observation timeline explicitly.
    """
    required = {"symbol", "timestamp", "weight"}
    missing = required - set(weights.columns)
    if missing:
        raise ValueError(f"decision weights are missing columns: {sorted(missing)}")
    if weights.is_empty():
        return weights
    source = weights if timeline is None else timeline
    fold_column = "fold" if "fold" in source.columns else None
    timeline_columns = ["timestamp", *([fold_column] if fold_column else [])]
    timeline = source.select(*timeline_columns).unique().sort("timestamp")
    if fold_column and timeline.n_unique("timestamp") != timeline.height:
        raise ValueError("each decision timestamp must belong to exactly one fold")
    weight_timestamps = weights.get_column("timestamp").unique().sort()

    temporal_action = policy.get("temporal_gap", "continue")
    expected = None
    if temporal_action != "continue":
        if cadence is None:
            raise ValueError("non-continuing temporal-gap policy requires decision cadence")
        expected = _cadence_delta(cadence)

    transition_at: set[object] = set()
    flat_frames: list[pl.DataFrame] = []
    # 分折边界和时间断点可能落在网格以外的同一时刻。对于网格内的时刻，`transition_at` 会去重。若不做类似处理，插入空仓记录的路径就会把同一行追加两次，而 `_target_weights_by_timestamp` 会拒绝重复的 (symbol, timestamp) 组合，重置尚未执行，回测便已中止。
    flat_moments: set[object] = set()
    price_timestamps = (
        set(price_keys.get_column("timestamp").unique().to_list())
        if price_keys is not None
        else set()
    )
    weight_moments = set(weight_timestamps.to_list())

    def _flat_row_at(moment: object, carried_from: object) -> pl.DataFrame:
        return weights.filter(pl.col("timestamp") == carried_from).with_columns(
            pl.lit(moment).cast(weights.schema["timestamp"]).alias("timestamp"),
            pl.lit(0.0).cast(weights.schema["weight"]).alias("weight"),
        )

    def _mark(moment: object, *, previous_moment: object, reason: str) -> None:
        # 中文说明
        # 在声明指定的时刻标记重置。
        #
        # 若这一时刻落在权重网格上，只需标记对应记录。若没有落在网格上（例如权重表相对观测网格经过抽稀），则在那个准确时刻插入一条零权重记录，对此前实际持有的头寸执行清仓。如果将标记顺延到下一条权重记录，旧状态就会跨过边界，并且平仓与正常调仓会挤在同一根行情柱上，在风险敞口没有变化的情况下额外付出一轮往返交易成本。
        """Mark a declared reset at the moment it is declared for.

        If the moment is on the weight grid, marking the row is enough. If it is not - which
        happens whenever the weight frame is thinned relative to the observation grid - a
        zero-weight row is inserted at that exact moment, carrying the position that was in
        force. Snapping the mark forward to the next weight row instead would carry the old
        state across the boundary and then collapse the liquidation into an ordinary rebalance
        on the same bar, paying a round trip for no change in exposure.
        """
        if moment in weight_moments:
            transition_at.add(moment)
            return
        held_at = _last_at_or_before(weight_timestamps, previous_moment)
        if held_at is None or moment not in price_timestamps:
            raise ValueError(
                f"declared {reason} at {moment} cannot be represented on the weight grid"
            )
        if moment in flat_moments:
            return
        flat_moments.add(moment)
        flat_frames.append(_flat_row_at(moment, held_at))

    rows = timeline.iter_rows(named=True)
    previous = next(rows, None)
    for current in rows:
        assert previous is not None
        fold_changed = fold_column is not None and current[fold_column] != previous[fold_column]
        if fold_changed and policy.get("fold_boundary", "continue") != "continue":
            _mark(current["timestamp"], previous_moment=previous["timestamp"], reason="fold reset")
        if expected is not None and current["timestamp"] - previous["timestamp"] > expected:
            first_missing = previous["timestamp"] + expected
            held_at = _last_at_or_before(weight_timestamps, previous["timestamp"])
            if first_missing in price_timestamps and held_at is not None:
                if first_missing not in flat_moments:
                    flat_moments.add(first_missing)
                    flat_frames.append(_flat_row_at(first_missing, held_at))
            else:
                _mark(
                    current["timestamp"],
                    previous_moment=previous["timestamp"],
                    reason="temporal-gap reset",
                )
        previous = current
    transition_values = pl.Series(
        "_transition_timestamp",
        list(transition_at),
        dtype=weights.schema["timestamp"],
    )
    result = weights.with_columns(
        pl.col("timestamp").is_in(transition_values.implode()).alias("_state_transition")
    )
    if flat_frames:
        result = pl.concat(
            [
                result,
                *[
                    frame.with_columns(pl.lit(True).alias("_state_transition"))
                    for frame in flat_frames
                ],
            ]
        )
    return result.sort("timestamp", "symbol")


def _date_string(value: object) -> str:
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    raise TypeError(f"expected a date-like timestamp, got {type(value).__name__}")


def strategy_warmup_periods(strategy_spec: dict[str, Any]) -> int:
    strategy = strategy_spec.get("strategy", strategy_spec)
    allocation = strategy.get("allocation") or {}
    method = allocation.get("method")
    if method not in _MOMENT_ALLOCATORS:
        return 0
    key = "lookback" if method in {"mvo", "mvo_ledoit_wolf"} else "vol_window"
    value = allocation.get(key, allocation.get("lookback"))
    if value is None:
        raise ValueError(f"rolling allocator {method!r} has no resolved {key}")
    return int(value)


@dataclass(frozen=True)
class Strategy:
    study: Study
    prediction: PredictionResult
    signal: dict[str, Any]
    decision: DecisionArtifact | None = None
    allocation: dict[str, Any] | None = None
    risk: dict[str, Any] | None = None
    costs: dict[str, Any] | None = None
    chapter: str | None = None
    execution_mode: str | None = None
    min_weight_change: float | None = None
    min_trade_value: float | None = None

    def __post_init__(self) -> None:
        if self.prediction.study != self.study:
            raise ValueError("prediction belongs to another study")
        if not self.prediction.complete:
            raise ValueError("partial predictions cannot enter strategy execution")
        if self.decision is not None:
            if self.decision.study != self.study:
                raise ValueError("decision artifact belongs to another study")
            if tuple(self.decision.spec["prediction_hashes"]) != (self.prediction.hash,):
                raise ValueError("decision artifact must declare exactly the selected prediction")
        split = self.prediction.registry_record()["split"]
        if split not in {"validation", "holdout"}:
            raise ValueError(
                f"strategy execution requires validation or holdout predictions, got {split!r}"
            )

    @property
    def split(self) -> Literal["validation", "holdout"]:
        split = self.prediction.registry_record()["split"]
        if split not in {"validation", "holdout"}:
            raise ValueError(f"unsupported prediction split {split!r}")
        return split

    @classmethod
    def from_request(cls, study: Study, request: dict[str, Any]) -> Strategy:
        supported = {
            "prediction",
            "signal",
            "decision",
            "allocation",
            "risk",
            "costs",
            "chapter",
            "execution_mode",
            "min_weight_change",
            "min_trade_value",
        }
        unknown = set(request) - supported
        if unknown:
            raise ValueError(f"unsupported strategy request fields: {sorted(unknown)}")
        prediction = request.get("prediction")
        if not isinstance(prediction, PredictionResult):
            raise TypeError("strategy request requires one PredictionResult")
        decision = request.get("decision")
        if decision is not None:
            from .decisions import DecisionArtifact

            if not isinstance(decision, DecisionArtifact):
                raise TypeError("strategy request decision must be a DecisionArtifact")
        return cls(
            study=study,
            prediction=prediction,
            signal=deepcopy(request.get("signal") or {}),
            decision=decision,
            allocation=deepcopy(request.get("allocation")),
            risk=deepcopy(request.get("risk")),
            costs=deepcopy(request.get("costs")),
            chapter=request.get("chapter"),
            execution_mode=request.get("execution_mode"),
            min_weight_change=request.get("min_weight_change"),
            min_trade_value=request.get("min_trade_value"),
        )

    @property
    def label(self) -> str:
        return str(self.prediction.lineage()["training_spec"]["label"])

    def _resolved_allocation(self) -> dict[str, Any] | None:
        if self.allocation is None:
            return None
        allocation = deepcopy(self.allocation)
        method = allocation.get("method")
        if method in _MOMENT_ALLOCATORS:
            if method in {"mvo", "mvo_ledoit_wolf"}:
                if "lookback" not in allocation:
                    allocation["lookback"] = get_allocator_lookback(self.study.case_study)
            elif not any(key in allocation for key in ("vol_window", "lookback")):
                allocation["vol_window"] = get_allocator_lookback(self.study.case_study)
        return allocation

    def _warmup_periods(self) -> int:
        allocation = self._resolved_allocation()
        return strategy_warmup_periods({"allocation": allocation}) if allocation else 0

    def _engine_prices(
        self,
        prices: pl.DataFrame,
        *,
        reader_supplied: bool,
    ) -> pl.DataFrame:
        if self.study.case_study != "cme_futures":
            return prices
        if "product" in prices.columns and "symbol" in prices.columns:
            raise ValueError("CME prices cannot contain both product and symbol")
        if "product" in prices.columns:
            return prices.rename({"product": "symbol"})
        if reader_supplied or "symbol" not in prices.columns:
            raise ValueError("CME prices require the canonical product entity key")
        return prices

    def resolve(self, *, prices: pl.DataFrame | None = None) -> dict[str, Any]:
        self.study.activate(ExecutionTier(self.prediction.execution_tier))
        if self.split == "holdout" and prices is not None:
            raise ValueError("holdout strategy must load canonical holdout prices")
        case_config = get_backtest_config(self.study.case_study)
        reader_supplied = prices is not None
        resolved_prices = prices
        if not reader_supplied:
            resolved_prices = load_backtest_prices_for(
                self.study.case_study,
                self.label,
                split=self.split,
                warmup_periods=self._warmup_periods(),
            )
        assert resolved_prices is not None
        resolved_prices = self._engine_prices(
            resolved_prices,
            reader_supplied=reader_supplied,
        )
        contract_specs = (
            load_contract_specs_from_yaml() if self.study.case_study == "cme_futures" else None
        )
        return self._build_spec(resolved_prices, case_config, contract_specs)

    def _build_spec(self, prices, case_config, contract_specs) -> dict[str, Any]:
        spec = build_backtest_spec(
            self.study.case_study,
            case_config,
            prices=prices,
            prediction_hash=self.prediction.hash,
            initial_cash=case_config.initial_cash,
            signal=self.signal,
            allocation=self._resolved_allocation(),
            risk=self.risk,
            costs=self.costs,
            chapter=self.chapter,
            execution_mode=self.execution_mode,
            min_weight_change=self.min_weight_change,
            min_trade_value=self.min_trade_value,
            label=self.label,
        )
        spec["identity_version"] = 2
        spec["execution_tier"] = self.prediction.execution_tier
        spec["input_identity"] = {"prices": value_digest(prices)}
        if self.study.case_study == "sp500_options" and self.label == "ret_to_expiry":
            from case_studies.sp500_options._htm_backtest import (
                option_accounting_parameters,
                option_data_paths,
                option_source_identity,
            )

            if self.risk is not None:
                raise ValueError("the specialized option path does not support risk overlays")
            if self.costs is not None:
                raise ValueError(
                    "option cost variants use signal.option_spread_fraction; generic costs are unsupported"
                )

            labels_dir, raw_options_dir = option_data_paths()
            option_inputs = option_source_identity(labels_dir, raw_options_dir)
            spec["input_identity"]["option_contract_returns"] = option_inputs["contract_returns"]
            spec["input_identity"]["option_lifecycle"] = compute_hash(
                canonical_json(option_inputs["raw_lifecycle"])
            )
            accounting = option_accounting_parameters(self.signal)
            if (
                self.decision is not None
                and self.decision.kind == "short_straddles"
                and accounting["exit_at_max_days"] is not None
            ):
                raise ValueError("hold-to-expiry decisions cannot declare an earlier option exit")
            spec["options_market"] = {
                "decision_timestamp": "feature_session_close",
                "entry": "next_session_close",
                "position": "short_atm_call_and_put",
                "marking": "paired_daily_midpoint",
                "settlement": accounting["settlement"],
                "hedge": "retained_underlying_delta_with_threshold",
            }
            spec["options_accounting"] = accounting
        if self.study.case_study == "crypto_perps_funding":
            funding_rates = self._funding_rates(prices)
            assert funding_rates is not None
            spec["input_identity"]["funding_rates"] = value_digest(funding_rates)
            spec["economic_cashflows"] = {"funding": "position_signed_before_same_timestamp_fills"}
        if self.decision is not None:
            spec["decision_artifact"] = {
                "hash": self.decision.hash,
                "kind": self.decision.kind,
                "decision_keys": self.decision.spec["decision_keys"],
                "parameters": self.decision.spec["parameters"],
                "artifact_digest": self.decision.spec["artifact_digest"],
                "canonical": self.decision.canonical,
                "source_identity": self.decision.spec["source_identity"],
                "state_transition_policy": self.decision.spec["state_transition_policy"],
            }
            if self.decision.kind == "short_straddles":
                spec["decision_artifact"]["decision_keys"] = self.decision.spec["decision_keys"]
                spec["decision_artifact"]["parameters"] = self.decision.spec["parameters"]
            decision_weights = self._decision_weights(prices)
            assert decision_weights is not None
            spec["backtest_config"]["account"]["allow_short_selling"] = bool(
                decision_weights.filter(pl.col("weight") < 0).height
            )
        if contract_specs is not None:
            serialized = {
                symbol: asdict(contract_spec) for symbol, contract_spec in contract_specs.items()
            }
            spec["input_identity"]["contract_specs"] = compute_hash(canonical_json(serialized))
            products = prices.get_column("symbol").unique().sort().to_list()
            futures_market = load_futures_market_contract(products)
            spec["input_identity"]["futures_market"] = compute_hash(canonical_json(futures_market))
            spec["futures_market"] = futures_market
            spec["entity_contract"] = {
                "reader_key": "product",
                "engine_key": "symbol",
                "mapping": "one_to_one_at_backtest_boundary",
            }
        return ensure_conformal_calibration_identity(spec)

    def _require_validation_calibrated_widths(self, spec: dict[str, Any]) -> None:
        # 中文说明
        # 如果共形方法在留出集上使用的区间宽度没有用验证集残差校准，就拒绝运行。
        #
        # 共形配置方法依据区间宽度确定仓位，而宽度取决于当初用于校准的残差分位数。用留出集自身的残差校准，相当于用正在接受评估的结果来定仓。这恰恰是留出集必须避免的情况。
        #
        # 不能只看产物是否缺失，因为缺失时不会自然地安全退出。如果找不到文件，``load_conformal_widths`` 会根据传给它的预测集合自动生成宽度。因此，尚未写入宽度的留出集会悄然用自身数据校准。``compute_holdout_conformal_widths`` 在写出的记录上标记 ``fold_id = -1``。这是区分“取自验证集残差”和“取自留出集自己的残差”的唯一标记，所以要检查这个标记，而不能仅检查文件是否存在。
        """Refuse a conformal holdout whose widths were not calibrated on validation residuals.

        A conformal allocator sizes by an interval width, and a width is a quantile of the
        residuals it was calibrated on. Calibrating it on the holdout's own residuals sizes
        positions using the outcome being evaluated, which is the one thing the holdout has to
        be free of.

        The check is needed because the absence of the artifact is not a safe state:
        ``load_conformal_widths`` auto-generates from the prediction set it is asked about when
        the file is missing, so an unwritten holdout would silently self-calibrate rather than
        fail. ``compute_holdout_conformal_widths`` stamps ``fold_id = -1`` on what it writes, and
        that is the only marker distinguishing widths taken from validation residuals from widths
        taken from the holdout's own - so it is what is checked, rather than mere existence.
        """
        if self.split != "holdout":
            return
        allocation = spec.get("strategy", {}).get("allocation") or {}
        if allocation.get("method") != "conformal_weighted":
            return
        widths_path = (
            self.study.root
            / "run_log"
            / "predictions"
            / self.prediction.hash
            / "conformal_widths.parquet"
        )
        if not widths_path.is_file():
            raise ValueError(
                f"conformal holdout {self.prediction.hash} has no widths artifact. Call "
                "case_studies.utils.conformal.compute_holdout_conformal_widths with the "
                "validation prediction hash before running the backtest; letting the allocator "
                "load them would calibrate on the holdout's own residuals."
            )
        widths = pl.read_parquet(widths_path)
        # 同一产物可能保存多个 alpha 的结果，因为 `_write_widths` 会合并记录。重新计算某个 alpha 时，其他 alpha 的结果仍保留。配置方法只使用规格中指定的 alpha，因此只有这个 alpha 的数据来源关系到本次运行。若对所有 alpha 一起检查，可能因为其他 alpha 的记录较旧而拒绝一次正确的重算。还有更要紧的一面：只针对一个 alpha 做检查，却检查了根本不会被读取的那些行，也可能错误地报告通过。
        alpha = float(allocation.get("alpha", DEFAULT_ALPHA))
        if "alpha" in widths.columns:
            widths = widths.filter(pl.col("alpha") == alpha)
            if widths.is_empty():
                raise ValueError(
                    f"conformal holdout {self.prediction.hash} carries no widths at the alpha "
                    f"this allocation asks for ({alpha}). Recompute with "
                    "compute_holdout_conformal_widths at this alpha."
                )
        folds = set(widths.get_column("fold_id").unique().to_list())
        if folds != {-1}:
            raise ValueError(
                f"conformal holdout {self.prediction.hash} carries widths with fold_id "
                f"{sorted(folds)}, which means they were calibrated on the holdout's own "
                "residuals rather than on validation. Recompute with "
                "compute_holdout_conformal_widths."
            )
        # 校准必须使用**当前版本**，仅有版本记录还不够。单看 `fold_id` 并不充分。如果产物中没有当前版本的记录，`load_conformal_widths` 会重新生成，而它调用的 `compute_conformal_widths` 又会用收到的预测集合自行校准。于是，旧版本下标有 `fold_id = -1` 的宽度可以通过这里的分折检查，却在运行时悄然被换成用留出集校准的宽度。检查版本才能堵住这个缺口。
        versions = (
            set(widths.get_column("calibration_version").unique().to_list())
            if "calibration_version" in widths.columns
            else set()
        )
        if versions != {CALIBRATION_VERSION}:
            raise ValueError(
                f"conformal holdout {self.prediction.hash} carries widths at calibration "
                f"version(s) {sorted(versions) or 'none'}, not {CALIBRATION_VERSION!r}. The "
                "allocator's loader would regenerate them from the holdout's own residuals "
                "rather than refuse. Recompute with compute_holdout_conformal_widths."
            )
        # 任何使用验证集校准的宽度文件都满足 `fold_id = -1` 且版本为当前版本。这两个条件合在一起也只能回答“是否取自验证集”，不能回答“取自哪份验证集预测”。后一个问题才决定留出集定仓时用的区间是否属于正在评估的模型。`compute_holdout_conformal_widths` 接收 `val_prediction_hash` 和 `embargo_steps`，如今也把两者都写入，因此可以直接从产物查证。
        for column in ("calibration_source", "calibration_embargo_steps"):
            if column not in widths.columns:
                raise ValueError(
                    f"conformal holdout {self.prediction.hash} carries widths with no "
                    f"{column!r} column, so which validation prediction calibrated them "
                    "cannot be established from the artifact. Recompute with "
                    "compute_holdout_conformal_widths, which stamps it."
                )
        sources = set(widths.get_column("calibration_source").unique().to_list())
        if len(sources) != 1 or None in sources:
            raise ValueError(
                f"conformal holdout {self.prediction.hash} carries widths calibrated from "
                f"{sorted(source for source in sources if source)} - one artifact, several "
                "sources, so no single validation prediction sized these positions"
            )
        source = sources.pop()
        # 下方的配置检查回答的是“是否为同一模型”。本配置产生的留出集预测也会给出肯定答案。如果只看配置，只需把留出集自身的哈希当作 `val_prediction_hash` 传入，就能让产物用待评估结果自我校准，恰好绕过这道检查要防范的问题。区分两者的是数据划分，所以先读取预测属于哪一部分，再比较配置。
        source_split = self._prediction_split(source)
        if source_split is None:
            raise ValueError(
                f"conformal holdout {self.prediction.hash} names {source} as its calibration "
                "source, and this registry holds no such prediction set. The widths came from "
                "somewhere this study cannot account for."
            )
        if source_split != "validation":
            raise ValueError(
                f"conformal holdout {self.prediction.hash} was sized by widths calibrated on "
                f"prediction set {source}, which is a {source_split!r} split, not validation. "
                "A width is a quantile of residuals, so calibrating on anything but validation "
                "sizes these positions using an outcome the holdout is meant to be free of. "
                "Recompute with compute_holdout_conformal_widths against this configuration's "
                "validation prediction."
            )
        expected = self._calibration_source_configuration()
        observed = self._prediction_configuration(source)
        if observed is None:
            raise ValueError(
                f"conformal holdout {self.prediction.hash} names validation prediction "
                f"{source} as its calibration source, and this registry holds no such "
                "prediction set. The widths came from somewhere this study cannot account for."
            )
        if expected is not None and observed != expected:
            raise ValueError(
                f"conformal holdout {self.prediction.hash} was sized by widths calibrated on "
                f"validation prediction {source}, which is a different configuration:\n"
                f"  widths calibrated on: {observed}\n"
                f"  this holdout is:      {expected}\n"
                "A width is a quantile of one model's residuals, so another model's spreads the "
                "wrong interval over these positions. Recompute with "
                "compute_holdout_conformal_widths against this configuration's own validation "
                "prediction."
            )
        embargoes = set(widths.get_column("calibration_embargo_steps").unique().to_list())
        if len(embargoes) != 1 or None in embargoes:
            raise ValueError(
                f"conformal holdout {self.prediction.hash} carries widths under embargoes "
                f"{sorted(steps for steps in embargoes if steps is not None)}; the embargo "
                "decides how much of the calibration set can see the holdout window, so one "
                "artifact cannot hold two"
            )
        # 所有记录使用了同一个隔离期，并不代表这一隔离期就正确。`compute_holdout_conformal_widths` 使用调用方给出的值，也接受零。因此，哪怕记录中只有一个隔离期取值，只要最后的校准残差与留出窗口有重叠，宽度就会泄漏信息。每个案例、每个标签经核定的隔离期取决于该标签的预测跨度，应以这个值为准做比较。
        observed_embargo = int(embargoes.pop())
        label = self._prediction_label(self.prediction.hash)
        declared_embargo = (
            HOLDOUT_CONFORMAL_EMBARGO_STEPS.get(f"{self.study.case_study}/{label}")
            if label is not None
            else None
        )
        if declared_embargo is None:
            raise ValueError(
                f"conformal holdout {self.prediction.hash} carries an embargo of "
                f"{observed_embargo} step(s), and no reviewed embargo is declared for "
                f"{self.study.case_study}/{label} to check it against. Add a reviewed value to "
                "HOLDOUT_CONFORMAL_EMBARGO_STEPS; an unchecked embargo cannot be shown to keep "
                "the calibration residuals clear of the holdout window."
            )
        if observed_embargo != int(declared_embargo):
            raise ValueError(
                f"conformal holdout {self.prediction.hash} was sized by widths calibrated under "
                f"an embargo of {observed_embargo} step(s), but {self.study.case_study}/{label} "
                f"declares {int(declared_embargo)}. The embargo drops the trailing validation "
                "observations whose label horizon reaches into the holdout window, so a shorter "
                "one calibrates on residuals that already saw it. Recompute with "
                "compute_holdout_conformal_widths at the declared embargo."
            )

    def _prediction_configuration(self, prediction_hash: str) -> str | None:
        # 中文说明
        # 查明生成某一预测集时实际拟合的配置。如果本注册库中没有这份预测集，则返回 None。
        #
        # 这里不能用训练哈希。留出集预测来自为留出窗口重新拟合的模型，所以不可能与用于校准的验证集预测具有相同的训练哈希。应匹配的是配置，即在不同窗口上拟合相同标签、相同模型族、相同名称的配置和相同的模型定义。
        #
        # 仅凭 `label`、`family` 和 `config_name` 仍不足以区分模型。两个不同模型可能三个字段都相同。例如，``tests/test_research_flow.py`` 中的测试样例在 ``linear`` 族下登记了 Ridge 和 Lasso，两者都没有配置名称。只检查这三个字段时，程序竟允许将 Lasso 的宽度用于 Ridge 的留出集。因此，模型定义块也要纳入比较。
        #
        # 检查点同样属于模型选择的对象，也必须一并比较。提升模型可以在每次迭代后发布一份预测集；例如，``us_firm_characteristics`` 为 ``gbm/leaves_63_mse/fwd_ret_1m`` 保存了十份预测集。它们共用一个配置名称，却对应十个不同的模型。留出集重新拟合会记录使用的检查点，因此校准用的预测也必须来自同一检查点。
        #
        # 规格中依赖窗口的部分应排除。两边的 ``cv`` 依照设计就会不同。如果案例为留出集所在的分折重新拟合 ``model_based`` 特征，两边的 ``feature_artifacts`` 也会不同。随窗口变化的是产物的标识，配置本身并没有改变。
        """What a prediction set was fitted as, or None if this registry does not hold it.

        Not the training hash: a holdout prediction is a refit to the holdout window, so it never
        shares one with the validation prediction that calibrates it. What has to match is the
        configuration - the same label, the same family, the same named config, the same model
        definition - fitted on a different window.

        `label`, `family` and `config_name` alone are not enough, because two different models can
        share all three: the fixture in ``tests/test_research_flow.py`` registers a Ridge and a
        Lasso under family ``linear`` with no config name, and a check on the three columns
        admitted the Lasso's widths for the Ridge's holdout. So the model block goes in too.

        The checkpoint goes in for the same reason it is part of what selection chooses. A
        boosted model publishes a prediction set per iteration - ``us_firm_characteristics``
        carries ten for ``gbm/leaves_63_mse/fwd_ret_1m`` - and they are ten different models with
        one config name. Its holdout refit records the checkpoint it was taken at, so the
        calibrating prediction has to be at the same one.

        The window-dependent parts of the spec stay out. ``cv`` differs by construction, and a
        case study that refits ``model_based`` features for the holdout fold carries different
        ``feature_artifacts`` on either side - the artifact identity moves with the window while
        the configuration does not.
        """
        registry = self.study.root / "run_log" / "registry.db"
        if not registry.is_file():
            return None
        with closing(sqlite3.connect(f"file:{registry}?mode=ro", uri=True)) as db:
            row = db.execute(
                """
                SELECT t.label, t.family, t.config_name, t.spec_json,
                       p.checkpoint_kind, p.checkpoint_value
                FROM prediction_sets p
                JOIN training_runs t ON t.training_hash = p.training_hash
                WHERE p.prediction_hash = ?
                """,
                (prediction_hash,),
            ).fetchone()
        if row is None:
            return None
        label, family, config_name, spec_json, checkpoint_kind, checkpoint_value = row
        try:
            model = (json.loads(spec_json) if spec_json else {}).get("model")
        except (TypeError, ValueError):
            model = None
        return canonical_json(
            {
                "label": label,
                "family": family,
                "config_name": config_name,
                "model": model,
                "checkpoint_kind": checkpoint_kind,
                "checkpoint_value": checkpoint_value,
            }
        )

    def _calibration_source_configuration(self) -> str | None:
        # 中文说明
        # 用于校准的验证集预测所必须匹配的配置。
        """The configuration the calibrating validation prediction has to share."""
        return self._prediction_configuration(self.prediction.hash)

    def _prediction_column(self, prediction_hash: str, sql: str) -> str | None:
        # 中文说明
        # 查询某预测集的一项标量属性。如果本注册库没有这份预测集，则返回 None。
        """One scalar about a prediction set, or None if this registry does not hold it."""
        registry = self.study.root / "run_log" / "registry.db"
        if not registry.is_file():
            return None
        with closing(sqlite3.connect(f"file:{registry}?mode=ro", uri=True)) as db:
            row = db.execute(sql, (prediction_hash,)).fetchone()
        return None if row is None or row[0] is None else str(row[0])

    def _prediction_split(self, prediction_hash: str) -> str | None:
        # 中文说明
        # 确定这份预测集是基于哪一部分数据生成的。
        """Which split a prediction set was produced on."""
        return self._prediction_column(
            prediction_hash,
            "SELECT split FROM prediction_sets WHERE prediction_hash = ?",
        )

    def _prediction_label(self, prediction_hash: str) -> str | None:
        # 中文说明
        # 生成这份预测集时，拟合的是哪个标签。
        """The label a prediction set was fitted against."""
        return self._prediction_column(
            prediction_hash,
            """
            SELECT t.label
            FROM prediction_sets p
            JOIN training_runs t ON t.training_hash = p.training_hash
            WHERE p.prediction_hash = ?
            """,
        )

    def _funding_rates(self, prices: pl.DataFrame) -> pl.DataFrame | None:
        if self.study.case_study != "crypto_perps_funding":
            return None
        # 只保留一套实现，防止按自身价格窗口取数的留出集运行偏离与它作比较的验证集运行。
        # from the validation runs it is compared against.
        from case_studies.crypto_perps_funding.funding_data import funding_rates_for_prices

        return funding_rates_for_prices(prices)

    def _decision_weights(self, prices: pl.DataFrame) -> pl.DataFrame | None:
        if self.decision is None:
            return None
        decisions = self.decision.load()
        decision_keys = tuple(self.decision.spec.get("decision_keys") or ())
        if len(decision_keys) != 2 or decision_keys[1] != "timestamp":
            raise ValueError("decision artifact has an invalid key contract")
        entity_key = decision_keys[0]
        if entity_key not in {"symbol", "product"}:
            raise ValueError(f"unsupported decision entity key {entity_key!r}")
        if self.study.case_study == "cme_futures" and entity_key != "product":
            raise ValueError("CME futures decisions require the canonical product entity key")
        if self.study.case_study != "cme_futures" and entity_key != "symbol":
            raise ValueError(
                f"{self.study.case_study} decisions require the canonical symbol entity key"
            )
        fold_columns = [column for column in ("fold", "fold_id") if column in decisions.columns]
        if len(fold_columns) > 1:
            raise ValueError("decision artifact cannot contain both fold and fold_id")
        fold_column = fold_columns[0] if fold_columns else None
        selected_fold = [fold_column] if fold_column else []
        if self.decision.kind == "target_weights":
            weights = decisions.select(entity_key, "timestamp", "weight", *selected_fold)
        elif self.decision.kind == "target_positions":
            weights = decisions.select(
                entity_key, "timestamp", "position", *selected_fold
            ).with_columns(pl.col("position").abs().sum().over("timestamp").alias("gross"))
            weights = weights.with_columns(
                pl.when(pl.col("gross") > 0)
                .then(pl.col("position") / pl.col("gross"))
                .otherwise(0.0)
                .alias("weight")
            ).select(entity_key, "timestamp", "weight", *selected_fold)
        elif self.decision.kind == "short_straddles":
            if self.study.case_study != "sp500_options" or self.label != "ret_to_expiry":
                raise ValueError("short-straddle decisions require sp500_options and ret_to_expiry")
            parameters = self.decision.spec.get("parameters") or {}
            expected = {
                "decision_cadence": "weekly_friday",
                "entry_policy": "next_session_close",
                "exit_policy": "hold_to_expiry",
                "settlement_policy": "cash_intrinsic_at_expiration",
                "hedge_policy": "retained_underlying_delta_with_threshold",
            }
            mismatched = {
                key: (parameters.get(key), value)
                for key, value in expected.items()
                if parameters.get(key) != value
            }
            if mismatched:
                raise ValueError(f"short-straddle decision parameters are invalid: {mismatched}")
            weights = decisions
        else:
            raise ValueError("canonical backtesting does not support order decision artifacts")
        if entity_key == "product":
            weights = weights.rename({"product": "symbol"})
        if fold_column == "fold_id":
            weights = weights.rename({"fold_id": "fold"})
        price_keys = prices.select("symbol", "timestamp").unique()
        weights = weights.with_columns(
            pl.col("symbol").cast(price_keys.schema["symbol"]),
            pl.col("timestamp").cast(price_keys.schema["timestamp"]),
        )
        policy = self.decision.spec.get("state_transition_policy")
        if policy is not None:
            weights = apply_state_transition_policy(
                weights,
                policy=policy,
                cadence=self.decision.spec.get("parameters", {}).get("cadence"),
                price_keys=price_keys,
            )
        missing = weights.join(price_keys, on=["symbol", "timestamp"], how="anti")
        if not missing.is_empty():
            raise ValueError("decision artifact contains keys outside the backtest price grid")
        if self.decision.kind == "short_straddles":
            return weights.sort("timestamp", "symbol")
        selected = ["symbol", "timestamp", "weight"]
        if "_state_transition" in weights.columns:
            selected.append("_state_transition")
        return weights.select(*selected)

    def _risk_state_weights(
        self,
        predictions: pl.DataFrame,
        prices: pl.DataFrame,
        strategy_spec: dict[str, Any],
    ) -> pl.DataFrame | None:
        risk = strategy_view(strategy_spec).get("risk") or {}
        policy = risk.get("state_transition_policy")
        if policy is None or self.decision is not None:
            return None
        if not isinstance(policy, dict):
            raise TypeError("risk state-transition policy must be a mapping")
        from .decisions import StateTransitionPolicy

        policy = asdict(StateTransitionPolicy(**policy))
        cadence = risk.get("state_transition_cadence")
        if cadence is None:
            raise ValueError("risk state-transition policy requires an explicit cadence")
        weights = precompute_weights(
            predictions,
            strategy_spec,
            prices,
            label=self.label,
            case_study=self.study.case_study,
            prediction_hash=self.prediction.hash,
        )
        fold_columns = [column for column in ("fold", "fold_id") if column in predictions.columns]
        if len(fold_columns) != 1:
            raise ValueError("stateful strategy predictions require exactly one fold column")
        fold_map = predictions.select("timestamp", fold_columns[0]).unique()
        if fold_map.get_column("timestamp").n_unique() != fold_map.height:
            raise ValueError("each stateful strategy timestamp must belong to exactly one fold")
        if fold_columns[0] == "fold_id":
            fold_map = fold_map.rename({"fold_id": "fold"})
        fold_map = fold_map.with_columns(pl.col("timestamp").cast(weights.schema["timestamp"]))
        weights = weights.join(fold_map, on="timestamp", how="left", validate="m:1")
        if weights.get_column("fold").null_count():
            raise ValueError("stateful strategy weights contain timestamps without a fold")
        return apply_state_transition_policy(
            weights,
            policy=policy,
            cadence=str(cadence),
            price_keys=prices.select("symbol", "timestamp")
            .unique()
            .with_columns(pl.col("timestamp").cast(weights.schema["timestamp"])),
            # 声明的时间间隔描述的是观测网格。precompute_weights 仅保留调仓时点，因此标签的 rebalance_step > 1 时，权重表的时间分辨率低于观测网格。如果按权重表判断，每一次正常调仓都会被误认为时间断点。
            timeline=fold_map.sort("timestamp"),
        )

    def identity(self, *, prices: pl.DataFrame | None = None) -> str:
        spec = self.resolve(prices=prices)
        return backtest_hash_from_parts(self.prediction.hash, spec, identity_version=2)

    def _require_lifecycle_covers_decision(self, option_lifecycle: pl.DataFrame) -> None:
        # 中文说明
        # 如果预加载的生命周期数据未涵盖这项决策持有的全部合约，就拒绝使用。
        #
        # 数据表的来源可以信赖，因为它按本次回测标识中记录的文件摘要查找，确实出自那些文件。但这并不保证覆盖范围。预加载时针对的是某一轮运行中各项决策所需合约的并集。如果请求中的决策超出该并集，程序只会为覆盖到的合约定价，其余合约就会被悄然丢弃。
        """Refuse a primed lifecycle that does not span the contracts this decision holds.

        The frame is trustworthy by construction - it is looked up by the digest of the files
        this backtest's identity records, so it is the one those files produce. What is not
        guaranteed is coverage: it was loaded for the union of a run's decisions, and a request
        whose decision reaches outside that union would price the contracts it does cover and
        silently drop the rest.
        """
        if self.decision is None:
            return
        decisions = self.decision.load()
        keys = ["symbol", "strike", "expiration"]
        if not set(keys) <= set(decisions.columns):
            return
        wanted = decisions.select(keys).unique()
        missing = wanted.join(option_lifecycle.select(keys).unique(), on=keys, how="anti")
        if not missing.is_empty():
            raise ValueError(
                f"the primed option lifecycle is missing {missing.height} of "
                f"{wanted.height} contracts this decision holds "
                f"(first: {missing.head(3).to_dicts()})"
            )

    def run(self, *, prices: pl.DataFrame | None = None) -> BacktestResult:
        # 中文说明
        # 执行本策略并登记结果。
        #
        # 如果要针对同一组决策处理多个期权请求，调用方先通过 :func:`case_studies.sp500_options._htm_backtest.prime_option_lifecycle` 预加载共享的期权生命周期数据。本方法按其自身标识中记录的摘要查找该表，因此用来定价的一定是所声明文件生成的数据。接口不提供可供传入另一张数据表的参数。
        """Execute this strategy and register the result.

        A caller running many option requests over one decision set primes the shared option
        lifecycle first, with
        :func:`case_studies.sp500_options._htm_backtest.prime_option_lifecycle`. This method
        looks that frame up by the digest its own identity records, so the frame it prices with
        is always the one the declared files produce; there is no frame parameter to pass a
        different one through.
        """
        self.study.require_writable()
        if self.split == "holdout" and prices is not None:
            raise ValueError("locked holdout strategy must load canonical holdout prices")
        predictions = self.prediction.load()
        reader_supplied = prices is not None
        resolved_prices = prices
        self.study.activate(ExecutionTier(self.prediction.execution_tier))
        if not reader_supplied:
            resolved_prices = load_backtest_prices_for(
                self.study.case_study,
                self.label,
                split=self.split,
                warmup_periods=self._warmup_periods(),
            )
        assert resolved_prices is not None
        resolved_prices = self._engine_prices(
            resolved_prices,
            reader_supplied=reader_supplied,
        )
        contract_specs = (
            load_contract_specs_from_yaml() if self.study.case_study == "cme_futures" else None
        )
        case_config = get_backtest_config(self.study.case_study)
        spec = self._build_spec(resolved_prices, case_config, contract_specs)
        option_lifecycle = None
        if self.study.case_study == "sp500_options" and self.label == "ret_to_expiry":
            from case_studies.sp500_options._htm_backtest import primed_option_lifecycle

            option_lifecycle = primed_option_lifecycle(
                spec.get("input_identity", {}).get("option_lifecycle")
            )
            if option_lifecycle is not None:
                self._require_lifecycle_covers_decision(option_lifecycle)
        self._require_validation_calibrated_widths(spec)
        tier = ExecutionTier(self.prediction.execution_tier)
        self.study.activate(tier)
        decision_weights = self._decision_weights(resolved_prices)
        if decision_weights is None:
            decision_weights = self._risk_state_weights(predictions, resolved_prices, spec)
        result = run_backtest(
            self.study.case_study,
            self.prediction.hash,
            spec,
            prices=resolved_prices,
            predictions=predictions,
            precomputed_weights=decision_weights,
            funding_rates=self._funding_rates(resolved_prices),
            label=self.label,
            initial_cash=float(spec["backtest_config"]["cash"]["initial"]),
            calendar=case_config.calendar,
            contract_specs=contract_specs,
            option_lifecycle=option_lifecycle,
        )
        expected_hash = backtest_hash_from_parts(
            self.prediction.hash,
            serializable_backtest_spec(spec),
            identity_version=2,
        )
        if result.backtest_hash != expected_hash:
            raise RuntimeError(
                f"backtest identity changed during execution: {expected_hash} -> "
                f"{result.backtest_hash}"
            )
        reopened = Result.open(
            self.study,
            expected_hash,
            include_preview=tier is ExecutionTier.PREVIEW,
        )
        assert isinstance(reopened, BacktestResult)
        return reopened
