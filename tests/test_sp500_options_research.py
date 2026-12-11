from __future__ import annotations

import sqlite3
import sys
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace

import polars as pl
import pytest

from case_studies.research import (
    DecisionArtifact,
    OfficialPopulation,
    ResolvedModelRequest,
    Study,
)
from case_studies.sp500_options._htm_backtest import (
    _apply_cohort_allocator,
    _compute_cohort_daily_pnl,
    _defective_lifecycle_contracts,
    _load_option_lifecycle,
    _select_cohorts,
    option_source_identity,
    prime_option_lifecycle,
    run_htm_daily_mtm,
)
from case_studies.sp500_options.research_workflow import (
    model_request_catalog,
    open_study,
    option_decision_dates,
    option_trade_calendar,
    paired_sharpe_on_common_support,
    publish_short_straddle_decisions,
    resolved_model_plan,
    run_official_backtest_requests,
    strategy_request_frame,
)
from case_studies.utils.artifact_digest import value_digest
from case_studies.utils.registry.store import _open_registry
from scripts.prove_sp500_options_interface import _seed_real_preview_prediction
from tests.test_research_contract_catalog import _resolved_spec
from utils.paths import REPO_ROOT


def _study(tmp_path: Path) -> Study:
    output_root = tmp_path / "workspace"
    root = output_root / "sp500_options"
    root.mkdir(parents=True)
    (root / "config").symlink_to(
        REPO_ROOT / "case_studies" / "sp500_options" / "config",
        target_is_directory=True,
    )
    (output_root / "config").symlink_to(
        REPO_ROOT / "case_studies" / "config",
        target_is_directory=True,
    )
    _open_registry(root).close()
    return Study(
        case_study="sp500_options",
        root=root,
        release_root=tmp_path / "release",
        output_root=output_root,
        read_only=False,
        manifest={"schema_version": 1, "case_study": "sp500_options"},
    )


def _prediction(
    study: Study,
    *,
    execution_tier: str = "canonical",
    alpha: float = 1.0,
    split: str = "validation",
):
    spec = _resolved_spec(alpha=alpha)
    spec["label"] = "ret_to_expiry"
    spec["execution_tier"] = execution_tier
    if execution_tier == "preview":
        spec["computation"]["preview_reductions"] = {"test_rows": 1}
        study.activate("preview")
    training = study.results.register_training(spec, execution_tier=execution_tier)
    frame = pl.DataFrame(
        {
            "symbol": ["A"],
            "timestamp": [datetime(2024, 1, 5)],
            "fold": [0],
            "actual": [0.01],
            "prediction": [0.02],
        }
    )
    return study.results.publish_predictions(
        training,
        checkpoint_kind="final",
        checkpoint_value=None,
        split=split,
        predictions=frame,
        expected_keys=frame.select("symbol", "timestamp", "fold"),
    )


def test_an_empty_config_selection_is_blamed_on_the_caller_not_the_family() -> None:
    # 中文说明
    # `config_names=[]` 会过滤掉所有行，原因与模型族的菜单无关。
    #
    # 调用方始终在代码中传入 `config_names`，从不通过参数单元格传入，因此这里的空列表不可能表示“选择全部配置”，而是传参错误。若将其报告为“no declared requests for 'linear'”，读者就会到训练菜单里查找一条本来就存在的记录。
    """`config_names=[]` filters every row out, and the family's menu is not why.

    The caller passes `config_names` in code, never from a parameters cell, so an empty list
    cannot be an empty-means-all idiom; it is a mistake, and reporting it as "no declared
    requests for 'linear'" sends a reader to the training menu to look for a row that is there.
    """
    assert model_request_catalog("linear").height > 0

    with pytest.raises(ValueError, match="config_names is empty"):
        model_request_catalog("linear", config_names=[])


def test_resolved_model_plan_accepts_flat_sequence_specs(tmp_path: Path) -> None:
    study = _study(tmp_path)
    expected = pl.DataFrame(
        {
            "symbol": ["A", "B"],
            "timestamp": [datetime(2024, 1, 5), datetime(2024, 1, 5)],
            "fold": [0, 0],
        }
    )
    spec = {
        "identity_version": 2,
        "execution_tier": "preview",
        "family": "deep_learning",
        "label": "ret_to_expiry",
        "seed": 42,
        "config_name": "nlinear",
        "task": {"type": "regression", "class_values": []},
        "feature_names": ["feature_a", "feature_b"],
        "checkpoint_schedule": [{"kind": "epoch", "value": 5}],
        "preview_reductions": {"max_symbols": 2},
    }
    request = ResolvedModelRequest(
        study,
        "deep_learning",
        spec,
        SimpleNamespace(expected_keys=expected),
    )

    plan = resolved_model_plan((request,))

    assert plan.select(
        "family", "config_name", "feature_count", "eligible_entities", "checkpoints"
    ).row(0) == ("deep_learning", "nlinear", 2, 2, 1)


def test_preview_study_activates_before_model_catalog_resolution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 中文说明
    # `open_study` 内部须先激活预览层，然后才解析配置。
    #
    # 只有生成产物目录为符号链接时才进入被测试的分支。维护者检出目录符合，全新克隆则不符合，因此在测试中重建这个前提。激活会将 `ML4T_OUTPUT_DIR` 重定向到工作区的 `.preview`；若只检查 `study.output_root`，即使删掉激活也会通过，因为构造器总会设置它。
    """The preview tier is activated inside `open_study`, before anything resolves config.

    The branch under test only runs when the generated artifact directories are symlinks, which
    is true of a working checkout and false of a clean clone, so the precondition is built here
    rather than depending on the machine. What activation does is redirect `ML4T_OUTPUT_DIR` at
    the workspace's `.preview`; asserting `study.output_root` instead would hold with the
    activation removed, because the constructor sets it either way.
    """
    import os

    from case_studies.sp500_options import research_workflow

    repo_root = tmp_path / "repo"
    case_dir = repo_root / "case_studies" / "sp500_options"
    case_dir.mkdir(parents=True)
    (repo_root / "case_studies" / "config").symlink_to(
        REPO_ROOT / "case_studies" / "config", target_is_directory=True
    )
    generated = tmp_path / "generated"
    for name in ("features", "labels", "run_log"):
        (generated / name).mkdir(parents=True)
        (case_dir / name).symlink_to(generated / name, target_is_directory=True)
    (case_dir / "config").symlink_to(
        REPO_ROOT / "case_studies" / "sp500_options" / "config", target_is_directory=True
    )
    monkeypatch.setattr(research_workflow, "REPO_ROOT", repo_root)
    monkeypatch.setattr(
        research_workflow.subprocess, "check_output", lambda *_args, **_kwargs: "deadbeef\n"
    )

    workspace = tmp_path / "workspace"
    study = open_study(execution_tier="preview", workspace=workspace)

    catalog = model_request_catalog("linear", config_names=["ridge_a1.0"])

    assert os.environ["ML4T_OUTPUT_DIR"] == str(workspace / ".preview")
    assert (workspace / ".preview" / "sp500_options" / "config").exists()
    assert study.output_root == workspace
    assert catalog.to_dicts() == [
        {"family": "linear", "label": "ret_to_expiry", "config_name": "ridge_a1.0"}
    ]


def _contract_returns() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "feature_date": [date(2024, 1, 5)],
            "symbol": ["A"],
            "strike": [100.0],
            "expiration": [date(2024, 1, 10)],
            "entry_date": [date(2024, 1, 8)],
            "entry_straddle_mid": [10.0],
            "entry_call_mid": [6.0],
            "entry_call_bid": [5.5],
            "entry_call_ask": [6.5],
            "entry_put_mid": [4.0],
            "entry_put_bid": [3.5],
            "entry_put_ask": [4.5],
            "exit_found_10d": [False],
        }
    )


def _predictions() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "timestamp": [date(2024, 1, 5)],
            "symbol": ["A"],
            "y_score": [0.3],
            "y_true": [0.1],
        }
    )


def _write_raw_options(raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True)
    rows = []
    observations = (
        (date(2024, 1, 8), 100.0, 6.0, 4.0, 0.6, -0.4),
        (date(2024, 1, 9), 102.0, 5.5, 3.5, 0.7, -0.35),
        # 有意令到期日报价中点偏离内在价值。生命周期加载器必须改用现金结算值：max(101-100, 0) + 0 = 1。
        (date(2024, 1, 10), 101.0, 3.0, 2.0, 0.8, -0.1),
    )
    for timestamp, underlying, call_mid, put_mid, call_delta, put_delta in observations:
        rows.extend(
            [
                {
                    "date": timestamp,
                    "symbol": "A",
                    "strike": 100.0,
                    "expiration": date(2024, 1, 10),
                    "call_put": "C",
                    "mid_price": call_mid,
                    "bid": max(call_mid - 0.5, 0.0),
                    "ask": call_mid + 0.5,
                    "delta": call_delta,
                    "underlying_price": underlying,
                },
                {
                    "date": timestamp,
                    "symbol": "A",
                    "strike": 100.0,
                    "expiration": date(2024, 1, 10),
                    "call_put": "P",
                    "mid_price": put_mid,
                    "bid": max(put_mid - 0.5, 0.0),
                    "ask": put_mid + 0.5,
                    "delta": put_delta,
                    "underlying_price": underlying,
                },
            ]
        )
    pl.DataFrame(rows).write_parquet(raw_dir / "year=2024.parquet")


def test_hold_to_expiry_selection_does_not_require_a_ten_day_exit_quote() -> None:
    cohorts = _select_cohorts(_predictions(), _contract_returns(), top_k=1)

    assert cohorts.height == 1
    assert cohorts.select("symbol", "timestamp", "strike", "expiration").row(0) == (
        "A",
        date(2024, 1, 5),
        100.0,
        date(2024, 1, 10),
    )


def _release_prediction(study: Study, *, label: str = "ret_to_expiry") -> str:
    # 中文说明
    # 在发布版登记库中登记一组完整的正式验证期预测。
    """Register a complete canonical validation prediction in the release registry."""
    from case_studies.utils.registry import register_prediction_set, register_training_run

    case_dir = study.release_root / "case_studies" / "sp500_options"
    spec = _resolved_spec(alpha=1.0)
    spec["label"] = label
    spec["execution_tier"] = "canonical"
    training_hash = register_training_run("sp500_options", spec, case_dir=case_dir)
    timestamps = [datetime(2024, 1, day) for day in range(2, 7)]
    frame = pl.DataFrame(
        {
            "symbol": [symbol for _ in timestamps for symbol in ("A", "B", "C")],
            "timestamp": [timestamp for timestamp in timestamps for _ in range(3)],
            "fold": [0] * 15,
            "prediction": [float(index) / 100 for index in range(15)],
            "actual": [float(index) / 200 for index in range(15)],
        }
    )
    return register_prediction_set(
        "sp500_options",
        training_hash,
        checkpoint_kind="final",
        checkpoint_value=None,
        split="validation",
        predictions=frame,
        expected_keys=frame.select("symbol", "timestamp", "fold"),
        case_dir=case_dir,
    )


def test_the_fixture_refuses_a_source_that_is_not_a_released_ret_to_expiry_prediction(
    tmp_path: Path,
) -> None:
    # 中文说明
    # 该夹具将源数据重新发布为完整的 `ret_to_expiry` 验证期预测。
    #
    # 它过去直接读取所构造路径上碰巧存在的 Parquet。因此以前用另一个标签评分的产物可能带着新的谱系，按 `ret_to_expiry` 的标识悄悄进入登记库。
    """The fixture republishes its source as a complete `ret_to_expiry` validation prediction.

    It used to read whatever parquet sat at the constructed path, so an artifact scored on
    another label entered the registry under a `ret_to_expiry` identity with new lineage and
    nothing said otherwise.
    """
    study = _study(tmp_path)
    wrong_label_hash = _release_prediction(study, label="fwd_ret_5d")

    with pytest.raises(ValueError, match="the fixture requires"):
        _seed_real_preview_prediction(
            study,
            source_prediction_hash=wrong_label_hash,
            max_symbols=2,
            max_sessions=5,
        )


def test_real_prediction_subset_is_identity_covered_and_preview_only(tmp_path: Path) -> None:
    study = _study(tmp_path)
    source_hash = _release_prediction(study)

    prediction = _seed_real_preview_prediction(
        study,
        source_prediction_hash=source_hash,
        max_symbols=2,
        max_sessions=5,
    )
    replayed = _seed_real_preview_prediction(
        study,
        source_prediction_hash=source_hash,
        max_symbols=2,
        max_sessions=5,
    )
    computation = prediction.lineage()["training_spec"]["computation"]

    assert prediction.complete
    assert replayed.hash == prediction.hash
    assert prediction.execution_tier == "preview"
    # 六列而非五列：发布的数据框现在会声明生成它所用的标签。这是描述该框的信息，计算固定内容的摘要时会将此列排除。
    frame = prediction.load()
    assert frame.shape == (10, 6)
    assert frame.get_column("label").unique().to_list() == ["ret_to_expiry"]
    assert computation["input_data_spec"]["source_prediction_hash"] == source_hash
    assert computation["preview_reductions"] == {
        "source_prediction_hash": source_hash,
        "folds": [0],
        "max_symbols": 2,
        "max_sessions": 5,
        "date_start": "2024-01-02 00:00:00",
        "date_end": "2024-01-06 00:00:00",
    }
    with pytest.raises(ValueError, match="preview run cannot create an official population"):
        OfficialPopulation.create(
            study,
            name="real-preview-fixture-must-not-enter",
            member_kind="prediction",
            members=[prediction.hash],
        )


def test_cash_settlement_and_stateful_delta_hedge(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    _write_raw_options(raw_dir)
    cohorts = _select_cohorts(_predictions(), _contract_returns(), top_k=1)
    lifecycle = _load_option_lifecycle(cohorts, raw_dir)

    expiry = lifecycle.filter(pl.col("date") == pl.col("expiration")).row(0, named=True)
    assert expiry["call_mid"] == pytest.approx(1.0)
    assert expiry["put_mid"] == pytest.approx(0.0)
    assert expiry["instr_mid"] == pytest.approx(1.0)
    assert expiry["cash_settled"] is True

    daily = _compute_cohort_daily_pnl(
        cohorts,
        lifecycle,
        delta_hedge=True,
        hedge_spread_bps=0.0,
        equity_commission_per_share=1.0,
        option_commission_per_contract=0.0,
        delta_threshold=0.10,
        option_spread_fraction=1.0,
    )

    assert daily.get_column("hedge_position").to_list() == pytest.approx([0.2, 0.35, 0.0])
    assert daily.get_column("hedge_trade").to_list() == pytest.approx([0.2, 0.15, -0.35])
    assert daily.get_column("hedge_pnl_norm").to_list() == pytest.approx([0.0, 0.04, -0.035])
    assert daily.get_column("hedge_cost_norm").to_list() == pytest.approx([0.02, 0.015, 0.035])
    assert daily.get_column("premium_pnl_norm").to_list() == pytest.approx([0.0, 0.1, 0.8])


def test_lifecycle_rejects_a_missing_contract_leg_date(tmp_path: Path) -> None:
    # 中文说明
    # 期权链中只剩一条腿的报价记录，说明数据有缺失，头寸仍未结束。
    #
    # 如果期权链连两条腿的记录都不再保留，说明它已停止收录该合约。如果仍保留其中一条腿的报价记录，却缺少另一条腿的记录，说明该合约仍在链中，只是数据不完整。两种情形都无法生成配对记录，生命周期逻辑必须明确区分二者，否则某个交易日少写一条腿的记录，就会导致系统提前终止头寸，并记入一笔平仓交易。
    """One quoted leg is a defect, not the end of the position.

    A chain that quotes neither leg has stopped carrying the contract; a chain that quotes one
    still carries it and has lost the other. Both fail to produce a paired row, so the lifecycle
    has to tell them apart explicitly - otherwise a half-written session would end the position
    early and book a liquidation against it.
    """
    raw_dir = tmp_path / "raw"
    _write_raw_options(raw_dir)
    raw_path = raw_dir / "year=2024.parquet"
    pl.read_parquet(raw_path).filter(
        ~((pl.col("date") == date(2024, 1, 9)) & (pl.col("call_put") == "P"))
    ).write_parquet(raw_path)
    cohorts = _select_cohorts(_predictions(), _contract_returns(), top_k=1)

    with pytest.raises(ValueError, match="missing 1 contract-leg dates"):
        _load_option_lifecycle(cohorts, raw_dir)


def test_the_option_allocator_asks_for_widths_with_its_label(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 中文说明
    # 宽度产物缺失时，生成它需要隔离期，而标签携带该信息。
    #
    # 缺少文件时，`load_conformal_widths` 会生成产物。若未显式提供隔离期，又无法从标签找到已审核的值，则不能生成。期权引擎曾另写了一份调用并漏掉标签，使任一预测集的首个保形请求都以“conformal calibration needs the label horizon as an embargo”失败，13_portfolio_management 首次正式运行就在此中断。通用运行器一直有传标签。
    """Where no widths artifact exists, generating one needs an embargo, and the label carries it.

    `load_conformal_widths` generates the artifact when the file is absent, and the generation
    refuses without an embargo unless it can look the reviewed value up from the label. The
    option engine kept its own copy of this call and omitted the label, so the first conformal
    request on any prediction set failed with "conformal calibration needs the label horizon as
    an embargo" rather than calibrating - which is what stopped 13_portfolio_management on its
    first canonical run. The generic runner has always passed it.
    """
    from case_studies.sp500_options import research_workflow
    from case_studies.utils import conformal as conformal_module

    raw_dir = tmp_path / "raw"
    _write_raw_options(raw_dir)
    cohorts = _select_cohorts(_predictions(), _contract_returns(), top_k=1)

    seen: dict[str, object] = {}

    class _Asked(Exception):
        pass

    def _record(*args: object, **kwargs: object) -> pl.DataFrame:
        seen.update(kwargs)
        raise _Asked

    monkeypatch.setattr(conformal_module, "load_conformal_widths", _record)

    with pytest.raises(_Asked):
        _apply_cohort_allocator(
            cohorts,
            raw_dir,
            {"method": "conformal_weighted"},
            prediction_hash="abcdef123456",
            label="ret_to_expiry",
        )
    assert seen["label"] == "ret_to_expiry"

    # 还要通过工作流实际调用的解析器验证，正式运行正是从这里进入；即使引擎提供参数，上层不填仍无用。
    seen.clear()
    labels_dir = tmp_path / "labels"
    labels_dir.mkdir()
    _contract_returns().write_parquet(labels_dir / "contract_returns.parquet")
    study = _study(tmp_path)
    prediction = _prediction(study)
    prices = pl.DataFrame(
        {
            "symbol": ["A"],
            "timestamp": [datetime(2024, 1, 5)],
            "open": [100.0],
            "high": [101.0],
            "low": [99.0],
            "close": [100.0],
            "volume": [1000],
        }
    )
    with pytest.raises(_Asked):
        research_workflow.resolve_short_straddle_decisions(
            prediction,
            prices=prices,
            signal={"method": "equal_weight_top_k", "top_k": 1},
            allocation={"method": "conformal_weighted"},
            label="ret_to_expiry",
            data_paths=(labels_dir, raw_dir),
        )
    assert seen["label"] == "ret_to_expiry"


def test_a_leg_with_no_market_is_an_unmarked_session_not_a_missing_leg(tmp_path: Path) -> None:
    # 中文说明
    # 若记录存在但买价与卖价都缺失，说明该腿当前无法交易，不代表期权链丢掉了它。
    #
    # 标的远离执行价后，跨式组合中远离实值的一腿可能不再有市场。供应方仍写入这一行，但买价、卖价及中点均为空，因为没有可取中间值的双边报价。执行价 67.5、2019-02-15 到期的 KEYS 在一个交易日就如此，看涨期权报价 9.45，看跌期权两侧均无价、delta 为零，而前后交易日的看跌期权均报 0.05。
    #
    # 若按有报价的腿数而非链中留存的记录行数判断，就会误认为缺腿，并使包含 1,923 个决策的运行停止。跨式组合需两腿价格才能估值，因此当日跳过估值，继续持有，待报价恢复后重新估值。若一腿的整行都不存在则仍是缺陷，由 `test_lifecycle_rejects_a_missing_contract_leg_date` 固定这一条件。
    """A present row with no bid and no ask is a leg nobody would trade, not a leg the chain lost.

    The far side of a straddle loses its market once the underlying has moved away from the
    strike, and the vendor writes the row with a null bid, a null ask and no mid because it has
    no two-sided quote to take the midpoint of. KEYS 67.5 expiring 2019-02-15 did exactly that
    for one session - a call at 9.45 beside a put with nothing on either side and a delta of
    zero - and quoted that put at 0.05 on the sessions either side.

    Counting quoted legs rather than carried rows read that as a chain that had lost a leg and
    halted a 1,923-decision run on it. Marking a straddle needs both legs, so the session is
    one the position cannot be marked at; the position continues and is marked again when the
    quote returns. A leg whose row is absent entirely is still a defect, which
    `test_lifecycle_rejects_a_missing_contract_leg_date` pins.
    """
    raw_dir = tmp_path / "raw"
    _write_raw_options(raw_dir)
    raw_path = raw_dir / "year=2024.parquet"
    chain = pl.read_parquet(raw_path)
    unmarketable = (pl.col("date") == date(2024, 1, 9)) & (pl.col("call_put") == "P")
    chain.with_columns(
        [
            pl.when(unmarketable)
            .then(pl.lit(None, dtype=chain.schema[column]))
            .otherwise(pl.col(column))
            .alias(column)
            for column in ("mid_price", "bid", "ask")
        ]
    ).write_parquet(raw_path)
    cohorts = _select_cohorts(_predictions(), _contract_returns(), top_k=1)

    # 此筛查不会拒绝该决策。
    assert _defective_lifecycle_contracts(
        cohorts.rename({"timestamp": "feature_date"}), raw_dir
    ).is_empty()

    # 头寸跳过该交易日的估值，继续持有至到期时结算。
    lifecycle = _load_option_lifecycle(cohorts, raw_dir)
    assert lifecycle.get_column("date").to_list() == [date(2024, 1, 8), date(2024, 1, 10)]
    assert lifecycle.filter(pl.col("liquidated")).is_empty()
    assert lifecycle.filter(pl.col("cash_settled")).get_column("date").to_list() == [
        date(2024, 1, 10)
    ]


def _cross_the_call_quote(raw_dir: Path, on: date) -> None:
    # 中文说明
    # 在某个交易日使看涨期权买价高于卖价，模拟供应方链中的实际数据。
    """Make the call's bid exceed its ask on one session, as the vendor chain does."""
    raw_path = raw_dir / "year=2024.parquet"
    crossed = (pl.col("date") == on) & (pl.col("call_put") == "C")
    pl.read_parquet(raw_path).with_columns(
        bid=pl.when(crossed).then(pl.lit(0.02)).otherwise(pl.col("bid")),
        ask=pl.when(crossed).then(pl.lit(0.01)).otherwise(pl.col("ask")),
    ).write_parquet(raw_path)


def test_a_crossed_quote_on_the_expiration_session_still_settles_at_intrinsic(
    tmp_path: Path,
) -> None:
    # 中文说明
    # 到期报价中点会被丢弃，改为现金结算，因此买卖价的顺序无关紧要。
    #
    # 执行价 295、2020-01-03 到期的 COST 在最后一个交易日收盘时报买价 0.02、卖价 0.01。该报价不会被读取，跨式组合按 max(underlying - strike, 0) + max(strike
    # - underlying, 0) 结算。若拒绝交叉报价，一个交易日的一行就会终止整次回测。
    """The expiry mids are discarded for cash settlement, so their order cannot matter.

    COST 295 expiring 2020-01-03 closed its last session bid 0.02 / ask 0.01. Nothing
    reads that quote - the straddle settles at max(underlying - strike, 0) + max(strike
    - underlying, 0) - and rejecting it halted the whole backtest over one crossed row.
    """
    raw_dir = tmp_path / "raw"
    _write_raw_options(raw_dir)
    _cross_the_call_quote(raw_dir, date(2024, 1, 10))
    cohorts = _select_cohorts(_predictions(), _contract_returns(), top_k=1)

    lifecycle = _load_option_lifecycle(cohorts, raw_dir)
    settled = lifecycle.filter(pl.col("cash_settled"))
    assert settled.height == 1
    assert settled.get_column("date").item() == date(2024, 1, 10)
    assert settled.get_column("instr_mid").item() == pytest.approx(1.0)


def test_a_crossed_quote_before_expiration_is_still_rejected(tmp_path: Path) -> None:
    # 中文说明
    # 豁免仅限到期交易日。01-09 仍需按市价评估头寸。
    """The exemption is the expiration session and nothing wider: 01-09 marks the position."""
    raw_dir = tmp_path / "raw"
    _write_raw_options(raw_dir)
    _cross_the_call_quote(raw_dir, date(2024, 1, 9))
    cohorts = _select_cohorts(_predictions(), _contract_returns(), top_k=1)

    with pytest.raises(ValueError, match="invalid quote rows"):
        _load_option_lifecycle(cohorts, raw_dir)


def test_supplied_lifecycle_cannot_drop_the_end_of_a_position(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    _write_raw_options(raw_dir)
    cohorts = _select_cohorts(_predictions(), _contract_returns(), top_k=1)
    lifecycle = _load_option_lifecycle(cohorts, raw_dir).filter(
        pl.col("date") < pl.col("expiration")
    )

    with pytest.raises(ValueError, match="end every selected contract"):
        _compute_cohort_daily_pnl(
            cohorts,
            lifecycle,
            delta_hedge=True,
            hedge_spread_bps=0.0,
            equity_commission_per_share=0.0,
            option_commission_per_contract=0.0,
            delta_threshold=0.1,
        )


def test_a_shared_option_lifecycle_is_reached_by_the_files_it_was_read_from(
    tmp_path: Path,
) -> None:
    # 中文说明
    # 一次运行中的多个请求共用一份已加载的期权链时，运行程序不能把数据框直接交给各个请求。
    #
    # 直接传入数据框，就要求每个请求信任一份并非由它生成的数据框，而请求内部没有办法消除这个问题。同一调用方提供的来源字典只能核对外部标签。与决策进行比对可以识别无关的数据框，但如果陈旧数据框的入场报价仍然一致，只有后续报价发生了变化，就识别不出来。数据框自身的摘要也无法纳入请求标识，因为标识在规划请求时就已确定，那时数据框尚不存在。
    #
    # 因此，请求使用源文件的摘要来查找从这些文件读出的数据框，请求标识中记录的也是同一摘要。本测试确保，只要请求声明的是其他摘要，包括同一目录中的文件修改前对应的摘要，请求就取不到任何数据框。
    """A run that shares one loaded chain must not hand the frame to the requests.

    Handing it over asks each request to trust a frame it did not produce, and nothing inside
    the request closes that: a source dictionary the same caller supplies checks the label on
    the box, and comparing against the decision catches an unrelated frame but not a stale one
    whose entry quotes are unchanged and whose later quotes are not. The frame's own digest
    cannot go into the identity either, because the identity is fixed when the request is
    planned, before any frame exists.

    So the frame is reached by the digest of the files it was read from - the same digest the
    identity records. This pins that a request declaring any other digest, including the one
    the same directory had before its files changed, gets nothing rather than the wrong frame.
    """
    from case_studies.research.strategy import Strategy
    from case_studies.sp500_options._htm_backtest import (
        primed_option_lifecycle,
        raw_lifecycle_identity,
    )
    from case_studies.utils.registry import canonical_json, compute_hash

    labels_dir = tmp_path / "labels"
    labels_dir.mkdir()
    _contract_returns().write_parquet(labels_dir / "contract_returns.parquet")
    raw_dir = tmp_path / "raw"
    _write_raw_options(raw_dir)
    cohorts = _select_cohorts(_predictions(), _contract_returns(), top_k=1)

    key = prime_option_lifecycle(cohorts, raw_dir)

    # 键严格采用 `Strategy._build_spec` 写入标识的值，因此请求可用自身声明值查找，无需另订键的生成约定。
    assert key == compute_hash(
        canonical_json(option_source_identity(labels_dir, raw_dir)["raw_lifecycle"])
    )

    primed = primed_option_lifecycle(key)
    assert primed is not None
    assert not primed.is_empty()

    # 若文件摘要不符，不返回任何结果。
    assert primed_option_lifecycle("0" * 12) is None
    assert primed_option_lifecycle(None) is None

    # 更改期权链后标识也会变化，因此旧文件构建的数据框无法通过新标识取得。该构造本身排除了陈旧数据框，不依赖调用方用错数据也能蒙混过关的检查。
    year_file = next(iter(sorted(raw_dir.glob("year=*.parquet"))))
    year_file.write_bytes(year_file.read_bytes() + b"\0")
    changed = raw_lifecycle_identity(raw_dir)
    assert changed != key
    assert primed_option_lifecycle(changed) is None

    # 摘要不能单独证明覆盖范围。数据框按一次运行的决策并集加载；若某决策超出并集，必须拒绝，不能只给碰巧覆盖的合约定价。
    checker = Strategy._require_lifecycle_covers_decision
    holder = SimpleNamespace(decision=SimpleNamespace(load=lambda: cohorts))
    checker(holder, primed)
    with pytest.raises(ValueError, match="missing 1 of 1 contracts"):
        checker(holder, primed.with_columns(strike=pl.col("strike") + 5.0))


def test_typed_contract_rows_match_direct_option_selection(tmp_path: Path) -> None:
    labels_dir = tmp_path / "labels"
    raw_dir = tmp_path / "raw"
    labels_dir.mkdir()
    _contract_returns().write_parquet(labels_dir / "contract_returns.parquet")
    _write_raw_options(raw_dir)
    predictions = _predictions()
    decisions = _select_cohorts(predictions, _contract_returns(), top_k=1)

    direct = run_htm_daily_mtm(
        "sp500_options",
        predictions,
        labels_dir,
        raw_dir,
        top_k=1,
        delta_threshold=0.10,
        hedge_spread_bps=0.0,
        equity_commission_per_share=0.0,
        option_commission_per_contract=0.0,
    )
    typed = run_htm_daily_mtm(
        "sp500_options",
        predictions,
        labels_dir,
        raw_dir,
        decisions=decisions,
        top_k=1,
        delta_threshold=0.10,
        hedge_spread_bps=0.0,
        equity_commission_per_share=0.0,
        option_commission_per_contract=0.0,
    )

    assert typed["daily_returns"].equals(direct["daily_returns"])
    assert typed["metrics"] == direct["metrics"]


def test_short_straddle_decision_artifact_keeps_contract_identity(tmp_path: Path) -> None:
    study = _study(tmp_path)
    prediction = _prediction(study)
    decisions = _select_cohorts(_predictions(), _contract_returns(), top_k=1).drop("y_score")

    artifact = DecisionArtifact.publish(
        study,
        kind="short_straddles",
        decisions=decisions,
        prediction_hashes=[prediction.hash],
        parameters={
            "decision_cadence": "weekly_friday",
            "entry_policy": "next_session_close",
            "exit_policy": "hold_to_expiry",
            "settlement_policy": "cash_intrinsic_at_expiration",
        },
    )

    assert artifact.spec["decision_keys"] == ["symbol", "timestamp"]
    assert (
        artifact.load()
        .select("symbol", "timestamp", "strike", "expiration", "entry_date", "weight")
        .equals(
            decisions.select("symbol", "timestamp", "strike", "expiration", "entry_date", "weight")
        )
    )

    with pytest.raises(ValueError, match="expiration"):
        DecisionArtifact.publish(
            study,
            kind="short_straddles",
            decisions=decisions.drop("expiration"),
            prediction_hashes=[prediction.hash],
            parameters={"exit_policy": "hold_to_expiry"},
        )


def test_reader_boundary_publishes_contracts_consumed_by_strategy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from case_studies.sp500_options import research_workflow

    study = _study(tmp_path)
    prediction = _prediction(study)
    labels_dir = tmp_path / "labels"
    raw_dir = tmp_path / "raw"
    labels_dir.mkdir()
    _contract_returns().write_parquet(labels_dir / "contract_returns.parquet")
    _write_raw_options(raw_dir)
    monkeypatch.setattr(research_workflow, "option_data_paths", lambda: (labels_dir, raw_dir))
    prices = pl.DataFrame(
        {
            "symbol": ["A"],
            "timestamp": [datetime(2024, 1, 5)],
            "open": [100.0],
            "high": [101.0],
            "low": [99.0],
            "close": [100.0],
            "volume": [1000],
        }
    )
    signal = {"method": "equal_weight_top_k", "top_k": 1}

    decision = publish_short_straddle_decisions(
        prediction,
        prices=prices,
        signal=signal,
    )
    strategy = study.strategy(prediction=prediction, signal=signal, decision=decision)
    consumed = strategy._decision_weights(prices)

    assert decision.kind == "short_straddles"
    assert consumed is not None
    assert consumed.select(
        "symbol", "timestamp", "strike", "expiration", "entry_date", "weight", "fold"
    ).equals(
        decision.load().select(
            "symbol", "timestamp", "strike", "expiration", "entry_date", "weight", "fold"
        )
    )
    with pytest.raises(ValueError, match="clean-process replay digest"):
        publish_short_straddle_decisions(
            prediction,
            prices=prices,
            signal=signal,
            canonical=True,
        )
    canonical = publish_short_straddle_decisions(
        prediction,
        prices=prices,
        signal=signal,
        canonical=True,
        clean_replay_digest=value_digest(decision.load()),
    )
    declared_inputs = canonical.spec["source_identity"]["declared_inputs"]
    assert declared_inputs["option_contract_returns"]
    # 标签表与原始期权链都是声明的输入。决策直接从期权链读取执行价和报价，因此以另一条期权链重放属于使用不同数据，必须拒绝，不能悄悄重新发布。
    assert declared_inputs["option_sources"] == option_source_identity(labels_dir, raw_dir)
    assert canonical.spec["source_identity"]["holdout_replay"] == {
        "version": 1,
        "function": "resolve_short_straddle_decisions",
    }


def test_typed_decision_runs_through_registered_option_backtest_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from case_studies.sp500_options import _htm_backtest, research_workflow
    from case_studies.utils import cv_window

    study = _study(tmp_path)
    prediction = _prediction(study)
    labels_dir = tmp_path / "labels"
    raw_dir = tmp_path / "raw"
    labels_dir.mkdir()
    _contract_returns().write_parquet(labels_dir / "contract_returns.parquet")
    _write_raw_options(raw_dir)
    monkeypatch.setattr(research_workflow, "option_data_paths", lambda: (labels_dir, raw_dir))
    monkeypatch.setattr(_htm_backtest, "option_data_paths", lambda: (labels_dir, raw_dir))
    monkeypatch.setattr(cv_window, "canonical_window", lambda *args, **kwargs: None)
    prices = pl.DataFrame(
        {
            "symbol": ["A"],
            "timestamp": [datetime(2024, 1, 5)],
            "open": [100.0],
            "high": [101.0],
            "low": [99.0],
            "close": [100.0],
            "volume": [1000],
        }
    )
    signal = {"method": "equal_weight_top_k", "top_k": 1}
    decision = publish_short_straddle_decisions(
        prediction,
        prices=prices,
        signal=signal,
    )
    prime_option_lifecycle(decision.load(), raw_dir)

    strategy = study.strategy(prediction=prediction, signal=signal, decision=decision)
    result = strategy.run(prices=prices)
    spec = result.spec()

    assert result.complete
    assert spec["decision_artifact"]["kind"] == "short_straddles"
    assert spec["decision_artifact"]["hash"] == decision.hash
    assert spec["input_identity"]["option_contract_returns"]
    assert spec["input_identity"]["option_lifecycle"]
    assert spec["options_market"]["settlement"] == "cash_intrinsic_at_expiration"
    assert spec["options_accounting"]["delta_threshold"] == pytest.approx(0.1)
    assert spec["options_accounting"]["option_commission_per_contract"] == pytest.approx(0.65)
    assert spec["options_accounting"]["equity_commission_per_share"] == pytest.approx(0.005)
    assert spec["options_accounting"]["option_contract_multiplier"] == 100


def test_preview_option_requests_resolve_preview_catalog_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from case_studies.sp500_options import _htm_backtest, research_workflow
    from case_studies.utils import cv_window

    study = _study(tmp_path)
    prediction = _prediction(study, execution_tier="preview")
    labels_dir = study.root / "labels"
    raw_dir = tmp_path / "raw"
    labels_dir.mkdir()
    _contract_returns().write_parquet(labels_dir / "contract_returns.parquet")
    _write_raw_options(raw_dir)
    monkeypatch.setattr(research_workflow, "option_data_paths", lambda: (labels_dir, raw_dir))
    monkeypatch.setattr(_htm_backtest, "option_data_paths", lambda: (labels_dir, raw_dir))
    monkeypatch.setattr(cv_window, "canonical_window", lambda *args, **kwargs: None)
    prices = pl.DataFrame(
        {
            "symbol": ["A"],
            "timestamp": [datetime(2024, 1, 5)],
            "open": [100.0],
            "high": [101.0],
            "low": [99.0],
            "close": [100.0],
            "volume": [1000],
        }
    )
    signal = {"method": "equal_weight_top_k", "top_k": 1}
    decisions = research_workflow.resolve_short_straddle_decisions(
        prediction,
        prices=prices,
        signal=signal,
    )
    monkeypatch.setattr(research_workflow, "load_backtest_prices_for", lambda *a, **k: prices)
    monkeypatch.setattr(
        research_workflow,
        "_clean_replay_digests",
        lambda *_args, **_kwargs: {"preview-top-1": value_digest(decisions)},
    )
    requests = strategy_request_frame(
        [
            {
                "request_name": "preview-top-1",
                "prediction_hash": prediction.hash,
                "label": "ret_to_expiry",
                "signal": signal,
                "allocation": None,
                "risk": None,
                "costs": None,
            }
        ]
    )

    execution = run_official_backtest_requests(study, requests, population_name=None)

    assert execution.population is None
    assert len(execution.results) == 1
    assert execution.results[0].execution_tier == "preview"
    assert execution.catalog_rows.item(0, "prediction_hash") == prediction.hash


def test_option_request_fanout_preserves_each_prediction_lineage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from case_studies.sp500_options import _htm_backtest, research_workflow
    from case_studies.utils import cv_window

    study = _study(tmp_path)
    predictions = (
        _prediction(study, execution_tier="preview", alpha=1.0),
        _prediction(study, execution_tier="preview", alpha=2.0),
    )
    labels_dir = study.root / "labels"
    raw_dir = tmp_path / "raw"
    labels_dir.mkdir()
    _contract_returns().write_parquet(labels_dir / "contract_returns.parquet")
    _write_raw_options(raw_dir)
    monkeypatch.setattr(research_workflow, "option_data_paths", lambda: (labels_dir, raw_dir))
    monkeypatch.setattr(_htm_backtest, "option_data_paths", lambda: (labels_dir, raw_dir))
    monkeypatch.setattr(cv_window, "canonical_window", lambda *args, **kwargs: None)
    prices = pl.DataFrame(
        {
            "symbol": ["A"],
            "timestamp": [datetime(2024, 1, 5)],
            "open": [100.0],
            "high": [101.0],
            "low": [99.0],
            "close": [100.0],
            "volume": [1000],
        }
    )
    signal = {"method": "equal_weight_top_k", "top_k": 1}
    digest = value_digest(
        research_workflow.resolve_short_straddle_decisions(
            predictions[0],
            prices=prices,
            signal=signal,
        )
    )
    monkeypatch.setattr(research_workflow, "load_backtest_prices_for", lambda *a, **k: prices)
    monkeypatch.setattr(
        research_workflow,
        "_clean_replay_digests",
        lambda *_args, **_kwargs: {"first": digest, "second": digest},
    )
    requests = strategy_request_frame(
        [
            {
                "request_name": name,
                "prediction_hash": prediction.hash,
                "label": "ret_to_expiry",
                "signal": signal,
                "allocation": None,
                "risk": None,
                "costs": None,
            }
            for name, prediction in zip(("first", "second"), predictions, strict=True)
        ]
    )

    execution = run_official_backtest_requests(study, requests, population_name=None)

    assert len(execution.results) == 2
    assert len({result.hash for result in execution.results}) == 2
    assert {result.registry_record()["prediction_hash"] for result in execution.results} == {
        prediction.hash for prediction in predictions
    }


def test_unsupported_option_overrides_fail_before_backtesting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from case_studies.sp500_options import _htm_backtest, research_workflow

    study = _study(tmp_path)
    prediction = _prediction(study)
    labels_dir = tmp_path / "labels"
    raw_dir = tmp_path / "raw"
    labels_dir.mkdir()
    _contract_returns().write_parquet(labels_dir / "contract_returns.parquet")
    _write_raw_options(raw_dir)
    monkeypatch.setattr(research_workflow, "option_data_paths", lambda: (labels_dir, raw_dir))
    monkeypatch.setattr(_htm_backtest, "option_data_paths", lambda: (labels_dir, raw_dir))
    prices = pl.DataFrame(
        {
            "symbol": ["A"],
            "timestamp": [datetime(2024, 1, 5)],
            "open": [100.0],
            "high": [101.0],
            "low": [99.0],
            "close": [100.0],
            "volume": [1000],
        }
    )
    signal = {"method": "equal_weight_top_k", "top_k": 1}
    decision = publish_short_straddle_decisions(prediction, prices=prices, signal=signal)

    with pytest.raises(ValueError, match="does not support risk overlays"):
        study.strategy(
            prediction=prediction,
            signal=signal,
            risk={"method": "vol_target"},
            decision=decision,
        ).resolve(prices=prices)
    with pytest.raises(ValueError, match="generic costs are unsupported"):
        study.strategy(
            prediction=prediction,
            signal=signal,
            costs={"model": "percentage", "commission_bps": 1.0, "slippage_bps": 1.0},
            decision=decision,
        ).resolve(prices=prices)

    assert study.backtests.table(include_preview=True).is_empty()


def test_official_population_is_snapshotted_before_option_execution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from case_studies.research.strategy import Strategy
    from case_studies.sp500_options import _htm_backtest, research_workflow
    from case_studies.utils import cv_window

    study = _study(tmp_path)
    prediction = _prediction(study)
    labels_dir = study.root / "labels"
    raw_dir = tmp_path / "raw"
    labels_dir.mkdir()
    _contract_returns().write_parquet(labels_dir / "contract_returns.parquet")
    _write_raw_options(raw_dir)
    monkeypatch.setattr(research_workflow, "option_data_paths", lambda: (labels_dir, raw_dir))
    monkeypatch.setattr(_htm_backtest, "option_data_paths", lambda: (labels_dir, raw_dir))
    monkeypatch.setattr(cv_window, "canonical_window", lambda *args, **kwargs: None)
    prices = pl.DataFrame(
        {
            "symbol": ["A"],
            "timestamp": [datetime(2024, 1, 5)],
            "open": [100.0],
            "high": [101.0],
            "low": [99.0],
            "close": [100.0],
            "volume": [1000],
        }
    )
    monkeypatch.setattr(research_workflow, "load_backtest_prices_for", lambda *a, **k: prices)
    population_name = "sp500-options-test-population"

    def fail_after_snapshot(self, **kwargs):
        del self, kwargs
        population = OfficialPopulation.one(study, name=population_name)
        assert len(population.members) == 1
        raise RuntimeError("injected option execution failure")

    monkeypatch.setattr(Strategy, "run", fail_after_snapshot)
    requests = strategy_request_frame(
        [
            {
                "request_name": "liquid-top-1",
                "prediction_hash": prediction.hash,
                "label": "ret_to_expiry",
                "signal": {"method": "equal_weight_top_k", "top_k": 1},
                "allocation": None,
                "risk": None,
                "costs": None,
            }
        ]
    )

    with pytest.raises(RuntimeError, match="injected option execution failure"):
        run_official_backtest_requests(study, requests, population_name=population_name)

    population = OfficialPopulation.one(study, name=population_name)
    with pytest.raises(ValueError, match="incomplete"):
        population.require_complete()


def _equal_weight_cohorts() -> pl.DataFrame:
    # 中文说明
    # 同一天等权开仓两只得分不同的标的。
    """Two symbols entered on one date at equal weight, with unequal scores."""
    return pl.DataFrame(
        {
            "timestamp": [date(2024, 1, 5), date(2024, 1, 5)],
            "symbol": ["A", "B"],
            "y_score": [0.3, 0.1],
            "weight": [0.5, 0.5],
        }
    )


def test_score_weighted_allocation_reweights_an_equal_weight_entry(tmp_path: Path) -> None:
    # 中文说明
    # 即使信号按等权选入，配置器也应根据分数定仓。
    #
    # 配置扫描用同一基线比较多种加权规则，完整复制基线信号，所以 `score_weighted` 必须自行计算权重。若直接读信号上的权重，运行实际等权，却按分数加权发布。
    """The allocator sizes by score even when the signal selected at equal weight.

    The allocator sweep pairs one baseline against several weighting rules and copies
    the baseline's signal verbatim, so `score_weighted` has to compute its own weights.
    Reading them off the signal made the run realize equal weight while being published
    as score-weighted.
    """
    weighted = _apply_cohort_allocator(
        _equal_weight_cohorts(),
        tmp_path,
        {"method": "score_weighted", "top_k": 2},
    )

    weights = dict(zip(weighted["symbol"], weighted["weight"], strict=True))
    assert weights["A"] == pytest.approx(0.75)
    assert weights["B"] == pytest.approx(0.25)


def test_allocator_weights_do_not_depend_on_the_order_the_cohorts_arrive_in(
    tmp_path: Path,
) -> None:
    # 中文说明
    # 相同候选组以两种顺序列出，算出的权重必须相同。
    #
    # `score_weighted` 将各项分数除以当日分数总和。浮点加法不满足结合律，若求和次序跟随数据行次序，差别就会进入权重。这些行经过 `unique`，其输出次序取决于哈希去重。过去同一请求在两次运行中会生成两组不同的决策，而 `run_official_backtest_requests` 的全新进程重放恰会拒绝。
    #
    # 各分数差距足够大，总和相差一个 ULP 就能反映在权重中，因此必须精确比较。
    """The same cohort, listed in two orders, has to size to the same numbers.

    `score_weighted` divides each score by the sum of the scores on that date, and
    floating-point addition is not associative, so a summation order that follows the
    row order puts the difference in the weights. The rows reach the allocator through
    a `unique`, which returns them in whatever order its hash pass produced. That made
    one request resolve to two different decision sets on two runs, and the
    clean-process replay in `run_official_backtest_requests` refuses exactly that.

    The scores are spread far enough apart that one ULP of the sum is visible in the
    weights, which is why this compares exactly rather than approximately.
    """
    cohorts = pl.DataFrame(
        {
            "timestamp": [date(2024, 1, 5)] * 4,
            "symbol": ["D", "C", "B", "A"],
            "y_score": [1e16, 1.0, 1.0, 1.0],
            "weight": [0.25] * 4,
        }
    )
    spec = {"method": "score_weighted", "top_k": 4}

    forward = _apply_cohort_allocator(cohorts, tmp_path, spec)
    reversed_rows = _apply_cohort_allocator(cohorts.reverse(), tmp_path, spec)

    as_map = lambda frame: dict(zip(frame["symbol"], frame["weight"], strict=True))  # noqa: E731
    assert as_map(forward) == as_map(reversed_rows)


def test_equal_weight_allocation_leaves_the_signal_weights_alone(tmp_path: Path) -> None:
    cohorts = _equal_weight_cohorts()
    unchanged = _apply_cohort_allocator(cohorts, tmp_path, {"method": "equal_weight"})

    assert unchanged.equals(cohorts)


def test_conformal_weighted_allocation_is_dispatched_not_refused(tmp_path: Path) -> None:
    # 中文说明
    # 已声明的配置器菜单列出 `conformal_weighted`，故此路径必须能执行它。
    #
    # 缺少预测哈希就没有可用来定仓的校准宽度，错误应明确说明这一点，不能误报方法不受支持。
    """The declared allocator menu lists `conformal_weighted`, so the path must run it.

    Without a prediction hash there are no calibrated widths to size by, and the
    failure has to say that rather than report the method as unsupported.
    """
    with pytest.raises(ValueError, match="must pass prediction_hash"):
        _apply_cohort_allocator(
            _equal_weight_cohorts(),
            tmp_path,
            {"method": "conformal_weighted", "top_k": 2},
        )


def test_a_lifecycle_gap_does_not_shape_the_decision_universe(tmp_path: Path) -> None:
    # 中文说明
    # 决策日之后的报价缺口不能影响决策日可参与排名的候选。
    #
    # 筛查从建仓至到期的两腿期权链，因此看的是决策之后的数据。用两个候选展示这点：A 分数较高但有缺口，B 分数低但完整。若在排名前筛查，会剔除 A 而把名额转给 B；在选定后筛查，仍保留 A 为第一名，同时说明其生命周期数据不足以核算。
    """A quote gap after the decision date must not decide what could be ranked on it.

    The screen reads the paired chain from entry through expiration, so every date it looks at
    is later than the decision it would filter. Two candidates make the difference visible: A
    scores higher and has the gap, B scores lower and is complete. A screen that ran before the
    ranking would drop A and hand the cohort to B; running it on the selection keeps A ranked
    first and reports that its lifecycle cannot be accounted for.
    """
    raw_dir = tmp_path / "raw"
    _write_raw_options(raw_dir)
    chain = pl.read_parquet(raw_dir / "year=2024.parquet")
    runner_up = chain.with_columns(symbol=pl.lit("B"))
    # 从 A 的一个交易日删除一腿。由于该交易日仍在期权链中，缺口属于该合约，而非所有合约共同的日历空档。
    gap = (pl.col("date") == date(2024, 1, 9)) & (pl.col("call_put") == "C")
    pl.concat([chain.filter(~gap), runner_up]).write_parquet(raw_dir / "year=2024.parquet")

    predictions = pl.concat(
        [_predictions(), _predictions().with_columns(symbol=pl.lit("B"), y_score=pl.lit(0.1))]
    )
    contract_returns = pl.concat(
        [_contract_returns(), _contract_returns().with_columns(symbol=pl.lit("B"))]
    )

    ranked = _select_cohorts(predictions, contract_returns, top_k=1)
    assert ranked.get_column("symbol").to_list() == ["A"]

    with pytest.raises(ValueError, match="complete paired lifecycle") as refusal:
        _select_cohorts(predictions, contract_returns, top_k=1, raw_options_dir=raw_dir)
    # 筛查拒绝的是 A 所属的候选组，证明并未把原有排名名额给次优者。
    assert "'symbol': 'A'" in str(refusal.value)


def _chain_with_a_terminated_contract(raw_dir: Path) -> None:
    # 中文说明
    # A 仅在建仓当日有报价，B 在整个期间一直有报价。
    #
    # 这是公司行为可能在期权链中留下的形状：合约变更为切片里未包含的调整后执行价，原合约的报价中止且不再恢复。2024-01-09 与到期日仍在日历上，因为 B 在这两天都有报价。
    #
    # 设置 A 在 2024-01-08 后停止报价，而不是 2024-01-09 后。这样，按首个无报价日记账的平仓严格位于持有期内。若晚一天中止，平仓就会落在到期日，测试无法从日期区分强制平仓与现金结算。
    """A is quoted on its entry session only; B is quoted throughout.

    That is the shape a corporate action leaves in this chain: the contract is adjusted onto a
    strike the slice does not carry, so its quotes stop and never resume. The calendar still
    holds 2024-01-09 and the expiration session, because B is quoted on both.

    A stops after 2024-01-08 rather than after 2024-01-09 so that the session the exit is booked
    on, the first with no quote, falls strictly inside the holding period. Stopping a day later
    would put it on the expiration session itself, where a liquidation and a cash settlement
    would be indistinguishable by date and the test could not tell which rule had fired.
    """
    _write_raw_options(raw_dir)
    chain = pl.read_parquet(raw_dir / "year=2024.parquet")
    runner_up = chain.with_columns(symbol=pl.lit("B"))
    ended = chain.filter(pl.col("date") < date(2024, 1, 9))
    pl.concat([ended, runner_up]).write_parquet(raw_dir / "year=2024.parquet")


def _two_names() -> tuple[pl.DataFrame, pl.DataFrame]:
    predictions = pl.concat(
        [_predictions(), _predictions().with_columns(symbol=pl.lit("B"), y_score=pl.lit(0.1))]
    )
    contract_returns = pl.concat(
        [_contract_returns(), _contract_returns().with_columns(symbol=pl.lit("B"))]
    )
    return predictions, contract_returns


def test_a_contract_ended_by_a_corporate_action_is_liquidated_not_settled(
    tmp_path: Path,
) -> None:
    # 中文说明
    # 应先建仓，再在报价终止时买回平仓。
    #
    # A 得分高于 B，但到期前合约停止报价。这可能是公司行为引起的；调整后执行价对应的实际头寸仍存在，却不在本切片范围内。若因此拒绝最初建仓，会用入场时未知的事件筛选实际组合，连同事件前取得的损益也一并丢弃。
    #
    # 此处*不是*现金结算。真正的结算发生在到期日，按内在价值，无交易对手。这里属于按期权链最后一次估值进行的交易，核算时必须扣除相应成本。
    #
    # 平仓日期取首个无报价日。在最后一个有报价的交易日，持仓者既无理由行动，也不知道那是最后报价，要到次日才会发现。把日期提前一天就是事后选退出时点，正是检查所反对的做法。
    """The position is opened, then bought back where the quotes stop. It is not withheld.

    A outscores B and its contract stops being quoted before expiration, which is what a
    corporate action leaves in this chain: the position continues under an adjusted strike the
    slice does not carry. Withholding the position would condition the realized portfolio on an
    event nobody knew about at entry and would throw away the P&L it earned before that event.

    What it is *not* is a cash settlement. Settlement happens at expiration, at intrinsic,
    against no counterparty. This is a trade against the last mark the chain carried, and the
    accounting has to charge it as one.

    The exit is dated to the first session with no quote, not to the last session with one. On
    the last quoted session the holder has no reason to act and no way to know it was the last;
    they learn that the following morning. Dating it a day earlier picks the exit date with
    hindsight, which is what the gate objected to.
    """
    raw_dir = tmp_path / "raw"
    _chain_with_a_terminated_contract(raw_dir)
    predictions, contract_returns = _two_names()

    cohorts = _select_cohorts(predictions, contract_returns, top_k=1, raw_options_dir=raw_dir)
    assert cohorts.get_column("symbol").to_list() == ["A"]

    lifecycle = _load_option_lifecycle(cohorts, raw_dir)
    ended = lifecycle.filter(pl.col("liquidated"))
    assert ended.get_column("date").to_list() == [date(2024, 1, 9)]
    assert ended.get_column("date").item() < ended.get_column("expiration").item()
    # 按前一交易日的估值记账，故平仓行沿用 2024-01-08 的报价，不为无人报价的日期编造新价。
    prior = lifecycle.filter(pl.col("date") == date(2024, 1, 8))
    assert ended.get_column("call_mid").item() == prior.get_column("call_mid").item()
    assert ended.get_column("call_ask").item() == prior.get_column("call_ask").item()
    assert ended.get_column("put_mid").item() == prior.get_column("put_mid").item()
    # 买回平仓后的跨式头寸，在随后交易日不再有 delta 敞口。
    assert ended.get_column("instr_delta").item() == 0.0
    # 没有持仓存续至到期，因此没有到期结算。
    assert lifecycle.filter(pl.col("cash_settled")).is_empty()


def test_a_liquidated_contract_pays_the_exit_spread(tmp_path: Path) -> None:
    # 中文说明
    # 参照上一交易日估值买回平仓，与其他退出交易一样需要支付价差。
    #
    # 过去按中点免费退出，使不再有报价的头寸反而比主动退出的头寸更便宜，这就是缺陷。
    """A buy-to-close against the previous session's mark costs the spread, like any other exit.

    Marking it out at the midpoint for free was the defect: it made a position the market
    stopped quoting cheaper to leave than one the strategy chose to leave, which is backwards.
    """
    raw_dir = tmp_path / "raw"
    _chain_with_a_terminated_contract(raw_dir)
    predictions, contract_returns = _two_names()

    cohorts = _select_cohorts(predictions, contract_returns, top_k=1, raw_options_dir=raw_dir)
    lifecycle = _load_option_lifecycle(cohorts, raw_dir)
    daily = _compute_cohort_daily_pnl(
        cohorts,
        lifecycle,
        delta_hedge=False,
        hedge_spread_bps=0.0,
        equity_commission_per_share=0.0,
        option_commission_per_contract=0.0,
        delta_threshold=0.1,
    )
    charged = daily.filter(pl.col("exit_cost_norm") > 0.0)
    assert charged.get_column("date").to_list() == [date(2024, 1, 9)]
    assert charged.get_column("liquidated").to_list() == [True]


def test_a_fully_unquoted_row_is_a_termination_not_an_invalid_quote(tmp_path: Path) -> None:
    # 中文说明
    # 供应方保留记录行，仅将价格留空。
    #
    # 这是 `_price_end_of_session_quotes` 文档说明并有意保留的格式，验证窗口内有 1,705 行如此。其他终止测试改为删除整行，虽会经另一条路径触发同一生命周期逻辑，却无法发现验证步骤在到达该逻辑前就拒绝空值的问题。本测试使用实际期权链的结构。
    """The vendor writes the row and nulls its prices; it does not delete the row.

    That is the representation `_price_end_of_session_quotes` documents and deliberately leaves
    alone - 1,705 such rows in the validation window. The other termination tests delete rows
    instead, which reaches the same lifecycle logic by a different path and so cannot catch a
    validation step that rejects nulls before that logic runs. This one uses the shape the
    chain actually carries.
    """
    raw_dir = tmp_path / "raw"
    _write_raw_options(raw_dir)
    chain = pl.read_parquet(raw_dir / "year=2024.parquet")
    runner_up = chain.with_columns(symbol=pl.lit("B"))
    stops = pl.col("symbol") == "A"
    after_entry = pl.col("date") > date(2024, 1, 8)
    nulled = chain.with_columns(
        [
            pl.when(stops & after_entry)
            .then(pl.lit(None, dtype=chain.schema[column]))
            .otherwise(pl.col(column))
            .alias(column)
            for column in ("mid_price", "bid", "ask", "delta", "underlying_price")
        ]
    )
    pl.concat([nulled, runner_up]).write_parquet(raw_dir / "year=2024.parquet")
    predictions, contract_returns = _two_names()

    cohorts = _select_cohorts(predictions, contract_returns, top_k=1, raw_options_dir=raw_dir)
    assert cohorts.get_column("symbol").to_list() == ["A"]

    lifecycle = _load_option_lifecycle(cohorts, raw_dir)
    ended = lifecycle.filter(pl.col("liquidated"))
    assert ended.get_column("date").to_list() == [date(2024, 1, 9)]
    assert lifecycle.filter(pl.col("cash_settled")).is_empty()


def test_a_liquidation_marks_the_hedge_at_that_sessions_own_close(tmp_path: Path) -> None:
    # 中文说明
    # 期权按前次估值退出，但股票不应沿用前次收盘。
    #
    # 规则 3 依期权链最后估值平掉跨式组合，因为平仓日期权无可用于交易的报价。标的股票仍正常交易，因此剩余对冲头寸应按当日收盘平掉。若沿用前收盘价，就会悄悄将股票可能已发生变化的当天对冲损益置零，造成实质性核算错误。
    #
    # 已选合约停止报价；同一标的上策略未持有的另一份合约多报价一个交易日，因此仍能取得当日收盘价。这符合每份合约都记录标的价的实际期权链结构。标的在到期日前离开期权链，到期日没有结算价格，头寸在此前的平仓时终止。
    """The option exits at the previous mark; the stock does not.

    Rule 3 exits the straddle against the last mark the chain carried, because on the
    liquidation session there is no option quote to trade against. The underlying has no such
    problem - it is still trading, and the retained hedge is unwound into that day's close.
    Carrying the previous close forward instead would silently zero the hedge's P&L on a
    session the stock may well have moved, which is a real mis-accounting rather than a
    convention.

    The selected contract stops being quoted; a second contract on the same underlying, which
    the strategy does not hold, keeps quoting for one more session. That is where the close
    comes from, and it is how the chain is actually shaped - the underlying price is written
    on every contract. The name leaves the chain before its expiration session, so no
    settlement price exists there and the position ends at the liquidation instead.
    """
    raw_dir = tmp_path / "raw"
    _write_raw_options(raw_dir)
    chain = pl.read_parquet(raw_dir / "year=2024.parquet")
    # 同一标的上执行价永不会被策略选中的另一份合约。
    neighbour = chain.filter(
        (pl.col("symbol") == "A") & (pl.col("date") < date(2024, 1, 10))
    ).with_columns(strike=pl.lit(105.0))
    runner_up = chain.with_columns(symbol=pl.lit("B"))
    held = chain.filter(pl.col("date") < date(2024, 1, 9))
    pl.concat([held, neighbour, runner_up]).write_parquet(raw_dir / "year=2024.parquet")
    predictions, contract_returns = _two_names()

    cohorts = _select_cohorts(predictions, contract_returns, top_k=1, raw_options_dir=raw_dir)
    assert cohorts.get_column("symbol").to_list() == ["A"]

    lifecycle = _load_option_lifecycle(cohorts, raw_dir)
    ended = lifecycle.filter(pl.col("liquidated"))
    assert ended.get_column("date").to_list() == [date(2024, 1, 9)]
    # 2024-01-09 的收盘价为 102.0，上一交易日为 100.0。期权两腿仍取前一交易日的报价，因为买回平仓采用该估值。
    assert ended.get_column("underlying_price").item() == pytest.approx(102.0)
    assert ended.get_column("call_mid").item() == pytest.approx(6.0)
    assert ended.get_column("put_mid").item() == pytest.approx(4.0)


def test_an_unquoted_expiration_session_still_settles_against_the_underlying(
    tmp_path: Path,
) -> None:
    # 中文说明
    # 持有至到期的跨式组合按内在价值结算，无论到期时两条腿是否有报价。
    #
    # 内在价值由标的收盘价和执行价决定，因此即使数据供应方在到期交易日前停止为该合约报价，停报本身也不会使结算缺少所需信息。过去只从有报价的期权腿读取结算价格，结果头寸被转入平仓流程，按上一交易日的期权估值记账退出。该估值取自随后那段价格变动之前，而头寸在价格变动期间一直持有，到平仓时谁也无法按那个价格成交。
    #
    # 所持合约在到期交易日没有报价，但同一标的还有一份执行价不会被策略选中的合约，其记录仍载有当日的标的收盘价。
    """A straddle held to expiry settles at intrinsic whether or not its legs were quoted.

    Intrinsic value is a function of the underlying close and the strike, so a vendor that
    stopped quoting the contract before its expiration session withholds nothing the
    settlement needs. Reading the settlement price only off a quoted leg sent the position to
    the liquidation path instead, which books the exit at the previous session's option mark -
    a mark taken before the move the position was held through, and one nobody could have
    traded at.

    The held contract goes unquoted on its expiration session; a contract on the same name at
    a strike the strategy never selects still carries that session's underlying close.
    """
    raw_dir = tmp_path / "raw"
    _write_raw_options(raw_dir)
    chain = pl.read_parquet(raw_dir / "year=2024.parquet")
    neighbour = chain.filter(pl.col("symbol") == "A").with_columns(strike=pl.lit(105.0))
    runner_up = chain.with_columns(symbol=pl.lit("B"))
    held = chain.filter(pl.col("date") < date(2024, 1, 10))
    pl.concat([held, neighbour, runner_up]).write_parquet(raw_dir / "year=2024.parquet")
    predictions, contract_returns = _two_names()

    cohorts = _select_cohorts(predictions, contract_returns, top_k=1, raw_options_dir=raw_dir)
    assert cohorts.get_column("symbol").to_list() == ["A"]

    lifecycle = _load_option_lifecycle(cohorts, raw_dir)
    assert lifecycle.filter(pl.col("liquidated")).is_empty()
    settled = lifecycle.filter(pl.col("cash_settled"))
    assert settled.get_column("date").to_list() == [date(2024, 1, 10)]
    # 到期收盘为 101.0，执行价 100.0，因此看涨期权结算 1.0，看跌为零。若误入平仓路径，就会按前日两腿的 5.5、3.5 入账。
    assert settled.get_column("underlying_price").item() == pytest.approx(101.0)
    assert settled.get_column("call_mid").item() == pytest.approx(1.0)
    assert settled.get_column("put_mid").item() == pytest.approx(0.0)
    assert settled.get_column("call_delta").item() == pytest.approx(0.0)
    assert settled.get_column("put_delta").item() == pytest.approx(0.0)


def test_a_position_survives_an_interior_session_nobody_quoted(tmp_path: Path) -> None:
    # 中文说明
    # 生命周期中间的缺口只表示当日无法估值，头寸仍应存续。
    #
    # 这里有意做端到端测试。候选选择已允许生命周期中间有缺口的合约，生命周期逻辑却曾拒绝它，导致同样数据先通过选择、后来运行中断。只测 `_select_cohorts` 检不出来，所以这里加载生命周期并跨过缺口计算每日损益。
    #
    # 不为缺少报价的交易日编造数值，只是当日不更新估值，将跨过缺口的变动在报价恢复时确认。本例中恢复时已到期，跨式组合按内在价值结算。
    """A gap in the middle of a life is an unmarked session, not the end of the position.

    This is the end-to-end version deliberately: cohort selection already accepted a contract
    with an interior gap, and the lifecycle then refused it, so the two disagreed about the same
    data and a run could pass selection and die later. Stopping at `_select_cohorts` would not
    have caught that. The test therefore loads the lifecycle and computes the daily P&L across
    the gap.

    Nothing is invented for the unquoted session. The position simply is not remarked, so the
    move across the gap is recognised on the session quotes resume - which here is expiration,
    where the straddle settles at intrinsic.
    """
    raw_dir = tmp_path / "raw"
    _write_raw_options(raw_dir)
    chain = pl.read_parquet(raw_dir / "year=2024.parquet")
    # B 使日历保持完整；A 仅在中间一个交易日的两条腿均缺失。
    runner_up = chain.with_columns(symbol=pl.lit("B"))
    gapped = chain.filter(pl.col("date") != date(2024, 1, 9))
    pl.concat([gapped, runner_up]).write_parquet(raw_dir / "year=2024.parquet")
    predictions, contract_returns = _two_names()

    cohorts = _select_cohorts(predictions, contract_returns, top_k=1, raw_options_dir=raw_dir)
    assert cohorts.get_column("symbol").to_list() == ["A"]

    lifecycle = _load_option_lifecycle(cohorts, raw_dir)
    assert lifecycle.get_column("date").to_list() == [date(2024, 1, 8), date(2024, 1, 10)]
    # 合约存续到期，故执行结算。随后填上的缺口不构成平仓。
    assert lifecycle.filter(pl.col("liquidated")).is_empty()
    assert lifecycle.filter(pl.col("cash_settled")).get_column("date").to_list() == [
        date(2024, 1, 10)
    ]

    daily = _compute_cohort_daily_pnl(
        cohorts,
        lifecycle,
        delta_hedge=False,
        hedge_spread_bps=0.0,
        equity_commission_per_share=0.0,
        option_commission_per_contract=0.0,
        delta_threshold=0.1,
    )
    assert daily.height == 2
    # 现金结算不是交易，因此不收退出成本。
    assert daily.get_column("exit_cost_norm").to_list() == pytest.approx([0.0, 0.0])
    # 开仓跨式组合为 6.0 + 4.0 = 10.0；结算为 max(101 - 100, 0) + 0 = 1.0。空头赚取全部 9.0 的下跌，在报价恢复的交易日确认。
    assert daily.get_column("premium_pnl_norm").to_list() == pytest.approx([0.0, 0.9])


def test_expiration_settles_from_whichever_leg_the_chain_still_quotes(tmp_path: Path) -> None:
    # 中文说明
    # 内在价值需要标的价格和执行价，而任一条腿的记录均带有标的价格。
    #
    # 若到期时强制要求两腿齐全，期权链停止为无价值的一腿报价时就会丢掉结算行，而它恰恰常在此时停止。于是头寸无法结束，运行只能将其截断或报错，原因却是一条根本无需读取其价格的腿。
    """Intrinsic needs the underlying and the strike, and either leg carries the underlying.

    Requiring a pair at expiration dropped the settlement row whenever the chain stopped
    quoting the worthless leg, which is exactly when it tends to stop. The position then had no
    end and the run either truncated it or refused it, for a leg whose price is not read.
    """
    raw_dir = tmp_path / "raw"
    _write_raw_options(raw_dir)
    chain = pl.read_parquet(raw_dir / "year=2024.parquet")
    single_leg = chain.filter(
        ~((pl.col("date") == date(2024, 1, 10)) & (pl.col("call_put") == "P"))
    )
    single_leg.write_parquet(raw_dir / "year=2024.parquet")
    cohorts = _select_cohorts(_predictions(), _contract_returns(), top_k=1)

    lifecycle = _load_option_lifecycle(cohorts, raw_dir)
    settled = lifecycle.filter(pl.col("cash_settled"))
    assert settled.get_column("date").to_list() == [date(2024, 1, 10)]
    # 应由标的和执行价按内在价值结算，不能使用仅存期权腿的报价。
    assert settled.get_column("call_mid").item() == pytest.approx(1.0)
    assert settled.get_column("put_mid").item() == pytest.approx(0.0)
    assert lifecycle.filter(pl.col("liquidated")).is_empty()


def test_a_position_that_can_be_neither_settled_nor_liquidated_stops_the_run(
    tmp_path: Path,
) -> None:
    # 中文说明
    # 规则 4：拒绝执行，不能丢掉该头寸后报告剩余组合。
    #
    # 忽略它会发布一个静默剔除真实持仓的组合，与事后给幸存头寸重新分配权重造成同样的错误。
    """Rule 4: refuse, rather than drop the position and report the rest.

    Dropping it would publish a portfolio that silently excluded a position the strategy held,
    which is the same defect as reweighting the survivors, arrived at by omission.
    """
    raw_dir = tmp_path / "raw"
    _write_raw_options(raw_dir)
    chain = pl.read_parquet(raw_dir / "year=2024.parquet")
    # 所有标的的期权链均在到期前中止，所以没有更晚的交易日可记平仓，也没有到期日可供结算。
    truncated = chain.filter(pl.col("date") < date(2024, 1, 10))
    truncated.write_parquet(raw_dir / "year=2024.parquet")
    cohorts = _select_cohorts(_predictions(), _contract_returns(), top_k=1)

    with pytest.raises(ValueError, match="neither settled at expiration nor liquidated"):
        _load_option_lifecycle(cohorts, raw_dir)


def test_a_corporate_action_does_not_reweight_the_names_beside_it(tmp_path: Path) -> None:
    # 中文说明
    # 无论后来发生什么，候选组各持仓的权重都应以决策日所定为准。
    #
    # k=2 时两只标的都入选，A 的合约后来因公司行为而结束。若丢掉 A 并把它的一半权重转给 B，就会根据建组时未知的信息给 B 定仓，并报告一个集中于事后幸存者的组合。两者均应保留各自的一半。
    """The cohort's weights are the ones the decision date set, whatever happens afterwards.

    Both names are selected at k=2 and A's contract is ended by a corporate action. Dropping A
    and handing its half to B would size B on information that did not exist when the cohort
    was formed, and would report a portfolio concentrated in the name that happened to survive.
    Each still carries a half.
    """
    raw_dir = tmp_path / "raw"
    _chain_with_a_terminated_contract(raw_dir)
    predictions, contract_returns = _two_names()

    cohorts = _select_cohorts(predictions, contract_returns, top_k=2, raw_options_dir=raw_dir)

    assert sorted(cohorts.get_column("symbol").to_list()) == ["A", "B"]
    assert cohorts.get_column("weight").to_list() == [0.5, 0.5]


def test_a_session_the_contract_is_not_quoted_on_is_not_a_defect(tmp_path: Path) -> None:
    # 中文说明
    # 公司行为可能使一份合约从期权链中消失一个交易日，随后又出现。
    #
    # PFE 是实际例子：除分拆生效日外，从开仓到到期都有报价。当天无法给头寸估值，但合约未终止、数据链也未损坏，所以不能像当日缺少一条腿那样报错。
    """A corporate action can take a contract out of the chain for one session and give it back.

    PFE is the live case: its contract is quoted from entry to expiration except on the day its
    spinoff took effect. There is no quote to mark the position at on that session, but the
    contract is intact and nothing about the chain is broken, so this must not raise the way a
    chain that lost one leg of a session does.
    """
    raw_dir = tmp_path / "raw"
    _write_raw_options(raw_dir)
    chain = pl.read_parquet(raw_dir / "year=2024.parquet")
    runner_up = chain.with_columns(symbol=pl.lit("B"))
    # 移除中间一个交易日的两条腿，表示整份合约暂缺。
    interior = chain.filter(pl.col("date") != date(2024, 1, 9))
    pl.concat([interior, runner_up]).write_parquet(raw_dir / "year=2024.parquet")
    predictions, contract_returns = _two_names()

    cohorts = _select_cohorts(predictions, contract_returns, top_k=2, raw_options_dir=raw_dir)

    assert sorted(cohorts.get_column("symbol").to_list()) == ["A", "B"]


def test_a_missing_entry_quote_does_not_shape_the_decision_universe() -> None:
    # 中文说明
    # 决策日之后交易日的报价不能决定原来哪些标的有资格排名。
    #
    # A 的分数高于 B，但缺少入场日看涨期权报价。若排名前剔除 A，就会无声地将名额让给 B。仍应选中 A，再具体说明因 A 无法成交而拒绝执行。
    """The quote read on the session after the decision cannot decide what was rankable.

    A outscores B and has no entry call quote. Dropping A before the ranking would hand the
    cohort to B and say nothing; the selection must still be A's, and the refusal must name it.
    """
    predictions = pl.concat(
        [_predictions(), _predictions().with_columns(symbol=pl.lit("B"), y_score=pl.lit(0.1))]
    )
    contract_returns = pl.concat(
        [
            _contract_returns().with_columns(entry_call_mid=pl.lit(None, dtype=pl.Float64)),
            _contract_returns().with_columns(symbol=pl.lit("B")),
        ]
    )

    with pytest.raises(ValueError, match="no complete entry quote") as refusal:
        _select_cohorts(predictions, contract_returns, top_k=1)
    assert "'symbol': 'A'" in str(refusal.value)


def _week_of_candidates(sessions: list[date]) -> pl.DataFrame:
    # 中文说明
    # 构造合约收益产物，在每个指定决策日放入一个候选。
    """A contract-returns artifact with one candidate on each of the given decision dates."""
    return pl.DataFrame(
        {
            "feature_date": sessions,
            "symbol": ["A"] * len(sessions),
            "strike": [100.0] * len(sessions),
            "expiration": [date(2024, 1, 19)] * len(sessions),
            "entry_date": [date(2024, 1, 16)] * len(sessions),
            "entry_straddle_mid": [10.0] * len(sessions),
        }
    )


def test_the_displayed_calendar_follows_the_schedule_the_predictions_resolve(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 中文说明
    # 若某组预测未覆盖至周五，则在周四进入，表中也应如此报告。
    #
    # 引擎依据传入的预测数据框解析 ``weekly_friday``，因此缺少周五预测的一周会在周四再平衡。若从完整合约产物读取日程，就会错误显示回测未建仓的周五，反而漏掉真正建仓的周四。
    """A prediction set that stops short of Friday enters on Thursday, and the table says so.

    The engine resolves ``weekly_friday`` from the prediction frame it is handed, so a week
    whose Friday is absent from the predictions rebalances on the Thursday. Reading the
    schedule off the complete contract artifact instead would display the Friday - a session
    no backtest here enters on - and hide the Thursday it does.
    """
    from case_studies.sp500_options import research_workflow

    study = _study(tmp_path)
    spec = _resolved_spec(alpha=1.0)
    spec["label"] = "ret_to_expiry"
    training = study.results.register_training(spec)
    thursday, friday = date(2024, 1, 11), date(2024, 1, 12)
    frame = pl.DataFrame(
        {
            "symbol": ["A", "A"],
            "timestamp": [datetime(2024, 1, 10), datetime(2024, 1, 11)],
            "fold": [0, 0],
            "actual": [0.01, 0.02],
            "prediction": [0.02, 0.03],
        }
    )
    prediction = study.results.publish_predictions(
        training,
        checkpoint_kind="final",
        checkpoint_value=None,
        split="validation",
        predictions=frame,
        expected_keys=frame.select("symbol", "timestamp", "fold"),
    )

    labels_dir = tmp_path / "labels"
    labels_dir.mkdir()
    # 产物包含预测未覆盖到的周五。
    _week_of_candidates([date(2024, 1, 10), thursday, friday]).write_parquet(
        labels_dir / "contract_returns.parquet"
    )
    monkeypatch.setattr(
        research_workflow, "option_data_paths", lambda: (labels_dir, tmp_path / "raw")
    )

    decision_dates = option_decision_dates(
        study,
        [prediction.hash],
        prices=pl.DataFrame(
            {
                "symbol": ["A", "A"],
                "timestamp": [datetime(2024, 1, 10), datetime(2024, 1, 11)],
                "close": [100.0, 101.0],
            }
        ),
        signal={"universe_filter": "full"},
    )
    calendar = option_trade_calendar(decision_dates)

    assert decision_dates.to_list() == [thursday]
    assert calendar.get_column("decision_date").to_list() == [thursday]


def test_conformal_weighted_sizes_by_width_and_drops_uncalibrated_dates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 中文说明
    # 有校准数据的日期按区间宽度倒数加权；排除没有校准数据的日期。
    #
    # 若入场日早于首个校准窗口，就没有只由历史信息估出的宽度，无法用此法定仓。若默认改为等权，实际仍按配置器本来要替代的方式交易，却以保形加权发布。因此应从结果中移除这些组。
    """The calibrated dates get inverse-width weights; the uncalibrated one is removed.

    An entry date earlier than the first calibration window has no prior-only width, so it
    cannot be sized this way. Filling it with equal weight would publish a run as
    conformal-weighted while realizing the weighting the allocator exists to replace, so
    those cohorts leave the result instead.
    """
    from case_studies.utils import conformal

    prediction_hash = "conformalfixture01"
    calibrated, uncalibrated = date(2024, 1, 12), date(2024, 1, 5)
    widths_dir = tmp_path / "case" / "run_log" / "predictions" / prediction_hash
    widths_dir.mkdir(parents=True)
    pl.DataFrame(
        {
            "timestamp": [calibrated, calibrated],
            "symbol": ["A", "B"],
            # B 的区间宽度为另一个的三倍，故取得全组四分之一的权重。
            "width": [1.0, 3.0],
            "alpha": [conformal.DEFAULT_ALPHA, conformal.DEFAULT_ALPHA],
            "calibration_version": [conformal.CALIBRATION_VERSION] * 2,
        }
    ).write_parquet(widths_dir / "conformal_widths.parquet")
    monkeypatch.setattr(conformal, "get_case_study_dir", lambda _case: tmp_path / "case")

    cohorts = pl.DataFrame(
        {
            "timestamp": [uncalibrated, uncalibrated, calibrated, calibrated],
            "symbol": ["A", "B", "A", "B"],
            "y_score": [0.3, 0.1, 0.3, 0.1],
            "weight": [0.5, 0.5, 0.5, 0.5],
        }
    )

    sized = _apply_cohort_allocator(
        cohorts,
        tmp_path / "raw",
        {"method": "conformal_weighted", "top_k": 2, "floor_quantile": 0.0},
        prediction_hash=prediction_hash,
    )

    assert sized.get_column("timestamp").unique().to_list() == [calibrated]
    weights = dict(zip(sized["symbol"], sized["weight"], strict=True))
    assert weights["A"] == pytest.approx(0.75)
    assert weights["B"] == pytest.approx(0.25)


def test_a_pair_is_compared_on_the_dates_both_backtests_traded(tmp_path: Path) -> None:
    # 中文说明
    # 配置器若开始交易较晚，不能把跳过的时期也算作其表现。
    #
    # `conformal_weighted` 对缺少纯历史校准窗口的入场日没有权重，所以其收益序列晚于基线开始。直接比较各自登记的夏普比率会混合不同市场区间，须在双方共有的日期上重新计算。
    """An allocator that starts trading later is not credited with the period it skipped.

    `conformal_weighted` has no weight for an entry date with no prior-only calibration
    window, so its series starts later than the baseline it is built from. Reading each
    registered Sharpe compares two different stretches of market; both sides are recomputed
    on the dates they share.
    """
    from case_studies.utils.registry.registration import register_backtest_run

    study = _study(tmp_path)
    prediction = _prediction(study)
    sessions = [datetime(2024, 1, day) for day in range(2, 12)]
    # 基线在前半期亏钱、后半期赚钱。在全期比较所使用的基线，便与变体真正参与竞争的那一段基线不同。
    baseline_returns = [-0.05, -0.03, -0.06, -0.04, -0.05, 0.02, 0.03, 0.01, 0.04, 0.02]
    baseline_hash = register_backtest_run(
        "sp500_options",
        prediction.hash,
        {
            "execution_tier": "canonical",
            "strategy": {"signal": {"method": "equal_weight_top_k", "top_k": 1}},
        },
        stage="signal",
        returns=pl.DataFrame({"timestamp": sessions, "return": baseline_returns}),
        metrics={"sharpe": 0.1},
        case_dir=study.root,
    )
    variant_hash = register_backtest_run(
        "sp500_options",
        prediction.hash,
        {
            "execution_tier": "canonical",
            "strategy": {
                "signal": {"method": "equal_weight_top_k", "top_k": 1},
                "allocation": {"method": "conformal_weighted"},
            },
        },
        stage="allocation",
        returns=pl.DataFrame({"timestamp": sessions[5:], "return": [0.03, 0.05, 0.02, 0.06, 0.04]}),
        metrics={"sharpe": 5.0},
        case_dir=study.root,
    )

    paired = paired_sharpe_on_common_support(
        study,
        pl.DataFrame({"baseline_hash": [baseline_hash], "backtest_hash": [variant_hash]}),
    )

    row = paired.row(0, named=True)
    assert row["n_periods"] == 5
    assert row["baseline_periods"] == 10
    # 两侧都不能直接取登记指标：基线在自身十个交易日上的夏普比率为登记的 0.1，但与变体共有的五天恰是盈利的后半期。
    assert row["baseline_sharpe"] != pytest.approx(0.1)
    assert row["baseline_sharpe"] > 0
    assert row["allocation_sharpe"] != pytest.approx(5.0)


def test_a_preview_pair_is_found_in_the_preview_namespace(tmp_path: Path) -> None:
    # 中文说明
    # 配置笔记本以预览模式运行时应比较预览版回测。
    #
    # 预览结果位于 `output_root/.preview/<case>`，只有显式请求时 `Result.open` 才会访问。如果打开成对结果却未传该选项，`13_portfolio_management` 的文档化预览路径就在原本用相同标志读取目录的单元格中抛出 `KeyError`。
    """A preview run of the allocation notebook compares preview backtests.

    Preview results live under `output_root/.preview/<case>`, which `Result.open` reaches only
    when asked. Opening the pair without asking raised `KeyError` on the documented preview path
    of `13_portfolio_management`, at the cell that used to read the catalog with the same flag.
    """
    from case_studies.utils.registry.registration import register_backtest_run

    study = _study(tmp_path)
    prediction = _prediction(study, execution_tier="preview")
    preview_root = study.storage_root("preview")
    sessions = [datetime(2024, 1, day) for day in range(2, 8)]
    strategy = {
        "execution_tier": "preview",
        "strategy": {"signal": {"method": "equal_weight_top_k", "top_k": 1}},
    }
    baseline_hash = register_backtest_run(
        "sp500_options",
        prediction.hash,
        strategy,
        stage="signal",
        returns=pl.DataFrame(
            {"timestamp": sessions, "return": [0.01, -0.02, 0.03, -0.01, 0.02, 0.01]}
        ),
        metrics={"sharpe": 0.1},
        case_dir=preview_root,
    )
    variant_hash = register_backtest_run(
        "sp500_options",
        prediction.hash,
        {**strategy, "strategy": {**strategy["strategy"], "allocation": {"method": "hrp"}}},
        stage="allocation",
        returns=pl.DataFrame({"timestamp": sessions[2:], "return": [0.04, -0.01, 0.03, 0.02]}),
        metrics={"sharpe": 1.0},
        case_dir=preview_root,
    )

    paired = paired_sharpe_on_common_support(
        study,
        pl.DataFrame({"baseline_hash": [baseline_hash], "backtest_hash": [variant_hash]}),
        include_preview=True,
    )

    assert paired.row(0, named=True)["n_periods"] == 4


def test_a_partial_resolved_set_cannot_snapshot_the_catalog_population(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 中文说明
    # `resolved_requests` 只用来避免重复解析，不缩减候选集合。
    #
    # 陈旧或不完整的集合过去可用目录名生成快照并报告完整，导致被遗漏的配置未经提示就退出本应包含它们的比较。
    """`resolved_requests` avoids resolving twice; it does not narrow the population.

    A stale or partial set used to snapshot under the catalog's name and report complete, so
    every configuration it omitted left the comparison the population exists to define without
    anything saying so.
    """
    from case_studies.sp500_options import research_workflow

    monkeypatch.setattr(
        research_workflow,
        "OfficialPopulation",
        SimpleNamespace(create=lambda *a, **k: pytest.fail("a partial set reached the snapshot")),
    )
    catalog = pl.DataFrame(
        {
            "family": ["linear", "linear"],
            "label": ["ret_to_expiry", "ret_to_expiry"],
            "config_name": ["ridge_a1.0", "ridge_a10.0"],
        }
    )
    partial = (
        SimpleNamespace(
            family="linear",
            spec={
                "execution_tier": "canonical",
                "label": "ret_to_expiry",
                "config_name": "ridge_a1.0",
            },
        ),
    )

    with pytest.raises(ValueError, match="do not match the declared catalog"):
        research_workflow.snapshot_official_model_catalog(
            SimpleNamespace(),
            catalog,
            population_name="sp500-options-linear-validation-v1",
            resolved_requests=partial,
        )


def test_the_liquid_filter_moves_the_decision_to_an_earlier_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 中文说明
    # 如果周五的数据在筛选后完全为空，该周应在周四进入。
    #
    # `resolve_short_straddle_decisions` 先应用声明的股票池筛选，再进行排名，因此引擎应从筛选后的数据框解析 `weekly_friday`。若用未筛选的预测生成显示日程，就会列出一个没有任何头寸进入的周五。
    """A week whose Friday the filter empties is entered on the Thursday.

    `resolve_short_straddle_decisions` applies the declared universe filter before ranking, so
    the frame the engine resolves `weekly_friday` from is the filtered one. Resolving the
    displayed schedule from the unfiltered predictions names a Friday nothing enters on.
    """
    from case_studies.sp500_options import research_workflow

    study = _study(tmp_path)
    spec = _resolved_spec(alpha=1.0)
    spec["label"] = "ret_to_expiry"
    training = study.results.register_training(spec)
    thursday, friday = date(2024, 1, 11), date(2024, 1, 12)
    frame = pl.DataFrame(
        {
            "symbol": ["A", "A"],
            "timestamp": [datetime(2024, 1, 11), datetime(2024, 1, 12)],
            "fold": [0, 0],
            "actual": [0.01, 0.02],
            "prediction": [0.02, 0.03],
        }
    )
    prediction = study.results.publish_predictions(
        training,
        checkpoint_kind="final",
        checkpoint_value=None,
        split="validation",
        predictions=frame,
        expected_keys=frame.select("symbol", "timestamp", "fold"),
    )

    # 每交易日有五只股票，价差最紧的一只可以单独通过 0.20 分位门槛。A 在周四最紧、周五最宽，这是两日之间唯一的差别。
    universe = ["A", "B", "C", "D", "E"]
    prices = pl.DataFrame(
        {
            "symbol": universe * 2,
            "timestamp": [datetime(2024, 1, 11)] * 5 + [datetime(2024, 1, 12)] * 5,
            "close": [100.0] * 10,
            "instr_rel_spread": [0.01, 0.02, 0.03, 0.04, 0.05, 0.09, 0.02, 0.03, 0.04, 0.05],
        }
    )

    labels_dir = tmp_path / "labels"
    labels_dir.mkdir()
    _week_of_candidates([thursday, friday]).write_parquet(labels_dir / "contract_returns.parquet")
    monkeypatch.setattr(
        research_workflow, "option_data_paths", lambda: (labels_dir, tmp_path / "raw")
    )

    decision_dates = option_decision_dates(
        study,
        [prediction.hash],
        prices=prices,
        signal={"universe_filter": "liquid"},
    )

    assert decision_dates.to_list() == [thursday]
    assert option_trade_calendar(decision_dates).get_column("decision_date").to_list() == [thursday]


def test_a_lifecycle_short_of_the_decision_refuses_before_anything_registers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 中文说明
    # 若不能为每份实际持有的合约定价，运行须拒绝，不应只登记可以计价的部分。
    #
    # 预加载的生命周期只覆盖某次运行全部决策的并集。若请求的决策越界，原本可能只给覆盖的合约定价、舍弃其余合约，最终登记的收益仅来自真实持仓的严格子集，产物却不提示。必须在执行负责登记的 `run_backtest` 前拒绝。
    """A run that cannot price every held contract must refuse, not register what it can.

    The primed lifecycle is loaded for the union of a run's decisions, so a request whose
    decision reaches outside that union would price the contracts the frame covers and drop
    the rest - a registered backtest whose returns are computed over a strict subset of the
    positions the strategy held, with nothing in the artifact saying so. The refusal has to
    come before `run_backtest`, which is what registers.
    """
    from case_studies.sp500_options import _htm_backtest, research_workflow
    from case_studies.utils import cv_window

    study = _study(tmp_path)
    prediction = _prediction(study)
    labels_dir = tmp_path / "labels"
    raw_dir = tmp_path / "raw"
    labels_dir.mkdir()
    _contract_returns().write_parquet(labels_dir / "contract_returns.parquet")
    _write_raw_options(raw_dir)
    monkeypatch.setattr(research_workflow, "option_data_paths", lambda: (labels_dir, raw_dir))
    monkeypatch.setattr(_htm_backtest, "option_data_paths", lambda: (labels_dir, raw_dir))
    monkeypatch.setattr(cv_window, "canonical_window", lambda *args, **kwargs: None)
    prices = pl.DataFrame(
        {
            "symbol": ["A"],
            "timestamp": [datetime(2024, 1, 5)],
            "open": [100.0],
            "high": [101.0],
            "low": [99.0],
            "close": [100.0],
            "volume": [1000],
        }
    )
    signal = {"method": "equal_weight_top_k", "top_k": 1}
    decision = publish_short_straddle_decisions(prediction, prices=prices, signal=signal)
    lifecycle_key = prime_option_lifecycle(decision.load(), raw_dir)
    strategy = study.strategy(prediction=prediction, signal=signal, decision=decision)

    covering = _htm_backtest._PRIMED_LIFECYCLE[lifecycle_key]
    _htm_backtest._PRIMED_LIFECYCLE[lifecycle_key] = covering.with_columns(
        strike=pl.col("strike") + 5.0
    )
    try:
        with pytest.raises(ValueError, match="contracts this decision holds"):
            strategy.run(prices=prices)
    finally:
        _htm_backtest._PRIMED_LIFECYCLE[lifecycle_key] = covering

    with sqlite3.connect(study.root / "run_log" / "registry.db") as db:
        registered = db.execute("SELECT COUNT(*) FROM backtest_runs").fetchone()[0]
    assert registered == 0

    # 同一请求改用覆盖完整的数据框即可登记，由此证明上面的拒绝确实来自覆盖检查。
    assert strategy.run(prices=prices).complete


def test_the_research_workflow_imports_without_torch() -> None:
    # 中文说明
    # `test-unit` 作业不安装 torch，而本测试模块会导入工作流。
    #
    # `case_studies/utils/deep_learning.py` 在模块顶层导入 torch。因此，只要工作流模块在自己的顶层从该文件导入任何内容，每次提交都必须通过的测试就会依赖 torch。这项检查有意排除了 torch，因为它涵盖 25 个测试文件，每次提交都安装 torch 将耗费数 GB。故障会在收集测试时出现，错误信息只点名本测试文件，无法指出是哪条导入语句引入了这项依赖，因此测试在可能引入依赖的位置验证这一约束。
    """The `test-unit` job installs no torch, and this module imports the workflow.

    `case_studies/utils/deep_learning.py` imports torch at module scope, so a module-scope
    import of anything from it puts torch on the critical path of a required per-commit gate
    that excludes torch deliberately - 25 test files sit behind it and installing it would
    cost gigabytes on every commit. The failure is a collection error naming this file, which
    says nothing about which import added the edge, so the property is pinned here where the
    edge would be introduced.
    """
    import builtins
    import importlib

    real_import = builtins.__import__

    def without_torch(name, *args, **kwargs):
        if name == "torch" or name.startswith("torch."):
            raise ModuleNotFoundError("No module named 'torch'")
        return real_import(name, *args, **kwargs)

    module = "case_studies.sp500_options.research_workflow"
    saved = {key: value for key, value in sys.modules.items() if key.startswith("torch")}
    for key in saved:
        del sys.modules[key]
    del sys.modules[module]
    builtins.__import__ = without_torch
    try:
        importlib.import_module(module)
    finally:
        builtins.__import__ = real_import
        sys.modules.update(saved)


def _exit_costs(raw_dir: Path, *, exit_at_max_days: int) -> list[float]:
    cohorts = _select_cohorts(_predictions(), _contract_returns(), top_k=1)
    daily = _compute_cohort_daily_pnl(
        cohorts,
        _load_option_lifecycle(cohorts, raw_dir),
        delta_hedge=False,
        hedge_spread_bps=0.0,
        equity_commission_per_share=0.0,
        option_commission_per_contract=0.0,
        delta_threshold=0.10,
        option_spread_fraction=1.0,
        exit_at_max_days=exit_at_max_days,
    )
    return daily.get_column("exit_cost_norm").to_list()


def test_a_round_trip_that_reaches_expiration_pays_no_exit_spread(tmp_path: Path) -> None:
    # 中文说明
    # 现金结算无须到市场上平仓，因此不用支付买卖价差。
    #
    # 到期报价之所以豁免交叉报价检查，是因为不会读取它。若以卖价计算退出成本就会读取它，且在交叉报价日 ask - mid 为负，使退出费用被错记为收益。
    """Cash settlement is not a market exit, so there is no spread to cross.

    The expiration quote is exempt from the crossed-quote check because nothing reads
    it. Charging an ask-based exit cost there would read it, and on a crossed session
    ask - mid is negative, which books the exit as a gain.
    """
    raw_dir = tmp_path / "raw"
    _write_raw_options(raw_dir)
    _cross_the_call_quote(raw_dir, date(2024, 1, 10))

    # 窗口覆盖完整生命周期，最后一个持仓日就是到期日。
    assert _exit_costs(raw_dir, exit_at_max_days=5) == pytest.approx([0.0, 0.0, 0.0])


def test_a_round_trip_that_exits_before_expiration_still_pays_the_spread(
    tmp_path: Path,
) -> None:
    # 中文说明
    # 豁免仅限到期日。
    """The exemption is the expiration session and nothing wider."""
    raw_dir = tmp_path / "raw"
    _write_raw_options(raw_dir)

    costs = _exit_costs(raw_dir, exit_at_max_days=1)

    assert costs[-1] > 0.0
    assert costs[:-1] == pytest.approx([0.0] * (len(costs) - 1))


def _split_the_underlying(raw_dir: Path, *, on: date, ratio: float) -> None:
    # 中文说明
    # 从 ``on`` 开始按 ``ratio`` 重定标的价格，并停止为旧执行价报价。
    #
    # 供应方在拆股时重列标的价格；拆股当日最后一次列出旧执行价，但买价、卖价和中点都为空。此后旧执行价消失，同一标的代码改用拆股后的新执行价梯度。
    """Reprice the underlying by ``ratio`` from ``on``, and stop quoting the old strikes.

    What the vendor chain does through a stock split: the underlying is restated on the split
    session, the pre-split strikes are listed once more with no bid, ask or mid and then
    disappear, and a fresh post-split strike ladder takes over under the same symbol.
    """
    raw_path = raw_dir / "year=2024.parquet"
    chain = pl.read_parquet(raw_path)
    after = pl.col("date") >= on
    chain = chain.with_columns(
        underlying_price=pl.when(after)
        .then(pl.col("underlying_price") * ratio)
        .otherwise(pl.col("underlying_price"))
    ).with_columns(
        [
            pl.when(after)
            .then(pl.lit(None, dtype=chain.schema[column]))
            .otherwise(pl.col(column))
            .alias(column)
            for column in ("mid_price", "bid", "ask")
        ]
    )
    post_split = chain.filter(pl.col("date") >= on).with_columns(
        strike=pl.col("strike") * ratio,
        mid_price=pl.lit(1.0),
        bid=pl.lit(0.5),
        ask=pl.lit(1.5),
    )
    pl.concat([chain, post_split]).write_parquet(raw_path)


def test_a_split_does_not_settle_the_old_strike_against_the_new_underlying(
    tmp_path: Path,
) -> None:
    # 中文说明
    # 公司行为前后的 S 与 K 若不在同一价格尺度，|S - K| 计算的是无人持有的证券。
    #
    # ISRG 于 2021-10-05 一拆三。期权链将标的价从 970.75 调整至 330.23，拆前执行价仅在当日无报价地列出一次便消失。于是执行价 K=1080 的头寸后来竟按 328.44 现金结算，算出内在价值 751.56，而四个交易日前最后一次真实跨式估值为 110.68。到达此代码路径的 322 份可持有合约中，180 份呈现这种形态。
    #
    # 借用的标的收盘价必须与执行价处于同一报价尺度。若不是，头寸应按该合约在期权链中最后的估值进入平仓路径，因为只有这个价格是针对实际持有的证券观察到的。
    """|S - K| across a corporate action prices a security nobody held.

    ISRG split three-for-one on 2021-10-05. The chain restated the underlying from 970.75 to
    330.23, listed the pre-split strikes that session with no quote, and dropped them. A
    position at K=1080 then cash-settled against 328.44 for an intrinsic of 751.56, against a
    last real straddle mark of 110.68 four sessions earlier - 180 of the 322 holdable contracts
    reaching this path carried that shape.

    The borrowed close has to come from the same quoting regime as the strike. Where it does
    not, the position takes the liquidation path against the last mark the chain carried for
    this contract, which is the only price observed for the security actually held.
    """
    raw_dir = tmp_path / "raw"
    _write_raw_options(raw_dir)
    _split_the_underlying(raw_dir, on=date(2024, 1, 9), ratio=1 / 3)
    cohorts = _select_cohorts(_predictions(), _contract_returns(), top_k=1)

    lifecycle = _load_option_lifecycle(cohorts, raw_dir)
    settled = lifecycle.filter(pl.col("cash_settled"))
    assert settled.is_empty(), (
        "the pre-split strike settled against the post-split underlying: "
        f"{settled.select('date', 'strike', 'instr_mid').to_dicts()}"
    )
    liquidated = lifecycle.filter(pl.col("liquidated"))
    assert liquidated.height == 1
    # 该合约最后一次真实报价时，标的为 100.0：看涨 6.0 + 看跌 4.0。
    assert liquidated.get_column("instr_mid").item() == pytest.approx(10.0)


def test_an_ordinary_move_still_settles_on_a_borrowed_close(tmp_path: Path) -> None:
    # 中文说明
    # 这项保护仅用于区分公司行为和市场价格变动。
    #
    # 若标的持续交易，只是所持合约自身的报价在到期前中止，仍应按内在价值结算，遵循中间缺口的处理。若保护范围扩大到普通市场变动，就会按无人能成交的陈旧估值平仓。
    """The guard separates a corporate action from a market move, and only that.

    A position whose own quotes stop before expiry, on a name that keeps trading, still settles
    at intrinsic - that is the interior-gap reading and it is unchanged. Widening the guard until
    it caught ordinary moves would book exits at stale marks nobody could have traded.
    """
    raw_dir = tmp_path / "raw"
    _write_raw_options(raw_dir)
    raw_path = raw_dir / "year=2024.parquet"
    chain = pl.read_parquet(raw_path)
    # 令所持合约在 01-09 后停止报价，由同一标的的另一执行价记录携带到期收盘；标的较最后估值下跌 10%，属于正常市场变动。
    held = (pl.col("date") == date(2024, 1, 10)) & (pl.col("strike") == 100.0)
    chain = chain.with_columns(
        [
            pl.when(held)
            .then(pl.lit(None, dtype=chain.schema[column]))
            .otherwise(pl.col(column))
            .alias(column)
            for column in ("mid_price", "bid", "ask")
        ]
    ).with_columns(
        underlying_price=pl.when(pl.col("date") == date(2024, 1, 10))
        .then(pl.lit(91.8))
        .otherwise(pl.col("underlying_price"))
    )
    sibling = chain.filter(pl.col("date") == date(2024, 1, 10)).with_columns(
        strike=pl.lit(90.0), mid_price=pl.lit(2.0), bid=pl.lit(1.5), ask=pl.lit(2.5)
    )
    pl.concat([chain, sibling]).write_parquet(raw_path)
    cohorts = _select_cohorts(_predictions(), _contract_returns(), top_k=1)

    lifecycle = _load_option_lifecycle(cohorts, raw_dir)
    settled = lifecycle.filter(pl.col("cash_settled"))
    assert settled.height == 1
    # |91.8 - 100| = 8.2，即实际持有的跨式组合的内在价值。
    assert settled.get_column("instr_mid").item() == pytest.approx(8.2)
