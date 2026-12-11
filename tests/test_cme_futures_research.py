from __future__ import annotations

import re
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import polars as pl
import pytest
import yaml

from case_studies.cme_futures import research_workflow
from case_studies.cme_futures.research_workflow import (
    FuturesPricePath,
    _expiry_rules,
    create_label_candidate_sets,
    model_request_catalog,
    product_universe_table,
    publish_product_weights,
    resolved_model_plan,
    run_official_backtest_requests,
    strategy_request_frame,
    supersedes_declaration,
)
from case_studies.research import (
    DecisionArtifact,
    OfficialPopulation,
    ResolvedModelRequest,
    StateTransitionPolicy,
    Study,
    open_study,
    population_supersedes,
)
from case_studies.research.contracts import ExecutionTier
from case_studies.utils.registry.store import _open_registry
from tests.test_research_contract_catalog import _resolved_spec
from tests.test_research_registry import _training_spec
from utils.paths import REPO_ROOT

# 此处有意不定义 `_restore_output_root`。测试模块中同名的自动夹具会为模块的全部测试覆盖 `tests/conftest.py` 中的夹具。原本这里的副本会无条件移除 ML4T_OUTPUT_DIR，而会话级 `seeded_output_dir` 只设置它一次，所以后续整个工作进程都会失去该变量。conftest 中的夹具会恢复会话值。


def _study(tmp_path: Path) -> Study:
    output_root = tmp_path / "workspace"
    root = output_root / "cme_futures"
    root.mkdir(parents=True)
    (root / "config").symlink_to(
        REPO_ROOT / "case_studies" / "cme_futures" / "config", target_is_directory=True
    )
    (output_root / "config").symlink_to(
        REPO_ROOT / "case_studies" / "config", target_is_directory=True
    )
    _open_registry(root).close()
    return Study(
        case_study="cme_futures",
        root=root,
        release_root=tmp_path / "release",
        output_root=output_root,
        read_only=False,
        manifest={"schema_version": 1, "case_study": "cme_futures"},
    )


def _prediction(study: Study):
    training = study.results.register_training(_training_spec(label="fwd_ret_5d"))
    dates = pl.date_range(pl.date(2024, 1, 2), pl.date(2024, 1, 5), eager=True)
    frame = pl.DataFrame(
        {
            "symbol": [product for timestamp in dates for product in ("ES", "NQ")],
            "timestamp": [timestamp for timestamp in dates for _ in range(2)],
            "fold_id": [0] * (2 * len(dates)),
            "y_true": [0.01, -0.01] * len(dates),
            "y_score": [0.02, -0.02] * len(dates),
        }
    )
    return study.results.publish_predictions(
        training,
        checkpoint_kind="final",
        checkpoint_value=None,
        split="validation",
        predictions=frame,
        expected_keys=frame.select("symbol", "timestamp", "fold_id"),
    )


def _current_prediction(study: Study, *, alpha: float = 1.0):
    training = study.results.register_training(_resolved_spec(alpha=alpha))
    dates = pl.date_range(pl.date(2024, 1, 2), pl.date(2024, 1, 5), eager=True)
    frame = pl.DataFrame(
        {
            "symbol": [product for timestamp in dates for product in ("ES", "NQ")],
            "timestamp": [timestamp for timestamp in dates for _ in range(2)],
            "fold": [0] * (2 * len(dates)),
            "actual": [0.01, -0.01] * len(dates),
            "prediction": [0.02, -0.02] * len(dates),
        }
    )
    return study.results.publish_predictions(
        training,
        checkpoint_kind="final",
        checkpoint_value=None,
        split="validation",
        predictions=frame,
        expected_keys=frame.select("symbol", "timestamp", "fold"),
    )


def _product_prices() -> pl.DataFrame:
    dates = pl.date_range(pl.date(2024, 1, 2), pl.date(2024, 1, 5), eager=True)
    return pl.DataFrame(
        {
            "product": [product for timestamp in dates for product in ("ES", "NQ")],
            "timestamp": [timestamp for timestamp in dates for _ in range(2)],
            "open": [4_800.0, 16_800.0, 4_810.0, 16_820.0] * 2,
            "high": [4_820.0, 16_850.0, 4_830.0, 16_870.0] * 2,
            "low": [4_780.0, 16_750.0, 4_790.0, 16_770.0] * 2,
            "close": [4_810.0, 16_820.0, 4_820.0, 16_840.0] * 2,
            "volume": [1_000] * (2 * len(dates)),
        }
    ).with_columns(pl.col("timestamp").cast(pl.Datetime("ms")))


def _returns(result) -> pl.DataFrame:
    path = result.root / "run_log" / "backtest" / result.hash / "daily_returns.parquet"
    return pl.read_parquet(path)


def test_product_decision_matches_existing_futures_engine_path(tmp_path: Path) -> None:
    study = _study(tmp_path)
    prediction = _prediction(study)
    prices = _product_prices()
    signal = {"method": "equal_weight_top_k", "top_k": 1}
    allocation = {"method": "inverse_vol", "vol_window": 2}

    decision = publish_product_weights(
        prediction,
        prices=prices,
        signal=signal,
        allocation=allocation,
    )
    resolved_signal = decision.spec["parameters"]["signal"]
    resolved_allocation = decision.spec["parameters"]["allocation"]
    direct = study.strategy(
        prediction=prediction,
        signal=resolved_signal,
        allocation=resolved_allocation,
    ).run(prices=prices)
    typed = study.strategy(
        prediction=prediction,
        signal=resolved_signal,
        allocation=resolved_allocation,
        decision=decision,
    ).run(prices=prices)

    assert decision.spec["decision_keys"] == ["product", "timestamp"]
    assert decision.load().columns == ["product", "timestamp", "weight", "fold"]
    assert decision.spec["parameters"]["signal"]["long_short"] is True
    assert decision.spec["parameters"]["allocation"]["long_short"] is True
    assert decision.load().filter(pl.col("weight") < 0).height > 0
    assert decision.load().filter(pl.col("weight") > 0).height > 0
    assert typed.spec()["entity_contract"] == {
        "reader_key": "product",
        "engine_key": "symbol",
        "mapping": "one_to_one_at_backtest_boundary",
    }
    assert typed.spec()["decision_artifact"]["decision_keys"] == ["product", "timestamp"]
    assert typed.spec()["decision_artifact"]["parameters"]["contract_position"] == 0
    assert typed.spec()["futures_market"]["roll"]["type"] == "volume"
    assert typed.spec()["futures_market"]["expiry"]["products"] == {
        "ES": {"contract_months": ["H", "M", "U", "Z"], "expiry_rule": "3rd_friday"},
        "NQ": {"contract_months": ["H", "M", "U", "Z"], "expiry_rule": "3rd_friday"},
    }
    assert _returns(typed).equals(_returns(direct))


def test_cme_strategy_rejects_symbol_decisions(tmp_path: Path) -> None:
    study = _study(tmp_path)
    prediction = _prediction(study)
    prices = _product_prices()
    decisions = (
        prediction.load().select("symbol", "timestamp").with_columns(pl.lit(0.5).alias("weight"))
    )
    artifact = DecisionArtifact.publish(
        study,
        kind="target_weights",
        decisions=decisions,
        prediction_hashes=[prediction.hash],
        parameters={"cadence": "7d"},
        state_transition_policy=StateTransitionPolicy(
            fold_boundary="liquidate",
            temporal_gap="continue",
        ),
    )

    with pytest.raises(ValueError, match="canonical product entity key"):
        study.strategy(
            prediction=prediction,
            signal={"method": "equal_weight_top_k", "top_k": 1},
            decision=artifact,
        ).resolve(prices=prices)


def test_cme_strategy_rejects_reader_supplied_symbol_prices(tmp_path: Path) -> None:
    study = _study(tmp_path)
    prediction = _prediction(study)

    with pytest.raises(ValueError, match="canonical product entity key"):
        study.strategy(
            prediction=prediction,
            signal={"method": "equal_weight_top_k", "top_k": 1},
        ).resolve(prices=_product_prices().rename({"product": "symbol"}))


def test_expiry_rules_carry_the_configured_contract_terms() -> None:
    rules = _expiry_rules(["ES", "CL"])

    assert rules.get_column("product").to_list() == ["CL", "ES"]
    assert rules.rows() == [
        ("CL", "3bd_before_25th_prior_month", "F,G,H,J,K,M,N,Q,U,V,X,Z"),
        ("ES", "3rd_friday", "H,M,U,Z"),
    ]


def test_expiry_rules_reject_unknown_and_incomplete_specifications(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(ValueError, match="no contract specification"):
        _expiry_rules(["ES", "NOT_A_PRODUCT"])

    market = tmp_path / "data" / "futures" / "market"
    market.mkdir(parents=True)
    (market / "futures_specs.yaml").write_text(
        "products:\n"
        "  ES:\n"
        "    expiry_rule: 3rd_friday\n"
        "    contract_months: []\n"
        "  NQ:\n"
        "    contract_months: [H, M, U, Z]\n"
    )
    monkeypatch.setattr(research_workflow, "REPO_ROOT", tmp_path)

    with pytest.raises(ValueError, match="ES has an incomplete expiry specification"):
        _expiry_rules(["ES"])
    with pytest.raises(ValueError, match="NQ has an incomplete expiry specification"):
        _expiry_rules(["NQ"])


_PRICE_DATES = [datetime(2024, 1, 2), datetime(2024, 1, 3)]


def _engine_price_frame(products: list[str]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "symbol": [product for product in products for _ in _PRICE_DATES],
            "timestamp": [timestamp for _ in products for timestamp in _PRICE_DATES],
            "close": [100.0 for _ in products for _ in _PRICE_DATES],
        }
    )


def _audit_frame(products: list[str], cum_ratio: float = 1.0) -> pl.DataFrame:
    rows = len(products) * len(_PRICE_DATES)
    return pl.DataFrame(
        {
            "product": [product for product in products for _ in _PRICE_DATES],
            "session_date": [timestamp for _ in products for timestamp in _PRICE_DATES],
            "tenor": [0] * rows,
            "adj_open": [100.0 * cum_ratio] * rows,
            "adj_high": [100.0 * cum_ratio] * rows,
            "adj_low": [100.0 * cum_ratio] * rows,
            "adj_close": [100.0 * cum_ratio] * rows,
            "raw_close": [100.0] * rows,
            "cum_ratio": [cum_ratio] * rows,
        }
    )


def _stub_price_loaders(
    monkeypatch: pytest.MonkeyPatch,
    *,
    engine_products: list[str],
    cum_ratio: float = 1.0,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    engine_calls: list[dict[str, object]] = []
    audit_calls: list[dict[str, object]] = []

    def fake_backtest_prices(case_study, label, **kwargs):
        engine_calls.append(kwargs)
        return _engine_price_frame(engine_products)

    def fake_load_cme_futures(**kwargs):
        audit_calls.append(kwargs)
        requested = kwargs.get("products") or engine_products
        return _audit_frame(list(requested), cum_ratio=cum_ratio)

    monkeypatch.setattr(research_workflow, "load_backtest_prices_for", fake_backtest_prices)
    monkeypatch.setattr(research_workflow, "load_cme_futures", fake_load_cme_futures)
    return engine_calls, audit_calls


def test_price_path_audits_exactly_the_products_the_engine_load_sampled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine_calls, audit_calls = _stub_price_loaders(monkeypatch, engine_products=["GC", "NQ"])

    path = research_workflow.load_futures_price_path("fwd_ret_5d", max_products=2)

    assert [call["max_symbols"] for call in engine_calls] == [2]
    assert len(audit_calls) == 1
    assert audit_calls[0]["products"] == ["GC", "NQ"]
    assert not audit_calls[0].get("max_symbols")
    assert path.audit.get_column("product").unique().sort().to_list() == ["GC", "NQ"]
    assert path.expiry_rules.get_column("product").to_list() == ["GC", "NQ"]


@pytest.mark.parametrize("cum_ratio", [float("nan"), float("inf"), 0.0, -1.0])
def test_price_path_rejects_non_finite_or_non_positive_roll_ratios(
    monkeypatch: pytest.MonkeyPatch, cum_ratio: float
) -> None:
    _stub_price_loaders(monkeypatch, engine_products=["ES"], cum_ratio=cum_ratio)

    with pytest.raises(ValueError, match="finite positive"):
        research_workflow.load_futures_price_path("fwd_ret_5d", products=["ES"])


def test_reader_plan_exposes_resolved_population_and_product_contract(tmp_path: Path) -> None:
    expected = pl.DataFrame(
        {
            "symbol": ["ES", "NQ", "ES", "NQ"],
            "timestamp": [
                datetime(2024, 1, 2),
                datetime(2024, 1, 2),
                datetime(2024, 2, 2),
                datetime(2024, 2, 2),
            ],
            "fold": [0, 0, 1, 1],
        }
    )
    spec = _resolved_spec()
    spec["label"] = "fwd_ret_5d"
    spec["execution_tier"] = "preview"
    spec["computation"].update(
        {
            "task": {"type": "regression"},
            "feature_names": ["carry", "momentum"],
            "checkpoint_schedule": [
                {"kind": "final", "value": None},
                {"kind": "epoch", "value": 10},
            ],
        }
    )
    request = ResolvedModelRequest(
        study=_study(tmp_path),
        family="linear",
        spec=spec,
        _context=SimpleNamespace(expected_keys=expected),
    )

    plan = resolved_model_plan([request])
    universe = product_universe_table()

    assert plan.select(
        "family",
        "label",
        "config_name",
        "task",
        "feature_count",
        "eligible_entities",
        "eligible_rows",
        "folds",
        "checkpoints",
        "execution_tier",
        "training_hash",
    ).row(0) == (
        "linear",
        "fwd_ret_5d",
        "ridge",
        "regression",
        2,
        2,
        4,
        2,
        2,
        "preview",
        request.identity,
    )
    configured = yaml.safe_load(
        (REPO_ROOT / "data" / "futures" / "market" / "futures_specs.yaml").read_text()
    )["products"]
    grouped = yaml.safe_load(
        (REPO_ROOT / "case_studies" / "cme_futures" / "config" / "setup.yaml").read_text()
    )["universe"]["product_groups"]
    expected_universe = sorted(
        (sector, product) for sector, products in grouped.items() for product in products
    )

    assert universe.height == 30
    assert universe.height == len(expected_universe)
    assert universe.get_column("product").n_unique() == universe.height
    assert list(zip(universe.get_column("sector"), universe.get_column("product"))) == [
        tuple(row) for row in expected_universe
    ]
    assert universe.get_column("expiry_rule").to_list() == [
        configured[product]["expiry_rule"] for _, product in expected_universe
    ]
    assert universe.get_column("contract_months").to_list() == [
        ",".join(configured[product]["contract_months"]) for _, product in expected_universe
    ]


def test_reader_plan_accepts_flat_family_spec(tmp_path: Path) -> None:
    expected = pl.DataFrame(
        {
            "symbol": ["ES", "NQ"],
            "timestamp": [datetime(2024, 1, 2), datetime(2024, 1, 2)],
            "fold": [0, 0],
        }
    )
    nested = _resolved_spec()
    computation = nested.pop("computation")
    spec = {**nested, **computation}
    spec.update(
        {
            "identity_version": 2,
            "label": "fwd_ret_5d",
            "execution_tier": "preview",
            "checkpoint_schedule": [{"kind": "epoch", "value": 2}],
        }
    )
    request = ResolvedModelRequest(
        study=_study(tmp_path),
        family="deep_learning",
        spec=spec,
        _context=SimpleNamespace(expected_keys=expected),
    )

    plan = resolved_model_plan([request])

    assert plan.item(0, "family") == "deep_learning"
    assert plan.item(0, "checkpoints") == len(spec["checkpoint_schedule"])


def test_model_request_catalog_rejects_each_unknown_requested_config(seeded_output_dir) -> None:
    # 中文说明
    # `seeded_output_dir` 将训练菜单放在重定向后的根目录下。
    #
    # `model_request_catalog` 通过 `get_case_study_dir` 读取 `config/training/<label>.yaml`，该函数在 ML4T_OUTPUT_DIR 下解析案例目录。缺少这个夹具时，调用还没检查到未知的配置名，就会因菜单缺失而抛出 `ConfigError`。因此，只有此前某个测试碰巧让该变量一直指向已预置菜单的目录，这项测试才会通过。
    """`seeded_output_dir` is what puts the training menus under the redirected root.

    `model_request_catalog` reads `config/training/<label>.yaml` through
    `get_case_study_dir`, which resolves under ML4T_OUTPUT_DIR. Without the fixture the
    call raises `ConfigError` for the missing menu before it ever reaches the unknown
    config name, so the test passes only where an earlier test happened to leave the
    variable pointing at a seeded directory.
    """
    with pytest.raises(ValueError, match="missing"):
        model_request_catalog(
            "linear",
            labels=("fwd_ret_5d",),
            config_names=("ols", "missing"),
        )


def test_canonical_decision_rejects_divergent_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from case_studies.cme_futures import research_workflow

    study = _study(tmp_path)
    prediction = _prediction(study)
    prices = _product_prices()
    original = research_workflow.resolve_product_weights
    calls = 0

    def divergent_replay(*args, **kwargs):
        nonlocal calls
        calls += 1
        weights = original(*args, **kwargs)
        if calls == 2:
            weights = weights.with_columns((pl.col("weight") + 0.01).alias("weight"))
        return weights

    monkeypatch.setattr(research_workflow, "resolve_product_weights", divergent_replay)

    with pytest.raises(RuntimeError, match="not deterministic"):
        research_workflow.publish_product_weights(
            prediction,
            prices=prices,
            signal={"method": "equal_weight_top_k", "top_k": 1},
            canonical=True,
        )


def test_visible_requests_snapshot_complete_canonical_backtests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from case_studies.cme_futures import research_workflow

    study = _study(tmp_path)
    prediction = _current_prediction(study)
    second_prediction = _current_prediction(study, alpha=2.0)
    prices = _product_prices()
    path = FuturesPricePath(
        prices=prices,
        audit=pl.DataFrame(
            {
                "product": ["ES", "NQ"],
                "position": [0, 0],
                "timestamp": [prices.item(0, "timestamp"), prices.item(1, "timestamp")],
                "cum_ratio": [1.0, 1.0],
            }
        ),
        roll_transitions=pl.DataFrame(),
        expiry_rules=_expiry_rules(["ES", "NQ"]),
    )
    monkeypatch.setattr(research_workflow, "load_futures_price_path", lambda *args, **kwargs: path)
    original_run_backtests = research_workflow.run_backtests
    backtest_calls = 0

    def run_after_population_snapshot(*args, **kwargs):
        nonlocal backtest_calls
        population = research_workflow.OfficialPopulation.one(
            study,
            name="test-cme-signal",
        )
        assert len(population.members) == 2
        with sqlite3.connect(study.root / "run_log" / "registry.db") as db:
            completed = db.execute("SELECT COUNT(*) FROM backtest_runs").fetchone()[0]
        assert completed == backtest_calls
        result = original_run_backtests(*args, **kwargs)
        backtest_calls += 1
        return result

    monkeypatch.setattr(research_workflow, "run_backtests", run_after_population_snapshot)
    requests = strategy_request_frame(
        [
            {
                "request_name": "ridge-equal-weight-k1",
                "prediction_hash": prediction.hash,
                "label": "fwd_ret_21d",
                "signal": {"method": "equal_weight_top_k", "top_k": 1},
                "allocation": {"method": "inverse_vol", "vol_window": 2},
                "risk": None,
                "costs": None,
                "chapter": "ch16",
            },
            {
                "request_name": "ridge-alpha2-equal-weight-k1",
                "prediction_hash": second_prediction.hash,
                "label": "fwd_ret_21d",
                "signal": {"method": "equal_weight_top_k", "top_k": 1},
                "allocation": None,
                "risk": None,
                "costs": None,
                "chapter": "ch16",
            },
        ]
    )

    execution = run_official_backtest_requests(
        study,
        requests,
        population_name="test-cme-signal",
    )

    assert execution.catalog_rows.get_column("complete").to_list() == [True, True]
    assert backtest_calls == 2
    assert execution.population.require_complete() == tuple(
        execution.catalog_rows.get_column("backtest_hash")
    )
    assert execution.results[0].spec()["decision_artifact"]["canonical"] is True
    candidate_sets = create_label_candidate_sets(
        study,
        execution,
        stage="signal",
    )
    assert set(candidate_sets) == {"fwd_ret_21d"}
    assert set(candidate_sets["fwd_ret_21d"].members) == set(
        execution.catalog_rows.get_column("backtest_hash")
    )
    shortlist = research_workflow.shortlist_signal_configurations(
        study, label="fwd_ret_21d", limit=1
    )
    assert shortlist[0].hash in set(candidate_sets["fwd_ret_21d"].members)


def test_an_empty_config_selection_is_blamed_on_the_caller_not_the_family() -> None:
    # 中文说明
    # `config_names=[]` 会过滤掉全部行，与模型族的菜单无关。
    #
    # 调用者在代码中传入 `config_names`，从不通过参数单元格传入，因此空列表不能沿用 `labels` 的“空表示全部”语义。这是传参错误；若报告“no declared requests for 'linear'”，读者会误以为训练菜单缺少其实已经存在的行。
    """`config_names=[]` filters every row out, and the family's menu is not why.

    The caller passes `config_names` in code, never from a parameters cell, so an empty list
    cannot be the empty-means-all idiom `labels` uses; it is a mistake, and reporting it as "no
    declared requests for 'linear'" sends a reader to the training menu to look for a row that
    is there.
    """
    complete = research_workflow.model_request_catalog("linear")
    assert complete.height > 0

    with pytest.raises(ValueError, match="config_names is empty"):
        research_workflow.model_request_catalog("linear", config_names=[])


def test_candidate_set_stage_outside_the_funnel_is_refused() -> None:
    # 中文说明
    # 流程没有定义的阶段不能作为新命名空间写入登记库。
    """A stage the funnel does not define never reaches the registry as a new namespace."""
    for stage in research_workflow.CANDIDATE_SET_STAGES:
        assert research_workflow.candidate_set_name(stage, "fwd_ret_21d").startswith("cme_futures-")
    with pytest.raises(ValueError, match="unknown candidate set stage 'cme-signal'"):
        research_workflow.candidate_set_name("cme-signal", "fwd_ret_21d")


_TABULAR_SHAPE = {
    "financial": {"sha256": "aa" * 32, "size": 75849052},
    "label": {"sha256": "bb" * 32, "size": 862351},
    "model_based": {"sha256": "cc" * 32, "size": 26132109},
}
_LATENT_SHAPE = [
    {"role": "financial", "sha256": "sha256:" + "aa" * 32},
    {"role": "label", "sha256": "sha256:" + "bb" * 32},
    {"role": "model_based", "sha256": "sha256:" + "cc" * 32},
    {"role": "setup", "sha256": "sha256:" + "dd" * 32},
]


def _member(name: str, feature_artifacts):
    # 中文说明
    # 构造测试替身，仅提供比较特征产物所读取的内容。
    """A stand-in carrying only what the feature-artifact comparison reads."""
    return SimpleNamespace(
        hash=name,
        protocol=lambda: {"feature_artifacts": feature_artifacts},
    )


def test_the_two_feature_artifact_recording_shapes_normalize_to_one_reading() -> None:
    # 中文说明
    # 潜在因子适配器以另一种形式写入相同摘要，比较应识别这两种表示相等。
    """The latent adapter writes the same digests differently; the comparison sees through it."""
    tabular = research_workflow._feature_artifact_digests(_member("t", _TABULAR_SHAPE))
    latent = research_workflow._feature_artifact_digests(_member("l", _LATENT_SHAPE))
    assert tabular == latent
    assert tabular == {
        "financial": "aa" * 32,
        "label": "bb" * 32,
        "model_based": "cc" * 32,
    }
    # `setup` 是一个配置摘要，只有潜在因子适配器会记录它。它不属于特征输入，必须将其排除在比较之外，以免两种表示因此被判为不一致。
    assert "setup" not in latent


def test_a_member_reading_a_different_feature_build_is_refused() -> None:
    # 中文说明
    # 规范化后，真正的输入差异仍须触发保护检查。
    """The guard the normalization preserves still fails on a real difference in inputs."""
    stale = {**_TABULAR_SHAPE, "financial": {"sha256": "ee" * 32, "size": 75849052}}
    with pytest.raises(ValueError, match=r"different feature artifacts: \['financial'\]"):
        research_workflow._require_agreeing_feature_artifacts(
            [_member("current", _TABULAR_SHAPE), _member("stale", stale)]
        )
    # 两种表示一致时不应报错。
    research_workflow._require_agreeing_feature_artifacts(
        [_member("t", _TABULAR_SHAPE), _member("l", _LATENT_SHAPE)]
    )


def test_a_member_recording_no_digest_for_a_role_is_refused() -> None:
    # 中文说明
    # 一方为某个角色记录了摘要，另一方没记录时不能视为一致。
    """A role recorded without a digest cannot pass as agreeing with one that has it."""
    blank = {**_TABULAR_SHAPE, "model_based": {"size": 26132109}}
    with pytest.raises(ValueError, match="records no digest for 'model_based'"):
        research_workflow._require_agreeing_feature_artifacts([_member("blank", blank)])


def test_a_member_reading_an_extra_feature_artifact_is_refused() -> None:
    # 中文说明
    # 可以剔除配置摘要，但额外的特征输入属于真实差异。
    """An extra feature input is a real difference, unlike the config digest that is dropped."""
    extra = {**_TABULAR_SHAPE, "sentiment": {"sha256": "ff" * 32, "size": 10}}
    with pytest.raises(ValueError, match=r"different feature artifacts: \['sentiment'\]"):
        research_workflow._require_agreeing_feature_artifacts(
            [_member("plain", _TABULAR_SHAPE), _member("extra", extra)]
        )


def test_a_role_recorded_as_a_bare_digest_string_normalizes_too() -> None:
    # 中文说明
    # 部分结果直接用摘要代表角色，而不另包一层映射。
    """Some results record a role as the digest itself rather than a mapping."""
    assert research_workflow._feature_artifact_digests(
        _member("bare", {"financial": "features-a"})
    ) == {"financial": "features-a"}


def _labelled_prediction(
    study: Study, *, label: str, alpha: float, execution_tier: str = "canonical"
):
    # 中文说明
    # 发布一组验证预测，使其训练标识包含给定预测跨度。
    """Publish one validation prediction whose training identity carries the given horizon."""
    spec = _resolved_spec(alpha=alpha)
    spec["label"] = label
    spec["execution_tier"] = execution_tier
    if execution_tier == "preview":
        # 预览规格的标识必须涵盖所作的缩减，否则 `register_training` 会拒绝，此时无法分辨预览与正式运行。
        spec["computation"]["preview_reductions"] = {"max_symbols": 2}
    computation = spec.get("computation", spec)
    computation["label_artifact"] = f"{label}-artifact"
    training = study.results.register_training(spec, execution_tier=execution_tier)
    dates = pl.date_range(pl.date(2024, 1, 2), pl.date(2024, 1, 5), eager=True)
    frame = pl.DataFrame(
        {
            "symbol": [product for timestamp in dates for product in ("ES", "NQ")],
            "timestamp": [timestamp for timestamp in dates for _ in range(2)],
            "fold": [0] * (2 * len(dates)),
            "actual": [0.01, -0.01] * len(dates),
            "prediction": [0.02 * alpha, -0.02 * alpha] * len(dates),
        }
    )
    return study.results.publish_predictions(
        training,
        checkpoint_kind="final",
        checkpoint_value=None,
        split="validation",
        predictions=frame,
        expected_keys=frame.select("symbol", "timestamp", "fold"),
    )


def _labelled_execution(study: Study, monkeypatch: pytest.MonkeyPatch) -> dict[str, list[str]]:
    # 中文说明
    # 为每个收益周期运行一次正式回测，按标签返回哈希。
    """Run one canonical backtest per return horizon and return their hashes by label."""
    prices = _product_prices()
    path = FuturesPricePath(
        prices=prices,
        audit=pl.DataFrame(
            {
                "product": ["ES", "NQ"],
                "position": [0, 0],
                "timestamp": [prices.item(0, "timestamp"), prices.item(1, "timestamp")],
                "cum_ratio": [1.0, 1.0],
            }
        ),
        roll_transitions=pl.DataFrame(),
        expiry_rules=_expiry_rules(["ES", "NQ"]),
    )
    monkeypatch.setattr(research_workflow, "load_futures_price_path", lambda *a, **k: path)
    rows = []
    for index, label in enumerate(research_workflow.ALL_LABELS):
        prediction = _labelled_prediction(study, label=label, alpha=1.0 + index)
        rows.append(
            {
                "request_name": f"{label}-equal-weight-k1",
                "prediction_hash": prediction.hash,
                "label": label,
                "signal": {"method": "equal_weight_top_k", "top_k": 1},
                "allocation": None,
                "risk": None,
                "costs": None,
                "chapter": "ch16",
            }
        )
    execution = run_official_backtest_requests(
        study,
        strategy_request_frame(rows),
        population_name="test-cme-final",
    )
    catalog = execution.catalog_rows
    return {
        label: catalog.filter(pl.col("label") == label).get_column("backtest_hash").to_list()
        for label in research_workflow.ALL_LABELS
    }


def test_a_union_that_adds_nothing_still_resolves_under_the_union_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 中文说明
    # 各登记库均应能解析流程中的并集名称，包括成员数很少的登记库。
    #
    # `pre-overlay` 是 `signal` 与 `allocation` 的并集。若配置阶段未登记信号阶段之外的新成员，并集的成员和标识均与 `signal` 相同。即便如此两个名称都代表流程中的一个步骤，`stage_backtest_results(stage="pre-overlay")` 会按并集名称读取；并集若没绑定该名称，整个流程就会在下个阶段中断。
    """The funnel's union names have to resolve on every registry, not only on wide ones.

    `pre-overlay` is the union of `signal` and `allocation`. Where the allocation stage
    registered nothing the signal stage had not, the union has the same members as `signal` and
    therefore the same identity - a candidate set is its members. Both names still name a step
    of the funnel, and `stage_backtest_results(stage="pre-overlay")` reads the union by name, so
    a union that binds no name takes the whole funnel down at the stage after it.
    """
    from case_studies.research import CandidateSet, Result

    study = _study(tmp_path)
    by_label = _labelled_execution(study, monkeypatch)
    label = research_workflow.ALL_LABELS[0]
    members = [Result.open(study, value) for value in by_label[label]]

    signal = research_workflow._create_comparable_set(
        study, research_workflow.candidate_set_name("signal", label), members
    )
    allocation = research_workflow._create_comparable_set(
        study, research_workflow.candidate_set_name("allocation", label), members
    )
    assert allocation.hash == signal.hash

    pre_overlay = research_workflow.pre_overlay_candidate_set(study, label=label)
    assert pre_overlay.hash == signal.hash
    assert set(pre_overlay.members) == set(by_label[label])

    for stage in ("signal", "allocation", "pre-overlay"):
        name = research_workflow.candidate_set_name(stage, label)
        assert CandidateSet.one(study, name=name).hash == signal.hash

    results = research_workflow.stage_backtest_results(
        study, stage="pre-overlay", label=label, execution_tier="canonical"
    )
    assert {result.hash for result in results} == set(by_label[label])


def test_final_selection_pool_spans_both_return_horizons(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    study = _study(tmp_path)
    by_label = _labelled_execution(study, monkeypatch)

    def fake_pool(_study, *, label, supersedes_by_set=None):
        from case_studies.research import CandidateSet, Result

        return CandidateSet.create(
            _study,
            f"test-final-validation-{label}",
            [Result.open(_study, value) for value in by_label[label]],
        )

    monkeypatch.setattr(research_workflow, "final_validation_candidate_set", fake_pool)

    selection = research_workflow.final_selection_candidate_set(study)

    expected = {value for hashes in by_label.values() for value in hashes}
    assert set(selection.members) == expected
    assert len(selection.members) == len(expected) == 2
    assert selection.comparison_contract["comparable_fields"] == sorted(
        research_workflow.HORIZON_DEPENDENT_PROTOCOL_FIELDS
    )

    catalog = research_workflow.selection_catalog(study, selection.members)
    assert catalog.height == 2
    assert set(catalog.get_column("label")) == set(research_workflow.ALL_LABELS)
    assert catalog.get_column("sharpe").to_list() == sorted(
        catalog.get_column("sharpe").to_list(), reverse=True
    )
    assert selection.best_validation_sharpe().hash == catalog.item(0, "backtest_hash")


def test_selection_catalog_rejects_a_candidate_the_catalog_does_not_describe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:

    study = _study(tmp_path)
    by_label = _labelled_execution(study, monkeypatch)
    members = (*(value for hashes in by_label.values() for value in hashes), "not-a-backtest")

    with pytest.raises(ValueError, match="does not describe every candidate"):
        research_workflow.selection_catalog(study, members)


def _pca_catalog() -> pl.DataFrame:
    # 中文说明
    # 下面的包装器测试实际执行的唯一声明配置。
    """The one declared configuration the wrapper tests below execute."""
    return pl.DataFrame(
        {"family": ["latent_factors"], "label": ["fwd_ret_5d"], "config_name": ["pca"]}
    )


def _pca_request():
    return cast(
        "object",
        SimpleNamespace(
            family="latent_factors",
            spec={
                "execution_tier": "canonical",
                "label": "fwd_ret_5d",
                "config_name": "pca",
            },
        ),
    )


def test_official_model_catalog_forwards_the_population_it_supersedes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 中文说明
    # supersedes 值必须传入快照，而非只传到接口边界。
    #
    # 它属于计算哈希的快照。若运行时丢了它，登记的集合将与操作者要求的不同，而登记库事后仍可能表面自洽。
    """The supersedes value must reach the snapshot, not stop at the boundary.

    It is inside the hashed snapshot, so a run that drops it silently registers a
    different population than the one the operator asked for - and the registry would
    still look consistent afterwards.
    """
    seen: dict[str, object] = {}

    def _create(study, *, name, member_kind, members, supersedes=None):  # noqa: ANN001
        seen.update(name=name, member_kind=member_kind, supersedes=supersedes)
        return SimpleNamespace(require_complete=lambda: None)

    resolved = (
        cast(
            "object",
            SimpleNamespace(
                family="latent_factors",
                spec={
                    "execution_tier": "canonical",
                    "label": "fwd_ret_5d",
                    "config_name": "pca",
                },
            ),
        ),
    )
    monkeypatch.setattr(research_workflow, "OfficialPopulation", SimpleNamespace(create=_create))
    monkeypatch.setattr(research_workflow, "expected_prediction_hashes", lambda _requests: ("h1",))
    monkeypatch.setattr(
        research_workflow,
        "run_resolved_model_requests",
        lambda _study, _resolved: SimpleNamespace(
            runs=[SimpleNamespace(predictions=[SimpleNamespace(hash="h1")])]
        ),
    )

    research_workflow.run_official_model_catalog(
        cast("object", SimpleNamespace()),
        _pca_catalog(),
        population_name="cme_futures-pca-validation-v1",
        resolved_requests=resolved,
        supersedes="2d252634bffb",
    )

    assert seen["supersedes"] == "2d252634bffb"


def test_official_model_catalog_defaults_to_superseding_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 中文说明
    # 首次发布须传 None，population.py 拒绝无法匹配的 supersedes。
    """A first population must pass None: population.py rejects a supersedes it cannot match."""
    seen: dict[str, object] = {}

    def _create(study, *, name, member_kind, members, supersedes=None):  # noqa: ANN001
        seen["supersedes"] = supersedes
        return SimpleNamespace(require_complete=lambda: None)

    monkeypatch.setattr(research_workflow, "OfficialPopulation", SimpleNamespace(create=_create))
    monkeypatch.setattr(research_workflow, "expected_prediction_hashes", lambda _requests: ("h1",))
    monkeypatch.setattr(
        research_workflow,
        "run_resolved_model_requests",
        lambda _study, _resolved: SimpleNamespace(
            runs=[SimpleNamespace(predictions=[SimpleNamespace(hash="h1")])]
        ),
    )

    research_workflow.run_official_model_catalog(
        cast("object", SimpleNamespace()),
        _pca_catalog(),
        population_name="cme_futures-pca-validation-v1",
        resolved_requests=(_pca_request(),),
    )

    assert seen["supersedes"] is None


def test_a_partial_resolved_set_cannot_snapshot_the_catalog_population(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 中文说明
    # `resolved_requests` 用于避免重复解析，不应缩减候选集合。
    #
    # `require_complete` 只将集合与刚声明的成员比对，无法识别部分成员缺失。过去只解析半个目录也能以正式目录名称冻结快照、报告完整，使所有遗漏配置都退出本应覆盖它们的比较。
    """`resolved_requests` avoids resolving twice; it does not narrow the population.

    `require_complete` cannot catch a partial set: it measures the population against the
    members it just declared. So a resolved set covering half the catalog snapshotted under
    the catalog's name, reported complete, and removed every omitted configuration from the
    comparison the population exists to define.
    """
    monkeypatch.setattr(
        research_workflow,
        "OfficialPopulation",
        SimpleNamespace(create=lambda *a, **k: pytest.fail("a partial set reached the snapshot")),
    )
    catalog = pl.DataFrame(
        {
            "family": ["latent_factors", "latent_factors"],
            "label": ["fwd_ret_5d", "fwd_ret_21d"],
            "config_name": ["pca", "pca"],
        }
    )

    with pytest.raises(ValueError, match="do not match the declared catalog"):
        research_workflow.run_official_model_catalog(
            cast("object", SimpleNamespace()),
            catalog,
            population_name="cme_futures-pca-validation-v1",
            resolved_requests=(_pca_request(),),
        )


def _multifold_frames(n_days: int = 60) -> tuple[pl.DataFrame, pl.DataFrame]:
    # 中文说明
    # 在一个品种对上建立两折，使折之间确实有边界。
    #
    # 单折夹具完全无法检验状态转换规则：`fold_boundary="liquidate"` 只在一折结束、下一折开始时产生操作。若 `fold_id` 始终相同，规则没有效果，类型化与直接路径实际计算完全相同。真实运行有五折。
    """Two folds over one product pair, so a fold BOUNDARY exists.

    The single-fold fixture cannot exercise the state-transition policy at all:
    `fold_boundary="liquidate"` only emits a transition where one fold ends and the
    next begins, so with `fold_id` constant the policy is a no-op and the typed and
    direct paths are the same computation. A real run has five folds.
    """
    dates = pl.date_range(
        pl.date(2024, 1, 2), pl.date(2024, 1, 2) + timedelta(days=n_days - 1), eager=True
    )
    products = ("ES", "NQ")
    rows = [(d, p, i) for i, d in enumerate(dates) for p in products]
    base = {"ES": 4_800.0, "NQ": 16_800.0}
    prices = pl.DataFrame(
        {
            "product": [p for _, p, _ in rows],
            "timestamp": [d for d, _, _ in rows],
            "open": [base[p] + i * 10 for _, p, i in rows],
            "high": [base[p] + i * 10 + 20 for _, p, i in rows],
            "low": [base[p] + i * 10 - 20 for _, p, i in rows],
            "close": [base[p] + i * 10 + 10 for _, p, i in rows],
            "volume": [1_000] * len(rows),
        }
    ).with_columns(pl.col("timestamp").cast(pl.Datetime("ms")))
    half = len(dates) // 2
    predictions = pl.DataFrame(
        {
            "symbol": [p for _, p, _ in rows],
            "timestamp": [d for d, _, _ in rows],
            "fold_id": [0 if i < half else 1 for _, _, i in rows],
            "y_true": [0.01 if p == "ES" else -0.01 for _, p, _ in rows],
            "y_score": [0.02 if p == "ES" else -0.02 for _, p, _ in rows],
        }
    )
    return predictions, prices


def test_product_decision_equivalence_holds_across_a_fold_boundary(tmp_path: Path) -> None:
    # 中文说明
    # 跨过折边界时，类型化路径必须与直接路径一致。
    #
    # 复现单折等价测试无法触及的真实数据问题：将类型化路径应用于生成的正式预测，会抛出
    #
    #     ValueError: state-transition sequencing requires same-bar engine execution
    #
    # 因为 publish_product_weights 声明 fold_boundary="liquidate"，而 cme_futures 的执行顺序是 weekly_friday_close -> monday_open。延迟成交无法履行边界清仓声明，引擎因此拒绝，避免头寸越过原应清仓的边界。
    """The typed path must equal the direct path when a fold boundary is crossed.

    Reproduces a real-data failure the single-fold equivalence test cannot reach:
    against the produced canonical predictions the typed path raises

        ValueError: state-transition sequencing requires same-bar engine execution

    because publish_product_weights declares fold_boundary="liquidate" while
    cme_futures executes weekly_friday_close -> monday_open. A liquidation at the
    boundary cannot be honoured under a delayed fill, and the engine refuses rather
    than leaving the position live across a boundary the spec says was flat.
    """
    study = _study(tmp_path)
    frame, prices = _multifold_frames()
    training = study.results.register_training(_training_spec(label="fwd_ret_5d"))
    prediction = study.results.publish_predictions(
        training,
        checkpoint_kind="final",
        checkpoint_value=None,
        split="validation",
        predictions=frame,
        expected_keys=frame.select("symbol", "timestamp", "fold_id"),
    )
    assert frame.get_column("fold_id").n_unique() > 1, "fixture must cross a fold boundary"

    signal = {"method": "equal_weight_top_k", "top_k": 1}
    allocation = {"method": "inverse_vol", "vol_window": 2}
    decision = publish_product_weights(
        prediction, prices=prices, signal=signal, allocation=allocation
    )
    # 7d 频率使权重网格变稀，夹具太短可能完全丢掉边界。例如只覆盖 8 天时权重仅含第 1 折，规则又会失效。
    assert decision.load().get_column("fold").n_unique() > 1, (
        "the WEIGHTS must cross the boundary, not merely the predictions"
    )
    resolved_signal = decision.spec["parameters"]["signal"]
    resolved_allocation = decision.spec["parameters"]["allocation"]

    direct = study.strategy(
        prediction=prediction, signal=resolved_signal, allocation=resolved_allocation
    ).run(prices=prices)
    typed = study.strategy(
        prediction=prediction,
        signal=resolved_signal,
        allocation=resolved_allocation,
        decision=decision,
    ).run(prices=prices)
    assert _returns(typed).equals(_returns(direct))


def test_all_labels_is_read_from_the_sweep_declaration_and_not_restated() -> None:
    # 中文说明
    # `ALL_LABELS` 必须直接使用 `setup.yaml` 的扫描顺序，不得再维护一份副本。
    #
    # 所有 CME 建模与策略笔记本均通过这个常量读取标签。它原本是声明旁边另写的字面元组，两者没有检查；若向 `labels.variants` 添加变体，十二本笔记本仍会拟合旧标签集，每个集合都少一个标签。各笔记本的完整性检查只覆盖自己请求的标签，因而仍会通过。
    #
    # 测试直接读取 YAML，不调用同一辅助函数。这样即使把常量改回字面值，一旦声明改变也会报错。
    """`ALL_LABELS` must be `setup.yaml`'s sweep, in its order, not a copy of it.

    Every CME modelling and strategy notebook reaches its labels through this one
    constant. While it was a literal tuple beside the declaration, nothing compared the
    two: adding a variant to `labels.variants` would have left all twelve notebooks
    fitting the old set and publishing populations one label short, with each notebook's
    own completeness check passing because it is scoped to what that notebook requested.

    The test reads the YAML itself rather than calling the same helper, so reverting the
    constant to a literal fails here as soon as the declaration moves.
    """
    declared = (
        yaml.safe_load(
            (REPO_ROOT / "case_studies" / "cme_futures" / "config" / "setup.yaml").read_text()
        )
        or {}
    ).get("labels") or {}
    primary = str(declared["primary"])
    variants = [str(name) for name in (declared.get("variants") or []) if str(name) != primary]
    assert (primary, *variants) == research_workflow.ALL_LABELS


def test_every_declared_label_has_a_training_menu_for_every_family_requested() -> None:
    # 中文说明
    # 若扫描中的某标签没有某模型族的菜单条目，该族就不会在这个标签上拟合任何东西。
    #
    # `model_request_catalog` 按标签查询 `load_configs`。若某标签遗漏一个族，请求目录仍会覆盖另一标签，但发布集合恰好缺少该标签。两个周期目前声明相同的模型族菜单，此测试确保以后差异能被发现。
    """A label in the sweep with no menu entry for a family fits nothing for that family.

    `model_request_catalog` asks `load_configs` per label, so a family the menu omits on
    one label yields a request catalog covering the other, and the population it publishes
    is short by exactly the missing label. The two horizons declare identical family
    menus today; this is what fails if one of them stops.
    """
    menus = {
        label: yaml.safe_load(
            (
                REPO_ROOT / "case_studies" / "cme_futures" / "config" / "training" / f"{label}.yaml"
            ).read_text()
        )
        or {}
        for label in research_workflow.ALL_LABELS
    }
    families = {
        label: {name for name, configs in menu.items() if configs} for label, menu in menus.items()
    }
    first, *rest = research_workflow.ALL_LABELS
    for label in rest:
        assert families[label] == families[first], (
            f"{label} and {first} declare different families: "
            f"{sorted(families[label] ^ families[first])}"
        )


def test_every_declared_model_population_is_published_by_a_notebook() -> None:
    # 中文说明
    # 约定只可列出确有笔记本实际登记的候选集合。
    #
    # `12_model_analysis` 与 `13_backtest` 用 `OfficialPopulation.one` 解析 `MODEL_POPULATION_NAMES` 的每个条目，不存在的名称会报错。若声明了一个从未写入的名称，两个笔记本都会在干净登记库中停止，而且问题到运行时才暴露。线性与 GBM 条目曾三次以此方式与其生产者脱节。
    #
    # 必须读字面名称，因为它是生产与消费两端的整个约定，而此前每次偏离的恰是该字面值。
    """The contract must name only populations a notebook actually registers.

    `12_model_analysis` and `13_backtest` resolve every entry of
    `MODEL_POPULATION_NAMES` with `OfficialPopulation.one`, which raises on a name that
    does not exist. A name declared here and written nowhere therefore stops those two
    notebooks on a clean registry, and nothing catches it until they run - which is how
    the linear and GBM entries drifted from their producers three times over.

    Reading the literals is the point: the name is the whole contract between the
    producer and the consumer, and it is the literal that has drifted every time.
    """
    notebooks = sorted(
        (Path(__file__).parent.parent / "case_studies" / "cme_futures").glob("[0-9]*.py")
    )
    assert notebooks, "no CME notebooks found"
    published = {
        name
        for notebook in notebooks
        for name in re.findall(
            # 匹配调用内的 `population_name="..."` 以及模块级的 `population_name = POPULATION_NAME or "..."`，后者是 06 和 07 允许覆盖名称的方式。
            r'population_name\s*=\s*(?:POPULATION_NAME\s+or\s+)?"([^"]+)"',
            notebook.read_text(),
        )
    }
    declared = set(research_workflow.MODEL_POPULATION_NAMES)
    assert not declared - published, (
        f"MODEL_POPULATION_NAMES declares populations no notebook publishes: "
        f"{sorted(declared - published)}"
    )


def _population(study: Study, name: str, member: str, supersedes: str | None = None):
    return OfficialPopulation.create(
        study, name=name, member_kind="prediction", members=[member], supersedes=supersedes
    )


def test_declared_supersedes_is_dropped_where_the_population_does_not_exist(tmp_path: Path):
    # 中文说明
    # 06_linear 和 07_gbm 声明了真实的 supersedes 哈希，首次运行不能传入该值。
    #
    # 哈希是参数单元格中的字面值，使运行已提交的 .py 时能复现已登记集合。`run_log/` 不随仓库分发，所以读者首次正式运行时登记库为空，该运行将生成第一代。`OfficialPopulation.create` 在拟合开始前便会拒绝声称取代某个旧代的第一代。
    """06_linear and 07_gbm declare a real supersedes hash; a first run must not pass it.

    The hash is a literal in the parameter cell so that running the committed .py
    reproduces the population on record. `run_log/` is not in the repository, so a
    reader's first canonical run finds an empty registry and is the first version of
    its population - and `OfficialPopulation.create` refuses a first version that
    supersedes anything, before any fit happens.
    """
    study = _study(tmp_path)
    declared = "8337482ecb59"
    name = "cme_futures-linear-validation-v1"

    resolved = population_supersedes(study, name=name, declared=declared)
    assert resolved is None

    # 解析步骤使读者能够运行：直接传声明值会被拒绝，经解析后笔记本实际传入的值则被接受。
    prediction = _prediction(study)
    with pytest.raises(ValueError, match="first population version cannot supersede"):
        _population(study, name, prediction, supersedes=declared)
    assert _population(study, name, prediction, supersedes=resolved).supersedes is None


def test_declared_supersedes_is_passed_through_once_a_generation_exists(tmp_path: Path):
    # 中文说明
    # 若此名称已有快照，适用的已声明哈希必须传到登记库。
    """Where the name already has a snapshot, the declared hash must reach the registry."""
    study = _study(tmp_path)
    name = "cme_futures-linear-validation-v1"
    first = _population(study, name, _prediction(study))

    resolved = population_supersedes(study, name=name, declared=first.hash)
    assert resolved == first.hash

    second = _population(study, name, _current_prediction(study, alpha=2.0), supersedes=resolved)
    assert second.supersedes == first.hash
    assert OfficialPopulation.one(study, name=name).hash == second.hash


def test_a_reader_can_run_the_same_notebook_twice_on_a_clean_clone(tmp_path: Path):
    # 中文说明
    # 下列是读者实际经历、但上面两个测试未覆盖的顺序。
    #
    # 上述两个测试分别预置所需的登记库状态，只解析一次。实际读者会在同一登记库连续运行两次已提交笔记本，两次发布相同成员。若规则仅问“名称下是否有任意一代”，第二次就会出错：运行 1 写入的快照自身 supersedes 为 None，运行 2 因已有一代而传入所声明的哈希；登记库要求的是运行 1 写下的哈希，与参数单元格所列不同，故拒绝。
    #
    # fx_pairs 会话在其笔记本的相同构造中报告过这一问题。
    """The sequence a reader actually performs, which the two tests above miss.

    Each of those seeds the registry to the state it wants and resolves once. A reader
    runs the committed notebook twice against one registry, publishing the same members
    both times, and the second run is where a rule keyed on "does this name have any
    generation" fails: run 1 writes a snapshot whose own supersedes is None, run 2 sees
    a generation and offers the declared hash, and the registry refuses because the hash
    it requires is what run 1 wrote, not what the parameter cell names.

    Reported by the fx_pairs session against the same construction in their notebook.
    """
    study = _study(tmp_path)
    name = "cme_futures-linear-validation-v1"
    declared = "8337482ecb59"
    members = _prediction(study)

    first = _population(
        study,
        name,
        members,
        supersedes=population_supersedes(study, name=name, declared=declared),
    )
    assert first.supersedes is None

    # 原样重跑会得到相同成员，因此第二次运行应解析到原快照，不能尝试再取代它。
    second = _population(
        study,
        name,
        members,
        supersedes=population_supersedes(study, name=name, declared=declared),
    )
    assert second.hash == first.hash
    assert OfficialPopulation.one(study, name=name).hash == first.hash


def test_a_disagreeing_supersedes_is_left_for_the_registry_to_refuse(tmp_path: Path):
    # 中文说明
    # 解析过程不能擅自把错误哈希修成正确哈希。
    #
    # 若哈希既不是现行的一代，也不是该代取代的前序，就不能描述登记库的当前状态，故不传入。但成员已变化的集合仍必须由登记库拒绝，并在错误消息中指明所需快照。
    """The resolution must not second-guess a wrong hash into a right one.

    A hash that names neither the generation in force nor the one it supersedes describes
    no state this registry is in, so it is withheld. What must not happen is the run
    proceeding: the changed population still has to be refused, by the registry, with the
    message that names the snapshot required.
    """
    study = _study(tmp_path)
    name = "cme_futures-linear-validation-v1"
    first = _population(study, name, _prediction(study))
    stale = "0" * 12

    resolved = population_supersedes(study, name=name, declared=stale)
    assert resolved is None
    with pytest.raises(ValueError, match=f"must explicitly supersedes {first.hash}"):
        _population(study, name, _current_prediction(study, alpha=2.0), supersedes=resolved)


def test_an_author_declaring_the_generation_in_force_publishes_the_next_one(tmp_path: Path):
    # 中文说明
    # 通过取代旧代，才能将参数修正后的重拟合登记为新版本。
    #
    # `cme_futures-gbm-validation-v1` 含三代，各次运行都声明自己取代的链端。若仅在当前链端已经取代所声明哈希时才允许传入，就会为解决读者第二次运行的问题而阻止作者正式发布。因此当前链端自己的哈希也必须可以解析。
    """Superseding is how a refit under a corrected parameter reaches the record.

    `cme_futures-gbm-validation-v1` holds three generations, each written by a run that
    declared the tip it replaced. Withholding the hash wherever the tip does not already
    supersede it would fix a reader's second run by making that publication impossible,
    so the tip's own hash has to resolve as well.
    """
    study = _study(tmp_path)
    name = "cme_futures-gbm-validation-v1"
    first = _population(study, name, _prediction(study))

    resolved = population_supersedes(study, name=name, declared=first.hash)
    assert resolved == first.hash

    second = _population(study, name, _current_prediction(study, alpha=2.0), supersedes=resolved)
    assert second.supersedes == first.hash
    assert OfficialPopulation.one(study, name=name).hash == second.hash

    # 复现该链端的运行仍声明相同哈希，此时由另一条件匹配，使已提交的笔记本能持续复现发布记录。
    assert population_supersedes(study, name=name, declared=first.hash) == first.hash


def test_a_narrowed_run_under_its_own_population_name_drops_the_builtin_hash(tmp_path: Path):
    # 中文说明
    # 笔记本说明了如何用调用者自选的名称发布缩减运行。
    #
    # 无论内置默认值是什么，该名称的首次发布都是独立的第一代，因此不能继承默认的前序声明。
    """The notebooks document publishing a narrowed run under a caller-chosen name.

    That name is its own first generation whatever the built-in default says, so the
    default must not follow it there.
    """
    study = _study(tmp_path)
    _population(study, "cme_futures-linear-validation-v1", _prediction(study))

    assert population_supersedes(study, name="my-linear-v1", declared="8337482ecb59") is None


def test_preview_never_carries_a_supersedes_hash(tmp_path: Path):
    # 中文说明
    # 预览运行即使能查到已声明哈希，也不能提交它。
    #
    # 这是普通测试容易漏掉的场景。只有当案例的生成目录是真实目录时，`open_study` 才为预览设置独立根目录。维护者工作树用符号链接指向共享产物，`create_experiment` 无法复制，因此 `open_study` 原地读取；`root` 仍是正式案例目录，只有*写入*才重定向到工作区。`population_supersedes` 读取 `study.root`，从而能隔着链接找到正式一代并取回真实哈希。`run_model_population` 拒绝带有这类哈希的预览，导致首次拟合前就停止。只有维护者受影响，CI 的普通检出没有这种链接。
    #
    # 因此，笔记本在正式层级之外应主动不传入声明。测试实际搭建含符号链接的目录；若手工让预览使用隔离目录，则笔记本正确与否测试都可能通过，第一版测试正是这样失去了检验作用。
    """A preview must not offer the declared hash, and the reason is not that it cannot see it.

    This is the shape that matters, and the obvious test misses it. `open_study` gives a preview
    its own root only when the case study's generated directories are real. In a maintainer
    worktree they are symlinks to shared artifacts, which `create_experiment` cannot copy, so
    `open_study` reads them in place - `root` stays the canonical case directory and only the
    *writes* are redirected to the workspace. `population_supersedes` reads `study.root`, so in
    that layout a preview resolves the canonical generation and gets back a real hash.
    `run_model_population` refuses a preview carrying one, so the run dies before its first fit,
    and it dies only for the maintainer - the CI checkout has no symlinks and reads clean.

    So the notebooks withhold the declaration outside the canonical tier rather than relying on
    the lookup to fail. This builds the symlinked layout rather than describing it: pointing a
    preview at a hand-made isolated root would pass whether or not the notebooks did that, which
    is exactly how the first version of this test was vacuous.
    """
    released = _study(tmp_path / "released")
    name = "cme_futures-linear-validation-v1"
    first = _population(released, name, _prediction(released))

    release_root = tmp_path / "worktree"
    case_dir = release_root / "case_studies" / "cme_futures"
    case_dir.mkdir(parents=True)
    (release_root / "case_studies" / "config").symlink_to(
        REPO_ROOT / "case_studies" / "config", target_is_directory=True
    )
    (case_dir / "config").symlink_to(
        REPO_ROOT / "case_studies" / "cme_futures" / "config", target_is_directory=True
    )
    for generated in ("features", "labels", "run_log"):
        target = released.root / generated
        target.mkdir(exist_ok=True)
        (case_dir / generated).symlink_to(target, target_is_directory=True)

    preview = open_study(
        "cme_futures",
        execution_tier="preview",
        workspace=tmp_path / "preview-workspace",
        release_root=release_root,
    )
    # 测试前提：若 open_study 以后也为符号链接形式的预览提供独立根目录，本测试便不再描述笔记本所防情形，应重新审视其设计。
    assert preview.root == case_dir
    assert (preview.root / "run_log").is_symlink()

    # 检查辅助函数本身的行为。在 #637 之前，它先读登记库再检查层级，因此会沿上述链接发现正式一代并提供哈希。#637 改为先确定层级，库现在会自行不传哈希；笔记本的 `supersedes_declaration` 成为第二道保护。仍需断言此行为，因为这正是搭建符号链接布局要核验的保证。
    assert population_supersedes(preview, name=name, declared=first.hash) is None

    # 检查笔记本实际传的内容。两本都用各自的层级调用 `supersedes_declaration`，下面的组合正是它们实际求值的表达式。
    assert supersedes_declaration("preview", first.hash) is None
    assert (
        population_supersedes(
            preview, name=name, declared=supersedes_declaration("preview", first.hash)
        )
        is None
    )

    # 正式层级仍应访问登记库，避免一种在所有层级都不传声明的实现也能通过。
    #
    # 现在无须调用 `activate`，就能将这里的正式运行与上面的预览区分开来。#637 仅从 `ML4T_OUTPUT_DIR` 读取层级，而 `activate` 在整个进程中设置这个标记。因此，打开预览后，正式层级的调用也会省略哈希，测试只得在两次调用之间重新设置标记。#639 将研究对象传给 `_preview_is_active`，并将标记路径的父目录与该研究对象的 `output_root` 比较，两次调用因而不再相互干扰。
    assert supersedes_declaration("canonical", first.hash) == first.hash
    assert (
        population_supersedes(
            released, name=name, declared=supersedes_declaration("canonical", first.hash)
        )
        == first.hash
    )


def test_sdf_checkpoints_chosen_on_validation_never_reach_the_selection_pool() -> None:
    # 中文说明
    # 13_backtest 的可选范围不包括这四个拟合状态别名。
    #
    # 随机折现因子模型保留四个检查点。库根据验证集，在两个训练阶段各选出验证损失最低和验证夏普比率最高的检查点。下游筛选按验证夏普比率排名。如果把这些检查点作为普通成员发布，某个检查点就可能凭借当初用于选中它的同一批数据，在候选集合中胜出。
    #
    # 测试依据库中具名的检查点断言它们已被排除。`_sdf_checkpoint_label` 将两个阶段编码到同一条整数轴上，因此发布值的正负号只是编码方式的结果，不能作为排除检查点的约定。
    """The four fitted-state aliases are excluded from what 13_backtest can select.

    The stochastic discount factor keeps four checkpoints the library picked by reading the
    validation split: best validation loss and best validation Sharpe, in each of its two
    training phases. Selection downstream ranks on validation Sharpe, so publishing them as
    ordinary members would let a checkpoint win the pool on the same data that chose it.

    The exclusion is asserted against the library's named checkpoints, not against the sign
    of the published value: `_sdf_checkpoint_label` packs both phases onto one integer axis,
    so the signs are an artifact of that packing rather than a contract.
    """
    pytest.importorskip("ml4t.models.stochastic_discount_factor.model")

    from ml4t.models.stochastic_discount_factor.model import (
        VAL_BEST_LOSS_CONDITIONAL,
        VAL_BEST_LOSS_UNCONDITIONAL,
        VAL_BEST_SHARPE_CONDITIONAL,
        VAL_BEST_SHARPE_UNCONDITIONAL,
    )

    from case_studies.utils.latent_factors.cv import _expected_latent_checkpoints
    from case_studies.utils.latent_factors.library_bridge import _sdf_checkpoint_label

    setup = yaml.safe_load(
        (Path(research_workflow.__file__).parent / "config" / "setup.yaml").read_text()
    )
    model_kwargs = setup["modeling"]["latent_factors"]["model_kwargs"]["sdf"]
    n_epochs_unc = int(model_kwargs.get("n_epochs_unc", 256))
    chosen_on_validation = {
        _sdf_checkpoint_label(checkpoint, n_epochs_unc=n_epochs_unc)
        for checkpoint in (
            VAL_BEST_LOSS_UNCONDITIONAL,
            VAL_BEST_SHARPE_UNCONDITIONAL,
            VAL_BEST_LOSS_CONDITIONAL,
            VAL_BEST_SHARPE_CONDITIONAL,
        )
    }
    n_epochs = max(int(value) for value in model_kwargs["checkpoint_epochs"])
    published = set(
        _expected_latent_checkpoints("sdf", n_epochs=n_epochs, model_kwargs=model_kwargs)
    )
    fitted = set(
        _expected_latent_checkpoints(
            "sdf",
            n_epochs=n_epochs,
            model_kwargs=model_kwargs,
            include_internal_aliases=True,
        )
    )

    assert published
    assert not published & chosen_on_validation
    assert fitted - published == chosen_on_validation


def test_a_preview_request_backtests_its_own_preview_prediction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 中文说明
    # 决策产物必须遵循所属预测的层级。
    #
    # `publish_product_weights` 此前总是传入 `canonical=True`，而 `DecisionArtifact.publish` 使用 `include_preview=not canonical` 解析谱系（research/decisions.py:192）。这会只在正式登记库查找预览预测，导致回测尚未执行，就因自身输入出现 `Unknown result hash` 而发布失败。CI 中所有预测都是预览，结果 cme_futures 的 13 至 17 号笔记本每次 CI 都失败。
    """The decision artifact must follow its prediction's tier rather than assert canonical.

    `publish_product_weights` was called with a hardcoded `canonical=True`, and
    `DecisionArtifact.publish` resolves its lineage with `include_preview=not canonical`
    (research/decisions.py:192). A preview prediction was therefore looked up in the canonical
    registry only, and the publish failed on its own input with `Unknown result hash` before any
    backtest ran. That took cme_futures' notebooks 13 through 17 red in every CI run, because CI
    is the one environment where every prediction is a preview one.
    """
    prices = _product_prices()
    path = FuturesPricePath(
        prices=prices,
        audit=pl.DataFrame(
            {
                "product": ["ES", "NQ"],
                "position": [0, 0],
                "timestamp": [prices.item(0, "timestamp"), prices.item(1, "timestamp")],
                "cum_ratio": [1.0, 1.0],
            }
        ),
        roll_transitions=pl.DataFrame(),
        expiry_rules=_expiry_rules(["ES", "NQ"]),
    )
    monkeypatch.setattr(research_workflow, "load_futures_price_path", lambda *a, **k: path)

    study = _study(tmp_path)
    study.activate("preview")
    prediction = _labelled_prediction(
        study, label="fwd_ret_21d", alpha=1.0, execution_tier="preview"
    )
    assert prediction.execution_tier == "preview", "the fixture must publish a preview prediction"

    execution = run_official_backtest_requests(
        study,
        strategy_request_frame(
            [
                {
                    "request_name": "preview-equal-weight-k1",
                    "prediction_hash": prediction.hash,
                    "label": "fwd_ret_21d",
                    "signal": {"method": "equal_weight_top_k", "top_k": 1},
                    "allocation": None,
                    "risk": None,
                    "costs": None,
                    "chapter": "ch16",
                }
            ]
        ),
        population_name=None,
    )

    assert execution.population is None, "a preview run publishes no official population"
    (result,) = execution.results
    assert result.execution_tier == "preview"
    assert result.complete
    assert execution.catalog_rows.item(0, "source") == "computed"


def test_a_preview_run_is_refused_an_official_population(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 中文说明
    # 在预览运行中，只要指定集合名称就必须报错，防止发布预览快照。
    """Naming a population under preview must fail rather than publish a preview snapshot."""
    prices = _product_prices()
    path = FuturesPricePath(
        prices=prices,
        audit=pl.DataFrame(
            {
                "product": ["ES", "NQ"],
                "position": [0, 0],
                "timestamp": [prices.item(0, "timestamp"), prices.item(1, "timestamp")],
                "cum_ratio": [1.0, 1.0],
            }
        ),
        roll_transitions=pl.DataFrame(),
        expiry_rules=_expiry_rules(["ES", "NQ"]),
    )
    monkeypatch.setattr(research_workflow, "load_futures_price_path", lambda *a, **k: path)

    study = _study(tmp_path)
    study.activate("preview")
    prediction = _labelled_prediction(
        study, label="fwd_ret_21d", alpha=1.0, execution_tier="preview"
    )
    requests = strategy_request_frame(
        [
            {
                "request_name": "preview-equal-weight-k1",
                "prediction_hash": prediction.hash,
                "label": "fwd_ret_21d",
                "signal": {"method": "equal_weight_top_k", "top_k": 1},
                "allocation": None,
                "risk": None,
                "costs": None,
                "chapter": "ch16",
            }
        ]
    )

    with pytest.raises(ValueError, match="cannot create an official population"):
        run_official_backtest_requests(study, requests, population_name="cme_futures-preview-v1")


def test_the_preview_prediction_cap_is_per_label_not_global(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 中文说明
    # 每个声明的标签分别获得不超过上限的份额，测试调用笔记本实际使用的代码。
    #
    # 此测试过去在测试体内重写表达式，用整体 head 对照分组 head，只检验了 Polars 语义。即使 `13_backtest` 退回一次全局 `.head(...)` 也能通过。如今直接调用笔记本所用的 `preview_prediction_candidates`。
    #
    # 夹具针对辅助函数自身判空捕捉不到的情况。某标签完全被挤掉会当场报错，难发现的是仍非空但少于应得份额。若 `fwd_ret_21d` 有一组预测、`fwd_ret_5d` 有三组，上限为二，表会先排 `fwd_ret_21d`（`"2" < "5"`），整体只取前二就会给它们各一行；两者均非空，但 `fwd_ret_5d` 悄悄少于配给的两行。需要核对各标签计数。
    """Each declared label gets up to the cap, through the code the notebook actually calls.

    The previous version of this test rebuilt the expression inside the test and compared a
    global head against a grouped one, which asserts Polars' semantics: it would have kept
    passing if `13_backtest` regressed to a single `.head(...)`. It now calls
    `preview_prediction_candidates`, which is what the notebook calls.

    The fixture is built for the case the helper's own emptiness check does NOT catch. A
    label starved to zero raises there, so it needs no assertion here. A label reduced merely
    BELOW its budget raises nothing and is the quiet one: with `fwd_ret_21d` holding one
    prediction and `fwd_ret_5d` three, and a cap of two, the frame sorts `fwd_ret_21d` first
    (`"2" < "5"`) so a global head of two returns one row for each - neither label empty, and
    `fwd_ret_5d` silently short of the two it was allotted. The counts are what pin it.
    """
    study = _study(tmp_path)
    study.activate("preview")
    for label, alphas in (("fwd_ret_21d", (1.0,)), ("fwd_ret_5d", (4.0, 5.0, 6.0))):
        for alpha in alphas:
            _labelled_prediction(study, label=label, alpha=alpha, execution_tier="preview")

    selected = research_workflow.preview_prediction_candidates(
        study, labels=("fwd_ret_21d", "fwd_ret_5d"), limit=2
    )

    counts = dict(selected.group_by("label").len().iter_rows())
    assert counts == {"fwd_ret_21d": 1, "fwd_ret_5d": 2}


def test_preview_prediction_selection_refuses_a_label_it_found_nothing_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 中文说明
    # 已声明标签若没有预览预测，应给出标签名，不能静默丢弃。
    """A declared label with no preview predictions is named, not silently dropped."""
    study = _study(tmp_path)
    study.activate("preview")
    _labelled_prediction(study, label="fwd_ret_21d", alpha=1.0, execution_tier="preview")

    with pytest.raises(RuntimeError, match="fwd_ret_5d"):
        research_workflow.preview_prediction_candidates(
            study, labels=("fwd_ret_21d", "fwd_ret_5d"), limit=2
        )


def test_wrapper_stamps_the_tier_it_was_opened_for_and_the_notebook_that_opened_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # 中文说明
    # 案例自带的 `open_study` 应标记与库中 `open_study` 相同的字段。
    #
    # `research_workflow.open_study` 重新实现了库的构造过程，因此可能偏离。它曾漏掉库在每个构造位置都会设置的两个字段。
    #
    # `execution_tier` 缺失可能使错误结果被发布。`OfficialPopulation.create` 读取这一字段拒绝预览成员（`research/population.py:90`）。研究对象若没建立该字段，不论实际如何打开都报告 `canonical`，所以通过此包装器发布的预览没有触发拒绝。`entry_point` 则记录训练运行由哪本笔记本写入，漏掉后 CME 的全部 186 行均为 NULL（#930）。
    #
    # 两个层级通过各自路径构建，因此两者都要断言；只修复一条路径无法证明另一条也正确。
    """The case study's own `open_study` must stamp what the library `open_study` stamps.

    `research_workflow.open_study` restates the library's construction rather than calling it,
    and a restatement drifts. It had dropped two fields the library sets at every one of its
    construction sites.

    `execution_tier` is the one that can publish something wrong. `OfficialPopulation.create`
    refuses a preview member by reading exactly that field (`research/population.py:90`), and a
    study built without it reports `canonical` whatever it was opened for - so a preview through
    this wrapper was refused by nothing. `entry_point` is the column that answers which notebook
    wrote a training run, and with it dropped every one of cme's 186 rows is NULL (#930).

    Both tiers are asserted because the wrapper constructs them on separate paths, and a fix to
    one says nothing about the other.
    """
    from case_studies.cme_futures import research_workflow

    released = _study(tmp_path / "released")

    release_root = tmp_path / "worktree"
    case_dir = release_root / "case_studies" / "cme_futures"
    case_dir.mkdir(parents=True)
    (release_root / "case_studies" / "config").symlink_to(
        REPO_ROOT / "case_studies" / "config", target_is_directory=True
    )
    (case_dir / "config").symlink_to(
        REPO_ROOT / "case_studies" / "cme_futures" / "config", target_is_directory=True
    )
    for generated in ("features", "labels", "run_log"):
        target = released.root / generated
        target.mkdir(exist_ok=True)
        (case_dir / generated).symlink_to(target, target_is_directory=True)

    monkeypatch.setattr(research_workflow, "REPO_ROOT", release_root)

    preview = research_workflow.open_study(
        execution_tier="preview",
        workspace=tmp_path / "preview-workspace",
        entry_point="09_dl_lstm",
    )
    assert preview.execution_tier is ExecutionTier.PREVIEW
    assert preview.entry_point == "09_dl_lstm"

    canonical = research_workflow.open_study(
        execution_tier="canonical",
        workspace=tmp_path / "canonical-workspace",
        entry_point="08_tabular_dl",
    )
    assert canonical.execution_tier is ExecutionTier.CANONICAL
    assert canonical.entry_point == "08_tabular_dl"
