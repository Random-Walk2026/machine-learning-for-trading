from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import polars as pl
import pytest

from case_studies.research import (
    CandidateSet,
    DecisionArtifact,
    EligibilityManifest,
    OfficialPopulation,
    PredictionResult,
    ResolvedModelRequest,
    Result,
    StateTransitionPolicy,
    Study,
    plan_backtests,
    run_backtests,
    run_models,
    snapshot_official_models,
)
from case_studies.utils import linear
from case_studies.utils.registry import metrics as registry_metrics
from case_studies.utils.registry import (
    prediction_hash_from_parts,
    register_backtest_fold_metrics,
    register_backtest_run,
)
from tests.test_research_contract_catalog import _publish, _resolved_spec, _tree_digest
from tests.test_research_flow import _prices
from tests.test_research_models import _linear_study
from tests.test_research_registry import _predictions, _training_spec
from tests.test_research_workspace import _seed_release


def _study(tmp_path: Path) -> Study:
    return Study.open(
        "etfs", workspace=tmp_path / "workspace", release_root=_seed_release(tmp_path)
    )


def _publish_prediction(study: Study, *, alpha: float, checkpoint: int) -> str:
    training = study.results.register_training(_resolved_spec(alpha=alpha))
    frame = _predictions().with_columns((pl.col("y_score") * alpha).alias("y_score"))
    return study.results.publish_predictions(
        training,
        checkpoint_kind="epoch",
        checkpoint_value=checkpoint,
        split="validation",
        predictions=frame,
        expected_keys=frame.select("symbol", "timestamp", "fold_id"),
    ).hash


def _backtest_count(study: Study) -> int:
    with sqlite3.connect(study.root / "run_log" / "registry.db") as db:
        return db.execute("SELECT COUNT(*) FROM backtest_runs").fetchone()[0]


def test_run_models_returns_catalog_rows_and_diagnostics(tmp_path: Path, monkeypatch) -> None:
    study = _linear_study(tmp_path, monkeypatch)
    request = study.model(family="linear", label="fwd_ret_1d", config_name="ridge")

    execution = run_models(study, requests=[request])

    assert execution.catalog_rows.height == 1
    assert (
        execution.catalog_rows.item(0, "prediction_hash") == execution.runs[0].predictions[0].hash
    )
    assert execution.catalog_rows.item(0, "identity_status") == "current"
    assert execution.catalog_rows.item(0, "complete") is True
    assert execution.diagnostics[0]["status"] == "completed"
    assert execution.diagnostics[0]["fitted_folds"] == [0, 1]


def test_individual_and_batch_linear_execution_are_equivalent(tmp_path: Path, monkeypatch) -> None:
    individual_study = _linear_study(tmp_path / "individual", monkeypatch)
    individual_runs = []
    for alpha in (1.0, 2.0):
        request = individual_study.model(
            family="linear",
            label="fwd_ret_1d",
            config_name="ridge",
            overrides={"alpha": alpha},
        )
        individual_runs.append(run_models(individual_study, requests=[request]).runs[0])

    batch_study = _linear_study(tmp_path / "batch", monkeypatch)
    batch_requests = [
        batch_study.model(
            family="linear",
            label="fwd_ret_1d",
            config_name="ridge",
            overrides={"alpha": alpha},
        )
        for alpha in (1.0, 2.0)
    ]
    batch_runs = run_models(batch_study, requests=batch_requests).runs

    assert [run.training.hash for run in individual_runs] == [
        run.training.hash for run in batch_runs
    ]
    for individual, batch in zip(individual_runs, batch_runs, strict=True):
        assert individual.predictions[0].hash == batch.predictions[0].hash
        assert individual.predictions[0].load().equals(batch.predictions[0].load())


def test_backtest_selection_validation_fails_before_any_write(tmp_path: Path) -> None:
    study = _study(tmp_path)
    prediction_hash = _publish_prediction(study, alpha=1.0, checkpoint=1)
    selected = study.predictions.table().filter(pl.col("prediction_hash") == prediction_hash)

    with pytest.raises(ValueError, match="required identity columns"):
        run_backtests(
            study,
            predictions=selected.drop("training_hash"),
            signal={"method": "equal_weight_top_k", "top_k": 1},
            prices=_prices(),
        )
    with pytest.raises(ValueError, match="duplicate|ambiguous"):
        run_backtests(
            study,
            predictions=pl.concat([selected, selected]),
            signal={"method": "equal_weight_top_k", "top_k": 1},
            prices=_prices(),
        )

    assert _backtest_count(study) == 0


def test_prediction_publication_rejects_eligibility_manifest_mismatch(tmp_path: Path) -> None:
    study = _study(tmp_path)
    training = study.results.register_training(_training_spec())
    frame = _predictions()
    manifest = EligibilityManifest.resolve(
        frame.select(pl.col("symbol"), pl.col("timestamp"), pl.col("fold_id").alias("fold")),
        source_identity={"labels": "labels-a", "features": "features-a"},
        logic_identity={"implementation": "eligibility-a"},
    )

    with pytest.raises(ValueError, match="coverage is partial"):
        study.results.publish_predictions(
            training,
            checkpoint_kind="final",
            checkpoint_value=None,
            split="validation",
            predictions=frame.head(1),
            expected_keys=manifest,
        )

    with sqlite3.connect(study.root / "run_log" / "registry.db") as db:
        assert db.execute("SELECT COUNT(*) FROM prediction_sets").fetchone() == (0,)


def test_catalog_one_reports_fields_that_disambiguate_matches(tmp_path: Path) -> None:
    study = _study(tmp_path)
    _publish_prediction(study, alpha=1.0, checkpoint=1)
    _publish_prediction(study, alpha=2.0, checkpoint=2)

    with pytest.raises(ValueError, match="checkpoint_value.*training_hash"):
        study.predictions.one(config_name="ridge")


def test_prediction_catalog_freezes_only_authoritative_polars_rows(tmp_path: Path) -> None:
    study = _study(tmp_path)
    first = _publish_prediction(study, alpha=1.0, checkpoint=1)
    second = _publish_prediction(study, alpha=2.0, checkpoint=2)
    selected = study.predictions.table().filter(pl.col("prediction_hash").is_in([first, second]))

    frozen = study.predictions.freeze(selected, name="visible-model-selection")

    assert frozen.member_kind == "prediction"
    assert frozen.members == tuple(sorted((first, second)))
    assert CandidateSet.one(study, name="visible-model-selection").hash == frozen.hash
    altered = selected.with_columns(pl.lit("altered-training").alias("training_hash"))
    with pytest.raises(ValueError, match="altered lineage.*training_hash"):
        study.predictions.freeze(altered, name="altered")
    with pytest.raises(ValueError, match="duplicate.*ambiguous"):
        study.predictions.freeze(pl.concat([selected, selected]), name="duplicate")

    training = study.results.register_training(_resolved_spec(alpha=3.0))
    frame = _predictions()
    partial = study.results.publish_predictions(
        training,
        checkpoint_kind="epoch",
        checkpoint_value=3,
        split="validation",
        predictions=frame.head(1),
        expected_keys=frame.select("symbol", "timestamp", "fold_id"),
        allow_partial=True,
    )
    partial_selection = study.predictions.table().filter(pl.col("prediction_hash") == partial.hash)
    with pytest.raises(ValueError, match="partial"):
        study.predictions.freeze(partial_selection, name="partial")


def test_version_3_candidate_protocol_uses_computation_cv_identity(tmp_path: Path) -> None:
    study = _study(tmp_path)
    first_hash = _publish_prediction(study, alpha=1.0, checkpoint=1)
    changed = _resolved_spec(alpha=2.0)
    changed["computation"]["cv"]["identity"] = "cv-b"
    second_hash = _publish(study.root, spec=changed, score_shift=0.1)
    first = Result.open(study, first_hash)
    second = Result.open(study, second_hash)

    with pytest.raises(ValueError, match="protocol-incompatible.*cv"):
        CandidateSet.create(study, "incompatible-cv", [first, second])


def test_n_catalog_rows_fan_out_to_n_independent_backtests(tmp_path: Path) -> None:
    study = _study(tmp_path)
    first = _publish_prediction(study, alpha=1.0, checkpoint=1)
    second = _publish_prediction(study, alpha=2.0, checkpoint=2)
    selected = study.predictions.table().filter(pl.col("prediction_hash").is_in([first, second]))

    execution = run_backtests(
        study,
        predictions=selected,
        signal={"method": "equal_weight_top_k", "top_k": 1},
        prices=_prices(),
    )

    assert len(execution.results) == 2
    assert len({result.hash for result in execution.results}) == 2
    assert {item["prediction_hash"] for item in execution.diagnostics} == {first, second}
    assert _backtest_count(study) == 2
    assert execution.population is not None
    assert execution.population.require_complete() == tuple(
        sorted(result.hash for result in execution.results)
    )
    assert "backtest_hash" in execution.catalog_rows.columns
    assert execution.catalog_rows.height == 2
    assert set(execution.catalog_rows["prediction_hash"]) == {first, second}
    candidate_set = study.backtests.freeze(
        execution.catalog_rows,
        name="two-backtests",
    )
    with pytest.raises(ValueError, match="disambiguate.*checkpoint_value"):
        study.backtests.one(config_name="ridge")
    with pytest.raises(ValueError, match="required identity columns"):
        study.backtests.freeze(
            execution.catalog_rows.drop("training_hash"),
            name="missing-backtest-lineage",
        )
    assert CandidateSet.one(study, name="two-backtests").hash == candidate_set.hash
    assert len(candidate_set.ranked_validation_sharpe()) == 2
    assert len(candidate_set.ranked_validation_sharpe(limit=1)) == 1


def test_backtest_catalog_is_typed_and_filters_nested_model_and_strategy_fields(
    tmp_path: Path,
) -> None:
    study = _study(tmp_path)
    prediction_hash = _publish_prediction(study, alpha=1.0, checkpoint=1)
    selected = study.predictions.table().filter(pl.col("prediction_hash") == prediction_hash)

    execution = run_backtests(
        study,
        predictions=selected,
        signal={"method": "equal_weight_top_k", "top_k": 1},
        prices=_prices(),
        allocation={"method": "equal_weight"},
    )
    catalog = study.backtests.table()
    filtered = catalog.filter(
        (pl.col("model__params__alpha") == 1.0)
        & (pl.col("strategy__signal__top_k") == 1)
        & (pl.col("strategy__allocation__method") == "equal_weight")
    )

    assert filtered.height == 1
    assert filtered.item(0, "backtest_hash") == execution.results[0].hash
    assert filtered.item(0, "completion_state") == "complete"
    assert filtered.item(0, "complete") is True
    assert filtered.schema["model__params__alpha"] == pl.Float64
    assert filtered.schema["strategy__signal__top_k"] == pl.Int64
    assert filtered.schema["sharpe"] == pl.Float64
    assert filtered.item(0, "spec_json") == execution.results[0].registry_record()["spec_json"]
    altered = filtered.with_columns(pl.lit("wrong-prediction").alias("prediction_hash"))
    with pytest.raises(ValueError, match="altered lineage.*prediction_hash"):
        study.backtests.freeze(altered, name="altered-backtest")
    with sqlite3.connect(study.root / "run_log" / "registry.db") as db:
        db.execute(
            "DELETE FROM backtest_metrics WHERE backtest_hash = ?",
            (execution.results[0].hash,),
        )
        db.commit()
    partial = study.backtests.table().filter(pl.col("backtest_hash") == execution.results[0].hash)
    with pytest.raises(ValueError, match="partial"):
        study.backtests.freeze(partial, name="partial-backtest")


def test_backtest_planning_resolves_every_identity_without_writes(tmp_path: Path) -> None:
    study = _study(tmp_path)
    first = _publish_prediction(study, alpha=1.0, checkpoint=1)
    second = _publish_prediction(study, alpha=2.0, checkpoint=2)
    selected = study.predictions.table().filter(pl.col("prediction_hash").is_in([first, second]))

    plan = plan_backtests(
        study,
        predictions=selected,
        signal={"method": "equal_weight_top_k", "top_k": 1},
        prices=_prices(),
    )

    assert len(plan.members) == 2
    assert len(set(plan.expected_hashes)) == 2
    assert {member.prediction_hash for member in plan.members} == {first, second}
    assert _backtest_count(study) == 0


def test_explicit_backtest_bridge_preserves_strategy_identity_and_returns(tmp_path: Path) -> None:
    direct_study = _study(tmp_path / "direct")
    direct_prediction_hash = _publish_prediction(
        direct_study,
        alpha=1.0,
        checkpoint=1,
    )
    direct_prediction = Result.open(direct_study, direct_prediction_hash)
    assert isinstance(direct_prediction, PredictionResult)
    direct_strategy = direct_study.strategy(
        prediction=direct_prediction,
        signal={"method": "equal_weight_top_k", "top_k": 1},
    )
    expected_identity = direct_strategy.identity(prices=_prices())
    direct_result = direct_strategy.run(prices=_prices())

    explicit_study = _study(tmp_path / "explicit")
    explicit_prediction_hash = _publish_prediction(
        explicit_study,
        alpha=1.0,
        checkpoint=1,
    )
    selected = explicit_study.predictions.table().filter(
        pl.col("prediction_hash") == explicit_prediction_hash
    )
    plan = plan_backtests(
        explicit_study,
        predictions=selected,
        signal={"method": "equal_weight_top_k", "top_k": 1},
        prices=_prices(),
    )
    explicit_result = run_backtests(
        explicit_study,
        predictions=selected,
        signal={"method": "equal_weight_top_k", "top_k": 1},
        prices=_prices(),
    ).results[0]

    assert plan.expected_hashes == (expected_identity,)
    assert direct_result.hash == explicit_result.hash == expected_identity
    direct_returns = (
        direct_result.root / "run_log" / "backtest" / direct_result.hash / "daily_returns.parquet"
    )
    explicit_returns = (
        explicit_result.root
        / "run_log"
        / "backtest"
        / explicit_result.hash
        / "daily_returns.parquet"
    )
    assert pl.read_parquet(direct_returns).equals(pl.read_parquet(explicit_returns))


def test_backtest_population_precedes_writes_and_retry_reuses_completed_results(
    tmp_path: Path, monkeypatch
) -> None:
    from case_studies.research.strategy import Strategy

    study = _study(tmp_path)
    first = _publish_prediction(study, alpha=1.0, checkpoint=1)
    second = _publish_prediction(study, alpha=2.0, checkpoint=2)
    selected = study.predictions.table().filter(pl.col("prediction_hash").is_in([first, second]))
    planned = plan_backtests(
        study,
        predictions=selected,
        signal={"method": "equal_weight_top_k", "top_k": 1},
        prices=_prices(),
    )
    original_run = Strategy.run
    calls = 0
    observed_population_hash = None

    def fail_second(self, *, prices=None):
        nonlocal calls, observed_population_hash
        calls += 1
        population = OfficialPopulation.one(study, name="planned-backtests")
        observed_population_hash = population.hash
        assert population.members == tuple(sorted(planned.expected_hashes))
        if calls == 1:
            assert _backtest_count(study) == 0
            return original_run(self, prices=prices)
        raise RuntimeError("induced second backtest failure")

    monkeypatch.setattr(Strategy, "run", fail_second)
    with pytest.raises(RuntimeError, match="induced second backtest failure"):
        run_backtests(
            study,
            predictions=selected,
            signal={"method": "equal_weight_top_k", "top_k": 1},
            prices=_prices(),
            population_name="planned-backtests",
        )

    population = OfficialPopulation.open(study, str(observed_population_hash))
    with pytest.raises(ValueError, match="missing"):
        population.require_complete()
    assert _backtest_count(study) == 1

    monkeypatch.setattr(Strategy, "run", original_run)
    retried = run_backtests(
        study,
        predictions=selected,
        signal={"method": "equal_weight_top_k", "top_k": 1},
        prices=_prices(),
        population_name="planned-backtests",
    )

    assert retried.population_hash == observed_population_hash
    assert [item["status"] for item in retried.diagnostics] == ["reused", "completed"]
    assert retried.population is not None
    assert retried.population.require_complete() == tuple(sorted(planned.expected_hashes))
    assert [result.hash for result in retried.results] == list(planned.expected_hashes)

    interrupted_hash = retried.results[0].hash
    with sqlite3.connect(study.root / "run_log" / "registry.db") as db:
        db.execute(
            "DELETE FROM backtest_metrics WHERE backtest_hash = ?",
            (interrupted_hash,),
        )
        db.commit()
    with pytest.raises(ValueError, match="partial"):
        retried.population.require_complete()

    repaired = run_backtests(
        study,
        predictions=selected,
        signal={"method": "equal_weight_top_k", "top_k": 1},
        prices=_prices(),
        population_name="planned-backtests",
    )

    assert [item["status"] for item in repaired.diagnostics] == ["completed", "reused"]
    assert repaired.population is not None
    assert repaired.population.require_complete() == tuple(sorted(planned.expected_hashes))


def test_strategy_change_creates_a_backtest_without_retraining(tmp_path: Path) -> None:
    study = _study(tmp_path)
    prediction_hash = _publish_prediction(study, alpha=1.0, checkpoint=1)
    selected = study.predictions.table().filter(pl.col("prediction_hash") == prediction_hash)
    with sqlite3.connect(study.root / "run_log" / "registry.db") as db:
        before = {
            table: db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            for table in ("training_runs", "prediction_sets")
        }

    first = run_backtests(
        study,
        predictions=selected,
        signal={"method": "equal_weight_top_k", "top_k": 1},
        prices=_prices(),
    )
    second = run_backtests(
        study,
        predictions=selected,
        signal={"method": "equal_weight_top_k", "top_k": 2},
        prices=_prices(),
    )

    assert first.results[0].hash != second.results[0].hash
    with sqlite3.connect(study.root / "run_log" / "registry.db") as db:
        after = {
            table: db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            for table in ("training_runs", "prediction_sets")
        }
    assert after == before


def test_custom_stateful_decision_backtests_but_requires_promotion_for_candidates(
    tmp_path: Path,
) -> None:
    study = _study(tmp_path)
    prediction_hash = _publish_prediction(study, alpha=1.0, checkpoint=1)
    selected = study.predictions.table().filter(pl.col("prediction_hash") == prediction_hash)
    decisions = (
        _predictions()
        .select("symbol", "timestamp")
        .with_columns(pl.Series("position", [1.0, -1.0]))
    )
    artifact = DecisionArtifact.publish(
        study,
        kind="target_positions",
        decisions=decisions,
        prediction_hashes=[prediction_hash],
        parameters={"generator": "ordinary_python", "cadence": "1d"},
        state_transition_policy=StateTransitionPolicy(
            fold_boundary="liquidate",
            temporal_gap="reset",
        ),
    )

    execution = run_backtests(
        study,
        predictions=selected,
        signal={"method": "equal_weight_top_k", "top_k": 1},
        prices=_prices(),
        execution_mode="vectorized",
        decision=artifact,
    )
    result = execution.results[0]

    assert execution.population is None
    assert result.spec()["decision_artifact"]["hash"] == artifact.hash
    assert result.spec()["decision_artifact"]["state_transition_policy"] == {
        "fold_boundary": "liquidate",
        "temporal_gap": "reset",
    }
    with pytest.raises(ValueError, match="exploratory decision"):
        CandidateSet.create(study, "exploratory-decision", [result])
    with pytest.raises(ValueError, match="exploratory decision"):
        OfficialPopulation.create(
            study,
            name="exploratory-decision",
            member_kind="backtest",
            members=[result.hash],
        )
    with pytest.raises(ValueError, match="exploratory.*official population"):
        run_backtests(
            study,
            predictions=selected,
            signal={"method": "equal_weight_top_k", "top_k": 1},
            prices=_prices(),
            execution_mode="vectorized",
            decision=artifact,
            population_name="exploratory-must-not-be-official",
        )


def test_preview_prediction_is_excluded_from_official_population(
    tmp_path: Path, monkeypatch
) -> None:
    study = _linear_study(tmp_path, monkeypatch)
    preview = (
        run_models(
            study,
            requests=[
                study.model(
                    family="linear",
                    label="fwd_ret_1d",
                    config_name="ridge",
                    execution_tier="preview",
                    preview_reductions={"folds": [0]},
                )
            ],
        )
        .runs[0]
        .predictions[0]
    )

    assert study.predictions.table().is_empty()
    preview_selection = study.predictions.table(include_preview=True)
    assert preview_selection.height == 1
    with pytest.raises(ValueError, match="preview.*candidate set"):
        study.predictions.freeze(preview_selection, name="preview-must-not-freeze")
    # 先切回正式层级。层级属于进程环境并会持续生效：`run_models` 为每个请求调用 `study.activate`，之后无人恢复，所以此处进程仍在预览层。`OfficialPopulation.create` 先检查运行层级，再检查成员（population.py，`_refuse_preview_activation`）。如不切回，只会先触发运行级保护，永远到不了此处要验证的成员层级检查。笔记本从预览转入正式步骤时也会重新激活。
    study.activate("canonical")
    with pytest.raises(ValueError, match="preview.*cannot enter"):
        OfficialPopulation.create(
            study,
            name="preview-must-not-enter-official",
            member_kind="prediction",
            members=[preview.hash],
        )
    with monkeypatch.context() as canonical_env:
        canonical_env.delenv("ML4T_OUTPUT_DIR", raising=False)
        with pytest.raises(ValueError, match="preview.*cannot enter"):
            OfficialPopulation.create(
                study,
                name="preview-must-not-enter-official",
                member_kind="prediction",
                members=[preview.hash],
            )
    preview_returns = pl.DataFrame({"timestamp": ["2024-01-05"], "return": [0.01]}).with_columns(
        pl.col("timestamp").str.to_date()
    )
    preview_backtest_hash = register_backtest_run(
        "etfs",
        preview.hash,
        {
            "identity_version": 2,
            "execution_tier": "preview",
            "strategy": {"signal": {"method": "equal_weight_top_k", "top_k": 1}},
        },
        stage="signal",
        returns=preview_returns,
        metrics={"sharpe": 1.0},
        case_dir=preview.root,
    )
    preview_backtest_rows = study.backtests.table(include_preview=True).filter(
        pl.col("backtest_hash") == preview_backtest_hash
    )
    assert preview_backtest_rows.item(0, "complete") is True
    with pytest.raises(ValueError, match="preview.*candidate set"):
        study.backtests.freeze(
            preview_backtest_rows,
            name="preview-backtest-must-not-freeze",
        )
    with pytest.raises(ValueError, match="preview.*official population"):
        run_backtests(
            study,
            predictions=preview_selection,
            signal={"method": "equal_weight_top_k", "top_k": 1},
            prices=_prices(),
            execution_mode="vectorized",
            population_name="preview-not-official",
        )
    with sqlite3.connect(study.root / "run_log" / "registry.db") as db:
        assert db.execute("SELECT COUNT(*) FROM official_populations").fetchone() == (0,)


def test_backtest_immutability_uses_the_same_semantic_projection_as_hashing(
    tmp_path: Path,
) -> None:
    study = _study(tmp_path)
    prediction_hash = _publish_prediction(study, alpha=1.0, checkpoint=1)
    returns = pl.DataFrame({"timestamp": ["2024-01-05"], "return": [0.01]}).with_columns(
        pl.col("timestamp").str.to_date()
    )
    first = {
        "identity_version": 3,
        "execution_tier": "canonical",
        "strategy": {
            "signal": {
                "method": "equal_weight_top_k",
                "top_k": 1,
                "direction": "long_only",
            }
        },
        "backtest_config": {"metadata": {"preset_path": "/first/preset.yaml"}},
    }
    equivalent = {
        "identity_version": 3,
        "execution_tier": "canonical",
        "strategy": {"signal": {"method": "equal_weight_top_k", "top_k": 1}},
        "backtest_config": {"metadata": {"preset_path": "/other/preset.yaml"}},
    }

    first_hash = register_backtest_run(
        "etfs",
        prediction_hash,
        first,
        stage="signal",
        returns=returns,
        metrics={"sharpe": 1.0},
        case_dir=study.root,
    )
    with sqlite3.connect(study.root / "run_log" / "registry.db") as db:
        first_spec_json = db.execute(
            "SELECT spec_json FROM backtest_runs WHERE backtest_hash = ?",
            (first_hash,),
        ).fetchone()[0]
        db.execute("DELETE FROM backtest_metrics WHERE backtest_hash = ?", (first_hash,))
        db.commit()
    second_hash = register_backtest_run(
        "etfs",
        prediction_hash,
        equivalent,
        stage="signal",
        returns=returns,
        metrics={"sharpe": 1.0},
        case_dir=study.root,
    )

    assert first_hash == second_hash
    assert Result.open(study, second_hash).complete
    with sqlite3.connect(study.root / "run_log" / "registry.db") as db:
        assert (
            db.execute(
                "SELECT spec_json FROM backtest_runs WHERE backtest_hash = ?",
                (second_hash,),
            ).fetchone()[0]
            == first_spec_json
        )


@pytest.mark.parametrize("identity_version", [3, None], ids=["versioned", "unversioned"])
def test_backtest_retry_rejects_changed_existing_execution_artifacts(
    tmp_path: Path, identity_version: int | None
) -> None:
    study = _study(tmp_path)
    prediction_hash = _publish_prediction(study, alpha=1.0, checkpoint=1)
    returns = pl.DataFrame({"timestamp": ["2024-01-05"], "return": [0.01]}).with_columns(
        pl.col("timestamp").str.to_date()
    )
    original_trades = pl.DataFrame({"symbol": ["SPY"], "pnl": [1.0]})
    changed_trades = pl.DataFrame({"symbol": ["SPY"], "pnl": [2.0]})
    strategy: dict = {
        "execution_tier": "canonical",
        "strategy": {"signal": {"method": "equal_weight_top_k", "top_k": 1}},
    }
    if identity_version is not None:
        strategy["identity_version"] = identity_version

    backtest_hash = register_backtest_run(
        "etfs",
        prediction_hash,
        strategy,
        stage="signal",
        returns=returns,
        trades=original_trades,
        metrics={"sharpe": 1.0},
        case_dir=study.root,
    )
    with sqlite3.connect(study.root / "run_log" / "registry.db") as db:
        db.execute("DELETE FROM backtest_metrics WHERE backtest_hash = ?", (backtest_hash,))
        db.commit()

    with pytest.raises(ValueError, match="immutable backtest artifact conflict"):
        register_backtest_run(
            "etfs",
            prediction_hash,
            strategy,
            stage="signal",
            returns=returns,
            trades=changed_trades,
            metrics={"sharpe": 1.0},
            case_dir=study.root,
        )

    stored_trades = pl.read_parquet(
        study.root / "run_log" / "backtest" / backtest_hash / "trades.parquet"
    )
    assert stored_trades.equals(original_trades)


@pytest.mark.parametrize("existing_sharpe", [1.0, None], ids=["stale", "partial"])
def test_unversioned_backtest_retry_updates_metrics_without_rewriting_artifacts(
    tmp_path: Path, existing_sharpe: float | None
) -> None:
    study = _study(tmp_path)
    prediction_hash = _publish_prediction(study, alpha=1.0, checkpoint=1)
    returns = pl.DataFrame({"timestamp": ["2024-01-05"], "return": [0.01]}).with_columns(
        pl.col("timestamp").str.to_date()
    )
    trades = pl.DataFrame({"symbol": ["SPY"], "pnl": [1.0]})
    strategy = {
        "execution_tier": "canonical",
        "strategy": {"signal": {"method": "equal_weight_top_k", "top_k": 1}},
    }
    backtest_hash = register_backtest_run(
        "etfs",
        prediction_hash,
        strategy,
        stage="signal",
        returns=returns,
        trades=trades,
        metrics={"sharpe": 1.0},
        case_dir=study.root,
    )
    if existing_sharpe is None:
        with sqlite3.connect(study.root / "run_log" / "registry.db") as db:
            db.execute(
                "UPDATE backtest_metrics SET sharpe = NULL WHERE backtest_hash = ?",
                (backtest_hash,),
            )
            db.commit()

    retried_hash = register_backtest_run(
        "etfs",
        prediction_hash,
        strategy,
        stage="signal",
        returns=returns,
        trades=trades,
        metrics={"sharpe": 2.0},
        case_dir=study.root,
    )

    with sqlite3.connect(study.root / "run_log" / "registry.db") as db:
        stored_sharpe = db.execute(
            "SELECT sharpe FROM backtest_metrics WHERE backtest_hash = ?",
            (backtest_hash,),
        ).fetchone()[0]
    assert retried_hash == backtest_hash
    assert stored_sharpe == 2.0
    assert pl.read_parquet(
        study.root / "run_log" / "backtest" / backtest_hash / "trades.parquet"
    ).equals(trades)


def test_unversioned_metric_retry_preserves_unsupplied_and_fold_metrics(tmp_path: Path) -> None:
    study = _study(tmp_path)
    prediction_hash = _publish_prediction(study, alpha=1.0, checkpoint=1)
    returns = pl.DataFrame({"timestamp": ["2024-01-05"], "return": [0.01]}).with_columns(
        pl.col("timestamp").str.to_date()
    )
    strategy = {
        "execution_tier": "canonical",
        "strategy": {"signal": {"method": "equal_weight_top_k", "top_k": 1}},
    }
    backtest_hash = register_backtest_run(
        "etfs",
        prediction_hash,
        strategy,
        stage="signal",
        returns=returns,
        metrics={"sharpe": 1.0, "max_drawdown": -0.1},
        case_dir=study.root,
    )
    register_backtest_fold_metrics(
        "etfs",
        backtest_hash,
        {0: {"sharpe": 0.5, "max_drawdown": -0.2}},
        case_dir=study.root,
    )

    register_backtest_run(
        "etfs",
        prediction_hash,
        strategy,
        stage="signal",
        returns=returns,
        metrics={"sharpe": 2.0},
        case_dir=study.root,
    )

    with sqlite3.connect(study.root / "run_log" / "registry.db") as db:
        headline = db.execute(
            "SELECT sharpe, max_drawdown FROM backtest_metrics WHERE backtest_hash = ?",
            (backtest_hash,),
        ).fetchone()
        fold = db.execute(
            "SELECT sharpe, max_drawdown FROM backtest_fold_metrics "
            "WHERE backtest_hash = ? AND fold_id = 0",
            (backtest_hash,),
        ).fetchone()
    assert headline == (2.0, -0.1)
    assert fold == (0.5, -0.2)


def test_released_catalog_prediction_backtests_into_workspace_only(tmp_path: Path) -> None:
    release = _seed_release(tmp_path)
    release_case = release / "case_studies" / "etfs"
    prediction_hash = _publish(release_case, spec=_resolved_spec())
    before = _tree_digest(release_case)
    study = Study.open("etfs", workspace=tmp_path / "workspace", release_root=release)
    selected = study.predictions.table().filter(pl.col("prediction_hash") == prediction_hash)

    execution = run_backtests(
        study,
        predictions=selected,
        signal={"method": "equal_weight_top_k", "top_k": 1},
        prices=_prices(),
    )
    reopened = Study.open("etfs", workspace=tmp_path / "workspace", release_root=release)

    assert len(execution.results) == 1
    assert execution.catalog_rows.item(0, "complete") is True
    assert execution.catalog_rows.item(0, "origin") == "workspace"
    assert _backtest_count(reopened) == 1
    assert reopened.backtests.table().item(0, "complete") is True
    assert reopened.predictions.table().item(0, "origin") == "released"
    assert _tree_digest(release_case) == before

    alternate_release = _seed_release(tmp_path / "alternate", marker="alternate")
    relocated = Study.open("etfs", workspace=tmp_path / "workspace", release_root=alternate_release)
    relocated_prediction = Result.open(relocated, prediction_hash)
    assert isinstance(relocated_prediction, PredictionResult)
    assert relocated_prediction.root == release_case
    assert relocated_prediction.load().height == _predictions().height


def test_workspace_can_freeze_and_rank_a_released_backtest(tmp_path: Path) -> None:
    release = _seed_release(tmp_path)
    release_case = release / "case_studies" / "etfs"
    prediction_hash = _publish(release_case, spec=_resolved_spec())
    returns = pl.DataFrame({"timestamp": ["2024-01-05"], "return": [0.01]}).with_columns(
        pl.col("timestamp").str.to_date()
    )
    backtest_hash = register_backtest_run(
        "etfs",
        prediction_hash,
        {
            "identity_version": 2,
            "execution_tier": "canonical",
            "strategy": {"signal": {"method": "equal_weight_top_k", "top_k": 1}},
        },
        stage="signal",
        returns=returns,
        metrics={"sharpe": 1.0},
        case_dir=release_case,
    )
    study = Study.open("etfs", workspace=tmp_path / "workspace", release_root=release)
    selected = study.backtests.table().filter(pl.col("backtest_hash") == backtest_hash)

    frozen = study.backtests.freeze(selected, name="released-backtest")
    ranked = frozen.ranked_validation_sharpe()

    assert selected.item(0, "origin") == "released"
    assert ranked[0].hash == backtest_hash
    assert ranked[0].origin == "released"


def test_quick_start_uses_human_fields_and_exposes_lineage_within_budget(tmp_path: Path) -> None:
    release = _seed_release(tmp_path)
    release_case = release / "case_studies" / "etfs"
    _publish(release_case, spec=_resolved_spec())
    started = time.perf_counter()

    study = Study.open("etfs", workspace=tmp_path / "reader-workspace", release_root=release)
    selected = study.predictions.table().filter(
        (pl.col("label") == "fwd_ret_21d")
        & (pl.col("family") == "linear")
        & (pl.col("config_name") == "ridge")
        & (pl.col("split") == "validation")
        & pl.col("complete")
    )
    backtest = run_backtests(
        study,
        predictions=selected,
        signal={"method": "equal_weight_top_k", "top_k": 1},
        prices=_prices(),
    ).results[0]
    lineage = backtest.lineage()

    assert selected.height == 1
    assert lineage["prediction_hash"] == selected.item(0, "prediction_hash")
    assert lineage["training_spec"]["config_name"] == "ridge"
    assert time.perf_counter() - started < 15 * 60


def test_unfinished_training_cannot_satisfy_an_official_population(tmp_path: Path) -> None:
    study = _study(tmp_path)
    training = study.results.register_training(_resolved_spec())
    population = OfficialPopulation.create(
        study,
        name="training-population",
        member_kind="training",
        members=[training.hash],
    )
    assert OfficialPopulation.one(study, name="training-population").hash == population.hash

    assert training.complete is False
    with pytest.raises(ValueError, match="partial"):
        population.require_complete()

    attempt = study.executions.start(training.hash)
    attempt.finish("completed", {"fitted_folds": [0]})
    assert Result.open(study, training.hash).complete is True
    assert population.require_complete() == (training.hash,)


def test_official_population_cannot_silently_omit_failed_member(tmp_path: Path) -> None:
    study = _study(tmp_path)
    complete = _publish_prediction(study, alpha=1.0, checkpoint=1)
    missing = "missing-prediction"
    snapshot = OfficialPopulation.create(
        study,
        name="linear-baseline",
        member_kind="prediction",
        members=[complete, missing],
    )

    with pytest.raises(ValueError, match="missing-prediction"):
        snapshot.require_complete()
    with pytest.raises(ValueError, match="supersedes"):
        OfficialPopulation.create(
            study,
            name="linear-baseline",
            member_kind="prediction",
            members=[complete],
        )

    replacement = OfficialPopulation.create(
        study,
        name="linear-baseline",
        member_kind="prediction",
        members=[complete],
        supersedes=snapshot.hash,
    )
    assert replacement.require_complete() == (complete,)
    assert OfficialPopulation.open(study, snapshot.hash).members == (complete, missing)


def test_refit_under_a_changed_parameter_needs_the_snapshot_it_replaces(tmp_path: Path) -> None:
    # 中文说明
    # 候选集合由预测标识组成，变更估计器参数后需替换原集合。
    #
    # 这模拟 `max_bin` 的重拟合：配置菜单与成员名不变，但各项预测的哈希均不同，所以同一个集合名称已代表另一批成员。第二份快照若不说明取代哪份旧快照，写入会被拒绝，否则无法建立哪项运行生成哪些预测的谱系。
    """A population is prediction identities, so a changed estimator parameter replaces it.

    This is the `max_bin` refit: the configuration menu is untouched and every member name is the
    same, but each prediction hashes differently, so the same population name now describes a
    different set. Without naming what it replaces the second snapshot is refused, and the lineage
    that says which run produced which predictions would not exist.
    """
    study = _study(tmp_path)

    def request(alpha: float) -> ResolvedModelRequest:
        spec = _resolved_spec(alpha=alpha)
        spec["computation"]["checkpoint_schedule"] = [{"kind": "epoch", "value": 1}]
        return ResolvedModelRequest(study=study, family="linear", spec=spec, _context=None)

    first = snapshot_official_models(study, [request(1.0)], population_name="gbm-validation-v1")
    (before,) = first.members

    second_members = snapshot_official_models(
        study, [request(2.0)], population_name="other-name"
    ).members
    assert second_members != first.members, "a changed parameter must move the prediction identity"

    with pytest.raises(ValueError, match="supersedes"):
        snapshot_official_models(study, [request(2.0)], population_name="gbm-validation-v1")

    replacement = snapshot_official_models(
        study,
        [request(2.0)],
        population_name="gbm-validation-v1",
        supersedes=first.hash,
    )
    assert replacement.members == second_members
    assert replacement.hash != first.hash
    assert OfficialPopulation.open(study, first.hash).members == (before,)


def test_resolving_a_population_by_name_returns_the_generation_in_force(tmp_path: Path) -> None:
    # 中文说明
    # 下游按名称查询，因此替换操作不能使名称含义不明。
    """Downstream notebooks ask by name, so superseding must not make the name ambiguous."""
    study = _study(tmp_path)

    def request(alpha: float) -> ResolvedModelRequest:
        spec = _resolved_spec(alpha=alpha)
        spec["computation"]["checkpoint_schedule"] = [{"kind": "epoch", "value": 1}]
        return ResolvedModelRequest(study=study, family="linear", spec=spec, _context=None)

    first = snapshot_official_models(study, [request(1.0)], population_name="gbm-v1")
    assert OfficialPopulation.one(study, name="gbm-v1").hash == first.hash

    second = snapshot_official_models(
        study, [request(2.0)], population_name="gbm-v1", supersedes=first.hash
    )
    assert OfficialPopulation.one(study, name="gbm-v1").hash == second.hash
    assert OfficialPopulation.open(study, first.hash).members == first.members

    third = snapshot_official_models(
        study, [request(3.0)], population_name="gbm-v1", supersedes=second.hash
    )
    assert OfficialPopulation.one(study, name="gbm-v1").hash == third.hash


def test_declared_supersedes_applies_only_to_the_generation_it_produces(tmp_path: Path) -> None:
    # 中文说明
    # 笔记本声明被取代的哈希时，重跑应复现链端，不能擅自再生成一代。
    #
    # fx_pairs/07_gbm 带有非空的 ``SUPERSEDES_POPULATION``，使重跑解析到已发布的一代。它只描述取代该哈希后所得的一代，只在这一代当前有效时适用。若只判断是否已有任意一代，新克隆仓库的第二次运行便会出错：运行 1 创建首代，其 supersedes 为 None，此时再次传入声明哈希将意外创建第二代。
    """A notebook declaring the hash it supersedes must reproduce a tip, never extend past one.

    fx_pairs/07_gbm carries a non-empty ``SUPERSEDES_POPULATION`` so that re-running it resolves
    to the published generation rather than writing a new one. That declaration describes exactly
    one generation - the one produced by superseding that hash - so it applies only while that
    generation is the one in force. Asking instead whether *any* generation exists gets the second
    run on a clean clone wrong: run 1 writes the first generation, whose own supersedes is None,
    and offering the hash again there writes a second generation nobody asked for.
    """
    study = _study(tmp_path)

    def request(alpha: float) -> ResolvedModelRequest:
        spec = _resolved_spec(alpha=alpha)
        spec["computation"]["checkpoint_schedule"] = [{"kind": "epoch", "value": 1}]
        return ResolvedModelRequest(study=study, family="linear", spec=spec, _context=None)

    def declared_for(name: str, declared: str | None) -> str | None:
        # 中文说明
        # 集中实现笔记本的规则，下方断言实际检验它。
        """The notebook's rule, in one place, so the assertions below exercise it rather than restate it."""
        try:
            current = OfficialPopulation.one(study, name=name)
        except (ValueError, sqlite3.OperationalError):
            return None
        return declared if declared in (current.supersedes, current.hash) else None

    # 在空登记库中执行第 1 次运行：无旧代可取代，故不传入该声明。
    assert declared_for("gbm-declared-v1", "deadbeefcafe") is None
    first = snapshot_official_models(
        study,
        [request(1.0)],
        population_name="gbm-declared-v1",
        supersedes=declared_for("gbm-declared-v1", "deadbeefcafe"),
    )

    # 第 2 次在同一登记库运行时，错误规则会暴露问题。当前仍是首代，supersedes 为 None，因此仍不使用声明，重跑应返回相同哈希，不写入第二代。
    assert declared_for("gbm-declared-v1", "deadbeefcafe") is None
    rerun = snapshot_official_models(
        study,
        [request(1.0)],
        population_name="gbm-declared-v1",
        supersedes=declared_for("gbm-declared-v1", "deadbeefcafe"),
    )
    assert rerun.hash == first.hash
    assert OfficialPopulation.one(study, name="gbm-declared-v1").hash == first.hash

    # 现在实际取代上一代。此时指定被退役哈希的声明可复现链端，这也是维护者登记库中的状态。
    second = snapshot_official_models(
        study, [request(2.0)], population_name="gbm-declared-v1", supersedes=first.hash
    )
    assert declared_for("gbm-declared-v1", first.hash) == first.hash
    again = snapshot_official_models(
        study,
        [request(2.0)],
        population_name="gbm-declared-v1",
        supersedes=declared_for("gbm-declared-v1", first.hash),
    )
    assert again.hash == second.hash

    # 声明若指向另一代则不适用，不能借此分叉。
    assert declared_for("gbm-declared-v1", "deadbeefcafe") is None

    # 只测试 `current.supersedes == declared` 会挡住作者发布新版本。作者持有链端并声明该链端的哈希时，意图发布下一代；若也不传入哈希，虽解决了读者重跑的问题，却使正式发布不再可能。
    tip = OfficialPopulation.one(study, name="gbm-declared-v1")
    assert declared_for("gbm-declared-v1", tip.hash) == tip.hash
    third = snapshot_official_models(
        study,
        [request(3.0)],
        population_name="gbm-declared-v1",
        supersedes=declared_for("gbm-declared-v1", tip.hash),
    )
    assert third.hash != tip.hash
    assert OfficialPopulation.one(study, name="gbm-declared-v1").hash == third.hash


def test_interrupted_linear_run_reuses_completed_fold_on_retry(tmp_path: Path, monkeypatch) -> None:
    study = _linear_study(tmp_path, monkeypatch)
    request = study.model(family="linear", label="fwd_ret_1d", config_name="ridge")
    original_fit = linear.Ridge.fit
    calls = 0

    def interrupt_second_fit(self, x, y, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("interrupted second fold")
        return original_fit(self, x, y, **kwargs)

    monkeypatch.setattr(linear.Ridge, "fit", interrupt_second_fit)
    with pytest.raises(RuntimeError, match="interrupted second fold"):
        run_models(study, requests=[request])

    with sqlite3.connect(study.root / "run_log" / "registry.db") as db:
        assert db.execute("SELECT COUNT(*) FROM candidate_fold_completions").fetchone() == (1,)
        assert db.execute(
            "SELECT status FROM execution_attempts ORDER BY started_at"
        ).fetchall() == [("failed",)]

    execution = run_models(study, requests=[request])

    assert calls == 3
    assert execution.diagnostics[0]["reused_folds"] == [0]
    assert execution.diagnostics[0]["fitted_folds"] == [1]
    with sqlite3.connect(study.root / "run_log" / "registry.db") as db:
        assert db.execute("SELECT COUNT(*) FROM candidate_fold_completions").fetchone() == (2,)
        assert db.execute(
            "SELECT status FROM execution_attempts ORDER BY started_at"
        ).fetchall() == [("failed",), ("completed",)]


def test_prediction_retry_finishes_metrics_without_new_identity(
    tmp_path: Path, monkeypatch
) -> None:
    study = _study(tmp_path)
    training = study.results.register_training(_training_spec())
    frame = _predictions()
    expected = frame.select("symbol", "timestamp", "fold_id")
    original_compute = registry_metrics.compute_prediction_fold_metrics

    def interrupt_metrics(*args, **kwargs):
        raise RuntimeError("interrupted metric finalization")

    monkeypatch.setattr(registry_metrics, "compute_prediction_fold_metrics", interrupt_metrics)
    with pytest.raises(RuntimeError, match="interrupted metric finalization"):
        study.results.publish_predictions(
            training,
            checkpoint_kind="final",
            checkpoint_value=None,
            split="validation",
            predictions=frame,
            expected_keys=expected,
        )
    prediction_hash = prediction_hash_from_parts(
        training.hash,
        None,
        "validation",
        checkpoint_kind="final",
        identity_version=2,
    )
    interrupted = Result.open(study, prediction_hash)
    assert not interrupted.complete

    monkeypatch.setattr(registry_metrics, "compute_prediction_fold_metrics", original_compute)
    finalized = study.results.publish_predictions(
        training,
        checkpoint_kind="final",
        checkpoint_value=None,
        split="validation",
        predictions=frame,
        expected_keys=expected,
    )

    assert finalized.hash == prediction_hash
    assert finalized.complete


def test_backtest_catalog_carries_the_registered_sharpe_interval(tmp_path: Path) -> None:
    # 中文说明
    # 目录读取方无需手写 SQL，也能判断夏普比率区间是否显著高于零。
    #
    # 不确定性层为每次回测登记 ``sharpe_ci95_lo``/``_hi``；目录过去只投影点估计，因此笔记本只能报告夏普比率网格，无法用区间与零比较。
    """A catalog reader can say whether a Sharpe clears zero without raw SQL.

    The uncertainty layer registers ``sharpe_ci95_lo``/``_hi`` on every backtest, but the
    catalog used to project only point estimates, so a notebook reading it could report a
    Sharpe surface and had no interval to compare against zero.
    """
    study = _study(tmp_path)
    prediction_hash = _publish_prediction(study, alpha=1.0, checkpoint=1)
    returns = pl.DataFrame({"timestamp": ["2024-01-05"], "return": [0.01]}).with_columns(
        pl.col("timestamp").str.to_date()
    )
    backtest_hash = register_backtest_run(
        "etfs",
        prediction_hash,
        {
            "execution_tier": "canonical",
            "strategy": {"signal": {"method": "equal_weight_top_k", "top_k": 1}},
        },
        stage="signal",
        returns=returns,
        trades=pl.DataFrame({"symbol": ["SPY"], "pnl": [1.0]}),
        metrics={"sharpe": 1.25, "sharpe_ci95_lo": 0.4, "sharpe_ci95_hi": 2.1},
        case_dir=study.root,
    )

    row = study.backtests.one(backtest_hash=backtest_hash)

    assert row["sharpe"] == pytest.approx(1.25)
    assert row["sharpe_ci95_lo"] == pytest.approx(0.4)
    assert row["sharpe_ci95_hi"] == pytest.approx(2.1)


def test_a_workspace_resolves_the_released_canonical_causal_result(tmp_path: Path) -> None:
    # 中文说明
    # 在发布版基础上打开工作区时，run_log 起初为空，但查询仍须考虑底层发布版。
    #
    # `11_model_analysis` 在每一层都读取正式预测集合，因此也在每一层查找正式因果产物。预测目录和回测目录都将工作区记录叠加在发布版之上。因果查询过去只读取 `study.root`，因此在这样的工作区中查不到结果。
    """A workspace opened over a release starts with an empty run_log; the release still counts.

    `11_model_analysis` reads canonical prediction populations at every tier, so it asks for the
    canonical causal artifact at every tier too. The prediction and backtest catalogs overlay the
    release; the causal lookup read only `study.root`, so in a workspace it found nothing.
    """
    import json

    from case_studies.research import CausalResult
    from case_studies.utils.registry.registration import register_causal_run
    from case_studies.utils.registry.specs import IDENTITY_VERSION

    release = _seed_release(tmp_path)
    register_causal_run(
        "etfs",
        "causalreleased01",
        label="fwd_ret_21d",
        treatment="ivrv_spread",
        confounders_json='["rv_20"]',
        embargo=10,
        n_folds=5,
        n_obs=100,
        dml_effect=-0.03,
        dml_se_hac=0.02,
        p_value_hac=0.25,
        naive_effect=-0.02,
        confounding_bias_pct=-0.5,
        refutation_p=0.01,
        spec_json=json.dumps(
            {
                "family": "causal_dml",
                "identity_version": IDENTITY_VERSION,
                "execution_tier": "canonical",
            }
        ),
        notebook="10_causal_dml",
        started_at="2024-01-05T00:00:00Z",
        elapsed_s=1.0,
        case_dir=release / "case_studies" / "etfs",
    )
    study = Study.open("etfs", workspace=tmp_path / "workspace", release_root=release)

    result = CausalResult.one(study, label="fwd_ret_21d", execution_tier="canonical")

    assert result.hash == "causalreleased01"
    assert result.metrics["dml_effect"] == pytest.approx(-0.03)


def test_a_workspace_causal_result_wins_over_the_release_it_supersedes(tmp_path: Path) -> None:
    # 中文说明
    # 优先采用较近的登记库，仅在需要时回退到发布版。
    #
    # 若将两者合并，工作区因纠正输入而重新推导的当前标识，会与发布版的旧标识并列为两个“当前”结果，导致查询拒绝返回刚写入的结果。
    """The nearer registry answers; the release is a fallback, not a second opinion.

    Merging the two makes a workspace that re-derived the result under a corrected input read
    as two current identities against the release's prior one, and refuse rather than return
    the result the workspace just wrote.
    """
    import json

    from case_studies.research import CausalResult
    from case_studies.utils.registry.registration import register_causal_run
    from case_studies.utils.registry.specs import IDENTITY_VERSION

    def _spec() -> str:
        return json.dumps(
            {
                "family": "causal_dml",
                "identity_version": IDENTITY_VERSION,
                "execution_tier": "canonical",
            }
        )

    release = _seed_release(tmp_path)
    common = dict(
        label="fwd_ret_21d",
        treatment="ivrv_spread",
        confounders_json='["rv_20"]',
        embargo=10,
        n_folds=5,
        n_obs=100,
        dml_se_hac=0.02,
        p_value_hac=0.25,
        naive_effect=-0.02,
        confounding_bias_pct=-0.5,
        refutation_p=0.01,
        spec_json=_spec(),
        notebook="10_causal_dml",
        started_at="2024-01-05T00:00:00Z",
        elapsed_s=1.0,
    )
    register_causal_run(
        "etfs",
        "causalreleasedaa",
        dml_effect=-0.03,
        case_dir=release / "case_studies" / "etfs",
        **common,
    )
    study = Study.open("etfs", workspace=tmp_path / "workspace", release_root=release)
    register_causal_run("etfs", "causalworkspace1", dml_effect=-0.07, case_dir=study.root, **common)

    result = CausalResult.one(study, label="fwd_ret_21d", execution_tier="canonical")

    assert result.hash == "causalworkspace1"
    assert result.metrics["dml_effect"] == pytest.approx(-0.07)

    # 工作区的旧标识不构成当前标识的结果，应转从发布版查询。
    with sqlite3.connect(study.root / "run_log" / "registry.db") as db:
        db.execute(
            "UPDATE causal_runs SET spec_json = ? WHERE causal_hash = ?",
            (json.dumps({"family": "causal_dml", "identity_version": 1}), "causalworkspace1"),
        )
        db.commit()

    fallback = CausalResult.one(study, label="fwd_ret_21d", execution_tier="canonical")

    assert fallback.hash == "causalreleasedaa"


def test_a_release_registry_without_causal_runs_reports_nothing_rather_than_erroring(
    tmp_path: Path,
) -> None:
    # 中文说明
    # 在任何因果运行之前预置的发布登记库没有 `causal_runs` 表。
    #
    # SELECT 引用不存在的表会报错。若回退查询不先检查表是否存在，就会在各处均无因果产物时抛出 SQLite OperationalError，而非返回空结果。
    """A release seeded before any causal run holds a registry with no `causal_runs` table.

    Naming an absent table in a SELECT is an error rather than an empty result, so the fallback
    that exists to reach the release turns "no causal artifact anywhere" into an OperationalError
    from sqlite unless the lookup checks the table is there.
    """
    from case_studies.research import CausalResult

    release = _seed_release(tmp_path)
    study = Study.open("etfs", workspace=tmp_path / "workspace", release_root=release)

    with pytest.raises(ValueError, match="resolved to 0 identities"):
        CausalResult.one(study, label="fwd_ret_21d", execution_tier="canonical")

    with pytest.raises(KeyError, match="unknown causal result"):
        CausalResult.open(study, "causalmissing001")


def test_reproducing_a_published_population_is_a_no_op_whatever_it_says_it_supersedes(
    tmp_path: Path,
) -> None:
    # 中文说明
    # 笔记本必须能够重跑。`supersedes` 既存放在独立列中，也包含在参与哈希计算的快照里，因此第二代的哈希取决于它替换了哪一代。发布第二代的笔记本没有记录它替换了哪一代。全部六个有多个代次的 ETF 集合都由声明 `SUPERSEDES_POPULATION = ""` 的笔记本生成，因此重跑其中任何一本，都会重新得到相同的成员，却算出不同的哈希，名称检查随即会以集合已变更为由拒绝该结果。复现已发布的名单不构成变更，此时必须返回已发布的快照。
    """A notebook must be able to re-run itself. `supersedes` sits inside the hashed
    snapshot as well as in its own column, so a second generation's hash depends on which
    generation it replaced. The notebook that published it holds no record of that - all six
    multi-generation ETF populations are produced by notebooks declaring
    `SUPERSEDES_POPULATION = ""` - so re-running one recomputes the same members and a
    different hash, and the name check rejects it as changed. Reproducing the published list
    is not a change and must return the published snapshot."""
    study = _study(tmp_path)

    def request(alpha: float) -> ResolvedModelRequest:
        spec = _resolved_spec(alpha=alpha)
        spec["computation"]["checkpoint_schedule"] = [{"kind": "epoch", "value": 1}]
        return ResolvedModelRequest(study=study, family="linear", spec=spec, _context=None)

    first = snapshot_official_models(study, [request(1.0)], population_name="pca-v1")
    second = snapshot_official_models(
        study, [request(2.0)], population_name="pca-v1", supersedes=first.hash
    )
    assert second.hash != first.hash

    # 模拟笔记本重跑：与发布版本成员相同；由于原笔记本未记录前序版本，无法指名它。
    again = snapshot_official_models(study, [request(2.0)], population_name="pca-v1")

    assert again.hash == second.hash
    assert again.members == second.members
    assert OfficialPopulation.one(study, name="pca-v1").hash == second.hash


def test_a_member_list_that_actually_differs_still_needs_its_predecessor(tmp_path: Path) -> None:
    # 中文说明
    # 上述放宽只适用于未改变的名单。若用已生效的名称发布不同成员却不指明取代对象，读者便无从知道下游结果基于哪个快照。
    """The relaxation above must not reach a list that changed. Publishing different members
    under a live name without naming what they replace is what leaves a reader unable to tell
    which snapshot a downstream result was computed over."""
    study = _study(tmp_path)

    def request(alpha: float) -> ResolvedModelRequest:
        spec = _resolved_spec(alpha=alpha)
        spec["computation"]["checkpoint_schedule"] = [{"kind": "epoch", "value": 1}]
        return ResolvedModelRequest(study=study, family="linear", spec=spec, _context=None)

    snapshot_official_models(study, [request(1.0)], population_name="ipca-v1")

    with pytest.raises(ValueError, match="supersedes"):
        snapshot_official_models(study, [request(2.0)], population_name="ipca-v1")


def test_a_sweep_that_computes_nothing_reports_that_it_computed_nothing(tmp_path: Path) -> None:
    # 中文说明
    # 完全从登记库读取的重跑，不能将结果总数报告成本次工作量。
    #
    # `len(execution.results)` 统计扫描解析到了多少结果。重复完全相同的扫描时，各成员都来自缓存。仅报告该长度，与冷启动看起来完全一样，读者和维护者都无法区分实际重新计算与无须计算。
    #
    # `run_backtests` 一直逐成员记录计算或复用状态，只是此前没有对外报告。
    #
    # 也不能只用本次实际计算数替代集合大小。发布页面若只说“计算 0 项”，虽如实反映本次执行，却会误导想了解阶段结果的读者。因此笔记本分两行报告。这里同时固定两者：暖缓存重跑后，阶段结果数应不变，实际计算和复用计数则应更新。
    """A re-run served entirely from the registry must not report the full count as work.

    `len(execution.results)` counts what the sweep resolved, not what it did. Every member of
    a second identical sweep is served from cache, so a summary built on that length reports
    the same number as the cold run and reads exactly like it - a wrong number indistinguishable
    from a right one. A reader cannot tell a real sweep from a no-op, and neither can anyone
    checking whether a re-run did anything.

    `run_backtests` has always recorded per member whether it was computed or reused; nothing
    surfaced it.

    The fix is not to replace the length with the computed count, which would answer the
    maintainer's question in the reader's slot: a published page saying "0 computed" is a true
    record of that execution and a misleading record of what the stage contains. The notebooks
    print both facts on separate lines, so this pins both - the length stays the stage-facing
    number across a warm re-run, and the two counts move.
    """
    study = _study(tmp_path)
    first = _publish_prediction(study, alpha=1.0, checkpoint=1)
    second = _publish_prediction(study, alpha=2.0, checkpoint=2)
    selected = study.predictions.table().filter(pl.col("prediction_hash").is_in([first, second]))
    sweep = dict(
        predictions=selected,
        signal={"method": "equal_weight_top_k", "top_k": 1},
        prices=_prices(),
    )

    cold = run_backtests(study, **sweep)

    assert (cold.n_computed, cold.n_reused) == (2, 0)

    warm = run_backtests(study, **sweep)

    assert len(warm.results) == 2, "the re-run still resolves both members"
    assert (warm.n_computed, warm.n_reused) == (0, 2)
    assert {r.hash for r in warm.results} == {r.hash for r in cold.results}


def test_reuse_disclosure_never_opens_on_a_zero_count() -> None:
    # 中文说明
    # 缓存重跑应体现复用了成果，避免让人误以为整个章节没有产出。
    #
    # 原表述在全部复用时会显示 ``0 computed, 262 served from the registry``。读章节的人可能因开头的零误以为没有回测，实际是以前已计算全部 262 项，此次全部复用。这里直接断言面向读者的性质：该函数生成的任何文字均不以零开头。
    """A warm re-run reads as reuse, not as a section that computed nothing.

    The phrasing this replaced was a count pair, so the all-reused case rendered as
    ``0 computed, 262 served from the registry``. Read by someone reading the chapter
    rather than the run, the leading zero says the backtest section did nothing, when
    what happened is that an earlier execution computed all 262 and this one reused
    them. This asserts the reader-facing property directly: no wording this function
    produces begins with a zero.
    """
    from case_studies.research import reuse_disclosure

    assert reuse_disclosure(0, 262) == (
        "reused all 262 from the registry, computed by an earlier run"
    )
    assert reuse_disclosure(262, 0) == "computed all 262"
    assert reuse_disclosure(40, 222) == "computed 40, reused 222 from the registry"
    assert reuse_disclosure(0, 0) == "nothing to compute"

    for computed, reused, failed in [
        (0, 262, 0),
        (262, 0, 0),
        (40, 222, 0),
        (0, 0, 0),
        (0, 5, 2),
        (5, 0, 1),
        (3, 4, 1),
    ]:
        text = reuse_disclosure(computed, reused, failed)
        assert not text.lstrip().startswith("0 "), text
        if failed:
            assert text.endswith(f", {failed} failed"), text
        else:
            assert "failed" not in text, text


def test_backtest_execution_discloses_its_own_counts(tmp_path: Path, monkeypatch) -> None:
    # 中文说明
    # 执行对象的属性与独立函数报告相同结果。
    #
    # 四本笔记本通过 ``execution.disclosure()`` 报告，十本通过独立函数报告自计数。两者若不一致，九个案例将对同一事实给出两种说法，因此统一措辞。
    """The property on the execution and the free function agree.

    Four notebooks report through ``execution.disclosure()`` and ten through the free
    function over counts they track themselves. If the two could disagree the sweep would
    word the same fact two ways across the nine case studies, which is the reason the
    wording lives in one place at all.
    """
    from case_studies.research import reuse_disclosure
    from case_studies.research.execution import BacktestExecution

    execution = BacktestExecution(
        results=(),
        catalog_rows=pl.DataFrame(),
        diagnostics=(
            {"status": "completed"},
            {"status": "completed"},
            {"status": "reused"},
        ),
        population=None,
    )
    assert execution.n_computed == 2
    assert execution.n_reused == 1
    assert execution.disclosure() == reuse_disclosure(2, 1)
    assert execution.disclosure(3) == reuse_disclosure(2, 1, 3)


def test_no_case_study_notebook_spells_its_own_reuse_disclosure() -> None:
    # 中文说明
    # 各次扫描的汇总都使用共享表述，避免各自重写。
    #
    # 十四本笔记本共用这句话，才值得统一修订；若只修其中一本，对读者反而更不一致。因此还要防止以后新扫描又单独拼接计数，因为 ``reuse_disclosure`` 的单元测试发现不了调用方未使用它。
    #
    # 禁止将计数直接插在 ``computed`` 或 ``served from the registry`` 前面，否则缓存已热时就会生成 ``0 computed, 262 served from the registry``。建模笔记本的 ``{n} configurations: {fitted} folds fitted, {reused} reused`` 则允许，因为开头是非零的配置总数，缓存已热时也能正确理解：
    # - 共有二十种配置，没有重新拟合，复用了五百个折。``Planned {n} backtests; {m} already complete`` 同样允许，它描述扫描开始前的计划。
    #
    # 扫描对象是笔记本的 ``.py`` 配对源文件，忽略注释行。解释复用概念的 Markdown 单元格不是运行汇总，若干笔记本都包含这类说明。
    """Every sweep summary routes through the shared wording, and none rebuilds it.

    The wording was worth fixing only because it is the same sentence in fourteen
    notebooks; fixing one and leaving the rest would make that one the odd case study out,
    which is worse for a reader than the phrasing it replaced. So the regression to guard
    is not the old text returning to a line already changed - it is the next sweep
    spelling its own count pair beside the shared one, which no unit test of
    ``reuse_disclosure`` can see.

    What is banned is a count interpolated directly before ``computed`` or ``served from
    the registry``, which is the shape that renders as ``0 computed, 262 served from the
    registry`` against a warm registry. The model notebooks' ``{n} configurations:
    {fitted} folds fitted, {reused} reused`` is deliberately not banned: its leading count
    is the configuration total, which is never zero, so the sentence reads correctly warm
    - twenty configurations, none refitted, five hundred folds reused. Same for the
    ``Planned {n} backtests; {m} already complete`` lines, which state a plan before the
    sweep rather than what the sweep did.

    The scan is over the ``.py`` halves, which is where a notebook is edited, and skips
    comment lines: a markdown cell explaining what reuse means is not a disclosure, and
    several of these notebooks carry one.
    """
    import re

    case_studies = Path(__file__).resolve().parents[1] / "case_studies"
    spellings = re.compile(r"\{[^{}]+\}\s*(?:computed|served from the registry)|computed\s*=\s*\{")
    offenders = []
    for path in sorted(case_studies.glob("*/[0-9]*.py")):
        for number, line in enumerate(path.read_text().splitlines(), start=1):
            stripped = line.lstrip()
            if stripped.startswith("#"):
                continue
            if "reuse_disclosure(" in line or ".disclosure(" in line:
                continue
            if spellings.search(line):
                offenders.append(f"{path.relative_to(case_studies.parent)}:{number}: {stripped}")
    assert not offenders, (
        "these lines build a reuse disclosure instead of calling reuse_disclosure():\n"
        + "\n".join(offenders)
    )


def test_the_reuse_disclosure_guard_catches_the_phrasing_it_replaced() -> None:
    # 中文说明
    # 上述保护检查应当通过，下面证明它也能在应当失败时失败。
    #
    # 一次扫描没有发现问题，也可能因为匹配模式失效。因此把工单 #1083 中的实际问题行交给相同表达式，验证它确实能被捕获。
    """The guard above passes; this is what shows it can fail.

    A scan that finds nothing is indistinguishable from a scan whose pattern is broken, so
    the exact line #1083 was filed against is run through the same expression here.
    """
    import re

    spellings = re.compile(r"\{[^{}]+\}\s*(?:computed|served from the registry)|computed\s*=\s*\{")
    assert spellings.search('f"  this execution: {execution.n_computed} computed, "')
    assert spellings.search('f"{execution.n_reused} served from the registry"')
    assert spellings.search('f"completed={completed}, skipped={skipped}"') is None
    assert (
        spellings.search('f"{len(execution.runs)} configurations: {fitted} folds fitted"') is None
    )
    assert spellings.search('f"  this execution: {execution.disclosure()}"') is None
