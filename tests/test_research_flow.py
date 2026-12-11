from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import date
from pathlib import Path

import polars as pl
import pytest

from case_studies.research import PredictionResult, Result, Strategy, Study, read_only_study
from case_studies.utils import conformal
from tests.test_research_registry import _predictions, _training_spec
from tests.test_research_workspace import _seed_release
from utils.paths import get_case_study_dir


def _prices() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "symbol": ["A", "B"],
            "timestamp": ["2024-01-05", "2024-01-05"],
            "open": [100.0, 100.0],
            "high": [101.0, 101.0],
            "low": [99.0, 99.0],
            "close": [100.5, 99.5],
            "volume": [1_000, 1_000],
        }
    ).with_columns(pl.col("timestamp").str.to_date())


def _patch_holdout_prices(monkeypatch: pytest.MonkeyPatch, prices: pl.DataFrame) -> list[int]:
    from case_studies.research import strategy

    warmups: list[int] = []

    def load_prices(
        case_study: str,
        label: str,
        *,
        split: str,
        warmup_periods: int = 0,
    ):
        assert (case_study, label, split) == ("etfs", "fwd_ret_21d", "holdout")
        warmups.append(warmup_periods)
        return prices

    monkeypatch.setattr(strategy, "load_backtest_prices_for", load_prices)
    return warmups


def _publish_validation_prediction(study: Study) -> PredictionResult:
    training = study.results.register_training(_training_spec())
    frame = _predictions()
    return study.results.publish_predictions(
        training,
        checkpoint_kind="final",
        checkpoint_value=None,
        split="validation",
        predictions=frame,
        expected_keys=frame.select("symbol", "timestamp", "fold_id"),
    )


def test_fake_prediction_to_backtest_flow_survives_restart(tmp_path: Path) -> None:
    release = _seed_release(tmp_path)
    study = Study.open("etfs", workspace=tmp_path / "workspace", release_root=release)
    training = study.results.register_training(_training_spec())
    predictions = _predictions()
    prediction = study.results.publish_predictions(
        training,
        checkpoint_kind="final",
        checkpoint_value=None,
        split="validation",
        predictions=predictions,
        expected_keys=predictions.select("symbol", "timestamp", "fold_id"),
    )
    direct = study.strategy(
        prediction=prediction,
        signal={"method": "equal_weight_top_k", "top_k": 1},
        execution_mode="vectorized",
    )
    first = direct.run(prices=_prices())

    reopened_study = Study.open("etfs", workspace=tmp_path / "workspace", release_root=release)
    reopened_prediction = Result.open(reopened_study, prediction.hash)
    notebook_request = {
        "prediction": reopened_prediction,
        "signal": {"method": "equal_weight_top_k", "top_k": 1},
        "execution_mode": "vectorized",
    }
    notebook_style = Strategy.from_request(reopened_study, notebook_request)
    second = notebook_style.run(prices=_prices())

    assert reopened_prediction.hash == prediction.hash
    assert direct.identity(prices=_prices()) == notebook_style.identity(prices=_prices())
    assert first.hash == second.hash


def test_strategy_identity_covers_prices_costs_and_rejects_unknown_fields(tmp_path: Path) -> None:
    study = Study.open(
        "etfs", workspace=tmp_path / "workspace", release_root=_seed_release(tmp_path)
    )
    training = study.results.register_training(_training_spec())
    frame = _predictions()
    prediction = study.results.publish_predictions(
        training,
        checkpoint_kind="final",
        checkpoint_value=None,
        split="validation",
        predictions=frame,
        expected_keys=frame.select("symbol", "timestamp", "fold_id"),
    )
    base = study.strategy(
        prediction=prediction,
        signal={"method": "equal_weight_top_k", "top_k": 1},
        execution_mode="vectorized",
    )
    changed_costs = study.strategy(
        prediction=prediction,
        signal={"method": "equal_weight_top_k", "top_k": 1},
        costs={"commission_bps": 5.0, "slippage_bps": 2.0},
        execution_mode="vectorized",
    )
    changed_prices = _prices().with_columns((pl.col("close") + 1).alias("close"))

    assert base.identity(prices=_prices()) != changed_costs.identity(prices=_prices())
    assert base.identity(prices=_prices()) != base.identity(prices=changed_prices)
    with pytest.raises(ValueError, match="unsupported"):
        study.strategy(
            prediction=prediction,
            signal={"method": "equal_weight_top_k", "top_k": 1},
            typo=True,
        )


def test_strategy_normalizes_conformal_identity_before_hashing(tmp_path: Path) -> None:
    study = Study.open(
        "etfs", workspace=tmp_path / "workspace", release_root=_seed_release(tmp_path)
    )
    training = study.results.register_training(_training_spec())
    frame = _predictions()
    prediction = study.results.publish_predictions(
        training,
        checkpoint_kind="final",
        checkpoint_value=None,
        split="validation",
        predictions=frame,
        expected_keys=frame.select("symbol", "timestamp", "fold_id"),
    )
    strategy = study.strategy(
        prediction=prediction,
        signal={"method": "equal_weight_top_k", "top_k": 1},
        allocation={"method": "conformal_weighted", "alpha": 0.2},
        execution_mode="vectorized",
    )

    spec = strategy.resolve(prices=_prices())
    allocation = spec["strategy"]["allocation"]

    assert allocation["calibration_version"] == conformal.CALIBRATION_VERSION
    assert allocation["min_calibration_n"] == 30
    assert allocation["sparse_fallback"] == "pooled_prior_oos"


def test_strategy_default_lookback_ignores_larger_unrelated_sweep_variant(
    tmp_path: Path,
) -> None:
    from case_studies.utils.backtest_loaders import warmup_periods_for

    release = _seed_release(tmp_path)
    setup_path = release / "case_studies" / "etfs" / "config" / "setup.yaml"
    setup_path.write_text(
        setup_path.read_text()
        + "execution:\n"
        + "  allocator_lookback: 3\n"
        + "backtest:\n"
        + "  sweep:\n"
        + "    allocators:\n"
        + "      - method: risk_parity\n"
        + "        vol_window: 99\n"
    )
    study = Study.open("etfs", workspace=tmp_path / "workspace", release_root=release)
    prediction = _publish_validation_prediction(study)
    strategy = study.strategy(
        prediction=prediction,
        signal={"method": "equal_weight_top_k", "top_k": 1},
        allocation={"method": "inverse_vol"},
        execution_mode="vectorized",
    )

    spec = strategy.resolve(prices=_prices())

    assert warmup_periods_for("etfs") == 99
    assert spec["strategy"]["allocation"]["vol_window"] == 3


def test_strategy_preserves_explicit_lookback_alias_without_injecting_vol_window(
    tmp_path: Path,
) -> None:
    from case_studies.research.strategy import strategy_warmup_periods

    study = Study.open(
        "etfs", workspace=tmp_path / "workspace", release_root=_seed_release(tmp_path)
    )
    prediction = _publish_validation_prediction(study)
    strategy = study.strategy(
        prediction=prediction,
        signal={"method": "equal_weight_top_k", "top_k": 1},
        allocation={"method": "inverse_vol", "lookback": 7},
        execution_mode="vectorized",
    )

    spec = strategy.resolve(prices=_prices())
    allocation = spec["strategy"]["allocation"]

    assert allocation["lookback"] == 7
    assert "vol_window" not in allocation
    assert strategy_warmup_periods(spec) == 7


def test_preview_prediction_to_backtest_flow_stays_isolated(tmp_path: Path) -> None:
    release = _seed_release(tmp_path)
    study = Study.open("etfs", workspace=tmp_path / "workspace", release_root=release)
    training = study.results.register_training(
        _training_spec(
            execution_tier="preview",
            preview_reductions={"folds": [0], "max_rows": 2},
        ),
        execution_tier="preview",
    )
    frame = _predictions()
    prediction = study.results.publish_predictions(
        training,
        checkpoint_kind="final",
        checkpoint_value=None,
        split="validation",
        predictions=frame,
        expected_keys=frame.select("symbol", "timestamp", "fold_id"),
    )
    preview_backtest = study.strategy(
        prediction=prediction,
        signal={"method": "equal_weight_top_k", "top_k": 1},
        execution_mode="vectorized",
    ).run(prices=_prices())

    canonical_db = study.root / "run_log" / "registry.db"
    with closing(sqlite3.connect(canonical_db)) as db:
        assert db.execute("SELECT COUNT(*) FROM backtest_runs").fetchone()[0] == 0
    assert preview_backtest.execution_tier == "preview"
    assert Result.open(study, preview_backtest.hash, include_preview=True).complete
    with pytest.raises(KeyError):
        Result.open(study, preview_backtest.hash)


def test_rolling_allocator_holdout_preserves_warmup_and_loads_canonical_prices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 中文说明
    # 留出期回测自行解析正式价格，并延续配置器所需的预热。
    #
    # 留出期是在较晚窗口执行相同策略。调用者很容易无意中破坏两个条件：价格应来自留出划分的正式加载器；滚动配置器应得到与验证期相同的预热。
    """A holdout backtest resolves its own canonical prices and keeps the allocator's warmup.

    The holdout is the same strategy on a later window, so the two properties that have to
    survive the move are the ones a caller could quietly break: the prices come from the
    canonical loader for the holdout split rather than from whatever the caller passes in, and
    the rolling allocator gets the same warmup it had on validation.
    """
    release = _seed_release(tmp_path)
    study = Study.open("etfs", workspace=tmp_path / "workspace", release_root=release)
    frame = _predictions()
    expected = frame.select("symbol", "timestamp", "fold_id")
    validation_training = study.results.register_training(_training_spec())
    validation_prediction = study.results.publish_predictions(
        validation_training,
        checkpoint_kind="epoch",
        checkpoint_value=3,
        split="validation",
        predictions=frame,
        expected_keys=expected,
    )
    request = {
        "signal": {"method": "equal_weight_top_k", "top_k": 1},
        "allocation": {"method": "inverse_vol", "vol_window": 2},
        "execution_mode": "vectorized",
    }
    study.strategy(prediction=validation_prediction, **request).run(prices=_prices())

    holdout_spec = _training_spec(cv={"phase": "holdout", "train_end": "2024-01-04"})
    holdout_prices = pl.concat(
        [
            _prices().with_columns(
                pl.lit(date(2024, 1, day)).alias("timestamp"),
                (pl.col("close") + day / 10).alias("close"),
            )
            for day in range(8, 12)
        ]
    )
    warmups = _patch_holdout_prices(monkeypatch, holdout_prices)
    holdout_training = study.results.register_training(holdout_spec)
    holdout_frame = frame.with_columns(pl.lit(date(2024, 1, 11)).alias("timestamp"))
    holdout_prediction = study.results.publish_predictions(
        holdout_training,
        checkpoint_kind="epoch",
        checkpoint_value=3,
        split="holdout",
        predictions=holdout_frame,
        expected_keys=holdout_frame.select("symbol", "timestamp", "fold_id"),
    )

    holdout_backtest = study.strategy(prediction=holdout_prediction, **request).run()
    assert holdout_backtest.complete

    # 价格必须取自留出期加载器。采用读者传入的数据框，会让留出评估在错误窗口内悄然进行。
    with pytest.raises(ValueError, match="canonical holdout prices"):
        study.strategy(prediction=holdout_prediction, **request).run(prices=holdout_prices)

    # 只有获准继续的那次运行加载一次；接受读者数据框的调用在到达加载器前已被拒绝。这里的值是原样延续的配置器 vol_window。
    assert warmups == [2]


def test_conformal_holdout_requires_widths_calibrated_on_validation_residuals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 中文说明
    # 保形留出期策略不得用自身残差校准头寸。
    #
    # 若产物不存在，``load_conformal_widths`` 会根据所查询的预测集自动生成。因此未写过的留出期产物可能悄悄自校准。运行必须拒绝继续，直至 ``compute_holdout_conformal_widths`` 写出依据验证残差取得的宽度，并标记为 ``fold_id = -1``。
    """A conformal holdout refuses to size itself on its own residuals.

    ``load_conformal_widths`` auto-generates from the prediction set it is asked about when the
    artifact is missing, so an unwritten holdout would self-calibrate silently rather than fail.
    The run must refuse until ``compute_holdout_conformal_widths`` has written widths taken from
    the validation residuals, which it marks with ``fold_id = -1``.
    """
    release = _seed_release(tmp_path)
    study = Study.open("etfs", workspace=tmp_path / "workspace", release_root=release)
    timestamps = pl.date_range(date(2023, 12, 18), date(2024, 1, 9), eager=True)
    validation = pl.DataFrame(
        {
            "timestamp": [value for value in timestamps for _ in range(2)],
            "symbol": [symbol for _ in timestamps for symbol in ("A", "B")],
            "fold_id": [
                fold for index in range(len(timestamps)) for fold in ([int(index >= 15)] * 2)
            ],
            "y_true": [0.01, -0.02] * len(timestamps),
            "y_score": [0.02, -0.01] * len(timestamps),
        }
    )
    prices = pl.DataFrame(
        {
            "timestamp": [value for value in timestamps for _ in range(2)],
            "symbol": [symbol for _ in timestamps for symbol in ("A", "B")],
            "close": [
                100.0 + index if symbol == "A" else 100.0 - 0.3 * index
                for index in range(len(timestamps))
                for symbol in ("A", "B")
            ],
            "volume": [1_000] * (2 * len(timestamps)),
        }
    ).with_columns(
        open=pl.col("close"),
        high=pl.col("close") + 1,
        low=pl.col("close") - 1,
    )
    training = study.results.register_training(_training_spec())
    validation_prediction = study.results.publish_predictions(
        training,
        checkpoint_kind="final",
        checkpoint_value=None,
        split="validation",
        predictions=validation,
        expected_keys=validation.select("symbol", "timestamp", "fold_id"),
    )
    request = {
        "signal": {"method": "equal_weight_top_k", "top_k": 1},
        "allocation": {
            "method": "conformal_weighted",
            "alpha": 0.2,
            "min_calibration_n": 1,
        },
        "execution_mode": "vectorized",
    }
    study.strategy(prediction=validation_prediction, **request).run(prices=prices)

    holdout_prices = _prices().with_columns(pl.lit(date(2024, 1, 11)).alias("timestamp"))
    _patch_holdout_prices(monkeypatch, holdout_prices)
    holdout_spec = _training_spec(cv={"phase": "holdout", "train_end": "2024-01-09"})
    holdout_training = study.results.register_training(holdout_spec)
    holdout_frame = _predictions().with_columns(pl.lit(date(2024, 1, 11)).alias("timestamp"))
    holdout_prediction = study.results.publish_predictions(
        holdout_training,
        checkpoint_kind="final",
        checkpoint_value=None,
        split="holdout",
        predictions=holdout_frame,
        expected_keys=holdout_frame.select("symbol", "timestamp", "fold_id"),
    )

    with pytest.raises(ValueError, match="no widths artifact"):
        study.strategy(prediction=holdout_prediction, **request).run()

    # 使用 etfs/fwd_ret_21d 声明的隔离期，而非写入器宽松的默认值。21 个交易日的标签需要 21 个交易日隔离，才能避免验证末段用于校准的残差与留出窗口重叠；写入器本身只接受传入的值。
    declared_embargo = conformal.HOLDOUT_CONFORMAL_EMBARGO_STEPS["etfs/fwd_ret_21d"]
    assert declared_embargo == 21
    conformal.compute_holdout_conformal_widths(
        "etfs",
        validation_prediction.hash,
        holdout_prediction.hash,
        alpha=0.2,
        min_calibration_n=1,
        embargo_steps=declared_embargo,
        write=True,
    )
    holdout_backtest = study.strategy(prediction=holdout_prediction, **request).run()

    widths = pl.read_parquet(
        study.root
        / "run_log"
        / "predictions"
        / holdout_prediction.hash
        / "conformal_widths.parquet"
    )
    assert widths.get_column("fold_id").unique().to_list() == [-1]
    # 每只证券都只用通过隔离期要求的自身验证观测：23 个日期扣去隔离的 21 个，剩下 2 个。按证券计算，若将两只证券混合则会得到 4。
    assert widths.get_column("calibration_n").unique().to_list() == [2]
    assert holdout_backtest.complete

    # 仅有 `fold_id = -1` 不够。如果产物没有当前校准版本的记录，`load_conformal_widths` 会通过 `compute_conformal_widths` 重新生成，并按传入的预测集自行校准。于是采用过时版本写入留出期的宽度能通过折标记检查，却在运行中悄悄换成用留出期自己校准的宽度。下面精确构造这种状态。
    widths_path = (
        study.root
        / "run_log"
        / "predictions"
        / holdout_prediction.hash
        / "conformal_widths.parquet"
    )
    widths.with_columns(calibration_version=pl.lit("walk_forward_v1")).write_parquet(widths_path)
    with pytest.raises(ValueError, match="calibration version"):
        study.strategy(prediction=holdout_prediction, **request).run()

    # 这两种标记都没有说明宽度由哪一组验证预测校准，而这决定留出期定仓区间是否属于正在评估的模型。写入器将其 `val_prediction_hash` 和 `embargo_steps` 参数写入标记，使产物能回答这个问题。
    assert widths.get_column("calibration_source").unique().to_list() == [
        validation_prediction.hash
    ]
    assert widths.get_column("calibration_embargo_steps").unique().to_list() == [declared_embargo]

    # 隔离期只有一个值，不代表这个值正确。写入器接受零，而零会保留末端那些 21 日收益区间已进入留出期的验证残差。这种泄漏能通过其余所有标记检查。
    widths.with_columns(calibration_embargo_steps=pl.lit(0, dtype=pl.Int64)).write_parquet(
        widths_path
    )
    with pytest.raises(ValueError, match="declares 21"):
        study.strategy(prediction=holdout_prediction, **request).run()

    # 实现自校准的最短路径，是把留出期自身哈希作为校准来源传给它。按构造两者配置相同，因此下面的配置检查无法区分，必须检查所属划分。
    widths.with_columns(calibration_source=pl.lit(holdout_prediction.hash)).write_parquet(
        widths_path
    )
    with pytest.raises(ValueError, match="not validation"):
        study.strategy(prediction=holdout_prediction, **request).run()

    # 在来源标记推出之前写入的产物无法核验；允许其通过，正会重新引入这里修复的问题。
    widths.drop("calibration_source").write_parquet(widths_path)
    with pytest.raises(ValueError, match="no 'calibration_source' column"):
        study.strategy(prediction=holdout_prediction, **request).run()

    # 登记库中找不到校准来源，并非无关紧要的资料缺口：这表示研究对象无法追溯用于生成宽度的预测集。
    widths.with_columns(calibration_source=pl.lit("f" * 12)).write_parquet(widths_path)
    with pytest.raises(ValueError, match="no such prediction"):
        study.strategy(prediction=holdout_prediction, **request).run()

    # 原问题：用另一个模型校准的宽度竟可通过此前能检查的所有标记，它同样满足 `fold_id = -1` 和当前校准版本。只有写入的来源才能区别。
    other_training = study.results.register_training(
        _training_spec(model={"class": "Lasso", "params": {"alpha": 0.5}})
    )
    other_validation = study.results.publish_predictions(
        other_training,
        checkpoint_kind="final",
        checkpoint_value=None,
        split="validation",
        predictions=validation,
        expected_keys=validation.select("symbol", "timestamp", "fold_id"),
    )
    widths.with_columns(calibration_source=pl.lit(other_validation.hash)).write_parquet(widths_path)
    with pytest.raises(ValueError, match="different configuration"):
        study.strategy(prediction=holdout_prediction, **request).run()

    # 写入器按约定产生的产物仍应正常运行，证明保护规则不会拒绝正确结果。
    widths.write_parquet(widths_path)
    assert study.strategy(prediction=holdout_prediction, **request).run().complete


def test_read_only_study_agrees_with_activation(tmp_path: Path) -> None:
    # 中文说明
    # 只读解析器应指出可写预览实际输出的目录。
    #
    # `read_only_study` 自行推导预览的存放位置，因为 `storage_root` 不允许只读研究对象请求预览路径，而 `Study.at` 从不激活。这样分析笔记本无需硬编码 `.preview`，就能指出缩减运行的登记库，但两套逻辑可能失去同步：若 `activate` 改变预览根目录，报告笔记本可能读正式登记库却声称是冒烟测试。此错误不会导致运行失败，因此在这里断言。
    """The read-only resolver names the directory a writing preview actually writes to.

    `read_only_study` recomputes the preview placement rather than asking a Study object,
    because `storage_root` refuses a preview path on a read-only study and `Study.at` never
    activates. Recomputing is what lets an analysis notebook name a reduced run's registry
    without spelling `.preview` into the notebook, and it is also how the two can drift: if
    `activate` ever moves the preview root, a reporting notebook would silently read the
    canonical registry and report on it while claiming to be a smoke run. That failure is
    invisible - the notebook succeeds - so it is asserted here rather than left to a reviewer.
    """
    release = _seed_release(tmp_path)
    workspace = tmp_path / "workspace"
    writing = Study.open("etfs", workspace=workspace, release_root=release)
    written = writing.storage_root("preview")

    reading = read_only_study(
        "etfs", workspace=workspace, execution_tier="preview", release_root=release
    )
    assert reading.root == written
    assert reading.read_only

    # 这里防止的是这样一种错误：`study` 本身读对根目录，但接收案例名称的辅助函数通过 ML4T_OUTPUT_DIR 解析到另一登记库。nasdaq100_microstructure 的 13_model_analysis 在 2026-09-09 就出现过这种情况：冒烟测试工作区有 126 组已评分预测，但 `load_all_metrics` 从正式登记库返回 0。
    assert get_case_study_dir("etfs") == written

    canonical = read_only_study("etfs", release_root=release)
    assert canonical.root == release / "case_studies" / "etfs"
    assert canonical.root != written
    assert get_case_study_dir("etfs") == canonical.root
