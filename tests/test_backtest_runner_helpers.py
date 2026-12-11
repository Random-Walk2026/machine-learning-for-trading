# 中文说明
# case_studies/utils/backtest_runner.py 中辅助函数的回归测试。
#
# 这些测试验证 roborev 任务 #2904、#2501、#2502、#2500 中的 P2.4 修复：
# - ``_align_symbol_dtype`` 在证券代码与标识符不匹配时报告相关案例信息。
# - ``substitute_continuous_return_for_classification`` 在连续收益率 Parquet 文件中出现重复的
#   (timestamp, symbol) 行时抛出异常，左连接导致行数变化时
#   也会抛出异常。
# - ``apply_universe_filter`` 先将日内时间戳归并到日期粒度，
#   再计算同一日期内的排名。
# - ``_MAX_NULL_RATE`` 常量通过 ``max_null_rate`` 参数生效。
"""Regression tests for case_studies/utils/backtest_runner.py helpers.

Pins the P2.4 fixes from roborev jobs #2904, #2501, #2502, #2500:
- ``_align_symbol_dtype`` surfaces case-study context on ticker-vs-id mismatches.
- ``substitute_continuous_return_for_classification`` raises on duplicate
  (timestamp, symbol) rows in the continuous-return parquet and on left-join
  height changes.
- ``apply_universe_filter`` collapses sub-daily timestamps to the date grain
  before computing the within-date rank.
- ``_MAX_NULL_RATE`` constant is wired through ``max_null_rate`` parameter.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from textwrap import dedent
from types import SimpleNamespace

import polars as pl
import pytest

from case_studies.utils.backtest_runner import (
    _MAX_NULL_RATE,
    _align_symbol_dtype,
    _target_weights_by_timestamp,
    apply_universe_filter,
    run_plumbing_test,
    substitute_continuous_return_for_classification,
)


def test_max_null_rate_constant_default() -> None:
    assert _MAX_NULL_RATE == 0.10


def test_vectorized_plumbing_test_runs_random_scores(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import case_studies.utils.backtest_runner as br

    spec = {
        "version": 2,
        "strategy": {"rebalance": {"mode": "vectorized"}},
        "backtest_config": {},
    }
    predictions = pl.DataFrame(
        {
            "timestamp": [datetime(2024, 1, 1), datetime(2024, 1, 1)],
            "symbol": ["A", "B"],
            "y_score": [0.8, 0.2],
            "y_true": [0.1, -0.1],
        }
    )
    captured: dict[str, object] = {}

    monkeypatch.setattr(br, "get_backtest_config", lambda _: object())
    monkeypatch.setattr(br, "ensure_backtest_spec", lambda *args, **kwargs: args[2])

    def fake_run_backtest(*args, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(metrics={"sharpe": 0.25})

    monkeypatch.setattr(br, "run_backtest", fake_run_backtest)

    observed = run_plumbing_test(
        "demo",
        pl.DataFrame(),
        spec,
        predictions=predictions,
        label="fwd_ret_1m",
        seed=7,
    )

    randomized = captured["predictions"]
    assert isinstance(randomized, pl.DataFrame)
    assert observed == 0.25
    assert captured["register"] is False
    assert randomized["y_true"].to_list() == predictions["y_true"].to_list()
    assert randomized["y_score"].to_list() != predictions["y_score"].to_list()


def test_vectorized_plumbing_test_resolves_primary_predictions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import case_studies.utils.backtest_runner as br
    import case_studies.utils.registry as registry

    spec = {
        "version": 2,
        "strategy": {"rebalance": {"mode": "vectorized"}},
        "backtest_config": {},
    }
    predictions = pl.DataFrame(
        {
            "timestamp": [datetime(2024, 1, 1), datetime(2024, 1, 1)],
            "symbol": ["A", "B"],
            "y_score": [0.8, 0.2],
            "y_true": [0.1, -0.1],
        }
    )
    requested: dict[str, object] = {}
    backtest_call: dict[str, object] = {}

    monkeypatch.setattr(
        br,
        "get_backtest_config",
        lambda _: SimpleNamespace(primary_label="fwd_ret_1d"),
    )
    monkeypatch.setattr(br, "ensure_backtest_spec", lambda *args, **kwargs: args[2])

    def fake_index(case_study, *, label, split):
        requested.update(case_study=case_study, label=label, split=split)
        return pl.DataFrame({"prediction_hash": ["abc123"]})

    monkeypatch.setattr(registry, "load_prediction_index", fake_index)
    monkeypatch.setattr(registry, "read_predictions", lambda *_args: predictions)

    def fake_backtest(*args, **kwargs):
        backtest_call["prediction_hash"] = args[1]
        backtest_call.update(kwargs)
        return SimpleNamespace(metrics={"sharpe": 0.0})

    monkeypatch.setattr(br, "run_backtest", fake_backtest)

    observed = run_plumbing_test("demo", pl.DataFrame(), spec)

    assert observed == 0.0
    assert requested == {
        "case_study": "demo",
        "label": "fwd_ret_1d",
        "split": "validation",
    }
    assert backtest_call["prediction_hash"] == "abc123"
    assert backtest_call["register"] is False


def test_align_symbol_dtype_same_dtype_passthrough() -> None:
    target = pl.DataFrame({"symbol": ["A", "B"]})
    other = pl.DataFrame({"symbol": ["C", "D"]})
    out = _align_symbol_dtype(target, other, case_study="x", target_side="t", other_side="o")
    assert out.schema["symbol"] == pl.Utf8
    # 数据类型一致时，返回原数据框。
    assert out.equals(other)


def test_align_symbol_dtype_int_target_numeric_string_source() -> None:
    target = pl.DataFrame({"symbol": [1, 2]}, schema={"symbol": pl.UInt32})
    other = pl.DataFrame({"symbol": ["10", "20"]})
    out = _align_symbol_dtype(
        target, other, case_study="us_firm", target_side="weights", other_side="prices"
    )
    assert out.schema["symbol"] == pl.UInt32
    assert out["symbol"].to_list() == [10, 20]


def test_align_symbol_dtype_int_target_ticker_source_raises_with_context() -> None:
    target = pl.DataFrame({"symbol": [1, 2]}, schema={"symbol": pl.UInt32})
    other = pl.DataFrame({"symbol": ["AAPL", "MSFT"]})
    with pytest.raises(TypeError, match=r"case_study='broken'"):
        _align_symbol_dtype(
            target,
            other,
            case_study="broken",
            target_side="weights",
            other_side="prices",
        )


def test_align_symbol_dtype_int_source_to_string_target() -> None:
    target = pl.DataFrame({"symbol": ["A"]})
    other = pl.DataFrame({"symbol": [1, 2]}, schema={"symbol": pl.UInt32})
    out = _align_symbol_dtype(target, other, case_study="x", target_side="t", other_side="o")
    assert out.schema["symbol"] == pl.Utf8


def test_target_weights_are_deterministic_across_input_order() -> None:
    timestamp = datetime(2024, 1, 2)
    weights = pl.DataFrame(
        {
            "timestamp": [timestamp, timestamp, timestamp],
            "symbol": ["C", "A", "B"],
            "weight": [0.2, 0.5, 0.3],
        }
    )

    expected = {timestamp: {"A": 0.5, "B": 0.3, "C": 0.2}}
    assert _target_weights_by_timestamp(weights) == expected
    assert _target_weights_by_timestamp(weights.reverse()) == expected


def test_target_weights_reject_duplicate_keys() -> None:
    timestamp = datetime(2024, 1, 2)
    weights = pl.DataFrame(
        {
            "timestamp": [timestamp, timestamp],
            "symbol": ["A", "A"],
            "weight": [0.5, -0.5],
        }
    )
    with pytest.raises(ValueError, match="duplicate timestamp-symbol"):
        _target_weights_by_timestamp(weights)


def test_precompute_weights_forwards_prediction_hash(monkeypatch: pytest.MonkeyPatch) -> None:
    import case_studies.utils.backtest_runner as br

    timestamp = datetime(2024, 1, 2)
    predictions = pl.DataFrame({"timestamp": [timestamp], "symbol": ["BTC"], "y_score": [0.1]})
    base_weights = pl.DataFrame({"timestamp": [timestamp], "symbol": ["BTC"], "weight": [1.0]})
    captured = {}

    monkeypatch.setattr(br, "build_target_weights_from_config", lambda *_args: base_weights)

    def fake_apply(*_args, **kwargs):
        captured.update(kwargs)
        return base_weights

    monkeypatch.setattr(br, "_apply_allocation", fake_apply)
    result = br.precompute_weights(
        predictions,
        {
            "signal": {"method": "equal_weight_top_k"},
            "allocation": {"method": "conformal_weighted"},
        },
        pl.DataFrame(),
        label="fwd_ret_24h",
        case_study="crypto_perps_funding",
        prediction_hash="current_mae_pit",
    )

    assert result.equals(base_weights)
    assert captured["prediction_hash"] == "current_mae_pit"


def test_apply_universe_filter_collapses_intraday_to_date_grain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 中文说明
    # 同一天有多根日内 K 线，排名应按日期计算，而不是按单根 K 线计算。
    #
    # 如果不修复按日期归并的问题，每个 (date, symbol) 组合的两根日内 K 线
    # 就会使每日排名的分母从 N 变为 2N，筛选时实际采用的是
    # 单根 K 线对应的标的池，却不会给出提示。
    """Sub-daily bars share a date but rank should be within-date, not within-bar.

    Without the date-collapse fix, two intraday bars per (date, symbol) would
    produce a denominator of 2N instead of N for the daily rank, silently
    filtering against a within-bar universe.
    """
    cs = "sp500_options_test"
    cs_dir = tmp_path / cs / "config"
    cs_dir.mkdir(parents=True)
    (cs_dir / "setup.yaml").write_text(
        dedent(
            """
            backtest:
              sweep:
                htm_cost_cascade:
                  liquid_quantile: 0.50
            """
        ).strip()
    )
    import case_studies.utils.backtest_runner as br

    monkeypatch.setattr(br, "CASE_STUDIES_DIR", str(tmp_path), raising=False)
    # 函数内部按需导入 ``CASE_STUDIES_DIR``，因此还要修改
    # 源模块 ``utils`` 中的绑定，使新绑定生效。
    import utils as _utils  # type: ignore

    monkeypatch.setattr(_utils, "CASE_STUDIES_DIR", str(tmp_path), raising=False)

    # 每个 (date, symbol) 组合有两根日内 K 线。如果不按日期归并，排名的
    # 分母会是 4（两根 K 线 × 两个标的），两个标的都会
    # 落在 0.50 分位点上。按日期归并后，分母为 2（两个标的），
    # 只有买卖价差较小的标的 (A) 会通过筛选。
    d1 = datetime(2024, 1, 2)
    bar_open = datetime(2024, 1, 2, 9, 30)
    bar_close = datetime(2024, 1, 2, 16, 0)
    prices = pl.DataFrame(
        {
            "timestamp": [bar_open, bar_close, bar_open, bar_close],
            "symbol": ["A", "A", "B", "B"],
            "instr_rel_spread": [0.01, 0.012, 0.05, 0.06],
        }
    )
    predictions = pl.DataFrame(
        {
            "timestamp": [d1, d1],
            "symbol": ["A", "B"],
        }
    )
    out = apply_universe_filter(
        predictions, prices, case_study=cs, signal_config={"universe_filter": "liquid"}
    )
    # 只有买卖价差较小的标的 (A) 能通过 0.50 分位数筛选。
    assert out["symbol"].to_list() == ["A"]


def test_substitute_continuous_return_dedupe_assertion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cs = "test_cs"
    cs_dir = tmp_path / cs
    (cs_dir / "config").mkdir(parents=True)
    (cs_dir / "labels").mkdir()
    (cs_dir / "config" / "setup.yaml").write_text(
        dedent(
            """
            labels:
              classification_eval_label:
                fwd_dir_1d: fwd_ret_1d
            """
        ).strip()
    )
    # 连续收益率 Parquet 文件中有一行的 (timestamp, symbol) 与另一行重复。
    d1 = datetime(2024, 1, 2)
    eval_df = pl.DataFrame(
        {
            "timestamp": [d1, d1, d1],  # 2× (d1, "A") —— 重复！
            "symbol": ["A", "A", "B"],
            "fwd_ret_1d": [0.01, 0.02, 0.03],
        }
    )
    eval_df.write_parquet(cs_dir / "labels" / "fwd_ret_1d.parquet")

    predictions = pl.DataFrame(
        {
            "timestamp": [d1, d1],
            "symbol": ["A", "B"],
            "y_score": [0.1, 0.2],
            "y_true": [1, 0],
        }
    )

    import case_studies.utils.backtest_runner as br
    import utils as _utils  # type: ignore

    # 这里使用 Path 而非 str，因为 `get_case_study_dir` 用 `/` 拼接路径。现在用这种方式定位标签
    # 文件，使输出隔离也对该文件生效。
    monkeypatch.setattr(_utils, "CASE_STUDIES_DIR", Path(tmp_path), raising=False)
    monkeypatch.setattr(br, "CASE_STUDIES_DIR", Path(tmp_path), raising=False)
    # `CASE_STUDIES_DIR` 只影响 `setup.yaml` 的读取。标签 Parquet 文件是
    # 生成的输出，因此函数通过 `get_case_study_dir` 定位它。该函数先读取
    # `ML4T_OUTPUT_DIR`，之后才会查看 `CASE_STUDIES_DIR`，详见
    # `backtest_runner.py` 导入 `_case_dir` 处的注释。因此，如果只修改模块常量，
    # 一旦有代码设置了该变量，两次读取就会指向不同目录。
    # 只要有一个测试请求 `tests/conftest.py` 中的会话级输出夹具，该夹具就会设置此变量，
    # 且该设置会一直有效到本次测试运行结束。因此，该测试单独运行时通过，在整个测试集中运行时却失败。
    monkeypatch.setenv("ML4T_OUTPUT_DIR", str(tmp_path))

    with pytest.raises(ValueError, match=r"duplicate \(timestamp, symbol\)"):
        substitute_continuous_return_for_classification(
            predictions, case_study=cs, label="fwd_dir_1d"
        )


def test_substitute_continuous_return_max_null_rate_param(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 中文说明
    # 如果空值率较高属于正常情况，调用方可以传入 ``max_null_rate=1.0`` 以允许这种情况。
    """Passing ``max_null_rate=1.0`` allows callers in a legitimately high-null regime."""
    cs = "test_cs_nulls"
    cs_dir = tmp_path / cs
    (cs_dir / "config").mkdir(parents=True)
    (cs_dir / "labels").mkdir()
    (cs_dir / "config" / "setup.yaml").write_text(
        dedent(
            """
            labels:
              classification_eval_label:
                fwd_dir_1d: fwd_ret_1d
            """
        ).strip()
    )
    d1 = datetime(2024, 1, 2)
    d2 = datetime(2024, 1, 3)
    # 评估用的 Parquet 文件只覆盖 d1，没有 d2，因此 d2 的预测匹配到的值为空。
    eval_df = pl.DataFrame({"timestamp": [d1], "symbol": ["A"], "fwd_ret_1d": [0.01]})
    eval_df.write_parquet(cs_dir / "labels" / "fwd_ret_1d.parquet")

    predictions = pl.DataFrame(
        {
            "timestamp": [d1, d2, d2, d2],
            "symbol": ["A", "A", "B", "C"],
            "y_score": [0.1, 0.2, 0.3, 0.4],
            "y_true": [1, 0, 1, 0],
        }
    )

    import case_studies.utils.backtest_runner as br
    import utils as _utils  # type: ignore

    # 这里使用 Path 而非 str，因为 `get_case_study_dir` 用 `/` 拼接路径。现在用这种方式定位标签
    # 文件，使输出隔离也对该文件生效。
    monkeypatch.setattr(_utils, "CASE_STUDIES_DIR", Path(tmp_path), raising=False)
    monkeypatch.setattr(br, "CASE_STUDIES_DIR", Path(tmp_path), raising=False)
    # `CASE_STUDIES_DIR` 只影响 `setup.yaml` 的读取。标签 Parquet 文件是
    # 生成的输出，因此函数通过 `get_case_study_dir` 定位它。该函数先读取
    # `ML4T_OUTPUT_DIR`，之后才会查看 `CASE_STUDIES_DIR`，详见
    # `backtest_runner.py` 导入 `_case_dir` 处的注释。因此，如果只修改模块常量，
    # 一旦有代码设置了该变量，两次读取就会指向不同目录。
    # 只要有一个测试请求 `tests/conftest.py` 中的会话级输出夹具，该夹具就会设置此变量，
    # 且该设置一直有效到本次测试运行结束。因此，该测试单独运行时通过，在整个测试集中运行时却失败。
    monkeypatch.setenv("ML4T_OUTPUT_DIR", str(tmp_path))

    # 空值率为 3/4 = 75%，超过默认上限 (10%)，会抛出异常。
    with pytest.raises(ValueError, match=r"exceeds max_null_rate"):
        substitute_continuous_return_for_classification(
            predictions, case_study=cs, label="fwd_dir_1d"
        )
    # 覆盖默认值会放宽上限，此时会丢弃缺少匹配值的行，不再抛出异常。
    out = substitute_continuous_return_for_classification(
        predictions, case_study=cs, label="fwd_dir_1d", max_null_rate=1.0
    )
    assert out.height == 1
    assert out["y_true"].to_list() == [0.01]


def test_the_continuous_return_label_is_read_from_the_isolated_output_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 中文说明
    # 标签 Parquet 文件是生成的输出，因此由 ML4T_OUTPUT_DIR 决定从何处读取。
    #
    # 配置属于源文件，保留在检出的工作目录中，只有生成的文件会移到别处。
    # 只要生成的文件与源文件放在一起，这两个目录就是同一目录。因此，从工作目录读取
    # 在生产环境中从未出错，在输出隔离时却总会出错。CI 中运行
    # `crypto_perps_funding` 的 13_backtest 时就观察到了这一点：读取同一次运行中
    # 刚刚写入的标签时，抛出了 FileNotFoundError。
    """A label parquet is generated output, so ML4T_OUTPUT_DIR decides where it is read from.

    The configuration stays in the checkout - it is source - and only the artifact moves. The
    two directories are the same whenever artifacts sit beside the source, which is why reading
    the checkout was never wrong in production and always wrong under isolation: measured in CI
    on `crypto_perps_funding` 13_backtest, which raised FileNotFoundError for a label the same
    run had just written.
    """
    cs = "isolated_cs"
    source = tmp_path / "checkout"
    (source / cs / "config").mkdir(parents=True)
    (source / cs / "config" / "setup.yaml").write_text(
        dedent(
            """
            labels:
              classification_eval_label:
                fwd_dir_1d: fwd_ret_1d
            """
        ).strip()
    )
    # 特意不在检出的工作目录中创建 labels/，唯一的副本位于输出根目录中。
    output = tmp_path / "output"
    (output / cs / "labels").mkdir(parents=True)
    d1 = datetime(2024, 1, 2)
    pl.DataFrame(
        {"timestamp": [d1, d1], "symbol": ["A", "B"], "fwd_ret_1d": [0.011, 0.031]}
    ).write_parquet(output / cs / "labels" / "fwd_ret_1d.parquet")

    predictions = pl.DataFrame(
        {
            "timestamp": [d1, d1],
            "symbol": ["A", "B"],
            "y_score": [0.1, 0.2],
            "y_true": [1, 0],
        }
    )

    import case_studies.utils.backtest_runner as br
    import utils as _utils  # type: ignore

    monkeypatch.setattr(_utils, "CASE_STUDIES_DIR", source, raising=False)
    monkeypatch.setattr(br, "CASE_STUDIES_DIR", source, raising=False)
    monkeypatch.setenv("ML4T_OUTPUT_DIR", str(output))

    out = substitute_continuous_return_for_classification(
        predictions, case_study=cs, label="fwd_dir_1d"
    )

    assert out["y_true"].to_list() == [0.011, 0.031]


class TestAnAllocationThatProducedNoTargetIsRefused:
    # 中文说明
    # 如果一次回测在所有调仓时点都没有目标权重，就表示没有回测结果，不能把夏普比率记为 0.0。
    #
    # `_refuse_an_allocation_that_produced_no_target` 紧接在
    # `register_backtest_run` 之前执行，因此这条记录不会写入注册表。这一点很重要，因为
    # 下游统计试验次数时不会将它剔除：`cohort_metrics` 直接从
    # `backtest_runs` 列出同组成员，没有排除零交易记录的条件。因此，在评估组内
    # 每个实际候选策略时，一次没有结果的运行也会被计为一次试验。
    """A run with no target weight at any rebalance is an absence, not a Sharpe of 0.0.

    `_refuse_an_allocation_that_produced_no_target` runs immediately before
    `register_backtest_run`, so the row never reaches the registry. It matters because nothing
    downstream filters it out of the trial count: `cohort_metrics` lists cohort members straight
    from `backtest_runs` with no zero-trade clause, so an absence is counted as a trial against
    every real candidate beside it.
    """

    @staticmethod
    def _returns(n: int) -> pl.DataFrame:
        return pl.DataFrame(
            {
                "timestamp": [datetime(2023, 1, 1) + timedelta(days=i) for i in range(n)],
                "daily_return": [0.0] * n,
            }
        )

    @staticmethod
    def _weights(n: int) -> pl.DataFrame:
        return pl.DataFrame(
            {
                "timestamp": [datetime(2023, 1, 1) + timedelta(days=i) for i in range(n)],
                "symbol": ["EUR_USD"] * n,
                "weight": [1.0] * n,
            },
            schema={"timestamp": pl.Datetime, "symbol": pl.String, "weight": pl.Float64},
        )

    SPEC = {
        "strategy": {
            "signal": {"method": "equal_weight_top_k", "top_k": 2},
            "allocation": {"method": "mvo_ledoit_wolf", "lookback": 63},
            "rebalance": {"cadence": "daily_ny_close", "min_weight_change": 0.005},
        }
    }

    def test_an_empty_weight_frame_over_a_real_window_raises(self) -> None:
        from case_studies.utils.backtest_runner import (
            _refuse_an_allocation_that_produced_no_target,
        )

        with pytest.raises(ValueError, match="no target weight at any rebalance"):
            _refuse_an_allocation_that_produced_no_target(
                self._weights(0), self._returns(2063), self.SPEC
            )

    def test_a_run_with_targets_passes(self) -> None:
        from case_studies.utils.backtest_runner import (
            _refuse_an_allocation_that_produced_no_target,
        )

        _refuse_an_allocation_that_produced_no_target(
            self._weights(2063), self._returns(2063), self.SPEC
        )

    def test_a_short_fixture_panel_that_books_no_order_passes(self) -> None:
        # 只有一根 K 线的 CI 测试夹具有目标权重，但在 `next_bar` 执行模式下，
        # 没有下一根 K 线可供成交，因此记录的订单数为零是合理的。这项保护检查早先判断
        # `num_trades == 0`，导致 `test_research_contract_execution` 和
        # `test_cme_futures_research` 中共十一次此类夹具回测被中止。
        from case_studies.utils.backtest_runner import (
            _refuse_an_allocation_that_produced_no_target,
        )

        _refuse_an_allocation_that_produced_no_target(self._weights(1), self._returns(1), self.SPEC)

    def test_an_empty_return_series_is_left_to_its_own_diagnosis(self) -> None:
        from case_studies.utils.backtest_runner import (
            _refuse_an_allocation_that_produced_no_target,
        )

        _refuse_an_allocation_that_produced_no_target(self._weights(0), self._returns(0), {})


def _vectorized_with_missing_outcome(missing_weight: float) -> dict:
    # 中文说明
    # 一个调仓日选中两个标的，其中一个缺少远期收益率。
    """One rebalance date, two selected names, one of which has no forward return."""
    from case_studies.utils.backtest_runner import _run_vectorized

    dates = [datetime(2024, 1, i) for i in (2, 3, 4)]
    weights = pl.DataFrame(
        {
            "timestamp": dates * 2,
            "symbol": ["AAA"] * 3 + ["BBB"] * 3,
            "weight": [0.5, 0.5, 0.5] + [missing_weight, 0.5, 0.5],
        }
    )
    # BBB 在第一个日期没有实际收益率记录，引擎无法为该头寸定价。
    outcomes = pl.DataFrame(
        {
            "timestamp": dates + dates[1:],
            "symbol": ["AAA"] * 3 + ["BBB"] * 2,
            "y_true": [0.01, 0.02, -0.01, 0.03, 0.0],
        }
    ).with_columns(y_pred=pl.col("y_true"))
    return _run_vectorized(
        weights=weights,
        predictions=outcomes,
        prices=pl.DataFrame(
            {"timestamp": dates * 2, "symbol": ["AAA"] * 3 + ["BBB"] * 3, "close": 100.0}
        ),
        cost_spec={"model": "percentage", "commission_bps": 0.0, "slippage_bps": 0.0},
        cadence="daily",
        label="fwd_ret_1d",
        case_study="us_firm_characteristics",
        initial_cash=1e6,
        prediction_hash=None,
        rebalance_step=1,
    )


def test_a_selected_position_with_no_outcome_row_stops_the_run() -> None:
    # 中文说明
    # 内连接将该头寸的收益率恰好记为零，却仍计入其换手成本。
    #
    # 这样做等于认定一个无人能够定价的头寸收益为零，并没有排除该头寸，
    # 而 `n_positions` 报告了减少后的头寸数，仿佛这就是预期的数量。
    """The inner join marked it at exactly zero return while it still paid turnover.

    That is an assertion about a position nobody could price, not an exclusion, and
    `n_positions` reported the reduced count as though it were intended.
    """
    with pytest.raises(ValueError, match="no usable outcome"):
        _vectorized_with_missing_outcome(0.5)


def test_a_zero_weight_needs_no_outcome() -> None:
    # 中文说明
    # 权重为零表示没有头寸，因此该标的的实际收益率不会影响这里的任何数值。
    """A zero weight is not a position: its outcome cannot move any number here."""
    out = _vectorized_with_missing_outcome(0.0)
    assert out["daily_returns"].height == 3


# 下面两个标签值取自
# ~/Dropbox/ml4t/case-studies/us_firm_characteristics/labels/fwd_ret_1m.parquet，每次
# us_firm_characteristics 回测都从这份面板数据中读取 `y_true`。其中，一个月远期收益率的最大值为
# +18.9975（stock_id 2001992，1993-08-31），最小值为 -0.960633。
# 面板中有 1,723 个收益率高于 +100%，有 20 个高于 +500%。因此，top-5 空头组合只要选中
# 这些标的中的一个，就会遇到第一类收益率，即高于 +100% 的收益率。
_PANEL_MAX_FWD_RET_1M = 18.9975
_PANEL_MIN_FWD_RET_1M = -0.960633


def _vectorized_long_short(short_weight: float, short_outcome: float) -> dict:
    # 中文说明
    # 在三个调仓日各持有一个多头头寸和一个空头头寸，使用面板中的实际收益率。
    """One long and one short over three rebalance dates, with real panel outcomes."""
    from case_studies.utils.backtest_runner import _run_vectorized

    dates = [datetime(2024, 1, i) for i in (2, 3, 4)]
    weights = pl.DataFrame(
        {
            "timestamp": dates * 2,
            "symbol": ["AAA"] * 3 + ["BBB"] * 3,
            "weight": [0.5, 0.5, 0.5] + [short_weight, short_weight, short_weight],
        }
    )
    outcomes = pl.DataFrame(
        {
            "timestamp": dates * 2,
            "symbol": ["AAA"] * 3 + ["BBB"] * 3,
            "y_true": [0.01, 0.02, -0.01] + [short_outcome, 0.0, 0.0],
        }
    ).with_columns(y_pred=pl.col("y_true"))
    return _run_vectorized(
        weights=weights,
        predictions=outcomes,
        prices=pl.DataFrame(
            {"timestamp": dates * 2, "symbol": ["AAA"] * 3 + ["BBB"] * 3, "close": 100.0}
        ),
        cost_spec={"model": "percentage", "commission_bps": 0.0, "slippage_bps": 0.0},
        cadence="daily",
        label="fwd_ret_1m",
        case_study="us_firm_characteristics",
        initial_cash=1e6,
        prediction_hash=None,
        rebalance_step=1,
    )


def test_a_short_whose_outcome_exceeds_its_own_notional_stops_the_run() -> None:
    # 中文说明
    # 低于 -100% 的单期收益率曾被登记为回测结果，而未被拒绝。
    #
    # ``gross_ret = sum(weight * y_true)`` 的计算没有经纪商机制介入，因此空头头寸
    # 在持有期内的亏损没有上限。在已登记的 2,620 次
    # us_firm_characteristics 回测中，有 46 次出现过单月收益率低于 -100% 的情况，最差为 -168.9%。
    # 然而，这些回测采用的账户规则禁止使用杠杆，并规定了空头维持保证金要求，
    # 一旦触及该门槛，头寸本应被平仓。
    """A period return below -100% was registered as a result rather than refused.

    ``gross_ret = sum(weight * y_true)`` has no broker behind it, so a short position's
    loss is unbounded over the holding period: 46 of the 2,620 registered
    us_firm_characteristics backtests carry a month worse than -100%, worst -168.9%,
    while the account spec they ran under forbids leverage and sets a short maintenance
    margin the position would have been closed against.
    """
    with pytest.raises(ValueError, match="lose more than the whole account"):
        _vectorized_long_short(short_weight=-0.5, short_outcome=_PANEL_MAX_FWD_RET_1M)


def test_a_long_book_at_the_panels_worst_outcome_is_bounded_and_runs() -> None:
    # 中文说明
    # 满仓多头组合的收益率不可能跌至 -100%，因此这项保护检查不应对它触发。
    #
    # 两个标的各以 0.5 的权重持有多头头寸，即使都取面板中的最低远期收益率，
    # 当期收益率的下限也是 -96.1%，这是头寸可能实际产生的亏损。
    """A fully invested long book cannot reach -100%, so the guard must not fire on one.

    Both names held long at 0.5 against the panel's smallest forward return bound the
    period at -96.1%, which is a loss a position can produce.
    """
    out = _vectorized_long_short(short_weight=0.5, short_outcome=_PANEL_MIN_FWD_RET_1M)
    assert out["daily_returns"].height == 3
    worst = out["daily_returns"]["daily_return"].min()
    assert -1.0 < worst < -0.4, worst
