# 中文说明
# 标普 500 期权因果 GJR-GARCH 滤波器的回归测试。
"""Regression tests for the S&P 500 options causal GJR-GARCH filter."""

from __future__ import annotations

import ast
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest
import yaml
from arch import arch_model
from ml4t.diagnostic.evaluation.stats import benjamini_hochberg_fdr

from case_studies.sp500_options._underlying_returns import reconcile_underlying_log_returns
from case_studies.utils.temporal import garch11_conditional_volatility, walk_forward_feature

NOTEBOOK_SOURCE = Path("case_studies/sp500_options/04_model_based_features.py")
SETUP_YAML = Path("case_studies/sp500_options/config/setup.yaml")
GARCH_FIT_FUNCTIONS = {
    "fit_garch_with_retry",
    "summarize_garch_fit",
    "training_garch_filter_state",
    "failed_garch_diagnostic",
    "garch_walk_segment",
}


def _notebook_garch_keys() -> tuple[str, ...]:
    # 中文说明
    # 从笔记本源码中读取笔记本为 `GARCH_KW` 选用的键。
    #
    # 直接解析源码，无须在此重写键列表。在本文件中另存一份键列表，会在上一层重现
    # 这个辅助函数要防止的缺陷。此前的故障正是这样发生的：模型设定
    # 迁入了 `config/setup.yaml::model_based`，而 exec 命名空间仍按自己的清单
    # 判断笔记本使用哪些键。
    """The keys the notebook itself selects for `GARCH_KW`, read out of its source.

    Parsed rather than restated. A second copy of the key list in this file is the defect
    that produced the failure this helper exists to prevent, one level up: the specification
    moved into `config/setup.yaml::model_based` and the exec namespace kept its own idea of
    what the notebook consumes.
    """
    tree = ast.parse(NOTEBOOK_SOURCE.read_text())
    assignment = next(
        node.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "GARCH_KW" for target in node.targets)
    )
    assert isinstance(assignment, ast.DictComp), (
        "GARCH_KW is no longer a comprehension over a literal key tuple, so this file can no "
        "longer read the keys the notebook consumes and would exec against a guess"
    )
    return tuple(element.value for element in assignment.generators[0].iter.elts)


def _declared_garch_kw() -> dict:
    # 中文说明
    # 从同样的两个文件中读取笔记本传给 `arch_model` 的 GARCH 模型设定。
    #
    # 模型设定从笔记本正文迁入 `config/setup.yaml::model_based`，
    # 以便从 `05_evaluation` 开始的各个笔记本都能说明自己收到的设定。`garch_walk_segment` 引用了
    # 笔记本在导入时构建的模块级变量 `GARCH_KW`。命名空间中缺少它时，拟合过程会抛出
    # `NameError`，但测试无法直接观察到这个异常：
    # `walk_forward_feature(on_fit_error="skip")` 会吞掉异常，前推过程没有任何输出，
    # 三个断言却在离故障源更远的下游失败。
    #
    # 键取自笔记本，值取自配置声明，因此只需维护一份键列表，
    # 这个测试桩也不会漏掉笔记本使用的任何键。
    #
    # 这里不对参数值作任何断言。在本文件中实测，即使把 `o: 1` 换成 `o: 0`，所有测试仍能通过，
    # 因为没有一个测试检查拟合时实际使用的模型设定。
    # 这一结果只说明这些测试的行为，不能据此推断机制本身。对 `us_equities_panel` 的对应测试作同样的改动，
    # 结果确实会变，变化体现在收敛次数上，与因果性无关。
    # 因此，不能据此认为“测试套件总是察觉不到更难拟合的模型设定”。
    """The GARCH specification the notebook passes to `arch_model`, from the same two files.

    The specification moved out of the notebook body into `config/setup.yaml::model_based` so
    that `05_evaluation` onwards can say what they were given. `garch_walk_segment` closes over
    a module-level `GARCH_KW` the notebook builds at import, and a namespace without it raises
    `NameError` inside the fit rather than doing anything a test can see:
    `walk_forward_feature(on_fit_error="skip")` swallows it, the walk emits nothing, and three
    assertions fail somewhere downstream of the cause.

    The keys come from the notebook and the values from the declaration, so there is one key
    list rather than two and a key the notebook consumes cannot be missing from this stub.

    It asserts nothing about the values. Measured in this file: every test here still passes
    with `o: 0` in place of `o: 1`, because none of them inspects the fitted specification.
    That is a fact about these tests and not about the mechanism - the `us_equities_panel`
    equivalent does move under the same flip, on a convergence count rather than on anything
    causal - so do not read it as "a harder specification is always invisible to a suite".
    """
    keys = _notebook_garch_keys()
    garch = yaml.safe_load(SETUP_YAML.read_text())["model_based"]["garch"]
    missing = [key for key in keys if key not in garch]
    assert not missing, (
        f"the notebook passes {missing} to arch_model and "
        "config/setup.yaml::model_based.garch declares no such key"
    )
    return {key: garch[key] for key in keys}


def _load_garch_walk(namespace_extra: dict):
    # 中文说明
    # 使用调用方提供的 `arch_model` 执行笔记本中的 GARCH 前推过程。
    #
    # 前推过程定义在笔记本中，而非独立模块中，因此其加载方式与本文件加载其他函数的方式相同：
    # 先解析源码，提取函数定义，再在测试控制的
    # 命名空间中执行。`GarchBlockRejected` 是类而非函数，
    # 因此单独提取。
    """Exec the notebook's GARCH walk with a caller-supplied `arch_model`.

    The walk is defined in the notebook rather than in a module, so it is loaded the way
    every other function in this file is: parsed out of the source and executed against a
    namespace the test controls. `GarchBlockRejected` is a class rather than a function, so
    it is pulled out separately.
    """
    tree = ast.parse(NOTEBOOK_SOURCE.read_text())
    body = [
        node
        for node in tree.body
        if (isinstance(node, ast.FunctionDef) and node.name in GARCH_FIT_FUNCTIONS)
        or (isinstance(node, ast.ClassDef) and node.name == "GarchBlockRejected")
    ]
    namespace = {
        "np": np,
        "pd": pd,
        "date": date,
        "walk_forward_feature": walk_forward_feature,
        "garch11_conditional_volatility": garch11_conditional_volatility,
        "PERIODS_PER_YEAR": 252,
        "GARCH_KW": _declared_garch_kw(),
        **namespace_extra,
    }
    exec(
        compile(ast.Module(body=body, type_ignores=[]), str(NOTEBOOK_SOURCE), "exec"),
        namespace,
    )
    return namespace


def _causal_filter(
    ret_series: pd.Series,
    params: pd.Series,
    scale: float,
    backcast: float,
    variance_bounds: tuple[float, float],
) -> pd.Series:
    # 中文说明
    # 按笔记本的方式传入数据，执行笔记本所用的递推计算。
    #
    # 递推本身已不再由这个笔记本单独实现。`garch11_conditional_volatility` 是唯一的实现，
    # 所有拟合波动率模型的案例研究都共用它，
    # 这里也直接调用它，无须复制。笔记本特有的是输入和输出的缩放方式：
    # `arch` 用缩放后的收益率进行估计，因此 mu、omega 和方差上下界都采用缩放后的
    # 单位，返回波动率时再除以同一缩放因子。下面的测试检查两部分组合后的输出，
    # 因此两部分都执行实际计算：递推使用生产代码中的函数，
    # 缩放则用三行代码复现笔记本中 `apply` 的做法。
    """The recursion the notebook runs, fed the way the notebook feeds it.

    The recursion itself is no longer this notebook's: `garch11_conditional_volatility` is
    the one implementation, shared with every case study that fits a volatility model, and
    it is called here rather than copied. What is still this notebook's own is the feeding -
    `arch` estimates on returns it has scaled, so mu, omega and the bounds are all in scaled
    units and the volatility comes back divided by the same factor. The tests below are about
    what the composition emits, so both halves are real: the recursion is the production
    function and the scaling is three lines that mirror the notebook's `apply`.
    """
    sigma = (
        garch11_conditional_volatility(
            ret_series.to_numpy(dtype=float) * scale,
            mu=float(params.get("mu", params.get("Const", 0.0))),
            omega=float(params["omega"]),
            alpha=float(params["alpha[1]"]),
            gamma=float(params["gamma[1]"]),
            beta=float(params["beta[1]"]),
            backcast=backcast,
            bounds=variance_bounds,
        )
        / scale
    )
    return pd.Series(sigma, index=ret_series.index)


def _load_sv_calibrator(fake_fit):
    tree = ast.parse(NOTEBOOK_SOURCE.read_text())
    function_names = {
        "stable_segment_seed",
        "sv_diagnostics_pass",
        "run_sv_calibration_attempt",
        "accepted_sv_calibration",
        "sv_training_window",
        "sv_calibration_diagnostic",
        "calibrate_sigma_eta",
    }
    functions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in function_names
    ]
    namespace = {
        "np": np,
        "pd": pd,
        "SEED": 42,
        "SV_RETRY_DRAWS": 4_000,
        "SV_RETRY_TUNE": 4_000,
        "fit_sv_calibration_symbol": fake_fit,
        "hashlib": __import__("hashlib"),
    }
    exec(
        compile(ast.Module(body=functions, type_ignores=[]), str(NOTEBOOK_SOURCE), "exec"),
        namespace,
    )
    return namespace["calibrate_sigma_eta"]


def _load_sv_pool_selector():
    tree = ast.parse(NOTEBOOK_SOURCE.read_text())
    functions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name
        in {"option_coverage_in_window", "return_coverage_in_window", "select_sv_pool"}
    ]
    namespace = {"pd": pd, "pl": pl, "date": date}
    exec(
        compile(ast.Module(body=functions, type_ignores=[]), str(NOTEBOOK_SOURCE), "exec"),
        namespace,
    )
    return namespace["select_sv_pool"]


def _load_temporal_ic_summarizer():
    tree = ast.parse(NOTEBOOK_SOURCE.read_text())
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "summarize_temporal_ic"
    )
    namespace = {"pl": pl, "benjamini_hochberg_fdr": benjamini_hochberg_fdr}
    exec(
        compile(ast.Module(body=[function], type_ignores=[]), str(NOTEBOOK_SOURCE), "exec"),
        namespace,
    )
    return namespace["summarize_temporal_ic"]


def _load_seed_and_particle_filter():
    tree = ast.parse(NOTEBOOK_SOURCE.read_text())
    functions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name in {"stable_segment_seed", "particle_filter_sv"}
    ]
    namespace = {
        "PERIODS_PER_YEAR": 252,
        "hashlib": __import__("hashlib"),
        "np": np,
    }
    exec(
        compile(ast.Module(body=functions, type_ignores=[]), str(NOTEBOOK_SOURCE), "exec"),
        namespace,
    )
    return namespace["stable_segment_seed"], namespace["particle_filter_sv"]


def _load_public_schema_validator():
    tree = ast.parse(NOTEBOOK_SOURCE.read_text())
    nodes = [
        node
        for node in tree.body
        if (
            isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == "MODEL_BASED_SCHEMA"
                for target in node.targets
            )
        )
        or (isinstance(node, ast.FunctionDef) and node.name == "validate_public_temporal_schema")
    ]
    namespace = {"pl": pl}
    exec(
        compile(ast.Module(body=nodes, type_ignores=[]), str(NOTEBOOK_SOURCE), "exec"),
        namespace,
    )
    return namespace["validate_public_temporal_schema"]


def _load_label_endpoint_sealer():
    tree = ast.parse(NOTEBOOK_SOURCE.read_text())
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "seal_incremental_label_endpoints"
    )
    namespace = {"pl": pl, "date": date}
    exec(
        compile(ast.Module(body=[function], type_ignores=[]), str(NOTEBOOK_SOURCE), "exec"),
        namespace,
    )
    return namespace["seal_incremental_label_endpoints"]


@pytest.mark.parametrize(
    ("symbol", "return_std", "fit_scale", "seed"),
    [
        ("LOW_VOL", 0.0001, 1000.0, 1),
        ("BA", 1.0, 1.0, 2),
        ("HIGH_VOL", 100.0, 0.1, 3),
    ],
)
def test_causal_garch_prefix_is_invariant_to_same_time_and_future_returns(
    symbol: str,
    return_std: float,
    fit_scale: float,
    seed: int,
) -> None:
    causal_filter = _causal_filter
    assert symbol
    rng = np.random.default_rng(seed)
    returns = pd.Series(rng.normal(0, return_std, 400))
    scaled_variance = float(np.var(returns.to_numpy() * fit_scale))
    params = pd.Series(
        {
            "mu": 0.0,
            "omega": max(scaled_variance * 0.05, 1e-8),
            "alpha[1]": 0.05,
            "gamma[1]": 0.05,
            "beta[1]": 0.85,
        }
    )
    bounds = (max(scaled_variance / 1e8, 1e-12), max(scaled_variance * 1e8, 1.0))
    event = 250
    future_event = 325

    base = causal_filter(returns, params, fit_scale, scaled_variance, bounds).to_numpy()
    expected_initial_variance = (
        params["omega"]
        + (params["alpha[1]"] + 0.5 * params["gamma[1]"] + params["beta[1]"]) * scaled_variance
    )
    assert base[0] == pytest.approx(np.sqrt(expected_initial_variance) / fit_scale)
    same_time = returns.copy()
    same_time.iloc[event] += 50 * return_std
    same_path = causal_filter(same_time, params, fit_scale, scaled_variance, bounds).to_numpy()
    future = returns.copy()
    future.iloc[future_event] -= 50 * return_std
    future_path = causal_filter(future, params, fit_scale, scaled_variance, bounds).to_numpy()

    np.testing.assert_array_equal(base[: event + 1], same_path[: event + 1])
    assert abs(base[event + 1] - same_path[event + 1]) > 0
    np.testing.assert_array_equal(base[: future_event + 1], future_path[: future_event + 1])


def test_notebook_does_not_use_arch_fixed_result_for_filtering() -> None:
    source = NOTEBOOK_SOURCE.read_text()
    assert ".fix(" not in source
    assert "garch11_conditional_volatility(" in source


def test_notebook_uses_identity_safe_segment_returns() -> None:
    source = NOTEBOOK_SOURCE.read_text()
    assert "reconcile_underlying_log_returns(underlying)" in source
    assert "segment_returns: dict[tuple[str, int], pd.Series]" in source
    assert "for (symbol, sec_id), ret_series in segment_returns.items()" in source
    assert "validate_segment_feature_panel(garch_df" in source
    assert "validate_segment_feature_panel(sv_df" in source


def test_segment_scale_and_prior_identity_do_not_change_filtered_state() -> None:
    causal_filter = _causal_filter
    start = date(2020, 1, 1)
    prices = pl.DataFrame(
        {
            "timestamp": [start + timedelta(days=i) for i in range(10)],
            "symbol": ["AAPL"] * 10,
            "sec_id": [1] * 5 + [2] * 5,
            "close": [100.0, 101.0, 102.0, 103.0, 104.0, 130.0, 131.0, 129.0, 132.0, 133.0],
            "adj_factor": [1.0] * 10,
        }
    )
    perturbed = prices.with_columns(
        pl.when(pl.col("sec_id") == 1)
        .then(pl.col("close") * 17)
        .when(pl.col("sec_id") == 2)
        .then(pl.col("close") * 11)
        .alias("close")
    )
    baseline = reconcile_underlying_log_returns(prices)
    changed = reconcile_underlying_log_returns(perturbed)
    segment = baseline.filter(pl.col("sec_id") == 2)["clean_log_return"].drop_nulls().to_numpy()
    changed_segment = (
        changed.filter(pl.col("sec_id") == 2)["clean_log_return"].drop_nulls().to_numpy()
    )
    np.testing.assert_array_equal(segment, changed_segment)

    segment_returns = pd.Series(segment * 100)
    changed_returns = pd.Series(changed_segment * 100)
    params = pd.Series(
        {
            "mu": 0.0,
            "omega": 0.05,
            "alpha[1]": 0.05,
            "gamma[1]": 0.05,
            "beta[1]": 0.85,
        }
    )
    baseline_state = causal_filter(segment_returns, params, 1.0, 1.0, (1e-12, 1e12))
    changed_state = causal_filter(changed_returns, params, 1.0, 1.0, (1e-12, 1e12))
    np.testing.assert_array_equal(baseline_state, changed_state)


def test_sv_pool_uses_training_option_coverage_not_generic_return_history() -> None:
    select_pool = _load_sv_pool_selector()
    training_dates = [timestamp.date() for timestamp in pd.date_range("2020-01-01", periods=300)]
    post_train_dates = [timestamp.date() for timestamp in pd.date_range("2020-10-27", periods=200)]
    security_ids = {"A": 1, "B": 2, "C": 3}

    identity_rows = []
    return_rows = []
    for symbol, sec_id in security_ids.items():
        for timestamp in training_dates + post_train_dates:
            identity_rows.append({"timestamp": timestamp, "symbol": symbol, "sec_id": sec_id})
            return_rows.append({"timestamp": timestamp, "symbol": symbol, "sec_id": sec_id})

    option_rows = []
    for symbol, coverage in {"A": 150, "B": 250, "C": 50}.items():
        option_rows.extend(
            {"timestamp": timestamp, "symbol": symbol} for timestamp in training_dates[:coverage]
        )
    option_rows.extend({"timestamp": timestamp, "symbol": "C"} for timestamp in post_train_dates)

    option_panel = pl.DataFrame(option_rows)
    identity_panel = pl.DataFrame(identity_rows)
    return_panel = pl.DataFrame(return_rows)
    train_start = training_dates[0]
    train_end = training_dates[-1]

    selected = select_pool(
        option_panel,
        identity_panel,
        return_panel,
        train_start,
        train_end,
        2,
    )
    selected_without_future = select_pool(
        option_panel.filter(pl.col("timestamp") <= train_end),
        identity_panel,
        return_panel,
        train_start,
        train_end,
        2,
    )

    assert selected == [("B", 2), ("A", 1)]
    assert selected == selected_without_future


def test_temporal_ic_screen_controls_false_discovery_rate() -> None:
    summarize = _load_temporal_ic_summarizer()
    temporal_ic = {
        "strong": {
            "mean_ic": 0.03,
            "naive_se": 0.008,
            "hac_se": 0.009,
            "t_stat": 3.2,
            "p_value": 0.001,
        },
        "nominal_only": {
            "mean_ic": 0.02,
            "naive_se": 0.008,
            "hac_se": 0.010,
            "t_stat": 2.1,
            "p_value": 0.04,
        },
        "null": {
            "mean_ic": -0.01,
            "naive_se": 0.009,
            "hac_se": 0.010,
            "t_stat": -1.0,
            "p_value": 0.20,
        },
    }

    summary, n_discoveries = summarize(temporal_ic)
    by_feature = {row["feature"]: row for row in summary.iter_rows(named=True)}

    assert n_discoveries == 1
    assert by_feature["strong"]["fdr_pval"] == pytest.approx(0.003)
    assert by_feature["strong"]["significant_fdr05"] is True
    assert by_feature["nominal_only"]["hac_pval"] < 0.05
    assert by_feature["nominal_only"]["fdr_pval"] == pytest.approx(0.06)
    assert by_feature["nominal_only"]["significant_fdr05"] is False


def test_temporal_hac_uses_hold_to_expiry_trading_horizon() -> None:
    tree = ast.parse(NOTEBOOK_SOURCE.read_text())
    source = NOTEBOOK_SOURCE.read_text()
    hac_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "compute_ic_hac_stats"
    ]

    assert 'LABEL_HORIZON_TRADING_DAYS = int(_setup["features"]["hold_sessions"])' in source
    setup = yaml.safe_load(Path("case_studies/sp500_options/config/setup.yaml").read_text())
    assert setup["features"]["hold_sessions"] == 21
    assert len(hac_calls) == 1
    horizon = next(
        keyword.value for keyword in hac_calls[0].keywords if keyword.arg == "label_horizon"
    )
    assert isinstance(horizon, ast.Name)
    assert horizon.id == "LABEL_HORIZON_TRADING_DAYS"


def test_future_only_segment_cannot_change_existing_particle_path() -> None:
    stable_seed, particle_filter = _load_seed_and_particle_filter()
    validation_end = pd.Timestamp("2020-12-31")
    existing_returns = pd.Series(
        np.linspace(-2.0, 2.0, 300),
        index=pd.date_range("2020-01-01", periods=300, freq="D"),
    )
    future_returns = pd.Series(
        np.linspace(-1.0, 1.0, 100),
        index=pd.date_range("2022-01-01", periods=100, freq="D"),
    )

    def filter_paths(segments):
        paths = {}
        for (symbol, sec_id), returns in segments.items():
            available = returns[returns.index <= validation_end]
            if available.empty:
                continue
            seed = stable_seed(42, "cv-fold:0", symbol, sec_id)
            paths[(symbol, sec_id)] = particle_filter(
                available.to_numpy(), 0.2, n_particles=200, seed=seed
            )
        return paths

    baseline = filter_paths({("ZZZ", 9): existing_returns})
    with_future_first = filter_paths(
        {("AAA_FUTURE", 1): future_returns, ("ZZZ", 9): existing_returns}
    )

    np.testing.assert_array_equal(baseline[("ZZZ", 9)], with_future_first[("ZZZ", 9)])


def test_public_temporal_schema_matches_frozen_contract() -> None:
    validate = _load_public_schema_validator()
    valid = pl.DataFrame(
        {
            "timestamp": [date(2020, 1, 2)],
            "symbol": ["AAPL"],
            "garch_cond_vol": [0.2],
            "sv_vol": [0.21],
            "garch_vrp": [0.05],
            "sv_vrp": [0.04],
        }
    )
    validate(valid)

    with pytest.raises(RuntimeError, match="schema"):
        validate(valid.with_columns(pl.col("garch_cond_vol").cast(pl.Float32)))

    # 这份输出数据与交叉验证折无关：无论哪一折读取，每个标的在每个交易日都只有一个值。
    # 如果 `fold` 列再次出现，就意味着又采用了逐折生成数据的设计，因此列检查会拒绝该列，
    # 不会将其作为附加列接受。
    with pytest.raises(RuntimeError, match="columns"):
        validate(valid.with_columns(pl.lit(0, dtype=pl.Int32).alias("fold")))


def test_incremental_screen_purges_labels_settling_in_holdout() -> None:
    seal = _load_label_endpoint_sealer()
    frame = pl.DataFrame(
        {
            "timestamp": [date(2020, 11, 30), date(2020, 12, 15), date(2020, 12, 31)],
            "symbol": ["A", "B", "C"],
            "dte_calendar": [31, 35, 1],
            "ret_to_expiry": [0.1, 0.2, 0.3],
        },
        schema_overrides={"dte_calendar": pl.Int32},
    )

    retained, purged_rows, max_endpoint = seal(frame, date(2021, 1, 1))

    assert retained["symbol"].to_list() == ["A"]
    assert purged_rows == 2
    assert max_endpoint == date(2020, 12, 31)


@pytest.mark.parametrize(
    ("symbol", "close_before", "factor_before", "close_after", "factor_after"),
    [
        ("AAPL", 499.23, 8.100549, 129.04, 32.402197),
        ("FAST", 64.28, 2.668525, 31.34, 5.337051),
        ("NVDA", 751.19, 1.632315, 186.12, 6.529261),
    ],
)
def test_known_split_jumps_disappear_from_adjusted_returns(
    symbol: str,
    close_before: float,
    factor_before: float,
    close_after: float,
    factor_after: float,
) -> None:
    assert symbol
    raw_return = np.log(close_after / close_before)
    adjusted_return = np.log((close_after * factor_after) / (close_before * factor_before))
    assert abs(raw_return) > 0.6
    assert abs(adjusted_return) < 0.1


def test_nonconverged_garch_block_emits_nothing_and_is_still_counted() -> None:
    # 中文说明
    # 若优化器在某个区块上始终未能收敛，该区块就保留为空值，既不填补，也不隐藏。
    #
    # 在逐折设计中，一次拟合未收敛就会丢弃整个数据段。在前推过程中，
    # 未收敛只会导致一个区块缺失，影响范围更小。但这有两个前提：该区块确实
    # 留空，没有沿用上个月的参数，而且这次拟合尝试仍记入
    # 诊断表，使分母计数正确。
    """A block the optimizer never converged on is left null, not filled and not hidden.

    Under the per-fold design a nonconverged fit dropped the whole segment. Under the walk
    it drops one block, which is the smaller failure - but only if the block is actually
    left empty rather than carrying the previous month's parameters, and only if the
    attempt still reaches the diagnostics frame so the denominator is right.
    """

    class FakeResult:
        convergence_flag = 1
        params = pd.Series(
            {
                "mu": 0.0,
                "omega": 0.05,
                "alpha[1]": 0.05,
                "gamma[1]": 0.05,
                "beta[1]": 0.85,
            }
        )
        loglikelihood = -100.0

    class FakeModel:
        def __init__(self) -> None:
            self.fit_calls: list[dict] = []

        def fit(self, **kwargs):
            self.fit_calls.append(kwargs)
            return FakeResult()

    fake_model = FakeModel()
    namespace = _load_garch_walk({"arch_model": lambda *args, **kwargs: fake_model})
    returns = pd.Series(
        np.linspace(-1, 1, 400),
        index=pd.date_range("2018-01-01", periods=400, freq="D"),
    )

    values, diagnostics = namespace["garch_walk_segment"](
        returns, burnin=252, refit_every=21, freeze_after=None
    )

    assert values.isna().all(), "a block whose fit never converged still emitted values"
    assert diagnostics, "a nonconverged block left no trace in the denominator"
    assert all(record["converged"] is False for record in diagnostics)
    assert all(record["retried"] is True for record in diagnostics)
    # 每个区块调用两次，分别是首次尝试和确定性重试。
    assert len(fake_model.fit_calls) == 2 * len(diagnostics)
    assert fake_model.fit_calls[1]["options"]["maxiter"] == 2_000


def test_errored_garch_attempt_returns_failed_diagnostic() -> None:
    # 中文说明
    # 优化器抛出的异常会先被记录，再被重新抛出。
    #
    # `walk_forward_feature(on_fit_error="skip")` 会吞掉异常。如果不事先记录，
    # 出错的拟合就不会留下任何记录，报告中的分母也只会计入
    # 运行到足以生成诊断记录的那些区块。
    """An exception out of the optimizer is recorded before it is re-raised.

    `walk_forward_feature(on_fit_error="skip")` swallows the exception, so a fit that
    errors would otherwise leave no record at all and the reported denominator would count
    only the blocks that got far enough to produce one.
    """

    def fail_model(*args, **kwargs):
        raise ValueError("synthetic fit failure")

    namespace = _load_garch_walk({"arch_model": fail_model})
    returns = pd.Series(
        np.linspace(-1, 1, 400),
        index=pd.date_range("2018-01-01", periods=400, freq="D"),
    )

    values, diagnostics = namespace["garch_walk_segment"](
        returns, burnin=252, refit_every=21, freeze_after=None
    )

    assert values.isna().all()
    assert diagnostics, "an errored fit left no trace in the denominator"
    first = diagnostics[0]
    assert first["converged"] is False
    assert first["n_fit"] == 252
    assert first["error_type"] == "ValueError"
    assert first["error_message"] == "synthetic fit failure"


def test_sv_retry_uses_only_passing_posterior() -> None:
    calls = []
    failed = {
        "rhat": 1.02,
        "ess_bulk": 800.0,
        "ess_tail": 1_000.0,
        "divergences": 0,
        "max_treedepth_hits": 0,
    }
    passed = failed | {"rhat": 1.001}

    def fake_fit(returns, draws, tune, chains, seed):
        calls.append((len(returns), draws, tune, chains, seed))
        if len(calls) == 1:
            return np.array([1.0, 1.0]), failed
        return np.array([2.0, 2.0]), passed

    calibrate = _load_sv_calibrator(fake_fit)
    series = pd.Series(
        np.linspace(-1, 1, 300),
        index=pd.date_range("2018-01-01", periods=300, freq="D"),
    )
    pooled, diagnostics = calibrate(
        [("BA", 1)],
        {("BA", 1): series},
        date(2018, 1, 1),
        date(2018, 10, 27),
        calibration_window=252,
        n_draws=2_000,
        n_tune=2_000,
        n_chains=4,
    )

    assert pooled == 2.0
    assert diagnostics[0]["retried"] is True
    assert diagnostics[0]["sigma_eta"] == 2.0
    assert len(diagnostics[0]["attempts"]) == 2
    assert [call[1:3] for call in calls] == [(2_000, 2_000), (4_000, 4_000)]


def test_sv_pool_weights_segments_equally_after_longer_retry() -> None:
    calls = []
    failed = {
        "rhat": 1.02,
        "ess_bulk": 800.0,
        "ess_tail": 1_000.0,
        "divergences": 0,
        "max_treedepth_hits": 0,
    }
    passed = failed | {"rhat": 1.001}

    def fake_fit(returns, draws, tune, chains, seed):
        calls.append((draws, tune, seed))
        if len(calls) == 1:
            return np.zeros(2_000), failed
        if len(calls) == 2:
            return np.ones(4_000), passed
        return np.full(2_000, 3.0), passed

    calibrate = _load_sv_calibrator(fake_fit)
    series = pd.Series(
        np.linspace(-1, 1, 300),
        index=pd.date_range("2018-01-01", periods=300, freq="D"),
    )
    pooled, diagnostics = calibrate(
        [("A", 1), ("B", 2)],
        {("A", 1): series, ("B", 2): series},
        date(2018, 1, 1),
        date(2018, 10, 27),
        calibration_window=252,
        n_draws=2_000,
        n_tune=2_000,
        n_chains=4,
    )

    assert pooled == pytest.approx(2.0)
    assert [diagnostic["sigma_eta"] for diagnostic in diagnostics] == [1.0, 3.0]
    assert diagnostics[0]["retried"] is True
    assert diagnostics[1]["retried"] is False


def test_sv_retry_fails_closed_when_second_attempt_misses_gate() -> None:
    failed = {
        "rhat": 1.02,
        "ess_bulk": 800.0,
        "ess_tail": 1_000.0,
        "divergences": 0,
        "max_treedepth_hits": 0,
    }

    def fake_fit(returns, draws, tune, chains, seed):
        return np.array([1.0, 1.0]), failed

    calibrate = _load_sv_calibrator(fake_fit)
    series = pd.Series(
        np.linspace(-1, 1, 300),
        index=pd.date_range("2018-01-01", periods=300, freq="D"),
    )

    with pytest.raises(RuntimeError, match="failed after retry"):
        calibrate(
            [("BA", 1)],
            {("BA", 1): series},
            date(2018, 1, 1),
            date(2018, 10, 27),
            calibration_window=252,
            n_draws=2_000,
            n_tune=2_000,
            n_chains=4,
        )


class _FakeVolatility:
    # 中文说明
    # `arch` 波动率过程的简化实现，仅保留笔记本实际调用的方法。
    """The `arch` volatility process, reduced to what the notebook actually calls on it."""

    @staticmethod
    def backcast(residuals):
        return 1.0

    @staticmethod
    def variance_bounds(residuals):
        return np.array([[1e-6, 1e6]] * len(residuals))


def test_the_last_pre_holdout_fit_sees_every_pre_holdout_session_and_no_other() -> None:
    # 中文说明
    # `freeze_after` 表示观测数量，而非最后一个观测的索引。
    #
    # `walk_forward_feature` 将其与拟合区间的右端点比较，该端点不包含在区间内。两种约定通常给出
    # 相同的结果，唯一的例外是重新拟合的边界恰好落在留出集起点。此时传入索引，
    # 会阻止唯一一次恰好用尽留出集之前所有交易日、又不使用此后数据的拟合，
    # 导致参数冻结在上一次重新拟合的结果上。这个问题不会报错：特征列仍然完整，也仍满足因果性，
    # 只是用于整个留出集的估计少用了一整个月的可用历史数据，质量因而下降。
    # 所以这里主动构造这种情形，无须等它偶然出现：将留出集起点设在预热期结束后
    # 再经过两个重新拟合周期的边界上。
    """`freeze_after` is a count of observations, not the index of the last one.

    `walk_forward_feature` compares it against an EXCLUSIVE fit end. The two conventions give
    the same answer except when a refit boundary falls exactly on the seal, and then passing
    the index forbids the one fit that reads every pre-holdout session and nothing after it,
    freezing on the refit before instead. That is silent - the column stays causal and
    complete and is simply worse, with a month of usable history dropped from the estimate
    that then speaks for the whole holdout - so the case is constructed here rather than
    waited for: the seal is placed on a boundary, at burn-in plus two refits.
    """
    fitted_through = []

    class FakeResult:
        convergence_flag = 0
        params = pd.Series(
            {"mu": 0.0, "omega": 0.05, "alpha[1]": 0.05, "gamma[1]": 0.05, "beta[1]": 0.85}
        )
        loglikelihood = -100.0
        scale = 1.0

        def __init__(self, n_train):
            fitted_through.append(n_train)
            self.model = self
            # `training_garch_filter_state` 通过 `result.model.volatility` 获取
            # 反向估计的初始方差和方差上下界，因此模拟对象必须具备该属性。否则，
            # 每次拟合都会抛出异常，前推过程会跳过所有区块，导致这个测试
            # 虽然通过第一条断言，却什么也没测到。
            self.volatility = _FakeVolatility()

    class FakeModel:
        def __init__(self, train, **kwargs):
            self.n_train = len(train)

        def fit(self, **kwargs):
            return FakeResult(self.n_train)

    namespace = _load_garch_walk({"arch_model": FakeModel})
    returns = pd.Series(
        np.linspace(-1, 1, 400),
        index=pd.date_range("2018-01-01", periods=400, freq="D"),
    )
    n_before_seal = 252 + 2 * 21  # 重新拟合的边界恰好落在这里

    values, _ = namespace["garch_walk_segment"](
        returns, burnin=252, refit_every=21, freeze_after=n_before_seal
    )

    assert max(fitted_through) == n_before_seal, (
        "the last fit before the seal did not read every session before it"
    )
    assert all(n <= n_before_seal for n in fitted_through), "a fit read a sealed session"
    # 封存的尾段仍有输出值，这些值由最后一次估计生成。
    assert values.iloc[n_before_seal:].notna().all()


def test_count_before_is_the_number_of_sessions_not_the_last_index() -> None:
    tree = ast.parse(NOTEBOOK_SOURCE.read_text())
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "count_before"
    )
    namespace = {"np": np, "pd": pd}
    exec(
        compile(ast.Module(body=[function], type_ignores=[]), str(NOTEBOOK_SOURCE), "exec"),
        namespace,
    )
    index = pd.date_range("2020-01-01", periods=10, freq="D")

    # 第六个交易日之前有五个交易日，因此计数为 5，边界是 index[5]。
    assert namespace["count_before"](index, pd.Timestamp("2020-01-06")) == 5
    # 边界若在所有观测之前，就没有数据可供拟合，前推过程将其解释为“始终不做估计”。
    # 边界若在所有观测之后，整个前推过程都不会冻结参数。
    assert namespace["count_before"](index, pd.Timestamp("2019-01-01")) == 0
    assert namespace["count_before"](index, pd.Timestamp("2021-01-01")) == 10


def test_a_later_starting_segment_refits_on_its_own_observations() -> None:
    # 中文说明
    # 前推过程按各数据段自身的收益率观测安排重新拟合，不按整个面板的日历安排。
    #
    # D 节将波动率变动分为重新拟合时的跳变和普通变动。只有把重新拟合标记落在正确的日期上，
    # 比较这两组变动才有意义。如果某个数据段对应的证券在面板起始日之后才上市，
    # 或缺少其他数据段具有的某些交易日观测，它首次重新拟合的日期
    # 就会与其他数据段不同。此时使用共用日历，会把普通变动标成重新拟合时的跳变，
    # 又漏掉真正的跳变，而子集检查仍然都能通过。
    """The walk schedules on the segment's returns, not on the panel's calendar.

    Section D classifies a move as a refit jump or an ordinary one, and the two populations
    it compares are only meaningful if the marks land on the right dates. A segment that
    lists after the panel starts, or that is missing sessions its neighbours have, reaches
    its first refit on a different date than they do - so a shared calendar would mark
    ordinary moves as refits and miss the real ones, while any subset check still passed.
    """
    marks = []

    class FakeResult:
        convergence_flag = 0
        params = pd.Series(
            {"mu": 0.0, "omega": 0.05, "alpha[1]": 0.05, "gamma[1]": 0.05, "beta[1]": 0.85}
        )
        loglikelihood = -100.0
        scale = 1.0

        def __init__(self):
            self.model = self
            self.volatility = _FakeVolatility()

    class FakeModel:
        def __init__(self, train, **kwargs):
            pass

        def fit(self, **kwargs):
            return FakeResult()

    namespace = _load_garch_walk({"arch_model": FakeModel})
    walk = namespace["garch_walk_segment"]

    early = pd.Series(
        np.linspace(-1, 1, 320), index=pd.date_range("2018-01-01", periods=320, freq="D")
    )
    # 序列长度相同，按观测数安排的重新拟合时点也相同，但起始日期晚了一百天。
    late = pd.Series(
        np.linspace(-1, 1, 320), index=pd.date_range("2018-04-11", periods=320, freq="D")
    )

    for series in (early, late):
        _, diagnostics = walk(series, burnin=252, refit_every=21, freeze_after=None)
        marks.append([record["emit_start"] for record in diagnostics])

    assert marks[0] and marks[1]
    assert marks[0][0] == early.index[252]
    assert marks[1][0] == late.index[252]
    assert marks[0][0] != marks[1][0], (
        "two segments refit on the same date despite different starts"
    )
    # 每个标记都落在该数据段实际有观测的交易日上。
    assert set(marks[0]).issubset(set(early.index))
    assert set(marks[1]).issubset(set(late.index))


def _garch_series(n: int = 1300, seed: int = 11) -> np.ndarray:
    # 中文说明
    # 生成一条 GARCH(1,1) 路径，使方差呈现上下界会随之变化的聚集特征。
    """A GARCH(1,1) path, so the variance clusters the way the bounds respond to."""
    rng = np.random.default_rng(seed)
    h = np.empty(n)
    e = np.zeros(n)
    h[0] = 1.0
    for t in range(1, n):
        h[t] = 0.05 + 0.10 * e[t - 1] ** 2 + 0.85 * h[t - 1]
        e[t] = rng.standard_normal() * np.sqrt(h[t])
    return e[1:]


def test_the_filter_is_prefix_stable_where_handing_the_fit_back_to_arch_is_not() -> None:
    # 中文说明
    # 无论序列前缀有多长，每个时点的输出值都只取决于该时点之前的数据。
    #
    # 显式递推正是为了保证这一点。这里需要一个阴性对照，因为最容易想到的替代方法
    # 看似正确，实际却不满足这一性质。
    # `arch_model(prefix).fix(params)` 冻结了参数，却没有冻结初始化过程：残差尺度、
    # 用于初始化 sigma^2_0 的反向估计值以及方差上下界，都会根据传入的样本重新计算，
    # 因此一旦加入后续观测，先前的输出值就会改变。
    # `garch11_conditional_volatility` 接收的这三项输入都取自训练窗口，
    # 因此其输出保持稳定。
    #
    # **追加的观测必须足够多，因此这里不在整个前推过程的层面做测试。** 实测表明，
    # 追加 600 个观测时，`.fix()` 的输出相对变化为 9.0e-04，而追加 5 个观测时仅为 1.7e-16，
    # 属于浮点噪声。`walk_forward_feature` 对一个区块最多追加
    # `refit_every` 个交易日，此处为 21 个，因此无论用什么序列，在整个前推过程中做截断检查
    # 都看不出这一问题。在 UNH 的真实收益率上，追加 258 个观测时测得的相对变化为 1.9e-03，
    # 与 SPY 报告的 0.19% 一致。这是滤波器本身的性质，
    # 因此直接测试滤波器。
    """The emission is a function of the past alone, at any prefix length.

    This is what the explicit recursion exists for, and it needs a negative control because
    the obvious alternative looks correct and is not.
    `arch_model(prefix).fix(params)` freezes the parameters but NOT the initialization: the
    residual scale, the backcast seeding sigma^2_0 and the variance bounds are all re-derived
    from whatever sample it is handed, so an emitted value moves when later observations
    arrive. `garch11_conditional_volatility` takes all three from the training window and is
    handed them, which is what makes it stable.

    **The extension has to be large, which is why this is not a walk-level test.** Measured
    here: `.fix()` moves by 9.0e-04 relative over a 600-observation extension and by 1.7e-16 -
    floating-point noise - over a 5-observation one. `walk_forward_feature` extends a block by
    at most `refit_every`, 21 sessions here, so a truncation check run at the walk level
    cannot see this whatever series it uses. Measured on real UNH returns at 1.9e-03 over 258
    observations, which matches the 0.19% reported for SPY. The property belongs to the filter,
    so it is tested on the filter.
    """
    returns = _garch_series()
    short, full = 700, len(returns)
    fitted = arch_model(
        returns[:short],
        mean="Constant",
        vol="GARCH",
        p=1,
        o=1,
        q=1,
        dist="Normal",
        rescale=False,
    ).fit(disp="off", show_warning=False)

    def through_arch(k: int) -> np.ndarray:
        return np.asarray(
            arch_model(
                returns[:k],
                mean="Constant",
                vol="GARCH",
                p=1,
                o=1,
                q=1,
                dist="Normal",
                rescale=False,
            )
            .fix(fitted.params.to_numpy())
            .conditional_volatility,
            dtype=float,
        )

    # 先运行阴性对照。否则，如果所用序列或追加的观测原本就不可能引起任何变化，
    # 下面的断言也可能通过，
    # 这样一来，前缀稳定性检查就会流于形式。
    arch_short, arch_full = through_arch(short), through_arch(full)
    arch_drift = np.abs(arch_short - arch_full[:short]) / np.abs(arch_short)
    # 1e-5 是差异足以构成证据的下限，并非按实测结果拟合出来的阈值。此处实测差异为
    # 9.0e-04，约为下限的九十倍。如果断言失败，有两种可能，不应直接认定是第一种：
    # 可能是 `arch` 已具备前缀稳定性，使这个对照失去作用，
    # 也可能是对这段序列追加这些观测时，前缀依赖恰好没有产生明显影响。
    # 在后一种情况下，应报告下面算出的差异，而非行数。
    assert arch_drift.max() > 1e-5, (
        f"the prefix-dependent emission separated the two prefixes by only "
        f"{arch_drift.max():.2e}, under the 1e-5 floor. Either arch no longer re-derives its "
        "initialization from the sample it is handed, or this series stopped separating the "
        "two answers - the assertion below proves nothing until that is settled"
    )

    namespace = _load_garch_walk({"arch_model": arch_model})
    scale, backcast, bounds = namespace["training_garch_filter_state"](
        fitted, pd.Series(returns[:short])
    )

    def through_notebook(k: int) -> np.ndarray:
        return _causal_filter(
            pd.Series(returns[:k]), fitted.params, scale, backcast, bounds
        ).to_numpy()

    np.testing.assert_array_equal(
        through_notebook(short),
        through_notebook(full)[:short],
        err_msg="an emitted value moved when later returns arrived",
    )


def test_a_rejected_block_leaves_a_gap_rather_than_a_bridged_move() -> None:
    # 中文说明
    # 跨过被拒绝区块的变动不属于单个交易日的变动，不能按单日变动计入。
    #
    # 当优化器未能收敛时，`garch_walk_segment` 会将该区块留空，因此
    # 输出序列会出现最长达 `refit_every` 个交易日的缺口。D 节对连续输出的行
    # 求差，将变动分为重新拟合时的跳变和普通变动。直接求差会跨过
    # 缺口：缺口后的第一个值会与 22 个交易日之前的值相减，
    # 所得差值会被算作单日跳变，从而把一个月的累计变动计入
    # 该节所报告比率的分子。
    #
    # 这里检查的是该节所依赖的数据结构：被拒绝的区块确实会在输出索引中留出缺口，
    # 从而使按交易日序号进行的检查有缺口可检出。
    """A move across a rejected block is not a one-session move and must not count as one.

    `garch_walk_segment` leaves a block empty when its optimizer does not converge, so the
    emitted series has a hole of up to `refit_every` sessions. Section D classifies a move as
    a refit jump or an ordinary one by differencing consecutive EMITTED rows, which bridges
    that hole: the first value after it would be differenced against one 22 sessions earlier
    and counted as a single-session jump, folding a month of accumulated movement into the
    numerator of the ratio the section reports.

    This checks the shape the section relies on - that a rejected block really does leave a
    hole in the emitted index, so the session-number guard has something to catch.
    """
    attempts = {"n": 0}

    class FakeResult:
        params = pd.Series(
            {"mu": 0.0, "omega": 0.05, "alpha[1]": 0.05, "gamma[1]": 0.05, "beta[1]": 0.85}
        )
        loglikelihood = -100.0
        scale = 1.0

        def __init__(self, flag):
            self.convergence_flag = flag
            self.model = self
            self.volatility = _FakeVolatility()

    class FakeModel:
        def __init__(self, train, **kwargs):
            pass

        def fit(self, **kwargs):
            # 第二个区块的首次拟合和重试都失败，其余区块均收敛。
            attempts["n"] += 1
            return FakeResult(1 if attempts["n"] in (3, 4) else 0)

    namespace = _load_garch_walk({"arch_model": FakeModel})
    returns = pd.Series(
        np.linspace(-1, 1, 340), index=pd.date_range("2018-01-01", periods=340, freq="D")
    )

    values, diagnostics = namespace["garch_walk_segment"](
        returns, burnin=252, refit_every=21, freeze_after=None
    )

    emitted = values.dropna()
    assert not emitted.empty, "the walk emitted nothing, so there is no gap to find"
    assert any(not record["converged"] for record in diagnostics), (
        "no block was rejected, so this test is not exercising the gap it exists for"
    )

    # 检查缺口：至少有一对相邻的输出行相隔超过一个交易日。
    positions = returns.index.get_indexer(emitted.index)
    assert (np.diff(positions) > 1).any(), (
        "a rejected block did not leave a hole in the emitted series, so a plain diff over "
        "emitted rows could not bridge one and the guard in section D would be unnecessary"
    )

    # 再检查排除逻辑：D 节的分类器必须剔除跨过缺口的变动。
    classify = _load_move_classifier()
    panel = pl.DataFrame(
        {
            "timestamp": [d.date() for d in emitted.index],
            "symbol": ["AAA"] * len(emitted),
            "sec_id": [1] * len(emitted),
            "garch_cond_vol": emitted.to_numpy(),
        }
    )
    session_numbers = pl.DataFrame(
        {
            "timestamp": [d.date() for d in returns.index],
            "symbol": ["AAA"] * len(returns),
            "sec_id": [1] * len(returns),
            "session_no": list(range(1, len(returns) + 1)),
        }
    )
    no_refits = pl.DataFrame(
        schema={
            "symbol": pl.String,
            "sec_id": pl.Int64,
            "timestamp": pl.Date,
            "is_refit_session": pl.Boolean,
        }
    )

    moves = classify(panel, session_numbers, no_refits)

    # 除首个有输出的交易日外，其余有输出的交易日各计一行，再减去前一交易日没有输出的那些行。
    bridged = int((np.diff(positions) > 1).sum())
    assert moves.height == len(emitted) - 1 - bridged, (
        "the classifier kept a move whose predecessor is not the previous session"
    )
    assert (moves["session_gap"] == 1).all()


def _load_move_classifier():
    tree = ast.parse(NOTEBOOK_SOURCE.read_text())
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "one_session_moves"
    )
    namespace = {"pl": pl}
    exec(
        compile(ast.Module(body=[function], type_ignores=[]), str(NOTEBOOK_SOURCE), "exec"),
        namespace,
    )
    return namespace["one_session_moves"]
