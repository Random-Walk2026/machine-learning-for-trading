# 中文说明
# case_studies/utils/temporal.py 的测试。
#
# 本模块把已有实现抽取为公共代码，行为应保持一致。因此，最重要的测试会分别运行第 04 阶段各笔记本现用的实现和公共实现，并断言结果完全相同。下方 `_notebook_*` 函数逐字复制自笔记本；这些测试中只要有一项失败，就表示抽取操作改变了某个拟合特征。
#
# 这里还检验采用前向递推的理由。`predict_proba` 给出平滑估计，所以当 t 之后的观测到来时，它对 t 时刻给出的值会改变；滤波值则必须保持不变。
"""Tests for case_studies/utils/temporal.py.

This module is an extraction, not a new behaviour, so the tests that matter run the
implementations the stage-04 notebooks carry today beside the shared ones and assert the
results are identical. `_notebook_*` below are verbatim copies of what is in the
notebooks; if one of these tests fails, the extraction changed a fitted feature.

Also pinned: the property the forward recursion exists for. `predict_proba` is smoothed,
so the value it gives for time t moves when observations after t arrive; the filtered
value must not.
"""

from __future__ import annotations

import warnings
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest
from hmmlearn.hmm import GaussianHMM
from threadpoolctl import threadpool_limits

from case_studies.utils.temporal import (
    arima_one_step_forecast,
    filtered_state_probs,
    fit_hmm_kmeans_init,
    fit_wasserstein_kmeans,
    garch11_conditional_volatility,
    lift_stream,
    refit_boundaries,
    relabel_states,
    sort_states_by_mean,
    sort_states_by_variance,
    walk_forward_feature,
    wasserstein_barycenter_1d,
    wasserstein_distance_1d,
    write_model_based,
)

# ---------------------------------------------------------------------------
# 逐字复制笔记本当前实际运行的实现。
# ---------------------------------------------------------------------------


def _notebook_compute_filtered_probs(model, X):
    # 中文说明
    # 来自 case_studies/etfs 与 cme_futures 的 04_model_based_features，保持原样。
    """case_studies/etfs and cme_futures 04_model_based_features, unchanged."""
    framelogprob = model._compute_log_likelihood(X)
    n_samples = X.shape[0]
    n_components = model.n_components
    log_startprob = np.log(model.startprob_ + 1e-300)
    log_transmat = np.log(model.transmat_ + 1e-300)
    fwdlattice = np.zeros((n_samples, n_components))
    fwdlattice[0] = log_startprob + framelogprob[0]
    for t in range(1, n_samples):
        for j in range(n_components):
            fwdlattice[t, j] = framelogprob[t, j] + np.logaddexp.reduce(
                fwdlattice[t - 1] + log_transmat[:, j]
            )
    log_normalizer = np.logaddexp.reduce(fwdlattice, axis=1, keepdims=True)
    return np.exp(fwdlattice - log_normalizer)


def _notebook_sort_states_by_variance(model):
    # 中文说明
    # 来自 case_studies/etfs 与 crypto_perps_funding，保持原样；fx_pairs 将这一实现直接写在调用处。
    """case_studies/etfs and crypto_perps_funding, unchanged; fx_pairs inlines it."""
    variances = np.array([np.trace(model.covars_[k]) for k in range(model.n_components)])
    return np.argsort(variances)


def _notebook_sort_states_by_carry(model):
    # 中文说明
    # 来自 case_studies/cme_futures，保持原样。
    """case_studies/cme_futures, unchanged."""
    means = np.array([float(model.means_[k][0]) for k in range(model.n_components)])
    return np.argsort(means)


def _notebook_relabel_states(states, probs, order):
    # 中文说明
    # 来自 case_studies/etfs，保持原样。
    """case_studies/etfs, unchanged."""
    inv_order = np.argsort(order)
    return inv_order[states], probs[:, order]


# ---------------------------------------------------------------------------
# 测试夹具：一个含两种状态的序列，以及用它拟合的模型。
# ---------------------------------------------------------------------------


def _series(n: int = 400, n_features: int = 1, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    calm = rng.normal(0.0, 0.4, (n // 2, n_features))
    stressed = rng.normal(0.6, 2.0, (n - n // 2, n_features))
    return np.vstack([calm, stressed, calm])


@pytest.fixture(scope="module")
def fitted() -> tuple[GaussianHMM, np.ndarray]:
    X = _series()
    model = GaussianHMM(n_components=2, covariance_type="full", n_iter=50, random_state=0)
    model.fit(X)
    return model, X


# ---------------------------------------------------------------------------
# filtered_state_probs
# ---------------------------------------------------------------------------


def test_filtered_state_probs_matches_the_notebook_recursion(fitted) -> None:
    model, X = fitted
    np.testing.assert_array_equal(
        filtered_state_probs(model, X), _notebook_compute_filtered_probs(model, X)
    )


def test_filtered_state_probs_rows_are_a_distribution(fitted) -> None:
    model, X = fitted
    probs = filtered_state_probs(model, X)
    assert probs.shape == (X.shape[0], model.n_components)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0)
    assert (probs >= 0).all()


def test_filtered_state_probs_does_not_move_when_later_observations_arrive(fitted) -> None:
    # 中文说明
    # 采用递推要保证的性质：任何时点的值都不依赖其未来观测。
    """The property the recursion exists for: no value depends on its own future."""
    model, X = fitted
    prefix = filtered_state_probs(model, X[:200])
    full = filtered_state_probs(model, X)
    np.testing.assert_allclose(prefix, full[:200])


def test_predict_proba_does_move_when_later_observations_arrive(fitted) -> None:
    # 中文说明
    # `predict_proba` 不能用作特征的原因。
    """The reason `predict_proba` may not be used as the feature."""
    model, X = fitted
    prefix = model.predict_proba(X[:200])
    full = model.predict_proba(X)
    assert not np.allclose(prefix, full[:200]), "smoothed and filtered would be the same quantity"


# ---------------------------------------------------------------------------
# 状态排序
# ---------------------------------------------------------------------------


def test_sort_states_by_variance_matches_the_notebook_rule(fitted) -> None:
    model, _ = fitted
    np.testing.assert_array_equal(
        sort_states_by_variance(model), _notebook_sort_states_by_variance(model)
    )


def test_sort_states_by_variance_puts_the_calm_state_first(fitted) -> None:
    model, _ = fitted
    order = sort_states_by_variance(model)
    dispersion = [np.trace(model.covars_[k]) for k in order]
    assert dispersion == sorted(dispersion)


def test_sort_states_by_mean_matches_the_notebook_rule(fitted) -> None:
    model, _ = fitted
    np.testing.assert_array_equal(sort_states_by_mean(model), _notebook_sort_states_by_carry(model))


def test_relabel_states_matches_the_notebook_helper(fitted) -> None:
    model, X = fitted
    probs = filtered_state_probs(model, X)
    states = probs.argmax(axis=1)
    order = sort_states_by_variance(model)
    shared = relabel_states(states, probs, order)
    notebook = _notebook_relabel_states(states, probs, order)
    np.testing.assert_array_equal(shared[0], notebook[0])
    np.testing.assert_array_equal(shared[1], notebook[1])


def test_relabel_states_is_the_identity_under_an_ordering_that_changes_nothing(fitted) -> None:
    model, X = fitted
    probs = filtered_state_probs(model, X)
    states = probs.argmax(axis=1)
    relabelled, reordered = relabel_states(states, probs, np.arange(model.n_components))
    np.testing.assert_array_equal(relabelled, states)
    np.testing.assert_array_equal(reordered, probs)


# ---------------------------------------------------------------------------
# fit_hmm_kmeans_init
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_features", [1, 3])
def test_kmeans_covariance_widening_reproduces_both_notebook_expressions(n_features) -> None:
    # 中文说明
    # 两份笔记本实现中唯一不同的一行。
    #
    # etfs 写作 ``np.cov(cluster.T)``，cme_futures 写作 ``np.cov(cluster.T).reshape(1, 1)``，因为对只有一个特征的簇调用 np.cov 会得到 0 维数组。``np.atleast_2d`` 在各自场景下都能给出与原实现相同的结果，一个辅助函数因此就能兼顾两者。
    """The one line the two notebook copies differ on.

    etfs writes ``np.cov(cluster.T)`` and cme_futures writes ``np.cov(cluster.T).reshape(1, 1)``,
    because np.cov of a single-feature cluster returns a 0-d array. ``np.atleast_2d`` is
    each of them in its own case, which is what lets one helper serve both.
    """
    cluster = _series(n=60, n_features=n_features, seed=1)
    shared = np.atleast_2d(np.cov(cluster.T))
    if n_features == 1:
        np.testing.assert_array_equal(shared, np.cov(cluster.T).reshape(1, 1))
    else:
        np.testing.assert_array_equal(shared, np.cov(cluster.T))
    assert shared.shape == (n_features, n_features)


@pytest.mark.parametrize("n_features", [1, 3])
def test_fit_hmm_kmeans_init_returns_a_fitted_model_of_the_right_shape(n_features) -> None:
    X = _series(n_features=n_features)
    model = fit_hmm_kmeans_init(X, n_states=2, random_state=42)
    assert model.means_.shape == (2, n_features)
    assert model.covars_.shape == (2, n_features, n_features)
    np.testing.assert_allclose(model.transmat_.sum(axis=1), 1.0)
    assert filtered_state_probs(model, X).shape == (X.shape[0], 2)


@pytest.mark.parametrize("n_features", [1, 3])
def test_fit_hmm_kmeans_init_survives_a_one_observation_cluster(n_features) -> None:
    # 中文说明
    # 对仅有一个成员的簇调用 np.cov 时，自由度为零，除法返回 NaN。
    #
    # 加上 1e-6 的岭项无法修复 NaN。如果没有后备处理，拟合过程就会收到值为 NaN 的协方差。这里放入一个相距很远的离群点，使 k-means 产生这样的簇。
    """np.cov of a single member divides by zero degrees of freedom and returns NaN.

    The 1e-6 ridge does not repair a NaN, so without a fallback the fit is handed a
    covariance of NaN. A far outlier is the way k-means is made to produce such a cluster.
    """
    X = _series(n=200, n_features=n_features)
    X = np.vstack([X, np.full((1, n_features), 1e6)])
    model = fit_hmm_kmeans_init(X, n_states=2, random_state=42)
    assert np.isfinite(model.covars_).all()
    assert np.isfinite(filtered_state_probs(model, X)).all()


def test_cluster_covariance_falls_back_rather_than_returning_nan() -> None:
    from case_studies.utils.temporal import _cluster_covariance

    pooled = np.array([[2.0]])
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        assert np.isnan(np.cov(np.array([[1.5]]).T)), "the condition the fallback is for"
    np.testing.assert_array_equal(_cluster_covariance(np.array([[1.5]]), pooled), pooled)
    two = np.array([[1.0], [3.0]])
    np.testing.assert_allclose(_cluster_covariance(two, pooled), np.cov(two.T).reshape(1, 1))


def test_fit_hmm_kmeans_init_is_the_same_model_at_every_thread_count() -> None:
    # 中文说明
    # 仅仅固定随机种子仍不能得到相同的模型，还要把拟合限定为单线程。
    #
    # 浮点加法不满足结合律，并行归约的求和次序取决于各线程完成的先后。未限制线程数时，用五种线程数调用此函数，得到了五种不同的对数似然和五个不同的转移矩阵。EM 又把第十五位数字的差异带入了拟合模型。因此，第 04 阶段有三份产物在不同次运行中的哈希值各不相同。
    #
    # 这里改变*外层*线程池，才真正构成了回归测试。``fit_hmm_kmeans_init`` 内部的线程数限制必须覆盖外层设置。所以移除该限制后，两次拟合会产生不同的结果，这条断言也会失败。
    """A fixed seed did not give a fixed model until the fit was pinned to one thread.

    Floating-point addition is not associative, so a parallel reduction sums in whatever
    order the threads finish. Unpinned, this function returned five different
    log-likelihoods and five different transition matrices across five thread counts, and
    EM carried the fifteenth-digit difference into the fitted model. Three stage-04
    artifacts hashed differently run to run because of it.

    Varying the *outer* pool is what makes this a regression test: the limiter inside
    ``fit_hmm_kmeans_init`` has to override it, so removing that limiter makes the two
    fits diverge and this assertion fail.
    """
    X = _series(n=2000, n_features=2)
    models = []
    for outer_threads in (1, 8):
        with threadpool_limits(outer_threads):
            models.append(fit_hmm_kmeans_init(X, n_states=2, random_state=42))

    one, eight = models
    assert one.score(X) == eight.score(X), "log-likelihood moved with the ambient thread count"
    np.testing.assert_array_equal(one.transmat_, eight.transmat_)
    np.testing.assert_array_equal(one.means_, eight.means_)
    np.testing.assert_array_equal(one.covars_, eight.covars_)


def test_fit_hmm_kmeans_init_separates_the_two_regimes() -> None:
    X = _series()
    model = fit_hmm_kmeans_init(X, n_states=2, random_state=42)
    calm, stressed = sort_states_by_variance(model)
    assert np.trace(model.covars_[calm]) < np.trace(model.covars_[stressed])


# --- write_model_based -------------------------------------------------------------------
#
# 给每项校验构造一个只违反一条规则的数据框。即使辅助函数碰巧因其他问题拒绝了数据框，错误消息也对不上，测试仍会失败。


def _emit_frame(n_symbols: int = 3, n_days: int = 6, folds: tuple[int, ...] = (0, 1)):
    rows = []
    for fold in folds:
        for s in range(n_symbols):
            for d in range(n_days):
                rows.append(
                    {
                        "timestamp": datetime(2020, 1, 1) + timedelta(days=d),
                        "symbol": f"S{s}",
                        "fold": fold,
                        "vol_state": float(d),
                        "garch_sigma": float(d) * 0.5,
                    }
                )
    return pl.DataFrame(rows)


FEATURES = ["vol_state", "garch_sigma"]
WRITE_KW = dict(
    keys=["timestamp", "symbol"],
    feature_columns=FEATURES,
    time_column="timestamp",
    written_by="tests/test_temporal.py",
)


def _geometry(folds: tuple[int, ...] = (0, 1)) -> list[dict]:
    # 中文说明
    # 按交叉验证折写出产物时必须提供的声明。
    #
    # 数据框给出了有哪些折 ID，却没有说明各折的边界。因此，若按折生成的产物未声明各折的区间结构，`write_model_based` 就会拒绝它。此处的边界是任意选取并依序排列的；这些测试都不会读取它们。
    """The declaration a fold-scoped write must carry.

    The frame states which fold ids exist and never states what bounded them, so
    `write_model_based` refuses a fold-scoped artifact that does not declare its geometry.
    The boundaries here are arbitrary and ordered; nothing in these tests reads them.
    """
    return [
        {
            "fold": fold,
            "train_start": datetime(2020, 1, 1).isoformat(),
            "train_end": (datetime(2020, 1, 1) + timedelta(days=fold)).isoformat(),
            "val_start": (datetime(2020, 1, 2) + timedelta(days=fold)).isoformat(),
            "val_end": (datetime(2020, 1, 6) + timedelta(days=fold)).isoformat(),
        }
        for fold in folds
    ]


def test_write_model_based_writes_the_artifact_and_its_sidecar(tmp_path: Path) -> None:
    out = tmp_path / "model_based.parquet"
    record = write_model_based(
        _emit_frame(),
        out,
        expected_folds=[0, 1],
        metadata={"fold_geometry": _geometry()},
        **WRITE_KW,
    )
    assert out.exists()
    assert record["n_rows"] == 36
    assert pl.read_parquet(out).height == 36


def test_write_model_based_records_where_each_feature_starts(tmp_path: Path) -> None:
    frame = _emit_frame().with_columns(
        pl.when(pl.col("timestamp") < datetime(2020, 1, 3))
        .then(None)
        .otherwise(pl.col("garch_sigma"))
        .alias("garch_sigma")
    )
    record = write_model_based(
        frame, tmp_path / "m.parquet", metadata={"fold_geometry": _geometry()}, **WRITE_KW
    )
    geometry = {(g["fold"], g["feature"]): g for g in record["fold_feature_geometry"]}
    # 预热期除了体现在数值中，也记录在配套元数据文件中。这正是要验证的地方：此前，它所代表的缺陷在任何地方都没有留下痕迹。
    assert geometry[(0, "garch_sigma")]["first_valid"].startswith("2020-01-03")
    assert geometry[(0, "vol_state")]["first_valid"].startswith("2020-01-01")
    assert geometry[(0, "garch_sigma")]["n_null"] == 6


def test_write_model_based_rejects_a_duplicated_row_within_a_fold(tmp_path: Path) -> None:
    frame = _emit_frame()
    frame = pl.concat([frame, frame.head(1)])
    with pytest.raises(ValueError, match="duplicate rows"):
        write_model_based(frame, tmp_path / "m.parquet", **WRITE_KW)


def test_write_model_based_allows_the_same_key_in_two_folds(tmp_path: Path) -> None:
    # 每一折都会再次输出相同的面板行，因此要用“键 + 折”共同标识记录，单靠键无法区分它们。
    record = write_model_based(
        _emit_frame(folds=(0, 1, 2)),
        tmp_path / "m.parquet",
        metadata={"fold_geometry": _geometry((0, 1, 2))},
        **WRITE_KW,
    )
    assert record["n_rows"] == 54


def test_write_model_based_rejects_a_feature_that_is_null_across_a_whole_fold(
    tmp_path: Path,
) -> None:
    frame = _emit_frame().with_columns(
        pl.when(pl.col("fold") == 1).then(None).otherwise(pl.col("vol_state")).alias("vol_state")
    )
    with pytest.raises(ValueError, match="no value at all in a fold"):
        write_model_based(frame, tmp_path / "m.parquet", **WRITE_KW)


def test_write_model_based_rejects_a_fold_that_was_not_resolved(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="do not match the resolved folds"):
        write_model_based(
            _emit_frame(folds=(0, 1, 7)), tmp_path / "m.parquet", expected_folds=[0, 1], **WRITE_KW
        )


def test_write_model_based_rejects_a_null_key(tmp_path: Path) -> None:
    frame = _emit_frame().with_columns(
        pl.when(pl.int_range(pl.len()) == 0).then(None).otherwise(pl.col("symbol")).alias("symbol")
    )
    with pytest.raises(ValueError, match="null values in key"):
        write_model_based(frame, tmp_path / "m.parquet", **WRITE_KW)


def test_write_model_based_rejects_a_missing_declared_feature(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="missing declared columns"):
        write_model_based(_emit_frame().drop("garch_sigma"), tmp_path / "m.parquet", **WRITE_KW)


def test_write_model_based_writes_nothing_when_a_guard_fires(tmp_path: Path) -> None:
    out = tmp_path / "m.parquet"
    with pytest.raises(ValueError):
        write_model_based(_emit_frame(folds=(0, 9)), out, expected_folds=[0, 1], **WRITE_KW)
    assert not out.exists()


# --- 按计划重新拟合所生成的不分折产物 ------------------------------------


def _fold_free_frame() -> pl.DataFrame:
    return _emit_frame(folds=(0,)).drop("fold")


def test_write_model_based_writes_a_frame_that_carries_no_fold_column(tmp_path: Path) -> None:
    out = tmp_path / "model_based.parquet"
    record = write_model_based(_fold_free_frame(), out, fold_column=None, **WRITE_KW)
    assert "fold" not in pl.read_parquet(out).columns
    assert record["n_rows"] == 18
    # 每个特征有一条区间结构记录，无须为每个折和特征的组合单独记录。
    assert {(g["fold"], g["feature"]) for g in record["fold_feature_geometry"]} == {
        (None, "vol_state"),
        (None, "garch_sigma"),
    }


def test_the_keys_alone_identify_a_row_when_there_is_no_fold(tmp_path: Path) -> None:
    frame = _fold_free_frame()
    frame = pl.concat([frame, frame.head(1)])
    with pytest.raises(ValueError, match="duplicate rows"):
        write_model_based(frame, tmp_path / "m.parquet", fold_column=None, **WRITE_KW)


def test_expected_folds_is_refused_rather_than_ignored_without_a_fold_column(
    tmp_path: Path,
) -> None:
    out = tmp_path / "m.parquet"
    with pytest.raises(ValueError, match="expected_folds"):
        write_model_based(_fold_free_frame(), out, fold_column=None, expected_folds=[0], **WRITE_KW)
    assert not out.exists()


def test_an_all_null_feature_is_still_refused_without_a_fold_column(tmp_path: Path) -> None:
    frame = _fold_free_frame().with_columns(pl.lit(None, dtype=pl.Float64).alias("garch_sigma"))
    with pytest.raises(ValueError, match="no value at all"):
        write_model_based(frame, tmp_path / "m.parquet", fold_column=None, **WRITE_KW)


# ---------------------------------------------------------------------------
# GARCH(1,1) 递推。
#
# 在下一个层次上，这与采用重拟合计划要保证的性质相同：追加后续观测后，已有的数值必须保持不变。`arch` 自带的结果对象不满足这一性质，因此这里才需要自己实现递推。
# ---------------------------------------------------------------------------

GARCH_PARAMS = dict(mu=0.05, omega=0.02, alpha=0.08, beta=0.90, backcast=1.5)
GJR_PARAMS = dict(mu=0.05, omega=0.02, alpha=0.04, beta=0.90, gamma=0.07, backcast=1.5)


def _garch_returns(n: int = 800, seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.concatenate(
        [rng.normal(0.0, 0.6, size=n // 2), rng.normal(0.0, 2.2, size=n - n // 2)]
    )


def test_the_garch_recursion_does_not_move_when_later_returns_arrive() -> None:
    returns = _garch_returns()
    short = garch11_conditional_volatility(returns[:500], **GARCH_PARAMS)
    full = garch11_conditional_volatility(returns, **GARCH_PARAMS)
    np.testing.assert_array_equal(short, full[:500])


def test_the_gjr_recursion_does_not_move_when_later_returns_arrive() -> None:
    # 开启非对称项后也要满足相同条件。gamma 根据*前一项*残差的符号进入递推，而前缀恰好提前一个观测结束。
    returns = _garch_returns()
    short = garch11_conditional_volatility(returns[:500], **GJR_PARAMS)
    full = garch11_conditional_volatility(returns, **GJR_PARAMS)
    np.testing.assert_array_equal(short, full[:500])


def test_arch_moves_earlier_values_when_the_sample_is_extended() -> None:
    # 中文说明
    # 负对照：确认上面的前缀稳定性断言确实能够检出问题。
    #
    # 任何恰好按顺序处理观测的实现，都可能轻易通过前缀稳定性断言，单凭这一结果说明不了什么。这里对 `arch` 自带的固定参数结果对象执行完全相同的断言。辅助函数正是为了替代这个对象，测试要求它一定*不能*通过该断言。
    #
    # 原因在 `ARCHModel.fix` 的一行代码中。它先取 `resids = self.resids( self.starting_values())`，即按传入数组自身的*估计均值*计算残差，再用这些残差初始化回推值。在 `mean="Constant"` 时，扩大样本会改变估计均值，初值也随之变化。
    #
    # 如果有一天 `arch` 改变了这种行为，测试就会失败。届时必须重新验证辅助函数存在的理由。
    """The negative control: the prefix-stability assertions above are not vacuous.

    A prefix-stability assertion passes trivially against any implementation that happens to
    process observations in order, so on its own it is evidence about nothing. This runs the
    identical assertion against `arch`'s own fixed-parameter result object - the thing the
    helper replaces - and requires it to FAIL.

    The mechanism is one line of `ARCHModel.fix`: it takes `resids = self.resids(
    self.starting_values())`, the residuals at the ESTIMATED mean of whatever array it was
    handed, and seeds the backcast from those. Under `mean="Constant"` the estimated mean moves
    when the sample is extended, so the seed moves with it.

    If `arch` ever stops doing this the test goes red, and the helper's reason for existing has
    to be re-established rather than assumed.
    """
    arch_model = pytest.importorskip("arch").arch_model
    returns = _garch_returns(n=2000)
    params = pd.Series(
        {
            "mu": GARCH_PARAMS["mu"],
            "omega": GARCH_PARAMS["omega"],
            "alpha[1]": GARCH_PARAMS["alpha"],
            "beta[1]": GARCH_PARAMS["beta"],
        }
    )

    def arch_path(sample: np.ndarray) -> np.ndarray:
        spec = arch_model(sample, mean="Constant", vol="GARCH", p=1, q=1, dist="Normal")
        return np.asarray(spec.fix(params).conditional_volatility, dtype=float)

    short = arch_path(returns[:1500])
    full = arch_path(returns)[:1500]

    assert not np.array_equal(short, full), (
        "arch's fixed-parameter path is prefix-stable under an estimated mean, which "
        "contradicts the measurement this helper was written for. Re-derive the reason before "
        "deleting the helper."
    )
    # 同时约束差异的形态，避免程序崩溃或整条路径全为 NaN 也满足上面的断言。差异应来自初值：起点最大，随后衰减至零。
    relative = np.abs(short - full) / np.maximum(np.abs(full), 1e-12)
    assert np.isfinite(relative).all()
    assert relative.max() > 1e-6
    assert relative[0] > relative[-1]


def test_the_arch_seed_is_taken_at_the_estimated_mean_not_the_fixed_one(monkeypatch) -> None:
    # 中文说明
    # 明确检测具体机制，防止上述对照因无关原因通过。
    #
    # 缺少这一步，哪怕 `fix` 在不同样本上的差异是由其他原因造成，负对照也可能继续通过，原有解释却已失效。断言必须针对 `fix` *实际*传给 `backcast` 的值，另起计算来推测传入值并不够，因此这里会截取调用时的数组。
    """Name the mechanism, so the control above cannot pass for an unrelated reason.

    Without this, `fix` could start disagreeing with itself for some other cause and the
    negative control would keep passing while the stated reason had become false. The
    assertion has to be about what `fix` ITSELF hands to `backcast`, not about what an
    independent recomputation would hand it, so this captures the array in flight.
    """
    arch_model = pytest.importorskip("arch").arch_model
    volatility = pytest.importorskip("arch.univariate.volatility")

    seen: list[np.ndarray] = []
    original = volatility.GARCH.backcast

    def spy(self, resids):
        seen.append(np.asarray(resids, dtype=float).copy())
        return original(self, resids)

    monkeypatch.setattr(volatility.GARCH, "backcast", spy)

    returns = _garch_returns(n=2000)
    params = pd.Series(
        {
            "mu": GARCH_PARAMS["mu"],
            "omega": GARCH_PARAMS["omega"],
            "alpha[1]": GARCH_PARAMS["alpha"],
            "beta[1]": GARCH_PARAMS["beta"],
        }
    )
    for sample in (returns[:1500], returns):
        arch_model(sample, mean="Constant", vol="GARCH", p=1, q=1, dist="Normal").fix(params)

    assert len(seen) == 2, "fix should seed the recursion exactly once per call"
    short_resids, full_resids = seen

    # fix 传入的是按样本*自身估计均值*中心化后的数据，所用均值与给定的 mu 不同。
    np.testing.assert_allclose(short_resids, returns[:1500] - returns[:1500].mean(), rtol=1e-12)
    np.testing.assert_allclose(full_resids, returns - returns.mean(), rtol=1e-12)
    assert not np.allclose(short_resids, returns[:1500] - GARCH_PARAMS["mu"])

    # 这就是初值随样本扩展而变化的原因。若改用固定的 mu 计算同一组观测的残差，回推初值就会保持不变。
    garch = volatility.GARCH(p=1, q=1)
    assert original(garch, short_resids) != original(garch, full_resids[:1500])
    assert original(garch, returns[:1500] - GARCH_PARAMS["mu"]) == original(
        garch, returns - GARCH_PARAMS["mu"]
    )


def test_arch_is_prefix_stable_under_a_zero_mean_until_the_bounds_bind() -> None:
    # 中文说明
    # 当 `mean="Zero"` 时，影响传入的渠道变窄，但仍未完全关闭。
    #
    # crypto_perps_funding 拟合的是零均值模型，均值无需估计，初值因此固定。仍会变化的是 `variance_bounds`：它用两个基于*全部样本*的数值给每行设置界限，下界为 `np.var(resids) / 1e8`，上界为 `1e7 * (1 + max(resids**2))`。两者相距六个数量级，只有当方差碰到其中一个界限时才会改变输出值，而退化的拟合恰会出现这种情况。
    """The channel is narrower under `mean="Zero"`, and does not close.

    crypto_perps_funding fits a zero-mean model, where nothing is estimated and the seed
    therefore does not move. What still moves is `variance_bounds`, which clamps every row
    with two WHOLE-SAMPLE quantities - `np.var(resids) / 1e8` below and
    `1e7 * (1 + max(resids**2))` above. They sit six orders of magnitude apart, so they change
    an emitted value only when the variance reaches one - which is what a degenerate fit does.
    """
    arch_model = pytest.importorskip("arch").arch_model
    rng = np.random.default_rng(5)
    # 先生成平静的序列，再在截点之后第 500 个观测处加入一次暴跌。暴跌会改变 np.var(resids)，同时改变此前每一行共同适用的下限。
    quiet = rng.normal(0.0, 0.5, 1500)
    tail = rng.normal(0.0, 0.5, 500)
    tail[250] = 400.0
    returns = np.concatenate([quiet, tail])

    def zero_mean_path(sample: np.ndarray, params: pd.Series) -> np.ndarray:
        spec = arch_model(sample, mean="Zero", vol="GARCH", p=1, o=1, q=1, dist="Normal")
        return np.asarray(spec.fix(params).conditional_volatility, dtype=float)

    healthy = pd.Series({"omega": 0.02, "alpha[1]": 0.05, "gamma[1]": 0.08, "beta[1]": 0.88})
    np.testing.assert_array_equal(
        zero_mean_path(returns[:1500], healthy), zero_mean_path(returns, healthy)[:1500]
    )

    # alpha + gamma < 0 时，下跌日会*降低*方差，递推因而会触及下限。arch 返回这种形式的结果时不会报错。
    degenerate = pd.Series({"omega": 1e-8, "alpha[1]": 0.02, "gamma[1]": -0.30, "beta[1]": 0.90})
    short = zero_mean_path(returns[:1500], degenerate)
    full = zero_mean_path(returns, degenerate)[:1500]
    relative = np.abs(short - full) / np.maximum(np.abs(full), 1e-30)
    assert (relative > 1e-9).sum() > 1000
    assert relative.max() > 0.1

    # 辅助函数会拒绝这种拟合结果，避免悄悄把数值截到边界。
    with pytest.raises(ValueError, match=r"alpha \+ gamma"):
        garch11_conditional_volatility(
            returns, mu=0.0, omega=1e-8, alpha=0.02, beta=0.90, gamma=-0.30, backcast=0.25
        )


def test_the_garch_recursion_reproduces_its_own_definition() -> None:
    returns = _garch_returns(n=60)
    got = garch11_conditional_volatility(returns, **GARCH_PARAMS)
    mu, omega = GARCH_PARAMS["mu"], GARCH_PARAMS["omega"]
    alpha, beta = GARCH_PARAMS["alpha"], GARCH_PARAMS["beta"]
    resid = returns - mu
    want = np.empty(len(returns))
    want[0] = omega + (alpha + beta) * GARCH_PARAMS["backcast"]
    for t in range(1, len(returns)):
        want[t] = omega + alpha * resid[t - 1] ** 2 + beta * want[t - 1]
    np.testing.assert_allclose(got, np.sqrt(want), rtol=1e-12)


def test_the_gjr_recursion_reproduces_its_own_definition() -> None:
    returns = _garch_returns(n=60)
    got = garch11_conditional_volatility(returns, **GJR_PARAMS)
    mu, omega = GJR_PARAMS["mu"], GJR_PARAMS["omega"]
    alpha, beta, gamma = GJR_PARAMS["alpha"], GJR_PARAMS["beta"], GJR_PARAMS["gamma"]
    resid = returns - mu
    want = np.empty(len(returns))
    want[0] = omega + (alpha + 0.5 * gamma + beta) * GJR_PARAMS["backcast"]
    for t in range(1, len(returns)):
        shock = alpha + gamma * (resid[t - 1] < 0.0)
        want[t] = omega + shock * resid[t - 1] ** 2 + beta * want[t - 1]
    np.testing.assert_allclose(got, np.sqrt(want), rtol=1e-12)


def test_a_zero_gamma_is_the_symmetric_model() -> None:
    returns = _garch_returns(n=200)
    np.testing.assert_array_equal(
        garch11_conditional_volatility(returns, **GARCH_PARAMS),
        garch11_conditional_volatility(returns, gamma=0.0, **GARCH_PARAMS),
    )


def test_the_asymmetry_raises_variance_only_after_a_negative_return() -> None:
    # gamma 必须与它所乘残差的符号对应，不能取当前行的符号。符号错误在所有汇总统计中都看不出来；如果上面的定义检验也犯同样错误，它也检验不出。因此这里直接构造输入来检验。
    returns = np.array([0.05, 0.05 - 1.0, 0.05 + 1.0, 0.05, 0.05])
    sym = garch11_conditional_volatility(returns, **GARCH_PARAMS)
    asym = garch11_conditional_volatility(returns, **{**GARCH_PARAMS, "gamma": 0.07})
    # 第 2 行之前的残差为 -1.0，方差必须上调；第 3 行之前为 +1.0，则不能上调。
    assert asym[2] > sym[2]
    assert asym[3] == pytest.approx(
        sym[3] + GARCH_PARAMS["beta"] * (asym[2] ** 2 - sym[2] ** 2) / (asym[3] + sym[3]), rel=1e-6
    )


def test_a_degenerate_fit_raises_rather_than_emitting_nan() -> None:
    # 中文说明
    # arch 可以直接返回 alpha + gamma < 0，其平方根为 NaN。
    #
    # NaN 不能作为特征值。在 sp500_equity_option_analytics 上实测，有 19% 的首个数据块得到负的净冲击系数，而旧的计算路径照样把它们输出了。
    """arch returns alpha + gamma < 0 without complaint, and sqrt of it is nan.

    A nan is not a feature value. Measured on sp500_equity_option_analytics: 19% of first
    blocks come back with a negative net shock coefficient, and the old path emitted them.
    """
    with pytest.raises(ValueError, match=r"alpha \+ gamma"):
        garch11_conditional_volatility(
            _garch_returns(n=400),
            mu=0.0,
            omega=1e-8,
            alpha=0.02,
            beta=0.90,
            gamma=-0.30,
            backcast=1.0,
        )


def test_bounds_clip_the_recursion_instead_of_raising() -> None:
    out = garch11_conditional_volatility(
        _garch_returns(n=400),
        mu=0.0,
        omega=1e-8,
        alpha=0.02,
        beta=0.90,
        gamma=-0.30,
        backcast=1.0,
        bounds=(1e-6, 1e4),
    )
    assert np.isfinite(out).all()
    assert (out >= np.sqrt(1e-6) - 1e-12).all()


def test_an_integrated_fit_no_longer_seeds_from_the_parameters() -> None:
    # 中文说明
    # 持续性系数为 1.0 时不存在长期方差，初值改从数据中取得。
    #
    # 在抽取的 25 只 sp500_equity_option_analytics 证券中，有两只拟合出的持续性为 1.0000。此时 omega/(1 - persistence) 为无穷大，截断会使初值变成 omega × 1e6，而 beta = 1 又意味着初值的影响永远不会衰减。采用回推值后，无论优化器返回什么结果，初值都有界。
    """Persistence 1.0 has no long-run variance; the seed comes from the data instead.

    Two of 25 sampled sp500_equity_option_analytics securities fitted to persistence 1.0000,
    where omega/(1 - persistence) is infinite, any clamp makes it omega x 1e6, and beta = 1
    means that seed never decays. The backcast bounds the seed whatever the optimizer returns.
    """
    out = garch11_conditional_volatility(
        _garch_returns(n=300), mu=0.0, omega=0.02, alpha=0.10, beta=0.90, backcast=1.5
    )
    assert np.isfinite(out).all()
    assert out[0] == pytest.approx(np.sqrt(0.02 + 1.0 * 1.5))


def test_an_empty_return_series_gives_an_empty_recursion() -> None:
    assert garch11_conditional_volatility(np.empty(0), **GARCH_PARAMS).shape == (0,)


# ---------------------------------------------------------------------------
# 滚动向前的重拟合计划。
#
# 这里验证的性质，是原来的折内固定参数设计所无法保证的：删除 t 之后的观测时，第 t 行的值不应改变。这必须在两个渠道上同时成立，即条件信息集和参数。`walk_forward_feature` 的作用就是关闭参数这一渠道。
# ---------------------------------------------------------------------------


def _walk(X: np.ndarray, **kwargs) -> np.ndarray:
    # 中文说明
    # 在相邻行相隔一个交易日的序列上运行 ``walk_forward_feature``。
    #
    # 以下每个测试都在检验重拟合计划，需要的是相同的常规时间轴。这里统一提供时间轴，只有专门测试 ``timestamps`` 的用例才需要显式写出它。
    """``walk_forward_feature`` over a series whose rows are one session apart.

    The tests below are about the refit schedule, and every one of them wants the same
    unremarkable time axis. Supplying it here keeps ``timestamps`` written out only in the
    tests that are about ``timestamps``.
    """
    kwargs.setdefault("timestamps", np.arange(len(X)))
    return walk_forward_feature(X, **kwargs)


def _mean_fit(X: np.ndarray) -> float:
    # 中文说明
    # 构造一个参数容易读出的模型，以便测试可以明确指出参数的来源。
    """A model whose parameter is trivially readable, so a test can say where it came from."""
    return float(X[:, 0].mean())


def _emit_parameter(model: float, X: np.ndarray) -> np.ndarray:
    # 中文说明
    # 每行输入对应一行输出，各行都携带生成该行输出所用的参数。
    """One row per input row, every row carrying the parameter that speaks for it."""
    return np.full((len(X), 1), model)


def test_refit_boundaries_never_fits_on_the_rows_it_speaks_for() -> None:
    for fit_end, emit_end in refit_boundaries(100, burnin=10, refit_every=7):
        assert fit_end <= emit_end
        assert fit_end >= 10


def test_refit_boundaries_covers_every_row_past_the_burn_in_exactly_once() -> None:
    covered = [i for a, b in refit_boundaries(100, burnin=10, refit_every=7) for i in range(a, b)]
    assert covered == list(range(10, 100))


def test_refit_boundaries_is_empty_when_the_series_cannot_pay_the_burn_in() -> None:
    assert refit_boundaries(10, burnin=10, refit_every=5) == []
    assert refit_boundaries(3, burnin=10, refit_every=5) == []


def test_refit_boundaries_fits_once_when_only_one_row_follows_the_burn_in() -> None:
    assert refit_boundaries(11, burnin=10, refit_every=5) == [(10, 11)]


@pytest.mark.parametrize("refit_every", [1, 5, 21])
def test_the_burn_in_prefix_carries_no_value(refit_every: int) -> None:
    X = np.arange(60, dtype=float).reshape(-1, 1)
    out = _walk(
        X, burnin=20, refit_every=refit_every, fit=_mean_fit, apply=_emit_parameter, n_features=1
    )
    assert np.isnan(out[:20]).all()
    assert np.isfinite(out[20:]).all()


def test_a_value_is_computed_from_parameters_fitted_strictly_before_it() -> None:
    # 中文说明
    # 这正是核心要求。第 20 行所用的参数是第 0–19 行的均值，不含之后的任何观测。
    """The whole point. Row 20's parameter is the mean of rows 0-19 and of nothing later."""
    X = np.arange(60, dtype=float).reshape(-1, 1)
    out = _walk(X, burnin=20, refit_every=10, fit=_mean_fit, apply=_emit_parameter, n_features=1)
    assert out[20, 0] == pytest.approx(X[:20, 0].mean())
    assert out[29, 0] == pytest.approx(X[:20, 0].mean())
    # 下一个数据块使用第 30 行之前的全部数据重新拟合，因此第 30 行开始使用新的参数，第 29 行仍用原来的参数。
    assert out[30, 0] == pytest.approx(X[:30, 0].mean())


def test_deleting_later_observations_does_not_move_an_earlier_value() -> None:
    # 中文说明
    # 将序列截短后重复同样的滚动过程，截断后保留下来的每一行都必须保持不变。
    #
    # 折内冻结参数的拟合无法通过这项检验。其参数取自整个训练窗口，所以缩短序列时，连被保留行上的值也会改变。
    """Run the same walk over a truncated series; every surviving row must be unchanged.

    This is what a fold-frozen fit fails. Its parameters come from the whole training
    window, so shortening the series moves values at rows the truncation did not touch.
    """
    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 1))
    full = _walk(X, burnin=15, refit_every=6, fit=_mean_fit, apply=_emit_parameter, n_features=1)
    for cut in (40, 55, 79):
        short = _walk(
            X[:cut], burnin=15, refit_every=6, fit=_mean_fit, apply=_emit_parameter, n_features=1
        )
        np.testing.assert_allclose(short, full[:cut], equal_nan=True)


def test_a_rolling_window_forgets_and_an_expanding_one_does_not() -> None:
    X = np.arange(60, dtype=float).reshape(-1, 1)
    kwargs = dict(burnin=20, refit_every=10, fit=_mean_fit, apply=_emit_parameter, n_features=1)
    expanding = _walk(X, **kwargs)
    rolling = _walk(X, window=20, **kwargs)
    assert expanding[20, 0] == pytest.approx(rolling[20, 0])
    assert rolling[40, 0] == pytest.approx(X[20:40, 0].mean())
    assert expanding[40, 0] == pytest.approx(X[:40, 0].mean())


def test_the_rolling_window_is_still_bounded_by_the_start_of_the_series() -> None:
    X = np.arange(30, dtype=float).reshape(-1, 1)
    out = _walk(
        X,
        burnin=5,
        refit_every=5,
        window=100,
        fit=_mean_fit,
        apply=_emit_parameter,
        n_features=1,
    )
    assert out[5, 0] == pytest.approx(X[:5, 0].mean())


def test_a_series_shorter_than_the_burn_in_is_all_null_rather_than_an_error() -> None:
    out = _walk(
        np.arange(5, dtype=float).reshape(-1, 1),
        burnin=20,
        refit_every=5,
        fit=_mean_fit,
        apply=_emit_parameter,
        n_features=1,
    )
    assert out.shape == (5, 1)
    assert np.isnan(out).all()


def test_a_failing_fit_raises_by_default() -> None:
    def explode(X: np.ndarray) -> float:
        raise RuntimeError("did not converge")

    with pytest.raises(RuntimeError, match="did not converge"):
        _walk(
            np.arange(30, dtype=float).reshape(-1, 1),
            burnin=10,
            refit_every=5,
            fit=explode,
            apply=_emit_parameter,
            n_features=1,
        )


def test_a_skipped_block_is_null_and_the_walk_carries_on() -> None:
    calls: list[int] = []

    def sometimes(X: np.ndarray) -> float:
        calls.append(len(X))
        if len(X) == 15:
            raise RuntimeError("did not converge")
        return _mean_fit(X)

    out = _walk(
        np.arange(30, dtype=float).reshape(-1, 1),
        burnin=10,
        refit_every=5,
        fit=sometimes,
        apply=_emit_parameter,
        n_features=1,
        on_fit_error="skip",
    )
    assert np.isfinite(out[10:15]).all()
    assert np.isnan(out[15:20]).all()
    assert np.isfinite(out[20:]).all()
    assert calls == [10, 15, 20, 25]


def test_apply_returning_the_wrong_number_of_rows_is_refused() -> None:
    with pytest.raises(ValueError, match="one row per input row"):
        _walk(
            np.arange(30, dtype=float).reshape(-1, 1),
            burnin=10,
            refit_every=5,
            fit=_mean_fit,
            apply=lambda model, X: np.full((len(X) - 1, 1), model),
            n_features=1,
        )


def test_a_block_scoped_apply_sees_only_the_rows_the_walk_emits() -> None:
    # 中文说明
    # ``apply_scope="block"`` 能把逐根价格柱重拟合的成本控制在可承受范围内，因此其计算结果必须完全一致。
    #
    # 前缀形式的成本随序列长度呈平方增长：每根价格柱重新拟合一次时，``apply`` 共需处理 ``n(n+1)/2`` 行，最终只保留 ``n`` 行。如果模型某一行的取值仅取决于该行与参数，就无须做这些额外计算。两种形式必须在每一行都给出相同值，替换才只影响成本、不会改变行为。
    """``apply_scope="block"`` is what makes a per-bar refit affordable, so it has to be exact.

    The prefix form is quadratic in the length of the series: at one refit per bar it asks
    ``apply`` for ``n(n+1)/2`` rows to keep ``n`` of them. A model whose value at a row is a
    function of that row and the parameters needs none of that, and the two forms have to agree
    on every value for the substitution to be a cost change rather than a behaviour change.
    """
    X = np.arange(40, dtype=float).reshape(-1, 1)
    seen: list[int] = []

    def apply_block(model, block):
        seen.append(len(block))
        return np.full((len(block), 1), model)

    out = _walk(
        X,
        burnin=10,
        refit_every=5,
        fit=_mean_fit,
        apply=apply_block,
        n_features=1,
        apply_scope="block",
    )
    prefix = _walk(X, burnin=10, refit_every=5, fit=_mean_fit, apply=_emit_parameter, n_features=1)
    np.testing.assert_array_equal(out, prefix)
    assert seen == [5, 5, 5, 5, 5, 5], "apply was handed something other than the block"


def test_a_block_scoped_apply_returning_the_wrong_number_of_rows_is_refused() -> None:
    with pytest.raises(ValueError, match="one row per input row"):
        _walk(
            np.arange(30, dtype=float).reshape(-1, 1),
            burnin=10,
            refit_every=5,
            fit=_mean_fit,
            apply=lambda model, block: np.full((len(block) + 1, 1), model),
            n_features=1,
            apply_scope="block",
        )


def test_an_unknown_apply_scope_is_refused() -> None:
    with pytest.raises(ValueError, match="apply_scope must be"):
        _walk(
            np.arange(30, dtype=float).reshape(-1, 1),
            burnin=10,
            refit_every=5,
            fit=_mean_fit,
            apply=_emit_parameter,
            n_features=1,
            apply_scope="whole",
        )


def test_a_multi_column_feature_keeps_its_columns_in_order() -> None:
    out = _walk(
        np.arange(40, dtype=float).reshape(-1, 1),
        burnin=10,
        refit_every=5,
        fit=_mean_fit,
        apply=lambda model, X: np.column_stack([np.full(len(X), model), np.arange(len(X))]),
        n_features=2,
    )
    assert out[12, 1] == 12
    assert out[12, 0] == pytest.approx(np.arange(10, dtype=float).mean())


def test_a_fitted_hidden_markov_model_walks_forward_without_reading_its_future() -> None:
    # 中文说明
    # 实际组合：在重拟合计划下使用 fit_hmm_kmeans_init 和 filtered_state_probs。
    """The real shape: fit_hmm_kmeans_init plus filtered_state_probs under the schedule."""
    rng = np.random.default_rng(7)
    X = np.concatenate([rng.normal(0.0, 0.5, size=(150, 1)), rng.normal(0.0, 2.5, size=(150, 1))])
    kwargs = dict(
        burnin=100,
        refit_every=25,
        fit=lambda train: fit_hmm_kmeans_init(train, n_states=2, random_state=0),
        apply=lambda model, prefix: filtered_state_probs(model, prefix)[
            :, sort_states_by_variance(model)
        ],
        n_features=2,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        full = _walk(X, **kwargs)
        short = _walk(X[:220], **kwargs)
    assert np.isnan(full[:100]).all()
    np.testing.assert_allclose(short, full[:220], rtol=1e-9, equal_nan=True)
    np.testing.assert_allclose(full[100:].sum(axis=1), 1.0, rtol=1e-9)


def test_no_parameters_are_estimated_past_the_freeze_point() -> None:
    # 中文说明
    # 留出期规则：留出期开始前最后一次得到的估计值应用于整个留出期。
    """The holdout rule: the last estimate before it opens speaks for all of it."""
    fitted_on: list[int] = []

    def record(X: np.ndarray) -> float:
        fitted_on.append(len(X))
        return _mean_fit(X)

    X = np.arange(60, dtype=float).reshape(-1, 1)
    out = _walk(
        X,
        burnin=20,
        refit_every=10,
        freeze_after=40,
        fit=record,
        apply=_emit_parameter,
        n_features=1,
    )
    assert fitted_on == [20, 30, 40]
    # 从第 40 行起，各行携带的都是用最初 40 个观测得到的估计值。
    assert out[40, 0] == pytest.approx(X[:40, 0].mean())
    assert out[59, 0] == pytest.approx(X[:40, 0].mean())
    assert np.isfinite(out[20:]).all()


def test_a_freeze_point_inside_the_burn_in_emits_nothing() -> None:
    out = _walk(
        np.arange(60, dtype=float).reshape(-1, 1),
        burnin=20,
        refit_every=10,
        freeze_after=5,
        fit=_mean_fit,
        apply=_emit_parameter,
        n_features=1,
    )
    assert np.isnan(out).all()


def test_freezing_does_not_change_the_values_before_the_freeze_point() -> None:
    X = np.arange(60, dtype=float).reshape(-1, 1)
    kwargs = dict(burnin=20, refit_every=10, fit=_mean_fit, apply=_emit_parameter, n_features=1)
    np.testing.assert_allclose(
        _walk(X, freeze_after=40, **kwargs)[:41],
        _walk(X, **kwargs)[:41],
        equal_nan=True,
    )


# ---------------------------------------------------------------------------
# 时间轴
# ---------------------------------------------------------------------------
#
# 上述测试关注模型*何时*重新拟合，这里的测试则检查它遍历的行是否按时间排列。添加校验前，没有任何地方会检查这一点：函数接收的是纯浮点数组，因此无序的数据框和将两个实体的历史数据首尾相接的数组，看起来都是格式正常的单一序列。函数会根据打乱的历史拟合出特征，也不会报错。六个案例的第 04 阶段笔记本恰好都正确排序，过去完全靠这种使用约定保证结果。


def _walk_over(timestamps) -> np.ndarray:
    # 中文说明
    # 对带有给定时间轴的 40 行序列执行滚动计算，无论传入的顺序如何。
    """Walk a 40-row series carrying the given time axis, whatever order it is in."""
    return walk_forward_feature(
        np.arange(len(timestamps), dtype=float).reshape(-1, 1),
        timestamps=timestamps,
        burnin=10,
        refit_every=5,
        fit=_mean_fit,
        apply=_emit_parameter,
        n_features=1,
    )


def test_a_walk_in_time_order_is_accepted() -> None:
    out = _walk_over(pl.date_range(date(2020, 1, 1), date(2020, 2, 9), eager=True))
    assert out.shape == (40, 1)
    assert np.isnan(out[:10]).all()
    assert np.isfinite(out[10:]).all()


def test_an_unsorted_series_is_refused() -> None:
    # 中文说明
    # 把数据框的行打乱：每一行都还在，但“它之前的行”已失去时间上的意义。
    """A shuffled frame: the rows are all there, and 'the rows before it' means nothing."""
    days = pl.date_range(date(2020, 1, 1), date(2020, 2, 9), eager=True).to_numpy()
    shuffled = days.copy()
    shuffled[7], shuffled[8] = days[8], days[7]
    with pytest.raises(ValueError, match="do not strictly increase"):
        _walk_over(shuffled)


def test_two_entities_concatenated_are_refused() -> None:
    # 中文说明
    # 缺少 ``partition_by`` 导致的错误：一次调用中混入了两只证券的历史。
    """The failure a missing ``partition_by`` produces: one call, two securities' histories."""
    one = pl.date_range(date(2020, 1, 1), date(2020, 1, 20), eager=True).to_numpy()
    both = np.concatenate([one, one])
    with pytest.raises(ValueError, match="do not strictly increase"):
        _walk_over(both)


def test_a_repeated_timestamp_is_refused() -> None:
    # 中文说明
    # 如果调度器无法确定两行的先后顺序，它也无法在这两行之间划清拟合与输出的界线。
    """Two rows the schedule cannot order are two rows it cannot separate fit from emit on."""
    days = pl.date_range(date(2020, 1, 1), date(2020, 2, 9), eager=True).to_numpy()
    days[20] = days[19]
    with pytest.raises(ValueError, match="do not strictly increase"):
        _walk_over(days)


def test_a_time_axis_of_the_wrong_length_is_refused() -> None:
    with pytest.raises(ValueError, match="entries for a"):
        walk_forward_feature(
            np.arange(40, dtype=float).reshape(-1, 1),
            timestamps=np.arange(39),
            burnin=10,
            refit_every=5,
            fit=_mean_fit,
            apply=_emit_parameter,
            n_features=1,
        )


def test_the_guard_refuses_before_the_first_fit_runs() -> None:
    # 中文说明
    # 原子性：不进行任何估计，因此被拒绝的滚动计算不会留下部分状态。
    """Atomicity: nothing is estimated, so a refused walk leaves no partial state behind."""
    fitted: list[int] = []

    def recording_fit(X: np.ndarray) -> float:
        fitted.append(len(X))
        return _mean_fit(X)

    with pytest.raises(ValueError, match="do not strictly increase"):
        walk_forward_feature(
            np.arange(40, dtype=float).reshape(-1, 1),
            timestamps=np.arange(40)[::-1],
            burnin=10,
            refit_every=5,
            fit=recording_fit,
            apply=_emit_parameter,
            n_features=1,
        )
    assert fitted == []


def test_a_polars_series_and_a_numpy_array_are_read_the_same_way() -> None:
    days = pl.date_range(date(2020, 1, 1), date(2020, 2, 9), eager=True)
    np.testing.assert_allclose(_walk_over(days), _walk_over(days.to_numpy()), equal_nan=True)


def test_a_series_too_short_to_compare_is_accepted() -> None:
    # 中文说明
    # 只有一行时不可能发生乱序，对这一行执行滚动计算会得到空结果，不应报错。
    """One row cannot be out of order, and a walk over it is empty rather than an error."""
    out = walk_forward_feature(
        np.zeros((1, 1)),
        timestamps=np.array([date(2020, 1, 1)]),
        burnin=10,
        refit_every=5,
        fit=_mean_fit,
        apply=_emit_parameter,
        n_features=1,
    )
    assert np.isnan(out).all()


# ---------------------------------------------------------------------------
# ARIMA 滤波器
# ---------------------------------------------------------------------------
#
# `arima_one_step_forecast` 封装了一个 statsmodels 调用，使用在别处拟合的参数对序列进行滤波。这些测试直接验证公共层要保证的性质：为某一时间戳输出的值不能依赖该时刻或之后的任何行。它们还确认公共实现与笔记本原有实现等价，因此笔记本改用辅助函数后，各个取值都应保持不变。具体的调用写法并非检验目标。


def _arma_series(n: int = 240, seed: int = 0) -> np.ndarray:
    # 中文说明
    # 构造具有充分结构的 ARMA(1,1) 序列，以便 (1, 0, 1) 拟合能够收敛。
    """An ARMA(1,1) series with enough structure for a (1, 0, 1) fit to converge."""
    rng = np.random.default_rng(seed)
    eps = rng.standard_normal(n)
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = 0.6 * y[t - 1] + eps[t] + 0.3 * eps[t - 1]
    return y


def _arma_fit(y: np.ndarray, order: tuple[int, int, int] = (1, 0, 1)):
    from statsmodels.tsa.arima.model import ARIMA

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ARIMA(y, order=order).fit()


def test_the_arima_filter_returns_one_value_per_row_of_the_prefix() -> None:
    y = _arma_series()
    out = arima_one_step_forecast(_arma_fit(y[:120]), y[:200])
    assert out.shape == (200,)
    assert np.isfinite(out).all()


def test_deleting_later_observations_does_not_move_an_earlier_arima_forecast() -> None:
    # 中文说明
    # 直接检验因果性，而不能仅凭关键字的名字推断它成立。
    """The causality property, measured rather than taken from the keyword's name."""
    y = _arma_series()
    fitted = _arma_fit(y[:120])
    full = arima_one_step_forecast(fitted, y[:240])
    prefix = arima_one_step_forecast(fitted, y[:180])
    assert np.abs(full[:180] - prefix).max() < 1e-10


def test_the_arima_filter_matches_the_call_the_notebooks_made_by_hand() -> None:
    # 中文说明
    # 改用辅助函数后，每个值都必须保持不变，否则这次迁移就改变了模型。
    """Adopting the helper must not move a value, or the migration is a model change."""
    y = _arma_series()
    fitted = _arma_fit(y[:120])
    by_hand = np.asarray(fitted.apply(y[:200], refit=False).predict(start=0, end=199), dtype=float)
    assert np.array_equal(arima_one_step_forecast(fitted, y[:200]), by_hand)


def test_a_column_vector_and_a_flat_series_are_read_the_same_way() -> None:
    y = _arma_series()
    fitted = _arma_fit(y[:120])
    flat = arima_one_step_forecast(fitted, y[:200])
    column = arima_one_step_forecast(fitted, y[:200].reshape(-1, 1))
    assert np.array_equal(flat, column)


def test_a_multi_column_prefix_is_refused() -> None:
    y = _arma_series()
    fitted = _arma_fit(y[:120])
    with pytest.raises(ValueError, match="carries 2 columns"):
        arima_one_step_forecast(fitted, np.column_stack([y[:200], y[:200]]))


class _ReestimatingResult:
    # 中文说明
    # 这个结果对象的 ``apply`` 会重新估计参数，对应 ``refit=True`` 的行为。
    #
    # 人工构造这种情况：目前，statsmodels 在 ``refit=False`` 时不会重新估计参数，这项防护是为了应对将来默认行为改变的可能性。
    """A results object whose ``apply`` re-estimates, which is what ``refit=True`` does.

    Constructed rather than provoked: statsmodels does not re-estimate under
    ``refit=False`` today, and the guard exists for the day that default changes.
    """

    params = np.array([0.5, 0.2])

    def apply(self, endog, refit=False):  # noqa: ARG002 - mirrors the statsmodels signature
        other = _ReestimatingResult()
        other.params = np.array([0.9, 0.2])
        return other


def test_a_filter_that_re_estimated_is_refused() -> None:
    with pytest.raises(ValueError, match="re-estimated the model"):
        arima_one_step_forecast(_ReestimatingResult(), np.zeros(10))


def test_the_arima_filter_walks_forward_without_reading_its_future() -> None:
    # 中文说明
    # 通过测试框架做端到端检验：每块的值都来自更早的一次拟合。
    """End to end through the harness: every block's values come from an earlier fit."""
    y = _arma_series(n=300)
    values = walk_forward_feature(
        y.reshape(-1, 1),
        timestamps=np.arange(300),
        burnin=120,
        refit_every=60,
        fit=lambda train: _arma_fit(train[:, 0]),
        apply=lambda fitted, prefix: arima_one_step_forecast(fitted, prefix).reshape(-1, 1),
        n_features=1,
    )
    assert np.isnan(values[:120, 0]).all()
    assert np.isfinite(values[120:, 0]).all()

    shorter = walk_forward_feature(
        y[:240].reshape(-1, 1),
        timestamps=np.arange(240),
        burnin=120,
        refit_every=60,
        fit=lambda train: _arma_fit(train[:, 0]),
        apply=lambda fitted, prefix: arima_one_step_forecast(fitted, prefix).reshape(-1, 1),
        n_features=1,
    )
    assert np.allclose(values[:240, 0], shorter[:, 0], equal_nan=True)


# ---------------------------------------------------------------------------
# Wasserstein 状态估计器。
# ---------------------------------------------------------------------------


def test_lift_stream_advances_by_the_window_less_the_overlap() -> None:
    # 中文说明
    # 相邻窗口共享 `overlap` 个观测，末尾不完整的窗口予以丢弃。
    """Windows share `overlap` observations, and a trailing partial window is dropped."""
    returns = np.arange(100, dtype=float)
    lifted = lift_stream(returns, window_len=21, overlap=5)

    assert lifted.step == 16
    assert lifted.segments.shape[1] == 21
    assert np.array_equal(lifted.starts, np.arange(0, lifted.segments.shape[0] * 16, 16))
    assert np.array_equal(lifted.segments[0], returns[:21])
    assert np.array_equal(lifted.segments[1], returns[16:37])
    # 100 个观测容得下五个完整窗口，起点分别为 0、16、32、48 和 64。第六个窗口将从 80 开始，一直延伸至 101。
    assert lifted.segments.shape[0] == 5
    assert np.array_equal(lifted.sorted_segments, np.sort(lifted.segments, axis=1))


def test_the_wasserstein_distance_between_a_sample_and_its_shift_is_the_shift() -> None:
    # 中文说明
    # 等样本量的一维（1D）样本按秩匹配，因此若两者仅相差一次平移，运输距离就等于平移幅度。
    """Equal-sized 1D samples match by rank, so a pure translation costs exactly the shift."""
    rng = np.random.default_rng(0)
    a = np.sort(rng.normal(size=64))
    assert wasserstein_distance_1d(a, a) == pytest.approx(0.0)
    assert wasserstein_distance_1d(a, a + 0.25) == pytest.approx(0.25)
    assert wasserstein_distance_1d(a, a + 0.25, p=2.0) == pytest.approx(0.25)


def test_the_barycenter_is_taken_rank_by_rank() -> None:
    # 中文说明
    # 逐个秩计算，分别检验 ``p=1`` 取中位数、``p=2`` 取均值。
    #
    # 让成员之间的间距不对称，使两种结果不同：秩 0 的值为 0、10 和 50，中位数为 10，均值为 20。如果成员等距，那么即使某个实现始终取均值，也可能通过两项断言。
    """Rank by rank, and the median at ``p=1`` against the mean at ``p=2``.

    The members are spaced asymmetrically so the two disagree: rank 0 draws from 0, 10 and
    50, whose median is 10 and whose mean is 20. Evenly spaced members would let an
    implementation that always took the mean pass both assertions.
    """
    members = np.array([[0.0, 1.0, 2.0], [10.0, 11.0, 12.0], [50.0, 51.0, 52.0]])
    assert np.array_equal(wasserstein_barycenter_1d(members, p=1.0), [10.0, 11.0, 12.0])
    assert np.array_equal(wasserstein_barycenter_1d(members, p=2.0), [20.0, 21.0, 22.0])
    # 输出分布的每个原子都取自各成员的同一个秩，因此结果仍是一个分布。如果把这九个数混在一起取均值，则只有一个数 21.0。
    assert wasserstein_barycenter_1d(members, p=2.0)[0] != pytest.approx(members.mean())


def test_a_restart_is_scored_against_the_centroids_it_returns() -> None:
    # 中文说明
    # 每次重启用于计算得分的簇分配过程，应在最后一次更新质心之后执行。
    #
    # 过去的次序正好相反：循环根据最后一轮开始时分配出的 `dists` 和 `labels` 评分，返回的质心却是这一轮随后更新得到的。若某次重启正常收敛，这没有影响，因为退出时的更新使质心移动的距离小于 `atol`。但如果因 `max_iter` 停止，标签仍对应未被返回的旧质心，簇内离差也描述同一组旧质心，结果可能选错最佳重启。
    #
    # 设置 `max_iter=1` 会让每次重启都以这种方式停止。再提供一团没有明显结构的数据，每次更新都可改变分组，避免分组立即稳定。在旧实现中，这些标签与最终返回的质心并不一致。
    """The assignment pass that scores a restart runs after its last centroid update.

    It used to run before: the loop scored `dists` and `labels` from the pass at the top of
    the final iteration, while the centroids returned were the ones that iteration went on to
    produce. A restart that converged was unaffected, because the update it broke on moved the
    centroids by less than `atol` - but one that stopped on `max_iter` returned labels that
    were the nearest centroids of a set it did not return, and an inertia describing that same
    stale set, so the wrong restart could win.

    `max_iter=1` makes every restart stop that way, and one unstructured blob makes the
    partition move on every update rather than settling immediately. Under the previous
    implementation these labels disagree with the returned centroids.
    """
    rng = np.random.default_rng(0)
    segments = np.sort(rng.normal(size=(40, 12)), axis=1)

    labels, centroids = fit_wasserstein_kmeans(
        segments, n_clusters=2, max_iter=1, n_init=3, random_state=1
    )
    nearest = np.stack(
        [wasserstein_distance_1d(segments, centroids[k][None, :]) for k in range(2)], axis=1
    ).argmin(axis=1)

    assert np.array_equal(labels, nearest)


def test_wasserstein_kmeans_separates_two_distributions_and_is_reproducible() -> None:
    # 中文说明
    # 两团间隔明显的数据应被划为两簇，使用同一随机种子时结果也应相同。
    """Two well-separated blobs come back as two clusters, identically on the same seed."""
    # 两团数据的均值相同，正如该特征所声称的，它依据离散程度而非水平加以区分。这里有意把离散程度拉开，因为差距较小时归类确实会有歧义：当两者取 0.5 和 4.0 时，从较分散的一团中曾抽到一组十六个观测，波动甚至小于平稳的那一组，因而被划入平稳簇。就那个窗口本身而言，估计器的判断是正确的。
    rng = np.random.default_rng(7)
    calm = rng.normal(0.0, 0.2, size=(30, 16))
    turbulent = rng.normal(0.0, 10.0, size=(30, 16))
    segments = np.sort(np.concatenate([calm, turbulent]), axis=1)

    labels, centroids = fit_wasserstein_kmeans(segments, n_clusters=2, random_state=42)

    assert centroids.shape == (2, 16)
    assert len(np.unique(labels[:30])) == 1
    assert len(np.unique(labels[30:])) == 1
    assert labels[0] != labels[30]

    again, again_centroids = fit_wasserstein_kmeans(segments, n_clusters=2, random_state=42)
    assert np.array_equal(labels, again)
    assert np.array_equal(centroids, again_centroids)
