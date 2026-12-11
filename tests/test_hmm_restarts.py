# 中文说明
# `fit_hmm_restarts` 封装了三个案例研究各自写过的同一个循环。
#
# 关键在于，采用这个函数后，各案例的数值结果都不能改变。目前有两个案例研究
# 使用标准基础函数：`cme_futures` 只拟合一次，`etfs`
# 则在自己的 `range(N_RESTARTS)` 循环中调用它。两者的结果都必须与原来逐字节一致，
# 否则这次整合反而需要重新生成结果，而这正是整合原本要避免的。
#
# 这些测试直接重现了笔记本中的两种调用方式，而非仅仅描述它们。这样，笔记本一旦改变调用方式，
# 测试就会在这里失败，差异不会悄然出现。
"""`fit_hmm_restarts` is the loop three case studies each wrote for themselves.

The property that matters is that adopting it does not move anybody's numbers. Two case
studies are on the canonical primitive today - `cme_futures` with a single fit and `etfs`
with its own `range(N_RESTARTS)` loop around it - and both must land byte-identical, or the
consolidation costs a regeneration it was supposed to avoid.

These reconstruct the two call shapes from the notebooks rather than describing them, so a
notebook that changes shape fails here instead of silently diverging.
"""

import numpy as np
import pytest

from case_studies.utils.temporal import HmmFit, fit_hmm_kmeans_init, fit_hmm_restarts


@pytest.fixture(scope="module")
def observations() -> np.ndarray:
    # 中文说明
    # 数据有两列，包含两个相互重叠的市场状态。所有使用 HMM 的调用方传入的都是这种形式的数据。
    #
    # 这里有意让两个状态重叠。如果两者泾渭分明，k-means 的每种划分
    # 都会落入同一吸引域，每次重启都会找到同一个最优解，
    # 重启测试即使没有真正检验重启的作用也会通过。
    """Two columns and two overlapping regimes, which is the shape every HMM user feeds it.

    Overlapping rather than well separated on purpose: with clean separation every k-means
    partition lands in the same basin, every restart finds the same optimum, and a test
    over restarts would pass without exercising them.
    """
    rng = np.random.default_rng(11)
    calm = np.column_stack([rng.normal(0.0004, 0.008, 900), rng.normal(0.011, 0.004, 900)])
    stress = np.column_stack([rng.normal(-0.0012, 0.019, 500), rng.normal(0.024, 0.009, 500)])
    return np.vstack([calm, stress])


def _etfs_loop(X: np.ndarray, n_states: int, n_restarts: int):
    # 中文说明
    # 仅保留 `etfs/04_model_based_features.py::fit_regime_model` 的模型选择规则。
    """`etfs/04_model_based_features.py::fit_regime_model`, reduced to its selection rule."""
    best, best_ll = None, -np.inf
    for seed in range(n_restarts):
        candidate = fit_hmm_kmeans_init(X, n_states=n_states, random_state=seed)
        ll = float(candidate.score(X))
        if ll > best_ll:
            best, best_ll = candidate, ll
    return best, best_ll


def _same_model(a, b) -> bool:
    return (
        np.array_equal(a.transmat_, b.transmat_)
        and np.array_equal(a.means_, b.means_)
        and np.array_equal(a.covars_, b.covars_)
        and np.array_equal(a.startprob_, b.startprob_)
    )


def test_one_restart_is_the_single_fit_cme_makes(observations):
    # 中文说明
    # `cme_futures/04:1405` 使用固定的随机种子调用一次基础函数。
    """`cme_futures/04:1405` calls the primitive once at a fixed seed."""
    assert _same_model(
        fit_hmm_kmeans_init(observations, n_states=2, random_state=42),
        fit_hmm_restarts(observations, n_states=2, random_state=42, n_restarts=1).model,
    )


@pytest.mark.parametrize("n_restarts", [2, 4])
def test_the_wrapper_reproduces_the_loop_etfs_wrote(observations, n_restarts):
    # 中文说明
    # `etfs/04:555-566` 遍历 `range(N_RESTARTS)`，保留似然值最高的模型。
    """`etfs/04:555-566` loops `range(N_RESTARTS)` and keeps the highest likelihood."""
    expected, expected_ll = _etfs_loop(observations, 2, n_restarts)
    got = fit_hmm_restarts(observations, n_states=2, random_state=0, n_restarts=n_restarts)
    assert _same_model(expected, got.model)
    assert got.log_likelihood == expected_ll


def test_restarts_explore_rather_than_repeat(observations):
    # 中文说明
    # 如果一次重启收敛到与上次相同的解，这次重启就没有带来任何收益。
    #
    # 在 etfs 自己的 SPY 面板数据上实测，十次重启得到十个不同的对数似然值，
    # 说明在真实的双列数据上，用 k-means 初始化并不会让搜索总是收敛到同一个解。如果有一天
    # 只得到一个值，重启次数这个参数就失去了作用，设置十次重启的案例研究
    # 就等于为一次拟合付出了十倍的计算代价。
    """A restart that lands where the last one did is a restart that bought nothing.

    Measured on etfs' own SPY panel, ten restarts give ten distinct log-likelihoods, so
    the k-means start does not collapse the search on real two-column data. If this ever
    reduces to one value the parameter has become a no-op and the case studies declaring
    ten are paying ten times over for one fit.
    """
    seen = {
        round(
            fit_hmm_restarts(observations, n_states=2, random_state=s, n_restarts=1).log_likelihood,
            9,
        )
        for s in range(6)
    }
    assert len(seen) > 1


class _Monitor:
    def __init__(self, history):
        self.history = history


class _StubModel:
    # 中文说明
    # 这个模型替身只提供拒绝规则所需的拟合模型接口，拟合历史可由测试控制。
    #
    # 对这些测试能生成的任何数据，实际拟合的最后一步都会使对数似然上升。用六个种子实测，
    # 最后一步的增量为 +1.8e-03 至 +9.7e-03，因此，调用 `fit_hmm_kmeans_init` 的测试
    # 根本无法进入拒绝分支。对实际拟合结果断言 `n_rejected >= 0`，
    # 这样的测试没有检验作用：无论是否实现了拒绝规则，它都会通过。
    """Enough of a fitted model for the rejection rule, with a history it controls.

    Real fits on any data these tests can generate all end uphill - measured, six seeds,
    final deltas +1.8e-03 to +9.7e-03 - so a test driving `fit_hmm_kmeans_init` cannot
    reach the rejection branch at all. Asserting `n_rejected >= 0` against real fits is
    the vacuous version of this test: it passes whether or not the rule is implemented.
    """

    def __init__(self, history, score):
        self.monitor_ = _Monitor(history)
        self._score = score

    def score(self, X):  # noqa: ARG002 - signature is the library's
        return self._score


def test_a_downhill_final_step_is_rejected_when_asked(monkeypatch, observations):
    # 中文说明
    # 如果某次重启的最后一个 EM 步骤使似然值下降，就丢弃这次结果，并将其计入拒绝次数。
    """A restart whose last EM step lowered the likelihood is discarded and counted."""
    histories = [
        [-1000.0, -900.0, -905.0],  # 以 900 为基准，最后一步下降了 5 nats
        [-1000.0, -900.0, -899.0],  # 最后一步上升
    ]
    calls = iter(histories)
    monkeypatch.setattr(
        "case_studies.utils.temporal.fit_hmm_kmeans_init",
        lambda X, **kw: _StubModel(next(calls), score=-899.0),
    )
    result = fit_hmm_restarts(observations, n_states=2, n_restarts=2, reject_unstable_rel_tol=1e-3)
    assert isinstance(result, HmmFit)
    assert result.n_rejected == 1, "the downhill restart was kept"
    assert result.n_failed == 0
    assert result.model.monitor_.history == histories[1]


def test_the_rejection_rule_is_off_by_default(monkeypatch, observations):
    # 中文说明
    # 如果默认设置改变了现有调用方的数值结果，就等于以默认设置之名迁移了调用方。
    # 因此，除非 `cme_futures` 和 `etfs` 主动启用拒绝规则，否则它们会保留每次重启的结果。
    """A default that moves existing callers' values is a migration wearing a default's
    name, so `cme_futures` and `etfs` keep every restart until they ask not to."""
    monkeypatch.setattr(
        "case_studies.utils.temporal.fit_hmm_kmeans_init",
        lambda X, **kw: _StubModel([-1000.0, -900.0, -905.0], score=-905.0),
    )
    result = fit_hmm_restarts(observations, n_states=2, n_restarts=2)
    assert result.n_rejected == 0


def test_nothing_surviving_names_which_way_it_failed(observations):
    # 中文说明
    # 拟合失败和拟合结果被拒绝需要不同的修复方法，因此错误消息会区分这两种情况。
    """Failed and rejected call for different fixes, so the message separates them."""
    with pytest.raises(RuntimeError, match="raised"):
        fit_hmm_restarts(observations[:1], n_states=2, random_state=0, n_restarts=2)


def test_a_restart_count_below_one_is_refused(observations):
    with pytest.raises(ValueError, match="at least 1"):
        fit_hmm_restarts(observations, n_states=2, n_restarts=0)
