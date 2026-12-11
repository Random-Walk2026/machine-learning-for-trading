# 中文说明
# 第 04 阶段的 ``04_model_based_features`` 笔记本共用的已拟合模型辅助函数。
#
# 基于模型的特征由参数决定，参数又是用行情柱估计的，因此估计窗口也是特征信息集的一部分。由此产生了两个各笔记本共通的问题：怎样在一个折内沿时间向前推断而不读取未来，以及怎样排列拟合得到的状态，使同一个状态编号在不同折中含义一致。
#
# 此前每本需要这些功能的笔记本都复制了一份实现。单是前向递推就有六份几乎逐字相同的代码，每份都调用了 ``hmmlearn`` 的私有方法，却只有三份注明这一点。如果上游改名，六处都会失效，其中仅一半有说明可查。
#
# 这里的辅助函数都复现了笔记本原来就有的行为。``tests/test_temporal.py`` 将笔记本的原实现与这些函数并行对照，断言结果完全一致，以此锁定行为。
"""Fitted-model helpers shared by the stage-04 ``04_model_based_features`` notebooks.

A model-based feature is a function of parameters estimated from bars, so the estimation
window is part of the feature's information set. That makes two things shared rather than
per-notebook: how inference is run forward over a fold without reading the future, and how
the fitted states are put in an order that means the same thing from one fold to the next.

Both were copied into every notebook that needed them. The forward recursion in particular
existed in six near-verbatim copies, each calling a private ``hmmlearn`` method, and only
three of the six said so - an upstream rename would have broken all six and been documented
at half of them.

Nothing here is a new behaviour. Each helper reproduces what the notebooks already ran, and
``tests/test_temporal.py`` pins that by running the notebook implementations beside these
and asserting the results are identical.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import polars as pl
from hmmlearn.hmm import GaussianHMM
from scipy.signal import lfilter
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from case_studies.utils.artifact_digest import write_artifact

__all__ = [
    "HmmFit",
    "LiftedStream",
    "arima_one_step_forecast",
    "chain_worker_pool",
    "filtered_state_probs",
    "fit_hmm_kmeans_init",
    "fit_hmm_restarts",
    "fit_wasserstein_kmeans",
    "fold_feature_geometry",
    "garch11_conditional_volatility",
    "lift_stream",
    "refit_boundaries",
    "relabel_states",
    "sort_states_by_mean",
    "sort_states_by_variance",
    "walk_forward_feature",
    "wasserstein_barycenter_1d",
    "wasserstein_distance_1d",
    "write_model_based",
]

# 防止对零转移概率或零初始概率取对数。这个下限足够小，不会改变拟合概率，又足以使 log() 保持有限。
_LOG_FLOOR = 1e-300


@contextmanager
def chain_worker_pool(n_threads: int):
    # 中文说明
    # 设置采样链工作进程的 BLAS 和 OpenMP 线程池大小，调用进程保留自己的配置。
    #
    # ``pm.sample(cores=...)`` 通过 multiprocessing 的 forkserver 为每条链启动独立进程。子进程使用全新的解释器，自行导入 numpy 和 scipy，导入时读取这些环境变量来确定线程池大小。只有设置环境变量才能影响子进程；``threadpoolctl`` 只能重新配置调用方解释器中已经加载的线程池，而工作进程另有解释器。在 sp500_options 的随机波动率（SV）拟合上实测，整棵进程树的线程峰值为：不作设置时 113，在采样器外围用 ``threadpool_limits`` 时 115，使用本函数时 41。
    #
    # forkserver 在首次并行采样时启动，因此必须在那之前设置变量，之后即可安全恢复。届时 forkserver 已经存在，后续采样会复用它。本进程自己的线程池照旧，笔记本拟合其他模型时也沿用原来的线程设置。
    #
    # 线程池大小不会改变采样结果。使用相同数据和种子，设 2,000 次抽样、2,000 次调参迭代及 4 条链，上述各方案返回的 ``sigma_eta`` 数组都逐位相同。因此这只是运行时设置，不计入任何结果标识。相比之下，``case_studies/utils/causal.py`` 中的 ``DML_THREAD_LIMIT`` 会写入解析后的规格，因为那里的归约次序确实会改变估计值。
    """Size the BLAS and OpenMP pools of sampler chain workers, leaving this process alone.

    ``pm.sample(cores=...)`` runs each chain in its own process, started through
    multiprocessing's forkserver. Those children are fresh interpreters: they import numpy
    and scipy themselves, so they size their pools from these variables at import. Setting
    the variables is the only thing that reaches them - ``threadpoolctl`` reconfigures pools
    already loaded in the calling interpreter, and the workers are not in it. Measured on an
    sp500_options SV fit, peak threads across the process tree: 113 with nothing set, 115
    with ``threadpool_limits`` around the sampler, 41 with this.

    The forkserver starts at the first parallel sample, which is why the variables have to be
    set before it and why restoring them afterwards is safe: by then it exists, and later
    samples reuse it. This process's own pools are untouched, so whatever else the notebook
    fits keeps the threading it had.

    The pool size does not change the draws. Same data and seed at 2,000 draws, 2,000 tune
    and 4 chains, every variant above returns a ``sigma_eta`` array equal bit for bit, so this
    is a runtime setting and stays out of any identity. Contrast ``DML_THREAD_LIMIT`` in
    ``case_studies/utils/causal.py``, which is recorded in the resolved specification because
    there the reduction order does move the estimate.
    """
    if n_threads < 1:
        raise ValueError("chain_worker_pool needs at least one thread per worker")
    names = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    previous = {name: os.environ.get(name) for name in names}
    os.environ.update(dict.fromkeys(names, str(n_threads)))
    try:
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def filtered_state_probs(model: GaussianHMM, X: np.ndarray) -> np.ndarray:
    # 中文说明
    # 通过前向递推计算滤波状态概率 :math:`P(z_t \mid x_{1:t})`。
    #
    # ``hmmlearn`` 的 ``predict_proba`` 返回*平滑*后验概率 :math:`P(z_t \mid x_{1:T})`，它以整个序列为条件，其中包括 :math:`t` 之后的观测。将它用作特征会引入前视偏差，因为后续数据到来时，:math:`t` 时刻的值会改变。前向递推只以过去和当前的观测为条件，这些正是生产环境在计算特征时可以获得的信息。
    #
    # ``model._compute_log_likelihood`` 是 ``hmmlearn`` 的**私有**接口（截至 0.3.x 仍然存在），也是本模块中唯一易受版本变更影响的调用。原先分散在六处的调用现在集中在这里一处。
    #
    # 该方法以形状为 ``(n_samples, n_components)`` 的数组返回各状态的发射对数密度 :math:`\log p(x_t \mid z_t = k)`。如果未来版本移除该方法，现有公共方法都无法返回这个量。``score_samples`` 返回序列对数似然和*平滑*后验概率，``predict_proba`` 只返回平滑后验概率，两者都没有给出发射项。替代方法是直接计算各个拟合高斯分布的对数密度，其中第 ``k`` 列为 ``scipy.stats.multivariate_normal(model.means_[k], model.covars_[k]).logpdf(X)``。
    #
    # 参数
    # ----------
    # model
    #     已拟合的 ``GaussianHMM``。
    # X
    #     按时间顺序排列的观测，形状为 ``(n_samples, n_features)``。
    #
    # 返回值
    # -------
    # ndarray
    #     形状为 ``(n_samples, n_components)``，每行之和为一。
    r"""Filtered state probabilities :math:`P(z_t \mid x_{1:t})`, by forward recursion.

    ``hmmlearn``'s ``predict_proba`` returns the *smoothed* posterior
    :math:`P(z_t \mid x_{1:T})`, which conditions on the whole sequence including
    observations after :math:`t`. Used as a feature that is look-ahead: the value at
    :math:`t` moves when data arrives later. The forward pass conditions on the past and
    the present only, which is what a feature computed in production can know.

    ``model._compute_log_likelihood`` is a **private** ``hmmlearn`` API (present through
    0.3.x) and is the one version-fragile call in this module. It is here, once, rather
    than at six call sites.

    What it returns is the per-state emission log-density,
    :math:`\log p(x_t \mid z_t = k)`, as an ``(n_samples, n_components)`` array. If a
    future release removes it, there is no public method that returns that:
    ``score_samples`` gives the sequence log-likelihood and the *smoothed* posterior, and
    ``predict_proba`` gives the smoothed posterior alone - neither is the emission term.
    The replacement is to evaluate the fitted Gaussians directly, column ``k`` being
    ``scipy.stats.multivariate_normal(model.means_[k], model.covars_[k]).logpdf(X)``.

    Parameters
    ----------
    model
        A fitted ``GaussianHMM``.
    X
        Observations, shape ``(n_samples, n_features)``, in time order.

    Returns
    -------
    ndarray
        Shape ``(n_samples, n_components)``, each row summing to one.
    """
    framelogprob = model._compute_log_likelihood(X)
    n_samples = X.shape[0]
    n_components = model.n_components

    log_startprob = np.log(model.startprob_ + _LOG_FLOOR)
    log_transmat = np.log(model.transmat_ + _LOG_FLOOR)

    # 在对数域内累积。在线性域中，联合概率 P(z_t, x_{1:t}) 到几百个观测就会下溢至零，而这里的序列长达几千个观测。
    fwdlattice = np.zeros((n_samples, n_components))
    fwdlattice[0] = log_startprob + framelogprob[0]
    for t in range(1, n_samples):
        for j in range(n_components):
            fwdlattice[t, j] = framelogprob[t, j] + np.logaddexp.reduce(
                fwdlattice[t - 1] + log_transmat[:, j]
            )

    log_normalizer = np.logaddexp.reduce(fwdlattice, axis=1, keepdims=True)
    return np.exp(fwdlattice - log_normalizer)


def garch11_conditional_volatility(
    returns: np.ndarray,
    *,
    mu: float,
    omega: float,
    alpha: float,
    beta: float,
    backcast: float,
    gamma: float = 0.0,
    bounds: tuple[float, float] | None = None,
) -> np.ndarray:
    # 中文说明
    # 计算 GARCH(1,1) 或 GJR-GARCH(1,1,1) 的条件标准差，使已算出的值不随后续数据而改变。
    #
    # 递推式为 :math:`\sigma^2_t = \omega + (\alpha + \gamma \mathbb{1}[\epsilon_{t-1} < 0])
    # \epsilon_{t-1}^2 + \beta \sigma^2_{t-1}`，其中 :math:`\epsilon_t = r_t - \mu`。每个输入观测对应一个值，单位与*收益率*相同。``gamma=0`` 对应对称模型。``arch`` 在 ``o=1`` 时拟合非对称项，这里拟合波动率模型的四个案例中有三个拟合了这一项。
    #
    # **为什么要专门实现这个函数，而没有直接调用 ``arch_model(...).fix(params)``。** 按前向滚动计划重新拟合时，递推从序列起点运行到当前输出区块的末尾，最终只保留该区块自身的行。只有当 :math:`t` 时刻的值仅取决于传入数组中截至 :math:`t` 的观测时，这个过程才满足因果约束。``arch`` 的结果对象不满足这一条件，原因就在 ``ARCHModel.fix`` 计算残差的那一行：
    #
    # .. code-block:: python
    #
    #     resids = self.resids(self.starting_values())   # NOT the parameters you fixed
    #     backcast = v.backcast(resids)
    #     var_bounds = v.variance_bounds(resids)
    #
    # 初值和上下界均取自残差，而计算残差时用的是根据传入数组**估计**的均值。因此，在 ``mean="Constant"`` 下，延长样本会改变均值，进而改变回溯初值以及仍受该初值影响的每个结果。以下对照 ``arch==8.0.0`` 的实现，用 2,000 个含方差突变的观测和同一组固定参数，比较仅取前 1,500 个观测与使用完整样本时的结果：
    #
    # ================================  ==========================================================
    # ``mean="Constant"``               样本均值从 0.03496 变为 0.03007，回溯初值从 0.57714 变为
    #                                   0.57637。**1,500 个共有行中有 128 行发生变化**，最大变幅为
    #                                   0.064%，差异在开头最大，随后衰减至零。
    # ``mean="Zero"``                   无需估计均值，残差就是收益率，初值保持不变，结果**逐位一致**。
    # ================================  ==========================================================
    #
    # 这并不能保证 ``mean="Zero"`` 安全。``variance_bounds`` 对每一行施加两个由全样本决定的界限，下界为 ``np.var(resids) / 1e8``，上界为 ``1e7 * (1 + max(resids**2))``。无论怎样设定均值，这两个界限都会随样本而变。上下界相差六个数量级，只有方差触及其中之一时，界限才会影响输出值，而退化拟合恰好会触界。取 :math:`\omega=10^{-8}, \alpha=0.02, \gamma=-0.30,
    # \beta=0.90` 时，下跌日反而会*降低*方差，而 ``arch`` 会照常返回这组参数。此时递推值停在下界，**1,500 个共有行中有 1,498 行发生变化，最大变幅达 64%**。这是因为 500 个观测之后才出现的冲击抬高了 ``np.var(resids)``，连带抬高了此前每一行的下界。
    #
    # 因此，只要均值是估计出来的，结果就依赖未来数据。均值固定为零时，这种依赖恰好出现在结果被静默截断的拟合中。本函数改由调用方提供初值和上下界。未提供界限时，如果递推产生无效方差，函数便抛出异常，以免将退化结果写入输出。
    #
    # **每个参数都必须来自区块开始之前。** *backcast* 将递推初值设为 :math:`\omega + (\alpha + \gamma/2 + \beta) \cdot \mathrm{backcast}`，其中 :math:`\gamma` 减半，表示冲击对称时非对称项的贡献。可以传入估计窗口内残差平方的均值，也可以使用 ``arch`` 自带的 ``result.model.volatility.backcast(training_residuals)``。若给定 *bounds*，函数就会像 ``arch`` 内部那样，在每一步将 :math:`\sigma^2` 限制在上下界之内。应对训练残差调用 ``result.model.volatility.variance_bounds`` 来求取界限。本函数不检查这两项的来源，因为传入的数组延伸到区块末尾，仅凭该数组算出的任何结果，都无法区分仅使用区块前数据的初值与使用了区块自身数据的初值。
    #
    # **为什么不用参数隐含的初值。** :math:`\omega/(1-\alpha-\gamma/2-\beta)` 是系数隐含的长期方差，完全不依赖观测。在进行以下实测之前，本函数一直使用它作为初值。在从 ``sp500_equity_option_analytics`` 抽取的 25 只证券上拟合 GJR-GARCH 时，发现了两类初值问题，单一检查无法同时覆盖。两次拟合得到单整过程，持续性为 1.0000，此时该比值为无穷大，截断后的初值为 :math:`\omega \times 10^6`，而 :math:`\beta=1` 意味着初值的影响永不衰减，输出行上的误差达 56 倍。第三次拟合在数值上平稳，持续性为 0.9953，但 :math:`\omega = 1.6 \times 10^{-8}`，因此隐含初值仅为 :math:`3.4 \times 10^{-6}`，而数据支持的值为 2.283。递推至第 495 个观测时，方差变为负数。无论怎样设置持续性阈值，都发现不了第二类问题。只要初值受估计窗口内的数据约束，无论优化器返回什么结果，都不会出现上述两种初值问题。
    #
    # 未提供 *bounds* 时，递推对 :math:`\sigma^2` 是线性的，可用 ``scipy.signal.lfilter`` 计算，免去 Python 循环。每个实体的每个区块都要运行一次，每本笔记本要对含数千个观测的序列运行数万次。截断会使递推变成非线性，因此给定 *bounds* 时需要使用 Python 循环。
    #
    # :raises ValueError: 未提供 *bounds* 且递推结果不再是有限正实数时抛出。``arch`` 可能照常返回 :math:`\alpha + \gamma < 0`，使下跌日的冲击系数为负。方差随之跌破零，``sqrt`` 会得到 ``nan``。``nan`` 不能作为特征值写入产物。传入 *bounds* 可防止方差跌破零。
    r"""GARCH(1,1) or GJR-GARCH(1,1,1) conditional standard deviation, computed so a value
    cannot move later.

    :math:`\sigma^2_t = \omega + (\alpha + \gamma \mathbb{1}[\epsilon_{t-1} < 0])
    \epsilon_{t-1}^2 + \beta \sigma^2_{t-1}`, with :math:`\epsilon_t = r_t - \mu`. One value
    per input observation, in the units of *returns*. ``gamma=0`` is the symmetric model; the
    asymmetry term is what ``arch`` fits under ``o=1``, and three of the four case studies that
    fit a volatility model here fit it.

    **Why this exists rather than ``arch_model(...).fix(params)``.** Under a walk-forward refit
    schedule the recursion is run over a prefix of the series that ends at the end of the block
    being emitted, and only the block's own rows are kept. That is causal only if a value at
    :math:`t` is a function of observations up to :math:`t` and of nothing else in the array it
    was handed. ``arch``'s result object is not, and the reason is one line of ``ARCHModel.fix``:

    .. code-block:: python

        resids = self.resids(self.starting_values())   # NOT the parameters you fixed
        backcast = v.backcast(resids)
        var_bounds = v.variance_bounds(resids)

    The seed and the bounds are derived from residuals taken at the **estimated** mean of
    whatever array was handed in, so under ``mean="Constant"`` extending the sample moves that
    mean, moves the backcast, and moves every value the seed still reaches. Read against
    ``arch==8.0.0``; measured here on 2,000 observations with a variance break, one fixed
    parameter vector, prefix of 1,500 against the full sample:

    ================================  ==========================================================
    ``mean="Constant"``               sample mean 0.03496 -> 0.03007, backcast 0.57714 ->
                                      0.57637. **128 of the 1,500 shared rows move**, by up to
                                      0.064%, largest at the start and decaying to zero.
    ``mean="Zero"``                   nothing is estimated, so the residuals are the returns and
                                      the seed does not move: **bit-identical**.
    ================================  ==========================================================

    ``mean="Zero"`` is not therefore safe. ``variance_bounds`` clamps every row with two
    whole-sample quantities - ``np.var(resids) / 1e8`` below and ``1e7 * (1 + max(resids**2))``
    above - and those move whatever the mean specification is. They are six orders of magnitude
    apart, so they change an emitted value only when the variance actually reaches one, which is
    what a degenerate fit does. With :math:`\omega=10^{-8}, \alpha=0.02, \gamma=-0.30,
    \beta=0.90` - a shape ``arch`` returns without complaint, where a down day *reduces* the
    variance - the recursion sits on the lower clamp and **1,498 of the 1,500 shared rows move,
    by up to 64%**, because a shock 500 observations later raised ``np.var(resids)`` and with it
    the clamp under every earlier row.

    So the dependence on the future is unconditional under an estimated mean, and under a zero
    mean it opens exactly on the fits that were also being silently clipped. This function takes
    the seed and the bounds from the caller instead, and raises on the degenerate case rather
    than emitting a clipped number for it.

    **Every argument must come from before the block.** *backcast* seeds the recursion as
    :math:`\omega + (\alpha + \gamma/2 + \beta) \cdot \mathrm{backcast}`, where the halved
    :math:`\gamma` is the asymmetry's contribution under symmetric shocks; pass the mean squared
    residual of the estimation window, or ``arch``'s own
    ``result.model.volatility.backcast(training_residuals)``. *bounds*, when given, clips
    :math:`\sigma^2` at every step as ``arch`` does internally; derive it from
    ``result.model.volatility.variance_bounds`` over the training residuals. Neither is checked
    here, because the array handed in reaches the end of the block and nothing computed from it
    could tell a legitimate seed from one that read the block's own rows.

    **Why there is no parameter-implied seed.** :math:`\omega/(1-\alpha-\gamma/2-\beta)` is
    the long-run variance the coefficients imply, is a function of no observation at all, and was
    the seed here until it was measured. Fitting GJR-GARCH on 25 sampled
    ``sp500_equity_option_analytics`` securities broke it twice, in ways a single guard does not
    cover. Two fits came out integrated at persistence 1.0000, where the ratio is infinite, any
    clamp makes it :math:`\omega \times 10^6`, and :math:`\beta=1` means the seed's influence
    never decays - 56x errors at emitted rows. A third was numerically stationary at persistence
    0.9953 but had :math:`\omega = 1.6 \times 10^{-8}`, so the implied seed was
    :math:`3.4 \times 10^{-6}` against a data-supported 2.283, and the recursion reached negative
    variance 495 observations in. The second case is invisible to any threshold on persistence.
    A seed bounded by the estimation window cannot do either, whatever the optimizer returns.

    Without *bounds* the recurrence is linear in :math:`\sigma^2` and is evaluated with
    ``scipy.signal.lfilter`` rather than a Python loop: this runs once per block per entity, tens
    of thousands of times per notebook, over series of thousands of observations. Clipping makes
    it nonlinear, so *bounds* costs a Python loop.

    :raises ValueError: if the recursion leaves the positive reals. ``arch`` will return
        :math:`\alpha + \gamma < 0`, a negative shock coefficient on down days, without
        complaint; the variance then falls through zero and ``sqrt`` yields ``nan``. A ``nan`` is
        not a feature value and must not reach an artifact. Passing *bounds* prevents it.
    """
    resid = np.asarray(returns, dtype=float) - mu
    if resid.size == 0:
        return np.empty(0, dtype=float)

    persistence = alpha + 0.5 * gamma + beta
    driver = np.empty(resid.size, dtype=float)
    driver[0] = omega + persistence * float(backcast)
    driver[1:] = omega + (alpha + gamma * (resid[:-1] < 0.0)) * resid[:-1] ** 2

    if bounds is None:
        # y[0] = driver[0]; y[t] = driver[t] + beta * y[t-1]，即用 C 实现的上述递推式。
        # 符号指示变量已经包含在驱动项中，因此 sigma^2 的递推仍然是常系数线性递推。
        variance = lfilter([1.0], [1.0, -beta], driver)
        if not np.all(np.isfinite(variance)) or np.any(variance <= 0.0):
            first = int(np.argmax(~(np.isfinite(variance) & (variance > 0.0))))
            raise ValueError(
                f"the variance recursion left the positive reals at observation {first} of "
                f"{variance.size}: alpha + gamma is {alpha + gamma:.6g}, so a negative return "
                "reduces the variance rather than raising it. Pass bounds= to clip, or reject "
                "the fit."
            )
    else:
        low, high = float(bounds[0]), float(bounds[1])
        variance = np.empty(resid.size, dtype=float)
        variance[0] = min(max(driver[0], low), high)
        for t in range(1, resid.size):
            variance[t] = min(max(driver[t] + beta * variance[t - 1], low), high)

    return np.sqrt(variance)


def arima_one_step_forecast(fitted: Any, y_prefix: np.ndarray) -> np.ndarray:
    # 中文说明
    # 用较早区块拟合的参数，对 *y_prefix* 的各行逐一作单步超前预测。
    #
    # 这是 :func:`garch11_conditional_volatility` 在 ARIMA 中的对应函数，两者存在的原因正好相反。``arch`` 在固定参数下对序列滤波时，总会从传入的数组重新计算回溯初值和方差界限，所以上面必须自行实现递推。``statsmodels`` 已经提供了所需接口：``ARIMAResults.apply(endog, refit=False)`` 会在新数据上重新运行卡尔曼滤波器，并保留原拟合系数。因此这里共享的是正确的调用方式和用于验证调用效果的检查，无需重写滤波器。
    #
    # 两种看似相近的调用都会出错，而检查输出数据框的断言发现不了这些错误。``apply(endog, refit=True)`` 会在传入数组上重新估计，对滚动特征而言，相当于每个输出值都用其自身所在区块拟合过。``forecast(h)`` 则从数据末尾继续向未来预测：对有 *n* 行的前缀，它只返回未来的 *h* 个值，与前缀中的行完全错位。项目锁定的 ``statsmodels`` 0.14.6 默认采用安全的 ``refit=False``。本段旧版曾把这个默认值写反；真正需要关注的原因在下一段。
    #
    # 比较参数有实际作用。若只看关键字 ``refit=False``，就只能凭名字相信它会保持参数固定。如果上游的默认行为变化，特征可能悄悄开始使用其输出窗口内的数据。相对于拟合，逐元素比较两个参数向量几乎没有开销，还能在参数变化时立即报错。
    #
    # 参数
    # ----------
    # fitted
    #     已经拟合的 ``ARIMAResults``，仅由训练行估计。:func:`walk_forward_feature` 调用的闭包恰好只能看到这些行。
    # y_prefix
    #     要滤波的序列，形状为 ``(n,)`` 或 ``(n, 1)``；按时间排序，起点与用于拟合的序列相同。
    #
    # 返回形状为 ``(n,)`` 的单步超前预测数组，*y_prefix* 的每一行对应一个。
    #
    # :raises ValueError: *y_prefix* 超过一列或参数发生变化时抛出。
    """One-step-ahead forecasts across *y_prefix*, under parameters fitted on an earlier block.

    The ARIMA counterpart of :func:`garch11_conditional_volatility`, and it exists for the
    opposite reason. ``arch`` offers no way to filter a series under fixed parameters without
    re-deriving its backcast and its variance bounds from whatever array it is handed, so that
    recursion had to be written out above. ``statsmodels`` does offer one:
    ``ARIMAResults.apply(endog, refit=False)`` re-runs the Kalman filter over new data with the
    coefficients left where the fit put them. What is shared here is therefore the correct call
    and the check that it stayed correct, not a reimplementation of the filter.

    Two neighbouring calls are wrong in ways that no assertion over the output frame can see.
    ``apply(endog, refit=True)`` re-estimates on the array it is given, which in a walk-forward
    feature means every emitted value was fitted on the block it is emitted over. ``forecast(h)``
    continues past the end of the data instead of filtering across it, so it returns *h* values
    for an *n*-row prefix and lines up with nothing. In the locked ``statsmodels`` 0.14.6 the
    default is ``refit=False``, which is the safe one - this paragraph previously said the
    opposite, and the reason it matters is the next one, not the default.

    The parameter comparison is not decoration. ``refit=False`` is a keyword whose name is the
    only thing asserting the behaviour, and a default that changed upstream would otherwise
    surface as a feature that quietly began reading its own emission window. Comparing the two
    vectors element by element costs nothing next to the fit and fails loudly instead.

    Parameters
    ----------
    fitted
        A fitted ``ARIMAResults``, estimated on training rows only - inside the closure
        :func:`walk_forward_feature` calls, it sees exactly those.
    y_prefix
        The series to filter across, shape ``(n,)`` or ``(n, 1)``, in time order and beginning
        where the fitted series began.

    Returns ``(n,)`` one-step-ahead predictions, one per row of *y_prefix*.

    :raises ValueError: if *y_prefix* carries more than one column, or if the parameters moved.
    """
    y = np.asarray(y_prefix, dtype=float)
    if y.ndim == 2:
        if y.shape[1] != 1:
            raise ValueError(
                f"y_prefix carries {y.shape[1]} columns; an ARIMA filter reads one series. "
                "Select the column before calling."
            )
        y = y[:, 0]
    elif y.ndim != 1:
        raise ValueError(f"y_prefix must be one- or two-dimensional, got shape {y.shape}")

    extended = fitted.apply(y, refit=False)
    drift = float(np.abs(np.asarray(fitted.params) - np.asarray(extended.params)).max())
    if drift != 0.0:
        raise ValueError(
            f"apply(refit=False) re-estimated the model: parameters moved by {drift:.3e}. "
            "Every value this emits would be fitted on the block it is emitted over."
        )
    return np.asarray(extended.predict(start=0, end=len(y) - 1), dtype=float)


def sort_states_by_variance(model: GaussianHMM) -> np.ndarray:
    # 中文说明
    # 按拟合方差从小到大排列状态索引，令状态 0 表示平静状态。
    #
    # EM 返回状态的次序不固定，因此同一个拟合状态在一个折中可能编号为 0，在下一个折中却编号为 1。如果用其中一个状态为特征命名，同名特征在不同折里就会有不同含义。排序必须使用特征名称所指的量。
    #
    # 多变量状态的离散程度用协方差矩阵的迹概括，即各特征方差之和。只有一个特征时，它就是该特征的方差。
    """State indices ordered by fitted variance, ascending, so state 0 is the calm one.

    EM returns the states in an arbitrary order, so the same fitted state can come back as
    state 0 in one fold and state 1 in the next - and a feature named for one of them then
    means different things across folds. The ordering rule has to be the quantity the
    feature name claims.

    The dispersion of a multivariate state is summarized by the trace of its covariance,
    which is the sum of the per-feature variances and reduces to the variance itself when
    there is one feature.
    """
    dispersion = np.array([np.trace(model.covars_[k]) for k in range(model.n_components)])
    return np.argsort(dispersion)


def sort_states_by_mean(model: GaussianHMM, dim: int = 0) -> np.ndarray:
    # 中文说明
    # 按观测维度 *dim* 的拟合均值从小到大排列状态索引。
    #
    # 本函数与 :func:`sort_states_by_variance` 配套，适用于输出高*水平*状态概率的特征。例如，持有收益（carry）的不同状态主要体现在均值位置上，观测值的离散程度并非区分它们的依据。
    """State indices ordered by fitted mean of observation *dim*, ascending.

    The companion to :func:`sort_states_by_variance`, for a feature emitted as the
    probability of the high-*level* state rather than the high-dispersion one - a carry
    regime, for instance, where the states differ in where the mean sits and not in how
    far the observation travels.
    """
    means = np.array([float(model.means_[k][dim]) for k in range(model.n_components)])
    return np.argsort(means)


def relabel_states(
    states: np.ndarray, probs: np.ndarray, order: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    # 中文说明
    # 应用 ``sort_states_by_*`` 系列辅助函数给出的排序。
    #
    # ``order[i]`` 是将被重新编号为状态 ``i`` 的原拟合状态。因此概率矩阵按此顺序取列，状态标签则通过它的逆排列重映射。
    #
    # 返回值
    # -------
    # ndarray 元组
    #     重新标号的状态序列，以及重新排列后的概率列。
    """Apply an ordering from one of the ``sort_states_by_*`` helpers.

    ``order[i]`` is the fitted state that becomes state ``i``, so the probability columns
    are taken in that order and the state labels are mapped through its inverse.

    Returns
    -------
    tuple of ndarray
        The relabelled state sequence and the reordered probability columns.
    """
    inverse = np.argsort(order)
    return inverse[states], probs[:, order]


def fit_hmm_kmeans_init(
    X: np.ndarray,
    n_states: int = 2,
    random_state: int = 42,
    n_iter: int = 200,
    tol: float = 1e-2,
) -> GaussianHMM:
    # 中文说明
    # 拟合 ``GaussianHMM``，以 *X* 的 k-means 聚类结果初始化发射分布。
    #
    # 高斯 HMM 的 EM 算法会收敛到局部最优点；随机初始化时，最终到达哪个点会随种子而变。用 k-means 的结果初始化均值和协方差，让数据决定起点，可以大幅降低拟合对这一次随机选择的敏感度。只有初始状态概率和转移概率留给 ``hmmlearn`` 初始化（``init_params="st"``）；发射参数在这里先行设定，然后参与重新拟合。
    #
    # 每个簇的协方差矩阵在对角线上加 ``1e-6`` 作正则化，因而即使簇内样本接近共线，也能得到正定矩阵。若簇中只有一个样本，就无法估计协方差：``np.cov`` 会除以零自由度而返回 NaN，加上岭项也修复不了，``fit`` 随之失败。因此这类簇改用全样本协方差作为起点。
    #
    # 拟合在 ``threadpool_limits(1)`` 的作用域中运行。若不限制线程数，即便固定种子，也无法得到完全相同的模型。浮点加法不满足结合律，并行归约的求和顺序取决于线程完成的先后，k-means 的划分和 E 步的似然都会受到影响。这个函数实测了五种线程数，得到五个不同的对数似然（从单线程的 ``-12263.024967575566`` 到环境默认线程数下的 ``-12263.024967576186``）和五个不同的转移矩阵。起初只有第十五位上的差异，但 EM 会将其放大：etfs、fx_pairs 和 crypto_perps_funding 第 04 阶段产物的哈希值都因此在重复运行时变化。项目用摘要判断笔记本是否可复现，所以这是产物的缺陷。这里限制线程池没有可测出的额外开销：对含数千根行情柱的窗口，拟合只需几秒。
    #
    # 参数
    # ----------
    # X
    #     按时间排列的观测，形状为 ``(n_samples, n_features)``。
    # n_states
    #     隐状态数量。
    # random_state
    #     同时传给 ``KMeans`` 和 ``GaussianHMM`` 的种子。
    # n_iter
    #     EM 迭代次数上限。
    # tol
    #     对每个样本平均对数似然增量设定的收敛阈值。默认沿用 ``hmmlearn`` 自身的阈值，保证引入此参数前的调用行为照旧。``crypto_perps_funding`` 和 ``fx_pairs`` 在各自的配置中指定 ``1e-4``。采用较宽松默认值的案例是否收敛不足，需要另行实测，因为它取决于数据。
    """Fit a ``GaussianHMM`` whose emissions start from a k-means partition of *X*.

    EM on a Gaussian HMM converges to a local optimum, and from a random start the one it
    reaches moves with the seed. Seeding the means and covariances from k-means starts it
    somewhere the data chose, which makes the fit far less sensitive to that draw. Only
    the start and transition probabilities are left to ``hmmlearn`` to initialise
    (``init_params="st"``); the emission parameters are set here and then refit.

    The covariance of each cluster is regularised by ``1e-6`` on the diagonal so a cluster
    whose members are nearly collinear still yields a positive-definite matrix. A cluster
    with a single member has no covariance at all - ``np.cov`` divides by zero degrees of
    freedom and returns NaN, which the ridge does not repair and ``fit`` does not survive
    - so it starts from the covariance of the whole sample instead.

    The fit runs inside ``threadpool_limits(1)``, and without it a fixed seed does not give
    a fixed model. Floating-point addition is not associative, so a parallel reduction sums
    in whatever order the threads finish, and both the k-means partition and the E-step
    likelihoods inherit that. Measured on this function: five thread counts gave five
    different log-likelihoods (``-12263.024967575566`` at one thread through
    ``-12263.024967576186`` at the ambient count) and five different transition matrices.
    The difference is at the fifteenth digit, but EM amplifies it - the etfs, fx_pairs and
    crypto_perps_funding stage-04 artifacts each hashed differently run to run because of
    it, which is a defect in the artifact rather than a rounding curiosity, since the digest
    is what says the notebook reproduces. Pinning the pool costs nothing measurable here:
    these fits are seconds on windows of a few thousand bars.

    Parameters
    ----------
    X
        Observations, shape ``(n_samples, n_features)``, in time order.
    n_states
        Number of hidden states.
    random_state
        Seed passed to both ``KMeans`` and the ``GaussianHMM``.
    n_iter
        EM iteration cap.
    tol
        Convergence threshold on the per-sample log-likelihood gain. The default is
        ``hmmlearn``'s own, kept so that callers predating this parameter are unaffected;
        ``crypto_perps_funding`` and ``fx_pairs`` declare ``1e-4`` in their own configs.
        Whether the looser default under-converges the case studies that take it is
        measured separately - it is a property of the data, not of this function.
    """
    with threadpool_limits(1):
        kmeans = KMeans(n_clusters=n_states, random_state=random_state, n_init=10)
        kmeans.fit(X)

        model = GaussianHMM(
            n_components=n_states,
            covariance_type="full",
            n_iter=n_iter,
            random_state=random_state,
            init_params="st",
            tol=tol,
        )
        model.means_ = kmeans.cluster_centers_
        ridge = np.eye(X.shape[1]) * 1e-6
        pooled = np.atleast_2d(np.cov(X.T))
        model.covars_ = np.array(
            [_cluster_covariance(X[kmeans.labels_ == k], pooled) + ridge for k in range(n_states)]
        )
        model.fit(X)
    return model


class HmmFit(NamedTuple):
    # 中文说明
    # 最终选中的拟合结果，以及为找到它所付出的搜索代价。
    #
    # ``n_rejected`` 与 ``n_failed`` 分别计数，因为它们反映两种问题。被拒绝的重启已经收敛，但因最后一步使似然下降而被舍弃；失败的重启则抛出了异常。如果一个区块的所有重启均失败，或所有重启均遭拒绝，最终都会没有结果可输出。诊断表只报告一个数便无法区分二者。
    """The chosen fit and what the search around it cost.

    ``n_rejected`` and ``n_failed`` are separate because they mean different things: a
    rejected restart converged and was discarded for going downhill on its last step, a
    failed one raised. A block where every restart failed and a block where every restart
    was rejected both leave nothing to emit, and a diagnostics table that reports one
    number cannot say which happened.
    """

    model: GaussianHMM
    log_likelihood: float
    n_rejected: int
    n_failed: int


def fit_hmm_restarts(
    X: np.ndarray,
    *,
    n_states: int = 2,
    random_state: int = 42,
    n_iter: int = 200,
    tol: float = 1e-2,
    n_restarts: int = 1,
    reject_unstable_rel_tol: float | None = None,
) -> HmmFit:
    # 中文说明
    # 以多个起点运行 :func:`fit_hmm_kmeans_init`，保留最优的拟合。
    #
    # EM 收敛到局部最优点，具体到达哪个点取决于起点。拟合 HMM 的四个案例中有三个都遍历种子、保留训练似然最高的结果，却各自重新写了一份循环：``etfs`` 包装本模块的基础函数，``crypto_perps_funding`` 和 ``fx_pairs`` 则包装各自的 ``GaussianHMM``。这里将这段循环统一实现一次。
    #
    # 第 *i* 次重启使用 ``random_state + i``；这一种子同时改变 k-means 划分和模型。如果只改变模型种子，每次重启仍会从同一划分开始，而划分已经决定了起点的大部分内容。这样要花费 N 倍的代价，实际探索的范围却几乎没有增加。
    #
    # ``n_restarts=1`` 表示用 ``random_state`` 进行一次拟合，这也是基础函数本身的做法。调用方如果没有要求多次重启，得到的结果就与引入本函数之前完全一样。
    #
    # ``reject_unstable_rel_tol`` 把最后一步 EM 的变化与 ``-tol * max(|previous|, 1)`` 比较，若该步使似然*下降*超过阈值，就舍弃这次重启。这里使用相对阈值，因为这些对数似然可达五位数，用自然对数单位（nat）的绝对阈值会把最优点附近普通的浮点抖动也判为异常，把每次重启都剔除。参数默认为 ``None``。最后一步下降意味着拟合出了问题，剔除它通常更合理，但启用此规则会改变 ``etfs`` 和 ``cme_futures`` 最终选择的结果，因此应单独评估这项改动的影响，不能随着重启参数的引入而悄然改变行为。
    #
    # :raises RuntimeError: 当没有任何重启结果可保留时抛出，同时指出失败数和被拒绝数，因为两种情况需要不同的修复方法。
    """Fit :func:`fit_hmm_kmeans_init` from several starts and keep the best.

    EM converges to a local optimum, so which one it reaches depends on where it began.
    Three of the four case studies fitting an HMM answered that by looping over seeds and
    keeping the highest training likelihood, and each wrote the loop again: ``etfs`` around
    this module's own primitive, ``crypto_perps_funding`` and ``fx_pairs`` around a
    ``GaussianHMM`` of their own. This is that loop, once.

    Restart *i* fits at ``random_state + i``, and the seed moves the k-means partition as
    well as the model. Varying only the model's seed would leave every restart starting
    from the same partition, which is most of what the starting point is - the restarts
    would cost N times as much and explore almost nothing.

    ``n_restarts=1`` is a single fit at ``random_state``, which is what the primitive does
    on its own, so a caller that has not asked for restarts gets exactly the fit it got
    before this function existed.

    ``reject_unstable_rel_tol`` discards a restart whose final EM step *lowered* the
    likelihood, comparing the last step against ``-tol * max(|previous|, 1)``. The
    threshold is relative because these log-likelihoods run to five figures, where an
    absolute threshold in nats rejects ordinary floating-point chatter at the optimum and
    so discards every restart. It is ``None`` by default: a downhill final step is a failed
    fit and rejecting it is the better rule, but turning it on changes what ``etfs`` and
    ``cme_futures`` select, and that is a change to measure on its own rather than one to
    deliver underneath a restart parameter.

    :raises RuntimeError: when no restart survives, naming how many failed and how many
        were rejected, because those call for different fixes.
    """
    if n_restarts < 1:
        raise ValueError(f"n_restarts must be at least 1, got {n_restarts}")
    best: GaussianHMM | None = None
    best_ll = -np.inf
    n_rejected = n_failed = 0
    for offset in range(n_restarts):
        try:
            candidate = fit_hmm_kmeans_init(
                X,
                n_states=n_states,
                random_state=random_state + offset,
                n_iter=n_iter,
                tol=tol,
            )
            score = float(candidate.score(X))
        except Exception:
            n_failed += 1
            continue
        if reject_unstable_rel_tol is not None:
            history = list(candidate.monitor_.history)
            if len(history) >= 2:
                scale = max(abs(history[-2]), 1.0)
                if history[-1] - history[-2] < -reject_unstable_rel_tol * scale:
                    n_rejected += 1
                    continue
        if np.isfinite(score) and score > best_ll:
            best, best_ll = candidate, score
    if best is None:
        raise RuntimeError(
            f"no starting point survived on {len(X):,} observations: "
            f"{n_failed} raised, {n_rejected} went downhill on their final step"
        )
    return HmmFit(best, best_ll, n_rejected, n_failed)


def _cluster_covariance(cluster: np.ndarray, pooled: np.ndarray) -> np.ndarray:
    # 中文说明
    # 单个 k-means 簇的协方差，统一扩展为矩阵，且不会返回 NaN。
    #
    # 单特征簇的 ``np.cov`` 会返回 0 维数组，而非 1x1 矩阵，因此要对结果扩维；这里多数 HMM 只读取一个序列，单变量是常见情况。如果簇的成员少于两个，就没有足够样本用于估计，``np.cov`` 会返回 NaN。这时暂用全样本协方差作初值，之后 EM 仍会重新拟合。
    """Covariance of one k-means cluster, widened to a matrix and never NaN.

    ``np.cov`` of a single-feature cluster returns a 0-d array rather than a 1x1 matrix,
    so the result is widened; the univariate case is the common one here, since most of
    these HMMs read one series. With fewer than two members there is nothing to estimate
    from and ``np.cov`` returns NaN, so the sample covariance stands in - a starting point
    for EM, which refits it either way.
    """
    if cluster.shape[0] < 2:
        return pooled.copy()
    return np.atleast_2d(np.cov(cluster.T))


@dataclass(frozen=True)
class LiftedStream:
    # 中文说明
    # 将收益率序列切成相互重叠的窗口，每个窗口同时保留原始顺序和排序后的数据。
    #
    # 基于分布的状态估计器将一整个收益率窗口看作经验测度，而不逐点读取序列。这里的提升变换（lifting）就是一次完成这种重排：``segments`` 按时间顺序保存各窗口，``sorted_segments`` 则将每个窗口内的值升序排列。下面各项一维最优传输计算都使用后一种形式。每轮 k-means 迭代都要计算每个窗口相对各质心的距离，把排序集中在这里做一次，节约了距离计算中的大部分开销。
    """Overlapping windows of a return series, each held both raw and sorted.

    A distribution-based regime estimator does not read a return series point by point; it
    reads a window of it as an empirical measure. Lifting is that reshaping, done once:
    ``segments`` holds the windows in time order and ``sorted_segments`` holds each window's
    values ascending, which is the form every 1D optimal-transport quantity below takes.
    Sorting once here rather than inside the distance is most of what makes the k-means
    affordable, since each window is re-scored against every centroid on every iteration.
    """

    segments: np.ndarray  # (n_segments, window_len)，即分段数与窗口长度。
    sorted_segments: np.ndarray  # 将 `segments` 的每一行升序排列。
    starts: np.ndarray  # 每个窗口起点在输入序列中的索引。
    window_len: int
    step: int


def lift_stream(returns: np.ndarray, window_len: int, overlap: int) -> LiftedStream:
    # 中文说明
    # 将一维收益率序列变换为长度为 ``window_len`` 的重叠窗口。
    #
    # 相邻窗口每次前移 ``window_len - overlap``，因此 ``overlap`` 表示两个相邻窗口共有的交易时段数。末尾不足一个整窗时，直接舍弃这个短窗，不作填充。短窗本身代表另一个经验测度，不能把它当成同一测度的缩短视图。
    """Lift a 1D return stream into overlapping windows of ``window_len``.

    Consecutive windows advance by ``window_len - overlap``, so ``overlap`` is how many
    sessions two neighbouring windows share. A trailing partial window is dropped rather
    than padded: a short window is a different measure, not a shorter view of the same one.
    """
    step = window_len - overlap
    windows_view = np.lib.stride_tricks.sliding_window_view(returns, window_shape=window_len)
    windows_view = windows_view[::step]
    segments = np.ascontiguousarray(windows_view, dtype=np.float64)
    sorted_segments = np.sort(segments, axis=1)
    starts = np.arange(0, segments.shape[0] * step, step, dtype=np.int64)

    return LiftedStream(
        segments=segments,
        sorted_segments=sorted_segments,
        starts=starts,
        window_len=window_len,
        step=step,
    )


def wasserstein_distance_1d(
    sorted_a: np.ndarray, sorted_b: np.ndarray, p: float = 1.0
) -> np.ndarray:
    # 中文说明
    # 等权经验测度之间的一维（1D）p-Wasserstein 距离。
    #
    # 一维情况下，两个大小相同的样本按秩匹配：各自最小的值相配，再配各自第二小的值，依次递增。因此传输成本可直接对排序后数组上的逐项成本取均值，不需要优化器。两个参数都应事先升序排列，:class:`LiftedStream` 中保存的正是这种形式。
    #
    # 沿最后一个轴归约，在其余轴上广播。因此把一组已排序的窗口与一个已排序的质心相比较，每个窗口都会得到一个距离。
    """1D p-Wasserstein distance between equal-weight empirical measures.

    Two equal-sized samples in one dimension are matched by rank - the smallest of one to
    the smallest of the other, and so on up - so the transport cost is a mean over the
    sorted arrays and needs no optimizer. Both arguments must already be sorted ascending;
    that is what :class:`LiftedStream` stores.

    Reduces over the last axis and broadcasts over the rest, so a stack of sorted windows
    against one sorted centroid returns one distance per window.
    """
    return (np.abs(sorted_a - sorted_b) ** p).mean(axis=-1) ** (1.0 / p)


def wasserstein_barycenter_1d(sorted_members: np.ndarray, p: float = 1.0) -> np.ndarray:
    # 中文说明
    # 已排序一维（1D）测度的 Wasserstein 重心：在 ``p=1`` 时取中位数，在 ``p=2`` 时取均值。
    #
    # 每个秩分别聚合，得到的才是一个分布，而非把所有数平均成单值。例如取中位数时，重心中最小的原子就是各成员最小原子的中位数。
    """Wasserstein barycenter of sorted 1D measures: median at ``p=1``, mean at ``p=2``.

    Taken rank by rank, which is what makes the result a distribution rather than an
    average of numbers: the barycenter's smallest atom is the median of the members'
    smallest atoms.
    """
    if p == 1.0:
        return np.median(sorted_members, axis=0).astype(np.float64)
    return sorted_members.mean(axis=0).astype(np.float64)


def _wasserstein_assignments(
    sorted_segments: np.ndarray, centroids: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    # 中文说明
    # 计算每个片段到每个质心的距离，并找出各片段最近的质心。
    """Distance from every segment to every centroid, and each segment's nearest."""
    dists = np.stack(
        [
            wasserstein_distance_1d(sorted_segments, centroids[k][None, :])
            for k in range(centroids.shape[0])
        ],
        axis=1,
    )
    return dists, dists.argmin(axis=1)


def fit_wasserstein_kmeans(
    sorted_segments: np.ndarray,
    n_clusters: int = 2,
    max_iter: int = 50,
    n_init: int = 5,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    # 中文说明
    # 对已排序的一维（1D）片段使用 Wasserstein 距离拟合 k-means。
    #
    # 仍使用标准的 Lloyd 算法，但把两个欧氏量替换为相应的最优传输量：分配步骤使用 :func:`wasserstein_distance_1d`，更新步骤使用 :func:`wasserstein_barycenter_1d`。因此每个簇本身是一个分布，分配给它的窗口是以*分布*的意义与它接近。这样即使两个时段均值相同，也能分辨哪个月份平静、哪个月份动荡。
    #
    # 空簇沿用原来的质心，不重新随机初始化。这样，某次重启即使坍缩为少于 ``n_clusters`` 个非空簇，也不会额外消耗 ``rng`` 的随机数，结果仍可复现。
    #
    # 以惯量为各次重启评分，即每个片段到其所属质心的距离之和，取最低者。评分所用的距离必须根据这次重启实际返回的质心重新计算。这一点不能从循环形式想当然地推出：旧版曾复用最后一次分配步骤计算的距离，而这个步骤发生在最终质心更新*之前*。因此，达到 ``max_iter`` 迭代上限的重启会按前一次更新的质心评分，可能选错结果。已收敛的重启不受影响，因为触发退出的那次更新所移动的质心距离小于 ``atol``。
    #
    # 返回值
    # -------
    # ndarray 元组
    #     惯量最小的那次重启得到的标签和质心。质心保留获胜重启生成它们时的次序；若调用方用某个质心为输出特征命名，就必须另外规定次序，与 ``sort_states_by_*`` 为 HMM 排序的道理相同。
    """Fit k-means on sorted 1D segments under the Wasserstein distance.

    Ordinary Lloyd's algorithm with the two Euclidean quantities replaced by their
    optimal-transport counterparts: :func:`wasserstein_distance_1d` for the assignment step
    and :func:`wasserstein_barycenter_1d` for the update. A cluster is therefore a
    distribution that the windows assigned to it are close to *as distributions*, which is
    what separates a calm month from a turbulent one when both may have the same mean.

    An empty cluster keeps its previous centroid rather than being re-seeded, so a restart
    that collapses to fewer than ``n_clusters`` occupied clusters stays reproducible instead
    of consuming draws from ``rng``.

    Restarts are scored by inertia - the summed distance from each segment to the centroid
    it was assigned - and the lowest wins. The distances that score a restart are computed
    against the centroids that restart returns. That is not a restatement of the loop: the
    scoring used to reuse the last assignment pass, which runs *before* the final centroid
    update, so a restart that exhausted ``max_iter`` was scored against centroids one update
    older than the ones it returned, and the wrong restart could win. A restart that
    converges is unaffected, because the update it broke on moved the centroids by less than
    ``atol``.

    Returns
    -------
    tuple of ndarray
        The labels and centroids of the lowest-inertia restart. Centroids come back in
        whatever order the winning restart produced; a caller emitting a feature named for
        one of them has to impose an order, the way ``sort_states_by_*`` does for an HMM.
    """
    rng = np.random.default_rng(random_state)
    n_samples = sorted_segments.shape[0]
    best_labels = None
    best_centroids = None
    best_inertia = float("inf")

    for _ in range(n_init):
        idx = rng.choice(n_samples, size=n_clusters, replace=False)
        centroids = sorted_segments[idx].copy()

        for _ in range(max_iter):
            _, labels = _wasserstein_assignments(sorted_segments, centroids)

            new_centroids = np.zeros_like(centroids)
            for k in range(n_clusters):
                members = sorted_segments[labels == k]
                if len(members) > 0:
                    new_centroids[k] = wasserstein_barycenter_1d(members, p=1.0)
                else:
                    new_centroids[k] = centroids[k]

            if np.allclose(centroids, new_centroids, atol=1e-6):
                break
            centroids = new_centroids

        dists, labels = _wasserstein_assignments(sorted_segments, centroids)
        inertia = float(dists[np.arange(n_samples), labels].sum())
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels
            best_centroids = centroids

    return best_labels, best_centroids


def fold_feature_geometry(
    frame: pl.DataFrame,
    *,
    feature_columns: Sequence[str],
    time_column: str,
    fold_column: str | None = "fold",
) -> list[dict]:
    # 中文说明
    # 按折、按特征记录实际有值的起止位置。
    #
    # 每个（折，特征）组合返回一条记录，其中包含第一个和最后一个非空值的时间戳，以及空值数量。这些是描述性信息。已拟合特征理应在其估计窗口结束后才开始有值，因此需要与同一折的其他特征和标签比较，才能判断开头的缺口是否异常；单看这张表无法做到这一点。
    #
    # 之所以记录这些信息，是因为过去无法事后比较。一个基于模型的特征即使起步晚了，在产物、注册表或任何指标里都没有痕迹：``sequence_dataset`` 会把缺失特征转换为 ``0.0``，归一化后这个值正好代表特征均值。受影响的行就这样被当作平均观测参与拟合，全程不会报错。在写入时记录覆盖范围，后续阶段便可将变体的起始点与主版本比较，省去人工追查。
    """Per fold and feature, where the values actually start and stop.

    Returns one record per (fold, feature) with the first and last timestamp carrying a
    non-null value and the null count. This is descriptive, not a check: a fitted feature
    legitimately begins after its estimation window, so a leading gap is only a defect
    relative to the other features and labels on the same fold, which this frame cannot
    see on its own.

    It exists because that comparison was impossible after the fact. A model-based feature
    that started late left no trace in the artifact, the registry or any metric:
    ``sequence_dataset`` turns a null feature into ``0.0``, which after normalization is the
    feature's mean, so the affected rows were fitted as average observations and nothing
    raised. Recording the geometry at write time is what lets a later stage compare a
    variant's start against the primary's instead of discovering it by hand.
    """
    records: list[dict] = []
    # 不按折划分的产物对整张面板使用同一套估计计划，因此每项特征只有一条范围记录，``fold`` 记为 None。这条记录的其他字段与按折记录时的含义完全相同。
    parts: list[tuple[int | None, pl.DataFrame]] = (
        [(None, frame)]
        if fold_column is None
        else [
            (fold_id, part)
            for (fold_id,), part in frame.group_by([fold_column], maintain_order=True)
        ]
    )
    for fold_id, part in parts:
        for col in feature_columns:
            present = part.filter(pl.col(col).is_not_null())
            records.append(
                {
                    "fold": fold_id,
                    "feature": col,
                    "n_rows": part.height,
                    "n_null": part.height - present.height,
                    "first_valid": None if present.is_empty() else present[time_column].min(),
                    "last_valid": None if present.is_empty() else present[time_column].max(),
                }
            )
    return records


def _require_declared_fold_geometry(
    frame: pl.DataFrame,
    *,
    fold_column: str,
    metadata: Mapping[str, Any] | None,
) -> None:
    # 中文说明
    # 按折生成的产物必须声明每个折拟合时使用的窗口。
    #
    # 数据框只列出存在哪些折 ID，并未说明边界，消费方也无法从数值反推出这些边界。`temporal_artifact_fold_boundaries` 会回退到 `generate_cv_splits`，而后者只返回交叉验证折。因此，生产方在滚动折集合之外追加的折，对每个消费方都不可见；其估计器使用的拟合窗口也没有任何记录。
    #
    # 已经有过这样的情况：`us_equities_panel` 的第 04 阶段产物包含折 0..16，但解析得到的窗口范围只声明了 0..15。折 16 包含 9,978,112 行，覆盖 1990-01-30 至 2018-03-27，正是留出期，却没有记录估计时使用的边界。`require_fold_scoped_temporal_holdout_coverage` 因而只能直接信任并接受它。
    #
    # 在此处拒绝未声明窗口的产物，能在不重新生成既有数据的情况下堵住缺口。当前仓库没有任何第 04 阶段的生产端写入折列，因此现在引入规则没有代价；一旦出现折列，规则便立即生效，可避免再追加未声明的折。写入时使用与消费方读回时相同的规则验证声明，错误会当场暴露，无须等到数小时后运行笔记本才发现。
    """A fold-scoped artifact must state the window each of its folds was fitted over.

    The frame says which fold ids exist and never says what bounded them, and no consumer can
    recover the boundaries from the values. `temporal_artifact_fold_boundaries` falls back to
    `generate_cv_splits`, which returns the cross-validation folds and nothing else - so a fold
    the producer appended beyond the rolling set is invisible to every consumer, and the window
    its estimator was fitted over is not recorded anywhere.

    That is not hypothetical. `us_equities_panel`'s stage-04 artifact carries folds 0..16 while
    its resolved geometry declares 0..15; fold 16 holds 9,978,112 rows spanning 1990-01-30 to
    2018-03-27, which is the holdout, and nothing states the boundary it was estimated under.
    `require_fold_scoped_temporal_holdout_coverage` therefore accepts it on trust.

    Refusing here is what makes the gap closable without a regeneration: no stage-04 producer
    in the repository currently writes a fold column, so this costs nothing today and binds the
    moment one does - which is when the appended fold would otherwise arrive undeclared again.
    The declaration is validated under the same rule the consumer reads it back with, so a bad
    one fails at the write rather than in a notebook hours later.
    """
    from case_studies.utils.cv_window import validated_temporal_folds

    declared = (metadata or {}).get("fold_geometry")
    present = sorted({int(f) for f in frame[fold_column].unique()})
    if declared is None:
        raise ValueError(
            f"a fold-scoped artifact must declare the geometry of its folds: pass "
            f"metadata['fold_geometry'] covering folds {present}. The frame states which "
            "folds exist and never states what bounded them, so an undeclared fold is "
            "invisible to every consumer that reads the artifact back."
        )
    folds = validated_temporal_folds(declared, source="metadata['fold_geometry']")
    undeclared = sorted(set(present) - {fold["fold"] for fold in folds})
    if undeclared:
        raise ValueError(
            f"metadata['fold_geometry'] declares folds "
            f"{sorted(fold['fold'] for fold in folds)} and the frame carries {present}: "
            f"{undeclared} would be written with no recorded boundary. An appended holdout "
            "fold is declared alongside the rolling ones, not left for a consumer to trust."
        )


def write_model_based(
    frame: pl.DataFrame,
    path: Path | str,
    *,
    keys: Sequence[str],
    feature_columns: Sequence[str],
    time_column: str,
    written_by: str,
    fold_column: str | None = "fold",
    expected_folds: Sequence[int] | None = None,
    inputs: Mapping[str, str] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> dict:
    # 中文说明
    # 写入第 04 阶段产物，统一执行以前分散在八本笔记本中的检查。
    #
    # 取代各本 ``04_model_based_features`` 笔记本自行编写的写入代码。它们唯一共同的做法是调用 :func:`~case_studies.utils.artifact_digest.write_artifact`：八本中有六本检查了键是否重复，没有一本检查折 ID，也没有一本固定数据模式。因此即使输出列的数据类型错误或折根本不存在，写入和计算摘要仍会照常进行。
    #
    # 按以下次序检查，任一项失败时都在数据落盘前抛出异常：
    #
    # * 所有键列和折列均存在，键值无一为空。
    # * ``keys + [fold_column]`` 唯一，以免同一折包含两份相同的行。
    # * 所有声明的特征列均存在，而且在任何一个折内都不能全为空。
    # * 若给定 ``expected_folds``，实际折 ID 必须与之完全一致。
    #
    # 对重估计划生成的不分折产物，传入 ``fold_column=None``。此时仅用键来标识一行，每个特征只记录一次覆盖范围；如果再传入 ``expected_folds``，函数会明确拒绝它。
    #
    # :func:`fold_feature_geometry` 计算的逐折特征覆盖范围会写入随附元数据的 ``fold_feature_geometry`` 字段。这里只记录，不据此断言，理由同该函数的说明：单靠这张表无法区分合理的估计预热期与过长的空缺，若一律拒绝开头有缺口的特征，就会错拒那些本应留空的案例。
    """Write the stage-04 artifact with the guards that were spread across eight notebooks.

    Replaces the ad-hoc write block each ``04_model_based_features`` notebook carried. Those
    blocks agreed on calling :func:`~case_studies.utils.artifact_digest.write_artifact` and
    on nothing else: the duplicate-key assertion was in six of eight, the fold-id check in
    none, and the schema was frozen in none, so a notebook could emit a column of the wrong
    dtype or a fold that did not exist and the artifact would still be written and digested.

    Guards, in order, each raising before anything reaches disk:

    * every key and the fold column is present, and no key value is null
    * ``keys + [fold_column]`` is unique, so a fold cannot carry a row twice
    * every declared feature column is present and not entirely null within any fold
    * the fold ids are exactly ``expected_folds`` when given

    Pass ``fold_column=None`` for the fold-free artifact a refit schedule produces: the
    identity becomes the keys alone, the geometry is one record per feature, and
    ``expected_folds`` is then refused rather than ignored.

    The per-fold feature geometry from :func:`fold_feature_geometry` goes into the sidecar
    metadata under ``fold_feature_geometry``. It is recorded rather than asserted on for the
    reason given there: this frame cannot tell a legitimate estimation warm-up from an
    excess one, and a guard that refused every leading gap would reject the case studies
    where the gap is correct.
    """
    frame_keys = list(keys)
    # ``fold_column=None`` 表示不分折的产物：整张面板共用一套估计计划，每一行仅凭键标识，无须检查折。下面其余检查均照常进行。
    fold_cols = [] if fold_column is None else [fold_column]
    if fold_column is None and expected_folds is not None:
        raise ValueError("expected_folds was given for a frame written without a fold column")

    missing = [c for c in [*frame_keys, *fold_cols, *feature_columns] if c not in frame.columns]
    if missing:
        raise ValueError(f"model_based frame is missing declared columns: {missing}")

    null_keys = [c for c in [*frame_keys, *fold_cols] if frame[c].null_count()]
    if null_keys:
        raise ValueError(f"null values in key or fold columns: {null_keys}")

    identity = [*frame_keys, *fold_cols]
    n_dup = int(frame.select(identity).is_duplicated().sum())
    if n_dup:
        raise ValueError(f"{n_dup:,} duplicate rows on {identity}")

    geometry = fold_feature_geometry(
        frame,
        feature_columns=feature_columns,
        time_column=time_column,
        fold_column=fold_column,
    )
    empty_in_fold = [
        (rec["fold"], rec["feature"]) for rec in geometry if rec["n_null"] == rec["n_rows"]
    ]
    if empty_in_fold:
        raise ValueError(
            "feature columns with no value at all in a fold, which means the fit did not "
            f"run or its output was not joined back: {empty_in_fold}"
        )

    if expected_folds is not None:
        got = sorted({int(f) for f in frame[fold_column].unique()})
        want = sorted(int(f) for f in expected_folds)
        if got != want:
            raise ValueError(f"fold ids {got} do not match the resolved folds {want}")

    if fold_column is not None:
        _require_declared_fold_geometry(frame, fold_column=fold_column, metadata=metadata)

    merged = dict(metadata or {})
    merged["fold_feature_geometry"] = [
        {
            **rec,
            "first_valid": None if rec["first_valid"] is None else str(rec["first_valid"]),
            "last_valid": None if rec["last_valid"] is None else str(rec["last_valid"]),
        }
        for rec in geometry
    ]
    return write_artifact(
        frame,
        path,
        keys=frame_keys,
        written_by=written_by,
        inputs=inputs,
        metadata=merged,
        fold_column=fold_column,
    )


# ---------------------------------------------------------------------------
# 向前滚动的参数重估计划
# ---------------------------------------------------------------------------
#
# 数据可以通过两条途径影响时刻 t 的模型特征值。一条是作为条件的观测集合，即计算该值直接用到了哪些观测；另一条是模型参数，即估计 theta 使用了哪些观测。要满足因果约束，两者都必须止于 t 或更早。上面的前向滤波函数堵住了第一条途径上的前视泄漏，下面的重估计划处理第二条。
#
# 旧设计在每个折的整个训练窗口上拟合一次 theta，再从同一窗口的起点向前运行模型。这意味着每一条训练行都含有用其未来数据估计的参数。以 etfs 的折 0 为例，最早几行的参数用到了往后 9.8 年的数据；而每一条验证行的参数仅根据其过去估计。结果是同一列在训练和评分时代表了不同版本的特征。这不会触发异常，因为单个折内的行仍然彼此一致，产物也没有记录估计窗口。
#
# `walk_forward_feature` 推广了 cme_futures 的 ARIMA 原先已采用的设计：先经过预热期再拟合，持续输出到下一次重估，使用截至那一刻的全部数据重新拟合，随后继续向前推进。估计的边界由重估计划决定，不再由折决定，因此产物也无须折列。每个（实体，时间戳）只有一个值，以后无论哪个折选中这行，得到的值都相同。


def _assert_one_series_in_time_order(timestamps: np.ndarray | pl.Series, n_obs: int) -> None:
    # 中文说明
    # 一次向前遍历只接受单个实体的数据，且必须从最早的行开始。
    #
    # ``walk_forward_feature`` 用第 *i* 行之前的数据生成该行的特征值，因此“之前”必须表示时间更早，而传入的数值数组本身无法保证这一点。所有已转换的第 04 阶段笔记本都先按实体和时间戳排序，再按实体分组。引入本检查之前，六个案例中已拟合特征的正确性完全依赖这一约定。数据框未排序，或一次分组意外混入两只证券，都会导致用打乱的历史估计特征，却不会报错，因为无论行以何种顺序传入，看到的都是一块浮点数。
    #
    # 完整的检查只有一项：时间严格递增。乱序序列总会在某处倒退；拼接两个实体的数据，其时间通常会在接缝处倒退。若一个实体的历史在另一个开始前就已结束，接缝不一定倒退；真实面板往往仍含重叠时间，此时下面的相同时间戳检查同样会拦住它。一次遍历中也不允许时间戳重复：两行之间若排不出先后，就无从判断估计其中一行的参数时能否使用另一行。
    """Refuse a walk over anything but one entity's rows, earliest first.

    ``walk_forward_feature`` emits a value for row *i* from the rows before it, so "before" has
    to mean earlier in time. Nothing in the array it is handed says so. Every converted stage-04
    notebook sorts by entity and timestamp and then partitions, and until this guard the
    correctness of six case studies' fitted features rested on that discipline alone: an
    unsorted frame, or a partition that returned two securities in one group, produced a feature
    fitted on scrambled history and raised nothing, because a block of floats is a block of
    floats whatever order its rows arrived in.

    Strict increase is the whole test, and it covers both failures. A shuffled series steps
    backwards somewhere. Two entities concatenated step backwards at the seam - and if they do
    not, because one entity's history ends before the other's begins, the equal-timestamp case
    below still catches the overlap that a real panel has. A duplicate timestamp inside one walk
    is refused rather than tolerated: two rows the schedule cannot order are two rows it cannot
    say which of them the other's parameters were allowed to see.
    """
    values = timestamps.to_numpy() if isinstance(timestamps, pl.Series) else np.asarray(timestamps)
    if values.ndim != 1:
        raise ValueError(f"timestamps must be one-dimensional, got shape {values.shape}")
    if len(values) != n_obs:
        raise ValueError(
            f"timestamps carries {len(values):,} entries for a {n_obs:,}-row series; it must "
            "carry the decision time of every row, in the same order"
        )
    if n_obs < 2:
        return
    # 对于 polars 返回的 datetime 和 date 数据类型，并非所有 numpy 版本都支持 `np.diff`；此外，整数索引在这里也是合法的时间轴。直接逐对比较不依赖数据类型，对以上各种情况含义都相同。
    ordered = values[1:] > values[:-1]
    if not bool(np.all(ordered)):
        first = int(np.argmin(ordered))
        raise ValueError(
            f"timestamps do not strictly increase: entry {first + 1:,} is {values[first + 1]!r} "
            f"against {values[first]!r} at entry {first:,}. walk_forward_feature emits each "
            "value from the rows before it, so the rows must be one entity's, earliest first. "
            "Sort by the time column within the entity, and partition so one call sees one "
            "entity."
        )


def refit_boundaries(n_obs: int, burnin: int, refit_every: int) -> list[tuple[int, int]]:
    # 中文说明
    # 在 ``n_obs`` 个观测上向前遍历一次所用的 ``(fit_end, emit_end)`` 索引对。
    #
    # ``fit_end`` 是不包含在内的右端点，因此区块参数由 ``obs[:fit_end]`` 估计，随后用于 ``obs[fit_end:emit_end]``。任何观测都不会参与拟合用来描述它自身的模型。最初的 ``burnin`` 个观测不属于任何输出区块：它们用于第一次估计，自身没有特征值。
    #
    # 若历史不足以进行哪怕一次拟合，就返回空列表。这是序列本身的情况，调用方应为整个序列输出空值。
    """``(fit_end, emit_end)`` index pairs for one walk over ``n_obs`` observations.

    ``fit_end`` is exclusive, so a block's parameters are estimated from ``obs[:fit_end]`` and
    then speak for ``obs[fit_end:emit_end]`` - no observation is ever used to fit the model that
    describes it. The first ``burnin`` observations are in no block: they pay for the first
    estimate and carry no feature value.

    Returns an empty list when there is not enough history to fit even once, which is a
    statement about the series and not an error. The caller emits nulls for the whole of it.
    """
    if burnin < 1:
        raise ValueError(f"burnin must be at least 1, got {burnin}")
    if refit_every < 1:
        raise ValueError(f"refit_every must be at least 1, got {refit_every}")
    if n_obs <= burnin:
        return []
    return [
        (fit_end, min(fit_end + refit_every, n_obs))
        for fit_end in range(burnin, n_obs, refit_every)
    ]


def walk_forward_feature(
    X: np.ndarray,
    *,
    timestamps: np.ndarray | pl.Series,
    burnin: int,
    refit_every: int,
    fit: Callable[[np.ndarray], Any],
    apply: Callable[[Any, np.ndarray], np.ndarray],
    n_features: int,
    window: int | None = None,
    freeze_after: int | None = None,
    on_fit_error: str = "raise",
    apply_scope: str = "prefix",
) -> np.ndarray:
    # 中文说明
    # 在一个序列上输出已拟合特征，按预设时间重估参数。
    #
    # ``fit(X_train)`` 返回 ``apply`` 所需的对象。``apply(model, X_prefix)`` 让已拟合模型在 ``X_prefix`` 上向前运行，对每条输入行返回一行；最终只保留当前区块内的行。因此 ``apply`` 可以使用截至每一行的全部信息，但不得读取所获数据末尾之后的内容。
    #
    # 使用扩展估计窗口时，``window`` 取 ``None``，每次重估都能看到全部已有历史；cme_futures 的 ARIMA 就采用这种方法。如果预计模型参数会漂移，也可以传入整数，指定滚动估计窗口的观测数。
    #
    # ``freeze_after`` 指定一个停止重估的索引，过了该位置就持续沿用最后一次拟合的参数。它专用于留出期：无论周围的递推多么符合因果约束，只要在留出期的交易时段重新拟合了系数，这组参数就已经用到了留出数据。因此整个留出期都应采用开始之前最后一次估得的系数。cme_futures 的 ARIMA 已经通过第二次 ``refit=False`` 遍历作了这种区分。
    #
    # 若某一次估计未收敛，``on_fit_error="skip"`` 会让该区块保持空值，并沿用此前的参数继续向前。默认做法是抛出异常，因为一个在大部分区块上都无法拟合的模型，无法提供可用的特征。
    #
    # ``apply_scope`` 决定交给 ``apply`` 的序列长度。默认值 ``"prefix"`` 适用于递推模型：GARCH 或卡尔曼滤波器必须从序列开头一直运行到当前区块，因此会收到 ``X[:emit_end]``，每条输入对应一条返回行。对只由当前行和参数决定输出值的模型，``"block"`` 仅传入 ``X[fit_end:emit_end]``，并要求返回同样多的行。
    #
    # 两种选择的差别在于计算成本。使用 ``"prefix"`` 时，遍历总共要传出 ``sum(emit_end)`` 行，随序列长度呈二次增长。在实践中，只有将 ``refit_every`` 设得足够大，计算量才受得住。nasdaq100_microstructure 的 HAR 回归对每只证券的 174,000 根行情柱逐根重估；采用前缀形式需要 ``apply`` 生成 1.5e10 行，最终只保留 174,000 行。使用 ``"block"`` 时，请求的恰好就是最终输出的那些行。
    #
    # ``timestamps`` 给出 *X* 中每行的决策时间。它必须提供，因为只有它能区分按时间向前遍历和遍历乱序数组。函数看到的其余内容只是一块 ``(n_obs, n_features)`` 形状的浮点数，无法判断它属于单个实体还是两个实体拼接而成，也无法分辨数据框是否排过序。上述所有保证都涉及时间，而数组本身没有携带这种信息。检查要求 *timestamps* 严格递增，这能拦住乱序输入，也能拦住时间戳在接缝处倒退的两个实体拼接序列。过去，防止重估计划在打乱的历史上拟合特征，只有调用方的 ``sort`` 或 ``partition_by`` 两道约定。
    #
    # 返回 ``(len(X), n_features)``，无可用参数的位置填 ``np.nan``：开头的预热期总是如此，被跳过的区块也是如此。
    #
    # :raises ValueError: 若 *timestamps* 的条目没有与 *X* 的行一一对应，或其时间没有严格递增，则抛出此异常。
    """Emit a fitted feature over one series, refitting on a schedule instead of per fold.

    ``fit(X_train)`` returns whatever object ``apply`` needs. ``apply(model, X_prefix)`` runs the
    fitted model forward over ``X_prefix`` and returns one row per input row; only the rows of
    the current block are kept, so ``apply`` may condition on everything up to each row and must
    not read past the end of what it is handed.

    ``window`` is ``None`` for an expanding estimation window - every refit sees the whole
    history, which is what cme_futures' ARIMA does - or an integer for a rolling one of that many
    observations, for a model whose parameters are expected to drift.

    ``freeze_after`` is the index past which the walk stops re-estimating and keeps applying the
    last parameters it fitted. It exists for the holdout: a coefficient refitted on holdout
    sessions is a parameter estimated on the holdout however causal the recursion around it
    looks, so the last estimate before the holdout opens is the one that speaks for all of it.
    cme_futures' ARIMA already draws this distinction with a second ``refit=False`` walk.

    ``on_fit_error="skip"`` leaves a block null and carries on with the previous parameters where
    a single estimate fails to converge; the default raises, because a model that cannot be
    fitted on most of its blocks is not a feature.

    ``apply_scope`` says how much of the series ``apply`` is handed. ``"prefix"`` is the default
    and the recursive case: a GARCH or Kalman filter has to run from the start of the series to
    reach the block, so it gets ``X[:emit_end]`` and returns one row per input row. ``"block"``
    hands it ``X[fit_end:emit_end]`` and asks for that many rows, for a model whose emitted value
    at a row is a function of that row and the parameters alone.

    That distinction is a cost, not a preference. Under ``"prefix"`` the walk hands out
    ``sum(emit_end)`` rows, which is quadratic in the length of the series and only bounded in
    practice by ``refit_every`` being large. nasdaq100_microstructure refits its HAR regression at
    every bar over 174,000 bars per symbol, where the prefix form asks ``apply`` to produce 1.5e10
    rows for the 174,000 it keeps. ``"block"`` asks for exactly the rows the walk emits.

    ``timestamps`` is the decision time of each row of *X*, and it is required rather than
    optional because it is the only thing here that can tell a walk forward from a walk over a
    shuffled array. Everything else this function sees is a bare ``(n_obs, n_features)`` block of
    floats: it cannot tell one entity's series from two concatenated, nor a sorted frame from an
    unsorted one, so every guarantee above is a statement about time that the array does not
    carry. The check is that *timestamps* strictly increases. That refuses the unsorted call, and
    it refuses the concatenation of two entities as well, whose timestamps step backwards at the
    seam - the two ways a caller's ``sort`` or ``partition_by`` has been the only thing standing
    between this schedule and a feature fitted on scrambled history.

    Returns ``(len(X), n_features)`` with ``np.nan`` wherever no parameters were available: the
    burn-in prefix always, and any skipped block.

    :raises ValueError: if *timestamps* does not carry one entry per row of *X*, or does not
        strictly increase.
    """
    if on_fit_error not in ("raise", "skip"):
        raise ValueError(f"on_fit_error must be 'raise' or 'skip', got {on_fit_error!r}")
    if apply_scope not in ("prefix", "block"):
        raise ValueError(f"apply_scope must be 'prefix' or 'block', got {apply_scope!r}")
    _assert_one_series_in_time_order(timestamps, len(X))
    out = np.full((len(X), n_features), np.nan, dtype=float)
    frozen: Any = None
    for fit_end, emit_end in refit_boundaries(len(X), burnin, refit_every):
        if freeze_after is not None and fit_end > freeze_after:
            if frozen is None:
                continue
            model = frozen
        else:
            fit_start = 0 if window is None else max(0, fit_end - window)
            try:
                model = fit(X[fit_start:fit_end])
            except Exception:
                if on_fit_error == "raise":
                    raise
                continue
            frozen = model
        start = 0 if apply_scope == "prefix" else fit_end
        values = np.asarray(apply(model, X[start:emit_end]), dtype=float)
        if len(values) != emit_end - start:
            raise ValueError(
                f"apply returned {len(values)} rows for a {emit_end - start}-row "
                f"{apply_scope}; it must return one row per input row so the block slice "
                "below lines up"
            )
        out[fit_end:emit_end] = values[fit_end - start :].reshape(emit_end - fit_end, n_features)
    return out
