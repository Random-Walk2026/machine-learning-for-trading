# 中文说明
# 每次用迭代法拟合潜在因子模型时，都会记录收敛判定结果。只要一组拟合中有一折未收敛，运行器就会拒绝注册整组结果。
#
# `_require_ipca_convergence` 读取 ``converged`` 标志，而只有 ``library_bridge`` 的 IPCA 分支才会写入该标志。SDF、CAE 和 SAE 分支此前都不写入这一标志，因此，即使一次拟合始终未能识别出因子，其结果仍会被注册，预测值也会纳入总体。`require_complete` 和笔记本中的 IC 表都能通过检查，问题在发生时并未显现。
#
# 收敛判定对各模型的含义有所不同，下面的测试分别说明了各自的判据。IPCA 报告交替最小二乘法是否在 ``tol`` 指定的容差内收敛。三个采用梯度下降法的模型都没有这样的容差。SAE 只拟合几步时，训练损失常常在最后一步上升。因此，对这三个模型能检查的是最终目标函数值是否有限，对 SDF 还要检查最终夏普比率是否有限。目标函数值的变化量仅作为诊断信息记录，特意不纳入通过条件。
"""Every iterative latent-factor fit records a convergence determination, and the runner
refuses a cohort that did not converge.

`_require_ipca_convergence` reads a ``converged`` flag that only the IPCA branch of
``library_bridge`` writes. The SDF, CAE and SAE branches wrote no such flag, so a fit that
never identified registered, its predictions entered the population, and `require_complete`
and the notebook's IC table both passed - the failure was invisible at the point where it
happened.

The determination is not the same statement for every model and these tests say which is
which. IPCA reports whether its alternating least squares settled within ``tol``. The three
gradient-descent models have no such tolerance - SAE's training loss routinely rises on the
last step of a short fit - so what is checkable there is that the fit produced a finite
terminal objective, and for SDF a finite terminal Sharpe as well. A delta is recorded as a
diagnostic and is deliberately not gated on.
"""

from __future__ import annotations

import numpy as np
import pytest

from case_studies.utils.latent_factors import library_bridge
from case_studies.utils.latent_factors.cv import _require_fit_convergence


def _panel(seed: int = 0) -> tuple[np.ndarray, ...]:
    rng = np.random.default_rng(seed)
    chars_train = rng.normal(size=(24, 6, 3)).astype(np.float32)
    returns_train = (rng.normal(size=(24, 6)) * 0.01).astype(np.float32)
    chars_val = rng.normal(size=(8, 6, 3)).astype(np.float32)
    returns_val = (rng.normal(size=(8, 6)) * 0.01).astype(np.float32)
    return chars_train, returns_train, chars_val, returns_val


def test_a_diverged_tail_is_not_hidden_by_an_earlier_finite_objective() -> None:
    # 中文说明
    # 最终目标函数值取最后一次记录的值，而非最后一个有限值。
    #
    # `_latest_sdf_sharpe` 从后向前查找有限值，因此，即使一次拟合最终得到 NaN，报告的仍是发散前的夏普比率。如果收敛判定也采用同样的读取方式，就会把这次拟合判为已收敛，与实际情况恰好相反。
    """The terminal objective is the last one recorded, not the last finite one.

    `_latest_sdf_sharpe` scans backwards for a finite value, so a fit that ran to NaN reports
    the Sharpe from before it diverged. A convergence determination read the same way would
    call that fit converged, which is the opposite of what happened.
    """
    history = [
        {"epoch": 1.0, "train_loss": 0.5},
        {"epoch": 2.0, "train_loss": 0.4},
        {"epoch": 3.0, "train_loss": float("nan")},
    ]
    determination = library_bridge.fit_convergence(history)
    assert determination["converged"] is False
    assert np.isnan(determination["terminal_objective"])
    assert determination["iterations"] == 3


def test_the_cae_validation_summary_entry_is_not_the_terminal_objective() -> None:
    # 中文说明
    # CAE 在各检查点的记录之后追加一条 ``validation_best`` 记录，其中包含 ``val_loss``，但没有 ``train_loss``。如果从最后一条记录读取目标函数值，就会把每次 CAE 拟合都报告为未产生目标函数值。
    """CAE appends a ``validation_best`` entry after its per-checkpoint ones, and that entry
    carries ``val_loss`` and no ``train_loss``. Reading the objective off the last entry
    would report every CAE fit as having produced none."""
    history = [
        {"epoch": 5.0, "train_loss": 0.3},
        {"epoch": 10.0, "train_loss": 0.2},
        {"epoch": 0.0, "checkpoint": "validation_best", "val_loss": 0.1},
    ]
    determination = library_bridge.fit_convergence(history)
    assert determination["converged"] is True
    assert determination["terminal_objective"] == pytest.approx(0.2)
    assert determination["objective_delta"] == pytest.approx(-0.1)
    assert determination["iterations"] == 2


def test_a_rising_objective_still_converges() -> None:
    # 中文说明
    # 这次 SAE 拟合只有几步，最后一步的损失高于前一步。如果用损失变化量判定是否通过，就会拒绝一次正常的拟合，因此只记录变化量，不用它判定是否通过。
    """A short SAE fit ends on a higher loss than the step before it. Gating on the delta
    would refuse a fit that is fine, so the delta is recorded and not gated on."""
    history = [
        {"epoch": 1.0, "train_loss": 1.61},
        {"epoch": 2.0, "train_loss": 1.44},
        {"epoch": 3.0, "train_loss": 1.64},
    ]
    determination = library_bridge.fit_convergence(history)
    assert determination["converged"] is True
    assert determination["objective_delta"] == pytest.approx(0.2)


def test_an_empty_history_never_converges() -> None:
    determination = library_bridge.fit_convergence([])
    assert determination["converged"] is False
    assert determination["terminal_objective"] is None
    assert determination["objective_delta"] is None
    assert determination["iterations"] == 0


def test_the_sdf_criterion_also_requires_a_finite_terminal_sharpe() -> None:
    # 中文说明
    # 如果损失有限，但夏普比率不是有限值，那么这次拟合要报告的夏普比率就没有定义。同一份拟合历史可以通过不要求夏普比率的判据。
    """A finite loss with a non-finite Sharpe is a fit whose reported statistic does not
    exist. The same history passes the criterion that does not ask for one."""
    history = [
        {"epoch": 1.0, "phase": "conditional", "train_loss": 0.4, "train_sharpe": 0.2},
        {"epoch": 2.0, "phase": "conditional", "train_loss": 0.3, "train_sharpe": float("nan")},
    ]
    assert library_bridge.fit_convergence(history, require_finite_sharpe=True)["converged"] is False
    assert library_bridge.fit_convergence(history)["converged"] is True


def test_a_real_sdf_fit_records_its_convergence_determination() -> None:
    chars_train, returns_train, chars_val, returns_val = _panel()
    _, extras = library_bridge.run_sdf_fold_with_library(
        chars_train,
        returns_train,
        chars_val,
        returns_val,
        n_epochs_unc=3,
        n_epochs_moment=2,
        n_epochs_cond=3,
        checkpoint_epochs=[3],
        beta_n_epochs=3,
        beta_checkpoint_epochs=[3],
        beta_default_checkpoint=3,
        output_mode="weights",
        seed=1,
    )
    assert extras["converged"] is True
    assert extras["convergence_criterion"] == "finite_terminal_objective_and_sharpe"
    assert np.isfinite(extras["terminal_objective"])
    assert np.isfinite(extras["terminal_sharpe"])
    assert extras["iterations"] == 6


def test_a_real_cae_fit_records_its_convergence_determination() -> None:
    chars_train, returns_train, chars_val, returns_val = _panel()
    _, extras = library_bridge.run_cae_fold_with_library(
        chars_train,
        returns_train,
        chars_val,
        returns_val,
        n_factors=2,
        n_epochs=3,
        checkpoint_interval=None,
        checkpoint_epochs=[3],
        seed=1,
    )
    assert extras["converged"] is True
    assert extras["convergence_criterion"] == "finite_terminal_objective"
    assert np.isfinite(extras["terminal_objective"])


def test_a_real_sae_fit_records_its_convergence_determination() -> None:
    chars_train, returns_train, chars_val, returns_val = _panel()
    _, extras = library_bridge.run_sae_fold_with_library(
        chars_train,
        returns_train,
        chars_val,
        returns_val,
        n_epochs=3,
        checkpoint_interval=None,
        checkpoint_epochs=[3],
        seed=1,
    )
    assert extras["converged"] is True
    assert extras["convergence_criterion"] == "finite_terminal_objective"
    assert np.isfinite(extras["terminal_objective"])


@pytest.mark.parametrize("model_name", ["sdf", "cae", "sae", "ipca"])
def test_the_guard_refuses_a_cohort_a_fold_did_not_converge_in(model_name: str) -> None:
    with pytest.raises(RuntimeError, match=r"folds \[2\].*refusing to register"):
        _require_fit_convergence(
            model_name,
            [{"fold_id": 1, "converged": True}, {"fold_id": 2, "converged": False}],
        )


@pytest.mark.parametrize("model_name", ["sdf", "cae", "sae"])
def test_the_guard_refuses_a_cohort_that_recorded_no_determination(model_name: str) -> None:
    # 中文说明
    # 如果运行器不再写入该标志，就必须明确报错，以免收敛检查悄然失效。IPCA 不在此测试之列，因为其分支将标志缺失视为拟合未收敛，历史附加信息也是按这一约定写入的。
    """A runner that stops writing the flag must fail loudly rather than silently lose the
    guard. IPCA is excluded: its branch treats an absent flag as a fit that did not settle,
    and that reading is what the historical extras were written under."""
    with pytest.raises(RuntimeError, match="no convergence determination"):
        _require_fit_convergence(model_name, [{"fold_id": 0}])


def test_the_guard_leaves_pca_alone() -> None:
    # 中文说明
    # PCA 是一种确定性分解，没有需要判定收敛的迭代过程，因此它不记录收敛判定结果，也不应要求它提供这一结果。
    """PCA is a deterministic decomposition with nothing to converge, so it records no
    determination and must not be asked for one."""
    _require_fit_convergence("pca", [{"fold_id": 0}])


def test_the_determination_never_reaches_the_training_identity() -> None:
    # 中文说明
    # 收敛判定说明的是一次拟合进行得怎样，而非拟合的是什么。
    #
    # `computation` 整体参与哈希计算，因此向其中加入一个键就会改变所有注册表中每条已注册记录的标识。`_apply_latent_factor_runtime_spec` 从第一折的附加信息中只复制固定白名单上的键，收敛判定的各个键都不在其中。本测试确保这一点，因为只要把其中一个键加入白名单，四个案例研究就都需要重新拟合，影响远超诊断本身。
    """A convergence determination says how a fit went, not what was fitted.

    `computation` is hashed whole, so a key that reaches it reprices every registered row in
    every registry. `_apply_latent_factor_runtime_spec` copies a fixed allowlist out of the
    first fold's extras, and none of the determination's keys is on it - this pins that,
    because adding one there is a refit of four case studies rather than a diagnostic.
    """
    from case_studies.utils.latent_factors.cv import _apply_latent_factor_runtime_spec

    determination = library_bridge.fit_convergence(
        [{"epoch": 1.0, "train_loss": 0.4, "train_sharpe": 0.2}],
        require_finite_sharpe=True,
    )

    def _spec(fold_extras: list[dict]) -> dict:
        return _apply_latent_factor_runtime_spec(
            spec={
                "family": "latent_factors",
                "config_name": "sdf",
                "label": "fwd_ret_1m",
                "params": {"n_factors": 3},
                "seed": 42,
            },
            model_name="sdf",
            n_factors=3,
            n_epochs=2,
            model_kwargs={},
            fold_extras=fold_extras,
            feature_names=["a", "b"],
            splits=[{"fold": 0}],
            task_type="regression",
            class_values=None,
            eval_label_col=None,
            input_digest="deadbeef",
            macro_digest=None,
            runtime_spec={"device": "cpu"},
        )

    base = {"fold_id": 0, "checkpoint_epochs": [0, 5], "output_mode": "weights"}
    assert _spec([base]) == _spec([{**base, **determination}])
