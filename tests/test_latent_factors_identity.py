# 中文说明
# 潜在因子模型运行器声明的版本及其所代表的拟合结果。
#
# 每个潜在因子模型的训练标识都使用 ``LATENT_ADAPTER_VERSION`` 和五个模型各自对应的版本号中的相应一项，取代对十四个文件整体计算的 SHA-256 摘要。原来的摘要方案有两处行不通。在 ``panel.py`` 中改一条注释，就会使所有已注册的潜在因子模型记录失效。它还将各模型耦合在一起，以至于改动 SAE 就会引发 IPCA 重新拟合。声明的版本是否可信，取决于如何检验它，本文件就负责这项检验。
#
# 下面的测试用各自的拟合结果为 PCA、IPCA、CAE 和 SAE 设定了基准。SDF 没有这样的基准，因为截至撰写时，单次拟合的开销对单元测试来说仍然过高。因此，SDF 的版本虽已声明并在调度时使用，其行为却没有基准约束。即使其行为悄然改变，这里的测试也不会失败。
"""The latent-factor runners' declared versions, and the fitted results they stand for.

``LATENT_ADAPTER_VERSION`` and the five per-model versions sit in every latent training identity in
place of a SHA-256 of fourteen files. The digest was unworkable twice over: a comment in
``panel.py`` invalidated every registered latent row, and it coupled the models to each other, so
an SAE change refit IPCA. A declared version is only worth what checks it, which is this file.

PCA, IPCA, CAE and SAE are pinned against a fitted result below. SDF is not: a fit is not cheap
enough for a unit test at the time of writing, so its version is declared and dispatched but its
behaviour is unpinned, and a silent change to it would not fail here.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from case_studies.utils.latent_factors.adapter import _source_identity
from case_studies.utils.latent_factors.cae import run_cae_fold
from case_studies.utils.latent_factors.cv import (
    _MODEL_RUNNERS,
    _apply_latent_factor_runtime_spec,
)
from case_studies.utils.latent_factors.ipca import run_ipca_fold
from case_studies.utils.latent_factors.pca import run_pca_fold
from case_studies.utils.latent_factors.sae import run_sae_fold
from case_studies.utils.latent_factors.versions import (
    LATENT_ADAPTER_VERSION,
    LATENT_MODEL_VERSIONS,
    latent_model_version,
)

PINNED_VERSIONS = {
    "latent_adapter": 1,
    "pca": 1,
    "ipca": 1,
    "cae": 1,
    "sae": 2,
    "sdf": 1,
}
PINNED_IPCA_PREDICTIONS = "0be530a116515880"
PINNED_CAE_PREDICTIONS = "82a8721e8c074459"
PINNED_SAE_PREDICTIONS = "01594687acc5416c"
SAE_BATCH = 64

N_DATES, N_ASSETS, N_CHARS, N_FACTORS = 24, 12, 4, 2


def _digest(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array, dtype=np.float64).tobytes()).hexdigest()[:16]


@pytest.fixture
def panel() -> dict[str, np.ndarray]:
    # 中文说明
    # 一个小型平衡面板。对其形状的唯一要求是保持固定。
    """A small balanced panel. Its shape matters only in that it stays fixed."""
    rng = np.random.default_rng(0)
    loadings = rng.standard_normal((N_CHARS, N_FACTORS))

    def block(n_dates: int) -> tuple[np.ndarray, np.ndarray]:
        chars = rng.standard_normal((n_dates, N_ASSETS, N_CHARS))
        factors = rng.standard_normal((n_dates, N_FACTORS))
        returns = np.einsum("tnc,cf,tf->tn", chars, loadings, factors)
        return chars, returns + 0.1 * rng.standard_normal((n_dates, N_ASSETS))

    chars_train, returns_train = block(N_DATES)
    chars_val, returns_val = block(N_DATES // 2)
    return {
        "chars_train": chars_train,
        "returns_train": returns_train,
        "chars_val": chars_val,
        "returns_val": returns_val,
    }


class TestWhatEntersTheIdentity:
    def test_the_identity_declares_versions_rather_than_source_digests(self) -> None:
        # 中文说明
        # 如果这里出现长度为 64 个字符的十六进制字符串，就说明又用上了对源代码计算哈希的方案。
        """A 64-character hex string here means the source-hashing scheme came back."""
        identity = _source_identity("pca")

        assert identity["latent_adapter"] == LATENT_ADAPTER_VERSION
        assert not any(isinstance(value, str) and len(value) == 64 for value in identity.values())

    def test_it_covers_the_shared_machinery_and_the_one_model_being_fitted(self) -> None:
        assert set(_source_identity("ipca")) == {"latent_adapter", "latent_model"}

    def test_every_model_the_runner_dispatches_to_declares_a_version(self) -> None:
        # 中文说明
        # 如果某个可通过 `_MODEL_RUNNERS` 调用的模型没有声明版本，拟合时使用的标识就不会包含该模型的任何信息。
        """A model reachable through `_MODEL_RUNNERS` with no declared version would fit under an
        identity that describes nothing about it."""
        for model_name in _MODEL_RUNNERS:
            assert isinstance(latent_model_version(model_name), int)

    def test_an_undeclared_model_is_refused_rather_than_given_a_default(self) -> None:
        with pytest.raises(KeyError):
            latent_model_version("no_such_model")

    def test_bumping_one_models_version_leaves_the_others_untouched(self, monkeypatch) -> None:
        # 中文说明
        # 旧方案的缺陷在于对十四个文件共用一个摘要，因此修改 sae.py 也会改变 IPCA 的所有训练标识。两个模型的版本号是否相同并不重要；必须保证的是，更改其中一个模型的版本时，只有它自身的训练标识会改变。
        """The defect this replaces: one digest over fourteen files meant an edit to sae.py moved
        every IPCA identity too. Two models sharing a version number is not the point - what has
        to hold is that changing one of them changes only its own identities."""
        before = {name: _source_identity(name) for name in _MODEL_RUNNERS}
        monkeypatch.setitem(LATENT_MODEL_VERSIONS, "sae", LATENT_MODEL_VERSIONS["sae"] + 1)
        after = {name: _source_identity(name) for name in _MODEL_RUNNERS}

        assert after["sae"] != before["sae"]
        assert {k: v for k, v in after.items() if k != "sae"} == {
            k: v for k, v in before.items() if k != "sae"
        }


class TestTheDeclaredVersions:
    # 中文说明
    # 如果下面的某个基准值发生变化，就说明相应运行器现在产生的结果与当前版本下每条已注册记录所代表的结果都不同。请提高该模型自身模块中的版本常量，并在同一次提交中更新基准值。
    """If a pin below moves, that runner produces different results than every row registered
    under its current version claims. Bump the version constant in the model's own module and
    update the pin in the same commit."""

    def test_the_declared_versions_match_what_this_file_pins(self) -> None:
        assert PINNED_VERSIONS["latent_adapter"] == LATENT_ADAPTER_VERSION
        assert PINNED_VERSIONS["pca"] == LATENT_MODEL_VERSIONS["pca"]
        assert PINNED_VERSIONS["ipca"] == LATENT_MODEL_VERSIONS["ipca"]
        assert PINNED_VERSIONS["cae"] == LATENT_MODEL_VERSIONS["cae"]
        assert PINNED_VERSIONS["sae"] == LATENT_MODEL_VERSIONS["sae"]
        assert PINNED_VERSIONS["sdf"] == LATENT_MODEL_VERSIONS["sdf"]

    def test_pca_forecasts_no_cross_section_on_a_zero_mean_panel(self, panel) -> None:
        # 中文说明
        # PCA 没有固定的摘要基准，因为在这组测试数据上没有值得固定的预测值。
        #
        # 实测每个预测值都不超过 5.3e-17，整个预测数组由同一行重复而成，标准差为 3.1e-17。这些微小数值只是浮点运算的舍入误差，并非预测信号。这样的结果符合预期，因为 `ExpandingMeanFactorForecaster` 用训练期因子收益率的均值作预测，而测试数据的因子抽自零均值正态分布，因此按此构造，每项资产的期望收益率都为零。
        #
        # 直到 2026-08-25，这里还把这些舍入误差的摘要用作固定基准。测试在当前工作树中通过，却在 `test-unit-image` 中未能通过 `'46f3b4d94810ba1f' == '4d62f4ceefc58141'` 这一比较。这正是用不含信号的数值作基准的后果。在 1e-17 这个量级，每一位都来自累积的舍入误差，因此两种 BLAS 实现的结果无法完全一致，但两者都没有错。这种基准也无法检出运行器的改动，因为无论运行器产生的是略有不同的近零值还是原来的近零值，从预测上看都没有区别。
        #
        # 现在的断言检验的是这条流水线在这里确实保证的行为：它能够运行，结果可复现，输出形状和掩码正确，且预测不呈现横截面差异。如果让测试数据中的因子具有非零均值，就能得到值得设为基准的实际预测，但也会改变本文件中的其他所有基准，因此这里没有这样做。
        """PCA has no pinned digest, because on this fixture it has nothing to pin.

        Measured: every predicted value comes out at 5.3e-17 or below, the whole
        forecast is one row repeated, and its standard deviation is 3.1e-17. That is
        floating-point dust, not a forecast, and it is correct - `ExpandingMeanFactorForecaster`
        predicts the mean training factor return, the fixture draws its factors from a
        zero-mean normal, so the expected return of every asset is zero by construction.

        A digest of that dust was pinned here until 2026-08-25. It passed in this
        worktree and failed in `test-unit-image` on
        `'46f3b4d94810ba1f' == '4d62f4ceefc58141'`, which is what a pin on values with
        no signal does: at 1e-17 every bit is accumulated rounding, so two BLAS
        implementations cannot agree and neither is wrong. It could not have caught a
        change to the runner either, because a runner producing a different zero would
        look identical to one producing the same zero.

        What is asserted instead is what the pipeline genuinely promises here: it runs,
        it is reproducible, it is shaped and masked correctly, and it forecasts no
        cross-section. Giving the fixture's factors a non-zero mean would make a real
        forecast worth pinning - it would also change every other pin in this file, so
        it is not done here.
        """
        predictions, _ = run_pca_fold(
            panel["chars_train"],
            panel["returns_train"],
            panel["chars_val"],
            panel["returns_val"],
            N_FACTORS,
        )
        again, _ = run_pca_fold(
            panel["chars_train"],
            panel["returns_train"],
            panel["chars_val"],
            panel["returns_val"],
            N_FACTORS,
        )
        array = np.asarray(predictions)

        assert np.array_equal(array, np.asarray(again), equal_nan=True), (
            "two PCA fits on one panel disagree, so LATENT_MODEL_VERSIONS['pca'] does not stand "
            "for a reproducible fit"
        )
        assert array.shape == panel["returns_val"].shape
        assert np.isfinite(array).all(), (
            "returns_val is finite throughout, so no prediction may be NaN"
        )
        assert np.abs(array).max() < 1e-9, (
            "PCA now forecasts a non-zero cross-section on a zero-mean factor panel. "
            "Either the forecaster stopped predicting the mean training factor return, "
            "or the fixture stopped drawing zero-mean factors - both change what every "
            "other pin in this file measures"
        )

    def test_ipca_reproduces_its_pinned_predictions(self, panel) -> None:
        predictions, _ = run_ipca_fold(
            panel["chars_train"],
            panel["returns_train"],
            panel["chars_val"],
            panel["returns_val"],
            N_FACTORS,
            max_iter=20,
        )

        assert _digest(np.asarray(predictions)) == PINNED_IPCA_PREDICTIONS, (
            "the IPCA runner now fits a different result; bump LATENT_MODEL_VERSIONS['ipca'] in "
            "case_studies/utils/latent_factors/ipca.py and update this pin in the same commit"
        )

    def test_cae_reproduces_its_pinned_predictions(self, panel) -> None:
        # 中文说明
        # 神经网络模型的运行器通过 `library_bridge` 调用底层库，因此这项测试既覆盖模型，也覆盖桥接层传递的关键字参数。SAE 此前正是在这里漏传了 `batch_size`，结果把整个面板当作一个批次进行训练。
        """The neural runners reach the library through `library_bridge`, so this covers the
        bridge's keyword arguments as well as the model - which is where the SAE lost its
        `batch_size` and trained on the whole panel in one batch."""
        checkpoints, _ = run_cae_fold(
            panel["chars_train"],
            panel["returns_train"],
            panel["chars_val"],
            panel["returns_val"],
            N_FACTORS,
            n_epochs=2,
            checkpoint_interval=1,
            device="cpu",
            seed=42,
        )

        stacked = np.concatenate([np.asarray(checkpoints[e]) for e in sorted(checkpoints)])
        assert _digest(stacked) == PINNED_CAE_PREDICTIONS, (
            "the CAE runner now fits a different result; bump LATENT_MODEL_VERSIONS['cae'] in "
            "case_studies/utils/latent_factors/cae.py and update this pin in the same commit"
        )

    def test_sae_reproduces_its_pinned_predictions(self, panel) -> None:
        checkpoints, _ = run_sae_fold(
            panel["chars_train"],
            panel["returns_train"],
            panel["chars_val"],
            panel["returns_val"],
            N_FACTORS,
            n_epochs=2,
            checkpoint_interval=1,
            batch_size=SAE_BATCH,
            device="cpu",
            seed=42,
        )

        stacked = np.concatenate([np.asarray(checkpoints[e]) for e in sorted(checkpoints)])
        assert _digest(stacked) == PINNED_SAE_PREDICTIONS, (
            "the SAE runner now fits a different result; bump LATENT_MODEL_VERSIONS['sae'] in "
            "case_studies/utils/latent_factors/sae.py and update this pin in the same commit"
        )

    def test_the_sae_batch_size_reaches_the_library(self, panel) -> None:
        # 中文说明
        # sae 条目的版本号为 2，原因是此前有这样一个缺陷。`run_sae_fold_with_library` 构建 `SAEConfig` 时漏传了 `batch_size`，于是采用库的默认值 `None`，把整个面板当作一个批次进行训练。在其中一折，仅内存分配量就达 21.72 GiB，导致一张 24 GB 显卡在训练时显存耗尽。仅靠固定的预测基准无法检出这个参数是否再次漏传，因为测试面板小于默认批量大小，传与不传都会得到相同的训练结果。真正能确保这个关键字参数传到底层库的，是用两种批量大小训练，并要求两者的拟合结果不同。
        """The defect behind the sae entry sitting at 2: `run_sae_fold_with_library` built its
        `SAEConfig` without `batch_size`, so it took the library default of `None` and trained on
        the whole panel in one batch - 21.72 GiB of allocations and an OOM on a 24 GB card at one
        fold. A pin alone would not catch a re-omission, because this panel is smaller than the
        default batch and would train identically either way. Two batch sizes that must disagree
        is what actually holds the keyword in place."""

        def fit(batch_size: int) -> np.ndarray:
            checkpoints, _ = run_sae_fold(
                panel["chars_train"],
                panel["returns_train"],
                panel["chars_val"],
                panel["returns_val"],
                N_FACTORS,
                n_epochs=2,
                checkpoint_interval=1,
                batch_size=batch_size,
                device="cpu",
                seed=42,
            )
            return np.concatenate([np.asarray(checkpoints[e]) for e in sorted(checkpoints)])

        minibatched = fit(SAE_BATCH)
        full_panel = fit(10 * N_DATES * N_ASSETS)

        assert not np.allclose(minibatched, full_panel), (
            "minibatched and full-batch SAE fits agree, so `batch_size` is not reaching the "
            "library and the OOM this guards against is back"
        )


class TestBothRegistrationPathsAgree:
    # 中文说明
    # 潜在因子模型的拟合结果可经两条路径写入注册表，只有两条路径都携带声明的版本号，版本声明才有意义。迁移后的路径经过 `adapter._source_identity`。旧的 `run_case_study_model` 路径在 `_apply_latent_factor_runtime_spec` 中构建训练规格，此前该规格既不包含运行器版本，也不包含 `batch_size`。使用旧路径的笔记本会匹配到版本提升前的训练哈希，直接从缓存中取出旧的全批量 SAE 预测，而不会重新拟合。恰恰在本该生效的地方，版本提升却不会被察觉。
    """A latent fit reaches the registry by two routes, and a declared version is only worth
    anything if both carry it. The migrated path goes through `adapter._source_identity`; the
    legacy `run_case_study_model` path builds its spec in `_apply_latent_factor_runtime_spec`,
    which carried neither the runner version nor `batch_size`. A notebook on that path would have
    matched its pre-bump training hash and served the old full-batch SAE predictions from cache
    rather than refitting - the bump would have been invisible exactly where it mattered."""

    @staticmethod
    def _legacy_spec(model_name: str, **model_kwargs):
        return _apply_latent_factor_runtime_spec(
            spec={
                "family": "latent_factors",
                "config_name": model_name,
                "label": "fwd_ret_1m",
                "params": {"n_factors": N_FACTORS},
                "seed": 42,
            },
            model_name=model_name,
            n_factors=N_FACTORS,
            n_epochs=2,
            model_kwargs=model_kwargs,
            fold_extras=[],
            feature_names=["a", "b"],
            splits=[{"fold": 0}],
            task_type="regression",
            class_values=None,
            eval_label_col=None,
            input_digest="deadbeef",
            macro_digest=None,
            runtime_spec={"device": "cpu"},
        )

    def test_the_legacy_path_records_the_declared_runner_version(self) -> None:
        spec = self._legacy_spec("sae")

        assert spec["params"]["runner_version"] == latent_model_version("sae")

    def test_a_version_bump_moves_the_legacy_spec(self, monkeypatch) -> None:
        before = self._legacy_spec("sae")
        monkeypatch.setitem(LATENT_MODEL_VERSIONS, "sae", LATENT_MODEL_VERSIONS["sae"] + 1)
        after = self._legacy_spec("sae")

        assert before != after, (
            "a runner version bump does not reach the legacy registration path, so a notebook on "
            "it would reuse pre-bump predictions from cache instead of refitting"
        )

    def test_a_version_bump_moves_both_paths_together(self, monkeypatch) -> None:
        # 中文说明
        # 版本声明之所以有意义，是因为两条路径都必须反映每一次版本提升。
        """The property that makes the declaration meaningful: neither route can miss a bump."""
        migrated_before, legacy_before = _source_identity("sae"), self._legacy_spec("sae")
        monkeypatch.setitem(LATENT_MODEL_VERSIONS, "sae", LATENT_MODEL_VERSIONS["sae"] + 1)

        assert _source_identity("sae") != migrated_before
        assert self._legacy_spec("sae") != legacy_before

    def test_the_legacy_path_separates_batch_sizes(self) -> None:
        # 中文说明
        # `batch_size` 会改变梯度，因此它属于训练标识，并非无关紧要的运行时细节。前面将 IPCA 求解器的控制参数纳入训练标识，也是出于同样的理由。
        """`batch_size` changes the gradients, so it is identity and not runtime trivia - the same
        argument the IPCA solver controls above it are included for."""
        assert self._legacy_spec("sae", batch_size=64) != self._legacy_spec("sae", batch_size=512)
