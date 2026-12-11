from __future__ import annotations

import json
import re
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd
import polars as pl
import pytest
import yaml

from case_studies.research import CausalResult, LabelDefinition, Study
from case_studies.utils import causal
from case_studies.utils.registry.specs import training_hash_from_spec
from tests.test_research_workspace import _seed_release

# 此处有意不定义 `_restore_output_root`。测试模块中同名的自动夹具会为模块的全部测试覆盖 `tests/conftest.py` 中的夹具。原本这里的副本会无条件移除 ML4T_OUTPUT_DIR，而会话级 `seeded_output_dir` 只设置它一次，所以后续整个工作进程都会失去该变量。conftest 中的夹具会恢复会话值。


def _causal_fixture(
    tmp_path,
    monkeypatch,
    entity: str = "symbol",
    label_buffer: str = "8H",
    label_horizon: str | None = None,
    treatment_window: int | None = 1,
):
    study = Study.open(
        "etfs", workspace=tmp_path / "workspace", release_root=_seed_release(tmp_path)
    )
    setup_path = study.root / "config" / "setup.yaml"
    # 此处的 `treatment` 是带有自身时间戳的逐行列，窗口应为一根柱。正式运行会拒绝未声明的窗口，因此显式给出，避免下方无关测试因此失败。要测试拒绝路径，可传入 treatment_window=None。
    causal_block = "causal:\n  treatment: treatment\n  confounders: [confounder]\n"
    if treatment_window is not None:
        causal_block += f"  treatment_window: {treatment_window}\n"
    setup_path.write_text(setup_path.read_text() + causal_block)
    if label_horizon is not None:
        # 通过 YAML 读写合并，而非在文件末尾追加。设置中已有 `labels`，第二个顶层 `labels:` 键会覆盖整个原值，连缓冲期也一起丢掉。
        setup = yaml.safe_load(setup_path.read_text())
        setup.setdefault("labels", {}).setdefault("horizons", {})["fwd_ret_8h"] = label_horizon
        setup_path.write_text(yaml.safe_dump(setup, sort_keys=False))
    rows = []
    for timestamp_index, timestamp in enumerate(
        pl.datetime_range(
            pl.datetime(2024, 1, 1),
            pl.datetime(2024, 1, 9, 16),
            interval="8h",
            eager=True,
            time_zone="UTC",
        )
    ):
        for symbol_index in range(6):
            rows.append(
                {
                    entity: f"S{symbol_index}",
                    "timestamp": timestamp,
                    "feature": float(symbol_index),
                    "treatment": float(symbol_index) + timestamp_index / 100,
                    "confounder": float(timestamp_index % 5),
                    "fwd_ret_8h": (symbol_index - 2.5) / 100 + timestamp_index / 10000,
                }
            )
    frame = pl.DataFrame(rows)
    label = study.labels.publish(
        LabelDefinition("fwd_ret_8h", "regression", label_horizon or label_buffer),
        frame.rename({entity: "symbol"}).select("symbol", "timestamp", "fwd_ret_8h"),
    )
    mds = SimpleNamespace(
        dataset=frame,
        feature_names=["feature", "treatment", "confounder"],
        # 解析器既投影要加载的列，也记录面板自身的列表，测试替身必须带齐两者。此处替代未经投影的面板，所以二者相同，只有调用方主动缩小加载范围时才有区别。
        panel_feature_names=["feature", "treatment", "confounder"],
        label_col="fwd_ret_8h",
        label_buffer=label_buffer,
        date_col="timestamp",
        entity_cols=[entity],
        input_lineage={
            "artifacts": {"financial": {"sha256": "features-v1", "size": 1}},
            "fingerprint": "fixture-v1",
        },
    )
    monkeypatch.setattr("utils.modeling.load_modeling_dataset", lambda *args, **kwargs: mds)
    monkeypatch.setattr(
        "utils.modeling.load_configs",
        lambda *args, **kwargs: [
            {
                "config_name": "dml",
                "family": "causal_dml",
                "n_folds": 5,
                "n_placebo": 100,
                "params": {"max_depth": 3, "max_iter": 50},
                "seed": 42,
            }
        ],
    )
    return study, label, frame


def test_causal_request_resolves_timing_gap_and_preview_identity(tmp_path, monkeypatch) -> None:
    study, label, _frame = _causal_fixture(tmp_path, monkeypatch)

    resolved = study.causal(
        method="dml",
        label=label.name,
        execution_tier="preview",
        preview_reductions={
            "max_samples": 240,
            "max_symbols": 6,
            "n_folds": 2,
            "n_placebo": 10,
        },
    ).resolve()
    computation = resolved.spec["computation"]

    assert resolved.spec["identity_version"] == 3
    assert computation["estimand"]["outcome"] == "fwd_ret_8h"
    assert computation["estimand"]["treatment"] == "treatment"
    assert computation["estimand"]["treatment_observed_at"] == "decision_timestamp"
    assert computation["refutation"]["temporal_gap_policy"] == "reset"
    assert computation["refutation"]["observation_cadence"] == "0 days 08:00:00"
    assert computation["analysis_population"]["n_rows"] <= 240
    assert computation["model"]["nuisance_params"]["max_iter"] == 50
    assert computation["preview_reductions"]["n_folds"] == 2


def test_canonical_causal_uses_the_full_declared_population(tmp_path, monkeypatch) -> None:
    study, label, frame = _causal_fixture(tmp_path, monkeypatch)

    canonical = study.causal(method="dml", label=label.name).resolve()
    preview = study.causal(
        method="dml",
        label=label.name,
        execution_tier="preview",
        preview_reductions={
            "max_samples": 60,
            "max_symbols": 6,
            "n_folds": 2,
            "n_placebo": 10,
        },
    ).resolve()

    canonical_population = canonical.spec["computation"]["analysis_population"]
    preview_population = preview.spec["computation"]["analysis_population"]
    # “完整”是指已声明面板扣除端点缓冲期。8 小时柱上设 8H 缓冲，须在夹具各标的上各扣一个观测。不能断言 `frame.height`，否则会将夹具末柱标签仍非空的特殊情况写进约定，而远期收益在末端不会如此。
    trimmed = frame.get_column("symbol").n_unique()
    assert canonical_population["n_rows"] == frame.height - trimmed
    assert canonical_population["max_samples"] == 0
    assert "preview_reductions" not in canonical.spec["computation"]
    assert preview_population["n_rows"] == 60
    assert preview_population["max_samples"] == 60
    assert canonical.identity != preview.identity


def _set_holdout_start(setup_path, value: str) -> None:
    setup_path.write_text(
        re.sub(
            r"holdout_start: *'?[^'\n]+'?",
            f"holdout_start: '{value}'",
            setup_path.read_text(),
        )
    )


def test_canonical_causal_population_stops_before_the_holdout_endpoint(
    tmp_path, monkeypatch
) -> None:
    # 中文说明
    # DML 样本在留出期前须保留一个结果跨度，无法保证时应拒绝估计。
    """The DML sample must end one outcome horizon before the holdout, and fail closed."""
    study, label, frame = _causal_fixture(tmp_path, monkeypatch)
    setup_path = study.root / "config" / "setup.yaml"

    # 夹具预置的 holdout_start（2024-01-11）晚于最后一行，封存本不产生影响。将它移入样本内部以测试边界。
    _set_holdout_start(setup_path, "2024-01-05")
    resolved = study.causal(method="dml", label=label.name).resolve()
    computation = resolved.spec["computation"]

    cutoff = datetime(2024, 1, 5, tzinfo=UTC) - timedelta(hours=8)
    expected = frame.filter(pl.col("timestamp") < cutoff)
    assert computation["estimand"]["holdout_endpoint_cutoff"] == cutoff.isoformat()
    assert computation["analysis_population"]["n_rows"] == expected.height
    # 封存必须实际删掉一些行，否则过滤器即使不起作用也能通过。
    assert 0 < expected.height < frame.height

    # 若留出期前数据为空，必须拒绝估计。
    _set_holdout_start(setup_path, "2023-12-01")
    with pytest.raises(ValueError, match="empty pre-holdout analysis frame"):
        study.causal(method="dml", label=label.name).resolve()


def test_causal_pins_the_thread_pool_and_records_it_in_identity(tmp_path, monkeypatch) -> None:
    # 中文说明
    # 只有固定线程数，才能逐位复现安慰剂循环。
    #
    # 导入时执行 `os.environ.setdefault("OMP_NUM_THREADS", "1")` 达不到目的，因为各笔记本先通过 case_studies.research 导入 sklearn，线程池已经建立。实测 OpenMP 池仍为 16。因此须在运行时设置并记录线程上限，使不同线程数的运行不能共享哈希。
    """The placebo loop is only bit-reproducible at a fixed thread count.

    `os.environ.setdefault("OMP_NUM_THREADS", "1")` at import does not achieve that: every
    notebook imports sklearn through case_studies.research first, so the pools are already
    built. Measured that way the openmp pool stays at 16. The limit therefore has to be
    applied at run time, and recorded, so two runs at different counts cannot share a hash.
    """
    study, label, _frame = _causal_fixture(tmp_path, monkeypatch)
    resolved = study.causal(method="dml", label=label.name).resolve()

    numerics = resolved.spec["computation"]["numerics"]
    assert numerics["thread_limit"] == causal.DML_THREAD_LIMIT
    assert numerics["deterministic_reduction"] is True

    # 线程上限必须纳入结果标识。只要线程数不同，就必须将两次运行登记为不同的结果，不能将它们视为同一结果的两种计算方式。
    other = deepcopy(resolved.spec)
    other["computation"]["numerics"]["thread_limit"] = causal.DML_THREAD_LIMIT + 1
    assert training_hash_from_spec(other) != training_hash_from_spec(resolved.spec)

    # 解析器负责把已记录的上限向下传递；run_dml_analysis 负责实际限制线程池，使直接调用它的代码也受约束，见 test_run_dml_analysis_pins_the_pool_for_direct_callers。
    passed: list[int] = []

    def capture(*args, **kwargs):
        passed.append(kwargs["thread_limit"])
        return {
            "dml_result": {
                "theta": 0.02,
                "se_hac": 0.01,
                "n_obs": 120,
                # `manual_dml_timeseries` 总会返回此值，`run_resolved_causal_request` 读取时不设默认值，避免字段缺失被悄悄写成 NULL。
                "covariance_type": "driscoll_kraay",
            },
            "p_value_hac": 0.04,
            "naive_effect": 0.03,
            "confounding_bias_pct": 50.0,
            "refutation": {"empirical_p": 0.1},
            "started_at": "2026-08-15T00:00:00+00:00",
            "elapsed_s": 1.0,
        }

    monkeypatch.setattr(causal, "run_dml_analysis", capture)
    study.causal(method="dml", label=label.name).run()

    assert passed == [causal.DML_THREAD_LIMIT], (
        f"resolver passed thread_limit={passed}, not [{causal.DML_THREAD_LIMIT}]"
    )


def test_manual_dml_timeseries_pins_the_pool_for_every_caller(monkeypatch) -> None:
    # 中文说明
    # 在线性或非线性辅助模型实际拟合处限制线程，使任何调用者都无法绕过。
    #
    # 六个案例的 DML 阶段直接调用 run_dml_analysis。第 15 章的 15_causal_estimation/03_econml_dml.py 和 04_dml_crypto_regime.py 另在九处直接调用 manual_dml_timeseries，未设 model_y/model_t，故使用默认的 HistGradientBoostingRegressor。它们都在这个模块之前导入 sklearn，所以 OMP_NUM_THREADS 的 setdefault 不起作用；但 cme_futures/12_model_analysis.py:1190 与 sp500_options/11_model_analysis.py:992 又告知读者辅助模型线程数已固定。
    #
    # 排除 Torch 自带的 OpenMP 运行时，它不参与这项计算，只报告 OMP_NUM_THREADS 的设置。2026-09-15 按 AGENTS.md 对与活动笔记本并行运行的任务规定的线程上限实测：进程有四个池，SciPy 的两个 OpenBLAS 副本各为 1，scikit-learn 的 libgomp 为 1，torch/lib/libgomp.so.1 为 2。辅助模型是 HistGradientBoostingRegressor，其实际用到的各池均已固定。若针对整个进程断言，则会误判。
    #
    # 其他测试也会改写该线程池。`torch.set_num_threads(1)` 会在进程余下期间固定它；三处从运行时规格取值：`tabular_dl.py:1720`、`deep_learning.py:461`、`latent_factors/library_bridge.py:60`。在同一进程设 OMP_NUM_THREADS=2 实测，`import torch` 后读数为 2，调用 `set_num_threads(1)` 后为 1。因此排除前，单独冷启动测试失败，其他测试文件先运行后却通过，这只能说明执行顺序，不能证明 `manual_dml_timeseries` 的行为。
    """The pin lives where the nuisance models are fitted, so no caller can bypass it.

    Six case-study DML stages call run_dml_analysis directly, and the chapter-15 notebooks
    15_causal_estimation/03_econml_dml.py and 04_dml_crypto_regime.py call
    manual_dml_timeseries themselves at nine sites, with model_y/model_t unset so they fit the
    default HistGradientBoostingRegressor. All of them import sklearn before this module, so
    the OMP_NUM_THREADS setdefault is inert for every one - while
    cme_futures/12_model_analysis.py:1190 and sp500_options/11_model_analysis.py:992 tell the
    reader the nuisance models are pinned.

    Torch's bundled OpenMP runtime is excluded because it does none of this work and reports
    whatever OMP_NUM_THREADS says. Measured 2026-09-15 under the thread cap AGENTS.md requires
    of anything run beside a live notebook, the four pools in the process are scipy's two
    openblas copies at 1, scikit-learn's libgomp at 1, and torch/lib/libgomp.so.1 at 2 - the
    nuisance models are HistGradientBoostingRegressor, so the pin holds over every pool the fit
    reaches. Asserting over the whole process instead turned that cap into a failure.

    That pool is also written by tests that have nothing to do with this one.
    `torch.set_num_threads(1)` pins it for the rest of the process, and three call sites take
    the number from a runtime spec: `tabular_dl.py:1720`, `deep_learning.py:461`,
    `latent_factors/library_bridge.py:60`. Measured in one process at OMP_NUM_THREADS=2, the
    pool reads 2 after `import torch` and 1 after `set_num_threads(1)`. So before the
    exclusion this test failed cold and passed behind an earlier file, and its green was
    evidence about what had run first rather than about `manual_dml_timeseries`.
    """
    import threadpoolctl

    observed: list[int] = []
    original = causal._walk_forward_indices

    def record(*args, **kwargs):
        observed.extend(
            info["num_threads"]
            for info in threadpoolctl.threadpool_info()
            if info["user_api"] in {"openmp", "blas"} and "/torch/" not in info.get("filepath", "")
        )
        return original(*args, **kwargs)

    monkeypatch.setattr(causal, "_walk_forward_indices", record)

    rng = np.random.default_rng(0)
    n = 200
    x = rng.normal(size=(n, 1))
    t = x[:, 0] * 0.5 + rng.normal(scale=0.1, size=n)
    y = t * 0.3 + rng.normal(scale=0.1, size=n)
    causal.manual_dml_timeseries(y, t, x, n_folds=2, embargo=1)

    assert observed, "no thread pool was observed inside manual_dml_timeseries"
    assert set(observed) == {causal.DML_THREAD_LIMIT}, (
        f"manual_dml_timeseries ran with pools at {sorted(set(observed))}, "
        f"not {causal.DML_THREAD_LIMIT}"
    )


def test_run_dml_analysis_pins_the_naive_ols_too(monkeypatch) -> None:
    # 中文说明
    # 朴素 OLS 比较在 manual_dml_timeseries 返回后才执行。
    #
    # np.linalg.lstsq 对高矩阵会调用多线程 BLAS，因此 naive_effect 以及它与已固定线程的 theta 之差 confounding_bias_pct 都可能随环境线程池变化，尽管规格记载 deterministic_reduction: True。这里以替身替代 manual_dml_timeseries，故只能观察外层限制造成的作用。
    """The naive-OLS comparison runs after manual_dml_timeseries returns.

    np.linalg.lstsq on a tall design reaches threaded BLAS, so naive_effect - and
    confounding_bias_pct, which is a difference between it and the pinned theta - would vary
    with the ambient pool while the resolved spec records deterministic_reduction: True.
    Observed with manual_dml_timeseries stubbed, so only the outer pin can be in effect.
    """
    import threadpoolctl

    observed: list[int] = []
    n = 200

    def stub(Y, T, X, **kwargs):
        observed.extend(
            info["num_threads"]
            for info in threadpoolctl.threadpool_info()
            if info["user_api"] in {"openmp", "blas"}
        )
        rng = np.random.default_rng(1)
        return {
            "Y_res": rng.normal(size=n),
            "T_res": rng.normal(size=n),
            "theta": 0.02,
            "se_hac": 0.01,
            "n_obs": n,
            # 使用 `t_stat_hac` 而非 `t_stat`，且没有 `hac_lags`；`manual_dml_timeseries` 的真实返回不含后两个名称，原测试替身模拟了待测代码不会见到的结构。
            "t_stat_hac": 2.0,
            "p_value_hac": 0.04,
            "n_entities": 1,
            "n_periods": n,
            "hac_maxlags": 1,
            "covariance_type": "newey_west",
        }

    monkeypatch.setattr(causal, "manual_dml_timeseries", stub)

    rng = np.random.default_rng(0)
    x = rng.normal(size=(n, 1))
    t = x[:, 0] * 0.5 + rng.normal(scale=0.1, size=n)
    y = t * 0.3 + rng.normal(scale=0.1, size=n)
    causal.run_dml_analysis(
        pd.DataFrame({"y": y, "t": t, "x": x[:, 0]}),
        "t",
        "y",
        ["x"],
        n_folds=2,
        embargo=1,
        n_placebo=0,
    )

    assert observed, "manual_dml_timeseries was not reached"
    assert set(observed) == {causal.DML_THREAD_LIMIT}, (
        f"run_dml_analysis ran with pools at {sorted(set(observed))}, not {causal.DML_THREAD_LIMIT}"
    )


def test_preview_causal_requires_every_reduction(tmp_path, monkeypatch) -> None:
    # 中文说明
    # 预览若遗漏 max_samples，会解析完整总体。
    #
    # 这条路径已不再回退到共享预设的 max_samples，因此只声明部分缩减参数会生成无上限的预览，违背该层级的目的。原错误提示已声称要求所有缩减参数，这里使实际检查与提示一致。
    """A preview that omits max_samples would resolve the full population.

    This path no longer falls back to the shared preset's max_samples, so a partial
    reduction set is an uncapped preview - the opposite of what the tier is for. The
    guard's message already claimed every reduction; now it enforces it.
    """
    study, label, _frame = _causal_fixture(tmp_path, monkeypatch)

    with pytest.raises(
        ValueError, match=r"must declare every reduction; missing \['max_samples'\]"
    ):
        study.causal(
            method="dml",
            label=label.name,
            execution_tier="preview",
            preview_reductions={"max_symbols": 6, "n_folds": 2, "n_placebo": 10},
        ).resolve()


def test_canonical_causal_ignores_a_sample_cap_declared_in_the_preset(
    tmp_path, monkeypatch
) -> None:
    # 中文说明
    # 共享预设不能限制正式样本数量。
    #
    # config/dml/dml.yaml 仍为六个尚未迁移、仍以它为默认值的 DML 阶段声明 max_samples。本解析器必须忽略该值。正式运行使用完整总体，缩减只能通过 preview_reductions 进入，而正式请求不允许携带它。
    """The shared preset cannot cap a canonical sample.

    config/dml/dml.yaml still declares max_samples for the six case-study DML stages that read
    it as their own default and have not migrated to this path. This resolver must ignore it:
    a canonical run uses the full declared population, and a reduction reaches it only through
    preview_reductions, which a canonical request refuses.
    """
    study, label, frame = _causal_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(
        "utils.modeling.load_configs",
        lambda *args, **kwargs: [
            {
                "config_name": "dml",
                "family": "causal_dml",
                "max_samples": 50_000,
                "n_folds": 5,
                "n_placebo": 100,
                "params": {},
                "seed": 42,
            }
        ],
    )

    resolved = study.causal(method="dml", label=label.name).resolve()
    population = resolved.spec["computation"]["analysis_population"]

    assert population["max_samples"] == 0
    assert population["n_rows"] == frame.height - frame.get_column("symbol").n_unique()

    with pytest.raises(ValueError, match="canonical causal requests cannot declare preview"):
        study.causal(
            method="dml", label=label.name, preview_reductions={"max_samples": 60}
        ).resolve()


def test_causal_run_registers_once_and_reopens_after_restart(tmp_path, monkeypatch) -> None:
    study, label, _frame = _causal_fixture(tmp_path, monkeypatch)

    monkeypatch.setattr(
        causal,
        "run_dml_analysis",
        lambda *args, **kwargs: {
            "dml_result": {
                "theta": 0.02,
                "se_hac": 0.01,
                "n_obs": 120,
                # `manual_dml_timeseries` 总会返回此值，`run_resolved_causal_request` 读取时不设默认值，避免字段缺失被悄悄写成 NULL。
                "covariance_type": "driscoll_kraay",
            },
            "p_value_hac": 0.04,
            "naive_effect": 0.03,
            "confounding_bias_pct": 50.0,
            "refutation": {"empirical_p": 0.1},
            "started_at": "2026-08-13T00:00:00+00:00",
            "elapsed_s": 1.0,
        },
    )
    request = study.causal(
        method="dml",
        label=label.name,
        execution_tier="preview",
        preview_reductions={
            "max_samples": 240,
            "max_symbols": 6,
            "n_folds": 2,
            "n_placebo": 10,
        },
    )

    first = request.run()
    reopened = CausalResult.open(study, first.hash, include_preview=True)
    second = request.run()

    assert first.complete
    assert reopened.hash == first.hash == second.hash
    assert CausalResult.one(study, label=label.name, execution_tier="preview").hash == first.hash
    assert reopened.metrics["dml_effect"] == 0.02
    assert json.loads(json.dumps(reopened.spec)) == reopened.spec


def test_the_frozen_fraction_reaches_the_registry_and_survives_a_cache_hit(
    tmp_path, monkeypatch
) -> None:
    # 中文说明
    # 反驳检验的警告要求查看的诊断，也必须让重新生成既有结果的读者看得到。
    #
    # `_assert_placebo_permutation_possible` 在拟合过程中警告必须将 `placebo_frozen_fraction` 与 p 值一起解读。下面第二次 `run()` 从缓存读取，不会拟合、也不会警告，这正是读者复现已发布数值时的情形。因此要登记该比例，使读者能判断 p 值是否偏向 1。
    """The diagnostic the refutation's own warning names must reach the reader who
    regenerates the result rather than the one who watched the fit.

    `_assert_placebo_permutation_possible` warns that `placebo_frozen_fraction` has to be
    read alongside the p-value, and it warns from inside the fit. The second `run()` below
    is served from cache and performs no fit, so it emits no warning - which is exactly the
    re-run a reader does to reproduce a published number. Registering the fraction is what
    makes that reader able to see whether the p-value is biased toward 1.
    """
    study, label, _frame = _causal_fixture(tmp_path, monkeypatch)
    calls = 0

    def run_analysis(*args, **kwargs):
        nonlocal calls
        calls += 1
        return {
            "dml_result": {
                "theta": 0.02,
                "se_hac": 0.01,
                "n_obs": 120,
                # `manual_dml_timeseries` 总会返回此值，`run_resolved_causal_request` 读取时不设默认值，避免字段缺失被悄悄写成 NULL。
                "covariance_type": "driscoll_kraay",
            },
            "p_value_hac": 0.04,
            "naive_effect": 0.03,
            "confounding_bias_pct": 50.0,
            "refutation": {
                "empirical_p": 0.1,
                "n_successful": 10,
                "placebo_frozen_fraction": 0.023,
            },
        }

    monkeypatch.setattr(causal, "run_dml_analysis", run_analysis)
    request = study.causal(
        method="dml",
        label=label.name,
        execution_tier="preview",
        preview_reductions={
            "max_samples": 240,
            "max_symbols": 6,
            "n_folds": 2,
            "n_placebo": 10,
        },
    )

    first = request.run()
    second = request.run()

    assert calls == 1
    assert first.metrics["placebo_frozen_fraction"] == pytest.approx(0.023)
    assert second.metrics["placebo_frozen_fraction"] == pytest.approx(0.023)


def test_causal_cache_accepts_provenance_only_drift(tmp_path, monkeypatch) -> None:
    study, label, _frame = _causal_fixture(tmp_path, monkeypatch)
    calls = 0

    def run_analysis(*args, **kwargs):
        nonlocal calls
        calls += 1
        return {
            "dml_result": {
                "theta": 0.02,
                "se_hac": 0.01,
                "n_obs": 120,
                # `manual_dml_timeseries` 总会返回此值，`run_resolved_causal_request` 读取时不设默认值，避免字段缺失被悄悄写成 NULL。
                "covariance_type": "driscoll_kraay",
            },
            "p_value_hac": 0.04,
            "naive_effect": 0.03,
            "confounding_bias_pct": 50.0,
            "refutation": {"empirical_p": 0.1},
        }

    monkeypatch.setattr(causal, "run_dml_analysis", run_analysis)
    resolved = study.causal(
        method="dml",
        label=label.name,
        execution_tier="preview",
        preview_reductions={
            "max_samples": 240,
            "max_symbols": 6,
            "n_folds": 2,
            "n_placebo": 10,
        },
    ).resolve()
    first = resolved.run()
    provenance_only = deepcopy(resolved.spec)
    provenance_only["provenance"]["baseline_commit"] = "new-provenance-only-commit"

    assert training_hash_from_spec(provenance_only) == first.hash
    second = causal.run_resolved_causal_request(study, provenance_only, resolved._context)

    assert second.hash == first.hash
    assert calls == 1


def test_block_permutation_resets_at_temporal_gap() -> None:
    values = np.arange(8)
    timestamps = np.array(
        [
            "2024-01-01T00:00:00",
            "2024-01-01T08:00:00",
            "2024-01-01T16:00:00",
            "2024-01-02T00:00:00",
            "2024-01-04T00:00:00",
            "2024-01-04T08:00:00",
            "2024-01-04T16:00:00",
            "2024-01-05T00:00:00",
        ],
        dtype="datetime64[s]",
    )

    permuted = causal.block_permute(
        values,
        block_size=2,
        rng=np.random.default_rng(7),
        groups=timestamps,
        expected_step="8h",
    )

    assert set(permuted[:4]) == set(values[:4])
    assert set(permuted[4:]) == set(values[4:])


@pytest.mark.parametrize("entity", ["symbol", "product"])
def test_causal_resolver_accepts_either_canonical_entity_key(tmp_path, monkeypatch, entity) -> None:
    study, label, _frame = _causal_fixture(tmp_path, monkeypatch, entity=entity)

    resolved = study.causal(
        method="dml",
        label=label.name,
        execution_tier="preview",
        preview_reductions={"max_samples": 240, "max_symbols": 6, "n_folds": 2, "n_placebo": 10},
    ).resolve()

    assert resolved.spec["computation"]["analysis_population"]["n_rows"] > 0


@pytest.mark.parametrize(
    ("label_buffer", "expected_block"),
    [("8H", 1), ("24H", 3), ("48H", 6)],
)
def test_the_placebo_block_spans_the_label_horizon(
    tmp_path, monkeypatch, label_buffer, expected_block
) -> None:
    # 中文说明
    # 解析规格中的区组长度要以柱数表示标签跨度，不能误取隔离期。
    #
    # 对 8 小时柱，24 小时标签覆盖三个观测。若区组长度为一，安慰剂就能打散标签重叠带来的相依。若退回 `block_size=embargo`，只有隔离期碰巧由同一缓冲推导时才会通过，此处检验真正的标签跨度。
    """The resolved spec's block size is the label horizon in bars, not the embargo.

    On 8-hour bars a 24-hour label overlaps three observations, so a block of one
    would leave the placebo free to break exactly the dependence the overlap
    creates. Reverting the resolver to `block_size=embargo` passes only while the
    embargo happens to be derived from the same buffer; this pins the horizon.
    """
    study, label, _frame = _causal_fixture(tmp_path, monkeypatch, label_buffer=label_buffer)

    resolved = study.causal(
        method="dml",
        label=label.name,
        execution_tier="preview",
        preview_reductions={"max_samples": 240, "max_symbols": 6, "n_folds": 2, "n_placebo": 10},
    ).resolve()

    assert resolved.spec["computation"]["refutation"]["block_size"] == expected_block


def test_causal_resolver_rejects_an_unsupported_entity_key(tmp_path, monkeypatch) -> None:
    study, label, _frame = _causal_fixture(tmp_path, monkeypatch, entity="ticker")

    with pytest.raises(ValueError, match="does not support entity key 'ticker'"):
        study.causal(
            method="dml",
            label=label.name,
            execution_tier="preview",
            preview_reductions={
                "max_samples": 240,
                "max_symbols": 6,
                "n_folds": 2,
                "n_placebo": 10,
            },
        ).resolve()


def _session_causal_fixture(tmp_path, monkeypatch):
    # 中文说明
    # 只含工作日的面板，日历日缓冲和交易日缓冲的边界会不同。
    """A weekday-only panel, where a calendar buffer and a session buffer disagree."""
    study = Study.open(
        "etfs", workspace=tmp_path / "workspace", release_root=_seed_release(tmp_path)
    )
    setup_path = study.root / "config" / "setup.yaml"
    # 一根柱：`treatment` 带本行自身的时间戳。正式运行拒绝未声明窗口，而此夹具要测留出期封存，因此显式声明。
    setup_path.write_text(
        setup_path.read_text()
        + "causal:\n  treatment: treatment\n  confounders: [confounder]\n  treatment_window: 1\n"
    )
    sessions = [
        timestamp
        for timestamp in pd.date_range("2024-01-01", "2024-03-01", freq="D", tz="UTC")
        if timestamp.weekday() < 5
    ]
    rows = []
    for session_index, timestamp in enumerate(sessions):
        for symbol_index in range(6):
            rows.append(
                {
                    "symbol": f"S{symbol_index}",
                    "timestamp": timestamp.to_pydatetime(),
                    "feature": float(symbol_index),
                    "treatment": float(symbol_index) + session_index / 100,
                    "confounder": float(session_index % 5),
                    "fwd_ret_5d": (symbol_index - 2.5) / 100 + session_index / 10000,
                }
            )
    frame = pl.DataFrame(rows).with_columns(pl.col("timestamp").dt.replace_time_zone("UTC"))
    label = study.labels.publish(
        LabelDefinition("fwd_ret_5d", "regression", "5D"),
        frame.select("symbol", "timestamp", "fwd_ret_5d"),
    )
    mds = SimpleNamespace(
        dataset=frame,
        feature_names=["feature", "treatment", "confounder"],
        # 解析器既投影要加载的列，也记录面板自身的列表，测试替身必须带齐两者。此处替代未经投影的面板，所以二者相同，只有调用方主动缩小加载范围时才有区别。
        panel_feature_names=["feature", "treatment", "confounder"],
        label_col="fwd_ret_5d",
        label_buffer="5D",
        date_col="timestamp",
        entity_cols=["symbol"],
        input_lineage={
            "artifacts": {"financial": {"sha256": "features-v1", "size": 1}},
            "fingerprint": "fixture-v1",
        },
    )
    monkeypatch.setattr("utils.modeling.load_modeling_dataset", lambda *args, **kwargs: mds)
    monkeypatch.setattr(
        "utils.modeling.load_configs",
        lambda *args, **kwargs: [
            {
                "config_name": "dml",
                "family": "causal_dml",
                "n_folds": 5,
                "n_placebo": 100,
                "params": {"max_depth": 3, "max_iter": 50},
                "seed": 42,
            }
        ],
    )
    return study, label, frame, sessions


def test_holdout_seal_counts_sessions_not_calendar_days(tmp_path, monkeypatch) -> None:
    # 中文说明
    # 5D 缓冲意味着五个观测，而非五个日历日，遇到日历空档时两者不同。
    #
    # 面板周一至周五交易。从周一开始的留出期回退五个日历日到前一个周三，退五个交易观测却到前一个周一。其间两个交易日的结果要到留出期中才揭晓。
    """A 5D buffer means five observations, and on a gapped calendar those differ.

    The panel trades Monday to Friday, so five calendar days back from a Monday holdout
    reaches the Wednesday before, while five observations back reaches the Monday before
    that. The two sessions between them carry outcomes that resolve inside the holdout.
    """
    study, label, frame, sessions = _session_causal_fixture(tmp_path, monkeypatch)
    _set_holdout_start(study.root / "config" / "setup.yaml", "2024-02-19")

    computation = study.causal(method="dml", label=label.name).resolve().spec["computation"]

    holdout = pd.Timestamp("2024-02-19", tz="UTC")
    pre_holdout = [timestamp for timestamp in sessions if timestamp < holdout]
    session_cutoff = pre_holdout[-5]
    calendar_cutoff = holdout - pd.Timedelta("5D")
    # 仅在这两种构造实际不同的情形下，本夹具才有检验意义。
    assert session_cutoff < calendar_cutoff

    assert computation["estimand"]["holdout_endpoint_cutoff"] == session_cutoff.isoformat()
    retained = frame.filter(pl.col("timestamp") < session_cutoff)
    assert computation["analysis_population"]["n_rows"] == retained.height
    # 日历截止法会保留下列行，但这些行自身的五交易日结果直至留出期内才实现。封存正是为了消除这一差别。
    leaked = frame.filter(
        (pl.col("timestamp") >= session_cutoff) & (pl.col("timestamp") < calendar_cutoff)
    )
    assert leaked.height > 0
    # 从交易日列表独立计数，使其能够检出上面数据框过滤的错误：严格早于截止点的交易日数乘以全体标的数。
    symbols = frame.get_column("symbol").n_unique()
    admissible = len([timestamp for timestamp in sessions if timestamp < session_cutoff])
    assert computation["analysis_population"]["n_rows"] == admissible * symbols


def _patch_modeling_dataset(monkeypatch, frame, buffer: str = "5D") -> None:
    # 中文说明
    # 将解析器改指修改后面板，保留夹具中的标签元数据。
    """Re-point the resolver at a modified panel, keeping the fixture's label metadata."""
    mds = SimpleNamespace(
        dataset=frame,
        feature_names=["feature", "treatment", "confounder"],
        # 解析器既投影要加载的列，也记录面板自身的列表，测试替身必须带齐两者。此处替代未经投影的面板，所以二者相同，只有调用方主动缩小加载范围时才有区别。
        panel_feature_names=["feature", "treatment", "confounder"],
        label_col="fwd_ret_5d",
        label_buffer=buffer,
        date_col="timestamp",
        entity_cols=["symbol"],
        input_lineage={
            "artifacts": {"financial": {"sha256": "features-v1", "size": 1}},
            "fingerprint": "fixture-v1",
        },
    )
    monkeypatch.setattr("utils.modeling.load_modeling_dataset", lambda *a, **k: mds)


def _retained_rows(frame, cutoffs: dict) -> int:
    # 中文说明
    # 各标的按自己的截止点封存之后留下的行。
    """Rows each symbol keeps when sealed against its own cutoff."""
    return sum(
        frame.filter((pl.col("symbol") == symbol) & (pl.col("timestamp") < cutoff)).height
        for symbol, cutoff in cutoffs.items()
    )


def test_holdout_seal_counts_each_entity_own_observations(tmp_path, monkeypatch) -> None:
    # 中文说明
    # 某品种若缺少后段交易日，只有该品种自身的截止点应提前。
    #
    # 缓冲应按每个实体自身的观测计算。从全体面板回推五个去重时间戳，对稀疏品种可能还不足五个自身观测，会保留结果延伸入留出期的行。
    """A product missing late sessions is sealed earlier, and only that product is.

    The buffer advances by the entity's own observations. Counting distinct timestamps
    across the panel reaches back five panel sessions, which is fewer than five of a
    sparse product's own, so that product would keep rows resolving inside the holdout.
    """
    study, label, frame, sessions = _session_causal_fixture(tmp_path, monkeypatch)
    holdout = pd.Timestamp("2024-02-19", tz="UTC")
    pre_holdout = [timestamp for timestamp in sessions if timestamp < holdout]
    # S0 在留出期前四个交易日停止交易，其他品种交易至末端。
    absent = set(pre_holdout[-4:])
    sparse = frame.filter(~((pl.col("symbol") == "S0") & pl.col("timestamp").is_in(absent)))
    _patch_modeling_dataset(monkeypatch, sparse)
    _set_holdout_start(study.root / "config" / "setup.yaml", "2024-02-19")

    computation = study.causal(method="dml", label=label.name).resolve().spec["computation"]

    sparse_cutoff = [t for t in pre_holdout if t not in absent][-5]
    dense_cutoff = pre_holdout[-5]
    assert sparse_cutoff < dense_cutoff

    cutoffs = {"S0": sparse_cutoff} | {f"S{i}": dense_cutoff for i in range(1, 6)}
    assert computation["analysis_population"]["n_rows"] == _retained_rows(sparse, cutoffs)
    # 若将全部标的都按最早截止点封存，会严格少保留若干行。因此上面的计数能区分逐实体封存与全板统一截断。
    collapsed = {symbol: sparse_cutoff for symbol in cutoffs}
    assert _retained_rows(sparse, collapsed) < _retained_rows(sparse, cutoffs)
    assert computation["estimand"]["holdout_endpoint_cutoff"] == dense_cutoff.isoformat()


def test_one_entity_exiting_early_does_not_truncate_the_others(tmp_path, monkeypatch) -> None:
    # 中文说明
    # 某个品种若早在留出期开始前就停止交易，只有该品种的数据需要提前截断。
    #
    # 若取各实体截止点中的最早值，并将其用于整个面板，其他所有品种的数据也会被截到该品种的退出日。这样丢弃的观测数量远多于原本会造成泄漏的观测数量。
    """A product that stops trading long before the holdout seals only itself.

    Collapsing the per-entity cutoffs to their minimum and applying it panel-wide would
    drag every other product back to this one's exit date, which is a much larger loss
    than the leak the seal exists to prevent.
    """
    study, label, frame, sessions = _session_causal_fixture(tmp_path, monkeypatch)
    holdout = pd.Timestamp("2024-02-19", tz="UTC")
    pre_holdout = [timestamp for timestamp in sessions if timestamp < holdout]
    # S0 提前退出，但现有观测数仍远超缓冲所需的五个。
    exit_after = pre_holdout[15]
    early = frame.filter(~((pl.col("symbol") == "S0") & (pl.col("timestamp") > exit_after)))
    _patch_modeling_dataset(monkeypatch, early)
    _set_holdout_start(study.root / "config" / "setup.yaml", "2024-02-19")

    computation = study.causal(method="dml", label=label.name).resolve().spec["computation"]

    dense_cutoff = pre_holdout[-5]
    cutoffs = {"S0": pre_holdout[11]} | {f"S{i}": dense_cutoff for i in range(1, 6)}
    assert computation["analysis_population"]["n_rows"] == _retained_rows(early, cutoffs)
    # 若对所有标的统一按 S0 的退出时点封存，行数将严格减少。本测试就是要排除这种过度截断。
    collapsed = {symbol: pre_holdout[11] for symbol in cutoffs}
    assert _retained_rows(early, collapsed) < _retained_rows(early, cutoffs)


def test_holdout_seal_fails_closed_on_a_panel_shorter_than_its_buffer(
    tmp_path, monkeypatch
) -> None:
    # 中文说明
    # 如果任何实体都无法承受所需缓冲，请求应拒绝估计。
    """No entity can absorb the buffer, so the request refuses rather than estimating."""
    study, label, _frame, sessions = _session_causal_fixture(tmp_path, monkeypatch)
    # 留出期之前只有三个交易日，而缓冲需要五个观测。
    _set_holdout_start(study.root / "config" / "setup.yaml", "2024-01-04")
    with pytest.raises(ValueError, match="none can absorb the buffer"):
        study.causal(method="dml", label=label.name).resolve()


def test_holdout_seal_holds_a_one_session_horizon_over_a_weekend_boundary(
    tmp_path, monkeypatch
) -> None:
    # 中文说明
    # 即使跨度只有一个交易日，边界之前若有非交易日缺口，也会发生泄漏。
    #
    # 这是边界问题，与跨度是否很长无关。留出期在周一开始，周末两天隔在最后一个交易日和边界之间。日历法将截止点放在周日，严格的 `<` 仍接纳周五，而周五的下一交易日收益到留出期首日才实现。只测多交易日缓冲会漏过这种问题。
    """A one-session horizon leaks too, whenever a non-session gap precedes the boundary.

    This is a boundary problem rather than a long-horizon one. The holdout opens on a
    Monday, so the two weekend days sit between the last session and the boundary: the
    calendar cutoff lands on the Sunday, a strict `<` still admits the Friday, and that
    Friday's one-session-forward outcome resolves on the first session of the holdout.
    A test that only pins a multi-session buffer passes on a panel that still leaks here.
    """
    study, label, frame, sessions = _session_causal_fixture(tmp_path, monkeypatch)
    _patch_modeling_dataset(monkeypatch, frame, buffer="1D")
    _set_holdout_start(study.root / "config" / "setup.yaml", "2024-02-19")

    computation = study.causal(method="dml", label=label.name).resolve().spec["computation"]

    holdout = pd.Timestamp("2024-02-19", tz="UTC")
    pre_holdout = [timestamp for timestamp in sessions if timestamp < holdout]
    last_session = pre_holdout[-1]
    # 周五严格早于日历截止点，因此旧构造将其保留。
    assert last_session < holdout - pd.Timedelta("1D")
    # 按一个实际观测回推，会在该周五封存，最后保留的行是周四，其下一交易日为周五，仍在留出期外。
    assert computation["estimand"]["holdout_endpoint_cutoff"] == last_session.isoformat()
    symbols = frame.get_column("symbol").n_unique()
    assert computation["analysis_population"]["n_rows"] == (len(pre_holdout) - 1) * symbols


def test_the_bandwidth_takes_the_outcome_horizon_and_the_block_takes_the_buffer(
    tmp_path, monkeypatch
) -> None:
    # 中文说明
    # 这两个量不同，只有其中一个描述结果重叠。
    #
    # 缓冲的作用是让训练行避开本折验证标签；结果跨度是单个结果尚未实现的持续时间，决定相邻结果如何重叠以及 Newey–West 带宽须覆盖多长。多数案例中二者相同，因此若从缓冲推导两者，只在它们不同时才会暴露。8 小时柱上，对 8 小时标签设置 24 小时缓冲，二者分别为三根和一根。
    """The two are different quantities, and only one of them describes outcome overlap.

    The buffer keeps a fold's training rows clear of its validation labels; the
    outcome horizon is how long one outcome stays open, which is what makes
    successive outcomes overlap and therefore what the Newey-West bandwidth has to
    cover. They agree in most case studies here, so a resolver that derives both
    from the buffer passes everywhere except where they differ. On 8-hour bars a
    24-hour buffer over an 8-hour label is three bars against one.
    """
    study, label, _frame = _causal_fixture(
        tmp_path, monkeypatch, label_buffer="24H", label_horizon="8H"
    )

    resolved = study.causal(
        method="dml",
        label=label.name,
        execution_tier="preview",
        preview_reductions={"max_samples": 240, "max_symbols": 6, "n_folds": 2, "n_placebo": 10},
    ).resolve()

    computation = resolved.spec["computation"]
    assert computation["estimand"]["outcome_horizon"] == str(pd.Timedelta("8h"))
    assert computation["refutation"]["block_size"] == 3
    assert resolved._context.horizon == 1


def test_a_horizon_longer_than_its_buffer_is_refused(tmp_path, monkeypatch) -> None:
    # 中文说明
    # 安慰剂区组和逐实体封存都假定缓冲跨度至少与结果跨度一样长。
    #
    # 这两个值在 setup.yaml 中分别手工填写，彼此没有约束。过去由结构保证的长短关系，现在取决于配置。若缓冲跨度短于结果跨度，安慰剂区组就不足以覆盖它要保留的依赖关系，逐实体封存后也仍会保留一些观测，其结果要到留出期内才能确定。这两种问题都不会显露出来。
    """The placebo block and the per-entity seal assume the buffer is the longer one.

    Both values are hand-authored in setup.yaml and nothing pairs them, so the
    ordering that used to hold structurally now holds by configuration. Reversed,
    the placebo block would be shorter than the dependence it holds fixed and the
    seal would leave outcomes reaching into the holdout, neither with a symptom.
    """
    study, label, _frame = _causal_fixture(
        tmp_path, monkeypatch, label_buffer="8H", label_horizon="24H"
    )

    # 匹配所表达的约束，而不绑定错误消息中比较双方的具体措辞。现在按观测数比较跨度，因为日历月不是固定时长，`pd.Timedelta` 拒绝解析。过度依赖措辞的正则会拒绝语义完全相同的消息。
    with pytest.raises(ValueError, match="cannot be shorter than the outcome it is holding"):
        study.causal(
            method="dml",
            label=label.name,
            execution_tier="preview",
            preview_reductions={
                "max_samples": 240,
                "max_symbols": 6,
                "n_folds": 2,
                "n_placebo": 10,
            },
        ).resolve()


def test_a_canonical_run_refuses_an_undeclared_treatment_window(tmp_path, monkeypatch) -> None:
    # 中文说明
    # 若不能证明区组覆盖处理特征的跨度，不得写入正式登记库。
    #
    # 预览可警告后继续，因为该层级本来就是缩减运行、随后丢弃。正式层必须拒绝，否则会登记一个 p 值看起来比实际证据更强的反驳检验，而下游无从区分其区组是否设得足够长。
    """A block that cannot be shown to span the treatment must not reach the registry.

    Preview warns and proceeds - that tier exists to run reduced and be thrown away. Canonical
    refuses, because the alternative is a registered refutation whose p-value reads stronger
    than it is and that nothing downstream can distinguish from a correctly sized one.
    """
    study, label, _frame = _causal_fixture(tmp_path, monkeypatch, treatment_window=None)

    with pytest.raises(ValueError, match="no construction window is declared"):
        study.causal(method="dml", label=label.name, execution_tier="canonical").resolve()


def test_preview_warns_on_an_undeclared_window_rather_than_failing(tmp_path, monkeypatch) -> None:
    # 中文说明
    # 若预览也报错，尚未声明窗口的每个案例都会阻塞 CI。
    """Failing preview would block CI on every case study that had not declared one yet."""
    study, label, _frame = _causal_fixture(tmp_path, monkeypatch, treatment_window=None)

    with pytest.warns(UserWarning, match="no construction window is declared"):
        study.causal(
            method="dml",
            label=label.name,
            execution_tier="preview",
            preview_reductions={
                "max_samples": 240,
                "max_symbols": 6,
                "n_folds": 2,
                "n_placebo": 10,
            },
        ).resolve()


def test_the_block_spans_the_treatment_when_it_outlasts_the_buffer(tmp_path, monkeypatch) -> None:
    # 中文说明
    # 复现原缺陷：对长时间窗口构造的处理变量，按标签窗口长度置换。
    #
    # ETF 曾按 21 个交易日的区组置换六个月动量。规格还必须记录是两个时间尺度中的哪一个决定了区组，读者才能区分。
    """The case the defect produced: a wide treatment permuted in blocks sized by the label.

    ETFs permuted a six-month momentum column in blocks of 21 sessions this way. The spec must
    also record which of the two scales bound it, so a reader can tell the two apart.
    """
    study, label, _frame = _causal_fixture(tmp_path, monkeypatch, treatment_window=21)

    resolved = study.causal(method="dml", label=label.name, execution_tier="canonical").resolve()

    refutation = resolved.spec["computation"]["refutation"]
    assert refutation["block_size"] == 21
    assert refutation["block_size_basis"] == "treatment_window"
    assert refutation["treatment_window_steps"] == 21
    assert refutation["label_buffer_steps"] < 21


def test_the_outcome_horizon_is_registered_and_is_not_the_buffer(tmp_path, monkeypatch) -> None:
    # 中文说明
    # 第二阶段 HAC 校正所用带宽应能从规格中读出。
    #
    # ``run_dml_analysis`` 原已收到用观测期数表示的结果跨度，但解析器计算后就丢弃。于是比较带宽与区组长度的笔记本没有登记值可读：加密资产的 ``12_model_analysis`` 曾从所有版本的解析器都不存在的键推导并打印数值。
    #
    # 真正检验此事的是第二条断言。``label_buffer_steps`` 是交叉验证间隔，可以有意设得比结果跨度长；若从缓冲读取跨度，恰好在两者不同时会出错，本夹具正是这种情况。
    """The bandwidth the second stage is HAC-corrected at has to be readable from the spec.

    ``run_dml_analysis`` is already given the outcome horizon in observation periods, and until
    now the resolver computed it and threw it away. A notebook comparing bandwidth against block
    size then had nothing registered to read: crypto's ``12_model_analysis`` printed a value it
    derived from a key that had never existed under any version of the resolver.

    The assertion that carries this is the second one. ``label_buffer_steps`` is the CV gap and
    may be deliberately longer than the outcome it seals, so a horizon read off the buffer is
    wrong in exactly the case where the two differ - which is the fixture here.
    """
    # 八小时面板上设置三个观测间隔的缓冲，封存的是一个间隔的结果。若按缓冲读跨度就会报 3，实际标签在 1 期后已实现。
    study, label, _frame = _causal_fixture(
        tmp_path, monkeypatch, treatment_window=21, label_buffer="24H", label_horizon="8H"
    )

    refutation = (
        study.causal(method="dml", label=label.name, execution_tier="canonical")
        .resolve()
        .spec["computation"]["refutation"]
    )

    assert refutation["label_buffer_steps"] == 3
    assert refutation["label_horizon_steps"] == 1


def test_naming_the_notebook_records_provenance_without_moving_the_identity(
    tmp_path, monkeypatch
) -> None:
    # 中文说明
    # `notebook=` 记录哪本笔记本写入该行，不能改变分析计算的身份。
    #
    # 因果规格中的 `entry_point` 是各本 `*_causal_dml` 笔记本共用的模块 `case_studies.utils.causal`，无法标识具体运行者。可用 `notebook_path` 区分；它在 `_V2_PROVENANCE_FIELDS` 中，写入后不改哈希，也不强制重拟合。因此可安全加入已有记录的笔记本，但必须用测试固定：整个 `computation` 都参与哈希，若请求字段意外进入其中，就会改变全部因果运行的标识。
    """`notebook=` answers which notebook wrote a row, and must not reprice the analysis.

    `entry_point` in a causal spec names the module, `case_studies.utils.causal`, which every
    `*_causal_dml` notebook shares - so it cannot say which one ran. `notebook_path` can, and
    it is in `_V2_PROVENANCE_FIELDS`, so recording it moves no hash and forces no refit. That
    is the whole reason this is safe to add to notebooks whose rows already exist, and it is
    worth pinning rather than asserting: `computation` is hashed whole, so a request field
    that leaked into it would reprice every causal row in the corpus.
    """
    study, label, _frame = _causal_fixture(tmp_path, monkeypatch)

    unnamed = study.causal(method="dml", label=label.name).resolve()
    named = study.causal(method="dml", label=label.name, notebook="11_causal_dml").resolve()

    from case_studies.utils.registry.specs import training_hash_from_spec

    assert named.spec["computation"] == unnamed.spec["computation"]
    assert training_hash_from_spec(named.spec) == training_hash_from_spec(unnamed.spec)

    assert named.spec["provenance"]["notebook_path"] == "11_causal_dml"
    assert "notebook_path" not in unnamed.spec["provenance"]
    assert named.spec["provenance"]["entry_point"] == "case_studies.utils.causal"


def test_the_registered_row_names_the_notebook_not_the_module(tmp_path, monkeypatch) -> None:
    # 中文说明
    # `causal_runs.notebook` 必须能回答运行的是哪本笔记本。
    #
    # 旧路径向该列写入字面值 `"case_studies.utils.causal"`，该信息已在 `spec_json.provenance.entry_point` 中，并由所有 `*_causal_dml` 笔记本共享。另一写入方，即直接调用 `register_causal_run` 的代码，却写入不含扩展名的文件名，使同一本笔记本在登记库中看似两个集合。`us_firm_characteristics` 目前两种写法各有三行。
    #
    # 这是规格以外的独立列，因此不应改变 `causal_hash`，由 `test_naming_the_notebook_records_provenance_without_moving_the_identity` 单独核实。
    """`causal_runs.notebook` must answer which notebook ran, and the module is not an answer.

    This path used to write the literal `"case_studies.utils.causal"` into that column, which
    `spec_json.provenance.entry_point` already carries and which every `*_causal_dml` notebook
    shares. The other writer, `register_causal_run`'s direct callers, writes the stem - so one
    notebook appeared in the registry as two populations. `us_firm_characteristics` holds three
    rows each way today.

    A column, not part of the spec, so it cannot move `causal_hash` - pinned separately by
    `test_naming_the_notebook_records_provenance_without_moving_the_identity`.
    """
    import sqlite3

    from case_studies.utils import causal as causal_module

    study, label, _frame = _causal_fixture(tmp_path, monkeypatch)
    # 本测试检验登记时写进一列的值。夹具面板过短，无法执行正式五折 DML，所以像取代版本的测试一样以预置分析结果代替真正拟合。
    monkeypatch.setattr(
        causal_module,
        "run_dml_analysis",
        lambda *a, **k: {
            "dml_result": {
                "theta": 0.02,
                "se_hac": 0.01,
                "n_obs": 120,
                # `manual_dml_timeseries` 总会返回此值，`run_resolved_causal_request` 读取时不设默认值，避免字段缺失被悄悄写成 NULL。
                "covariance_type": "driscoll_kraay",
            },
            "p_value_hac": 0.04,
            "naive_effect": 0.03,
            "confounding_bias_pct": 50.0,
            "refutation": {"empirical_p": 0.1, "n_successful": 100},
            "started_at": "2026-08-15T00:00:00+00:00",
            "elapsed_s": 1.0,
        },
    )

    result = study.causal(method="dml", label=label.name, notebook="09_causal_dml").run()

    with sqlite3.connect(study.storage_root("canonical") / "run_log" / "registry.db") as db:
        stored = db.execute(
            "SELECT notebook FROM causal_runs WHERE causal_hash = ?", (result.hash,)
        ).fetchone()

    assert stored is not None, "the run registered no causal row"
    assert stored[0] == "09_causal_dml"
