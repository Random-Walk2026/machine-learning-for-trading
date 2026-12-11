# 中文说明
# 测试 case_studies/utils/registry/metrics.py 中的预测指标聚合逻辑。
#
# 这些测试要确保遵守的关键约定是*分类 IC 规则*：当
# ``task_type='classification'`` 时，必须用 ``eval_col`` 指定的连续收益率列
# 计算 IC，绝不能用二元标签。
# 若使用二元标签，所得 IC 会退化为 ``2·(AUC − 0.5)``，
# 无法有效衡量评分与收益率之间的 Spearman 秩相关性。
# 四月份之所以需要回填分类 IC，正是因为此前算错了。
#
# 这些测试确保以下行为：
#
# - 回归路径：IC 是 y_score 与 y_true（连续值）之间的横截面秩相关系数。
#   RMSE / MAE 根据有效数据对计算。
# - 分类路径：IC 使用 ``eval_col``（连续收益率），
#   AUC / log_loss / 准确率使用二元标签 ``y_true_col``。
# - 用 y_score + y_ret 计算的分类 IC 等于用相同的
#   y_score + y_ret 计算的回归 IC。也就是说，分类分支不会
#   在没有提示的情况下改用二元标签计算 IC。
# - 如果未指定 ``eval_col``，或指定的列不在 DataFrame 中，就会明确抛出异常，
#   避免在没有提示的情况下把实质上是 AUC 的指标当成 IC。
# - 汇总指标：``ic_mean`` = 各折 IC 的均值，``ic_t`` =
#   未经 Newey-West 调整的合并 t 统计量，``pct_positive`` = 满足
#   IC > 0 的折所占的比例，``n_folds`` = 折数，分类任务的 ``task_type`` = 'classification'。
# - 所有汇总指标都排除 IC 未定义的折（评分恒定 ⇒ 无法计算秩相关系数），
#   以免 NaN 使汇总结果也变为 NaN。
#   无法计算 ``ic_t`` 时，其值为 None，而非 0.0。
#
# 所有测试夹具都与外部环境隔离，既不使用真实数据，也不使用 setup.yaml。
"""Tests for case_studies/utils/registry/metrics.py — prediction metric aggregation.

The critical contract this pins is the *classification IC rule*: when
``task_type='classification'``, IC is computed against the continuous
return column named by ``eval_col``, never against the binary label.
Computing IC against the binary label degenerates to ``2·(AUC − 0.5)``
and is not a valid Spearman rank correlation against returns — the April
classification IC backfill was needed precisely because this was wrong.

These tests lock in:

- Regression path: IC is cross-sectional rank correlation of y_score
  vs y_true (continuous); RMSE / MAE are computed on valid pairs.
- Classification path: IC uses ``eval_col`` (continuous return), and
  AUC / log_loss / accuracy use the binary ``y_true_col``.
- Classification IC on y_score + y_ret equals the regression IC on the
  same y_score + y_ret — i.e., the classification branch does not
  silently fall back to using the binary label for IC.
- Missing ``eval_col`` (or a column that isn't on the DataFrame) raises
  loudly rather than silently collapsing to AUC-disguised-as-IC.
- Headline aggregation: ``ic_mean`` = mean across folds, ``ic_t`` =
  Newey-West-free pooled t, ``pct_positive`` = fraction of folds with
  IC > 0, ``n_folds`` = count, ``task_type`` = 'classification' for classification.
- Folds with an undefined IC (constant scores ⇒ no rank correlation) are
  excluded from every headline aggregate instead of poisoning it with NaN,
  and ``ic_t`` is None rather than 0.0 when it cannot be computed.

All fixtures are hermetic — no real data, no setup.yaml.
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

# `model_analysis` 在模块级别导入 lightgbm，OpenMP 导入顺序检查
# (.github/scripts/check_openmp_import_order.py) 因而用该模块代表 lightgbm。它必须
# 先于任何会引入 scikit-learn 的代码加载，而 `compute_prediction_fold_metrics` 首次调用时就会引入 scikit-learn，
# 因此在此处导入该模块，而不等到使用它的测试内部再导入。
from case_studies.utils import model_analysis
from case_studies.utils.registry.metrics import compute_prediction_fold_metrics

# -----------------------------------------------------------------------------
# 测试夹具
# -----------------------------------------------------------------------------


@pytest.fixture(scope="module")
def regression_predictions() -> pl.DataFrame:
    # 中文说明
    # 2 折 × 10 个日期 × 10 个实体，且 y_score ≈ y_true（IC 较高）。
    """2 folds × 10 dates × 10 entities with y_score ≈ y_true (high IC)."""
    rng = np.random.default_rng(0)
    rows = []
    for fold in (0, 1):
        for d in range(10):
            for e in range(10):
                y_true = float(rng.normal())
                y_score = 0.8 * y_true + 0.2 * float(rng.normal())
                rows.append(
                    {
                        "timestamp": f"2024-{fold + 1:02d}-{d + 1:02d}",
                        "symbol": f"S{e}",
                        "fold_id": fold,
                        "y_true": y_true,
                        "y_score": y_score,
                    }
                )
    return pl.DataFrame(rows).with_columns(pl.col("timestamp").str.to_date())


@pytest.fixture(scope="module")
def classification_predictions(regression_predictions) -> pl.DataFrame:
    # 中文说明
    # 分类变体：y_true 表示连续收益率的正负。
    #
    # - ``y_ret`` 保留连续收益率（eval_col 指定的目标）
    # - ``y_true`` 是二元标签（收益率 > 0 时为 1）
    # - ``y_score`` 是对原始连续评分应用逻辑函数压缩后得到的
    #   概率形式的评分，因此它与连续收益率之间
    #   仍保持单调关系
    """Classification variant: y_true is the sign of the continuous return.

    - ``y_ret`` preserves the continuous return (the eval_col target)
    - ``y_true`` is the binary label (1 if return > 0)
    - ``y_score`` is a probability-style score from a logistic squash of
      the original continuous score, so it is still monotone in the
      continuous return
    """
    return regression_predictions.rename({"y_score": "y_score_cont"}).with_columns(
        y_ret=pl.col("y_true"),
        y_true=pl.when(pl.col("y_true") > 0).then(1).otherwise(0).cast(pl.Int8),
        y_score=1.0 / (1.0 + (-pl.col("y_score_cont")).exp()),
    )


# -----------------------------------------------------------------------------
# 回归路径
# -----------------------------------------------------------------------------


def test_regression_computes_rmse_mae_and_ic(regression_predictions) -> None:
    headline, folds = compute_prediction_fold_metrics(
        regression_predictions, task_type="regression"
    )
    assert set(folds.keys()) == {0, 1}
    for fm in folds.values():
        assert "rmse" in fm and "mae" in fm
        assert "ic" in fm
        # y_score ≈ 0.8 * y_true，因此 IC 应当较高
        assert fm["ic"] > 0.5
        # 对于带有 0.2σ 噪声的标准正态数据，RMSE / MAE 应当比较小
        assert fm["rmse"] >= 0
        assert fm["mae"] >= 0


def test_regression_headline_task_type_is_regression(regression_predictions) -> None:
    headline, _ = compute_prediction_fold_metrics(regression_predictions, task_type="regression")
    assert headline["task_type"] == "regression"


def test_regression_headline_ic_mean_equals_fold_ic_mean(regression_predictions) -> None:
    headline, folds = compute_prediction_fold_metrics(
        regression_predictions, task_type="regression"
    )
    expected = float(np.mean([fm["ic"] for fm in folds.values()]))
    assert math.isclose(headline["ic_mean"], expected, rel_tol=1e-12)


def test_regression_pct_positive_matches_fraction_of_positive_ic_folds(
    regression_predictions,
) -> None:
    headline, folds = compute_prediction_fold_metrics(
        regression_predictions, task_type="regression"
    )
    expected = float(np.mean([fm["ic"] > 0 for fm in folds.values()]))
    assert headline["pct_positive"] == expected


def test_regression_headline_ic_t_is_mean_over_stderr(regression_predictions) -> None:
    headline, folds = compute_prediction_fold_metrics(
        regression_predictions, task_type="regression"
    )
    fold_ics = np.array([fm["ic"] for fm in folds.values()])
    expected_t = float(np.mean(fold_ics) / (np.std(fold_ics) / np.sqrt(len(fold_ics))))
    assert math.isclose(headline["ic_t"], expected_t, rel_tol=1e-12)


def test_regression_n_folds_matches_unique_fold_ids(regression_predictions) -> None:
    headline, _ = compute_prediction_fold_metrics(regression_predictions, task_type="regression")
    assert headline["n_folds"] == 2


# -----------------------------------------------------------------------------
# 分类路径——必须遵守的核心约定
# -----------------------------------------------------------------------------


def test_classification_without_eval_col_raises_value_error(classification_predictions) -> None:
    # 中文说明
    # 这项防护检查防止我们再次引入用二元标签计算 IC 的错误。
    """The defensive check that saved us from re-introducing the IC-on-binary bug."""
    with pytest.raises(ValueError, match="eval_col"):
        compute_prediction_fold_metrics(
            classification_predictions, task_type="classification", class_values=[0, 1]
        )


def test_classification_missing_eval_col_raises_key_error(classification_predictions) -> None:
    with pytest.raises(KeyError, match="does_not_exist"):
        compute_prediction_fold_metrics(
            classification_predictions,
            task_type="classification",
            eval_col="does_not_exist",
            class_values=[0, 1],
        )


def test_classification_ic_is_computed_vs_continuous_return(
    regression_predictions, classification_predictions
) -> None:
    # 中文说明
    # 用 (y_score_cont, y_ret) 计算的分类 IC 必须等于用同一组数据
    # (y_score, y_true) 计算的回归 IC，从而证明分类分支没有
    # 在没有提示的情况下改用二元标签计算 IC。
    #
    # 我们先用原始的连续数据对运行回归，
    # 确定 IC 的预期值，再将用 (y_score_cont, y_ret)
    # 计算的分类 IC 与该参考值比较。计算分类 IC 时，通过显式设置
    # ``y_score_col`` 指定连续评分列。
    """The classification IC on (y_score_cont, y_ret) must equal the regression
    IC on the same (y_score, y_true) — proving classification did not silently
    fall back to IC-vs-binary.

    We compare against a regression run on the ORIGINAL continuous pair, to
    establish what the IC should be. Then we compare the classification IC
    on (y_score_cont, y_ret) against that reference. Classification's IC
    uses the CONTINUOUS score column via ``y_score_col`` override.
    """
    # 参考结果：用连续的真实值运行回归
    ref_headline, _ = compute_prediction_fold_metrics(
        regression_predictions, task_type="regression"
    )

    # 运行分类时，将连续评分列作为 ``y_score_col`` 传入，
    # 并让 ``eval_col`` 指向连续收益率。这两个列的组合
    # 应当能精确复现回归 IC。
    cls_headline, _ = compute_prediction_fold_metrics(
        classification_predictions,
        task_type="classification",
        y_score_col="y_score_cont",
        eval_col="y_ret",
        class_values=[0, 1],
    )

    assert math.isclose(cls_headline["ic_mean"], ref_headline["ic_mean"], rel_tol=1e-12)
    assert math.isclose(cls_headline["ic_std"], ref_headline["ic_std"], rel_tol=1e-12)


def test_classification_ic_differs_from_ic_on_binary_label(classification_predictions) -> None:
    # 中文说明
    # 合理性检查：用连续收益率计算的 IC 与错误地用二元标签计算的 IC
    # 应有明显差异。
    #
    # 我们用 y_true 的别名列作为 eval_col 来模拟这一错误，
    # 并检查所得 IC 是否与正确计算的结果不同。
    """Sanity: IC on continuous return is materially different from what you'd
    get if you wrongly computed IC on the binary label.

    We simulate the wrong behavior by aliasing y_true as eval_col and check
    that IC differs from the correct run.
    """
    correct, _ = compute_prediction_fold_metrics(
        classification_predictions,
        task_type="classification",
        y_score_col="y_score_cont",
        eval_col="y_ret",
        class_values=[0, 1],
    )

    # 构建一个让 eval_col 指向二元标签的数据框（模拟该错误）。
    wrong_df = classification_predictions.with_columns(y_ret_bin=pl.col("y_true"))
    wrong, _ = compute_prediction_fold_metrics(
        wrong_df,
        task_type="classification",
        y_score_col="y_score_cont",
        eval_col="y_ret_bin",
        class_values=[0, 1],
    )

    # 两个 IC 值必须有明显差异。如果它们一致，就无法区分用二元标签
    # 和用连续收益率计算的 IC，这条规则也就失去了意义。
    assert abs(correct["ic_mean"] - wrong["ic_mean"]) > 0.05


def test_classification_adds_auc_accuracy_logloss_to_headline(
    classification_predictions,
) -> None:
    headline, _ = compute_prediction_fold_metrics(
        classification_predictions,
        task_type="classification",
        y_score_col="y_score_cont",
        eval_col="y_ret",
        class_values=[0, 1],
    )
    for m in ("auc_roc", "auc_pr", "log_loss", "brier_score", "accuracy", "balanced_accuracy"):
        assert m in headline, f"missing classification metric {m!r} in headline"


def test_classification_headline_task_type_is_one(classification_predictions) -> None:
    headline, _ = compute_prediction_fold_metrics(
        classification_predictions,
        task_type="classification",
        y_score_col="y_score_cont",
        eval_col="y_ret",
        class_values=[0, 1],
    )
    assert headline["task_type"] == "classification"


def test_classification_auc_is_computed_on_binary_label(classification_predictions) -> None:
    # 中文说明
    # AUC / 准确率 / log_loss 均以二元标签 y_true 为依据，而不使用连续的
    # eval_col。如果分类评分与二元标签之间具有完全单调的关系，
    # 应当得到 AUC=1.0（远高于随机猜测的基准值 0.5）。
    """AUC / accuracy / log_loss go against the binary y_true, not the continuous
    eval_col. A classification score that is perfectly monotone in the binary
    label should yield AUC=1.0 (well above the chance baseline of 0.5).
    """
    headline, _ = compute_prediction_fold_metrics(
        classification_predictions,
        task_type="classification",
        y_score_col="y_score_cont",
        eval_col="y_ret",
        class_values=[0, 1],
    )
    # 评分具有很强的单调性 ⇒ AUC 较高（而非 0.5）
    assert headline["auc_roc"] > 0.9


# -----------------------------------------------------------------------------
# 边界情况
# -----------------------------------------------------------------------------


def test_single_fold_reports_zero_ic_std_and_null_t(regression_predictions) -> None:
    # 中文说明
    # 只有一折时无法衡量折间离散程度，因此没有可报告的 t 统计量。
    """One fold gives no cross-fold dispersion, so there is no t to report."""
    fold0_only = regression_predictions.filter(pl.col("fold_id") == 0)
    headline, _ = compute_prediction_fold_metrics(fold0_only, task_type="regression")
    assert headline["n_folds"] == 1
    assert headline["n_folds_ic"] == 1
    assert headline["ic_std"] == 0.0
    assert headline["ic_t"] is None


# -----------------------------------------------------------------------------
# IC 未定义的折
# -----------------------------------------------------------------------------


@pytest.fixture(scope="module")
def fourfold_predictions() -> pl.DataFrame:
    # 中文说明
    # 4 折 × 10 个日期 × 10 个实体，且 y_score ≈ y_true。
    """4 folds × 10 dates × 10 entities with y_score ≈ y_true."""
    rng = np.random.default_rng(7)
    rows = []
    for fold in range(4):
        for d in range(10):
            for e in range(10):
                y_true = float(rng.normal())
                rows.append(
                    {
                        "timestamp": f"2024-{fold + 1:02d}-{d + 1:02d}",
                        "symbol": f"S{e}",
                        "fold_id": fold,
                        "y_true": y_true,
                        "y_score": 0.8 * y_true + 0.2 * float(rng.normal()),
                    }
                )
    return pl.DataFrame(rows).with_columns(pl.col("timestamp").str.to_date())


@pytest.fixture(scope="module")
def predictions_with_one_constant_fold(fourfold_predictions) -> pl.DataFrame:
    # 中文说明
    # 编号为 3 的折给所有实体相同的评分，因此该折的横截面 IC 未定义。
    #
    # 当 L1 配置中的惩罚项把某一折的所有系数都压为零时，就会出现这种情况：
    # 预测值变为常数，每个日期的秩相关系数都未定义，
    # ``cross_sectional_ic`` 对该折返回 NaN。
    """Fold 3 scores every entity identically, so it has no cross-sectional IC.

    This is what an L1 config does when its penalty zeroes every coefficient on
    one fold: the predictions become constant, the per-date rank correlation is
    undefined, and ``cross_sectional_ic`` returns NaN for that fold.
    """
    return fourfold_predictions.with_columns(
        y_score=pl.when(pl.col("fold_id") == 3).then(1.0).otherwise(pl.col("y_score"))
    )


def test_constant_fold_yields_nan_fold_ic(predictions_with_one_constant_fold) -> None:
    # 中文说明
    # 以下测试的前提是，评分恒定的折确实会产生 NaN。
    """Precondition for the tests below: the constant fold really does produce NaN."""
    _, folds = compute_prediction_fold_metrics(
        predictions_with_one_constant_fold, task_type="regression"
    )
    assert all(np.isfinite(folds[f]["ic"]) for f in (0, 1, 2))
    assert not np.isfinite(folds[3]["ic"])


def test_undefined_fold_ic_does_not_zero_the_headline_t(
    predictions_with_one_constant_fold,
) -> None:
    # 中文说明
    # 某一折的 IC 为 NaN 时，不得将 ``ic_t`` 置为哨兵值 0.0。
    #
    # 回归测试。直接用 ``np.mean``/``np.std`` 聚合会使 NaN 传播到结果中，
    # 而 ``np.nan > 0`` 的值为 False，因此检查离散程度时会落入返回
    # ``0.0`` 的分支。这样一来，本来只是未能汇总 IC 的配置，却存入了“t = 0”，
    # 即“该 IC 与零无法区分”。随项目发布的 ETF 注册库中有六行记录：
    # 8 折的平均 IC 为 +0.054，同时却记录了 ``ic_t = 0.0``。
    """A NaN fold must not send ``ic_t`` to a sentinel 0.0.

    Regression test. Aggregating with plain ``np.mean``/``np.std`` propagated the
    NaN, and because ``np.nan > 0`` is False the dispersion guard fell through to
    ``0.0`` — storing "t = 0", i.e. "this IC is indistinguishable from zero", for
    configurations whose IC was simply never aggregated. Six rows in the shipped
    ETF registry carried ``ic_t = 0.0`` alongside a mean IC of +0.054 over 8 folds.
    """
    headline, folds = compute_prediction_fold_metrics(
        predictions_with_one_constant_fold, task_type="regression"
    )
    defined = np.array([folds[f]["ic"] for f in (0, 1, 2)])
    expected_t = float(np.mean(defined) / (np.std(defined) / np.sqrt(len(defined))))
    assert headline["ic_t"] is not None
    assert headline["ic_t"] != 0.0
    assert math.isclose(headline["ic_t"], expected_t, rel_tol=1e-12)


def test_headline_aggregates_over_the_folds_with_a_defined_ic(
    predictions_with_one_constant_fold,
) -> None:
    # 中文说明
    # ``ic_mean`` / ``ic_std`` 根据实际算出 IC 的折计算。
    """``ic_mean`` / ``ic_std`` come from the folds that produced an IC."""
    headline, folds = compute_prediction_fold_metrics(
        predictions_with_one_constant_fold, task_type="regression"
    )
    defined = [folds[f]["ic"] for f in (0, 1, 2)]
    assert math.isclose(headline["ic_mean"], float(np.mean(defined)), rel_tol=1e-12)
    assert math.isclose(headline["ic_std"], float(np.std(defined)), rel_tol=1e-12)


def test_n_folds_ic_counts_only_folds_with_an_ic(predictions_with_one_constant_fold) -> None:
    # 中文说明
    # ``n_folds`` 仍表示总折数，``n_folds_ic`` 则显示其中有多少折算出了 IC。
    """``n_folds`` stays the fold count; ``n_folds_ic`` exposes partial coverage."""
    headline, _ = compute_prediction_fold_metrics(
        predictions_with_one_constant_fold, task_type="regression"
    )
    assert headline["n_folds"] == 4
    assert headline["n_folds_ic"] == 3


def test_pct_positive_ignores_folds_without_an_ic(predictions_with_one_constant_fold) -> None:
    # 中文说明
    # 不得把 IC 为 NaN 的折计为 IC 非正的折。
    #
    # ``np.nan > 0`` 的值为 False，因此旧表达式会在没有提示的情况下
    # 把每个 IC 未定义的折都算作不支持该信号。
    """A NaN fold must not be counted as a non-positive one.

    ``np.nan > 0`` is False, so the old expression silently scored every
    undefined fold against the signal.
    """
    headline, folds = compute_prediction_fold_metrics(
        predictions_with_one_constant_fold, task_type="regression"
    )
    assert all(folds[f]["ic"] > 0 for f in (0, 1, 2))
    assert headline["pct_positive"] == 1.0


def test_single_defined_fold_reports_null_t(fourfold_predictions) -> None:
    # 中文说明
    # 四折中有三折的评分恒定 ⇒ 只有一个 IC ⇒ 无法衡量离散程度 ⇒ 无法计算 t 统计量。
    """Three of four folds constant ⇒ one IC ⇒ no dispersion ⇒ no t."""
    one_left = fourfold_predictions.with_columns(
        y_score=pl.when(pl.col("fold_id") == 0).then(pl.col("y_score")).otherwise(1.0)
    )
    headline, _ = compute_prediction_fold_metrics(one_left, task_type="regression")
    assert headline["n_folds"] == 4
    assert headline["n_folds_ic"] == 1
    assert headline["ic_mean"] is not None
    assert headline["ic_t"] is None


def test_headline_ic_is_null_when_no_fold_defines_one(fourfold_predictions) -> None:
    # 中文说明
    # 每一折的评分都恒定 ⇒ 没有可用于求均值的 IC，结果为 NULL 而非 0.0。
    """Every fold constant ⇒ nothing to average, and NULL rather than 0.0."""
    all_constant = fourfold_predictions.with_columns(y_score=pl.lit(1.0))
    headline, _ = compute_prediction_fold_metrics(all_constant, task_type="regression")
    assert headline["n_folds"] == 4
    assert headline["n_folds_ic"] == 0
    assert headline["ic_mean"] is None
    assert headline["ic_t"] is None
    assert headline["pct_positive"] is None


def test_accepts_pandas_dataframe(regression_predictions) -> None:
    # 中文说明
    # 传入的 pd.DataFrame 会在内部转换为 polars 数据框。
    """pd.DataFrame input is converted to polars internally."""
    import pandas as pd

    pdf = regression_predictions.to_pandas()
    assert isinstance(pdf, pd.DataFrame)
    headline, folds = compute_prediction_fold_metrics(pdf, task_type="regression")
    assert set(folds.keys()) == {0, 1}
    assert "ic_mean" in headline


def test_deterministic_across_calls(regression_predictions) -> None:
    # 中文说明
    # 重复调用产生的输出在数值上等价。
    #
    # BLAS 多线程可能在秩相关系数的求和过程中引入 <1e-13 的波动，
    # 因此我们检查结果是否近似相等，而不要求逐位一致。
    """Repeated calls produce numerically equivalent output.

    BLAS threading can introduce <1e-13 jitter in rank-correlation summations,
    so we use approximate equality rather than bit-exact.
    """
    a_head, a_folds = compute_prediction_fold_metrics(
        regression_predictions, task_type="regression"
    )
    b_head, b_folds = compute_prediction_fold_metrics(
        regression_predictions, task_type="regression"
    )
    for key in a_head:
        assert a_head[key] == pytest.approx(b_head[key], abs=1e-10), key
    for fold_id in a_folds:
        for key in a_folds[fold_id]:
            assert a_folds[fold_id][key] == pytest.approx(b_folds[fold_id][key], abs=1e-10), (
                f"fold {fold_id} / {key}"
            )


# -----------------------------------------------------------------------------
# 未定义的每日 IC（问题 #493）
#
# 如果某个日期的 IC 无法计算，ml4t-diagnostic 0.1.2 会将其记为 null。
# 以下测试处理另一种情况：该版本发布前写入的 `daily_metrics.parquet` 存储的是 NaN，
# 而 polars 执行 `drop_nulls` 后会保留 NaN，因此读取时如果
# 只依靠 drop_nulls，所得均值仍为 NaN。对实际生成的文件进行统计，
# 477 个文件中共有 32 个 NaN 和 0 个 null。
# -----------------------------------------------------------------------------


def test_defined_ic_drops_nan_as_well_as_null() -> None:
    # 中文说明
    # 仅用 `drop_nulls` 不够，`defined_ic` 会同时移除这两种形式的未定义值。
    """`drop_nulls` is not enough; `defined_ic` removes both spellings."""
    from case_studies.utils.notebook_contracts import defined_ic

    frame = pl.DataFrame({"ic": [0.1, float("nan"), None, -0.3]})

    assert frame.drop_nulls("ic").height == 3  # 执行 drop_nulls 后 NaN 仍然存在
    assert math.isnan(frame.drop_nulls("ic")["ic"].mean())

    kept = defined_ic(frame)
    assert kept.height == 2
    assert kept["ic"].to_list() == [0.1, -0.3]
    assert kept["ic"].mean() == pytest.approx(-0.1)


def test_defined_ic_passes_through_a_frame_without_an_ic_column() -> None:
    frame = pl.DataFrame({"date": ["2024-01-01"], "n_obs": [7]})
    from case_studies.utils.notebook_contracts import defined_ic

    assert defined_ic(frame).equals(frame)


def test_daily_ic_headline_survives_a_tied_date(regression_predictions) -> None:
    # 中文说明
    # 某一天的所有评分都相同时，不得使每日 IC 的汇总结果变为 NaN。
    """A date where every score ties must not turn the daily headline into NaN."""
    tied_date = regression_predictions["timestamp"].min()
    with_tie = regression_predictions.with_columns(
        y_score=pl.when(pl.col("timestamp") == tied_date).then(1.0).otherwise(pl.col("y_score"))
    )

    headline, _ = compute_prediction_fold_metrics(with_tie, task_type="regression")

    assert headline["ic_mean_daily"] is not None
    assert np.isfinite(headline["ic_mean_daily"])
    assert np.isfinite(headline["ic_t_hac"])
    # 排除评分全部相同的日期，不将其计为 IC 为零的一天。
    assert headline["ic_n_days"] == with_tie["timestamp"].n_unique() - 1


def test_load_daily_metrics_series_normalises_a_legacy_nan(tmp_path, monkeypatch) -> None:
    # 中文说明
    # 0.1.2 之前写入的 parquet 文件存储的是 NaN，加载器必须将其作为 null 返回。
    """A parquet written before 0.1.2 holds NaN; the loader must hand back null."""
    prediction_hash = "deadbeefcafe"
    artifact_dir = tmp_path / "run_log" / "predictions" / prediction_hash
    artifact_dir.mkdir(parents=True)
    pl.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-02", "2024-01-03"],
            "fold_id": [0, 0, 0],
            "ic": [0.2, float("nan"), -0.4],
            "n_obs": [12, 12, 12],
        }
    ).write_parquet(artifact_dir / "daily_metrics.parquet")

    monkeypatch.setattr(model_analysis, "get_case_study_dir", lambda _cs: tmp_path)
    loaded = model_analysis.load_daily_metrics_series("any_case_study", prediction_hash)

    assert loaded["ic"].is_nan().sum() == 0
    assert loaded["ic"].null_count() == 1
    assert loaded.drop_nulls("ic")["ic"].mean() == pytest.approx(-0.1)


def test_plot_rolling_daily_ic_ignores_an_undefined_date(monkeypatch) -> None:
    # 中文说明
    # 某一天的值为 NaN 时，不得使滚动均值曲线上整整一个窗口的点全部缺失。
    """One NaN day must not blank out a whole window of the rolling-mean line."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from case_studies.utils import model_viz as model_viz_module
    from case_studies.utils.model_viz import plot_rolling_daily_ic

    window = 20
    dates = pl.date_range(pl.date(2024, 1, 1), pl.date(2024, 3, 20), interval="1d", eager=True)
    ic = [0.05] * len(dates)
    ic[10] = float("nan")
    frame = pl.DataFrame({"date": dates, "ic": ic, "n_obs": [12] * len(dates)})

    # `plot_rolling_daily_ic` 将图传给 `show_with_alt`，后者会将图关闭。
    # 因此，随后调用 `plt.gcf()` 得到的是一张新的空图，
    # 下面的查找操作找不到任何曲线。原测试根本没有检验滚动均值，
    # 却因 IndexError 而失败。应在传递图时将其捕获，
    # 因为只有在这个时点，图中还保留着绘图对象。
    captured: list = []
    monkeypatch.setattr(model_viz_module, "show_with_alt", lambda fig, alt: captured.append(fig))

    plt.close("all")
    plot_rolling_daily_ic(frame, window=window, label="test")

    (fig,) = captured
    (line,) = [
        artist
        for artist in fig.axes[0].get_lines()
        if artist.get_label().startswith("Rolling mean")
    ]
    ydata = np.asarray(line.get_ydata(), dtype=float)

    # 只有开头尚未凑满窗口的点可以未定义。如果保留 NaN，还会有
    # `window` 个点缺失，因为覆盖该日期的每个窗口的均值都是 NaN。
    assert np.count_nonzero(~np.isfinite(ydata)) == window - 1
    assert np.isfinite(ydata[-1])
    plt.close("all")
