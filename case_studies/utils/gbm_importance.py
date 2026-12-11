# 中文说明
# 如何根据一组 LightGBM 增益重要性得分，列出按重要性排序的前 N 个特征。
#
# 本模块只依赖 Polars，因此不会导入任何会连带引入 lightgbm 或 torch 的模块。这样设计是为了避开这些依赖，而非为了让代码更整洁。
# `case_studies/utils/booster_paths.py` 只使用标准库也是出于同一原因。
# 负责按重要性排序的两个模块，即 `case_studies/utils/insight_chapter.py` 和
# `case_studies/utils/model_analysis.py`，都在模块作用域内导入 torch 和 lightgbm，
# 以应对加载顺序引起的竞态问题。这些问题与数据框排序无关，但排序规则的测试
# 只要经过其中任一模块，就会在 `test-unit` 环境的测试收集阶段失败，
# 因为该环境中这两个库都没有安装。
"""How a set of LightGBM gain importances becomes a ranked top-N feature list.

Polars only, so it imports nothing that pulls in lightgbm or torch. That is the
point rather than tidiness, and it is the same reason
`case_studies/utils/booster_paths.py` is standard library only: the two modules
that rank importances - `case_studies/utils/insight_chapter.py` and
`case_studies/utils/model_analysis.py` - import torch and lightgbm at module
scope for load-order races that have nothing to do with sorting a frame, and a
test of the ranking rule that had to reach through either of them failed at
collection on `test-unit`, which installs neither.
"""

from __future__ import annotations

import polars as pl


def top_features_by_gain(importance: pl.DataFrame, top_n: int) -> list[str]:
    # 中文说明
    # 从提升模型实际用于分裂的特征中取前 `top_n` 个，按重要性从高到低排列。
    #
    # `importance` 需要包含 `feature` 列和 `importance_norm` 列，调用方希望纳入平均值计算的每个
    # （特征，提升模型）组合各占一行。两个调用方都满足这一要求，但各自的取平均范围不同，这没有问题，因为排序规则与该范围无关。
    # `insight_chapter.load_gbm_feature_importance` 传入一个选定配置的各个折，
    # 因此按特征跨折取平均值。`model_analysis.load_gbm_feature_importance`
    # 传入案例研究中的所有 GBM 配置，因此按特征跨所有
    # （配置，折）组合取平均值。**合并数据会改变下述缺陷影响结果的频率**，
    # 但不会改变正确的排序规则：如果合并范围内没有任何提升模型用某个特征进行分裂，
    # 该特征就仍然没有名次，得分相同时也仍须按固定规则排定先后。
    #
    # 这里做了两件事，单用 ``sort(...).head(top_n)`` 都做不到。
    #
    # **无论 `top_n` 取何值，只要特征的平均增益不是有限正数，
    # 就将其排除。** 当且仅当没有任何一棵树用某个特征进行分裂时，该特征的增益为零，因此没有可报告的名次。但下游会读取名次：`12_gradient_boosting/12_case_study_insights` 会为每个共有特征报告
    # `linear_rank - gbm_rank`。在为 ETFs 选定的单个提升模型中，
    # 71 个特征中有 25 个的增益为零，而前 50 名的截取位置落在这些特征之中，
    # 导致四个从未用于分裂的特征也被报告为名次发生了变化。合并所有 GBM 配置后，
    # 零增益特征几乎消失了。2026-09-19 的测量显示，`nasdaq100_microstructure` 的 88 个特征中只有一个增益为零，
    # 而 `model_analysis` 处理的另外三个案例研究中一个也没有。
    # 这是因为一个提升模型忽略的特征，在另一个提升模型中可能用于分裂。
    #
    # **排序结果完全确定。** Polars 的排序不稳定，而所有零增益特征的得分又都相同，因此反复加载同一个提升模型，
    # 得到的前 50 个特征并不总是相同。在同一进程中加载三次，
    # sp500_options 上的对称差包含四个特征，ETFs 上则包含六个。
    # 现在得分相同时按特征名排定先后，因此哪些特征入选取决于提升模型本身，
    # 不会随运行而变。
    #
    # **`is_finite` 不是多余的保险措施，缺少它会导致筛选出错。** 调用方按每个折自身的最大增益
    # 做归一化，因此，如果某个折的提升模型一次分裂都没有进行，就会出现零除以零，
    # 传给本函数的该折每个特征的值都是 `NaN`。
    # `mean()` 会传播这个值，Polars 对 `NaN > 0` 的判断结果是 `True`，排序时又把 NaN 排在所有浮点数之上。
    # 因此，单用 `> 0` 筛选，恰好会保留本文档字符串所说应排除的那些特征，
    # 并将它们排在最前面。同分排序规则还会让这些特征按字母顺序排列，使错误结果也能复现。
    # 调用方不应传入一次分裂都没有的折。现在，`model_analysis.load_gbm_feature_importance` 会在归一化之前丢弃这样的折，
    # 而 `insight_chapter` 中的加载函数会拒绝整次运行。如果第三个调用方两种处理都不做，
    # 上述筛选规则仍然适用。2026-09-19 的测量显示，在合并加载函数处理的四个案例研究中，
    # 共计 331 个（配置，折）组合，没有一个的最大增益为零，
    # 因此截至当天发布的结果都没有触及这种情况。
    """The `top_n` features the boosters actually split on, most important first.

    `importance` needs a `feature` column and an `importance_norm` column, one row
    per (feature, booster) the caller wants averaged. Both callers satisfy that and
    they mean different things by it, which is fine because the rule does not care:
    `insight_chapter.load_gbm_feature_importance` passes one selected configuration's
    folds, so the mean is over folds; `model_analysis.load_gbm_feature_importance`
    passes every gbm configuration in the case study, so the mean is over
    (configuration, fold). **Pooling changes how often the defects below bite**, and
    it does not change what the right answer is: a feature no booster in the pool
    split on still has no rank, and ties still have to break somewhere fixed.

    Two things this does that a plain ``sort(...).head(top_n)`` did not.

    **A feature whose mean gain is not a positive finite number is left out, whatever
    `top_n` is.** Gain is zero exactly when no tree split on the feature, so it has no
    rank to report and a consumer reads one: `12_gradient_boosting/12_case_study_insights` reports
    `linear_rank - gbm_rank` per common feature. On the single selected ETFs booster,
    25 of 71 features carry zero gain and the top-50 cut landed inside that block, so
    four never-split features were reported with a rank shift. Pooled over every gbm
    configuration the zero block nearly vanishes - measured 2026-09-19, one feature of
    88 on `nasdaq100_microstructure` and none at all on the other three case studies
    `model_analysis` serves - because a feature one booster ignored another split on.

    **The order is fully determined.** Polars' sort is not stable and every zero-gain
    feature ties, so repeated loads of the same booster returned different 50s: the
    symmetric difference was four features on sp500_options and six on ETFs across
    three loads in one process. Ties break on the feature name, so the cut is a
    property of the boosters rather than of the run.

    **`is_finite` is not belt and braces and the filter is wrong without it.** A caller
    normalises by each fold's own maximum gain, so a fold whose booster made no split at
    all divides zero by zero and hands this function `NaN` for every feature of that
    fold. `mean()` propagates it, polars answers `True` to `NaN > 0`, and it sorts NaN
    above every float - so a bare `> 0` filter keeps exactly the features this docstring
    promises to drop and ranks them first, and the tie-break then makes that alphabetical
    and reproducible. The caller should not hand over a dead fold, and
    `model_analysis.load_gbm_feature_importance` now drops one before normalising while
    `insight_chapter`'s refuses the whole run; this is what holds if a third caller does
    neither. Measured 2026-09-19: no (configuration, fold) in the four case studies the
    pooled loader serves has a zero maximum, across 331 groups, so nothing published today
    reaches it.
    """
    ranked = (
        importance.group_by("feature")
        .agg(pl.col("importance_norm").mean().alias("mean_importance"))
        .filter(pl.col("mean_importance").is_finite() & (pl.col("mean_importance") > 0))
        .sort(["mean_importance", "feature"], descending=[True, False])
    )
    return ranked.head(top_n)["feature"].to_list()
