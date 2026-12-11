# 中文说明
# 按 LightGBM 的增益重要性选取前 N 个特征绘图的规则。
#
# 四个案例研究的 `model_analysis` 笔记本和
# `12_gradient_boosting/12_case_study_insights` 都使用 `case_studies/utils/gbm_importance.top_features_by_gain`
# 筛选图中显示的特征。这条规则有两项保证：从未用于分裂的特征不会出现在图中，
# 多次加载同一组提升模型时，入选的特征也不会改变。简单调用
# `sort(...).head(top_n)` 无法提供这两项保证。两种情况都是先在实际生成的图中出现，
# 后来才有了相应的测试。
#
# 本文件只导入这条规则，而它仅依赖 polars，因此本文件可以在必跑的
# `test-unit` 作业中运行。如果通过 `insight_chapter` 或 `model_analysis` 间接导入，
# 就会在模块级别引入 torch 或 lightgbm，本文件也就只能放进单独的
# `test-unit-image` 作业中运行。以前正是在那里测试这条规则的。
"""The rule that turns LightGBM gain importances into a charted top-N list.

`case_studies/utils/gbm_importance.top_features_by_gain` is what four case-study
`model_analysis` notebooks and `12_gradient_boosting/12_case_study_insights` cut their
feature figures with. Its two guarantees - a never-split feature is not charted, and
the cut does not move between loads of the same boosters - are the ones a plain
`sort(...).head(top_n)` did not give, and both were reached by a rendered figure
before they were reached by a test.

This file imports the rule alone, which is polars and nothing else, so it runs in the
required `test-unit` job. Reaching it through `insight_chapter` or `model_analysis`
would drag torch or lightgbm in at module scope and the file would have to be
quarantined into `test-unit-image`, which is where the rule's coverage used to live.
"""

import polars as pl

from case_studies.utils.gbm_importance import top_features_by_gain


def test_a_never_split_feature_is_not_charted_whatever_top_n_is() -> None:
    # 中文说明
    # 当且仅当所有树都未按某个特征分裂时，该特征的增益才为零，因此它不参与排名。
    #
    # 第 12 章计算排名变化的单元格为每个共有特征给出 `linear_rank - gbm_rank`，
    # 而旧的筛选方法把提升模型从未使用过的特征也传给了它。在选定的 ETF 提升模型中，
    # 71 个特征里有 25 个的增益为零，取前 50 名时，截断位置就落在这组
    # 零增益特征之中。
    """Gain is zero exactly when no tree split on the feature, so it has no rank.

    Chapter 12's rank-shift cell reports `linear_rank - gbm_rank` per common feature,
    and the old cut handed it features the booster never used: 25 of the 71 features on
    the selected ETFs booster carry zero gain and the top-50 cut landed inside that
    block.
    """
    importance = pl.DataFrame(
        {
            "feature": ["alpha", "beta", "gamma", "delta", "epsilon"],
            "importance_norm": [1.0, 0.5, 0.0, 0.0, 0.0],
        }
    )

    assert top_features_by_gain(importance, top_n=4) == ["alpha", "beta"]


def test_the_answer_does_not_depend_on_the_row_order_it_arrived_in() -> None:
    # 中文说明
    # Polars 的排序不稳定，因此截断位置一旦落在一组并列特征中，留下哪些特征就是任意的。
    #
    # 在同一进程中加载同一个提升模型三次，返回的特征集合在 ETF 案例中相差六个特征，
    # 在 sp500_options 中相差四个。
    """Polars' sort is not stable, so every tied block was cut at an arbitrary point.

    Three loads of one booster in one process returned feature sets differing by six
    on ETFs and four on sp500_options.
    """
    importance = pl.DataFrame(
        {
            "feature": ["alpha", "beta", "gamma", "delta", "epsilon"],
            "importance_norm": [1.0, 0.5, 0.0, 0.0, 0.0],
        }
    )
    expected = top_features_by_gain(importance, top_n=4)

    for ordering in (["feature"], ["importance_norm"], ["importance_norm", "feature"]):
        for descending in (True, False):
            shuffled = importance.sort(ordering, descending=descending)
            assert top_features_by_gain(shuffled, top_n=4) == expected


def test_a_nonzero_tie_breaks_on_the_feature_name() -> None:
    importance = pl.DataFrame(
        {
            "feature": ["zulu", "alpha", "mike"],
            "importance_norm": [0.4, 0.4, 0.9],
        }
    )

    assert top_features_by_gain(importance, top_n=2) == ["mike", "alpha"]


def test_a_tie_block_straddling_the_cut_is_resolved_the_same_way_every_time() -> None:
    # 中文说明
    # 已发布的图表实际遇到的情形。
    #
    # `top_n` 落在一组增益相等的特征中，因此哪些特征会出现在图中，
    # 完全由并列时的排序规则决定。没有这条规则，入选结果就取决于当次运行。
    """The case the published figures were actually exposed to.

    `top_n` lands inside a block of equal gains, so which members are charted is
    decided entirely by the tie-break. Without one the cut is a property of the run.
    """
    importance = pl.DataFrame(
        {
            "feature": ["echo", "alpha", "delta", "bravo", "charlie"],
            "importance_norm": [0.2, 0.2, 0.2, 0.2, 0.2],
        }
    )

    assert top_features_by_gain(importance, top_n=2) == ["alpha", "bravo"]
    assert top_features_by_gain(importance.reverse(), top_n=2) == ["alpha", "bravo"]


def test_the_mean_is_taken_across_every_row_a_feature_has() -> None:
    # 中文说明
    # 单个配置按各折取平均，合并多个配置时则按所有（配置，折）组合取平均。
    #
    # `model_analysis.load_gbm_feature_importance` 会合并案例研究中的所有 gbm 配置，
    # 而 `insight_chapter` 的加载器只读取一个配置。这条规则对传入的各行求平均，
    # 因此两种情况都适用。即使某个提升模型从未按某个特征分裂，只要另一个模型用过它，
    # 该特征就会保留。因此，合并配置后，零增益特征几乎全部消失：
    # nasdaq100_microstructure 的 88 个特征中只剩一个零增益特征，其余三个案例中一个也没有。
    """Which is folds for one configuration, and (configuration, fold) when pooled.

    `model_analysis.load_gbm_feature_importance` pools every gbm configuration in the
    case study while `insight_chapter`'s reads one, and the rule serves both because it
    averages whatever rows it is handed. A feature one booster never split on survives
    when another did, which is why the zero block nearly vanishes under pooling: one
    feature of 88 on nasdaq100_microstructure, none on the other three.
    """
    importance = pl.DataFrame(
        {
            "feature": ["alpha", "alpha", "beta", "beta", "gamma", "gamma"],
            "importance_norm": [1.0, 0.0, 0.4, 0.4, 0.0, 0.0],
        }
    )

    # alpha 的平均增益为 0.5，beta 为 0.4，因此 alpha 排在前面。gamma 各行的增益都为零，
    # 平均值也为零，因此直接剔除，不列在排名末尾。
    assert top_features_by_gain(importance, top_n=3) == ["alpha", "beta"]


def test_asking_for_more_than_there_are_returns_what_there_is() -> None:
    importance = pl.DataFrame({"feature": ["alpha", "beta"], "importance_norm": [0.3, 0.1]})

    assert top_features_by_gain(importance, top_n=50) == ["alpha", "beta"]


def _normalised(feature, fold_id, importance):
    # 中文说明
    # 构造两个加载器都会生成的数据框，并采用与它们相同的方法归一化。
    #
    # 这里写出实际的计算过程，因为要测试的是提升模型未做任何分裂时，
    # 该折归一化所产生的结果，即 `0 / 0`。如果测试夹具直接把
    # `0.0` 填入 `importance_norm`，就无法覆盖这种情况：两个加载器在这种情况下都不会输出该值，
    # 而先前手工填值的测试用例，即使存在其名称所指的缺陷，也照样通过。
    """The frame both loaders build, normalised the way they normalise it.

    Written out rather than hand-filled because the interesting input is what a fold
    whose booster made no split produces, and that is `0 / 0`. A fixture that types
    `0.0` into `importance_norm` instead cannot reach it: neither loader can emit that
    value, and the case that did so passed against the bug it was named for.
    """
    return pl.DataFrame(
        {"feature": feature, "fold_id": fold_id, "importance": importance}
    ).with_columns(
        importance_norm=pl.col("importance") / pl.col("importance").max().over("fold_id")
    )


def test_a_fold_whose_booster_made_no_split_normalises_to_nan_not_zero() -> None:
    # 中文说明
    # 这里用断言验证下面两个用例的前提，不直接假定它成立。
    """The premise of the two cases below, asserted rather than assumed."""
    frame = _normalised(["alpha", "beta"], [0, 0], [0.0, 0.0])

    assert frame["importance_norm"].is_nan().all()
    # 这里也验证 polars 自身的比较结果，正是这个结果使简单的筛选条件出错。
    assert pl.DataFrame({"x": [float("nan")]}).select(pl.col("x") > 0).item() is True


def test_a_dead_fold_cannot_turn_the_ranking_into_an_alphabetical_list() -> None:
    # 中文说明
    # 这条规则要防止的就是下面这种错误。缺少检查时，错误不会显现出来。
    #
    # `mean()` 会传播 NaN，`NaN > 0` 的结果是 True，而 polars 排序时将 NaN 视为大于所有浮点数，
    # 因此只用 `> 0` 筛选，恰好会保留规则本应剔除的特征，并把它们排在最前面。
    # 再用名称打破并列，这些特征就会按字母顺序排列，错误的结果也可以复现。
    # 这里，只有 `zeta` 被树用于分裂。
    """The failure this rule exists to prevent, and it is silent without the guard.

    `mean()` propagates NaN, `NaN > 0` is True, and polars sorts NaN above every float,
    so filtering on `> 0` alone keeps exactly the features the rule promises to drop and
    ranks them first - and the name tie-break then makes that alphabetical and
    reproducible. Here `zeta` is the only feature any tree split on.
    """
    frame = _normalised(
        ["zeta", "alpha", "beta", "zeta", "alpha", "beta"],
        [0, 0, 0, 1, 1, 1],
        [0.0, 0.0, 0.0, 100.0, 50.0, 0.0],
    )

    charted = top_features_by_gain(frame, top_n=2)
    assert "alpha" not in charted and "beta" not in charted
    # 没有任何特征留下，因为未发生分裂的折会使每个特征的均值都变成 NaN。因此，
    # 加载器会在归一化之前剔除这样的折，而不依赖这里的筛选。
    assert charted == []


def test_a_frame_where_nothing_was_split_on_charts_nothing() -> None:
    # 中文说明
    # 如果一次运行中的每一折都没有发生分裂，调用方使用 `is_in([])` 后就会画出
    # 一张空图，而不会任意选取特征绘图。
    """A run whose every fold is dead, and the caller's `is_in([])` then renders an
    empty figure rather than an arbitrary one."""
    frame = _normalised(["alpha", "beta"], [0, 0], [0.0, 0.0])

    assert top_features_by_gain(frame, top_n=5) == []
