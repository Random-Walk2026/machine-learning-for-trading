# 中文说明
# 固定 ID 面板的实体纳入规则，以及该规则适用于哪些模型。
#
# 按代码逻辑，把这条规则放在 ``case_studies/utils/latent_factors/panel.py`` 中，紧挨着
# :func:`~case_studies.utils.latent_factors.panel.prepare_panel_data`，读起来最自然。
# 之所以放在这里，只有一个原因：该包的 ``__init__`` 有意无条件地导入 ``torch``，
# 以便在 ml4t 库加载前，优先使用 torch 自带的 cudart 解析符号。
# 因此，从该包导入任何内容都需要 torch，而读取这条规则的覆盖率检查
# 会在刻意不安装 torch 的环境中运行——CI 的 ``test-unit`` 只安装
# 其所运行的测试需要导入的依赖项。
#
# 因此，这条规则定义在一个不依赖 torch 的模块中，由 ``panel.py`` 导入。
# 规则仍然只有一处定义，也仍由面板构建器负责，改变的只有定义所在的文件。
"""The entity-eligibility rule a persistent-ID panel applies, and who is subject to it.

Here rather than in ``case_studies/utils/latent_factors/panel.py`` beside
:func:`~case_studies.utils.latent_factors.panel.prepare_panel_data`, which is where it
reads most naturally, for one reason: that package's ``__init__`` imports ``torch``
unconditionally and on purpose, so torch's bundled cudart wins symbol resolution before
the ml4t libraries load. Importing anything under it therefore requires torch, and the
coverage guard that reads this rule runs in environments that deliberately have no torch -
CI's ``test-unit`` installs the import surface of the tests it runs and nothing else.

So the definition lives in a module with no such dependency, and ``panel.py`` imports it.
There is still exactly one definition and the builder still owns it; only the file changed.
"""

from __future__ import annotations

import polars as pl

# : 这些潜在因子模型使用 ``prepare_panel_data`` 而非
# : ``prepare_ragged_panel_data`` 构建面板，因而适用下述规则。PCA
# : 对稠密的 ``T x N`` 收益率矩阵做分解，因此，如果某一列在大多数日期都缺失，
# : 就无法利用它与其他列之间的协方差。不规则面板构建器没有这一要求，因为
# : IPCA、CAE、SAE 和 SDF 在设计上都接受各日期实体构成不完全相同的截面数据。
PERSISTENT_PANEL_MODELS: frozenset[str] = frozenset({"pca"})

# : 实体要纳入固定 ID 面板，有观测记录的日期数占训练窗口总日期数的比例
# : 至少须达到此值。这个阈值并非调参所得，也不是质量标准：该比例低于一半，
# : 意味着在用于估计因子的窗口内，该实体在大多数日期都没有观测记录。
DEFAULT_MIN_COVERAGE = 0.5


def eligible_persistent_entities(
    keys: pl.DataFrame,
    *,
    entity_col: str,
    date_col: str,
    min_coverage: float = DEFAULT_MIN_COVERAGE,
) -> pl.DataFrame:
    # 中文说明
    # 返回观测足够密集、可纳入固定 ID 面板的实体，观测最完整的排在最前面。
    #
    # ``keys`` 包含用于判定实体资格的窗口内的各行 ``(entity, date)`` 记录。
    # 这个窗口是当前折的训练窗口，而非整个数据集。因此，若某个实体在研究期间中途上市，
    # 一旦滚动窗口移过其上市日期，它就会被纳入面板。
    #
    # 返回值是包含 ``(entity_col, len)`` 两列的数据框，而非名称列表，因为
    # ``prepare_panel_data`` 需要按既定顺序，用 ``max_entities`` 限制保留的实体数量。
    # 调用方若只需要名称，读取实体列即可。
    #
    # 这条规则只有这一处定义。覆盖率检查
    # （``notebook_contracts.undercovered_prediction_members``）也读取这一定义，
    # 因此，检查每个成员的覆盖率时，以其自身的构建器会纳入的实体为基准，而非以整个面板为基准，
    # 从而确保检查与构建器始终采用同一套纳入标准。
    """Entities dense enough for a persistent-ID panel, most complete first.

    ``keys`` is the ``(entity, date)`` rows of the window eligibility is judged over - the
    fold's training window, not the whole dataset, so an entity that lists partway through
    the study is admitted once the rolling window has moved past its start.

    Returned as a frame of ``(entity_col, len)`` rather than a list of names because
    ``prepare_panel_data`` truncates it with ``max_entities`` and needs the ordering to do
    that; callers wanting only the names read the column.

    This is the single definition of the rule. The coverage guard
    (``notebook_contracts.undercovered_prediction_members``) reads it too, so a member is
    charged against the entities its own builder would have admitted rather than against
    the full panel, and the two cannot drift.
    """
    n_dates_total = keys[date_col].n_unique()
    min_dates = max(int(n_dates_total * min_coverage), 10)
    return (
        keys.group_by(entity_col)
        .len()
        .filter(pl.col("len") >= min_dates)
        .sort(["len", entity_col], descending=[True, False])
    )


__all__ = [
    "DEFAULT_MIN_COVERAGE",
    "PERSISTENT_PANEL_MODELS",
    "eligible_persistent_entities",
]
