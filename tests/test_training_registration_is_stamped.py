# 中文说明
# 每个登记训练运行的笔记本都必须通过会写入版本标记的代码路径完成登记。
#
# ``case_studies/utils/registry/specs.py`` 设置了 ``IDENTITY_VERSION = 3``，但迁移前的构建器 ``build_training_spec`` 在任何模型族分支中都不写入这个版本标记。未标记的规格按旧版本投影，``catalog.py`` 只会将其映射为 ``legacy``，不会映射为 ``current``。凡是未标为 ``current`` 的记录都不会被标为 ``complete``，因此 ``official_prediction_catalog`` 会在解析时将其排除。
#
# 发生这种情况时，整个过程都不会抛出异常。笔记本照常打印 IC 表并登记各行记录，返回的正式预测集合却是空的。由于 ``load_prediction_index`` 不按 ``complete`` 筛选，下游回测阶段仍会照常使用这些记录。``nasdaq100_microstructure`` 的 ``14_backtest`` 预览基于这些预测集完成了 936 次回测，而正式目录对这些预测集的解析结果为零行。十五个小时的计算都花在了一个正式目录中并不存在的集合上。这项测试就是为了防止问题重现，因为恰恰是在一切看似成功时，故障悄无声息地发生了。
#
# ``run_dl_cv`` 是最后一个仍使用无版本标记构建器的函数。同一文件中已完成迁移的 ``ResolvedSpec.create`` 总会写入版本标记，``run_model_population`` 最终调用的就是它。因此，笔记本调用这两条路径中的哪一条，决定了它登记的记录能否用于交易，而两种调用在调用处看起来都很普通。
#
# 2026-09-05 的检查发现，只剩一个调用方，位于一个已暂停的案例研究中。现在就锁定这个已知调用，是因为只要有人再添加一次看起来与其他调用毫无区别的调用，数量就会增加，而任何测试、检查关卡或笔记本输出都不会提示这一点。
"""Every notebook that registers a training run must go through the stamped path.

``case_studies/utils/registry/specs.py`` sets ``IDENTITY_VERSION = 3`` and
``build_training_spec`` - the pre-migration builder - never stamps it, on any family
branch. An unstamped spec projects at the legacy version, ``catalog.py`` maps it to
``legacy`` and never ``current``, and a row that is not ``current`` is never ``complete``,
so ``official_prediction_catalog`` resolves it away.

Nothing raises when that happens. The notebook prints a normal IC table, registers its
rows, and the official population comes back empty; ``load_prediction_index`` does not
filter on ``complete``, so a backtest stage downstream consumes the rows happily.
``nasdaq100_microstructure``'s ``14_backtest`` preview ran 936 backtests to completion off
prediction sets whose official catalog resolved to zero rows - fifteen hours of compute on
a population that did not officially exist. That is what this test exists to stop
recurring, because the failure is silent at exactly the point where it looks like success.

``run_dl_cv`` is the last function still on the unstamped builder. Its migrated sibling in
the same file, ``ResolvedSpec.create``, stamps unconditionally, and ``run_model_population``
reaches that one - so which of the two a notebook calls decides whether its rows can be
traded, and the two calls look equally ordinary at the call site.

Measured on 2026-09-05: one caller remains, in a parked case study. The point of pinning it
now is that the count can only go up by someone adding a call that looks like every other
one, and no test, gate or notebook output would say so.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
CASE_STUDIES = REPO_ROOT / "case_studies"

# `us_equities_panel` 已暂停：工作树、分支和登记库均保留原状，期间不执行任何运行，因此在恢复前，其笔记本无法登记任何内容。这里明确列出它，而不默默跳过，这样一旦恢复该案例研究，测试就会失败，迁移也就成了首次正式深度学习运行的前提，不会等到运行结束后才发现还需要迁移。
#
# 这条记录标明了待迁移的笔记本，绝不能将其删除：书中的表 13.5 引用了 `12_dl_weekly`，它也参与候选筛选，因此为了通过测试而删除它，会连同一项已发表的结果一起删掉。
KNOWN_UNMIGRATED = {"us_equities_panel/12_dl_weekly.py"}


def _notebook_sources() -> list[Path]:
    # 中文说明
    # 所有案例研究笔记本，不包括 `utils/` 下的共享辅助模块。
    """Every case-study notebook, excluding the shared helper modules under `utils/`."""
    return sorted(
        path
        for path in CASE_STUDIES.glob("*/*.py")
        if path.parent.name != "utils" and not path.name.startswith("_")
    )


def _calls_unstamped_runner(source: str) -> bool:
    # 中文说明
    # 模块调用 ``run_dl_cv`` 时返回 True。
    #
    # 匹配针对抽象语法树（AST）进行，不做文本匹配，因此名称出现在 Markdown 单元格、文档字符串或注释中都不算调用。有几个笔记本正是在这些地方讨论迁移的。
    """True when the module calls ``run_dl_cv``.

    Matched on the AST rather than on the text, so the name appearing in a markdown cell,
    a docstring or a comment - which is how several of these notebooks discuss the
    migration - does not count as calling it.
    """
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
        if name == "run_dl_cv":
            return True
    return False


@pytest.mark.parametrize("notebook", _notebook_sources(), ids=lambda p: f"{p.parent.name}/{p.name}")
def test_no_notebook_registers_through_the_unstamped_builder(notebook: Path) -> None:
    relative = f"{notebook.parent.name}/{notebook.name}"
    calls_it = _calls_unstamped_runner(notebook.read_text())

    if relative in KNOWN_UNMIGRATED:
        assert calls_it, (
            f"{relative} is listed as unmigrated and no longer calls run_dl_cv. Remove it "
            "from KNOWN_UNMIGRATED - the list is what makes the remaining exposure legible, "
            "and an entry that no longer describes anything hides that the work is done."
        )
        pytest.skip(f"{relative}: known unmigrated, and its case study is parked")

    assert not calls_it, (
        f"{relative} calls run_dl_cv, which builds its specs through build_training_spec "
        "and stamps no identity_version. Its rows would register at the legacy version, "
        "resolve as incomplete, and be filtered out of every official population - with "
        "nothing raising. Call run_model_population instead, which reaches ResolvedSpec."
    )


def test_the_unstamped_builder_still_stamps_nothing() -> None:
    # 中文说明
    # 这里验证上面那项测试的前提，而不直接假定它成立。
    #
    # 如果 ``build_training_spec`` 有朝一日开始写入 ``identity_version`` 标记，这项参数化测试所防范的缺陷就不复存在了。届时应删除该测试，以免让人以为它仍在发挥保护作用。
    """The premise of the test above, checked rather than assumed.

    If ``build_training_spec`` ever starts stamping ``identity_version``, the parametrized
    test is guarding against a defect that no longer exists and should be deleted rather
    than left to look like it is protecting something.
    """
    from case_studies.utils.registry import build_training_spec

    # 这里使用真实的预设，因为构建器会按名称解析预设。预设属于哪个模型族并不重要，相关问题已确认该函数的所有分支都不写入版本标记。
    spec = build_training_spec("deep_learning", "nlinear", "label", n_folds=2)
    assert "identity_version" not in spec, (
        "build_training_spec now stamps identity_version, so run_dl_cv is no longer the "
        "unstamped path and this whole file has nothing left to protect. Delete it, and "
        "cite the commit that changed the builder."
    )
