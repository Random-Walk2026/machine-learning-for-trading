# 中文说明
# 对重建尚未生成所需输入的笔记本，跳过其测试。
#
# 重建会从头生成每个案例研究的全部产物。重建期间，如果某个阶段尚未运行，
# 下游笔记本就没有输入可读，其测试也会因此失败。这种失败不能说明笔记本本身有问题。
# `main` 上的二十九项失败中，有二十四项属于这种情况，
# 导致这套测试已有一个月无法提供有意义的反馈。
#
# 如果只在 ``overrides.yaml`` 中设置 ``skip: true``，就会带来更糟的问题：
# 只要没人移除跳过声明，相应测试就会悄无声息地停跑。因此，此处声明的跳过条件
# 仅在注册表也表明输入缺失时才生效。
#
#     case_studies/fx_pairs/12_model_analysis:
#       awaiting_rebuild:
#         needs: {family: deep_learning, of: fx_pairs}
#         issue: 874
#
# ``needs`` 指明必须存在的对象：一个 ``family``、一个 ``backtest_stage``、笔记本
# 按名称查找的正式 ``populations``，或者仅要求 ``registry`` 本身存在。一旦注册表中有了完整的模型族，
# 跳过条件便立即失效，测试随即运行。这样，跳过条件不会在其理由消失后继续生效，也无需谁
# 记着删除它。只要有条目的条件已经满足，``test_awaiting_rebuild.py`` 就会让构建失败，
# 使过期声明表现为明确的测试失败，避免测试覆盖悄然出现空缺。
#
# 判断以注册表为准，不看日期，也不看核对清单。
# agents 仓库中的 ``scripts/case_study_completion.py`` 读取的也是这些表。
"""Skips for notebooks whose inputs the rebuild has not produced yet.

The rebuild regenerates every case-study artifact from scratch. While it is in progress a
notebook downstream of a stage that has not run has nothing to read, and its test fails for a
reason that says nothing about the notebook. Twenty-four of the twenty-nine failures on `main`
are that, and they have made the suite uninformative for a month.

A plain ``skip: true`` in ``overrides.yaml`` would trade one problem for a worse one: a skip
nobody removes is a test that has silently stopped running. So a skip declared here is honoured
only while the registry agrees the input is missing.

    case_studies/fx_pairs/12_model_analysis:
      awaiting_rebuild:
        needs: {family: deep_learning, of: fx_pairs}
        issue: 874

``needs`` names what has to exist: a ``family``, a ``backtest_stage``, the official
``populations`` a notebook resolves by name, or bare ``registry``. The moment the registry holds a complete family, the skip
stops applying and the test runs - so the skip cannot outlive its reason, and nobody has to
remember to delete it. ``test_awaiting_rebuild.py`` fails the build on any entry whose condition
is already satisfied, so a stale declaration is a red test rather than a quiet gap.

The registry is the authority, not a date and not a checklist:
``scripts/case_study_completion.py`` in the agents repo reads the same tables.
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

ARTIFACT_ROOT = Path(
    os.environ.get("ML4T_ARTIFACT_ROOT", str(Path.home() / "ml4t" / "artifacts" / "case_studies"))
)


def _registry(case_study: str) -> Path:
    return ARTIFACT_ROOT / case_study / "run_log" / "registry.db"


def family_is_available(case_study: str, family: str, *, label: str | None = None) -> bool:
    # 中文说明
    # 注册表中是否至少有一个属于 ``family`` 且已生成预测结果的配置。
    #
    # 必须已生成预测结果，仅完成训练还不够。nasdaq100_microstructure 的 GBM 有十五条训练记录，却没有
    # 任何预测集，下游笔记本读取该注册表时便找不到可读的预测结果。
    # 模型族即使完成了训练，只要没有产出预测结果，就仍不可用。
    """Whether the registry holds at least one predicted configuration for ``family``.

    Predicted, not trained: nasdaq100_microstructure's GBM had fifteen training rows and no
    prediction sets, and a downstream notebook reading that registry finds nothing to read. A
    family that trained and produced nothing is not available.
    """
    db = _registry(case_study)
    if not db.is_file():
        return False
    query = """
        select count(*)
          from training_runs t
          join prediction_sets p on p.training_hash = t.training_hash
         where t.family = ?
    """
    params: list[str] = [family]
    if label:
        query += " and t.label = ?"
        params.append(label)
    try:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    except sqlite3.OperationalError:
        return False
    try:
        return bool(con.execute(query, params).fetchone()[0])
    except sqlite3.DatabaseError:
        # 如果按当前数据库模式无法读取注册表，笔记本同样无法读取它。
        return False
    finally:
        con.close()


def backtest_stage_is_available(case_study: str, stage: str) -> bool:
    # 中文说明
    # 注册表中是否有 ``stage`` 阶段（信号、配置等）的回测运行记录。
    """Whether the registry holds a backtest run at ``stage`` (signal, allocation, ...)."""
    db = _registry(case_study)
    if not db.is_file():
        return False
    try:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    except sqlite3.OperationalError:
        return False
    try:
        return bool(
            con.execute("select count(*) from backtest_runs where stage = ?", (stage,)).fetchone()[
                0
            ]
        )
    except sqlite3.DatabaseError:
        return False
    finally:
        con.close()


def missing_populations(case_study: str, names: list[str]) -> list[str]:
    # 中文说明
    # ``names`` 中的哪些名称在注册表中没有对应的正式样本总体。
    #
    # 模型分析笔记本按名称查找样本总体，而且必须找到它要查的*每一个*名称。
    # 四个中只找到三个，和一个都找不到一样，都无法运行。因此要检查的是名称集合，
    # 而非名称数量。跳过理由也应列出实际缺失的名称，以免在注册表明明有内容时
    # 却称其为空。
    #
    # 在引入研究边界之前写入的注册表根本没有 ``official_populations`` 表。
    # 这与表已存在却查不到记录是两种情况，但在这里得到的答案相同：
    # 笔记本都找不到所需的样本总体。
    """Which of ``names`` the registry has no official population for.

    A model-analysis notebook resolves populations by name, and it needs *every* name it
    resolves: three of four present is as unrunnable as none. So the condition is the set,
    not the count, and the reason names what is actually absent rather than saying the
    registry is empty when it is not.

    A registry written before the research boundary has no ``official_populations`` table at
    all, which is not the same as having it and finding nothing, but it answers the same way
    here: either way there is no population for the notebook to resolve.
    """
    db = _registry(case_study)
    if not db.is_file():
        return list(names)
    try:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    except sqlite3.OperationalError:
        return list(names)
    try:
        if not con.execute(
            "select 1 from sqlite_master where type = 'table' and name = 'official_populations'"
        ).fetchone():
            return list(names)
        present = {row[0] for row in con.execute("select distinct name from official_populations")}
    except sqlite3.DatabaseError:
        return list(names)
    finally:
        con.close()
    return [name for name in names if name not in present]


def unmet_reason(declaration: dict) -> str | None:
    # 中文说明
    # 若声明的输入仍然缺失，则返回跳过测试的理由，否则返回 None。
    #
    # 返回 None 使跳过条件自动失效：一旦重建生成了所需输入，
    # 此函数就不再返回跳过理由，测试会重新运行，无需修改任何文件。
    """The skip reason if the declared input is still missing, else None.

    Returning None is what makes the skip self-expiring: once the rebuild produces the input,
    this stops returning a reason and the test runs again with no edit to any file.
    """
    needs = declaration.get("needs") or {}
    case_study = needs.get("of")
    if not case_study:
        raise ValueError(f"awaiting_rebuild needs.of is required: {declaration!r}")

    if family := needs.get("family"):
        label = needs.get("label")
        if family_is_available(case_study, family, label=label):
            return None
        target = f"{case_study} {family}" + (f" ({label})" if label else "")
        return f"awaiting rebuild: no predicted {target} in the registry"

    if stage := needs.get("backtest_stage"):
        if backtest_stage_is_available(case_study, stage):
            return None
        return f"awaiting rebuild: no {case_study} backtest at stage {stage!r} in the registry"

    if declared := needs.get("populations"):
        names = [declared] if isinstance(declared, str) else list(declared)
        if not names:
            raise ValueError(f"awaiting_rebuild needs.populations is empty: {declaration!r}")
        absent = missing_populations(case_study, names)
        if not absent:
            return None
        return (
            f"awaiting rebuild: {case_study} has no official population named "
            f"{', '.join(repr(name) for name in absent)}"
        )

    if not _registry(case_study).is_file():
        return f"awaiting rebuild: {case_study} has no registry yet"
    return None
