# 中文说明
# 在评估阶段执行连接前，必须先确定 ``model_based.parquet`` 中每行应取哪一折。
#
# ``04_model_based_features`` 在前推验证的每一折上分别拟合特征，因此生成的数据文件
# 以 ``(timestamp, symbol, fold)`` 为键。如果评估笔记本仅按 ``(timestamp, symbol)``
# 将其连接到金融面板，每行就会出现多次，次数等于覆盖该行的折数。
# 这会使所有下游统计量虚高，还可能耗尽内存。
#
# 以下检查彼此独立，因为即使缺陷存在，单独执行其中任何一项也可能通过：
#
# * :func:`test_fold_resolution_yields_unique_join_keys` 直接在数据文件上验证，
#   将每一折限制在自身的验证窗口内后，每个连接键只剩一行。
#   这项检查在数据层面验证该不变量，需要使用已生成的数据文件。
# * :func:`test_evaluation_excludes_fold_from_feature_columns` 通过源码验证，
#   所有评估笔记本都没有把 ``fold`` 当作特征，也没有通过去重来选择折。
#   去重会任意保留一折，无法确保保留的是
#   将该行作为样本外数据的那一折。
#
# 如果某个案例研究的阶段 04 已改为按计划重新拟合，就没有需要处理的折维度：
# 其数据文件中每个连接键只有一行，两项检查都没有适用对象。
# 文件级检查根据文件模式跳过这类文件。源码级检查也需要等价的跳过条件，
# 但它运行所在的作业不检出任何数据文件，所以只能从笔记本本身判断。
# 如果笔记本*拒绝*含折列的数据，即在 ``"fold" in <frame>.columns`` 成立时
# 抛出异常或触发断言失败，就已经确立了所需前提，随后构建的列表不可能包含这个键。
# 这与下文 ``drop("fold")`` 条款允许跳过检查的情形等价，
# 只是这里通过前置条件表达，而非通过修改数据来实现。
# * :func:`test_validation_windows_also_narrow_the_evaluation_panel` 验证，
#   依据验证窗口确定每行所属折的笔记本，也只在这些窗口内
#   筛选特征。只确定折却不缩小筛选范围，是另一种错误做法：此时第 9 章的特征
#   只在其窗口覆盖的那部分时段内有值，覆盖率检查便会因为这一设计特性
#   将其剔除。2026-08-06，这项检查就曾将 ``nasdaq100_microstructure`` 中
#   全部二十个基于模型的特征剔除。
"""The fold dimension of ``model_based.parquet`` must be resolved before the eval join.

``04_model_based_features`` fits its features per walk-forward fold, so the artifact is
keyed ``(timestamp, symbol, fold)``. An evaluation notebook that joins it onto the
financial panel on ``(timestamp, symbol)`` alone multiplies every row by the number of
folds covering it, which inflates every downstream statistic and can exhaust memory.

Independent checks, because each alone is passable while the bug is present:

* :func:`test_fold_resolution_yields_unique_join_keys` proves on the artifact itself
  that restricting each fold to its own validation window leaves one row per join key.
  It is the data-level statement of the invariant and needs the built artifacts.
* :func:`test_evaluation_excludes_fold_from_feature_columns` proves from the source
  that no evaluation notebook treats ``fold`` as a feature, and that none resolves the
  fold dimension by de-duplicating, which keeps an arbitrary fold rather than the one
  the row is out of sample in.

A case study whose stage 04 has been converted to a refit schedule has no fold dimension
to resolve: its artifact is one row per join key, and there is nothing for either check to
be about. The artifact-level check skips such a file on its schema. The source-level check
needs the equivalent, and takes it from the notebook rather than from the artifact, because
it runs in a job that checks out no artifacts: a notebook that *refuses* a fold column -
raising or asserting on ``"fold" in <frame>.columns`` - has established the premise, and a
list built after that cannot pick the key up. That is the same escape the ``drop("fold")``
clause below already grants, stated as a precondition instead of as a mutation.
* :func:`test_validation_windows_also_narrow_the_evaluation_panel` proves that a
  notebook which resolves the fold dimension by validation window also screens on
  those windows. Resolving without narrowing is a second wrong answer: a Chapter 9
  feature then exists on the fraction of the span its windows reach, and the coverage
  gate removes it for a property of its design. It removed all twenty model-based
  features from ``nasdaq100_microstructure`` on 2026-08-06.
"""

from __future__ import annotations

import ast
from pathlib import Path

import polars as pl
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
CASE_STUDIES = REPO_ROOT / "case_studies"
JOIN_KEY_CANDIDATES = ("timestamp", "symbol", "product", "position")


def _evaluation_notebooks() -> list[Path]:
    # 中文说明
    # 所有阶段 05 的评估笔记本，无论各案例研究实际给该阶段编了什么号。
    """Every stage-05 evaluation notebook, however its case study numbers the stage."""
    found = sorted(CASE_STUDIES.glob("*/05_evaluation.py"))
    found += sorted(CASE_STUDIES.glob("*/04_evaluation.py"))
    return found


def _model_based_artifacts() -> list[Path]:
    return sorted(CASE_STUDIES.glob("*/features/model_based.parquet"))


@pytest.mark.parametrize("artifact", _model_based_artifacts(), ids=lambda p: p.parent.parent.name)
def test_fold_resolution_yields_unique_join_keys(artifact: Path) -> None:
    # 中文说明
    # 将每一折限制在自身的验证窗口内后，每个连接键只剩一行。
    """Restricting each fold to its validation window leaves one row per join key."""
    from utils.artifact_specs import (
        load_setup_config,
        resolve_label_buffer,
        resolve_label_buffer_unit,
    )
    from utils.cv_splits import generate_cv_splits

    case_study = artifact.parent.parent.name
    schema = pl.read_parquet_schema(artifact)
    if "fold" not in schema:
        pytest.skip(f"{case_study}: model_based.parquet is not fold-keyed")

    join_cols = [c for c in JOIN_KEY_CANDIDATES if c in schema]
    date_col = "timestamp"

    setup = load_setup_config(case_study)
    primary = setup["labels"]["primary"]
    label_path = artifact.parent.parent / "labels" / f"{primary}.parquet"
    if not label_path.exists():
        pytest.skip(f"{case_study}: no label artifact at {label_path.name}")

    # 除了缓冲长度，还要传入 `buffer_unit`。`generate_cv_splits` 默认将其设为 `sessions`，
    # 因此一旦省略它，无论案例研究声明的单位是什么，都会按交易日推导各折。
    # 这正是按日历确定预测期时出现过的缺陷。如果这里也省略单位，
    # 测试就会拿使用日历缓冲区的数据文件与按交易日推导的窗口比较，
    # 并把两者的差异误判为对齐失败。
    splits = generate_cv_splits(
        pl.scan_parquet(label_path).select(date_col).unique().sort(date_col).collect(),
        case_study_id=case_study,
        label_buffer=resolve_label_buffer(case_study, primary, setup),
        buffer_unit=resolve_label_buffer_unit(case_study, primary, setup),
    )
    windows = {int(s["fold"]): (s["val_start"], s["val_end"]) for s in splits}
    ts_dtype = schema[date_col]

    resolved = (
        pl.scan_parquet(artifact)
        .filter(pl.col("fold").is_in(list(windows)))
        .filter(
            pl.col("fold")
            .replace_strict({f: lo for f, (lo, _) in windows.items()}, default=None)
            .cast(ts_dtype)
            <= pl.col(date_col)
        )
        .filter(
            pl.col(date_col)
            <= pl.col("fold")
            .replace_strict({f: hi for f, (_, hi) in windows.items()}, default=None)
            .cast(ts_dtype)
        )
        .drop("fold")
    )
    n_rows = resolved.select(pl.len()).collect().item()
    n_keys = resolved.select(join_cols).unique().select(pl.len()).collect().item()

    assert n_rows == n_keys, (
        f"{case_study}: fold resolution leaves {n_rows - n_keys:,} duplicate "
        f"{join_cols} rows, so validation windows overlap and a fitted feature would "
        f"take two values on one date"
    )


def _feature_list_assignments(tree: ast.Module) -> list[tuple[str, ast.ListComp]]:
    # 中文说明
    # 形如 ``<name>_cols = [c for c in <frame>.columns if ...]`` 的赋值语句。
    """Assignments of the form ``<name>_cols = [c for c in <frame>.columns if ...]``."""
    out: list[tuple[str, ast.ListComp]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.ListComp):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id.endswith("_cols"):
                out.append((target.id, node.value))
    return out


def _names_the_columns_of_a_frame(comparator: ast.expr, definitions: dict[str, str]) -> bool:
    # 中文说明
    # 当该表达式表示数据框的列名列表时返回 True。
    #
    # 三种写法都能取得同一份列表，这里识别拒绝折列的逻辑时，三种都要考虑。
    # ``frame.columns`` 是即时求值时的写法。``LazyFrame`` 没有 ``.columns``，因此惰性
    # 读取使用 ``scan.collect_schema().names()``。惰性读取数据文件的笔记本
    # 只能这样写，而大型面板必须采用惰性读取。
    # 第三种写法是先将上述任一表达式的结果绑定到一个名称；
    # 笔记本还要将这份列表用于其他用途时，就会这样做。
    """True when this expression is a frame's column list.

    Three spellings reach the same list and all three are the refusal this looks for.
    ``frame.columns`` is the eager one. A ``LazyFrame`` has no ``.columns``, so the lazy
    reader spells it ``scan.collect_schema().names()``, and a notebook that reads the
    artifact lazily - which the large panels have to - can only write it that way. The
    third is either of those bound to a name first, which is what a notebook does when the
    list is also used for something else.
    """
    if isinstance(comparator, ast.Attribute) and comparator.attr == "columns":
        return True
    if (
        isinstance(comparator, ast.Call)
        and isinstance(comparator.func, ast.Attribute)
        and comparator.func.attr == "names"
    ):
        return True
    if isinstance(comparator, ast.Name):
        bound = definitions.get(comparator.id, "")
        return ".columns" in bound or "collect_schema" in bound
    return False


def _refuses_a_fold_column(source: str) -> bool:
    # 中文说明
    # 如果笔记本遇到带有 ``fold`` 列的数据文件就停止读取，则返回 True。
    #
    # 匹配的是抽象语法树（AST）而非文本，因此 Markdown 单元格中的一句话
    # 即使碰巧提到该列，也不会匹配。只有将字面量 ``"fold"``
    # 与数据框的列名列表做成员关系比较才算匹配，
    # ``assert "fold" not in frame.columns`` 和 ``if "fold" in frame.columns: raise`` 都属于这种形式。
    """True when the notebook stops rather than read an artifact carrying ``fold``.

    Matched on the AST rather than on the text, so a sentence in a markdown cell that
    happens to mention the column cannot satisfy it. What counts is a comparison of the
    literal ``"fold"`` against a frame's column list, which is the shape both
    ``assert "fold" not in frame.columns`` and ``if "fold" in frame.columns: raise`` take.
    """
    tree = ast.parse(source)
    definitions = _name_definitions(source, tree)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Compare) or not isinstance(node.left, ast.Constant):
            continue
        if node.left.value != "fold":
            continue
        if not any(isinstance(op, (ast.In, ast.NotIn)) for op in node.ops):
            continue
        for comparator in node.comparators:
            if _names_the_columns_of_a_frame(comparator, definitions):
                return True
    return False


def _iterates_fold_keyed_frame(comp: ast.ListComp, source: str) -> bool:
    # 中文说明
    # 当推导式枚举基于模型的特征文件中的列时返回 True。
    #
    # ``financial.parquet`` 没有 ``fold`` 列，因此这条规则只适用于
    # 从以折为键的数据框生成的列表。
    """True when the comprehension enumerates the columns of the model-based artifact.

    ``financial.parquet`` has no ``fold`` column, so only lists derived from the
    fold-keyed frame are in scope for this clause.
    """
    for gen in comp.generators:
        segment = ast.get_source_segment(source, gen.iter) or ""
        if "temporal" in segment or "model_based" in segment:
            return True
    return False


def _name_definitions(source: str, tree: ast.Module) -> dict[str, str]:
    # 中文说明
    # 各条模块级赋值语句的源码文本，以被赋值的名称为键。
    """Source text of every module-level assignment, keyed by the name assigned."""
    out: dict[str, str] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name):
                out.setdefault(target.id, ast.get_source_segment(source, node.value) or "")
    return out


@pytest.mark.parametrize("notebook", _evaluation_notebooks(), ids=lambda p: p.parent.name)
def test_evaluation_excludes_fold_from_feature_columns(notebook: Path) -> None:
    # 中文说明
    # ``fold`` 是数据文件的键之一，因此绝不能出现在特征列列表中。
    """``fold`` is a key of the artifact, so it may never enter a feature-column list."""
    source = notebook.read_text()
    if "model_based.parquet" not in source:
        pytest.skip(f"{notebook.parent.name}: does not read model_based.parquet")

    if _refuses_a_fold_column(source):
        pytest.skip(
            f"{notebook.parent.name}: refuses an artifact carrying a fold column, so its "
            "feature lists cannot pick the key up"
        )

    tree = ast.parse(source)
    definitions = _name_definitions(source, tree)

    offenders = []
    for name, comp in _feature_list_assignments(tree):
        if not _iterates_fold_keyed_frame(comp, source):
            continue
        # 检查推导式的筛选条件、它枚举的数据框，并沿两者引用的名称向下追溯一层。
        # 案例研究可能通过常量（`NON_FEATURE_COLS`）排除这个键，
        # 也可能使用已经筛选过的列表（`temporal_feature_cols`），
        # 或者使用案例自身为该键起的名称（`validation_fold`）来排除它。
        considered = [ast.get_source_segment(source, gen.iter) or "" for gen in comp.generators]
        considered += [
            ast.get_source_segment(source, cond) or ""
            for gen in comp.generators
            for cond in gen.ifs
        ]
        for referenced in list(considered):
            for node in ast.walk(ast.parse(referenced.strip() or "None", mode="eval")):
                if isinstance(node, ast.Name):
                    considered.append(definitions.get(node.id, ""))
        if "fold" not in "".join(considered):
            offenders.append(name)

    # 先删除该列再构建列表，自然就能保证列表中没有该列。
    if offenders and 'drop("fold")' in source:
        offenders = [n for n in offenders if source.index(f"{n} =") < source.index('drop("fold")')]

    assert not offenders, (
        f"{notebook.parent.name}/{notebook.stem}: {offenders} may contain 'fold', which "
        f"is a key of model_based.parquet and not a feature. Exclude it explicitly, as "
        f"in `[c for c in frame.columns if c not in (*JOIN_COLS, 'fold')]`."
    )


def _expands_one_level(expr: str, definitions: dict[str, str]) -> str:
    # 中文说明
    # ``expr`` 本身及其引用的每个模块级名称所对应的源码。
    """``expr`` plus the source of every module-level name it references."""
    parts = [expr]
    try:
        tree = ast.parse(expr.strip() or "None", mode="eval")
    except SyntaxError:
        return expr
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            parts.append(definitions.get(node.id, ""))
    return "".join(parts)


def _window_filtered_frames(source: str, tree: ast.Module, definitions: dict[str, str]) -> set[str]:
    # 中文说明
    # 仅保留所配置的验证窗口内各行的数据框。
    """Frames whose rows are restricted to the configured validation windows."""
    filtered: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        targets = [target.id for target in node.targets if isinstance(target, ast.Name)]
        for call in ast.walk(node.value):
            if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Attribute):
                continue
            if call.func.attr != "filter":
                continue
            expanded = "".join(
                _expands_one_level(ast.get_source_segment(source, arg) or "", definitions)
                for arg in call.args
            )
            if "val_windows" in expanded:
                filtered.update(targets)
    return filtered


@pytest.mark.parametrize("notebook", _evaluation_notebooks(), ids=lambda p: p.parent.name)
def test_validation_windows_also_narrow_the_evaluation_panel(notebook: Path) -> None:
    # 中文说明
    # 按验证窗口确定每行所属的折，就必须在这些窗口内筛选特征。
    #
    # 第 9 章的特征只在拟合它的那一折的验证窗口内有值。如果保留留出集之前的
    # 完整时段，该特征在窗口之外就全是空值，覆盖率仅等于这些窗口
    # 所占的时段比例，正确性检查会因这一设计特性
    # 将它剔除。把面板限制在各窗口的并集内，也能让第 8 章的特征
    # 使用相同的数据行，从而使两者的信息系数（IC）具有可比性。
    """Resolving the fold by validation window obliges screening on those windows.

    A Chapter 9 feature exists only inside the window of the fold that fitted it. Left
    on the full pre-holdout span it is null everywhere else, its coverage is the share
    of the span the windows reach, and the correctness gate rejects it for a property
    of its design. Narrowing the panel to the union of the windows also puts the
    Chapter 8 features on the same rows, so the two ICs are comparable.
    """
    source = notebook.read_text()
    if "val_windows" not in source:
        pytest.skip(f"{notebook.parent.name}: does not resolve folds by validation window")

    tree = ast.parse(source)
    definitions = _name_definitions(source, tree)
    window_filtered = _window_filtered_frames(source, tree, definitions)

    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
        if not any("panel" in t for t in targets):
            continue
        for call in ast.walk(node.value):
            if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Attribute):
                continue
            if call.func.attr != "filter":
                continue
            for arg in call.args:
                segment = ast.get_source_segment(source, arg) or ""
                if "val_windows" in _expands_one_level(segment, definitions):
                    return

        # 与已按窗口筛选的时序数据框做内连接，自然会缩小
        # 评估面板的范围。当每一行金融特征都必须有一个对应的
        # 样本外时序估计值时，就采用这种写法。
        for call in ast.walk(node.value):
            if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Attribute):
                continue
            if call.func.attr != "join" or not call.args:
                continue
            how = next((kw.value for kw in call.keywords if kw.arg == "how"), None)
            if not isinstance(how, ast.Constant) or how.value != "inner":
                continue
            joined = ast.get_source_segment(source, call.args[0]) or ""
            if any(name in joined for name in window_filtered):
                return

    raise AssertionError(
        f"{notebook.parent.name}/{notebook.stem}: resolves the fold dimension with "
        f"`val_windows` but never filters the evaluation panel on them. Every "
        f"model-based feature is then null outside its own fold's validation window "
        f"and fails the coverage gate for a property of its design - this removed all "
        f"twenty of them from nasdaq100_microstructure. Narrow the panel to the union "
        f"of the windows before screening, as `eval_panel.filter(IN_VALIDATION)`."
    )


@pytest.mark.parametrize("notebook", _evaluation_notebooks(), ids=lambda p: p.parent.name)
def test_evaluation_does_not_resolve_folds_by_deduplication(notebook: Path) -> None:
    # 中文说明
    # 去重会任意保留一折，无法确保保留的是将该行作为样本外数据的那一折。
    """De-duplicating keeps an arbitrary fold, not the one the row is out of sample in."""
    source = notebook.read_text()
    if "model_based.parquet" not in source:
        pytest.skip(f"{notebook.parent.name}: does not read model_based.parquet")

    tree = ast.parse(source)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if node.func.attr != "unique":
            continue
        kwargs = {kw.arg for kw in node.keywords}
        if "subset" in kwargs and "keep" in kwargs:
            raise AssertionError(
                f"{notebook.parent.name}/{notebook.stem}: resolves duplicate join keys "
                f"with .unique(subset=..., keep=...), which keeps whichever fold sorts "
                f"last rather than the fold the row is out of sample in. Restrict each "
                f"fold to its own validation window instead."
            )
