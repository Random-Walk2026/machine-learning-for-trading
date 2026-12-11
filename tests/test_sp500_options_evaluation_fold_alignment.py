# 中文说明
# 验证期权评估中的时间对齐仅保留验证窗口数据的回归测试。
"""Regression tests for validation-only temporal alignment in options evaluation."""

from __future__ import annotations

import ast
import os
from datetime import date, datetime
from pathlib import Path

import polars as pl
import pytest
import yaml

from utils.cv_splits import generate_cv_splits

NOTEBOOK = Path("case_studies/sp500_options/05_evaluation.py")
JOIN_COLS = ["timestamp", "symbol"]


def _load_alignment_function():
    # 中文说明
    # 加载用于对齐的纯函数，无需执行笔记本。
    """Load the pure alignment functions without executing the notebook."""
    tree = ast.parse(NOTEBOOK.read_text())
    wanted = {
        "_as_date",
        "_validate_temporal_keys",
        "build_validation_temporal_panel",
        "keep_outcomes_resolved_before_holdout",
    }
    definitions = [
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in wanted
    ]
    assert {node.name for node in definitions} == wanted
    namespace = {
        "DATE_COL": "timestamp",
        "date": date,
        "datetime": datetime,
        "JOIN_COLS": JOIN_COLS,
        "pl": pl,
    }
    module = ast.Module(body=definitions, type_ignores=[])
    exec(compile(module, NOTEBOOK, "exec"), namespace)
    return namespace


def _synthetic_splits() -> list[dict]:
    return [
        {
            "fold": 0,
            "train_start": date(2018, 1, 5),
            "train_end": date(2019, 11, 12),
            "val_start": date(2020, 1, 6),
            "val_end": date(2020, 12, 31),
        },
        {
            "fold": 1,
            "train_start": date(2017, 2, 2),
            "train_end": date(2018, 11, 12),
            "val_start": date(2019, 1, 7),
            "val_end": date(2020, 1, 3),
        },
    ]


def test_validation_alignment_keeps_only_dates_inside_a_validation_window() -> None:
    # 中文说明
    # 每个日期与股票代码组合只有一个值，且只保留至少有一折对其评分的日期。
    #
    # `04_model_based_features` 按计划重新拟合模型，因此无需在各折的估计值之间
    # 作选择，也没有留出集运行的结果需要排除。仍可能出错的地方是让
    # 训练日期或留出集日期混入面板。
    """One value per date and symbol, and only the dates some fold scores.

    `04_model_based_features` fits on a refit schedule, so there is no per-fold estimate to
    pick between and no holdout pass to exclude - what is left to get wrong is letting a
    training date or a holdout date into the panel.
    """
    temporal = pl.DataFrame(
        {
            "timestamp": [
                date(2018, 6, 4),  # 位于第 1 折的训练窗口内，没有任何一折对该日评分
                date(2019, 6, 3),  # 第 1 折的验证窗口
                date(2020, 6, 3),  # 第 0 折的验证窗口
                date(2021, 6, 3),  # 留出集
            ],
            "symbol": ["AAA"] * 4,
            "temporal_value": [1.0, 11.0, 20.0, 99.0],
        }
    )

    aligned = _load_alignment_function()["build_validation_temporal_panel"](
        temporal, _synthetic_splits()
    ).sort("timestamp")

    assert aligned["timestamp"].to_list() == [date(2019, 6, 3), date(2020, 6, 3)]
    assert aligned["temporal_value"].to_list() == [11.0, 20.0]
    assert aligned.group_by(JOIN_COLS).len().filter(pl.col("len") > 1).is_empty()


def test_a_date_two_folds_both_score_is_kept_once() -> None:
    # 中文说明
    # 在验证窗口重叠处，同一条记录只保留一行，不会每折各留一行。
    #
    # 目前案例研究自身的各折互不重叠，因此这里人为构造了重叠窗口。
    # 在原先按折生成产物的设计中，重叠会让同一日期与股票代码组合出现两行，
    # 这也是该函数过去要检查同一个键是否被分配多次的原因。按窗口筛选得到的是
    # 并集，无需再做这项检查。此测试确认该检查确实已无必要，
    # 并非仅仅漏掉了。
    """Overlapping validation windows contribute one row, not one row per fold.

    The case studies' own folds do not currently overlap, so the overlap is constructed:
    under the per-fold artifact it produced two rows for one date and symbol, which is why
    this function used to check for multiply assigned keys. Selecting by window makes it a
    union, and the check is no longer needed - this pins that it is genuinely not needed
    rather than merely absent.
    """
    overlapping = [
        {
            "fold": 0,
            "train_start": date(2018, 1, 5),
            "train_end": date(2019, 11, 12),
            "val_start": date(2020, 1, 6),
            "val_end": date(2020, 12, 31),
        },
        {
            "fold": 1,
            "train_start": date(2017, 2, 2),
            "train_end": date(2018, 11, 12),
            "val_start": date(2019, 1, 7),
            "val_end": date(2020, 6, 30),
        },
    ]
    temporal = pl.DataFrame(
        {
            "timestamp": [date(2019, 6, 3), date(2020, 3, 16)],
            "symbol": ["AAA", "AAA"],
            "temporal_value": [7.0, 8.0],
        }
    )

    aligned = _load_alignment_function()["build_validation_temporal_panel"](temporal, overlapping)

    # 2020-03-16 位于两个窗口内，只出现一次。
    assert aligned.height == 2
    assert aligned.group_by(JOIN_COLS).len().filter(pl.col("len") > 1).is_empty()


def test_validation_alignment_fails_closed_on_a_fold_column() -> None:
    # 中文说明
    # 如果有 fold 列，就说明该产物来自本次改动所替换的旧设计。
    """A fold column means the artifact came from the design this change replaced."""
    temporal = pl.DataFrame(
        {
            "timestamp": [date(2019, 6, 3), date(2019, 6, 3), date(2020, 6, 3)],
            "symbol": ["AAA", "AAA", "AAA"],
            "fold": [0, 1, 1],
            "temporal_value": [10.0, 10.5, 21.0],
        }
    )

    with pytest.raises(ValueError, match="fold"):
        _load_alignment_function()["build_validation_temporal_panel"](temporal, _synthetic_splits())


def test_validation_alignment_fails_closed_on_duplicate_date_symbol_keys() -> None:
    temporal = pl.DataFrame(
        {
            "timestamp": [date(2019, 6, 3), date(2019, 6, 3), date(2020, 6, 3)],
            "symbol": ["AAA", "AAA", "AAA"],
            "temporal_value": [10.0, 10.5, 21.0],
        }
    )

    with pytest.raises(ValueError, match="duplicate date-symbol keys"):
        _load_alignment_function()["build_validation_temporal_panel"](temporal, _synthetic_splits())


def test_primary_label_purge_uses_each_rows_actual_expiry() -> None:
    labels = pl.DataFrame(
        {
            "timestamp": [date(2020, 11, 20), date(2020, 12, 10)],
            "symbol": ["AAA", "AAA"],
            "dte_calendar": [35, 35],
            "ret_to_expiry": [0.1, 0.2],
        }
    )

    purge = _load_alignment_function()["keep_outcomes_resolved_before_holdout"]
    selected = purge(labels, date(2021, 1, 1))
    assert selected["timestamp"].to_list() == [date(2020, 11, 20)]
    assert selected["_label_end"].to_list() == [date(2020, 12, 25)]


def test_real_artifact_alignment_is_safe_after_regeneration() -> None:
    # 中文说明
    # 用现有的生产产物验证对齐约定。
    """Exercise the alignment contract against the available production artifact."""
    # 特征取自产物存储区，配置取自代码仓库。自 2026-08-21 起，两者就不再共用根目录：
    # 为了归档该代码仓库，当天将产物存储区迁出了 ~/ml4t/code。
    # 这个测试仍沿用原来的单一根目录，而它在该目录下查找的所有路径此后都已不存在，
    # 因此即使在工作站上也一直跳过该测试。工作站是唯一能运行它的地方，
    # 因为没有任何 CI 作业包含产物存储区。
    store = Path(
        os.environ.get("ML4T_ARTIFACT_ROOT", Path.home() / "ml4t" / "artifacts" / "case_studies")
    )
    artifact_root = Path(
        os.environ.get("ML4T_SP500_OPTIONS_ARTIFACT_ROOT", store / "sp500_options")
    )
    financial_path = artifact_root / "features/financial.parquet"
    temporal_path = artifact_root / "features/model_based.parquet"
    # 显式指定的根目录可能自带配置，否则就只有代码仓库中的
    # 那一份配置。
    setup_path = artifact_root / "config/setup.yaml"
    if not setup_path.exists():
        setup_path = Path("case_studies/sp500_options/config/setup.yaml")
    if not all(path.exists() for path in (financial_path, temporal_path, setup_path)):
        pytest.skip("Full sp500_options artifacts are not available")

    financial = pl.read_parquet(financial_path)
    temporal = pl.read_parquet(temporal_path)
    setup = yaml.safe_load(setup_path.read_text())
    # 这里使用 setup_path 而非 case_study_id，因为上面的缓冲期读自这个文件，
    # 而 case_study_id 会从别处读取评估配置段，即从代码仓库读取，或者在设置了
    # ML4T_OUTPUT_DIR 时从其预先填充的副本读取。各折的划分和用于移动窗口的缓冲期
    # 必须来自同一份配置，否则产物的检验就不符合其中任何一份配置。
    folds = generate_cv_splits(
        financial.select("timestamp"),
        setup_path=setup_path,
        label_buffer=str(setup["labels"]["buffer"]),
        # 出于同样的原因，缓冲期单位也从同一份配置读取。划分器的默认单位是
        # `sessions`，如果省略该参数，就会把声明的 35 个日历日当成 35 个交易日，
        # 最终用从未用于生成任何产物的窗口来检验该产物。
        buffer_unit=str(setup["labels"].get("buffer_unit", "sessions")),
    )

    align = _load_alignment_function()["build_validation_temporal_panel"]

    if "fold" in temporal.columns:
        # 磁盘上的产物仍来自按折生成的旧设计。`04` 已改为按计划重新拟合，
        # 但尚未针对生产存储区重新执行。对齐约定要求拒绝
        # 这个产物，因此测试会断言它确实被拒绝，而不会跳过检查：如果在此静默跳过，
        # 过时的产物就可能流入模型。
        with pytest.raises(ValueError, match="fold"):
            align(temporal, folds)
        return

    aligned = align(temporal, folds)

    assert aligned.group_by(JOIN_COLS).len().filter(pl.col("len") > 1).is_empty()
    earliest = min(split["val_start"].date() for split in folds)
    latest = max(split["val_end"].date() for split in folds)
    assert aligned["timestamp"].min() >= earliest
    assert aligned["timestamp"].max() <= latest
    for split in folds:
        window = aligned.filter(
            pl.col("timestamp").is_between(
                split["val_start"].date(), split["val_end"].date(), closed="both"
            )
        )
        assert not window.is_empty()
        assert split["train_end"].date() < window["timestamp"].min()


def test_notebook_reads_the_temporal_panel_through_the_alignment_function() -> None:
    # 中文说明
    # 按验证窗口筛选面板，绝不通过删除键来合并记录。
    #
    # 产物还带有 fold 列时，这项测试防范的是用 `drop("fold").unique` 合并记录。
    # 现在产物已没有该列，对应的错误做法是只按连接键执行 `unique`，
    # 完全不按窗口筛选，这会悄无声息地把训练日期和留出集日期纳入面板。
    """The panel is selected by validation window, never collapsed by dropping a key.

    `drop("fold").unique` was the collapse this guarded against when the artifact carried a
    fold; the artifact has none now, so the equivalent mistake is `unique` on the join keys
    with no window filter at all, which would silently admit training and holdout dates.
    """
    source = NOTEBOOK.read_text()
    assert 'drop("fold").unique' not in source
    assert "build_validation_temporal_panel(temporal, cv_folds)" in source
    assert f"temporal.unique(subset={JOIN_COLS}" not in source
