from __future__ import annotations

from datetime import datetime
from pathlib import Path

import polars as pl
import pytest

from case_studies.utils.backtest_loaders import (
    get_backtest_config,
    load_backtest_prices,
)
from utils.modeling import load_modeling_dataset


def test_crypto_modeling_splits_use_label_clock_before_feature_join(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import utils.modeling as modeling

    case_dir = tmp_path / "crypto_perps_funding"
    (case_dir / "config").mkdir(parents=True)
    (case_dir / "features").mkdir()
    (case_dir / "labels").mkdir()
    (case_dir / "config" / "setup.yaml").write_text(
        "labels:\n  primary: fwd_ret_8h\n  buffer: 8H\n"
    )

    full_ts = pl.datetime_range(datetime(2020, 1, 1), datetime(2021, 1, 3), "1d", eager=True)
    warm_ts = full_ts.filter(full_ts >= datetime(2021, 1, 1))
    pl.DataFrame(
        {
            "timestamp": full_ts,
            "symbol": ["AAA"] * len(full_ts),
            "fwd_ret_8h": [0.1] * len(full_ts),
        }
    ).write_parquet(case_dir / "labels" / "fwd_ret_8h.parquet")
    pl.DataFrame(
        {"timestamp": warm_ts, "symbol": ["AAA"] * len(warm_ts), "feature": [1.0] * len(warm_ts)}
    ).write_parquet(case_dir / "features" / "financial.parquet")

    captured = {}

    def capture_splits(frame, **_kwargs):
        captured["minimum"] = frame["timestamp"].min()
        return [{"fold": 0, "val_start": full_ts[0], "val_end": full_ts[-1]}]

    monkeypatch.setattr(modeling, "get_case_study_dir", lambda _case_id: case_dir)
    monkeypatch.setattr(modeling, "load_feature_spec", lambda *_args: {})
    monkeypatch.setattr(modeling, "load_label_spec", lambda *_args: {})
    monkeypatch.setattr(
        modeling,
        "resolve_storage_path",
        lambda _case_id, _spec, fallback: case_dir / fallback,
    )
    monkeypatch.setattr(modeling, "resolve_label_buffer", lambda *_args: "8H")
    monkeypatch.setattr(modeling, "generate_cv_splits", capture_splits)
    monkeypatch.setattr(modeling, "make_wf_config", lambda *_args, **_kwargs: None)

    result = modeling.load_modeling_dataset("crypto_perps_funding", "fwd_ret_8h")

    assert result.dataset["timestamp"].min() == datetime(2021, 1, 1)
    assert captured["minimum"] == datetime(2020, 1, 1)


def test_us_equities_pilot_helpers_preserve_current_outputs(seeded_output_dir) -> None:
    # 中文说明
    # 试点案例的辅助函数返回的结果仍与案例声明一致。
    #
    # ``seeded_output_dir`` 是必需的测试夹具。它负责将
    # ml4t/third-edition-test-data 中的 ``intermediates/<case study>/`` 复制到
    # ``get_case_study_dir`` 解析出的目录。缺少这个夹具时，加载器会在源码树中查找，
    # 找不到 ``features/`` 或 ``labels/``，因而抛出异常。这个异常曾被误解为
    # 这两项测试都在等待工作站完成重建，因此 ``test-unit-data`` 作业一直将它们排除在外，
    # 直到 2026-09-10。
    """The pilot helpers still return what the case study declares.

    ``seeded_output_dir`` is required, not incidental. It is the fixture that copies
    ml4t/third-edition-test-data's ``intermediates/<case study>/`` into the directory
    ``get_case_study_dir`` resolves to. Without it the loaders look in the source tree,
    find no ``features/`` or ``labels/`` there, and raise - which is what kept both of
    these deselected in the ``test-unit-data`` job until 2026-09-10 under the mistaken
    reading that they were waiting on a workstation rebuild.
    """
    bt = get_backtest_config("us_equities_panel")
    prices = load_backtest_prices("us_equities_panel", max_symbols=2)
    mds = load_modeling_dataset("us_equities_panel", "fwd_ret_1d", max_symbols=2)

    assert bt.primary_label == "fwd_ret_1d"
    assert bt.label_buffer == "1D"
    assert bt.calendar == "NYSE"
    assert bt.cadence == "daily_close"

    assert prices.columns == ["symbol", "timestamp", "open", "high", "low", "close", "volume"]
    assert prices["symbol"].n_unique() == 2

    assert mds.label_col == "fwd_ret_1d"
    assert mds.date_col == "timestamp"
    assert mds.entity_cols == ["symbol"]
    assert mds.join_cols == ["symbol", "timestamp"]
    # 62 个金融特征 + 9 个时间特征。`03_financial_features` 移除了 `size_rank`，因为它与
    # `liq_rank` 逐比特相同。磁盘上的两个产物都已反映更新后的特征数。
    assert len(mds.feature_names) == 71
    assert len(mds.splits) == 16
    assert mds.label_buffer == "1D"
    assert mds.task_type == "regression"


def test_microstructure_pilot_helpers_preserve_current_outputs(seeded_output_dir) -> None:
    # 中文说明
    # 试点案例的辅助函数返回的结果仍与案例声明一致。
    #
    # ``seeded_output_dir`` 是必需的测试夹具。它负责将
    # ml4t/third-edition-test-data 中的 ``intermediates/<case study>/`` 复制到
    # ``get_case_study_dir`` 解析出的目录。缺少这个夹具时，加载器会在源码树中查找，
    # 找不到 ``features/`` 或 ``labels/``，因而抛出异常。这个异常曾被误解为
    # 这两项测试都在等待工作站完成重建，因此 ``test-unit-data`` 作业一直将它们排除在外，
    # 直到 2026-09-10。
    """The pilot helpers still return what the case study declares.

    ``seeded_output_dir`` is required, not incidental. It is the fixture that copies
    ml4t/third-edition-test-data's ``intermediates/<case study>/`` into the directory
    ``get_case_study_dir`` resolves to. Without it the loaders look in the source tree,
    find no ``features/`` or ``labels/`` there, and raise - which is what kept both of
    these deselected in the ``test-unit-data`` job until 2026-09-10 under the mistaken
    reading that they were waiting on a workstation rebuild.
    """
    bt = get_backtest_config("nasdaq100_microstructure")
    prices = load_backtest_prices("nasdaq100_microstructure", max_symbols=2)
    mds = load_modeling_dataset("nasdaq100_microstructure", "fwd_ret_15m", max_symbols=2)

    assert bt.primary_label == "fwd_ret_15m"
    # 缓冲期是 16min，不是 15。剔除区间要在预测期的基础上再加一根 K 线，因为计算标签的平仓价时，
    # 读取的是标签名称所示预测期结束后下一根 K 线的报价。因此，如果缓冲期只有 15 分钟，
    # 每个训练窗口的最后一根 K 线仍会落在首个验证标签的窗口内。#737 已将声明值改为 16min，
    # 当时这条断言却没有同步更新。
    #
    # 这个问题一直没有报出来，因为 `test-unit-data` 按节点 ID 排除了这项测试，
    # 理由是它需要 nasdaq 重建尚未生成的 01-05 阶段产物。这个理由从来就不适用于
    # 这一行，它只读取仓库配置，不读取数据。自 2026-09-10 起，这项测试已不再被排除。
    # 测试夹具一直备有所需产物，只是测试没有请求这个夹具。
    # 见上面的文档字符串。
    assert bt.label_buffer == "16min"
    assert bt.calendar == "NYSE"
    assert bt.cadence == "15_minute"

    # 微观结构数据包含 OHLCV + 买价和卖价各自的 OHLC，以便回测引擎
    # 在计算成交成本时计入买卖价差。
    required_cols = ["symbol", "timestamp", "open", "high", "low", "close", "volume"]
    assert all(c in prices.columns for c in required_cols)
    assert "bid_close" in prices.columns and "ask_close" in prices.columns
    assert prices["symbol"].n_unique() == 2

    assert mds.label_col == "fwd_ret_15m"
    assert mds.date_col == "timestamp"
    assert mds.entity_cols == ["symbol"]
    assert mds.join_cols == ["symbol", "timestamp"]
    assert len(mds.feature_names) == 88
    assert len(mds.splits) == 2
    assert mds.label_buffer == "16min"  # 缓冲期与上文相同，原因也相同
    assert mds.task_type == "regression"


def test_universe_reduction_breaks_row_count_ties_on_entity_name() -> None:
    # 中文说明
    # 行数并列时，每次调用都必须筛选出相同的标的集合。
    #
    # ``max_symbols`` 选择行数最多的实体。如果在入选边界上出现行数并列，
    # 不稳定排序可能导致两个调用方将同一数据集缩减到相同规模时，
    # 选出不同的标的。例如，缩小规模运行的阶段 04 和下游同样缩小规模的
    # 模型笔记本就可能选出不同的标的。只被其中一方选中的标的，
    # 其基于模型生成的特征就会是空值。程序照常运行，结果却是错的。
    #
    # 这个面板中每个标的的行数都相同，因此哪些标的入选完全取决于
    # 如何处理并列。随后重新排列数据框的行，验证筛选结果
    # 不取决于数据框的行序。
    """Tied row counts must reduce to the same universe on every call.

    ``max_symbols`` picks the entities with the most rows. When counts tie at the
    cutoff, an unstable sort lets two callers reducing the same dataset to the
    same size pick different symbols - a reduced stage-04 run and the reduced
    model notebooks downstream of it, for instance. The symbols only one of them
    chose then carry null model-based features, which runs clean and is wrong.

    The panel gives every symbol the same row count, so the cutoff is decided
    entirely by the tie-break, and the frame is then reordered to show the
    reduction does not follow frame order.
    """
    import polars as pl

    from utils.modeling import reduce_to_top_entities

    dataset = pl.DataFrame(
        {
            "symbol": [s for s in ("DELTA", "ALPHA", "CHARLIE", "BRAVO") for _ in range(3)],
            "value": list(range(12)),
        }
    )

    def kept(frame: pl.DataFrame) -> list[str]:
        return sorted(reduce_to_top_entities(frame, "symbol", 2)["symbol"].unique())

    assert kept(dataset) == ["ALPHA", "BRAVO"]
    assert kept(dataset.sort("value", descending=True)) == ["ALPHA", "BRAVO"]
    assert kept(dataset.sample(fraction=1.0, shuffle=True, seed=7)) == ["ALPHA", "BRAVO"]


def test_universe_reduction_prefers_history_over_name() -> None:
    # 中文说明
    # 始终优先选择行数更多的实体，只有行数并列时才按名称取舍。
    """The name is the tie-break, never the criterion: more rows still wins."""
    import polars as pl

    from utils.modeling import reduce_to_top_entities

    dataset = pl.DataFrame(
        {"symbol": ["ZULU"] * 5 + ["ALPHA"] * 2 + ["BRAVO"] * 2, "value": list(range(9))}
    )
    assert sorted(reduce_to_top_entities(dataset, "symbol", 2)["symbol"].unique()) == [
        "ALPHA",
        "ZULU",
    ]
