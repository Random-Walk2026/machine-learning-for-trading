# 中文说明
# 序列窗口必须以目标值对应日期的那一行结束。
#
# ``create_sequences_multi_asset`` 和 ``create_patched_sequences_multi_asset`` 过去将
# ``features[i - lookback : i]`` 与 ``targets[i]`` 配对，因此决策日当天的特征
# 从未进入窗口。这些笔记本读取的标签是以决策行日期标记的远期收益率，
# 因此作出预测时，当天的特征已经已知。各笔记本用作比较基准的岭回归将同一个
# 窗口展平，表格模型以第 ``i`` 行作为设计矩阵中对应的行，Darts
# 预测器则以截至第 ``i`` 行的序列为条件进行预测。因此，序列模型拟合时使用的
# 历史数据比所有对比模型都少一期，而代码和本章正文
# 都没有说明这一点。
#
# 这些测试验证两个构造函数的窗口对齐方式。如果使用旧切片，测试会在检查
# 最后一行的断言处失败。
#
# 这条规则针对设计矩阵，并不适用于本章的所有窗口。
# ``09_foundation_models.prepare_univariate_contexts`` 特意让上下文在
# ``i - 1`` 处结束：它从决策日起向前预测序列，因此预测路径从
# ``i`` 开始，覆盖的日期与标签相同。作为特征输入模型的窗口必须
# 包含第 ``i`` 行，而用于向第 ``i`` 行及其后外推的历史序列则不能包含该行。
"""A sequence window must end on the row its target is dated.

``create_sequences_multi_asset`` and ``create_patched_sequences_multi_asset`` built
``features[i - lookback : i]`` against ``targets[i]``, so the features of the decision
date itself were never in the window. The labels these notebooks read are forward
returns dated at the decision row, which makes those features known when the
prediction is made: the ridge baseline each notebook scores against flattens the same
window, the tabular families take row ``i`` as their design row, and the Darts
forecasters condition on the series through ``i``. The sequence models were therefore
fitted on one period less history than everything they are compared with, and nothing
in the code or the chapter said so.

These tests pin the alignment on both builders. With the old slice they fail on the
last-row assertion.

The rule is about a design matrix, not about every window in the chapter.
``09_foundation_models.prepare_univariate_contexts`` deliberately ends its context at
``i - 1``: it forecasts the series forward from the decision date, so its forecast path
starts at ``i`` and spans the same days as the label. A window that is fed to a model as
features must include row ``i``; a history that is extrapolated past row ``i`` must not.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import polars as pl
import pytest

REPO = Path(__file__).resolve().parents[1]


def _load_dl_sequences():
    spec = importlib.util.spec_from_file_location(
        "ch13_dl_sequences", REPO / "13_dl_time_series" / "dl_sequences.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def dl_sequences():
    return _load_dl_sequences()


@pytest.fixture
def panel() -> pl.DataFrame:
    # 中文说明
    # 两个证券代码，30 个交易日，每行的特征都能标识该行。
    """Two symbols, 30 sessions, features that identify their own row."""
    dates = pl.datetime_range(
        pl.datetime(2024, 1, 1), pl.datetime(2024, 1, 30), interval="1d", eager=True
    )
    frames = []
    for offset, symbol in enumerate(("AAA", "BBB")):
        frames.append(
            pl.DataFrame(
                {
                    "timestamp": dates,
                    "symbol": [symbol] * len(dates),
                    # f0 表示该行自身的位置，因此从窗口内容就能看出它覆盖了哪些行，
                    # 偏移一行的错误也能直接看出来，无需推断。
                    "f0": [float(i + 1000 * offset) for i in range(len(dates))],
                    "f1": [float(2 * i + 1000 * offset) for i in range(len(dates))],
                    "target": [float(i) / 100.0 for i in range(len(dates))],
                }
            )
        )
    return pl.concat(frames)


def test_window_ends_on_the_target_row(dl_sequences, panel: pl.DataFrame) -> None:
    lookback = 4
    X, y, timestamps, symbols = dl_sequences.create_sequences_multi_asset(
        panel, ["f0", "f1"], "target", lookback
    )
    assert X.shape == (len(X), lookback, 2)

    for window, target, timestamp, symbol in zip(X, y, timestamps, symbols):
        row = panel.filter((pl.col("symbol") == symbol) & (pl.col("timestamp") == timestamp))
        assert row.height == 1
        # 窗口的最后一个位置存放决策行自身的特征。
        assert window[-1, 0] == pytest.approx(row["f0"][0])
        assert window[-1, 1] == pytest.approx(row["f1"][0])
        # 窗口从决策行恰好向前回溯 lookback - 1 行。
        assert window[0, 0] == pytest.approx(row["f0"][0] - (lookback - 1))
        assert target == pytest.approx(row["target"][0])


def test_patched_window_ends_on_the_target_row(dl_sequences, panel: pl.DataFrame) -> None:
    lookback, patch_size = 4, 2
    X, y, timestamps, symbols = dl_sequences.create_patched_sequences_multi_asset(
        panel, ["f0", "f1"], "target", lookback, patch_size
    )
    assert X.shape == (len(X), lookback // patch_size, patch_size * 2)

    for window, timestamp, symbol in zip(X, timestamps, symbols):
        row = panel.filter((pl.col("symbol") == symbol) & (pl.col("timestamp") == timestamp))
        # 这些分块由窗口重塑而成，每个位置依次存放 [f0, f1]，因此决策行的 f0 是
        # 最后一个分块的倒数第三个元素。
        flat = window.reshape(-1)
        assert flat[-2] == pytest.approx(row["f0"][0])
        assert flat[0] == pytest.approx(row["f0"][0] - (lookback - 1))


def test_both_builders_cover_the_same_rows(dl_sequences, panel: pl.DataFrame) -> None:
    lookback = 4
    plain = dl_sequences.create_sequences_multi_asset(panel, ["f0", "f1"], "target", lookback)
    patched = dl_sequences.create_patched_sequences_multi_asset(
        panel, ["f0", "f1"], "target", lookback, 2
    )
    order_plain = np.lexsort((plain[3].astype(str), plain[2]))
    order_patched = np.lexsort((patched[3].astype(str), patched[2]))
    assert np.array_equal(plain[2][order_plain], patched[2][order_patched])
    assert np.array_equal(plain[1][order_plain], patched[1][order_patched])
    assert np.allclose(
        plain[0][order_plain].reshape(len(plain[0]), -1),
        patched[0][order_patched].reshape(len(patched[0]), -1),
    )


def test_the_earliest_window_is_the_one_that_fits(dl_sequences, panel: pl.DataFrame) -> None:
    # 中文说明
    # 第一个完整窗口结束于第 lookback - 1 行，而非第 lookback 行。
    #
    # 把窗口终点移到目标行后，每个证券代码的序列开头就多了一行可用数据：
    # 第 0 行到第 lookback - 1 行构成一个完整窗口，其日期取自第 lookback - 1 行。两个
    # 循环却仍从 lookback 开始，因此每个证券代码最早的可用样本都被
    # 丢弃了。由于输出格式依然正确，这一遗漏没有显现出来。
    """The first full window ends on row lookback - 1, not on row lookback.

    Moving the window's end onto the target row freed one row at the start of each
    symbol: rows 0 to lookback - 1 are a complete window dated lookback - 1. Both
    loops kept starting at lookback, so each symbol's oldest usable sample was
    dropped - silently, because the output is still well formed.
    """
    lookback = 4
    for builder, args in (
        (dl_sequences.create_sequences_multi_asset, ()),
        (dl_sequences.create_patched_sequences_multi_asset, (2,)),
    ):
        X, _, timestamps, symbols = builder(panel, ["f0", "f1"], "target", lookback, *args)
        for symbol in ("AAA", "BBB"):
            own = timestamps[symbols == symbol]
            expected = panel.filter(pl.col("symbol") == symbol).sort("timestamp")["timestamp"]
            assert own.min() == expected[lookback - 1]
            assert len(own) == len(expected) - (lookback - 1)
        assert len(X) == 2 * (panel.height // 2 - (lookback - 1))


def test_a_symbol_with_exactly_one_window_is_kept(dl_sequences, panel: pl.DataFrame) -> None:
    # 中文说明
    # lookback 行数据就能构成一个窗口，但过去的长度检查会将其排除。
    #
    # 长度检查要求至少有 lookback + 1 行。窗口在目标行之前结束时，这一要求
    # 是正确的，现在却多要求了一行。如果某个证券代码的历史数据恰好只够构成
    # 一个样本，它就会被整个从面板数据中剔除。
    """lookback rows are one window, and the length guard used to reject them.

    The guard required lookback + 1 rows, which was right when the window stopped
    before the target row and is one too many now. A symbol with exactly enough
    history for a single sample was dropped from the panel entirely.
    """
    lookback = 4
    short = panel.filter(pl.col("symbol") == "AAA").sort("timestamp").head(lookback)
    for builder, args in (
        (dl_sequences.create_sequences_multi_asset, ()),
        (dl_sequences.create_patched_sequences_multi_asset, (2,)),
    ):
        X, y, timestamps, _ = builder(short, ["f0", "f1"], "target", lookback, *args)
        assert len(X) == 1
        assert timestamps[0] == short["timestamp"][lookback - 1]
        assert y[0] == pytest.approx(short["target"][lookback - 1])
