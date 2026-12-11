# 中文说明
# 标签预测的区间就是策略的持仓区间，两者都按成交量加权平均价（VWAP）计价。
#
# 过去，标签在分钟网格上按 `mid_close[t+15] / mid_close[t+1]` 构造，
# 而回测每十五分钟执行一次成交，持仓区间为 `[t+15, t+30]`。两个区间
# 只有一个时点重合。这个问题几个月来都未被发现，因为两个区间的时长都被视为十五分钟，
# 输出也没有显示两者的区别。因此这里用断言检验实际运算，而非文字描述。
#
# 需要满足两个条件，旧代码未满足第二个：
#
# * 入场和离场均使用**实际成交**价格，即成交所在分钟的成交量加权平均价，而非买卖报价的
#   中点，因为报价中点并不代表有交易按该价格成交；
# * 从入场成交到离场成交的时间跨度等于**声明的期限**，不能从期限中扣除一根
#   K 线。正是 `HORIZONS[name] - BAR` 让 `fwd_ret_15m` 实际只覆盖十四分钟，
#   但看到这项减法后取个约数，就会把它读成十五分钟。
"""The interval the label predicts is the interval the strategy holds, and both are VWAP.

The labels were built as `mid_close[t+15] / mid_close[t+1]` on the
minute grid while the backtest filled on a fifteen-minute clock and held `[t+15, t+30]`. The two
intervals shared a single instant. What hid it for months is that both were fifteen minutes long
and nothing printed distinguished them, so this pins the arithmetic rather than the description.

Two properties, and the second is the one the old code failed:

* the legs are **traded** prices - the volume-weighted price of the fill minute, not a quote
  midpoint, because a midpoint is not a price anything transacted at; and
* the span from entry fill to exit fill is the **declared horizon**, not the horizon minus a
  bar. `HORIZONS[name] - BAR` is what produced a fourteen-minute `fwd_ret_15m`, and it read as
  fifteen to anyone who saw the subtraction and rounded it.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
import pytest
from ml4t.engineer.labeling import fixed_time_horizon_labels


def _minutes(vwaps: list[float | None]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "timestamp": pl.datetime_range(
                pl.datetime(2021, 3, 1, 10, 0),
                pl.datetime(2021, 3, 1, 10, 0) + pl.duration(minutes=len(vwaps) - 1),
                "1m",
                eager=True,
            ),
            "symbol": ["AAPL"] * len(vwaps),
            "vwap": vwaps,
        }
    )


def _label(frame: pl.DataFrame, horizon: str) -> pl.DataFrame:
    # 中文说明
    # 笔记本的构造方法：在下一根 K 线入场，经过 `horizon` 指定的时长后离场。
    """The notebook's construction: entry one bar forward, exit `horizon` past the entry."""
    priced = frame.with_columns(
        pl.col("vwap").shift(-1).over("symbol").alias("entry_vwap")
    ).drop_nulls("entry_vwap")
    return fixed_time_horizon_labels(
        priced,
        horizon=horizon,
        method="returns",
        price_col="entry_vwap",
        group_col=["symbol"],
        timestamp_col="timestamp",
        tolerance="0s",
    ).rename({f"label_return_{horizon}": "label"})


@pytest.mark.filterwarnings("ignore:Sortedness of columns")
def test_the_label_spans_entry_fill_to_exit_fill():
    # 中文说明
    # `fwd_ret_15m[t]` 等于 `vwap[t+16] / vwap[t+1] - 1`，对应十五分钟的风险敞口。
    """`fwd_ret_15m[t]` is `vwap[t+16] / vwap[t+1] - 1` - fifteen minutes of exposure."""
    prices = [100.0 + i for i in range(20)]
    out = _label(_minutes(prices), "15m").drop_nulls("label")
    first = out.row(0, named=True)
    assert first["timestamp"] == datetime(2021, 3, 1, 10, 0)
    assert first["label"] == pytest.approx(prices[16] / prices[1] - 1)
    # 这里明确排除旧约定算出的十四分钟收益率。
    assert first["label"] != pytest.approx(prices[15] / prices[1] - 1)


@pytest.mark.filterwarnings("ignore:Sortedness of columns")
def test_the_exit_of_one_decision_is_the_entry_of_the_next():
    # 中文说明
    # 相邻两次十五分钟决策的持仓区间首尾相接且不重叠，因此风险敞口的持续时间恰好等于
    # 预测期限，不会多一根或少一根 K 线。
    """Consecutive fifteen-minute decisions abut without overlapping, which is what makes the
    exposure exactly the horizon rather than a bar more or less."""
    prices = [100.0 + i for i in range(40)]
    out = _label(_minutes(prices), "15m").drop_nulls("label")
    rows = {r["timestamp"]: r for r in out.iter_rows(named=True)}
    t0 = datetime(2021, 3, 1, 10, 0)
    first, second = rows[t0], rows[t0 + timedelta(minutes=15)]
    assert first["label"] == pytest.approx(prices[16] / prices[1] - 1)
    assert second["label"] == pytest.approx(prices[31] / prices[16] - 1)


@pytest.mark.filterwarnings("ignore:Sortedness of columns")
def test_a_minute_that_did_not_trade_carries_no_label():
    # 中文说明
    # 无论入场还是离场，没有 VWAP 就视为未成交，不用其他价格替代。
    #
    # 在 `t` 收盘时，还无法知道 `t+1` 是否会有成交，因此填补这个缺口
    # 会把决策时不可能掌握的信息引入标签。
    """No VWAP is no fill, on either leg, rather than a substituted price.

    At the close of `t` nothing knows whether `t+1` will print, so filling the gap would put
    information in the label that the decision could not have had.
    """
    prices: list[float | None] = [100.0 + i for i in range(20)]
    prices[1] = None  # t=0 时所作决策对应的入场分钟没有成交
    out = _label(_minutes(prices), "15m")
    labelled = set(out.filter(pl.col("label").is_not_null())["timestamp"].to_list())
    # 10:00 的决策本应在 10:01 成交，但该分钟没有交易。
    assert datetime(2021, 3, 1, 10, 0) not in labelled
    # 相邻决策不受影响：这个缺口只会剔除一次决策，不会丢弃整个序列。
    assert datetime(2021, 3, 1, 10, 1) in labelled


class TestTheDecisionGridIsBuiltFromTheDeclaration:
    # 中文说明
    # 决策时间表由声明的决策间隔生成，与面板数据自身的时间间隔无关。
    #
    # 在 stefan-jansen/machine-learning-for-trading#736 之前，这些测试固定的行为恰好相反。
    # 解析函数会原样返回日内面板的时间戳，注释给出的理由是数据已具备所需的时间粒度，
    # 因此 `rebalance_step` 只是按步长对传入的时间戳序列抽样。
    # 于是对于分钟网格面板，步长 4 对应的是四分钟而非六十分钟，
    # “在决策网格上输出预测”成了一个没有任何机制保证的前提。
    #
    # 如今，这一约束在源头就得到了落实：时间表直接根据表示决策间隔的标记构造，因此无论面板
    # 分辨率如何，得到的决策时点都相同。这些测试保留了原有的检查形式，
    # 仍用断言明确排除旧代码产生的结果，而非简单地删去对它的检查。
    """The declared cadence builds the decision schedule; the panel's own spacing does not.

    These pinned the opposite until stefan-jansen/machine-learning-for-trading#736. The
    resolver returned an intraday panel's timestamps unchanged, on the comment that the data
    was already at the correct granularity, so `rebalance_step` thinned whatever it was
    handed. A minute-grid panel therefore made step 4 four minutes rather than sixty, and
    "predictions are emitted on the decision grid" was a precondition nothing enforced.

    It is enforced now, at the source: the schedule is constructed from the token, so a panel
    at any resolution produces the same decisions. What these keep is the shape of the check -
    the reading the old code produced is still asserted to be gone, not merely unasserted.
    """

    @staticmethod
    def _panel(minutes: int, count: int) -> pl.Series:
        start = datetime(2021, 3, 1, 9, 30)
        return pl.Series(
            "ts", [start + timedelta(minutes=minutes * i) for i in range(count)]
        ).sort()

    def test_a_fifteen_minute_cadence_decides_every_fifteen_minutes(self):
        from case_studies.utils.backtest_loaders import resolve_rebalance_timestamps

        schedule = resolve_rebalance_timestamps(self._panel(15, 16), "15_minute")
        assert schedule.diff().drop_nulls().unique().to_list() == [timedelta(minutes=15)]

    def test_a_minute_panel_gives_the_same_schedule_as_a_fifteen_minute_one(self):
        # 中文说明
        # 面板的时间分辨率不再决定决策时间表，这就是此次修复的全部内容。
        """The panel's resolution is no longer decisive, which is the whole of the fix."""
        from case_studies.utils.backtest_loaders import resolve_rebalance_timestamps

        coarse = resolve_rebalance_timestamps(self._panel(15, 16), "15_minute")
        fine = resolve_rebalance_timestamps(self._panel(1, 16 * 15), "15_minute")
        assert fine.to_list() == coarse.to_list()

    def test_a_minute_panel_no_longer_trades_every_four_minutes(self):
        # 中文说明
        # 用断言明确排除旧代码产生的结果，以免漏检。
        """The reading the old code produced, asserted to be gone rather than left unchecked."""
        from case_studies.utils.backtest_loaders import resolve_decision_schedule

        schedule = resolve_decision_schedule(self._panel(1, 64 * 15), "15_minute", 4)
        gaps = schedule.diff().drop_nulls().unique().to_list()
        assert gaps == [timedelta(hours=1)]
        assert gaps != [timedelta(minutes=4)]


class TestTheWindowIsOneBarWiderThanItsName:
    # 中文说明
    # t 时刻的标签会读取 t+H+1 时刻的报价，因此按该标签设置的每个隔离间隔都必须覆盖 H+1。
    #
    # 入场价是决策后下一根 K 线的 VWAP，离场时点比入场时点晚 H 分钟，
    # 因此窗口为 `[t+1, t+H+1]`。它的宽度是 H 分钟，但终点比标签名称
    # 标明的期限晚一根 K 线。由此可得两点，而约定变更时，这两点都处理错了：
    # 每个交易时段会少 H+1 行有效标签，而非 H 行；若剔除期或禁入期仅为
    # H 分钟，最后一根训练 K 线仍会落在第一个验证标签的窗口内。
    #
    # RoboRev 任务 #17885。
    """A label at t reads a quote at t+H+1, so every gap taken from it has to cover H+1.

    The entry leg is the VWAP of the bar after the decision and the exit leg is H past the
    entry, so the window is `[t+1, t+H+1]` - H minutes wide, but ending one bar past the
    horizon the label's name states. Two things follow, and both were wrong when the
    convention changed: a session goes short by H+1 rows rather than H, and a purge or embargo
    of H minutes leaves the last training bar inside the first validation label's window.

    RoboRev job #17885.
    """

    @staticmethod
    def _session(bars: int) -> pl.DataFrame:
        start = datetime(2024, 1, 2, 9, 30)
        return pl.DataFrame(
            {
                "symbol": ["A"] * bars,
                "session_date": [start.date()] * bars,
                "timestamp": [start + timedelta(minutes=i) for i in range(bars)],
                "vwap": [100.0 + i for i in range(bars)],
            }
        )

    def _label(self, bars: int, horizon_minutes: int) -> pl.DataFrame:
        from ml4t.engineer.labeling import fixed_time_horizon_labels

        group = ["symbol", "session_date"]
        priced = (
            self._session(bars)
            .with_columns(pl.col("vwap").shift(-1).over(group).alias("entry_vwap"))
            .drop_nulls("entry_vwap")
        )
        return fixed_time_horizon_labels(
            priced,
            horizon=f"{horizon_minutes}m",
            method="returns",
            price_col="entry_vwap",
            group_col=group,
            timestamp_col="timestamp",
            tolerance="0s",
        )

    def test_a_session_goes_short_by_the_horizon_plus_the_entry_bar(self):
        # 中文说明
        # 这是 `02_labels` 的 D 节用断言检查的行数差。若按 H 计算，结果恰好相差一行，断言会抛出异常。
        """The count `02_labels` section D asserts. At H it is off by exactly one and raises."""
        bars, horizon = 12, 3
        out = self._label(bars, horizon)
        column = next(c for c in out.columns if c.startswith("label_return"))
        assert bars - out[column].drop_nulls().len() == horizon + 1

    def test_the_last_quote_the_label_reads_is_one_bar_past_the_horizon(self):
        # 中文说明
        # 直接用价格验证，所选价格足以辨认入场和离场各对应哪根 K 线。
        """Directly, on prices chosen so the two legs identify themselves."""
        horizon = 3
        out = self._label(12, horizon)
        column = next(c for c in out.columns if c.startswith("label_return"))
        first = out.sort("timestamp").row(0, named=True)
        # vwap 为 100 + i，因此入场取 09:31 的报价，离场取 09:34 的报价，
        # 即 t + H + 1 时的 K 线，而非 t + H 时的 K 线。
        assert first["entry_vwap"] == 101.0
        assert first[column] == pytest.approx(104.0 / 101.0 - 1)

    def test_the_declared_buffer_covers_the_window(self):
        # 中文说明
        # setup.yaml 设置的剔除期必须覆盖标签读取的全部数据，比标签名称所示的期限多一根 K 线。
        """setup.yaml has to purge what the label reads, which is one bar more than its name."""
        import yaml

        setup = yaml.safe_load(
            Path("case_studies/nasdaq100_microstructure/config/setup.yaml").read_text()
        )
        labels = setup["labels"]
        buffers = {labels["primary"]: labels["buffer"], **labels["variant_buffers"]}
        for name, declared in buffers.items():
            horizon = int(re.search(r"(\d+)m$", name).group(1))
            assert declared == f"{horizon + 1}min", (name, declared)

    def test_the_horizon_is_the_label_name_and_not_the_buffer(self):
        # 中文说明
        # `resolve_label_horizon` 在未指定期限时会回退到缓冲期，因此扩大剔除期也会拉长收益率的计算区间。
        #
        # 这里的缓冲期必须长于预测期限，而回退机制会在没有提示的情况下改变标签的定义：
        # 如果缺少 `labels.horizons`，16 分钟的剔除期就会使 `fwd_ret_15m` 实际变成
        # 十六分钟收益率，但 `05_evaluation` 和所有下游读取程序仍将其称为
        # 十五分钟收益率。正因如此，预测期限需要显式声明，测试也会同时检查期限和缓冲期，
        # 只延长其中一个就会在这里失败。RoboRev 任务 #17887。
        """`resolve_label_horizon` falls back to the buffer, so a wider purge lengthens the return.

        The buffer has to exceed the horizon here, and the fallback turns that into a silent
        redefinition: with no `labels.horizons`, a 16-minute purge made `fwd_ret_15m` a
        SIXTEEN-minute return that `05_evaluation` and every downstream reader still called
        fifteen. The horizons are declared for that reason and this asserts both halves of the
        pair, so widening one without the other fails here. RoboRev job #17887.
        """
        import yaml

        from utils.artifact_specs import resolve_label_buffer, resolve_label_horizon

        setup = yaml.safe_load(
            Path("case_studies/nasdaq100_microstructure/config/setup.yaml").read_text()
        )
        for name in [setup["labels"]["primary"], *setup["labels"]["variants"]]:
            stated = int(re.search(r"(\d+)m$", name).group(1))
            assert resolve_label_horizon("nasdaq100_microstructure", name, setup) == f"{stated}min"
            assert (
                resolve_label_buffer("nasdaq100_microstructure", name, setup) == f"{stated + 1}min"
            )


class TestNoConsumerReadsThePurgeAsTheHorizon:
    # 中文说明
    # 这里的剔除期和预测期限相差一根 K 线，因此每个读取程序都必须按用途取值。
    #
    # 在本案例需要让剔除期长于预测期限之前，所有案例中的两者都相等，
    # 读取哪一个都正确，因此 `01_feasibility_analysis`、
    # `04_model_based_features` 和 `05_evaluation` 读取的都是缓冲期。一旦两者不同，
    # 图表坐标轴、IC 采样步长和 HAC 带宽就会在名为 5、15 和 60 分钟的标签下
    # 使用 6、16 和 61 分钟。RoboRev 任务 #17888 和 #17889。
    """The two differ by a bar here, so every reader has to take the one it means.

    They were equal in every case study until this one needed a purge wider than its
    horizon, so reading either was correct and `01_feasibility_analysis`,
    `04_model_based_features` and `05_evaluation` all read the buffer. Once they differ that
    puts 6, 16 and 61 minutes on a figure axis, an IC sampling step and a HAC bandwidth under
    labels called 5, 15 and 60. RoboRev jobs #17888 and #17889.
    """

    SETUP = Path("case_studies/nasdaq100_microstructure/config/setup.yaml")

    def _labels(self) -> dict:
        import yaml

        return yaml.safe_load(self.SETUP.read_text())["labels"]

    def test_the_two_are_declared_separately_and_differ(self):
        labels = self._labels()
        buffers = {labels["primary"]: labels["buffer"], **labels["variant_buffers"]}
        for name, horizon in labels["horizons"].items():
            assert buffers[name] != horizon, (
                f"{name}: purge equals horizon, so nothing distinguishes the interval the "
                "label measures from the interval that has to be held back"
            )

    def test_every_horizon_name_resolves_from_horizons_and_every_purge_name_from_the_buffer(
        self,
    ):
        # 中文说明
        # 逐条检查赋值语句，因为即使旧问题再次出现，搜索整个文件也不会让测试失败。
        #
        # `05_evaluation` 确实需要读取两个键，因此，即使把 `LABEL_HORIZON` 改回从缓冲期取值，
        # 只检查文件中是否出现 `["horizons"]` 的断言也会通过：仅凭下方的
        # `LABEL_HORIZONS` 映射就足以匹配。真正能检出问题的约束要逐个名称检查：
        # 名称表示预测期限的常量不能从剔除期取值，名称表示剔除期或缓冲期的常量也不能从
        # 预测期限取值。见 RoboRev 任务 #17888、#17889 以及针对此测试的后续工作。
        """Checked per assignment, because a file-wide search cannot fail on the regression.

        `05_evaluation` reads both keys legitimately, so asserting that `["horizons"]` appears
        somewhere in it passes even if `LABEL_HORIZON` is put back on the buffer - the
        `LABEL_HORIZONS` mapping below it satisfies the search on its own. The invariant that
        does bite is per name: a constant whose name says horizon may not be resolved from the
        purge, and a constant whose name says purge or buffer may not be resolved from the
        horizons. RoboRev jobs #17888, #17889 and the follow-up on this test.
        """
        purge_keys = ('["buffer"]', "variant_buffers")
        checked = 0
        for stem in ("01_feasibility_analysis", "04_model_based_features", "05_evaluation"):
            source = Path(f"case_studies/nasdaq100_microstructure/{stem}.py").read_text()
            for line in source.splitlines():
                code = line.split("#", 1)[0]
                match = re.match(r"\s*([A-Z][A-Z0-9_]*)\s*=\s*(.+)$", code)
                if match is None:
                    continue
                name, rhs = match.group(1), match.group(2)
                if "HORIZON" in name:
                    assert not any(key in rhs for key in purge_keys), (
                        f"{stem}: {name} is resolved from the purge, which is one bar wider "
                        "than the interval its name claims"
                    )
                    checked += 1
                if "PURGE" in name or "BUFFER" in name:
                    assert '["horizons"]' not in rhs, (
                        f"{stem}: {name} is resolved from the outcome horizon, so it purges "
                        "one bar less than the label reads"
                    )
                    checked += 1
        assert checked >= 4, f"only {checked} declarations inspected; the pattern stopped matching"

    def test_the_notebooks_take_their_horizons_from_the_horizons(self):
        # 中文说明
        # 这是源码检查，形式与 tests/test_holdout_boundary.py 中的检查相同。
        #
        # 它排除了读取程序从 `buffer` 或 `variant_buffers` 取得收益计算期限的情况。
        # 仅看结果无法察觉这个问题：每个数值仍会正常显示，
        # 但标签名称已经与数值的实际含义不符。
        """A source check, in the same shape as tests/test_holdout_boundary.py's.

        What it rules out is a reader resolving an outcome horizon from `buffer` or
        `variant_buffers`, which is invisible in a result: every number still renders, under
        a label name that no longer describes it.
        """
        for stem in ("01_feasibility_analysis", "04_model_based_features", "05_evaluation"):
            source = Path(f"case_studies/nasdaq100_microstructure/{stem}.py").read_text()
            code = "\n".join(
                line for line in source.splitlines() if not line.lstrip().startswith("#")
            )
            assert '["horizons"]' in code, f"{stem} resolves no declared horizon"
            assert "variant_buffers" not in code, (
                f"{stem} reads labels.variant_buffers, which is the purge and not the horizon"
            )
