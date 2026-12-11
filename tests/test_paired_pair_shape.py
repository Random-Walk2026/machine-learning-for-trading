# 中文说明
# 登记的每一行配对指标采用哪种配对方式计算。
#
# 调用 ``compute_paired_uncertainty`` 时，需要指明挑战策略开头一连串零收益的交易日
# 是首个信号出现前的预热期，还是策略主动选择维持仓位的时期，因为仅凭收益率
# 无法区分这两种情况，而两者的裁剪规则不同。
#
# **`paired_metrics` 生成的每一对序列都采用默认的独立序列配对方式**，包括
# 三次阶段转换。这并非因为阶段转换不可能构成叠加关系，而是因为这里
# 无法确认叠加规则所需的两个前提。``champion_lineage`` 在各阶段分别选取
# 夏普比率最高的回测，各条目仅共享同一个预测哈希，因此无法证明相邻条目之间存在父子关系。
# 此外，这些阶段的挑战策略确实可能有预热期。例如，``conformal_weighted`` 只保留
# 能够完全用此前数据进行校准的时间戳，因此存在预热期。``17_risk_management`` 和 ``18_strategy_analysis`` 确实
# 采用叠加配对方式，因为两者在构造时就将叠加策略与其自身未加叠加层的基础策略配对，
# 并非通过查询夏普比率最高的回测来配对。
#
# 配对方式选错，问题出在调用时接错了规则，而非数学计算本身：数值按错误的规则正确算出，
# 指标行也照常登记，不会报错。前几个测试锁定 ``_populate_pair`` 的行为，最后一个测试直接调用
# ``populate_paired_metrics``，因为在测试中手动传入标志，无法看出生成指标的函数会如何选择。
#
# 指标生成函数把未经裁剪的一对序列直接交给自助法程序，再从返回结果中读取样本量，
# 而不先行裁剪后再传入。因此，它登记的样本量始终是自助法程序实际使用的样本量。
# 目前，两种规则重复应用一次都不会再改变结果。直接传入原始序列的用意在于，
# 两种规则都无须具备这一性质。下面检查的是自助法程序收到的数据，
# 而非指标生成函数自行测得的样本量。
"""Which pair shape each registered paired-metric row is computed under.

``compute_paired_uncertainty`` needs to be told whether a leading flat run on the challenger
is a warmup before its first signal or a position the challenger chose to hold, because the
two are indistinguishable in the returns and the trim differs.

**Every pair `paired_metrics` produces takes the default, independent-series shape**, including
the three stage transitions. That is not because a stage transition cannot be an overlay
relationship - it is because neither thing the overlay rule needs is established here.
``champion_lineage`` takes the best-Sharpe backtest at each stage independently, sharing only a
prediction hash, so adjacent entries are not demonstrably parent and child; and a challenger at
these stages can carry a genuine warmup, as ``conformal_weighted`` does by keeping only
timestamps with prior-only calibration. ``17_risk_management`` and ``18_strategy_analysis`` do
use the overlay shape, because there the overlay is paired with its own no-overlay carrier by
construction rather than by a highest-Sharpe query.

Getting this wrong is a wiring defect rather than a maths one: the numbers are computed
correctly under the wrong rule and the row registers without complaint. The first tests pin the
behaviour at ``_populate_pair``; the last drives ``populate_paired_metrics`` itself, because a
test that passes the flag in by hand cannot see what the producer chooses.

The producer hands the bootstrap an untrimmed pair and reads the sample size back out of it,
rather than trimming first and passing the result on, so the size it registers is always the
size the bootstrap saw. Both rules survive a second application today; the point of the
pass-through is that neither has to, and the check below is on what the bootstrap received
rather than on what the producer measured.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from case_studies.utils import paired_metrics
from case_studies.utils.uncertainty import (
    ENTIRE_REGISTRY,
    NO_CARRIER,
    STAGE_SEQUENCE,
    joint_returns,
)


@pytest.fixture
def captured(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    # 中文说明
    # 记录对自助法程序的每一次调用，同时避免读写注册表。
    """Record every call into the bootstrap, and keep the registry out of it."""
    calls: list[dict] = []
    real = paired_metrics.compute_paired_uncertainty

    def spy(challenger, baseline, **kwargs):
        calls.append(
            {
                "challenger": np.asarray(challenger, dtype=np.float64),
                "baseline": np.asarray(baseline, dtype=np.float64),
                "overlay": kwargs.get("challenger_overlays_baseline", False),
            }
        )
        return real(challenger, baseline, **kwargs)

    monkeypatch.setattr(paired_metrics, "compute_paired_uncertainty", spy)
    monkeypatch.setattr(paired_metrics, "register_paired_metrics", lambda *a, **k: None)
    return calls


def _returns(values: list[float]) -> pl.DataFrame:
    start = date(2020, 1, 1)
    return pl.DataFrame(
        {
            "timestamp": [start + timedelta(days=i) for i in range(len(values))],
            "ret": values,
        }
    )


def _pair() -> tuple[pl.DataFrame, pl.DataFrame]:
    rng = np.random.default_rng(5)
    baseline = rng.normal(0.0005, 0.01, size=40)
    challenger = baseline + rng.normal(0.0, 0.002, size=40)
    challenger[:6] = 0.0
    return _returns(list(challenger)), _returns(list(baseline))


def test_a_benchmark_pair_drops_the_challengers_leading_flat_run(captured: list[dict]) -> None:
    # 中文说明
    # 默认配对方式：独立策略的预热期不计入其业绩。
    """The default shape: an independent strategy is not charged for its warmup."""
    challenger, baseline = _pair()

    row = paired_metrics._populate_pair(
        "unit_cs",
        "chal",
        "bench",
        "equal_weight",
        challenger,
        baseline,
        252,
        "fwd_ret_5d",
    )

    assert len(captured) == 1
    assert captured[0]["overlay"] is False
    # 自助法程序收到全部 40 个已对齐的交易日，并执行一次裁剪。挑战策略在首个信号出现前
    # 未参与交易的六个交易日，不再计入程序报告的样本。
    assert captured[0]["challenger"].size == 40
    assert row["n_overlap"] == 34


def test_a_stage_transition_keeps_the_sessions_the_challenger_sat_out(
    captured: list[dict],
) -> None:
    # 中文说明
    # 叠加在基准策略之上的挑战策略，从基准策略的第一个交易日起就已生效。
    """A challenger built on top of its baseline is live from the baseline's first session."""
    challenger, baseline = _pair()

    row = paired_metrics._populate_pair(
        "unit_cs",
        "chal",
        "bench",
        "cost_sensitivity_leader",
        challenger,
        baseline,
        252,
        "fwd_ret_5d",
        challenger_overlays_baseline=True,
    )

    assert len(captured) == 1
    assert captured[0]["overlay"] is True
    assert captured[0]["challenger"].size == 40
    assert row["n_overlap"] == 40


def test_the_two_shapes_do_not_agree_on_the_difference(captured: list[dict]) -> None:
    # 中文说明
    # 如果两种配对方式算出的差值相同，这个标志和这些测试就都没有存在的必要。
    """If they agreed, neither the flag nor these tests would be worth having."""
    challenger, baseline = _pair()
    rows = [
        paired_metrics._populate_pair(
            "unit_cs",
            "chal",
            "bench",
            kind,
            challenger,
            baseline,
            252,
            "fwd_ret_5d",
            challenger_overlays_baseline=overlay,
        )
        for kind, overlay in (("equal_weight", False), ("cost_sensitivity_leader", True))
    ]

    assert all("skip" not in row for row in rows)
    assert rows[0]["sharpe_diff"] != rows[1]["sharpe_diff"]


class _Explorer:
    # 中文说明
    # `BacktestExplorer` 的最小替身：一个领先策略，每个阶段各有一个谱系条目。
    """Minimal `BacktestExplorer` stand-in: one leader, one lineage entry per stage."""

    def __init__(self, stages=STAGE_SEQUENCE):
        self._stages = tuple(stages)

    def best(self, **kwargs):
        return pl.DataFrame(
            {
                "backtest_hash": ["bt_leader"],
                "prediction_hash": ["pred_leader"],
                "label": ["fwd_ret_5d"],
                "sharpe": [1.0],
            }
        )

    def champion_lineage(self, prediction_hash):
        # 每个条目都包含从首个阶段到自身阶段的所有配置块，因此后续条目逐级继承前序条目。
        # 如果没有实际的配置块，指标生成函数检查继承关系时就只会比较两个空字典，
        # 无论规则如何规定，检查都会通过。
        blocks = {
            "signal": {"signal": {"method": "top_k"}},
            "allocation": {"allocation": {"method": "risk_parity"}},
            "risk_overlay": {"risk": {"name": "trailing_5pct"}},
            "cost_sensitivity": {"costs": {"commission_bps": 5}},
        }
        lineage = {}
        carried: dict = {}
        for stage in STAGE_SEQUENCE:
            carried = {**carried, **blocks[stage]}
            if stage in self._stages:
                lineage[stage] = {
                    "backtest_hash": f"bt_{stage}",
                    "_strategy": dict(carried),
                }
        return lineage


def test_the_producer_gives_every_stage_transition_the_default_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 中文说明
    # 检验 `populate_paired_metrics` 本身的选择，而非调用方手动传入的值。
    #
    # 曾有一次提交为三次阶段转换都设置了 `challenger_overlays_baseline=True`，其前提
    # 并无 `champion_lineage` 的支持。回退该改动没有改变任何测试的结果，因为当时的每个
    # 测试都直接把标志传给 `_populate_pair`，因此无论回退前后，实际调用时如何设置标志
    # 都没有测试覆盖。本测试运行指标生成函数，并从它发出的调用中
    # 读取标志值。
    """What `populate_paired_metrics` chooses, not what a caller passes it by hand.

    The three stage transitions carried `challenger_overlays_baseline=True` for one commit, on a
    premise `champion_lineage` does not support. Reverting it changed no test, because every
    test at the time handed the flag to `_populate_pair` directly - so the wiring the revert was
    about had no coverage in either direction. This drives the producer and reads the flag off
    the call.
    """
    seen: list[tuple[str, bool]] = []

    def spy(*args, **kwargs):
        seen.append((args[3], kwargs.get("challenger_overlays_baseline", False)))
        return {"kind": args[3]}

    monkeypatch.setattr(paired_metrics, "_populate_pair", spy)
    monkeypatch.setattr(paired_metrics, "_aligned_returns", lambda cs, h: _returns([0.001] * 60))
    monkeypatch.setattr(paired_metrics, "_val_rank1_carrier", lambda *a, **k: None)
    monkeypatch.setattr(paired_metrics, "_holdout_lineage_for", lambda *a, **k: None)
    monkeypatch.setattr(paired_metrics, "_benchmark_returns_from_artifact", lambda *a, **k: None)

    # `unit_cs` 是为测试构造的案例，没有 config/setup.yaml，因此在这里
    # 显式指定年化因子。省略该参数时，`populate_paired_metrics` 会从案例自身的配置中
    # 读取它。本测试关注的是配对方式，而非年化尺度。
    paired_metrics.populate_paired_metrics(
        "unit_cs",
        _Explorer(),
        periods_per_year=252,
        verbose=False,
        carrier=NO_CARRIER,
        prediction_hashes=ENTIRE_REGISTRY,
        replace_all=False,
    )

    # 每两个相邻阶段之间有一次转换，且所有转换都不采用叠加配对方式。
    # 预期结果根据 STAGE_SEQUENCE 推导，无须逐项列出，因此即使调整阶段顺序，
    # 测试也不会仅因自己与自己一致而通过。
    expected = {f"{prev}_leader": False for prev in STAGE_SEQUENCE[:-1]}
    assert {kind: overlay for kind, overlay in seen if kind in expected} == expected


def test_the_producer_skips_a_stage_the_case_study_has_not_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 中文说明
    # 按顺序将*实际存在*的阶段两两相邻配对，因此缺少一个中间阶段只会少一次转换。
    #
    # 即使案例没有运行风险阶段，也仍会比较配置阶段与成本阶段。
    # 此前按固定列表配对，会把涉及缺失阶段的两次转换都丢掉，而不会跨过它连接前后阶段。
    """Pairs are consecutive *present* stages, so a missing middle costs one transition.

    A case study that has not run the risk stage still gets its allocation-to-cost
    comparison. Pairing off a fixed list dropped both transitions instead of bridging.
    """
    seen: list[tuple[str, bool]] = []

    def spy(*args, **kwargs):
        seen.append((args[3], kwargs.get("challenger_overlays_baseline", False)))
        return {"kind": args[3]}

    monkeypatch.setattr(paired_metrics, "_populate_pair", spy)
    monkeypatch.setattr(paired_metrics, "_aligned_returns", lambda cs, h: _returns([0.001] * 60))
    monkeypatch.setattr(paired_metrics, "_val_rank1_carrier", lambda *a, **k: None)
    monkeypatch.setattr(paired_metrics, "_holdout_lineage_for", lambda *a, **k: None)
    monkeypatch.setattr(paired_metrics, "_benchmark_returns_from_artifact", lambda *a, **k: None)

    explorer = _Explorer(("signal", "allocation", "cost_sensitivity"))
    paired_metrics.populate_paired_metrics(
        "unit_cs",
        explorer,
        periods_per_year=252,
        verbose=False,
        carrier=NO_CARRIER,
        prediction_hashes=ENTIRE_REGISTRY,
        replace_all=False,
    )

    kinds = [kind for kind, _ in seen if kind.endswith("_leader")]
    assert "allocation_leader" in kinds
    assert "risk_overlay_leader" not in kinds


def test_the_producer_reports_the_sample_the_bootstrap_ran_on(captured: list[dict]) -> None:
    # 中文说明
    # 指标生成函数登记的样本量必须与自助法程序实际使用的样本量一致。
    #
    # 指标生成函数先测算裁剪后的样本量，再将未经裁剪的一对序列交给 `compute_paired_uncertainty`，
    # 由后者自行裁剪一次。如果先裁剪再传入，那么只要有一种规则在第二次应用时
    # 会再次改变结果，两个样本量就可能出现偏差，登记的 `n_overlap`
    # 就会对应一个从未实际使用的样本。
    # 下面这对序列最容易让两种规则得出不同结果：挑战策略晚三个交易日才开始交易，
    # 而它开仓当天的基准策略收益率为零。
    """The size the producer registers has to be the size the bootstrap saw.

    The producer measures the trim and then hands `compute_paired_uncertainty` the untrimmed
    pair, which trims it once itself. Trimming first and passing the result on would leave the
    two figures free to drift apart the moment either rule stops surviving a second
    application, and the registered `n_overlap` would then name a sample that was never used.
    The pair below is the case where the two rules are closest to parting company: the
    challenger starts three sessions late and the baseline is flat on the session it opens.
    """
    rng = np.random.default_rng(11)
    baseline = list(rng.normal(0.0005, 0.01, size=30))
    challenger = list(rng.normal(0.0005, 0.01, size=30))
    challenger[:3] = [0.0, 0.0, 0.0]
    baseline[3] = 0.0

    row = paired_metrics._populate_pair(
        "unit_cs",
        "chal",
        "bench",
        "equal_weight",
        _returns(challenger),
        _returns(baseline),
        252,
        "fwd_ret_5d",
    )

    assert captured[0]["challenger"].size == 30
    assert row["n_overlap"] == 26
    # 指标生成函数报告的是自助法程序实际使用的样本量，而非第二次裁剪
    # 使样本变短之前测得的较大数值。
    used, _ = joint_returns(captured[0]["challenger"], captured[0]["baseline"])
    assert used.size == row["n_overlap"]


def test_the_producer_will_not_pair_two_stages_that_branched_separately(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 中文说明
    # etfs 的配对情形：成本阶段复制了配置阶段的基础策略，而非选中的叠加策略。
    #
    # `champion_lineage` 在各阶段分别选取最佳回测，因此这两个条目
    # 属于同级分支。如果把它们的差额记作交易成本，就会把整个风险叠加层的影响
    # 都归到交易成本上。
    """The etfs shape: costs cloned the allocation carrier, not the selected overlay.

    `champion_lineage` takes the best backtest at each stage independently, so those two
    entries are siblings. Booking their difference as the cost of trading would attribute
    the entire risk overlay to transaction costs.
    """
    seen: list[tuple[str, bool]] = []

    def spy(*args, **kwargs):
        seen.append((args[3], kwargs.get("challenger_overlays_baseline", False)))
        return {"kind": args[3]}

    monkeypatch.setattr(paired_metrics, "_populate_pair", spy)
    monkeypatch.setattr(paired_metrics, "_aligned_returns", lambda cs, h: _returns([0.001] * 60))
    monkeypatch.setattr(paired_metrics, "_val_rank1_carrier", lambda *a, **k: None)
    monkeypatch.setattr(paired_metrics, "_holdout_lineage_for", lambda *a, **k: None)
    monkeypatch.setattr(paired_metrics, "_benchmark_returns_from_artifact", lambda *a, **k: None)

    class _Sibling(_Explorer):
        def champion_lineage(self, prediction_hash):
            lineage = super().champion_lineage(prediction_hash)
            # 成本回测从配置阶段分支出来，从未使用叠加层。
            lineage["cost_sensitivity"]["_strategy"].pop("risk")
            return lineage

    paired_metrics.populate_paired_metrics(
        "unit_cs",
        _Sibling(),
        periods_per_year=252,
        verbose=False,
        carrier=NO_CARRIER,
        prediction_hashes=ENTIRE_REGISTRY,
        replace_all=False,
    )

    kinds = [kind for kind, _ in seen if kind.endswith("_leader")]
    assert "allocation_leader" in kinds
    assert "risk_overlay_leader" not in kinds
