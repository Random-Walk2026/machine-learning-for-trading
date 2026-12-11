# 中文说明
# 检查第 16–19 章由配置驱动的参数扫描加载器（setup.yaml-driven）是否偏离原有约定。
#
# 测试核对 ``case_studies/{cs}/config/setup.yaml::backtest.sweep`` 与 ``case_studies.utils.sweep_config`` 各辅助函数之间的三项约定：
#
# 1. **加载结果的结构**：对于已经迁移的案例，``load_sweep`` 以及 ``*_for``、``get_*`` 辅助函数须返回预期的类型和值。
# 2. **与登记库核对**：对 ``labels.{primary, variants}`` 中的每个标签，声明的扫描范围都须涵盖排名第一的 ``(method, top_k)`` 组合。
# 3. **隔离规则**：V3/V4 已弃用的类别不能出现在所声明的扫描中，包括信号阶段的 ``score_weighted_top_k``，以及 ``cross_sectional_percentile``。
#
# 全部 9 个案例均已提供 ``backtest.sweep``，因此 ``MIGRATED_CASES`` 现已包含所有案例。
"""Drift-detector tests for the setup.yaml-driven Ch16-19 sweep loader.

Pins the contract between ``case_studies/{cs}/config/setup.yaml::backtest.sweep``
and the helpers in ``case_studies.utils.sweep_config``:

1. **Loader shape** - ``load_sweep`` and the ``*_for`` / ``get_*`` helpers
   return the expected types and values for migrated case studies.
2. **Registry reconciliation** - the declared sweep covers the rank-1
   ``(method, top_k)`` for every label in ``labels.{primary, variants}``.
3. **Quarantine policy** - V3/V4 deprecated classes (``score_weighted_top_k``
   on the signal stage, ``cross_sectional_percentile``) must not appear in
   the declared sweep.

All 9 case studies have shipped ``backtest.sweep``; ``MIGRATED_CASES`` is
now the full set.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
import yaml

from case_studies.utils.sweep_config import (
    get_allocators,
    get_cost_grid_bps,
    get_declared_long_short,
    get_entry_schemes_for,
    get_portfolio_risk_controls,
    get_position_risk_controls,
    get_signal_nasdaq100_schemes_for,
    get_top_k_values_for,
    load_sweep,
)
from utils import CASE_STUDIES_DIR

# 所有案例研究的 setup.yaml 都包含 ``backtest.sweep`` 配置块。
MIGRATED_CASES: tuple[str, ...] = (
    "us_firm_characteristics",
    "etfs",
    "fx_pairs",
    "cme_futures",
    "nasdaq100_microstructure",
    "us_equities_panel",
    "sp500_equity_option_analytics",
    "crypto_perps_funding",
    "sp500_options",
)

# 以下基线方法绝不能出现在声明的参数扫描中。它们
# 对应 V3/V4 的隔离清单：``score_weighted_top_k`` 是
# 分配器（第 17 章），不是信号方案；``cross_sectional_percentile``
# 已在 V3 清理期间停用。
QUARANTINED_SIGNAL_METHODS: frozenset[str] = frozenset(
    {"score_weighted_top_k", "cross_sectional_percentile"}
)


# ---------------------------------------------------------------------------
# 加载器约定 - us_firm_characteristics（首个完成迁移的案例研究）
# ---------------------------------------------------------------------------


class TestUsFirmLoader:
    # 中文说明
    # 固定加载器对 us_firm_characteristics 的预期输出。
    """Pin the loader output for us_firm_characteristics."""

    CS = "us_firm_characteristics"

    def test_load_sweep_returns_expected_keys(self):
        sweep = load_sweep(self.CS)
        assert set(sweep.keys()) >= {
            "top_k_grid",
            "allocators",
            "cost_grid_bps",
            "risk_controls",
        }

    @pytest.mark.parametrize("label", ["fwd_ret_1m", "fwd_ret_1m_win", "fwd_class_1m"])
    def test_top_k_grid_per_label(self, label):
        assert get_top_k_values_for(self.CS, label, n_assets=2500) == [5, 10, 20, 50]

    @pytest.mark.parametrize("label", ["fwd_ret_1m", "fwd_ret_1m_win", "fwd_class_1m"])
    def test_top_k_grid_raises_when_the_universe_empties_it(self, label):
        # 声明的最小 k 值为 5。若资产池只有 5 个标的，任一 k 值都会选中全部标的，
        # 因此筛选后的网格为空。调用方将剩余取值数与其他维度的取值数相乘，得到的扫描规模为零，
        # 随后却报告扫描已完成，只是没有登记任何记录。
        with pytest.raises(ValueError, match="empty after filtering"):
            get_top_k_values_for(self.CS, label, n_assets=5)

    @pytest.mark.parametrize("label", ["fwd_ret_1m", "fwd_ret_1m_win", "fwd_class_1m"])
    def test_entry_schemes_per_label(self, label):
        schemes = get_entry_schemes_for(self.CS, label, n_assets=2500, long_short=True)
        # 恰好是 setup.yaml 中声明的四个 equal_weight_top_k 方案。
        assert [s["method"] for s in schemes] == ["equal_weight_top_k"] * 4
        assert [s["top_k"] for s in schemes] == [5, 10, 20, 50]
        assert all(s["long_short"] is True for s in schemes)

    def test_allocators_strip_name(self):
        allocators = get_allocators(self.CS)
        methods = [a["method"] for a in allocators]
        # 12 个月的历史数据不足以支持对排名前 50 的标的进行协方差配置，
        # 因此只声明无需回看历史数据的备选方案。等权配置是
        # 基线，不得在配置扫描中重复出现。
        assert methods == [
            "score_weighted",
            "conformal_weighted",
        ]
        # 任何分配器字典都不应包含供人阅读的 ``name`` 键，
        # 因为计算规格哈希值时使用的是调度器实际接收的数据结构。
        assert all("name" not in a for a in allocators)

    def test_cost_grid_bps(self):
        assert get_cost_grid_bps(self.CS) == [0, 1, 2, 3, 5, 7, 10, 15, 20, 30, 50]

    def test_risk_control_counts(self):
        # 头寸风控网格：stop_loss (4) + trailing_stop (7) + time_exit (3) = 14
        assert len(get_position_risk_controls(self.CS)) == 14
        # 所有 setup.yaml 均已移除投资组合层面的叠加风控措施（2026-05-17），
        # 仅保留头寸层面的风控措施。
        assert len(get_portfolio_risk_controls(self.CS)) == 0


# ---------------------------------------------------------------------------
# 隔离策略 - V3/V4 已停用的类别不得出现在任何已声明的
# 参数扫描中
# ---------------------------------------------------------------------------


class TestQuarantinePolicy:
    # 中文说明
    # 声明的参数扫描不得包含 V3/V4 已停用的标的选择类别。
    """Declared sweep must not include V3/V4 retired selection classes."""

    @pytest.mark.parametrize("case_study", MIGRATED_CASES)
    def test_no_score_weighted_top_k_in_signal_sweep(self, case_study):
        sweep = load_sweep(case_study)
        # ``score_weighted_top_k`` 绝不应作为 top_k_grid /
        # percentile_grid / quantile_grid 的扫描维度出现，它只属于
        # ``allocators``。
        # 本测试检验的是生成的入场方案。
        for label in (
            (sweep.get("top_k_grid") or {}).keys()
            | (sweep.get("percentile_grid") or {}).keys()
            | (sweep.get("quantile_grid") or {}).keys()
        ):
            schemes = get_entry_schemes_for(case_study, label, n_assets=10_000, long_short=False)
            methods = {s["method"] for s in schemes}
            assert methods.isdisjoint(QUARANTINED_SIGNAL_METHODS), (
                f"{case_study}/{label}: quarantined signal method appeared: "
                f"{methods & QUARANTINED_SIGNAL_METHODS}"
            )


def test_crypto_long_short_grid_keeps_only_disjoint_selections() -> None:
    # 中文说明
    # 多空策略每侧选 k 个标的，共需 2k 个不同标的，因此要根据横截面大小筛选声明的网格。
    #
    # 加密货币可交易横截面的中位规模为 19 个永续合约，足以让多空两侧各选 k=3 或 k=5 个标的，
    # 却无法支持 k=10，否则多头和空头头寸就会包含相同标的。
    # 本测试要验证筛选确实会执行：如果面板数据无法支持某个已声明的 k 值，
    # 就必须剔除该值，不能让多空头寸在没有提示的情况下发生重叠。
    #
    # 这里显式传入 ``ranked_width``，使其与 ``n_assets`` 相等，因为可行性规则
    # 取面板宽度与参与排名的横截面宽度中的较小值；若省略该参数，
    # 进程就会从它能访问的注册表中确定参数值。这样一来，读取的就是维护者的注册表，
    # 而非测试夹具。在一台加密货币预测只对 19 个标的排名的工作站上，
    # 即使测试指定了 20 个标的，横截面宽度也会被限制为 19，导致测试因一个并非为该情形声明的数值而失败。
    # 取两者较小值的规则另有测试，使用预先填入数据的注册表进行验证，
    # 该测试就应放在 ``tests/test_entry_scheme_feasibility_cross_section.py`` 中。
    """A long-short k needs 2k names, so the declared grid is filtered by the cross-section.

    Crypto's median tradeable cross-section is 19 perps, which seats k=3 and k=5 on both
    sides and cannot seat k=10 - the long and short legs would have to share names. The
    point of the test is that the filtering happens at all: a declared k that the panel
    cannot support must be dropped rather than silently producing overlapping legs.

    ``ranked_width`` is passed explicitly, matching ``n_assets``, because the feasibility
    rule applies to the narrower of the panel and the ranked cross-section and the argument
    is otherwise resolved from whatever registry the process can see. Left implicit, this
    reads the maintainer's registry rather than the fixture: on a workstation whose crypto
    predictions rank 19 names it caps the 20-name case at 19 and the test fails on a number
    it never declared. The narrower-of-the-two rule is covered against a seeded registry in
    ``tests/test_entry_scheme_feasibility_cross_section.py``, which is where it belongs.
    """
    declared = load_sweep("crypto_perps_funding")["top_k_grid"]["fwd_ret_8h"]
    assert declared == [3, 5, 10]

    schemes = get_entry_schemes_for(
        "crypto_perps_funding",
        "fwd_ret_8h",
        n_assets=19,
        long_short=True,
        ranked_width=19,
    )
    top_k = [scheme["top_k"] for scheme in schemes if scheme["method"] == "equal_weight_top_k"]
    assert top_k == [3, 5]
    assert [k for k in declared if k not in top_k] == [10]

    # 横截面至少要有 20 个标的，才能容纳所声明网格的全部取值。
    seated = get_entry_schemes_for(
        "crypto_perps_funding", "fwd_ret_8h", n_assets=20, long_short=True, ranked_width=20
    )
    assert [s["top_k"] for s in seated if s["method"] == "equal_weight_top_k"] == declared


# ---------------------------------------------------------------------------
# 注册表核对 - 声明的扫描范围涵盖每个 (CS, label) 组合中排名第 1 的方案
# ---------------------------------------------------------------------------


def registry_path(case_study: str) -> Path:
    return CASE_STUDIES_DIR / case_study / "run_log" / "registry.db"


def _labels_for(case_study: str) -> list[str]:
    setup = yaml.safe_load((CASE_STUDIES_DIR / case_study / "config" / "setup.yaml").read_text())
    labels_block = setup.get("labels") or {}
    primary = labels_block.get("primary")
    variants = labels_block.get("variants") or []
    return [primary, *variants] if primary else list(variants)


class TestRegistryReconciliation:
    # 中文说明
    # 对于 setup.yaml::labels.{primary,variants} 中的每个标签，``backtest_runs`` 中信号阶段排名第 1 的
    # 记录所用的 ``(method, top_k)`` 组合必须在
    # 声明的扫描范围内。
    #
    # 如果案例研究的注册表中没有信号阶段的记录（例如
    # 刚清理完注册表时），就跳过该案例，因为此时还没有
    # 可供核对的记录。随着各案例研究完成第 16-19 章的收尾工作，
    # 其注册表中应重新出现排名第 1 的记录，届时本测试应能通过。
    """For every label in setup.yaml::labels.{primary,variants}, the rank-1
    signal-stage row in ``backtest_runs`` must use a ``(method, top_k)`` that
    is in the declared sweep.

    Skips a case study if its registry has no signal-stage rows (e.g.,
    immediately after a registry cleanup), since there is nothing to
    reconcile against yet. As each case study completes its Ch16-19 wrap-up,
    its registry rank-1 should reappear and this test should pass.
    """

    @pytest.mark.parametrize("case_study", MIGRATED_CASES)
    def test_rank1_signal_method_in_declared_sweep(self, case_study):
        reg_path = registry_path(case_study)
        if not reg_path.exists():
            pytest.skip(f"{case_study}: registry.db not present")

        sweep = load_sweep(case_study)
        top_k_by_label = sweep.get("top_k_grid") or {}
        qnt_by_label = sweep.get("quantile_grid") or {}
        pct_by_label = sweep.get("percentile_grid") or {}

        labels = _labels_for(case_study)
        with sqlite3.connect(reg_path) as conn:
            cur = conn.cursor()
            for label in labels:
                row = cur.execute(
                    """
                    SELECT json_extract(r.spec_json, '$.strategy.signal.method'),
                           json_extract(r.spec_json, '$.strategy.signal.top_k'),
                           json_extract(r.spec_json, '$.strategy.signal.n_quantiles'),
                           json_extract(r.spec_json, '$.strategy.signal.max_slots'),
                           bm.sharpe
                    FROM backtest_metrics bm
                    JOIN backtest_runs r ON r.backtest_hash = bm.backtest_hash
                    JOIN prediction_sets p ON p.prediction_hash = r.prediction_hash
                    JOIN training_runs t ON t.training_hash = p.training_hash
                    WHERE t.label = ? AND p.split = 'validation' AND r.stage = 'signal'
                    ORDER BY bm.sharpe DESC LIMIT 1
                    """,
                    (label,),
                ).fetchone()
                if row is None:
                    pytest.skip(f"{case_study}/{label}: no signal-stage rows in registry")

                method, top_k, n_quantiles, max_slots, _sharpe = row
                if method == "equal_weight_top_k":
                    declared_ks = list(top_k_by_label.get(label, []))
                    assert top_k in declared_ks, (
                        f"{case_study}/{label}: registry rank-1 top_k={top_k} "
                        f"not in declared top_k_grid={declared_ks}"
                    )
                elif method == "slot_persistent_signal_exit":
                    # 采用槽位机制的信号（nasdaq100 v4 微观结构参数扫描）。
                    # 槽位本身就决定了配置，因此扫描的参数是
                    # ``max_slots``（在 ``signal_nasdaq100``
                    # 配置块中声明），而非 top_k / n_quantiles。
                    declared_slots = list(
                        (sweep.get("signal_nasdaq100") or {}).get("max_slots", [])
                    )
                    assert max_slots in declared_slots, (
                        f"{case_study}/{label}: registry rank-1 max_slots={max_slots} "
                        f"not in declared signal_nasdaq100.max_slots={declared_slots}"
                    )
                elif method in ("quintile_long_short", "decile_long_short"):
                    declared_qs = list(qnt_by_label.get(label, []))
                    assert n_quantiles in declared_qs, (
                        f"{case_study}/{label}: registry rank-1 n_quantiles="
                        f"{n_quantiles} not in declared quantile_grid={declared_qs}"
                    )
                elif method in QUARANTINED_SIGNAL_METHODS:
                    # 注册表中仍有 V3/V4 的残留记录，因为尚未对此
                    # (case_study, label) 组合执行第 16-19 章的扫描清理。
                    # 此时跳过测试，不判为失败。清理完成后，排名第 1 的
                    # 方法将符合规范，届时便由上面的断言
                    # 进行检验。
                    pytest.skip(
                        f"{case_study}/{label}: rank-1 is {method!r} (V3/V4 "
                        f"quarantine class). Registry cleanup pending; "
                        f"re-rank after task-6/task-7 land."
                    )
                else:
                    pytest.fail(
                        f"{case_study}/{label}: rank-1 method {method!r} is "
                        f"unrecognized by the seam test - extend the test or "
                        f"the loader."
                    )


# ---------------------------------------------------------------------------
# ML4T_OUTPUT_DIR 重定向 - create_experiment 工作流
# ---------------------------------------------------------------------------


def test_sweep_reads_redirected_setup_under_output_dir(tmp_path, monkeypatch):
    # 中文说明
    # 设置 ML4T_OUTPUT_DIR 后，扫描加载器必须从重定向后的目录读取 setup.yaml，
    # 这样读者在当前实验中对
    # ``backtest.sweep.top_n_predictions`` 的修改才会生效（这是针对
    # create_experiment 工作流的回归测试：模型阶段会重定向配置读取路径，
    # 第 16-19 章的参数扫描也必须如此）。
    """When ML4T_OUTPUT_DIR is set, the sweep loader must read setup.yaml from
    the redirected dir, so a reader's experiment-local edit to
    ``backtest.sweep.top_n_predictions`` is honored (regression for the
    create_experiment workflow: model stages redirect config reads, and the
    Ch16-19 sweep must too)."""
    from case_studies.utils.sweep_config import get_top_n_predictions, load_sweep

    cs = "etfs"
    exp_config = tmp_path / cs / "config"
    exp_config.mkdir(parents=True)
    # 特意选用一个非默认的配置广度值，源 setup.yaml 从未使用该值。
    sentinel = 3
    (exp_config / "setup.yaml").write_text(
        f"backtest:\n  sweep:\n    top_n_predictions:\n      allocation: {sentinel}\n"
    )

    monkeypatch.setenv("ML4T_OUTPUT_DIR", str(tmp_path))
    assert load_sweep(cs)["top_n_predictions"]["allocation"] == sentinel
    assert get_top_n_predictions(cs, "allocation") == sentinel


def test_sweep_read_does_not_create_case_study_dir(tmp_path, monkeypatch):
    # 中文说明
    # 读取扫描配置时不得在 ML4T_OUTPUT_DIR 下创建案例研究目录，
    # 因为读取时附带执行 mkdir 会让 create_experiment 误以为
    # 该实验已经存在。
    """Reading sweep config must not materialize the case-study dir under
    ML4T_OUTPUT_DIR: a side-effect mkdir would make create_experiment believe
    the experiment already exists."""
    from case_studies.utils.sweep_config import load_sweep

    monkeypatch.setenv("ML4T_OUTPUT_DIR", str(tmp_path))
    with pytest.raises((FileNotFoundError, KeyError)):
        load_sweep("etfs")  # tmp_path 下未预置配置
    assert not (tmp_path / "etfs").exists()


# ---------------------------------------------------------------------------
# 持仓集中度网格的两部分必须采用相同的上限
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_study", MIGRATED_CASES)
def test_the_two_grid_helpers_agree_on_every_declared_case_study(case_study):
    # 中文说明
    # `get_top_k_values_for` 和 `get_entry_schemes_for` 共同生成一个网格。
    #
    # 同一组笔记本使用这两个函数读取同一份 `backtest.sweep.top_k_grid`，
    # 一个计算扫描规模，另一个构建扫描实际运行的方案。如果
    # 两者不一致，扫描就会登记一个引擎并未实际运行的 `top_k` 值，因为
    # `top_k` 在 `plan_backtests(signal=...)` 中参与确定回测标识，而
    # `signals.py` 对多空策略会将 `eff_k` 的上限设为 `n_assets // 2`。
    #
    # 测试使用各案例研究自己声明的资产池，因为分歧正是在这些资产池中
    # 实际出现的：crypto_perps_funding 声明了 19 个资产，k 的取值包含 10，
    # 因此多空策略的上限 9 将 10 排除在入场方案之外，而 k 值列表却保留了
    # 这个值。
    """`get_top_k_values_for` and `get_entry_schemes_for` synthesize one grid.

    They read the same `backtest.sweep.top_k_grid` and are used by the same
    notebooks - one to size the sweep, the other to build the schemes it runs. When
    they disagree the sweep registers a `top_k` the engine does not run, because
    `top_k` is identity-bearing through `plan_backtests(signal=...)` while
    `signals.py` clamps `eff_k` to `n_assets // 2` on a long-short strategy.

    Measured at each case study's own declared universe, which is where the
    disagreement was live: crypto_perps_funding declares 19 assets and a k of 10, so
    the long-short ceiling of 9 excluded it from the schemes while the k values kept
    it.
    """
    setup = yaml.safe_load((CASE_STUDIES_DIR / case_study / "config" / "setup.yaml").read_text())
    n_assets = (setup.get("universe") or {}).get("n_assets")
    if not isinstance(n_assets, int):
        pytest.skip(f"{case_study} declares no universe.n_assets")
    long_short = get_declared_long_short(case_study)

    for label, grid in (load_sweep(case_study).get("top_k_grid") or {}).items():
        schemes = get_entry_schemes_for(case_study, label, n_assets, long_short)
        # 使用 `dict.fromkeys` 而非 `set`：nasdaq100 会从 `signal_nasdaq100` 再追加一组
        # 选取前 k 个标的的方案，因此同一 k 值会出现多次。
        # 这里比较的是有哪些 k 值可选，而非每个 k 值
        # 对应多少个方案。
        from_schemes = list(
            dict.fromkeys(s["top_k"] for s in schemes if s["method"] == "equal_weight_top_k")
        )
        if not from_schemes:
            continue
        assert get_top_k_values_for(case_study, label, n_assets) == from_schemes, (
            f"{case_study}/{label}: grid {list(grid)} at n_assets={n_assets}, "
            f"long_short={long_short}"
        )


def test_a_long_short_k_above_half_the_universe_is_not_offered():
    # 中文说明
    # 在这个取值区间内，登记的回测标识与实际运行的配置不符。
    #
    # 对 19 个资产采用多空策略时，k=10 意味着要从 19 个标的中选出 10 个做多、10 个做空，
    # `signals.py` 无法实现这一配置，因此会将 k 限制为 9。正是因为这里允许选择 10，
    # 实际按 `top_k=9` 运行的回测才会登记为 `top_k=10`。
    """The interval that registers one identity and runs another.

    On 19 assets long-short, k=10 takes 10 long and 10 short out of 19 names, which
    `signals.py` cannot realize; it clamps to 9. Offering 10 here is what let a
    backtest register under `top_k=10` having run `top_k=9`.
    """
    assert get_top_k_values_for("crypto_perps_funding", "fwd_ret_8h", 19) == [3, 5]
    # 仅做多时，同一资产池可以容纳全部三个取值，因为上限就是整个资产池的规模。
    assert get_top_k_values_for("crypto_perps_funding", "fwd_ret_8h", 19, long_short=False) == [
        3,
        5,
        10,
    ]


def test_the_ceiling_follows_the_selection_mode_not_the_account_permission():
    # 中文说明
    # 案例研究可以有做空权限，却不单独选取一组空头标的。
    #
    # `sp500_options` 设置了 `account.allow_short_selling`，因为它会卖出跨式期权组合，
    # 而其 `12_backtest` 传入 `long_short: False`，因为其状态空间是
    # `short_straddle_hedged`，只做单侧选择，无需为横截面选取的空头标的
    # 将上限减半。如果默认按账户权限判断，就会剔除
    # 原本完全可以运行的持仓集中度设置。
    """A case study may be allowed to short without selecting a short sleeve.

    `sp500_options` sets `account.allow_short_selling` because it sells straddles, and
    its `12_backtest` passes `long_short: False` because the state space is
    `short_straddle_hedged` - one-sided, with no cross-sectional short sleeve to halve
    the ceiling for. Defaulting off the account permission would drop concentrations
    that run perfectly well.
    """
    assert get_declared_long_short("crypto_perps_funding") is True
    assert get_declared_long_short("sp500_options") is False
    assert get_declared_long_short("etfs") is False
    # 在 30 个资产中仅选多头标的，声明的网格取值全部保留。如果按账户
    # 权限判断，上限将为 15，k=20 就会被剔除。因此这条断言能够区分
    # 两种判断依据，而不仅是在两者结果相同时通过。
    assert get_top_k_values_for("sp500_options", "ret_to_expiry", 30) == [5, 10, 20]
    # etfs 仅做多，因此上限就是整个资产池的规模：有 30 个资产时，声明的网格取值
    # 全部保留，而多空策略的上限为 15，会剔除 20。
    assert get_top_k_values_for("etfs", "fwd_ret_21d", 30) == [5, 10, 20]


class TestSignalNasdaq100EqWTopKCeiling:
    # 中文说明
    # `eq_w_topk` 分支必须与持仓集中度网格采用相同的上限。
    #
    # 它根据自身的 `direction` 维度设置 `long_short`，不采用案例研究
    # 声明的模式。因此，这是另一处独立的入口，可能允许选取
    # `(n_assets // 2, n_assets)` 区间内的 `k` 值：方案登记为 `ewtopk_ls_k<k>`，
    # 实际执行时却将 k 限制在资产数的一半。
    """The `eq_w_topk` branch needs the same ceiling as the concentration grid.

    It sets `long_short` from its own `direction` axis rather than the case
    study's declared mode, so it is a second, independent place where a `k` in
    `(n_assets // 2, n_assets)` can be offered - registering as `ewtopk_ls_k<k>`
    while executing at the clamped half.
    """

    CS = "nasdaq100_microstructure"
    LABEL = "fwd_ret_15m"

    def _eq_w_topk(self, n_assets):
        schemes = get_signal_nasdaq100_schemes_for(self.CS, self.LABEL, n_assets)
        return [s for s in schemes if s["method"] == "equal_weight_top_k"]

    def test_long_short_schemes_stop_at_half_the_panel(self):
        offered = [s["top_k"] for s in self._eq_w_topk(12) if s["long_short"]]
        assert offered == [5], (
            "a long-short eq_w_topk scheme above half the panel executes with "
            f"fewer names than it registers under; got {offered}"
        )

    def test_long_only_schemes_keep_k_up_to_the_panel(self):
        offered = [s["top_k"] for s in self._eq_w_topk(12) if not s["long_short"]]
        assert offered == [5, 10]

    def test_every_long_short_scheme_is_fillable_at_production_width(self):
        for s in self._eq_w_topk(100):
            if s["long_short"]:
                assert 2 * s["top_k"] <= 100
