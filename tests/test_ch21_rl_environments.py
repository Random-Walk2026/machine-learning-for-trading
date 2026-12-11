# 中文说明
# 第 21 章强化学习（RL）环境模块的单元测试。
#
# 这些模块过去没有提交到仓库，读者得到的版本因而导入失败。恢复文件后的审查发现六项缺陷，这里逐项用测试固定预期行为。
"""Unit tests for the Chapter 21 RL environment modules.

These modules shipped to readers as broken imports (they were never committed),
and review of the restored files found six defects. Each is pinned here.
"""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "21_rl_execution_hedging"))

from crypto_execution_env import CryptoExecutionEnv  # noqa: E402
from market_making_env import (  # noqa: E402
    MarketMakingDynamics,
    MarketMakingEnv,
    decode_action,
    generate_garch_market_data,
)

DYNAMICS = MarketMakingDynamics(
    garch_omega=1e-6,
    garch_alpha=0.3,
    garch_beta=0.6,
    unconditional_vol=0.01,
    skew_levels=(-1.0, 0.0, 1.0),
    spread_multipliers=(0.5, 1.0, 2.0),
)


def market_data(n: int = 200, volume: float = 1.0) -> pl.DataFrame:
    base = dt.datetime(2024, 1, 1)
    return pl.DataFrame(
        {
            "symbol": ["BTCUSDT"] * n,
            "timestamp": [base + dt.timedelta(hours=i) for i in range(n)],
            "open": np.linspace(100.0, 110.0, n),
            "observed_volume": np.full(n, volume),
            "avg_volume_24h": np.full(n, volume),
            "volatility_24h": np.full(n, 0.02),
            "premium_index_close": np.zeros(n),
            "hour": np.arange(n) % 24,
            "hours_to_funding": np.arange(n) % 8,
        }
    )


def test_volatility_series_is_conditional_not_realized() -> None:
    # 中文说明
    # 智能体在 t 观察到的波动率不能包含将价格推至 t+1 的冲击。过去追加更新后的 GARCH 方差会泄露这次冲击。
    """The volatility the agent observes at t must not embed the shock that
    moves the price to t+1. Appending the post-update GARCH variance did."""
    prices, vols, _ = generate_garch_market_data(500, np.random.default_rng(0), DYNAMICS)
    # 第一个条目是给定初值的条件波动率，此时尚未抽取任何冲击。
    assert np.isclose(vols[0], DYNAMICS.unconditional_vol)
    # 独立复现递推，逐一检查每个值是否为计入该步收益*以前*的方差。
    rng = np.random.default_rng(0)
    variance = DYNAMICS.unconditional_vol**2
    for i in range(len(vols)):
        assert np.isclose(vols[i], np.sqrt(variance)), f"vol[{i}] is not the conditional vol"
        shock = np.clip(rng.standard_normal(), -5, 5)
        return_t = np.clip(np.sqrt(variance) * shock, -0.1, 0.1)
        variance = np.clip(
            DYNAMICS.garch_omega
            + DYNAMICS.garch_alpha * return_t**2
            + DYNAMICS.garch_beta * variance,
            1e-10,
            0.01,
        )
        rng.uniform(-1, 1)  # 抽取不平衡量，保持随机数流对齐。
    assert len(prices) == len(vols) + 1


# 采用 +1 的报价偏斜并配以最宽的价差，可逐步积累多头头寸并持有至回合结束，使终点强制平仓确实产生成本。若随机抽取动作，既没有固定种子（`reset` 不会为 `action_space.sample()` 设置种子），又容易恰好空仓结束；届时平仓不会调整任何数值，即使旧实现也可能通过下面的断言。
LONG_AT_EXPIRY = 8


def test_terminal_row_reward_matches_the_returned_reward() -> None:
    # 中文说明
    # 最后一个历史行曾只为终端平仓更新了 `wealth`，却让 `reward` 保留清算前的值，导致历史记录与智能体实际收到的那次状态转移矛盾。
    """The final history row had `wealth` updated for terminal liquidation but
    `reward` left at its pre-liquidation value, so the row disagreed with the
    transition the agent was actually given."""
    env = MarketMakingEnv(episode_length=40, inventory_limit=10, dynamics=DYNAMICS, seed=7)
    env.reset(seed=7)
    rewards = []
    while True:
        _, reward, terminated, _, info = env.step(LONG_AT_EXPIRY)
        rewards.append(reward)
        if terminated:
            break

    final = env.history[-1]
    # 强制平仓使奖励恰好变化 -liquidation_cost。只有成本非零，下面的相等断言才真正能区分新旧实现。
    assert final["terminal_inventory"] != 0
    assert final["liquidation_cost"] > 0
    assert final["reward"] == pytest.approx(rewards[-1])
    assert final["wealth"] == pytest.approx(info["wealth"])
    # 所有非终端行原先已经一致；这里验证它们继续保持一致。
    assert all(
        row["reward"] == pytest.approx(r) for row, r in zip(env.history, rewards, strict=True)
    )


def test_quote_inventory_is_the_position_the_quote_responded_to() -> None:
    # 中文说明
    # `quote_offset_bps` 取决于报出双边价格时的库存，而该行的 `inventory` 却是成交后的头寸。若把两者配对绘图，就会把报价偏斜与迟了一笔成交的库存对应起来。图 21.7 曾经如此。
    """`quote_offset_bps` is a function of the inventory held when the quote was
    posted. The row's `inventory` is the post-fill position, so pairing the two
    plots the skew against an inventory one fill later -- what Figure 21.7 did."""
    env = MarketMakingEnv(episode_length=60, inventory_limit=10, dynamics=DYNAMICS, seed=11)
    env.reset(seed=11)
    while True:
        _, _, terminated, _, _ = env.step(LONG_AT_EXPIRY)
        if terminated:
            break

    # quote_inventory[t] 应等于上一行结束时持有的库存，开盘时为 0。这个递推关系使它确实代表成交前头寸。
    assert env.history[0]["quote_inventory"] == 0
    assert [h["quote_inventory"] for h in env.history[1:]] == [
        h["inventory"] for h in env.history[:-1]
    ]
    # 给定这个确定性动作所保持的固定偏斜，仅凭 quote_inventory 就能复现报价偏移量。库存每变化一股，偏移量就变化 vol / limit = 10 个基点。0.01 个基点的容差取决于 `quote_center - price` 的 float32 消去误差；一股库存产生的效应比该容差大三个数量级，因此仍能清楚地区分两个序列。
    skew_level, _ = decode_action(LONG_AT_EXPIRY, DYNAMICS)

    def offset_from(inventory: float, step: int) -> float:
        inv_norm = inventory / env.inventory_limit
        return float((skew_level * 0.25 - inv_norm) * env.volatilities[step]) * 10_000

    mismatched = 0
    for row in env.history:
        assert row["quote_offset_bps"] == pytest.approx(
            offset_from(row["quote_inventory"], row["step"]), abs=0.01
        )
        if row["quote_inventory"] != row["inventory"]:
            mismatched += 1
            assert row["quote_offset_bps"] != pytest.approx(
                offset_from(row["inventory"], row["step"]), abs=0.01
            )
    assert mismatched > 0, "the two series never diverge here, so this asserts nothing"


def test_impact_is_square_root_plus_linear() -> None:
    # 中文说明
    # 笔记本描述的是平方根项加线性项的模型，旧代码在线性项却使用了 participation_rate ** 2。
    """The notebook documents a square-root-plus-linear model; the code used
    participation_rate ** 2 for the linear term."""
    env = CryptoExecutionEnv(market_data(), total_shares=10.0, horizon=24, seed=0)
    market = env._get_market_state(env.start_idx)
    shares = 0.5
    price, _ = env._trade_metrics(market, shares)
    participation = shares / (market.volume + 1e-8)
    expected = env.impact_coefficient * (np.sqrt(participation) + participation)
    assert np.isclose(price, market.price * (1 - expected))


def test_history_describes_the_executed_trade() -> None:
    # 中文说明
    # reference_shares / max_trade_shares 必须使用成交前的值，不能在库存减少后重新计算。
    """reference_shares / max_trade_shares must be the pre-trade values, not
    recomputed after inventory was reduced."""
    env = CryptoExecutionEnv(market_data(), total_shares=50.0, horizon=24, seed=1)
    env.reset(seed=1)
    env.step(np.array([1.0], dtype=np.float32))
    row = env.execution_history[0]
    assert row["max_trade_shares"] >= row["shares_sold"], (
        "reported cap is below the size actually executed"
    )
    assert row["reference_shares"] > 0


def test_forced_liquidation_is_reachable_under_thin_liquidity() -> None:
    # 中文说明
    # 以前最后一步会绕过参与率上限，将持仓全部售出，导致强制平仓分支及笔记本在 04_crypto_execution_rl.py:291 的诊断均无法触发。
    """The final step used to bypass the participation cap and sell everything,
    making the forced-liquidation branch (and the notebook's diagnostic at
    04_crypto_execution_rl.py:291) unreachable."""
    env = CryptoExecutionEnv(
        market_data(volume=1.0), total_shares=500.0, horizon=24, max_participation_rate=0.10, seed=3
    )
    env.reset(seed=3)
    for _ in range(30):
        _, _, terminated, _, _ = env.step(np.array([1.0], dtype=np.float32))
        if terminated:
            break
    assert any(h.get("forced_liquidation", False) for h in env.execution_history)


def test_ample_liquidity_completes_without_forcing() -> None:
    env = CryptoExecutionEnv(
        market_data(volume=1.0), total_shares=1.0, horizon=24, max_participation_rate=0.10, seed=3
    )
    env.reset(seed=3)
    for _ in range(30):
        _, _, terminated, _, _ = env.step(np.array([1.0], dtype=np.float32))
        if terminated:
            break
    assert not any(h.get("forced_liquidation", False) for h in env.execution_history)


def test_history_records_one_row_per_bar_even_when_liquidation_is_forced() -> None:
    # 中文说明
    # 强制平仓在最后一根行情柱内执行，不会额外占用一个小时。
    #
    # 过去，系统会为强制平仓另加一行，标记为 ``step == horizon``，因此使用执行记录的代码都需要合并最后一根柱的两行记录。有两处没有合并：笔记本的“最后一步卖出占比”列只计入了强制卖出的余量，轨迹图则在 24 小时的执行期内画出了 25 小时的 PPO 轨迹，而基准策略的轨迹只有 24 小时。现在最后一根行情柱只对应一行，``shares_sold`` 记录该柱内合计卖出的股数，``forced_shares`` 单独记录其中因强制平仓而卖出的股数。
    """A forced liquidation happens against the final bar, not in an extra hour.

    It used to be appended as a second row carrying ``step == horizon``, so every
    consumer had to collapse the pair. Two did not: the notebook's "last step
    share" column read the involuntary remainder alone, and the trajectory figure
    plotted PPO over 25 hours of a 24-hour horizon while the baselines spanned
    24. The bar is now one row whose ``shares_sold`` is the whole bar and whose
    ``forced_shares`` isolates the involuntary part."""
    env = CryptoExecutionEnv(
        market_data(volume=1.0), total_shares=500.0, horizon=24, max_participation_rate=0.10, seed=3
    )
    env.reset(seed=3)
    for _ in range(30):
        _, _, terminated, _, _ = env.step(np.array([1.0], dtype=np.float32))
        if terminated:
            break

    steps = [int(h["step"]) for h in env.execution_history]
    assert steps == sorted(set(steps)), "a bar is recorded more than once"
    assert max(steps) <= env.horizon - 1, "history runs past the final bar"

    final_bar = env.execution_history[-1]
    assert final_bar["forced_liquidation"] is True
    assert 0 < float(final_bar["forced_shares"]) < float(final_bar["shares_sold"]), (
        "the bar must hold both the policy leg and the forced remainder"
    )
    assert float(final_bar["remaining"]) == 0.0
    assert sum(float(h["shares_sold"]) for h in env.execution_history) == pytest.approx(
        env.total_shares
    )
    assert env.remaining_shares == 0.0
    # 每一行具备相同的键，因此汇总评估表及由它生成的 Parquet 产物具有统一模式，不会在强制平仓行原来遗漏的字段上出现空值。
    assert {frozenset(h) for h in env.execution_history} == {frozenset(final_bar)}


def test_forced_remainder_is_not_charged_inventory_risk() -> None:
    # 中文说明
    # 风险项为延续到该柱结束之后的暴露定价。强制售出的余量在同一根柱内成交，不再承担这种风险。过去对它也计费，会使终端奖励受最后一笔订单在策略自主成交与强制平仓之间如何分配所影响。
    """Risk prices exposure carried past the bar; a forced remainder is sold into
    that same bar, so it carries none. Charging it made the terminal reward depend
    on how the final order split between the policy leg and the forced leg."""
    rewards, forced, bar_volume = {}, {}, {}
    for final_action in (0.0, 0.25, 0.5, 0.75, 1.0):
        env = CryptoExecutionEnv(
            market_data(volume=50.0),
            total_shares=100.0,
            horizon=4,
            impact_coefficient=0.05,
            max_participation_rate=1.0,
            risk_aversion=1e-2,
            seed=0,
        )
        env.reset(seed=0)
        terminated, total_reward = False, 0.0
        while not terminated:
            action = final_action if env.step_idx == env.horizon - 1 else 0.5
            _, reward, terminated, _, _ = env.step(np.array([action], dtype=np.float32))
            total_reward += reward
        final_bar = env.execution_history[-1]
        assert sum(h["shares_sold"] for h in env.execution_history) == pytest.approx(100.0)
        assert final_bar["risk_penalty"] == 0.0, "the liquidated remainder was charged risk"
        rewards[final_action] = total_reward
        forced[final_action] = final_bar["forced_shares"]
        bar_volume[final_action] = final_bar["shares_sold"]

    # 无论如何拆分，最终在最后一根柱清掉的总量都相同，变化的只有自主和强制交易的比例。奖励应满足的正是这种不变性。
    assert max(forced.values()) > 0 and min(forced.values()) == 0.0, (
        f"the split did not vary, so this asserts nothing: {forced}"
    )
    assert np.allclose(list(bar_volume.values()), next(iter(bar_volume.values())))
    values = list(rewards.values())
    assert np.allclose(values, values[0]), (
        f"splitting the terminal order changes total reward: {rewards}"
    )


def test_terminal_split_is_not_cheaper_than_one_trade() -> None:
    # 中文说明
    # 平方根冲击函数为凹函数。如果给强制平仓部分单独按其参与率计费，最终动作选得较小的策略就能人为获得更优执行效果，因此两部分都按合计参与率计算冲击。
    """Square-root impact is concave, so charging the forced-liquidation leg its
    own participation rate would make a low final action buy artificially good
    execution. Both legs are charged on the combined participation instead."""
    costs = []
    for final_action in (0.0, 0.25, 0.5, 0.75, 1.0):
        env = CryptoExecutionEnv(
            market_data(volume=50.0),
            total_shares=100.0,
            horizon=4,
            impact_coefficient=0.05,
            max_participation_rate=1.0,
            seed=0,
        )
        env.reset(seed=0)
        terminated = False
        while not terminated:
            action = final_action if env.step_idx == env.horizon - 1 else 0.5
            _, _, terminated, _, _ = env.step(np.array([action], dtype=np.float32))
        assert np.isclose(sum(h["shares_sold"] for h in env.execution_history), 100.0)
        costs.append(env.total_cost)
    assert np.allclose(costs, costs[0]), f"splitting the terminal order changes total cost: {costs}"


def test_reset_window_covers_the_last_valid_start() -> None:
    # 中文说明
    # 窗口上界的旧取值会漏掉最后两个原本有效的窗口。
    """The upper bound excluded the final two otherwise-valid windows."""
    env = CryptoExecutionEnv(market_data(n=24), total_shares=10.0, horizon=24, seed=0)
    assert env.start_idx == 0


def test_dataset_shorter_than_horizon_raises_clearly() -> None:
    with pytest.raises(ValueError, match="fewer than"):
        CryptoExecutionEnv(market_data(n=10), total_shares=10.0, horizon=24, seed=0)
