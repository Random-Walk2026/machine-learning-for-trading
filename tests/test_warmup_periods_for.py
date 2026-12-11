# 中文说明
# 测试 ``case_studies.utils.backtest_loaders.warmup_periods_for`` 和 ``_calendar_days_per_period``。这两个辅助函数取代了硬编码的 ``warmup_periods=126`` 常量；此前该常量在 5 个案例的 16 处调用位置中重复出现。
#
# 这些测试完成了 roborev 清理工作的 P2.8 项（评审 #2510 / #2511）。
"""Tests for ``case_studies.utils.backtest_loaders.warmup_periods_for`` +
``_calendar_days_per_period`` — the helpers that replaced the hardcoded
``warmup_periods=126`` constant duplicated across 16 call-sites in 5 CSes.

These tests close P2.8 of the roborev cleanup (review #2510 / #2511).
"""

from __future__ import annotations

import yaml

from case_studies.utils.backtest_loaders import (
    _calendar_days_per_period,
    _load_case_setup_yaml,
    warmup_periods_for,
)

# 对每个案例，在 ``execution.allocator_lookback`` 和各轮扫描中为配置方法覆盖设置的 ``vol_window``、``lookback`` 之间取最大值，就是预期的预热期。这里的预期值以当前 setup.yaml 中的设置为准。如果某个案例调整了配置方法的回看期，也要更新此处的预期结果。
_EXPECTED_WARMUP: dict[str, int] = {
    "etfs": 63,
    "crypto_perps_funding": 240,
    "nasdaq100_microstructure": 520,
    "us_equities_panel": 126,  # mvo_ledoit_wolf 的 lookback=126，大于 allocator_lookback=63
    "us_firm_characteristics": 12,
    "fx_pairs": 63,
    "cme_futures": 63,
    "sp500_options": 63,
    "sp500_equity_option_analytics": 126,  # mvo_ledoit_wolf 的回看期为 lookback=126
}


def test_warmup_periods_for_matches_setup_yaml() -> None:
    for cs, expected in _EXPECTED_WARMUP.items():
        actual = warmup_periods_for(cs)
        assert actual == expected, (
            f"warmup_periods_for({cs}) = {actual}, expected {expected} "
            f"(max of execution.allocator_lookback + sweep allocator overrides)"
        )


def test_warmup_periods_for_unknown_returns_zero(tmp_path) -> None:
    # 没有 setup.yaml 时默认取 0（随后， load_backtest_prices_for 内部针对无界情况的回退逻辑会跳过前置天数的计算）。
    assert warmup_periods_for("__nonexistent_cs__") == 0


def test_warmup_periods_for_picks_max_over_overrides(tmp_path, monkeypatch) -> None:
    # 中文说明
    # 如果某个配置方法单独指定的回看期超过 allocator_lookback，辅助函数就必须返回较大的覆盖值。
    """When a per-allocator override exceeds allocator_lookback, the helper
    must surface the override rather than the CS-level default."""
    fake_setup = {
        "execution": {"allocator_lookback": 50},
        "backtest": {
            "sweep": {
                "allocators": [
                    {"name": "equal_weight"},
                    {"name": "iv", "vol_window": 200},
                    {"name": "mvo_lw", "lookback": 100},
                ]
            }
        },
    }
    cs_dir = tmp_path / "fake_cs" / "config"
    cs_dir.mkdir(parents=True)
    (cs_dir / "setup.yaml").write_text(yaml.safe_dump(fake_setup))

    # 清空缓存，让这项合成案例重新读取配置。
    _load_case_setup_yaml.cache_clear()

    from case_studies.utils.backtest_loaders import warmup_periods_for as wpf
    from utils.paths import get_case_study_dir as orig_get_dir

    def fake_get_dir(cs: str):
        if cs == "fake_cs":
            return tmp_path / "fake_cs"
        return orig_get_dir(cs)

    monkeypatch.setattr("case_studies.utils.backtest_loaders.get_case_study_dir", fake_get_dir)
    _load_case_setup_yaml.cache_clear()
    assert wpf("fake_cs") == 200


def test_calendar_days_per_period_cadence_aware() -> None:
    # 纽约证券交易所日频数据按 1.5× 换算，为周末和节假日留出余量。
    assert abs(_calendar_days_per_period("fx_pairs") - 1.5) < 1e-9
    assert abs(_calendar_days_per_period("us_equities_panel") - 1.5) < 1e-9
    # 周频：每根行情柱对应 7 个日历日。
    assert abs(_calendar_days_per_period("cme_futures") - 7.0) < 1e-9
    assert abs(_calendar_days_per_period("sp500_equity_option_analytics") - 7.0) < 1e-9
    # 8 小时频率：每根行情柱约对应 0.333 天（每个 24h 日有 3 根行情柱）。
    assert abs(_calendar_days_per_period("crypto_perps_funding") - 1.0 / 3.0) < 1e-9
    # 15 分钟频率：每根行情柱约对应 0.054 天（1/26 个交易日 × 1.4 的日历缓冲系数）。
    assert _calendar_days_per_period("nasdaq100_microstructure") < 0.1
    # 月频：每根行情柱约对应 31 个日历日。
    assert abs(_calendar_days_per_period("us_firm_characteristics") - 31.0) < 1e-9


def test_calendar_days_per_period_default_for_unknown_cs() -> None:
    # 如果不存在 setup.yaml，或者对照表中没有找到相应的频率标记，就退回到日频的 1.5× 经验换算。
    assert _calendar_days_per_period("__nonexistent_cs__") == 1.5
