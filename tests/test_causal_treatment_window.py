# 中文说明
# 配置中的每个处理变量都必须能解析出其构造窗口。
#
# 如果安慰剂检验使用的置换块短于处理变量自身的构造窗口，分块置换就会破坏反驳检验本应保留的序列依赖性。所得 p 值看似给出了反驳检验的结果，实际上并未构成有效的反驳检验。因此，`resolve_causal_request` 用 `max(label_buffer, treatment_window)` 确定块长；如果没有声明窗口，规范运行就会拒绝继续。
#
# 特征注册表只能为以后缀为键的特征族确定窗口，而九个处理变量中有八个不属于这类特征族：`carry_pct`、`skip_recent_6_1`、`mom_skip_recent`、`r12_2`、`past_ret_12m_skip`、`vrp_21d`、`ivrv_spread` 和 `signed_vol_share`。因此，配置会在处理变量旁边通过 `causal.treatment_window` 显式声明该变量的构造窗口。只有 crypto_perps_funding 仍通过特征注册表解析窗口。
#
# 这项测试只读取配置，无须使用数据，在任何环境中都能运行。tests/test_causal_adapter.py 则通过实际解析请求来测试拒绝运行的行为。
"""Every configured treatment must resolve to a construction window.

A placebo that permutes in blocks shorter than the treatment's own construction window
destroys the serial dependence the refutation exists to preserve, and the p-value it
produces reads like a refutation without being one. `resolve_causal_request` therefore
sizes the block by `max(label_buffer, treatment_window)` and a canonical run refuses when
the window is undeclared.

The feature register can only answer for a family that is suffix-keyed, and eight of the
nine treatments are not: `carry_pct`, `skip_recent_6_1`, `mom_skip_recent`, `r12_2`,
`past_ret_12m_skip`, `vrp_21d`, `ivrv_spread` and `signed_vol_share`. That is why the
window is declared explicitly under `causal.treatment_window`, beside the treatment it
describes. Only crypto_perps_funding still resolves through the register.

This reads configuration and nothing else, so it costs no data and runs everywhere. The
refusal itself is exercised against a real resolve in tests/test_causal_adapter.py.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from case_studies.utils.causal import _treatment_persistence_steps

REPO = Path(__file__).resolve().parent.parent
SETUPS = sorted(REPO.glob("case_studies/*/config/setup.yaml"))


def _configured() -> list[tuple[str, dict]]:
    out = []
    for path in SETUPS:
        setup = yaml.safe_load(path.read_text()) or {}
        if (setup.get("causal") or {}).get("treatment"):
            out.append((path.parent.parent.name, setup))
    return out


CONFIGURED = _configured()


def test_every_case_study_configures_a_causal_treatment() -> None:
    # 中文说明
    # 九个案例研究各有一个因果分析阶段，因此参数化测试应覆盖全部九个案例。
    #
    # 没有这项断言，如果某个 setup.yaml 丢失了 `causal` 配置块，对应的案例就会悄悄退出下方检查的范围，测试也不会因此失败。
    """Nine case studies, nine causal stages - so nine is what the parametrization covers.

    Without this a setup.yaml that lost its `causal` block would silently drop out of the
    check below rather than fail it.
    """
    assert len(CONFIGURED) == 9, [name for name, _ in CONFIGURED]


@pytest.mark.parametrize("case_study,setup", CONFIGURED, ids=[n for n, _ in CONFIGURED])
def test_treatment_window_resolves(case_study: str, setup: dict) -> None:
    treatment = setup["causal"]["treatment"]
    steps = _treatment_persistence_steps(setup, treatment)
    assert steps is not None, (
        f"{case_study} declares treatment {treatment!r} and no construction window for it, so "
        "its placebo block would span the label buffer alone. Declare `causal.treatment_window` "
        "as the number of bars the treatment's own construction spans, derived from the code "
        "that builds the column - not from the name."
    )
    assert steps >= 1
