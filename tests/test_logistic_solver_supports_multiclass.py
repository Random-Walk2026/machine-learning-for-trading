# 中文说明
# 所有共享逻辑回归预设都不得将求解器固定为 `liblinear`，因为这些标签有多个类别。
#
# 四个案例使用 `logistic_l1_*` 预设进行拟合，其方向标签有三个
# 取值 (-1, 0, 1)，而非两个。在 scikit-learn 1.8 中，对多分类使用 `liblinear` 会直接
# 报错，而 #740 已将本仓库支持的最低版本提高到 1.7，因此再过一个版本，
# 这项弃用就会导致四个案例全部无法运行。
#
# 第二个原因是速度，实际耗时的也正是这一点。`liblinear` 使用单线程坐标下降法，
# 在这组数据上的耗时大致按 N^1.4 增长。在
# nasdaq100_microstructure 的 `fwd_dir_15m` 面板上实测，使用 L1 惩罚且 C=100 时，400k 行耗时 144.4 s，
# 1.2M 行耗时 716.9 s，而 `saga` 在 `tol=1e-2` 时分别耗时 11.0 s 和 44.8 s。据此推算，
# 在完整的 16.9M 行数据上，两者每种配置分别约需八小时和二十分钟。
# `06_linear` 实际运行了 7h23m 才被强制终止，当时尚未完成的
# 恰好就是这两种配置。
#
# 本测试明确排除 `OneVsRestClassifier(liblinear)` 这一修复方案。它能消除弃用警告，
# 并完全保留原来的目标函数，因为 liblinear 的多分类本来就采用一对其余策略，
# 所以八小时的耗时也保留了下来。
"""No shared logistic preset may pin `liblinear`, because these labels are multiclass.

Four case studies fit the `logistic_l1_*` presets, and their direction labels take three
values (-1, 0, 1) rather than two. scikit-learn 1.8 makes multiclass `liblinear` a hard
error, and #740 already moved this repo's floor to 1.7, so the deprecation is one release
away from breaking every one of them.

Speed is the second reason and it is the one that was actually costing time. `liblinear` is
single-threaded coordinate descent scaling about N^1.4 on this data. Measured on
nasdaq100_microstructure's `fwd_dir_15m` panel, L1 at C=100: 144.4 s at 400k rows and 716.9 s
at 1.2M, against 11.0 s and 44.8 s for `saga` at `tol=1e-2`. That extrapolates to roughly
eight hours per configuration at the full 16.9M rows against about twenty minutes - and
`06_linear` did run 7h23m before being killed with exactly these two configurations
unfinished.

`OneVsRestClassifier(liblinear)` is the fix this test is written to refuse. It silences the
deprecation while preserving the objective exactly, because liblinear multiclass already is
one-vs-rest - so it keeps the eight hours.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

PRESETS = Path(__file__).resolve().parents[1] / "case_studies" / "config" / "logistic"
# 根据惩罚项何时开始起约束作用，将容差分为两档，两档都经过实测。
#
# 弱惩罚 (C >= 1)：saga 只有采用比坐标下降法更宽松的容差才能收敛。
# 容差为 1e-4 和 1e-3 时，它在试过的每种数据规模下都达到迭代上限。容差为 1e-2 时，
# 它经过 22 至 29 次迭代即可收敛，与 liblinear 在 1e-4 下所需的迭代次数相当。
#
# 强惩罚 (C <= 0.1)：容差为 1e-2 时能够收敛，但一些系数会停在零附近，
# 没有精确归零，而 `coef_ != 0` 会将它们计为非零系数。在 C=0.01 时，恰好为零的系数有 24 个，
# 绝对值小于 1e-8 的有 52 个，而 liblinear 的两项计数均为 40。在容差为 1e-3 时，两项计数一致，
# 且在每个实测的 C 值下，saga 的解都比 liblinear 更稀疏。这次参数扫描之所以考察较小的 C 值，
# 就是为了展示稀疏性，因此在这一端采用更严格的容差。
LOOSE_TOL = 0.01
TIGHT_TOL = 0.001
# 在这个 C 值处，惩罚的约束开始强到足以让系数停在零附近的问题产生影响。
TIGHT_TOL_MAX_C = 0.1


def _c_of(preset: Path) -> float:
    return float(yaml.safe_load(preset.read_text())["params"]["C"])


def _presets() -> list[Path]:
    return sorted(PRESETS.glob("logistic_l1_*.yaml"))


def test_the_l1_presets_are_present() -> None:
    # 中文说明
    # 如果文件通配模式没有匹配到任何文件，针对匹配结果的检查会直接通过，实际什么也没检查。
    """A guard over an empty glob passes without checking anything."""
    assert len(_presets()) >= 6, f"expected the six shared L1 presets, found {_presets()}"


@pytest.mark.parametrize("preset", _presets(), ids=lambda p: p.stem)
def test_no_l1_preset_pins_liblinear(preset: Path) -> None:
    params = yaml.safe_load(preset.read_text())["params"]
    assert params["solver"] != "liblinear", (
        f"{preset.name} pins liblinear, which scikit-learn 1.8 refuses for the three-class "
        "direction labels these presets are fitted on, and which does not finish on a "
        "16.9M-row panel. Use saga."
    )
    assert params["solver"] == "saga", (
        f"{preset.name} uses {params['solver']!r}. saga is the solver scikit-learn "
        "recommends for large-n L1 and the only one measured to converge here."
    )


@pytest.mark.parametrize("preset", _presets(), ids=lambda p: p.stem)
def test_each_l1_preset_sets_the_tolerance_saga_needs(preset: Path) -> None:
    # 中文说明
    # 若保留默认容差 1e-4，saga 在试过的任何迭代上限内都无法收敛。
    """Left at the 1e-4 default, saga does not converge within any iteration cap tried."""
    params = yaml.safe_load(preset.read_text())["params"]
    expected = TIGHT_TOL if _c_of(preset) <= TIGHT_TOL_MAX_C else LOOSE_TOL
    assert params.get("tol") == expected, (
        f"{preset.name} sets tol={params.get('tol')}, expected {expected}. At C<=0.1 the "
        "penalty binds and 1e-2 strands coefficients near zero rather than at zero, which "
        "blunts the sparsity the sweep exists to show; at C>=1 saga does not converge at "
        "any tolerance tighter than 1e-2."
    )
    assert params.get("max_iter", 0) >= 200, (
        f"{preset.name} caps iterations below the 22-29 saga needed plus headroom"
    )
