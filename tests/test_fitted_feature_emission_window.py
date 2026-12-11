# 中文说明
# 对配置中的任何标签，任何一折的拟合特征都不得延伸到留出集。
#
# `04_model_based_features` 在每一折分别拟合 HMM、分数阶差分和 GARCH 的参数，
# 并在截至 `emit_end` 的窗口内输出相应的估计值。这个窗口不限于主标签的
# 验证窗口，而是延伸至**所有**已配置标签中最晚的 `val_end`，
# 这样，采用较短预测期标签变体的模型就能在自己的整个验证窗口内获得特征，
# 不会在窗口结束前就失去特征输入。
#
# 该笔记本检查了其中一部分边界条件：`train_end <= holdout_start` 确保参数估计不使用
# 留出集中的交易日，`sessions_between(val_end, holdout_start) >= horizon` 确保
# 最后一个验证收益率在留出集开始前就已确定。但是，第二项检查只针对
# 主标签的各折，而特征输出窗口还会因标签变体而延长。因此，如果某个变体的
# 验证窗口比主标签结束得晚，它就会推迟 `emit_end`，却没有任何检查
# 将这一结果与留出集的起点比较。
#
# 撰写本测试时，在 etfs 上测得 `fwd_ret_21d` 截至 2023-11-29，`fwd_ret_5d` 截至
# 2023-12-21。因此，该变体将输出窗口延长了 22 天，距离留出集的起始日期
# 2024-01-01 还剩 11 天。窗口没有越界，但余量只有这么多，此前也没有任何检查监测它。
#
# 这里特意采用独立测试，而没有在笔记本中再加一条断言。不能为了添加断言而重新执行 `04_model_based_features`：
# 每次训练都通过整个文件的 sha256 哈希值锁定 `model_based.parquet`，
# 因此重新运行笔记本会改变每次训练的标识，以及依赖这些训练的每次回测的基础。
# 这项性质由声明的配置决定，因此只需检查配置，无需执行任何计算。
"""No fitted-feature fold may reach into the holdout, on any configured label.

`04_model_based_features` fits HMM, fractional-differencing and GARCH parameters per fold and
emits their estimates across a window running to `emit_end`. That window is not the primary
label's validation window: it is widened to the latest `val_end` among **every** configured
label, so a model on a shorter-horizon variant finds features for the whole of its own
validation window rather than stopping short of it.

The notebook checks the near side of that - `train_end <= holdout_start`, so no parameter is
estimated from a sealed session, and `sessions_between(val_end, holdout_start) >= horizon`, so
the last validation return resolves before the seal. But the second check runs over the
PRIMARY label's folds only, while the emission window is widened by the variants. A variant
whose validation window ends later than the primary's therefore widens `emit_end` with nothing
comparing the result against the holdout.

Measured on etfs when this was written: `fwd_ret_21d` ends 2023-11-29 and `fwd_ret_5d` ends
2023-12-21, so the variant widens the emission window by 22 days and leaves 11 before the
holdout opens on 2024-01-01. Clear, but only by that margin, and nothing was watching it.

This is deliberately a test and not another notebook assertion. `04_model_based_features`
cannot be re-executed to add one: every training run pins `model_based.parquet` by whole-file
sha256, so re-running it moves every training identity and every backtest underneath. The
property is a fact about the declared configuration, so it can be checked from the
configuration without executing anything.
"""

from __future__ import annotations

import datetime as dt

import pytest
import yaml

from case_studies.utils.cv_window import configured_labels, modeling_fold_boundaries
from utils.paths import REPO_ROOT


def _boundaries(case_study: str, label: str):
    # 中文说明
    # 返回各折的边界；如果该案例无法用日期表示边界，则返回 None。
    #
    # 日内案例的折边界包含日内时刻，
    # `modeling_fold_boundaries` 会拒绝截去时刻，以免悄然移动折边界。
    # 这种拒绝是正确的，也不属于本测试的范围，因此遇到这类标签时会跳过，
    # 不会判为失败。本测试检查的输出窗口是按交易日定义的。
    """Fold boundaries, or None when this case study cannot express them as dates.

    An intraday case study carries a time of day on its fold edges, and
    `modeling_fold_boundaries` refuses to truncate one rather than move the fold silently.
    That refusal is correct and it is not what this test is about, so such a label is skipped
    rather than failed - the emission window this guards is a daily-session property.
    """
    try:
        return modeling_fold_boundaries(case_study, label)
    except ValueError:
        return None


def _case_studies() -> list[str]:
    return sorted(p.parts[-3] for p in (REPO_ROOT / "case_studies").glob("*/config/setup.yaml"))


def _holdout_start(case_study: str) -> dt.date | None:
    setup = yaml.safe_load(
        (REPO_ROOT / "case_studies" / case_study / "config" / "setup.yaml").read_text()
    )
    raw = ((setup or {}).get("evaluation") or {}).get("holdout_start")
    if raw is None:
        return None
    return dt.date.fromisoformat(str(raw)[:10])


@pytest.mark.parametrize("case_study", _case_studies())
def test_no_configured_label_validates_into_the_holdout(case_study: str) -> None:
    # 中文说明
    # 配置中每个标签的各折都在留出集开始前结束。
    #
    # 这一要求适用于主标签以外的所有标签。输出窗口取所有标签中最晚的结束日期，因此，
    # 一旦某个变体越过留出集边界，拟合估计值也会随之进入留出集。这正是折划分约束
    # 要防止的数据泄漏，却可能通过该约束未检查的标签发生。
    """Every configured label's folds end before the holdout opens.

    Not just the primary one. The emission window takes the maximum over all of them, so a
    variant reaching past the seal would carry fitted estimates into it - the leak the fold
    contract exists to prevent, arriving through a label the contract does not check.
    """
    holdout_start = _holdout_start(case_study)
    if holdout_start is None:
        pytest.skip(f"{case_study} declares no evaluation.holdout_start")

    checked = 0
    for label in configured_labels(case_study):
        folds = _boundaries(case_study, label)
        if not folds:
            continue
        for split in folds:
            val_end = dt.date.fromisoformat(str(split["val_end"])[:10])
            assert val_end < holdout_start, (
                f"{case_study}/{label} fold {split['fold']} validates to {val_end}, on or after "
                f"the holdout opening {holdout_start}. The fitted-feature emission window is "
                f"the maximum val_end across every configured label, so this reaches into the "
                f"holdout even when the primary label does not."
            )
            checked += 1
    if not checked:
        pytest.skip(f"{case_study} declares no label with resolvable fold boundaries")


@pytest.mark.parametrize("case_study", _case_studies())
def test_the_widening_label_is_reported_not_assumed(case_study: str) -> None:
    # 中文说明
    # 验证窗口结束最晚的标签与留出集之间有一段可确定的正间隔。
    #
    # 这里的回归问题源于配置变更，而非代码变更，例如有人添加了标签或移动了窗口。
    # 因此，测试失败时必须指明究竟是哪个标签耗尽了这段间隔，不能只报告
    # 有标签耗尽了间隔。
    """The margin between the widest label and the holdout is positive and knowable.

    A regression here is a configuration change, not a code change - someone adds a label or
    moves a window - so the failure has to name which label consumed the margin rather than
    only that some did.
    """
    holdout_start = _holdout_start(case_study)
    if holdout_start is None:
        pytest.skip(f"{case_study} declares no evaluation.holdout_start")

    widest: tuple[str, dt.date] | None = None
    for label in configured_labels(case_study):
        folds = _boundaries(case_study, label)
        if not folds:
            continue
        end = max(dt.date.fromisoformat(str(s["val_end"])[:10]) for s in folds)
        if widest is None or end > widest[1]:
            widest = (label, end)
    if widest is None:
        pytest.skip(f"{case_study} declares no label with resolvable fold boundaries")

    label, end = widest
    assert end < holdout_start, (
        f"{case_study}: {label} is the widest configured label at {end}, which is not before "
        f"the holdout opening {holdout_start}"
    )
