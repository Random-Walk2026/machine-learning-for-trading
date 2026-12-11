# 中文说明
# SDF 检查点计划及其两套编号方式的约定。
#
# 预设字段 `checkpoint_epochs` 使用相对于条件训练阶段的轮次编号：模型配置
# 只根据 `n_epochs_cond` 对其进行校验。运行时发布的检查点标签使用全局编号：
# 即 `n_epochs_unc` 加上条件训练阶段的轮次。全部预设原先都按
# 全局编号编写，正式流程会拒绝这些预设，预览流程却能通过，因为
# `resolve_checkpoint_epochs` 会悄然丢弃暴露编号不一致的条目。
"""Contracts for the SDF checkpoint schedule and the two numbering schemes around it.

The preset field `checkpoint_epochs` is CONDITIONAL-RELATIVE: the model config validates
it against `n_epochs_cond` alone. The checkpoint labels the run publishes are GLOBAL:
`n_epochs_unc` plus the conditional epoch. Every preset in the corpus was written in the
global scheme, and the canonical path refused it while the preview path passed because
`resolve_checkpoint_epochs` silently dropped the entry that exposed the mismatch.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from case_studies.utils.latent_factors.common import resolve_checkpoint_epochs

REPO = Path(__file__).resolve().parents[1]
SHARED_PRESET = REPO / "case_studies" / "config" / "sdf" / "sdf.yaml"
CASE_STUDIES = (
    "cme_futures",
    "etfs",
    "sp500_equity_option_analytics",
    "us_equities_panel",
    "us_firm_characteristics",
)


def _shared_defaults() -> dict:
    return yaml.safe_load(SHARED_PRESET.read_text())


def _case_study_preset(case_study: str) -> dict:
    document = yaml.safe_load(
        (REPO / "case_studies" / case_study / "config" / "setup.yaml").read_text()
    )
    block = document["modeling"]["latent_factors"]["model_kwargs"]["sdf"]
    return {**_shared_defaults(), **block}


def _presets() -> list[tuple[str, dict]]:
    return [("config/sdf/sdf.yaml", _shared_defaults())] + [
        (case_study, _case_study_preset(case_study)) for case_study in CASE_STUDIES
    ]


def _published_labels(preset: dict) -> list[int]:
    # 中文说明
    # 复现 `_resolve_latent_checkpoints` 在 SDF 分支中的行为。
    """Reproduce `_resolve_latent_checkpoints` for the SDF branch."""
    unc = int(preset["n_epochs_unc"])
    cond = int(preset["n_epochs_cond"])
    physical = resolve_checkpoint_epochs(
        max(unc, cond),
        checkpoint_interval=None,
        checkpoint_epochs=[int(epoch) for epoch in preset["checkpoint_epochs"]],
    )
    labels = {epoch for epoch in physical if epoch <= unc}
    labels |= {unc + epoch for epoch in physical if epoch <= cond}
    return sorted(labels)


@pytest.mark.parametrize(
    "name,preset", _presets(), ids=lambda value: value if isinstance(value, str) else ""
)
def test_every_sdf_preset_is_within_its_conditional_budget(name: str, preset: dict) -> None:
    # 中文说明
    # 正式流程将原始预设传给模型配置，由模型配置根据
    # `n_epochs_cond` 进行校验。超出这一轮次上限的预设在审查时可以通过，却会在生产环境中失败。
    """The canonical path hands the raw preset to the model config, which validates it
    against `n_epochs_cond`. A preset above that budget fails production, not review."""
    cond = int(preset["n_epochs_cond"])
    declared = [int(epoch) for epoch in preset["checkpoint_epochs"]]
    assert max(declared) <= cond, f"{name}: {max(declared)} exceeds n_epochs_cond {cond}"


@pytest.mark.parametrize(
    "name,preset", _presets(), ids=lambda value: value if isinstance(value, str) else ""
)
def test_every_sdf_preset_declares_exactly_the_schedule_that_runs(name: str, preset: dict) -> None:
    # 中文说明
    # 声明的轮次列表必须与解析得到的实际轮次列表相同。
    #
    # 仅对发布的标签作断言行不通，其中的陷阱值得指出：
    # `include_final` 会追加 `max_epoch`，因此 `[256,512,768]`、
    # `[256,512,768,1024]` 和 `[256,512,768,1024,1280]` 发布的标签都一样。
    # 从检查点计划中看不出预设被截短了，但训练标识仍会改变，
    # 因为写入训练规格的是声明的列表。
    """The declared list must equal the resolved physical list.

    Asserting on the published labels instead does not work, and the reason is the trap
    worth naming: `include_final` appends `max_epoch`, so `[256,512,768]`,
    `[256,512,768,1024]` and `[256,512,768,1024,1280]` all publish the same labels. A
    truncated preset is invisible in the schedule and still moves the training identity,
    because the declared list is what enters the spec.
    """
    unc = int(preset["n_epochs_unc"])
    cond = int(preset["n_epochs_cond"])
    declared = [int(epoch) for epoch in preset["checkpoint_epochs"]]
    physical = resolve_checkpoint_epochs(
        max(unc, cond), checkpoint_interval=None, checkpoint_epochs=declared
    )
    assert declared == physical, name


@pytest.mark.parametrize(
    "name,preset", _presets(), ids=lambda value: value if isinstance(value, str) else ""
)
def test_every_sdf_preset_publishes_the_full_conditional_horizon(name: str, preset: dict) -> None:
    # 中文说明
    # 最后发布的标签是条件训练阶段结束时的全局轮次编号。
    # 重新编号时必须保留这一性质。
    """The final published label is the end of the conditional stage in global numbering.
    This is the property the renumbering had to preserve."""
    unc = int(preset["n_epochs_unc"])
    cond = int(preset["n_epochs_cond"])
    assert _published_labels(preset)[-1] == unc + cond, name


def test_out_of_range_checkpoint_is_refused_not_dropped() -> None:
    # 中文说明
    # 正是因为越界条目被悄然滤掉，采用全局编号的预设才通过了审查。
    """Filtering silently is what let a globally numbered preset survive review."""
    with pytest.raises(ValueError, match=r"must be within 1\.\.1024"):
        resolve_checkpoint_epochs(
            1024, checkpoint_interval=None, checkpoint_epochs=[256, 512, 768, 1024, 1280]
        )


def test_in_range_checkpoints_resolve_unchanged() -> None:
    assert resolve_checkpoint_epochs(
        1024, checkpoint_interval=None, checkpoint_epochs=[256, 512, 768, 1024]
    ) == [256, 512, 768, 1024]


def test_beta_schedule_is_a_separate_budget_and_is_left_alone() -> None:
    # 中文说明
    # `beta_checkpoint_epochs` 按 `beta_n_epochs` 校验，而非按 `n_epochs_cond` 校验，
    # 其最大轮次已经恰好达到自身的上限。它与 `n_epochs_unc` 的取值同为 256，
    # 只是数值上的巧合，重新编号反而会使其失效。
    """`beta_checkpoint_epochs` validates against `beta_n_epochs`, not `n_epochs_cond`,
    and is already exactly at its budget. The 256 it shares with `n_epochs_unc` is a
    coincidence of value; renumbering it would break it."""
    for name, preset in _presets():
        beta_total = int(preset["beta_n_epochs"])
        beta_epochs = [int(epoch) for epoch in preset["beta_checkpoint_epochs"]]
        assert max(beta_epochs) == beta_total, name
        assert (
            resolve_checkpoint_epochs(
                beta_total, checkpoint_interval=None, checkpoint_epochs=beta_epochs
            )
            == beta_epochs
        ), name
