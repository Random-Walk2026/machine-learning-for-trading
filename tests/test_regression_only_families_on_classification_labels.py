# 中文说明
# 如果模型族的运行器拒绝接受分类目标，就不能在分类标签上声明该模型族。
#
# 本案例集中有两个模型族只拟合回归估计器，遇到分类目标时都会拒绝处理，而不会进行适配：
#
# * ``causal_dml`` 的两个 DML 辅助模型都采用 ``HistGradientBoostingRegressor``
#   （``case_studies/utils/causal.py``），完全没有分类分支。
# * ``deep_learning`` 会明确拒绝分类目标。``case_studies/utils/deep_learning.py:374`` 中的提示为“序列
#   运行器目前仅支持回归标签”。这一检查位于 ``resolve_model_request`` 内，因此为分类标签
#   声明的配置在规划阶段就会停止。
#
# 两者都无需进行一次拟合就会拒绝分类目标，这也是这些声明一直保留下来的原因：没有代码运行它们，
# 也就没有报错。真正受影响的是配置中声明的可用模型清单。后来的读者将配置声明的模型
# 与注册表中已有的模型对照，发现缺项，便扩展笔记本来生成缺失的结果。
# 对 ``causal_dml`` 而言，这意味着对分类目标拟合回归器，
# 并将结果登记为标准因果估计值。对 ``deep_learning`` 而言，这意味着一次运行
# 要么悄然将范围缩小到回归标签，要么在前面的模型族都已拟合之后
# 停在规划阶段。这就是 causal_dml 的缺陷；在序列模型族中发现相同问题后，
# 检查范围也随之扩大。
#
# ``linear`` 和 ``gbm`` 不在这项检查的范围内。两者都实现了分类分支，
# 分类标签下对它们的声明是有意为之。
#
# 分类标签由 ``config/setup.yaml`` 中的 ``labels.classification_eval_label`` 标识，
# 该字段指明每个分类目标由哪个连续收益率变量派生。
# 案例集本身就以这种方式声明了哪些标签用于分类，因此这项检查
# 不依赖标签的具体命名。
"""A family whose runner refuses a class target must not be declared on a classification label.

Two families in this corpus fit regression estimators only, and both refuse rather than adapt:

* ``causal_dml`` builds both DML nuisance models as ``HistGradientBoostingRegressor``
  (``case_studies/utils/causal.py``) and has no classification branch at all.
* ``deep_learning`` refuses explicitly - ``case_studies/utils/deep_learning.py:374``, "sequence
  runner currently supports regression labels only" - inside ``resolve_model_request``, so a
  declared configuration on a class label stops at planning.

Neither refusal costs a fit, and that is why these declarations survive: nothing runs them, so
nothing complains. What they cost is the declared menu. The next reader compares what the
config declares against what the registry holds, sees members missing, and extends a notebook
to produce them - which for ``causal_dml`` means fitting a regressor to a class target and
registering the result as a canonical causal estimate, and for ``deep_learning`` means a run
that either narrows to the regression labels silently or stops at planning after the earlier
families have already been fitted. That is the causal_dml defect, generalized once the same
shape turned up in the sequence family.

``linear`` and ``gbm`` are not the target: both have real classification branches, and the
classification labels declare them on purpose.

A classification label is identified by ``labels.classification_eval_label`` in
``config/setup.yaml``, which names the continuous return each class target is derived from.
That is the corpus's own declaration of which labels are classification, so the check does not
depend on how a label happens to be named.
"""

from __future__ import annotations

import pytest
import yaml

from utils.paths import REPO_ROOT

# 以 REPO_ROOT 而非工作目录为基准，这样即使从其他目录运行 pytest，
# 也不会在未收集到任何案例的情况下悄然通过。
SETUPS = sorted((REPO_ROOT / "case_studies").glob("*/config/setup.yaml"))

# 列出运行器拒绝分类目标的模型族，以及各自执行这一限制的代码位置，
# 以便读者在测试失败时自行核实，无需仅凭本文件的说明判断。
REGRESSION_ONLY_FAMILIES = {
    "causal_dml": "case_studies/utils/causal.py builds both DML nuisances as regressors",
    "deep_learning": "case_studies/utils/deep_learning.py:374 refuses a non-regression label",
}

# 这些 `(case_study, label, family)` 三元组仍声明了此类模型族，各项均由其他工作线负责。
# `test_every_exemption_is_still_earned` 会逐项断言其仍符合豁免条件，
# 因此修复配置时必须在同一次变更中删除相应条目，以免配置修复后条目仍被遗忘在清单中。
# 上一版清单正是这样在一天之内就过时了。
KNOWN_UNFIXED = {
    ("crypto_perps_funding", "fwd_dir_8h", "deep_learning"),
    ("crypto_perps_funding", "fwd_dir_8h_3c", "deep_learning"),
}


def _classification_labels(setup_path) -> list[str]:
    setup = yaml.safe_load(setup_path.read_text()) or {}
    declared = (setup.get("labels") or {}).get("classification_eval_label") or {}
    return sorted(declared)


def _declares(case_study: str, label: str, family: str) -> bool:
    menu = REPO_ROOT / "case_studies" / case_study / "config" / "training" / f"{label}.yaml"
    if not menu.exists():
        return False
    return bool((yaml.safe_load(menu.read_text()) or {}).get(family))


CASES = [
    (path.parts[-3], label, family)
    for path in SETUPS
    for label in _classification_labels(path)
    for family in sorted(REGRESSION_ONLY_FAMILIES)
]


def test_the_corpus_declares_classification_labels_at_all():
    # 中文说明
    # 缺少这项检查时，下面的参数化检查即使收到空列表也可能通过。
    """Without this the parametrized check below can pass on an empty list."""
    assert SETUPS, "no case studies discovered"
    assert CASES, "no classification labels discovered; the setup.yaml key must have moved"


@pytest.mark.parametrize("case_study,label,family", CASES, ids=lambda v: str(v))
def test_no_regression_only_family_on_a_classification_label(
    case_study: str, label: str, family: str
):
    if (case_study, label, family) in KNOWN_UNFIXED:
        pytest.skip(f"{case_study}/{label} declares {family}: known unfixed instance")
    assert not _declares(case_study, label, family), (
        f"{case_study}/config/training/{label}.yaml declares `{family}` on a classification "
        f"label, and {REGRESSION_ONLY_FAMILIES[family]}"
    )


@pytest.mark.parametrize("case_study,label,family", sorted(KNOWN_UNFIXED), ids=lambda v: str(v))
def test_every_exemption_is_still_earned(case_study: str, label: str, family: str):
    # 中文说明
    # 如果配置已不再声明相应模型族，继续豁免该配置就会掩盖下一次回归。
    """An exemption for a config that no longer declares it hides the next regression."""
    assert _declares(case_study, label, family), (
        f"{case_study}/{label} no longer declares `{family}`; remove it from KNOWN_UNFIXED so "
        "the check guards it"
    )
