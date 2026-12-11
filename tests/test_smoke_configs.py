# 中文说明
# 检查 tests/smoke.yaml 必须满足的条件，无需执行任何笔记本。
#
# 这里的每项检查都直接使用运行时据以校验的常量，无需另写一份。若将允许使用的缩减参数名
# 写在两处，两份清单就会逐渐不一致，直到运行失败才会暴露。2026-09-05 发现的四处参数与模型族
# 不匹配的问题，本可由这个文件全部检出，当时却为每个问题各付出了一次运行的代价。
# 直接读取 `_TABM_PREVIEW_FIELDS`，无需复制，就能保证检查始终与运行时一致。
"""What tests/smoke.yaml has to be true about, checked without executing a notebook.

Every check here reuses the constant the runtime itself enforces rather than restating it. A
reduction vocabulary written out twice drifts, and the drift is invisible until a run fails: all
four of the family mismatches this file would have caught on 2026-09-05 were found by paying for a
run each. Reading `_TABM_PREVIEW_FIELDS` rather than copying it means the check cannot go stale.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from tests.pm_helpers import (
    parameters_cell_names,
    unreachable_declared_parameters,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SMOKE = yaml.safe_load((REPO_ROOT / "tests" / "smoke.yaml").read_text())


def _stage(stem: str) -> int:
    return int("".join(c for c in stem.split("_", 1)[0] if c.isdigit()))


def _first_smoke_stage(case_dir: Path) -> int:
    # 中文说明
    # 第一个建模阶段，即本案例研究中紧接评估笔记本的阶段。
    #
    # 数据处理阶段已完成并锁定，冒烟测试标准从建模开始时生效。
    # 这个起点原先写死为 6，表示的是阶段的位置，而非作用。这个值不适用于
    # `us_firm_characteristics`：该案例没有基于模型构建特征的阶段，因此
    # 评估阶段是 `04_evaluation`，线性建模阶段是 `05_linear`。起点写死后，
    # `05_linear` 完全落在 `_smoke_notebooks()` 的范围之外，既没有在
    # smoke.yaml 中声明，也没有列入 UNDECLARED。下方的检查本就是为了
    # 找出未声明的笔记本，却也发现不了它。根据评估阶段推算起点，
    # 按原方式编号的八个案例研究得到的都是 6，另一个编号不同的案例
    # 得到的是 5。
    """The first modelling stage: the one after this case study's evaluation notebook.

    The data stages are closed and locked and the smoke standard begins where the modelling
    does. That boundary was a literal 6, which is a position rather than a role, and it is
    wrong for `us_firm_characteristics`: it has no model-based feature stage, so its
    evaluation is `04_evaluation` and its linear stage is `05_linear`. Under the literal,
    `05_linear` fell outside `_smoke_notebooks()` altogether, so it had neither a declaration
    in smoke.yaml nor a line in UNDECLARED, and the ratchet below - whose whole job is to
    make an undeclared notebook visible - could not see it. Reading the boundary off the
    evaluation stage gives 6 for the eight case studies numbered that way and 5 for the one
    that is not.
    """
    evaluations = sorted(case_dir.glob("[0-9]*_evaluation.py"))
    assert len(evaluations) == 1, f"{case_dir.name}: expected one evaluation stage, {evaluations}"
    return _stage(evaluations[0].stem) + 1


def _smoke_notebooks() -> list[str]:
    keys = []
    for path in sorted((REPO_ROOT / "case_studies").glob("*/[0-9]*.py")):
        if _stage(path.stem) >= _first_smoke_stage(path.parent):
            keys.append(f"case_studies/{path.parent.name}/{path.stem}")
    return keys


# 尚无配置条目的笔记本。这份清单只许缩减，并非给予豁免：测试断言缺失项集合必须与清单
# 完全一致，因此每声明一个笔记本，就必须删除对应的那一行，也不会有任何笔记本悄然加入
# 清单。us_equities_panel 由另一个会话负责，为保持清单完整也列在这里。
UNDECLARED = {
    "case_studies/sp500_equity_option_analytics/20_strategy_analysis",
    "case_studies/sp500_options/18_strategy_analysis",
    "case_studies/us_equities_panel/06_linear",
    "case_studies/us_equities_panel/07_gbm",
    "case_studies/us_equities_panel/08_tabular_dl",
    "case_studies/us_equities_panel/09_dl_nlinear",
    "case_studies/us_equities_panel/10_dl_lstm",
    "case_studies/us_equities_panel/11_dl_tsmixer",
    "case_studies/us_equities_panel/13_latent_factors",
    "case_studies/us_equities_panel/13a_pca",
    "case_studies/us_equities_panel/13b_ipca",
    "case_studies/us_equities_panel/14_causal_dml",
    "case_studies/us_equities_panel/15_model_analysis",
    "case_studies/us_equities_panel/16_backtest",
    "case_studies/us_equities_panel/17_portfolio_management",
    "case_studies/us_equities_panel/18_risk_management",
    "case_studies/us_equities_panel/19_costs",
    "case_studies/us_firm_characteristics/10_model_analysis",
    "case_studies/us_firm_characteristics/11_backtest",
    "case_studies/us_firm_characteristics/12_portfolio_management",
    "case_studies/us_firm_characteristics/13_risk_management",
    "case_studies/us_firm_characteristics/14_costs",
    "case_studies/us_firm_characteristics/17_strategy_analysis",
}


# 预览运行无法创建正式总体。population.py::_refuse_preview_activation
# 会拒绝这一操作，因为按定义，总体以规范运行为准，缩减运行不得发布
# 总体。因此，任何冒烟测试配置都不能承诺在这些表中写入记录，否则运行
# 必然失败。
# 任何预览运行都无法写入这些表，因此将其中任意一张声明为输出，就是作出运行无法兑现的承诺。
#
# research/population.py::_refuse_preview_activation 会直接拒绝向总体表写入数据。
# 候选集表遵循的是约定，没有显式拒绝写入，但这项约定无一例外：每个案例研究中，每处 freeze() 调用
# 都受 `EXECUTION_TIER == "canonical"` 条件保护。八条实测运行链写入的预览
# 注册表中，没有一个含有 candidate_sets 记录。尽管如此，仍有三个
# 投资组合管理条目承诺写入候选集表，其中两个笔记本甚至从未调用过 freeze()。
UNREACHABLE_TABLES = {
    "official_populations",
    "official_population_members",
    "candidate_sets",
    "candidate_set_members",
}


def test_every_stage_06_notebook_is_declared_or_recorded_as_undeclared() -> None:
    missing = {key for key in _smoke_notebooks() if key not in SMOKE}
    assert missing == UNDECLARED


def test_no_entry_names_a_notebook_that_does_not_exist() -> None:
    absent = [key for key in SMOKE if not (REPO_ROOT / f"{key}.py").exists()]
    assert absent == []


ENTRY_KEYS = {
    "parameters",
    "writes",
    "measured_s",
    "headroom_gb",
    "exempt",
    "exempt_reason",
    "blocked_by",
    "blocked_reason",
    "note",
    "runs_after",
}


def test_no_entry_carries_a_key_nothing_reads() -> None:
    # 中文说明
    # 拼错的键会被悄然忽略，条目中相应的声明也就没有任何代码执行。
    #
    # `headroom_gb` 就是促成这项检查的例子：若误写为 `headroom`，声明仍能解析，
    # 测试仍会全部通过，运行却会沿用完整参数扫描的内存需求。对于
    # nasdaq100_microstructure/06_linear，这意味着占用全部六个运行槽位，花三十分钟等待
    # 60 GB 内存，而只涉及五个交易标的的预览根本不需要这么多内存。
    """A misspelled key is silently ignored, and the entry then claims something nobody acts on.

    `headroom_gb` is the case that motivated this: written as `headroom`, the declaration parses,
    the test suite stays green, and the run inherits the full sweep's memory figure - which for
    nasdaq100_microstructure/06_linear means taking all six slots and waiting thirty minutes for
    60 GB a five-symbol preview never wanted.
    """
    for key, entry in SMOKE.items():
        unknown = sorted(set(entry or {}) - ENTRY_KEYS)
        assert not unknown, f"{key}: {unknown} is read by nothing"


def test_an_ordering_declaration_names_siblings_that_exist() -> None:
    # 中文说明
    # `runs_after` 确保运行链先执行生成输入的步骤，再执行汇总步骤。
    #
    # `sp500_equity_option_analytics/11_latent_factors` 读取 11a-11e 登记的数据，而阶段排序
    # 会把纯数字编号排在同级的带字母编号之前。对 10 -> 10a 来说这个顺序正确，在这里却是错的。
    # 2026-09-06 的运行就因此失败，报错为“未登记任何潜在因子验证记录”。只有声明中的
    # 文件主名能匹配到相应笔记本，声明才有用，所以只要有拼写错误，就必须在这里报错，
    # 以免排序悄然失效。
    """`runs_after` is what stops a chain running an aggregator before its inputs.

    `sp500_equity_option_analytics/11_latent_factors` reads what 11a-11e register, and the stage
    sort puts a bare number before its lettered siblings - right for 10 -> 10a, wrong here. It
    failed that way on 2026-09-06 with "no latent-factor validation rows are registered". The
    declaration is only worth anything if the stems resolve, so a typo has to fail here rather
    than reorder nothing silently.
    """
    for key, entry in SMOKE.items():
        after = (entry or {}).get("runs_after")
        if not after:
            continue
        case_study = key.rsplit("/", 2)[1]
        siblings = {k.rsplit("/", 1)[1] for k in SMOKE if k.rsplit("/", 2)[1] == case_study}
        missing = sorted(stem for stem in after if stem not in siblings)
        assert not missing, f"{key}: runs_after names {missing}, not declared for {case_study}"
        assert key.rsplit("/", 1)[1] not in after, f"{key}: runs_after names itself"


def test_a_declared_headroom_lets_the_run_share_the_machine() -> None:
    # 中文说明
    # nb-run.sh 将超过 40 GB 的声明视为“占用全部运行槽位”。
    #
    # 因此，若 headroom_gb 达到或超过这一阈值，声明的仍是全量运行所需的内存，并未缩减，
    # 也会再次造成设置该字段原本要避免的停滞。
    """nb-run.sh treats a declaration above 40 GB as "take every slot".

    So a headroom_gb at or above that line is not a reduction, it is the full figure restated,
    and it reintroduces exactly the stall the field exists to prevent.
    """
    for key, entry in SMOKE.items():
        gb = (entry or {}).get("headroom_gb")
        if gb is None:
            continue
        assert isinstance(gb, int) and 0 < gb <= 40, f"{key}: headroom_gb must be 1-40, got {gb}"


def test_a_block_names_its_issue_and_what_it_is_blocked_on() -> None:
    # 中文说明
    # 标记为受阻的条目表示该笔记本可以进行冒烟测试，但目前还无法成功运行。
    #
    # 受阻与豁免的含义不同，因此需要同时保留这两种状态：豁免将笔记本移出标准的适用范围，
    # 受阻则将其保留在标准范围内，并记录需要修复的问题。
    # 两者都不能只有一个标志。如果条目只写着
    # “受阻”，就无法判断它与尚无人处理的条目有何区别。
    """A blocked entry is a notebook that CAN have a smoke run and does not have a working one.

    That is a different statement from an exemption, and the difference is why both exist: an
    exemption retires a notebook from the standard, a block keeps it inside the standard and
    records what has to be fixed. Neither may be a bare flag - an entry that says only
    "blocked" is indistinguishable from one nobody has got to.
    """
    for key, entry in SMOKE.items():
        if entry.get("blocked_by") is None:
            continue
        assert isinstance(entry["blocked_by"], int), f"{key}: blocked_by must be an issue number"
        assert len(entry.get("blocked_reason", "")) > 30, f"{key}: a block needs a reason"
        assert not entry.get("exempt"), f"{key}: blocked and exempt say different things"


def test_an_exemption_says_what_refuses_the_preview() -> None:
    # 中文说明
    # 豁免说明必须指出哪段代码拒绝预览，以便读者核查。
    #
    # 如果没有这项说明，就无法区分获得豁免的笔记本和尚无人处理的笔记本，而区分
    # 这两种情况正是这份清单的全部价值。
    """An exemption has to name the code that refuses, so a reader can check it.

    Without this an exemption is indistinguishable from a notebook nobody got to, and the
    difference is the whole value of the list.
    """
    for key, entry in SMOKE.items():
        if entry.get("exempt"):
            reason = entry.get("exempt_reason", "")
            assert len(reason) > 60, f"{key}: exemption needs a reason naming what refuses"


def test_every_declared_parameter_reaches_its_notebook() -> None:
    # 中文说明
    # 这项检查与 tests/overrides.yaml 的校验使用同一个辅助函数。
    #
    # overrides.yaml 中曾有十四个配置块声明了 MAX_FOLDS 和 MAX_SYMBOLS，但对应的笔记本
    # 两个参数都不读取，因此号称已缩减的运行实际上仍按全量执行。冒烟测试配置
    # 出现同样的疏漏时，后果更糟：运行很快就能通过，却无法证明笔记本的任何性质。
    """Driven through the same helper as tests/overrides.yaml's gate.

    Fourteen blocks in overrides.yaml once declared MAX_FOLDS and MAX_SYMBOLS against notebooks
    that read neither, so runs described as reduced ran in full. A smoke configuration that
    misses this way is worse: the run passes, quickly, and proves nothing about the notebook.
    """
    assert unreachable_declared_parameters(SMOKE, research_preview=True) == {}


def _allowed_reduction_fields(key: str) -> set[str] | None:
    # 中文说明
    # 运行时用于校验此笔记本所属模型族的缩减参数名集合。
    """The reduction vocabulary the runtime will enforce for this notebook's family."""
    from case_studies.utils import causal, deep_learning, gbm, linear, tabular_dl
    from case_studies.utils.latent_factors import adapter as latent

    stem = key.rsplit("/", 1)[1]
    if "causal" in stem:
        return set(causal._DML_PREVIEW_FIELDS)
    if "tabular_dl" in stem or "tabm" in stem:
        return set(tabular_dl._TABM_PREVIEW_FIELDS)
    if "_dl_" in stem or stem.endswith(
        ("_lstm", "_tcn", "_nlinear", "_patchtst", "_tsmixer", "_deep_learning")
    ):
        return set(deep_learning._SEQUENCE_PREVIEW_FIELDS)
    if stem.endswith("_gbm"):
        return set(gbm._GBM_PREVIEW_FIELDS)
    if stem.endswith("_linear"):
        return set(linear._PREVIEW_FIELDS)
    for model, fields in latent._MODEL_PREVIEW_FIELDS.items():
        if stem.endswith(model) or model in stem:
            return set(fields)
    if stem.endswith(("_pca", "_autoencoder", "_discount_factor")):
        return set(latent._PREVIEW_FIELDS)
    return None


@pytest.mark.parametrize(
    "key", sorted(k for k, v in SMOKE.items() if v.get("parameters", {}).get("PREVIEW_REDUCTIONS"))
)
def test_a_reduction_uses_the_vocabulary_its_family_accepts(key: str) -> None:
    # 中文说明
    # 运行时，每个模型族都会在加载数据后拒绝自身未声明的缩减参数键。
    #
    # 在这里发现问题无需付出运行代价。2026-09-05 等到运行时才发现问题，为此付出了四次运行的代价，
    # 四次都因 `train_sample_frac` 而失败。线性模型和 GBM 的运行器接受这个键，TabM、序列模型
    # 和潜在因子模型的运行器都不接受。
    """Every family refuses a reduction key it does not declare, at run time, after loading data.

    Catching it here costs nothing. Catching it there cost four runs on 2026-09-05, all of which
    died on `train_sample_frac` - a key the linear and GBM runners accept and the TabM, sequence
    and latent ones do not.
    """
    allowed = _allowed_reduction_fields(key)
    # 这里不能跳过。条目声明了缩减参数，却匹配不到任何模型族，这正是本检查旨在发现、
    # 却可能漏掉的一种情况。跳过看起来就像通过，问题也就一直不会暴露：
    # sp500_options/09_deep_learning 就曾这样漏检。它是按所属模型族命名的，但没有任何
    # 模式能匹配这个名称。
    assert allowed is not None, f"{key} declares reductions but maps to no family vocabulary"
    declared = set(SMOKE[key]["parameters"]["PREVIEW_REDUCTIONS"])
    assert declared <= allowed, f"{key}: {sorted(declared - allowed)} not in {sorted(allowed)}"


# 这里有三种写法，因为因果推断笔记本有三种声明形式，而这项检查最初只识别两种。
# cme、crypto、sp500_options 和 us_firm_characteristics 将缩减参数
# 声明为 PREVIEW_REDUCTIONS 字典。etfs、fx_pairs、nasdaq100_microstructure 和
# sp500_equity_option_analytics 将 N_PLACEBO 作为独立参数，与 MAX_SAMPLES 和 CV_FOLDS 并列声明。
# us_equities_panel 声明的是 PREVIEW_N_PLACEBO。三种形式适用的下限相同。
_PLACEBO_PARAMETERS = ("N_PLACEBO", "PREVIEW_N_PLACEBO")


def _declared_placebo_draws(parameters: dict) -> int | None:
    # 中文说明
    # 条目声明的安慰剂抽样次数，适用于上述三种声明形式。
    """The placebo count an entry declares, whichever of the three shapes it uses."""
    inside_reductions = parameters.get("PREVIEW_REDUCTIONS", {}).get("n_placebo")
    if inside_reductions is not None:
        return inside_reductions
    for name in _PLACEBO_PARAMETERS:
        if (value := parameters.get(name)) is not None:
            return value
    return None


@pytest.mark.parametrize(
    "key", sorted(k for k, v in SMOKE.items() if "causal" in k and v.get("parameters"))
)
def test_a_causal_reduction_can_actually_compute_its_refutation(key: str) -> None:
    # 中文说明
    # 抽样次数低于 MIN_PLACEBO_DRAWS 时，不会执行置换检验，refutation_p 会被登记为 NULL。
    #
    # 这条记录仍会写入，但由于记录不完整，下次运行时又无法使用它。
    # 因此，缩减抽样次数导致检验功效不足时，得到的不只是说服力较弱的结果，
    # 还会导致工作区必须手动删除这条记录后才能重试。
    # work/2026-08-21-stocktake/.../preview-model-analysis.sh 中记录的缩减配置要求抽样五次，
    # 造成的正是这一后果。
    """Below MIN_PLACEBO_DRAWS the permutation test is not run and refutation_p registers NULL.

    The row is written anyway, and the incomplete row then refuses to serve itself on the next
    run - so an under-powered reduction does not merely produce a weaker result, it leaves the
    workspace unable to retry without a manual delete. The recorded reduction in
    work/2026-08-21-stocktake/.../preview-model-analysis.sh asks for five draws and does exactly
    this.
    """
    from case_studies.utils.causal import MIN_PLACEBO_DRAWS

    declared = _declared_placebo_draws(SMOKE[key]["parameters"])
    assert declared is not None, f"{key}: a causal smoke run has to declare its placebo count"
    assert declared >= MIN_PLACEBO_DRAWS


def test_every_causal_notebook_spells_its_placebo_count_a_way_the_floor_check_knows() -> None:
    # 中文说明
    # `_declared_placebo_draws` 会把不认识的写法当成“未作任何声明”。
    #
    # 这样报错会误判原因：条目明明声明了安慰剂抽样次数，上面的检查却会告诉作者没有声明，
    # 并把问题指向 smoke.yaml，而非这份清单。
    # us_equities_panel/14_causal_dml 暴露了这个问题：它声明的 PREVIEW_N_PLACEBO 是第三种
    # 形式，而当时的查找逻辑只识别两种。直接检查笔记本而非已声明的条目，意味着一旦出现
    # 第四种形式，笔记本刚写好就会在这里报错，无需等到有人首次尝试为其
    # 声明冒烟测试配置。
    """A spelling `_declared_placebo_draws` does not know reads as "declared nothing".

    That is the wrong failure: the check above then tells the author their entry has no placebo
    count when it has one, and points at smoke.yaml rather than at this list.
    us_equities_panel/14_causal_dml is how that surfaced - it declares PREVIEW_N_PLACEBO, a third
    shape, and the lookup knew two. Checking the notebooks rather than the declared entries means
    a fourth shape fails here the moment the notebook is written, not when someone first tries to
    declare a smoke configuration for it.
    """
    unknown = {}
    for path in sorted((REPO_ROOT / "case_studies").glob("*/[0-9]*causal*.py")):
        declares = parameters_cell_names(path)
        if "PREVIEW_REDUCTIONS" in declares or set(_PLACEBO_PARAMETERS) & declares:
            continue
        unknown[f"{path.parent.name}/{path.stem}"] = sorted(
            name for name in declares if "PLACEBO" in name.upper()
        )
    assert unknown == {}, (
        f"{unknown} spells its placebo count a way _PLACEBO_PARAMETERS does not list; "
        "add the spelling there rather than leaving the floor check blind to it"
    )


def test_no_entry_promises_a_table_a_preview_cannot_write() -> None:
    offenders = {
        key: sorted(set(entry.get("writes") or []) & UNREACHABLE_TABLES)
        for key, entry in SMOKE.items()
        if set(entry.get("writes") or []) & UNREACHABLE_TABLES
    }
    assert offenders == {}


def test_a_declared_notebook_records_what_it_measured() -> None:
    # 中文说明
    # 配置没有实测运行时间，就说明它尚未运行，所写的只是未经验证的声明。
    # 标准 5 和 6 都以这个实测数值为评估依据。
    """A configuration with no measured runtime has not been run, and is a claim rather than a
    check. The number is what criteria 5 and 6 are assessed against."""
    unmeasured = [
        key
        for key, entry in SMOKE.items()
        if not entry.get("exempt")
        and entry.get("blocked_by") is None
        and entry.get("measured_s") is None
    ]
    assert unmeasured == []
