# 中文说明
# 用于标普 500 股票及其期权分析的模型工作流辅助函数。
#
# **本案例研究中没有任何笔记本导入此模块。** 模型笔记本直接调用
# ``case_studies.research``，潜在因子笔记本则通过
# ``case_studies.utils.latent_factors.case_study`` 调用相关功能。唯一导入此模块的是
# ``tests/test_sp500_equity_option_analytics_research.py``。保留此模块，是因为它封装了一种组织方式：
# 每个案例研究都在一处统一确定标签集、配置菜单和预测集合名称。
# ``cme_futures`` 的笔记本就采用了这种方式。本案例研究要么也采用这种方式，
# 要么移除此模块。在作出决定之前，这里的说明都不会把此模块描述为
# 笔记本实际使用的执行路径。
"""Model workflow helpers for S&P 500 equity-option analytics.

**No notebook in this case study imports this module.** The model notebooks call
``case_studies.research`` directly and the latent-factor notebooks go through
``case_studies.utils.latent_factors.case_study``; the only importer is
``tests/test_sp500_equity_option_analytics_research.py``. It is kept because the shape it
wraps - one place per case study where the label set, the menu and the population name are
resolved together - is the shape ``cme_futures`` wires its notebooks through, and either
this case study follows or the module goes. Until that is decided, nothing here describes
itself as a path a notebook takes.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import polars as pl
import yaml

from case_studies.research import (
    ExecutionTier,
    ModelExecution,
    OfficialPopulation,
    ResolvedModelRequest,
    Study,
    run_models,
)
from case_studies.research import configured_model_menu as _configured_model_menu
from case_studies.research import (
    require_declared_menu_coverage as _require_declared_menu_coverage,
)
from case_studies.utils.registry import prediction_hash_from_parts
from utils.modeling import load_configs
from utils.paths import REPO_ROOT

CASE_STUDY = "sp500_equity_option_analytics"


def published_labels() -> tuple[str, ...]:
    # 中文说明
    # 返回主标签，随后依次列出配置中指定的变体标签。
    """Return the primary label followed by the configured variants."""
    setup = yaml.safe_load(
        (REPO_ROOT / "case_studies" / CASE_STUDY / "config" / "setup.yaml").read_text()
    )
    labels = setup["labels"]
    return (str(labels["primary"]), *(str(label) for label in labels.get("variants", [])))


def open_study(*, execution_tier: str, workspace: str | Path | None = None) -> Study:
    # 中文说明
    # 打开研究以重新生成正式结果、在指定工作区执行正式运行，或供读者预览。
    #
    # 正式执行分支此前完全没有读取 ``workspace`` 参数，因此即使传入了工作区，正式运行也会从该工作区
    # 读取数据，却将结果写入已发布的案例目录，且没有任何提示。
    # ``sp500_options`` 中也做了同样的修正：该案例的一次演练运行曾在已发布的存储库中登记了 60 行记录。
    """Open canonical regeneration, canonical execution into a workspace, or a reader preview.

    The canonical branch read ``workspace`` nowhere, so a canonical run that passed one read from
    it and wrote to the released case directory, silently. See the same correction in
    ``sp500_options``, where a rehearsal run registered 60 rows in the published store.
    """
    tier = ExecutionTier(execution_tier)
    if tier is ExecutionTier.CANONICAL:
        if workspace is None:
            return Study.regenerate(CASE_STUDY)
        return Study.open(CASE_STUDY, workspace=Path(workspace).expanduser().resolve())
    if workspace is None:
        raise ValueError("preview execution requires an explicit workspace")
    return Study.open(
        CASE_STUDY,
        workspace=Path(workspace).expanduser().resolve(),
    )


def model_request_catalog(
    family: str,
    *,
    labels: Iterable[str] | None = None,
    config_names: Iterable[str] | None = None,
) -> pl.DataFrame:
    # 中文说明
    # 返回单个笔记本请求的所有已配置标签和模型。
    #
    # 两个筛选参数对空集合的处理方式有意不同。
    # 本案例研究的模型笔记本在参数单元格中保留 `LABELS = []`，用它表示
    # 所有已发布标签，并在调用 ``load_model_configs`` 之前用
    # `LABELS or None` 将空列表转换为 None，因此这里把空列表扩展为全部标签符合这一约定。
    # ``config_names`` 是笔记本代码中直接写入的字面量，并非读者可设置的参数，
    # 所以它的空列表不能沿用同一约定。传入空列表会报错，
    # 不会在没有提示的情况下将范围扩展到整个菜单。
    #
    # 这一约定仅适用于本案例研究。其他案例研究中，只有 `cme_futures` 和
    # `crypto_perps_funding` 提供此函数，两者都声明了
    # `labels: Iterable[str] = ALL_LABELS`，都没有将空集合解释为全部标签。
    """Return every configured label and model requested by one notebook.

    The two selection arguments treat an empty collection differently, on purpose.
    This case study's model notebooks leave `LABELS = []` in the parameters cell to mean
    every published label and convert it with `LABELS or None` before calling
    ``load_model_configs``, so widening an empty list here matches that convention.
    ``config_names`` is a literal in notebook code rather than a reader parameter, so an
    empty list there cannot be the same convention and is refused instead of silently
    widened to the whole menu.

    The convention is this case study's, not the corpus's: `cme_futures` and
    `crypto_perps_funding` are the only siblings with this function and both declare
    `labels: Iterable[str] = ALL_LABELS` with no empty-means-all behaviour.
    """
    selected_labels = tuple(labels or published_labels())
    unknown = sorted(set(selected_labels) - set(published_labels()))
    if unknown:
        raise ValueError(f"unknown labels: {unknown}")
    selected_names = set(config_names) if config_names is not None else None
    if selected_names is not None and not selected_names:
        raise ValueError(
            "config_names is empty; omit it to request every declared configuration. "
            "An empty labels list does mean every published label - see the docstring."
        )
    rows = []
    declared_names: set[str] = set()
    declaring_labels = []
    case_dir = REPO_ROOT / "case_studies" / CASE_STUDY
    for label in selected_labels:
        menu = yaml.safe_load((case_dir / "config" / "training" / f"{label}.yaml").read_text())
        if not menu.get(family):
            continue
        declaring_labels.append(label)
        for config in load_configs(CASE_STUDY, label, family):
            name = str(config["config_name"])
            declared_names.add(name)
            if selected_names is None or name in selected_names:
                rows.append({"family": family, "label": label, "config_name": name})
    # 有两种情况会使这里的结果为空，报错时会分别说明原因：所有选定标签都没有
    # 声明该模型族，或者有标签声明了该模型族，但调用方指定的配置
    # 不在这些标签声明的配置之中。把这两种原因混为一谈，会让读者
    # 查错地方。此函数的最初版本在配置名称写错时把问题归咎于
    # 模型族，而修正后的版本又在标签未声明该模型族时把问题归咎于
    # 配置。对于菜单中列有其他模型族、却没有列出所请求模型族的标签，
    # 函数会跳过该标签，而不会报错。
    # 正因如此，潜在因子笔记本可以传入所有已发布标签。
    if not declaring_labels:
        raise ValueError(f"no declared requests for {family!r}")
    if selected_names is not None:
        missing = sorted(selected_names - declared_names)
        if missing:
            raise ValueError(
                f"requested configurations are not declared for {family!r} on "
                f"{declaring_labels}: {missing}"
            )
    if not rows:
        # 只要 load_configs 遇到空菜单项时会抛出异常而不会返回空项，就不会执行到这里。
        # 保留此处作为一致性检查，并在报错时单独说明原因。
        raise ValueError(
            f"{family!r} is declared for {declaring_labels} but resolved no configurations"
        )
    return pl.DataFrame(rows).unique(maintain_order=True)


def configured_model_menu() -> pl.DataFrame:
    # 中文说明
    # 返回已发布的 YAML 菜单为各个标签声明的所有预测模型。
    #
    # 此函数仅封装了各案例研究通用的共享实现，
    # 所有模型分析笔记本都使用该实现，见
    # `case_studies.research.configured_model_menu`。
    """Return every predictive model the published YAML menus declare, across every label.

    Thin wrapper over the shared implementation, which is case-study generic and
    used by every model-analysis notebook; see
    `case_studies.research.configured_model_menu`.
    """
    return _configured_model_menu(CASE_STUDY)


def require_declared_menu_coverage(
    catalog: pl.DataFrame,
    *,
    unfitted: dict[tuple[str, str], str],
) -> pl.DataFrame:
    # 中文说明
    # 如果预测集合未覆盖每个标签下声明的全部模型，则报错。
    #
    # 此函数仅封装了 `case_studies.research.require_declared_menu_coverage`，
    # 覆盖要求及其测试由该共享实现维护。保留此函数，使本案例研究的笔记本只需在
    # 导入时指定一次案例名称，无需在每次调用时指定。
    """Fail unless the population covers every declared model on every label declaring it.

    Thin wrapper over `case_studies.research.require_declared_menu_coverage`, which
    holds the contract and its tests. Kept so this case study's notebooks name the
    case study once, at import, rather than at every call.
    """
    return _require_declared_menu_coverage(catalog, case_study=CASE_STUDY, unfitted=unfitted)


def resolve_model_requests(
    study: Study,
    request_catalog: pl.DataFrame,
    *,
    execution_tier: str,
    overrides: dict[str, Any] | None = None,
    preview_reductions: dict[str, Any] | None = None,
) -> tuple[ResolvedModelRequest, ...]:
    # 中文说明
    # 通过各模型族共用的接口解析目录中的可见行。
    """Resolve visible catalog rows through the shared family boundary."""
    required = {"family", "label", "config_name"}
    missing = required - set(request_catalog.columns)
    if missing:
        raise ValueError(f"model request catalog is missing {sorted(missing)}")
    return tuple(
        study.model(
            **row,
            execution_tier=execution_tier,
            overrides=dict(overrides or {}),
            preview_reductions=dict(preview_reductions or {}),
        ).resolve()
        for row in request_catalog.select("family", "label", "config_name").iter_rows(named=True)
    )


def require_complete_canonical_requests(
    request_catalog: pl.DataFrame,
    *,
    family: str,
    execution_tier: str,
    config_names: Iterable[str] | None = None,
) -> None:
    # 中文说明
    # 正式执行时，若请求未涵盖已声明的完整请求集，则拒绝执行。
    """Reject a partial declared request surface from canonical execution."""
    if ExecutionTier(execution_tier) is ExecutionTier.PREVIEW:
        return
    complete = model_request_catalog(family, config_names=config_names)
    identity = ["family", "label", "config_name"]
    requested_rows = set(request_catalog.select(identity).iter_rows())
    complete_rows = set(complete.select(identity).iter_rows())
    if requested_rows != complete_rows:
        missing = sorted(complete_rows - requested_rows)
        extra = sorted(requested_rows - complete_rows)
        raise ValueError(
            "canonical execution requires the complete declared request surface: "
            f"missing={missing}, extra={extra}"
        )


def expected_prediction_hashes(
    resolved_requests: Iterable[ResolvedModelRequest],
) -> tuple[str, ...]:
    # 中文说明
    # 将已解析的检查点集合映射为不可变的预测标识。
    """Project the resolved checkpoint population to immutable prediction identities."""
    hashes = []
    for request in resolved_requests:
        computation = request.spec.get("computation", request.spec)
        for checkpoint in computation["checkpoint_schedule"]:
            hashes.append(
                prediction_hash_from_parts(
                    request.identity,
                    checkpoint["value"],
                    "validation",
                    checkpoint_kind=checkpoint["kind"],
                    identity_version=request.spec["identity_version"],
                )
            )
    if not hashes or len(hashes) != len(set(hashes)):
        raise ValueError("resolved requests produced an empty or duplicate prediction population")
    return tuple(hashes)


def resolved_model_plan(requests: Iterable[ResolvedModelRequest]) -> pl.DataFrame:
    # 中文说明
    # 显示每个已解析请求的数据、交叉验证折、检查点，以及符合预测条件的样本范围。
    """Show the data, folds, checkpoints, and eligibility of each resolved request."""
    rows = []
    for request in requests:
        computation = request.spec.get("computation", request.spec)
        expected = request._context.expected_keys
        fold = next((column for column in ("fold", "fold_id") if column in expected.columns), None)
        if fold is None or "symbol" not in expected.columns:
            raise ValueError("resolved prediction eligibility lacks symbol or fold identity")
        timestamps = expected.get_column("timestamp")
        rows.append(
            {
                "family": request.family,
                "label": request.spec["label"],
                "config_name": request.spec["config_name"],
                "features": len(computation.get("feature_names") or []),
                "eligible_symbols": expected.get_column("symbol").n_unique(),
                "eligible_rows": expected.height,
                "folds": expected.get_column(fold).n_unique(),
                "validation_start": timestamps.min(),
                "validation_end": timestamps.max(),
                "checkpoints": len(computation["checkpoint_schedule"]),
                "execution_tier": request.spec["execution_tier"],
                "training_hash": request.identity,
            }
        )
    return pl.DataFrame(rows).sort("label", "family", "config_name")


def run_model_population(
    study: Study,
    requests: Iterable[ResolvedModelRequest],
    *,
    population_name: str,
    supersedes: str | None = None,
) -> tuple[ModelExecution, OfficialPopulation | None]:
    # 中文说明
    # 在拟合前为正式预测集合创建快照，随后要求实际完成的预测与快照完全一致。
    #
    # ``supersedes`` 指定本次运行将替换 ``population_name`` 的哪一代。预测集合由
    # 预测标识组成，因此只要训练标识发生变化，同一集合名称下的
    # 成员列表就会改变。如果没有指明新快照将替换哪个快照，``OfficialPopulation.create``
    # 就会拒绝写入。此机制仅适用于正式执行级别。
    """Snapshot a canonical population before fitting, then require exact completion.

    ``supersedes`` names the generation of ``population_name`` this run retires. A population is
    the set of prediction identities, so anything that moves a training identity produces a
    different member list under the same name, and ``OfficialPopulation.create`` refuses to write
    it without being told which snapshot it replaces. Canonical tier only.
    """
    resolved = tuple(requests)
    if not resolved:
        raise ValueError("model population requires at least one resolved request")
    tiers = {ExecutionTier(request.spec["execution_tier"]) for request in resolved}
    if len(tiers) != 1:
        raise ValueError("one model population cannot mix canonical and preview requests")
    tier = tiers.pop()
    expected = expected_prediction_hashes(resolved)
    population = None
    if tier is ExecutionTier.CANONICAL:
        population = OfficialPopulation.create(
            study,
            name=population_name,
            member_kind="prediction",
            members=expected,
            supersedes=supersedes,
        )

    execution = run_models(study, requests=resolved)
    actual = tuple(prediction.hash for run in execution.runs for prediction in run.predictions)
    if len(actual) != len(expected) or set(actual) != set(expected):
        missing = sorted(set(expected) - set(actual))
        extra = sorted(set(actual) - set(expected))
        raise RuntimeError(f"model population mismatch: missing={missing}, extra={extra}")
    if execution.catalog_rows.height != len(expected):
        raise RuntimeError("model execution did not return every checkpoint catalog row")
    if execution.catalog_rows.filter(~pl.col("complete")).height:
        raise RuntimeError("model execution returned incomplete prediction rows")
    if population is not None:
        population.require_complete()
    return execution, population
