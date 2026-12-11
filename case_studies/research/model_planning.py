from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import polars as pl
import yaml

from case_studies.utils.registry.specs import (
    canonical_json,
    prediction_hash_from_parts,
    training_hash_from_spec,
)
from utils.paths import get_case_study_dir

from .adapters import get_adapter, registered_adapters
from .contracts import ExecutionTier
from .models import ModelRequest

if TYPE_CHECKING:
    from .execution import ModelExecution
    from .population import OfficialPopulation
    from .workspace import Study


@dataclass(frozen=True)
class PlannedModel:
    family: str
    label: str
    config_name: str
    training_hash: str
    checkpoint_kind: str
    checkpoint_value: int | None
    prediction_hash: str
    spec_json: str


@dataclass(frozen=True)
class _FamilyPlan:
    family: str
    indexes: tuple[int, ...]
    payload: Any


@dataclass(frozen=True)
class ModelPlan:
    study: Study
    requests: tuple[ModelRequest, ...]
    members: tuple[PlannedModel, ...]
    execution_tier: ExecutionTier
    _family_plans: tuple[_FamilyPlan, ...] = field(repr=False)

    @property
    def expected_training_hashes(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(member.training_hash for member in self.members))

    @property
    def expected_prediction_hashes(self) -> tuple[str, ...]:
        return tuple(member.prediction_hash for member in self.members)

    def create_population(
        self,
        *,
        name: str,
        supersedes: str | None = None,
    ) -> OfficialPopulation:
        # 中文说明
        # 在执行之前，将包含全部正式检查点的候选集合写入持久化存储。
        """Persist the complete canonical checkpoint population before execution."""
        from .population import OfficialPopulation

        if self.execution_tier is not ExecutionTier.CANONICAL:
            raise ValueError("preview model plans cannot create an official population")
        return OfficialPopulation.create(
            self.study,
            name=name,
            member_kind="prediction",
            members=self.expected_prediction_hashes,
            supersedes=supersedes,
        )

    def run(self) -> ModelExecution:
        from .execution import ModelExecution

        ordered_runs: list[Any | None] = [None] * len(self.requests)
        failures = []
        for family_plan in self._family_plans:
            module = get_adapter("model", family_plan.family)
            batch_runner = getattr(module, "run_model_plan", None)
            if callable(batch_runner):
                try:
                    runs = tuple(batch_runner(self.study, family_plan.payload))
                except Exception as error:
                    failures.append(error)
                    continue
            else:
                completed = []
                for request in family_plan.payload:
                    try:
                        completed.append(request.run())
                    except Exception as error:
                        failures.append(error)
                        completed.append(None)
                runs = tuple(completed)
            if len(runs) != len(family_plan.indexes):
                raise RuntimeError(
                    f"{family_plan.family!r} planned runner returned {len(runs)} results for "
                    f"{len(family_plan.indexes)} requests"
                )
            for index, run in zip(family_plan.indexes, runs, strict=True):
                if run is not None:
                    ordered_runs[index] = run
        if failures:
            raise failures[0]
        if any(run is None for run in ordered_runs):
            raise RuntimeError("planned model execution did not produce every result")
        runs = tuple(run for run in ordered_runs if run is not None)
        actual_predictions = tuple(
            prediction.hash for run in runs for prediction in run.predictions
        )
        actual_training = tuple(run.training.hash for run in runs)
        if actual_training != self.expected_training_hashes:
            raise RuntimeError("model execution changed its planned training population")
        if actual_predictions != self.expected_prediction_hashes:
            raise RuntimeError("model execution changed its planned checkpoint population")
        catalog_rows = self.study.predictions.table(include_preview=True).filter(
            pl.col("prediction_hash").is_in(actual_predictions)
        )
        diagnostics = tuple(
            {"status": "completed", "training_hash": run.training.hash, **run.diagnostics}
            for run in runs
        )
        return ModelExecution(runs, catalog_rows, diagnostics)


def _planned_members(spec: dict[str, Any]) -> tuple[PlannedModel, ...]:
    computation = spec.get("computation", spec)
    schedule = computation.get("checkpoint_schedule")
    if not isinstance(schedule, list) or not schedule:
        raise ValueError("resolved model request has no checkpoint schedule")
    training_hash = training_hash_from_spec(spec)
    spec_json = canonical_json(spec)
    members = []
    for checkpoint in schedule:
        kind = checkpoint.get("kind")
        value = checkpoint.get("value")
        if not isinstance(kind, str) or not kind:
            raise ValueError("resolved model checkpoint has no kind")
        if value is not None and not isinstance(value, int):
            raise TypeError("resolved model checkpoint value must be an integer or null")
        members.append(
            PlannedModel(
                family=str(spec["family"]),
                label=str(spec["label"]),
                config_name=str(spec["config_name"]),
                training_hash=training_hash,
                checkpoint_kind=kind,
                checkpoint_value=value,
                prediction_hash=prediction_hash_from_parts(
                    training_hash,
                    value,
                    "validation",
                    checkpoint_kind=kind,
                    identity_version=spec["identity_version"],
                ),
                spec_json=spec_json,
            )
        )
    return tuple(members)


def plan_models(
    study: Study, *, requests: tuple[ModelRequest, ...] | list[ModelRequest]
) -> ModelPlan:
    # 中文说明
    # 在不拟合模型的情况下，解析全部训练标识和检查点标识。
    """Resolve every training and checkpoint identity without fitting a model."""
    submitted = tuple(requests)
    if not submitted:
        raise ValueError("plan_models requires at least one request")
    if any(not isinstance(request, ModelRequest) for request in submitted):
        raise TypeError("plan_models requires unresolved ModelRequest objects")
    if any(request.study != study for request in submitted):
        raise ValueError("model request belongs to another study")
    tiers = {request.execution_tier for request in submitted}
    if len(tiers) != 1:
        raise ValueError("one model plan cannot mix canonical and preview requests")

    ordered_specs: list[dict[str, Any] | None] = [None] * len(submitted)
    family_plans = []
    grouped: dict[str, list[tuple[int, ModelRequest]]] = {}
    for index, request in enumerate(submitted):
        grouped.setdefault(request.family, []).append((index, request))
    for family, indexed_requests in grouped.items():
        module = get_adapter("model", family)
        batch_planner = getattr(module, "plan_model_requests", None)
        if callable(batch_planner):
            planned = batch_planner(
                study,
                [request.as_dict() for _, request in indexed_requests],
            )
            if not isinstance(planned, tuple) or len(planned) != 2:
                raise TypeError(f"{family!r} planner must return specifications and a payload")
            specs = tuple(planned[0])
            payload = planned[1]
        else:
            resolved = tuple(request.resolve() for _, request in indexed_requests)
            specs = tuple(request.spec for request in resolved)
            payload = resolved
        if len(specs) != len(indexed_requests):
            raise ValueError(
                f"{family!r} planner returned {len(specs)} specifications for "
                f"{len(indexed_requests)} requests"
            )
        for (index, request), spec in zip(indexed_requests, specs, strict=True):
            if spec.get("family") != request.family or spec.get("label") != request.label:
                raise ValueError("family planner changed the requested family or label")
            if spec.get("execution_tier") != request.execution_tier.value:
                raise ValueError("family planner changed the execution tier")
            ordered_specs[index] = spec
        family_plans.append(
            _FamilyPlan(
                family,
                tuple(index for index, _ in indexed_requests),
                payload,
            )
        )
    if any(spec is None for spec in ordered_specs):
        raise RuntimeError("model planning did not resolve every request")

    members = tuple(
        member for spec in ordered_specs if spec is not None for member in _planned_members(spec)
    )
    training_hashes = [member.training_hash for member in members]
    expected_training_count = len(submitted)
    if len(set(training_hashes)) != expected_training_count:
        raise ValueError("model plan contains duplicate training identities")
    prediction_hashes = [member.prediction_hash for member in members]
    if len(set(prediction_hashes)) != len(prediction_hashes):
        raise ValueError("model plan contains duplicate checkpoint identities")
    return ModelPlan(study, submitted, members, tiers.pop(), tuple(family_plans))


def configured_model_menu(case_study: str, *, labels: Iterable[str] | None = None) -> pl.DataFrame:
    # 中文说明
    # 返回案例研究已发布的 YAML 训练菜单中列出的全部预测模型。
    #
    # 每个 ``(family, label, config_name)`` 组合占一行。如果有共享的模型适配器响应某个族名称，就将该族归入预测模型。依照这条规则，像 ``causal_dml`` 这样的声明项自然被排除；无需在新增适配器时同步维护一张容易过期的名单。
    #
    # 若某个标签的菜单没有声明该模型族，则跳过该标签。大多数案例在分类标签上声明线性模型和 GBM，其他模型族只在收益率标签上声明。
    """Return every predictive model a case study's published YAML menus declare.

    One row per ``(family, label, config_name)``. A family counts as predictive
    when a shared model adapter answers to its name, so a declared entry like
    ``causal_dml`` is absent by that rule rather than by a hand-kept list that
    goes stale as adapters are added.

    A label whose menu omits the family is skipped, not refused: most case
    studies declare linear and gbm on classification labels and the remaining
    families only on the return labels.
    """
    from utils.artifact_specs import load_setup_config
    from utils.modeling import load_configs

    setup = load_setup_config(case_study)
    declared = setup.get("labels") or {}
    primary = declared.get("primary")
    if not primary:
        # 如果路径无法解析，load_setup_config会返回 {}。最常见的情况是设置了ML4T_OUTPUT_DIR重定向，却没有预先填充对应目录。如果接着调用 str(None)，会得到字面标签“None”，把配置不可读错误误报成“此案例没有声明模型”。
        raise ValueError(f"{case_study}: setup.yaml declares no primary label, or was unreadable")
    published = (str(primary), *(str(v) for v in declared.get("variants") or []))
    selected = tuple(labels) if labels is not None else published
    unknown = sorted(set(selected) - set(published))
    if unknown:
        raise ValueError(f"{case_study}: unknown labels {unknown}")

    predictive = {binding.name for binding in registered_adapters("model")}
    case_dir = get_case_study_dir(case_study)
    rows = []
    for label in selected:
        menu_path = case_dir / "config" / "training" / f"{label}.yaml"
        if not menu_path.is_file():
            # 已发布的标签缺少菜单文件，说明配置损坏。只有菜单本身未列出某个模型族时，才能跳过该族；不能把缺文件理解为标签没有做任何声明。
            raise ValueError(f"{case_study}: {label} is published but has no {menu_path.name}")
        menu = yaml.safe_load(menu_path.read_text()) or {}
        for family in menu:
            if family not in predictive or not menu.get(family):
                continue
            for config in load_configs(case_study, label, family):
                rows.append(
                    {
                        "family": family,
                        "label": label,
                        "config_name": str(config["config_name"]),
                    }
                )
    if not rows:
        raise ValueError(f"{case_study}: no predictive model is declared for {list(selected)}")
    menu_frame = pl.DataFrame(rows)
    # 在这里去重会掩盖菜单重复列出同一配置的问题。去重后的数据框到达调用方或测试时，重复行已被合并，检查重复项的断言永远不会失败。重复条目是配置缺陷：同一模型写了两次，会让读者以为搜索网格比实际更大。因此，在还能看见重复项的地方就拒绝它。
    duplicates = (
        menu_frame.group_by("family", "label", "config_name")
        .len()
        .filter(pl.col("len") > 1)
        .sort("family", "label", "config_name")
    )
    if duplicates.height:
        listed = ", ".join(
            f"{row['family']}/{row['label']}/{row['config_name']} x{row['len']}"
            for row in duplicates.iter_rows(named=True)
        )
        raise ValueError(f"{case_study}: training menus declare a model more than once: {listed}")
    return menu_frame


def require_declared_menu_coverage(
    produced: pl.DataFrame,
    *,
    case_study: str,
    unfitted: dict[tuple[str, str], str] | None = None,
) -> pl.DataFrame:
    # 中文说明
    # 只有候选集合覆盖了每个标签上声明的每个模型时才通过检查。
    #
    # 只比较数量，会让行数恰好相同但覆盖了错误标签的集合通过。例如，一个只含单个标签、长度却恰与整个菜单相同的计划就能蒙混过关。因此这里逐项比较 ``(family, label, config_name)``，并指出具体缺失的组合。
    #
    # 每份笔记本自身的完整性检查只涉及它发出请求的配置，因此无法发现一个没有任何笔记本请求的成员。这个检查能发现这种遗漏，应放在各模型族重新汇合的模型分析阶段，单独一份执行笔记本并不掌握全貌。
    #
    # ``unfitted`` 将案例已经声明、但没有任何笔记本拟合的 ``(family, config_name)`` 映射到相应的原因。这一说明适用于声明该模型的每个标签，因而无须逐条枚举三元组。若某个条目没有匹配任何组合，程序会抛出异常。原有空缺已经填补却不移除排除项，可能会掩盖新的遗漏。
    #
    # 返回值包含被排除的行及其原因，笔记本可以向读者展示哪些缺项已知、为何缺失。
    """Fail unless a population covers every declared model on every label declaring it.

    Comparing counts passes a population of the right height built on the wrong
    labels, which is how a single-label plan of full menu length slips through, so
    this compares ``(family, label, config_name)`` and names what is absent.

    Each notebook's own completeness check is scoped to the configurations it
    requests, so it cannot see a member that no notebook requests at all. This is
    the check that can, and it belongs wherever the families reassemble - model
    analysis - rather than in any one execution notebook.

    ``unfitted`` maps a ``(family, config_name)`` the case study declares but no
    notebook fits to the reason. It applies to every label declaring that model
    rather than enumerating triples, and an entry matching nothing raises: a stale
    exclusion outlives the gap it describes and hides the next one.

    Returns the excluded rows with their reasons, so a notebook can display what it
    is knowingly missing instead of the reader having to trust that it is nothing.
    """
    identity = ["family", "label", "config_name"]
    missing_columns = set(identity) - set(produced.columns)
    if missing_columns:
        raise ValueError(f"produced population is missing {sorted(missing_columns)}")

    entries = dict(unfitted or {})
    declared = configured_model_menu(case_study)
    keys = pl.DataFrame(
        {
            "family": [family for family, _ in entries],
            "config_name": [config for _, config in entries],
            "reason": list(entries.values()),
        },
        schema={"family": pl.String, "config_name": pl.String, "reason": pl.String},
    )
    excluded = declared.join(keys, on=["family", "config_name"], how="inner")
    stale = sorted(set(entries) - set(excluded.select("family", "config_name").iter_rows()))
    if stale:
        raise ValueError(
            f"{case_study}: declared-but-unfitted entries match no configured model: {stale}"
        )

    declared_rows = set(declared.select(identity).iter_rows())
    excluded_rows = set(excluded.select(identity).iter_rows())
    produced_rows = set(produced.select(identity).unique().iter_rows())
    absent = sorted(declared_rows - produced_rows - excluded_rows)
    if absent:
        raise RuntimeError(
            f"{case_study}: the population omits declared models that nothing excludes: {absent}"
        )
    undeclared = sorted(produced_rows - declared_rows)
    if undeclared:
        raise RuntimeError(
            f"{case_study}: the population holds models no menu declares: {undeclared}"
        )
    return excluded.sort(identity)
