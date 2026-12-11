# 中文说明
# 以可供读者查看的目录呈现已声明的模型候选集合。
#
# 案例研究在训练菜单 ``config/training/<label>.yaml`` 中声明要拟合的模型。本模块将菜单转换为 Polars 数据框。笔记本因此能直接*展示*将要拟合的候选集合，并依据读者刚看到的同一张表构造训练请求。
#
# 在提供这个共享模块以前，三个案例各写过一份私有实现，它们的行为已出现差异。其中两个在配置名拼错时会悄悄缩小候选集合。因此这里会严格核对选择结果。
"""The declared model population, as a visible catalog.

A case study declares which models it fits in its training menus,
``config/training/<label>.yaml``. This module turns those menus into a Polars frame so a notebook
can *show* the population it is about to fit rather than describe it in prose, and build the
requests from the same frame the reader just saw.

Three case studies had each written a private copy of this before it existed here, and the copies
had drifted: two of the three silently shrank the population when a configuration name was
mistyped. Selection is strict here for that reason.
"""

from __future__ import annotations

import json
from collections.abc import Iterable

import polars as pl
import yaml

from case_studies.utils.registry.specs import training_hash_from_spec
from utils.modeling import load_configs

from .contracts import ExecutionTier
from .model_planning import ModelPlan
from .models import ModelRequest, ResolvedModelRequest
from .workspace import Study

CATALOG_COLUMNS = ("family", "label", "config_name", "model_class", "params")
REQUEST_COLUMNS = ("family", "label", "config_name")


def _format_params(params: dict | None) -> str:
    if not params:
        return "defaults"
    return ", ".join(f"{key}={value}" for key, value in params.items())


def _setup_labels(study: Study) -> dict:
    setup_path = study.root / "config" / "setup.yaml"
    return (yaml.safe_load(setup_path.read_text()) or {}).get("labels") or {}


def primary_label(study: Study) -> str:
    # 中文说明
    # 案例交易所依据的标签，按 ``config/setup.yaml`` 中的声明确定。
    #
    # 拟合全部已声明标签的笔记本需要选定一个标签作为比较排序的依据。主标签对应策略章节实际用于交易的预测期限。统一从这里读取，避免各份笔记本自行解析 ``setup.yaml`` 而得到不一致的结果。
    """The label the case study trades, as ``config/setup.yaml`` declares it.

    Notebooks that fit every declared label need one of them to order a comparison by, and the
    primary is the horizon the strategy chapters trade. Reading it here rather than re-parsing
    ``setup.yaml`` in each notebook keeps the answer the same everywhere it is asked.
    """
    name = _setup_labels(study).get("primary")
    if not name:
        raise ValueError(f"{study.case_study} declares no labels.primary in setup.yaml")
    return str(name)


def sweep_labels(study: Study) -> tuple[str, ...]:
    # 中文说明
    # 参数扫描拟合的标签，依次是 ``labels.primary`` 和 ``labels.variants``。
    """The labels the sweep fits: ``labels.primary`` then ``labels.variants``, in that order."""
    labels = _setup_labels(study)
    primary = labels.get("primary")
    if not primary:
        raise ValueError(f"{study.case_study} declares no labels.primary in setup.yaml")
    ordered = [str(primary)]
    ordered += [str(name) for name in (labels.get("variants") or []) if str(name) != primary]
    return tuple(ordered)


def declared_labels(study: Study, family: str) -> tuple[str, ...]:
    # 中文说明
    # 返回既属于参数扫描、又在其训练菜单中声明了 ``family`` 的标签，按菜单文件的顺序排列。
    #
    # 两处配置各有作用。``config/setup.yaml`` 指定参数扫描拟合哪些标签；训练菜单指定对于*某个标签*需要拟合什么。只遍历菜单目录会将两件事混为一谈。以 ``sp500_options`` 为例，``02_labels`` 会写出四个固定期限标签，供 ``03_financial_features``、``05_evaluation`` 和 ``90_ic_diagnostic`` 读取，所以这四个标签仍保留完整的菜单。但 ``setup.yaml`` 已于 2026-05-17 将它们从参数扫描中移除。若误将有菜单的标签都视为已声明的扫描对象，笔记本拟合的线性配置会由 28 组变成 140 组，还会把这四个扫描范围外的标签预测发布进 ``12_backtest`` 筛选的候选集合。
    #
    # 其余八个案例的扫描标签与菜单标签完全一致，因此其成员不受影响。顺序仍按菜单文件排列，不改用 ``setup.yaml`` 的顺序。因为候选集合的哈希依据有序成员列表计算，重排会改变所有已发布集合的标识，使下一次运行不得不提供 ``supersedes`` 替代声明。如果扫描标签的菜单未声明 ``family``，则跳过它；各标签可以声明不同的模型族。
    """The sweep labels whose training menu declares ``family``, in menu-file order.

    Two files have a say and they mean different things. ``config/setup.yaml`` says which labels
    the sweep fits; a training menu says what to fit *for* a label. Reading the menu directory
    alone conflated them: ``sp500_options`` keeps full menus for four fixed-horizon labels that
    ``02_labels`` writes for ``03_financial_features``, ``05_evaluation`` and ``90_ic_diagnostic``
    to read, and that ``setup.yaml`` dropped from the sweep on 2026-05-17. A notebook fitting
    every declared label would have fitted 140 linear configurations instead of 28, and published
    four out-of-sweep labels' predictions into the population ``12_backtest`` selects over.

    The other eight case studies declare exactly the labels their menus do, so the membership is
    unchanged there. The order stays menu-file order rather than moving to ``setup.yaml`` order:
    a population's hash is computed over its members as an ordered list, so re-ordering would
    give every already-published population a new identity and make its next run demand a
    ``supersedes``. A sweep label whose menu does not declare ``family`` is skipped rather than
    raising - not every label declares every family.
    """
    menu_dir = study.root / "config" / "training"
    if not menu_dir.is_dir():
        raise FileNotFoundError(f"{study.case_study} has no training menus: {menu_dir}")
    in_sweep = set(sweep_labels(study))
    labels = []
    for path in sorted(menu_dir.glob("*.yaml")):
        if path.stem not in in_sweep:
            continue
        menu = yaml.safe_load(path.read_text()) or {}
        if menu.get(family):
            labels.append(path.stem)
    if not labels:
        raise ValueError(f"no sweep label of {study.case_study} declares {family!r} in {menu_dir}")
    return tuple(labels)


def narrows_declared_catalog(study: Study, family: str, configs: pl.DataFrame) -> bool:
    # 中文说明
    # 判断 ``configs`` 的成员集合是否与 ``family`` 已声明的完整目录中的成员集合不同。
    #
    # 如果一次运行缩小了成员范围，它所声明的模型总体就与正式总体不同，必须以自己的名称发布。仅比较行数不足以判断成员是否相同。``sp500_options`` 保留了四份扫描范围之外的菜单，每份都包含与正式菜单完全相同的 28 个线性模型配置和 15 个 GBM 配置。因此，使用 ``LABELS=["fwd_ret_5d"]`` 时，行数会与正式菜单相同，所声明的成员却完全不同。为此，实际比较的是 ``(label, config_name)`` 配对的集合。
    """Whether ``configs`` is less than the complete declared ``family`` catalog.

    A run that narrows the member set declares a different population from the canonical one and
    must publish under its own name. Comparing row counts is not enough: ``sp500_options`` keeps
    four out-of-sweep menus with exactly the 28 linear and 15 GBM configurations the canonical
    menu has, so ``LABELS=["fwd_ret_5d"]`` would match on count while declaring an entirely
    different set of members. The comparison is therefore over ``(label, config_name)`` pairs.
    """
    declared = load_model_configs(study, family)
    return set(zip(configs["label"], configs["config_name"], strict=True)) != set(
        zip(declared["label"], declared["config_name"], strict=True)
    )


def load_model_configs(
    study: Study,
    family: str,
    *,
    labels: Iterable[str] | None = None,
    config_names: Iterable[str] | None = None,
) -> pl.DataFrame:
    # 中文说明
    # 以可查看的 Polars 数据行返回 ``study`` 已声明的 ``family`` 候选集合。
    #
    # ``labels`` 默认包括所有在训练菜单中声明了该模型族的标签。因此成员会随菜单变化而更新，无须另存一份常量并与菜单同步。
    #
    # ``config_names`` 用于选择子集。若所请求的标签没有声明指定名称，就抛出异常。配置名拼错必须能被发现，否则流程会悄悄拟合一个缩小的集合。
    """Return the declared ``family`` population for ``study`` as visible Polars rows.

    ``labels`` defaults to every label whose training menu declares the family, so the population
    follows the menus instead of a constant that has to be kept in step with them.

    ``config_names`` selects a subset and raises on any name the requested labels do not declare.
    A mistyped configuration must fail rather than quietly fit a smaller population.
    """
    requested = tuple(labels) if labels is not None else declared_labels(study, family)
    selected = set(config_names) if config_names is not None else None

    rows: list[dict] = []
    declared: set[str] = set()
    for label in requested:
        for config in load_configs(study.case_study, label, family, case_dir=study.root):
            name = str(config["config_name"])
            declared.add(name)
            if selected is not None and name not in selected:
                continue
            rows.append(
                {
                    "family": family,
                    "label": label,
                    "config_name": name,
                    "model_class": str(config.get("model_class", "")),
                    "params": _format_params(config.get("params")),
                }
            )

    if selected is not None:
        unknown = sorted(selected - declared)
        if unknown:
            raise ValueError(
                f"{family!r} configurations not declared by labels {list(requested)}: {unknown}"
            )
    if not rows:
        raise ValueError(f"no declared {family!r} requests for labels {list(requested)}")
    return pl.DataFrame(rows).unique(subset=REQUEST_COLUMNS, maintain_order=True)


def model_requests(
    study: Study,
    catalog: pl.DataFrame,
    *,
    execution_tier: str | ExecutionTier = ExecutionTier.CANONICAL,
    overrides: dict | None = None,
    preview_reductions: dict | None = None,
    notebook: str | None = None,
) -> tuple[ModelRequest, ...]:
    # 中文说明
    # 为目录中的每一行生成一个尚未解析的请求。
    #
    # 只有标识列会传入请求，展示列专供读者查阅。
    #
    # ``notebook`` 是提交这些请求的笔记本名称（不含扩展名），记录在 ``runtime_provenance["notebook_path"]`` 中，以便追溯登记行由哪份笔记本产生。这是来源信息，传入它不会改变任何哈希。
    #
    # :meth:`ModelRequest.from_request` 默认从 ``study.entry_point`` 取值，两者回答的是同一问题。前者用此处的字段填充 ``notebook_path``，而 ``study.entry_point`` 会填入 ``training_runs.entry_point``；此前两处都传值的笔记本其实重复传了同一个字符串。若显式传入 ``notebook=``，仍以显式值为准。研究项目未指定入口时，仍然留空，以免登记一个错误的笔记本名称。
    """Build one unresolved request per catalog row.

    Only the identity columns reach the request; the display columns exist for the reader.

    ``notebook`` is the stem of the notebook submitting these requests, recorded as
    ``runtime_provenance["notebook_path"]`` so a registered row says which notebook produced it.
    It is provenance rather than identity, so passing it moves no hash.

    Defaulted from ``study.entry_point`` by :meth:`ModelRequest.from_request`, which is the same
    answer to the same question: that field fills ``training_runs.entry_point`` and this one
    fills ``notebook_path``, and a notebook that passed both said the same string twice. Passing
    ``notebook=`` still wins, and a study with no entry point still records nothing - a wrong
    notebook name is worse than an absent one.
    """
    missing = set(REQUEST_COLUMNS) - set(catalog.columns)
    if missing:
        raise ValueError(f"model catalog is missing {sorted(missing)}")
    tier = ExecutionTier(execution_tier)
    return tuple(
        study.model(
            **row,
            execution_tier=tier,
            overrides=dict(overrides or {}),
            preview_reductions=dict(preview_reductions or {}),
            notebook=notebook,
        )
        for row in catalog.select(*REQUEST_COLUMNS).iter_rows(named=True)
    )


def planned_model_plan(plan: ModelPlan) -> pl.DataFrame:
    # 中文说明
    # 展示每个计划请求将计算什么，同时避免把所需的底层数据全部保存在内存中。
    #
    # 它相当于供“先做计划、尚未解析请求”的笔记本使用的 :func:`resolved_model_plan`。大型面板必须走这条路：如果只是为了构造展示表，就把每个请求全部解析，所有配置已准备好的各折数据便会同时驻留内存。这里的所有信息直接从计划规格中读取，因此每组配置只需解析一次 JSON。
    #
    # 表中唯一少的是 `eligible_entities` 列。统计实体数量需要持有符合条件的各行键值，这正是计划流程要节省的内存。原来用这一列检查的，是请求是否悄悄缩小了资产范围。如今 `eligible_rows` 和符合条件样本的摘要一起承担这项检查；资产范围一变，这两项也会变化。
    """Show what each planned request will compute, without holding what it will compute it from.

    This is :func:`resolved_model_plan` for a notebook that plans rather than resolves, which is
    what a large panel must do: resolving every request to build the table holds every
    configuration's prepared folds at once. Everything here is read out of the planned
    specification, so the table costs one JSON parse per configuration.

    It has no `eligible_entities` column, and that is the one difference. An entity count needs the
    eligibility keys themselves, which is exactly the memory the planning path avoids. The check
    that column existed for - a request that silently narrowed its universe - is carried by
    `eligible_rows` and the eligibility digest, which move whenever the universe does.
    """
    rows = []
    for spec_json in dict.fromkeys(member.spec_json for member in plan.members):
        spec = json.loads(spec_json)
        computation = spec.get("computation", spec)
        expected = computation["expected_prediction_keys"]
        folds = computation["cv"]["folds"]
        rows.append(
            {
                "family": spec["family"],
                "label": spec["label"],
                "config_name": spec.get("config_name"),
                "task": (computation.get("task") or {}).get("type", "regression"),
                "feature_count": len(computation.get("feature_names") or []),
                "eligible_rows": expected["n_rows"],
                "folds": expected["n_folds"],
                "validation_start": min(fold["val_start"] for fold in folds),
                "validation_end": max(fold["val_end"] for fold in folds),
                "checkpoints": len(computation["checkpoint_schedule"]),
                "execution_tier": spec["execution_tier"],
                "training_hash": training_hash_from_spec(spec),
            }
        )
    return pl.DataFrame(rows).sort("label", "family", "config_name")


def resolved_model_plan(resolved_requests: Iterable[ResolvedModelRequest]) -> pl.DataFrame:
    # 中文说明
    # 在实际计算之前，展示每个已解析的请求究竟将计算什么。
    #
    # 已声明的目录列出请求了哪些模型，而这里列出各请求最终解析出的数据、分折、检查点和验证窗口。如果某个请求悄悄缩小了资产范围或分折范围，只有在这里才看得出来。
    """Show what each resolved request will actually compute, before it computes it.

    The declared catalog says which models were asked for; this says which data, folds,
    checkpoints and validation window each one resolved to. A request that silently narrowed its
    universe or its folds is visible here and nowhere else.
    """
    rows = []
    for request in resolved_requests:
        computation = request.spec.get("computation", request.spec)
        expected = request._context.expected_keys
        entity = next(
            (column for column in ("symbol", "product") if column in expected.columns), None
        )
        fold = next((column for column in ("fold", "fold_id") if column in expected.columns), None)
        if entity is None or fold is None:
            raise ValueError("resolved model eligibility has no entity or fold key")
        timestamps = expected.get_column("timestamp")
        rows.append(
            {
                "family": request.family,
                "label": request.spec["label"],
                "config_name": request.spec.get("config_name"),
                "task": (computation.get("task") or {}).get("type", "regression"),
                "feature_count": len(computation.get("feature_names") or []),
                "eligible_entities": expected.get_column(entity).n_unique(),
                "eligible_rows": expected.height,
                "eligible_dates": timestamps.n_unique(),
                "folds": expected.get_column(fold).n_unique(),
                "validation_start": timestamps.min(),
                "validation_end": timestamps.max(),
                "checkpoints": len(computation["checkpoint_schedule"]),
                "execution_tier": request.spec["execution_tier"],
                "training_hash": request.identity,
            }
        )
    return pl.DataFrame(rows).sort("label", "family", "config_name")
