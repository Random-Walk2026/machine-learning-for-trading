from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from case_studies.utils.causal import classify_refutation
from case_studies.utils.registry.specs import (
    IDENTITY_VERSION,
    SUPPORTED_IDENTITY_VERSIONS,
    training_hash_from_spec,
)
from case_studies.utils.registry.store import current_causal_identities

from .adapters import get_adapter, registered_adapters
from .contracts import ExecutionTier

if TYPE_CHECKING:
    from .workspace import Study


def _has_causal_runs(db: sqlite3.Connection) -> bool:
    # 中文说明
    # 检查这个注册库中是否存在该表。
    #
    # 如果发布版建立时还没有运行过因果分析，其注册库中就没有 ``causal_runs`` 表。在 SELECT 中引用不存在的表会报错，不会返回空结果。下方的回退逻辑正是为了读取这些较早的注册库，所以应在这里检查表是否存在。
    """Whether this registry has the table at all.

    A release seeded before any causal run holds a registry with no ``causal_runs`` in it, and
    naming an absent table in a SELECT is an error rather than an empty result. Reaching those
    registries is the point of the fallback below, so the check belongs with it.
    """
    return (
        db.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'causal_runs'"
        ).fetchone()
        is not None
    )


def _registry_paths(study: Study, tier: ExecutionTier) -> list[Path]:
    # 中文说明
    # 在这一执行层级查询因果结果时要读取的注册库，按由近及远的顺序排列。
    #
    # 正式层级（canonical）也包括发布版。在发布版上打开新工作区时，本地 ``run_log`` 起初是空的，直到有内容写入。此时，已发布的正式结果只能在发布版注册库中找到。
    """Registries a causal lookup at this tier reads, nearest first.

    Canonical includes the release: a workspace opened over one holds an empty ``run_log`` until
    something is written into it, so a released canonical result is only ever found there.
    """
    roots = [study.storage_root(tier)]
    if tier is ExecutionTier.CANONICAL and study.release_case_root != study.root:
        roots.append(study.release_case_root)
    return [path for path in (root / "run_log" / "registry.db" for root in roots) if path.is_file()]


@dataclass(frozen=True)
class CausalResult:
    study: Study
    hash: str
    spec: dict[str, Any]
    metrics: dict[str, Any]
    execution_tier: str

    @classmethod
    def one(
        cls,
        study: Study,
        *,
        label: str,
        execution_tier: str = "canonical",
    ) -> CausalResult:
        # 中文说明
        # 根据声明的标签和执行层级，解析出唯一的因果结果。
        """Resolve one causal result by declared label and execution tier."""
        tier = ExecutionTier(execution_tier)

        def _current(db_path: Path) -> list[str]:
            with sqlite3.connect(db_path) as db:
                if not _has_causal_runs(db):
                    return []
                # 这里的推导规则与 register_causal_run 写入时的检查共用。当初写了两份，一小时之内便得出了不同的判断。具体后果是，写入端认为存在歧义而拒绝登记，读取端却根本看不到这个歧义。
                return current_causal_identities(db, label=label, tier=tier.value)

        # 按顺序找到的第一个同时具有所需标识和执行层级的注册库，直接决定结果。如果合并多个注册库，工作区按修正后的输入重新推导出的结果，就会与发布版中原有的结果被视为两个同时有效的标识，从而遭到拒绝。反过来，如果只要找到同标签的任意一行就停止，工作区中旧标识对应的过时记录，又会遮住发布版中的当前结果。
        current: list[str] = []
        for db_path in _registry_paths(study, tier):
            current = _current(db_path)
            if current:
                break
        if len(current) != 1:
            hint = ""
            if len(current) > 1:
                hint = (
                    f" ({', '.join(current)}). A refit left more than one live, and none of "
                    "them says which it retires - re-register the newer with SUPERSEDES_CAUSAL "
                    "naming the older."
                )
            raise ValueError(
                f"causal selection for {label!r} resolved to {len(current)} identities{hint}"
            )
        return cls.open(
            study,
            current[0],
            include_preview=tier is ExecutionTier.PREVIEW,
        )

    @classmethod
    def open(
        cls,
        study: Study,
        causal_hash: str,
        *,
        include_preview: bool = False,
    ) -> CausalResult:
        roots = [(study.root, ExecutionTier.CANONICAL.value)]
        # 在发布版上新建工作区时，本地 `run_log` 是空的，所以由发布版登记的正式产物只存在于发布版中。预测目录和回测目录都已叠加读取发布版。这里若没有相同的回退逻辑，预览运行就找不到所请求的正式因果结果。
        release_root = study.release_case_root
        if release_root != study.root:
            roots.append((release_root, ExecutionTier.CANONICAL.value))
        if include_preview and study.output_root is not None:
            roots.insert(
                0,
                (
                    study.output_root / ".preview" / study.case_study,
                    ExecutionTier.PREVIEW.value,
                ),
            )
        for root, namespace in roots:
            db_path = root / "run_log" / "registry.db"
            if not db_path.is_file():
                continue
            with sqlite3.connect(db_path) as db:
                if not _has_causal_runs(db):
                    continue
                # `refutation_n_successful` 列是在一次数据库迁移中加入的。此处读取刻意避开了会触发迁移的打开方式，因为用户只要求查看注册库，读取时改写表结构实际上是一次写操作。如果查询无条件引用这列，任何在加列前写成的注册库都会触发 OperationalError。偏偏 `run_resolved_causal_request` 的缓存探测只捕获 KeyError，异常会直接传出，本可触发迁移的登记写入也就不会发生。重新运行笔记本仍会在同一个地方失败。
                columns = {
                    row[1] for row in db.execute("PRAGMA table_info(causal_runs)").fetchall()
                }
                draws_column = (
                    "refutation_n_successful"
                    if "refutation_n_successful" in columns
                    else "NULL AS refutation_n_successful"
                )
                placebo_column = (
                    "refutation_placebo_json"
                    if "refutation_placebo_json" in columns
                    else "NULL AS refutation_placebo_json"
                )
                placebo_t_column = (
                    "refutation_placebo_t_json"
                    if "refutation_placebo_t_json" in columns
                    else "NULL AS refutation_placebo_t_json"
                )
                frozen_column = (
                    "refutation_frozen_fraction"
                    if "refutation_frozen_fraction" in columns
                    else "NULL AS refutation_frozen_fraction"
                )
                covariance_column = (
                    "covariance_type" if "covariance_type" in columns else "NULL AS covariance_type"
                )
                row = db.execute(
                    "SELECT n_obs, dml_effect, dml_se_hac, p_value_hac, naive_effect, "
                    f"confounding_bias_pct, refutation_p, {draws_column}, spec_json, "
                    f"{placebo_column}, {placebo_t_column}, {frozen_column}, "
                    f"{covariance_column} "
                    "FROM causal_runs WHERE causal_hash = ?",
                    (causal_hash,),
                ).fetchone()
            if row is None:
                continue
            spec = json.loads(row[8])
            tier = str(spec.get("execution_tier", namespace))
            return cls(
                study=study,
                hash=causal_hash,
                spec=spec,
                metrics={
                    "n_obs": row[0],
                    "dml_effect": row[1],
                    "dml_se_hac": row[2],
                    "p_value_hac": row[3],
                    "naive_effect": row[4],
                    "confounding_bias_pct": row[5],
                    "refutation_p": row[6],
                    "refutation_n_successful": row[7],
                    # 这里保存计算 refutation_p 所用的各次抽样结果。读者可以据此画出置换分布，不必对着一张并不存在的图作说明。如果已有该列，但运行时间早于该列引入，则返回空列表而非 None，调用方只需检查一种情况。
                    "placebo_effects": json.loads(row[9]) if row[9] else [],
                    # 自从改用 t 统计量校正，这些才是实际用于计算 refutation_p 的抽样值。如果为空，说明该行的 p 值仍是用原始 theta 按旧方法算出的，会低估不确定性。置换之后，控制变量无法再预测处理变量，所以其残差保留了自身的方差。第二阶段因而除以一个较大的数，无论原先是否真的存在效应，各次安慰剂检验的 theta 都会被压向零。调用方若要画出据以判定的分布，应使用这里的抽样值，而非 `placebo_effects`。抽样值缺失时，应明确说明。
                    "placebo_t_stats": json.loads(row[10]) if row[10] else [],
                    # 这是反驳检验自身的警告要求读者结合 p 值一起看的诊断量。读者只能从这里取得它，因为警告只在拟合时出现，重新运行如果命中缓存，就不会再次拟合。如果列不存在，或反驳检验没有记录该值，应返回 None 而非 0.0。零表示置换改变了每一行，与“不知道改变了多少行”含义截然不同。
                    "placebo_frozen_fraction": row[11],
                    # 记录 dml_se_hac 来自哪一种估计器，即“driscoll_kraay”“newey_west”或“failed”。None 表示写入该行时，还没有记录所用估计器。事后无法还原，因为回退路径曾使用稳健估计的名称返回 HC0 的值，逐位完全相同，存下来的字段无法将两者区分开。
                    "covariance_type": row[12],
                    # 在这里统一推导，所有读取者都能按同一条规则得出相同结论。单凭 p 值，看不出已有抽样次数是否足以让检验拒绝原假设。如果调用方只重新套用一个阈值，就会把原本只是检验功效不足的运行报告成“Fails”。抽样次数未知也有同样的问题，只是又往前了一步。加列之前写入的记录在这里取 NULL，只看 p 值分类，恰好会给出本段推导旨在避免的结论。次数未知时，不下结论。
                    "refutation_class": (
                        classify_refutation(row[6], row[7])
                        if row[6] is not None and row[7] is not None
                        else None
                    ),
                },
                execution_tier=tier,
            )
        raise KeyError(f"unknown causal result {causal_hash!r}")

    @property
    def complete(self) -> bool:
        # 中文说明
        # 判断该行是否包含这次运行原本需要产出的所有结果。
        #
        # 如果要求进行反驳检验，相关结果也应计入。若大部分安慰剂重新拟合都失败，登记时 ``refutation_p`` 和抽样次数都为空。把这种记录当作完整结果会产生两种后果，从这行记录本身却看不出来。一是读者端会把空值拿去格式化或作除法。更严重的是，运行器此后的每一次缓存探测都会返回这一行，于是首次失败也成了最后一次拟合，再也不会重新计算缺失的反驳检验。
        #
        # ``n_placebo`` 要从规格中读取，不能从指标反推，因为“本来就没有要求做反驳检验”和“要求做了却没有结果”在数据列中看起来完全相同，却是两种不同的情况。如果配置声明不做安慰剂检验，即便没有 p 值，结果也是完整的。如果声明要做一百次，就必须有 p 值。
        #
        # 判断依据是 p 值，刻意不要求 ``refutation_n_successful``。这一列是数据库迁移时新增的，又列在 ``MIGRATION_BACKFILLED_COLUMNS`` 中，所以在加列之前写入的行，无论当时实际运行了什么，该列都为 NULL。如果硬性要求它存在，就会把表结构的历史误当成反驳检验缺失，让所有迁移前的记录都显得不完整，并把已有结果的运行再次送去拟合。读取者如果要用次数推导 p 值的下限或给出结论，应自行处理次数缺失的情况，``refutation_class`` 已经这样做了。
        """Whether this row holds everything the run it records was asked to produce.

        The refutation is part of that whenever one was asked for. A run whose placebo
        refits mostly failed registers with a null ``refutation_p`` and a null draw
        count, and calling that complete has two consequences, neither visible at the
        row: a reader formats and divides nulls, and - worse - the runner's cache probe
        serves this row to every later run, so the first failure is also the last fit.
        Nothing after it ever recomputes the refutation that went missing.

        ``n_placebo`` is read from the spec rather than inferred from the metrics,
        because "no refutation was asked for" and "one was asked for and did not arrive"
        are different states that look identical in the columns. A configuration
        declaring no placebos is complete without a p-value; one declaring a hundred is
        not.

        The p-value is the test, and ``refutation_n_successful`` deliberately is not.
        That column arrived with a migration and is listed in
        ``MIGRATION_BACKFILLED_COLUMNS``, so a row written before it existed carries NULL
        there whatever its run did. Requiring it would read a schema fact as a missing
        refutation and declare every pre-migration row incomplete, which is the opposite
        error: it would send runs back to refit results that are already on record. A
        reader that needs the count - to derive the p-value's floor, or a verdict - has
        to handle its absence itself, which is what ``refutation_class`` already does.
        """
        refutation = (self.spec.get("computation") or {}).get("refutation") or {}
        requested = int(refutation.get("n_placebo") or 0)
        return (
            self.spec.get("identity_version") in SUPPORTED_IDENTITY_VERSIONS
            and self.metrics.get("n_obs", 0) > 0
            and self.metrics.get("dml_effect") is not None
            and self.metrics.get("dml_se_hac") is not None
            and (requested == 0 or self.metrics.get("refutation_p") is not None)
        )


@dataclass(frozen=True)
class ResolvedCausalRequest:
    study: Study
    method: str
    spec: dict[str, Any]
    _context: Any
    # 此字段与规格并列，刻意放在规格之外。标识描述的是实际拟合了什么，而此次运行取代哪个早期标识，描述的是注册库中的关系。如果把后者写进规格，所有声明了前一标识的运行都会改变自身的哈希。这样，重新拟合虽然取代了一行，自己却不再是它所声称的那条结果。
    supersedes: str | None = None

    @property
    def identity(self) -> str:
        return training_hash_from_spec(self.spec)

    def run(self) -> CausalResult:
        module = get_adapter("causal", self.method)
        runner = getattr(module, "run_resolved_causal_request", None)
        if runner is None:
            raise NotImplementedError(f"{self.method!r} has no shared causal runner")
        result = runner(self.study, self.spec, self._context, supersedes=self.supersedes)
        if not isinstance(result, CausalResult):
            raise TypeError(
                f"{self.method!r} runner returned {type(result).__name__}, not CausalResult"
            )
        return result


@dataclass(frozen=True)
class CausalRequest:
    study: Study
    method: str
    label: str
    config_name: str
    overrides: dict[str, Any]
    execution_tier: ExecutionTier
    preview_reductions: dict[str, Any]
    supersedes: str | None = None
    # 提交此请求的笔记本，供 `runtime_provenance["notebook_path"]` 使用。此字段仅记录来源。`registry/specs.py:_V2_PROVENANCE_FIELDS` 将其排除在因果标识之外，所以两个笔记本若提交相同分析，仍会得到同一个哈希。它回答的是哪个笔记本生成了这一行；`entry_point` 无法回答，因为它记录的是所有因果笔记本共用的模块（`case_studies.utils.causal`）。
    notebook: str | None = None

    @classmethod
    def from_request(cls, study: Study, request: dict[str, Any]) -> CausalRequest:
        supported = {
            "method",
            "label",
            "config_name",
            "overrides",
            "execution_tier",
            "preview_reductions",
            "supersedes",
            "notebook",
        }
        unknown = set(request) - supported
        if unknown:
            raise ValueError(f"unsupported causal request fields: {sorted(unknown)}")
        missing = {"method", "label"} - set(request)
        if missing:
            raise ValueError(f"causal request is missing fields: {sorted(missing)}")
        method = str(request["method"])
        available = {binding.name for binding in registered_adapters("causal")}
        if method not in available:
            raise ValueError(f"unsupported causal method {method!r}")
        tier = ExecutionTier(request.get("execution_tier", ExecutionTier.CANONICAL))
        reductions = dict(request.get("preview_reductions") or {})
        if tier is ExecutionTier.PREVIEW and not reductions:
            raise ValueError("preview causal requests must declare every reduction")
        if tier is ExecutionTier.CANONICAL and reductions:
            raise ValueError("canonical causal requests cannot declare preview reductions")
        return cls(
            study=study,
            method=method,
            label=str(request["label"]),
            config_name=str(request.get("config_name", method)),
            overrides=dict(request.get("overrides") or {}),
            execution_tier=tier,
            preview_reductions=reductions,
            supersedes=(str(request["supersedes"]) if request.get("supersedes") else None),
            # 与 `model_requests` 出于同一原因，从研究对象中取默认值。`entry_point` 和 `notebook_path` 回答的是同一个问题，笔记本若同时传入两者，就得把同一字符串写两遍。
            notebook=(str(request["notebook"]) if request.get("notebook") else study.entry_point),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "label": self.label,
            "config_name": self.config_name,
            "overrides": dict(self.overrides),
            "execution_tier": self.execution_tier.value,
            "preview_reductions": dict(self.preview_reductions),
            "notebook": self.notebook,
        }
        # 特意不放入 `supersedes`，因为解析器用这个字典构造规格，而规格要参与哈希。允许放入 `notebook`，依据的也是同一个原则。解析器按名称读取各字段，并且只用明确列出的一组键来构造 `computation`。因此，这一步未读取的请求键不可能进入哈希。`notebook` 被放入 `provenance`，而来源信息不参与标识计算。

    def resolve(self) -> ResolvedCausalRequest:
        module = get_adapter("causal", self.method)
        resolver = getattr(module, "resolve_causal_request", None)
        if resolver is None:
            raise NotImplementedError(f"{self.method!r} has no shared causal resolver")
        spec, context = resolver(self.study, self.as_dict())
        if spec.get("identity_version") != IDENTITY_VERSION:
            raise ValueError("causal resolver did not produce the current identity version")
        if spec.get("resolved_spec_schema") != "ml4t.resolved-spec/v1":
            raise ValueError("causal resolver did not produce the resolved-spec schema")
        if spec.get("execution_tier") != self.execution_tier.value:
            raise ValueError("causal resolver changed the execution tier")
        return ResolvedCausalRequest(self.study, self.method, spec, context, self.supersedes)

    def run(self) -> CausalResult:
        return self.resolve().run()


def causal_supersedes(
    study: Study,
    declaration: str | None,
    label: str,
    *,
    labels: list[str] | None = None,
    execution_tier: str = "canonical",
) -> str | None:
    # 中文说明
    # 只有当本注册库中存在所声明的前一标识时，才传入该标识。
    #
    # 笔记本若在因果标识变化后重新拟合，必须说明它取代了哪个标识，否则 ``_enforce_causal_supersedes`` 会拒绝写入，此时双重机器学习（DML）拟合和每一次安慰剂重新拟合的计算成本都已付出。于是，作者把哈希写进了受版本控制的源码，但这对其他人就不适用了。``run_log/`` 在 Git 的忽略清单中，读者克隆仓库后没有任何因果记录，指定一个不存在的前一标识，同样会在付出全部计算成本后，恰好在登记的同一步失败。作者的修复便成了读者遇到的问题。
    #
    # 改成运行时通过参数传入映射，在这里也行不通。因为 ``run-production-notebook.sh`` 执行时不覆盖参数，来源检查要求直接、干净地执行当前提交的笔记本。因此，仅通过覆盖参数才能得到的值，永远无法取得该运行的来源认证。
    #
    # 对照注册库解析，才能让同一份已提交的声明对两者都适用。如果本注册库已有该标签的当前标识，便传入哈希；如果没有，如刚克隆的仓库，则不传入。:func:`case_studies.research.population.population_supersedes` 对总体哈希使用的也是这条规则，理由相同。
    #
    # 解析本身仍由 :func:`supersedes_for` 负责；此处只判断解析出的值是否适用。如果声明指向当前笔记本不会拟合的标签，仍会在拟合之前由解析函数报错。
    """The declared predecessor, offered only where this registry holds it.

    A notebook that has refit under a changed causal identity must name the identity it
    retires, or ``_enforce_causal_supersedes`` refuses the write - after the DML fit and every
    placebo refit have been paid for. So the hash is committed source, and then it is wrong for
    everyone who is not the author: ``run_log/`` is gitignored, a reader's clone holds no causal
    rows at all, and naming a predecessor that does not exist fails at exactly the same place,
    after exactly the same computation. The author's fix becomes the reader's bug.

    Passing the mapping as a run-time parameter instead does not work here, because
    ``run-production-notebook.sh`` executes with no parameter overrides - the provenance gate
    requires the committed notebook to be the current source executed clean - so a value that
    only ever arrives as an override can never be stamped.

    Resolving it against the registry is what makes one committed declaration right for both.
    The hash is offered when this registry holds a current identity for the label, and withheld
    when it does not, which is the clean clone. It is the same rule
    :func:`case_studies.research.population.population_supersedes` applies to a population hash,
    for the same reason.

    Parsing is still :func:`supersedes_for`: this only decides whether the parsed value applies.
    A declaration naming a label the notebook does not fit still raises there, before the fit.
    """
    declared = supersedes_for(declaration, label, labels=labels)
    if not declared:
        return None
    tier = ExecutionTier(execution_tier)
    db_path = study.storage_root(tier) / "run_log" / "registry.db"
    if not db_path.is_file():
        return None
    # 使用注册库自身的超时设置，与 `population_supersedes` 的做法一致。五秒很短，有并发写入时，即便是正常的锁竞争，也足以触发 `database is locked`。
    db = sqlite3.connect(str(db_path), timeout=120.0)
    try:
        db.execute("PRAGMA busy_timeout = 60000")
        try:
            current = current_causal_identities(db, label=label, tier=tier.value)
        except sqlite3.OperationalError as error:
            if "no such table" not in str(error):
                # 锁超时、输入输出错误、迁移到一半的表结构，都不能作为注册库中没有因果标识的证据。若误以为这是一个干净的克隆而不传前一标识，笔记本就会先付出 DML 拟合和全部安慰剂重新拟合的成本，最后在登记时因为未指定前一标识而被拒绝。
                raise
            # 整张因果结果表都不存在。对读者刚克隆的仓库而言，这其实是常态。理由与 `population_supersedes` 相同。
            return None
    finally:
        db.close()
    return declared if declared in current else None


def supersedes_for(
    declaration: str | None, label: str, *, labels: list[str] | None = None
) -> str | None:
    # 中文说明
    # 从笔记本参数中读取某个标签被取代的因果标识。
    #
    # 重新拟合会给同一标签产生第二个正式标识，而 ``CausalResult.one`` 必须将标签解析到唯一的标识。因此，这次运行必须说明要取代哪一个。Papermill 以字符串形式传递参数，声明可以有三种形式。空字符串表示不取代任何标识，拟合本身必须保证最终只剩一个当前标识。只拟合一个标签的笔记本可以传入单独的因果哈希。拟合多个标签时，则传入一个将标签映射到哈希的 JSON 对象。
    #
    # 如果给当前笔记本不会拟合的标签声明了哈希，就说明标签很可能写错了。若把它当作空操作，运行会继续，却不会取代任何标识，最终登记失败。因此应在这里报错，避免徒然付出拟合成本。
    """Read one label's superseded causal identity out of a notebook parameter.

    A refit produces a second canonical identity for the same label and
    ``CausalResult.one`` resolves a label to exactly one, so the run has to say which
    identity it retires. Papermill passes parameters as strings, so the declaration is
    one of three things: empty, meaning nothing is being retired and the fit must leave
    a single current identity on its own; a bare causal hash, for a notebook that fits
    one label; or a JSON object mapping label to hash, for one that fits several.

    A hash declared for a label the notebook does not fit is a typo rather than a
    no-op - the run would proceed, retire nothing, and fail at registration - so it
    raises here, before the fit is paid for.
    """
    text = (declaration or "").strip()
    if not text:
        return None
    if text.startswith("{"):
        try:
            mapping = json.loads(text)
        except json.JSONDecodeError as error:
            raise ValueError(
                f"SUPERSEDES_CAUSAL is not valid JSON: {text!r}. Give a bare causal hash "
                f'for a single-label notebook, or {{"<label>": "<hash>"}} for several.'
            ) from error
        if not isinstance(mapping, dict):
            raise ValueError(
                f"SUPERSEDES_CAUSAL must be an object mapping label to hash, got {text!r}"
            )
        known = set(labels) if labels is not None else None
        if known is not None:
            unknown = sorted(set(mapping) - known)
            if unknown:
                raise ValueError(
                    f"SUPERSEDES_CAUSAL names {unknown}, which this notebook does not fit. "
                    f"It fits {sorted(known)}."
                )
        value = mapping.get(label)
        return str(value) if value else None
    if labels is not None and len(labels) > 1:
        raise ValueError(
            f"SUPERSEDES_CAUSAL is a bare hash but this notebook fits {sorted(labels)}. "
            f'Use {{"<label>": "<hash>"}} so each label retires its own identity.'
        )
    return text
