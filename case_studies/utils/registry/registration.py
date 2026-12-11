# 中文说明
# 用于登记训练运行、预测集以及回测运行的函数。
"""Registration functions for training runs, prediction sets, and backtest runs."""

from __future__ import annotations

import json
import logging
import os
import shutil
import sqlite3
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .specs import (
    SUPPORTED_IDENTITY_VERSIONS,
    _hashable_strategy_spec,
    _validate_spec,
    backtest_hash_from_parts,
    build_training_spec,
    canonical_json,
    prediction_hash_from_parts,
    project_training_identity,
    training_hash_from_spec,
)
from .store import (
    _backtest_dir,
    _case_dir,
    _git_hash,
    _infer_stage,
    _open_registry,
    _prediction_dir,
    _save_json,
    _save_parquet,
    _timestamps_as_utc,
    _training_dir,
    _upsert_wide_metrics,
    _utc_now,
    causal_identities_retired,
    current_causal_identities,
)

logger = logging.getLogger(__name__)

VALID_PREDICTION_SPLITS = frozenset({"validation", "holdout"})

# 这些列由数据库模式迁移新增，因此不可变记录即使从未被修改，也可能缺少它们。其他列为 NULL 时一律不补值。具体补写处的注释说明了为什么“允许为空”不同于“由迁移新增”。
MIGRATION_BACKFILLED_COLUMNS = frozenset(
    {
        "refutation_n_successful",
        "refutation_placebo_json",
        "refutation_placebo_t_json",
        "refutation_frozen_fraction",
        "covariance_type",
    }
)
MAX_PREDICTION_STD_RATIO = 100.0


def _atomic_save_json(path: Path, data: dict) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        _save_json(temporary, data)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _sampling_reduced(spec_json: str | None) -> bool:
    # 中文说明
    # 判断父训练运行是否声明了缩减采样。
    #
    # 每个模型族都会记录 ``computation.sampling``，且各自写入表示“未缩减”的值：若参数按个数计就记 0，若参数是比例则记 1.0。``deep_learning.py``、``gbm.py``、``linear.py``、``tabular_dl.py`` 和 ``latent_factors/adapter.py`` 都会构造该字典，而且在重建锁定请求前，已分别按相同结构进行比较。其他值表示预览抽取的样本少于该运行声明的数量。
    """Whether the parent training run declared a sampling reduction.

    Every family records ``computation.sampling`` and each writes its own no-op
    value into it: a count reads 0 and a fraction reads 1.0 when nothing was
    reduced (``deep_learning.py``, ``gbm.py``, ``linear.py``, ``tabular_dl.py``
    and ``latent_factors/adapter.py`` each build the dict, and each already
    compares against exactly that shape before reconstructing a locked request).
    Anything else means a preview drew less than the run declares.
    """
    if not spec_json:
        return False
    try:
        computation = json.loads(spec_json).get("computation")
    except (TypeError, ValueError):
        return False
    sampling = (computation or {}).get("sampling") if isinstance(computation, dict) else None
    if not isinstance(sampling, dict):
        return False
    for key, value in sampling.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        if value != (1.0 if key.endswith("_frac") else 0):
            return True
    return False


def _artifacts_mapping(artifacts: object) -> dict[str, str]:
    # 中文说明
    # 将 ``{name: {"sha256": ...}}`` 展平为映射，剔除没有固定任何内容的记录。
    #
    # 这里与 :func:`_files_mapping` 一样，也去掉 ``sha256:`` 前缀。带前缀的摘要与裸摘要永远无法匹配，如果不处理，检查就会悄然放行这样的运行。九个实际登记库的 3,359 条记录全部使用裸摘要，因此此改动目前不改变结果。但 ``darts_forecasting.py`` 已按 ``{"dataset": ..., "sha256": f"sha256:{...}"}`` 的形式构造记录，而 ``tests/fixture_registry.py`` 早在委托本函数处理之前，就已为这种结构去掉前缀。
    """``{name: {"sha256": ...}}`` as a flat mapping, dropping records that pin nothing.

    The ``sha256:`` prefix is stripped here as well as in :func:`_files_mapping`, because a
    prefixed digest compared against a bare one can never match and the guard would pass such
    a run in silence. All 3,359 records in the nine live registries are bare, so this changes
    nothing today - but ``darts_forecasting.py`` already builds a record as
    ``{"dataset": ..., "sha256": f"sha256:{...}"}``, and ``tests/fixture_registry.py`` has
    been stripping the prefix on this shape since before it delegated here.
    """
    if not isinstance(artifacts, dict):
        return {}
    return {
        str(name): str(record["sha256"]).removeprefix("sha256:")
        for name, record in sorted(artifacts.items())
        if isinstance(record, dict) and record.get("sha256")
    }


# : 潜在因子适配器中的若干 ``files`` 角色名其实指向同一份产物。
# : 检查按名称逐项比较，因此即使读取范围再广，``evaluation_label`` 和 ``eval_label`` 也不会彼此比较：同一文件被固定两次，实际一次也没有交叉核对。加入这一处理之前曾对九个实际登记库测量：唯一的实例是 ``us_firm_characteristics/fwd_class_1m``，其中四次潜在因子运行按 ``evaluation_label`` 固定 04c53aa6a847，gbm、linear 和 tabular_dl 运行则按 ``eval_label`` 固定同一 SHA。每个标签内部，评估标签的 SHA 均一致，因此合并角色名称不会拒绝当前可登记的任何运行。
_FILES_ROLE_ALIASES = {"evaluation_label": "eval_label"}


def _files_mapping(files: object) -> dict[str, str]:
    # 中文说明
    # 把由 ``{role, sha256}`` 构成的 ``files`` 列表转换为同样的映射，以角色为键。
    #
    # 去掉 ``sha256:`` 前缀，使潜在因子运行固定的摘要可以与其他模型族记录的裸摘要比较。若角色出现在 ``_FILES_ROLE_ALIASES`` 中，则改用其他模型族采用的名称。两条记录命名同一角色，说明规格有缺陷，并不代表合法的第二个版本，因此不能让后一条悄悄覆盖前一条。
    """A ``files`` list of ``{role, sha256}`` as the same mapping, keyed by role.

    The ``sha256:`` prefix is stripped so a latent run's pin compares against the bare digest
    every other family records, and a role in ``_FILES_ROLE_ALIASES`` is renamed to the word
    the other families use. Two records naming one role would be a spec defect rather than a
    legitimate second vintage, so the later one is not allowed to win silently.
    """
    if not isinstance(files, list):
        return {}
    mapping: dict[str, str] = {}
    for record in files:
        if not isinstance(record, dict):
            continue
        role, sha = record.get("role"), record.get("sha256")
        if not role or not sha:
            continue
        digest = str(sha).removeprefix("sha256:")
        name = _FILES_ROLE_ALIASES.get(str(role), str(role))
        if mapping.setdefault(name, digest) != digest:
            raise ValueError(
                f"input_data_spec.files pins two shas for role {role!r}: "
                f"{mapping[name]} and {digest}"
            )
    return dict(sorted(mapping.items()))


def _input_artifact_shas(spec: dict | str | None) -> dict[str, str]:
    # 中文说明
    # 读取训练规格为每项输入产物固定的整文件 sha256。
    #
    # 生成端会写出三种结构，因此三种都要读。过去只读取一种，导致 1,156 个已登记运行中有 119 个根本未核查输入文件版本：
    #
    # - ``computation.input_data_spec.artifacts``：``gbm``、``linear`` 和 ``tabular_dl`` 根据 ``mds.input_lineage`` 构建的结构。
    # - ``computation.input_data_spec.input_data_spec.artifacts``：``deep_learning`` 以 ``{"input_data_spec": mds.input_lineage, ...}`` 构建载荷（``case_studies/utils/deep_learning.py``），同样的映射因此多嵌套了一层。它是嵌套层级的偏差，所表达的约定相同。
    # - ``computation.input_data_spec.files``：这是由 ``{role, sha256}`` 构成的列表，摘要带 ``sha256:`` 前缀，潜在因子适配器采用这种记录方式。
    #
    # 全部读取后，``_enforce_input_artifact_vintage`` 才能覆盖其声称检查的运行总体。在扩展读取范围前曾对九个实际登记库测量：新增可读的 119 个运行没有引入会被规则拒绝的冲突；它们固定的每个（标签，产物）组合内部早已一致。此项改动扩大今后的检查范围，不会追溯性地拒绝任何已登记的运行。
    """The whole-file sha256 a training spec pins per input artifact.

    Three shapes, because the producers write three and reading only one left 119 of the
    1,156 registered runs vintage-checked by nothing at all:

    - ``computation.input_data_spec.artifacts``, what ``gbm``, ``linear`` and ``tabular_dl``
      build from ``mds.input_lineage``.
    - ``computation.input_data_spec.input_data_spec.artifacts``. ``deep_learning`` builds its
      payload as ``{"input_data_spec": mds.input_lineage, ...}``
      (``case_studies/utils/deep_learning.py``), so the same mapping ends up one level down.
      A nesting slip, not a different contract.
    - ``computation.input_data_spec.files``, a list of ``{role, sha256}`` with a ``sha256:``
      prefix, which is what the latent adapter records.

    Reading all three is what makes ``_enforce_input_artifact_vintage`` cover the population
    it claims to. Measured across the nine live registries before the widening landed: the
    119 newly-read runs introduce no conflict the rule would refuse - every (label, artifact)
    pair they pin already agrees with itself - so this changes what is checked from here on
    without retroactively refusing anything already registered.
    """
    if isinstance(spec, str):
        try:
            spec = json.loads(spec)
        except (TypeError, ValueError):
            return {}
    if not isinstance(spec, dict):
        return {}
    computation = spec.get("computation")
    if not isinstance(computation, dict):
        return {}
    input_data_spec = computation.get("input_data_spec")
    if not isinstance(input_data_spec, dict):
        return {}
    if mapping := _artifacts_mapping(input_data_spec.get("artifacts")):
        return mapping
    nested = input_data_spec.get("input_data_spec")
    if isinstance(nested, dict) and (mapping := _artifacts_mapping(nested.get("artifacts"))):
        return mapping
    return _files_mapping(input_data_spec.get("files"))


def _registered_artifact_shas(db, *, label: str) -> dict[str, set[str]]:
    # 中文说明
    # 按产物名称，找出 *label* 下已登记运行在拟合时所用的各个 SHA。
    #
    # 范围限制在标签以内，因为名称 ``label`` 指向 ``labels/<label>.parquet``，不同标签本就对应不同文件。若只按名称跨标签比较，每个合法运行都会被拒绝。对于案例范围内共用的产物（``financial``、``model_based``），缩小范围并无影响，因为一个案例用相同文件拟合其各个标签；即使某个案例没有共享这些文件，按标签判断也才恰当。
    """Per artifact name, the shas the runs already registered for *label* were fitted on.

    Scoped to the label because the name ``label`` addresses ``labels/<label>.parquet``:
    across labels those are different files by design, so a name-only comparison would
    refuse every legitimate run. The case-study-wide artifacts (``financial``,
    ``model_based``) are unaffected by the narrowing - a case study fits its labels from the
    same files - and where one ever does not, the per-label answer is the right one.
    """
    shas: dict[str, set[str]] = {}
    for (spec_json,) in db.execute("SELECT spec_json FROM training_runs WHERE label = ?", (label,)):
        for name, sha in _input_artifact_shas(spec_json).items():
            shas.setdefault(name, set()).add(sha)
    return shas


def _declared_artifact_supersessions(db, *, artifact_name: str, sha256: str) -> set[str]:
    # 中文说明
    # 沿更替链向前追溯，返回已声明由 *sha256* 取代的 *artifact_name* 的所有历史 SHA。
    #
    # 需要的是完整的前代链。第二次有意重新生成产物会形成链条：C 取代 B，而 B 已取代 A。运行总体中仍有用 A 拟合的记录，因为更替声明只规定未来运行使用哪个版本，不会删除使用旧版本的运行。如果只读取一条边，就还得要求 C 声明取代 A，但 :func:`declare_artifact_supersession` 会拒绝这项声明：A 已指明继任者为 B，一个 SHA 只能有一个继任者。如此一来，整条链无法登记，报错还会要求提供一个根本不允许提交的声明。
    """Every sha *sha256* is declared to replace for *artifact_name*, following the chain back.

    Ancestry, not one edge. A second deliberate regeneration produces a chain - C replaces
    B, which already replaced A - and the population still holds runs fitted on A, because
    a declaration retires a vintage for future runs and does not delete the runs that used
    it. Reading one edge would demand that C also declare it supersedes A, which
    :func:`declare_artifact_supersession` refuses: A already names B as its successor, and a
    sha has one. So the chain would be unregisterable and the error would name the
    declaration that cannot be made.
    """
    predecessors: dict[str, set[str]] = {}
    for successor, superseded in db.execute(
        "SELECT sha256, supersedes_sha256 FROM artifact_supersessions WHERE artifact_name = ?",
        (artifact_name,),
    ):
        predecessors.setdefault(str(successor), set()).add(str(superseded))
    retired: set[str] = set()
    frontier = [sha256]
    while frontier:
        for predecessor in predecessors.get(frontier.pop(), ()):
            if predecessor not in retired:
                retired.add(predecessor)
                frontier.append(predecessor)
    return retired


def _enforce_input_artifact_vintage(db, spec: dict) -> None:
    # 中文说明
    # 若同一产物的版本不同，新的运行不能直接加入基于旧版本拟合的运行总体。
    #
    # 一次训练运行用整文件 sha256 固定其输入，随后根据磁盘上的实际文件拟合，原先没有任何逻辑比较二者。重新生成阶段 03 或 04 的产物后，下一次运行就会带着一个此前所有成员都未用过的版本登记。整个过程没有提示；之后除非有人手动对比登记库与磁盘，否则可能始终发现不了版本混用。
    #
    # 这类情形不仅可能发生，而且确实发生过。2026-09-07，`fx_pairs` 有 138 次训练运行固定同一个 `model_based` SHA，但磁盘上没有任何文件匹配该 SHA。同日稍后重新推导，才恢复了原来的字节内容。两次变化都未触发报告；如果在中间登记一次拟合，它就会拿着其他成员从未用过的版本加入该总体。
    #
    # 在这里拒绝，代价才小。每条路径都在拟合前执行 `register_training_run`，因此运行会在变化尚可撤销时停止，避免先把不同版本混入同一总体。
    #
    # 有意替换产物是合法操作，所以提供显式替代声明。:func:`declare_artifact_supersession` 记录新 SHA 取代了哪个旧 SHA，这与总体变化时指出被取代的快照、第二个因果标识指出退役的旧标识采用相同原则。每个发生分歧的 SHA 都必须声明；若登记库已有两个版本，不能用一项声明只处理其中一部分。
    """A run may not join a population fitted on a different vintage of the same artifact.

    A training run pins its inputs by whole-file sha256 and then fits on whatever is on
    disk, and nothing compares the two. Regenerate a stage-03 or stage-04 artifact and the
    next run registers against a vintage no prior member of that population was fitted
    under - and it is silent, so the mixture is found later by comparing the registry to the
    disk by hand, if at all.

    The state this catches is reachable and was reached. On 2026-09-07 `fx_pairs` held 138
    training runs pinning one `model_based` sha while no file on disk carried it; a
    re-derivation later the same day put those bytes back. Nothing reported either change,
    and a fit registered in between would have joined that population under a vintage no
    other member was fitted on.

    Refusing here is what makes it cheap: `register_training_run` runs before the fit on
    every path, so the run stops at the moment the change can still be undone rather than
    after a population has been mixed.

    Superseding an artifact on purpose is a legitimate operation, so the refusal has a
    declared override rather than a bypass: :func:`declare_artifact_supersession` records
    which sha the new one replaces, the same way a changed population names the snapshot it
    supersedes and a second causal identity names the one it retires. Every diverging sha
    must be declared, so a declaration cannot half-cover a registry that already holds two
    vintages.
    """
    label = spec.get("label")
    incoming = _input_artifact_shas(spec)
    if not incoming or not label:
        return
    for conflict in input_artifact_vintage_conflicts(db, label=str(label), incoming=incoming):
        raise ValueError(conflict.message)


@dataclass(frozen=True)
class ArtifactVintageConflict:
    # 中文说明
    # 单个产物：磁盘上的版本未被运行总体使用，也没有更替声明淘汰相关旧版本。
    """One artifact whose on-disk vintage the population does not carry and nothing retires."""

    artifact_name: str
    label: str
    sha256: str
    undeclared: tuple[str, ...]
    message: str


def input_artifact_vintage_conflicts(
    db, *, label: str, incoming: dict[str, str]
) -> list[ArtifactVintageConflict]:
    # 中文说明
    # 以返回值形式给出 :func:`_enforce_input_artifact_vintage` 原本会抛出的各项拒绝原因。
    #
    # 将判断与抛异常分开，使得整条任务链排队前就能提出同样的问题。拒绝只会耗费一次启动，无须承担拟合成本，因为每条路径都在拟合前执行 ``register_training_run``。但这仍会让任务链启动十秒后就停下；在 ``scripts/check_input_artifact_vintage.py`` 出现以前，这次中止本身就是唯一的预警。
    #
    # 预检必须调用本函数。如果预检自行重新实现比较规则，它就可能与正式规则产生分歧；当预检通过、登记却被拒绝时，预检比没有还糟，因为它给一条注定无法运行的链开了绿灯。
    """The refusals :func:`_enforce_input_artifact_vintage` would raise, as values.

     Separated from the raise so the same question can be asked BEFORE a chain is queued.
     The refusal costs a launch rather than a fit - ``register_training_run`` runs ahead of
     the fit on every path - but it still stops the chain ten seconds in, and until
     ``scripts/check_input_artifact_vintage.py`` existed the only warning was that stop
    .

     The pre-flight has to ask THIS function rather than its own version of the comparison.
     A check that re-implements the rule can disagree with it, and a pre-flight that passes
     where registration refuses is worse than no pre-flight: it is a green light for a chain
     that will not run.
    """
    conflicts: list[ArtifactVintageConflict] = []
    registered = _registered_artifact_shas(db, label=label)
    for name, sha in incoming.items():
        known = registered.get(name)
        if not known or sha in known:
            # 没有可比较的既有记录，或本次运行拟合所用的版本与总体已使用的版本一致。
            continue
        undeclared = sorted(
            known - _declared_artifact_supersessions(db, artifact_name=name, sha256=sha)
        )
        if not undeclared:
            continue
        conflicts.append(
            ArtifactVintageConflict(
                artifact_name=name,
                label=label,
                sha256=sha,
                undeclared=tuple(undeclared),
                message=(
                    f"input artifact {name!r} on disk hashes {sha}, but every training run "
                    f"registered for label {label!r} was fitted on "
                    f"{undeclared if len(undeclared) > 1 else undeclared[0]}. "
                    f"Registering this run would put two vintages of one artifact in the same "
                    f"population with nothing recording it. If the artifact was regenerated on "
                    f"purpose, declare it: declare_artifact_supersession(case_study, {name!r}, "
                    f"sha256={sha!r}, supersedes_sha256={undeclared[0]!r}). If it was not, the "
                    f"artifact on disk is not the one this population was built from - restore "
                    f"it rather than fitting on it."
                ),
            )
        )
    return conflicts


def declare_artifact_supersession(
    case_study: str,
    artifact_name: str,
    *,
    sha256: str,
    supersedes_sha256: str,
    case_dir: Path | None = None,
) -> None:
    # 中文说明
    # 记录 *sha256* 有意替代 *artifact_name* 原有的 *supersedes_sha256*。
    #
    # 这是 :func:`_enforce_input_artifact_vintage` 接受的显式更替声明。作者有意再生阶段 03 或 04 的产物时，只需调用一次，指明要退役的 SHA，此后读取新文件的运行即可正常登记。
    #
    # 校验方式与 ``declare_causal_supersedes`` 相同，原因也相同：作者要手工调用该函数，从错误消息中复制哈希。若前代哈希抄错，必须拒绝，不能记录。若被指明的 SHA 从未被任何已登记运行用于拟合，声明不可能解除任何阻塞，却会留在登记库里，仿佛确实发生过更替。
    #
    # ``scripts/record_artifact_supersession.py`` 在新产物的*伴随文件*中记录相关的另一项事实，即替换后哪些折保持不变；成功时调用本函数，因此作者一次操作能留下两种记录。二者各有用途：伴随文件回答用旧文件拟合的锁定运行能否借新文件重建，若替换并非按折保留旧内容的扩展，就会拒绝。本声明则回答新的训练运行能否加入用旧版本拟合的总体，而恰在伴随文件路径拒绝时，这个问题仍须回答。该声明应保存在登记库，因为使用它的检查运行于登记阶段，此时规格包含 SHA，却没有产物路径。
    """Record that *sha256* deliberately replaces *supersedes_sha256* for *artifact_name*.

    The override for :func:`_enforce_input_artifact_vintage`. An author who regenerates a
    stage-03 or stage-04 artifact on purpose calls this once, naming the sha being retired,
    and every later run reading the new file registers normally.

    Validated the way ``declare_causal_supersedes`` is, and for the same reason: this is a
    function an author calls by hand with a hash copied out of an error message, so a
    mistyped predecessor must be refused rather than recorded. A declaration naming a sha no
    registered run was fitted on cannot unblock anything and would sit in the registry
    reading as though it had.

    ``scripts/record_artifact_supersession.py`` records the neighbouring fact in the new
    artifact's *sidecar* - which folds came through the replacement unchanged - and calls
    this function when it succeeds, so one author action leaves both records. The two are
    not interchangeable: the sidecar answers whether a lock fitted on the old file can be
    reconstructed against the new one, and refuses a replacement that is not a fold-wise
    extension; this answers whether a new training run may join a population fitted on the
    old vintage, which is a live question exactly when the sidecar route refuses. The
    registry is where this one belongs because the guard that reads it runs at registration
    time, where a spec carries shas and no artifact paths.
    """
    if sha256 == supersedes_sha256:
        raise ValueError(f"artifact {artifact_name!r} cannot supersede itself ({sha256})")
    if case_dir is None:
        case_dir = _case_dir(case_study)
    db = _open_registry(case_dir)
    try:
        pinned = {
            sha
            for (spec_json,) in db.execute("SELECT spec_json FROM training_runs")
            for name, sha in _input_artifact_shas(spec_json).items()
            if name == artifact_name
        }
        if supersedes_sha256 not in pinned:
            raise ValueError(
                f"no training run in {case_study}'s registry was fitted on "
                f"{artifact_name!r} at {supersedes_sha256}, so there is nothing to "
                f"supersede. Registered: {sorted(pinned) or 'none'}."
            )
        existing = db.execute(
            "SELECT sha256 FROM artifact_supersessions "
            "WHERE artifact_name = ? AND supersedes_sha256 = ?",
            (artifact_name, supersedes_sha256),
        ).fetchone()
        if existing is not None:
            if existing[0] != sha256:
                raise ValueError(
                    f"artifact {artifact_name!r} already declares {existing[0]} supersedes "
                    f"{supersedes_sha256}; {sha256} cannot also supersede it"
                )
            return
        db.execute(
            "INSERT INTO artifact_supersessions "
            "(artifact_name, sha256, supersedes_sha256, declared_at) VALUES (?, ?, ?, ?)",
            (artifact_name, sha256, supersedes_sha256, _utc_now()),
        )
        db.commit()
    finally:
        db.close()


def _resolved_prediction_label(
    case_study: str, training_hash: str, label: str | None, case_dir: Path
) -> str | None:
    # 中文说明
    # 确定生成预测集时使用的标签，以父训练运行的标签为准，并与调用方提供的值核对。
    #
    # `training_runs.label` 是权威来源且总是存在。调用方省略标签很常见，不构成错误。所有模型族经 `publish_predictions` 进入此处，该接口的 `label` 是可选参数，实际上没有任何模型族运行器会传入它。
    #
    # 若调用方传入与父运行不符的标签，就拒绝。若让参数优先，就会给产物标上其自身训练运行从未拟合过的标签，读取该列的覆盖范围检查便会接受错误声明、拒绝正确声明。引入该列原本就是为了发现此类错误，否则只会把错误向上转移一层。
    """The label a prediction set was produced under: its parent run's, checked against the caller's.

    `training_runs.label` is authoritative and always present, so a caller that does not pass
    one is not an error - it is the common case, and every family reaches this through
    `publish_predictions`, whose `label` is optional. No family runner passes one.

    A caller that passes a label the parent run disagrees with is refused rather than
    believed. Letting the argument win would stamp the artifact with a label its own
    training run was not fitted under, and the coverage guard reading that column would
    then accept the wrong declaration and refuse the right one - which is the mistake this
    column exists to catch, made one layer up.
    """
    registered = None
    try:
        db = _open_registry(case_dir)
        try:
            row = db.execute(
                "SELECT label FROM training_runs WHERE training_hash = ?", (training_hash,)
            ).fetchone()
        finally:
            db.close()
    except sqlite3.Error:
        registered = None
    else:
        registered = row[0] if row and row[0] else None
    if label and registered and label != registered:
        raise ValueError(
            f"predictions of training run {training_hash} are being published as {label!r}, "
            f"but that run is registered against label {registered!r} in {case_study}. One of "
            f"the two is wrong, and stamping the artifact with either would record a "
            f"declaration the other contradicts."
        )
    return label or registered


def _prediction_frame_label(predictions) -> str | None:
    # 中文说明
    # 返回 *predictions* 明确注明的唯一标签；未注明则返回 ``None``。
    """The single label *predictions* states, or ``None`` where it states none."""
    from case_studies.utils.artifact_digest import PREDICTION_LABEL_COLUMN

    if predictions is None or PREDICTION_LABEL_COLUMN not in getattr(predictions, "columns", ()):
        return None
    import polars as pl

    frame = predictions if isinstance(predictions, pl.DataFrame) else pl.from_pandas(predictions)
    present = sorted(
        str(value) for value in frame.get_column(PREDICTION_LABEL_COLUMN).unique().drop_nulls()
    )
    if len(present) > 1:
        raise ValueError(f"prediction frame carries labels {present}, which is more than one")
    return present[0] if present else None


def _without_prediction_label(predictions, label: str | None):
    # 中文说明
    # 以测量内容时使用的形式返回 *predictions*：去除表示生成时使用了何种标签的列。
    #
    # 标签是登记库已在父训练运行记录的常量，描述的是数据框自身，并非其待测内容。因此 `artifact_digest` 不计入它，在该列出现前记录的所有摘要也依然有效。`schema_json` 必须遵循一致的约定；如果记录时模式不含该列，写出的 Parquet 却带有它，读回并重新登记时，发布产物就无法通过自己的不可变性检查。恢复登记或重放登记时都会这样读回再登记。
    #
    # 若数据框声明的标签与发布请求矛盾，此处拒绝，而不是悄然删除标签列，因为两者对实际拟合对象的描述已经不一致。
    """*predictions* as its content is measured: without the label it was produced under.

    The label is a constant the registry already holds on the parent training run, so it is
    data about the frame rather than part of it - which is why `artifact_digest` excludes it
    and why every digest recorded before the column existed stays valid. `schema_json` has
    to agree: recording a schema without the column while writing a parquet that has it
    makes the published artifact fail its own immutability check when it is read back and
    re-registered, which is what a resumed or replayed registration does.

    A frame that states a label the publication contradicts is refused here rather than
    silently stripped, because the two are then telling different stories about what was
    fitted.
    """
    from case_studies.utils.artifact_digest import PREDICTION_LABEL_COLUMN

    stated = _prediction_frame_label(predictions)
    if stated is None:
        return predictions
    if label and stated != label:
        raise ValueError(
            f"prediction frame carries label(s) ['{stated}'] and is being published as {label!r}"
        )
    import polars as pl

    if isinstance(predictions, pl.DataFrame):
        return predictions.drop(PREDICTION_LABEL_COLUMN)
    return predictions.drop(columns=[PREDICTION_LABEL_COLUMN])


def _with_prediction_label(predictions, label: str | None):
    # 中文说明
    # 在待发布的预测数据框写入 *label*，让它能表明自身对应的标签声明。
    #
    # 覆盖范围检查以标签的结果跨度确定检查范围。过去数据框不记录它由哪个标签生成，如果调用方拿某个变体的预测去核对案例的主标签，就会得到一个很小、看似合理却完全虚假的缺口。`crypto_perps_funding` 上的缺口是两个交易时段；当观测数据框恰为声明范围的子集时，这一方向的差异不会显现。发现该问题后，若数据框自身的 `label` 不一致，`coverage.py` 就会拒绝，但它要读的那一列过去从未实际写入。
    #
    # 之所以在此写入，是因为所有模型族的发布都经由这条路径。之所以最后才写，是因为对数据框的所有测量（覆盖范围、`schema_json`、产物摘要）都应排除该列。:func:`_without_prediction_label` 已先移除调用方传入的数据中可能已有的标签列；若其值与此次发布的标签不符，则已拒绝。
    """Stamp *label* onto a published prediction frame, so it states its own declaration.

    A coverage check is sized by the label's outcome horizon, and the frames carried no
    record of which label produced them, so a caller checking a variant's predictions against
    the case study's primary label got a small, plausible, entirely spurious gap - two
    sessions on `crypto_perps_funding`, invisible in the direction that makes the observed
    frame a subset of the declaration. `coverage.py` has refused a
    frame whose own `label` disagrees since that was found; the column it reads was never
    written.

    Written here because this is the one path every family publishes through, and last,
    because everything that measures the frame - coverage, `schema_json`, the artifact
    digest - measures it without this column. :func:`_without_prediction_label` has already
    taken any column the caller supplied off, and refused it if it disagreed with the label
    being published under.
    """
    import polars as pl

    from case_studies.utils.artifact_digest import PREDICTION_LABEL_COLUMN

    if predictions is None or not label:
        return predictions
    if PREDICTION_LABEL_COLUMN in predictions.columns:
        present = sorted(
            str(value)
            for value in predictions.get_column(PREDICTION_LABEL_COLUMN).unique().drop_nulls()
        )
        if present and present != [label]:
            raise ValueError(
                f"prediction frame carries label(s) {present} and is being published as {label!r}"
            )
        return predictions
    return predictions.with_columns(pl.lit(label, dtype=pl.String).alias(PREDICTION_LABEL_COLUMN))


def _validate_prediction_dispersion(predictions, *, refuse: bool = True) -> None:
    # 中文说明
    # 若预测集中任一折的评分尺度明显不合理，就拒绝该集。
    #
    # 边界有意定得很宽。九个生产登记库中共分析了 8,090 个数值有限的折，在低于故障群体的各折中，最大比值为 72.72。已知发散的折从 187.41 一直延伸到 9.22e39。秩相关对评分尺度不敏感，检测不出这种故障。
    #
    # 如果运行声明了缩减采样或处于预览档，``refuse`` 为假。该比值将评分尺度与标签尺度比较，但只有拟合收敛后才能反映模型情况。在此之前，分子由权重初始化和输入尺度决定，分母只由标签决定，因此商更多地反映标签的量级。使用 CI 测试夹具时，一种序列预设从 2,000 个窗口的样本中抽取一个含 2,048 个窗口的批次，并只做两步优化，此时无法谈论拟合已经发散。能通过这里检查的八个案例，是因为其标签量级接近 1e-2，而非因为模型已收敛。这类运行仍计算并记录比值，供读者查看，但不会据此拒绝。
    #
    # 无论属于哪种运行，评分不是有限数都要拒绝。这一缺陷与拟合进度无关；无论成因如何，NaN 评分都会破坏该预测集在下游的每一次读取。
    """Reject a prediction set with an implausible score scale on any fold.

    The bound is deliberately wide. Across 8,090 finite folds in the nine
    production registries, the largest fold below the failure population was
    72.72. The known divergent folds started at 187.41 and extended to
    9.22e39. Rank correlation cannot detect this failure because it is invariant
    to score scale.

    ``refuse`` is false for a run that declared a sampling reduction or a preview
    tier. The ratio compares the score scale to the label scale, and that says
    something about the fit only once the fit has converged: before then the
    numerator is set by weight initialization and the input scale, the
    denominator by the label alone, so the quotient tracks the label's magnitude
    rather than the model's behaviour. Under the CI fixture a sequence preset
    draws one batch of 2,048 windows from a 2,000-window sample and takes two
    optimizer steps, which is not a fit that can have diverged; the eight case
    studies that pass there do so because their labels sit near 1e-2, not
    because anything about them converged. The ratio is still computed and
    logged on such a run, so the number stays visible; it does not refuse.

    A non-finite score is refused either way. That failure does not depend on how
    far a fit progressed, and a NaN score breaks every downstream read of the
    prediction set whatever produced it.
    """
    import math

    import polars as pl

    if not isinstance(predictions, pl.DataFrame):
        predictions = pl.from_pandas(predictions)

    fold_col = _detect_fold_col(predictions)
    y_true_col, y_score_col = _detect_score_cols(predictions)
    if fold_col is None or not {y_true_col, y_score_col}.issubset(predictions.columns):
        return

    typed = predictions.lazy().select(
        pl.col(fold_col).alias("fold"),
        pl.col(y_true_col).cast(pl.Float64, strict=False).alias("actual"),
        pl.col(y_score_col).cast(pl.Float64, strict=False).alias("score"),
    )
    fold_health = (
        typed.group_by("fold")
        .agg(
            pl.len().alias("n_total"),
            pl.col("score").is_finite().sum().alias("n_finite"),
        )
        .collect()
    )
    invalid_folds = []
    for row in fold_health.iter_rows(named=True):
        n_invalid = row["n_total"] - row["n_finite"]
        if n_invalid:
            invalid_folds.append(f"fold {row['fold']}: {n_invalid} non-finite score(s)")
    if invalid_folds:
        raise ValueError(
            "Refusing to register predictions with a non-finite fold: " + "; ".join(invalid_folds)
        )

    dispersion = (
        typed.filter(pl.col("actual").is_finite() & pl.col("score").is_finite())
        .group_by("fold")
        .agg(
            pl.len().alias("n"),
            pl.col("actual").std().alias("actual_std"),
            pl.col("score").std().alias("score_std"),
        )
        .collect()
    )

    violations = []
    for row in dispersion.iter_rows(named=True):
        actual_std = row["actual_std"]
        score_std = row["score_std"]
        if row["n"] < 2 or actual_std is None or actual_std <= 0 or score_std is None:
            continue
        ratio = float(score_std / actual_std)
        if not math.isfinite(ratio) or ratio > MAX_PREDICTION_STD_RATIO:
            violations.append(
                f"fold {row['fold']}: prediction dispersion ratio {ratio:.6g} "
                f"(score std {score_std:.6g} / target std {actual_std:.6g})"
            )

    if not violations:
        return
    detail = (
        f"the maximum allowed per-fold dispersion ratio is "
        f"{MAX_PREDICTION_STD_RATIO:g}: " + "; ".join(violations)
    )
    if not refuse:
        logger.warning(
            "Prediction dispersion exceeds the bound on a run that declared a reduction, so "
            "it is reported rather than refused; %s",
            detail,
        )
        return
    raise ValueError("Refusing to register predictions with a diverged fold; " + detail)


def clear_prediction_sets(
    case_study: str,
    training_hash: str,
    *,
    split: str = "validation",
    case_dir: Path | None = None,
) -> dict[str, int]:
    # 中文说明
    # 删除单个训练运行已存在的各处预测记录及其派生结果。
    #
    # 强制重训会复用确定性的训练哈希。先清理既有记录，可避免替代运行里没有的旧检查点重新混入基于登记库的排行榜。
    """Remove one training run's existing prediction surface and descendants.

    Forced retraining reuses the deterministic training hash. Clearing first
    prevents checkpoints that are absent from the replacement run from leaking
    back into registry-backed leaderboards.
    """
    if split not in VALID_PREDICTION_SPLITS:
        raise ValueError(f"invalid prediction split: {split!r}")
    if case_dir is None:
        case_dir = _case_dir(case_study)

    db = _open_registry(case_dir)
    try:
        prediction_hashes = [
            row[0]
            for row in db.execute(
                "SELECT prediction_hash FROM prediction_sets WHERE training_hash = ? AND split = ?",
                (training_hash, split),
            ).fetchall()
        ]
        if not prediction_hashes:
            return {"prediction_sets": 0, "backtest_runs": 0}

        placeholders = ",".join("?" for _ in prediction_hashes)
        backtest_hashes = [
            row[0]
            for row in db.execute(
                f"SELECT backtest_hash FROM backtest_runs "
                f"WHERE prediction_hash IN ({placeholders})",
                prediction_hashes,
            ).fetchall()
        ]
        if backtest_hashes:
            bt_placeholders = ",".join("?" for _ in backtest_hashes)
            db.execute(
                f"DELETE FROM backtest_paired_metrics WHERE challenger_hash IN ({bt_placeholders}) "
                f"OR benchmark_hash IN ({bt_placeholders})",
                (*backtest_hashes, *backtest_hashes),
            )
            db.execute(
                f"DELETE FROM cohort_metrics WHERE leader_hash IN ({bt_placeholders})",
                backtest_hashes,
            )
            db.execute(
                f"DELETE FROM backtest_fold_metrics WHERE backtest_hash IN ({bt_placeholders})",
                backtest_hashes,
            )
            db.execute(
                f"DELETE FROM backtest_metrics WHERE backtest_hash IN ({bt_placeholders})",
                backtest_hashes,
            )
            db.execute(
                f"DELETE FROM backtest_runs WHERE backtest_hash IN ({bt_placeholders})",
                backtest_hashes,
            )

        db.execute(
            f"DELETE FROM fold_metrics WHERE prediction_hash IN ({placeholders})",
            prediction_hashes,
        )
        db.execute(
            f"DELETE FROM prediction_metrics WHERE prediction_hash IN ({placeholders})",
            prediction_hashes,
        )
        db.execute(
            f"DELETE FROM prediction_coverage WHERE prediction_hash IN ({placeholders})",
            prediction_hashes,
        )
        db.execute(
            f"DELETE FROM prediction_sets WHERE prediction_hash IN ({placeholders})",
            prediction_hashes,
        )
        db.commit()
    finally:
        db.close()

    for backtest_hash in backtest_hashes:
        shutil.rmtree(_backtest_dir(case_dir, backtest_hash), ignore_errors=True)
    for prediction_hash in prediction_hashes:
        shutil.rmtree(_prediction_dir(case_dir, prediction_hash), ignore_errors=True)

    return {
        "prediction_sets": len(prediction_hashes),
        "backtest_runs": len(backtest_hashes),
    }


# ---------------------------------------------------------------------------
# 登记训练运行。
# ---------------------------------------------------------------------------


def register_training_run(
    case_study: str,
    spec: dict,
    *,
    entry_point: str | None = None,
    case_dir: Path | None = None,
    started_at: str | None = None,
    elapsed_s: float | None = None,
    runtime_provenance: dict | None = None,
) -> str:
    # 中文说明
    # 登记一次训练运行，并返回 training_hash。
    #
    # 参数
    # ----------
    # case_study : str
    #     案例标识，例如 "etfs"。
    # spec : dict
    #     定义运行标识、参与哈希计算的配置。至少须含 ``family``、``label`` 和 ``seed``。若省略 ``seed``，会自动填入 DEFAULT_SEED（42）。
    # entry_point : str, optional
    #     产生该运行的笔记本或脚本路径。
    # case_dir : Path, optional
    #     覆盖案例目录。
    # started_at : str, optional
    #     训练开始的 ISO 时间戳。
    # elapsed_s : float, optional
    #     训练运行实际经过的秒数。
    # runtime_provenance : dict, optional
    #     与可移植哈希分开记录的执行环境。
    """Register a training run. Returns training_hash.

    Parameters
    ----------
    case_study : str
        Case study ID (e.g. "etfs").
    spec : dict
        Identity-defining config (hashed). Must contain at least
        ``family``, ``label``, and ``seed``. If ``seed`` is omitted,
        DEFAULT_SEED (42) is injected automatically.
    entry_point : str, optional
        Notebook or script path that produced this run.
    case_dir : Path, optional
        Override case study directory.
    started_at : str, optional
        ISO timestamp when training started.
    elapsed_s : float, optional
        Wall-clock seconds for the training run.
    runtime_provenance : dict, optional
        Execution environment recorded separately from the portable hash.
    """
    if case_dir is None:
        case_dir = _case_dir(case_study)

    spec = _validate_spec(spec)
    t_hash = training_hash_from_spec(spec)
    spec_json_str = canonical_json(spec)
    # 默认值在这里提供，因为除了 `ResultsCatalog.register_training` 以外，此函数还有五个调用方，都未传此值。`started_at` 为 NULL 时，一行记录可能完全无法恢复运行时间信息：`elapsed_s` 稍后才由 `record_training_runtime` 填入，如果运行没走到那一步就会保持 NULL，若连开始时间都没有，就没有其他依据。2026-09-05 在当时的 nasdaq 登记库实测：13 条 linear 记录中有 13 条的这两个字段均为 NULL，它们的登记共跨越 3.1 秒。所有路径都在拟合前登记，因此对每条路径而言，“登记标识的时间”与“开始工作的时间”相差只有数秒。
    started_at = started_at or _utc_now()

    # 这项检查要放在两个分支之前，因为两个分支都先写文件后插入数据库：带版本的分支写不可变 spec.json，旧分支则无条件写同一文件。若需拒绝，必须在新版本的任何信息落盘前完成。走到这里的每一条路径都在拟合前登记，因此拒绝不会浪费训练时间。
    vintage_db = _open_registry(case_dir)
    try:
        _enforce_input_artifact_vintage(vintage_db, spec)
    finally:
        vintage_db.close()

    if spec.get("identity_version") in SUPPORTED_IDENTITY_VERSIONS:
        identity_version = int(spec["identity_version"])
        tier = spec.get("execution_tier")
        if tier not in {"canonical", "preview"}:
            raise ValueError("versioned training spec requires execution_tier canonical or preview")
        db = _open_registry(case_dir)
        try:
            existing = db.execute(
                "SELECT spec_json, identity_version, execution_tier FROM training_runs "
                "WHERE training_hash = ?",
                (t_hash,),
            ).fetchone()
            if existing is not None:
                existing_spec = json.loads(existing[0])
                if project_training_identity(existing_spec) != project_training_identity(
                    spec
                ) or existing[1:] != (identity_version, tier):
                    raise ValueError(f"immutable training identity conflict for {t_hash}")
                spec_path = _training_dir(case_dir, t_hash) / "spec.json"
                try:
                    artifact_spec = json.loads(spec_path.read_text())
                except (OSError, json.JSONDecodeError) as exc:
                    raise ValueError(
                        f"immutable training spec artifact conflict for {t_hash}"
                    ) from exc
                if artifact_spec != existing_spec:
                    raise ValueError(f"immutable training spec artifact conflict for {t_hash}")
                return t_hash

            train_dir = _training_dir(case_dir, t_hash)
            spec_path = train_dir / "spec.json"
            if spec_path.exists():
                try:
                    orphaned_spec = json.loads(spec_path.read_text())
                except (OSError, json.JSONDecodeError) as exc:
                    raise ValueError(
                        f"immutable training spec artifact conflict for {t_hash}"
                    ) from exc
                if orphaned_spec != spec:
                    raise ValueError(f"immutable training spec artifact conflict for {t_hash}")
            else:
                _atomic_save_json(spec_path, spec)
            if runtime_provenance is not None:
                runtime_path = train_dir / "runtime.json"
                if runtime_path.exists():
                    try:
                        orphaned_runtime = json.loads(runtime_path.read_text())
                    except (OSError, json.JSONDecodeError) as exc:
                        raise ValueError(
                            f"immutable training runtime artifact conflict for {t_hash}"
                        ) from exc
                    if orphaned_runtime != runtime_provenance:
                        raise ValueError(
                            f"immutable training runtime artifact conflict for {t_hash}"
                        )
                else:
                    _atomic_save_json(runtime_path, runtime_provenance)
            try:
                db.execute(
                    """
                    INSERT INTO training_runs
                    (training_hash, family, label, config_name, spec_json, created_at,
                     git_commit, entry_point, started_at, elapsed_s, runtime_json,
                     identity_version, execution_tier)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        t_hash,
                        spec["family"],
                        spec["label"],
                        spec.get("config_name"),
                        spec_json_str,
                        _utc_now(),
                        _git_hash(),
                        entry_point,
                        started_at,
                        elapsed_s,
                        canonical_json(runtime_provenance)
                        if runtime_provenance is not None
                        else None,
                        identity_version,
                        tier,
                    ),
                )
                db.commit()
            except Exception:
                db.rollback()
                raise
        finally:
            db.close()
        return t_hash

    # 写入 spec.json，它是定义标识的权威产物。
    train_dir = _training_dir(case_dir, t_hash)
    _save_json(train_dir / "spec.json", spec)
    if runtime_provenance is not None:
        _save_json(train_dir / "runtime.json", runtime_provenance)

    # 插入数据库。
    db = _open_registry(case_dir)
    try:
        db.execute(
            """
            INSERT OR REPLACE INTO training_runs
            (training_hash, family, label, config_name,
             spec_json, created_at, git_commit, entry_point,
             started_at, elapsed_s, runtime_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                t_hash,
                spec["family"],
                spec["label"],
                spec.get("config_name"),
                spec_json_str,
                _utc_now(),
                _git_hash(),
                entry_point,
                started_at,
                elapsed_s,
                canonical_json(runtime_provenance) if runtime_provenance is not None else None,
            ),
        )
        db.commit()
    finally:
        db.close()

    return t_hash


def record_training_runtime(
    case_study: str,
    training_hash: str,
    *,
    case_dir: Path | None = None,
    measured: dict,
) -> None:
    # 中文说明
    # 在已完成的训练运行对应记录上登记其实际开销。
    #
    # 训练运行先登记，再拟合，因为只有标识已存在，才能在其名下写入内容。原先没有后续步骤回填拟合开销，所以当前路径生成的每条记录中 ``training_runs.elapsed_s`` 均为 NULL。相应数值实际存于运行的 ``runtime.json``，但查询不会读取那里。若要按历史实测开销安排下一次运行，就需要这列，这也正是 ``reference/case-study-runtimes.md`` 的用途。
    #
    # ``measured`` 包含所采集的资源用量：实际经过的秒数、CPU 秒数、实际使用的核心数和峰值驻留内存。``elapsed_s`` 单独设列，便于查询，其余信息合并入 ``runtime_json``。
    #
    # 有意保留记录旁的 ``runtime.json`` 文件原样。它记录该次运行的固有描述；再次登记同一标识时会逐字节比较它。若将测量值写入，原本合法的重跑也会变成标识冲突。
    """Record what a completed training run cost, against the row it produced.

    A training run is registered before it is fitted, because the identity has to exist before
    anything can be written under it. Nothing then came back to say what the fit cost, so
    ``training_runs.elapsed_s`` was NULL on every row the current path produced while the value
    sat in the run's ``runtime.json`` where no query looks. Scheduling the next run from recorded
    cost - which is what ``reference/case-study-runtimes.md`` exists to do - needs the column.

    ``measured`` carries the resource capture: wall seconds, CPU seconds, cores actually used and
    peak resident memory. ``elapsed_s`` is promoted to its own column because that is what is
    queried; the rest is merged into ``runtime_json``.

    The ``runtime.json`` artifact beside the row is deliberately left alone. It records what the
    run *was* and is compared byte for byte when the same identity is registered again, so
    writing a measurement into it would turn a legitimate re-run into an identity conflict.
    """
    if not measured:
        return
    if case_dir is None:
        case_dir = _case_dir(case_study)
    elapsed = measured.get("elapsed_s")

    db = _open_registry(case_dir)
    try:
        row = db.execute(
            "SELECT runtime_json FROM training_runs WHERE training_hash = ?",
            (training_hash,),
        ).fetchone()
        if row is None:
            raise ValueError(f"no training run registered for {training_hash}")
        try:
            runtime = json.loads(row[0]) if row[0] else {}
        except json.JSONDecodeError:
            runtime = {}
        if not isinstance(runtime, dict):
            runtime = {}
        # 把测量值放入独立命名空间，以免与声明的来源字段冲突，同时便于读者区分运行预先声明了什么和最终实际消耗了什么。
        resources = dict(runtime.get("resources") or {})
        resources.update(measured)
        runtime["resources"] = resources
        db.execute(
            "UPDATE training_runs SET elapsed_s = ?, runtime_json = ? WHERE training_hash = ?",
            (
                float(elapsed) if elapsed is not None else None,
                canonical_json(runtime),
                training_hash,
            ),
        )
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def register_epoch_checkpoint(
    case_study: str,
    *,
    family: str,
    library: str,
    config_name: str,
    label: str,
    n_folds: int,
    n_epochs: int | None,
    best_epoch: int,
    ic_mean: float,
    predictions,
    extra_params: dict | None = None,
    learning_curves=None,
    feature_sets: list[str] | None = None,
    entry_point: str | None = None,
    started_at: str | None = None,
    elapsed_s: float | None = None,
    prediction_split: str = "validation",
    checkpoint_interval: int | None = None,
    spec_extra_params: dict | None = None,
    task_type: str = "regression",
    class_values: list | None = None,
    eval_col: str | None = None,
    training_spec: dict | None = None,
) -> str:
    # 中文说明
    # 共享的登记路径，按训练配置评估各轮检查点。
    #
    # ``tabular_dl`` 和 ``deep_learning`` 两个模型族都使用此路径。它们分别对每个配置执行前向滚动交叉验证，在验证切片给每个保存检查点的轮次评分，再把最佳检查点的预测登记为单个 prediction_set。其父 training_hash 的键包含*配置声明的* n_epochs，而非事后挑出的最佳轮次。
    #
    # 其他模型族各有登记路径：
    # - GBM 使用 ``register_gbm_result``，支持多个检查点，并带有 fold_metrics.parquet 和参与哈希的 checkpoint_interval 字段。
    # - 潜在因子在 ``run_latent_factor_cv`` 内通过 ``_register_model_predictions`` 直接登记，支持多个模型和多个轮次。
    # - 因果 DML 登记处理效应指标，区别于用于评估 IC 的预测。
    #
    # 参数
    # ----------
    # case_study : str
    #     案例标识，例如 "etfs"。
    # family : str
    #     模型族，须为 "deep_learning" 或 "tabular_dl"。它决定登记库中的 ``family`` 列，以及 ``build_training_spec`` 应怎样填充该族专有字段。
    # library : str
    #     训练模型所用的库，deep_learning 使用 "pytorch"，tabular_dl 使用 "tabm"。在遇到 FileNotFoundError 的回退分支中写入 ``spec["library"]``。
    # config_name : str
    #     预设名称，例如 "lstm_h128" 或 "tabm_h256_m16"。
    # label : str
    #     目标标签，例如 "fwd_ret_21d"。
    # n_folds : int
    #     已执行的交叉验证折数。
    # n_epochs : int | None
    #     预设 YAML 中配置的训练总轮数预算。此值参与 training_hash 计算，让哈希标识配置本身。若传入 None，则该字段不参与哈希，使 training_hash 与历史上没有此字段的运行保持一致。
    # best_epoch : int
    #     通过早停评估实际选出的最佳检查点。仅用作 prediction_set 的 ``checkpoint_value``，不参与 training_hash。因为同一配置同一种子的两次运行原则上可能选出不同的最佳轮次，但仍必须得到相同的训练标识。
    # ic_mean : float
    #     最佳检查点预测的平均横截面 IC，作为 prediction_set 的指标写入。
    # predictions : pandas.DataFrame | polars.DataFrame
    #     最佳检查点在验证切片的预测。结构遵循 ``register_prediction_set``。
    # extra_params : dict, optional
    #     仅在没有预设文件的回退分支使用的参数。如果 ``load_preset`` 会抛出 ``FileNotFoundError``，则用这些参数手工构造规格。若磁盘上有预设文件，会忽略这些值，以预设自身的参数为准；把 ``extra_params`` 填入主路径的规格会改变既有的 training_hashes。deep_learning 族用它传递 ``architecture`` 和 ``lookback``，两者仅在回退时作为提示。
    # learning_curves : polars.DataFrame, optional
    #     本配置逐轮的 IC 曲线，经 ``_save_parquet`` 写入 ``<training_dir>/learning_curves.parquet``，可处理 pl.Object 列。
    # feature_sets : list[str], optional
    #     覆盖规格的 ``feature_sets`` 字段。在 ``build_training_spec`` 中默认为 ``["financial", "model_based"]``。
    # entry_point : str, optional
    #     记录来源的笔记本标识。
    # started_at : str, optional
    #     本配置开始训练的 ISO 时间戳。
    # elapsed_s : float, optional
    #     本配置训练实际经过的秒数。
    # training_spec : dict, optional
    #     用于缓存查询的预构建标识。若提供，登记过程会核对其模型族、配置、标签和折数，并原样保存该规格，无须重新构建。
    #
    # 返回
    # -------
    # str
    #     已登记运行的 ``training_hash``。
    """Shared 'one-config-per-epoch-checkpoint' registration path.

    Used by the ``tabular_dl`` and ``deep_learning`` families, both of
    which run a walk-forward CV per config, score each checkpointed
    epoch on the validation slice, and register the best-checkpoint
    predictions as a single prediction_set under a training_hash keyed
    on the *configured* n_epochs (not the discovered best epoch).

    Other families use their own registration paths:
    - GBM has ``register_gbm_result`` (multi-checkpoint with
      fold_metrics.parquet and a checkpoint_interval hash field).
    - Latent factors register inline from ``run_latent_factor_cv`` via
      ``_register_model_predictions`` (multi-model, multi-epoch).
    - Causal DML registers treatment effect metrics, not IC predictions.

    Parameters
    ----------
    case_study : str
        Case study ID (e.g. "etfs").
    family : str
        Model family — must be "deep_learning" or "tabular_dl". Drives
        the registry ``family`` column and the ``build_training_spec``
        family-specific field population.
    library : str
        Library used to train the model ("pytorch" for deep_learning,
        "tabm" for tabular_dl). Written to ``spec["library"]`` in the
        FileNotFoundError fallback branch.
    config_name : str
        Preset name (e.g. "lstm_h128", "tabm_h256_m16").
    label : str
        Target label (e.g. "fwd_ret_21d").
    n_folds : int
        Number of CV folds executed.
    n_epochs : int | None
        The CONFIGURED total training budget (from the preset YAML).
        This goes into the training_hash so the hash identifies the
        configuration, not the outcome. Pass None to omit from the
        hash (same training_hash as historical runs without the field).
    best_epoch : int
        The DISCOVERED best checkpoint from early-stopping evaluation.
        Used only as ``checkpoint_value`` on the prediction_set — never
        in the training_hash, because two runs of the same config with
        the same seed can (in principle) pick different best epochs
        and must still hash to the same training identity.
    ic_mean : float
        Mean cross-sectional IC of the best-checkpoint predictions.
        Written as a metric on the prediction_set.
    predictions : pandas.DataFrame | polars.DataFrame
        Best-checkpoint predictions for the validation slice. Schema
        per ``register_prediction_set``.
    extra_params : dict, optional
        Params used ONLY in the fallback (no-preset-file) branch to
        build a hand-crafted spec when ``load_preset`` would raise
        ``FileNotFoundError``. When the preset file is found on disk,
        these values are ignored — the preset's own params are
        authoritative and adding ``extra_params`` to the main-path
        spec would change existing training_hashes. Used by the
        deep_learning family to carry ``architecture`` and
        ``lookback`` as fallback-only hints.
    learning_curves : polars.DataFrame, optional
        Per-epoch IC curves for this config. Written to
        ``<training_dir>/learning_curves.parquet`` via ``_save_parquet``
        (handles pl.Object columns).
    feature_sets : list[str], optional
        Override for the spec's ``feature_sets`` field. Default is
        ``["financial", "model_based"]`` in ``build_training_spec``.
    entry_point : str, optional
        Notebook label for provenance.
    started_at : str, optional
        ISO timestamp when this config's training started.
    elapsed_s : float, optional
        Wall-clock seconds for this config's training.
    training_spec : dict, optional
        Prebuilt identity used by cache lookup. When supplied, registration
        validates its family, config, label, and fold count and stores this
        exact spec instead of rebuilding it.

    Returns
    -------
    str
        The ``training_hash`` for the registered run.
    """
    assert family in ("deep_learning", "tabular_dl"), (
        f"register_epoch_checkpoint: family must be 'deep_learning' or 'tabular_dl', got {family!r}"
    )

    if training_spec is not None:
        spec = dict(training_spec)
        expected_identity = {
            "family": family,
            "config_name": config_name,
            "label": label,
            "n_folds": n_folds,
        }
        mismatches = {
            key: (spec.get(key), value)
            for key, value in expected_identity.items()
            if spec.get(key) != value
        }
        if mismatches:
            raise ValueError(f"training_spec disagrees with registration inputs: {mismatches}")
    else:
        spec = None

    try:
        # 主路径以从磁盘加载的预设为准。有意不传 extra_params，否则会将 architecture/lookback 并入 spec["params"]，使 training_hash 不同于已经从磁盘填入预设自身参数的历史运行。
        if spec is None:
            spec = build_training_spec(
                family,
                config_name,
                label,
                n_folds=n_folds,
                n_epochs=n_epochs,
                feature_sets=feature_sets,
                checkpoint_interval=checkpoint_interval,
                extra_params=spec_extra_params,
            )
    except FileNotFoundError:
        # config_name 未知且磁盘上没有预设时的回退路径。
        spec = {
            "config_name": config_name,
            "family": family,
            "feature_sets": feature_sets or ["financial", "model_based"],
            "label": label,
            "library": library,
            "n_folds": n_folds,
            "params": {
                **(dict(extra_params) if extra_params else {}),
                **(dict(spec_extra_params) if spec_extra_params else {}),
            },
            "seed": 42,
        }
        if n_epochs is not None:
            spec["n_epochs"] = n_epochs

    t_hash = register_training_run(
        case_study,
        spec=spec,
        entry_point=entry_point,
        started_at=started_at,
        elapsed_s=elapsed_s,
    )

    # 使用 _save_parquet 保存学习曲线，以支持 pl.Object 列。
    if (
        learning_curves is not None
        and hasattr(learning_curves, "height")
        and learning_curves.height > 0
    ):
        from .store import get_training_dir as _get_training_dir

        train_dir = _get_training_dir(case_study, spec)
        _save_parquet(train_dir / "learning_curves.parquet", learning_curves)

    register_prediction_set(
        case_study,
        t_hash,
        checkpoint_value=best_epoch,
        checkpoint_kind="epoch",
        split=prediction_split,
        predictions=predictions,
        metrics={"ic_mean": ic_mean},
        task_type=task_type,
        class_values=class_values,
        eval_col=eval_col,
        label=label,
    )
    return t_hash


# ---------------------------------------------------------------------------
# 登记预测集。
# ---------------------------------------------------------------------------


def _declared_label_buffer(case_study: str, label: str | None) -> str | None:
    # 中文说明
    # 案例为 ``label`` 声明的持有期。
    """The holding period the case study declares for ``label``."""
    if not label:
        return None
    try:
        from utils.artifact_specs import load_setup_config, resolve_label_buffer

        return resolve_label_buffer(case_study, label, load_setup_config(case_study))
    except Exception:  # noqa: BLE001 - a missing declaration is not a registration failure
        return None


def _sibling_direction_labels(case_study: str, case_dir, label: str | None):
    # 中文说明
    # 加载从 ``label`` 划分出的二元方向标签，或返回 ``(None, None)``。
    #
    # 用 AUC 给回归模型评分，需要从同一个收益变量派生的方向标签。``labels.classification_eval_label`` 已从反方向声明对应关系。若标签超过两个类别，直接跳过，不合并为二元标签：``fwd_dir_8h_3c`` 带有中性区间，它的“上涨”表示“涨幅超出中性区间”，与一般方向标签的“上涨”是不同事件。把两种指标存在同一列会抹去这种差异。若案例同时声明二者，采用严格二元的那个。
    #
    # 若标签缺失或无法读取，并不视作登记失败。AUC 是辅助解读，生成这些预测的运行才是主要对象。
    """The binary direction label cut from ``label``, loaded, or ``(None, None)``.

    Scoring a regression model by AUC needs the direction label derived from the same return,
    which ``labels.classification_eval_label`` already declares in the other direction. A label
    with more than two levels is skipped rather than collapsed: ``fwd_dir_8h_3c`` has a neutral
    band, so "up" in it is "up beyond the band", a different event from the plain direction
    label's "up", and storing the two under one column is how a distinction gets lost. Where a
    case study declares both, the strictly binary one is used.

    A missing or unreadable label is not a registration failure - the AUC is a secondary
    reading, and the run that produced the predictions is what matters.
    """
    if not label:
        return None, None
    try:
        import polars as pl

        from utils.modeling import get_direction_labels

        for name in get_direction_labels(case_study, label):
            path = case_dir / "labels" / f"{name}.parquet"
            if not path.exists():
                continue
            frame = pl.read_parquet(path)
            if name not in frame.columns:
                continue
            if frame.get_column(name).drop_nulls().n_unique() == 2:
                return frame, name
    except Exception as exc:  # noqa: BLE001
        logger.debug("no sibling direction label for %s/%s: %s", case_study, label, exc)
    return None, None


def register_prediction_set(
    case_study: str,
    training_hash: str,
    *,
    checkpoint_value: int | None = None,
    checkpoint_kind: str | None = None,
    split: str = "validation",
    predictions=None,
    metrics: dict[str, float | dict] | None = None,
    task_type: str = "regression",
    class_values: list | None = None,
    eval_col: str | None = None,
    label: str | None = None,
    case_dir: Path | None = None,
    expected_keys=None,
    allow_partial: bool = False,
    retiring: Sequence[str] = (),
) -> str:
    # 中文说明
    # 登记一个预测集，返回 prediction_hash。
    #
    # 参数
    # ----------
    # case_study : str
    #     案例标识。
    # training_hash : str
    #     父训练运行的哈希。
    # checkpoint_value : int, optional
    #     检查点编号，如 150 棵树或 50 个训练轮次。若只保存最终结果则为 None。
    # checkpoint_kind : str, optional
    #     检查点类型："tree_limit"、"epoch"、"final"。
    # split : str
    #     "validation" 或 "holdout"。
    # predictions : DataFrame, optional
    #     需要保存为 Parquet 的预测。
    # metrics : dict, optional
    #     供便利使用，与预测集同时登记的指标。键为指标名，值为浮点数。
    # task_type : str
    #     "regression" 或 "classification"，决定计算哪些指标。
    # class_values : list, optional
    #     分类用的已排序唯一类别值，例如 [0, 1] 或 [-1, 0, 1]。当 task_type="classification" 时必须提供。
    # eval_col : str, optional
    #     对分类预测，指 ``predictions`` 中保存连续收益的列，二元或多类别标签都由该收益派生。用该列计算 IC，用二元标签计算 AUC/accuracy/log_loss。当 ``task_type="classification"`` 时必须提供。
    # case_dir : Path, optional
    #     覆盖案例目录。
    # retiring : sequence of str, optional
    #     只适用于 ``split="holdout"``：操作人员同意从该窗口退役的预测哈希。默认为空，表示如果窗口已有另一配置的评估，就拒绝本次评估。见 :func:`case_studies.utils.strategy_analysis.refuse_a_second_look`。
    """Register a prediction set. Returns prediction_hash.

    Parameters
    ----------
    case_study : str
        Case study ID.
    training_hash : str
        Parent training run hash.
    checkpoint_value : int, optional
        Checkpoint number (e.g. 150 trees, 50 epochs). None for final-only.
    checkpoint_kind : str, optional
        Checkpoint type: "tree_limit", "epoch", "final".
    split : str
        "validation" or "holdout".
    predictions : DataFrame, optional
        Predictions to save as parquet.
    metrics : dict, optional
        Convenience: metrics to register in the same call.
        Keys are metric names, values are floats.
    task_type : str
        "regression" or "classification". Controls which metrics are computed.
    class_values : list, optional
        Sorted unique class values for classification (e.g. [0, 1] or [-1, 0, 1]).
        Required when task_type="classification".
    eval_col : str, optional
        For classification predictions, the column name in ``predictions``
        holding the continuous return that the binary/categorical label was
        derived from. IC is computed against this column; AUC/accuracy/log_loss
        use the binary label. Required when ``task_type="classification"``.
    case_dir : Path, optional
        Override case study directory.
    retiring : sequence of str, optional
        For ``split="holdout"`` only: prediction hashes the operator accepts retiring from
        the window. Empty, the default, means a window already carrying another
        configuration's evaluation refuses this one. See
        :func:`case_studies.utils.strategy_analysis.refuse_a_second_look`.
    """
    from .metrics import compute_prediction_fold_metrics

    if split not in VALID_PREDICTION_SPLITS:
        raise ValueError(
            f"prediction_split={split!r} is not one of {sorted(VALID_PREDICTION_SPLITS)}. "
            "Typo guard: papermill PREDICTION_SPLIT params are free-form strings; "
            f"only {sorted(VALID_PREDICTION_SPLITS)} produce valid pred_sets."
        )

    if case_dir is None:
        case_dir = _case_dir(case_study)

    db = _open_registry(case_dir)
    try:
        parent = db.execute(
            "SELECT identity_version, execution_tier, spec_json, config_name FROM training_runs "
            "WHERE training_hash = ?",
            (training_hash,),
        ).fetchone()
    finally:
        db.close()
    if parent is None:
        raise ValueError(f"unknown training_hash {training_hash}")
    identity_version, execution_tier, parent_spec_json, parent_config_name = parent

    # 一个留出窗口只承载一次评估。这项检查设在这里，因为问题在于登记库能被要求保存什么，而所有写入路径都会调用本函数。曾有九份留出笔记本，其中五份各自写了检查，另四份根本没写；这并非那四份有意判断要例外处理。`fx_pairs` 目前就在同一窗口留有相隔一周登记的两代结果，登记第二代的笔记本没有可触发的检查。同一条检查靠复制分发到九份笔记本，实际却只有五份包含它。
    #
    # 重新登记当前这一代不算再次查看留出集，也不会被拒绝。`holdout_generations_to_retire` 不会把与 `this_generation` 相同的行分入任何退役类别，因此留出笔记本可以像其他阶段一样重跑。会被拒绝的，是在已查看的窗口上提交另一配置，或提交同一次运行的另一个检查点。按文档规定，可以通过登记库的生命周期操作删除并退役旧行后再继续，因为这样会留下曾再次查看留出集的记录，而保留这一事实正是设置拒绝规则的目的。
    if split == "holdout":
        from case_studies.utils.strategy_analysis import (
            holdout_generations_to_retire,
            refuse_a_second_look,
        )

        refuse_a_second_look(
            holdout_generations_to_retire(
                case_dir,
                this_generation=(training_hash, (checkpoint_kind, checkpoint_value)),
            ),
            this_configuration=parent_config_name or "this run",
            this_training_hash=training_hash,
            checkpoint=(checkpoint_kind, checkpoint_value),
            retiring=retiring,
        )

    # 先查询父运行，再执行检查。离散度边界是关于已收敛拟合的判断，只有父记录能表明该运行是否声称完成了这种拟合。是否缩减样本，要从已登记内容读取。
    if predictions is not None:
        _validate_prediction_dispersion(
            predictions,
            refuse=not (
                str(execution_tier or "canonical") == "preview"
                or _sampling_reduced(parent_spec_json)
            ),
        )
    # 须在覆盖范围检查之前处理。`schema_json` 记录传入数据框的各列类型，不可变性检查会在各检查点间相互比较。如果过后才规范化，记录下的时间类型会没有时区，旁边的 Parquet 却带 UTC 时区，导致本来等价的两个检查点仅仅因为时区表示不同就被判不一致。
    predictions = _timestamps_as_utc(predictions)
    # 在对数据框进行任何测量之前，先解析并移除该标签，使覆盖范围、`schema_json` 和产物摘要都描述同一对象，即剔除生成时所用标签列后的预测数据。下方写入文件时再把该列加回。
    resolved_label = _resolved_prediction_label(
        case_study, training_hash, label, case_dir
    ) or _prediction_frame_label(predictions)
    predictions = _without_prediction_label(predictions, resolved_label)
    coverage = None
    if identity_version in SUPPORTED_IDENTITY_VERSIONS:
        if predictions is None or expected_keys is None:
            raise ValueError(
                "versioned prediction registration requires predictions and expected_keys"
            )
        from .completeness import (
            evaluate_prediction_coverage,
            require_comparable_key_digests,
        )

        coverage = evaluate_prediction_coverage(expected_keys, predictions)
        if not coverage.complete and not allow_partial:
            raise ValueError(f"prediction coverage is partial: {coverage.as_dict()}")
        db = _open_registry(case_dir)
        try:
            existing_coverage = db.execute(
                """
                SELECT c.schema_json, c.expected_key_digest
                FROM prediction_coverage c
                JOIN prediction_sets p ON p.prediction_hash = c.prediction_hash
                WHERE p.training_hash = ? AND p.split = ?
                LIMIT 1
                """,
                (training_hash, split),
            ).fetchone()
        finally:
            db.close()
        if existing_coverage is not None:
            if existing_coverage[0] != coverage.schema_json:
                raise ValueError("prediction schema differs from an existing checkpoint")
            # 在下一层还要问同样的问题。若某一检查点登记时键的表示方式改变，无论键本身是什么，其摘要都会与同组检查点不同。使用方按资格对一次训练的多个检查点分组时，便会把同一套约定拆成两组，而且没有说明。在这里拒绝后，下次表示方式变化时就会看到指明原因的错误，而不是任由笔记本悄悄分错组。根据当初计算已存摘要所用的键重新计算它，可以识别在记录表示方式之前写入的行，避免凭猜测把记录认作旧版。
            require_comparable_key_digests(
                (existing_coverage[1], coverage.expected_key_digest),
                what=f"training run {training_hash} at split {split!r}",
                expected_keys=expected_keys,
            )

    p_hash = prediction_hash_from_parts(
        training_hash,
        checkpoint_value,
        split,
        checkpoint_kind=checkpoint_kind,
        identity_version=identity_version,
    )

    if identity_version in SUPPORTED_IDENTITY_VERSIONS:
        assert coverage is not None
        import polars as pl

        from case_studies.utils.artifact_digest import published_prediction_digest

        normalized_predictions = (
            predictions if isinstance(predictions, pl.DataFrame) else pl.from_pandas(predictions)
        )
        # 发布的数据框明确写入自身的标签，计算摘要时则去掉它。该列为常量，登记库中父训练运行已保存它。它属于数据框的描述信息，不构成内容标识；排除它，才能让所有已记录的 `artifact_digest` 继续有效。出于同样的原因，上方覆盖范围与 `schema_json` 也基于去掉此列后的数据框计算，这样写出的文件读回时才能通过自身的不可变性检查。
        published_predictions = _with_prediction_label(normalized_predictions, resolved_label)
        prediction_artifact_digest = published_prediction_digest(normalized_predictions)
        pred_dir = _prediction_dir(case_dir, p_hash)
        pred_path = pred_dir / "predictions.parquet"
        temporary = pred_dir / f".predictions.{uuid.uuid4().hex}.tmp"
        db = _open_registry(case_dir)
        created_artifact = False
        try:
            existing = db.execute(
                "SELECT training_hash, checkpoint_value, checkpoint_kind, split "
                "FROM prediction_sets WHERE prediction_hash = ?",
                (p_hash,),
            ).fetchone()
            expected_row = (training_hash, checkpoint_value, checkpoint_kind, split)
            if existing is not None:
                if existing != expected_row:
                    raise ValueError(f"immutable prediction identity conflict for {p_hash}")
                if (
                    not pred_path.exists()
                    or published_prediction_digest(pl.read_parquet(pred_path))
                    != prediction_artifact_digest
                ):
                    raise ValueError(f"immutable prediction artifact conflict for {p_hash}")
                recorded_digest = db.execute(
                    "SELECT artifact_digest FROM prediction_coverage WHERE prediction_hash = ?",
                    (p_hash,),
                ).fetchone()
                if recorded_digest is None:
                    raise ValueError(f"prediction {p_hash} has no coverage record")
                if recorded_digest[0] not in (None, prediction_artifact_digest):
                    raise ValueError(f"immutable prediction digest conflict for {p_hash}")
                if recorded_digest[0] is None:
                    db.execute(
                        "UPDATE prediction_coverage SET artifact_digest = ? "
                        "WHERE prediction_hash = ? AND artifact_digest IS NULL",
                        (prediction_artifact_digest, p_hash),
                    )
                    db.commit()
            else:
                if pred_path.exists():
                    try:
                        orphaned_digest = published_prediction_digest(pl.read_parquet(pred_path))
                    except (OSError, ValueError, pl.exceptions.PolarsError) as exc:
                        raise ValueError(
                            f"immutable prediction artifact conflict for {p_hash}"
                        ) from exc
                    if orphaned_digest != prediction_artifact_digest:
                        raise ValueError(f"immutable prediction artifact conflict for {p_hash}")
                else:
                    _save_parquet(temporary, published_predictions)
                try:
                    db.execute(
                        """
                        INSERT INTO prediction_sets
                        (prediction_hash, training_hash, checkpoint_value, checkpoint_kind,
                         split, created_at)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (p_hash, *expected_row, _utc_now()),
                    )
                    values = coverage.as_dict()
                    values["artifact_digest"] = prediction_artifact_digest
                    columns = ", ".join(("prediction_hash", *values))
                    placeholders = ", ".join("?" for _ in range(len(values) + 1))
                    db.execute(
                        f"INSERT INTO prediction_coverage ({columns}) VALUES ({placeholders})",
                        (p_hash, *values.values()),
                    )
                    if metrics:
                        _upsert_wide_metrics(
                            db, "prediction_metrics", {"prediction_hash": p_hash}, metrics
                        )
                    pred_dir.mkdir(parents=True, exist_ok=True)
                    if not pred_path.exists():
                        os.replace(temporary, pred_path)
                        created_artifact = True
                    db.commit()
                except Exception:
                    db.rollback()
                    if created_artifact:
                        pred_path.unlink(missing_ok=True)
                    raise
        finally:
            temporary.unlink(missing_ok=True)
            db.close()
    else:
        # 保存预测。
        if predictions is not None:
            import polars as pl

            pred_dir = _prediction_dir(case_dir, p_hash)
            frame = predictions if isinstance(predictions, pl.DataFrame) else None
            _save_parquet(
                pred_dir / "predictions.parquet",
                predictions
                if frame is None
                else _with_prediction_label(
                    frame, _resolved_prediction_label(case_study, training_hash, label, case_dir)
                ),
            )

        # 插入数据库。
        db = _open_registry(case_dir)
        try:
            db.execute(
                """
                INSERT OR REPLACE INTO prediction_sets
                (prediction_hash, training_hash, checkpoint_value, checkpoint_kind,
                 split, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    p_hash,
                    training_hash,
                    checkpoint_value,
                    checkpoint_kind,
                    split,
                    _utc_now(),
                ),
            )

            if metrics:
                _upsert_wide_metrics(db, "prediction_metrics", {"prediction_hash": p_hash}, metrics)

            db.commit()
        finally:
            db.close()

    # 若提供了预测，自动计算分折指标。
    if predictions is not None and _has_fold_column(predictions):
        try:
            fold_col = _detect_fold_col(predictions)
            assert fold_col is not None
            y_true_col, y_score_col = _detect_score_cols(predictions)
            prediction_columns = set(predictions.columns)
            metric_entity_col = "product" if "product" in prediction_columns else "symbol"
            resolved_label = _resolved_prediction_label(case_study, training_hash, label, case_dir)
            direction_frame, direction_name = (
                _sibling_direction_labels(case_study, case_dir, resolved_label)
                if task_type != "classification"
                else (None, None)
            )
            headline, fold_m = compute_prediction_fold_metrics(
                predictions,
                y_true_col=y_true_col,
                y_score_col=y_score_col,
                fold_col=fold_col,
                entity_col=metric_entity_col,
                task_type=task_type,
                class_values=class_values,
                eval_col=eval_col,
                label=resolved_label,
                label_buffer=_declared_label_buffer(case_study, resolved_label),
                direction_labels=direction_frame,
                direction_col=direction_name,
            )
            # 合并自动计算的汇总指标和调用方提供的指标。
            merged = {**headline, **(metrics or {})}
            register_prediction_metrics(case_study, p_hash, merged, case_dir=case_dir)
            # 存储逐折指标。
            register_fold_metrics(case_study, p_hash, fold_m, case_dir=case_dir)
        except Exception as exc:
            if identity_version in SUPPORTED_IDENTITY_VERSIONS:
                raise
            logger.warning("Could not compute fold metrics for %s: %s", p_hash, exc)

    return p_hash


def _has_fold_column(predictions) -> bool:
    # 中文说明
    # 当且仅当预测数据框含有折编号列时返回 True。
    #
    # 单折数据框同样需要走统一的权威指标计算路径，例如留出期重训时 ``fold_id`` 恒为 0。衡量留出窗口信号质量的标准结果是逐日汇总的 IC 加上 HAC 推断，不能只看逐折的 ``ic_mean``。
    """Return True iff the predictions frame carries a fold column.

    Single-fold frames (i.e. holdout retrains, where ``fold_id`` is a constant
    0) still need the SSOT metrics path: daily-pooled IC + HAC inference on
    the holdout window is the canonical signal-quality readout, not the
    per-fold ``ic_mean`` alone.
    """
    fold_col = _detect_fold_col(predictions)
    return fold_col is not None


def _detect_fold_col(predictions) -> str | None:
    # 中文说明
    # 检测折编号列名（fold_id 或 fold）。
    """Detect fold column name (fold_id or fold)."""
    cols = predictions.columns
    if "fold_id" in cols:
        return "fold_id"
    if "fold" in cols:
        return "fold"
    return None


def _detect_score_cols(predictions) -> tuple[str, str]:
    # 中文说明
    # 根据列名识别 (y_true_col, y_score_col)。
    """Detect (y_true_col, y_score_col) from column names."""
    cols = set(predictions.columns)
    y_true = "y_true" if "y_true" in cols else "actual" if "actual" in cols else "y_true"
    y_score = (
        "y_score" if "y_score" in cols else "prediction" if "prediction" in cols else "y_score"
    )
    return y_true, y_score


# ---------------------------------------------------------------------------
# 单独登记预测指标。
# ---------------------------------------------------------------------------


def register_prediction_metrics(
    case_study: str,
    prediction_hash: str,
    metrics: dict[str, float | dict],
    *,
    case_dir: Path | None = None,
) -> None:
    # 中文说明
    # 为现有预测集登记指标。
    #
    # 参数
    # ----------
    # metrics : dict
    #     键为指标名，例如 "ic_mean" 和 "ic_std"。值可为浮点标量，也可为含 "value" 键和额外详情的字典。
    """Register metrics for an existing prediction set.

    Parameters
    ----------
    metrics : dict
        Keys are metric names (e.g. "ic_mean", "ic_std").
        Values are floats (scalar) or dicts (with "value" key and extra detail).
    """
    if case_dir is None:
        case_dir = _case_dir(case_study)

    db = _open_registry(case_dir)
    try:
        _upsert_wide_metrics(
            db, "prediction_metrics", {"prediction_hash": prediction_hash}, metrics
        )
        db.commit()
    finally:
        db.close()


def register_fold_metrics(
    case_study: str,
    prediction_hash: str,
    fold_metrics: dict[int, dict[str, float]],
    *,
    case_dir: Path | None = None,
) -> None:
    # 中文说明
    # 为预测集登记逐折指标。
    #
    # 参数
    # ----------
    # fold_metrics : dict[int, dict[str, float]]
    #     外层键为 fold_id，内层键为指标名，值为指标值。
    #     示例：{0: {"ic": 0.03, "rmse": 0.05}, 1: {"ic": 0.01, "rmse": 0.06}}
    """Register per-fold metrics for a prediction set.

    Parameters
    ----------
    fold_metrics : dict[int, dict[str, float]]
        Outer key = fold_id, inner key = metric name, value = metric value.
        Example: {0: {"ic": 0.03, "rmse": 0.05}, 1: {"ic": 0.01, "rmse": 0.06}}
    """
    if case_dir is None:
        case_dir = _case_dir(case_study)

    now = _utc_now()
    db = _open_registry(case_dir)
    try:
        for fold_id, metrics in fold_metrics.items():
            _upsert_wide_metrics(
                db,
                "fold_metrics",
                {"prediction_hash": prediction_hash, "fold_id": int(fold_id)},
                metrics,
                computed_at=now,
            )
        db.commit()
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 登记回测运行。
# ---------------------------------------------------------------------------


def register_backtest_run(
    case_study: str,
    prediction_hash: str,
    strategy_spec: dict,
    *,
    stage: str | None = None,
    returns=None,
    trades=None,
    fills=None,
    equity=None,
    portfolio_state=None,
    weights=None,
    metrics: dict[str, float | dict] | None = None,
    case_dir: Path | None = None,
    started_at: str | None = None,
    elapsed_s: float | None = None,
) -> str:
    # 中文说明
    # 登记一次回测运行，并返回 backtest_hash。
    #
    # 参数
    # ----------
    # prediction_hash : str
    #     输入预测集的哈希。
    # strategy_spec : dict
    #     定义标识、参与哈希计算的策略配置。
    # stage : str, optional
    #     流程阶段："signal"、"allocation"、"cost_sensitivity" 或 "risk_overlay"。若为 None，根据 strategy_spec 的内容推断。
    # returns : DataFrame, optional
    #     待保存为 Parquet 的组合每日收益。
    # trades : DataFrame, optional
    #     待保存为 Parquet 的交易日志（开仓、平仓、盈亏、费用）。
    # fills : DataFrame, optional
    #     待保存为 Parquet 的每笔成交执行记录，其中考虑了报价。
    # equity : DataFrame, optional
    #     K 线级别的净值曲线 [timestamp, equity, return, drawdown, ...]。
    # portfolio_state : DataFrame, optional
    #     K 线级别的组合状态 [timestamp, equity, cash, gross_exposure, ...]。
    # weights : DataFrame, optional
    #     待保存为 Parquet 的目标权重 [timestamp, symbol, weight]。
    # metrics : dict, optional
    #     供便利使用，与回测在同一次调用中登记的指标。
    """Register a backtest run. Returns backtest_hash.

    Parameters
    ----------
    prediction_hash : str
        Input prediction set hash.
    strategy_spec : dict
        Identity-defining strategy config (hashed).
    stage : str, optional
        Pipeline stage: "signal", "allocation", "cost_sensitivity",
        "risk_overlay".  If None, inferred from strategy_spec content.
    returns : DataFrame, optional
        Daily portfolio returns to save as parquet.
    trades : DataFrame, optional
        Trade log (entry/exit/pnl/fees) to save as parquet.
    fills : DataFrame, optional
        Per-fill execution records (quote-aware) to save as parquet.
    equity : DataFrame, optional
        Bar-level equity curve [timestamp, equity, return, drawdown, ...].
    portfolio_state : DataFrame, optional
        Bar-level portfolio state [timestamp, equity, cash, gross_exposure, ...].
    weights : DataFrame, optional
        Target weights [timestamp, symbol, weight] to save as parquet.
    metrics : dict, optional
        Convenience: metrics to register in the same call.
    """
    if case_dir is None:
        case_dir = _case_dir(case_study)
    if stage is None:
        stage = _infer_stage(strategy_spec, case_dir=case_dir, prediction_hash=prediction_hash)

    identity_version = strategy_spec.get("identity_version")
    if identity_version in SUPPORTED_IDENTITY_VERSIONS:
        db = _open_registry(case_dir)
        try:
            ancestry = db.execute(
                """
                SELECT t.execution_tier, c.status
                FROM prediction_sets p
                JOIN training_runs t ON t.training_hash = p.training_hash
                LEFT JOIN prediction_coverage c ON c.prediction_hash = p.prediction_hash
                WHERE p.prediction_hash = ?
                """,
                (prediction_hash,),
            ).fetchone()
        finally:
            db.close()
        if ancestry is None or ancestry[1] != "complete":
            raise ValueError("backtest requires complete prediction coverage")
        requested_tier = strategy_spec.get("execution_tier", "canonical")
        if requested_tier not in {"canonical", "preview"}:
            raise ValueError("backtest execution_tier must be canonical or preview")
        if ancestry[0] != requested_tier:
            raise ValueError("backtest execution tier conflicts with prediction ancestry")

    b_hash = backtest_hash_from_parts(
        prediction_hash, strategy_spec, identity_version=identity_version
    )
    stored_strategy_spec = dict(strategy_spec)
    stored_strategy_spec.pop("_runtime_backtest_config", None)
    spec_json_str = canonical_json(stored_strategy_spec)
    existing_strategy_spec: dict | None = None
    existing_backtest = False
    bt_dir = _backtest_dir(case_dir, b_hash)
    spec_path = bt_dir / "spec.json"

    db = _open_registry(case_dir)
    try:
        existing = db.execute(
            "SELECT prediction_hash, spec_json, "
            "EXISTS(SELECT 1 FROM backtest_metrics m WHERE m.backtest_hash = ?), "
            "artifact_digests_json FROM backtest_runs WHERE backtest_hash = ?",
            (b_hash, b_hash),
        ).fetchone()
    finally:
        db.close()
    if existing is not None:
        existing_backtest = True
        existing_spec = json.loads(existing[1] or "{}")
        if identity_version in SUPPORTED_IDENTITY_VERSIONS:
            same_identity = canonical_json(
                _hashable_strategy_spec(existing_spec)
            ) == canonical_json(_hashable_strategy_spec(strategy_spec))
            if existing[0] != prediction_hash or not same_identity:
                raise ValueError(f"immutable backtest identity conflict for {b_hash}")
        existing_strategy_spec = existing_spec
        if spec_path.is_file():
            try:
                artifact_spec = json.loads(spec_path.read_text())
            except (OSError, json.JSONDecodeError) as exc:
                raise ValueError(f"immutable backtest spec artifact conflict for {b_hash}") from exc
            artifact_spec.pop("_runtime_backtest_config", None)
            if canonical_json(artifact_spec) != canonical_json(existing_spec):
                raise ValueError(f"immutable backtest spec artifact conflict for {b_hash}")
        import polars as pl

        from case_studies.utils.artifact_digest import value_digest

        artifact_values = {
            "daily_returns.parquet": returns,
            "trades.parquet": trades,
            "fills.parquet": fills,
            "equity.parquet": equity,
            "portfolio_state.parquet": portfolio_state,
            "weights.parquet": weights,
        }
        for filename, value in artifact_values.items():
            if value is None:
                continue
            new_frame = value if isinstance(value, pl.DataFrame) else pl.from_pandas(value)
            existing_path = _backtest_dir(case_dir, b_hash) / filename
            if existing_path.exists() and value_digest(
                pl.read_parquet(existing_path)
            ) != value_digest(new_frame):
                raise ValueError(f"immutable backtest artifact conflict for {b_hash}")
        existing_returns = _backtest_dir(case_dir, b_hash) / "daily_returns.parquet"
        try:
            recorded_digests = json.loads(existing[3] or "")
        except (json.JSONDecodeError, TypeError):
            recorded_digests = None
        digests_valid = (
            isinstance(recorded_digests, dict) and "daily_returns.parquet" in recorded_digests
        )
        if digests_valid:
            for filename, expected_digest in recorded_digests.items():
                path = existing_returns.parent / filename
                if not path.is_file() or value_digest(pl.read_parquet(path)) != expected_digest:
                    digests_valid = False
                    break
        if (
            identity_version in SUPPORTED_IDENTITY_VERSIONS
            and existing_returns.exists()
            and existing[2]
            and digests_valid
        ):
            return b_hash

    # 写入 spec.json。
    expected_artifact_spec = (
        existing_strategy_spec if existing_strategy_spec is not None else stored_strategy_spec
    )
    if spec_path.exists():
        try:
            artifact_spec = json.loads(spec_path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"immutable backtest spec artifact conflict for {b_hash}") from exc
        artifact_spec.pop("_runtime_backtest_config", None)
        if canonical_json(artifact_spec) != canonical_json(expected_artifact_spec):
            raise ValueError(f"immutable backtest spec artifact conflict for {b_hash}")
    else:
        _save_json(
            spec_path,
            expected_artifact_spec,
        )

    import polars as pl

    from case_studies.utils.artifact_digest import value_digest

    artifact_values = {
        "daily_returns.parquet": returns,
        "trades.parquet": trades,
        "fills.parquet": fills,
        "equity.parquet": equity,
        "portfolio_state.parquet": portfolio_state,
        "weights.parquet": weights,
    }
    for filename, value in artifact_values.items():
        if value is None:
            continue
        frame = value if isinstance(value, pl.DataFrame) else pl.from_pandas(value)
        path = bt_dir / filename
        if path.exists() and value_digest(pl.read_parquet(path)) != value_digest(frame):
            raise ValueError(f"immutable backtest artifact conflict for {b_hash}")

    # 保存收益。
    if returns is not None and not (
        existing_backtest and (bt_dir / "daily_returns.parquet").exists()
    ):
        _save_parquet(bt_dir / "daily_returns.parquet", returns)

    # 保存交易日志。
    if trades is not None and not (existing_backtest and (bt_dir / "trades.parquet").exists()):
        _save_parquet(bt_dir / "trades.parquet", trades)

    # 保存逐笔成交的执行记录。
    if fills is not None and not (existing_backtest and (bt_dir / "fills.parquet").exists()):
        _save_parquet(bt_dir / "fills.parquet", fills)

    # 保存 K 线级净值曲线。
    if equity is not None and not (existing_backtest and (bt_dir / "equity.parquet").exists()):
        _save_parquet(bt_dir / "equity.parquet", equity)

    # 保存 K 线级组合状态。
    if portfolio_state is not None and not (
        existing_backtest and (bt_dir / "portfolio_state.parquet").exists()
    ):
        _save_parquet(bt_dir / "portfolio_state.parquet", portfolio_state)

    # 保存目标权重。
    if weights is not None and not (existing_backtest and (bt_dir / "weights.parquet").exists()):
        _save_parquet(bt_dir / "weights.parquet", weights)

    artifact_digests = {
        path.name: value_digest(pl.read_parquet(path)) for path in sorted(bt_dir.glob("*.parquet"))
    }
    if "daily_returns.parquet" not in artifact_digests:
        raise ValueError("registered backtest has no daily-returns artifact")
    artifact_digests_json = canonical_json(artifact_digests)

    # 若调用方未预先计算不确定性，这里直接从日收益为各次回测计算，以作保障。标准回测路径（case_studies.utils.backtest_runner.run_backtest）已经通过 compute_portfolio_metrics 填充不确定性，因此只有绕过标准路径的调用才会进入此分支。这能捕获一类置信区间缺失或陈旧的问题：某条路径只写入点估计，未同时写入配套的不确定性指标。
    needs_uncertainty = returns is not None and (metrics is None or "sharpe_se_lo" not in metrics)
    if needs_uncertainty:
        assert returns is not None
        from case_studies.utils.uncertainty import (
            compute_backtest_uncertainty,
            periods_per_year_from_setup,
        )

        try:
            ppy = periods_per_year_from_setup(case_study)
        except (FileNotFoundError, KeyError, ValueError) as exc:
            logger.warning(
                "periods_per_year_from_setup failed for %s; defaulting to 252: %s",
                case_study,
                exc,
            )
            ppy = 252
        try:
            uncertainty = compute_backtest_uncertainty(
                returns,
                periods_per_year=ppy,
                case_study=case_study,
            )
        except Exception as exc:
            logger.warning(
                "compute_backtest_uncertainty failed for %s/%s: %s",
                case_study,
                b_hash,
                exc,
            )
            uncertainty = {}
        if uncertainty:
            metrics = dict(metrics) if metrics else {}
            metrics.update(uncertainty)
            if "n_periods" not in metrics:
                n = returns.height if hasattr(returns, "height") else len(returns)
                metrics["n_periods"] = float(n)

    # 插入数据库时不替换已有父记录。下方指标的 UPSERT 仅更新所提供的列，保留此前的汇总和逐折数据。
    db = _open_registry(case_dir)
    try:
        if identity_version in SUPPORTED_IDENTITY_VERSIONS:
            existing = db.execute(
                "SELECT prediction_hash, spec_json FROM backtest_runs WHERE backtest_hash = ?",
                (b_hash,),
            ).fetchone()
            if existing is not None:
                existing_spec = json.loads(existing[1] or "{}")
                same_identity = canonical_json(
                    _hashable_strategy_spec(existing_spec)
                ) == canonical_json(_hashable_strategy_spec(strategy_spec))
                if existing[0] != prediction_hash or not same_identity:
                    raise ValueError(f"immutable backtest identity conflict for {b_hash}")
                stored_digest_json = db.execute(
                    "SELECT artifact_digests_json FROM backtest_runs WHERE backtest_hash = ?",
                    (b_hash,),
                ).fetchone()[0]
                if stored_digest_json not in (None, artifact_digests_json):
                    raise ValueError(f"immutable backtest artifact digest conflict for {b_hash}")
        db.execute(
            """
            INSERT OR IGNORE INTO backtest_runs
            (backtest_hash, prediction_hash, spec_json, stage, created_at, git_commit,
             started_at, elapsed_s, artifact_digests_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                b_hash,
                prediction_hash,
                spec_json_str,
                stage,
                _utc_now(),
                _git_hash(),
                started_at,
                elapsed_s,
                artifact_digests_json,
            ),
        )
        db.execute(
            "UPDATE backtest_runs SET artifact_digests_json = ? "
            "WHERE backtest_hash = ? AND artifact_digests_json IS NULL",
            (artifact_digests_json, b_hash),
        )

        if metrics:
            _upsert_wide_metrics(db, "backtest_metrics", {"backtest_hash": b_hash}, metrics)

        db.commit()
    finally:
        db.close()

    return b_hash


# ---------------------------------------------------------------------------
# 单独登记回测指标。
# ---------------------------------------------------------------------------


def register_backtest_metrics(
    case_study: str,
    backtest_hash: str,
    metrics: dict[str, float | dict],
    *,
    case_dir: Path | None = None,
) -> None:
    # 中文说明
    # 为现有回测运行登记指标。
    """Register metrics for an existing backtest run."""
    if case_dir is None:
        case_dir = _case_dir(case_study)

    db = _open_registry(case_dir)
    try:
        _upsert_wide_metrics(db, "backtest_metrics", {"backtest_hash": backtest_hash}, metrics)
        db.commit()
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 登记回测的逐折指标。
# ---------------------------------------------------------------------------


def register_backtest_fold_metrics(
    case_study: str,
    backtest_hash: str,
    fold_metrics: dict[int, dict[str, float]],
    *,
    case_dir: Path | None = None,
) -> None:
    # 中文说明
    # 登记回测在每一折的指标，例如每个交叉验证折的 Sharpe、max_dd 等。
    #
    # 参数
    # ----------
    # fold_metrics : dict[int, dict[str, float]]
    #     外层键为 fold_id，内层键为指标名，值为指标值。
    #     示例：{0: {"sharpe": 0.5, "max_drawdown": -0.1}, 1: {...}}
    """Register per-fold backtest metrics (Sharpe, max_dd, etc. per CV fold).

    Parameters
    ----------
    fold_metrics : dict[int, dict[str, float]]
        Outer key = fold_id, inner key = metric name, value = metric value.
        Example: {0: {"sharpe": 0.5, "max_drawdown": -0.1}, 1: {...}}
    """
    if case_dir is None:
        case_dir = _case_dir(case_study)

    now = _utc_now()
    db = _open_registry(case_dir)
    try:
        for fold_id, metrics in fold_metrics.items():
            _upsert_wide_metrics(
                db,
                "backtest_fold_metrics",
                {"backtest_hash": backtest_hash, "fold_id": int(fold_id)},
                metrics,
                computed_at=now,
            )
        db.commit()
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 登记挑战策略与基线的配对自助法（bootstrap）比较结果。
# ---------------------------------------------------------------------------


def register_paired_metrics(
    case_study: str,
    challenger_hash: str,
    benchmark_hash: str,
    metrics: dict[str, float],
    *,
    benchmark_kind: str | None = None,
    periods_per_year: int | None = None,
    case_dir: Path | None = None,
) -> None:
    # 中文说明
    # 登记通过配对自助法比较挑战策略与基线所得的指标。
    #
    # ``metrics`` 是 :func:`case_studies.utils.uncertainty.compute_paired_uncertainty` 返回的字典。``benchmark_kind`` 可取 ``"equal_weight"``、``"signal_leader"``、``"cost_sensitivity_leader"``，也可以是调用方自定义的标签。
    """Register paired-bootstrap comparison metrics for a challenger vs baseline.

    ``metrics`` is the dict returned by
    :func:`case_studies.utils.uncertainty.compute_paired_uncertainty`.
    ``benchmark_kind`` is one of ``"equal_weight"``, ``"signal_leader"``,
    ``"cost_sensitivity_leader"``, or any caller-defined label.
    """
    if case_dir is None:
        case_dir = _case_dir(case_study)

    columns = (
        "challenger_hash, benchmark_hash, benchmark_kind, periods_per_year, "
        "bootstrap_block_length, bootstrap_n, sharpe_diff, sharpe_diff_ci95_lo, "
        "sharpe_diff_ci95_hi, ret_diff, ret_diff_ci95_lo, ret_diff_ci95_hi, "
        "max_dd_diff, max_dd_diff_ci95_lo, max_dd_diff_ci95_hi, info_ratio, "
        "info_ratio_ci95_lo, info_ratio_ci95_hi, prob_challenger_wins, p_value, "
        "computed_at"
    )
    placeholders = ", ".join(["?"] * 21)

    def _f(key: str) -> float | None:
        v = metrics.get(key)
        try:
            return float(v) if v is not None else None
        except (TypeError, ValueError):
            return None

    def _i(v: Any) -> int | None:
        try:
            return int(v) if v is not None else None
        except (TypeError, ValueError):
            return None

    row = (
        challenger_hash,
        benchmark_hash,
        benchmark_kind,
        periods_per_year,
        _i(metrics.get("bootstrap_block_length")),
        _i(metrics.get("bootstrap_n")),
        _f("sharpe_diff"),
        _f("sharpe_diff_ci95_lo"),
        _f("sharpe_diff_ci95_hi"),
        _f("ret_diff"),
        _f("ret_diff_ci95_lo"),
        _f("ret_diff_ci95_hi"),
        _f("max_dd_diff"),
        _f("max_dd_diff_ci95_lo"),
        _f("max_dd_diff_ci95_hi"),
        _f("info_ratio"),
        _f("info_ratio_ci95_lo"),
        _f("info_ratio_ci95_hi"),
        _f("prob_challenger_wins"),
        _f("p_value"),
        _utc_now(),
    )

    update_clause = ", ".join(
        f"{col.strip()} = excluded.{col.strip()}"
        for col in columns.split(",")
        if col.strip() not in {"challenger_hash", "benchmark_hash"}
    )
    db = _open_registry(case_dir)
    try:
        db.execute(
            f"INSERT INTO backtest_paired_metrics ({columns}) VALUES ({placeholders}) "
            f"ON CONFLICT(challenger_hash, benchmark_hash) DO UPDATE SET {update_clause}",
            row,
        )
        db.commit()
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 登记评估选择偏差的分组指标（cohort_metrics 表）。
# ---------------------------------------------------------------------------


# 标识列和元数据列由调用方单独提供。一个分组的 ``metrics`` 字典内其余每个键都是 cohort_metrics 的原列名，与 ``compute_cohort_metrics`` 返回的扁平字典一致。
_COHORT_META_COLS = ("leader_hash", "k_variants", "periods_per_year", "computed_at")


def register_cohort_metrics(
    case_study: str,
    cohorts: list[dict],
    *,
    prune_dangling: bool = True,
    replace_all: bool = False,
    case_dir: Path | None = None,
) -> int:
    # 中文说明
    # 把评估选择偏差的各组结果行持久化到 ``cohort_metrics``。
    #
    # ``cohorts`` 的每个条目都是一个字典，键包括 ``cohort_type``、``stage``、``label``、``family`` 和 ``metrics``。最后一项是 :func:`case_studies.utils.uncertainty.compute_cohort_metrics` 返回的扁平字典，包含 ``leader_hash``、``k_variants``、``periods_per_year``，以及 DSR、RAS、现实检验和 PBO 等列。每行以 ``(cohort_type, stage, label, family)`` 标识作为键（与 ``idx_cohort_unique`` 一致）；已有同标识记录会被替换。
    #
    # 开启 ``replace_all`` 时，会在同一个事务中先清空案例的分组表，再写入提供的完整快照。这可以删除因资格规则改变而不再符合条件的标识。
    #
    # 开启 ``prune_dangling`` 时（默认），写入后会删除那些 ``leader_hash`` 已经找不到对应 ``backtest_runs`` 行的分组记录。这样，当重跑导致领先者变化时，旧领先者的记录不会遗留。
    #
    # 返回清除的悬空记录数。
    """Persist selection-bias cohort rows to ``cohort_metrics``.

    Each entry in ``cohorts`` is a dict with keys ``cohort_type``, ``stage``,
    ``label``, ``family`` and ``metrics`` — the last being the flat dict
    returned by :func:`case_studies.utils.uncertainty.compute_cohort_metrics`,
    which carries ``leader_hash``, ``k_variants``, ``periods_per_year`` and the
    DSR / RAS / reality-check / PBO columns. Rows are keyed by the
    ``(cohort_type, stage, label, family)`` identity (matching
    ``idx_cohort_unique``); an existing row with that identity is replaced.

    When ``replace_all`` is set, the case-study cohort table is cleared in the
    same transaction before the supplied complete snapshot is inserted. This
    removes identities that cease to qualify after an eligibility-rule change.

    When ``prune_dangling`` is set (default), cohort rows whose ``leader_hash``
    no longer maps to a ``backtest_runs`` row are removed after the writes, so a
    post-rerun leader shift cannot leave a stale leader row behind.

    Returns the number of dangling rows pruned.
    """
    if case_dir is None:
        case_dir = _case_dir(case_study)

    db = _open_registry(case_dir)
    try:
        if replace_all:
            db.execute("DELETE FROM cohort_metrics")
        for c in cohorts:
            metrics = dict(c["metrics"])  # 先复制，后面会用 pop 取出元数据键。
            leader_hash = metrics.pop("leader_hash")
            k_variants = metrics.pop("k_variants")
            ppy = metrics.pop("periods_per_year")
            computed_at = metrics.pop("computed_at", None) or _utc_now()

            cohort_type = c["cohort_type"]
            stage = c.get("stage")
            label = c["label"]
            family = c.get("family")

            cols = [
                "cohort_type",
                "stage",
                "label",
                "family",
                "leader_hash",
                "k_variants",
                "periods_per_year",
                "computed_at",
            ]
            vals: list[object] = [
                cohort_type,
                stage,
                label,
                family,
                leader_hash,
                k_variants,
                ppy,
                computed_at,
            ]
            for k, v in metrics.items():
                cols.append(k)
                vals.append(v)

            # 在唯一标识索引上显式采用 REPLACE 语义（DELETE + INSERT）。
            db.execute(
                """
                DELETE FROM cohort_metrics
                WHERE cohort_type = ?
                  AND COALESCE(stage, '') = COALESCE(?, '')
                  AND label = ?
                  AND COALESCE(family, '') = COALESCE(?, '')
                """,
                (cohort_type, stage, label, family),
            )
            placeholders = ",".join("?" * len(vals))
            db.execute(
                f"INSERT INTO cohort_metrics ({','.join(cols)}) VALUES ({placeholders})",
                vals,
            )

        n_pruned = 0
        if prune_dangling:
            cur = db.execute(
                "DELETE FROM cohort_metrics "
                "WHERE leader_hash NOT IN (SELECT backtest_hash FROM backtest_runs)"
            )
            n_pruned = cur.rowcount or 0
        db.commit()
        return n_pruned
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 登记因果 DML 运行（专用 causal_runs 表）。
# ---------------------------------------------------------------------------


def declare_causal_supersedes(
    case_study: str,
    causal_hash: str,
    *,
    supersedes_hash: str,
    label: str,
    tier: str = "canonical",
    case_dir: Path | None = None,
) -> None:
    # 中文说明
    # 记录 *causal_hash* 取代了哪个标识，无须重新拟合。
    #
    # 修复流程需要此操作。若登记库里有两个未声明关系的标识，可重新登记较新者，并指明它取代较早者。重新登记产生相同哈希，因此拟合结果直接从缓存提供，不会触及通常的写入逻辑。该字段只填充一次，校验规则与正常登记路径相同：若前代标识本身已非当前有效标识，则拒绝，不予记录。
    """Record which identity *causal_hash* retires, without re-running the fit.

    The repair path needs this. A registry holding two undeclared identities is fixed
    by re-registering the newer one naming the older, and re-registering reproduces the
    same hash - so the fit is served from cache and never reaches the write. Fill-once,
    and validated the same way the registering path is: a predecessor that is not
    itself current is refused rather than recorded.
    """
    if case_dir is None:
        case_dir = _case_dir(case_study)
    db = _open_registry(case_dir)
    try:
        row = db.execute(
            "SELECT supersedes_hash FROM causal_runs WHERE causal_hash = ?", (causal_hash,)
        ).fetchone()
        # 这是作者需要手工调用的那个函数，作者会从 `CausalResult.one` 的错误文本复制一个哈希输入。若无此检查，截断或误写的哈希会让下方 UPDATE 一行也匹配不到，却照常提交并返回 None。修复看似成功，标签仍会解析到两个标识。
        if row is None:
            raise ValueError(
                f"no causal run {causal_hash!r} in {case_study}'s registry, so there is "
                f"nothing to declare a predecessor for. Check the hash against "
                f"`SELECT causal_hash FROM causal_runs WHERE label = '{label}'`."
            )
        stored = row[0]
        if stored is not None:
            if stored != supersedes_hash:
                raise ValueError(
                    f"causal run {causal_hash} already declares it supersedes {stored}; "
                    f"it cannot also supersede {supersedes_hash}"
                )
            return
        _enforce_causal_supersedes(
            db,
            causal_hash=causal_hash,
            label=label,
            tier=tier,
            supersedes_hash=supersedes_hash,
            is_repair=True,
        )
        db.execute(
            "UPDATE causal_runs SET supersedes_hash = ? WHERE causal_hash = ?",
            (supersedes_hash, causal_hash),
        )
        db.commit()
    finally:
        db.close()


def check_causal_supersedes(
    case_study: str,
    causal_hash: str,
    *,
    label: str,
    tier: str,
    supersedes_hash: str | None,
    case_dir: Path | None = None,
) -> None:
    # 中文说明
    # 把 :func:`register_causal_run` 原本在拟合后才会抛出的异常提前抛出。
    #
    # 它所包装的拒绝逻辑是正确的，仍应保留在原处；问题只是检查太晚。按这里描述的机制，``case_studies/utils/causal.py`` 一经改变，因果标识也随之变化，因为解析后的规格包含该文件整体的哈希。因此对共享解析器做一次普通编辑，所有使用它的案例都会为其标签登记第二个标识。运行接着错过缓存，付出完整 DML 拟合以及每次安慰剂重拟合的成本，最后写入时却因未指定前代而遭拒。在这个面板上意味着耗时一小时，才取得登记库本可在第一折前就给出的哈希。
    #
    # 译注：上述整文件哈希是旧机制。本版 causal.py 的 _causal_source_identity() 在 source_identity.causal_runner 中记录 CAUSAL_RUNNER_VERSION。仅编辑注释不会改变标识；其他输入不变时，调高版本号才会因实现变更产生新标识。
    #
    # 这里直接调用写入时使用的规则。如果保留两份条件，分别决定“能写什么”和“值得开始什么”，两者一旦不一致，就会拒绝本可登记的运行，或启动注定无法登记的运行。唯一无法避免的差异并无妨碍：拟合期间其他写入方可能更改登记库，所以通过这里的预检并不保证最终写入成功。仍以 ``register_causal_run`` 的决定为准。
    """Raise now what :func:`register_causal_run` would raise after the fit.

    The refusal it wraps is correct and stays where it is; only its timing is the
    problem. A causal identity moves whenever ``case_studies/utils/causal.py`` changes,
    because the resolved spec carries a hash of that whole file, so an ordinary edit to
    the shared resolver leaves every case study on it registering a second identity for
    its label. The run then misses the cache, pays the full DML fit and every placebo
    refit, and is refused at the write for naming no predecessor - which is an hour on
    this panel to be told a hash the registry could have named before the first fold.

    This calls the write-time rule itself rather than restating it. Two copies of this
    condition would decide what may be written and what is worth starting, and a
    disagreement between them either refuses a run that would have registered or starts
    one that cannot. The one place they differ is unavoidable and harmless: another
    writer can change the registry while the fit runs, so passing here is not a promise
    that the write will succeed. ``register_causal_run`` remains the authority.
    """
    if case_dir is None:
        case_dir = _case_dir(case_study)
    db = _open_registry(case_dir)
    try:
        _enforce_causal_supersedes(
            db,
            causal_hash=causal_hash,
            label=label,
            tier=tier,
            supersedes_hash=supersedes_hash,
            is_repair=db.execute(
                "SELECT 1 FROM causal_runs WHERE causal_hash = ?", (causal_hash,)
            ).fetchone()
            is not None,
        )
    finally:
        db.close()


def _enforce_causal_supersedes(
    db,
    *,
    causal_hash: str,
    label: str,
    tier: str,
    supersedes_hash: str | None,
    is_repair: bool = False,
) -> None:
    # 中文说明
    # 同一标签的第二个标准标识必须声明它取代了哪一个标识。
    #
    # 缺少声明，登记库将同时保存两条无法选择的记录，``CausalResult.one`` 会持续拒绝。不能退回到“较新者优先”：快速重拟合时 ``created_at`` 可能相同，而且其余全部靠规格定位的登记库里，只有此处会按新旧决定。因此这条链与总体变更一样，由人显式声明。
    #
    # 在此拒绝才便于修复。如果等到读取时才拒绝，就会在数小时后的下游笔记本中才发现问题，却无从知晓哪次运行引入了歧义。
    #
    # ``is_repair`` 使已有问题的登记库仍可修复。一次新拟合有责任令系统只剩一个当前标识，但对既有记录逐条补上更替关系时无法一步做到。若有三个孤立标识，任一项声明都仍留下两个当前标识；若每步都要求只剩一个，修复就会死锁：最新版仍有效，导致中间记录被拒绝，而中间记录仍有效又使最新版被拒绝。允许单个修复步骤仅减少标识数，剩余问题仍会在读取时报错说明。
    """A second canonical identity for a label must say which one it retires.

    Without the declaration the registry ends up holding two rows a reader cannot
    choose between, and ``CausalResult.one`` refuses forever. Recency is not the
    fallback: ``created_at`` ties on a fast refit, and it would be the only recency
    rule in a registry that is otherwise entirely spec-addressed. So the chain is
    declared by a person, the way a changed population is.

    Refusing here rather than at read time is what makes it fixable. The read happens
    in a downstream notebook, hours later, with no idea which run introduced the
    ambiguity.

    ``is_repair`` is what lets an already-broken registry be fixed. A new fit must
    leave exactly one identity current, because that is the state it is responsible
    for. Chaining rows that already exist cannot: with three stranded identities,
    every single declaration leaves two current, so requiring one at every step
    deadlocks - the middle row is refused because the newest is live and the newest is
    refused because the middle is. A repair step is allowed to reduce the count
    without finishing the job, and the reader's error still names what is left.
    """
    stored = (
        db.execute(
            "SELECT supersedes_hash FROM causal_runs WHERE causal_hash = ?", (causal_hash,)
        ).fetchone()
        or (None,)
    )[0]
    if supersedes_hash is not None and stored == supersedes_hash:
        # 重新登记已经带有完全相同声明的行，不会改变任何内容，必须被允许，否则接好此声明的笔记本第二次运行就不再幂等。若直接走下方检查，它会被拒绝：前代已由本行自身的更替关系退役，不再属于当前集合，因此读到的消息会是“不是当前标识……当前：无”（"not a current identity ... Current: none"）。
        return
    if stored is not None and supersedes_hash is not None:
        # 一列只能记录一条边，因此一行不能让两个标识退役。本检查保护的 INSERT 使用 COALESCE，它会保留原值并悄悄丢弃新值；declare_causal_supersedes 则会拒绝同一情形。两个路径回答相同的问题，结果必须一致，否则是否报告矛盾将取决于作者碰巧调用哪个接口。
        raise ValueError(
            f"causal run {causal_hash} already declares it supersedes {stored}; "
            f"it cannot also supersede {supersedes_hash}"
        )
    if causal_hash in causal_identities_retired(db, label=label):
        # 重现已经退役的标识本身不会产生新动作，但随附的更替声明仍须检查。若作者用较旧的检出版本重现 A，而 SUPERSEDES_CAUSAL 仍指向曾取代 A 的 B，若不拦截，就会使两行都退役。读者最终解析不到任何标识，还得不到原因提示。这比原本要防止的双标识情形更糟。
        if supersedes_hash is not None and supersedes_hash != stored:
            raise ValueError(
                f"causal run {causal_hash} is already retired by a later identity, and "
                f"declaring that it supersedes {supersedes_hash} would retire that one too. "
                f"It carries {stored or 'no declaration'}; re-register without SUPERSEDES_CAUSAL."
            )
        return
    others = current_causal_identities(db, label=label, tier=tier, exclude=causal_hash)
    if supersedes_hash is not None:
        if supersedes_hash == causal_hash:
            raise ValueError(f"causal run {causal_hash} cannot supersede itself")
        if supersedes_hash not in others:
            raise ValueError(
                f"causal run {causal_hash} declares it supersedes {supersedes_hash}, which is "
                f"not a current {tier} identity for {label!r}. Current: {others or 'none'}"
            )
        remaining = [other for other in others if other != supersedes_hash]
        if remaining and not is_repair:
            # 一列只保存一条边，一项声明只能让一行退役。如果*新*标识只取代多个现有标识中的一个，却被允许写入，标签仍与之前一样无法唯一解析，而且没有任何提示。故障就会再次转嫁给下游笔记本，这恰是写入时要求声明更替链要避免的情形。应先修复，再拟合。
            raise ValueError(
                f"causal run {causal_hash} retires {supersedes_hash}, but {remaining} would "
                f"still be current for {label!r}, so a reader still resolves to "
                f"{len(remaining) + 1}. Chain the rows that already exist first: each "
                "declares the one before it, oldest to newest."
            )
        return
    if others:
        raise ValueError(
            f"registering {causal_hash} would leave {len(others) + 1} current {tier} causal "
            f"identities for {label!r}, and a reader resolves a label to exactly one. Name the "
            f"one this run retires: set SUPERSEDES_CAUSAL to "
            f"{others[0] if len(others) == 1 else others}"
        )


def register_causal_run(
    case_study: str,
    causal_hash: str,
    *,
    label: str,
    treatment: str,
    confounders_json: str,
    embargo: int | None,
    n_folds: int | None,
    n_obs: int,
    dml_effect: float,
    dml_se_hac: float,
    covariance_type: str | None = None,
    p_value_hac: float | None,
    naive_effect: float | None,
    confounding_bias_pct: float | None,
    refutation_p: float | None,
    refutation_n_successful: int | None = None,
    refutation_placebo_json: str | None = None,
    refutation_placebo_t_json: str | None = None,
    refutation_frozen_fraction: float | None = None,
    spec_json: str,
    notebook: str | None,
    started_at: str | None,
    elapsed_s: float | None,
    supersedes_hash: str | None = None,
    case_dir: Path | None = None,
) -> None:
    # 中文说明
    # 将一次因果 DML 运行持久化到 ``causal_runs``。
    #
    # 因果 DML 估计单独存表，因为预测结果须满足的完整性约定（如 ``ic_mean`` 非空）并不适用于处理效应估计。调用方在上游计算规格和结果字段，本函数负责写入 SQL 行。
    #
    # ``supersedes_hash`` 指明此次运行取代的标准标识。如果同一标签出现第二个标准标识却未做这一声明，登记将被拒绝。这正是规则的目的：``CausalResult.one`` 要求每个标签恰有一个当前标识。未声明的重拟合会让登记库落入读者无法解析的状态，写入时默不作声，却在另一本笔记本读取时报错。这沿用 ``official_populations`` 的做法，在已有名称下改变总体时，必须指明被取代的哈希。
    """Persist one causal-DML run to ``causal_runs``.

    Causal-DML estimation lives in its own table because the predictive
    completeness contract (``ic_mean`` non-null, etc.) does not apply to
    treatment-effect estimates. Callers compute the spec and result fields
    upstream; this function owns the SQL row write.

    ``supersedes_hash`` names the canonical identity this run retires, and a second
    canonical identity for a label is refused without one. That refusal is the point:
    ``CausalResult.one`` requires exactly one current identity per label, so an
    undeclared refit leaves the registry in a state no reader can resolve, and it does
    so silently at write time and loudly at read time in a different notebook. Mirrors
    ``official_populations``, where a changed population under an existing name must
    name the hash it supersedes.
    """
    if case_dir is None:
        case_dir = _case_dir(case_study)
    import json

    spec = json.loads(spec_json) or {}
    version = spec.get("identity_version")
    immutable = version in SUPPORTED_IDENTITY_VERSIONS
    db = _open_registry(case_dir)
    try:
        _enforce_causal_supersedes(
            db,
            causal_hash=causal_hash,
            label=label,
            tier=str(spec.get("execution_tier", "canonical")),
            supersedes_hash=supersedes_hash,
            # 已经存在的行不代表一次新拟合，所以这次调用是为既有记录补接更替链的一步，无须像新增拟合的写入那样一步就让标签可以唯一解析。
            is_repair=db.execute(
                "SELECT 1 FROM causal_runs WHERE causal_hash = ?", (causal_hash,)
            ).fetchone()
            is not None,
        )
        comparable_columns = (
            "label",
            "treatment",
            "confounders_json",
            "embargo",
            "n_folds",
            "n_obs",
            "dml_effect",
            "dml_se_hac",
            "covariance_type",
            "p_value_hac",
            "naive_effect",
            "confounding_bias_pct",
            "refutation_p",
            "refutation_n_successful",
            "refutation_frozen_fraction",
            "spec_json",
            "notebook",
        )
        existing = db.execute(
            f"SELECT {', '.join(comparable_columns)} FROM causal_runs WHERE causal_hash = ?",
            (causal_hash,),
        ).fetchone()
        existing_supersedes = (
            db.execute(
                "SELECT supersedes_hash FROM causal_runs WHERE causal_hash = ?", (causal_hash,)
            ).fetchone()
            or (None,)
        )[0]
        expected = (
            label,
            treatment,
            confounders_json,
            embargo,
            n_folds,
            n_obs,
            dml_effect,
            dml_se_hac,
            covariance_type,
            p_value_hac,
            naive_effect,
            confounding_bias_pct,
            refutation_p,
            refutation_n_successful,
            refutation_frozen_fraction,
            spec_json,
            notebook,
        )
        if immutable and existing is not None:
            # 某列出现前已写入的行在该列为 NULL，补填并不构成冲突。运行本身没有改变，只是当时的登记库还没有字段记录这一事实。若把这也视为冲突，升级就会破坏相同结果的重复登记，相当于在没有更改任何数值时强迫重拟合。
            #
            # 此种补填只针对迁移新增的列。其他参与比较的列允许为空，原因与数据库模式无关：例如成功的安慰剂抽样不足时 refutation_p 为 None；后一次运行若实际获得该值，就确实发生了变化，仍须判为冲突。若见 NULL 就填，会覆盖不可变行，并顺带刷新它的执行来源信息。
            stored = list(existing)
            backfilled_positions: set[int] = set()
            for position, value in enumerate(expected):
                if comparable_columns[position] not in MIGRATION_BACKFILLED_COLUMNS:
                    continue
                if stored[position] is None and value is not None:
                    stored[position] = value
                    backfilled_positions.add(position)
            backfilled = bool(backfilled_positions)
            if tuple(stored) != expected:
                # 排除某列是因为本次确实补填了它。若迁移列的已存值非 NULL，如记录口径从 1000 改为 998，或重登记传入 None 而原值为 10，就是真实差异。若简单按列名排除，程序虽抛异常却说不出差在哪。空错误消息正是本分支曾修复过的缺陷，这次会从另一侧再次触发。
                conflicting = [
                    name
                    for position, (name, was, now) in enumerate(
                        zip(comparable_columns, existing, expected, strict=True)
                    )
                    if was != now and position not in backfilled_positions
                ]
                raise ValueError(
                    f"immutable causal result conflict for {causal_hash}: "
                    f"{', '.join(conflicting)} would change"
                )
            if supersedes_hash is not None and existing_supersedes is None:
                db.execute(
                    "UPDATE causal_runs SET supersedes_hash = ? WHERE causal_hash = ?",
                    (supersedes_hash, causal_hash),
                )
                db.commit()
            if not backfilled:
                return
        # 使用 ON CONFLICT DO UPDATE，与 register_paired_metrics 一致。INSERT OR REPLACE 隐含的 DELETE 会引发外键级联，还会丢失原始 created_at 时间戳，故在这里避免这种替换。
        db.execute(
            """
            INSERT INTO causal_runs (
                causal_hash, label, treatment, confounders_json, embargo,
                n_folds, n_obs, dml_effect, dml_se_hac, covariance_type, p_value_hac,
                naive_effect, confounding_bias_pct, refutation_p,
                refutation_n_successful, refutation_placebo_json,
                refutation_placebo_t_json,
                refutation_frozen_fraction,
                spec_json, notebook, started_at, elapsed_s, git_commit,
                supersedes_hash, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(causal_hash) DO UPDATE SET
                label=excluded.label,
                treatment=excluded.treatment,
                confounders_json=excluded.confounders_json,
                embargo=excluded.embargo,
                n_folds=excluded.n_folds,
                n_obs=excluded.n_obs,
                dml_effect=excluded.dml_effect,
                dml_se_hac=excluded.dml_se_hac,
                -- Plain, not COALESCE: it is in `comparable_columns`, so an immutable
                -- row has already had it backfilled or matched. The
                -- `refutation_frozen_fraction` shape.
                covariance_type=excluded.covariance_type,
                p_value_hac=excluded.p_value_hac,
                naive_effect=excluded.naive_effect,
                confounding_bias_pct=excluded.confounding_bias_pct,
                refutation_p=excluded.refutation_p,
                refutation_n_successful=excluded.refutation_n_successful,
                -- Fill-once, like supersedes_hash. A row registered before this column
                -- existed carries NULL, and a re-registration that recomputes the draws
                -- should fill it; one that does not must not erase them.
                refutation_placebo_json=COALESCE(
                    excluded.refutation_placebo_json, causal_runs.refutation_placebo_json
                ),
                -- Fill-once for the same reason, and separately: a row whose p-value was
                -- computed on raw thetas, before the t-statistic correction, has no t-scale
                -- draws to recover, so NULL here is what distinguishes it from a corrected
                -- one. Erasing a filled value would lose that distinction.
                refutation_placebo_t_json=COALESCE(
                    excluded.refutation_placebo_t_json, causal_runs.refutation_placebo_t_json
                ),
                -- Plain, not COALESCE: this column is in `comparable_columns`, so by the
                -- time the UPDATE runs the value either matched the stored one or was
                -- backfilled into it. That is the `refutation_n_successful` shape, not the
                -- `refutation_placebo_json` one, which is fill-once because nothing
                -- compares it.
                refutation_frozen_fraction=excluded.refutation_frozen_fraction,
                spec_json=excluded.spec_json,
                notebook=excluded.notebook,
                started_at=excluded.started_at,
                elapsed_s=excluded.elapsed_s,
                git_commit=excluded.git_commit,
                -- Fill-once, matching the UPDATE above. A re-registration that
                -- passes no declaration must not clobber one that was made: the row
                -- it retired would go live again and the reader would see two.
                -- Reachable through the migration backfill path, which skips the
                -- early return.
                supersedes_hash=COALESCE(excluded.supersedes_hash, causal_runs.supersedes_hash)
            WHERE causal_runs.label IS NOT excluded.label
               OR causal_runs.treatment IS NOT excluded.treatment
               OR causal_runs.confounders_json IS NOT excluded.confounders_json
               OR causal_runs.embargo IS NOT excluded.embargo
               OR causal_runs.n_folds IS NOT excluded.n_folds
               OR causal_runs.n_obs IS NOT excluded.n_obs
               OR causal_runs.dml_effect IS NOT excluded.dml_effect
               OR causal_runs.dml_se_hac IS NOT excluded.dml_se_hac
               OR causal_runs.covariance_type IS NOT excluded.covariance_type
               OR causal_runs.p_value_hac IS NOT excluded.p_value_hac
               OR causal_runs.naive_effect IS NOT excluded.naive_effect
               OR causal_runs.confounding_bias_pct IS NOT excluded.confounding_bias_pct
               OR causal_runs.refutation_p IS NOT excluded.refutation_p
               OR causal_runs.refutation_n_successful IS NOT excluded.refutation_n_successful
               OR causal_runs.refutation_frozen_fraction
                   IS NOT excluded.refutation_frozen_fraction
               OR causal_runs.spec_json IS NOT excluded.spec_json
               OR causal_runs.notebook IS NOT excluded.notebook
               OR (excluded.supersedes_hash IS NOT NULL
                   AND causal_runs.supersedes_hash IS NOT excluded.supersedes_hash)
            """,
            (
                causal_hash,
                label,
                treatment,
                confounders_json,
                embargo,
                n_folds,
                n_obs,
                dml_effect,
                dml_se_hac,
                covariance_type,
                p_value_hac,
                naive_effect,
                confounding_bias_pct,
                refutation_p,
                refutation_n_successful,
                refutation_placebo_json,
                refutation_placebo_t_json,
                refutation_frozen_fraction,
                spec_json,
                notebook,
                started_at,
                elapsed_s,
                _git_hash(),
                supersedes_hash,
                _utc_now(),
            ),
        )
        db.commit()
    finally:
        db.close()
