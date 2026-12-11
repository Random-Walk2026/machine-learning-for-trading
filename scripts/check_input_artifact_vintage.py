#!/usr/bin/env python3
# 中文说明
# 磁盘上的每个输入产物，其版本都曾用于注册表所记录的训练运行的拟合。
#
# 对于保留注册表的案例研究，运行前有四项检查可能拒绝一次运行：输入产物版本、运行总体的哈希值、因果标识和候选集。
# ``scripts/check_supersedes_literals.py`` 负责后三项。本脚本负责第一项，此前只有等到运行本身中止，才会发现问题。
#
# 如果一次运行要加入某个运行总体，而该总体拟合时使用的是同一输入产物的另一个版本，``_enforce_input_artifact_vintage`` 就会拒绝这次运行。重新生成 stage-03 或 stage-04 的产物后，后续每次运行都会被拒绝，直到 ``declare_artifact_supersession`` 记录新版本替换了哪个 SHA 值。2026-09-10，``us_equities_panel/06_linear`` 在制定执行计划时就遇到了这种情况：磁盘上 ``model_based.parquet`` 的哈希值为 ``0e74d15f``，而 ``fwd_ret_1d`` 已注册的训练运行在拟合时使用的版本是 ``86ece972``。
#
# **这项检查的代价和收益都与其他三项不同。** 拒绝发生在拟合之前，因为每条执行路径都会先执行 ``register_training_run``，然后才开始拟合。因此，被拒绝的代价是一次启动和一个队列位置，不会耗费拟合所需的算力。这项检查的价值不在于避免计算损失，而在于可以放心地将整条任务链加入队列，知道它不会在启动十秒后就因此中止。
#
# **只有声明了替代关系，第二个版本才有效**，因此，如果只检查磁盘文件和运行记录，就会把每一次有意重新生成产物都误报为缺陷。实际判定条件更严格：磁盘文件的 SHA 值与注册表中运行记录锁定的值不同，*并且* ``artifact_supersessions`` 中没有任何记录将该锁定版本标记为已停用。这正是 ``input_artifact_vintage_conflicts`` 检查的条件，本脚本直接调用它，无需另写一遍判定逻辑。如果预检通过，注册时却遭到拒绝，就等于放行了一条无法执行的任务链。
#
# **未检查的项目也会报告，因为把没有检查过的项目判为通过，正是这类检查要防范的问题。** 有两种情况不在检查范围内。
#
# 一种是无法根据名称定位产物。有三个名称可以通过案例研究自身的规格解析（``financial``、``model_based``、``label``），而 ``eval_label`` 则通过加载器使用的分类映射解析。其他名称一律报告为 ``unresolved``。
#
# 另一种是训练运行的规格采用 ``_input_artifact_shas`` 无法读取的结构记录输入，此类运行按模型族报告为 ``unchecked``。目前使用的九个注册表中已没有这种情况：规则现在能读取全部三种记录结构，即 ``artifacts``、在 ``input_data_spec.input_data_spec.artifacts`` 处多嵌套一层的 ``deep_learning`` 数据，以及 ``latent_factors`` 的 ``files`` 列表，其中的 ``{role, sha256}`` 条目使用 ``sha256:`` 前缀。在扩大读取范围之前，后两种结构导致 119 次运行被漏检，其中序列模型运行 77 次，潜因子模型运行 42 次。注册过程和本脚本当时都没有检查这些运行。
#
# 这一类别仍然保留，遇到相应情况时仍会报告，因为这关系到整个脚本的设计：如果检查器只遍历规则返回的结果，即使注册表里全是无法读取输入记录的运行，也会报告一切正常。这种情况仍然只报告，不会导致检查失败。如果预检比它所预先执行的注册规则更严格，就会拒绝本可通过注册的任务链，那是另一种更糟的错误。
#
# 用法::
#
#     python scripts/check_input_artifact_vintage.py                    # 检查所有案例研究
#     python scripts/check_input_artifact_vintage.py --case-study etfs  # 检查单个案例研究
#     python scripts/check_input_artifact_vintage.py --json
#
# 只要有一个产物使用未声明的版本，脚本就以非零状态码退出。
"""Every input artifact on disk is a vintage the registry's runs were fitted on.

A kept-registry case study has four pre-flight resolutions that can refuse a run: input
artifact vintage, population hash, causal identity, and candidate sets.
``scripts/check_supersedes_literals.py`` covers the last three. This covers the first, which
until now had no warning but the run itself stopping.

``_enforce_input_artifact_vintage`` refuses a run that would join a population fitted on a
different vintage of the same input artifact. Regenerate a stage-03 or stage-04 artifact and
every later run refuses until ``declare_artifact_supersession`` records which sha the new one
replaces. On 2026-09-10 ``us_equities_panel/06_linear`` hit exactly that at plan time:
``model_based.parquet`` on disk hashed ``0e74d15f`` while the registered training runs for
``fwd_ret_1d`` had been fitted against ``86ece972``.

**What this costs and what it saves, because the two differ from the other three.** This
refusal fires BEFORE the fit - ``register_training_run`` runs ahead of it on every path - so
it costs a launch and a queue slot rather than compute. The value is not a loss prevented but
a chain that can be queued knowing it will not stop ten seconds in.

**The declared supersession is what makes a second vintage legitimate**, so a check that read
only the disk and the runs would report every deliberate regeneration as a defect. The
condition is narrower: the sha on disk differs from what the registry's runs pin, *and*
``artifact_supersessions`` holds no row retiring the pinned one. That is
``input_artifact_vintage_conflicts``, and this script calls it rather than restating it - a
pre-flight that passes where registration refuses is a green light for a chain that will not
run.

**What is NOT checked is reported, because a checker that answers green for what it did not
look at is the failure this whole class is about.** Two things fall outside.

An artifact NAME it cannot locate: three resolve from the case study's own specs
(``financial``, ``model_based``, ``label``) and ``eval_label`` through the classification
mapping the loader uses. Any other name is reported ``unresolved``.

A training run whose spec records its inputs in a shape ``_input_artifact_shas`` does not
read, reported ``unchecked`` per family. Nothing in the nine live registries is in that state
any more: the rule reads all three recorded shapes - ``artifacts``,
the ``deep_learning`` payload nested one level deeper at
``input_data_spec.input_data_spec.artifacts``, and the ``latent_factors`` ``files`` list of
``{role, sha256}`` with a ``sha256:`` prefix. Before that widening
the two missed 119 runs, 77 sequence and 42 latent, which neither registration nor this
script checked.

The category stays, and stays able to fire, because that is the whole shape of this file: a
checker that walks only what the rule returns would report a registry of nothing but
unreadable runs as entirely clean. It is still reported rather than fatal - a pre-flight
stricter than the rule it previews would refuse a chain registration would accept, which is a
different failure and a worse one.

Usage::

    python scripts/check_input_artifact_vintage.py                    # every case study
    python scripts/check_input_artifact_vintage.py --case-study etfs  # one
    python scripts/check_input_artifact_vintage.py --json

Exits non-zero when any artifact is on an undeclared vintage.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from case_studies.utils.registry.registration import (  # noqa: E402
    _declared_artifact_supersessions,
    _input_artifact_shas,
    _registered_artifact_shas,
    input_artifact_vintage_conflicts,
)
from scripts.registry_store_root import registry_store_root  # noqa: E402
from utils.artifact_specs import load_feature_spec, load_label_spec  # noqa: E402
from utils.modeling import (
    _sha256_file,  # noqa: E402
    get_classification_eval_label,  # noqa: E402
)


@dataclass(frozen=True)
class Finding:
    case_study: str
    label: str
    artifact: str
    # current            该标签的运行在拟合时使用的就是磁盘上的文件
    # superseded         磁盘版本已被运行记录锁定，其他锁定版本均已停用
    # mixed              磁盘版本已被运行记录锁定，另有锁定版本尚未停用
    # accepted_replacement  尚无运行记录锁定磁盘版本，该版本已取代所有锁定版本
    # undeclared         注册时会拒绝这次运行
    # unresolved         本脚本无法根据产物名称定位文件
    # unchecked          该运行采用规则无法读取的结构记录输入
    # absent             运行记录锁定了该文件，但磁盘上没有该文件
    status: str
    on_disk: str | None
    pinned: tuple[str, ...]
    detail: str

    @property
    def is_failure(self) -> bool:
        return self.status == "undeclared"


def _default_artifacts_root() -> Path:
    # 中文说明
    # 根据解析得到的 ``run_log`` 确定路径，不使用固定路径。
    #
    # 直到 2026-10-19，这里仍硬编码为 ``~/ml4t/artifacts/case_studies``，而该目录早在 2026-09-24 的整合中就已删除。因此，无论注册表里有什么，每次运行都会报告 ``0 artifact/label pair(s)`` 并以零状态码退出。:mod:`scripts.registry_store_root` 记录了实测结果和这一问题造成的代价。
    """Derived from a resolved ``run_log``, never a fixed path.

    This was a hardcoded ``~/ml4t/artifacts/case_studies`` until 2026-10-19, which the
    2026-09-24 consolidation had deleted, so every run reported ``0 artifact/label pair(s)``
    and exited zero whatever the registries held. :mod:`scripts.registry_store_root` has the
    measurement and what it cost.
    """
    return registry_store_root(REPO_ROOT)


def _relative(spec: dict | None, default: str) -> str:
    # 中文说明
    # 产物生成程序被指定写入的位置，默认采用标准目录布局。
    #
    # ``utils.artifact_specs.resolve_storage_path`` 将此相对路径拼接到 ``get_case_study_dir`` 返回的目录下，该目录是工作树中的 case_studies/<id>。产物并不在这里：检出的工作树只有一个被 Git 忽略的 ``run_log`` 符号链接，没有任何特征或标签文件。因此，这里从规格中取出相对路径，将其拼接到产物根目录下。
    """Where the producer was told to write it, defaulting to the canonical layout.

    ``utils.artifact_specs.resolve_storage_path`` joins this to ``get_case_study_dir``, which
    answers with the WORKTREE's case_studies/<id>. The artifacts are not there - a checkout
    carries a gitignored ``run_log`` symlink and no features or labels at all - so the
    relative half is taken from the spec and joined to the artifacts root instead.
    """
    if spec is None:
        return default
    return str((spec.get("storage") or {}).get("path", default))


def _artifact_path(case_dir: Path, case_study: str, name: str, label: str) -> Path | None:
    if name == "financial":
        return case_dir / _relative(
            load_feature_spec(case_study, "financial"), "features/financial.parquet"
        )
    if name == "model_based":
        return case_dir / _relative(
            load_feature_spec(case_study, "model_based"), "features/model_based.parquet"
        )
    if name == "label":
        return case_dir / _relative(load_label_spec(case_study, label), f"labels/{label}.parquet")
    if name == "eval_label":
        try:
            eval_label = get_classification_eval_label(case_study, label)
        except (KeyError, ValueError, OSError):
            # KeyError：该标签是回归目标，未声明评估标签，这是常见情况。
            # OSError：缺少 setup.yaml，所有合成案例研究都是如此。
            # 无论哪种情况，都无法根据该名称定位文件，调用方会将其报告为未检查，而不会判为通过。
            return None
        return case_dir / _relative(
            load_label_spec(case_study, eval_label), f"labels/{eval_label}.parquet"
        )
    return None


def _unread_input_shapes(con: sqlite3.Connection, case_study: str) -> list[Finding]:
    # 中文说明
    # 找出已有输入记录但 ``_input_artifact_shas`` 未能从中返回任何结果的运行。
    #
    # 在这一层不作报告，会让同一个缺陷在更高一层重现，过去确实如此：规则只读取 ``computation.input_data_spec.artifacts``，而有两个产物生成程序将输入记录在别处。如果检查器只遍历规则返回的结果，那么即使注册表里全是这类运行，也会报告一切正常。
    #
    # 这里依据规则实际返回的结果进行检查，无需列举记录结构。因此，扩大规则的读取范围后，相应记录会自动从未检查列表中消失。即使某个产物生成程序引入第四种结构，采用该结构的运行也会自动列入此处，无需修改这段代码。
    """Runs whose recorded inputs ``_input_artifact_shas`` returns nothing for.

    Silence here would be the same defect one level up, and it was: the rule read
    ``computation.input_data_spec.artifacts`` alone while two producers recorded somewhere
    else, and a checker that only walks what the rule returns reports a registry of nothing
    but those runs as entirely clean.

    Written against what the rule RETURNS rather than against a list of shapes, so widening
    the rule empties this by itself and a producer that invents a fourth shape lands here
    without anyone editing it.
    """
    try:
        rows = list(con.execute("SELECT family, label, spec_json FROM training_runs"))
    except sqlite3.DatabaseError:
        return []
    unread: dict[tuple[str, str], int] = {}
    for family, label, spec_json in rows:
        if _input_artifact_shas(spec_json):
            continue
        try:
            nested = (json.loads(spec_json) or {}).get("computation", {}).get("input_data_spec", {})
        except (TypeError, ValueError):
            nested = {}
        if "files" in nested:
            shape = "input_data_spec.files"
        elif isinstance(nested.get("input_data_spec"), dict):
            shape = "input_data_spec.input_data_spec.artifacts"
        else:
            shape = "no artifact shas recorded"
        unread[(str(family), shape)] = unread.get((str(family), shape), 0) + 1
    return [
        Finding(
            case_study=case_study,
            label="",
            artifact=family,
            status="unchecked",
            on_disk=None,
            pinned=(),
            detail=(
                f"{count} {family} run(s) record their inputs at {shape}, which the vintage "
                "rule does not read, so registration does not check their vintage either and "
                "neither does this"
            ),
        )
        for (family, shape), count in sorted(unread.items())
    ]


def check_case_study(
    case_study: str, *, artifacts_root: Path, digests: dict[Path, str] | None = None
) -> list[Finding]:
    digests = {} if digests is None else digests
    case_dir = artifacts_root / case_study
    db_path = case_dir / "run_log" / "registry.db"
    if not db_path.is_file():
        return []

    def sha(path: Path) -> str | None:
        if not path.is_file():
            return None
        if path not in digests:
            digests[path] = _sha256_file(path)
        return digests[path]

    findings: list[Finding] = []
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        try:
            labels = sorted(
                str(row[0])
                for row in con.execute("SELECT DISTINCT label FROM training_runs")
                if row[0]
            )
        except sqlite3.DatabaseError as exc:
            return [
                Finding(
                    case_study=case_study,
                    label="",
                    artifact="",
                    status="unresolved",
                    on_disk=None,
                    pinned=(),
                    detail=f"registry unreadable: {exc}",
                )
            ]
        findings.extend(_unread_input_shapes(con, case_study))
        for label in labels:
            registered = _registered_artifact_shas(con, label=label)
            incoming: dict[str, str] = {}
            for name, pinned in sorted(registered.items()):
                path = _artifact_path(case_dir, case_study, name, label)
                if path is None:
                    findings.append(
                        Finding(
                            case_study=case_study,
                            label=label,
                            artifact=name,
                            status="unresolved",
                            on_disk=None,
                            pinned=tuple(sorted(pinned)),
                            detail=(
                                f"{len(pinned)} sha(s) pinned for an artifact name this script "
                                "cannot locate, so its vintage is unchecked"
                            ),
                        )
                    )
                    continue
                on_disk = sha(path)
                if on_disk is None:
                    findings.append(
                        Finding(
                            case_study=case_study,
                            label=label,
                            artifact=name,
                            status="absent",
                            on_disk=None,
                            pinned=tuple(sorted(pinned)),
                            detail=f"{path} is pinned by {len(pinned)} run(s) and is not on disk",
                        )
                    )
                    continue
                incoming[name] = on_disk

            conflicts = {
                conflict.artifact_name: conflict
                for conflict in input_artifact_vintage_conflicts(
                    con, label=label, incoming=incoming
                )
            }
            for name, on_disk in incoming.items():
                pinned = tuple(sorted(registered.get(name, set())))
                if name in conflicts:
                    findings.append(
                        Finding(
                            case_study=case_study,
                            label=label,
                            artifact=name,
                            status="undeclared",
                            on_disk=on_disk,
                            pinned=pinned,
                            detail=conflicts[name].message,
                        )
                    )
                    continue
                # 没有冲突时，还要区分三种状态。过去将它们统归为 "current"，会把从未有任何运行使用过的文件说成是拟合时用过的文件，随后 --quiet 又会隐藏这条结果。
                retired = _declared_artifact_supersessions(con, artifact_name=name, sha256=on_disk)
                others = tuple(sha for sha in pinned if sha != on_disk)
                if on_disk not in pinned:
                    findings.append(
                        Finding(
                            case_study=case_study,
                            label=label,
                            artifact=name,
                            status="accepted_replacement",
                            on_disk=on_disk,
                            pinned=pinned,
                            detail=(
                                "no run for this label was fitted on the file now on disk; "
                                f"a declaration retires the {len(pinned)} vintage(s) that were, "
                                "so registration accepts the next run"
                            ),
                        )
                    )
                elif not others:
                    findings.append(
                        Finding(
                            case_study=case_study,
                            label=label,
                            artifact=name,
                            status="current",
                            on_disk=on_disk,
                            pinned=pinned,
                            detail="the runs registered for this label were fitted on this file",
                        )
                    )
                elif all(sha in retired for sha in others):
                    findings.append(
                        Finding(
                            case_study=case_study,
                            label=label,
                            artifact=name,
                            status="superseded",
                            on_disk=on_disk,
                            pinned=pinned,
                            detail=(
                                f"the registry holds {len(pinned)} vintages, and a declaration "
                                "retires every one the disk vintage replaced"
                            ),
                        )
                    )
                else:
                    findings.append(
                        Finding(
                            case_study=case_study,
                            label=label,
                            artifact=name,
                            status="mixed",
                            on_disk=on_disk,
                            pinned=pinned,
                            detail=(
                                f"the registry holds {len(pinned)} vintages and nothing retires "
                                f"{', '.join(sha[:8] for sha in others if sha not in retired)}. "
                                "Registration stays silent because the file on disk is one of "
                                "them, so the mixture is already in the population"
                            ),
                        )
                    )
    finally:
        con.close()
    return findings


def check_all(*, artifacts_root: Path, only: str | None = None) -> list[Finding]:
    if not artifacts_root.is_dir():
        return []
    names = (
        [only]
        if only
        else sorted(p.name for p in artifacts_root.iterdir() if (p / "run_log").is_dir())
    )
    digests: dict[Path, str] = {}
    findings: list[Finding] = []
    for name in names:
        findings.extend(check_case_study(name, artifacts_root=artifacts_root, digests=digests))
    return findings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--case-study", default=None, help="check one instead of all")
    parser.add_argument(
        "--artifacts-root",
        type=Path,
        default=_default_artifacts_root(),
        help="where the per-case-study run_log/ directories live",
    )
    parser.add_argument("--json", action="store_true", help="emit findings as JSON")
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="print only the artifacts that are not on a vintage the registry carries",
    )
    args = parser.parse_args(argv)

    findings = check_all(artifacts_root=args.artifacts_root, only=args.case_study)

    if args.json:
        print(json.dumps([asdict(f) for f in findings], indent=1, default=list))
    else:
        for finding in findings:
            if args.quiet and finding.status == "current":
                continue
            head = f"{finding.status.upper():<11} {finding.case_study}/{finding.label}"
            print(f"{head}  {finding.artifact}")
            print(f"            {finding.detail}")
        counts = {
            status: sum(f.status == status for f in findings)
            for status in (
                "current",
                "superseded",
                "mixed",
                "accepted_replacement",
                "undeclared",
                "unresolved",
                "unchecked",
                "absent",
            )
        }
        # 显示文字：`{len(findings)}` 对产物/标签：
        print(
            f"{len(findings)} artifact/label pair(s): "
            + ", ".join(f"{n} {status}" for status, n in counts.items() if n)
        )

    return 1 if any(f.is_failure for f in findings) else 0


if __name__ == "__main__":
    raise SystemExit(main())
