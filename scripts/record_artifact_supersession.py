#!/usr/bin/env python3
# 中文说明
# 在新产物的伴随文件中记录它替代了哪个旧产物，以及哪些内容得以保留。
#
# 凡是使用阶段 04 的时序产物进行拟合的训练运行，其标识都会通过整个文件的 sha256 锁定该产物。
# 在留出集上重新训练时，产物必须包含留出集对应的折。追加这一折会改变整个文件的摘要，
# 因此，即使选择配置时依据的每一折都保持原样，锁也会拒绝这次重新训练。
# 仅凭整个文件的摘要，恰恰无法判断文件是经过了扩展，还是被重新写过。
#
# 趁两个文件都还在磁盘上，此脚本一次性作出判断并记录结果：先用锁中指定的 sha256 校验旧文件，
# 再分别按折计算两个文件的摘要，然后将旧文件的 sha256 以及原样保留下来的各折的摘要
# 写入新文件的伴随文件。被替代文件的 sha256 将这条记录唯一地关联到锁定的版本，
# 因此，针对其他版本记录的替代关系不能视为也适用于这个版本。
#
# 如果旧文件中的任何一折在新文件中缺失，或其中的值发生变化，脚本就会拒绝写入任何记录。
# 这种变更属于替换，而非扩展。用旧文件拟合出的任何结果都不能沿用到新文件上。
#
# 这条记录为一个即将不复存在的文件保留了证据。如何使用这条记录，即哪项检查允许哪次重新训练，
# 由获取并执行锁的代码决定。此脚本只负责在答案仍可查明时将其记录下来。
#
# 脚本还会通过 ``declare_artifact_supersession`` 将替代关系记入案例研究的注册表，
# 从而允许首次使用新文件进行拟合的训练运行。两条记录分别回答不同的问题：
# 伴随文件说明替换后原有的锁是否仍然有效，注册表说明新运行能否加入使用旧版本拟合的那组运行。
# 作者既已确认前者，就不应还要掌握另一条命令才能声明后者。
#
# 用法：
#     uv run python scripts/record_artifact_supersession.py         --superseded ~/ml4t/preserved/.../model_based.parquet         --current case_studies/fx_pairs/features/model_based.parquet         [--expect-sha256 750be334...] [--fold-column fold] [--dry-run]
"""Record, in a new artifact's sidecar, which older artifact it replaces and what survived.

A stage-04 temporal artifact is pinned into every training identity fitted on it by
whole-file sha256. Appending the holdout fold - which is what a holdout retrain needs the
artifact to carry - changes that digest, and the lock then refuses the retrain even though
every fold the configuration was selected under is unchanged. Whether the file was extended
or rewritten is exactly what a whole-file digest cannot say.

This script says it, once, while both files are still on disk: it verifies the old file
against the sha256 the lock names, digests each file per fold, and writes into the new
file's sidecar the old file's sha256 together with the per-fold digests of the folds that
came through unchanged. The replaced sha256 ties the record to one pin and to no other, so
a supersession recorded against a different vintage cannot be read as covering this one.

It refuses to record anything if a fold the old file held is missing from the new one or
holds different values there. That is a replacement, not an extension, and no result
fitted on the old file may be carried across it.

The record is evidence about a file that will not exist much longer. What consumes it -
which check admits which retrain - is decided where locks are taken and executed, not
here; this script only makes the answer recordable while it is still knowable.

It also records the supersession in the case study's registry, via
``declare_artifact_supersession``, which is what admits the first training run fitted on
the new file. The two records answer different questions - the
sidecar whether a lock survives the replacement, the registry whether a new run may join a
population fitted on the old vintage - and an author who has established the first should
not have to know a second command to state the second.

Usage:
    uv run python scripts/record_artifact_supersession.py \
        --superseded ~/ml4t/preserved/.../model_based.parquet \
        --current case_studies/fx_pairs/features/model_based.parquet \
        [--expect-sha256 750be334...] [--fold-column fold] [--dry-run]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import polars as pl

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from case_studies.utils.artifact_digest import (  # noqa: E402
    fold_digests,
    read_digest,
    sidecar_path,
)
from case_studies.utils.registry.registration import (  # noqa: E402
    declare_artifact_supersession,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--superseded", type=Path, required=True, help="the artifact being replaced"
    )
    parser.add_argument("--current", type=Path, required=True, help="the artifact now in place")
    parser.add_argument(
        "--expect-sha256",
        help="refuse unless the superseded file hashes to this - paste it from the lock",
    )
    parser.add_argument("--fold-column", default="fold")
    parser.add_argument("--dry-run", action="store_true", help="report, write nothing")
    args = parser.parse_args()

    old_path, new_path = args.superseded.expanduser(), args.current.expanduser()
    for path in (old_path, new_path):
        if not path.is_file():
            print(f"error: {path} is not a file", file=sys.stderr)
            return 1
    old_sha, new_sha = sha256_file(old_path), sha256_file(new_path)
    if old_sha == new_sha:
        # 产物的标识取决于摘要，而非路径。如果两个文件的每个字节都相同，
        # 那么任何锁定其中一个文件的锁都会将两者视为同一产物。因此，从该摘要指向自身的边
        # 表示一次并未发生的替代，也没有指明哪个旧版本被替代。
        print(
            f"error: {old_path} and {new_path} are the same artifact ({old_sha[:12]}); "
            "an artifact cannot supersede itself",
            file=sys.stderr,
        )
        return 1

    if args.expect_sha256 and old_sha != args.expect_sha256:
        print(
            f"error: {old_path} hashes to {old_sha}, not the expected {args.expect_sha256}. "
            "This is not the artifact the lock pins.",
            file=sys.stderr,
        )
        return 1

    # 文件中连折列都没有，是下文脚本拒绝的替换情形中最极端的一种，并非另一类输入。
    # 在计算摘要前检查模式，就能按下文的逻辑拒绝该文件。如果直接调用 `fold_digests`，
    # 它会抛出 KeyError，以前按文档操作的作者因此看到的是异常回溯，而非明确的判断结果。
    # 从模式中读取列名即可，无需读取数据帧，因此即使产物有 1.3 GB，这项检查也几乎没有开销。
    old_columns = pl.scan_parquet(old_path).collect_schema().names()
    new_columns = pl.scan_parquet(new_path).collect_schema().names()
    if args.fold_column not in old_columns:
        print(
            f"error: {old_path.name} has no {args.fold_column!r} column, so it holds no "
            "per-fold values for a replacement to carry across. There is nothing for this "
            "record to say. Nothing was written.",
            file=sys.stderr,
        )
        return 1
    if args.fold_column not in new_columns:
        # 显示文字：错误：`{new_path.name}` 没有 `{args.fold_column!r}` 列，因此其中缺少 `{old_path.name}` 的所有折。
        print(
            f"error: {new_path.name} has no {args.fold_column!r} column, so every fold in "
            f"{old_path.name} is missing from it.",
        )
        print(
            "This file replaces the pinned artifact rather than extending it, so no lock "
            "fitted on the old one may be reconstructed against it. Nothing was written.",
            file=sys.stderr,
        )
        print(
            "A new training run may still be admitted onto the new vintage, which is the "
            "separate question declare_artifact_supersession answers - call it directly.",
            file=sys.stderr,
        )
        return 1

    old_folds = fold_digests(pl.read_parquet(old_path), fold_column=args.fold_column)
    new_folds = fold_digests(pl.read_parquet(new_path), fold_column=args.fold_column)

    missing = sorted(fold for fold in old_folds if fold not in new_folds)
    changed = sorted(
        fold
        for fold, digest in old_folds.items()
        if fold in new_folds and new_folds[fold] != digest
    )
    if missing or changed:
        if missing:
            # 显示文字：错误：折 `{missing}` 存在于 `{old_path.name}` 中，但在 `{new_path.name}` 中缺失
            print(f"error: folds {missing} are in {old_path.name} and not in {new_path.name}")
        if changed:
            # 显示文字：错误：折 `{changed}` 在 `{new_path.name}` 中的值与原值不同
            print(f"error: folds {changed} hold different values in {new_path.name}")
        print(
            "This file replaces the pinned artifact rather than extending it, so no lock "
            "fitted on the old one may be reconstructed against it. Nothing was written.",
            file=sys.stderr,
        )
        return 1

    added = sorted(set(new_folds) - set(old_folds), key=lambda fold: (len(fold), fold))
    record = read_digest(new_path)
    record["supersedes"] = {"sha256": old_sha, "fold_digests": old_folds}
    record.setdefault("fold_digests", new_folds)

    # 显示文字：被替代的产物： `{old_path}`  sha256 `{old_sha[:12]}`  折 `{sorted(old_folds)}`
    print(f"superseded: {old_path}  sha256 {old_sha[:12]}  folds {sorted(old_folds)}")
    # 显示文字：当前产物：    `{new_path}`  折 `{sorted(new_folds)}`
    print(f"current:    {new_path}  folds {sorted(new_folds)}")
    print(f"unchanged:  {sorted(old_folds)}")
    print(f"added:      {added or 'none'}")
    if args.dry_run:
        # 显示文字：--dry-run：未写入伴随文件
        print("--dry-run: sidecar not written")
        return 0
    sidecar_path(new_path).write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print(f"wrote {sidecar_path(new_path)}")

    # 先写入伴随文件，再声明替代关系，因为伴随文件提供证据，声明以此为依据。
    # 如果注册表无法接受声明，例如产物所在的案例目录中没有注册表，或没有已注册的运行使用被替代的 sha 所标识的产物进行过拟合，
    # 脚本只报告原因，不抛出异常。无论声明是否成功，上文关于旧文件中各折均原样保留的结论都已成立，
    # 需要在注册表中建立这条替代关系的作者也能确切知道未能建立的原因。
    case_dir = new_path.resolve().parent.parent
    artifact_name = new_path.name.split(".")[0]
    if not (case_dir / "run_log" / "registry.db").is_file():
        # 显示文字：`{case_dir / 'run_log'}` 中没有注册表：未在注册表中声明替代关系
        print(f"no registry at {case_dir / 'run_log'}: registry supersession not declared")
        return 0
    try:
        declare_artifact_supersession(
            case_dir.name,
            artifact_name,
            sha256=new_sha,
            supersedes_sha256=old_sha,
            case_dir=case_dir,
        )
    except ValueError as exc:
        # 显示文字：未在注册表中声明替代关系：`{exc}`
        print(f"registry supersession not declared: {exc}")
        return 0
    # 显示文字：已在 `{case_dir.name}` 的注册表中声明：`{artifact_name}` 的版本 `{new_sha[:12]}` 替代了 `{old_sha[:12]}`
    print(
        f"declared in {case_dir.name}'s registry: {artifact_name} {new_sha[:12]} supersedes {old_sha[:12]}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
