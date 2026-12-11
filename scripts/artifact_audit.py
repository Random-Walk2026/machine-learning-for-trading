#!/usr/bin/env python3
# 中文说明
# 报告引用了磁盘上不存在的特征产物的已注册拟合记录。
#
# 训练标识中包含 ``computation.feature_artifacts.<role>.sha256``，其值是
# 拟合时读取的产物的哈希值。其他环节都不检查文件是否仍在，因此即使输入已经丢失，
# 拟合记录仍能正常解析，看起来也没有异常，但它只能表明曾经得到过这个结果，
# 无法据此复现结果。
#
# **审计会打印实际遍历的范围，这项输出有其用意。** 早先运行这个审计脚本的一个
# 尚未提交的版本时，脚本报告 144 条拟合记录引用的 ``crypto_perps_funding/financial``
# 缺失，而文件一直位于规范路径，哈希值与注册值一致，
# 已有两个月未改动。在每个含有案例 ``features/`` 目录的检出副本中，该目录都是
# 指向产物根目录内部的符号链接。因此，如果从临时工作树中运行审计，或者审计时
# 没有解析这个链接，用来计算哈希值的目录树就会与拟合时读取的目录树不同，
# 审计却会断言产物缺失。下文会解析并打印每个路径，
# 如果解析后的路径位于产物根目录之外，审计会报错并终止，
# 以免在错误的范围内悄然继续。
"""Report registered fits whose named feature artifact is not on disk.

A training identity carries ``computation.feature_artifacts.<role>.sha256``, the hash of
the artifact the fit read. Nothing else checks the file is still there, so a fit whose
input is gone resolves, reads as healthy, and is a record of a result rather than a
reproducible one.

**The scope this walks is printed, and that is not decoration.** An earlier run of an
uncommitted version of this audit reported ``crypto_perps_funding/financial`` as missing
for 144 fits while the file sat at the canonical path under its registered hash, untouched
for two months. A case study's ``features/`` is a symlink into
the artifacts root in every checkout that has one, so an audit run from a throwaway
worktree - or one that does not resolve the link - hashes a different tree than the fits
read and reports absence with full confidence. Every path below is resolved and printed,
and a resolved path outside the artifacts root is a hard error rather than a quiet
mis-scope.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from utils.paths import get_case_study_dir  # noqa: E402

CASE_STUDIES = (
    "cme_futures",
    "crypto_perps_funding",
    "etfs",
    "fx_pairs",
    "nasdaq100_microstructure",
    "sp500_equity_option_analytics",
    "sp500_options",
    "us_equities_panel",
    "us_firm_characteristics",
)
ARTIFACT_DIRS = ("features", "labels")


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def registered_artifacts(spec_json: str) -> list[tuple[str, str, int | None]]:
    # 中文说明
    # 从单份规格中提取 ``(role, sha256, size)``，兼容注册表中的两种数据结构。
    #
    # 一种是以角色为键的字典，另一种是由 ``{role, sha256}`` 组成的列表，其中的哈希值可能带有
    # ``sha256:`` 前缀。仅按哈希值匹配就能覆盖两种结构，但报告需要列出角色和大小才便于阅读，
    # 因此这里分别解析两种结构，而不用正则表达式抓取哈希值。
    """``(role, sha256, size)`` for one spec, across both shapes the registry holds.

    A dict keyed by role, and a list of ``{role, sha256}`` whose hashes may carry a
    ``sha256:`` prefix. Matching on the hash alone reaches both, but the role and size are
    what make a report readable, so both shapes are parsed rather than regex-scraped.
    """
    artifacts = json.loads(spec_json).get("computation", {}).get("feature_artifacts")
    out: list[tuple[str, str, int | None]] = []
    if isinstance(artifacts, dict):
        for role, entry in artifacts.items():
            if isinstance(entry, dict) and entry.get("sha256"):
                out.append((role, str(entry["sha256"]).removeprefix("sha256:"), entry.get("size")))
    elif isinstance(artifacts, list):
        for entry in artifacts:
            if isinstance(entry, dict) and entry.get("sha256"):
                out.append(
                    (
                        str(entry.get("role", "?")),
                        str(entry["sha256"]).removeprefix("sha256:"),
                        entry.get("size"),
                    )
                )
    return out


def walk(
    case_study: str, artifacts_root: Path | None
) -> tuple[dict[str, Path], list[str], list[str]]:
    # 中文说明
    # 解析案例的产物目录路径，然后为其中的每个 Parquet 文件计算哈希值。
    #
    # 第三个返回值列出不存在的目录。缺少一个目录就会影响整个结果的判断：
    # 这个目录本应提供的所有哈希值都会从 ``on_disk`` 中缺失，
    # 因此，凡是读取过其中产物的拟合记录，都会被计为引用了缺失产物。
    # 调用方必须知道目录是否存在，因为两种情况的含义截然相反，输出却完全相同。
    """Hash every parquet the case study's artifact directories hold, after resolving them.

    The third return is the directories that were not there. An absent one is not a small
    gap in an otherwise good answer: every hash it would have contributed is absent from
    ``on_disk``, so every fit that read it is counted as naming a missing artifact. The
    caller has to know, because the two readings are opposite and the output is identical.
    """
    case_dir = get_case_study_dir(case_study)
    on_disk: dict[str, Path] = {}
    scope: list[str] = []
    absent: list[str] = []
    for name in ARTIFACT_DIRS:
        declared = case_dir / name
        if not declared.exists():
            scope.append(f"    {name}/  ABSENT at {declared}")
            absent.append(f"{case_study}/{name} at {declared}")
            continue
        resolved = declared.resolve()
        scope.append(f"    {name}/  -> {resolved}")
        if artifacts_root is not None and artifacts_root not in resolved.parents:
            raise SystemExit(
                f"{case_study}/{name} resolves to {resolved}, which is not under "
                f"{artifacts_root}. Hashing it would compare the registry's fits against a "
                f"tree they never read. Run from a checkout whose artifact directories link "
                f"into the artifacts root, or pass --artifacts-root to name the tree you mean."
            )
        for parquet in sorted(resolved.rglob("*.parquet")):
            on_disk.setdefault(sha256_of(parquet), parquet)
    return on_disk, scope, absent


def default_artifacts_root(case_studies: tuple[str, ...]) -> Path | None:
    # 中文说明
    # 从第一个实际存在的产物目录确定这些目录真正所在的目录树。
    #
    # 必须从解析后的产物目录推导，绝不能从案例目录推导。在检出副本中，
    # 两者属于不同的目录树，因为 ``case_studies/<cs>/features`` 是一个
    # 指向产物根目录内部的符号链接，而在解析之前，它的上级路径位于仓库中。
    """The tree the artifact directories actually live in, taken from the first that exists.

    Derived from a RESOLVED artifact directory, never from the case-study directory: in a
    checkout those are two different trees, because ``case_studies/<cs>/features`` is a
    symlink into the artifacts root and its unresolved parent is the repository.
    """
    for case_study in case_studies:
        case_dir = get_case_study_dir(case_study)
        for name in ARTIFACT_DIRS:
            declared = case_dir / name
            if declared.exists():
                # <root>/<case study>/<features|labels>
                return declared.resolve().parents[1]
    return None


def audit(
    case_studies: tuple[str, ...], artifacts_root: Path | None
) -> tuple[int, list[str], list[str]]:
    # 中文说明
    # 返回引用缺失产物的拟合记录数、跳过的案例以及未能检查的目录。
    #
    # 第二和第三个返回值都很重要。如果审计只覆盖了部分范围，却打印出“0 条拟合记录引用了
    # 磁盘上不存在的产物”，就无法从输出上区分它与未发现问题的完整审计。只要检出副本中
    # 从未创建过由 Git 忽略的 ``run_log`` 符号链接，就找不到注册表。
    # 这在大多数工作树中都是常态，并非例外。
    #
    # 之所以需要第三个返回值，是因为仅靠第二个还不够。过去，如果受审计的案例中缺少某个*产物目录*，
    # 脚本只会在列出审计范围的输出中间打印一行 ABSENT，
    # 随后便将该案例的每一条拟合记录都算入总数，仿佛结果确凿无疑。
    # 2026-09-14 在一个检出副本中实测时，``us_equities_panel`` 有 ``run_log``，却没有
    # ``features/``。审计报告有 393 条拟合记录引用了缺失产物，退出码为 1，
    # 没有给出 PARTIAL 提示。然而 ``financial.parquet`` 就在磁盘上，大小恰好是 MISSING 行
    # 列出的 4,478,156,899 字节。现在，只要无法完整检查某个案例，整个案例就不计入统计，
    # 因为无法区分其中哪些产物确实缺失，哪些只是审计没有看到。
    """Returns the missing-fit count, the case studies skipped, and the directories unseen.

    The second and third are not details. A partial audit that prints "0 fits name an
    artifact that is not on disk" is indistinguishable from a clean one, and a checkout is
    missing a registry whenever its gitignored ``run_log`` symlink was never created -
    which is the normal state of most worktrees, not an exception.

    The third exists because the second was not enough. An absent *artifact directory*
    inside an audited case study used to print one ABSENT line in the middle of the scope
    block and then contribute every one of that case study's fits to a confident total.
    Measured 2026-09-14 on a checkout whose ``us_equities_panel`` had ``run_log`` but no
    ``features/``: the audit reported 393 fits naming missing artifacts and exited 1, with
    no PARTIAL, while ``financial.parquet`` sat on disk at exactly the 4,478,156,899 bytes
    the MISSING line quoted. A case study that could not be fully seen is now not counted
    at all, because there is no way to tell its real findings from its blind ones.
    """
    total_missing = 0
    unaudited: list[str] = []
    unseen: list[str] = []
    for case_study in case_studies:
        db = get_case_study_dir(case_study) / "run_log" / "registry.db"
        print(f"\n{case_study}")
        if not db.exists():
            # 显示文字：未审计：`{db}` 处没有注册表
            print(f"    NOT AUDITED: no registry at {db}")
            unaudited.append(case_study)
            continue
        on_disk, scope, absent = walk(case_study, artifacts_root)
        for line in scope:
            print(line)
        if absent:
            # 显示文字：未审计：缺少 `{len(absent)}` 个产物目录，因此这里的每条拟合记录都会被判为引用了缺失产物。此案例整体不计入统计。
            print(
                f"    NOT AUDITED: {len(absent)} artifact directory(ies) absent, so every "
                f"fit here would read as missing. Nothing from this case study is counted."
            )
            unseen.extend(absent)
            continue
        # 显示文字：已为 `{len(on_disk)}` 个不同的 Parquet 文件计算哈希值
        print(f"    {len(on_disk)} distinct parquet hashed")

        connection = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            rows = connection.execute("SELECT training_hash, spec_json FROM training_runs")
            missing: Counter[tuple[str, str, int | None]] = Counter()
            fits = 0
            for _, spec_json in rows:
                fits += 1
                for role, sha, size in registered_artifacts(spec_json):
                    if sha not in on_disk:
                        missing[(role, sha, size)] += 1
        finally:
            connection.close()

        if not missing:
            # 显示文字：共 `{fits}` 条拟合记录，引用的产物均存在
            print(f"    {fits} fits, every named artifact present")
            continue
        for (role, sha, size), count in sorted(missing.items(), key=lambda kv: -kv[1]):
            size_text = f"{size:,} bytes" if size else "size not recorded"
            # 显示文字：缺失  `{role:<14}` `{sha[:16]}`…  `{size_text}`  由 `{count}` 条拟合记录引用
            print(f"    MISSING  {role:<14} {sha[:16]}…  {size_text}  named by {count} fits")
            total_missing += count
    return total_missing, unaudited, unseen


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-study", action="append", choices=CASE_STUDIES)
    parser.add_argument(
        "--artifacts-root",
        type=Path,
        help=(
            "Tree every artifact directory must resolve under. Defaults to the parent of the "
            "first case study's resolved directory. Pass 'none' to disable the check, which "
            "is how you audit a deliberately isolated tree."
        ),
    )
    args = parser.parse_args()
    selected = tuple(args.case_study) if args.case_study else CASE_STUDIES

    if args.artifacts_root is not None and str(args.artifacts_root) == "none":
        artifacts_root = None
    elif args.artifacts_root is not None:
        artifacts_root = args.artifacts_root.resolve()
    else:
        artifacts_root = default_artifacts_root(selected)
        if artifacts_root is None:
            raise SystemExit(
                "no case study has a features/ or labels/ directory, so there is no tree to "
                "audit. Pass --artifacts-root to name one explicitly."
            )

    # 显示文字：产物根目录：`{(artifacts_root if artifacts_root else 'UNCHECKED')}`
    print(f"artifacts root: {artifacts_root if artifacts_root else 'UNCHECKED'}")
    total, unaudited, unseen = audit(selected, artifacts_root)
    if unaudited or unseen:
        # 此处刻意不打印总数。无论附加什么限定说明，这里打印的数字都会被当作最终结果，
        # 而审计范围不完整时，这个数字无法回答问题。
        # 显示文字：审计不完整：本次审计未覆盖整个目录树，因此不报告计数。
        print("\nPARTIAL: this audit did not see the whole tree, so it reports no count.")
        if unaudited:
            # 显示文字：有 `{len(unaudited)}` 个案例（共 `{len(selected)}` 个）没有注册表：`{', '.join(unaudited)}`
            print(
                f"  {len(unaudited)} of {len(selected)} case studies had no registry: "
                f"{', '.join(unaudited)}"
            )
        if unseen:
            # 显示文字：缺少 `{len(unseen)}` 个产物目录：
            print(f"  {len(unseen)} artifact directory(ies) absent:")
            for line in unseen:
                print(f"    {line}")
        # 显示文字：请在每个案例的产物目录都链接到产物根目录内部的检出副本中运行审计。
        print("  Run from a checkout where every case study links into the artifacts root.")
        return 2
    # 显示文字：`{total}` 条拟合记录引用了磁盘上不存在的产物
    print(f"\n{total} fits name an artifact that is not on disk")
    return 1 if total else 0


if __name__ == "__main__":
    raise SystemExit(main())
