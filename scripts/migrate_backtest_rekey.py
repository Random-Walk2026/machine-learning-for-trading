#!/usr/bin/env python3
# 中文说明
# 检查注册表中的回测地址在重新分配键值前后分别指向什么。
#
# 以下三项检查均为只读操作::
#
#     scripts/migrate_backtest_rekey.py check --case-study nasdaq100_microstructure
#     scripts/migrate_backtest_rekey.py check --case-study nasdaq100_microstructure         --baseline /path/to/registry-before.db
#
# ``plan`` 对每一行进行分类，并逐一验证键值冲突涉及的记录能否合并，无法证实的就拒绝合并。``check`` 通过读取数据库模式
# 找出并报告存有回测地址的列，无需依赖预设清单。它还报告无法解析的引用，并从两个方向统计匹配情况，
# 检查每一行是否都有对应的产物目录，以及每个产物目录是否都有对应的行。
#
# 使用 ``--baseline`` 时，程序会与迁移前保存的注册表副本进行比较。
# 如果当时能解析的引用现在无法解析，程序就以非零状态码退出。检查是否通过取决于这项变化，
# 而非悬空引用的总数。按设计，正常的注册表也会有悬空引用，因为被取代的种群会保留旧成员列表
# 作为历史记录，而在参数扫描完成前就已发布的种群，其列表中会出现尚不存在的成员。
"""Check what a registry's backtest addresses reach, before and after a re-key.

Three questions, all read-only::

    scripts/migrate_backtest_rekey.py check --case-study nasdaq100_microstructure
    scripts/migrate_backtest_rekey.py check --case-study nasdaq100_microstructure \
        --baseline /path/to/registry-before.db

``plan`` classifies every row and proves or refuses every collision, and ``check`` reports the columns that hold a backtest address, found by reading the schema
rather than a list; the references that resolve to nothing; and whether every row has an
artifact directory and every artifact directory a row, counted in both directions.

With ``--baseline`` it compares against a copy of the registry taken before a migration and
exits non-zero when a reference that resolved then does not resolve now. That delta is the
gate, not an absolute count: a healthy registry dangles by design, because a superseded
population keeps its old member list as history and a population published before its sweep
finishes names members that do not exist yet.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from case_studies.utils.registry.backtest_rekey import (
    dangling_references,
    directory_bijection,
    hash_bearing_sites,
    open_readonly,
    plan_backtest_rekey,
    referential_regressions,
)
from utils.paths import get_case_study_dir


def _report(case_dir: Path, baseline: Path | None) -> int:
    registry = case_dir / "run_log" / "registry.db"
    if not registry.exists():
        print(f"{case_dir.name}: no registry.db")
        return 0

    with open_readonly(registry) as db:
        sites = hash_bearing_sites(db)
        dangling = dangling_references(db)

    print(f"=== {case_dir.name}")
    # 显示文字：存有回测地址的位置数：`{len(sites)}`
    print(f"  sites holding a backtest address: {len(sites)}")
    for site in sorted(sites, key=lambda s: (-s.total, s.table, s.column)):
        shape = "document" if site.is_document else "column"
        print(f"    {site.table}.{site.column:<22} {site.total:>8,}  {shape}")

    bijection = directory_bijection(case_dir)
    # 显示文字：行数 `{bijection.rows:,}`  目录数 `{bijection.directories:,}`
    print(f"  rows {bijection.rows:,}  directories {bijection.directories:,}")
    # 显示文字：无对应目录的行数     `{len(bijection.rows_without_directory):>8,}`
    print(f"    rows with no directory     {len(bijection.rows_without_directory):>8,}")
    # 显示文字：无对应行的目录数    `{len(bijection.directories_without_row):>8,}`
    print(f"    directories with no row    {len(bijection.directories_without_row):>8,}")

    if dangling:
        # 显示文字：悬空引用
        print("  dangling references")
        for (table, column), count in sorted(dangling.items(), key=lambda kv: -kv[1]):
            print(f"    {table}.{column:<22} {count:>8,}")
    else:
        # 显示文字：悬空引用：无
        print("  dangling references: none")

    failures = 0
    if not bijection.exact:
        # 显示文字：失败：注册表与产物目录树列出的地址不一致
        print("  FAIL: the registry and the artifact tree do not name the same addresses")
        failures += 1

    if baseline is not None:
        with open_readonly(baseline) as db:
            before = dangling_references(db)
        worse = referential_regressions(before, dangling)
        if worse:
            # 显示文字：失败：以下引用在基线中可以解析，现在无法解析
            print("  FAIL: references that resolved in the baseline and do not now")
            for (table, column), (was, now) in sorted(worse.items(), key=lambda kv: kv[0]):
                print(f"    {table}.{column:<22} {was:,} -> {now:,}")
            failures += 1
        else:
            # 显示文字：在基线中可以解析的引用现在仍全部可以解析
            print("  no reference that resolved in the baseline fails to resolve now")
    return failures


def _plan(case_dir: Path) -> int:
    # 中文说明
    # 报告重新分配键值会对单个注册表产生哪些影响。不写入任何数据。
    """Report what a re-key would do to one registry. Writes nothing."""
    registry = case_dir / "run_log" / "registry.db"
    if not registry.exists():
        # 创建工作树时如果未指定 `--case-study`，工作树中就没有 `run_log` 符号链接。
        # 缺少一个注册表时，仍须继续处理其余八个注册表。
        print(f"{case_dir.name}: no registry.db")
        return 0

    plan = plan_backtest_rekey(case_dir)
    verdict = "SKIP" if plan.skipped else "migrate"
    # 显示文字：`{plan.case_study:<32}` 行数 `{plan.rows:>7,}`  可达 `{plan.reachable:>7,}`  已移动 `{plan.moved:>6,}`  已占用 `{plan.occupied:>4}`  需重新分配键值 `{len(plan.mapping):>6,}`  `{verdict}`
    print(
        f"{plan.case_study:<32} rows {plan.rows:>7,}  reachable {plan.reachable:>7,}  "
        f"moved {plan.moved:>6,}  occupied {plan.occupied:>4}  re-keys {len(plan.mapping):>6,}"
        f"  {verdict}"
    )
    proved = sum(1 for merge in plan.merges if merge.proved)
    if plan.merges:
        # 显示文字：已证实可合并的键值冲突 `{proved}` 起，共 `{len(plan.merges)}` 起
        print(f"    collisions proved {proved} of {len(plan.merges)}")
    for reason in plan.refusals:
        print(f"    REFUSED  {reason}")
    return 1 if plan.skipped else 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check", help="report sites, dangling references and the bijection")
    check.add_argument("--case-study", action="append", default=[], help="repeatable")
    check.add_argument("--case-dir", type=Path, action="append", default=[])
    check.add_argument(
        "--baseline",
        type=Path,
        help="a copy of the registry taken before a migration; fails on any new dangle",
    )
    plan = sub.add_parser("plan", help="classify every row and prove every collision")
    plan.add_argument("--case-study", action="append", default=[], help="repeatable")
    plan.add_argument("--case-dir", type=Path, action="append", default=[])
    args = parser.parse_args()

    case_dirs = [get_case_study_dir(name) for name in args.case_study]
    case_dirs.extend(args.case_dir)
    if not case_dirs:
        parser.error("pass at least one --case-study or --case-dir")
    if args.command == "plan":
        sys.exit(1 if sum(_plan(Path(case_dir)) for case_dir in case_dirs) else 0)

    if args.baseline is not None and len(case_dirs) != 1:
        parser.error("--baseline compares one registry against one baseline")

    failures = sum(_report(Path(case_dir), args.baseline) for case_dir in case_dirs)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
