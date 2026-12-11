#!/usr/bin/env python3
# 中文说明
# 为需要在运行前读取案例研究注册表的脚本确定注册表的位置。
#
# 两个运行前检查脚本都需要这个位置，之前也都以同样的方式找错了地方，因此用一个函数统一确定位置。
#
# **这个函数要修复的缺陷。** `scripts/check_supersedes_literals.py` 和 `scripts/check_input_artifact_vintage.py` 原先都默认使用硬编码路径 `~/ml4t/artifacts/case_studies`。制品一直存放在这个目录中，直到 2026-09-24 整合存储时，所有注册表都迁到了 `~/Dropbox/ml4t/case-studies/<cs>/`，原目录也随之删除。此后，两个脚本都没有报错。注册表缺失是正常情况：Git 会忽略 `run_log/`，所以读者克隆的仓库里没有注册表。两个脚本遇到这种情况都会报告注册表缺失，然后以状态码零退出。替代关系检查脚本对全部九个案例研究都输出了 `no registry on disk`，最后以 `0 live generation(s) declared
# nowhere` 结束检查。制品版本检查脚本则输出了 `0 artifact/label pair(s)`。整整三周，每次运行都由这两项检查看关，却没有检查到任何数据。
#
# 2026-10-19，这个缺陷造成了实际损失：`us_equities_panel/08_tabular_dl` 花了 13 h 49 m 完成了 48 个折次的拟合，却在冻结阶段被拒绝，报错为 `a changed candidate set named
# 'us-equities-fwd-ret-1d-tabular-dl-v1' must explicitly supersedes f30d95e1fe5d`。将替代关系检查脚本指向实际存储目录后，它会列出这条谱系及其对应的诊断谱系，并输出用于声明这两条谱系的启动参数。
#
# **因此，根目录要从实际存在的注册表推导，绝不预先指定。** `--case-study` 工作树通过符号链接将 `case_studies/<cs>/run_log` 指向工作树之外的规范存储位置，因此笔记本打开的目录与源码旁的目录分属两棵目录树。无论存储目录迁到哪里，只要解析其中一个链接，再从目标目录向上两级，就能找到存储目录。硬编码路径做不到这一点。普通检出的仓库可能有一个实际的 `run_log` 目录，也可能没有。两种情况下都返回 `<repo>/case_studies`，因为注册表若存在，就应位于这棵目录树中。
#
# `scripts/artifact_audit.py` 对 `features`/`labels` 使用相同的推导方法来定位制品目录树，而非注册表目录树，并有自己的测试。这段逻辑有意保留在原处，因为它解决的是另一个问题：在本函数会返回一个供报告使用的路径时，它会返回 `None`。
"""Where the case-study registries are, for a script that has to read them before a run.

One function, because two pre-run checkers need the same answer and both had it wrong in the
same way.

**The defect this exists to end.** `scripts/check_supersedes_literals.py` and
`scripts/check_input_artifact_vintage.py` each defaulted to a hardcoded
`~/ml4t/artifacts/case_studies`. That path was the artifact store until the 2026-09-24 storage
consolidation moved every registry to `~/Dropbox/ml4t/case-studies/<cs>/` and deleted it. Neither
script failed afterwards: a missing registry is a legitimate state - a reader's clone has none,
because `run_log/` is gitignored - so both report it and exit zero. The supersedes checker printed
`no registry on disk` for all nine case studies and signed off with `0 live generation(s) declared
nowhere`, and the vintage checker printed `0 artifact/label pair(s)`. Three weeks of runs were
gated by two checks that could not see anything.

What it cost, on 2026-10-19: `us_equities_panel/08_tabular_dl` fitted 48 folds over 13 h 49 m and
was then refused at the freeze, `a changed candidate set named
'us-equities-fwd-ret-1d-tabular-dl-v1' must explicitly supersedes f30d95e1fe5d`. Pointed at the
store, the supersedes checker names that lineage and its diagnostics twin, and prints the launch
parameter that declares them.

**So the root is derived from a registry that exists, never chosen in advance.** A
`--case-study` worktree symlinks `case_studies/<cs>/run_log` out to the canonical store, so the
directory a notebook opens and the directory beside the source are two different trees. Resolving
one of those links and taking its grandparent names the store wherever it has been moved to, which
is the property the hardcoded path did not have. A plain checkout has a real `run_log` or none;
both answer `<repo>/case_studies`, where its registries would be.

`scripts/artifact_audit.py` carries the same derivation over `features`/`labels` for the artifact
tree rather than the registry, with its own test. It is deliberately left where it is: it answers a
different question and returns `None` where this returns a path to report against.
"""

from __future__ import annotations

from pathlib import Path


def registry_store_root(repo_root: Path) -> Path:
    # 中文说明
    # 通过当前检出的仓库解析出包含 `<case study>/run_log/registry.db` 的目录树。
    """The tree holding `<case study>/run_log/registry.db`, resolved through the checkout."""
    case_studies = repo_root / "case_studies"
    linked = next(iter(sorted(case_studies.glob("*/run_log"))), None)
    # <root>/<case study>/run_log
    return linked.resolve().parents[1] if linked is not None else case_studies
