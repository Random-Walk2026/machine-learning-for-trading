#!/usr/bin/env python3
# 中文说明
# 如果模块先加载 scikit-learn，再加载梯度提升库，检查就会失败。
#
#     python .github/scripts/check_openmp_import_order.py
#
# scikit-learn、LightGBM、XGBoost、CatBoost 和 torch 都自带 OpenMP
# 运行时。整个进程都会使用最先加载的那个。在 macOS ARM64 上，
# 如果读者先加载了 scikit-learn 的 `libomp`，再让 LightGBM 使用多个线程
# 拟合模型，`__kmp_suspend_initialize_thread` 内部就会发生段错误，
# 导致内核崩溃。没有 Python 异常回溯，内核就这样退出了。
# 一名学生为此花了大半天时间（见 R2P 的议题 #7 和 #10）。
# 这个问题在任何 Linux 运行器上都无法复现，因此 CI 没能发现它。
#
# 恢复正确的导入顺序很容易，但这个顺序也很容易再次被打乱。代码审查时看不出问题，
# 而编辑器的“整理导入”功能就可能打乱已经调好的顺序。
# 因此设置了这项检查。
#
# 判断两类库的导入顺序，都不能只看库名。`ml4t.diagnostic`
# 和 `shap` 会间接导入 scikit-learn，因此即使模块中只有一条语句
# `from ml4t.diagnostic.metrics import ...` 涉及 scikit-learn，也会有同样的
# 缺陷，而且从调用处看不出来。另一方面，`case_studies.utils.gbm` 和
# `case_studies.utils.model_analysis` 都会在模块级导入 lightgbm，
# 因此检查时，导入这两个模块中的任意一个都算作导入 lightgbm。最初的检查只识别
# `sklearn` 和 `lightgbm` 这两个名称，放过了十一个受影响的模块，其中包括
# `case_studies/utils/gbm.py`，每个案例研究都会在 GBM 阶段导入它。
# 见下文的 BLAS_OMP 和 GBM_VIA。
#
# 延迟导入也无济于事。等到函数内的 `import lightgbm` 执行时，
# 模块开头的代码早已加载了 scikit-learn。因此，即使模块级代码
# 没有用到 lightgbm 这个名称，也要在模块级导入它，
# 才能修复这个问题。
#
# 这项检查读取每个笔记本配套的 `.py` 文件，直接检查笔记本自身的源码，
# 无需解析 JSON。isort 会把 `import` 语句排在
# `from ... import` 语句之前，因此通常只需把两个导入块
# 合并成一个符合排序规范的导入块，无需添加 `# noqa`，
# 也无需手动设置一个会被自动格式化工具打乱的顺序。
"""Fail when a module loads scikit-learn before a gradient-boosting library.

    python .github/scripts/check_openmp_import_order.py

scikit-learn, LightGBM, XGBoost, CatBoost and torch each ship their own OpenMP
runtime. The first one loaded wins for the whole process. On macOS ARM64 a
reader who gets scikit-learn's `libomp` first, and then asks LightGBM to fit
with more than one thread, loses the kernel to a segfault inside
`__kmp_suspend_initialize_thread` - no Python traceback, just a dead kernel.
It cost a student the better part of a day (see R2P issues #7 and #10), and it
reproduces on no Linux runner, so nothing in CI saw it.

The ordering is easy to restore and just as easy to lose again: it is invisible
in review, and it is the kind of thing an editor's "organize imports" undoes.
Hence this gate.

Neither side of the comparison is spelled the way it reads. `ml4t.diagnostic`
and `shap` pull scikit-learn in transitively, so a module whose only
scikit-learn contact is `from ml4t.diagnostic.metrics import ...` has the same
defect and shows nothing at the call site; and `case_studies.utils.gbm` and
`case_studies.utils.model_analysis` import lightgbm at module scope, so they
stand in for it on the other side. The first version of this gate watched the
`sklearn` and `lightgbm` names alone and passed eleven affected modules, among
them `case_studies/utils/gbm.py`, which every case study's GBM stage imports.
See BLAS_OMP and GBM_VIA below.

A deferred import does not help either: a function-local `import lightgbm` runs
long after the module's own header has already brought scikit-learn up, which
is why the fix is a module-level import even where nothing at module scope uses
the name.

It reads the paired `.py` of every notebook, so a notebook is covered by its
own source rather than by parsing JSON. `import` statements sort ahead of
`from ... import` ones under isort, so the fix is usually to merge two import
blocks into one canonical block rather than to add a `# noqa` or a manual
ordering an autoformatter will fight.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

# 这些库自带 OpenMP 运行时，必须先初始化。
GBM = {"lightgbm", "xgboost", "catboost"}

# 这些仓库模块在模块级导入了上述某个库，因此在检查中，导入该模块就算作
# 导入相应的库。两者都是生产代码共用的辅助模块，每个案例研究都会在 GBM 阶段导入 `case_studies.utils.
# gbm`，因此即使笔记本中没有出现任何 GBM 库的名称，
# 也可能受到影响。这份列表应与两个模块中各自保留的
# 模块级 lightgbm 导入保持同步。这两处导入虽然未被直接使用，却正是为此而保留的，
# 并且都已标注为忽略 F401 警告。
GBM_VIA = ("case_studies.utils.gbm", "case_studies.utils.model_analysis")

# 这些导入会加载 scikit-learn 的 OpenMP 运行时，因此不能排在
# 最前面。`sklearn` 显然属于这一类，另外两个之所以列在这里，是因为它们
# import it transitively, which is invisible at the call site and is what the
# 这项检查的初版所遗漏的情况。这份列表来自实测。要重新验证，
# 可以在新启动的解释器中导入一个候选包，然后检查
# 是否加载了 OpenMP 运行时：
#
#     python -c "import <pkg>, re; \
# print([l for l in open('/proc/self/maps') if re.search(r'lib(omp|gomp|iomp5)', l)])"
#
# 这行代码列出当前进程已映射的 OpenMP 运行库。
#
# 用同样的方法检查了 `econml`、`optuna`、`scipy` 和 `statsmodels`，
# 它们在导入时都不会加载任何 OpenMP 运行时，因此有意将它们排除在列表之外。
BLAS_OMP = ("sklearn", "ml4t.diagnostic", "shap")

SKIP_PARTS = {".venv", ".git", ".ipynb_checkpoints", "_reference", "node_modules"}

# 这些文件也受影响，但修复它们还面临导入顺序以外的障碍。
#
# 每个条目都说明了一个调整导入顺序也无法消除的障碍：笔记本即使在
# 完整环境中也无法运行，或者是否重新运行本身就需要从内容角度决定，
# 不能作为修复导入顺序的附带步骤。仅仅想避免
# 重新运行并不构成障碍。如果某个条目只有这一个理由，
# 就应当直接修复相应的文件。
#
# 每次运行都会打印所有条目。如果某个条目对应的文件已不再违反导入顺序要求，
# 检查就会失败，以免问题被悄悄搁置在这份列表里。
#
# 发布时没有配套 `.py` 文件的笔记本副本不受上述限制：只需修改
# 导入代码单元即可修复崩溃问题，所有输出都保持原样。
#
# 修订于 2026-08-08。
KNOWN_BLOCKED = {
    "11_ml_pipeline/07_case_study_insights.py": (
        "does not execute at all today: it calls insight_chapter.plot_rolling_daily_ic with a "
        "selected_prediction_hashes= argument that function has never accepted (line 678, "
        "TypeError). Predates this gate; reads registries and fits nothing, so it cannot crash"
    ),
    "12_gradient_boosting/02_gbm_comparison.py": (
        "its narrative quotes the library timings and speedup ratios it prints, so re-executing "
        "it is a content decision and not a side effect of this fix; fits a GBM, so it can "
        "still crash"
    ),
    "12_gradient_boosting/12_case_study_insights.py": (
        "pins an approved etfs registry SHA-256 that the local registry no longer matches, "
        "so it cannot be executed here; reads registries and fits nothing, so it cannot crash"
    ),
}


def first_import_lines(path: Path) -> tuple[dict[str, int], dict[str, int]]:
    # 中文说明
    # 首次导入 GBM 库的语句行号，以及首次触发 scikit-learn 加载的导入语句行号。
    """Line of the first GBM import and of the first scikit-learn-loading import."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (SyntaxError, UnicodeDecodeError):
        return {}, {}

    gbm: dict[str, int] = {}
    omp: dict[str, int] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""]
        else:
            continue
        for name in names:
            if name.split(".")[0] in GBM:
                gbm.setdefault(name.split(".")[0], node.lineno)
            for pkg in GBM_VIA:
                if name == pkg or name.startswith(pkg + "."):
                    gbm.setdefault(pkg, node.lineno)
            for pkg in BLAS_OMP:
                if name == pkg or name.startswith(pkg + "."):
                    omp.setdefault(pkg, node.lineno)
    return gbm, omp


def main() -> int:
    offenders: list[tuple[str, str, int, str, int]] = []
    blocked: list[tuple[str, str, int, str, int]] = []
    checked = 0

    for path in sorted(REPO.rglob("*.py")):
        if any(part in SKIP_PARTS for part in path.parts):
            continue
        gbm, omp = first_import_lines(path)
        if not gbm or not omp:
            continue
        checked += 1
        first_gbm_pkg, first_gbm_line = min(gbm.items(), key=lambda kv: kv[1])
        first_omp_pkg, first_omp_line = min(omp.items(), key=lambda kv: kv[1])
        if first_omp_line >= first_gbm_line:
            continue
        rel = str(path.relative_to(REPO))
        row = (rel, first_omp_pkg, first_omp_line, first_gbm_pkg, first_gbm_line)
        (blocked if rel in KNOWN_BLOCKED else offenders).append(row)

    # 已列入清单的文件修复后应从清单中移除，
    # 否则过时的条目会让某些文件在不知不觉中脱离检查范围。
    still_bad = {row[0] for row in blocked}
    resolved = sorted(set(KNOWN_BLOCKED) - still_bad)

    if blocked:
        # 显示文字：以下文件的修复已知受阻，仅作报告，不导致检查失败：
        print("Known-blocked, reported but not failing:\n")
        for rel, omp_pkg, omp_line, gbm_pkg, gbm_line in blocked:
            print(f"  {rel}")
            # 显示文字：`{omp_pkg}` 位于第 `{omp_line}` 行，排在位于第 `{gbm_line}` 行的 `{gbm_pkg}` 之前
            print(f"    {omp_pkg} at line {omp_line}, before {gbm_pkg} at line {gbm_line}")
            print(f"    blocked: {KNOWN_BLOCKED[rel]}")
        print()

    if resolved:
        # 显示文字：以下文件列在 KNOWN_BLOCKED 中，但导入顺序已符合要求。
        # 请在本文件中删除对应条目，以更新导入顺序检查记录：
        print(
            "These are in KNOWN_BLOCKED but no longer offend. Fix the import order's\n"
            "record by deleting their entries in this file:\n"
            + "".join(f"  {rel}\n" for rel in resolved)
        )
        return 1

    if offenders:
        # 显示文字：OpenMP 导入顺序错误（会导致 macOS ARM64 上的内核崩溃）：
        print("OpenMP import order (macOS ARM64 kernel death):\n")
        for rel, omp_pkg, omp_line, gbm_pkg, gbm_line in offenders:
            print(f"  {rel}")
            # 显示文字：`{omp_pkg}` 在第 `{omp_line}` 行导入，早于 `{gbm_pkg}` 的导入（第 `{gbm_line}` 行）
            print(f"    {omp_pkg} imported at line {omp_line}, before {gbm_pkg} at line {gbm_line}")
        print(
            f"\n{len(offenders)} of {checked} module(s) that use both.\n"
            "Move the GBM import above the one named on the left. Merging the two import\n"
            "blocks into a single isort-canonical block is usually enough, because plain\n"
            "`import x` sorts ahead of `from x import y`; check with\n"
            "`ruff check --select I --diff <file>` that the order is stable.\n"
            "If the GBM is only used inside a function, add a module-level\n"
            "`import lightgbm  # noqa: F401` anyway - a deferred import runs too late."
        )
        return 1

    # 显示文字：OpenMP 导入顺序检查通过（`{checked}` 个模块同时导入了 GBM 库和 scikit-learn，其中 `{len(blocked)}` 个模块的修复已知受阻）。
    print(
        f"OpenMP import order ok ({checked} modules import both a GBM and scikit-learn"
        f"; {len(blocked)} known-blocked)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
