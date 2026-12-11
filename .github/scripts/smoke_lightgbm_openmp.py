#!/usr/bin/env python3
# 中文说明
# 实际加载模块后，按生产代码的真实导入路径进行一次多线程 LightGBM 拟合。
#
#     python .github/scripts/smoke_lightgbm_openmp.py
#
# `check_openmp_import_order.py` 只读取源码，因此检查是否有效，取决于它列出的哪些导入操作会加载 scikit-learn。本脚本直接走真实流程：先导入每个案例的 GBM 阶段都会导入的 `case_studies.utils.gbm`，该模块会带入 `ml4t.diagnostic`，进而加载 scikit-learn。随后，要求 LightGBM 使用多个线程拟合。这正是曾在 macOS ARM64 上导致读者的内核退出的执行顺序（R2P 问题 #7 和 #10）。
#
# 在 macOS ARM64 运行器上，这一缺陷复发会触发段错误，步骤直接失败却不给出解释。因此检查不依赖实际崩溃来判断：它记录哪一个自带 OpenMP 运行时的库最先导入，如果最先导入的是 scikit-learn，就给出清晰的失败消息。Linux 上同一个判断也成立，虽然那里的拟合本身能顺利结束。这也解释了为何持续集成显示成功时，读者仍可能遇到此类缺陷。
"""Fit a multithreaded LightGBM on the real import path, after a real module load.

    python .github/scripts/smoke_lightgbm_openmp.py

`check_openmp_import_order.py` reads source and is therefore only as good as its
list of imports that bring scikit-learn up. This runs the thing instead: it
imports `case_studies.utils.gbm`, which every case study's GBM stage imports and
which pulls in `ml4t.diagnostic` and so scikit-learn, and then asks LightGBM to
fit on more than one thread. That is the exact sequence that killed a reader's
kernel on macOS ARM64 (R2P issues #7 and #10).

On a macOS ARM64 runner a regression here is a segfault, which fails the step
with no explanation. So the check does not rely on the crash: it records which
OpenMP-owning library was imported first and fails with a readable message when
scikit-learn wins. That verdict is correct on Linux too, where the fit itself
would survive - which is the whole reason this class of defect reached a reader
with a green CI behind it.
"""

from __future__ import annotations

import importlib
import importlib.abc
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

OWNS_OPENMP = ("lightgbm", "xgboost", "catboost", "sklearn")

_order: list[str] = []


class _Recorder(importlib.abc.MetaPathFinder):
    # 中文说明
    # 记录各个自带 OpenMP 运行时的包首次导入的顺序。
    """Record the order in which OpenMP-owning packages are first imported."""

    def find_spec(self, fullname, path=None, target=None):  # noqa: D102, ANN001
        top = fullname.split(".")[0]
        if top in OWNS_OPENMP and top not in _order:
            _order.append(top)
        return None  # 仅观察导入过程，不接管导入操作


def main() -> int:
    sys.meta_path.insert(0, _Recorder())
    sys.path.insert(0, str(REPO))

    # 使用生产代码的真实导入路径。
    importlib.import_module("case_studies.utils.gbm")

    if not _order:
        # 显示文字：未导入任何自带 OpenMP 运行时的库，这项检查未触及待测行为
        print("no OpenMP-owning library was imported - the check is not exercising anything")
        return 1

    first = _order[0]
    if first == "sklearn":
        print(
            "scikit-learn's OpenMP runtime was initialized first "
            f"(import order: {_order}).\n"
            "On macOS ARM64 the next multithreaded LightGBM fit segfaults in\n"
            "__kmp_suspend_initialize_thread and takes the kernel with it. Import\n"
            "lightgbm above whatever brought scikit-learn up; run\n"
            ".github/scripts/check_openmp_import_order.py to find the file."
        )
        return 1

    # 这里刻意使用多线程，因为单线程执行不会触及会发生故障的线程挂起和恢复机制。
    import lightgbm as lgb
    import numpy as np

    rng = np.random.default_rng(0)
    X = rng.standard_normal((512, 8))
    y = rng.standard_normal(512)
    lgb.LGBMRegressor(n_estimators=20, n_jobs=4, verbose=-1).fit(X, y)

    # 显示文字：OpenMP 运行时正常：`{first}` 最先初始化（导入顺序为 `{_order}`），使用 4 个线程的 LightGBM 拟合已完成。
    print(
        f"OpenMP runtime ok: {first} initialized first (import order: {_order}); "
        "4-thread LightGBM fit completed."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
