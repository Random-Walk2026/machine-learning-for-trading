#!/usr/bin/env python3
# 中文说明
# 测试 ML4T 第 3 版的所有导入项。
#
# 验证各笔记本使用的每个第三方包能否导入。
# 按章节分组，以便在导入失败时直接定位受影响的内容。
#
# 用法：
#     python envs/test_all_imports.py              # 测试所有章节
#     python envs/test_all_imports.py --chapter 15 # 测试指定章节
#     python envs/test_all_imports.py --image py312   # 测试 py312 镜像专用包
#
# Docker 镜像内置命令：ml4t-test-imports
"""
Test all imports for ML4T 3rd Edition.

Verifies that every third-party package used by notebooks is importable.
Groups by chapter so failures map directly to affected content.

Usage:
    python envs/test_all_imports.py              # Test all chapters
    python envs/test_all_imports.py --chapter 15 # Test specific chapter
    python envs/test_all_imports.py --image py312   # Test py312-only packages

Baked into Docker images as: ml4t-test-imports
"""

import argparse
import importlib
import sys
from collections import defaultdict

# 包名 -> 导入名映射（仅列出两者不同的情况），包括两者仅大小写不同的情况。
# 导入时区分大小写，因此必须列出 `ipython`，
# 才能识别 `import IPython`。
IMPORT_MAP = {
    "ipython": "IPython",
    "beautifulsoup4": "bs4",
    "scikit-learn": "sklearn",
    "pyyaml": "yaml",
    "pytorch-lightning": "pytorch_lightning",
    "causal-learn": "causallearn",
    "pywavelets": "pywt",
    "riskfolio-lib": "riskfolio",
    "iex-parser": "iex_parser",
    "chronos-forecasting": "chronos",
    "granite-tsfm": "tsfm_public",
    "psycopg2-binary": "psycopg2",
    "ib-insync": "ib_async",
    "python-dotenv": "dotenv",
    "nest-asyncio": "nest_asyncio",
    "stable-baselines3": "stable_baselines3",
    "sentence-transformers": "sentence_transformers",
    "exchange-calendars": "exchange_calendars",
    "be-great": "be_great",
    "edgartools": "edgar",
    "pyportfolioopt": "pypfopt",
    "llama-index-core": "llama_index",
    "google-genai": "google",
    "alpaca-py": "alpaca",
    "ml4t-data": "ml4t",
    "python-okx": "okx",
}

# =========================================================================
# ML4T 镜像（Python 3.14）— 各章笔记本使用的包
# =========================================================================
# 根据各章 .py 文件中的实际导入项整理而成。
# 仅包含第三方包（不含标准库、utils/ 或 data/）。

CHAPTER_PACKAGES = {
    1: ["numpy", "polars", "pandas", "matplotlib", "seaborn", "sklearn", "scipy"],
    2: ["polars", "plotly", "ml4t.data", "numpy", "pandas", "scipy", "pyarrow"],
    3: [
        "polars",
        "plotly",
        "ml4t.data",
        "numba",
        "numpy",
        "pandas",
        "pyarrow",
        "scipy",
        "seaborn",
        "tqdm",
    ],
    4: ["polars", "plotly", "bs4", "edgar", "ml4t.data", "numpy"],
    5: [
        "polars",
        "plotly",
        "torch",
        "arch",
        "einops",
        "hmmlearn",
        "numpy",
        "opacus",
        "sklearn",
        "statsmodels",
        "torchdiffeq",
        "tqdm",
        "ml4t.data",
    ],
    6: [
        "polars",
        "plotly",
        "exchange_calendars",
        "ml4t.data",
        "numpy",
        "pandas",
        "sklearn",
        "yaml",
    ],
    7: ["polars", "plotly", "ml4t.data", "numpy", "pandas", "scipy", "sklearn"],
    8: ["polars", "plotly", "ml4t.data", "numpy", "scipy", "seaborn"],
    9: [
        "polars",
        "plotly",
        "arch",
        "arviz",
        "filterpy",
        "hmmlearn",
        "lightgbm",
        "ml4t.data",
        "numpy",
        "pandas",
        "pymc",
        "ruptures",
        "scipy",
        "sklearn",
        "statsforecast",
        "statsmodels",
    ],
    10: [
        "polars",
        "plotly",
        "evaluate",
        "numpy",
        "scipy",
        "seaborn",
        "sentence_transformers",
        "sklearn",
        "torch",
        "transformers",
    ],
    11: [
        "polars",
        "plotly",
        "joblib",
        "ml4t.data",
        "numpy",
        "optuna",
        "pandas",
        "scipy",
        "shap",
        "sklearn",
        "statsmodels",
    ],
    12: [
        "polars",
        "plotly",
        "catboost",
        "lightgbm",
        "numpy",
        "optuna",
        "scipy",
        "shap",
        "sklearn",
        "torch",
        "transformers",
        "xgboost",
    ],
    13: ["polars", "plotly", "numpy", "pandas", "scipy", "seaborn", "sklearn", "torch"],
    14: ["polars", "plotly", "numpy", "pandas", "scipy", "seaborn", "shap", "sklearn", "torch"],
    15: [
        "polars",
        "plotly",
        "lightgbm",
        "ml4t.data",
        "networkx",
        "numpy",
        "pandas",
        "scipy",
        "sklearn",
        "statsmodels",
    ],
    16: [
        "polars",
        "plotly",
        "ml4t.data",
        "ml4t.backtest",
        "numpy",
        "pandas",
        "scipy",
        "seaborn",
        "yaml",
    ],
    17: [
        "polars",
        "plotly",
        "cvxpy",
        "ml4t.data",
        "numpy",
        "pandas",
        "pypfopt",
        "riskfolio",
        "scipy",
        "skfolio",
        "sklearn",
        "sympy",
        "torch",
    ],
    18: ["polars", "plotly", "ml4t.data", "numpy", "pandas", "seaborn", "sklearn", "yaml"],
    19: [
        "polars",
        "plotly",
        "arch",
        "lightgbm",
        "ml4t.data",
        "numpy",
        "pandas",
        "scipy",
        "shap",
        "sklearn",
        "statsmodels",
        "torch",
    ],
    20: ["polars", "numpy", "seaborn", "yaml"],
    21: [
        "polars",
        "plotly",
        "gymnasium",
        "numpy",
        "pandas",
        "pfhedge",
        "sklearn",
        "stable_baselines3",
        "torch",
    ],
    22: ["polars", "plotly", "numpy", "torch", "transformers"],
    23: ["polars", "plotly", "neo4j", "networkx", "numpy", "scipy", "torch"],
    24: ["polars", "plotly", "numpy", "torch"],
    25: ["polars", "plotly", "ib_async", "ml4t.data", "nest_asyncio", "numpy", "pandas"],
    26: ["polars", "plotly", "feast", "ml4t.data", "numpy", "pandas", "scipy", "seaborn", "yaml"],
}

# =========================================================================
# Py312 镜像（Python 3.12）— ml4t 镜像未包含的包
# =========================================================================
PY312_PACKAGES = {
    5: ["signatory"],
    9: ["esig"],
    10: ["gensim"],
    15: ["causalimpact"],  # pip 发行包名为 tfcausalimpact，模块以 `causalimpact` 导入
    # 此处未列出第 21 章，因为 pfhedge 是主要依赖项，且可在 Python 3.14 上运行，
    # 因此它属于 ml4t 镜像，不属于 py312 镜像专用包。
}

# 所有 py312 镜像专用包的名称（用于在 ml4t 镜像中识别应跳过的包）
PY312_ONLY = {"esig", "gensim", "signatory", "causalimpact"}

# =========================================================================
# 基准测试镜像 — 数据库客户端
# =========================================================================
BENCHMARK_PACKAGES = {
    2: ["duckdb", "tables", "clickhouse_connect", "psycopg2", "influxdb_client"],
}

# =========================================================================
# 案例研究基础设施 — 流水线笔记本使用的 utils 模块
# =========================================================================
REPO_UTILS = [
    "utils.config",
    "utils.paths",
    "utils.style",
    "utils.modeling",
]

CASE_STUDY_UTILS = [
    "case_studies.utils.analytics",
    "case_studies.utils.backtest_explorer",
    "case_studies.utils.backtest_loaders",
    "case_studies.utils.backtest_presets",
    "case_studies.utils.backtest_runner",
    "case_studies.utils.causal",
    "case_studies.utils.deep_learning",
    "case_studies.utils.factor_attribution",
    "case_studies.utils.gbm",
    "case_studies.utils.latent_factors",
    "case_studies.utils.model_analysis",
    "case_studies.utils.notebook_contracts",
    "case_studies.utils.sequence_dataset",
    "case_studies.utils.signals",
    "case_studies.utils.strategy_analysis",
    "case_studies.utils.sweep_config",
    "case_studies.utils.tabular_dl",
]

# ML4T 库的导入项
ML4T_LIBRARIES = {
    "ml4t.data": "Data acquisition and loaders",
    "ml4t.diagnostic": "Statistical validation and metrics",
    "ml4t.engineer": "Feature engineering",
    "ml4t.backtest": "Backtesting engine",
    "ml4t.live": "Live trading",
}

# 已知的高风险包（以往安装时出现过问题）
HIGH_RISK = {
    "pymc",
    "arviz",
    "darts",
    "sktime",
    "vectorbt",
    "riskfolio",
    "skfolio",
    "chronos",
    "tabpfn",
    "cvxpy",
    "gymnasium",
    "stable_baselines3",
    "feast",
    "sentence_transformers",
}


def get_import_name(package: str) -> str:
    # 中文说明
    # 将包名转换为导入名。
    """Convert package name to import name."""
    return IMPORT_MAP.get(package, package.replace("-", "_"))


def test_import(package: str) -> tuple[bool, str]:
    # 中文说明
    # 尝试导入一个包，返回 (success, error_message)。
    """Try to import a package, return (success, error_message)."""
    import_name = get_import_name(package)
    try:
        importlib.import_module(import_name)
        return True, ""
    except ImportError as e:
        return False, f"ImportError: {e}"
    except (FileNotFoundError, NotADirectoryError):
        # 已找到模块，但需要数据目录 — 计为通过
        return True, ""
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def test_chapter(chapter: int, packages_map: dict) -> dict:
    # 中文说明
    # 测试指定章节的所有导入项。
    """Test all imports for a chapter."""
    packages = packages_map.get(chapter, [])
    results = {"passed": [], "failed": [], "py312": [], "high_risk_failed": []}

    for pkg in packages:
        if pkg in PY312_ONLY:
            success, error = test_import(pkg)
            if success:
                results["passed"].append(pkg)
            else:
                results["py312"].append(pkg)
            continue

        success, error = test_import(pkg)
        if success:
            results["passed"].append(pkg)
        else:
            results["failed"].append((pkg, error))
            if pkg in HIGH_RISK:
                results["high_risk_failed"].append(pkg)

    return results


def test_modules(modules: list[str], label: str) -> tuple[int, int]:
    # 中文说明
    # 逐一测试列表中的模块能否导入。返回成功和失败的数量 (ok, fail)。
    """Test a list of module imports. Returns (ok, fail) counts."""
    print(f"\n{'-' * 60}")
    print(label)
    print("-" * 60)
    ok = fail = 0
    for module in modules:
        try:
            importlib.import_module(module)
            print(f"  ✅ {module}")
            ok += 1
        except (FileNotFoundError, NotADirectoryError) as e:
            msg = str(e).split("\n")[0][:50]
            # 显示文字：⚠️  `{module}`：`{msg}`（通过 — 需要数据）
            print(f"  ⚠️  {module}: {msg} (OK — needs data)")
            ok += 1
        except Exception as e:
            print(f"  ❌ {module}: {e}")
            fail += 1
    return ok, fail


def _run_scan_mode(image: str, verbose: bool) -> int:
    # 中文说明
    # 运行基于抽象语法树（AST）的扫描器，导入归入 ``image`` 镜像的每个包。
    #
    # 与使用手动维护的 CHAPTER_PACKAGES 的方式不同，此模式每次运行时
    # 都会重新扫描依赖项，因此能自动识别任何章节或案例研究中
    # 新增的导入项。建议读者使用此模式
    # 在 Docker 容器中进行自检。
    """Run the AST-based scanner and import every package classified for ``image``.

    Unlike the hand-maintained CHAPTER_PACKAGES path, this mode re-discovers
    the dependency set on each invocation, so new imports added to any
    chapter or case study are picked up automatically. Recommended as
    readers' self-test inside a Docker container.
    """
    from envs.scan_imports import classify, scan_repo, try_import

    imports = scan_repo()
    groups = classify(imports)
    expected = sorted(groups.get(image, set()))

    print("=" * 60)
    # 显示文字：ML4T 导入扫描 — `{image}` 镜像（自动识别导入项）
    print(f"ML4T Import Scan — {image} image (auto-discovered)")
    print("=" * 60)
    print(f"Python: {sys.version}")
    # 显示文字：已在整个仓库中扫描到 `{len(imports)}` 个外部导入项
    print(f"Scanned {len(imports)} external imports across the repo")
    # 显示文字：有 `{len(expected)}` 个导入项归入 `{image!r}` 镜像
    print(f"{len(expected)} classified for the {image!r} image")
    print()

    failures = []
    for pkg in expected:
        ok, err = try_import(pkg)
        if ok:
            if verbose:
                print(f"  ✅ {pkg}")
        else:
            print(f"  ❌ {pkg}: {err[:100]}")
            failures.append((pkg, err))

    print()
    if failures:
        # 显示文字：❌ 在 `{image!r}` 中，`{len(expected)}` 个预期导入项中有 `{len(failures)}` 个导入失败
        print(f"❌ {len(failures)} of {len(expected)} expected imports failed in {image!r}")
        return 1
    # 显示文字：✅ 全部 `{len(expected)}` 个导入项均已在 `{image!r}` 中成功导入
    print(f"✅ All {len(expected)} imports succeeded in {image!r}")
    return 0


def main():
    parser = argparse.ArgumentParser(description="Test ML4T imports")
    parser.add_argument("--chapter", type=int, help="Test specific chapter only")
    parser.add_argument(
        "--image",
        choices=["ml4t", "py312", "benchmark", "rapids", "optional"],
        default="ml4t",
        help="Which Docker image packages to test",
    )
    parser.add_argument(
        "--scan",
        action="store_true",
        help=(
            "Use AST-based scanner (envs/scan_imports.py) to auto-discover "
            "imports from source code instead of the hand-maintained CHAPTER_PACKAGES. "
            "Recommended for reader self-test — catches new deps automatically."
        ),
    )
    parser.add_argument("--verbose", "-v", action="store_true", help="Show all results")
    args = parser.parse_args()

    if args.scan:
        # 确保 sys.path 包含项目根目录，以便 `from envs.scan_imports` 正常工作。
        # 无论是通过 `python envs/test_all_imports.py` 调用，
        # 还是通过 Docker 入口点包装脚本调用，这种方式都能正常工作。
        from pathlib import Path

        project_root = str(Path(__file__).resolve().parent.parent)
        if project_root not in sys.path:
            sys.path.insert(0, project_root)
        return _run_scan_mode(args.image, args.verbose)

    # 根据镜像选择包映射表
    if args.image == "py312":
        packages_map = PY312_PACKAGES
    elif args.image == "benchmark":
        packages_map = BENCHMARK_PACKAGES
    elif args.image == "ml4t":
        packages_map = CHAPTER_PACKAGES
    else:
        parser.error(
            f"--image {args.image} has no hand-maintained package map; "
            f"use --scan to auto-discover imports for that image."
        )

    print("=" * 60)
    # 显示文字：ML4T 导入测试 — `{args.image}` 镜像
    print(f"ML4T Import Test — {args.image} image")
    print("=" * 60)
    print(f"Python: {sys.version}")
    print()

    chapters = [args.chapter] if args.chapter else sorted(packages_map.keys())

    all_passed = set()
    all_failed = defaultdict(list)
    all_py312 = set()
    chapter_status = {}

    for ch in chapters:
        results = test_chapter(ch, packages_map)
        all_passed.update(results["passed"])
        all_py312.update(results["py312"])
        for pkg, err in results["failed"]:
            all_failed[pkg].append((ch, err))

        total = len(results["passed"]) + len(results["failed"]) + len(results["py312"])
        passed = len(results["passed"]) + len(results["py312"])
        status = "✅" if not results["failed"] else "⚠️" if results["passed"] else "❌"
        chapter_status[ch] = (status, passed, total, results["high_risk_failed"])

        if args.verbose or results["failed"]:
            # 显示文字：第 `{ch}` 章：`{status}`（`{passed}`/`{total}` 个包通过）
            print(f"\nChapter {ch}: {status} ({passed}/{total} packages)")
            if results["py312"]:
                for pkg in results["py312"]:
                    # 显示文字：ℹ️  `{pkg}`：仅适用于 py312 镜像（ml4t-py312）
                    print(f"  ℹ️  {pkg}: py312 image only (ml4t-py312)")
            if results["failed"]:
                for pkg, err in results["failed"]:
                    risk = " [HIGH RISK]" if pkg in HIGH_RISK else ""
                    print(f"  ❌ {pkg}{risk}: {err[:80]}")

    # ML4T 库（每次都测试）
    ml4t_ok, ml4t_fail = test_modules(list(ML4T_LIBRARIES.keys()), "ML4T Libraries")

    # 基础设施模块（仅测试 ml4t 镜像）
    utils_ok = utils_fail = 0
    if args.image == "ml4t":
        u_ok, u_fail = test_modules(REPO_UTILS, "Repository Utils")
        cs_ok, cs_fail = test_modules(CASE_STUDY_UTILS, "Case Study Utils")
        utils_ok = u_ok + cs_ok
        utils_fail = u_fail + cs_fail

    # 测试汇总
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    # 显示文字：各章测试状态：
    print("\nChapter Status:")
    for ch, (status, passed, total, hr_failed) in sorted(chapter_status.items()):
        hr_note = f" (high-risk: {', '.join(hr_failed)})" if hr_failed else ""
        print(f"  Ch{ch:02d}: {status} {passed}/{total}{hr_note}")

    n_tested = len(all_passed) + len(all_failed) + len(all_py312)
    n_ok = len(all_passed) + len(all_py312)
    # 显示文字：包：`{n_ok}`/`{n_tested}` 个通过
    print(f"\nPackages: {n_ok}/{n_tested} OK")
    if all_py312:
        # 显示文字：Py312 镜像：`{', '.join(sorted(all_py312))}`（使用 ml4t-py312）
        print(f"  Py312 image: {', '.join(sorted(all_py312))} (use ml4t-py312)")
    print(f"ML4T libraries: {ml4t_ok}/{ml4t_ok + ml4t_fail}")
    if args.image == "ml4t":
        # 显示文字：基础设施模块：`{utils_ok}`/`{utils_ok + utils_fail}`
        print(f"Infrastructure modules: {utils_ok}/{utils_ok + utils_fail}")

    if all_failed:
        # 显示文字：导入失败的包：
        print("\nFailed packages:")
        for pkg in sorted(all_failed.keys()):
            chapters_affected = [ch for ch, _ in all_failed[pkg]]
            risk = " [HIGH RISK]" if pkg in HIGH_RISK else ""
            print(f"  {pkg}{risk}: Ch {', '.join(map(str, chapters_affected))}")

        high_risk_failed = [p for p in all_failed if p in HIGH_RISK]
        if high_risk_failed:
            # 显示文字：⚠️  导入失败的高风险包：`{', '.join(sorted(high_risk_failed))}`
            print(f"\n⚠️  High-risk failures: {', '.join(sorted(high_risk_failed))}")
    else:
        # 显示文字：✅ 所有导入项均已成功导入！
        print("\n✅ All imports successful!")

    return 1 if all_failed else 0


if __name__ == "__main__":
    sys.exit(main())
