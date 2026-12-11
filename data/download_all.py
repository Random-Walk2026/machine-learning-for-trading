#!/usr/bin/env python3
# 中文说明
# 下载所有 ML4T 数据集。
#
# 用法：
#     python download_all.py           # 下载核心数据集（免费）
#     python download_all.py --all     # 下载所有数据集（含付费数据集）
#     python download_all.py --update  # 将所有数据集更新至今
#     python download_all.py --estimate-only  # 显示预估费用
#
# 数据集：
#   免费（无需 API 密钥）：
#     - ETF 标的池（Yahoo Finance）- 案例研究的主要数据
#     - 加密货币溢价指数（Binance Public）- 案例研究的主要数据
#     - 外汇货币对（Yahoo Finance）
#     - Fama-French 因子（Ken French 数据库）
#     - AQR 因子（AQR Research）
#
#   免费（需要免费 API 密钥）：
#     - 美国国债收益率（FRED）
#     - 美国股票（NASDAQ Data Link）- 已冻结，数据截至 2018 年
#     - Yahoo 标普 500 数据（用于演示幸存者偏差）
#
#   付费：
#     - CME 期货（Databento - 提供 $125 免费额度）
#     - NASDAQ ITCH（下载量为 5-6 GB）
#
# 更新模式：
#     --update 选项将所有可更新的数据集从配置的
#     截止日期（如 2025-12-31）延伸至今。在 2026+ 年使用此选项，
#     即可为策略获取最新数据。
#
#     可更新：ETF、加密货币、宏观经济、外汇、FF 因子、AQR 因子
#     已冻结：美国股票（截至 2018 年）、AlgoSeek（经授权的数据快照）
"""
Download all ML4T datasets.

Usage:
    python download_all.py           # Download core datasets (free)
    python download_all.py --all     # Download everything (incl. paid)
    python download_all.py --update  # Update all datasets to present
    python download_all.py --estimate-only  # Show cost estimates

Datasets:
  FREE (no API key):
    - ETF Universe (Yahoo Finance) - Case study primary
    - Crypto Premium Index (Binance Public) - Case study primary
    - FX Pairs (Yahoo Finance)
    - Fama-French Factors (Ken French Library)
    - AQR Factors (AQR Research)

  FREE (requires free API key):
    - Treasury Yields (FRED)
    - US Equities (NASDAQ Data Link) - FROZEN, ends 2018
    - Yahoo S&P 500 (for survivorship bias demo)

  PAID:
    - CME Futures (Databento - $125 free credit)
    - NASDAQ ITCH (5-6 GB download)

Update Mode:
    The --update flag extends all updateable datasets from their configured
    end date (e.g., 2025-12-31) to the present. Use this in 2026+ to get
    the latest data for strategies.

    Updateable: ETFs, Crypto, Macro, FX, FF Factors, AQR Factors
    Frozen: US Equities (ends 2018), AlgoSeek (licensed snapshots)
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from utils.downloading import load_dotenv, resolve_data_dir

# 脚本名到路径的映射（新目录结构）
DOWNLOAD_SCRIPTS = {
    # 按资产类别划分的市场数据
    "etfs.py": "etfs/market/download.py",
    "crypto.py": "crypto/market/download.py",
    "cme_futures.py": "futures/market/download.py",
    "fx_pairs.py": "fx/market/download.py",
    "us_equities.py": "equities/market/us_equities/download.py",
    "mbo_data.py": "equities/market/microstructure/mbo_download.py",
    "nasdaq_itch.py": "equities/market/microstructure/nasdaq_itch_download.py",
    "iex_hist.py": "equities/market/microstructure/iex_download.py",
    # 持仓数据
    "cot.py": "futures/positioning/cot_download.py",
    "institutional_13f.py": "equities/positioning/13f_download.py",
    "sec_form4.py": "equities/positioning/form4_download.py",
    # 基本面数据（SEC 申报文件 + XBRL）
    "sec_filings.py": "equities/fundamentals/filings_download.py",
    "sec_xbrl.py": "equities/fundamentals/xbrl_download.py",
    # 单独打包的数据集
    "firm_characteristics.py": "equities/firm_characteristics/download.py",
    # 跨资产宏观数据 / 因子
    "macro.py": "macro/download.py",
    "ff_factors.py": "factors/ff_download.py",
    "aqr_factors.py": "factors/aqr_download.py",
    # 预测市场
    "prediction_markets.py": "prediction_markets/download.py",
    # 另类数据（跨资产第三方数据）
    "fnspid.py": "alternative/news/fnspid_download.py",
    "bloomberg_news.py": "alternative/news/bloomberg_download.py",
    "onchain.py": "crypto/onchain/download.py",
}


def run_download_script(script_name: str, extra_args: list | None = None) -> bool:
    # 中文说明
    # 运行相应数据集目录中的下载脚本。
    """Run a download script from the appropriate dataset directory."""
    # 将旧脚本名映射到新路径
    relative_path = DOWNLOAD_SCRIPTS.get(script_name, script_name)
    script_path = Path(__file__).parent / relative_path
    if not script_path.exists():
        # 显示文字：未找到脚本：`{script_path}`
        print(f"  Script not found: {script_path}")
        return False

    cmd = [sys.executable, str(script_path)]
    if extra_args:
        cmd.extend(extra_args)

    result = subprocess.run(cmd, cwd=str(Path(__file__).parent))
    return result.returncode == 0


def download_etfs(data_path: Path, force: bool = False):
    # 中文说明
    # 从 Yahoo Finance 下载 ETF 数据（免费）。
    """Download ETF data from Yahoo Finance (free)."""
    print("\n" + "=" * 60)
    # 显示文字：ETF 标的池（免费 - Yahoo Finance）
    print("ETF UNIVERSE (Free - Yahoo Finance)")
    print("=" * 60)

    extra_args = ["--data-path", str(data_path)]
    if force:
        extra_args.append("--force")
    return run_download_script("etfs.py", extra_args)


def download_crypto(data_path: Path, force: bool = False):
    # 中文说明
    # 从 Binance Public 下载加密货币永续合约和溢价指数数据（免费）。
    """Download crypto perpetuals and premium index from Binance Public (free)."""
    print("\n" + "=" * 60)
    # 显示文字：加密货币永续合约 + 溢价指数（免费 - Binance Public）
    print("CRYPTO PERPS + PREMIUM (Free - Binance Public)")
    print("=" * 60)

    extra_args = ["--data-path", str(data_path)]
    if force:
        extra_args.append("--force")
    return run_download_script("crypto.py", extra_args)


def download_macro(data_path: Path, _force: bool = False):
    # 中文说明
    # 从 FRED 下载宏观经济指标。
    """Download macro indicators from FRED."""
    print("\n" + "=" * 60)
    # 显示文字：宏观经济指标（FRED - 需要免费 API 密钥）
    print("MACRO INDICATORS (FRED - requires free API key)")
    print("=" * 60)

    return run_download_script("macro.py", ["--data-path", str(data_path)])


def download_fx(data_path: Path):
    # 中文说明
    # 从 OANDA 下载外汇数据。
    """Download FX data from OANDA."""
    print("\n" + "=" * 60)
    # 显示文字：外汇货币对（OANDA - 需要免费 API 密钥）
    print("FX PAIRS (OANDA - requires free API key)")
    print("=" * 60)

    return run_download_script("fx_pairs.py", ["--data-path", str(data_path)])


def download_ff_factors(data_path: Path):
    # 中文说明
    # 下载 Fama-French 因子（免费，无需 API 密钥）。
    """Download Fama-French factors (free, no API key)."""
    print("\n" + "=" * 60)
    # 显示文字：Fama-French 因子（免费 - Ken French 数据库）
    print("FAMA-FRENCH FACTORS (Free - Ken French Library)")
    print("=" * 60)

    return run_download_script("ff_factors.py", ["--data-path", str(data_path)])


def download_aqr_factors(data_path: Path):
    # 中文说明
    # 下载 AQR 因子（免费，无需 API 密钥）。
    """Download AQR factors (free, no API key)."""
    print("\n" + "=" * 60)
    # 显示文字：AQR 因子（免费 - AQR Research）
    print("AQR FACTORS (Free - AQR Research)")
    print("=" * 60)

    return run_download_script("aqr_factors.py", ["--data-path", str(data_path)])


def download_firm_characteristics(data_path: Path):
    # 中文说明
    # 下载 Chen-Pelger-Zhu 公司特征数据（免费学术数据集）。
    #
    # 运行一次下载脚本，即可下载 Google Drive 上约 ~1.5 GB 的文件夹，并将
    # RetChar.csv 转换为 Parquet 格式（无需单独运行 --convert）。
    """Download Chen-Pelger-Zhu firm characteristics (free academic dataset).

    The download script fetches the ~1.5 GB Google Drive folder and converts
    RetChar.csv to parquet in one step (no separate --convert pass needed).
    """
    print("\n" + "=" * 60)
    # 显示文字：公司特征（免费 - Chen-Pelger-Zhu 学术数据集）
    print("FIRM CHARACTERISTICS (Free - Chen-Pelger-Zhu academic dataset)")
    print("=" * 60)
    # 显示文字：最大的免费数据集：下载量为 ~1.5 GB（RetChar.csv 的大小为 ~1.1 GB）
    print("  Largest free dataset: ~1.5 GB download (RetChar.csv is ~1.1 GB)")
    # 显示文字：随后将 ~1.1 GB 的 CSV 数据转换为 Parquet 格式。
    print("  followed by a ~1.1 GB CSV -> parquet conversion.")
    # 显示文字：耗时取决于你的带宽（通常为几分钟）。
    print("  Duration depends on your bandwidth (typically a few minutes).")
    # 显示文字：下方显示每个文件的下载进度。
    print("  Per-file download progress is shown below.")
    print("  Skip with:  python data/download_all.py --skip-firm-characteristics")
    print("=" * 60)

    return run_download_script("firm_characteristics.py", ["--data-path", str(data_path)])


def download_us_equities(data_path: Path):
    # 中文说明
    # 从 NASDAQ Data Link 下载美国股票数据（需要免费 API 密钥）。
    """Download US Equities from NASDAQ Data Link (free API key required)."""
    print("\n" + "=" * 60)
    # 显示文字：美国股票（NASDAQ Data Link - 需要免费 API 密钥）
    print("US EQUITIES (NASDAQ Data Link - requires free API key)")
    print("=" * 60)

    return run_download_script("us_equities.py", ["--output", str(data_path / "equities")])


def download_yahoo_sp500(data_path: Path):
    # 中文说明
    # 从 Yahoo 下载标普 500 数据，用于演示幸存者偏差。
    """Download Yahoo S&P 500 for survivorship bias demo."""
    print("\n" + "=" * 60)
    # 显示文字：Yahoo 标普 500 数据（用于演示幸存者偏差）
    print("YAHOO S&P 500 (For survivorship bias demonstration)")
    print("=" * 60)

    return run_download_script("etfs.py", ["--sp500-only", "--data-path", str(data_path)])


def download_futures(data_path: Path, estimate_only: bool = False):
    # 中文说明
    # 从 Databento 下载期货数据（付费），并将数据合并。
    """Download futures data from Databento (paid) and consolidate."""
    print("\n" + "=" * 60)
    # 显示文字：CME 期货（Databento - 需要 API 密钥，提供 $125 免费额度）
    print("CME FUTURES (Databento - requires API key, $125 free credit)")
    print("=" * 60)

    previous_data_path = os.environ.get("ML4T_DATA_PATH")
    os.environ["ML4T_DATA_PATH"] = str(data_path)
    try:
        extra_args = ["--max-cost", "125"]
        if estimate_only:
            extra_args.append("--estimate-only")
        return run_download_script("cme_futures.py", extra_args)
    finally:
        if previous_data_path is None:
            os.environ.pop("ML4T_DATA_PATH", None)
        else:
            os.environ["ML4T_DATA_PATH"] = previous_data_path


def download_prediction_markets(data_path: Path):
    # 中文说明
    # 从 Kalshi 和 Polymarket 下载预测市场数据（免费）。
    """Download prediction market data from Kalshi + Polymarket (free)."""
    print("\n" + "=" * 60)
    # 显示文字：预测市场（免费 - Kalshi + Polymarket）
    print("PREDICTION MARKETS (Free - Kalshi + Polymarket)")
    print("=" * 60)

    return run_download_script("prediction_markets.py", ["--data-path", str(data_path)])


def download_cot(data_path: Path):
    # 中文说明
    # 下载 CFTC 交易者持仓报告（免费公开，无需 API 密钥）。
    """Download CFTC Commitment of Traders (free, public, no API key)."""
    print("\n" + "=" * 60)
    # 显示文字：CFTC COT（免费 - 交易者持仓报告）
    print("CFTC COT (Free - Commitment of Traders)")
    print("=" * 60)

    return run_download_script("cot.py", ["--data-path", str(data_path)])


def download_itch(data_path: Path):
    # 中文说明
    # 下载 NASDAQ ITCH 样本数据（5-6 GB）。
    """Download NASDAQ ITCH sample data (5-6 GB)."""
    print("\n" + "=" * 60)
    # 显示文字：NASDAQ ITCH 样本数据（5-6 GB - 用于第 4 章的市场微观结构分析）
    print("NASDAQ ITCH SAMPLE (5-6 GB - for Chapter 4 microstructure)")
    print("=" * 60)

    return run_download_script("nasdaq_itch.py", ["--data-path", str(data_path)])


def update_datasets(data_path: Path) -> dict:
    # 中文说明
    # 将所有可更新的数据集更新至今天。
    #
    # 将数据集的覆盖范围延伸至配置的截止日期（如 2025-12-31）之后。
    # 跳过已冻结的数据集（美国股票数据截至 2018 年，AlgoSeek 数据为经授权的快照）。
    #
    # 返回值：
    #     字典，键为数据集名称，值表示更新是否成功
    """
    Update all updateable datasets to the present date.

    Extends datasets beyond their configured end date (e.g., 2025-12-31).
    Skips frozen datasets (US Equities ends 2018, AlgoSeek is licensed snapshots).

    Returns:
        Dictionary of dataset names to success status
    """
    from datetime import date

    today = date.today().isoformat()
    print("\n" + "=" * 60)
    # 显示文字：更新模式 - 正在将数据集延伸至 `{today}`
    print(f"UPDATE MODE - Extending datasets to {today}")
    print("=" * 60)
    # 显示文字：可更新的数据集：
    print("\nUpdateable datasets:")
    # 显示文字：- ETF 标的池（Yahoo Finance）
    print("  - ETF Universe (Yahoo Finance)")
    # 显示文字：- 加密货币溢价指数（Binance Public）
    print("  - Crypto Premium (Binance Public)")
    # 显示文字：- 宏观经济指标/美国国债收益率（FRED）
    print("  - Macro/Treasury (FRED)")
    # 显示文字：- 外汇货币对（OANDA/Yahoo）
    print("  - FX Pairs (OANDA/Yahoo)")
    # 显示文字：- Fama-French 因子
    print("  - Fama-French Factors")
    # 显示文字：- AQR 因子
    print("  - AQR Factors")
    # 显示文字：- CFTC 交易者持仓报告
    print("  - CFTC Commitment of Traders")
    # 显示文字：已冻结的数据集（已跳过）：
    print("\nFrozen datasets (skipped):")
    # 显示文字：- 美国股票（截至 2018 年）
    print("  - US Equities (ends 2018)")
    # 显示文字：- AlgoSeek 数据（经授权的数据快照）
    print("  - AlgoSeek data (licensed snapshots)")
    print()

    results = {}

    # 更新 ETF 数据
    # 显示文字：[1/7] 正在更新 ETF 标的池...
    print("\n[1/7] Updating ETF Universe...")
    args_list = ["--data-path", str(data_path), "--update"]
    results["ETFs"] = run_download_script("etfs.py", args_list)

    # 更新加密货币数据
    # 显示文字：[2/7] 正在更新加密货币溢价指数...
    print("\n[2/7] Updating Crypto Premium...")
    args_list = ["--data-path", str(data_path), "--update"]
    results["Crypto"] = run_download_script("crypto.py", args_list)

    # 更新宏观经济数据（FRED）
    # 显示文字：[3/7] 正在更新宏观经济数据（FRED）...
    print("\n[3/7] Updating Macro (FRED)...")
    args_list = ["--data-path", str(data_path), "--update"]
    results["Macro"] = run_download_script("macro.py", args_list)

    # 更新外汇数据
    # 显示文字：[4/7] 正在更新外汇货币对数据...
    print("\n[4/7] Updating FX Pairs...")
    args_list = ["--data-path", str(data_path), "--update"]
    results["FX"] = run_download_script("fx_pairs.py", args_list)

    # 更新 Fama-French 因子
    # 显示文字：[5/7] 正在更新 Fama-French 因子...
    print("\n[5/7] Updating Fama-French Factors...")
    args_list = ["--data-path", str(data_path)]
    results["Fama-French"] = run_download_script("ff_factors.py", args_list)

    # 更新 AQR 因子
    # 显示文字：[6/7] 正在更新 AQR 因子...
    print("\n[6/7] Updating AQR Factors...")
    args_list = ["--data-path", str(data_path)]
    results["AQR"] = run_download_script("aqr_factors.py", args_list)

    # 更新 CoT 数据（重新获取截至本年度的数据）
    # 显示文字：[7/7] 正在更新 CFTC 交易者持仓报告...
    print("\n[7/7] Updating CFTC Commitment of Traders...")
    args_list = ["--data-path", str(data_path)]
    results["CFTC COT"] = run_download_script("cot.py", args_list)

    return results


def write_report(path: Path | None, results: dict[str, bool], *, mode: str) -> None:
    # 中文说明
    # 记录哪些数据集已成功下载，供无法读取打印摘要的调用方查阅。
    #
    # 否则，一旦无法获取运行日志，调用方就只能看到退出码，无法得知失败的数据集名称，
    # 也就无法区分单个数据源失败（等待服务恢复即可）和所有数据源均失败
    # （需要我们修复出站网络连接）这两种情况。
    """Record which datasets arrived, for a caller that cannot read the printed summary.

    A run whose log is unavailable is otherwise left with an exit code and no name, and
    one source failing (an outage to wait out) then looks identical to every source
    failing (network egress, which is ours to fix).
    """
    if path is None:
        return
    failed = sorted(name for name, ok in results.items() if not ok)
    payload = {
        "mode": mode,
        "datasets": dict(results),
        "failed": failed,
        "completed": sum(results.values()),
        "total": len(results),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    # 显示文字：各数据集的结果已写入：`{path}`
    print(f"\nPer-dataset result written to: {path}")


def main():
    parser = argparse.ArgumentParser(description="Download all ML4T datasets")
    parser.add_argument(
        "--all", action="store_true", help="Download all datasets including paid/large ones"
    )
    parser.add_argument(
        "--free-only", action="store_true", help="Only download free datasets (no API keys needed)"
    )
    parser.add_argument(
        "--update",
        action="store_true",
        help="Update all datasets to present (extend beyond configured end date)",
    )
    parser.add_argument(
        "--estimate-only", action="store_true", help="Show cost estimates for paid datasets"
    )
    parser.add_argument(
        "--force", action="store_true", help="Force re-download even if data exists"
    )
    parser.add_argument(
        "--skip-firm-characteristics",
        action="store_true",
        help="Skip the large (~1.5 GB) firm-characteristics academic dataset",
    )
    # 默认值设为 None，以便 resolve_data_dir() 按文档规定的优先级解析路径：
    # 显式指定的 --data-path > 环境变量 ML4T_DATA_PATH > <repo>/data。如果这里的默认值不是 None，
    # 就会被视为显式传入的命令行参数，从而覆盖环境变量。
    parser.add_argument(
        "--data-path",
        type=Path,
        default=None,
        help="Data storage location (default: ML4T_DATA_PATH, else <repo>/data/)",
    )
    # 诊断问题只需知道哪个数据集下载失败，但打印的摘要只保存在调用方的日志中。
    # 如果无法获取 CI 作业的日志，就只能看到退出码，无法得知失败的数据集名称，
    # 因此要把各数据集的结果写到调用方可以读取的位置。
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Write a JSON per-dataset result to this path",
    )
    args = parser.parse_args()

    # 加载环境变量
    load_dotenv()

    # 路径 - ML4T_DATA_PATH 优先（标准环境变量）
    data_path = resolve_data_dir(args.data_path)

    print("=" * 60)
    print("ML4T DATA DOWNLOAD")
    print("=" * 60)
    # 显示文字：数据路径：`{data_path}`
    print(f"Data path: {data_path}")

    # 确定运行模式
    if args.update:
        mode = "update"
    elif args.all:
        mode = "all"
    elif args.free_only:
        mode = "free-only"
    else:
        mode = "core"
    print(f"Mode:        {mode}")

    # 提前提醒读者，免费数据集中有一个下载量较大。
    if mode in ("core", "free-only", "all") and not args.skip_firm_characteristics:
        # 显示文字：提示：本次运行包含公司特征学术数据集
        #           （下载量为 ~1.5 GB + 将 ~1.1 GB 的 CSV 数据转换为 Parquet 格式）。
        #           如需跳过，请使用：  --skip-firm-characteristics
        print(
            "\nHeads-up: this run includes the firm-characteristics academic dataset\n"
            "          (~1.5 GB download + a ~1.1 GB CSV -> parquet conversion).\n"
            "          Skip it with:  --skip-firm-characteristics"
        )

    # 创建数据目录
    data_path.mkdir(parents=True, exist_ok=True)

    # 单独处理更新模式
    if args.update:
        results = update_datasets(data_path)

        # 汇总
        print("\n" + "=" * 60)
        print("UPDATE SUMMARY")
        print("=" * 60)
        for name, success in results.items():
            status = "[OK]" if success else "[FAIL]"
            print(f"  {status} {name}")

        total_success = sum(results.values())
        total = len(results)
        # 显示文字：已更新：`{total_success}`/`{total}` 个数据集
        print(f"\nUpdated: {total_success}/{total} datasets")

        if total_success < total:
            # 显示文字：注意：部分数据集可能需要 API 密钥：
            print("\nNote: Some datasets may require API keys:")
            # 显示文字：FRED_API_KEY   - 用于宏观经济数据
            print("  FRED_API_KEY   - for Macro data")
            # 显示文字：OANDA_API_KEY  - 用于外汇数据（可选，未设置时使用 Yahoo 作为备用数据源）
            print("  OANDA_API_KEY  - for FX data (optional, uses Yahoo fallback)")
        write_report(args.report, results, mode="update")
        return 0 if total_success == total else 1

    results = {}

    # === 核心数据集（始终下载） ===
    print("\n" + "=" * 60)
    # 显示文字：核心数据集（案例研究）
    print("CORE DATASETS (Case Studies)")
    print("=" * 60)
    results["ETFs"] = download_etfs(data_path, args.force)
    results["Crypto"] = download_crypto(data_path, args.force)
    results["Prediction Markets"] = download_prediction_markets(data_path)
    results["CFTC COT"] = download_cot(data_path)

    # === 免费数据集（无需 API 密钥） ===
    print("\n" + "=" * 60)
    # 显示文字：因子数据（免费，无需 API 密钥）
    print("FACTOR DATA (Free, no API key)")
    print("=" * 60)
    results["Fama-French"] = download_ff_factors(data_path)
    results["AQR"] = download_aqr_factors(data_path)
    if args.skip_firm_characteristics:
        print("\n" + "=" * 60)
        # 显示文字：公司特征 - 已跳过（--skip-firm-characteristics）
        print("FIRM CHARACTERISTICS - skipped (--skip-firm-characteristics)")
        print("=" * 60)
        # 显示文字：~1.5 GB 的学术数据集（Chen-Pelger-Zhu）。稍后可用以下命令下载：
        print("  ~1.5 GB academic dataset (Chen-Pelger-Zhu). Fetch it later with:")
        print("    python data/equities/firm_characteristics/download.py")
        print("=" * 60)
    else:
        results["Firm Characteristics"] = download_firm_characteristics(data_path)

    # === 免费，需要 API 密钥 ===
    if not args.free_only:
        print("\n" + "=" * 60)
        print("DATASETS REQUIRING FREE API KEY")
        print("=" * 60)
        results["Macro (FRED)"] = download_macro(data_path, args.force)
        results["FX"] = download_fx(data_path)

        if args.all:
            results["US Equities"] = download_us_equities(data_path)
            results["Yahoo S&P500"] = download_yahoo_sp500(data_path)

    # === 付费 / 大型数据集 ===
    if args.all:
        print("\n" + "=" * 60)
        print("PAID / LARGE DATASETS")
        print("=" * 60)
        results["Futures"] = download_futures(data_path, args.estimate_only)

        # ITCH 数据量较大（5-6GB），仅在明确要求时下载
        # 显示文字：注意：--all 不包含 ITCH 样本数据（5-6 GB）
        print("\nNote: ITCH sample data (5-6 GB) not included in --all")
        print("      Run separately: python equities/nasdaq_itch_download.py")

    # 汇总
    print("\n" + "=" * 60)
    print("DOWNLOAD SUMMARY")
    print("=" * 60)
    for name, success in results.items():
        status = "[OK]" if success else "[FAIL]"
        print(f"  {status} {name}")

    total_success = sum(results.values())
    total = len(results)
    # 显示文字：已完成：`{total_success}`/`{total}` 个数据集
    print(f"\nCompleted: {total_success}/{total} datasets")

    if total_success < total:
        # 显示文字：下载失败时，请按以下步骤处理：
        print("\nTo fix failures:")
        # 显示文字：1. 确保已安装 ml4t-data：pip install ml4t-data
        print("  1. Ensure ml4t-data is installed: pip install ml4t-data")
        # 显示文字：2. 在 .env 文件中设置所需的 API 密钥（参见 .env.example）
        print("  2. Set required API keys in .env file (see .env.example)")
        # 显示文字：3. 重新运行此脚本
        print("  3. Re-run this script")

    # 显示文字：其他可用数据集：
    print("\nAdditional datasets available:")
    print(
        "  python data/equities/market/us_equities/download.py          # Historical equities (1962-2018)"
    )
    print(
        "  python data/equities/market/microstructure/nasdaq_itch_download.py  # Tick data (5-6 GB)"
    )
    print(
        "  data/equities/market/microstructure/MBO_DOWNLOAD.md          # MBO tick data (Databento, manual)"
    )

    write_report(args.report, results, mode=mode)

    # 只要调用方请求的数据有任何一项未下载成功，就以非零状态码退出。如果打印 [FAIL]
    # 后仍以状态码 0 退出，所有只检查退出状态而不读取摘要的脚本、CI 作业和读者
    # 都无法区分下载部分完成和全部完成的情况。
    # 尤其是加密货币数据，下载时一旦触发 Binance 的速率限制就会失败。
    return 0 if total_success == total else 1


if __name__ == "__main__":
    sys.exit(main())
