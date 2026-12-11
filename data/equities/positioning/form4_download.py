#!/usr/bin/env python3
# 中文说明
# 从 EDGAR 下载向 SEC 提交的 Form 4 内部人交易申报文件。
#
# 内部人须在交易后的 2 个工作日内提交 Form 4 报告。
# 这些报告是小型 XML 文档，包含发行人信息、申报持有人信息以及
# 一条或多条交易记录。这些报告是识别知情交易活动的
# 优质另类数据集。
#
# 此下载工具获取原始 XML 申报文件，以便第 4 章的笔记本 03
# （`03_sec_form4_insider_transactions.py`）演示如何直接解析 XML 文本，
# 无需中间转换步骤。
#
# 使用 edgartools 访问 EDGAR。SEC/EDGAR 数据属于公有领域。
#
# 用法：
#     # 单个股票代码，下载最近的 20 份申报文件
#     python data/equities/positioning/form4_download.py --ticker TSLA --count 20
#
#     # 多个股票代码，每个下载 10 份申报文件
#     python data/equities/positioning/form4_download.py --ticker TSLA,AAPL,MSFT --count 10
#
#     # 下载某个股票代码的所有可获取的 Form 4 申报文件
#     python data/equities/positioning/form4_download.py --ticker TSLA --count 0
#
# 输出：
#     $ML4T_DATA_PATH/equities/positioning/form4/<TICKER>/<accession>.xml
#
#     每个文件都包含相应 Form 4 申报的主 XML 文档。再次运行脚本时，
#     会跳过磁盘上已有的申报文件。
#
# 运行要求：
#     - edgartools（通过 `uv sync` 安装）
#     - EDGAR_IDENTITY：在仓库根目录的 `.env` 文件中找到对应行，填写你本人的姓名和电子邮箱。
#       SEC 要求每个请求的 User-Agent 都包含真实身份信息。
"""Download SEC Form 4 insider-transaction filings from EDGAR.

Form 4 reports must be filed within 2 business days of an insider's trade
and are small XML documents containing the issuer, reporting owner, and
one or more transaction rows. They are a first-class alternative dataset
for detecting informed trading activity.

This downloader fetches raw XML filings so Chapter 4 NB 03
(`03_sec_form4_insider_transactions.py`) can demonstrate text-based XML parsing
without an intermediate transformation step.

Uses edgartools for EDGAR access. SEC/EDGAR data is public domain.

Usage:
    # Single ticker, 20 most recent filings
    python data/equities/positioning/form4_download.py --ticker TSLA --count 20

    # Multiple tickers, 10 filings each
    python data/equities/positioning/form4_download.py --ticker TSLA,AAPL,MSFT --count 10

    # All available Form 4 filings for a ticker
    python data/equities/positioning/form4_download.py --ticker TSLA --count 0

Output:
    $ML4T_DATA_PATH/equities/positioning/form4/<TICKER>/<accession>.xml

    Each file contains the primary Form 4 XML document. Re-running the
    script skips filings already on disk.

Requirements:
    - edgartools (installed by `uv sync`)
    - EDGAR_IDENTITY: your own name and email, on that line of `.env` in the
      repository root. The SEC requires a real User-Agent on every request.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

# 导入 utils 时会将 .env 中的变量加载到 os.environ 中，EDGAR_IDENTITY 就存放在这里。
from utils.downloading import print_section, resolve_data_dir


def download_form4_for_ticker(
    symbol: str,
    output_dir: Path,
    count: int,
    rate_limit_s: float = 0.2,
    verbose: bool = False,
) -> tuple[int, int]:
    # 中文说明
    # 获取单个股票代码的 Form 4 申报文件。
    #
    # 将原始 XML 写入 `output_dir/<TICKER>/<accession>.xml`。返回由文件计数组成的元组
    # (newly_written, already_on_disk)。
    """Fetch Form 4 filings for one ticker.

    Writes raw XML to `output_dir/<TICKER>/<accession>.xml`. Returns a tuple
    of (newly_written, already_on_disk) file counts.
    """
    from edgar import Company

    try:
        company = Company(symbol)
    except Exception as e:
        # 显示文字：`{symbol}`：查询公司失败 — `{e}`
        print(f"  {symbol}: company lookup failed — {e}")
        return (0, 0)

    try:
        filings = company.get_filings(form="4", amendments=False)
    except Exception as e:
        print(f"  {symbol}: get_filings failed — {e}")
        return (0, 0)

    ticker_dir = output_dir / symbol.upper()
    ticker_dir.mkdir(parents=True, exist_ok=True)

    written = 0
    skipped = 0
    seen = 0

    for filing in filings:
        if count > 0 and seen >= count:
            break
        seen += 1

        accession = filing.accession_no.replace("-", "")
        out_path = ticker_dir / f"{accession}.xml"

        if out_path.exists():
            skipped += 1
            if verbose:
                # 显示文字：`{accession}`：磁盘上已存在
                print(f"    {accession}: already on disk")
            continue

        try:
            content = filing.xml()
        except Exception as e:
            if verbose:
                print(f"    {accession}: filing.xml() failed — {e}")
            continue

        if not content:
            if verbose:
                # 显示文字：`{accession}`：XML 内容为空
                print(f"    {accession}: empty XML")
            continue

        if isinstance(content, bytes):
            content = content.decode("utf-8", errors="ignore")

        out_path.write_text(content)
        written += 1
        if verbose:
            # 显示文字：已写入 `{out_path.name}`（`{len(content):,}` 个字符）
            print(f"    wrote {out_path.name} ({len(content):,} chars)")

        time.sleep(rate_limit_s)

    return (written, skipped)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download SEC Form 4 insider-transaction filings from EDGAR",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--ticker",
        required=True,
        help="Ticker(s), comma-separated (e.g., TSLA or TSLA,AAPL,MSFT)",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=20,
        help="Max filings per ticker (default: 20; 0 = all available)",
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=None,
        help="Override ML4T_DATA_PATH (default: environment value)",
    )
    parser.add_argument(
        "--rate-limit",
        type=float,
        default=0.2,
        help="Seconds between EDGAR requests (default: 0.2s per SEC policy)",
    )
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()

    tickers = [t.strip().upper() for t in args.ticker.split(",") if t.strip()]
    if not tickers:
        # 显示文字：错误：--ticker 生成了空列表
        print("ERROR: --ticker produced an empty list")
        return 1

    data_path = resolve_data_dir(args.data_path)
    output_dir = data_path / "equities" / "positioning" / "form4"
    output_dir.mkdir(parents=True, exist_ok=True)

    print_section(f"SEC FORM 4 DOWNLOAD — {len(tickers)} ticker(s)")
    print()
    print(f"Tickers:  {', '.join(tickers)}")
    # 显示文字：数量：    每个股票代码 `{args.count}` 份
    # 显示文字：数量：    所有可获取的申报文件
    print(f"Count:    {args.count} per ticker" if args.count > 0 else "Count:    all available")
    print(f"Output:   {output_dir}")
    print()

    # SEC 要求每个请求的 User-Agent 都包含真实身份信息，并将
    # 请求流量归到其中署名的人名下，因此这里使用读者本人的身份信息，
    # 而不在代码中写死。
    try:
        from edgar import set_identity
    except ImportError:
        # 显示文字：错误：未安装 edgartools。请运行 uv sync
        print("ERROR: edgartools not installed. Run: uv sync")
        return 1

    identity = os.environ.get("EDGAR_IDENTITY", "").strip()
    if not identity:
        # 显示文字：错误：未设置 EDGAR_IDENTITY。SEC 要求每个 EDGAR 请求的 User-Agent
        # 都包含真实身份信息（你的姓名和电子邮箱），并会拦截使用占位邮箱地址的请求。
        # 访问 EDGAR 免费，无需账户。请将你本人的姓名和电子邮箱
        # 填在仓库根目录 .env 文件的 EDGAR_IDENTITY= 行中：
        #         EDGAR_IDENTITY=Jane Doe jane@example.org
        # 也可以在当前 shell 中导出该环境变量，然后重新运行脚本。
        print(
            "ERROR: EDGAR_IDENTITY is not set. The SEC requires a real User-Agent\n"
            "(your name and email) on every EDGAR request and blocks placeholder\n"
            "addresses. It is free and needs no account: put your own name and\n"
            "email on the EDGAR_IDENTITY= line of .env in the repository root,\n"
            "        EDGAR_IDENTITY=Jane Doe jane@example.org\n"
            "or export it in this shell before re-running."
        )
        return 1
    set_identity(identity)

    t0 = time.time()
    total_written = 0
    total_skipped = 0

    for i, symbol in enumerate(tickers, start=1):
        print(f"[{i}/{len(tickers)}] {symbol}")
        written, skipped = download_form4_for_ticker(
            symbol,
            output_dir,
            args.count,
            rate_limit_s=args.rate_limit,
            verbose=args.verbose,
        )
        total_written += written
        total_skipped += skipped
        # 显示文字：-> 新增 `{written}` 份，磁盘上已有 `{skipped}` 份
        print(f"  -> {written} new, {skipped} already on disk")

    elapsed = time.time() - t0
    print_section("COMPLETE")
    # 显示文字：新增申报文件：  `{total_written}`
    print(f"New filings:  {total_written}")
    # 显示文字：磁盘上已有的申报文件： `{total_skipped}`
    print(f"Already there: {total_skipped}")
    print(f"Output:       {output_dir}")
    # 显示文字：耗时：         `{elapsed:.1f}`s
    print(f"Time:         {elapsed:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
