#!/usr/bin/env python3
# 中文说明
# 从 Hugging Face 下载 FNSPID（金融新闻与股价整合数据集，Financial News and Stock Price Integration Dataset）。
#
# FNSPID 包含 1,570 万（15.7M）条金融新闻记录，附有股票代码与日期，覆盖 1999–2023 年间的 4,775 家标普 500 公司，可用于研究如何从新闻文本中提取市场信号。
#
# 数据集：https://huggingface.co/datasets/Zihan1004/FNSPID
# GitHub：https://github.com/Zdong104/FNSPID_Financial_News_Dataset
#
# 用法：
#     python fnspid_download.py                    # 默认下载 100 万（1M）条样本
#     python fnspid_download.py --sample 500000    # 抽取 50 万（500K）篇文章
#     python fnspid_download.py --sample 0         # 下载完整数据集，约含 1,570 万（15.7M）篇文章
#     python fnspid_download.py --dry-run          # 预览将下载的数据
#
# 运行条件：
#     - 安装 datasets 库：pip install datasets
#     - 能够联网从 Hugging Face 下载数据
"""
Download FNSPID (Financial News and Stock Price Integration Dataset) from HuggingFace.

FNSPID contains 15.7M financial news records with stock tickers and dates for
4,775 S&P 500 companies (1999-2023), enabling text-to-market signal research.

Dataset: https://huggingface.co/datasets/Zihan1004/FNSPID
GitHub:  https://github.com/Zdong104/FNSPID_Financial_News_Dataset

Usage:
    python fnspid_download.py                    # Download 1M sample (default)
    python fnspid_download.py --sample 500000    # Sample 500K articles
    python fnspid_download.py --sample 0         # Full dataset (~15.7M articles)
    python fnspid_download.py --dry-run          # Show what would be downloaded

Requirements:
    - datasets library: pip install datasets
    - Internet connection for HuggingFace download
"""

import argparse
import sys
from pathlib import Path

# 将 data/ 加入模块搜索路径，供后续导入使用
from utils.downloading import atomic_write_parquet, print_section, resolve_data_dir


def main():
    parser = argparse.ArgumentParser(
        description="Download FNSPID financial news dataset from HuggingFace"
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=None,
        help="Data storage location (default: $ML4T_DATA_PATH)",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=1_000_000,
        help="Sample N articles (default: 1,000,000; use 0 for full dataset)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sampling (default: 42)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be downloaded without doing it",
    )
    args = parser.parse_args()

    import polars as pl
    from datasets import load_dataset

    data_path = resolve_data_dir(args.data_path)
    output_dir = data_path / "alternative" / "news" / "fnspid"
    output_dir.mkdir(parents=True, exist_ok=True)

    # 按样本大小给文件命名
    if args.sample == 0:
        output_file = output_dir / "fnspid_full.parquet"
    else:
        output_file = output_dir / f"fnspid_{args.sample // 1000}k.parquet"

    print_section("FNSPID DOWNLOAD")
    print()
    # 显示文字：数据集：金融新闻与股价整合数据集
    print("Dataset: Financial News and Stock Price Integration Dataset")
    # 显示文字：来源：Hugging Face（Zihan1004/FNSPID）
    print("Source:  HuggingFace (Zihan1004/FNSPID)")
    # 显示文字：内容：1,570 万（15.7M）条金融新闻记录，涵盖 4,775 家标普 500 公司
    print("Content: 15.7M financial news records, 4,775 S&P 500 companies")
    print("Period:  1999-2023")
    print()
    print(f"Output:  {output_file}")
    if args.sample > 0:
        # 显示文字：样本：`{args.sample:,}` 篇文章（随机种子为 `{args.seed}`）
        print(f"Sample:  {args.sample:,} articles (seed={args.seed})")
    else:
        # 显示文字：样本：完整数据集，约含 1,570 万（15.7M）篇文章
        print("Sample:  Full dataset (~15.7M articles)")
    print()

    if args.dry_run:
        # 显示文字：[试运行] 将从 Hugging Face 下载
        print("[DRY RUN] Would download from HuggingFace")
        # 显示文字：[试运行] 未创建任何文件
        print("[DRY RUN] No files created")
        return

    # 显示文字：正在从 Hugging Face 下载，可能需要几分钟……
    print("Downloading from HuggingFace (this may take several minutes)...")
    # 显示文字：为提高可靠性，正在使用流式模式……
    print("Using streaming mode for reliability...")
    print()

    try:
        # 对该数据集使用流式读取更可靠
        ds = load_dataset("Zihan1004/FNSPID", split="train", streaming=True)

        # 收集记录直至达到指定样本量；sample=0 时收集全部记录
        records = []
        limit = args.sample if args.sample > 0 else float("inf")

        for i, record in enumerate(ds):
            if i >= limit:
                break
            records.append(record)
            if i % 100_000 == 0 and i > 0:
                print(f"  Loaded {i:,} records...")

        # 显示文字：已下载 `{len(records):,}` 篇文章
        print(f"Downloaded {len(records):,} articles")

        # 转换为 Polars 数据框
        df = pl.DataFrame(records)

        # 使用原子写入保存数据
        atomic_write_parquet(df, output_file)

        print()
        # 显示文字：数据已成功保存到：`{output_file}`
        print(f"Success! Data saved to: {output_file}")
        print()

        # 打印统计摘要
        # 显示文字：文章总数：`{len(df):,}`
        print(f"Total articles: {len(df):,}")
        print(f"Columns: {df.columns}")
        # 显示文字：文件大小：`{output_file.stat().st_size / 1024 / 1024:.1f}` MB
        print(f"File size: {output_file.stat().st_size / 1024 / 1024:.1f} MB")

        # 展示样本
        # 显示文字：标题示例：
        print("\nSample headlines:")
        for row in df.head(3).iter_rows(named=True):
            # 查找文本列
            text_col = next(
                (
                    c
                    for c in df.columns
                    if "headline" in c.lower() or "title" in c.lower() or "text" in c.lower()
                ),
                df.columns[0],
            )
            text = str(row.get(text_col, ""))[:80]
            print(f"  - {text}...")

    except Exception as e:
        # 显示文字：错误：下载失败，原因为 `{e}`
        print(f"ERROR: Download failed - {e}")
        print()
        print("Troubleshooting:")
        # 显示文字：1. 检查网络连接。
        print("  1. Check internet connection")
        # 显示文字：2. 稍后重试（Hugging Face 服务可能正忙）。
        print("  2. Try again later (HuggingFace may be busy)")
        print("  3. Check https://huggingface.co/datasets/Zihan1004/FNSPID")
        sys.exit(1)


if __name__ == "__main__":
    main()
