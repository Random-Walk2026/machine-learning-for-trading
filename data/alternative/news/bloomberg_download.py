#!/usr/bin/env python3
# 中文说明
# 从 Hugging Face 下载彭博财经新闻数据集（Bloomberg Financial News）。
#
# 该数据集收录彭博在 2006–2013 年间发布的 44.6 万篇（446K）财经新闻，包含全文、标题和实际发布时间戳。原下载说明列明的许可证为 Apache 2.0。
#
# 数据集：https://huggingface.co/datasets/danidanou/Bloomberg_Financial_News
#
# 用法：
#     python bloomberg_download.py                    # 下载完整数据集（约 446K 篇文章）
#     python bloomberg_download.py --dry-run          # 预览将下载的数据
#
# 运行条件：
#     - 安装 datasets 库：pip install datasets
#     - 能够联网从 Hugging Face 下载数据
"""
Download Bloomberg Financial News dataset from HuggingFace.

446K financial news articles with full article text, headlines, and real timestamps
from Bloomberg (2006-2013). Apache 2.0 license.

Dataset: https://huggingface.co/datasets/danidanou/Bloomberg_Financial_News

Usage:
    python bloomberg_download.py                    # Download full dataset (~446K articles)
    python bloomberg_download.py --dry-run          # Show what would be downloaded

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
        description="Download Bloomberg Financial News dataset from HuggingFace"
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=None,
        help="Data storage location (default: $ML4T_DATA_PATH)",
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
    output_dir = data_path / "alternative" / "news" / "bloomberg"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "bloomberg_news.parquet"

    print_section("BLOOMBERG FINANCIAL NEWS DOWNLOAD")
    print()
    # 显示文字：数据集：彭博财经新闻（Bloomberg Financial News）
    print("Dataset: Bloomberg Financial News")
    # 显示文字：来源：Hugging Face（danidanou/Bloomberg_Financial_News）
    print("Source:  HuggingFace (danidanou/Bloomberg_Financial_News)")
    # 显示文字：许可证：Apache 2.0
    print("License: Apache 2.0")
    # 显示文字：内容：约 44.6 万（446K）篇财经新闻，包含全文
    print("Content: ~446K financial news articles with full text")
    print("Period:  2006-2013")
    print()
    print(f"Output:  {output_file}")
    print()

    if args.dry_run:
        # 显示文字：[试运行] 将从 Hugging Face 下载
        print("[DRY RUN] Would download from HuggingFace")
        # 显示文字：[试运行] 未创建任何文件
        print("[DRY RUN] No files created")
        return

    if output_file.exists():
        existing = pl.read_parquet(output_file)
        # 显示文字：文件已存在：`{output_file}`
        print(f"File already exists: {output_file}")
        print(f"  Rows: {len(existing):,}")
        # 显示文字：大小：`{output_file.stat().st_size / 1024 / 1024:.1f}` MB
        print(f"  Size: {output_file.stat().st_size / 1024 / 1024:.1f} MB")
        print()
        # 显示文字：如需重新下载，请先删除现有文件。
        print("To re-download, delete the existing file first.")
        return

    # 显示文字：正在从 Hugging Face 下载……
    print("Downloading from HuggingFace...")
    print()

    try:
        from huggingface_hub import hf_hub_download

        # 直接下载 parquet 文件，对该数据集比使用 datasets 流式读取更可靠
        # 显示文字：正在通过 huggingface_hub 下载 parquet 文件……
        print("Downloading parquet file via huggingface_hub...")
        parquet_path = hf_hub_download(
            repo_id="danidanou/Bloomberg_Financial_News",
            filename="bloomberg_financial_data.parquet.gzip",
            repo_type="dataset",
            local_dir=str(output_dir),
        )
        # 显示文字：已下载到：`{parquet_path}`
        print(f"Downloaded to: {parquet_path}")

        # 读取并统一数据格式
        df = pl.read_parquet(parquet_path)
        # 显示文字：已读取 `{len(df):,}` 篇文章
        print(f"Read {len(df):,} articles")

        # 将列名统一转换为小写
        df = df.rename({col: col.lower() for col in df.columns})

        # 将数据提供方使用的时间字段转换为仓库的统一格式
        df = df.rename({"date": "timestamp"})
        if df["timestamp"].dtype == pl.Utf8:
            df = df.with_columns(pl.col("timestamp").str.to_datetime())

        # 去掉正文为空的文章（预计数量很少）
        n_before = len(df)
        df = df.filter(pl.col("article").is_not_null() & (pl.col("article").str.len_chars() > 10))
        n_dropped = n_before - len(df)
        if n_dropped > 0:
            # 显示文字：已移除 `{n_dropped:,}` 篇正文缺失或为空的文章
            print(f"Dropped {n_dropped:,} articles with null/empty text")

        # 使用原子写入保存数据
        atomic_write_parquet(df, output_file)

        print()
        # 显示文字：已保存到：`{output_file}`
        print(f"Saved to: {output_file}")
        print()
        # 显示文字：文章总数：`{len(df):,}`
        print(f"Total articles: {len(df):,}")
        print(f"Columns: {df.columns}")
        # 显示文字：文件大小：`{output_file.stat().st_size / 1024 / 1024:.1f}` MB
        print(f"File size: {output_file.stat().st_size / 1024 / 1024:.1f} MB")
        # 显示文字：日期范围：从 `{df['timestamp'].min()}` 到 `{df['timestamp'].max()}`
        print(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")

        # 展示样本
        # 显示文字：标题示例：
        print("\nSample headlines:")
        for row in df.head(3).iter_rows(named=True):
            text = str(row.get("headline", ""))[:80]
            print(f"  - {text}")

    except Exception as e:
        # 显示文字：错误：下载失败，原因为 `{e}`
        print(f"ERROR: Download failed - {e}")
        print()
        print("Troubleshooting:")
        # 显示文字：1. 检查网络连接。
        print("  1. Check internet connection")
        # 显示文字：2. 稍后重试（Hugging Face 服务可能正忙）。
        print("  2. Try again later (HuggingFace may be busy)")
        print("  3. Check https://huggingface.co/datasets/danidanou/Bloomberg_Financial_News")
        sys.exit(1)


if __name__ == "__main__":
    main()
