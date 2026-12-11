# 中文说明
# 另类数据加载器，用于跨资产的第三方数据集。
#
# 本模块的范围已缩小。SEC 申报文件（10-K、10-Q、8-K 和 XBRL）及 13F 持仓已移到 `data/equities/loader.py`，链上数据移到 `data/crypto/loader.py`，CFTC《交易商持仓报告》移到 `data/futures/loader.py`。这里仅保留确实跨资产或不归属于单一资产类别的数据集：
#
# - news/ —— 彭博新闻存档、FNSPID 金融新闻标题。
# - text/ —— Financial Phrasebank 和其他情感分析或自然语言处理语料。
"""Alternative data loaders: cross-asset third-party datasets.

Narrowed scope — SEC filings (10-K/10-Q/8-K/XBRL) and 13F moved to
`data/equities/loader.py`; on-chain datasets moved to
`data/crypto/loader.py`; CFTC Commitment of Traders moved to
`data/futures/loader.py`. This module now hosts only datasets that
are genuinely cross-asset or not tied to a single asset class:

- news/       — Bloomberg archive, FNSPID financial headlines
- text/       — Financial Phrasebank and other sentiment/NLP corpora
"""

from typing import Literal

import polars as pl

from data.exceptions import DataNotFoundError
from utils import ML4T_DATA_PATH


def load_fnspid(
    symbols: list[str] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pl.DataFrame:
    # 中文说明
    # 加载 FNSPID（金融新闻与股价整合数据集，Financial News and Stock Price Integration Dataset）。
    #
    # 这些金融新闻标题已与股票代码关联，可用于研究如何从文本中提取市场信号。数据集涵盖 1999–2023 年间 4,775 家标普 500 公司的 1,570 万（15.7M）条新闻记录。
    #
    # 参数：
    #     symbols：可选，按指定股票代码列表筛选，例如 ["AAPL", "MSFT"]。
    #     start_date：可选，起始日期，格式为 YYYY-MM-DD。
    #     end_date：可选，结束日期，格式为 YYYY-MM-DD。
    #
    # 返回值：
    #     DataFrame，列包括股票代码（ticker）、日期（date）、标题（title/headline）和来源（source）。
    #
    # 来源：
    #     Hugging Face：Zihan1004/FNSPID
    #     GitHub：https://github.com/Zdong104/FNSPID_Financial_News_Dataset
    #
    # 覆盖范围：1999–2023 年，4,775 家标普 500 公司，1,570 万（15.7M）条新闻记录。
    """Load FNSPID (Financial News and Stock Price Integration Dataset).

    Financial news headlines linked to stock tickers for text-to-market
    signal research. Dataset contains 15.7M news records for 4,775 S&P 500
    companies from 1999-2023.

    Args:
        symbols: Optional list of stock symbols to filter (e.g., ["AAPL", "MSFT"])
        start_date: Optional start date (YYYY-MM-DD format)
        end_date: Optional end date (YYYY-MM-DD format)

    Returns:
        DataFrame with columns including: ticker, date, title/headline, source

    Source:
        HuggingFace: Zihan1004/FNSPID
        GitHub: https://github.com/Zdong104/FNSPID_Financial_News_Dataset

    Coverage: 1999-2023, 4,775 S&P 500 companies, 15.7M news records
    """
    base_path = ML4T_DATA_PATH / "alternative" / "news" / "fnspid"

    if not base_path.exists() or not list(base_path.glob("fnspid*.parquet")):
        raise DataNotFoundError(
            dataset_name="FNSPID Financial News Dataset",
            path=base_path,
            download_script="data/alternative/news/fnspid_download.py",
            readme="data/alternative/news/README.md",
        )

    parquet_files = sorted(base_path.glob("fnspid*.parquet"))
    data = pl.read_parquet(parquet_files[-1])

    col_map = {}
    for col in data.columns:
        col_lower = col.lower()
        if "ticker" in col_lower or "symbol" in col_lower:
            col_map[col] = "ticker"
        elif col_lower == "date" or "time" in col_lower:
            col_map[col] = "timestamp"
    if col_map:
        data = data.rename(col_map)

    if symbols:
        ticker_col = "ticker" if "ticker" in data.columns else "symbol"
        if ticker_col in data.columns:
            data = data.filter(pl.col(ticker_col).is_in(symbols))

    if "timestamp" in data.columns:
        if start_date:
            try:
                data = data.filter(pl.col("timestamp") >= pl.lit(start_date).str.to_date())
            except Exception:
                data = data.filter(pl.col("timestamp") >= start_date)
        if end_date:
            try:
                data = data.filter(pl.col("timestamp") <= pl.lit(end_date).str.to_date())
            except Exception:
                data = data.filter(pl.col("timestamp") <= end_date)

    return data


def load_bloomberg_news(
    start_date: str | None = None,
    end_date: str | None = None,
) -> pl.DataFrame:
    # 中文说明
    # 加载彭博新闻存档（约 47 万，即 470k 条新闻，含标题和正文）。
    #
    # 数据由 ``data/alternative/news/bloomberg_download.py`` 从 Hugging Face 上的镜像存档生成。第 22 章将它用作 ESG 检索实验的辅助新闻语料。
    #
    # 参数：
    #     start_date：可选，按 ``timestamp`` 筛选起始日期（YYYY-MM-DD），包含当日。
    #     end_date：可选，按 ``timestamp`` 筛选结束日期（YYYY-MM-DD），包含结束日期一整天，保留当天盘中发布的文章。
    #
    # 返回值：
    #     DataFrame，列为 headline、journalists、timestamp、link 和 article。
    #
    # 说明：
    #     原始文本版权归彭博所有。Hugging Face 镜像仅供研究使用，请勿用于商业再分发。
    """Load the Bloomberg news archive (~470k headlines + article bodies).

    Produced by ``data/alternative/news/bloomberg_download.py`` from the
    HuggingFace-mirrored archive. Used by Chapter 22 as a secondary news
    corpus for ESG retrieval experiments.

    Args:
        start_date: Optional ``timestamp`` filter (YYYY-MM-DD), inclusive.
        end_date: Optional ``timestamp`` filter (YYYY-MM-DD), inclusive of the
            whole day, so intraday articles on that date are kept.

    Returns:
        DataFrame with columns: headline, journalists, timestamp, link, article.

    Note:
        Bloomberg owns the underlying text; the HuggingFace mirror is
        distributed for research use only. Do not redistribute commercially.
    """
    path = ML4T_DATA_PATH / "alternative" / "news" / "bloomberg" / "bloomberg_news.parquet"
    if not path.exists():
        raise DataNotFoundError(
            dataset_name="Bloomberg News Archive",
            path=path,
            download_script="data/alternative/news/bloomberg_download.py",
            readme="data/alternative/news/README.md",
        )

    data = pl.read_parquet(path)
    if "timestamp" not in data.columns and "date" in data.columns:
        data = data.rename({"date": "timestamp"})

    if start_date:
        data = data.filter(pl.col("timestamp").dt.date() >= pl.lit(start_date).str.to_date())
    if end_date:
        data = data.filter(pl.col("timestamp").dt.date() <= pl.lit(end_date).str.to_date())

    return data


# 各一致率档位对应的文件。分发的语料按档位各存一份文件，旧筛选逻辑却假定所有数据都在同一文件，并有一列记录一致率档位。
_PHRASEBANK_FILES: dict[str, str] = {
    "100": "sentences_allagree.parquet",
    "75": "sentences_75agree.parquet",
    "66": "sentences_66agree.parquet",
    "50": "sentences_50agree.parquet",
}


def load_financial_phrasebank(
    agreement: Literal["all", "50", "66", "75", "100"] = "100",
) -> pl.DataFrame:
    # 中文说明
    # 加载 Financial Phrasebank 金融情感数据集。
    #
    # 这套学术数据集由人工标注员将金融语句标为正面、负面或中性，是金融情感分析常用的基准。
    #
    # 参数：
    #     agreement：按标注员的一致率档位选择分发文件：
    #         - "100"：所有标注员意见一致（最可靠，2,264 句）。
    #         - "75"：一致率至少 75%（3,453 句）。
    #         - "66"：一致率至少 66%（4,217 句）。
    #         - "50"：一致率至少 50%（4,846 句）。
    #         - "all"：载入磁盘上已有的所有档位，用 `agreement_level` 标注每条记录的来源档位。
    #
    # 返回值：
    #     DataFrame，列为 sentence 和 label。当 `agreement="all"` 时还包含 `agreement_level`。
    #
    # 各档位的语句集合彼此嵌套，例如 50% 文件包含 100% 文件中的每一句话。因此 `agreement="all"` 本来就会让同一句话在不同档位重复出现。这个选项用于查看一句话能达到哪些一致率门槛，不能把结果当作规模更大的独立语料库。
    #
    # 来源：Malo 等（2014），《好债还是坏债：识别经济文本中的语义倾向》（“Good debt or bad debt: Detecting semantic orientations in economic texts”）。
    """Load Financial Phrasebank sentiment dataset.

    Academic dataset of financial sentences labeled with sentiment (positive,
    negative, neutral) by human annotators. Standard benchmark for financial
    sentiment analysis.

    Args:
        agreement: Annotator agreement level, selecting one distributed file:
            - "100": all annotators agree (most reliable, 2,264 sentences)
            - "75": 75%+ agreement (3,453 sentences)
            - "66": 66%+ agreement (4,217 sentences)
            - "50": 50%+ agreement (4,846 sentences)
            - "all": every level present on disk, tagged with `agreement_level`

    Returns:
        DataFrame with columns: sentence, label, and `agreement_level` when
        `agreement="all"`.

    The levels nest - the 50% file contains every sentence the 100% file does - so
    `agreement="all"` repeats sentences across levels by construction. It exists to
    show which level a sentence survives at, not as a larger corpus.

    Source: Malo et al. (2014) "Good debt or bad debt: Detecting semantic
            orientations in economic texts"
    """
    base_path = ML4T_DATA_PATH / "alternative" / "text" / "financial_phrasebank"

    def _missing(wanted: str) -> DataNotFoundError:
        return DataNotFoundError(
            dataset_name="Financial Phrasebank",
            path=base_path / wanted if wanted else base_path,
            readme="data/alternative/text/README.md",
            instructions=(
                "Download from HuggingFace (takala/financial_phrasebank) and save as\n"
                f"  {base_path}/sentences_{{allagree,75agree,66agree,50agree}}.parquet\n\n"
                "See data/alternative/text/README.md for the download script."
            ),
        )

    if agreement == "all":
        present = [
            (level, base_path / name)
            for level, name in _PHRASEBANK_FILES.items()
            if (base_path / name).exists()
        ]
        if not present:
            raise _missing("")
        return pl.concat(
            [
                pl.read_parquet(path).with_columns(pl.lit(level).alias("agreement_level"))
                for level, path in present
            ],
            how="vertical_relaxed",
        )

    # 每个档位对应一份文件，读取哪份文件就选中哪个档位。旧实现会匹配目录中的所有 parquet 文件，再根据 `agreement` 列筛选，但所有分发文件都没有该列，因此这个参数无法选定档位。如果目录里又有第二份文件，它的内容也会被拼接进结果。
    name = _PHRASEBANK_FILES[agreement]
    path = base_path / name
    if not path.exists():
        raise _missing(name)

    return pl.read_parquet(path)
