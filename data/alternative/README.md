<a id="alternative-data-cross-asset-third-party"></a>

# 另类数据（跨资产的第三方数据）

本目录目前只收录真正跨越资产类别、或无法归入单一资产类别的数据集。SEC 申报文件和 13F 持仓报告现分别位于 `data/equities/{fundamentals,positioning}/`；美国商品期货交易委员会（CFTC）的交易商持仓报告位于 `data/futures/positioning/`；链上数据（DefiLlama、CoinGecko）位于 `data/crypto/onchain/`。

<a id="directory"></a>

## 目录

| 子目录 | 数据集 | 下载脚本 | 加载函数 |
| --- | --- | --- | --- |
| `news/` | 彭博新闻档案与 FNSPID 财经新闻标题 | `news/bloomberg_download.py`、`news/fnspid_download.py` | `load_bloomberg_news`、`load_fnspid` |
| `text/` | 参考与基准语料库（Financial Phrasebank） | —（通过 Hugging Face 缓存获取） | `load_financial_phrasebank` |

所有加载函数都返回 Polars DataFrame。各子目录的 README 分别说明下载方法和磁盘占用。

<a id="quick-start"></a>

## 快速上手

```bash
# FNSPID news (HuggingFace, ~1 GB)
uv run python data/alternative/news/fnspid_download.py

# Bloomberg news archive (HuggingFace mirror)
uv run python data/alternative/news/bloomberg_download.py
```

<!-- ml4t-zh-fence:5a155555b6fa42e2 -->
**代码注释（中文对照）**

- 第 1 行：FNSPID 新闻（Hugging Face，约 1 GB）
- 第 4 行：彭博新闻档案（Hugging Face 镜像）
<!-- /ml4t-zh-fence -->

<a id="from-python"></a>

## 在 Python 中使用

```python
from data import load_bloomberg_news, load_financial_phrasebank, load_fnspid

news = load_fnspid(symbols=["AAPL", "MSFT"], start_date="2020-01-01")
phrasebook = load_financial_phrasebank(agreement="100")
```

若缺少数据，加载函数会抛出 `DataNotFoundError` 异常，指出应查看哪个子目录的 README，并给出所需的完整下载命令。
