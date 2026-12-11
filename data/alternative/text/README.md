<a id="text-reference-corpora"></a>

# 文本参考语料库

本目录收录已公开发表的学术文本数据集，带有标注，可用来训练或评估自然语言处理模型。`sec/` 收录的是本项目整理的申报文件，`news/` 收录的是我们为之建立镜像的新闻档案。

<a id="datasets"></a>

## 数据集

| 语料库 | 规模 | 用途 | 加载函数 |
| --- | --- | --- | --- |
| Financial Phrasebank（Malo 等，2014） | 约 2,300–4,800 个句子，取决于标注者的一致程度 | 情感分类基准 | `load_financial_phrasebank` |

<a id="on-disk-layout"></a>

## 磁盘目录结构

```
$ML4T_DATA_PATH/alternative/text/financial_phrasebank/
├── sentences_allagree.parquet    # 100% agreement, ~2,264 rows (default)
├── sentences_75agree.parquet     # ~3,453 rows
├── sentences_66agree.parquet     # ~4,217 rows
└── sentences_50agree.parquet     # ~4,846 rows
```

<!-- ml4t-zh-fence:d79c6827064f6a8d -->
**围栏内容（中文对照）**

```text
$ML4T_DATA_PATH/alternative/text/financial_phrasebank/
├── sentences_allagree.parquet    # 标注一致率 100%，约 2,264 行（默认）
├── sentences_75agree.parquet     # 约 3,453 行
├── sentences_66agree.parquet     # 约 4,217 行
└── sentences_50agree.parquet     # 约 4,846 行
```
<!-- /ml4t-zh-fence -->

总磁盘占用不足 500 KB。首次加载会从 Hugging Face 下载一次，约需 1-2 秒。

## Financial Phrasebank

这是一个用于学术研究的情感分类基准。人工标注者将财经新闻中的句子标为正面、中性或负面。数据集按标注一致率公布了四个版本（100%、75%、66%、50%）；其中 `allagree` 子集的一致性最高、最为可靠，但样本也最少。

**许可**：知识共享“署名－非商业性使用－相同方式共享”3.0（`CC BY-NC-SA 3.0`）。可以免费用于学术和非商业研究，须注明 Malo 等人（2014）的出处。

<a id="download"></a>

### 下载

```bash
# The loader downloads from HuggingFace on first call; no manual step required.
uv run python -c "from data import load_financial_phrasebank; df = load_financial_phrasebank(); print(df.shape)"
```

<!-- ml4t-zh-fence:9b26c3fc100b1dc2 -->
**代码注释（中文对照）**

- 第 1 行：首次调用时加载函数会自动从 Hugging Face 下载，无须手动操作。
<!-- /ml4t-zh-fence -->

如需事先手动填充缓存，可使用以下代码：

```python
from huggingface_hub import hf_hub_download
import zipfile, polars as pl
from pathlib import Path

DATA = Path("$ML4T_DATA_PATH/alternative/text/financial_phrasebank")
zip_path = hf_hub_download("takala/financial_phrasebank",
                           "data/FinancialPhraseBank-v1.0.zip", repo_type="dataset")
label_map = {"negative": 0, "neutral": 1, "positive": 2}
rows = []
with zipfile.ZipFile(zip_path) as z, z.open(
    "FinancialPhraseBank-v1.0/Sentences_AllAgree.txt"
) as f:
    for line in f.read().decode("latin-1").strip().splitlines():
        sentence, label = line.rsplit("@", 1)
        rows.append({"sentence": sentence.strip(), "label": label_map[label.strip()]})
DATA.mkdir(parents=True, exist_ok=True)
pl.DataFrame(rows).write_parquet(DATA / "sentences_allagree.parquet")
```

<a id="loading"></a>

### 加载

```python
from data import load_financial_phrasebank

# Default: 100% agreement subset (most reliable, ~2,264 sentences)
df = load_financial_phrasebank(agreement="100")

# Or lower agreement levels for more training data
df = load_financial_phrasebank(agreement="50")
```

<!-- ml4t-zh-fence:7db065d3dc7d92eb -->
**代码注释（中文对照）**

- 第 3 行：默认使用标注一致率为 100% 的子集（最可靠，约 2,264 个句子）
- 第 6 行：也可以降低一致率门槛，以获得更多训练数据
<!-- /ml4t-zh-fence -->

**参考文献**：Malo, P., Sinha, A., Korhonen, P., Wallenius, J., & Takala, P.（2014）。《好债务还是坏债务？识别经济文本的语义倾向》（*Good debt or bad debt: Detecting semantic orientations in economic texts.*）。Journal of the Association for Information Science and Technology，65(4)。

<a id="consumers"></a>

## 使用该语料的示例

- 第 10 章笔记本 01（训练 word2vec）
- 第 10 章笔记本 03（情感分析方法的演进）
- 第 10 章笔记本 04（微调 Transformer）
