<a id="repository-conventions-for-code-review"></a>

# 代码审阅所依据的仓库约定

这是《机器学习交易》第三版（*Machine Learning for Trading, 3rd Edition*）的配套代码仓库。以下约定经过有意选择，适用于整个仓库。请在审阅时采用这些约定，符合约定的写法不应被标为缺陷。

<a id="prose-and-comment-style"></a>

## 正文与注释的风格

- **避免使用英文长破折号。** 仓库的正文、Markdown、文档字符串、图题和打印输出统一使用 ASCII 连字符（`-`）。仓库正在逐步移除英文长破折号（`—`）。同目录有文件仍用长破折号，而某个文件已改用连字符，说明后者的清理工作**已先完成**。不要为了与尚未清理的文件“保持一致”而建议恢复英文长破折号。

<a id="notebooks"></a>

## 笔记本

- 每份笔记本都由**配对的 `.py` 与 `.ipynb`** 组成，通过 [jupytext](https://jupytext.readthedocs.io/) 管理。`.py` 是源文件，`.ipynb` 由它生成。应编辑 `.py` 再运行 `jupytext --sync`，请勿直接手改 `.ipynb`。
- 已提交的 `.ipynb` 来自其配对 `.py` **在生产配置下的重新执行**，记录保存在 `metadata.ml4t_provenance`。单元格显示的是实际运行结果。
- 笔记本输出中**不得包含特定机器上的路径**，例如 `/tmp/...`、用户主目录或工作副本的绝对路径。应输出相对于仓库根目录的路径，例如 `output_path.relative_to(get_case_study_dir("etfs").parents[1])`。

<a id="data-schema"></a>

## 数据字段

- 标准字段为 **`symbol`**（实体标识符）和 **`timestamp`**（日频和日内等各种频率通用）。`cme_futures` 数据集特意使用 **`product`** 代替 `symbol`。请勿建议改名为 `asset`、`date`、`ticker` 或 `pair`。

<a id="results-and-dataframes"></a>

## 结果与数据表

- **模型、回测和策略结果的唯一权威来源是各案例中的 `run_log/registry.db`**。`results/*.json` 是已弃用的旧格式，不能将其视为权威结果。
- **优先使用 Polars。** DataFrame 操作使用 [Polars](https://pola.rs/)，pandas 只出现在与可视化工具衔接的环节。请勿建议将 Polars 代码改写成 pandas。

<a id="library-corrections"></a>

## 软件库修正

- 六个 `ml4t-*` 软件库提供生产使用的实现。如果拉取请求中的数值变化来自库内估计量的修正（如修复贝塔或相关系数的计算），这是**为保证计算正确而有意进行的改动**，不能视为原因不明的结果漂移。
