<a id="running-notebooks"></a>

# 运行笔记本

本指南介绍如何运行笔记本、使用案例研究，以及试验自己的交易策略。

---

<a id="two-ways-to-run"></a>

## 两种运行方式

本指南中的所有命令都要**在仓库根目录下**的终端提示符处输入。
根目录就是 `git clone` 创建的文件夹。在 macOS 或 Linux 上使用终端，
在 Windows 上使用 WSL2 Ubuntu 终端，切勿使用 PowerShell。唯一的例外已在文中标明：
Jupyter 地址要在网页浏览器中打开。
[开始之前](installation.md#before-you-begin)介绍了如何在各个平台上
打开终端。

<a id="option-a-docker-recommended"></a>

### 方案 A：使用 Docker（推荐）

Docker 通过 Docker Hub 上的预构建镜像，为各平台提供一致的运行环境。完成[安装](installation.md)后：

```bash
# 拉取镜像（只需一次，在 x86 上约 12 GB，在 ARM64 上约 3 GB）
docker compose pull ml4t

# 启动 Jupyter Lab。它会持续运行并在此显示日志，请保持运行。
docker compose up ml4t

# 直接运行笔记本，无须启动 Jupyter
docker compose run --rm ml4t python 11_ml_pipeline/01_ols_inference.py

# 用 GPU 运行笔记本（深度学习章节）
docker compose --profile gpu run --rm ml4t-gpu python 13_dl_time_series/01_core_architectures.py
```

保持 `docker compose up ml4t` 运行，在网页浏览器中打开 **http://localhost:8888**。
这是浏览器地址，不要在终端中输入。在 Windows 上，
即使命令是在 Ubuntu 中运行的，也请用平时使用的 Windows 浏览器打开该地址。
WSL2 会自动转发对 `localhost` 的访问。

Docker 可以运行全部 27 章和 9 个案例研究中的**所有**笔记本，不过其中少数
需要使用非默认配置，例如 `py312`、`benchmark` 或 `rapids`。

<a id="option-b-local-with-uv-advanced"></a>

### 方案 B：使用 uv 在本地运行（进阶）

[uv](https://docs.astral.sh/uv/) 是一款快速的 Python 包管理器，可自动管理虚拟环境。本地环境可以运行约 90% 的笔记本，少数笔记本需要 Docker：

| 只能用 Docker 运行的笔记本 | 原因 | 镜像 |
|----------------------|--------|-------|
| 第 05 章 `03_sigcwgan_signatures` | signatory（没有适用于 Python 3.14 的 wheel 包） | py312 |
| 第 09 章 `06_path_signatures` | signatory、esig（没有适用于 Python 3.14 的 wheel 包） | py312 |
| 第 10 章 `01_word2vec`、`02_asset_embeddings`、`03_sentiment_evolution` | gensim（没有适用于 Python 3.14 的 wheel 包） | py312 |
| 第 12 章 `10_shap_nlp_sentiment` | 在 Python 3.14 下与 shap 配合使用时，torch 存在 CUDA 缺陷 | py312 |
| 第 14 章 `06_conditional_autoencoder` | 在 Python 3.14 下与 shap 配合使用时，torch 存在 CUDA 缺陷 | py312 |
| 第 15 章 `06_fed_announcement_bsts` | tfcausalimpact（TFP BSTS，使用独立的 `/opt/bsts/bin/python`） | py312 |
| 第 02 章 `21_storage_benchmark_database` | 需要 benchmark 镜像和数据库服务 | benchmark |
| 第 12 章 `02_gbm_comparison`（GPU 部分） | RAPIDS cuML、LightGBM CUDA | rapids |

```bash
# 如果尚未安装 uv，先安装它
curl -LsSf https://astral.sh/uv/install.sh | sh
# 安装程序会将 uv 放在 ~/.local/bin 中，当前 shell 尚未将此目录加入路径。
# 现在加载它，否则后面的 `uv sync` 会报错：“uv: command not found”。
source $HOME/.local/bin/env        # 适用于 sh、bash、zsh；  fish 请使用 env.fish

# 克隆仓库
git clone https://github.com/stefan-jansen/machine-learning-for-trading.git
cd machine-learning-for-trading

# 复制环境配置模板。默认配置可以直接使用，开始时无须修改。
# 等学到需要 API 密钥的章节时，再回来填写。
cp .env.example .env

# 安装全部依赖。其中有 12 个依赖项需要从源代码编译，
# 因此必须先安装 C/C++ 编译器和 Python 头文件。参见
# docs/installation.md 中的“What you need before either path”（两种安装方式的共同准备工作）。
uv sync

# 运行一本笔记本
uv run python 11_ml_pipeline/01_ols_inference.py

# 也可以在仓库根目录启动 Jupyter Lab，然后打开它显示的网址
ML4T_DATA_PATH="${ML4T_DATA_PATH:-$PWD/data}" uv run jupyter lab
```

本地 Jupyter Lab 每次启动时都会生成一个访问令牌，
并打印带有该令牌的地址：

```
http://localhost:8888/lab?token=ef2600091d6010aa5e7f044172907ebf893f16f5d1aaa851
```

请在浏览器中打开这一整行地址。如果只打开 `http://localhost:8888`，页面只会提示你输入令牌。
在 Windows 上，服务器运行在 WSL2 中，浏览器不会自动打开，因此请将该 URL 复制到平时使用的
Windows 浏览器中。WSL2 会自动转发对 `localhost` 的访问。

`uv sync` 会安装 Jupyter Lab，无需单独安装。命令前缀 `ML4T_DATA_PATH` 为数据加载器提供
绝对路径。Jupyter 运行每个笔记本时，都以该笔记本所在的章节文件夹为工作目录。
如果没有这个前缀，数据加载器就会查找 `01_process_is_edge/data/…`，并报告
数据缺失。上面的写法会保留你已经导出的变量值，只有在你没有设置该变量时，才会使用仓库自带的
`data/`。如果数据集存放在其他位置，请在 shell 配置文件中导出相应路径。
仅在 `.env` 中设置还不够，因为 `uv run` 不会读取 `.env`。

**本地安装的平台说明：**
- 需要 **Python 3.14+**
- **GPU**：如果已安装 NVIDIA 驱动程序，PyTorch 会自动检测 CUDA
- **Apple Silicon**：大多数包都提供原生 ARM64 wheel 包。上面列出的 py312 笔记本无法在 ARM64 上运行，可查看已预先执行的 `.ipynb` 文件

---

<a id="your-first-notebook"></a>

## 运行你的第一个笔记本

使用 Docker 时，运行 `docker compose up ml4t` 启动 Jupyter Lab；使用本地环境时，
在仓库根目录运行 `ML4T_DATA_PATH="${ML4T_DATA_PATH:-$PWD/data}" uv run jupyter lab`。
启动后，在网页浏览器中打开相应地址：Docker 用户打开 **http://localhost:8888**，
本地用户打开服务器打印的带令牌的 URL。
左侧会显示仓库的文件树。在 Windows 上，请在 WSL2 Ubuntu 终端中
启动 Jupyter Lab，然后用平时使用的 Windows 浏览器打开该地址。

1. 在文件浏览器（左侧面板）中打开一个章节文件夹，例如
   `01_process_is_edge`，然后**双击**一个 `.ipynb` 文件将其打开。
2. 按 **Shift+Enter** 运行选中的单元格（运行后会移至下一个单元格），
   或从菜单选择**Run → Run All Cells（运行 → 运行所有单元格）**来运行整个笔记本。
3. 如果某个步骤要求执行 shell 命令（例如下载数据），
   请在 Jupyter Lab *内部*选择**File → New → Terminal（文件 → 新建 → 终端）**。这个终端
   已经位于容器内，当前目录是仓库根目录，所需软件也已全部安装。
   使用 Docker 时，请在这里运行本指南中的 `python …` 命令。
   直接输入 `python …` 即可（省略 `uv run` 前缀，因为容器中
   没有 `uv`）。

使用 Docker 时，**无需**另开终端窗口。
点击 Jupyter Lab 中的终端图标，即可在打开的终端里运行下文的命令。

**大多数笔记本需要预先下载数据，打开笔记本不会自动下载数据。**
如果缺少数据集，笔记本会停止运行并抛出 `DataNotFoundError` 异常，
异常信息会给出该数据集的下载命令。请先下载免费数据集。
批量下载命令见下文的[数据要求](#data-requirements)。无论在 Jupyter Lab 终端还是在自己的终端中，
运行的都是同一条命令。

---

<a id="notebook-format"></a>

## 笔记本格式

笔记本使用 **Jupytext 百分号格式**：以 `.py` 文件为准，`.ipynb` 由它生成。

```
11_ml_pipeline/
  01_ols_inference.py      # 源文件（编辑此文件）
  01_ols_inference.ipynb   # 生成的文件（在 Jupyter 中查看）
```

**查看**：在 Jupyter Lab 或 VS Code 中打开 `.ipynb` 文件，也可以在 GitHub 上查看（页面会显示运行输出）。

**运行**：在仓库根目录执行 `.py` 文件：

```bash
uv run python 11_ml_pipeline/01_ols_inference.py
# 或者
docker compose run --rm ml4t python 11_ml_pipeline/01_ols_inference.py
```

**重要**：请在仓库根目录运行 `.py` 笔记本。数据加载器以工作目录为基准解析 `data/`，
因此，如果在章节目录中运行，即使已经下载了数据集，加载器也会报告数据集缺失。
将 `ML4T_DATA_PATH` 设为绝对路径即可消除这一限制，
这也是上面的 Jupyter Lab 启动命令设置该变量的原因。

**在桌面环境中运行 `.py` 时，程序会打开图形窗口，等待你将其关闭。**
只要有显示设备可用，Matplotlib 就会选择交互式后端，
此时 `plt.show()` 会一直阻塞，直到窗口关闭。因此，命令执行到一半时看起来像是
卡住了，也没有任何提示。逐个关闭图形窗口即可继续运行，也可以按照下文
[无显示设备时运行](#headless-execution)中的方法执行，这样就不会弹出
任何窗口：

```bash
MPLBACKEND=Agg PLOTLY_RENDERER=json uv run python 01_process_is_edge/factor_regimes.py
```

这不影响 Jupyter Lab，其中的图形直接显示在笔记本内。使用 Docker 运行时也不受影响，
因为 Docker 环境没有显示设备，会自动选择
非交互式后端。

---

<a id="chapter-notebooks"></a>

## 章节笔记本

每章的目录都包含教学笔记本，用于演示书中的概念：

```
07_defining_the_learning_task/
  01_data_preprocessing.py       # 笔记本（Jupytext 源文件）
  01_data_preprocessing.ipynb    # 笔记本（Jupyter 格式，含输出结果）
  02_label_methods.py
  ...
  README.md                      # 本章概览与笔记本使用指南
```

这些笔记本各自独立。你可以按顺序运行一章中的笔记本，也可以直接运行感兴趣的任何一个。大多数章节笔记本只依赖已下载的数据，不依赖其他笔记本。

---

<a id="case-study-notebooks"></a>

## 案例研究笔记本

各案例研究将**同一套端到端研究流程**应用于不同市场，涵盖 ETF、加密货币永续合约、股票日内交易、期权、外汇、期货和股票因子面板数据。每个案例都是一条**流水线**：每个阶段都会写出供后续阶段使用的产物（标签、特征、预测、回测结果）。各阶段的程序都已写好，也可以扩展，读起来就像在跟随实际的研究过程。你可以从头到尾跑完一个案例，也可以打开任一阶段，加以修改，再从那里重新运行。

<a id="the-workflow"></a>

### 研究流程

所有案例研究都按相同的顺序推进，**每个研究环节都对应书中的章节**。不同案例的阶段*编号*有所不同，因为各市场涉及的模型家族不同（采用的深度学习架构有多有少，适用时还会用到潜在因子模型），但各案例的研究环节顺序完全一致：

| 研究环节 | 章节 | 主要工作 |
|-------|---------|--------------|
| 可行性 | 第 6 章 | 考察标的池广度、各时点的标的准入资格，以及给定持有期和成本下的交易可行性，设置滚动前推方案 |
| 标签 | 第 7 章 | 构建未来收益率标签和分类标签，按滚动前推方式划分数据 |
| 金融特征 | 第 8 章 | 构建动量、波动率、持有收益（carry）和横截面排名特征 |
| 基于模型的特征 | 第 9 章 | 通过滚动前推拟合提取 ARIMA、GARCH、HMM 特征及频谱特征 |
| 评估 | 第 7–9 章 | 用特征与标签之间的信息系数（IC）对所有构建的特征进行诊断 |
| 线性模型 | 第 11 章 | 建立岭回归 / LASSO / ElasticNet 基线，后续每个模型都必须超越这条基线 |
| 梯度提升 | 第 12 章 | 使用 Optuna 为 LightGBM 调参 |
| 表格数据深度学习 | 第 12 章 | 用 TabM / TabPFN 对表格数据进行深度学习建模 |
| 序列深度学习 | 第 13 章 | 使用 LSTM、TCN、TSMixer、PatchTST（架构因市场而异） |
| 潜在因子 | 第 14 章 | 使用 PCA、IPCA、自编码器、SDF（视适用情况而定） |
| 因果 DML | 第 15 章 | 使用双重机器学习检验：信号对收益有因果影响，还是反映了混杂因素？ |
| 模型分析 | 第 11–15 章 | 比较不同模型家族的 IC，考察各折之间的稳定性以及结果对检查点的敏感性 |
| 回测 | 第 16 章 | 模拟策略，并以等权重基准为对照进行证伪检验 |
| 投资组合 | 第 17 章 | 按评分加权、风险平价、波动率倒数加权、MVO、HRP、保形配置 |
| 成本 | 第 18 章 | 考察交易成本对策略优势的影响 |
| 风险 | 第 19 章 | 在头寸层面设置止损、跟踪止损和按时间退出的规则 |
| 策略分析 | 第 20 章 | 端到端评估：IC、夏普比率、策略优势在计入成本后能否保留，以及留出集表现 |

每个案例研究的 `README.md` 都按上述对应关系列出了各阶段的具体文件。要查看某个案例有哪些阶段，可以列出其目录内容：

```bash
ls case_studies/etfs/        # 01_feasibility_analysis.py … 20_strategy_analysis.py
```

<a id="running-a-case-study-end-to-end"></a>

### 从头到尾运行一个案例研究

在仓库根目录按顺序运行各阶段。以 ETF 案例研究为例（阶段 `01`–`18`）：

```bash
# 界定交易问题、设定标签、构建特征并评估（第 6–9 章）
uv run python case_studies/etfs/01_feasibility_analysis.py
uv run python case_studies/etfs/02_labels.py
uv run python case_studies/etfs/03_financial_features.py
uv run python case_studies/etfs/04_model_based_features.py
uv run python case_studies/etfs/05_evaluation.py

# 训练模型：可选择任一模型家族，也可全部运行（第 11–15 章）
uv run python case_studies/etfs/06_linear.py
uv run python case_studies/etfs/07_gbm.py
# … 08_tabular_dl, 09_dl_lstm, 10_dl_tsmixer, 11_latent_factors, 12_causal_dml
uv run python case_studies/etfs/13_model_analysis.py

# 构建策略：回测、投资组合、成本、风险和综合分析（第 16–20 章）
uv run python case_studies/etfs/14_backtest.py
uv run python case_studies/etfs/15_portfolio_management.py
uv run python case_studies/etfs/16_risk_management.py
uv run python case_studies/etfs/17_costs.py
uv run python case_studies/etfs/18_holdout_predictions.py
uv run python case_studies/etfs/19_holdout_backtest.py
uv run python case_studies/etfs/20_strategy_analysis.py
```

每个阶段都会检查所需的产物。如果有产物缺失，程序会提示你先运行前面的哪个阶段，因此你随时都可以从中途接着运行。

<a id="how-a-case-study-is-configured"></a>

### 如何配置案例研究

超参数网格和策略常量没有写在各阶段的文件里。每个阶段在运行时
从三层配置中读取这些设置：

| 文件 | 定义的内容 |
|---|---|
| `case_studies/{cs}/config/setup.yaml` | 交易问题 - 投资标的范围、决策频率、默认交易执行设置、成本、标签、前向滚动划分，以及第 16–19 章的参数搜索网格 |
| `case_studies/{cs}/config/training/{label}.yaml` | 训练清单 - 按模型家族列出针对该标签运行的模型配置名称 |
| `case_studies/config/{model_type}/{name}.yaml` | 预设 - 一个配置名称对应的一组超参数，各案例研究共用 |

[`case_studies/RUN_LOG.md`](../case_studies/RUN_LOG.md#configuration-flow) 说明了这三层配置，
以及如何根据配置内容生成用于寻址的哈希值。
下文的[实验](#experimenting-without-changing-the-release-baseline)一节介绍具体操作：
要做某项改动，应编辑哪个文件，以及如何在不改动发布版基线的情况下
运行修改后的配置。

<a id="the-run-log"></a>

### 运行日志

每个案例研究都有自己的**运行日志**（`run_log/`），记录每次模型训练、每组预测、每项因果效应估计和每次回测。书中讨论的所有指标，包括 IC 值、夏普比率和回撤等，都以 SQLite 目录数据库 `run_log/registry.db` 为唯一权威来源。

数据库模式和查询 API 见 [`case_studies/RUN_LOG.md`](../case_studies/RUN_LOG.md)。

<a id="pre-computed-results-download-artifacts"></a>

### 预先计算的结果（下载产物）

从头到尾运行一个案例研究可能需要几小时甚至几天。发布的产物包含全部九个案例研究的
完整注册运行日志。每个案例都可单独下载，因此可以只选需要的案例。
建议从 `etfs`（33 MB）开始，书中对这个案例的讲解最为细致。

| 案例研究 | 下载大小 |
|---|---:|
| `etfs` | 33 MB |
| `cme_futures` | 37 MB |
| `fx_pairs` | 41 MB |
| `sp500_options` | 42 MB |
| `crypto_perps_funding` | 43 MB |
| `sp500_equity_option_analytics` | 44 MB |
| `us_firm_characteristics` | 56 MB |
| `nasdaq100_microstructure` | 1.1 GB |
| `us_equities_panel` | 1.6 GB |

最后两个下载包较大，因为它们使用的高频面板数据横截面很宽。仅一组基于 NASDAQ 分钟 K 线的预测结果
就约有 80 MB。这两个案例的产物数量与其他案例相当。

```bash
# 下载全部 9 个案例研究的发布文件（总计约 3.1 GB）
uv run python scripts/download_artifacts.py

# 单独下载一个案例研究
uv run python scripts/download_artifacts.py --cs etfs

# 查看已安装的内容
uv run python scripts/download_artifacts.py --list
```

下载程序会先校验归档包及其中的每个文件，再以原子操作安装
`case_studies/{cs}/run_log/`。如果下载中断或下载的文件损坏，已有的运行日志
会保持原样。安装后的基线为只读，包含以下内容：

- **`registry.db`** - 存储已采纳的指标及其来源信息的数据库
- **训练产物** - 已注册的模型规格、系数、提升模型、检查点和曲线
- **预测** - 注册表引用的所有已保存的验证集和留出集预测结果
- **回测** - 运行生成并注册的所有收益、交易、权重和配置文件
- **发布元数据** - 来源标识、范围记录和每个文件的校验和

有了这些产物，你可以：

1. **立即浏览结果** - 分析笔记本会直接加载指标和已保存的产物。
2. **追溯结果** - 根据注册表中的哈希值，可以准确定位后续阶段使用的预测和回测文件。
3. **选择性复现** - 在独立实验中重新运行选定的模型，无须重新训练参数搜索中的全部模型。
4. **安全比较** - 从发布的运行日志出发进行比较，无须修改下载的基线。

维护者另有一份归档，其中还保留了注册表的历史备份和已过时的缓存。读者运行案例时无需使用
这些文件，因此发布包未收录它们。

<a id="why-a-fresh-run-may-not-match-the-published-numbers-exactly"></a>

### 为什么重新运行的数值可能与书中公布的数值略有不同

发布的产物是一份快照，记录了本书付印时流水线生成的结果。
如果你自行重新运行某个阶段，得到的数值与保存的数值略有差异是正常的。

- **代码在持续改进。** 本书出版后，仓库仍有人维护。笔记本中的错误不断得到修复，
  实现细节也在持续改进。快照生成之后的修复会改变重新运行得到的数值。
  已发布的注册表不会随每次修改而重新生成。
- **硬件和软件库存在差异。** GPU 训练无法逐位复现，软件库版本、
  BLAS 后端，以及使用 CPU 还是 GPU 执行，都会使结果略有变化。
- **市场数据会修订。** 数据供应商会修订历史数据。今天下载的数据与发布版所用的数据
  可能无法逐字节完全一致。

这类差异通常很小，不会改变结论。本书的论点依据的是结果呈现的*规律*：
哪些模型家族有效，层层筛选会使表面业绩打多少折扣，成本在哪些环节侵蚀收益。
这些论点并不依赖某个精确到小数点后三位的夏普比率。请将公布的数值视为一次参考运行的结果，
无须要求重新运行时得到完全相同的数值。

如果重新运行的差异足以改变结论，而不只是改变小数位上的数字，
就值得提交 issue 报告这个问题。

---

<a id="experimenting-without-changing-the-release-baseline"></a>

## 在不更改发布版基线的情况下做实验

在更改配置或运行训练、回测阶段之前，先为已安装的产物创建可写副本。
产物包只安装注册表（`run_log/`），因此要先生成模型阶段所需的建模数据集
（`features/`、`labels/`），再创建实验，并在该实验中运行修改后的阶段：

```bash
# 1. 生成建模笔记本所需的数据集，将 features/ 和
#    labels/ 写入案例研究目录（已有的文件可以跳过）。
uv run python case_studies/etfs/02_labels.py
uv run python case_studies/etfs/03_financial_features.py
uv run python case_studies/etfs/04_model_based_features.py

# 2. 将已安装的结果文件和配置复制到可写的实验目录，保留一份快照。
uv run python scripts/create_experiment.py \
  --cs etfs \
  --output /tmp/ml4t-etf-experiment

# 3. 在实验目录修改配置（见下文），然后使用这份配置运行相应阶段。
ML4T_OUTPUT_DIR=/tmp/ml4t-etf-experiment \
  uv run python case_studies/etfs/07_gbm.py
```

初始化命令会把所有已生成且可用的前置文件**以及该案例研究的 `config/`
目录树**复制到实验目录中，将发布版标记改为基线标记，并仅将副本设为可写。
`ML4T_OUTPUT_DIR` 将配置读取和注册表新增记录的写入都指向
`/tmp/ml4t-etf-experiment/`，因此你可以**在实验目录中**更改配置，下载的发布版保持原样。
请在该目录中编辑配置，而不是在模型笔记本中编辑。笔记本没有内嵌超参数网格，
而是从下文介绍的配置系统中读取网格。

<a id="try-different-model-hyperparameters"></a>

### 尝试不同的模型超参数

GBM 的超参数网格并非定义在 `07_gbm.py` 的 `PARAM_GRID` 中。它由
`config/training/{label}.yaml` 中 `gbm:` 键下的预设名称列表定义。每个名称都对应一个预设文件，
文件路径为 `case_studies/config/lgb/{name}.yaml`，其中保存着实际使用的 LightGBM 参数。要更改网格，
请**在实验目录中**编辑这些文件：

```bash
# 在搜索网格中增删配置（在 `gbm:` 下每行写一个预设名称）：
$EDITOR /tmp/ml4t-etf-experiment/etfs/config/training/fwd_ret_21d.yaml

# 更改预设的超参数，或新增预设文件：
$EDITOR /tmp/ml4t-etf-experiment/config/lgb/leaves_63_mse.yaml

# 如果所安装的 LightGBM 不支持 CUDA，可以在 CPU 上运行
# （在实验目录的 setup.yaml 中设置 modeling.gbm.device: cpu）：
$EDITOR /tmp/ml4t-etf-experiment/etfs/config/setup.yaml

ML4T_OUTPUT_DIR=/tmp/ml4t-etf-experiment \
  uv run python case_studies/etfs/07_gbm.py
```

对于注册表副本中尚未收录的每项配置，系统都会按该配置训练模型，并在副本中为其登记一个唯一的哈希值。
分析笔记本会自动读取注册表中的每个哈希值。

**每个**模型族都使用这两类配置文件，GBM 也不例外。每个阶段读取所属模型族键下的列表，
再按列表中的名称到共享预设目录中查找相应文件。各阶段从列表中选取预设运行的规则有所不同，
因此请在添加预设前查看下表最后一列：

| `config/training/{label}.yaml` 中的模型族键 | 预设所在目录 | 读取预设的 ETF 案例阶段 | 实际运行的预设 |
|---|---|---|---|
| `linear` | `config/{ols,ridge,lasso,elastic_net,logistic}/` | `06_linear.py` | 全部 |
| `gbm` | `config/lgb/` | `07_gbm.py` | 全部 |
| `tabular_dl` | `config/tabm/` | `08_tabular_dl.py` | 全部 |
| `deep_learning` | `config/{lstm,tcn,tsmixer,nlinear,patchtst,nbeats}/` | `09_dl_lstm.py`、`10_dl_tsmixer.py` | 仅运行 `params.architecture` 与相应阶段的架构（分别为 `lstm`、`tsmixer`）匹配的预设，其余均跳过。因此，ETF 案例不会运行 `tcn`、`nlinear`、`patchtst` 或 `nbeats` 的任何预设 |
| `latent_factors` | `config/{pca,ipca,cae,sae,sdf}/` | `11a_pca.py` … `11e_supervised_autoencoder.py` | 每个笔记本按固定的模型名称选取一个预设运行。`11_latent_factors.py` 是列出已登记结果的索引，不执行训练 |
| `causal_dml` | `config/dml/` | `12_causal_dml.py` | 仅运行列表中的第一项 |

**有些阶段会覆盖所加载的预设值。** 如果笔记本中的常量优先，
就应修改该常量，而不是修改预设：

| 阶段 | 忽略的预设参数 | 实际采用的设置 |
|---|---|---|
| `09_dl_lstm.py`、`10_dl_tsmixer.py` | `n_epochs`、`batch_size`、`params.lookback` | 阶段中的 `N_EPOCHS`、`BATCH_SIZE`、`LOOKBACK` |
| `08_tabular_dl.py` | `n_epochs`、`batch_size` | 阶段中的 `N_EPOCHS`、`BATCH_SIZE` |
| `11c_conditional_autoencoder.py`、`11e_supervised_autoencoder.py` | `n_epochs` | 阶段中的 `N_EPOCHS = 50` |
| `12_causal_dml.py` | `n_folds`、`n_placebo`、`max_samples`、`seed` | 该阶段参数单元格中的设置 |
| 在 CPU 上运行的 `07_gbm.py` | `params.seed` | 运行时的随机种子，在 `case_studies/utils/gbm.py` 中应用 |

其他潜在因子阶段不受影响。PCA 和 IPCA 没有训练轮数设置，SDF 预设则声明了
`n_epochs_unc`、`n_epochs_moment` 和 `n_epochs_cond`，相应阶段会原样传递这些参数。

表中最后一项在阶段文件的下一层代码中生效，因此单看 `07_gbm.py` 无法发现这处覆盖。
表中列出的是我们目前发现的情况，未必完整。这种优先级是一个已知缺陷，并非有意设计，
已列入后续版本的跟踪事项。如果修改似乎没有效果，
请检查阶段代码是否在 `load_configs` 之后又给你修改的键赋了值。

**添加新预设。** 将一个 YAML 文件放入对应模型类型的目录，并在配置列表中写入其不含扩展名的文件名。
无需其他设置。`family` 和 `library` 由目录名决定，因此放在
`config/lgb/` 中的文件自然就定义了一次 LightGBM 运行。

```bash
cp /tmp/ml4t-etf-experiment/config/lgb/leaves_63_mse.yaml \
   /tmp/ml4t-etf-experiment/config/lgb/leaves_127_mse.yaml
$EDITOR /tmp/ml4t-etf-experiment/config/lgb/leaves_127_mse.yaml   # num_leaves: 127
$EDITOR /tmp/ml4t-etf-experiment/etfs/config/training/fwd_ret_21d.yaml   # 添加：- leaves_127_mse
```

**何时会生成新的哈希值。** 每次运行都由其配置解析后的规格所对应的哈希值标识。
遇到注册表中没有的配置时，系统会按该配置训练模型，并以新的哈希值登记结果。重新运行未更改的配置时，
则会复用已存储的结果。这样，同一个实验就可以不断积累你的配置变体，并与发布版中的变体直接比较。
有两点需要注意。阶段从未调用的预设不会实际运行，因此也不会生成哈希值。
此外，哈希值是缓存键，不记录训练时实际采用了哪些设置，因此不能凭“出现了新的哈希值”
来确认模型确实收到了覆盖后的参数值。计算哈希值具体使用哪些输入，
见 [`case_studies/RUN_LOG.md`](../case_studies/RUN_LOG.md#configuration-flow)。

<a id="try-a-different-backtest-configuration"></a>

### 更换回测配置

交易成本和各阶段选取的配置数量都写在实验目录的 `etfs/config/setup.yaml` 中。`14_backtest.py` 里没有相应的变量。已有一组预测后，可以直接调整这两项并比较结果：

- `costs.*` 控制交易成本模型，包括每股手续费和买卖价差。
- `backtest.sweep.top_n_predictions` 指定每个阶段允许多少个模型配置进入下一阶段。

`decision.cadence` 也在这个文件里，但修改它还要多做一步。你可以直接沿用已有预测，无须重新训练。回测会按新的决策频率使用预测，并用新的哈希值登记结果。不过，`labels.rebalance_step` 会根据决策频率减少决策日期，以免持有期相互重叠。它属于[下文所述](#declarations-that-always-come-from-the-repository)的几项固定从仓库读取的设置。修改频率时，也要在仓库中为它设定匹配的值，否则它就不适用于新的频率。

`14_backtest.py` 的参数单元格提供 `TOP_K`、`MAX_SYMBOLS`、`TOP_N_PREDICTIONS` 和 `FORCE_REBACKTEST`，用于限定此次回测的范围。它们决定回测哪些对象，策略本身的经济参数由前述配置文件控制。本笔记本始终在**验证集**上运行回测，参数搜索也在这一划分上筛选配置。留出的测试集要到分析阶段才使用，届时只对最终选出的配置评估一次。因此，请勿改变 `SPLIT` 变量的用途，在这里对留出集做回测。

```bash
$EDITOR /tmp/ml4t-etf-experiment/etfs/config/setup.yaml   # 编辑 costs / backtest.sweep

ML4T_OUTPUT_DIR=/tmp/ml4t-etf-experiment \
  uv run python case_studies/etfs/14_backtest.py
```

<a id="compare-your-experiments"></a>

### 比较实验结果

运行分析笔记本时指定同一个输出根目录，这样它就会读取复制到实验目录的注册表：

```bash
ML4T_OUTPUT_DIR=/tmp/ml4t-etf-experiment \
  uv run python case_studies/etfs/20_strategy_analysis.py
```

<a id="declarations-that-always-come-from-the-repository"></a>

### 始终从仓库读取的方法设置

下面四个 `setup.yaml` 配置项规定了研究方法，通常应保持原样。即使 `ML4T_OUTPUT_DIR` 指向实验目录，程序也会从仓库副本读取这些值，因此修改实验副本不会生效。如果确实要更改仓库里的任何一项，请从空的 `run_log/` 开始。上述四项都没有参与 `backtest_hash` 的计算，使用旧值计算的记录会保留原哈希值并被复用，两套方法算出的结果就会悄无声息地混在同一个注册表中。最后单列的 `config/backtest/base.yaml` 有不同的处理方式。

- `labels.rebalance_step` 指定一笔交易后要向前跨过多少个预定决策时点，才能避免持有期重叠。它由决策频率和标签涵盖的期限共同决定，因此要为每个标签显式声明，运行时不会推断。
- `labels.classification_eval_label` 指定计算交易盈亏时用哪一个连续收益率替代分类目标，仅用于分类案例的回测。
- `universe.cost_feasible` 是为各个数据划分预先固定的标的清单，供 `cost_feasible` 标的池筛选器使用。这份清单是 `case_studies/nasdaq100_microstructure/_build_cost_feasible_universe.py` 的计算*结果*，已经提交到仓库。每个窗口的筛选依据都严格取自窗口开始之前，因此不会引入前视偏差。
- `backtest.sweep.htm_cost_cascade.liquid_quantile` 指定 `liquid` 标的池筛选器的分位数阈值，用于选出买卖价差最小的一组标的。**请将它固定为 0.20。** 各处代码的取值方式并不一致。共用的运行时筛选器读取仓库里的值，第 18 章的逐级筛选笔记本则会读取实验配置，因此修改实验副本只会改变该笔记本*报告*的内容。此外，`sp500_options` 的两个阶段会先按代码中写死的 0.20 筛选，即使配置了更大的值，也不能扩大入选范围。要让这个参数真正可以调节，所有读取它的代码都必须使用同一个值，并把这个值纳入哈希计算。
- `config/backtest/base.yaml` 是回测引擎的预设，也是上述规则的例外。请将其视为只读文件。其中的引擎字段*会*参与 `backtest_config` 的哈希计算，因此修改仓库副本会产生新的哈希值，不会悄悄复用旧记录。不过，只有部分功能固定使用仓库副本。引擎读取仓库副本，价格加载器却会查阅实验副本，决定是否读取买价和卖价列。这样一来，编辑实验副本可能改变载入的数据，甚至导致加载失败，而引擎运行的配置仍然不变。

---

<a id="data-requirements"></a>

## 数据要求

笔记本使用的数据集需要先下载。完整的数据指南见 [`data/README.md`](../data/README.md)。

**用免费数据快速开始：**

```bash
# 使用 uv 的本地环境：
uv run python data/etfs/market/download.py       # ETF 数据（来自 Yahoo Finance，无需 API 密钥）
uv run python data/download_all.py --free-only   # 所有免费数据集
```

**通过 Docker 运行时**，在 Jupyter Lab 的终端（**File → New → Terminal，即“文件 → 新建 → 终端”**）运行*相同的*命令，但去掉 `uv run` 前缀。通过 Docker 运行时，使用的是容器里的 Python，无须调用主机上的 Python：

```bash
python data/etfs/market/download.py
python data/download_all.py --free-only
```

<a id="two-env-lines-you-will-meet-before-any-api-key"></a>

### 配置 API 密钥前会遇到的两行 `.env` 设置

这两项都不是密钥，也都免费，但任何一项为空，都会让用到它的笔记本停止运行。
安装步骤中没有提到这两项设置。

- **`EDGAR_IDENTITY`** — 填写你本人的姓名和电子邮箱，例如
  `EDGAR_IDENTITY=Jane Doe jane@example.org`。美国证券交易委员会（SEC）要求每个 EDGAR 请求都使用真实的
  `User-Agent`，并会屏蔽占位邮箱地址，因此无需注册。
  有三个笔记本会实时访问 EDGAR，未设置此项就无法运行：
  第 04 章的 `02_sec_filing_explorer` 和 `14_text_data_extraction`，以及
  第 22 章的 `01_sec_filing_pipeline`。`form4_download.py` 和
  `filings_download.py` 两个脚本也是如此。其余使用 SEC 数据的笔记本都读取
  已提交到仓库的数据快照，无需额外设置。
- **`ML4T_DATA_PATH`** — 保持这行的注释状态。默认使用本仓库的
  `data/` 文件夹，适用于所有章节。只有在将数据集存放在另一块驱动器上时，
  才需要设置此项。

在本地运行时，对 `.env` 的修改会在下次重启内核时对笔记本生效
（**Kernel → Restart Kernel**，即“内核 → 重启内核”），因为内核只在启动时读取一次 `.env`。
使用 Docker 时，Compose 会在创建容器时读取 `.env`，
因此请先停止 Jupyter Lab（在运行它的终端中按 `Ctrl-C`），然后再次运行
`docker compose up ml4t`。**只运行 `docker compose restart` 不够**：
经验证，该命令会沿用创建容器时的环境重启现有容器，
因此旧值仍然有效。

有些数据集确实需要 API 密钥（同样在 `.env` 中设置）：
- **OANDA**（外汇货币对）：可从 [oanda.com](https://www.oanda.com/) 免费获取 API 密钥
- **NASDAQ Data Link**（美国股票）：可从 [data.nasdaq.com](https://data.nasdaq.com/) 免费获取 API 密钥
- **Databento**（CME 期货）：在 [databento.com](https://databento.com/) 注册可获 125 美元免费额度

**AlgoSeek**（纳斯达克 100 指数成分股分钟 K 线、标普 500 期权链、纳斯达克 100 指数成分股逐笔成交与报价数据）
无需密钥或账户。请从
[algoseek.com/ml-for-trading](https://algoseek.com/ml-for-trading/) 下载压缩包。两个较大的压缩包只需转换一次，
逐笔数据只需解压，详见 [AlgoSeek 数据集](../data/README.md#algoseek-datasets)。
本书使用的第四个 AlgoSeek 数据集是标普 500 成分股日 K 线，已随本仓库提供，
无需另行下载或配置。

---

<a id="accelerated-execution-with-papermill"></a>

## 使用 Papermill 加速运行

每个笔记本都有一个**参数单元格**（`# %% tags=["parameters"]`），其中的生产环境默认值就是读者在书中看到的取值。[Papermill](https://papermill.readthedocs.io/) 可以注入新值来覆盖默认值，缩小数据范围、减少训练轮数或缩小资产池，使笔记本的运行时间从几小时缩短到几分钟。

<a id="how-it-works"></a>

### 工作原理

1. 参数单元格定义生产环境使用的参数值：
   ```python
   # %% tags=["parameters"]
   MAX_SYMBOLS = 0      # 0 表示使用全部标的（生产环境）
   N_EPOCHS = 500
   START_DATE = "2006-01-01"
   ```

2. Papermill 在带标签的单元格之后*注入*一个新单元格，覆盖选定的参数值：
   ```python
   # 由 Papermill 注入
   MAX_SYMBOLS = 15     # 减少标的数量以加快运行
   N_EPOCHS = 2
   ```

3. 笔记本代码只读取最终生效的值（即覆盖后的值）。**每次都执行相同的代码路径**，没有 `if TEST:` 分支。

<a id="running-a-single-notebook-with-overrides"></a>

### 覆盖参数运行单个笔记本

```bash
# 使用缩减后的参数运行（输出写入 /dev/null）
uv run papermill 11_ml_pipeline/01_ols_inference.ipynb /dev/null \
    --cwd . -k python3 \
    -p MAX_SYMBOLS 15 \
    -p N_EPOCHS 2

# 也可以保存执行过的笔记本
uv run papermill 11_ml_pipeline/01_ols_inference.ipynb /tmp/executed.ipynb \
    --cwd . -k python3 \
    -p MAX_SYMBOLS 15
```

`--cwd .` 指定笔记本运行时的工作目录。请保留该选项，并从仓库根目录运行
命令。数据加载器会根据工作目录解析 `data/`，
因此从其他目录运行会提示缺少数据集。

<a id="running-via-pytest-recommended"></a>

### 通过 pytest 运行（推荐）

测试套件从 `tests/overrides.yaml` 读取每个笔记本的参数覆盖值，适当调小相应参数，然后通过 Papermill 运行各个笔记本：

```bash
# 运行某章的所有笔记本
uv run pytest tests/test_chapter_notebooks.py -v -k "11_ml_pipeline"

# 运行指定的一本笔记本
uv run pytest tests/test_chapter_notebooks.py -v -k "01_ols_inference"

# 运行 ETF 案例研究的所有笔记本
uv run pytest tests/test_chapter_notebooks.py -v -k "etfs"

# 运行全部笔记本（使用缩减后的参数约需 2 小时）
uv run pytest tests/test_chapter_notebooks.py -v
```

<a id="override-configuration"></a>

### 配置参数覆盖值

测试使用的参数覆盖值在 `tests/overrides.yaml` 中定义，以笔记本路径为键：

```yaml
# 配置条目示例
11_ml_pipeline/01_ols_inference:
  timeout: 300
  parameters:
    MAX_SYMBOLS: 10
    MAX_TRAIN_ROWS: 5000

case_studies/etfs/07_gbm:
  timeout: 180
  parameters:
    MAX_FOLDS: 2
    MAX_SYMBOLS: 5
```

Papermill 把这些值注入一个新单元格，位置紧跟在笔记本的
`# %% tags=["parameters"]` 单元格之后。因此，笔记本必须在此后读取每个指定名称对应的变量，
并且不能在读取前改写它。否则，变量要么从未被使用，
要么其注入值在使用前就已被丢弃。
`tests/test_pm_helpers.py` 会拒绝不满足上述任一条件的名称。因此，如果参数名拼写有误或已被更改，
构建就会失败，笔记本也就不会在没有提示的情况下
按完整规模运行。

**针对本机自定义配置**：将 `tests/overrides.yaml` 复制为 `tests/overrides.local.yaml`（Git 会忽略此文件），然后调整超时时间或参数值。测试运行器会优先查找这个本地文件。

<a id="output-isolation"></a>

### 输出隔离

设置环境变量 `ML4T_OUTPUT_DIR` 后（`pytest` 会自动设置），笔记本的输出**以及模型配置和参数扫描配置的读取操作**都会重定向到该目录。这可以防止测试运行覆盖已训练的模型或回测结果等生产产物。由于配置也改从该目录读取，目标目录必须包含案例研究的配置。`pytest` 会自动将配置放入该目录；手动运行时，`create_experiment.py` 会创建隔离副本。要使用隔离目录运行某个阶段，包括事先生成模型阶段所需的 `features/`/`labels/`，请依次执行上文[在不更改发布基线的情况下进行实验](#experimenting-without-changing-the-release-baseline)中的命令。手动将 `ML4T_OUTPUT_DIR` 指向空目录会导致运行失败，因为其中缺少重定向后要读取的配置和建模数据集。

---

<a id="headless-execution"></a>

## 无显示器运行

要在没有显示器的环境中运行笔记本（例如在服务器或持续集成环境中），请设置两个
渲染器变量，然后从仓库根目录运行 `.py` 文件：

```bash
MPLBACKEND=Agg PLOTLY_RENDERER=json uv run python 11_ml_pipeline/01_ols_inference.py
```

---

<a id="troubleshooting"></a>

## 故障排查

<a id="no-module-named-utils"></a>

### 出现 “No module named 'utils'” 提示（找不到 utils 模块）

你是在子目录中运行的。请始终从仓库根目录运行：

```bash
# 错误的运行方式
cd 11_ml_pipeline && python 01_ols_inference.py

# 正确的运行方式
uv run python 11_ml_pipeline/01_ols_inference.py
```

<a id="edgar_identity-environment-variable-is-not-set"></a>

### 出现 “EDGAR_IDENTITY environment variable is not set” 提示

在仓库根目录下的 `.env` 文件里，找到 `EDGAR_IDENTITY=` 那一行，填入你本人的姓名和电子邮箱。这个值不是 API 密钥，也不需要注册。美国证券交易委员会（SEC）要求请求带有真实的 `User-Agent`，会拦截使用占位邮箱地址的请求。哪些笔记本需要这项设置、改动何时生效，见[在用到 API 密钥前会遇到的两行 `.env` 配置](#two-env-lines-you-will-meet-before-any-api-key)。

<a id="datanotfounderror-naming-a-dataset"></a>

### “DataNotFoundError” 提示中列出了数据集名称

这表示相应的数据集尚未下载。异常消息中会给出准确的下载命令，请从仓库根目录运行。使用 Docker 时，在 Jupyter Lab 的终端（**File → New → Terminal，即“文件 → 新建 → 终端”**）中运行，省略 `uv run` 前缀。在本地运行时，请使用自己的 shell。上文的[数据要求](#data-requirements)给出了批量下载免费数据集的命令。

<a id="missing-prerequisite-files"></a>

### 缺少前置步骤生成的文件

案例研究笔记本会检查先前步骤生成的文件。如果某个文件缺失，笔记本会告诉你应该先运行哪一本笔记本。

<a id="slow-notebooks"></a>

### 笔记本运行缓慢

一些训练模型的笔记本需要运行数分钟。耗时较长的笔记本会在执行过程中打印进度。如果要加快反复试验的速度，可以在每本笔记本开头的参数单元格中缩小数据范围。
