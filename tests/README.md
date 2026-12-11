<a id="notebook-test-suite"></a>

# 笔记本测试套件

仓库中的每份笔记本都使用 [Papermill](https://papermill.readthedocs.io/) 注入参数进行测试。测试与生产运行走同一条代码路径，只调整处理的数据规模。

---

<a id="quick-start"></a>

## 快速上手

```bash
# Run all environments (ml4t, gpu, py312, benchmark, neo4j)
./scripts/run_all_tests.sh

# Run one environment
./scripts/run_all_tests.sh ml4t

# Rerun everything (ignore already-passed)
./scripts/run_all_tests.sh --force

# Run a specific notebook via pytest
docker compose run --rm ml4t pytest tests/test_chapter_notebooks.py -v -k "01_timegan"

# Run locally (with uv)
uv run pytest tests/test_chapter_notebooks.py -v -k "11_ml_pipeline"
```

<!-- ml4t-zh-fence:2d8609ace40eb59e -->
**代码注释（中文对照）**

- 第 1 行：运行全部环境（ml4t、gpu、py312、benchmark、neo4j）
- 第 4 行：运行单个环境
- 第 7 行：全部重新运行，包括此前已通过的项目
- 第 10 行：通过 pytest 运行指定笔记本
- 第 13 行：使用 uv 在本地运行
<!-- /ml4t-zh-fence -->

---

<a id="how-it-works"></a>

## 工作原理

<a id="papermill-parameter-injection"></a>

### 通过 Papermill 注入参数

每份笔记本都有一个带 `# %% tags=["parameters"]` 标记的单元格，其中定义**生产环境的默认值**，也就是读者在书中看到的取值：

```python
# %% tags=["parameters"]
MAX_SYMBOLS = 0      # 0 = all symbols (production)
N_EPOCHS = 500
START_DATE = "2006-01-01"
```

<!-- ml4t-zh-fence:c467763d84bd77e3 -->
**代码注释（中文对照）**

- 第 1 行：参数单元格标记：%% tags=["parameters"]
- 第 2 行：0 表示使用全部标的（生产默认值）
<!-- /ml4t-zh-fence -->

测试期间，Papermill 在这个带标签的单元格后面创建一个**注入参数的单元格**，覆盖选定的值：

```python
# Injected by Papermill
MAX_SYMBOLS = 15     # Reduced for fast execution
N_EPOCHS = 2
```

<!-- ml4t-zh-fence:51e3e72eb639093f -->
**代码注释（中文对照）**

- 第 1 行：由 Papermill 注入
- 第 2 行：缩小规模以加快执行
<!-- /ml4t-zh-fence -->

后续代码只会读到最终生效的参数。**没有 `if TEST:` 分支**。实际执行的代码路径相同，只是使用较少的数据或迭代次数。

<a id="output-isolation"></a>

### 隔离测试输出

测试将 `ML4T_OUTPUT_DIR` 指向一个临时目录。笔记本的所有写入操作（`get_output_dir()`、`get_case_study_dir()`）都重定向到这里，避免覆盖生产环境中已训练的模型、回测结果等文件。

<a id="seeded-fixtures"></a>

### 预置的测试数据

从第 11 章起，下游笔记本需要上游流程输出的特征、标签和模型预测等数据。为了避免每次测试都运行完整流程，`tests/fixtures/seed_results.py` 会预先生成规模很小但字段结构正确的测试数据：

- 注册表数据库（`run_log/registry.db`），其中有形态接近实务的 training_runs、prediction_sets 和回测记录
- 特征 Parquet 文件（350 行 × 15 个标的）
- 标签 Parquet 文件（每个案例有 5 种标签）
- 预测 Parquet 文件（每个模型 200 行）

生成结果是确定的，且只在对应文件尚不存在时写入；已有的真实上游结果会优先使用。

---

<a id="test-data"></a>

## 测试数据

<a id="architecture"></a>

### 架构

测试需要两类数据：加载函数读取的**原始市场数据**，以及下游笔记本读取的**流程中间结果**。二者保存在同一个私有仓库，持续集成（CI）会自动检出。

```
~/ml4t/test-data/                  # Local clone of ml4t/third-edition-test-data (~2 GB private GitHub repo)
├── data/                          # Pre-subsampled raw data (553 MB)
│   ├── etfs/                      # 15 most liquid ETFs (full date range)
│   ├── crypto/                    # 5 largest perps
│   ├── futures/                   # 8 CME products
│   ├── fx/                        # 8 major pairs
│   ├── equities/                  # 50 US stocks, 3 NASDAQ-100 (minute bars)
│   │   ├── microstructure/        # Synthetic ITCH/LOB/MBO for Ch03
│   │   └── firm_characteristics/  # 200 most-observed per month
│   ├── factors/                   # Fama-French + AQR
│   └── manifest.json              # Symbol counts per dataset
│
└── intermediates/                 # Pre-computed pipeline outputs (301 MB)
    ├── etfs/                      # registry.db, features, labels, predictions
    ├── crypto_perps_funding/
    ├── ...                        # All 9 case studies
    └── _metadata.json             # Generation timestamp and parameters
```

<!-- ml4t-zh-fence:767073fb458254fe -->
**围栏内容（中文对照）**

```text
~/ml4t/test-data/                  # ml4t/third-edition-test-data 的本地克隆（约 2 GB 的 GitHub 私有仓库）
├── data/                          # 已预先抽样的原始数据（553 MB）
│   ├── etfs/                      # 流动性最好的 15 只 ETF，保留完整日期区间
│   ├── crypto/                    # 规模最大的 5 个永续合约
│   ├── futures/                   # 8 个 CME 品种
│   ├── fx/                        # 8 个主要货币对
│   ├── equities/                  # 50 只美国股票以及 3 只纳斯达克 100 成分股（分钟行情）
│   │   ├── microstructure/        # 第 03 章使用的合成 ITCH、LOB 和 MBO 数据
│   │   └── firm_characteristics/  # 每月选择观测数最多的 200 个标的
│   ├── factors/                   # 法玛–弗伦奇因子数据与 AQR 数据
│   └── manifest.json              # 各数据集的标的数量
│
└── intermediates/                 # 预先计算的流程输出（301 MB）
    ├── etfs/                      # registry.db、特征、标签和预测结果
    ├── crypto_perps_funding/
    ├── ...                        # 全部 9 个案例
    └── _metadata.json             # 生成时的时间戳和参数
```
<!-- /ml4t-zh-fence -->

**设计取舍：**

- **字段结构相同，标的数量较少**：加载函数无须改动。保留完整的日期范围，保证交叉验证的各个时间划分仍然有效。
- **预先计算中间结果**：从头运行全部 9 个案例的流程约需 25 分钟。预先计算一次并随测试数据提供结果，CI 就能集中检验各份笔记本。
- **以测试夹具补足缺失输入**：若缺少中间结果，或者新增笔记本需要尚未预先计算的数据，`seed_results.py` 会在运行测试时生成最小的占位数据。

<a id="running-tests-locally"></a>

### 在本地运行测试

**可以访问测试数据仓库时**，能获得完整的测试覆盖：

```bash
# Clone test data once
git clone git@github.com:ml4t/third-edition-test-data.git ~/ml4t/test-data

# Point tests at it
export ML4T_DATA_PATH=~/ml4t/test-data/data
export ML4T_OUTPUT_DIR=/tmp/ml4t-test-output

# Seed intermediates
mkdir -p $ML4T_OUTPUT_DIR
cp -r ~/ml4t/test-data/intermediates/* $ML4T_OUTPUT_DIR/

# Run tests
uv run pytest tests/test_chapter_notebooks.py -v -k "11_ml_pipeline"
```

<!-- ml4t-zh-fence:5f42c657919a4572 -->
**代码注释（中文对照）**

- 第 1 行：一次性克隆测试数据
- 第 4 行：将测试指向该数据目录
- 第 8 行：预置中间结果
- 第 12 行：运行测试
<!-- /ml4t-zh-fence -->

**没有测试数据仓库时**，可以运行其中一部分测试：

```bash
# Point at your production data
export ML4T_DATA_PATH=/path/to/your/data
export ML4T_OUTPUT_DIR=/tmp/ml4t-test-output

# Fixtures will be auto-generated for missing intermediates
uv run pytest tests/test_chapter_notebooks.py -v -k "01_ols_inference"
```

<!-- ml4t-zh-fence:464df1cc6e601ddc -->
**代码注释（中文对照）**

- 第 1 行：指向生产数据目录
- 第 5 行：缺少中间结果时将自动生成相应的测试数据
<!-- /ml4t-zh-fence -->

<a id="regenerating-test-data"></a>

### 重新生成测试数据

数据结构或流程逻辑发生变化时，可按以下方式重新生成测试数据：

```bash
# 1. Subsample raw data
uv run python tests/create_test_data.py --output ~/ml4t/test-data

# 2. Generate pipeline intermediates (runs all 9 case studies, ~25 min)
ML4T_DATA_PATH=~/ml4t/test-data/data \
ML4T_OUTPUT_DIR=~/ml4t/test-data/intermediates \
  uv run python tests/_internal/generate_intermediates.py

# 3. Commit and push to test-data repo
cd ~/ml4t/test-data && git add -A && git commit -m "regenerate test data"
```

<!-- ml4t-zh-fence:98c25e34fd7ffe6e -->
**代码注释（中文对照）**

- 第 1 行：1. 对原始数据抽取子样本
- 第 4 行：2. 生成流程中间结果（运行全部 9 个案例，约需 25 分钟）
- 第 9 行：3. 提交并推送到测试数据仓库
<!-- /ml4t-zh-fence -->

---

<a id="environments"></a>

## 运行环境

每份笔记本都通过 `overrides.yaml` 中的 `docker_env` 指定一个 Docker 环境。

| 环境 | Docker 服务 | 笔记本数 | 提供的功能 |
|-------------|---------------|-----------|-----------------|
| `ml4t` | `ml4t` | 约 410 | CPU，全部 Python 软件包 |
| `gpu` | `ml4t-gpu` | 约 31 | NVIDIA GPU（PyTorch CUDA） |
| `py312` | `py312` | 约 10 | gensim、signatory、esig、tfcausalimpact（Python 3.12） |
| `benchmark` | `benchmark` 加数据库服务 | 2 | TimescaleDB、ClickHouse、QuestDB、InfluxDB |
| `neo4j` | `ml4t` 加 Neo4j 服务 | 7 | Neo4j 图数据库 |

未另行标记的笔记本使用 `ml4t`。组合环境标签（例如 `docker_env: ml4t+neo4j+gpu`）要求同时具备列出的全部服务。

测试运行脚本（`scripts/run_all_tests.sh`）依次处理每种环境，在各环境中只运行分配给它的笔记本。

---

<a id="override-format"></a>

## 覆盖配置的格式

每份笔记本的专用配置位于 `tests/overrides.yaml`：

```yaml
11_ml_pipeline/01_ols_inference:
  timeout: 300             # Max seconds before test is killed
  parameters:              # Papermill parameter overrides
    MAX_SYMBOLS: 10
    MAX_TRAIN_ROWS: 5000

case_studies/etfs/07_gbm:
  timeout: 180
  parameters:
    MAX_FOLDS: 2
    MAX_SYMBOLS: 5

26_mlops_governance/05b_feast_live:
  skip: true               # Never runs
  skip_reason: "Requires Feast feature server"
```

<!-- ml4t-zh-fence:d52f10127eff6c17 -->
**代码注释（中文对照）**

- 第 2 行：测试被强制终止前允许的最长秒数
- 第 3 行：Papermill 参数覆盖设置
- 第 14 行：始终跳过
<!-- /ml4t-zh-fence -->

**配置字段：**

| 字段 | 默认值 | 用途 |
|-------|---------|---------|
| `timeout` | 300 | 每份笔记本可运行的最长秒数 |
| `docker_env` | `ml4t` | 选择 Docker 环境 |
| `skip` | false | 是否完全跳过该笔记本 |
| `skip_reason` | — | 在测试输出中显示的跳过原因 |
| `parameters` | {} | 交由 Papermill 覆盖的参数 |

<a id="a-parameter-has-to-be-one-the-notebook-can-actually-receive"></a>

### 参数必须确实能在笔记本中生效

Papermill 将 `parameters` 配置块作为一个单元格，直接插在笔记本自身的 `# %% tags=["parameters"]` 单元格之后。如果没有带该标签的单元格，就插在导入语句之前。笔记本在注入点之前给这些参数所赋的值都会被覆盖，因此不影响结果。注入之后有两种情况需要留意：

- **没有任何代码读取这个变量名**，注入的值就落在一个笔记本用不到的变量里。
- **在任何代码读取这个变量名之前，就有代码给它重新赋值**，笔记本便继续使用自己设定的数值。

Papermill 对这两种情况都不会给出提示。配置文件中记录了缩小运行规模的设置，笔记本却仍按生产默认值运行。先读取变量的值，再给同名变量赋值没有问题。`case_studies/*/1*_causal_dml` 就是这样使用 `CV_FOLDS` 的，`if MAX_SYMBOLS == 0: MAX_SYMBOLS = len(universe)` 也是如此。只有当重新赋值在每条执行路径上都会发生，并且笔记本中没有任何函数读取该变量名时，检查才会判定参数遭到覆盖。凡是无法确定的情况，检查都会放过，因为漏掉一行失效的配置，比误拒一项确实能缩小运行规模的设置代价更低。

如果参数名无法在对应笔记本中生效、配置键指向不存在的笔记本，或配置使用了 YAML 锚点，`test_pm_helpers.py` 都会使构建失败（修改共享配置块来修正一份笔记本，可能会同时影响另外六份）。这些检查没有豁免清单。如果某条配置未通过检查，应让笔记本读取该参数，或删除该条配置，不要添加豁免。

---

<a id="files"></a>

## 文件说明

| 文件 | 用途 |
|------|---------|
| `test_chapter_notebooks.py` | 第 01–27 章教学笔记本的参数化测试 |
| `test_case_studies.py` | 全部 9 个案例流程的参数化测试 |
| `test_backtest_schedule.py` | 回测专用集成测试 |
| `conftest.py` | 测试会话夹具，包括数据目录、预置输出和临时配置调整 |
| `pm_helpers.py` | 运行 Papermill、加载覆盖配置、检测 Docker 环境 |
| `overrides.yaml` | 各笔记本的参数覆盖、超时、跳过标记和环境标签 |
| `fixtures/seed_results.py` | 生成用于测试的注册表数据库与 Parquet 文件 |
| `_internal/` | 生成测试数据和中间结果的脚本，测试期间不运行 |

---

<a id="ci-pipeline"></a>

## 持续集成流程

GitHub Actions 会在推送和拉取请求时运行测试：

1. **检出**代码仓库和测试数据仓库（通过部署密钥）。
2. **预置**中间结果到 `ML4T_OUTPUT_DIR`。
3. **运行** Docker 容器中的 pytest，各环境各有一个任务。
4. **上传** JUnit XML 测试结果，作为本次运行的产物。

完整配置见 `.github/workflows/test.yml`。

---

<a id="adding-a-new-notebook"></a>

## 添加新笔记本

1. 添加带有生产默认值的 `# %% tags=["parameters"]` 单元格。
2. 在 `overrides.yaml` 中加入相应条目，设置超时和需要覆盖的参数。
3. 若必须使用 GPU，添加 `docker_env: gpu`。
4. 运行 `./scripts/run_all_tests.sh ml4t`，或指定相应的其他环境。
5. 若本笔记本依赖上游流程的输出，须确保 `seed_results.py` 能生成所需测试数据。
