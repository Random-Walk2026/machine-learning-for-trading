<a id="docker-environments"></a>

# Docker 环境

Docker Hub（`docker.io/ml4t/`）提供预构建镜像。大多数读者只需使用主镜像 `ml4t`。

<a id="images"></a>

## 镜像一览

| 镜像 | Docker Hub | Python | 平台 | 大小 |
|-------|-----------|--------|-----------|------|
| **ml4t** | `ml4t/ml4t:latest` | 3.14 | amd64 和 arm64 | 分别约 12 GB 和 3 GB |
| **py312** | `ml4t/ml4t-py312:latest` | 3.12 | 仅 amd64 | 约 9.6 GB |
| **benchmark** | `ml4t/ml4t-benchmark:latest` | 3.14 | amd64 和 arm64 | 约 1.7 GB |
| **rapids** | 在本地构建 | 3.12 | amd64，配备 NVIDIA GPU | 约 15 GB |

<a id="ml4t-main"></a>

### ml4t（主镜像）

覆盖全部 27 章和 9 个案例研究。包含支持 CUDA 12.8 的 PyTorch、LightGBM、scikit-learn、Polars、Plotly，以及全部 ML4T 软件库。

```bash
docker compose pull ml4t
docker compose up ml4t                    # Jupyter Lab at http://localhost:8888
docker compose run --rm ml4t python 11_ml_pipeline/01_ols_inference.py   # one notebook, no Jupyter
```

<!-- ml4t-zh-fence:059a692df505c776 -->
**代码注释（中文对照）**

- 第 2 行：通过 http://localhost:8888 打开 Jupyter Lab
- 第 3 行：只运行一份笔记本，无须启动 Jupyter
<!-- /ml4t-zh-fence -->

如需让容器直接使用 GPU，可在同一镜像上启用 GPU 直通，宿主机需配置 NVIDIA 容器运行时：

```bash
docker compose --profile gpu run --rm ml4t-gpu python 13_dl_time_series/01_core_architectures.py
```

<a id="py312-python-312-dependencies"></a>

### py312（依赖 Python 3.12 的笔记本）

当笔记本所用的库尚未提供 Python 3.14 的预编译 wheel 包时，使用此镜像：

| 笔记本 | 软件库 |
|----------|---------|
| 第 05 章 `03_sigcwgan_signatures` | signatory |
| 第 09 章 `06_path_signatures` | signatory、esig |
| 第 10 章 `01_word2vec`、`02_asset_embeddings`、`03_sentiment_evolution` | gensim |
| 第 15 章 `06_fed_announcement_bsts` | tfcausalimpact（TFP BSTS） |

```bash
docker compose --profile py312 pull py312
docker compose --profile py312 run --rm py312 python 05_synthetic_data/03_sigcwgan_signatures.py
docker compose --profile py312 run --rm py312 \
  /opt/bsts/bin/python 15_causal_estimation/06_fed_announcement_bsts.py
```

第 15 章的命令使用隔离的 `/opt/bsts` 解释器。其他 py312 笔记本继续使用默认的 `/opt/ml4t` 解释器，以及以 NumPy 2 为基础的路径签名、gensim 和 pfhedge 依赖。

本项目未为该环境提供原生 arm64 镜像。在 Apple Silicon 上可以直接阅读仓库中 `.ipynb` 已保存的输出；也可以设置 `DOCKER_DEFAULT_PLATFORM=linux/amd64`，通过 Rosetta 运行 amd64 镜像。

<a id="benchmark-storage-benchmarks"></a>

### benchmark（存储基准测试）

用于第 2 章的存储基准测试，比较文件格式及 TimescaleDB、ClickHouse、QuestDB、InfluxDB 等数据库。

```bash
docker compose pull benchmark

# Start database services
docker compose --profile benchmark up -d timescaledb clickhouse questdb influxdb

# Run benchmark
docker compose --profile benchmark run --rm benchmark \
  python 02_financial_data_universe/21_storage_benchmark_database.py

# Stop databases
docker compose --profile benchmark down
```

<!-- ml4t-zh-fence:c1357ca4331bf19f -->
**代码注释（中文对照）**

- 第 3 行：启动数据库服务
- 第 6 行：运行基准测试
- 第 10 行：停止数据库
<!-- /ml4t-zh-fence -->

<a id="rapids-gpu-benchmarks"></a>

### rapids（GPU 基准测试）

用于第 12 章的梯度提升 GPU 基准测试，包括 RAPIDS cuML 和 LightGBM CUDA。此镜像需要 NVIDIA GPU，且须在本地构建：

```bash
docker compose --profile rapids build rapids
docker compose --profile rapids run --rm rapids python 12_gradient_boosting/02_gbm_comparison.py
```

<a id="directory-structure"></a>

## 目录结构

```
envs/
├── README.md                  # This file
├── ml4t/Dockerfile            # Main image (Python 3.14)
├── py312/
│   ├── Dockerfile             # Python 3.12 for signatory/esig/gensim/pfhedge/tfcausalimpact
│   └── pyproject.toml         # py312-specific dependencies
├── benchmark/
│   ├── Dockerfile             # Benchmark image with DB clients
│   └── pyproject.toml         # Benchmark-specific dependencies
├── rapids/
│   └── Dockerfile             # RAPIDS cuML + LightGBM CUDA
└── test_all_imports.py        # Import verification script (63 packages)
```

<!-- ml4t-zh-fence:961e3e5a8a9139af -->
**围栏内容（中文对照）**

```text
envs/
├── README.md                  # 本文件
├── ml4t/Dockerfile            # 主镜像（Python 3.14）
├── py312/
│   ├── Dockerfile             # 供 signatory、esig、gensim、pfhedge 和 tfcausalimpact 使用的 Python 3.12 环境
│   └── pyproject.toml         # 仅 py312 需要的依赖
├── benchmark/
│   ├── Dockerfile             # 带数据库客户端的基准测试镜像
│   └── pyproject.toml         # 基准测试专用依赖
├── rapids/
│   └── Dockerfile             # RAPIDS cuML + LightGBM CUDA
└── test_all_imports.py        # 验证软件包能否导入的脚本（63 个包）
```
<!-- /ml4t-zh-fence -->

<a id="import-verification"></a>

## 检查软件包能否导入

每个 Docker 镜像都附带自检程序，用于验证相应笔记本需要的全部软件包是否可以导入。拉取或构建镜像后，可以运行以下命令确认环境正常：

```bash
# ml4t image (baked-in command)
docker compose run --rm ml4t ml4t-test-imports

# Or explicitly
docker compose run --rm ml4t python envs/test_all_imports.py

# py312 image
docker compose --profile py312 run --rm py312 python envs/test_all_imports.py --image py312

# Benchmark image
docker compose --profile benchmark run --rm benchmark python envs/test_all_imports.py --image benchmark

# Test a specific chapter
docker compose run --rm ml4t python envs/test_all_imports.py --chapter 15 --verbose
```

<!-- ml4t-zh-fence:a938dd4aa5c2eb4e -->
**代码注释（中文对照）**

- 第 1 行：ml4t 镜像（镜像内置命令）
- 第 4 行：也可以显式调用
- 第 7 行：py312 镜像
- 第 10 行：基准测试镜像
- 第 13 行：检查指定章节
<!-- /ml4t-zh-fence -->

**各镜像的检查范围如下：**

| 镜像 | 软件包 | ML4T 库 | 工具模块 | 章节 |
|-------|----------|-----------|---------------|----------|
| **ml4t** | 50 个第三方包 | 6 个（data、engineer、models、diagnostic、backtest、live） | 22 个（仓库通用模块 4 个、案例模块 18 个） | 第 01–26 章 |
| **py312** | 4 个（signatory、esig、gensim、tfcausalimpact） | 1 个（diagnostic） | — | 第 05、09、10、12、14、15 章 |
| **benchmark** | 5 个（包括 duckdb、tables 和数据库客户端） | 0 个 | — | 第 02 章 |

测试按章节给软件包分组，因此失败项能直接对应到受影响的笔记本。全部通过时退出码为 0，存在失败时为 1。在 ml4t 镜像中运行测试时，只供 py312 使用的包会列为提示信息。

<a id="building-locally"></a>

## 在本地构建

如果希望从源码构建镜像，可使用以下命令代替从 Docker Hub 拉取：

```bash
docker compose build ml4t                       # ~45 min on x86, ~15 min on ARM64
docker compose --profile py312 build py312      # ~30 min
docker compose --profile benchmark build benchmark  # ~10 min
```

<!-- ml4t-zh-fence:1d404222981081aa -->
**代码注释（中文对照）**

- 第 1 行：x86 上约 45 分钟，ARM64 上约 15 分钟
- 第 2 行：约 30 分钟
- 第 3 行：约 10 分钟
<!-- /ml4t-zh-fence -->
