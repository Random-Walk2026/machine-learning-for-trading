<a id="shared-utilities"></a>

# 公用工具模块

各章和案例研究都可以导入本目录的软件库。笔记本从仓库根目录运行，因此无需安装即可使用 `import utils` 和 `from utils.x import y`。这里的代码供**导入**调用，独立的命令行工具见 [`scripts/`](../scripts)。

**配置与路径。** `config.py` 读取并校验 `.env` 中的路径及设置，也负责处理 CUDA 库路径。`paths.py` 存放章节注册表，负责定位章节、案例和输出目录，因此笔记本无须硬编码文件位置。

**图形。** `style.py` 定义 ML4T 的配色，以及 matplotlib 和 Plotly 的默认样式，使全书图形的外观保持一致。

**数据。** `data_quality.py` 汇总数据覆盖范围、检验开高低收（OHLC）字段应满足的关系，并可选取部分标的以加快测试。`downloading.py` 为 `data/` 下的下载脚本提供共用功能，包括解析参数、处理路径与 YAML 配置，以及原子写入。`artifact_specs.py` 读取每个案例配套的 YAML 描述文件，其中列出相应的市场数据、标签和特征。

**建模与交叉验证。** `modeling.py` 承担主要工作：加载建模数据集、解析模型配置、准备各折数据并识别数据结构。`cv_splits.py` 按交易日历生成前推验证划分，避免数据泄漏。`predictions_cache.py` 缓存长表格式的预测结果，供教学笔记本复用。

**可复现性。** `reproducibility.py` 一次调用即可为 Python、NumPy 和 Torch（CPU 与 CUDA）设置随机种子。`storage_benchmarks.py` 为第 2 章的存储基准测试提供合成数据和计时工具。
