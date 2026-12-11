<a id="case-studies"></a>

# 案例研究

九项案例研究贯穿第 6–20 章，把同一套 ML4T 工作流程应用到不同的资产类别、数据频率和交易约束上。每项案例都先界定标的范围，构造标签与特征，再从线性基准模型一路训练到深度学习模型，最后通过回测、投资组合构建、成本分析和风险管理来评估策略。

<a id="overview"></a>

## 案例概览

| 序号 | 案例 | 资产类别 | 频率 | 标的范围 | 主要标签 |
|---|---|---|---|---|---|
| 1 | [ETF](etfs/) | 跨资产类别的 ETF | 日度 | 100 只 ETF | fwd_ret_21d |
| 2 | [加密资产永续合约资金费率](crypto_perps_funding/) | 加密资产永续合约 | 每 8 小时 | 19 个交易对 | fwd_ret_8h |
| 3 | [纳斯达克 100 市场微观结构](nasdaq100_microstructure/) | 美国股票（日内） | 15 分钟 | 114 只股票 | fwd_ret_15m |
| 4 | [标普 500 股票与期权](sp500_equity_option_analytics/) | 标普 500 指数成分股 | 日度 | 634 只股票 | fwd_ret_5d |
| 5 | [美国公司特征](us_firm_characteristics/) | 美国股票（基本面） | 月度 | 约 2,500 只股票 | fwd_ret_1m |
| 6 | [外汇货币对](fx_pairs/) | G10 货币对 | 日度 | 20 个货币对 | fwd_ret_1d |
| 7 | [CME 期货](cme_futures/) | 多个板块的期货 | 日度 | 30 个品种 | fwd_ret_5d |
| 8 | [标普 500 期权](sp500_options/) | 标普 500 股票期权 | 日度 | 标普 500 跨式期权组合 | fwd_ret_dh_10d |
| 9 | [美国股票面板](us_equities_panel/) | 广泛覆盖的美国股票 | 日度 | 约 3,200 只股票 | fwd_ret_1d |

<a id="pipeline-stages"></a>

## 研究流程的各个阶段

所有案例的大阶段顺序相同，每个阶段都对应书中的一章。不同市场会采用不同的模型家族，因此具体步骤的*编号*可能因案例而异，各大阶段的先后次序则完全一致。各阶段与章节的对应表见**[运行笔记本](../docs/running-notebooks.md#the-workflow)**。

每项案例使用哪些模型取决于数据集的特点，因此并非所有案例都涵盖全部模型类型。进入案例自己的 README，即可按顺序查到各步骤的笔记本及其所属章节。

<a id="running-a-complete-pipeline"></a>

## 从头到尾运行一个案例

在仓库根目录中按顺序执行各步骤。**[完整运行一个案例研究](../docs/running-notebooks.md#running-a-case-study-end-to-end)**展示了通用做法，具体步骤清单见各案例自己的 README。同一份指南也说明了怎样用缩小的参数配置进行测试，以及怎样在没有图形界面的环境中执行。

<a id="directory-layout"></a>

## 目录结构

每项案例均采用以下结构：

```
case_studies/{id}/
+-- README.md                  # 数据集概况、流程步骤表
+-- config/
|   +-- setup.yaml             # 统一定义标的范围、成本、交叉验证和标签
+-- 01_feasibility_analysis.py / .ipynb       # 按编号排列的笔记本
+-- 02_labels.py / .ipynb
+-- ...
+-- labels/                    # 生成的学习目标（Git 忽略）
+-- features/                  # 生成的金融特征与时序特征
+-- evaluation/                # 生成的特征诊断结果
+-- benchmark/                 # 纳入版本管理的等权市场收益率序列及元数据
+-- run_log/                   # 下载或本地生成的运行结果
|   +-- registry.db            # 查询结果及其来源的权威记录
|   +-- training/{hash}/       # 模型规格、系数、提升模型和检查点
|   +-- predictions/{hash}/    # 保存的预测数组
|   +-- backtest/{hash}/       # 收益率、成交、组合权重和配置
```

策略分析笔记本把 `benchmark/` 当作发布包的输入读取。每个 Parquet 文件存放一个标签对应的等权参考收益率序列。大多数基准取从本次收盘到下次收盘的收益率在横截面上的均值；美国公司特征案例的基准则取标签本身的横截面均值。配套 JSON 记录计算方法、样本覆盖范围、验证窗口、留出窗口和年化汇总统计量。即使两个标签采用同一条底层参考序列，其样本覆盖范围也可能不同，因此每个标签仍单独保存文件。

<a id="reproducibility"></a>

## 怎样保证结果可复现

- `config/setup.yaml` 定义交易设定、成本模型和评估规程。
- `run_log/` 实现第 6.7 节介绍的运行日志机制。每次模型运行均以配置内容的哈希值标识。
- `run_log/registry.db` 是核实结果的唯一依据，旧版保存结果的 JSON 文件不再使用。
- `scripts/download_artifacts.py` 安装已经验收的运行日志及保存的研究产物，直接使用即可，无需重新训练。
- `scripts/create_experiment.py` 创建可写副本，供读者尝试新配置或运行新的回测。

数据模式与查询 API 见 **[RUN_LOG.md](RUN_LOG.md)**；复现和实验步骤见**[运行笔记本](../docs/running-notebooks.md#case-study-notebooks)**。
