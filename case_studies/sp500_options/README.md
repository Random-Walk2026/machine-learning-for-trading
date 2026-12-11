<a id="case-study-sp-500-options-straddles"></a>

# 案例研究：标普 500 期权（跨式组合）

本案例直接交易期权，而非将期权数据用作股票模型的辅助信息。案例围绕 O'Donovan 和 Yu（2024，*A Transaction Cost Perspective on Option Anomalies*）的核心发现展开：在 24 个被广泛引用的个股期权收益预测指标中，17 个能产生显著的成本前多空收益，但在标准的一个月期 Delta 对冲框架下，计入现实的交易成本后，没有一个仍能产生显著收益。期权买卖价差很大，按买卖报价建仓和平仓的策略在两端都要承担价差成本。对平值个股期权跨式组合而言，往返成本通常占权利金本身的相当一部分。

研究流程采用 O'Donovan 和 Yu 提出的三种降成本方案中的第一种，将**持有至到期（HTM）**策略作为主要建模目标。每个仓位都是标普 500 某只成分股的空头平值跨式组合，在每个 ISO 周的最后一个交易日卖出，并持有至到期。若周五因市场假日休市，则在周四建仓。持有期间每日进行 Delta 对冲以获取方差风险溢价，期权腿在到期时按内在价值结算。由于无需交易期权来平仓，原本建仓和平仓两端的期权价差成本缩减为仅在建仓时支付的单边成本。`ret_to_expiry` 标签衡量策略每个仓位的收益率，也是注册表中唯一的策略标签。另有四种旧版远期收益率变体，其含义与 HTM 引擎不符，因此保留在策略流程之外。沿用股票交易中按名义本金基点数核算成本的做法，会将期权价差成本低估一至两个数量级。

本案例的方法论要点是，股票交易中按名义本金基点数计量成本的模型，与按权利金计算的期权收益率在结构上不匹配。案例通过完整实例演示如何将改用以权利金为计量基准的成本框架作为降成本措施，并量化采取该措施后仍能实现的收益。

<a id="at-a-glance"></a>

## 概览

| 项目 | 内容 |
| ---------- | ------- |
| 资产类别 | 标普 500 成分股期权（平值跨式组合） |
| 频率 | 每周最后一个可交易时段入场，持有期间每日进行 Delta 对冲 |
| 标的池 | 有上市期权的标普 500 成分股 |
| 历史区间 | 2017-2021 |
| 主要标签 | `ret_to_expiry`（持有至到期的空头跨式组合，建仓时距到期约 30 天） |
| 交叉验证折数 | 2 折（单窗口、扩展式） |
| 成本模型 | 持有至到期、逐日盯市并按交易腿完整计费（入场期权价差加上每日标的对冲价差，到期无需交易期权平仓） |

<a id="backtest-engines"></a>

## 回测引擎

所有 `ret_to_expiry` 回测都交给**按建仓批次记账的 HTM 引擎**（从 `_htm_backtest.py` 调用 `_run_htm_daily_mtm`）。每周最后一个可交易时段建仓，距到期约 30 天，因此每个标的在同一时点最多有 **5 个并存的建仓批次**。每批持有一个空头跨式组合，以及每日调整的 Delta 对冲仓位。每批分配的资本为 1/N_ROLL，组合盈亏为各批次每日盯市盈亏的加权和。共享的 `ml4t-backtest` 引擎假设每个标的只有一个仓位且持续调配，无法描述批次重叠、期权与对冲腿配对，或期权权利金的逐日盯市。

O'Donovan 与 Yu（2024）的分级降成本方案由规格字段 `strategy.signal.universe_filter` 表示。`None` 在标普 500 完整的平值跨式组合面板上运行，对应其框架的第 2 级；`'liquid'` 每次调仓只保留半价差位于最低五分位的合约，对应第 3 级。参数搜索固定使用 `'liquid'`（`setup.yaml::backtest.sweep.universe_filter`）；第 18 章仍在 HTM 分级成本分析中比较 `'full'` 与 `'liquid'`，但不把两者用作策略筛选候选。

<a id="pipeline"></a>

## 研究流程

| 阶段 | 笔记本 | 章节 | 说明 | 写入内容 |
| ------- | ---------- | --------- | ------------- | -------- |
| 交易设置 | [`01_feasibility_analysis`](01_feasibility_analysis.ipynb) | 第 6 章 | 检查标的池广度、往返成本相对权利金的大小、权利金持续性及验证折结构 | 无 |
| 标签 | [`02_labels`](02_labels.ipynb) | 第 7 章 | 持有至到期的空头跨式组合收益，以及 Delta 对冲和未经调整的远期收益变体 | 将 5 份 Parquet 写入 `labels/`：`ret_to_expiry`、未来 5 个和 10 个交易时段的收益率及其对应的 Delta 对冲收益率，每份均配有 `.digest.json` 文件。交叉验证的划分取自 `config/setup.yaml` |
| 特征 | [`03_financial_features`](03_financial_features.ipynb) | 第 8 章 | 方差风险溢价（VRP）、隐含波动率曲面、偏斜、期限结构及希腊字母特征 | `features/financial.parquet` |
| 时序模型特征 | [`04_model_based_features`](04_model_based_features.ipynb) | 第 9 章 | 滚动前推的 GJR-GARCH 波动率，加上通过粒子滤波估计的随机波动率 | `features/model_based.parquet` |
| 评估 | [`05_evaluation`](05_evaluation.ipynb) | 第 7–9 章 | 对已构建的特征集进行信息系数诊断 | `evaluation/triage_ledger.parquet`, `evaluation/ic_timeseries.parquet` |
| 线性模型 | [`06_linear`](06_linear.ipynb) | 第 11 章 | 对每种标签使用岭回归、Lasso 和 Elastic Net | 训练运行记录和预测集登记在 `run_log/registry.db`，系数保存在 `run_log/training/{hash}/`，评分保存在 `run_log/predictions/{hash}/` |
| GBM | [`07_gbm`](07_gbm.ipynb) | 第 12 章 | 对每种标签开展 LightGBM 回归和分类 | 训练运行记录与预测集，提升树模型、`learning_curves.parquet` 和 `feature_importance.parquet` 位于 `run_log/training/{hash}/`（本案例自有结果写入器，不生成 `fold_metrics.parquet`） |
| 表格深度学习 | [`08_tabular_dl`](08_tabular_dl.ipynb) | 第 12 章 | 在期权特征矩阵上使用带秩 1 适配器的 TabM 多层感知机 | 训练运行记录与预测集，检查点保存在 `run_log/training/tabular_dl/` |
| 深度学习 | [`09_deep_learning`](09_deep_learning.ipynb) | 第 13 章 | 序列模型的索引笔记本 | 无，只读取注册表 |
| LSTM | [`09a_lstm`](09a_lstm.ipynb) | 第 13 章 | 对日频期权特征建模，使用序列门控机制 | 训练运行记录与预测集，检查点保存在 `run_log/training/deep_learning/` |
| PatchTST | [`09b_patchtst`](09b_patchtst.ipynb) | 第 13 章 | 用多尺度分块注意力研究期权市场动态 | 训练运行记录与预测集，检查点保存在 `run_log/training/deep_learning/` |
| 因果双重机器学习 | [`10_causal_dml`](10_causal_dml.ipynb) | 第 15 章 | 估计方差风险溢价对 Delta 对冲收益的处理效应 | 注册表的 `causal_runs` 表中新增一行 |
| 模型分析 | [`11_model_analysis`](11_model_analysis.ipynb) | — | 比较各模型的 IC，并诊断不同交叉验证折之间的稳定性 | 无，只读取注册表 |
| 回测 | [`12_backtest`](12_backtest.ipynb) | 第 16 章 | 调用 HTM 引擎，按多个建仓批次汇总逐日盯市结果 | 每组预测集与建仓方案对应一项回测，`daily_returns.parquet`、`weights.parquet` 和 `spec.json` 位于 `run_log/backtest/{hash}/`（向量化流程不生成交易或成交明细账） |
| 投资组合 | [`13_portfolio_management`](13_portfolio_management.ipynb) | 第 17 章 | 在保证金约束下配置多空跨式组合 | 每种配置方法产生一项回测记录，文件布局同上 |
| 风险 | [`14_risk_management`](14_risk_management.ipynb) | 第 19 章 | 验证风控叠加的适用边界：期权回测路径会拒绝基于目标权重的风控叠加 | 无，比较结果保留在笔记本中 |
| 成本 | [`15_costs`](15_costs.ipynb) | 第 18 章 | 对比不同模型家族和标的池，以权利金的百分比为单位建立 HTM 成本敏感性网格 | `evaluation/htm_cost_sensitivity.parquet`；每个成本网格点还对应一项已登记回测，`daily_returns.parquet` 和 `spec.json` 位于 `run_log/backtest/{hash}/`（网格在当前流程内直接汇总，不经过 `run_backtest()`，因此没有权重文件） |
| 留出集预测 | [`16_holdout_predictions`](16_holdout_predictions.ipynb) | 第 20 章 | 在留出阶段为所选配置安排独立的训练标识并重新拟合 | 一项训练记录及一组 `split='holdout'` 预测 |
| 留出集回测 | [`17_holdout_backtest`](17_holdout_backtest.ipynb) | 第 20 章 | 根据这些预测，按入选策略自身的信号与配置规则卖出跨式期权组合 | 一项标记为 `stage='holdout'` 的回测记录、相应的决策文件，以及总体的 `sp500_options-holdout-ret_to_expiry` |
| 策略分析 | [`18_strategy_analysis`](18_strategy_analysis.ipynb) | 第 20 章 | 端到端策略评估，并用配对自助法完成留出期的最终检验 | `results/strategy_assessment.json`。绩效报告只有在存在 `trades.parquet` 时才会生成，向量化 HTM 回测器不输出该文件，因此跳过报告 |
| 附录 | [`90_ic_diagnostic`](90_ic_diagnostic.ipynb) | — | 在主流程之外深入分析信号归因 | 无，只读取注册表 |

<a id="running"></a>

## 运行方法

使用项目环境，从仓库根目录运行。`ML4T_DATA_PATH` 下须存有已经生成的 AlgoSeek 标普 500 期权跨式组合数据以及与之匹配的标的日 K 线。缺少授权数据时，加载器会直接报错。

笔记本 09a 和 09b 明确要求使用 CUDA。在 RTX 3090 上完整运行时，LSTM 约需 12 分钟，PatchTST 约需 67 分钟。其他笔记本会在可用时读取保存好的注册表与结果文件。不要用 CPU 运行替代跳过的长时间模型训练，应保留现有结果文件，或明确记录跳过了该步骤。

```bash
# 从仓库根目录运行
uv run python case_studies/sp500_options/01_feasibility_analysis.py
uv run python case_studies/sp500_options/02_labels.py
uv run python case_studies/sp500_options/03_financial_features.py
uv run python case_studies/sp500_options/04_model_based_features.py
uv run python case_studies/sp500_options/05_evaluation.py
uv run python case_studies/sp500_options/06_linear.py
uv run python case_studies/sp500_options/07_gbm.py
uv run python case_studies/sp500_options/08_tabular_dl.py
uv run python case_studies/sp500_options/09_deep_learning.py
uv run python case_studies/sp500_options/09a_lstm.py
uv run python case_studies/sp500_options/09b_patchtst.py
uv run python case_studies/sp500_options/10_causal_dml.py
uv run python case_studies/sp500_options/11_model_analysis.py
uv run python case_studies/sp500_options/12_backtest.py
uv run python case_studies/sp500_options/13_portfolio_management.py
uv run python case_studies/sp500_options/14_risk_management.py
uv run python case_studies/sp500_options/15_costs.py
uv run python case_studies/sp500_options/16_holdout_predictions.py
uv run python case_studies/sp500_options/17_holdout_backtest.py
uv run python case_studies/sp500_options/18_strategy_analysis.py
uv run python case_studies/sp500_options/90_ic_diagnostic.py
```

<a id="results"></a>

## 结果

本说明介绍案例是怎样构建的。研究结果不在此重复列示，因为每次重新推导案例都会重建注册表，复制到正文里的数值只能保证在下次重建之前有效。

[`18_strategy_analysis`](18_strategy_analysis.ipynb) 读取注册表，报告最终选定的配置及其区间估计证据。具体结果以该笔记本和它所读取的注册表为依据。

要直接查看结果，无须训练模型。下载已发布的数据包即可，里面含有注册表及其所引用的结果文件：

```bash
uv run python scripts/download_artifacts.py --cs sp500_options
```

已发布两个不同代际的数据包，并非同一份文件的前后修订。`v3.1.0-artifacts` 是当前版，上述命令下载的就是该版；`v3.0.0-artifacts` 保留最初发布的结果。3.1 版重建时重新生成了所有按内容寻址的哈希键，因此从一个包取得的哈希值无法在另一个包中解析。

<a id="run-log"></a>

## 运行日志

`run_log/registry.db` 记录每次训练、每组预测和每次回测，以产生相应结果的规格的哈希值寻址。相关结果文件保存在旁边的 `run_log/training/`、`run_log/predictions/` 和 `run_log/backtest/` 目录下。
