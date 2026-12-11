<a id="case-study-us-firm-characteristics"></a>

# 案例研究：美国公司特征

本案例使用 NASDAQ Data Link 的匿名化公司月度特征，回答因子投资中的经典问题：严格考虑历史时点上的财务数据滞后、幸存者偏差和不同时期的交易成本后，机器学习能否优于传统的十分位分组多空策略？研究涵盖约 2,500 只股票（1996–2016），有估值、盈利能力、动量和风险等 57 项公司特征。这是全书特征最丰富的基本面数据集，也特别适合研究潜在因子模型。

策略按月运行，财务数据强制滞后 6 个月以确保决策时点可得；做多和做空两端的十分位组分别等权，按美元金额保持中性。成本网格随时期变化：十进制定价前价差为 15–30 个基点，2001 年以后为 5–15 个基点。交叉验证共十折，每折有 10 年训练窗口与 1 年验证窗口，为本书验证最深入的设计；整个 2016 日历年留作样本外检验，提供 12 个按月观测。

学习本案例要把四个问题放在一起回答：使用同一组特征时，回归标签与分类标签会让信息系数相差多少？哪些模型家族能单独产生可信的信号，哪些不能？仅有 12 期的留出集对信号衰减能说明什么、又无法辨别什么？如果多空仓位集中在小市值、价差宽、特质波动率高的股票，按整个标的池平均值建立的成本网格是否会低估组合承受的摩擦？

<a id="at-a-glance"></a>

## 概览

| 项目 | 内容 |
| ---------- | ------- |
| 资产类别 | 美国股票（公司基本面特征，多空策略） |
| 频率 | 月频 |
| 标的池 | 约 2,500 只股票（股价 > $5，日均成交额 ADV > $1M） |
| 历史区间 | 1996-2016 |
| 主要标签 | fwd_ret_1m |
| 交叉验证折数 | 10 折（每折训练 10 年、验证 1 年） |
| 成本模型 | 成本影响显著（每条交易腿 5–20 个基点，随时期变化） |

<a id="pipeline"></a>

## 研究流程

| 阶段 | 笔记本 | 章节 | 说明 | 写入内容 |
| ------- | ---------- | --------- | ------------- | -------- |
| 可行性 | [`01_feasibility_analysis`](01_feasibility_analysis.ipynb) | 第 6 章 | 对照 `config/setup.yaml` 检查横截面广度、价格变动相对假定往返成本的幅度、排名持续性与滚动前推划分 | 无 |
| 标签 | [`02_labels`](02_labels.ipynb) | 第 7 章 | 未来 1 个月的收益率，包括缩尾后的回归标签，以及按中位数切分的分类标签 | `labels/prices.parquet`, `labels/fwd_ret_1m.parquet`, `labels/fwd_ret_1m_win.parquet`, `labels/fwd_class_1m.parquet`, `config/cv_config.json` |
| 特征 | [`03_financial_features`](03_financial_features.ipynb) | 第 8 章 | 57 项公司特征，分属价值、质量、动量、风险与投资等家族 | `features/financial.parquet`, `features/feature_doc.json` |
| 评估 | [`04_evaluation`](04_evaluation.ipynb) | 第 7–9 章 | 对整个特征面板计算经 HAC 调整的特征 IC，并控制错误发现率（FDR） | `evaluation/triage_ledger.parquet`, `evaluation/ic_timeseries.parquet` |
| 线性模型 | [`05_linear`](05_linear.ipynb) | 第 11 章 | 在公司特征矩阵上建立岭回归、LASSO、ElasticNet 和逻辑回归基线 | 训练运行记录和预测集登记在 `run_log/registry.db`，系数保存在 `run_log/training/{hash}/`，评分保存在 `run_log/predictions/{hash}/` |
| GBM | [`06_gbm`](06_gbm.ipynb) | 第 12 章 | 用 LightGBM 检验价值、质量与动量之间的非线性交互 | 训练运行记录与预测集，提升树模型、`learning_curves.parquet` 和 `fold_metrics.parquet` 保存在 `run_log/training/{hash}/` |
| 表格深度学习 | [`07_tabular_dl`](07_tabular_dl.ipynb) | 第 12 章 | 在扁平的公司特征矩阵上训练采用秩 1 适配器的 TabM 多层感知机集成 | 训练运行记录与预测集，检查点保存在 `run_log/training/tabular_dl/` |
| 潜在因子（索引） | [`08_latent_factors`](08_latent_factors.ipynb) | 第 14 章 | 以下四本潜在因子笔记本的索引 | 无，只读取注册表 |
| IPCA | [`08a_ipca`](08a_ipca.ipynb) | 第 14 章 | 使用工具变量主成分分析（IPCA），因子载荷以公司特征为条件 | 训练运行记录与预测集 |
| 条件自编码器 | [`08b_conditional_autoencoder`](08b_conditional_autoencoder.ipynb) | 第 14 章 | 在公司特征面板上估计非线性条件因子敞口 | 训练运行记录与预测集 |
| SDF | [`08c_stochastic_discount_factor`](08c_stochastic_discount_factor.ipynb) | 第 14 章 | 在同一面板上估计神经网络随机贴现因子 | 训练运行记录与预测集 |
| 监督式自编码器 | [`08d_supervised_autoencoder`](08d_supervised_autoencoder.ipynb) | 第 14 章 | 以收益率为监督信号学习潜在因子 | 训练运行记录与预测集 |
| 因果双重机器学习 | [`09_causal_dml`](09_causal_dml.ipynb) | 第 15 章 | 在控制 FF5 五因子混杂变量后，12 个月动量对未来收益还有因果作用吗？ | 注册表的 `causal_runs` 表中新增一行 |
| 模型分析 | [`10_model_analysis`](10_model_analysis.ipynb) | 不适用 | 跨模型家族比较 IC，检查保形预测区间覆盖率与不同验证折的稳定性 | 无，只读取注册表 |
| 回测 | [`11_backtest`](11_backtest.ipynb) | 第 16 章 | 在各个候选预测信号上模拟十分位组多空策略 | 每组预测集与建仓方案对应一项回测，`daily_returns.parquet`、`weights.parquet` 和 `spec.json` 位于 `run_log/backtest/{hash}/`（向量化流程不生成交易或成交明细账） |
| 投资组合 | [`12_portfolio_management`](12_portfolio_management.ipynb) | 第 17 章 | 在广覆盖的横截面上比较配置方法与集中度设置 | 每种配置方法产生一项回测记录，文件布局同上 |
| 风险 | [`13_risk_management`](13_risk_management.ipynb) | 第 19 章 | 按月比较仓位层面与组合层面的风控叠加 | 无，向量化流程不进入个别仓位的风控循环，又用断言确认组合风控清单为空，因此没有登记风控变体 |
| 成本 | [`14_costs`](14_costs.ipynb) | 第 18 章 | 遍历随历史时期变化的成本网格，覆盖十进制定价之前与之后 | 每档成本产生一项回测记录，文件布局同上 |
| 留出集预测 | [`15_holdout_predictions`](15_holdout_predictions.ipynb) | 第 20 章 | 使用留出窗口之前的历史数据重新拟合选定配置 | 一项训练记录和一组预测，均以推导出的留出折为键 |
| 留出集回测 | [`16_holdout_backtest`](16_holdout_backtest.ipynb) | 第 20 章 | 按案例最终确定的仓位规模与成本假设交易留出集预测 | 一项标记为 `stage='holdout'` 的回测记录 |
| 策略分析 | [`17_strategy_analysis`](17_strategy_analysis.ipynb) | 第 20 章 | 用考虑不确定性的指标评估端到端策略 | 无，绩效报告需要 `trades.parquet`，而向量化回测器不会输出它，因此本阶段走“无交易”的处理分支 |

<a id="running"></a>

## 运行方法

```bash
# 从仓库根目录运行
uv run python case_studies/us_firm_characteristics/01_feasibility_analysis.py
uv run python case_studies/us_firm_characteristics/02_labels.py
uv run python case_studies/us_firm_characteristics/03_financial_features.py
uv run python case_studies/us_firm_characteristics/04_evaluation.py
uv run python case_studies/us_firm_characteristics/05_linear.py
uv run python case_studies/us_firm_characteristics/06_gbm.py
uv run python case_studies/us_firm_characteristics/07_tabular_dl.py
uv run python case_studies/us_firm_characteristics/08a_ipca.py
uv run python case_studies/us_firm_characteristics/08b_conditional_autoencoder.py
uv run python case_studies/us_firm_characteristics/08c_stochastic_discount_factor.py
uv run python case_studies/us_firm_characteristics/08d_supervised_autoencoder.py
uv run python case_studies/us_firm_characteristics/08_latent_factors.py   # summarizes 08a-08d
uv run python case_studies/us_firm_characteristics/09_causal_dml.py
uv run python case_studies/us_firm_characteristics/10_model_analysis.py
uv run python case_studies/us_firm_characteristics/11_backtest.py
uv run python case_studies/us_firm_characteristics/12_portfolio_management.py
uv run python case_studies/us_firm_characteristics/13_risk_management.py
uv run python case_studies/us_firm_characteristics/14_costs.py
uv run python case_studies/us_firm_characteristics/15_holdout_predictions.py
uv run python case_studies/us_firm_characteristics/16_holdout_backtest.py
uv run python case_studies/us_firm_characteristics/17_strategy_analysis.py
```

<a id="results"></a>

## 结果

本说明介绍案例是怎样构建的。研究结果不在此重复列示，因为每次重新推导案例都会重建注册表，复制到正文里的数值只能保证在下次重建之前有效。

[`17_strategy_analysis`](17_strategy_analysis.ipynb) 读取注册表，报告最终选定的配置及其区间估计证据。具体结果以该笔记本和它所读取的注册表为依据。

要直接查看结果，无须训练模型。下载已发布的数据包即可，里面含有注册表及其所引用的结果文件：

```bash
uv run python scripts/download_artifacts.py --cs us_firm_characteristics
```

已发布两个不同代际的数据包，并非同一份文件的前后修订。`v3.1.0-artifacts` 是当前版，上述命令下载的就是该版；`v3.0.0-artifacts` 保留最初发布的结果。3.1 版重建时重新生成了所有按内容寻址的哈希键，因此从一个包取得的哈希值无法在另一个包中解析。

<a id="run-log"></a>

## 运行日志

`run_log/registry.db` 记录每次训练、每组预测和每次回测，以产生相应结果的规格的哈希值寻址。相关结果文件保存在旁边的 `run_log/training/`、`run_log/predictions/` 和 `run_log/backtest/` 目录下。
