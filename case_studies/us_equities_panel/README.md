<a id="case-study-us-equities-panel"></a>

# 案例研究：美国股票面板

这是全书横截面最广的股票研究流程。使用 NASDAQ Data Link 提供的日频开高低收与成交量（OHLCV）数据，覆盖 1990 年至 2018 年第 1 季度的大约 3,200 只美国股票，检验单只股票上的微弱信号能否借助数千只股票的规模转化为可交易策略。研究以主动管理基本定律为框架：单股优势虽小，理论上可以靠横截面的广度弥补。本案例用实测的信号质量、配对自助法置信区间和明确划定的留出窗口来检验这一说法。

标的池格外大，研究流程也格外长。滚动前推使用十六折（每折训练 10 年、验证 1 年），为所有案例中折数最多的设计；另设多个预测期限的标签，特征面板包含动量、均值回归、波动率、流动性、价值代理变量及滚动前推拟合的时序模型。策略每日按横截面得分选取排名两端各 K 只股票做多和做空，按美元金额保持中性。交易成本随时期而变，且足以影响结果：采用十进制定价之前为 15-30 个基点，之后为 5-15 个基点。策略分析笔记本要回答，在如此多的检验后仍存在的成本前信号，能否经受校正选择偏差的重采样和 2016-2018 留出期的考验。

<a id="at-a-glance"></a>

## 概览

| 项目 | 内容 |
| ---------- | ------- |
| 资产类别 | 美国广泛股票市场（NYSE/NASDAQ/AMEX） |
| 频率 | 日频 |
| 标的池 | 约 3,200 只股票（按历史时点筛选，股价 > $5，日均成交额 ADV > $1M） |
| 历史区间 | 1990 年至 2018 年第 1 季度（2018Q1） |
| 主要标签 | fwd_ret_1d |
| 交叉验证折数 | 16 折（每折训练 10 年、验证 1 年） |
| 成本模型 | 成本影响显著（每条交易腿 5-30 个基点，随时期变化，另计借券成本） |

<a id="pipeline"></a>

## 研究流程

| 阶段 | 笔记本 | 章节 | 说明 | 写入内容 |
| ------- | ---------- | --------- | ------------- | -------- |
| 可行性 | [`01_feasibility_analysis`](01_feasibility_analysis.ipynb) | 第 6 章 | 各决策日的标的池广度、所处成本环境、价格变动相对于成本的幅度，以及滚动前推划分 | 无，证据保留在笔记本中 |
| 标签 | [`02_labels`](02_labels.ipynb) | 第 7 章 | 未来 1 日、5 日及 21 日收益率 | `labels/fwd_ret_1d.parquet`、`labels/fwd_ret_5d.parquet`、`labels/fwd_ret_21d.parquet`，每份均带有 `.digest.json` 配套文件 |
| 特征 | [`03_financial_features`](03_financial_features.ipynb) | 第 8 章 | 62 个横截面因子，涵盖动量、波动率、流动性和价值 | `features/financial.parquet` |
| 时序模型特征 | [`04_model_based_features`](04_model_based_features.ipynb) | 第 9 章 | 用滚动前推计算 Wasserstein 市场状态距离、固定宽度分数阶差分（FFD）和 GARCH 特征 | `features/model_based.parquet` |
| 评估 | [`05_evaluation`](05_evaluation.ipynb) | 第 7--9 章 | 在完整面板上诊断特征与标签的信息系数 | `evaluation/triage_ledger.parquet`, `evaluation/ic_timeseries.parquet` |
| 线性模型 | [`06_linear`](06_linear.ipynb) | 第 11 章 | 在全部特征矩阵上拟合岭回归、LASSO 和 ElasticNet | 训练运行记录和预测集登记在 `run_log/registry.db`，系数保存在 `run_log/training/{hash}/`，评分保存在 `run_log/predictions/{hash}/` |
| GBM | [`07_gbm`](07_gbm.ipynb) | 第 12 章 | 建立覆盖不同叶节点设置和损失函数的 LightGBM 网格 | 训练运行记录与预测集，提升树模型、`learning_curves.parquet` 和 `fold_metrics.parquet` 保存在 `run_log/training/{hash}/` |
| 表格深度学习 | [`08_tabular_dl`](08_tabular_dl.ipynb) | 第 12 章 | 对横截面使用 TabM 注意力式集成 | 训练运行记录与预测集，检查点保存在 `run_log/training/tabular_dl/` |
| NLinear | [`09_dl_nlinear`](09_dl_nlinear.ipynb) | 第 13 章 | 建立使用最后一个值进行归一化的精简时序基线 | 训练运行记录与预测集，检查点保存在 `run_log/training/deep_learning/` |
| LSTM | [`10_dl_lstm`](10_dl_lstm.ipynb) | 第 13 章 | 在日收益率窗口中学习序列记忆 | 训练运行记录与预测集，检查点保存在 `run_log/training/deep_learning/` |
| TSMixer | [`11_dl_tsmixer`](11_dl_tsmixer.ipynb) | 第 13 章 | 在 60 日回看窗口内分别进行时间维度和特征维度的混合 | 训练运行记录与预测集，检查点保存在 `run_log/training/deep_learning/` |
| 周频深度学习 | [`12_dl_weekly`](12_dl_weekly.ipynb) | 第 13 章 | 在周频下比较 LSTM 与 NLinear | 训练运行记录与预测集，检查点保存在 `run_log/training/deep_learning/` |
| 潜在因子 | [`13_latent_factors`](13_latent_factors.ipynb) | 第 14 章 | 在广覆盖股票面板上实现 PCA 和 IPCA 的索引笔记本 | 无，只读取注册表 |
| PCA | [`13a_pca`](13a_pca.ipynb) | 第 14 章 | 从收益率协方差中提取静态因子 | 训练运行记录与预测集 |
| IPCA | [`13b_ipca`](13b_ipca.ipynb) | 第 14 章 | 使用工具变量主成分分析（IPCA），因子载荷以公司特征为条件 | 训练运行记录与预测集 |
| 因果双重机器学习 | [`14_causal_dml`](14_causal_dml.ipynb) | 第 15 章 | 考察 12-1 动量对日收益率的因果效应 | 注册表的 `causal_runs` 表中新增一行 |
| 模型分析 | [`15_model_analysis`](15_model_analysis.ipynb) | -- | 比较各模型的 IC，并诊断不同交叉验证折之间的稳定性 | 无，只读取注册表 |
| 回测 | [`16_backtest`](16_backtest.ipynb) | 第 16 章 | 模拟每日在排名两端各选 K 只股票的多空策略 | 每组预测集与入场方案产生一项回测记录，`daily_returns.parquet`、`weights.parquet`、`trades.parquet`、`fills.parquet`、`equity.parquet`、`portfolio_state.parquet` 和 `spec.json` 保存在 `run_log/backtest/{hash}/` |
| 投资组合 | [`17_portfolio_management`](17_portfolio_management.ipynb) | 第 17 章 | 对 IC 最高的 GBM 信号遍历不同配置方法 | 每种配置方法产生一项回测记录，文件布局同上 |
| 风险 | [`18_risk_management`](18_risk_management.ipynb) | 第 19 章 | 比较仓位层面与投资组合层面的风控叠加 | 每种风控规则变体产生一项回测记录，文件布局同上 |
| 成本 | [`19_costs`](19_costs.ipynb) | 第 18 章 | 对前三个阶段产生的策略逐一运行成本网格 | 每档成本产生一项回测记录，文件布局同上 |
| 留出集预测 | [`20_holdout_predictions`](20_holdout_predictions.ipynb) | 第 20 章 | 使用留出窗口开始前已结束的历史数据重新拟合选定配置 | 一项训练记录和一组标记为 `split='holdout'` 的预测 |
| 留出集回测 | [`21_holdout_backtest`](21_holdout_backtest.ipynb) | 第 20 章 | 按已经选定的配置方法、风控叠加和成本水平交易留出集预测 | 一项标记为 `stage='holdout'` 的回测记录，文件布局同上 |
| 策略分析 | [`22_strategy_analysis`](22_strategy_analysis.ipynb) | 第 20 章 | 端到端评估策略的信号、结果来源与传递关系、留出表现和业绩归因 | `results/strategy_assessment.json`, `20_strategy_synthesis/output/us_equities_panel/us_equities_panel_tearsheet.html` |

<a id="running"></a>

## 运行方法

```bash
# 从仓库根目录运行
uv run python case_studies/us_equities_panel/01_feasibility_analysis.py
uv run python case_studies/us_equities_panel/02_labels.py
uv run python case_studies/us_equities_panel/03_financial_features.py
uv run python case_studies/us_equities_panel/04_model_based_features.py
uv run python case_studies/us_equities_panel/05_evaluation.py
uv run python case_studies/us_equities_panel/06_linear.py
uv run python case_studies/us_equities_panel/07_gbm.py
uv run python case_studies/us_equities_panel/08_tabular_dl.py
uv run python case_studies/us_equities_panel/09_dl_nlinear.py
uv run python case_studies/us_equities_panel/10_dl_lstm.py
uv run python case_studies/us_equities_panel/11_dl_tsmixer.py
uv run python case_studies/us_equities_panel/12_dl_weekly.py
uv run python case_studies/us_equities_panel/13_latent_factors.py
uv run python case_studies/us_equities_panel/13a_pca.py
uv run python case_studies/us_equities_panel/13b_ipca.py
uv run python case_studies/us_equities_panel/14_causal_dml.py
uv run python case_studies/us_equities_panel/15_model_analysis.py
uv run python case_studies/us_equities_panel/16_backtest.py
uv run python case_studies/us_equities_panel/17_portfolio_management.py
uv run python case_studies/us_equities_panel/18_risk_management.py
uv run python case_studies/us_equities_panel/19_costs.py
uv run python case_studies/us_equities_panel/20_holdout_predictions.py
uv run python case_studies/us_equities_panel/21_holdout_backtest.py
uv run python case_studies/us_equities_panel/22_strategy_analysis.py
```

`22_strategy_analysis.py` 中的策略分析笔记本把完整的诊断报告（`template="full"`）写入案例目录下受 Git 忽略的输出目录，读者可在本地重新生成。

<a id="results"></a>

## 结果

本说明介绍案例是怎样构建的。研究结果不在此重复列示，因为每次重新推导案例都会重建注册表，复制到正文里的数值只能保证在下次重建之前有效。

[`22_strategy_analysis`](22_strategy_analysis.ipynb) 读取注册表，报告最终选定的配置及其区间估计证据。具体结果以该笔记本和它所读取的注册表为依据。

要直接查看结果，无须训练模型。下载已发布的数据包即可，里面含有注册表及其所引用的结果文件：

```bash
uv run python scripts/download_artifacts.py --cs us_equities_panel
```

已发布两个不同代际的数据包，并非同一份文件的前后修订。`v3.1.0-artifacts` 是当前版，上述命令下载的就是该版；`v3.0.0-artifacts` 保留最初发布的结果。3.1 版重建时重新生成了所有按内容寻址的哈希键，因此从一个包取得的哈希值无法在另一个包中解析。

<a id="run-log"></a>

## 运行日志

`run_log/registry.db` 记录每次训练、每组预测和每次回测，以产生相应结果的规格的哈希值寻址。相关结果文件保存在旁边的 `run_log/training/`、`run_log/predictions/` 和 `run_log/backtest/` 目录下。
