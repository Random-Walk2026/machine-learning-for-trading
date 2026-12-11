<a id="case-study-fx-spot-pairs"></a>

# 案例研究：外汇即期货币对

本案例使用 OANDA 的 20 个 G10 货币对日频开高低收与成交量（OHLCV）数据，检验动量和持有收益信号能否在全球流动性最高的市场中产生可交易的超额收益。外汇预测存在结构性难点：较窄的买卖价差有利于低成本执行，但横截面很小，货币对之间又高度相关。根据日收益率相关矩阵计算的参与率，有效独立下注数仅为 5.27。美元与日元各自在 20 个货币对中的 7 个出现。

本研究展示假设的修订过程：从短期限动量转向多期限持有收益，最后全面评估策略。将信号质量、经选择偏差调整的夏普比率及留出期表现与等权基准比较。教学重点是当一个信号必须根据区间证据判断、仅凭点估计无法下结论时，严谨的评估应如何展开。

<a id="at-a-glance"></a>

## 概览

| 项目 | 内容 |
| ---------- | ------- |
| 资产类别 | 即期外汇货币对（G10 货币） |
| 频率 | 日频 |
| 标的池 | 20 个主要货币对与交叉货币对 |
| 历史区间 | 2005-2025 |
| 主要标签 | fwd_ret_1d |
| 交叉验证折数 | 8 折（每折训练 5 年、验证 1 年） |
| 成本模型 | 成本影响显著（价差为 1--8 个基点） |

<a id="pipeline"></a>

## 研究流程

| 阶段 | 笔记本 | 章节 | 说明 | 写入内容 |
| ------- | ---------- | --------- | ------------- | -------- |
| 可行性 | [`01_feasibility_analysis`](01_feasibility_analysis.ipynb) | 第 6 章 | 检查每日决策时点的标的池广度、有效独立下注数、各货币对假定的往返成本、不同期限价格变动与成本的相对幅度、收益持续性，以及预定的滚动前推划分 | 无 |
| 标签 | [`02_labels`](02_labels.ipynb) | 第 7 章 | 未来 1 日、5 日及 21 日收益率 | `labels/fwd_ret_1d.parquet`, `labels/fwd_ret_5d.parquet`, `labels/fwd_ret_21d.parquet` |
| 特征 | [`03_financial_features`](03_financial_features.ipynb) | 第 8 章 | 动量、持有收益、波动率及均值回归特征 | `features/financial.parquet` |
| 时序模型特征 | [`04_model_based_features`](04_model_based_features.ipynb) | 第 9 章 | 通过滚动前推计算 ARIMA、HMM 及频谱特征 | `features/model_based.parquet` |
| 评估 | [`05_evaluation`](05_evaluation.ipynb) | 第 7--9 章 | 对 20 个货币对诊断特征与标签的信息系数 | `evaluation/triage_ledger.parquet`, `evaluation/ic_timeseries.parquet` |
| 线性模型 | [`06_linear`](06_linear.ipynb) | 第 11 章 | 使用岭回归、LASSO 和 ElasticNet 拟合动量与持有收益信号 | 训练运行记录和预测集登记在 `run_log/registry.db`，系数保存在 `run_log/training/{hash}/`，评分保存在 `run_log/predictions/{hash}/` |
| GBM | [`07_gbm`](07_gbm.ipynb) | 第 12 章 | 用 LightGBM 检验美元因子与动量的非线性交互 | 训练运行记录与预测集，提升树模型、`learning_curves.parquet` 和 `fold_metrics.parquet` 保存在 `run_log/training/{hash}/` |
| 表格深度学习 | [`08_tabular_dl`](08_tabular_dl.ipynb) | 第 12 章 | 在外汇特征矩阵上使用 TabM 的注意力式集成 | 训练运行记录与预测集，检查点保存在 `run_log/training/tabular_dl/` |
| TCN | [`09_dl_tcn`](09_dl_tcn.ipynb) | 第 13 章 | 用扩张因果卷积描述日频外汇动态 | 训练运行记录与预测集，检查点保存在 `run_log/training/deep_learning/` |
| NLinear | [`10_dl_nlinear`](10_dl_nlinear.ipynb) | 第 13 章 | 检验外汇动态是否接近线性 | 训练运行记录与预测集，检查点保存在 `run_log/training/deep_learning/` |
| LSTM | [`10a_dl_lstm`](10a_dl_lstm.ipynb) | 第 13 章 | `deep_learning` 所列三种架构中的循环网络；它传递给下一时点的内容由网络学习，不像 NLinear 的减法那样固定 | 训练运行记录与预测集，检查点保存在 `run_log/training/deep_learning/` |
| 因果双重机器学习 | [`11_causal_dml`](11_causal_dml.ipynb) | 第 15 章 | 外汇动量是否导致未来收益，还是反映价格超调？ | 注册表的 `causal_runs` 表中新增一行 |
| 模型分析 | [`12_model_analysis`](12_model_analysis.ipynb) | -- | 比较各模型的 IC，并诊断不同交叉验证折之间的稳定性 | 无，只读取注册表 |
| 回测 | [`13_backtest`](13_backtest.ipynb) | 第 16 章 | 模拟日频外汇多空策略 | 每组预测集与入场方案产生一项回测记录，`daily_returns.parquet`、`weights.parquet`、`trades.parquet`、`fills.parquet`、`equity.parquet`、`portfolio_state.parquet` 和 `spec.json` 保存在 `run_log/backtest/{hash}/` |
| 投资组合 | [`14_portfolio_management`](14_portfolio_management.ipynb) | 第 17 章 | 比较适用于小规模外汇横截面的配置方法 | 每种配置方法产生一项回测记录，文件布局同上 |
| 风险 | [`15_risk_management`](15_risk_management.ipynb) | 第 19 章 | 将仓位层面的风控与未叠加风控的入选策略比较 | 每种风控规则变体产生一项回测记录，文件布局同上 |
| 成本 | [`16_costs`](16_costs.ipynb) | 第 18 章 | 分析价差对所选策略的影响，包含已选风控措施 | 每档成本产生一项回测记录，文件布局同上 |
| 留出集预测 | [`17_holdout_predictions`](17_holdout_predictions.ipynb) | 第 16-20 章 | 在留出阶段重新拟合验证阶段选定的配置 | 在选定检查点生成一组留出集预测 |
| 留出集回测 | [`18_holdout_backtest`](18_holdout_backtest.ipynb) | 第 16-20 章 | 使用这些预测重放已选策略 | 一次留出集回测 |
| 策略分析 | [`19_strategy_analysis`](19_strategy_analysis.ipynb) | 第 20 章 | 读取验证与留出阶段的结果，结合区间证据进行报告 | 结果写入注册表而非单独文件：候选组写入 `cohort_metrics`，自助法比较结果写入 `backtest_paired_metrics` |

<a id="running"></a>

## 运行方法

在项目环境下从仓库根目录运行所有命令。将 `ML4T_DATA_PATH` 指向数据根目录，其中的 `fx/` 应存放已整合的 OANDA 文件，详见 [`data/fx/README.md`](../../data/fx/README.md)。项目需要 Python 3.14，使用 `uv sync` 安装。GBM 笔记本优先使用配置的 GPU，不可用时退回 CPU。TabM、TCN 和 NLinear 笔记本默认采用确定性的 CPU 设置。

下列运行顺序读取注册表及其缓存的结果文件。笔记本 13-16 默认使用 `RUN_SWEEP=False`，因此这条路径直接报告已登记结果，无须重新遍历参数。

```bash
# 从仓库根目录运行
uv run python case_studies/fx_pairs/01_feasibility_analysis.py
uv run python case_studies/fx_pairs/02_labels.py
uv run python case_studies/fx_pairs/03_financial_features.py
uv run python case_studies/fx_pairs/04_model_based_features.py
uv run python case_studies/fx_pairs/05_evaluation.py
uv run python case_studies/fx_pairs/06_linear.py
uv run python case_studies/fx_pairs/07_gbm.py
uv run python case_studies/fx_pairs/08_tabular_dl.py
uv run python case_studies/fx_pairs/09_dl_tcn.py
uv run python case_studies/fx_pairs/10_dl_nlinear.py
uv run python case_studies/fx_pairs/10a_dl_lstm.py
uv run python case_studies/fx_pairs/11_causal_dml.py
uv run python case_studies/fx_pairs/12_model_analysis.py
uv run python case_studies/fx_pairs/13_backtest.py
uv run python case_studies/fx_pairs/14_portfolio_management.py
uv run python case_studies/fx_pairs/15_risk_management.py
uv run python case_studies/fx_pairs/16_costs.py
uv run python case_studies/fx_pairs/17_holdout_predictions.py
uv run python case_studies/fx_pairs/18_holdout_backtest.py
uv run python case_studies/fx_pairs/19_strategy_analysis.py
```

<a id="results"></a>

## 结果

本说明介绍案例是怎样构建的。研究结果不在此重复列示，因为每次重新推导案例都会重建注册表，复制到正文里的数值只能保证在下次重建之前有效。

[`19_strategy_analysis`](19_strategy_analysis.ipynb) 读取注册表，报告最终选定的配置及其区间估计证据。具体结果以该笔记本和它所读取的注册表为依据。

要直接查看结果，无须训练模型。下载已发布的数据包即可，里面含有注册表及其所引用的结果文件：

```bash
uv run python scripts/download_artifacts.py --cs fx_pairs
```

已发布两个不同代际的数据包，并非同一份文件的前后修订。`v3.1.0-artifacts` 是当前版，上述命令下载的就是该版；`v3.0.0-artifacts` 保留最初发布的结果。3.1 版重建时重新生成了所有按内容寻址的哈希键，因此从一个包取得的哈希值无法在另一个包中解析。

<a id="run-log"></a>

## 运行日志

`run_log/registry.db` 记录每次训练、每组预测和每次回测，以产生相应结果的规格的哈希值寻址。相关结果文件保存在旁边的 `run_log/training/`、`run_log/predictions/` 和 `run_log/backtest/` 目录下。
