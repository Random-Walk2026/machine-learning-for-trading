<a id="crypto-perpetuals-funding"></a>

# 加密货币永续合约资金费

以币安永续期货为例，研究这类资产特有的收益来源：每隔 8 小时结算资金费时，多空双方之间转移的款项。十九个永续合约构成全书最小的横截面，在不属于日内案例的策略中，决策频率最高。因此，研究特别关注 K 线收完后才能使用的信息、官方资金费现金流、交易成本，以及验证集仅分两折所带来的不确定性。

<a id="at-a-glance"></a>

## 概览

| 项目 | 内容 |
| --- | --- |
| 资产类别 | 加密货币永续期货 |
| 频率 | 每 8 小时一次，与资金费结算对齐 |
| 标的池 | 19 个永续合约交易对 |
| 历史区间 | 2020-2025 |
| 主要标签 | `fwd_ret_8h` |
| 验证设计 | 2 折，每折训练 2 年、验证 1 年 |
| 成本模型 | 挂单成交（maker）2 个基点，主动吃单（taker）4 个基点 |

<a id="pipeline"></a>

## 研究流程

| 阶段 | 笔记本 | 章节 | 说明 | 写入内容 |
| --- | --- | --- | --- | --- |
| 可行性 | [`01_feasibility_analysis`](01_feasibility_analysis.ipynb) | 第 6 章 | 检查资金费结算时点的标的池广度、价格变动相对手续费的幅度、溢价的持续性和滚动前推划分。 | 无，合约清单已固定在 `setup.yaml` 中 |
| 标签 | [`02_labels`](02_labels.ipynb) | 第 7 章 | 构造未来收益率和类别标签，排除标签结束时点落入留出期的观测；各折根据 `setup.yaml` 和标签时间轴生成，此处不写入折的定义 | 每种标签在 `labels/` 中写入一份 Parquet（`fwd_ret_8h` 以及 `fwd_ret_24h`、`fwd_dir_8h`、`fwd_dir_8h_3c` 三个变体），各带一份 `.digest.json` 配套文件 |
| 金融特征 | [`03_financial_features`](03_financial_features.ipynb) | 第 8 章 | 生成 39 个涵盖溢价、资金费、动量、波动率及流动性的特征。 | `features/financial.parquet` |
| 基于模型的特征 | [`04_model_based_features`](04_model_based_features.ipynb) | 第 9 章 | 针对每一折，只拟合此前的数据，新增五个波动率与市场状态特征。 | `features/model_based.parquet` |
| 评估 | [`05_evaluation`](05_evaluation.ipynb) | 第 7-9 章 | 按标准标签时间轴，评估训练实际使用的那份 44 特征数据表。 | `evaluation/triage_ledger.parquet`, `evaluation/ic_timeseries.parquet` |
| 线性模型 | [`06_linear`](06_linear.ipynb) | 第 11 章 | 对岭回归、Lasso 和 ElasticNet 的完整参数网格逐一拟合并验证。 | 训练运行记录和预测集登记在 `run_log/registry.db`，系数保存在 `run_log/training/{hash}/`，评分保存在 `run_log/predictions/{hash}/` |
| 梯度提升 | [`07_gbm`](07_gbm.ipynb) | 第 12 章 | 在 CUDA 上训练 LightGBM 网格，保存各个提升树模型文件及其预测。 | 训练运行记录与预测集，提升树模型、`learning_curves.parquet` 和 `fold_metrics.parquet` 保存在 `run_log/training/{hash}/` |
| 表格深度学习 | [`08_tabular_dl`](08_tabular_dl.ipynb) | 第 12 章 | 在同一份用指纹标识的数据表上训练 TabM 并保存检查点。 | 训练运行记录与预测集，检查点保存在 `run_log/training/tabular_dl/` |
| LSTM | [`09_dl_lstm`](09_dl_lstm.ipynb) | 第 13 章 | 在 CUDA 上评估使用过去 60 根 K 线、不读取未来数据的循环网络序列。 | 训练运行记录与预测集，检查点保存在 `run_log/training/deep_learning/` |
| TCN | [`10_dl_tcn`](10_dl_tcn.ipynb) | 第 13 章 | 在相同的序列输入约定下评估扩张因果卷积。 | 训练运行记录与预测集，检查点保存在 `run_log/training/deep_learning/` |
| 因果双重机器学习 | [`11_causal_dml`](11_causal_dml.ipynb) | 第 15 章 | 检验调整后基差溢价能否作因果解释。 | 注册表的 `causal_runs` 表中新增一行 |
| 模型分析 | [`12_model_analysis`](12_model_analysis.ipynb) | 第 12-15 章 | 在同一份实际存储的验证面板上，比较当前四个模型家族各自排名第一的配置。 | 无，只读取注册表 |
| 回测 | [`13_backtest`](13_backtest.ipynb) | 第 16 章 | 对每个预测集按等权建立仓位，使用已结束 K 线的价格和官方资金费进行回测。 | 每组预测集与入场方案产生一项回测记录，`daily_returns.parquet`、`weights.parquet`、`trades.parquet`、`fills.parquet`、`equity.parquet`、`portfolio_state.parquet` 和 `spec.json` 保存在 `run_log/backtest/{hash}/` |
| 投资组合 | [`14_portfolio_management`](14_portfolio_management.ipynb) | 第 17 章 | 在这个较小的横截面上只用当时的信息，对入选的候选方案比较六种仓位配置方法。 | 每个变体产生一项回测记录，文件布局同上 |
| 风险 | [`15_risk_management`](15_risk_management.ipynb) | 第 19 章 | 比较十四种提前退出仓位的方法，涵盖预设规则以及在验证期前校准的规则。 | 每个变体产生一项回测记录，文件布局同上 |
| 成本 | [`16_costs`](16_costs.ipynb) | 第 18 章 | 使用风险管理阶段选出的配置，衡量入选策略能承受多少交易摩擦；比较只计价格与计入资金费两种口径下的盈亏平衡点。 | 每个变体产生一项回测记录，文件布局同上 |
| 留出集预测 | [`17_holdout_predictions`](17_holdout_predictions.ipynb) | 第 20 章 | 用留出窗口之前结束的历史数据重新拟合已选配置。在验证集上筛选出的结果，不能同时充当证明筛选合理的证据。 | `training_runs` 中一行，以及 `prediction_sets` 中一行标记为 `split='holdout'` 的记录 |
| 留出集回测 | [`18_holdout_backtest`](18_holdout_backtest.ipynb) | 第 20 章 | 使用已确定的仓位规模、风控规则和成本交易留出集预测 | `backtest_runs` 中一行标记为 `stage='holdout'` 的记录 |
| 综合分析 | [`19_strategy_analysis`](19_strategy_analysis.ipynb) | 第 20 章 | 作出整个案例要解决的最终选择，报告它是在多少个候选中胜出、估计区间有多宽，以及校正选择偏差后还有哪些结论成立 | 无，只读取注册表 |

<a id="running"></a>

## 运行方法

从仓库根目录运行笔记本。07-10 需要 CUDA，其余使用 CPU。

```bash
uv run python case_studies/crypto_perps_funding/01_feasibility_analysis.py
uv run python case_studies/crypto_perps_funding/02_labels.py
uv run python case_studies/crypto_perps_funding/03_financial_features.py
uv run python case_studies/crypto_perps_funding/04_model_based_features.py
uv run python case_studies/crypto_perps_funding/05_evaluation.py
uv run python case_studies/crypto_perps_funding/06_linear.py
uv run python case_studies/crypto_perps_funding/07_gbm.py
uv run python case_studies/crypto_perps_funding/08_tabular_dl.py
uv run python case_studies/crypto_perps_funding/09_dl_lstm.py
uv run python case_studies/crypto_perps_funding/10_dl_tcn.py
uv run python case_studies/crypto_perps_funding/11_causal_dml.py
uv run python case_studies/crypto_perps_funding/12_model_analysis.py
uv run python case_studies/crypto_perps_funding/13_backtest.py
uv run python case_studies/crypto_perps_funding/14_portfolio_management.py
uv run python case_studies/crypto_perps_funding/15_risk_management.py
uv run python case_studies/crypto_perps_funding/16_costs.py
uv run python case_studies/crypto_perps_funding/17_holdout_predictions.py
uv run python case_studies/crypto_perps_funding/18_holdout_backtest.py
uv run python case_studies/crypto_perps_funding/19_strategy_analysis.py
```

自 12 之后，运行顺序不可随意调换。所有模型家族都登记预测、所有等权基线都已生成后，逐级筛选才有效。17 和 18 只针对 19 所报告的配置开启一次留出集。

<a id="results"></a>

## 结果

本说明介绍案例是怎样构建的。研究结果不在此重复列示，因为每次重新推导案例都会重建注册表，复制到正文里的数值只能保证在下次重建之前有效。

[`19_strategy_analysis`](19_strategy_analysis.ipynb) 读取注册表，报告最终选定的配置及其区间估计证据。具体结果以该笔记本和它所读取的注册表为依据。

要直接查看结果，无须训练模型。下载已发布的数据包即可，里面含有注册表及其所引用的结果文件：

```bash
uv run python scripts/download_artifacts.py --cs crypto_perps_funding
```

已发布两个不同代际的数据包，并非同一份文件的前后修订。`v3.1.0-artifacts` 是当前版，上述命令下载的就是该版；`v3.0.0-artifacts` 保留最初发布的结果。3.1 版重建时重新生成了所有按内容寻址的哈希键，因此从一个包取得的哈希值无法在另一个包中解析。

<a id="run-log"></a>

## 运行日志

`run_log/registry.db` 记录每次训练、每组预测和每次回测，以产生相应结果的规格的哈希值寻址。相关结果文件保存在旁边的 `run_log/training/`、`run_log/predictions/` 和 `run_log/backtest/` 目录下。
