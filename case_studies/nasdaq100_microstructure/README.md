<a id="case-study-nasdaq-100-microstructure"></a>

# 案例研究：纳斯达克 100 指数成分股的市场微观结构

本案例使用 AlgoSeek 的成交与报价（TAQ）数据生成的 15 分钟 K 线，覆盖 115 只曾入选纳斯达克 100 的股票，检验订单流、报价陈旧程度和相对价差等微观结构信号，能否产生可交易的日内超额收益。这是全书频率最高的案例。研究先观察在完整标的池中，较高的成本下限怎样侵蚀原始信号，再检验两项调整是否有效：根据成本可行性筛选标的池，并以集成方式选择模型。从诊断成本、筛选标的池，到把模型选择视为不确定性下的估计问题，这一轮迭代就是本案例的学习重点。

<a id="at-a-glance"></a>

## 概览

| 项目 | 内容 |
| ---------- | ------- |
| 资产类别 | 美国股票（纳斯达克 100） |
| 频率 | 15 分钟 K 线 |
| 标的池 | 115 只股票 |
| 历史区间 | 2020-2021 |
| 主要标签 | fwd_ret_15m |
| 交叉验证折数 | 2 折（每折训练 6 个月、验证 6 个月） |
| 成本模型 | per_share_plus_spread（每股 $0.0035 加上实测的半价差，交易摩擦下限为 5 个基点） |

<a id="pipeline"></a>

## 研究流程

| 阶段 | 笔记本 | 章节 | 说明 | 写入内容 |
| ------- | ---------- | --------- | ------------- | -------- |
| 可行性 | [`01_feasibility_analysis`](01_feasibility_analysis.ipynb) | 第 6 章 | 逐标的实测往返交易成本，按期限检查标的池广度以及价格变动能否覆盖成本，分析收益持续性，演示滚动前推 | `liquidity_profile.parquet` |
| 标签 | [`02_labels`](02_labels.ipynb) | 第 7 章 | 未来 15 分钟、5 分钟和 60 分钟收益率 | 每种标签在 `labels/` 中写入一份 Parquet（`fwd_ret_15m` 及 `fwd_ret_5m`、`fwd_ret_60m`、`fwd_dir_15m` 三个变体） |
| 特征 | [`03_financial_features`](03_financial_features.ipynb) | 第 8 章 | 订单流、价差、波动率及微观结构特征 | `features/financial.parquet` |
| 时序模型特征 | [`04_model_based_features`](04_model_based_features.ipynb) | 第 9 章 | 以滚动前推方式构建描述日内规律的时序特征 | `features/model_based.parquet` |
| 评估 | [`05_evaluation`](05_evaluation.ipynb) | 第 7--9 章 | 对 66 个金融与时序特征诊断特征与标签的信息系数 | `evaluation/triage_ledger.parquet`, `evaluation/ic_timeseries.parquet` |
| 线性模型 | [`06_linear`](06_linear.ipynb) | 第 11 章 | 在全书最丰富的特征空间上建立岭回归基线 | 训练运行记录和预测集登记在 `run_log/registry.db`，系数保存在 `run_log/training/{hash}/`，评分保存在 `run_log/predictions/{hash}/` |
| GBM | [`07_gbm`](07_gbm.ipynb) | 第 12 章 | 在超过 13M（1,300 万）个 15 分钟频率的训练样本上训练 LightGBM | 训练运行记录与预测集，提升树模型、`learning_curves.parquet` 和 `fold_metrics.parquet` 保存在 `run_log/training/{hash}/` |
| NLinear | [`08_dl_nlinear`](08_dl_nlinear.ipynb) | 第 13 章 | 为日内微观结构信号建立精简的时序基线 | 训练运行记录与预测集，检查点保存在 `run_log/training/deep_learning/` |
| LSTM | [`09_dl_lstm`](09_dl_lstm.ipynb) | 第 13 章 | 用循环网络的记忆机制捕捉短暂的订单流与价差变化 | 训练运行记录与预测集，检查点保存在 `run_log/training/deep_learning/` |
| TCN | [`10_dl_tcn`](10_dl_tcn.ipynb) | 第 13 章 | 通过扩张因果卷积识别日内时序规律 | 训练运行记录与预测集，检查点保存在 `run_log/training/deep_learning/` |
| PatchTST | [`11_dl_patchtst`](11_dl_patchtst.ipynb) | 第 13 章 | 用多尺度分块注意力处理分钟 K 线序列 | 训练运行记录与预测集，检查点保存在 `run_log/training/deep_learning/` |
| 因果双重机器学习 | [`12_causal_dml`](12_causal_dml.ipynb) | 第 15 章 | 带方向的成交量占比是否对未来 15 分钟收益率有因果作用？ | 注册表的 `causal_runs` 表中新增一行 |
| 模型分析 | [`13_model_analysis`](13_model_analysis.ipynb) | -- | 比较各模型的 IC，并诊断不同交叉验证折之间的稳定性 | 无，只读取注册表 |
| 回测 | [`14_backtest`](14_backtest.ipynb) | 第 16 章 | 模拟策略，展示交易成本如何导致策略失效 | 每组预测集与入场方案产生一项回测记录，`daily_returns.parquet`、`weights.parquet`、`trades.parquet`、`fills.parquet`、`equity.parquet`、`portfolio_state.parquet` 和 `spec.json` 保存在 `run_log/backtest/{hash}/` |
| 投资组合 | [`15_portfolio_management`](15_portfolio_management.ipynb) | 第 17 章 | 比较日内金额中性约束下的配置方法 | 每种配置方法产生一项回测记录，文件布局同上 |
| 风险 | [`16_risk_management`](16_risk_management.ipynb) | 第 19 章 | 日内风控与仓位级退出规则 | 每种风控规则变体产生一项回测记录，文件布局同上 |
| 成本 | [`17_costs`](17_costs.ipynb) | 第 18 章 | 核心成本分析：以各成本计入前阶段的领先运行结果为对象，拆分价差、市场冲击及佣金 | 每档成本产生一项回测记录，文件布局同上 |
| 留出集预测 | [`18_holdout_predictions`](18_holdout_predictions.ipynb) | 第 20 章 | 重新拟合所选配置。所用历史数据在 2021-07-01 之前截止并留出一个标签缓冲区，随后写入整个留出窗口的预测 | 一项训练记录，一组标记为 `split='holdout'` 的预测 |
| 留出集回测 | [`19_holdout_backtest`](19_holdout_backtest.ipynb) | 第 20 章 | 按案例已经确定的仓位规模和风控规则，仅对这些预测执行一次交易回测 | 一项标记为 `stage='holdout'` 的回测记录 |
| 策略分析 | [`20_strategy_analysis`](20_strategy_analysis.ipynb) | 第 20 章 | 端到端评估策略，包括 IC、夏普比率和成本分析 | `results/strategy_assessment.json`, `20_strategy_synthesis/output/nasdaq100_microstructure/nasdaq100_microstructure_tearsheet.html` |

<a id="running"></a>

## 运行方法

```bash
# 从仓库根目录运行
uv run python case_studies/nasdaq100_microstructure/01_feasibility_analysis.py
uv run python case_studies/nasdaq100_microstructure/02_labels.py
uv run python case_studies/nasdaq100_microstructure/03_financial_features.py
uv run python case_studies/nasdaq100_microstructure/04_model_based_features.py
uv run python case_studies/nasdaq100_microstructure/05_evaluation.py
uv run python case_studies/nasdaq100_microstructure/06_linear.py
uv run python case_studies/nasdaq100_microstructure/07_gbm.py
uv run python case_studies/nasdaq100_microstructure/08_dl_nlinear.py
uv run python case_studies/nasdaq100_microstructure/09_dl_lstm.py
uv run python case_studies/nasdaq100_microstructure/10_dl_tcn.py
uv run python case_studies/nasdaq100_microstructure/11_dl_patchtst.py
uv run python case_studies/nasdaq100_microstructure/12_causal_dml.py
uv run python case_studies/nasdaq100_microstructure/13_model_analysis.py
uv run python case_studies/nasdaq100_microstructure/14_backtest.py
uv run python case_studies/nasdaq100_microstructure/15_portfolio_management.py
uv run python case_studies/nasdaq100_microstructure/16_risk_management.py
uv run python case_studies/nasdaq100_microstructure/17_costs.py
uv run python case_studies/nasdaq100_microstructure/18_holdout_predictions.py
uv run python case_studies/nasdaq100_microstructure/19_holdout_backtest.py
uv run python case_studies/nasdaq100_microstructure/20_strategy_analysis.py
```

<a id="results"></a>

## 结果

本说明介绍案例是怎样构建的。研究结果不在此重复列示，因为每次重新推导案例都会重建注册表，复制到正文里的数值只能保证在下次重建之前有效。

[`20_strategy_analysis`](20_strategy_analysis.ipynb) 读取注册表，报告最终选定的配置及其区间估计证据。具体结果以该笔记本和它所读取的注册表为依据。

要直接查看结果，无须训练模型。下载已发布的数据包即可，里面含有注册表及其所引用的结果文件：

```bash
uv run python scripts/download_artifacts.py --cs nasdaq100_microstructure
```

已发布两个不同代际的数据包，并非同一份文件的前后修订。`v3.1.0-artifacts` 是当前版，上述命令下载的就是该版；`v3.0.0-artifacts` 保留最初发布的结果。3.1 版重建时重新生成了所有按内容寻址的哈希键，因此从一个包取得的哈希值无法在另一个包中解析。

<a id="run-log"></a>

## 运行日志

`run_log/registry.db` 记录每次训练、每组预测和每次回测，以产生相应结果的规格的哈希值寻址。相关结果文件保存在旁边的 `run_log/training/`、`run_log/predictions/` 和 `run_log/backtest/` 目录下。
