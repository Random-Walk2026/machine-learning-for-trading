<a id="case-study-sp-500-equity--option-analytics"></a>

# 案例研究：标普 500 股票与期权分析

本案例使用上市期权的信息交易标普 500 股票。研究结合 2017 至 2021 年 633 只股票的日 K 线与期权衍生特征，包括隐含波动率水平、偏斜、期限结构和方差风险溢价。决策使用周五收盘时可得的信息，期权特征滞后一天，交易于下周一开盘执行。重点在于期权信息经历按历史时点构建特征、每周组建组合、交易成本、风险控制，以及一次市场状态转变后，是否仍能发挥作用。

<a id="at-a-glance"></a>

## 概览

| 项目 | 内容 |
| --- | --- |
| 资产类别 | 标普 500 股票，预测变量来自期权 |
| 频率 | 日频输入，每周五收盘决策 |
| 历史区间 | 2017-2021 |
| 标的池 | 有上市期权数据覆盖的 633 只股票 |
| 输入 | AlgoSeek 标普 500 日 K 线和已生成并存储的日频期权曲面 |
| 主要标签 | `fwd_ret_5d` |
| 评估 | 两折滚动前推验证，设置 10 个交易时段的隔离期，2021 年为留出期 |
| 执行 | 周五收盘后决策，周一开盘执行；期权特征滞后一天 |
| 成本模型 | 在配置给定的中间成本水平下往返为 13 个基点，压力测试网格为 0-50 个基点 |
| 留出期 | 2021 年；较早的研究版本已经观察过这段时期，见下文说明 |

在本轮参数网格建立之前，先前的 IPCA 研究版本已查看过 2021 年留出期，后来的重建取代了该版本。因此，笔记本报告验证期证据，样本外是否有效仍未确定；不能把已经看过的窗口再次当作全新的验证机会。

<a id="pipeline"></a>

## 研究流程

| 阶段 | 笔记本 | 章节 | 学习内容 | 写入内容 |
| --- | --- | ---: | --- | -------- |
| 可行性 | [`01_feasibility_analysis`](01_feasibility_analysis.ipynb) | 6 | 检查期权覆盖范围、周频决策节奏，以及扣除股票交易成本后是否仍有足够空间值得研究。 | 无，证据保留在笔记本中 |
| 标签 | [`02_labels`](02_labels.ipynb) | 7 | 按滚动前推边界构造未来五日和十日的收益率、风险调整收益及方向标签。 | `labels/fwd_ret_5d.parquet`, `labels/fwd_ret_10d.parquet`, `labels/fwd_ret_risk_adj_5d.parquet`, `labels/fwd_dir_5d.parquet`, `labels/fwd_dir_10d.parquet` |
| 金融特征 | [`03_financial_features`](03_financial_features.ipynb) | 8 | 将滞后的隐含波动率曲面与已实现波动率、动量及流动性特征连接。 | `features/financial.parquet` |
| 时序特征 | [`04_model_based_features`](04_model_based_features.ipynb) | 9 | 只沿时间向前计算 GJR-GARCH 波动率特征，并记录已固定的、基于单一起始点计算的特征版本。 | `features/model_based.parquet` |
| 评估 | [`05_evaluation`](05_evaluation.ipynb) | 7-9 | 在模型选择前审计数据覆盖率、陈旧程度、日度 IC 以及采用 HAC 估计的不确定性。 | `evaluation/triage_ledger.parquet`, `evaluation/ic_timeseries.parquet` |
| 线性模型 | [`06_linear`](06_linear.ipynb) | 11 | 在标签面板上建立带正则化的线性模型和分类模型基线。 | 训练运行记录和预测集登记在 `run_log/registry.db`，系数保存在 `run_log/training/{hash}/`，评分保存在 `run_log/predictions/{hash}/` |
| 梯度提升 | [`07_gbm`](07_gbm.ipynb) | 12 | 训练 LightGBM 的各项配置，并记录覆盖全部交叉验证折的验证预测。 | 训练运行记录与预测集，提升树模型、`learning_curves.parquet` 和 `fold_metrics.parquet` 保存在 `run_log/training/{hash}/` |
| 表格深度学习 | [`08_tabular_dl`](08_tabular_dl.ipynb) | 12 | 在股票与期权特征组成的面板上评估 TabM 集成。 | 训练运行记录与预测集，检查点保存在 `run_log/training/tabular_dl/` |
| LSTM | [`09_dl_lstm`](09_dl_lstm.ipynb) | 13 | 检验循环序列结构能否在按决策时点构建的特征基础上带来改进。 | 训练运行记录与预测集，检查点保存在 `run_log/training/deep_learning/` |
| PatchTST | [`10_dl_patchtst`](10_dl_patchtst.ipynb) | 13 | 检验多尺度分块注意力和不同检查点结果的稳定性。 | 训练运行记录与预测集，检查点保存在 `run_log/training/deep_learning/` |
| 潜在因子索引 | [`11_latent_factors`](11_latent_factors.ipynb) | 14 | 比较潜在因子模型家族，并指向每种模型的具体实现。 | 无，只读取注册表 |
| PCA | [`11a_pca`](11a_pca.ipynb) | 14 | 在每个训练折内，使用持续覆盖的面板拟合 PCA。 | 训练运行记录与预测集 |
| IPCA | [`11b_ipca`](11b_ipca.ipynb) | 14 | 在非平衡面板上估计以公司特征为条件的因子。 | 训练运行记录与预测集 |
| 条件自编码器 | [`11c_conditional_autoencoder`](11c_conditional_autoencoder.ipynb) | 14 | 学习非线性的条件因子敞口，严格遵守各折边界。 | 训练运行记录与预测集 |
| 随机贴现因子 | [`11d_stochastic_discount_factor`](11d_stochastic_discount_factor.ipynb) | 14 | 估计神经网络随机贴现因子（SDF），比较不同检查点的稳定性。 | 训练运行记录与预测集 |
| 监督式自编码器 | [`11e_supervised_autoencoder`](11e_supervised_autoencoder.ipynb) | 14 | 以收益率为监督信号学习潜在因子，并按检查点报告不确定性。 | 训练运行记录与预测集 |
| 因果双重机器学习 | [`12_causal_dml`](12_causal_dml.ipynb) | 15 | 通过滚动前推的双重机器学习（DML）和对面板依赖稳健的推断，估计 `ivrv_spread` 的效应。 | 注册表的 `causal_runs` 表中新增一行 |
| 模型分析 | [`13_model_analysis`](13_model_analysis.ipynb) | 11-15 | 针对样本覆盖完整的模型家族，结合带 HAC 区间的日度 IC 及特征来源记录进行比较。 | 无，只读取注册表 |
| 等权基线 | [`14_backtest`](14_backtest.ipynb) | 16 | 对排名前 k 的标的运行等权基线，并在选择时考虑覆盖范围。 | 每组预测集与入场方案产生一项回测记录，`daily_returns.parquet`、`weights.parquet`、`trades.parquet`、`fills.parquet`、`equity.parquet`、`portfolio_state.parquet` 和 `spec.json` 保存在 `run_log/backtest/{hash}/` |
| 资产配置 | [`15_portfolio_management`](15_portfolio_management.ipynb) | 17 | 对入围的十个模型配置比较五种备选配置方法。 | 每种配置方法产生一项回测记录，文件布局同上 |
| 风险 | [`16_risk_management`](16_risk_management.ipynb) | 19 | 比较 14 项预先指定的固定风控，并估计配对收益差的不确定性。 | 每种风控规则变体产生一项回测记录，文件布局同上 |
| 成本 | [`17_costs`](17_costs.ipynb) | 18 | 对风险阶段表现最佳的一项配置，在完整的 17 点成本网格上重放回测。 | 每档成本产生一项回测记录，文件布局同上 |
| 留出集预测 | [`18_holdout_predictions`](18_holdout_predictions.ipynb) | 20 | 利用 2021 年之前的全部历史重新拟合选定配置，对留出期生成预测。 | 一项训练记录和一组预测 |
| 留出集回测 | [`19_holdout_backtest`](19_holdout_backtest.ipynb) | 20 | 保持选定策略不变，对留出集预测运行回测。 | 一项标记为 `stage='holdout'` 的回测记录，文件布局同上 |
| 策略评估 | [`20_strategy_analysis`](20_strategy_analysis.ipynb) | 20 | 汇总案例确实建立的结论，并说明留出期能够支持哪些主张。 | 无，只读取注册表 |

<a id="running"></a>

## 运行方法

在锁定依赖版本的环境中，从仓库根目录运行本流程。将 `ML4T_DATA_PATH` 指向包含 `equities/market/sp500/daily_bars.parquet` 和 `equities/market/sp500/options_surface_daily.parquet` 的目录。股票 K 线随仓库提供，位于 `data/equities/market/sp500/daily_bars.parquet`，已获 AlgoSeek 许可再分发，无须申请账户、密钥或许可证。凡据此发表成果，应注明数据来自 [algoseek.com](https://algoseek.com)。如果本地已有生成好的期权曲面研究文件，加载器会提供该文件；若缺少数据，会抛出错误并提示如何获取。

```bash
uv sync --frozen

for notebook in \
  01_feasibility_analysis 02_labels 03_financial_features 04_model_based_features \
  05_evaluation 06_linear 07_gbm 08_tabular_dl 09_dl_lstm 10_dl_patchtst \
  11a_pca 11b_ipca 11c_conditional_autoencoder \
  11d_stochastic_discount_factor 11e_supervised_autoencoder 11_latent_factors \
  12_causal_dml \
  13_model_analysis 14_backtest 15_portfolio_management 16_risk_management \
  17_costs 18_holdout_predictions 19_holdout_backtest 20_strategy_analysis
do
  uv run python "case_studies/sp500_equity_option_analytics/${notebook}.py"
done
```

在支持 CUDA 的机器上，从头完成一次生产规模运行需要数小时，主要耗时在深度学习和潜在因子训练。CPU 也能运行，但慢得多。如果发布包中的注册表和结果文件就位，程序会复用已有哈希值对应的结果，笔记本也会报告每次缓存命中。所有模型预测与等权基线都生成之后，贪心式逐级筛选才成立；不要无提示地跳过某类模型，也不要在基线不完整时直接开始下游步骤。

结果以 `run_log/registry.db` 为准，按内容寻址的文件分别位于 `run_log/training/`、`run_log/predictions/` 和 `run_log/backtest/`。旧版的 `results/*.json` 文件不再使用。

<a id="results"></a>

## 结果

本说明介绍案例是怎样构建的。研究结果不在此重复列示，因为每次重新推导案例都会重建注册表，复制到正文里的数值只能保证在下次重建之前有效。

[`20_strategy_analysis`](20_strategy_analysis.ipynb) 读取注册表，报告最终选定的配置及其区间估计证据。具体结果以该笔记本和它所读取的注册表为依据。

要直接查看结果，无须训练模型。下载已发布的数据包即可，里面含有注册表及其所引用的结果文件：

```bash
uv run python scripts/download_artifacts.py --cs sp500_equity_option_analytics
```

已发布两个不同代际的数据包，并非同一份文件的前后修订。`v3.1.0-artifacts` 是当前版，上述命令下载的就是该版；`v3.0.0-artifacts` 保留最初发布的结果。3.1 版重建时重新生成了所有按内容寻址的哈希键，因此从一个包取得的哈希值无法在另一个包中解析。

<a id="run-log"></a>

## 运行日志

`run_log/registry.db` 记录每次训练、每组预测和每次回测，以产生相应结果的规格的哈希值寻址。相关结果文件保存在旁边的 `run_log/training/`、`run_log/predictions/` 和 `run_log/backtest/` 目录下。
