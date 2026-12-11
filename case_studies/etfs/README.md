<a id="case-study-etf-cross-asset-exposures"></a>

# 案例研究：用 ETF 获取跨资产敞口

本案例把 ML4T 工作流程用于 100 只交易所交易基金（ETF），涵盖股票、固定收益、商品、货币和房地产。ETF 采用标准化定价，流动性充足，覆盖广泛的资产类别，并且可以按同一频率调仓，因此很适合用来研究跨资产轮动。

在本书各案例中，这套设定的交易成本条件最有利：只做多，按排名选入组合并重新平衡，每月月末做一次决策，标签是未来 21 天的收益率，单边交易成本为 5–15 个基点。这个频率也适合用来做全书覆盖模型家族最多的一次比较。线性模型、梯度提升机（GBM）、表格深度学习、序列深度学习、潜在因子模型和因果双重机器学习（DML）全部使用同一份特征面板训练。案例要说明的是信息系数（IC）与夏普比率之间的差异：按秩相关衡量表现最好的模型家族，按交易策略的夏普比率衡量未必仍然最好。经过各阶段后，哪一组预测最终能取得最高的夏普比率，还取决于如何构建投资组合。这也是为什么第 16–20 章用 ETF 案例贯穿同一个问题：预测质量是怎样经由投资组合构建影响最终业绩的？

<a id="at-a-glance"></a>

## 案例概况

| 属性 | 取值 |
|---|---|
| 资产类别 | 跨资产类别的 ETF |
| 频率 | 日度数据，每月决策 |
| 标的范围 | 9 个类别、共 100 只 ETF |
| 历史区间 | 2006–2025 年 |
| 主要标签 | fwd_ret_21d |
| 交叉验证 | 8 折，每折训练 10 年、验证 1 年 |
| 成本模型 | 成本不可忽视，单边 5–15 个基点 |

<a id="pipeline"></a>

## 研究流程

| 阶段 | 笔记本 | 章节 | 说明 | 写入内容 |
|---|---|---|---|---|
| 可行性 | [`01_feasibility_analysis`](01_feasibility_analysis.ipynb) | 第 6 章 | 标的范围的广度、各历史时点的准入资格、价格变动幅度与成本的比较、信号载体的持续性，以及向前滚动验证示范 | `eligibility.csv` |
| 标签 | [`02_labels`](02_labels.ipynb) | 第 7 章 | 构造 21 天和 5 天远期收益率，按标签窗口的结束时点封存样本。各折由 `setup.yaml` 和标签时间轴推导，不在此处写入 | `labels/fwd_ret_21d.parquet`、`labels/fwd_ret_5d.parquet`，每份文件配有一个 `.digest.json` 文件 |
| 金融特征 | [`03_financial_features`](03_financial_features.ipynb) | 第 8 章 | 动量、波动率和跨资产排名特征 | `features/financial.parquet` |
| 时序特征 | [`04_model_based_features`](04_model_based_features.ipynb) | 第 9 章 | 从向前滚动拟合中提取 ARIMA、隐马尔可夫模型（HMM）和频谱特征 | `features/model_based.parquet` |
| 评估 | [`05_evaluation`](05_evaluation.ipynb) | 第 7-9 章 | 对构造出的全部特征，检验各特征与标签之间的信息系数（IC） | `evaluation/triage_ledger.parquet`、`evaluation/ic_timeseries.parquet` |
| 线性模型 | [`06_linear`](06_linear.ipynb) | 第 11 章 | 使用岭回归、LASSO 和弹性网络建立跨资产动量的比较基准 | 训练运行与预测集存入 `run_log/registry.db`；系数在 `run_log/training/{hash}/` 下，评分在 `run_log/predictions/{hash}/` 下 |
| 梯度提升机（GBM） | [`07_gbm`](07_gbm.ipynb) | 第 12 章 | 使用 LightGBM 与 Optuna 检验非线性交互作用 | 训练运行与预测集；提升模型、`learning_curves.parquet` 和 `fold_metrics.parquet` 保存在 `run_log/training/{hash}/` 下 |
| 表格深度学习 | [`08_tabular_dl`](08_tabular_dl.ipynb) | 第 12 章 | 采用秩 1 适配器的 TabM 多层感知机集成 | 训练运行与预测集；检查点保存在 `run_log/training/tabular_dl/` 下 |
| LSTM | [`09_dl_lstm`](09_dl_lstm.ipynb) | 第 13 章 | 在 ETF 收益的连续时间窗口上施加时序门控 | 训练运行与预测集；检查点保存在 `run_log/training/deep_learning/` 下 |
| TSMixer | [`10_dl_tsmixer`](10_dl_tsmixer.ipynb) | 第 13 章 | 沿时间维和特征维混合信息，以识别不同资产的领先–滞后关系 | 训练运行与预测集；检查点保存在 `run_log/training/deep_learning/` 下 |
| NLinear | [`10a_dl_nlinear`](10a_dl_nlinear.ipynb) | 第 13 章 | 可称为序列模型的最简基准：没有门控、递归或混合层。上面两种较复杂的模型都应当与它比较 | 训练运行与预测集；检查点保存在 `run_log/training/deep_learning/` 下 |
| 潜在因子（索引） | [`11_latent_factors`](11_latent_factors.ipynb) | 第 14 章 | 下列五本潜在因子笔记本的索引；打印它们登记的最佳 IC | 仅读取登记库，无写入 |
| PCA | [`11a_pca`](11a_pca.ipynb) | 第 14 章 | 用主成分作为这组方法中采用稳定标识符的比较基准 | 训练运行与预测集 |
| IPCA | [`11b_ipca`](11b_ipca.ipynb) | 第 14 章 | 使用工具变量主成分分析，由资产特征决定因子载荷 | 训练运行与预测集 |
| 条件自编码器 | [`11c_conditional_autoencoder`](11c_conditional_autoencoder.ipynb) | 第 14 章 | 联合估计因子与非线性的贝塔载荷函数 | 训练运行与预测集 |
| 随机折现因子（SDF） | [`11d_stochastic_discount_factor`](11d_stochastic_discount_factor.ipynb) | 第 14 章 | 以横截面资产定价为目标估计因子，构建随机折现因子 | 训练运行与预测集 |
| 监督式自编码器 | [`11e_supervised_autoencoder`](11e_supervised_autoencoder.ipynb) | 第 14 章 | 以收益率标签作为训练目标，而非重构输入 | 训练运行与预测集 |
| 因果双重机器学习 | [`12_causal_dml`](12_causal_dml.ipynb) | 第 15 章 | 动量会导致未来 ETF 收益发生变化，还是仅仅反映了混杂因素？ | 在登记库的 `causal_runs` 中新增一行 |
| 模型分析 | [`13_model_analysis`](13_model_analysis.ipynb) | 第 11-15 章 | 比较不同模型家族的 IC，检验结果对检查点选择的敏感性，以及各折结果的稳定性 | 仅读取登记库，无写入 |
| 回测 | [`14_backtest`](14_backtest.ipynb) | 第 16 章 | 模拟策略，以等权配置作为证伪检验的比较基准 | 每组预测与入场方案的组合各有一次回测。`daily_returns.parquet`、`weights.parquet`、`trades.parquet`、`fills.parquet`、`equity.parquet`、`portfolio_state.parquet` 和 `spec.json` 保存在 `run_log/backtest/{hash}/` 下 |
| 投资组合 | [`15_portfolio_management`](15_portfolio_management.ipynb) | 第 17 章 | 按评分加权、风险平价、波动率倒数加权、均值–方差优化（MVO）、层次风险平价（HRP）及保形加权配置 | 每种配置方法各有一次回测，产物目录结构同上 |
| 风险管理 | [`16_risk_management`](16_risk_management.ipynb) | 第 19 章 | 依据样本内最大不利变动（MAE）的分布，校准持仓层面的固定止损、移动止损和按持有时间退出规则 | 每种叠加风控方案各有一次回测，产物目录结构同上 |
| 交易成本 | [`17_costs`](17_costs.ipynb) | 第 18 章 | 估计交易成本如何影响动量策略的优势 | 每个成本水平各有一次回测，产物目录结构同上 |
| 留出集预测 | [`18_holdout_predictions`](18_holdout_predictions.ipynb) | 第 20 章 | 仅使用留出窗口开始前的历史数据重新拟合选中的配置 | 在 `split='holdout'` 条件下，`training_runs` 和 `prediction_sets` 中各写入一行 |
| 留出集回测 | [`19_holdout_backtest`](19_holdout_backtest.ipynb) | 第 20 章 | 按已经确定的仓位、叠加风控和成本参数，模拟交易留出集上的预测 | 在 `stage='holdout'` 条件下，`backtest_runs` 中写入一行 |
| 策略分析 | [`20_strategy_analysis`](20_strategy_analysis.ipynb) | 第 20 章 | 结合 IC、夏普比率与成本，对策略作端到端评估 | `results/strategy_assessment.json`、`20_strategy_synthesis/output/etfs/etfs_tearsheet.html`；不向登记库写入 |

<a id="running"></a>

## 运行方法

```bash
# 从仓库根目录运行
uv run python case_studies/etfs/01_feasibility_analysis.py
uv run python case_studies/etfs/02_labels.py
uv run python case_studies/etfs/03_financial_features.py
uv run python case_studies/etfs/04_model_based_features.py
uv run python case_studies/etfs/05_evaluation.py
uv run python case_studies/etfs/06_linear.py
uv run python case_studies/etfs/07_gbm.py
uv run python case_studies/etfs/08_tabular_dl.py
uv run python case_studies/etfs/09_dl_lstm.py
uv run python case_studies/etfs/10_dl_tsmixer.py
uv run python case_studies/etfs/10a_dl_nlinear.py
uv run python case_studies/etfs/11a_pca.py
uv run python case_studies/etfs/11b_ipca.py
uv run python case_studies/etfs/11c_conditional_autoencoder.py
uv run python case_studies/etfs/11d_stochastic_discount_factor.py
uv run python case_studies/etfs/11e_supervised_autoencoder.py
uv run python case_studies/etfs/11_latent_factors.py   # 汇总 11a 至 11e 的结果
uv run python case_studies/etfs/12_causal_dml.py
uv run python case_studies/etfs/13_model_analysis.py
uv run python case_studies/etfs/14_backtest.py
uv run python case_studies/etfs/15_portfolio_management.py
uv run python case_studies/etfs/16_risk_management.py
uv run python case_studies/etfs/17_costs.py
uv run python case_studies/etfs/18_holdout_predictions.py
uv run python case_studies/etfs/19_holdout_backtest.py
uv run python case_studies/etfs/20_strategy_analysis.py
```

<a id="results"></a>

## 研究结果

这份 README 说明案例是怎样搭建的。每当整个案例重新计算，结果登记库也会重建，把数值抄到正文里只能保证它在下次重建之前准确。因此，这里不重复列出结果。

[`20_strategy_analysis`](20_strategy_analysis.ipynb) 会重新读取登记库，报告选中的配置，并给出支持这项选择的区间估计。要追溯结果，请查看这本笔记本和它所读取的登记库。

如果只想阅读研究结果，可以直接下载已发布的数据包，其中包含登记库及其对应的研究产物，无需训练模型：

```bash
uv run python scripts/download_artifacts.py --cs etfs
```

目前发布的两个数据包分别属于两代独立的构建。`v3.1.0-artifacts` 是当前版本，也是上面那条命令下载的版本。`v3.0.0-artifacts` 保存的是最初发布的结果。3.1 版重建时，所有按内容寻址的对象都重新计算了哈希值，因此一个数据包里的哈希值无法用于在另一个包中查找对象。

<a id="run-log"></a>

## 运行日志

`run_log/registry.db` 记录每次训练、每组预测和每次回测。每一项都通过生成它的配置规格的哈希值来定位。对应产物与登记库相邻，分别保存在 `run_log/training/`、`run_log/predictions/` 和 `run_log/backtest/` 下。
