<a id="case-study-cme-futures"></a>

# 案例研究：CME 期货

本案例使用 Databento 的日频数据，覆盖 CME 的 30 种期货产品和七个板块（股指、美国国债、能源、金属、货币、农产品与牲畜），检验持有收益和期限结构信号能否在每周交易一次的条件下产生可交易的超额收益。期货收益可以分解为现货收益和展期收益，产品的天然板块划分限制了分散化程度，而内在杠杆既会放大信号，也会放大交易摩擦。

策略按持有收益排名建立多空仓位，每周五收盘决策、周一开盘执行，交易 30 条通过比例法回溯调整的近月连续合约，并计入佣金、买卖价差和换月滑点。本案例要区分平均秩相关与实际交易表现。组合夏普比率取决于横截面排名前列的标的究竟能赚多少，并非由平均信息系数（IC）决定，因此 IC 排第一的模型家族未必会被筛选规则选入最终交易。留出集只有两年的每周决策，这么短的窗口从根本上限制了估计精度，任何估计值的区间都会很宽。

<a id="at-a-glance"></a>

## 概览

| 项目 | 内容 |
| ---------- | ------- |
| 资产类别 | CME 期货（30 种产品，7 个板块） |
| 频率 | 日频数据，每周决策 |
| 标的池 | 30 条近月连续合约 |
| 历史区间 | 2011-2025 |
| 主要标签 | fwd_ret_5d |
| 交叉验证折数 | 5 折（每折训练 8 年，验证 1 年） |
| 成本模型 | 成本影响显著（佣金、价差和展期滑点） |

<a id="pipeline"></a>

## 研究流程

| 阶段 | 笔记本 | 章节 | 说明 | 写入内容 |
| ------- | ---------- | --------- | ------------- | -------- |
| 可行性 | [`01_feasibility_analysis`](01_feasibility_analysis.ipynb) | 第 6 章 | 检查各决策日的标的池广度、各产品往返交易价差、价格变动相对价差的幅度、持有收益的持续性，以及预先设定的滚动前推划分 | 无 |
| 标签 | [`02_labels`](02_labels.ipynb) | 第 7 章 | 根据比例回溯调整的连续合约数据计算未来 5 日和 21 日收益率 | `labels/fwd_ret_5d.parquet`、`labels/fwd_ret_21d.parquet`；二者各有一个配套的 `.digest.json` 文件 |
| 特征 | [`03_financial_features`](03_financial_features.ipynb) | 第 8 章 | 期限结构、持有收益、动量和展期收益特征 | `features/financial.parquet` |
| 时序模型特征 | [`04_model_based_features`](04_model_based_features.ipynb) | 第 9 章 | 使用 statsforecast 计算扩展窗口的 ARIMA 和 HMM 特征 | `features/model_based.parquet` |
| 评估 | [`05_evaluation`](05_evaluation.ipynb) | 第 7-9 章 | 在 7 个板块的 30 种产品上诊断特征与标签的信息系数 | `evaluation/triage_ledger.parquet`, `evaluation/ic_timeseries.parquet` |
| 线性模型 | [`06_linear`](06_linear.ipynb) | 第 11 章 | 使用岭回归、LASSO 和 ElasticNet 拟合持有收益与动量信号 | 训练运行记录和预测集登记在 `run_log/registry.db`，系数保存在 `run_log/training/{hash}/`，评分保存在 `run_log/predictions/{hash}/` |
| GBM | [`07_gbm`](07_gbm.ipynb) | 第 12 章 | 用 LightGBM 检验持有收益和动量之间的非线性交互 | 训练运行记录与预测集，提升树模型、`learning_curves.parquet` 和 `fold_metrics.parquet` 保存在 `run_log/training/{hash}/` |
| 表格深度学习 | [`08_tabular_dl`](08_tabular_dl.ipynb) | 第 12 章 | 在扁平特征上训练由秩为 1 的适配器组成的 TabM 多层感知机集成 | 训练运行记录与预测集，检查点保存在 `run_log/training/tabular_dl/` |
| LSTM | [`09_dl_lstm`](09_dl_lstm.ipynb) | 第 13 章 | 对 30 种产品的日频面板使用门控循环网络 | 训练运行记录与预测集，检查点保存在 `run_log/training/deep_learning/` |
| 潜在因子（索引） | [`10_latent_factors`](10_latent_factors.ipynb) | 第 14 章 | 以下两本潜在因子笔记本的索引 | 无，只读取注册表 |
| PCA | [`10a_pca`](10a_pca.ipynb) | 第 14 章 | 在横截面特征面板上提取主成分 | 训练运行记录与预测集 |
| SDF | [`10b_stochastic_discount_factor`](10b_stochastic_discount_factor.ipynb) | 第 14 章 | 在同一面板上估计随机贴现因子 | 训练运行记录与预测集 |
| 因果双重机器学习 | [`11_causal_dml`](11_causal_dml.ipynb) | 第 15 章 | 持有收益信号是否对未来收益有因果作用，还是仅仅代理了风险？ | 注册表的 `causal_runs` 表中新增一行 |
| 模型分析 | [`12_model_analysis`](12_model_analysis.ipynb) | 第 11-15 章 | 比较各模型的 IC，并诊断不同交叉验证折之间的稳定性 | 无，只读取注册表 |
| 回测 | [`13_backtest`](13_backtest.ipynb) | 第 16 章 | 模拟按持有收益排名建立多空仓位的策略 | 每组预测集与入场方案产生一项回测记录，`daily_returns.parquet`、`weights.parquet`、`trades.parquet`、`fills.parquet`、`equity.parquet`、`portfolio_state.parquet` 和 `spec.json` 保存在 `run_log/backtest/{hash}/` |
| 投资组合 | [`14_portfolio_management`](14_portfolio_management.ipynb) | 第 17 章 | 比较等风险、评分加权和有板块约束的配置方案 | 每种配置方法产生一项回测记录，文件布局同上 |
| 风险 | [`15_risk_management`](15_risk_management.ipynb) | 第 19 章 | 仓位层面的风控规则（止损、移动止损、按持有时间退出） | 每种风控规则变体产生一项回测记录，文件布局同上 |
| 成本 | [`16_costs`](16_costs.ipynb) | 第 18 章 | 分析佣金、价差和展期滑点的影响 | 每档成本产生一项回测记录，文件布局同上 |
| 留出集预测 | [`17_holdout_predictions`](17_holdout_predictions.ipynb) | 第 20 章 | 按留出折的设定重新拟合已选定的模型配置，生成 2024-2025 年的预测 | 一项采用新标识的训练运行，其交叉验证定义中声明了留出折；另有一组标记为 `split='holdout'` 的预测 |
| 留出集回测 | [`18_holdout_backtest`](18_holdout_backtest.ipynb) | 第 20 章 | 在留出集预测上重放已选配置自身的策略设定 | 一项标记为 `stage='holdout'` 的回测记录，文件布局同上 |
| 策略分析 | [`19_strategy_analysis`](19_strategy_analysis.ipynb) | 第 20 章 | 用考虑不确定性的指标评估端到端策略 | `results/strategy_assessment.json`、`20_strategy_synthesis/output/cme_futures/cme_futures_tearsheet.html`；每次按标准流程运行时重建注册表的 `cohort_metrics` 和 `backtest_paired_metrics` 表，清除上次筛选写入而本次已无效的记录 |

<a id="margin-model"></a>

## 保证金模型

每种产品的保证金取自 CME 在 `cmegroup.com` 公布的单边合约维持保证金与 2025-12-31 的近月结算价，两者只计算一次，再通过 `data/futures/market/futures_specs.yaml` 中的 `ContractSpec.margin_pct = (initial, maintenance)` 表示为合约名义价值的一定比例。引擎将该比例用于每根历史 K 线的名义价值，因此虽然比例固定在一个时点，美元保证金仍会随价格变化。CSV 未覆盖 8 种产品，即 4 种 E-mini 股指合约 ES/NQ/YM/RTY 及 4 种能源合约 CL/NG/HO/RB。对这些产品，按类别近似采用 SPAN 式初始保证金（equity_index 为 5%，energy 为 8%；表中是维持保证金，按 CME SPAN 惯例以初始保证金 ÷ 1.10 计算）。

这是一种保证金比例固定的近似。CME 以风险扫描档位公布按美元计的维持保证金，大致随已实现波动率调整。如果使用历史 SPAN 快照，便可按各时期分别确定比例。CME 的[历史保证金页面](https://www.cmegroup.com/solutions/risk-management/margin-services/historical-margins.html)免费提供约 5 年的数据，更早的数据需向 [CME Datamine 目录 F001](https://datamine.new.cmegroup.com/catalog?category=F001) 付费获取。对于 30 种高流动性 CME 产品，这项近似对结论的边际影响较小，但并非为零。下表选择经历不同长期行情的产品，比较窗口首尾价格所对应的代表性比例漂移：

| 产品 | 起始日期 | 起始价格 | 结束日期 | 结束价格 | 价格倍数 | 锚定比例 | 窗口起点隐含比例 | 漂移 |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| ES | 2011-01-03 | 1,103 | 2025-12-31 | 6,942 | 6.30× | 4.54% | 28.61% | +530% |
| NQ | 2011-01-03 | 2,612 | 2025-12-31 | 25,657 | 9.82× | 4.54% | 44.64% | +882% |
| GC | 2011-01-03 | 1,978 | 2025-12-31 | 4,351 | 2.20× | 6.28% | 13.82% | +120% |
| ZN | 2011-01-03 | 100.9 | 2025-12-31 | 112.6 | 1.12× | 1.67% | 1.86% | +12% |
| CL | 2011-01-03 | 189.6 | 2025-12-31 | 57.9 | 0.31× | 7.27% | 2.22% | −69% |
| ZC | 2011-01-03 | 723.2 | 2025-12-30 | 440.5 | 0.61× | 4.43% | 2.70% | −39% |
| NG | 2011-01-03 | 221.3 | 2025-12-31 | 3.97 | 0.018× | 7.27% | 0.13% | −98% |

锚定比例在 2025-12-31 左右最接近实际。回到 2011 年，固定比例法会对涨势强劲的股指少收保证金，引擎可能接受实盘经纪商会拒绝的订单；对后来大跌的商品则多收保证金，引擎可能拒绝经纪商本会接受的订单。影响限于验证窗口 2011-2015 年部分的绝对数值，不影响模型家族、配置方法和成本变体之间的相对比较。留出期（2024–2025）与保证金比例的计算窗口相近，因此这一漂移不影响留出结果。

账户规模：`config/setup.yaml` 中的 `initial_cash` 设为 **$10M**（1,000 万美元）。30 种产品的单张合约名义价值约从 $35k（NG）到 $22M（ZT，2 年期美国国债期货）不等，引擎按 `target_notional / contract_notional → integer contracts` 将目标金额转换为整数张合约。每边 k=5（共 10 个仓位）时，每个仓位的美元预算为现金的 5%；$10M 足以满足最紧的约束（留出期后段 ES 的单张名义价值约 $347k），从而使 30 种产品均可参与。仅留出期最后阶段的 NQ 仍受合约须取整的限制：2025 年 12 月单张名义价值峰值约 $513k，高于每仓 $500k 的预算。

<a id="running"></a>

## 运行方法

```bash
# 从仓库根目录运行
uv run python case_studies/cme_futures/01_feasibility_analysis.py
uv run python case_studies/cme_futures/02_labels.py
uv run python case_studies/cme_futures/03_financial_features.py
uv run python case_studies/cme_futures/04_model_based_features.py
uv run python case_studies/cme_futures/05_evaluation.py
uv run python case_studies/cme_futures/06_linear.py
uv run python case_studies/cme_futures/07_gbm.py
uv run python case_studies/cme_futures/08_tabular_dl.py
uv run python case_studies/cme_futures/09_dl_lstm.py
uv run python case_studies/cme_futures/10a_pca.py
uv run python case_studies/cme_futures/10b_stochastic_discount_factor.py
uv run python case_studies/cme_futures/10_latent_factors.py   # summarizes 10a-10b
uv run python case_studies/cme_futures/11_causal_dml.py
uv run python case_studies/cme_futures/12_model_analysis.py
uv run python case_studies/cme_futures/13_backtest.py
uv run python case_studies/cme_futures/14_portfolio_management.py
uv run python case_studies/cme_futures/15_risk_management.py
uv run python case_studies/cme_futures/16_costs.py
uv run python case_studies/cme_futures/17_holdout_predictions.py
uv run python case_studies/cme_futures/18_holdout_backtest.py
uv run python case_studies/cme_futures/19_strategy_analysis.py
```

<a id="results"></a>

## 结果

本说明介绍案例是怎样构建的。研究结果不在此重复列示，因为每次重新推导案例都会重建注册表，复制到正文里的数值只能保证在下次重建之前有效。

[`19_strategy_analysis`](19_strategy_analysis.ipynb) 读取注册表，报告最终选定的配置及其区间估计证据。具体结果以该笔记本和它所读取的注册表为依据。

要直接查看结果，无须训练模型。下载已发布的数据包即可，里面含有注册表及其所引用的结果文件：

```bash
uv run python scripts/download_artifacts.py --cs cme_futures
```

已发布两个不同代际的数据包，并非同一份文件的前后修订。`v3.1.0-artifacts` 是当前版，上述命令下载的就是该版；`v3.0.0-artifacts` 保留最初发布的结果。3.1 版重建时重新生成了所有按内容寻址的哈希键，因此从一个包取得的哈希值无法在另一个包中解析。

<a id="run-log"></a>

## 运行日志

`run_log/registry.db` 记录每次训练、每组预测和每次回测，以产生相应结果的规格的哈希值寻址。相关结果文件保存在旁边的 `run_log/training/`、`run_log/predictions/` 和 `run_log/backtest/` 目录下。
