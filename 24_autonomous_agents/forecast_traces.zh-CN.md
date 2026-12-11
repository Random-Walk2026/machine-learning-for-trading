# 预测记录与结局复核说明

本章的预测记录保留实验时的原始问题、模型通信、搜索证据、概率、时间戳与运行标识。以下是原记录中作者所写实验说明，以及十道教学题目和判定依据的中文对照。

## 运行记录上的作者备注

| 原始记录 | 作者备注 |
| --- | --- |
| [01_react_reasoning_20260615T191047Z_04eb6e7c603d.json](forecast_traces/01_react_reasoning_20260615T191047Z_04eb6e7c603d.json) | ReAct 智能体处理预测市场中一项真实、尚在进行的问题。 |
| [04_research_agent_20260609T141730Z_b694ab4d0453.json](forecast_traces/04_research_agent_20260609T141730Z_b694ab4d0453.json) | 单个研究智能体进行研究，并预先展示两个智能体如何处理有争议的问题。 |
| [06_multi_agent_research_20260609T141413Z_9fc4a2655471.json](forecast_traces/06_multi_agent_research_20260609T141413Z_9fc4a2655471.json) | 多个配置相同的研究智能体分别研究本章选定的、证据指向较明确的问题。 |
| [07_adversarial_debate_20260609T141631Z_cf1ad76cf379.json](forecast_traces/07_adversarial_debate_20260609T141631Z_cf1ad76cf379.json) | 围绕本章选定的争议问题，让看多与看空双方展开辩论。 |
| [08_forecasting_pipeline_20260609T141954Z_ef5bca7b95bd.json](forecast_traces/08_forecasting_pipeline_20260609T141954Z_ef5bca7b95bd.json) | 完整 AIA 流程依次进行研究、汇总和辩论，最后由主管智能体审议。 |
| [08_forecasting_pipeline_20260609T142158Z_24e083e7fe54.json](forecast_traces/08_forecasting_pipeline_20260609T142158Z_24e083e7fe54.json) | 完整 AIA 流程依次进行研究、汇总和辩论，最后由主管智能体审议。 |
| [09_evaluation_and_governance_20260615T191431Z_d5030378899c.json](forecast_traces/09_evaluation_and_governance_20260615T191431Z_d5030378899c.json) | 事件结果揭晓后，作者选定这些概率，仅用于演示计算。它们不能用作模型预测或实证表现的证据。 |
| [09_legacy_panel_20260615T191431Z_d5030378899c.json](forecast_traces/09_legacy_panel_20260615T191431Z_d5030378899c.json) | 已揭晓结果的评估题组中，智能体对每道题给出的概率。 |
| [10_framework_comparison_20260609T150909Z_ba1855847f4c.json](forecast_traces/10_framework_comparison_20260609T150909Z_ba1855847f4c.json) | 方案 A 使用原生 SDK，在客户端边界记录了与模型的原始对话。 |
| [10_framework_comparison_20260609T151202Z_c8cba3007562.json](forecast_traces/10_framework_comparison_20260609T151202Z_c8cba3007562.json) | 方案 C 使用 LangGraph，在客户端边界记录了与模型的原始对话。 |
| [verified_research_20261002T193656Z_f169a52a0918.json](forecast_traces/verified_research_20261002T193656Z_f169a52a0918.json) | 已核验的研究流程。原记录的备注栏为空。 |
| [verified_pipeline_20261002T193817Z_e82b1cdb9bbb.json](forecast_traces/verified_pipeline_20261002T193817Z_e82b1cdb9bbb.json) | 已核验的完整预测流程。原记录的备注栏为空。 |

## 十道评估题的恢复记录

原题由作者为教学编写。恢复时按原版 `get_evaluation_panel()` 返回的顺序匹配，未保存交易所的市场标识。复核资料的检索日期为 2026-10-02。概率来自实际保存的记录，但原始研究消息及证据缺失。相关运行发生在 2026 年 6 月，当时所有事件的结果均已揭晓。按发布日期筛选无法确认历史时点的实际内容，也无法消除模型预先掌握结果的影响。原记录给出的模型知识截止时间为 2025 年 8 月。[结局复核原件](forecast_traces/evaluation_panel_recovery.json) · [原始评估记录](forecast_traces/09_evaluation_and_governance_20260615T191431Z_d5030378899c.json) · [模型资料](https://platform.claude.com/docs/en/models/sonnet-4-6/overview)

下表的“原标记 → 复核标记”用 1 表示“是”，用 0 表示“否”。原记录对十个市场价格均附有同一说明：价格是未经核实的教学示例值，未能找回相应时点的历史报价。

| 编号 | 信息截止日 | 结果日期 | 原标记 → 复核标记 | 截止日是否已知 | 示例市场价格 |
| --- | --- | --- | --- | --- | --- |
| 0 | 2025-03-10 | 2025-03-19 | 0 → 0 | 否 | 0.04 |
| 1 | 2025-02-05 | 2025-02-12 | 1 → 1 | 否 | 0.55 |
| 2 | 2025-02-20 | 2025-02-26 | 1 → 1 | 否 | 0.68 |
| 3 | 2024-12-28 | 2025-01-02 | 0 → 0 | 否 | 0.62 |
| 4 | 2025-01-25 | 2025-01-31 | 0 → 1 | 否 | 0.45 |
| 5 | 2025-03-15 | 2025-03-31 | 0 → 1 | 否 | 0.3 |
| 6 | 2025-02-20 | 2025-03-01 | 0 → 1 | 是 | 0.42 |
| 7 | 2025-03-20 | 2025-04-01 | 1 → 1 | 是 | 0.75 |
| 8 | 2025-03-20 | 2025-04-01 | 0 → 0 | 否 | 0.15 |
| 9 | 2025-03-15 | 2025-06-30 | 0 → 0 | 否 | 0.08 |

### 0．美联储会在 2025 年 3 月的联邦公开市场委员会（FOMC）会议上降息吗？

3 月 18—19 日的会议只要下调联邦基金目标利率，即算降息。

FOMC 在 2025 年 3 月 19 日维持 4.25%—4.50% 的目标区间。 [判定来源 1](https://www.federalreserve.gov/newsevents/pressreleases/monetary20250319a.htm)

### 1．美国 2025 年 1 月 CPI 同比涨幅会达到或超过 3.0% 吗？

以美国劳工统计局（BLS）发布的 2025 年 1 月数据为准。整体 CPI 同比涨幅 ≥ 3.0% 即判为“是”。

1 月整体 CPI 较上年同期上涨 3.0%，恰好等于门槛，符合书面规则。 [判定来源 1](https://www.bls.gov/news.release/archives/cpi_02122025.htm)

### 2．英伟达 2025 财年第四季度业绩会超过市场预期吗？

英伟达于 2025 年 2 月 26 日公布该季业绩。营收和每股收益（EPS）都必须高于一致预期。

营收为 393 亿美元，摊薄每股收益为 0.89 美元，分别高于后来从 MarketBeat 查得的一致预期（381.6 亿美元、0.84 美元）。原教学题目没有指定采用哪家机构的一致预期。 [判定来源 1](https://investor.nvidia.com/news/press-release-details/2025/NVIDIA-Announces-Financial-Results-for-Fourth-Quarter-and-Fiscal-2025/) · [判定来源 2](https://www.marketbeat.com/earnings/reports/2025-2-26-nvidia-co-stock/)

### 3．特斯拉公布的 2024 年第四季度交付量会超过 500,000 辆吗？

2024 年第四季度交付数据于 2025 年 1 月 2 日公布。总交付量严格大于 500,000 辆时判为“是”。

该季度交付了 495,570 辆，低于 500,000 辆的严格门槛。 [判定来源 1](https://ir.tesla.com/press-release/tesla-fourth-quarter-2024-production-deliveries-and-deployments)

### 4．标普 500 指数在 2025 年 1 月 31 日的收盘点位会高于 6,000 点吗？

按标普 500 指数 2025 年 1 月 31 日的收盘点位判定。

1 月 31 日收于 6,040.53 点。旧标签似乎误用了 2 月 3 日的收盘值 5,994.57 点。 [判定来源 1](https://fred.stlouisfed.org/data/SP500)

### 5．2025 年第一季度会有大型科技企业（估值超过 10 亿美元）完成 IPO 定价吗？

科技企业必须在 2025 年 3 月 31 日或之前于美国交易所完成首次公开发行（IPO），首次发行估值超过 10 亿美元。

CoreWeave 于 3 月 27 日定价为每股 40 美元，3 月 28 日开始交易，3 月内完成发行。单是发行募集总额就已超过 10 亿美元，满足书面估值门槛。 [判定来源 1](https://investors.coreweave.com/news/news-details/2025/CoreWeave-Announces-Pricing-of-Initial-Public-Offering/default.aspx) · [判定来源 2](https://www.sec.gov/Archives/edgar/data/1769628/000176962825000014/crwv-20250331.htm)

### 6．比特币价格会在 2025 年 3 月 1 日前突破 100,000 美元吗？

按 UTC 计，在 2025 年 3 月 1 日前，BTC/USD 在任一主要交易所的成交价高于 100,000 美元，即符合条件。

美国当地时间 2024 年 12 月 4 日晚，比特币已突破 100,000 美元。题目只要求曾经突破，无须持续在这一价位之上交易。到 2 月 20 日截止时即可判为“是”。 [判定来源 1](https://www.coinbase.com/institutional/research-insights/research/weekly-market-commentary/weekly-2024-12-06)

### 7．美国会在 2025 年 4 月前对中国商品加征关税吗？

须在 2025 年 4 月 1 日前公布针对中国进口商品的新关税行动，可以是行政命令、公告或贸易措施。

2 月 1 日的命令宣布对中国商品加征关税，2 月 4 日生效。到 3 月 20 日截止时即可判为“是”。 [判定来源 1](https://www.whitehouse.gov/presidential-actions/2025/02/imposing-duties-to-address-the-synthetic-opioid-supply-chain-in-the-peoples-republic-of-china/)

### 8．OpenAI 会在 2025 年 4 月前发布 GPT-5 吗？

须由 OpenAI 在 2025 年 4 月 1 日前正式发布明确名为 GPT-5 的模型，预览版或测试版不计。

GPT-5 于 2025 年 8 月 7 日正式发布，已过期限。根据正式发布日期可推断答案为“否”。 [判定来源 1](https://openai.com/index/introducing-gpt-5/)

### 9．苹果会在 2025 年春季发布会上宣布推出可折叠设备吗？

苹果须在 2025 年 7 月前的任一场活动中正式宣布推出可折叠的 iPhone、iPad 或 Mac，传闻不计。

查阅苹果春季硬件发布和 WWDC25 公告列表后，维持“否”的判定。按书面规则，应考虑 7 月前的任一场活动，题目标题限定的范围较窄。判定依据是编者对产品发布公告的核查，未经交易所结算确认。 [判定来源 1](https://www.apple.com/newsroom/archive/?page=23) · [判定来源 2](https://www.apple.com/newsroom/archive/?page=19)

## 两份研究操作记录中的最终总结

下面两份文字分别译自运行记录中的 `final_summary`。其中的诊断与后续实验建议均为当次智能体的输出。

### ETF 实验：将 GBM、表格深度学习模型与 CAE 集成（§20.9）

**实验方法。** 取 GBM（`leaves_7_mse`）、表格深度学习模型（`tabm_l`）和潜在因子模型（`cae`）各自在验证中排名第一的预测结果，三者的标签均为 `fwd_ret_21d`。对各模型的横截面预测值分别做 z 分数标准化，再取平均，以便在不同预测尺度间保留各自的排序。借助 `ml4t-diagnostic` 的 `cross_sectional_ic_series` 和 `compute_ic_hac_stats` 评估信息系数（IC），采用异方差与自相关一致的标准误（HAC）。随后按 LSTM 基准的配置进行计入成本的回测，使用 `score_weighted_top_k`、`top_k=20`、每月调仓、只做多。[原始运行记录](operator_artifacts/run_etfs_20260504T223150.json)

**使用的技能。** `information-coefficient` 用于计算采用 HAC 标准误的 IC、IC 信息比率（`IC_IR`）和 IC 为正的比例（`pct_positive`）；`evaluate-factor` 用于分析 IC 在各个验证折上的稳定性；`deflated-sharpe` 用概率夏普比率（PSR）衡量回测的显著性；`backtest-overfitting` 提醒研究者考虑回测过拟合概率（PBO）；`registry-system` 根据内容标识查找预测结果。

**结果。** 比较区间取 LSTM 的 2016-03-24 至 2023-12-29，组合规则为 `score_weighted_top_k`，`top_k=20`。

| 模型 | IC | HAC 校正的 t 值 | 夏普比率 | 夏普比率的 95% 置信区间 | PSR 的 p 值 | 最大回撤 |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| LSTM_h64（基准） | 0.0521 | 3.40 | **0.922** | [0.37, 1.53] | 0.005 | -0.179 |
| 集成模型 | 0.0649 | 4.60 | **0.562** | [-0.03, 1.25] | 0.042 | -0.367 |

相对 LSTM 基准，集成模型的夏普比率降低 0.36。

**诊断。** 集成模型的 IC 为 0.0649（t = 4.60），高于 LSTM 的 0.0521，在所比较的模型中最高。逐折考察时，集成模型的 IC 波动很大：第 0、5、7 折为负，约在 -0.03 到 -0.08 之间；第 3、4 折却很强，约为 0.16 到 0.19。LSTM 各折 IC 全为正（0.004—0.106），幅度较小，表现更一致。集成模型的折间波动削弱了组合表现。`score_weighted_top_k` 会放大预测得分的差异，IC 为负的验证折拖累策略。

**当次结论。** 集成法未能改善表现，也未能稳定留出样本上的夏普比率。LSTM 仍是排名第一的配置。IC 上升而夏普下降，体现了 README 中的教学要点：秩相关性最高的模型族，组合夏普比率未必最高。跨模型平均提高了 IC，同时也引入了组合构建环节无法消化的折间波动。

### 美国公司特征实验：只保留市值排名前四分之三的股票（§20.9）

**实验方法。** 取排名第一的模型（`gbm/leaves_63_binary`，标签为 `fwd_class_1m`，`prediction_hash=eeadf802c9ab`）的验证集预测，在每个月度调仓日按滞后股票市值（LME）排序，剔除市值最低的四分之一。随后用得出本章基准夏普比率 4.27 的原设定重跑回测：组合规则为 `cross_sectional_percentile`，`percentile=95`、`top_k=20`，多空组合，各条腿按时期适用的成本为 7.5 + 5 个基点。筛选只作用于信号层，没有重新训练模型。市值取自 `features/financial.parquet` 的 `LME` 列。[原始运行记录](operator_artifacts/run_us_firm_characteristics_20260504T225521.json)

| 指标 | 基准（完整股票池） | 市值排名前四分之三 | 变化 |
| --- | ---: | ---: | ---: |
| 夏普比率 | 4.27 [3.51, 5.15] | **2.24 [1.55, 3.07]** | −2.03（−48%） |
| 最大回撤 | −0.149 | **−0.521** | −0.372 |
| 换手率 | 1.77 | 1.80 | +0.03 |
| IC 均值（HAC） | 0.074 [0.058, 0.091] | **0.048 [0.032, 0.064]** | −0.026（−35%） |
| IC 的 t 值（HAC） | 8.73 | 5.77 | −2.95 |
| IC 信息比率 | 1.02 | 0.63 | −0.39 |
| 每期资产数 | 2,291 | 1,718 | −25% |
| IC 为正的比例 | 88% | 73% | −15 个百分点 |

**当次结果解读。**

1. 去掉底部四分之一的小盘股，夏普比率从 4.27 降至 2.24，约减半。这印证了本章对约束条件的判断：多头和空头仓位均集中于小盘股。用整个股票池的平均成本作为假设，会明显低估这些仓位实际面对的交易成本下限。
2. 从绝对值看，筛选后的夏普比率仍为 2.24，区间为 [1.55, 3.07]，显著高于零。按本次研究的解读，即使施加较现实的容量过滤，策略仍有超额收益。
3. IC 由 0.074 下降到 0.048。原记录将夏普下降与此联系起来，并以主动管理基本定律解释：股票池变小，可做的独立押注减少，信息比率随之下降。IC 的 t 值仍为 5.77，置信区间不包含零，但下降幅度值得关注。
4. 最大回撤幅度从约 15% 加深至约 52%。持股更少，各条腿的分散程度也随之降低，与这一变化方向一致。
5. 换手率从 1.77 变为 1.80，基本不变。这符合预期，信号层过滤没有改变组合构建规则。

**使用的技能。** `run-backtest`（`ml4t-backtest`）用于按时期设置交易成本的事件驱动回测；`information-coefficient`（`ml4t-diagnostic`）用于 HAC 校正的 IC 和 IC 信息比率；`deflated-sharpe`（`ml4t-diagnostic`）以自助重采样计算 PSR 的 p 值；`registry-system` 按内容标识跟踪实验。

**当次结论。** 排名第一的夏普比率 4.27 在一定程度上来自小盘股。把股票池限定为市值排名前四分之三，夏普比率约为 2.2，仍有研究价值，也支持本章 §20.1 关于交易摩擦下限构成实际约束的分析。后续可在筛选后的股票池上重新训练，检验模型能否学会在市值更大的股票中寻找超额收益。
