<a id="chapter-25-live-trading-systems"></a>

# 第 25 章　实盘交易系统

大多数算法交易项目都在从盈利回测转向实盘执行的环节失败。失败的原因不在于策略缺乏优势，而在于生产系统与研究环境之间的细微差异侵蚀了收益。本章演示如何使用统一框架，在回测、模拟交易和实盘模式下运行完全相同的策略代码，从而消除这种差异。

<a id="learning-objectives"></a>

## 学习目标

完成本章后，你将能够做到以下几点。

1. 解释研究与生产系统之间的技术差异为何是主要失效原因，以及统一框架如何降低这一风险。
2. 设计双模式、事件驱动的交易架构，使确定性的策略逻辑能原样运行于回测、模拟交易和实盘。
3. 从资产覆盖、执行质量和运营负担等方面，比较经纪商、交易所和托管平台上的部署路线。
4. 用显式状态机处理订单，支持部分成交、撤单、拒单及崩溃后可安全重复执行的恢复操作。
5. 验证整条流程的技术一致性，覆盖原始数据、特征、预测、仓位和订单。
6. 利用上线前检查、影子交易、紧急停机和对账程序规划分阶段实盘部署。

<a id="chapter-sections"></a>

## 章节内容

| 小节 | 标题 | 核心思路 |
|---------|-------|-----------|
| 25.1 | 统一研究与生产的框架 | 回测与实盘使用同一份策略代码，避免两套流程各自演进而产生的差异性缺陷。 |
| 25.2 | 对接盈透证券 | 盈透证券（IBKR）覆盖多类资产，通过 TWS/Gateway 管理连接并核对状态。 |
| 25.3 | 对接 Alpaca | 通过 REST/WebSocket API，以较低的部署门槛接入美股、ETF 和加密资产。 |
| 25.4 | QuantConnect 与托管平台 | 在部署速度、灵活性及知识产权暴露方面比较自行托管与托管平台。 |
| 25.5 | 订单生命周期管理 | 实盘执行是有状态的异步过程，需要正式的状态机和幂等恢复机制。 |
| 25.6 | 通过流程验证确保技术一致性 | 分阶段核对数据、特征、预测与订单，以区分程序错误和市场变化。 |
| 25.7 | 上线准备 | 通过多层安全控制，让系统从“代码能运行”走向“可以用真金白银交易”。 |

<a id="notebooks"></a>

## Notebook

<a id="251-the-unified-research-to-production-framework-notebooks-01-and-02"></a>

### 25.1 统一研究与生产的框架（Notebook 01 和 02）

*验证同一个策略类在回测引擎与实盘引擎中生成相同的信号。*

| # | Notebook | 学习内容 |
|---|----------|-----------------|
| 01 | [`01_unified_framework_demo`](01_unified_framework_demo.ipynb) | 以同一份 ETF 数据，在 `ml4t.backtest.Engine` 和 `ml4t.live.LiveEngine` 中运行简单的双均线交叉策略，并比较信号，9/9 项完全一致，以此演示无需修改策略代码即可部署。 |
| 02 | [`02_etfs_deployment_loop`](02_etfs_deployment_loop.ipynb) | 本章的核心实例演示七步部署周期：用 `ml4t-data` 更新 ETF 数据；重算仅含金融变量的特征子集；按案例的 α=10⁶ 正则化强度重新拟合岭回归；持久保存部署文件；预测实时窗口；用 `ml4t.backtest.Engine` 重放该窗口，生成离线对照记录；准备最新的前 K 名资产篮子，并写入供监测使用的运行记录。 |

<a id="252-integrating-with-interactive-brokers-notebooks-03-and-12"></a>

### 25.2 对接盈透证券（Notebook 03 和 12）

| # | Notebook | 学习内容 |
|---|----------|-----------------|
| 03 | [`03_ib_paper_trading_demo`](03_ib_paper_trading_demo.ipynb) | 用 `IBBroker` 连接 IB TWS/Gateway，外层套上 `SafeBroker`，提供影子模式、仓位/订单/日亏损限额、持久化的 `RiskState`，并通过 `safe_broker.connect()` 在启动时对账。随后运行动量策略。若无法连接 TWS，程序明确报错并向操作员列出检查清单，不会悄悄切换模式。 |
| 12 | [`12_ib_basket_rebalance_demo`](12_ib_basket_rebalance_demo.ipynb) | 将单笔订单示例扩展为美国 20 只大盘股的完整日度调仓流程：用 `SafeBroker.connect()` 与持久状态文件做启动对账；通过 `asyncio.gather` 和 `SafeBroker` 提交一篮子订单；成交后轮询状态；最后汇总相对上一收盘价的滑点。须有已连接的 TWS 或 Gateway 模拟交易会话，无法连接时不自动回退。 |

<a id="253-integrating-with-alpaca-notebooks-04-and-05"></a>

### 25.3 对接 Alpaca（Notebook 04 和 05）

| # | Notebook | 学习内容 |
|---|----------|-----------------|
| 04 | [`04_alpaca_paper_trading_demo`](04_alpaca_paper_trading_demo.ipynb) | 演示完整 Alpaca 模拟交易流程：验证凭据、封装 SafeBroker、运行 ETF 动量策略并演示订单类型。无界面 Papermill 运行时（`ML4T_HEADLESS_PAPERMILL=1`）自动切为 `LIVE_FEED=0`，使用基于扁平字典的 `MockBroker` 执行模拟。程序按实际结果记录 `filled`、`rejected` 或 `unsupported`，不会一律记为已成交。 |
| 05 | [`05_alpaca_crypto_live_demo`](05_alpaca_crypto_live_demo.ipynb) | 将案例中的 19 个币安 USDT 永续合约映射到 Alpaca 的美元现货；11 个交易对可交易，ADA、APT、ATOM、BNB、COMP、INJ、NEAR 和 SUI 不可交易。在可执行子集上，以动量 z 分数作为策略代理，并以带时区的 UTC 时间处理资金费结算时刻。与 Notebook 04 一样，无界面 Papermill 模式会自动切换 `LIVE_FEED`。 |

<a id="254-quantconnect-and-managed-platforms-notebook-06"></a>

### 25.4 QuantConnect 与托管平台（Notebook 06）

| # | Notebook | 学习内容 |
|---|----------|-----------------|
| 06 | [`06_quantconnect_case_study`](06_quantconnect_case_study.ipynb) | 将 46,466 条已计算的 ETF 预测导出为兼容 QuantConnect 的 JSON，涵盖 95 个代码、497 个日期（2024-01-02 至 2025-12-23）。通过这种预测桥接方式，无需在 LEAN 中重写特征工程。 |

<a id="255-order-lifecycle-management-notebook-07"></a>

### 25.5 订单生命周期管理（Notebook 07）

| # | Notebook | 学习内容 |
|---|----------|-----------------|
| 07 | [`07_order_state_machine`](07_order_state_machine.ipynb) | 用有限状态机表示订单生命周期，共 10 个状态和 19 种合法的状态–事件转移，并保留审计日志及可视化。演示拒绝非法转移、PENDING_CANCEL → FILLED 的竞争情况，以及成交量加权平均成交价的计算。改单流程另见 `ml4t.live.safety`。 |

<a id="256-ensuring-technical-parity-through-pipeline-verification-notebooks-08-09-and-11"></a>

### 25.6 通过流程验证确保技术一致性（Notebook 08、09 和 11）

| # | Notebook | 学习内容 |
|---|----------|-----------------|
| 08 | [`08_pipeline_verification`](08_pipeline_verification.ipynb) | 在确定性的合成行情记录上运行 5 项带通过门槛的一致性测试，另列 1 项预期差异（特征预热），输出可供持续集成使用的通过/失败汇总。采用静态 `SYMBOL_OFFSETS` 取代按进程随机化的哈希，使不同机器生成的记录逐字节一致。若异步实盘流程无法在 Papermill 下运行，标为 SKIP，避免凭空日志误报通过。 |
| 09 | [`09_crypto_funding_deployment_loop`](09_crypto_funding_deployment_loop.ipynb) | 在两个场所演示从机器学习到实际执行的流程：OKX 提供数据（19 个永续合约研究资产中可用子集的价格柱和 8 小时资金费），Alpaca 模拟交易负责在 11 个美元现货对上执行。用第 12 章面板训练三分类 LightGBM 方向模型，随后完成一个部署周期：连接、训练、持久化、预测实时横截面、准备订单并写入运行记录。 |
| 11 | [`11_fx_deployment_loop`](11_fx_deployment_loop.ipynb) | 演示外汇部署循环。使用 IB 模拟账户同时提供行情和执行：通过负责路由订单的同一个 TWS/Gateway 会话获取实时外汇价格柱，按第 12 章外汇模式算出动量、套息及美元因子特征，对货币对排序，对预测收益为正的前 K 名做多，并按日模拟调仓。这一单经纪商架构可与 §25.6 中 OKX 与 Alpaca 分工的加密资产案例对照。 |

<a id="257-operational-readiness-notebooks-10-and-13"></a>

### 25.7 上线准备（Notebook 10 和 13）

| # | Notebook | 学习内容 |
|---|----------|-----------------|
| 10 | [`10_safety_risk_demo`](10_safety_risk_demo.ipynb) | 主动触发 SafeBroker 六项控制的失败场景：订单规模限制、仓位限制、限频、资产限制、重启后仍保持的停机开关，以及通过 VirtualPortfolio 记录加权平均成本的影子模式。重复订单过滤与价格偏离检查也由同一 `LiveRiskConfig` 配置，但本章未演示；Notebook 13 另演示日亏损监控触发停机。 |
| 13 | [`13_runtime_safety_showcase`](13_runtime_safety_showcase.ipynb) | 通过故障检验运行时安全约定：按 `max_data_staleness_seconds` 拒绝过时数据；模拟日亏损越限自动触发停机，并在重建 `SafeBroker` 后验证停机仍锁定；用 `SafeBroker.connect()` 将启动状态与故意制造差异的持久文件对账；观察 `LiveEngine.runtime_status()` 的健康状态变化（`stopped` → `ok` → `feed_silent`）。最后演示 `ml4t-live status` 命令。无需真实经纪商。 |

<a id="running-notebooks"></a>

## 运行 Notebook

```bash
# 从仓库根目录以生产模式运行
uv run python 25_live_trading/01_unified_framework_demo.py

# 测试模式：使用 Papermill 缩小数据规模
uv run pytest tests/test_chapter_notebooks.py -v -k "25_live_trading"

# 无图形界面运行（不需要显示器）
MPLBACKEND=Agg PLOTLY_RENDERER=json uv run python 25_live_trading/01_unified_framework_demo.py
```

<a id="required-environment-variables"></a>

## 必需的环境变量

对接经纪商的 Notebook 从环境变量读取凭据，通常由 `.env` 文件加载。

- Notebook 02、04、05 和 09 使用 `ALPACA_API_KEY` 与 `ALPACA_SECRET_KEY` 进行 Alpaca 模拟交易或获取加密资产行情。
- Notebook 03、11 和 12 需要连接 `127.0.0.1:7497` 上的盈透模拟交易 TWS 或 Gateway。关闭 `Read-Only API` 标志，并将回环地址列为受信任 IP。每个 Notebook 的 CLIENT_ID 固定：03 使用 10，11 使用 11，12 使用 12，便于连续运行而不发生套接字冲突。
- Notebook 09 通过 OKX REST API 的 `public` 端点获取永续合约价格柱和资金费，无需密钥。SDK 随 `live` 可选依赖安装（`uv sync --extra live`），在 PyPI 上的名称为 `python-okx`，请与 `okx` 区分。

<a id="deferred--environment-gated-notebooks"></a>

## 需等待或依赖特定环境的 Notebook

| Notebook | 原因 | 运行方式 |
|----------|--------|------|
| `03_ib_paper_trading_demo` | 需要 IB Gateway 已启动，且处于美股常规交易时段（纽约时间周一至周五 09:30 至 16:00）。 | 在交易时段运行，并确保可通过端口 7497 连接 TWS。 |
| `12_ib_basket_rebalance_demo` | 需要 IB Gateway 已启动，且状态文件与经纪商状态的对账结果无差异（两次演练之间删除 `~/.ml4t/live_state/basket_demo_*.json`）。 | 与 Notebook 03 相同，重新运行前还需重置状态文件。 |
| `11_fx_deployment_loop` | 需要 IB Gateway 已启动。外汇每周交易 5 天、每天 24 小时（24/5），因此不受美股常规交易时段限制。 | 按正常流程重新运行。 |
| `04_alpaca_paper_trading_demo` | 在无界面 Papermill 模式下（`ML4T_HEADLESS_PAPERMILL=1`），Notebook 会自动切换到 `LIVE_FEED=0` 并运行模拟流程，因为 Alpaca 的 WebSocket 循环与 `nest_asyncio` 不兼容，生产模式的计时器无法取消内部流式任务。要使用真实的 WebSocket 行情源，请在 Jupyter 中交互运行。 | 显式设置环境变量：`ML4T_HEADLESS_PAPERMILL=1 papermill 04_alpaca_paper_trading_demo.ipynb out.ipynb`。 |
| `05_alpaca_crypto_live_demo` | 在无界面 Papermill 模式下，`LIVE_FEED` 的自动切换方式与 Notebook 04 相同。 | 同上。 |

<a id="dependencies"></a>

## 依赖关系

- **上游章节**：第 6 至 20 章提供案例预测，供 QuantConnect 导出和机器学习策略演示使用。
- **下游章节**：第 26 章（MLOps）沿用本章建立的部署模式。

主要软件库
- `ml4t-backtest`：回测引擎和策略基类。
- `ml4t-live`（>=0.1.0）：实盘引擎；带仓位、订单及日亏损硬性限额的 `SafeBroker`；持久化的 `RiskState`；启动对账；用于影子模式的 `VirtualPortfolio`；以及 `ml4t-live` 命令行工具（`status`、`shadow`）。
- `alpaca-py`：Alpaca 经纪商集成。
- `ib_async`：连接盈透证券。
- `python-okx`：OKX 交易所 SDK，供 Notebook 09 使用。

<!-- primers start -->
<a id="background-primers"></a>

## 预备知识

[ml4trading.io/primer](https://ml4trading.io/primer/) 从基础讲解本章用到的方法。每篇文章都可以独立阅读，注册账户即可免费阅读全文。

**进阶**

- [交易系统中的现任–挑战者模型评估与影子模式（Champion-Challenger Evaluation and Shadow Mode in Trading Systems）](https://ml4trading.io/primer/champion-challenger-evaluation-and-shadow-mode-in-trading-systems/)
- [训练与服务偏差、按历史时点关联与特征库（Training-Serving Skew, Point-in-Time Joins, and Feature Stores）](https://ml4trading.io/primer/training-serving-skew-point-in-time-joins-and-feature-stores/)

<!-- primers end -->

<a id="references"></a>

## 参考文献

- **Robert Almgren and Neil Chriss** (2001). [Optimal execution of portfolio transactions](https://doi.org/10.21314/jor.2001.041). *The Journal of Risk*.（投资组合交易的最优执行）
- **David H. Bailey and Marcos Lopez de Prado** (2014). [The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting and Non-Normality](https://doi.org/10.2139/ssrn.2460551).（折减夏普比率：校正选择偏差、回测过拟合与非正态性）
- **David H. Bailey et al.** (2015). [The Probability of Backtest Overfitting](https://doi.org/10.2139/ssrn.2326253).（回测过拟合的概率）
- **Larry Harris** (2003). Trading and Exchanges: Market Microstructure for Practitioners. *Oxford University Press*.（交易与交易所：面向从业者的市场微观结构）
- **Ananth Madhavan** (2002). [Market Microstructure: A Practitioner's Guide](https://www.jstor.org/stable/4480415). *Financial Analysts Journal*.（市场微观结构：从业者指南）
- **Marcos Lopez de Prado** (2018). Advances in Financial Machine Learning. *John Wiley & Sons*.（金融机器学习进阶）
- **Christopher Schwarz et al.** (2022). [The 'Actual Retail Price' of Equity Trades](https://doi.org/10.2139/ssrn.4189239).（股票交易的“实际零售价格”）
