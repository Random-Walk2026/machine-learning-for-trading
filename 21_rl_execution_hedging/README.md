<a id="chapter-21-reinforcement-learning-for-execution-and-hedging"></a>

# 第 21 章　用于交易执行与对冲的强化学习（Chapter 21: Reinforcement Learning for Execution and Hedging）

强化学习（RL）只在某些金融问题中有其独特价值。监督学习预测接下来可能发生什么；强化学习则在当前行动会改变未来结果时，决定下一步怎么做。与广泛寻找 alpha 相比，交易执行、做市和对冲的目标更清楚，反馈回路更短，奖励也有更扎实的经济依据，因此在结构上更适合用 RL 研究。

<a id="learning-objectives"></a>

## 学习目标

- 将执行、做市和衍生品对冲表述为部分可观测马尔可夫决策过程，设计在经济上自洽的状态、动作、奖励及约束。
- 根据动作空间的结构、样本效率和稳定性要求，为金融任务选择价值函数方法或行动者–评论者方法。
- 在受控模拟和加密资产数据中，以 TWAP 和 Almgren–Chriss 式执行计划为基准评估 RL 执行策略，谨慎解释表观改善。
- 在有交易成本时，根据损益分布与尾部风险指标，将深度对冲与德尔塔对冲和 Whalley–Wilmott 式基准比较。
- 区分逆向强化学习与行为克隆，解释由观察到的交易行为推断奖励时，哪些内容可以恢复、哪些无法恢复。
- 诊断影响部署可行性的仿真与现实差距，包括非平稳性、钻奖励规则漏洞、市场冲击、部分可观测性、延迟与基准不匹配。

<a id="sections"></a>

## 章节内容

<a id="211-the-sequential-decision-making-paradigm-in-finance"></a>

### 21.1 金融中的序贯决策范式

区分预测与控制，便能理解 RL 在金融中的适用范围。监督学习预测将发生什么，RL 则在动作会影响未来的情形下选择下一步。执行、做市和对冲比开放式的 alpha 挖掘更适合 RL，因为目标更明确、反馈更及时，奖励信号也更有经济依据。

<a id="212-financial-markets-as-markov-decision-processes"></a>

### 21.2 将金融市场表述为马尔可夫决策过程

用状态、动作、奖励、转移和折现描述交易问题。定义马尔可夫决策过程（MDP）不只是写下形式，它实际上是在选择市场假设、约束与经济目标。部分可观测性尤其重要，它解释了特征化状态、循环模型及智能体掌握的私有信息为何在金融应用中如此关键。

- `rl_environments`（强化学习环境）
- `rl_calibration`（强化学习环境校准）

<a id="213-core-algorithms-from-dqn-to-actor-critic"></a>

### 21.3 核心算法：从 DQN 到行动者–评论者方法

给出实用的算法选择路线。离散动作可以使用 DQN 等基于价值的方法，大多数现实的金融控制任务则需要能处理连续动作的行动者–评论者方法。另介绍风险敏感的变体，比较稳定性、样本效率和动作空间灵活性之间的取舍。

- [`algorithms_comparison`](01_algorithms_comparison.ipynb) — 在同一交易环境中，以相同交互预算训练 DQN、PPO 和 A2C，再在相同回合上评分。仅看平均奖励无法区分真正交易的策略和退化为始终维持一个仓位的策略，所选动作的分布则能揭示差异。收益过程由对 BTCUSDT 小时线拟合的 GARCH(1,1) 模型生成。

<a id="214-application-i-optimal-trade-execution"></a>

### 21.4 应用一：最优交易执行

本节将交易执行视为机构金融中最容易清晰界定的 RL 应用。它从执行缺口、时机风险和市场冲击出发描述问题，并说明当流动性和波动率随时间变化时，RL 如何为 TWAP 和 Almgren–Chriss 等固定执行计划提供动态替代方案。要判断 RL 是否确有改进，很大程度上取决于模拟器的逼真程度、奖励设计以及基准比较是否严谨。

- [`optimal_execution_ppo`](02_optimal_execution_ppo.ipynb) — 训练 PPO 智能体调节清仓节奏，在相同的模拟路径上与 TWAP 和 Almgren–Chriss 执行计划比较，并报告配对差值及其标准误。说明模拟器中哪些参数由市场数据拟合得到，哪些采用代理值，哪些是校准时设定的限幅值。
- [`crypto_execution_rl`](04_crypto_execution_rl.ipynb) — 用实际记录的永续期货小时 K 线回放行情，替代模拟路径，使智能体的状态可以包含永续期货相对现货的溢价，以及距下一次资金费结算的小时数。构建数据面板时，确保每次决策所用的每个特征都来自当时已经收盘的 K 线，并按日期分开训练回合与用于报告结果的回合。

<a id="215-application-ii-market-making"></a>

### 21.5 应用二：做市

报价须持续权衡赚取价差、库存风险和逆向选择，因此做市自然具有 RL 问题的结构。经典 Avellaneda–Stoikov 模型提供有理论依据的基准；RL 能随更丰富的市场状态调整报价，而无需给出完整的解析假设。本节展示策略学到的库存管理行为，不能因此就认定它已优于解析基准。

- [`market_making_ppo`](03_market_making_ppo.ipynb) — 训练 PPO 智能体选择报价偏移和价差宽度，与三种固定规则比较。环境对智能体和固定规则都以保留价格为报价中心，因此比较分离出的是：在已编程的库存反应之上，学习到的偏移与自适应价差还能增加什么价值。报价离中间价越远，成交概率越低，这正是价差收益与成交率的取舍来源。

<a id="216-application-iii-deep-hedging-for-derivatives"></a>

### 21.6 应用三：衍生品深度对冲

从精确复制转向考虑摩擦的风险控制。交易成本、离散调仓和模型误设削弱经典德尔塔对冲；当目标明确为期末损益的某个风险度量时，深度对冲值得研究。与 Whalley–Wilmott、表格型 Q 学习及德尔塔对冲比较，有助于谨慎解读结果，避免默认神经方法必然胜出。

- [`deep_hedging_pfhedge`](05_deep_hedging_pfhedge.ipynb) — 在离散调仓和按比例收费的环境里为卖出的看涨期权对冲。精确复制已不可能，需要选择可接受的损益分布。沿相同的 Heston 路径比较五种对冲：Black–Scholes 德尔塔、Whalley–Wilmott、`pfhedge` 深度对冲器、从头实现的同类对冲器，以及表格型 Q 学习器。

<a id="217-inverse-reinforcement-learning-learning-from-observed-behavior"></a>

### 21.7 逆向强化学习：从观察到的行为学习

从优化已知奖励转向依据已观察行为推断目标。比较逆向 RL 与行为克隆，说明为何有时推断奖励比直接模仿更能泛化。由模仿走向发现目标的同时，也必须看到可识别性、示范质量及模型假设对可推断内容的严格限制。

- [`inverse_reinforcement_learning`](06_inverse_reinforcement_learning.ipynb) — 把问题反过来：给定交易员的动作记录，什么目标能使这些行为合理？用目标已知的规则生成示范，对比行为克隆与两种奖励推断方法，因此推断出来的奖励有机会与已知目标核对。

<a id="218-the-simulation-to-reality-gap"></a>

### 21.8 从仿真到现实的差距

非平稳性、市场冲击的反馈、延迟、不合理的成交假设，以及策略钻奖励规则漏洞，都可能妨碍金融 RL 部署。选对算法只是其中一环。本节强调模拟器保真度、离线 RL、离策略评估、分阶段部署与治理，借此明确这些应用要在实践中奏效，需要满足哪些条件。

<a id="summary"></a>

### 小结

强化学习最有说服力的场合，是具有明确经济目标的序贯控制问题，而且须在现实假设下评估。本章将应用案例与对基准、模拟设计和部署风险的审慎检验结合起来。

- [`backtest_with_impact`](07_backtest_with_impact.ipynb) — 对覆盖不同流动性的真实美股，使用同一动量策略和同一美元金额的订单，以平方根冲击模型的四种强度模拟。分别对流动性较好与交易稀疏的两组股票，衡量冲击成本吃掉了多少账面收益，以及多常使盈利变为亏损。

<a id="running-the-notebooks"></a>

## 运行 Notebook

```bash
# 从仓库根目录运行
uv run python 21_rl_execution_hedging/<notebook>.py

# 测试模式：使用 Papermill 缩小数据规模
uv run pytest tests/test_chapter_notebooks.py -v -k "21_rl_execution_hedging"
```

<!-- primers start -->
<a id="background-primers"></a>

## 预备知识

[ml4trading.io/primer](https://ml4trading.io/primer/) 从基础讲解本章用到的方法。每篇文章都可以独立阅读，注册账户即可免费阅读全文。

**基础**

- [马尔可夫链与马尔可夫性（Markov Chains and the Markov Property）](https://ml4trading.io/primer/markov-chains-and-the-markov-property/)

**进阶**

- [马尔可夫决策过程与贝尔曼方程（MDPs and Bellman Equations）](https://ml4trading.io/primer/mdps-and-bellman-equations/)
- [马尔可夫决策过程与部分可观测性（Markov Decision Processes and Partial Observability）](https://ml4trading.io/primer/markov-decision-processes-and-partial-observability/)
- [奖励塑形与期望效用理论（Reward Shaping and Expected Utility Theory）](https://ml4trading.io/primer/reward-shaping-and-expected-utility-theory/)
- [时序差分学习与贝尔曼方程（Temporal-Difference Learning and Bellman Equations）](https://ml4trading.io/primer/temporal-difference-learning-and-bellman-equations/)

**高级**

- [分布强化学习与考虑尾部风险的动作选择（Distributional RL and Tail-Aware Action Selection）](https://ml4trading.io/primer/distributional-rl-and-tail-aware-action-selection/)
- [策略梯度定理与行动者–评论者架构（Policy Gradient Theorem and Actor-Critic Architectures）](https://ml4trading.io/primer/policy-gradient-theorem-and-actor-critic-architectures/)

<!-- primers end -->

<a id="references"></a>

## 参考文献

- **Aaron J. Snoswell et al.** (2020). [Revisiting Maximum Entropy Inverse Reinforcement Learning: New Perspectives and Algorithms](https://doi.org/10.1109/SSCI47803.2020.9308391).（重新审视最大熵逆向强化学习：新视角与新算法）
- **Adrian Millea** (2021). [Deep Reinforcement Learning for Trading—A Critical Survey](https://doi.org/10.3390/data6110119). *Data*.（用于交易的深度强化学习：批判性综述）
- **Ben Hambly et al.** (2023). [Recent advances in reinforcement learning in finance](https://doi.org/10.1111/mafi.12382). *Mathematical Finance*.（强化学习在金融中的近期进展）
- **Brian D Ziebart et al.** Maximum Entropy Inverse Reinforcement Learning.（最大熵逆向强化学习）
- **Cong Zheng et al.** (2023). [Option Dynamic Hedging Using Reinforcement Learning](http://arxiv.org/abs/2306.10743).（使用强化学习进行期权动态对冲）
- **David Byrd et al.** (2020). [ABIDES: Towards High-Fidelity Multi-Agent Market Simulation](https://doi.org/10.1145/3384441.3395986). *ACM*.（ABIDES：迈向高保真的多智能体市场模拟）
- **Hado van Hasselt et al.** (2015). [Deep Reinforcement Learning with Double Q-learning](https://doi.org/10.48550/arXiv.1509.06461).（使用双重 Q 学习的深度强化学习）
- **H. Buehler et al.** (2019). [Deep hedging](https://doi.org/10.1080/14697688.2019.1571683). *Quantitative Finance*.（深度对冲）
- **Igor Halperin** (2019). [QLBS: Q-Learner in the Black-Scholes(-Merton) Worlds](https://doi.org/10.48550/arXiv.1712.04609).（QLBS：Black–Scholes（–Merton）世界中的 Q 学习器）
- **Igor Halperin et al.** (2025). [Chapter 6: Reinforcement Learning and Inverse Reinforcement Learning: A Practitioner’s Guide for Investment Management](https://doi.org/10.56227/25.1.41).（第 6 章　强化学习与逆向强化学习：投资管理实务指南）
- **John Schulman et al.** (2017). [Proximal Policy Optimization Algorithms](https://doi.org/10.48550/arXiv.1707.06347).（近端策略优化算法）
- **Jonathan Ho and Stefano Ermon** (2016). [Generative Adversarial Imitation Learning](https://doi.org/10.48550/arXiv.1606.03476).（生成式对抗模仿学习）
- **Lili Chen et al.** (2021). [Decision Transformer: Reinforcement Learning via Sequence Modeling](https://doi.org/10.48550/arXiv.2106.01345).（决策 Transformer：通过序列建模进行强化学习）
- **Marco Avellaneda and Sasha Stoikov** (2008). [High-frequency trading in a limit order book](https://doi.org/10.1080/14697680701381228). *Quantitative Finance*.（限价订单簿中的高频交易）
- **Matthew Dixon and Igor Halperin** (2020). [G-Learner and GIRL: Goal Based Wealth Management with Reinforcement Learning](https://doi.org/10.48550/arXiv.2002.10990).（G-Learner 与 GIRL：基于强化学习的目标导向型财富管理）
- **Michael Kearns and Yuriy Nevmyvaka** Machine Learning for Market Microstructure and High Frequency Trading.（面向市场微观结构和高频交易的机器学习）
- **Petter N. Kolm and Gordon Ritter** (2019). [Modern Perspectives on Reinforcement Learning in Finance](https://doi.org/10.2139/ssrn.3449401).（强化学习在金融中的当代视角）
- **Richard S Sutton et al.** (2000). [Policy Gradient Methods for Reinforcement Learning with Function Approximation](http://papers.nips.cc/paper/1713-policy-gradient-methods-for-reinforcement-learning-with-function-approximation.pdf). *MIT Press*.（基于函数逼近的强化学习策略梯度方法）
- **Richard S. Sutton et al.** (2018). Reinforcement Learning: An Introduction. *A Bradford Book*.（强化学习导论）
- **Robert Almgren and Neil Chriss** (2001). [Optimal execution of portfolio transactions](https://doi.org/10.21314/jor.2001.041). *The Journal of Risk*.（投资组合交易的最优执行）
- **Saurabh Arora and Prashant Doshi** (2021). [A survey of inverse reinforcement learning: Challenges, methods and progress](https://doi.org/10.1016/j.artint.2021.103500). *Artificial Intelligence*.（逆向强化学习综述：挑战、方法与进展）
- **Shuo Sun et al.** (2023). [Reinforcement Learning for Quantitative Trading](https://doi.org/10.1145/3582560). *ACM Transactions on Intelligent Systems and Technology*.（用于量化交易的强化学习）
- **Steve Y. Yang et al.** (2015). [Gaussian process-based algorithmic trading strategy identification](https://doi.org/10.1080/14697688.2015.1011684). *Quantitative Finance*.（基于高斯过程的算法交易策略识别）
- **Tuomas Haarnoja et al.** (2018). [Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor](https://doi.org/10.48550/arXiv.1801.01290).（软行动者–评论者：使用随机行动者的离策略最大熵深度强化学习）
- **Vijay Konda and John Tsitsiklis** (1999). [Actor-Critic Algorithms](https://papers.nips.cc/paper_files/paper/1999/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html). *MIT Press*.（行动者–评论者算法）
- **Volodymyr Mnih et al.** (2015). [Human-level control through deep reinforcement learning](https://doi.org/10.1038/nature14236). *Nature*.（通过深度强化学习实现人类水平的控制）
- **Yadh Hafsi and Edoardo Vittori** (2025). [Optimal Execution with Reinforcement Learning](https://doi.org/10.48550/arXiv.2411.06389).（使用强化学习实现最优执行）
- **Yang Li et al.** (2025). [FlowHFT: Imitation Learning via Flow Matching Policy for Optimal High-Frequency Trading under Diverse Market Conditions](https://doi.org/10.48550/arXiv.2505.05784).（FlowHFT：通过流匹配策略进行模仿学习，在不同市场条件下优化高频交易）
- **Yuriy Nevmyvaka et al.** (2006). [Reinforcement learning for optimized trade execution](https://doi.org/10.1145/1143844.1143929). *Association for Computing Machinery*.（用于优化交易执行的强化学习）
- **Ziyu Wang et al.** (2016). [Dueling Network Architectures for Deep Reinforcement Learning](https://doi.org/10.48550/arXiv.1511.06581).（用于深度强化学习的竞争式网络架构）
