<a id="chapter-1-the-process-is-your-edge"></a>

# 第 1 章　研究流程就是你的交易优势

交易业绩能否长久，关键在于研究流程能否经受住市场变化、信号中的噪声和真实交易摩擦的考验。相比之下，选择一个复杂的模型没有那么重要。本章给出一组描述市场变化的概念，用近期的市场冲击说明原本看似牢靠的假设如何失效，并引导读者换一个角度看待机器学习交易：研究的核心问题是如何适应变化，单靠比较模型优劣无法回答它。

<a id="learning-objectives"></a>

## 学习目标

* 区分结构突变、市场状态、数据漂移、概念漂移和在线检测，解释静态交易模型的表现为何会随市场变化而衰减。
* 把 ML4T 工作流程作为一套从研究通往生产的体系来理解，说明其数据基础设施、界定研究范围时须始终遵守的约束、反复迭代的研究环节，以及如何把实盘信息反馈给研究环节。
* 界定探索与验证之间的证据边界，解释为什么记录每一次试验、封存留出样本，以及在评估中考虑策略的筛选过程，有助于维护研究结论的可信度。
* 说明因果推断和生成式人工智能如何融入严谨的交易流程，能带来哪些主要益处，也会引入哪些新的失效方式。
* 从市场状态、策略能否落地以及实盘监控三个角度诊断策略的薄弱环节，并根据独立研究者和机构的实际条件落实研究纪律。

<a id="sections"></a>

## 各节内容

<a id="11-why-process-discipline-matters"></a>

### 1.1 为什么研究需要流程纪律

本节阐明全章的中心观点。要在交易中长期取得业绩，挑选复杂模型的重要性低于坚持一套严谨的研究流程。这套流程必须经得起市场变化、信号噪声和实际交易摩擦的考验。本节介绍可用于描述市场变化的术语，说明近期的市场冲击暴露了哪些脆弱假设，并把机器学习交易的问题从“哪个模型最好”转向“市场变了，研究和策略该怎样适应”。

<a id="12-introducing-the-ml4t-workflow"></a>

### 1.2 认识 ML4T 工作流程

本节介绍贯穿全书的框架。研究从能够按历史时点还原当时可知信息的数据基础设施开始，先明确研究范围，再迭代开发特征和模型。此后还要设计切实可行的交易策略，按规范部署，并持续监控。由此，交易研究的整个生命周期都可以管理：每个阶段留下可供审查的材料，各环节之间有明确的交接，探索想法与验证结论也有清楚的分界。

<a id="13-causal-inference-and-generative-ai-in-the-workflow"></a>

### 1.3 工作流程中的因果推断与生成式人工智能

本节把两类方法放回实际研究流程中，考察它们分别能解决什么问题。因果推断有助于更准确地描述作用机制、阐明假设，并诊断出错的原因。生成式人工智能可以拓展研究能力，帮助处理非结构化数据，同时也带来了信息泄漏、模型编造内容和工作流程过度膨胀等风险。这些新工具越强大，研究纪律就越有价值。

<a id="14-keeping-up-with-changing-market-regimes"></a>

### 1.4 跟上市场状态的变化

本节把非平稳性这个抽象概念转化为研究和实盘中的具体工作。市场状态可以用来解释现象、检验稳健性和监控实盘表现；其首要用途是认识风险，把它直接当作择时信号则缺乏可靠性。因子和宏观两个例子说明了如何使用这类方法：识别对策略不利的环境，并在出现这些环境时采取事先约定的风险管理措施。

- [`factor_regimes`](factor_regimes.ipynb) — 采用 AQR 的“因子溢价百年数据集”（A Century of Factor Premia），对其中的因子收益率拟合高斯混合模型（GMM），演示如何以无监督学习识别市场状态。
- [`macro_regimes`](macro_regimes.ipynb) — 根据美国联邦储备经济数据库（FRED）的宏观指标，以无监督学习识别市场状态，再用标普 500 指数的波动率和回撤检验识别结果。

<a id="15-independent-versus-institutional-workflows-in-the-real-world"></a>

### 1.5 独立研究者与投资机构怎样落实工作流程

本节讨论这套流程在真实工作环境中如何运作。机构内部的制衡和审查环节会给工作增加阻力，也能帮助团队拦下问题。独立研究者则需要自己建立这样的约束，例如记录研究过程、设置检查节点，以及事先写明何时停止。读者可以借此判断，独立开展研究时哪些环节容易失守、在哪些方面仍具竞争力，以及为什么反复使用同一套基础设施能让研究质量持续提高。

<a id="running-the-notebooks"></a>

## 运行笔记本

```bash
# 在仓库根目录运行
uv run python 01_process_is_edge/<notebook>.py

# 测试模式（通过 Papermill 使用缩小的数据集）
uv run pytest tests/test_chapter_notebooks.py -v -k "01_process_is_edge"
```

<a id="references"></a>

## 参考文献

- **Alex Botte and Doris Bao** (2021). [《用机器学习建立市场状态模型》（A Machine Learning Approach to Regime Modeling）](https://www.twosigma.com/articles/a-machine-learning-approach-to-regime-modeling/).
- **Andrew Ang and Geert Bekaert** (2002). [《市场状态转换下的国际资产配置》（International Asset Allocation With Regime Shifts）](https://doi.org/10.1093/rfs/15.4.1137). *Review of Financial Studies*.
- **Andrew W. Lo** (2004). [《适应性市场假说：从演化视角看市场效率》（The Adaptive Markets Hypothesis: Market Efficiency from an Evolutionary Perspective）](https://papers.ssrn.com/abstract=602222).
- **Antti Ilmanen et al.** (2021). [《因子溢价如何随时间变化？来自一百年数据的证据》（How Do Factor Premia Vary Over Time? A Century of Evidence）](https://doi.org/10.2139/ssrn.3400998).
- **A. Sinem Uysal and John M. Mulvey** (2021). [《用机器学习构建状态转换风险平价投资组合》（A Machine Learning Approach in Regime-Switching Risk Parity Portfolios）](https://doi.org/10.3905/jfds.2021.1.057). *The Journal of Financial Data Science*.
- **Bernhard Schölkopf et al.** (2021). [《迈向因果表征学习》（Towards Causal Representation Learning）](https://doi.org/10.48550/arXiv.2102.11107).
- **Blanka Horvath et al.** (2021). [《用瓦瑟斯坦距离对市场状态进行聚类》（Clustering Market Regimes Using the Wasserstein Distance）](https://doi.org/10.2139/ssrn.3947905).
- **Campbell R. Harvey et al.** (2016). [《……以及预期收益率的横截面》（...and the Cross-Section of Expected Returns）](https://doi.org/10.1093/rfs/hhv059). *Review of Financial Studies*.
- **Darrell Duffie** (2020). [《美国国债仍是全球的避风港吗？新冠危机后美国国债市场的重新设计》（Still the World's Safe Haven? Redesigning the U.S. Treasury Market After the COVID-19 Crisis）](https://www.brookings.edu/wp-content/uploads/2020/05/WP62_Duffie_v2.pdf).
- **David Easley et al.** (2012). [《成交量时钟：认识高频交易范式》（The Volume Clock: Insights into the High Frequency Paradigm）](https://doi.org/10.2139/ssrn.2034858).
- **Frank J. Fabozzi and Caleb C. Stenholm** (2025). [《战略纪律：资产管理与军事行动的相通之处》（Strategic Discipline: How Asset Management Mirrors Military Operations）](https://doi.org/10.3905/jpm.2025.1.769). *The Journal of Portfolio Management*.
- **Frank J. Fabozzi et al.** (2024). [《范式转变：在投资应用的因果建模中采用整体视角》（Paradigm Shift: Embracing Holism in Causal Modeling for Investment Applications）](https://doi.org/10.3905/jpm.2024.51.1.159). *The Journal of Portfolio Management*.
- [《Gartner 称近半数首席信息官正计划部署人工智能》（Gartner Says Nearly Half of CIOs Are Planning to Deploy Artificial Intelligence）](https://www.gartner.com/en/newsroom/press-releases/2018-02-13-gartner-says-nearly-half-of-cios-are-planning-to-deploy-artificial-intelligence).
- **James Ryseff et al.** (2024). [《人工智能项目失败的根源与成功之道：避开 AI 项目的反面模式》（The Root Causes of Failure for Artificial Intelligence Projects and How They Can Succeed: Avoiding the Anti-Patterns of AI）](https://www.rand.org/pubs/research_reports/RRA2680-1.html).
- **Judea Pearl** (2019). [《因果推断的七种工具及对机器学习的思考》（The seven tools of causal inference, with reflections on machine learning）](https://doi.org/10.1145/3241036). *Communications of the ACM*.
- **Justina Lee** (2025). [《英仕曼集团称智能体 AI 已开始构思量化交易信号》（Man Group Says Agentic AI Is Now Devising Quant Trading Signals）](https://www.bloomberg.com/news/articles/2025-07-10/man-group-says-agentic-ai-is-now-devising-quant-trading-signals). *Bloomberg.com*.
- **Marcos Lopez de Prado** (2018). 《金融机器学习进阶》（Advances in Financial Machine Learning）. *John Wiley & Sons*.
- **Marcos Lopez de Prado et al.** (2024). [《论因果因子投资的依据》（The Case for Causal Factor Investing）](https://doi.org/10.2139/ssrn.4774522).
- **Marcos López de Prado** (2018). 《多数机器学习基金失败的十个原因》（The 10 Reasons Most Machine Learning Funds Fail）. *The Journal of Portfolio Management*.
- **Marcos López de Prado and Vincent Zoonekynd** (2025). [《纠正因子幻象：因果因子投资的研究规程》（Correcting the Factor Mirage: A Research Protocol for Causal Factor Investing）](https://doi.org/10.3905/jpm.2025.1.794). *The Journal of Portfolio Management*.
- **Martin Luk** (2023). [《生成式人工智能：概况、经济影响及其在资产管理中的应用》（Generative AI: Overview, Economic Impact, and Applications in Asset Management）](https://doi.org/10.2139/ssrn.4574814).
- **Robert D. Arnott et al.** (2018). [《机器学习时代的回测规程》（A Backtesting Protocol in the Era of Machine Learning）](https://doi.org/10.2139/ssrn.3275654).
- **Robin Marshall** (2023). [《股票与债券之间引人注目的协调关系》（The remarkable harmony between stocks and bonds）](https://www.lseg.com/en/insights/ftse-russell/marriage-inconvenience-remarkable-harmony-between-stocks-and-bonds).
- **Shihao Gu et al.** (2020). [《用机器学习进行实证资产定价》（Empirical Asset Pricing via Machine Learning）](https://doi.org/10.1093/rfs/hhaa009). *The Review of Financial Studies*.
- **Stefano Giglio et al.** (2022). [《因子模型、机器学习与资产定价》（Factor Models, Machine Learning, and Asset Pricing）](https://doi.org/10.1146/annurev-financial-101521-104735). *Annual Review of Financial Economics*.
- **Stefan Studer et al.** (2021). [《迈向 CRISP-ML(Q)：一套包含质量保证方法的机器学习过程模型》（Towards CRISP-ML(Q): A Machine Learning Process Model with Quality Assurance Methodology）](https://doi.org/10.3390/make3020020). *Machine Learning and Knowledge Extraction*.
- **Ziang Fang and Jason Moore** (2025). 《人工智能在获取阿尔法收益上能做什么，又有哪些事暂时做不到》（What AI Can (and Can't Yet) Do for Alpha）。
