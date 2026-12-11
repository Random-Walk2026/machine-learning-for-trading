<a id="chapter-14-latent-factor-models"></a>

# 第 14 章　潜在因子模型（Chapter 14: Latent Factor Models）

已发表的收益预测变量数以百计。本章先不问该选哪个，而问一个更基本的问题：给定一个收益与特征面板，能从数据本身提取出怎样的共同结构？依据该结构可以做出哪些可靠的判断？

六种估计方法中，有四种共用本章的三阶段框架，但第一阶段各有不同。PCA 最大化所解释的协方差；RP-PCA 在目标中加入定价误差惩罚；IPCA 改变参数化方式，使载荷成为特征的线性函数；条件自编码器则使这个映射非线性。剩下两种方法脱离了这一框架：随机贴现因子（SDF）直接学习定价对象，监督式自编码器端到端地预测收益。Notebook 对比这些估计方法时，结果不能归因于某个单一差异。

全章反复区分两件事：解释协方差与给收益定价。一个主成分可能解释面板中绝大部分方差，却完全不解释预期收益；方差很低的方向也可能获得风险补偿。本章多个 Notebook 的区间估计跨过零，会直接指出这一点，而不单凭点估计给模型排序。

<a id="learning-objectives"></a>

## 学习目标

* 区分解释协方差的因子与被定价的因子，说明这个区别对预测、风险分解和交易的影响。
* 对收益面板实施 PCA，将主成分解读为风险维度或特征组合，诊断协方差噪声、主成分选择及载荷不稳定问题。
* 解释 IPCA 和 RP-PCA 如何通过由特征决定的贝塔和定价误差惩罚扩展 PCA，判断何时它们比单纯最大化方差更合适。
* 实现条件自编码器，根据验证结果选择检查点并进行集成平均，分别评估重构质量与前瞻排序能力。
* 解释对抗式 SDF 估计如何施加无套利限制，以及这一目标与重构之间的区别。
* 跨面板、跨目标比较潜在因子估计方法，并理解当比较区间重叠时证据究竟能说明什么。

<a id="sections"></a>

## 章节内容

<a id="141-making-the-case-for-latent-factors"></a>

### 14.1 为什么研究潜在因子

把“因子动物园”重新表述为建模问题，暂时搁置因子筛选，先区分解释协方差的因子与被定价的因子。其余各节都围绕这一差别展开。

<a id="142-extracting-latent-factors-with-pca"></a>

### 14.2 用 PCA 提取潜在因子

讲解核心线性代数及其在金融面板上的局限：高维协方差估计噪声大，方差大小与定价能力之间存在落差，而且主成分会随样本改变。

- [`01_pca_equity_sectors`](01_pca_equity_sectors.ipynb) - 对行业 ETF 收益实施 PCA，用自助重采样为载荷构造置信区间，并滚动分解因子结构。把主成分解读为市场因子和轮动因子，但在解释每个载荷前，先检验它是否可与零区分。

<a id="143-eigenportfolios-for-equity-strategies"></a>

### 14.3 股票策略的特征组合

将特征向量解读为组合权重，使矩阵分解结果可以服务于风险模型或统计套利组合。

- [`02_eigenportfolios`](02_eigenportfolios.ipynb) - 对流动性最高的 500 只美国股票实施 PCA，构建按总敞口归一化的特征组合，分析行业载荷，实施层次 PCA、残差持续性诊断及双速协方差估计。在滚动分解中区分符号不确定性与真正的子空间漂移，即辨别一个主成分只是符号翻转，还是结构已经改变。展示风险分解时，不据此宣称能获利。

<a id="144-decoding-the-yield-curve"></a>

### 14.4 解读收益率曲线

这是 PCA 最清晰的实证应用。水平、斜率和曲率几乎解释了收益率曲线的全部变动，因此固定收益是潜在因子方法最少受到争议的领域。

- [`03_yield_curve_decomposition`](03_yield_curve_decomposition.ipynb) - 将美国国债收益率变化分解为三个主成分，并用于因子对冲。整个研究是描述性的，没有目标标签、模型选择或业绩主张；Notebook 还解释了为什么此处不适用训练集与测试集划分。

<a id="145-bridging-economics-and-statistics-with-advanced-models"></a>

### 14.5 用进阶模型联结经济学与统计学

IPCA 与 RP-PCA 是本章超越单纯提取方差的前两种方法。IPCA 让特征决定随时间变化的贝塔，RP-PCA 则调整估计目标，使其偏向获得风险补偿的因子方向。

- [`04_ipca`](04_ipca.ipynb) - 在载荷矩阵已知的合成面板上运行交替最小二乘法，从而可以对照真值检验子空间的恢复效果。随后将估计出的因子送入本章的三阶段预测适配器，无需预先假定这些因子可预测。
- [`05_rp_pca`](05_rp_pca.ipynb) - 构造修正后的协方差矩阵，遍历定价误差惩罚权重。分别报告对训练样本均值的拟合效果和在评估样本上的重构效果，并输出各项指标在权重遍历过程中的取值范围。两项指标的变化幅度相差很大，坐标轴自动缩放会掩盖这一差别。

<a id="146-the-conditional-autoencoder"></a>

### 14.6 条件自编码器

同一家族中的非线性方法。保留条件因子结构，只用神经网络取代线性载荷映射。

- [`06_conditional_autoencoder`](06_conditional_autoencoder.ipynb) - 贝塔网络以特征为输入，因子网络以联合估计的管理组合为输入，共同训练以重构同期数据；另用前向滚动的适配器预测下一期因子实现值。每个集成成员都有自己的因子旋转，因而在资产预测值上取平均，不能直接平均载荷。

<a id="147-the-stochastic-discount-factor-and-the-supervised-autoencoder-models"></a>

### 14.7 随机贴现因子与监督式自编码器

两个模型以相反的理由跳出三阶段框架。SDF 直接做定价，不留下需要预测的因子历史；监督式自编码器直接做预测，没有中间因子这一步。

- [`07_stochastic_discount_factor`](07_stochastic_discount_factor.ipynb) - 让组合权重网络与矩条件网络进行对抗训练，另设贝塔网络为资产层的预测输出服务。用因子夏普比率和定价误差衡量定价核，用秩 IC 衡量排序表现，分别解读两类指标。
- [`08_supervised_autoencoder`](08_supervised_autoencoder.ipynb) - 重构任务和两个分类输出头共用一个瓶颈层。每个验证折按最长标签期限清除重叠样本；测试窗口前再留出同等长度的第二道隔离带。各期限分别报告 AUC 及其区块自助法区间；标签重叠会使朴素区间过窄。

<a id="148-case-study-insights"></a>

### 14.8 案例研究的发现

将实验登记库中的案例证据放在一起，比较潜在因子估计方法与第 11 至 13 章的监督学习模型族。

- [`09_case_study_insights`](09_case_study_insights.ipynb) - 只读取案例登记库，不训练模型。所有排序由 Notebook 当场输出，以免重建登记库后正文留下过时的名次。比较潜在模型和监督模型时，先按时间戳和实体键取内连接，保证每项差值均来自同一批资产和日期。

<a id="149-summary"></a>

### 14.9 小结

四种使用适配流程的方法共用第二和第三阶段。本章比较的是模型选择后的验证诊断，不是独立留出测试。

<a id="running-the-notebooks"></a>

## 运行 Notebook

```bash
# 从仓库根目录运行
uv run python 14_latent_factors/<notebook>.py

# 测试模式：使用 Papermill 缩小数据规模
uv run pytest tests/test_chapter_notebooks.py -v -k "14_latent_factors"
```

> `06_conditional_autoencoder`、`07_stochastic_discount_factor` 和
> `08_supervised_autoencoder` 在 GPU 上训练。`06_conditional_autoencoder` 使用
> `ml4t-py312` 镜像，另两个使用 `ml4t-gpu`。其余六个只需要 CPU，
> 使用 `ml4t` 镜像运行。
>
> 下表给出在本机（NVIDIA RTX 3090）实测的实际用时和进程内存峰值。
> 内存指占用最大的进程在主机上的常驻内存（RSS），不包括 GPU 显存。
>
> | Notebook | 实际用时 | RSS 峰值 |
> |---|---|---|
> | `01_pca_equity_sectors` | 15 秒 | 1.0 GB |
> | `02_eigenportfolios` | 19 秒 | 2.9 GB |
> | `03_yield_curve_decomposition` | 8 秒 | 1.0 GB |
> | `04_ipca` | 27 秒 | 1.0 GB |
> | `05_rp_pca` | 12 秒 | 1.1 GB |
> | `06_conditional_autoencoder` | 2 分 2 秒 | 3.7 GB |
> | `07_stochastic_discount_factor` | 50 秒 | 3.7 GB |
> | `08_supervised_autoencoder` | 6 分 45 秒 | 4.6 GB |
> | `09_case_study_insights` | 13 秒 | 1.1 GB |
>
> 不需要 API 密钥。`04_ipca` 自行生成面板，无需读取外部数据。
>
> `09_case_study_insights` 会读取各案例的
> `case_studies/<cs>/run_log/registry.db` 及其中各次实验写出的预测文件，
> 因此需要先由潜在因子流程生成这些记录。某个案例
> 若尚未登记任何潜在因子结果，就不会出现在覆盖图中，
> 此情况不算运行失败。

<!-- primers start -->
<a id="background-primers"></a>

## 预备知识

[ml4trading.io/primer](https://ml4trading.io/primer/) 从基础讲解本章用到的方法。每篇文章都可以独立阅读，注册账户即可免费阅读全文。

**基础**

- [协方差矩阵及其估计为何失灵（Covariance Matrices, Estimation, and Why They Break）](https://ml4trading.io/primer/covariance-matrices-estimation-and-why-they-break/)
- [特征值、特征向量与协方差的几何解释（Eigenvalues, Eigenvectors, and the Geometry of Covariance）](https://ml4trading.io/primer/eigenvalues-eigenvectors-and-the-geometry-of-covariance/)
- [假设检验与 p 值（Hypothesis Testing and P-Values）](https://ml4trading.io/primer/hypothesis-testing-and-p-values/)
- [动量与均值回归（Momentum and Mean Reversion）](https://ml4trading.io/primer/momentum-and-mean-reversion/)
- [多重检验与研究者的陷阱（Multiple Testing and the Researcher’s Trap）](https://ml4trading.io/primer/multiple-testing-and-the-researchers-trap/)
- [信息系数（The Information Coefficient）](https://ml4trading.io/primer/the-information-coefficient/)
- [训练神经网络（Training Neural Networks）](https://ml4trading.io/primer/training-neural-networks/)

**进阶**

- [CAPM、APT 与 Fama–French 模型：从贝塔到多因子定价（CAPM, APT, and Fama-French: From Beta to Multifactor Pricing）](https://ml4trading.io/primer/capm-apt-and-fama-french-from-beta-to-multifactor-pricing/)
- [将经典统计检验表述为线性模型（Classical Statistical Tests as Linear Models）](https://ml4trading.io/primer/classical-statistical-tests-as-linear-models/)
- [用于组合配置的协方差收缩估计（Covariance Shrinkage for Portfolio Allocation）](https://ml4trading.io/primer/covariance-shrinkage-for-portfolio-allocation/)
- [HAC 标准误与稳健推断（HAC Standard Errors and Robust Inference）](https://ml4trading.io/primer/hac-standard-errors-and-robust-inference/)
- [复现争论后的多重检验、研究复现与因子动物园（Multiple Testing, Replication, and the Factor Zoo After the Replication Wars）](https://ml4trading.io/primer/multiple-testing-replication-and-the-factor-zoo-after-the-replication-wars/)
- [解读信息系数：稳定性、ICIR 与期限衰减（Reading the Information Coefficient: Stability, ICIR, and Horizon Decay）](https://ml4trading.io/primer/reading-the-information-coefficient-stability-icir-and-horizon-decay/)
- [随机贴现因子、无套利矩条件与 HJ 距离（Stochastic Discount Factors, No-Arbitrage Moments, and HJ Distance）](https://ml4trading.io/primer/stochastic-discount-factors-no-arbitrage-moments-and-hj-distance/)

**高级**

- [条件因子结构：为什么特征能够预测载荷（Conditional Factor Structure: Why Characteristics Predict Loadings）](https://ml4trading.io/primer/conditional-factor-structure-why-characteristics-predict-loadings/)
- [因子模拟组合（Factor-Mimicking Portfolios）](https://ml4trading.io/primer/factor-mimicking-portfolios/)
- [缺乏弹性的市场与资金流驱动的价格（Inelastic Markets and Flow-Driven Prices）](https://ml4trading.io/primer/inelastic-markets-and-flow-driven-prices/)
- [金融 PCA 中的随机矩阵理论（Random Matrix Theory for PCA in Finance）](https://ml4trading.io/primer/random-matrix-theory-for-pca-in-finance/)
- [方差排名为何不同于定价排名：RP-PCA 背后的数学（Why Variance Rank Is Not Pricing Rank: The Math Behind RP-PCA）](https://ml4trading.io/primer/why-variance-rank-is-not-pricing-rank-the-math-behind-rp-pca/)

<!-- primers end -->

<a id="references"></a>

## 参考文献

- **Alexander Swade et al.** (2023). [Factor Zoo (.zip)](https://doi.org/10.2139/ssrn.4605976).（因子动物园（.zip））
- **Amit Goyal** (2012). [Empirical cross-sectional asset pricing: a survey](https://doi.org/10.1007/s11408-011-0177-7). *Financial Markets and Portfolio Management*.（横截面资产定价实证研究综述）
- **Andrew Y. Chen** (2024). [Most claimed statistical findings in cross-sectional return predictability are likely true](http://arxiv.org/abs/2206.15365).（大多数关于横截面收益可预测性的统计发现可能成立）
- **Antoine Didisheim et al.** (2023). [Complexity in Factor Pricing Models](https://doi.org/10.3386/w31689).（因子定价模型的复杂性）
- **Bryan T. Kelly et al.** (2019). [Characteristics are covariances: A unified model of risk and return](https://doi.org/10.1016/j.jfineco.2019.05.001). *Journal of Financial Economics*.（特征即协方差：风险与收益的统一模型）
- **Bryan T. Kelly et al.** (2025). [Artificial Intelligence Asset Pricing Models](https://doi.org/10.3386/w33351).（人工智能资产定价模型）
- **Campbell R. Harvey** (2017). [Presidential Address: The Scientific Outlook in Financial Economics](https://doi.org/10.1111/jofi.12530). *The Journal of Finance*.（主席演讲：金融经济学的科学前景）
- **Campbell R. Harvey and Yan Liu** (2019). [A Census of the Factor Zoo](https://doi.org/10.2139/ssrn.3341728).（因子动物园普查）
- **Campbell R. Harvey et al.** (2016). [...and the Cross-Section of Expected Returns](https://doi.org/10.1093/rfs/hhv059). *Review of Financial Studies*.（……与预期收益的横截面）
- **Damian Kisiel et al.** (2023). [Portfolio Transformer for Attention-Based Asset Allocation](https://doi.org/10.1007/978-3-031-23492-7_6). *Springer International Publishing*.（基于注意力进行资产配置的组合 Transformer）
- **Eugene F. Fama and Kenneth R. French** (1993). [Common risk factors in the returns on stocks and bonds](https://doi.org/10.1016/0304-405X(93)90023-5). *Journal of Financial Economics*.（股票与债券收益中的共同风险因子）
- **Eugene F. Fama and Kenneth R. French** (2015). [A five-factor asset pricing model](https://doi.org/10.1016/j.jfineco.2014.10.010). *Journal of Financial Economics*.（五因子资产定价模型）
- **Francisco Barillas and Jay Shanken** (2018). [Comparing Asset Pricing Models](https://www.jstor.org/stable/26654648). *The Journal of Finance*.（比较资产定价模型）
- **Giuseppe A. Paleologo** (2025). The Elements of Quantitative Investing. *John Wiley & Sons*.（量化投资基础）
- **Gregory Connor and Robert Korajczyk** (2009). Factor Models of Asset Returns.（资产收益的因子模型）
- **Guanhao Feng et al.** (2020). [Taming the Factor Zoo: A Test of New Factors](https://doi.org/10.1111/jofi.12883). *The Journal of Finance*.（驯服因子动物园：新因子的检验方法）
- **Jinho Baik et al.** (2005). [Phase transition of the largest eigenvalue for nonnull complex sample covariance matrices](https://doi.org/10.1214/009117905000000233). *The Annals of Probability*.（非零假设下复样本协方差矩阵最大特征值的相变）
- **John H. Cochrane** (2011). [Presidential Address: Discount Rates](https://doi.org/10.1111/j.1540-6261.2011.01671.x). *The Journal of Finance*.（主席演讲：贴现率）
- **Kewei Hou et al.** (2015). [Digesting Anomalies: An Investment Approach](https://doi.org/10.1093/rfs/hhu068). *The Review of Financial Studies*.（消化异象：一种投资视角）
- **Kewei Hou et al.** (2020). [Replicating Anomalies](https://doi.org/10.1093/rfs/hhy131). *The Review of Financial Studies*.（复现异象）
- **Kewei Hou et al.** (2021). [An Augmented q-Factor Model with Expected Growth*](https://doi.org/10.1093/rof/rfaa004). *Review of Finance*.（含预期增长的扩展 q 因子模型）
- **Luyang Chen et al.** (2021). [Deep Learning in Asset Pricing](https://doi.org/10.48550/arXiv.1904.00745).（资产定价中的深度学习）
- **Marco Avellaneda** (2019). [Hierarchical PCA and Applications to Portfolio Management](https://doi.org/10.48550/arXiv.1910.02310).（层次 PCA 及其在组合管理中的应用）
- **Marco Avellaneda and Jeong-Hyun Lee** (2010). [Statistical arbitrage in the US equities market](https://doi.org/10.1080/14697680903124632). *Quantitative Finance*.（美国股票市场中的统计套利）
- **Martin Lettau and Markus Pelger** (2020). [Estimating latent asset-pricing factors](https://doi.org/10.1016/j.jeconom.2019.08.012). *Journal of Econometrics*.（估计潜在资产定价因子）
- **Matteo Bagnara** (2024). [Asset Pricing and Machine Learning: A critical review](https://doi.org/10.1111/joes.12532). *Journal of Economic Surveys*.（资产定价与机器学习：批判性综述）
- **Nikolay Gospodinov et al.** (2014). [Misspecification-Robust Inference in Linear Asset-Pricing Models with Irrelevant Risk Factors](https://doi.org/10.1093/rfs/hht135). *The Review of Financial Studies*.（含无关风险因子的线性资产定价模型中的误设稳健推断）
- **Nikolay Gospodinov et al.** (2017). [Spurious Inference in Reduced‐Rank Asset‐Pricing Models](https://ideas.repec.org//a/wly/emetrp/v85y2017ip1613-1628.html). *Econometrica*.（降秩资产定价模型中的伪推断）
- **R. David McLean and Jeffrey Pontiff** (2016). [Does Academic Research Destroy Stock Return Predictability?](https://doi.org/10.1111/jofi.12365). *Journal of Finance*.（学术研究会摧毁股票收益的可预测性吗？）
- **Robert B. Litterman and Josè Scheinkman** (1991). [Common Factors Affecting Bond Returns](https://doi.org/10.3905/jfi.1991.692347). *The Journal of Fixed Income*.（影响债券收益的共同因子）
- **Ryan Engel et al.** (2025). [Scaling Conditional Autoencoders for Portfolio Optimization via Uncertainty-Aware Factor Selection](https://doi.org/10.1145/3768292.3770415). *ACM*.（借助考虑不确定性的因子选择扩展组合优化的条件自编码器）
- **Shihao Gu et al.** (2019). [Autoencoder Asset Pricing Models](https://doi.org/10.2139/ssrn.3335536).（自编码器资产定价模型）
- **Shihao Gu et al.** (2020). [Empirical Asset Pricing via Machine Learning](https://doi.org/10.1093/rfs/hhaa009). *The Review of Financial Studies*.（基于机器学习的实证资产定价）
- **Stefano Giglio et al.** (2021). [Test Assets and Weak Factors](https://papers.ssrn.com/abstract=3884696).（测试资产与弱因子）
- **Svetlana Bryzgalova et al.** (2025). [Forest through the Trees: Building Cross-Sections of Stock Returns](https://doi.org/10.1111/jofi.13477). *The Journal of Finance*.（透过树木看森林：构建股票收益横截面）
- **Theis Ingerslev Jensen et al.** (2022). Is There a Replication Crisis in Finance?.（金融学是否存在复现危机？）
- **Thomas M. Idzorek et al.** (2024). [Domesticating the Factor Zoo with Economic Theory](https://doi.org/10.3905/jpm.2024.51.1.097). *The Journal of Portfolio Management*.（用经济理论驯服因子动物园）
- **Yoontae Hwang et al.** (2025). [Deep Learning in Asset Management: Architectures, Applications, and Challenges](https://doi.org/10.3905/jpm.2025.1.780). *The Journal of Portfolio Management*.（资产管理中的深度学习：架构、应用与挑战）
