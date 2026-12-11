<a id="chapter-5-synthetic-financial-data"></a>

# 第 5 章　合成金融数据

市场价格的历史只实际发生过一次，研究者却会反复在这条轨迹上寻找策略。仅此一点，就足以使回测结果变得脆弱。本章探讨怎样才能生成更多值得信赖的价格路径：生成器需要保留哪些性质，怎样检验它是否做到，以及这需要付出多少隐私和研究成本。经典模拟基线、生成对抗网络、扩散模型和用大语言模型生成表格数据，都接受同一套评估，因为在这个问题上，验证方案比架构选择更重要。

<a id="learning-objectives"></a>

## 学习目标

* 解释交易研究为何受限于已实现的市场路径，以及自适应搜索和多重检验如何抬高表面上的回测业绩。
* 使用自助法和随机波动率模型等经典模拟方法，为合成数据生成提供可解释的基准。
* 根据数据结构和下游目标选择合成数据方法，包括适用于金融时间序列和表格数据的学习型生成器。
* 采用基于典型统计规律、依赖结构和具体任务的评估方法诊断生成数据，包括进行“在合成数据上训练、在真实数据上测试”的对照评估。
* 评估隐私风险及生成器特有的风险，包括信息泄漏、偏差放大、对生成器过拟合，以及生成场景的新颖性有限。

<a id="sections"></a>

## 各节内容

<a id="51-the-quants-dilemma"></a>

### 5.1 量化研究者的困境

即使尚未引入生成模型，回测也可能很脆弱。研究者会根据前次结果不断调整策略，而历史路径只有一条，因此出色的样本内业绩可能只是碰上了有利的历史环境，或是反复搜索的结果。本节由此提出用合成数据将稳健性分析扩展到这一条已发生路径之外，同时明确任何有用的生成器都应保留哪些经验规律。

<a id="52-evaluating-synthetic-financial-data"></a>

### 5.2 评估合成金融数据

本节在介绍各种生成器之前先确立全章共同使用的评判标准。合成数据看起来逼真，仍可能无法使用。金融数据的重要结构往往体现在罕见事件、依赖关系的变化和有条件的动态中，仅检查分布中部是不够的。本章始终考察保真度、实用性和隐私三个标准，改善其中一项往往要在另外两项上作出取舍。

<a id="53-classical-simulation-baselines"></a>

### 5.3 经典模拟基线

在引入深度生成模型之前，先建立可解释的基线。自助法、几何布朗运动（GBM）、跳跃扩散、均值回归、Heston 模型和 GARCH 模型所需样本较少，也更容易验证。在真正关系到下游用途的诊断指标上，这些方法的表现构成学习型生成器应超越的基准。

- [`00_classical_simulation`](00_classical_simulation.ipynb) — 用 GBM、跳跃扩散、均值回归、Heston 和 GARCH 模拟收益率路径，并分别用独立同分布自助法、分块自助法和平稳自助法对真实收益率重采样，检验哪些方法能重现厚尾和波动聚集。这些基线是学习型生成器需要超越的对手。本笔记本使用 ETF 数据。

<a id="54-generative-model-taxonomy"></a>

### 5.4 生成模型的分类

区分判别式建模与生成式建模，并介绍变分自编码器（VAE）、生成对抗网络（GAN）、扩散模型和大语言模型表格生成器如何从数据中学习联合分布，免去手工指定联合分布的需要。选择架构时首先要问：下游用途究竟需要保留哪些结构？

<a id="55-gans-for-financial-time-series"></a>

### 5.5 用于金融时间序列的 GAN

本节是全章对模型差异讨论最细的一节。从基本的对抗训练机制出发，本节介绍 TimeGAN、Tail-GAN、Sig-CWGAN 和 GT-GAN 等面向金融任务的变体，说明每种设计如何应对基础 GAN 在时间结构、尾部风险、路径保真度或不规则时间戳方面的具体不足。读者由此可以根据任务及其可能的失效方式，判断哪种归纳偏好最合适，而不必笼统地追问哪种 GAN 最好。

- [`01_timegan`](01_timegan.ipynb) — 本笔记本实现 TimeGAN（Yoon、Jarrett 与 van der Schaar，NeurIPS 2019），这是生成合成金融时间序列的基础架构。使用 multi_stock_data、state_dict、us_equities 数据。
- [`02_tailgan_tail_risk`](02_tailgan_tail_risk.ipynb) — 本笔记本实现 Tail-GAN（Cont、Xu 与 Zhang，2022）。该 GAN 架构通过可微排序，在合成金融场景中保留在险价值（VaR）和预期短缺（ES）等尾部风险特征。使用 etf_returns、etfs、state_dict 数据。
- [`03_sigcwgan_signatures`](03_sigcwgan_signatures.ipynb) — 构建无条件 Sig-Wasserstein GAN，以期望路径签名之间的解析距离取代训练得到的判别器，并说明条件模型 Sig-CWGAN 如何在此基础上扩展。使用标普 500 指数的对数收益率。需要 `py312` 配置，见本文件末尾的提示。
- [`04_gtgan_irregular`](04_gtgan_irregular.ipynb) — 本笔记本实现一个受 GT-GAN 启发的模型（基于 Jeon 等，NeurIPS 2022），用神经常微分方程处理时间戳天然不等间隔的时间序列。使用第 3 章的 NVDA 成交金额 K 线（对 Databento 数据采样得到）。

<a id="56-diffusion-models-for-financial-time-series"></a>

### 5.6 用于金融时间序列的扩散模型

与对抗训练相比，扩散模型也是有力的选择，而且训练往往更稳定。本节解释去噪框架、扩散模型为何能够拟合金融收益率的结构、条件引导如何支持考虑市场状态的压力测试，以及 Diffusion-TS 为何可作为处理序列金融数据的参考设计。它是本章中颇有希望的通用学习型生成器，但仍需要围绕具体用途仔细验证。

- [`05_diffusion_ts`](05_diffusion_ts.ipynb) — 实现 Diffusion-TS（Yuan 与 Qiao，ICLR 2024）。该模型将去噪预测拆成趋势成分（多项式回归）和季节成分（傅里叶基）。这种可解释结构有助于把缓慢漂移与周期性模式分开，类似经典的 STL 分解，但整个过程是在扩散框架内端到端学习的。

<a id="57-llms-for-structured-financial-data"></a>

### 5.7 用大语言模型生成结构化金融数据

本节从收益率序列扩展到字段类型各异的金融表格。通过序列化、GReaT 工作流程和带约束的后处理，展示大语言模型如何用于信贷、客户与基本面数据。大语言模型能够对异构字段建模，同时也带来新的问题，包括不合法的数据行、数值保真度不足和隐私泄漏。

- [`06_llm_tabular_great`](06_llm_tabular_great.ipynb) — 直接使用 be-great 库实现 GReaT（Generate Realistic Tabular Data），用大语言模型生成逼真的合成金融表格。使用 etf_tabular_data、etfs、from_dir 数据。

<a id="58-applying-the-fidelity-utility-privacy-framework"></a>

### 5.8 应用保真度、实用性与隐私评估框架

本节是全章的方法核心。验证方案比架构选择更重要，应从保真度、实用性与隐私三个维度进行评估。任务层面的主要基准是 TSTR，即在合成数据上训练、在真实数据上测试；隐私方面则检查信息泄漏或差分隐私（DP）保障。这样，合成数据便可以纳入研究流程，得到切实的评估和治理。

- [`07_dp_gan`](07_dp_gan.ipynb) — 使用 PyTorch 官方差分隐私（DP）库 Opacus 演示如何训练生成模型。本例训练的 GAN 具有形式化的隐私保证，可限制关于个别记录的信息泄漏。

<a id="running-the-notebooks"></a>

## 运行笔记本

```bash
# 从仓库根目录运行
uv run python 05_synthetic_data/<notebook>.py

# 测试模式：通过 Papermill 缩小数据规模
uv run pytest tests/test_chapter_notebooks.py -v -k "05_synthetic_data"
```

> 运行时间参考（冷启动且没有缓存的检查点）：
> - `01_timegan`：约 12 分钟，建议使用 GPU。
> - `02_tailgan_tail_risk`：冷启动约 6 分钟，使用缓存检查点时少于 30 秒，建议使用 GPU。
> - `04_gtgan_irregular`：约 6 分钟，建议使用 GPU。
> - `05_diffusion_ts`：约 5 分钟，建议使用 GPU。
> - `06_llm_tabular_great`：约 13 分钟，需要 GPU（微调 distilgpt2）。
> - `07_dp_gan`：约 8 分钟，建议使用 GPU。

> `03_sigcwgan_signatures` 需要 Docker 的 `py312` 配置（signatory 和 esig 仅支持 x86）：
> ```bash
> docker compose --profile py312 run --rm py312 python 05_synthetic_data/03_sigcwgan_signatures.py
> ```

<!-- primers start -->
<a id="background-primers"></a>

## 基础知识读本

本章方法的零基础介绍见 [ml4trading.io/primer](https://ml4trading.io/primer/)。每篇读本均可独立阅读，注册账户即可免费阅读全文。

**基础读本**

- [如何解读自相关函数（ACF）和偏自相关函数（PACF）](https://ml4trading.io/primer/acf-and-pacf-interpretation/)
- [贝叶斯定理与后验分布](https://ml4trading.io/primer/bayes-theorem-and-posterior-distributions/)
- [因果、混杂与好信号为什么也可能误导](https://ml4trading.io/primer/causality-confounding-and-why-good-signals-can-be-misleading/)
- [用于模拟和验证的金融时间序列典型规律](https://ml4trading.io/primer/stylized-facts-of-financial-time-series-for-simulation-and-validation/)

**进阶读本**

- [具有依赖性的金融时间序列的自助重采样方法](https://ml4trading.io/primer/bootstrap-methods-for-dependent-financial-time-series/)
- [有限样本下的尾部风险估计](https://ml4trading.io/primer/tail-risk-estimation-under-finite-samples/)

<!-- primers end -->

<a id="references"></a>

## 参考文献

- **Martín Abadi et al.** (2016). [《具有差分隐私的深度学习》（Deep Learning with Differential Privacy）](https://doi.org/10.1145/2976749.2978318).
- **David H. Bailey and Marcos Lopez de Prado** (2014). [《折减夏普比率：校正选择偏差、回测过拟合与非正态性》（The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting and Non-Normality）](https://doi.org/10.2139/ssrn.2460551).
- **David H. Bailey et al.** (2015). [《回测过拟合的概率》（The Probability of Backtest Overfitting）](https://doi.org/10.2139/ssrn.2326253).
- **Tim Bollerslev** (1986). [《广义自回归条件异方差》（Generalized autoregressive conditional heteroskedasticity）](https://doi.org/10.1016/0304-4076(86)90063-1). *Journal of Econometrics*.
- **Vadim Borisov et al.** (2023). [《语言模型可以生成逼真的表格数据》（Language Models are Realistic Tabular Data Generators）](https://doi.org/10.48550/arXiv.2210.06280).
- **Adil Rengim Cetingoz and Charles-Albert Lehalle** (2025). [《用于投资组合的合成数据：掷骰子永远无法消除偶然性》（Synthetic Data for Portfolios: A Throw of the Dice Will Never Abolish Chance）](https://arxiv.org/abs/2501.03993v5).
- **R. Cont** (2001). [《资产收益率的经验性质：典型规律与统计问题》（Empirical properties of asset returns: stylized facts and statistical issues）](https://doi.org/10.1080/713665670). *Quantitative Finance*.
- **Rama Cont et al.** (2025). [《Tail-GAN：学习模拟尾部风险情景》（Tail-GAN: Learning to Simulate Tail Risk Scenarios）](https://doi.org/10.48550/arXiv.2203.01664).
- **Prafulla Dhariwal and Alex Nichol** (2021). [《扩散模型在图像合成上胜过 GAN》（Diffusion Models Beat GANs on Image Synthesis）](https://arxiv.org/abs/2105.05233v4).
- **Florian Eckerli and Joerg Osterrieder** (2021). [《生成对抗网络在金融中的应用综述》（Generative Adversarial Networks in finance: an overview）](https://doi.org/10.48550/arXiv.2106.06364).
- **Xuefeng Gao et al.** (2025). [《用于投资组合优化的基于因子的条件扩散模型》（Factor-Based Conditional Diffusion Model for Portfolio Optimization）](https://doi.org/10.48550/arXiv.2509.22088).
- **Jonathan Ho and Tim Salimans** (2022). [《无分类器的扩散引导》（Classifier-Free Diffusion Guidance）](https://doi.org/10.48550/arXiv.2207.12598).
- **Jonathan Ho et al.** (2020). [《去噪扩散概率模型》（Denoising Diffusion Probabilistic Models）](http://arxiv.org/abs/2006.11239). *arXiv:2006.11239 [cs, stat]*.
- **Jinsung Jeon et al.** (2022). [《GT-GAN：以生成对抗网络实现通用时间序列合成》（GT-GAN: General Purpose Time Series Synthesis with Generative Adversarial Networks）](https://proceedings.neurips.cc/paper_files/paper/2022/hash/f03ce573aa8bce26f77b76f1cb9ee979-Abstract-Conference.html). *Advances in Neural Information Processing Systems*.
- **Sohyeon Kwon and Yongjae Lee** (2024). [《GAN 能学到金融时间序列的典型规律吗？》（Can GANs Learn the Stylized Facts of Financial Time Series?）](https://doi.org/10.48550/arXiv.2410.09850).
- **Hao Ni et al.** (2020). [《用于时间序列生成的条件 Sig-Wasserstein GAN》（Conditional Sig-Wasserstein GANs for Time Series Generation）](http://arxiv.org/abs/2006.05421). *arXiv:2006.05421 [cs, stat]*.
- **Dimitris N. Politis and Joseph P. Romano** (1994). [《平稳自助法》（The Stationary Bootstrap）](https://doi.org/10.2307/2290993). *Journal of the American Statistical Association*.
- **Marcos López de Prado** (2022). [《多重检验下夏普比率的第一类与第二类错误》（Type I and Type II Errors of the Sharpe Ratio under Multiple Testing）](https://doi.org/10.3905/jpm.2022.1.403). *The Journal of Portfolio Management*.
- **Tomonori Takahashi and Takayuki Mizuno** (2024). [《通过扩散模型生成合成金融时间序列》（Generation of synthetic financial time series by diffusion models）](https://doi.org/10.48550/arXiv.2410.18897).
- **Jinsung Yoon et al.** (2019). [《时间序列生成对抗网络》（Time-series Generative Adversarial Networks）](http://papers.nips.cc/paper/8789-time-series-generative-adversarial-networks.pdf). *Curran Associates, Inc.*.
- **Xinyu Yuan and Yan Qiao** (2024). [《Diffusion-TS：用于通用时间序列生成的可解释扩散模型》（Diffusion-TS: Interpretable Diffusion for General Time Series Generation）](https://arxiv.org/abs/2403.01742v3).
