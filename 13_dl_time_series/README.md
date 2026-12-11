<a id="chapter-13-deep-learning-for-time-series"></a>

# 第 13 章　用于时间序列的深度学习（Chapter 13: Deep Learning for Time Series）

第 11、12 章把预测看作横截面问题，即根据今天的特征预测未来标签。本章把问题收窄：观测的*先后顺序*在什么时候含有横截面模型看不见的信号？哪些架构能提取这种信号？

本章的答案颇为克制。循环网络需要顺序计算，精度却没有相应提高。取代它们的那一代 Transformer 在标准基准测试中一度输给简单的线性模型。在本书的案例中，深度学习明显胜出的证据也只集中在很小的范围。各 Notebook 让读者动手核验这些说法。

<a id="learning-objectives"></a>

## 学习目标

* 解释为何循环序列模型在长上下文预测中遇到计算和优化瓶颈。
* 比较分解、注意力、状态空间和强线性基准这几种时间建模思路，说明各自的适用情形。
* 借助线性模型等强基准及前向滚动评估等诊断方法，判断序列模型的复杂度是否值得。
* 区分 PatchTST、iTransformer 和 TFT 等当代时间序列 Transformer 的设计思路，联系多变量结构、协变量与预测期限理解这些选择。
* 判断金融预测问题何时适合用序列作为输入直接做面板回归，何时适合做多步时间序列预测。
* 评估时间序列基础模型用于金融时的适配方式，以及迁移不匹配与预训练数据污染的影响。
* 利用 MC Dropout 和深度集成等不确定性估计方法，在交易决策中考虑风险。

<a id="sections"></a>

## 章节内容

<a id="131-recurrent-networks-and-their-limits"></a>

### 13.1 循环网络及其局限

先看历史基准及其瓶颈。LSTM 缓解了梯度消失，但循环结构仍要求按顺序计算，也难以处理相距很远的观测。本章后面的各种架构都试图摆脱这一限制。

- [`01_core_architectures`](01_core_architectures.ipynb) - 在同一面板上比较 MLP、一维 CNN、LSTM 和 GRU。按每个样本的目标日期对齐，将数据分成三组并清除重叠样本。计时只取单个训练步，以减少共享硬件上其他任务的影响，使比较更能反映架构差异。改变窗口长度时保持评分日期不变。

<a id="132-n-beats-and-explicit-decomposition"></a>

### 13.2 N-BEATS 与显式分解

N-BEATS 以结构设计应对循环网络的瓶颈：用基函数把趋势和季节性明确写进预测，不再期待网络自行发现它们。

- [`02_nbeats_interpretable`](02_nbeats_interpretable.ipynb) - 在 PyTorch 中从头构建通用版和可解释版 N-BEATS。解读分解时，要区分“每个模块在协助预测时*获准表示*的成分”和“数据序列本身的规律”。还会看到留出分区完全超出训练取值范围，以及最后一个模块的回推输出头根本收不到梯度。

<a id="133-attention-for-time-series"></a>

### 13.3 时间序列的注意力机制

介绍 Transformer 如何进入预测领域，以及适配时间数据所需的改动，包括分块、位置编码和解码器设计。方法的陷阱和潜力同样值得留意。

<a id="134-linear-baselines-versus-transformers"></a>

### 13.4 线性基准与 Transformer 的较量

本节重新审视评判标准。Zeng 等人发现，一代 Transformer 变体竟在简单线性模型面前失色。面对更复杂的架构，先检验它能否胜过一个认真构建的简单基准。

- [`03_great_debate`](03_great_debate.ipynb) - 在 ETF 日收益上比较 Linear、D-Linear、N-Linear 和标准 Transformer，并重现原论文的打乱顺序诊断。同时观察误差变化和预测值移动了多少，因为只看误差无法判断模型是否利用了顺序。

<a id="135-modern-transformer-variants"></a>

### 13.5 当代 Transformer 变体

被质疑后出现的新一代方法，分别应对不同的结构问题：局部模式、变量间依赖，以及协变量丰富的预测任务。不能仅据出现先后就认定后者更先进。

- [`04_transformers`](04_transformers.ipynb) - PatchTST 用连续若干日作为一个词元，iTransformer 则用一个特征的整段历史作为一个词元。二者改变的是*词元表示什么*，并非单纯扩大模型。本例逐头读取 iTransformer 的注意力，避免平均掩盖差异，同时说明注意力权重能支持哪些解读、又有哪些局限。

<a id="136-alternative-architectures-and-foundation-models"></a>

### 13.6 其他架构与基础模型

跳出线性模型与 Transformer 的争论，考察卷积、混合器、状态空间模型、图像编码和预训练预测器。根据上下文长度、协变量结构、计算成本和金融领域特有的迁移差距逐一判断，并非将它们简单视为一串升级方案。

- [`05_tcn`](05_tcn.ipynb) - 实现时间卷积网络：用填充和裁剪构成因果卷积，每层将膨胀率加倍，并加入残差块。区分裁剪实际保证的因果性与防止目标进入输入的机制，后者由窗口划分保证。
- [`06_tsmixer`](06_tsmixer.ipynb) - 去掉注意力和卷积，只保留全连接层，每次沿一个轴进行变换。推导计算成本，并输出参数数目供读者核算。
- [`07_mamba_ssm`](07_mamba_ssm.ipynb) - 用易读的 Python 循环实现选择性状态空间模型，注明与参考实现的四处差异及其代码位置。区分线性时间扫描的原因与允许并行化的条件。
- [`08_cnn_image_encoding`](08_cnn_image_encoding.ipynb) - 把每个窗口转换成格拉姆角场和马尔可夫转移场，两者作为一对图像交给 CNN。两种编码都在窗口内部归一化，网络看不到原始收益的水平与范围；由于目标标签本身是收益，这一点尤其重要。
- [`09_foundation_models`](09_foundation_models.ipynb) - 用零样本方式运行 Chronos 和 TinyTimeMixer，与在该面板上拟合的 LSTM 和岭回归比较，四者读取相同的单变量历史。说明用某个量的预测与另一个量的标签计算秩 IC 能得出什么结论，并指出预训练是任何时间切分都无法检查的泄漏渠道。

<a id="137-a-practical-framework"></a>

### 13.7 实用选择框架

将方法综述转化为决策过程：逐级建立基准，诊断问题，认识到任务表述往往比模型本身的复杂程度更重要。

- [`11_library_landscape`](11_library_landscape.ipynb) - 用原生 PyTorch、sktime 和 Darts 实现同一项单变量预测，比较开发体验。各行的准确度指标缺乏横向可比性，Notebook 会明确说明。沿用最后一个观测值作为预测是其中唯一条件相同的基准对照，而它胜出了。
- [`12_case_study_insights`](12_case_study_insights.ipynb) - 仅读取实验登记库。对具有深度学习流程的案例，汇总 LSTM、NLinear、TSMixer、TCN 和 PatchTST，并与第 11、12 章的线性、梯度提升和 TabM 基准相比。每次只比较覆盖相同验证折和日期的配置。

<a id="138-quantifying-prediction-uncertainty"></a>

### 13.8 量化预测不确定性

从预测走向决策。单个点预测不足以确定仓位：即使预期收益相同，置信程度不同的两个预测也不应获得相同的敞口。

- [`10_uncertainty`](10_uncertainty.ipynb) - MC Dropout 和深度集成都能给出预测的离散程度，但这种离散程度本身不保证区间覆盖率，经验覆盖率表展示了这一点。拆分保形校准可将离散程度转换成具有覆盖性质的区间，前提是满足可交换性。本例在两方面违反该假设，在计算分位数的位置逐项说明。

<a id="139-case-study-insights"></a>

### 13.9 案例研究的发现

[`12_case_study_insights`](12_case_study_insights.ipynb) 汇总的证据催人冷静：深度学习只在本书的一小部分案例中明显胜出，简单序列模型常超过结构更复杂的预测模型，强有力的表格数据基准依然很难超越。

<a id="running-the-notebooks"></a>

## 运行 Notebook

```bash
# 从仓库根目录运行
uv run python 13_dl_time_series/<notebook>.py

# 测试模式：使用 Papermill 缩小数据规模
uv run pytest tests/test_chapter_notebooks.py -v -k "13_dl_time_series"
```

> 第 13 章除 `12_case_study_insights` 外的所有 Notebook 都用 GPU 训练 PyTorch 模型
> （使用 `ml4t-gpu` Docker 镜像）。`12_case_study_insights` 仅读取登记库，只需
> `ml4t` 镜像。
>
> 下表给出在本机（NVIDIA RTX 3090）实测的实际用时和进程内存峰值。
> 内存指占用最大的进程在主机上的常驻内存（RSS），不包括 GPU 显存。
>
> | Notebook | 实际用时 | RSS 峰值 |
> |---|---|---|
> | `01_core_architectures` | 7 分钟 | 2.0 GB |
> | `02_nbeats_interpretable` | 51 秒 | 1.5 GB |
> | `03_great_debate` | 38 秒 | 1.6 GB |
> | `04_transformers` | 2 分 13 秒 | 4.9 GB |
> | `05_tcn` | 50 秒 | 4.9 GB |
> | `06_tsmixer` | 55 秒 | 4.9 GB |
> | `07_mamba_ssm` | 2 分 39 秒 | 4.9 GB |
> | `08_cnn_image_encoding` | 34 秒 | 3.5 GB |
> | `09_foundation_models` | 3 分 33 秒 | 3.1 GB |
> | `10_uncertainty` | 3 分 49 秒 | 4.8 GB |
> | `11_library_landscape` | 23 秒 | 2.2 GB |
> | `12_case_study_insights` | 16 秒 | 1.2 GB |
>
> 不需要 API 密钥。`09_foundation_models` 与 `11_library_landscape` 在首次运行时下载
> HuggingFace 模型检查点，以后从缓存读取。
>
> `12_case_study_insights` 读取各案例的 `case_studies/<cs>/run_log/registry.db`。
> 各架构对应的训练 Notebook（`dl_lstm.py`、
> `dl_nlinear.py`、`dl_tsmixer.py`、`dl_tcn.py`、`dl_patchtst.py`）须事先把实验写入登记库。
> 若某个案例没有符合条件的运行记录，结果中该行留空，程序仍可继续。

<!-- primers start -->
<a id="background-primers"></a>

## 预备知识

[ml4trading.io/primer](https://ml4trading.io/primer/) 从基础讲解本章用到的方法。每篇文章都可以独立阅读，注册账户即可免费阅读全文。

**基础**

- [自相关函数与偏自相关函数的解读（ACF and PACF Interpretation）](https://ml4trading.io/primer/acf-and-pacf-interpretation/)
- [平稳性与单位根（Stationarity and Unit Roots）](https://ml4trading.io/primer/stationarity-and-unit-roots/)
- [信息系数（The Information Coefficient）](https://ml4trading.io/primer/the-information-coefficient/)
- [训练神经网络（Training Neural Networks）](https://ml4trading.io/primer/training-neural-networks/)
- [时间序列的前向滚动验证（Walk-Forward Validation for Time Series）](https://ml4trading.io/primer/walk-forward-validation-for-time-series/)

**进阶**

- [时间依赖条件下的贝叶斯超参数优化（Bayesian Hyperparameter Optimization Under Temporal Dependence）](https://ml4trading.io/primer/bayesian-hyperparameter-optimization-under-temporal-dependence/)
- [傅里叶变换基础（Fourier Transform Foundations）](https://ml4trading.io/primer/fourier-transform-foundations/)
- [损失函数、误差指标及其掩盖的信息（Loss Functions, Error Metrics, and What They Hide）](https://ml4trading.io/primer/loss-functions-error-metrics-and-what-they-hide/)
- [从卡尔曼模型直觉到 Mamba 的状态空间模型（State Space Models from Kalman Intuition to Mamba）](https://ml4trading.io/primer/state-space-models-from-kalman-intuition-to-mamba/)
- [深度时间序列模型的不确定性估计与校准（Uncertainty Estimation and Calibration for Deep Time-Series Models）](https://ml4trading.io/primer/uncertainty-estimation-and-calibration-for-deep-time-series-models/)

**高级**

- [金融中的保形预测：覆盖率、可交换性与漂移（Conformal Prediction in Finance: Coverage, Exchangeability, and Drift）](https://ml4trading.io/primer/conformal-prediction-in-finance-coverage-exchangeability-and-drift/)
- [将不确定性用作特征（Uncertainty as a Feature）](https://ml4trading.io/primer/uncertainty-as-a-feature/)

<!-- primers end -->

<a id="references"></a>

## 参考文献

- **Abdul Fatir Ansari et al.** (2025). [Chronos-2: From Univariate to Universal Forecasting](https://arxiv.org/abs/2510.15821).（Chronos-2：从单变量预测到通用预测）
- **Abdul Fatir Ansari et al.** (2024). [Chronos: Learning the Language of Time Series](https://doi.org/10.48550/arXiv.2403.07815).（Chronos：学习时间序列的语言）
- **Adir Saly-Kaufmann et al.** (2026). [Deep Learning for Financial Time Series: A Large-Scale Benchmark of Risk-Adjusted Performance](https://doi.org/10.48550/arXiv.2603.01820).（金融时间序列深度学习：风险调整表现的大规模基准测试）
- **Agostino Capponi et al.** (2025). [The Nonstationarity-Complexity Tradeoff in Return Prediction](https://doi.org/10.2139/ssrn.5980654).（收益预测中非平稳性与复杂性的权衡）
- **Ailing Zeng et al.** (2022). [Are Transformers Effective for Time Series Forecasting?](https://doi.org/10.48550/arXiv.2205.13504).（Transformer 对时间序列预测有效吗？）
- **Albert Gu and Tri Dao** (2024). [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://doi.org/10.48550/arXiv.2312.00752).（Mamba：使用选择性状态空间实现线性时间序列建模）
- **Ashish Vaswani et al.** (2017). [Attention Is All You Need](http://arxiv.org/abs/1706.03762). *arXiv:1706.03762 [cs]*.（注意力机制足矣）
- **Balaji Lakshminarayanan et al.** (2017). [Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles](https://proceedings.neurips.cc/paper_files/paper/2017/hash/9ef2ed4b7fd2c810847ffa5fa85bce38-Abstract.html). *Curran Associates, Inc.*.（使用深度集成进行简单且可扩展的预测不确定性估计）
- **Boris N. Oreshkin et al.** (2019). [N-BEATS: Neural basis expansion analysis for interpretable time series forecasting](https://openreview.net/forum?id=r1ecqn4YwB).（N-BEATS：用于可解释时间序列预测的神经基展开分析）
- **Bryan Lim and Stefan Zohren** (2021). [Time-series forecasting with deep learning: a survey](https://doi.org/10.1098/rsta.2020.0209). *Philosophical Transactions of the Royal Society A: Mathematical, Physical and Engineering Sciences*.（深度学习时间序列预测综述）
- **Bryan Lim et al.** (2021). [Temporal Fusion Transformers for interpretable multi-horizon time series forecasting](https://doi.org/10.1016/j.ijforecast.2021.03.012). *International Journal of Forecasting*.（用于可解释多期限时间序列预测的时间融合 Transformer）
- **Cristian Challu et al.** (2022). [N-HiTS: Neural Hierarchical Interpolation for Time Series Forecasting](https://arxiv.org/abs/2201.12886v6).（N-HiTS：用于时间序列预测的神经分层插值）
- **Eghbal Rahimikia et al.** (2025). [Re(Visiting) Time Series Foundation Models in Finance](https://doi.org/10.2139/ssrn.5770562).（重新审视金融中的时间序列基础模型）
- **Jingwen Jiang et al.** (2020). [(Re-)Imag(in)ing Price Trends](https://doi.org/10.2139/ssrn.3756587).（重新用图像观察价格趋势）
- **P.J. Werbos** (1990). [Backpropagation through time: what it does and how to do it](https://doi.org/10.1109/5.58337). *Proceedings of the IEEE*.（随时间反向传播：原理与实现）
- **Sepp Hochreiter and Jürgen Schmidhuber** (1996). LSTM can solve hard long time lag problems. *MIT Press*.（LSTM 能够处理困难的长时间滞后问题）
- **Sepp Hochreiter et al.** (2001). Gradient flow in recurrent nets: the difficulty of learning long-term dependencies.（循环网络中的梯度流：学习长期依赖的困难）
- **Shaojie Bai et al.** (2018). [An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling](https://arxiv.org/abs/1803.01271v2).（对用于序列建模的通用卷积网络与循环网络的实证评估）
- **Si-An Chen et al.** (2023). [TSMixer: An All-MLP Architecture for Time Series Forecasting](https://arxiv.org/abs/2303.06053).（TSMixer：用于时间序列预测的全 MLP 架构）
- **Slawek Smyl** (2020). [A hybrid method of exponential smoothing and recurrent neural networks for time series forecasting](https://doi.org/10.1016/j.ijforecast.2019.03.017). *International Journal of Forecasting*.（结合指数平滑与循环神经网络的混合时间序列预测方法）
- **Syama Sundar Rangapuram et al.** (2018). Deep State Space Models for Time Series Forecasting.（用于时间序列预测的深度状态空间模型）
- **Taha Aksu et al.** (2024). [GIFT-Eval: A Benchmark For General Time Series Forecasting Model Evaluation](https://arxiv.org/abs/2410.10393v2).（GIFT-Eval：通用时间序列预测模型的评估基准）
- **Xu Liu et al.** (2024). [Moirai-MoE: Empowering Time Series Foundation Models with Sparse Mixture of Experts](https://doi.org/10.48550/arXiv.2410.10469).（Moirai-MoE：用稀疏混合专家增强时间序列基础模型）
- **Yarin Gal and Zoubin Ghahramani** (2016). [Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning](https://proceedings.mlr.press/v48/gal16.html). *PMLR*.（将 Dropout 视为贝叶斯近似：表示深度学习中的模型不确定性）
- **Yifan Hu et al.** (2025). [FinMamba: Market-Aware Graph Enhanced Multi-Level Mamba for Stock Movement Prediction](https://arxiv.org/abs/2502.06707v1).（FinMamba：通过感知市场的图增强多层 Mamba 预测股票走势）
- **Yijia Xiao et al.** (2025). [TradingAgents: Multi-Agents LLM Financial Trading Framework](https://doi.org/10.48550/arXiv.2412.20138).（TradingAgents：基于多智能体大语言模型的金融交易框架）
- **Yong Liu et al.** (2023). [iTransformer: Inverted Transformers Are Effective for Time Series Forecasting](https://arxiv.org/abs/2310.06625v4).（iTransformer：反转式 Transformer 在时间序列预测中行之有效）
- **Yuqi Nie et al.** (2023). [A Time Series is Worth 64 Words: Long-term Forecasting with Transformers](https://doi.org/10.48550/arXiv.2211.14730).（一条时间序列抵得上 64 个词：使用 Transformer 进行长期预测）
- **Yusuf Meric Karadag et al.** (2025). [ms-Mamba: Multi-scale Mamba for Time-Series Forecasting](https://arxiv.org/abs/2504.07654v2).（ms-Mamba：用于时间序列预测的多尺度 Mamba）
- **Zhongzheng Qiao et al.** (2026). [It's TIME: Towards the Next Generation of Time Series Forecasting Benchmarks](https://arxiv.org/abs/2602.12147). *ICML*.（是时候了：迈向下一代时间序列预测基准）
- **Zihao Zhang et al.** (2019). [DeepLOB: Deep Convolutional Neural Networks for Limit Order Books](https://doi.org/10.1109/TSP.2019.2907260). *IEEE Transactions on Signal Processing*.（DeepLOB：用于限价订单簿的深度卷积神经网络）
