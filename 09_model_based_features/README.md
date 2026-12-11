<a id="chapter-9-model-based-feature-extraction"></a>

# 第 9 章　基于模型的特征提取

第 8 章通过聚合观测值和确定性变换来构建特征。本章的特征则来自**需要拟合的统计方法**。可以提取系数、持续性指标和潜在状态，也可以使用滤波估计、新息、预测值、条件方差、市场状态概率和后验不确定性。全章采用同一个基本做法：在训练数据上拟合方法，再把它的输出作为特征列。

本章按提取方法组织，而非按经济含义分类，因为一种拟合方法往往可以产生多类特征。卡尔曼滤波器可以给出水平、趋势、新息和不确定性；GARCH 模型可以给出条件波动率和持续性参数；状态模型则可产生概率、持续时间和状态转移结构。它们都必须满足同样的时点要求：任何估计值、状态、预测或概率，都必须只用其标注时点已经可得的信息计算，在滚动前推方案内部重新估计，并将版本与相应的特征一并记录。

<a id="learning-objectives"></a>

## 学习目标

* 区分直接特征与基于模型的特征，判断拟合方法何时能在直接变换之外提供有用信息。
* 从拟合结果中提取预测值、滤波状态、残差、条件波动率、状态概率和不确定性摘要，作为下游特征。
* 从统计诊断、信号变换、波动率模型、不确定性摘要和状态模型中，设计一组精简、可解释的模型特征。
* 只在训练窗口内拟合和选择模型，采用仅用当时信息的滤波输出，避免使用未来信息，并使重新拟合的频率和在线更新符合滚动前推方案，保证历史时点正确性。
* 将单项资产的时序输出转为横截面特征、基准调整特征、配对特征或整个标的池的聚合特征，用于多资产预测。
* 区分适合探索性研究诊断的时间序列方法，以及可在实盘中仅用决策时点信息安全计算的特征。
* 将不确定性和状态模型的输出主要用作条件变量，并识别何时不宜把这些输出单独作为交易信号。

<a id="sections"></a>

## 各节内容

<a id="91-diagnostics-and-stationarity-features"></a>

### 9.1 诊断与平稳性特征

基于模型的特征常常起源于诊断工具，而本节中的诊断有双重用途。它们既用来决定序列需要怎样预处理，也能直接生成下游特征列。例如，用滚动平稳性统计量指示市场状态，以检测出的结构突变日期作为条件变量，用持续性估计概括冲击衰减得有多快。

- [`01_visual_diagnostics`](01_visual_diagnostics.ipynb) — 展示诊断金融序列的步骤，从绘图、平稳性检验和自相关分析，到将同一批统计量的滚动计算结果用作特征。使用 etfs 与 macro 数据。
- [`02_structural_breaks`](02_structural_breaks.ipynb) — 用经典检验和变点搜索找出序列在何处切换状态，并把突变日期转化为特征列。使用 etfs 数据。
- [`03_fractional_differencing`](03_fractional_differencing.ipynb) — 使用分数阶差分，使序列达到平稳，同时比一阶差分保留更多历史记忆。使用 etfs 数据。

<a id="92-transforming-signals-to-uncover-hidden-structure"></a>

### 9.2 通过信号变换揭示隐藏结构

滚动统计量会舍弃序列中相当多的信息。卡尔曼滤波可估计潜在状态，频谱方法可还原周期，小波可揭示特定尺度上的局部行为，路径签名可刻画路径的几何形态。这些表示都比移动平均更丰富，但在用作特征之前，都必须确保只使用当时或此前的信息。

- [`04_kalman_filter`](04_kalman_filter.ipynb) — 将滤波器用作特征提取器，提取水平、趋势、衡量意外程度的新息，以及随时间变化的对冲比率。使用 etfs 数据。
- [`05_spectral_features`](05_spectral_features.ipynb) — 构建频域特征，从小波分解、滚动变换，到功率谱密度估计。使用 etfs 数据。
- [`06_path_signatures`](06_path_signatures.ipynb) — 将路径签名用作特征集合，理解其各项能揭示哪些单靠一组统计矩看不到的结构。需要 `ml4t-py312` 镜像；详见下方运行说明。使用 etfs 数据。

<a id="93-volatility-features"></a>

### 9.3 波动率特征

波动率是这个问题中最容易预测的部分，本节将这种可预测性转化为特征列。ARIMA 的残差和预测区间、GARCH 模型家族的条件方差和持续性、HAR 模型在各个期限上的权重，以及粗糙度指数，各自概括了持续性、非对称性或期限结构的某个方面。

- [`07_arima_features`](07_arima_features.ipynb) — 将 ARIMA 用作特征提取器，提取其残差、预测值和预测区间宽度。使用 etfs 数据。
- [`08_garch_volatility`](08_garch_volatility.ipynb) — 考察条件波动率、持续性参数，以及价格上涨与下跌对波动率影响的不对称性。使用 etfs 数据。
- [`09_har_rough_volatility`](09_har_rough_volatility.ipynb) — 在同一个线性模型中纳入三个期限的波动率，考察构建模型所用的基于价格极差的波动率估计量，以及粗糙度指数。使用 etfs 数据和 Nasdaq-100 分钟级数据。

<a id="94-uncertainty-features"></a>

### 9.4 不确定性特征

模型的不确定性本身也包含信息。即使两个点预测完全相同，后验分布的宽度、预测标准误和区间宽度，也能帮助区分一个估计是识别充分还是识别薄弱。确定仓位规模时就应考虑这一差异。

- [`10_uncertainty_features`](10_uncertainty_features.ipynb) — 向前滚动重估随机波动率模型，用采样器的诊断结果判断后验分布是否可信，并将预测区间用作特征列。使用 etfs 数据。

<a id="95-regime-features"></a>

### 9.5 市场状态特征

可以用透明的阈值规则、隐马尔可夫模型或对整个分布进行聚类，将变化的市场环境编码成特征。将状态信息作为连续的条件变量，往往比按状态生硬地切换多个模型更有效，因为恰恰在判断最重要的时刻，状态归属也最不确定。

- [`11_hmm_regimes`](11_hmm_regimes.ipynb) — 从基本原理理解状态推断，对比滤波与平滑结果，并以两条无需估计参数的规则作为衡量标准。使用 etfs 和 macro 数据。
- [`12_wasserstein_regimes`](12_wasserstein_regimes.ipynb) — 沿用 Horvath 等（2021）的方法，把每个窗口当成一个分布，按 Wasserstein 距离聚类，再与用两个统计矩概括相同窗口的方法比较。使用标普 500 指数数据。
- [`13_regime_as_feature`](13_regime_as_feature.ipynb) — 比较两种做法：将状态概率作为特征列，以及为每种状态单独建模。在每一折内都重新拟合状态模型。使用 etfs 和 macro 数据。

<a id="96-cross-sectional-and-panel-features"></a>

### 9.6 横截面特征与面板特征

同样是四分之一的条件波动率，对公用事业股和生物科技股的含义并不相同。时间序列特征先根据每项资产自己的历史逐一计算，再放到整个标的池中排名、与基准比较、配对或聚合，通常能发挥更大作用。

- [`14_panel_features`](14_panel_features.ipynb) — 先对一对资产分析协整关系并用滤波估计对冲比率，再在面板上构建横截面排名、相对基准的特征和标的池聚合指标。使用 etfs 数据。

<a id="97-summary"></a>

### 9.7 小结

- [`case_study_temporal_summary`](case_study_temporal_summary.ipynb) — 使用案例研究的结果文件，根据文件的数据结构核对九个案例的模型特征阶段实际写入了什么，也说明单凭数据结构不能推断什么。

<a id="running-the-notebooks"></a>

## 运行笔记本

```bash
# 从仓库根目录运行
uv run python 09_model_based_features/<notebook>.py

# 测试模式：通过 Papermill 缩小数据规模
uv run pytest tests/test_chapter_notebooks.py -v -k "09_model_based_features"
```

> 工作站实测运行时间：`10_uncertainty_features` 约需三分钟，主要耗时在采样器；本章其他每本笔记本均可在 40 秒内完成。
>
> `06_path_signatures` 需要 `ml4t-py312` Docker 镜像，因为 `esig` 没有适用于 Python 3.14 的 wheel 安装包：
>
> ```bash
> docker compose --profile py312 run --rm py312 \
>     python 09_model_based_features/06_path_signatures.py
> ```

<!-- primers start -->
<a id="background-primers"></a>

## 基础知识读本

本章方法的零基础介绍见 [ml4trading.io/primer](https://ml4trading.io/primer/)。每篇读本均可独立阅读，注册账户即可免费阅读全文。

**基础读本**

- [如何解读自相关函数（ACF）和偏自相关函数（PACF）](https://ml4trading.io/primer/acf-and-pacf-interpretation/)
- [贝叶斯定理与后验分布](https://ml4trading.io/primer/bayes-theorem-and-posterior-distributions/)
- [假设检验与 p 值](https://ml4trading.io/primer/hypothesis-testing-and-p-values/)
- [马尔可夫链与马尔可夫性](https://ml4trading.io/primer/markov-chains-and-the-markov-property/)
- [按历史时点取数与决策时点的正确性](https://ml4trading.io/primer/point-in-time-data-and-decision-time-correctness/)
- [平稳性与单位根](https://ml4trading.io/primer/stationarity-and-unit-roots/)
- [用于模拟和验证的金融时间序列典型规律](https://ml4trading.io/primer/stylized-facts-of-financial-time-series-for-simulation-and-validation/)
- [波动率：已实现波动率、隐含波动率及其聚集现象](https://ml4trading.io/primer/volatility-realized-implied-and-why-it-clusters/)
- [时间序列的滚动前推验证](https://ml4trading.io/primer/walk-forward-validation-for-time-series/)

**进阶读本**

- [用于特征工程的自回归、移动平均与 ARIMA 基础](https://ml4trading.io/primer/autoregressive-moving-average-and-arima-foundations-for-feature-engineering/)
- [用于有依赖性的数据的分块自助法与置换检验](https://ml4trading.io/primer/block-bootstrap-and-permutation-testing-for-dependent-data/)
- [具有依赖性的金融时间序列的自助重采样方法](https://ml4trading.io/primer/bootstrap-methods-for-dependent-financial-time-series/)
- [协整](https://ml4trading.io/primer/cointegration/)
- [傅里叶变换基础](https://ml4trading.io/primer/fourier-transform-foundations/)
- [HAC 标准误与稳健推断](https://ml4trading.io/primer/hac-standard-errors-and-robust-inference/)
- [微观结构噪声与买卖价跳动](https://ml4trading.io/primer/microstructure-noise-and-bid-ask-bounce/)
- [利用开高低收（OHLC）数据构建基于价格区间的波动率估计量](https://ml4trading.io/primer/range-based-volatility-estimators-from-ohlc-data/)
- [状态空间模型：从卡尔曼滤波的直观理解到 Mamba](https://ml4trading.io/primer/state-space-models-from-kalman-intuition-to-mamba/)
- [平稳性检验：ADF、KPSS 与滚动稳定性信号](https://ml4trading.io/primer/stationarity-tests-adf-kpss-and-rolling-stability-signals/)
- [结构突变诊断与距上次突变的时间特征](https://ml4trading.io/primer/structural-break-diagnostics-and-time-since-break-features/)
- [用于风险控制的波动率预测机制](https://ml4trading.io/primer/volatility-forecasting-mechanics-for-risk-control/)
- [将波动率模型用作特征提取器：GARCH、EGARCH 与 HAR](https://ml4trading.io/primer/volatility-models-as-feature-extractors-garch-egarch-and-har/)

**高级读本**

- [时间序列的贝叶斯推断与马尔可夫链蒙特卡洛（MCMC）](https://ml4trading.io/primer/bayesian-inference-and-mcmc-for-time-series/)
- [分数阶差分：保留记忆，去除单位根](https://ml4trading.io/primer/fractional-differencing-keeping-memory-without-keeping-the-unit-root/)
- [金融序列的路径签名与对数签名](https://ml4trading.io/primer/path-signatures-and-log-signatures-for-financial-sequences/)
- [用于特征工程的状态模型：隐马尔可夫模型、马尔可夫状态切换与分布聚类](https://ml4trading.io/primer/regime-models-for-feature-engineering-hmms-markov-switching-and-distributional-clustering/)
- [用于特征工程的状态空间模型与卡尔曼滤波](https://ml4trading.io/primer/state-space-models-and-kalman-filtering-for-feature-engineering/)
- [把不确定性用作特征](https://ml4trading.io/primer/uncertainty-as-a-feature/)
- [用于多尺度诊断与无前视特征设计的小波方法](https://ml4trading.io/primer/wavelets-for-multi-scale-diagnostics-and-causal-feature-design/)

<!-- primers end -->

<a id="references"></a>

## 参考文献

- (2025). [《Python 卡尔曼滤波与贝叶斯滤波（rlabbe 项目）》（rlabbe/Kalman-and-Bayesian-Filters-in-Python）](https://github.com/rlabbe/Kalman-and-Bayesian-Filters-in-Python).
- **Alan Moreira and Tyler Muir** (2017). [《控制波动率的投资组合》（Volatility-Managed Portfolios）](https://doi.org/10.1111/jofi.12513). *The Journal of Finance*.
- **Andrew Ang and Allan Timmermann** (2011). [《市场状态转换与金融市场》（Regime Changes and Financial Markets）](https://doi.org/10.2139/ssrn.1919497).
- **Andrew Ang and Geert Bekaert** (2002). [《状态转换下的国际资产配置》（International Asset Allocation With Regime Shifts）](https://doi.org/10.1093/rfs/15.4.1137). *Review of Financial Studies*.
- **A. Sinem Uysal and John M. Mulvey** (2021). [《状态切换型风险平价投资组合中的机器学习方法》（A Machine Learning Approach in Regime-Switching Risk Parity Portfolios）](https://doi.org/10.3905/jfds.2021.1.057). *The Journal of Financial Data Science*.
- **Blanka Horvath et al.** (2021). [《利用 Wasserstein 距离对市场状态聚类》（Clustering Market Regimes Using the Wasserstein Distance）](https://doi.org/10.2139/ssrn.3947905).
- **Daniel B. Nelson** (1991). [《资产收益中的条件异方差：一种新方法》（Conditional Heteroskedasticity in Asset Returns: A New Approach）](https://doi.org/10.2307/2938260). *Econometrica*.
- **David A. Dickey and Wayne A. Fuller** (1979). [《具有单位根的自回归时间序列估计量的分布》（Distribution of the Estimators for Autoregressive Time Series with a Unit Root）](https://doi.org/10.1080/01621459.1979.10482531). *Journal of the American Statistical Association*.
- **Dennis Yang and Qiang Zhang** (2000). [《基于最高价、最低价、开盘价和收盘价的不依赖漂移项的波动率估计》（Drift‐Independent Volatility Estimation Based on High, Low, Open, and Close Prices）](https://doi.org/10.1086/209650). *The Journal of Business*.
- **Eric Zivot and Donald W. K. Andrews** (1992). [《关于市场大崩盘、石油价格冲击与单位根假说的进一步证据》（Further Evidence on the Great Crash, the Oil-Price Shock, and the Unit-Root Hypothesis）](https://doi.org/10.2307/1391541). *Journal of Business & Economic Statistics*.
- **Fulvio Corsi** (2009). [《已实现波动率的一种简易近似长记忆模型》（A Simple Approximate Long-Memory Model of Realized Volatility）](https://doi.org/10.1093/jjfinec/nbp001). *Journal of Financial Econometrics*.
- **Ilya Chevyrev et al.** (2026). [《机器学习中的路径签名方法入门》（A Primer on the Signature Method in Machine Learning）](https://doi.org/10.1007/978-3-031-97239-3_1). *Springer Nature Switzerland*.
- **James D. Hamilton** (1989). [《分析非平稳时间序列与经济周期的一种新方法》（A New Approach to the Economic Analysis of Nonstationary Time Series and the Business Cycle）](https://doi.org/10.2307/1912559). *Econometrica*.
- **Jim Gatheral et al.** (2014). [《波动率是粗糙的》（Volatility is rough）](https://doi.org/10.48550/arXiv.1410.3394).
- **Jushan Bai and Pierre Perron** (1998). [《具有多个结构变化的线性模型的估计与检验》（Estimating and Testing Linear Models with Multiple Structural Changes）](https://doi.org/10.2307/2998540). *Econometrica*.
- **Lawrence R. Glosten et al.** (1993). [《股票名义超额收益的期望值与波动率之间的关系》（On the Relation between the Expected Value and the Volatility of the Nominal Excess Return on Stocks）](https://EconPapers.repec.org/RePEc:bla:jfinan:v:48:y:1993:i:5:p:1779-1801). *Journal of Finance*.
- **Marcos Lopez de Prado** (2018). 《金融机器学习进阶》（Advances in Financial Machine Learning）. *John Wiley & Sons*.
- **Mark B. Garman and Michael J. Klass** (1980). [《论根据历史数据估计证券价格波动率》（On the Estimation of Security Price Volatilities from Historical Data）](https://www.jstor.org/stable/2352358). *The Journal of Business*.
- **Matthew D. Hoffman and Andrew Gelman** (2011). [《无掉头采样器：在哈密顿蒙特卡洛中自适应设定路径长度》（The No-U-Turn Sampler: Adaptively Setting Path Lengths in Hamiltonian Monte Carlo）](http://arxiv.org/abs/1111.4246). *arXiv:1111.4246 [cs, stat]*.
- **Michael Betancourt** (2018). [《哈密顿蒙特卡洛的概念导论》（A Conceptual Introduction to Hamiltonian Monte Carlo）](http://arxiv.org/abs/1701.02434). *arXiv:1701.02434 [stat]*.
- **Michael Parkinson** (1980). [《估计收益率方差的极值方法》（The Extreme Value Method for Estimating the Variance of the Rate of Return）](https://doi.org/10.1086/296071). *The Journal of Business*.
- **R. E. Kalman** (1960). [《线性滤波与预测问题的一种新方法》（A New Approach to Linear Filtering and Prediction Problems）](https://doi.org/10.1115/1.3662552). *Journal of Basic Engineering*.
- **Robert F. Engle** (1983). [《用 ARCH 模型估计美国通货膨胀的方差》（Estimates of the Variance of U. S. Inflation Based upon the ARCH Model）](https://doi.org/10.2307/1992480). *Journal of Money, Credit and Banking*.
- **Robert F. Engle and C. W. J. Granger** (1987). [《协整与误差修正：表示、估计和检验》（Co-Integration and Error Correction: Representation, Estimation, and Testing）](https://doi.org/10.2307/1913236). *Econometrica*.
- **Rob Hyndman** [《预测：原理与实践》（Forecasting: Principles and Practice）](https://Otexts.com/fpp2/).
- **Sophia Sun and Rose Yu** (2025). [《带变点时间序列预测的保形预测方法》（Conformal Prediction for Time-series Forecasting with Change Points）](https://doi.org/10.48550/arXiv.2509.02844).
- **Søren Johansen and Katarina Juselius** (1990). [《协整的极大似然估计与推断：在货币需求中的应用》（Maximum Likelihood Estimation and Inference on Cointegration — with Applications to the Demand for Money）](https://doi.org/10.1111/j.1468-0084.1990.mp52002003.x). *Oxford Bulletin of Economics and Statistics*.
- **Stephen J Taylor and Neil Shephard** (2005). [《用两个随机过程的乘积建模金融收益：1961–79 年每日糖价研究》（Financial Returns Modelled by the Product of Two Stochastic Processes—A Study of Daily Sugar Prices, 1961–79）](https://doi.org/10.1093/oso/9780199257195.003.0003). *Oxford University Press*.
- **Stephen Marra** (2023). [《时间序列方法：估计波动率》（Time-Series Techniques: Estimating Volatility）](https://doi.org/10.3905/jpm.2023.1.475). *The Journal of Portfolio Management*.
- **Tim Bollerslev** (1986). [《广义自回归条件异方差》（Generalized autoregressive conditional heteroskedasticity）](https://doi.org/10.1016/0304-4076(86)90063-1). *Journal of Econometrics*.
- **Yizhan Shu and John M. Mulvey** (2025). [《利用状态切换信号进行动态因子配置》（Dynamic Factor Allocation Leveraging Regime-Switching Signals）](https://doi.org/10.3905/jpm.2024.1.649). *The Journal of Portfolio Management*.
