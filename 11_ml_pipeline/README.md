<a id="chapter-11-the-ml-pipeline"></a>

# 第 11 章　机器学习流程（Chapter 11: The ML Pipeline）

本章说明为何把重点从传统计量经济学转向预测建模。在交易中，特征往往众多、彼此相关且噪声很大，此时得到稳定的样本外预测，往往比无偏估计参数更重要。当目的是生成信号而非进行系数推断时，这也解释了为何会优先考虑收缩估计，而非普通最小二乘法（OLS）。

<a id="learning-objectives"></a>

## 学习目标

- 根据预测怎样转化为交易决策，在回归和分类之间选择合适的任务表述。
- 只用当时可得的数据进行预处理和标准化，拟合防止信息泄漏的正则化线性模型，包括岭回归、LASSO、弹性网和逻辑回归。
- 用前向滚动验证和时间隔离带调参与评估；必要时加入嵌套交叉验证以降低选择偏差。
- 用基于 SHAP 的诊断解释模型行为，检验特征重要性、经济合理性与重复拟合时的稳定性。
- 构造并评估保形预测区间或预测集合，监测市场非平稳时，哪些情形下的覆盖率出现下降。
- 综合不同案例的证据，判断线性模型何时足以成为强基准，何时线性信号较弱、值得尝试更灵活的模型。

<a id="sections"></a>

## 章节内容

<a id="111-from-inference-to-prediction"></a>

### 11.1 从推断到预测

本节说明为何将重点由传统计量经济学转向预测建模。尤其当特征数量多、相关性高且噪声大时，交易更看重稳定的样本外预测，未必要求参数估计无偏。因此，当目的在于生成信号而非推断系数时，收缩估计比普通 OLS 更值得考虑。

- [`01_ols_inference`](01_ols_inference.ipynb) — 先用第 11 章后续各节相同的 ETF 特征和标签，在 statsmodels 中拟合 OLS，完整演示经典推断的做法，包括系数显著性、高斯–马尔可夫假设诊断与稳健标准误。

<a id="112-regularized-regression"></a>

### 11.2 正则化回归

本章的技术重点是岭回归、LASSO 和弹性网。三者分别体现了对“信号分散在许多特征中，还是集中在少数特征上”的不同假设。本节将这些选择落实到实际部署，包括无泄漏的标准化、超参数调优、嵌套验证、可替代的损失函数和样本加权，并用信息系数（IC）、误差指标及换手率评估。由此，“线性基准”成为一套可以用于交易研究的完整流程。

- [`02_regularization_paths`](02_regularization_paths.ipynb) — 比较 OLS、岭回归（L2）、LASSO（L1）与弹性网对 100 只 ETF 未来 21 日收益的预测。所有模型均采用 setup.yaml 中相同的 8 折前向滚动交叉验证，确保结果可比。
- [`04_nested_cv_hpo`](04_nested_cv_hpo.ipynb) — 系统地选择超参数：先在 alpha 网格上扫描，观察正则化强度的影响，再用 Optuna 比较单层与嵌套交叉验证，量化单层验证把表现高估了多少。

<a id="113-predicting-direction-with-logistic-regression"></a>

### 11.3 用逻辑回归预测方向

将线性基准从预测连续收益扩展到方向预测和其他分类任务。讨论何时分类更自然，如何将概率转换成仓位，以及当输出由收益预测变为概率时，为何需要关注概率校准、类别失衡和换手率。适合的预测任务取决于结果最终怎样转化为交易。

- [`03_logistic_classification`](03_logistic_classification.ipynb) — 沿用 02_regularization_paths 的 ETF 特征和前向验证折，用逻辑回归预测未来 21 日收益上涨还是下跌。多数交易决策最终归结为做多、做空或空仓，因此预测方向往往比预测幅度更容易处理。

<a id="114-interpreting-models-with-shap"></a>

### 11.4 用 SHAP 解释模型

可解释性属于模型验证的一部分。SHAP 将预测追溯到特征，使研究者能够检验模型学到的关系是否符合经济常识、能否跨验证折保持稳定，以及置信度很高却出错的预测是否暴露了特征或模型的问题。用这种方式能更有条理地区分真实信号与看似合理的过拟合。

- [`05_shap_analysis`](05_shap_analysis.ipynb) — 用 SHAP（SHapley Additive exPlanations，沙普利加性解释）解读用第 8 章真实 ETF 特征训练的岭回归模型。对线性模型而言，SHAP 值可精确分解为 $\phi_j = \beta_j \cdot (x_j - \bar{x}_j)$，因此每个特征的贡献都清楚且可核验。

<a id="115-quantifying-predictive-uncertainty"></a>

### 11.5 量化预测不确定性

本节用保形预测估计不确定性，介绍拆分保形预测、自适应保形推断及保形化分位数回归。区间质量直接关系到仓位大小和风险配置。金融数据往往违反可交换性假设，因而需要监测实际覆盖情况，不能全盘接受名义保证。这样才能把一个点预测变成可纳入风险考量的预测。

- [`06_conformal_prediction`](06_conformal_prediction.ipynb) — 演示如何用保形预测生成具有统计覆盖保证的预测区间。经典置信区间通常假设残差服从高斯分布，保形预测在更少的假设（可交换性）下即可给出在有限样本中有效的预测区间。
  
<a id="116-case-study-insights"></a>

### 11.6 案例研究的发现

本节从方法转向实证判断：线性模型在哪些场合有效、在哪些场合仅略有帮助、又在哪些场合基本失效。重点考察对标签的敏感性、预测期限的影响、岭回归的相对优势，以及计入换手后 IC 与净交易价值的差距。这为后续章节设立了必须超越的基准。只有线性基准确实遗漏可利用的价值，增加模型复杂度才有依据。

- [`07_case_study_insights`](07_case_study_insights.ipynb) — 对比全部 9 个案例的线性模型结果，研究在不同资产类别、数据频率及预测期限下，正则化线性模型何时有效、何时失效及其原因。使用 classification_metrics、coefficients 和 model_ic 数据。
- [`08_ml_backtest_intro`](08_ml_backtest_intro.ipynb) — 在 etfs 案例上进行教学回测，以简单动量为基准，对比机器学习生成的信号。IC 为正并不保证组合盈利，换手及交易成本可能抵消预测优势。

<a id="running-the-notebooks"></a>

## 运行 Notebook

```bash
# 从仓库根目录运行
uv run python 11_ml_pipeline/<notebook>.py

# 测试模式：使用 Papermill 缩小数据规模
uv run pytest tests/test_chapter_notebooks.py -v -k "11_ml_pipeline"
```

<!-- primers start -->
<a id="background-primers"></a>

## 预备知识

[ml4trading.io/primer](https://ml4trading.io/primer/) 从基础讲解本章用到的方法。每篇文章都可以独立阅读，注册账户即可免费阅读全文。

**基础**

- [假设检验与 p 值（Hypothesis Testing and P-Values）](https://ml4trading.io/primer/hypothesis-testing-and-p-values/)
- [偏差与方差的权衡（The Bias-Variance Tradeoff）](https://ml4trading.io/primer/the-bias-variance-tradeoff/)
- [时间序列的前向滚动验证（Walk-Forward Validation for Time Series）](https://ml4trading.io/primer/walk-forward-validation-for-time-series/)

**进阶**

- [时间依赖条件下的贝叶斯超参数优化（Bayesian Hyperparameter Optimization Under Temporal Dependence）](https://ml4trading.io/primer/bayesian-hyperparameter-optimization-under-temporal-dependence/)
- [将经典统计检验表述为线性模型（Classical Statistical Tests as Linear Models）](https://ml4trading.io/primer/classical-statistical-tests-as-linear-models/)
- [估计误差与马科维茨诅咒（Estimation Error and the Markowitz Curse）](https://ml4trading.io/primer/estimation-error-and-the-markowitz-curse/)
- [标签重叠：为何有效样本比你以为的更少（Label Overlap: Why Your Sample Is Smaller Than You Think）](https://ml4trading.io/primer/label-overlap-why-your-sample-is-smaller-than-you-think/)
- [损失函数、误差指标及其掩盖的信息（Loss Functions, Error Metrics, and What They Hide）](https://ml4trading.io/primer/loss-functions-error-metrics-and-what-they-hide/)
- [正当评分规则（Proper Scoring Rules）](https://ml4trading.io/primer/proper-scoring-rules/)
- [金融事件预测的正当评分规则（Proper Scoring Rules for Financial Event Forecasts）](https://ml4trading.io/primer/proper-scoring-rules-for-financial-event-forecasts/)
- [正则化的几何意义：岭回归、LASSO 与弹性网如何发挥作用（Regularization Geometry: How Ridge, LASSO, and Elastic Net Actually Work）](https://ml4trading.io/primer/regularization-geometry-how-ridge-lasso-and-elastic-net-actually-work/)
- [调参中的选择偏差：为什么最佳验证分数会误导你（Selection Bias in Model Tuning: Why Your Best Validation Score Lies）](https://ml4trading.io/primer/selection-bias-in-model-tuning-why-your-best-validation-score-lies/)
- [深度时间序列模型的不确定性估计与校准（Uncertainty Estimation and Calibration for Deep Time-Series Models）](https://ml4trading.io/primer/uncertainty-estimation-and-calibration-for-deep-time-series-models/)

**高级**

- [金融中的保形预测：覆盖率、可交换性与漂移（Conformal Prediction in Finance: Coverage, Exchangeability, and Drift）](https://ml4trading.io/primer/conformal-prediction-in-finance-coverage-exchangeability-and-drift/)
- [将不确定性用作特征（Uncertainty as a Feature）](https://ml4trading.io/primer/uncertainty-as-a-feature/)

<!-- primers end -->

<a id="references"></a>

## 参考文献

- **Alexandru Niculescu-Mizil and Rich Caruana** (2005). [Predicting good probabilities with supervised learning](https://doi.org/10.1145/1102351.1102430). *Association for Computing Machinery*.（使用监督学习获得可靠的概率预测）
- **Anastasios N. Angelopoulos and Stephen Bates** ( 2022). [A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification](http://arxiv.org/abs/2107.07511).（保形预测与无分布假设不确定性量化入门）
- **Gavin C Cawley and Nicola L C Talbot** (2010). On Over-ﬁtting in Model Selection and Subsequent Selection Bias in Performance Evaluation.（模型选择中的过拟合及随之而来的评估选择偏差）
- **Harold William Kuhn et al.** (1953). [17. A Value for n-Person Games](https://doi.org/10.1515/9781400881970-018). *Princeton University Press*.（第 17 篇：n 人博弈的一个值）
- **Harris Papadopoulos et al.** (2002). [Inductive confidence machines for regression](https://doi.org/10.1007/3-540-36755-1_29). *Springer-Verlag*.（用于回归的归纳置信机）
- **Hui Zou and Trevor Hastie** ( 2005). [Regularization and Variable Selection Via the Elastic Net](https://doi.org/10.1111/j.1467-9868.2005.00503.x). *Journal of the Royal Statistical Society Series B: Statistical Methodology*.（通过弹性网进行正则化与变量选择）
- **I. Elizabeth Kumar et al.** ( 2020). [Problems with Shapley-value-based explanations as feature importance measures](https://doi.org/10.48550/arXiv.2002.11097).（将基于沙普利值的解释用作特征重要性度量存在的问题）
- **Isaac Gibbs and Emmanuel Candès** (2023). [Conformal Inference for Online Prediction with Arbitrary Distribution Shifts](https://doi.org/10.48550/arXiv.2208.08401).（任意分布偏移下在线预测的保形推断）
- **Isaac Gibbs and Emmanuel Candès** (2021). [Adaptive Conformal Inference Under Distribution Shift](https://doi.org/10.48550/arXiv.2106.00170).（分布偏移下的自适应保形推断）
- **James O'Donovan and Gloria Yang Yu** (2024). [A Transaction Cost Perspective on Option Anomalies](https://doi.org/10.2139/ssrn.4806038).（从交易成本视角看期权异象）
- **Jing Lei et al.** (2017). [Distribution-Free Predictive Inference For Regression](https://doi.org/10.48550/arXiv.1604.04173).（回归的无分布假设预测推断）
- **Joseph Simonian** ( 2024). [Using Econometrics vs. Machine Learning: What, When, and How](https://doi.org/10.3905/jpm.2024.1.623). *The Journal of Portfolio Management*.（计量经济学与机器学习：用什么、何时用、怎样用）
- **Kjersti Aas et al.** (2021). [Explaining individual predictions when features are dependent: More accurate approximations to Shapley values](https://doi.org/10.1016/j.artint.2021.103502). *Artificial Intelligence*.（特征相互依赖时解释单次预测：更准确地近似沙普利值）
- **Leo Breiman** (2001). Statistical Modeling: The Two Cultures.（统计建模的两种文化）
- **Peter J. Huber** (1964). [Robust Estimation of a Location Parameter](https://doi.org/10.1214/aoms/1177703732). *The Annals of Mathematical Statistics*.（位置参数的稳健估计）
- [Regression Shrinkage and Selection via the Lasso on JSTOR](https://www.jstor.org/stable/2346178?if_data=e30%3D&seq=1).（通过 Lasso 进行回归收缩与选择（JSTOR））
- **Rina Foygel Barber et al.** ( 2023). [Conformal prediction beyond exchangeability](https://doi.org/10.1214/23-AOS2276). *The Annals of Statistics*.（超越可交换性假设的保形预测）
- **Robert Tibshirani** (1996). [Regression Shrinkage and Selection Via the Lasso](https://doi.org/10.1111/j.2517-6161.1996.tb02080.x). *Journal of the Royal Statistical Society: Series B (Methodological)*.（通过 Lasso 进行回归收缩与选择）
- **Ryan J. Tibshirani et al.** ( 2020). [Conformal Prediction Under Covariate Shift](https://doi.org/10.48550/arXiv.1904.06019).（协变量偏移下的保形预测）
- **Scott M Lundberg et al.** ( 2017). [A Unified Approach to Interpreting Model Predictions](http://papers.nips.cc/paper/7062-a-unified-approach-to-interpreting-model-predictions.pdf). *Curran Associates, Inc.*.（解释模型预测的统一方法）
- **Shihao Gu et al.** (2020). [Empirical Asset Pricing via Machine Learning](https://doi.org/10.1093/rfs/hhaa009). *The Review of Financial Studies*.（基于机器学习的实证资产定价）
- **Sophia Sun and Rose Yu** ( 2025). [Conformal Prediction for Time-series Forecasting with Change Points](https://doi.org/10.48550/arXiv.2509.02844).（存在变点时的时间序列保形预测）
- **Sophia Sun and Rose Yu** (2024). [Copula Conformal Prediction for Multi-step Time Series Forecasting](https://doi.org/10.48550/arXiv.2212.03281).（用于多步时间序列预测的 Copula 保形预测）
- **Takuya Akiba et al.** (2019). [Optuna: A Next-generation Hyperparameter Optimization Framework](https://doi.org/10.48550/arXiv.1907.10902).（Optuna：下一代超参数优化框架）
- **Trevor Hastie et al.** (2009). [The Elements of Statistical Learning: Data Mining, Inference, and Prediction, Second Edition](https://doi.org/10.1007/978-0-387-84858-7). *Springer-Verlag*.（统计学习基础：数据挖掘、推断与预测（第二版））
- **Yaniv Romano et al.** (2019). [Conformalized Quantile Regression](https://doi.org/10.48550/arXiv.1905.03222).（保形化分位数回归）
