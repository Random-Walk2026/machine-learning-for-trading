<a id="chapter-12-gradient-boosting-and-advanced-tabular-models"></a>

# 第 12 章　梯度提升与进阶表格模型（Chapter 12: Gradient Boosting and Advanced Tabular Models）

本章从单棵决策树讲到梯度提升机（GBM）。先解释树为什么适合金融数据、随机森林为什么能降低方差却难以解决偏差，再说明提升法怎样通过逐步纠正误差，学到线性模型容易遗漏的非线性关系与阈值效应。

<a id="learning-objectives"></a>

## 学习目标

* 区分提升法与装袋法，说明逐步纠正误差为何让 GBM 适合金融表格数据的预测。
* 根据分类特征结构、计算环境、延迟要求与泄漏风险，在 XGBoost、LightGBM 和 CatBoost 之间做选择。
* 为金融任务选择合适的 GBM 目标与约束，包括逐点回归、排序学习和单调约束。
* 用 Optuna 的剪枝、多目标搜索及考虑时间顺序的验证高效调优 GBM。
* 用 TreeSHAP 分析上线树模型的特征效应、交互作用、不稳定性与漂移。
* 判断与 GBM 相比，何时值得考虑 TabPFN、TabM、TabR 等表格深度学习方法。
* 综合各个案例的证据，判断非线性树模型相对线性基准的收益能否弥补额外复杂度。

<a id="sections"></a>

## 章节内容

<a id="121-from-decision-trees-to-ensembles"></a>

### 12.1 从决策树到集成模型

本节从单棵树过渡到 GBM，解释决策树怎样适应金融数据、随机森林为何主要解决方差而非偏差，以及提升法如何逐次纠正误差，从而学到线性模型容易遗漏的非线性和阈值结构。

- [`01_ensemble_foundations`](01_ensemble_foundations.ipynb) — 在 Chen、Pelger 和 Zhu 的学术公司特征面板上对比随机森林与 XGBoost、LightGBM、CatBoost，量化梯度提升相对装袋法的优势，以及各提升库之间较小的表现差异。_运行时间约 6 分钟。_

<a id="122-gradient-boosting-machines"></a>

### 12.2 梯度提升机

本节是全章的实务重点。它说明几种 GBM 共用的提升框架，以及 GBM 适合金融表格数据的原因，比较 XGBoost、LightGBM 和 CatBoost 在正则化、速度、类别处理、GPU 表现和部署取舍上的差异。进一步讨论何时排序比点预测更重要、何时单调约束有助于提高稳健性，以及为什么只看软件库自带的特征重要性还不够。

- [`02_gbm_comparison`](02_gbm_comparison.ipynb) — 系统评测 GBM：在 ETF 面板上测试 4 个库 × 3 套预设，分别比较 CPU 和 GPU；另有 5M 行（500 万行）规模测试、排序学习与单调约束演示。_运行约 45 分钟，峰值内存约 52 GB，建议使用 GPU。_

<a id="123-deep-learning-alternatives-for-tabular-data"></a>

### 12.3 用于表格数据的深度学习方法

本节介绍新进展，也保留实务视角。对大多数金融表格问题，GBM 仍是常用的起点，但在某些情形下，TabPFN、TabM 和 TabR 等神经网络方法可能值得为之增加复杂度。本节提供按具体条件判断的框架，评估在数据分布随时间变化、生产环境又有约束时，深度表格模型能否带来额外价值。

- [`03_dl_vs_gbm`](03_dl_vs_gbm.ipynb) — 在 ETF 面板上比较 LightGBM、TabM、TabPFN 和一个最小的 torch 多层感知机，考察前向滚动验证的 IC、训练时间与早停行为。建议用 GPU 训练 TabM。

<a id="124-advanced-hyperparameter-tuning-with-optuna"></a>

### 12.4 使用 Optuna 进行进阶超参数调优

本节将调参从临时试错转化为系统的优化问题，说明贝叶斯搜索为何特别适合 GBM、Optuna 的 TPE 与剪枝机制如何减少无效计算，以及多目标调优和考虑时间序列特性的调优为何更符合交易实际。本节还将模型质量与验证设计、计算预算以及调参时始终存在的验证集过拟合风险联系起来。

- [`04_optuna_tuning`](04_optuna_tuning.ipynb) — 在 ETF 数据上演示使用 Optuna 对 LightGBM 进行超参数优化（HPO）的完整流程，包括单折与前向滚动超参数优化的比较、剪枝和 fANOVA 超参数重要性分析。_运行约 11 分钟。_
- [`05_cross_library_hpo`](05_cross_library_hpo.ipynb) — 在 Chen、Pelger 和 Zhu 的公司特征数据上，以相同的搜索预算对 XGBoost、LightGBM 和 CatBoost 进行超参数优化。_运行约 25 分钟，建议使用 GPU。_
- [`06_optuna_multi_asset`](06_optuna_multi_asset.ipynb) — 以 IC 和换手率为两个目标进行超参数优化，用帕累托前沿展示两者的权衡，并考察超参数在 ETF 与 CME 期货之间的跨资产迁移。
- [`07_hpo_comparison`](07_hpo_comparison.ipynb) — 在离散网格和连续搜索空间中，分别以相同预算比较网格搜索与 Optuna TPE。_运行约 15 分钟。_

<a id="125-model-explainability-with-shap"></a>

### 12.5 用 SHAP 解释模型

将可解释性贯穿建模流程。TreeSHAP 使树集成模型的依赖分析、交互发现和漂移监测切实可行；解释自身的不稳定性和“罗生门效应”也提醒读者慎下结论。本节将解释用于特征剪枝、不确定性诊断和生产监测，从静态的特征重要性图进一步走向研究决策。

- [`08_shap_analysis`](08_shap_analysis.ipynb) — 在 ETF 上演示 TreeSHAP 的全局与局部解释，比较 MDI、PFI、SHAP 的共识，分解交互作用，检查前向验证中的漂移，并用 SHAP 筛选特征。
- [`09_xai_limitations`](09_xai_limitations.ipynb) — 演示可解释人工智能（XAI）的不稳定性：预测相近的模型可以给出迥异的 SHAP 解释（罗生门模型集合）；名义上等价的拟合之间，SHAP 也会有系统差异。
- [`10_shap_nlp_sentiment`](10_shap_nlp_sentiment.ipynb) — 对 FinBERT 情绪分类进行词元级 SHAP 归因。建议用 GPU 进行 Transformer 推理。
- [`11_conformal_gbm`](11_conformal_gbm.ipynb) — 为 GBM 回归构建保形预测区间（拆分保形法、QR-conformal、CQR），并检查经验覆盖率。

<a id="126-case-study-insights"></a>

### 12.6 案例研究的发现

本节用本书案例检验 GBM 的实际价值，说明在哪些案例上有帮助、哪里仍由线性模型胜出、哪些损失函数和树规模通常较合适。预测期限和标签设计可能与模型类别同样重要；未经独立留出集确认的验证结果仍然脆弱。非线性模型虽常有帮助，真正的优势却往往取决于模型、标签、期限与评估设计能否相互匹配。

- [`12_case_study_insights`](12_case_study_insights.ipynb) — 汇总 GBM 模型族的跨案例结果：对日度合并 IC 进行 HAC 推断，比较损失、深度及叶数网格，考察各检查点训练轨迹的峰值分布和留出集上的衰减，并对线性模型、GBM 和 TabM 进行三方比较。

<a id="running-the-notebooks"></a>

## 运行 Notebook

```bash
# 从仓库根目录运行
uv run python 12_gradient_boosting/<notebook>.py

# 测试模式：使用 Papermill 缩小数据规模
uv run pytest tests/test_chapter_notebooks.py -v -k "12_gradient_boosting"
```

<!-- primers start -->
<a id="background-primers"></a>

## 预备知识

[ml4trading.io/primer](https://ml4trading.io/primer/) 从基础讲解本章用到的方法。每篇文章都可以独立阅读，注册账户即可免费阅读全文。

**基础**

- [偏差与方差的权衡（The Bias-Variance Tradeoff）](https://ml4trading.io/primer/the-bias-variance-tradeoff/)
- [时间序列的前向滚动验证（Walk-Forward Validation for Time Series）](https://ml4trading.io/primer/walk-forward-validation-for-time-series/)

**进阶**

- [时间依赖条件下的贝叶斯超参数优化（Bayesian Hyperparameter Optimization Under Temporal Dependence）](https://ml4trading.io/primer/bayesian-hyperparameter-optimization-under-temporal-dependence/)
- [金融机器学习中防止信息泄漏的类别编码（Leakage-Safe Categorical Encoding for Financial ML）](https://ml4trading.io/primer/leakage-safe-categorical-encoding-for-financial-ml/)
- [损失函数、误差指标及其掩盖的信息（Loss Functions, Error Metrics, and What They Hide）](https://ml4trading.io/primer/loss-functions-error-metrics-and-what-they-hide/)
- [正则化的几何意义：岭回归、LASSO 与弹性网如何发挥作用（Regularization Geometry: How Ridge, LASSO, and Elastic Net Actually Work）](https://ml4trading.io/primer/regularization-geometry-how-ridge-lasso-and-elastic-net-actually-work/)
- [调参中的选择偏差：为什么最佳验证分数会误导你（Selection Bias in Model Tuning: Why Your Best Validation Score Lies）](https://ml4trading.io/primer/selection-bias-in-model-tuning-why-your-best-validation-score-lies/)

<!-- primers end -->

<a id="references"></a>

## 参考文献

- **David Holzmüller et al.** (2024). [Better by Default: Strong Pre-Tuned MLPs and Boosted Trees on Tabular Data](https://doi.org/10.48550/arXiv.2407.04491).（更强的默认选择：表格数据上经过预调优的多层感知机与提升树）
- **Guolin Ke et al.** (2017). [LightGBM: A Highly Efficient Gradient Boosting Decision Tree](https://papers.nips.cc/paper_files/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html). *Curran Associates, Inc.*.（LightGBM：一种高效的梯度提升决策树）
- **Ivan Rubachev et al.** (2024). [TabReD: Analyzing Pitfalls and Filling the Gaps in Tabular Deep Learning Benchmarks](https://arxiv.org/abs/2406.19380).（TabReD：分析表格深度学习基准测试的陷阱并弥补其空白）
- **James O'Donovan and Gloria Yang Yu** (2024). [A Transaction Cost Perspective on Option Anomalies](https://doi.org/10.2139/ssrn.4806038).（从交易成本视角看期权异象）
- **Jerome H. Friedman** (2001). [Greedy Function Approximation: A Gradient Boosting Machine](https://doi.org/10.1214/aos/1013203451). *The Annals of Statistics*.（贪婪函数逼近：梯度提升机）
- **Leo Breiman** (2001). Statistical Modeling: The Two Cultures.（统计建模的两种文化）
- **Leo Breiman** (2001). [Random Forests](https://doi.org/http://dx.doi.org.prx.library.gatech.edu/10.1023/A:1010933404324). *Machine Learning; Dordrecht*.（随机森林）
- **Liudmila Prokhorenkova et al.** (2019). [CatBoost: unbiased boosting with categorical features](http://arxiv.org/abs/1706.09516). *arXiv:1706.09516 [cs]*.（CatBoost：可处理类别特征的无偏提升法）
- **Léo Grinsztajn et al.** (2025). [Scaling TabPFN: Sketching and Feature Selection for Tabular Prior-Data Fitted Networks](https://arxiv.org/abs/2501.02945).（扩展 TabPFN：表格先验数据拟合网络的草图近似与特征选择）
- **Nick Erickson et al.** (2020). [AutoGluon-Tabular: Robust and Accurate AutoML for Structured Data](https://arxiv.org/abs/2003.06505).（AutoGluon-Tabular：适用于结构化数据的稳健而准确的自动机器学习）
- **Nick Erickson et al.** (2025). [TabArena: A Living Benchmark for Tabular Prediction](https://arxiv.org/abs/2501.02474).（TabArena：持续更新的表格预测基准）
- **Noah Hollmann et al.** (2025). [Accurate Predictions on Small Data with a Tabular Foundation Model](https://doi.org/10.1038/s41586-024-08328-6). *Nature*.（使用表格基础模型在小规模数据上进行准确预测）
- **Scott M Lundberg et al.** (2017). [A Unified Approach to Interpreting Model Predictions](http://papers.nips.cc/paper/7062-a-unified-approach-to-interpreting-model-predictions.pdf). *Curran Associates, Inc.*.（解释模型预测的统一方法）
- **Scott M. Lundberg et al.** (2020). [From Local Explanations to Global Understanding with Explainable AI for Trees](https://doi.org/10.1038/s42256-019-0138-9). *Nature Machine Intelligence*.（利用树模型的可解释 AI 从局部解释走向全局理解）
- **Tianqi Chen and Carlos Guestrin** (2016). [XGBoost: A Scalable Tree Boosting System](https://doi.org/10.1145/2939672.2939785). *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining - KDD '16*.（XGBoost：可扩展的树提升系统）
- **Yury Gorishniy et al.** (2024). [TabR: Tabular Deep Learning Meets Nearest Neighbors](https://arxiv.org/abs/2307.14338).（TabR：结合最近邻方法的表格深度学习）
- **Yury Gorishniy et al.** (2025). [TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling](https://arxiv.org/abs/2410.24210).（TabM：以参数高效的集成推进表格深度学习）
- **Ziyu Ye et al.** (2024). [TALENT: A Tabular Analytics and Learning Toolkit](https://openreview.net/forum?id=VhiUcSmK4a).（TALENT：表格分析与学习工具包）
