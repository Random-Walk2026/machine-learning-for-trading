<a id="the-run-log"></a>

# 实验运行日志

案例研究中每一次模型训练、每一组预测、每一个因果效应估计和每一次回测，都会记入该案例自己的**运行日志**。这是一份完全确定性的实验档案。每条记录都用完整配置的哈希值寻址。记录指向的每项产物都可以凭这份配置复现。每项结果都有来历，查询已有结果也不必从头重跑整套流程。

运行日志位于 `case_studies/{case_study}/run_log/`，由三部分组成。

1. 一个 SQLite 索引（`registry.db`），登记每一次运行。
2. 一组文件系统子目录，存放各次运行产生的文件（`training/`、`predictions/`、`backtest/`）。
3. 一套统一的标识机制，通过三层 SHA-256 哈希，把索引中的记录与产物联系起来，也建立各记录之间的关联。

第 6 章解释了为什么规范的交易研究需要以运行日志为核心。没有实验档案，就无法审计滚动前推验证的结果，无法在同等条件下比较不同超参数搜索的结果，也无法从模型规格一路追溯到投资组合的损益。本篇说明九个案例研究如何落实这套做法。

<a id="whats-in-this-document"></a>

## 本文内容

- 从案例研究的定义逐层细化到一组具体的超参数，以及如何根据这些配置生成哈希。
- 哪些信息参与标识的计算、哪些被有意排除，以及重跑笔记本或更改配置时会发生什么。
- 三层实体模型（训练运行 → 预测集 → 回测运行），以及单独记录因果估计的附表。
- `run_log/`下的文件目录结构。
- 读者会直接查询的八张表的 SQL 结构。
- 如何在笔记本里查询运行日志。
- 模型笔记本如何向运行日志写入记录，以及如何在它的副本里运行自己的配置。
- 如何通过发布附件分发预先计算好的运行日志，使读者可以直接做下游分析，省去重新训练的时间。

<a id="configuration-flow"></a>

## 配置如何逐层传递

配置从范围最广的案例研究逐层细化，最终确定一个使用特定超参数训练的模型。

```
config/setup.yaml                       Case study: universe, cadence, costs,
                                        labels, evaluation
    │
    ▼
config/training/{label}.yaml            Training menu: which model configs
                                        to train for this label
    │
    ▼
case_studies/config/{model_type}/...    Preset YAMLs: hyperparameters for
                                        each named config
    │
    ▼
request.resolve()                       Resolver: binds the preset to the label
                                        and feature files on disk, the fold
                                        dates, and the rows the fit must predict
    │
    ▼
SHA-256(canonical_json(identity))[:12]  Content-addressed hash → registry row
```

<!-- ml4t-zh-fence:309fdaf20c88704c -->
**围栏内容（中文对照）**

```text
config/setup.yaml                       案例设置：资产范围、决策频率、交易成本，
                                        以及标签和评估方式
    │
    ▼
config/training/{label}.yaml            训练菜单：指定哪些模型配置
                                        用于训练这个标签
    │
    ▼
case_studies/config/{model_type}/...    预设 YAML 文件：列明
                                        各个具名配置的超参数
    │
    ▼
request.resolve()                       解析器：将预设与实际标签文件、
                                        磁盘上的特征文件、各折日期，
                                        以及本次拟合需要预测的行对应起来
    │
    ▼
SHA-256(canonical_json(identity))[:12]  按内容寻址的哈希值 → 登记表中的记录
```
<!-- /ml4t-zh-fence -->

<a id="layer-1-case-study-setup-configsetupyaml"></a>

### 第 1 层：案例研究设置（`config/setup.yaml`）

每个案例研究用一份`setup.yaml`定义交易问题。资产范围、决策频率、默认执行方式、成本模型、主标签和次要标签、滚动前推验证参数、第 16–19 章的参数搜索网格，以及适用时要估计的因果量，都以这份文件为准。设计上，各笔记本应在运行时读取这些值，避免各自保存副本，但代码并未强制执行这条约定。已知的例外有几处：部分训练阶段用写死的常量覆盖刚加载的预设值；共享的 GBM 运行器在 CPU 上会替换随机种子；在`sp500_options`中，`12_backtest.py`和`13_portfolio_management.py`两个阶段会先按写死的`LIQUID_QUANTILE = 0.20`筛选，然后才应用参数搜索所配置的值。完整清单以及每种情况下究竟哪项设置生效，见[`docs/running-notebooks.md`](../docs/running-notebooks.md)。

```yaml
# case_studies/etfs/config/setup.yaml (excerpt)
strategy_id: etfs
universe:
  assets: [ACWI, AGG, GLD, QQQ, SPY, ...]
  n_assets: 100
decision:
  cadence: monthly_month_end
  snapshot: close
  execution_delay: next_bar_open
execution:
  initial_cash: 100_000
  share_type: integer
  allocator_lookback: 63
costs:
  class: material
  model: per_share_plus_spread
  per_share: 0.0035
  default_half_spread_usd: 0.02
  spread_convention: half_spread
labels:
  primary: fwd_ret_21d
  variants: [fwd_ret_5d]
  rebalance_step:            # one entry per label - required, never inferred
    fwd_ret_21d: 1
    fwd_ret_5d: 1
backtest:
  sweep:
    top_k_grid: {fwd_ret_21d: [10, 20], fwd_ret_5d: [10, 20]}
    cost_grid_bps: [0, 1, 2, 3, 5, 7, 10, 15, 20, 30, 50]
    allocators: [{name: score_weighted, method: score_weighted}, ...]
evaluation:
  n_splits: 8
  train_size: 10Y
  val_size: 1Y
causal:
  treatment: skip_recent_6_1
  confounders: [vol_21d, vol_126d, regime, yield_curve_slope]
```

<!-- ml4t-zh-fence:6e7060e12abf131d -->
**代码注释（中文对照）**

- 第 1 行：case_studies/etfs/config/setup.yaml 节选
- 第 23 行：每个标签须显式列出一项，系统不会自动推断
<!-- /ml4t-zh-fence -->

`costs`配置块的结构因市场而异。ETF 和纳斯达克分钟行情使用按股收费并计入买卖价差的模型；期货按合约收取佣金，并以最小价格变动单位表示价差；加密资产区分挂单和吃单费率；股票面板则给出每条交易腿的基点成本区间。具体字段应以对应案例自身的配置文件为准。

<a id="layer-2-training-menus-configtraininglabelyaml"></a>

### 第 2 层：训练菜单（`config/training/{label}.yaml`）

每个标签对应一份 YAML 文件，按模型族列出要训练的具名配置。要在一次参数搜索中加入或移除模型，就从这里改起。

```yaml
# case_studies/etfs/config/training/fwd_ret_21d.yaml
linear:
  - ols
  - ridge_a0.001
  - ridge_a0.01
  # ...
gbm:
  - default_mse
  - default_mae
  - leaves_7_mse
  # ...
deep_learning:
  - nlinear
  - lstm_h64
tabular_dl:
  - tabm_s
  - tabm_m
  - tabm_l
latent_factors:
  - pca
  - ipca
  - cae
  - sdf
  - sae
causal_dml:
  - dml
```

每个条目都是一个**配置名称**，它对应共享预设目录中的一份 YAML 文件。

<a id="layer-3-preset-yamls-case_studiesconfigmodel_type"></a>

### 第 3 层：预设 YAML 文件（`case_studies/config/{model_type}/`）

每份预设 YAML 文件保存一个具名配置的超参数。共享目录按模型类型组织，因此，只要在训练菜单里列出了同一份`ridge_a0.1`预设，不同案例就能复用它。

```
case_studies/config/
├── ols/ols.yaml
├── ridge/ridge_a0.001.yaml      # 12 ridge alpha values
├── ridge/ridge_a0.01.yaml
├── lasso/lasso_a0.01.yaml
├── elastic_net/enet_a0.01.yaml
├── logistic/logistic_l2_C1.0.yaml
├── lgb/default_huber.yaml       # 15 LightGBM configs
├── lgb/leaves_15_huber.yaml
├── lstm/lstm_h64.yaml
├── tcn/tcn.yaml
├── tsmixer/tsmixer.yaml
├── nlinear/nlinear.yaml
├── tabm/tabm_s.yaml             # TabM small / medium / large
├── pca/pca.yaml
├── ipca/ipca.yaml
├── cae/cae.yaml
├── sae/sae.yaml
├── sdf/sdf.yaml
└── dml/dml.yaml
```

<!-- ml4t-zh-fence:aa2dc069ab467862 -->
**围栏内容（中文对照）**

```text
case_studies/config/
├── ols/ols.yaml
├── ridge/ridge_a0.001.yaml      # 岭回归的 12 个 alpha 值
├── ridge/ridge_a0.01.yaml
├── lasso/lasso_a0.01.yaml
├── elastic_net/enet_a0.01.yaml
├── logistic/logistic_l2_C1.0.yaml
├── lgb/default_huber.yaml       # 15 组 LightGBM 配置
├── lgb/leaves_15_huber.yaml
├── lstm/lstm_h64.yaml
├── tcn/tcn.yaml
├── tsmixer/tsmixer.yaml
├── nlinear/nlinear.yaml
├── tabm/tabm_s.yaml             # TabM 的小型、中型和大型配置
├── pca/pca.yaml
├── ipca/ipca.yaml
├── cae/cae.yaml
├── sae/sae.yaml
├── sdf/sdf.yaml
└── dml/dml.yaml
```
<!-- /ml4t-zh-fence -->

预设只保存超参数。`family`和`library`等元数据在加载时根据目录名推导。

```yaml
# case_studies/config/lgb/leaves_15_huber.yaml
checkpoint_interval: 50
max_iterations: 500
params:
  bagging_fraction: 0.8
  bagging_freq: 1
  feature_fraction: 0.7
  lambda_l1: 0.5
  lambda_l2: 5.0
  learning_rate: 0.05
  min_child_samples: 50
  num_leaves: 15
  objective: huber
  seed: 42
```

<a id="resolving-the-three-layers"></a>

### 如何解析三层配置

这三层配置描述了要做什么计算，但仍缺少实际执行所需的信息。例如，`ridge_a1.0`指定了估计器和惩罚项，却没有指明当前有哪些特征列、滚动前推验证的各折如何划分，或哪些证券与日期组合同时具有特征记录和标签。**解析**请求，就是把这些信息逐一确定下来。

```python
from case_studies.research import load_model_configs, model_requests, open_study

study = open_study("etfs")
configs = load_model_configs(study, "linear", labels=["fwd_ret_21d"])
requests = model_requests(study, configs)
resolved = tuple(request.resolve() for request in requests)
```

`load_model_configs`遍历菜单，加载每份预设，以 Polars 数据框返回配置中列出的全部模型。`model_requests`将每一行转成一个请求。`resolve()`读取标签与特征文件，依据案例的滚动前推验证参数计算各折边界，确定本次拟合应对哪些行生成预测，再把依赖数据的超参数换算为实际值。例如，若惩罚系数写为某个折内统计量的一定比例，解析时就会算出每一折实际使用的数值。得到的**已解析规格**独立、完整地描述了一次计算，所需信息都已就位。

解析只需读取输入，耗时数秒。这个过程无需拟合模型或写入文件，因此笔记本可以先解析整个候选集合，在正式运行前向读者展示每个成员将执行的计算。

<a id="identity"></a>

## 运行标识

将已解析规格序列化为规范 JSON，再取哈希值，就得到了本次运行的标识。`canonical_json`会将键排序并去除多余的空白。因此，两份规格只要描述同一次计算，无论通过何种方式构造，得到的哈希都相同。

<a id="what-the-identity-is-computed-from"></a>

### 哪些内容参与标识计算

凡是可能改变计算结果的因素，都要纳入标识。

| 纳入标识的内容 | 原因 |
|---|---|
| 标签名和标签文件的内容摘要 | 即便证券相同，重新定义标签也会改变模型的拟合目标 |
| 特征文件的摘要以及完整、准确的特征列清单 | 新增、删除或重新构造一个特征，都会改变设计矩阵 |
| 任务类型；对于分类任务，还包括类别的取值 | 相同的特征与标签，既可以按回归问题拟合，也可以按分类问题拟合 |
| 每一折训练集和验证集的起止日期 | 使用不同的时间窗口，就是两个不同的实验 |
| 每一折的估计器类及其构造参数 | 依赖数据的惩罚系数在不同折上会解析成不同的数值，每个值都要记录 |
| 预处理所用的缺失值填补器、缩放器及其设置 | 用中位数和用均值填补缺失值，会产生不同的拟合结果 |
| 检查点的设置 | GBM 每训练 50 棵树便登记一次预测，得到的结果集合与只登记最后一次预测不同 |
| 必须生成预测的全部行（证券、时间戳、折编号）的摘要，以及行数和折数 | 这份清单规定哪些观测符合预测条件，使覆盖范围在确定运行标识时就被固定下来 |
| 随机种子 | 两个不同的种子对应两次不同的实验 |
| 各模型族运行器所执行的计算，以及调用的数值库版本；线性模型和 GBM 使用声明的版本号，其余四类使用源文件的内容摘要 | 拟合代码或数值库的版本会改变结果 |
| 运行属于正式运行还是预览运行，以及预览中应用的每一项缩减 | 只用五分之一的证券运行，得到的结果与使用全部证券不同 |

<a id="what-it-deliberately-leaves-out"></a>

### 哪些信息有意排除在标识之外

是哪个笔记本发起了运行、当时仓库对应哪次 Git 提交、记录何时写入、拟合花了多长时间，这些信息都会作为来源信息随记录保存，在登记表中可见，但不参与哈希计算。如果两次运行仅在这些方面有差异，运行日志就应将它们视为同一个结果。否则，每次从新提交重跑笔记本，都会积累一份重复记录。

<a id="what-follows-from-it"></a>

### 这套标识机制意味着什么

**重新运行笔记本的成本很低。** 运行器会根据输入重新推导每个标识。登记表中已有相应记录时，运行器直接返回保存的结果，省去再次拟合。中断的参数搜索可以从中断处恢复，中断造成的损失仅限于当时正在处理的那一组配置。配置内部也能续跑：如果一次拟合在完成第 0 至第 4 折后失败，恢复时会复用这五折，只拟合其余各折。

**更改配置会追加一个结果，原有结果仍然保留。** 编辑预设、添加特征或移动分折边界，都会让受影响的运行解析出新标识，并登记为新行。旧记录留在原处，仍然完整可查，因此新实验的结果会与已发布的结果并存。

**每个模型族都声明哪些实现版本参与自身的标识计算。** 参与计算的有 `LINEAR_RUNNER_VERSION`、`GBM_RUNNER_VERSION`、共享分折准备流程的 `FOLD_PREPARATION_VERSION`，以及标识各折数据类型转换的 `PREPROCESSING_ID` / `GBM_PREPROCESSING_ID`。修改注释、调整日志文字，或在重构中移动代码而保持计算结果不变，都不会使已登记的结果失效。只有递增相关版本号，才会触发该模型族重新拟合。是否递增版本号决定了是否重算。只要改动会改变数值结果，就必须递增版本号，否则缓存就会把旧结果当作新结果返回。`tests/test_linear_identity.py`、`tests/test_gbm_identity.py` 和 `tests/test_folds.py` 负责核验这项约定。每项测试都为相应版本所描述的数值结果设定了预期值。如果结果发生变化而版本号未递增，测试就会失败。

表格深度学习、序列模型、潜在因子和因果推断采用以下版本声明，每项声明都有各自的适用范围。

| 模型族 | 用于标识实现的信息 |
|---|---|
| 表格深度学习 | `case_studies/utils/tabular_dl.py` 中的运行器版本和持久化状态版本 |
| 序列模型 | `case_studies/utils/deep_learning.py` 中的运行器、数据准备、状态、后端和架构版本 |
| 潜在因子 | `case_studies/utils/latent_factors/adapter.py` 中的共享适配器版本和各模型版本 |
| 因果推断 | `case_studies/utils/causal.py` 中的运行器版本 |

只需递增计算发生变化的那项声明。例如，只涉及 TCN 的改动只需递增 TCN 架构版本，LSTM 的既有结果依然有效。`tests/test_model_source_identity_versions.py` 固定了各项声明的适用范围，并验证更改声明会改变训练标识。模型适配器测试则覆盖那些会影响结果的具体行为。

训练运行下游的两种标识都由训练标识派生。下一节列出它们的确切组成。

<a id="the-three-level-entity-model"></a>

## 三层实体模型

每一次监督模型运行都经过以下三个层级，每一层都用一个 12 个字符的 SHA-256 哈希值标识。

```
training_run ─────► prediction_set ─────► backtest_run
   spec                predictions          daily_returns
```

| 层级 | 计算标识所用的输入 | 关键产物 |
|---|---|---|
| `training_run` | `canonical_json(spec)` | `training/{hash}/spec.json` |
| `prediction_set` | `training_hash + checkpoint + split` | `predictions/{hash}/predictions.parquet` |
| `backtest_run` | `prediction_hash + canonical_json(strategy_spec)` | `backtest/{hash}/...` |

训练与预测之间是**一对多**的关系。同一次训练运行可以产生多组预测，每一种`(checkpoint, split)`组合各对应一组。

- **不同的数据划分**：同一个训练好的模型既用于滚动前推验证区间的评分，也用于在尾部留出样本上评分。
- **不同的检查点**：GBM 和深度学习模型会在多个中间状态登记预测，例如每 50 棵树或每 5 个训练轮次登记一次。这样，一次拟合就能得到一条学习曲线。
- **不同的重算轮次**：对同一模型的预测重新进行评估（例如加入一种新指标），无需重新训练。

预测与回测之间同样是一对多的关系。同一组滚动前推预测可以用于多个策略变体，例如调整排名前 K 的资产选择规则、配置方法、成本设定或风险控制层；每个变体各自产生一次回测运行。

<a id="hash-computation-in-detail"></a>

### 哈希的具体计算方法

```python
training_hash   = SHA256(canonical_json(training_identity))[:12]
prediction_hash = SHA256(canonical_json({
    "training_hash": ..., "split": ..., "checkpoint_kind": ...,
    "checkpoint_value": ..., "identity_version": ...,
}))[:12]
backtest_hash   = SHA256(canonical_json({
    "prediction_hash": ..., "strategy": strategy_spec, "identity_version": ...,
}))[:12]
```

`identity_version`参与每一种哈希的计算。因此，若改变生成标识所依据的内容，标识方案本身也会有新的版本。按早期方案登记的结果依然可读，也可以与当前方案的结果区分开，避免在没有提示的情况下出现标识冲突。

哈希使用 12 个十六进制字符（48 位，约有 2.8 × 10¹⁴ 个可能的值），远多于任一案例实际用到的标识数量。在这个规模下，哈希碰撞在实践中无需担心。

<a id="the-causal-side-table"></a>

## 因果估计附表

双重机器学习（DML）的因果估计采用不同于上述监督学习的流程。每一组`(case_study, label, treatment, confounders)`配置产生一个处理效应估计值；它不产生逐资产预测集，也没有下游回测。此类结果存放于独立的`causal_runs`表，以`causal_hash`为键，其生成方式遵循同一套按内容寻址的规则。

一次因果估计会记录处理效应的估计值、相应的 HAC 标准误与 p 值、用于对照的朴素效应估计（未控制混杂因素）、由此推算的混杂偏差百分比，以及反驳检验的 p 值。第 15 章直接从这张表中读取结果。

<a id="filesystem-layout"></a>

## 文件系统布局

```
case_studies/{case_study}/
├── config/
│   ├── setup.yaml                        Case study definition
│   ├── training/{label}.yaml             Training menu per label
│   └── cv/cv_config.json                 Walk-forward parameters
└── run_log/
    ├── registry.db                       SQLite index
    ├── training/{training_hash}/
    │   ├── spec.json                     Canonical training spec (identity)
    │   └── coefficients.parquet | model.pt | ...   Family-specific weights
    ├── predictions/{prediction_hash}/
    │   └── predictions.parquet           timestamp, symbol, fold, y_true, y_score
    └── backtest/{backtest_hash}/
        ├── spec.json                     Canonical strategy spec
        ├── daily_returns.parquet         Net daily strategy returns (SSOT)
        ├── equity.parquet                Cumulative equity
        ├── weights.parquet               Per-asset weights at each rebalance
        ├── trades.parquet                Trade list
        ├── fills.parquet                 Executed fills with cost attribution
        └── portfolio_state.parquet       Snapshots of position / cash / margin
```

<!-- ml4t-zh-fence:f7d1c22fe9345883 -->
**围栏内容（中文对照）**

```text
case_studies/{case_study}/
├── config/
│   ├── setup.yaml                        案例研究的定义
│   ├── training/{label}.yaml             各标签对应的训练菜单
│   └── cv/cv_config.json                 滚动前推验证参数
└── run_log/
    ├── registry.db                       SQLite 索引
    ├── training/{training_hash}/
    │   ├── spec.json                     用于计算标识的规范训练规格
    │   └── coefficients.parquet | model.pt | ...   各模型族专用的权重
    ├── predictions/{prediction_hash}/
    │   └── predictions.parquet           timestamp、symbol、fold、y_true、y_score 分别表示时间戳、证券代码、折编号、实测标签和预测分数
    └── backtest/{backtest_hash}/
        ├── spec.json                     规范化的策略规格
        ├── daily_returns.parquet         策略的每日净收益率，是计算绩效的唯一权威来源
        ├── equity.parquet                累计净值
        ├── weights.parquet               每次再平衡时各资产所占的权重
        ├── trades.parquet                交易清单
        ├── fills.parquet                 已执行的成交明细及成本归因
        └── portfolio_state.parquet       持仓、现金和保证金快照
```
<!-- /ml4t-zh-fence -->

`registry.db`是目录索引。`training/`、`predictions/`和`backtest/`子目录存放每次运行产生的较大文件。目录索引很小，每个案例只有几兆字节；产物则较大，涉及大量不同取值的日内或面板数据时，一个案例的产物可达数吉字节。

对读者来说，尤其值得留意以下两种数据的形状。

- `predictions.parquet`采用长格式，每个`(timestamp, symbol,
  fold)`组合占一行。`y_true`列是实际观测到的连续标签，`y_score`列是模型的预测值。第 16 章的`Engine`可以直接使用这种格式驱动回测。
- `daily_returns.parquet`保存正式采用的策略损益记录，每个交易日一行，给出扣除成本后的净收益率。第 16–20 章中的每个夏普比率、回撤和净值曲线，都以这份文件为唯一权威来源。

<a id="database-schema"></a>

## 数据库表结构

以下八张表是读者直接查询的表，覆盖各次运行、产生的预测以及据此计算出的指标。`registry.db`还包含十四张表，接口会代表笔记本维护它们。其中包括正式候选集合、按执行尝试登记且可用于恢复中断拟合的台账、第 16 至 19 章写入的候选集合与决策产物，以及确保只能在留出集上评分一次的锁。九个案例共用同一种表结构，只有一处有意保留的例外，下文会说明。

### `training_runs`

每次监督学习训练各占一行。

| 列 | 类型 | 说明 |
|---|---|---|
| `training_hash` | TEXT | 规格的 12 字符 SHA-256 哈希（主键） |
| `family` | TEXT | `linear`、`gbm`、`tabular_dl`、`deep_learning`、`latent_factors` |
| `label` | TEXT | 目标变量，例如`fwd_ret_21d` |
| `config_name` | TEXT | 预设名称，例如`leaves_15_huber` |
| `spec_json` | TEXT | 以规范 JSON 表示的完整规格 |
| `created_at` | TEXT | 登记时间（ISO 8601 格式的 UTC 时间戳） |
| `git_commit` | TEXT | 生成这条记录的代码所对应的 Git 提交短哈希 |
| `entry_point` | TEXT | 发起本次运行的笔记本 |
| `started_at` | TEXT | 训练开始时间（ISO 8601 格式的 UTC 时间戳） |
| `elapsed_s` | REAL | 训练的实际耗时，单位为秒 |

### `prediction_sets`

一次训练运行所生成的每组预测各占一行。

| 列 | 类型 | 说明 |
|---|---|---|
| `prediction_hash` | TEXT | 12 字符的 SHA-256 哈希（主键） |
| `training_hash` | TEXT | 指向`training_runs`的外键 |
| `checkpoint_value` | INTEGER | 树的数量或训练轮数；`final`取 NULL |
| `checkpoint_kind` | TEXT | `tree_limit`、`epoch`或`final` |
| `split` | TEXT | `validation`或`holdout` |
| `created_at` | TEXT | ISO 8601 格式的 UTC 时间戳 |

### `prediction_metrics`

这张表汇总滚动前推验证各折的主要指标，每组预测占一行。

| 列 | 类型 | 说明 |
|---|---|---|
| `prediction_hash` | TEXT | 主键，同时也是指向`prediction_sets`的外键 |
| `computed_at` | TEXT | ISO 8601 格式的 UTC 时间戳 |
| `ic_mean` | REAL | 在能计算 IC 的各折上，对截面 Spearman 信息系数（IC）取均值 |
| `ic_std` | REAL | 各折 IC 的标准差；能计算 IC 的折少于两个时取 0.0 |
| `ic_t` | REAL | 用于诊断的折级 t 统计量，计算式为`ic_mean / (ic_std / √n_folds_ic)`。**无定义时为 NULL**：例如能计算 IC 的折不足两个，或这些折的 IC 没有离散度。做统计推断应查阅`ic_t_hac`，它是根据每日 IC 序列计算的 HAC t 统计量，并附有`ic_ci_lo` / `ic_ci_hi` |
| `n_folds` | REAL | 预测集包含的折数 |
| `n_folds_ic` | REAL | 其中能计算出 IC 的折数。小于`n_folds`说明覆盖不完整：某些折的预测分数为常数，无法计入任何 IC 统计量 |
| `ic_n_days` | REAL | 能计算截面 IC 的验证**日期**数，即按日衡量的覆盖范围。如果低于候选集合中的最大值，该行的`ic_mean`就只在较少且由其自身筛选出来的日期上取平均，不能和全覆盖的结果直接比较。至少有三个日期能计算 IC 时，本列会与每日 IC 的不确定性指标（`ic_se_hac`、`ic_ci_lo`、`ic_ci_hi`、`ic_t_hac`）一并写入 |
| `pct_positive` | REAL | 在能计算 IC 的折中，IC > 0 的折所占的比例 |
| `task_type` | TEXT | `'regression'`或`'classification'` |
| `accuracy` | REAL | 分类：按指定阈值计算的准确率（回归任务取 NULL） |
| `balanced_accuracy` | REAL | 分类：平衡准确率 |
| `auc_roc` | REAL | 分类：ROC 曲线下面积（ROC AUC） |
| `auc_pr` | REAL | 分类：精确率–召回率曲线下面积 |
| `log_loss` | REAL | 分类：对数损失（分数并非概率时取 NULL） |
| `brier_score` | REAL | 分类：Brier 分数（分数并非概率时取 NULL） |

IC 始终相对于连续收益率计算。即便是分类预测集，`predictions.parquet`中的`y_true`也始终是连续标签。因此，同一预测期限上训练的回归模型与分类模型，其 IC 可以直接比较。AUC、对数损失及各类准确率则使用训练时的二分类或三分类标签计算。

### `fold_metrics`

这张表给出`prediction_metrics`按折拆分的明细。

| 列 | 类型 | 说明 |
|---|---|---|
| `prediction_hash` | TEXT | 指向`prediction_sets`的外键 |
| `fold_id` | INTEGER | 折编号（从 0 开始） |
| `computed_at` | TEXT | ISO 8601 格式的 UTC 时间戳 |
| `ic` | REAL | 该折的截面 Spearman IC |
| `ic_std` | REAL | 该折内各再平衡日期的 IC 离散度 |
| `n_entities` | REAL | 该折中不同实体（证券代码）的数量 |
| `rmse`、`mae` | REAL | 回归指标 |
| `accuracy`、`balanced_accuracy`、`auc_roc`、`auc_pr`、`log_loss`、`brier_score` | REAL | 分类指标 |
| `auc_class_-1`、`auc_class_0`、`auc_class_1` | REAL | 三分类方向标签按“一类对其余类”计算的 AUC |

主键为`(prediction_hash, fold_id)`。

### `causal_runs`

每个因果效应估计值占一行。

| 列 | 类型 | 说明 |
|---|---|---|
| `causal_hash` | TEXT | 12 字符的 SHA-256 哈希（主键） |
| `label` | TEXT | 目标变量 |
| `treatment` | TEXT | 处理变量名称 |
| `confounders_json` | TEXT | 混杂变量的 JSON 列表，已排序 |
| `embargo` | INTEGER | 训练与评估之间的隔离期数 |
| `n_folds`、`n_obs` | INTEGER | 交叉拟合的折数、观测总数 |
| `dml_effect` | REAL | 估计的处理效应（DML） |
| `dml_se_hac` | REAL | DML 估计值的 HAC 标准误 |
| `p_value_hac` | REAL | HAC p 值 |
| `naive_effect` | REAL | 不含控制变量的回归所估计的效应 |
| `confounding_bias_pct` | REAL | 推算的混杂偏差，以其占朴素估计值的百分比表示 |
| `refutation_p` | REAL | 反驳检验的 p 值 |
| `spec_json` | TEXT | 以规范 JSON 表示的因果估计规格 |
| `notebook` | TEXT | 发起本次运行的笔记本 |
| `started_at` | TEXT | 估计开始时间（ISO 8601 格式的 UTC 时间戳） |
| `elapsed_s` | REAL | 估计的实际耗时，单位为秒 |
| `git_commit` | TEXT | Git 提交短哈希 |
| `created_at` | TEXT | 登记时间（ISO 8601 格式的 UTC 时间戳） |

### `backtest_runs`

每个`(prediction_set, strategy_spec)`组合占一行。

| 列 | 类型 | 说明 |
|---|---|---|
| `backtest_hash` | TEXT | 12 字符的 SHA-256 哈希（主键） |
| `prediction_hash` | TEXT | 指向`prediction_sets`的外键 |
| `spec_json` | TEXT | 以规范 JSON 表示的策略规格 |
| `stage` | TEXT | `signal`、`allocation`、`cost_sensitivity`或`risk_overlay` |
| `created_at` | TEXT | ISO 8601 格式的 UTC 时间戳 |
| `git_commit` | TEXT | Git 提交短哈希 |
| `started_at` | TEXT | 回测开始时间（ISO 8601 格式的 UTC 时间戳） |
| `elapsed_s` | REAL | 回测的实际耗时，单位为秒 |

`stage`列标明产生这次回测的是书中的哪一章。

- `signal`——第 16 章：根据预测信号选取排名前 K 的资产，等权配置。
- `allocation`——第 17 章：在信号上叠加投资组合构建方法（均值–方差、层次风险平价、波动率倒数加权、强化学习）。
- `cost_sensitivity`——第 18 章：在一组成本参数构成的网格上分别回测，以描绘成本前沿。
- `risk_overlay`——第 19 章：使用波动率目标、回撤控制或其他风险管理措施的回测。

<a id="backtest_metrics-and-backtest_fold_metrics"></a>

### `backtest_metrics`与`backtest_fold_metrics`

这两张表记录标准回测绩效指标，分别汇总全样本结果（`backtest_metrics`）和滚动前推验证的逐折结果（`backtest_fold_metrics`）。

`sharpe`、`sortino`、`total_return`、`max_drawdown`、`cagr`、`volatility`、
`calmar`、`omega`、`stability`、`tail_ratio`、`win_rate`、`kurtosis`、
`skewness`、`var_95`、`cvar_95`、`n_periods`（逐折时为`n_days`）、
`num_trades`、`total_commission`、`total_slippage`、`avg_turnover`。

`sp500_options`案例在`backtest_metrics`里增加了七个用于按批次核算期权持仓的专用列（`mean_daily_return`、`cumulative_entry_cost`、
`cumulative_exit_cost`、`cumulative_hedge_cost`、`avg_cohorts_open`、
`cohort_days_open`、`n_rebalance_dates`）。因为这个案例将卖出的跨式组合持有至到期，不同日期建立的持仓批次会重叠，每一批都需要逐日盯市。

<a id="querying-the-run-log"></a>

## 如何查询运行日志

读取运行日志的标准方式是使用`case_studies.utils.registry`中的 Python API。

```python
from case_studies.utils.registry import (
    load_training_runs,
    load_prediction_sets,
    load_prediction_metrics,
    read_training_spec,
    read_predictions,
    read_backtest_returns,
)

# All GBM training runs for ETFs
runs = load_training_runs("etfs", family="gbm")

# Headline metrics for one prediction set
metrics = load_prediction_metrics("etfs", prediction_hash="3fd4fec94687")

# Fetch the full spec from disk
spec = read_training_spec("etfs", "3040ebdc3ea4")

# Fetch the predictions parquet directly
predictions = read_predictions("etfs", "3fd4fec94687")

# Fetch the daily returns of a backtest
returns = read_backtest_returns("etfs", backtest_hash="9c1f7d40bea2")
```

<!-- ml4t-zh-fence:ebb5874d9ea952e1 -->
**代码注释（中文对照）**

- 第 10 行：ETF 案例的全部 GBM 训练运行
- 第 13 行：一组预测的主要指标
- 第 16 行：从磁盘读取完整规格
- 第 19 行：直接读取保存预测结果的 Parquet 文件
- 第 22 行：取得某次回测的每日收益率
<!-- /ml4t-zh-fence -->

更高层的分析模块封装了常用查询。

```python
from case_studies.utils.analytics import (
    load_model_ic,
    load_classification_metrics,
    load_best_ic_per_family,
)

# Validation IC across all linear/GBM/DL/LF runs for a case study
ic_df = load_model_ic(case_studies=["etfs"], split="validation")

# Just the classification rows
cls_df = load_classification_metrics(case_studies=["etfs"], split="validation")
```

<!-- ml4t-zh-fence:4f9d5ad696d56fcf -->
**代码注释（中文对照）**

- 第 7 行：查询某个案例中所有线性模型、GBM、深度学习和潜在因子运行的验证集 IC
- 第 10 行：仅保留分类任务的记录
<!-- /ml4t-zh-fence -->

<a id="how-a-model-notebook-writes-to-the-run-log"></a>

## 模型笔记本如何写入运行日志

对于要拟合一个已声明候选集合的笔记本，无论使用哪个模型族，都调用相同的五个接口。

```python
from case_studies.research import (
    load_model_configs, model_requests, open_study,
    resolved_model_plan, run_model_population,
)

study = open_study("etfs")                                    # which copy to write to
configs = load_model_configs(study, "linear", labels=["fwd_ret_21d"])
requests = model_requests(study, configs)
resolved = tuple(request.resolve() for request in requests)   # bind to data, folds, rows
resolved_model_plan(resolved)                                 # inspect before running
execution, population = run_model_population(
    study, resolved, population_name="etfs-linear-validation-v1"
)
```

<!-- ml4t-zh-fence:9240abff77f01db5 -->
**代码注释（中文对照）**

- 第 6 行：指定写入哪个副本
- 第 9 行：与实际数据、各折及预测行建立对应关系
- 第 10 行：在运行之前检查解析结果
<!-- /ml4t-zh-fence -->

`run_model_population`依次拟合每个已解析的请求。对于一个请求，它会逐折拟合，拼接各折的预测结果，写入一条`training_runs`记录，将拟合得到的系数或权重存入`training/{hash}/`，再写入一条`prediction_sets`记录和`predictions/{hash}/predictions.parquet`，同时计算写入`prediction_metrics`和`fold_metrics`的指标。这些操作在每组配置完成时就会执行，因此运行即使中断，此前已经完成的结果也能保留下来。

`execution.catalog_rows`将这些登记记录以 Polars 数据框的形式返回，供笔记本展示。`execution.diagnostics`则逐项说明每组配置是本次新拟合的还是直接从登记表中读取的，以及哪些折复用了已有结果。

<a id="populations"></a>

### 候选集合

一个**候选集合**是一份有名称且不可变的预测标识清单。仅凭已解析的规格就能计算出这些标识，因此`run_model_population`会在*第一次拟合之前*写下完整清单，并在拟合结束后核对：清单列出的预测必须一项不差，而且每一项都已完成。

有了这一步，下游比较的对象才明确。第 16 章对已声明的候选集合做回测；登记表中碰巧出现的其他预测不会被纳入。这样就不会在毫无提示的情况下，把只完成一半的参数搜索与完整的搜索放在一起比较。如果某个配置抛出异常，调用也会抛出异常。该集合名下不会发布任何结果，已经完成的配置仍保留登记记录，再次运行时只需拟合缺失项。

一个候选集合名称始终对应同一批成员。如果用已有的名称运行另一组配置，程序会抛出异常，从而保留原名称的含义。

<a id="running-your-own-configurations"></a>

## 如何运行自己的配置

安装好的运行日志是只读的。要追加运行，请写入副本。工作区使用自己的`registry.db`和产物，读取同一批标签与特征，无法改动已发布的副本。

```python
study = open_study("etfs", workspace="~/ml4t-experiments")
```

接下来有四种做法，按改动范围从小到大排列。

1. **只拟合已声明配置中的一部分。** 将`config_names=["ols", "ridge_a1.0"]`传给`load_model_configs`。如果指定的名称未在该标签的训练菜单中声明，程序就会抛出异常，以免悄无声息地将候选集合缩小。
2. **新增配置。** 在`case_studies/config/{model_type}/{name}.yaml`编写保存超参数的预设，并在`case_studies/{case_study}/config/training/{label}.yaml`相应模型族的列表中加入`{name}`。`family`和`library`由所在目录决定，因此放进`config/lgb/`的文件自然就是 LightGBM 配置。
3. **更改已有配置。** 编辑相应的预设。已解析规格随之改变，新结果会以新的哈希值登记，与旧结果并存。
4. **换一个标签拟合。** 每个标签都有自己的训练菜单。如果某个标签没有菜单文件，那它就没有为任何模型族声明候选集合。

请为自己的运行指定单独的`population_name`。所有下游环节都从登记表读取，因此在你的工作区内，这样生成的预测和已发布的预测可以参加同样的筛选与回测。

要先以较低成本试跑一次，可用`execution_tier="preview"`打开案例，并通过`preview_reductions={"max_symbols": 20,
"train_sample_frac": 0.25}`明确哪些设置降低了成本。预览会写入工作区里的`.preview/`，并被排除在正式候选集合之外，避免将缩减规模的运行当成完整结果。

同样的操作也可以从命令行完成，包括如何生成模型阶段所需的`features/`和`labels/`，详见[在保留发布基准的前提下开展实验](../docs/running-notebooks.md#experimenting-without-changing-the-release-baseline)。

<a id="scale"></a>

## 运行日志的规模

九个案例的运行日志合计约有以下记录。

- 880 次训练运行
- 1,070 组预测
- 22 项因果效应估计
- 15,140 次回测运行（覆盖四个阶段）
- 7,400 行按折记录的预测指标
- 110,900 行按折记录的回测指标

每个案例的`registry.db`只有几兆字节。对于包含大量不同证券或时间点的案例（纳斯达克 100 的日内数据、美国股票日频面板），`training/`、`predictions/`和`backtest/`下的磁盘产物合计可达数吉字节；规模较小的案例约为数百兆字节。

<a id="distribution-as-release-artifacts"></a>

## 以发布附件分发

大多数读者无需从头训练每个模型。每个发布包都包含该案例经确认的登记表，以及已登记的全部训练、预测和回测产物。因此，第 11–20 章可以读取同一批已保存的输入，避免将不同批次的登记表混用。

安装仓库后，执行以下命令。

```bash
uv run python scripts/download_artifacts.py
```

下载器会核对归档文件的校验和、每项内部产物的校验和、SQLite 数据库的完整性以及外键，然后才安装`case_studies/{case_study}/run_log/`。安装后的运行日志是只读基准。要添加运行，先创建可写的实验副本。

```bash
uv run python scripts/create_experiment.py \
  --cs etfs \
  --output /tmp/ml4t-etf-experiment
```

只下载单个案例的产物，可执行以下命令。

```bash
uv run python scripts/download_artifacts.py --cs etfs
```

完整的安装与实验步骤见[`docs/running-notebooks.md`](../docs/running-notebooks.md)。
