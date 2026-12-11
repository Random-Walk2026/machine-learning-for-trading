<a id="chapter-5-strategy-definition---codebase-analysis"></a>

# 第 5 章：策略定义——代码库分析

**生成日期**：2026-01-25
**分析类型**：架构与设计模式深度评审

---

<a id="executive-summary"></a>

## 摘要

第 5 章以一套**成熟且架构良好**的教学代码，说明如何预先写明策略规格。代码采用一致的设计模式，文档详尽，各部分职责划分清楚，整体质量较高。其架构服务于**假设驱动的探索**，与生产交易系统的设计模式有所不同。

**总体质量**：★★★★☆（4/5）——达到出版要求，仍有少量可改进之处。

---

<a id="architecture-overview"></a>

## 架构概览

```
06_strategy_definition/
├── chapter/                    # Book manuscript (section-based workflow)
│   ├── draft.md               # Auto-generated from sections
│   ├── summary.md             # Chapter scope definition
│   ├── bibliography.md        # Academic references
│   └── sections/              # 10 section files (ground truth)
│
├── code/                      # 5 Jupytext notebooks (~4,500 LOC)
│   ├── 01_etf_momentum.py     # ETF correlation, regime, rotation (858 lines)
│   ├── 02_crypto_premium.py   # Funding rate mean reversion (792 lines)
│   ├── 03_algoseek_intraday.py # Microstructure exploration (817 lines)
│   ├── 04_aqr_factor_performance.py # Century of factor evidence (1,395 lines)
│   └── 05_strategy_term_sheet_template.py # Python dataclasses (694 lines)
│
├── term_sheets/               # 8 completed strategy specifications
├── catalog/                   # 5 notebook metadata JSON files
├── figures/                   # Book figures (AI-generated + notebook)
└── reviews/                   # Code review artifacts
```

<!-- ml4t-zh-fence:d67f27bea5ea2a0f -->
**围栏内容（中文对照）**

```text
06_strategy_definition/
├── chapter/                    # 书稿（按小节组织的编写流程）
│   ├── draft.md               # 由各小节自动生成
│   ├── summary.md             # 界定本章范围
│   ├── bibliography.md        # 学术参考文献
│   └── sections/              # 10 份小节文件，是内容的权威来源
│
├── code/                      # 5 本 Jupytext 笔记本（约 4,500 行代码）
│   ├── 01_etf_momentum.py     # ETF 的相关性、市场状态与轮动（858 行）
│   ├── 02_crypto_premium.py   # 资金费率均值回归（792 行）
│   ├── 03_algoseek_intraday.py # 市场微观结构探索（817 行）
│   ├── 04_aqr_factor_performance.py # 一个世纪的因子证据（1,395 行）
│   └── 05_strategy_term_sheet_template.py # Python 数据类（694 行）
│
├── term_sheets/               # 8 份已完成的策略规格说明
├── catalog/                   # 5 份笔记本元数据 JSON 文件
├── figures/                   # 书中插图（由 AI 和笔记本生成）
└── reviews/                   # 代码评审产物
```
<!-- /ml4t-zh-fence -->

<a id="pattern-hypothesis-driven-exploration"></a>

### 假设驱动的探索模式

代码库采用清晰的教学顺序：

```
1. Data Contract (documented assumptions)
      ↓
2. Configuration Dataclass (frozen, versioned)
      ↓
3. Exploratory Analysis (correlation, distribution, regime)
      ↓
4. Event Study (with cooldown, forward returns)
      ↓
5. Key Priors Summary (for Term Sheet)
```

<!-- ml4t-zh-fence:98caf0b52b7d412e -->
**围栏内容（中文对照）**

```text
1. 数据契约（记录假设）
      ↓
2. 配置数据类（冻结并跟踪版本）
      ↓
3. 探索性分析（相关性、分布和市场状态）
      ↓
4. 事件研究（设定冷却期，计算远期收益率）
      ↓
5. 汇总关键先验判断（用于策略规格表）
```
<!-- /ml4t-zh-fence -->

---

<a id="code-quality-assessment"></a>

## 代码质量评估

<a id="strengths"></a>

### 优点

| 方面 | 评分 | 依据 |
|---|---|---|
| **文档** | ★★★★★ | 每本笔记本都说明用途、数据契约、假设与局限。 |
| **类型安全** | ★★★★☆ | 使用冻结的数据类，关键函数带有类型注解。 |
| **Polars 用法** | ★★★★★ | 正确使用惰性 API 和 `.over()` 窗口运算，只在需要对接其他库时使用 pandas。 |
| **时间处理** | ★★★★★ | 按时间匹配数据，处理时区并提供容差参数，避免仅按行偏移。 |
| **历史时点一致性** | ★★★★☆ | 使用滚动 Z 分数，处理宏观数据滞后，并明确提示前视偏差。 |

<a id="patterns-observed"></a>

### 观察到的设计模式

<a id="1-configuration-dataclasses-excellent"></a>

#### 1. 用数据类管理配置（优秀）

```python
@dataclass(frozen=True)
class EtfExplorationConfig:
    """Configuration for ETF momentum exploration (Chapter 2)."""
    start_date_str: str = "2007-01-01"
    trading_days_per_year: int = 252
    momentum_formation_days: int = 126  # 6 months
    skip_month_days: int = 21  # Skip most recent month
    # ... etc
```

<!-- ml4t-zh-fence:6022d96b8e583709 -->
**代码注释（中文对照）**

- 第 6 行：6 个月
- 第 7 行：跳过最近一个月
<!-- /ml4t-zh-fence -->

**好处**：笔记本参数的定义集中于一处，设定后不可修改，并有文档可查。

<a id="2-time-based-forward-returns-production-quality"></a>

#### 2. 按时间计算远期收益率（生产级）

```python
def _compute_forward_returns_hourly(
    df: pl.DataFrame,
    *,
    price_col: str,
    horizons_hours: tuple[int, ...],
    group_col: str,
    ts_col: str,
    tolerance_hours: int = 2,
) -> pl.DataFrame:
```

**做法**：采用带有容差的 `join_asof` 来正确处理时间序列中的缺口，而非简单按行使用 `.shift()`。

<a id="3-event-study-with-proper-cooldown"></a>

#### 3. 为事件研究设置恰当的冷却期

```python
def event_study_with_cooldown(
    df: pl.DataFrame,
    regime_col: str = "regime",
    cooldown_hours: int = 24,
) -> pl.DataFrame:
```

**做法**：筛除过密事件时保留状态。每次比较的对象是上一个**实际保留下来**的事件，原始序列中紧邻的事件未必是这个比较基准。

<a id="4-strategy-term-sheet-as-python-dataclass"></a>

#### 4. 用 Python 数据类定义策略规格表

```python
@dataclass
class StrategyTermSheet:
    name: str
    version: str
    status: Literal["Draft", "Review", "Approved"]
    classification: Literal["Price-Based", "Fundamental", "Structural", "ML-Enhanced"]
    hypothesis: FalsifiableHypothesis
    blueprint: ImplementationBlueprint
    feasibility: FeasibilityGate
    validation: ValidationPlan
```

**好处**：确保文档结构一致，支持导出 JSON／YAML，也便于纳入版本控制。

---

<a id="component-inventory"></a>

## 组成清单

<a id="notebooks-5"></a>

### 笔记本（5 本）

| 笔记本 | 用途 | 数据来源 | 行数 | 质量 |
|---|---|---|---|---|
| `01_etf_momentum` | 相关性、市场状态与轮动 | ETF 标的池、FRED | 858 | ★★★★★ |
| `02_crypto_premium` | 资金费率的均值回归 | Binance 溢价与 OHLCV 数据 | 792 | ★★★★★ |
| `03_algoseek_intraday` | 市场微观结构探索 | AlgoSeek NASDAQ100 | 817 | ★★★★☆ |
| `04_aqr_factor_performance` | 一个世纪的因子证据 | AQR、Fama–French | 1,395 | ★★★★★ |
| `05_strategy_term_sheet_template` | 交互式策略规格表 | 无 | 694 | ★★★★★ |

<a id="term-sheets-8"></a>

### 策略规格表（8 份）

| 规格表 | 分类 | 状态 |
|---|---|---|
| `etf_momentum__rotational_momentum.md` | 基于价格 | 已完成 |
| `crypto_premium__premium_funding_reversal.md` | 结构性 | 已完成 |
| `nasdaq100_reversal__intraday_orderflow_reversal.md` | 结构性 | 已完成 |
| `us_factors__cross_sectional_factor_momentum.md` | 基于价格 | 已完成 |
| `futures_carry__term_structure_momentum.md` | 结构性 | 已完成 |
| `fx_momentum__cross_sectional_momentum.md` | 基于价格 | 已完成 |
| `algoseek_sp500__options_volatility_alpha.md` | 结构性 | 已完成 |
| `etf_momentum.md` | 基于价格 | 旧版（请使用 etf_momentum 版本） |

<a id="chapter-sections-10"></a>

### 章节小节（10 个）

```
00_preamble.md
01_the_strategy_specification_problem.md
02_a_map_of_strategies_and_edges.md
03_the_strategy_term_sheet.md
04_filling_the_term_sheet.md
05_minimum_specification_feasibility.md
06_validation_plan_and_failure_conditions.md
07_where_ideas_come_from.md
08_evidence_discipline_and_the_factor_zoo.md
09_key_takeaways.md
```

---

<a id="data-flow-architecture"></a>

## 数据流架构

```
                    ┌─────────────────┐
                    │   Data Layer    │
                    │ (utils, DATA_DIR)│
                    └────────┬────────┘
                             │
        ┌────────────────────┼────────────────────┐
        │                    │                    │
        ▼                    ▼                    ▼
┌───────────────┐  ┌───────────────┐  ┌───────────────┐
│  ETF Universe │  │ Crypto Premium│  │   AlgoSeek    │
│   + FRED      │  │   + OHLCV     │  │  Minute Bars  │
└───────┬───────┘  └───────┬───────┘  └───────┬───────┘
        │                  │                  │
        ▼                  ▼                  ▼
┌───────────────────────────────────────────────────┐
│              Exploration Notebooks                │
│  (correlation, regime, event study, statistics)   │
└───────────────────────┬───────────────────────────┘
                        │
                        ▼
┌───────────────────────────────────────────────────┐
│               Strategy Term Sheets                │
│    (hypothesis, blueprint, feasibility, validation)│
└───────────────────────────────────────────────────┘
                        │
                        ▼
               Downstream Chapters
           (Ch7 features, Ch17 backtest)
```

<!-- ml4t-zh-fence:24449c4c4780826f -->
**围栏内容（中文对照）**

```text
                    ┌─────────────────┐
                    │   数据层        │
                    │ (utils, DATA_DIR)│
                    └────────┬────────┘
                             │
        ┌────────────────────┼────────────────────┐
        │                    │                    │
        ▼                    ▼                    ▼
┌───────────────┐  ┌───────────────┐  ┌───────────────┐
│  ETF 标的范围 │  │ 加密资产溢价│  │   AlgoSeek    │
│   + FRED      │  │   + OHLCV     │  │  分钟行情柱   │
└───────┬───────┘  └───────┬───────┘  └───────┬───────┘
        │                  │                  │
        ▼                  ▼                  ▼
┌───────────────────────────────────────────────────┐
│              探索性分析笔记本                     │
│  （相关性、市场状态、事件研究与统计量）           │
└───────────────────────┬───────────────────────────┘
                        │
                        ▼
┌───────────────────────────────────────────────────┐
│               策略规格表                          │
│    （假设、实施蓝图、可行性和验证）│
└───────────────────────────────────────────────────┘
                        │
                        ▼
               后续章节
           （第 7 章构造特征，第 17 章进行回测）
```
<!-- /ml4t-zh-fence -->

---

<a id="statistical-methods-used"></a>

## 使用的统计方法

<a id="factor-analysis-04_aqr_factor_performancepy"></a>

### 因子分析（04_aqr_factor_performance.py）

| 方法 | 实现 | 质量 |
|---|---|---|
| Newey–West 异方差与自相关一致（HAC）t 统计量 | `calculate_mean_return_tstat()` | ★★★★★ |
| Lo（2002）的夏普比率标准误 | `calculate_sharpe_stats()` | ★★★★★ |
| 最大回撤 | `calculate_max_drawdown()` | ★★★★☆ |
| 滚动相关系数 | 原生 `pl.rolling_corr()` | ★★★★★ |

**值得留意**：代码区分了两种用途不同的检验。Harvey 等人（2016）的平均收益率 t 统计量用于发现因子，Lo（2002）的夏普比率显著性检验用于评估业绩。

<a id="momentum-analysis-01_etf_momentumpy"></a>

### 动量分析（01_etf_momentum.py）

| 方法 | 实现 | 质量 |
|---|---|---|
| 按横截面排名分为五组 | `.rank("ordinal").over("timestamp")` | ★★★★★ |
| 6-1 动量（跳过最近一个月） | 使用 `.shift()` 向量化计算 | ★★★★★ |
| 收益率曲线状态筛选 | FRED 数据，滞后 2 个工作日 | ★★★★★ |
| 轮动模拟 | 按月循环，便于教学 | ★★★★☆ |

<a id="event-studies-02_crypto_premiumpy-03_algoseek_intradaypy"></a>

### 事件研究（02_crypto_premium.py、03_algoseek_intraday.py）

| 方法 | 实现 | 质量 |
|---|---|---|
| 滚动 Z 分数 | 按历史时点计算，窗口为 168 小时 | ★★★★★ |
| 事件冷却期 | 各组分别记录上一次入选事件，剔除过密事件 | ★★★★★ |
| 远期收益率 | 带容差的时间匹配 | ★★★★★ |
| 缩尾处理 | 使用全样本分位数，仅供探索 | ★★★★☆ |

---

<a id="improvement-recommendations"></a>

## 改进建议

<a id="priority-1-minor-code-improvements"></a>

### 优先级 1：小幅改进代码

1. **为笔记本增加 `__all__` 导出声明**，以便今后将其作为模块复用：
   ```python
   __all__ = ["EtfExplorationConfig", "calculate_momentum_score"]
   ```

2. **把通用工具提取到共享模块**：
   - 多本笔记本都包含 `_compute_forward_returns_*` 函数。
   - `_event_cooldown_filter` 有重复实现。
   - 可以将它们放入 `utils/exploration.py`。

3. **为旧版规格表 `etf_momentum.md` 添加目录条目**，或将其移除：
   - 目前 `etf_momentum.md` 与 `etf_momentum__rotational_momentum.md` 同时存在。
   - 读者不容易判断哪份应作为正式版本。

<a id="priority-2-documentation-enhancements"></a>

### 优先级 2：完善文档

1. **在 README.md 中列出笔记本的运行顺序**：
   ```markdown
   ## Execution Order
   1. 01_etf_momentum.py (ETF data exploration)
   2. 02_crypto_premium.py (crypto case study)
   ...
   ```

   <!-- ml4t-zh-fence:cddb20a9a6d72e77 -->
   **围栏内容（中文对照）**

   ```text
   ## 执行顺序
   1. 01_etf_momentum.py（ETF 数据探索）
   2. 02_crypto_premium.py（加密资产案例）
   ...
   ```
   <!-- /ml4t-zh-fence -->

2. **说明规格表的文件命名约定**：
   - 格式：`{dataset}__{strategy_type}.md`。
   - 示例：`etf_momentum__rotational_momentum.md`、`crypto_premium__premium_funding_reversal.md`。

<a id="priority-3-testing-coverage"></a>

### 优先级 3：增加测试覆盖

1. **为统计函数添加单元测试**：
   - `calculate_mean_return_tstat()`：与已知数值比较。
   - `calculate_sharpe_stats()`：检验 Lo（2002）的标准误计算。
   - `_event_cooldown_filter()`：覆盖边界情况。

2. **添加验证数据契约的测试**：
   - 核对 Parquet 的数据模式与文档中约定的契约是否一致。
   - 检查预期的列和数据类型是否齐全。

---

<a id="risk-areas"></a>

## 风险点

<a id="low-risk-acceptable"></a>

### 低风险（可以接受）

| 方面 | 观察 | 处理办法 |
|---|---|---|
| pandas 接口边界 | Matplotlib／SciPy 需要 pandas。 | 将转换限制在调用这些库的边界，尽量减少转换。 |
| 全样本缩尾 | 使用了全样本分位数。 | 文档已说明仅供探索。 |
| 轮动模拟中的循环 | 为清晰起见，按月循环。 | 对教学使用而言可以接受。 |

<a id="medium-risk-monitor"></a>

### 中等风险（应持续关注）

| 方面 | 观察 | 处理办法 |
|---|---|---|
| 重复的规格表 | `etf_momentum.md` 与 `etf_momentum__*.md` 同时存在。 | 明确哪一份是正式版本。 |
| 硬编码常数 | 部分阈值直接写在笔记本正文的代码中。 | 移到配置数据类中。 |
| 类型注解不完整 | 辅助函数尚未全部标明参数与返回值类型。 | 为日后在生产代码中复用补齐注解。 |

---

<a id="dependency-analysis"></a>

## 依赖关系分析

<a id="external-dependencies"></a>

### 外部依赖

```python
# Core
polars          # DataFrames (primary)
numpy           # Numerical operations
pandas          # Boundary conversions only
plotly          # Visualization

# Domain
scipy.stats     # Statistical tests
IPython.display # Jupyter rendering

# ML4T
utils           # DATA_DIR, paths
ml4t.data.providers  # AQR, Fama-French
```

<!-- ml4t-zh-fence:159c61378232cdb1 -->
**代码注释（中文对照）**

- 第 1 行：核心依赖
- 第 2 行：主要的数据框工具
- 第 3 行：数值运算
- 第 4 行：仅用于在库的接口边界转换数据
- 第 5 行：可视化
- 第 7 行：领域相关依赖
- 第 8 行：统计检验
- 第 9 行：Jupyter 渲染
- 第 12 行：DATA_DIR 与路径
- 第 13 行：AQR 和 Fama–French 数据
<!-- /ml4t-zh-fence -->

<a id="internal-dependencies"></a>

### 内部依赖

```
05_strategy_term_sheet_template.py
    ↓ exports
StrategyTermSheet (dataclass)
    ↓ used by
term_sheets/*.md (via to_markdown())
```

<!-- ml4t-zh-fence:e6eb4b9ba80ce238 -->
**围栏内容（中文对照）**

```text
05_strategy_term_sheet_template.py
    ↓ 导出
StrategyTermSheet（数据类）
    ↓ 由下列文件使用
term_sheets/*.md（通过 to_markdown() 转换）
```
<!-- /ml4t-zh-fence -->

---

<a id="alignment-with-book-standards"></a>

## 与本书代码规范的一致性

| 规范 | 符合程度 | 说明 |
|---|---|---|
| 优先使用 Polars | ✅ 完全符合 | 仅在可视化库的接口处使用 pandas。 |
| 使用冻结的配置数据类 | ✅ 完全符合 | 所有笔记本均采用这一模式。 |
| 按时间匹配数据 | ✅ 完全符合 | 计算远期收益率时不使用 `.shift()`。 |
| 记录数据契约 | ✅ 完全符合 | 每本笔记本都有数据契约表。 |
| 仅向 `figures/` 输出 | ✅ 完全符合 | 没有临时向其他位置保存文件。 |
| 章节正文不嵌入代码 | ✅ 完全符合 | 按名称引用笔记本。 |
| 支持 TEST 模式 | ⚠️ 部分符合 | 并非每本笔记本都有显式的 TEST 模式判断。 |

---

<a id="summary"></a>

## 总结

第 5 章展示了**可作范例的教学代码架构**：

1. **职责清晰**：从数据契约到配置、分析，再到总结。
2. **统计方法恰当**：使用 Newey–West HAC、Lo 的夏普比率标准误，以及按时间计算的远期收益率。
3. **遵守历史时点限制**：滚动计算 Z 分数，并处理宏观数据的发布滞后。
4. **研究产物可追踪版本**：把策略规格表保存为结构化文档。

**建议采取的措施**：
- 提取共享工具，减少重复。
- 说明正式规格表的命名方式。
- 为统计函数添加单元测试。

**总体结论**：稍加整理即可出版。

---

*本分析由 Claude Code 使用 /development:analyze 生成。*
