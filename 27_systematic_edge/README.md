<a id="chapter-27-the-systematic-edge"></a>

# 第 27 章　系统化交易的优势（Chapter 27: The Systematic Edge）

本书最重要的经验超越任何单项技术：能够经久延续的优势来自研究流程，单个策略终会变化。五阶段 ML4T 流程为持续寻找 alpha 提供蓝图，用可证伪的假设、严格的样本外检验和多重检验校正来抵御认知偏差。职业成长中的关键转变，是从学会一连串步骤，走向真正形成系统化思维。本章围绕职业路径、学习资源、新兴技术与个人发展给出路线图。

<a id="sections"></a>

## 章节内容

<a id="271-the-systematic-edge-from-techniques-to-philosophy"></a>

### 27.1 系统化优势：从技术到理念

本节强调，全书最重要的经验不限于某一技术：长期优势来自流程。五阶段 ML4T 工作流程描绘了系统化寻找 alpha 的方法，依靠可证伪假设、严格样本外测试和多重检验的统计校正来防范认知偏差。将学到的步骤内化为系统化思维，是职业发展的关键转变，本章也据此安排职业方向、学习资源、新技术及个人成长的路线。

<a id="272-the-modern-quant-career"></a>

### 27.2 当代量化职业

比较量化研究员、交易员、开发者、组合经理和风险经理五类核心角色，以及各自的技能要求和薪酬发展路径。作者认为，融合系统化方法与基本面分析的“量化基本面”岗位兴起，是行业最显著的趋势。对冲基金、自营交易公司、银行和资产管理机构的生态，对实际工作内容的影响常常超过岗位名称。出色的从业者会建立 T 型能力：在主业做深，同时广泛理解交易生命周期中的其他职能。

<a id="273-building-a-learning-practice"></a>

### 27.3 建立可持续的学习习惯

将信息过载视为真正的职业风险，有选择地持续学习。推荐阅读 Chan、Lopez de Prado、Ang、Harris 和 Hull 的经典著作，再从从业者博客、arXiv 和资讯聚合平台有针对性地收集新材料。应了解工具的类别以及它们在完整流程中的配合，而不必追逐每个软件库。开源贡献、发表文章和参加会议，有助于参与社区、建立专业声誉，同时积累知识并扩展人脉。

<a id="274-navigating-the-frontiers-quantum-defi-and-ethical-ai"></a>

### 27.4 面对前沿：量子计算、DeFi 与人工智能伦理

本节从如何分配精力的角度评估三个前沿方向。量子计算仍处于含噪声中等规模量子（NISQ）时代，预计最早也要到 2030 年代中期才会在金融领域显现有意义的优势，因此值得持续关注，但现阶段不宜立即投入。去中心化金融（DeFi）如今已通过链上数据、自动做市商（AMM）优化和收益耕作提供实盘获取 alpha 的机会，同时也带来了源于智能合约漏洞和监管不确定性的新风险。AI 伦理已从哲学议题转为合规要求。《欧盟人工智能法案》要求高风险金融 AI 具备可解释性，从业者须能证明自己熟练掌握模型解释、偏差检测和稳健性测试的方法，并能确保系统可供审计。

<a id="275-building-your-path-forward"></a>

### 27.5 规划自己的下一步

从知识积累转向职业设计：参照各类量化岗位如实评估技能，通过日常习惯和个人知识管理建立有目的的学习体系，再设置帮助自己兑现计划的问责机制。本节把职业倦怠视为职业风险，而非个人弱点。所引认知研究显示，决策者疲劳时更容易落入系统化方法原本要克服的偏差。最后指出四个常见陷阱：过度专门化、低估沟通等软技能、忽视监管演进，以及只学习而从不应用。

<a id="running-the-notebooks"></a>

## 运行 Notebook

```bash
# 从仓库根目录运行
uv run python 27_systematic_edge/<notebook>.py

# 测试模式：使用 Papermill 缩小数据规模
uv run pytest tests/test_chapter_notebooks.py -v -k "27_systematic_edge"
```

<a id="references"></a>

## 参考文献

- **Andrew Ang** (2014). Asset Management: A Systematic Approach to Factor Investing. *Oxford University Press*.（资产管理：因子投资的系统化方法）
- **Joseph A. Cerniglia and Frank J. Fabozzi** (2022). [A Practitioner Perspective on Trading and the Implementation of Investment Strategies](https://doi.org/10.3905/jpm.2022.1.371). *The Journal of Portfolio Management*.（从业者视角下的交易与投资策略实施）
- **Andrew Chin** (2025). [Leveling the Divide Between Discretionary and Systematic Investing: How AI Enables Breadth and Depth](https://doi.org/10.3905/jpm.2025.1.730). *The Journal of Portfolio Management*.（缩小主观投资与系统化投资的鸿沟：AI 如何兼顾广度与深度）
- **Francesco A. Fabozzi and Marcos López de Prado** (2025). [Implementing AI Foundation Models in Asset Management: A Practical Guide](https://doi.org/10.3905/jpm.2025.1.778). *The Journal of Portfolio Management*.（在资产管理中实施 AI 基础模型：实务指南）
- **Larry Harris** (2003). Trading and Exchanges: Market Microstructure for Practitioners. *Oxford University Press*.（交易与交易所：面向从业者的市场微观结构）
- **Campbell R. Harvey** (2021). [Why Is Systematic Investing Important?](https://doi.org/10.2139/ssrn.3785370). *SSRN Electronic Journal*.（系统化投资为何重要？）
- **Anton Korinek** (2025). [AI Agents for Economic Research](https://doi.org/10.3386/w34202).（用于经济学研究的 AI 智能体）
- **Marcos Lopez de Prado** (2018). Advances in Financial Machine Learning. *John Wiley & Sons*.（金融机器学习进阶）
