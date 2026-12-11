<a id="what-this-repository-is-and-what-it-is-not"></a>

# 这个仓库能帮你完成哪些工作

开始投入时间之前，先看看这套代码适合做什么。下面按所需投入分成四个层次，从“现在就能用一条命令复现”一直讲到作者没有承诺提供的功能。读过一遍，就能避开仓库本身无法支持的计划。

如果只读一句话，请记住：**书中案例研究使用的结果可以直接下载，查看这些结果不需要训练模型。** 各章的教学笔记本有所不同，其中许多会当场训练模型，这正是这些笔记本要演示的内容。在这两类用途之外，所需投入会逐级增加。

---

<a id="1-reproduce-directly"></a>

## 1. 可直接复现

这个层次无需训练、GPU 或付费数据。

**各章的教学笔记本。** 全书 27 章中的大部分内容都可以使用免费数据集运行。

```bash
uv run python data/download_all.py --free-only
uv run python 01_process_is_edge/factor_regimes.py
```

免费下载的内容包括约 1.5 GB 的公司特征面板。如果加上 `--skip-firm-characteristics` 跳过这部分，核心 ETF、加密资产和因子数据合计约 70 MB。部分笔记本需要专用 Docker 镜像，另有一些需要按许可使用的数据集（见第 3 层）。各笔记本开头都说明了自己的要求。参见 [Docker 环境](../envs/README.md)和[数据指南](../data/README.md)。

**已发布的案例研究结果。** 配套的研究产物发布包提供了生成书中图表所用的完整运行记录。分析笔记本可以直接读取实际登记过的结果，无需为了得到这些结果重训模型。不过，其中一些笔记本仍会用下载的产物重新计算下游指标，例如逐层计入交易成本后的结果、叠加风险控制后的结果，以及投资组合统计量。因此，即使没有重新训练，画出的图也可能与印刷版有差异。详见下文“重新运行时可能遇到的差异”。

```bash
uv run python scripts/download_artifacts.py --cs etfs   # 33 MB
uv run python scripts/download_artifacts.py             # 全部九个案例，约 3.1 GB
```

按发布包实际包含的内容统计，可以得到以下结果：

| | 训练运行次数 | 预测结果集数 | 回测次数 |
|---|---:|---:|---:|
| 全部九个案例 | 860 | 1,119 | 11,099 |
| 仅 `etfs` 案例 | 53 | 128 | 759 |

这些产物是模型分析和策略分析两个阶段的输入。从刚刚克隆的仓库出发，以下是看到真实研究结果的最短路径：

```bash
uv run python scripts/download_artifacts.py --cs etfs
uv run python case_studies/etfs/13_model_analysis.py
uv run python case_studies/etfs/20_strategy_analysis.py
```

<a id="2-modify-with-reasonable-effort"></a>

## 2. 投入适量时间即可修改

要改变案例研究的行为，可以直接编辑配置。模型笔记本没有内置超参数网格，而是从以下三个文件读取设置：

| 文件 | 决定哪些设置 |
|---|---|
| `case_studies/{cs}/config/setup.yaml` | 标的范围、标签、决策频率、成本、回测的参数遍历范围、运行梯度提升模型（GBM）的设备 |
| `case_studies/{cs}/config/training/{label}.yaml` | 各个模型家族要运行哪些预设配置 |
| `case_studies/config/{model_type}/{preset}.yaml` | 实际的超参数取值 |

对于梯度提升模型和各类线性模型，只需添加一个预设文件，并把它的名称列入训练菜单。下次运行就会训练这套配置，以新的哈希值登记结果；分析笔记本随后就能把它和书中的运行结果放在一起读取。请在允许写入的独立实验环境中做这项修改，以便保留下载的原始发布包。

深度学习、表格深度学习、潜在因子和因果分析阶段选择模型的范围更窄。这些阶段按架构或固定的模型名称分派任务。即使你已经在列表中写入某个预设，只要阶段无法识别它，就会跳过训练。请先核对目标阶段的选择规则，再判断新增预设能否运行。

[运行笔记本](running-notebooks.md#experimenting-without-changing-the-release-baseline)给出了完整操作步骤，还列出了哪些阶段会用自身的固定值覆盖预设值。这张覆盖规则表值得细看，因为有些阶段会忽略你在预设中修改的部分参数，表里逐项列出了它们。

此处的“适量”是指在一个案例上运行一个模型家族，计算时间从几分钟到几小时不等。跑完一整套流程所需的投入更大。

<a id="3-needs-substantial-infrastructure"></a>

## 3. 需要较多基础设施

以下用法都有支持，也有文档可查，但通常很难靠一个周末完成，需要事先规划。

**从头到尾重训一个案例。** 在作者的机器上，九个案例已发布的运行记录总计占用 73 GB，其中两个案例占了大头：

| 案例研究 | 已登记的回测次数 | 运行记录大小 |
|---|---:|---:|
| `nasdaq100_microstructure` | 12,531 | 28 GB |
| `us_equities_panel` | 1,313 | 30 GB |
| `sp500_equity_option_analytics` | 2,931 | 7.7 GB |
| `etfs` | 2,415 | 2.5 GB |
| 其余五个案例 | 每个 525 至 2,536 次 | 224 MB 至 2.3 GB |

可下载的发布包从上述记录中选取了一部分。因此，安装后的 `etfs` 案例只占 45 MB，作者机器上的完整记录则有 2.5 GB。要复现完整的参数遍历，需要准备足够的算力和磁盘，并按天安排运行时间。

**使用 GPU 的任务。** 深度学习各章，以及案例中的深度学习和表格深度学习模型家族，都是针对支持 CUDA 的 GPU 编写的。多数也能在 CPU 上运行，只是慢得多。有些则完全无法在 CPU 上运行。例如，`crypto_perps_funding` 的四个模型笔记本（`07_gbm`、`08_tabular_dl`、`09_dl_lstm` 和 `10_dl_tcn`）会在 PyTorch 检测不到 CUDA 设备时报错退出；`us_firm_characteristics` 的深度学习笔记本也标明了只能使用 GPU。即使运行同一梯度提升模型，GPU 与 CPU 得到的结果也无法保证逐位相同。GPU 的配置方法见[安装指南](installation.md)。

**AlgoSeek 数据。** 三个案例会读取 AlgoSeek 数据：`nasdaq100_microstructure`、`sp500_options` 和 `sp500_equity_option_analytics`。它们涉及的四个数据集均可取得，无需开设账户、设置 API 密钥或申请许可。AlgoSeek 公开提供其中三个：纳斯达克 100 指数成分股的分钟行情和标普 500 期权链，由一个脚本转换为加载器可读取的格式；纳斯达克 100 指数成分股的逐笔成交与报价（TAQ）数据只需解压。第四个数据集是标普 500 指数成分股的日行情，经 AlgoSeek 许可随本仓库分发，无需另行下载或配置。详见 [AlgoSeek 数据集](../data/README.md#algoseek-datasets)。这些案例中的其余内容均可从原始数据重建。

<a id="4-not-promised"></a>

## 4. 作者没有承诺提供的功能

本仓库是一本书的配套教学与演示材料。它没有提供完整的研究平台或生产交易系统。

- 作者没有承诺这里的任何策略一定盈利。有几个策略还特意展示了失败结果，因为失败本身就是要研究的内容。
- 第 25 章通过具体实例演示如何对接盈透证券（Interactive Brokers）、Alpaca 和 QuantConnect 进行实盘交易。这些示例用于学习接口，不能直接用于管理真实资金。
- 从笔记本到持续运行的交易策略之间，没有开箱即用的部署流程。仓库也没有提供托管服务或作出支持承诺。

---

<a id="one-thing-to-expect-when-you-re-run"></a>

## 重新运行时可能遇到的差异

在自己的机器上重新运行时，有些案例的数值会略有浮动。库版本、硬件以及使用 CPU 还是 GPU，都会带来细微差异；CUDA GPU 上的梯度提升计算也无法保证每次得到逐位相同的结果。点估计会有偏移，但书中的结论并不取决于最后一位数字。如果仓库与印刷版的数值有出入，仓库反映的是当前结果，书中记录的是写作时的结果。

如果你发现差异大到足以改变结论，请在 GitHub 上[提交问题](https://github.com/stefan-jansen/machine-learning-for-trading/issues)。
