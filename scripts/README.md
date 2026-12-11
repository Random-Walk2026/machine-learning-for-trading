<a id="reader-scripts"></a>

# 供读者使用的脚本

本目录收录少量独立的命令行工具，读者从仓库根目录运行（`uv run python scripts/<name>.py`）。这些程序用于**直接执行**；笔记本所依赖、可通过 import 导入的软件库位于 [`utils/`](../utils)。

- **`verify_installation.py`**：安装完成后先运行这个脚本。它会导入核心依赖，检查并报告 CUDA、matplotlib 和 Plotly 是否工作正常。
- **`download_artifacts.py`**：校验并安装已发布的注册表、模型文件、预测结果和回测结果，使第 11–20 章可利用缓存运行。
- **`create_experiment.py`**：将已安装的只读运行记录复制为可写实验，由 `ML4T_OUTPUT_DIR` 隔离其输出。
- **`sync_notebooks.py`**：从 Jupytext 格式的 `.py` 源文件重新生成 `.ipynb`，也可反向同步。传入 `--check` 则只报告哪些配对文件出现了差异。

以上就是这个目录的全部内容，这样安排是为了让读者一眼看出哪些工具供日常运行。持续集成的检查脚本和修复仓库中已提交笔记本的工具则存放在 [`.github/scripts/`](../.github/scripts)。阅读本书无须使用它们；如果要提交拉取请求，可能需要使用其中某个工具，检查失败的信息会提示具体是哪一个：

- `notebook_provenance.py stamp <nb.ipynb> --executor <env> --production` 重新给笔记本写入执行记录。如果此次运行确实覆盖了参数，应传入 `--parameters '{"MAX_SYMBOLS": 5}'` 取代 `--production`。必须二选一，因为运行结束后，笔记本中的 `metadata.papermill.parameters` 可能仍保留早先运行的参数。提交前检查会拒绝以下情况：已有执行记录但配对的 `.py` 随后发生了修改；提交了测试模式下运行的笔记本；执行记录与已提交笔记本中的 `injected-parameters` 单元格矛盾。尚无执行记录的笔记本目前只报告，不判失败；待记录补齐后，检查才会切换到 `--strict` 模式。
- `strip_empty_cell_tags.py`：如果配对同步检查发现 `.ipynb` 带有空的 `tags: []`、而其 `.py` 没有，可运行此脚本。
- `sanitize_notebook_paths.py`：从已提交笔记本的输出中移除特定机器上的绝对路径。当前它也会重写源文本，因此提交前要检查差异。
- `update_offerings.py`：依据 Maven 的公开日程，重写根目录 README 中课程、工作坊和免费课的说明，避免活动结束后首页仍挂着旧日期。`--check` 只检查是否过期，不写文件。`README Offerings` 工作流每天运行检查，发现差异便创建拉取请求。

> 用于内部维护注册表的工具（回填、数据结构迁移、一次性数据修复）有意**未收录**在本仓库中，而是存放于维护者独立的工作区。
