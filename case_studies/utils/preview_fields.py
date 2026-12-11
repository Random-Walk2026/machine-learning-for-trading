# 中文说明
# 各模型家族在预览模式下接受哪些缩减运行规模的配置键。
#
# 这些键集合是笔记本的 ``PREVIEW_REDUCTIONS`` 配置块与读取它的模型家族解析器之间的约定，因此要在实际运行前检查。``tests/test_pm_helpers.py`` 读取这些集合，在收集测试时就能拒绝拼错的键，避免冒烟测试运行四十分钟后，才以某个单元格超时的形式暴露问题。
#
# 这些集合单独定义在这里，原因是五个模型家族模块中有四个在模块顶层导入 ``torch``，而执行此项检查的作业并未安装 torch。每个解析器都从这里导入自己的键集合，因此检查程序与解析器读取的是同一对象，两者的规则不会各自演变而失去同步。
"""Which reduction keys each model family accepts under the preview tier.

These sets are a contract between a notebook's ``PREVIEW_REDUCTIONS`` block and the family
resolver that reads it, so they are checked before anything runs: ``tests/test_pm_helpers.py``
reads them to reject a misspelled key at collection time rather than as a per-cell timeout
forty minutes into a smoke run.

They live here, apart from the resolvers that enforce them, because four of the five family
modules import ``torch`` at module scope and the job that runs that check has no torch
installed. Each resolver imports its own set from here, so the guard and the resolver read the
same object and neither can drift from the other.
"""

from __future__ import annotations

DML_PREVIEW_FIELDS = {"max_samples", "max_symbols", "n_folds", "n_placebo"}

GBM_PREVIEW_FIELDS = {
    "checkpoint_interval",
    "folds",
    "max_iterations",
    "max_symbols",
    "train_sample_frac",
}

LATENT_PREVIEW_FIELDS = {
    "folds",
    "max_iter",
    "max_symbols",
    "n_epochs",
    "n_epochs_cond",
    "n_epochs_moment",
    "n_epochs_unc",
    "n_factors",
}

LINEAR_PREVIEW_FIELDS = {"folds", "max_symbols", "train_sample_frac"}

SEQUENCE_PREVIEW_FIELDS = {
    "folds",
    "max_symbols",
    "max_train_sequences",
    "max_predict_sequences",
}

TABM_PREVIEW_FIELDS = {"checkpoint_interval", "folds", "max_symbols", "n_epochs"}
