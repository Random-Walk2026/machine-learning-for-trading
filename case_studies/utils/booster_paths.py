# 中文说明
# 一次 GBM 训练运行所保存的 LightGBM 提升模型在磁盘上的位置。
#
# 本模块只处理路径，因此只导入标准库。这样设计是为了限制依赖，而不只是为了让代码整洁。
# `case_studies/utils/model_analysis.py` 和
# `case_studies/utils/insight_chapter.py` 都会解析这些路径。为处理 OpenMP 与 CUDA
# 加载顺序的竞态问题，这两个模块都在模块作用域内导入 lightgbm 和 torch，而这个问题
# 与定位目录无关。原先，测试路径布局表时，仅仅为了执行三次 `joinpath` 调用，就得安装
# 数 GB 的依赖。由于 `test-unit` 不安装这两个库，测试在收集阶段就失败了。
"""Where a GBM training run's saved LightGBM boosters are on disk.

Path logic only, so it imports nothing beyond the standard library. That is the
point rather than tidiness: `case_studies/utils/model_analysis.py` and
`case_studies/utils/insight_chapter.py` both resolve these paths, and both import
lightgbm and torch at module scope for an OpenMP and CUDA load-order race that
has nothing to do with locating a directory. A test over the layout table had to
install gigabytes to reach three `joinpath` calls, and on `test-unit`, which
installs neither, it failed at collection.
"""

from __future__ import annotations

from pathlib import Path

# 按从新到旧的顺序排列。第一项是训练阶段目前写入模型时使用的布局
# （`case_studies/utils/gbm.py:2334`）。保留另外两项，是因为布局变更前的运行日志
# 仍沿用这些布局。每个条目的形式为（run_log 下的第一个路径段，
# 随后是训练哈希值之后的各个路径段）。
BOOSTER_LAYOUTS: tuple[tuple[str, ...], ...] = (
    ("training", "models", "boosters"),
    ("training", "boosters"),
    ("models", "boosters"),
)


def booster_dir(case_dir: Path, training_hash: str) -> Path | None:
    # 中文说明
    # 返回 `BOOSTER_LAYOUTS` 中本次运行实际存在的第一个布局所对应的目录，若无匹配则返回 None。
    #
    # 函数逐一检查目录是否存在，无须预先指定布局，因此使用旧布局的案例研究不受影响。
    # 不存在的目录不会匹配。只有当两种布局的目录同时存在时，检查顺序才决定返回哪一个，
    # 而迁移进行到一半时正会出现这种情况。
    #
    # None 表示“本次运行没有保存提升模型”，调用方据此理解为
    # “这一模型家族不输出特征重要性”。路径有误时也会返回 None，这正是需要测试布局表的原因。
    # 加载器原先只检查两种旧布局，因此在 `nasdaq100_microstructure` 中没有找到任何提升模型，
    # 因为其中的 50 次 gbm 运行全部采用第一种布局。结果，`13_model_analysis` 使用
    # 基于相关性的备用方法绘制了特征重要性图，
    # 而正文描述的却是基于增益的特征重要性。
    """The first layout in `BOOSTER_LAYOUTS` that exists for this run, else None.

    Checked rather than declared, so a case study on an older layout is
    unaffected: a directory that is not there cannot match. The order decides
    only where both exist, which is what a migration looks like half way through.

    None means "this run saved no boosters", and the callers read it that way -
    as "this family emits no importances". It is also what a wrong path returns,
    which is why the table is tested: the loader checked only the two older
    layouts and so found nothing on `nasdaq100_microstructure`, where all 50 gbm
    runs carry the first, and `13_model_analysis` drew its feature figure from
    the correlation fallback while its prose described gain-based importance.
    """
    for parts in BOOSTER_LAYOUTS:
        candidate = case_dir.joinpath("run_log", parts[0], training_hash, *parts[1:])
        if candidate.is_dir():
            return candidate
    return None
