# 中文说明
# 折索引是拟合的输入，因此更改窗口编号就意味着要重新拟合。
#
# 代码中有六处根据折的*索引*推导该折的随机种子。`ml4t-diagnostic` 0.1.4
# 曾重新编号，改为按时间顺序输出窗口，使折 0 从最近的窗口变为最早的窗口。
# 因此，对于 `tabular_dl`、`latent_factors`、`deep_learning`、`darts_forecasting`
# 以及任何缩减训练样本的 `gbm` 或 `linear` 运行，重新编号都会改变每个窗口
# 在拟合时使用的种子。对于这些模型族，仅更改已存储结果的编号
# 无法保持结果等价。
#
# 这六处代码都没有在任何产物中留下这方面的痕迹。计算种子时，折索引的贡献
# 用完即弃，因此在所有有记录的地方，重新编号后的运行看起来都正确。
# 如果注册表找到匹配的标识就跳过拟合，它便不会重新计算唯一会产生差异的结果。
# 正因如此，在这里，即使“能够复现标识”，也完全不能据此证明
# 结果等价。
#
# **这是防护检查，并未修复问题。** 改用窗口边界推导种子，重新编号就不再会改变计算，
# 这才是合理的设计。不过，这样也会改变每个案例研究中这些模型族的拟合值，
# 因此在 2026-09-06 决定不接受这一取舍。
# 所以测试固定了现有的推导方式。无论改变该方式还是它读取的编号，都会在这里触发测试失败，
# 无需等到迁移方案建好后才发现问题。见 #1056。
"""A fold's index is an input to the fit, so renumbering the windows is a refit.

Six sites derive a fold's random seed from the fold's *index*. Renumbering the folds -
which `ml4t-diagnostic` 0.1.4 did, emitting the windows chronologically so fold 0 became
the earliest rather than the most recent - therefore changes the seed each window is
fitted under for `tabular_dl`, `latent_factors`, `deep_learning`, `darts_forecasting` and
any reduced `gbm` or `linear` run. A relabelling of stored results is not
equivalence-preserving for those families.

None of the six leaves a signal in any artifact. The fold's contribution to the seed is
consumed and discarded, so a renumbered run looks correct everywhere it is written down,
and a registry that finds a matching identity and skips the fit never recomputes the one
thing that would disagree. That is what makes "the identity reproduces" no evidence at all
here.

**This is the guard, not the fix.** Seeding from the window boundaries instead would make a
renumber stop being a computation change and is the right design; it also moves fitted
values for those families in every case study, and that trade was declined on 2026-09-06.
So the derivation is pinned where it is, and a change to it - or to the numbering it reads
- fails here rather than being discovered after a migration has been built. See #1056.
"""

from __future__ import annotations

from datetime import datetime

import numpy as np
import polars as pl
import pytest

from case_studies.utils import (
    darts_forecasting,
    deep_learning,
    folds,
    gbm,
    tabular_dl,
)
from case_studies.utils.folds import _subsample_index, fold_seed
from case_studies.utils.latent_factors import cv as latent_cv

# 下面列出六处使用种子推导逻辑的代码所在的模块。`folds` 包含
# 共享辅助函数 `_subsample_index`，`iter_raw_folds` 和 `training_labels_for_split`
# 都会调用它。因此，任何模型族只要缩减了训练样本，重新给折编号时
# 就会抽到不同的训练子样本，而且由于第二个调用方使用了该函数，
# 拟合得到的超参数也会不同。
SEEDING_MODULES = (
    tabular_dl,
    latent_cv,
    deep_learning,
    darts_forecasting,
    gbm,
    folds,
)


def test_the_seed_a_fold_is_fitted_under_is_the_base_plus_its_index() -> None:
    # 中文说明
    # 固定种子推导规则本身。更改这条规则会改变五个模型族的每一个种子。
    """The derivation itself, pinned. Changing it moves every seed in five families."""
    assert [fold_seed(42, fold) for fold in range(6)] == [42, 43, 44, 45, 46, 47]


def test_a_renumbered_window_is_fitted_under_a_different_seed() -> None:
    # 中文说明
    # 用实际行为检验这一后果：同一个窗口换了编号，
    # 就会使用不同的随机数流。因此，如果迁移时给折重新编号
    # 却保留已存储的预测，迁移后提供的产物
    # 就无法通过重新运行来复现。
    """The consequence, stated against behaviour rather than arithmetic: the same window
    carrying a different number draws a different random stream, so a migration that
    renumbers folds and keeps the stored predictions serves an artifact a fresh run would
    not reproduce."""
    first = np.random.default_rng(fold_seed(42, 0)).normal(size=8)
    renumbered = np.random.default_rng(fold_seed(42, 1)).normal(size=8)

    assert not np.array_equal(first, renumbered)


def test_a_numpy_fold_index_seeds_exactly_as_a_python_one() -> None:
    # 中文说明
    # `split["fold"]` 在某些代码路径中是 NumPy 整数，在另一些路径中则是 Python int。
    # 两种类型必须产生同一条随机数流，否则种子推导结果就会取决于
    # 生成该划分的数据框库，而让六处代码共用一个定义
    # 也就会改变原有种子。
    """`split["fold"]` arrives as a numpy integer on some paths and a Python int on
    others. Both must land on the same stream, or the derivation would depend on which
    frame library produced the split - and routing the six sites through one definition
    would have moved seeds rather than left them alone."""
    assert fold_seed(42, np.int64(3)) == fold_seed(42, 3) == 45
    assert np.array_equal(
        np.random.default_rng(fold_seed(42, np.int64(3))).normal(size=8),
        np.random.default_rng(45).normal(size=8),
    )


@pytest.mark.parametrize("module", SEEDING_MODULES, ids=lambda m: m.__name__)
def test_every_module_that_seeds_a_fold_derives_it_through_one_definition(module) -> None:
    # 中文说明
    # 六处代码解析到的是同一个对象，因此这一耦合关系只定义在一个地方。
    #
    # 这个测试确保六处代码共享唯一定义。如果某个模块又自行内联 `seed + fold`，
    # 测试就能发现这种偏离，这也正是该问题最初发现的情形。但它不能证明模块
    # 在设置种子的那一行确实调用了这一定义。下面的端到端测试验证了四处无条件设置种子的代码
    # 中的一处，`_subsample_index` 的测试直接覆盖了有条件执行的情形，
    # 其余部分由各处的注释说明。
    """The six sites resolve the same object, so the coupling has one address.

    This pins that the definition is shared and single - the drift it catches is a module
    re-inlining `seed + fold` of its own, which is the state this issue found. It does not
    prove a module calls it at its seeding line; the end-to-end test below does that for
    one of the four ungated sites, `_subsample_index` covers the gated one directly, and
    the comment at each site carries the rest.
    """
    assert module.fold_seed is fold_seed


def test_a_reduced_run_resamples_its_training_rows_when_its_fold_is_renumbered() -> None:
    # 中文说明
    # `gbm.py` 和 `_subsample_index` 这两处有条件执行的代码，都通过这个辅助函数
    # 使用同一机制。目前已注册的运行都没有缩减训练样本：记录了
    # `train_sample_frac` 的 739 次运行，记录值全部为 1.0。因此，这个测试约束的是下一个
    # 启用训练样本缩减的案例研究，现有存储结果都不涉及这种情况。
    """The gated sites, `gbm.py` and `_subsample_index`, are one mechanism reached through
    this helper. No registered run is reduced today - all 739 that record
    `train_sample_frac` record 1.0 - so this constrains the next case study to turn a
    reduction on rather than anything already stored."""
    kept = _subsample_index(100, fold_id=0, train_sample_frac=0.5, seed=42)
    renumbered = _subsample_index(100, fold_id=1, train_sample_frac=0.5, seed=42)

    assert kept.shape == renumbered.shape == (50,)
    assert not np.array_equal(kept, renumbered)


def test_a_renumbered_fold_reseeds_the_fit_end_to_end(monkeypatch: pytest.MonkeyPatch) -> None:
    # 中文说明
    # 这里验证一处无条件设置种子的完整路径：数据划分中的折编号会传递到进程的
    # 随机数生成器，因此即使是同样的两个窗口，更换编号后也会使用不同的种子进行拟合。
    #
    # 这里测试 `latent_factors`，因为其运行函数接受数据划分作为参数。
    # `tabular_dl`、`deep_learning` 和 `darts_forecasting` 在各自逐折循环的开头
    # 都以同样的方式设置种子。
    #
    # 运行开始时，还没有任何折，程序先在 `cv.py:558` 设置一次基础种子，
    # 随后才逐折设置种子，因此逐折种子的断言检查的是调用序列的末尾。重新编号
    # 不会影响最初的那次调用，这也正是规格为每次运行只记录一个种子、
    # 不逐折记录种子的原因：折编号对种子的贡献从未写入记录。
    """The whole path for one ungated site: the fold id in the split reaches the process
    RNG, so the same two windows numbered differently are fitted under different seeds.

    `latent_factors` is the site driven here because its runner takes its splits as an
    argument. `tabular_dl`, `deep_learning` and `darts_forecasting` seed identically at the
    top of their own fold loops.

    The run opens with one seeding of the base at `cv.py:558`, before any fold exists, and
    the per-fold seedings follow it - so the assertion is on the tail. That leading call is
    the thing a renumbering does NOT touch, and it is exactly why a spec records one seed
    per run and no per-fold one: the fold's contribution is never written down.
    """
    from utils.modeling import RANDOM_SEED

    dates = pl.date_range(datetime(2020, 1, 1), datetime(2020, 1, 20), "1d", eager=True)
    dataset = pl.DataFrame(
        [
            {
                "timestamp": timestamp,
                "symbol": f"S{symbol}",
                "value": float(symbol + date_index / 100),
                "return": float(symbol + date_index / 100),
            }
            for date_index, timestamp in enumerate(dates)
            for symbol in range(6)
        ]
    )

    def fake_cae(chars_train, returns_train, chars_val, returns_val, **_kwargs):
        del chars_train, returns_train, returns_val
        physical = chars_val[..., 0]
        return (
            {0: physical - 1.0, 5: physical},
            {"checkpoint_epochs": [0, 5], "converged": True},
        )

    monkeypatch.setitem(latent_cv._MODEL_RUNNERS, "cae", fake_cae)

    def _seeds_for(fold_ids: list[int]) -> list[int]:
        seen: list[int] = []
        monkeypatch.setattr(latent_cv, "seed_everything", seen.append)
        latent_cv.run_latent_factor_cv(
            panel_data=None,
            splits=[
                {
                    "fold": fold_id,
                    "train_start": dates[0],
                    "train_end": dates[14],
                    "val_start": dates[15],
                    "val_end": dates[19],
                }
                for fold_id in fold_ids
            ],
            models=["cae"],
            n_factors=1,
            n_epochs=5,
            model_kwargs={"cae": {"checkpoint_interval": 5}},
            save_dir=None,
            dataset=dataset,
            feature_names=["value"],
            label_col="return",
            device="cpu",
            num_threads=1,
            checkpoint_surface="fitted_state",
            use_cache=False,
        )
        return seen

    two_folds = _seeds_for([0, 1])
    renumbered = _seeds_for([3, 4])

    assert two_folds[0] == RANDOM_SEED, "the run-level seeding comes first and never moves"
    assert two_folds[-2:] == [RANDOM_SEED, RANDOM_SEED + 1]
    assert renumbered[-2:] == [RANDOM_SEED + 3, RANDOM_SEED + 4]


def test_the_numbering_the_seeds_read_is_the_one_the_generator_emits() -> None:
    # 中文说明
    # 这是耦合关系的另一面。`_assert_chronological` 拒绝未按从早到晚顺序编号的折集合，
    # 而 `tests/test_cv_splits.py` 确保生成器按这一顺序输出
    # `0..n-1`。这里说明拒绝其他编号方式的原因及更改编号的代价：
    # 该检查所保护的编号就是推导种子所用的整数。因此，更改编号意味着必须重新拟合
    # `tabular_dl`、`latent_factors`、`deep_learning`、`darts_forecasting` 以及所有缩减了训练样本的运行，
    # 仅给已存储的运行结果换个编号并不等价。
    """The other half of the coupling. `_assert_chronological` refuses a fold set that is
    not numbered oldest first, and `tests/test_cv_splits.py` pins that the generator emits
    `0..n-1` in that order. Here that refusal is stated as what it costs: the id it
    protects is the integer the seed is derived from, so a numbering change is a refit of
    `tabular_dl`, `latent_factors`, `deep_learning`, `darts_forecasting` and every reduced
    run, not a relabelling of stored ones.
    """
    from utils.cv_splits import _assert_chronological

    oldest_first = [
        {"fold": index, "val_start": datetime(2020, 1, 1 + index), "val_end": datetime(2020, 2, 1)}
        for index in range(3)
    ]
    _assert_chronological(oldest_first)
    assert [fold_seed(42, split["fold"]) for split in oldest_first] == [42, 43, 44]

    newest_first = [
        {"fold": index, "val_start": datetime(2020, 1, 3 - index), "val_end": datetime(2020, 2, 1)}
        for index in range(3)
    ]
    with pytest.raises(RuntimeError, match="oldest first"):
        _assert_chronological(newest_first)

    reversed_ids = [{**split, "fold": 2 - split["fold"]} for split in oldest_first]
    with pytest.raises(RuntimeError, match="fold ids"):
        _assert_chronological(reversed_ids)
