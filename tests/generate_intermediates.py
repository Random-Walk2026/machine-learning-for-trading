#!/usr/bin/env python3
# 中文说明
# 为 test-data 仓库生成流水线中间产物。
#
# 使用 Papermill 和测试用的参数覆盖配置，将全部 9 个案例研究的流水线运行至指定阶段，
# 并将输出保存到指定目录。
#
# 这些输出会提交到 ml4t/third-edition-test-data，以便后续章节（第 11 章及以后）
# 直接读取预先计算好的标签、特征和预测结果，
# 无需重新运行整条流水线。
#
# 用法：
#     cd ~/ml4t/third_edition/code
#     ML4T_DATA_PATH=~/ml4t/test-data/data     uv run python tests/generate_intermediates.py         --output ~/ml4t/test-data/intermediates
#
#     # 仅运行到特征生成阶段（阶段 01-03）
#     uv run python tests/generate_intermediates.py         --output ~/ml4t/test-data/intermediates         --through-stage 3
#
#     # 包含深度学习阶段（较慢）
#     uv run python tests/generate_intermediates.py         --output ~/ml4t/test-data/intermediates         --through-stage 12 --no-skip-dl
#
# 只有为每个指定案例研究的每个阶段都生成了产物，退出状态码才为 0。
# 如果某个阶段失败，或者某个流水线阶段（01-05）被
# ``tests/overrides.yaml`` 标记为 ``skip``，导致其下游产物均未重新生成，
# 程序都会以状态码 1 退出。此时，测试夹具中保留的仍是先前运行写入的内容，
# 看似刚刚构建，实际已经过时。使用 ``--ignore-skips`` 仍会运行这些阶段。
# 设置跳过标记是为了让有时限的 CI 作业按时完成，
# 而生成夹具没有这样的时间限制。
"""Generate pipeline intermediates for the test-data repo.

Runs all 9 case study pipelines through specified stages
via Papermill with test overrides, capturing outputs to the specified directory.

The outputs are committed to ml4t/third-edition-test-data so that downstream
chapters (Ch11+) can read pre-computed labels/features/predictions without
re-running the full pipeline.

Usage:
    cd ~/ml4t/third_edition/code
    ML4T_DATA_PATH=~/ml4t/test-data/data \
    uv run python tests/generate_intermediates.py \
        --output ~/ml4t/test-data/intermediates

    # Run only through features (stages 01-03)
    uv run python tests/generate_intermediates.py \
        --output ~/ml4t/test-data/intermediates \
        --through-stage 3

    # Include DL stages (slow)
    uv run python tests/generate_intermediates.py \
        --output ~/ml4t/test-data/intermediates \
        --through-stage 12 --no-skip-dl

Exit status is 0 only when every stage of every requested case study was
generated. A stage that failed, and a pipeline stage (01-05) that
``tests/overrides.yaml`` marks ``skip`` so that nothing downstream of it is
regenerated, both exit 1: the fixture then holds whatever an earlier run wrote,
which is a stale fixture that looks freshly built. ``--ignore-skips`` runs those
stages anyway - the skips exist to keep the timed CI job inside its budget, and
generation has no budget to protect.
"""

import argparse
import json
import os
import re
import shutil
import sys
import time
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path

try:
    from tests.fixture_registry import prune_stale_training_runs, unbacktested_populations
    from tests.pm_helpers import get_overrides, invocations_for, run_notebook
    from tests.preset_patches import _patch_presets_for_testing, _trim_label_configs
except ModuleNotFoundError:
    from fixture_registry import prune_stale_training_runs, unbacktested_populations
    from pm_helpers import get_overrides, invocations_for, run_notebook
    from preset_patches import _patch_presets_for_testing, _trim_label_configs

REPO_ROOT = Path(__file__).parent.parent

CASE_STUDIES = [
    "etfs",
    "crypto_perps_funding",
    "nasdaq100_microstructure",
    "sp500_equity_option_analytics",
    "us_firm_characteristics",
    "fx_pairs",
    "cme_futures",
    "sp500_options",
    "us_equities_panel",
]

# 启用 --skip-dl 时要跳过的阶段名称模式（深度学习、潜在因子和因果推断阶段的计算量较大）
DL_STAGE_PATTERNS = re.compile(
    r"\d{2}_("
    r"dl_|deep_learning|tabular_dl|latent_factors|pca|ipca|cae|sdf|sae|"
    r"autoencoder|term_structure_pca|causal_dml"
    r")"
)


# ---------------------------------------------------------------------------
# 配置初始化——复用 conftest.py 中 seeded_output_dir 的逻辑
# ---------------------------------------------------------------------------

# _patch_presets_for_testing 及其读取的 _TEST_PRESET_PATCHES
# 从 tests/preset_patches.py 导入，不在此处重复定义。如果用于缩减工作量的配置表
# 有两份副本，只要一份得到修正，另一份没有同步更新，
# 两者就会出现偏差（例如对 IPCA 的 factor_ridge/gamma_ridge 正则化参数的修正），
# 导致生成器在没有提示的情况下按过时的值重新生成测试夹具。


def seed_configs(output_dir: Path, case_studies: Iterable[str] = CASE_STUDIES) -> None:
    # 中文说明
    # 将案例研究配置和全局模型预设复制到 output_dir。
    #
    # 这里复用 conftest.py 中 seeded_output_dir 测试夹具的逻辑，以便
    # 通过 generate_intermediates.py 执行的笔记本能找到修补后的配置。
    #
    # 只为 ``case_studies`` 初始化配置。过去，无论指定的运行范围如何，都会初始化全部九个案例研究，
    # 以至于仅运行一次 ``--case-studies cme_futures``，就改写了其他八个案例研究中
    # 已纳入版本控制的 51 个文件。这样一来，智能体要重新生成自己的测试夹具，
    # 就不可避免地会改动不归它管理的已提交内容。
    """Copy case study configs and global model presets into output_dir.

    Replicates the logic of conftest.py's seeded_output_dir fixture so that
    notebooks executed via generate_intermediates.py find patched configs.

    Only ``case_studies`` are seeded. Seeding all nine regardless of what the run
    was scoped to rewrote 51 tracked files under eight other case studies from a
    single ``--case-studies cme_futures`` run, so an agent could not regenerate
    its own fixture without touching committed state it does not own.
    """
    cs_root = REPO_ROOT / "case_studies"

    # 复制各案例研究的配置文件（setup.yaml、训练选项清单、回测预设等）
    for cs_id in case_studies:
        src_config_dir = cs_root / cs_id / "config"
        if not src_config_dir.exists():
            continue
        dst_config_dir = output_dir / cs_id / "config"
        if dst_config_dir.exists():
            shutil.rmtree(dst_config_dir)
        shutil.copytree(src_config_dir, dst_config_dir)
        _trim_label_configs(dst_config_dir)

    # 复制全局模型预设，以便 load_configs() 能找到它们。
    # load_configs() 在 {case_dir.parent}/config/{model_type}/*.yaml 查找预设
    #
    # 与上面各案例研究的配置一样，每次运行都刷新全局模型预设。以前以
    # `not dst.exists()` 为条件，只会在目录树尚无 config/ 时复制一次，
    # 以后便不再复制，因此首次生成后新增或修改的预设始终不会进入测试夹具。
    # 2026-09-06 重新生成时，sp500_options/06_linear 失败，报错为
    # `Preset not found: lasso_f0.5.yaml`。该文件自初次发布起就位于 case_studies/config/lasso/，
    # 但测试夹具只包含首次写入 config/ 时已有的五个 `lasso_a*` 预设。
    #
    # 刷新全局模型预设不会引发逐个处理案例研究的循环所防范的归属问题。
    # 这些预设由全部九个案例研究共享，并非本次指定的案例研究独有。
    # 因此，即使限定了运行范围，也应使它们与源配置保持一致，
    # 这样做不会改写其他案例研究独有的内容。
    global_config_src = cs_root / "config"
    global_config_dst = output_dir / "config"
    if global_config_src.exists():
        if global_config_dst.exists():
            shutil.rmtree(global_config_dst)
        shutil.copytree(
            global_config_src,
            global_config_dst,
            ignore=shutil.ignore_patterns("__pycache__"),
        )
        _patch_presets_for_testing(global_config_dst)

    # 显示文字：已将配置写入 `{output_dir}`，适用的案例研究：`{', '.join(case_studies)}`
    print(f"Seeded configs into {output_dir} for: {', '.join(case_studies)}")


def discover_stages(cs_dir: Path, through_stage: int, skip_dl: bool) -> list[Path]:
    # 中文说明
    # 自动查找案例研究目录中的流水线阶段。
    #
    # 返回按顺序排列的 .py 笔记本路径列表，直至指定编号的阶段（含该阶段）。
    # 当 skip_dl 为 True 时，跳过深度学习、潜在因子和因果推断阶段。
    """Auto-discover pipeline stages in a case study directory.

    Returns sorted list of .py notebook paths up through the specified stage number.
    Skips DL/latent/causal stages when skip_dl is True.
    """
    stages = []
    for notebook in sorted(cs_dir.glob("[0-9][0-9]_*.py")):
        if notebook.name.startswith("_"):
            continue

        stage_num = int(notebook.stem[:2])
        if stage_num > through_stage:
            continue

        if skip_dl and DL_STAGE_PATTERNS.match(notebook.stem):
            continue

        stages.append(notebook)

    return stages


# 这里的流水线阶段负责构建产物，训练运行通过 sha256 锁定所用产物的版本。
# 在这些阶段之后，各阶段都会登记使用这些产物拟合模型的训练运行。
# 由于不同案例研究的分界点编号并不一致，代码根据不含扩展名的文件名来识别分界点。
# `us_firm_characteristics` 没有基于模型的特征阶段，
# 从 `05_linear` 开始登记训练运行，其他八个案例研究则从 `06_linear` 开始。
PIPELINE_STAGE_STEMS = re.compile(
    r"\d{2}_(feasibility_analysis|labels|financial_features|model_based_features|evaluation)$"
)


def registers_training_runs(notebook: Path) -> bool:
    # 中文说明
    # 判断该阶段是否负责登记训练运行，而非构建训练输入。
    """Whether this stage registers training runs, rather than building their inputs."""
    return PIPELINE_STAGE_STEMS.match(notebook.stem) is None


# 生成过程中一个阶段可能出现的最终状态。脚本以前没有为 `incomplete` 这种情况命名：
# 该阶段没有运行，其下游阶段也都无法运行，
# 因此磁盘上的测试夹具仍是先前运行留下的内容。
# 正是因为把这种情况计为跳过，按默认设置重新生成时才会报告成功，
# 尽管 cme_futures 的阶段 04-08 没有生成任何产物。
OK = "ok"
FAILED = "failed"
SKIPPED = "skipped"
INCOMPLETE = "incomplete"
NOT_RUN = "not_run"

# 只有每个阶段都已运行，或虽已跳过但没有导致任何下游产物未能构建，
# 才能说此次运行生成了预期的测试夹具。
EARNS_NONZERO_EXIT = (FAILED, INCOMPLETE)


def resolve_case_studies(requested: Iterable[str]) -> list[str]:
    # 中文说明
    # 返回指定的案例研究，拒绝任何不对应实际案例研究的名称。
    #
    # 过去，没有匹配项的名称会被跳过，也不会记入 ``results``，
    # 因此失败计数仍为零，程序以状态码 0 退出。一个拼写错误就可能让一次
    # 什么也没生成的运行显示为成功。
    """Return the requested case studies, rejecting any name that is not one.

    A name that matches nothing used to be skipped without entering ``results``,
    so the failure count stayed zero and the run exited 0 - a typo produced a
    green run that generated nothing.
    """
    requested = list(requested)
    unknown = [name for name in requested if name not in CASE_STUDIES]
    if unknown:
        raise ValueError(
            f"unknown case study {', '.join(sorted(unknown))} - "
            f"choose from {', '.join(CASE_STUDIES)}"
        )
    return requested


def exit_code(results: dict[str, str]) -> int:
    # 中文说明
    # 只有所有指定案例研究的每个阶段都已完成或可跳过且不影响下游构建时，才返回 0。
    """0 only when every stage of every requested case study is accounted for."""
    return 1 if any(v in EARNS_NONZERO_EXIT for v in results.values()) else 0


def main():
    parser = argparse.ArgumentParser(description="Generate pipeline intermediates for CI")
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output directory for intermediates",
    )
    parser.add_argument(
        "--case-studies",
        nargs="+",
        default=CASE_STUDIES,
        help="Case studies to run (default: all)",
    )
    parser.add_argument(
        "--through-stage",
        type=int,
        default=8,
        help="Run stages up to this number (default: 8 = through GBM for all case studies including sp500_options/08_gbm)",
    )
    parser.add_argument(
        "--skip-dl",
        action="store_true",
        default=True,
        help="Skip DL/latent/causal stages (default: True)",
    )
    parser.add_argument(
        "--no-skip-dl",
        action="store_false",
        dest="skip_dl",
        help="Include DL/latent/causal stages",
    )
    parser.add_argument(
        "--ignore-skips",
        action="store_true",
        help=(
            "Run stages that overrides.yaml marks skip. Those skips exist to keep the "
            "timed CI job inside its budget; generation has no such budget and its whole "
            "purpose is to produce the artifact that job then consumes."
        ),
    )
    args = parser.parse_args()

    try:
        case_studies = resolve_case_studies(args.case_studies)
    except ValueError as exc:
        parser.error(str(exc))

    output_dir = args.output.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    # 将配置（setup.yaml、标签配置、模型预设）写入输出目录，
    # 以便设置 ML4T_OUTPUT_DIR 后，笔记本能找到修补后的配置。
    # 仅处理指定的案例研究，参见 seed_configs。
    seed_configs(output_dir, case_studies)

    # 设置 ML4T_OUTPUT_DIR，使流水线的所有输出都写入指定的输出目录
    os.environ["ML4T_OUTPUT_DIR"] = str(output_dir)
    os.environ["MPLBACKEND"] = "Agg"
    os.environ["PLOTLY_RENDERER"] = "json"

    results = {}
    total_start = time.time()

    # 记录测试夹具中已有的模型群组，以便汇总时只列出
    # 本次运行新增的群组，而不列出找到的全部群组。
    populations_before = {
        cs: {
            population["population_hash"]
            for population in unbacktested_populations(output_dir / cs)
        }
        for cs in case_studies
    }

    for cs in case_studies:
        cs_dir = REPO_ROOT / "case_studies" / cs
        if not cs_dir.exists():
            # resolve_case_studies 已验证该名称有效，因此是目录缺失，而非名称拼错。
            # 这个案例研究不会生成任何产物，
            # 本次运行也就没有完成指定的任务。
            # 显示文字：未完成 `{cs}`：找不到目录
            print(f"\nINCOMPLETE {cs}: directory not found")
            results[cs] = INCOMPLETE
            continue

        stages = discover_stages(cs_dir, args.through_stage, args.skip_dl)
        if not stages:
            # 显示文字：未完成 `{cs}`：截至阶段 `{args.through_stage}`，未找到任何阶段
            print(f"\nINCOMPLETE {cs}: no stages found through stage {args.through_stage}")
            results[cs] = INCOMPLETE
            continue

        print(f"\n{'=' * 60}")
        # 显示文字：案例研究：`{cs}`（共 `{len(stages)}` 个阶段）
        print(f"Case study: {cs} ({len(stages)} stages)")
        print(f"{'=' * 60}")

        cs_failed = False
        pruned = False
        for notebook in stages:
            stage = notebook.stem

            if cs_failed:
                # 显示文字：`{stage}`：未运行（此前有阶段未完成）
                print(f"  {stage}: NOT RUN (an earlier stage did not complete)")
                results[f"{cs}::{stage}"] = NOT_RUN
                continue

            # 此时测试夹具自身的产物已经定稿，这是针对这些产物登记训练运行前的最后时机。
            # 阶段 01-05 刚刚重写了 `features/` 和 `labels/`，
            # 因此登记表中任何锁定旧版产物的训练运行，所描述的模型群组都已不在当前夹具中。
            # 版本一致性检查会阻止即将运行的阶段加入这个群组。
            # 2026-09-07，sp500_options 和 us_equities_panel 的 `06_linear`
            # 正是因此而中止。
            if not pruned and registers_training_runs(notebook):
                pruned = True
                summary = prune_stale_training_runs(output_dir / cs)
                dropped = summary.get("training_runs_pruned", 0)
                if dropped:
                    example = summary["example"]
                    pins = ", ".join(
                        f"{name}={sha[:12]}" for name, sha in example["absent_pins"].items()
                    )
                    rows = ", ".join(
                        f"{table} {count}" for table, count in sorted(summary["deleted"].items())
                    )
                    # 显示文字：已清理 `{dropped}` 条训练运行记录，这些运行使用了当前测试夹具已不再提供的产物进行拟合（例如，`{example['training_hash'][:12]}` 锁定了 `{pins}`）
                    print(
                        f"  pruned {dropped} training run(s) fitted on artifacts this fixture "
                        f"no longer ships (e.g. {example['training_hash'][:12]} pinned {pins})"
                    )
                    # 显示文字：已删除的行：`{rows}`
                    print(f"    rows removed: {rows}")
                if summary.get("run_dirs_removed"):
                    dirs = ", ".join(
                        f"{subdir} {count}"
                        for subdir, count in sorted(summary["run_dirs_removed"].items())
                    )
                    # 显示文字：已删除登记表中没有任何记录引用的 run_log 目录：`{dirs}`
                    print(f"  removed run_log directories no registry row names: {dirs}")

            rel_path = notebook.relative_to(REPO_ROOT).with_suffix("")
            overrides = get_overrides(str(rel_path))

            # 除非操作者要求运行整条流水线，否则按覆盖配置的指示跳过相应阶段。
            # 有时限的 CI 作业和此生成器都会读取 overrides.yaml 中的 `skip`，
            # 但两者对跳过阶段的需求不同：CI 作业需要控制运行时间，
            # 而生成器需要生成该作业随后使用的产物。
            if overrides.get("skip") and not args.ignore_skips:
                reason = overrides.get("skip_reason", "marked skip")
                stage_num = int(stage[:2])
                # 只要一个流水线阶段（01-05）没有运行，当前案例研究的所有后续阶段就都无法构建，
                # 因此测试夹具会保留上次运行写入的内容。
                # 这表示本次生成未完成，不能仅记为跳过，
                # 退出状态码必须反映这一点。
                if stage_num <= 5:
                    # 显示文字：`{stage}`：未完成，已按覆盖配置跳过（`{reason}`）
                    print(f"  {stage}: INCOMPLETE, skipped by overrides ({reason})")
                    # 显示文字：该阶段的所有下游产物均未重新生成，测试夹具仍保留着
                    print("    Nothing downstream of it is regenerated; the fixture keeps")
                    # 显示文字：先前运行留在磁盘上的内容。使用 --ignore-skips 重新运行，
                    print("    whatever an earlier run left on disk. Re-run with --ignore-skips")
                    # 显示文字：即可忽略跳过标记并生成相应产物。
                    print("    to generate it anyway.")
                    results[f"{cs}::{stage}"] = INCOMPLETE
                    cs_failed = True
                else:
                    print(f"  {stage}: SKIP ({reason})")
                    results[f"{cs}::{stage}"] = SKIPPED
                continue

            timeout = overrides.get("timeout", 300)

            # 执行条目声明的每一次调用，不能只执行第一次。如果 CI 针对每个标签各运行一次笔记本，
            # 生成夹具时也必须针对每个标签各运行一次。否则，夹具中只有一个标签的数据行，
            # 而使用它的作业要测试五个标签，其中四个会因找不到数据而失败，
            # 问题出在夹具上，而非笔记本本身。汇总时每次调用各占一行，
            # 因此即使五次调用中只有四次生成了产物，也能看出是哪四次。
            for run in invocations_for(overrides, key=str(rel_path)):
                named = stage if run.id is None else f"{stage}[{run.id}]"
                print(f"  {named}: running...", end="", flush=True)
                start = time.time()

                result = run_notebook(
                    py_path=notebook,
                    parameters=run.parameters,
                    timeout=timeout,
                    output_dir=output_dir,
                    research_preview=False,
                )

                elapsed = time.time() - start

                if result["status"] == "ok":
                    # 显示文字：成功（`{elapsed:.0f}` s）
                    print(f" OK ({elapsed:.0f}s)")
                    results[f"{cs}::{named}"] = OK
                else:
                    # 显示文字：失败（`{elapsed:.0f}` s）
                    print(f" FAILED ({elapsed:.0f}s)")
                    # 显示文字：错误：`{result['error']}`
                    print(f"    Error: {result['error']}")
                    results[f"{cs}::{named}"] = FAILED
                    cs_failed = True

    total_elapsed = time.time() - total_start

    # 如果一个模型群组的所有成员都没有回测结果，`14_backtest` 就会将其视为空排名。
    # 在公开的 #849 之前，这种情况会触发 `ZeroDivisionError`。
    # 模型阶段声明群组，而回测从阶段 14 才开始，
    # 所以 `--through-stage 8` 必然会留下这样的群组。生成器可以当场报告这种情况，
    # 以免等到测试夹具提交十五分钟后，
    # 才由下一次 CI 运行报告。
    # 只报告本次运行新增的群组。九套已提交的夹具中，有八套已经包含这种状态的群组，
    # 每次都将它们全部列出只会产生干扰。test-data 的提交 4db8572f
    # 就是在一次运行创建了这样的群组后产生的。
    unbacked = {}
    for cs in case_studies:
        added = [
            population
            for population in unbacktested_populations(output_dir / cs)
            if population["population_hash"] not in populations_before.get(cs, set())
        ]
        if added:
            unbacked[cs] = added
    if unbacked:
        print(f"\n{'=' * 60}")
        # 显示文字：本次运行发布了一个所有成员均未经回测的模型群组
        print("This run published a population with no backtested member")
        print(f"{'=' * 60}")
        # 显示文字：`14_backtest` 只对当前有效的群组成员进行基准排名，因此
        print("  `14_backtest` scopes its baseline ranking to the members in force, so it")
        # 显示文字：这套测试夹具中没有可参与排名的成员，程序拒绝继续。回测阶段
        print("  has nothing to rank against this fixture and refuses. The backtest stages")
        # 显示文字：从编号 14 开始，本次运行尚未到达这些阶段。请运行这些阶段并将结果写入
        print("  are numbers 14 and up, which this run did not reach. Either run them into")
        # 显示文字：测试夹具，否则请勿提交这些模型群组。
        print("  the fixture, or do not commit these populations.")
        for cs, populations in sorted(unbacked.items()):
            for population in populations:
                # 显示文字：`{cs}`：`{population['name']}`（`{population['members']}` 个成员，其中 0 个已回测）
                print(
                    f"  {cs}: {population['name']} "
                    f"({population['members']} member(s), 0 backtested)"
                )

    # 汇总
    print(f"\n{'=' * 60}")
    # 显示文字：汇总（总耗时 `{total_elapsed:.0f}` s）
    print(f"Summary ({total_elapsed:.0f}s total)")
    print(f"{'=' * 60}")
    counts = {
        state: sum(1 for v in results.values() if v == state)
        for state in (OK, FAILED, INCOMPLETE, SKIPPED, NOT_RUN)
    }
    # 显示文字：成功：`{counts[OK]}`  失败：`{counts[FAILED]}`  未完成：`{counts[INCOMPLETE]}`  已跳过：`{counts[SKIPPED]}`  未运行：`{counts[NOT_RUN]}`
    print(
        f"  OK: {counts[OK]}  Failed: {counts[FAILED]}  Incomplete: {counts[INCOMPLETE]}  "
        f"Skipped: {counts[SKIPPED]}  Not run: {counts[NOT_RUN]}"
    )

    for state, heading in ((FAILED, "Failed stages"), (INCOMPLETE, "Incomplete units")):
        if counts[state]:
            print(f"\n{heading}:")
            for k, v in results.items():
                if v == state:
                    print(f"  - {k}")

    # 显示输出大小及其在本次运行中的变化。测试夹具存储在 Git 中，未经缩减的生产数据可能在没有提示的情况下写入其中：
    # 重新生成 cme_futures 的阶段 03 时，原有的特征产物包含 86,110 行，覆盖 8 个品种，大小为 19.5 MB，
    # 却被替换为包含 310,947 行、覆盖 30 个品种、大小为 75.9 MB 的特征产物。
    # 新产物的内容摘要与生产版本完全相同，
    # 而整个运行过程对此没有任何提示。是否需要这样的增长，应由使用者判断，
    # 但只有程序报告了变化，使用者才能作出判断。
    metadata_path = output_dir / "_metadata.json"
    previous = {}
    if metadata_path.is_file():
        try:
            previous = json.loads(metadata_path.read_text()).get("size_mb_by_case_study", {})
        except (OSError, json.JSONDecodeError):
            previous = {}

    total_bytes = sum(f.stat().st_size for f in output_dir.rglob("*") if f.is_file())
    sizes = {
        cs: round(
            sum(f.stat().st_size for f in (output_dir / cs).rglob("*") if f.is_file()) / 1e6, 1
        )
        for cs in case_studies
        if (output_dir / cs).is_dir()
    }
    # 显示文字：输出：`{output_dir}`（`{total_bytes / 1000000.0:.1f}` MB）
    print(f"\nOutput: {output_dir} ({total_bytes / 1e6:.1f} MB)")
    for cs, size in sizes.items():
        before = previous.get(cs)
        if before is None:
            print(f"  {cs}: {size:.1f} MB")
        else:
            change = size - before
            factor = f", {size / before:.1f}x" if before else ""
            print(f"  {cs}: {before:.1f} -> {size:.1f} MB ({change:+.1f} MB{factor})")

    # 写入元数据，用于跟踪产物是否过时
    metadata = {
        "generated_at": datetime.now(UTC).isoformat(),
        "through_stage": args.through_stage,
        "skip_dl": args.skip_dl,
        "results": results,
        "total_seconds": round(total_elapsed),
        "size_mb": round(total_bytes / 1e6, 1),
        "size_mb_by_case_study": sizes,
        "populations_with_no_backtested_member": {
            cs: [population["name"] for population in populations]
            for cs, populations in sorted(unbacked.items())
        },
    }
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Metadata: {metadata_path}")

    # 如果某个阶段失败或被跳过，上次运行写入的内容就会原样保留，
    # 此时以状态码 0 退出会报告成功，尽管测试夹具集中仍有过时的产物。
    # sp500_options 的时序产物正是这样在缺少 `fold` 列的情况下交付的：
    # 该阶段运行超时，但封装脚本即使启用了 `set -e`，
    # 也没有检测到任何错误。
    return exit_code(results)


if __name__ == "__main__":
    sys.exit(main())
