# 中文说明
# 测试模型笔记本在隔离环境中能否生成正确的注册记录。
#
# 在隔离环境中以最小参数配置运行各案例的模型笔记本（阶段 >= 06）。
# 通过符号链接读取生产数据，所有写入内容（registry.db、预测结果、
# 结果 JSON）均存入临时目录。
#
# 测试绝不会打开或改动生产注册库。
#
# 设计：
#     1. 会话级测试夹具创建临时目录，并通过符号链接接入只读数据
#     2. 通过 Papermill 运行每个笔记本，大幅调低参数值
#     3. ML4T_OUTPUT_DIR 将通过 get_case_study_dir() 进行的所有写入重定向到临时目录
#     4. 每次运行后查询测试用 registry.db，检查是否存在预期记录
#
# 测试旨在覆盖代码路径，不评估模型质量。参数取值尽可能小，
# 同时仍能走完训练→注册→预测的完整流程，并生成有效的横截面指标：
# MAX_SYMBOLS=5，MAX_FOLDS=2，N_EPOCHS=2，
# NUM_BOOST_ROUND=20。
#
# 用法：
#     # 所有模型笔记本（~15-20 分钟）
#     uv run pytest tests/test_model_registry.py -v
#
#     # 指定案例
#     uv run pytest tests/test_model_registry.py -v -k "crypto_perps_funding"
#
#     # 所有案例中的指定模型族
#     uv run pytest tests/test_model_registry.py -v -k "06_linear"
#
#     # 单个笔记本
#     uv run pytest tests/test_model_registry.py -v -k "etfs and 06_linear"
#
#     # 试运行：查看将测试哪些笔记本
#     uv run pytest tests/test_model_registry.py --collect-only
"""Test model notebooks produce correct registry entries in isolation.

Runs each case study model notebook (stage >= 06) with minimal parameters
in an isolated environment. Production data is read via symlinks; all
writes (registry.db, predictions, results JSON) go to a temp directory.

The production registry is NEVER opened or touched.

Design:
    1. Session fixture creates temp dir with symlinked read-only data
    2. Each notebook runs via Papermill with aggressive param reduction
    3. ML4T_OUTPUT_DIR redirects all get_case_study_dir() writes to temp
    4. After each run, query the test registry.db for expected entries

The goal is code-path coverage, not model quality. Params are set to the
minimum that still exercises the training→register→predict loop and produces
valid cross-sectional metrics: MAX_SYMBOLS=5, MAX_FOLDS=2, N_EPOCHS=2,
NUM_BOOST_ROUND=20.

Usage:
    # All model notebooks (~15-20 min)
    uv run pytest tests/test_model_registry.py -v

    # Specific case study
    uv run pytest tests/test_model_registry.py -v -k "crypto_perps_funding"

    # Specific model family across all case studies
    uv run pytest tests/test_model_registry.py -v -k "06_linear"

    # Single notebook
    uv run pytest tests/test_model_registry.py -v -k "etfs and 06_linear"

    # Dry run — see what would be tested
    uv run pytest tests/test_model_registry.py --collect-only
"""

import sqlite3
from pathlib import Path

import pytest

from tests.pm_helpers import (
    STAGE_RE,
    get_overrides,
    gpu_skip_reason,
    resolved_registry_path,
    run_notebook,
    stage_sort_key,
)

REPO_ROOT = Path(__file__).parent.parent
PROD_CS_DIR = REPO_ROOT / "case_studies"

# 按规模从小到大排列，以便更快获得反馈
CASE_STUDIES = [
    "crypto_perps_funding",
    "fx_pairs",
    "cme_futures",
    "etfs",
    "sp500_options",
    "nasdaq100_microstructure",
    "sp500_equity_option_analytics",
    "us_firm_characteristics",
    "us_equities_panel",
]

# 存放生产流水线产物的目录（只读）。
# 在测试输出目录中创建指向这些目录的符号链接，供模型笔记本读取。
# 其余目录（run_log/、results/、models/）均新建，用于写入。
_READ_ONLY_DIRS = {"config", "features", "labels"}

# 模型笔记本的最小阶段编号
_MODEL_STAGE_MIN = 6
_MODEL_STAGE_MIN_BY_CASE = {"us_firm_characteristics": 5}

# 非模型笔记本（回测、策略、诊断）的后缀。
# 这些笔记本依赖上游预测，应单独测试。
_EXCLUDED_SUFFIXES = frozenset(
    {
        "backtest",
        "backtest_sweep",
        "backtest_analysis",
        "portfolio_management",
        "costs",
        "risk_management",
        "model_analysis",
        "strategy_analysis",
        "synthesis",
        "ic_diagnostic",
        "prediction_ingestion",
    }
)

# 潜在因子模型需要的标的比其他模型族更多，因为提取因子时，
# 横截面必须足够宽，才能构建所需的协方差矩阵。
_LATENT_FACTOR_SUFFIXES = frozenset(
    {
        "latent_factors",
        "pca",
        "ipca",
        "sdf",
        "cae",
        "sae",
        "term_structure_pca",
    }
)
_LATENT_FACTOR_OVERRIDES = {
    "MAX_SYMBOLS": 10,
    "N_FACTORS": 3,
}

# 数据稀疏（月频）的案例需要更多标的，
# 才能为交叉验证划分提供足够的观测值。
_SPARSE_DATA_CASE_STUDIES = frozenset({"us_firm_characteristics"})
_SPARSE_DATA_OVERRIDES = {"MAX_SYMBOLS": 20}

# 覆盖代码路径所需的最小参数配置。各模型族和稀疏数据的默认设置
# 在此基础上调整，单个笔记本的覆盖设置优先级最高。
_QUICK_PARAMS = {
    "MAX_SYMBOLS": 5,
    "MAX_FOLDS": 2,
    "N_EPOCHS": 2,
    "NUM_BOOST_ROUND": 20,
    "BATCH_SIZE": 64,
    "LOOKBACK": 24,  # PatchTST 要求 lookback + stride >= patch_len（≥8），取 24 可留出余量
    "MAX_SAMPLES": 1000,
    "CV_FOLDS": 2,
    "N_PLACEBO": 3,
    "N_FACTORS": 2,
    "FORCE_RETRAIN": True,
}

# 已知使用 register=True 的模型后缀（training_runs + prediction_sets）。
# 按 NN_ 前缀之后的后缀匹配，因为各案例中的笔记本编号不同
# （例如，causal_dml 在不同案例中的编号可能为 10、11、12
# 或 13）。
# 生成依据：grep -l "register=True" case_studies/*/[0-9][0-9]_*.py
_REGISTERING_SUFFIXES = frozenset(
    {
        "linear",
        "gbm",
        "tabular_dl",
        "dl_lstm",
        "dl_patchtst",
        "dl_tsmixer",
        "dl_nlinear",
        "dl_tcn",
        "dl_weekly",
        # 注意：causal_dml 笔记本将记录写入 ``causal_runs``（DML 效应
        # 估计值），而非 ``training_runs``，因此特意将它们排除在
        # 此集合之外。同样，``NN_latent_factors`` 是一个简单的索引笔记本，
        # 只展示已注册的最佳因子 IC。各因子模型
        # 使用各自子笔记本的文件名主体注册（pca/ipca/sdf/cae/sae，
        # 见下文）。这两类笔记本仍会执行，只跳过检查训练运行是否注册的
        # 断言。
        "ipca",
        "pca",
        "sdf",
        "cae",
        "sae",
        "lstm",
        "patchtst",
        "conditional_autoencoder",
        "stochastic_discount_factor",
        "supervised_autoencoder",
    }
)


# 在每个案例中，执行注册的笔记本都会记录自身的文件名主体（不含扩展名）。这里曾有一份映射，
# 列出了四个例外：这些笔记本记录的是模型名称，也就是迁移前
# `run_case_study_model(..., notebook=f"dl_{MODEL}")` 写入的值。这四个笔记本后来都
# 迁移到了研究接口，现在记录的是文件名主体。因此，所有注册库都已不再保存映射中预期的值，
# 即使运行完全成功，这条断言也会失败。以下是正式注册库在
# 2026-09-02 的实测结果：
#
# cme_futures  09_dl_lstm     2026-08-30   （原先预期写入 `dl_lstm`）
# etfs         10_dl_tsmixer  2026-08-28   （2026-08-24 写入 `dl_tsmixer`，之后写入文件名主体）
# sp500_options 09a_lstm      2026-09-01   （原先预期写入 `dl_lstm`）
# sp500_options 09b_patchtst  2026-09-01   （原先预期写入 `dl_patchtst`）
#
# 设置这一列是为了说明哪一个笔记本生成了该行记录，文件名主体正好能回答这个问题。
# 模型名称做不到这一点，因为不同案例中的两个笔记本会拟合同一个
# 模型。不要恢复这份映射。如果某个笔记本不再记录自身的文件名主体，那才是需要修复的问题。


def _quick_parameters(
    case_study: str,
    stage: str,
    override_params: dict,
) -> tuple[dict, str]:
    parameters = dict(_QUICK_PARAMS)

    stage_match = STAGE_RE.match(stage)
    suffix = stage[len(stage_match.group(0)) :] if stage_match else stage
    if suffix in _LATENT_FACTOR_SUFFIXES:
        parameters.update(_LATENT_FACTOR_OVERRIDES)
    if case_study in _SPARSE_DATA_CASE_STUDIES:
        parameters.update(_SPARSE_DATA_OVERRIDES)
    # FORCE_RETRAIN 是训练类模型使用的控制参数，因果模型没有对应参数。每次因果运行都由其请求标识，
    # 因此 `fx_pairs/11_causal_dml` 和
    # `sp500_equity_option_analytics/12_causal_dml` 一旦收到值为 True 的该参数，就会抛出异常：“相同且已完成的因果请求会被
    # 复用；要重新拟合，请更改请求。”九个因果笔记本中，只有这两个声明了该参数。
    # 只要能访问案例阶段 01-05 的产物，注入该参数就会导致这两个笔记本失败。
    # 凡是用 --case-study 创建的维护者工作树都能访问这些产物，
    # 而新建的工作树会更早跳过测试，因此从未暴露这个问题。在应用
    # override_params 之前移除该参数，需要它的笔记本仍可在 overrides.yaml 中重新指定。
    if suffix == "causal_dml":
        parameters.pop("FORCE_RETRAIN", None)
    parameters.update(override_params)
    return parameters, suffix


def test_a_causal_notebook_is_not_asked_to_force_a_retrain() -> None:
    # 中文说明
    # 该控制参数供训练类模型使用，因果模型没有对应参数。
    #
    # 绑定 FORCE_RETRAIN 的两个因果笔记本都会在收到该参数时抛出异常，而不按其值执行，因此
    # 注入默认值曾导致它们在第 6 个单元格中止，此时尚未开始拟合。笔记本仍可通过
    # 自身的覆盖设置重新启用该参数，因此这里检查的是默认行为，而非要求
    # 该参数始终不存在。
    """The lever exists for training families and has no causal counterpart.

    Both causal notebooks that bind FORCE_RETRAIN raise on it rather than honouring it, so
    injecting the default aborted them in cell 6 before any fit. A notebook may still ask for
    it back through its own overrides, which is why this checks the default rather than the
    parameter's absence.
    """
    causal, suffix = _quick_parameters("fx_pairs", "11_causal_dml", {})
    assert suffix == "causal_dml"
    assert "FORCE_RETRAIN" not in causal

    training, _ = _quick_parameters("fx_pairs", "06_linear", {})
    assert training["FORCE_RETRAIN"] is True

    reinstated, _ = _quick_parameters("fx_pairs", "11_causal_dml", {"FORCE_RETRAIN": True})
    assert reinstated["FORCE_RETRAIN"] is True


def test_notebook_override_parameters_have_final_precedence() -> None:
    parameters, suffix = _quick_parameters(
        "sp500_equity_option_analytics",
        "11b_ipca",
        {"MAX_SYMBOLS": 12, "N_FACTORS": 2},
    )

    assert suffix == "ipca"
    assert parameters["MAX_SYMBOLS"] == 12
    assert parameters["N_FACTORS"] == 2


def test_etf_checkpoint_contract_parameters_come_from_notebook_overrides() -> None:
    # 中文说明
    # 无论使用哪个参数名，笔记本自身的覆盖设置都优先于快速测试的默认值。
    #
    # 两个 etfs 序列模型笔记本均已迁移到研究接口，因此不再绑定
    # `MAX_SYMBOLS`、`N_EPOCHS`、`BATCH_SIZE` 或 `LOOKBACK`：窗口长度和批大小取自
    # 预设，训练轮数上限取自调整后的测试夹具预设，标的范围和折数的缩减设置
    # 则通过 `PREVIEW_REDUCTIONS` 传递。此处过去按转换前的名称进行断言，实际检查的
    # 是从 `overrides.yaml` 抄录的一份配置，而该文件早已更新。
    #
    # 这项测试实际要验证的是优先级，即 `_quick_parameters` 不会覆盖笔记本声明的设置，
    # 因此现在按各笔记本当前声明的名称进行检查。
    """A notebook's own override beats the quick default, whichever name carries it.

    Both etfs sequence notebooks moved onto the research boundary, so they no longer bind
    `MAX_SYMBOLS`, `N_EPOCHS`, `BATCH_SIZE` or `LOOKBACK`: the window and the batch come from
    the preset, the epoch budget from the patched fixture presets, and the universe and fold
    reductions travel in `PREVIEW_REDUCTIONS`. This asserted the pre-conversion names, so it
    was checking a transcription of `overrides.yaml` that the file had moved past.

    What it is actually for is precedence - that `_quick_parameters` does not overwrite what
    the notebook declared - so it is expressed against the names each notebook declares now.
    """
    for stage, expected in {
        "09_dl_lstm": {"DEVICE": "cpu", "POPULATION_NAME": "etfs-lstm-preview"},
        "10_dl_tsmixer": {"DEVICE": "cpu", "POPULATION_NAME": "etfs-tsmixer-preview"},
    }.items():
        overrides = get_overrides(f"case_studies/etfs/{stage}")["parameters"]
        parameters, _ = _quick_parameters("etfs", stage, overrides)
        assert {key: parameters[key] for key in expected} == expected
        # 缩减设置经过 _quick_parameters 后保持原值。测试将结果与笔记本自身声明的设置比较。
        #
        # 过去，这项测试会在此抄录一份设置值。上方的文档字符串说明了这种做法的问题：两个笔记本现在采用不同的缩减设置，10_dl_tsmixer 为解决预测值离散程度的问题，移除了 max_symbols 这项缩减设置。使用硬编码映射时，即使参数覆盖行为正确，测试也会因夹具与映射不一致而失败。
        declared = overrides["PREVIEW_REDUCTIONS"]
        assert parameters["PREVIEW_REDUCTIONS"] == declared
        # 迁移后的笔记本如果没有缩减任何设置，实际执行的就是层级标记错误的正式运行，
        # 请求构建器会拒绝这样的请求。这条约束才值得用断言检查。
        assert declared, f"{stage} declares an empty PREVIEW_REDUCTIONS"
        assert not {"MAX_SYMBOLS", "N_EPOCHS", "BATCH_SIZE", "LOOKBACK"} & set(overrides)


@pytest.mark.parametrize(
    "stage",
    [
        "09_dl_lstm",
        "10_dl_tsmixer",
        "09a_lstm",
        "09b_patchtst",
        "11b_ipca",
        "11c_conditional_autoencoder",
    ],
)
def test_a_registering_stage_is_recognised_by_its_suffix(stage: str) -> None:
    # 中文说明
    # 下方的入口点断言会检查这六个阶段的注册情况。
    #
    # 这里过去还会断言阶段与入口点之间的映射关系。现在每个笔记本都记录自身的文件名主体，
    # 映射已经移除，因此只需确认这些阶段的后缀确实会触发
    # 注册断言。如果某个阶段的后缀不在 ``_REGISTERING_SUFFIXES`` 中，
    # 下面的检查就会跳过该阶段而不报错。这里的断言就是为了发现这种遗漏。
    """The six stages whose registration the entry-point assertion below covers.

    This used to also assert a stage-to-entry-point mapping. The mapping is gone - every
    notebook records its stem - so what is left to check is that the suffix is one the
    registration assertion is reached for. A stage missing from ``_REGISTERING_SUFFIXES``
    is skipped there rather than failed, which is the silence the assertion exists to break.
    """
    match = STAGE_RE.match(stage)
    assert match is not None
    assert stage[len(match.group(0)) :] in _REGISTERING_SUFFIXES


# ---------------------------------------------------------------------------
# 收集测试用例
# ---------------------------------------------------------------------------


def _collect_model_notebooks() -> list[tuple[str, str, Path]]:
    # 中文说明
    # 查找所有案例中的模型笔记本（阶段 >= 06）。
    #
    # 按案例和阶段顺序返回 (case_study, stage_stem, notebook_path) 元组，
    # 阶段编号相同时，带字母编号、负责生成结果的笔记本排在不带字母的汇总笔记本之前。
    """Discover all model notebooks (stage >= 06) across case studies.

    Returns (case_study, stage_stem, notebook_path) tuples in case-study and stage order,
    with lettered producers before the bare aggregate for the same stage number.
    """
    tests = []
    for cs in CASE_STUDIES:
        cs_dir = PROD_CS_DIR / cs
        if not cs_dir.exists():
            continue
        for notebook in sorted(cs_dir.glob("[0-9][0-9]*_*.py"), key=stage_sort_key):
            if notebook.name.startswith("_"):
                continue
            match = STAGE_RE.match(notebook.name)
            if not match:
                continue
            stage_num = int(match.group(1))
            if stage_num < _MODEL_STAGE_MIN_BY_CASE.get(cs, _MODEL_STAGE_MIN):
                continue
            # 跳过非模型笔记本（回测、策略、诊断）
            suffix = notebook.stem[len(match.group(0)) :]
            if suffix in _EXCLUDED_SUFFIXES:
                continue
            tests.append((cs, notebook.stem, notebook))
    return tests


MODEL_TESTS = _collect_model_notebooks()


def test_collection_includes_us_firm_linear_stage() -> None:
    assert any(
        case_study == "us_firm_characteristics" and stage == "05_linear"
        for case_study, stage, _ in MODEL_TESTS
    )


def test_lettered_producers_sort_before_the_stage_aggregate() -> None:
    stages = [
        stage
        for case_study, stage, _ in MODEL_TESTS
        if case_study == "sp500_equity_option_analytics" and stage.startswith("11")
    ]

    assert stages == [
        "11a_pca",
        "11b_ipca",
        "11c_conditional_autoencoder",
        "11d_stochastic_discount_factor",
        "11e_supervised_autoencoder",
        "11_latent_factors",
    ]


# ---------------------------------------------------------------------------
# 测试夹具
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def isolated_model_output(tmp_path_factory):
    # 中文说明
    # 创建隔离的输出目录，并通过符号链接接入生产数据。
    #
    # 对每个案例，创建指向其生产目录下只读目录（config/、features/、
    # labels/）的符号链接，以便模型笔记本
    # 加载上游产物。写入目标目录（run_log/、results/、
    # models/）不使用符号链接，由笔记本新建。
    #
    # 返回临时根目录（作为 output_dir 传给 run_notebook，
    # 由后者设置 ML4T_OUTPUT_DIR）。
    """Create an isolated output directory with symlinked production data.

    For each case study, symlinks read-only directories (config/, features/,
    labels/) from the production case study directory so that model notebooks
    can load upstream artifacts. Write-target directories (run_log/, results/,
    models/) are NOT symlinked — they are created fresh by the notebooks.

    Returns the temp root directory (passed as output_dir to run_notebook,
    which sets ML4T_OUTPUT_DIR).
    """
    import shutil

    test_root = tmp_path_factory.mktemp("model_registry_test")

    for cs in CASE_STUDIES:
        prod_cs = PROD_CS_DIR / cs
        if not prod_cs.exists():
            continue

        test_cs = test_root / cs
        test_cs.mkdir()

        for subdir in _READ_ONLY_DIRS:
            src = prod_cs / subdir
            if src.exists():
                (test_cs / subdir).symlink_to(src.resolve())

    # 初始化全局预设库（case_studies/config/{model_type}/*.yaml）。
    # load_configs() 在 {case_dir.parent}/config/ 下查找预设，设置 ML4T_OUTPUT_DIR 后，
    # 该路径对应 test_root/config/。如果缺少这一步，所有
    # 加载 GBM/DL/TabDL/潜在因子/因果模型预设的笔记本都会失败。
    global_config_src = PROD_CS_DIR / "config"
    global_config_dst = test_root / "config"
    if global_config_src.exists():
        shutil.copytree(global_config_src, global_config_dst)
        # 调整预设，尽量缩短运行时间（如只训练 2 轮）
        from tests.conftest import _patch_presets_for_testing

        _patch_presets_for_testing(global_config_dst)

    return test_root


def absent_read_only_inputs(case_study: str) -> list[str]:
    # 中文说明
    # 列出 ``isolated_model_output`` 找不到、因而无法为其创建符号链接的只读输入。
    #
    # ``config/`` 纳入了版本控制。``features/`` 和 ``labels/`` 则没有：它们是阶段
    # 01-05 的产物，维护者的工作树通过
    # ``case_studies/<case study>/{features,labels}`` 下指向
    # ``~/ml4t/artifacts`` 的符号链接访问它们。CI 运行器没有这些链接（Git 会忽略它们），
    # 新建的工作树也没有，因此夹具没有可链接的输入，每个
    # 笔记本都会在首次读取时因“缺少先决条件”而失败。
    #
    # 这曾导致 94 项失败，虽然每项都点名了笔记本，却没有一项反映
    # 笔记本本身的问题。如果测试套件的失败全由环境引起，就不会有人再看结果。
    # 现在缺少输入时会跳过测试，并在跳过原因中列出具体目录，以免
    # 被误认为笔记本已正常运行。
    """The read-only inputs ``isolated_model_output`` found nothing to symlink.

    ``config/`` is tracked. ``features/`` and ``labels/`` are not: they are stage
    01-05 output, and a maintainer worktree reaches them through
    ``case_studies/<case study>/{features,labels}`` symlinks into
    ``~/ml4t/artifacts``. A CI runner has none of those (they are gitignored) and
    neither does a freshly created worktree, so the fixture links nothing and every
    notebook fails on its first read with "Missing prerequisites".

    That produced 94 failures naming the notebooks, none of which said anything
    about a notebook, and a suite whose reds are all environmental is a suite nobody
    reads. A missing input is a skip, and the skip names the exact directories so it
    cannot be mistaken for the notebook working.
    """
    prod = PROD_CS_DIR / case_study
    return sorted(subdir for subdir in ("features", "labels") if not (prod / subdir).exists())


def test_absent_read_only_inputs_reports_only_what_is_missing(tmp_path, monkeypatch) -> None:
    # 中文说明
    # 同时检查输入缺失和存在的情况，因为输入明明存在却跳过测试，比测试失败更糟。
    #
    # 这里要防范的是跳过条件恒为真：这样一来，94 项笔记本测试都会因为根本没有执行
    # 而显得一切正常，也不会有任何提示。
    """Two-sided, because a skip that swallows a present input is worse than a red.

    The failure this guards is a skip condition that is always true: it would turn
    all 94 notebook executions green-by-absence and nothing would say so.
    """
    monkeypatch.setattr("tests.test_model_registry.PROD_CS_DIR", tmp_path)
    case = tmp_path / "demo_case"
    case.mkdir()
    assert absent_read_only_inputs("demo_case") == ["features", "labels"]
    (case / "features").mkdir()
    assert absent_read_only_inputs("demo_case") == ["labels"]
    (case / "labels").mkdir()
    assert absent_read_only_inputs("demo_case") == []


LOG_PATH = Path("/tmp/model_registry_test.log")


@pytest.fixture(scope="session", autouse=True)
def _init_log():
    # 中文说明
    # 初始化进度日志，并将 Papermill 的单元格输出写入该日志。
    """Initialize the progress log and route Papermill cell output to it."""
    import logging
    import time

    with open(LOG_PATH, "w") as f:
        f.write(f"[{time.strftime('%H:%M:%S')}] === Model Registry Test Suite ===\n")
        f.write(f"[{time.strftime('%H:%M:%S')}] {len(MODEL_TESTS)} tests collected\n")
        f.flush()

    # 将 Papermill 的单元格运行进度和笔记本的 print() 输出写入日志文件。
    # Papermill 使用 "papermill" 日志记录器（而非 "papermill.execute"）记录单元格标记
    # 和捕获的输出。添加文件处理器后，无论 pytest 的日志级别如何，
    # 这些信息都会写入我们的日志。
    handler = logging.FileHandler(LOG_PATH)
    handler.setFormatter(logging.Formatter("[%(asctime)s] %(message)s", datefmt="%H:%M:%S"))
    for logger_name in ("papermill", "papermill.execute"):
        logger = logging.getLogger(logger_name)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False  # 避免干扰 pytest 捕获的输出


# ---------------------------------------------------------------------------
# 注册库辅助函数
# ---------------------------------------------------------------------------


def _query_registry(db_path: Path, table: str, where: str = "") -> list[dict]:
    # 中文说明
    # 查询注册库中的表，将每行记录以字典形式返回。
    """Query a registry table and return rows as dicts."""
    if not db_path.exists():
        return []
    db = sqlite3.connect(str(db_path))
    db.row_factory = sqlite3.Row
    try:
        sql = f"SELECT * FROM {table}"
        if where:
            sql += f" WHERE {where}"
        return [dict(r) for r in db.execute(sql).fetchall()]
    except sqlite3.OperationalError:
        return []
    finally:
        db.close()


def _registry_summary(db_path: Path) -> dict:
    # 中文说明
    # 返回注册库内容摘要，供报告使用。
    """Return a summary of registry contents for reporting."""
    return {
        "training_runs": len(_query_registry(db_path, "training_runs")),
        "prediction_sets": len(_query_registry(db_path, "prediction_sets")),
        "prediction_metrics": len(_query_registry(db_path, "prediction_metrics")),
    }


# ---------------------------------------------------------------------------
# 测试
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case_study,stage,notebook_path",
    MODEL_TESTS,
    ids=[f"{cs}::{stage}" for cs, stage, _ in MODEL_TESTS],
)
def test_model_notebook(case_study, stage, notebook_path, isolated_model_output):
    # 中文说明
    # 在隔离环境中运行模型笔记本，并验证注册库输出。
    #
    # 步骤：
    # 1. 加载各笔记本的覆盖设置（超时时间、参数、skip/gpu 标志）
    # 2. 与默认的缩减参数合并（MAX_SYMBOLS=15，MAX_FOLDS=2）
    # 3. 通过 Papermill 执行，ML4T_OUTPUT_DIR → 隔离的临时目录
    # 4. 断言运行成功完成
    # 5. 对于设置了 register=True 的笔记本，断言注册库中存在相应记录
    """Run a model notebook in isolation and verify registry output.

    Steps:
    1. Load per-notebook overrides (timeout, parameters, skip/gpu flags)
    2. Merge with default reduced parameters (MAX_SYMBOLS=15, MAX_FOLDS=2)
    3. Execute via Papermill with ML4T_OUTPUT_DIR → isolated temp dir
    4. Assert successful completion
    5. For notebooks with register=True, assert registry entries exist
    """
    # --- 处理跳过条件和覆盖设置 ---
    rel_path = notebook_path.relative_to(REPO_ROOT).with_suffix("")
    overrides = get_overrides(str(rel_path))

    if overrides.get("skip"):
        pytest.skip(overrides.get("skip_reason", "marked skip in overrides"))

    if absent := absent_read_only_inputs(case_study):
        pytest.skip(
            f"case_studies/{case_study}/ has no {', '.join(absent)} to read - stage 01-05 "
            "output, which a maintainer worktree reaches through a symlink into "
            "~/ml4t/artifacts and which no CI runner and no fresh worktree has"
        )

    reason = gpu_skip_reason(overrides)
    if reason:
        pytest.skip(reason)

    # --- 参数 ---
    # 先采用快速测试的默认值，再保留每个笔记本专用的缩减设置。
    # 某些笔记本需要更宽的横截面或更长的窗口，才能确保缩减规模后的
    # 运行在科学上仍然有效。
    # 遇到未知参数时，Papermill 只发出警告，不会报错，因此即使
    # 笔记本只用到部分参数，也可以安全地注入全部参数。
    parameters, suffix_p = _quick_parameters(
        case_study,
        stage,
        overrides.get("parameters", {}),
    )

    default_timeout = 600 if suffix_p in _LATENT_FACTOR_SUFFIXES else 300
    timeout = overrides.get("timeout", default_timeout)

    # --- 记录运行前的注册库状态快照 ---
    # 注册库路径由测试框架解析：下方的 `research_preview=True`
    # 会让迁移后的 Study 笔记本在预览层级运行，将数据写入
    # `<workspace>/.preview`。过去直接在此文件中指定正式路径，导致快照和
    # 查询都针对本次运行从未打开的数据库。即使笔记本已按要求完成所有注册，
    # 空结果也会被报告为
    # “未找到 entry_point=... 的训练运行”。
    registry_db = resolved_registry_path(
        notebook_path, isolated_model_output, case_study, research_preview=True
    )
    before = _registry_summary(registry_db)

    # --- 执行 ---
    result = run_notebook(
        py_path=notebook_path,
        parameters=parameters,
        timeout=timeout,
        output_dir=isolated_model_output,
        log_path=LOG_PATH,
        research_preview=True,
    )

    assert result["status"] == "ok", (
        f"\n{'=' * 70}\nFAILED: {case_study}::{stage}\n{'=' * 70}\n{result['error']}\n{'=' * 70}"
    )

    # --- 注册库断言（适用于执行注册的笔记本） ---
    after = _registry_summary(registry_db)

    # 检查该笔记本是否应执行注册（按后缀匹配）
    stage_match = STAGE_RE.match(stage)
    suffix = stage[len(stage_match.group(0)) :] if stage_match else stage
    expects_registration = suffix in _REGISTERING_SUFFIXES

    if expects_registration:
        new_training = after["training_runs"] - before["training_runs"]
        new_predictions = after["prediction_sets"] - before["prediction_sets"]

        # 检查是否新增或更新了记录（插入或更新）。
        # 某些笔记本（如 12_pca）会重新注册
        # 先前笔记本（11_latent_factors）已创建的配置，
        # 这会更新 entry_points，但净增行数为 0。
        # 之所以检查两个字段，是因为整套笔记本仍在迁移中，两个字段分别在
        # 不同的执行路径上回答同一个问题。
        #
        # 尚未迁移的笔记本有自己的运行器，会传入自身的文件名主体，并将其记入
        # `entry_point`。迁移后的笔记本使用模型族共享的运行器，因此 `entry_point`
        # 记录的是模块名，如 `case_studies.utils.linear`、`case_studies.utils.latent_factors`。
        # 这准确反映了代码的位置，读者可据此找到代码，多个笔记本共用同一个模块名
        # 也完全合理。只有当每个笔记本都有自己的运行器时，才能断言该字段等于文件名主体。
        # 这一条件一旦不再成立，所有案例中已迁移的笔记本都会在这项检查中悄然失败。
        # `notebook_path` 这个字段从名称上就说明了它记录的是
        # “哪个笔记本”，迁移后的执行路径现在会填写它。
        #
        # 迁移期间，只要任一字段匹配就通过检查，这样两条执行路径都能得到有效验证，
        # 也不会为了让已迁移的笔记本通过测试而导致未迁移的笔记本失败。
        #
        # 2026-08-25 已确定最终保留哪项检查：使用 `entry_point` 记录
        # 笔记本的文件名主体。迁移后的模型族运行器在该字段中写入文件名主体，而非
        # 模块名，重置运行日志会重新填充该列。因此，最后一个笔记本迁移后，
        # 应移除的是 `json_extract(runtime_json, ...)` 检查，保留 `entry_point`。
        #
        # 这段注释的早期版本给出了相反的结论，理由是
        # `notebook_path` 这个字段的名称直接回答了“哪个笔记本”的问题。最终决定恰好相反，
        # 因为无论哪个名称更易懂，用两个字段回答同一个问题本身就是缺陷。
        # `entry_point` 是单独的一列，查询时不必深入 JSON 数据中取值。
        # 如果两个字段都保留，已迁移的笔记本就会以 JSON 字段为准，
        # 未迁移的笔记本则以该列为准。即便日后已无人记得原因，
        # 这种分歧仍会存在。
        #
        # 在此之前，两项检查都要保留。正是因为只检查 `entry_point`，测试才会悄然失败
        # ，而且所有案例中已经迁移的笔记本都受影响。这套笔记本的迁移仍在进行：
        # 对 us_firm_characteristics 的实测表明，全部 141 条训练记录的 `entry_point` 均为 NULL，
        # 而其中已有 37 条在 `runtime_json.notebook_path` 中记录了文件名主体。
        #
        # CI 夹具注册库和生产注册库中的 `entry_point` 会长期存在差异，
        # 两者都没有问题。代码修复不会回填历史数据：如果重新运行时因训练标识相同而跳过拟合，
        # 就不会写入新行，因此修复前的行仍保留 NULL。只有重置运行日志
        # 才会重新填充该列。夹具会重新生成，因此能读到该值，而
        # 生产注册库同时保存了修复前后的记录。查询这个
        # 字段时，必须清楚自己用的是哪一种注册库。
        #
        # 这里使用 `json_extract` 而非直接读取一列：`notebook_path` 是溯源信息，保存在
        # `runtime_json` 中。`registry/specs.py:_V2_PROVENANCE_FIELDS` 将它排除在
        # 训练标识之外，因此记录它不会改变任何哈希值。
        # 如果注册库不存在，测试会在此处失败，而不会将其视为空结果集。这与下方断言
        # 遵循同一原则：必须能区分没有结果和测试通过。
        assert registry_db.exists(), (
            f"{case_study}::{stage} expects to register but wrote no registry under "
            f"{isolated_model_output}"
        )
        expected_notebook = stage
        runs = _query_registry(
            registry_db,
            "training_runs",
            f"json_extract(runtime_json, '$.notebook_path') = '{expected_notebook}' "
            f"OR entry_point = '{expected_notebook}'",
        )
        # 如果两个字段都没有记录笔记本名称，测试就会失败，而非跳过。此前将未设置的溯源字段
        # 视为“未检查”，导致 entry_point 这部分检查的问题在整个迁移过程中都没有暴露。
        # 这条断言的目的就是发现那些已悄然停止注册的
        # 笔记本。
        assert runs, (
            f"{case_study}::{stage} registered no training run naming itself: no row has "
            f"runtime_provenance['notebook_path'] or entry_point equal to '{expected_notebook}'"
        )

        if new_training > 0:
            assert new_predictions > 0, (
                f"{case_study}::{stage} created {new_training} training_runs "
                f"but 0 new prediction_sets"
            )
            # 显示文字：注册库正常：+`{new_training}` 条 training_runs，+`{new_predictions}` 条 prediction_sets
            print(
                f"\n  Registry OK: +{new_training} training_runs, "
                f"+{new_predictions} prediction_sets"
            )

            if case_study == "etfs" and notebook_path.stem == "09_dl_lstm":
                db = sqlite3.connect(str(registry_db))
                try:
                    checkpoints = {
                        row[0]
                        for row in db.execute(
                            """
                            SELECT ps.checkpoint_value
                            FROM prediction_sets ps
                            JOIN training_runs tr USING (training_hash)
                            WHERE tr.entry_point = '09_dl_lstm'
                              AND ps.split = 'validation'
                            """
                        )
                    }
                finally:
                    db.close()
                assert {5, 6}.issubset(checkpoints), checkpoints
            # 应使用 `10_dl_tsmixer`，而非 `dl_tsmixer`。运行器在迁移前写入的是
            # 模型族名称，现在笔记本向 `open_study` 声明 `entry_point="10_dl_tsmixer"`。
            # 如上方 `test_a_registering_stage_is_recognised_by_its_suffix` 所示，每个执行注册的笔记本记录的都是
            # 自身的文件名主体。移除映射时，这个字面量
            # 原样保留。问题一直没有暴露，因为没有任何作业运行这项测试，也无法运行：
            # 所有运行器都缺少阶段 01-05 的输入，因此测试会在上方跳过。
            # 所以 `.github/ci/unit-test-quarantine.txt` 直接将该测试排除，
            # 免得每个参数化用例都单独跳过。2026-09-12 对 etfs 生产注册库的实测显示，
            # `10_dl_tsmixer` 对应 2 行，`dl_tsmixer` 对应 0 行。因此，原查询返回的
            # 是空集，无论在哪台机器上首次执行，下方的 `issubset` 检查都
            # 必然失败。
            if case_study == "etfs" and notebook_path.stem == "10_dl_tsmixer":
                db = sqlite3.connect(str(registry_db))
                try:
                    checkpoints = {
                        row[0]
                        for row in db.execute(
                            """
                            SELECT ps.checkpoint_value
                            FROM prediction_sets ps
                            JOIN training_runs tr USING (training_hash)
                            WHERE tr.entry_point = '10_dl_tsmixer'
                              AND ps.split = 'validation'
                            """
                        )
                    }
                finally:
                    db.close()
                assert {1, 2}.issubset(checkpoints), checkpoints
        else:
            # 显示文字：注册库正常：`{len(runs)}` 条 training_runs 记录的笔记本名称为 '`{expected_notebook}`'（已执行插入或更新，无净新增行）
            print(
                f"\n  Registry OK: {len(runs)} training_runs naming "
                f"'{expected_notebook}' (upserted, no net new rows)"
            )
    else:
        # 不要求注册的笔记本：仅报告实际运行结果
        new_training = after["training_runs"] - before["training_runs"]
        if new_training > 0:
            # 显示文字：注意：`{stage}` 创建了 `{new_training}` 条 training_runs（该阶段不在 _REGISTERING_NOTEBOOKS 集合中，可考虑加入）
            print(
                f"\n  Note: {stage} created {new_training} training_runs "
                f"(not in _REGISTERING_NOTEBOOKS set — consider adding)"
            )
        else:
            # 显示文字：正常（按预期无需写入注册库）
            print("\n  OK (no registry writes expected)")
