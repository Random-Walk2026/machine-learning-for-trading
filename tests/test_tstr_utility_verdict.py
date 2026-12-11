# 中文说明
# GReaT 的 TSTR 效用判定不能把模型退化为只预测多数类误判为高效用。
#
# `05_synthetic_data/06_llm_tabular_great` 曾在一个正类占比约为 10% 的任务上
# 用两个准确率求比值。用合成数据训练的分类器对每一行都回答“否”，
# 准确率仍达到 0.952，而基线为 0.953。笔记本因此输出了“高效用”，
# 尽管就在上面两行，输出的 TSTR AUC 仅为 0.297。现在改用两个 AUC 的比值判定效用。
"""The GReaT TSTR verdict must not read a majority-class collapse as high utility.

`05_synthetic_data/06_llm_tabular_great` divided two accuracies on a task whose positive
base rate is about 10%, so a synthetic-trained classifier that answered "no" for every row
scored 0.952 against the baseline's 0.953 and the notebook printed "HIGH utility" - while
printing, two lines above, a TSTR AUC of 0.297. The verdict now divides AUC.
"""

import ast
from pathlib import Path

NOTEBOOK = Path(__file__).parents[1] / "05_synthetic_data" / "06_llm_tabular_great.py"

# 问题报告中记录的两次运行，按 (auc_trtr, auc_tstr, acc_trtr, acc_tstr) 排列。
RELEASE_RUN = (0.759, 0.697, 0.940, 0.872)
COLLAPSED_RUN = (0.750, 0.297, 0.953, 0.952)


def _load(name: str):
    # 中文说明
    # 从笔记本中提取 ``name`` 及其调用的所有函数，无须执行笔记本。
    """Lift ``name`` and everything it calls out of the notebook, without executing it."""
    tree = ast.parse(NOTEBOOK.read_text())
    defined = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    assert name in defined, f"the notebook no longer defines {name}"

    wanted, queue = set(), [name]
    while queue:
        current = queue.pop()
        if current in wanted:
            continue
        wanted.add(current)
        queue += [
            call.func.id
            for call in ast.walk(defined[current])
            if isinstance(call, ast.Call)
            and isinstance(call.func, ast.Name)
            and call.func.id in defined
        ]

    functions = [node for fname, node in defined.items() if fname in wanted]
    namespace: dict = {}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(NOTEBOOK), "exec"), namespace)
    return namespace[name]


def _load_verdict():
    # 中文说明
    # 提取 ``tstr_utility_verdict`` 及其调用的所有笔记本函数。
    #
    # 它将阈值判断交给 ``tstr_utility_level``。如果只提取判定函数，
    # 执行其函数体时，调用目标就没有定义。这里的每个用例
    # 都会因 ``NameError`` 而失败，根本到不了各自的断言，整套测试
    # 也就无法因所检查的条件不成立而失败。``_load`` 会自动查找被调用的函数，无须逐一列出，
    # 因此以后再把逻辑交给其他函数时，也无须人工留意这一变化。
    """``tstr_utility_verdict``, lifted with every notebook function it calls.

    It delegates its thresholds to ``tstr_utility_level``, and a lift that took the
    verdict alone would exec a body whose call target is undefined: every case here
    would fail with ``NameError`` instead of on what it asserts, which is a suite that
    cannot fail for the right reason. ``_load`` finds the callees rather than listing
    them, so the next delegation does not have to be noticed by hand.
    """
    return _load("tstr_utility_verdict")


def test_a_below_chance_tstr_auc_is_refused_rather_than_scored():
    auc_trtr, auc_tstr, _, _ = COLLAPSED_RUN
    verdict = _load_verdict()(auc_trtr, auc_tstr)
    assert "NO usable signal" in verdict
    assert "HIGH" not in verdict and "MODERATE" not in verdict


def test_the_collapse_the_accuracy_ratio_called_high_utility():
    # 中文说明
    # 这次运行给出的排序与实际结果反向相关，但准确率之比却达到 99.8%。
    """Accuracy divides to 99.8% on the run whose ranking is anti-predictive."""
    _, _, acc_trtr, acc_tstr = COLLAPSED_RUN
    assert acc_tstr / acc_trtr > 0.95, "the old gate's own arithmetic"
    auc_trtr, auc_tstr, _, _ = COLLAPSED_RUN
    assert "NO usable signal" in _load_verdict()(auc_trtr, auc_tstr)


def test_the_release_run_still_reads_as_moderate():
    # 中文说明
    # 2026-07-14 渲染结果中的判定保持不变：0.697 / 0.759 为 91.8%。
    """The 2026-07-14 render's verdict is unchanged: 0.697 / 0.759 is 91.8%."""
    auc_trtr, auc_tstr, _, _ = RELEASE_RUN
    assert "MODERATE utility" in _load_verdict()(auc_trtr, auc_tstr)


def test_a_preserved_ranking_reads_as_high():
    assert "HIGH utility" in _load_verdict()(0.750, 0.740)


def test_a_degraded_ranking_reads_as_limited():
    assert "LIMITED utility" in _load_verdict()(0.750, 0.560)


def test_a_constant_scoring_model_is_refused_not_scored():
    # 中文说明
    # 对每一行都输出同一概率的模型，其 AUC 恰好为 0.5。
    #
    # 这正是模型退化的情形。如果基线仅略高于随机水平，AUC 比值
    # 就会达到 96.2%，并输出高效用。因此，AUC 等于 0.5 时就应拒绝评分，不能只拒绝低于该值的情况。
    """A model emitting one probability for every row scores exactly 0.5.

    That is the collapse itself, and against a baseline barely above chance the ratio
    would read 96.2% and print HIGH. The refusal is therefore at 0.5, not below it.
    """
    verdict = _load_verdict()(0.520, 0.500)
    assert "NO usable signal" in verdict
    assert "HIGH" not in verdict and "MODERATE" not in verdict


def test_a_baseline_that_ranks_nothing_has_no_utility_to_preserve():
    # 中文说明
    # 用处于随机水平的基线作分母，会让一个优于随机水平的模型在没有有效参照的情况下得到评分。
    """Dividing by a chance baseline would score an above-chance model against nothing."""
    verdict = _load_verdict()(0.500, 0.600)
    assert "no utility for the synthetic data to preserve" in verdict
    assert "HIGH" not in verdict


# 这里只看判定等级；展示五次抽样结果差异的单元格每次抽样只输出这个等级。
# 渲染笔记本本身并不会执行这里的任何判定逻辑：`tests/overrides.yaml` 将 TSTR_DRAWS 固定为 1，
# 将 N_GENERATE 设为 10，因此每次抽样都不满足 `len(X_draw) > 10`，单元格只会输出
# “没有一次抽样生成可用的训练集”。如果没有这些用例，阈值和各等级的计数
# 就只能靠生产运行来检验。


def test_each_threshold_of_the_level_scale_is_reachable():
    level = _load("tstr_utility_level")
    assert level(0.750, 0.740) == "HIGH"
    assert level(0.750, 0.700) == "MODERATE"
    assert level(0.750, 0.560) == "LIMITED"
    assert level(0.750, 0.500) == "NONE"
    assert level(0.500, 0.600) == "NO BASELINE"


def test_a_chance_baseline_is_refused_before_the_ratio_is_taken():
    # 中文说明
    # 0.6 / 0.5 等于 1.2，因此如果先看比值，即使基线只有随机水平，也会判为高效用。
    """0.6 / 0.5 is 1.2, so a ratio-first reading would call a chance baseline HIGH."""
    level = _load("tstr_utility_level")
    assert level(0.500, 0.600) == "NO BASELINE"
    assert level(0.490, 0.600) == "NO BASELINE"


def test_a_tstr_at_chance_is_refused_before_the_baseline_is_examined():
    # 中文说明
    # (0.5, 0.5) 会同时触发两个保护条件，此时应以 TSTR 的判定为准，因为无论基线表现如何，
    # 这次抽样得到的模型都没有排序能力。
    """Both guards fire on (0.5, 0.5); the TSTR one is the answer, because the draw ranks
    nothing whatever the baseline did."""
    assert _load("tstr_utility_level")(0.500, 0.500) == "NONE"


def test_the_ratio_boundaries_are_exclusive():
    level = _load("tstr_utility_level")
    assert level(1.0, 0.95) == "MODERATE", "0.95 exactly is not above 0.95"
    assert level(1.0, 0.85) == "LIMITED", "0.85 exactly is not above 0.85"


def test_the_tally_counts_every_draw_and_names_each_verdict_once():
    tally = _load("tstr_level_tally")
    assert tally(["HIGH", "LIMITED", "HIGH", "NONE", "HIGH"]) == "HIGH x3, LIMITED x1, NONE x1"


def test_the_tally_orders_verdicts_by_the_draw_that_first_earned_one():
    # 中文说明
    # 既不按出现次数排序，也不采用集合产生的顺序。
    #
    # 值得关注的正是那一次与众不同的抽样结果。按次数排序会把它放在出现最多的等级之后，排在最后；
    # 而采用集合，即使随机种子相同，它的位置也会随运行而改变。
    # 这正是该笔记本所修复的缺陷。
    """Not by count, and not by whatever order a set would produce.

    A single outlying draw is the finding; ordering by count would print it last behind
    the majority word, and a set would move it between runs at one seed - the defect this
    notebook was fixed for.
    """
    tally = _load("tstr_level_tally")
    assert tally(["NONE", "HIGH", "HIGH"]) == "NONE x1, HIGH x2"
    assert tally(["HIGH", "HIGH", "NONE"]) == "HIGH x2, NONE x1"


def test_the_tally_of_one_draw_is_that_draw():
    assert _load("tstr_level_tally")(["MODERATE"]) == "MODERATE x1"
