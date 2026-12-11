# 中文说明
# Gate-0 数据泄漏检测器——防止方法规范倒退的棘轮机制。
#
# AST 扫描默认不放行，用于检测违反时点可得性原则或引入前视偏差的数据泄漏。注释和
# 字符串字面量对 ``ast`` 不可见，因此教学说明中仅仅*提及*禁用模式
# （例如 Markdown 单元格提醒“不要将 ``hmm.predict`` 用作
# 特征”）不会触发检测，只有可执行代码才会触发。
#
# 每个检测器都将检测到的每一处用法归入以下三类之一：
#
# * **APPROVED**（``*_ALLOWLIST``）——已经审查，确认仅使用当时可得的信息或纯属
#   教学用途，并附有一行理由。初始条目仅来自已完成正确性
#   审查的章节（第 01–11 章）。
# * **PENDING**（``*_PENDING``）——属于*已知、尚未审查*的用法，所在章节
#   尚未经过 Gate 0 复审。这是**待办清单，不代表批准**：须等到该章接受
#   对抗性审查时，由审查人员修复问题，或说明理由后将其移入
#   允许列表。这样可使测试套件在基线上保持通过，同时让*新增*的疑似泄漏调用
#   一出现就明确报错。这是静态检查中标准的基线棘轮机制。
#   必须始终满足这一条件：**已审查章节（第 01–11 章）的条目不得留在 PENDING 中**。这些章节
#   的条目必须经过正式审批才能放行，绝不能搁置在待办清单中。
# * **VIOLATION**——不属于上述两类的任何用法。负责该笔记本验收的人员必须
#   解决问题（修复泄漏，或提出允许列表条目，由负责人合入）。
#
# 对于 Gate-0 的每一项发现，都要 (a) 在此新增一个允许列表键，并 (b) 排查同类笔记本，
# 使已修复的泄漏无法悄然重现，也使同一缺陷无法在同类笔记本中蒙混过关。
# 设计见 ``agents/notebooks/CHECKLIST.md`` §Gate 0，
# ``agents/work/2026-07-17-signoff-process-redesign/SPEC.md`` §A.3。
"""Gate-0 leakage detectors — the methodology ratchet.

Default-deny AST scans for point-in-time / look-ahead leak classes. Comments and
string literals are invisible to ``ast``, so teaching commentary that *names* a
forbidden pattern (e.g. a markdown cell warning "do not use ``hmm.predict`` as a
feature") does not trip these — only executable code does.

Each detector classifies every occurrence into one of three buckets:

* **APPROVED** (an ``*_ALLOWLIST``) — reviewed and confirmed PIT-safe or purely
  pedagogical, with a one-line justification. Seeded only from chapters already
  audited for correctness (Ch01–11).
* **PENDING** (a ``*_PENDING``) — a *known, un-audited* occurrence in a chapter not
  yet re-passed under Gate 0. This is a **backlog, not an approval**: it awaits that
  chapter's adversarial pass, where the worker must either fix it or move it to the
  allowlist with a justification. It keeps the suite green on a baseline so a *new*
  leak-shaped call fails loudly the moment it appears — the standard lint-baseline
  ratchet. Invariant: **no audited chapter (Ch01–11) may sit in PENDING** — audited
  chapters must be resolved via real approvals, never parked in the backlog.
* **VIOLATION** — anything in neither bucket. The per-notebook sign-off worker must
  resolve it (fix the leak, or propose an allowlist entry the manager lands).

Every Gate-0 finding becomes (a) a new allowlist key here and (b) a sibling sweep, so a
fixed leak cannot silently return and the same bug cannot pass in a sibling notebook.
Design: ``agents/notebooks/CHECKLIST.md`` §Gate 0,
``agents/work/2026-07-17-signoff-process-redesign/SPEC.md`` §A.3.
"""

from __future__ import annotations

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
# 每个章节目录使用一个 glob 模式；案例研究属于 Program 2，单独扫描。
NOTEBOOK_GLOB = "[0-9][0-9]_*/*.py"


def _notebooks() -> list[Path]:
    return sorted(REPO_ROOT.glob(NOTEBOOK_GLOB))


def _rel(p: Path) -> str:
    return p.relative_to(REPO_ROOT).as_posix()


def _rel_of_key(key: object) -> str:
    # 中文说明
    # 分类条目的键所指向的笔记本相对路径（键可以是相对路径字符串，
    # 也可以是以相对路径为首元素的元组）。
    """The notebook relpath a bucket key refers to (keys are either the relpath
    string or a tuple whose first element is the relpath)."""
    return key if isinstance(key, str) else key[0]  # type: ignore[index]


def _is_audited(rel: str) -> bool:
    # 中文说明
    # 第 01–11 章已完成正确性审查，允许列表的初始条目来自这些章节。
    """Ch01–11 are the correctness-audited chapters that seed the allowlists."""
    return int(rel[:2]) <= 11


def _assert_ratchet(kind: str, live: set, approved: dict, pending: dict) -> None:
    # 中文说明
    # 共用的棘轮检查：各分类互不重叠，已审查章节的条目不得留在 PENDING 中；
    # 当前存在的用法必须全部归类（准入检查），分类中不得保留已不存在的用法（清理检查）。
    """Shared ratchet check: buckets disjoint; no audited chapter parked in PENDING;
    no un-bucketed live occurrence (the gate); no dead bucket entry (hygiene)."""
    approved_keys, pending_keys = set(approved), set(pending)

    overlap = approved_keys & pending_keys
    assert not overlap, f"{kind}: keys in BOTH approved and pending:\n" + "\n".join(
        f"  {k}" for k in sorted(map(str, overlap))
    )

    audited_pending = [k for k in pending_keys if _is_audited(_rel_of_key(k))]
    assert not audited_pending, (
        f"{kind}: audited chapter(s) parked in PENDING — resolve via a real approval "
        "or a fix, never the backlog:\n"
        + "\n".join(f"  {k}" for k in sorted(map(str, audited_pending)))
    )

    violations = [k for k in live if k not in approved_keys and k not in pending_keys]
    assert not violations, (
        f"{kind}: un-reviewed occurrence(s) — fix the leak, or (manager lands) an "
        "allowlist entry with a justification:\n"
        + "\n".join(f"  {k}" for k in sorted(map(str, violations)))
    )

    dead = [k for k in (approved_keys | pending_keys) if k not in live]
    assert not dead, f"{kind}: stale bucket entry (occurrence no longer present):\n" + "\n".join(
        f"  {k}" for k in sorted(map(str, dead))
    )


# --------------------------------------------------------------------------- #
# 元测试——检测器必须扫描每个笔记本，否则泄漏就可能藏在漏扫之处
# --------------------------------------------------------------------------- #
def test_detectors_cover_every_notebook() -> None:
    # 中文说明
    # ``NOTEBOOK_GLOB`` 只匹配一层目录（``chapter/*.py``），嵌套子目录中的笔记本
    # 会悄然避开所有检测器。断言每个通过 jupytext 配对的笔记本都在
    # 扫描范围内，因为漏扫一个笔记本就会使整个棘轮机制失效。
    """``NOTEBOOK_GLOB`` is flat (``chapter/*.py``); a notebook in a nested subdir
    would silently escape every detector. Assert every jupytext-paired notebook is in
    the scanned set — an unscanned notebook defeats the whole ratchet."""
    scanned = {_rel(p) for p in _notebooks()}
    paired = {
        p.relative_to(REPO_ROOT).as_posix()
        for p in REPO_ROOT.glob("[0-9][0-9]_*/**/*.py")
        if p.with_suffix(".ipynb").exists()
    }
    missed = sorted(paired - scanned)
    assert not missed, (
        "notebook(s) not scanned by the leakage detectors (a nested dir escaped "
        f"NOTEBOOK_GLOB={NOTEBOOK_GLOB!r}):\n" + "\n".join(f"  {m}" for m in missed)
    )


# --------------------------------------------------------------------------- #
# 检测器——笔记本中使用的全局解码或平滑输出（SPEC §A.3）
#
# Viterbi 全局解码（``hmm.predict``）和平滑处理（``hmm.predict_proba``、
# ``hmm.decode``、``res.smoothed_marginal_probabilities``）在为每个时间步分配标签时，都会查看*整个*
# 观测序列，包括未来的观测。将这些标签或概率用作机器学习特征
# 或回测信号会引入前视偏差。可改用前向算法，
# 它计算滤波概率，仅使用当时可得的信息（≤ t）。这正是
# 11_hmm_regimes → 13_regime_as_feature 当天漏检的问题。
#
# 检测通过两遍扫描保证召回率，并非仅凭接收对象的名称猜测：
# 1. 污点分析——收集绑定到已知 HMM/Markov 构造函数返回值的变量名，因此即使
# ``model = GaussianHMM(...); model.predict(X)`` 中的 "model"
# 没有提供任何线索，也能检出该调用（jupytext 的 .py 文件按从上到下的顺序执行，因此单文件污点分析
# 在这里是可靠的）。在测试折上调用 sklearn 的 ``clf.predict`` 不带污点，不会触发检测。
# 2. 名称线索兜底——检查接收对象的名称是否包含 hmm/markov/switch（也涵盖通过 pickle 加载的对象）。
# 此外还扫描对 Markov 结果的 ``smoothed_*`` 属性的访问（这是属性访问，并非
# Call 节点，因此只扫描调用时无法发现）。这些名称含义明确，检测精确率很高。
# --------------------------------------------------------------------------- #

_DECODER_METHODS = {"predict", "predict_proba", "decode"}
_DECODER_RECEIVER_HINTS = ("hmm", "markov", "switch")
_HMM_CONSTRUCTORS = {
    "GaussianHMM",
    "GMMHMM",
    "MultinomialHMM",
    "CategoricalHMM",
    "PoissonHMM",
    "MarkovRegression",
    "MarkovAutoregression",
}
_SMOOTHED_ATTRS = {"smoothed_marginal_probabilities", "smoothed_state", "smoothed_probabilities"}

# key = (notebook relpath, receiver expression, method | smoothed-attr); value = reason.
DECODER_ALLOWLIST: dict[tuple[str, str, str], str] = {
    (
        "05_synthetic_data/05_diffusion_ts.py",
        "hmm",
        "predict",
    ): "Ch05: labels regimes of the full historical series to *condition a generator*; "
    "not a PIT feature for a backtest. Signed 2026-07-11.",
    (
        "09_model_based_features/11_hmm_regimes.py",
        "spy_hmm",
        "predict",
    ): "Ch09 teaching: Viterbi labels on SPY, computed only to be named as the thing the "
    "hard state feature does NOT use; the feature is the argmax of the filtered probability, "
    "and the prose beside it says which is which. Signed 2026-09-08.",
    (
        "09_model_based_features/11_hmm_regimes.py",
        "spy_hmm",
        "predict_proba",
    ): "Ch09 teaching: smoothed probabilities on SPY, plotted against the filtered series to "
    "show the lead the smoothed reading gets from the future; the feature frame carries "
    "smoothed_stressed as the labelled mistake and no model reads it. Signed 2026-09-08.",
    (
        "09_model_based_features/11_hmm_regimes.py",
        "toy_hmm",
        "predict_proba",
    ): "Ch09 teaching: toy-HMM smoothed vs filtered comparison in the forward-algorithm "
    "walkthrough. Signed 2026-07-11.",
}

# 待办清单：记录已知但尚未审查的用法，等待所在章节接受 Gate-0 审查。这些条目均未获批准。
DECODER_PENDING: dict[tuple[str, str, str], str] = {
    (
        "21_rl_execution_hedging/rl_calibration.py",
        "model",
        "predict",
    ): "Ch21 helper, UN-AUDITED: HMM/Markov `model.predict` surfaced by taint. Resolve at "
    "the Ch21 Gate-0 pass (fix or approve with a downstream-sink argument). NOT approved.",
}


def _decoder_occurrences(tree: ast.AST) -> set[tuple[str, str, str]]:
    # 中文说明
    # 以 (receiver_expr, method|attr) 表示的解码器用法：包括接收对象带有 HMM 污点或名称线索的调用，以及
    # 对 ``smoothed_*`` 属性的访问。返回的键不含相对路径前缀。
    """(receiver_expr, method|attr) decoder uses: HMM-tainted or hint receivers, plus
    ``smoothed_*`` attribute accesses. Returns keys without the relpath prefix."""
    tainted: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            func = node.value.func
            ctor = (
                func.id
                if isinstance(func, ast.Name)
                else func.attr
                if isinstance(func, ast.Attribute)
                else None
            )
            if ctor in _HMM_CONSTRUCTORS:
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        tainted.add(tgt.id)

    found: set[tuple[str, str, str]] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in _DECODER_METHODS:
                receiver = ast.unparse(node.func.value)
                hinted = any(h in receiver.lower() for h in _DECODER_RECEIVER_HINTS)
                if hinted or receiver in tainted:
                    found.add(("", receiver, node.func.attr))
        elif isinstance(node, ast.Attribute) and node.attr in _SMOOTHED_ATTRS:
            found.add(("", ast.unparse(node.value), node.attr))
    return found


def test_no_unallowlisted_global_decoder_features() -> None:
    # 中文说明
    # 笔记本中不得出现 HMM/Markov 全局解码或平滑输出，除非该用法
    # 已列入允许列表（经审查的教学用途或无时点可得性要求的用途），或已列入尚待审查的待办清单。
    """No HMM/Markov global-decode or smoothed output may appear in a notebook unless
    it is allowlisted (reviewed teaching/non-PIT use) or in the un-audited backlog."""
    live: set[tuple[str, str, str]] = set()
    for nb in _notebooks():
        try:
            tree = ast.parse(nb.read_text())
        except SyntaxError as exc:  # pragma: no cover - a broken notebook is its own failure
            raise AssertionError(f"{_rel(nb)}: could not parse ({exc})") from exc
        rel = _rel(nb)
        for _, receiver, method in _decoder_occurrences(tree):
            live.add((rel, receiver, method))
    _assert_ratchet("global-decoder/smoothed", live, DECODER_ALLOWLIST, DECODER_PENDING)


# --------------------------------------------------------------------------- #
# 检测器——绕过指定交叉验证流程、自行实施的随机划分或打乱顺序的划分
#
# 重叠样本剔除与隔离期由 ``generate_cv_splits`` *统一*实施（隔离期 =
# ``label_buffer``，由 ``tests/test_cv_splits.py`` 中的断言验证）。单个笔记本的泄漏风险
# 在于*跳过*该生成器，自行用随机打乱顺序的工具划分数据，
# 例如 ``train_test_split``、``ShuffleSplit``、``StratifiedShuffleSplit``，或
# 设置了 ``shuffle=True`` 的 ``KFold``/``StratifiedKFold``（打乱顺序的 KFold 不过是换了装的
# ShuffleSplit），使未来与过去的观测交错分布在划分边界两侧。这里有意不禁止普通的（连续分块的）
# KFold：它涉及的样本重叠问题较轻，统一策略已作处理，
# 一律禁止反而会产生过多无谓的告警。
#
# 随机划分仅适用于真正独立同分布的数据（如以文档为单位的文本
# 分类）。这些用法经审查后可列入允许列表，其余用法都必须通过
# ``generate_cv_splits`` 划分数据。
# --------------------------------------------------------------------------- #

_RANDOM_SPLITTERS = {"train_test_split", "ShuffleSplit", "StratifiedShuffleSplit"}
_KFOLD_SPLITTERS = {"KFold", "StratifiedKFold"}

# key = notebook relpath; value = justification (the whole notebook is reviewed for this
# 类问题，因此在笔记本内移动代码行无须反复修改允许列表）。
RANDOM_SPLIT_ALLOWLIST: dict[str, str] = {
    "06_strategy_definition/02_cv_foundations.py": "Ch06 teaching: KFold(shuffle=True) on "
    "np.arange(100) synthetic indices, plotted as fold bars to *demonstrate why shuffling "
    "destroys temporal structure* (the notebook's own comment). No model, no features. "
    "Signed 2026-07-11.",
    "10_text_feature_engineering/03_sentiment_evolution.py": "Ch10: stratified split of "
    "Financial PhraseBank *sentences* by sentiment label — i.i.d. documents, not a time "
    "series. Signed 2026-07-11.",
    "10_text_feature_engineering/04_bert_finetuning.py": "Ch10: stratified train/val/test "
    "split of labeled documents for BERT fine-tuning — i.i.d. documents. Signed 2026-07-11.",
    "10_text_feature_engineering/05_financial_ner_finetuning.py": "Ch10: HF-datasets "
    "train_test_split of the NER corpus — i.i.d. sentences/tokens. Signed 2026-07-11.",
}

# 待办清单：记录已知但尚未审查的用法，等待所在章节接受 Gate-0 审查。这些条目均未获批准。
RANDOM_SPLIT_PENDING: dict[str, str] = {
    "23_knowledge_graphs/06_gnn_feature_engineering.py": "Ch23, UN-AUDITED: KFold(shuffle="
    "True) in GNN feature engineering. Resolve at the Ch23 Gate-0 pass. NOT approved.",
}


def _has_random_split(tree: ast.AST) -> bool:
    # 中文说明
    # 如果笔记本绕过指定的交叉验证流程，调用随机划分器或会打乱顺序的划分器，则返回 True。
    """True if the notebook calls a random/shuffled splitter that bypasses the sanctioned CV."""
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = None
        if isinstance(node.func, ast.Name):
            name = node.func.id
        elif isinstance(node.func, ast.Attribute):
            name = node.func.attr
        if name in _RANDOM_SPLITTERS:
            return True
        if name in _KFOLD_SPLITTERS and any(
            kw.arg == "shuffle" and isinstance(kw.value, ast.Constant) and kw.value.value is True
            for kw in node.keywords
        ):
            return True
    return False


def test_no_hand_rolled_random_time_split() -> None:
    # 中文说明
    # 处理时序数据的笔记本必须通过 ``generate_cv_splits`` 划分数据（剔除重叠样本并设置隔离期），不得
    # 使用随机划分器或会打乱顺序的划分器。对于数据确实独立同分布的用法，说明理由后列入允许列表。
    """Temporal notebooks must split via ``generate_cv_splits`` (purge+embargo), not a
    random/shuffled splitter. Allowlist genuinely i.i.d. uses with a reason."""
    live: set[str] = set()
    for nb in _notebooks():
        try:
            tree = ast.parse(nb.read_text())
        except SyntaxError as exc:  # pragma: no cover
            raise AssertionError(f"{_rel(nb)}: could not parse ({exc})") from exc
        if _has_random_split(tree):
            live.add(_rel(nb))
    _assert_ratchet("random/shuffled-split", live, RANDOM_SPLIT_ALLOWLIST, RANDOM_SPLIT_PENDING)


# --------------------------------------------------------------------------- #
# 检测器——使用未来值的填充或居中窗口（原分类遗漏的一类泄漏）
#
# ``bfill``（后向填充）、``rolling(center=True)`` 以及后向或双向
# 插值，都会把*未来*的值引入*过去*的数据行。在金融时间序列的特征代码中，
# 这些做法几乎都不合理（居中平滑可以用于事后
# 绘图，但不适合生成模型输入）。检测精确率高，允许列表也很短，值得采用棘轮检查。
# --------------------------------------------------------------------------- #

FUTURE_FILL_ALLOWLIST: dict[tuple[str, str], str] = {}

# 待办清单：记录已知但尚未审查的用法，等待所在章节接受 Gate-0 审查。这些条目均未获批准。
# 自 2026-07-31 起清单为空。原有两项都是第 17 章中的 `bfill` 用法，曾标为尚未审查，
# 等待第 17 章审查。#428 中经审查的新版替换了这两个笔记本，
# 两者现均使用前向填充。原有用法已消失，棘轮机制自身的
# 失效条目检查要求一并删除相应记录。自该 PR 合入以来，清单就已过时，
# 这项测试也一直在 `main` 上失败。
FUTURE_FILL_PENDING: dict[tuple[str, str], str] = {}


def _future_fill_occurrences(tree: ast.AST) -> set[tuple[str, str]]:
    # 中文说明
    # 以 (op-label,) 表示的使用未来值的填充或居中窗口操作。返回的键不含相对路径。
    """(op-label,) future-aware fill / centered-window uses. Returns keys without relpath."""
    found: set[tuple[str, str]] = set()
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
            continue
        method = node.func.attr
        if method in ("bfill", "backfill"):
            found.add(("", "bfill"))
        elif method == "fillna":
            for kw in node.keywords:
                if (
                    kw.arg == "method"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value in ("bfill", "backfill")
                ):
                    found.add(("", "fillna_bfill"))
        elif method == "rolling":
            for kw in node.keywords:
                if (
                    kw.arg == "center"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value is True
                ):
                    found.add(("", "rolling_center"))
        elif method == "interpolate":
            for kw in node.keywords:
                if (
                    kw.arg == "limit_direction"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value in ("backward", "both")
                ):
                    found.add(("", "interpolate_backward"))
    return found


def test_no_future_aware_fill_or_centered_window() -> None:
    # 中文说明
    # 笔记本中不得使用后向填充或居中窗口，除非该用法已列入允许列表（用于事后绘图
    # 或静态序列填充），或已列入尚待审查的待办清单。
    """No backward fill / centered window in a notebook unless allowlisted (ex-post plot
    or static-series fill) or in the un-audited backlog."""
    live: set[tuple[str, str]] = set()
    for nb in _notebooks():
        try:
            tree = ast.parse(nb.read_text())
        except SyntaxError as exc:  # pragma: no cover
            raise AssertionError(f"{_rel(nb)}: could not parse ({exc})") from exc
        rel = _rel(nb)
        for _, op in _future_fill_occurrences(tree):
            live.add((rel, op))
    _assert_ratchet("future-aware-fill", live, FUTURE_FILL_ALLOWLIST, FUTURE_FILL_PENDING)
