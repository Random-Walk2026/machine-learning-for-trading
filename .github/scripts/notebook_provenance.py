# 中文说明
# 配对的 ``.py``/``.ipynb`` 笔记本的溯源标记与同步检查。
#
# 提交的 ``.ipynb`` 应当是在实际环境中使用生产参数执行*当前版本*的 ``.py`` 得到的结果。过时的渲染结果、TEST 模式的运行结果，以及在缺少依赖项（例如 CUDA-LightGBM）的环境中得到的运行结果，都不符合要求。本模块将执行情况作为溯源标记写入笔记本，并通过同步检查拒绝不符合要求的提交。这样，“修改了 ``.py``，却使用 TEST 模式或错误的环境运行，最后提交了过时的 ``.ipynb``”这类问题就能自动检出，无须依赖人工审查。
#
# 标记存放在 ``nb.metadata["ml4t_provenance"]`` 中::
#
#     source_py_blob : 执行时配对 .py 文件的 Git blob 哈希值
#     outputs_digest : 本次运行保存在笔记本中的输出摘要
#     library_digest : 配对 .py 文件所导入的仓库代码的摘要
#     executed_at    : ISO-8601 时间戳
#     executor       : 环境标签（例如 "ml4t-gpu"、"local-uv"）
#     production     : bool — 当且仅当参数覆盖保留完整的生产执行范围时为 True
#     parameters     : 执行方声明的本次运行所用的 papermill 参数覆盖项
#     notes          : 可选的自由文本（例如 "GPU 库: xgboost,lightgbm,catboost"）
#
# ``parameters`` 来自哪里，为什么不从笔记本中读取
# ----------------------------------------------------------------------------
#
# ``metadata.papermill.parameters`` 无法回答“*这次*运行是否使用了参数覆盖”。有两种机制会让旧参数残留下来，两种情况都可复现：
#
# 1. Papermill 不会清除这个字段。不带覆盖项重新执行时，上次运行的字典会原样保留，旁边却写入了新的 ``start_time``。于是时间戳对应本次运行，参数却对应较早的一次运行。
# 2. ``jupytext --sync`` 根据 ``.py`` 重建单元格列表，因此会移除 ``injected-parameters`` 单元格，但笔记本级的 ``metadata`` 原封不动。属于本次运行的标记被删除，过时的标记却被保留。
#
# 因此，由执行方声明参数，再由溯源标记记录该声明。未使用参数覆盖时指定 ``--production``，否则使用 ``--parameters '<json>'``。两者必须选其一，工具绝不自行推断。
#
# 这个选择说明运行时传入了哪些覆盖项，并不决定运行属于哪个级别。``production`` 的值根据参数计算，即使有覆盖项，只要每一项都符合 ``PRODUCTION_SAFE_PARAMETERS`` 的要求，运行也会被标记为生产运行。如果按标准流程运行时必须传入覆盖项，例如针对发生变化的总体重新运行时必须指定 ``SUPERSEDES_POPULATION``，就用 ``--parameters`` 声明，该次运行仍属于生产运行。``--production`` 只是空集的简写，无须工具另行判断某项声明是否属实。
#
# 如果笔记本*确实*保留了自身的执行证据，即单元格列表中 papermill 每次参数化运行都会重写的 ``injected-parameters`` 单元格，``stamp`` 就会据此核对声明，并拒绝写入与之矛盾的标记。写入标记时还会将 ``metadata.papermill.parameters`` 改写为声明的参数集，避免旧参数在标记写入后继续留存，日后与标记冲突。
#
# 三个容易混淆的摘要各自回答什么问题
# --------------------------------------------------------------------
#
# ``source_py_blob`` 回答“自写入标记以来，配对的 ``.py`` 是否有改动”。很长一段时间里，同步检查只有这一项，导致已被取代的结果仍有两条途径可以通过所有检查，进入 ``main``。
#
# ``outputs_digest`` 回答“这些输出是否由那次运行产生”。过去，只要 ``.py`` 未被改动，即使笔记本保存的是更早任意一次运行的输出，也能通过过期检查。摘要根据解析后的结构计算，先移除所有 ``execution_count`` 和每幅图的 ``alt``。因此，重新运行得到相同数值、重新格式化 JSON、同步正文修改或修正替代文本，都不会改变摘要。之所以允许最后一种修改，是因为已经证实重新执行无法改变图像，所以 ``alt_text_only_drift`` 已经放行这类修改。
#
# 摘要取自写入标记时磁盘上的内容，因此仅凭摘要无法发现某次运行根本没有写入文件。在 ``nohup ... &`` 下执行 ``nbconvert --execute --inplace`` 就会以退出码 0 结束，却不写入文件。由此得到的标记往后无论怎样自检都会吻合。``unwritten_run`` 能在这一状态仍可观察到的唯一时刻将其检出：``.py`` 已经改变，而输出与上一个标记记录的内容逐字节相同。如果笔记本确实具有足够的确定性，这项改动没有改变它打印的任何内容，就用 ``--allow-unchanged-outputs`` 明确说明。
#
# ``library_digest`` 回答“这次运行使用的是仓库中现在的代码吗”。案例研究中的数值由 ``case_studies/utils/*.py`` 计算，而 ``source_py_blob`` 从未涵盖这些文件。#606 一次修改了全部九个案例研究共用的 ``causal.py``，已提交的标记却仍为那些运行作证，尽管其输出对应的代码已不在当前文件树中。这个摘要涵盖配对 ``.py`` 直接或间接导入的仓库文件，计算时同时计入路径和内容。
#
# 同步检查（``check``）对每个受版本控制且带有标记的 ``.ipynb`` 执行以下检查：
#
# * ``source_py_blob`` 必须等于对当前配对的 ``.py`` 执行 ``git hash-object`` 得到的值（否则说明笔记本执行后 ``.py`` 已改动，判为 STALE），
# * 如果标记记录了 ``outputs_digest``，它必须与笔记本当前输出的摘要一致（否则说明保存的结果并非标记所记录的那次运行的产物，判为 OUTPUTS CHANGED），
# * 如果标记记录了 ``library_digest``，则进行比较，有差异时只*报告* LIBRARY DRIFT，仍允许通过。如果把差异判为失败，检查启用当天就会拦下三个案例研究中的至少五个笔记本。是否拦截与能否发现差异是两个独立的决定，
# * 如果标记不包含这两个摘要中的任何一个，说明它早于这两个字段，只计数，不判为失败。这两个字段出现之前写入的标记都不含它们，而那些笔记本都没有这两个字段要检测的缺陷，
# * ``production`` 必须为 True（否则说明提交的是 TEST 模式的运行结果），
# * 至少一个代码单元格必须留下执行证据，即输出或执行计数（否则说明标记附在一个没有任何实际运行作为依据的渲染结果上，判为 HOLLOW），并且
# * 标记不得与已提交的 ``injected-parameters`` 单元格矛盾（否则说明写入标记后，笔记本又使用覆盖项重新执行过）。
#
# 提交时允许两种状态，其中第二种让工作流程可以按顺序推进：
#
# 1. **已标记且同步** — 笔记本是按生产设置执行当前配对的 ``.py`` 得到的结果。上述检查均适用。
# 2. **已清理** — 既没有标记，也没有输出。此时笔记本并未声称执行过，因此没有运行结果会过时。``clear`` 可将笔记本置于此状态。编辑 ``.py``，运行 ``jupytext --sync``，执行 ``clear``，然后提交。以后执行笔记本时，即可恢复标记和相应的检查。如果不允许这种状态，已执行的笔记本就无法按规则提交修正，因为清除过时的标记会被判为 DE-STAMPED，保留它则会被判为 STALE。
#
# 同步检查仍须拒绝的是看似处于状态 (2) 却声称处于状态 (1) 的笔记本：它带有标记，却没有任何执行痕迹，即根据 ``.py`` 重建了渲染结果，未经运行便重新写入标记。这种状态判为 HOLLOW，检查失败。
#
# 没有标记的笔记本会被报告为“未经验证”，只有传入 ``--strict`` 才会判为失败。这是有意为之：标记机制逐步推行，每当按标准流程重新运行笔记本时再写入标记，同步检查只对已有溯源记录的笔记本强制执行。全部补齐后，再切换到 ``--strict``。
#
# **同步检查在哪里运行。** 检查在两处运行，各自回答不同的问题。提交前钩子检查*已暂存*的文件，因此其他会话留在工作树中的未暂存笔记本改动不会阻碍无关提交。CI 检查的是*本次变更*：对于拉取请求，运行 ``check --since <base>`` 检查请求涉及的笔记本。对于推送到 ``main`` 的变更，则与推送前的分支顶端提交比较。过时的渲染结果只有经过合并才会到达读者手中。CI 开始执行这项检查之前，检查从未覆盖合并操作：每次本地提交都会触发检查，真正发布内容的操作却一次也不会触发。
#
# 用法::
#
#     uv run python .github/scripts/notebook_provenance.py stamp <nb.ipynb> --executor ml4t-gpu --production
#     uv run python .github/scripts/notebook_provenance.py stamp <nb.ipynb> --executor ml4t-gpu --parameters '{"MAX_SYMBOLS": 5}'
#     uv run python .github/scripts/notebook_provenance.py stamp <nb.ipynb> --executor ml4t-gpu --production --notes "..."
#     uv run python .github/scripts/notebook_provenance.py clear <nb.ipynb>  # 以未执行状态提交
#     uv run python .github/scripts/notebook_provenance.py check          # 同步检查（仅检查带标记的笔记本）
#     uv run python .github/scripts/notebook_provenance.py check --strict  # 未经验证也判为失败
#     uv run python .github/scripts/notebook_provenance.py check --since origin/main  # 仅检查本分支的变更
#     uv run python .github/scripts/notebook_provenance.py check --since <tip> --no-merge-base  # 检查一次推送
"""Provenance stamp + sync gate for paired ``.py``/``.ipynb`` notebooks.

A committed ``.ipynb`` should be the *current* ``.py`` executed in a real
environment with production parameters — not a stale render, not a TEST-mode run,
not a run in an environment missing a dependency (e.g. CUDA-LightGBM). This module
stamps that fact into the notebook and provides a gate that rejects violations, so
"edited the ``.py``, ran TEST or the wrong env, committed a stale ``.ipynb``" is
caught mechanically instead of by review.

The stamp lives in ``nb.metadata["ml4t_provenance"]``::

    source_py_blob : git blob hash of the paired .py at execution time
    outputs_digest : digest over the outputs the run left in the notebook
    library_digest : digest over the repository code the paired .py imports
    executed_at    : ISO-8601 timestamp
    executor       : environment label (e.g. "ml4t-gpu", "local-uv")
    production     : bool — True iff overrides preserve the full production surface
    parameters     : the papermill parameter overrides, as declared by the executor
    notes          : optional free text (e.g. "GPU libs: xgboost,lightgbm,catboost")

Where ``parameters`` comes from, and why it is not read out of the notebook
----------------------------------------------------------------------------

``metadata.papermill.parameters`` cannot answer "was *this* run parameterized".
Two mechanisms make it a fossil, both reproducible:

1. Papermill does not clear it. Re-executing with no overrides leaves the previous
   run's dict in place next to a freshly written ``start_time``, so the timestamps
   describe the new run and the parameters describe an older one.
2. ``jupytext --sync`` rebuilds the cell list from the ``.py`` and so removes the
   ``injected-parameters`` cell, but notebook-level ``metadata`` survives
   untouched. The marker that belongs to the run is deleted and the stale one is
   kept.

So the executor states the parameters and the stamp records that statement:
``--production`` for an unparameterized run, or ``--parameters '<json>'``. One of
the two is required; this tool never infers.

That choice is about what the run carried, not about what tier it was. ``production``
is computed from the parameters, not from their absence: a run whose every override is
in ``PRODUCTION_SAFE_PARAMETERS`` stamps as production too. A canonical run that must
carry an override - ``SUPERSEDES_POPULATION`` on a re-run into a changed population -
declares it with ``--parameters`` and is still production. ``--production`` is
shorthand for the empty set, not a claim the tool would otherwise have to weigh.

Where the notebook *does* carry evidence of its own execution — papermill's
``injected-parameters`` cell, which lives in the cell list and is rewritten by
every parameterized run — ``stamp`` cross-checks the declaration against it and
refuses to write a stamp that contradicts it. Stamping also rewrites
``metadata.papermill.parameters`` to the declared set, so the fossil cannot
outlive the stamp and disagree with it later.

What the three digests each answer, because they are easy to confuse
--------------------------------------------------------------------

``source_py_blob`` answers "has the paired ``.py`` changed since somebody stamped
this". For a long time that was the whole gate, and it left two ways for a
superseded result to reach ``main`` with every check green.

``outputs_digest`` answers "are these the outputs that run produced". A notebook
whose ``.py`` is untouched passed the staleness check carrying outputs from any
earlier run. Computed over the parsed structure with every ``execution_count`` and
every figure ``alt`` removed, so re-running to the same values, reformatting the
JSON, folding in a prose edit and correcting alt text do not move it - the last
because ``alt_text_only_drift`` already forgives that edit, on the proven grounds
that re-executing cannot change the image.

The digest is written from whatever is on disk at stamp time, so it cannot by
itself catch a run that never wrote the file - ``nbconvert --execute --inplace``
under ``nohup ... &`` exits 0 and does exactly that, and the resulting stamp agrees
with itself forever. ``unwritten_run`` catches it at the only moment the state is
still visible: the ``.py`` moved and the outputs are byte-identical to what the
previous stamp recorded. ``--allow-unchanged-outputs`` answers it for a notebook
genuinely deterministic enough that the change altered nothing it prints.

``library_digest`` answers "did this run use the code that is here now". The
numbers in a case study are computed in ``case_studies/utils/*.py``, which
``source_py_blob`` never covered: #606 changed ``causal.py`` under all nine case
studies at once and the committed stamps went on claiming runs whose outputs
described code no longer in the tree. It digests the repository files the paired
``.py`` imports transitively, keyed by path as well as content.

Gate (``check``): for every tracked ``.ipynb`` that HAS a stamp,

* ``source_py_blob`` must equal ``git hash-object`` of the current paired ``.py``
  (else the ``.py`` changed since the notebook was executed — STALE),
* ``outputs_digest``, where the stamp records one, must match the notebook's
  current outputs (else the stored results are not the ones the stamped run
  produced — OUTPUTS CHANGED),
* ``library_digest``, where the stamp records one, is compared and *reported*
  rather than failed (LIBRARY DRIFT). Failing it would block at least five
  notebooks across three case studies on the day it lands, and that is a separate
  decision from being able to see the drift at all,
* a stamp carrying neither digest predates them both and is counted, not failed:
  every stamp written before they existed lacks them, and none of those notebooks
  has the defect the fields exist to catch,
* ``production`` must be True (else a TEST-mode run was committed),
* some code cell must show it ran - an output or an execution count (else the stamp
  is over a render nothing produced — HOLLOW), and
* the stamp must not contradict a committed ``injected-parameters`` cell (else the
  notebook was re-executed with overrides after it was stamped).

Two states are legal at commit time, and the second is what keeps the workflow
linear:

1. **Stamped and in sync** — the notebook is its current ``.py``, executed in
   production. The checks above apply.
2. **Cleared** — no stamp and no outputs. It makes no claim about a run, so there
   is nothing to be stale. ``clear`` puts a notebook in this state. Edit the
   ``.py``, ``jupytext --sync``, ``clear``, commit; execute later and the stamp and
   the checks come back. Without this the gate has no legal path for a correction
   to an already-executed notebook, because clearing the stale stamp read as
   DE-STAMPED and keeping it read as STALE.

The state the gate must still reject is the one that looks like (2) but claims (1):
a stamp over a notebook showing no trace of execution — a render rebuilt from the
``.py`` and re-stamped without a run behind it. That is HOLLOW and it fails.

Notebooks WITHOUT a stamp are reported as "unverified" but do not fail unless
``--strict`` is passed. This is deliberate: adoption is gradual — stamp notebooks
as they are re-run through the canonical path, and the gate enforces only where
provenance exists. Flip to ``--strict`` once the backfill is complete.

**Where this gate runs.** In two places, asking two different questions. The pre-commit hook
runs it over the *staged* files, so a notebook another session left dirty does not block an
unrelated commit. CI runs it over the *change*: ``check --since <base>`` on a pull request,
over the notebooks that pull request touches, and on a push to ``main`` against the previous
tip. A stale render only reaches a reader through a merge, and until CI ran this the gate
never covered a merge at all - it fired on every local commit and on nothing that publishes.

Usage::

    uv run python .github/scripts/notebook_provenance.py stamp <nb.ipynb> --executor ml4t-gpu --production
    uv run python .github/scripts/notebook_provenance.py stamp <nb.ipynb> --executor ml4t-gpu --parameters '{"MAX_SYMBOLS": 5}'
    uv run python .github/scripts/notebook_provenance.py stamp <nb.ipynb> --executor ml4t-gpu --production --notes "..."
    uv run python .github/scripts/notebook_provenance.py clear <nb.ipynb>  # commit it unexecuted
    uv run python .github/scripts/notebook_provenance.py check          # gate (stamped-only)
    uv run python .github/scripts/notebook_provenance.py check --strict  # also fail on unverified
    uv run python .github/scripts/notebook_provenance.py check --since origin/main  # this branch only
    uv run python .github/scripts/notebook_provenance.py check --since <tip> --no-merge-base  # a push
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
import tempfile
from collections.abc import Callable
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import NamedTuple

REPO_ROOT = Path(__file__).resolve().parents[2]
SKIP_PARTS = {"_reference", ".venv", ".git", ".ipynb_checkpoints"}
STAMP_KEY = "ml4t_provenance"
INJECTED_TAG = "injected-parameters"


class _ValidatedByConsumer:
    # 中文说明
    # 同步检查有意不校验其取值的参数覆盖项。
    #
    # 除此之外，允许列表会为每个参数名指定唯一能保留完整生产执行范围的值，因为下游没有任何环节能发现取另一个值的问题。例如，``FORCE_RETRAIN=False`` 会悄然复用缓存的拟合结果，后续检查都察觉不到。
    #
    # 这是允许列表的第二种条目类型，并非列表中的第二个条目。添加参数名并指定固定值，表示“这个覆盖项取此值时没有影响”。给参数加上此标记，则表示“这项覆盖根本不适合在同步检查中校验”。参数只有同时满足以下两个条件才能获得此标记：
    #
    # 1. 无论取什么值，都不会缩小执行范围。它只增加一项声明，不会省去任何工作，这一点使它有别于 ``FORCE_RETRAIN=False``。
    # 2. 使用该参数的代码会直接拒绝错误值，因此校验没有遗漏，只是移到了能够实际作出判断的位置。对于表示标识的值，同步检查本来就无从校验：正确值取决于运行时的注册表状态，而提交钩子无法获取该状态。
    #
    # 两个条件缺一不可。以后援引此先例申请豁免时，必须证明两者都成立。一个参数如果连第一个条件都不满足，就只是用一项声明掩盖了执行范围的缩减。
    """An override whose value this gate deliberately does not check.

    The allowlist otherwise pins each name to the one value that preserves the
    production surface, because nothing downstream would catch the other one -
    ``FORCE_RETRAIN=False`` silently reuses a cached fit and no later check notices.

    This is a second kind of allowlist entry, not a second entry. Adding a name with a
    pinned value says "this override is harmless at this value"; marking one with this
    says "this gate is the wrong place to check this override at all". A parameter
    earns the marker only when BOTH hold:

    1. No value of it can reduce the execution surface. It adds a declaration rather
       than removing work, which is what separates it from ``FORCE_RETRAIN=False``.
    2. The code that consumes it rejects a wrong value outright, so nothing is left
       unchecked - merely moved to where the check can actually be made. For an
       identity-bearing value the gate could not make it anyway: the correct one
       depends on registry state at run time, which a commit hook does not have.

    Both conditions, not either. A future exemption citing this precedent has to show
    both, and a name that fails the first is a reduced run wearing a declaration.
    """

    def __repr__(self) -> str:  # pragma: no cover - diagnostic only
        return "<validated by the consumer>"


VALIDATED_BY_CONSUMER = _ValidatedByConsumer()

PRODUCTION_SAFE_PARAMETERS: dict[str, object] = {
    "FORCE_REBACKTEST": True,
    "FORCE_RETRAIN": True,
    "USE_CACHE": False,
    # 指定本次运行取代的总体。针对发生变化的总体重新运行时，research/population.py 要求显式提供此值，由人工指定。它只增加一项声明，不会省去任何工作，因此不会缩小运行范围。其值若与当前总体的哈希值不完全相等，population.py 就会抛出异常。
    "SUPERSEDES_POPULATION": VALIDATED_BY_CONSUMER,
    # 本次运行取代的因果标识。它与 SUPERSEDES_POPULATION 属于同一类型，理由也相同：它只增加一项声明，不会省去任何工作，因此不会缩小运行范围。如果哈希值并非同一标签当前有效的规范标识，register_causal_run 就会拒绝它。
    "SUPERSEDES_CAUSAL": VALIDATED_BY_CONSUMER,
    # 指定本次运行取代的各个候选集版本，形式为从集合名称到被取代版本的映射。它与上面两项属于同一类型，获准列入的理由也相同：它只增加声明，不会省去任何工作，因此不会缩小运行范围。`candidate_set_supersedes` 只返回能解析为最新版本的项，而 `CandidateSet.create` 会拒绝它并未要求的哈希值，并指出实际需要的值。遗漏这一项的代价很高。替代关系检查要求读者在启动前声明尚未声明的版本，而每个已经运行过、用于冻结版本的笔记本都带有标记，因此编辑源码就会得到 STALE，必须完整重新渲染。五个 `us_equities_panel` 笔记本共冻结了十二个当前有效的版本，完整重新渲染的估算耗时合计为 44.15 h。缺少这一项时，在启动时传参也无法避开这项代价：运行会改用临时副本，读者看到的笔记本仍会显示本次运行所取代的那次运行结果。这正是 `nb-run.sh` 中关于 `SUPERSEDES_POPULATION` 的注释所描述的故障。
    "SUPERSEDES_SETS": VALIDATED_BY_CONSUMER,
    # 替换该窗口已有的留出集评估，不再添加第二次评估。由于这项操作会删除记录，有必要说明它为何可以列入允许列表。它不会减少本次运行的计算量：重新拟合、注册和每项检查仍会执行，而且笔记本已经确认，被删除的记录属于同一窗口中已被取代的版本。没有这个选项，即使一项修正改变了所有训练标识，也只能算出修正后的结果，无法将其落实到留出集评估，因为唯一的办法是为这一次运行修改笔记本源码，然后再改回去。
    "REPLACE_HOLDOUT": True,
}


def _coerce_bool(value: object) -> bool | None:
    # 中文说明
    # 将 Papermill 命令行中表示布尔值的输入转换为布尔值并返回。
    #
    # 同一个覆盖项通过 YAML 参数文件传入本模块时是 ``True``，通过 ``papermill -p`` 传入时是 ``"true"``（该选项会将所有值转为字符串），通过 JSON 声明传入时则是 ``1``。三者指的都是同一次运行，因此 ``1`` 和 ``"1"`` 必须转换为相同的值。否则，一种形式会被读作布尔值，另一种会被读作字符串 ``"1"``，比较时就会误报冲突。
    """Return a boolean for Papermill's bool-like CLI values.

    The same override reaches this module as ``True`` through a YAML parameter file,
    ``"true"`` through ``papermill -p`` (which stringifies everything), and ``1``
    through a JSON declaration. All three name the same run, so ``1`` and ``"1"``
    have to coerce alike — otherwise one form is read as a boolean and the other as
    the string ``"1"``, and comparing the two reports a contradiction that is not
    there.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "on"}:
            return True
        if normalized in {"false", "0", "no", "off"}:
            return False
    return None


def production_parameters(parameters: dict[str, object]) -> bool:
    # 中文说明
    # 判断参数覆盖是否保留了完整的生产执行范围。
    #
    # 这与“没有覆盖项”含义不同。按标准流程运行时可以使用参数覆盖，只要每一项都保留了完整的执行范围，就属于生产运行。只要出现允许列表之外的参数名，无论取什么值，都不能算作生产运行。
    """Whether overrides preserve the full production execution surface.

    Note that this is not "carries no overrides". A canonical run may legitimately be
    parameterized; what makes it production is that every override is one the surface
    survives. An unlisted name is never production, whatever its value.
    """
    for name, value in parameters.items():
        if name not in PRODUCTION_SAFE_PARAMETERS:
            return False
        expected = PRODUCTION_SAFE_PARAMETERS[name]
        if expected is VALIDATED_BY_CONSUMER:
            continue
        if _coerce_bool(value) is not expected:
            return False
    return True


def _normalize_value(value: object) -> tuple[str, object]:
    # 中文说明
    # 带标签的标量形式：``("bool", …)``、``("num", …)`` 或 ``("str", …)``。
    #
    # 标签用来区分 ``True`` 和数字 1。由于 ``bool`` 是 ``int`` 的子类，Python 会判定两者相等。如果没有标签，数值型覆盖项就可能与布尔型覆盖项匹配。
    #
    # 数值以 ``Decimal`` 类型比较，不使用 ``float``，因此即使超过 2**53，两个不同的整数也仍能区分。浮点数先经过 ``str`` 转换，这样字面量 ``0.1`` 就能匹配字符串 ``"0.1"``，而不会被展开为其二进制浮点表示对应的精确值。NaN 和正负无穷大均转换为小写文本再比较，因为 Decimal 类型的 NaN 与自身不相等，而同一非有限值的各种写法都必须归一为相同的形式。
    """Tagged scalar form: ``("bool", …)``, ``("num", …)`` or ``("str", …)``.

    The tag is what keeps ``True`` distinct from the number 1. Python treats them as
    equal — ``bool`` subclasses ``int`` — so an untagged form would let a numeric
    override match a boolean one.

    Numbers compare as ``Decimal`` rather than ``float``, so two integers that differ
    above 2**53 stay different. Floats route through ``str`` first, so the literal
    ``0.1`` matches the string ``"0.1"`` instead of its binary expansion. NaN and the
    infinities compare as lowercased text, because a Decimal NaN does not equal
    itself and every form of a non-finite value has to reach the same normal form.
    """
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, (int, float, str)):
        text = str(value).strip()
        try:
            number = Decimal(value if isinstance(value, int) else text)
        except (InvalidOperation, ValueError):
            return ("str", text)  # 根本不是数值
        if number.is_finite():
            return ("num", number)
        # 以 Decimal 自身的文本表示作为规范形式，既能让 `inf`、`Infinity` 和 `float("inf")` 得到相同结果，也能让 NaN 在比较时与自身相等。
        return ("str", str(number).lower())
    return ("str", str(value))


def _normalize_parameters(parameters: dict[str, object]) -> dict[str, object]:
    # 中文说明
    # 用于比较的参数集表示形式。
    #
    # Papermill 的 ``-p`` 会将每个值转为字符串，因此同一个覆盖项通过 YAML 文件传入时是 ``True``，通过命令行传入时是 ``"true"``。归一化后两者相等，因此不会误报参数声明与记录同一次运行的注入单元格相矛盾。
    #
    # 只有 ``PRODUCTION_SAFE_PARAMETERS`` 中的参数才按布尔值读取。其他参数保留其类型，因此 ``MAX_SYMBOLS = 1`` 仍与声明的 ``{"MAX_SYMBOLS": true}`` 矛盾，却与 ``{"MAX_SYMBOLS": "1"}`` 匹配。
    """Comparable form of a parameter set.

    Papermill's ``-p`` stringifies every value, so one override arrives as ``True``
    through a YAML file and ``"true"`` through the CLI. Normalizing lets the two
    compare equal, so a declaration is not reported as contradicting the injected
    cell that recorded the same run.

    Only the parameters in ``PRODUCTION_SAFE_PARAMETERS`` are read as booleans.
    Every other name keeps its type, so ``MAX_SYMBOLS = 1`` still contradicts a
    declared ``{"MAX_SYMBOLS": true}`` while matching ``{"MAX_SYMBOLS": "1"}``.
    """
    out: dict[str, object] = {}
    for name, value in parameters.items():
        if name in PRODUCTION_SAFE_PARAMETERS:
            coerced = _coerce_bool(value)
            if coerced is not None:
                out[name] = ("bool", coerced)
                continue
        out[name] = _normalize_value(value)
    return out


def injected_parameters(nb: dict) -> dict[str, object] | None:
    # 中文说明
    # 返回 papermill 在*本次*执行中注入的参数，未注入则返回 None。
    #
    # Papermill 写入一个带有 ``injected-parameters`` 标签的单元格，其中每个覆盖项对应一条字面量赋值语句。与 ``metadata.papermill.parameters`` 不同，这个单元格位于单元格列表中，因此不会脱离其所属运行而单独留存：参数化运行会重写它，``jupytext --sync`` 则会将它与配对 ``.py`` 中不存在的其他单元格一并移除。即便该单元格只是上次运行遗留下来的，后一次运行也执行了它，其参数值同样生效。因此，它可以作为已提交输出的执行证据，而元数据块不能。
    #
    # 没有这样的单元格时返回 None。未使用参数覆盖的运行*以及*此后经过同步的任何笔记本，通常都没有这个单元格。因此，缺少该单元格不能证明这是一次生产运行，这也正是执行方必须声明参数的原因。
    """Parameters papermill injected into *this* execution, or None if it did not.

    Papermill writes an ``injected-parameters``-tagged cell holding one literal
    assignment per override. Unlike ``metadata.papermill.parameters`` this lives in
    the cell list, so it cannot outlive the run it belongs to: a parameterized run
    rewrites it, and ``jupytext --sync`` drops it with every other cell that is not
    in the paired ``.py``. A cell that is merely left over from an earlier run was
    still executed by the later one — its values were in force either way — so it
    is evidence about the committed outputs, which the metadata block is not.

    Returns None when there is no such cell, which is the ordinary shape of an
    unparameterized run *and* of any notebook synced since. Absence is therefore
    not proof of a production run; that is why the executor must declare.
    """
    cells = [
        c for c in nb.get("cells", []) if INJECTED_TAG in (c.get("metadata", {}).get("tags") or [])
    ]
    if not cells:
        return None
    source = cells[-1].get("source", "")
    if isinstance(source, list):
        source = "".join(source)
    params: dict[str, object] = {}
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return params
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if not isinstance(target, ast.Name):
            continue
        try:
            params[target.id] = ast.literal_eval(node.value)
        except (ValueError, TypeError):
            params[target.id] = _non_literal_value(node.value)
    return params


def _non_literal_value(node: ast.expr) -> object:
    # 中文说明
    # 获取 ``literal_eval`` 无法处理的注入赋值语句所赋的值。
    #
    # Papermill 用函数调用表示非有限浮点数，例如 ``float('nan')``，因此必须将这一形式还原为数值，才能与声明的 ``float("nan")`` 比较。其他形式都按其自身的源码文本比较。
    """Value for an injected assignment that ``literal_eval`` will not take.

    Papermill spells a non-finite float as a call, ``float('nan')``, so that form
    has to come back as the number to compare against a declared ``float("nan")``.
    Anything else compares as its own source text.
    """
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in {"float", "int"}
        and len(node.args) == 1
        and not node.keywords
    ):
        constructor = float if node.func.id == "float" else int
        try:
            return constructor(ast.literal_eval(node.args[0]))
        except (ValueError, TypeError):
            pass
    return ast.unparse(node)


def iter_notebooks() -> list[Path]:
    out = []
    for p in REPO_ROOT.rglob("*.ipynb"):
        if SKIP_PARTS & set(p.parts):
            continue
        if p.name.startswith("_executed_") or p.name.startswith("_lock_"):
            continue
        out.append(p)
    return sorted(out)


def _changed_paths(ref: str, merge_base: bool, diff_filter: str | None = None) -> list[str]:
    # 中文说明
    # 返回相对于 ``ref`` 发生变更的路径，以仓库根目录为基准，可按变更类型筛选。
    #
    # 使用 ``-z``，因为同步检查不能仅仅由于文件名含有空格就漏掉笔记本。单独使用 ``--name-only`` 会给这类路径加上引号，随后的 ``.split()`` 又将其拆成无法匹配任何目标后缀的片段。这样，笔记本就会落在检查范围之外，未经检查便通过，而这正是同步检查绝不能放过的情况。
    #
    # 使用 ``--no-renames`` 是为了防止从另一端漏掉文件：重命名检测只报告目标路径，移动 ``.py`` 就会隐藏原路径，而该路径对应的笔记本此时已经过时。因此，这里将重命名作为一次删除加一次新增来处理。
    """Repo-relative paths changed relative to ``ref``, optionally by change type.

    ``-z``, because the gate must not lose a notebook for having a space in its name.
    Plain ``--name-only`` quotes such a path and ``.split()`` then tears it into
    fragments that match no suffix, so the notebook drops out of scope and passes
    unchecked - the one thing a gate must never do.

    ``--no-renames`` for the same reason from the other side: rename detection reports
    only the destination, so moving a ``.py`` would hide the source path whose notebook
    is now stale, and a rename arrives here as a delete plus an add instead.
    """
    spec = f"{ref}...HEAD" if merge_base else f"{ref}..HEAD"
    cmd = ["git", "diff", "--name-only", "-z", "--no-renames"]
    if diff_filter:
        cmd.append(f"--diff-filter={diff_filter}")
    cmd.append(spec)
    out = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout
    return [name for name in out.split("\0") if name]


def notebooks_orphaned_since(ref: str, merge_base: bool = True) -> list[str]:
    # 中文说明
    # 返回因本次变更而失去源文件的笔记本，即 ``.py`` 已删除、``.ipynb`` 仍保留的笔记本。
    #
    # 这是同步检查要捕获的最严重的过期情形：源文件已经消失，渲染结果便再也无法从源码重新生成。:func:`check_all` 无法发现这种情况，因为它的 ``paired_py() is None`` 分支无法区分刚刚失去配对源文件的笔记本和从未配对的笔记本。受版本控制的笔记本中有些是有意不配对的，因此必须依据变更差异来区分，单看当前文件树无法判断。
    """Notebooks this change left with no source: the ``.py`` deleted, the ``.ipynb`` kept.

    This is the strongest form of the staleness the gate exists to catch - a render whose
    source is gone can never be re-derived - and :func:`check_all` cannot see it, because
    its ``paired_py() is None`` branch cannot tell a notebook that was just orphaned from
    one that was never paired. Tracked notebooks are deliberately unpaired, so the
    distinction has to come from the diff rather than from the tree.
    """
    orphaned: list[str] = []
    for name in _changed_paths(ref, merge_base, diff_filter="D"):
        if not name.endswith(".py"):
            continue
        nb = (REPO_ROOT / name).with_suffix(".ipynb")
        if nb.exists() and not (SKIP_PARTS & set(nb.parts)):
            orphaned.append(f"{nb.relative_to(REPO_ROOT)} (deleted source: {name})")
    return sorted(orphaned)


def notebooks_changed_since(ref: str, merge_base: bool = True) -> list[Path]:
    # 中文说明
    # 返回相对于 ``ref`` 应由本次变更负责的笔记本。
    #
    # 只要修改了笔记本本身或其配对的 ``.py``，该笔记本就属于此次变更的检查范围，因为修改 ``.py`` 恰恰会使渲染后的笔记本过时。此次未涉及的笔记本由其他变更负责。
    #
    # ``merge_base`` 决定要回答哪个问题。对于拉取请求，问题是“本分支在目标分支的基础上增加了什么”，因此从合并基点开始比较（``ref...HEAD``），期间进入目标分支的提交不归本分支负责。对于推送，问题是“发布后的文件树变成了什么样”，因此必须直接与上一次的分支顶端提交比较（``ref..HEAD``）。强制推送可能回退该顶端提交中的笔记本，而从合并基点比较时完全看不到这次回退。
    """Notebooks this change is answerable for, relative to ``ref``.

    A change owns a notebook if it edited the notebook OR edited the paired ``.py``,
    since changing the ``.py`` is exactly what makes the rendered notebook stale.
    Notebooks nobody touched are somebody else's.

    ``merge_base`` picks which question is being asked. For a pull request it is "what
    does this branch add on top of the base", so the diff runs from the merge base
    (``ref...HEAD``) and commits that landed on the base meanwhile are not this branch's
    problem. For a push it is "what does the published tree become", so the diff must run
    against the previous tip itself (``ref..HEAD``) - a force-push can revert a notebook
    relative to that tip without the merge base ever seeing it.
    """
    owned: set[Path] = set()
    for name in _changed_paths(ref, merge_base):
        path = REPO_ROOT / name
        if path.suffix == ".ipynb":
            owned.add(path)
        elif path.suffix == ".py":
            nb = path.with_suffix(".ipynb")
            if nb.exists():
                owned.add(nb)
    return sorted(p for p in owned if p.exists() and not (SKIP_PARTS & set(p.parts)))


def paired_py(nb_path: Path) -> Path | None:
    # 中文说明
    # 通过 jupytext 与此笔记本配对的 .py 文件（同一目录、同一文件主名）。不存在时返回 None。
    """The .py jupytext-paired to this notebook (same dir + stem). None if absent."""
    cand = nb_path.with_suffix(".py")
    return cand if cand.exists() else None


def git_blob(path: Path, *, write: bool = False) -> str:
    # 中文说明
    # 工作树中文件当前内容的 Git blob SHA-1 哈希值。
    #
    # ``write=True`` 还会将对象写入对象库。凡是要把哈希值记录**在标记中**的调用方，都会传入这个选项。标记通过哈希值指明一个 blob，以便后续命令取出它并比较代码单元格。如果只计算哈希值而不存储对象，记下的就是一个尚不存在的对象的名称，只有暂存或提交 ``.py`` 时，对象才会出现。
    #
    # 在此之前，所有尝试解析标记的命令都会失败，错误消息还会要求“重新运行”。对于缺少一个松散对象的问题，这却是代价最高的处理方式。2026-09-11 当天有两组工作都遇到了这个问题，其中第二种情形还会接连出错：``sync-prose`` 成功后会重新写入标记，使之指向新的 blob，于是同一会话中的下一次同步会因为上一次刚写下的 SHA 而被拒绝。``nb-run`` 执行的是工作树中的代码，因此任务进行到一半时，某个 ``.py`` 已经执行、实际执行的版本却尚未提交，这是正常状态，并非错误。
    #
    # 比较操作无须存储对象，因此 ``check`` 和 ``library_digest`` 不启用此选项，以免每次扫描都为每个源文件写入一个松散对象。``git gc`` 会在宽限期过后清理未被引用的 blob。到那时，该 blob 对应的 ``.py`` 早已提交，blob 也已成为可达对象。
    """git blob SHA-1 of the file's current content (working tree).

    ``write=True`` also puts the object in the store, and every caller that records the hash
    **in a stamp** passes it. A stamp names a blob so that a later command can fetch it and
    compare code cells; hashing without storing writes down the name of something that does
    not exist yet, and the object only appears when the ``.py`` is staged or committed.

    Until then every command that resolves the stamp fails, and the message it fails with says
    "Re-run it" - which is the most expensive possible answer to a missing loose object. Two
    bands hit it the same day on 2026-09-11, and the second form is the one that bites twice:
    a successful ``sync-prose`` re-stamps to the new blob, so the next sync in the same session
    refuses on the sha the previous one just wrote. ``nb-run`` executes the working tree, so an
    executed ``.py`` that was never committed at the version that ran is the normal mid-task
    state, not an error.

    A comparison does not need the object stored, so ``check`` and ``library_digest`` leave it
    off rather than writing a loose object per source file on every sweep. An unreferenced blob
    is pruned by ``git gc`` after its grace period, which is long after the ``.py`` it describes
    has been committed and made it reachable.
    """
    return subprocess.run(
        ["git", "hash-object", *(["-w"] if write else []), str(path)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


# 这是 Papermill 自己的单元格，从不会保留到提交时。`nb-run.sh` 先写入标记，因为写入时需要用这个单元格核对所声明的参数，再移除单元格，以免 `jupytext --sync` 将实参值写入配对的 `.py`。这两处先后关系都是有意安排的，不能调换。这样一来，计算摘要时会比已提交的笔记本多算一个代码单元格，导致每次参数化生产运行都对未经改动的笔记本报告 OUTPUTS CHANGED。2026-09-07 的 etfs/18_holdout_predictions 就是如此，其唯一的覆盖项是可安全用于生产运行的 REPLACE_HOLDOUT。在这里排除该单元格，摘要才会对应笔记本提交时的形态，而这也是后续读取它时所见的唯一形态。
INJECTED_PARAMETERS_TAG = "injected-parameters"


def outputs_digest(nb: dict) -> str:
    # 中文说明
    # 按单元格顺序计算笔记本所保存输出的摘要。
    #
    # ``source_py_blob`` 回答的是“自写入标记以来，``.py`` 是否有改动”，这与“这些输出是否来自那次运行”是两个不同的问题。只要 ``.py`` 未被改动，笔记本就能带着更早任意一次运行的输出通过过期检查，即便那次运行早已被取代。确实有过时的结果由此进入了 ``main``：在 ``nohup ... &`` 下执行 ``nbconvert --execute --inplace`` 会以退出码 0 结束，却不重写笔记本，于是代理给仍保存着上次运行输出的文件写入了标记。
    #
    # 摘要根据解析后的结构计算，不依赖文件的原始字节，因此重新格式化、调整缩进或采用不同的 ``json.dumps`` 写法都不会改变摘要。计算时会剔除所有 ``execution_count``：内核每次运行都会重新编号，``strip_papermill_cell_metadata`` 等函数也可能将其清除，而这两种操作都不会改变笔记本报告的任何一个值。
    #
    # 排除 Markdown 单元格的理由与设置 ``sync-prose`` 的理由相同：正文没有输出，因此将正文修改同步到已经执行过的笔记本中，不应使该次运行的记录失效。
    """A digest over the outputs this notebook stores, in cell order.

    ``source_py_blob`` answers "has the ``.py`` changed since somebody stamped
    this", which is not the same question as "did these outputs come from that
    run". A notebook whose ``.py`` is untouched passes the stale check carrying
    outputs from any earlier run - including a superseded one - and that is a real
    path a stale result took to ``main``: ``nbconvert --execute --inplace`` under
    ``nohup ... &`` exits 0 without rewriting the notebook, so the agent stamps a
    file that still holds the previous run's outputs.

    Computed over the parsed structure rather than the file's bytes, so
    reformatting, a re-indent or a different ``json.dumps`` cannot move it. Every
    ``execution_count`` is dropped: the kernel renumbers those on each run and
    ``strip_papermill_cell_metadata`` and friends may clear them, and neither
    changes a single value the notebook reports.

    Markdown cells are excluded for the same reason ``sync-prose`` exists: prose
    carries no output, so folding a prose edit into an executed notebook must not
    invalidate the record of the run.
    """
    payload = [
        _normalized_outputs(c.get("outputs") or [])
        for c in _code_cells(nb)
        if INJECTED_PARAMETERS_TAG not in (c.get("metadata") or {}).get("tags", [])
    ]
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def _code_cells(nb: dict) -> list[dict]:
    return [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]


# 计算哈希前移除这些字段。`execution_count` 是内核计数器，每次运行都会
# 重新编号，清理元数据时也会将其清空。它不代表笔记本报告的任何值。
# `alt` 是图像的替代文本。`alt_text_only_drift` 已允许修改 `.py` 中的这段文本，
# 因为已证实重新执行无法改变图像，而这一获准的工作流程还要求
# 同步修正输出中对应的元数据。如果把替代文本计入哈希，文档规定的这项修正
# 就会被判为结果发生变化。这样，改写四句话就得重新运行 90 分钟，
# 而这条例外规则正是为了免去
# 这项开销。
VOLATILE_OUTPUT_KEYS = frozenset({"execution_count", "alt"})


def _normalized_outputs(value: object) -> object:
    if isinstance(value, dict):
        return {
            k: _normalized_outputs(v) for k, v in value.items() if k not in VOLATILE_OUTPUT_KEYS
        }
    if isinstance(value, list):
        return [_normalized_outputs(v) for v in value]
    return value


def _module_candidates(module: str, from_dir: Path) -> list[Path]:
    # 中文说明
    # 仓库内 ``module`` 的可能位置，最具体的位置排在最前。
    #
    # 仓库有两种导入机制，因此有两个查找起点。带点号的名称
    # 从仓库根目录解析（``case_studies.utils.causal``）。不带限定的名称还可以
    # 从发起导入的文件所在目录解析，因为 ``sitecustomize`` 会把每个
    # ``NN_*`` 章节目录追加到 ``sys.path``。只有这样，才能导入
    # 章节中的 ``async_utils``。
    """Where a repo-local ``module`` could live, most specific first.

    Two roots, because the repository has two import mechanisms. Dotted names
    resolve from the repo root (``case_studies.utils.causal``). A bare name also
    resolves from the importing file's own directory, because ``sitecustomize``
    appends every ``NN_*`` chapter directory to ``sys.path`` - which is the only
    reason a chapter's ``async_utils`` is importable at all.
    """
    parts = module.split(".")
    # 带点号的名称也要从两个起点查找。`17_portfolio_construction/deepm/` 是章节目录内的一个
    # Python 包，因此 `import deepm.model` 从章节目录解析，
    # 而非从仓库根目录解析。此前只查找仓库根目录，导致计算该章
    # 投资组合配置的代码完全没有计入摘要。
    roots = [from_dir, REPO_ROOT]
    out: list[Path] = []
    for root in roots:
        base = root.joinpath(*parts)
        out += [base.with_suffix(".py"), base / "__init__.py"]
    return out


def _imported_modules(tree: ast.AST, py: Path) -> set[str]:
    # 中文说明
    # *py* 导入的模块名，其中相对导入已解析为点分名称。
    """Module names *py* imports, with relative imports resolved to dotted names."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                # 在 case_studies/utils/ 中，`from . import x` 对应 case_studies.utils.x
                package = py.resolve().parent
                for _ in range(node.level - 1):
                    package = package.parent
                try:
                    prefix = ".".join(package.relative_to(REPO_ROOT).parts)
                except ValueError:
                    continue
                base = f"{prefix}.{node.module}" if node.module else prefix
            else:
                base = node.module or ""
            if not base:
                continue
            names.add(base)
            # `from case_studies.utils import causal` 的模块名位于别名节点中，
            # 而非 `node.module` 中。该别名指向的正是发生变更的文件。
            names.update(f"{base}.{a.name}" for a in node.names if a.name != "*")
    return names


def repo_local_sources(py: Path) -> list[Path]:
    # 中文说明
    # *py* 直接或间接导入的所有仓库文件，按相对于仓库根目录的路径排序。
    #
    # 案例研究笔记本中的数值由 ``case_studies/utils/*.py`` 计算，
    # 而 ``source_py_blob`` 不涵盖这些文件。#606 修改了九个案例研究共用的
    # ``causal.py``，一次影响了全部九个案例。已提交的戳记仍为原先的运行作证，
    # 但这些输出反映的代码已不在当前文件树中，例如 ``analysis_rows`` 88695 -> 88633。
    # 仓库里没有任何记录能回答“这次运行用的是现在这里的代码吗”，
    # 这正是检查发现的问题。
    #
    # 这种方法只能尽力查找：通过 ``importlib``、插件注册表或字符串名称加载的
    # 模块对 ``ast`` 不可见。它覆盖静态导入图，
    # 案例研究的辅助模块就在这张图中。
    """Every repository file *py* imports, transitively, sorted repo-relative.

    The numbers in a case-study notebook are computed in ``case_studies/utils/*.py``,
    which ``source_py_blob`` does not cover. #606 changed ``causal.py`` under all
    nine case studies at once, and the committed stamps went on claiming runs whose
    outputs described code no longer in the tree - ``analysis_rows`` 88695 -> 88633
    among them. Nothing in the repository could answer "did this run use the code
    that is here now", and that absence was the finding.

    Best effort by construction: a module reached through ``importlib``, a plugin
    registry or a string name is invisible to ``ast``. It covers the import graph,
    which is where the case-study helpers are.
    """
    seen: set[Path] = set()
    queue = [py.resolve()]
    while queue:
        current = queue.pop()
        if current in seen or not current.is_file():
            continue
        seen.add(current)
        try:
            tree = ast.parse(current.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError, OSError):
            continue
        for module in _imported_modules(tree, current):
            for candidate in _module_candidates(module, current.parent):
                if candidate.is_file():
                    queue.append(candidate.resolve())
                    break
    return sorted(p for p in seen - {py.resolve()} if _within_repo(p))


def _within_repo(path: Path) -> bool:
    try:
        path.relative_to(REPO_ROOT)
    except ValueError:
        return False
    return SKIP_PARTS.isdisjoint(path.parts)


def library_digest(py: Path) -> str:
    # 中文说明
    # *py* 直接或间接导入的仓库代码的摘要。
    #
    # 路径和内容都参与计算，因此移动模块也算偏移。即使导入图为空，
    # 仍有对应的摘要，从而可以区分“未导入仓库内的模块”
    # 和“未记录”。
    """A digest over the repository code *py* imports, transitively.

    Keyed by path as well as content, so moving a module is drift too. An empty
    import graph still has a digest, which keeps "no repo-local imports" distinct
    from "not recorded".
    """
    lines = [f"{p.relative_to(REPO_ROOT).as_posix()}:{git_blob(p)}" for p in repo_local_sources(py)]
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


ALT_FUNCS = frozenset({"show_with_alt", "show_plotly_with_alt"})

# `_blank_alts` 为每次使用替代文本的调用返回的信息。普通字面量返回其文本。动态生成的
# 替代文本返回按源码顺序排列的文字片段，因为无法仅凭源码确定渲染后的字符串。
# 其他形式无法确定，按原样保留在 AST 转储中。
_AltText = str | tuple[str, ...] | None


def _alt_call_name(func: ast.expr) -> str | None:
    # 中文说明
    # 返回无前缀调用 ``f(...)`` 或带限定名的调用 ``mod.f(...)`` 中的函数名，其他情况返回 None。
    #
    # 仓库中两种写法都有：``from utils.style import show_plotly_with_alt``
    # 对应无前缀调用，``import utils.style as style`` 对应带限定名的调用。
    # 此前只匹配 ``ast.Name``，带限定名的调用无法适用例外规则，
    # 所以修正这类调用的图注后，运行结果仍会被判为过期。
    """The called name for a bare ``f(...)`` or a qualified ``mod.f(...)``, else None.

    Both forms occur in the corpus: ``from utils.style import show_plotly_with_alt``
    gives the bare call, and ``import utils.style as style`` gives the qualified one.
    Matching only ``ast.Name`` left the qualified form outside the exception, so a
    corrected caption there was still read as a stale run.
    """
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _percent_cells(src: str) -> list[tuple[str, str, str]]:
    # 中文说明
    # 每个 jupytext 百分号格式单元格对应的（标记行，类型，正文）。
    #
    # 这里特意比较单元格结构和原始源码。AST 看不到三种会影响笔记本输出的变化：末尾的分号会抑制单元格的自动显示；移动 ``# %%`` 会改变哪些代码同属一个单元格，从而改变哪个表达式位于该单元格末尾；更改单元格标签会改变该单元格的处理方式。这三种变化都不会改变 AST，因此仅比较 AST 就会将它们全部放行。
    """(marker line, kind, body) per jupytext percent cell.

    Comparing cell structure and raw source, rather than an AST, is deliberate. An AST
    is blind to three things that change a notebook's outputs: a trailing semicolon,
    which suppresses a cell's automatic display; a moved ``# %%``, which changes which
    code shares a cell and therefore which value is the cell's last expression; and a
    changed cell tag, which changes how the cell is treated. All three leave the AST
    identical, so an AST comparison would forgive them.
    """
    cells: list[tuple[str, str, list[str]]] = []
    marker, kind, buf = "", "code", []
    for line in src.splitlines(keepends=True):
        if line.startswith("# %%"):
            cells.append((marker, kind, buf))
            marker = line
            kind = "markdown" if "[markdown]" in line or "[raw]" in line else "code"
            buf = []
            continue
        buf.append(line)
    cells.append((marker, kind, buf))
    return [(m, k, "".join(b)) for m, k, b in cells]


def _code_bodies(src: str) -> list[str]:
    # 中文说明
    # *src* 中各代码单元格的正文，与笔记本的代码单元格一一对齐。
    #
    # ``_percent_cells`` 总会把第一个 ``# %%`` 标记之前的内容作为首个条目返回。
    # 在 jupytext 百分号格式文件中，这部分是 YAML 文件头注释。由于没有标记指明其他类型，
    # 它会被标为 ``code``。这个条目并非单元格，在笔记本中也没有对应项，
    # 所以直接将源码正文与笔记本单元格依次配对，会让两者错开一位，
    # 导致所有笔记本都被拒绝。与 ``_percent_cells`` 相比，唯一的区别就是去掉该条目。
    # 正是这一步决定了单元格能否正确对齐，
    # 也避免了程序悄无声息地拒绝处理所有笔记本。
    """Code-cell bodies of *src*, aligned one-to-one with a notebook's code cells.

    ``_percent_cells`` always emits a leading entry for whatever precedes the first
    ``# %%`` marker - in a jupytext percent file that is the YAML header comment - and
    labels it ``code`` because no marker said otherwise. It is not a cell and the notebook
    has no counterpart for it, so anything zipping source bodies against notebook cells is
    off by one and rejects every notebook. Dropping it is the only difference from
    ``_percent_cells``, and it is the difference between a working alignment and one that
    silently declines to do its job.
    """
    cells = _percent_cells(src)
    # 必须既没有标记，也没有代码。jupytext 百分号格式文件在第一个 `# %%` 之前
    # 以 YAML 文件头注释开头，这里去掉的就是这段注释。完全没有标记的独立代码片段
    # 也有一个空标记，但其正文就是第一个单元格。去掉它会让后续所有单元格
    # 都错开一位，结果是所有笔记本一律被拒绝，连判断结果都得不到。
    # 这种一律拒绝在这里看起来就像“没有符合条件的笔记本”。
    if cells and cells[0][0] == "":
        body = cells[0][2]
        if all(not ln.strip() or ln.lstrip().startswith("#") for ln in body.splitlines()):
            cells = cells[1:]
    return [body for _, kind, body in cells if kind == "code"]


def _alt_literal_spans(arg: ast.expr) -> list[ast.Constant] | None:
    # 中文说明
    # 替代文本参数中的字符串常量，每个常量都标明是独立字面量还是 f-string 的一部分。
    #
    # 对于普通字面量，一个常量就是整个参数。f-string（包括任一部分为 f-string 的
    # 隐式拼接）对应一个 ``ast.JoinedStr`` 节点，其 ``values`` 中
    # 交错排列着表示文字的 ``Constant`` 和表示表达式的 ``FormattedValue``。
    # 不重新执行时，只有文字部分可以安全修改。将
    # ``{leader['ic_mean']:+.3f}`` 改为 ``{leader['ic_std']:+.3f}`` 会改变替代文本对数据的描述，
    # 因此表达式部分会保留在 AST 转储中。只要改动其中一个，
    # 结果就理应判为过期。
    #
    # 其他情况返回 None，例如用变量传入替代文本。调用方会报告其内容无法确定，
    # 不会猜测。
    """The string constants of an alt argument, each flagged standalone or in-f-string.

    A plain literal is one constant that is the whole argument. An f-string - including
    an implicit concatenation where any part is one - is an ``ast.JoinedStr`` whose
    ``values`` interleave ``Constant`` prose with ``FormattedValue`` expressions, and
    only the prose is safe to edit without re-executing. Changing
    ``{leader['ic_mean']:+.3f}`` to ``{leader['ic_std']:+.3f}`` changes what the alt
    asserts about the data, so the expression parts stay in the AST dump and moving one
    is stale, exactly as it should be.

    None for anything else - an alt passed as a variable, say - which the caller reports
    as unknowable rather than guessing at.
    """
    if isinstance(arg, ast.Constant):
        return [arg] if isinstance(arg.value, str) else None
    if isinstance(arg, ast.JoinedStr):
        parts: list[ast.Constant] = []
        for value in arg.values:
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                parts.append(value)
            elif not isinstance(value, ast.FormattedValue):
                return None
        return parts
    return None


def _alt_argument(node: ast.Call) -> ast.expr | None:
    # 中文说明
    # ``ALT_FUNCS`` 调用的替代文本参数，可以按位置传入，也可以按关键字传入。
    #
    # 此前只读取 ``node.args[1]``，使 ``sync-alt`` 无法处理
    # ``show_plotly_with_alt(fig, alt=...)``：它只有一个位置参数，因此整个调用被跳过，
    # 替代文本没有被置空，措辞修正也就被判为普通的源码偏移。
    # 作者看到的提示是“代码单元格 N 存在替代文本字面量以外的差异……
    # 请重新运行笔记本”。这种看似合理的错误判断比显式报错代价更高，
    # 因为它恰好堵住了文档为这类修正提供的
    # 低成本途径。
    #
    # 如果调用根本没有指定替代文本，则返回 ``None``。和替代文本内容无法确定时一样，
    # 该调用会原样保留在 AST 转储中。
    """The alt argument of an ``ALT_FUNCS`` call, whether positional or by keyword.

    Reading ``node.args[1]`` alone made ``sync-alt`` unreachable for
    ``show_plotly_with_alt(fig, alt=...)``: one positional argument, so the call was
    skipped, its alt was never blanked, and a corrected wording compared as ordinary
    source drift. What the author saw was "code cell N differs for something other
    than an alt literal ... Re-run the notebook" - a plausible wrong answer rather
    than a visible failure, which is the expensive kind, because the documented cheap
    path for the correction is the one it closes.

    Returns ``None`` when the call names no alt at all, which is left in the AST dump
    the way an unknowable alt is.
    """
    if len(node.args) >= 2:
        return node.args[1]
    for keyword in node.keywords:
        if keyword.arg == "alt":
            return keyword.value
    return None


def _blank_alts(code: str) -> tuple[ast.Module, list[_AltText]] | None:
    # 中文说明
    # （解析 *code* 得到并已统一替换各替代文本文字部分的语法树，按源码顺序排列的替代文本）。
    #
    # 如果无法解析 *code*，则返回 None。置空操作直接作用于语法树：
    # 在同一个参数中，f-string 的文字片段与隐式拼接中带引号的字符串片段
    # 属于同一种 AST 节点，只有查看原始文本才能区分。
    # 如果直接在源码中用占位符覆盖它们，就得先猜是哪种形式。
    # 一旦猜错，就会生成无法解析的源码，例如
    # ``show_plotly_with_alt(fig, <alt> f"...")``，导致整个笔记本
    # 无法适用这条例外规则。直接设置常量值就不必区分两种形式，也正合调用方的需要：
    # 最终要转储和比较的本来就是语法树。
    #
    # 两种形式的替代文本都会被置空，区别在于返回的内容。普通字面量返回原文，
    # 调用方可以要求输出中的替代文本与原文完全一致。动态生成的替代文本则按顺序
    # 返回各个文字片段，因为无法仅凭源码确定渲染后的文本。调用方只能要求
    # 这些片段仍按原顺序出现在输出保存的替代文本中。
    #
    # 这项改动的目的就是将动态替代文本中的文字部分也置空。根据计算值来编写
    # 替代文本是正确的做法：这样能让图像描述始终与图像一致，几次推送审查也都提出过这一要求。
    # 如果把这些文字片段留在参与比较的转储中，那么修正 `case_studies/fx_pairs/06_linear` 或
    # `cme_futures/07_gbm` 的措辞就得完整地重新执行，而相邻笔记本中普通字面量
    # 替代文本的相同修正却可以直接作为差异接受。这与例外规则的初衷恰好相反，
    # 偏偏受到影响的正是那些直接从数据框读取数值来描述图像的笔记本。
    #
    # 不属于这两种形式的替代文本（例如变量）以 ``None`` 返回，并在树中保持原样，
    # 因此对它的任何改动都会被识别为普通的源码偏移。必须保留这一返回项，
    # 因为如果将它丢弃，后面每一项的位置都会与输出中保存的替代文本
    # 错开。
    """(*code* parsed with every alt's prose neutralised, the alts in source order).

    None if *code* does not parse. The blanking is done on the tree rather than on the
    source: a prose segment inside an f-string and a quoted piece of an implicit
    concatenation are the same kind of AST node in the same argument, and only their
    source text tells them apart. Writing a placeholder over either one textually means
    guessing which, and getting it wrong produces source that does not parse -
    ``show_plotly_with_alt(fig, <alt> f"...")`` - which makes the whole exception
    unavailable for that notebook. Setting the constant's value leaves the question
    unasked, and it is what the caller wanted anyway: the tree is what gets dumped and
    compared.

    Both shapes of alt are blanked, and the difference is in what is reported back. A
    plain literal reports its text, which the caller can require the outputs to carry
    exactly. A computed alt reports its prose segments in order, because its rendered
    text is not knowable from the source - the caller can only require that those
    segments still appear, in order, inside whatever the outputs carry.

    Blanking the computed ones is the point of this change. Writing alt text against
    computed values is the right thing to do: it is what stops a description drifting
    from its figure, and several push reviews have asked for it. Leaving those spans in
    the compared dump priced a wording fix to `case_studies/fx_pairs/06_linear` or
    `cme_futures/07_gbm` at a full re-execution, while the same fix to a plain-literal
    alt next door was accepted as a diff - the opposite of what the exception exists
    for, applied to exactly the notebooks that read their figures off the frame.

    An alt that is neither shape - a variable, say - is reported as ``None`` and left
    untouched in the tree, so any edit to it is caught as ordinary source drift. It is
    reported rather than dropped because dropping it would misalign every later
    position against the carried alts.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None

    found: list[tuple[tuple[int, int], _AltText]] = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and _alt_call_name(node.func) in ALT_FUNCS):
            continue
        arg = _alt_argument(node)
        if arg is None:
            continue
        position = (arg.lineno, arg.col_offset)
        parts = _alt_literal_spans(arg)
        if parts is None:
            found.append((position, None))
            continue
        alt: _AltText = (
            parts[0].value if isinstance(arg, ast.Constant) else tuple(c.value for c in parts)
        )
        for const in parts:
            const.value = "<alt>"
        found.append((position, alt))
    # ast.walk 按广度优先顺序遍历，并不遵循源码顺序；用来与之比较的输出
    # 则按源码顺序排列。
    found.sort(key=lambda item: item[0])
    return tree, [alt for _, alt in found]


def _semicolon_flags(code: str, tree: ast.Module) -> tuple[bool, ...]:
    # 中文说明
    # 按源码顺序标明每条顶层语句是否以 ``;`` 结尾。
    #
    # AST 不记录这一信息，但它会影响输出：如果单元格的最后一个表达式以分号结尾，
    # Jupyter 就不会自动显示其值。因此，``summary``
    # 和 ``summary;`` 会生成相同的 AST，却得到不同的笔记本。只需考虑顶层语句，
    # 因为只有最后一条顶层语句可能自动显示。
    """Whether each top-level statement is terminated by ``;``, in source order.

    An AST cannot see this and it changes the outputs: Jupyter suppresses the automatic
    display of a cell's last expression when it ends with a semicolon, so ``summary``
    and ``summary;`` produce identical ASTs and different notebooks. Only top-level
    statements matter, because only the last of them is auto-displayed.
    """
    lines = code.encode("utf-8").splitlines()
    flags = []
    for stmt in tree.body:
        if stmt.end_lineno is None or stmt.end_col_offset is None:
            flags.append(False)
            continue
        line = lines[stmt.end_lineno - 1] if stmt.end_lineno - 1 < len(lines) else b""
        rest = line[stmt.end_col_offset :].split(b"#", 1)[0].strip()
        flags.append(rest.startswith(b";"))
    return tuple(flags)


_PAPERMILL_MARKER = re.compile(r"\s+papermill=\{.*\}(?=(?:\s+[A-Za-z_][A-Za-z0-9_-]*=)|\r?\n?$)")


def _comparable(
    src: str, *, strip_papermill: bool = False, blank_alts: bool = True
) -> list[tuple] | None:
    # 中文说明
    # 将 *src* 中的各个单元格精简为修改替代文本时应保持不变的部分。
    #
    # 每个单元格保留标记行和类型。代码单元格还保留替代文本文字置空后的 AST 转储和分号标志。转储时省略节点属性，因此，无论是加长替代文本字符串，还是用 ``ruff format`` 调整调用的换行，都不会改变转储结果。这两种变化只涉及格式，不会改变输出。
    #
    # AST 遗漏的信息会显式补回。标记行包含单元格标签，因此更改标签算作变更。单元格列表保留 ``# %%`` 边界，因此移动边界也算作变更。边界决定哪些代码同属一个单元格，进而决定哪个表达式位于该单元格末尾。分号标志记录是否抑制自动显示。
    #
    # Markdown 单元格的正文会被舍弃。它在 ``.py`` 中是注释，不影响输出，因此文字可以自由修改，单元格的标记和位置仍参与比较。
    #
    # ``blank_alts=False`` 会将替代文本字面量保留在转储中，供调用方判断差异是否仅涉及*正文*。``alt_text_only_drift`` 适合将这些字面量置空，因为它还会检查输出是否已包含新的替代文本。缺少这项检查的调用方会将替代文本修正误判为正文修改，继而保留仍含旧文本的输出元数据。
    """Cells of *src* reduced to what an alt-text edit is allowed to leave alone.

    Per cell: the marker line, the kind, and for a code cell an alt-blanked AST dump
    plus its semicolon flags. The AST dump is taken without attributes so that neither
    a longer alt string nor ``ruff format`` rewrapping a call can move it - both are
    formatting, and formatting cannot change an output.

    What the AST would miss is added back explicitly. The marker line carries the cell
    tags, so retagging is a change. The list of cells carries the ``# %%`` boundaries,
    so moving one is a change - it decides which code shares a cell and therefore which
    value is the cell's last expression. The semicolon flags carry display suppression.

    A markdown cell's body is dropped: it is a comment in the ``.py`` and cannot affect
    outputs, so its text may change freely while its marker and position still count.

    ``blank_alts=False`` keeps the alt literals in the dump, which is what a caller wants
    when it is deciding whether a drift is *prose*. Blanking them is right for
    ``alt_text_only_drift``, which pairs it with a check that the outputs already carry the
    new alt; a caller without that check would read a corrected alt as prose and then
    preserve output metadata still holding the old text.
    """
    out: list[tuple] = []
    for marker, kind, body in _percent_cells(src):
        if strip_papermill:
            marker = _PAPERMILL_MARKER.sub("", marker)
        if kind != "code":
            # 只有正文确实全是注释时才将其舍弃。百分号格式的 Markdown 单元格
            # 只包含注释，因此只要有一行不是注释，就说明标记与内容不符，
            # 此时舍弃正文就会隐藏可执行代码。
            # 实测发现，在开始比较正文之前，在真实笔记本的最后一个 `# %% [markdown]` 标记之后
            # 追加 `fig;` 也会被放行。
            if all(not ln.strip() or ln.lstrip().startswith("#") for ln in body.splitlines()):
                out.append((marker, kind))
            else:
                out.append((marker, kind, body))
            continue
        if blank_alts:
            blanked = _blank_alts(body)
            if blanked is None:
                return None
            tree = blanked[0]
        else:
            try:
                tree = ast.parse(body)
            except SyntaxError:
                return None
        # 分号标志读取原始正文。如今置空只会修改常量的值，
        # 因此树中的每个位置仍对应原始源码中的位置。
        out.append((marker, kind, ast.dump(tree), _semicolon_flags(body, tree)))
    return out


def alt_text_only_drift(stamped_blob: str, py: Path, nb: dict) -> bool:
    # 中文说明
    # 是否能证实源码偏移不可能改变执行所得的输出。
    #
    # 戳记记录执行时的 ``.py`` blob，而对 ``.py`` 的任何编辑都会改变 blob，
    # 因此即使只修正了图像描述，检查也会要求重新执行笔记本。
    # 对于替代文本，这个判断有误，而且代价高昂：
    # ``show_plotly_with_alt`` 发布 ``metadata={..., "image/png": {"alt": alt}}``，
    # 图像本身取自 ``fig._repr_mimebundle_()``，后者根本不会接触替代文本字符串。
    # 因此，笔记本输出元数据中的替代文本是源码字面量的逐字副本，
    # 为了修改它而重新执行也不会产生不同的计算输出。
    # 在 ``nasdaq100_microstructure/04`` 中，换个说法写四句话就要耗费 90 分钟和 43 GB。
    #
    # 如果配对的两个文件现在都声明了 ``cell_metadata_filter: tags,-all``，
    # 移除内联的 Papermill 执行元数据也不会影响输出。Papermill
    # 会将计时和状态信息写入单元格标记，Jupyter 不会执行这些值。
    # 使用这个精确的过滤条件可以防止它们在下次同步时再次出现。
    #
    # 以下两个条件必须同时成立，而且都可以客观检验：
    #
    # * 所有单元格都一一对齐，标记、类型、顺序相同。将替代文本字面量置空后，每个代码单元格的
    #   源码都逐字节一致，因此实际执行的内容没有变化。只有 Markdown 正文可以自由修改，
    #   因为它们在 ``.py`` 中都是注释。
    #   同时还须满足下一项。
    # * 笔记本输出元数据中的每段替代文本都已与其所在单元格中的字面量相等，因此磁盘上的输出
    #   就是这份源码会产生的输出。如果替代文本由 f-string 构建，仅凭源码无法确定
    #   渲染后的文本。这时要求源码中的文字片段仍按原顺序出现在已保存的替代文本中，
    #   而插值位于各片段之间。
    #   两种形式遵循同一原则，只在确有必要时
    #   放宽要求。
    #
    # 其他情况，包括常量变更、调用顺序调整、末尾分号变动、移动 ``# %%`` 或输出中缺少
    # 对应的替代文本，都判为过期。识别这些情况正是戳记的用途。
    """Whether source drift is proven unable to change the executed outputs.

    A stamp records the ``.py`` blob that was executed, and any edit to the ``.py``
    moves the blob, so the gate reads a corrected figure description as a notebook
    that needs re-executing. For alt text that is the wrong answer, and expensively
    so: ``show_plotly_with_alt`` publishes ``metadata={..., "image/png": {"alt": alt}}``
    and takes the image itself from ``fig._repr_mimebundle_()``, which never sees the
    alt string. So the alt in a notebook's output metadata is a verbatim copy of the
    source literal, and re-executing to change one cannot produce different outputs.
    ``nasdaq100_microstructure/04`` is 90 minutes and 43 GB to restate four sentences.

    Removal of inline Papermill execution metadata is also output-preserving when
    both paired files now declare ``cell_metadata_filter: tags,-all``. Papermill
    writes timing and status into cell markers; Jupyter does not execute those
    values. The exact filter prevents them from returning on the next sync.

    Both halves have to hold, and neither is a judgement:

    * every cell lines up - same markers, same kinds, same order - and every code cell's
      source is byte-identical once the alt literals are blanked, so nothing that
      executes changed. Only markdown bodies are free, because they are comments in the
      ``.py``, and
    * every alt in the notebook's output metadata already equals the literal in its own
      cell, so the outputs on disk are the ones this source produces. For an alt built
      from an f-string the rendered text is not knowable from the source, so what is
      required instead is that the source's prose still appears in the carried alt, in
      order, with the interpolated values in the gaps. Same bargain, weaker only where
      it has to be.

    Anything else - a changed constant, a reordered call, a trailing semicolon, a moved
    ``# %%``, an alt the outputs do not carry - is stale, which is what the stamp is for.
    """
    old = subprocess.run(
        ["git", "cat-file", "blob", stamped_blob],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if old.returncode != 0:
        return False  # 当前仓库中没有戳记所记录的 blob，无法比较
    new_source = py.read_text(encoding="utf-8")
    filter_value = (nb.get("metadata", {}).get("jupytext", {}) or {}).get("cell_metadata_filter")
    cleaned_papermill = (
        "papermill={" in old.stdout
        and "papermill={" not in new_source
        and "cell_metadata_filter: tags,-all" in new_source
        and filter_value == "tags,-all"
    )
    old_cells = _comparable(old.stdout, strip_papermill=cleaned_papermill)
    new_cells = _comparable(new_source)
    if old_cells is None or new_cells is None or old_cells != new_cells:
        return False

    # 检查所要求的替代文本取自新版 .py，而非笔记本自身的单元格源码。
    # 若从笔记本中读取，就只是在比较已执行的源码与同一次执行产生的输出。
    # 任何执行过的笔记本都满足这一点，实际待判定的编辑却完全没有得到检验。
    # 2026-09-08 实测发现，在 cme_futures/03_financial_features.py 的普通字面量
    # 替代文本后追加一句话，会被报告为 ALT-TEXT ONLY 并放行，而输出元数据
    # 仍保留旧句子。这恰恰是上文所说的过期状态。
    # 此函数的前半部分已经确认，将替代文本置空后，两份源码中的代码单元格
    # 内容相同、顺序一致，
    # 因此可以安全地依次配对。
    new_code_bodies = _code_bodies(new_source)
    nb_code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
    alt_bearing = [
        c for c in nb_code_cells if any(fn in "".join(c.get("source", [])) for fn in ALT_FUNCS)
    ]
    # 只有含替代文本的笔记本才需要将两组代码单元格对齐。如果笔记本没有使用替代文本的调用，
    # 这部分就没有要检查的内容。此时若强求数量相等，会误拒本函数同样支持的两种变更：
    # 清理 papermill 元数据，以及仅修改 Markdown。
    if alt_bearing and len(new_code_bodies) != len(nb_code_cells):
        return False
    for cell, new_body in zip(nb_code_cells, new_code_bodies, strict=False):
        src = "".join(cell.get("source", []))
        if not any(fn in src for fn in ALT_FUNCS):
            continue
        blanked = _blank_alts(new_body)
        if blanked is None:
            return False
        carried = [
            (out.get("metadata") or {}).get("image/png", {}).get("alt")
            for out in cell.get("outputs", [])
            if "image/png" in out.get("data", {})
        ]
        if len(blanked[1]) != len(carried):
            return False
        for a, c in zip(blanked[1], carried, strict=True):
            if a is None:
                # 这是无法直接读取的替代文本，例如通过变量传入的文本。整个表达式都保留在
                # 前半部分已比较的 AST 转储中，因此对它的任何改动都已足以判为过期。
                # 剩下只需检查输出中是否确实含有替代文本，这样就能发现
                # 执行笔记本之后才添加的替代文本调用。
                if not c:
                    return False
            elif isinstance(a, tuple):
                if not _carries_prose(a, c):
                    return False
            elif a != c:
                return False
    return True


def _carries_prose(segments: tuple[str, ...], carried: str | None) -> bool:
    # 中文说明
    # *carried* 是否为包含这些文字片段 *segments* 的 f-string 的渲染结果。
    #
    # 仅凭源码无法确定动态生成的替代文本最终会渲染成什么，因此不能像对普通字面量那样
    # 逐字比较。可以要求的是，源码中的文字片段仍按原顺序出现在输出中，
    # 插值填在各片段之间。当且仅当笔记本的输出由这份源码生成，
    # 或已按这份源码修正时，
    # 才满足这一条件。
    #
    # 这与普通字面量分支的要求一致：只有输出元数据也包含相同的修正，
    # 才允许以差异更新的方式修正替代文本。
    # 如果编辑了 ``.py``，执行结果中的替代文本却仍是旧内容，
    # 就理应判为过期。
    """Whether *carried* is a rendering of an f-string with these prose *segments*.

    The rendered text of a computed alt is not knowable from the source, so it cannot
    be compared exactly the way a plain literal is. What can be required is that the
    source's prose still appears in the output, in order, with the interpolated values
    in the gaps - which holds exactly when the notebook's outputs were produced by, or
    corrected to, this source.

    That is the same bargain the plain-literal branch strikes: an alt correction is
    accepted as a diff only when the output metadata carries the correction too.
    Editing the ``.py`` and leaving the executed alt saying the old thing is stale, and
    should be.
    """
    if carried is None:
        return False
    position = 0
    for segment in segments:
        found = carried.find(segment, position)
        if found < 0:
            return False
        position = found + len(segment)
    return True


def contradicts_injected_cell(nb: dict, parameters: dict[str, object]) -> str | None:
    # 中文说明
    # 返回 ``parameters`` 与笔记本中注入的参数单元格不一致的原因，否则返回 None。
    #
    # 只有笔记本仍保留 ``injected-parameters`` 单元格时，比较才有意义。
    # 没有该单元格，就没有证据判断是否一致，不能据此认定两者一致。
    """Why ``parameters`` disagrees with the notebook's injected cell, or None.

    Only meaningful when the notebook still carries an ``injected-parameters``
    cell. No cell means no evidence either way, not agreement.
    """
    injected = injected_parameters(nb)
    if injected is None:
        return None
    declared_n = _normalize_parameters(parameters)
    injected_n = _normalize_parameters(injected)
    if declared_n == injected_n:
        return None
    return (
        f"declared parameters {parameters!r} do not match the injected-parameters "
        f"cell this notebook was executed with, {injected!r}"
    )


def unwritten_run(nb: dict, py: Path) -> str | None:
    # 中文说明
    # 返回此戳记会记录一次从未回写笔记本的运行的原因，否则返回 None。
    #
    # 摘要根据写入戳记时的文件内容计算。如果运行退出时没有写回文件，
    # 上次运行留下的输出就会被记录为新输出，此后的每次检查
    # 也都只会得出记录与文件相符的结果。引入输出摘要正是为了发现这种故障，
    # 而只有在这里拒绝写入戳记才能发现它，因为一旦写入，
    # 就再也没有可供比对的差异了。
    #
    # 判断信号是源码发生变化，输出却没有相应变化：上一枚戳记表明，笔记本
    # 执行的是不同版本的 ``.py``，而当前输出与那次运行产生的输出逐字节一致。
    # 在 ``nohup ... &`` 下运行 ``nbconvert --execute
    # --inplace`` 会以状态码 0 退出，留下的正是这种状态。
    #
    # 没有旧戳记可供比较时，或 ``.py`` 未变时，不作报告。
    # 重新执行相同的源码而得到相同的值很正常，
    # 据此无法判断文件是否写回。
    """Why this stamp would record a run that never rewrote the notebook, or None.

    The digests are computed from whatever is in the file at stamp time, so a run
    that exited without writing leaves the previous run's outputs to be recorded as
    the new ones - and every later check agrees with itself. That is the failure
    that motivates the outputs digest, and only this refusal catches it, because
    afterwards there is nothing left to disagree.

    The signal is a source change with no corresponding output change: the previous
    stamp says the notebook was executed from a different ``.py``, and the outputs
    are byte-identical to what that older run produced. ``nbconvert --execute
    --inplace`` under ``nohup ... &`` exits 0 and leaves exactly that state.

    Silent when there is no previous stamp to compare against, and when the ``.py``
    has not moved - re-running unchanged source to the same values is a normal
    thing to do and says nothing about whether the file was written.
    """
    previous = nb.get("metadata", {}).get(STAMP_KEY) or {}
    recorded = previous.get("outputs_digest")
    if recorded is None:
        return None
    if previous.get("source_py_blob") == git_blob(py):
        return None
    if recorded != outputs_digest(nb):
        return None
    return (
        "the .py has changed since the last stamp, but the outputs are exactly the "
        "ones the previous run produced. A run that changed the source and changed "
        "no output almost always means the execution never wrote this file - "
        "`nbconvert --execute --inplace` in the background exits 0 and does that. "
        "Re-execute and check the outputs moved. If this notebook really is "
        "deterministic enough that the change altered nothing it prints, pass "
        "--allow-unchanged-outputs to say so."
    )


def display_path(path: Path) -> Path:
    # 中文说明
    # 笔记本可能位于仓库之外时，如何在消息中表示其路径。
    #
    # 对于 ``REPO_ROOT`` 之外的路径，``relative_to`` 会抛出异常。这里每次调用它都是为了
    # 生成消息，其中三处用于*拒绝操作*。结果，最需要知道出错原因的调用方
    # 看到的是错误处理代码抛出的 ``ValueError`` 回溯，反而看不到原本的
    # 错误信息。``clear`` 早已在局部使用 ``try``/``except`` 处理这种情况，
    # 说明这个问题确实发生过。
    #
    # 只要在工作树之外执行笔记本，就会遇到这种情况，例如执行临时副本、使用 ``/tmp`` 下的
    # 暂存路径，或在今后的运行工具写入的其他位置执行笔记本。
    """How to name a notebook in a message, when it may not be inside the repository.

    ``relative_to`` raises for a path outside ``REPO_ROOT``, and every use of it here is
    inside a message - three of them inside a *refusal*. So the caller who most needs to be
    told what is wrong got a ``ValueError`` traceback out of the error path instead of the
    error. ``clear`` already carried a local ``try``/``except`` for this, which is the
    evidence it happens rather than an argument that it might.

    It happens whenever a notebook is executed outside the worktree: a scratch copy, a
    staging path under ``/tmp``, anything a future runner writes somewhere else.
    """
    try:
        return path.relative_to(REPO_ROOT)
    except ValueError:
        return path


def stamp_notebook(
    nb_path: Path,
    executor: str,
    notes: str | None = None,
    *,
    parameters: dict[str, object],
    allow_unchanged_outputs: bool = False,
) -> dict:
    # 中文说明
    # 记录此笔记本的执行方式。
    #
    # ``parameters`` 是执行方对本次运行所用覆盖参数的声明，
    # 生产运行使用 ``{}``。这些参数绝不从笔记本中回读。至于
    # ``metadata.papermill.parameters`` 为何无法说明本次运行用了哪些覆盖参数，
    # 请参阅模块文档字符串。写入戳记时会用声明的参数集覆盖该元数据，
    # 以免旧值残留并与戳记冲突。
    """Record how this notebook was executed.

    ``parameters`` is the executor's statement of the overrides the run used —
    ``{}`` for a production run. It is never read back out of the notebook: see the
    module docstring for why ``metadata.papermill.parameters`` cannot answer that
    question. Stamping overwrites that metadata with the declared set, so the
    fossil cannot survive to contradict the stamp.
    """
    py = paired_py(nb_path)
    if py is None:
        raise SystemExit(f"no paired .py for {display_path(nb_path)} — cannot stamp")
    # 在任何操作读取输出之前先清理，使下方的摘要反映文件提交时的内容。
    # 每次重新运行都会写回 Plotly 载荷，因此必须在这里清理，避免顺序出错：
    # 如果先写戳记再清理，摘要就会包含已不存在的输出，
    # 即使笔记本中的数值从未改变，检查也会报告 OUTPUTS CHANGED。
    # 这项清理无损，且范围有限：仅当静态图像已保存同一幅图时，
    # 才移除重复的载荷。它不修改源码、执行计数或其他 MIME 类型，
    # 如果某个输出中的载荷是该图的唯一副本，就会跳过该输出。
    # 参见 strip_plotly_json.py。
    raw = nb_path.read_text(encoding="utf-8")
    stripped_raw, stripped_count, _ = _plotly_rewrite_counted(raw)
    if stripped_count:
        nb_path.write_text(stripped_raw, encoding="utf-8")
        raw = stripped_raw
    nb = json.loads(raw)
    conflict = contradicts_injected_cell(nb, parameters)
    if conflict:
        raise SystemExit(f"refusing to stamp {display_path(nb_path)}: {conflict}")
    if not was_executed(nb):
        # 提交时检查会将这种情况判为 HOLLOW。在这里提前检查，可以趁运行过程仍显示在屏幕上时
        # 指出出错的步骤。具体来说，如果在运行结束后、写入戳记前执行
        # `jupytext --sync`，它会用较新的 .py 重建 .ipynb，
        # 从而丢弃输出。正因如此，nb-run.sh 将同步安排在
        # 写入戳记之后。
        raise SystemExit(
            f"refusing to stamp {display_path(nb_path)}: no code cell carries an "
            "output or an execution count, so nothing in it was executed. A stamp on this "
            "would claim a run that left no trace. Execute it, or leave it cleared."
        )
    if not allow_unchanged_outputs and (reason := unwritten_run(nb, py)):
        raise SystemExit(f"refusing to stamp {display_path(nb_path)}: {reason}")
    stamp = {
        "source_py_blob": git_blob(py, write=True),
        # 本次运行产生的输出，以及生成这些输出的仓库代码。source_py_blob 两者都不涵盖，
        # 而这两个缺口都曾让已被取代的结果通过全部检查并进入 main：
        # 一种是 .py 保持不变，输出却来自更早的运行；
        # 另一种是输出由 case_studies/utils 中的某个模块计算，
        # 而该模块后来已发生变化。参见 outputs_digest 和 library_digest。
        "outputs_digest": outputs_digest(nb),
        "library_digest": library_digest(py),
        "executed_at": datetime.now(UTC).isoformat(),
        "executor": executor,
        "production": production_parameters(parameters),
        "parameters": parameters,
    }
    if notes:
        stamp["notes"] = notes
    metadata = nb.setdefault("metadata", {})
    metadata[STAMP_KEY] = stamp
    metadata.setdefault("papermill", {})["parameters"] = parameters
    nb_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return stamp


def stamped_at(ref: str = "HEAD") -> set[str]:
    # 中文说明
    # 返回在 *ref* 所指提交中带有戳记的笔记本路径，路径相对于仓库根目录。
    #
    # 对整个文件树执行一次 `git grep` 即可，无须逐个读取笔记本，因为每个没有戳记的文件
    # 都需要查询这一结果，而这样的文件有数百个。
    """Repo-relative notebooks whose committed version at *ref* carries a stamp.

    One `git grep` over the tree rather than a read per notebook, because the answer
    is needed for every unstamped file and there are several hundred of them.
    """
    result = subprocess.run(
        ["git", "grep", "-l", f'"{STAMP_KEY}"', ref, "--", "*.ipynb"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    prefix = f"{ref}:"
    return {line[len(prefix) :] for line in result.stdout.splitlines() if line.startswith(prefix)}


def stamp_reference(base_branch: str = "main") -> str:
    # 中文说明
    # 用于检查戳记是否在此后被移除的基准提交。
    #
    # 不能直接使用 ``HEAD``。比较工作树和 ``HEAD`` 只能发现尚未提交的戳记移除操作：
    # 一旦提交，两边都没有戳记，检查就不再报告问题，
    # 而 CI 检查已推送分支时恰恰需要发现这个问题。
    # 以当前分支从基准分支分出的位置作为起点，检查回答的就是
    # “这个分支是否移除了戳记”。无论在提交前钩子中、在 CI 中，
    # 还是几天后再检查，答案都一致。
    #
    # 没有可供确定分叉点的基准分支时，回退到 ``HEAD``，例如新克隆的仓库没有远程仓库，
    # 或直接在 ``main`` 上工作，此时分叉点就是 ``HEAD``。
    """The commit a stamp must not have disappeared since.

    Not ``HEAD``. Comparing the working tree with ``HEAD`` catches a removal that has
    not been committed yet and nothing else: once it is committed both sides are
    unstamped, and the check goes quiet exactly where it is needed, which is CI
    reading a pushed branch. The fork point from the base branch makes the question
    "did this branch drop a stamp", and answers it the same way in the pre-commit
    hook, in CI, and days later.

    Falls back to ``HEAD`` when there is no base branch to fork from - a fresh clone
    with no remote, or work on ``main`` itself, where the fork point IS ``HEAD``.
    """
    for ref in (f"origin/{base_branch}", base_branch):
        merge_base = subprocess.run(
            ["git", "merge-base", "HEAD", ref],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        if merge_base.returncode == 0 and merge_base.stdout.strip():
            return merge_base.stdout.strip()
    return "HEAD"


def _fork_point(ref: str) -> str:
    # 中文说明
    # HEAD 从 *ref* 分出的位置，用于在指定 ``--since`` 时比较戳记是否已被移除。
    #
    # ``stamp_reference`` 给出相对于默认基准分支的分叉点。拉取请求会指定
    # 自己的基准分支，因此必须相对于该引用查找分叉点。如果仍相对于
    # ``origin/main`` 查找，目标为发布分支的 PR 就可能将戳记与某个提交比较，
    # 而该提交并非任一方的祖先。如果双方没有共同历史，则回退到 *ref* 本身，
    # 这样才能如实处理没有历史关联的引用。
    """Where HEAD forked from *ref*, for the de-stamp comparison under ``--since``.

    ``stamp_reference`` answers this for the default base branch. A pull request names
    its own base, so the same question has to be asked against that ref rather than
    against ``origin/main``, or a PR onto a release branch compares its stamps to a
    commit neither side descends from. Falls back to *ref* itself when the two share no
    history, which is the honest answer for an unrelated ref.
    """
    merge_base = subprocess.run(
        ["git", "merge-base", "HEAD", ref],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return merge_base.stdout.strip() if merge_base.returncode == 0 else ref


def was_executed(nb: dict) -> bool:
    # 中文说明
    # 如果 *nb* 中任一非空代码单元格有执行过的证据，则返回 True。
    #
    # 证据可以是输出，也可以是非空的 ``execution_count``。只检查输出还不够：
    # 只进行赋值、写文件或向其他位置写日志的单元格即使运行成功，
    # 也不会显示任何内容。如果笔记本全由这类单元格组成，
    # 只看输出就会误判为从未执行。内核每次执行都会写入计数器，
    # 只有显式清理才会将其清空。结合这两项证据，
    # 就能区分“运行过但几乎没有输出”和“未运行”。
    #
    # 下文有两处需要用到这一区分：CLEARED 状态的笔记本没有执行证据，也没有声称执行过；
    # 而 STAMPED 状态的笔记本若声称进行过生产运行，却没有留下任何执行证据，
    # 就与真实运行的情形不符。
    """True if any non-empty code cell in *nb* shows evidence of having been run.

    Evidence is an output OR a non-null ``execution_count``. Outputs alone are not
    enough to ask about: a cell that only assigns, writes a file or logs somewhere
    else runs successfully and displays nothing, and a notebook made entirely of
    those would otherwise read as never executed. The counter is written by the
    kernel on every execution and cleared only deliberately, so the two together
    separate "ran and said little" from "did not run".

    The distinction matters twice below: a CLEARED notebook shows no evidence and so
    claims nothing, and a STAMPED one claims a production run that left no evidence
    at all, which no real run does.
    """
    saw_code = False
    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        if not "".join(cell.get("source") or []).strip():
            continue
        saw_code = True
        if cell.get("outputs") or cell.get("execution_count") is not None:
            return True
    return not saw_code


def is_cleared(nb_path: Path) -> bool:
    # 中文说明
    # 如果 *nb_path* 既没有溯源戳记，也没有任何输出，则返回 True。
    #
    # 笔记本编辑后尚未重新执行时，就以这种状态提交。只有这种状态能让工作流程顺序推进：
    # 编辑 ``.py``，同步，清空 ``.ipynb``，然后提交。
    # 此时笔记本没有声称执行过，检查也就无须判断这样的声明是否属实。
    # 执行后，输出和戳记会恢复，
    # 检查也会再次验证两者。
    #
    # 这种状态与检查要拒绝的渲染结果有明确区别。空壳渲染结果的输出集为空，
    # 却带有 ``production: True``，声称进行过一次实际并未发生的运行。
    # 清空后的笔记本根本没有戳记。
    """True if *nb_path* carries neither a provenance stamp nor any output.

    This is the state an edited-but-not-yet-executed notebook is committed in, and
    it is the one state that makes the workflow linear: edit the ``.py``, sync,
    clear the ``.ipynb``, commit. The notebook then asserts nothing about a run, so
    there is nothing for the gate to catch it lying about. Execution restores the
    outputs and the stamp, and the gate resumes checking them.

    It is precisely distinguishable from the render the gate exists to reject. A
    hollow render carries ``production: True`` over an empty output set - it claims
    a run that did not happen. A cleared notebook carries no stamp at all.
    """
    try:
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return False
    return not nb.get("metadata", {}).get(STAMP_KEY) and not was_executed(nb)


def destamped(ref: str | None = None, only: set[str] | None = None) -> list[str]:
    # 中文说明
    # 在 *ref* 处带有溯源标记、现在却没有标记的笔记本。
    #
    # ``only`` 将结果限定在指定路径内，因此提交前检查报告的是本次提交将移除的
    # 标记，不会把其他提交先前移除的标记也算进来。
    #
    # 检查有意不对没有标记的笔记本作出判定。整个笔记本库是在逐个重新运行时加上标记的，
    # 如果尚未重新运行就判为失败，数百个不属于本次检查对象的教学笔记本都会失败。
    # 这就留下了一个漏洞：移除标记会关闭对该文件的检查，文件反而不会被判为失败，
    # 就像审查根本没看过文件却让它通过一样。按设计，标记只增不减，
    # 所以只要一个笔记本曾经有标记、现在却没有，无论是什么移除了它，都属于回归。
    """Notebooks stamped at *ref* and unstamped now.

    ``only`` restricts the answer to those paths, so the pre-commit gate reports a
    stamp this commit is dropping rather than one another commit dropped earlier.

    The gate says nothing about a notebook with no stamp, which is deliberate - the
    corpus is being stamped as notebooks are re-run, and failing the ones that have
    not been yet would fail hundreds of teaching notebooks that are not the subject.
    The hole that leaves is that DROPPING a stamp turns the check off for that file
    instead of failing it, which is the same shape as a review that passes because
    it never looked. A stamp is only ever added, so a notebook that had one and does
    not is a regression whatever removed it.
    """
    return sorted(
        rel
        for rel in stamped_at(ref or stamp_reference())
        if (only is None or rel in only)
        and (REPO_ROOT / rel).exists()
        and not json.loads((REPO_ROOT / rel).read_text(encoding="utf-8"))
        .get("metadata", {})
        .get(STAMP_KEY)
        # 按文档规定，编辑笔记本后，如需在重新执行前提交，应同时移除标记和输出。
        # 这里要查找的回归仅指
        # 移除了标记却保留了输出的情况。
        and not is_cleared(REPO_ROOT / rel)
    )


class CheckResult(NamedTuple):
    # 中文说明
    # 检查结果，每类判定对应一份笔记本列表，路径均相对于仓库根目录。
    #
    # 这里使用 ``NamedTuple`` 而非数据类，因为调用方既要遍历结果，
    # 以断言“任何类别都不得列出 ``only`` 范围之外的笔记本”，
    # 也要按位置解包。
    """The gate's verdicts, one list of repo-relative notebooks each.

    A ``NamedTuple`` rather than a dataclass because callers iterate it - "no
    category may name a notebook outside ``only``" is asserted by looping over the
    result - and unpack it positionally.
    """

    stale: list[str]
    testmode: list[str]
    contradicted: list[str]
    unverified: list[str]
    alt_only: list[str]
    hollow: list[str]
    outputs_changed: list[str]
    library_drift: list[str]
    # 标记写入时还没有这两个摘要，因此两者都无法核验。这里只报告数量，不判为失败：
    # 所有早于这两个摘要的标记都缺少它们，如果据此判为失败，所有分支的检查都会立即报错，
    # 而这些笔记本其实都没有所要检查的缺陷。
    undigested: list[str]


def check_all(
    strict: bool = False,
    only: set[str] | None = None,
) -> CheckResult:
    # 中文说明
    # 返回对受版本控制的笔记本的检查结果。
    #
    # ``stale``、``testmode``、``contradicted``、``hollow`` 和 ``outputs_changed``
    # 会导致检查失败。``alt_only``、``library_drift`` 和 ``undigested`` 也会列入报告，
    # 以免悄无声息地放过差异：笔记本一旦出现在这些列表中，就说明它有内容与标记不再吻合，
    # 程序会打印允许通过的原因，
    # 无需读者自行猜测。
    #
    # 目前有意不把 ``library_drift`` 判为失败。引入这项检查时的测量表明，
    # 若据此判为失败，三个案例研究中至少有五个笔记本会立即受阻。
    # 能否发现差异是一回事，是否要让这种差异导致检查失败则需另行决定。
    #
    # ``only`` 将扫描范围限定为以下笔记本：其 ``.ipynb`` 或配对的 ``.py``
    # 出现在给定的仓库相对路径集合中。提交前检查传入的是已暂存的文件，
    # 因此其他人留在工作树中的未提交笔记本改动不会再阻碍无关提交。
    # 未暂存的内容无法进入 main，所以缩小扫描范围不会削弱保护。
    # CI 调用时不传 ``only``，仍会扫描整个仓库树。
    """Return the gate's verdicts over the tracked notebooks.

    ``stale``, ``testmode``, ``contradicted``, ``hollow`` and ``outputs_changed``
    fail. ``alt_only``, ``library_drift`` and ``undigested`` are reported so that
    forgiving a drift is never silent: a notebook in one of those lists has
    something that no longer matches its stamp, and the reason it is allowed is
    printed rather than assumed.

    ``library_drift`` is deliberately not a failure yet. On the measurement in
    the change that added it, it would immediately block at least five notebooks
    across three case studies, and turning it into a hard failure is a separate
    decision from being able to see it at all.

    ``only`` restricts the scan to the notebooks whose ``.ipynb`` or paired ``.py``
    is in that set of repo-relative paths. The pre-commit gate passes the staged
    files, so a notebook someone else left dirty in the working tree no longer
    blocks an unrelated commit; nothing unstaged can reach main, so the narrower
    scan gives up no protection. CI calls it with no ``only`` and still scans the
    whole tree.
    """
    stale: list[str] = []
    testmode: list[str] = []
    contradicted: list[str] = []
    unverified: list[str] = []
    alt_only: list[str] = []
    hollow: list[str] = []
    outputs_changed: list[str] = []
    library_drift: list[str] = []
    undigested: list[str] = []
    for nb_path in iter_notebooks():
        rel = str(nb_path.relative_to(REPO_ROOT))
        py = paired_py(nb_path)
        if py is None:
            continue  # 未配对的笔记本没有对应的 .py，也就无从与之产生差异
        if only is not None and rel not in only and str(py.relative_to(REPO_ROOT)) not in only:
            continue
        try:
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        stamp = nb.get("metadata", {}).get(STAMP_KEY)
        if not stamp:
            unverified.append(rel)
            continue
        stamped_blob = stamp.get("source_py_blob")
        if stamped_blob != git_blob(py):
            if alt_text_only_drift(stamped_blob, py, nb):
                alt_only.append(rel)
            else:
                stale.append(rel)
        if not stamp.get("production", False):
            testmode.append(f"{rel} (params={stamp.get('parameters')})")
        conflict = contradicts_injected_cell(nb, stamp.get("parameters") or {})
        if conflict:
            contradicted.append(f"{rel} ({conflict})")
        if not was_executed(nb):
            hollow.append(rel)
        stamped_outputs = stamp.get("outputs_digest")
        stamped_library = stamp.get("library_digest")
        if stamped_outputs is None and stamped_library is None:
            undigested.append(rel)
        else:
            if stamped_outputs is not None and stamped_outputs != outputs_digest(nb):
                outputs_changed.append(rel)
            if stamped_library is not None and stamped_library != library_digest(py):
                library_drift.append(rel)
    return CheckResult(
        stale,
        testmode,
        contradicted,
        unverified,
        alt_only,
        hollow,
        outputs_changed,
        library_drift,
        undigested,
    )


def code_cells_only(comparable: list[tuple] | None) -> list[tuple] | None:
    # 中文说明
    # 从 *comparable* 中去除纯 Markdown 单元格后的结果。
    #
    # Markdown 单元格在 ``.py`` 中是一段注释。添加、删除、合并这类单元格或更改其标签，
    # 都不会改变任何代码单元格的计算结果：每个代码单元格都有自己的 ``# %%`` 标记，
    # 因此删除两个代码单元格之间的 Markdown 单元格不会让它们合并，
    # 而且 Markdown 本身不产生输出，也就没有会因此失效的输出。
    #
    # 如果非代码单元格的正文不全是注释，`_comparable` 就会保留正文，
    # 因为这时标记与内容不符，丢弃正文会掩盖可执行代码。
    # 这些条目是三元组，这里也出于同样的原因保留它们。
    # 只丢弃能确定仅含说明文字的二元组。
    """*comparable* with the pure-markdown cells dropped.

    A markdown cell is a comment block in the ``.py``. Adding, deleting, merging or
    retagging one cannot change what any code cell computes: each code cell carries its
    own ``# %%`` marker, so removing a markdown cell between two of them does not join
    them, and markdown produces no outputs of its own to be invalidated.

    `_comparable` keeps a non-code cell's body when that body is not all comments,
    because then the marker does not describe the content and dropping the body would
    hide executable text. Those entries are three-tuples and are kept here for the same
    reason - only the two-tuple form, which is provably nothing but prose, is dropped.
    """
    if comparable is None:
        return None
    return [cell for cell in comparable if cell[1] == "code" or len(cell) != 2]


def drift_is_prose_only(stamped_blob: str, py: Path) -> bool:
    # 中文说明
    # 判断被判为过期的差异是否未改动任何代码单元格，因而可用 ``sync-prose`` 消除。
    #
    # 检查比较的是整个文件的 blob，因此对 ``.py`` 的任何编辑都会被判为过期。
    # 这个默认做法是合理的：比较一个哈希值，结果没有争议。但它也让报告要求仅仅移动了一段文字的作者
    # “重新运行”。对 ``us_equities_panel`` 来说，挪动一个标题就要花 52 小时重新运行。
    # 这里并未放过差异：``.ipynb`` 中仍是旧文本，仍须更新。
    # 这里仅判断报告应当指出哪一种更新方式，两种方式择其一。
    #
    # ``sync_prose`` 自身也以同样的比较作为执行条件，因此被判为仅改动文字的笔记本，
    # 只需执行一次 ``sync-prose`` 就能通过检查；被判为改动了可执行代码的笔记本，
    # 则确实需要重新运行。
    """Whether a stale-reading drift changes no code cell, so ``sync-prose`` resolves it.

    The gate compares whole-file blobs, so any edit to the ``.py`` reads as stale. That is
    the right default - it is one hash and it cannot be argued with - but it makes the
    report say "re-run" to an author who moved a paragraph, and a re-run of
    ``us_equities_panel`` is 52 hours to relocate a heading. This does not forgive the
    drift: the ``.ipynb`` still carries the old prose and still has to be brought forward.
    It only decides which of the two ways of doing that the report should name.

    Same comparison ``sync_prose`` gates itself on, so a notebook this calls prose-only is
    exactly one ``sync-prose`` away from passing, and one it calls executable really does
    need the run.
    """
    old = subprocess.run(
        ["git", "cat-file", "blob", stamped_blob],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if old.returncode != 0:
        return False  # 标记中记录的 blob 已不存在，无法比较，因此报告仍应要求重新运行
    before = code_cells_only(_comparable(old.stdout, blank_alts=False))
    after = code_cells_only(_comparable(py.read_text(encoding="utf-8"), blank_alts=False))
    return before is not None and after is not None and before == after


def drift_is_alt_and_prose_only(stamped_blob: str, py: Path) -> bool:
    # 中文说明
    # 判断被判为过期的差异是否仅涉及说明文字和替代文本字面量，因而可用 ``sync-alt`` 消除。
    #
    # ``drift_is_prose_only`` 在比较时保留替代文本字面量，因此修正替代文本会被它视为代码单元格发生变化，
    # 报告便会要求“重新运行”。这种处理既不恰当，代价又高：``sync-alt`` 将修正后的字符串写入输出元数据，
    # 所得字节与重新运行生成的完全相同，因为图像来自
    # ``fig._repr_mimebundle_()``，生成图像时根本不会读取替代文本字符串。
    #
    # 这两个分类器只有一个参数不同。将替代文本置空后再次比较，就是要看代码单元格中
    # *除了*替代文本字面量，还有没有别的改动。如果没有，就适用 ``sync-alt``；
    # 如果有，就应归入需要重新运行的一类。
    #
    # 两种比较都允许任意改动 Markdown，因为它们都会去掉纯 Markdown 单元格（`code_cells_only`）：
    # 添加、删除、合并这类单元格或更改其标签，都不会改变任何代码单元格的计算结果。
    # 这点在这里至关重要：让笔记本符合结果单元格规则，*就是*要添加 Markdown 单元格并调整其标签。
    # 当这些改动与替代文本修正在同一次编辑中完成时，这个分类器要解决的正是如何正确判断其处理成本。
    #
    # 目的就在于让报告指出该用的命令。``sync-alt`` 仍可能因为这里识别不了的原因而拒绝处理笔记本，
    # 例如替代文本以变量传入，或者替代文本由计算生成，而插入的值无法从执行输出中还原。
    # 拒绝时，命令会明确说明原因。如果报告直接要求“重新运行”，就根本走不到这一步。
    """Whether a stale-reading drift is confined to prose and alt literals, so ``sync-alt`` resolves it.

    ``drift_is_prose_only`` compares with the alt literals left in, so a corrected alt reads to it
    as a changed code cell and the report says "re-run". That is the wrong remedy and it is the
    expensive one: ``sync-alt`` writes the corrected string into the output metadata, which is
    exactly the bytes a re-run would produce, because the image comes from
    ``fig._repr_mimebundle_()`` and never sees the alt string.

    The two classifiers differ in one argument. Blanking the alts and comparing again asks whether
    anything *other than* an alt literal moved in a code cell. Nothing did, and this is the
    ``sync-alt`` case; something did, and it falls through to the re-run bucket where it belongs.

    Markdown is free in both, because both drop the pure-markdown cells (`code_cells_only`): adding,
    deleting, merging or retagging one cannot change what any code cell computes. That matters here
    rather than being incidental - bringing a notebook under the results-cell rule *is* adding and
    retagging markdown cells, and doing it in the same pass as an alt correction is the shape this
    classifier exists to price correctly.

    Naming the command is the whole point. ``sync-alt`` may still refuse the notebook for a reason
    this cannot see - an alt passed as a variable, or a computed alt whose interpolated values are
    not recoverable from the executed output - and it says so explicitly when it does. A report that
    says "re-run" instead never gets that far.
    """
    old = subprocess.run(
        ["git", "cat-file", "blob", stamped_blob],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if old.returncode != 0:
        return False  # 标记中记录的 blob 已不存在，无法比较，因此报告仍应要求重新运行
    before = code_cells_only(_comparable(old.stdout, blank_alts=True))
    after = code_cells_only(_comparable(py.read_text(encoding="utf-8"), blank_alts=True))
    return before is not None and after is not None and before == after


def _import_bindings(body: str) -> dict[str, tuple[int, int]] | None:
    # 中文说明
    # 将 *body* 中各条导入语句绑定的名称映射到该语句在源文件中实际占用的行范围。
    #
    # ``import a.b`` 绑定 ``a``，``import a.b as c`` 绑定 ``c``，``from x import y`` 绑定
    # ``y``。行范围覆盖整条语句，而不只覆盖别名，因为在用括号括起的导入块中，
    # 作者写在任何位置的注释都在说明这个导入块。
    # 只要其中有注释，这里就会拒绝该改动。
    """Name each import in *body* binds, mapped to the physical line span of its statement.

    ``import a.b`` binds ``a``; ``import a.b as c`` binds ``c``; ``from x import y`` binds
    ``y``. The span is the whole statement rather than the alias, because a comment
    anywhere in a parenthesized import block is the author saying something about that
    block and this refuses on any of them.
    """
    try:
        tree = ast.parse(body)
    except SyntaxError:
        return None
    out: dict[str, tuple[int, int]] = {}
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        span = (node.lineno, node.end_lineno or node.lineno)
        for alias in node.names:
            bound = alias.asname or alias.name.split(".")[0]
            out[bound] = span
    return out


def _ends_in_an_expression(body: str) -> bool | None:
    # 中文说明
    # 判断单元格正文的最后一条语句是否为 Jupyter 会显示的表达式。
    #
    # ``ast_node_interactivity`` 的值为 ``last_expr``，因此如果最后一条语句是 ``ast.Expr``，
    # 单元格就会显示其值，否则什么也不显示。
    # 导入语句不是表达式，所以把它放在末尾时，单元格不会显示任何内容，
    # 前一条语句原本会显示的内容也不会出现。
    #
    # 如果单元格的最后一条语句是字面量 ``None``，这里会判定为有内容要显示，
    # 但 Jupyter 实际上什么也不显示。这种误判最多只会多拒绝一次改动，
    # 因此不作特殊处理，以免保留一个任何测试都无法证伪的分支。
    """Whether the last statement of a cell body is an expression Jupyter would display.

    ``ast_node_interactivity`` is ``last_expr``, so a cell renders the value of its final
    statement when that statement is an ``ast.Expr`` and renders nothing when it is not.
    An import is not an expression, so an import in final position renders nothing and
    suppresses whatever the statement before it would have rendered.

    A cell whose final statement is the literal ``None`` reads as displaying here and
    Jupyter shows nothing for it. That direction only adds a refusal, so it is left
    unhandled rather than carried as a branch no test can kill.
    """
    try:
        tree = ast.parse(body)
    except SyntaxError:
        return None
    return bool(tree.body) and isinstance(tree.body[-1], ast.Expr)


def _unused_imports_removed(source: str) -> str | None:
    # 中文说明
    # 返回从 *source* 中移除 ruff 报为 F401 的所有导入后的源码；若 ruff 无法判定，则返回 None。
    #
    # 用产生这项编辑的同一工具对两边的源码做规范化，就能判定差异，
    # 无需另外实现一套可能与 ruff 不一致的名称绑定分析。
    # 这种做法也自然涵盖了对 ``# noqa: F401`` 的拒绝：ruff 不报告已屏蔽告警的导入，
    # 因此规范化会在两边都保留这类导入。删除其中任何一个仍会被识别为代码改动，
    # 仍需重新运行。
    #
    # ``--isolated`` 有意忽略仓库的 ``pyproject.toml``，因为目前正是在该配置中
    # 禁用了 ``F401``。如果读取该配置，函数就会原样返回输入，
    # 并在没有任何提示的情况下，把每一处差异都归为可执行代码改动。
    #
    # **前置条件检查的是能否导入 ruff，而不是运行时打印了什么。** 退出码 1
    # 可以表示“ruff 已运行并报告了问题”，而 ``python -m <missing module>``
    # 也会以同样的退出码结束，单凭退出码无法区分两者。``test-unit`` 没有安装
    # ruff，这里读回了未经修改的文件，两边的源码在规范化后都保持原样，
    # 于是这一级检查悄然失效。最初的修复是改查 stderr，但这种办法也可能失效，
    # 因为 ruff 即使正常运行也会向 stderr 写入警告：退出码为 0 时可能打印
    # ``No Python files found under the given path(s)``，退出码为 1 时也可能在真正的诊断信息旁报告规则不兼容。
    # 下面这组命令行参数不会触发这两种情况，但只要改一个选项，就可能触发其中任一种，而检查又会悄然失效。
    # ``find_spec`` 直接回答了能否导入的问题，ruff 选择打印什么消息都不会改变答案。
    """*source* with every import ruff reports as F401 removed, or None if ruff cannot say.

    Normalizing both sides with the tool that produced the edit is what makes this
    decidable instead of a second, divergent implementation of ruff's binding analysis.
    It also gives the ``# noqa: F401`` refusal for free and by construction: ruff does not
    report a suppressed import, so a suppressed import survives this on both sides, and
    deleting one therefore still reads as a code change and still needs the run.

    ``--isolated`` deliberately ignores the repository's ``pyproject.toml``, which is where
    ``F401`` is currently switched off. Reading that config would make this return the
    input unchanged and silently classify every drift as executable.

    **The precondition asks whether ruff is importable, not what the run printed.** Exit 1
    means "ruff ran and reported something" and is also what ``python -m <missing module>``
    exits with, so the exit code alone cannot tell them apart: ``test-unit`` installed no
    ruff, this read the unmodified file back, both sides normalised to themselves, and the
    tier went inert with nothing saying so. Checking stderr instead was the first fix and it
    is disarmable, because ruff writes warnings there from runs that ran and succeeded -
    ``No Python files found under the given path(s)`` at exit 0, and an incompatible-rules
    warning alongside real diagnostics at exit 1. Neither can fire under the argv below, but
    both are one flag away, and the failure would be the silent direction again.
    ``find_spec`` answers the question being asked and no message ruff chooses to print can
    change its answer.
    """
    if importlib.util.find_spec("ruff") is None:
        return None
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "cell_source.py"
        path.write_text(source, encoding="utf-8")
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "ruff",
                "check",
                "--isolated",
                "--no-cache",
                "--select",
                "F401",
                "--fix",
                "--quiet",
                str(path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode not in (0, 1):
            return None
        return path.read_text(encoding="utf-8")


def removed_import_bindings(old_src: str, new_src: str) -> list[str] | None:
    # 中文说明
    # 如果本次编辑仅移除了名称绑定，则返回被移除的绑定，否则返回 None。
    #
    # ``None`` 表示拒绝处理，适用于源码无法解析、单元格数量变化，
    # 或被移除的绑定所在语句带有注释的情况。无需为*新增*导入单设分支：
    # 如果导入在规范化后仍保留，比较所得的 AST 就会不同；如果被规范化去掉，
    # 则说明当前 ``.py`` 中仍有未使用的导入，
    # ``drift_is_unused_import_only`` 在执行到这里之前就会拒绝处理。
    #
    # 注释规则扩大了 ``noqa`` 拒绝规则的适用范围。本仓库用 ``# noqa: F401``
    # 标注虽未被引用却有实际作用的导入，上游处理本身就涵盖了这种情况。
    # 即使注释没有写成 ``noqa``，也可能是同一位作者用自己的话表达同样的意思，
    # 因此这里也会拒绝处理。
    #
    # 显示规则涵盖这样一种情况：删除导入没有改变单元格的计算结果，却改变了它的输出。
    # 如果单元格末尾先是 ``frame``，随后是 ``import json``，由于最后一条是导入语句，
    # 单元格什么也不显示。删除导入后，``frame`` 成了最后一条语句，
    # 下次执行就会显示一张已提交的笔记本中没有的表。
    # 这一级的其他比较都发现不了这种变化：两边规范化后源码相同，代码单元格的 AST 一致，
    # 保留下来的输出数量也只反映笔记本尚未重新运行时的状态。
    # 因此这里直接比较两份原始源码，只有当删除导入使表达式成为最后一条语句时才拒绝处理。
    # 如果删除的是末尾表达式之前的导入，显示内容不会改变，
    # 这种改动可以通过。
    """Bindings the edit removed, if the edit removed nothing else, else None.

    ``None`` is the refusal, and it covers a source that will not parse, a changed cell
    count, and a removed binding whose statement carries a comment. It does not need a
    branch for an *added* import: one that survives normalization changes the compared
    ASTs, and one that does not means the current ``.py`` still carries an unused import,
    which ``drift_is_unused_import_only`` refuses before reaching here.

    The comment rule is the widening of the ``noqa`` refusal. ``# noqa: F401`` is the
    annotation this repository uses for an import that is load-bearing while unreferenced,
    and it is handled by construction upstream. A comment that is not spelled ``noqa`` is
    the same author saying the same kind of thing in their own words, so it refuses too.

    The display rule covers a way removing an import changes a cell's output without
    changing what it computes. A cell ending ``frame`` then ``import json`` displays
    nothing, because the import is the final statement; drop the import and ``frame`` is
    final and the next execution renders a table the committed notebook does not have.
    Every comparison this tier makes is blind to it - both sides normalize to the same
    source, the code-cell ASTs agree, and the preserved output counts are the counts of a
    notebook that has not been run since. So it is checked directly, against the two raw
    sources, and it refuses only when the removal is what moved the expression into final
    position: an import removed from in front of a trailing expression changes no display
    and is accepted.
    """
    old_cells = _code_bodies(old_src)
    new_cells = _code_bodies(new_src)
    if len(old_cells) != len(new_cells):
        return None
    removed: list[str] = []
    for old_body, new_body in zip(old_cells, new_cells, strict=True):
        old_binds = _import_bindings(old_body)
        new_binds = _import_bindings(new_body)
        if old_binds is None or new_binds is None:
            return None
        # 两份单元格正文都已确认可以解析：任一份无法解析，上面的 `_import_bindings` 就已触发拒绝，
        # 因此这里的两次调用都不会返回 None。这样写是为了在此前提日后改变时，
        # 遇到无法解析的旧正文仍会拒绝处理，不会将其解读为“什么也没显示”。
        if _ends_in_an_expression(new_body) and not _ends_in_an_expression(old_body):
            return None
        old_lines = old_body.splitlines()
        for name in sorted(set(old_binds) - set(new_binds)):
            start, end = old_binds[name]
            if any("#" in line for line in old_lines[start - 1 : end]):
                return None
            removed.append(name)
    return removed


def drift_is_unused_import_only(stamped_blob: str, py: Path) -> tuple[bool, list[str]]:
    # 中文说明
    # 判断被判为过期的差异是否仅删除了没有任何代码单元格引用的导入。
    #
    # 前三级检查的安全性由设计保证。Markdown 单元格在 ``.py`` 中是注释块，
    # 不会改变代码单元格的计算结果。替代文本字面量以元数据的形式进入输出，
    # ``fig._repr_mimebundle_()`` 根本不会读取它。清理后的路径则与清理工具自身的输出逐字节比较。
    # **这一级检查的安全性依赖一个假设：未被引用的导入没有产生副作用。**
    #
    # 源码本身无法区分两种情况：如果一个导入靠副作用发挥作用，它本来就可以没有任何引用，
    # 因而看上去与无用导入完全一样。
    # ``case_studies/utils/latent_factors/__init__.py`` 为了控制 cudart 符号的顺序而导入 ``torch``，
    # 却没有任何地方引用这个名称。这正是这里识别不了的情况。
    #
    # **还有第二种情况，直到它引发了一次 CI 失败才被记录下来：重新导出。**
    # ``case_studies/utils/gbm.py`` 导入 ``fold_seed`` 后从未调用它，
    # 因为 ``tests/test_fold_seed_coupling.py`` 断言 ``gbm.fold_seed is fold_seed``。
    # 使用方通过模块对象读取这个名称，因此定义它的文件不再提及它，看起来与无用导入没有区别。
    # 即便审查时很自然地去检查“没有文件仍在引用自己已移除的名称”，也发现不了这种情况，
    # 因为引用位于另一个文件，写作 ``<module>.<name>``。
    # 手动清理导入时，要搜索这种写法。
    #
    # 此命令的作用范围比这样的搜索更窄，目前也遇不到上述情况：它只编辑同目录下有配对 ``.ipynb`` 的
    # ``.py``。2026-09-15 的检查表明，484 个配对文件中，没有一个是仓库内任何
    # ``import_module`` 调用的目标，所以没有代码把它们作为模块导入以读取属性。
    # 这只是当前仓库树的实际情况，并非保证：即使带编号的名称不是合法标识符，
    # 仍可用 ``import_module`` 导入，``data/`` 下已有一个未配对文件就是这样导入的。
    # 两项措施缩小了这个盲区，但没有消除它。一是只要语句带有 ``# noqa: F401`` 或其他任何注释，
    # 就拒绝处理，因为这是源码所能提供的唯一信号。二是 ``sync_imports`` 会在标记中记录每个被移除的绑定，
    # 因此检查通过也有带日期的记录可供读者日后核验。
    #
    # **未被引用的导入还有第三种发挥实际作用的方式。它可以被判定，检查会明确拒绝，不会假定它不存在。**
    # 如果导入是单元格的最后一条语句，它会抑制前一个表达式的显示，
    # 删除它会使下次执行生成一项已提交的笔记本中没有的输出。
    # ``removed_import_bindings`` 会为此比较两份原始源码，并拒绝处理这样的文件。
    # 这里的其他检查都看不到这种差异：两边规范化后源码相同，代码单元格的 AST 一致，
    # 而笔记本尚未重新运行时，无论下次执行是否会改变显示内容，保留下来的输出数量都一样。
    #
    # 同时返回判定结果和被移除的绑定，因为调用方两者都需要，
    # 而分两次计算可能导致报告与标记不一致。
    """Whether a stale-reading drift removed only imports no code cell referenced.

    The three tiers before this one are safe by construction. A markdown cell is a comment
    block in the ``.py`` and cannot change what a code cell computes; an alt literal reaches
    the output as metadata that ``fig._repr_mimebundle_()`` never sees; a sanitized path is
    compared byte for byte against the sanitizer's own output. **This tier is safe by
    assumption, and the assumption is that an unreferenced import had no side effect.**

    Nothing in the source distinguishes the two cases: an import that is load-bearing by
    side effect has zero references by construction, so it reads exactly like a dead one.
    ``case_studies/utils/latent_factors/__init__.py`` imports ``torch`` for cudart symbol
    ordering and is referenced nowhere, and that is the shape this cannot see.

    **There is a second shape, and it cost a CI failure before it was written down: a
    re-export.** ``case_studies/utils/gbm.py`` imports ``fold_seed`` and never calls it,
    because ``tests/test_fold_seed_coupling.py`` asserts ``gbm.fold_seed is fold_seed`` -
    the consumer reads the name through the module object, so the defining file never
    mentions it again and it is indistinguishable from dead. It also defeats the obvious
    review check, "no file still references a name it lost", because the reference is in a
    different file and is spelled ``<module>.<name>``. Sweep for that spelling when
    clearing imports by hand.

    This command is narrower than that sweep and today the shape cannot reach it: it only
    ever edits a ``.py`` that has an ``.ipynb`` beside it, and measured 2026-09-15 none of
    the 484 paired files is a target of any ``import_module`` call in the repo, so nothing
    imports one as a module to read an attribute off. That is a fact about the current tree
    rather than a guarantee - a numbered name is importable through ``import_module`` even
    though it is not an identifier, and one unpaired file under ``data/`` is imported that
    way already. Two things narrow it rather than close it. ``# noqa: F401`` and any other
    comment on the statement refuse, which is the only signal the source carries. And
    ``sync_imports`` records every removed binding in the stamp, so a pass here is a dated
    claim a later reader can check rather than a silence.

    **A third way an unreferenced import can be load-bearing is decidable, and is refused
    rather than assumed away.** An import that is the last statement of a cell suppresses
    the display of the expression before it, so removing it makes the next execution render
    an output the committed notebook does not carry. ``removed_import_bindings`` compares
    the two raw sources for that and refuses the file. Nothing else here can see it: both
    sides normalize to the same source, the code-cell ASTs agree, and the output counts
    being preserved is what a not-yet-re-run notebook looks like either way.

    Returns the verdict and the bindings removed, because the caller needs both and
    computing them twice would let the report and the stamp disagree.
    """
    old = subprocess.run(
        ["git", "cat-file", "blob", stamped_blob],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if old.returncode != 0:
        return False, []  # 标记中记录的 blob 已不存在，无法比较，因此报告仍应要求重新运行
    old_src = old.stdout
    new_src = py.read_text(encoding="utf-8")
    fixed_old = _unused_imports_removed(old_src)
    fixed_new = _unused_imports_removed(new_src)
    if fixed_old is None or fixed_new is None:
        return False, []
    if fixed_new != new_src:
        # .py 中仍有 ruff 会移除的未使用导入。拒绝处理能保证标记所述的
        # “这份源码中已没有未使用的导入”准确无误，也能避免一次只做了一半的清理
        # from spending the tier twice on the same notebook.
        return False, []
    before = code_cells_only(_comparable(fixed_old, blank_alts=False))
    after = code_cells_only(_comparable(fixed_new, blank_alts=False))
    if before is None or after is None or before != after:
        return False, []
    removed = removed_import_bindings(old_src, new_src)
    if not removed:
        return False, []
    return True, removed


def _output_counts(nb: dict) -> list[int]:
    # 中文说明
    # 按顺序列出每个代码单元格的输出数量。同步说明文字时，每个单元格的这一数量都必须保持不变。
    """Outputs per code cell, in order. The unit a prose sync must leave untouched."""
    return [len(c.get("outputs", [])) for c in nb.get("cells", []) if c.get("cell_type") == "code"]


def sync_prose(nb_path: Path) -> str:
    # 中文说明
    # 将 ``.py`` 中仅涉及说明文字的改动同步到已执行的笔记本，无需重新运行。
    #
    # 标记记录了实际执行的 ``.py`` 的 blob，因此对 ``.py`` 的任何编辑都会被判为过期。
    # 对于文字编辑，这样的判定并不恰当，也正因如此，按成文规范修订笔记本一度被认为成本高得难以承受：
    # 把四段合为一段只是 Markdown 改动，不会改变任何数值，
    # 但如果要求为此重新运行 `us_equities_panel`，代价就是 52 小时。
    #
    # `alt_text_only_drift` 原本就允许就地编辑 Markdown 单元格的*文本*。
    # 原先不允许的是改变文字的*组织形式*，例如删除一个单元格、将两个合并或新增一个。
    # 而要让笔记本符合三个带标签单元格的规则，恰恰需要这些操作。
    # 因此，检查施加的限制超出了实际计算的需要。
    #
    # 这种做法使检查所验证的断言重新成立，并没有绕过检查。这个断言是
    # “这份 .ipynb 由这份 .py 生成”。仅编辑说明文字后，它对每个执行计算的单元格依然成立。
    # 因此：
    #
    # * 每个代码单元格都必须与标记所记录的源码完全一致，包括标记行、标签、AST、
    #   是否抑制显示以及单元格顺序。任何一项不同都会被拒绝，
    #   笔记本仍须按原要求重新运行。
    # * ``jupytext --update`` 将新文字写入现有 ``.ipynb`` 并保留输出，
    #   避免因重建文件而丢失输出。
    # * 溯源标记保留原有的 ``executed_at`` 和 ``executor``，因为它们记录了笔记本实际执行的时间
    #   和执行环境。只有 blob 会更新，备注会说明这次更新仅涉及文字。
    """Fold a prose-only ``.py`` edit into an executed notebook, without re-running it.

    A stamp records the ``.py`` blob that was executed, so any edit to the ``.py`` reads
    as stale. For a prose edit that is the wrong answer, and it is the reason correcting a
    notebook to a written standard has been treated as unaffordable: consolidating four
    paragraphs into one is a markdown change that cannot move a single number, and pricing
    it at a re-run of `us_equities_panel` prices it at 52 hours.

    Editing the *text* of a markdown cell in place was already forgiven, by
    `alt_text_only_drift`. What was not is changing the *shape* of the prose - deleting a
    cell, merging two, adding one - and that is exactly what bringing a notebook under the
    three-tagged-cells rule requires. So the gate was stricter than the physics.

    This is not a way past the gate; it makes the gate's claim true again. The claim is
    "this .ipynb was produced by this .py", and after a prose edit that is still true of
    every cell that computes anything. So:

    * every code cell must match the stamped source exactly - same marker, same tags, same
      AST, same display suppression, same order. Anything else and this refuses, and the
      notebook needs the re-run it always needed.
    * ``jupytext --update`` writes the new prose into the existing ``.ipynb`` and keeps the
      outputs, rather than rebuilding the file and losing them.
    * the stamp keeps its original ``executed_at`` and ``executor``, because that is when
      the notebook really was executed and by what. Only the blob moves, and a note records
      that the move was prose.
    """
    py = paired_py(nb_path)
    rel = nb_path.relative_to(REPO_ROOT)
    if py is None:
        raise SystemExit(f"no paired .py for {rel}")
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    stamp = nb.get("metadata", {}).get(STAMP_KEY)
    if not stamp:
        raise SystemExit(
            f"{rel} carries no provenance stamp, so there is no executed state to preserve. Run it."
        )
    stamped_blob = stamp["source_py_blob"]
    old = subprocess.run(
        ["git", "cat-file", "blob", stamped_blob],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if old.returncode != 0:
        raise SystemExit(
            f"{rel} is stamped against blob {stamped_blob[:12]}, which is not in this repo, so "
            "the code cells cannot be compared. This is NOT a reason to re-run: it means the .py "
            "that was executed was never stored, which is the normal state for a run against an "
            "uncommitted working tree. Reconstruct that source, check it hashes to the sha above "
            "with `git hash-object <file>`, then `git hash-object -w <file>` to put it in the "
            "store. Stamps written from here on store the blob, so this cannot recur for them."
        )
    # 这里保留替代文本字面量，不将其置空。此命令会保留输出，因此如果输出元数据中没有新的替代文本，
    # 就会出现标记表明内容已更新、实际渲染的却仍是旧文字的情况。
    # 真正的替代文本修正由 `alt_text_only_drift` 判定，它会检查输出中是否已有修正后的文字，
    # 这种修正不会交给此命令处理。
    before = code_cells_only(_comparable(old.stdout, blank_alts=False))
    after = code_cells_only(_comparable(py.read_text(encoding="utf-8"), blank_alts=False))
    if before is None or after is None:
        raise SystemExit(f"{rel}: could not parse one of the two sources - refusing")
    if before == after:
        pass
    else:
        # 指出第一处差异。如果只说“有内容发生变化”，作者还得回头翻查一个两千行文件的完整差异，
        # 才能弄清是不是自己改的。
        where = next(
            (i for i, (a, b) in enumerate(zip(before, after)) if a != b),
            min(len(before), len(after)),
        )
        detail = f"code cell {where + 1} differs"
        if len(before) != len(after):
            detail = f"{len(before)} code cells in the executed source, {len(after)} now"
        raise SystemExit(
            f"{rel}: {detail}, so this is not a prose-only edit and the outputs on disk are "
            "not the ones this source produces. Re-run the notebook."
        )

    before_counts = _output_counts(nb)

    result = subprocess.run(
        [sys.executable, "-m", "jupytext", "--to", "ipynb", "--update", str(py)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        if "No module named jupytext" in result.stderr:
            raise SystemExit(
                f"{rel}: jupytext is not installed in {sys.executable}. Run this command through "
                "the repository environment with `uv run python`."
            )
        raise SystemExit(f"{rel}: jupytext --update failed:\n{result.stderr}")

    # 逐个检查单元格，仅确认“笔记本里还有一些输出”是不够的。只要有一个代码单元格带有输出，
    # `was_executed` 就为 True，因此它无法发现更新时只保留了第一个单元格的输出、
    # 其余输出全都丢失的情况。这正是需要发现的故障，因为笔记本随后会被重新标记为已完整执行，
    # 而大部分内容渲染出来却是一片空白。
    after_counts = _output_counts(json.loads(nb_path.read_text(encoding="utf-8")))
    if after_counts != before_counts:
        lost = [i + 1 for i, (b, a) in enumerate(zip(before_counts, after_counts)) if a < b]
        raise SystemExit(
            f"{rel}: the update changed the outputs, which is the one thing it exists to "
            + (
                f"avoid - code cell(s) {lost} lost theirs. "
                if lost
                else f"avoid - {len(before_counts)} code cells before, {len(after_counts)} now. "
            )
            + "The file has been left as jupytext wrote it; restore it with `git checkout`."
        )
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    stamp = dict(stamp)
    stamp["source_py_blob"] = git_blob(py, write=True)
    stamp["notes"] = (
        f"prose synced from the .py at {datetime.now(UTC).isoformat()} without re-executing; "
        f"every code cell is identical to blob {stamped_blob[:12]}"
    )
    nb.setdefault("metadata", {})[STAMP_KEY] = stamp
    nb_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return stamp["source_py_blob"]


def sync_imports(nb_path: Path) -> str:
    # 中文说明
    # 将删除未引用导入的改动同步到已执行的笔记本，无需重新运行。
    #
    # ``sync_prose`` 拒绝这种改动是合理的：删除导入会改变代码单元格的 AST，
    # 因此 ``_comparable`` 会报告单元格有变化，报告也就要求重新运行。规则 6 规定，
    # 如果修正不改变任何计算值，就无需重新运行。尽管如此，检查仍会拒绝提交，
    # 而规则 5 又规定绝不能绕过钩子。没有此命令，就根本无法提交这样一项改动：
    # 从有 734 项输出的笔记本中删除一条无用的 ``import numpy``。
    # ``sync-prose``、``sync-alt`` 和 ``sync-paths`` 也都是为了解决同类问题而设计的。
    #
    # 之所以能够判定，是因为 ruff 会对两边的源码做规范化。如果从标记所记录的源码和当前源码中
    # 分别删除所有未使用的导入后，得到的代码单元格序列完全相同，就说明这次编辑没有删除其他内容。
    # 其依据有一个这里无法验证的假设，
    # 见 ``drift_is_unused_import_only``。
    #
    # 这里采用与 ``sync_prose`` 相同的机制保留输出，也同样逐个核对单元格的输出数量。
    # 导入语句本身不产生输出，因此如果删除导入后输出数量变了，
    # 就说明还有其他变化。
    """Fold the removal of unreferenced imports into an executed notebook, without re-running.

    ``sync_prose`` refuses this and is right to: deleting an import changes a code cell's
    AST, so ``_comparable`` reports a changed cell and the report says re-run. Rule 6 says
    a fix that changes no computed value does not owe a re-run, so the obligation is
    already gone - but the gate still refuses the commit, and rule 5 says never bypass a
    hook. Without this command a dead ``import numpy`` in a 734-output notebook has no way
    to land at all. That is the same gap ``sync-prose``, ``sync-alt`` and ``sync-paths``
    were each built to close.

    What makes it decidable is that ruff normalizes both sides. If removing every unused
    import from the stamped source and from the current source leaves two identical code-cell
    sequences, the edit removed nothing else. Read
    ``drift_is_unused_import_only`` for the assumption this rests on and cannot check.

    Outputs are preserved by the same mechanism ``sync_prose`` uses, and the same per-cell
    count check enforces it. An import statement emits no output, so a removal that changed
    an output count changed something else too.
    """
    py = paired_py(nb_path)
    rel = nb_path.relative_to(REPO_ROOT)
    if py is None:
        raise SystemExit(f"no paired .py for {rel}")
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    stamp = nb.get("metadata", {}).get(STAMP_KEY)
    if not stamp:
        raise SystemExit(
            f"{rel} carries no provenance stamp, so there is no executed state to preserve. Run it."
        )
    stamped_blob = stamp["source_py_blob"]
    ok, removed = drift_is_unused_import_only(stamped_blob, py)
    if not ok:
        raise SystemExit(
            f"{rel}: this is not an unused-import removal. Either a code cell changed for some "
            "other reason, or an import was added, or a removed import carried a comment - "
            "`# noqa: F401` marks an import that is load-bearing while unreferenced, and this "
            "command will not delete the evidence that it was. Re-run the notebook, or use "
            "sync-prose for a markdown-only edit."
        )

    before_counts = _output_counts(nb)
    result = subprocess.run(
        [sys.executable, "-m", "jupytext", "--to", "ipynb", "--update", str(py)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        if "No module named jupytext" in result.stderr:
            raise SystemExit(
                f"{rel}: jupytext is not installed in {sys.executable}. Run this command through "
                "the repository environment with `uv run python`."
            )
        raise SystemExit(f"{rel}: jupytext --update failed:\n{result.stderr}")

    after_counts = _output_counts(json.loads(nb_path.read_text(encoding="utf-8")))
    if after_counts != before_counts:
        lost = [i + 1 for i, (b, a) in enumerate(zip(before_counts, after_counts)) if a < b]
        raise SystemExit(
            f"{rel}: the update changed the outputs, which is the one thing it exists to "
            + (
                f"avoid - code cell(s) {lost} lost theirs. "
                if lost
                else f"avoid - {len(before_counts)} code cells before, {len(after_counts)} now. "
            )
            + "The file has been left as jupytext wrote it; restore it with `git checkout`."
        )
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    stamp = dict(stamp)
    stamp["source_py_blob"] = git_blob(py, write=True)
    # 列出每个绑定的名称。这是唯一一份指明具体删除了哪些导入的记录。
    # 分类器有一个盲区：靠副作用发挥作用的导入看上去也像无用导入。
    # 只有把名称记下来，读者日后才能核查这一点。
    stamp["notes"] = (
        f"unreferenced imports removed from the .py at {datetime.now(UTC).isoformat()} without "
        f"re-executing: {', '.join(removed)}. Every other code cell is identical to blob "
        f"{stamped_blob[:12]}; no output was rewritten."
    )
    nb.setdefault("metadata", {})[STAMP_KEY] = stamp
    nb_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return stamp["source_py_blob"]


def sync_inert(nb_path: Path, reason: str) -> str:
    # 中文说明
    # 同步一项不会改变既有运行计算结果的代码改动，无需重新运行。
    #
    # 这是 ``sync-*`` 系列的最后一种办法，也是唯一无法单凭源码作出判定的办法。
    # ``sync-prose``、``sync-alt``、``sync-paths`` 和 ``sync-imports`` 各自都能自动识别其处理的改动，
    # 并拒绝其他改动。有些不影响结果的编辑无法这样识别，例如，从上次运行的参数已使其成立的判断条件中
    # 删除一个合取项，或逐层传递一个不参与生成任何已存储标识的参数。
    # 规则 6 规定，此类修正无需重新运行。对于案例研究已冻结其样本总体的笔记本，
    # 重新运行不仅成本高，冻结机制还会拒绝执行，因此其他选择只剩下
    # 交付没有输出的笔记本，或干脆不修正。
    #
    # 除了“改动不影响结果”这一断言，其余条件都由程序核验。磁盘上的输出必须仍与所记录的那次运行
    # 生成的输出逐字节相同，因此编辑过、重新渲染过或手写的输出都无法借此命令混入。
    # ``.py`` 必须确实发生过变化，而且 ``.ipynb`` 的源码会从 ``.py`` 重建，
    # 因此两个配对文件的源码不会不一致。
    #
    # 程序无法核验的是改动为何不影响结果，所以必须提供 ``reason`` 并将其写入标记。
    # ``executed_at``、``executor``、``parameters`` 和 ``outputs_digest`` 都会保留，
    # 因为输出仍属于原来的那次运行，而若虚构执行时间，
    # 它就会成为记录中唯一一项日后谁也无法纠正的信息。
    """Fold a code edit that cannot change what the executed run computed, without re-running.

    The last resort of the ``sync-*`` family, and the only one that is not decidable from
    the source alone. ``sync-prose``, ``sync-alt``, ``sync-paths`` and ``sync-imports`` each
    recognise their edit mechanically and refuse anything else. Some inert edits are not
    recognisable that way: removing a conjunct from a guard that the executed run's own
    parameters already made true, or threading an argument that does not enter any stored
    identity. Rule 6 says such a fix does not owe a re-run, and for a notebook whose case
    study froze its populations a re-run is not merely expensive - the freeze refuses it, so
    the alternatives are shipping the notebook with no outputs or not fixing it at all.

    What is checked mechanically is everything except the claim itself. The outputs on disk
    must still be byte-for-byte the ones the recorded run produced, so no edited, re-rendered
    or hand-written output can enter under this command; the ``.py`` must actually have moved;
    and the ``.ipynb`` source is rebuilt from the ``.py`` so the pair cannot disagree.

    What is not checked is why the edit is inert, which is why ``reason`` is required and is
    written into the stamp. ``executed_at``, ``executor``, ``parameters`` and
    ``outputs_digest`` are kept: the outputs are still that run's, and a fabricated execution
    time would be the one part of the record nobody could later correct.
    """
    py = paired_py(nb_path)
    rel = nb_path.relative_to(REPO_ROOT)
    if py is None:
        raise SystemExit(f"no paired .py for {rel}")
    if len(reason.split()) < 5:
        raise SystemExit(
            f"{rel}: --reason must say why the edit cannot change what the run computed. "
            "It is the only record of an assertion this command cannot check."
        )
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    stamp = nb.get("metadata", {}).get(STAMP_KEY)
    if not stamp:
        raise SystemExit(
            f"{rel} carries no provenance stamp, so there is no executed state to preserve. Run it."
        )
    recorded = stamp.get("outputs_digest")
    if recorded is None:
        raise SystemExit(
            f"{rel}: the stamp records no outputs_digest, so nothing pins its outputs."
        )
    if recorded != outputs_digest(nb):
        raise SystemExit(
            f"{rel}: the outputs on disk are not the ones the stamp records, so this is not an "
            "edit that left the run's results alone. Re-run the notebook, or use the sync-* "
            "command that matches what actually changed."
        )
    stamped_blob = stamp["source_py_blob"]
    if stamped_blob == git_blob(py):
        raise SystemExit(
            f"{rel}: the .py has not moved since the stamp, so there is nothing to fold in."
        )

    before_counts = _output_counts(nb)
    result = subprocess.run(
        [sys.executable, "-m", "jupytext", "--to", "ipynb", "--update", str(py)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        if "No module named jupytext" in result.stderr:
            raise SystemExit(
                f"{rel}: jupytext is not installed in {sys.executable}. Run this command through "
                "the repository environment with `uv run python`."
            )
        raise SystemExit(f"{rel}: jupytext --update failed:\n{result.stderr}")

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    if _output_counts(nb) != before_counts:
        raise SystemExit(
            f"{rel}: the update changed the outputs, which is the one thing it exists to avoid. "
            "The file has been left as jupytext wrote it; restore it with `git checkout`."
        )
    if outputs_digest(nb) != recorded:
        raise SystemExit(
            f"{rel}: the update changed outputs_digest, so the .py and the executed notebook "
            "disagree about more than the source. Restore it with `git checkout`."
        )

    stamp = dict(stamp)
    previous_library = stamp.get("library_digest")
    stamp["source_py_blob"] = git_blob(py, write=True)
    stamp["library_digest"] = library_digest(py)
    stamp["inert_edit"] = {
        "reason": reason,
        "folded_at": datetime.now(UTC).isoformat(),
        "previous_source_py_blob": stamped_blob,
        "previous_library_digest": previous_library,
    }
    nb.setdefault("metadata", {})[STAMP_KEY] = stamp
    nb_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return stamp["source_py_blob"]


def sync_paths(nb_path: Path) -> str:
    # 中文说明
    # 为仅经路径清理工具改写的笔记本重新写入溯源标记。
    #
    # `sanitize_notebook_paths.py` 会改写单元格输出，去除特定机器上的路径。
    # 输出中的路径也参与 `outputs_digest` 的哈希计算，因此清理后会被判为过期。
    # 现有各级处理都不适用：`sync-prose` 会因输出有变而拒绝处理，
    # `sync-alt` 写入的是替代文本，而图表标题属于代码改动。
    #
    # 在这里，重新运行不只代价高，做法本身也不对。重新执行无法去除输出中的工作树路径，
    # 只会写入*当前*工作树的路径，因此检查等于要求执行恰好会重新引入缺陷的操作。
    # `VOLATILE_OUTPUT_KEYS` 对图表 `alt` 的处理依据也是如此：
    # 重新执行同样无法改变图像。
    #
    # 这种改动可以核验。仅凭“作者说只改了路径”无法通过检查。
    # 程序会读取已提交的笔记本，对其应用路径清理工具，并要求结果与磁盘上的文件完全相同。
    # 任何其他变化，无论是数值改变、单元格被编辑，还是图表被重新生成，都无法通过比较，会被拒绝。
    # 标记保留原有的 `source_py_blob`、`executed_at` 和 `executor`，因为 `.py`
    # 没有变化，输出也仍是那次运行生成的。
    """Re-stamp a notebook whose only change is the path sanitizer's rewrite.

    `sanitize_notebook_paths.py` rewrites machine-specific paths out of cell outputs, and
    a path in an output is hashed by `outputs_digest`, so a sanitize reads as stale. None
    of the existing tiers covers it: `sync-prose` refuses because the outputs moved,
    `sync-alt` writes alt text, and a figure title is a code change.

    A re-run is the wrong answer here, and not merely an expensive one. Re-executing
    cannot remove a worktree path from an output - it writes the *current* worktree's path
    instead - so the gate would be demanding the one action that reintroduces the defect.
    That is the same argument `VOLATILE_OUTPUT_KEYS` makes for figure `alt`: re-executing
    cannot change the image either.

    Decidable rather than trusted. This does not accept "the author says it was only
    paths". It reads the committed notebook, applies the sanitizer to it, and requires the
    result to equal the file on disk exactly. Anything else - a number that moved, a cell
    that was edited, a figure that was regenerated - fails that comparison and is refused.
    The stamp keeps its `source_py_blob`, `executed_at` and `executor`, because the `.py`
    did not change and the outputs are still the ones that run produced.
    """
    return _fold_output_rewrite(
        nb_path,
        rewrite=_sanitize_rewrite,
        what="paths sanitized",
        note="machine-specific paths sanitized out of the outputs",
    )


def _sanitize_rewrite(raw: str) -> str:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from sanitize_notebook_paths import sanitize_notebook

    return sanitize_notebook(raw)[0]


def _plotly_rewrite(raw: str) -> str:
    return _plotly_rewrite_counted(raw)[0]


def _plotly_rewrite_counted(raw: str) -> tuple[str, int, int]:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from strip_plotly_json import strip_plotly

    return strip_plotly(raw)


def sync_plotly(nb_path: Path) -> str:
    # 中文说明
    # 为仅移除了 Plotly JSON 的笔记本重新写入溯源标记。
    #
    # 如果输出中已有同一图表的静态 `image/png` 图像，`strip_plotly_json.py` 就会从该输出中
    # 移除内嵌的 `application/vnd.plotly.v1+json` 数据。
    # 这些数据也参与 `outputs_digest` 的哈希计算，因此移除后会被判为过期。
    #
    # 这里不应重新运行，原因与路径清理后相同：重新执行会直接写回 Plotly JSON，
    # 因此检查等于要求执行恰好会撤销修正的操作。
    # 读者看到的内容没有任何变化：移除操作所依赖的 PNG 正是读者在静态视图中原本就能看到的图像，
    # 而对于没有 PNG 的输出，
    # 清理工具会拒绝处理。
    #
    # 与 `sync_paths` 一样，这种改动可以核验，无需采信声明：对已提交的笔记本再次执行移除操作，
    # 所得结果必须与磁盘上的文件逐字节相同。
    """Re-stamp a notebook whose only change is the Plotly JSON strip.

    `strip_plotly_json.py` removes the embedded `application/vnd.plotly.v1+json`
    payload from outputs that already carry a static `image/png` of the same figure.
    That payload is hashed by `outputs_digest`, so the strip reads as stale.

    A re-run is the wrong answer for the same reason it is wrong after a path
    sanitize: re-executing writes the Plotly JSON straight back, so the gate would be
    demanding the one action that undoes the fix. Nothing a reader sees moves - the
    PNG the strip relies on is the figure every static reader was already shown, and
    the stripper refuses to touch an output that has no PNG.

    Decidable rather than trusted, exactly as `sync_paths` is: the committed notebook
    is re-stripped and the result must equal the file on disk byte for byte.
    """
    return _fold_output_rewrite(
        nb_path,
        rewrite=_plotly_rewrite,
        what="Plotly JSON stripped",
        note="embedded Plotly figure JSON stripped from outputs carrying a static image",
    )


def _fold_output_rewrite(
    nb_path: Path,
    *,
    rewrite: Callable[[str], str],
    what: str,
    note: str,
) -> str:
    # 中文说明
    # 将笔记本输出中可按同一规则重现的改写记入溯源标记。
    #
    # `sync_paths` 和 `sync_plotly` 共用此函数，两者只有改写规则和提示措辞不同。
    # 重新执行无法产生这两种改动，反而会撤销它们，
    # 因此标记保留原有的 `source_py_blob`、`executed_at` 和 `executor`，
    # 只更新 `outputs_digest`。
    #
    # 这里会核实改动内容，不单凭作者的说法作判断。函数对 HEAD 提交中的笔记本
    # 重新应用 *rewrite*，要求结果与工作副本完全一致。
    # 任何数值变化、单元格编辑或图形重新生成都会导致比对失败，函数也会拒绝该文件，
    # 因为它无法区分这些情况。
    """Fold a mechanical, re-derivable rewrite of a notebook's outputs into its stamp.

    Shared by `sync_paths` and `sync_plotly`, which differ only in the rewrite and the
    wording. Both are edits that re-executing cannot produce and would in fact reverse,
    so the stamp keeps its `source_py_blob`, `executed_at` and `executor` and only
    `outputs_digest` moves.

    Nothing here takes the author's word for what changed. It re-applies *rewrite* to
    the notebook as committed at HEAD and requires the result to equal the working copy
    exactly; a moved number, an edited cell or a regenerated figure fails that and is
    refused, because this cannot tell one from the other.
    """
    rel = nb_path.relative_to(REPO_ROOT)

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    stamp = nb.get("metadata", {}).get(STAMP_KEY)
    if not stamp:
        raise SystemExit(
            f"{rel} carries no provenance stamp, so there is no executed state to preserve."
        )

    # 改写已记入标记。批处理在中途停止后必须能继续。如果没有这项判断，
    # 第二次处理时就会拒绝第一次已处理完的每个笔记本。因为磁盘上的标记此时理应
    # 与 HEAD 中的标记不同，而这恰好是下方检查会拒绝的情况。
    if stamp.get("outputs_digest") == outputs_digest(nb):
        return stamp["outputs_digest"]

    committed = subprocess.run(
        ["git", "show", f"HEAD:{rel}"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if committed.returncode != 0:
        raise SystemExit(
            f"{rel} is not committed at HEAD, so there is nothing to compare the rewrite "
            "against. This command folds in a rewrite of an already-committed notebook."
        )

    old = json.loads(committed.stdout)
    old_stamp = old.get("metadata", {}).get(STAMP_KEY) or {}

    # 在引入 `outputs_digest` 之前写入的标记无法用来核对当时的输出。
    # 检查程序明确体现了这一点：它会统计这类笔记本，
    # 但不会判定其失败。因此，这次改写不会使已有记录失效，也就无须
    # 重新写入标记。如果在这里写入摘要，就等于断言这些输出来自那次运行，
    # 而缺少该字段恰恰意味着谁也无法作出这个断言。
    #
    # 如果没有这个分支，下方比较就会得到 `<digest> != None`，并以“改写前就已过时”为由
    # 拒绝该笔记本。这个结论有误：缺少记录意味着无法判定输出的新旧，
    # 不等于输出已经过时。`18_transaction_costs` 和 `19_risk_management` 中有六个笔记本
    # 处于这种状态，`sync_paths` 此前也一直因此拒绝它们。
    # 这项检查必须在任何标记比较之前执行，因为只有它能确认
    # 工作副本仅包含这次改写。下方每个分支都以此为前提，
    # 包括完全不写入标记的分支。
    if json.loads(rewrite(committed.stdout)) != nb:
        raise SystemExit(
            f"{rel}: the file on disk is not the committed notebook with {what}, so something "
            "else changed too. Refusing - this command cannot tell a moved number from a "
            "mechanical rewrite, so it insists the two agree exactly."
        )

    if old_stamp.get("outputs_digest") is None:
        return ""

    if old_stamp.get("outputs_digest") != stamp.get("outputs_digest"):
        raise SystemExit(
            f"{rel}: the stamp on disk is not the one at HEAD, so this working copy carries "
            "more than the rewrite. Refusing rather than stamping over it."
        )
    if outputs_digest(old) != old_stamp.get("outputs_digest"):
        raise SystemExit(
            f"{rel}: the committed notebook's outputs already disagree with its own stamp, so "
            "it was stale before this rewrite. That is a re-run, not a mechanical edit."
        )

    stamp = dict(stamp)
    stamp["outputs_digest"] = outputs_digest(nb)
    stamp["notes"] = (
        f"{note} at {datetime.now(UTC).isoformat()} without re-executing; every other "
        f"byte of every output is identical to the run stamped at "
        f"{stamp.get('executed_at', 'unknown')}"
    )
    nb.setdefault("metadata", {})[STAMP_KEY] = stamp
    nb_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return stamp["outputs_digest"]


def _splice_alt(
    old_segments: tuple[str, ...], new_segments: tuple[str, ...], carried: str
) -> str | None:
    # 中文说明
    # 将 *carried* 中的文字片段替换为 *new_segments*，保留插值结果。
    #
    # 动态生成的替代文本会渲染为 ``seg0 + value0 + seg1 + value1 + ...``，只有其中的插值结果
    # 需要由内核生成。这些值已保存在执行输出中，因此修改 f 字符串替代文本的措辞无须启动内核：
    # 先从旧文字片段之间提取各个值，
    # 再用新片段和这些值重组文本。
    #
    # 提取插值结果这一步可能出错，而且错误不易察觉。从左向右查找下一个片段时，
    # 会取首次匹配的位置，而那里未必是分隔处。例如，
    # 若片段为 ``("IC ", ".")``，已保存的文本为 ``"IC 0.031."``，则 ``.`` 会匹配
    # 数值中的小数点，提取的值就成了 ``"0"``，余下的 ``"031."`` 则会追加到新
    # 文字之后。这样会损坏输出，还会用标记把它记为最新结果，
    # 后果比拒绝改写更糟。
    #
    # 因此，这里用带锚点的正则表达式分别进行贪婪匹配和非贪婪匹配，
    # 仅在两次切分结果一致时才接受。将最后一个片段锚定在字符串末尾，即可
    # 排除上述误读。要求两次结果一致，则可以识别确有歧义的替代文本：
    # 多种切分方式都符合源代码，无法判断笔记本实际采用的是哪一种。
    # 这些情况需要重新执行。
    #
    # 如果无法唯一确定插值结果，或者新旧两份源代码的插值次数不同，
    # 就返回 None。插值次数不同意味着替代文本对数据的陈述发生了变化，
    # 改动已超出措辞范围。
    """*carried* with its prose replaced by *new_segments*, keeping the interpolated values.

    A computed alt renders as ``seg0 + value0 + seg1 + value1 + ...`` and only the values
    need a kernel to produce. They are already in the executed output, so a prose fix to an
    f-string alt does not need one: recover the values from between the OLD segments, then
    rebuild around the NEW ones.

    Recovering them is where this can go wrong, and quietly. Scanning left to right for the
    next segment takes the FIRST occurrence, which is not necessarily the delimiter: with
    segments ``("IC ", ".")`` and carried ``"IC 0.031."``, the ``.`` matches inside the
    number and the value is read as ``"0"``, leaving ``"031."`` to be appended after the new
    prose. The output is corrupted and then stamped as current, which is worse than
    refusing.

    So the split is done by an anchored regex, both greedily and non-greedily, and accepted
    only when the two agree. Anchoring the last segment to the end of the string is what
    rejects the reading above; requiring the two passes to agree is what catches a genuinely
    ambiguous alt, where more than one split is consistent with the source and there is no
    way to tell which the notebook meant. Those need the run.

    None whenever the values cannot be recovered unambiguously, or when the two sources
    interpolate a different number of times - that is a change to what the alt asserts about
    the data, not to its wording.
    """
    if len(old_segments) != len(new_segments):
        return None
    if len(old_segments) == 1:
        # 没有需要保留的插值，整段替代文本都是普通文字。
        return new_segments[0] if carried == old_segments[0] else None
    body = "(.*?)".join(re.escape(segment) for segment in old_segments)
    lazy = re.fullmatch(body, carried, re.DOTALL)
    greedy = re.fullmatch("(.*)".join(re.escape(s) for s in old_segments), carried, re.DOTALL)
    if lazy is None or greedy is None or lazy.groups() != greedy.groups():
        return None
    values = lazy.groups()
    rebuilt = new_segments[0]
    for segment, value in zip(new_segments[1:], values, strict=True):
        rebuilt += value + segment
    return rebuilt


def _image_outputs(cell: dict) -> list[dict]:
    # 中文说明
    # 该单元格的图像输出，按生成各图像的替代文本函数调用在源代码中出现的顺序排列。
    """The cell's image outputs, in the order the alt calls that produced them appear."""
    return [out for out in cell.get("outputs", []) if "image/png" in (out.get("data") or {})]


def sync_alt(nb_path: Path) -> str:
    # 中文说明
    # 将修正后的替代文本同步到已执行的笔记本，无须重新运行。
    #
    # ``sync_prose`` 有意拒绝这种改动，因为它会保留输出。如果输出元数据不含修正后的
    # 替代文本，标记就会把新文本记为当前版本，而笔记本仍会呈现
    # 旧句子。``alt_text_only_drift`` 只在输出已包含修正后的替代文本时才接受改动，
    # 但此前没有任何步骤会把它写入输出。因此，文档所述的低成本做法实际上用不了：
    # 一组人修正运行耗时 40 秒的笔记本中的替代文本时，直接重新运行了笔记本；
    # 另一组人的笔记本耗时以小时计，最需要这种做法，却无法使用。
    #
    # 这里补上了缺失的步骤。``show_plotly_with_alt`` 将替代文本写入
    # ``metadata["image/png"]["alt"]``，图像则取自 ``fig._repr_mimebundle_()``。
    # 后者从不读取替代文本字符串，因此将修正后的替代文本写入输出元数据，
    # 得到的字节与重新运行的结果完全相同，
    # 检查程序所验证的结论也依然成立。
    #
    # 只有将替代文本字面量置空后每个代码单元格都与原来一致（即 ``alt_text_only_drift`` 所做的检查），
    # 而且每处需要改写的替代文本都能改写，才会继续。
    # 普通字面量直接复制。动态生成的替代文本保留输出中已有的插值结果，
    # 只替换这些值前后的文字。如果替代文本通过变量传入，函数就会拒绝改写，
    # 因为源代码中根本没有渲染后的文本。
    """Fold an alt-text correction into an executed notebook, without re-running it.

    ``sync_prose`` deliberately refuses this: it keeps the outputs, so an alt the output
    metadata does not carry would be stamped as current while the notebook still renders
    the old sentence. ``alt_text_only_drift`` accepts a corrected alt, but only once the
    outputs carry it - and nothing wrote it there. That left the cheap path documented and
    unreachable: the band correcting an alt on a 40-second notebook just re-ran it, and the
    band that would have needed it most, on a notebook priced in hours, had no way in.

    This is the missing half. ``show_plotly_with_alt`` publishes the alt as
    ``metadata["image/png"]["alt"]`` and takes the image from ``fig._repr_mimebundle_()``,
    which never sees the string - so writing the corrected alt into the output metadata
    produces exactly the bytes a re-run would, and the gate's claim stays true rather than
    being talked around.

    Refuses unless every code cell is identical once the alt literals are blanked, which is
    the same test ``alt_text_only_drift`` applies, and unless every alt it must rewrite is
    one it can rewrite: a plain literal is copied, a computed alt keeps the values already
    in the output and takes the new prose around them, and an alt passed as a variable is
    refused because its rendered text is not in the source at all.
    """
    py = paired_py(nb_path)
    rel = nb_path.relative_to(REPO_ROOT)
    if py is None:
        raise SystemExit(f"no paired .py for {rel}")
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    stamp = nb.get("metadata", {}).get(STAMP_KEY)
    if not stamp:
        raise SystemExit(
            f"{rel} carries no provenance stamp, so there is no executed state to preserve. Run it."
        )
    stamped_blob = stamp["source_py_blob"]
    old = subprocess.run(
        ["git", "cat-file", "blob", stamped_blob],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if old.returncode != 0:
        raise SystemExit(
            f"{rel} is stamped against blob {stamped_blob[:12]}, which is not in this repo, so "
            "the code cells cannot be compared. This is NOT a reason to re-run: it means the .py "
            "that was executed was never stored, which is the normal state for a run against an "
            "uncommitted working tree. Reconstruct that source, check it hashes to the sha above "
            "with `git hash-object <file>`, then `git hash-object -w <file>` to put it in the "
            "store. Stamps written from here on store the blob, so this cannot recur for them."
        )
    old_source = old.stdout
    before = code_cells_only(_comparable(old_source, blank_alts=True))
    after = code_cells_only(_comparable(py.read_text(encoding="utf-8"), blank_alts=True))
    if before is None or after is None:
        raise SystemExit(f"{rel}: could not parse one of the two sources - refusing")
    if before != after:
        where = next(
            (i for i, (a, b) in enumerate(zip(before, after)) if a != b),
            min(len(before), len(after)),
        )
        detail = f"code cell {where + 1} differs"
        if len(before) != len(after):
            detail = f"{len(before)} code cells in the executed source, {len(after)} now"
        raise SystemExit(
            f"{rel}: {detail} for something other than an alt literal, so the outputs on disk "
            "are not the ones this source produces. Re-run the notebook."
        )

    # 在进行任何修改之前，先依据笔记本执行后的原始状态规划每一处改写。
    # 这样，只要有一个单元格无法改写，整条命令就会被拒绝，避免笔记本只更新了一半。
    # 原子性要求正是为了防止这种故障。
    old_bodies = _code_bodies(old_source)
    new_bodies = _code_bodies(py.read_text(encoding="utf-8"))
    nb_code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
    if not (len(old_bodies) == len(new_bodies) == len(nb_code_cells)):
        raise SystemExit(
            f"{rel}: {len(old_bodies)} code cells in the executed source, {len(new_bodies)} now, "
            f"{len(nb_code_cells)} in the notebook. Cannot line them up - re-run the notebook."
        )
    plan: list[str] = []
    for cell, old_body, new_body in zip(nb_code_cells, old_bodies, new_bodies, strict=True):
        src = "".join(cell.get("source", []))
        if not any(fn in src for fn in ALT_FUNCS):
            continue
        old_alts = _blank_alts(old_body)
        new_alts = _blank_alts(new_body)
        if old_alts is None or new_alts is None:
            raise SystemExit(f"{rel}: an alt-bearing cell does not parse - refusing")
        outputs = _image_outputs(cell)
        if not (len(old_alts[1]) == len(new_alts[1]) == len(outputs)):
            raise SystemExit(
                f"{rel}: {len(new_alts[1])} alt call(s) in the source against {len(outputs)} "
                "image output(s). The notebook is not the render of this source. Re-run it."
            )
        for old_alt, new_alt, output in zip(old_alts[1], new_alts[1], outputs, strict=True):
            carried = ((output.get("metadata") or {}).get("image/png") or {}).get("alt")
            if isinstance(new_alt, str):
                plan.append(new_alt)
            elif isinstance(new_alt, tuple) and isinstance(old_alt, tuple):
                if carried is None:
                    raise SystemExit(
                        f"{rel}: a computed alt has no text in the executed output, so its "
                        "interpolated values cannot be recovered. Re-run the notebook."
                    )
                spliced = _splice_alt(old_alt, new_alt, carried)
                if spliced is None:
                    raise SystemExit(
                        f"{rel}: a computed alt interpolates a different number of values than "
                        "the executed one, which changes what it asserts about the data rather "
                        "than how it is worded. Re-run the notebook."
                    )
                plan.append(spliced)
            else:
                raise SystemExit(
                    f"{rel}: an alt is passed as a variable, so its rendered text is not in the "
                    "source and cannot be written into the output. Re-run the notebook."
                )

    if not plan:
        raise SystemExit(
            f"{rel}: no alt text to write. If the edit was markdown only, use sync-prose."
        )

    before_counts = _output_counts(nb)
    result = subprocess.run(
        [sys.executable, "-m", "jupytext", "--to", "ipynb", "--update", str(py)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        if "No module named jupytext" in result.stderr:
            raise SystemExit(
                f"{rel}: jupytext is not installed in {sys.executable}. Run this command through "
                "the repository environment with `uv run python`."
            )
        raise SystemExit(f"{rel}: jupytext --update failed:\n{result.stderr}")

    updated = json.loads(nb_path.read_text(encoding="utf-8"))
    after_counts = _output_counts(updated)
    if after_counts != before_counts:
        raise SystemExit(
            f"{rel}: the update changed the outputs, which is the one thing it exists to avoid. "
            "The file has been left as jupytext wrote it; restore it with `git checkout`."
        )

    # 在 jupytext 刚写入的文件中重新确定计划要修改的目标，因为计划中保存的对象
    # from the notebook as it was read, and writing into those would be discarded.
    written = 0
    position = 0
    for cell in updated.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        if not any(fn in src for fn in ALT_FUNCS):
            continue
        for output in _image_outputs(cell):
            output.setdefault("metadata", {}).setdefault("image/png", {})["alt"] = plan[position]
            position += 1
            written += 1
    if written != len(plan):
        raise SystemExit(
            f"{rel}: planned {len(plan)} alt rewrite(s) but the updated notebook has {written} "
            "image output(s) under alt calls. The file has been left as jupytext wrote it; "
            "restore it with `git checkout`."
        )

    stamp = dict(stamp)
    stamp["source_py_blob"] = git_blob(py, write=True)
    stamp["notes"] = (
        f"alt text synced from the .py at {datetime.now(UTC).isoformat()} without re-executing; "
        f"every code cell is identical to blob {stamped_blob[:12]} once alt literals are blanked, "
        f"and {written} output alt(s) were rewritten to match"
    )
    updated.setdefault("metadata", {})[STAMP_KEY] = stamp
    nb_path.write_text(json.dumps(updated, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return stamp["source_py_blob"]


def _uncomment(line: str) -> str:
    # 中文说明
    # 移除 ``#`` 注释前缀，并最多移除其后的一个空格。
    #
    # 不能用 `lstrip()`。Markdown 的行首空白有具体含义，例如嵌套列表项、
    # 带围栏的 YAML 块或缩进的续行。删掉所有行首空白，渲染出的正文就会
    # 与笔记本原文不同。`07_defining_the_learning_task/10_ml4t_library_ecosystem`
    # 中有一个嵌套四层的 `features:` 块，原先输出时丢失了全部层级。
    """Drop the ``#`` comment prefix and at most one space after it.

    Not `lstrip()`. Markdown carries meaning in leading whitespace - a nested list item, a
    fenced YAML block, an indented continuation - and stripping all of it renders prose that
    is not the prose in the notebook. `07_defining_the_learning_task/10_ml4t_library_ecosystem`
    has a `features:` block four levels deep that came out flat.
    """
    if line.startswith("# "):
        return line[2:]
    if line.startswith("#"):
        return line[1:]
    return line


def _cmd_prose(args: argparse.Namespace) -> int:
    # 中文说明
    # 打印每个笔记本的全部 Markdown 单元格，供审阅者单独审阅正文，无须接触代码。
    #
    # Markdown 已经以注释块的形式保存在 ``.py`` 的 ``# %% [markdown]`` 标记下，
    # 因此这里直接读取源文件，无须读取笔记本、启动内核、获取输出或
    # 执行代码。与直接阅读文件相比，这样可以*只*看正文，同时看到每个
    # 单元格的序号和标签。审阅者可以像读文档一样通读笔记本的文字，
    # 无须滚动跳过段落之间的代码。
    #
    # 打印的序号表示该单元格在所有 Markdown 单元格中的位置，方便编辑者
    # 再次定位。``--all`` 则对所有单元格编号，方便审阅者了解
    # 正文旁边有哪些单元格。
    """Print every markdown cell of each notebook, for a review pass that touches no code.

    The markdown is already in the ``.py`` as comment blocks under ``# %% [markdown]`` markers,
    so this reads the source rather than the notebook and needs no kernel, no outputs and no
    execution. What it adds over reading the file is that it shows *only* the prose, with each
    cell's index and tags, so a reviewer reads the notebook's writing as a document instead of
    scrolling past the code between the paragraphs.

    The index it prints is the cell's position among markdown cells, which is what an editor
    needs to find it again; ``--all`` numbers every cell instead, for a reviewer who needs to
    know what the prose sits next to.
    """
    for name in args.notebooks:
        path = Path(name).resolve()
        if path.suffix == ".ipynb":
            path = path.with_suffix(".py")
        if not path.exists():
            raise SystemExit(f"no such source: {path}")
        rel = display_path(path)
        cells = _percent_cells(path.read_text(encoding="utf-8"))
        # `_percent_cells` 的首个条目没有标记，保存的是第一个 `# %%` 之前的
        # jupytext 文件头。它不是单元格，将它计入会使每个序号和总数都多一，
        # 于是 `--all` 曾把一个含 35 个单元格的笔记本中的第二个单元格标为“第 3 个单元格，共 36 个”。
        if cells and not cells[0][0]:
            cells = cells[1:]
        shown = 0
        for i, (marker, kind, body) in enumerate(cells):
            if kind == "code":
                continue
            shown += 1
            tags = re.search(r"tags=(\[[^\]]*\])", marker)
            label = f"{rel}  markdown cell {shown}"
            if args.all:
                label += f"  (cell {i + 1} of {len(cells)})"
            if tags and tags.group(1) not in ("[]", ""):
                label += f"  tags={tags.group(1)}"
            print(f"\n=== {label} ===")
            for line in body.splitlines():
                print(_uncomment(line))
        if shown == 0:
            # 显示文字：`{rel}`：没有 Markdown 单元格
            print(f"{rel}: no markdown cells")
    return 0


def _cmd_sync_alt(args: argparse.Namespace) -> int:
    for name in args.notebooks:
        path = Path(name).resolve()
        if path.suffix == ".py":
            path = path.with_suffix(".ipynb")
        blob = sync_alt(path)
        # 显示文字：已同步 `{path.relative_to(REPO_ROOT)}` 的替代文本：source_py_blob=`{blob[:12]}`
        print(f"alt text synced {path.relative_to(REPO_ROOT)}: source_py_blob={blob[:12]}")
    return 0


def _cmd_sync_imports(args: argparse.Namespace) -> int:
    for name in args.notebooks:
        path = Path(name).resolve()
        if path.suffix == ".py":
            path = path.with_suffix(".ipynb")
        blob = sync_imports(path)
        # 显示文字：已同步 `{path.relative_to(REPO_ROOT)}` 的导入项：source_py_blob=`{blob[:12]}`
        print(f"imports synced {path.relative_to(REPO_ROOT)}: source_py_blob={blob[:12]}")
    return 0


def _cmd_sync_inert(args: argparse.Namespace) -> int:
    for name in args.notebooks:
        path = Path(name).resolve()
        if path.suffix == ".py":
            path = path.with_suffix(".ipynb")
        blob = sync_inert(path, args.reason)
        # 显示文字：已同步 `{path.relative_to(REPO_ROOT)}` 中不影响计算结果的改动：source_py_blob=`{blob[:12]}`
        print(f"inert edit synced {path.relative_to(REPO_ROOT)}: source_py_blob={blob[:12]}")
    return 0


def _cmd_sync_paths(args: argparse.Namespace) -> int:
    for name in args.notebooks:
        path = Path(name).resolve()
        if path.suffix == ".py":
            path = path.with_suffix(".ipynb")
        digest = sync_paths(path)
        if not digest:
            # 显示文字：已同步 `{path.relative_to(REPO_ROOT)}` 的路径：标记早于 outputs_digest，无须重新写入标记
            print(
                f"paths synced {path.relative_to(REPO_ROOT)}: stamp predates outputs_digest, nothing to re-stamp"
            )
            continue
        # 显示文字：已同步 `{path.relative_to(REPO_ROOT)}` 的路径：outputs_digest=`{digest[:12]}`
        print(f"paths synced {path.relative_to(REPO_ROOT)}: outputs_digest={digest[:12]}")
    return 0


def _cmd_sync_plotly(args: argparse.Namespace) -> int:
    for name in args.notebooks:
        path = Path(name).resolve()
        if path.suffix == ".py":
            path = path.with_suffix(".ipynb")
        digest = sync_plotly(path)
        if not digest:
            # 显示文字：已移除 `{path.relative_to(REPO_ROOT)}` 中嵌入的 Plotly JSON：标记早于 outputs_digest，无须重新写入标记
            print(
                f"plotly stripped {path.relative_to(REPO_ROOT)}: stamp predates outputs_digest, nothing to re-stamp"
            )
            continue
        # 显示文字：已移除 `{path.relative_to(REPO_ROOT)}` 中嵌入的 Plotly JSON：outputs_digest=`{digest[:12]}`
        print(f"plotly stripped {path.relative_to(REPO_ROOT)}: outputs_digest={digest[:12]}")
    return 0


def _cmd_sync_prose(args: argparse.Namespace) -> int:
    for name in args.notebooks:
        path = Path(name).resolve()
        if path.suffix == ".py":
            path = path.with_suffix(".ipynb")
        blob = sync_prose(path)
        # 显示文字：已同步 `{path.relative_to(REPO_ROOT)}` 的正文：source_py_blob=`{blob[:12]}`
        print(f"prose synced {path.relative_to(REPO_ROOT)}: source_py_blob={blob[:12]}")
    return 0


def _cmd_stamp(args: argparse.Namespace) -> int:
    if args.production:
        parameters: dict[str, object] = {}
    else:
        try:
            parameters = json.loads(args.parameters)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"--parameters is not valid JSON: {exc}") from exc
        if not isinstance(parameters, dict):
            raise SystemExit("--parameters must be a JSON object of override name to value")
    s = stamp_notebook(
        Path(args.notebook).resolve(),
        args.executor,
        args.notes,
        parameters=parameters,
        allow_unchanged_outputs=args.allow_unchanged_outputs,
    )
    # 显示文字：已为 `{args.notebook}` 写入溯源标记：source_py_blob=`{s['source_py_blob'][:12]}` executor=`{s['executor']}` production=`{s['production']}`
    print(
        f"stamped {args.notebook}: source_py_blob={s['source_py_blob'][:12]} "
        f"executor={s['executor']} production={s['production']}"
    )
    return 0


def _cmd_clear(args: argparse.Namespace) -> int:
    # 中文说明
    # 清除笔记本的输出、执行计数和溯源标记。
    #
    # 清除后的笔记本可以提交：它不再声称执行过任何一次运行，自然也没有运行结果会过时。
    # 在编辑 ``.py`` 之后、重新执行笔记本之前使用此命令，修正即可
    # 通过一次提交进入 ``main``，无须等待运行完成。
    """Strip outputs, execution counts and the provenance stamp from a notebook.

    The result is committable: it claims no run, so nothing about it can be stale.
    Use it after editing a ``.py`` and before the notebook is re-executed, so the
    correction lands on ``main`` in one commit instead of waiting on a run.
    """
    cleared = 0
    for name in args.notebooks:
        nb_path = Path(name).resolve()
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        nb.get("metadata", {}).pop(STAMP_KEY, None)
        nb.get("metadata", {}).pop("papermill", None)
        kept = []
        for cell in nb.get("cells", []):
            if cell.get("cell_type") == "code":
                cell["outputs"] = []
                cell["execution_count"] = None
                cell.get("metadata", {}).pop("papermill", None)
                cell.get("metadata", {}).pop("execution", None)
                if "injected-parameters" in (cell.get("metadata", {}).get("tags") or []):
                    continue
            kept.append(cell)
        nb["cells"] = kept
        nb_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"cleared {display_path(nb_path)}")
        cleared += 1
    if not cleared:
        # 显示文字：没有需要清除的内容
        print("nothing to clear")
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    only = {str(Path(p)) for p in args.paths} or None
    orphaned: list[str] = []
    since_ref: str | None = None
    if args.since:
        if only is not None:
            print("check: pass --since or paths, not both", file=sys.stderr)
            return 2
        merge_base = not args.no_merge_base
        # 这一步必须在范围检查提前返回之前执行。按其设计，check_all 无法发现
        # 已失去源文件的笔记本。如果改动只删除了一个 .py 文件，
        # 检查范围内就不会留下任何可供报告此问题的对象。
        orphaned = notebooks_orphaned_since(args.since, merge_base=merge_base)
        scope = notebooks_changed_since(args.since, merge_base=merge_base)
        only = {str(nb.relative_to(REPO_ROOT)) for nb in scope}
        since_ref = _fork_point(args.since) if merge_base else args.since
        if not only and not orphaned:
            # 显示文字：笔记本同步检查通过：相对于 `{args.since}`，没有笔记本发生变化
            print(f"notebook sync OK: no notebook is changed relative to {args.since}")
            return 0
        if scope:
            # 显示文字：正在检查 `{len(scope)}` 个相对于 `{args.since}` 有改动的笔记本：
            print(f"checking {len(scope)} notebook(s) changed relative to {args.since}:")
            for nb in scope:
                print(f"  {nb.relative_to(REPO_ROOT)}")
            print()
    result = check_all(strict=args.strict, only=only)
    stale, testmode, contradicted, unverified, alt_only, hollow = result[:6]
    outputs_changed, library_drift, undigested = result[6:]
    lost = destamped(ref=since_ref, only=only)
    fail = bool(
        stale or testmode or contradicted or lost or hollow or orphaned or outputs_changed
    ) or (args.strict and bool(unverified))
    if orphaned:
        # 显示文字：源文件缺失（配对的 .py 已删除，但渲染出的 .ipynb 仍然保留。请恢复源文件，或一并删除笔记本）：
        print(
            "ORPHANED (the paired .py was deleted but the rendered .ipynb was kept — "
            "restore the source or delete the notebook with it):"
        )
        for r in orphaned:
            print(f"  {r}")
    if hollow:
        # 显示文字：缺少执行痕迹（笔记本带有溯源标记，但标记所记录的运行没有留下任何执行痕迹。请清除笔记本的输出、执行计数和溯源标记，或重新执行笔记本）：
        print(
            "HOLLOW (carries a provenance stamp over a notebook with no trace of a run — "
            "a run that left nothing behind; clear the notebook or re-execute it):"
        )
        for r in hollow:
            print(f"  {r}")
    if lost:
        # 显示文字：标记已移除（该笔记本在此分支的分叉点带有溯源标记，现在已无标记）：
        print("DE-STAMPED (carried a provenance stamp where this branch forked, and does not now):")
        for r in lost:
            print(f"  {r}")
    if stale:
        prose, alt, imports, executable = [], [], [], []
        for r in stale:
            nb_path = REPO_ROOT / r
            py = paired_py(nb_path)
            stamped = (
                json.loads(nb_path.read_text(encoding="utf-8"))
                .get("metadata", {})
                .get(STAMP_KEY, {})
                .get("source_py_blob")
            )
            if py is None or not stamped:
                executable.append(r)
            elif drift_is_prose_only(stamped, py):
                prose.append(r)
            elif drift_is_alt_and_prose_only(stamped, py):
                alt.append(r)
            elif drift_is_unused_import_only(stamped, py)[0]:
                imports.append(r)
            else:
                executable.append(r)
        if prose:
            print(
                "STALE, prose only (no code cell moved - fold it in, do NOT re-run:\n"
                "  uv run python .github/scripts/notebook_provenance.py sync-prose <nb.py>):"
            )
            for r in prose:
                print(f"  {r}")
        if alt:
            print(
                "STALE, alt text and prose only (no code cell moved for anything but an alt "
                "literal - fold it in, do NOT re-run:\n"
                "  uv run python .github/scripts/notebook_provenance.py sync-alt <nb.py>):"
            )
            for r in alt:
                print(f"  {r}")
        if imports:
            print(
                "STALE, unreferenced imports removed (no code cell moved for anything else - "
                "fold it in, do NOT re-run:\n"
                "  uv run python .github/scripts/notebook_provenance.py sync-imports <nb.py>):"
            )
            for r in imports:
                print(f"  {r}")
        if executable:
            # 显示文字：已过时（笔记本执行后有代码单元格发生变化，请在指定的标准环境中重新运行）：
            print(
                "STALE (a code cell changed since the notebook was executed - re-run in the "
                "canonical env):"
            )
            for r in executable:
                print(f"  {r}")
    if testmode:
        # 显示文字：测试模式（提交的运行使用了 papermill 参数覆盖，要求提交生产模式的运行）：
        print(
            "TEST-MODE (committed a run with papermill parameter overrides — must be production):"
        )
        for r in testmode:
            print(f"  {r}")
    if contradicted:
        # 显示文字：参数冲突（标记与已提交笔记本中的 injected-parameters 单元格不一致，请为产生这些输出的那次运行重新写入标记）：
        print(
            "CONTRADICTED (the stamp disagrees with the injected-parameters cell in the "
            "committed notebook — re-stamp the run that produced these outputs):"
        )
        for r in contradicted:
            print(f"  {r}")
    if outputs_changed:
        # 显示文字：输出已变更（保存的输出与溯源标记所记录的那次运行生成的输出不一致。笔记本可能被编辑过，或者某次运行在写回笔记本之前就已退出。请重新执行笔记本并重新写入溯源标记，或清除笔记本的输出、执行计数和溯源标记）：
        print(
            "OUTPUTS CHANGED (the stored outputs are not the ones the stamped run "
            "produced — the notebook was edited, or a run exited without rewriting it; "
            "re-execute and re-stamp, or clear it):"
        )
        for r in outputs_changed:
            print(f"  {r}")
    if alt_only:
        # 显示文字：仅替代文本有变化（.py 与标记所记录版本的差异仅限于图形的替代文本，输​​出中已包含新文本，重新执行也不会改变输出。允许通过）：
        print(
            "ALT-TEXT ONLY (the .py drifted from its stamp only in figure alt text the "
            "outputs already carry, so re-executing could not change them — allowed):"
        )
        for r in alt_only:
            print(f"  {r}")
    if library_drift:
        # 显示文字：库代码已变更（自笔记本执行以来，它导入的仓库代码已有改动，输出可能对应仓库中已不存在的代码。此项仅作提示，如需依赖这些数值，请重新运行）：
        print(
            "LIBRARY DRIFT (repository code this notebook imports has moved since it "
            "was executed, so its outputs may describe code no longer in the tree — "
            "advisory, re-run when the numbers matter):"
        )
        for r in library_drift:
            print(f"  {r}")
    if unverified:
        verb = "UNVERIFIED (no provenance stamp"
        verb += (
            " — FAILING under --strict):" if args.strict else " — advisory, backfill over time):"
        )
        print(verb)
        for r in unverified:
            print(f"  {r}")
    if not fail:
        # 显示文字：笔记本同步检查通过：`{len(stale)}` 个已过时，`{len(testmode)}` 个使用测试模式，`{len(contradicted)}` 个存在参数冲突，`{len(alt_only)}` 个仅替代文本有变化，`{len(outputs_changed)}` 个输出已变更，`{len(library_drift)}` 个库代码已变更（仅作提示），`{len(undigested)}` 个在引入摘要前已写入标记，`{len(unverified)}` 个未经验证（仅作提示）
        print(
            f"notebook sync OK: {len(stale)} stale, {len(testmode)} test-mode, "
            f"{len(contradicted)} contradicted, {len(alt_only)} alt-text-only, "
            f"{len(outputs_changed)} outputs-changed, {len(library_drift)} library-drift "
            f"(advisory), {len(undigested)} stamped before the digests existed, "
            f"{len(unverified)} unverified (advisory)"
        )
    return 1 if fail else 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("stamp", help="write a provenance stamp into a notebook")
    sp.add_argument("notebook")
    sp.add_argument("--executor", required=True, help="environment label, e.g. ml4t-gpu / local-uv")
    sp.add_argument("--notes", default=None)
    sp.add_argument(
        "--allow-unchanged-outputs",
        action="store_true",
        help=(
            "stamp even though the .py moved and the outputs did not - for a notebook "
            "genuinely deterministic enough that the change altered nothing it prints"
        ),
    )
    # 参数由执行方声明，工具不会从其他进程写入的
    # 笔记本元数据中推断参数。参见模块文档字符串。
    params = sp.add_mutually_exclusive_group(required=True)
    params.add_argument(
        "--production", action="store_true", help="this run used no parameter overrides"
    )
    params.add_argument(
        "--parameters",
        help="JSON object of the overrides this run used, e.g. '{\"MAX_SYMBOLS\": 5}'",
    )
    sp.set_defaults(func=_cmd_stamp)

    cp = sub.add_parser("check", help="gate: fail on stale or test-mode stamped notebooks")
    cp.add_argument("--strict", action="store_true", help="also fail on unstamped notebooks")
    cp.add_argument(
        "paths",
        nargs="*",
        help="restrict the scan to these files (the pre-commit gate passes the staged ones); "
        "with none given, the whole tree is scanned",
    )
    cp.add_argument(
        "--since",
        default=None,
        metavar="REF",
        help="check only notebooks this change touched relative to REF (e.g. origin/main), "
        "counting a notebook as touched when its paired .py changed. This is the merge "
        "gate: CI passes the PR base here",
    )
    cp.add_argument(
        "--no-merge-base",
        action="store_true",
        help="diff REF..HEAD instead of REF...HEAD — use for a push, where the question is "
        "what the published tree becomes relative to the previous tip, not what a branch "
        "adds on top of a base",
    )
    cp.set_defaults(func=_cmd_check)

    lp = sub.add_parser(
        "clear",
        help="strip outputs and the stamp so an edited notebook can be committed unexecuted",
    )
    lp.add_argument("notebooks", nargs="+")
    lp.set_defaults(func=_cmd_clear)

    yp = sub.add_parser(
        "sync-prose",
        help="fold a prose-only .py edit into the executed .ipynb, keeping its outputs",
        description=(
            "For a change that touches only markdown - rewording, merging, deleting or "
            "adding a markdown cell. Refuses if any code cell moved, so it cannot be used "
            "to commit an untested change; the notebook is not re-executed and the stamp "
            "keeps the time and executor of the run that produced the outputs."
        ),
    )
    yp.add_argument("notebooks", nargs="+", help=".ipynb or .py paths")
    yp.set_defaults(func=_cmd_sync_prose)

    sp = sub.add_parser(
        "sync-paths",
        help="fold the path sanitizer's rewrite into the executed .ipynb, keeping its outputs",
        description=(
            "For a notebook whose only change is `sanitize_notebook_paths.py` rewriting a "
            "machine-specific path out of a cell output. Re-running cannot fix that - it "
            "writes the current worktree's path instead - so the stamp keeps its executed_at "
            "and executor and only outputs_digest moves. Refuses unless the file on disk is "
            "exactly the committed notebook with the sanitizer applied."
        ),
    )
    sp.add_argument("notebooks", nargs="+", help=".ipynb or .py paths")
    sp.set_defaults(func=_cmd_sync_paths)

    gp = sub.add_parser(
        "sync-plotly",
        help="fold the Plotly JSON strip into the executed .ipynb, keeping its outputs",
        description=(
            "For a notebook whose only change is `strip_plotly_json.py` removing the "
            "embedded Plotly payload from outputs that already carry a static image of the "
            "same figure. Re-running cannot fix that - it writes the payload straight back - "
            "so the stamp keeps its executed_at and executor and only outputs_digest moves. "
            "Refuses unless the file on disk is exactly the committed notebook re-stripped."
        ),
    )
    gp.add_argument("notebooks", nargs="+", help=".ipynb or .py paths")
    gp.set_defaults(func=_cmd_sync_plotly)

    pp = sub.add_parser(
        "prose",
        help="print every markdown cell, for a review pass that touches no code",
        description=(
            "Reads the paired .py, where markdown cells are comment blocks, and prints only "
            "the prose with each cell's index and tags. Nothing is executed and nothing is "
            "written. Edit the .py and fold the result in with sync-prose."
        ),
    )
    pp.add_argument("notebooks", nargs="+", help=".ipynb or .py paths")
    pp.add_argument(
        "--all",
        action="store_true",
        help="also number each markdown cell among all cells, not only among the markdown ones",
    )
    pp.set_defaults(func=_cmd_prose)

    ap_alt = sub.add_parser(
        "sync-alt",
        help="fold an alt-text correction into the executed .ipynb, keeping its outputs",
        description=(
            "For a change that touches only figure alt text. Writes the corrected alt into "
            "the output metadata as well as the source, which is what makes the notebook "
            "genuinely current rather than merely re-stamped: the image bytes never depend "
            "on the alt string, so the result is the file a re-run would produce. Refuses if "
            "any code cell moved for any other reason, if an alt is passed as a variable, or "
            "if a computed alt interpolates a different number of values than the executed "
            "one. Use sync-prose for a markdown-only edit."
        ),
    )
    ap_alt.add_argument("notebooks", nargs="+", help=".ipynb or .py paths")
    ap_alt.set_defaults(func=_cmd_sync_alt)

    ap_imp = sub.add_parser(
        "sync-imports",
        help="fold the removal of unreferenced imports into the executed .ipynb",
        description=(
            "For a change that removes only imports no code cell references. Rule 6 already "
            "says such a fix does not owe a re-run; this is what lets it past the gate, which "
            "compares whole blobs and cannot tell one edit from another. Refuses if a code "
            "cell moved for any other reason, if an import was added, if the .py still carries "
            "an unused import, or if a removed import carried `# noqa: F401` or any other "
            "comment - that comment is the only signal in the source that an unreferenced "
            "import is load-bearing. Records every removed binding in the stamp."
        ),
    )
    ap_imp.add_argument("notebooks", nargs="+", help=".ipynb or .py paths")
    ap_imp.set_defaults(func=_cmd_sync_imports)

    ap_inert = sub.add_parser(
        "sync-inert",
        help="fold a code edit that cannot change what the executed run computed",
        description=(
            "The last resort of the sync-* family, for an inert edit none of the others "
            "recognises - a guard the run's own parameters already decided, an argument that "
            "enters no stored identity. It checks everything but the claim: the outputs must "
            "still be byte-identical to the recorded run's, the .py must have moved, and the "
            ".ipynb source is rebuilt from the .py. The claim itself goes in --reason and is "
            "written into the stamp, which keeps executed_at, executor and outputs_digest."
        ),
    )
    ap_inert.add_argument("notebooks", nargs="+", help=".ipynb or .py paths")
    ap_inert.add_argument(
        "--reason",
        required=True,
        help="why this edit cannot change what the run computed",
    )
    ap_inert.set_defaults(func=_cmd_sync_inert)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
