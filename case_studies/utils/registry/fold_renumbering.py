# 中文说明
# 重新标记登记库中拟合记录使用的折编号，无须重新拟合。
#
# 从 ``ml4t-diagnostic`` 0.1.4 开始，前向滚动窗口按时间先后输出，折 0 从最近窗口变成了最早窗口。窗口本身没有移动，库自带的测试保证变更前后 ``(train_start, train_end, val_start, val_end)`` 元组完全一致，拟合值也没有改变。变化的只有各窗口所附的整数编号。因此，在该版本发布前登记的所有内容都带旧编号；由于 ``computation`` 整体参与哈希，使用旧编号拟合的所有训练标识，都与相同配置现在解析出的标识不同。
#
# 为恢复一次重编号而重新拟合，就是 ``AGENTS.md`` 第 6 条指出的高成本错误。本模块直接重编号，并以复现保障安全：凡是要改写的派生值，都先从存储内容重算，再与已存结果核对。无法复现旧标识的迁移，没有依据写入新标识，因此任何一项检查不通过都会拒绝继续。
#
# 共有五类影响标识的位置包含折编号：
#
# ``computation.cv.folds``
#     折编号本身。
# ``computation.cv.identity``
#     对各折记录计算的 :func:`value_digest`，因此整数编号位于参与哈希的内容中。
# ``computation.expected_prediction_keys.digest``
#     对符合条件的验证行的 ``(symbol, timestamp, fold)`` 计算的 :func:`value_digest`。重算它需要这个数据框，所以制定迁移计划时要读取预测产物。
# ``computation.input_data_spec.splits``
#     窗口的第二份副本，折编号以字符串表示，保存它的载荷还有一个 ``fingerprint``。
# ``computation.model.effective_params_by_fold`` 与
# ``computation.task.imbalance.effective_class_weights_by_fold``
#     两个以折编号为键的字典。
#
# 出于同一原因，``case_studies/utils/strategy_analysis.py`` 独立列出了前四项，作为留出期重新拟合允许改变的内容。
#
# 标识的连带变化不止于训练。预测标识由训练哈希派生，回测标识由预测哈希派生，官方总体的哈希又来自其成员的摘要。因此，折重编号会改变上述所有标识。任何仍保留旧标识的地方都会形成悬空引用，问题已超出标签过时。最后的完整性核查因此会扫描登记库的每个文本列，寻找对已迁移标识的残余引用；如果只维护待更新表的清单，日后新增的表很容易遗漏。
"""Relabel the fold ids a registry was fitted under, without fitting again.

``ml4t-diagnostic`` 0.1.4 emits walk-forward windows chronologically, so fold 0 became the
earliest window where it had been the most recent one. The windows themselves did not move -
the library's own test pins the ``(train_start, train_end, val_start, val_end)`` tuples across
the change - and neither did any fitted value. Only the integer label attached to each window
did. Everything registered before that release therefore carries the old labels, and because
``computation`` is hashed whole, every training identity fitted under them differs from the one
the same configuration resolves to now.

Refitting to recover a relabeling is the expensive mistake ``AGENTS.md`` rule 6 names. This
module does the relabeling instead, and the discipline that makes that safe is reproduction:
every derived value it rewrites, it first recomputes from what is stored and checks against the
stored result. A migration that cannot reproduce the old identity has no business writing a new
one, so each of those checks is a refusal rather than a warning.

Five identity-bearing places carry the fold id, not one:

``computation.cv.folds``
    the ids themselves.
``computation.cv.identity``
    a :func:`value_digest` over the fold rows, so the integer is inside the hashed content.
``computation.expected_prediction_keys.digest``
    a :func:`value_digest` over ``(symbol, timestamp, fold)`` of the eligible validation rows.
    Recomputing it needs that frame, which is why planning reads the prediction artifacts.
``computation.input_data_spec.splits``
    a second copy of the windows with the fold as a string, and a ``fingerprint`` over the
    payload that holds it.
``computation.model.effective_params_by_fold`` and
``computation.task.imbalance.effective_class_weights_by_fold``
    dicts keyed by the fold id.

``case_studies/utils/strategy_analysis.py`` independently lists the first four as what a
holdout refit is allowed to change, for the same reason.

The identity cascade runs past training: a prediction identity derives from its training hash,
a backtest identity from its prediction hash, and an official population's hash from a digest
over its members. So a fold renumber moves every one of those too, and anything holding one of
them and left alone becomes a dangling reference rather than a stale label. The completeness
check at the end is therefore not a list of tables to update - a list is what lets a table added
later be missed - but a scan of every text column in the registry for a surviving reference to
a migrated identity.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import shutil
import sqlite3
import uuid
from collections.abc import Iterable, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any

import polars as pl

from case_studies.utils.artifact_digest import _PARQUET_WRITE_SETTINGS, value_digest

from .specs import (
    backtest_hash_from_parts,
    canonical_json,
    compute_hash,
    prediction_hash_from_parts,
    training_hash_from_spec,
)

# 各生成端都会写入按折编号的路径组成部分，例如 ``fold_3``、``fold_08``、``fold_3.parquet``。这里会捕获补零宽度，因为同一登记库内不同生成端使用不同宽度，比如 ``models/fold_3.joblib`` 与 ``models/<candidate>/fold_08/`` 并存。重命名时若统一宽度，仍按原格式做通配查找的读取方就会找不到文件。
_FOLD_COMPONENT = re.compile(r"^fold_(\d+)((?:\.[^.]+)*)$")

# 这些键的整数值*就是*折编号，适用于登记库写入的 JSON 文档中的任何位置。依据来自对一座登记库训练目录下每个 JSON 文件的扫描，而非仅读取生成端代码：`fold_extras.json` 使用 `fold_id`，逐折伴随文件和深度模型检查点元数据使用 `fold`。
_FOLD_VALUE_KEYS = frozenset({"fold", "fold_id"})

_SPLIT_FIELDS = ("fold", "train_start", "train_end", "val_start", "val_end")


class FoldRenumberRefusal(Exception):
    # 中文说明
    # 表示碰到迁移程序无法可靠判断、因而拒绝猜测的记录、文件或表。
    """A row, file or table the migration will not guess at."""


class IncompleteTrainingRun(FoldRenumberRefusal):
    # 中文说明
    # 已登记的训练运行，没有需要在迁移中带过去的结果。
    #
    # 它有别于拒绝迁移，因为此处并不是迁移程序无法理解登记库。若一条运行没有已登记的预测集，就没有需要保留的拟合结果。让标识留在旧编号上，下次执行该配置时便不会命中这一行，从而重新拟合；对于从未完成的运行，这正是应有行为。会报告该状态，而非静默跳过。
    """A registered training run holding no results for the migration to carry over.

    Distinguished from a refusal because it is not a defect in the migration's understanding
    of the registry: a run with no registered prediction set has nothing fitted to preserve,
    and leaving its identity on the old numbering leaves a row the next run of that
    configuration will not match and will therefore fit - which is what should happen to a
    run that never finished. It is reported rather than silently skipped.
    """


# ---------------------------------------------------------------------------
# 折编号的置换。
# ---------------------------------------------------------------------------


def _boundary(value: Any) -> datetime:
    # 中文说明
    # 解析各生成端采用的不同格式的已存窗口边界。
    """Parse a stored window boundary in any of the shapes producers write it in."""
    if isinstance(value, datetime):
        return value.replace(tzinfo=None)
    text = str(value).strip()
    if text.endswith("Z"):
        text = text[:-1]
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:  # pragma: no cover - defensive
        raise FoldRenumberRefusal(f"unparsable window boundary {value!r}") from exc
    return parsed.replace(tzinfo=None)


def _window(fold: Mapping[str, Any]) -> tuple[datetime, datetime, datetime, datetime]:
    missing = [key for key in _SPLIT_FIELDS[1:] if fold.get(key) is None]
    if missing:
        raise FoldRenumberRefusal(f"fold window is missing {missing}")
    return (
        _boundary(fold["train_start"]),
        _boundary(fold["train_end"]),
        _boundary(fold["val_start"]),
        _boundary(fold["val_end"]),
    )


def derive_fold_permutation(folds: Sequence[Mapping[str, Any]]) -> dict[int, int]:
    # 中文说明
    # 将已存折编号映射为同一窗口在 0.1.4 下的新编号。
    #
    # 根据记录本身存储的窗口推导，不读取配置文件，使每条迁移记录都有自己的依据，也不会受后来改写的配置影响。新编号取窗口在时间顺序中的位置，这正是 ``generate_cv_splits`` 返回之前断言的约定。
    #
    # 若窗口重复、已存编号集合不是 ``0..n-1``（只选择部分折的预览不能被重新排为连续编号），或按验证起点得到的顺序与按训练起点得到的顺序不同，就拒绝迁移。最后一种情况意味着这些窗口的“时间先后”没有唯一解释。
    """Map each stored fold id to the id the same window carries under 0.1.4.

    Derived from the row's own stored windows rather than from a config file, so every
    migrated row carries its own proof and the result does not depend on a config that
    has since been rewritten. The new id is the window's position in chronological order,
    which is the contract ``generate_cv_splits`` asserts before it returns.

    Refuses rather than guesses: on a duplicate window, on a stored id set that is not
    ``0..n-1`` (a preview that selected a subset of folds cannot be ranked into contiguous
    ids), and on a set whose ordering by validation start disagrees with its ordering by
    training start, which would mean "chronological" is ambiguous for these windows.
    """
    if len(folds) < 2:
        raise FoldRenumberRefusal("a permutation needs at least two folds")
    by_window: dict[tuple[datetime, ...], int] = {}
    for fold in folds:
        window = _window(fold)
        if window in by_window:
            raise FoldRenumberRefusal(f"two folds share the window {window[0].date()}..")
        by_window[window] = int(fold["fold"])
    stored = sorted(by_window.values())
    if stored != list(range(len(stored))):
        raise FoldRenumberRefusal(f"stored fold ids are not 0..n-1: {stored}")
    by_validation = sorted(by_window, key=lambda w: (w[2], w[3], w[0], w[1]))
    by_training = sorted(by_window, key=lambda w: (w[0], w[1], w[2], w[3]))
    if by_validation != by_training:
        raise FoldRenumberRefusal("window order by validation start disagrees with training start")
    return {by_window[window]: rank for rank, window in enumerate(by_validation)}


# : 这些折编号并不指代某个前向滚动折，重编号时原样保留。`case_studies/utils/conformal.py:720` 写入 ``-1``，表示“留出集，不按折划分”。若对它置换，就会把“不属于任何折”改成“属于某一折”。已存数据中允许哨兵值，例如 Parquet 中的一列或 fold_extras 条目；但若在规格的 `cv.folds` 中出现，则视为缺陷。
_NON_FOLD_SENTINELS = frozenset({-1})


def _permute(permutation: Mapping[int, int], fold: Any, *, where: str) -> int:
    if isinstance(fold, bool) or not isinstance(fold, int):
        raise FoldRenumberRefusal(f"{where}: fold id {fold!r} is not an integer")
    if fold not in permutation:
        raise FoldRenumberRefusal(f"{where}: fold id {fold} is outside the permutation")
    return permutation[fold]


def _permute_data(permutation: Mapping[int, int], fold: Any, *, where: str) -> int:
    # 中文说明
    # 置换结果旁记录的折编号，允许已声明的哨兵值原样通过。
    """Permute a fold id recorded beside a result, letting a declared sentinel through."""
    if isinstance(fold, int) and not isinstance(fold, bool) and fold in _NON_FOLD_SENTINELS:
        return fold
    return _permute(permutation, fold, where=where)


# ---------------------------------------------------------------------------
# 文档与路径。
# ---------------------------------------------------------------------------


def remap_json_document(
    node: Any,
    permutation: Mapping[int, int],
    *,
    identity_renames: Mapping[str, str] | None = None,
    where: str = "$",
) -> Any:
    # 中文说明
    # 重写登记库生成的 JSON 文档中的折编号。
    #
    # 两种形式都会重写：以 ``fold``/``fold_id`` 为键、整数编号为值，以及命名逐折文件的 ``fold_<n>`` 键。其他内容原样复制，因此以训练轮次或检查点值为键的字典不会受到影响。
    #
    # ``identity_renames`` 还会改写与已迁移标识完全相同的字符串。产物会在自己的伴随文件里记录训练哈希，例如深度模型检查点元数据中的 ``config_name``、逐折汇总中的 ``config``。如果只重命名目录，而其中的伴随文件仍指向旧标识，文件声明的位置就会与实际位置矛盾。
    #
    # 规格*不*由本函数重新映射。其按折索引的字典使用裸编号为键（``"0"``、``"1"``），一般规则无法区分它们与碰巧使用较小整数为键的其他字典。:func:`remap_training_spec` 会明确列出那些位置。
    """Rewrite the fold ids in a registry-written JSON document.

    Two shapes carry them and both are rewritten: a ``fold``/``fold_id`` key whose value is
    the integer, and a ``fold_<n>`` key naming a per-fold file. Anything else is copied
    unchanged, so a dict keyed by epoch or by checkpoint value is untouched.

    ``identity_renames`` additionally rewrites any string equal to a migrated identity.
    Artifacts record the training hash inside their own sidecars - the deep-checkpoint
    metadata's ``config_name``, the per-fold summary's ``config`` - and a renamed directory
    holding a sidecar that still names the old identity is a file that disagrees with where
    it lives.

    Specs are *not* remapped through here. Their fold-keyed dicts use the bare id as the key
    (``"0"``, ``"1"``), which no general rule can distinguish from a dict keyed by anything
    else that happens to be small integers; :func:`remap_training_spec` names those places.
    """
    renames = identity_renames or {}
    if isinstance(node, dict):
        remapped: dict[str, Any] = {}
        for key, value in node.items():
            new_key = key
            match = _FOLD_COMPONENT.match(str(key))
            if match is not None:
                new_key = _rename_fold_token(match, permutation, where=f"{where}.{key}")
            if key in _FOLD_VALUE_KEYS and isinstance(value, int) and not isinstance(value, bool):
                new_value: Any = _permute_data(permutation, value, where=f"{where}.{key}")
            else:
                new_value = remap_json_document(
                    value,
                    permutation,
                    identity_renames=renames,
                    where=f"{where}.{key}",
                )
            if new_key in remapped:
                raise FoldRenumberRefusal(f"{where}: remapped key {new_key!r} collides")
            remapped[new_key] = new_value
        return remapped
    if isinstance(node, list):
        return [
            remap_json_document(
                item, permutation, identity_renames=renames, where=f"{where}[{index}]"
            )
            for index, item in enumerate(node)
        ]
    if isinstance(node, str):
        return renames.get(node, node)
    return node


def _rename_fold_token(match: re.Match[str], permutation: Mapping[int, int], *, where: str) -> str:
    digits, suffix = match.group(1), match.group(2)
    new_id = _permute(permutation, int(digits), where=where)
    return f"fold_{new_id:0{len(digits)}d}{suffix}"


def remap_relative_path(
    relative: PurePosixPath,
    permutation: Mapping[int, int],
    identity_renames: Mapping[str, str] | None = None,
) -> PurePosixPath:
    # 中文说明
    # 重写产物路径中的每个 ``fold_<n>`` 路径段，保留折编号原有的补零宽度。
    #
    # 同一登记库内的不同生成端使用不同的补零宽度，例如 ``models/fold_3.joblib`` 与 ``models/<candidate>/fold_08/`` 并存。若重命名时统一宽度，按原有格式进行通配查找的读取方就会找不到改了格式的路径。
    """Rewrite every ``fold_<n>`` component of an artifact path, keeping its zero padding.

    Padding is preserved rather than normalized because it differs between producers inside
    one registry - ``models/fold_3.joblib`` beside ``models/<candidate>/fold_08/`` - and a
    reader that globs for one shape would stop finding the other.
    """
    renames = identity_renames or {}
    parts: list[str] = []
    for part in relative.parts:
        match = _FOLD_COMPONENT.match(part)
        if match is None:
            # 标识以两种形式进入路径。一种以单独目录名出现，例如 `predictions/<prediction_hash>/`，以及训练目录树中以训练哈希命名的候选模型目录 `models/<training_hash>/fold_08/`。另一种作为快照文件名开头的一部分，例如 `_snapshots/<date>-<name>/<prediction_hash>.conformal_widths.parquet`。若只匹配完整路径段，后一种形式的名称仍会带有已退役的标识。
            if part in renames:
                parts.append(renames[part])
                continue
            head, dot, rest = part.partition(".")
            parts.append(f"{renames[head]}{dot}{rest}" if head in renames else part)
            continue
        parts.append(_rename_fold_token(match, permutation, where=str(relative)))
    return PurePosixPath(*parts) if parts else relative


# ---------------------------------------------------------------------------
# 训练规格。
# ---------------------------------------------------------------------------


def _cv_identity(folds: Sequence[Mapping[str, Any]]) -> str:
    return value_digest(pl.DataFrame([dict(fold) for fold in folds]))


def _input_fingerprint(input_data_spec: Mapping[str, Any]) -> str:
    payload = {key: value for key, value in input_data_spec.items() if key != "fingerprint"}
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _expected_keys_digest(frame: pl.DataFrame) -> str:
    return value_digest(frame, ("symbol", "timestamp", "fold"))


def _strip_fold_bearing(spec: Mapping[str, Any]) -> dict[str, Any]:
    # 中文说明
    # 返回已移除所有受折编号影响之处的规格。
    #
    # 源与目标剩下的内容必须逐字节相同。比较剩余部分，才让“我只重写了折编号”成为可以验证、也可能失败的断言。其他任何位置有差异，都表明是另一项计算，因此拒绝迁移。
    """The specification with every place a fold id reaches removed.

    What is left has to be byte-identical between the source and the target. Comparing the
    remainder is what turns "I rewrote the fold ids" into a claim that can fail: a spec that
    differs anywhere else is a different computation and is refused, not migrated.
    """
    reduced = copy.deepcopy(dict(spec))
    computation = reduced.get("computation")
    if not isinstance(computation, dict):
        raise FoldRenumberRefusal("spec has no computation block")
    computation.pop("cv", None)
    computation.pop("expected_prediction_keys", None)
    computation.pop("input_data_spec", None)
    model = computation.get("model")
    if isinstance(model, dict):
        model.pop("effective_params_by_fold", None)
    imbalance = (computation.get("task") or {}).get("imbalance")
    if isinstance(imbalance, dict):
        imbalance.pop("effective_class_weights_by_fold", None)
    return reduced


def _remap_fold_keyed(
    mapping: Mapping[str, Any], permutation: Mapping[int, int], *, where: str
) -> dict[str, Any]:
    remapped: dict[str, Any] = {}
    for key, value in mapping.items():
        try:
            stored = int(key)
        except ValueError as exc:
            raise FoldRenumberRefusal(f"{where}: key {key!r} is not a fold id") from exc
        new_key = str(_permute(permutation, stored, where=where))
        if new_key in remapped:
            raise FoldRenumberRefusal(f"{where}: remapped key {new_key} collides")
        remapped[new_key] = copy.deepcopy(value)
    return dict(sorted(remapped.items(), key=lambda item: int(item[0])))


def remap_training_spec(
    spec: Mapping[str, Any],
    permutation: Mapping[int, int],
    *,
    eligible_keys: pl.DataFrame,
) -> dict[str, Any]:
    # 中文说明
    # 返回已按新折编号重标记的 *spec*。
    #
    # ``eligible_keys`` 是该运行按*已存*编号生成的验证预测数据框。它是必要输入：``expected_prediction_keys.digest`` 的摘要覆盖折编号列，单凭规格无法推导新摘要；同时要从这个数据框复现旧摘要，才能证明它确实就是当初计算摘要所依据的数据框。
    """Return *spec* relabeled onto the new fold numbering.

    ``eligible_keys`` is the run's validation prediction frame under the *stored* ids. It is
    required rather than optional because ``expected_prediction_keys.digest`` is taken over
    the fold column, so the new digest cannot be derived from the spec alone - and because
    reproducing the stored digest from that frame is what proves the frame is the one the
    digest was taken over.
    """
    computation = spec.get("computation")
    if not isinstance(computation, dict):
        raise FoldRenumberRefusal("spec has no computation block")

    cv = computation.get("cv")
    if not isinstance(cv, dict) or not isinstance(cv.get("folds"), list):
        raise FoldRenumberRefusal("spec has no computation.cv.folds")
    stored_identity = cv.get("identity")
    if stored_identity is not None and _cv_identity(cv["folds"]) != stored_identity:
        raise FoldRenumberRefusal("computation.cv.identity does not reproduce from its folds")

    expected = computation.get("expected_prediction_keys")
    if not isinstance(expected, dict) or "digest" not in expected:
        raise FoldRenumberRefusal("spec has no computation.expected_prediction_keys.digest")
    if _expected_keys_digest(eligible_keys) != expected["digest"]:
        raise FoldRenumberRefusal(
            "expected_prediction_keys.digest does not reproduce from the prediction frame"
        )

    input_data_spec = computation.get("input_data_spec")
    has_splits = isinstance(input_data_spec, dict) and "splits" in input_data_spec
    if has_splits:
        if _input_fingerprint(input_data_spec) != input_data_spec.get("fingerprint"):
            raise FoldRenumberRefusal("input_data_spec.fingerprint does not reproduce")

    target = copy.deepcopy(dict(spec))
    target_computation = target["computation"]

    folds = [
        {**dict(fold), "fold": _permute(permutation, int(fold["fold"]), where="computation.cv")}
        for fold in cv["folds"]
    ]
    folds.sort(key=lambda fold: fold["fold"])
    target_computation["cv"]["folds"] = folds
    if stored_identity is not None:
        target_computation["cv"]["identity"] = _cv_identity(folds)

    remapped_keys = eligible_keys.with_columns(
        pl.col("fold").replace_strict(dict(permutation), return_dtype=pl.Int64)
    )
    target_computation["expected_prediction_keys"]["digest"] = _expected_keys_digest(remapped_keys)

    if has_splits:
        splits = []
        for split in input_data_spec["splits"]:
            stored_fold = int(split["fold"])
            new_fold = _permute(permutation, stored_fold, where="input_data_spec.splits")
            # 生成端在这份副本中以字符串写入折编号。必须保留已存类型，因为指纹是根据载荷的规范化序列化表示计算的。
            splits.append(
                {
                    **dict(split),
                    "fold": str(new_fold) if isinstance(split["fold"], str) else new_fold,
                }
            )
        splits.sort(key=lambda split: int(split["fold"]))
        target_input = target_computation["input_data_spec"]
        target_input["splits"] = splits
        target_input.pop("fingerprint", None)
        target_input["fingerprint"] = _input_fingerprint(target_input)

    model = computation.get("model")
    if isinstance(model, dict) and isinstance(model.get("effective_params_by_fold"), dict):
        target_computation["model"]["effective_params_by_fold"] = _remap_fold_keyed(
            model["effective_params_by_fold"],
            permutation,
            where="computation.model.effective_params_by_fold",
        )
    imbalance = (computation.get("task") or {}).get("imbalance")
    if isinstance(imbalance, dict) and isinstance(
        imbalance.get("effective_class_weights_by_fold"), dict
    ):
        target_computation["task"]["imbalance"]["effective_class_weights_by_fold"] = (
            _remap_fold_keyed(
                imbalance["effective_class_weights_by_fold"],
                permutation,
                where="computation.task.imbalance.effective_class_weights_by_fold",
            )
        )

    if canonical_json(_strip_fold_bearing(spec)) != canonical_json(_strip_fold_bearing(target)):
        raise FoldRenumberRefusal("the relabeled spec differs outside its fold-bearing fields")
    if training_hash_from_spec(target) == training_hash_from_spec(dict(spec)):
        raise FoldRenumberRefusal("the relabeled spec has the identity it started with")
    return target


def remaining_fold_references(document: Any, permutation: Mapping[int, int]) -> list[str]:
    # 中文说明
    # 找出 *document* 中仍保存会被本次置换改动的折编号的路径。
    #
    # 在已迁移规格上用作完整性检查，弥补单靠字段清单无法提供的保障。如果将来规格加入了新的含折编号字段，这项检查会发现它，避免其悄然沿用旧编号。
    """Paths in *document* that still hold a fold id the permutation would have moved.

    Applied to a migrated spec as the completeness check the field list cannot provide: a
    fold-bearing field added to the specification later is found here rather than silently
    left on the old numbering.
    """
    moved = {stored for stored, new in permutation.items() if stored != new}
    found: list[str] = []

    def walk(node: Any, path: str) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if key in _FOLD_VALUE_KEYS and isinstance(value, int) and value in moved:
                    found.append(f"{path}.{key}")
                if _FOLD_COMPONENT.match(str(key)) is not None:
                    found.append(f"{path}.{key}")
                walk(value, f"{path}.{key}")
        elif isinstance(node, list):
            for index, item in enumerate(node):
                walk(item, f"{path}[{index}]")

    walk(document, "$")
    return found


# ---------------------------------------------------------------------------
# 训练运行下游的标识。
# ---------------------------------------------------------------------------


def remap_backtest_spec(spec: Mapping[str, Any], prediction_map: Mapping[str, str]) -> dict:
    # 中文说明
    # 重写已存策略规格在其元数据中记录的预测标识。
    #
    # ``backtest_config.metadata.prediction_hash`` 包含在参与哈希的策略规格内。因此一个预测标识发生改变的回测有两处需要更新，二者都参与新回测哈希的计算。
    """Rewrite the prediction identity a stored strategy spec records in its metadata.

    ``backtest_config.metadata.prediction_hash`` is inside the hashed strategy spec, so a
    backtest whose prediction identity moved has two places to update and both feed the new
    backtest hash.
    """
    target = copy.deepcopy(dict(spec))
    metadata = (target.get("backtest_config") or {}).get("metadata")
    if isinstance(metadata, dict) and "prediction_hash" in metadata:
        stored = str(metadata["prediction_hash"])
        if stored in prediction_map:
            metadata["prediction_hash"] = prediction_map[stored]
    return target


def remap_population_snapshot(
    snapshot: Mapping[str, Any], member_map: Mapping[str, str]
) -> tuple[dict[str, Any], str]:
    # 中文说明
    # 返回已重标记成员的快照及其新的哈希。
    """Return the snapshot with its members relabeled, and the hash it now has."""
    target = copy.deepcopy(dict(snapshot))
    members = target.get("members")
    if not isinstance(members, list):
        raise FoldRenumberRefusal("population snapshot has no member list")
    target["members"] = [member_map.get(str(member), str(member)) for member in members]
    # `supersedes` 指明本代取代哪一代，并且包含在计算哈希的快照中。若 `official_populations.supersedes_hash` 改动而该值保留原样，同一总体就对自己的传承关系给出了两种答案，存储它时使用的哈希还会依据已过期的那一种。
    superseded = target.get("supersedes")
    if isinstance(superseded, str):
        target["supersedes"] = member_map.get(superseded, superseded)
    return target, compute_hash(canonical_json(target))


def cohort_member_digest(hashes: Iterable[str]) -> str:
    # 中文说明
    # ``cohort_metrics.member_digest`` 所保存的摘要，由一组成员哈希计算。
    #
    # 这里复制了 ``case_studies.utils.uncertainty`` 中的实现，因为导入该模块会连带引入整套不确定性计算依赖，而维护登记库的路径不应依赖它们。``tests/test_fold_renumbering.py`` 会对比两个实现，保证副本不偏离原实现。
    """The digest ``cohort_metrics.member_digest`` holds, over a set of member hashes.

    Duplicated from ``case_studies.utils.uncertainty`` rather than imported: that module
    pulls in the whole uncertainty stack, and a maintenance path that has to run against a
    registry should not depend on it. ``tests/test_fold_renumbering.py`` pins the two
    against each other so the copy cannot drift.
    """
    unique = sorted({str(item) for item in hashes})
    return hashlib.sha256("\n".join(unique).encode()).hexdigest()


# ---------------------------------------------------------------------------
# 迁移计划。
# ---------------------------------------------------------------------------


@dataclass
class TrainingRemap:
    # 中文说明
    # 单次训练运行的重编号方案，以及由该运行派生的全部变更。
    """One training run's relabeling, with everything derived from it."""

    source_hash: str
    target_hash: str
    permutation: dict[int, int]
    target_spec: dict[str, Any]
    prediction_map: dict[str, str] = field(default_factory=dict)
    backtest_map: dict[str, str] = field(default_factory=dict)

    def as_json(self) -> dict[str, Any]:
        return {
            "source_hash": self.source_hash,
            "target_hash": self.target_hash,
            "permutation": {str(key): value for key, value in sorted(self.permutation.items())},
            "prediction_map": dict(sorted(self.prediction_map.items())),
            "backtest_map": dict(sorted(self.backtest_map.items())),
        }


@dataclass
class RenumberPlan:
    # 中文说明
    # 一次迁移将做哪些更改，以及哪些情形会被拒绝。
    """What a migration will do, and what it refuses to do."""

    case_study: str
    case_dir: Path
    remaps: list[TrainingRemap] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    incomplete: list[str] = field(default_factory=list)
    refusals: list[str] = field(default_factory=list)
    population_map: dict[str, str] = field(default_factory=dict)
    cohort_digests: dict[str, str] = field(default_factory=dict)
    unresolved_cohorts: list[str] = field(default_factory=list)
    coverage_renderings: dict[str, int] = field(default_factory=dict)

    @property
    def training_map(self) -> dict[str, str]:
        return {remap.source_hash: remap.target_hash for remap in self.remaps}

    @property
    def prediction_map(self) -> dict[str, str]:
        merged: dict[str, str] = {}
        for remap in self.remaps:
            merged.update(remap.prediction_map)
        return merged

    @property
    def backtest_map(self) -> dict[str, str]:
        merged: dict[str, str] = {}
        for remap in self.remaps:
            merged.update(remap.backtest_map)
        return merged

    def as_json(self) -> dict[str, Any]:
        return {
            "case_study": self.case_study,
            "case_dir": str(self.case_dir),
            "remaps": [remap.as_json() for remap in self.remaps],
            "unchanged_training": sorted(self.unchanged),
            "incomplete_training": sorted(self.incomplete),
            "refusals": list(self.refusals),
            "population_map": dict(sorted(self.population_map.items())),
            "cohort_digests": dict(sorted(self.cohort_digests.items())),
            "unresolved_cohorts": list(self.unresolved_cohorts),
        }


# ---------------------------------------------------------------------------
# 制定迁移计划。
# ---------------------------------------------------------------------------

# 定义已存训练规格允许出现折编号的位置。下方扫描会报告编号*实际*出现的每个位置。若出现集合之外的路径，表示规格新增了本模块尚不会改写的含折编号字段，于是拒绝该运行，避免迁移到仅部分完成重编号的标识。单凭字段清单不能完成此检查：清单说明要改哪些位置，扫描验证清单是否仍完整。
_KNOWN_SPEC_FOLD_PATHS = frozenset(
    {
        "$.computation.cv.folds[].fold",
        "$.computation.input_data_spec.splits[].fold",
        "$.computation.model.effective_params_by_fold",
        "$.computation.task.imbalance.effective_class_weights_by_fold",
    }
)


def spec_fold_reference_paths(spec: Mapping[str, Any], fold_ids: Sequence[int]) -> set[str]:
    # 中文说明
    # 返回 *spec* 中所有包含折编号的路径，并将列表下标归并表示。
    #
    # 识别三种形式，第三种恰是按名称搜索会漏掉的：``fold`` 或 ``fold_id`` 键、``fold_<n>`` 键，或键集合恰好等于该运行各折编号的字典。``computation.task.imbalance.effective_class_weights_by_fold`` 就是第三条规则发现的。
    """Every path in *spec* that carries a fold id, with list indices collapsed.

    Three shapes count, and the third is the one a name-based search misses: a ``fold`` or
    ``fold_id`` key, a ``fold_<n>`` key, and a dict whose key set is exactly the run's fold
    ids. ``computation.task.imbalance.effective_class_weights_by_fold`` was found by the
    third rule.
    """
    keyed = {str(fold) for fold in fold_ids}
    found: set[str] = set()

    def walk(node: Any, path: str) -> None:
        if isinstance(node, dict):
            if keyed and set(node) == keyed:
                found.add(path)
                return
            for key, value in node.items():
                if key in _FOLD_VALUE_KEYS or _FOLD_COMPONENT.match(str(key)) is not None:
                    found.add(f"{path}.{key}")
                walk(value, f"{path}.{key}")
        elif isinstance(node, list):
            for item in node:
                walk(item, f"{path}[]")

    walk(dict(spec), "$")
    return found


def _eligible_keys(run_log: Path, db: sqlite3.Connection, training_hash: str) -> pl.DataFrame:
    # 中文说明
    # 当初计算 ``expected_prediction_keys`` 时使用的 ``(symbol, timestamp, fold)`` 数据框。
    """The ``(symbol, timestamp, fold)`` frame ``expected_prediction_keys`` was taken over."""
    rows = db.execute(
        "SELECT prediction_hash FROM prediction_sets WHERE training_hash = ? AND split = ? "
        "ORDER BY prediction_hash",
        (training_hash, "validation"),
    ).fetchall()
    for (prediction_hash,) in rows:
        path = run_log / "predictions" / str(prediction_hash) / "predictions.parquet"
        if not path.is_file():
            continue
        frame = pl.read_parquet(path)
        if {"symbol", "timestamp", "fold"} <= set(frame.columns):
            return frame.select("symbol", "timestamp", "fold")
    if not rows:
        raise IncompleteTrainingRun("no prediction set is registered against it")
    raise FoldRenumberRefusal(f"{training_hash}: no validation prediction frame on disk")


def plan_fold_renumbering(case_dir: Path) -> RenumberPlan:
    # 中文说明
    # 在不写入任何数据的情况下规划整个重编号过程。
    #
    # 对所有将被改写的派生值，先在这里重算并与已存值核对。如果登记库中有无法解释的内容，结果会是拒绝原因，而不是迁移计划。
    """Work out the whole relabeling without writing anything.

    Every derived value the migration will rewrite is reproduced here first and checked
    against what is stored, so a registry this cannot explain produces refusals rather than
    a plan.
    """
    run_log = (case_dir / "run_log").resolve()
    plan = RenumberPlan(case_study=case_dir.name, case_dir=case_dir)
    db = sqlite3.connect(f"file:{run_log / 'registry.db'}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    try:
        for row in db.execute(
            "SELECT training_hash, spec_json FROM training_runs ORDER BY training_hash"
        ):
            training_hash = str(row["training_hash"])
            try:
                plan_one = _plan_training_run(run_log, db, training_hash, row["spec_json"])
            except IncompleteTrainingRun as incomplete:
                plan.incomplete.append(f"{training_hash}: {incomplete}")
                continue
            except FoldRenumberRefusal as refusal:
                plan.refusals.append(f"{training_hash}: {refusal}")
                continue
            if plan_one is None:
                plan.unchanged.append(training_hash)
            else:
                plan.remaps.append(plan_one)
        _plan_downstream(db, plan)
    finally:
        db.close()
    return plan


def _plan_training_run(
    run_log: Path, db: sqlite3.Connection, training_hash: str, spec_json: str
) -> TrainingRemap | None:
    spec = json.loads(spec_json)
    if training_hash_from_spec(copy.deepcopy(spec)) != training_hash:
        raise FoldRenumberRefusal("stored training_hash does not reproduce from its spec")
    folds = ((spec.get("computation") or {}).get("cv") or {}).get("folds")
    if not isinstance(folds, list) or not folds:
        raise FoldRenumberRefusal("no computation.cv.folds to renumber")
    fold_ids = [int(fold["fold"]) for fold in folds]
    if len(folds) == 1:
        # 留出期重拟合只有一个派生窗口，其编号不属于前向滚动的编号范围。该窗口无须更改，反而是为它编造置换才会将其改动。
        return None
    permutation = derive_fold_permutation(folds)
    if all(stored == new for stored, new in permutation.items()):
        return None
    unknown = spec_fold_reference_paths(spec, fold_ids) - _KNOWN_SPEC_FOLD_PATHS
    if unknown:
        raise FoldRenumberRefusal(f"fold ids in unhandled spec fields: {sorted(unknown)}")

    eligible = _eligible_keys(run_log, db, training_hash)
    target_spec = remap_training_spec(spec, permutation, eligible_keys=eligible)
    target_hash = training_hash_from_spec(copy.deepcopy(target_spec))
    remap = TrainingRemap(training_hash, target_hash, permutation, target_spec)

    for prediction in db.execute(
        "SELECT prediction_hash, checkpoint_kind, checkpoint_value, split "
        "FROM prediction_sets WHERE training_hash = ? ORDER BY prediction_hash",
        (training_hash,),
    ):
        stored = str(prediction["prediction_hash"])
        version = target_spec.get("identity_version")
        parts = (prediction["checkpoint_value"], prediction["split"])
        kwargs = {
            "checkpoint_kind": prediction["checkpoint_kind"],
            "identity_version": version,
        }
        if prediction_hash_from_parts(training_hash, *parts, **kwargs) != stored:
            raise FoldRenumberRefusal(f"prediction {stored} does not reproduce from its parts")
        remap.prediction_map[stored] = prediction_hash_from_parts(target_hash, *parts, **kwargs)

    for backtest in db.execute(
        "SELECT backtest_hash, prediction_hash, spec_json FROM backtest_runs "
        f"WHERE prediction_hash IN ({','.join('?' * len(remap.prediction_map))}) "
        "ORDER BY backtest_hash",
        tuple(remap.prediction_map),
    ):
        stored = str(backtest["backtest_hash"])
        strategy = json.loads(backtest["spec_json"])
        # `backtest_hash_from_parts` 自己会从策略规格读取版本。已存规格上的 `version: 2` 表示策略模式版本，不表示标识版本。若把它传入此处，就会让旧记录按从未使用过的带版本路径计算回测哈希。
        version = strategy.get("identity_version")
        if (
            backtest_hash_from_parts(
                str(backtest["prediction_hash"]), strategy, identity_version=version
            )
            != stored
        ):
            raise FoldRenumberRefusal(f"backtest {stored} does not reproduce from its parts")
        target_strategy = remap_backtest_spec(strategy, remap.prediction_map)
        remap.backtest_map[stored] = backtest_hash_from_parts(
            remap.prediction_map[str(backtest["prediction_hash"])],
            target_strategy,
            identity_version=version,
        )
    return remap


def _plan_downstream(db: sqlite3.Connection, plan: RenumberPlan) -> None:
    # 中文说明
    # 总体与分组摘要，二者均按待迁移标识的集合计算。
    """Populations and cohort digests, which are taken over sets of migrating identities."""
    prediction_map = plan.prediction_map
    backtest_map = plan.backtest_map

    populations = db.execute(
        "SELECT population_hash, member_kind, snapshot_json FROM official_populations "
        "ORDER BY created_at"
    ).fetchall()
    for population in populations:
        stored = str(population["population_hash"])
        snapshot = json.loads(population["snapshot_json"])
        if compute_hash(canonical_json(snapshot)) != stored:
            plan.refusals.append(f"population {stored}: snapshot does not reproduce its hash")
            continue
        members = prediction_map if population["member_kind"] == "prediction" else backtest_map
        # 快照指明它取代哪一代，因此若某总体的前代已经变化，应在迁移前代后再重映射该总体。各行按创建顺序读取，这也是它们连成更替链的顺序。
        chained = dict(members)
        chained.update(plan.population_map)
        _, target = remap_population_snapshot(snapshot, chained)
        if target != stored:
            plan.population_map[stored] = target

    for cohort in db.execute(
        "SELECT cohort_type, stage, label, family, leader_hash, member_digest FROM cohort_metrics "
        "WHERE member_digest IS NOT NULL"
    ):
        key = (
            f"{cohort['cohort_type']}/{cohort['stage']}/{cohort['label']}/{cohort['family']}"
            f" (leader {cohort['leader_hash']})"
        )
        members = _reproduce_cohort_members(db, cohort)
        if members is None:
            plan.unresolved_cohorts.append(key)
            continue
        plan.cohort_digests[str(cohort["member_digest"])] = cohort_member_digest(
            backtest_map.get(member, member) for member in members
        )


# 依次尝试各个分组范围，只有算出的摘要与该行存储的摘要完全一致时才接受。这里不凭“看上去合理”作判断：无法复现所存摘要的范围就不是这个分组，对应记录将进入 `unresolved_cohorts`，留给阶段 20 的单元重算。`cohort_type` 说明固定哪些维度：`family` 组固定模型族和标签，`stagelabel` 固定某一阶段的标签，`label` 只固定标签。接下来 `BacktestExplorer.best` 还应用了登记库未记录的覆盖范围和无交易回测规则。因此，若某些组的已存成员数远小于其范围内的数量，就无法仅凭登记库重建。


def _reproduce_cohort_members(db: sqlite3.Connection, cohort: sqlite3.Row) -> list[str] | None:
    scoped = db.execute(
        "SELECT b.backtest_hash AS backtest_hash, b.stage AS stage, t.family AS family "
        "FROM backtest_runs b "
        "JOIN prediction_sets p ON p.prediction_hash = b.prediction_hash "
        "JOIN training_runs t ON t.training_hash = p.training_hash "
        "WHERE t.label = ?",
        (cohort["label"],),
    ).fetchall()
    if cohort["family"] is not None:
        scoped = [row for row in scoped if row["family"] == cohort["family"]]
    if not scoped:
        return None
    candidates: list[list[str]] = [[row["backtest_hash"] for row in scoped]]
    if cohort["stage"] is not None:
        candidates.append(
            [row["backtest_hash"] for row in scoped if row["stage"] == cohort["stage"]]
        )
    for candidate in candidates:
        if candidate and cohort_member_digest(candidate) == cohort["member_digest"]:
            return candidate
    return None


# ---------------------------------------------------------------------------
# 执行迁移。
# ---------------------------------------------------------------------------

# : 列出含有会因折重编号而改变的标识的每一列，以及对应的映射。清单决定迁移更新哪些位置，但不能据此证明更新完整。完整性由 :func:`surviving_identity_references` 核对；它读取数据库模式而非这个元组。因此将来增加新表时，如果未正确处理就会使迁移失败，而不会被静默跳过。
_IDENTITY_COLUMNS: tuple[tuple[str, str, str], ...] = (
    ("training", "training_runs", "training_hash"),
    ("training", "prediction_sets", "training_hash"),
    ("training", "candidate_fold_completions", "training_hash"),
    ("training", "candidate_fold_completions", "candidate_identity"),
    ("training", "execution_attempts", "scientific_identity"),
    ("prediction", "prediction_sets", "prediction_hash"),
    ("prediction", "prediction_coverage", "prediction_hash"),
    ("prediction", "prediction_metrics", "prediction_hash"),
    ("prediction", "fold_metrics", "prediction_hash"),
    ("prediction", "backtest_runs", "prediction_hash"),
    ("prediction", "official_population_members", "member_hash"),
    ("backtest", "backtest_runs", "backtest_hash"),
    ("backtest", "backtest_metrics", "backtest_hash"),
    ("backtest", "backtest_fold_metrics", "backtest_hash"),
    ("backtest", "backtest_paired_metrics", "challenger_hash"),
    ("backtest", "backtest_paired_metrics", "benchmark_hash"),
    ("backtest", "cohort_metrics", "leader_hash"),
    ("backtest", "official_population_members", "member_hash"),
    ("population", "official_populations", "population_hash"),
    ("population", "official_populations", "supersedes_hash"),
    ("population", "official_population_members", "population_hash"),
)

# : 保存折编号的列，以及用于判断各行应采用哪种置换的标识。
_FOLD_ID_COLUMNS: tuple[tuple[str, str], ...] = (
    ("candidate_fold_completions", "training_hash"),
    ("fold_metrics", "prediction_hash"),
    ("backtest_fold_metrics", "backtest_hash"),
)

# : 在把折编号写成最终值之前，先加上该偏移量。置换是双射，逐行直接写入会与尚未移动的行冲突，例如将 0 改成 9 时原来的 9 仍存在，这些表的主键会拒绝。偏移值不可能成为合法折编号，因此中间状态有明确含义，而非仅仅“不太可能冲突”。
_FOLD_ID_OFFSET = 1_000_000

# : 恒等置换，用于所属运行并未重编号的目录树。
_IDENTITY_PERMUTATION: dict[int, int] = {fold: fold for fold in range(1024)}


def _table_columns(db: sqlite3.Connection, table: str) -> list[str]:
    return [str(row[1]) for row in db.execute(f"PRAGMA table_info({table})")]


def _tables(db: sqlite3.Connection) -> list[str]:
    return [
        str(row[0])
        for row in db.execute("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name")
    ]


# : 这些列有意记录已退役的标识。`training_identity_migrations` 的用途正是说明迁移后的结果原来使用哪个标识，因此其来源列引用旧标识是正常行为。它的 `target_training_hash` 则有意不列为例外：若某行的*目标*是已退役标识，意味着之前的迁移结果再次迁移时没有把自己的来源记录同步带过去。这是真正的缺陷，应使检查失败。
_RETIRED_IDENTITY_IS_EXPECTED: frozenset[tuple[str, str]] = frozenset(
    {
        ("training_identity_migrations", "source_training_hash"),
        ("training_identity_migrations", "prediction_map_json"),
        ("training_identity_migrations", "proof_json"),
    }
)


def surviving_identity_references(
    db: sqlite3.Connection, retired: Iterable[str]
) -> list[tuple[str, str, str]]:
    # 中文说明
    # 找出所有仍指向本次迁移已退役标识的 ``(table, column, value)``。
    #
    # 这里读取数据库模式，因此本模块写好之后才引入的表也会被检查。它能使只完成了一部分的迁移失败：若有某行的键仍指向退役标识，就出现了悬空引用。只查询那些*已完成*迁移的表，无从发现这种情况。
    """Every ``(table, column, value)`` still naming an identity the migration retired.

    Reads the schema rather than a written-down column list, so a table introduced after this
    module was written is covered. This is the check that makes a partial migration fail: a
    row left keyed to a retired identity is a dangling reference, not a stale label, and no
    single query over the tables that *were* migrated would reveal it.
    """
    retired_set = {str(value) for value in retired}
    if not retired_set:
        return []
    found: list[tuple[str, str, str]] = []
    for table in _tables(db):
        for column in _table_columns(db, table):
            if (table, column) in _RETIRED_IDENTITY_IS_EXPECTED:
                continue
            for (value,) in db.execute(
                f'SELECT "{column}" FROM "{table}" WHERE "{column}" IS NOT NULL'
            ):
                if not isinstance(value, str):
                    continue
                if value in retired_set:
                    found.append((table, column, value))
                    continue
                hits = {token for token in re.findall(r"[0-9a-f]{12}", value)} & retired_set
                for hit in sorted(hits):
                    found.append((table, column, hit))
    return found


def _remap_parquet(source: Path, target: Path, permutation: Mapping[int, int]) -> bool:
    # 中文说明
    # 将 *source* 重写到 *target* 并重标其折编号列；若无该列则返回 False。
    """Rewrite *source* into *target* with its fold column relabeled; False if it has none."""
    columns = set(pl.read_parquet_schema(source))
    fold_column = next((name for name in ("fold", "fold_id") if name in columns), None)
    if fold_column is None:
        return False
    frame = pl.read_parquet(source)
    dtype = frame.schema[fold_column]
    stored = frame.get_column(fold_column).drop_nulls().cast(pl.Int64).unique().to_list()
    unknown = sorted(set(stored) - set(permutation) - _NON_FOLD_SENTINELS)
    if unknown:
        raise FoldRenumberRefusal(f"{source}: fold ids {unknown} are outside the permutation")
    mapping = {**{sentinel: sentinel for sentinel in _NON_FOLD_SENTINELS}, **dict(permutation)}
    frame = frame.with_columns(
        # `default=None` 会将空的折编号原样保留为 null，避免因此失败。任何未被置换覆盖的实际值都会在上方遭拒，故不可能有其他值走到默认分支被悄然清空。
        pl.col(fold_column).cast(pl.Int64).replace_strict(mapping, default=None).cast(dtype)
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(target, **_PARQUET_WRITE_SETTINGS)
    return True


def _copy_artifact_tree(
    source_dir: Path,
    target_dir: Path,
    permutation: Mapping[int, int],
    *,
    spec_override: Mapping[str, Any] | None = None,
    identity_renames: Mapping[str, str] | None = None,
) -> None:
    # 中文说明
    # 按新折编号将 *source_dir* 的目录树落实到 *target_dir*。
    #
    # 内容不变的文件采用硬链接，因此新路径下的拟合产物与先前是同一个文件，共用同一 inode，不是一个碰巧比较相等的副本。只有明确包含折编号的文档才会重写。
    """Materialize *source_dir* at *target_dir* under the new fold numbering.

    A file whose content does not change is hard-linked rather than copied, so the fitted
    artifact at the new path is the same file it was before - the same inode, not a duplicate
    that happens to compare equal. Only the documents that name a fold are rewritten.
    """
    renames = identity_renames or {}
    moves_nothing = (
        spec_override is None
        and not renames
        and all(stored == new for stored, new in permutation.items())
    )
    for source in sorted(source_dir.rglob("*")):
        if moves_nothing and source.is_file():
            target = target_dir / source.relative_to(source_dir)
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(source, target)
            continue
        if source.is_dir():
            continue
        relative = PurePosixPath(source.relative_to(source_dir).as_posix())
        target = target_dir / remap_relative_path(relative, permutation, renames)
        target.parent.mkdir(parents=True, exist_ok=True)
        if spec_override is not None and relative.as_posix() == "spec.json":
            target.write_text(json.dumps(spec_override, indent=2, sort_keys=True) + "\n")
            continue
        _write_migrated_file(source, target, permutation, renames)


def _under(run_log: Path, stored: str) -> Path:
    # 中文说明
    # 解析登记库记录的相对案例根目录路径。
    #
    # 记录的形式为 ``run_log/training/...``。迁移时需要相对于暂存目录的文件树解析，而非旁边正在使用的 ``run_log``。
    """Resolve a registry-recorded path, which is relative to the case study root.

    Recorded as ``run_log/training/...``, and during a migration the tree it has to resolve
    against is the staging directory rather than the live ``run_log`` beside it.
    """
    relative = PurePosixPath(stored)
    if relative.parts and relative.parts[0] == "run_log":
        return run_log.joinpath(*relative.parts[1:])
    return run_log.parent / relative


def _identity_owners(plan: RenumberPlan) -> dict[str, tuple[str, dict[int, int]]]:
    # 中文说明
    # 列出所有待迁移标识，并给出各自的新标识和使它移动的置换。
    """Every migrating identity, with the new one and the permutation that moved it."""
    owners: dict[str, tuple[str, dict[int, int]]] = {}
    for remap in plan.remaps:
        owners[remap.source_hash] = (remap.target_hash, remap.permutation)
        for stored, new in remap.prediction_map.items():
            owners[stored] = (new, remap.permutation)
        for stored, new in remap.backtest_map.items():
            owners[stored] = (new, remap.permutation)
    return owners


def _permutation_for_path(
    relative: PurePosixPath, owners: Mapping[str, tuple[str, dict[int, int]]]
) -> dict[int, int]:
    # 中文说明
    # 返回路径所指运行标识对应的置换；若未指向特定标识，返回恒等映射。
    #
    # 位于三类标识目录树以外的文件，会把所属运行的哈希写入路径，因此可由路径识别应应用于其内容的置换，无须逐层传递。
    """The permutation belonging to whichever identity names this path, else the identity map.

    A file outside the three identity trees says which run it belongs to by carrying that
    run's hash in its path, so the permutation to apply to its contents is read from the path
    rather than passed down.
    """
    for part in relative.parts:
        owner = owners.get(part) or owners.get(part.partition(".")[0])
        if owner is not None:
            return owner[1]
    return _IDENTITY_PERMUTATION


def _write_migrated_file(
    source: Path,
    target: Path,
    permutation: Mapping[int, int],
    renames: Mapping[str, str],
) -> None:
    # 中文说明
    # 在新路径生成单个文件；仅当它提及折或运行时改写其内容。
    """Materialize one file at its new path, rewriting it only if it names a fold or a run."""
    if source.suffix == ".parquet" and _remap_parquet(source, target, permutation):
        return
    if source.suffix == ".json":
        try:
            document = json.loads(source.read_text())
        except (json.JSONDecodeError, UnicodeDecodeError):
            document = None
        if document is not None:
            remapped = remap_json_document(document, permutation, identity_renames=renames)
            if remapped != document:
                target.write_text(json.dumps(remapped, indent=1) + "\n")
                return
    os.link(source, target)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _rename_identities(db: sqlite3.Connection, kind: str, mapping: Mapping[str, str]) -> None:
    # 中文说明
    # 改写某类标识的所有存储位置，避免产生临时冲突。
    #
    # 通过一个保留前缀分两轮写入。对标识进行置换时，一个既有值的新位置可能仍被另一个未改写的值占据；若一轮完成更新，要么触发主键冲突，要么更糟，同一行被重写两次。
    """Rewrite one kind of identity everywhere it is stored, without a transient collision.

    Written in two passes through a reserved prefix. A permutation of identities can map one
    stored value onto another that has not been rewritten yet, and a single-pass update would
    either collide on a primary key or, worse, rewrite the same row twice.
    """
    if not mapping:
        return
    db.execute("DROP TABLE IF EXISTS temp._identity_map")
    db.execute("CREATE TEMP TABLE _identity_map (old TEXT PRIMARY KEY, new TEXT NOT NULL)")
    db.executemany(
        "INSERT INTO temp._identity_map (old, new) VALUES (?, ?)", sorted(mapping.items())
    )
    for column_kind, table, column in _IDENTITY_COLUMNS:
        if column_kind != kind or table not in _tables(db):
            continue
        db.execute(
            f'UPDATE "{table}" SET "{column}" = '
            f"(SELECT 'migrating:' || m.new FROM temp._identity_map m WHERE m.old = \"{column}\") "
            f'WHERE "{column}" IN (SELECT old FROM temp._identity_map)'
        )
        db.execute(
            f'UPDATE "{table}" SET "{column}" = substr("{column}", 11) '
            f"WHERE \"{column}\" LIKE 'migrating:%'"
        )
    db.execute("DROP TABLE temp._identity_map")


def _renumber_fold_ids(db: sqlite3.Connection, plan: RenumberPlan) -> None:
    # 中文说明
    # 根据生成对应记录的运行所用的置换，重标每个已存的 ``fold_id``。
    """Relabel every stored ``fold_id``, in the permutation of the run that produced it."""
    permutation_by_training = {remap.source_hash: remap.permutation for remap in plan.remaps}
    prediction_owner = {
        prediction: remap.source_hash
        for remap in plan.remaps
        for prediction in remap.prediction_map
    }
    backtest_owner = {
        backtest: remap.source_hash for remap in plan.remaps for backtest in remap.backtest_map
    }
    owners = {
        "candidate_fold_completions": permutation_by_training.keys().__contains__,
        "fold_metrics": prediction_owner.__contains__,
        "backtest_fold_metrics": backtest_owner.__contains__,
    }
    resolve = {
        "candidate_fold_completions": lambda key: key,
        "fold_metrics": prediction_owner.get,
        "backtest_fold_metrics": backtest_owner.get,
    }
    for table, key_column in _FOLD_ID_COLUMNS:
        if table not in _tables(db):
            continue
        updates: list[tuple[int, int]] = []
        for rowid, key, fold_id in db.execute(
            f'SELECT rowid, "{key_column}", fold_id FROM "{table}"'
        ):
            if not owners[table](str(key)):
                continue
            permutation = permutation_by_training[resolve[table](str(key))]
            moved = _permute_data(permutation, int(fold_id), where=table)
            # 映射到自身的折编号保持不动，不经过偏移。这包括已声明的哨兵值或置换的不动点。偏移量会无条件加上，但只会从大于或等于该偏移量的值中减去，因此负数哨兵若经此过程，最后会停留在偏移后的值。
            if moved != int(fold_id):
                updates.append((moved, int(rowid)))
        if not updates:
            continue
        db.executemany(
            f'UPDATE "{table}" SET fold_id = ? + {_FOLD_ID_OFFSET} WHERE rowid = ?', updates
        )
        db.execute(
            f'UPDATE "{table}" SET fold_id = fold_id - {_FOLD_ID_OFFSET} '
            f"WHERE fold_id >= {_FOLD_ID_OFFSET}"
        )


def _rewrite_documents(db: sqlite3.Connection, plan: RenumberPlan, run_log: Path) -> None:
    # 中文说明
    # 重写已存 JSON，以及包含折编号或运行标识的产物路径。
    """Rewrite the stored JSON and the artifact paths that name a fold or an identity."""
    training_map = plan.training_map
    prediction_map = plan.prediction_map
    permutation_by_target = {remap.target_hash: remap.permutation for remap in plan.remaps}

    db.executemany(
        "UPDATE training_runs SET spec_json = ? WHERE training_hash = ?",
        [(canonical_json(remap.target_spec), remap.target_hash) for remap in plan.remaps],
    )

    backtest_updates = []
    for backtest_hash, spec_json in db.execute(
        "SELECT backtest_hash, spec_json FROM backtest_runs"
    ):
        remapped = remap_backtest_spec(json.loads(spec_json), prediction_map)
        rewritten = json.dumps(remapped, sort_keys=True, separators=(",", ":"))
        if rewritten != spec_json:
            backtest_updates.append((rewritten, str(backtest_hash)))
    db.executemany(
        "UPDATE backtest_runs SET spec_json = ? WHERE backtest_hash = ?", backtest_updates
    )

    population_updates = []
    for population_hash, member_kind, snapshot_json in db.execute(
        "SELECT population_hash, member_kind, snapshot_json FROM official_populations"
    ):
        members = prediction_map if member_kind == "prediction" else plan.backtest_map
        chained = dict(members)
        chained.update(plan.population_map)
        snapshot, _ = remap_population_snapshot(json.loads(snapshot_json), chained)
        population_updates.append((canonical_json(snapshot), str(population_hash)))
    db.executemany(
        "UPDATE official_populations SET snapshot_json = ? WHERE population_hash = ?",
        population_updates,
    )

    completion_updates = []
    source_by_target = {remap.target_hash: remap.source_hash for remap in plan.remaps}
    for rowid, training_hash, fitted, shard, settings_json in db.execute(
        "SELECT rowid, training_hash, fitted_state_path, prediction_shard_path, "
        "resolved_settings_json FROM candidate_fold_completions"
    ):
        target_hash = str(training_hash)
        permutation = permutation_by_target.get(target_hash)
        if permutation is None:
            continue
        source_hash = source_by_target[target_hash]
        renames = {source_hash: target_hash}
        fitted_path = str(remap_relative_path(PurePosixPath(str(fitted)), permutation, renames))
        shard_path = str(remap_relative_path(PurePosixPath(str(shard)), permutation, renames))
        settings = remap_json_document(
            json.loads(settings_json), permutation, identity_renames=renames
        )
        if isinstance(settings, dict) and "training_hash" in settings:
            settings["training_hash"] = training_map.get(
                str(settings["training_hash"]), target_hash
            )
        completion_updates.append(
            (
                fitted_path,
                _sha256_file(_under(run_log, fitted_path)),
                shard_path,
                _sha256_file(_under(run_log, shard_path)),
                canonical_json(settings),
                int(rowid),
            )
        )
    db.executemany(
        "UPDATE candidate_fold_completions SET fitted_state_path = ?, fitted_state_digest = ?, "
        "prediction_shard_path = ?, prediction_shard_digest = ?, resolved_settings_json = ? "
        "WHERE rowid = ?",
        completion_updates,
    )

    db.executemany(
        "UPDATE cohort_metrics SET member_digest = ? WHERE member_digest = ?",
        [(new, old) for old, new in plan.cohort_digests.items()],
    )


def _record_migrations(db: sqlite3.Connection, plan: RenumberPlan) -> None:
    # 中文说明
    # 把审计轨迹存放在对应记录旁边，使用登记库已有的专用表。
    """Leave the audit trail beside the rows, in the table the registry already has for it."""
    if "training_identity_migrations" not in _tables(db):
        return
    from .store import _utc_now

    db.executemany(
        "INSERT OR REPLACE INTO training_identity_migrations (target_training_hash, "
        "source_training_hash, target_spec_json, prediction_map_json, proof_json, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        [
            (
                remap.target_hash,
                remap.source_hash,
                canonical_json(remap.target_spec),
                canonical_json(remap.prediction_map),
                canonical_json(
                    {
                        "migrated_fields": ["computation.cv.folds"],
                        "migration": "fold-renumbering",
                        "permutation": {
                            str(key): value for key, value in sorted(remap.permutation.items())
                        },
                        "backtest_map": dict(sorted(remap.backtest_map.items())),
                    }
                ),
                _utc_now(),
            )
            for remap in plan.remaps
        ],
    )


def _foreign_key_violations(db: sqlite3.Connection) -> dict[str, int]:
    # 中文说明
    # 按 ``"child -> parent"`` 给出各组悬空引用，与 ``PRAGMA foreign_key_check`` 的检查结果一致。
    """Dangling references per ``"child -> parent"``, as ``PRAGMA foreign_key_check`` sees them."""
    counted: dict[str, int] = {}
    for row in db.execute("PRAGMA foreign_key_check"):
        key = f"{row[0]} -> {row[2]}"
        counted[key] = counted.get(key, 0) + 1
    return counted


def _table_counts(db: sqlite3.Connection) -> dict[str, int]:
    return {
        table: int(db.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0])
        for table in _tables(db)
    }


def _build_staging_tree(run_log: Path, staging: Path, plan: RenumberPlan) -> None:
    staging.mkdir(parents=True)
    moved = {"training", "predictions", "backtest"}
    owner = _identity_owners(plan)
    renames = {stored: new for stored, (new, _) in owner.items()}
    for entry in sorted(run_log.iterdir()):
        if entry.name in moved:
            continue
        # 实际数据库旁的备份是登记库先前状态的快照，所以应随被替换的旧目录树一同保留。若移入新树，会被误解为可以按新编号恢复的状态。
        if entry.name.startswith("registry.db"):
            continue
        if entry.is_file():
            os.link(entry, staging / entry.name)
            continue
        # `run_log` 中的其他内容也按标识目录树的方式逐项迁移。`_snapshots` 为每份预测保存一个保形区间宽度文件，名称取自预测哈希，且包含 `fold_id` 列。若整体原样硬链接，文件名仍含已退役标识，数据中也会残留旧编号。
        for source in sorted(entry.rglob("*")):
            if not source.is_file():
                continue
            relative = PurePosixPath(source.relative_to(run_log).as_posix())
            permutation = _permutation_for_path(relative, owner)
            target = staging / remap_relative_path(relative, permutation, renames)
            target.parent.mkdir(parents=True, exist_ok=True)
            _write_migrated_file(source, target, permutation, renames)
    # 使用 SQLite 而非直接复制文件系统中的文件，取得登记库的一致副本。实际数据库旁有预写日志，只复制主文件可能遗漏最近的提交。
    with (
        closing(sqlite3.connect(run_log / "registry.db")) as source_db,
        closing(sqlite3.connect(staging / "registry.db")) as target_db,
    ):
        source_db.backup(target_db)

    training_map = plan.training_map
    prediction_map = plan.prediction_map
    backtest_map = plan.backtest_map
    permutation_by_source = {remap.source_hash: remap.permutation for remap in plan.remaps}
    spec_by_source = {remap.source_hash: remap.target_spec for remap in plan.remaps}

    for kind, mapping in (
        ("training", training_map),
        ("predictions", prediction_map),
        ("backtest", backtest_map),
    ):
        source_root = run_log / kind
        if not source_root.is_dir():
            continue
        (staging / kind).mkdir(parents=True, exist_ok=True)
        for source_dir in sorted(source_root.iterdir()):
            if not source_dir.is_dir():
                continue
            stored = source_dir.name
            target_dir = staging / kind / mapping.get(stored, stored)
            renames: dict[str, str] = {}
            if kind == "training":
                permutation = permutation_by_source.get(stored, _IDENTITY_PERMUTATION)
                override = spec_by_source.get(stored)
                if stored in training_map:
                    renames = {stored: training_map[stored]}
            elif kind == "predictions":
                owner = next(
                    (remap.source_hash for remap in plan.remaps if stored in remap.prediction_map),
                    None,
                )
                permutation = permutation_by_source.get(owner or "", _IDENTITY_PERMUTATION)
                override = None
            else:
                # 回测的 `spec.json` 中带有 `backtest_config.metadata.prediction_hash`，它既属于参与哈希的策略，又要与记录行核对。若原样复制目录树，对于回测究竟使用了哪份预测，文件与登记库就会说法不一。
                permutation = _IDENTITY_PERMUTATION
                override = None
                renames = dict(prediction_map)
            _copy_artifact_tree(
                source_dir,
                target_dir,
                permutation,
                spec_override=override,
                identity_renames=renames,
            )


def _prediction_key_frame(frame: pl.DataFrame, *, legacy: bool) -> pl.DataFrame:
    # 中文说明
    # 以最初计算摘要使用的表示方式，输出预测数据框的键列。
    #
    # `completeness._canonical_key_column` 会在输出前将时间键标准化为微秒精度 UTC，否则代表同一时刻的 `Date` 和 `Datetime("ms")` 会生成不同字符串，始终无法联接。此规范化引入前的已登记记录使用直接转成字符串的结果计算摘要。若迁移时一律用当下格式重算，就会在重编号的同时悄然改变表示方式，“摘要改变”便有两个原因。这里提供两种表示，先辨明哪一种能复现旧摘要，再用同一种计算新摘要。
    """The key columns of a prediction frame, rendered the way its digest was taken.

    `completeness._canonical_key_column` normalizes a temporal key to microsecond UTC before
    rendering it, because a `Date` and a `Datetime("ms")` of the same instant otherwise render
    differently and never join. Rows registered before that normalization carry digests taken
    over a plain string cast, so a migration that recomputed them under today's rendering would
    quietly re-render as well as relabel, and its "the digest moved" would mean two things at
    once. Both renderings are offered here and the one that reproduces the stored digest is the
    one the new digest is computed under.
    """
    from .completeness import _prediction_key_columns

    if "fold" in frame.columns and "fold_id" not in frame.columns:
        frame = frame.rename({"fold": "fold_id"})
    columns = _prediction_key_columns(frame)
    rendered = []
    for name in columns:
        dtype = frame.schema[name]
        if name == "fold_id":
            rendered.append(pl.col(name).cast(pl.Int64))
        elif not legacy and (dtype == pl.Date or isinstance(dtype, pl.Datetime)):
            rendered.append(pl.col(name).cast(pl.Datetime("us")).cast(pl.String).alias(name))
        else:
            rendered.append(pl.col(name).cast(pl.String))
    return frame.select(*rendered)


def _rewrite_prediction_coverage(
    db: sqlite3.Connection, plan: RenumberPlan, staging: Path, original: Path
) -> dict[str, int]:
    # 中文说明
    # 重算描述已改写预测数据框的覆盖证据。
    #
    # `prediction_coverage` 保存预测产物本身的摘要以及键列的摘要，而键列包含折编号。给数据框重编号会令三项摘要都改变，且 `PredictionResult.completeness` 会把实际产物与它记录的摘要比较。因此若只迁移标识而保留旧证据，每个已迁移预测都会被报告为不完整，而锁定回测恰会读取这一状态。
    #
    # 改写前先从当初用于写入该行的数据框复现该行。产物摘要须完全一致；键摘要要用两种表示中当初实际采用的那一种。若某行状态不是 `complete`，或任何一种表示都无法使它复现，就拒绝，不直接重算覆盖。
    """Recompute the coverage evidence that describes a rewritten prediction frame.

    `prediction_coverage` holds a digest of the prediction artifact and digests of its key
    columns, and the key columns include the fold id. Relabeling the frame moves all three,
    and `PredictionResult.completeness` compares the artifact against its recorded digest -
    so a migration that moved the identity and left the evidence would leave every migrated
    prediction reporting incomplete, which is what a locked backtest reads.

    Each row is reproduced from the frame it was written over before it is rewritten: the
    artifact digest exactly, and the key digests under whichever of the two renderings
    produced them. A row that is not `complete`, or that reproduces under neither, is refused
    rather than recomputed.
    """
    db.row_factory = sqlite3.Row
    updates: list[tuple[str, str, str | None, str]] = []
    renderings: dict[str, int] = {"current": 0, "legacy": 0}
    for stored, migrated in sorted(plan.prediction_map.items()):
        row = db.execute(
            "SELECT * FROM prediction_coverage WHERE prediction_hash = ?", (migrated,)
        ).fetchone()
        if row is None:
            continue
        if row["status"] != "complete":
            raise FoldRenumberRefusal(
                f"prediction {stored} has {row['status']!r} coverage; its expected keys "
                "cannot be reconstructed from the artifact"
            )
        if row["expected_key_digest"] != row["actual_key_digest"]:
            raise FoldRenumberRefusal(
                f"prediction {stored} records different expected and actual key digests "
                "under a complete coverage row"
            )
        before = pl.read_parquet(original / "predictions" / stored / "predictions.parquet")
        after = pl.read_parquet(staging / "predictions" / migrated / "predictions.parquet")
        recorded = row["artifact_digest"]
        if recorded is not None and value_digest(before) != recorded:
            raise FoldRenumberRefusal(
                f"prediction {stored} does not match its recorded artifact digest"
            )
        rendered = None
        for legacy in (False, True):
            keys = _prediction_key_frame(before, legacy=legacy)
            if value_digest(keys, tuple(keys.columns)) == row["expected_key_digest"]:
                rendered = legacy
                break
        if rendered is None:
            raise FoldRenumberRefusal(f"prediction {stored} coverage digests do not reproduce")
        renderings["legacy" if rendered else "current"] += 1
        keys = _prediction_key_frame(after, legacy=rendered)
        digest = value_digest(keys, tuple(keys.columns))
        updates.append(
            (digest, digest, value_digest(after) if recorded is not None else None, migrated)
        )
    db.executemany(
        "UPDATE prediction_coverage SET expected_key_digest = ?, actual_key_digest = ?, "
        "artifact_digest = ? WHERE prediction_hash = ?",
        updates,
    )
    return renderings


def _rewrite_staged_registry(staging: Path, original: Path, plan: RenumberPlan) -> None:
    with closing(sqlite3.connect(staging / "registry.db")) as db:
        db.execute("PRAGMA foreign_keys = OFF")
        db.execute("BEGIN IMMEDIATE")
        try:
            _renumber_fold_ids(db, plan)
            _rename_identities(db, "training", plan.training_map)
            _rename_identities(db, "prediction", plan.prediction_map)
            _rename_identities(db, "backtest", plan.backtest_map)
            _rename_identities(db, "population", plan.population_map)
            _rewrite_documents(db, plan, staging)
            plan.coverage_renderings = _rewrite_prediction_coverage(db, plan, staging, original)
            _record_migrations(db, plan)
            db.commit()
        except Exception:
            db.rollback()
            raise


def verify_fold_renumbering(staging: Path, retired: Path, plan: RenumberPlan) -> dict[str, Any]:
    # 中文说明
    # 将迁移后的目录树与它所替换的旧树核对，发现任何不一致就拒绝迁移。
    #
    # 仅凭新树中的记录相互吻合，还不足以通过核验。要根据新规格重新计算新标识，确认已退役的标识都已消失，并核实拟合产物仍是原来的文件。最后一项要检查 inode 是否相同，只检查文件是否存在并不够。之所以需要这项检查，是因为训练运行会直接使用磁盘上的产物进行拟合，不会核验其标识（问题 #987）。如果某一折的拟合状态被悄然替换成另一折拟合状态的副本，下游流程就无从察觉。
    """Check the migrated tree against the one it replaces, and refuse on any disagreement.

    Reproduction rather than self-agreement: the new identities are recomputed from the new
    specifications, the retired ones are required to be gone, and the fitted artifacts are
    checked to be the same files - the same inode - rather than merely present. That last
    check exists because a training run fits on whatever artifact is on disk without
    verifying its identity (issue #987), so nothing downstream would notice a fitted state
    that had been silently replaced by a copy of the wrong fold's.
    """
    report: dict[str, Any] = {}
    # 本迁移要处理的登记库原先已有孤立记录：`us_firm_characteristics` 有六条，是删除过时留出结果时遗留的。要求孤立数为零，会让正确的迁移因并非它造成的缺陷遭拒。真正的要求是不得增加孤立记录，因此按（表，父表）比较数量。
    with closing(sqlite3.connect(retired / "registry.db")) as before_db:
        baseline = _foreign_key_violations(before_db)
    with closing(sqlite3.connect(staging / "registry.db")) as db:
        db.row_factory = sqlite3.Row
        after = _foreign_key_violations(db)
        introduced = {
            key: (baseline.get(key, 0), count)
            for key, count in after.items()
            if count > baseline.get(key, 0)
        }
        if introduced:
            raise FoldRenumberRefusal(f"migration introduced dangling references: {introduced}")
        report["foreign_key_violations"] = dict(sorted(after.items()))
        report["foreign_key_violations_before"] = dict(sorted(baseline.items()))
        moved = (plan.training_map, plan.prediction_map, plan.backtest_map, plan.population_map)
        retired_identities = {stored for mapping in moved for stored in mapping} - {
            new for mapping in moved for new in mapping.values()
        }
        surviving = surviving_identity_references(db, retired_identities)
        if surviving:
            raise FoldRenumberRefusal(f"retired identities still referenced: {surviving[:5]}")
        for remap in plan.remaps:
            row = db.execute(
                "SELECT spec_json FROM training_runs WHERE training_hash = ?",
                (remap.target_hash,),
            ).fetchone()
            if row is None:
                raise FoldRenumberRefusal(f"migrated training {remap.target_hash} is absent")
            if training_hash_from_spec(json.loads(row["spec_json"])) != remap.target_hash:
                raise FoldRenumberRefusal(
                    f"migrated training {remap.target_hash} does not reproduce its own hash"
                )
        for unchanged in plan.unchanged:
            if (
                db.execute(
                    "SELECT 1 FROM training_runs WHERE training_hash = ?", (unchanged,)
                ).fetchone()
                is None
            ):
                raise FoldRenumberRefusal(f"unmigrated training {unchanged} disappeared")
        report["table_counts"] = _table_counts(db)

    with closing(sqlite3.connect(retired / "registry.db")) as before_db:
        report["table_counts_before"] = _table_counts(before_db)

    # 每张表都应保留先前的内容。重编号只移动标识，不增删结果。唯一会增长的是审计表，每迁移一次运行会多一行。
    differing = {
        table: (report["table_counts_before"].get(table), count)
        for table, count in report["table_counts"].items()
        if table != "training_identity_migrations"
        and report["table_counts_before"].get(table) != count
    }
    if differing:
        raise FoldRenumberRefusal(f"row counts moved during migration: {differing}")

    same_file = 0
    for remap in plan.remaps:
        source_dir = retired / "training" / remap.source_hash
        target_dir = staging / "training" / remap.target_hash
        if not target_dir.is_dir():
            raise FoldRenumberRefusal(f"migrated training tree {remap.target_hash} is absent")
        for source in sorted(source_dir.rglob("*")):
            if not source.is_file() or source.suffix in {".json", ".parquet"}:
                continue
            relative = PurePosixPath(source.relative_to(source_dir).as_posix())
            target = target_dir / remap_relative_path(
                relative, remap.permutation, {remap.source_hash: remap.target_hash}
            )
            if not target.is_file():
                raise FoldRenumberRefusal(f"fitted artifact {relative} is absent after migration")
            if target.stat().st_ino != source.stat().st_ino:
                raise FoldRenumberRefusal(
                    f"fitted artifact {relative} is a copy, not the file it was"
                )
            same_file += 1
    report["fitted_artifacts_unmoved"] = same_file

    # 扫描数据库看不到文件名。`_snapshots` 以所属预测哈希命名文件，若整体原样复制，即使所有表都通过检查，路径中仍可能留下退役标识。本检查用于发现这种情况。
    stale_paths = [
        str(path.relative_to(staging))
        for path in staging.rglob("*")
        if _path_names_a_retired_identity(path.relative_to(staging), retired_identities)
    ]
    if stale_paths:
        raise FoldRenumberRefusal(f"retired identities still in artifact paths: {stale_paths[:5]}")
    report["artifact_paths_checked"] = True
    return report


def _path_names_a_retired_identity(relative: Path, retired: Iterable[str]) -> bool:
    retired_set = set(retired)
    for part in relative.parts:
        if part in retired_set or part.partition(".")[0] in retired_set:
            return True
    return False


def apply_fold_renumbering(case_dir: Path, plan: RenumberPlan) -> dict[str, Any]:
    # 中文说明
    # 就地给登记库重编号；未能完成则维持原状。
    #
    # 在旧树旁构建并核验新树，两者在此之前均不被替换。因此直至交换前发生任何失败，都不会改变登记库。交换本身通过同一目录下的两次重命名完成，被替换的树会保留。函数返回时，恢复登记库需要的所有内容仍在磁盘上。
    """Relabel a registry in place, or leave it exactly as it was.

    The new tree is built beside the old one and verified before either is touched, so a
    failure at any point up to the swap leaves the registry unchanged. The swap itself is two
    renames within one directory, and the tree it replaces is kept rather than deleted:
    everything needed to put the registry back is still on disk when this returns.
    """
    if plan.refusals:
        raise FoldRenumberRefusal(f"plan holds {len(plan.refusals)} refusals; nothing applied")
    if not plan.remaps:
        raise FoldRenumberRefusal("plan renumbers nothing")
    # 工作树内的案例目录通过 `run_log` 符号链接，访问标准产物库中的登记库。若替换符号链接，会使迁移后的树出现在工作树内，而标准产物库没有变动。因此应在数据实际所在位置完成交换，只让符号链接继续指向该位置。
    run_log = (case_dir / "run_log").resolve()
    store_dir = run_log.parent
    retired = store_dir / "run_log.pre-fold-renumber"
    if retired.exists():
        raise FoldRenumberRefusal(f"{retired} exists; an earlier migration was not cleaned up")
    staging = store_dir / f".run_log.migrating.{uuid.uuid4().hex}"
    try:
        _build_staging_tree(run_log, staging, plan)
        _rewrite_staged_registry(staging, run_log, plan)
        report = verify_fold_renumbering(staging, run_log, plan)
        os.replace(run_log, retired)
        try:
            os.replace(staging, run_log)
        except Exception:
            os.replace(retired, run_log)
            raise
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    report["retired_tree"] = str(retired)
    return report
