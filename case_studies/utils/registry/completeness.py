# 中文说明
# 注册表完整性检查与已有结果的跳过逻辑。
#
# 为所有模型族（linear、gbm、tabular_dl、deep_learning、
# latent_factors、causal_dml）提供统一入口，用于判断是否应按某项配置训练，
# 也用于判断是否应执行回测。
#
# 使用约定
# --------
# 每个训练笔记本都应在训练前检查每项配置：
#
#     spec = build_training_spec(...)
#     status = training_run_status(CASE_STUDY_ID, spec)
#     if status.complete and not FORCE_RETRAIN:
#         print(f"  {cfg['config_name']}: 跳过 — {status.summary()}")
#         continue
#     if status.partial:
#         print(f"  {cfg['config_name']}: 重新训练 — {status.summary()}")
#     # ... 训练并登记
#
# 每次批量回测都应在运行前检查每个变体：
#
#     strategy_spec = build_backtest_spec(...)
#     status = backtest_run_status(CASE_STUDY_ID, pred_hash, strategy_spec)
#     if status.complete and not FORCE_REBACKTEST:
#         print(f"  {variant_name}: 跳过 — 回测已完成")
#         continue
#     # ... 运行回测
#
# 设计依据
# ---------
# 大规模批量运行（例如在有 9.2M 行的 us_equities_panel 上运行 GBM、分析 nasdaq100 市场微观结构、
# 运行深度学习模型族）可能耗时数小时。修正计算错误、运行中途受阻或新增配置后，
# 如果全部从头再跑，就会浪费计算资源。如果 training_hash 对应的产物已经齐全，
# 重新训练纯属浪费，因为哈希值本身就是运行的唯一标识。
# 如果哈希值已存在，且预期产物全部齐备，
# 结果就可以复现和复用。
#
# 只有以下情况才有理由重新训练：
# 1. 修复问题或更改配置后产生了新的哈希值（自动处理）。
# 2. 已有产物损坏或仅写入了一部分。
# 3. FORCE_RETRAIN=True（为调试而显式启用）。
#
# 不完整状态的处理
# ----------------------
# 如果只存在部分产物（例如已有 training_runs 记录，却没有
# predictions.parquet），就报告状态不完整并重新训练。我们绝不
# 在不作提示的情况下复用不完整的状态，因为这会造成误导
# （ic_mean 可能仍在，预测结果却已丢失）。
"""Registry completeness checks and skip-if-exists logic.

Provides a single entry point for "should I train this config?" decisions
across all model families (linear, gbm, tabular_dl, deep_learning,
latent_factors, causal_dml) and for backtests.

Contract
--------
Every training notebook should guard each config:

    spec = build_training_spec(...)
    status = training_run_status(CASE_STUDY_ID, spec)
    if status.complete and not FORCE_RETRAIN:
        print(f"  {cfg['config_name']}: SKIP — {status.summary()}")
        continue
    if status.partial:
        print(f"  {cfg['config_name']}: RETRAIN — {status.summary()}")
    # ... train and register

Every backtest sweep should guard each variant:

    strategy_spec = build_backtest_spec(...)
    status = backtest_run_status(CASE_STUDY_ID, pred_hash, strategy_spec)
    if status.complete and not FORCE_REBACKTEST:
        print(f"  {variant_name}: SKIP — backtest already complete")
        continue
    # ... run backtest

Rationale
---------
Large sweeps (GBM on 9.2M-row us_equities_panel, nasdaq100 microstructure,
DL families) can take hours. Re-running from scratch after a correctness
fix, partial interruption, or added configs wastes compute. Re-running
training where the training_hash already has complete artifacts is pure
waste — the hash IS the identity. If the hash exists and has all expected
artifacts, the result is reproducible and can be reused.

The only legitimate reasons to retrain:
1. The fix or config change produces a NEW hash (handled automatically).
2. The existing artifacts are corrupt or partially written.
3. FORCE_RETRAIN=True (explicit opt-in for debugging).

Partial state handling
----------------------
If some artifacts exist but not all (e.g., training_runs row but no
predictions.parquet), report the partial state and retrain. We NEVER
silently reuse a partial state because the result would be misleading
(the ic_mean might exist while the predictions are gone).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .specs import backtest_hash_from_parts, training_hash_from_spec
from .store import (
    _backtest_dir,
    _case_dir,
    _open_registry,
    _prediction_dir,
)


@dataclass(frozen=True)
class PredictionCoverage:
    # 中文说明
    # 逐键核对预期预测覆盖范围与实际预测覆盖范围所得的结果。
    #
    # ``expected`` 是模型族自身设定的预测目标范围。``_prepare_expected_keys`` 根据适配器为各折准备的输入，
    # 在模型按自身的资格条件完成筛选后构建这一范围。因此，
    # 这里的 ``complete`` 表示“本次运行生成了它原定要生成的预测”。它并不意味着，
    # 也不可能意味着“本次运行覆盖了声明的标的全集”，因为声明的标的全集从未参与比较。
    # 对于自行缩小目标范围的序列模型，同一组预测在这里得到的判定是 ``complete``，
    # 而 :func:`notebook_contracts.measure_prediction_cross_sections` 测得的覆盖率为 50.9%。
    # 这是在 ``sp500_equity_option_analytics`` 上实测的结果，其中被判定为不符合条件的 140 个成员
    # 在这里各有一条记录，均显示 ``complete``，且 ``n_missing = 0``。
    #
    # ``status`` 会存入注册表，但已存记录只可能显示 ``complete``。如果评估发现覆盖不完整，登记时就会抛出异常，
    # 而生产环境中所有地方的 ``allow_partial`` 都默认为 False，
    # 因此覆盖不完整的评估结果会在写入记录前被拒绝。
    # 读取记录时应检查各项计数，而非直接采用状态判定。
    # :func:`notebook_contracts.incompletely_registered_predictions` 正是这样做的，不过对于现有数据，
    # 改变的只是读取的字段，能观察到的结果并没有变化。这里的每项计数和摘要
    # 都以同一组 ``expected_keys`` 为基准计算，因此在目前全部 6,480 条记录中，它们都与
    # ``status`` 一致。只有当写入方允许把覆盖缺口记下来，而非拒绝登记时，
    # 它们才可能与该记录的状态不一致。
    """Exact expected-versus-actual prediction coverage evidence.

    ``expected`` is the family's own target. ``_prepare_expected_keys`` builds it from the
    fold inputs the adapter prepared, after the model's own eligibility filtering, so
    ``complete`` here means "this run produced what it set out to produce". It does not and
    cannot mean "this run covered the declared universe": the declared universe never enters
    the comparison. A sequence model that narrows its own target scores ``complete`` here and
    50.9% on :func:`notebook_contracts.measure_prediction_cross_sections`, from the same
    predictions - measured on ``sp500_equity_option_analytics``, where all 140 members ruled
    inadmissible carry a row here reading ``complete`` with ``n_missing = 0``.

    ``status`` is stored, but a stored row can only ever read ``complete``: registration
    raises on a partial evaluation and ``allow_partial`` defaults to False everywhere in
    production, so the non-complete evaluations are refused before the row is written.
    Readers should test the counts rather than the verdict, which is what
    :func:`notebook_contracts.incompletely_registered_predictions` does - though on the
    corpus as it stands that is a change of what is read and not of what can be seen. Every
    count and digest here is computed against the same ``expected_keys``, so they agree with
    ``status`` on all 6,480 rows today; they can disagree with it only on a row written by
    something that stores a shortfall instead of refusing it.
    """

    expected_key_digest: str
    actual_key_digest: str
    n_expected: int
    n_actual: int
    n_duplicates: int
    n_missing: int
    n_extra: int
    n_null: int
    n_non_finite: int
    n_folds_expected: int
    n_folds_actual: int
    schema_json: str
    status: str

    @property
    def complete(self) -> bool:
        return self.status == "complete"

    def as_dict(self) -> dict[str, str | int]:
        return {
            "expected_key_digest": self.expected_key_digest,
            "actual_key_digest": self.actual_key_digest,
            "n_expected": self.n_expected,
            "n_actual": self.n_actual,
            "n_duplicates": self.n_duplicates,
            "n_missing": self.n_missing,
            "n_extra": self.n_extra,
            "n_null": self.n_null,
            "n_non_finite": self.n_non_finite,
            "n_folds_expected": self.n_folds_expected,
            "n_folds_actual": self.n_folds_actual,
            "schema_json": self.schema_json,
            "status": self.status,
        }


# `_canonical_key_column` 实现的键表示格式，每个用它生成的摘要都带有该格式的标记。
# `k1` 是将时间列规范化之前使用的格式。按此格式，
# `Date` 表示为 `2016-01-29`，同一时刻的 `Datetime("ms")` 则表示为
# `2016-01-29 00:00:00.000`，因而同一组键会得到两种摘要。每当 `_canonical_key_column` 的输出格式改变时，
# 都要递增 `KEY_DIGEST_RENDERING` 的版本，并保留通过 `_canonical_key_column` 使用旧格式的能力，
# 以便仍能识别引入格式标记之前生成的摘要。
KEY_DIGEST_RENDERING = "k2"
LEGACY_KEY_DIGEST_RENDERING = "k1"


def _prediction_key_columns(frame) -> tuple[str, ...]:
    columns = set(frame.columns)
    entities = [name for name in ("symbol", "product") if name in columns]
    if len(entities) != 1:
        raise ValueError("prediction coverage requires exactly one of symbol or product")
    return (
        entities[0],
        *(("position",) if "position" in columns else ()),
        "timestamp",
        "fold_id",
    )


def _canonical_key_frame(
    frame,
    key_columns: tuple[str, ...] | None = None,
    *,
    rendering: str = KEY_DIGEST_RENDERING,
):
    import polars as pl

    if not isinstance(frame, pl.DataFrame):
        frame = pl.from_pandas(frame)
    if "fold" in frame.columns and "fold_id" not in frame.columns:
        frame = frame.rename({"fold": "fold_id"})
    if key_columns is None:
        key_columns = _prediction_key_columns(frame)
    required = set(key_columns)
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(
            f"prediction coverage requires columns {sorted(required)}; missing {missing}"
        )
    return frame.select(
        *(_canonical_key_column(frame, name, rendering=rendering) for name in key_columns)
    )


def _canonical_key_column(frame, name: str, *, rendering: str = KEY_DIGEST_RENDERING):
    # 中文说明
    # 统一一列键的表示形式，使通过不同途径得到的两个数据框可以按该列连接。
    #
    # 将时间列直接转换为 String 时，得到的字符串取决于该列恰好使用的数据类型：
    # `Date` 转换为 `2016-01-29`，同一时刻的 `Datetime("ms")` 则转换为
    # `2016-01-29 00:00:00.000`。两者始终无法匹配，因此将注册表数据框与数据集的数据框连接时，
    # 所有预期行都会被报为缺失，所有实际行都会被报为多余。这种 100% 不匹配
    # 看起来是数据有问题，实际原因却是数据类型不同。各模型族的运行程序从未遇到这个问题，
    # 因为它们使用的两个数据框来自同一来源。
    #
    # 因此，先将所有时间类型统一为微秒精度的 UTC 时间。这样，键的表示格式就由本函数决定，
    # 与生成数据框的加载器无关。
    #
    # *rendering* 用于选择采用哪个版本的表示格式。`k1` 是本函数引入规范化之前使用的格式。
    # 保留它的唯一目的，是为了在已存摘要未标明格式时，能按两种格式分别重新计算，
    # 从而识别其格式，无须假定它使用了其中某一种。
    """One key column rendered so two frames from different paths can be joined on it.

    Casting a temporal column straight to String renders whatever dtype it happens to carry:
    a `Date` becomes `2016-01-29` and a `Datetime("ms")` of the same instant becomes
    `2016-01-29 00:00:00.000`. The two never join, so a registry frame meeting a dataset
    frame reports every expected row missing and every actual row extra - a 100% mismatch
    that reads as a data problem and is a dtype problem. Family runners never see it because
    both of their frames come from one source.

    Every temporal dtype is therefore normalized to microsecond UTC first, so the rendering
    is decided by this function rather than by which loader produced the frame.

    *rendering* selects which version of that decision to apply. `k1` is what this function
    did before it normalized, kept only so a stored digest that names no rendering can be
    identified by recomputing it both ways rather than assumed to be one of them.
    """
    import polars as pl

    if name == "fold_id":
        return pl.col(name).cast(pl.Int64)
    if rendering == LEGACY_KEY_DIGEST_RENDERING:
        return pl.col(name).cast(pl.String)
    dtype = frame.schema[name]
    if dtype == pl.Date or isinstance(dtype, pl.Datetime):
        return pl.col(name).cast(pl.Datetime("us")).cast(pl.String).alias(name)
    return pl.col(name).cast(pl.String)


def key_digest_value(digest: str) -> str:
    # 中文说明
    # 去掉表示格式前缀后的 *digest*，即比较两个摘要的值是否相等时所用的部分。
    """*digest* without its rendering prefix: the part two digests are equal on."""
    _, sep, value = str(digest).partition(":")
    return value if sep else str(digest)


def key_digest_rendering(digest: str, *, expected_keys=None) -> str | None:
    # 中文说明
    # 返回生成 *digest* 时使用的表示格式；无法确定时返回 ``None``。
    #
    # 摘要没有前缀，只能说明它写于引入前缀之前。2026-09-07 对所有注册表的实测表明，
    # 在已存的 4,469 个摘要中，有 4,303 个可按当前格式复现，
    # 另有 166 个可按 `k1` 复现，全部来自 `us_equities_panel`。所有这些摘要
    # 在存储时都没有前缀。因此，如果把无前缀摘要一律视为 `k1`，就会把 4,303 条格式未变的记录
    # 误判为发生了格式变更，并拒绝随后针对其中任意一条记录
    # 登记的下一个检查点。
    #
    # 传入 *expected_keys* 即可通过实测确定格式：分别按各个已知格式为键数据框计算摘要，
    # 能够复现 *digest* 的格式就是最初生成它的格式。
    # 如果两种格式都无法复现，说明数据框所含的键不同，这属于另一个问题。
    # 此时函数返回 ``None``，不猜测格式。
    """Which rendering produced *digest*, or ``None`` where that cannot be established.

    A digest carrying no prefix was written before the prefix existed, and that is all it
    says: measured across the fleet 2026-09-07, 4,303 of the 4,469 stored digests reproduce
    under the current rendering and 166 - all `us_equities_panel`'s - under `k1`, and every
    one of them is stored bare. Reading a bare digest as `k1` would therefore have declared
    a rendering change on 4,303 rows where there was none, and refuse the next checkpoint
    registered against any of them.

    Pass *expected_keys* to settle it by measurement instead: the key frame is digested
    under each known rendering and the one that reproduces *digest* is the one that produced
    it. Where neither does, the frames hold different keys, which is a different question,
    and this returns ``None`` rather than guessing.
    """
    prefix, sep, _ = str(digest).partition(":")
    if sep:
        return prefix
    if expected_keys is None:
        return None
    for rendering in (KEY_DIGEST_RENDERING, LEGACY_KEY_DIGEST_RENDERING):
        if key_digest_value(coverage_key_digest(expected_keys, rendering=rendering)) == str(digest):
            return rendering
    return None


def coverage_key_digest(expected_keys, *, rendering: str = KEY_DIGEST_RENDERING) -> str:
    # 中文说明
    # 对 *expected_keys* 按 *rendering* 指定的格式计算得到的覆盖键摘要。
    """The coverage key digest *expected_keys* takes under *rendering*."""
    frame = _canonical_key_frame(expected_keys, rendering=rendering)
    return _key_digest(frame, tuple(frame.columns), rendering=rendering)


def require_comparable_key_digests(digests, *, what: str, expected_keys=None) -> None:
    # 中文说明
    # 拒绝比较按不同表示格式生成的摘要。
    #
    # 只要表示格式不同，两个摘要就不会相等，无论它们的键集是否相同。
    # 仅凭摘要不相等，看不出差异来自格式，因此格式变化可能导致
    # 分组出错却不报错。如果使用方
    # 按资格筛选所得键集的摘要对预测分组，报告的不同约定就会比实际更多，
    # 让读者以为在完全相同的行上进行评分的两个检查点
    # 无法比较。
    #
    # 发现格式差异时做过实测：对每个注册表按已存摘要分组，并与采用统一格式的分组结果对照，
    # 发现 sp500_options 和 us_firm_characteristics 中各有一组被拆开，
    # cme_futures 中有两组被拆开，整个过程却没有抛出异常。使用方的检查只会在组内成员的
    # `n_expected`、`n_actual` 或 `n_folds` 不一致时拒绝该组，而拆分后的两半在这三项上
    # 完全一致。
    #
    # 只比较能够确定的表示格式。如果摘要未注明格式，而
    # *expected_keys* 也无法识别其格式，就不能据此断定它采用了哪种格式。若仅凭这一点就拒绝比较，
    # 按目前的存储情况，所有注册表都会被拒绝。
    """Refuse to treat digests from different renderings as comparable.

    Two digests taken under different renderings are unequal whatever their key sets, and
    nothing about the inequality says so - which is how a rendering change turns into a
    silent mis-grouping rather than an error. A consumer that
    groups predictions by their eligibility digest reports more distinct contracts than
    exist and tells a reader that two checkpoints scored on identical rows are not
    comparable.

    Measured when the rendering gap was found: grouping each registry by the stored digest against one
    uniform rendering split one set in sp500_options, one in us_firm_characteristics and two
    in cme_futures, and nothing raised - the guard at the consumer only rejects a group whose
    members disagree on `n_expected`, `n_actual` or `n_folds`, and the split halves agree on
    all three.

    Only renderings that can be established are compared. A digest that names none and that
    *expected_keys* cannot identify makes no claim, and refusing on it would refuse the
    whole fleet as written today.
    """
    renderings = sorted(
        {
            rendering
            for digest in digests
            if digest
            for rendering in (key_digest_rendering(str(digest), expected_keys=expected_keys),)
            if rendering is not None
        }
    )
    if len(renderings) > 1:
        raise ValueError(
            f"{what} spans coverage-key renderings {renderings}, so its digests cannot be "
            "compared: two digests taken under different renderings are unequal whatever "
            "their key sets. Re-register the rows written under the older rendering, or "
            "compare within one rendering."
        )


def _key_digest(frame, key_columns: tuple[str, ...], rendering: str = KEY_DIGEST_RENDERING) -> str:
    from case_studies.utils.artifact_digest import value_digest

    return f"{rendering}:{value_digest(frame, key_columns)}"


def evaluate_prediction_coverage(expected_keys, predictions) -> PredictionCoverage:
    # 中文说明
    # 逐一比对预期与实际的预测键，并检查预测分数是否为有限值，全程不修改已存数据。
    """Compare exact prediction keys and finite scores without mutating storage."""
    import polars as pl

    expected = _canonical_key_frame(expected_keys)
    key_columns = tuple(expected.columns)
    actual = _canonical_key_frame(predictions, key_columns)
    if expected.n_unique(key_columns) != expected.height:
        raise ValueError("expected prediction coverage keys must be unique")

    unique_actual = actual.unique(key_columns)
    n_duplicates = actual.height - unique_actual.height
    n_missing = expected.join(unique_actual, on=key_columns, how="anti").height
    n_extra = unique_actual.join(expected, on=key_columns, how="anti").height

    if not isinstance(predictions, pl.DataFrame):
        predictions = pl.from_pandas(predictions)
    score_col = "y_score" if "y_score" in predictions.columns else "prediction"
    if score_col not in predictions.columns:
        raise ValueError("prediction coverage requires y_score or prediction")
    score = predictions.get_column(score_col).cast(pl.Float64, strict=False)
    n_null = score.null_count()
    n_non_finite = (score.is_not_null() & ~score.is_finite()).sum()
    expected_digest = _key_digest(expected, key_columns)
    actual_digest = _key_digest(unique_actual, key_columns)
    complete = not any((n_duplicates, n_missing, n_extra, n_null, n_non_finite)) and (
        expected_digest == actual_digest
    )
    return PredictionCoverage(
        expected_key_digest=expected_digest,
        actual_key_digest=actual_digest,
        n_expected=expected.height,
        n_actual=actual.height,
        n_duplicates=n_duplicates,
        n_missing=n_missing,
        n_extra=n_extra,
        n_null=n_null,
        n_non_finite=int(n_non_finite),
        n_folds_expected=expected.get_column("fold_id").n_unique(),
        n_folds_actual=actual.get_column("fold_id").n_unique(),
        schema_json=json.dumps(
            {name: str(dtype) for name, dtype in predictions.schema.items()},
            sort_keys=True,
            separators=(",", ":"),
        ),
        status="complete" if complete else "partial",
    )


# ---------------------------------------------------------------------------
# 数据类
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TrainingRunStatus:
    # 中文说明
    # 注册表中一次训练运行的完整性状态。
    #
    # 字段
    # ------
    # training_hash : str
    #     由训练规格生成的规范标识哈希值。
    # exists : bool
    #     如果存在对应的 training_runs 记录，则为 True。
    # has_predictions : bool
    #     如果至少存在一条 prediction_sets 记录，则为 True。
    # has_predictions_file : bool
    #     如果磁盘上至少存在一个 predictions.parquet 文件，则为 True。
    # has_metrics : bool
    #     如果预测结果具有 ic_mean 值，则为 True。
    # complete : bool
    #     如果所需产物全部齐备，则为 True。
    # partial : bool
    #     如果运行记录存在但缺少部分产物，则为 True。
    # missing : tuple[str, ...]
    #     缺失产物的名称。
    """Completeness status of a training run in the registry.

    Fields
    ------
    training_hash : str
        Canonical identity hash from the spec.
    exists : bool
        True if the training_runs row exists.
    has_predictions : bool
        True if at least one prediction_sets row exists.
    has_predictions_file : bool
        True if at least one predictions.parquet file exists on disk.
    has_metrics : bool
        True if the prediction has an ic_mean value.
    complete : bool
        True if all required artifacts are present.
    partial : bool
        True if the run exists but some artifacts are missing.
    missing : tuple[str, ...]
        Names of missing artifacts.
    """

    training_hash: str
    exists: bool
    has_predictions: bool
    has_predictions_file: bool
    has_metrics: bool
    missing: tuple[str, ...] = ()

    @property
    def complete(self) -> bool:
        return not self.missing and self.exists

    @property
    def partial(self) -> bool:
        return self.exists and bool(self.missing)

    def summary(self) -> str:
        if not self.exists:
            return f"no training_run for hash {self.training_hash[:12]}"
        if self.complete:
            return f"complete (hash={self.training_hash[:12]})"
        return f"partial (hash={self.training_hash[:12]}, missing: {', '.join(self.missing)})"


@dataclass(frozen=True)
class BacktestRunStatus:
    # 中文说明
    # 注册表中一次回测运行的完整性状态。
    """Completeness status of a backtest run in the registry."""

    backtest_hash: str
    exists: bool
    has_returns: bool
    has_metrics: bool
    missing: tuple[str, ...] = ()

    @property
    def complete(self) -> bool:
        return not self.missing and self.exists

    @property
    def partial(self) -> bool:
        return self.exists and bool(self.missing)

    def summary(self) -> str:
        if not self.exists:
            return f"no backtest_run for hash {self.backtest_hash[:12]}"
        if self.complete:
            return f"complete (hash={self.backtest_hash[:12]})"
        return f"partial (hash={self.backtest_hash[:12]}, missing: {', '.join(self.missing)})"


# ---------------------------------------------------------------------------
# 训练运行的完整性
# ---------------------------------------------------------------------------


def training_run_status(
    case_study: str,
    spec: dict,
    *,
    require_metrics: bool = True,
    require_predictions_file: bool = True,
    case_dir: Path | None = None,
) -> TrainingRunStatus:
    # 中文说明
    # 在注册表中查找与给定规格匹配的训练运行，并检查其完整性。
    #
    # 参数
    # ----------
    # case_study : str
    #     案例研究的标识符。
    # spec : dict
    #     完整的训练规格（结构与 build_training_spec 的输出相同）。
    # require_metrics : bool
    #     是否要求 ic_mean 非 NULL 才将运行判定为完整。
    #     默认为 True。因果 DML 运行在 `causal_runs` 中单独跟踪，
    #     不经由此流程。
    # require_predictions_file : bool
    #     是否要求磁盘上存在 predictions.parquet。默认为 True。
    # case_dir : Path, 可选
    #     指定用于替代默认目录的案例研究目录。
    #
    # 返回值
    # -------
    # TrainingRunStatus
    """Inspect the registry for a training run matching the given spec.

    Parameters
    ----------
    case_study : str
        Case study id.
    spec : dict
        Complete training spec (same structure build_training_spec produces).
    require_metrics : bool
        Whether ic_mean must be non-NULL for the run to count as complete.
        Default True. Causal DML runs are tracked in `causal_runs`, not
        through this path.
    require_predictions_file : bool
        Whether predictions.parquet must exist on disk. Default True.
    case_dir : Path, optional
        Override case study directory.

    Returns
    -------
    TrainingRunStatus
    """
    if case_dir is None:
        case_dir = _case_dir(case_study)

    t_hash = training_hash_from_spec(spec)

    db = _open_registry(case_dir)
    try:
        row = db.execute(
            "SELECT training_hash FROM training_runs WHERE training_hash = ?",
            (t_hash,),
        ).fetchone()
        exists = row is not None
        if not exists:
            return TrainingRunStatus(
                training_hash=t_hash,
                exists=False,
                has_predictions=False,
                has_predictions_file=False,
                has_metrics=False,
                missing=("training_run",),
            )

        # 预测集
        pred_hashes = [
            r[0]
            for r in db.execute(
                "SELECT prediction_hash FROM prediction_sets WHERE training_hash = ?",
                (t_hash,),
            ).fetchall()
        ]
        has_predictions = len(pred_hashes) > 0

        # 预测结果的指标
        has_metrics = False
        if has_predictions:
            # 查找 ic_mean 非空的任意预测结果
            q = (
                f"SELECT prediction_hash FROM prediction_metrics "
                f"WHERE prediction_hash IN ({','.join('?' * len(pred_hashes))}) "
                f"AND ic_mean IS NOT NULL"
            )
            m_rows = db.execute(q, tuple(pred_hashes)).fetchall()
            has_metrics = len(m_rows) > 0
    finally:
        db.close()

    # 检查磁盘上的 predictions.parquet 文件
    has_predictions_file = False
    if has_predictions:
        for ph in pred_hashes:
            f = _prediction_dir(case_dir, ph) / "predictions.parquet"
            if f.exists():
                has_predictions_file = True
                break

    missing = []
    if not has_predictions:
        missing.append("prediction_sets")
    if require_predictions_file and not has_predictions_file:
        missing.append("predictions.parquet")
    if require_metrics and not has_metrics:
        missing.append("ic_mean")

    return TrainingRunStatus(
        training_hash=t_hash,
        exists=exists,
        has_predictions=has_predictions,
        has_predictions_file=has_predictions_file,
        has_metrics=has_metrics,
        missing=tuple(missing),
    )


def skip_training_if_complete(
    case_study: str,
    spec: dict,
    *,
    force_retrain: bool = False,
    verbose: bool = True,
    **kwargs,
) -> TrainingRunStatus:
    # 中文说明
    # 用于判断是否需要训练的便捷封装函数。
    #
    # 返回运行状态。调用方应检查 ``status.complete`` 和 ``force_retrain``，以决定是否跳过训练。
    #
    # 当 ``verbose=True`` 时，如果已有训练记录但缺少所需产物，函数会打印一行警告。对于产物齐全且可以跳过的运行，由调用方打印一行状态信息，如下例所示。
    #
    # 示例
    # -------
    #     status = skip_training_if_complete(CASE_STUDY_ID, spec,
    #                                       force_retrain=FORCE_RETRAIN)
    #     if status.complete and not FORCE_RETRAIN:
    #         print(f"  {cfg_name}: SKIP ({status.summary()})")
    #         continue
    """Convenience wrapper for the "should I train?" decision.

    Returns the status. Caller should check ``status.complete`` and
    ``force_retrain`` to decide whether to skip.

    When ``verbose=True``, prints a one-line status for partial/complete runs
    so interactive runs get visible feedback.

    Example
    -------
        status = skip_training_if_complete(CASE_STUDY_ID, spec,
                                          force_retrain=FORCE_RETRAIN)
        if status.complete and not FORCE_RETRAIN:
            print(f"  {cfg_name}: SKIP ({status.summary()})")
            continue
    """
    status = training_run_status(case_study, spec, **kwargs)
    if verbose:
        if status.complete and not force_retrain:
            return status  # 由调用方打印
        if status.partial:
            # 显示文字：警告：检测到训练运行不完整，将重新训练：`{status.summary()}`
            print(f"  WARNING: partial run detected, will retrain: {status.summary()}")
    return status


# ---------------------------------------------------------------------------
# 回测运行的完整性
# ---------------------------------------------------------------------------


def backtest_run_status(
    case_study: str,
    prediction_hash: str,
    strategy_spec: dict,
    *,
    require_metrics: bool = True,
    require_returns_file: bool = True,
    case_dir: Path | None = None,
) -> BacktestRunStatus:
    # 中文说明
    # 在注册表中查找与 prediction_hash + strategy_spec 匹配的回测运行，并检查其完整性。
    """Inspect the registry for a backtest run matching prediction_hash + strategy_spec."""
    if case_dir is None:
        case_dir = _case_dir(case_study)

    b_hash = backtest_hash_from_parts(prediction_hash, strategy_spec)

    db = _open_registry(case_dir)
    try:
        row = db.execute(
            "SELECT backtest_hash FROM backtest_runs WHERE backtest_hash = ?",
            (b_hash,),
        ).fetchone()
        exists = row is not None
        if not exists:
            return BacktestRunStatus(
                backtest_hash=b_hash,
                exists=False,
                has_returns=False,
                has_metrics=False,
                missing=("backtest_run",),
            )

        has_metrics = False
        if require_metrics:
            # sharpe 为 NULL 通常表示“尚未计算此处的指标”，只有一种
            # 例外：如果引擎因账户破产而终止一条回测路径，就会有意将该路径的所有排名指标都登记为
            # NULL，以免在排名时将破产账户与仍有偿付能力的账户
            # 相提并论。若把这种情况判定为回测不完整，
            # 每轮检查都会重新运行回测，始终无法结束，因此用 `ruin` 来区分
            # 这两种情况。在引入 `ruin` 列之前写入的注册表没有该列，
            # 此时 sharpe 为 NULL 仍表示尚未计算。
            has_ruin = "ruin" in {
                row[1] for row in db.execute("PRAGMA table_info(backtest_metrics)").fetchall()
            }
            measured = "sharpe IS NOT NULL OR ruin = 1.0" if has_ruin else "sharpe IS NOT NULL"
            m_row = db.execute(
                f"SELECT sharpe FROM backtest_metrics WHERE backtest_hash = ? AND ({measured})",
                (b_hash,),
            ).fetchone()
            has_metrics = m_row is not None
    finally:
        db.close()

    # 检查磁盘上是否存在 returns.parquet
    has_returns = (_backtest_dir(case_dir, b_hash) / "daily_returns.parquet").exists()

    missing = []
    if require_returns_file and not has_returns:
        missing.append("daily_returns.parquet")
    if require_metrics and not has_metrics:
        missing.append("sharpe")

    return BacktestRunStatus(
        backtest_hash=b_hash,
        exists=exists,
        has_returns=has_returns,
        has_metrics=has_metrics,
        missing=tuple(missing),
    )


def skip_backtest_if_complete(
    case_study: str,
    prediction_hash: str,
    strategy_spec: dict,
    *,
    force_rebacktest: bool = False,
    verbose: bool = True,
    **kwargs,
) -> BacktestRunStatus:
    # 中文说明
    # 用于判断是否需要回测的便捷封装函数。
    #
    # 示例
    # -------
    #     status = skip_backtest_if_complete(CASE_STUDY_ID, pred_hash, spec,
    #                                       force_rebacktest=FORCE_REBACKTEST)
    #     if status.complete and not FORCE_REBACKTEST:
    #         print(f"  {variant_name}: 跳过 ({status.summary()})")
    #         continue
    """Convenience wrapper for the "should I backtest?" decision.

    Example
    -------
        status = skip_backtest_if_complete(CASE_STUDY_ID, pred_hash, spec,
                                          force_rebacktest=FORCE_REBACKTEST)
        if status.complete and not FORCE_REBACKTEST:
            print(f"  {variant_name}: SKIP ({status.summary()})")
            continue
    """
    status = backtest_run_status(case_study, prediction_hash, strategy_spec, **kwargs)
    if verbose:
        if status.partial:
            # 显示文字：警告：检测到回测不完整，将重新运行：`{status.summary()}`
            print(f"  WARNING: partial backtest detected, will re-run: {status.summary()}")
    return status


__all__ = [
    "TrainingRunStatus",
    "BacktestRunStatus",
    "training_run_status",
    "skip_training_if_complete",
    "backtest_run_status",
    "skip_backtest_if_complete",
]
