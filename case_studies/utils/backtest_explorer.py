# 中文说明
# 供读者探索注册库中回测结果的 API。
#
# 用法::
#
#     from case_studies.utils.backtest_explorer import BacktestExplorer
#
#     explorer = BacktestExplorer("etfs")
#     explorer.summary()
#     explorer.best(stage="signal", top_n=5)
#     explorer.compare_allocators()
#     explorer.inspect("backtest_hash_abc")
#     explorer.progression("prediction_hash_xyz")
"""Reader-facing API for exploring backtest results from the registry.

Usage::

    from case_studies.utils.backtest_explorer import BacktestExplorer

    explorer = BacktestExplorer("etfs")
    explorer.summary()
    explorer.best(stage="signal", top_n=5)
    explorer.compare_allocators()
    explorer.inspect("backtest_hash_abc")
    explorer.progression("prediction_hash_xyz")
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from case_studies.utils.backtest_presets import cost_view, strategy_view
from case_studies.utils.notebook_contracts import (
    excluded_family_sql,
    filter_active_model_rows,
    full_coverage_prediction_sql,
)
from case_studies.utils.sweep_config import top_n_cap
from case_studies.utils.uncertainty import STAGE_SEQUENCE, cohort_member_digest

# 用于区分“不筛选”和“匹配 exit_at_max_days IS NULL”的哨兵值。
_UNSET = object()

# BacktestExplorer.best() 输出的标准模式。用它构造列结构和类型固定的空 DataFrame，
# 使下游 `.select("source", ...)` 能显示“（无匹配行）”，
# 而不会抛出难以理解的 ColumnNotFoundError。
_BEST_SCHEMA: dict[str, pl.DataType] = {
    "backtest_hash": pl.Utf8,
    "prediction_hash": pl.Utf8,
    "source": pl.Utf8,
    "family": pl.Utf8,
    "config_name": pl.Utf8,
    # 每个配置在每个检查点都会发布一个预测集，各检查点分别参与排名。
    # 缺少这两个字段时，十行表格中可能有六行显示同一配置，夏普比率各不相同，
    # 却看不出配置有何区别。
    # 在 us_firm_characteristics 上实测，fwd_ret_1m 的信号阶段前十名中有六行
    # 都是 gbm/leaves_7_mse，top_k 均为 50，迭代次数从 200 到 450 不等。
    "checkpoint_kind": pl.Utf8,
    "checkpoint_value": pl.Int64,
    "label": pl.Utf8,
    "signal_method": pl.Utf8,
    # 入场方案的参数扫描只改变持仓集中度。缺少这个字段时，
    # 前十名的表格看起来就像反复列出同一个策略，
    # 每次的夏普比率却不同。
    "top_k": pl.Int64,
    "universe_filter": pl.Utf8,
    "exit_at_max_days": pl.Int64,
    "sharpe": pl.Float64,
    "cagr": pl.Float64,
    "max_drawdown": pl.Float64,
    "total_return": pl.Float64,
    "volatility": pl.Float64,
    "ic_mean": pl.Float64,
    "ic_mean_daily": pl.Float64,
    "ic_ci_lo": pl.Float64,
    "ic_ci_hi": pl.Float64,
    "ic_n_days": pl.Float64,
}


def _drop_rows_a_reader_cannot_tell_apart(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 合并排行榜中除哈希值外各列均相同的行。
    #
    # 如果规格中新增了某个配置从未设置过的字段，该配置仍保留原有结果：
    # 标识变了，数值没变。2026-09-14 对九个注册库进行了统计，
    # 以预测和读者看到的策略视图为键：
    # ``us_firm_characteristics`` 的 240 个配置阶段方案中有 80 个重复记录了两次，
    # 2,276 个信号配置中有 912 个也如此。``etfs`` 的 1,767 个中有 424 个重复，
    # ``crypto_perps_funding`` 的 2,109 个中有 273 个重复，共计 1,689 对，
    # 每对的夏普比率都相同。逐项比对其中一对规格，差别在于
    # ``account.lock_notional_update_mode`` 一边未设置，另一边为 ``position_legs``，
    # ``position_sizing.share_rounding`` 一边未设置，另一边为 ``nearest``。
    # 这两个值以前都是隐式默认值，后来配置模式将其显式写出。
    # 因此，模式变更改变了标识键，却没有改变任何可测量的结果。
    #
    # ``best`` 对注册库中历代结果一起排名，两条重复记录都会参与排名，
    # 因此十行表格可能只展示五个配置。这与单独使用
    # ``signal_method`` 时的问题相同，只是发生在更深一层：
    # 之前是显示的列无法区分实际不同的行，
    # 这里则是各行本身就没有差别。
    #
    # 修复只需一条最小规则：仅当调用方收到的各列除 ``backtest_hash`` 外
    # 均与某个已保留行的对应列相等时，才删除该行。读者无法从这样的重复行中
    # 读出任何新信息，因此不会损失信息。查询沿用现有的
    # ``sharpe DESC, backtest_hash ASC`` 排序，每组的首行都会保留。
    # 因此，根据 ``best`` 选出的最佳结果不会改变，
    # 消失的只是排在它后面的重复行。
    """Collapse leaderboard rows that are identical in every column but the hash.

    A configuration keeps its results when a spec field is added that it never set:
    the identity is new, the numbers are not. Measured 2026-09-14 across the nine
    registries, keying on prediction and on the strategy view a reader sees:
    ``us_firm_characteristics`` holds 80 of 240 allocation configurations and 912 of
    2,276 signal configurations twice, ``etfs`` 424 of 1,767 and
    ``crypto_perps_funding`` 273 of 2,109 - 1,689 pairs in total, every pair agreeing
    on Sharpe. One pair diffed: the two specs differ in
    ``account.lock_notional_update_mode`` unset against ``position_legs`` and
    ``position_sizing.share_rounding`` unset against ``nearest``, both previously
    implicit defaults that the config schema made explicit. So a schema change
    re-keyed the identity and moved nothing measurable.

    ``best`` ranks over every generation in the registry, so both rows compete and a
    ten-row table can show five configurations. This is the same defect
    ``signal_method`` alone had, one level down: there the
    displayed columns could not separate rows that genuinely differed, here the rows
    do not differ at all.

    The rule is the narrowest one that fixes it: drop a row only when every column a
    caller receives, except ``backtest_hash``, equals one already kept. Such a row
    carries nothing a reader could have read off it, so no information is lost, and
    the first row of any group survives under the query's existing
    ``sharpe DESC, backtest_hash ASC`` ordering - which is why nothing that selects on
    ``best`` can change its answer, only the repeats below it disappear.
    """
    return df.unique(
        subset=[c for c in df.columns if c != "backtest_hash"],
        keep="first",
        maintain_order=True,
    )


# BacktestExplorer.specs() 输出的标准模式。这里显式声明模式，因为在自动推断时，
# polars 会将空列的类型定为 Null，对 Null 序列调用 `.str.json_path_match` 会抛出
# SchemaError，而不会返回空结果。如果注册库中没有笔记本所查询阶段的记录，
# 笔记本就会在几个单元格之后因数据类型而报错，
# 把实际为空的参数扫描结果误报为模式问题
# .
_SPEC_SCHEMA: dict[str, pl.DataType] = {
    "backtest_hash": pl.Utf8,
    "stage": pl.Utf8,
    "spec_json": pl.Utf8,
}

# ---------------------------------------------------------------------------
# 结果容器
# ---------------------------------------------------------------------------


@dataclass
class BacktestDetail:
    # 中文说明
    # 单次回测的完整详情。
    """Full detail for a single backtest run."""

    backtest_hash: str
    prediction_hash: str
    stage: str | None
    spec: dict
    metrics: dict[str, float]
    daily_returns_path: Path | None
    trades_path: Path | None
    weights_path: Path | None
    source: str | None = None


# ---------------------------------------------------------------------------
# 解析规格字符串的辅助函数
# ---------------------------------------------------------------------------


def _parse_spec(spec_str: str | None) -> dict | None:
    # 中文说明
    # 将解析后的 JSON 规格以字典形式返回，无法解析时返回 None。
    #
    # 以下情况返回 None：
    #   1. ``spec_str is None``（在注册库中为 NULL）
    #   2. ``spec_str == ""``（空字符串）
    #   3. ``spec_str`` 的 JSON 格式有误（写入被截断）
    #   4. 解析结果不是字典（例如 ``"42"`` → int、``"null"``
    #      → None、``"[1, 2]"`` → list）——将结果传给
    #      ``strategy_view`` 或 ``cost_view`` 的调用方要求输入为字典
    #
    # 不需要区分“无法解析”和“空字典”的调用方
    # 可以使用 ``_parse_spec(s) or {}``，保证得到字典。
    # 确实需要区分这两种情况的调用方则显式检查 ``is None``。
    # 例如，``compare_allocators`` 对无法解析的行返回 "unknown"，
    # 对解析成功但缺少配置方法的规格返回
    # "equal_weight"。
    #
    # 这个函数取代了五处相同的解析及默认值处理逻辑。
    """Return the parsed JSON spec as a dict, or None if not parseable.

    Failure modes that return None:
      1. ``spec_str is None`` (NULL in the registry)
      2. ``spec_str == ""`` (empty string)
      3. ``spec_str`` is malformed JSON (truncated writes)
      4. The parsed value is not a dict (e.g. ``"42"`` → int, ``"null"``
         → None, ``"[1, 2]"`` → list) — callers that feed this into
         ``strategy_view`` or ``cost_view`` rely on dict-shaped input

    Callers that don't care about distinguishing "not parseable" from
    "empty dict" can write ``_parse_spec(s) or {}`` to get a
    guaranteed-dict. Callers that DO need to distinguish (e.g.
    ``compare_allocators`` which returns "unknown" for unparseable
    rows and "equal_weight" for a successfully-parsed spec missing
    the allocation method) check ``is None`` explicitly.

    Replaces five copies of the same parse-and-default pattern.
    """
    if not spec_str:
        return None
    # 注意：这里只捕获 JSONDecodeError，不捕获 TypeError。
    # 原先各处出于防御性考虑会捕获两者，但 json.loads 只会在输入不是字符串时抛出
    # TypeError。``if not spec_str`` 检查与 str|None 类型注解相结合，
    # 使类型正确的调用方不会在这里触发该异常。
    # 此外，目标版本为 py314 时，ruff 0.15 会把 ``(A, B)`` 元组形式
    # 改写成 Python-2 风格的逗号形式，导致
    # Python 3.12 的 CI 检查失败。
    try:
        value = json.loads(spec_str)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


# ---------------------------------------------------------------------------
# 回测结果浏览器
# ---------------------------------------------------------------------------


class BacktestExplorer:
    # 中文说明
    # 供读者查询回测结果的高层 API。
    #
    # 所有数据均从 ``registry.db`` 读取，无需 JSON 文件。
    """High-level reader API for querying backtest results.

    All data is read from ``registry.db`` — no JSON files needed.
    """

    def __init__(self, case_study: str, *, case_dir: Path | None = None):
        from utils.paths import get_case_study_dir

        self.case_study = case_study
        self.case_dir = case_dir or get_case_study_dir(case_study)
        self._db_path = self.case_dir / "run_log" / "registry.db"
        if not self._db_path.exists():
            raise FileNotFoundError(f"No registry.db found for '{case_study}' at {self._db_path}")

    # -- 辅助函数 --

    def _query(self, sql: str, params: tuple = ()) -> pl.DataFrame:
        db = sqlite3.connect(str(self._db_path))
        db.row_factory = sqlite3.Row
        try:
            rows = db.execute(sql, params).fetchall()
            if not rows:
                return pl.DataFrame()
            # 扫描所有行以推断模式，不采用默认的前 100 行。注册库首次写入后新增的指标，
            # 在此前写入的所有行中均为 NULL。如果查询在第一个实际值之前返回了超过
            # 100 行这样的记录，该列就会被推断为 `Null`，随后在追加实际值时抛出
            # `could not append value: 0.0 of type: f64`。自 #834 开始记录 `ruin` 后，
            # `etfs` 就遇到了这种情况：先是 180 个 NULL，接着才是一个浮点数。
            # 扫描所有行的代价只是将已在内存中的行多遍历一次。
            return pl.DataFrame([dict(r) for r in rows], infer_schema_length=None)
        finally:
            db.close()

    def _has_metric_column(self, column: str) -> bool:
        # 中文说明
        # 此注册库的 ``backtest_metrics`` 表是否包含该列。
        #
        # 在某项指标引入前写入的注册库没有对应的列，
        # 查询不存在的列会直接触发 SQLite 错误，而不会返回 NULL。
        """Whether ``backtest_metrics`` carries this column in this registry.

        A registry written before a metric existed has no column for it, and
        selecting one that is not there is a hard SQLite error rather than a NULL.
        """
        db = sqlite3.connect(str(self._db_path))
        try:
            return column in {
                row[1] for row in db.execute("PRAGMA table_info(backtest_metrics)").fetchall()
            }
        finally:
            db.close()

    def _backtest_dir(self, b_hash: str) -> Path:
        return self.case_dir / "run_log" / "backtest" / b_hash

    def _filter_active_models(self, df: pl.DataFrame) -> pl.DataFrame:
        return filter_active_model_rows(df, self.case_study)

    # -----------------------------------------------------------------
    # summary：已运行哪些回测？
    # -----------------------------------------------------------------

    def summary(self) -> dict[str, int]:
        # 中文说明
        # 按阶段统计回测次数。
        #
        # 返回值
        # -------
        # dict[str, int]
        #     例如 {"signal": 3336, "allocation": 329, ...}
        """Count of backtest runs by stage.

        Returns
        -------
        dict[str, int]
            e.g. {"signal": 3336, "allocation": 329, ...}
        """
        df = self._query(
            "SELECT stage, COUNT(*) AS n FROM backtest_runs GROUP BY stage ORDER BY n DESC"
        )
        if df.is_empty():
            return {}
        return dict(zip(df["stage"].to_list(), df["n"].to_list(), strict=False))

    def specs(self, stages: str | Iterable[str]) -> pl.DataFrame:
        # 中文说明
        # 返回 ``stages`` 中每次回测的哈希值及其 JSON 规格，结果为空时仍保持相同的模式。
        #
        # ``best()`` 报告回测指标及产生该结果的模型，但不列出参数扫描所改变的策略维度，
        # 如入场方案的 ``top_k`` 和资金配置器。这些信息存储在规格中，
        # 因此，调整这些参数的笔记本可在这里读回相应值，再按
        # ``backtest_hash`` 关联数据，无需自行打开 ``registry.db``。
        #
        # 无论是否有匹配行，都会返回 ``_SPEC_SCHEMA`` 中的列。因此，调用方的
        # ``json_path_match`` 接收到的是 String 类型，能生成空数据框，
        # 而不会因列类型为 Null 抛出异常。
        """Every backtest hash and its spec JSON for ``stages``, schema-stable when empty.

        ``best()`` reports the metrics and the model that produced a run, not the strategy
        dimensions a sweep varies - the entry scheme's ``top_k``, the allocator. Those live
        in the spec, so a notebook that varies them reads them back here and joins on
        ``backtest_hash`` rather than opening ``registry.db`` itself.

        The columns of ``_SPEC_SCHEMA`` are returned whether or not any row matched, so a
        caller's ``json_path_match`` sees String and yields an empty frame rather than
        raising on a Null column.
        """
        wanted = [stages] if isinstance(stages, str) else list(stages)
        if not wanted:
            return pl.DataFrame(schema=_SPEC_SCHEMA)
        placeholders = ", ".join("?" * len(wanted))
        df = self._query(
            "SELECT backtest_hash, stage, spec_json FROM backtest_runs "
            f"WHERE stage IN ({placeholders})",
            tuple(wanted),
        )
        if df.is_empty():
            return pl.DataFrame(schema=_SPEC_SCHEMA)
        return df.select(
            [pl.col(name).cast(dtype).alias(name) for name, dtype in _SPEC_SCHEMA.items()]
        )

    # -----------------------------------------------------------------
    # best：指定阶段排名靠前的回测
    # -----------------------------------------------------------------

    def _refuse_if_the_coverage_bar_emptied_it(
        self,
        stage: str,
        label: str | None,
        prediction_hashes: tuple[str, ...] | list[str] | None,
    ) -> None:
        # 中文说明
        # 当此阶段已有回测但没有一次运行完整时，抛出异常。
        #
        # `full_coverage_prediction_sql` 只保留 `ic_n_days` 等于所属 `(split, family, label)` 组最大值的行，
        # 这个最大值取自组内整个总体，而非已回测的子集。
        # 这是有意为之：该门槛用于识别*完整*运行。`reference/CASE_STUDY_PIPELINE.md` 第 10 节规定，
        # “只有当 `n_null == 0` 且 `ic_n_days == max` 时，结果才算数”。
        # 设置这道门槛，是因为不完整的运行会制造出虚假的第一名。
        # 如果只用碰巧做过回测的行计算最大值，那么只要没有对完整运行做过回测，
        # 不完整的运行就可以自行设定门槛并夺得第一。
        # 这正是该筛选条件要避免的问题。
        #
        # 所以，此处的空结果准确表明：这一总体中，没有完整运行在此阶段接受过回测。
        # 然而，这与“没有回测”含义不同，返回空数据框传达的却是后者。
        # 缩小预览范围时，两者就会出现差异：etfs 在限定范围内实测有 6 个预测和 1 次回测，
        # 覆盖范围最大的预测却从未做过回测。
        # 如果笔记本把空数据框解读为“什么都没运行”，
        # 就会对一项原本无从进行的比较作出报告。
        # 此时应抛出异常，并说明缺少什么。
        """Raise when backtests exist at this stage but none of them is a complete run.

        `full_coverage_prediction_sql` keeps only rows whose `ic_n_days` equals the maximum
        for their `(split, family, label)`, and that maximum is the population's, not the
        backtested subset's. That is deliberate: the bar is how a *complete* run is
        identified - `reference/CASE_STUDY_PIPELINE.md` section 10, "a result counts only
        when `n_null == 0` and `ic_n_days == max`" - and it exists because an incomplete run
        manufactures a false leader. Computing the maximum over only the rows that happen to
        have backtests would let an incomplete run set its own bar and win whenever no
        complete run was backtested, which is the exact failure the clause was written for.

        So an empty result here is a true statement: no complete run in this population has
        a backtest at this stage. It is not, however, the same statement as "there are no
        backtests", and returning an empty frame says the second. Under a preview reduction
        the two diverge - etfs measured a scoped population of 6 predictions and 1 backtest
        whose maximum coverage belonged to a prediction nothing backtested - and a notebook
        that reads the empty frame as "nothing ran" reports on a comparison that was never
        possible. Refuse instead, and name the gap.
        """
        # 此处应用实际查询中除覆盖度条件以外的所有筛选条件。因此，若实际查询返回空结果，
        # 而这里的结果非空，就能确定只有覆盖度条件筛掉了这些行。
        # 漏掉任何一个条件，例如模型族排除条件或零交易筛选条件，
        # 都会把因其他原因被排除的运行误报为覆盖度不足，
        # 使读者查错方向。`best` 中的 `_filter_active_models` 在这一步之后
        # 才执行，不可能导致查询结果为空。
        rows = self._query(
            f"""
            SELECT t.family, t.label, pm.ic_n_days, p.prediction_hash
            FROM backtest_runs b
            JOIN prediction_sets p ON b.prediction_hash = p.prediction_hash
            JOIN training_runs t ON p.training_hash = t.training_hash
            LEFT JOIN backtest_metrics bm ON bm.backtest_hash = b.backtest_hash
            LEFT JOIN prediction_metrics pm ON p.prediction_hash = pm.prediction_hash
            WHERE b.stage = ?
              AND p.split != 'holdout'
              {excluded_family_sql(self.case_study, "t.family")[0]}
              AND bm.sharpe IS NOT NULL
              AND (bm.num_trades IS NULL OR bm.num_trades > 0)
              {" AND t.label = ?" if label else ""}
              {
                " AND p.prediction_hash IN (" + ", ".join("?" for _ in prediction_hashes) + ")"
                if prediction_hashes
                else ""
            }
            """,
            (
                stage,
                *excluded_family_sql(self.case_study, "t.family")[1],
                *([label] if label else []),
                *(prediction_hashes or ()),
            ),
        )
        if rows.is_empty():
            return
        detail = ", ".join(
            f"{family}/{row_label} {hash_} covers {days if days is not None else 'no'} days"
            for family, row_label, days, hash_ in rows.rows()
        )
        raise RuntimeError(
            f"every backtest at stage {stage!r} sits below its family's coverage bar, so the "
            f"complete-run filter admits none of them: {detail}. The bar is the population's "
            f"maximum ic_n_days, which is what makes a run complete - an incomplete run "
            f"compared as complete manufactures a false leader. Backtest a maximum-coverage "
            f"prediction, or say in the notebook that this population supports no comparison."
        )

    def best(
        self,
        stage: str = "signal",
        *,
        top_n: int = 10,
        metric: str = "sharpe",
        label: str | None = None,
        prediction_hashes: tuple[str, ...] | list[str] | None = None,
    ) -> pl.DataFrame:
        # 中文说明
        # 按 ``metric`` 排序，返回指定阶段排名前 N 的回测。
        #
        # ``top_n=0`` 返回所有匹配的回测，这与 ``sweep_config.top_n_cap``
        # 在其他地方对 0 的解释一致。以前 0 会将结果截为空，因此要统计整个候选组，
        # 只能用值为一百万的 ``_UNBOUNDED_COHORT`` 作为哨兵值，
        # 请求比任何候选组都多的行数。
        #
        # 返回值
        # -------
        # pl.DataFrame
        #     列：backtest_hash, prediction_hash, source, family,
        #     config_name, checkpoint_kind, checkpoint_value, label,
        #     signal_method, top_k, universe_filter, exit_at_max_days, sharpe,
        #     cagr, max_drawdown, total_return, volatility, ic_mean,
        #     ic_mean_daily, ic_ci_lo, ic_ci_hi, ic_n_days
        """Top-N backtests at a given stage, ranked by ``metric``.

        ``top_n=0`` returns every matching backtest, the reading
        ``sweep_config.top_n_cap`` gives the number everywhere else. Counting a whole
        cohort used to mean asking for more rows than any cohort could hold, through a
        ``_UNBOUNDED_COHORT`` sentinel of a million, because 0 truncated to nothing.

        Returns
        -------
        pl.DataFrame
            Columns: backtest_hash, prediction_hash, source, family,
            config_name, checkpoint_kind, checkpoint_value, label,
            signal_method, top_k, universe_filter, exit_at_max_days, sharpe,
            cagr, max_drawdown, total_return, volatility, ic_mean,
            ic_mean_daily, ic_ci_lo, ic_ci_hi, ic_n_days
        """
        cap = top_n_cap(top_n)
        filter_sql = ""
        filter_params: list[str] = []
        coverage_params: list[str] = []
        coverage_sql = full_coverage_prediction_sql("p", "t", "pm")
        if label:
            filter_sql += " AND t.label = ?"
            filter_params.append(label)
        if prediction_hashes:
            placeholders = ", ".join("?" for _ in prediction_hashes)
            filter_sql += f" AND p.prediction_hash IN ({placeholders})"
            filter_params.extend(prediction_hashes)
            coverage_sql = full_coverage_prediction_sql(
                "p",
                "t",
                "pm",
                population_subquery="SELECT value FROM json_each(?)",
            )
            coverage_params.append(json.dumps(list(prediction_hashes)))

        df = self._query(
            f"""
            SELECT
                b.backtest_hash,
                b.prediction_hash,
                b.spec_json,
                b.stage,
                t.family,
                t.config_name,
                p.checkpoint_kind,
                p.checkpoint_value,
                t.label,
                bm.sharpe,
                bm.cagr,
                bm.max_drawdown,
                bm.total_return,
                bm.volatility,
                pm.ic_mean,
                pm.ic_mean_daily,
                pm.ic_ci_lo,
                pm.ic_ci_hi,
                pm.ic_n_days
            FROM backtest_runs b
            JOIN prediction_sets p ON b.prediction_hash = p.prediction_hash
            JOIN training_runs t ON p.training_hash = t.training_hash
            LEFT JOIN backtest_metrics bm ON bm.backtest_hash = b.backtest_hash
            LEFT JOIN prediction_metrics pm ON p.prediction_hash = pm.prediction_hash
            WHERE b.stage = ?
              AND p.split != 'holdout'
              {excluded_family_sql(self.case_study, "t.family")[0]}
              {coverage_sql}
              AND bm.sharpe IS NOT NULL
              AND (bm.num_trades IS NULL OR bm.num_trades > 0)
              {filter_sql}
            ORDER BY bm.sharpe DESC, b.backtest_hash ASC
            """,
            (
                stage,
                *excluded_family_sql(self.case_study, "t.family")[1],
                *coverage_params,
                *filter_params,
            ),
        )
        if df.is_empty():
            self._refuse_if_the_coverage_bar_emptied_it(stage, label, prediction_hashes)
            return pl.DataFrame(schema=_BEST_SCHEMA)
        df = self._filter_active_models(df)
        if df.is_empty():
            return pl.DataFrame(schema=_BEST_SCHEMA)

        # 构造 source，并从规格中提取 signal_method
        df = df.with_columns(
            (
                pl.col("family") + pl.lit("/") + pl.col("config_name").fill_null(pl.lit("default"))
            ).alias("source"),
        )

        # 从 spec_json 中提取 signal_method、universe_filter、exit_at_max_days。
        # (universe_filter, exit_at_max_days) 这一对字段用于标识
        # sp500_options 采用的 O'Donovan-Yu (2025) 分级降成本方案中
        # 各级对应的交易执行方式：
        # - 第 1 级（简单往返交易）：universe_filter="full",  exit_at_max_days=10
        # - 第 2 级（持有至到期，全部标的）：        universe_filter="full",  exit_at_max_days=None
        # - 第 3 级（持有至到期，流动性筛选 q20）：  universe_filter="liquid", exit_at_max_days=None
        # 第 1 级和第 2 级的 universe_filter="full" 相同，因此，要将全章排名第 1 的结果
        # 锁定到持有至到期（HTM）基准，就需要同时使用这两个字段。
        # 其他案例研究默认采用 ("full", None)，不受影响。
        parsed = [_parse_spec(s) or {} for s in df["spec_json"].to_list()]
        methods = [strategy_view(sp).get("signal", {}).get("method", "") for sp in parsed]
        universe_filters = [
            strategy_view(sp).get("signal", {}).get("universe_filter", "full") or "full"
            for sp in parsed
        ]
        exit_at_max_days = [
            strategy_view(sp).get("signal", {}).get("exit_at_max_days") for sp in parsed
        ]
        # 基准扫描中的所有入场方案都采用 `equal_weight_top_k`，只有
        # `top_k` 不同。因此，单看 `signal_method`，十行中有九行看起来像是
        # 同一个策略。在这段代码已经解析的规格中，`top_k` 就是与 `method`
        # 同级的另一个键。
        top_k = [strategy_view(sp).get("signal", {}).get("top_k") for sp in parsed]
        df = df.with_columns(
            pl.Series("signal_method", methods),
            pl.Series("top_k", top_k, dtype=pl.Int64),
            pl.Series("universe_filter", universe_filters),
            pl.Series("exit_at_max_days", exit_at_max_days, dtype=pl.Int64),
        )

        ranked = _drop_rows_a_reader_cannot_tell_apart(
            df.select(
                "backtest_hash",
                "prediction_hash",
                "source",
                "family",
                "config_name",
                "checkpoint_kind",
                "checkpoint_value",
                "label",
                "signal_method",
                "top_k",
                "universe_filter",
                "exit_at_max_days",
                "sharpe",
                "cagr",
                "max_drawdown",
                "total_return",
                "volatility",
                "ic_mean",
                "ic_mean_daily",
                "ic_ci_lo",
                "ic_ci_hi",
                "ic_n_days",
            )
        )
        return ranked if cap is None else ranked.head(cap)

    # -----------------------------------------------------------------
    # compare_families：比较指定阶段的模型族
    # -----------------------------------------------------------------

    def compare_families(
        self,
        stage: str = "signal",
        *,
        prediction_hashes: tuple[str, ...] | list[str] | None = None,
        exclude_insolvent: bool = False,
    ) -> pl.DataFrame:
        # 中文说明
        # 按指定阶段的回测夏普比率比较模型族。
        #
        # 参数
        # ----------
        # prediction_hashes : str 序列，可选
        #     将比较范围限定为这些标识对应的预测。此时在该范围内确定覆盖度门槛，
        #     与 ``best`` 和 ``compare_allocators`` 一致。如果某个模型族达到完整覆盖的记录
        #     均在总体之外，就应依据该族在总体内的覆盖度进行比较，不能因为总体内
        #     没有任何记录能达到外部的门槛，就将该族剔除。
        #     空序列表示总体没有成员，因此没有可比较的对象。
        # exclude_insolvent : bool，默认为 False
        #     只对账户净值始终为正的回测计算夏普比率统计量，
        #     并在新增的 ``insolvent`` 列中报告其余已确认破产的回测次数。如果一次回测的
        #     ``max_drawdown`` 达到 -100%，账户净值就已降至零或更低，
        #     不再有资本可以赚取后续收益。因此，随后每期的计算都基于零或负余额，
        #     算出的夏普比率没有实际意义。将这些回测纳入统计会扭曲
        #     中位数，甚至可能使其中某次回测的夏普比率成为最大值。
        #
        #     这里报告破产次数，因为直接丢弃这些回测会让模型族的排名只取决于幸存者：
        #     如果某个模型族在十次回测中有九次净值归零，结果中就只会显示
        #     第十次的夏普比率，却看不出其余九次的结局。``n`` 统计用于计算指标的、
        #     净值始终为正的回测次数，``insolvent`` 统计其余已确认破产的次数，
        #     这样读者就能看出中位数是在什么条件下得到的。若一个模型族
        #     没有任何一次回测能保持净值为正，
        #     其统计量为空，排序时放在最后。
        #
        #     没有回撤记录的回测计入 ``unknown``，
        #     不参与统计。既无法证明这类回测的净值始终为正，也没有证据表明它已破产。
        #     如果计入 ``insolvent``，就等于报告了一次从未测得的破产。``n``、
        #     ``insolvent`` 和 ``unknown`` 合计涵盖该模型族的全部回测。
        #     启用此选项时，查询不会因为缺少夏普比率而丢弃回测，
        #     因为破产回测的夏普比率可能为空，丢弃它们会使所有回测
        #     都破产的模型族从表中完全消失。计算夏普比率统计量时，
        #     净值始终为正但没有夏普比率记录的回测会被跳过，因此实际参与计算的
        #     回测可能少于 ``n`` 次。这些列统计的是回测次数，
        #     而非测量值的个数。
        #
        #     此选项默认关闭，因此原本对整个总体生成报告的调用方仍按原范围
        #     生成报告，列也与以前相同。
        #
        # 返回值
        # -------
        # pl.DataFrame
        #     列：family, n, sharpe_median, sharpe_max, sharpe_q75,
        #     pct_positive；启用 ``exclude_insolvent`` 时还包括
        #     ``insolvent`` 和 ``unknown``。
        """Compare model families by backtest Sharpe at a given stage.

        Parameters
        ----------
        prediction_hashes : sequence of str, optional
            Restrict the comparison to these prediction identities. The coverage bar is
            then taken within them, matching ``best`` and ``compare_allocators``: a family
            whose full-coverage rows are outside the population must be compared on its own
            terms rather than dropped against a bar nothing in the population can meet.
            An empty sequence is a population with no members and compares nothing.
        exclude_insolvent : bool, default False
            Compute the Sharpe statistics over the runs that stayed solvent,
            and report how many did not in an added ``insolvent`` column. A run
            whose ``max_drawdown`` reached -100% took its equity to zero or
            past it; there is no capital left to earn a later return, so every
            subsequent period is arithmetic on zero or a negative balance and
            the Sharpe is a number without a meaning. Leaving those in distorts
            a median and can top a maximum.

            The count is reported rather than the runs silently dropped,
            because dropping them alone would rank a family by its survivors: a
            family that went to zero in nine runs out of ten would show the
            Sharpe of the tenth and nothing to say so. ``n`` counts the solvent
            runs the statistics are computed over and ``insolvent`` the rest,
            so a reader can see what the median is conditional on. A family
            with no solvent run has null statistics and sorts last.

            A run with no recorded drawdown is counted under ``unknown`` and
            kept out of the statistics. It cannot be shown to have stayed
            solvent, but neither did it fail: putting it under ``insolvent``
            would report a bankruptcy that was never measured. ``n``,
            ``insolvent`` and ``unknown`` together are every run of the family:
            the query does not drop a run for having no Sharpe when this is on,
            because a bankrupt run can carry a null one and dropping it would take
            a wiped-out family off the table entirely. The Sharpe statistics skip
            any solvent run without a recorded Sharpe, so they can rest on fewer
            than ``n`` runs: these columns count runs, not measurements.

            Off by default, so a caller that has already reported on the full
            population keeps reporting on it, with the same columns as before.

        Returns
        -------
        pl.DataFrame
            Columns: family, n, sharpe_median, sharpe_max, sharpe_q75,
            pct_positive - and ``insolvent``, ``unknown`` when
            ``exclude_insolvent``.
        """
        scope_sql = ""
        scope_params: tuple[str, ...] = ()
        coverage_sql = full_coverage_prediction_sql("p", "t", "pm")
        if prediction_hashes is not None:
            placeholders = ", ".join("?" for _ in prediction_hashes)
            scope_sql = f" AND p.prediction_hash IN ({placeholders})"
            coverage_sql = full_coverage_prediction_sql(
                "p",
                "t",
                "pm",
                population_subquery="SELECT value FROM json_each(?)",
            )
            scope_params = (json.dumps(list(prediction_hashes)), *prediction_hashes)
        # 破产回测的夏普比率可能为空。如果在 SQL 中丢弃这些行，
        # 它们就来不及计入 `insolvent`。这样一来，每次回测都破产的模型族
        # 会完全退出比较，这正是此选项要揭示的幸存者偏差。
        # 启用该选项后，这些行会保留，夏普比率的聚合运算
        # 会自行跳过空值。
        sharpe_sql = "" if exclude_insolvent else "AND bm.sharpe IS NOT NULL"
        df = self._query(
            f"""
            SELECT
                t.family,
                bm.sharpe,
                bm.max_drawdown
            FROM backtest_metrics bm
            JOIN backtest_runs b ON bm.backtest_hash = b.backtest_hash
            JOIN prediction_sets p ON b.prediction_hash = p.prediction_hash
            JOIN training_runs t ON p.training_hash = t.training_hash
            JOIN prediction_metrics pm ON p.prediction_hash = pm.prediction_hash
            WHERE b.stage = ?
              AND p.split != 'holdout'
              {excluded_family_sql(self.case_study, "t.family")[0]}
              {coverage_sql}
              {sharpe_sql}
              AND (bm.num_trades IS NULL OR bm.num_trades > 0)
              {scope_sql}
            """,
            (stage, *excluded_family_sql(self.case_study, "t.family")[1], *scope_params),
        )
        if df.is_empty():
            return df
        df = self._filter_active_models(df)
        if df.is_empty():
            return df

        if not exclude_insolvent:
            return (
                df.group_by("family")
                .agg(
                    n=pl.len(),
                    sharpe_median=pl.col("sharpe").median(),
                    sharpe_max=pl.col("sharpe").max(),
                    sharpe_q75=pl.col("sharpe").quantile(0.75),
                    pct_positive=((pl.col("sharpe") > 0).sum() / pl.len() * 100),
                )
                .sort("sharpe_median", descending=True)
            )

        # 分别统计三种结果，因为缺少回撤记录不能判定回测已破产。
        # 将其计入 `insolvent` 会凭空记下一次从未测得的失败。
        # 对这类回测，每个比较表达式的结果均为空，
        # 因此求和时会跳过它，只将其计入 `unknown`。n + insolvent + unknown
        # 等于该模型族的全部回测次数。
        solvent = pl.col("max_drawdown") > -1.0
        # 筛选需要不含空值的掩码。上面的计数无需这样的掩码，
        # 直接利用求和时跳过空值的行为。
        solvent_mask = solvent.fill_null(False)
        return (
            df.group_by("family")
            .agg(
                n=solvent.sum(),
                insolvent=(pl.col("max_drawdown") <= -1.0).sum(),
                unknown=pl.col("max_drawdown").is_null().sum(),
                sharpe_median=pl.col("sharpe").filter(solvent_mask).median(),
                sharpe_max=pl.col("sharpe").filter(solvent_mask).max(),
                sharpe_q75=pl.col("sharpe").filter(solvent_mask).quantile(0.75),
                # 使用 `mean` 而非 `sum() / len()`：如果某个模型族的回测全部破产，
                # 后一个算式的除数就会为零。对空集求均值会得到空值，
                # 恰好表示“没有净值始终为正的回测可供计算占比”。
                pct_positive=(pl.col("sharpe").filter(solvent_mask) > 0).mean() * 100,
            )
            .sort("sharpe_median", descending=True, nulls_last=True)
        )

    # -----------------------------------------------------------------
    # compare_allocators：比较资金配置方法
    # -----------------------------------------------------------------

    def compare_allocators(
        self,
        *,
        prediction_hash: str | None = None,
        stages: tuple[str, ...] = ("allocation",),
        label: str | None = None,
        prediction_hashes: tuple[str, ...] | list[str] | None = None,
    ) -> pl.DataFrame:
        # 中文说明
        # 比较资金配置阶段采用的配置方法。
        #
        # 参数
        # ----------
        # prediction_hash : str，可选
        #     若提供，则只比较 prediction_hash 与所给值匹配的回测
        #     （支持完整匹配或前缀匹配）。第 20 章用它将配置器热力图的样本
        #     限定到主线排名第 1 的预测，使图 20.7
        #     和表 20.6 使用同一预测。
        # stages : str 元组，默认为 ``("allocation",)``
        #     要纳入的回测阶段。第 20 章的图 20.14 / 表 20.6 单独考察配置器层，
        #     只读取 ``"allocation"``。风险叠加层（第 19 章）位于其下游，
        #     在 §20.7 中讨论。如果将它也纳入此处，就会把风险叠加层的作用
        #     归到配置器名下。仅在需要跨阶段查看时
        #     显式传入 ``"risk_overlay"``。
        # label : str，可选
        #     将比较限定在一个目标标签上。用于出版的笔记本应传入当前使用的标签，
        #     以免其他同级标签累积的记录
        #     改变报告中的配置器排名。
        # prediction_hashes : str 序列，可选
        #     只比较当前筛选流程选入下一步的预测集。
        #     这样可排除先前参数扫描累积的记录。
        #
        # 返回值
        # -------
        # pl.DataFrame
        #     列：allocator, n, ruined, avg_sharpe, best_sharpe, avg_max_dd。
        #     ``n`` 统计夏普比率可参与排名的回测次数，各项统计量均基于这些回测。
        #     ``ruined`` 统计因净值归零而被引擎终止的回测次数，
        #     这些回测没有可参与排名的夏普比率。
        """Compare allocation methods from the allocation stage.

        Parameters
        ----------
        prediction_hash : str, optional
            If provided, restrict the comparison to backtests carrying this
            prediction_hash (full or prefix match). Used by Ch20 to align the
            allocator-heatmap pool to the spine rank-1 carrier so Figure 20.7
            and Table 20.6 read off the same prediction.
        stages : tuple of str, default ``("allocation",)``
            Which backtest stages to include. Ch20 Figure 20.14 / Table 20.6
            isolate the allocator layer and read off ``"allocation"`` only; the
            risk overlay (ch19) is a downstream layer covered in §20.7, so
            folding it in here would credit the allocator with the overlay's
            work. Pass ``"risk_overlay"`` explicitly only for cross-stage views.
        label : str, optional
            Restrict the comparison to one target label. Publication notebooks
            should pass their active label so accumulated sibling-label rows do
            not change the reported allocator ranking.
        prediction_hashes : sequence of str, optional
            Restrict the comparison to prediction sets advanced by the current
            funnel. This excludes accumulated rows from earlier sweeps.

        Returns
        -------
        pl.DataFrame
            Columns: allocator, n, ruined, avg_sharpe, best_sharpe, avg_max_dd.
            ``n`` counts the runs with a rankable Sharpe and every statistic is
            taken over those; ``ruined`` counts the runs the engine stopped at zero
            equity, which carry no Sharpe to rank.
        """
        if not stages:
            return pl.DataFrame()
        placeholders = ", ".join("?" for _ in stages)
        # 按设计，因破产而被引擎终止的回测，其夏普比率为空。
        # 如果像此查询以前那样在 SQL 中丢弃这些行，
        # 每次回测都破产的配置器就会从表中完全消失，
        # 报告也就会把幸存者当作整个总体。这些行应保留
        # 并计入 `ruined`。夏普比率和回撤的统计量只基于未破产的回测，
        # 因此 `avg_max_dd` 是实际测得的回撤
        # 的平均值。
        ruin_select = "bm.ruin" if self._has_metric_column("ruin") else "NULL AS ruin"
        coverage_params: tuple[str, ...] = ()
        coverage_sql = full_coverage_prediction_sql("p", "t", "pm")
        if prediction_hashes:
            coverage_sql = full_coverage_prediction_sql(
                "p",
                "t",
                "pm",
                population_subquery="SELECT value FROM json_each(?)",
            )
            coverage_params = (json.dumps(list(prediction_hashes)),)
        sql = f"""
            SELECT
                b.spec_json,
                t.family,
                t.config_name,
                bm.sharpe,
                bm.max_drawdown,
                {ruin_select}
            FROM backtest_runs b
            JOIN prediction_sets p ON b.prediction_hash = p.prediction_hash
            JOIN training_runs t ON p.training_hash = t.training_hash
            JOIN prediction_metrics pm ON p.prediction_hash = pm.prediction_hash
            JOIN backtest_metrics bm ON bm.backtest_hash = b.backtest_hash
            WHERE b.stage IN ({placeholders})
              AND p.split != 'holdout'
              {excluded_family_sql(self.case_study, "t.family")[0]}
              {coverage_sql}
              AND (bm.num_trades IS NULL OR bm.num_trades > 0)
        """
        params: tuple = (
            *stages,
            *excluded_family_sql(self.case_study, "t.family")[1],
            *coverage_params,
        )
        if prediction_hash:
            sql += " AND b.prediction_hash LIKE ?"
            params = (*params, prediction_hash + "%")
        if label:
            sql += " AND t.label = ?"
            params = (*params, label)
        if prediction_hashes:
            hash_placeholders = ", ".join("?" for _ in prediction_hashes)
            sql += f" AND p.prediction_hash IN ({hash_placeholders})"
            params = (*params, *prediction_hashes)
        df = self._query(sql, params)
        if df.is_empty():
            return df
        df = self._filter_active_models(df)
        if df.is_empty():
            return df

        # 从 spec_json 提取配置器。规格无法解析 → "unknown"，
        # 缺少 allocation 键 → "unknown"。这样，规格中只含风险叠加设置
        # （未显式指定配置器）的 risk_overlay 行就不会被悄然
        # 归入 equal_weight（第 20 章的图 20.7 / 表
        # 20.6 以规格中记载的方法认定配置器，
        # 不采用引擎默认值）。
        def _allocator_from(s: str | None) -> str:
            spec = _parse_spec(s)
            if spec is None:
                return "unknown"
            method = strategy_view(spec).get("allocation", {}).get("method")
            return method if method else "unknown"

        allocators = [_allocator_from(s) for s in df["spec_json"].to_list()]
        df = df.with_columns(pl.Series("allocator", allocators))
        df = df.filter(pl.col("allocator") != "unknown")
        if df.is_empty():
            return df

        # 回撤跌破 -100% 表明账户净值已跌破零，所以无论执行回测的引擎是否
        # 记录了 `ruin`，都可判定这次回测已破产。在引入该列之前写入的注册库中，
        # 只有回撤记录能提供这一证据。
        ruined = (pl.col("ruin") == 1.0) | (pl.col("max_drawdown") <= -1.0)
        rankable = pl.col("sharpe").is_not_null() & ~ruined.fill_null(False)
        return (
            df.group_by("allocator")
            .agg(
                n=rankable.sum(),
                ruined=ruined.fill_null(False).sum(),
                avg_sharpe=pl.col("sharpe").filter(rankable).mean(),
                best_sharpe=pl.col("sharpe").filter(rankable).max(),
                avg_max_dd=pl.col("max_drawdown").filter(rankable).mean(),
            )
            .sort("avg_sharpe", descending=True, nulls_last=True)
        )

    # -----------------------------------------------------------------
    # inspect：单次回测的完整详情
    # -----------------------------------------------------------------

    def inspect(self, backtest_hash: str) -> BacktestDetail:
        # 中文说明
        # 加载单次回测的完整详情。
        #
        # 参数
        # ----------
        # backtest_hash : str
        #     回测哈希值的全值或前缀。
        #
        # 返回值
        # -------
        # BacktestDetail
        """Load full details for a single backtest run.

        Parameters
        ----------
        backtest_hash : str
            Full or prefix of the backtest hash.

        Returns
        -------
        BacktestDetail
        """
        # 支持前缀匹配
        df = self._query(
            """
            SELECT
                b.backtest_hash,
                b.prediction_hash,
                b.stage,
                b.spec_json,
                t.family,
                t.config_name
            FROM backtest_runs b
            JOIN prediction_sets p ON b.prediction_hash = p.prediction_hash
            JOIN training_runs t ON p.training_hash = t.training_hash
            WHERE b.backtest_hash LIKE ?
            LIMIT 1
            """,
            (backtest_hash + "%",),
        )
        if df.is_empty():
            raise KeyError(f"No backtest found matching '{backtest_hash}'")

        row = df.row(0, named=True)
        b_hash = row["backtest_hash"]

        # 加载指标（宽表格式，每列为一项指标）
        metrics_df = self._query(
            "SELECT * FROM backtest_metrics WHERE backtest_hash = ?",
            (b_hash,),
        )
        metrics = {}
        if not metrics_df.is_empty():
            row_dict = metrics_df.row(0, named=True)
            metrics = {
                k: v
                for k, v in row_dict.items()
                if k not in ("backtest_hash", "computed_at") and v is not None
            }

        # 解析规格
        spec = {}
        if row["spec_json"]:
            import contextlib

            with contextlib.suppress(json.JSONDecodeError, TypeError):
                spec = json.loads(row["spec_json"])

        # 文件路径
        bt_dir = self._backtest_dir(b_hash)
        returns_path = bt_dir / "daily_returns.parquet"
        trades_path = bt_dir / "trades.parquet"
        weights_path = bt_dir / "weights.parquet"

        source = None
        if row.get("family"):
            config = row.get("config_name") or "default"
            source = f"{row['family']}/{config}"

        return BacktestDetail(
            backtest_hash=b_hash,
            prediction_hash=row["prediction_hash"],
            stage=row["stage"],
            spec=spec,
            metrics=metrics,
            daily_returns_path=returns_path if returns_path.exists() else None,
            trades_path=trades_path if trades_path.exists() else None,
            weights_path=weights_path if weights_path.exists() else None,
            source=source,
        )

    # -----------------------------------------------------------------
    # progression：给定预测在各阶段的夏普比率
    # -----------------------------------------------------------------

    def progression(
        self,
        prediction_hash: str,
        *,
        universe_filter: str | None | object = _UNSET,
        exit_at_max_days: int | None | object = _UNSET,
    ) -> pl.DataFrame:
        # 中文说明
        # 展示给定预测的夏普比率在各阶段的变化。
        #
        # 按预测哈希值找出各阶段表现最佳的回测，
        # 展示依次加入资金配置、成本和风险叠加措施后，
        # 策略表现如何变化。
        #
        # 参数
        # ----------
        # prediction_hash : str
        #     要在整个流程中跟踪的预测集。
        # universe_filter : str、None 或 _UNSET，可选
        #     若设为字符串，则只保留 ``strategy.signal.universe_filter``
        #     与该字符串匹配的回测（规格中的空值默认按 ``"full"`` 处理，
        #     因此未显式指定 universe_filter 的案例也能匹配）。
        #     若保留默认值 ``_UNSET``，则不进行筛选。
        #     此参数用于限定 sp500_options 的执行范围，
        #     可选全部标的或仅流动性标的。
        # exit_at_max_days : int、None 或 _UNSET，可选
        #     若显式设为 ``None``，则只保留规格中未设置
        #     ``exit_at_max_days`` 的回测（持有至到期，即 HTM 模式）。
        #     若设为整数，则要求精确匹配。若保留默认值 ``_UNSET``，
        #     则不进行筛选。与 ``universe_filter`` 配合使用时，
        #     可将 sp500_options 在所有阶段都锁定到分级方案的同一级，
        #     而不仅限于信号阶段。
        #
        # 返回值
        # -------
        # pl.DataFrame
        #     列：stage, sharpe, cagr, max_drawdown, backtest_hash
        """Show Sharpe progression across stages for a given prediction.

        Finds the best backtest at each stage for this prediction hash
        and shows how performance changes as allocation, costs, and risk
        overlays are added.

        Parameters
        ----------
        prediction_hash : str
            Prediction set to trace through the pipeline.
        universe_filter : str, None, or _UNSET, optional
            If set to a string, restrict to backtests whose
            ``strategy.signal.universe_filter`` matches (defaulting null
            spec entries to ``"full"`` so case studies without an explicit
            universe_filter still match). If left at ``_UNSET`` (default),
            no filter is applied. Used to scope sp500_options to its full
            vs. liquid execution regime.
        exit_at_max_days : int, None, or _UNSET, optional
            If set to ``None`` explicitly, restrict to backtests whose
            spec has no ``exit_at_max_days`` set (HTM regime). If set to
            an integer, match exactly. If left at ``_UNSET`` (default),
            no filter is applied. Together with ``universe_filter`` this
            pins sp500_options to a specific cascade rung across all
            stages, not just the signal stage.

        Returns
        -------
        pl.DataFrame
            Columns: stage, sharpe, cagr, max_drawdown, backtest_hash
        """
        clauses = [
            "b.prediction_hash = ?",
            "b.stage IS NOT NULL",
            "bm.sharpe IS NOT NULL",
            "(bm.num_trades IS NULL OR bm.num_trades > 0)",
        ]
        params: list[object] = [prediction_hash]
        if universe_filter is not _UNSET:
            clauses.append(
                "COALESCE(json_extract(b.spec_json, '$.strategy.signal.universe_filter'), 'full') = ?"
            )
            params.append(universe_filter)
        if exit_at_max_days is not _UNSET:
            if exit_at_max_days is None:
                clauses.append(
                    "json_extract(b.spec_json, '$.strategy.signal.exit_at_max_days') IS NULL"
                )
            else:
                clauses.append(
                    "json_extract(b.spec_json, '$.strategy.signal.exit_at_max_days') = ?"
                )
                params.append(exit_at_max_days)
        where_sql = " AND ".join(clauses)
        df = self._query(
            f"""
            SELECT
                b.stage,
                b.backtest_hash,
                bm.sharpe,
                bm.cagr,
                bm.max_drawdown
            FROM backtest_runs b
            JOIN backtest_metrics bm ON bm.backtest_hash = b.backtest_hash
            WHERE {where_sql}
            ORDER BY bm.sharpe DESC, b.backtest_hash ASC
            """,
            tuple(params),
        )
        if df.is_empty():
            return df

        # 取各阶段最高的夏普比率
        stage_order = {s: i for i, s in enumerate(STAGE_SEQUENCE)}
        best_per_stage = df.sort("sharpe", descending=True).group_by("stage").first()

        # 按流程中的阶段顺序排序
        return (
            best_per_stage.with_columns(
                pl.col("stage").replace_strict(stage_order, default=99).alias("_order")
            )
            .sort("_order")
            .drop("_order")
        )

    # -----------------------------------------------------------------
    # deflated_sharpe：根据注册库数据获取 DSR
    # -----------------------------------------------------------------

    def deflated_sharpe(
        self,
        stage: str = "signal",
        *,
        top_n: int = 20,
        periods_per_year: int = 252,
        prediction_hashes: tuple[str, ...] | list[str] | None = None,
    ) -> pl.DataFrame:
        # 中文说明
        # 给出各变体的夏普比率，并为每个模型族的第一名提供校正选择偏差的 DSR。
        #
        # 每个变体的 PSR（单一策略的表现源于真实能力的概率，
        # 未经多重检验校正）均根据
        # ``daily_returns.parquet`` 即时计算。
        #
        # 用于评估选择偏差的 DSR / RAS / Reality Check / PBO 取自
        # 已持久化的 ``cohort_metrics`` 表（cohort_type='family',
        # leader_hash=backtest_hash）。
        #
        # 计算折减夏普比率时，只有采用实际筛选所涉及的试验次数，结果才有意义。
        # 因此，当 ``prediction_hashes`` 限定排名范围时，只有在已存储的候选组
        # *就是*当前范围内的候选组时，才报告这些列的数值。
        # ``k_variants`` 是计算已存储的校正值时采用的变体数，
        # ``k_variants_scoped`` 是当前范围内的变体数。若两者不一致，选择偏差列置空，
        # 两个计数均保留。这样读者就能看出缺失的校正值原本对应哪个总体，
        # 不会误以为排名第一的变体无需校正。两个计数采用相同的纳入条件，
        # 因为当前范围内的候选组就是通过 ``best`` 统计的。
        # 为保持向后兼容，以下列仍报告基于有效秩的结果：
        # ``deflated_sharpe``、``expected_max_sharpe``、``dsr_pvalue``、
        # ``significant``。这种**基于有效秩（ER）的 DSR**
        # 是库维护者推荐的默认方法。同时列出 ``dsr_mp`` 和
        # ``dsr_raw``，供敏感性分析使用。对于在所属
        # ``(stage, label, family)`` 组内未排在模型族首位的行，
        # 选择偏差列均为 NULL。
        #
        # 返回值
        # -------
        # pl.DataFrame
        #     列：source, sharpe, psr_pvalue, deflated_sharpe,
        #     expected_max_sharpe, dsr_pvalue, significant, is_best,
        #     dsr_mp, dsr_mp_pvalue, dsr_raw, dsr_raw_pvalue, k_variants,
        #     k_variants_scoped, n_trials_effective_er, n_trials_effective_mp, ras_leader,
        #     ras_pvalue, reality_check_pvalue, pbo, family, label。
        """Per-variant Sharpe with selection-bias DSR for family leaders.

        Per-variant PSR (single-strategy probability of skill, no
        multiple-testing correction) is computed on the fly from
        ``daily_returns.parquet``.

        Selection-bias DSR / RAS / Reality Check / PBO come from the
        persisted ``cohort_metrics`` table (cohort_type='family',
        leader_hash=backtest_hash).

        A deflated Sharpe is only meaningful against the trial count of the
        selection actually performed, so when ``prediction_hashes`` scopes
        the ranking these columns are reported only where the persisted
        cohort *is* the scoped cohort. ``k_variants`` is the count the stored
        correction was computed over and ``k_variants_scoped`` is the count
        in hand; where they disagree the selection-bias columns are null and
        both counts are kept, so a reader sees which population the missing
        correction belonged to rather than a leader that appears to need
        none. The counts are built by the same eligibility rule, since the
        scoped cohort is measured with ``best`` itself. Backward-compatible columns
        ``deflated_sharpe``, ``expected_max_sharpe``, ``dsr_pvalue``,
        ``significant`` carry the **effective-rank (ER) DSR** — the
        library maintainer's recommended default. ``dsr_mp`` and
        ``dsr_raw`` are surfaced alongside for sensitivity. Rows that
        are not the family leader for their ``(stage, label, family)``
        have NULL selection-bias columns.

        Returns
        -------
        pl.DataFrame
            Columns: source, sharpe, psr_pvalue, deflated_sharpe,
            expected_max_sharpe, dsr_pvalue, significant, is_best,
            dsr_mp, dsr_mp_pvalue, dsr_raw, dsr_raw_pvalue, k_variants,
            k_variants_scoped, n_trials_effective_er, n_trials_effective_mp, ras_leader,
            ras_pvalue, reality_check_pvalue, pbo, family, label.
        """
        from ml4t.diagnostic.evaluation.stats import deflated_sharpe_ratio

        top = self.best(stage=stage, top_n=top_n, prediction_hashes=prediction_hashes)
        if top.is_empty():
            return pl.DataFrame()

        # 通过 `best` 统计限定范围内每个 (family, label) 候选组的大小，
        # 使覆盖度、模型族排除和无交易回测筛选规则各执行一次。
        # `top_n` 只限制展示的行数，不限制参与筛选的候选组，
        # 因此这里再次读取所有匹配行，而不对 `top` 做分组统计。
        scoped_k: dict[tuple[str, str], int] = {}
        scoped_digest: dict[tuple[str, str], str] = {}
        if prediction_hashes:
            cohort = self.best(stage=stage, top_n=0, prediction_hashes=prediction_hashes)
            if not cohort.is_empty():
                grouped = cohort.group_by("family", "label").agg(
                    n=pl.len(), members=pl.col("backtest_hash")
                )
                for row in grouped.iter_rows(named=True):
                    key = (row["family"], row["label"])
                    scoped_k[key] = row["n"]
                    scoped_digest[key] = cohort_member_digest(row["members"])

        per_variant_psr: dict[str, float | None] = {}
        for row in top.iter_rows(named=True):
            b_hash = row["backtest_hash"]
            returns_path = self._backtest_dir(b_hash) / "daily_returns.parquet"
            if not returns_path.exists():
                per_variant_psr[b_hash] = None
                continue
            ret_df = pl.read_parquet(returns_path)
            if "daily_return" not in ret_df.columns:
                per_variant_psr[b_hash] = None
                continue
            arr = ret_df["daily_return"].to_numpy()
            if np.std(arr, ddof=1) <= 1e-10:
                per_variant_psr[b_hash] = None
                continue
            try:
                psr = deflated_sharpe_ratio([arr], periods_per_year=periods_per_year)
                per_variant_psr[b_hash] = float(psr.p_value)
            except Exception:  # pragma: no cover
                per_variant_psr[b_hash] = None

        hashes = top["backtest_hash"].to_list()
        placeholders = ",".join("?" for _ in hashes)
        cm = self._query(
            f"""
            SELECT leader_hash, k_variants, member_digest,
                   n_trials_effective_mp, n_trials_effective_er,
                   dsr_raw, dsr_raw_pvalue,
                   dsr_mp,  dsr_mp_pvalue,
                   dsr_er,  dsr_er_pvalue, expected_max_sharpe_er,
                   ras_leader, ras_pvalue,
                   reality_check_pvalue, pbo
            FROM cohort_metrics
            WHERE cohort_type = 'family' AND stage = ?
              AND leader_hash IN ({placeholders})
            """,
            (stage, *hashes),
        )
        cm_by_hash: dict[str, dict] = {}
        if not cm.is_empty():
            for r in cm.iter_rows(named=True):
                cm_by_hash[r["leader_hash"]] = r

        def _round(x, n=4):
            return round(x, n) if x is not None else None

        rows = []
        for r in top.iter_rows(named=True):
            b_hash = r["backtest_hash"]
            cmr = cm_by_hash.get(b_hash)
            is_leader = cmr is not None
            key = (r["family"], r["label"])
            k_scoped = scoped_k.get(key) if prediction_hashes else None
            # 校正值仅适用于已存储的候选组与实际排名的候选组相同的情况，判定依据是
            # 成员本身，而非成员数量。用一个现役成员替换一个已停用成员不会改变
            # `k_variants`，仅比较数量就会把校正值错误地用于
            # 计算它时并未采用的候选组。在开始保存 `member_digest` 之前写入的行，
            # 该字段为空，因此仍退回到比较数量。这至少能识别只删除变体而未添加变体的
            # 范围缩减。生成这些行的程序首次重新运行后，
            # 便不再需要依靠数量来判断。
            applies = is_leader and (
                not prediction_hashes
                or (
                    cmr["member_digest"] == scoped_digest.get(key)
                    if cmr["member_digest"]
                    else cmr["k_variants"] == k_scoped
                )
            )
            dsr_er_p = cmr["dsr_er_pvalue"] if applies else None
            rows.append(
                {
                    "source": r["source"],
                    "family": r["family"],
                    "label": r["label"],
                    "sharpe": _round(r["sharpe"]),
                    "psr_pvalue": _round(per_variant_psr.get(b_hash)),
                    "deflated_sharpe": _round(cmr["dsr_er"]) if applies else None,
                    "expected_max_sharpe": _round(cmr["expected_max_sharpe_er"])
                    if applies
                    else None,
                    "dsr_pvalue": _round(dsr_er_p),
                    "significant": (dsr_er_p is not None and dsr_er_p < 0.05) if applies else None,
                    "is_best": is_leader,
                    "dsr_mp": _round(cmr["dsr_mp"]) if applies else None,
                    "dsr_mp_pvalue": _round(cmr["dsr_mp_pvalue"]) if applies else None,
                    "dsr_raw": _round(cmr["dsr_raw"]) if applies else None,
                    "dsr_raw_pvalue": _round(cmr["dsr_raw_pvalue"]) if applies else None,
                    "k_variants": cmr["k_variants"] if is_leader else None,
                    "k_variants_scoped": k_scoped,
                    "n_trials_effective_er": _round(cmr["n_trials_effective_er"], 1)
                    if applies
                    else None,
                    "n_trials_effective_mp": _round(cmr["n_trials_effective_mp"], 1)
                    if applies
                    else None,
                    "ras_leader": _round(cmr["ras_leader"]) if applies else None,
                    "ras_pvalue": _round(cmr["ras_pvalue"]) if applies else None,
                    "reality_check_pvalue": _round(cmr["reality_check_pvalue"])
                    if applies
                    else None,
                    "pbo": _round(cmr["pbo"]) if applies else None,
                }
            )
        return pl.DataFrame(rows).sort("sharpe", descending=True, nulls_last=True)

    # -----------------------------------------------------------------
    # cost_sensitivity：基于注册库数据的盈亏平衡分析
    # -----------------------------------------------------------------

    def cost_sensitivity(
        self,
        *,
        prediction_hash: str | None = None,
        backtest_hashes: Iterable[str] | None = None,
    ) -> pl.DataFrame:
        # 中文说明
        # 从 cost_sensitivity 阶段加载成本敏感性分析结果。
        #
        # 只返回以基点计费的结果（``commission.model='percentage'``）。
        # 按股计费的记录中，``commission.rate=0`` 且 ``slippage.rate=0``，因此
        # 按公式算出的 ``cost_bps`` 必然为 0。如果也返回这些记录，
        # 它们就会堆叠在基点轴的原点。需要同时绘制两种计费方式的 notebook 必须
        # 直接查询登记库（做法见 ``etfs/16_costs.py::load_cost_rows``
        # ）。
        #
        # 参数
        # ----------
        # prediction_hash : str，可选
        #     若提供此参数，则只选取该预测对应的成本记录。如果案例研究
        #     固定使用某个预测集（如 nasdaq 在计入成本后仍可行的集成预测），
        #     就必须将范围限定为该预测集，以免把用于演示成本如何抵消全投资范围策略收益的
        #     记录混入主要结果。
        # backtest_hashes : str 的可迭代对象，可选
        #     若提供此参数，则只选取明确指定的成本记录。一个预测集可以对应
        #     多个策略配置。即使某一代配置已被取代，其记录仍保留在登记库中，
        #     且预测哈希值与新一代相同。例如，在
        #     us_firm_characteristics 中，已停用的 ``walk_forward_v2`` 共形预测参数扫描
        #     及其替代版本 ``walk_forward_v3`` 就共用同一预测哈希值。
        #     此时若只按预测限定范围，就会把两代结果画成一条曲线。
        #     如果曲线必须只描述一种策略，请传入该次参数扫描登记的
        #     回测哈希值。
        #
        # 返回值
        # -------
        # pl.DataFrame
        #     列：cost_bps, sharpe, max_drawdown, allocator
        """Load cost sensitivity results from the cost_sensitivity stage.

        Only the bps (``commission.model='percentage'``) regime is returned;
        per-share rows have ``commission.rate=0`` and ``slippage.rate=0`` so
        their derived ``cost_bps`` is mechanically 0 and would otherwise pile
        up on the bps-axis origin. Notebooks rendering both regimes must
        query the registry directly (see ``etfs/16_costs.py::load_cost_rows``
        for the pattern).

        Parameters
        ----------
        prediction_hash : str, optional
            When provided, restrict to cost rows on this prediction. Case
            studies with a pinned carrier (e.g. nasdaq's cost-feasible
            ensemble) must scope to the carrier so the full-universe
            cost-defeat demonstration rows do not pool into the headline.
        backtest_hashes : iterable of str, optional
            When provided, restrict to exactly these cost rows. A prediction is
            not a strategy: several configurations share one prediction set, and
            a superseded generation stays in the registry under the same
            prediction hash as the one that replaced it - on
            us_firm_characteristics the retired ``walk_forward_v2`` conformal
            sweep and its ``walk_forward_v3`` replacement both do. Scoping by
            prediction then draws two generations as one curve. Pass the hashes
            the sweep registered when the curve must describe one strategy.

        Returns
        -------
        pl.DataFrame
            Columns: cost_bps, sharpe, max_drawdown, allocator
        """
        pred_clause = "" if prediction_hash is None else " AND b.prediction_hash = ?"
        params: tuple = () if prediction_hash is None else (prediction_hash,)
        hash_clause = ""
        if backtest_hashes is not None:
            selected = tuple(dict.fromkeys(backtest_hashes))
            if not selected:
                # 选择为空时，曲线也应为空。如果继续执行而不加筛选子句，
                # 就会返回登记库中的所有成本记录。
                return pl.DataFrame()
            hash_clause = f" AND b.backtest_hash IN ({', '.join('?' for _ in selected)})"
            params = params + selected
        df = self._query(
            f"""
            SELECT
                b.spec_json,
                bm.sharpe,
                bm.max_drawdown
            FROM backtest_runs b
            JOIN backtest_metrics bm ON bm.backtest_hash = b.backtest_hash
            WHERE b.stage = 'cost_sensitivity'
              AND bm.sharpe IS NOT NULL
              AND (bm.num_trades IS NULL OR bm.num_trades > 0)
              AND json_extract(b.spec_json, '$.backtest_config.commission.model') = 'percentage'
              {pred_clause}{hash_clause}
            """,
            params,
        )
        if df.is_empty():
            return df
        df = self._filter_active_models(df)
        if df.is_empty():
            return df

        # 从配置中提取 cost_bps 和 allocator
        rows = []
        for spec_str, sharpe, max_dd in zip(
            df["spec_json"].to_list(),
            df["sharpe"].to_list(),
            df["max_drawdown"].to_list(),
            strict=False,
        ):
            spec = _parse_spec(spec_str) or {}
            costs = cost_view(spec)
            cost_bps = costs.get("commission_bps", 0) + costs.get("slippage_bps", 0)
            allocator = strategy_view(spec).get("allocation", {}).get("method", "equal_weight")
            rows.append(
                {
                    "cost_bps": cost_bps,
                    "sharpe": sharpe,
                    "max_drawdown": max_dd,
                    "allocator": allocator,
                }
            )

        return pl.DataFrame(rows).sort("cost_bps")

    # -----------------------------------------------------------------
    # risk_impact：根据登记库记录比较风险叠加方案
    # -----------------------------------------------------------------

    def risk_impact(
        self,
        *,
        prediction_hash: str | None = None,
        prediction_hashes: tuple[str, ...] | list[str] | None = None,
        parents: Iterable[tuple[str, str, object]] | None = None,
    ) -> pl.DataFrame:
        # 中文说明
        # 加载风险叠加结果，并以各方案实际修改的基准配置为参照，计算各自的影响。
        #
        # 参数
        # ----------
        # prediction_hash : str，可选
        #     若提供此参数，则只选取该预测对应的风险叠加记录。
        #     如果案例研究固定使用某个预测集（如 nasdaq 在计入成本后仍可行的
        #     集成预测），就必须限定为该预测集，以免把全投资范围的风险叠加
        #     演示记录混入主要结果。
        # prediction_hashes : str 序列，可选
        #     只选取应用于这些预测的叠加方案。每个叠加方案修改一种资产配置，
        #     因此，若混入调用方未纳入参数扫描的预测所对应的叠加方案，
        #     就会用调用方从未构建的策略来评估规则。
        # parents : (prediction_hash, allocator, top_k) 元组序列，可选
        #     只选取基于这些资产配置规格的叠加方案。一个预测只有一个资产配置*阶段*，
        #     却有多个可供叠加的*父配置*，各父配置由配置方法和 ``top_k`` 区分。
        #     若仅按预测筛选，调用方未选入下一阶段的组合所对应的叠加方案也会入选，
        #     甚至可能排在报告前列。``top_k`` 按配置中实际填写的值比较，
        #     因此 ``None`` 只匹配未指定
        #     ``top_k`` 的配置，不会匹配所有配置。
        #
        # 返回值
        # -------
        # pl.DataFrame
        #     列：risk_name, risk_type, sharpe, max_drawdown, num_trades,
        #     risk_triggers, allocator, prediction_hash, baseline_sharpe,
        #     sharpe_delta
        #
        # 每个叠加方案的 ``baseline_sharpe`` 是其所作用的资产配置在未叠加时的夏普比率，
        # 按 ``(prediction_hash,
        # allocator)`` 匹配。如果统一采用整个登记库的最大值，大多数叠加方案就会
        # 与其并未修改的策略相比。这样一来，仅仅因为另一项预测的资产配置表现更好，
        # 某个叠加方案就可能显得大幅拉低了夏普比率。
        """Load risk overlay results and compute impact vs the baseline each one modified.

        Parameters
        ----------
        prediction_hash : str, optional
            When provided, restrict to risk-overlay rows on this prediction.
            Case studies with a pinned carrier (e.g. nasdaq's cost-feasible
            ensemble) must scope to the carrier so the full-universe overlay
            demonstration rows do not pool into the headline.
        prediction_hashes : sequence of str, optional
            Restrict to overlays on these predictions. An overlay is a change to
            one allocation, so pooling overlays from predictions the caller did
            not sweep measures rules against strategies it never built.
        parents : sequence of (prediction_hash, allocator, top_k), optional
            Restrict to overlays sitting on these allocation specifications. A
            prediction has one allocation *stage* and several allocation *parents*,
            distinguished by allocator and ``top_k``; scoping on the prediction
            alone admits overlays on combinations the caller did not advance, and
            those can rank among the reported leaders. ``top_k`` is compared as
            written in the spec, so ``None`` matches a spec that carries no
            ``top_k`` rather than matching everything.

        Returns
        -------
        pl.DataFrame
            Columns: risk_name, risk_type, sharpe, max_drawdown, num_trades,
            risk_triggers, allocator, prediction_hash, baseline_sharpe,
            sharpe_delta

        Each overlay's ``baseline_sharpe`` is the no-overlay Sharpe of the
        allocation it was applied to, matched on ``(prediction_hash,
        allocator)``. One registry-wide maximum would measure most overlays
        against a strategy they did not modify, so an overlay could appear to
        destroy Sharpe purely because a different prediction allocated better.
        """
        pred_clause = ""
        pred_params: tuple = ()
        if prediction_hash is not None:
            pred_clause = " AND b.prediction_hash = ?"
            pred_params = (prediction_hash,)
        elif prediction_hashes:
            pred_clause = " AND b.prediction_hash IN (SELECT value FROM json_each(?))"
            pred_params = (json.dumps(list(prediction_hashes)),)
        # 在引擎开始统计触发次数之前写入的登记库没有这一列，
        # 因此无法从中得知触发次数。
        triggers_select = (
            "bm.risk_triggers"
            if self._has_metric_column("risk_triggers")
            else "NULL AS risk_triggers"
        )
        df = self._query(
            f"""
            SELECT
                b.spec_json,
                b.prediction_hash,
                t.family,
                t.config_name,
                bm.sharpe,
                bm.max_drawdown,
                bm.num_trades,
                {triggers_select}
            FROM backtest_runs b
            JOIN prediction_sets p ON b.prediction_hash = p.prediction_hash
            JOIN training_runs t ON p.training_hash = t.training_hash
            JOIN backtest_metrics bm ON bm.backtest_hash = b.backtest_hash
            WHERE b.stage = 'risk_overlay'
              {excluded_family_sql(self.case_study, "t.family")[0]}
              AND bm.sharpe IS NOT NULL
              AND (bm.num_trades IS NULL OR bm.num_trades > 0)
              {pred_clause}
            """,
            tuple(excluded_family_sql(self.case_study, "t.family")[1]) + pred_params,
        )
        if df.is_empty():
            return df
        df = self._filter_active_models(df)
        if df.is_empty():
            return df

        rows = []
        for spec_str, pred_h, sharpe, max_dd, trades, triggers in zip(
            df["spec_json"].to_list(),
            df["prediction_hash"].to_list(),
            df["sharpe"].to_list(),
            df["max_drawdown"].to_list(),
            df["num_trades"].to_list(),
            df["risk_triggers"].to_list(),
            strict=False,
        ):
            spec = _parse_spec(spec_str) or {}
            risk = strategy_view(spec).get("risk", {})
            risk_name = risk.get("name", "unknown")

            # 确定风险类型
            pos_rules = risk.get("position_rules", [])
            port_limits = risk.get("portfolio_limits", [])
            if risk_name == "baseline":
                risk_type = "baseline"
            elif pos_rules:
                risk_type = pos_rules[0].get("type", "unknown")
            elif port_limits:
                risk_type = port_limits[0].get("type", "unknown")
            else:
                risk_type = "unknown"

            rows.append(
                {
                    "risk_name": risk_name,
                    "risk_type": risk_type,
                    "sharpe": sharpe,
                    "max_drawdown": max_dd,
                    "num_trades": trades,
                    # 风险控制措施实际触发的次数。0 表示已启用该叠加方案，
                    # 但从未触发。NULL 表示引擎未统计该次回测的触发次数，
                    # 触发日志启用前登记的所有记录都属于这种情况。
                    # 即使夏普比率和交易次数都相同，
                    # 仅凭这些也无法断定属于哪种情况。
                    "risk_triggers": triggers,
                    "prediction_hash": pred_h,
                    "allocator": strategy_view(spec)
                    .get("allocation", {})
                    .get("method", "equal_weight"),
                    "top_k": strategy_view(spec).get("signal", {}).get("top_k"),
                }
            )

        result = pl.DataFrame(rows)
        if parents is not None:
            wanted = {(str(h), str(a), k) for h, a, k in parents}
            result = result.filter(
                pl.struct("prediction_hash", "allocator", "top_k").map_elements(
                    lambda r: (r["prediction_hash"], r["allocator"], r["top_k"]) in wanted,
                    return_dtype=pl.Boolean,
                )
            )
            if result.is_empty():
                return result

        # 计算评估叠加方案的基准，即未叠加时的夏普比率。
        # 在整个登记库范围内比较（未固定预测）时，基准是资产配置阶段的最高
        # 夏普比率，这对应于在资产配置之上应用叠加方案的常规流程。
        # 若比较固定使用某个预测集（如 nasdaq 信号阶段的槽位集成预测，
        # 它没有资产配置阶段），则从该预测集自身的信号和资产配置记录中
        # 取未叠加时的夏普比率作为基准。如果仍取整个登记库中
        # 资产配置阶段的最大值，得到的就会是一个无关的、
        # 覆盖整个投资范围的策略。
        baseline_stage_clause = (
            "b.stage = 'allocation'"
            if prediction_hash is None
            else "b.stage IN ('signal', 'allocation')"
        )
        baseline_df = self._query(
            f"""
            SELECT
                bm.sharpe,
                b.prediction_hash,
                b.spec_json,
                t.family,
                t.config_name
            FROM backtest_metrics bm
            JOIN backtest_runs b ON bm.backtest_hash = b.backtest_hash
            JOIN prediction_sets p ON b.prediction_hash = p.prediction_hash
            JOIN training_runs t ON p.training_hash = t.training_hash
            WHERE {baseline_stage_clause}
              {excluded_family_sql(self.case_study, "t.family")[0]}
              {pred_clause}
            """,
            tuple(excluded_family_sql(self.case_study, "t.family")[1]) + pred_params,
        )
        baseline_df = self._filter_active_models(baseline_df)

        if baseline_df.is_empty():
            return result.with_columns(
                pl.lit(None).cast(pl.Float64).alias("baseline_sharpe"),
                pl.lit(None).cast(pl.Float64).alias("sharpe_delta"),
            ).sort("sharpe", descending=True)

        # 叠加方案的父回测使用相同的预测、相同的配置方法和相同的持仓集中度，且未应用叠加方案。
        # 这三个条件缺一不可。如果统一使用整个登记库的最大值，就会把各方案自身的资产配置
        # 与库中最佳资产配置之间的差距归因于叠加方案。如果省略 `top_k`，
        # 多个不同的父回测仍会共用一个键，取其中的最大值并不能确定
        # 该叠加方案实际修改的是哪次回测。
        parents = (
            baseline_df.with_columns(
                pl.col("spec_json")
                .map_elements(
                    lambda js: (
                        strategy_view(_parse_spec(js) or {})
                        .get("allocation", {})
                        .get("method", "equal_weight")
                    ),
                    return_dtype=pl.String,
                )
                .alias("allocator"),
                pl.col("spec_json")
                .map_elements(
                    lambda js: strategy_view(_parse_spec(js) or {}).get("signal", {}).get("top_k"),
                    return_dtype=pl.Int64,
                )
                .alias("top_k"),
            )
            .group_by("prediction_hash", "allocator", "top_k")
            .agg(pl.col("sharpe").max().alias("baseline_sharpe"))
        )
        result = result.join(parents, on=["prediction_hash", "allocator", "top_k"], how="left")
        result = result.with_columns(
            (pl.col("sharpe") - pl.col("baseline_sharpe")).alias("sharpe_delta")
        )
        return result.sort("sharpe", descending=True)

    # -----------------------------------------------------------------
    # fold_performance：各折的回测指标
    # -----------------------------------------------------------------

    def fold_performance(self, backtest_hash: str) -> pl.DataFrame:
        # 中文说明
        # 一次回测在各折上的指标（夏普比率、max_dd 等）。
        #
        # 参数
        # ----------
        # backtest_hash : str
        #     回测哈希值的完整字符串或前缀。
        #
        # 返回值
        # -------
        # pl.DataFrame
        #     列：fold_id, sharpe, cagr, max_drawdown, volatility,
        #     total_return, n_days, ...
        """Per-fold backtest metrics (Sharpe, max_dd, etc.) for one backtest.

        Parameters
        ----------
        backtest_hash : str
            Full or prefix of the backtest hash.

        Returns
        -------
        pl.DataFrame
            Columns: fold_id, sharpe, cagr, max_drawdown, volatility,
            total_return, n_days, ...
        """
        df = self._query(
            """
            SELECT *
            FROM backtest_fold_metrics
            WHERE backtest_hash LIKE ?
            ORDER BY fold_id
            """,
            (backtest_hash + "%",),
        )
        if df.is_empty():
            return df

        # 删除内部列，数据已采用宽表格式
        drop_cols = [c for c in ["backtest_hash", "computed_at"] if c in df.columns]
        if drop_cols:
            df = df.drop(drop_cols)
        return df.sort("fold_id")

    # -----------------------------------------------------------------
    # ic_sharpe_scatter：各折的 IC 与回测夏普比率之间的关系
    # -----------------------------------------------------------------

    def ic_sharpe_scatter(
        self,
        stage: str = "signal",
        *,
        top_n: int = 10,
    ) -> pl.DataFrame:
        # 中文说明
        # 按折关联预测 IC 与回测夏普比率。
        #
        # 这样可以实证检验主动管理基本定律：将每一折的 IC
        # 与实际夏普比率绘成散点图，观察较好的预测是否
        # 带来较高的投资组合收益率。
        #
        # 参数
        # ----------
        # stage : str
        #     用于筛选回测的流程阶段。
        # top_n : int
        #     要纳入的排名靠前的回测数量（按整体夏普比率排名）。
        #
        # 返回值
        # -------
        # pl.DataFrame
        #     列：source, fold_id, ic, sharpe, cagr, max_drawdown
        """Join prediction IC per fold with backtest Sharpe per fold.

        This enables the empirical fundamental law test: plotting IC
        against realized Sharpe at the fold level to see whether
        better predictions produce better portfolio returns.

        Parameters
        ----------
        stage : str
            Pipeline stage to filter backtests.
        top_n : int
            Number of top backtests (by headline Sharpe) to include.

        Returns
        -------
        pl.DataFrame
            Columns: source, fold_id, ic, sharpe, cagr, max_drawdown
        """
        # 获取本阶段排名靠前的回测
        top = self.best(stage=stage, top_n=top_n)
        if top.is_empty():
            return pl.DataFrame()

        rows = []
        for row in top.iter_rows(named=True):
            b_hash = row["backtest_hash"]
            p_hash = row["prediction_hash"]
            source = row.get("source", b_hash[:8])

            # 获取各折的回测指标（宽表格式）
            bt_wide = self._query(
                """
                SELECT *
                FROM backtest_fold_metrics
                WHERE backtest_hash = ?
                """,
                (b_hash,),
            )
            if bt_wide.is_empty():
                continue

            # 删除内部列
            drop_cols = [c for c in ["backtest_hash", "computed_at"] if c in bt_wide.columns]
            if drop_cols:
                bt_wide = bt_wide.drop(drop_cols)

            # 获取各折的预测指标（IC），采用宽表格式
            pred_folds = self._query(
                """
                SELECT fold_id, ic
                FROM fold_metrics
                WHERE prediction_hash = ?
                """,
                (p_hash,),
            )

            if pred_folds.is_empty():
                continue

            ic_df = pred_folds.select("fold_id", "ic")

            joined = bt_wide.join(ic_df, on="fold_id", how="left")
            joined = joined.with_columns(pl.lit(source).alias("source"))
            rows.append(joined)

        if not rows:
            return pl.DataFrame()

        result = pl.concat(rows, how="diagonal")

        # 选取核心列（其他列也可用，但相对次要）
        cols = ["source", "fold_id"]
        for c in ["ic", "sharpe", "cagr", "max_drawdown", "volatility", "n_days"]:
            if c in result.columns:
                cols.append(c)

        return result.select(cols).sort("source", "fold_id")

    # -----------------------------------------------------------------
    # backfill_fold_metrics：为已有回测计算各折指标
    # -----------------------------------------------------------------

    def backfill_fold_metrics(
        self,
        stage: str = "signal",
        *,
        label: str,
        limit: int = 0,
    ) -> int:
        # 中文说明
        # 为已有回测计算并存储各折指标。
        #
        # 在指定阶段查找已有 daily_returns.parquet
        # 但在 backtest_fold_metrics 中尚无记录的回测，然后计算并登记
        # 这些回测在各折上的绩效指标。
        #
        # 参数
        # ----------
        # stage : str
        #     要回填指标的流程阶段。
        # label : str
        #     必填的标签名称，用于筛选记录和计算各折的边界。
        # limit : int
        #     最多处理的回测数量（0 = 全部）。
        #
        # 返回值
        # -------
        # int
        #     已回填指标的回测数量。
        """Compute and store fold metrics for existing backtests.

        Finds backtests at the given stage that have daily_returns.parquet
        but no entries in backtest_fold_metrics, then computes and registers
        fold-level performance metrics.

        Parameters
        ----------
        stage : str
            Pipeline stage to backfill.
        label : str
            Required label name for both row selection and fold boundary computation.
        limit : int
            Max backtests to process (0 = all).

        Returns
        -------
        int
            Number of backtests backfilled.
        """
        from case_studies.utils.registry import (
            compute_backtest_fold_metrics,
            register_backtest_fold_metrics,
        )

        # 查找尚无分折指标的回测
        df = self._query(
            """
            SELECT b.backtest_hash
            FROM backtest_runs b
            JOIN prediction_sets p ON b.prediction_hash = p.prediction_hash
            JOIN training_runs t ON p.training_hash = t.training_hash
            WHERE b.stage = ?
              AND t.label = ?
              AND b.backtest_hash NOT IN (
                  SELECT DISTINCT backtest_hash FROM backtest_fold_metrics
              )
            """,
            (stage, label),
        )
        if df.is_empty():
            return 0

        hashes = df["backtest_hash"].to_list()

        count = 0
        for b_hash in hashes:
            if limit > 0 and count >= limit:
                break

            returns_path = self._backtest_dir(b_hash) / "daily_returns.parquet"
            if not returns_path.exists():
                continue

            daily_ret = pl.read_parquet(returns_path)
            fold_m = compute_backtest_fold_metrics(daily_ret, self.case_study, label=label)
            if fold_m:
                register_backtest_fold_metrics(self.case_study, b_hash, fold_m)
                count += 1

        return count

    # -----------------------------------------------------------------
    # search_context：指定阶段的分布统计量
    # -----------------------------------------------------------------

    def search_context(
        self,
        stage: str = "signal",
        *,
        prediction_hashes: tuple[str, ...] | list[str] | None = None,
    ) -> dict[str, Any]:
        # 中文说明
        # 指定阶段所有回测的分布统计量。
        #
        # 用于量化搜索风险：与整次参数扫描的结果相比，
        # 排名第一的回测究竟有多突出？
        #
        # 参数
        # ----------
        # prediction_hashes : str 序列，可选
        #     将参数扫描范围限定为这些预测标识对应的预测。这样，试验次数和
        #     用来衡量第一名表现的分布都对应于实际筛选出候选名单的
        #     那批试验。
        #
        # 返回值
        # -------
        # dict
        #     键：total, median_sharpe, mean_sharpe, p90_sharpe,
        #     champion_sharpe, champion_source, champion_percentile,
        #     pct_positive
        """Distribution statistics for all backtests at a stage.

        Quantifies search risk: how exceptional is the champion relative
        to the full sweep?

        Parameters
        ----------
        prediction_hashes : sequence of str, optional
            Restrict the sweep to these prediction identities. The trial count and the
            distribution the champion is placed in are then the ones the shortlist was
            actually drawn from.

        Returns
        -------
        dict
            Keys: total, median_sharpe, mean_sharpe, p90_sharpe,
            champion_sharpe, champion_source, champion_percentile,
            pct_positive
        """
        scope_sql = ""
        scope_params: tuple[str, ...] = ()
        coverage_sql = full_coverage_prediction_sql("p", "t", "pm")
        if prediction_hashes is not None:
            placeholders = ", ".join("?" for _ in prediction_hashes)
            scope_sql = f" AND p.prediction_hash IN ({placeholders})"
            coverage_sql = full_coverage_prediction_sql(
                "p",
                "t",
                "pm",
                population_subquery="SELECT value FROM json_each(?)",
            )
            scope_params = (json.dumps(list(prediction_hashes)), *prediction_hashes)
        df = self._query(
            f"""
            SELECT
                bm.sharpe,
                t.family || '/' || COALESCE(t.config_name, 'default') AS source
            FROM backtest_metrics bm
            JOIN backtest_runs b ON bm.backtest_hash = b.backtest_hash
            JOIN prediction_sets p ON b.prediction_hash = p.prediction_hash
            JOIN training_runs t ON p.training_hash = t.training_hash
            JOIN prediction_metrics pm ON p.prediction_hash = pm.prediction_hash
            WHERE b.stage = ?
              AND p.split != 'holdout'
              {coverage_sql}
              AND bm.sharpe IS NOT NULL
              AND (bm.num_trades IS NULL OR bm.num_trades > 0)
              {scope_sql}
            """,
            (stage, *scope_params),
        )
        if df.is_empty():
            return {}

        sharpes = df["sharpe"].to_numpy()
        best_idx = int(np.argmax(sharpes))

        return {
            "total": len(sharpes),
            "median_sharpe": float(np.median(sharpes)),
            "mean_sharpe": float(np.mean(sharpes)),
            "p90_sharpe": float(np.percentile(sharpes, 90)),
            "champion_sharpe": float(sharpes[best_idx]),
            "champion_source": df["source"][best_idx],
            "champion_percentile": float((sharpes <= sharpes[best_idx]).sum() / len(sharpes) * 100),
            "pct_positive": float((sharpes > 0).sum() / len(sharpes) * 100),
        }

    # -----------------------------------------------------------------
    # champion_lineage：固定预测后贯穿所有阶段的路径
    # -----------------------------------------------------------------

    def champion_lineage(self, prediction_hash: str) -> dict[str, dict]:
        # 中文说明
        # 固定预测后，沿信号 -> 资产配置 -> 成本 -> 风险各阶段追踪结果。
        #
        # 对每个阶段，返回指定预测哈希值
        # ``prediction_hash`` 对应的最佳回测，并附上配置中的注释字段（allocator, top_k,
        # cost_bps, risk_type）。
        #
        # 返回值
        # -------
        # dict[str, dict]
        #     以阶段为键。每个值包含 sharpe, cagr, max_drawdown,
        #     backtest_hash 以及该阶段特有的字段。
        """Locked path through signal -> allocation -> cost -> risk.

        For each stage, returns the BEST backtest for this specific
        ``prediction_hash`` with spec annotations (allocator, top_k,
        cost_bps, risk_type).

        Returns
        -------
        dict[str, dict]
            Keyed by stage. Each value has: sharpe, cagr, max_drawdown,
            backtest_hash, plus stage-specific fields.
        """
        df = self._query(
            """
            SELECT
                b.stage,
                b.backtest_hash,
                b.spec_json,
                bm.sharpe,
                bm.cagr,
                bm.max_drawdown,
                bm.volatility,
                bm.total_return
            FROM backtest_runs b
            JOIN backtest_metrics bm ON bm.backtest_hash = b.backtest_hash
            WHERE b.prediction_hash = ?
              AND b.stage IS NOT NULL
              AND bm.sharpe IS NOT NULL
              AND (bm.num_trades IS NULL OR bm.num_trades > 0)
            ORDER BY bm.sharpe DESC, b.backtest_hash ASC
            """,
            (prediction_hash,),
        )
        if df.is_empty():
            return {}

        result: dict[str, dict] = {}
        stage_order = list(STAGE_SEQUENCE)

        for stage_name in stage_order:
            stage_df = df.filter(pl.col("stage") == stage_name)
            if stage_df.is_empty():
                continue

            row = stage_df.row(0, named=True)
            entry: dict[str, Any] = {
                "sharpe": row["sharpe"],
                "cagr": row["cagr"],
                "max_drawdown": row["max_drawdown"],
                "volatility": row["volatility"],
                "total_return": row["total_return"],
                "backtest_hash": row["backtest_hash"],
            }

            # 从 spec_json 中提取该阶段特有的注释字段
            spec = {}
            if row["spec_json"]:
                import contextlib

                with contextlib.suppress(json.JSONDecodeError, TypeError):
                    spec = json.loads(row["spec_json"])
            strategy = strategy_view(spec)

            if stage_name == "signal":
                entry["signal_method"] = strategy.get("signal", {}).get("method", "")
                entry["top_k"] = strategy.get("signal", {}).get("top_k", None)
            elif stage_name == "allocation":
                entry["allocator"] = strategy.get("allocation", {}).get("method", "")
                entry["top_k"] = strategy.get("signal", {}).get("top_k", None)
            elif stage_name == "cost_sensitivity":
                costs = cost_view(spec)
                entry["cost_bps"] = costs.get("commission_bps", 0) + costs.get("slippage_bps", 0)
                entry["allocator"] = strategy.get("allocation", {}).get("method", "")
            elif stage_name == "risk_overlay":
                risk = strategy.get("risk", {})
                entry["risk_name"] = risk.get("name", "")
                pos_rules = risk.get("position_rules", [])
                entry["risk_type"] = pos_rules[0].get("type", "") if pos_rules else ""

            # 保留定义该阶段的配置块，以便调用方核实后续阶段的记录
            # 是否确实建立在当前记录之上。`champion_lineage` 在每个阶段独立选取
            # 最佳回测，因此两条记录可能是同级关系，而非父子关系，
            # 见 `stage_carrier_blocks`。
            entry["_strategy"] = strategy
            result[stage_name] = entry

        return result

    # -----------------------------------------------------------------
    # concentration_curve：指定阶段的夏普比率与 top_k 之间的关系
    # -----------------------------------------------------------------

    def concentration_curve(
        self, prediction_hash: str, *, stage: str | tuple[str, ...] = "allocation"
    ) -> pl.DataFrame:
        # 中文说明
        # 给定预测在一个或多个阶段的夏普比率与 top_k 之间的关系。
        #
        # 展示投资组合集中度如何影响绩效，这通常比单独比较配置方法
        # 更有助于实际决策。
        #
        # 参数
        # ----------
        # stage : str 或 str 元组，默认为 ``"allocation"``
        #     要读取的回测阶段。**请在调用时明确指定阶段。** 对大多数输入而言，
        #     默认阶段都不适用，改用另一个默认阶段也无法解决问题。
        #     在基准参数扫描中，入场方案的扫描位于**信号**阶段，
        #     而将入场方案与多种配置方法交叉组合后，扫描就位于**资产配置**阶段。
        #     两种扫描对应不同的总体。
        #     据 2026-09-14 统计，仅有信号阶段记录、没有资产配置阶段记录的预测，
        #     在 etfs 中占 585/606，在 sp500_equity_option_analytics 中占 953/1,007，
        #     在 nasdaq100_microstructure 中占 734/744，在 us_firm_characteristics 中
        #     占 539/569。
        #
        #     保留默认值的唯一原因是，删除它就要修改一个已渲染、
        #     目前又无法重新运行的 notebook。
        #     代码库中每处调用都明确指定了阶段，
        #     现在只有没读过这段说明的新调用方才可能
        #     用到默认值。
        #     同一个缺陷出现了两次。
        #
        # 返回值
        # -------
        # pl.DataFrame
        #     列：top_k, allocator, sharpe, max_drawdown, cagr
        #
        # 异常
        # ------
        # ValueError
        #     该预测已有回测，但请求的阶段没有回测时抛出。
        #     空数据框无法区分参数扫描从未运行和扫描已在其他阶段运行
        #     这两种情况，而两者需要不同的处理方式。
        """Sharpe vs top_k for a given prediction, at one or more stages.

        Shows how portfolio concentration affects performance, which is usually
        more actionable than comparing allocators alone.

        Parameters
        ----------
        stage : str or tuple of str, default ``"allocation"``
            Which backtest stages to read. **Name it at the call site.** The
            default is wrong for most inputs and cannot be made right by picking
            the other stage: the entry-scheme sweep lives at the **signal**
            stage for a baseline sweep and at the **allocation** stage once an
            allocator menu is crossed with it, and those are different
            populations. Counted 2026-09-14: 585 of etfs' 606 predictions, 953
            of 1,007 in sp500_equity_option_analytics, 734 of 744 in
            nasdaq100_microstructure and 539 of 569 in us_firm_characteristics
            hold signal rows and nothing at the allocation stage.

            The default is kept rather than removed only because removing it
            edits a rendered notebook that cannot currently be re-run.
            Every call site in the repository names
            its stage; the default is now reachable only by a new caller who has
            not read this.
            the same defect twice over.

        Returns
        -------
        pl.DataFrame
            Columns: top_k, allocator, sharpe, max_drawdown, cagr

        Raises
        ------
        ValueError
            When the prediction has backtests, but none at the requested stage.
            An empty frame cannot say whether the sweep was never run or was run
            somewhere else, and those need different responses.
        """
        stages = (stage,) if isinstance(stage, str) else tuple(stage)
        placeholders = ", ".join("?" for _ in stages)
        df = self._query(
            f"""
            SELECT
                b.spec_json,
                bm.sharpe,
                bm.max_drawdown,
                bm.cagr
            FROM backtest_runs b
            JOIN backtest_metrics bm ON bm.backtest_hash = b.backtest_hash
            WHERE b.prediction_hash = ?
              AND b.stage IN ({placeholders})
              AND bm.sharpe IS NOT NULL
              AND (bm.num_trades IS NULL OR bm.num_trades > 0)
            """,
            (prediction_hash, *stages),
        )
        if df.is_empty():
            self._refuse_if_the_curve_is_at_another_stage(prediction_hash, stages)
            return df

        rows = []
        for spec_str, sharpe, max_dd, cagr in zip(
            df["spec_json"].to_list(),
            df["sharpe"].to_list(),
            df["max_drawdown"].to_list(),
            df["cagr"].to_list(),
            strict=False,
        ):
            spec = _parse_spec(spec_str) or {}
            strategy = strategy_view(spec)
            top_k = strategy.get("signal", {}).get("top_k", None)
            allocator = strategy.get("allocation", {}).get("method", "equal_weight")
            rows.append(
                {
                    "top_k": top_k,
                    "allocator": allocator,
                    "sharpe": sharpe,
                    "max_drawdown": max_dd,
                    "cagr": cagr,
                }
            )

        return pl.DataFrame(rows).sort("top_k")

    def _refuse_if_the_curve_is_at_another_stage(
        self, prediction_hash: str, stages: tuple[str, ...]
    ) -> None:
        # 中文说明
        # 如果该预测已有回测，但请求的阶段没有回测，则抛出异常。
        """Raise when this prediction has backtests, but not at the stage asked for."""
        elsewhere = self._query(
            "SELECT stage, COUNT(*) AS n FROM backtest_runs "
            "WHERE prediction_hash = ? GROUP BY stage ORDER BY n DESC",
            (prediction_hash,),
        )
        if elsewhere.is_empty():
            return
        held = {row["stage"]: row["n"] for row in elsewhere.iter_rows(named=True)}
        if set(held) & set(stages):
            return
        counted = ", ".join(f"{name}: {n}" for name, n in held.items())
        raise ValueError(
            f"no concentration curve at stage {list(stages)} for prediction "
            f"{prediction_hash[:12]} in {self.case_study}, which has backtests at "
            f"{counted}. The entry-scheme sweep that varies top_k runs at the signal "
            "stage; pass stage='signal' to read it."
        )

    # -----------------------------------------------------------------
    # 对象的字符串表示
    # -----------------------------------------------------------------

    def __repr__(self) -> str:
        counts = self.summary()
        total = sum(counts.values())
        parts = ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
        return f"BacktestExplorer('{self.case_study}', {total} runs: {parts})"
