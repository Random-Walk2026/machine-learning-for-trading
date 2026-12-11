# 中文说明
# 将已锁定的潜在因子训练规格从验证折切换到留出集折，并重新计算相应的键。
"""Re-key a locked latent-factor training spec from the validation folds to the holdout fold."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from case_studies.utils.artifact_digest import value_digest
from case_studies.utils.latent_factors.adapter import (
    _LATENT_MODELS,
    _prepare_expected_keys,
    _resolved_macro_digest,
)

if TYPE_CHECKING:
    from case_studies.research.workspace import Study


def rekey_holdout_spec(
    study: Study,
    spec: dict[str, Any],
    *,
    validation_spec: dict[str, Any],
) -> None:
    # 中文说明
    # 锁定前，根据留出集折就地重新计算由数据折派生的字段。
    #
    # 这是 ``case_studies.research.holdout._rekey_holdout_spec`` 分派调用的钩子中处理潜在因子的部分。
    # 它与线性模型钩子存在的原因相同：传入 ``spec`` 时，其中的交叉验证设置
    # 已替换为派生出的留出集折，而 ``expected_prediction_keys`` 描述的仍是
    # 验证折。原样保留该字段，锁定后的清单会被 ``validate_locked_run``
    # 拒绝；删除该字段，锁定后的清单则会因另一原因被拒绝。在这个钩子实现之前，
    # 每次尝试锁定潜在因子模型的留出集都会抛出 ``NotImplementedError``，因此
    # sp500_equity_option_analytics 无法完成最后一步，因为其选定的配置是 ``sae``。
    #
    # 需要重新计算两个字段，其中第二个字段仅适用于 ``sdf``：
    #
    # * ``expected_prediction_keys`` 是合格预测键的清单。重新计算时，对留出集折自身的数据行
    #   运行验证时使用的同一个 ``_prepare_expected_keys``。
    #   这里必须重新计算，不能按比例换算，因为符合条件的标的会随时间变化：
    #   各标的的数据窗口长短不一，窗口内观测数过少的标的会被剔除，
    #   而被剔除的标的因折而异。
    # * ``macro_context.resolved_fold_digest`` 是 ``sdf`` 根据宏观面板计算的摘要。
    #   计算时只使用当前拟合折的面板数据，因此验证折的摘要对应的是另一个
    #   面板切片。
    #
    # 这个钩子是必要的，但仅靠它还不够。底层的窗口推导逻辑和特征生成逻辑
    # 对留出集训练区间的定义不一致：``build_holdout_cv`` 请求的区间为
    # 2017-01-05..2020-12-16，而第 04 阶段中负责覆盖该区间的折始于 2019-01-02，只覆盖了 495 个
    # 训练日期，总计有 977 个。因此，钩子拒绝锁定，以免使用近半数日期上为空的特征进行拟合。
    # 下文的 :func:`holdout_training_floor` 以特征产物自身的起始日期作为派生窗口的下界，
    # 解决了这个问题。现在，只有确实存在覆盖缺口时才会拒绝锁定。
    #
    # 这里未使用 ``validation_spec``。线性模型钩子需要用它在先前记录的折上复算由数据确定的惩罚项，
    # 核对后才能采用预设值。潜在因子模型没有任何参数需要根据某一折自身的训练行来确定，
    # 因此无需做这类核验。函数签名保留了这个参数，
    # 因为分派逻辑会将它传给每个模型族。
    """Recompute the fold-derived fields against the holdout fold, in place, before a lock.

    This is the latent-factor half of the hook ``case_studies.research.holdout._rekey_holdout_spec``
    dispatches to, and it exists for the same reason the linear one does: ``spec`` arrives with its
    CV already replaced by the derived holdout fold, while ``expected_prediction_keys`` still
    describes the validation folds. Carrying that forward locks a manifest ``validate_locked_run``
    will reject, and dropping it locks one it will reject differently. Until this existed, every
    latent-factor holdout lock refused with ``NotImplementedError``, which is why
    sp500_equity_option_analytics - whose selected configuration is an ``sae`` - could not close.

    Two fields are re-keyed, and the second only for ``sdf``:

    * ``expected_prediction_keys``, the eligibility manifest, recomputed by running the same
      ``_prepare_expected_keys`` the validation run used against the holdout fold's own rows.
      Recomputing rather than rescaling matters because eligibility is not uniform in time - a
      symbol with too few observations in its ragged window is dropped, and which symbols those
      are differs fold by fold.
    * ``macro_context.resolved_fold_digest``, which ``sdf`` resolves from the macro panel
      restricted to the fold being fitted, so the validation folds' digest describes a different
      panel slice.

    The hook was necessary and not sufficient. Underneath it the deriver and the producer
    disagreed about the holdout's training interval - ``build_holdout_cv`` asked for
    2017-01-05..2020-12-16 while the stage-04 fold covering it begins 2019-01-02, leaving 495
    of 977 training dates covered - and this refused rather than fit on half-null features.
    :func:`holdout_training_floor` below resolves that by bounding the derived window at the
    artifact's own start, so the refusal now fires only for a real gap.

    ``validation_spec`` is unused here. The linear hook needs it to replay a data-derived penalty
    against a recorded fold before trusting the preset; latent-factor models resolve no parameter
    from a fold's own training rows, so there is nothing of that kind to verify. It stays in the
    signature because the dispatch passes it to every family.
    """
    from case_studies.research.contracts import ExecutionTier
    from case_studies.research.models import locked_holdout_split
    from case_studies.utils.latent_factors.case_study import load_case_study_context

    computation = spec["computation"]
    model = computation.get("model")
    model_name = str(model.get("class", "")) if isinstance(model, dict) else ""
    if spec.get("family") != "latent_factors" or model_name not in _LATENT_MODELS:
        raise ValueError(
            "the latent-factor holdout hook was handed a specification it does not fit: "
            f"family={spec.get('family')!r} model={model_name!r}"
        )

    label_ref = study.labels.get(spec["label"], execution_tier=ExecutionTier.CANONICAL)
    case = load_case_study_context(
        study.case_study,
        primary_label=label_ref.name,
        max_symbols=0,
        use_macro=model_name == "sdf",
    )
    split = locked_holdout_split(spec, case.dataset, case.date_col, study.case_study)
    _require_holdout_temporal_features(case, split)
    case.splits = [split]

    expected = _prepare_expected_keys(case, model_name)
    computation["expected_prediction_keys"] = {
        "digest": value_digest(expected, ("symbol", "timestamp", "fold")),
        "n_rows": expected.height,
        "n_folds": expected.get_column("fold").n_unique(),
    }

    macro = computation.get("macro_context")
    if model_name == "sdf" and isinstance(macro, dict):
        macro["resolved_fold_digest"] = _resolved_macro_digest(case)


def _require_holdout_temporal_features(case: Any, split: dict[str, Any]) -> None:
    # 中文说明
    # 如果模型生成的特征产物未覆盖留出集折，则拒绝锁定。
    #
    # 特征按 ``(entity, date)`` 连接，因此，如果留出集折超出产物中数据行的覆盖范围，
    # 连接时就会取到其他折的数据，或者找不到匹配行。这样，留出集评估的就不再是
    # 配置选择阶段参与排名的配置。也不能简单地重新生成产物，把该折纳入其中：
    # 锁定时会用整个文件的 sha256 固定该产物，因此写入该折会改变选择配置时所依据的
    # 摘要。能够满足的要求是现有产物通过覆盖范围检查。
    """Refuse a lock whose holdout fold the model-based feature artifact does not cover.

    The features are joined by ``(entity, date)``, so a holdout fold outside the artifact's rows
    would join from the wrong fold or from nothing, and the holdout would not evaluate the
    configuration selection ranked. The artifact cannot simply be regenerated to include the fold:
    the lock pins it by whole-file sha256, so writing the fold in changes the digest the selection
    was made under. Coverage is the check that can be met.
    """
    from case_studies.research.cv import require_fold_scoped_temporal_holdout_coverage

    if case.temporal_by_fold is None or not case.temporal_keys or not case.temporal_feature_names:
        return
    require_fold_scoped_temporal_holdout_coverage(
        split,
        case.temporal_by_fold,
        source_timeline=case.dataset.get_column(case.date_col),
        declared_folds=case.temporal_artifact_splits,
        date_col=case.date_col,
    )


def holdout_training_floor(study: Study, *, validation_spec: dict[str, Any]) -> Any | None:
    # 中文说明
    # 此配置中按折生成的特征实际覆盖的最早日期。
    #
    # ``build_holdout_cv`` 将最早一个验证折的起始日期作为留出集训练窗口的
    # 起点，以便最终拟合能使用最长的历史记录。对于潜在因子配置，
    # 这条规则本身是对的，但用来确定起点的依据有误：模型生成的特征按折划分，
    # 第 04 阶段按滚动窗口输出每一折，因此在与留出集连接的那一折开始之前，
    # 没有该折的历史特征数据。对于 sp500_equity_option_analytics，推导逻辑请求的起始日期
    # 为 2017-01-05，而产物中的留出集折始于 2019-01-02。如果把两者之间的时段也纳入训练，
    # 就意味着 977 个日期中有 482 个日期的特征列为空，却仍用于拟合。这与配置选择阶段
    # 参与排名的配置不符，因为每个验证折使用的窗口都有完整的特征数据。
    #
    # 因此，此处返回特征产物中留出集所用折的起始日期，
    # ``build_holdout_cv`` 再从两个起始日期中取较晚者。返回 ``None`` 会保留原有的
    # 推导结果。只要配置中没有按折生成的特征，就应返回这个值。
    #
    # 此处会加载案例研究的上下文，:func:`rekey_holdout_spec` 中也会再次加载。这是
    # 有意为之：每个案例研究只需推导一次锁定规格，在分派位置不同的两个钩子之间传递
    # 缓存没有收益，还会使二者产生耦合。
    """The earliest date this configuration's fold-scoped features actually reach.

    ``build_holdout_cv`` starts the holdout training window at the earliest validation fold's
    start so the final fit gets the longest history. For a latent-factor configuration that is
    the right rule read against the wrong quantity: the model-based features are fold-scoped, and
    stage 04 emits each fold over a rolling window, so there is no feature history before the
    fold the holdout will be joined against. On sp500_equity_option_analytics the deriver asks
    for 2017-01-05 and the artifact's holdout fold begins 2019-01-02; training the difference
    means fitting 482 of 977 dates on null columns, which is not the configuration selection
    ranked - every validation fold saw a fully populated window.

    So this returns the artifact's own start for the fold the holdout will carry, and
    ``build_holdout_cv`` takes the later of the two. Returning ``None`` leaves the derivation
    untouched, which is the answer whenever the configuration has no fold-scoped features.

    The case-study context is loaded here and again in :func:`rekey_holdout_spec`. That is
    deliberate rather than overlooked: a lock is derived once per case study, and threading a
    cache through two hooks with different dispatch points would buy nothing and couple them.
    """
    from case_studies.utils.latent_factors.case_study import load_case_study_context

    computation = validation_spec.get("computation") or {}
    model = computation.get("model")
    model_name = str(model.get("class", "")) if isinstance(model, dict) else ""
    if validation_spec.get("family") != "latent_factors" or model_name not in _LATENT_MODELS:
        return None

    folds = ((computation.get("cv") or {}).get("folds")) or []
    if not folds:
        return None
    # 按 build_holdout_cv 自身的推导方式，算出它即将生成的折 ID。
    fold_id = max(int(entry["fold"]) for entry in folds) + 1

    case = load_case_study_context(
        study.case_study,
        primary_label=str(validation_spec.get("label") or ""),
        max_symbols=0,
        use_macro=False,
    )
    if case.temporal_by_fold is None or not case.temporal_keys or not case.temporal_feature_names:
        return None

    import polars as pl

    frame = case.temporal_by_fold
    if isinstance(frame, pl.LazyFrame):
        frame = frame.select(["fold", case.date_col]).collect()
    elif not isinstance(frame, pl.DataFrame):
        frame = pl.from_pandas(frame.loc[:, ["fold", case.date_col]])
    dates = frame.filter(pl.col("fold") == fold_id).get_column(case.date_col)
    # 折缺失时，拒绝锁定的决定不由这个钩子作出。`require_fold_scoped_temporal_holdout
    # _coverage` 会用具体数字报告缺失情况；这里返回 None，让它完成这项检查。
    return None if dates.is_empty() else dates.min()
