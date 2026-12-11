# 中文说明
# 一次训练运行不得加入使用不同版本的输入数据拟合的运行集合。
#
# 每次训练运行都用整个文件的 sha256 锁定每份输入产物，然后使用磁盘上的实际文件拟合。
# 在引入这项检查之前，两者从未核对过。只要重新生成 stage-03 或 stage-04 的产物，
# 下一次运行就会悄无声息地以新版本注册，而集合中先前的运行都没有用这个版本拟合过。
# 事后只有手动比对注册表和磁盘文件，才可能发现版本混用，
# 也可能始终发现不了。
#
# 2026-09-07，在引入这项检查之前，对九个生产注册表的实测结果如下：
# `fx_pairs` 包含 138 次训练运行，全部锁定同一个 `model_based` 哈希值，
# 其中与磁盘文件匹配的运行有**零**次。只有在无人于该工作树中运行建模笔记本的情况下，
# 这种状态才是安全的，而当时没有任何机制强制执行这一限制。
"""A training run may not join a population fitted on a different vintage of its inputs.

A training run pins each input artifact by whole-file sha256 and then fits on whatever is on
disk, and until this guard nothing compared the two. Regenerate a stage-03 or stage-04
artifact and the next run registers against a vintage no prior member of the population was
fitted under, silently, and the mixture is found later by comparing the registry to the disk
by hand - if at all.

Measured across the nine production registries on 2026-09-07, before the guard existed:
`fx_pairs` holds 138 training runs pinning one `model_based` sha, and **zero** of them match
the file on disk. That state is safe only for as long as nobody runs a modelling notebook in
that worktree, and nothing enforced it.

"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from case_studies.utils.registry.registration import (
    declare_artifact_supersession,
    register_training_run,
)

SHA_A = "a" * 64
SHA_B = "b" * 64


def _spec(*, model_based: str, config_name: str = "ridge_default", label: str = "fwd_ret_21d"):
    # 中文说明
    # 一份已解析的训练规格，其结构与七个生成器中六个生成器构建的规格相同。
    #
    # 改变 ``config_name`` 也会改变一个参与哈希计算的模型参数。训练运行的标识由实际计算决定。
    # 如果第二次运行仅配置名不同，解析后就会得到相同的哈希值，
    # 因此会直接使用注册表中的已有记录，无须重新注册。
    """A resolved training spec in the shape six of the seven producers build.

    ``config_name`` also varies a hashed model parameter: the training identity is the
    computation, and a second run distinguished only by its config name resolves to the same
    hash and is served from the registry rather than registered.
    """
    return {
        "identity_version": 2,
        "execution_tier": "canonical",
        "family": "linear",
        "label": label,
        "seed": 42,
        "config_name": config_name,
        "computation": {
            "feature_names": ["momentum"],
            "model": {"class": "Ridge", "config": config_name},
            "input_data_spec": {
                "schema_version": 1,
                "artifacts": {
                    "financial": {"sha256": "f" * 64, "size": 11},
                    "label": {"sha256": "1" * 64, "size": 12},
                    "model_based": {"sha256": model_based, "size": 13},
                },
                "fingerprint": model_based[:16],
            },
        },
    }


def _registered(case_dir: Path) -> int:
    with closing(sqlite3.connect(case_dir / "run_log" / "registry.db")) as db:
        return db.execute("SELECT COUNT(*) FROM training_runs").fetchone()[0]


def test_a_run_on_the_registered_vintage_registers(tmp_path: Path) -> None:
    # 中文说明
    # 对照用例。这项检查不会阻止使用磁盘上的产物进行拟合。
    """The control. Nothing about the guard blocks fitting on the artifact on disk."""
    register_training_run("etfs", _spec(model_based=SHA_A), case_dir=tmp_path)
    register_training_run(
        "etfs", _spec(model_based=SHA_A, config_name="ridge_wide"), case_dir=tmp_path
    )
    assert _registered(tmp_path) == 2


def test_a_run_on_a_regenerated_artifact_is_refused(tmp_path: Path) -> None:
    # 中文说明
    # 缺陷在于，第二次运行使用的文件从未用于第一次运行的拟合。
    """The defect: the second run fits on a file the first was never fitted on."""
    register_training_run("etfs", _spec(model_based=SHA_A), case_dir=tmp_path)

    with pytest.raises(ValueError, match="model_based") as raised:
        register_training_run(
            "etfs", _spec(model_based=SHA_B, config_name="ridge_wide"), case_dir=tmp_path
        )

    # 错误消息必须列出两个哈希值，因为作者接下来需要判断这次重新生成是否有意为之，
    # 而查看磁盘上究竟是哪份文件即可作出判断。
    assert SHA_A in str(raised.value)
    assert SHA_B in str(raised.value)
    assert _registered(tmp_path) == 1, "the refusal must leave no row behind"


def test_the_refusal_lands_before_anything_is_written(tmp_path: Path) -> None:
    # 中文说明
    # 检查会在拟合开始前拒绝运行，因此与新版本有关的内容都不会写入磁盘。
    #
    # `register_training_run` 在插入记录前，会先在训练目录下写入不可变的 `spec.json`。
    # 如果等到写入之后才检查，被拒绝的运行就会留下一个孤立的产物目录。
    # 下次注册时会读到这个目录，
    # 并将其中的规格视为有冲突的规格。
    """It refuses before the fit, so nothing about the new vintage reaches disk.

    `register_training_run` writes an immutable `spec.json` under the training directory
    before it inserts. A guard that ran after that would leave an orphaned artifact
    directory for a run that was refused, which the next registration then reads as a
    conflicting spec.
    """
    register_training_run("etfs", _spec(model_based=SHA_A), case_dir=tmp_path)
    before = sorted(p.name for p in (tmp_path / "run_log" / "training").iterdir())

    with pytest.raises(ValueError, match="model_based"):
        register_training_run(
            "etfs", _spec(model_based=SHA_B, config_name="ridge_wide"), case_dir=tmp_path
        )

    assert sorted(p.name for p in (tmp_path / "run_log" / "training").iterdir()) == before


def test_a_declared_supersession_lets_the_new_vintage_register(tmp_path: Path) -> None:
    # 中文说明
    # 有意用新产物取代旧产物是合理的，因此可以通过显式声明解除这项限制。
    """Superseding an artifact on purpose is legitimate, so the refusal has an override."""
    register_training_run("etfs", _spec(model_based=SHA_A), case_dir=tmp_path)
    declare_artifact_supersession(
        "etfs", "model_based", sha256=SHA_B, supersedes_sha256=SHA_A, case_dir=tmp_path
    )
    register_training_run(
        "etfs", _spec(model_based=SHA_B, config_name="ridge_wide"), case_dir=tmp_path
    )
    assert _registered(tmp_path) == 2


def test_a_declaration_naming_an_unregistered_sha_is_refused(tmp_path: Path) -> None:
    # 中文说明
    # 如果前一版本的哈希值输错了，就不能将其记作已解除限制的有效声明。
    #
    # 作者会从错误消息中复制哈希值，再手动调用这个函数。
    # `declare_causal_supersedes` 也出于同样的原因校验前一版本。
    """A mistyped predecessor must not be recorded as though it had unblocked something.

    This is a function an author calls by hand with a hash copied out of an error message,
    which is the same reason `declare_causal_supersedes` validates its predecessor.
    """
    register_training_run("etfs", _spec(model_based=SHA_A), case_dir=tmp_path)
    with pytest.raises(ValueError, match="nothing to supersede"):
        declare_artifact_supersession(
            "etfs", "model_based", sha256=SHA_B, supersedes_sha256="c" * 64, case_dir=tmp_path
        )


def test_a_declaration_does_not_wave_through_a_third_vintage(tmp_path: Path) -> None:
    # 中文说明
    # 声明只指明一个要停用的哈希值，因此只有对应的版本会停用。
    #
    # 否则，这项例外就会变成附带哈希值的通行证：只要声明一次，
    # 以后无论重新生成同一产物多少次，都能直接注册，不会收到任何提示。
    """The declaration names one sha, so it retires that one and nothing else.

    Without this the override would be a bypass with a hash attached: declare once and every
    later regeneration of the same artifact registers unremarked.
    """
    register_training_run("etfs", _spec(model_based=SHA_A), case_dir=tmp_path)
    declare_artifact_supersession(
        "etfs", "model_based", sha256=SHA_B, supersedes_sha256=SHA_A, case_dir=tmp_path
    )
    register_training_run(
        "etfs", _spec(model_based=SHA_B, config_name="ridge_wide"), case_dir=tmp_path
    )

    with pytest.raises(ValueError, match="model_based"):
        register_training_run(
            "etfs", _spec(model_based="c" * 64, config_name="ridge_deep"), case_dir=tmp_path
        )


def test_a_second_regeneration_registers_on_a_declared_chain(tmp_path: Path) -> None:
    # 中文说明
    # 再次生成已经重新生成过的产物，相当于把同一操作执行两次。
    #
    # 作者只能声明 C 取代 B。A 已经指定 B 为后继版本，
    # 而 `declare_artifact_supersession` 不允许为同一个哈希值指定第二个后继版本，
    # 因此无法声明 C -> A。但集合中仍保留着使用 A 拟合的运行。
    # 声明只为后续运行停用某个版本，不会删除使用过该版本的运行。
    # 因此，只沿替代关系查看一步的检查会要求作出一项不可能的声明，错误消息中指明的正是这项声明。
    """A regeneration of a regeneration, which is the same operation done twice.

    Declaring that C replaces B is the whole of what an author can say: A already names B as
    its successor, and `declare_artifact_supersession` refuses a second successor for one
    sha, so C -> A cannot be declared. But the population still holds the run fitted on A - a
    declaration retires a vintage for later runs, it does not delete the runs that used it -
    so reading one edge demanded a declaration that cannot be made, and the error named it.
    """
    register_training_run("etfs", _spec(model_based=SHA_A), case_dir=tmp_path)
    declare_artifact_supersession(
        "etfs", "model_based", sha256=SHA_B, supersedes_sha256=SHA_A, case_dir=tmp_path
    )
    register_training_run(
        "etfs", _spec(model_based=SHA_B, config_name="ridge_wide"), case_dir=tmp_path
    )

    sha_c = "c" * 64
    declare_artifact_supersession(
        "etfs", "model_based", sha256=sha_c, supersedes_sha256=SHA_B, case_dir=tmp_path
    )
    register_training_run(
        "etfs", _spec(model_based=sha_c, config_name="ridge_deep"), case_dir=tmp_path
    )
    assert _registered(tmp_path) == 3


def test_a_chain_does_not_retire_a_vintage_outside_it(tmp_path: Path) -> None:
    # 中文说明
    # 对照用例。检查会沿着已声明的关系追溯先前版本，不会靠推断补全关系。未经声明的哈希值仍会被拒绝。
    """The control: ancestry is followed, not assumed. A sha nobody declared stays refused."""
    register_training_run("etfs", _spec(model_based=SHA_A), case_dir=tmp_path)
    declare_artifact_supersession(
        "etfs", "model_based", sha256=SHA_B, supersedes_sha256=SHA_A, case_dir=tmp_path
    )
    register_training_run(
        "etfs", _spec(model_based=SHA_B, config_name="ridge_wide"), case_dir=tmp_path
    )
    # `d` 取代 `c`，而这个集合中从未有运行使用 `c` 拟合，因此它不会停用集合中的任何版本，
    # 读入 `d` 的运行仍会使两个版本混用。
    register_training_run(
        "etfs", _spec(model_based="c" * 64, label="fwd_ret_5d"), case_dir=tmp_path
    )
    declare_artifact_supersession(
        "etfs", "model_based", sha256="d" * 64, supersedes_sha256="c" * 64, case_dir=tmp_path
    )
    with pytest.raises(ValueError, match="model_based"):
        register_training_run(
            "etfs", _spec(model_based="d" * 64, config_name="ridge_deep"), case_dir=tmp_path
        )


def test_another_label_is_compared_against_its_own_runs(tmp_path: Path) -> None:
    # 中文说明
    # 比较按标签分别进行，因为每个标签的 `label` 都指向不同的文件。
    #
    # `labels/<label>.parquet` 统一用产物名 `label` 注册。如果跨标签比较，
    # 每个新标签的首次运行都会被拒绝，
    # 仅仅因为它的标签产物与前一个标签的产物不同。
    """The comparison is per label, because `label` names a different file for each one.

    `labels/<label>.parquet` is registered under the artifact name `label`, so a comparison
    across labels would refuse the first run of every new label on the grounds that its own
    label artifact is not the previous label's.
    """
    register_training_run("etfs", _spec(model_based=SHA_A), case_dir=tmp_path)

    other = _spec(model_based=SHA_A, label="fwd_ret_5d")
    other["computation"]["input_data_spec"]["artifacts"]["label"] = {"sha256": "2" * 64, "size": 9}
    register_training_run("etfs", other, case_dir=tmp_path)
    assert _registered(tmp_path) == 2


def _latent_spec(*, model_based: str, config_name: str = "pca_5", prefix: str = "sha256:"):
    # 中文说明
    # 潜在因子适配器记录的结构是一个由 {role, sha256} 条目组成的 `files` 列表。
    #
    # `sha256:` 前缀由适配器自行添加。正是这个前缀让人以为这里采用了不同的约定，
    # 其实只是同一约定的另一种写法。
    """The shape the latent adapter records: a `files` list of {role, sha256}.

    The `sha256:` prefix is the adapter's own, and it is what made these look like a
    different contract rather than the same one written differently.
    """
    spec = _spec(model_based=model_based, config_name=config_name)
    spec["family"] = "latent_factors"
    spec["computation"]["input_data_spec"] = {
        "schema_version": 1,
        "files": [
            {"role": "financial", "sha256": f"{prefix}{'f' * 64}"},
            {"role": "label", "sha256": f"{prefix}{'1' * 64}"},
            {"role": "model_based", "sha256": f"{prefix}{model_based}"},
        ],
    }
    return spec


def _sequence_spec(*, model_based: str, config_name: str = "tcn_default"):
    # 中文说明
    # `deep_learning` 记录的结构将 `mds.input_lineage` 多嵌套了一层。
    #
    # `case_studies/utils/deep_learning.py` 将数据组织成
    # `{"input_data_spec": mds.input_lineage, ...}`，因此产物映射位于
    # `computation.input_data_spec.input_data_spec.artifacts`。这只是嵌套层级有误，
    # 并非采用了不同的约定，却导致 77 次运行未受检查。
    """The shape `deep_learning` records: `mds.input_lineage` nested one level too deep.

    `case_studies/utils/deep_learning.py` builds the payload as
    `{"input_data_spec": mds.input_lineage, ...}`, so the artifacts mapping lands at
    `computation.input_data_spec.input_data_spec.artifacts`. A nesting slip rather than a
    different contract, and it put 77 runs outside the guard.
    """
    spec = _spec(model_based=model_based, config_name=config_name)
    spec["family"] = "deep_learning"
    spec["computation"]["input_data_spec"] = {
        "input_data_spec": spec["computation"]["input_data_spec"],
        "lookback": 32,
    }
    return spec


def test_a_latent_run_on_the_registered_vintage_registers(tmp_path: Path) -> None:
    # 中文说明
    # `files` 结构的对照用例：先去掉前缀，前缀本身不参与比较。
    """The control for the `files` shape: the prefix is stripped, not compared."""
    register_training_run("etfs", _spec(model_based=SHA_A), case_dir=tmp_path)
    register_training_run("etfs", _latent_spec(model_based=SHA_A), case_dir=tmp_path)
    assert _registered(tmp_path) == 2


def test_a_latent_run_on_a_regenerated_artifact_is_refused(tmp_path: Path) -> None:
    # 中文说明
    # 这个用例体现了读取 `files` 结构带来的变化。以前这类运行会直接注册，不会报错：`_input_artifact_shas` 只读取
    # `artifacts`，遇到 `files` 规格就返回空映射，而检查逻辑遇到空映射便提前返回。
    # 因此，42 次潜在因子模型运行都没有经过输入版本检查。
    """What reading the `files` shape changes. This registered silently before: `_input_artifact_shas` read
    `artifacts` only, returned an empty mapping for a `files` spec, and the guard returns
    early on an empty mapping - so 42 latent runs were vintage-checked by nothing."""
    register_training_run("etfs", _spec(model_based=SHA_A), case_dir=tmp_path)
    with pytest.raises(ValueError, match="model_based"):
        register_training_run("etfs", _latent_spec(model_based=SHA_B), case_dir=tmp_path)
    assert _registered(tmp_path) == 1


def test_an_unprefixed_files_sha_compares_the_same(tmp_path: Path) -> None:
    # 中文说明
    # 前缀只影响写法，因此缺少前缀也不能让本应被拒绝的运行通过检查。
    """The prefix is cosmetic, so its absence must not make a run unrefusable."""
    register_training_run("etfs", _spec(model_based=SHA_A), case_dir=tmp_path)
    with pytest.raises(ValueError, match="model_based"):
        register_training_run("etfs", _latent_spec(model_based=SHA_B, prefix=""), case_dir=tmp_path)


def test_a_sequence_run_on_the_registered_vintage_registers(tmp_path: Path) -> None:
    # 中文说明
    # 嵌套结构的对照用例。
    """The control for the nested shape."""
    register_training_run("etfs", _spec(model_based=SHA_A), case_dir=tmp_path)
    register_training_run("etfs", _sequence_spec(model_based=SHA_A), case_dir=tmp_path)
    assert _registered(tmp_path) == 2


def test_a_sequence_run_on_a_regenerated_artifact_is_refused(tmp_path: Path) -> None:
    # 中文说明
    # 另一种此前未被读取的结构，涉及的运行也更多：共有 77 次 deep_learning 运行。
    """The other unread shape, and the larger one: 77 deep_learning runs."""
    register_training_run("etfs", _spec(model_based=SHA_A), case_dir=tmp_path)
    with pytest.raises(ValueError, match="model_based"):
        register_training_run("etfs", _sequence_spec(model_based=SHA_B), case_dir=tmp_path)
    assert _registered(tmp_path) == 1


def test_a_sequence_run_is_what_a_later_run_is_compared_against(tmp_path: Path) -> None:
    # 中文说明
    # 要让检查覆盖一种结构，能读取它只是其中一半。
    #
    # 即使扩展了读取逻辑，如果仍未写入可供比较的信息，集合依旧得不到检查，
    # 因为 `_registered_artifact_shas` 使用同一个函数构建参照集合，后续每次运行都与之比较。
    # 因此，重要的是验证这个顺序：先注册一次序列模型运行，
    # 再将使用不同输入版本的普通运行与它比较，
    # 并拒绝这次普通运行。
    """Reading a shape is only half of covering it.

    A widened reader that still wrote nothing comparable would leave the population exactly
    as unchecked, because `_registered_artifact_shas` builds the set every later run is
    measured against from the same function. So the direction that matters is this one: a
    sequence run registers FIRST, and an ordinary run on a different vintage is then refused
    against it.
    """
    register_training_run("etfs", _sequence_spec(model_based=SHA_A), case_dir=tmp_path)
    with pytest.raises(ValueError, match="model_based"):
        register_training_run("etfs", _spec(model_based=SHA_B), case_dir=tmp_path)
    assert _registered(tmp_path) == 1


def test_the_latent_eval_label_role_is_compared_against_the_other_families(
    tmp_path: Path,
) -> None:
    # 中文说明
    # 同一产物有两个名称，无论读取逻辑支持多少种结构，都不会跨名称进行核对。
    #
    # 检查按名称逐一比较。潜在因子适配器的 `files` 列表把评估标签称为
    # `evaluation_label`，而 gbm、linear 和 tabular_dl 称之为 `eval_label`。
    # 因此，同一个文件以两个名称锁定，潜在因子模型运行锁定的版本一直只与同类运行锁定的版本比较。
    # 在引入别名前，实测发现实际使用中只有一个这样的案例，即
    # `us_firm_characteristics/fwd_class_1m`，其中四个模型族都锁定了 04c53aa6a847。
    # 所以，合并这两个名称不会拒绝目前能够注册的任何运行，
    # 同时也能核对此前没有相互比较的记录。
    """Two words for one artifact is checked never, however wide the reader gets.

    The guard compares per NAME. The latent adapter's `files` list calls the evaluation
    label `evaluation_label` and gbm, linear and tabular_dl call it `eval_label`, so the
    same file was pinned under two names and a latent run's pin was only ever compared
    against other latent runs'. Measured before the alias landed, the only live case is
    `us_firm_characteristics/fwd_class_1m`, where all four families pin 04c53aa6a847 - so
    folding the names together refuses nothing that registers today and starts comparing
    what it was not comparing.
    """
    ordinary = _spec(model_based=SHA_A)
    ordinary["computation"]["input_data_spec"]["artifacts"]["eval_label"] = {
        "sha256": "e" * 64,
        "size": 14,
    }
    register_training_run("etfs", ordinary, case_dir=tmp_path)

    latent = _latent_spec(model_based=SHA_A, config_name="pca_eval")
    latent["computation"]["input_data_spec"]["files"].append(
        {"role": "evaluation_label", "sha256": "sha256:" + "9" * 64}
    )
    with pytest.raises(ValueError, match="eval_label"):
        register_training_run("etfs", latent, case_dir=tmp_path)
    assert _registered(tmp_path) == 1


def test_the_alias_does_not_refuse_the_vintage_the_population_holds(tmp_path: Path) -> None:
    # 中文说明
    # 这是测试的另一半，用来确认引入别名不仅使检查更严格，也不会误拒绝已有版本。
    """The other half, and the one that says the alias is safe rather than merely strict."""
    ordinary = _spec(model_based=SHA_A)
    ordinary["computation"]["input_data_spec"]["artifacts"]["eval_label"] = {
        "sha256": "e" * 64,
        "size": 14,
    }
    register_training_run("etfs", ordinary, case_dir=tmp_path)

    latent = _latent_spec(model_based=SHA_A, config_name="pca_eval")
    latent["computation"]["input_data_spec"]["files"].append(
        {"role": "evaluation_label", "sha256": "sha256:" + "e" * 64}
    )
    register_training_run("etfs", latent, case_dir=tmp_path)
    assert _registered(tmp_path) == 2


def test_a_files_list_pinning_one_role_twice_is_refused(tmp_path: Path) -> None:
    # 中文说明
    # 这是规格本身有误，并非出现了第二个版本，因此不能让后一条记录悄无声息地覆盖前一条。
    """A spec defect rather than a second vintage, so the later record must not win quietly."""
    latent = _latent_spec(model_based=SHA_A)
    latent["computation"]["input_data_spec"]["files"].append(
        {"role": "financial", "sha256": "sha256:" + "7" * 64}
    )
    with pytest.raises(ValueError, match="two shas for role"):
        register_training_run("etfs", latent, case_dir=tmp_path)


def test_a_run_pinning_no_artifacts_at_all_is_not_blocked(tmp_path: Path) -> None:
    # 中文说明
    # 如果规格不包含这三种结构中的任何一种，它仍然没有锁定任何产物，运行也不会被拒绝。
    #
    # 检查遇到空映射就会提前返回，必须保留这一行为。如果无法识别某个模型族的输入，
    # 对该族的检查就会弱一些，但不能因此给它设下一道永远过不了的关。
    # 能够读取这三种结构后，九个在用注册表中已没有这种情况，
    # 但早于这三种结构的规格或未来的生成器仍可能出现这种情况。
    """A spec carrying none of the three shapes still pins nothing and is not refused.

    The guard returns early on an empty mapping, and that has to stay true: a family whose
    inputs this cannot see is a weaker check for that family rather than a refusal it can
    never satisfy. With all three shapes read, nothing in the nine live registries is in
    this state - but a spec that predates them, or a future producer, can be.
    """
    register_training_run("etfs", _spec(model_based=SHA_A), case_dir=tmp_path)
    bare = _spec(model_based=SHA_B, config_name="bare")
    bare["computation"]["input_data_spec"] = {"schema_version": 1, "fingerprint": "none"}
    register_training_run("etfs", bare, case_dir=tmp_path)
    assert _registered(tmp_path) == 2


def test_recording_a_supersession_declares_it_in_the_registry(tmp_path: Path) -> None:
    # 中文说明
    # 作者只需执行一次操作就能留下两条记录，因此拒绝消息可以给出一条能办完整件事的命令。
    #
    # `scripts/record_artifact_supersession.py` 趁新旧文件都还在磁盘上时逐折核对，
    # 确认新产物是在旧产物的基础上扩充了数据，而非替换原有数据。
    # 此时理应允许新的训练运行加入使用旧版本拟合的运行集合，
    # 因此脚本现在也会在注册表中声明这一替代关系。
    """One author action leaves both records, so the refusal names a command that finishes.

    `scripts/record_artifact_supersession.py` establishes that a new artifact extended the
    old one rather than replacing it, fold by fold, while both files are still on disk. That
    is exactly the case where a new training run should be allowed to join the population
    fitted on the old vintage, so the script now declares it here too.
    """
    import hashlib
    import subprocess
    import sys

    import polars as pl

    from case_studies.utils.artifact_digest import write_artifact

    def _sha(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def _frame(folds: range) -> pl.DataFrame:
        return pl.DataFrame(
            {
                "fold": [f for f in folds for _ in range(2)],
                "symbol": [s for _ in folds for s in ("AAA", "BBB")],
                "feature": [float(f * 10 + i) for f in folds for i in range(2)],
            }
        )

    features = tmp_path / "features"
    features.mkdir()
    old = features / "superseded.parquet"
    write_artifact(
        _frame(range(3)), old, keys=["fold", "symbol"], written_by="t", fold_column="fold"
    )
    new = features / "model_based.parquet"
    write_artifact(
        _frame(range(4)), new, keys=["fold", "symbol"], written_by="t", fold_column="fold"
    )

    register_training_run("etfs", _spec(model_based=_sha(old)), case_dir=tmp_path)

    repo_root = Path(__file__).resolve().parent.parent
    done = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "record_artifact_supersession.py"),
            "--superseded",
            str(old),
            "--current",
            str(new),
        ],
        capture_output=True,
        text=True,
        cwd=repo_root,
    )
    assert done.returncode == 0, done.stderr
    assert "supersedes" in done.stdout, done.stdout

    # 将两步接起来的目的在于，记录程序一旦确认该文件是旧文件的扩展，就可以直接使用它进行拟合，
    # 中间无须再执行一条命令。
    register_training_run(
        "etfs", _spec(model_based=_sha(new), config_name="ridge_wide"), case_dir=tmp_path
    )
    assert _registered(tmp_path) == 2
