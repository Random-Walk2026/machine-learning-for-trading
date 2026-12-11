# 中文说明
# 潜在因子模型家族显式声明的行为版本。
#
# 潜在因子训练标识记录的是这里的字面值。因此，如果修复不会改变任何结果，就必须保持版本号不变；如果会改变结果，就必须更新版本号。这里使用一个无须导入其他模块的独立文件，因此两个读取方都能使用同一组值，又无须彼此导入：``adapter.py`` 构建解析后的标识，``cv.py`` 构建旧版标识。若分别维护两个副本，各处将独立决定模型版本，一旦两边不一致，同一次拟合就会登记为两个标识。显式版本也取代了过去对源文件计算摘要的做法。
#
# ``LATENT_ADAPTER_VERSION`` 覆盖所有模型共用的处理环节，包括本包的面板和各折数据准备、交叉验证循环、底层库适配层以及适配器本身。若改动仅影响一个模型，就只更新该模型的版本。例如，编辑 ``sae.py`` 无须重新拟合 IPCA。过去对整个文件计算摘要，无法区分这种情况。
#
# 每个条目都描述同名文件中的模型运行程序。``sae`` 的版本是 2，因为 ``run_sae_fold_with_library`` 过去漏传 ``batch_size``，底层库在缺少这个值时会把整张面板作为一个批次。修复前的拟合结果来自另一种计算过程，不能复用。
"""Declared behaviour versions for the latent-factor family.

These literals are what a latent training identity records instead of a digest of the
source files, so a fix that changes no result must not move them and a change that
changes one must. They live in a module that imports nothing so that both readers -
``adapter.py``, which builds the resolved identity, and ``cv.py``, which builds the
legacy one - can read the same values without either importing the other. Two copies
would decide separately what a model's version is, and a disagreement between them
would register two identities for one fitted result.

``LATENT_ADAPTER_VERSION`` covers the shared machinery every model runs through: this
package's panel and fold preparation, the CV loop, the library bridge, and the adapter
itself. A change confined to one model bumps only that model's entry, so editing
``sae.py`` does not refit IPCA - which the whole-file digest this replaced could not
express.

Each entry describes the runner in the file of the same name. ``sae`` is at 2 because
``run_sae_fold_with_library`` omitted ``batch_size``, and the library read the absent
value as one full-panel batch; results fitted before that fix are a different
computation and must not be reused.
"""

from __future__ import annotations

LATENT_ADAPTER_VERSION = 1

LATENT_MODEL_VERSIONS = {
    "cae": 1,
    "ipca": 1,
    "pca": 1,
    "sae": 2,
    "sdf": 1,
}

_LATENT_MODELS = frozenset(LATENT_MODEL_VERSIONS)


def latent_model_version(model_name: str) -> int:
    # 中文说明
    # 返回指定潜在因子模型所声明的行为版本。
    """The declared behaviour version of one latent model."""
    try:
        return LATENT_MODEL_VERSIONS[model_name]
    except KeyError as exc:
        raise KeyError(f"no declared runner version for latent model {model_name!r}") from exc
