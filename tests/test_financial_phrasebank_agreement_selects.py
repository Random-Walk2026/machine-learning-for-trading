# 中文说明
# `agreement` 本应选择语料库，原来的实现却试图按一个在所有文件中都不存在的列进行筛选。
#
# `load_financial_phrasebank(agreement=...)` 的文档列出了五个标注一致性级别，实现时使用
# `data.filter(pl.col("agreement") >= ...)` 筛选，并以 `"agreement" in data.columns` 为前提条件。
# 发布的文件都不含这一列，因为语料库为每个级别单独提供一个文件
# （`sentences_allagree.parquet`、`sentences_75agree.parquet` 等）。因此该条件始终为假，
# 参数实际上没有起到选择作用。
#
# 这个问题一直没有暴露，因为数据目录里恰好只有五个文件中的一个，
# “读取这里的所有 parquet 文件”和“读取 100% 文件”得到的结果相同。只有存在第二个文件时才会出错，
# 所以这些测试专门构造了一个。磁盘上有两个文件时，无论 `agreement` 取何值，旧加载器
# 都会将两者拼接起来，返回的语料库不属于其中任何一个级别。
#
# 这个问题是在为 CI 测试夹具编写构建器时发现的：夹具中的 `sentences_allagree.parquet` 使用了
# 100% 级别的文件名，实际存放的却是有 4,846 行的 50% 语料库，而这个参数本应
# 暴露这一问题。
"""`agreement` has to choose a corpus, and it was filtering a column no file carries.

`load_financial_phrasebank(agreement=...)` documented five agreement levels and implemented
them as `data.filter(pl.col("agreement") >= ...)` guarded by `"agreement" in data.columns`.
No distributed file carries that column - the corpus ships one file per level
(`sentences_allagree.parquet`, `sentences_75agree.parquet`, ...) - so the guard was always
false and the argument selected nothing.

It went unnoticed because the data directory holds exactly one of the five files, which made
"read every parquet here" and "read the 100% file" the same answer. The failure needs a second
file present, which is why these tests construct one: with two on disk the old loader
concatenated both and returned a corpus that is neither level, for every value of `agreement`.

Found while giving the CI fixture a builder: the fixture's `sentences_allagree.parquet` held
the 4,846-row 50% corpus under the 100% filename, and this argument is what should have
caught it.
"""

from __future__ import annotations

import polars as pl
import pytest

from data.alternative import loader
from data.exceptions import DataNotFoundError


def _write(root, name: str, sentences: list[str]) -> None:
    target = root / "alternative" / "text" / "financial_phrasebank" / name
    target.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {"sentence": sentences, "label": [1] * len(sentences)},
    ).write_parquet(target)


@pytest.fixture
def two_levels(tmp_path, monkeypatch):
    # 中文说明
    # 将 100% 和 50% 两个文件放在同一目录中，与完整下载后的布局一致。
    """The 100% and 50% files side by side, as a full download leaves them."""
    _write(tmp_path, "sentences_allagree.parquet", ["unanimous one", "unanimous two"])
    _write(
        tmp_path,
        "sentences_50agree.parquet",
        ["unanimous one", "unanimous two", "contested three"],
    )
    monkeypatch.setattr(loader, "ML4T_DATA_PATH", tmp_path)
    return tmp_path


def test_each_level_reads_its_own_file(two_levels) -> None:
    # 中文说明
    # 复现该缺陷。两次调用旧加载器，返回的都是两个文件拼接后的全部五行。
    """The defect. The old loader answered both calls with all five rows concatenated."""
    assert loader.load_financial_phrasebank(agreement="100")["sentence"].to_list() == [
        "unanimous one",
        "unanimous two",
    ]
    assert loader.load_financial_phrasebank(agreement="50")["sentence"].to_list() == [
        "unanimous one",
        "unanimous two",
        "contested three",
    ]


def test_a_neighbouring_file_does_not_reach_the_result(two_levels) -> None:
    # 中文说明
    # 其他级别的数据在选择级别时就被排除，无需事后筛选。
    #
    # 这里与上一个用例分开测试，因为问题的这一面不仅会扩大结果集，还会悄然损坏
    # 结果：即使有人检查微调语料库的行数，也看不出其中有句子
    # 重复。
    """Selecting a level is what keeps the other levels out, not a filter afterwards.

    Stated separately from the case above because it is the half that silently corrupts a
    result rather than merely widening it: a duplicated sentence in a fine-tuning corpus is
    not visible in a row count anyone checks.
    """
    unanimous = loader.load_financial_phrasebank(agreement="100")

    assert unanimous.height == unanimous["sentence"].n_unique()
    assert "contested three" not in unanimous["sentence"].to_list()


def test_a_level_that_was_never_downloaded_refuses(two_levels) -> None:
    # 中文说明
    # 设置这个参数就是为了防止错误地返回其他级别的语料库。
    #
    # 旧加载器会把碰巧存在的所有文件拼接后返回，因此即使请求的级别在磁盘上不存在，
    # 也会得到一个完整的 DataFrame，没有任何异常提示。
    """Returning a different level's corpus is the failure this argument exists to prevent.

    The old loader returned the concatenation of whatever happened to be present, so asking
    for a level absent from disk produced a full DataFrame and no signal at all.
    """
    with pytest.raises(DataNotFoundError, match="Financial Phrasebank"):
        loader.load_financial_phrasebank(agreement="66")


def test_all_tags_each_level_rather_than_merging_them(two_levels) -> None:
    # 中文说明
    # `agreement="all"` 按文档应返回 `agreement_level` 列，实际却从未生成过这一列。
    #
    # 各级语料库逐级嵌套，拼接后必然会出现重复句子。这正是需要该列的原因：
    # 缺少它，得到的就是一份含有重复句子、却没有级别标记的语料库。
    # 旧加载器对所有参数取值返回的都是这样的结果。
    """`agreement="all"` promised an `agreement_level` column and never produced one.

    The levels nest, so the concatenation repeats sentences by construction. That is the
    point of the column: without it the result is an unlabelled corpus with duplicates,
    which is what the old loader returned for every argument value.
    """
    combined = loader.load_financial_phrasebank(agreement="all")

    assert combined["agreement_level"].to_list() == ["100", "100", "50", "50", "50"]


def test_an_empty_directory_still_refuses(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(loader, "ML4T_DATA_PATH", tmp_path)

    with pytest.raises(DataNotFoundError):
        loader.load_financial_phrasebank()
    with pytest.raises(DataNotFoundError):
        loader.load_financial_phrasebank(agreement="all")
