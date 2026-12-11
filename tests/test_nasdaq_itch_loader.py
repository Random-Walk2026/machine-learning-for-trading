# 中文说明
# ITCH 加载器可以解析一个解析器笔记本尚未写入的路径。
#
# `03_market_microstructure/01_itch_parser` 负责创建存放解析结果的
# `messages/` 目录。因此，从头运行时，原始二进制文件虽已下载，数据却尚未解析，
# 此时就必须告诉笔记本往哪里写。第 3 章的其他笔记本都要读取
# 该目录，对它们而言，目录缺失就应触发下载提示。
"""The ITCH loader resolves a path the parser notebook has not written yet.

`03_market_microstructure/01_itch_parser` is the notebook that creates the parsed
`messages/` directory, so on a clean start - raw binary downloaded, nothing parsed -
it has to be told where to write before anything is there. Every other Chapter 3
notebook reads that directory, and for them its absence is the download instruction.
"""

import pytest

from data.equities import loader
from data.exceptions import DataNotFoundError


def _clean_start(tmp_path):
    # 中文说明
    # 下载脚本运行后的数据根目录：原始二进制文件已就位，尚无 messages 目录。
    """A data root as the download script leaves it: raw present, messages absent."""
    raw = tmp_path / "equities" / "market" / "microstructure" / "nasdaq_itch" / "raw"
    raw.mkdir(parents=True)
    (raw / "S013020-v50.txt.gz").write_bytes(b"")
    return raw.parent / "messages"


def test_absent_messages_is_the_download_instruction_for_a_reader(tmp_path, monkeypatch) -> None:
    messages = _clean_start(tmp_path)
    monkeypatch.setattr(loader, "ML4T_DATA_PATH", tmp_path)

    with pytest.raises(DataNotFoundError):
        loader.load_nasdaq_itch(get_base_path=True)

    assert not messages.exists()


def test_the_parser_notebook_is_told_where_to_write(tmp_path, monkeypatch) -> None:
    messages = _clean_start(tmp_path)
    monkeypatch.setattr(loader, "ML4T_DATA_PATH", tmp_path)

    resolved = loader.load_nasdaq_itch(get_base_path=True, must_exist=False)

    assert resolved == messages
    resolved.mkdir(parents=True, exist_ok=True)
    assert (resolved.parent / "raw").exists()


def test_must_exist_false_without_get_base_path_is_refused(tmp_path, monkeypatch) -> None:
    _clean_start(tmp_path)
    monkeypatch.setattr(loader, "ML4T_DATA_PATH", tmp_path)

    with pytest.raises(ValueError, match="get_base_path"):
        loader.load_nasdaq_itch(must_exist=False)


def test_an_empty_messages_directory_still_refuses(tmp_path, monkeypatch) -> None:
    # 中文说明
    # 如果解析过程没有写入任何数据，后续笔记本仍须给出下载提示。
    #
    # 过去，`01_itch_parser` 一解析出路径就创建 `messages/`，随后才
    # 检查原始二进制文件，因此未下载行情数据的读者运行后会留下一个空目录。
    # 笔记本 02 至 07 只请求路径，原先只要检查到目录存在，就会将路径返回给它们。
    # 结果，这些笔记本会因数据帧为空而失败，读者却得不到下载提示。
    # 空目录并不代表已有解析结果。
    """A parse that wrote nothing must not silence the instruction for later notebooks.

    `01_itch_parser` used to create `messages/` where it resolved the path, before it
    checked for the raw binary, so a reader without the feed left an empty directory
    behind. Notebooks 02 to 07 ask only for the path, and an existence check alone
    handed it to them; they then failed on empty frames instead of being told to
    download. An empty directory is not parsed data.
    """
    messages = _clean_start(tmp_path)
    messages.mkdir(parents=True)
    monkeypatch.setattr(loader, "ML4T_DATA_PATH", tmp_path)

    with pytest.raises(DataNotFoundError):
        loader.load_nasdaq_itch(get_base_path=True)
    with pytest.raises(DataNotFoundError):
        loader.load_nasdaq_itch(message_types=["A"])

    # 解析器仍须能解析该目录的路径，以便向其中写入数据。
    assert loader.load_nasdaq_itch(get_base_path=True, must_exist=False) == messages


def test_a_directory_holding_message_types_is_accepted(tmp_path, monkeypatch) -> None:
    # 中文说明
    # 针对空目录的规则不能拒绝实际存有消息的目录。
    """The empty-directory rule must not reject a real store."""
    messages = _clean_start(tmp_path)
    (messages / "A").mkdir(parents=True)
    monkeypatch.setattr(loader, "ML4T_DATA_PATH", tmp_path)

    assert loader.load_nasdaq_itch(get_base_path=True) == messages
