# 中文说明
# 无法解析 ``labels.buffer`` 时必须抛出异常，不能将隔离期设为零。
#
# 这里有两个缺陷，一个已随版本发布，另一个仍未显现。``load_protocol`` 从缓冲期字符串
# 末尾截去一个字符，导致 ``nasdaq100_microstructure`` 的 ``16min``
# 未能匹配任何分支。随后，这串判断返回了一个空的防泄漏配置字典，
# ``_label_horizon_to_iso`` 又将其转换为 ``"P0D"``。该案例进行滚动前推验证时，
# 训练集和测试集之间完全没有隔离期，整个过程既未抛出异常，也未在日志
# 或其他记录中留下痕迹。如果像最初报告描述的那样直接崩溃，
# 结果反倒更好。
#
# 因此，这些测试锁定两项行为：九个案例实际声明的每个缓冲期都保留其原有期限；
# 遇到任何无法解析的值时，都必须抛出异常，
# 并在消息中指明该值、可接受的格式和所在文件。
"""An unreadable ``labels.buffer`` must raise, not become an embargo of zero.

Two defects, one shipped and one latent. ``load_protocol`` sliced one character
off the end of the buffer string, so ``nasdaq100_microstructure``'s ``16min``
matched no branch; the chain then returned an empty guard dict and
``_label_horizon_to_iso`` turned that into ``"P0D"``. The case study ran its
walk-forward with NO embargo between train and test, and nothing raised, logged
or recorded that it had happened. The crash the first report described would
have been the better outcome.

So these tests pin two things: every buffer the nine case studies actually
declare keeps the horizon it has always had, and anything the parser cannot read
raises with a message that names the value, the accepted formats and the file.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from utils.modeling import (
    _label_horizon_guards,
    _label_horizon_to_iso,
    get_cv_config,
    load_protocol,
)

# 各案例声明的缓冲期，以及由此得到且必须保持的隔离期。
# 这些值取自 config/setup.yaml，修改这里的值就意味着修改已发布的验证协议。
DECLARED = {
    "cme_futures": "P5D",
    "crypto_perps_funding": "PT8H",
    "etfs": "P21D",
    "fx_pairs": "P1D",
    "nasdaq100_microstructure": "PT16M",
    "sp500_equity_option_analytics": "P10D",
    "sp500_options": "P35D",
    "us_equities_panel": "P1D",
    "us_firm_characteristics": "P30D",
}


def _setup(tmp_path: Path, buffer: str) -> Path:
    # 中文说明
    # 写入一个最简的案例配置文件 setup.yaml，供实际的加载器读取。
    """Write a minimal case study setup.yaml the real loader will read."""
    case = tmp_path / "probe" / "config"
    case.mkdir(parents=True)
    (case / "setup.yaml").write_text(
        textwrap.dedent(f"""
            evaluation:
              n_splits: 3
              train_size: 5Y
              val_size: 1Y
            labels:
              buffer: {buffer}
        """)
    )
    return tmp_path


@pytest.mark.parametrize(("case_study", "embargo"), sorted(DECLARED.items()))
def test_every_declared_buffer_keeps_its_embargo(case_study: str, embargo: str) -> None:
    assert get_cv_config(case_study).embargo_td == embargo
    assert get_cv_config(case_study).label_horizon == embargo


def test_a_minute_word_is_not_sliced_down_to_its_last_character() -> None:
    assert _label_horizon_guards("16min") == {"label_horizon_minutes": 16}
    assert _label_horizon_to_iso(_label_horizon_guards("16min")) == "PT16M"


def test_single_character_units_keep_their_readings() -> None:
    assert _label_horizon_guards("21D") == {"label_horizon_days": 21}
    assert _label_horizon_guards("8H") == {"label_horizon_hours": 8}
    assert _label_horizon_guards("8h") == {"label_horizon_hours": 8}
    assert _label_horizon_guards("60m") == {"label_horizon_minutes": 60}
    assert _label_horizon_guards("15T") == {"label_horizon_minutes": 15}
    # 一个月按 30 天计算；pd.Timedelta 因 "M" 有歧义而拒绝接受它。
    assert _label_horizon_guards("1M") == {"label_horizon_days": 30}


def test_iso_and_compound_durations_parse_instead_of_vanishing() -> None:
    # 中文说明
    # 这些值都未能匹配旧解析逻辑中的任何分支，因此每个值都被解释为没有隔离期。
    """None of these matched the old chain, so each one meant no embargo."""
    assert _label_horizon_guards("P21D") == {"label_horizon_days": 21}
    assert _label_horizon_guards("PT16M") == {"label_horizon_minutes": 16}
    assert _label_horizon_guards("5W") == {"label_horizon_days": 35}
    assert _label_horizon_guards("2h30min") == {"label_horizon_minutes": 150}


def test_a_zero_buffer_is_the_only_way_to_declare_no_embargo() -> None:
    assert _label_horizon_to_iso(_label_horizon_guards("0D")) == "P0D"


@pytest.mark.parametrize("buffer", ["abc", "", "   ", "21 days or so", "fortnight"])
def test_an_unreadable_buffer_raises_and_names_the_accepted_formats(buffer: str) -> None:
    with pytest.raises(ValueError, match=r"labels\.buffer") as raised:
        _label_horizon_guards(buffer)
    assert "16min" in str(raised.value), "the message has to show a format that works"


def test_a_negative_buffer_raises() -> None:
    with pytest.raises(ValueError, match="cannot run backwards"):
        _label_horizon_guards("-5D")


def test_a_sub_minute_buffer_raises_rather_than_rounding_to_zero() -> None:
    with pytest.raises(ValueError, match="not a whole number of minutes"):
        _label_horizon_guards("30s")


@pytest.mark.parametrize("buffer", ["0.5s", "0.9s", "100ms", "1us"])
def test_a_sub_second_buffer_raises_rather_than_truncating_to_no_embargo(buffer: str) -> None:
    # 中文说明
    # 另一条悄然归零的路径：int() 将不足一秒的时长截断为 0 秒。
    #
    # 0 秒折合为整数天，因此通过了整天数检查，并被转换为
    # ``P0D``。这样一来，一个看似明确声明了缓冲期的值，
    # 又产生了这个解析器本应拒绝的无隔离期结果。
    """The silent zero, reached the other way: int() truncates to 0 seconds.

    0 seconds is a whole number of days, so it passed the day test and came back as
    ``P0D`` - the same no-embargo this parser exists to refuse, under a value that
    looks like a declared buffer.
    """
    with pytest.raises(ValueError, match="fraction of a second"):
        _label_horizon_guards(buffer)


def test_a_fractional_duration_that_lands_on_a_whole_unit_still_parses() -> None:
    assert _label_horizon_guards("1.5D") == {"label_horizon_hours": 36}
    assert _label_horizon_guards("2.5h") == {"label_horizon_minutes": 150}


def test_guards_with_no_horizon_raise_instead_of_returning_a_zero_embargo() -> None:
    # 中文说明
    # 无提示的回退行为本身：过去，空字典会被解释为 ``"P0D"``。
    """The silent fallback itself: an empty dict used to read as ``"P0D"``."""
    with pytest.raises(ValueError, match="no label horizon"):
        _label_horizon_to_iso({})


def test_the_end_user_path_raises_and_names_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 中文说明
    # 实际使用中，setup.yaml 声明了一个无法解析的缓冲期，就会触发这个问题。
    #
    # 修复前，这种情况下会返回包含 ``embargo_td="P0D"`` 的配置，却不发出任何
    # 警告，当时 nasdaq100_microstructure 就处于这种状态。
    """How this actually arrives: a setup.yaml declares a buffer nothing reads.

    Before the fix this returned a config with ``embargo_td="P0D"`` and no
    warning, which is the state nasdaq100_microstructure was in.
    """
    monkeypatch.setenv("ML4T_OUTPUT_DIR", str(_setup(tmp_path, "5 fortnights")))
    with pytest.raises(ValueError) as raised:
        get_cv_config("probe")
    message = str(raised.value)
    assert "5 fortnights" in message
    assert "setup.yaml" in message, "the user has to be told which file to edit"


def test_the_end_user_path_reads_a_valid_buffer_the_old_chain_missed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ML4T_OUTPUT_DIR", str(_setup(tmp_path, "PT30M")))
    assert get_cv_config("probe").embargo_td == "PT30M"
    assert load_protocol("probe")["leakage_guards"] == {"label_horizon_minutes": 30}
