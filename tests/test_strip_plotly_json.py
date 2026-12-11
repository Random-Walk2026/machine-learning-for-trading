# 中文说明
# 剥离嵌入的 Plotly JSON 时，只能移除这份载荷，其他内容都必须保留。
#
# 对于已包含同一幅图的静态图像的输出，`strip_plotly_json.py` 会移除其中的 `application/vnd.plotly.v1+json`，
# 因为正是这份载荷让 0.03 MB 的源代码生成了
# 25.3 MB 的笔记本，而读者在 github.com 上看到的却是
# 一个空白面板。`sync-plotly` 将这次剥离纳入溯源标记。这样做之所以可靠，
# 是因为重新执行不可能得到剥离后的结果，反而会把载荷写回去。
#
# 因此，以下两个条件必须成立，这里用测试逐一验证：
# 如果 Plotly 载荷是图的唯一副本，剥离工具就必须拒绝剥离该输出；
# 如果工作副本除了剥离载荷以外还有任何改动，`sync-plotly` 就必须
# 拒绝该工作副本。
"""Stripping the embedded Plotly JSON must lose a payload and nothing else.

`strip_plotly_json.py` removes `application/vnd.plotly.v1+json` from outputs that
already carry a static image of the same figure, because that payload is what makes a
25.3 MB notebook out of 0.03 MB of source and leaves a reader on github.com staring at
an empty pane. `sync-plotly` folds the strip into the provenance stamp, which is only
sound because re-executing cannot produce the strip - it writes the payload back.

Two things therefore have to hold, and both are tested here rather than argued:
the stripper must refuse an output whose Plotly payload is the only copy of the
figure, and `sync-plotly` must refuse a working copy that carries anything beyond
the strip.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.usefixtures("tmp_repo")

REPO = Path(__file__).resolve().parent.parent
SCRIPTS = REPO / ".github" / "scripts"
sys.path.insert(0, str(SCRIPTS))


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


provenance = _load("notebook_provenance")
stripper = _load("strip_plotly_json")

PLOTLY = stripper.PLOTLY_MIME
# 用来代替实际图中数 MB 的序列化轨迹数据。
FIGURE = {"data": [{"x": [1, 2, 3], "y": [4, 5, 6], "type": "scatter"}], "layout": {}}


def _nb(outputs: list[dict]) -> dict:
    return {
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": ["# A notebook"]},
            {
                "cell_type": "code",
                "execution_count": 1,
                "metadata": {},
                "source": ["fig.show()"],
                "outputs": outputs,
            },
        ],
        "metadata": {},
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def _plotly_output(*, fallback: bool) -> dict:
    data = {PLOTLY: FIGURE}
    metadata = {}
    if fallback:
        data["image/png"] = "aGVsbG8=\n"
        metadata["image/png"] = {"alt": "A scatter of three points."}
    return {"output_type": "display_data", "data": data, "metadata": metadata}


def _raw(nb: dict) -> str:
    return json.dumps(nb, indent=1, ensure_ascii=False) + "\n"


# --- 剥离工具 ---------------------------------------------------------------


def test_a_payload_with_a_static_fallback_is_stripped():
    out, stripped, skipped = stripper.strip_plotly(_raw(_nb([_plotly_output(fallback=True)])))
    assert (stripped, skipped) == (1, 0)
    data = json.loads(out)["cells"][1]["outputs"][0]["data"]
    assert PLOTLY not in data
    assert data["image/png"] == "aGVsbG8=\n"


def test_the_alt_text_on_the_surviving_image_is_untouched():
    # 中文说明
    # PNG 会成为这幅图唯一的渲染结果，因此必须保留它的描述。
    """The PNG becomes the only rendering, so its description has to survive."""
    out, _, _ = stripper.strip_plotly(_raw(_nb([_plotly_output(fallback=True)])))
    metadata = json.loads(out)["cells"][1]["outputs"][0]["metadata"]
    assert metadata["image/png"]["alt"] == "A scatter of three points."


def test_a_payload_with_no_static_fallback_is_left_alone():
    # 中文说明
    # 阴性对照。剥离这份载荷会删掉图的唯一副本。
    #
    # 目前仓库中的 654 个 Plotly 输出都带有 PNG，因此不会出现这种情况；
    # 如果没有测试触发这项保护，就看不出它是否起作用。渲染图时只要不生成
    # 静态图像，就会出现这种情况，而这只需改动 `plotly.io` 渲染器的
    # 一项设置。
    """Negative control. Stripping this one deletes the only copy of the figure.

    All 654 Plotly outputs in the repository carry a PNG today, so this case does not
    occur and the guard would be invisible if nothing exercised it. A figure rendered
    without a static image is what makes it occur, which is a `plotly.io` renderer
    setting away.
    """
    raw = _raw(_nb([_plotly_output(fallback=False)]))
    out, stripped, skipped = stripper.strip_plotly(raw)
    assert (stripped, skipped) == (0, 1)
    assert out == raw
    assert PLOTLY in json.loads(out)["cells"][1]["outputs"][0]["data"]


def test_a_notebook_with_no_plotly_output_is_returned_byte_identical():
    # 中文说明
    # 仅仅内容“没变”还不够：重新序列化会让 491 个笔记本无端出现在差异中。
    #
    # 输入特意采用了与剥离工具写出的结果不同的序列化格式：
    # 缩进用四个空格，键的顺序也不同。如果测试样本原本就符合工具写出的格式，
    # 就无法区分工具是逐字节原样返回，还是重新做了序列化，
    # 无论代码怎样处理，下面的断言都会成立。
    """Not merely "unchanged": a reserialize would churn 491 notebooks into the diff.

    The input is deliberately NOT in the serialization the stripper writes - it is
    indented by four and its keys are in a different order - because a fixture that
    already matches that form cannot tell a byte-identical return from a reserialize,
    and the assertion below would hold whatever the code did.
    """
    nb = _nb([{"output_type": "stream", "name": "stdout", "text": ["0.31\n"]}])
    raw = json.dumps(nb, indent=4, sort_keys=True) + "\n"
    assert raw != _raw(nb), "fixture must differ from the stripper's own serialization"

    out, stripped, skipped = stripper.strip_plotly(raw)
    assert (stripped, skipped) == (0, 0)
    assert out == raw


def test_other_mime_types_in_the_same_output_survive():
    output = _plotly_output(fallback=True)
    output["data"]["text/html"] = ["<div>table</div>"]
    output["data"]["text/plain"] = ["<Figure>"]
    out, _, _ = stripper.strip_plotly(_raw(_nb([output])))
    data = json.loads(out)["cells"][1]["outputs"][0]["data"]
    assert set(data) == {"image/png", "text/html", "text/plain"}


def test_a_relative_path_is_reported_not_crashed(tmp_path, monkeypatch, capsys):
    # 中文说明
    # 按大家平常的方式输入路径，原先却会触发 ValueError。
    #
    # 对尚未解析的相对路径参数调用 `relative_to(REPO_ROOT)` 会抛出异常，
    # 但只有打印路径的分支才会执行这一步。因此，在已经清理过的目录树上运行会返回 0，
    # 这个缺陷一直没有显现。首次推送时，是代码审查发现了它，这套测试当时没有发现。
    """How anyone actually types a path, and it raised ValueError.

    `relative_to(REPO_ROOT)` on an unresolved relative argument raises, but only on
    the branch that prints a path - so a run over an already-clean tree returned 0 and
    the bug stayed invisible. Caught by review on the first push, not by this suite.
    """
    nb_path = tmp_path / "probe.ipynb"
    nb_path.write_text(_raw(_nb([_plotly_output(fallback=True)])), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["strip_plotly_json.py", "--check", "probe.ipynb"])

    assert stripper.main() == 1
    assert "probe.ipynb" in capsys.readouterr().out


def test_a_notebook_outside_the_repo_is_named_absolutely(tmp_path, monkeypatch, capsys):
    # 中文说明
    # 待审查的临时副本是有效参数，传入它不应导致程序崩溃。
    """A scratch copy under review is a legitimate argument, not a crash."""
    nb_path = tmp_path / "outside.ipynb"
    nb_path.write_text(_raw(_nb([_plotly_output(fallback=False)])), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["strip_plotly_json.py", "--check", str(nb_path)])

    assert stripper.main() == 0
    assert str(nb_path) in capsys.readouterr().out


# --- 将剥离操作纳入溯源标记 --------------------------------------------------


@pytest.fixture
def repo(tmp_path, monkeypatch):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "t@t"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=tmp_path, check=True)
    monkeypatch.setattr(provenance, "REPO_ROOT", tmp_path)
    return tmp_path


def _committed(repo: Path, nb: dict) -> Path:
    # 中文说明
    # 一个已提交的笔记本，带有与其自身输出一致的溯源标记。
    """A stamped notebook, committed, with the stamp agreeing with its own outputs."""
    py = repo / "demo.py"
    py.write_text("# %%\nfig.show()\n", encoding="utf-8")
    subprocess.run(["git", "add", "demo.py"], cwd=repo, check=True)

    nb_path = repo / "demo.ipynb"
    nb["metadata"][provenance.STAMP_KEY] = {
        "source_py_blob": provenance.git_blob(py),
        "outputs_digest": provenance.outputs_digest(nb),
        "library_digest": "0" * 12,
        "executed_at": "2026-08-01T00:00:00+00:00",
        "executor": "ml4t-gpu",
        "production": True,
        "parameters": {},
    }
    nb_path.write_text(_raw(nb), encoding="utf-8")
    subprocess.run(["git", "add", "demo.ipynb"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "executed"], cwd=repo, check=True)
    return nb_path


def test_sync_plotly_keeps_the_run_and_moves_only_the_outputs_digest(repo):
    nb_path = _committed(repo, _nb([_plotly_output(fallback=True)]))
    before = json.loads(nb_path.read_text())["metadata"][provenance.STAMP_KEY]

    stripped, count, _ = stripper.strip_plotly(nb_path.read_text())
    assert count == 1
    nb_path.write_text(stripped, encoding="utf-8")

    digest = provenance.sync_plotly(nb_path)
    after = json.loads(nb_path.read_text())["metadata"][provenance.STAMP_KEY]

    assert after["outputs_digest"] == digest != before["outputs_digest"]
    # 运行记录本身保持原样：这项改动并不表示重新执行过任何内容。
    assert after["executed_at"] == before["executed_at"] == "2026-08-01T00:00:00+00:00"
    assert after["executor"] == before["executor"]
    assert after["source_py_blob"] == before["source_py_blob"]
    assert "Plotly" in after["notes"]


def test_sync_plotly_is_resumable(repo):
    # 中文说明
    # 批量处理 203 个笔记本时，即使中途停止，也必须能够接着处理。
    """A batch over 203 notebooks must survive being stopped halfway."""
    nb_path = _committed(repo, _nb([_plotly_output(fallback=True)]))
    nb_path.write_text(stripper.strip_plotly(nb_path.read_text())[0], encoding="utf-8")
    first = provenance.sync_plotly(nb_path)
    assert provenance.sync_plotly(nb_path) == first


def test_an_edited_output_cannot_ride_along_with_the_strip(repo):
    # 中文说明
    # 整个操作之所以可靠，前提就是“其他内容一概未变”，因此要验证程序确实强制检查了这一点。
    """The whole soundness argument is "nothing else moved", so prove it is enforced."""
    nb_path = _committed(repo, _nb([_plotly_output(fallback=True)]))
    nb = json.loads(stripper.strip_plotly(nb_path.read_text())[0])
    nb["cells"][1]["outputs"].append(
        {"output_type": "stream", "name": "stdout", "text": ["Sharpe 1.41\n"]}
    )
    nb_path.write_text(_raw(nb), encoding="utf-8")

    with pytest.raises(SystemExit, match="something else changed too"):
        provenance.sync_plotly(nb_path)


def test_an_unstripped_notebook_whose_outputs_moved_is_refused(repo):
    # 中文说明
    # 不能用这条命令把原本已经过时的笔记本伪装成最新版本。
    """A plain stale notebook must not be launderable through this command."""
    nb_path = _committed(repo, _nb([_plotly_output(fallback=True)]))
    nb = json.loads(nb_path.read_text())
    nb["cells"][1]["outputs"][0]["data"]["image/png"] = "ZGlmZmVyZW50\n"
    nb_path.write_text(_raw(nb), encoding="utf-8")

    with pytest.raises(SystemExit, match="something else changed too"):
        provenance.sync_plotly(nb_path)


def test_an_unstamped_notebook_is_refused(repo):
    nb = _nb([_plotly_output(fallback=True)])
    nb_path = repo / "demo.ipynb"
    nb_path.write_text(_raw(nb), encoding="utf-8")
    subprocess.run(["git", "add", "demo.ipynb"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "unstamped"], cwd=repo, check=True)
    nb_path.write_text(stripper.strip_plotly(nb_path.read_text())[0], encoding="utf-8")

    with pytest.raises(SystemExit, match="carries no provenance stamp"):
        provenance.sync_plotly(nb_path)


def test_a_stamp_predating_outputs_digest_is_left_alone(repo):
    # 中文说明
    # 无法判定是否过时，不等于已经过时；这个区别关系到六个实际的笔记本。
    #
    # 在 `outputs_digest` 出现之前写入的溯源标记并未锁定任何输出，校验时只会统计
    # 这类笔记本，不会判它们失败。将剥离操作纳入标记时，既没有摘要会因此失效，
    # 也没有摘要需要更新，更不能写入新摘要。写入就等于断言当前输出正是那次运行
    # 产生的，而缺少这个字段恰恰意味着谁也无法确认这一点。
    # 在专门处理这种情况之前，程序做的是 `<digest> != None` 比较，
    # 据此以“此次改写之前就已过时”为由拒绝笔记本。这就误判了
    # `18_transaction_costs/04_vwap_twap_execution.ipynb` 及另外五个笔记本。
    """Undated is not stale, and the difference is six real notebooks.

    A stamp written before `outputs_digest` existed pins nothing, and the gate counts
    such a notebook rather than failing it. The fold has nothing to invalidate and
    nothing to re-stamp, and must not write a digest - that would assert these outputs
    are the ones the run produced, which is exactly what the absent field means nobody
    can say. Before this case was handled the comparison read `<digest> != None` and
    refused the notebook as "stale before this rewrite", which is a false claim about
    `18_transaction_costs/04_vwap_twap_execution.ipynb` and five others.
    """
    nb = _nb([_plotly_output(fallback=True)])
    nb_path = _committed(repo, nb)
    committed = json.loads(nb_path.read_text())
    del committed["metadata"][provenance.STAMP_KEY]["outputs_digest"]
    nb_path.write_text(_raw(committed), encoding="utf-8")
    subprocess.run(["git", "add", "demo.ipynb"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "stamp with no digest"], cwd=repo, check=True)

    nb_path.write_text(stripper.strip_plotly(nb_path.read_text())[0], encoding="utf-8")
    assert provenance.sync_plotly(nb_path) == ""

    after = json.loads(nb_path.read_text())["metadata"][provenance.STAMP_KEY]
    assert "outputs_digest" not in after
    assert PLOTLY not in json.loads(nb_path.read_text())["cells"][1]["outputs"][0]["data"]


def test_an_edited_output_is_refused_even_with_no_outputs_digest(repo):
    # 中文说明
    # 没有摘要的分支不写入任何内容，因此最容易漏掉检查。
    #
    # 如果在比较改写结果前就返回，这六个笔记本上的任何改动都会被放行，
    # 而缺少摘要恰恰不应成为放行任意改动的理由。
    """The no-digest branch writes nothing, so it is the easiest place to skip the check.

    Returning early before the rewrite comparison would wave through any edit at all on
    these six notebooks, which is the opposite of what an absent digest should buy.
    """
    nb_path = _committed(repo, _nb([_plotly_output(fallback=True)]))
    committed = json.loads(nb_path.read_text())
    del committed["metadata"][provenance.STAMP_KEY]["outputs_digest"]
    nb_path.write_text(_raw(committed), encoding="utf-8")
    subprocess.run(["git", "add", "demo.ipynb"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "stamp with no digest"], cwd=repo, check=True)

    nb = json.loads(stripper.strip_plotly(nb_path.read_text())[0])
    nb["cells"][1]["outputs"].append(
        {"output_type": "stream", "name": "stdout", "text": ["Sharpe 1.41\n"]}
    )
    nb_path.write_text(_raw(nb), encoding="utf-8")

    with pytest.raises(SystemExit, match="something else changed too"):
        provenance.sync_plotly(nb_path)


def test_sync_paths_still_works_through_the_shared_helper(repo):
    # 中文说明
    # `sync_paths` 和 `sync_plotly` 共用保护性检查；此测试确保较早引入的前者仍按原有方式工作。
    """`sync_paths` and `sync_plotly` share their guards; this pins the older one."""
    output = {
        "output_type": "stream",
        "name": "stdout",
        "text": [f"wrote {Path.home()}/ml4t/public-demo/out.parquet\n"],
    }
    nb_path = _committed(repo, _nb([output]))

    sanitize = _load("sanitize_notebook_paths")
    rewritten = sanitize.sanitize_notebook(nb_path.read_text())[0]
    assert rewritten != nb_path.read_text()
    nb_path.write_text(rewritten, encoding="utf-8")

    before = json.loads(
        subprocess.run(
            ["git", "show", "HEAD:demo.ipynb"], cwd=repo, capture_output=True, text=True, check=True
        ).stdout
    )["metadata"][provenance.STAMP_KEY]
    digest = provenance.sync_paths(nb_path)
    after = json.loads(nb_path.read_text())["metadata"][provenance.STAMP_KEY]
    assert after["outputs_digest"] == digest != before["outputs_digest"]
    assert after["executed_at"] == before["executed_at"]
    assert "paths sanitized" in after["notes"]


def test_stamping_a_fresh_run_strips_before_it_digests(repo):
    # 中文说明
    # 从机制上消除操作顺序出错的可能，而不只是把这个陷阱写进文档。
    #
    # 每次重新运行都会写回 Plotly 载荷。如果写入溯源标记时先把载荷计入摘要，
    # 然后再剥离载荷，提交的笔记本输出就会与摘要描述的输出不符。
    # 即使笔记本里的数值从未改变，校验也会报告 OUTPUTS CHANGED。
    # 现在写入标记时会先剥离载荷，
    # 作者也就没有机会弄错顺序。
    """Closes the ordering trap rather than documenting it.

    Every re-run writes the Plotly payload back. If stamping digested the payload and
    the strip happened afterwards, the committed notebook's outputs would no longer be
    the ones the digest describes, and the gate would report OUTPUTS CHANGED on a
    notebook whose numbers never moved. Stamping strips first, so there is no order for
    an author to get wrong.
    """
    py = repo / "demo.py"
    py.write_text("# %%\nfig.show()\n", encoding="utf-8")
    subprocess.run(["git", "add", "demo.py"], cwd=repo, check=True)

    nb_path = repo / "demo.ipynb"
    nb_path.write_text(_raw(_nb([_plotly_output(fallback=True)])), encoding="utf-8")

    stamp = provenance.stamp_notebook(nb_path, "ml4t-gpu", parameters={})

    on_disk = json.loads(nb_path.read_text())
    assert PLOTLY not in on_disk["cells"][1]["outputs"][0]["data"]
    assert on_disk["cells"][1]["outputs"][0]["data"]["image/png"] == "aGVsbG8=\n"
    # 摘要描述的是文件提交时的状态，这正是此操作的目的。
    assert stamp["outputs_digest"] == provenance.outputs_digest(on_disk)
    assert stripper.strip_plotly(nb_path.read_text())[1] == 0


def test_stamping_leaves_a_payload_that_is_the_only_copy(repo):
    # 中文说明
    # 阴性对照：写入溯源标记时，绝不能悄悄删除没有备用副本的图。
    """Negative control: stamping must not quietly delete an unbacked figure."""
    py = repo / "demo.py"
    py.write_text("# %%\nfig.show()\n", encoding="utf-8")
    subprocess.run(["git", "add", "demo.py"], cwd=repo, check=True)

    nb_path = repo / "demo.ipynb"
    nb_path.write_text(_raw(_nb([_plotly_output(fallback=False)])), encoding="utf-8")

    provenance.stamp_notebook(nb_path, "ml4t-gpu", parameters={})
    assert PLOTLY in json.loads(nb_path.read_text())["cells"][1]["outputs"][0]["data"]
