# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: tags,-all
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# <a id="lee-ready-trade-classification-validation"></a>
#
# # 验证 Lee–Ready 成交方向分类
#
# **第 3 章：市场微观结构**
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
#
# 以 DataBento XNAS-ITCH MBO 数据中记录的真实主动方标志为基准，量化 Lee–Ready 算法还原成交主动方向的准确程度。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本笔记本后，你将能够：
# - 从 DataBento MBO 消息重建限价订单簿，并将成交与当时报价中点对齐。
# - 依次使用 Lee–Ready 报价检验与价格跳动检验，和单独使用跳动检验的准确率比较。
# - 阅读 NVDA 五个交易日（5 天）的逐日统计，复现 §3.4 报告的结果：只看价格跳动与使用 Lee–Ready 的准确率相差约 16 个百分点。
#
# <a id="book-reference"></a>
#
# ## 书中对应内容
#
# §3.4《采样的艺术》中的 Lee–Ready 小节（表 3.3）。
#
# <a id="prerequisites"></a>
#
# ## 先决条件
#
# - DataBento XNAS-ITCH MBO Parquet 文件位于 `data/equities/market/microstructure/market_by_order/{SYMBOL}/`，通过 `data/equities/market/microstructure/mbo_download.py` 下载。
#
# <a id="decision-time-vs-exchange-time"></a>
#
# ## 决策时间与交易所时间
#
# 本次验证用**交易所时间戳**对齐成交与报价，与真实标签的计时口径相符。实盘交易中，行情观察存在延迟，决策时实际能看到的报价落后于交易所状态。依赖此类分类的回测应引入保守的滞后，例如托管在交易所机房约 1ms，散户端约 10ms。
#
# ---

# %% [markdown]
# <a id="setup"></a>
#
# ## 环境设置

# %%
# 中文说明
# 验证 Lee–Ready 成交方向分类：与 DataBento 的真实主动方标签对照。
"""Lee-Ready Trade Classification Validation — validate Lee-Ready against DataBento ground truth aggressor labels."""

from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl

# 导入 MBO 数据加载器。
from data import load_mbo_data

# ML4T 导入：解析文件路径。
from utils.paths import get_output_dir
from utils.style import COLORS, show_with_alt

# %% tags=["parameters"]
SYMBOL = "NVDA"
MAX_ROWS = 0  # 0 = all rows per file
MAX_VALIDATION_DAYS = 5  # 多日验证的天数。

# %%
# 统一 MAX_ROWS 参数，0 表示不设上限。
if MAX_ROWS == 0:
    MAX_ROWS = None
# 通过标准加载器取得文件路径，兼容旧布局和新布局。
data_files = load_mbo_data(symbols=[SYMBOL], list_files=True)
SYMBOL_DIR = data_files[0].parent if data_files else None
OUTPUT_DIR = get_output_dir(3, "algoseek")

# 检查数据是否可用。文件列表已通过 load_mbo_data 载入。
print(f"Symbol: {SYMBOL}")
# 显示文字：数据文件数：`{len(data_files)}`
print(f"Data files: {len(data_files)}")
if data_files:
    # 显示文字：首个文件：`{data_files[0].name}`
    print(f"First file: {data_files[0].name}")

# %% [markdown]
# <a id="1-load-databento-mbo-data"></a>
#
# ## 1. 载入 DataBento MBO 数据
#
# DataBento MBO 格式：
# - `action`：A（新增）、C（撤单）、F（委托获成交）、M（修改）、T（成交报告）、R（清空）。
# - `side`：B（买盘／买入）、A（卖盘／卖出）、N（无）。
# - `price`：整数定点价格，以纳美元表示，除以 1e9 换算为美元。
# - `size`：委托或成交数量。
# - `order_id`：唯一订单引用标识。
# - `timestamp`：交易所时间戳。


# %%
def load_databento_mbo(file_path: Path, max_rows: int | None = None) -> pl.DataFrame:
    # 中文说明
    # 载入并标准化 DataBento MBO 数据。
    #
    # 兼容仓库生成的两种文件布局。Download Center 文件的列名为 ``timestamp``，API 下载程序（``mbo_download.py``）输出的列名为 ``ts_event``。统一命名为 ``timestamp``，并按交易所当地时间筛选常规交易时段，使夏令时切换前后的窗口都准确。
    """Load and normalize DataBento MBO data.

    Handles both file layouts the repo can produce: Download Center files carry a
    ``timestamp`` column, while the API downloader (``mbo_download.py``) carries
    ``ts_event``. We normalize to ``timestamp`` and filter regular trading hours in
    exchange-local time so the window is correct on either side of a DST change.
    """
    df = pl.read_parquet(file_path)

    # 应用行数上限。
    if max_rows is not None:
        df = df.head(max_rows)

    # 统一事件时间列名，API 文件使用 `ts_event`。
    if "timestamp" not in df.columns and "ts_event" in df.columns:
        df = df.rename({"ts_event": "timestamp"})

    # DataBento 时间戳基于 UTC。为下游代码保留一列不附时区标记的 UTC 时间。
    df = df.with_columns(pl.col("timestamp").cast(pl.Datetime("ns")))

    # 如有需要，将定点数价格转换为美元。
    if "price" in df.columns and df["price"].max() > 1_000_000:
        df = df.with_columns((pl.col("price") / 1e9).alias("price"))

    # 常规交易时段以交易所当地时钟定义，先转换时区再筛选。若用固定 UTC 窗口，一年中约有一半时间会错开一小时。
    _et = pl.col("timestamp").dt.replace_time_zone("UTC").dt.convert_time_zone("America/New_York")
    df = df.filter(
        ((_et.dt.hour() > 9) | ((_et.dt.hour() == 9) & (_et.dt.minute() >= 30)))
        & (_et.dt.hour() < 16)
    )

    # 这次排序不能保证相同时间戳下的成交次序，其影响仅在于跳动检验如何界定“上一笔成交”。
    return df.sort("timestamp")


# %%
# 载入一天的数据进行验证。
sample_df = None
if data_files:
    sample_df = load_databento_mbo(data_files[0], max_rows=MAX_ROWS)
    # 显示文字：已载入 `{len(sample_df):,}` 条消息
    print(f"Loaded {len(sample_df):,} messages")

    # 操作类型分布。
    action_counts = sample_df.group_by("action").len().sort("len", descending=True)
    print("\nAction distribution:")
    for row in action_counts.iter_rows():
        print(f"  {row[0]}: {row[1]:,}")

# %% [markdown]
# <a id="2-lee-ready-classification-with-lob-reconstruction"></a>
#
# ## 2. 重建订单簿并进行 Lee–Ready 分类
#
# Lee–Ready 算法（1991）：
# 1. **报价检验**：将成交价与报价中点比较。
#    - 高于中点 → 买方发起。
#    - 低于中点 → 卖方发起。
# 2. **价格跳动检验**（中点成交时的后备方法）：
#    - 高于上一笔成交价 → 买。
#    - 低于上一笔成交价 → 卖。
#
# 实现时要注意：处理成交的同时必须维护订单簿状态，才能得到每笔成交当时的正确报价中点。


# %%
def _update_book(
    action: str,
    side: str,
    price: float,
    size: int,
    order_id: int,
    book: dict[str, Counter],
    order_registry: dict[int, dict],
) -> dict[str, Counter]:
    # 中文说明
    # 对限价订单簿状态应用会改变簿面的操作（R/A/M/C/F）。
    """Apply a book-affecting action (R/A/M/C/F) to the LOB state."""
    if action == "R":  # 清空订单簿。
        book = {"B": Counter(), "A": Counter()}
        order_registry.clear()

    elif action == "A":  # 新增订单。
        order_registry[order_id] = {"side": side, "price": price, "size": size}
        book[side][price] += size

    elif action == "M":  # 修改订单。
        if order_id in order_registry:
            old = order_registry[order_id]
            book[old["side"]][old["price"]] -= old["size"]
            if book[old["side"]][old["price"]] <= 0:
                del book[old["side"]][old["price"]]
            order_registry[order_id] = {"side": side, "price": price, "size": size}
            book[side][price] += size

    elif action in ("C", "F"):  # 撤单或委托获成交。
        if order_id in order_registry:
            reg = order_registry[order_id]
            book[reg["side"]][reg["price"]] -= size
            if book[reg["side"]][reg["price"]] <= 0:
                del book[reg["side"]][reg["price"]]
            reg["size"] -= size
            if reg["size"] <= 0:
                del order_registry[order_id]

    return book


# %% [markdown]
# <a id="apply-lee-ready-classification"></a>
#
# ### 应用 Lee–Ready 分类
#
# 优先用报价检验推断成交方向，无法判断时回退至跳动检验。


# %%
def _apply_lee_ready(
    price: float,
    book: dict[str, Counter],
    last_price: float | None,
    last_tick_dir: int,
) -> tuple[int, int]:
    # 中文说明
    # 进行 Lee–Ready 报价检验，必要时改用跳动检验。返回（分类结果，更新后的跳动方向 updated_tick_dir）。
    """Apply Lee-Ready quote test + tick test fallback. Returns (classification, updated_tick_dir)."""
    if book["B"] and book["A"]:
        best_bid = max(book["B"].keys())
        best_ask = min(book["A"].keys())
        midpoint = (best_bid + best_ask) / 2

        # 报价检验。
        if price > midpoint:
            lee_ready = 1  # 主动买入。
        elif price < midpoint:
            lee_ready = -1  # 主动卖出。
        else:
            # 在中点成交，使用跳动检验。
            if last_price is not None:
                if price > last_price:
                    last_tick_dir = 1
                elif price < last_price:
                    last_tick_dir = -1
            lee_ready = last_tick_dir
    else:
        # 无可用订单簿，只使用跳动检验。
        if last_price is not None:
            if price > last_price:
                lee_ready = 1
            elif price < last_price:
                lee_ready = -1
            else:
                lee_ready = last_tick_dir
        else:
            lee_ready = 0

    return lee_ready, last_tick_dir


# %% [markdown]
# <a id="classify-trades-via-lee-ready"></a>
#
# ### 用 Lee–Ready 判断逐笔成交方向
#
# 遍历 MBO 消息，维护订单簿状态，并给每笔成交分类。


# %%
def classify_trades_lee_ready_databento(
    df: pl.DataFrame, show_progress: bool = True
) -> pl.DataFrame:
    # 中文说明
    # 在 DataBento MBO 数据上使用 Lee–Ready 算法分类成交方向。
    #
    # 处理消息时维护订单簿状态，以获得成交时的准确报价中点。
    #
    # 参数
    # ----------
    # df : pl.DataFrame
    #     包含 action、side、price、size、order_id、timestamp 的 DataBento MBO 数据。
    # show_progress : bool
    #     是否显示进度条。
    #
    # 返回值
    # -------
    # pl.DataFrame
    #     成交数据表，含 timestamp、price、size、ground_truth、lee_ready、correct 列。
    """
    Classify trade direction using Lee-Ready on DataBento MBO data.

    Maintains LOB state while processing to get accurate midpoint at trade time.

    Parameters
    ----------
    df : pl.DataFrame
        DataBento MBO data with action, side, price, size, order_id, timestamp
    show_progress : bool
        Whether to show progress bar

    Returns
    -------
    pl.DataFrame
        Trades with columns: timestamp, price, size, ground_truth, lee_ready, correct
    """
    order_registry: dict[int, dict] = {}
    book: dict[str, Counter] = {"B": Counter(), "A": Counter()}
    classified_trades = []
    last_price = None
    last_tick_dir = 0

    cols_df = df.select(["timestamp", "action", "side", "price", "size", "order_id"])
    if show_progress:
        print(f"Processing {len(cols_df):,} messages...")

    for row in cols_df.iter_rows(named=True):
        action, side, price, size = row["action"], row["side"], row["price"], row["size"]
        order_id, ts = row["order_id"], row["timestamp"]

        if side == "N" and action != "T":
            continue

        if action in ("R", "A", "M", "C", "F"):
            book = _update_book(action, side, price, size, order_id, book, order_registry)

        elif action == "T":
            # 获取真实标签，DataBento 提供成交主动方向。
            ground_truth = 1 if side == "B" else (-1 if side == "A" else 0)
            if ground_truth == 0:
                continue

            lee_ready, last_tick_dir = _apply_lee_ready(price, book, last_price, last_tick_dir)
            classified_trades.append(
                {
                    "timestamp": ts,
                    "price": price,
                    "size": size,
                    "ground_truth": ground_truth,
                    "lee_ready": lee_ready,
                    "correct": int(ground_truth == lee_ready),
                }
            )
            last_price = price

    # 显示文字：已为 `{len(classified_trades):,}` 笔成交判定方向
    print(f"Classified {len(classified_trades):,} trades")
    return pl.DataFrame(classified_trades)


# %% [markdown]
# <a id="3-run-validation"></a>
#
# ## 3. 运行验证


# %%
results = None
if sample_df is not None and len(sample_df) > 1000:
    results = classify_trades_lee_ready_databento(sample_df)

    if len(results) > 0:
        # 计算准确率。
        accuracy = results["correct"].mean() * 100

        # 按真实方向分组统计。
        buy_trades = results.filter(pl.col("ground_truth") == 1)
        sell_trades = results.filter(pl.col("ground_truth") == -1)

        buy_accuracy = buy_trades["correct"].mean() * 100 if len(buy_trades) > 0 else 0
        sell_accuracy = sell_trades["correct"].mean() * 100 if len(sell_trades) > 0 else 0

        print("\n" + "=" * 50)
        print("LEE-READY VALIDATION RESULTS")
        print("=" * 50)
        # 显示文字：已分类成交总数：`{len(results):,}`
        print(f"\nTotal trades classified: {len(results):,}")
        # 显示文字：总体准确率：`{accuracy:.2f}`%
        print(f"Overall accuracy: {accuracy:.2f}%")
        # 显示文字：按真实方向分组：
        print("\nBy ground truth:")
        # 显示文字：买方发起：`{buy_accuracy:.2f}`%（`{len(buy_trades):,}` 笔成交）
        print(f"  Buy-initiated:  {buy_accuracy:.2f}% ({len(buy_trades):,} trades)")
        # 显示文字：卖方发起：`{sell_accuracy:.2f}`%（`{len(sell_trades):,}` 笔成交）
        print(f"  Sell-initiated: {sell_accuracy:.2f}% ({len(sell_trades):,} trades)")

        # 混淆矩阵。
        true_pos_buy = results.filter(
            (pl.col("ground_truth") == 1) & (pl.col("lee_ready") == 1)
        ).height
        false_neg_buy = results.filter(
            (pl.col("ground_truth") == 1) & (pl.col("lee_ready") != 1)
        ).height
        true_pos_sell = results.filter(
            (pl.col("ground_truth") == -1) & (pl.col("lee_ready") == -1)
        ).height
        false_neg_sell = results.filter(
            (pl.col("ground_truth") == -1) & (pl.col("lee_ready") != -1)
        ).height

        print("\nConfusion matrix:")
        # 显示文字：真实为买且判为买（GT=B，LR=B）：`{true_pos_buy:,}`
        print(f"  True Buy  (GT=B, LR=B): {true_pos_buy:,}")
        # 显示文字：真实为买却未判为买（GT=B，LR≠B）：`{false_neg_buy:,}`
        print(f"  False Buy (GT=B, LR≠B): {false_neg_buy:,}")
        # 显示文字：真实为卖且判为卖（GT=A，LR=A）：`{true_pos_sell:,}`
        print(f"  True Sell (GT=A, LR=A): {true_pos_sell:,}")
        # 显示文字：真实为卖却未判为卖（GT=A，LR≠A）：`{false_neg_sell:,}`
        print(f"  False Sell(GT=A, LR≠A): {false_neg_sell:,}")

# %% [markdown]
# <a id="4-multi-day-validation"></a>
#
# ## 4. 多日验证
#
# 跨多个交易日运行验证，使统计结果更稳健。


# %%
def validate_multiple_days(
    data_files: list,
    max_files: int | None = None,
    show_progress: bool = True,
    max_rows_per_file: int | None = None,
) -> pl.DataFrame:
    # 中文说明
    # 在多个交易日上运行 Lee–Ready 验证。
    """Run Lee-Ready validation across multiple days."""
    all_results = []

    files_to_process = data_files[:max_files] if max_files else data_files

    rows_limit = max_rows_per_file

    for i, file in enumerate(files_to_process):
        # 显示文字：处理第 `{i + 1}`/`{len(files_to_process)}` 天：`{file.name}`
        print(f"Processing day {i + 1}/{len(files_to_process)}: {file.name}")
        try:
            df = load_databento_mbo(file, max_rows=rows_limit)
            if len(df) > 1000:
                day_results = classify_trades_lee_ready_databento(df, show_progress=False)
                if len(day_results) > 0:
                    date_str = file.stem.split("-")[-1].split(".")[0]
                    day_results = day_results.with_columns(pl.lit(date_str).alias("timestamp"))
                    all_results.append(day_results)
        except Exception as e:
            # 显示文字：处理 `{file.name}` 时出错：`{e}`
            print(f"Error processing {file.name}: {e}")

    if all_results:
        return pl.concat(all_results)
    return pl.DataFrame()


# %%
multi_day_results = None
if data_files:
    multi_day_results = validate_multiple_days(
        data_files, max_files=MAX_VALIDATION_DAYS, max_rows_per_file=MAX_ROWS
    )

    if multi_day_results is not None and len(multi_day_results) > 0:
        print("\n" + "=" * 50)
        print("MULTI-DAY VALIDATION SUMMARY")
        print("=" * 50)

        # 总体准确率。
        overall_accuracy = multi_day_results["correct"].mean() * 100
        # 显示文字：成交总笔数：`{len(multi_day_results):,}`
        print(f"\nTotal trades: {len(multi_day_results):,}")
        # 显示文字：总体准确率：`{overall_accuracy:.2f}`%
        print(f"Overall accuracy: {overall_accuracy:.2f}%")

        # 分交易日统计。
        daily_stats = (
            multi_day_results.group_by("timestamp")
            .agg(
                [
                    pl.len().alias("trades"),
                    (pl.col("correct").sum() / pl.len() * 100).alias("accuracy"),
                ]
            )
            .sort("timestamp")
        )
        # 显示文字：逐日明细：
        print("\nDaily breakdown:")
        for row in daily_stats.iter_rows():
            # 显示文字：`{row[0]}`：`{row[2]:.2f}`%（`{row[1]:,}` 笔成交）
            print(f"  {row[0]}: {row[2]:.2f}% ({row[1]:,} trades)")

# %% [markdown]
# <a id="5-compare-to-tick-test-only"></a>
#
# ## 5. 与单独使用跳动检验比较
#
# 比较 Lee–Ready（报价检验加跳动检验）以及单独使用跳动检验两种方法。


# %%
def classify_tick_test_only(df: pl.DataFrame, show_progress: bool = True) -> pl.DataFrame:
    # 中文说明
    # 只用跳动检验判定成交方向，不用报价检验。
    """Classify trades using tick test only (no quote test)."""
    trades = df.filter(pl.col("action") == "T").filter(pl.col("side").is_in(["B", "A"]))

    if len(trades) == 0:
        return pl.DataFrame()

    # 添加真实标签。
    trades = trades.with_columns(
        pl.when(pl.col("side") == "B")
        .then(1)
        .when(pl.col("side") == "A")
        .then(-1)
        .otherwise(0)
        .alias("ground_truth")
    )

    # 跳动检验：与上一笔成交价比较。
    trades = trades.with_columns(
        pl.when(pl.col("price") > pl.col("price").shift(1))
        .then(1)
        .when(pl.col("price") < pl.col("price").shift(1))
        .then(-1)
        .otherwise(0)
        .alias("tick_test")
    )

    # 处理同价成交，沿用上一次非零变动的方向。
    classified = []
    last_dir = 0
    for row in trades.iter_rows(named=True):
        if row["tick_test"] != 0:
            last_dir = row["tick_test"]
        pred = last_dir if row["tick_test"] == 0 else row["tick_test"]
        correct = 1 if pred == row["ground_truth"] else 0
        classified.append(
            {
                "timestamp": row["timestamp"],
                "ground_truth": row["ground_truth"],
                "tick_test": pred,
                "correct": correct,
            }
        )

    return pl.DataFrame(classified)


# %%
if sample_df is not None and len(sample_df) > 1000:
    tick_results = classify_tick_test_only(sample_df)

    if len(tick_results) > 0:
        tick_accuracy = tick_results["correct"].mean() * 100

        print("\n" + "=" * 50)
        print("TICK TEST ONLY RESULTS")
        print("=" * 50)
        # 显示文字：成交：`{len(tick_results):,}`
        print(f"Trades: {len(tick_results):,}")
        # 显示文字：准确率：`{tick_accuracy:.2f}`%
        print(f"Accuracy: {tick_accuracy:.2f}%")

        # 与 Lee–Ready 比较。
        if results is not None and len(results) > 0:
            lr_accuracy = results["correct"].mean() * 100
            print("\nComparison:")
            print(f"  Lee-Ready:  {lr_accuracy:.2f}%")
            # 显示文字：仅跳动检验：`{tick_accuracy:.2f}`%
            print(f"  Tick only:  {tick_accuracy:.2f}%")
            print(f"  Improvement: {lr_accuracy - tick_accuracy:.2f}%")

# %% [markdown]
# <a id="6-multi-day-classification-accuracy-table-33"></a>
#
# ## 6. 多日分类准确率（表 3.3）
#
# 准确率使用与书中表 3.3 相同的多日窗口汇总。
#
# 跳动检验采用两种评分口径，因为它面对一个报价检验不必作的选择：很多成交与上一笔同价，此时规则本身没有信息可读。**连续**口径沿用最近的非零方向，因此每笔都分类；**非零跳动**口径对同价成交完全不作判断，只对价格有变动的成交评分。两者对照，有助于区分规则“有依据时判得多准”与“有多少时候有依据”。
#
# 汇总结果写入 Parquet，这样书稿的制表脚本无需重跑本笔记本即可重建表 3.3。


# %%
def tick_test_cohorts(df: pl.DataFrame) -> dict:
    # 中文说明
    # 返回一天中连续口径和非零跳动口径的分类准确率与覆盖率。
    """Return continuous and non-zero tick-test accuracy/coverage for one day."""
    trades = df.filter(pl.col("action") == "T").filter(pl.col("side").is_in(["B", "A"]))
    if len(trades) == 0:
        return {"n_trades": 0, "continuous_correct": 0, "nonzero_n": 0, "nonzero_correct": 0}

    # 在此明确按日、按时间排序，使 price.shift(1) 的跳动检验无需依赖上游已排序的假设。
    trades = trades.sort("timestamp")

    trades = trades.with_columns(
        pl.when(pl.col("side") == "B")
        .then(1)
        .when(pl.col("side") == "A")
        .then(-1)
        .otherwise(0)
        .alias("ground_truth"),
        pl.when(pl.col("price") > pl.col("price").shift(1))
        .then(1)
        .when(pl.col("price") < pl.col("price").shift(1))
        .then(-1)
        .otherwise(0)
        .alias("raw_tick"),
    )
    # 连续口径：零跳动行沿用最近一次非零方向。
    trades = trades.with_columns(
        pl.when(pl.col("raw_tick") == 0)
        .then(None)
        .otherwise(pl.col("raw_tick"))
        .forward_fill()
        .fill_null(0)
        .alias("continuous_tick")
    )
    n_trades = len(trades)
    continuous_correct = (trades["continuous_tick"] == trades["ground_truth"]).sum()
    nonzero = trades.filter(pl.col("raw_tick") != 0)
    nonzero_n = len(nonzero)
    nonzero_correct = (nonzero["raw_tick"] == nonzero["ground_truth"]).sum() if nonzero_n > 0 else 0
    return {
        "n_trades": n_trades,
        "continuous_correct": int(continuous_correct),
        "nonzero_n": int(nonzero_n),
        "nonzero_correct": int(nonzero_correct),
    }


# %%
multi_day_tick_summary = None
if data_files:
    per_day_rows = []
    for i, file in enumerate(data_files[:MAX_VALIDATION_DAYS]):
        # 显示文字：跳动检验第 `{i + 1}`/`{MAX_VALIDATION_DAYS}` 天：`{file.name}`
        print(f"Tick-test day {i + 1}/{MAX_VALIDATION_DAYS}: {file.name}")
        day_df = load_databento_mbo(file, max_rows=MAX_ROWS)
        date_str = file.stem.split("-")[-1].split(".")[0]
        agg = tick_test_cohorts(day_df)
        agg["date"] = date_str
        per_day_rows.append(agg)

    per_day = pl.DataFrame(per_day_rows)
    total_trades = int(per_day["n_trades"].sum())
    total_cont_correct = int(per_day["continuous_correct"].sum())
    total_nonzero_n = int(per_day["nonzero_n"].sum())
    total_nonzero_correct = int(per_day["nonzero_correct"].sum())

    continuous_accuracy = 100.0 * total_cont_correct / max(total_trades, 1)
    nonzero_coverage = 100.0 * total_nonzero_n / max(total_trades, 1)
    nonzero_accuracy = 100.0 * total_nonzero_correct / max(total_nonzero_n, 1)

    lr_total_accuracy = (
        100.0 * float(multi_day_results["correct"].mean())
        if multi_day_results is not None and len(multi_day_results) > 0
        else float("nan")
    )
    lr_total_trades = (
        int(len(multi_day_results))
        if multi_day_results is not None and len(multi_day_results) > 0
        else 0
    )

    print("\n" + "=" * 60)
    # 显示文字：表 3.3：分类准确率（NVDA，5 天汇总）
    print("TABLE 3.3 — CLASSIFICATION ACCURACY (5-day NVDA aggregate)")
    print("=" * 60)
    # 显示文字：已分类成交总数：`{total_trades:,}`
    print(f"Total trades classified: {total_trades:,}")
    print(f"\n{'Method':<24} {'Coverage':>10} {'Accuracy':>10}")
    print(f"{'Lee-Ready (quote+tick)':<24} {'100%':>10} {f'{lr_total_accuracy:.1f}%':>10}")
    print(f"{'Tick test (continuous)':<24} {'100%':>10} {f'{continuous_accuracy:.1f}%':>10}")
    print(
        f"{'Tick test (non-zero)':<24} {f'{nonzero_coverage:.0f}%':>10} {f'{nonzero_accuracy:.1f}%':>10}"
    )

    # 持久保存表 3.3 汇总，供书稿端脚本重新制表。
    output_dir = get_output_dir(3, "databento")
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "table_3_3_classification_accuracy.parquet"
    multi_day_tick_summary = pl.DataFrame(
        [
            {
                "method": "Lee-Ready (quote+tick)",
                "coverage_pct": 100.0,
                "accuracy_pct": lr_total_accuracy,
                "n_trades": lr_total_trades,
            },
            {
                "method": "Tick test (continuous)",
                "coverage_pct": 100.0,
                "accuracy_pct": continuous_accuracy,
                "n_trades": total_trades,
            },
            {
                "method": "Tick test (non-zero)",
                "coverage_pct": nonzero_coverage,
                "accuracy_pct": nonzero_accuracy,
                "n_trades": total_nonzero_n,
            },
        ]
    )
    multi_day_tick_summary.write_parquet(summary_path)
    print(f"\nSaved: {summary_path}")

# %% [markdown]
# <a id="table-33-as-a-chart"></a>
#
# ### 将表 3.3 绘成图
#
# 每根柱旁的两个数应结合阅读。柱长是该方法对已判定方向的成交有多准，右侧标签则说明这些成交占总成交的比例。只在容易回答时才作答的方法，可能在很小的分母上取得高分。只处理非零跳动的方法正是这种情况，因此准确率旁须同时标出覆盖率。

# %%
if "multi_day_tick_summary" in globals():
    _s = multi_day_tick_summary.sort("accuracy_pct")
    _methods = _s["method"].to_list()
    _acc = _s["accuracy_pct"].to_list()
    _cov = _s["coverage_pct"].to_list()

    fig, ax = plt.subplots(figsize=(10, 4))
    bars = ax.barh(_methods, _acc, color=COLORS["blue"], height=0.6)
    for bar, acc, cov in zip(bars, _acc, _cov):
        y = bar.get_y() + bar.get_height() / 2
        ax.text(
            acc - 1.0,
            y,
            f"{acc:.1f}%",
            va="center",
            ha="right",
            color=COLORS["silver"],
            fontweight="bold",
        )
        ax.text(
            101,
            y,
            f"{cov:.0f}% coverage",
            va="center",
            ha="left",
            color=COLORS["neutral"],
            fontsize=9,
        )
    ax.set_xlim(0, 120)
    # 显示文字：相对 DataBento 主动方标签的准确率（%）
    ax.set_xlabel("Accuracy vs DataBento aggressor labels (%)")
    # 显示文字：对照交易场所主动方标签的分类准确率及其覆盖率
    ax.set_title(
        "Classification accuracy against the venue's aggressor labels, with coverage",
        loc="left",
    )
    ax.spines[["top", "right"]].set_visible(False)
    # 显示文字：每种分类方法对应一根水平柱，最短的排在最下方。柱长和柱内百分比标签表示与场所真实主动方标签吻合的准确率；柱右侧另标该方法分类的成交占比。
    show_with_alt(
        fig,
        "A horizontal bar chart with one bar per classification method, sorted with the shortest at the bottom. Each bar's length is its accuracy against the venue's aggressor labels as a percentage, labelled inside the bar, with the share of trades that method classified printed as a separate label to the right of it.",
    )

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# <a id="what-the-comparison-establishes"></a>
#
# ### 这项比较说明了什么
#
# 比较涉及三种方向来源，应分清它们是什么。交易场所自带的主动方标签记录实际由哪一侧跨价差。它是其他方法的评分基准，本身并非需要计算准确率的估计方法。Lee–Ready 将成交价与报价中点比较，报价无法判断时回退至跳动检验；单独的跳动检验则仅依据最近一次价格变化方向。
#
# 上图给出具体数值。它们反映报价为分类贡献了多少信息：跳动检验是 Lee–Ready 在报价没有方向信息时才执行的步骤，单独给它评分，就能衡量加入报价带来的改善。
#
# <a id="why-lee-ready-works"></a>
#
# ### Lee–Ready 为什么有效
#
# 报价检验将成交价与中点比较，利用了基本的市场微观结构：买方主动成交往往落在最优卖价或更高处（高于中点），卖方主动成交往往落在最优买价或更低处。
#
# <a id="implementation-notes"></a>
#
# ### 实现说明
#
# 1. **订单簿状态很重要**：每笔成交时必须准确维护簿面。
# 2. **跳动检验作后备**：当成交价恰好等于中点时才使用。
# 3. **处理同价成交**：价格不变时保留最近一次方向。
#
# ---
#
# **参考文献**：Lee & Ready (1991), “Inferring Trade Direction from Intraday Data”（《从日内数据推断成交方向》）。
