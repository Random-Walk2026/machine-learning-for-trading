# 中文说明
# 为第 03 章的市场微观结构笔记本生成最小规模的合成测试数据。
#
# 生成适合测试规模的数据集，其结构符合第 03 章笔记本及相关笔记本的要求
# （第 02 章的期货单合约和第 04 章的预测市场）。
#
# 数据写入 ~/ml4t/test-data/data/，该目录在 CI 中用作
# ML4T_DATA_PATH。
#
# 用法：
#     uv run python tests/generate_test_microstructure.py --check
#     uv run python tests/generate_test_microstructure.py --output-root DIR
#     uv run python tests/generate_test_microstructure.py            # 写入实际使用的测试数据
#
# 本脚本负责写入十六个文件。它以前还写入另外四个文件，这些文件取自生产数据，
# 由 `create_test_data.py` 负责：ITCH 的 `A`、`P` 和 `R` 消息文件，以及
# `futures/market/individual/ES/data.parquet`。这些文件在
# 2026-05-06 和 2026-05-17 用生产数据扩充，但本脚本没有同步更新。因此，在长达四个月的时间里，每次运行
# 都会用 345 根合成 K 线覆盖 19,361 根真实 ES K 线，并用 20 条合成新增订单消息和 3 条合成成交消息
# 覆盖 2,500 条真实 ITCH 新增订单和成交消息。现在，`PRODUCTION_SOURCED` 列出了这些文件，`_write` 会拒绝写入，
# 两个生成脚本因此不再争写同一路径。
#
# `--check` 在临时目录中重新生成数据，报告哪些输出已无法复现现有测试数据，
# 不写入原目录。只要有一项不一致，就以非零状态码退出。
"""Generate minimal synthetic test data for Ch03 microstructure notebooks.

Creates test-sized datasets that match the schemas expected by Ch03 notebooks
and related notebooks (Ch02 futures individual, Ch04 prediction markets).

Writes to ~/ml4t/test-data/data/ which serves as ML4T_DATA_PATH
in CI.

Usage:
    uv run python tests/generate_test_microstructure.py --check
    uv run python tests/generate_test_microstructure.py --output-root DIR
    uv run python tests/generate_test_microstructure.py            # writes the live fixture

It owns sixteen files. Four more that it used to write are production-sourced and
belong to `create_test_data.py` instead: the ITCH `A`, `P` and `R` message files and
`futures/market/individual/ES/data.parquet`. Those were widened from production on
2026-05-06 and 2026-05-17 and this script was not updated, so for four months, running
it overwrote 19,361 real ES bars with 345 synthetic ones and 2,500 real ITCH adds and
trades with 20 and 3. `PRODUCTION_SOURCED` now names them and `_write` refuses them,
so the two producers no longer contend for the same path.

`--check` regenerates to a scratch directory and reports any output that stopped
reproducing the fixture, writing nothing. It exits non-zero when one disagrees.
"""

import argparse
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

# ── 输出根目录 ──────────────────────────────────────────────────────────────
TEST_DATA_ROOT = Path.home() / "ml4t" / "test-data" / "data"

# 设置随机种子以便复现结果。
#
# 六个函数按 `generate_all` 的调用顺序从同一个生成器取随机数，
# 因此它们并不独立：单独调用其中一个函数，得到的字节与按顺序调用时不同。
# 正因如此，`create_test_data.DATASETS` 将整个文件声明为一个单元，
# 没有为每个函数单列一项。拆开会打乱现有测试数据的每个字节，
# 即使为每个函数单独设置种子，也同样会改变这些字节。
SEED = 42
RNG = np.random.default_rng(SEED)

# 以下是 `generate_all` 所有写入内容在输出目录下的根路径。`Dataset.owns`
# 在 create_test_data.py 中根据此列表构建，因此生成器新增输出时，只需在此添加路径，
# 相应声明就会随之更新。
GENERATED_ROOTS: tuple[str, ...] = (
    "equities/market/microstructure/nasdaq_itch/messages",
    "equities/market/microstructure/market_by_order/NVDA",
    "equities/market/microstructure/trade_and_quotes",
    "equities/market/microstructure/iex/deep/parsed",
    "futures/market/individual",
    "prediction_markets",
)

# 以下路径位于 `GENERATED_ROOTS` 下，但本模块不得写入：测试数据中的这些文件
# 取自生产环境，由 `build_nasdaq_itch_messages` 和
# `build_individual_futures_es`（位于 create_test_data.py 中）负责生成。
#
# 这里仍然会*构建*这些数据帧，原因有两个。合成的 `D`、`E`、`X`、`C`
# 和 `U` 消息依赖 `A` 数据块中的订单引用编号、时间戳和股数，
# 删除该数据块会使这些消息失去引用对象。此外，`A` 和 ES 数据块都从
# 已设定种子的模块级 `RNG` 取随机数，所有后续输出都依赖生成器在序列中的位置，
# 因此跳过这些取数操作会改变本模块实际负责的全部十六个文件的字节内容。
PRODUCTION_SOURCED: frozenset[str] = frozenset(
    {
        "equities/market/microstructure/nasdaq_itch/messages/A/part-000000.parquet",
        "equities/market/microstructure/nasdaq_itch/messages/P/part-000000.parquet",
        "equities/market/microstructure/nasdaq_itch/messages/R/part-000000.parquet",
        "futures/market/individual/ES/data.parquet",
    }
)


def _write(frame: pl.DataFrame, path: Path, root: Path) -> bool:
    # 中文说明
    # 将 ``frame`` 写入 ``path``，生产数据专用路径除外。返回是否实际执行了写入。
    """Write ``frame`` to ``path`` unless production owns it. Returns whether it wrote."""
    if path.relative_to(root).as_posix() in PRODUCTION_SOURCED:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(path)
    return True


# ═════════════════════════════════════════════════════════════════════════════
# 1. 已解析的 ITCH 消息（供笔记本 02-10 使用）
# ═════════════════════════════════════════════════════════════════════════════
# 这些消息写入 load_nasdaq_itch() 解析出的 ITCH 消息路径：
# ML4T_DATA_PATH / "equities" / "market" / "microstructure" / "nasdaq_itch" / "messages"
# 笔记本 02-10 通过 utils.limit_orderbook.load_itch_messages(itch_dir, msg_type, symbol) 读取消息


def _ns_timestamp(hour: int, minute: int, second: int = 0, micro: int = 0) -> datetime:
    # 中文说明
    # 创建 ITCH 交易日（2020-01-30）内精确到纳秒的日期时间值。
    """Create a nanosecond-precision datetime on the ITCH trading day (2020-01-30)."""
    return datetime(2020, 1, 30, hour, minute, second, micro)


def generate_itch_messages(root: Path = TEST_DATA_ROOT) -> None:
    # 中文说明
    # 为所有 ITCH 消息类型生成 Parquet 文件。
    """Generate all ITCH message type parquet files."""
    itch_dir = root / "equities" / "market" / "microstructure" / "nasdaq_itch" / "messages"

    # ── R（股票目录） ──────────────────────────────────────────────
    r_dir = itch_dir / "R"
    r_df = pl.DataFrame(
        {
            "stock_locate": pl.Series([1, 2, 3], dtype=pl.UInt16),
            "tracking_number": pl.Series([0, 0, 0], dtype=pl.UInt16),
            "timestamp": [
                _ns_timestamp(4, 0, 0),
                _ns_timestamp(4, 0, 0),
                _ns_timestamp(4, 0, 0),
            ],
            "stock": ["AAPL", "MSFT", "NVDA"],
            "market_category": ["Q", "Q", "Q"],
            "financial_status": ["N", "N", "N"],
            "round_lot_size": pl.Series([100, 100, 100], dtype=pl.UInt32),
            "round_lots_only": ["N", "N", "N"],
            "issue_classification": ["C", "C", "C"],
            "issue_subtype": ["Z", "Z", "Z"],
            "authenticity": ["P", "P", "P"],
            "short_sale_threshold": ["N", "N", "N"],
            "ipo_flag": ["N", "N", "N"],
            "luld_reference_price_tier": ["1", "1", "1"],
            "etp_flag": ["N", "N", "N"],
            "etp_leverage_factor": pl.Series([0, 0, 0], dtype=pl.UInt32),
            "inverse_indicator": ["N", "N", "N"],
        }
    ).cast({"timestamp": pl.Datetime("ns")})
    _write(r_df, r_dir / "part-000000.parquet", root)

    # ── S（系统事件） ─────────────────────────────────────────────────
    s_dir = itch_dir / "S"
    s_dir.mkdir(parents=True, exist_ok=True)
    s_df = pl.DataFrame(
        {
            "stock_locate": pl.Series([0, 0, 0, 0], dtype=pl.UInt16),
            "tracking_number": pl.Series([0, 0, 0, 0], dtype=pl.UInt16),
            "timestamp": [
                _ns_timestamp(4, 0, 0),
                _ns_timestamp(9, 30, 0),
                _ns_timestamp(16, 0, 0),
                _ns_timestamp(20, 0, 0),
            ],
            "event_code": ["O", "Q", "M", "C"],
        }
    ).cast({"timestamp": pl.Datetime("ns")})
    s_df.write_parquet(s_dir / "part-000000.parquet")

    # ── A（新增订单） ────────────────────────────────────────────────────
    # 20 笔 AAPL 订单（stock_locate=1），分布在 10:00 至 15:00 之间
    a_dir = itch_dir / "A"

    n_orders = 20
    base_price_aapl = 320.0  # 2020 年 1 月前后的 AAPL 股价
    order_refs = list(range(1001, 1001 + n_orders))
    sides = ["B" if i % 2 == 0 else "S" for i in range(n_orders)]
    shares = [int(RNG.integers(100, 1001)) for _ in range(n_orders)]
    # 买方报价略低于基准价，卖方报价略高于基准价
    prices = []
    for i, side in enumerate(sides):
        offset = RNG.uniform(0.01, 0.50)
        if side == "B":
            prices.append(round(base_price_aapl - offset, 4))
        else:
            prices.append(round(base_price_aapl + offset, 4))

    # 时间戳均匀分布在 10:00-15:00 之间（300 分钟 = 18000 秒）
    a_timestamps = [
        _ns_timestamp(10, 0) + timedelta(seconds=int(i * 18000 / n_orders)) for i in range(n_orders)
    ]

    # 按规范将价格乘以 10000，以 ITCH price4 整数格式存储
    a_df = pl.DataFrame(
        {
            "stock_locate": pl.Series([1] * n_orders, dtype=pl.UInt16),
            "tracking_number": pl.Series([0] * n_orders, dtype=pl.UInt16),
            "timestamp": a_timestamps,
            "order_reference_number": pl.Series(order_refs, dtype=pl.UInt64),
            "buy_sell_indicator": sides,
            "shares": pl.Series(shares, dtype=pl.UInt32),
            "stock": ["AAPL"] * n_orders,
            "price": pl.Series([int(p * 10000) for p in prices], dtype=pl.UInt32),
        }
    ).cast({"timestamp": pl.Datetime("ns")})
    _write(a_df, a_dir / "part-000000.parquet", root)

    # ── D（删除订单） ─────────────────────────────────────────────────
    d_dir = itch_dir / "D"
    d_dir.mkdir(parents=True, exist_ok=True)
    delete_refs = [1001, 1003, 1005, 1007, 1009]
    d_df = pl.DataFrame(
        {
            "stock_locate": pl.Series([1] * 5, dtype=pl.UInt16),
            "tracking_number": pl.Series([0] * 5, dtype=pl.UInt16),
            "timestamp": [
                a_timestamps[0] + timedelta(seconds=30),
                a_timestamps[2] + timedelta(seconds=30),
                a_timestamps[4] + timedelta(seconds=30),
                a_timestamps[6] + timedelta(seconds=30),
                a_timestamps[8] + timedelta(seconds=30),
            ],
            "order_reference_number": pl.Series(delete_refs, dtype=pl.UInt64),
        }
    ).cast({"timestamp": pl.Datetime("ns")})
    d_df.write_parquet(d_dir / "part-000000.parquet")

    # ── E（订单成交） ───────────────────────────────────────────────
    e_dir = itch_dir / "E"
    e_dir.mkdir(parents=True, exist_ok=True)
    exec_refs = [1002, 1004, 1006, 1008, 1010, 1012, 1014, 1016]
    exec_shares = [min(shares[r - 1001] // 2, 200) for r in exec_refs]
    e_df = pl.DataFrame(
        {
            "stock_locate": pl.Series([1] * 8, dtype=pl.UInt16),
            "tracking_number": pl.Series([0] * 8, dtype=pl.UInt16),
            "timestamp": [a_timestamps[r - 1001] + timedelta(seconds=60) for r in exec_refs],
            "order_reference_number": pl.Series(exec_refs, dtype=pl.UInt64),
            "executed_shares": pl.Series(exec_shares, dtype=pl.UInt32),
            "match_number": pl.Series(list(range(5001, 5009)), dtype=pl.UInt64),
        }
    ).cast({"timestamp": pl.Datetime("ns")})
    e_df.write_parquet(e_dir / "part-000000.parquet")

    # ── X（撤销订单数量） ─────────────────────────────────────────────────
    x_dir = itch_dir / "X"
    x_dir.mkdir(parents=True, exist_ok=True)
    cancel_refs = [1011, 1013, 1015]
    cancel_shares = [shares[r - 1001] // 3 for r in cancel_refs]
    x_df = pl.DataFrame(
        {
            "stock_locate": pl.Series([1] * 3, dtype=pl.UInt16),
            "tracking_number": pl.Series([0] * 3, dtype=pl.UInt16),
            "timestamp": [a_timestamps[r - 1001] + timedelta(seconds=45) for r in cancel_refs],
            "order_reference_number": pl.Series(cancel_refs, dtype=pl.UInt64),
            "cancelled_shares": pl.Series(cancel_shares, dtype=pl.UInt32),
        }
    ).cast({"timestamp": pl.Datetime("ns")})
    x_df.write_parquet(x_dir / "part-000000.parquet")

    # ── C（含成交价的订单成交消息） ────────────────────────────────────
    c_dir = itch_dir / "C"
    c_dir.mkdir(parents=True, exist_ok=True)
    c_refs = [1017, 1018]
    c_df = pl.DataFrame(
        {
            "stock_locate": pl.Series([1] * 2, dtype=pl.UInt16),
            "tracking_number": pl.Series([0] * 2, dtype=pl.UInt16),
            "timestamp": [
                a_timestamps[16] + timedelta(seconds=90),
                a_timestamps[17] + timedelta(seconds=90),
            ],
            "order_reference_number": pl.Series(c_refs, dtype=pl.UInt64),
            "executed_shares": pl.Series([shares[16] // 4, shares[17] // 4], dtype=pl.UInt32),
            "match_number": pl.Series([6001, 6002], dtype=pl.UInt64),
            "printable": ["Y", "Y"],
            "execution_price": pl.Series(
                [int(prices[16] * 10000), int(prices[17] * 10000)], dtype=pl.UInt32
            ),
        }
    ).cast({"timestamp": pl.Datetime("ns")})
    c_df.write_parquet(c_dir / "part-000000.parquet")

    # ── P（非交叉成交） ──────────────────────────────────────────────
    p_dir = itch_dir / "P"
    p_df = pl.DataFrame(
        {
            "stock_locate": pl.Series([1, 1, 1], dtype=pl.UInt16),
            "tracking_number": pl.Series([0, 0, 0], dtype=pl.UInt16),
            "timestamp": [
                _ns_timestamp(11, 30, 0),
                _ns_timestamp(13, 0, 0),
                _ns_timestamp(14, 30, 0),
            ],
            "order_reference_number": pl.Series([2001, 2002, 2003], dtype=pl.UInt64),
            "buy_sell_indicator": ["B", "S", "B"],
            "shares": pl.Series([200, 150, 300], dtype=pl.UInt32),
            "stock": ["AAPL", "AAPL", "AAPL"],
            "price": pl.Series([int(base_price_aapl * 10000)] * 3, dtype=pl.UInt32),
            "match_number": pl.Series([7001, 7002, 7003], dtype=pl.UInt64),
        }
    ).cast({"timestamp": pl.Datetime("ns")})
    _write(p_df, p_dir / "part-000000.parquet", root)

    # ── U（替换订单） ────────────────────────────────────────────────
    u_dir = itch_dir / "U"
    u_dir.mkdir(parents=True, exist_ok=True)
    u_df = pl.DataFrame(
        {
            "stock_locate": pl.Series([1, 1], dtype=pl.UInt16),
            "tracking_number": pl.Series([0, 0], dtype=pl.UInt16),
            "timestamp": [
                a_timestamps[18] + timedelta(seconds=20),
                a_timestamps[19] + timedelta(seconds=20),
            ],
            "original_order_reference_number": pl.Series([1019, 1020], dtype=pl.UInt64),
            "new_order_reference_number": pl.Series([3001, 3002], dtype=pl.UInt64),
            "shares": pl.Series([500, 600], dtype=pl.UInt32),
            "price": pl.Series(
                [int((base_price_aapl - 0.10) * 10000), int((base_price_aapl + 0.10) * 10000)],
                dtype=pl.UInt32,
            ),
        }
    ).cast({"timestamp": pl.Datetime("ns")})
    u_df.write_parquet(u_dir / "part-000000.parquet")

    # 显示文字：ITCH 消息已写入 `{itch_dir}`
    print(f"  ITCH messages written to {itch_dir}")
    for sub in sorted(itch_dir.iterdir()):
        if not sub.is_dir() or sub.name == "enriched":
            continue
        target = sub / "part-000000.parquet"
        if target.relative_to(root).as_posix() in PRODUCTION_SOURCED:
            # 显示文字：`{sub.name}`/：取自生产数据，已跳过写入
            print(f"    {sub.name}/: production-sourced, left alone")
            continue
        n = pl.scan_parquet(sorted(sub.glob("*.parquet"))).select(pl.len()).collect().item()
        print(f"    {sub.name}/: {n} rows")


# ═════════════════════════════════════════════════════════════════════════════
# 2. DataBento MBO（供笔记本 09-13 使用）
# ═════════════════════════════════════════════════════════════════════════════
# 路径：ML4T_DATA_PATH / "equities" / "market" / "microstructure" / "market_by_order" / "NVDA"
# 文件命名：xnas-itch-YYYYMMDD.mbo.dbn.parquet（DataBento 约定）
# NB09 和 NB12 要求有 "timestamp" 列。NB10、NB11 和 NB13 也需要该列。
# 为保证兼容性，同时提供 ts_event 和 timestamp 两列，两者取值相同。


def _generate_mbo_day(base_date: datetime, base_price_nano: int, start_order_id: int) -> list[dict]:
    # 中文说明
    # 生成一天的 MBO 消息，使买卖报价结构贴近实际。
    #
    # 返回一个列表，其中每行数据都是一个字典（尚未转换为 DataFrame）。
    """Generate one day of MBO messages with realistic bid/ask structure.

    Returns a list of row dicts (not yet a DataFrame).
    """
    rows: list[dict] = []
    order_id = start_order_id
    n_cycles = 50  # 50 个周期分布在 6.5 小时的交易时段内

    for cycle in range(n_cycles):
        cycle_start_ms = cycle * 468_000  # 每个周期 ~7.8 分钟

        # 阶段 1：新增订单（构建订单簿）- 每个周期 15 笔订单
        for i in range(15):
            ts = base_date + timedelta(milliseconds=cycle_start_ms + i * 100)
            side = "B" if i % 2 == 0 else "A"
            if side == "B":
                price_offset = -RNG.integers(1, 51) * 10_000_000
            else:
                price_offset = RNG.integers(1, 51) * 10_000_000
            price = base_price_nano + price_offset
            size = int(RNG.integers(1, 501))
            rows.append(
                {
                    "ts_event": ts,
                    "ts_recv": ts + timedelta(microseconds=int(RNG.integers(1, 100))),
                    "action": "A",
                    "side": side,
                    "price": price,
                    "size": size,
                    "order_id": order_id,
                    "flags": 0,
                    "publisher_id": 39,
                }
            )
            order_id += 1

        # 阶段 2：修改订单 - 每个周期 3 次
        for i in range(3):
            ts = base_date + timedelta(milliseconds=cycle_start_ms + 1500 + i * 200)
            mod_order = order_id - 15 + i * 5
            mod_side = "B" if i % 2 == 0 else "A"
            if mod_side == "B":
                price_offset = -RNG.integers(1, 31) * 10_000_000
            else:
                price_offset = RNG.integers(1, 31) * 10_000_000
            rows.append(
                {
                    "ts_event": ts,
                    "ts_recv": ts + timedelta(microseconds=int(RNG.integers(1, 100))),
                    "action": "M",
                    "side": mod_side,
                    "price": base_price_nano + price_offset,
                    "size": int(RNG.integers(1, 300)),
                    "order_id": mod_order,
                    "flags": 0,
                    "publisher_id": 39,
                }
            )

        # 阶段 3：撤单 - 每个周期 3 次
        for i in range(3):
            ts = base_date + timedelta(milliseconds=cycle_start_ms + 2100 + i * 200)
            cancel_order = order_id - 14 + i * 5
            rows.append(
                {
                    "ts_event": ts,
                    "ts_recv": ts + timedelta(microseconds=int(RNG.integers(1, 100))),
                    "action": "C",
                    "side": "A" if i % 2 == 0 else "B",
                    "price": base_price_nano,
                    "size": 0,
                    "order_id": cancel_order,
                    "flags": 0,
                    "publisher_id": 39,
                }
            )

        # 阶段 4：订单成交回报（F）和成交记录（T）- 每个周期 10 笔成交
        for i in range(10):
            ts = base_date + timedelta(milliseconds=cycle_start_ms + 2700 + i * 300)
            fill_order = order_id - 13 + i
            fill_size = int(RNG.integers(1, 200))
            # 让主动成交方向偏向一侧，以模拟真实的连续订单流失衡。
            # 每连续 10 个周期（~100 笔成交）为一组，主动成交方有 95% 的概率落在同一侧，
            # 形成持续的失衡，触发 K 线分界。
            # 这模拟了真实的机构订单流模式。
            run_idx = cycle // 10
            if run_idx % 2 == 0:
                aggressor = "B" if RNG.random() < 0.95 else "A"
            else:
                aggressor = "A" if RNG.random() < 0.95 else "B"
            trade_price = base_price_nano + RNG.integers(-5, 6) * 10_000_000
            fill_side = "A" if aggressor == "B" else "B"
            rows.append(
                {
                    "ts_event": ts,
                    "ts_recv": ts + timedelta(microseconds=int(RNG.integers(1, 100))),
                    "action": "F",
                    "side": fill_side,
                    "price": trade_price,
                    "size": fill_size,
                    "order_id": fill_order,
                    "flags": 128,
                    "publisher_id": 39,
                }
            )
            rows.append(
                {
                    "ts_event": ts + timedelta(microseconds=1),
                    "ts_recv": ts + timedelta(microseconds=int(RNG.integers(2, 150))),
                    "action": "T",
                    "side": aggressor,
                    "price": trade_price,
                    "size": fill_size,
                    "order_id": fill_order,
                    "flags": 128,
                    "publisher_id": 39,
                }
            )

    return rows


def generate_mbo_data(root: Path = TEST_DATA_ROOT) -> None:
    # 中文说明
    # 为 NVDA 生成合成的 DataBento MBO 逐笔数据。
    #
    # 各笔记本对数据结构的主要要求：
    # - NB09（lee_ready）：需要 "timestamp" 列，直接读取 Parquet 文件
    # - NB10（information_bars）：要求文件名采用 xnas-itch-YYYYMMDD.mbo.dbn.parquet 这样的格式
    # - NB11（lob_reconstruction）：需要 "ts_event" 列，直接读取 Parquet 文件
    # - NB12（mbo_analysis）：需要 "timestamp" 列，直接读取 Parquet 文件
    # - NB13（bar_sampling）：需要 "timestamp" 列，文件名须符合 xnas-itch-* 模式
    #
    # 数据同时包含 ts_event 和 timestamp 两列，文件按 DataBento 的约定命名。
    # 生成的数据量足够大，且分布在多个小时内，可用于有意义的分析。
    """Generate synthetic DataBento MBO tick data for NVDA.

    Key schema requirements from notebooks:
    - NB09 (lee_ready): expects "timestamp" column, reads parquet directly
    - NB10 (information_bars): expects filename like xnas-itch-YYYYMMDD.mbo.dbn.parquet
    - NB11 (lob_reconstruction): expects "ts_event" column, reads parquet directly
    - NB12 (mbo_analysis): expects "timestamp" column, reads parquet directly
    - NB13 (bar_sampling): expects "timestamp" column, filename like xnas-itch-*

    We include both ts_event and timestamp columns, and use DataBento file naming.
    We also generate enough data (spread across hours) for meaningful analysis.
    """
    mbo_dir = root / "equities" / "market" / "microstructure" / "market_by_order" / "NVDA"
    mbo_dir.mkdir(parents=True, exist_ok=True)

    # 如果旧文件存在，则将其删除（旧文件名为 20241104.parquet）
    old_file = mbo_dir / "20241104.parquet"
    if old_file.exists():
        old_file.unlink()

    base_price_nano = 140_000_000_000  # 以纳美元表示的 $140

    # 生成 3 天的数据。NB13（bar_sampling）计算日间变异系数，
    # 所需天数 >= 2。更多的成交记录也有助于 NB10（information_bars）的分析。
    trading_days = [
        datetime(2024, 11, 4, 14, 30, 0),  # 美国东部时间周一上午 9:30 对应的 UTC 时间
        datetime(2024, 11, 5, 14, 30, 0),  # 周二
        datetime(2024, 11, 6, 14, 30, 0),  # 周三
    ]

    for day_idx, base_date in enumerate(trading_days):
        rows = _generate_mbo_day(base_date, base_price_nano, 100_000 + day_idx * 10_000)

        df = (
            pl.DataFrame(rows)
            .cast(
                {
                    "ts_event": pl.Datetime("ns"),
                    "ts_recv": pl.Datetime("ns"),
                    "price": pl.Int64,
                    "size": pl.Int64,
                    "order_id": pl.Int64,
                    "flags": pl.Int64,
                    "publisher_id": pl.Int64,
                }
            )
            .sort("ts_event")
        )

        # 为需要标准 "timestamp" 列的笔记本添加该列（其值与 ts_event 相同）。
        # NB09、NB12 和 NB13 使用 "timestamp"，NB10 和 NB11 使用 "ts_event"。
        df = df.with_columns(pl.col("ts_event").alias("timestamp"))

        # 按 DataBento 文件命名约定写入：xnas-itch-YYYYMMDD.mbo.dbn.parquet
        # NB10 和 NB13 用以下表达式解析文件名：file_path.name.split("-")[2].split(".")[0]
        date_str = base_date.strftime("%Y%m%d")
        out_file = mbo_dir / f"xnas-itch-{date_str}.mbo.dbn.parquet"
        df.write_parquet(out_file)
        # 显示文字：MBO 交易日 `{date_str}`：`{len(df)}` 行 -> `{out_file}`
        print(f"  MBO day {date_str}: {len(df)} rows -> {out_file}")


# ═════════════════════════════════════════════════════════════════════════════
# 3. AlgoSeek TAQ（供笔记本 15-16 使用）
# ═════════════════════════════════════════════════════════════════════════════
# 路径：ML4T_DATA_PATH / "equities" / "market" / "microstructure" / "trade_and_quotes" / "symbol=AAPL" / "data.parquet"
# NB15 需要 TRADE、QUOTE BID、QUOTE ASK、QUOTE BID NB、QUOTE ASK NB 这些事件类型
# NB15 使用全国最佳买卖报价（NBBO）分析买卖价差，并分析单笔成交量的分布


def generate_taq_data(root: Path = TEST_DATA_ROOT) -> None:
    # 中文说明
    # 为 AAPL 生成 2020-03-16 的合成 AlgoSeek TAQ 逐笔数据。
    #
    # 各笔记本对数据结构的主要要求：
    # - NB15（taq_eda）：需要 TRADE、QUOTE BID NB、QUOTE ASK NB 事件类型
    #   来分析买卖价差。还需要足够多的成交记录来分析单笔成交量的分布。
    # - NB16（taq_lob）：需要 QUOTE BID/ASK 来重建限价订单簿。
    #
    # 生成 ~600 个事件，其分布贴近实际。
    """Generate synthetic AlgoSeek TAQ tick data for AAPL on 2020-03-16.

    Key schema requirements from notebooks:
    - NB15 (taq_eda): Needs TRADE, QUOTE BID NB, QUOTE ASK NB event types
      for spread analysis. Needs enough trades for size distribution.
    - NB16 (taq_lob): Needs QUOTE BID/ASK for LOB reconstruction.

    We generate ~600 events with realistic distributions.
    """
    taq_dir = root / "equities" / "market" / "microstructure" / "trade_and_quotes" / "symbol=AAPL"
    taq_dir.mkdir(parents=True, exist_ok=True)

    # 2020 年 3 月 16 日：AAPL 股价在 $250 左右，当天波动剧烈
    base_date = datetime(2020, 3, 16)
    base_price = 250.0
    exchanges = ["Q", "N", "Z", "P", "K"]

    rows = []
    # 生成 ~600 行数据，包含成交、交易所报价和 NBBO 报价
    # NB15 需要 TRADE 事件来分析成交，需要 QUOTE BID NB / QUOTE ASK NB 来分析买卖价差
    for i in range(600):
        # 9:30 至 16:00 之间的随机时刻（6.5 小时 = 23400 秒）
        seconds_offset = int(RNG.integers(0, 23400))
        ts = base_date + timedelta(
            hours=9, minutes=30, seconds=seconds_offset, microseconds=int(RNG.integers(0, 999999))
        )

        # 事件类型分布：
        # ~15% 为成交，~20% 为全国最佳买价，~20% 为全国最佳卖价，~20% 为交易所买价，~20% 为交易所卖价
        # NB15 的买卖价差分析需要 QUOTE BID NB 和 QUOTE ASK NB
        r = RNG.random()
        if r < 0.15:
            event_type = "TRADE"
            price = round(base_price + RNG.normal(0, 5), 2)
            quantity = int(RNG.integers(10, 10001))
        elif r < 0.35:
            event_type = "QUOTE BID NB"
            price = round(base_price - abs(RNG.normal(0.03, 0.10)), 2)
            quantity = int(RNG.integers(100, 5001))
        elif r < 0.55:
            event_type = "QUOTE ASK NB"
            price = round(base_price + abs(RNG.normal(0.03, 0.10)), 2)
            quantity = int(RNG.integers(100, 5001))
        elif r < 0.75:
            event_type = "QUOTE BID"
            price = round(base_price - abs(RNG.normal(0.05, 0.20)), 2)
            quantity = int(RNG.integers(100, 5001))
        else:
            event_type = "QUOTE ASK"
            price = round(base_price + abs(RNG.normal(0.05, 0.20)), 2)
            quantity = int(RNG.integers(100, 5001))

        rows.append(
            {
                "timestamp": ts,
                "event_type": event_type,
                "price": price,
                "quantity": quantity,
                "exchange": exchanges[int(RNG.integers(0, len(exchanges)))],
                "conditions": "00000000",
            }
        )

    df = (
        pl.DataFrame(rows)
        .cast(
            {
                "timestamp": pl.Datetime("us"),
                "price": pl.Float64,
                "quantity": pl.Int64,
            }
        )
        .sort("timestamp")
    )

    df.write_parquet(taq_dir / "data.parquet")
    # 显示文字：TAQ 数据：`{len(df)}` 行 -> `{taq_dir / 'data.parquet'}`
    print(f"  TAQ data: {len(df)} rows -> {taq_dir / 'data.parquet'}")


# ═════════════════════════════════════════════════════════════════════════════
# 4. 已解析的 IEX 数据（供笔记本 14 使用）
# ═════════════════════════════════════════════════════════════════════════════
# 路径：ML4T_DATA_PATH / "equities" / "market" / "microstructure" / "iex" / "deep" / "parsed" / {type}/


def generate_iex_data(root: Path = TEST_DATA_ROOT) -> None:
    # 中文说明
    # 生成采用 IEX DEEP 解析后格式的合成数据。
    """Generate synthetic IEX DEEP parsed data."""
    parsed_dir = root / "equities" / "market" / "microstructure" / "iex" / "deep" / "parsed"

    base_date = datetime(2025, 1, 15, 14, 30, 0)  # 美国东部时间上午 9:30 对应的 UTC 时间
    base_price = 240.0  # 接近 AAPL 股价

    # ── 报价 ───────────────────────────────────────────────────────────
    quotes_dir = parsed_dir / "quotes"
    quotes_dir.mkdir(parents=True, exist_ok=True)

    quote_rows = []
    for i in range(30):
        ts = base_date + timedelta(seconds=i * 60)
        spread = round(abs(RNG.normal(0.02, 0.01)), 4)
        mid = base_price + RNG.normal(0, 0.5)
        quote_rows.append(
            {
                "timestamp": ts,
                "symbol": "AAPL",
                "bid_price": round(mid - spread / 2, 2),
                "bid_size": int(RNG.integers(100, 5001)),
                "ask_price": round(mid + spread / 2, 2),
                "ask_size": int(RNG.integers(100, 5001)),
            }
        )

    quotes_df = pl.DataFrame(quote_rows).cast(
        {
            "timestamp": pl.Datetime("ns"),
            "bid_price": pl.Float64,
            "ask_price": pl.Float64,
            "bid_size": pl.Int64,
            "ask_size": pl.Int64,
        }
    )
    quotes_df.write_parquet(quotes_dir / "data.parquet")
    # 显示文字：IEX 报价：`{len(quotes_df)}` 行 -> `{quotes_dir / 'data.parquet'}`
    print(f"  IEX quotes: {len(quotes_df)} rows -> {quotes_dir / 'data.parquet'}")

    # ── 成交 ───────────────────────────────────────────────────────────
    trades_dir = parsed_dir / "trades"
    trades_dir.mkdir(parents=True, exist_ok=True)

    trade_rows = []
    for i in range(20):
        ts = base_date + timedelta(seconds=i * 90 + int(RNG.integers(0, 30)))
        trade_rows.append(
            {
                "timestamp": ts,
                "symbol": "AAPL",
                "price": round(base_price + RNG.normal(0, 0.3), 2),
                "size": int(RNG.integers(1, 501)),
            }
        )

    trades_df = pl.DataFrame(trade_rows).cast(
        {
            "timestamp": pl.Datetime("ns"),
            "price": pl.Float64,
            "size": pl.Int64,
        }
    )
    trades_df.write_parquet(trades_dir / "data.parquet")
    # 显示文字：IEX 成交：`{len(trades_df)}` 行 -> `{trades_dir / 'data.parquet'}`
    print(f"  IEX trades: {len(trades_df)} rows -> {trades_dir / 'data.parquet'}")

    # ── 价格档位 ─────────────────────────────────────────────────────
    price_levels_dir = parsed_dir / "price_levels"
    price_levels_dir.mkdir(parents=True, exist_ok=True)

    pl_rows = []
    for i in range(40):
        ts = base_date + timedelta(seconds=i * 45)
        side = "bid" if i % 2 == 0 else "ask"
        offset = RNG.uniform(0.01, 0.50)
        price = round(base_price - offset if side == "bid" else base_price + offset, 2)
        pl_rows.append(
            {
                "timestamp": ts,
                "symbol": "AAPL",
                "side": side,
                "price": price,
                "size": int(RNG.integers(100, 3001)),
            }
        )

    pl_df = pl.DataFrame(pl_rows).cast(
        {
            "timestamp": pl.Datetime("ns"),
            "price": pl.Float64,
            "size": pl.Int64,
        }
    )
    pl_df.write_parquet(price_levels_dir / "data.parquet")
    # 显示文字：IEX price_levels：`{len(pl_df)}` 行 -> `{price_levels_dir / 'data.parquet'}`
    print(f"  IEX price_levels: {len(pl_df)} rows -> {price_levels_dir / 'data.parquet'}")


# ═════════════════════════════════════════════════════════════════════════════
# 5. CME 单个期货合约（供第 02 章笔记本 04-06 使用）
# ═════════════════════════════════════════════════════════════════════════════
# 路径：ML4T_DATA_PATH / "futures" / "market" / "individual" / "{PRODUCT}" / "data.parquet"
# 数据结构与 load_cme_futures(continuous=False) 的返回结果一致：
# timestamp (datetime[ns, UTC]), rtype, publisher_id, instrument_id,
# open, high, low, close, volume, product
#
# NB06（futures_continuous）需要：
# - 多个交易日期范围相互重叠的合约
# - 能够据以识别近月合约的成交量模式
# - 足够多的合约，以便检测换月并生成 adj_close


def generate_individual_futures(root: Path = TEST_DATA_ROOT) -> None:
    # 中文说明
    # 为 ES、NQ、CL 生成合成的 CME 单合约数据。
    #
    # NB06（构建连续合约）的主要要求：
    # - 合约的交易时段必须重叠（同期交易）
    # - 近月合约的成交量应当最高（以便根据成交量检测换月）
    # - 至少需要 3 个合约，且换月时点清晰可辨
    # - 需要足够多的数据点，以便根据换月价差生成 adj_close
    """Generate synthetic CME individual contract data for ES, NQ, CL.

    Key requirements from NB06 (continuous construction):
    - Contracts must overlap in time (concurrent trading)
    - Front month should have highest volume (for volume-based roll detection)
    - Need at least 3 contracts with clear roll transitions
    - Need enough data points for roll gaps to produce adj_close
    """
    individual_dir = root / "futures" / "market" / "individual"

    products = {
        "ES": {"base_price": 4500.0, "tick": 0.25},
        "NQ": {"base_price": 15500.0, "tick": 0.25},
        "CL": {"base_price": 75.0, "tick": 0.01},
    }

    # 合约月份：H=三月，M=六月，U=九月，Z=十二月
    # 合约月份编码在金融工具 ID 中。模拟 4 个季度合约，
    # 它们的交易期在 2024 年内相互重叠，并根据成交量换月。
    contract_specs = [
        # (instrument_id, start_day_offset, end_day_offset, is_front_until_day)
        # 合约 1（H24）：第 0-29 天为近月合约，随后换月至合约 2
        (49701, 0, 59, 29),
        # 合约 2（M24）：第 30-89 天为近月合约，随后换月至合约 3
        (49702, 15, 119, 89),
        # 合约 3（U24）：第 90-149 天为近月合约，随后换月至合约 4
        (49703, 75, 179, 149),
        # 合约 4（Z24）：从第 150 天起为近月合约
        (49704, 135, 209, 209),
    ]

    for product, cfg in products.items():
        prod_dir = individual_dir / product
        prod_dir.mkdir(parents=True, exist_ok=True)

        rows = []
        start = datetime(2024, 1, 2, 0, 0, 0)

        for inst_id, start_day, end_day, front_until in contract_specs:
            # 按品种调整 instrument_id，确保各标识符唯一
            if product == "NQ":
                inst_id += 1000
            elif product == "CL":
                inst_id += 2000

            for day_offset in range(start_day, end_day + 1):
                # 每天生成一根 K 线（类似小时线的数据，相邻记录间隔 24 小时）
                ts = start + timedelta(days=day_offset)

                # 价格小幅漂移
                base = cfg["base_price"] + RNG.normal(0, cfg["base_price"] * 0.002)
                o = round(base, 2)
                h = round(base + abs(RNG.normal(0, cfg["base_price"] * 0.001)), 2)
                l = round(base - abs(RNG.normal(0, cfg["base_price"] * 0.001)), 2)
                c = round(base + RNG.normal(0, cfg["base_price"] * 0.0005), 2)

                # 成交量：近月合约高，远月合约低
                if day_offset <= front_until:
                    vol = int(RNG.integers(10000, 50001))  # 近月合约：成交量高
                else:
                    vol = int(RNG.integers(100, 3001))  # 远月合约：成交量低

                rows.append(
                    {
                        "timestamp": ts,
                        "rtype": 35,
                        "publisher_id": 1,
                        "instrument_id": inst_id,
                        "open": o,
                        "high": h,
                        "low": l,
                        "close": c,
                        "volume": vol,
                        "product": product,
                    }
                )

        df = (
            pl.DataFrame(rows)
            .cast(
                {
                    "timestamp": pl.Datetime("ns", time_zone="UTC"),
                    "rtype": pl.UInt8,
                    "publisher_id": pl.UInt16,
                    "instrument_id": pl.UInt32,
                    "open": pl.Float64,
                    "high": pl.Float64,
                    "low": pl.Float64,
                    "close": pl.Float64,
                    "volume": pl.UInt64,
                }
            )
            .sort("timestamp")
        )

        out_file = prod_dir / "data.parquet"
        if _write(df, out_file, root):
            # 显示文字：期货单合约数据 `{product}`：`{len(df)}` 行 -> `{out_file}`
            print(f"  Futures individual {product}: {len(df)} rows -> {out_file}")
        else:
            # 显示文字：期货单合约数据 `{product}`：取自生产数据，已跳过写入
            print(f"  Futures individual {product}: production-sourced, left alone")


# ═════════════════════════════════════════════════════════════════════════════
# 6. Kalshi 事件（供第 04 章笔记本 13 使用）
# ═════════════════════════════════════════════════════════════════════════════
# 路径：ML4T_DATA_PATH / "prediction_markets" / "kalshi_events.parquet"
# 数据结构：timestamp (Date), symbol (str), open/high/low/close (Float64), volume (Int64)


def generate_kalshi_data(root: Path = TEST_DATA_ROOT) -> None:
    # 中文说明
    # 生成合成的 Kalshi 预测市场数据。
    """Generate synthetic Kalshi prediction market data."""
    pm_dir = root / "prediction_markets"
    pm_dir.mkdir(parents=True, exist_ok=True)

    # 5 个合约，每个合约 ~10 天 = ~50 行
    contracts = [
        "KXFED-27APR-T4.25",
        "KXFED-27APR-T4.50",
        "KXFED-27JUN-T4.00",
        "KXINFL-27MAR-T3.0",
        "KXGDP-27Q1-T2.0",
    ]

    rows = []
    base_date = date(2027, 3, 1)

    for contract in contracts:
        # 每个合约都有一个初始概率，随后该概率逐日变化
        base_prob = RNG.uniform(0.2, 0.8)
        for day in range(10):
            d = base_date + timedelta(days=day)
            # 概率按随机游走变化
            base_prob = max(0.01, min(0.99, base_prob + RNG.normal(0, 0.03)))
            o = round(base_prob, 2)
            h = round(min(0.99, base_prob + abs(RNG.normal(0, 0.02))), 2)
            l = round(max(0.01, base_prob - abs(RNG.normal(0, 0.02))), 2)
            c = round(max(0.01, min(0.99, base_prob + RNG.normal(0, 0.01))), 2)
            vol = int(RNG.integers(50, 5001))

            rows.append(
                {
                    "timestamp": d,
                    "symbol": contract,
                    "open": o,
                    "high": h,
                    "low": l,
                    "close": c,
                    "volume": vol,
                }
            )

    df = (
        pl.DataFrame(rows)
        .cast(
            {
                "timestamp": pl.Date,
                "open": pl.Float64,
                "high": pl.Float64,
                "low": pl.Float64,
                "close": pl.Float64,
                "volume": pl.Int64,
            }
        )
        .sort(["symbol", "timestamp"])
    )

    df.write_parquet(pm_dir / "kalshi_events.parquet")
    # 显示文字：Kalshi 事件：`{len(df)}` 行 -> `{pm_dir / 'kalshi_events.parquet'}`
    print(f"  Kalshi events: {len(df)} rows -> {pm_dir / 'kalshi_events.parquet'}")


# ═════════════════════════════════════════════════════════════════════════════
# 主程序
# ═════════════════════════════════════════════════════════════════════════════


def generate_all(root: Path = TEST_DATA_ROOT, *, quiet: bool = False) -> list[Path]:
    # 中文说明
    # 将所有合成测试数据写入 ``root`` 下，并返回已写入的文件列表。
    #
    # 先重置随机种子，使同一进程内的第二次调用能复现第一次的结果。否则，
    # 模块级生成器会从上次调用结束时的位置继续取数，生成的字节就会不同，
    # 这样该函数就无法用作 `Dataset.build`。
    #
    # 输出也取决于调用顺序，参见 `SEED`。
    """Write every synthetic fixture under ``root`` and return the files written.

    Reseeds first, so a second call in the same process reproduces the first. Without
    that the module-level generator carries its position across calls and the bytes
    differ, which would make this unusable as a `Dataset.build`.

    The call order is part of the output: see `SEED`.
    """
    global RNG
    RNG = np.random.default_rng(SEED)

    def say(message: str) -> None:
        if not quiet:
            print(message)

    say(f"Generating test microstructure data in {root}\n")
    for index, (label, generate) in enumerate(
        (
            ("ITCH Parsed Messages", generate_itch_messages),
            ("DataBento MBO", generate_mbo_data),
            ("AlgoSeek TAQ", generate_taq_data),
            ("IEX Parsed Data", generate_iex_data),
            ("CME Individual Futures", generate_individual_futures),
            ("Kalshi Prediction Markets", generate_kalshi_data),
        ),
        start=1,
    ):
        say(f"{'' if index == 1 else chr(10)}{index}. {label}")
        generate(root)
    say("\nDone.")

    written: list[Path] = []
    for relative in GENERATED_ROOTS:
        target = root / relative
        if target.is_dir():
            written.extend(
                sorted(
                    p
                    for p in target.rglob("*")
                    if p.is_file() and p.relative_to(root).as_posix() not in PRODUCTION_SOURCED
                )
            )
        elif target.is_file():
            written.append(target)
    return written


def main(argv: list[str] | None = None) -> int:
    # 中文说明
    # 在写入任何数据之前解析参数。
    #
    # 这里原先没有参数解析器，脚本会忽略无法识别的选项并继续运行。
    # 有一次，为了解脚本的用途，有人输入了 `--help`，结果脚本悄无声息地用较小的合成数据文件覆盖了四个测试数据文件。
    # 加入解析器后，遇到未知选项时，脚本会报错并在写入前退出。
    """Parse arguments before writing anything.

    There was no parser here, so an unrecognized flag was ignored and the script ran:
    `--help`, typed to find out what it did, silently overwrote four fixture files with
    smaller synthetic ones. A parser makes an unknown flag an error instead of a write.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--output-root",
        type=Path,
        default=TEST_DATA_ROOT,
        help=f"where to write (default: {TEST_DATA_ROOT})",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="generate to a scratch directory and report which outputs disagree with "
        "--output-root, writing nothing to it",
    )
    args = parser.parse_args(argv)

    if not args.check:
        generate_all(args.output_root)
        return 0

    import filecmp
    import tempfile

    with tempfile.TemporaryDirectory(prefix="generate-test-microstructure-") as scratch:
        written = generate_all(Path(scratch), quiet=True)
        disagree = []
        for produced in written:
            relative = produced.relative_to(scratch)
            existing = args.output_root / relative
            if not existing.exists():
                disagree.append((relative, "absent"))
            elif not filecmp.cmp(produced, existing, shallow=False):
                disagree.append((relative, "differs"))

    # 显示文字：共 `{len(written)}` 个输出，其中 `{len(written) - len(disagree)}` 个与 `{args.output_root}` 中的对应文件完全一致
    print(f"{len(written)} outputs, {len(written) - len(disagree)} reproduce {args.output_root}")
    for relative, why in disagree:
        print(f"  {why}: {relative}")
    return 1 if disagree else 0


if __name__ == "__main__":
    raise SystemExit(main())
