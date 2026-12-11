# 中文说明
# 为原本没有输入数据的笔记本生成合成中间数据。
#
# 运行一次即可为 test-data 仓库补充最少量的合成产物，让其余被跳过的笔记本
# 能够执行各自的代码路径。
#
# 用法：
#     uv run python tests/generate_skip_data.py --output ~/ml4t/test-data
#
# 以下产物全部生成在 ``intermediates/`` 下：
# 1. 用于分析引擎差异的预测数据（Ch16/07）
# 2. 信号质量汇总数据（Ch20/02）
# 3. MLOps 注册表和占位预测数据（Ch26/03、Ch26/06）
#
# 这里没有任何代码向 ``data/`` 写入数据。以前有两个生成器会写入该目录，但它们写入的位置
# 都没有程序读取：
#
# - ``generate_sec_10q_mda`` 以前写入 ``alternative/text/sp500_10q_mda.parquet``，其中包含
#   规范统一前使用的 ``mda_text`` 列，而 ``load_sp500_10q_mda`` 读取的文件是
#   ``equities/fundamentals/10q/sp500/reference/all_10q_filings.parquet``。后一个文件
#   来自生产数据，在
#   ``tests/create_test_data.py`` 中声明为 ``sec_filing_references``，因此 Ch10/09 一直使用真实的
#   数据模式运行，没有程序读取过合成副本。
# - ``enrich_adv_columns`` 以前向 ``etfs/etf_universe.parquet`` 和
#   ``equities/us_equities.parquet`` 添加 ``adv_21d``。这两个路径都不存在：测试夹具包含的是
#   ``etfs/market/`` 和 ``equities/market/us_equities/``，因此每次运行都会输出
#   “SKIP (not found)”。没有笔记本从这两个文件中的任何一个读取 ``adv_21d``。
#
# 让这个脚本不写入 ``data/``，就能明确列出生成测试夹具的全部脚本：
# ``tests/create_test_data.py`` 从生产数据生成测试数据，
# ``tests/generate_test_microstructure.py`` 生成合成数据，
# ``tests/test_every_fixture_file_has_a_producer.py`` 则根据这两个脚本
# 核查测试夹具。
#
# FNSPID 新闻测试夹具也不由本脚本生成。``tests/create_test_data.py`` 从生产数据中
# 抽样生成该夹具，其中的 ``fnspid_news`` 数据集将样本日期限制在
# us_equities 面板的日期范围内，使 07_news_return_signals 连接价格数据时能匹配到相应日期。
# 本脚本原先的合成数据生成器写入的是 2022-2024 年的数据，
# 已经超出了该面板的截止日期。
"""Generate synthetic intermediates for notebooks that would otherwise have no inputs.

Run once to enrich the test-data repo with minimal synthetic artifacts that let
the remaining skipped notebooks execute their code paths.

Usage:
    uv run python tests/generate_skip_data.py --output ~/ml4t/test-data

This generates, all of it under ``intermediates/``:
1. Engine divergence predictions (Ch16/07)
2. Signal quality synthesis data (Ch20/02)
3. MLOps registry and stub predictions (Ch26/03, Ch26/06)

Nothing here writes into ``data/``. Two generators used to, and both wrote where
nothing reads:

- ``generate_sec_10q_mda`` wrote ``alternative/text/sp500_10q_mda.parquet`` with a
  pre-canonical ``mda_text`` column, while ``load_sp500_10q_mda`` reads
  ``equities/fundamentals/10q/sp500/reference/all_10q_filings.parquet``. That file
  is production-sourced and declared as ``sec_filing_references`` in
  ``tests/create_test_data.py``, so Ch10/09 has been running against the real
  schema and the synthetic copy reached no reader.
- ``enrich_adv_columns`` added ``adv_21d`` to ``etfs/etf_universe.parquet`` and
  ``equities/us_equities.parquet``. Neither path exists: the fixture carries
  ``etfs/market/`` and ``equities/market/us_equities/``, so every run printed
  "SKIP (not found)". No notebook reads ``adv_21d`` from either file.

Keeping this script out of ``data/`` is what makes the fixture's producers
countable: ``tests/create_test_data.py`` derives from production and
``tests/generate_test_microstructure.py`` is synthetic, and
``tests/test_every_fixture_file_has_a_producer.py`` checks the fixture against
those two.

The FNSPID news fixture is not here either. It is subsampled from production by
``tests/create_test_data.py``, whose ``fnspid_news`` dataset bounds it by the
us_equities panel's date range so 07_news_return_signals' price join has dates to
land on; the synthetic generator that used to live here wrote 2022-2024, which is
past the end of that panel.
"""

import argparse
import json
import sqlite3
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

np.random.seed(42)

SYMBOLS_ETF = ["SPY", "QQQ", "IWM", "TLT", "GLD", "XLF", "XLK", "XLE", "EFA", "VWO"]
SYMBOLS_EQ = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "JPM", "V", "JNJ"]


def generate_engine_divergence_predictions(intermediates_dir: Path):
    # 中文说明
    # 为 Ch16/07 的引擎差异分析生成包含 model 列的预测数据。
    """Generate predictions with model column for Ch16/07 engine divergence."""
    out = intermediates_dir / "ch16_signal_method_comparison"
    out.mkdir(parents=True, exist_ok=True)

    dates = pl.date_range(date(2022, 1, 3), date(2023, 12, 29), "1d", eager=True)
    rows = []
    for d in dates:
        for sym in SYMBOLS_ETF[:5]:
            rows.append(
                {
                    "timestamp": d,
                    "symbol": sym,
                    "prediction": np.random.normal(0, 0.02),
                    "model": "ridge_a1.0",
                }
            )

    df = pl.DataFrame(rows)
    df.write_parquet(out / "predictions_with_model.parquet")
    # 显示文字：引擎差异：`{len(df)}` 行 -> `{out}`
    print(f"  Engine divergence: {len(df)} rows -> {out}")


def generate_signal_quality_data(intermediates_dir: Path):
    # 中文说明
    # 为 Ch20/02 的信号质量笔记本生成汇总数据。
    """Generate synthesis data for Ch20/02 signal quality notebook."""
    # 该笔记本读取 Ch20/01 中 aggregate_synthesis 的输出
    out = intermediates_dir / "ch20_synthesis"
    out.mkdir(parents=True, exist_ok=True)

    case_studies = [
        "etfs",
        "crypto_perps_funding",
        "nasdaq100_microstructure",
        "sp500_equity_option_analytics",
        "us_firm_characteristics",
        "fx_pairs",
        "cme_futures",
        "sp500_options",
        "us_equities_panel",
    ]
    models = ["linear/ridge", "gbm/leaves_15", "deep_learning/lstm", "tabular_dl/tabm_l"]

    # IC 对比数据
    ic_rows = []
    for cs in case_studies:
        for model in models:
            ic_rows.append(
                {
                    "case_study": cs,
                    "source": model,
                    "ic_mean": np.random.uniform(-0.02, 0.06),
                    "ic_std": np.random.uniform(0.01, 0.04),
                    "n_folds": 5,
                }
            )

    ic_df = pl.DataFrame(ic_rows)
    ic_df.write_parquet(out / "ic_comparison.parquet")

    # 汇总数据 JSON
    synthesis = {
        "case_studies": {
            cs: {
                "champion": {
                    "source": "gbm/leaves_15",
                    "sharpe": float(np.random.uniform(-0.5, 2.0)),
                },
                "holdout": {
                    "ic": float(np.random.uniform(-0.02, 0.1)),
                    "sharpe": float(np.random.uniform(-1, 3)),
                },
            }
            for cs in case_studies
        }
    }
    (out / "all_synthesis.json").write_text(json.dumps(synthesis, indent=2))
    # 显示文字：信号质量：IC 对比 + 汇总数据 -> `{out}`
    print(f"  Signal quality: IC comparison + synthesis -> {out}")


def generate_mlops_data(intermediates_dir: Path):
    # 中文说明
    # 生成供 Ch26/03 和 Ch26/06 读取的注册表和占位预测数据。
    """Generate the registry and stub predictions Ch26/03 and Ch26/06 read."""
    # Ch26/03 需要注册表中有一条 linear/lasso 验证运行记录
    out = intermediates_dir / "us_equities_panel" / "run_log"
    out.mkdir(parents=True, exist_ok=True)

    db_path = out / "registry.db"
    db = sqlite3.connect(str(db_path))
    db.execute("""
        CREATE TABLE IF NOT EXISTS training_runs (
            run_id TEXT PRIMARY KEY,
            entry_point TEXT,
            source TEXT,
            label TEXT,
            config_hash TEXT,
            created_at TEXT,
            ic_mean REAL,
            status TEXT DEFAULT 'completed'
        )
    """)
    db.execute("""
        CREATE TABLE IF NOT EXISTS prediction_sets (
            pred_id TEXT PRIMARY KEY,
            run_id TEXT,
            entry_point TEXT,
            source TEXT,
            label TEXT,
            config_hash TEXT,
            created_at TEXT,
            ic_mean REAL,
            n_rows INTEGER,
            pred_path TEXT
        )
    """)
    db.execute("""
        CREATE TABLE IF NOT EXISTS prediction_metrics (
            metric_id INTEGER PRIMARY KEY AUTOINCREMENT,
            pred_id TEXT,
            fold INTEGER,
            ic REAL,
            n_rows INTEGER
        )
    """)

    # 插入几条合成的运行记录
    for i, (source, ic) in enumerate(
        [
            ("linear/ridge_a1.0", 0.025),
            ("linear/lasso_a0.01", 0.018),
            ("gbm/leaves_15_mae", 0.042),
        ]
    ):
        run_id = f"run_{i:03d}"
        pred_id = f"pred_{i:03d}"
        db.execute(
            "INSERT OR REPLACE INTO training_runs VALUES (?,?,?,?,?,?,?,?)",
            (
                run_id,
                "06_linear" if "linear" in source else "07_gbm",
                source,
                "fwd_ret_1d",
                f"hash_{i}",
                "2026-01-01T00:00:00",
                ic,
                "completed",
            ),
        )
        db.execute(
            "INSERT OR REPLACE INTO prediction_sets VALUES (?,?,?,?,?,?,?,?,?,?)",
            (
                pred_id,
                run_id,
                "06_linear" if "linear" in source else "07_gbm",
                source,
                "fwd_ret_1d",
                f"hash_{i}",
                "2026-01-01T00:00:00",
                ic,
                1000,
                f"predictions/{pred_id}.parquet",
            ),
        )
        for fold in range(5):
            db.execute(
                "INSERT INTO prediction_metrics (pred_id, fold, ic, n_rows) VALUES (?,?,?,?)",
                (pred_id, fold, ic + np.random.normal(0, 0.005), 200),
            )

    db.commit()
    db.close()
    # 显示文字：MLOps 注册表：3 条运行记录 -> `{db_path}`
    print(f"  MLOps registry: 3 runs -> {db_path}")

    # 为注册表中的条目生成占位预测数据
    preds_dir = out.parent / "predictions"
    preds_dir.mkdir(parents=True, exist_ok=True)
    dates = pl.date_range(date(2023, 1, 2), date(2023, 12, 29), "1d", eager=True)
    for i in range(3):
        rows = []
        for d in dates:
            for sym in SYMBOLS_EQ[:5]:
                rows.append(
                    {
                        "timestamp": d,
                        "symbol": sym,
                        "prediction": np.random.normal(0, 0.02),
                        "fold": np.random.randint(0, 5),
                    }
                )
        df = pl.DataFrame(rows)
        df.write_parquet(preds_dir / f"pred_{i:03d}.parquet")
    # 显示文字：MLOps 预测数据：3 个文件 -> `{preds_dir}`
    print(f"  MLOps predictions: 3 files -> {preds_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate synthetic intermediates for skipped notebooks"
    )
    parser.add_argument("--output", required=True, help="Test data repo root")
    args = parser.parse_args()

    intermediates_dir = Path(args.output) / "intermediates"

    # 显示文字：正在为被跳过的笔记本生成合成中间数据...
    print("Generating synthetic intermediates for skipped notebooks...")
    print()

    # 显示文字：[1/3] 用于分析引擎差异的预测数据（Ch16/07）...
    print("[1/3] Engine divergence predictions (Ch16/07)...")
    generate_engine_divergence_predictions(intermediates_dir)

    # 显示文字：[2/3] 信号质量汇总数据（Ch20/02）...
    print("[2/3] Signal quality synthesis data (Ch20/02)...")
    generate_signal_quality_data(intermediates_dir)

    # 显示文字：[3/3] MLOps 注册表和预测数据（Ch26/03、Ch26/06）...
    print("[3/3] MLOps registry and predictions (Ch26/03, Ch26/06)...")
    generate_mlops_data(intermediates_dir)

    print()
    # 显示文字：完成！现在请将更改提交到 test-data 仓库，并更新 overrides.yaml。
    print("Done! Now commit changes to the test-data repo and update overrides.yaml.")


if __name__ == "__main__":
    main()
