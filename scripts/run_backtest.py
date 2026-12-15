# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
﻿"""回测CLI入口.

用法示例:
  conda run -n quant python scripts/run_backtest.py --strategy strategies/demo_dca.py
  conda run -n quant python scripts/run_backtest.py --strategy strategies/demo_dca.py \
      --start 2022-01-01 --end 2024-12-31 --no-plot
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from datetime import date
from pathlib import Path

# 支持从项目根目录直接运行
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dcalab.analytics.metrics import format_summary, summarize  # noqa: E402
from dcalab.data.akshare_source import AKShareSource  # noqa: E402
from dcalab.data.cache import PriceCache  # noqa: E402
from dcalab.engine.engine import BacktestEngine  # noqa: E402


def load_strategy(path: Path):
    """从python文件加载 `strategy` 变量(Strategy实例)."""
    spec = importlib.util.spec_from_file_location("user_strategy", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    strategy = getattr(mod, "strategy", None)
    if strategy is None:
        raise SystemExit(f"{path} 中未找到 `strategy` 变量(应为Strategy实例)")
    return strategy


def main() -> None:
    ap = argparse.ArgumentParser(description="dcalab 回测")
    ap.add_argument("--strategy", required=True, help="策略文件路径(.py, 内含 strategy 变量)")
    ap.add_argument("--start", type=str, default=None, help="覆盖策略起始日 YYYY-MM-DD")
    ap.add_argument("--end", type=str, default=None, help="覆盖策略结束日 YYYY-MM-DD")
    ap.add_argument("--capital", type=float, default=0.0, help="初始资金CNY(默认0, 纯定投)")
    ap.add_argument("--no-plot", action="store_true", help="不生成图表")
    ap.add_argument("--out", type=str, default="output", help="输出目录")
    ap.add_argument("--no-cache", action="store_true", help="不使用本地缓存(强制重新拉取)")
    args = ap.parse_args()

    strategy = load_strategy(Path(args.strategy))
    start = date.fromisoformat(args.start) if args.start else strategy.start
    end = date.fromisoformat(args.end) if args.end else strategy.end

    source = AKShareSource()
    cache = None if args.no_cache else PriceCache(ROOT / "data" / "cache")

    engine = BacktestEngine(source=source, cache=cache, initial_cash=args.capital)
    print(f"回测区间: {start} ~ {end}")
    print(f"标的池: {list(strategy.universe)}")
    print("拉取数据中(首次运行联网, 之后读缓存)...")
    result = engine.run(strategy=strategy, start=start, end=end)

    summary = summarize(result)
    print(format_summary(summary))

    # 明细落盘
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    result.trades.to_csv(out / "trades.csv", index=False, encoding="utf-8-sig")
    result.equity_curve.to_frame().to_csv(out / "equity.csv", encoding="utf-8-sig")
    result.weights.to_csv(out / "weights.csv", encoding="utf-8-sig")

    if not args.no_plot:
        from dcalab.report.plot import plot_result
        imgs = plot_result(result, out_dir=str(out), title=Path(args.strategy).stem)
        print("\n图表已生成:")
        for p in imgs:
            print(f"  {p}")
    print(f"\n明细已保存到 {out.resolve()}")


if __name__ == "__main__":
    main()
