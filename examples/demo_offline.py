# free signals: https://194-242-56-10.sslip.io/m/gh
"""离线示例: 合成数据跑通 DCA-Lab 全流程(无需联网).

生成 3 年合成行情(两资产一涨一跌), 对比"固定定投"与"年度再平衡",
打印指标表并输出权重图到 examples/output_demo/。

运行: python examples/demo_offline.py
"""
from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dcalab.analytics.metrics import format_summary, summarize
from dcalab.core.asset import cn_etf, us_stock
from dcalab.data.price_frame import PriceFrame
from dcalab.data.source import DataSource
from dcalab.engine.engine import BacktestEngine
from dcalab.strategy.base import FreqSpec
from dcalab.strategy.templates import DCAStrategy, RebalanceStrategy

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def business_days(start: date, end: date) -> list[date]:
    days, d = [], start
    while d <= end:
        if d.weekday() < 5:
            days.append(d)
        d += timedelta(days=1)
    return days


class MemorySource(DataSource):
    """内存数据源: 演示用, 生产请用 AKShareSource / CSVSource."""

    name = "memory"

    def __init__(self, frames: dict[str, PriceFrame]):
        self.frames = frames

    def fetch(self, asset, start, end):
        pf = self.frames[asset.symbol]
        return PriceFrame(asset.symbol, pf.frame.loc[pd.Timestamp(start):pd.Timestamp(end)], self.name)


import pandas as pd  # noqa: E402

def build_synthetic() -> MemorySource:
    """UP 每月+2.5% / DOWN 每月-1.5% + 噪声, 2022-2024 三年."""
    days = business_days(date(2022, 1, 1), date(2024, 12, 31))
    rng = pd.DataFrame({"date": days})
    closes_up, closes_down = [], []
    p_up, p_down = 10.0, 50.0
    last_month = None
    for d in days:
        if last_month is not None and d.month != last_month:
            p_up *= 1.025
            p_down *= 0.985
        last_month = d.month
        noise = (hash(d.day) % 100 - 50) / 5000  # 确定性微噪声
        closes_up.append(round(p_up * (1 + noise), 4))
        closes_down.append(round(p_down * (1 - noise), 4))
    idx = pd.DatetimeIndex(pd.to_datetime(days))
    return MemorySource({
        "UP": PriceFrame("UP", pd.DataFrame({"close": closes_up}, index=idx), "synthetic"),
        "DOWN": PriceFrame("DOWN", pd.DataFrame({"close": closes_down}, index=idx), "synthetic"),
    })


def main() -> None:
    src = build_synthetic()
    # 注意: 小额定投美股请用 us_stock(..., round_lot=0.0001) 启用碎股,
    # 否则整手规则下现金会沉淀(见 README 设计决策 #4)
    assets = {"UP": cn_etf("UP", "上涨资产", round_lot=1), "DOWN": cn_etf("DOWN", "震荡资产", round_lot=1)}
    targets = {"UP": 0.6, "DOWN": 0.4}

    s1 = DCAStrategy(assets=assets, targets=targets, amount=5000,
                     start=date(2022, 1, 1), end=date(2024, 12, 31))
    r1 = BacktestEngine(source=src, strategy=s1).run()

    s2 = RebalanceStrategy(assets=assets, targets=targets, amount=5000,
                           start=date(2022, 1, 1), end=date(2024, 12, 31),
                           invest_freq=FreqSpec("M", 0), rebalance_freq=FreqSpec("Q", 0),
                           threshold=0.05)
    r2 = BacktestEngine(source=src, strategy=s2).run()

    print("=" * 60)
    print("策略1: 固定定投 60/40")
    print(format_summary(summarize(r1)))
    print()
    print("策略2: 定投 + 季度再平衡(阈值5%)")
    print(format_summary(summarize(r2)))

    out = ROOT / "examples" / "output_demo"
    out.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(r1.equity_curve.index, r1.equity_curve.values, label="固定定投", color="#c0392b")
    ax.plot(r2.equity_curve.index, r2.equity_curve.values, label="季度再平衡", color="#2980b9")
    ax.set_title("离线示例: 上涨资产60% + 震荡资产40%, 每月5000元")
    ax.set_ylabel("CNY")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "demo_compare.png", dpi=130)
    print(f"\n图已保存: {out / 'demo_compare.png'}")


if __name__ == "__main__":
    main()
