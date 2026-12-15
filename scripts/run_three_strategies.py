"""三策略对比回测: 每月定投 SPY/QQQ/GLD (VOO/QQQM/GLDM 的底层资产代理).

策略1: 固定 40/40/20 定投, 不调仓
策略2: 固定 40/40/20 定投 + 每年恢复比例(年度再平衡)
策略3: 动量暂停定投 - 每月独立判断各资产近12个月年化收益,
       超过该资产"长期平均年化基准"的资产暂停, 其份额按 40/40/20 比例转投其余资产
       (若全部暂停则现金留存)

用法:
  python scripts/run_three_strategies.py                     # 全历史(默认 2004-11-18 起)
  python scripts/run_three_strategies.py --start 2016-11-17  # 近10年
  python scripts/run_three_strategies.py --start ... --end ... --monthly 5000 --tag myrun

每次运行在 output/three_strategies/<run_tag>/ 下生成独立结果文件夹:
  compare_equity.png / compare_drawdown.png / s1~s3_operations.png
  summary.csv / meta.json / s3_pause_log.csv / 各策略 trades/equity/weights CSV
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dcalab.analytics.metrics import summarize
from dcalab.core.asset import us_stock
from dcalab.data.akshare_source import AKShareSource
from dcalab.data.cache import PriceCache
from dcalab.engine.engine import BacktestEngine
from dcalab.strategy.base import FreqSpec, Strategy
from dcalab.strategy.templates import DCAStrategy, RebalanceStrategy

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

DATA_START = date(2004, 11, 18)   # GLD 上市日, 三资产共同可得起点
DEFAULT_END = date(2026, 11, 16)
MONTHLY_DEFAULT = 5000.0
TARGETS = {"SPY": 0.4, "QQQ": 0.4, "GLD": 0.2}
OUT_BASE = ROOT / "output" / "three_strategies"

# 策略3的"长期平均年化收益"基准: 各资产可得全历史(2004-11起)的年化收益
BENCH_OVERRIDES: dict[str, float] = {}


# ---- 数据 --------------------------------------------------------------------

def load_frames(source: AKShareSource, cache: PriceCache, start: date, end: date):
    """拉取/合并三资产 + 汇率(缓存双向校验补拉), 返回 (assets, frames, fx)."""
    from dcalab.core.asset import Currency

    assets = {
        "SPY": us_stock("107.SPY", "标普500ETF", round_lot=0.0001),
        "QQQ": us_stock("105.QQQ", "纳斯达克100ETF", round_lot=0.0001),
        "GLD": us_stock("107.GLD", "黄金ETF", round_lot=0.0001),
    }
    frames = {}
    for sym, a in assets.items():
        cached = cache.load("us_stock", a.symbol)
        if cached is None or len(cached) == 0:
            pf = source.fetch(a, start, end)
            merged = cache.merge("us_stock", a.symbol, pf.frame)
        else:
            head, tail = cached.index[0].date(), cached.index[-1].date()
            merged = cached
            if head > start:
                seg = source.fetch(a, start, head - pd.Timedelta(days=1))
                merged = cache.merge("us_stock", a.symbol, seg.frame)
            if tail < end:
                seg = source.fetch(a, tail + pd.Timedelta(days=1), end)
                merged = cache.merge("us_stock", a.symbol, seg.frame)
        frames[sym] = merged.loc[pd.Timestamp(start):pd.Timestamp(end)]

    cached_fx = cache.load("fx_USD", "USD")
    if cached_fx is None or len(cached_fx) == 0:
        fxf = source.fetch_fx(Currency.USD, start, end)
        fx = cache.merge("fx_USD", "USD", fxf)
    else:
        head, tail = cached_fx.index[0].date(), cached_fx.index[-1].date()
        merged_fx = cached_fx
        if head > start:
            seg = source.fetch_fx(Currency.USD, start, head - pd.Timedelta(days=1))
            merged_fx = cache.merge("fx_USD", "USD", seg)
        if tail < end:
            seg = source.fetch_fx(Currency.USD, tail + pd.Timedelta(days=1), end)
            merged_fx = cache.merge("fx_USD", "USD", seg)
        fx = merged_fx
    fx = fx.loc[pd.Timestamp(start):pd.Timestamp(end)]
    return assets, frames, fx


def calc_benchmarks(full_frames: dict[str, pd.DataFrame]) -> dict[str, float]:
    """各资产全历史(2004-11起)年化收益, 作为策略3的长期平均基准.

    注意: 基准始终用 DATA_START 起的全历史计算, 与回测窗口无关.
    """
    bench = {}
    for sym, df in full_frames.items():
        s = df["close"].dropna()
        if BENCH_OVERRIDES.get(sym):
            bench[sym] = BENCH_OVERRIDES[sym]
            continue
        years = (s.index[-1] - s.index[0]).days / 365.25
        bench[sym] = (s.iloc[-1] / s.iloc[0]) ** (1 / years) - 1
    return bench


# ---- 策略3 -------------------------------------------------------------------

class MomentumPauseDCA(Strategy):
    """各资产独立动量判断, 暂停超基准资产, 份额按 40/40/20 相对比例转投其余资产."""

    def __init__(self, assets, bench: dict[str, float],
                 amount: float, start: date, end: date):
        super().__init__()
        self.universe = dict(assets)
        self.bench = dict(bench)
        self.start, self.end = start, end
        self.investment_freq = FreqSpec("M", 0)
        self.monthly_investment = amount
        self.paused_log: list[tuple[date, list[str], float]] = []

    def cashflow_on(self, dt: date) -> float:
        if self.investment_freq.is_due(dt, self._seen_dates):
            return self.monthly_investment
        return 0.0

    def on_bar(self, ctx) -> None:
        if not self.investment_freq.is_due(ctx.dt, self._seen_dates):
            return
        cash = ctx.portfolio.cash
        if cash <= 0:
            return
        paused, active = [], []
        for sym in self.universe:
            ann = self._trailing_ann(ctx, sym)
            if ann is not None and ann > self.bench.get(sym, 0.10):
                paused.append(sym)
            else:
                active.append(sym)
        self.paused_log.append((ctx.dt, list(paused), cash))
        if not active:
            return  # 全部暂停: 现金留存
        weights = {s: TARGETS[s] for s in active}
        total_w = sum(weights.values())
        for s in active:
            v = cash * weights[s] / total_w
            if v > 0:
                ctx.buy(self.universe[s], value=v)

    def _trailing_ann(self, ctx, sym: str) -> float | None:
        """近12个月收益年化(252交易日); history 列名兼容 universe 键与资产符号."""
        for col in (sym, getattr(self.universe[sym], "symbol", sym)):
            if col in ctx.history.columns:
                h = ctx.history[col].dropna()
                break
        else:
            return None
        if len(h) < 200:
            return None
        n = min(252, len(h) - 1)
        p_now = h.iloc[-1]
        p_then = h.iloc[-1 - n]
        if p_then <= 0:
            return None
        return (p_now / p_then) ** (252.0 / n) - 1


# ---- 内存数据源 ---------------------------------------------------------------

def _make_static_source(frames: dict[str, pd.DataFrame], fx: pd.DataFrame,
                        assets: dict):
    """frames 以策略符号为键, 转成资产符号(107.SPY等)为键供引擎查询."""
    from dcalab.data.price_frame import PriceFrame
    from dcalab.data.source import DataSource

    by_asset_symbol = {assets[sym].symbol: df for sym, df in frames.items()}

    class _Static(DataSource):
        name = "prefetched"

        def __init__(self):
            self.fx = {"USD": fx}
            self.fetch_calls: list[str] = []

        def fetch(self, asset, s, e):
            self.fetch_calls.append(asset.symbol)
            return PriceFrame(asset.symbol, by_asset_symbol[asset.symbol].loc[pd.Timestamp(s):pd.Timestamp(e)], self.name)

        def fetch_fx(self, currency, s, e):
            return self.fx[currency.value].loc[pd.Timestamp(s):pd.Timestamp(e)]

    return _Static()


# ---- 输出 --------------------------------------------------------------------

def plot_compare(results: dict, out_dir: Path, invested_label: str) -> None:
    fig, ax = plt.subplots(figsize=(13, 6.5))
    colors = ["#c0392b", "#2980b9", "#27ae60"]
    for (name, r), c in zip(results.items(), colors):
        ax.plot(r.equity_curve.index, r.equity_curve.values, label=name, linewidth=1.5, color=c)
    f1 = results["策略1 固定比例定投"].cashflows.copy()
    f1["date"] = pd.to_datetime(f1["date"])
    invested = f1.set_index("date")["amount"].cumsum()
    idx = results["策略1 固定比例定投"].equity_curve.index
    invested = invested.reindex(idx.union(invested.index)).ffill().reindex(idx).fillna(0)
    ax.plot(idx, invested.values, label="累计投入", linestyle="--", color="#7f8c8d", linewidth=1.2)
    ax.set_title(f"三策略市值对比 ({invested_label})")
    ax.set_ylabel("CNY")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "compare_equity.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(13, 4.5))
    for (name, r), c in zip(results.items(), colors):
        dd = r.equity_curve / r.equity_curve.cummax() - 1
        ax.plot(dd.index, dd.values * 100, label=name, linewidth=1.1, color=c)
    ax.set_title("三策略回撤对比 (%)")
    ax.set_ylabel("%")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "compare_drawdown.png", dpi=150)
    plt.close(fig)


def plot_operations(results: dict, out_dir: Path) -> None:
    for (name, r), tag in zip(results.items(), ["s1", "s2", "s3"]):
        fig, axes = plt.subplots(2, 1, figsize=(13, 7.5), sharex=True,
                                 gridspec_kw={"height_ratios": [2.2, 1]})
        ax = axes[0]
        ax.plot(r.equity_curve.index, r.equity_curve.values, color="#c0392b", linewidth=1.4, label="市值")
        buys = r.trades[r.trades["side"] == "BUY"].groupby("date")["value_cny"].sum()
        sells = r.trades[r.trades["side"] == "SELL"].groupby("date")["value_cny"].sum()
        ax.vlines(pd.to_datetime(pd.Index(buys.index)), 0, r.equity_curve.max() * 0.35,
                  color="#27ae60", alpha=0.25, linewidth=0.8)
        if len(sells):
            ax.vlines(pd.to_datetime(pd.Index(sells.index)), 0, r.equity_curve.max() * 0.35,
                      color="#e67e22", alpha=0.45, linewidth=1.0)
        ax.set_title(f"{name} —— 操作与市值 (绿=买入日, 橙=卖出/调仓日)")
        ax.set_ylabel("CNY")
        ax.legend()
        ax.grid(alpha=0.3)
        ax2 = axes[1]
        r.weights.plot.area(ax=ax2, stacked=True, alpha=0.85, colormap="tab20")
        ax2.set_ylabel("权重")
        ax2.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8)
        ax2.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / f"{tag}_operations.png", dpi=150)
        plt.close(fig)


def save_outputs(results: dict, summaries: list[dict], s3, out_dir: Path,
                 meta: dict) -> None:
    pd.DataFrame(summaries).to_csv(out_dir / "summary.csv", index=False, encoding="utf-8-sig")
    (out_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    if s3.paused_log:
        pl = pd.DataFrame([(d, ",".join(p) if p else "-", c) for d, p, c in s3.paused_log],
                          columns=["date", "paused", "cash"])
        pl.to_csv(out_dir / "s3_pause_log.csv", index=False, encoding="utf-8-sig")
    for (name, r), tag in zip(results.items(), ["s1", "s2", "s3"]):
        r.equity_curve.to_frame("equity").to_csv(out_dir / f"{tag}_equity.csv", encoding="utf-8-sig")
        r.trades.to_csv(out_dir / f"{tag}_trades.csv", index=False, encoding="utf-8-sig")
        r.weights.to_csv(out_dir / f"{tag}_weights.csv", encoding="utf-8-sig")


def new_run_dir(tag: str | None) -> Path:
    """每次运行新建独立文件夹: <tag> 或 日期_时间 后缀, 已存在则追加序号."""
    OUT_BASE.mkdir(parents=True, exist_ok=True)
    if tag:
        run_dir = OUT_BASE / tag
        if run_dir.exists():
            i = 2
            while (OUT_BASE / f"{tag}_{i}").exists():
                i += 1
            run_dir = OUT_BASE / f"{tag}_{i}"
        run_dir.mkdir(parents=True)
        return run_dir
    # 默认: 日期_时分秒
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return OUT_BASE / ts


# ---- 主流程 --------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="三策略对比回测 (SPY/QQQ/GLD)")
    ap.add_argument("--start", type=str, default=None, help="回测起点 YYYY-MM-DD (默认全历史 2004-11-18)")
    ap.add_argument("--end", type=str, default=DEFAULT_END.isoformat(), help="回测终点 YYYY-MM-DD")
    ap.add_argument("--monthly", type=float, default=MONTHLY_DEFAULT, help="每月定投金额 CNY")
    ap.add_argument("--tag", type=str, default=None, help="输出文件夹名(默认日期_时间)")
    args = ap.parse_args()

    start = date.fromisoformat(args.start) if args.start else DATA_START
    end = date.fromisoformat(args.end)
    monthly = args.monthly
    if start >= end:
        raise SystemExit(f"起止日期非法: {start} ~ {end}")

    out_dir = new_run_dir(args.tag)
    print(f"输出文件夹: {out_dir}")

    source = AKShareSource()
    cache = PriceCache(ROOT / "data" / "cache")
    print("拉取/读取数据(优先本地缓存)...")
    assets, frames, fx = load_frames(source, cache, start, end)
    for sym, df in frames.items():
        print(f"  {sym}: {df.index[0].date()} -> {df.index[-1].date()} rows={len(df)}")

    # 基准: 始终用全历史计算(与回测窗口无关)
    _, full_frames, _ = load_frames(source, cache, DATA_START, DEFAULT_END)
    bench = calc_benchmarks(full_frames)
    print("长期年化基准(全历史):", {k: f"{v*100:.2f}%" for k, v in bench.items()})

    src = _make_static_source(frames, fx, assets)

    results = {}
    s1 = DCAStrategy(assets=assets, targets=TARGETS, amount=monthly, start=start, end=end)
    results["策略1 固定比例定投"] = BacktestEngine(source=src, strategy=s1).run()

    s2 = RebalanceStrategy(assets=assets, targets=TARGETS, amount=monthly,
                           start=start, end=end,
                           invest_freq=FreqSpec("M", 0),
                           rebalance_freq=FreqSpec("Y", 0),
                           threshold=0.0)
    results["策略2 定投+年度再平衡"] = BacktestEngine(source=src, strategy=s2).run()

    s3 = MomentumPauseDCA(assets=assets, bench=bench, amount=monthly, start=start, end=end)
    results["策略3 动量暂停定投"] = BacktestEngine(source=src, strategy=s3).run()

    # ---- 汇总 ------------------------------------------------------------------
    summaries = []
    for name, r in results.items():
        s = summarize(r)
        summaries.append({
            "策略": name,
            "累计投入(CNY)": s["累计投入(CNY)"],
            "期末市值(CNY)": s["期末市值(CNY)"],
            "累计收益(CNY)": s["累计收益(CNY)"],
            "简单收益率": s["累计收益率(简单)"],
            "XIRR年化": s["XIRR年化"] if s["XIRR年化"] is not None else np.nan,
            "TWR年化": s["TWR年化"],
            "年化波动": s["年化波动率"],
            "最大回撤": s["最大回撤"],
            "夏普": s["夏普比率(rf=2%)"],
            "卡玛": s["卡玛比率"],
            "期末现金": r.portfolio.cash,
        })
    df_sum = pd.DataFrame(summaries)
    print()
    print(df_sum.to_string(index=False))

    meta = {
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "start": start.isoformat(),
        "end": end.isoformat(),
        "monthly_investment": monthly,
        "targets": TARGETS,
        "assets": {sym: a.symbol for sym, a in assets.items()},
        "benchmarks_full_history": {k: round(v, 6) for k, v in bench.items()},
        "data_source": "akshare 1.20.65 东财 stock_us_hist_em (前复权) + 中行 fx_boc_rate_sina",
        "fx_range": [str(fx.index[0].date()), str(fx.index[-1].date())],
        "note": "VOO/QQQM/GLDM 用底层资产代理 SPY/QQQ/GLD 回测; 黄金30年数据不可得, 窗口受GLD上市日(2004-11)限制",
    }

    plot_compare(results, out_dir, f"每月{monthly:,.0f}元, 40/40/20, {start}~{end}")
    plot_operations(results, out_dir)
    save_outputs(results, summaries, s3, out_dir, meta)
    print(f"\n回测完成, 结果已保存: {out_dir}")


if __name__ == "__main__":
    main()
