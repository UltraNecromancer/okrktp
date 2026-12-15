# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
﻿"""科学增强策略回测: 策略4 防御倾斜定投 vs 基准策略1-3.

策略4 最终版设计(基于22年实证, 参数固定不拟合):
1. 防御动量倾斜: 名义锚40/40/20 + 12-1动量截面z(截±2)×15%倾斜;
   资产63日波动超其历史中位数1.3倍时该资产倾斜减半(波动升高少追高)
2. 黄金相关门槛: GLD与权益组合63日相关<0.3时黄金足额20%;
   相关>=0.3时黄金减半、差额留现金储备(对冲失效期防守, 恢复后回补)
3. 危机敞口: 组合63日波动>13% 且 任一资产21日跌幅<-8% 双确认后,
   敞口降至clip(13%/波动, 0.4, 1.0); 平时满仓不折腾
4. 带式再平衡: 卖出须超 max(5pp绝对, 25%相对)带宽; 买入总是执行(新钱+储备部署)
5. 每月定投金额不变(默认5000元)

用法:
  python scripts/run_scientific_strategy.py --start 2016-11-17 --end 2026-11-16 --tag sci_10y
  python scripts/run_scientific_strategy.py --tag sci_full_2004_2026
"""
from __future__ import annotations

import argparse
import importlib.util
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
from dcalab.data.source import DataSource
from dcalab.engine.engine import BacktestEngine
from dcalab.strategy.base import FreqSpec, Strategy

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# 复用三策略脚本的数据加载/基准/策略3实现
spec = importlib.util.spec_from_file_location("rts", ROOT / "scripts" / "run_three_strategies.py")
rts = importlib.util.module_from_spec(spec)
sys.modules["rts"] = rts
spec.loader.exec_module(rts)


# ---- 策略4: 风险预算定投 ------------------------------------------------------

class RiskBudgetDCA(Strategy):
    """防御倾斜定投 (最终版v5).

    设计原则(基于22年实证, 参数固定不拟合):
    - 收益来自"持有+新钱部署", 风险控制来自"结构性配置"而非择时;
    - 黄金是有效的权益对冲(2022年美股-19%时黄金USD仅-0.8%), 但其有效性
      随相关性状态变化——相关升高时降低黄金权重、提高现金储备;
    - 动量倾斜有界(±15%), 危机期(高波动+急跌)双确认后降敞口, 恢复即回补.

    组件:
    1. 防御动量倾斜: 12-1动量截面z(截±2)×15%倾斜, 但资产自身63日波动
       超其两年中位数1.3倍时倾斜减半(波动升高则少追)
    2. 黄金相关门槛: GLD与权益组合63日相关<0.3 → 黄金足额(0.2);
       相关>=0.3 → 黄金权重减半, 差额留作现金储备(相关恢复后回补)
    3. 危机敞口: 组合63日波动>13% 且 任一资产21日跌幅<-8% → 敞口降至
       clip(0.13/波动, 0.4, 1.0); 双确认防单指标滞后误降
    4. 带式再平衡: 卖出须超 max(5pp, 25%相对)带宽; 买入总是执行
    """

    TARGET_VOL = 0.13
    DD_CONFIRM = -0.08
    CORR_GATE = 0.3

    def __init__(self, assets: dict, amount: float, start: date, end: date,
                 vol_window: int = 63, mom_window: int = 252, mom_skip: int = 21,
                 tilt: float = 0.15, band_abs: float = 0.05, band_rel: float = 0.25,
                 w_floor: float = 0.02):
        super().__init__()
        self.universe = dict(assets)
        self.start, self.end = start, end
        self.investment_freq = FreqSpec("M", 0)
        self.monthly_investment = amount
        self.vol_window = vol_window
        self.mom_window = mom_window
        self.mom_skip = mom_skip
        self.tilt = tilt
        self.band_abs = band_abs
        self.band_rel = band_rel
        self.w_floor = w_floor
        self.lookback_days = 700  # 覆盖波动中位数两年窗口
        self.diag: list[dict] = []

    def cashflow_on(self, dt: date) -> float:
        if self.investment_freq.is_due(dt, self._seen_dates):
            return self.monthly_investment
        return 0.0

    # ---- 权重与敞口 -----------------------------------------------------------

    def _hist(self, ctx) -> pd.DataFrame:
        h = ctx.history
        ren = {}
        for sym, asset in self.universe.items():
            if asset.symbol in h.columns:
                ren[asset.symbol] = sym
            elif sym in h.columns:
                ren[sym] = sym
        return h[list(ren.keys())].rename(columns=ren) if ren else pd.DataFrame(index=h.index)

    def _tilted_weights(self, h: pd.DataFrame, rets: pd.DataFrame) -> dict[str, float]:
        """防御动量倾斜: 锚×(1+tilt×z), 波动升高资产倾斜减半."""
        anchor = dict(rts.TARGETS)
        if len(h) < self.mom_window + 1:
            return anchor
        mom = {}
        for sym in anchor:
            s = h[sym].dropna()
            if len(s) < self.mom_window + 1:
                return anchor
            p_base = s.iloc[-self.mom_window - 1]
            p_skip = s.iloc[-self.mom_skip]
            if p_base <= 0:
                return anchor
            mom[sym] = p_skip / p_base - 1.0
        vals = np.array(list(mom.values()))
        std = vals.std(ddof=0)
        if std < 1e-12:
            return anchor
        z = {sym: float(np.clip((m - vals.mean()) / std, -2.0, 2.0)) for sym, m in mom.items()}
        eff = {sym: self.tilt for sym in anchor}
        if len(rets) >= self.vol_window and len(rets) >= 504:
            vols_now = rets.iloc[-self.vol_window:].std() * np.sqrt(252)
            vols_med = rets.std() * np.sqrt(252)  # 全历史中位数(≈两年滚动回看)
            for sym in eff:
                if vols_med.get(sym, 0) > 0 and vols_now.get(sym, 0) > 1.3 * vols_med[sym]:
                    eff[sym] = self.tilt / 2
        adj = {sym: max(anchor[sym] * (1.0 + eff[sym] * z[sym]), self.w_floor) for sym in anchor}
        total = sum(adj.values())
        return {s: a / total for s, a in adj.items()}

    def _gold_gate(self, rets: pd.DataFrame, w: dict[str, float]) -> tuple[dict[str, float], float]:
        """黄金相关门槛: 相关>=0.3 时黄金减半, 差额留现金储备. 返回 (权重, 现金比例)."""
        names = [s for s in w if s != "GLD"]
        if "GLD" not in w or len(rets) < self.vol_window:
            return w, 0.0
        corr = rets["GLD"].iloc[-self.vol_window:].corr(
            (rets[names] * np.array([w[n] for n in names])).sum(axis=1).iloc[-self.vol_window:])
        if pd.isna(corr) or corr < self.CORR_GATE:
            return w, 0.0
        w2 = dict(w)
        cut = w2["GLD"] / 2
        w2["GLD"] = w2["GLD"] / 2
        # 权益按比例恢复到 1 - cut(名义权重, 实际由现金比例控制总敞口)
        eq_total = sum(w2[n] for n in names)
        for n in names:
            w2[n] = w2[n] * (1.0 - w2["GLD"]) / eq_total
        return w2, cut

    def _exposure(self, rets: pd.DataFrame, w: dict[str, float], h: pd.DataFrame) -> tuple[float, float]:
        """危机敞口: 双确认(高波动+急跌)才降; 返回 (s, est_vol)."""
        names = list(w.keys())
        if len(rets) < self.vol_window or len(h) < 21:
            return 1.0, float("nan")
        cov = rets.iloc[-self.vol_window:].cov()
        vec = np.array([w[n] for n in names])
        est = float(np.sqrt(max(float(vec @ cov.loc[names, names].values @ vec), 0.0) * 252))
        recent = h[names].iloc[-21:]
        dd21 = float((recent.iloc[-1] / recent.iloc[0]).min() - 1.0)
        if est > self.TARGET_VOL and dd21 < self.DD_CONFIRM:
            return float(np.clip(self.TARGET_VOL / est, 0.4, 1.0)), est
        return 1.0, est

    def on_bar(self, ctx) -> None:
        if not self.investment_freq.is_due(ctx.dt, self._seen_dates):
            return
        h = self._hist(ctx)
        rets = h.pct_change().dropna() if len(h) else pd.DataFrame()

        w = self._tilted_weights(h, rets)
        w, hedge_cash = self._gold_gate(rets, w)
        s_crisis, est_vol = self._exposure(rets, w, h)
        s = s_crisis * (1.0 - hedge_cash) if hedge_cash > 0 else s_crisis

        mv = ctx.market_value()
        cash = ctx.portfolio.cash
        prices, fxs = ctx.prices, ctx.fx

        cur = {}
        for sym, asset in self.universe.items():
            amt = ctx.position_amount(sym)
            rate = fxs.get(asset.currency.value, 1.0)
            p = prices.get(sym)
            cur[sym] = amt * p * rate if (amt > 0 and p is not None) else 0.0

        targets = {sym: mv * s * w[sym] for sym in w}
        deficits = {sym: targets[sym] - cur.get(sym, 0.0) for sym in w}

        # 卖出: 仅当超配幅度超带 (先卖释放现金, 供买入使用)
        for sym, d in sorted(deficits.items(), key=lambda kv: kv[1]):
            if d >= 0:
                continue
            w_cur = cur.get(sym, 0.0) / mv if mv > 0 else 0.0
            band = max(self.band_abs, self.band_rel * s * w[sym])
            if w_cur - s * w[sym] > band:
                sell_val = min(-d, cur[sym] * 0.999)
                if sell_val > 0:
                    ctx.sell(self.universe[sym], value=sell_val)

        # 买入: 按"现金×目标权重"等比例下单(而非按欠配大小排序),
        # 避免欠配大的标的先吃光现金导致其他标的被缩量到0
        cash_avail = ctx.portfolio.cash
        for sym in w:
            v = cash_avail * w[sym]
            if v > 0:
                ctx.buy(self.universe[sym], value=v)

        self.diag.append({
            "date": ctx.dt,
            "exposure": s,
            "est_port_vol": est_vol,
            "w_spy": w.get("SPY", 0.0), "w_qqq": w.get("QQQ", 0.0), "w_gld": w.get("GLD", 0.0),
            "hedge_cash_ratio": hedge_cash,
            "cash": cash,
            "reserve_ratio": cash / mv if mv > 0 else 0.0,
        })


# ---- 输出 --------------------------------------------------------------------

def new_run_dir(tag: str | None) -> Path:
    base = ROOT / "output" / "scientific_strategy"
    base.mkdir(parents=True, exist_ok=True)
    if tag:
        d = base / tag
        if d.exists():
            i = 2
            while (base / f"{tag}_{i}").exists():
                i += 1
            d = base / f"{tag}_{i}"
        d.mkdir(parents=True)
        return d
    return base / datetime.now().strftime("%Y%m%d_%H%M%S")


def plot_compare(results: dict, out_dir: Path, label: str) -> None:
    fig, ax = plt.subplots(figsize=(13, 6.5))
    colors = ["#c0392b", "#2980b9", "#27ae60", "#8e44ad"]
    for (name, r), c in zip(results.items(), colors):
        ax.plot(r.equity_curve.index, r.equity_curve.values, label=name, linewidth=1.5, color=c)
    f1 = results["策略1 固定比例定投"].cashflows.copy()
    f1["date"] = pd.to_datetime(f1["date"])
    invested = f1.set_index("date")["amount"].cumsum()
    idx = results["策略1 固定比例定投"].equity_curve.index
    invested = invested.reindex(idx.union(invested.index)).ffill().reindex(idx).fillna(0)
    ax.plot(idx, invested.values, label="累计投入", linestyle="--", color="#7f8c8d", linewidth=1.2)
    ax.set_title(f"四策略市值对比 ({label})")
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
    ax.set_title("四策略回撤对比 (%)")
    ax.set_ylabel("%")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "compare_drawdown.png", dpi=150)
    plt.close(fig)


def plot_operations(results: dict, out_dir: Path) -> None:
    for (name, r), tag in zip(results.items(), ["s1", "s2", "s3", "s4"]):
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
        ax.set_title(f"{name} —— 操作与市值 (绿=买入日, 橙=卖出日)")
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


def main() -> None:
    ap = argparse.ArgumentParser(description="科学增强策略(风险预算定投)四策略对比回测")
    ap.add_argument("--start", type=str, default=None, help="起点 YYYY-MM-DD (默认 2004-11-18 全历史)")
    ap.add_argument("--end", type=str, default=rts.DEFAULT_END.isoformat())
    ap.add_argument("--monthly", type=float, default=rts.MONTHLY_DEFAULT)
    ap.add_argument("--tag", type=str, default=None)
    args = ap.parse_args()

    start = date.fromisoformat(args.start) if args.start else rts.DATA_START
    end = date.fromisoformat(args.end)
    monthly = args.monthly
    out_dir = new_run_dir(args.tag)
    print(f"输出文件夹: {out_dir}")

    source = rts.AKShareSource()
    cache = rts.PriceCache(ROOT / "data" / "cache")
    print("拉取/读取数据(优先本地缓存)...")
    assets, frames, fx = rts.load_frames(source, cache, start, end)
    for sym, df in frames.items():
        print(f"  {sym}: {df.index[0].date()} -> {df.index[-1].date()} rows={len(df)}")
    _, full_frames, _ = rts.load_frames(source, cache, rts.DATA_START, rts.DEFAULT_END)
    bench = rts.calc_benchmarks(full_frames)
    print("长期年化基准(全历史):", {k: f"{v*100:.2f}%" for k, v in bench.items()})

    src = rts._make_static_source(frames, fx, assets)

    results = {}
    s1 = rts.DCAStrategy(assets=assets, targets=rts.TARGETS, amount=monthly, start=start, end=end)
    results["策略1 固定比例定投"] = BacktestEngine(source=src, strategy=s1).run()

    s2 = rts.RebalanceStrategy(assets=assets, targets=rts.TARGETS, amount=monthly,
                               start=start, end=end, invest_freq=FreqSpec("M", 0),
                               rebalance_freq=FreqSpec("Y", 0), threshold=0.0)
    results["策略2 定投+年度再平衡"] = BacktestEngine(source=src, strategy=s2).run()

    s3 = rts.MomentumPauseDCA(assets=assets, bench=bench, amount=monthly, start=start, end=end)
    results["策略3 动量暂停定投"] = BacktestEngine(source=src, strategy=s3).run()

    s4 = RiskBudgetDCA(assets=assets, amount=monthly, start=start, end=end)
    results["策略4 风险预算定投"] = BacktestEngine(source=src, strategy=s4).run()

    # ---- 汇总 ------------------------------------------------------------------
    summaries = []
    for name, r in results.items():
        s = summarize(r)
        cost_cny = float((r.trades["cost"] * r.trades["fx"]).sum()) if len(r.trades) else 0.0
        turnover = float(r.trades["gross"].sum()) if len(r.trades) else 0.0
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
            "总成本(CNY)": cost_cny,
            "成交名义(CNY)": turnover,
            "期末现金": r.portfolio.cash,
        })
    df_sum = pd.DataFrame(summaries)
    print()
    print(df_sum.to_string(index=False))

    meta = {
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "start": start.isoformat(), "end": end.isoformat(),
        "monthly_investment": monthly,
        "strategy4_design": {
            "structure": "defensive tilt: momentum z(±2)x15% + vol-regime tilt damping (1.3x median vol -> tilt/2)",
            "gold_gate": "GLD-equity 63d corr >= 0.3 -> gold half, diff to cash reserve",
            "crisis_exposure": "63d port vol > 13% AND any-asset 21d dd < -8% -> clip(0.13/vol, 0.4, 1)",
            "rebalance_band": "abs 5pp / rel 25% of target (sells only; buys always to target)",
            "anchor": rts.TARGETS,
            "w_floor": 0.02,
        },
        "benchmarks_full_history": {k: round(v, 6) for k, v in bench.items()},
        "data_source": "akshare 东财 stock_us_hist_em (前复权) + 中行 fx_boc_rate_sina",
        "note": "VOO/QQQM/GLDM 用底层资产代理 SPY/QQQ/GLD; 黄金美元价可得起点2004-11, 30年窗口以22年最长可得替代",
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    df_sum.to_csv(out_dir / "summary.csv", index=False, encoding="utf-8-sig")
    if s4.diag:
        pd.DataFrame(s4.diag).to_csv(out_dir / "s4_diagnostics.csv", index=False, encoding="utf-8-sig")
    for (name, r), tag in zip(results.items(), ["s1", "s2", "s3", "s4"]):
        r.equity_curve.to_frame("equity").to_csv(out_dir / f"{tag}_equity.csv", encoding="utf-8-sig")
        r.trades.to_csv(out_dir / f"{tag}_trades.csv", index=False, encoding="utf-8-sig")
        r.weights.to_csv(out_dir / f"{tag}_weights.csv", encoding="utf-8-sig")

    plot_compare(results, out_dir, f"每月{monthly:,.0f}元, {start}~{end}")
    plot_operations(results, out_dir)
    print(f"\n回测完成, 结果已保存: {out_dir}")


if __name__ == "__main__":
    main()
