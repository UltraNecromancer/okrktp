# free signals: https://194-242-56-10.sslip.io/m/gh
"""绩效指标: 定投场景必须双口径.

- TWR (Time-Weighted Return): 剔除现金流影响的收益率, 用于策略横向对比.
  实现: 每日收益率连乘(现金流当日剔除: mv_t - flow) / mv_{t-1}.
- XIRR: 考虑每笔入金时间价值的年化内部收益率, 即"这笔定投计划的真回报",
  对定投(持续投入)场景是第一口径.
- 其余: 年化波动/最大回撤/夏普/卡玛/胜率月度等.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

TRADING_DAYS = 365  # 定投含crypto等7×24资产, 用自然年口径的近似


def daily_twr_returns(equity: pd.Series, cashflows: pd.DataFrame) -> pd.Series:
    """每日TWR收益率: 剔除入金/出金影响.

    equity: 期末总市值; cashflows: DataFrame[date, amount](入金+, 出金-).
    当日有现金流 f 时: r_t = (mv_t - f) / mv_{t-1} - 1 (f为入金);
    出金(负f)同理代入即得正确式.
    """
    eq = equity.astype(float)
    flows = pd.Series(0.0, index=eq.index)
    if cashflows is not None and len(cashflows) > 0:
        f = cashflows.copy()
        f["date"] = pd.to_datetime(f["date"])
        f = f.set_index("date")["amount"].astype(float)
        # 同日多笔合并; 映射到净值曲线索引(策略日)
        f = f.groupby(level=0).sum()
        flows = flows.add(f, fill_value=0.0)
    prev = eq.shift(1)
    adjusted = eq - flows
    r = (adjusted / prev - 1.0)
    r.iloc[0] = 0.0  # 首日无前期基准
    return r.dropna()


def max_drawdown(equity: pd.Series) -> tuple[float, date | None, date | None]:
    """最大回撤(比例)及(谷底日, 恢复前峰值日). 返回 (mdd, trough, peak)."""
    if len(equity) == 0:
        return 0.0, None, None
    roll_max = equity.cummax()
    dd = equity / roll_max - 1.0
    mdd = float(dd.min())
    if mdd >= 0:
        return 0.0, None, None
    trough = dd.idxmin()
    peak_date = equity.loc[:trough].idxmax()
    return mdd, trough.date() if hasattr(trough, "date") else trough, peak_date.date() if hasattr(peak_date, "date") else peak_date


def annualized_return_twr(twr_returns: pd.Series) -> float:
    """TWR年化: 由日收益复利外推."""
    if len(twr_returns) == 0:
        return 0.0
    total = float((1.0 + twr_returns).prod())
    n_days = (twr_returns.index[-1] - twr_returns.index[0]).days
    if n_days <= 0:
        return 0.0
    return total ** (TRADING_DAYS / n_days) - 1.0


def annualized_volatility(twr_returns: pd.Series) -> float:
    if len(twr_returns) < 2:
        return 0.0
    return float(twr_returns.std(ddof=1) * np.sqrt(TRADING_DAYS))


def sharpe_ratio(twr_returns: pd.Series, risk_free_annual: float = 0.02) -> float:
    vol = annualized_volatility(twr_returns)
    if vol <= 0:
        return 0.0
    excess = annualized_return_twr(twr_returns) - risk_free_annual
    return excess / vol


def calmar_ratio(twr_returns: pd.Series, equity: pd.Series) -> float:
    mdd, _, _ = max_drawdown(equity)
    if mdd >= 0:
        return 0.0
    return annualized_return_twr(twr_returns) / abs(mdd)


def xirr(cashflows: list[tuple[date, float]], final_value: float, final_date: date,
         guess: float = 0.1) -> float | None:
    """年化内部收益率: 解 Σ cf_i / (1+r)^(t_i/365) + final_value/(1+r)^T = 0.

    cashflows 入金为正(从投资者口袋流出视为负? 统一口径见下方):
    本实现采用"投资者视角": 投入记负(钱离开口袋), 期末市值记正.
    """
    # 统一到投资者视角
    flows = [(d, -a) for d, a in cashflows]  # 系统内入金=投资者流出=负
    flows.append((final_date, final_value))

    t0 = flows[0][0]

    def npv(rate: float) -> float:
        total = 0.0
        for d, a in flows:
            years = (d - t0).days / 365.0
            if years < 0:
                years = 0.0
            total += a / (1.0 + rate) ** years
        return total

    # 二分法求解, XIRR可能非常态
    lo, hi = -0.9999, 10.0
    f_lo, f_hi = npv(lo), npv(hi)
    if f_lo * f_hi > 0:
        return None
    for _ in range(200):
        mid = (lo + hi) / 2
        f_mid = npv(mid)
        if abs(f_mid) < 1e-7:
            return mid
        if f_lo * f_mid < 0:
            hi, f_hi = mid, f_mid
        else:
            lo, f_lo = mid, f_mid
    return (lo + hi) / 2


def summarize(result) -> dict:
    """输入 BacktestResult, 输出指标汇总dict."""
    equity = result.equity_curve
    flows = result.cashflows
    flows_list = [(d, a) for d, a in zip(pd.to_datetime(flows["date"]).dt.date, flows["amount"])] if len(flows) else []
    r = daily_twr_returns(equity, flows)
    mdd, trough, peak = max_drawdown(equity)
    final_value = float(equity.iloc[-1])
    x = xirr(flows_list, final_value, equity.index[-1].date())
    total_invested = sum(a for _, a in flows_list) if flows_list else 0.0
    return {
        "起始日": equity.index[0].date(),
        "结束日": equity.index[-1].date(),
        "交易日数": len(equity),
        "累计投入(CNY)": total_invested,
        "期末市值(CNY)": final_value,
        "累计收益(CNY)": final_value - total_invested,
        "累计收益率(简单)": final_value / total_invested - 1.0 if total_invested > 0 else 0.0,
        "TWR年化": annualized_return_twr(r),
        "XIRR年化": x,
        "年化波动率": annualized_volatility(r),
        "最大回撤": mdd,
        "最大回撤区间(峰值->谷底)": f"{peak} -> {trough}" if trough else "-",
        "夏普比率(rf=2%)": sharpe_ratio(r),
        "卡玛比率": calmar_ratio(r, equity),
        "现金余额(CNY)": result.portfolio.cash,
        "持仓明细": {s: p.amount for s, p in result.portfolio.positions.items() if p.amount > 0},
    }


def format_summary(summary: dict) -> str:
    """指标dict -> 终端友好文本."""
    pct_keys = {"累计收益率(简单)", "TWR年化", "XIRR年化", "年化波动率", "最大回撤"}
    lines = ["=" * 56, "回测结果汇总", "=" * 56]
    for k, v in summary.items():
        if k == "持仓明细":
            lines.append(f"  {k:<28s} " + ", ".join(f"{s}={a:,.4f}" for s, a in v.items()))
        elif isinstance(v, float):
            if k in pct_keys:
                lines.append(f"  {k:<28s} {v*100:>10.2f}%")
            else:
                lines.append(f"  {k:<28s} {v:>12,.2f}")
        else:
            lines.append(f"  {k:<28s} {v}")
    return "\n".join(lines)
