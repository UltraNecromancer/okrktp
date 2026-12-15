# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
﻿"""开箱模板: ①多资产定投 ②目标比例定期再平衡(+定投)."""
from __future__ import annotations

from datetime import date

from dcalab.core.asset import Asset
from dcalab.strategy.base import FreqSpec, Strategy, month_days, week_days

__all__ = ["DCAStrategy", "RebalanceStrategy", "month_days", "week_days"]


class DCAStrategy(Strategy):
    """多资产固定比例定投.

    每个定投日入金 amount, 按权重 targets 分配买入各标的.
    不做卖出(纯定投积累).

    参数:
        assets:   {symbol: Asset}
        targets:  {symbol: 目标比例}, 比例之和应为1
        amount:   每期定投金额(CNY)
        freq:     定投频率, month_days()=每月首个策略日 / week_days()=每周
        start/end: 回测区间
    """

    def __init__(self, assets: dict[str, Asset], targets: dict[str, float], amount: float,
                 start: date, end: date, freq: FreqSpec | None = None) -> None:
        super().__init__()
        if set(assets) != set(targets):
            raise ValueError("assets 与 targets 的 symbol 不一致")
        total = sum(targets.values())
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"targets 比例之和应为1, 实际 {total}")
        self.universe = dict(assets)
        self.targets = dict(targets)
        self.start, self.end = start, end
        self.investment_freq = freq or month_days()
        self.monthly_investment = amount

    def on_bar(self, ctx) -> None:
        # 只在"有新钱"的日期下单(入金发生在cashflow_on, 本日到期才有新现金)
        if self.investment_freq is None or not self.investment_freq.is_due(ctx.dt, self._seen_dates):
            return
        investable = self.monthly_investment
        if investable <= 0:
            return
        for sym, w in self.targets.items():
            value = investable * w
            if value > 0:
                ctx.buy(self.universe[sym], value=value)


class RebalanceStrategy(Strategy):
    """目标比例组合 + 定投 + 周期再平衡.

    每个定投日: 入金并按目标比例买入;
    每个再平衡日(与定投日重合时先入金再平衡): 全仓调回 targets 比例.
    偏差阈值 threshold: 权重偏离超过该值才触发实际交易(省费用).

    参数:
        rebalance_freq: 再平衡频率(默认每年1月首个策略日, 见示例)
        threshold: 触发阈值, 0.05 表示偏离5个百分点才调仓
    """

    def __init__(self, assets: dict[str, Asset], targets: dict[str, float], amount: float,
                 start: date, end: date,
                 invest_freq: FreqSpec | None = None,
                 rebalance_freq: FreqSpec | None = None,
                 threshold: float = 0.0) -> None:
        super().__init__()
        if set(assets) != set(targets):
            raise ValueError("assets 与 targets 的 symbol 不一致")
        if abs(sum(targets.values()) - 1.0) > 1e-6:
            raise ValueError("targets 比例之和应为1")
        self.universe = dict(assets)
        self.targets = dict(targets)
        self.start, self.end = start, end
        self.investment_freq = invest_freq or month_days()
        self.monthly_investment = amount
        self.rebalance_freq = rebalance_freq or FreqSpec("Y", 0)
        self.threshold = threshold

        # 记录上次定投/再平衡日, 供频率判断; 再平衡锚定策略起始日,
        # 避免 inception 当天空仓触发"空跑"耗掉当年配额.
        self._last_invest: date | None = None
        self._last_rebalance: date = start

    def _is_due(self, freq: FreqSpec, today: date, last: date | None) -> bool:
        if last is None:
            return True
        if freq.unit == "M":
            return (last.month, last.year) != (today.month, today.year)
        if freq.unit == "W":
            return last.isocalendar()[:2] != today.isocalendar()[:2]
        if freq.unit == "Q":
            return (last.year, (last.month - 1) // 3) != (today.year, (today.month - 1) // 3)
        if freq.unit == "Y":
            return last.year != today.year
        return False

    def on_bar(self, ctx) -> None:
        invest_due = self._is_due(self.investment_freq, ctx.dt, self._last_invest)
        rebalance_due = self._is_due(self.rebalance_freq, ctx.dt, self._last_rebalance)

        if rebalance_due:
            # 再平衡接管全部资金分配(含当期新入金), 避免同日双份下单
            self._last_rebalance = ctx.dt
            self._last_invest = ctx.dt
            self._rebalance(ctx)
            return

        # 普通定投日: 按目标比例消化新入现金
        if invest_due:
            self._last_invest = ctx.dt
            cash = ctx.portfolio.cash
            for sym, w in self.targets.items():
                if cash * w > 0:
                    ctx.buy(self.universe[sym], value=cash * w)

    def _rebalance(self, ctx) -> None:
        total = ctx.market_value()
        if total <= 0:
            return
        # 各标的目标市值(CNY), 与当前市值(含现金口径)求差
        trades: list[tuple[str, float]] = []  # (symbol, 目标-当前)
        for sym, w in self.targets.items():
            target_value = total * w
            current_value = (
                ctx.position_amount(sym) * ctx.price(sym) * ctx.fx.get(
                    ctx.portfolio.positions[sym].asset.currency.value, 1.0
                ) if ctx.position_amount(sym) > 0 and ctx.price(sym) is not None else 0.0
            )
            trades.append((sym, target_value - current_value))
        # 偏差检查: 任一标的偏离(占总市值)超过阈值才调仓
        if all(abs(d) / total <= self.threshold for _, d in trades):
            return
        # 先卖(释放现金)再买
        for sym, delta in trades:
            if delta < 0:
                ctx.sell(self.universe[sym], value=-delta)
        for sym, delta in trades:
            if delta > 0:
                ctx.buy(self.universe[sym], value=delta)
