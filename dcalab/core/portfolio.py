# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
﻿"""组合记账: 现金(CNY) + 多资产持仓, 外币资产按汇率折算估值."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

from dcalab.core.asset import Asset, Currency
from dcalab.core.order import Side, Trade


@dataclass
class Position:
    """某资产的持仓: 数量与摊薄成本(成交币种)."""

    asset: Asset
    amount: float = 0.0
    cost_basis: float = 0.0          # 总成本(成交币种), 用于计算持仓盈亏

    @property
    def avg_cost(self) -> float:
        return self.cost_basis / self.amount if self.amount > 1e-12 else 0.0

    def apply_fill(self, trade: Trade) -> None:
        """按成交回报更新持仓与摊薄成本."""
        if trade.order.side is Side.BUY:
            # 买入: 数量与成本都增加(成本含交易费用, 从简不摊到单价)
            self.amount += trade.filled_amount
            self.cost_basis += trade.gross_value + trade.cost
        else:
            # 卖出: 按比例结转成本
            if self.amount <= 0:
                raise ValueError(f"卖出 {self.asset.symbol} 但无持仓")
            ratio = min(1.0, trade.filled_amount / self.amount)
            self.cost_basis -= self.cost_basis * ratio
            self.amount -= trade.filled_amount
            if self.amount < 1e-9:
                self.amount = 0.0
                self.cost_basis = 0.0


@dataclass
class Portfolio:
    """人民币本位的账户记账.

    cash 始终以CNY记账; 外币资产成交时按当日汇率即时折算,
    不维护外币现金余额(买入即全额扣款, 卖出即时结汇), 符合多数国内投资者实际操作.
    """

    cash: float                               # CNY现金
    positions: dict[str, Position] = field(default_factory=dict)
    total_deposits: float = 0.0               # 累计入金(CNY), XIRR用
    total_withdrawals: float = 0.0            # 累计出金(CNY)
    cashflows: list[tuple[date, float]] = field(default_factory=list)  # (日期, 净现金流; 入金为正)

    def deposit(self, on: date, amount: float) -> None:
        if amount <= 0:
            raise ValueError("入金必须为正数")
        self.cash += amount
        self.total_deposits += amount
        self.cashflows.append((on, amount))

    def withdraw(self, on: date, amount: float) -> None:
        if amount > self.cash + 1e-9:
            raise ValueError(f"出金超过可用现金: want {amount}, have {self.cash}")
        self.cash -= amount
        self.total_withdrawals += amount
        self.cashflows.append((on, -amount))

    def apply_trade(self, trade: Trade) -> None:
        """成交落账: 现金按CNY结算扣收/入账, 持仓更新."""
        pos = self.positions.setdefault(trade.order.asset.symbol, Position(trade.order.asset))
        if trade.order.side is Side.SELL and pos.amount + 1e-9 < trade.filled_amount:
            raise ValueError(
                f"卖出 {trade.order.asset.symbol} 超出持仓: have {pos.amount}, want {trade.filled_amount}"
            )
        if trade.order.side is Side.BUY and self.cash + 1e-6 < trade.net_value_cny:
            raise ValueError(
                f"现金不足: 买 {trade.order.asset.symbol} 需 {trade.net_value_cny:.2f}, "
                f"可用 {self.cash:.2f}"
            )
        self.cash -= trade.net_value_cny if trade.order.side is Side.BUY else -trade.net_value_cny
        pos.apply_fill(trade)

    def market_value(self, on: date, prices: dict[str, float], fx: dict[str, float]) -> float:
        """总市值(CNY) = 现金 + Σ 数量*价格*汇率.

        prices: symbol -> 当日价格(该资产币种); fx: 币种 -> CNY汇率.
        """
        total = self.cash
        for sym, pos in self.positions.items():
            if pos.amount <= 0:
                continue
            price = prices.get(sym)
            if price is None:
                # 该资产当日无报价(休市): 调用方应已用最近价填充; 此处保守跳过
                raise ValueError(f"{sym} 在 {on} 无价格, 无法估值(应先按最近价填充)")
            rate = fx.get(pos.asset.currency.value, 1.0)
            total += pos.amount * price * rate
        return total

    def weights(self, prices: dict[str, float], fx: dict[str, float]) -> dict[str, float]:
        """各资产权重(不含现金分母中的占比口径: 以总市值为分母)."""
        total = self.market_value(date.today(), prices, fx)  # 日期仅用于报错信息
        out: dict[str, float] = {}
        for sym, pos in self.positions.items():
            if pos.amount <= 0:
                continue
            price = prices.get(sym, 0.0)
            rate = fx.get(pos.asset.currency.value, 1.0)
            out[sym] = pos.amount * price * rate / total if total > 0 else 0.0
        return out
