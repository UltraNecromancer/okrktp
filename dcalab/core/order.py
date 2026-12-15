"""订单与成交记录."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from enum import Enum

from dcalab.core.asset import Asset


class Side(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


@dataclass
class Order:
    """策略发出的意向订单.

    amount 与 value 二选一:
    - amount > 0 : 按标的数量下单(股/份/BTC)
    - value  > 0 : 按投入金额下单(自动换算数量, 适合定投"每月投1万")
    同一资产的多个订单在同一bar内顺序撮合.
    """

    asset: Asset
    side: Side
    amount: float = 0.0
    value: float = 0.0
    created_on: date | None = None

    def __post_init__(self) -> None:
        if isinstance(self.side, str):
            self.side = Side(self.side)
        if self.amount <= 0 and self.value <= 0:
            raise ValueError("Order 需要 amount>0 或 value>0 至少其一")
        if self.amount > 0 and self.value > 0:
            raise ValueError("Order 的 amount 与 value 只能指定其一")


@dataclass
class Trade:
    """实际成交回报."""

    order: Order
    filled_amount: float          # 成交数量(含费用后实际到手/出手数量)
    gross_value: float            # 成交名义金额(按成交币种)
    cost: float                   # 交易成本(成交币种)
    filled_price: float           # 成交价(含点差后)
    filled_on: date
    balance_price: float = 1.0    # 成交时该资产币种->CNY的汇率

    @property
    def net_value(self) -> float:
        """结算后现金变动绝对值(成交币种): 买入=花费, 卖出=收回."""
        return self.gross_value + self.cost if self.order.side is Side.BUY else self.gross_value - self.cost

    @property
    def net_value_cny(self) -> float:
        return self.net_value * self.balance_price

    @property
    def cost_cny(self) -> float:
        return self.cost * self.balance_price
