# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
﻿"""模拟撮合器: 按资产类型的费率规则, 以当日收盘价(基金按净值)成交.

低频定投场景假设:
- 全部按当日收盘价成交(不含盘中路径), 点差按买卖方向加在价格上;
- 佣金/印花税/申赎费按名义金额比例计;
- 现金不足时按可用现金缩量成交(而不是拒单), 适配"每月投固定金额"的定投.
"""
from __future__ import annotations

from datetime import date

from dcalab.core.asset import Asset, AssetType
from dcalab.core.order import Order, Side, Trade


class Broker:
    def __init__(self, allow_partial_fill: bool = True) -> None:
        self.allow_partial_fill = allow_partial_fill
        # 持有期跟踪: symbol -> list[(买入日期, 数量)] 简化处理赎回费
        self._buy_dates: dict[str, list[tuple[date, float]]] = {}

    def execute(self, order: Order, price: float, on: date, fx_rate: float = 1.0,
                available_cash: float | None = None) -> Trade | None:
        """撮合一笔订单.

        price: 该资产当日收盘价/净值(成交币种); fx_rate: 币种->CNY;
        available_cash: CNY可用现金, 用于买入缩量.
        返回 None 表示无法成交(无持仓可卖/价格为空).
        """
        if price is None or price <= 0:
            return None
        asset = order.asset

        # ---- 卖出: 先算收益口径 ------------------------------------------------
        if order.side is Side.SELL:
            return self._execute_sell(order, price, on, fx_rate)

        # ---- 买入 --------------------------------------------------------------
        spread = asset.costs.get("spread_rate", 0.0)
        trade_price = price * (1.0 + spread)                     # 买入价向上加半个点差口径

        if order.amount > 0:
            amount = self._round_amount(asset, order.amount)
            gross = amount * trade_price
        else:
            # 按金额下单: 先反推毛额(含费), 再校验现金
            target_cny = order.value
            if available_cash is not None and target_cny > available_cash:
                if not self.allow_partial_fill:
                    return None
                target_cny = max(0.0, available_cash)
            rate_guess = self._buy_cost_ratio(asset)             # 费用占毛额比例
            fx_gross_budget = target_cny / fx_rate               # 成交币种毛额预算
            # gross*(1+rate_guess) = budget  =>  gross = budget/(1+rate_guess)
            gross = fx_gross_budget / (1.0 + rate_guess)
            amount = self._round_amount(asset, gross / trade_price)
            gross = amount * trade_price
            # 重新校验现金(取整导致超额)
            if available_cash is not None:
                guard = 0
                while gross * (1 + rate_guess) * fx_rate > available_cash + 1e-9 and guard < 100:
                    if amount <= 0:
                        return None
                    amount = self._round_amount(asset, amount - self._lot_step(asset))
                    gross = amount * trade_price
                    guard += 1
                if amount <= 0:
                    return None

        fee = self._buy_fee(asset, gross)
        if amount <= 0 or gross <= 0:
            return None
        # 现金终校验: 缩量
        if available_cash is not None:
            while amount > 0 and (gross + fee) * fx_rate > available_cash + 1e-9:
                amount = self._round_amount(asset, amount - self._lot_step(asset))
                gross = amount * trade_price
                fee = self._buy_fee(asset, gross)
            if amount <= 0:
                return None

        trade = Trade(order=order, filled_amount=amount, gross_value=gross, cost=fee,
                      filled_price=trade_price, filled_on=on, balance_price=fx_rate)
        if amount > 0:
            self._buy_dates.setdefault(asset.symbol, []).append((on, amount))
        return trade

    def _execute_sell(self, order: Order, price: float, on: date, fx_rate: float) -> Trade | None:
        asset = order.asset
        spread = asset.costs.get("spread_rate", 0.0)
        trade_price = price * (1.0 - spread)                     # 卖出价向下点差

        if order.amount > 0:
            amount = self._round_amount(asset, order.amount)
        else:
            # 按金额卖出(CNY): 先除汇率换回成交币种再反推数量
            target_budget = order.value / fx_rate if fx_rate > 0 else 0.0
            amount = self._round_amount(asset, target_budget / trade_price)

        if amount <= 0:
            return None
        gross = amount * trade_price
        fee = self._sell_fee(asset, gross, on)
        if gross <= fee:
            # 卖出所得不足以付费用
            return None
        self._consume_buy_dates(asset.symbol, amount)
        return Trade(order=order, filled_amount=amount, gross_value=gross, cost=fee,
                     filled_price=trade_price, filled_on=on, balance_price=fx_rate)

    # ---- 费率计算 --------------------------------------------------------------

    def _buy_cost_ratio(self, asset: Asset) -> float:
        """买入时总费用/毛额 的近似比例(用于反推数量)."""
        c = asset.costs
        return (
            c.get("commission_rate", 0.0)
            + (c.get("stamp_duty_rate", 0.0) if asset.asset_type is AssetType.HK_STOCK else 0.0)
            + c.get("subscription_rate", 0.0)
            + c.get("taker_fee_rate", 0.0)
        )

    def _buy_fee(self, asset: Asset, gross: float) -> float:
        c = asset.costs
        fee = c.get("commission_rate", 0.0) * gross
        fee += c.get("subscription_rate", 0.0) * gross            # 基金申购费
        fee += c.get("taker_fee_rate", 0.0) * gross               # crypto taker
        if asset.asset_type is AssetType.HK_STOCK:
            fee += c.get("stamp_duty_rate", 0.0) * gross          # 港股印花税双边
        return fee

    def _sell_fee(self, asset: Asset, gross: float, on: date) -> float:
        c = asset.costs
        fee = c.get("commission_rate", 0.0) * gross
        fee += c.get("taker_fee_rate", 0.0) * gross
        if asset.asset_type is AssetType.HK_STOCK:
            fee += c.get("stamp_duty_rate", 0.0) * gross
        # 场外基金赎回费按最短持有期近似: 任一持有期>=redemption_days则免, 否则全额
        if asset.asset_type is AssetType.OFFSHORE_FUND:
            fee += c.get("redemption_rate", 0.0) * gross if self._has_short_holding(asset.symbol, on, int(c.get("redemption_days", 0))) else 0.0
        return fee

    # ---- 持有期辅助(简化) ---------------------------------------------------

    def _consume_buy_dates(self, symbol: str, amount: float) -> None:
        """卖出量按先进先出核销买入批次."""
        lots = self._buy_dates.get(symbol, [])
        remaining = amount
        while remaining > 1e-12 and lots:
            d, a = lots[0]
            if a <= remaining + 1e-12:
                remaining -= a
                lots.pop(0)
            else:
                lots[0] = (d, a - remaining)
                remaining = 0.0

    def _has_short_holding(self, symbol: str, on: date, min_days: int) -> bool:
        """是否存在持有不足 min_days 的批次(简化: 任一批次不满足则计赎回费)."""
        if min_days <= 0:
            return False
        return any((on - d).days < min_days for d, _ in self._buy_dates.get(symbol, []))

    # ---- 数量取整 --------------------------------------------------------------

    def _lot_step(self, asset: Asset) -> float:
        return asset.round_lot

    def _round_amount(self, asset: Asset, amount: float) -> float:
        """向下取整到 round_lot 步长(整手或小数份精度)."""
        step = asset.round_lot
        return float(int(amount / step + 1e-9) * step)
