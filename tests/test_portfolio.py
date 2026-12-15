# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
﻿"""组合记账验证: 外币折算/现金流水/持仓成本."""
from __future__ import annotations

from datetime import date

import pytest

from dcalab.core.asset import cn_etf, us_stock
from dcalab.core.order import Order, Side, Trade
from dcalab.core.portfolio import Portfolio


def _buy_trade(asset, amount, price, cost, fx=1.0, on=date(2024, 6, 3)):
    return Trade(
        order=Order(asset=asset, side=Side.BUY, amount=amount),
        filled_amount=amount, gross_value=amount * price, cost=cost,
        filled_price=price, filled_on=on, balance_price=fx,
    )


def test_deposit_withdraw_flow():
    p = Portfolio(cash=0.0)
    p.deposit(date(2024, 1, 1), 10_000.0)
    assert p.cash == 10_000.0
    assert p.total_deposits == 10_000.0
    p.withdraw(date(2024, 2, 1), 3_000.0)
    assert p.cash == 7_000.0
    assert p.total_withdrawals == 3_000.0
    assert p.cashflows == [(date(2024, 1, 1), 10_000.0), (date(2024, 2, 1), -3_000.0)]


def test_withdraw_more_than_cash_raises():
    p = Portfolio(cash=100.0)
    with pytest.raises(ValueError):
        p.withdraw(date(2024, 1, 1), 200.0)


def test_buy_deducts_cash_and_builds_position():
    a = cn_etf("510300")
    p = Portfolio(cash=10_000.0)
    t = _buy_trade(a, amount=2000, price=4.0, cost=1.0)
    p.apply_trade(t)
    assert p.cash == pytest.approx(10_000.0 - (2000 * 4.0 + 1.0))
    pos = p.positions["510300"]
    assert pos.amount == 2000
    assert pos.avg_cost == pytest.approx((8000.0 + 1.0) / 2000)


def test_fx_valuation():
    """美股持仓按 USD价格*USD汇率 估值."""
    a = us_stock("AAPL")
    p = Portfolio(cash=0.0)
    p.deposit(date(2024, 1, 1), 10_000.0)
    t = _buy_trade(a, amount=10, price=100.0, cost=0.5, fx=7.1)
    p.apply_trade(t)
    # 现金扣减按成交时汇率
    assert p.cash == pytest.approx(10_000.0 - (10 * 100.0 + 0.5) * 7.1)
    # 估值用当前汇率7.2
    mv = p.market_value(date(2024, 1, 2), {"AAPL": 100.0}, {"USD": 7.2, "CNY": 1.0})
    assert mv == pytest.approx(p.cash + 10 * 100.0 * 7.2)


def test_insufficient_cash_rejects():
    a = cn_etf("510300")
    p = Portfolio(cash=100.0)
    t = _buy_trade(a, amount=100, price=4.0, cost=0.0)
    with pytest.raises(ValueError):
        p.apply_trade(t)


def test_sell_reduces_position_fifo_cost():
    a = cn_etf("510300")
    p = Portfolio(cash=100_000.0)
    t1 = _buy_trade(a, amount=1000, price=4.0, cost=0.0, on=date(2024, 1, 1))
    t2 = _buy_trade(a, amount=1000, price=5.0, cost=0.0, on=date(2024, 2, 1))
    p.apply_trade(t1)
    p.apply_trade(t2)
    assert p.positions["510300"].cost_basis == pytest.approx(9000.0)

    sell = Trade(order=Order(asset=a, side=Side.SELL, amount=500), filled_amount=500,
                 gross_value=500 * 6.0, cost=0.0, filled_price=6.0,
                 filled_on=date(2024, 3, 1), balance_price=1.0)
    p.apply_trade(sell)
    pos = p.positions["510300"]
    assert pos.amount == 1500
    # 成本按比例结转 9000 * (500/2000) 转出
    assert pos.cost_basis == pytest.approx(9000.0 * 0.75)
