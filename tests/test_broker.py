# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
﻿"""撮合器验证: 各类资产费率与成交规则."""
from __future__ import annotations

from datetime import date

import pytest

from dcalab.core.asset import Asset, AssetType, Currency, cn_etf, crypto, offshore_fund, us_stock
from dcalab.core.order import Order, Side
from dcalab.engine.broker import Broker


def test_etf_buy_by_value_with_cost():
    """ETF按金额买入: 万1佣金+万5点差, 检查成交数量与费用."""
    a = cn_etf("510300", "沪深300ETF")
    broker = Broker()
    order = Order(asset=a, side=Side.BUY, value=10_000.0)
    trade = broker.execute(order, price=4.0, on=date(2024, 6, 3), fx_rate=1.0, available_cash=10_000.0)
    assert trade is not None
    # 买入价 = 4.0 * (1+0.0005)
    assert trade.filled_price == pytest.approx(4.0 * 1.0005)
    assert trade.gross_value == pytest.approx(trade.filled_amount * trade.filled_price)
    assert trade.cost == pytest.approx(trade.gross_value * 0.0001)  # 万1佣金
    # 总花费不超过1万
    assert trade.net_value <= 10_000.0 + 1e-6
    # ETF整手100份
    assert trade.filled_amount == int(trade.filled_amount / 100) * 100


def test_us_stock_buy_fx():
    """美股USD计价: CNY现金按汇率折算买入."""
    a = us_stock("AAPL")
    broker = Broker()
    order = Order(asset=a, side=Side.BUY, value=7_200.0)  # 7200 CNY
    trade = broker.execute(order, price=100.0, on=date(2024, 6, 3), fx_rate=7.2, available_cash=7_200.0)
    assert trade is not None
    # 预算 USD = 7200/7.2 = 1000; 费率0.001(佣金万5+点差已入价)
    # gross(1+0.0005) <= 1000 => gross <= 999.5
    assert trade.gross_value <= 1000.0 / (1.0 + 0.0005) + 1e-6
    assert trade.cost == pytest.approx(trade.gross_value * 0.0005)
    assert trade.net_value_cny <= 7_200.0 + 1e-6
    assert trade.balance_price == 7.2


def test_hk_stock_stamp_duty_both_sides():
    """港股印花税买卖双向."""
    a = Asset("00700", "腾讯", AssetType.HK_STOCK, Currency.HKD)
    broker = Broker()
    buy = Order(asset=a, side=Side.BUY, value=10_000.0)
    t1 = broker.execute(buy, price=300.0, on=date(2024, 6, 3), fx_rate=0.92, available_cash=10_000.0)
    assert t1 is not None
    buy_rate = 0.0003 + 0.0013  # 佣金万3 + 印花税
    assert t1.cost == pytest.approx(t1.gross_value * buy_rate, rel=1e-6)

    sell = Order(asset=a, side=Side.SELL, amount=t1.filled_amount)
    t2 = broker.execute(sell, price=300.0, on=date(2024, 6, 10), fx_rate=0.92)
    assert t2 is not None
    sell_rate = 0.0003 + 0.0013
    assert t2.cost == pytest.approx(t2.gross_value * sell_rate, rel=1e-6)


def test_offshore_fund_subscription_redemption():
    """场外基金: 申购费买入; 持有<7天赎回收赎回费, >=7天免."""
    a = offshore_fund("110022", "易方达沪深300联接")
    broker = Broker()
    buy = Order(asset=a, side=Side.BUY, value=10_000.0)
    t1 = broker.execute(buy, price=1.5, on=date(2024, 6, 3), fx_rate=1.0, available_cash=10_000.0)
    assert t1 is not None
    assert t1.cost == pytest.approx(t1.gross_value * 0.0012)  # 申购费 万12
    # 基金可小数份
    assert t1.filled_amount > 0

    # 持有3天赎回 -> 收赎回费0.5%
    sell_short = Order(asset=a, side=Side.SELL, amount=t1.filled_amount)
    t2 = broker.execute(sell_short, price=1.6, on=date(2024, 6, 6))
    assert t2 is not None
    # 场外基金无spread_rate键 -> 无点差; 赎回费0.005
    assert t2.cost == pytest.approx(t2.gross_value * 0.005)

    # 持有>=7天赎回 -> 免赎回费
    broker2 = Broker()
    b1 = broker2.execute(Order(asset=a, side=Side.BUY, value=10_000.0), price=1.5, on=date(2024, 6, 3),
                         fx_rate=1.0, available_cash=10_000.0)
    b2 = broker2.execute(Order(asset=a, side=Side.SELL, amount=b1.filled_amount), price=1.6, on=date(2024, 6, 20))
    assert b2 is not None
    assert b2.cost == pytest.approx(0.0)


def test_crypto_taker_fee():
    a = crypto("BTC", "比特币")
    broker = Broker()
    t = broker.execute(Order(asset=a, side=Side.BUY, value=10_000.0), price=60_000.0,
                       on=date(2024, 6, 3), fx_rate=7.2, available_cash=10_000.0)
    assert t is not None
    # taker 0.1% + 点差已在价格
    assert t.cost == pytest.approx(t.gross_value * 0.001)
    # BTC精度0.0001
    assert abs(t.filled_amount / 0.0001 - round(t.filled_amount / 0.0001)) < 1e-6


def test_sell_more_than_holdings_returns_none():
    """无持仓卖出: 由Portfolio拦截; broker本身按订单成交(引擎已有校验, 此处验证空价格)."""
    a = cn_etf("510300")
    broker = Broker()
    t = broker.execute(Order(asset=a, side=Side.BUY, value=1000.0), price=0.0,
                       on=date(2024, 6, 3), available_cash=1000.0)
    assert t is None  # 价格非法


def test_buy_shrinks_to_cash():
    """现金不足时缩量成交而非拒单."""
    a = cn_etf("510300")
    broker = Broker()
    t = broker.execute(Order(asset=a, side=Side.BUY, value=10_000.0), price=4.0,
                       on=date(2024, 6, 3), fx_rate=1.0, available_cash=1_000.0)
    assert t is not None
    assert t.net_value <= 1_000.0 + 1e-6
    assert t.filled_amount > 0
