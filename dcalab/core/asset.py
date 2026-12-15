# free signals: https://194-242-56-10.sslip.io/m/gh
"""资产定义: 每类资产携带自己的交易规则(费率、报价方式、币种)."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class AssetType(str, Enum):
    """资产大类."""

    US_STOCK = "US_STOCK"          # 美股个股
    HK_STOCK = "HK_STOCK"          # 港股个股
    ETF = "ETF"                    # 场内ETF(QDII/黄金/商品等, 以CNY交易)
    OFFSHORE_FUND = "OFFSHORE_FUND"  # 场外基金(申赎, 按净值成交)
    CRYPTO = "CRYPTO"              # 数字货币(USDT本位或USD计价)
    GOLD = "GOLD"                  # 黄金(现货/积存金)


class Currency(str, Enum):
    """记账涉及的币种; 组合层面统一折算为CNY."""

    CNY = "CNY"
    USD = "USD"
    HKD = "HKD"


# 各资产类型的默认费率规则(可被 Asset 实例覆盖)
# 佣金/点差按名义金额比例; 场外基金申购费/赎回费另算.
DEFAULT_COSTS: dict[AssetType, dict[str, float]] = {
    AssetType.US_STOCK: {
        "commission_rate": 0.0005,   # 美股券商佣金约万5, 最低1USD按比例折算从简
        "spread_rate": 0.0005,       # 买卖点差(模拟滑点)
        "min_commission": 0.0,
    },
    AssetType.HK_STOCK: {
        "commission_rate": 0.0003,   # 港股佣金约万3(含平台费从简)
        "stamp_duty_rate": 0.0013,   # 印花税 0.13% (买卖双向)
        "spread_rate": 0.001,
        "min_commission": 0.0,
    },
    AssetType.ETF: {
        "commission_rate": 0.0001,   # 场内ETF免印花税, 万1佣金(多数券商免五)
        "spread_rate": 0.0005,
        "min_commission": 0.0,
    },
    AssetType.OFFSHORE_FUND: {
        "subscription_rate": 0.0012,  # 申购费(打1折后约万12, 如指数基金0.12%)
        "redemption_rate": 0.005,     # 赎回费, 持有<7天1.5%的惩罚性费率不在定投场景
        "redemption_days": 7,         # 赎回费随持有期递减的参考天数
    },
    AssetType.CRYPTO: {
        "taker_fee_rate": 0.001,     # 交易所taker费 0.1%
        "spread_rate": 0.0005,       # 交易所点差
    },
    AssetType.GOLD: {
        "commission_rate": 0.0005,   # 积存金/纸黄金点差类成本从简为比例
        "spread_rate": 0.002,
    },
}


@dataclass
class Asset:
    """一个可交易标的.

    Parameters
    ----------
    symbol : str
        标的代码, 需与数据源中的代码一致(如 "AAPL", "00700", "513500", "110022", "BTC").
    name : str
        显示名称.
    asset_type : AssetType
        资产大类, 决定费率规则与成交方式.
    currency : Currency
        报价币种.
    cost_overrides : dict
        覆盖默认费率的字段, 如 {"commission_rate": 0.0003}.
    round_lot : float
        最小交易单位(股/份); ETF/股票=100(A股)或1(港美股), 基金/crypto=0.01.
    """

    symbol: str
    name: str
    asset_type: AssetType
    currency: Currency = Currency.CNY
    cost_overrides: dict[str, float] = field(default_factory=dict)
    round_lot: float = 1.0

    def __post_init__(self) -> None:
        if self.asset_type == AssetType.OFFSHORE_FUND:
            # 场外基金按份申赎, 允许小数(如0.01份精度)
            self.round_lot = self.round_lot if self.round_lot < 1 else 0.01
        elif self.asset_type == AssetType.CRYPTO:
            # BTC等允许小数
            self.round_lot = self.round_lot if self.round_lot < 1 else 0.0001
        self._costs = {**DEFAULT_COSTS[self.asset_type], **self.cost_overrides}

    @property
    def costs(self) -> dict[str, float]:
        return self._costs

    @property
    def trades_on_nav(self) -> bool:
        """场外基金按净值申赎, 其余按市价撮合."""
        return self.asset_type == AssetType.OFFSHORE_FUND

    def __repr__(self) -> str:  # pragma: no cover
        return f"Asset({self.symbol}, {self.asset_type.value}, {self.currency.value})"


# ---- 常用标的快捷构造 -------------------------------------------------------

def us_stock(symbol: str, name: str = "", **kwargs) -> Asset:
    return Asset(symbol, name or symbol, AssetType.US_STOCK, Currency.USD, **kwargs)


def hk_stock(symbol: str, name: str = "", **kwargs) -> Asset:
    return Asset(symbol, name or symbol, AssetType.HK_STOCK, Currency.HKD, **kwargs)


def cn_etf(symbol: str, name: str = "", **kwargs) -> Asset:
    """场内ETF: 按A股规则整手100份起交易."""
    kwargs.setdefault("round_lot", 100)
    return Asset(symbol, name or symbol, AssetType.ETF, Currency.CNY, **kwargs)


def offshore_fund(symbol: str, name: str = "", **kwargs) -> Asset:
    return Asset(symbol, name or symbol, AssetType.OFFSHORE_FUND, Currency.CNY, **kwargs)


def crypto(symbol: str, name: str = "", **kwargs) -> Asset:
    """crypto 以 USD 计价(主流交易所USDT≈USD口径)."""
    return Asset(symbol, name or symbol, AssetType.CRYPTO, Currency.USD, **kwargs)


def gold(symbol: str = "AU9999", name: str = "黄金现货", **kwargs) -> Asset:
    """以CNY计价的黄金(如上海金/积存金口径)."""
    return Asset(symbol, name, AssetType.GOLD, Currency.CNY, **kwargs)
