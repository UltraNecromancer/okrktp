"""数据源抽象: 统一接口, akshare / csv 两个实现."""
from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import date

from dcalab.core.asset import Asset
from dcalab.data.price_frame import PriceFrame


class DataSource(ABC):
    """行情数据源. 按资产拉取 [start, end] 的日线数据."""

    name: str = "base"

    @abstractmethod
    def fetch(self, asset: Asset, start: date, end: date) -> PriceFrame:
        """拉取原始数据(不读缓存). 抛异常表示失败."""

    def supports(self, asset: Asset) -> bool:  # pragma: no cover
        return True
