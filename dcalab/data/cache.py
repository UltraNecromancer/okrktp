# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""parquet 本地缓存: 落地拉取过的行情, 增量更新, 避免重复联网.

缓存布局: <root>/<scope>/<symbol>.parquet, scope 区分行情/汇率等不同数据.
"""
from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd


class PriceCache:
    def __init__(self, root: str | Path = "data/cache") -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, scope: str, symbol: str) -> Path:
        safe = symbol.replace("/", "_").replace("\\", "_").replace(":", "_")
        d = self.root / scope
        d.mkdir(parents=True, exist_ok=True)
        return d / f"{safe}.parquet"

    def load(self, scope: str, symbol: str) -> pd.DataFrame | None:
        """读取整段缓存; 无缓存返回 None."""
        p = self._path(scope, symbol)
        if not p.exists():
            return None
        try:
            df = pd.read_parquet(p)
        except Exception:
            return None
        if not isinstance(df.index, pd.DatetimeIndex):
            return None
        return df

    def save(self, scope: str, symbol: str, frame: pd.DataFrame) -> None:
        p = self._path(scope, symbol)
        frame.to_parquet(p)

    def merge(self, scope: str, symbol: str, new: pd.DataFrame) -> pd.DataFrame:
        """合并缓存与新数据(新数据覆盖同日期旧行), 并写回."""
        old = self.load(scope, symbol)
        if old is None or len(old) == 0:
            merged = new
        else:
            merged = pd.concat([old, new])
            # 同索引去重, 保留后到的
            merged = merged[~merged.index.duplicated(keep="last")].sort_index()
        self.save(scope, symbol, merged)
        return merged

    def last_cached_date(self, scope: str, symbol: str) -> date | None:
        df = self.load(scope, symbol)
        if df is None or len(df) == 0:
            return None
        return df.index[-1].date()

    def get_range(self, scope: str, symbol: str, start: date, end: date) -> pd.DataFrame | None:
        """从缓存取 [start, end]; 若缓存尾部落后于 end 仍返回已有部分(调用方决定是否补拉)."""
        df = self.load(scope, symbol)
        if df is None:
            return None
        return df.loc[pd.Timestamp(start):pd.Timestamp(end)]
