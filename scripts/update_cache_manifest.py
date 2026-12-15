# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""扫描 data/cache 下全部 parquet 缓存, 生成清单 data/cache/manifest.json.

清单记录每个缓存文件的: scope/symbol/行数/起始日/结束日/文件大小/更新时间,
用于回测前快速判断数据是否已缓存(避免重复联网拉取).

运行: python scripts/update_cache_manifest.py [--root data/cache]
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd


def build_manifest(cache_root: Path) -> dict:
    entries = []
    for p in sorted(cache_root.rglob("*.parquet")):
        rel = p.relative_to(cache_root)
        scope = rel.parts[0] if len(rel.parts) > 1 else ""
        symbol = p.stem
        try:
            df = pd.read_parquet(p)
            info = {
                "scope": scope,
                "symbol": symbol,
                "file": str(rel).replace("\\", "/"),
                "rows": int(len(df)),
                "start": df.index[0].date().isoformat(),
                "end": df.index[-1].date().isoformat(),
                "size_kb": round(p.stat().st_size / 1024, 1),
            }
        except Exception as e:
            info = {
                "scope": scope,
                "symbol": symbol,
                "file": str(rel).replace("\\", "/"),
                "error": f"读取失败: {e}",
            }
        entries.append(info)
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "cache_root": str(cache_root),
        "count": len(entries),
        "files": entries,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="生成数据缓存清单")
    ap.add_argument("--root", default=str(ROOT / "data" / "cache"))
    args = ap.parse_args()

    cache_root = Path(args.root)
    if not cache_root.is_dir():
        print(f"缓存目录不存在: {cache_root}")
        return
    manifest = build_manifest(cache_root)
    out = cache_root / "manifest.json"
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"清单已写入: {out}  (共 {manifest['count']} 个缓存文件)")
    for e in manifest["files"]:
        if "error" in e:
            print(f"  [错误] {e['file']}: {e['error']}")
        else:
            print(f"  {e['scope']}/{e['symbol']}: {e['start']} ~ {e['end']}  {e['rows']}行  {e['size_kb']}KB")


if __name__ == "__main__":
    main()
