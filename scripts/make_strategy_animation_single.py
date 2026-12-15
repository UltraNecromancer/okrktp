# free signals: https://194-242-56-10.sslip.io/m/gh
"""四策略回测动画(单面板滑动窗口版): 只显示组合市值, 窗口紧贴数据放大差距.

画面: 仅一个市值面板, 只显示最近 W 个交易日(默认约1年=250),
y轴紧贴窗口内四策略的实际范围(上下各留5%边距), 策略间差距最大化呈现;
x轴实时显示日期刻度; 标题显示当前日期与累计投入.

用法:
  python scripts/make_strategy_animation.py --run output/scientific_strategy/sci_full_final --stride 3
  python scripts/make_strategy_animation.py --run output/three_strategies/last_10y --window 380 --stride 2
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

STRATS = [
    ("s1", "策略一 固定定投", "#c0392b"),
    ("s2", "策略二 年度再平衡", "#2980b9"),
    ("s3", "策略三 动量暂停", "#27ae60"),
    ("s4", "策略四 防御倾斜", "#8e44ad"),
]
MONTHLY = 5000.0


def load_run(run_dir: Path):
    runs, tags = {}, []
    for tag, _, _ in STRATS:
        eq_p = run_dir / f"{tag}_equity.csv"
        if not eq_p.exists():
            continue
        tags.append(tag)
        eq = pd.read_csv(eq_p, index_col=0, parse_dates=True).iloc[:, 0]
        runs[tag] = eq
    return runs, tags


def make_animation(run_dir: Path, out_path: Path, fps: int = 24, stride: int = 2,
                   window: int = 250, dpi: int = 120):
    runs, tags = load_run(run_dir)
    if not tags:
        raise SystemExit(f"{run_dir} 下没有 s1_equity.csv 等产物")

    dates = runs["s1"].index
    n = len(dates)
    W = min(window, n)

    eq = {t: runs[t].reindex(dates).ffill().values for t in tags}
    months = dates.to_period("M")
    first_seen = np.concatenate([[True], months[1:] != months[:-1]])
    invested = np.cumsum(np.where(first_seen, MONTHLY, 0.0))
    x = np.arange(n)

    # 预计算每步的窗口 y 范围(避免逐帧扫描全数组)
    lo_all = np.maximum(0, x - W + 1)
    # 累积min/max无法直接用于"滑动窗口min/max"(窗口是变长的), 用O(n*W)预计算代价可接受
    # 优化: 用 pandas rolling 在 Series 上做
    eq_df = pd.DataFrame({t: eq[t] for t in tags})
    roll_min = eq_df.rolling(W, min_periods=1).min().values
    roll_max = eq_df.rolling(W, min_periods=1).max().values
    inv_roll_max = pd.Series(invested).rolling(W, min_periods=1).max().values

    fig, ax = plt.subplots(figsize=(14.5, 7.2))
    fig.subplots_adjust(left=0.075, right=0.975, top=0.88, bottom=0.10)
    lines = {}
    for tag, label, color in STRATS:
        if tag in runs:
            lines[tag] = ax.plot(x, eq[tag], color=color, linewidth=2.0, label=label)[0]
    ax.plot(x, invested, color="#7f8c8d", linewidth=1.3, linestyle="--", label="累计投入")
    ax.grid(alpha=0.25)
    ax.set_ylabel("组合市值 (万元)", fontsize=12)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v/1e4:,.0f}"))
    ax.legend(loc="upper left", fontsize=11, ncol=2, framealpha=0.9)
    ax.margins(x=0)

    tick_pts = np.linspace(0, 1, 6)
    title = fig.suptitle("", fontsize=15, fontweight="bold")

    import imageio.v2 as imageio
    writer = imageio.get_writer(out_path, fps=fps, codec="libx264", quality=8,
                                macro_block_size=1, ffmpeg_log_level="error")

    frames = range(0, n, stride)
    print(f"渲染单面板滑动动画: {n}行, 窗口{W}日, stride={stride} -> {len(list(frames))}帧")
    cnt = 0
    for i in frames:
        lo = lo_all[i]
        hi = i
        ax.set_xlim(lo, hi)
        pos = lo + tick_pts * (hi - lo)
        idx = np.clip(pos.astype(int), 0, n - 1)
        ax.set_xticks(pos.astype(int))
        ax.set_xticklabels([dates[j].strftime("%Y-%m") for j in idx], fontsize=10)

        # y轴紧贴窗口数据(5%边距)
        vmin = float(roll_min[i].min())
        vmax = max(float(roll_max[i].max()), float(inv_roll_max[i]))
        pad = (vmax - vmin) * 0.05
        ax.set_ylim(max(0.0, vmin - pad), vmax + pad)

        title.set_text(f"{dates[i].strftime('%Y年%m月%d日')}    累计投入 ¥{invested[i]:,.0f}")

        fig.canvas.draw()
        writer.append_data(np.asarray(fig.canvas.buffer_rgba())[:, :, :3])
        cnt += 1
        if cnt % 200 == 0:
            print(f"  {cnt} 帧...")

    # ---- 结尾定格: 期末排行榜(淡入 + 白色底板, 5秒) ----
    name4 = {"s1": "策略一 固定定投", "s2": "策略二 年度再平衡",
             "s3": "策略三 动量暂停", "s4": "策略四 防御倾斜"}
    colors = {s[0]: s[2] for s in STRATS}
    invested_final = float(invested[-1])

    def _xirr(final_value: float) -> float:
        """资金加权年化: 每月首个策略日投-MONTHLY, 期末+final_value, 二分解内部收益率."""
        flow_dates = dates[np.concatenate([[True], months[1:] != months[:-1]])]
        flows = [(d, -MONTHLY) for d in flow_dates]

        def npv(rate: float) -> float:
            total = 0.0
            for d, a in flows:
                yrs = (dates[-1] - d).days / 365.25
                total += a / (1.0 + rate) ** yrs
            total += final_value / (1.0 + rate) ** ((dates[-1] - dates[0]).days / 365.25)
            return total

        lo, hi = -0.9, 1.0
        for _ in range(100):
            mid = (lo + hi) / 2
            v = npv(mid)
            if abs(v) < 1e-7:
                break
            if v > 0:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2

    rows = []
    for t in tags:
        final = float(eq[t][-1])
        profit = final - invested_final
        total_ret = profit / invested_final if invested_final > 0 else 0.0
        ann = _xirr(final)
        rows.append((t, name4.get(t, t), final, profit, total_ret, ann))
    rows.sort(key=lambda r: -r[2])

    # 全史背景(淡化) + 排行榜弹窗
    ax.set_xlim(0, n - 1)
    vmin_all = min(float(eq[t].min()) for t in tags)
    vmax_all = max(float(eq[t].max()), float(invested.max()))
    ax.set_ylim(max(0.0, vmin_all * 0.9), vmax_all * 1.05)
    ax.set_xticks(np.linspace(0, n - 1, 6).astype(int))
    ax.set_xticklabels([dates[j].strftime("%Y-%m") for j in np.linspace(0, n - 1, 6).astype(int)], fontsize=10)
    for ln in lines.values():
        ln.set_alpha(0.35)
    inv_line = ax.lines[-1] if ax.lines else None
    if inv_line is not None:
        inv_line.set_alpha(0.35)

    # 白色圆角底板(盖住曲线) + 排行榜表格
    from matplotlib.patches import FancyBboxPatch
    board = FancyBboxPatch((0.13, 0.14), 0.74, 0.62,
                           transform=ax.transAxes, zorder=10,
                           boxstyle="round,pad=0.012",
                           facecolor="white", edgecolor="#8e44ad", linewidth=2.0, alpha=0.97)
    ax.add_patch(board)

    cell_text = []
    for rank, (t, name, final, profit, total_ret, ann) in enumerate(rows):
        cell_text.append([
            f"第{rank+1}名",
            name,
            f"¥{final:,.0f}",
            f"¥{profit:+,.0f}",
            f"{total_ret*100:+.1f}%",
            f"{ann*100:+.2f}%",
        ])
    tb = ax.table(cellText=cell_text,
                  colLabels=["排名", "策略", "期末资产", "累计收益", "总收益率", "年化收益率(XIRR)"],
                  colWidths=[0.10, 0.26, 0.19, 0.16, 0.12, 0.17],
                  loc="center", cellLoc="center", bbox=[0.145, 0.16, 0.71, 0.58], zorder=11)
    tb.auto_set_font_size(False)
    tb.set_fontsize(12)
    # 表头与行着色
    for (r, c), cell in tb.get_celld().items():
        cell.set_edgecolor("#cccccc")
        cell.set_zorder(12)
        if r == 0:
            cell.set_facecolor("#34495e")
            cell.set_text_props(color="white", fontweight="bold")
        else:
            tag = rows[r - 1][0]
            if r == 1:
                cell.set_facecolor("#fff3cd")  # 第一名淡金
            elif r == 2:
                cell.set_facecolor("#eaf2f8")
            elif r == 3:
                cell.set_facecolor("#f2f3f4")
            if c == 1:
                cell.set_text_props(color=colors.get(tag, "#333333"), fontweight="bold")
            if c in (4, 5):
                v = rows[r - 1][4] if c == 4 else rows[r - 1][5]
                cell.set_text_props(color="#c0392b" if v >= 0 else "#27ae60", fontweight="bold")
    ax.set_title("")
    title.set_text(f"回测结束  {dates[0].strftime('%Y-%m')} ~ {dates[-1].strftime('%Y-%m')}    "
                   f"每月投入 ¥{MONTHLY:,.0f}    累计投入 ¥{invested_final:,.0f}    "
                   f"年化=XIRR(资金加权)")

    # 淡入: 前0.6秒透明度渐升, 然后定格到5秒
    fade_frames = max(1, int(fps * 0.6))
    hold_frames = int(fps * 5)
    board_alpha_start, board_alpha_end = 0.0, 0.97
    table_alphas = [0.0, 1.0]
    for f in range(fade_frames + hold_frames):
        progress = min(1.0, f / fade_frames)
        board.set_alpha(board_alpha_start + (board_alpha_end - board_alpha_start) * progress)
        for cell in tb.get_celld().values():
            base_fc = cell.get_facecolor()
            # 表格cell透明度随底板同步淡入(保留其自身颜色的RGB, 只调alpha)
            cell.set_facecolor((*base_fc[:3], progress))
        fig.canvas.draw()
        writer.append_data(np.asarray(fig.canvas.buffer_rgba())[:, :, :3])
    cnt += fade_frames + hold_frames

    writer.close()
    plt.close(fig)
    print(f"完成: {out_path}  ({cnt}帧, {fps}fps, 约{cnt/fps:.0f}秒, 含排行榜)")


def main() -> None:
    ap = argparse.ArgumentParser(description="回测市值动画(单面板滑动窗口)")
    ap.add_argument("--run", type=str, required=True)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--window", type=int, default=250, help="滑动窗口交易日数(默认250≈1年)")
    args = ap.parse_args()

    run_dir = Path(args.run)
    out = Path(args.out) if args.out else run_dir / "animation.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    make_animation(run_dir, out, fps=args.fps, stride=args.stride, window=args.window)


if __name__ == "__main__":
    main()
