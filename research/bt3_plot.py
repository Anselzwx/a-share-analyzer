"""蔚蓝/爱仕达/沃特：RSI 规则 vs 一直持有 收益曲线（对数轴），输出 research/bt3_equity.png"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bt3, stocks

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
fig, axes = plt.subplots(3, 1, figsize=(11, 11), dpi=150)
for ax, (code, nm) in zip(axes, bt3.NAMES.items()):
    d = bt3.load(code); st = bt3.state(d); b = stocks.backtest(d, st)
    eq, bh = b["equity"], b["bh_equity"]
    pos = st.shift(1).fillna(0)
    ax.fill_between(eq.index, 0, 1, where=pos > 0, transform=ax.get_xaxis_transform(), color=BLUE, alpha=0.08, lw=0, step="post")
    ax.plot(bh.index, bh, color=ORANGE, lw=1.6)
    ax.plot(eq.index, eq, color=BLUE, lw=2)
    s, h = b["stats"], stocks._stats(b["bh"])
    for y, c, lab in ((eq.iloc[-1], BLUE, f"规则 {eq.iloc[-1]:.2f}x"), (bh.iloc[-1], ORANGE, f"持有 {bh.iloc[-1]:.2f}x")):
        ax.plot(eq.index[-1], y, "o", ms=6, color=c, mec="white", mew=1.5)
        ax.annotate(lab, (eq.index[-1], y), xytext=(8, 0), textcoords="offset points", va="center", fontsize=10, color=INK)
    ax.set_yscale("log"); ax.yaxis.set_major_locator(mt.FixedLocator([0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6])); ax.yaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v:g}x")); ax.yaxis.set_minor_formatter(mt.NullFormatter())
    ax.axhline(1, color=INK2, lw=0.8, ls=":")
    ax.set_title(f"{nm} {code}   规则：年化 {s['cagr']:+.1f}%  夏普 {s['sharpe']:.2f}  回撤 {s['mdd']:.0f}%   |   持有：年化 {h['cagr']:+.1f}%  夏普 {h['sharpe']:.2f}  回撤 {h['mdd']:.0f}%",
                 loc="left", fontsize=11, color=INK)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.set_xlim(eq.index[0], eq.index[-1] + (eq.index[-1] - eq.index[0]) * 0.09)
axes[0].legend(handles=[plt.Line2D([], [], color=BLUE, lw=2, label="RSI 确认规则（次日开盘成交，单边 0.1%）"),
                        plt.Line2D([], [], color=ORANGE, lw=1.6, label="一直持有"),
                        plt.Rectangle((0, 0), 1, 1, color=BLUE, alpha=0.15, label="持仓期间")],
               loc="upper left", frameon=False, fontsize=9, ncol=3)
fig.suptitle(f"收益曲线（起始 = 1，对数轴）  数据截至 {d.index[-1].date()}", x=0.01, ha="left", fontsize=13, color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.97))
out = Path(__file__).with_name("bt3_equity.png"); fig.savefig(out, facecolor="white"); print(out)
