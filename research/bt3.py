"""蔚蓝生物 / 爱仕达 / 沃特股份：通用 RSI 确认规则的详细回测（2026-12-31）
规则（与 app 一致，不调参）：近5日 RSI14<30 + 收涨阳线 + RSI 回升 → 次日开盘买；RSI>60 → 次日开盘卖；收盘跌破买入价 10% 止损
输出：核心统计、逐笔交易、逐年、参数邻域、成本敏感度、去掉最好交易、当前状态
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import stocks  # noqa: E402

pd.set_option("display.width", 220)
pd.set_option("display.unicode.east_asian_width", True)
NAMES = {"603739": "蔚蓝生物", "002403": "爱仕达", "002886": "沃特股份"}


def load(code):
    d = pd.read_pickle(stocks._cache_path(code))
    return d[d.index >= "2014-01-01"].iloc[60:]


def state(d, thr=30, sell=60, stop=0.10):
    c, o = d["close"], d["open"]
    r = stocks._rsi(c)
    up = (c > o) & (c > c.shift(1))
    ent = (r.rolling(5).min() < thr) & up & (r > r.shift(1))
    return stocks._state(ent, r > sell, c, stop)


def trades(d, st):
    """按次日开盘成交还原逐笔"""
    o, c = d["open"], d["close"]
    r = stocks._rsi(c)
    pos = st.shift(1).fillna(0)
    rows, i0 = [], None
    idx = d.index
    for i in range(1, len(idx)):
        if pos.iloc[i] == 1 and pos.iloc[i - 1] == 0:
            i0 = i
        if i0 is not None and pos.iloc[i] == 0 and pos.iloc[i - 1] == 1:
            sig = idx[i - 1]
            why = "RSI>60" if r.loc[sig] > 60 else "止损"
            rows.append(dict(买入=idx[i0].date(), 卖出=idx[i].date(), 天数=i - i0,
                             收益=o.iloc[i] / o.iloc[i0] - 1 - 2 * stocks.COST, 原因=why))
            i0 = None
    if i0 is not None:
        rows.append(dict(买入=idx[i0].date(), 卖出="持有中", 天数=len(idx) - i0,
                         收益=c.iloc[-1] / o.iloc[i0] - 1 - stocks.COST, 原因="—"))
    return pd.DataFrame(rows)


def main():
    for code, nm in NAMES.items():
        d = load(code)
        st = state(d)
        b = stocks.backtest(d, st)
        bh = stocks._stats(b["bh"])
        s = b["stats"]
        print(f"\n{'=' * 90}\n{nm} {code}  {d.index[0].date()} – {d.index[-1].date()}")
        print(f"规则  年化 {s['cagr']:+.1f}%  夏普 {s['sharpe']:.2f}  最大回撤 {s['mdd']:.1f}%  | 持有 年化 {bh['cagr']:+.1f}%  "
              f"夏普 {bh['sharpe']:.2f}  回撤 {bh['mdd']:.1f}%")
        print(f"交易 {b['n_trades']} 笔  胜率 {b['win']:.0f}%  持仓时间占比 {b['exposure']:.0f}%  "
              f"前半/后半夏普 {b['first']['sharpe']:.2f}/{b['second']['sharpe']:.2f}（分界 {b['split']}）  "
              f"样本外(2021+) {b['oos']['sharpe']:.2f}")

        t = trades(d, st)
        tt = t.copy()
        tt["收益"] = (tt["收益"] * 100).round(1).astype(str) + "%"
        print("\n逐笔：\n" + tt.to_string(index=False))
        done = t[t["卖出"] != "持有中"]
        print(f"平均每笔 {done.收益.mean():+.1%}  中位 {done.收益.median():+.1%}  最好 {done.收益.max():+.1%}  "
              f"最差 {done.收益.min():+.1%}  止损 {int((done.原因 == '止损').sum())} 次")

        y = pd.DataFrame({"规则": b["ret"], "持有": b["bh"]}).groupby(b["ret"].index.year).apply(
            lambda x: (1 + x).prod() - 1)
        print("\n逐年收益(%)：\n" + (y * 100).round(1).T.to_string())

        # 参数邻域
        rows = []
        for thr, sell, stop in itertools.product((25, 30, 35), (55, 60, 65), (0.08, 0.10, 0.12, None)):
            bb = stocks.backtest(d, state(d, thr, sell, stop))
            rows.append(dict(thr=thr, sell=sell, stop=stop, sh=bb["stats"]["sharpe"], oos=bb["oos"]["sharpe"],
                             n=bb["n_trades"]))
        g = pd.DataFrame(rows)
        bh_oos = stocks._stats(b["bh"]["2021":])["sharpe"]
        print(f"\n参数邻域 36 组（超卖 25/30/35 × 卖出 55/60/65 × 止损 8/10/12/无）："
              f"全期夏普 > 持有 {(g.sh > bh['sharpe']).mean():.0%}，样本外夏普 > 持有 {(g.oos > bh_oos).mean():.0%}，"
              f"全期夏普 中位 {g.sh.median():.2f}（最差 {g.sh.min():.2f}，最好 {g.sh.max():.2f}）")

        cs = [stocks.backtest(d, st, cost)["stats"]["sharpe"] for cost in (0.001, 0.002, 0.003)]
        print(f"成本敏感度 单边 0.1/0.2/0.3%：夏普 {cs[0]:.2f} / {cs[1]:.2f} / {cs[2]:.2f}")

        r = b["ret"].copy()
        pos = st.shift(1).fillna(0)
        tid = ((pos.diff() == 1).cumsum() * pos)
        tr = r[pos > 0].groupby(tid[pos > 0]).apply(lambda x: (1 + x).prod() - 1)
        for k in (1, 2, 3):
            rr = r.copy()
            rr[tid.isin(set(tr.sort_values().index[-k:])) & (pos > 0)] = 0
            ss = stocks._stats(rr)
            print(f"去掉最好 {k} 笔：年化 {ss['cagr']:+.1f}%  夏普 {ss['sharpe']:.2f}")

        sn = stocks.signal_now(d)
        print(f"当前（{sn['date']}）：{sn['action']}  RSI {sn['rsi']:.0f}  最近一次 {sn['last']}")


if __name__ == "__main__":
    main()
