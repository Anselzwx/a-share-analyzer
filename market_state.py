"""大盘估值 + HMM 状态快照 → data/market.pkl（app "大盘"页读取；趋势部分 app 自己实时取）

估值数据来自乐咕乐股（akshare），云端没装 akshare，所以在本机算好、提交到仓库。
用法：python market_state.py [--push]    （cron：交易日 17:35 + 周二至周六 09:05 补跑/补推；锁屏时推送会失败，下次补推）
"""
import os
import pickle
import subprocess
import sys
from datetime import datetime

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data", "market.pkl")
HMM_CSV = os.path.expanduser("~/hmm_a_share/outputs/state_history.csv")


def valuation():
    import akshare as ak
    out = {}
    for name in ("沪深300", "中证500", "上证50", "中证1000"):
        try:
            d = ak.stock_index_pe_lg(symbol=name)
            d["日期"] = pd.to_datetime(d["日期"])
            s = d.set_index("日期")["滚动市盈率"].dropna()
            w = s[s.index >= s.index[-1] - pd.DateOffset(years=10)]
            out[name] = dict(date=str(s.index[-1].date()), pe=float(s.iloc[-1]), pct=float((w < s.iloc[-1]).mean() * 100),
                             median=float(w.median()), lo=float(w.quantile(0.1)), hi=float(w.quantile(0.9)),
                             series=s[s.index >= s.index[-1] - pd.DateOffset(years=10)])
        except Exception as e:
            print(name, "PE 失败", type(e).__name__, str(e)[:80])
    ebs = None
    try:
        b = ebs_raw()
        s = b["股债利差"].dropna()
        w = s[s.index >= s.index[-1] - pd.DateOffset(years=10)]
        ebs = dict(date=str(s.index[-1].date()), v=float(s.iloc[-1] * 100), ma=float(s.rolling(1250).mean().iloc[-1] * 100),
                   pct=float((w < s.iloc[-1]).mean() * 100), series=w * 100)
    except Exception as e:
        print("股债利差失败", type(e).__name__, str(e)[:80])
    return out, ebs


def ebs_raw():
    """乐咕乐股 股债利差（沪深300）。2026-12 起接口不再返回均线字段，akshare 的 stock_ebs_lg 因此报错；
    直接取原始数据，均线自己算：5 年（1250 交易日）滚动均值，与旧字段一致（2026-11-30 旧 6.173 vs 6.172）"""
    import requests
    from akshare.stock_feature.stock_a_indicator import get_cookie_csrf, get_token_lg
    url = "https://legulegu.com/api/stockdata/equity-bond-spread"
    r = requests.get(url, params={"token": get_token_lg(), "code": "000300.SH"}, timeout=30,
                     **get_cookie_csrf(url="https://legulegu.com/stockdata/equity-bond-spread"))
    d = pd.DataFrame(r.json()["data"])
    d["日期"] = pd.to_datetime(d["date"])
    return d.set_index("日期").rename(columns={"peSpread": "股债利差"})[["股债利差"]].astype(float)


def hmm_state():
    if not os.path.exists(HMM_CSV):
        return None
    h = pd.read_csv(HMM_CSV, parse_dates=["date"])
    h = h[h["index"] == "CSI300"].sort_values("date")
    if not len(h):
        return None
    last = h.iloc[-1]
    lab = {0: "空仓（高风险）", 1: "半仓（震荡）", 2: "满仓（顺势）"}.get(int(last["state"]), str(last["state"]))
    run = (h["state"] != h["state"].shift()).cumsum()
    since = h[run == run.iloc[-1]]["date"].iloc[0]
    return dict(date=str(last["date"].date()), label=lab, position=float(last["position"]), since=str(since.date()))


def main():
    pe, ebs = valuation()
    res = dict(computed_at=datetime.now().strftime("%Y-%m-%d %H:%M"), pe=pe, ebs=ebs, hmm=hmm_state())
    with open(OUT, "wb") as f:
        pickle.dump(res, f)
    print("已保存", OUT, {k: round(v["pe"], 2) for k, v in pe.items()}, ebs and round(ebs["v"], 2), res["hmm"])
    if "--push" in sys.argv:
        push(res["computed_at"][:10])


def push(day: str):
    """有变化就提交；只要本地领先远端（含之前锁屏时推送失败留下的提交）就推送"""
    git = ["git", "-C", HERE]
    if subprocess.run(git + ["diff", "--quiet", "--", "data/market.pkl"]).returncode != 0:
        subprocess.run(git + ["add", "data/market.pkl"], check=True)
        subprocess.run(git + ["commit", "-qm", f"大盘估值快照 {day}"], check=True)
    subprocess.run(git + ["fetch", "-q"])
    ahead = subprocess.run(git + ["rev-list", "--count", "@{u}..HEAD"], capture_output=True, text=True).stdout.strip()
    if ahead and ahead != "0":
        r = subprocess.run(git + ["push", "-q"], capture_output=True, text=True)
        print("已推送" if r.returncode == 0 else f"推送失败（{r.stderr.strip()[:80]}），下次运行会补推")


if __name__ == "__main__":
    main()
