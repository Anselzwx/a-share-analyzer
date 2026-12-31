"""盘中买卖点邮件提醒（本机 cron 每 5 分钟运行一次）

- 只在交易时段工作：A股 9:30–11:30 / 13:00–15:00，港股 9:30–12:00 / 13:00–16:10（北京时间）
- 盘中预警（A股 14:30 后、港股 15:30 后才发）：按现价当作今日收盘，若规则今天由"空仓→持有"（买）或"持有→空仓"（卖），发一封邮件
- 收盘确认：收盘后用最终收盘价再算一次，发确认邮件（明天开盘执行），并列出盘中预警被取消的
- 持仓（stocks.HOLDINGS）提醒卖点：已验证规则转空仓，或风控线首次触发；观察股提醒入场：已验证买入规则，或 RSI14 跌破 30（弱证据）
- 同一标的同一天同类提醒只发一次；邮件里写明依据强弱
- 指数（中证2000）只在收盘后、拿到当日完整日线时确认

配置：~/.a_share_alert.json  {"sender": ..., "recipient": ...}；密码来自环境变量 GMAIL_APP_PASSWORD
（cron 里 source ~/.hmm_mail_env）。用法：python alert.py [--test] [--dry]
"""
import json
import os
import pickle
import smtplib
import sys
import traceback
from datetime import datetime, time, timedelta, timezone
from email.mime.text import MIMEText

import pandas as pd

import a_share
import stocks

HERE = os.path.dirname(os.path.abspath(__file__))
STATE = os.path.expanduser("~/.a_share_alert_state.json")
CONF = os.path.expanduser("~/.a_share_alert.json")
APP_URL = "https://a-share-analyzer-9ymzvmeigtf4x7ma7lgl4n.streamlit.app/"
CN = timezone(timedelta(hours=8))

SESS = {"A": ((time(9, 30), time(11, 30)), (time(13, 0), time(15, 0))),
        "HK": ((time(9, 30), time(12, 0)), (time(13, 0), time(16, 10)))}
CLOSE = {"A": time(15, 0), "HK": time(16, 10)}
PREVIEW_FROM = {"A": time(14, 30), "HK": time(15, 30)}   # 盘中预警只在收盘前这段时间发，信号基本定型


def now_cn() -> datetime:
    return datetime.now(CN).replace(tzinfo=None)


def market(key: str) -> str:
    return "HK" if stocks.is_hk(key) else "A"


def in_session(mkt: str, t: time) -> bool:
    return any(a <= t <= b for a, b in SESS[mkt])


def load_json(path, default):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def save_state(st):
    tmp = STATE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(st, f, ensure_ascii=False, indent=1)
    os.replace(tmp, STATE)


# 只用 A股分析专属的飞书群；跷跷板群（~/.seesaw_feishu.json）只放 seesaw-monitor 内容，不能共用（用户 2026-12-02 要求）
FEISHU_CONF = [os.path.expanduser("~/.a_share_feishu.json")]


def html_to_md(html: str) -> str:
    """把 table() 生成的 HTML 转成飞书卡片 markdown"""
    import re
    out = []
    for p in re.findall(r"<p[^>]*>(.*?)</p>", html, flags=re.S):
        txt = re.sub(r"<a [^>]*>(.*?)</a>", r"\1", p)
        out.append(re.sub(r"<[^>]+>", "", txt).strip())
    rows = re.findall(r"<tr>(.*?)</tr>", html, flags=re.S)
    lines = []
    for r in rows:
        cells = [re.sub(r"<[^>]+>", "", c).strip() for c in re.findall(r"<td[^>]*>(.*?)</td>", r, flags=re.S)]
        if len(cells) >= 6:
            color = "red" if "买入" in cells[1] else "green"
            lines.append(f"**{cells[0]}**　<font color='{color}'>**{cells[1]}**</font>　价格 {cells[2]}\n"
                         f"建议：{cells[3]}　|　{cells[4]}\n依据：{cells[5]}")
    body = (out[0] + "\n\n" if out else "") + "\n\n".join(lines)
    if len(out) > 1:
        body += f"\n\n<font color='grey'>{out[-1]}</font>"
    return body


def send_feishu(subject: str, html: str, dry=False):
    """飞书群机器人（仅 ~/.a_share_feishu.json，A股分析专属群）。未配置返回 None → 退回邮件"""
    import base64, hashlib, hmac, time as _t
    import requests
    path = next((p for p in FEISHU_CONF if os.path.exists(p)), None)
    if not path:
        return None
    cfg = load_json(path, {})
    md = html_to_md(html)
    if dry:
        print(f"[feishu] DRY：{subject}\n{md}")
        return False
    payload = {"msg_type": "interactive", "card": {
        "header": {"title": {"tag": "plain_text", "content": subject},
                   "template": "red" if "买入" in subject else "green" if "卖出" in subject else "blue"},
        "elements": [{"tag": "markdown", "content": md},
                     {"tag": "action", "actions": [{"tag": "button", "type": "primary",
                                                    "text": {"tag": "plain_text", "content": "打开 A股分析"},
                                                    "url": APP_URL}]}]}}
    if cfg.get("secret"):
        ts = str(int(_t.time()))
        payload["timestamp"] = ts
        payload["sign"] = base64.b64encode(hmac.new(f"{ts}\n{cfg['secret']}".encode(), digestmod=hashlib.sha256).digest()).decode()
    sess = requests.Session()
    sess.trust_env = False
    r = sess.post(cfg["webhook"], json=payload, timeout=15).json()
    if r.get("code", r.get("StatusCode", 0)) != 0:
        raise RuntimeError(f"飞书返回错误：{r}")
    print(f"[feishu] 已发送：{subject}")
    return True


def send_email(subject: str, html: str, dry=False):
    """优先飞书；未配置飞书时走 Gmail 邮件（国内直连 Gmail SMTP 不通，开 VPN 也常被拦）"""
    r = send_feishu(subject, html, dry)
    if r is not None:
        return r
    conf = load_json(CONF, {})
    pw = os.environ.get("GMAIL_APP_PASSWORD", "")
    if dry or not (conf.get("sender") and conf.get("recipient") and pw):
        print(f"[alert] {'DRY' if dry else '未配置邮箱，跳过'}：{subject}")
        return False
    msg = MIMEText(html, "html", "utf-8")
    msg["Subject"], msg["From"], msg["To"] = subject, conf["sender"], conf["recipient"]
    with smtplib.SMTP("smtp.gmail.com", 587, timeout=30) as s:
        s.starttls()
        s.login(conf["sender"], pw)
        s.sendmail(conf["sender"], [conf["recipient"]], msg.as_string())
    print(f"[alert] 已发送：{subject}")
    return True


def validated():
    """所有标的 → (名称, 规则, 结论)；持仓看卖点、观察股看入场（stocks.advice）"""
    rep = pickle.load(open(os.path.join(HERE, "data", "validation.pkl"), "rb"))
    return {k: (it["name"], it["final_rule"], it["final_verdict"]) for k, it in rep["items"].items()}


def refresh_caches_once(st, today):
    """每天第一次运行时用新浪刷新历史缓存（每只 1 次请求）"""
    if st.get("cache_day") == today:
        return
    for c in stocks.STOCKS:
        try:
            stocks.refresh_cache(c)
        except Exception as e:
            print(f"[alert] 缓存刷新失败 {c}：{e}")
    st["cache_day"] = today


def stock_frame(code: str, q: dict, today: pd.Timestamp) -> pd.DataFrame:
    """历史缓存（今天之前）+ 用实时报价拼出的今日K线"""
    hist = pd.read_pickle(stocks._cache_path(code))
    hist = hist[hist.index < today]
    bar = pd.DataFrame([dict(open=q["open"], close=q["last"], high=q["high"], low=q["low"], vol=q.get("vol") or 0)],
                       index=pd.DatetimeIndex([today], name="date"))
    d = pd.concat([hist, bar])
    return d[d.index >= "2014-01-01"]


def transition(d: pd.DataFrame, rule: str):
    s = stocks.rule_series(d, rule)
    if len(s) < 2:
        return 0, s
    return int(s.iloc[-1] - s.iloc[-2]), s


def describe(d, rule, holding_from=None):
    lv = stocks.levels(d)
    if rule == stocks.MA_RULE:
        return f'MA30 {lv["ma30"]:.2f}'
    if rule == stocks.BOLL_RULE:
        return f'布林 -1.5σ {lv["boll_lo"]:.2f} / 上轨 {lv["boll_up"]:.2f}'
    return f'RSI14 {lv["rsi"]:.1f}'


def fetch_quotes_with_vol(codes):
    """腾讯报价 + 成交量（A股手→股）"""
    import requests
    txt = stocks._session().get("https://qt.gtimg.cn/q=" + ",".join(stocks._sym(c) for c in codes),
                                timeout=10).content.decode("gbk")
    q = stocks.fetch_quotes(codes)
    back = {stocks._sym(c)[2:]: c for c in codes}
    for line in txt.strip().split(";"):
        f = line.split("~")
        if len(f) > 6 and back.get(f[2]) in q:
            c = back[f[2]]
            try:
                v = float(f[6])
            except ValueError:
                v = 0.0
            q[c]["vol"] = v if stocks.is_hk(c) else v * 100
    return q


def row_html(r):
    col = "#d32f2f" if "买入" in r["side"] else "#2e7d32"
    return (f'<tr><td><b>{r["name"]}</b> {r["code"]}</td><td style="color:{col}"><b>{r["side"]}</b></td>'
            f'<td>{r["price"]:.2f}</td><td>{r["rule"]}</td><td>{r["info"]}</td><td>{r["verdict"]}</td></tr>')


def table(rows, note):
    head = "<tr><th>标的</th><th>信号</th><th>价格</th><th>建议</th><th>说明</th><th>依据</th></tr>"
    return (f'<p>{note}</p><table border="1" cellpadding="6" style="border-collapse:collapse;font-size:14px">'
            f'{head}{"".join(row_html(r) for r in rows)}</table>'
            f'<p style="color:#666;font-size:12px">规则只用历史数据检验过，不保证未来有效；收盘出信号，次日开盘执行。'
            f'详情：<a href="{APP_URL}">{APP_URL}</a></p>')


def main(dry=False, test=False):
    now = now_cn()
    today_s = now.strftime("%Y-%m-%d")
    today = pd.Timestamp(today_s)
    st = load_json(STATE, {})
    day = st.setdefault(today_s, {})
    for k in [k for k in st if k[:2] == "20" and k < (now - timedelta(days=10)).strftime("%Y-%m-%d")]:
        st.pop(k)

    if test:
        send_email("【A股信号】测试邮件", table([dict(name="测试", code="000000", side="买入", price=1.0, rule="—",
                                                   info="—", verdict="—")], "这是一封测试邮件，说明提醒功能已配置好。"), dry)
        return

    if now.weekday() >= 5:
        return
    t = now.time()
    if not any(in_session(m, t) or CLOSE[m] < t <= time(23, 59) for m in SESS) or t < time(9, 30):
        return

    refresh_caches_once(st, today_s)
    vals = validated()
    codes = [c for c in stocks.STOCKS if c in vals and vals[c][2] != stocks.NO_DATA or c in stocks.HOLDINGS]
    q = fetch_quotes_with_vol(codes) if codes else {}

    previews, confirms = [], []
    for c in codes:
        x = q.get(c)
        if not x or x.get("last") is None:
            continue
        if "".join(ch for ch in str(x.get("time", "")) if ch.isdigit())[:8] != today_s.replace("-", ""):
            continue                                    # 今天没开盘（节假日 / 停牌）
        mkt = market(c)
        name, rule, vd = vals[c]
        closed = t > CLOSE[mkt]
        if not (in_session(mkt, t) or closed):
            continue
        try:
            d = stock_frame(c, x, today)
            a = stocks.advice(d, c, vd, rule)
        except Exception as e:
            print(f"[alert] {c} 计算失败：{e}")
            continue
        rec = day.setdefault(c, {})
        r = dict(name=name, code=stocks.display_code(c), side=f'{a["role"]}·{a["side"]}' if a["side"] else "",
                 price=x["last"], rule=a["action"], info=a["detail"], verdict=a["evidence"])
        if a["side"]:
            if closed and not rec.get("confirm"):
                rec["confirm"] = a["side"]
                confirms.append(r)
            elif not closed and t >= PREVIEW_FROM[mkt] and rec.get("preview") != a["side"]:
                rec["preview"] = a["side"]
                previews.append(r)
        elif closed and rec.get("preview") and not rec.get("confirm"):
            rec["confirm"] = "取消"
            r["side"] = f'盘中{rec["preview"]}预警已取消'
            confirms.append(r)

    # 指数：收盘后拿到当日完整日线才确认
    if "csi2000" in vals and t > time(15, 5) and not day.get("csi2000", {}).get("confirm"):
        try:
            hmm = os.path.expanduser("~/HMM/results/ASHARE.pkl")
            res = pickle.load(open(hmm if os.path.exists(hmm) else os.path.join(HERE, "data", "ASHARE.pkl"), "rb"))
            hist = a_share.extend_recent(res["hist"])
            d = hist["csi2000"].rename(columns={"amount": "vol"}).dropna(subset=["open", "close"])
            d = d[d.index >= "2014-01-01"]
            if d.index[-1] == today:
                name, rule, vd = vals["csi2000"]
                a = stocks.advice(d, "csi2000", vd, rule)
                rec = day.setdefault("csi2000", {})
                rec["confirm"] = a["side"] or "无"
                if a["side"]:
                    confirms.append(dict(name=name + "ETF", code="", side=f'{a["role"]}·{a["side"]}', price=float(d["close"].iloc[-1]),
                                         rule=a["action"], info=a["detail"], verdict=a["evidence"]))
        except Exception as e:
            print(f"[alert] 中证2000 确认失败：{e}")

    if previews:
        send_email(f"【A股信号·盘中预警】{'、'.join(r['name'] + r['side'] for r in previews)}",
                   table(previews, f"北京时间 {now:%H:%M}：按现价收盘将触发以下信号（收盘前可能变化，以收盘确认邮件为准）。"), dry)
    if confirms:
        send_email(f"【A股信号·收盘确认】{'、'.join(r['name'] + r['side'] for r in confirms)}",
                   table(confirms, f"{today_s} 收盘确认：以下信号明天开盘执行。"), dry)
    if not dry:
        save_state(st)
    print(f"[alert] {now:%m-%d %H:%M} 检查 {len(codes)} 只，预警 {len(previews)}，确认 {len(confirms)}")


def summary(dry=False):
    """发一封当前状态总览（持仓建议 + 观察股入场），不改提醒状态"""
    now = now_cn()
    today = pd.Timestamp(now.strftime("%Y-%m-%d"))
    vals = validated()
    q = fetch_quotes_with_vol(stocks.STOCKS)
    rows = []
    hmm = os.path.expanduser("~/HMM/results/ASHARE.pkl")
    res = pickle.load(open(hmm if os.path.exists(hmm) else os.path.join(HERE, "data", "ASHARE.pkl"), "rb"))
    d = a_share.extend_recent(res["hist"])["csi2000"].rename(columns={"amount": "vol"}).dropna(subset=["open", "close"])
    name, rule, vd = vals["csi2000"]
    a = stocks.advice(d[d.index >= "2014-01-01"], "csi2000", vd, rule)
    rows.append(dict(name=name + "ETF", code="", side=a["role"], price=float(d["close"].iloc[-1]), rule=a["action"],
                     info=a["detail"], verdict=a["evidence"]))
    for c in stocks.STOCKS:
        x = q.get(c)
        if not x:
            continue
        isday = "".join(ch for ch in str(x.get("time", "")) if ch.isdigit())[:8] == now.strftime("%Y%m%d")
        dd = stock_frame(c, x, today) if isday else pd.read_pickle(stocks._cache_path(c))
        name, rule, vd = vals[c]
        a = stocks.advice(dd[dd.index >= "2014-01-01"], c, vd, rule)
        rows.append(dict(name=name, code=stocks.display_code(c), side=a["role"], price=x["last"], rule=a["action"],
                         info=a["detail"], verdict=a["evidence"]))
    rows.sort(key=lambda r: 0 if r["side"] == "持仓" else 1)
    send_email(f"【A股信号·状态总览】{now:%m-%d %H:%M}", table(rows, "当前全部标的的操作建议（持仓看卖点，观察股看入场）。之后只在出现新信号时提醒。"), dry)


if __name__ == "__main__":
    try:
        if "--summary" in sys.argv:
            summary(dry="--dry" in sys.argv)
            sys.exit(0)
        main(dry="--dry" in sys.argv, test="--test" in sys.argv)
    except Exception:
        traceback.print_exc()
        sys.exit(1)
