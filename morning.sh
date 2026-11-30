#!/bin/bash
# 工作日 09:05 / 13:05（cron）：A股 HMM 状态（前一交易日）→ 大盘估值快照并推送
# 当天成功跑过就跳过（09:05 时 Mac 睡眠漏掉的，13:05 补；周末漏掉的由周一补）
cd "$(dirname "$0")" || exit 1
PY=/opt/anaconda3/bin/python3
DONE="$HOME/.a_share_morning_done"
TODAY=$(date +%F)
[ "$(cat "$DONE" 2>/dev/null)" = "$TODAY" ] && exit 0
echo "===== $(date '+%F %T') morning ====="
(cd "$HOME/hmm_a_share" && $PY signal/daily_signal.py >> daily_signal.log 2>&1) || { echo "daily_signal 失败"; exit 1; }
$PY market_state.py --push || { echo "market_state 失败"; exit 1; }
echo "$TODAY" > "$DONE"
