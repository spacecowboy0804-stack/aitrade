#!/usr/bin/env bash
# 平日の引け後に実行する日次バッチ（cron 例: 30 18 * * 1-5 /path/to/jp-stock-ai/scripts_daily.sh）
# J-Quants 無料プランはデータが遅延するため、プランに応じて実行タイミングを調整してください。
set -euo pipefail
cd "$(dirname "$0")"
set -a; [ -f .env ] && . ./.env; set +a
.venv/bin/jpstock -v daily >> reports/daily.log 2>&1
