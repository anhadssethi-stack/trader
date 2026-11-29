#!/bin/bash
# Runs the daily after-close job (update, scan, plans, alerts, report). Called by launchd
# (see scripts/install_mac_schedule.sh). Secrets for alerts (e.g. NSE_ALERT_SMTP_PASSWORD)
# can go in scripts/run_daily.env, which git ignores.
set -u
cd "$(dirname "$0")/.."
mkdir -p data/logs
source .venv/bin/activate
[ -f scripts/run_daily.env ] && source scripts/run_daily.env
echo "===== $(date) =====" >> data/logs/daily.log
python -m nse_research.cli daily >> data/logs/daily.log 2>&1
echo "exit code $?" >> data/logs/daily.log
