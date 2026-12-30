"""Send alerts. Channels (settings.yaml → alerts.channels), each optional:

- macos:    a notification in the Mac's Notification Centre (no setup needed)
- email:    one digest email via SMTP (e.g. Gmail with an app password)
- telegram: one digest message from your own Telegram bot

Passwords and tokens are never stored in settings.yaml: put them in environment variables
(names in alerts.email.password_env / alerts.telegram.token_env), or in
config/settings.local.yaml, which git ignores.
"""
from __future__ import annotations

import logging
import os
import smtplib
import subprocess
import sys
from email.message import EmailMessage

import requests

log = logging.getLogger(__name__)
ORDER = ["trade_exit", "run_problem", "learned_list", "new_signal", "price_level", "investor_deal", "sector_turn"]


def digest(alerts: list[dict], day, max_items: int = 50) -> tuple[str, str]:
    """(subject, plain-text body) for a list of alerts."""
    alerts = sorted(alerts, key=lambda a: ORDER.index(a["kind"]) if a["kind"] in ORDER else 99)
    n = len(alerts)
    subject = f"NSE Research {day}: {n} alert{'s' if n != 1 else ''}"
    lines = [subject, ""]
    for a in alerts[:max_items]:
        lines.append(f"- {a['title']}")
        if a.get("detail"):
            lines.append(f"  {a['detail']}")
    if n > max_items:
        lines.append(f"... and {n - max_items} more: open the Alerts page.")
    lines += ["", "Decision support only, not investment advice. Not SEBI-registered."]
    return subject, "\n".join(lines)


def _secret(cfg: dict, key_env: str, key_inline: str) -> str | None:
    env = cfg.get(key_env)
    return (os.environ.get(env) if env else None) or cfg.get(key_inline) or None


def send_macos(title: str, text: str) -> str:
    if sys.platform != "darwin":
        return "skipped (not a Mac)"
    esc = lambda s: s.replace("\\", "\\\\").replace('"', '\\"')  # noqa: E731
    r = subprocess.run(["/usr/bin/osascript", "-e",
                        f'display notification "{esc(text[:240])}" with title "{esc(title)}"'],
                       capture_output=True, text=True, timeout=10)
    return "sent" if r.returncode == 0 else f"failed: {r.stderr.strip()[:200]}"


def send_email(cfg: dict, subject: str, body: str) -> str:
    host, to, user = cfg.get("smtp_host"), cfg.get("to"), cfg.get("user")
    pw = _secret(cfg, "password_env", "password")
    if not (host and to and user and pw):
        return "skipped (email not set up: smtp_host, user, to and a password are needed)"
    msg = EmailMessage()
    msg["Subject"], msg["From"], msg["To"] = subject, cfg.get("from") or user, to
    msg.set_content(body)
    try:
        with smtplib.SMTP(host, int(cfg.get("smtp_port", 587)), timeout=30) as s:
            s.starttls()
            s.login(user, pw)
            s.send_message(msg)
        return "sent"
    except Exception as e:  # noqa: BLE001
        return f"failed: {type(e).__name__}: {str(e)[:200]}"


def send_telegram(cfg: dict, body: str) -> str:
    token, chat = _secret(cfg, "token_env", "token"), cfg.get("chat_id")
    if not (token and chat):
        return "skipped (telegram not set up: a bot token and chat_id are needed)"
    try:
        r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                          json={"chat_id": chat, "text": body[:4000]}, timeout=20)
        return "sent" if r.ok else f"failed: HTTP {r.status_code}"
    except Exception as e:  # noqa: BLE001
        return f"failed: {type(e).__name__}"


def send(alerts: list[dict], day, cfg: dict) -> dict[str, str]:
    """Send one digest per enabled channel. Returns channel -> outcome."""
    if not alerts:
        return {}
    ch = cfg.get("channels", {})
    subject, body = digest(alerts, day, cfg.get("max_items", 50))
    out = {}
    if ch.get("macos"):
        first = "; ".join(a["title"] for a in alerts[:3])
        out["macos"] = send_macos(subject.replace("NSE Research ", "NSE Research · "), first)
    if ch.get("email"):
        out["email"] = send_email(cfg.get("email", {}), subject, body)
    if ch.get("telegram"):
        out["telegram"] = send_telegram(cfg.get("telegram", {}), body)
    for k, v in out.items():
        (log.info if v == "sent" else log.warning)("alerts via %s: %s", k, v)
    return out
