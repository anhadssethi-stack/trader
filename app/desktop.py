"""Open the dashboard in its own window (no browser), for NSE Research.app.

Starts the Streamlit server on 127.0.0.1 if it isn't already running, then shows it in a
native macOS window through pywebview (WebKit, the engine Safari uses). Closing the window
leaves the server running, so the next open is instant; stop it with scripts/stop_dashboard.sh.
If pywebview isn't installed, it falls back to Chrome's app mode (a window with no tabs or
address bar), and finally to the default browser.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
PORT = int(os.environ.get("NSE_RESEARCH_PORT", "8501"))
URL = f"http://localhost:{PORT}"
LOG = PROJECT / "data" / "logs" / "dashboard.log"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def server_up() -> bool:
    try:
        with urllib.request.urlopen(f"{URL}/_stcore/health", timeout=1) as r:
            return r.status == 200
    except Exception:  # noqa: BLE001 - any failure means "not up yet"
        return False


def start_server(timeout_s: float = 30) -> bool:
    if server_up():
        return True
    LOG.parent.mkdir(parents=True, exist_ok=True)
    streamlit = Path(sys.executable).with_name("streamlit")
    cmd = [str(streamlit) if streamlit.exists() else shutil.which("streamlit") or "streamlit",
           "run", "app/streamlit_app.py", "--server.headless", "true",
           "--server.address", "127.0.0.1", "--server.port", str(PORT),
           "--browser.gatherUsageStats", "false"]
    with open(LOG, "a") as log:
        log.write(f"===== {datetime.now()} =====\n")
        log.flush()
        subprocess.Popen(cmd, cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, start_new_session=True)
    end = time.time() + timeout_s
    while time.time() < end:
        if server_up():
            return True
        time.sleep(0.5)
    return False


def alert(msg: str) -> None:
    if sys.platform == "darwin":
        subprocess.run(["/usr/bin/osascript", "-e",
                        f'display alert "NSE Research" message "{msg}"'], check=False)
    else:
        print(msg, file=sys.stderr)


def open_window() -> None:
    try:
        import webview  # pywebview
    except ImportError:
        webview = None
    if webview is not None:
        # pywebview blocks downloads by default (ALLOW_DOWNLOADS is False in 6.2.1, so WebKit cancels
        # <a download> navigation), which broke every "Download as CSV" button. Allowing them shows the macOS Save dialog.
        webview.settings["ALLOW_DOWNLOADS"] = True
        webview.create_window("NSE Research", URL, width=1440, height=900, min_size=(900, 600))
        webview.start()
        return
    if os.path.exists(CHROME):
        subprocess.Popen([CHROME, f"--app={URL}", "--new-window"])
        return
    import webbrowser
    webbrowser.open(URL)


def main() -> int:
    if not start_server():
        alert("The dashboard did not start. See data/logs/dashboard.log in the project folder.")
        return 1
    open_window()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
