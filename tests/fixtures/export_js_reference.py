"""Regenerate js_reference.json by running export_js_reference.html in headless Chrome.

Usage (from the repo root):  python3 tests/fixtures/export_js_reference.py
"""

import html
import json
import re
import shutil
import subprocess
import sys
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).with_name("js_reference.json")


class Quiet(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def main() -> None:
    chrome = next((c for c in ("google-chrome", "chromium", "chromium-browser") if shutil.which(c)), None)
    if not chrome:
        sys.exit("Needs Chrome or Chromium on PATH")
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Quiet, directory=str(ROOT)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/tests/fixtures/export_js_reference.html"
    try:
        dom = subprocess.run(
            [chrome, "--headless=new", "--no-sandbox", "--disable-gpu",
             "--virtual-time-budget=60000", "--dump-dom", url],
            capture_output=True, text=True, timeout=180, check=True).stdout
    finally:
        server.shutdown()
    m = re.search(r'<pre id="out">(.*?)</pre>', dom, re.S)
    if not m or m[1] == "pending":
        sys.exit("Export page did not finish")
    data = json.loads(html.unescape(m[1]))
    OUT.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    print(f"Wrote {OUT.relative_to(ROOT)}: {len(data['cases'])} cases")


if __name__ == "__main__":
    main()
