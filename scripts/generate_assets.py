"""Capture high-DPI live Marimo UI screenshots for README.md into assets/."""

from __future__ import annotations

import asyncio
import base64
import http.client
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

import websockets

ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT / "assets"
VIEWPORT_WIDTH = 1280
DEVICE_SCALE_FACTOR = 2

CAPTURE_SPECS: tuple[tuple[str, str, str, str, int, int], ...] = (
    (
        "01_decision_boundaries.png",
        "notebooks/01_supervised_learning.py",
        "strong",
        "k-NN Controls",
        26,
        745,
    ),
    (
        "02_clustering_comparison.png",
        "notebooks/02_unsupervised_learning.py",
        "h2",
        "Lab 4",
        16,
        765,
    ),
    ("03_evaluation_curves.png", "notebooks/03_model_evaluation.py", "h2", "Lab 3", 16, 775),
    ("04_gridsearch_heatmap.png", "notebooks/04_building_pipelines.py", "h2", "Lab 3", 12, 775),
)

READY_JS = """(() => {
    function countDeep(root, sel) {
        let n = root.querySelectorAll(sel).length;
        for (const el of root.querySelectorAll('*')) {
            if (el.shadowRoot) n += countDeep(el.shadowRoot, sel);
        }
        return n;
    }
    return {
        mplots: document.querySelectorAll('marimo-plotly').length,
        svgs: countDeep(document, '.js-plotly-plot svg.main-svg'),
        tables: document.querySelectorAll('marimo-table').length,
        spinning: document.querySelectorAll('.animate-spin').length,
    };
})()"""


def find_browser() -> str:
    env_bin = os.environ.get("BROWSER_BIN")
    if env_bin and Path(env_bin).is_file():
        return env_bin
    for name in ("google-chrome", "chromium", "chromium-browser", "msedge"):
        found = shutil.which(name)
        if found:
            return found
    candidates: list[Path] = [
        Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
        Path("/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"),
    ]
    for cache_root in (
        Path.home() / "Library" / "Caches" / "ms-playwright",
        Path.home() / ".cache" / "ms-playwright",
    ):
        if cache_root.is_dir():
            candidates.extend(
                sorted(cache_root.glob("chromium_headless_shell-*/**/chrome-headless-shell"))
            )
            candidates.extend(sorted(cache_root.glob("chromium-*/**/Google Chrome for Testing")))
            candidates.extend(sorted(cache_root.glob("chromium-*/**/chrome")))
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    raise FileNotFoundError(
        "No Chromium/Chrome browser found. Install Chrome/Edge or set BROWSER_BIN."
    )


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _http_get(port: int, path: str = "/") -> bytes:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=1)
    try:
        conn.request("GET", path)
        return conn.getresponse().read()
    finally:
        conn.close()


async def _cdp(
    ws: websockets.ClientConnection, msg_id: int, method: str, params: dict | None = None
) -> dict:
    await ws.send(json.dumps({"id": msg_id, "method": method, "params": params or {}}))
    while True:
        data = json.loads(await ws.recv())
        if data.get("id") == msg_id:
            if "error" in data:
                raise RuntimeError(data["error"])
            return data.get("result", {})


def _scroll_js(tag: str, text: str, top_pad: int) -> str:
    return f"""(() => {{
        function findDeep(root, tag, text) {{
            for (const el of root.querySelectorAll(tag)) {{
                if ((el.textContent || '').includes(text)) return el;
            }}
            for (const el of root.querySelectorAll('*')) {{
                if (el.shadowRoot) {{
                    const hit = findDeep(el.shadowRoot, tag, text);
                    if (hit) return hit;
                }}
            }}
            return null;
        }}
        const el = findDeep(document, {json.dumps(tag)}, {json.dumps(text)});
        if (!el) return false;
        el.style.scrollMarginTop = '{top_pad}px';
        el.scrollIntoView({{block: 'start'}});
        return true;
    }})()"""


async def capture_notebook(
    browser_bin: str,
    nb_path: Path,
    out_path: Path,
    tag: str,
    text: str,
    top_pad: int,
    viewport_height: int,
) -> None:
    m_port, c_port = _free_port(), _free_port()
    m_proc = subprocess.Popen(  # noqa: S603
        [
            sys.executable,
            "-m",
            "marimo",
            "run",
            str(nb_path),
            "--headless",
            "--no-sandbox",
            "--port",
            str(m_port),
            "--host",
            "127.0.0.1",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        for _ in range(60):
            try:
                _http_get(m_port)
                break
            except OSError:
                await asyncio.sleep(0.2)
        else:
            raise RuntimeError(f"Marimo server did not start for {nb_path}")

        with tempfile.TemporaryDirectory() as profile_dir:
            headless_flag = (
                [] if "headless" in Path(browser_bin).name.lower() else ["--headless=new"]
            )
            c_proc = subprocess.Popen(  # noqa: S603
                [
                    browser_bin,
                    *headless_flag,
                    f"--remote-debugging-port={c_port}",
                    f"--user-data-dir={profile_dir}",
                    "--no-first-run",
                    "--no-default-browser-check",
                    "--disable-gpu",
                    f"--window-size={VIEWPORT_WIDTH},{viewport_height}",
                    "about:blank",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            try:
                targets: list[dict] = []
                for _ in range(60):
                    try:
                        targets = json.loads(_http_get(c_port, "/json/list"))
                        if targets:
                            break
                    except OSError, json.JSONDecodeError:
                        await asyncio.sleep(0.1)
                ws_url = next(t["webSocketDebuggerUrl"] for t in targets if t.get("type") == "page")
                async with websockets.connect(ws_url, max_size=50_000_000) as ws:
                    mid = 1
                    for method, params in (
                        ("Page.enable", {}),
                        ("Runtime.enable", {}),
                        (
                            "Emulation.setEmulatedMedia",
                            {
                                "media": "screen",
                                "features": [{"name": "prefers-color-scheme", "value": "light"}],
                            },
                        ),
                        (
                            "Emulation.setDeviceMetricsOverride",
                            {
                                "width": VIEWPORT_WIDTH,
                                "height": viewport_height,
                                "deviceScaleFactor": DEVICE_SCALE_FACTOR,
                                "mobile": False,
                            },
                        ),
                        ("Page.navigate", {"url": f"http://127.0.0.1:{m_port}/"}),
                    ):
                        await _cdp(ws, mid, method, params)
                        mid += 1

                    for _ in range(100):
                        res = await _cdp(
                            ws,
                            mid,
                            "Runtime.evaluate",
                            {"expression": READY_JS, "returnByValue": True},
                        )
                        mid += 1
                        val = res.get("result", {}).get("value")
                        if (
                            val
                            and val["mplots"] >= 2
                            and val["svgs"] >= 2
                            and val["tables"] >= 1
                            and val["spinning"] == 0
                        ):
                            break
                        await asyncio.sleep(0.25)

                    await asyncio.sleep(0.5)
                    scrolled = await _cdp(
                        ws,
                        mid,
                        "Runtime.evaluate",
                        {"expression": _scroll_js(tag, text, top_pad), "returnByValue": True},
                    )
                    mid += 1
                    if not scrolled.get("result", {}).get("value"):
                        raise RuntimeError(f"Target section {text!r} not found in {nb_path.name}")
                    await asyncio.sleep(0.5)
                    shot = await _cdp(ws, mid, "Page.captureScreenshot", {"format": "png"})
                    out_path.write_bytes(base64.b64decode(shot["data"]))
                    print(f"Wrote {out_path} ({out_path.stat().st_size:,} bytes)")
            finally:
                c_proc.terminate()
                c_proc.wait(timeout=5)
    finally:
        m_proc.terminate()
        m_proc.wait(timeout=5)


async def _run() -> None:
    browser_bin = find_browser()
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    for filename, nb_rel, tag, text, top_pad, height in CAPTURE_SPECS:
        await capture_notebook(
            browser_bin, ROOT / nb_rel, ASSETS_DIR / filename, tag, text, top_pad, height
        )


def main() -> None:
    asyncio.run(_run())


if __name__ == "__main__":
    main()
