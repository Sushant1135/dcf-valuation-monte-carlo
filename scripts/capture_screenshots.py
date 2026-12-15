"""Capture real screenshots of the running Streamlit dashboard with Playwright.

Usage:  streamlit run app.py --server.port 8501   (in another terminal)
        python scripts/capture_screenshots.py [--url http://localhost:8501] [--company NWSW]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path(__file__).resolve().parents[1] / "assets" / "dashboard_screenshots"
PAGES = {
    "executive_summary": "summary",
    "dcf_valuation": "dcf",
    "monte_carlo": "montecarlo",
    "sensitivity_analysis": "sensitivity",
    "financial_reporting": "report",
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8501")
    ap.add_argument("--company", default="NWSW")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--height", type=int, default=1500)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path="/usr/bin/google-chrome", args=["--no-sandbox"])
        page = browser.new_page(viewport={"width": 1500, "height": args.height}, device_scale_factor=1.5)
        for name, key in PAGES.items():
            if args.only and name not in args.only:
                continue
            page.goto(f"{args.url}/?page={key}&company={args.company}")
            page.wait_for_selector("[data-testid='stMain'] h1", timeout=60000)
            page.wait_for_function("document.querySelectorAll('[data-testid=\"stSpinner\"]').length === 0", timeout=60000)
            page.wait_for_timeout(2500)  # let Plotly finish drawing
            target = OUT / f"{name}.png"
            page.screenshot(path=str(target), full_page=False)
            print("saved", target)
            if name == "sensitivity_analysis":
                page.get_by_role("tab", name="Scenarios and drivers").click()
                page.wait_for_timeout(2000)
                extra = OUT / "sensitivity_scenarios.png"
                page.screenshot(path=str(extra), full_page=False)
                print("saved", extra)
        browser.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
