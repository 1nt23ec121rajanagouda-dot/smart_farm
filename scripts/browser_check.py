"""Run against a disposable data directory. Requires Playwright + Chromium."""

import json
import os
from pathlib import Path

from playwright.sync_api import sync_playwright

root = Path(__file__).resolve().parents[1]
out = root / "docs/screenshots"
out.mkdir(exist_ok=True)
log = []


def checked(name, detail):
    log.append({"check": name, "observed": detail})
    print(name, detail, flush=True)


with sync_playwright() as p:
    browser = p.chromium.launch(
        executable_path=os.getenv("CHROMIUM_PATH") or None, args=["--no-sandbox"]
    )
    pg = browser.new_page(viewport={"width": 1440, "height": 980})
    pg.goto(os.getenv("FARM_UI_URL", "http://127.0.0.1:8501"))

    def wait(text):
        pg.get_by_text(text, exact=True).last.wait_for(timeout=40000)
        pg.wait_for_timeout(350)
        assert not pg.locator('[data-testid="stException"]').count(), pg.locator(
            "body"
        ).inner_text()

    def navigate(page, text):
        pg.get_by_text(page, exact=True).first.click()
        wait(text)
        checked(page, "Rendered " + text)

    wait("Stress by field zone")
    pg.screenshot(path=out / "overview.png")
    checked("Overview", "Seed metrics and zone chart rendered")
    navigate("Live Monitoring", "Auto-refresh")
    navigate("Spectral Analysis", "Mean spectrum by predicted condition")
    navigate("Crop-Stress Predictions", "Inspect prediction")
    navigate("GPS Crop-Stress Mapping", "Offline field zones")
    mapframe = pg.frame_locator('iframe[title*="st_folium"]').first
    mapframe.locator(".leaflet-control-zoom-in").wait_for(timeout=20000)
    mapframe.locator(".leaflet-control-zoom-in").click()
    checked("Map zoom", "Leaflet control activated")
    pg.screenshot(path=out / "map.png")
    navigate("Self-Learning Threshold Engine", "Run optimization")
    pg.get_by_role("button", name="Run optimization", exact=True).click()
    wait("Validate on held-out plants")
    pg.get_by_role("button", name="Validate on held-out plants").click()
    wait("Before validation")
    pg.screenshot(path=out / "learning.png")
    checked(
        "Learning workflow",
        "Generated candidate and rendered independent validation matrices",
    )
    navigate("ML Model Evaluation", "Model version")
    pg.get_by_role("tab", name="Dataset workspace").click()
    wait("Reflectance CSV · 8 MB maximum")
    pg.locator("input[type=file]").set_input_files(
        str(root / "data/synthetic_training.csv")
    )
    wait("Validate and import CSV")
    pg.get_by_role("button", name="Validate and import CSV").click()
    wait("Training dataset")
    pg.get_by_role("button", name="Train all three models").click()
    wait("Trained 3 models. Select Dataset mode to compare.")
    pg.get_by_role("button", name="Predict uploaded records").click()
    wait("Predict uploaded records")
    checked("Dataset workspace", "Uploaded labelled CSV and trained three models")
    navigate("Explainable AI", "Individual prediction")
    navigate("Rover Status", "Test backend connection")
    pg.get_by_role("button", name="Test backend connection").click()
    navigate("Historical Records and Reports", "Prepare samples export")
    pg.get_by_role("button", name="Prepare samples export").click()
    wait("Download samples")
    with pg.expect_download() as dl:
        pg.get_by_role("button", name="Download samples").click()
    assert dl.value.suggested_filename == "samples.csv"
    checked("CSV download", "Browser received samples.csv")
    navigate("Simulation Lab", "Generate samples")
    pg.get_by_role("button", name="Generate samples", exact=True).click()
    wait("Stored 10 · Invalid 0 · Disconnected 0")
    pg.get_by_role("button", name="Start automatic simulation").click()
    wait("Generator status running")
    pg.get_by_role("button", name="Stop automatic simulation").click()
    wait("Generator status stopped")
    navigate("Settings", "Save preferences")
    pg.get_by_role("button", name="Save preferences").click()
    pg.set_viewport_size({"width": 390, "height": 844})
    pg.reload()
    wait("Field overview")
    assert pg.evaluate("document.documentElement.scrollWidth<=window.innerWidth+1")
    pg.screenshot(path=out / "mobile.png")
    checked("Mobile viewport", "390 px wide; no horizontal page overflow")
    browser.close()
(root / "docs/browser-results.json").write_text(json.dumps(log, indent=2))
