"""Browser smoke test for the built desktop UI.

Run npm run build in frontend, then point this at a local static server serving
frontend/dist. Requires Playwright for Python and its Chromium (or CHROMIUM_PATH).
Use an optional synthetic MP4 for the playback interaction and screenshots.
"""
import os
from pathlib import Path
import sys
from urllib.parse import urlparse

from playwright.sync_api import expect, sync_playwright

origin = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:4173"
assert urlparse(origin).hostname in {"localhost", "127.0.0.1", "::1"}, "local fixtures only"
shot_dir = Path(os.environ["SCREENSHOT_DIR"]) if "SCREENSHOT_DIR" in os.environ else None
fixture = Path(os.environ["MAKIA_SAMPLE"]) if "MAKIA_SAMPLE" in os.environ else None


def palette(page, expected):
    expect(page.locator("html")).to_have_css("color-scheme", expected)


with sync_playwright() as pw:
    options = {"args": ["--no-sandbox"]} if os.environ.get("CI") else {}
    if exe := os.environ.get("CHROMIUM_PATH"):
        options["executable_path"] = exe
    browser = pw.chromium.launch(**options)
    page = browser.new_page(viewport={"width": 1512, "height": 960}, color_scheme="dark")
    errors = []
    page.set_default_timeout(5000)
    def on_page_error(error):
        errors.append(str(error))
        print(error.stack, file=sys.stderr, flush=True)

    page.on("pageerror", on_page_error)

    def api(route):
        path = urlparse(route.request.url).path
        if path == "/api/health":
            route.fulfill(json={"status": "ok", "owner": True, "ready": True})
        elif path == "/api/effects/catalog":
            route.fulfill(json={"looks": [], "video_effects": [], "transitions": [], "audio_presets": []})
        elif path == "/api/presets":
            route.fulfill(json=[])
        elif path == "/api/load-local" and fixture:
            route.fulfill(json={"file_path": "/fixture/Gradient Study.mp4"})
        elif path == "/api/quality/analyze" and fixture:
            route.fulfill(json={"metadata": {
                "width": 960, "height": 540, "duration": 6, "fps": 24, "has_audio": False,
            }})
        elif path in {"/api/media/thumb", "/api/media/filmstrip"} and fixture:
            still = fixture.with_suffix(".jpg")
            if still.is_file():
                route.fulfill(path=str(still), content_type="image/jpeg")
            else:
                route.fulfill(status=404)
        elif path == "/api/media/stream" and fixture:
            route.fulfill(path=str(fixture), content_type="video/mp4")
        elif path == "/api/speech/status":
            route.fulfill(json={"voices": [], "engine": False})
        else:
            route.fulfill(status=404, json={"error": "not needed by desktop appearance fixture"})

    update_api = "https://api.github.com/repos/ParsaSarcheshmeh/Video-Editor/releases/latest"
    releases = "https://github.com/ParsaSarcheshmeh/Video-Editor/releases"
    update_requests = []
    candidate = "v0.2.0"
    release = {
        "tag_name": candidate, "draft": False, "prerelease": False,
        "html_url": f"{releases}/tag/{candidate}",
        "assets": [{
            "name": asset, "state": "uploaded", "size": 42,
            "browser_download_url": f"{releases}/download/{candidate}/{asset}",
        } for asset in ["VideoStudio-Setup.run", "VideoStudio-Setup.run.sha256"]],
    }

    def updates(route):
        request = route.request
        update_requests.append(request.url)
        assert "cookie" not in request.headers and "referer" not in request.headers
        if len(update_requests) == 1:
            route.fulfill(status=429)
        elif len(update_requests) == 2:
            route.fulfill(json={"body": "<script>invalid metadata</script>"})
        else:
            route.fulfill(json=release)

    page.route(update_api, updates)
    page.route(f"{releases}/download/**", lambda route: (update_requests.append(route.request.url), route.abort()))
    page.route("**/api/**", api)
    if fixture:
        page.add_init_script("if (!localStorage.getItem('vse:last-video')) localStorage.setItem('vse:last-video','/fixture/Gradient Study.mp4')")
    page.goto(origin)
    desktop_mark = page.get_by_role("img", name="MakiaAutoVideo")
    favicon = page.locator('link[rel="icon"]')
    expect(desktop_mark).to_have_attribute("src", "/favicon.svg")
    expect(favicon).to_have_attribute("href", "/favicon.svg")
    expect(desktop_mark).to_have_js_property("naturalWidth", 512)
    public_mark = Path(__file__).resolve().parents[1] / "public" / "favicon.svg"
    icon_response = page.request.get(origin.rstrip("/") + "/favicon.svg")
    assert icon_response.ok and icon_response.headers["content-type"].startswith("image/svg+xml")
    assert icon_response.body() == public_mark.read_bytes()
    assert b'<text' not in icon_response.body()

    appearance = page.get_by_role("button", name="Appearance and colour look")
    appearance.click()
    light = page.get_by_role("radio", name="Light")
    dark = page.get_by_role("radio", name="Dark")
    system = page.get_by_role("radio", name="System")
    expect(system).to_be_checked()
    palette(page, "dark")
    system.focus()
    page.keyboard.press("ArrowRight")
    expect(light).to_be_checked()
    palette(page, "light")
    page.emulate_media(color_scheme="dark")
    palette(page, "light")
    page.get_by_role("button", name="Aurora Cool teal").click()
    expect(appearance).to_be_focused()
    assert page.evaluate("getComputedStyle(document.documentElement).getPropertyValue('--color-signal-300').trim()") == "#066c75"
    page.reload()
    palette(page, "light")
    assert page.evaluate("document.documentElement.dataset.theme") == "aurora"
    appearance.click()
    page.locator(".desktop-appearance-segments label").filter(has_text="Dark").click()
    expect(dark).to_be_checked()
    palette(page, "dark")
    page.locator(".desktop-appearance-segments label").filter(has_text="System").click()
    expect(system).to_be_checked()
    palette(page, "dark")
    page.emulate_media(color_scheme="light")
    palette(page, "light")
    page.keyboard.press("Escape")
    expect(appearance).to_be_focused()

    assert not update_requests, "loading the editor cannot contact GitHub"
    update_trigger = page.get_by_role("button", name="Studio updates", exact=True)
    update_trigger.click()
    panel = page.get_by_role("region", name="Studio updates")
    expect(panel).to_be_visible()
    assert not update_requests, "opening the panel must not start a check"
    check = panel.get_by_role("button", name="Check for updates")
    status = panel.get_by_role("status")
    check.click()
    expect(status).to_contain_text("GitHub limited this check")
    check.click()
    expect(status).to_contain_text("did not return a complete stable installer release")
    check.click()
    expect(status).to_contain_text(candidate)
    notes = panel.get_by_role("link", name="Release notes")
    expect(notes).to_have_attribute("href", f"{releases}/tag/{candidate}")
    expect(notes).to_have_attribute("rel", "noopener noreferrer")
    assert update_requests == [update_api, update_api, update_api], update_requests
    page.keyboard.press("Escape")
    expect(update_trigger).to_be_focused()
    expect(panel).to_have_count(0)

    page.get_by_role("button", name="Studio", exact=True).click()
    expect(page.get_by_role("button", name="Studio", exact=True)).to_have_attribute("aria-current", "page")
    zoom = page.get_by_role("slider", name="Timeline zoom")
    expect(zoom).to_be_visible()
    before = float(zoom.input_value())
    zoom.focus()
    page.keyboard.press("ArrowRight")
    assert float(zoom.input_value()) > before
    before = float(zoom.input_value())
    rect = zoom.bounding_box()
    assert rect
    page.mouse.move(rect["x"] + rect["width"] * 0.5, rect["y"] + rect["height"] / 2)
    page.mouse.down()
    page.mouse.move(rect["x"] + rect["width"] - 9, rect["y"] + rect["height"] / 2, steps=9)
    page.mouse.up()
    assert float(zoom.input_value()) > before
    expect(zoom).to_have_css("--track-progress", f'{float(zoom.input_value()):g}%')
    blade = page.locator('button[title^="Blade (C)"]')
    blade.click()
    expect(blade).to_have_attribute("aria-pressed", "true")
    expect(blade.locator("svg")).to_have_css("animation-name", "studio-tool-arrive")
    page.emulate_media(reduced_motion="reduce")
    expect(blade.locator("svg")).to_have_css("animation-name", "none")
    page.emulate_media(reduced_motion="no-preference")

    if fixture:
        seek = page.get_by_role("slider", name="Playback position")
        expect(seek).to_be_enabled()
        seek.focus()
        page.keyboard.press("Home")
        page.keyboard.press("ArrowRight")
        assert float(seek.input_value()) > 0
        seek.fill("2")

    if shot_dir:
        shot_dir.mkdir(parents=True, exist_ok=True)
        appearance.click()
        page.get_by_role("button", name="Makia The site pink").click()
        update_trigger.click()
        # Keep the screenshot faithful to the currently published stable version.
        stable = "v0.1.0"
        release["tag_name"] = stable
        release["html_url"] = f"{releases}/tag/{stable}"
        for item in release["assets"]:
            item["browser_download_url"] = f"{releases}/download/{stable}/{item['name']}"
        check.click()
        expect(status).to_contain_text(stable)
        page.screenshot(path=str(shot_dir / "makia-update-check.png"), animations="disabled")
        update_trigger.click()
        for theme in ["light", "dark"]:
            page.emulate_media(color_scheme=theme)
            palette(page, theme)
            page.screenshot(path=str(shot_dir / f"makia-{theme}.png"), animations="disabled")

    page.emulate_media(color_scheme="light")
    page.set_viewport_size({"width": 740, "height": 840})
    palette(page, "dark")
    assert page.locator(".desktop-studio").count() == 0
    assert not errors, errors
    print("PASS: production desktop route, persistence, OS changes, independent accent, keyboard/pointer sliders, motion, mobile fallback, and explicit stable-update check")
