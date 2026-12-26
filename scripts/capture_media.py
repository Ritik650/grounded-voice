"""Record the README's demo GIF and screenshots from the running app.

    pip install playwright pillow && playwright install chromium
    uvicorn app.server:app --port 8000          # in another terminal, with your .env
    python scripts/capture_media.py             # or --url https://your-live-demo

Everything is what the app really answered, at the speed it really answered. The only thing
trimmed is waiting: a pause longer than two seconds is shown as two.
"""

from __future__ import annotations

import argparse
import io
import time
from pathlib import Path

from PIL import Image
from playwright.sync_api import Page, sync_playwright

ANSWERED = "!S.thinking && S.awaiting === null && S.turn?.first && S.turn.timing.childElementCount"
HINDI = "डाइकिन एसी पर E7 एरर का क्या मतलब है?"
TAMIL = "வாஷரில் F36 காட்டுகிறது"


def answered(page: Page) -> None:
    page.wait_for_function(ANSWERED, timeout=60_000)
    page.wait_for_timeout(400)


def ask(page: Page, text: str) -> None:
    page.fill("#question", text)
    page.keyboard.press("Enter")
    answered(page)


def start(
    browser, url: str, width: int, height: int, scheme: str = "light", scale: int = 2
) -> Page:
    page = browser.new_context(
        viewport={"width": width, "height": height}, color_scheme=scheme, device_scale_factor=scale
    ).new_page()
    page.goto(url)
    page.wait_for_function("S.link === 'open'", timeout=180_000)  # a sleeping server must wake
    page.wait_for_timeout(500)
    return page


def screenshots(browser, url: str, out: Path) -> None:
    page = start(browser, url, 1280, 760)
    page.screenshot(path=out / "start.png")
    ask(page, "What does E7 mean on the Daikin?")
    page.screenshot(path=out / "answer.png")
    page.get_by_role("button", name="Show the steps").click()
    page.wait_for_function("S.turn.first?.step?.[0] === 1", timeout=60_000)
    answered(page)
    page.screenshot(path=out / "steps.png")

    page = start(browser, url, 1280, 760)
    ask(page, HINDI)
    page.screenshot(path=out / "hindi.png")
    page = start(browser, url, 1280, 760)
    ask(page, TAMIL)
    page.screenshot(path=out / "tamil.png")
    page = start(browser, url, 1280, 760, scheme="dark")
    ask(page, "Which codes need a new drain pump?")
    page.screenshot(path=out / "dark.png")

    page = start(browser, url, 390, 844)
    ask(page, "Walk me through F24 on the washer")
    page.screenshot(path=out / "phone.png")


def gif(browser, url: str, path: Path, width: int, height: int) -> None:
    page = start(browser, url, width, height, scale=1)
    frames: list[tuple[float, Image.Image]] = []

    def film(seconds: float = 0.0, until: str | None = None) -> None:
        """Film for `seconds`, or until the page says the condition holds."""
        end = time.monotonic() + (seconds or 60)
        while time.monotonic() < end:
            shot = Image.open(io.BytesIO(page.screenshot(type="jpeg", quality=92)))
            frames.append((time.monotonic(), shot.convert("RGB")))
            if until and page.evaluate(f"Boolean({until})"):
                return
            page.wait_for_timeout(90)

    film(1.2)
    page.get_by_role("button", name="What does E7 mean on the Daikin?").click()
    film(until=ANSWERED)
    film(2.2)
    page.get_by_role("button", name="Show the steps").click()
    film(until="S.turn.first?.step?.[0] === 1")
    film(1.8)
    page.get_by_role("button", name="Next step").click()
    film(until="S.turn.first?.step?.[0] === 2")
    film(1.8)
    page.locator("#question").press_sequentially(HINDI, delay=25)
    film(0.4)
    page.keyboard.press("Enter")
    film(until=ANSWERED)
    film(3.0)

    # Identical frames are merged, and only a change is stored, which is what keeps it small.
    kept: list[tuple[Image.Image, int]] = []
    for (at, frame), (after, _) in zip(
        frames, [*frames[1:], (frames[-1][0] + 1.5, None)], strict=True
    ):
        ms = int((after - at) * 1000)
        if kept and kept[-1][0].tobytes() == frame.tobytes():
            kept[-1] = (frame, min(2000, kept[-1][1] + ms))
        else:
            kept.append((frame, min(2000, ms)))
    palette = kept[len(kept) // 2][0].quantize(128)
    images = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f, _ in kept]
    images[0].save(
        path,
        save_all=True,
        append_images=images[1:],
        duration=[ms for _, ms in kept],
        loop=0,
        optimize=True,
    )
    print(f"{path}: {len(images)} frames, {path.stat().st_size / 1e6:.1f} MB")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--out", type=Path, default=Path("docs/media"))
    parser.add_argument("--chrome", help="path to a Chrome to use instead of Playwright's own")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path=args.chrome, args=["--autoplay-policy=no-user-gesture-required"]
        )
        screenshots(browser, args.url, args.out)
        gif(browser, args.url, args.out / "demo.gif", 1000, 640)
        browser.close()


if __name__ == "__main__":
    main()
