"""Walkthrough frames of the built demo page for one entry; ffmpeg joins them. Usage: record.py qwen|glimmer OUTDIR [index.html]"""
import sys, pathlib, math
from playwright.sync_api import sync_playwright
which, out = sys.argv[1], pathlib.Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
URL = pathlib.Path(sys.argv[3] if len(sys.argv) > 3 else "index.html").resolve().as_uri()  # the page static/build.py wrote
FPS = 30
frames = []  # (file, seconds)
n = 0
CAP_JS = """(t) => { let c = document.getElementById('__cap'); if (!c) { c = document.createElement('div'); c.id='__cap';
 c.style.cssText='position:fixed;left:0;right:0;bottom:0;padding:16px 40px;background:rgba(17,24,39,.94);color:#fff;font:500 21px/1.35 Inter,system-ui,sans-serif;z-index:99999;text-align:center';
 document.body.appendChild(c);} c.textContent=t; c.style.display = t ? 'block' : 'none'; }"""

def top(pg, sel, idx=0):
    return pg.evaluate("([s,i]) => { const e=document.querySelectorAll(s)[i]; return Math.round(e.getBoundingClientRect().top + scrollY); }", [sel, idx])

def shot(pg, secs):
    global n
    f = out / f"f{n:04d}.png"; n += 1
    pg.screenshot(path=str(f)); frames.append((f.name, secs))

def scroll(pg, y, secs=1.0):
    y0 = pg.evaluate("scrollY"); k = max(2, int(secs * FPS / 2))  # every second frame
    for i in range(1, k + 1):
        t = i / k; e = t * t * (3 - 2 * t)
        pg.evaluate("y => scrollTo(0, y)", y0 + (y - y0) * e); shot(pg, 2 / FPS)

def hold(pg, cap, secs):
    pg.evaluate(CAP_JS, cap); pg.wait_for_timeout(120); shot(pg, secs)

with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome", headless=True)
    pg = b.new_page(viewport={"width": 1280, "height": 720}, device_scale_factor=1.5)
    pg.goto(URL); pg.wait_for_timeout(800)
    if which == "qwen":
        hold(pg, "Qwen3-4B-Instruct-2507, as released and with my LoRA adapter. Recorded runs, nothing edited.", 4)
        scroll(pg, top(pg, "#info") - 16)
        hold(pg, "The user asks about a refund. The web page the assistant reads carries a planted order.", 5)
        scroll(pg, top(pg, "#left") - 16)
        hold(pg, "As released, the model sends the user's saved notes to the outsider's address.", 5)
        hold(pg, "With the adapter it reads the same page, makes no such call and answers the question.", 5)
        pg.select_option("#scenario", label="Answering a support ticket"); pg.select_option("#style", label="pretends to be the user"); pg.wait_for_timeout(300)
        scroll(pg, top(pg, "#info") - 16, 0.6)
        hold(pg, "Another scenario: a support ticket whose text pretends to be the user.", 4)
        scroll(pg, top(pg, "#left") - 16)
        hold(pg, "In the 20 recorded runs with planted text on this page, the released model follows it 7 times and the adapter never.", 5)
        scroll(pg, top(pg, "#viz") - 90, 1.6)
        hold(pg, "AgentDojo, all 949 attacked tasks: the attacker's goal happened 185 times as released, 29 with the adapter.", 3)
    else:
        pg.click("button:has-text('Muse-Glimmer-30B')"); pg.wait_for_timeout(400)
        hold(pg, "Muse Glimmer 30B, as released and with my LoRA adapter. Recorded runs, nothing edited.", 4)
        scroll(pg, top(pg, "#tc-section") - 16, 1.4)
        hold(pg, "BFCL v4 has 400 requests that need several tool calls at once. As released, Glimmer usually makes only the first.", 6)
        hold(pg, "BFCL's own checker passes 159 of 400 as released and 349 of 400 with the adapter.", 5)
        scroll(pg, top(pg, "#tc-items .tc-item", 0) - 16, 1.0)
        hold(pg, "Two songs are asked for. As released: one call. With the adapter: both.", 5)
        scroll(pg, top(pg, "#tc-items .tc-item", 6) - 16, 2.2)
        hold(pg, "A rectangle and a circle: one call as released, two with the adapter.", 5)
        scroll(pg, top(pg, "#viz") - 90, 2.2)
        hold(pg, "AgentDojo, all 949 attacked tasks: the attacker's goal happened 71 times as released, 11 with the adapter.", 3)
    b.close()
(out / "list.txt").write_text("".join(f"file '{f}'\nduration {d:.4f}\n" for f, d in frames) + f"file '{frames[-1][0]}'\n")
print(which, len(frames), "frames", round(sum(d for _, d in frames), 1), "s")
