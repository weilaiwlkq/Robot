"""Check public report integrity, videos and selected numeric assertions."""
from html.parser import HTMLParser
from pathlib import Path
import re
import sys
from urllib.parse import unquote, urlsplit

from imageio_ffmpeg import count_frames_and_secs
from summarize import ROOT, TASKS, read
sys.path.insert(0, str(ROOT))
from experiment import verify_source


class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.urls, self.ids = [], set()

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if key in ("href", "src"):
                self.urls.append(value)
            if key == "id":
                self.ids.add(value)


def main():
    verify_source()
    index = ROOT / "docs/index.html"
    page = Page()
    html = index.read_text()
    page.feed(html)
    links = [(index, url) for url in page.urls]
    for p in [ROOT / s for s in ["README.md", "NOTICE.md", "AGENTS.md", "docs/REPORT.md", "data/README.md"]]:
        links.extend((p, u) for u in re.findall(r"\]\(([^)]+)\)", p.read_text()))
    for p, url in links:
        ref = urlsplit(url)
        if ref.scheme == "https":
            continue
        if not ref.path and ref.fragment:
            assert ref.fragment in page.ids, url
            continue
        target = (p.parent / unquote(ref.path)).resolve()
        assert ROOT in target.parents and target.exists(), (p, url)
    rows = read("../results/summary.csv")
    by_key = {(r["task"], r["condition"]):r for r in rows}
    assert len(rows) == len(by_key) == 42
    assert sum(int(r["n"]) for r in rows) == 1020
    assert int(by_key["speed8_narrow","official"]["pass10"]) == 32
    assert int(by_key["speed8_narrow","50"]["full"]) == 4
    assert int(by_key["speed2_original","1kg"]["pass10"]) == 19
    for key in ("50", "1kg"):
        assert (float(by_key["speed5_original",key]["mae"]) >
                float(by_key["speed5_narrow",key]["mae"])) == (key == "50")
    clips = read("videos.csv")
    expected = {f"{t}_{name}_20000.mp4" for t in TASKS for name in ["0", "50", "initial_0"]}
    expected.add("speed8_narrow_100_20000.mp4")
    assert {r["video"] for r in clips} == expected == {p.name for p in (ROOT / "docs/video").glob("*.mp4")}
    for r in clips:
        filename = r["video"]
        n, seconds = count_frames_and_secs(str(ROOT / "docs/video" / filename))
        trace = read("traces/" + Path(filename).stem + ".trace.csv")
        assert n == int(r["frames"]) == len(trace) and abs(n/25 - float(r["seconds"])) < .001
        assert abs(seconds - n/25) < .1 and filename in html
        if filename == "speed8_narrow_100_20000.mp4":
            assert n == 178 and float(trace[-1]["tilt_deg"]) >= 60
    print(f"Verified {len(links)} links, {len(rows)} result rows and {len(clips)} decoded videos.")


if __name__ == "__main__":
    main()
