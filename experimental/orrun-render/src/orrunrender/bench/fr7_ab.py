# SPDX-License-Identifier: GPL-3.0-or-later
"""The owner's blind A/B for FR7 (the one test the owner does by eye): one self-contained HTML page from the pairs a
``bench.fr7`` run writes (``ab/<shot>/orrun.png`` and ``ab/<shot>/reference.png``; the reference is Cycles or
Mitsuba 3 on the same shot).

Each shot shows its two pictures side by side in an order fixed by ``--seed`` (left/right shuffled per shot, so
neither side is always ours). The page asks which looks more real, then, once every shot is answered, reveals
which side was which, the tally and the design bar (ours preferred in at least 2 of 3 shots), and gives a line of
text to paste back. Answers stay in the browser (localStorage) only.

    python -m orrunrender.bench.fr7_ab RUN_OUT page.html [--seed 7] [--quality 92]
"""

from __future__ import annotations

import argparse
import base64
import html
import io
import json
import random
from pathlib import Path

WIN_SHARE = 2 / 3  # design target: the owner's blind A/B wins 2 of 3


def _data_url(path: Path, quality: int) -> str:
    from PIL import Image  # noqa: PLC0415

    buf = io.BytesIO()
    Image.open(path).convert("RGB").save(buf, "JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def pairs(run_out: Path) -> list[tuple[str, Path, Path]]:
    """(shot, ours, reference) for every complete pair under ``run_out/ab``, sorted by shot name."""
    out = []
    for d in sorted((Path(run_out) / "ab").glob("*")):
        o, r = d / "orrun.png", d / "reference.png"
        if o.exists() and r.exists():
            out.append((d.name, o, r))
    return out


def order(shots: list[str], seed: int) -> dict[str, bool]:
    """shot -> True when ours is on the left (one fair coin per shot, from ``seed``)."""
    rng = random.Random(seed)
    return {s: rng.random() < 0.5 for s in shots}


def build(run_out: Path, seed: int = 7, quality: int = 92) -> str:
    ps = pairs(run_out)
    if not ps:
        raise ValueError(f"{run_out}: no ab/<shot>/orrun.png + reference.png pairs")
    left = order([s for s, _, _ in ps], seed)
    cards, key = [], []
    for i, (shot, ours, ref) in enumerate(ps):
        a, b = (ours, ref) if left[shot] else (ref, ours)
        key.append(1 if left[shot] else 2)  # which side is ours, revealed only after every answer
        cards.append(f"""
<section class="shot" data-i="{i}">
  <h2>Shot {i + 1} of {len(ps)}</h2>
  <div class="pair">
    <figure><img src="{_data_url(a, quality)}" alt="picture A"><figcaption>A</figcaption></figure>
    <figure><img src="{_data_url(b, quality)}" alt="picture B"><figcaption>B</figcaption></figure>
  </div>
  <div class="pick">Which looks more real?
    <button data-v="1">A</button><button data-v="2">B</button><button data-v="0">Can't tell</button>
  </div>
  <p class="reveal" hidden>{html.escape(shot)}: ours was <b class="ours"></b></p>
</section>""")
    # the key is stored lightly scrambled so a glance at the source doesn't give it away (not a secret)
    blob = base64.b64encode(json.dumps(key).encode()[::-1]).decode()
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>FR7 blind A/B</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root {{ color-scheme: dark; --bg:#111316; --fg:#e8e6e3; --mut:#9aa0a6; --acc:#7cc4ff; }}
body {{ margin:0; background:var(--bg); color:var(--fg); font:15px/1.5 system-ui, sans-serif; }}
header, section, footer {{ max-width:1400px; margin:0 auto; padding:16px 24px; }}
h1 {{ font-size:22px; margin:8px 0; }} h2 {{ font-size:16px; color:var(--mut); margin:4px 0 8px; }}
.pair {{ display:grid; grid-template-columns:1fr 1fr; gap:12px; }}
figure {{ margin:0; }} img {{ width:100%; display:block; border-radius:4px; image-rendering:auto; }}
figcaption {{ text-align:center; color:var(--mut); }}
.pick button {{ margin-left:8px; padding:6px 18px; border-radius:6px; border:1px solid #444; background:#1d2126;
  color:var(--fg); font-size:15px; cursor:pointer; }}
.pick button.on {{ background:var(--acc); color:#000; border-color:var(--acc); }}
.shot {{ border-bottom:1px solid #262a30; }}
#result {{ font-size:17px; }} code {{ background:#1d2126; padding:2px 6px; border-radius:4px; }}
</style></head><body>
<header><h1>FR7 blind A/B</h1>
<p>Each shot is the same scene from Orrastra Render and from a reference renderer (Cycles or Mitsuba 3), in a shuffled
order. Pick the one that looks more real. Which side was which shows once every shot has an answer.</p></header>
{''.join(cards)}
<footer><p id="result">Answered <span id="n">0</span> of {len(ps)}.</p>
<p id="paste" hidden>Paste this back in the thread: <code id="line"></code></p></footer>
<script>
const KEY = JSON.parse(atob("{blob}").split("").reverse().join(""));
const SEED = {seed}, N = KEY.length, STORE = "fr7-ab-" + SEED + "-" + N;
const picks = JSON.parse(localStorage.getItem(STORE) || "{{}}");
function render() {{
  const done = Object.keys(picks).length;
  document.getElementById("n").textContent = done;
  document.querySelectorAll(".shot").forEach(s => {{
    const i = s.dataset.i;
    s.querySelectorAll("button").forEach(b => b.classList.toggle("on", picks[i] === +b.dataset.v));
  }});
  if (done < N) return;
  let ours = 0, theirs = 0, tie = 0;
  document.querySelectorAll(".shot").forEach(s => {{
    const i = +s.dataset.i, p = picks[i];
    if (p === 0) tie++; else if (p === KEY[i]) ours++; else theirs++;
    const r = s.querySelector(".reveal"); r.hidden = false;
    r.querySelector(".ours").textContent = KEY[i] === 1 ? "A" : "B";
  }});
  const pass = ours >= {WIN_SHARE} * N;
  document.getElementById("result").textContent =
    `Orrastra preferred in ${{ours}} of ${{N}} shots, the reference in ${{theirs}}, can't tell ${{tie}}. ` +
    `Bar: at least 2 of 3 shots (${{Math.ceil({WIN_SHARE} * N)}} of ${{N}}): ${{pass ? "PASS" : "not yet"}}.`;
  document.getElementById("line").textContent =
    `FR7 A/B seed ${{SEED}}: ours ${{ours}}, reference ${{theirs}}, tie ${{tie}} of ${{N}} (` + JSON.stringify(picks) + ")";
  document.getElementById("paste").hidden = false;
}}
document.querySelectorAll(".shot").forEach(s => s.querySelectorAll("button").forEach(b => b.onclick = () => {{
  picks[s.dataset.i] = +b.dataset.v; localStorage.setItem(STORE, JSON.stringify(picks)); render();
}}));
render();
</script></body></html>
"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m orrunrender.bench.fr7_ab", description=__doc__.split("\n\n")[0])
    ap.add_argument("run_out", type=Path)
    ap.add_argument("page", type=Path)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--quality", type=int, default=92)
    a = ap.parse_args(argv)
    a.page.write_text(build(a.run_out, a.seed, a.quality))
    print(f"{a.page}: {len(pairs(a.run_out))} shots")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
